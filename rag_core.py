import io
import logging
import re
import threading
import uuid
from pathlib import Path

import chromadb
import numpy as np
import ollama
import pymupdf
from docx import Document
from PIL import Image
from rapidocr import RapidOCR

import config

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def split_text(text, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def split_markdown(text):
    sections = []
    headings = []
    buffer = []
    in_code = False

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            sections.append((" > ".join(title for _, title in headings), body))
        buffer.clear()

    for line in text.splitlines():
        if line.strip().startswith(("```", "~~~")):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, match.group(2).strip()))
        else:
            buffer.append(line)
    flush()
    return sections


class RagSession:
    """Owns one in-memory vector index and all files indexed into it."""

    def __init__(self, ollama_client=None):
        self.client = ollama_client or ollama.Client(host=config.OLLAMA_HOST)
        self.database = chromadb.EphemeralClient()
        self.collection = self.database.create_collection(
            name=f"session_{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        self.files = {}
        self._ocr_engine = None
        self._lock = threading.RLock()

    def list_files(self):
        with self._lock:
            return sorted(self.files.values(), key=lambda item: item["name"].lower())

    def _extract_pdf(self, content):
        document = pymupdf.open(stream=content, filetype="pdf")
        pages = []
        try:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text().strip()
                if len(text) < 30:
                    if self._ocr_engine is None:
                        self._ocr_engine = RapidOCR()
                    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                        pixmap.height, pixmap.width, 3
                    )
                    image = np.ascontiguousarray(image[:, :, ::-1])
                    result = self._ocr_engine(image)
                    if hasattr(result, "txts"):
                        text = "\n".join(str(line) for line in (result.txts or []))
                    else:
                        items = result[0] if result else []
                        text = "\n".join(str(item[1]) for item in (items or []))
                if text.strip():
                    pages.append((f"page {page_number}", text.strip()))
        finally:
            document.close()
        return pages

    def _extract_text(self, name, content):
        extension = Path(name).suffix.lower()
        if extension == ".pdf":
            return self._extract_pdf(content)
        if extension in {".txt", ".md", ".markdown"}:
            text = content.decode("utf-8-sig", errors="replace")
            sections = split_markdown(text) if extension != ".txt" else [("", text)]
            return [
                (f"section: {heading}" if heading else "document", body)
                for heading, body in sections
                if body.strip()
            ]
        if extension == ".docx":
            document = Document(io.BytesIO(content))
            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            )
            return [("document", text)] if text.strip() else []
        raise ValueError(f"Unsupported file type: {extension or 'no extension'}.")

    def _describe_image(self, content):
        try:
            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            response = self.client.chat(
                model=config.VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": (
                        "Describe this image accurately, including visible text, "
                        "objects, setting, colours, and notable details."
                    ),
                    "images": [content],
                }],
            )
        except Exception as error:
            raise RuntimeError(f"Could not describe image with Ollama: {error}") from error
        description = response["message"]["content"].strip()
        if not description:
            raise RuntimeError("The vision model returned an empty image description.")
        return description

    def _embed(self, texts, prefix):
        vectors = []
        try:
            for start in range(0, len(texts), 16):
                batch = texts[start:start + 16]
                response = self.client.embed(
                    model=config.EMBEDDING_MODEL,
                    input=[prefix + text for text in batch],
                )
                vectors.extend(response["embeddings"])
        except Exception as error:
            raise RuntimeError(f"Could not create embeddings with Ollama: {error}") from error
        if len(vectors) != len(texts):
            raise RuntimeError("The embedding model returned an unexpected number of vectors.")
        return vectors

    def add_file(self, name, content):
        extension = Path(name).suffix.lower()
        if extension not in config.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension or 'no extension'}.")
        if not content:
            raise ValueError("The selected file is empty.")
        if len(content) > config.MAX_UPLOAD_BYTES:
            raise ValueError("Files must be 20 MB or smaller.")

        with self._lock:
            file_id = uuid.uuid4().hex
            if extension in IMAGE_EXTENSIONS:
                chunks = [("image description", self._describe_image(content))]
                modality = "image"
            else:
                extracted = self._extract_text(name, content)
                chunks = [
                    (location, chunk)
                    for location, text in extracted
                    for chunk in split_text(text)
                ]
                modality = "document"

            if not chunks:
                raise ValueError("No readable text was found in this file.")

            texts = [text for _, text in chunks]
            embeddings = self._embed(texts, "search_document: ")
            ids = [uuid.uuid4().hex for _ in chunks]
            metadatas = [
                {
                    "file_id": file_id,
                    "source": name,
                    "modality": modality,
                    "location": location,
                    "chunk": index,
                }
                for index, (location, _) in enumerate(chunks)
            ]

            try:
                self.collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
            except Exception:
                self.collection.delete(where={"file_id": file_id})
                raise

            file_info = {
                "id": file_id,
                "name": Path(name).name,
                "type": modality,
                "chunks": len(chunks),
            }
            self.files[file_id] = file_info
            logger.info("Indexed %s (%d chunks)", file_info["name"], len(chunks))
            return file_info

    def delete_file(self, file_id):
        with self._lock:
            if file_id not in self.files:
                return False
            self.collection.delete(where={"file_id": file_id})
            del self.files[file_id]
            return True

    def clear(self):
        with self._lock:
            ids = self.collection.get(include=[])["ids"]
            if ids:
                self.collection.delete(ids=ids)
            self.files.clear()

    def answer(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Enter a question.")

        with self._lock:
            if self.collection.count() == 0:
                raise ValueError("Upload at least one document or image before asking a question.")
            query_vector = self._embed([question], "search_query: ")[0]
            results = self.collection.query(
                query_embeddings=[query_vector],
                n_results=min(config.TOP_K, self.collection.count()),
                include=["documents", "metadatas", "distances"],
            )

        hits = []
        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            if distance <= config.MAX_DISTANCE:
                hits.append({
                    "text": document,
                    "source": metadata["source"],
                    "location": metadata["location"],
                    "distance": distance,
                    "modality": metadata["modality"],
                })

        if not hits:
            return {
                "answer": "I could not find relevant information in the uploaded files.",
                "sources": [],
            }

        context = "\n\n".join(
            f"[{index}] Source: {hit['source']} ({hit['location']})\n{hit['text']}"
            for index, hit in enumerate(hits, start=1)
        )
        prompt = (
            "Answer the question using only the document excerpts below. "
            "Do not invent facts. If the excerpts do not contain the answer, "
            "say so. Cite supporting excerpts using [1], [2], and so on.\n\n"
            f"DOCUMENT EXCERPTS:\n{context}\n\nQUESTION:\n{question}"
        )
        try:
            response = self.client.chat(
                model=config.GENERATION_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2, "num_predict": 500},
            )
        except Exception as error:
            raise RuntimeError(f"Could not generate an answer with Ollama: {error}") from error

        return {
            "answer": response["message"]["content"].strip(),
            "sources": [
                {
                    "name": hit["source"],
                    "location": hit["location"],
                    "distance": round(hit["distance"], 3),
                    "modality": hit["modality"],
                }
                for hit in hits
            ],
        }
