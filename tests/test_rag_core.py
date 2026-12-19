import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

import rag_core
from rag_core import RagSession, split_text


class FakeOllamaClient:
    def __init__(self):
        self.embedded_inputs = []
        self.chat_calls = []

    def embed(self, model, input):
        self.embedded_inputs.append(input)
        return {"embeddings": [[1.0, 0.0] for _ in input]}

    def chat(self, model, messages, options=None):
        self.chat_calls.append(messages)
        return {"message": {"content": "Image description."}}


class RagSessionTests(unittest.TestCase):
    def test_split_text_uses_overlap_without_dropping_words(self):
        chunks = split_text("one two three four five", chunk_size=3, overlap=1)
        self.assertEqual(chunks, ["one two three", "three four five"])

    def test_deleting_file_removes_its_vectors(self):
        session = RagSession(ollama_client=FakeOllamaClient())
        file_info = session.add_file("notes.txt", b"Useful session-only notes.")

        self.assertEqual(session.collection.count(), 1)
        self.assertTrue(session.delete_file(file_info["id"]))
        self.assertEqual(session.collection.count(), 0)
        self.assertFalse(session.delete_file(file_info["id"]))

    def test_clear_removes_all_files_and_vectors(self):
        session = RagSession(ollama_client=FakeOllamaClient())
        session.add_file("notes.txt", b"Useful session-only notes.")

        session.clear()

        self.assertEqual(session.collection.count(), 0)
        self.assertEqual(session.list_files(), [])

    def test_pdf_text_is_embedded_without_image_captioning(self):
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "This digital PDF contains enough text to bypass OCR and use document RAG.",
        )
        content = pdf.tobytes()
        pdf.close()
        client = FakeOllamaClient()
        session = RagSession(ollama_client=client)

        file_info = session.add_file("report.pdf", content)

        self.assertEqual(client.chat_calls, [])
        self.assertIn(
            "search_document: This digital PDF",
            client.embedded_inputs[0][0],
        )
        metadata = session.collection.get(
            where={"file_id": file_info["id"]},
            include=["metadatas"],
        )["metadatas"][0]
        self.assertEqual(metadata["location"], "page 1")

    def test_scanned_pdf_uses_ocr_text_for_document_embeddings(self):
        pdf = pymupdf.open()
        pdf.new_page()
        content = pdf.tobytes()
        pdf.close()
        client = FakeOllamaClient()

        class FakeOcrEngine:
            def __call__(self, image):
                return SimpleNamespace(txts=["Recognized scanned PDF text."])

        with patch.object(rag_core, "RapidOCR", return_value=FakeOcrEngine()):
            session = RagSession(ollama_client=client)
            session.add_file("scan.pdf", content)

        self.assertEqual(client.chat_calls, [])
        self.assertIn("Recognized scanned PDF text.", client.embedded_inputs[0][0])


if __name__ == "__main__":
    unittest.main()
