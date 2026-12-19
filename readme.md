# Multi-Modal RAG System

A single-page, local document and image question-answering app. Upload files,
embed their text or image descriptions into an in-memory Chroma vector
database, and ask questions answered by a local Ollama language model.

## What it supports

- PDF, DOCX, TXT, Markdown, PNG, JPG/JPEG, and WebP files (20 MB maximum each)
- Automatic OCR for scanned or image-only PDF pages
- Local image descriptions with a vision model
- Vector retrieval with source citations in answers
- Removing one file and its vectors, or clearing the entire session
- GOV.UK Frontend CSS styling, including FAQs, contact, privacy, and about details

## PDF-to-RAG flow

PDFs use the document RAG pipeline; they are not sent through the image
captioning model:

1. PyMuPDF extracts text from each PDF page.
2. Pages with fewer than 30 extracted characters are rendered and passed to
   RapidOCR; the recognized text is used directly without writing an output
   file.
3. Extracted page text is split into 350-word chunks with 60 words of overlap.
4. The text chunks are embedded with `nomic-embed-text` and stored in the
   session's in-memory Chroma collection with the filename and page number.
5. A question is embedded, the nearest chunks are retrieved, and the text
   model answers from those excerpts with source citations.

The vision model is used only for uploaded image files. It captions each image;
that caption is then embedded as searchable text.

## Requirements

- Python 3.10 or later
- Ollama installed and running
- The configured Ollama models available locally

The defaults are `nomic-embed-text` for embeddings, `llama3.2:1b` for answers,
and `moondream` for image descriptions. Download them once:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2:1b
ollama pull moondream
```

## Install and run on Windows

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

## Session data and privacy

The app creates a fresh Chroma **ephemeral** database each time it starts.
Uploaded file bytes are processed in memory and are not saved to an upload
folder. Vectors are removed when a file is removed or the session is cleared;
the entire index is discarded when the server stops. Chat history stays in the
browser page and is cleared by refreshing or resetting the session.

Ollama runs locally by default. If `OLLAMA_HOST` is configured to a remote
server, document content and questions are sent to that server for model
processing. The GOV.UK Frontend stylesheet is loaded from jsDelivr.

## Configuration

Set environment variables before starting the server to change model names:

```powershell
$env:RAG_EMBEDDING_MODEL = "nomic-embed-text"
$env:RAG_GENERATION_MODEL = "llama3.2:1b"
$env:RAG_VISION_MODEL = "moondream"
$env:OLLAMA_HOST = "http://localhost:11434"
```

## Project layout

- `main.py` — FastAPI entry point, lifecycle, UI and API routes
- `rag_core.py` — file extraction, OCR, image captioning, embedding, retrieval, and session cleanup
- `config.py` — model names, limits, and chunk/retrieval settings
- `static/` — single-page GOV.UK-styled interface
- `tests/` — focused tests for chunking and session cleanup

The earlier project folders remain available as source material; run this
consolidated app from the project root using `main.py`.
