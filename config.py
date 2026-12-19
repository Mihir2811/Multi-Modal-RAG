import os

EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
GENERATION_MODEL = os.getenv("RAG_GENERATION_MODEL", "llama3.2:1b")
VISION_MODEL = os.getenv("RAG_VISION_MODEL", "moondream")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

CHUNK_SIZE = 350
CHUNK_OVERLAP = 60
TOP_K = 4
MAX_DISTANCE = 0.65
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".markdown", ".docx",
    ".png", ".jpg", ".jpeg", ".webp",
}
