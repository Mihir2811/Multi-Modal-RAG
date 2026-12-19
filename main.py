import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import config
from rag_core import RagSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app):
    app.state.rag = RagSession()
    yield
    app.state.rag.clear()


app = FastAPI(title="Multi-Modal RAG System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class QuestionRequest(BaseModel):
    question: str


def get_session(request: Request):
    session = getattr(request.app.state, "rag", None)
    if session is None:
        raise HTTPException(status_code=503, detail="The document session is not ready.")
    return session


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status(request: Request):
    session = get_session(request)
    files = session.list_files()
    return {
        "files": files,
        "file_count": len(files),
        "chunk_count": session.collection.count(),
        "embedding_model": config.EMBEDDING_MODEL,
        "generation_model": config.GENERATION_MODEL,
        "vision_model": config.VISION_MODEL,
    }


@app.post("/api/upload")
async def upload_files(request: Request, files: list[UploadFile] = File(...)):
    session = get_session(request)
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one file.")

    results = []
    for upload in files:
        name = Path(upload.filename or "").name
        try:
            content = await upload.read(config.MAX_UPLOAD_BYTES + 1)
            result = await run_in_threadpool(session.add_file, name, content)
            results.append({"status": "ok", **result})
        except ValueError as error:
            results.append({"status": "error", "name": name, "error": str(error)})
        except Exception as error:
            logger.exception("Could not process uploaded file %s", name)
            results.append({
                "status": "error",
                "name": name,
                "error": str(error),
            })
        finally:
            await upload.close()
    return {"results": results}


@app.post("/api/chat")
async def chat(payload: QuestionRequest, request: Request):
    session = get_session(request)
    try:
        return await run_in_threadpool(session.answer, payload.question)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        logger.error("Question answering failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.delete("/api/files/{file_id}")
def delete_file(file_id: str, request: Request):
    session = get_session(request)
    if not session.delete_file(file_id):
        raise HTTPException(status_code=404, detail="The selected file is not in this session.")
    return {"status": "ok"}


@app.post("/api/reset")
def reset_session(request: Request):
    get_session(request).clear()
    return {"status": "ok"}
