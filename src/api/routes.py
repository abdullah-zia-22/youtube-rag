"""
YouTube Playlist RAG web app: paste a playlist link, it is indexed in the background,
then ask questions and jump to the exact moment in the videos.

Run:
    pip install -r requirements.txt
    ollama pull bge-m3 && ollama pull llama3.2
    celery -A src.celery_app:celery_app worker --loglevel=INFO --pool=prefork --concurrency=1
    uvicorn src.api.routes:app --host 127.0.0.1 --port 8000
Open http://127.0.0.1:8000
Requires PostgreSQL with the pgvector extension and Redis for Celery.

Settings (environment variables, all optional):
    LLM_MODEL=llama3.2   EMBED_MODEL=bge-m3   OLLAMA_HOST=http://localhost:11434
    NUM_CTX=4096         MAX_VIDEOS=300       FETCH_DELAY=2.0       DATA_DIR=data/playlists
    CELERY_BROKER_URL=redis://localhost:6379/0
    CELERY_RESULT_BACKEND=redis://localhost:6379/1

There is no login, so keep it on 127.0.0.1. Do not expose it to the internet as it is.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kombu.exceptions import OperationalError

from src.celery_app import celery_app
from src.pipeline import (PLAYLIST_ID_RE, Busy, Manager, NotFound, NotReady, QueueUnavailable,
                      parse_playlist_id, settings_from_env, summarize)
from src.retrieval.retriever import Config, RagError, check_ollama, run_query
from src.vectordb.vector_store import VectorStoreError, check_vector_store, initialize_vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("playlist_rag")

BASE_DIR = Path(__file__).resolve().parents[2]
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
NUM_CTX = int(os.getenv("NUM_CTX", "4096"))

settings = settings_from_env()
manager = Manager(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        initialize_vector_store(settings.database_url)
    except VectorStoreError as exc:
        log.warning("PostgreSQL/pgvector initialization failed: %s", exc)
    manager.start()
    yield


app = FastAPI(title="YouTube Playlist RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class AddPlaylist(BaseModel):
    url: str = Field(max_length=500)
    limit: int | None = Field(default=None, ge=1, le=1000, description="Only index the first N videos")
    force: bool = Field(default=False, description="Re-run an already indexed playlist (picks up new videos)")
    retry_failed: bool = Field(default=False, description="Try videos that had no captions again")


class ResumeRequest(BaseModel):
    retry_failed: bool = False


class AskRequest(BaseModel):
    playlist_id: str
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


def valid_id(pid: str) -> str:
    if not PLAYLIST_ID_RE.match(pid):
        raise HTTPException(status_code=404, detail="Playlist not found.")
    return pid


# --------------------------------------------------------------------------
# Pages and health
# --------------------------------------------------------------------------
@app.get("/")
def index_page():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    problems: list[str] = []
    for model in (settings.embed_model, LLM_MODEL):
        try:
            check_ollama(settings.host, [model])
        except RagError as exc:
            if str(exc) not in problems:
                problems.append(str(exc))
    try:
        check_vector_store(settings.database_url)
    except VectorStoreError as exc:
        problems.append(str(exc))
    try:
        if not celery_app.control.ping(timeout=1):
            problems.append("No Celery worker is available. Start the worker to index playlists.")
    except OperationalError as exc:
        problems.append(f"Cannot reach the Celery Redis broker: {type(exc).__name__}.")
    return {"ok": not problems, "problems": problems, "embed_model": settings.embed_model,
            "llm_model": LLM_MODEL, "max_videos": settings.max_videos}


# --------------------------------------------------------------------------
# Playlists
# --------------------------------------------------------------------------
@app.get("/api/playlists")
def list_playlists():
    return {"playlists": manager.summaries()}


@app.post("/api/playlists", status_code=202)
def add_playlist(req: AddPlaylist):
    try:
        pid = parse_playlist_id(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        meta, started = manager.submit(pid, limit=req.limit, force=req.force, retry_failed=req.retry_failed)
    except Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except QueueUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"playlist": summarize(meta), "already_indexed": not started}


@app.get("/api/playlists/{pid}")
def get_playlist(pid: str):
    try:
        return manager.get(valid_id(pid))
    except NotFound:
        raise HTTPException(status_code=404, detail="Playlist not found.")


@app.post("/api/playlists/{pid}/cancel")
def cancel_playlist(pid: str):
    try:
        return summarize(manager.cancel(valid_id(pid)))
    except NotFound:
        raise HTTPException(status_code=404, detail="Playlist not found.")


@app.post("/api/playlists/{pid}/resume", status_code=202)
def resume_playlist(pid: str, req: ResumeRequest | None = None):
    pid = valid_id(pid)
    try:
        previous = manager.get(pid)
        meta, _ = manager.submit(pid, limit=previous.get("limit"), force=True,
                                 retry_failed=bool(req and req.retry_failed))
    except NotFound:
        raise HTTPException(status_code=404, detail="Playlist not found.")
    except Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except QueueUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return summarize(meta)


@app.delete("/api/playlists/{pid}")
def delete_playlist(pid: str):
    try:
        manager.delete(valid_id(pid))
    except NotFound:
        raise HTTPException(status_code=404, detail="Playlist not found.")
    except Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"deleted": pid}


# --------------------------------------------------------------------------
# Asking
# --------------------------------------------------------------------------
def source_card(n: int, chunk: dict, cited: bool = False) -> dict:
    text = chunk["text"]
    return {
        "n": n, "video_id": chunk["video_id"], "title": chunk["title"],
        "start_sec": chunk["start_sec"], "end_sec": chunk["end_sec"], "link": chunk["link"],
        "score": round(chunk["score"], 3), "cited": cited,
        "snippet": text[:260] + ("..." if len(text) > 260 else ""),
    }


def to_wire(event: dict) -> dict:
    kind = event["type"]
    if kind == "retrieved":
        return {"type": "retrieved", "best_score": round(event["best_score"], 3), "count": len(event["chunks"])}
    if kind == "not_found":
        return {"type": "not_found", "text": event["text"], "best_score": round(event["best_score"], 3),
                "closest": [source_card(i, c) for i, c in enumerate(event.get("closest", []), start=1)]}
    if kind == "done":
        return {"type": "done", "answer": event["answer"], "stats": event["stats"], "warnings": event["warnings"],
                "sources": [source_card(i, c, i in event["cited"]) for i, c in enumerate(event["used"], start=1)]}
    return event  # token


@app.post("/api/ask")
def ask(req: AskRequest):
    pid = valid_id(req.playlist_id)
    try:
        index = manager.get_index(pid)
    except NotFound:
        raise HTTPException(status_code=404, detail="Playlist not found.")
    except NotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except RagError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    cfg = Config(llm=LLM_MODEL, host=settings.host, top_k=req.top_k, min_score=req.min_score, num_ctx=NUM_CTX)

    def stream():
        closest: list[dict] = []
        try:
            check_ollama(cfg.host, [index.manifest["model"], cfg.llm])
            for event in run_query(req.question.strip(), index, cfg):
                if event["type"] == "retrieved":
                    closest = event["chunks"][:3]
                elif event["type"] == "not_found":
                    event["closest"] = closest
                yield json.dumps(to_wire(event)) + "\n"
        except RagError as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
        except Exception:
            log.exception("ask failed")
            yield json.dumps({"type": "error", "message": "Something went wrong while answering. See the server log."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
