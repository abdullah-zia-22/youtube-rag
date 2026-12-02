"""
Ingestion pipeline for the web app: turn a YouTube playlist into a searchable index, in the background.

    list the playlist -> download captions -> clean + chunk -> embed -> ready

Every playlist gets its own folder, data/playlists/<playlist_id>/, so you can index several
playlists and ask each one separately. Work is saved as it goes (captions per video, embeddings
per batch). Celery runs the work outside the web server process.

This module reuses the code from the ingestion, chunking, and retrieval packages.
"""

import copy
import json
import logging
import os
import random
import re
import shutil
import threading
import time
from uuid import uuid4
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from src.chunking.chunker import build_chunks, clean_segments
from src.ingestion.loader import fetch_one
from src.retrieval.retriever import DEFAULT_HOST, RagError, check_ollama, embed_texts, file_sha256, load_index
from src.vectordb.vector_store import (
    delete_index,
    get_cached_embeddings,
    get_index_manifest,
    save_cached_embeddings,
    save_index,
)

log = logging.getLogger("playlist_rag")

PLAYLIST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
HIDDEN_TITLES = {"[Private video]", "[Deleted video]"}
PERMANENT = {"no_captions", "unavailable"}   # not retried unless asked to
ACTIVE = {"queued", "running"}


class Busy(Exception):
    """The playlist is already being indexed."""


class NotFound(Exception):
    pass


class NotReady(Exception):
    """The playlist has no finished index yet."""


class QueueUnavailable(Exception):
    """Celery could not accept an indexing task."""


@dataclass
class Settings:
    data_dir: Path = Path("data/playlists")
    database_url: str = "postgresql://localhost:5432/youtube_playlist_rag"
    host: str = DEFAULT_HOST
    embed_model: str = "bge-m3"
    languages: tuple = ("en", "en-US", "en-GB")
    fetch_delay: float = 2.0       # seconds between caption requests (be polite to YouTube)
    retry_wait: float = 5.0        # base wait before retrying a failed request
    max_videos: int = 300          # hard cap per playlist
    chunk_words: int = 250
    overlap: float = 0.15
    batch_size: int = 16


def settings_from_env() -> Settings:
    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", "data/playlists")),
        database_url=os.getenv("DATABASE_URL", "postgresql://localhost:5432/youtube_playlist_rag"),
        host=os.getenv("OLLAMA_HOST", DEFAULT_HOST),
        embed_model=os.getenv("EMBED_MODEL", "bge-m3"),
        max_videos=int(os.getenv("MAX_VIDEOS", "300")),
        fetch_delay=float(os.getenv("FETCH_DELAY", "2.0")),
        retry_wait=float(os.getenv("RETRY_WAIT", "5.0")),
    )


# --------------------------------------------------------------------------
# Input handling. Never pass what the user typed to yt-dlp: build the URL from a validated ID.
# --------------------------------------------------------------------------
def parse_playlist_id(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError("Paste a YouTube playlist link.")

    if "/" not in text and "." not in text:                      # a bare playlist ID
        candidate = text
    else:
        parsed = urlparse(text if "://" in text else "https://" + text)
        if (parsed.hostname or "").lower() not in YOUTUBE_HOSTS:
            raise ValueError("That is not a YouTube link. Use a link like https://www.youtube.com/playlist?list=PL...")
        values = parse_qs(parsed.query).get("list")
        if not values:
            raise ValueError("This link has no playlist in it. Open the playlist page and copy that link (it contains list=...).")
        candidate = values[0]

    if not PLAYLIST_ID_RE.match(candidate):
        raise ValueError("That does not look like a valid playlist ID.")
    if candidate.startswith("RD"):
        raise ValueError("YouTube Mix playlists are generated on the fly and are not supported. Use a normal playlist.")
    return candidate


def canonical_url(playlist_id: str) -> str:
    return f"https://www.youtube.com/playlist?list={playlist_id}"


def list_playlist_info(playlist_id: str, limit: int):
    """Return (title, videos) without downloading anything."""
    from yt_dlp import YoutubeDL

    opts = {"extract_flat": True, "skip_download": True, "quiet": True, "no_warnings": True}
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(canonical_url(playlist_id), download=False)

    videos = []
    for position, entry in enumerate(info.get("entries") or [], start=1):
        if not entry or not VIDEO_ID_RE.match(str(entry.get("id") or "")):
            continue
        videos.append({
            "position": position,
            "id": entry["id"],
            "title": entry.get("title") or entry["id"],
            "duration": entry.get("duration"),
            "url": f"https://www.youtube.com/watch?v={entry['id']}",
        })
    return (info.get("title") or playlist_id), videos[:limit]


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class Workspace:
    def __init__(self, root: Path, playlist_id: str):
        self.dir = Path(root) / playlist_id
        self.raw = self.dir / "raw"
        self.index = self.dir / "index"
        self.legacy_cache = self.dir / "embed_cache"
        self.meta_path = self.dir / "playlist.json"
        self.failures_path = self.dir / "failures.json"
        self.chunks_path = self.dir / "chunks.json"
        self.cancel_path = self.dir / "cancel.requested"


# --------------------------------------------------------------------------
# API-facing playlist storage and Celery task dispatch
# --------------------------------------------------------------------------
class Manager:
    def __init__(self, settings: Settings):
        self.s = settings
        self.s.data_dir = Path(settings.data_dir)
        self.lock = threading.RLock()
        self.metas: dict[str, dict] = {}

    def start(self) -> None:
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.metas.clear()
        for folder in self.s.data_dir.iterdir():
            meta = read_json(folder / "playlist.json") if folder.is_dir() else None
            if meta and PLAYLIST_ID_RE.match(folder.name):
                self.metas[folder.name] = meta

    def ws(self, pid: str) -> Workspace:
        if not PLAYLIST_ID_RE.match(pid):
            raise NotFound(pid)
        return Workspace(self.s.data_dir, pid)

    def _save(self, pid: str) -> None:
        meta = self.metas[pid]
        meta["updated_at"] = _now()
        write_json(self.ws(pid).meta_path, meta)

    def _set(self, pid: str, **fields) -> None:
        with self.lock:
            current = read_json(self.ws(pid).meta_path)
            if current is None:
                raise NotFound(pid)
            current.update(fields)
            self.metas[pid] = current
            self._save(pid)

    def submit(self, pid: str, limit=None, force=False, retry_failed=False):
        """Persist the job, then ask Celery to run it."""
        with self.lock:
            meta = read_json(self.ws(pid).meta_path)
            if meta and meta["status"] in ACTIVE:
                raise Busy("This playlist is already being indexed.")
            if meta and meta["status"] == "ready" and not force:
                self.metas[pid] = meta
                return copy.deepcopy(meta), False

            self.ws(pid).dir.mkdir(parents=True, exist_ok=True)
            self.ws(pid).cancel_path.unlink(missing_ok=True)
            cap = min(limit or self.s.max_videos, self.s.max_videos)
            if not meta:
                meta = {"id": pid, "url": canonical_url(pid), "title": pid, "created_at": _now(),
                        "videos": [], "stats": {}}
            meta.update(status="queued", stage="queued", message="Waiting to start...", limit=cap,
                        error=None, cancel_requested=False, task_id=str(uuid4()),
                        progress={"done": 0, "total": 0, "label": ""})
            self.metas[pid] = meta
            self._save(pid)
            try:
                from src.tasks import index_playlist

                index_playlist.apply_async(
                    args=(pid, retry_failed),
                    task_id=meta["task_id"],
                )
            except Exception as exc:
                self._set(
                    pid,
                    status="failed",
                    stage="failed",
                    error=f"Could not queue indexing task: {exc}",
                    message="Could not queue indexing task. Check Redis and the Celery worker.",
                )
                raise QueueUnavailable("Could not queue indexing task. Check Redis and the Celery worker.") from exc
            return copy.deepcopy(meta), True

    def cancel(self, pid: str) -> dict:
        with self.lock:
            meta = read_json(self.ws(pid).meta_path)
            if not meta:
                raise NotFound(pid)
            if meta["status"] == "queued":
                self.ws(pid).cancel_path.touch()
                self._set(pid, status="cancelled", cancel_requested=True,
                          message="Cancelled before it started.")
            elif meta["status"] == "running":
                self.ws(pid).cancel_path.touch()
                self._set(pid, cancel_requested=True, message="Stopping after the current step...")
            return self.get(pid)

    def delete(self, pid: str) -> None:
        with self.lock:
            meta = read_json(self.ws(pid).meta_path)
            if not meta:
                raise NotFound(pid)
            if meta["status"] in ACTIVE:
                raise Busy("Stop the indexing first, then delete.")
            folder = self.ws(pid).dir
            if folder.resolve().parent != self.s.data_dir.resolve():
                raise NotFound(pid)
            delete_index(self.s.database_url, pid)
            shutil.rmtree(folder, ignore_errors=True)
            self.metas.pop(pid, None)

    def get(self, pid: str) -> dict:
        with self.lock:
            meta = read_json(self.ws(pid).meta_path)
            if meta is None:
                raise NotFound(pid)
            self.metas[pid] = meta
            return copy.deepcopy(meta)

    def summaries(self) -> list[dict]:
        with self.lock:
            self.start()
            metas = sorted(self.metas.values(), key=lambda m: m.get("created_at", ""), reverse=True)
            return [summarize(m) for m in metas]

    def get_index(self, pid: str):
        meta = self.get(pid)
        if meta["status"] != "ready":
            raise NotReady("This playlist is not indexed yet.")
        ws = self.ws(pid)
        try:
            index = load_index(self.s.database_url, pid)
            self._remove_legacy_vectors(ws)
            return index
        except RagError as exc:
            legacy_index = ws.index
            vectors_path = legacy_index / "vectors.npy"
            if not vectors_path.exists():
                raise NotReady(f"No pgvector index exists for this playlist. Resume indexing to rebuild it.") from exc
            manifest = read_json(legacy_index / "manifest.json")
            legacy_meta = read_json(legacy_index / "meta.json")
            if not manifest or not legacy_meta:
                raise RagError("The previous NumPy index is incomplete and cannot be migrated.") from exc
            vectors = np.load(vectors_path)
            chunks = read_json(ws.chunks_path)
            can_reuse_chunks = (
                chunks
                and file_sha256(ws.chunks_path) == manifest.get("chunks_sha256")
                and len(chunks) == len(legacy_meta)
            )
            if not can_reuse_chunks:
                chunks = legacy_meta
            save_index(self.s.database_url, pid, chunks, vectors, manifest)
            if can_reuse_chunks:
                save_cached_embeddings(
                    self.s.database_url, pid, manifest["model"],
                    [chunk["embed_text"] for chunk in chunks], vectors,
                )
            self._remove_legacy_vectors(ws)
            return load_index(self.s.database_url, pid)

    @staticmethod
    def _remove_legacy_vectors(ws: Workspace) -> None:
        for path in (ws.index / "vectors.npy", ws.index / "meta.json", ws.index / "manifest.json"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove migrated NumPy index file %s", path, exc_info=True)
        if ws.legacy_cache.exists():
            try:
                shutil.rmtree(ws.legacy_cache)
            except OSError:
                log.warning("Could not remove legacy embedding cache %s", ws.legacy_cache, exc_info=True)


class PlaylistIndexer(Manager):
    """Run one playlist's ordered indexing stages inside a Celery worker."""

    def run_job(self, pid: str, retry_failed: bool = False, task_id: str | None = None) -> None:
        """Celery entry point. Run one playlist and persist each stage's progress."""
        try:
            meta = self.get(pid)
        except NotFound:
            return
        is_redelivery = meta["status"] == "running" and meta.get("task_id") == task_id
        if meta["status"] != "queued" and not is_redelivery:
            return
        if not is_redelivery:
            self._set(pid, status="running", cancel_requested=False)
        ws = self.ws(pid)
        started = time.time()
        try:
            self._set(pid, stage="checking", message="Checking that Ollama is running...")
            check_ollama(self.s.host, [self.s.embed_model])   # fail early, before touching YouTube

            videos = self._list(pid, ws, retry_failed)
            outcome = self._transcripts(pid, ws, videos)
            if outcome == "blocked":
                return self._set(pid, status="blocked", message=(
                    "YouTube is blocking requests from this IP address. Wait a few hours or switch network, "
                    "then click Resume. The captions already downloaded are kept."))
            if outcome == "cancelled":
                return self._cancelled(pid)

            n_chunks, clean_stats = self._chunk(pid, ws, videos)
            if n_chunks == 0:
                raise RagError("No usable captions were found in this playlist, so there is nothing to index. "
                               "These videos may have captions turned off.")
            if not self._embed(pid, ws):
                return self._cancelled(pid)

            self._ready(pid, videos, n_chunks, clean_stats, time.time() - started)
        except RagError as exc:
            self._set(pid, status="failed", stage="failed", error=str(exc), message=str(exc))
        except Exception as exc:  # unexpected: keep the details in the log, a short message in the UI
            log.exception("Indexing %s failed", pid)
            self._set(pid, status="failed", stage="failed", error=str(exc),
                      message=f"Something went wrong: {type(exc).__name__}: {exc}")

    def _cancelled(self, pid: str) -> None:
        self.ws(pid).cancel_path.unlink(missing_ok=True)
        self._set(pid, status="cancelled", cancel_requested=False,
                  message="Stopped. Finished work is kept. Click Resume to continue.")

    def _cancel_requested(self, pid: str) -> bool:
        return self.ws(pid).cancel_path.exists()

    def _wait_or_cancel(self, pid: str, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._cancel_requested(pid):
                return True
            time.sleep(min(0.25, remaining))
        return self._cancel_requested(pid)

    # ---- stage 1: list ----
    def _list(self, pid, ws, retry_failed):
        self._set(pid, stage="listing", message="Reading the playlist from YouTube...")
        limit = self.metas[pid]["limit"]
        title, videos = list_playlist_info(pid, limit)
        if not videos:
            raise RagError("No videos were found. Is the playlist private or empty?")

        ws.raw.mkdir(parents=True, exist_ok=True)
        failures = read_json(ws.failures_path, {})
        for v in videos:
            raw = read_json(ws.raw / f"{v['id']}.json")
            v.update(status="pending", caption=None, words=0, note="")
            if raw:
                v.update(status="ok", caption="auto" if raw.get("is_generated") else "human",
                         words=sum(len(s["text"].split()) for s in raw["segments"]))
            elif v["title"] in HIDDEN_TITLES:
                v.update(status="unavailable", note="Private or deleted video")
            elif not retry_failed and failures.get(v["id"], {}).get("reason") in PERMANENT:
                v.update(status=failures[v["id"]]["reason"], note=failures[v["id"]].get("note", ""))
        self._set(pid, title=title, videos=videos,
                  progress={"done": sum(v["status"] != "pending" for v in videos), "total": len(videos), "label": "videos"})
        return videos

    # ---- stage 2: captions ----
    def _transcripts(self, pid, ws, videos) -> str:
        failures = read_json(ws.failures_path, {})
        api = YouTubeTranscriptApi()

        def progress(message):
            done = sum(v["status"] != "pending" for v in videos)
            self._set(pid, stage="transcripts", videos=videos, message=message,
                      progress={"done": done, "total": len(videos), "label": "videos"})

        progress("Downloading captions...")
        for v in videos:
            if self._cancel_requested(pid):
                return "cancelled"
            if v["status"] != "pending":
                continue
            progress(f"Downloading captions: {v['title'][:70]}")

            for attempt in range(1, 4):
                try:
                    result = fetch_one(api, v["id"], list(self.s.languages))
                    base = {k: v[k] for k in ("position", "id", "title", "duration", "url")}
                    write_json(ws.raw / f"{v['id']}.json", {**base, **result, "fetched_at": _now()})
                    v.update(status="ok", caption="auto" if result["is_generated"] else "human",
                             words=sum(len(s["text"].split()) for s in result["segments"]))
                    failures.pop(v["id"], None)
                    break
                except (RequestBlocked, IpBlocked):
                    progress("Blocked by YouTube")
                    return "blocked"
                except (TranscriptsDisabled, NoTranscriptFound):
                    v.update(status="no_captions", note="No captions in the chosen language")
                    failures[v["id"]] = {"reason": "no_captions", "note": v["note"]}
                    break
                except VideoUnavailable:
                    v.update(status="unavailable", note="Video unavailable")
                    failures[v["id"]] = {"reason": "unavailable", "note": v["note"]}
                    break
                except Exception as exc:   # network hiccup: wait longer each time
                    if attempt == 3:
                        v.update(status="error", note=f"{type(exc).__name__}")
                        break
                    if self._wait_or_cancel(pid, self.s.retry_wait * 2 ** (attempt - 1)):
                        return "cancelled"

            write_json(ws.failures_path, failures)
            progress(f"Downloaded captions for {sum(x['status'] == 'ok' for x in videos)} videos")
            if self._wait_or_cancel(pid, self.s.fetch_delay + random.uniform(0, 0.5)):
                return "cancelled"
        return "ok"

    # ---- stage 3: clean + chunk ----
    def _chunk(self, pid, ws, videos):
        ordered_videos = sorted(videos, key=lambda x: x["position"])
        total_videos = len(ordered_videos)
        stats, chunks = defaultdict(int), []
        self._set(
            pid,
            stage="chunking",
            message="Preparing transcripts for chunking...",
            progress={"done": 0, "total": total_videos, "label": "videos"},
        )
        for done, v in enumerate(ordered_videos, start=1):
            self._set(
                pid,
                stage="chunking",
                message=f"Chunking video {done} of {total_videos}: {v['title'][:70]}",
                progress={"done": done - 1, "total": total_videos, "label": "videos"},
            )
            if v["status"] == "ok":
                record = read_json(ws.raw / f"{v['id']}.json")
                segments = clean_segments(record, stats)
                if segments:
                    chunks.extend(build_chunks(
                        record, segments, self.s.chunk_words, self.s.overlap, [], stats,
                    ))
            self._set(
                pid,
                stage="chunking",
                message=f"Chunked video {done} of {total_videos}: {v['title'][:70]}",
                progress={"done": done, "total": total_videos, "label": "videos"},
            )
        write_json(ws.chunks_path, chunks)
        return len(chunks), dict(stats)

    # ---- stage 4: embed ----
    def _embed(self, pid, ws) -> bool:
        chunks = read_json(ws.chunks_path)
        sha = file_sha256(ws.chunks_path)
        self._set(
            pid,
            stage="embedding",
            message=f"Preparing to embed {len(chunks)} chunks...",
            progress={"done": 0, "total": len(chunks), "label": "chunks"},
        )
        if self._index_is_current(pid, sha):
            self._set(
                pid,
                message="The existing embedding index is up to date.",
                progress={"done": len(chunks), "total": len(chunks), "label": "chunks"},
            )
            return True

        batches = self._embed_batches(pid, chunks)
        if batches is None:
            return False

        vectors = np.vstack(batches).astype(np.float32)
        self._save_index(pid, chunks, vectors, sha)
        return True

    def _index_is_current(self, pid: str, chunks_sha256: str) -> bool:
        manifest = get_index_manifest(self.s.database_url, pid)
        return bool(
            manifest
            and manifest.get("chunks_sha256") == chunks_sha256
            and manifest.get("model") == self.s.embed_model
        )

    def _embed_batches(self, pid: str, chunks: list[dict]) -> list[np.ndarray] | None:
        texts = [chunk["embed_text"] for chunk in chunks]
        batches = []
        for start in range(0, len(texts), self.s.batch_size):
            if self._cancel_requested(pid):
                return None
            batch = texts[start:start + self.s.batch_size]
            end = start + len(batch)
            self._set(
                pid,
                stage="embedding",
                message=f"Embedding chunks {start + 1}-{end} of {len(texts)}...",
                progress={"done": start, "total": len(texts), "label": "chunks"},
            )
            cached = get_cached_embeddings(self.s.database_url, pid, self.s.embed_model, batch)
            missing = [i for i, vector in enumerate(cached) if vector is None]
            if missing:
                missing_texts = [batch[i] for i in missing]
                new_vectors = embed_texts(missing_texts, self.s.embed_model, self.s.host)
                save_cached_embeddings(
                    self.s.database_url, pid, self.s.embed_model, missing_texts, new_vectors,
                )
                for position, vector in zip(missing, new_vectors, strict=True):
                    cached[position] = vector
            if any(vector is None for vector in cached):
                raise RagError("An embedding batch is missing vectors after cache lookup.")
            batches.append(np.stack([vector for vector in cached if vector is not None]))
            done = start + len(batch)
            self._set(pid, stage="embedding", message=f"Embedding chunks: {done} of {len(texts)}",
                      progress={"done": done, "total": len(texts), "label": "chunks"})
        return None if self._cancel_requested(pid) else batches

    def _save_index(self, pid: str, chunks: list[dict], vectors: np.ndarray,
                    chunks_sha256: str) -> None:
        manifest = {
            "model": self.s.embed_model,
            "dimensions": int(vectors.shape[1]),
            "n_chunks": len(chunks),
            "created_at": _now(),
            "chunks_sha256": chunks_sha256,
            "chunk_settings": {"chunk_words": self.s.chunk_words, "overlap": self.s.overlap},
        }
        save_index(self.s.database_url, pid, chunks, vectors, manifest)
        self._remove_legacy_vectors(self.ws(pid))

    # ---- done ----
    def _ready(self, pid, videos, n_chunks, clean_stats, seconds) -> None:
        count = lambda status: sum(v["status"] == status for v in videos)  # noqa: E731
        manifest = get_index_manifest(self.s.database_url, pid)
        if manifest is None:
            raise RagError(f"The pgvector index for playlist {pid} was not saved.")
        stats = {
            "videos_total": len(videos), "videos_indexed": count("ok"),
            "videos_skipped": len(videos) - count("ok"),
            "no_captions": count("no_captions"), "unavailable": count("unavailable"), "errors": count("error"),
            "human_captions": sum(v["caption"] == "human" for v in videos),
            "auto_captions": sum(v["caption"] == "auto" for v in videos),
            "chunks": n_chunks,
            "index_mb": round(manifest["n_chunks"] * manifest["dimensions"] * 4 / 1024 / 1024, 2),
            "build_seconds": round(seconds), "cleaning": clean_stats,
        }
        self._set(pid, status="ready", stage="done", stats=stats, error=None, videos=videos,
                  message="Ready. Ask a question.",
                  progress={"done": len(videos), "total": len(videos), "label": "videos"})


def summarize(meta: dict) -> dict:
    """The small version of a playlist record used in lists (no per-video table)."""
    videos = meta.get("videos", [])
    return {
        "id": meta["id"], "title": meta.get("title", meta["id"]), "status": meta["status"],
        "stage": meta.get("stage"), "message": meta.get("message", ""), "progress": meta.get("progress"),
        "stats": meta.get("stats", {}), "created_at": meta.get("created_at"), "limit": meta.get("limit"),
        "videos_total": len(videos), "videos_ok": sum(v.get("status") == "ok" for v in videos),
    }
