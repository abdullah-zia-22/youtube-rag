"""
Embed every transcript chunk with Ollama and store the index in PostgreSQL/pgvector.

Usage:
    python src/embeddings/embedder.py
    python src/embeddings/embedder.py --model bge-m3 --batch-size 16
    python src/embeddings/embedder.py --no-check            # skip the retrieval smoke test

Reads   data/chunks.json
Writes  PostgreSQL playlist_chunks  chunk metadata and pgvector embeddings
        PostgreSQL playlist_indexes model, settings and a fingerprint of chunks.json
        PostgreSQL embedding_cache   reusable embeddings for interrupted runs

Re-run this whenever you re-chunk so the standalone index matches chunks.json.
"""

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from src.retrieval.retriever import DEFAULT_HOST, RagError, check_ollama, embed_texts, file_sha256
from src.vectordb.vector_store import (
    VectorStoreError,
    get_cached_embeddings,
    initialize_vector_store,
    save_cached_embeddings,
    save_index,
)

load_dotenv()

DATA = Path("data")
CHUNKS_PATH = DATA / "chunks.json"
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5432/youtube_playlist_rag")
STANDALONE_INDEX_ID = "standalone"


def embed_all(texts: list[str], model: str, host: str, batch_size: int) -> tuple[np.ndarray, int]:
    parts, cached, started = [], 0, time.perf_counter()
    done_new = 0

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        batch_cache = get_cached_embeddings(DATABASE_URL, STANDALONE_INDEX_ID, model, batch)
        missing = [i for i, vector in enumerate(batch_cache) if vector is None]
        cached += len(batch) - len(missing)
        if missing:
            missing_texts = [batch[i] for i in missing]
            new_vectors = embed_texts(missing_texts, model, host)
            save_cached_embeddings(DATABASE_URL, STANDALONE_INDEX_ID, model, missing_texts, new_vectors)
            for position, vector in zip(missing, new_vectors, strict=True):
                batch_cache[position] = vector
            done_new += len(missing)

        if any(vector is None for vector in batch_cache):
            raise RagError("An embedding batch is missing vectors after cache lookup.")
        parts.append(np.stack([vector for vector in batch_cache if vector is not None]))
        if missing:
            elapsed = time.perf_counter() - started
            rate = done_new / elapsed
            remaining = (len(texts) - start - len(batch)) / rate if rate else 0
            print(f"\rEmbedded {start + len(batch)}/{len(texts)}  {rate:.1f} chunks/s  "
                  f"~{remaining / 60:.1f} min left   ", end="", flush=True)
        else:
            print(f"\rEmbedded {start + len(batch)}/{len(texts)} (cached)        ", end="", flush=True)

    print()
    return np.vstack(parts), cached


def smoke_test(vectors: np.ndarray, chunks: list[dict], model: str, host: str, n: int = 8) -> None:
    """Search with the opening words of a few chunks. They should come back near the top."""
    rng = random.Random(0)
    picks = rng.sample(range(len(chunks)), min(n, len(chunks)))
    queries = [" ".join(chunks[i]["text"].split()[:25]) for i in picks]
    query_vectors = embed_texts(queries, model, host)

    hits = 0
    for i, q in zip(picks, query_vectors):
        top3 = np.argsort(-(vectors @ q))[:3]
        # neighbouring chunks of the same video overlap in text, so they count as a hit too
        ok = any(chunks[j]["video_id"] == chunks[i]["video_id"]
                 and abs(chunks[j]["chunk_index"] - chunks[i]["chunk_index"]) <= 1 for j in top3)
        hits += ok
    print(f"Smoke test: {hits}/{len(picks)} chunks were found in the top 3 when searching with their own opening words.")
    if hits < len(picks) * 0.75:
        print("  That is lower than expected. Check the model name and look at a few chunks with "
              "`python src/chunking/chunker.py --sample 5`.")


def main():
    ap = argparse.ArgumentParser(description="Embed chunks and build the search index.")
    ap.add_argument("--model", default="bge-m3", help="Ollama embedding model")
    ap.add_argument("--host", default=os.getenv("OLLAMA_HOST", DEFAULT_HOST))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-check", action="store_true", help="skip the retrieval smoke test")
    args = ap.parse_args()

    if not CHUNKS_PATH.exists():
        raise SystemExit("data/chunks.json not found. Run src/chunking/chunker.py first.")
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if not chunks:
        raise SystemExit("data/chunks.json is empty.")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise SystemExit("Duplicate chunk IDs in data/chunks.json.")

    initialize_vector_store(DATABASE_URL)
    check_ollama(args.host, [args.model])
    print(f"Embedding {len(chunks)} chunks with '{args.model}' (batch size {args.batch_size})")

    started = time.perf_counter()
    vectors, cached = embed_all([c["embed_text"] for c in chunks], args.model, args.host, args.batch_size)
    elapsed = time.perf_counter() - started

    if vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
        raise SystemExit("Something went wrong: the vector count does not match the chunk count.")
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "vectors should have unit length"

    stats_path = DATA / "chunk_stats.json"
    settings = json.loads(stats_path.read_text(encoding="utf-8")).get("settings") if stats_path.exists() else None
    manifest = {
        "model": args.model,
        "dimensions": int(vectors.shape[1]),
        "n_chunks": len(chunks),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunks_sha256": file_sha256(CHUNKS_PATH),
        "chunk_settings": settings,
        "batch_size": args.batch_size,
        "embed_seconds": round(elapsed, 1),
        "chunks_from_cache": cached,
    }
    save_index(DATABASE_URL, STANDALONE_INDEX_ID, chunks, vectors, manifest)

    size_mb = vectors.nbytes / 1024 / 1024
    print(f"\nSaved {len(chunks)} vectors of {vectors.shape[1]} dimensions ({size_mb:.1f} MB) "
          f"to pgvector index '{STANDALONE_INDEX_ID}'.")
    print(f"Time: {elapsed:.0f} s ({cached} chunks came from the cache)")

    if not args.no_check:
        smoke_test(vectors, chunks, args.model, args.host)
    print("\nThe web app stores each playlist as a separate pgvector index.")


if __name__ == "__main__":
    try:
        main()
    except (RagError, VectorStoreError) as exc:
        raise SystemExit(f"Error: {exc}")
