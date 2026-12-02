"""PostgreSQL/pgvector persistence and exact cosine-similarity search."""

import hashlib

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb


class VectorStoreError(RuntimeError):
    """A PostgreSQL or pgvector operation failed."""


def _connect(database_url: str):
    connection = psycopg.connect(database_url)
    register_vector(connection)
    return connection


def initialize_vector_store(database_url: str) -> None:
    try:
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS playlist_indexes (
                    playlist_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    chunks_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    chunk_settings JSONB NOT NULL DEFAULT '{}'::jsonb
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS playlist_chunks (
                    playlist_id TEXT NOT NULL REFERENCES playlist_indexes(playlist_id) ON DELETE CASCADE,
                    chunk_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    video_position INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    start_sec DOUBLE PRECISION NOT NULL,
                    end_sec DOUBLE PRECISION NOT NULL,
                    link TEXT NOT NULL,
                    text TEXT NOT NULL,
                    n_words INTEGER NOT NULL,
                    embedding vector NOT NULL,
                    PRIMARY KEY (playlist_id, chunk_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    playlist_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    embedding vector NOT NULL,
                    PRIMARY KEY (playlist_id, model, cache_key)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS playlist_chunks_playlist_id_idx
                ON playlist_chunks (playlist_id)
            """)
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not initialize PostgreSQL/pgvector: {exc}") from exc


def check_vector_store(database_url: str) -> None:
    try:
        with psycopg.connect(database_url) as connection:
            row = connection.execute(
                """
                SELECT
                    EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector'),
                    to_regclass('playlist_indexes'),
                    to_regclass('playlist_chunks'),
                    to_regclass('embedding_cache')
                """
            ).fetchone()
    except psycopg.Error as exc:
        raise VectorStoreError(f"Cannot connect to PostgreSQL: {exc}") from exc
    if not row[0]:
        raise VectorStoreError("The pgvector extension is not enabled in the configured database.")
    if row[1] is None or row[2] is None or row[3] is None:
        raise VectorStoreError("The pgvector tables are not initialized. Index a playlist to create them.")


def _embedding_cache_key(model: str, text: str) -> str:
    return hashlib.sha256((model + "\x00" + text).encode("utf-8")).hexdigest()


def get_cached_embeddings(database_url: str, playlist_id: str, model: str,
                           texts: list[str]) -> list[np.ndarray | None]:
    keys = [_embedding_cache_key(model, text) for text in texts]
    if not keys:
        return []
    try:
        with _connect(database_url) as connection:
            rows = connection.execute(
                """
                SELECT cache_key, embedding
                FROM embedding_cache
                WHERE playlist_id = %s AND model = %s AND cache_key = ANY(%s)
                """,
                (playlist_id, model, keys),
            ).fetchall()
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not read the pgvector embedding cache: {exc}") from exc
    cached = {key: vector for key, vector in rows}
    return [cached.get(key) for key in keys]


def save_cached_embeddings(database_url: str, playlist_id: str, model: str,
                           texts: list[str], vectors: np.ndarray) -> None:
    if len(texts) != len(vectors):
        raise VectorStoreError("Text and cached embedding counts do not match.")
    try:
        with _connect(database_url) as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO embedding_cache (playlist_id, model, cache_key, embedding)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (playlist_id, model, cache_key) DO NOTHING
                    """,
                    [
                        (playlist_id, model, _embedding_cache_key(model, text), np.asarray(vector, dtype=np.float32))
                        for text, vector in zip(texts, vectors, strict=True)
                    ],
                )
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not save the pgvector embedding cache: {exc}") from exc


def get_index_manifest(database_url: str, playlist_id: str) -> dict | None:
    try:
        with psycopg.connect(database_url) as connection:
            row = connection.execute(
                """
                SELECT model, dimensions, n_chunks, chunks_sha256, created_at, chunk_settings
                FROM playlist_indexes
                WHERE playlist_id = %s
                """,
                (playlist_id,),
            ).fetchone()
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not read the pgvector index: {exc}") from exc
    if row is None:
        return None
    return {
        "model": row[0],
        "dimensions": row[1],
        "n_chunks": row[2],
        "chunks_sha256": row[3],
        "created_at": row[4],
        "chunk_settings": row[5],
    }


def save_index(database_url: str, playlist_id: str, chunks: list[dict],
               vectors: np.ndarray, manifest: dict) -> None:
    if vectors.ndim != 2 or len(chunks) != len(vectors):
        raise VectorStoreError("Chunk and embedding counts do not match.")
    if manifest["n_chunks"] != len(chunks) or manifest["dimensions"] != vectors.shape[1]:
        raise VectorStoreError("Index manifest dimensions do not match the saved vectors.")
    if not np.isfinite(vectors).all():
        raise VectorStoreError("Embeddings contain invalid numeric values.")

    try:
        with _connect(database_url) as connection:
            connection.execute(
                """
                INSERT INTO playlist_indexes
                    (playlist_id, model, dimensions, n_chunks, chunks_sha256, created_at, chunk_settings)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (playlist_id) DO UPDATE SET
                    model = EXCLUDED.model,
                    dimensions = EXCLUDED.dimensions,
                    n_chunks = EXCLUDED.n_chunks,
                    chunks_sha256 = EXCLUDED.chunks_sha256,
                    created_at = EXCLUDED.created_at,
                    chunk_settings = EXCLUDED.chunk_settings
                """,
                (
                    playlist_id,
                    manifest["model"],
                    manifest["dimensions"],
                    manifest["n_chunks"],
                    manifest["chunks_sha256"],
                    manifest["created_at"],
                    Jsonb(manifest.get("chunk_settings") or {}),
                ),
            )
            connection.execute("DELETE FROM playlist_chunks WHERE playlist_id = %s", (playlist_id,))
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO playlist_chunks
                        (playlist_id, chunk_id, video_id, title, video_position, chunk_index,
                         start_sec, end_sec, link, text, n_words, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            playlist_id,
                            chunk["chunk_id"],
                            chunk["video_id"],
                            chunk["title"],
                            chunk["position"],
                            chunk["chunk_index"],
                            chunk["start_sec"],
                            chunk["end_sec"],
                            chunk["link"],
                            chunk["text"],
                            chunk["n_words"],
                            np.asarray(vector, dtype=np.float32),
                        )
                        for chunk, vector in zip(chunks, vectors, strict=True)
                    ],
                )
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not save embeddings to pgvector: {exc}") from exc


def search_chunks(database_url: str, playlist_id: str, query_vector: np.ndarray) -> list[dict]:
    try:
        with _connect(database_url) as connection:
            rows = connection.execute(
                """
                SELECT chunk_id, video_id, title, video_position, chunk_index,
                       start_sec, end_sec, link, text, n_words,
                       1 - (embedding <=> %s) AS score
                FROM playlist_chunks
                WHERE playlist_id = %s
                ORDER BY embedding <=> %s
                """,
                (np.asarray(query_vector, dtype=np.float32), playlist_id,
                 np.asarray(query_vector, dtype=np.float32)),
            ).fetchall()
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not search pgvector embeddings: {exc}") from exc

    fields = (
        "chunk_id", "video_id", "title", "position", "chunk_index",
        "start_sec", "end_sec", "link", "text", "n_words", "score",
    )
    return [dict(zip(fields, row, strict=True)) for row in rows]


def delete_index(database_url: str, playlist_id: str) -> None:
    try:
        with psycopg.connect(database_url) as connection:
            connection.execute("DELETE FROM playlist_indexes WHERE playlist_id = %s", (playlist_id,))
            connection.execute("DELETE FROM embedding_cache WHERE playlist_id = %s", (playlist_id,))
    except psycopg.Error as exc:
        raise VectorStoreError(f"Could not delete the pgvector index: {exc}") from exc
