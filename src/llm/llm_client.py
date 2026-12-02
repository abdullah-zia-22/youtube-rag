"""Ollama client helpers used by the RAG pipeline."""

from src.retrieval.retriever import (
    DEFAULT_HOST,
    OllamaError,
    RagError,
    check_ollama,
    embed_texts,
    stream_chat,
)


__all__ = [
    "DEFAULT_HOST",
    "OllamaError",
    "RagError",
    "check_ollama",
    "embed_texts",
    "stream_chat",
]
