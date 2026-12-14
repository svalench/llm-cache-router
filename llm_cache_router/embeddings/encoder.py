from __future__ import annotations

import asyncio
import hashlib
import importlib
import threading
from typing import Any, Protocol

import numpy as np


class EncoderProtocol(Protocol):
    def encode(self, text: str) -> np.ndarray: ...


class SentenceEncoder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, local_only: bool = False) -> None:
        try:
            module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise RuntimeError(
                "Install llm-cache-router[semantic] or set exact_match=True"
            ) from exc
        self._model: Any = (
            module.SentenceTransformer(model_name, local_files_only=True, device="cpu")
            if local_only
            else module.SentenceTransformer(model_name)
        )

    def encode(self, text: str) -> np.ndarray:
        embedding = self._model.encode([text], normalize_embeddings=True)[0]
        return np.array(embedding, dtype=np.float32)


class HashingEncoder:
    """
    Лёгкий deterministic encoder без внешних зависимостей для локальной разработки и тестов.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dimension, dtype=np.float32)
        if not text:
            return vec
        for token in text.lower().split():
            idx = (
                int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % self._dimension
            )
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm


class AsyncEncoder:
    """Load the selected model lazily and serialize its use outside the event loop."""

    def __init__(self, model_name: str, *, model: EncoderProtocol | None = None):
        self.model_name = model_name
        self._lock = threading.Lock()
        self._model: EncoderProtocol | None = model

    def _encode(self, text: str) -> np.ndarray:
        with self._lock:
            if self._model is None:
                self._model = (
                    HashingEncoder()
                    if self.model_name == "hash"
                    else SentenceEncoder(self.model_name)
                )
            vector = self._model.encode(text)
            if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                raise ValueError("Invalid embedding")
            return vector

    async def encode(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self._encode, text)
