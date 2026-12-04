from __future__ import annotations

import asyncio
import hashlib
import importlib
import logging
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

_sentence_transformers: Any | None
try:
    _sentence_transformers = importlib.import_module("sentence_transformers")
except ImportError:  # pragma: no cover
    _sentence_transformers = None

if _sentence_transformers is None:  # pragma: no cover
    sentence_transformer_class: Any | None = None
else:
    sentence_transformer_class = _sentence_transformers.SentenceTransformer


class EmbeddingError(RuntimeError):
    """Raised when embedding initialization, generation, or dimension validation fails."""


class EncoderProtocol(Protocol):
    def encode(self, text: str) -> np.ndarray: ...


class SentenceEncoder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        if sentence_transformer_class is None:  # pragma: no cover
            raise RuntimeError("sentence-transformers is not installed")
        self._model: Any = sentence_transformer_class(model_name)
        self._dimension = self._detect_dimension()

    def _detect_dimension(self) -> int:
        getter = getattr(self._model, "get_sentence_embedding_dimension", None)
        if callable(getter):
            dim = getter()
            if isinstance(dim, int) and dim > 0:
                return dim
        probe = np.asarray(self.encode("dimension probe"), dtype=np.float32)
        if probe.ndim != 1 or probe.shape[0] <= 0:
            raise EmbeddingError("SentenceEncoder produced an invalid embedding shape")
        return int(probe.shape[0])

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, text: str) -> np.ndarray:
        embedding = self._model.encode([text], normalize_embeddings=True)[0]
        return np.array(embedding, dtype=np.float32)


class HashingEncoder:
    """
    Лёгкий deterministic encoder без внешних зависимостей для локальной разработки и тестов.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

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


def resolve_encoder_dimension(
    encoder: EncoderProtocol,
    configured_dimension: int | None = None,
) -> int:
    """Resolve and validate the vector dimension of an encoder."""
    dim_attr = getattr(encoder, "dimension", None)
    if isinstance(dim_attr, int) and dim_attr > 0:
        resolved = dim_attr
    else:
        try:
            probe = np.asarray(encoder.encode("dimension probe"), dtype=np.float32)
        except Exception as exc:
            raise EmbeddingError(f"Failed to probe encoder dimension: {exc}") from exc
        if probe.ndim != 1 or probe.shape[0] <= 0:
            raise EmbeddingError(f"Invalid embedding shape from encoder: {probe.shape}")
        resolved = int(probe.shape[0])

    if configured_dimension is not None:
        if configured_dimension <= 0:
            raise EmbeddingError("embedding_dimension must be a positive integer")
        if resolved != configured_dimension:
            raise EmbeddingError(
                f"Configured embedding_dimension={configured_dimension} does not match "
                f"encoder dimension={resolved}"
            )
    return resolved


def build_encoder(
    embedding_model: str,
    *,
    embedding_dimension: int | None = None,
    allow_hash_fallback: bool = False,
    encoder: EncoderProtocol | None = None,
) -> tuple[EncoderProtocol, int]:
    """Instantiate or validate an encoder and return ``(encoder, dimension)``."""
    if encoder is not None:
        dim = resolve_encoder_dimension(encoder, embedding_dimension)
        return encoder, dim

    default_dim = embedding_dimension if embedding_dimension is not None else 384
    if default_dim <= 0:
        raise EmbeddingError("embedding_dimension must be a positive integer")

    if embedding_model == "hash":
        hash_encoder = HashingEncoder(default_dim)
        return hash_encoder, hash_encoder.dimension

    try:
        sentence_encoder = SentenceEncoder(embedding_model)
    except Exception as exc:
        if allow_hash_fallback:
            logger.warning(
                "Falling back to HashingEncoder after failing to load '%s': %s",
                embedding_model,
                exc,
            )
            fallback = HashingEncoder(default_dim)
            return fallback, fallback.dimension
        raise EmbeddingError(
            f"Failed to initialize embedding model '{embedding_model}': {exc}"
        ) from exc

    dim = resolve_encoder_dimension(sentence_encoder, embedding_dimension)
    return sentence_encoder, dim


async def encode_text_async(
    encoder: EncoderProtocol,
    text: str,
    *,
    expected_dimension: int,
) -> np.ndarray:
    """Run synchronous ``encoder.encode`` in a worker thread and validate the result."""
    try:
        raw = await asyncio.to_thread(encoder.encode, text)
    except Exception as exc:
        raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    vec = np.asarray(raw, dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != expected_dimension:
        raise EmbeddingError(
            f"Embedding vector shape {vec.shape} does not match expected ({expected_dimension},)"
        )
    if not bool(np.all(np.isfinite(vec))):
        raise EmbeddingError("Embedding vector contains non-finite values")
    return vec
