from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_redis_cache import FakeAsyncRedis

import llm_cache_router.cache.memory as memory_module
from llm_cache_router.cache.memory import InMemorySemanticCache
from llm_cache_router.cache.qdrant import QdrantSemanticCache
from llm_cache_router.cache.redis import RedisSemanticCache
from llm_cache_router.embeddings.encoder import EmbeddingError, HashingEncoder
from llm_cache_router.models import CacheConfig, LLMResponse, Message


class SlowDeterministicEncoder:
    def __init__(self, dimension: int, delay_sec: float = 0.08) -> None:
        self._inner = HashingEncoder(dimension=dimension)
        self._delay_sec = delay_sec

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def encode(self, text: str) -> np.ndarray:
        time.sleep(self._delay_sec)
        return self._inner.encode(text)


class FailingRuntimeEncoder:
    def __init__(self, dimension: int = 64, fail: bool = False) -> None:
        self._inner = HashingEncoder(dimension=dimension)
        self.fail = fail

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def encode(self, text: str) -> np.ndarray:
        if self.fail:
            raise RuntimeError("encoder hardware failure")
        return self._inner.encode(text)


async def _measure_event_loop_ticks_during(coro) -> int:  # noqa: ANN001
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    try:
        await coro
    finally:
        done.set()
        await task
    return ticks


@pytest.mark.asyncio
async def test_memory_redis_qdrant_offload_slow_embeddings_without_blocking_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msgs: list[Message] = [{"role": "user", "content": "non blocking embedding test query"}]
    resp = LLMResponse(content="ok", provider_used="openai", model_used="gpt-4o-mini")

    mem = InMemorySemanticCache(
        CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        encoder=SlowDeterministicEncoder(dimension=64, delay_sec=0.1),
    )
    red = RedisSemanticCache(
        CacheConfig(backend="redis", min_query_length=1, embedding_model="hash"),
        redis_client=FakeAsyncRedis(),
        encoder=SlowDeterministicEncoder(dimension=64, delay_sec=0.1),
    )
    qdrant_client = pytest.importorskip("qdrant_client").AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(
        "llm_cache_router.cache.qdrant.AsyncQdrantClient", lambda **kwargs: qdrant_client
    )
    qdr = QdrantSemanticCache(
        CacheConfig(backend="qdrant", min_query_length=1, embedding_model="hash"),
        encoder=SlowDeterministicEncoder(dimension=64, delay_sec=0.1),
    )

    try:
        for backend in (mem, red, qdr):
            set_ticks = await _measure_event_loop_ticks_during(
                backend.set(msgs, resp, model="gpt-4o-mini")
            )
            get_ticks = await _measure_event_loop_ticks_during(
                backend.get(msgs, model="gpt-4o-mini")
            )
            assert set_ticks >= 3
            assert get_ticks >= 3
    finally:
        await qdr.close()


@pytest.mark.asyncio
async def test_failed_runtime_embeddings_raise_explicitly_without_false_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msgs: list[Message] = [{"role": "user", "content": "explicit embedding error check"}]
    resp = LLMResponse(content="ok", provider_used="openai", model_used="gpt-4o-mini")

    mem_enc = FailingRuntimeEncoder(dimension=64, fail=False)
    mem = InMemorySemanticCache(
        CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        encoder=mem_enc,
    )
    await mem.set(msgs, resp, model="gpt-4o-mini")
    mem_enc.fail = True
    with pytest.raises(EmbeddingError, match="Embedding generation failed"):
        await mem.get(msgs, model="gpt-4o-mini")

    red_enc = FailingRuntimeEncoder(dimension=64, fail=False)
    red = RedisSemanticCache(
        CacheConfig(backend="redis", min_query_length=1, embedding_model="hash"),
        redis_client=FakeAsyncRedis(),
        encoder=red_enc,
    )
    await red.set(msgs, resp, model="gpt-4o-mini")
    red_enc.fail = True
    with pytest.raises(EmbeddingError, match="Embedding generation failed"):
        await red.get(msgs, model="gpt-4o-mini")

    qdrant_client = pytest.importorskip("qdrant_client").AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(
        "llm_cache_router.cache.qdrant.AsyncQdrantClient", lambda **kwargs: qdrant_client
    )
    qdr_enc = FailingRuntimeEncoder(dimension=64, fail=False)
    qdr = QdrantSemanticCache(
        CacheConfig(backend="qdrant", min_query_length=1, embedding_model="hash"),
        encoder=qdr_enc,
    )
    try:
        await qdr.set(msgs, resp, model="gpt-4o-mini")
        qdr_enc.fail = True
        with pytest.raises(EmbeddingError, match="Embedding generation failed"):
            await qdr.get(msgs, model="gpt-4o-mini")
    finally:
        await qdr.close()


@pytest.mark.parametrize("dimension", [64, 128, 384])
@pytest.mark.asyncio
async def test_all_backends_support_dynamic_embedding_dimensions(
    dimension: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    faiss_dims: list[int] = []

    class FakeFaissIndexFlatIP:
        def __init__(self, dim: int) -> None:
            faiss_dims.append(dim)
            self._dim = dim
            self._vecs: list[np.ndarray] = []

        @property
        def ntotal(self) -> int:
            return len(self._vecs)

        def add(self, arr: np.ndarray) -> None:
            for row in arr:
                assert row.shape == (self._dim,)
                self._vecs.append(row)

        def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert query.shape == (1, self._dim)
            mat = np.vstack(self._vecs)
            scores = (mat @ query[0]).astype(np.float32)
            order = np.argsort(scores)[::-1][:k]
            return scores[order][None, :], order[None, :]

    monkeypatch.setattr(
        memory_module,
        "faiss",
        SimpleNamespace(IndexFlatIP=FakeFaissIndexFlatIP),
    )

    msgs: list[Message] = [{"role": "user", "content": f"dynamic dimension {dimension} test"}]
    resp = LLMResponse(content=f"ok-{dimension}", provider_used="openai", model_used="gpt-4o-mini")

    mem = InMemorySemanticCache(
        CacheConfig(
            backend="memory",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=dimension,
        )
    )
    mem._use_faiss = True  # noqa: SLF001
    mem._rebuild_index()  # noqa: SLF001
    await mem.set(msgs, resp, model="gpt-4o-mini")
    mem_hit, mem_score = await mem.get(msgs, model="gpt-4o-mini")
    assert mem_hit is not None
    assert mem_score is not None and mem_score >= 0.99
    assert len(mem_hit.embedding) == dimension
    assert all(d == dimension for d in faiss_dims)

    red = RedisSemanticCache(
        CacheConfig(
            backend="redis",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=dimension,
        ),
        redis_client=FakeAsyncRedis(),
    )
    await red.set(msgs, resp, model="gpt-4o-mini")
    red_hit, _ = await red.get(msgs, model="gpt-4o-mini")
    assert red_hit is not None
    assert len(red_hit.embedding) == dimension

    qdrant_client = pytest.importorskip("qdrant_client").AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(
        "llm_cache_router.cache.qdrant.AsyncQdrantClient", lambda **kwargs: qdrant_client
    )
    qdr = QdrantSemanticCache(
        CacheConfig(
            backend="qdrant",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=dimension,
            qdrant_collection=f"dim_{dimension}",
        )
    )
    try:
        await qdr.set(msgs, resp, model="gpt-4o-mini")
        qdr_hit, _ = await qdr.get(msgs, model="gpt-4o-mini")
        assert qdr_hit is not None
        info = await qdrant_client.get_collection(f"dim_{dimension}")
        assert info.config.params.vectors.size == dimension
    finally:
        await qdr.close()


@pytest.mark.asyncio
async def test_qdrant_raises_on_incompatible_existing_collection_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qdrant_client = pytest.importorskip("qdrant_client").AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(
        "llm_cache_router.cache.qdrant.AsyncQdrantClient", lambda **kwargs: qdrant_client
    )
    msgs: list[Message] = [{"role": "user", "content": "qdrant mismatch check"}]
    resp = LLMResponse(content="ok", provider_used="openai", model_used="gpt-4o-mini")

    cache_64 = QdrantSemanticCache(
        CacheConfig(
            backend="qdrant",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=64,
            qdrant_collection="shared_col",
        )
    )
    await cache_64.set(msgs, resp, model="gpt-4o-mini")

    cache_128 = QdrantSemanticCache(
        CacheConfig(
            backend="qdrant",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=128,
            qdrant_collection="shared_col",
        )
    )
    try:
        with pytest.raises(EmbeddingError, match="incompatible with encoder dimension 128"):
            await cache_128.get(msgs, model="gpt-4o-mini")
    finally:
        await cache_128.close()


@pytest.mark.asyncio
async def test_redis_skips_mismatched_dimension_entries_safely() -> None:
    fake_redis = FakeAsyncRedis()
    msgs: list[Message] = [{"role": "user", "content": "redis dim mismatch check"}]
    resp = LLMResponse(content="old-64", provider_used="openai", model_used="gpt-4o-mini")

    cache_64 = RedisSemanticCache(
        CacheConfig(
            backend="redis",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=64,
            redis_namespace="dim_mix",
        ),
        redis_client=fake_redis,
    )
    await cache_64.set(msgs, resp, model="gpt-4o-mini")

    cache_128 = RedisSemanticCache(
        CacheConfig(
            backend="redis",
            min_query_length=1,
            embedding_model="hash",
            embedding_dimension=128,
            redis_namespace="dim_mix",
        ),
        redis_client=fake_redis,
    )
    hit, score = await cache_128.get(msgs, model="gpt-4o-mini")
    assert hit is None
    assert score is None


def test_configured_embedding_dimension_mismatch_raises() -> None:
    with pytest.raises(EmbeddingError, match="does not match encoder dimension"):
        InMemorySemanticCache(
            CacheConfig(backend="memory", embedding_model="hash", embedding_dimension=128),
            encoder=HashingEncoder(dimension=64),
        )
