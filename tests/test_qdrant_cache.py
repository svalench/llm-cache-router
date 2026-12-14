from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import llm_cache_router.cache.qdrant as qdrant_module
from llm_cache_router.models import CacheConfig, LLMResponse


class FakeDistance:
    COSINE = "cosine"


class FakeVectorParams:
    def __init__(self, size: int, distance: str) -> None:
        self.size = size
        self.distance = distance


class FakePointStruct:
    def __init__(self, id: str, vector: list[float], payload: dict) -> None:  # noqa: A002
        self.id = id
        self.vector = vector
        self.payload = payload


class FakeAsyncQdrantClient:
    def __init__(self, url: str, api_key: str | None = None) -> None:
        self.url = url
        self.api_key = api_key
        self.collections: dict[str, list[dict]] = {}
        self.closed = False

    async def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    async def create_collection(
        self, collection_name: str, vectors_config: FakeVectorParams
    ) -> None:
        del vectors_config
        self.collections.setdefault(collection_name, [])

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        with_payload: bool,
        score_threshold: float | None = None,
        query_filter: dict | None = None,
    ) -> list[SimpleNamespace]:
        del with_payload
        points = self.collections.get(collection_name, [])
        ranked: list[tuple[float, dict]] = []
        for point in points:
            if query_filter is not None and isinstance(query_filter, dict):
                expected_model = query_filter.get("model")
                if expected_model is not None and point["payload"].get("model") != expected_model:
                    continue
            score = self._cosine(query_vector, point["vector"])
            if score_threshold is not None and score < score_threshold:
                continue
            ranked.append((score, point))
        ranked.sort(key=lambda item: item[0], reverse=True)
        top_items = ranked[:limit]
        return [
            SimpleNamespace(id=point["id"], score=score, payload=point["payload"])
            for score, point in top_items
        ]

    async def set_payload(self, collection_name: str, payload: dict, points: list[str]) -> None:
        point_ids = set(points)
        for point in self.collections.get(collection_name, []):
            if point["id"] in point_ids:
                point["payload"].update(payload)

    async def upsert(self, collection_name: str, points: list[FakePointStruct]) -> None:
        storage = self.collections.setdefault(collection_name, [])
        for point in points:
            storage.append({"id": point.id, "vector": point.vector, "payload": dict(point.payload)})

    async def delete(self, collection_name: str, points_selector: dict) -> None:
        assert points_selector == {"filter": {"must": []}}
        self.collections[collection_name].clear()

    async def count(self, collection_name: str, exact: bool = True) -> SimpleNamespace:
        del exact
        return SimpleNamespace(count=len(self.collections.get(collection_name, [])))

    async def close(self) -> None:
        self.closed = True

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


@pytest.mark.asyncio
async def test_qdrant_cache_unit_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
    monkeypatch.setattr(qdrant_module, "Distance", FakeDistance)
    monkeypatch.setattr(qdrant_module, "VectorParams", FakeVectorParams)
    monkeypatch.setattr(qdrant_module, "PointStruct", FakePointStruct)

    monkeypatch.setattr(qdrant_module, "Filter", dict)
    monkeypatch.setattr(qdrant_module, "FilterSelector", dict)
    monkeypatch.setattr(qdrant_module, "FieldCondition", dict)
    monkeypatch.setattr(qdrant_module, "MatchValue", dict)
    cache = qdrant_module.QdrantSemanticCache(
        CacheConfig(
            backend="qdrant",
            threshold=0.7,
            min_query_length=1,
            embedding_model="hash",
            qdrant_collection="test_qdrant_cache",
        )
    )
    messages = [{"role": "user", "content": "qdrant cache test"}]
    response = LLMResponse(content="ok", provider_used="openai", model_used="gpt-4o-mini")

    await cache.set(messages, response)
    entry, score = await cache.get(messages)

    assert entry is not None
    assert score is not None
    assert score >= 0.99
    assert entry.hit_count == 1
    assert cache.stats()["total_vectors"] == 1

    await cache.clear()
    cleared_entry, _ = await cache.get(messages)
    assert cleared_entry is None
    assert cache.stats()["total_vectors"] == 0

    await cache.close()
    assert cache._client.closed is True


@pytest.mark.asyncio
async def test_qdrant_cache_model_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", FakeAsyncQdrantClient)
    monkeypatch.setattr(qdrant_module, "Distance", FakeDistance)
    monkeypatch.setattr(qdrant_module, "VectorParams", FakeVectorParams)
    monkeypatch.setattr(qdrant_module, "PointStruct", FakePointStruct)
    monkeypatch.setattr(qdrant_module, "Filter", dict)
    monkeypatch.setattr(qdrant_module, "FieldCondition", dict)
    monkeypatch.setattr(qdrant_module, "MatchValue", dict)

    original_build_filter = qdrant_module.QdrantSemanticCache._build_query_filter

    def _fake_build_query_filter(self, model: str | None, query_text: str | None, scope: str):
        del query_text
        if model is None:
            return None
        return {"model": model}

    monkeypatch.setattr(
        qdrant_module.QdrantSemanticCache,
        "_build_query_filter",
        _fake_build_query_filter,
    )

    cache = qdrant_module.QdrantSemanticCache(
        CacheConfig(
            backend="qdrant",
            threshold=0.7,
            min_query_length=1,
            embedding_model="hash",
            qdrant_collection="test_qdrant_model_scope",
        )
    )
    messages = [{"role": "user", "content": "qdrant model isolation test"}]
    response = LLMResponse(content="ok", provider_used="openai", model_used="gpt-4o")

    await cache.set(messages, response, model="gpt-4o")
    cross_model, _ = await cache.get(messages, model="gpt-4o-mini")
    assert cross_model is None

    same_model, score = await cache.get(messages, model="gpt-4o")
    assert same_model is not None
    assert score is not None
    assert score >= 0.99

    monkeypatch.setattr(
        qdrant_module.QdrantSemanticCache,
        "_build_query_filter",
        original_build_filter,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,dimension,expected", [(409, 1, None), (409, 7, ValueError), (500, 1, RuntimeError)]
)
async def test_concurrent_collection_creation_checks_schema(
    monkeypatch, status, dimension, expected
):
    class ConcurrentClient(FakeAsyncQdrantClient):
        async def create_collection(self, **kwargs):
            error = RuntimeError("create failed")
            error.status_code = status
            raise error

        async def get_collection(self, name):
            vectors = SimpleNamespace(size=dimension)
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    monkeypatch.setattr(qdrant_module, "AsyncQdrantClient", ConcurrentClient)
    monkeypatch.setattr(qdrant_module, "Distance", FakeDistance)
    monkeypatch.setattr(qdrant_module, "VectorParams", FakeVectorParams)
    backend = qdrant_module.QdrantSemanticCache(CacheConfig(exact_match=True))
    if expected is not None:
        with pytest.raises(expected):
            await backend._ensure_collection()
        assert not backend._collection_ready
    else:
        await backend._ensure_collection()
        assert backend._collection_ready
    await backend.close()
