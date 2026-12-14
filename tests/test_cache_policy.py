import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_cache_router import CacheConfig, LLMRouter, build_prometheus_metrics
from llm_cache_router.cost.tracker import BudgetExceededError
from llm_cache_router.models import WarmupEntry

MODEL = "gpt-4o-mini"
Q = [{"role": "user", "content": "Test question about discounts"}]


def router(policy="bypass", budget=None, **cfg):
    return LLMRouter(
        {"openai": {"api_key": "test", "models": [MODEL], "retry_base_delay": 0}},
        cache=CacheConfig(exact_match=True, on_error=policy, **cfg),
        strategy="fastest_first",
        budget=budget,
    )


def fake(monkeypatch, fail_first=False):
    calls = []

    async def send(client, request, **kwargs):
        calls.append(request)
        await asyncio.sleep(0.005)
        if fail_first and len(calls) == 1:
            return httpx.Response(503, request=request)
        if kwargs.get("stream"):
            return httpx.Response(
                200,
                request=request,
                text='data: {"choices":[{"delta":{"content":"yes"},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls


async def request(r, stream=False, **kw):
    if stream:
        chunks = [c async for c in r.stream(Q, MODEL, **kw)]
        assert sum(c.is_final for c in chunks) == 1
        assert "".join(c.delta for c in chunks) == "yes"
        return chunks[-1]
    result = await r.complete(Q, MODEL, **kw)
    assert result.content == "yes"
    return result


@pytest.mark.parametrize("stream", [True, False])
async def test_cold_batch_then_hit_and_bypass(stream, monkeypatch):
    calls = fake(monkeypatch)
    async with router() as r:
        results = await asyncio.gather(
            *(request(r, stream if i == 0 else i % 2 == 0) for i in range(20))
        )
        assert [o.cache_source for o in results] == ["provider"] + ["coalesced"] * 19
        assert all((o.input_tokens, o.output_tokens) == (12, 3) for o in results)
        s = r.stats()
        assert (
            s.exact_hits,
            s.semantic_hits,
            s.coalesced_requests,
            s.provider_calls,
            s.lookup_misses,
        ) == (0, 0, 19, 1, 1)
        assert s.lookup_hit_rate == 0 and s.cache_hits == 19
        assert s.cache_saved_usd == 0
        assert s.coalesced_saved_usd == pytest.approx(19 * results[0].cost_usd)
        assert (await request(r, not stream)).cache_source == "exact"
        assert (await request(r, stream, cache=False)).cache_source == "bypass"
        s = r.stats()
        assert len(calls) == s.provider_calls == 2 and s.lookup_hit_rate == 0.5
        assert s.cache_bypasses == 1 and s.exact_hits == 1 and s.lookup_misses == 1
        assert s.cache_saved_usd == pytest.approx(results[0].cost_usd)
        assert 0 <= s.latency_p50_ms <= s.latency_p95_ms
        output = build_prometheus_metrics(r)
        for key in [
            "coalesced_requests_total 19.0",
            "exact_hits_total 1.0",
            "provider_calls_total 2.0",
            "lookup_hit_rate 0.5",
            "latency_p95_ms",
        ]:
            assert "llm_router_" + key in output
        assert Q[0]["content"] not in output


@pytest.mark.parametrize("stream", [False, True])
async def test_retry_attempts(monkeypatch, stream):
    calls = fake(monkeypatch, True)
    async with router() as r:
        await request(r, stream)
        assert len(calls) == r.stats().provider_calls == 2


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("backend", ["redis", "qdrant"])
@pytest.mark.parametrize("operation", ["get", "set"])
async def test_unavailable_store(monkeypatch, backend, stream, operation):
    dependency = pytest.importorskip("redis" if backend == "redis" else "qdrant_client")
    if backend == "qdrant":
        monkeypatch.setattr(
            "llm_cache_router.cache.qdrant.AsyncQdrantClient",
            lambda **kw: dependency.AsyncQdrantClient(location=":memory:"),
        )
    calls = fake(monkeypatch)
    async with router(backend=backend, budget={"daily_usd": 1}) as r:
        error = TimeoutError("fixture")
        if backend == "qdrant":
            from qdrant_client.http.exceptions import ResponseHandlingException

            error = ResponseHandlingException(httpx.ReadTimeout("fixture"))
        else:
            from redis.exceptions import ConnectionError

            error = ConnectionError("fixture")
        get = AsyncMock(return_value=(None, None))
        put = AsyncMock()
        monkeypatch.setattr(r._cache, "get", get)
        monkeypatch.setattr(r._cache, "set", put)
        (get if operation == "get" else put).side_effect = error
        a, b = await asyncio.gather(request(r, stream), request(r, not stream))
        assert a.cache_source == "cache_error" and b.cache_source == "coalesced"
        assert a.cost_usd > 0 and b.cost_usd == 0
        s = r.stats()
        assert s.cache_errors == 1 and s.cache_read_errors == int(operation == "get")
        assert s.cache_write_errors == int(operation == "set")
        assert s.provider_calls == len(calls) == 1
        assert s.total_cost_usd == round(a.cost_usd, 6)
        assert not r._flights and r._cost_tracker._reserved == 0
        assert put.await_count == int(operation == "set")


@pytest.mark.parametrize("operation", ["get", "set"])
@pytest.mark.parametrize("stream", [False, True])
async def test_strict_cache_error(monkeypatch, operation, stream):
    calls = fake(monkeypatch)
    async with router("raise") as r:
        monkeypatch.setattr(r._cache, operation, AsyncMock(side_effect=TimeoutError()))
        with pytest.raises(TimeoutError):
            await request(r, stream)
        assert r.stats().cache_errors == 1 and len(calls) == int(operation == "set")


async def test_read_deadline_budget_and_warmup(monkeypatch):
    calls = fake(monkeypatch)

    async def hang(*a, **kw):
        await asyncio.Event().wait()

    async with router(operation_timeout=0.01, budget={"daily_usd": 0}) as r:
        monkeypatch.setattr(r._cache, "get", hang)
        with pytest.raises(BudgetExceededError):
            await asyncio.wait_for(request(r), 1)
        assert r.stats().cache_read_errors == 1 and not calls
    async with router(operation_timeout=0.01) as r:
        monkeypatch.setattr(r._cache, "set", hang)
        result = await r.warmup([WarmupEntry(messages=Q, model=MODEL)])
        assert result["failed"] == 1 and result["warmed"] == 0


@pytest.mark.parametrize(
    "error", [PermissionError(), ValueError(), asyncio.CancelledError(), BudgetExceededError()]
)
async def test_do_not_swallow(monkeypatch, error):
    calls = fake(monkeypatch)
    async with router() as r:
        monkeypatch.setattr(r._cache, "get", AsyncMock(side_effect=error))
        with pytest.raises(type(error)):
            await request(r)
        assert not calls and not r._flights


async def test_redis_credentials_never_bypassed(monkeypatch):
    auth = pytest.importorskip("redis.exceptions").AuthenticationError
    calls = fake(monkeypatch)
    async with router(backend="redis", operation_timeout=0.1) as r:
        monkeypatch.setattr(r._cache._redis, "get", AsyncMock(side_effect=auth()))
        with pytest.raises(auth):
            await request(r)
        assert not calls


async def test_semantic_and_unpriced(monkeypatch):
    fake(monkeypatch)
    async with LLMRouter(
        {"openai": {"api_key": "test", "models": ["custom"]}},
        cache=CacheConfig(embedding_model="hash", exact_match=False),
    ) as r:
        await r.complete([{"role": "user", "content": "test alpha beta"}], "custom")
        result = await r.complete([{"role": "user", "content": "test beta alpha"}], "custom")
        assert result.cache_source == "semantic"
        assert r.stats().semantic_hits == r.stats().unknown_cost_requests == 1
        assert not result.cost_known


@pytest.mark.parametrize(
    "opts", [{"operation_timeout": 0}, {"operation_timeout": float("inf")}, {"on_error": "ignore"}]
)
def test_bad_cache_settings(opts):
    with pytest.raises(ValueError):
        CacheConfig(**opts)
