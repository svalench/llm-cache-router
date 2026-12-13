import asyncio
import json

import httpx
import pytest
import pytest_asyncio

from llm_cache_router import CacheConfig, LLMRouter, RoutingStrategy

pytestmark = pytest.mark.asyncio
MODEL = "gpt-4o-mini"
MESSAGES = [{"role": "user", "content": "Explain how caching works."}]


@pytest_asyncio.fixture
async def offline_router(monkeypatch):
    calls = []

    async def simulate(client, request, **kwargs):
        body = json.loads(request.content)
        calls.append(body)
        await asyncio.sleep(0.01)
        if body.get("stream"):
            # Clean HTTP EOF but missing finish_reason and [DONE].
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": "complete"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", simulate)
    async with LLMRouter(
        providers={"openai": {"api_key": "mock", "models": [MODEL]}},
        cache=CacheConfig(exact_match=True, embedding_model="hash"),
        strategy=RoutingStrategy.FASTEST_FIRST,
    ) as router:
        yield router, calls


@pytest.mark.parametrize("changed", [{"max_tokens": 500}, {"temperature": 0.9}])
async def test_generation_options_are_isolated(offline_router, changed):
    router, calls = offline_router
    options = dict(temperature=0.0, max_tokens=5)
    await router.complete(MESSAGES, MODEL, **options)
    second = await router.complete(MESSAGES, MODEL, **(options | changed))
    assert not second.cache_hit
    assert len(calls) == 2


async def test_unfinished_stream_is_not_replayed(offline_router):
    router, calls = offline_router
    try:
        async for _ in router.stream(MESSAGES, MODEL):
            pass
    except (RuntimeError, httpx.TransportError):
        pass  # Rejecting an incomplete stream is acceptable.
    result = await router.complete(MESSAGES, MODEL)
    assert not result.cache_hit, result.content
    assert len(calls) == 2


async def test_budget_is_checked_before_network(offline_router):
    from llm_cache_router.cost.tracker import BudgetExceededError, CostTracker

    router, calls = offline_router
    router._cost_tracker = CostTracker({"daily_usd": 0.00001})
    with pytest.raises(BudgetExceededError):
        await router.complete(MESSAGES, MODEL)
    assert not calls


async def test_minimax_and_unknown_prices():
    from llm_cache_router.cost.tracker import BudgetExceededError, CostTracker
    from llm_cache_router.models import TokenUsage

    tracker = CostTracker({"daily_usd": 3})
    assert await tracker.record(
        "minimax", "MiniMax-M2.5", TokenUsage(input_tokens=1000000, output_tokens=100000)
    ) == pytest.approx(0.42)
    with pytest.raises(BudgetExceededError):
        with tracker.reserve("unknown", "unknown", MESSAGES, 10):
            pytest.fail("unpriced request")


async def test_concurrent_budget_reservations(offline_router):
    from llm_cache_router.cost.tracker import BudgetExceededError, CostTracker

    router, calls = offline_router
    router._cost_tracker = CostTracker({"daily_usd": 0.001})
    results = await asyncio.gather(
        *(router.complete(MESSAGES, MODEL, temperature=i / 10) for i in range(2)),
        return_exceptions=True,
    )
    assert len(calls) == 1
    assert sum(isinstance(r, BudgetExceededError) for r in results) == 1
    assert router._cost_tracker._reserved == 0


async def test_same_prompt_in_parallel_needs_one_provider_call(offline_router):
    router, calls = offline_router
    results = await asyncio.gather(*(router.complete(MESSAGES, MODEL) for _ in range(20)))
    assert all(r.content == "complete" for r in results)
    assert len(calls) == 1, f"20 simultaneous requests made {len(calls)} provider calls"


async def test_tenants_user_and_bypass(offline_router):
    router, calls = offline_router
    for tenant, user in [("a", "u"), ("b", "u"), ("a", "v"), (None, None)]:
        assert not (
            await router.complete(MESSAGES, MODEL, tenant_id=tenant, user_id=user)
        ).cache_hit
        assert (await router.complete(MESSAGES, MODEL, tenant_id=tenant, user_id=user)).cache_hit
    assert not (await router.complete(MESSAGES, MODEL, cache=False)).cache_hit
    assert len(calls) == 5


async def test_semantic_history_is_strict(offline_router):
    router, calls = offline_router
    router._config.exact_match = False
    router._config.threshold = 0.01
    for lang in ["French", "Spanish"]:
        messages = [{"role": "system", "content": lang}, *MESSAGES]
        assert not (await router.complete(messages, MODEL)).cache_hit
    assert len(calls) == 2


async def test_follower_cancellation_isolated(offline_router):
    router, calls = offline_router
    leader = asyncio.create_task(router.complete(MESSAGES, MODEL))
    follower = asyncio.create_task(router.complete(MESSAGES, MODEL))
    await asyncio.sleep(0)
    follower.cancel()
    with pytest.raises(asyncio.CancelledError):
        await follower
    assert (await leader).content == "complete"
    assert not router._flights
    assert len(calls) == 1


async def test_redis_exact_without_scan_or_vectors(monkeypatch):
    from test_redis_cache import FakeAsyncRedis

    from llm_cache_router import LLMResponse
    from llm_cache_router.cache.redis import RedisSemanticCache

    fake = FakeAsyncRedis()
    backend = RedisSemanticCache(CacheConfig(exact_match=True), redis_client=fake)

    async def reject(*args):
        pytest.fail("unexpected scan or embedding")

    monkeypatch.setattr(fake, "zrange", reject)
    monkeypatch.setattr(backend._encoder, "encode", reject)
    await backend.set(
        MESSAGES, LLMResponse(content="ok", provider_used="p", model_used="m"), scope="a"
    )
    assert (await backend.get(MESSAGES, scope="b"))[0] is None
    assert (await backend.get(MESSAGES, scope="a"))[0].response.content == "ok"


async def test_dynamic_embedding_off_event_loop(monkeypatch):
    import threading

    import numpy as np

    from llm_cache_router import LLMResponse
    from llm_cache_router.cache.memory import InMemorySemanticCache

    thread = threading.get_ident()

    class Encoder:
        def __init__(self, name):
            assert threading.get_ident() != thread

        def encode(self, text):
            assert threading.get_ident() != thread
            return np.array([0, 1, 0], dtype=np.float32)

    monkeypatch.setattr("llm_cache_router.embeddings.encoder.SentenceEncoder", Encoder)
    backend = InMemorySemanticCache(CacheConfig(exact_match=False, embedding_model="fake"))
    await backend.set(MESSAGES, LLMResponse(content="ok", provider_used="p", model_used="m"))
    assert backend._dimension == 3
    assert (await backend.get(MESSAGES))[0].response.content == "ok"
