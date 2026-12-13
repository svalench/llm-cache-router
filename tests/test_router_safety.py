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
