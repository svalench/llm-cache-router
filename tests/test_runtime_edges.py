"""Regression checks for normal completion, contention and cancellation."""

import asyncio
import json
from contextlib import aclosing
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from llm_cache_router import CacheConfig, LLMResponse, LLMRouter, LLMStreamChunk
from llm_cache_router.cost.tracker import BudgetExceededError
from llm_cache_router.models import WarmupEntry
from llm_cache_router.providers.base import IncompleteStreamError
from llm_cache_router.warmup import load_warmup_entries

pytestmark = pytest.mark.asyncio
MODEL = "gpt-4o-mini"
MSG = [{"role": "user", "content": "A question about the service"}]
PROVIDERS = {"openai": {"api_key": "test", "models": [MODEL], "retry_base_delay": 0}}


def reply(text="done"):
    return LLMResponse(
        content=text, provider_used="openai", model_used=MODEL, input_tokens=20, output_tokens=10
    )


def chunk(text, final=False):
    return LLMStreamChunk(
        delta=text,
        is_final=final,
        provider_used="openai",
        model_used=MODEL,
        input_tokens=20,
        output_tokens=10,
    )


@pytest_asyncio.fixture
async def client(monkeypatch):
    async with LLMRouter(
        PROVIDERS,
        cache=CacheConfig(exact_match=True),
        strategy="fastest_first",
        budget={"daily_usd": 0.01},
    ) as router:
        mock = AsyncMock(side_effect=[reply("v1"), reply("v2")])
        monkeypatch.setattr(router._providers["openai"], "complete", mock)
        yield router, mock


async def test_final_chunk_settles_before_hand_off(client, monkeypatch):
    router, _ = client

    async def stream(**kw):
        yield chunk("all", True)

    monkeypatch.setattr(router._providers["openai"], "stream", stream)
    async with aclosing(router.stream(MSG, MODEL)) as it:
        assert (await anext(it)).is_final
        assert router._cost_tracker._reserved == 0
        assert not router._flights
        assert (await router.complete(MSG, MODEL)).cache_hit
    assert router.stats().total_cost_usd == pytest.approx(0.000009)


async def test_leader_cancel_releases_budget_and_followers(client, monkeypatch):
    router, _ = client
    started = asyncio.Event()

    async def wait(**kw):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(router._providers["openai"], "complete", wait)
    task = asyncio.create_task(router.complete(MSG, MODEL))
    await started.wait()
    follower = asyncio.create_task(router.complete(MSG, MODEL))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(IncompleteStreamError):
        await asyncio.wait_for(follower, 1)
    assert not router._flights
    assert router._cost_tracker._reserved == 0


async def test_coalescing_across_both_interfaces(client, monkeypatch):
    router, mock = client
    count = 0

    async def stream(**kw):
        nonlocal count
        count += 1
        yield chunk("one")
        await asyncio.sleep(0.01)
        yield chunk(" two", True)

    monkeypatch.setattr(router._providers["openai"], "stream", stream)

    async def collect():
        return "".join([c.delta async for c in router.stream(MSG, MODEL)])

    async def complete():
        return (await router.complete(MSG, MODEL)).content

    replies = await asyncio.gather(
        *[collect() for _ in range(50)], *[complete() for _ in range(50)]
    )
    assert count == 1 and not mock.called and set(replies) == {"one two"}
    assert router.stats().cache_hits == 99
    assert router.stats().cache_misses == 1
    assert not router._flights


async def test_stream_cannot_mix_providers(monkeypatch):
    config = PROVIDERS | {"ollama": {"models": ["local"]}}
    async with LLMRouter(
        config, cache=CacheConfig(exact_match=True), strategy="fallback_chain"
    ) as router:

        async def partial(**kw):
            yield chunk("prefix")
            raise RuntimeError("interrupted")

        second = AsyncMock()
        monkeypatch.setattr(router._providers["openai"], "stream", partial)
        monkeypatch.setattr(router._providers["ollama"], "stream", second)
        async with aclosing(router.stream(MSG, MODEL)) as it:
            assert (await anext(it)).delta == "prefix"
            with pytest.raises(RuntimeError, match="interrupted"):
                await anext(it)
        assert not second.called and not router._flights


async def test_forced_warmup_updates_cached_answer(client, tmp_path):
    router, mock = client
    file = tmp_path / "queries.json"
    file.write_text(json.dumps([{"model": MODEL, "messages": MSG, "user_id": "foo"}]))
    entries = load_warmup_entries(file)
    assert (await router.warmup(entries))["warmed"] == 1
    assert (await router.warmup(entries, skip_cached=False))["warmed"] == 1
    assert mock.await_count == 2
    assert (await router.complete(MSG, MODEL, user_id="foo")).content == "v2"


async def test_warmup_rejects_zero_concurrency(client):
    router, _ = client
    with pytest.raises(ValueError):
        await asyncio.wait_for(
            router.warmup([WarmupEntry(model=MODEL, messages=MSG)], concurrency=0), 0.3
        )


async def test_warmup_isolates_failed_entry(client):
    router, _ = client
    entries = [
        WarmupEntry(messages=MSG, model=MODEL, max_tokens=0),
        WarmupEntry(messages=MSG, model=MODEL),
    ]
    assert await router.warmup(entries) == {"failed": 1, "skipped": 0, "warmed": 1}


async def test_unknown_price_stream_rejected_before_provider(monkeypatch):
    async with LLMRouter(
        {"openai": {"models": ["unpriced"], "api_key": "test"}},
        cache=CacheConfig(exact_match=True),
        strategy="fastest_first",
        budget={"monthly_usd": 2},
    ) as router:
        mock = AsyncMock()
        monkeypatch.setattr(router._providers["openai"], "stream", mock)
        with pytest.raises(BudgetExceededError):
            await anext(router.stream(MSG, "unpriced"))
        assert not mock.called and not router._flights


async def test_mutation_and_clear(client):
    router, _ = client
    first = await router.complete(MSG, MODEL)
    first.content = "modified"
    assert (await router.complete(MSG, MODEL)).content == "v1"
    await router.clear_cache()
    assert (await router.complete(MSG, MODEL)).content == "v2"


@pytest.mark.parametrize("use_faiss", [False, True])
async def test_semantic_upsert_refreshes_the_same_record(monkeypatch, use_faiss):
    from llm_cache_router.cache import memory

    if not use_faiss:
        monkeypatch.setattr(memory, "faiss", None)
    backend = memory.InMemorySemanticCache(CacheConfig(embedding_model="hash", exact_match=False))
    for label in ["first", "second"]:
        await backend.set(MSG, reply(label), model=MODEL, scope="x")
    found, _ = await backend.get(MSG, model=MODEL, scope="x")
    assert found.response.content == "second"
    assert await backend.invalidate(model=MODEL) == 1


@pytest.mark.parametrize("exact", [False, True])
async def test_ttl_and_eviction(monkeypatch, exact):
    from types import SimpleNamespace

    from llm_cache_router.cache import memory

    now = 1000
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    backend = memory.InMemorySemanticCache(
        CacheConfig(
            exact_match=exact, embedding_model="hash", max_entries=2, ttl=2, threshold=0.999
        )
    )

    def msg(i):
        return [{"role": "user", "content": f"test content {i}"}]

    for i in range(3):
        now += 0.1
        await backend.set(msg(i), reply(str(i)))
    assert backend.stats()["evictions"] == 1
    assert (await backend.get(msg(2)))[0].response.content == "2"
    now += 4
    assert (await backend.get(msg(2)))[0] is None
    assert backend.stats()["expired_removed"] >= 1


@pytest.mark.parametrize("exc", [OSError(), TimeoutError()])
async def test_redis_transient_error_recovers(exc):
    from test_redis_cache import FakeAsyncRedis

    from llm_cache_router.cache.redis import RedisSemanticCache

    fake = FakeAsyncRedis()
    fake.get = AsyncMock(side_effect=[exc, None])
    cache = RedisSemanticCache(
        CacheConfig(exact_match=True, redis_retry_attempts=2, redis_retry_backoff_sec=0.01),
        redis_client=fake,
    )
    assert (await cache.get(MSG))[0] is None
    assert fake.get.await_count == 2


async def test_duplicate_warmup_and_too_short(client):
    router, mock = client
    entry = WarmupEntry(model=MODEL, messages=MSG)
    short = WarmupEntry(model=MODEL, messages=[{"role": "user", "content": "Hi"}])
    counts = await router.warmup([entry] * 20 + [short])
    assert counts == {"warmed": 1, "skipped": 20, "failed": 0}
    assert mock.await_count == 1
