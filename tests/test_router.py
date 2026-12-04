from __future__ import annotations

import pytest

from llm_cache_router import CacheConfig, LLMRouter, RoutingStrategy
from llm_cache_router.models import LLMResponse, LLMStreamChunk


class StubProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.stream_calls = 0

    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        self.calls += 1
        return LLMResponse(
            content="ok",
            provider_used="ollama",
            model_used=model,
            input_tokens=100,
            output_tokens=50,
            latency_ms=12,
        )

    async def close(self) -> None:
        return None

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        self.stream_calls += 1
        yield LLMStreamChunk(delta="stub ", provider_used="ollama", model_used=model)
        yield LLMStreamChunk(
            delta="stream",
            provider_used="ollama",
            model_used=model,
            is_final=True,
            input_tokens=7,
            output_tokens=3,
        )


class FailingStreamProvider:
    def __init__(self) -> None:
        self.stream_calls = 0

    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, model, temperature, max_tokens
        return LLMResponse(content="", provider_used="openai", model_used="gpt-4o")

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, model, temperature, max_tokens
        self.stream_calls += 1
        raise RuntimeError("stream failed")
        yield  # pragma: no cover

    async def close(self) -> None:
        return None


class SuccessfulStreamProvider:
    def __init__(self) -> None:
        self.stream_calls = 0

    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        return LLMResponse(
            content="ok",
            provider_used="anthropic",
            model_used=model,
            input_tokens=10,
            output_tokens=5,
        )

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        self.stream_calls += 1
        yield LLMStreamChunk(delta="hello ", provider_used="anthropic", model_used=model)
        yield LLMStreamChunk(
            delta="world",
            provider_used="anthropic",
            model_used=model,
            is_final=True,
            input_tokens=10,
            output_tokens=5,
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_router_returns_cache_hit_on_second_call() -> None:
    router = LLMRouter(
        providers={"ollama": {"base_url": "http://localhost:11434", "models": ["llama3.2"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.CHEAPEST_FIRST,
    )
    stub = StubProvider()
    router._providers["ollama"] = stub  # noqa: SLF001

    messages = [{"role": "user", "content": "расскажи про кеш"}]
    first = await router.complete(messages=messages, model="llama3.2")
    second = await router.complete(messages=messages, model="llama3.2")

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert stub.calls == 1
    stats = router.stats()
    assert stats.total_requests == 2
    assert stats.cache_hit_rate == 0.5
    assert stats.cache_hits == 1
    assert stats.cache_misses == 1
    assert stats.daily_spend_usd is not None


@pytest.mark.asyncio
async def test_router_does_not_cache_hit_across_models() -> None:
    router = LLMRouter(
        providers={
            "openai": {"api_key": "test", "models": ["gpt-4o", "gpt-4o-mini"]},
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    stub = StubProvider()
    router._providers["openai"] = stub  # noqa: SLF001

    messages = [{"role": "user", "content": "один и тот же prompt для разных моделей"}]
    first = await router.complete(messages=messages, model="gpt-4o")
    second = await router.complete(messages=messages, model="gpt-4o-mini")

    assert first.cache_hit is False
    assert second.cache_hit is False
    assert stub.calls == 2


def test_router_supports_minimax_and_qwen_provider_configs() -> None:
    router = LLMRouter(
        providers={
            "minimax": {"api_key": "minimax-key", "models": ["MiniMax-Text-01"]},
            "qwen": {"api_key": "qwen-key", "models": ["qwen-plus"]},
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )

    assert "minimax" in router._providers  # noqa: SLF001
    assert "qwen" in router._providers  # noqa: SLF001


@pytest.mark.asyncio
async def test_model_usage_stats() -> None:
    router = LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o", "gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    stub = StubProvider()
    router._providers["openai"] = stub  # noqa: SLF001

    messages = [{"role": "user", "content": "model usage stats"}]
    await router.complete(messages=messages, model="gpt-4o")

    stats = router.stats()
    assert "openai/gpt-4o" in stats.model_usage
    stat = stats.model_usage["openai/gpt-4o"]
    assert stat.requests == 1
    assert stat.input_tokens > 0


@pytest.mark.asyncio
async def test_async_context_manager() -> None:
    close_calls = 0
    async with LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o"]}},
        cache=CacheConfig(embedding_model="hash"),
    ) as router:
        assert router is not None
        original_close = router.close

        async def counting_close() -> None:
            nonlocal close_calls
            close_calls += 1
            await original_close()

        router.close = counting_close
    assert close_calls == 1


@pytest.mark.asyncio
async def test_router_stream_returns_chunks() -> None:
    router = LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    stub = StubProvider()
    router._providers["openai"] = stub  # noqa: SLF001

    messages = [{"role": "user", "content": "stream me"}]
    chunks = [chunk async for chunk in router.stream(messages=messages, model="gpt-4o")]

    assert stub.stream_calls == 1
    assert len(chunks) >= 1
    assert any(chunk.is_final for chunk in chunks)


@pytest.mark.asyncio
async def test_router_stream_fallback_chain() -> None:
    router = LLMRouter(
        providers={
            "openai": {"api_key": "test", "models": ["gpt-4o"]},
            "anthropic": {"api_key": "test", "models": ["claude-3-5-sonnet"]},
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.FALLBACK_CHAIN,
        fallback_chain=["openai/gpt-4o", "anthropic/claude-3-5-sonnet"],
    )
    first = FailingStreamProvider()
    second = SuccessfulStreamProvider()
    router._providers["openai"] = first  # noqa: SLF001
    router._providers["anthropic"] = second  # noqa: SLF001

    messages = [{"role": "user", "content": "stream with fallback"}]
    chunks = [chunk async for chunk in router.stream(messages=messages, model="gpt-4o")]

    assert first.stream_calls == 1
    assert second.stream_calls == 1
    assert "".join(chunk.delta for chunk in chunks) == "hello world"
    assert chunks[-1].is_final is True
    assert chunks[-1].provider_used == "anthropic"
    assert chunks[-1].model_used == "claude-3-5-sonnet"


class FailingCompleteProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, model, temperature, max_tokens
        self.calls += 1
        raise RuntimeError("primary failed")

    async def close(self) -> None:
        return None


class StreamWithoutFinalProvider:
    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        return LLMResponse(content="unused", provider_used="openai", model_used=model)

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        yield LLMStreamChunk(
            delta="part1 ",
            provider_used="openai",
            model_used=model,
            is_final=False,
            input_tokens=1_000_000,
        )
        yield LLMStreamChunk(
            delta="part2",
            provider_used="openai",
            model_used=model,
            is_final=False,
            output_tokens=1_000_000,
        )

    async def close(self) -> None:
        return None


class DuplicateFinalStreamProvider:
    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        return LLMResponse(content="unused", provider_used="openai", model_used=model)

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        yield LLMStreamChunk(
            delta="first",
            provider_used="openai",
            model_used=model,
            is_final=True,
            input_tokens=1_000_000,
            output_tokens=0,
        )
        yield LLMStreamChunk(
            delta="second",
            provider_used="openai",
            model_used=model,
            is_final=True,
            input_tokens=1_000_000,
            output_tokens=0,
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_router_complete_fallback_chain_supports_virtual_model_name() -> None:
    router = LLMRouter(
        providers={
            "openai": {"api_key": "test", "models": ["gpt-4o"]},
            "anthropic": {"api_key": "test", "models": ["claude-3-5-sonnet"]},
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.FALLBACK_CHAIN,
        fallback_chain=["openai/gpt-4o", "anthropic/claude-3-5-sonnet"],
    )
    failing = FailingCompleteProvider()
    backup = StubProvider()
    router._providers["openai"] = failing  # noqa: SLF001
    router._providers["anthropic"] = backup  # noqa: SLF001

    resp = await router.complete(
        messages=[{"role": "user", "content": "virtual model fallback test"}],
        model="virtual-alias-not-in-provider-map",
    )

    assert failing.calls == 1
    assert backup.calls == 1
    assert resp.provider_used == "anthropic"
    assert resp.model_used == "claude-3-5-sonnet"
    await router.close()


@pytest.mark.asyncio
async def test_router_stream_without_is_final_records_cost_and_fastest_latency() -> None:
    router = LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.FASTEST_FIRST,
    )
    router._providers["openai"] = StreamWithoutFinalProvider()  # noqa: SLF001

    chunks = [
        chunk
        async for chunk in router.stream(
            messages=[{"role": "user", "content": "stream without final"}],
            model="gpt-4o-mini",
        )
    ]

    assert "".join(chunk.delta for chunk in chunks) == "part1 part2"
    assert chunks[-1].is_final is True
    assert chunks[-1].input_tokens == 1_000_000
    assert chunks[-1].output_tokens == 1_000_000
    assert chunks[-1].cost_usd == pytest.approx(0.75)

    stats = router.stats()
    assert stats.total_cost_usd == pytest.approx(0.75)
    assert stats.model_usage["openai/gpt-4o-mini"].requests == 1
    assert stats.model_usage["openai/gpt-4o-mini"].total_cost_usd == pytest.approx(0.75)
    assert "openai/gpt-4o-mini" in router._fastest._p50_by_provider_model  # noqa: SLF001
    await router.close()


@pytest.mark.asyncio
async def test_router_stream_does_not_double_count_duplicate_final_chunks() -> None:
    router = LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    router._providers["openai"] = DuplicateFinalStreamProvider()  # noqa: SLF001

    chunks = [
        chunk
        async for chunk in router.stream(
            messages=[{"role": "user", "content": "duplicate final stream"}],
            model="gpt-4o-mini",
        )
    ]

    assert sum(1 for chunk in chunks if chunk.is_final) == 1
    stats = router.stats()
    assert stats.total_cost_usd == pytest.approx(0.15)
    assert stats.model_usage["openai/gpt-4o-mini"].requests == 1
    await router.close()
