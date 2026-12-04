from __future__ import annotations

import pytest
from test_redis_cache import FakeAsyncRedis

from llm_cache_router import CacheConfig, LLMRouter
from llm_cache_router.cache.base import (
    build_cache_request_fingerprint,
    evaluate_cache_eligibility,
)
from llm_cache_router.cache.memory import InMemorySemanticCache
from llm_cache_router.cache.qdrant import QdrantSemanticCache
from llm_cache_router.cache.redis import RedisSemanticCache
from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message


class CountingStubProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.stream_calls = 0
        self.fail_mid_stream = False

    async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, max_tokens
        self.calls += 1
        return LLMResponse(
            content=f"resp-{self.calls}-t{temperature}",
            provider_used="openai",
            model_used=model,
            input_tokens=10,
            output_tokens=5,
        )

    async def stream(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
        del messages, temperature, max_tokens
        self.stream_calls += 1
        yield LLMStreamChunk(delta="partial ", provider_used="openai", model_used=model)
        if self.fail_mid_stream:
            raise RuntimeError("stream interrupted")
        yield LLMStreamChunk(
            delta=f"done-{self.stream_calls}",
            provider_used="openai",
            model_used=model,
            is_final=True,
            input_tokens=10,
            output_tokens=5,
        )

    async def close(self) -> None:
        return None


def test_fingerprint_is_order_independent_and_sensitive_to_all_params() -> None:
    schema_a = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"b": {"type": "int"}, "a": {"type": "str"}},
            },
        },
    }
    schema_b = {
        "json_schema": {
            "schema": {
                "properties": {"a": {"type": "str"}, "b": {"type": "int"}},
                "type": "object",
            },
            "name": "answer",
        },
        "type": "json_schema",
    }
    fp1 = build_cache_request_fingerprint(
        model="gpt-4o-mini",
        provider="openai",
        temperature=0.0,
        max_tokens=100,
        stop="END",
        response_format=schema_a,
    )
    fp2 = build_cache_request_fingerprint(
        model="gpt-4o-mini",
        provider="openai",
        temperature=0.0,
        max_tokens=100,
        stop=["END"],
        response_format=schema_b,
    )
    assert fp1 == fp2

    variants = [
        build_cache_request_fingerprint(model="gpt-4o", provider="openai"),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openrouter"),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", temperature=0.5),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", max_tokens=200),
        build_cache_request_fingerprint(
            model="gpt-4o-mini", provider="openai", max_completion_tokens=200
        ),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", top_p=0.8),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", stop=["STOP"]),
        build_cache_request_fingerprint(
            model="gpt-4o-mini", provider="openai", frequency_penalty=0.3
        ),
        build_cache_request_fingerprint(
            model="gpt-4o-mini", provider="openai", presence_penalty=0.3
        ),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", seed=42),
        build_cache_request_fingerprint(model="gpt-4o-mini", provider="openai", n=2),
        build_cache_request_fingerprint(
            model="gpt-4o-mini", provider="openai", response_format={"type": "json_object"}
        ),
        build_cache_request_fingerprint(
            model="gpt-4o-mini",
            provider="openai",
            tools=[{"type": "function", "function": {"name": "search"}}],
            tool_choice="auto",
            parallel_tool_calls=False,
        ),
    ]
    assert len(set(variants)) == len(variants)


def test_evaluate_cache_eligibility_bypasses_unsafe_configs() -> None:
    assert evaluate_cache_eligibility(model="gpt-4o", n=2).cacheable is False
    assert (
        evaluate_cache_eligibility(
            model="gpt-4o", tools=[{"type": "function", "function": {"name": "f"}}]
        ).cacheable
        is False
    )
    assert evaluate_cache_eligibility(model="gpt-4o", tool_choice="required").cacheable is False
    assert evaluate_cache_eligibility(model="gpt-4o", parallel_tool_calls=True).cacheable is False
    assert (
        evaluate_cache_eligibility(model="gpt-4o", extra_params={"logprobs": True}).cacheable
        is False
    )
    assert (
        evaluate_cache_eligibility(model="gpt-4o", response_format={"bad": object()}).cacheable
        is False
    )
    ok = evaluate_cache_eligibility(model="gpt-4o", temperature=0.2, seed=7)
    assert ok.cacheable is True
    assert ok.fingerprint is not None


@pytest.mark.asyncio
async def test_memory_and_redis_isolate_fingerprints_and_legacy_entries() -> None:
    messages: list[Message] = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "cache key fingerprint isolation check"},
    ]
    resp = LLMResponse(content="cached", provider_used="openai", model_used="gpt-4o-mini")

    mem = InMemorySemanticCache(
        CacheConfig(backend="memory", min_query_length=1, embedding_model="hash")
    )
    red = RedisSemanticCache(
        CacheConfig(backend="redis", min_query_length=1, embedding_model="hash"),
        redis_client=FakeAsyncRedis(),
    )

    for backend in (mem, red):
        # Store legacy entry with request_fingerprint=None
        await backend.set(messages, resp, model="gpt-4o-mini")
        fp_a = build_cache_request_fingerprint(model="gpt-4o-mini", temperature=0.0)
        fp_b = build_cache_request_fingerprint(model="gpt-4o-mini", temperature=0.7)

        # Fingerprinted lookup must NOT accidentally hit legacy fingerprint-less entry
        assert (await backend.get(messages, model="gpt-4o-mini", request_fingerprint=fp_a))[
            0
        ] is None

        await backend.set(messages, resp, model="gpt-4o-mini", request_fingerprint=fp_a)
        hit_a, _ = await backend.get(messages, model="gpt-4o-mini", request_fingerprint=fp_a)
        miss_b, _ = await backend.get(messages, model="gpt-4o-mini", request_fingerprint=fp_b)
        assert hit_a is not None
        assert miss_b is None


@pytest.mark.asyncio
async def test_qdrant_real_client_isolates_fingerprints(monkeypatch: pytest.MonkeyPatch) -> None:
    client = pytest.importorskip("qdrant_client").AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr("llm_cache_router.cache.qdrant.AsyncQdrantClient", lambda **kwargs: client)

    cache = QdrantSemanticCache(
        CacheConfig(backend="qdrant", min_query_length=1, embedding_model="hash")
    )
    try:
        messages: list[Message] = [
            {"role": "developer", "content": "Return JSON"},
            {"role": "user", "content": "qdrant fingerprint test query"},
        ]
        fp_a = build_cache_request_fingerprint(
            model="gpt-4o-mini", response_format={"type": "json_object"}
        )
        fp_b = build_cache_request_fingerprint(
            model="gpt-4o-mini", response_format={"type": "text"}
        )
        await cache.set(
            messages,
            LLMResponse(content="{}", provider_used="openai", model_used="gpt-4o-mini"),
            model="gpt-4o-mini",
            request_fingerprint=fp_a,
        )
        assert (await cache.get(messages, model="gpt-4o-mini", request_fingerprint=fp_a))[
            0
        ] is not None
        assert (await cache.get(messages, model="gpt-4o-mini", request_fingerprint=fp_b))[0] is None
        assert (await cache.get(messages, model="gpt-4o-mini", request_fingerprint=None))[0] is None
    finally:
        await cache.close()


@pytest.mark.asyncio
async def test_router_separates_cache_by_request_params_and_system_context() -> None:
    router = LLMRouter(
        providers={
            "openai": {"api_key": "super-secret-api-key", "models": ["gpt-4o-mini", "gpt-4o"]}
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    stub = CountingStubProvider()
    router._providers["openai"] = stub  # noqa: SLF001

    base_messages: list[Message] = [
        {"role": "system", "content": "Answer in English."},
        {"role": "user", "content": "Explain semantic caching in two sentences."},
    ]
    r1 = await router.complete(base_messages, model="gpt-4o-mini", temperature=0.0, max_tokens=50)
    r1_hit = await router.complete(
        base_messages, model="gpt-4o-mini", temperature=0.0, max_tokens=50
    )
    r_diff_temp = await router.complete(
        base_messages, model="gpt-4o-mini", temperature=0.7, max_tokens=50
    )
    r_diff_tokens = await router.complete(
        base_messages, model="gpt-4o-mini", temperature=0.0, max_tokens=150
    )
    r_diff_fmt = await router.complete(
        base_messages,
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=50,
        response_format={"type": "json_object"},
    )
    r_diff_sys = await router.complete(
        [
            {"role": "system", "content": "Answer in Spanish."},
            {"role": "user", "content": "Explain semantic caching in two sentences."},
        ],
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=50,
    )

    assert r1.cache_hit is False
    assert r1_hit.cache_hit is True
    assert r_diff_temp.cache_hit is False
    assert r_diff_tokens.cache_hit is False
    assert r_diff_fmt.cache_hit is False
    assert r_diff_sys.cache_hit is False
    assert stub.calls == 5

    # Ensure sensitive credentials never leak into stored cache entries
    for entry in router._cache._entries:  # type: ignore[attr-defined]  # noqa: SLF001
        assert "super-secret-api-key" not in entry.query
        assert "super-secret-api-key" not in (entry.request_fingerprint or "")
    await router.close()


@pytest.mark.asyncio
async def test_router_bypasses_cache_for_tools_n_gt_1_and_failed_streams() -> None:
    router = LLMRouter(
        providers={"openai": {"api_key": "test", "models": ["gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    stub = CountingStubProvider()
    router._providers["openai"] = stub  # noqa: SLF001
    msgs: list[Message] = [{"role": "user", "content": "bypass caching check"}]

    # Tools and n > 1 must bypass cache on every call
    await router.complete(
        msgs,
        model="gpt-4o-mini",
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    await router.complete(
        msgs,
        model="gpt-4o-mini",
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    await router.complete(msgs, model="gpt-4o-mini", n=2)
    await router.complete(msgs, model="gpt-4o-mini", n=2)
    assert stub.calls == 4

    # Stream bypass for tools
    _ = [
        c
        async for c in router.stream(
            msgs,
            model="gpt-4o-mini",
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
    ]
    _ = [
        c
        async for c in router.stream(
            msgs,
            model="gpt-4o-mini",
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
    ]
    assert stub.stream_calls == 2

    # Failed mid-stream must NOT write partial response to cache
    stub.fail_mid_stream = True
    with pytest.raises(RuntimeError, match="stream interrupted"):
        _ = [c async for c in router.stream(msgs, model="gpt-4o-mini")]
    stub.fail_mid_stream = False
    chunks = [c async for c in router.stream(msgs, model="gpt-4o-mini")]
    assert chunks[-1].cache_hit is False
    assert "".join(c.delta for c in chunks) == "partial done-4"
    await router.close()
