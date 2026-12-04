from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_cache_router import CacheConfig, GatewayConfig, LLMRouter, RoutingStrategy, create_app
from llm_cache_router.models import LLMResponse, LLMStreamChunk


class FakeRedisPingFailure:
    async def ping(self) -> None:
        raise ConnectionError("redis unreachable")


def _make_openai_router(
    handler: Any,
    *,
    models: list[str] | None = None,
    budget: dict[str, float] | None = None,
    api_key: str = "sk-super-secret-key-12345",
) -> LLMRouter:
    router = LLMRouter(
        providers={"openai": {"api_key": api_key, "models": models or ["gpt-4o-mini", "gpt-4o"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.CHEAPEST_FIRST,
        budget=budget,
    )
    router._providers["openai"]._client = httpx.AsyncClient(  # type: ignore[attr-defined]  # noqa: SLF001
        transport=httpx.MockTransport(handler)
    )
    return router


def test_gateway_non_streaming_chat_completion_and_cache_hit() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    router = _make_openai_router(handler)
    app = create_app(router)
    client = TestClient(app)

    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Say hello cleanly"}],
        "temperature": 0.0,
    }
    first = client.post("/v1/chat/completions", json=payload)
    assert first.status_code == 200
    body1 = first.json()
    assert body1["id"].startswith("chatcmpl-")
    assert body1["object"] == "chat.completion"
    assert isinstance(body1["created"], int)
    assert body1["model"] == "gpt-4o-mini"
    assert body1["choices"][0]["message"] == {"role": "assistant", "content": "Hello!"}
    assert body1["choices"][0]["finish_reason"] == "stop"
    assert body1["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    assert first.headers["x-inferroute-cache-hit"] == "false"
    assert first.headers["x-inferroute-provider"] == "openai"
    assert float(first.headers["x-inferroute-cost-usd"]) > 0

    second = client.post("/v1/chat/completions", json=payload)
    assert second.status_code == 200
    assert second.headers["x-inferroute-cache-hit"] == "true"
    assert float(second.headers["x-inferroute-cost-usd"]) == 0.0
    assert "x-inferroute-cache-similarity" in second.headers
    assert second.json()["choices"][0]["message"]["content"] == "Hello!"
    assert calls == 1


def test_gateway_does_not_fabricate_unknown_usage() -> None:
    class NoUsageProvider:
        async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
            del messages, temperature, max_tokens
            return LLMResponse(content="no-usage", provider_used="stub", model_used=model)

        async def close(self) -> None:
            return None

    router = LLMRouter(
        providers={"openai": {"api_key": "sk-test", "models": ["gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    router._providers["openai"] = NoUsageProvider()  # type: ignore[assignment]  # noqa: SLF001
    client = TestClient(create_app(router))

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "unknown usage"}]},
    )
    assert resp.status_code == 200
    assert "usage" not in resp.json()


def test_gateway_streaming_sse_chunks_include_usage_and_cache_hit() -> None:
    calls = 0
    sse = "\n".join(
        [
            'data: {"choices": [{"delta": {"content": "Hel"}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {"content": "lo"}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": null}',
            'data: {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}',
            "data: [DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal calls
        calls += 1
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    router = _make_openai_router(handler)
    client = TestClient(create_app(router))

    req_body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Stream hello test"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    resp = client.post("/v1/chat/completions", json=req_body)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-inferroute-cache-hit"] == "false"
    assert resp.headers["x-inferroute-provider"] == "openai"

    data_lines = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert data_lines[-1] == "[DONE]"
    events = [json.loads(item) for item in data_lines[:-1]]
    assert all(ev["object"] == "chat.completion.chunk" for ev in events)
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(ch["delta"].get("content", "") for ev in events for ch in ev["choices"])
    assert text == "Hello"
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["choices"] == []
    assert events[-1]["usage"] == {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}

    # Streaming cache hit replays cleanly without calling provider
    cached_resp = client.post("/v1/chat/completions", json=req_body)
    assert cached_resp.status_code == 200
    assert cached_resp.headers["x-inferroute-cache-hit"] == "true"
    assert float(cached_resp.headers["x-inferroute-cost-usd"]) == 0.0
    cached_lines = [line[6:] for line in cached_resp.text.splitlines() if line.startswith("data: ")]
    assert cached_lines[-1] == "[DONE]"
    cached_events = [json.loads(item) for item in cached_lines[:-1]]
    assert (
        "".join(ch["delta"].get("content", "") for ev in cached_events for ch in ev["choices"])
        == "Hello"
    )
    assert calls == 1


@pytest.mark.asyncio
async def test_gateway_streaming_closes_upstream_on_disconnect() -> None:
    closed = False

    class DisconnectStreamProvider:
        async def complete(self, messages, model, temperature=0.0, max_tokens=None):  # noqa: ANN001,ANN201
            del messages, temperature, max_tokens
            return LLMResponse(content="ok", provider_used="openai", model_used=model)

        async def stream(
            self,
            messages,
            model,
            temperature=0.0,
            max_tokens=None,  # noqa: ANN001
        ) -> AsyncGenerator[LLMStreamChunk, None]:
            del messages, temperature, max_tokens
            nonlocal closed
            try:
                yield LLMStreamChunk(delta="first ", provider_used="openai", model_used=model)
                yield LLMStreamChunk(delta="second", provider_used="openai", model_used=model)
                yield LLMStreamChunk(
                    delta="", provider_used="openai", model_used=model, is_final=True
                )
            finally:
                closed = True

        async def close(self) -> None:
            return None

    router = LLMRouter(
        providers={"openai": {"api_key": "sk-test", "models": ["gpt-4o-mini"]}},
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
    )
    router._providers["openai"] = DisconnectStreamProvider()  # type: ignore[assignment]  # noqa: SLF001
    app = create_app(router)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "disconnect test"}],
                "stream": True,
            },
        ) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    break
    assert closed is True


def test_gateway_forwards_parameters_and_bypasses_unsafe_cache_configs() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_bodies.append(body)
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "lookup", "arguments": "{}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "c0"},
                        "finish_reason": "stop",
                    },
                    {
                        "index": 1,
                        "message": {"role": "assistant", "content": "c1"},
                        "finish_reason": "stop",
                    },
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6},
            },
        )

    router = _make_openai_router(handler)
    client = TestClient(create_app(router))

    tools_req = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Call lookup tool"}],
        "temperature": 0.2,
        "max_completion_tokens": 120,
        "top_p": 0.9,
        "stop": ["END"],
        "frequency_penalty": 0.1,
        "presence_penalty": 0.2,
        "seed": 42,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": {"type": "object"}},
        },
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    r1 = client.post("/v1/chat/completions", json=tools_req)
    r2 = client.post("/v1/chat/completions", json=tools_req)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert r1.json()["choices"][0]["message"]["tool_calls"][0]["id"] == "call_1"

    multi_n_req = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Return two choices"}],
        "n": 2,
    }
    r3 = client.post("/v1/chat/completions", json=multi_n_req)
    r4 = client.post("/v1/chat/completions", json=multi_n_req)
    assert r3.status_code == 200
    assert r4.status_code == 200
    assert len(r3.json()["choices"]) == 2
    assert len(seen_bodies) == 4  # both tools and n=2 bypassed cache cleanly

    sent = seen_bodies[0]
    assert sent["max_completion_tokens"] == 120
    assert "max_tokens" not in sent
    assert sent["top_p"] == 0.9
    assert sent["stop"] == ["END"]
    assert sent["frequency_penalty"] == 0.1
    assert sent["presence_penalty"] == 0.2
    assert sent["seed"] == 42
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["tool_choice"] == "auto"
    assert sent["parallel_tool_calls"] is False


def test_gateway_models_and_health_endpoints_and_no_secret_leak() -> None:
    secret = "sk-very-secret-value-xyz"
    router = _make_openai_router(lambda req: httpx.Response(200, json={}), api_key=secret)
    app = create_app(router)
    client = TestClient(app)

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    data = models_resp.json()
    assert data["object"] == "list"
    assert [m["id"] for m in data["data"]] == ["gpt-4o-mini", "gpt-4o"]
    assert all(m["owned_by"] == "openai" for m in data["data"])
    assert secret not in models_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_json = health_resp.json()
    assert health_json["status"] == "ok"
    assert health_json["liveness"] == "ok"
    assert health_json["readiness"]["cache_backend"] == "memory"
    assert health_json["readiness"]["cache_ready"] is True
    assert health_json["readiness"]["models_available"] == 2
    assert secret not in health_resp.text


def test_gateway_health_reports_degraded_when_cache_readiness_fails() -> None:
    router = _make_openai_router(lambda req: httpx.Response(200, json={}))
    router._cache_config.backend = "redis"  # noqa: SLF001
    router._cache._redis = FakeRedisPingFailure()  # type: ignore[attr-defined]  # noqa: SLF001
    client = TestClient(create_app(router))

    resp = client.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["liveness"] == "ok"
    assert body["readiness"]["cache_ready"] is False


def test_gateway_validation_provider_budget_and_secret_redaction_errors() -> None:
    secret = "sk-do-not-leak-me-12345"

    def error_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(401, text=f"Invalid key {secret}")

    router = _make_openai_router(error_handler, api_key=secret)
    client = TestClient(create_app(router))

    # Unsupported parameter rejected cleanly (extra="forbid")
    bad_extra = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": True,
        },
    )
    assert bad_extra.status_code == 400
    assert bad_extra.json()["error"]["type"] == "invalid_request_error"

    # stream_options without stream=true rejected
    bad_stream_opts = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "stream_options": {"include_usage": True},
        },
    )
    assert bad_stream_opts.status_code == 400

    # Unknown model -> 404 model_not_found
    unknown_model = client.post(
        "/v1/chat/completions",
        json={
            "model": "nonexistent-model",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert unknown_model.status_code == 404
    assert unknown_model.json()["error"]["code"] == "model_not_found"

    # Upstream 401 -> 502 without leaking secret
    upstream_err = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "trigger error"}]},
    )
    assert upstream_err.status_code == 502
    assert upstream_err.json()["error"]["code"] == "upstream_provider_error"
    assert secret not in upstream_err.text

    # Pre-stream upstream error returns HTTP JSON error envelope instead of 200 SSE
    pre_stream_err = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "stream err"}],
            "stream": True,
        },
    )
    assert pre_stream_err.status_code == 502
    assert secret not in pre_stream_err.text

    # BudgetExceededError -> 429 insufficient_quota
    def ok_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 100_000, "completion_tokens": 100_000},
            },
        )

    budget_router = _make_openai_router(ok_handler, budget={"daily_usd": 0.0001})
    budget_client = TestClient(create_app(budget_router))
    budget_resp = budget_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "over budget"}]},
    )
    assert budget_resp.status_code == 429
    assert budget_resp.json()["error"]["type"] == "insufficient_quota"
    assert budget_resp.json()["error"]["code"] == "budget_exceeded"


def test_gateway_config_from_env_defaults_to_localhost_and_masks_nothing_in_code() -> None:
    cfg = GatewayConfig.from_env(
        {
            "OPENAI_API_KEY": "sk-env-dummy",
            "OPENAI_MODELS": "gpt-4o-mini,gpt-4o",
            "CACHE_BACKEND": "memory",
            "EMBEDDING_MODEL": "hash",
            "DAILY_BUDGET_USD": "2.5",
        }
    )
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000
    assert cfg.providers["openai"]["models"] == ["gpt-4o-mini", "gpt-4o"]
    assert cfg.cache.embedding_model == "hash"
    assert cfg.budget == {"daily_usd": 2.5}


def test_gateway_returns_503_when_fallback_chain_exhausted() -> None:
    def fail_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503, text="overloaded")

    router = LLMRouter(
        providers={
            "openai": {"api_key": "sk-test-1", "models": ["gpt-4o-mini"], "retry_attempts": 1},
            "anthropic": {"api_key": "sk-test-2", "models": ["claude-haiku"], "retry_attempts": 1},
        },
        cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=RoutingStrategy.FALLBACK_CHAIN,
        fallback_chain=["openai/gpt-4o-mini", "anthropic/claude-haiku"],
    )
    transport = httpx.MockTransport(fail_handler)
    router._providers["openai"]._client = httpx.AsyncClient(transport=transport)  # type: ignore[attr-defined]  # noqa: SLF001
    router._providers["anthropic"]._client = httpx.AsyncClient(transport=transport)  # type: ignore[attr-defined]  # noqa: SLF001

    client = TestClient(create_app(router))
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "auto-fallback", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "all_providers_failed"
