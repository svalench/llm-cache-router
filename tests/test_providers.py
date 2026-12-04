from __future__ import annotations

import json

import httpx
import pytest

from llm_cache_router.providers.anthropic import DEFAULT_MAX_TOKENS, AnthropicProvider
from llm_cache_router.providers.base import ProviderConfig, ProviderError
from llm_cache_router.providers.gemini import GeminiProvider
from llm_cache_router.providers.minimax import MiniMaxProvider
from llm_cache_router.providers.ollama import OllamaProvider
from llm_cache_router.providers.openai import OpenAIProvider
from llm_cache_router.providers.qwen import QwenProvider
from llm_cache_router.retry import RetryConfig


def _attach_transport(provider: object, handler: object) -> None:
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[attr-defined,arg-type]


@pytest.mark.asyncio
async def test_openai_stream_sends_include_usage_and_parses_trailing_usage() -> None:
    requests: list[httpx.Request] = []
    sse = "\n".join(
        [
            'data: {"choices": [{"delta": {"content": "Hello"}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {"content": " world"}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": null}',
            'data: {"choices": [], "usage": {"prompt_tokens": 14, "completion_tokens": 9}}',
            "data: [DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    provider = OpenAIProvider(ProviderConfig(name="openai", api_key="sk-test"))
    _attach_transport(provider, handler)

    chunks = [
        chunk
        async for chunk in provider.stream(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4o-mini",
        )
    ]
    await provider.close()

    body = json.loads(requests[0].content.decode())
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert "".join(c.delta for c in chunks) == "Hello world"
    final_chunks = [c for c in chunks if c.is_final]
    assert len(final_chunks) == 1
    assert final_chunks[0].input_tokens == 14
    assert final_chunks[0].output_tokens == 9


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
@pytest.mark.asyncio
async def test_openai_permanent_4xx_fails_fast_without_retry(status_code: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, text="client error")

    provider = OpenAIProvider(
        ProviderConfig(
            name="openai",
            api_key="sk-test",
            retry=RetryConfig(attempts=3, base_delay_sec=0.001, jitter=False),
        )
    )
    _attach_transport(provider, handler)

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(messages=[{"role": "user", "content": "hi"}], model="gpt-4o-mini")
    await provider.close()

    assert exc_info.value.status_code == status_code
    assert calls == 1


@pytest.mark.asyncio
async def test_openai_retries_429_and_408_errors() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(408, text="timeout")
        if calls == 2:
            return httpx.Response(429, text="rate limit", headers={"Retry-After": "0.001"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    provider = OpenAIProvider(
        ProviderConfig(
            name="openai",
            api_key="sk-test",
            retry=RetryConfig(attempts=3, base_delay_sec=0.001, jitter=False),
        )
    )
    _attach_transport(provider, handler)

    resp = await provider.complete(
        messages=[{"role": "user", "content": "hi"}], model="gpt-4o-mini"
    )
    await provider.close()

    assert resp.content == "ok"
    assert calls == 3


@pytest.mark.asyncio
async def test_anthropic_extracts_system_and_uses_default_max_tokens() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "anthropic reply"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    provider = AnthropicProvider(ProviderConfig(name="anthropic", api_key="ant-test"))
    _attach_transport(provider, handler)

    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Explain caching"},
    ]
    resp = await provider.complete(messages=messages, model="claude-3-5-sonnet")
    await provider.close()

    assert resp.content == "anthropic reply"
    body = json.loads(requests[0].content.decode())
    assert body["system"] == "You are concise."
    assert body["max_tokens"] == DEFAULT_MAX_TOKENS
    assert all(msg["role"] != "system" for msg in body["messages"])
    assert len(body["messages"]) == 3


@pytest.mark.asyncio
async def test_anthropic_stream_extracts_system_and_respects_explicit_max_tokens() -> None:
    requests: list[httpx.Request] = []
    sse = "\n".join(
        [
            "event: message_start",
            'data: {"message": {"usage": {"input_tokens": 8}}}',
            "",
            "event: content_block_delta",
            'data: {"delta": {"text": "chunk1"}}',
            "",
            "event: message_delta",
            'data: {"usage": {"output_tokens": 4}}',
            "",
            "event: message_stop",
            "data: {}",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    provider = AnthropicProvider(ProviderConfig(name="anthropic", api_key="ant-test"))
    _attach_transport(provider, handler)

    chunks = [
        chunk
        async for chunk in provider.stream(
            messages=[
                {"role": "system", "content": "System A"},
                {"role": "system", "content": "System B"},
                {"role": "user", "content": "Ping"},
            ],
            model="claude-haiku",
            max_tokens=256,
        )
    ]
    await provider.close()

    body = json.loads(requests[0].content.decode())
    assert body["system"] == "System A\n\nSystem B"
    assert body["max_tokens"] == 256
    assert body["messages"] == [{"role": "user", "content": "Ping"}]
    assert "".join(c.delta for c in chunks) == "chunk1"
    assert chunks[-1].is_final is True
    assert chunks[-1].input_tokens == 8
    assert chunks[-1].output_tokens == 4


@pytest.mark.asyncio
async def test_gemini_uses_header_auth_and_maps_multiturn_messages() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "part1 "}, {"text": "part2"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 6},
            },
        )

    provider = GeminiProvider(ProviderConfig(name="gemini", api_key="gem-secret"))
    _attach_transport(provider, handler)

    resp = await provider.complete(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Next question"},
        ],
        model="gemini-1.5-flash",
    )
    await provider.close()

    assert resp.content == "part1 part2"
    req = requests[0]
    assert "key=" not in str(req.url)
    assert req.headers["x-goog-api-key"] == "gem-secret"
    body = json.loads(req.content.decode())
    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": "Next question"}]},
    ]


@pytest.mark.asyncio
async def test_gemini_stream_uses_header_auth_and_maps_turns() -> None:
    requests: list[httpx.Request] = []
    sse = "\n".join(
        [
            'data: {"candidates": [{"content": {"parts": [{"text": "Hi "}]}, "finishReason": "FINISH_REASON_UNSPECIFIED"}]}',
            'data: {"candidates": [{"content": {"parts": [{"text": "there"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}}',
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    provider = GeminiProvider(ProviderConfig(name="gemini", api_key="gem-secret"))
    _attach_transport(provider, handler)

    chunks = [
        chunk
        async for chunk in provider.stream(
            messages=[
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
            ],
            model="gemini-1.5-flash",
        )
    ]
    await provider.close()

    assert "key=" not in str(requests[0].url)
    assert requests[0].headers["x-goog-api-key"] == "gem-secret"
    assert "".join(c.delta for c in chunks) == "Hi there"
    assert chunks[-1].is_final is True
    assert chunks[-1].input_tokens == 5
    assert chunks[-1].output_tokens == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": [{"finishReason": "SAFETY", "content": {}}]},
        {"candidates": []},
    ],
)
@pytest.mark.asyncio
async def test_gemini_handles_safety_and_empty_candidates_without_retry(
    payload: dict,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=payload)

    provider = GeminiProvider(
        ProviderConfig(
            name="gemini",
            api_key="gem-secret",
            retry=RetryConfig(attempts=3, base_delay_sec=0.001, jitter=False),
        )
    )
    _attach_transport(provider, handler)

    with pytest.raises(ProviderError):
        await provider.complete(
            messages=[{"role": "user", "content": "blocked"}], model="gemini-1.5-flash"
        )
    await provider.close()

    assert calls == 1


@pytest.mark.asyncio
async def test_minimax_complete_and_stream_use_consistent_chat_completions_endpoint() -> None:
    urls: list[str] = []
    sse = "\n".join(
        [
            'data: {"choices": [{"delta": {"content": "mini"}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": null}',
            'data: {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3}}',
            "data: [DONE]",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        body = json.loads(request.content.decode())
        if body.get("stream"):
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            },
        )

    provider = MiniMaxProvider(
        ProviderConfig(
            name="minimax",
            api_key="mm-key",
            base_url="https://api.minimax.io/v1/",
        )
    )
    _attach_transport(provider, handler)

    resp = await provider.complete(
        messages=[{"role": "user", "content": "hi"}], model="MiniMax-Text-01"
    )
    chunks = [
        c
        async for c in provider.stream(
            messages=[{"role": "user", "content": "hi"}], model="MiniMax-Text-01"
        )
    ]
    await provider.close()

    assert resp.content == "ok"
    assert urls == [
        "https://api.minimax.io/v1/chat/completions",
        "https://api.minimax.io/v1/chat/completions",
    ]
    assert "".join(c.delta for c in chunks) == "mini"
    final_chunks = [c for c in chunks if c.is_final]
    assert len(final_chunks) == 1
    assert final_chunks[0].input_tokens == 4
    assert final_chunks[0].output_tokens == 3


@pytest.mark.asyncio
async def test_qwen_and_ollama_raise_provider_error_with_status_code_and_fail_fast() -> None:
    qwen_calls = 0
    ollama_calls = 0

    def qwen_handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal qwen_calls
        qwen_calls += 1
        return httpx.Response(401, text="unauthorized")

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal ollama_calls
        ollama_calls += 1
        return httpx.Response(404, text="model not found")

    retry = RetryConfig(attempts=3, base_delay_sec=0.001, jitter=False)
    qwen = QwenProvider(ProviderConfig(name="qwen", api_key="q-key", retry=retry))
    ollama = OllamaProvider(ProviderConfig(name="ollama", retry=retry))
    _attach_transport(qwen, qwen_handler)
    _attach_transport(ollama, ollama_handler)

    with pytest.raises(ProviderError) as qwen_exc:
        await qwen.complete(messages=[{"role": "user", "content": "hi"}], model="qwen-plus")
    with pytest.raises(ProviderError) as ollama_exc:
        await ollama.complete(messages=[{"role": "user", "content": "hi"}], model="llama3.2")

    await qwen.close()
    await ollama.close()

    assert qwen_exc.value.status_code == 401
    assert qwen_calls == 1
    assert ollama_exc.value.status_code == 404
    assert ollama_calls == 1
