"""Exercise each wire adapter without sending prompts to external services."""

import json

import httpx
import pytest

from llm_cache_router.providers.base import IncompleteStreamError, ProviderConfig, ProviderError
from llm_cache_router.providers.registry import get_provider_class
from llm_cache_router.retry import RetryConfig

NAMES = ["openai", "openai_compatible", "qwen", "minimax", "anthropic", "gemini", "ollama"]
CHAT = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Question"}]
pytestmark = pytest.mark.asyncio


def payload(name):
    if name == "gemini":
        return {
            "candidates": [
                {
                    "content": {"parts": [{"text": "first"}, {"text": " second"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
        }
    if name == "anthropic":
        return {
            "content": [{"type": "text", "text": "first"}, {"type": "text", "text": " second"}],
            "usage": {"input_tokens": 12, "output_tokens": 3},
            "stop_reason": "end_turn",
        }
    if name == "ollama":
        return {
            "message": {"content": "first second"},
            "done": True,
            "prompt_eval_count": 12,
            "eval_count": 3,
        }
    return {
        "choices": [{"message": {"content": "first second"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


def events(name, complete=True, space=True):
    def data(obj):
        return "data:" + (" " if space else "") + json.dumps(obj) + "\n\n"

    if name == "gemini":
        row = payload(name)
        if not complete:
            row["candidates"][0].pop("finishReason")
        return data(row)
    if name == "anthropic":
        items = [
            ("message_start", {"message": {"usage": {"input_tokens": 12}}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": "first second"}}),
            ("message_delta", {"usage": {"output_tokens": 3}}),
        ]
        if complete:
            items.append(("message_stop", {}))
        return "".join(
            "event: " + event + "\n" + data({"type": event, **body}) for event, body in items
        )
    if name == "ollama":
        return json.dumps(payload(name) | {"done": complete}) + "\n"
    body = data({"choices": [{"delta": {"content": "first second"}}]})
    if complete:
        body += data({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        body += data({"choices": [], "usage": payload(name)["usage"]}) + "data: [DONE]\n\n"
    return body


def setup(name, monkeypatch, fixture):
    calls = []

    async def send(client, request, **kwargs):
        calls.append(request)
        return httpx.Response(request=request, **fixture)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    provider = get_provider_class(name)(
        ProviderConfig(
            name=name,
            base_url="https://fixture.invalid",
            api_key="fixture",
            retry=RetryConfig(attempts=1),
        )
    )
    return provider, calls


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_parameters_and_usage(name, stream, monkeypatch):
    cfg = {"status_code": 200}
    cfg.update({"text": events(name)} if stream else {"json": payload(name)})
    p, calls = setup(name, monkeypatch, cfg)
    try:
        if stream:
            chunks = [c async for c in p.stream(CHAT, "m", temperature=0.25, max_tokens=30)]
            assert sum(c.is_final for c in chunks) == 1
            reply = chunks[-1]
            text = "".join(c.delta for c in chunks)
        else:
            reply = await p.complete(CHAT, "m", temperature=0.25, max_tokens=30)
            text = reply.content
        assert text == "first second"
        assert (reply.provider_used, reply.model_used, reply.input_tokens, reply.output_tokens) == (
            name,
            "m",
            12,
            3,
        )
        assert len(calls) == 1
        body = json.loads(calls[0].content)
        params = body.get("generationConfig", body.get("options", body))
        assert params["temperature"] == 0.25
        assert (
            params.get("num_predict", params.get("maxOutputTokens", params.get("max_tokens"))) == 30
        )
        if name == "anthropic":
            assert body["system"][0]["text"] == CHAT[0]["content"]
            assert body["messages"] == CHAT[1:]
        if name == "gemini":
            assert body["systemInstruction"]["parts"][0]["text"] == CHAT[0]["content"]
    finally:
        await p.close()


@pytest.mark.parametrize("name", NAMES)
async def test_incomplete_stream(name, monkeypatch):
    p, _ = setup(name, monkeypatch, {"status_code": 200, "text": events(name, False)})
    try:
        with pytest.raises(IncompleteStreamError):
            async for c in p.stream(CHAT, "m"):
                assert not c.is_final
    finally:
        await p.close()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("stream", [False, True])
async def test_provider_http_error(name, stream, monkeypatch):
    p, calls = setup(name, monkeypatch, {"status_code": 403, "text": "fixture body"})
    try:
        with pytest.raises(ProviderError) as err:
            if stream:
                await anext(p.stream(CHAT, "m"))
            else:
                await p.complete(CHAT, "m")
        assert err.value.status_code == 403 and "fixture body" not in str(err.value)
        assert len(calls) == 1
    finally:
        await p.close()


@pytest.mark.parametrize("name", ["openai", "gemini", "anthropic"])
async def test_compact_sse(name, monkeypatch):
    p, _ = setup(name, monkeypatch, {"status_code": 200, "text": events(name, space=False)})
    try:
        chunks = [c async for c in p.stream(CHAT, "m")]
        assert "".join(c.delta for c in chunks) == "first second"
        assert chunks[-1].is_final
    finally:
        await p.close()
