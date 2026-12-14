import asyncio
import json
import sys
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_cache_router import CacheConfig, LLMRouter
from llm_cache_router.cli import main
from llm_cache_router.pricing import manager
from llm_cache_router.strategies.fastest import FastestFirstStrategy

Q = [{"role": "user", "content": "A repeatable question"}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "provider,reason,normalized",
    [
        ("gemini", "STOP", "stop"),
        ("gemini", "MAX_TOKENS", "length"),
        ("gemini", "SAFETY", "content_filter"),
        ("gemini", "OTHER", "unknown"),
        ("anthropic", "end_turn", "stop"),
        ("anthropic", "stop_sequence", "stop"),
        ("anthropic", "refusal", "content_filter"),
        ("anthropic", "pause_turn", "unknown"),
        ("anthropic", "max_tokens", "length"),
        ("anthropic", None, "unknown"),
    ],
)
async def test_cache_eligibility(monkeypatch, provider, reason, normalized, stream):
    def event(obj):
        return "data: " + json.dumps(obj) + "\n\n"

    async def send(client, request, **kwargs):
        if provider == "gemini":
            body = {
                "candidates": [
                    {"content": {"parts": [{"text": "answer"}]}, "finishReason": reason}
                ],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
            }
            text = event(body)
        else:
            body = {
                "content": [{"type": "text", "text": "answer"}],
                "stop_reason": reason,
                "usage": {"input_tokens": 12, "output_tokens": 3},
            }
            text = "".join(
                map(
                    event,
                    [
                        {"type": "message_start", "message": {"usage": {"input_tokens": 12}}},
                        {"type": "content_block_delta", "delta": {"text": "answer"}},
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": reason},
                            "usage": {"output_tokens": 3},
                        },
                        {"type": "message_stop"},
                    ],
                )
            )
        return httpx.Response(
            200, request=request, **({"text": text} if stream else {"json": body})
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with LLMRouter(
        {provider: {"api_key": "test", "models": ["m"]}}, cache=CacheConfig(exact_match=True)
    ) as router:
        first = (
            [c async for c in router.stream(Q, "m")][-1]
            if stream
            else await router.complete(Q, "m")
        )
        second = (
            [c async for c in router.stream(Q, "m")][-1]
            if stream
            else await router.complete(Q, "m")
        )
        assert first.finish_reason == second.finish_reason == normalized
        assert first.provider_finish_reason == second.provider_finish_reason == reason
        assert second.cache_hit == (normalized == "stop")
        assert (second.input_tokens, second.output_tokens, second.cost_known) == (12, 3, False)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"input": 0},
        {"input": -1, "output": 0},
        {"input": 1, "output": "nan"},
        {"input": 1, "output": False},
    ],
)
async def test_invalid_tariffs(monkeypatch, bad):
    pricing = manager.PricingManager()
    original = pricing.all
    monkeypatch.setattr(
        httpx.AsyncClient,
        "get",
        AsyncMock(
            return_value=httpx.Response(
                200, json={"m": bad}, request=httpx.Request("GET", "https://example.invalid")
            )
        ),
    )
    with pytest.raises(RuntimeError):
        await pricing.sync_and_save()
    assert pricing.all == original


def test_pricing_cli(monkeypatch, tmp_path, capsys):
    path = tmp_path / "prices.json"
    path.write_text("{}")
    monkeypatch.setattr(manager, "_bundled_pricing_path", lambda: path)
    monkeypatch.setattr(manager, "_default_manager", manager.PricingManager())
    monkeypatch.setattr(sys, "argv", ["llm-cache-router", "pricing-sync"])
    fetch = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(httpx.AsyncClient, "get", fetch)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0 and "successfully" not in capsys.readouterr().out
    assert path.read_text() == "{}"
    fetch.side_effect = None
    fetch.return_value = httpx.Response(
        200,
        json={"test": {"input": 1, "output": 2}},
        request=httpx.Request("GET", "https://example.invalid"),
    )
    main()
    assert json.loads(path.read_text())["test"]["output"] == 2
    assert list(tmp_path.iterdir()) == [path]


async def test_failed_pricing_backoff(monkeypatch):
    pricing = manager.PricingManager()
    fetch = AsyncMock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(httpx.AsyncClient, "get", fetch)
    await asyncio.gather(*(pricing.ensure_fresh() for _ in range(10)))
    assert fetch.await_count == 1


def test_fastest_discovers_alternative():
    strategy = FastestFirstStrategy()
    choices = []
    for _ in range(100):
        key = strategy.select(["a", "b"])
        choices.append(key)
        strategy.observe(key, 800 if key == "a" else 80)
    assert choices.count("b") == 91
