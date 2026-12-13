from unittest.mock import AsyncMock

import pytest

from llm_cache_router import CacheConfig, LLMResponse, LLMRouter
from llm_cache_router.strategies.smart import Optimization, SmartStrategy

PROVIDERS = {
    "ollama": {"models": ["tiny"]},
    "openai": {"api_key": "fake", "models": ["small", "medium", "large"]},
}


def msg(text):
    return [{"role": "user", "content": text}]


@pytest.mark.parametrize(
    "text,mode,expected",
    [
        ("Привет!", "balanced", "ollama/tiny"),
        ("Translate a book title", "balanced", "openai/small"),
        ("Сравни две модели", "balanced", "openai/medium"),
        ("Implement a parser", "balanced", "openai/large"),
        ("Implement a parser", "economy", "openai/medium"),
        ("hi", "quality", "openai/large"),
        ("a" * 8000, "balanced", "openai/large"),
        ("a" * 8000, "privacy", "ollama/tiny"),
    ],
)
def test_smart_tiers(text, mode, expected):
    strategy = SmartStrategy(PROVIDERS, None, Optimization(mode))
    decision = strategy.decide(msg(text))
    assert decision.provider_model == expected
    assert decision.reason


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/v1",
        "http://127.0.0.1.example.org",
        "https://127.0.0.1@external.example",
    ],
)
def test_privacy_rejects_remote(url):
    with pytest.raises(ValueError, match="loopback"):
        LLMRouter(
            providers={"ollama": {"base_url": url, "models": ["m"]}},
            strategy="smart",
            optimization="privacy",
        )


@pytest.mark.asyncio
async def test_privacy_explicit_model_blocked():
    async with LLMRouter(providers=PROVIDERS, strategy="smart", optimization="privacy") as router:
        with pytest.raises(ValueError):
            await router.complete(msg("hello"), "large")
        assert router.route(msg("debug code")).provider_model == "ollama/tiny"
        assert not router._providers["ollama"]._client.trust_env


@pytest.mark.asyncio
async def test_smart_calls_and_invalidation():
    async with LLMRouter(
        providers=PROVIDERS, strategy="smart", cache=CacheConfig(exact_match=True)
    ) as router:

        async def answer(**kwargs):
            return LLMResponse(content="result", provider_used="openai", model_used=kwargs["model"])

        provider = router._providers["openai"]
        provider.complete = AsyncMock(side_effect=answer)
        messages = msg("Напиши код для парсера")
        assert (await router.complete(messages, "auto")).model_used == "large"
        chunks = [c async for c in router.stream(messages, "auto")]
        assert chunks[-1].cache_hit
        assert (await router.complete(messages, "small")).model_used == "small"
        assert await router.invalidate_cache("auto") == 2
        assert provider.complete.await_count == 2


def test_invalid_tiers_rejected():
    with pytest.raises(ValueError):
        LLMRouter(providers=PROVIDERS, strategy="smart", smart_models=["openai/other"])
