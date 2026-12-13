from types import SimpleNamespace

import httpx
import pytest

from llm_cache_router import CacheConfig, LLMRouter
from llm_cache_router.cost.state import BudgetExceededError, SQLiteState
from llm_cache_router.cost.tracker import CostTracker
from llm_cache_router.models import TokenUsage

MESSAGES = [{"role": "user", "content": "Share this request"}]
CONFIG = {
    "providers": {"openai": {"api_key": "test", "models": ["gpt-4o-mini"], "retry_base_delay": 0}},
    "cache": CacheConfig(exact_match=True),
    "strategy": "fastest_first",
}
pytestmark = pytest.mark.asyncio


async def test_shared_sqlite_budget_and_latency(tmp_path):
    path = str(tmp_path / "router.db")
    first = SQLiteState(path)
    a = CostTracker({"daily_usd": 0.001}, first)
    b = CostTracker({"daily_usd": 0.001}, SQLiteState(path))
    with a.reserve("openai", "gpt-4o-mini", MESSAGES, 1024):
        with pytest.raises(BudgetExceededError):
            with b.reserve("openai", "gpt-4o-mini", MESSAGES, 1024):
                pytest.fail("overcommitted shared budget")
    await b.record("openai", "gpt-4o-mini", TokenUsage(input_tokens=4000))
    assert a.stats()["daily_spend_usd"] == pytest.approx(0.0006)
    restarted = CostTracker({"daily_usd": 0.001}, SQLiteState(path))
    assert restarted.stats()["monthly_spend_usd"] == pytest.approx(0.0006)
    with pytest.raises(BudgetExceededError):
        with restarted.reserve("openai", "gpt-4o-mini", MESSAGES, 1024):
            pytest.fail("restart lost budget")
    first.observe("openai/test", 100)
    SQLiteState(path).observe("openai/test", 200)
    assert first.latencies()["openai/test"] == pytest.approx(120)


async def test_stream_retry_and_trailing_usage(monkeypatch):
    calls = []

    async def simulate(client, request, **kwargs):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadError("disconnect")
        return httpx.Response(
            200,
            request=request,
            text='data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":9}}\n\ndata: [DONE]\n\n',
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", simulate)
    async with LLMRouter(**CONFIG) as router:
        chunks = [c async for c in router.stream(MESSAGES, "gpt-4o-mini")]
        assert len(calls) == 2
        assert chunks[-1].output_tokens == 9
        assert "".join(c.delta for c in chunks) == "hi"


async def test_401_no_retries(monkeypatch):
    calls = []

    async def simulate(client, request, **kwargs):
        calls.append(request)
        return httpx.Response(401, request=request, text="secret")

    monkeypatch.setattr(httpx.AsyncClient, "send", simulate)
    async with LLMRouter(**CONFIG) as router:
        with pytest.raises(RuntimeError, match="401") as exc:
            await router.complete(MESSAGES, "gpt-4o-mini")
        assert "secret" not in str(exc.value)
        assert len(calls) == 1


async def test_django_async_middleware(monkeypatch):
    pytest.importorskip("django")
    from django import conf

    from llm_cache_router.middleware.django import LLMRouterMiddleware

    async with LLMRouter(**CONFIG) as router:
        monkeypatch.setattr(conf, "settings", SimpleNamespace(LLM_ROUTER=router))

        async def handler(request):
            return request.llm_router

        middleware = LLMRouterMiddleware(handler)
        assert await middleware(SimpleNamespace()) is router


async def test_opentelemetry():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from llm_cache_router.demo import DemoProvider
    from llm_cache_router.providers.registry import register_provider

    tracer = sdk.TracerProvider()
    memory = InMemorySpanExporter()
    tracer.add_span_processor(SimpleSpanProcessor(memory))
    register_provider("trace_demo", DemoProvider)
    async with LLMRouter(
        providers={"trace_demo": {"models": ["stub"]}},
        strategy="fastest_first",
        tracer=tracer.get_tracer("test"),
        cache=CacheConfig(exact_match=True),
    ) as router:
        await router.complete(MESSAGES, "stub")
        spans = memory.get_finished_spans()
        assert spans[0].name == "llm_router.complete"
        assert "Share this request" not in str(spans[0].attributes)
    tracer.shutdown()


async def test_length_limited_answer_not_cached(monkeypatch):
    async def respond(client, request, **kwargs):
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": "short"}, "finish_reason": "length"}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    async with LLMRouter(**CONFIG) as router:
        for _ in range(2):
            result = await router.complete(MESSAGES, "gpt-4o-mini", max_tokens=1)
            assert result.finish_reason == "length"
            assert not result.cache_hit
