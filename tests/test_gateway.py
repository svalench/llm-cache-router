import json

import httpx
import pytest
import pytest_asyncio

pytest.importorskip("fastapi")
pytest.importorskip("yaml")
from llm_cache_router.gateway import GatewayConfig, create_app, load_config

CHAT = "/v1/chat/completions"
BODY = {"model": "small", "messages": [{"role": "user", "content": "Where do penguins live?"}]}
AUTH = {"Authorization": "Bearer abc"}
pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def gateway():
    cfg = GatewayConfig.model_validate(
        {
            "providers": {
                "openai_compatible": {"base_url": "https://test.invalid/v1", "models": ["small"]}
            },
            "keys": {"first": "abc", "second": "xyz"},
        }
    )
    app = create_app(cfg)
    calls = []

    async def upstream(request):
        data = json.loads(request.content)
        calls.append(data)
        if data.get("stream"):
            lines = [
                {"choices": [{"delta": {"content": "South"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
            ]
            return httpx.Response(
                200,
                text="".join("data: " + json.dumps(row) + "\n\n" for row in lines)
                + "data: [DONE]\n\n",
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "Antarctica"}}]})

    provider = app.state.router._providers["openai_compatible"]
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client, calls


async def test_gateway_auth_and_validation(gateway):
    client, calls = gateway
    assert (await client.get("/health")).status_code == 200
    assert (await client.get("/v1/models")).status_code == 401
    assert (await client.get("/v1/models", headers=AUTH)).json()["data"][0]["id"] == "small"
    for extra, status in [
        ({"model": "openai_compatible/unconfigured"}, 404),
        ({"tools": []}, 400),
        ({"max_tokens": 0}, 400),
    ]:
        response = await client.post(CHAT, json=BODY | extra, headers=AUTH)
        assert response.status_code == status
        assert "error" in response.json()
    assert not calls


async def test_gateway_scope_and_bypass(gateway):
    client, calls = gateway
    for headers, expected in [
        (AUTH, "MISS"),
        (AUTH, "HIT"),
        ({"Authorization": "Bearer xyz", "X-Tenant-Id": "first"}, "MISS"),
        (AUTH | {"Cache-Control": "no-store"}, "MISS"),
    ]:
        result = await client.post(CHAT, json=BODY, headers=headers)
        assert result.headers["X-Cache"] == expected
        assert result.json()["choices"][0]["message"]["content"] == "Antarctica"
    assert len(calls) == 3


async def test_gateway_sse(gateway):
    client, calls = gateway
    result = await client.post(
        CHAT, json=BODY | {"stream": True, "stream_options": {"include_usage": True}}, headers=AUTH
    )
    lines = [line[6:] for line in result.text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    assert json.loads(lines[0])["choices"][0]["delta"]["content"] == "South"
    assert json.loads(lines[-2])["usage"]["total_tokens"] == 3
    assert (await client.post(CHAT, json=BODY, headers=AUTH)).json()["choices"][0]["message"][
        "content"
    ] == "South"
    assert len(calls) == 1


async def test_gateway_yaml_missing_key(tmp_path, monkeypatch):
    cfg = tmp_path / "router.yaml"
    cfg.write_text(
        "keys:\n  a: " + "$" + "{TEST_ROUTER_KEY}\nproviders:\n  ollama:\n    models: [local]\n"
    )
    monkeypatch.delenv("TEST_ROUTER_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_ROUTER_KEY"):
        load_config(cfg)
    monkeypatch.setenv("TEST_ROUTER_KEY", "fake: # literal")
    with pytest.raises(ValueError):
        load_config(cfg)
    monkeypatch.setenv("TEST_ROUTER_KEY", "fake:value")
    assert load_config(cfg).keys["a"] == "fake:value"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("failure,expected", [("budget", 429), ("provider", 502)])
async def test_gateway_failure_status(stream, failure, expected):
    cfg = GatewayConfig.model_validate(
        {
            "providers": {"openai": {"api_key": "test", "models": ["small"], "retry_attempts": 1}},
            "keys": {"test": "abc"},
            "budget": {"daily_usd": 1} if failure == "budget" else None,
        }
    )
    app = create_app(cfg)
    provider = app.state.router._providers["openai"]
    await provider._client.aclose()
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(500, text="test fixture")

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        r = await client.post(CHAT, headers=AUTH, json=BODY | {"stream": stream})
        assert r.status_code == expected and "test fixture" not in r.text
        assert len(calls) == (failure == "provider")


async def test_sse_interruption_does_not_finish_or_cache():
    cfg = GatewayConfig.model_validate(
        {"providers": {"openai": {"api_key": "test", "models": ["small"]}}, "keys": {"test": "abc"}}
    )
    app = create_app(cfg)
    provider = app.state.router._providers["openai"]
    await provider._client.aclose()
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        for _ in range(2):
            r = await client.post(CHAT, headers=AUTH, json=BODY | {"stream": True})
            assert "[DONE]" not in r.text and "partial" in r.text and "interrupted" in r.text
            assert not app.state.router._flights
        assert len(calls) == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_gateway_cache_source(stream, gateway):
    client, calls = gateway
    for extra, source in [
        ({}, "provider"),
        ({}, "exact"),
        ({"Cache-Control": "no-store"}, "bypass"),
    ]:
        result = await client.post(CHAT, json=BODY | {"stream": stream}, headers=AUTH | extra)
        assert result.headers["X-Cache-Source"] == source
        assert result.headers["X-Cache"] == ("HIT" if source == "exact" else "MISS")
    assert len(calls) == 2
