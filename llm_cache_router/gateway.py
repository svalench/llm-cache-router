"""Small OpenAI Chat Completions gateway. Credentials belong to the server."""

import hmac
import json
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_cache_router import CacheConfig, LLMRouter, RoutingStrategy
from llm_cache_router.cost.tracker import BudgetExceededError
from llm_cache_router.strategies.smart import Optimization


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Provider(Strict):
    models: list[str] = Field(min_length=1)
    api_key: str | None = None
    base_url: str | None = None
    timeout: float = Field(default=30, gt=0)
    retry_attempts: int = Field(default=3, ge=1)


class GatewayConfig(Strict):
    providers: dict[str, Provider] = Field(min_length=1)
    # Map tenant names to server-controlled bearer tokens. Never trust a client tenant header.
    keys: dict[str, str] = Field(min_length=1, repr=False)
    strategy: RoutingStrategy = RoutingStrategy.FASTEST_FIRST
    fallback_chain: list[str] | None = None
    smart_models: list[str] | None = None
    optimization: Optimization = Optimization.BALANCED
    cache: CacheConfig = Field(default_factory=lambda: CacheConfig(exact_match=True))
    budget: dict[str, float] | None = None
    state_path: str | None = None

    @model_validator(mode="after")
    def check_keys(self) -> "GatewayConfig":
        values = list(self.keys.values())
        if len(set(values)) != len(values) or any(
            not v or not v.isascii() or any(c.isspace() for c in v) for v in values
        ):
            raise ValueError("Provide unique nonempty bearer tokens")
        configured = {f"{p}/{m}" for p, cfg in self.providers.items() for m in cfg.models}
        if self.fallback_chain and not set(self.fallback_chain) <= configured:
            raise ValueError("Fallback route is not configured")
        return self


def load_config(path: Path) -> GatewayConfig:
    def expand(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, str) and re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", value):
            name = value[2:-1]
            if not os.getenv(name):
                raise ValueError(f"Missing environment variable {name}")
            return os.environ[name]
        return value

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    data = expand(raw)
    if isinstance(data, dict) and isinstance(data.get("cache"), dict):
        unknown = set(data["cache"]) - set(CacheConfig.model_fields)
        if unknown:
            raise ValueError("Unknown cache configuration option")
        data["cache"].setdefault("exact_match", True)
    return GatewayConfig.model_validate(data)


class ChatMessage(Strict):
    role: Literal["user", "system", "assistant"]
    content: str


class StreamOptions(Strict):
    include_usage: bool = False


class Completion(Strict):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    user: str | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "api_error",
                "code": status,
            }
        },
        status_code=status,
    )


def usage(prompt: int | None, completion: int | None) -> dict[str, int]:
    return {
        "prompt_tokens": prompt or 0,
        "completion_tokens": completion or 0,
        "total_tokens": (prompt or 0) + (completion or 0),
    }


def event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(config: GatewayConfig) -> FastAPI:
    router = LLMRouter(
        providers={name: p.model_dump() for name, p in config.providers.items()},
        cache=config.cache,
        strategy=config.strategy,
        budget=config.budget,
        state_path=config.state_path,
        fallback_chain=config.fallback_chain,
        smart_models=config.smart_models,
        optimization=config.optimization,
    )
    models = sorted({m for p in config.providers.values() for m in p.models})

    if router._smart:
        models = sorted({"auto", *(k.split("/", 1)[1] for k in router._smart.tiers)})

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with router:
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router = router

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Response:
        if request.url.path != "/health":
            header = request.headers.get("authorization", "").encode()
            for tenant, key in config.keys.items():
                if hmac.compare_digest(header, f"Bearer {key}".encode()):
                    request.state.tenant = tenant
                    break
            else:
                return error(401, "Invalid API key")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> Response:
        return error(400, "Invalid or unsupported chat completion parameters")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {"id": m, "object": "model", "created": 0, "owned_by": "router"} for m in models
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request, body: Completion) -> Response:
        if body.model not in models:
            return error(404, "Unknown model")
        if body.max_tokens and body.max_completion_tokens:
            return error(400, "Set one output limit")
        options: dict[str, Any] = dict(
            messages=[m.model_dump() for m in body.messages],
            model=body.model,
            temperature=body.temperature,
            max_tokens=body.max_tokens or body.max_completion_tokens,
            tenant_id=request.state.tenant,
            user_id=body.user,
            cache="no-store" not in request.headers.get("cache-control", "").lower(),
        )
        common = {"id": f"chatcmpl-{uuid4().hex}", "created": int(time.time())}
        try:
            if not body.stream:
                result = await router.complete(**options)
                return JSONResponse(
                    {
                        **common,
                        "object": "chat.completion",
                        "model": result.model_used,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": result.content},
                                "finish_reason": result.finish_reason,
                            }
                        ],
                        "usage": usage(result.input_tokens, result.output_tokens),
                    },
                    headers={
                        "X-Cache": "HIT" if result.cache_hit else "MISS",
                        "X-Cache-Source": result.cache_source,
                    },
                )
            source = router.stream(**options)
            first = await anext(source)
        except BudgetExceededError:
            return error(429, "Budget unavailable")
        except Exception:
            return error(502, "Upstream completion failed")

        async def chunks() -> AsyncIterator[str]:
            include = bool(body.stream_options and body.stream_options.include_usage)
            base = {**common, "object": "chat.completion.chunk", "model": first.model_used}
            async with aclosing(source):
                chunk = first
                try:
                    while True:
                        delta = {"content": chunk.delta}
                        if chunk is first:
                            delta["role"] = "assistant"
                        yield event(
                            {
                                **base,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": chunk.finish_reason
                                        if chunk.is_final
                                        else None,
                                    }
                                ],
                            }
                        )
                        if chunk.is_final:
                            if include:
                                yield event(
                                    {
                                        **base,
                                        "choices": [],
                                        "usage": usage(chunk.input_tokens, chunk.output_tokens),
                                    }
                                )
                            yield "data: [DONE]\n\n"
                            return
                        chunk = await anext(source)
                except Exception:
                    yield event(
                        {"error": {"type": "api_error", "message": "Upstream stream interrupted"}}
                    )

        return StreamingResponse(
            chunks(),
            media_type="text/event-stream",
            headers={
                "X-Cache": "HIT" if first.cache_hit else "MISS",
                "X-Cache-Source": first.cache_source,
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    return app
