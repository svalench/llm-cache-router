from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_cache_router.gateway.config import GatewayConfig
from llm_cache_router.gateway.errors import register_exception_handlers
from llm_cache_router.gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    HealthResponse,
    ModelCard,
    ModelListResponse,
    ReadinessInfo,
)
from llm_cache_router.middleware.fastapi import (
    LLMCacheMiddleware,
    add_http_metrics_middleware,
    mount_metrics_endpoint,
)
from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.router import LLMRouter

_GATEWAY_VERSION = "0.3.2"


def _build_usage_from_response(response: LLMResponse) -> CompletionUsage | None:
    has_reported_usage = (
        response.input_tokens > 0
        or response.output_tokens > 0
        or (response.raw is not None and isinstance(response.raw.get("usage"), dict))
    )
    if not has_reported_usage:
        return None
    return CompletionUsage(
        prompt_tokens=response.input_tokens,
        completion_tokens=response.output_tokens,
        total_tokens=response.input_tokens + response.output_tokens,
    )


def _build_choices_from_response(response: LLMResponse) -> list[ChatCompletionChoice]:
    raw_choices = (response.raw or {}).get("choices") if isinstance(response.raw, dict) else None
    if isinstance(raw_choices, list) and raw_choices:
        choices: list[ChatCompletionChoice] = []
        for idx, raw_choice in enumerate(raw_choices):
            if not isinstance(raw_choice, dict):
                continue
            msg = raw_choice.get("message") or {}
            content = msg.get("content")
            if content is None and not msg.get("tool_calls") and idx == 0:
                content = response.content
            choices.append(
                ChatCompletionChoice(
                    index=int(raw_choice.get("index", idx)),
                    message=ChatCompletionChoiceMessage(
                        role=str(msg.get("role", "assistant")),
                        content=content,
                        tool_calls=msg.get("tool_calls"),
                    ),
                    finish_reason=raw_choice.get("finish_reason") or "stop",
                )
            )
        if choices:
            return choices

    return [
        ChatCompletionChoice(
            index=0,
            message=ChatCompletionChoiceMessage(role="assistant", content=response.content),
            finish_reason="stop",
        )
    ]


def _diagnostic_headers(
    *,
    cache_hit: bool,
    provider_used: str | None,
    cost_usd: float | None = None,
    cache_similarity: float | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {
        "X-InferRoute-Cache-Hit": "true" if cache_hit else "false",
    }
    if provider_used:
        headers["X-InferRoute-Provider"] = provider_used
    if cost_usd is not None:
        headers["X-InferRoute-Cost-USD"] = f"{cost_usd:.6f}"
    if cache_hit and cache_similarity is not None:
        headers["X-InferRoute-Cache-Similarity"] = f"{cache_similarity:.4f}"
    return headers


def _router_from_input(
    router_or_config: LLMRouter | GatewayConfig | None,
) -> tuple[LLMRouter, bool]:
    if isinstance(router_or_config, LLMRouter):
        return router_or_config, False
    cfg = router_or_config if router_or_config is not None else GatewayConfig.from_env()
    router = LLMRouter(
        providers=cfg.providers,
        cache=cfg.cache,
        strategy=cfg.strategy,
        budget=cfg.budget,
        fallback_chain=cfg.fallback_chain,
    )
    return router, True


def create_app(
    router_or_config: LLMRouter | GatewayConfig | None = None,
    *,
    enable_metrics: bool = True,
) -> FastAPI:
    """Create the OpenAI-compatible InferRoute FastAPI gateway application."""
    router, owns_router = _router_from_input(router_or_config)
    started_at = int(time.time())

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        del app
        try:
            yield
        finally:
            if owns_router:
                await router.close()

    app = FastAPI(
        title="InferRoute Gateway",
        description="OpenAI-compatible LLM gateway powered by llm-cache-router",
        version=_GATEWAY_VERSION,
        lifespan=_lifespan,
    )
    app.state.llm_router = router
    app.add_middleware(LLMCacheMiddleware, router=router)
    register_exception_handlers(app)

    if enable_metrics:
        add_http_metrics_middleware(app=app)
        mount_metrics_endpoint(app=app, router=router, path="/metrics")

    @app.get("/health", response_model=HealthResponse)
    async def health(response: Response) -> HealthResponse:
        readiness_raw = await router.readiness_status()
        readiness = ReadinessInfo(**readiness_raw)
        is_ok = readiness.cache_ready
        if not is_ok:
            response.status_code = 503
        return HealthResponse(
            status="ok" if is_ok else "degraded",
            version=_GATEWAY_VERSION,
            liveness="ok",
            readiness=readiness,
        )

    @app.get("/v1/models", response_model=ModelListResponse)
    async def list_models() -> ModelListResponse:
        cards = [
            ModelCard(id=item["id"], created=started_at, owned_by=item["owned_by"])
            for item in router.configured_models()
        ]
        return ModelListResponse(data=cards)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: ChatCompletionRequest) -> Response:
        messages: list[Message] = [msg.model_dump(exclude_none=True) for msg in request.messages]

        if not request.stream:
            llm_response = await router.complete(
                messages=messages,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                stop=request.stop,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                seed=request.seed,
                n=request.n,
                max_completion_tokens=request.max_completion_tokens,
                response_format=request.response_format,
                tools=request.tools,
                tool_choice=request.tool_choice,
                parallel_tool_calls=request.parallel_tool_calls,
            )
            completion = ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
                created=int(time.time()),
                model=llm_response.model_used or request.model,
                choices=_build_choices_from_response(llm_response),
                usage=_build_usage_from_response(llm_response),
            )
            request_cost = 0.0 if llm_response.cache_hit else llm_response.cost_usd
            headers = _diagnostic_headers(
                cache_hit=llm_response.cache_hit,
                provider_used=llm_response.provider_used,
                cost_usd=request_cost,
                cache_similarity=llm_response.cache_similarity,
            )
            return JSONResponse(
                status_code=200,
                content=completion.model_dump(exclude_none=True),
                headers=headers,
            )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())
        include_usage = bool(request.stream_options and request.stream_options.include_usage)

        stream_iter = router.stream(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            stop=request.stop,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            seed=request.seed,
            n=request.n,
            max_completion_tokens=request.max_completion_tokens,
            response_format=request.response_format,
            tools=request.tools,
            tool_choice=request.tool_choice,
            parallel_tool_calls=request.parallel_tool_calls,
        )

        # Peek the first chunk before StreamingResponse starts so pre-stream
        # validation/provider errors return standard HTTP JSON error envelopes.
        first_chunk: LLMStreamChunk | None
        try:
            first_chunk = await stream_iter.__anext__()
        except StopAsyncIteration:
            first_chunk = None
        except Exception:
            await stream_iter.aclose()
            raise

        response_model_name = (
            first_chunk.model_used if first_chunk and first_chunk.model_used else request.model
        )
        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            **_diagnostic_headers(
                cache_hit=bool(first_chunk.cache_hit) if first_chunk else False,
                provider_used=first_chunk.provider_used if first_chunk else None,
                cost_usd=(0.0 if first_chunk and first_chunk.cache_hit else None),
                cache_similarity=first_chunk.cache_similarity if first_chunk else None,
            ),
        }

        async def _sse_events() -> AsyncGenerator[str, None]:
            sent_role = False
            sent_finish = False
            usage_payload: CompletionUsage | None = None

            def _format_chunk(
                *,
                delta_content: str | None = None,
                finish_reason: str | None = None,
                choices_override: list[ChatCompletionChunkChoice] | None = None,
                usage: CompletionUsage | None = None,
            ) -> str:
                nonlocal sent_role
                if choices_override is not None:
                    choices = choices_override
                else:
                    role = "assistant" if not sent_role else None
                    sent_role = True
                    choices = [
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(role=role, content=delta_content),
                            finish_reason=finish_reason,
                        )
                    ]
                chunk_model = ChatCompletionChunk(
                    id=completion_id,
                    created=created_ts,
                    model=response_model_name,
                    choices=choices,
                    usage=usage,
                )
                return f"data: {chunk_model.model_dump_json(exclude_none=True)}\n\n"

            try:

                async def _iter_all() -> AsyncGenerator[LLMStreamChunk, None]:
                    if first_chunk is not None:
                        yield first_chunk
                    async for nxt in stream_iter:
                        yield nxt

                async for item in _iter_all():
                    if item.is_final:
                        if item.input_tokens is not None or item.output_tokens is not None:
                            in_tok = item.input_tokens or 0
                            out_tok = item.output_tokens or 0
                            usage_payload = CompletionUsage(
                                prompt_tokens=in_tok,
                                completion_tokens=out_tok,
                                total_tokens=in_tok + out_tok,
                            )
                        finish_reason = item.finish_reason or "stop"
                        if not sent_finish:
                            sent_finish = True
                            yield _format_chunk(
                                delta_content=item.delta or None,
                                finish_reason=finish_reason,
                            )
                    elif item.delta or not sent_role:
                        yield _format_chunk(delta_content=item.delta or "")

                if not sent_finish:
                    sent_finish = True
                    yield _format_chunk(delta_content=None, finish_reason="stop")

                if include_usage and usage_payload is not None:
                    yield _format_chunk(choices_override=[], usage=usage_payload)

                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                raise
            finally:
                await stream_iter.aclose()

        return StreamingResponse(
            _sse_events(),
            media_type="text/event-stream",
            headers=headers,
        )

    return app


def main() -> None:
    """Entry point for running the InferRoute gateway locally via uvicorn."""
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "uvicorn is required to run the gateway server. Install with: pip install uvicorn"
        ) from exc

    cfg = GatewayConfig.from_env()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)


__all__ = ["create_app", "main"]
