from __future__ import annotations

import re
from collections.abc import Iterable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_cache_router.cost.tracker import BudgetExceededError
from llm_cache_router.embeddings.encoder import EmbeddingError
from llm_cache_router.gateway.schemas import OpenAIErrorDetail, OpenAIErrorResponse
from llm_cache_router.providers.base import ProviderError
from llm_cache_router.strategies.fallback import AllProvidersFailedError

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_-]{6,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z_-]{10,})\b"),
    re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE),
)


def sanitize_error_message(message: str, secrets: Iterable[str] = ()) -> str:
    """Redact API keys and auth tokens before returning error details to clients."""
    cleaned = message
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub("[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub("[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", cleaned)
    return cleaned


def openai_error_response(
    *,
    status_code: int,
    message: str,
    error_type: str,
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    payload = OpenAIErrorResponse(
        error=OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=param,
            code=code,
        )
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _router_secrets(app: FastAPI) -> list[str]:
    router = getattr(app.state, "llm_router", None)
    if router is None:
        return []
    secrets: list[str] = []
    settings = getattr(router, "_provider_settings", {}) or {}
    for cfg in settings.values():
        key = cfg.get("api_key")
        if isinstance(key, str) and key:
            secrets.append(key)
    cache_cfg = getattr(router, "_cache_config", None)
    q_key = getattr(cache_cfg, "qdrant_api_key", None)
    if isinstance(q_key, str) and q_key:
        secrets.append(q_key)
    return secrets


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = [str(part) for part in first.get("loc", ()) if part != "body"]
        param = ".".join(loc) if loc else None
        msg = first.get("msg", "Invalid request")
        if param:
            msg = f"{param}: {msg}"
        return openai_error_response(
            status_code=400,
            message=msg,
            error_type="invalid_request_error",
            param=param,
            code="invalid_request_error",
        )

    @app.exception_handler(ValueError)
    async def _value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        del request
        msg = sanitize_error_message(str(exc), _router_secrets(app))
        if "No providers configured for model" in msg:
            return openai_error_response(
                status_code=404,
                message=msg,
                error_type="invalid_request_error",
                param="model",
                code="model_not_found",
            )
        return openai_error_response(
            status_code=400,
            message=msg,
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    @app.exception_handler(BudgetExceededError)
    async def _budget_error_handler(request: Request, exc: BudgetExceededError) -> JSONResponse:
        del request
        return openai_error_response(
            status_code=429,
            message=sanitize_error_message(str(exc), _router_secrets(app)),
            error_type="insufficient_quota",
            code="budget_exceeded",
        )

    @app.exception_handler(ProviderError)
    async def _provider_error_handler(request: Request, exc: ProviderError) -> JSONResponse:
        del request
        secrets = _router_secrets(app)
        status = exc.status_code
        if status == 429:
            return openai_error_response(
                status_code=429,
                message="Upstream provider rate limit exceeded",
                error_type="rate_limit_error",
                code="rate_limit_exceeded",
            )
        if status in {400, 404, 422}:
            return openai_error_response(
                status_code=status,
                message=sanitize_error_message(str(exc), secrets),
                error_type="invalid_request_error",
                code="upstream_invalid_request",
            )
        return openai_error_response(
            status_code=502,
            message=f"Upstream provider error (status={status or 'unknown'})",
            error_type="api_error",
            code="upstream_provider_error",
        )

    @app.exception_handler(AllProvidersFailedError)
    async def _all_providers_failed_handler(
        request: Request, exc: AllProvidersFailedError
    ) -> JSONResponse:
        del request, exc
        return openai_error_response(
            status_code=503,
            message="All configured upstream providers failed or timed out",
            error_type="api_error",
            code="all_providers_failed",
        )

    @app.exception_handler(EmbeddingError)
    async def _embedding_error_handler(request: Request, exc: EmbeddingError) -> JSONResponse:
        del request
        return openai_error_response(
            status_code=500,
            message=sanitize_error_message(str(exc), _router_secrets(app)),
            error_type="server_error",
            code="embedding_error",
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        del request, exc
        return openai_error_response(
            status_code=500,
            message="Internal server error",
            error_type="server_error",
            code="internal_server_error",
        )
