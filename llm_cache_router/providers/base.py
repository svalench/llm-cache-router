from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import NoReturn

import httpx

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.retry import RetryConfig


@dataclass(slots=True)
class ProviderConfig:
    name: str
    api_key: str | None = None
    base_url: str | None = None
    timeout: float = 30.0
    retry: RetryConfig = field(default_factory=RetryConfig)


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable


def parse_retry_after(headers: httpx.Headers) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    raw = headers.get("retry-after")
    if not raw:
        return None
    raw = raw.strip()
    try:
        seconds = float(raw)
        return seconds if seconds > 0 else None
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        delta = (target - datetime.now(UTC)).total_seconds()
        return delta if delta > 0 else None
    except (TypeError, ValueError):
        return None


def raise_provider_http_error(
    provider_label: str,
    response: httpx.Response,
    body_text: str | None = None,
) -> NoReturn:
    """Raise a ProviderError carrying HTTP status_code and optional Retry-After."""
    text = body_text if body_text is not None else response.text
    raise ProviderError(
        f"{provider_label} error: {response.status_code} {text}",
        status_code=response.status_code,
        retry_after=parse_retry_after(response.headers),
    )


class LLMProvider(ABC):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(timeout=self.config.timeout)

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    async def close(self) -> None:
        await self._client.aclose()

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        response = await self.complete(messages, model, temperature, max_tokens)
        yield LLMStreamChunk(
            delta=response.content,
            provider_used=response.provider_used,
            model_used=response.model_used,
            is_final=True,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        )

    @classmethod
    def _extract_text_from_messages(cls, messages: list[Message]) -> str:
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            parts.append(text)
        return "\n".join(parts)
