from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    LLMProvider,
    ProviderConfig,
    raise_provider_http_error,
)
from llm_cache_router.providers.openai import iter_openai_sse_chunks
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry


class QwenProvider(LLMProvider):
    """
    Qwen (DashScope compatible-mode) использует OpenAI-compatible chat completions API.
    """

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = (
            config.base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        if not config.api_key:
            raise ValueError("Qwen api_key is required")

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        async def _call() -> LLMResponse:
            started = time.perf_counter()
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens

            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                json=payload,
            )
            if response.status_code >= 400:
                raise_provider_http_error("Qwen", response)
            data = response.json()
            usage = data.get("usage", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content=data["choices"][0]["message"].get("content") or "",
                provider_used="qwen",
                model_used=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                latency_ms=latency_ms,
                raw=data,
            )

        return await with_retry(
            _call,
            config=self.config.retry,
            operation_name=f"qwen/{model}",
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        async with self._client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            json=payload,
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="ignore")
                raise_provider_http_error("Qwen", response, body_text=body)
            async for chunk in iter_openai_sse_chunks(response, "qwen", model):
                yield chunk


register_provider("qwen", QwenProvider)
