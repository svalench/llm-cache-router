from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    IncompleteStreamError,
    LLMProvider,
    ProviderConfig,
    ProviderError,
)
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions API (или любой другой сервис с тем же протоколом).

    Для self-hosted и агрегирующих endpoint'ов (OpenRouter, vLLM, llama.cpp server,
    LiteLLM proxy, ...) используйте OpenAICompatibleProvider с явным base_url.
    """

    _require_api_key = True

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        if self._require_api_key and not config.api_key:
            raise ValueError(f"{self.config.name} api_key is required")

    @property
    def _provider_label(self) -> str:
        return self.config.name

    @property
    def _auth_headers(self) -> dict[str, str]:
        if self.config.api_key:
            return {"Authorization": f"Bearer {self.config.api_key}"}
        return {}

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
                headers=self._auth_headers,
                json=payload,
            )
            if response.status_code >= 400:
                raise ProviderError.http(self.config.name, response.status_code)
            data = response.json()
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content=choice,
                finish_reason=data["choices"][0].get("finish_reason") or "stop",
                provider_used=self._provider_label,
                model_used=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                latency_ms=latency_ms,
                raw=data,
            )

        return await with_retry(
            _call,
            config=self.config.retry,
            operation_name=f"{self.config.name}/{model}",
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
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self.config.name == "openai":
            payload["stream_options"] = {"include_usage": True}
        input_tokens = 0
        output_tokens = 0
        finish_reason = None
        async with self._client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers=self._auth_headers,
            json=payload,
        ) as response:
            if response.status_code >= 400:
                raise ProviderError.http(self.config.name, response.status_code)
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                if "error" in data:
                    raise ProviderError("Provider stream error")
                if data.get("usage"):
                    usage = data["usage"]
                    input_tokens = int(usage.get("prompt_tokens", input_tokens))
                    output_tokens = int(usage.get("completion_tokens", output_tokens))
                choices = data.get("choices", [])
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta", {}).get("content", "") or ""
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                if delta:
                    yield LLMStreamChunk(
                        delta=delta, provider_used=self._provider_label, model_used=model
                    )
        if not finish_reason:
            raise IncompleteStreamError("Missing finish_reason")
        yield LLMStreamChunk(
            delta="",
            provider_used=self._provider_label,
            model_used=model,
            is_final=True,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


register_provider("openai", OpenAIProvider)
