from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    LLMProvider,
    ProviderConfig,
    raise_provider_http_error,
)
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry


async def iter_openai_sse_chunks(
    response: httpx.Response,
    provider_label: str,
    model: str,
) -> AsyncGenerator[LLMStreamChunk, None]:
    """Parse OpenAI-format SSE lines, capturing trailing usage chunks without double-counting."""
    input_tokens = 0
    output_tokens = 0
    saw_usage = False
    pending_finish = False
    last_finish_reason: str | None = None
    final_emitted = False

    async for line in response.aiter_lines():
        if not line or not line.startswith("data: "):
            continue
        raw = line[6:].strip()
        if raw == "[DONE]":
            break
        data = json.loads(raw)
        usage = data.get("usage")
        if isinstance(usage, dict) and usage:
            input_tokens = int(usage.get("prompt_tokens", input_tokens))
            output_tokens = int(usage.get("completion_tokens", output_tokens))
            saw_usage = True

        choices = data.get("choices", [])
        if not choices:
            if saw_usage and pending_finish and not final_emitted:
                final_emitted = True
                yield LLMStreamChunk(
                    delta="",
                    provider_used=provider_label,
                    model_used=model,
                    is_final=True,
                    finish_reason=last_finish_reason or "stop",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            continue

        choice = choices[0]
        delta = choice.get("delta", {}).get("content", "") or ""
        finish_reason = choice.get("finish_reason")
        has_finish = finish_reason is not None
        if has_finish:
            last_finish_reason = str(finish_reason)

        if has_finish and saw_usage and not final_emitted:
            final_emitted = True
            yield LLMStreamChunk(
                delta=delta,
                provider_used=provider_label,
                model_used=model,
                is_final=True,
                finish_reason=last_finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            continue

        if has_finish:
            pending_finish = True
            if delta:
                yield LLMStreamChunk(
                    delta=delta,
                    provider_used=provider_label,
                    model_used=model,
                    is_final=False,
                )
            continue

        yield LLMStreamChunk(
            delta=delta,
            provider_used=provider_label,
            model_used=model,
            is_final=False,
        )

    if not final_emitted:
        yield LLMStreamChunk(
            delta="",
            provider_used=provider_label,
            model_used=model,
            is_final=True,
            finish_reason=last_finish_reason or "stop",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions API (или любой другой сервис с тем же протоколом).

    Для self-hosted и агрегирующих endpoint'ов (OpenRouter, vLLM, llama.cpp server,
    LiteLLM proxy, ...) используйте OpenAICompatibleProvider с явным base_url.
    """

    _require_api_key = True
    _supports_stream_options = True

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

    def _build_payload(
        self,
        *,
        messages: list[Message],
        model: str,
        temperature: float,
        max_tokens: int | None,
        stream: bool,
        extra_params: dict[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        max_completion_tokens = extra_params.get("max_completion_tokens")
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        elif max_tokens is not None:
            payload["max_tokens"] = max_tokens

        for key in (
            "top_p",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "n",
            "response_format",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        ):
            value = extra_params.get(key)
            if value is not None:
                payload[key] = value

        if stream:
            payload["stream"] = True
            if self._supports_stream_options:
                payload["stream_options"] = {"include_usage": True}
        return payload

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **extra_params: Any,
    ) -> LLMResponse:
        async def _call() -> LLMResponse:
            started = time.perf_counter()
            payload = self._build_payload(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                extra_params=extra_params,
            )

            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers=self._auth_headers,
                json=payload,
            )
            if response.status_code >= 400:
                raise_provider_http_error(self._provider_label, response)
            data = response.json()
            choice = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content=choice,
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
            operation_name=f"{self._provider_label}/{model}",
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **extra_params: Any,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        payload = self._build_payload(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            extra_params=extra_params,
        )

        async with self._client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers=self._auth_headers,
            json=payload,
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="ignore")
                raise_provider_http_error(self._provider_label, response, body_text=body)
            async for chunk in iter_openai_sse_chunks(response, self._provider_label, model):
                yield chunk


register_provider("openai", OpenAIProvider)
