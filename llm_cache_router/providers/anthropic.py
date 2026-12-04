from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    LLMProvider,
    ProviderConfig,
    raise_provider_http_error,
)
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry

# Anthropic Messages API requires max_tokens on every request.
DEFAULT_MAX_TOKENS = 4096


class AnthropicProvider(LLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = (config.base_url or "https://api.anthropic.com/v1").rstrip("/")
        if not config.api_key:
            raise ValueError("Anthropic api_key is required")

    @staticmethod
    def _build_payload(
        messages: list[Message],
        model: str,
        temperature: float,
        max_tokens: int | None,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        converted_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                text = LLMProvider._extract_text_from_messages([msg])
                if text:
                    system_parts.append(text)
                continue
            converted_messages.append({"role": role, "content": content})

        payload: dict[str, Any] = {
            "model": model,
            "messages": converted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if stream:
            payload["stream"] = True
        return payload

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        async def _call() -> LLMResponse:
            started = time.perf_counter()
            payload = self._build_payload(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
            )
            response = await self._client.post(
                f"{self._base_url}/messages",
                headers={
                    "x-api-key": self.config.api_key or "",
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            if response.status_code >= 400:
                raise_provider_http_error("Anthropic", response)
            data = response.json()
            text_parts = [
                item.get("text", "")
                for item in data.get("content", [])
                if item.get("type") == "text"
            ]
            usage = data.get("usage", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content="".join(text_parts),
                provider_used="anthropic",
                model_used=model,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                latency_ms=latency_ms,
                raw=data,
            )

        return await with_retry(
            _call,
            config=self.config.retry,
            operation_name=f"anthropic/{model}",
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        payload = self._build_payload(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        input_tokens = 0
        output_tokens = 0
        final_emitted = False
        async with self._client.stream(
            "POST",
            f"{self._base_url}/messages",
            headers={
                "x-api-key": self.config.api_key or "",
                "anthropic-version": "2023-06-01",
            },
            json=payload,
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="ignore")
                raise_provider_http_error("Anthropic", response, body_text=body)
            event_type = ""
            async for line in response.aiter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    event_type = line[7:].strip()
                    continue
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                if event_type == "message_start":
                    usage = data.get("message", {}).get("usage", {})
                    input_tokens = int(usage.get("input_tokens", input_tokens))
                elif event_type == "content_block_delta":
                    delta = data.get("delta", {}).get("text", "")
                    if delta:
                        yield LLMStreamChunk(
                            delta=delta,
                            provider_used="anthropic",
                            model_used=model,
                            is_final=False,
                        )
                elif event_type == "message_delta":
                    usage = data.get("usage", {})
                    output_tokens = int(usage.get("output_tokens", output_tokens))
                elif event_type == "message_stop":
                    final_emitted = True
                    yield LLMStreamChunk(
                        delta="",
                        provider_used="anthropic",
                        model_used=model,
                        is_final=True,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
        if not final_emitted:
            yield LLMStreamChunk(
                delta="",
                provider_used="anthropic",
                model_used=model,
                is_final=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )


register_provider("anthropic", AnthropicProvider)
