from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    IncompleteStreamError,
    LLMProvider,
    ProviderConfig,
    ProviderError,
)
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry


def _finish(reason: str | None) -> str:
    if reason in ("end_turn", "stop_sequence"):
        return "stop"
    if reason == "max_tokens":
        return "length"
    return (
        "content_filter"
        if reason in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "refusal")
        else "unknown"
    )


class AnthropicProvider(LLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = config.base_url or "https://api.anthropic.com/v1"
        if not config.api_key:
            raise ValueError("Anthropic api_key is required")

    @staticmethod
    def _chat(messages: list[Message]) -> dict:
        system = [m["content"] for m in messages if m.get("role") == "system"]
        payload = {"messages": [m for m in messages if m.get("role") != "system"]}
        if system:
            payload["system"] = [{"type": "text", "text": text} for text in system]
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
            payload = {
                "model": model,
                **self._chat(messages),
                "temperature": temperature,
                "max_tokens": max_tokens or 512,
            }
            response = await self._client.post(
                f"{self._base_url}/messages",
                headers={
                    "x-api-key": self.config.api_key or "",
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            if response.status_code >= 400:
                raise ProviderError.http(self.config.name, response.status_code)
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
                finish_reason=_finish(data.get("stop_reason")),
                provider_finish_reason=data.get("stop_reason"),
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
        payload = {
            "model": model,
            **self._chat(messages),
            "temperature": temperature,
            "max_tokens": max_tokens or 512,
            "stream": True,
        }
        input_tokens = 0
        output_tokens = 0
        final_emitted = False
        reason = None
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
                raise ProviderError.http(self.config.name, response.status_code)
            event_type = ""
            async for line in response.aiter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                data = json.loads(raw)
                event_type = data.get("type", event_type)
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
                    reason = data.get("delta", {}).get("stop_reason") or reason
                    usage = data.get("usage", {})
                    output_tokens = int(usage.get("output_tokens", output_tokens))
                elif event_type == "message_stop":
                    final_emitted = True
                    yield LLMStreamChunk(
                        delta="",
                        provider_used="anthropic",
                        model_used=model,
                        is_final=True,
                        finish_reason=_finish(reason),
                        provider_finish_reason=reason,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
        if not final_emitted:
            raise IncompleteStreamError("Missing completion signal")


register_provider("anthropic", AnthropicProvider)
