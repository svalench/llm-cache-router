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


def _finish(reason: str | None) -> str:
    if reason in ("STOP",):
        return "stop"
    if reason == "MAX_TOKENS":
        return "length"
    return (
        "content_filter"
        if reason in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "refusal")
        else "unknown"
    )


class GeminiProvider(LLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        if not config.api_key:
            raise ValueError("Gemini api_key is required")

    @classmethod
    def _chat(cls, messages: list[Message]) -> dict[str, Any]:
        contents = []
        system = []
        for m in messages:
            text = cls._extract_text_from_messages([m])
            if m.get("role") == "system":
                system.append({"text": text})
            else:
                contents.append(
                    {
                        "role": "model" if m.get("role") == "assistant" else "user",
                        "parts": [{"text": text}],
                    }
                )
        data: dict[str, Any] = {"contents": contents}
        if system:
            data["systemInstruction"] = {"parts": system}
        return data

    @staticmethod
    def _text(candidate: dict[str, Any]) -> str:
        parts = candidate.get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        async def _call() -> LLMResponse:
            started = time.perf_counter()
            generation_cfg: dict[str, Any] = {"temperature": temperature}
            payload: dict[str, Any] = {
                **self._chat(messages),
                "generationConfig": generation_cfg,
            }
            if max_tokens is not None:
                generation_cfg["maxOutputTokens"] = max_tokens

            response = await self._client.post(
                f"{self._base_url}/models/{model}:generateContent",
                headers={"x-goog-api-key": self.config.api_key or ""},
                json=payload,
            )
            if response.status_code >= 400:
                raise ProviderError.http(self.config.name, response.status_code)
            data = response.json()
            candidate = self._text(data["candidates"][0])
            usage = data.get("usageMetadata", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content=candidate,
                finish_reason=_finish(data["candidates"][0].get("finishReason")),
                provider_finish_reason=data["candidates"][0].get("finishReason"),
                provider_used="gemini",
                model_used=model,
                input_tokens=usage.get("promptTokenCount", 0),
                output_tokens=usage.get("candidatesTokenCount", 0),
                latency_ms=latency_ms,
                raw=data,
            )

        return await with_retry(
            _call,
            config=self.config.retry,
            operation_name=f"gemini/{model}",
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        generation_cfg: dict[str, Any] = {"temperature": temperature}
        payload: dict[str, Any] = {
            **self._chat(messages),
            "generationConfig": generation_cfg,
        }
        if max_tokens is not None:
            generation_cfg["maxOutputTokens"] = max_tokens

        url = f"{self._base_url}/models/{model}:streamGenerateContent?alt=sse"
        input_tokens = 0
        output_tokens = 0
        final_emitted = False
        async with self._client.stream(
            "POST", url, headers={"x-goog-api-key": self.config.api_key or ""}, json=payload
        ) as response:
            if response.status_code >= 400:
                raise ProviderError.http(self.config.name, response.status_code)

            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                data = json.loads(raw)
                usage = data.get("usageMetadata", {})
                if usage:
                    input_tokens = int(usage.get("promptTokenCount", input_tokens))
                    output_tokens = int(usage.get("candidatesTokenCount", output_tokens))

                candidates = data.get("candidates", [])
                if not candidates:
                    continue
                candidate = candidates[0]
                delta = self._text(candidate)
                finish_reason = candidate.get("finishReason")
                is_final = (
                    finish_reason is not None and finish_reason != "FINISH_REASON_UNSPECIFIED"
                )
                if is_final:
                    final_emitted = True

                yield LLMStreamChunk(
                    delta=delta,
                    provider_used="gemini",
                    model_used=model,
                    is_final=is_final,
                    finish_reason=_finish(finish_reason) if is_final else "stop",
                    provider_finish_reason=finish_reason,
                    input_tokens=input_tokens if is_final else None,
                    output_tokens=output_tokens if is_final else None,
                )

        if not final_emitted:
            raise IncompleteStreamError("Missing completion signal")


register_provider("gemini", GeminiProvider)
