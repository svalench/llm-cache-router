from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message
from llm_cache_router.providers.base import (
    LLMProvider,
    ProviderConfig,
    ProviderError,
    raise_provider_http_error,
)
from llm_cache_router.providers.registry import register_provider
from llm_cache_router.retry import with_retry

_BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
}


class GeminiProvider(LLMProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = (
            config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        if not config.api_key:
            raise ValueError("Gemini api_key is required")

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.config.api_key or ""}

    @classmethod
    def _message_to_parts(cls, msg: Message) -> list[dict[str, str]]:
        content = msg.get("content", "")
        if isinstance(content, str):
            return [{"text": content}]
        if isinstance(content, list):
            parts: list[dict[str, str]] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        parts.append({"text": str(text)})
            if parts:
                return parts
        return [{"text": cls._extract_text_from_messages([msg])}]

    @classmethod
    def _build_payload(
        cls,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                text = cls._extract_text_from_messages([msg])
                if text:
                    system_parts.append(text)
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": cls._message_to_parts(msg)})

        generation_cfg: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            generation_cfg["maxOutputTokens"] = max_tokens

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    @staticmethod
    def _extract_candidate_text(data: dict[str, Any]) -> str:
        prompt_feedback = data.get("promptFeedback") or {}
        block_reason = prompt_feedback.get("blockReason")
        candidates = data.get("candidates") or []
        if not candidates:
            if block_reason:
                raise ProviderError(
                    f"Gemini prompt blocked: {block_reason}",
                    retryable=False,
                )
            raise ProviderError("Gemini returned no candidates", retryable=False)

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
        finish_reason = candidate.get("finishReason")
        if not text and finish_reason in _BLOCKED_FINISH_REASONS:
            raise ProviderError(
                f"Gemini response blocked: {finish_reason}",
                retryable=False,
            )
        return text

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        async def _call() -> LLMResponse:
            started = time.perf_counter()
            payload = self._build_payload(messages, temperature, max_tokens)

            response = await self._client.post(
                f"{self._base_url}/models/{model}:generateContent",
                headers=self._auth_headers,
                json=payload,
            )
            if response.status_code >= 400:
                raise_provider_http_error("Gemini", response)
            data = response.json()
            text = self._extract_candidate_text(data)
            usage = data.get("usageMetadata", {})
            latency_ms = int((time.perf_counter() - started) * 1000)
            return LLMResponse(
                content=text,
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
        payload = self._build_payload(messages, temperature, max_tokens)
        url = f"{self._base_url}/models/{model}:streamGenerateContent?alt=sse"
        input_tokens = 0
        output_tokens = 0
        final_emitted = False
        async with self._client.stream(
            "POST", url, headers=self._auth_headers, json=payload
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="ignore")
                raise_provider_http_error("Gemini", response, body_text=body)

            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if not raw:
                    continue
                data = json.loads(raw)
                usage = data.get("usageMetadata", {})
                if usage:
                    input_tokens = int(usage.get("promptTokenCount", input_tokens))
                    output_tokens = int(usage.get("candidatesTokenCount", output_tokens))

                prompt_feedback = data.get("promptFeedback") or {}
                block_reason = prompt_feedback.get("blockReason")
                candidates = data.get("candidates") or []
                if not candidates:
                    if block_reason:
                        raise ProviderError(
                            f"Gemini prompt blocked: {block_reason}",
                            retryable=False,
                        )
                    continue
                candidate = candidates[0]
                parts = (candidate.get("content") or {}).get("parts") or []
                delta = "".join(
                    str(part.get("text", "")) for part in parts if isinstance(part, dict)
                )
                finish_reason = candidate.get("finishReason")
                if not delta and finish_reason in _BLOCKED_FINISH_REASONS:
                    raise ProviderError(
                        f"Gemini response blocked: {finish_reason}",
                        retryable=False,
                    )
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
                    input_tokens=input_tokens if is_final else None,
                    output_tokens=output_tokens if is_final else None,
                )

        if not final_emitted:
            yield LLMStreamChunk(
                delta="",
                provider_used="gemini",
                model_used=model,
                is_final=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )


register_provider("gemini", GeminiProvider)
