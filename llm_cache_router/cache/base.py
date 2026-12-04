from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from llm_cache_router.models import CacheEntry, LLMResponse, Message


@dataclass(frozen=True, slots=True)
class CacheEligibility:
    """Result of evaluating whether a request can safely read/write the semantic cache."""

    cacheable: bool
    fingerprint: str | None = None
    reason: str | None = None


def _canonicalize_json_value(value: Any) -> Any:
    """Normalize nested dicts/lists/numbers for order-independent JSON hashing."""
    if isinstance(value, dict):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_canonicalize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_canonicalize_json_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float cannot be canonically serialized")
        return value
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"Unsupported type for canonical cache fingerprinting: {type(value).__name__}")


def _normalize_stop(stop: str | list[str] | None) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    return list(stop)


def build_cache_request_fingerprint(
    *,
    model: str | None = None,
    provider: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    max_completion_tokens: int | None = None,
    top_p: float | None = None,
    stop: str | list[str] | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
    n: int = 1,
    response_format: dict[str, Any] | str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
) -> str:
    """Build a deterministic SHA-256 fingerprint of output-affecting request parameters.

    Never include credentials, API keys, or sensitive provider configuration.
    """
    payload = {
        "model": model,
        "provider": provider,
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "max_completion_tokens": max_completion_tokens,
        "top_p": float(top_p) if top_p is not None else None,
        "stop": _normalize_stop(stop),
        "frequency_penalty": float(frequency_penalty) if frequency_penalty is not None else None,
        "presence_penalty": float(presence_penalty) if presence_penalty is not None else None,
        "seed": seed,
        "n": int(n),
        "response_format": _canonicalize_json_value(response_format),
        "tools": _canonicalize_json_value(tools),
        "tool_choice": _canonicalize_json_value(tool_choice),
        "parallel_tool_calls": parallel_tool_calls,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def evaluate_cache_eligibility(
    *,
    model: str | None = None,
    provider: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    max_completion_tokens: int | None = None,
    top_p: float | None = None,
    stop: str | list[str] | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
    n: int = 1,
    response_format: dict[str, Any] | str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    extra_params: dict[str, Any] | None = None,
) -> CacheEligibility:
    """Determine if a request is safely cacheable and compute its canonical fingerprint."""
    if n > 1:
        return CacheEligibility(cacheable=False, reason="n_gt_1")
    if tools:
        return CacheEligibility(cacheable=False, reason="tools_present")
    if tool_choice is not None or parallel_tool_calls is not None:
        return CacheEligibility(cacheable=False, reason="tool_config_present")
    if extra_params:
        return CacheEligibility(cacheable=False, reason="unsupported_extra_params")

    try:
        fingerprint = build_cache_request_fingerprint(
            model=model,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            n=n,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
    except (TypeError, ValueError):
        return CacheEligibility(cacheable=False, reason="unhashable_parameters")

    return CacheEligibility(cacheable=True, fingerprint=fingerprint)


class CacheBackend(ABC):
    @abstractmethod
    async def get(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[CacheEntry | None, float | None]:
        raise NotImplementedError

    @abstractmethod
    async def set(
        self,
        messages: list[Message],
        response: LLMResponse,
        *,
        model: str | None = None,
        request_fingerprint: str | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def clear(self) -> None:
        raise NotImplementedError

    async def invalidate(self, *, model: str | None = None) -> int:
        """Инвалидация записей кэша. Возвращает число удалённых записей.

        Если ``model`` передан — удаляются только записи этой модели,
        иначе — все записи. Бэкенды, не поддерживающие выборочное удаление,
        могут выбросить NotImplementedError.
        """
        raise NotImplementedError("This cache backend does not support invalidate()")

    async def close(self) -> None:
        return None

    def stats(self) -> dict[str, int]:
        return {}

    @staticmethod
    def _model_matches(entry_model: str | None, requested_model: str | None) -> bool:
        if requested_model is None:
            return True
        return entry_model == requested_model

    @staticmethod
    def _fingerprint_matches(
        entry_fingerprint: str | None, requested_fingerprint: str | None
    ) -> bool:
        if requested_fingerprint is None:
            return entry_fingerprint is None
        return entry_fingerprint == requested_fingerprint

    @staticmethod
    def _short_hash(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    @classmethod
    def _hash_media_value(cls, value: str, prefix: str) -> str:
        return f"{prefix}:{cls._short_hash(value)}"

    @classmethod
    def _media_fingerprint_from_block(cls, block: dict[str, Any]) -> str | None:
        btype = block.get("type", "")
        if btype == "text":
            return None
        if btype == "image_url":
            url = block.get("image_url", {}).get("url", "")
            if not url:
                return None
            if url.startswith("data:"):
                data_part = url.split(",", 1)[-1] if "," in url else url
                return cls._hash_media_value(data_part, "img")
            return cls._hash_media_value(url, "img_url")
        if btype == "image":
            source = block.get("source", {})
            data = source.get("data", "")
            if data:
                return cls._hash_media_value(data, "img")
            return None
        if btype in {"input_audio", "audio"}:
            audio = block.get("input_audio") or block.get("audio") or {}
            data = audio.get("data", "")
            if data:
                return cls._hash_media_value(data, "audio")
            return None
        if btype in {"video", "input_video"}:
            video = block.get("video") or block.get("input_video") or {}
            url = video.get("url", "")
            data = video.get("data", "")
            if data:
                return cls._hash_media_value(data, "video")
            if url:
                return cls._hash_media_value(url, "video_url")
            return None
        # Неизвестный блок — стабильный хэш JSON без полного base64 в query
        return cls._hash_media_value(json.dumps(block, sort_keys=True, default=str), "block")

    @classmethod
    def _content_to_text(cls, content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return str(content)

        text_parts: list[str] = []
        media_hashes: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                text_parts.append(block.get("text", ""))
                continue
            fingerprint = cls._media_fingerprint_from_block(block)
            if fingerprint:
                media_hashes.append(fingerprint)

        combined = " ".join(text_parts).strip()
        if media_hashes:
            suffix = " [" + ",".join(media_hashes) + "]"
            combined = (combined + suffix) if combined else suffix.strip()
        return combined

    @classmethod
    def _messages_to_text(cls, messages: list[Message]) -> str:
        chunks: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            name = msg.get("name")
            role_label = f"{role}({name})" if name else str(role)
            content = msg.get("content", "")
            normalized = cls._content_to_text(content)
            # Escape message boundaries so user text cannot impersonate another role.
            escaped_role = json.dumps(role_label, ensure_ascii=False)[1:-1]
            escaped_content = json.dumps(normalized, ensure_ascii=False)[1:-1]
            chunks.append(f"{escaped_role}:{escaped_content}")
        return "\n".join(chunks).strip()
