"""Deterministic local routing with operator-defined model tiers."""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

from llm_cache_router.models import Message


class Optimization(StrEnum):
    ECONOMY = "economy"
    BALANCED = "balanced"
    QUALITY = "quality"
    PRIVACY = "privacy"


@dataclass(frozen=True)
class RouteDecision:
    provider_model: str
    complexity: int
    reason: str


def complexity(messages: list[Message]) -> tuple[int, str]:
    """Score work locally on a 0..3 scale."""
    if any(not isinstance(m.get("content"), str) for m in messages):
        return 3, "structured content"
    request = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    size = sum(len(m["content"]) for m in messages)
    if size >= 8000:
        return 3, "long context"
    if re.search(
        r"(?i)(\b(debug|implement|refactor|prove|algorithm|architecture|optimize|code)\b|\x60{3}|напиши код|реализуй|оптимизир|архитектур|алгоритм|отлад|докажи)",
        request,
    ):
        return 3, "code or reasoning"
    if (
        size >= 1200
        or len(messages) > 4
        or re.search(r"(?i)(analy[sz]e|compare|explain|сравни|объясни|анализ)", request)
    ):
        return 2, "analysis or extended context"
    if re.fullmatch(
        r"(?i)\s*(hello|hi|hey|thanks|привет|здравствуй(?:те)?|спасибо)[\s!?.]*", request
    ):
        return 0, "greeting"
    return 1, "short request"


def is_local(provider: str, settings: dict[str, Any]) -> bool:
    if provider not in {"ollama", "openai_compatible"}:
        return False
    url = urlsplit(
        settings.get("base_url") or ("http://127.0.0.1:11434" if provider == "ollama" else "")
    )
    return (
        url.scheme in {"http", "https"}
        and url.hostname in {"localhost", "127.0.0.1", "::1"}
        and not url.username
        and not url.password
        and "\\" not in url.netloc
    )


class SmartStrategy:
    def __init__(
        self,
        providers: dict[str, dict[str, Any]],
        tiers: list[str] | None,
        optimization: Optimization,
    ):
        configured = [
            f"{p}/{m}" for p, settings in providers.items() for m in settings.get("models", [])
        ]
        self.tiers = list(configured if tiers is None else tiers)
        if (
            not self.tiers
            or not set(self.tiers) <= set(configured)
            or len(self.tiers) != len(set(self.tiers))
        ):
            raise ValueError("smart_models must contain distinct configured provider/model names")
        self.optimization = optimization
        if optimization == Optimization.PRIVACY:
            self.tiers = [
                k for k in self.tiers if is_local(k.split("/", 1)[0], providers[k.split("/", 1)[0]])
            ]
            if not self.tiers:
                raise ValueError("Privacy requires a loopback Ollama or OpenAI-compatible provider")

    def decide(self, messages: list[Message], model: str = "auto") -> RouteDecision:
        score, reason = complexity(messages)
        if model != "auto":
            for key in self.tiers:
                if model in {key, key.split("/", 1)[1]}:
                    return RouteDecision(key, score, "explicit model")
            raise ValueError("Requested model is outside the configured routing tiers")
        level = score
        if self.optimization == Optimization.ECONOMY:
            level = max(0, score - 1)
        elif self.optimization == Optimization.QUALITY:
            level = 3
        index = round(level * (len(self.tiers) - 1) / 3)
        return RouteDecision(self.tiers[index], score, f"{self.optimization.value}: {reason}")
