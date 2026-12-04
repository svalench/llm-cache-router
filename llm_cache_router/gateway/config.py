from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from llm_cache_router.models import CacheConfig, RoutingStrategy
from llm_cache_router.router import LLMRouter, ProviderSettings


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class GatewayConfig(BaseModel):
    """Environment-driven configuration for the InferRoute OpenAI-compatible gateway."""

    host: str = "127.0.0.1"
    port: int = 8000
    providers: ProviderSettings = Field(default_factory=dict)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    strategy: RoutingStrategy = RoutingStrategy.CHEAPEST_FIRST
    fallback_chain: list[str] | None = None
    budget: dict[str, float] | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> GatewayConfig:
        source = os.environ if env is None else env
        providers: ProviderSettings = {}

        if openai_key := source.get("OPENAI_API_KEY", "").strip():
            providers["openai"] = {
                "api_key": openai_key,
                "models": _split_csv(source.get("OPENAI_MODELS")) or ["gpt-4o-mini", "gpt-4o"],
            }
            if openai_base := source.get("OPENAI_BASE_URL", "").strip():
                providers["openai"]["base_url"] = openai_base

        if anthropic_key := source.get("ANTHROPIC_API_KEY", "").strip():
            providers["anthropic"] = {
                "api_key": anthropic_key,
                "models": _split_csv(source.get("ANTHROPIC_MODELS"))
                or ["claude-3-5-sonnet", "claude-haiku"],
            }

        if gemini_key := source.get("GEMINI_API_KEY", "").strip():
            providers["gemini"] = {
                "api_key": gemini_key,
                "models": _split_csv(source.get("GEMINI_MODELS")) or ["gemini-1.5-flash"],
            }

        if ollama_models := _split_csv(source.get("OLLAMA_MODELS")):
            providers["ollama"] = {
                "base_url": source.get("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
                "models": ollama_models,
            }
        elif source.get("OLLAMA_BASE_URL", "").strip():
            providers["ollama"] = {
                "base_url": source["OLLAMA_BASE_URL"].strip(),
                "models": ["llama3.2"],
            }

        if minimax_key := source.get("MINIMAX_API_KEY", "").strip():
            providers["minimax"] = {
                "api_key": minimax_key,
                "models": _split_csv(source.get("MINIMAX_MODELS")) or ["MiniMax-Text-01"],
            }
            if minimax_base := source.get("MINIMAX_BASE_URL", "").strip():
                providers["minimax"]["base_url"] = minimax_base

        if qwen_key := source.get("QWEN_API_KEY", "").strip():
            providers["qwen"] = {
                "api_key": qwen_key,
                "models": _split_csv(source.get("QWEN_MODELS")) or ["qwen-plus"],
            }
            if qwen_base := source.get("QWEN_BASE_URL", "").strip():
                providers["qwen"]["base_url"] = qwen_base

        if compat_base := source.get("OPENAI_COMPATIBLE_BASE_URL", "").strip():
            compat_cfg: dict[str, Any] = {
                "base_url": compat_base,
                "models": _split_csv(source.get("OPENAI_COMPATIBLE_MODELS")) or ["default"],
            }
            if compat_key := source.get("OPENAI_COMPATIBLE_API_KEY", "").strip():
                compat_cfg["api_key"] = compat_key
            providers["openai_compatible"] = compat_cfg

        dim_raw = source.get("EMBEDDING_DIMENSION", "").strip()
        cache = CacheConfig(
            backend=source.get("CACHE_BACKEND", "memory").strip() or "memory",
            threshold=float(source.get("CACHE_THRESHOLD", "0.92")),
            ttl=int(source.get("CACHE_TTL", "3600")),
            max_entries=int(source.get("CACHE_MAX_ENTRIES", "10000")),
            key_version=source.get("CACHE_KEY_VERSION", "v1").strip() or "v1",
            exact_match=_parse_bool(source.get("CACHE_EXACT_MATCH"), default=False),
            embedding_model=source.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
            or "all-MiniLM-L6-v2",
            embedding_dimension=int(dim_raw) if dim_raw else None,
            allow_hash_fallback=_parse_bool(source.get("ALLOW_HASH_FALLBACK"), default=False),
            redis_url=source.get("REDIS_URL", "redis://localhost:6379/0").strip(),
            qdrant_url=source.get("QDRANT_URL", "http://localhost:6333").strip(),
            qdrant_api_key=source.get("QDRANT_API_KEY", "").strip() or None,
        )

        budget: dict[str, float] = {}
        if daily := source.get("DAILY_BUDGET_USD", "").strip():
            budget["daily_usd"] = float(daily)
        if monthly := source.get("MONTHLY_BUDGET_USD", "").strip():
            budget["monthly_usd"] = float(monthly)

        strategy_raw = source.get("ROUTING_STRATEGY", RoutingStrategy.CHEAPEST_FIRST.value).strip()
        strategy = RoutingStrategy(strategy_raw)
        fallback_chain = _split_csv(source.get("FALLBACK_CHAIN")) or None

        return cls(
            host=source.get("INFERROUTE_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(source.get("INFERROUTE_PORT", "8000")),
            providers=providers,
            cache=cache,
            strategy=strategy,
            fallback_chain=fallback_chain,
            budget=budget or None,
        )


def build_router_from_env(env: Mapping[str, str] | None = None) -> LLMRouter:
    """Create an ``LLMRouter`` from environment variables."""
    cfg = GatewayConfig.from_env(env)
    return LLMRouter(
        providers=cfg.providers,
        cache=cfg.cache,
        strategy=cfg.strategy,
        budget=cfg.budget,
        fallback_chain=cfg.fallback_chain,
    )
