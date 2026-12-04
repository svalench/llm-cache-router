from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

import llm_cache_router.providers  # noqa: F401
from llm_cache_router.cache.base import CacheBackend, CacheEligibility, evaluate_cache_eligibility
from llm_cache_router.cache.memory import InMemorySemanticCache
from llm_cache_router.cache.qdrant import QdrantSemanticCache
from llm_cache_router.cache.redis import RedisSemanticCache
from llm_cache_router.cost.tracker import CostTracker
from llm_cache_router.models import (
    CacheConfig,
    LLMResponse,
    LLMStreamChunk,
    Message,
    ModelUsageStat,
    RouterStats,
    RoutingStrategy,
    TokenUsage,
    WarmupEntry,
)
from llm_cache_router.providers.base import LLMProvider, ProviderConfig
from llm_cache_router.providers.registry import get_provider_class
from llm_cache_router.retry import RetryConfig
from llm_cache_router.strategies.cheapest import CheapestFirstStrategy
from llm_cache_router.strategies.fallback import FallbackChainStrategy
from llm_cache_router.strategies.fastest import FastestFirstStrategy

ProviderSettings = dict[str, dict[str, Any]]
logger = logging.getLogger(__name__)


class LLMRouter:
    def __init__(
        self,
        providers: ProviderSettings,
        cache: CacheConfig | None = None,
        strategy: RoutingStrategy = RoutingStrategy.CHEAPEST_FIRST,
        budget: dict | None = None,
        fallback_chain: list[str] | None = None,
    ) -> None:
        self._provider_settings = providers
        self._cache_config = cache or CacheConfig()
        self._providers = self._build_providers(providers)
        self._model_to_provider_names = self._build_model_index(providers)
        self._cache: CacheBackend = self._build_cache(self._cache_config)
        self._cost_tracker = CostTracker(budget=budget)

        self._strategy_type = strategy
        self._cheapest = CheapestFirstStrategy()
        self._fastest = FastestFirstStrategy()
        self._fallback = FallbackChainStrategy(
            chain=fallback_chain or self._provider_model_keys(),
            timeout=10.0,
        )

        self._total_requests = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._total_cost_usd = 0.0
        self._saved_cost_usd = 0.0
        self._provider_usage: dict[str, int] = {}
        self._model_usage: dict[str, ModelUsageStat] = {}
        self._usage_lock = asyncio.Lock()

    async def __aenter__(self) -> LLMRouter:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        del exc_type, exc_val, exc_tb
        await self.close()

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        *,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
        n: int = 1,
        max_completion_tokens: int | None = None,
        response_format: dict[str, Any] | str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> LLMResponse:
        await self._increment_total_requests()

        eligibility = self._evaluate_cache(
            model=model,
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
            extra_params=extra_params,
        )
        if eligibility.cacheable:
            cache_entry, similarity = await self._cache.get(
                messages,
                model=model,
                request_fingerprint=eligibility.fingerprint,
            )
            if cache_entry is not None:
                await self._record_cache_hit(cache_entry.response.cost_usd)
                cached = cache_entry.response.model_copy(deep=True)
                cached.cache_hit = True
                cached.cache_similarity = similarity
                return cached
            await self._record_cache_miss()
        else:
            logger.debug("Cache bypassed for complete(): %s", eligibility.reason)

        effective_max_tokens = max_tokens if max_tokens is not None else max_completion_tokens
        extra_call_kwargs = self._collect_provider_extra_kwargs(
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            n=n,
            max_completion_tokens=max_completion_tokens,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            extra_params=extra_params,
        )

        if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN:
            response = await self._fallback.execute(
                lambda pm: self._call_provider(
                    provider_model_key=pm,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    extra_kwargs=extra_call_kwargs,
                )
            )
        else:
            provider_model_key = await self._select_provider_model(model=model)
            response = await self._call_provider(
                provider_model_key=provider_model_key,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=effective_max_tokens,
                extra_kwargs=extra_call_kwargs,
            )

        response.cache_hit = False
        usage = TokenUsage(input_tokens=response.input_tokens, output_tokens=response.output_tokens)
        provider_name, model_name = self._split_provider_model(
            response.provider_used, response.model_used
        )
        response.cost_usd = await self._cost_tracker.record(provider_name, model_name, usage)
        await self._record_total_cost(response.cost_usd)
        await self._record_usage(provider_name, model_name, response)

        if self._strategy_type == RoutingStrategy.FASTEST_FIRST:
            self._fastest.observe(f"{provider_name}/{model_name}", response.latency_ms)

        if eligibility.cacheable:
            await self._cache.set(
                messages,
                response,
                model=model,
                request_fingerprint=eligibility.fingerprint,
            )
        return response

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        *,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
        n: int = 1,
        max_completion_tokens: int | None = None,
        response_format: dict[str, Any] | str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        await self._increment_total_requests()

        eligibility = self._evaluate_cache(
            model=model,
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
            extra_params=extra_params,
        )
        if eligibility.cacheable:
            cache_entry, similarity = await self._cache.get(
                messages,
                model=model,
                request_fingerprint=eligibility.fingerprint,
            )
            if cache_entry is not None:
                await self._record_cache_hit(cache_entry.response.cost_usd)
                yield LLMStreamChunk(
                    delta=cache_entry.response.content,
                    provider_used=cache_entry.response.provider_used,
                    model_used=cache_entry.response.model_used,
                    is_final=True,
                    cache_hit=True,
                    cache_similarity=similarity,
                    cost_usd=0.0,
                )
                return
            await self._record_cache_miss()
        else:
            logger.debug("Cache bypassed for stream(): %s", eligibility.reason)

        effective_max_tokens = max_tokens if max_tokens is not None else max_completion_tokens
        extra_call_kwargs = self._collect_provider_extra_kwargs(
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            n=n,
            max_completion_tokens=max_completion_tokens,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            extra_params=extra_params,
        )

        if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN:
            last_exc: Exception | None = None
            for provider_model_key in self._fallback.chain:
                provider_name, model_name = self._split_provider_model(
                    provider_model_key, fallback_model=model
                )
                provider = self._providers.get(provider_name)
                if provider is None:
                    continue
                try:
                    async for chunk in self._stream_from_provider(
                        provider=provider,
                        provider_name=provider_name,
                        model_name=model_name,
                        cache_model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=effective_max_tokens,
                        cache_fingerprint=eligibility.fingerprint,
                        should_cache=eligibility.cacheable,
                        extra_kwargs=extra_call_kwargs,
                    ):
                        yield chunk
                    return
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning("Stream fallback: %s failed: %s", provider_model_key, exc)
                    continue
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("No available providers in fallback chain")

        provider_model_key = await self._select_provider_model(model=model)
        provider_name, model_name = self._split_provider_model(
            provider_model_key, fallback_model=model
        )
        provider = self._providers[provider_name]
        async for chunk in self._stream_from_provider(
            provider=provider,
            provider_name=provider_name,
            model_name=model_name,
            cache_model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=effective_max_tokens,
            cache_fingerprint=eligibility.fingerprint,
            should_cache=eligibility.cacheable,
            extra_kwargs=extra_call_kwargs,
        ):
            yield chunk

    def configured_models(self) -> list[dict[str, str]]:
        """Return configured provider/model pairs without exposing credentials."""
        models: list[dict[str, str]] = []
        seen: set[str] = set()
        for provider_name, cfg in self._provider_settings.items():
            for model_name in cfg.get("models", []):
                model_id = str(model_name)
                if model_id in seen:
                    continue
                seen.add(model_id)
                models.append({"id": model_id, "owned_by": str(provider_name)})
        return models

    async def readiness_status(self) -> dict[str, Any]:
        """Inspect lightweight cache and provider readiness without leaking secrets."""
        cache_ready = True
        cache_detail = "ok"
        backend = self._cache_config.backend
        try:
            if backend == "redis":
                redis_client = getattr(self._cache, "_redis", None)
                ping = getattr(redis_client, "ping", None)
                if callable(ping):
                    await asyncio.wait_for(ping(), timeout=1.0)
            elif backend == "qdrant":
                qdrant_client = getattr(self._cache, "_client", None)
                get_collections = getattr(qdrant_client, "get_collections", None)
                if callable(get_collections):
                    await asyncio.wait_for(get_collections(), timeout=1.0)
        except Exception as exc:  # noqa: BLE001
            cache_ready = False
            cache_detail = type(exc).__name__

        return {
            "cache_backend": backend,
            "cache_ready": cache_ready,
            "cache_detail": cache_detail,
            "providers_configured": len(self._providers),
            "models_available": len(self.configured_models()),
        }

    def stats(self) -> RouterStats:
        total = self._total_requests or 1
        cost_stats = self._cost_tracker.stats()
        cache_stats = self._cache.stats()
        return RouterStats(
            cache_hit_rate=round(self._cache_hits / total, 4),
            total_requests=self._total_requests,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            cache_evictions=cache_stats.get("evictions", 0),
            total_cost_usd=round(self._total_cost_usd, 6),
            saved_cost_usd=round(self._saved_cost_usd, 6),
            provider_usage=dict(self._provider_usage),
            model_usage=dict(self._model_usage),
            daily_spend_usd=cost_stats["daily_spend_usd"],
            monthly_spend_usd=cost_stats["monthly_spend_usd"],
            budget_remaining_usd=cost_stats["budget_remaining_usd"],
            monthly_budget_remaining_usd=cost_stats["monthly_budget_remaining_usd"],
        )

    def metrics_snapshot(self) -> dict[str, Any]:
        router_stats = self.stats()
        cost_stats = self._cost_tracker.stats()
        cache_stats = self._cache.stats()
        return {
            "total_requests": router_stats.total_requests,
            "cache_hits": router_stats.cache_hits,
            "cache_misses": router_stats.cache_misses,
            "cache_hit_rate": router_stats.cache_hit_rate,
            "cache_evictions": router_stats.cache_evictions,
            "total_cost_usd": router_stats.total_cost_usd,
            "saved_cost_usd": router_stats.saved_cost_usd,
            "daily_spend_usd": cost_stats["daily_spend_usd"],
            "monthly_spend_usd": cost_stats["monthly_spend_usd"],
            "budget_remaining_usd": cost_stats["budget_remaining_usd"],
            "monthly_budget_remaining_usd": cost_stats["monthly_budget_remaining_usd"],
            "provider_usage": dict(self._provider_usage),
            "model_usage": {k: v.model_dump() for k, v in self._model_usage.items()},
            "cache_backend_stats": cache_stats,
        }

    async def invalidate_cache(self, model: str | None = None) -> int:
        """Инвалидация кэша. Возвращает число удалённых записей.

        Если ``model`` передан — удаляются только записи этой модели,
        иначе — все записи кэша.
        """
        return await self._cache.invalidate(model=model)

    async def clear_cache(self) -> None:
        """Полная очистка кэша (все модели и версии ключей)."""
        await self._cache.clear()

    async def close(self) -> None:
        if hasattr(self._cache, "close"):
            await self._cache.close()
        for provider in self._providers.values():
            await provider.close()

    async def warmup(
        self,
        entries: list[WarmupEntry],
        *,
        concurrency: int = 5,
        skip_cached: bool = True,
    ) -> dict[str, int]:
        semaphore = asyncio.Semaphore(concurrency)
        results = {"warmed": 0, "skipped": 0, "failed": 0}

        async def _warm_one(entry: WarmupEntry) -> None:
            async with semaphore:
                if skip_cached:
                    eligibility = self._evaluate_cache(
                        model=entry.model,
                        temperature=entry.temperature,
                        max_tokens=entry.max_tokens,
                    )
                    if eligibility.cacheable:
                        cached, _ = await self._cache.get(
                            entry.messages,
                            model=entry.model,
                            request_fingerprint=eligibility.fingerprint,
                        )
                        if cached is not None:
                            results["skipped"] += 1
                            return
                try:
                    await self.complete(
                        messages=entry.messages,
                        model=entry.model,
                        temperature=entry.temperature,
                        max_tokens=entry.max_tokens,
                    )
                    results["warmed"] += 1
                    first_content = entry.messages[0].get("content", "") if entry.messages else ""
                    logger.info("Cache warmed: %s", first_content[:60])
                except Exception as exc:  # noqa: BLE001
                    results["failed"] += 1
                    logger.warning("Warmup failed for entry: %s", exc)

        await asyncio.gather(*[_warm_one(entry) for entry in entries])
        return results

    def _build_cache(self, config: CacheConfig) -> CacheBackend:
        if config.backend == "memory":
            return InMemorySemanticCache(config)
        if config.backend == "redis":
            return RedisSemanticCache(config)
        if config.backend == "qdrant":
            try:
                return QdrantSemanticCache(config)
            except RuntimeError as exc:
                raise RuntimeError(
                    "Failed to initialize qdrant cache backend. "
                    "Install optional dependency: pip install 'llm-cache-router[qdrant]'"
                ) from exc
        raise ValueError(f"Unsupported cache backend: {config.backend}")

    @staticmethod
    def _build_providers(providers: ProviderSettings) -> dict[str, LLMProvider]:
        instances: dict[str, LLMProvider] = {}
        for provider_name, raw_cfg in providers.items():
            cfg = ProviderConfig(
                name=provider_name,
                api_key=raw_cfg.get("api_key"),
                base_url=raw_cfg.get("base_url"),
                timeout=float(raw_cfg.get("timeout", 30.0)),
                retry=RetryConfig(
                    attempts=int(raw_cfg.get("retry_attempts", 3)),
                    base_delay_sec=float(raw_cfg.get("retry_base_delay", 0.5)),
                    max_delay_sec=float(raw_cfg.get("retry_max_delay", 10.0)),
                ),
            )
            provider_cls = get_provider_class(provider_name)
            instances[provider_name] = provider_cls(cfg)
        return instances

    @staticmethod
    def _build_model_index(providers: ProviderSettings) -> dict[str, list[str]]:
        index: dict[str, list[str]] = {}
        for provider_name, cfg in providers.items():
            for model_name in cfg.get("models", []):
                index.setdefault(model_name, []).append(provider_name)
        return index

    def _provider_model_keys(self) -> list[str]:
        keys: list[str] = []
        for provider_name, cfg in self._provider_settings.items():
            for model_name in cfg.get("models", []):
                keys.append(f"{provider_name}/{model_name}")
        return keys

    async def _select_provider_model(self, model: str) -> str:
        providers_for_model = self._model_to_provider_names.get(model, [])
        if not providers_for_model:
            # model может приходить в формате provider/model
            if "/" in model:
                return model
            raise ValueError(f"No providers configured for model: {model}")

        provider_models = [f"{name}/{model}" for name in providers_for_model]
        if self._strategy_type == RoutingStrategy.CHEAPEST_FIRST:
            options = [(name, model) for name in providers_for_model]
            provider_name, model_name = await self._cheapest.select(options)
            return f"{provider_name}/{model_name}"
        if self._strategy_type == RoutingStrategy.FASTEST_FIRST:
            return self._fastest.select(provider_models)
        return provider_models[0]

    def _cache_provider_scope(self, model: str) -> str:
        if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN:
            return f"fallback:{','.join(self._fallback.chain)}"
        if "/" in model:
            provider_name, _ = self._split_provider_model(model)
            return provider_name
        providers_for_model = self._model_to_provider_names.get(model, [])
        if len(providers_for_model) == 1:
            return providers_for_model[0]
        if providers_for_model:
            return f"{self._strategy_type.value}:{','.join(sorted(providers_for_model))}"
        return "unknown"

    def _evaluate_cache(
        self,
        *,
        model: str,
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
        return evaluate_cache_eligibility(
            model=model,
            provider=self._cache_provider_scope(model),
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
            extra_params=extra_params,
        )

    @staticmethod
    def _collect_provider_extra_kwargs(
        *,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
        n: int = 1,
        max_completion_tokens: int | None = None,
        response_format: dict[str, Any] | str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        collected: dict[str, Any] = {}
        optional_fields: dict[str, Any] = {
            "top_p": top_p,
            "stop": stop,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "max_completion_tokens": max_completion_tokens,
            "response_format": response_format,
            "tools": tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel_tool_calls,
        }
        for key, value in optional_fields.items():
            if value is not None:
                collected[key] = value
        if n != 1:
            collected["n"] = n
        if extra_params:
            collected.update(extra_params)
        return collected

    @staticmethod
    def _filter_supported_kwargs(fn: Any, extra_kwargs: dict[str, Any] | None) -> dict[str, Any]:
        if not extra_kwargs:
            return {}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return {}
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(extra_kwargs)
        return {k: v for k, v in extra_kwargs.items() if k in params}

    async def _call_provider(
        self,
        provider_model_key: str,
        model: str,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        provider_name, model_name = self._split_provider_model(
            provider_model_key, fallback_model=model
        )
        provider = self._providers.get(provider_name)
        if provider is None:
            raise ValueError(f"Provider '{provider_name}' is not configured")
        supported = self._filter_supported_kwargs(provider.complete, extra_kwargs)
        response = await provider.complete(
            messages=messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **supported,
        )
        response.provider_used = provider_name
        response.model_used = model_name
        return response

    async def _finalize_stream_response(
        self,
        *,
        provider_name: str,
        model_name: str,
        cache_model: str,
        messages: list[Message],
        content: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cache_fingerprint: str | None = None,
        should_cache: bool = True,
    ) -> LLMResponse:
        full_response = LLMResponse(
            content=content,
            provider_used=provider_name,
            model_used=model_name,
            cache_hit=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )
        usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        full_response.cost_usd = await self._cost_tracker.record(provider_name, model_name, usage)
        await self._record_total_cost(full_response.cost_usd)
        await self._record_usage(provider_name, model_name, full_response)
        if self._strategy_type == RoutingStrategy.FASTEST_FIRST:
            self._fastest.observe(f"{provider_name}/{model_name}", latency_ms)
        if should_cache:
            await self._cache.set(
                messages,
                full_response,
                model=cache_model,
                request_fingerprint=cache_fingerprint,
            )
        return full_response

    async def _stream_from_provider(
        self,
        provider: LLMProvider,
        provider_name: str,
        model_name: str,
        cache_model: str,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
        cache_fingerprint: str | None = None,
        should_cache: bool = True,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        started = time.perf_counter()
        full_content = ""
        last_input_tokens = 0
        last_output_tokens = 0
        final_recorded = False
        supported = self._filter_supported_kwargs(provider.stream, extra_kwargs)
        async for chunk in provider.stream(
            messages=messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **supported,
        ):
            chunk.provider_used = provider_name
            chunk.model_used = model_name
            full_content += chunk.delta
            if chunk.input_tokens is not None:
                last_input_tokens = chunk.input_tokens
            if chunk.output_tokens is not None:
                last_output_tokens = chunk.output_tokens

            if chunk.is_final:
                if not final_recorded:
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    full_response = await self._finalize_stream_response(
                        provider_name=provider_name,
                        model_name=model_name,
                        cache_model=cache_model,
                        messages=messages,
                        content=full_content,
                        input_tokens=last_input_tokens,
                        output_tokens=last_output_tokens,
                        latency_ms=latency_ms,
                        cache_fingerprint=cache_fingerprint,
                        should_cache=should_cache,
                    )
                    chunk.cost_usd = full_response.cost_usd
                    final_recorded = True
                else:
                    # Avoid exposing or triggering duplicate final accounting downstream.
                    chunk.is_final = False

            yield chunk

        if not final_recorded:
            latency_ms = int((time.perf_counter() - started) * 1000)
            full_response = await self._finalize_stream_response(
                provider_name=provider_name,
                model_name=model_name,
                cache_model=cache_model,
                messages=messages,
                content=full_content,
                input_tokens=last_input_tokens,
                output_tokens=last_output_tokens,
                latency_ms=latency_ms,
                cache_fingerprint=cache_fingerprint,
                should_cache=should_cache,
            )
            final_recorded = True
            yield LLMStreamChunk(
                delta="",
                provider_used=provider_name,
                model_used=model_name,
                is_final=True,
                input_tokens=last_input_tokens,
                output_tokens=last_output_tokens,
                cost_usd=full_response.cost_usd,
            )

    async def _record_usage(
        self, provider_name: str, model_name: str, response: LLMResponse
    ) -> None:
        key = f"{provider_name}/{model_name}"
        async with self._usage_lock:
            self._provider_usage[provider_name] = self._provider_usage.get(provider_name, 0) + 1
            stat = self._model_usage.setdefault(key, ModelUsageStat())
            stat.requests += 1
            stat.total_cost_usd += response.cost_usd
            stat.input_tokens += response.input_tokens
            stat.output_tokens += response.output_tokens

    async def _increment_total_requests(self) -> None:
        async with self._usage_lock:
            self._total_requests += 1

    async def _record_cache_hit(self, saved_cost_usd: float) -> None:
        async with self._usage_lock:
            self._cache_hits += 1
            self._saved_cost_usd += saved_cost_usd

    async def _record_cache_miss(self) -> None:
        async with self._usage_lock:
            self._cache_misses += 1

    async def _record_total_cost(self, cost_usd: float) -> None:
        async with self._usage_lock:
            self._total_cost_usd += cost_usd

    @staticmethod
    def _split_provider_model(
        provider_model_key: str, fallback_model: str | None = None
    ) -> tuple[str, str]:
        if "/" in provider_model_key:
            provider_name, model_name = provider_model_key.split("/", 1)
            return provider_name, model_name
        if fallback_model is None:
            raise ValueError("Model name is required")
        return provider_model_key, fallback_model
