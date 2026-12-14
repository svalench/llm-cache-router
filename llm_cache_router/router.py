from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing, contextmanager, nullcontext
from typing import Any

import httpx

import llm_cache_router.providers  # noqa: F401
from llm_cache_router.cache.base import CacheBackend, request_context
from llm_cache_router.cache.memory import InMemorySemanticCache
from llm_cache_router.cache.policy import transient
from llm_cache_router.cache.qdrant import QdrantSemanticCache
from llm_cache_router.cache.redis import RedisSemanticCache
from llm_cache_router.cost.state import SQLiteState
from llm_cache_router.cost.tracker import BudgetExceededError, CostTracker
from llm_cache_router.models import (
    CacheConfig,
    CacheSource,
    LLMResponse,
    LLMStreamChunk,
    Message,
    ModelUsageStat,
    RouterStats,
    RoutingStrategy,
    TokenUsage,
    WarmupEntry,
)
from llm_cache_router.observability.outcomes import Outcomes
from llm_cache_router.pricing.manager import get_pricing_manager
from llm_cache_router.providers.base import (
    IncompleteStreamError,
    LLMProvider,
    ProviderConfig,
    ProviderError,
)
from llm_cache_router.providers.registry import get_provider_class
from llm_cache_router.retry import RETRYABLE_STATUS_CODES, RetryConfig
from llm_cache_router.strategies.cheapest import CheapestFirstStrategy
from llm_cache_router.strategies.fallback import FallbackChainStrategy
from llm_cache_router.strategies.fastest import FastestFirstStrategy
from llm_cache_router.strategies.smart import Optimization, RouteDecision, SmartStrategy

ProviderSettings = dict[str, dict[str, Any]]
logger = logging.getLogger(__name__)


class LLMRouter:
    def __init__(
        self,
        providers: ProviderSettings,
        cache: CacheConfig | None = None,
        strategy: RoutingStrategy | str = RoutingStrategy.CHEAPEST_FIRST,
        budget: dict | None = None,
        fallback_chain: list[str] | None = None,
        *,
        state_path: str | None = None,
        tracer: Any = None,
        smart_models: list[str] | None = None,
        optimization: Optimization | str = Optimization.BALANCED,
    ) -> None:
        self._strategy_type = RoutingStrategy(strategy)
        self._optimization = Optimization(optimization)
        self._smart = None
        if self._strategy_type == RoutingStrategy.SMART:
            self._smart = SmartStrategy(providers, smart_models, self._optimization)
        elif smart_models is not None or self._optimization != Optimization.BALANCED:
            raise ValueError("Set strategy='smart' to select model tiers or optimization")
        if self._optimization == Optimization.PRIVACY:
            if cache is None:
                cache = CacheConfig(exact_match=True)
            if cache.backend != "memory" or not cache.exact_match:
                raise ValueError("Privacy requires exact in-memory caching")
        self._outcomes = Outcomes()
        self._provider_settings = providers
        self._providers = self._build_providers(providers)
        self._model_to_provider_names = self._build_model_index(providers)
        self._config = cache or CacheConfig()
        self._cache: CacheBackend = self._build_cache(self._config)
        self._state = SQLiteState(state_path) if state_path else None
        self._tracer = tracer
        self._cost_tracker = CostTracker(budget=budget, state=self._state)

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
        self._flights: dict[str, asyncio.Future[LLMResponse]] = {}

    def _span(self, method: str, model: str) -> Any:
        if self._tracer is None:
            return nullcontext()
        return self._tracer.start_as_current_span(
            f"llm_router.{method}",
            attributes={"gen_ai.request.model": model},
            record_exception=False,
            set_status_on_exception=False,
        )

    def _observe(self, provider: str, model: str, latency: int) -> None:
        if self._strategy_type == RoutingStrategy.FASTEST_FIRST:
            key = f"{provider}/{model}"
            if self._state:
                self._state.observe(key, latency)
            self._fastest.observe(key, latency)

    def route(self, messages: list[Message], model: str = "auto") -> RouteDecision:
        """Explain a smart decision without performing inference."""
        if self._smart is None:
            raise ValueError("route() requires strategy='smart'")
        return self._smart.decide(messages, model)

    def _resolve(self, messages: list[Message], model: str) -> str:
        return self.route(messages, model).provider_model if self._smart else model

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

    def _scope(
        self,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
        tenant_id: str | None,
        user_id: str | None,
    ) -> str:
        context = request_context(messages, self._config.exact_match)
        material = [
            "completion-v2",
            tenant_id,
            user_id,
            context,
            float(temperature),
            max_tokens,
            self._config.embedding_model,
            self._config.exact_match,
            self._strategy_type,
            self._fallback.chain,
            {k: v.get("base_url") for k, v in self._provider_settings.items()},
        ]
        return hashlib.sha256(
            json.dumps(material, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()

    def _limit(self, max_tokens: int | None) -> int | None:
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self._cost_tracker.budget and max_tokens is None:
            return 1024
        return max_tokens

    @contextmanager
    def _flight(
        self, messages: list[Message], model: str, scope: str, enabled: bool
    ) -> Iterator[tuple[asyncio.Future[LLMResponse], bool]]:
        # Compare full inputs, never approximate vectors, for in-flight work.
        key = hashlib.sha256(
            json.dumps([model, scope, self._config.key_version, messages], sort_keys=True).encode()
        ).hexdigest()
        if enabled and key in self._flights:
            yield self._flights[key], False
            return
        future: asyncio.Future[LLMResponse] = asyncio.get_running_loop().create_future()
        if enabled:
            self._flights[key] = future
        try:
            yield future, True
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
                future.exception()  # consume if there are no followers
            raise
        finally:
            if not future.done():
                future.set_exception(IncompleteStreamError("Leader cancelled"))
                future.exception()
            if enabled:
                self._flights.pop(key, None)

    @staticmethod
    def _cached_chunk(result: LLMResponse) -> LLMStreamChunk:
        return LLMStreamChunk(
            delta=result.content,
            finish_reason=result.finish_reason,
            provider_finish_reason=result.provider_finish_reason,
            cost_known=result.cost_known,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            provider_used=result.provider_used,
            model_used=result.model_used,
            is_final=True,
            cache_hit=True,
            cache_source=result.cache_source,
            cache_similarity=result.cache_similarity,
            cost_usd=0.0,
        )

    async def _lookup(
        self, messages: list[Message], model: str, scope: str, enabled: bool
    ) -> tuple[LLMResponse | None, CacheSource]:
        outcome = self._outcomes
        source: CacheSource = "provider"
        if not enabled:
            outcome.cache_bypasses += 1
            source = "bypass"
        else:
            try:
                async with asyncio.timeout(self._config.operation_timeout):
                    entry, similarity = await self._cache.get(messages, model=model, scope=scope)
            except Exception as exc:
                outcome.cache_read_errors += 1
                if self._config.on_error != "bypass" or not transient(exc):
                    raise
                source = "cache_error"
            else:
                if entry is not None:
                    if self._config.exact_match or entry.query == self._cache._messages_to_text(
                        messages
                    ):
                        outcome.exact_hits += 1
                        source = "exact"
                    else:
                        outcome.semantic_hits += 1
                        source = "semantic"
                    response = entry.response.model_copy(deep=True)
                    await self._record_cache_hit(response.cost_usd)
                    outcome.cache_saved_usd += response.cost_usd
                    response.cache_hit = True
                    response.cache_source = source
                    response.cache_similarity = similarity
                    response.cost_usd = 0
                    return response, source
                outcome.lookup_misses += 1
        # Preserve the legacy counter, including explicit bypasses.
        await self._record_cache_miss()
        return None, source

    async def _store(
        self, messages: list[Message], response: LLMResponse, model: str, scope: str
    ) -> None:
        if (
            response.finish_reason != "stop"
            or not response.content
            or response.cache_source == "cache_error"
        ):
            return
        try:
            async with asyncio.timeout(self._config.operation_timeout):
                await self._cache.set(messages, response, model=model, scope=scope)
        except Exception as exc:
            self._outcomes.cache_write_errors += 1
            if self._config.on_error != "bypass" or not transient(exc):
                raise
            response.cache_source = "cache_error"

    async def _shared(self, future: asyncio.Future[LLMResponse]) -> LLMResponse:
        response = (await asyncio.shield(future)).model_copy(deep=True)
        await self._record_cache_hit(response.cost_usd)
        self._outcomes.coalesced_requests += 1
        self._outcomes.coalesced_saved_usd += response.cost_usd
        response.cache_source = "coalesced"
        response.cache_hit = True
        response.cost_usd = 0
        return response

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        cache: bool = True,
    ) -> LLMResponse:
        requested_at = time.perf_counter()
        model = self._resolve(messages, model)
        max_tokens = self._limit(max_tokens)
        scope = self._scope(messages, temperature, max_tokens, tenant_id, user_id)
        await self._increment_total_requests()
        with self._flight(messages, model, scope, cache) as (flight, leader):
            if not leader:
                response = await self._shared(flight)
                self._outcomes.latencies.append((time.perf_counter() - requested_at) * 1000)
                return response
            with self._span("complete", model):
                response = await self._complete(
                    messages, model, temperature, max_tokens, scope, cache
                )
            self._outcomes.latencies.append((time.perf_counter() - requested_at) * 1000)
            flight.set_result(response.model_copy(deep=True))
            return response

    async def _complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float,
        max_tokens: int | None,
        scope: str,
        cache: bool,
        refresh: bool = False,
    ) -> LLMResponse:
        cached, source = await self._lookup(messages, model, scope, cache and not refresh)
        if cached is not None:
            return cached
        selected = await self._select_provider_model(model)

        async def call(key: str) -> LLMResponse:
            provider, actual = self._split_provider_model(key, model)
            with self._cost_tracker.reserve(provider, actual, messages, max_tokens) as estimate:
                response = await self._call_provider(key, model, messages, temperature, max_tokens)
                await self._account(response, estimate)
            return response

        if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN:
            response = await self._fallback.execute(call)
        else:
            response = await call(selected)
        response.cache_hit = False
        self._observe(response.provider_used, response.model_used, response.latency_ms)
        response.cache_source = source
        if cache:
            await self._store(messages, response, model, scope)
        return response

    async def _account(self, response: LLMResponse, estimate: TokenUsage | None) -> None:
        provider, model = response.provider_used, response.model_used
        usage = TokenUsage(input_tokens=response.input_tokens, output_tokens=response.output_tokens)
        price = get_pricing_manager().get_or_none(f"{provider}/{model}")
        missing = not (usage.input_tokens or usage.output_tokens)
        response.cost_known = price is not None and (not missing or not any(price.values()))
        if not response.cost_known:
            self._outcomes.unknown_cost_requests += 1
        if missing and estimate is not None:
            usage = estimate
        try:
            response.cost_usd = await self._cost_tracker.record(provider, model, usage)
        except BudgetExceededError:
            response.cost_usd = self._cost_tracker._calculate(provider, model, usage)
            raise
        finally:
            await self._record_total_cost(response.cost_usd)
            await self._record_usage(provider, model, response)

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        cache: bool = True,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        requested_at = time.perf_counter()
        model = self._resolve(messages, model)
        max_tokens = self._limit(max_tokens)
        scope = self._scope(messages, temperature, max_tokens, tenant_id, user_id)
        await self._increment_total_requests()
        with self._flight(messages, model, scope, cache) as (flight, leader):
            if not leader:
                result = await self._shared(flight)
                final = self._cached_chunk(result)
            else:
                async with aclosing(
                    self._stream(messages, model, temperature, max_tokens, scope, cache, flight)
                ) as source:
                    async for chunk in source:
                        if chunk.is_final:
                            final = chunk
                            break
                        yield chunk
                    else:
                        raise IncompleteStreamError("Missing completion signal")
        # A caller may stop reading immediately after the final event. Settle the
        # reservation, close the upstream generator and release followers first.
        self._outcomes.latencies.append((time.perf_counter() - requested_at) * 1000)
        yield final

    async def _retry_stream(
        self,
        provider: LLMProvider,
        model: str,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        # A retry is safe for the downstream text only before the first chunk.
        retry = getattr(getattr(provider, "config", None), "retry", RetryConfig(attempts=1))
        attempts = max(1, retry.attempts)
        for attempt in range(attempts):
            emitted = False
            try:
                self._outcomes.attempt()
                async with aclosing(
                    provider.stream(
                        messages=messages,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                ) as source:
                    while True:
                        try:
                            with self._span("stream_next", model):
                                chunk = await anext(source)
                        except StopAsyncIteration:
                            if not emitted:
                                raise IncompleteStreamError("Empty provider stream") from None
                            return
                        emitted = True
                        yield chunk
                return
            except (httpx.TransportError, ProviderError) as exc:
                transient = (
                    isinstance(exc, (httpx.TransportError, IncompleteStreamError))
                    or getattr(exc, "status_code", None) in RETRYABLE_STATUS_CODES
                )
                if emitted or not transient or attempt + 1 == attempts:
                    raise
                await asyncio.sleep(min(retry.max_delay_sec, retry.base_delay_sec * 2**attempt))

    async def _stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float,
        max_tokens: int | None,
        scope: str,
        cache: bool,
        flight: asyncio.Future[LLMResponse],
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        cached, source = await self._lookup(messages, model, scope, cache)
        if cached is not None:
            flight.set_result(cached)
            yield self._cached_chunk(cached)
            return
        chain = (
            self._fallback.chain
            if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN
            else [await self._select_provider_model(model)]
        )
        for index, key in enumerate(chain):
            name, actual = self._split_provider_model(key, model)
            emitted = False
            try:
                with self._cost_tracker.reserve(name, actual, messages, max_tokens) as estimate:
                    parts: list[str] = []
                    started = time.perf_counter()
                    stream = self._retry_stream(
                        self._providers[name],
                        messages=messages,
                        model=actual,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    async with aclosing(stream):
                        async for chunk in stream:
                            chunk.cache_source = source
                            chunk.provider_used = name
                            chunk.model_used = actual
                            parts.append(chunk.delta)
                            emitted = True
                            if chunk.is_final:
                                result = LLMResponse(
                                    content="".join(parts),
                                    finish_reason=chunk.finish_reason,
                                    provider_finish_reason=chunk.provider_finish_reason,
                                    provider_used=name,
                                    model_used=actual,
                                    input_tokens=chunk.input_tokens or 0,
                                    output_tokens=chunk.output_tokens or 0,
                                )
                                await self._account(result, estimate)
                                self._observe(
                                    name, actual, int((time.perf_counter() - started) * 1000)
                                )
                                chunk.cost_usd = result.cost_usd
                                chunk.cost_known = result.cost_known
                                result.cache_source = source
                                if cache:
                                    await self._store(messages, result, model, scope)
                                    chunk.cache_source = result.cache_source
                                flight.set_result(result)
                                yield chunk
                                return
                            yield chunk
                    raise IncompleteStreamError("Provider stream ended without a final chunk")
            except BudgetExceededError:
                raise
            except Exception:
                if emitted or index == len(chain) - 1:
                    raise
        raise RuntimeError("No available providers in fallback chain")

    def stats(self) -> RouterStats:
        total = self._total_requests or 1
        cost_stats = self._cost_tracker.stats()
        cache_stats = self._cache.stats()
        return RouterStats(
            **self._outcomes.snapshot(),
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
            **self._outcomes.snapshot(),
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
        if model and self._smart:
            if model == "auto":
                return sum([await self._cache.invalidate(model=k) for k in self._smart.tiers])
            model = self._resolve([], model)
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
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        semaphore = asyncio.Semaphore(concurrency)
        results = {"warmed": 0, "skipped": 0, "failed": 0}

        async def _warm_one(entry: WarmupEntry) -> None:
            async with semaphore:
                try:
                    if (
                        len(self._cache._messages_to_text(entry.messages).strip())
                        < self._config.min_query_length
                    ):
                        results["skipped"] += 1
                        return
                    if skip_cached:
                        response = await self.complete(**entry.model_dump())
                        if response.cache_hit:
                            results["skipped"] += 1
                            return
                    else:
                        model = self._resolve(entry.messages, entry.model)
                        limit = self._limit(entry.max_tokens)
                        scope = self._scope(
                            entry.messages, entry.temperature, limit, entry.tenant_id, entry.user_id
                        )
                        await self._increment_total_requests()
                        response = await self._complete(
                            entry.messages,
                            model,
                            entry.temperature,
                            limit,
                            scope,
                            cache=True,
                            refresh=True,
                        )
                    if (
                        not response.content
                        or response.finish_reason != "stop"
                        or response.cache_source == "cache_error"
                    ):
                        results["failed"] += 1
                        return
                    results["warmed"] += 1
                except Exception as exc:
                    results["failed"] += 1
                    logger.warning("Warmup failed: %s", type(exc).__name__)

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

    def _build_providers(self, providers: ProviderSettings) -> dict[str, LLMProvider]:
        instances: dict[str, LLMProvider] = {}
        for provider_name, raw_cfg in providers.items():
            cfg = ProviderConfig(
                name=provider_name,
                trust_env=self._optimization != Optimization.PRIVACY,
                api_key=raw_cfg.get("api_key"),
                base_url=raw_cfg.get("base_url"),
                timeout=float(raw_cfg.get("timeout", 30.0)),
                retry=RetryConfig(
                    on_retry=self._outcomes.attempt,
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
        if self._smart:
            return model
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
            if self._state:
                self._fastest.load(self._state.latencies())
            return self._fastest.select(provider_models)
        return provider_models[0]

    async def _call_provider(
        self,
        provider_model_key: str,
        model: str,
        messages: list[Message],
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        provider_name, model_name = self._split_provider_model(
            provider_model_key, fallback_model=model
        )
        provider = self._providers[provider_name]
        self._outcomes.attempt()
        response = await provider.complete(
            messages=messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        response.provider_used = provider_name
        response.model_used = model_name
        return response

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
