from __future__ import annotations

from collections.abc import Iterable


class FastestFirstStrategy:
    def __init__(self) -> None:
        self._selections: dict[tuple[str, ...], int] = {}
        self._p50_by_provider_model: dict[str, float] = {}

    def load(self, observations: dict[str, float]) -> None:
        self._p50_by_provider_model.update(observations)

    def observe(self, provider_model: str, latency_ms: int) -> None:
        prev = self._p50_by_provider_model.get(provider_model)
        if prev is None:
            self._p50_by_provider_model[provider_model] = float(latency_ms)
            return
        # Упрощённое экспоненциальное сглаживание вместо хранения полной истории.
        self._p50_by_provider_model[provider_model] = (0.8 * prev) + (0.2 * latency_ms)

    def select(self, available_provider_models: Iterable[str]) -> str:
        options = list(available_provider_models)
        if not options:
            raise ValueError("No providers available")
        # Sample an unmeasured alternative on every tenth selection, without
        # duplicating a user request. Rotate even if a probe fails.
        unknown = [item for item in options if item not in self._p50_by_provider_model]
        key = tuple(options)
        if unknown:
            n = self._selections.get(key, 0) + 1
            self._selections[key] = n
            if n % 10 == 0:
                return unknown[(n // 10 - 1) % len(unknown)]
        else:
            self._selections.pop(key, None)
        return min(options, key=lambda item: self._p50_by_provider_model.get(item, 10_000.0))
