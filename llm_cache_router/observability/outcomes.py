"""Event-loop-local counters. Keep timings bounded independently of request volume."""

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Outcomes:
    exact_hits: int = 0
    semantic_hits: int = 0
    coalesced_requests: int = 0
    lookup_misses: int = 0
    cache_bypasses: int = 0
    cache_read_errors: int = 0
    cache_write_errors: int = 0
    provider_calls: int = 0
    unknown_cost_requests: int = 0
    cache_saved_usd: float = 0
    coalesced_saved_usd: float = 0
    latencies: deque[float] = field(default_factory=lambda: deque(maxlen=2048))

    def attempt(self) -> None:
        self.provider_calls += 1

    def snapshot(self) -> dict[str, Any]:
        hits = self.exact_hits + self.semantic_hits
        values = sorted(self.latencies)

        def percentile(p: float) -> float | None:
            return round(values[math.ceil(p * len(values)) - 1], 4) if values else None

        return dict(
            exact_hits=self.exact_hits,
            semantic_hits=self.semantic_hits,
            coalesced_requests=self.coalesced_requests,
            lookup_misses=self.lookup_misses,
            lookup_hit_rate=round(hits / (hits + self.lookup_misses or 1), 6),
            cache_bypasses=self.cache_bypasses,
            cache_errors=self.cache_read_errors + self.cache_write_errors,
            cache_read_errors=self.cache_read_errors,
            cache_write_errors=self.cache_write_errors,
            provider_calls=self.provider_calls,
            unknown_cost_requests=self.unknown_cost_requests,
            cache_saved_usd=round(self.cache_saved_usd, 10),
            coalesced_saved_usd=round(self.coalesced_saved_usd, 10),
            latency_p50_ms=percentile(0.5),
            latency_p95_ms=percentile(0.95),
        )
