"""Replay labeled text requests locally without invoking providers or shared caches."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_cache_router.cache.base import request_context
from llm_cache_router.cache.memory import InMemorySemanticCache
from llm_cache_router.embeddings.encoder import AsyncEncoder, SentenceEncoder
from llm_cache_router.models import CacheConfig, LLMResponse
from llm_cache_router.pricing.manager import PricingManager

DEFAULT_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class TextMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "system", "assistant"]
    content: str


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(min_length=1)
    group: str | None = Field(default=None, min_length=1)
    split: Literal["calibration", "validation"] = "calibration"
    model: str = Field(min_length=1)
    messages: list[TextMessage] = Field(min_length=1)
    tenant_id: str | None = None
    user_id: str | None = None
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


def load_examples(path: Path) -> list[Sample]:
    seen = set()
    rows = []
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = Sample.model_validate_json(line)
            except ValidationError:
                raise ValueError(f"Invalid evaluation example on line {i}") from None
            if row.id in seen:
                raise ValueError(f"Duplicate example ID on line {i}")
            seen.add(row.id)
            rows.append(row)
    if not rows:
        raise ValueError("No evaluation examples")
    return rows


def scope(row: Sample, exact: bool) -> str:
    messages = [m.model_dump() for m in row.messages]
    return json.dumps(
        [
            row.model,
            row.tenant_id,
            row.user_id,
            row.temperature,
            row.max_tokens,
            request_context(messages, exact),
        ],
        sort_keys=True,
    )


async def _replay(
    rows: list[Sample],
    threshold: float | None,
    encoder: AsyncEncoder | None,
    pricing: PricingManager,
) -> dict[str, Any]:
    exact = threshold is None
    cfg = CacheConfig(
        exact_match=exact,
        threshold=threshold if threshold is not None else 1.0,
        max_entries=len(rows),
        ttl=86400,
        embedding_model=encoder.model_name if encoder else "hash",
    )
    cache = InMemorySemanticCache(cfg, encoder=encoder)
    times = []
    errors = []
    correct = missed = hits = 0
    known = True
    saved = 0.0
    available: set[tuple[str, str]] = set()
    for row in rows:
        assert row.group is not None
        messages = [m.model_dump() for m in row.messages]
        key = scope(row, exact)
        opportunity = (scope(row, False), row.group)
        start = time.perf_counter_ns()
        found, _ = await cache.get(messages, model=row.model, scope=key)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if found is None:
            missed += int(opportunity in available)
            await cache.set(
                messages,
                LLMResponse(content=row.group, provider_used="offline", model_used=row.model),
                model=row.model,
                scope=key,
            )
            if len(cache._messages_to_text(messages).strip()) >= cfg.min_query_length:
                available.add(opportunity)
            continue
        hits += 1
        if found.response.content != row.group:
            errors.append(row.id)
            continue
        correct += 1
        rate = pricing.get_or_none(row.model)
        if rate is None or row.input_tokens is None or row.output_tokens is None:
            known = False
        else:
            saved += (
                row.input_tokens * rate["input"] + row.output_tokens * rate["output"]
            ) / 1_000_000
    times.sort()
    return dict(
        mode="exact" if exact else "semantic",
        threshold=threshold,
        samples=len(rows),
        hits=hits,
        correct_hits=correct,
        false_hits=len(errors),
        false_hit_ids=errors,
        precision=correct / hits if hits else None,
        hit_rate=hits / len(rows),
        missed_opportunities=missed,
        provider_calls=len(rows) - hits,
        estimated_correct_savings_usd=round(saved, 10) if known and correct else None,
        lookup_p50_ms=round(times[math.ceil(0.5 * len(times)) - 1], 4),
        lookup_p95_ms=round(times[math.ceil(0.95 * len(times)) - 1], 4),
    )


async def evaluate_file(
    path: Path, thresholds: list[float], encoder_name: str = DEFAULT_ENCODER
) -> dict[str, Any]:
    if len(set(thresholds)) != len(thresholds) or any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("Thresholds must be distinct and between zero and one")
    samples = load_examples(path)
    labeled = [row for row in samples if row.group is not None]
    if not labeled:
        raise ValueError("Provide at least one labeled example")
    encoder = None
    engine = None
    if thresholds:
        if encoder_name == "hash":
            engine = "hash (mechanics only)"
            encoder = AsyncEncoder("hash")
        else:
            try:
                model = SentenceEncoder(encoder_name, local_only=True)
            except Exception:
                raise RuntimeError(
                    "Cannot load local encoder. Install the semantic extra and prefetch the weights, or use --exact-only."
                ) from None
            engine = f"sentence-transformers {version('sentence-transformers')}"
            encoder = AsyncEncoder(encoder_name, model=model)

    pricing = PricingManager()
    runs: dict[str, list[dict[str, Any]]] = {}
    for split in ("calibration", "validation"):
        rows = [row for row in labeled if row.split == split]
        if rows:
            runs[split] = [await _replay(rows, None, None, pricing)]
            for threshold in sorted(thresholds):
                runs[split].append(await _replay(rows, threshold, encoder, pricing))
    # Pick a threshold solely on calibration, then evaluate it on a fresh holdout.
    recommendation = None
    candidates = [
        r
        for r in runs.get("calibration", [])
        if r["mode"] == "semantic" and r["false_hits"] == 0 and r["correct_hits"]
    ]
    if candidates and "validation" in runs and encoder_name != "hash":
        selected = max(candidates, key=lambda r: (r["correct_hits"], r["threshold"]))
        check = next(r for r in runs["validation"] if r["threshold"] == selected["threshold"])
        baseline = runs["validation"][0]
        if (
            not check["false_hits"]
            and check["correct_hits"] > baseline["correct_hits"]
            and selected["correct_hits"] > runs["calibration"][0]["correct_hits"]
        ):
            recommendation = selected["threshold"]
    return dict(
        schema_version=1,
        encoder=encoder_name if thresholds else None,
        engine=engine,
        samples=len(samples),
        unlabeled=len(samples) - len(labeled),
        singleton_groups=sum(n == 1 for n in Counter((r.split, r.group) for r in labeled).values()),
        runs=runs,
        recommended_threshold=recommendation,
    )
