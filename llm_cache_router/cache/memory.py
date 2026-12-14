from __future__ import annotations

import asyncio
import heapq
import importlib
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from llm_cache_router.cache.base import CacheBackend
from llm_cache_router.embeddings.encoder import AsyncEncoder
from llm_cache_router.models import CacheConfig, CacheEntry, LLMResponse, Message

faiss: Any
try:
    faiss = importlib.import_module("faiss")
except ImportError:  # pragma: no cover
    faiss = None


class InMemorySemanticCache(CacheBackend):
    def __init__(self, config: CacheConfig, *, encoder: AsyncEncoder | None = None) -> None:
        self._config = config
        self._lock = asyncio.Lock()
        self._entries: list[CacheEntry] = []
        self._positions: dict[tuple[str, str | None, str, str], int] = {}
        self._faiss_index: Any = None
        self._vectors: list[np.ndarray] = []
        self._dimension = 0
        self._exact: OrderedDict[tuple[str, str | None, str, str], CacheEntry] = OrderedDict()
        self._use_faiss = faiss is not None

        self._encoder = encoder or AsyncEncoder(config.embedding_model)

        self._evictions = 0
        self._expired_removed = 0

    async def get(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        scope: str = "",
    ) -> tuple[CacheEntry | None, float | None]:
        query_text = self._messages_to_text(messages)
        if len(query_text.strip()) < self._config.min_query_length:
            return None, None
        if self._config.exact_match:
            key = (self._config.key_version, model, scope, query_text)
            found = self._exact.get(key)
            if found is None:
                return None, None
            if found.is_expired(time.time()):
                del self._exact[key]
                self._expired_removed += 1
                return None, None
            found.hit_count += 1
            self._exact.move_to_end(key)
            return found, 1.0
        if not self._entries:
            return None, None

        embedding = await self._encoder.encode(self._embedding_text(messages))
        async with self._lock:
            now_ts = time.time()
            self._purge_expired(now_ts)
            if not self._entries:
                return None, None

            score, idx = self._search_top1(
                embedding,
                model=model,
                scope=scope,
                query_text=query_text,
            )
            if idx < 0:
                return None, None
            if score < self._config.threshold:
                return None, score

            entry = self._entries[idx]
            entry.hit_count += 1
            return entry, score

    async def set(
        self,
        messages: list[Message],
        response: LLMResponse,
        *,
        model: str | None = None,
        scope: str = "",
    ) -> None:
        query_text = self._messages_to_text(messages)
        if len(query_text.strip()) < self._config.min_query_length:
            return
        if self._config.exact_match:
            key = (self._config.key_version, model, scope, query_text)
            self._exact[key] = CacheEntry(
                query=query_text,
                model=model,
                scope=scope,
                key_version=self._config.key_version,
                response=response.model_copy(deep=True),
                embedding=[],
                created_at_ts=time.time(),
                ttl=self._config.ttl,
            )
            self._exact.move_to_end(key)
            if len(self._exact) > self._config.max_entries:
                self._exact.popitem(last=False)
                self._evictions += 1
            return
        embedding = await self._encoder.encode(self._embedding_text(messages))
        entry = CacheEntry(
            query=query_text,
            response=response.model_copy(deep=True),
            embedding=embedding.tolist(),
            created_at_ts=time.time(),
            ttl=self._config.ttl,
            hit_count=0,
            model=model,
            key_version=self._config.key_version,
            scope=scope,
        )

        async with self._lock:
            if not self._dimension:
                self._dimension = int(embedding.size)
                self._rebuild_index()
            if self._dimension != embedding.size:
                raise ValueError("Embedding dimension changed")
            identity = (entry.key_version, model, scope, query_text)
            pos = self._positions.get(identity)
            if pos is not None:
                # A forced warmup replaces the old value even if both scores tie.
                self._entries[pos] = entry
                self._vectors[pos] = embedding.astype(np.float32)
                self._rebuild_index()
                return
            self._positions[identity] = len(self._entries)
            self._entries.append(entry)
            self._vectors.append(embedding.astype(np.float32))
            if self._use_faiss and self._faiss_index is not None:
                self._faiss_index.add(np.array([embedding], dtype=np.float32))

            if len(self._entries) > self._config.max_entries:
                self._evict_lfu()

    async def clear(self) -> None:
        async with self._lock:
            self._exact.clear()
            self._entries.clear()
            self._vectors.clear()
            self._rebuild_index()

    async def invalidate(self, *, model: str | None = None) -> int:
        async with self._lock:
            kept: list[tuple[CacheEntry, np.ndarray]] = []
            removed = 0
            for key in list(self._exact):
                if model is None or key[1] == model:
                    del self._exact[key]
                    removed += 1
            for entry, vec in zip(self._entries, self._vectors, strict=False):
                if model is None or entry.model == model:
                    removed += 1
                else:
                    kept.append((entry, vec))
            if removed:
                self._entries = [pair[0] for pair in kept]
                self._vectors = [pair[1] for pair in kept]
                self._rebuild_index()
            return removed

    def _entry_visible(
        self,
        entry: CacheEntry,
        *,
        model: str | None,
        scope: str,
        query_text: str | None = None,
    ) -> bool:
        if entry.scope != scope or entry.key_version != self._config.key_version:
            return False
        if not self._model_matches(entry.model, model):
            return False
        if self._config.exact_match and query_text is not None and entry.query != query_text:
            return False
        return True

    def _search_top1(
        self,
        embedding: np.ndarray,
        *,
        model: str | None,
        scope: str,
        query_text: str | None = None,
    ) -> tuple[float, int]:
        best_score = -1.0
        best_idx = -1

        if self._use_faiss and self._faiss_index is not None and self._faiss_index.ntotal > 0:
            k = min(self._faiss_index.ntotal, len(self._entries))
            scores, indices = self._faiss_index.search(
                np.array([embedding], dtype=np.float32),
                k=k,
            )
            for raw_score, raw_idx in zip(scores[0], indices[0], strict=False):
                idx = int(raw_idx)
                if idx < 0 or idx >= len(self._entries):
                    continue
                entry = self._entries[idx]
                if not self._entry_visible(entry, model=model, scope=scope, query_text=query_text):
                    continue
                score = float(raw_score)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            return best_score, best_idx

        matrix = np.vstack(self._vectors).astype(np.float32)
        scores = matrix @ embedding
        for idx, score in enumerate(scores):
            entry = self._entries[idx]
            if not self._entry_visible(entry, model=model, scope=scope, query_text=query_text):
                continue
            value = float(score)
            if value > best_score:
                best_score = value
                best_idx = idx
        return best_score, best_idx

    def _purge_expired(self, now_ts: float) -> None:
        old_size = len(self._entries)
        alive_pairs = [
            (entry, vec)
            for entry, vec in zip(self._entries, self._vectors, strict=False)
            if not entry.is_expired(now_ts)
        ]
        if len(alive_pairs) == len(self._entries):
            return
        self._expired_removed += old_size - len(alive_pairs)
        self._entries = [item[0] for item in alive_pairs]
        self._vectors = [item[1] for item in alive_pairs]
        self._rebuild_index()

    def stats(self) -> dict[str, int]:
        return {
            "evictions": self._evictions,
            "expired_removed": self._expired_removed,
        }

    def _rebuild_index(self) -> None:
        self._positions = {
            (entry.key_version, entry.model, entry.scope, entry.query): i
            for i, entry in enumerate(self._entries)
        }
        if not self._use_faiss or not self._dimension:
            return
        self._faiss_index = faiss.IndexFlatIP(self._dimension)
        if self._vectors:
            self._faiss_index.add(np.array(self._vectors, dtype=np.float32))

    def _evict_lfu(self) -> None:
        overflow = len(self._entries) - self._config.max_entries
        if overflow <= 0:
            return
        heap = [
            (entry.hit_count, entry.created_at_ts, idx) for idx, entry in enumerate(self._entries)
        ]
        heapq.heapify(heap)
        to_remove: set[int] = set()
        for _ in range(overflow):
            _, _, idx = heapq.heappop(heap)
            to_remove.add(idx)
        self._evictions += len(to_remove)
        survived = [
            (entry, vec)
            for i, (entry, vec) in enumerate(zip(self._entries, self._vectors, strict=False))
            if i not in to_remove
        ]
        self._entries = [pair[0] for pair in survived]
        self._vectors = [pair[1] for pair in survived]
        self._rebuild_index()
