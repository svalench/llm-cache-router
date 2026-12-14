# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] - 2026-12-14

### Added
- Replay labeled JSONL with the offline evaluate command. Compare exact matching with semantic thresholds, inspect false hits by ID and validate a candidate on a separate holdout.
- Report cache source in the SDK and X-Cache-Source header. Track lookup hit rate separately from request coalescing, bypasses, cache failures, provider attempts, savings and latency in SDK statistics and Prometheus.
- Choose strict cache handling (the default) or opt in to bypass for transient storage outages. Set a per-operation timeout for cache reads and writes.
- Include a bilingual FAQ example, sample report, and automated evaluation with a pinned multilingual encoder.

### Compatibility
- Existing cache_hit, X-Cache and legacy counters retain their previous semantics. Use lookup_hit_rate for the fraction of completed cache lookups that hit.
- No automatic encoder download in evaluate. Prefetch local weights for semantic runs or use --exact-only.
- Verify PyPI availability with pip before installing all runtime extras.

## [0.6.2] - 2026-12-14

### Fixed
- Preserve Gemini and Anthropic finish reasons and exclude filtered, incomplete and unknown outcomes from cache writes. The updated cache scope ignores previous entries, so expect a cold cache on upgrade.
- Preserve token counts and cost status on cached and coalesced streams. Reuse costs zero for the current call.
- Fail pricing-sync on unsuccessful or invalid updates, replace files atomically and back off automatic refresh for 30 seconds after failure.
- Give unmeasured FASTEST_FIRST providers a sampling opportunity every tenth selection without generating additional calls.

### Tests
- Exercise Django, OpenTelemetry, local Redis, Qdrant, the installed gateway and load in CI. Wait for the release wheel to appear on the PyPI index before verifying the installation.

## [0.6.1] - 2026-12-14

### Fixed
- Create the Qdrant timestamp index before evicting old entries, handle concurrent collection initialization and preserve indexes when clearing the cache.
- Replace existing in-memory semantic cache entries on refresh and honor `skip_cached=False` during warmup. Reject invalid warmup inputs and concurrency settings.
- Settle the budget reservation and remove the in-flight request before yielding the final stream event, even when the caller stops reading there.
- Handle multipart Gemini responses and accept server-sent events without a space after the data field delimiter.

### Added
- Add 62 regression tests and standalone checks for Redis, Qdrant and concurrent gateway traffic.

## [0.6.0] - 2026-12-13

### Added
- Local smart routing and inspectable complexity decisions with balanced, economy, quality and loopback privacy modes.
- A bearer-authenticated OpenAI-compatible text chat gateway with SSE, YAML, CLI and Docker Compose.
- Tenant and user cache partitions, per-call bypass and in-flight request coalescing for completions and streams.
- Optional SQLite budget and latency state, OpenTelemetry hooks and async Django middleware.

### Fixed
- Refresh locked certifi, filelock, opentelemetry-api and setuptools versions and update the setuptools build requirement.
- Cache keys bind generation parameters and conversation history. Incomplete streams no longer create cache hits. Stream retry and fallback stop after the first output.
- Budget admission accounts for concurrent requests, missing prices and MiniMax-M2.5. HTTP errors preserve status for retry decisions.
- Exact memory and Redis lookups bypass embedding and candidate scans. Semantic encoders load lazily off the event loop and use the actual vector size.

### Migration
- This release includes the 0.3.3, 0.4 and 0.5 development milestones. Install the semantic extra for sentence embeddings. Set exact_match explicitly. A missing semantic model raises an error when requested.
- Rotate Redis namespaces and choose a fresh Qdrant collection before deploying. Cache identities changed. Exact Qdrant collections use a single constant vector dimension. Keep embedding models in separate collections.
- Budgeted calls without a token limit now send 1,024 as the limit and reject unpriced models. Set tenant_id and user_id from trusted application identities. Disable caching for personalized requests without reliable identifiers.

## [0.3.2] - 2026-10-18

### Fixed
- Raise vulnerable direct dependency/build-tool minimums and refresh the development lockfile after dependency advisory checks.
- Hash embeddings are stable across Python workers and restarts, allowing persistent caches to reuse vectors reliably.
- Redis entries for the same prompt no longer overwrite other models or key versions.
- Qdrant supports current clients using `query_points`, stores the configured key version, and allows invalidation before the first request.
- Escape message boundaries in cache keys so multiline user content cannot impersonate separate conversation messages, including in exact-match mode.
- Publish only on GitHub release publication, validate the tag against package metadata, and run tests before building release distributions.

Cache keys now escape message text, and hash embeddings use a stable digest. Rotate `key_version` (or use a fresh Qdrant collection) when upgrading persistent hash caches to avoid mixing old and new vectors. Existing Redis/Qdrant cache entries may miss after upgrade and expire normally; no stored data is deleted by the upgrade.

## [0.3.1] - 2026-09-11

Maintenance release adding an offline onboarding path and stronger distribution validation.

- Add a packaged offline demo using a stub provider and the real in-memory cache, without API keys or paid model calls.
- Restore the missing environment-variable template and improve CLI help.
- Correct documentation about dependencies, provider registration, budgets, and demo limitations.
- Add network-isolated regression tests and an installed-wheel smoke check.

Details: [v0.3.1 release notes](docs/releases/v0.3.1.md).

## [0.3.0] - 2026-09-04

### Added
- `openai_compatible` provider: any OpenAI Chat Completions endpoint via `base_url` (OpenRouter, vLLM, llama.cpp server, LiteLLM proxy, self-hosted inference). `api_key` optional for keyless local servers.
- Cache invalidation API: `LLMRouter.invalidate_cache(model=...)` and `invalidate(model=...)` on all backends (memory / Redis / Qdrant).
- `CacheConfig.key_version` — cache key versioning: bump the version to make old entries invisible after a prompt deploy, without flushing.
- `CacheConfig.exact_match` — exact-match-only cache mode (semantic search disabled) for correctness-sensitive workloads.
- CONTRIBUTING.md, issue templates (bug report / feature request) and a PR template.

### Changed
- `CHEAPEST_FIRST` now treats models with unknown pricing as infinitely expensive instead of free, so self-hosted models no longer win routing by default.
- README: new «Cache Invalidation, Versioning & Exact Match» section (incl. threshold false-positive guidance), OpenAI-compatible provider docs, roadmap reordered (OpenTelemetry before Django helpers).
- Removed committed `llm_cache_router.egg-info/` build artifact and `.cursor/` scratchpad from the repository; `uv.lock` excluded from sdist via MANIFEST.in.

### Fixed
- OpenAI provider no longer sends `Authorization: Bearer None` when `api_key` is not set.

## [0.2.4] - 2026-05-24

### Added
- `Message` type alias for multimodal chat payloads.
- `CacheEntry.model` and `model` parameter on cache `get`/`set` for strict per-model isolation.
- Media-aware cache key normalization in `CacheBackend._messages_to_text` (image/audio/video hashes, no full base64 in `query`).
- Qdrant search filter by `model` when provided.

### Changed
- Router passes requested `model` into all cache lookups and stores (including stream warmup).
- Provider APIs use `list[Message]`; Gemini text extraction reads only `text` blocks from list content.

### Fixed
- Multimodal messages no longer collapse to `str(list)` in cache keys.
- Same prompt with different models no longer returns a cross-model cache hit.

## [0.2.3] - 2026-04-22

### Fixed
- Corrected author/maintainer name in `pyproject.toml` to `Alexander Valenchits`.

## [0.2.2] - 2026-04-21

### Added
- Full PyPI-ready metadata in `pyproject.toml`: author, license, keywords, classifiers, project URLs.
- `LICENSE` file (MIT).
- `CHANGELOG.md`.
- `py.typed` marker for PEP 561 type-checker support.
- GitHub Actions workflow to publish wheels and sdist to PyPI on tag push (`publish.yml`).
- Greatly expanded README with badges, TOC, feature list, provider matrix and contributing section.

### Changed
- `pyproject.toml` — explicit `setuptools.packages.find` include/exclude.
- Documentation restructured to lead with English (PyPI audience) with Russian summary at the bottom.

### Fixed
- Packaging excludes `tests/` and `examples/` from the shipped wheel.

## [0.2.1] - 2026-04

### Fixed
- Removed config duplication.
- Fixed fallback exception handling in streaming.
- Made `CostTracker` lock async.

## [0.2.0] - 2026-04

### Added
- First tagged release.
- Providers: OpenAI, Anthropic, Gemini, Ollama, MiniMax, Qwen.
- Cache backends: in-memory (FAISS), Redis, Qdrant.
- Routing strategies: cheapest / fastest / fallback.
- Cost tracker with budget limits.
- FastAPI middleware + Prometheus metrics.
- Cache warmup API.
