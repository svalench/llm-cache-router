# InferRoute — Technical Audit & Transformation Plan

**Repository Audited:** `llm-cache-router` (`v0.3.2`)  
**Target Product:** InferRoute — Intelligent LLM Gateway and Cost Optimization Platform  

---

## A. Executive Summary

The repository (`llm-cache-router` v`0.3.2` in [`pyproject.toml`](../pyproject.toml)) is a clean, async-first **Python library** providing semantic caching (in-memory/FAISS, Redis, Qdrant), multi-provider LLM client wrappers (OpenAI, OpenAI-compatible, Anthropic, Gemini, Ollama, MiniMax, Qwen), three basic routing strategies (`CHEAPEST_FIRST`, `FASTEST_FIRST`, `FALLBACK_CHAIN`), in-memory cost/budget tracking, and lightweight FastAPI Prometheus middleware.

**Core gap against InferRoute's product vision:**  
`llm-cache-router` is an **embedded SDK**, not a standalone **API gateway platform**. It lacks an OpenAI-compatible inbound HTTP server (`/v1/chat/completions`, `/v1/models`, OpenAI SSE/error schemas), complexity-based cross-model routing, PostgreSQL persistence, authentication/rate-limiting/multi-tenancy, response evaluation/benchmarking, and an analytics dashboard. Furthermore, code inspection uncovered several correctness and scalability defects in the existing cache, retry, streaming, and provider layers (e.g., $O(N)$ full-scan Redis caching, missing `status_code` on `ProviderError` breaking 4xx fail-fast retries, missing `stream_options.include_usage` in OpenAI streaming, and blocking synchronous embedding calls on the async event loop).

**Audit Verification Summary:**
- All **59 Python files**, [`pricing.json`](../llm_cache_router/pricing/pricing.json), and [`pyproject.toml`](../pyproject.toml) passed read-only AST/JSON/TOML validation under `Python 3.12.5`.
- The `92` test functions (`94` test cases) in [`tests/`](../tests) were **not executed** because required packages (`pytest`, `pydantic`, `httpx`, `fastapi`, `ruff`, `mypy`, `uv`) are not installed in the active environment and dependency installation was not performed during the audit. By inspection, all tests block network access and mock LLM providers and Redis; only Qdrant has 2 tests exercising `AsyncQdrantClient(location=":memory:")`.

---

## B. Repository Architecture

### 1. Folder Structure & Purpose of Important Files

```text
InferRoute/
├── .github/
│   ├── workflows/ci.yml              # CI: pytest (Py 3.11-3.13), ruff, mypy, wheel smoke test, pip-audit
│   ├── workflows/publish.yml         # PyPI Trusted Publishing on release tag
│   ├── ISSUE_TEMPLATE/               # Bug report & feature request templates
│   └── PULL_REQUEST_TEMPLATE.md      # PR checklist
├── docs/releases/                    # Release notes (v0.2.4, v0.3.0, v0.3.1)
├── examples/
│   ├── demo/
│   │   ├── app.py                    # Minimal FastAPI demo (/health, /stats, /chat, /metrics)
│   │   ├── Dockerfile                # python:3.12-slim-bookworm image installing .[redis,qdrant,fastapi]
│   │   └── README.md                 # Docker demo instructions
│   ├── fastapi_basic.py              # Basic FastAPI + LLMCacheMiddleware example
│   ├── django_middleware.py          # Sync Django middleware stub attaching router to request
│   └── warmup_example.py             # Cache warmup script using WarmupEntry JSON
├── llm_cache_router/                 # Core Python package (v0.3.2)
│   ├── __init__.py                   # Public exports + optional FastAPI/Prometheus guarded imports
│   ├── models.py                     # Pydantic v2 schemas & Message TypeAlias
│   ├── router.py                     # LLMRouter orchestrator (complete, stream, warmup, stats, cache ops)
│   ├── retry.py                      # RetryConfig & exponential backoff with_retry()
│   ├── warmup.py                     # JSON loader for WarmupEntry list
│   ├── cli.py                        # CLI: `demo` and `pricing-sync`
│   ├── demo.py                       # Offline stub DemoProvider & run_demo()
│   ├── py.typed                      # PEP 561 typing marker
│   ├── cache/
│   │   ├── base.py                   # CacheBackend ABC, multimodal fingerprinting, role-escaped text flattening
│   │   ├── memory.py                 # InMemorySemanticCache (FAISS IndexFlatIP / NumPy + LFU eviction)
│   │   ├── redis.py                  # RedisSemanticCache (Sorted Set index + JSON entries)
│   │   └── qdrant.py                 # QdrantSemanticCache (AsyncQdrantClient + payload filters)
│   ├── embeddings/
│   │   └── encoder.py                # EncoderProtocol, SentenceEncoder, HashingEncoder
│   ├── providers/
│   │   ├── __init__.py               # Auto-imports built-in providers to populate registry
│   │   ├── base.py                   # LLMProvider ABC, ProviderConfig, ProviderError
│   │   ├── registry.py               # Provider registry (register_provider, get_provider_class)
│   │   ├── openai.py                 # OpenAIProvider (/v1/chat/completions)
│   │   ├── openai_compatible.py      # OpenAICompatibleProvider (custom base_url, optional api_key)
│   │   ├── anthropic.py              # AnthropicProvider (/v1/messages)
│   │   ├── gemini.py                 # GeminiProvider (generateContent / streamGenerateContent)
│   │   ├── ollama.py                 # OllamaProvider (/api/chat)
│   │   ├── minimax.py                # MiniMaxProvider (/chat/completions & /text/chatcompletion_v2)
│   │   └── qwen.py                   # QwenProvider (DashScope OpenAI-compatible)
│   ├── strategies/
│   │   ├── cheapest.py               # CheapestFirstStrategy (sorts by input price)
│   │   ├── fastest.py                # FastestFirstStrategy (EMA latency tracker)
│   │   └── fallback.py               # FallbackChainStrategy (sequential timeout + fallback)
│   ├── cost/
│   │   └── tracker.py                # CostTracker (process-local daily/monthly spend & BudgetExceededError)
│   ├── pricing/
│   │   ├── manager.py                # PricingManager (bundled JSON + GitHub raw refresh)
│   │   └── pricing.json              # Static pricing for 5 models
│   ├── middleware/
│   │   └── fastapi.py                # LLMCacheMiddleware, LLMHTTPMetricsMiddleware, cached_llm, mount_metrics_endpoint
│   └── observability/
│       └── prometheus.py             # HTTPMetricsCollector, build_prometheus_metrics, mount_prometheus_metrics
├── notebooks/playground.ipynb        # Colab demo notebook
├── tests/                            # 17 unit test modules + conftest.py + smoke_distribution.py
├── docker-compose.yml                # Services: redis:7-alpine, qdrant:latest, demo
├── .env.example                      # Template env vars for demo stack
├── pyproject.toml                    # PEP 621 metadata, dependencies, ruff/mypy/pytest config
├── uv.lock                           # Locked dependency graph
├── MANIFEST.in                       # sdist packaging rules
└── README.md / CHANGELOG.md / CONTRIBUTING.md
```

### 2. End-to-End Request Lifecycle

The core execution path resides in [`LLMRouter.complete`](../llm_cache_router/router.py#L80-L131) and [`LLMRouter.stream`](../llm_cache_router/router.py#L133-L200):

```mermaid
flowchart TD
    A["Incoming call: router.complete / router.stream"] --> B["Increment _total_requests"]
    B --> C["Cache lookup: _cache.get(messages, model=model)"]
    C --> D{"Cache hit?"}
    D -- "Yes (score >= threshold)" --> E["Record hit & saved_cost_usd; return deep-copied LLMResponse or single final LLMStreamChunk"]
    D -- "No (miss / too short / expired)" --> F["Record _cache_misses"]
    F --> G["Model routing: _select_provider_model(model)"]
    G --> H{"Strategy == FALLBACK_CHAIN?"}
    H -- "Yes" --> I["Try fallback_chain sequentially (10s timeout on complete; no timeout on stream)"]
    H -- "No" --> J["Call single selected provider/model via with_retry()"]
    I --> K["Post-call accounting: CostTracker.record() -> may raise BudgetExceededError"]
    J --> K
    K --> L["Update _total_cost_usd, _provider_usage, _model_usage"]
    L --> M{"Strategy == FASTEST_FIRST?"}
    M -- "Yes (complete only)" --> N["_fastest.observe(provider/model, latency_ms)"]
    M -- "No" --> O["_cache.set(messages, response, model=model)"]
    N --> O
    O --> P["Return LLMResponse / finish stream"]
```

---

## C. Existing Feature Analysis

### 1. Semantic Caching, Embeddings, Thresholds, Vector Stores, Invalidation & TTL

- **Key Normalization & Multimodal Fingerprinting** ([`CacheBackend`](../llm_cache_router/cache/base.py#L65-L138)):
  - `_messages_to_text()` joins each message as `escaped_role:escaped_content` using `json.dumps` slicing (`[1:-1]`) to prevent multiline user content from spoofing subsequent role boundaries.
  - Multimodal blocks (`image_url`, `image`, `input_audio`/`audio`, `video`/`input_video`) are hashed via SHA-256 (`_short_hash`, 16 hex chars) so base64 blobs do not bloat cache payloads.
  - **Gap:** Cache lookup and storage ([`router.py`](../llm_cache_router/router.py#L89)) pass only `messages` and `model`. Parameters like `temperature`, `max_tokens`, `tools`, `response_format`, and `tenant_id` are excluded from the cache key.
- **Embeddings** ([`embeddings/encoder.py`](../llm_cache_router/embeddings/encoder.py#L25-L56)):
  - `SentenceEncoder` wraps `sentence_transformers.SentenceTransformer(model_name)` (default `"all-MiniLM-L6-v2"`, 384-dim, normalized). Loaded synchronously inside `__init__`.
  - `HashingEncoder` provides deterministic bag-of-words SHA-256 hashing (`dimension=384`) for offline/testing use.
  - **Silent Fallback Risk:** All three cache backends catch `Exception` when initializing `SentenceEncoder` and silently fall back to `HashingEncoder` without logging ([`memory.py`](../llm_cache_router/cache/memory.py#L36-L39), [`redis.py`](../llm_cache_router/cache/redis.py#L47-L50), [`qdrant.py`](../llm_cache_router/cache/qdrant.py#L75-L78)).
  - **Hardcoded Dimension:** `InMemorySemanticCache` ([`memory.py`](../llm_cache_router/cache/memory.py#L29)) and `QdrantSemanticCache` ([`qdrant.py`](../llm_cache_router/cache/qdrant.py#L61)) hardcode `_dimension = 384`, breaking any non-384-dim embedding model.
- **Similarity Threshold & Exact Match** ([`CacheConfig`](../llm_cache_router/models.py#L18-L54)):
  - Default `threshold=0.92`, `min_query_length=10`, `ttl=3600`, `max_entries=10_000`, `key_version="v1"`, `exact_match=False`.
  - `exact_match=True` still computes embeddings and vector search, then filters `entry.query == query_text`.
- **Vector Store Backends**:
  - **Memory** ([`memory.py`](../llm_cache_router/cache/memory.py)): Uses `faiss.IndexFlatIP(384)` (falling back to `np.vstack` matrix multiplication). Purges expired entries lazily on `get()` (rebuilding the entire FAISS index on any expiration/invalidation/eviction) and evicts via LFU (`hit_count`, `created_at_ts`).
  - **Redis** ([`redis.py`](../llm_cache_router/cache/redis.py)): Does **not** use RediSearch/Redis Vector Search. Stores entries as JSON blobs (`{ns}:entry:{uuid5}`) with Redis `ex=ttl` and tracks IDs in a Sorted Set `{ns}:entries` scored by `created_at_ts`. On every `get()`, it executes `ZRANGE 0 -1` (fetching all IDs), optionally slices the tail `ids[-redis_candidate_k:]` (searching only the newest entries, not nearest neighbors), runs `MGET`, parses JSON, and computes cosine similarity in Python. Eviction uses `ZPOPMIN` (FIFO by creation time, despite `README.md` claiming LRU).
  - **Qdrant** ([`qdrant.py`](../llm_cache_router/cache/qdrant.py)): Uses `AsyncQdrantClient` (`query_points` with `.search()` fallback) and cosine distance with payload filters (`key_version`, `model`, `query`). However, `_evict_oldest()` uses `OrderBy(key="created_at_ts", direction=ASC)` without creating Qdrant payload indexes, `get()` queries `limit=1` (returning a miss if the top-1 vector is expired rather than checking the next result), and every cache hit performs an extra `set_payload()` write to increment `hit_count`.

### 2. Model Routing Strategies & Complexity-Based Routing Readiness

| Strategy | Implementation | Behavior & Limitations |
|---|---|---|
| `CHEAPEST_FIRST` | [`CheapestFirstStrategy`](../llm_cache_router/strategies/cheapest.py#L9-L35) | Calls `await pricing.ensure_fresh()` (up to 5s HTTP call on TTL expiry), ignores `estimated_tokens` (`del estimated_tokens`), sorts strictly by `input` price; unknown models get `math.inf`. |
| `FASTEST_FIRST` | [`FastestFirstStrategy`](../llm_cache_router/strategies/fastest.py#L6-L22) | Uses exponential moving average (`0.8 * prev + 0.2 * latency_ms`, default `10_000.0` ms). Only updated in `complete()`, **never updated in `stream()`**. Process-local only. |
| `FALLBACK_CHAIN` | [`FallbackChainStrategy`](../llm_cache_router/strategies/fallback.py#L15-L28) | Iterates `chain` (`["provider/model", ...]`) with `asyncio.wait_for(..., timeout=10.0)` in `complete()`. In `stream()`, timeout is omitted and mid-stream failures leak partial chunks before switching providers. |

**Why current routing cannot do complexity-based routing:**  
In [`LLMRouter._select_provider_model`](../llm_cache_router/router.py#L344-L359), the router looks up `self._model_to_provider_names.get(model, [])`. Thus `CHEAPEST_FIRST` and `FASTEST_FIRST` **only choose between multiple providers serving the exact same `model` string**—they never downgrade/upgrade between different model tiers (e.g., `gpt-4o-mini` vs `gpt-4o` vs `claude-3-5-sonnet`). Furthermore, `complete()` calls `_select_provider_model(model)` on line 98 **before** checking `if self._strategy_type == RoutingStrategy.FALLBACK_CHAIN:` on line 99—meaning `FALLBACK_CHAIN` raises `ValueError("No providers configured for model: ...")` if `model` is a virtual alias not listed under a provider.

**Needed for complexity-based routing:**
1. Virtual model/tier abstraction (e.g., `model="auto"` or routing policies mapping complexity scores to tier chains: `simple` -> `tier_1`, `moderate` -> `tier_2`, `complex` -> `tier_3`).
2. A lightweight classifier/scorer stage (token/context length, code/reasoning/tool signals, fast embedding/heuristic or small classifier) executed *after* cache miss and *before* provider selection.
3. Policy-aware strategy interface passing `(messages, request_params, tenant_policy, complexity_score)` rather than just `model: str`.

### 3. Providers, Streaming, Token Tracking, Cost & Budget Management

- **Providers** ([`llm_cache_router/providers/`](../llm_cache_router/providers/__init__.py)):
  - Registered: `openai`, `openai_compatible`, `anthropic`, `gemini`, `ollama`, `minimax`, `qwen`. All use `httpx.AsyncClient` and `with_retry()` on `complete()`.
  - **Observed Provider Bugs:**
    - [`retry.py`](../llm_cache_router/retry.py#L44-L46): `with_retry` checks `getattr(exc, "status_code", None)`, but `ProviderError` does not store `.status_code`. Consequently, **400/401/403/404 errors are retried 3 times** instead of failing fast.
    - [`openai.py`](../llm_cache_router/providers/openai.py#L89-L96): `stream()` omits `"stream_options": {"include_usage": True}`, so OpenAI streaming responses yield `0` input/output tokens and `$0.0` cost.
    - [`anthropic.py`](../llm_cache_router/providers/anthropic.py#L31-L33): Passes OpenAI-format `messages` directly without extracting `"role": "system"` to top-level `"system"`, and defaults `max_tokens` to `512`.
    - [`gemini.py`](../llm_cache_router/providers/gemini.py#L30-L46): Flattens all roles into one `"user"` message, puts `api_key` in the URL query string (`?key=...`), and indexes `candidates[0].content.parts[0].text` unsafely.
    - [`minimax.py`](../llm_cache_router/providers/minimax.py#L42,L87): `complete()` hits `/chat/completions` while `stream()` hits `/text/chatcompletion_v2`.
- **Token, Cost & Budget** ([`CostTracker`](../llm_cache_router/cost/tracker.py#L14-L93), [`PricingManager`](../llm_cache_router/pricing/manager.py#L40-L131)):
  - [`pricing.json`](../llm_cache_router/pricing/pricing.json) covers only **5 models** (`openai/gpt-4o`, `openai/gpt-4o-mini`, `anthropic/claude-3-5-sonnet`, `anthropic/claude-haiku`, `ollama/llama3.2`). Unknown models return `$0.0` in cost tracking.
  - `CostTracker` is **process-local, in-memory only**, and checks budgets **after** the provider HTTP call completes ([`router.py`](../llm_cache_router/router.py#L123)). When `BudgetExceededError` is raised, the provider cost was already incurred, `_total_cost_usd` and `_model_usage` on `LLMRouter` are skipped (causing accounting drift), and the response is discarded.
  - `LLMRouter._stream_from_provider` fallback block ([`router.py`](../llm_cache_router/router.py#L429-L446)) skips `_cost_tracker.record()` if a stream finishes without `is_final=True`.

### 4. FastAPI Integration & OpenAI-Compatible Inbound Gateway

- **No OpenAI-compatible inbound gateway exists.**
- [`middleware/fastapi.py`](../llm_cache_router/middleware/fastapi.py#L19-L92) provides only `LLMCacheMiddleware` (sets `request.state.llm_router`), `LLMHTTPMetricsMiddleware`, `mount_metrics_endpoint`, and a minimal `@cached_llm(router, ttl=...)` decorator (where `ttl` is ignored via `del ttl`, positional arguments are ignored, and streaming is unsupported).
- [`examples/demo/app.py`](../examples/demo/app.py#L71-L80) only exposes `POST /chat` accepting `{"message": "..."}` and returning `LLMResponse.model_dump()`.
- Missing gateway endpoints/features: `POST /v1/chat/completions` (streaming OpenAI SSE `chat.completion.chunk` + `[DONE]`, non-streaming `chat.completion`, tool calling, `usage`, `system_fingerprint`, `x-cache-hit`/`x-inferroute-*` headers), `GET /v1/models`, `POST /v1/embeddings`, and OpenAI error envelopes (`{"error": {"message", "type", "param", "code"}}`).

### 5. Redis, Qdrant & PostgreSQL Usage

- **Redis:** Optional cache backend (`redis.asyncio`), used solely as KV + Sorted Set (`ZRANGE 0 -1` + `MGET`). Not used for rate limiting, distributed budgets, EMA latency sharing, or RediSearch HNSW vector indexing.
- **Qdrant:** Optional vector cache backend (`qdrant-client`). Stores 384-dim vectors and response payloads in one collection.
- **PostgreSQL:** **Not present anywhere** in dependencies, `docker-compose.yml`, code, or tests.

### 6. Prometheus Metrics, Logging & Observability

- [`observability/prometheus.py`](../llm_cache_router/observability/prometheus.py#L12-L152) implements a custom text-format Prometheus exporter (no `prometheus_client` dependency) exposing:
  - `llm_router_requests_total`, `llm_router_cache_hits_total`, `llm_router_cache_misses_total`, `llm_router_cache_hit_rate`, `llm_router_cache_evictions_total`, `llm_router_cost_total_usd`, `llm_router_saved_cost_total_usd`, daily/monthly spend & remaining budget gauges, `llm_router_provider_requests_total{provider=...}`, `llm_router_cache_backend_*`, and HTTP `llm_router_http_requests_total` + `llm_router_http_request_duration_seconds` histogram.
  - **Note:** `README.md` documents `llm_router_cost_usd_total` and `llm_router_saved_cost_usd_total`, which differ from the actual emitted names (`llm_router_cost_total_usd`, `llm_router_saved_cost_total_usd`).
  - **High-cardinality risk:** `LLMHTTPMetricsMiddleware` uses raw `request.url.path` as a Prometheus label without route-template normalization.
  - **Missing:** Per-model latency/cost/token Prometheus histograms/counters, structured JSON logging, request correlation IDs, and OpenTelemetry tracing.

### 7. InferRoute Requirement Mapping

| # | InferRoute Requirement | Status | Current Code Evidence / Gap |
|---|---|---|---|
| 1 | OpenAI-compatible API gateway | **Missing** | Only custom `POST /chat` in [examples/demo/app.py](../examples/demo/app.py) and helper middleware in [middleware/fastapi.py](../llm_cache_router/middleware/fastapi.py). |
| 2 | Semantic caching (embeddings + vector search) | **Partially Implemented** | Works via [InMemorySemanticCache](../llm_cache_router/cache/memory.py), [RedisSemanticCache](../llm_cache_router/cache/redis.py), [QdrantSemanticCache](../llm_cache_router/cache/qdrant.py); lacks non-blocking encoding, dynamic vector dimensions, RediSearch HNSW, and request-param-aware keys. |
| 3 | Intelligent complexity-based model routing | **Missing** | Only `CHEAPEST_FIRST`, `FASTEST_FIRST`, `FALLBACK_CHAIN` ([strategies/](../llm_cache_router/strategies/cheapest.py)); routes within a single requested model, no complexity scoring or tier selection. |
| 4 | Multi-provider LLM integration | **Partially Implemented** | 7 providers ([providers/](../llm_cache_router/providers/__init__.py)) with streaming & retry; needs fixes for Anthropic system prompt, Gemini multi-turn/API-key-in-URL, OpenAI stream usage, MiniMax stream URL, and `ProviderError.status_code`. |
| 5 | Cost, token usage & latency tracking | **Partially Implemented** | Process-local [CostTracker](../llm_cache_router/cost/tracker.py), 5-model [pricing.json](../llm_cache_router/pricing/pricing.json), EMA latency in [FastestFirstStrategy](../llm_cache_router/strategies/fastest.py); not persisted, not updated on stream, budget checked post-call. |
| 6 | Persistent analytics & monitoring dashboard | **Missing** | No PostgreSQL/time-series storage, no aggregation API, no UI dashboard (only `/stats` JSON and `/metrics` text). |
| 7 | Response quality evaluation & benchmarking | **Missing** | No eval harness, cache hit verifier, or quality/latency/cost benchmark suite. |
| 8 | Authentication, rate limiting & multi-tenant support | **Missing** | No API keys/JWT, no tenant context, no per-tenant cache/budget isolation, no rate limiter. |
| 9 | Docker-based deployment | **Partially Implemented** | Basic demo [docker-compose.yml](../docker-compose.yml) + [examples/demo/Dockerfile](../examples/demo/Dockerfile); lacks PostgreSQL, gateway app, multi-worker config, and slim/GPU-free embedding image strategy. |

---

## D. Technology & Dependency Analysis

- **Python Requirement:** `>=3.11` (CI tests `3.11`, `3.12`, `3.13` in [ci.yml](../.github/workflows/ci.yml#L16)).
- **Core Dependencies** ([pyproject.toml](../pyproject.toml#L48-L56), locked in [uv.lock](../uv.lock)):
  - `pydantic>=2.0` (`2.14.1` locked), `httpx>=0.27` (`0.28.1` locked), `numpy>=1.26` (`2.4.6`/`2.5.4` locked).
  - Heavy ML stack in **core** install: `sentence-transformers>=5.6.0` (`6.1.0`), `torch>=2.13.0` (`2.14.1`), `transformers>=5.10.0` (`5.20.1`), `faiss-cpu>=1.8` (`1.15.1`). This forces multi-GB installs even when using external embedding APIs or Qdrant/Redis backends.
- **Optional Extras:** `redis>=5.0` (`8.1.0`), `qdrant-client>=1.9` (`1.19.1`), `fastapi>=0.111` (`0.143.3`), `starlette>=1.3.1` (`1.8.0`).
- **Local Setup Instructions** ([README.md](../README.md#L468-L482), [CONTRIBUTING.md](../CONTRIBUTING.md#L12-L52)):
  - Standard: `uv sync --all-extras` or `pip install -e ".[all,dev]"`.
  - Offline lightweight dev/test path documented in `CONTRIBUTING.md` (installing `pydantic`, `httpx`, `numpy`, `fastapi`, `pytest`, `pytest-asyncio`, and `--no-deps -e .`).
  - Offline demo: `llm-cache-router demo` (zero network/API keys).
  - Docker demo: copy `.env.example` to `.env`, set `OPENAI_API_KEY`, run `docker compose up --build`.
- **CI Workflows:**
  - [ci.yml](../.github/workflows/ci.yml): 4 jobs — `test` (with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, branch coverage), `lint` (`ruff check`, `ruff format --check`, `mypy --ignore-missing-imports`), `distribution` (`build`, `twine check --strict`, isolated wheel smoke test running [tests/smoke_distribution.py](../tests/smoke_distribution.py)), and `dependency-audit` (`pip-audit`).
  - [publish.yml](../.github/workflows/publish.yml): Runs tests/lint/build on GitHub release publish and uploads to PyPI via OIDC Trusted Publishing, then runs `smoke_distribution.py` against the published package.

---

## E. Test Coverage and Verification Results

### 1. Mocked vs. Real Integration Tests (Inspection of [`tests/`](../tests))

[`tests/conftest.py`](../tests/conftest.py) enforces `autouse` `no_network` (patching `socket.socket.connect`, `connect_ex`, and `socket.getaddrinfo` to fail on any network call) and stubs `get_pricing_manager().ensure_fresh`.

| Test File | Test Functions | Real vs. Mocked Breakdown |
|---|---:|---|
| [test_router.py](../tests/test_router.py) | 7 | Mocked (`StubProvider`, `FailingStreamProvider`, `SuccessfulStreamProvider`, `HashingEncoder`) |
| [test_cache_invalidation.py](../tests/test_cache_invalidation.py) | 13 | In-memory real `InMemorySemanticCache` (`hash`); Redis uses `FakeAsyncRedis`; Qdrant uses `FakeQdrantFilterClient` |
| [test_cache_regressions.py](../tests/test_cache_regressions.py) | 5 | **2 real local Qdrant integration tests** (`AsyncQdrantClient(location=":memory:")`); 1 Redis (`FakeAsyncRedis`); 2 local memory/subprocess (`HashingEncoder`) |
| [test_memory_cache.py](../tests/test_memory_cache.py) | 7 | Real `InMemorySemanticCache` (FAISS/NumPy) with `HashingEncoder` (no `SentenceEncoder` tested) |
| [test_redis_cache.py](../tests/test_redis_cache.py) | 5 | Mocked Redis (`FakeAsyncRedis`) with `HashingEncoder` |
| [test_qdrant_cache.py](../tests/test_qdrant_cache.py) | 2 | Mocked Qdrant (`FakeAsyncQdrantClient`) with `HashingEncoder` |
| [test_openai_compatible.py](../tests/test_openai_compatible.py) | 8 | Mocked HTTP via `httpx.MockTransport` |
| [test_strategies.py](../tests/test_strategies.py) | 14 | Unit tests with `StubPricingManager` and fake async callables |
| [test_pricing_manager.py](../tests/test_pricing_manager.py) | 6 | Real bundled JSON loading + mocked `httpx.AsyncClient.get` / `_fetch_remote` |
| [test_embeddings.py](../tests/test_embeddings.py) | 7 | Only tests `HashingEncoder`; `SentenceEncoder` is **untested** |
| [test_demo.py](../tests/test_demo.py) | 5 | Real `demo.py` / `cli.py` offline execution + `AsyncMock` for `pricing-sync` |
| [test_retry.py](../tests/test_retry.py) | 3 | Unit tests with synthetic callables (does not test `ProviderError` behavior) |
| [test_cost_tracker.py](../tests/test_cost_tracker.py) | 2 | Real `CostTracker` unit checks |
| [test_prometheus_metrics.py](../tests/test_prometheus_metrics.py) | 2 | Real metrics formatting with `StubProvider` |
| [test_http_metrics_middleware.py](../tests/test_http_metrics_middleware.py) | 1 | Real FastAPI `TestClient` hitting `/health` and `/metrics` |
| [test_provider_registry.py](../tests/test_provider_registry.py) | 3 | Real registry lookup + dummy subclass |
| [test_warmup.py](../tests/test_warmup.py) | 2 | Mocked `WarmupStubProvider` |
| **Total** | **92** (94 cases) | **Zero** live LLM, live Redis, live Qdrant server, or `SentenceEncoder` tests |

*(Note: `OpenAIProvider`, `AnthropicProvider`, `GeminiProvider`, `OllamaProvider`, `MiniMaxProvider`, and `QwenProvider` have **no dedicated unit test files**—only `OpenAICompatibleProvider` has `httpx.MockTransport` tests, and `test_router.py` only instantiates `minimax`/`qwen` configs without making calls.)*

### 2. Commands Executed & Verification Status

| Check / Command | Outcome | Details |
|---|---|---|
| `python --version` / `python -m pip list` | **Executed (Passed)** | `Python 3.12.5` available; only base/data packages (`numpy 2.2.1`, `setuptools`, `wheel`, etc.) installed. `pydantic`, `httpx`, `pytest`, `fastapi`, `ruff`, `mypy`, `uv` are **not installed**. |
| `python -B -c "..."` (AST parse of all `.py`, `pricing.json`, `pyproject.toml`) | **Executed (Passed)** | Parsed **59** `.py` files, **5** pricing entries in `pricing.json`, and valid `pyproject.toml` with zero syntax/parse errors. |
| `git status --short` | **Executed (Passed)** | Clean working tree during audit. |
| `pytest tests/` | **Not Run** | `pytest`, `pydantic`, `httpx`, `pytest-asyncio`, `fastapi`, `redis`, `qdrant_client` are not installed (`0` passed, `0` failed, `92` test functions / `94` cases not run). |
| `ruff check` / `ruff format --check` / `mypy` | **Not Run** | `ruff` and `mypy` are not installed. |
| `tests/smoke_distribution.py` | **Not Run** | Requires built wheel + `pydantic` and `httpx`. |

---

## F. Technical Limitations, Bugs & Risks

### Bugs Identified in Source Code
1. **`ProviderError` breaks 4xx fail-fast retry logic** ([`retry.py`](../llm_cache_router/retry.py#L44-L46), [`providers/openai.py`](../llm_cache_router/providers/openai.py#L61)): `ProviderError` does not expose `.status_code`, so `with_retry` retries 400/401/403/404 responses up to 3 times.
2. **OpenAI streaming returns 0 tokens / $0 cost** ([`providers/openai.py`](../llm_cache_router/providers/openai.py#L89-L96)): `"stream_options": {"include_usage": True}` is missing from the streaming payload.
3. **`FALLBACK_CHAIN` fails on virtual/unmapped model names in `complete()`** ([`router.py`](../llm_cache_router/router.py#L98-L108)): `_select_provider_model(model)` executes before checking `RoutingStrategy.FALLBACK_CHAIN`.
4. **Anthropic system message & `max_tokens` bug** ([`providers/anthropic.py`](../llm_cache_router/providers/anthropic.py#L31-L33)): Sends OpenAI `role: "system"` inside `messages` (rejected by Anthropic API) and caps `max_tokens` to `512` when `None`.
5. **Gemini flattens conversation & leaks API key in URL** ([`providers/gemini.py`](../llm_cache_router/providers/gemini.py#L30-L46)): Collapses all roles into one user turn, embeds `key=` in the URL query string (log exposure risk), and accesses `candidates[0].content.parts[0].text` without safety/empty guards.
6. **MiniMax endpoint mismatch** ([`providers/minimax.py`](../llm_cache_router/providers/minimax.py#L42,L87)): `complete()` posts to `/chat/completions`, whereas `stream()` posts to `/text/chatcompletion_v2`.
7. **Streaming skips latency tracking and fallback-tail cost tracking** ([`router.py`](../llm_cache_router/router.py#L383-L446)): `_stream_from_provider` never updates `_fastest.observe(...)` and never calls `_cost_tracker.record(...)` in the `if not final_recorded:` path.
8. **`CostTracker` post-call budget & accounting drift** ([`router.py`](../llm_cache_router/router.py#L123-L125)): Raising `BudgetExceededError` after the provider call still leaves the provider billed, drops the response, and skips `_record_usage`/`_record_total_cost`.

### Architectural, Security & Scalability Limitations
- **Event-loop blocking:** `SentenceEncoder.encode()` runs synchronously inside `async def get/set` across all cache backends, stalling the FastAPI event loop under load.
- **Redis cache does not scale:** `ZRANGE 0 -1` + `MGET` + Python cosine loop is $O(N)$ per lookup. `redis_candidate_k` slices the *newest* $K$ entries rather than nearest vectors, and `ZPOPMIN` evicts oldest-created (FIFO) rather than LRU/LFU.
- **Qdrant cache inefficiencies:** Hardcodes 384 dims; omits payload indexes for `created_at_ts`/`model`/`key_version`; queries `limit=1` so an expired top match causes a false miss instead of checking next candidates; writes `hit_count` synchronously on every read.
- **Multi-worker / Statefulness:** `CostTracker` budgets, `RouterStats`, `FastestFirstStrategy` EMAs, and `InMemorySemanticCache` are process-local. Scaling FastAPI across multiple Uvicorn workers fragments budgets, metrics, and routing state.
- **Security:** No authentication, RBAC, tenant isolation in cache/analytics, or rate limiting. If `examples/demo/app.py` is exposed as-is, any caller can spend `OPENAI_API_KEY` quota; `PricingManager` auto-fetches JSON from GitHub at runtime during `CHEAPEST_FIRST`.

---

## G. Proposed InferRoute Architecture

Extend `llm_cache_router` incrementally by keeping its clean async core as the **execution engine** and layering a **Gateway Service + Control Plane** around it without rewriting working abstractions.

```mermaid
flowchart LR
    Client["OpenAI SDK / Clients"] --> Auth["Auth & Rate Limit Middleware (Redis Token Bucket + API Keys)"]
    Auth --> GW["Gateway API (/v1/chat/completions, /v1/models, /v1/embeddings)"]
    GW --> Pipe["Request Pipeline"]
    subgraph Pipe ["InferRoute Core Pipeline"]
        direction TB
        C["1. Semantic Cache (Tenant + Params scoped, async executor / Qdrant / Redis Vector)"]
        R["2. Complexity Router (Heuristic/Classifier -> Policy Tier -> Provider/Model)"]
        E["3. Provider Execution (Normalized messages, SSE, status-aware retry, fallback)"]
        Q["4. Async Hooks: Eval/Quality Verifier + Usage/Cost Ledger"]
        C -->|Miss| R --> E --> Q
    end
    C --> Redis[(Redis: Rate Limit, Shared Budgets/EMA, Fast Cache)]
    C --> Qdrant[(Qdrant: Vector Cache w/ Payload Indexes)]
    Q --> PG[(PostgreSQL: Tenants, API Keys, Policies, Request Logs, Cost/Eval Analytics)]
    Pipe --> Prom["/metrics (Prometheus) & OTel"]
    PG --> Dash["Analytics & Eval Dashboard (Web UI + Admin API)"]
```

### Key Architectural Principles (Minimal-Rewrite Extension)
1. **Separate Library Core from Gateway App:** Keep `llm_cache_router` decoupled from HTTP transport while exposing an `inferroute` gateway service layer. Fix provider/retry/cache bugs directly in the core modules.
2. **Scoped Cache Context (`CacheKeyContext`):** Extend `CacheBackend.get/set` to accept metadata (`tenant_id`, `temperature`, `max_tokens`, `tools_hash`, `system_fingerprint`) stored in payload/filter so tenants and sampling parameters never cross-contaminate.
3. **Async Non-Blocking Embeddings:** Introduce an async `EmbeddingService` (offloading local `SentenceTransformer` via `asyncio.to_thread` or calling an external/OpenAI-compatible embeddings endpoint) and auto-detect vector dimension from the encoder instead of hardcoding `384`.
4. **Unified Routing Policy Engine:** Replace `_select_provider_model` with a `RoutingContext` + `RoutingStrategy` pipeline supporting `COMPLEXITY_BASED` alongside `CHEAPEST_FIRST`, `FASTEST_FIRST`, and `FALLBACK_CHAIN`, resolving virtual model aliases (e.g., `inferroute/auto`) to concrete `provider/model` candidates.
5. **Asynchronous Persistence & Telemetry:** Emit an immutable `RequestEvent` (tenant, request ID, complexity score, cache hit/similarity, provider/model, tokens, cost, latency, quality score) via an async queue/background writer to PostgreSQL so DB writes do not add tail latency to `/v1/chat/completions`.

---

## H. Phase-Wise Implementation Roadmap

```mermaid
flowchart LR
    P1["Phase 1: Core Hardening & Gateway MVP"] --> P2["Phase 2: Complexity Routing & Multi-Provider Normalization"]
    P1 --> P3["Phase 3: PostgreSQL, Auth, Rate Limiting & Multi-Tenancy"]
    P2 --> P4["Phase 4: Scalable Vector Cache & Distributed Budgets"]
    P3 --> P4
    P3 --> P5["Phase 5: Analytics Dashboard & Quality Eval/Benchmarking"]
    P4 --> P5
    P5 --> P6["Phase 6: Production Docker Compose & Hardening"]
```

### Phase 1: Core Bug Fixes & OpenAI-Compatible Gateway MVP
- **Scope:** Fix `ProviderError.status_code` in `retry.py`; add `stream_options.include_usage` to `OpenAIProvider`; normalize Anthropic system prompts & Gemini multi-turn + header auth; fix `FALLBACK_CHAIN` order in `router.py`; build FastAPI `/v1/chat/completions` (streaming SSE + non-streaming), `/v1/models`, `/health`, and OpenAI error schemas.
- **Dependencies:** None (foundation).

### Phase 2: Intelligent Complexity-Based Routing & Pricing Catalog
- **Scope:** Introduce virtual model aliases (`auto` / policy names) and tier configs (`simple`, `moderate`, `complex`); implement a fast hybrid complexity scorer (prompt length, code/reasoning/multi-step/tool signals, optional local classifier); update `CheapestFirstStrategy` to use estimated input+output cost; expand `pricing.json` for Gemini/Qwen/MiniMax/current models; track streaming latency in `FastestFirstStrategy`.
- **Dependencies:** Phase 1 (normalized provider interfaces & fixed fallback routing).

### Phase 3: PostgreSQL Persistence, Auth, Rate Limiting & Multi-Tenancy
- **Scope:** Add PostgreSQL + SQLAlchemy (async) + Alembic migrations for `tenants`, `api_keys` (hashed), `routing_policies`, `request_logs`, and `budget_rules`. Add Bearer API key auth middleware, Redis sliding-window/token-bucket rate limiting (RPM & TPM), tenant-scoped cache isolation, and pre-request budget checks (soft/hard reservation).
- **Dependencies:** Phase 1 (gateway endpoints and middleware stack).

### Phase 4: Scalable Vector Caching & Distributed State
- **Scope:** Offload `SentenceEncoder` to thread pool / HTTP embedding service; support dynamic embedding dimensions; add Qdrant payload indexes (`tenant_id`, `model`, `key_version`, `created_at_ts`) and top-$K$ non-expired lookup; replace Redis `ZRANGE 0 -1` brute-force scan with RediSearch HNSW (`FT.SEARCH`) or clearly separate Redis metadata store from Qdrant vector store; move EMA latencies and budget counters to Redis for multi-worker consistency.
- **Dependencies:** Phases 1–3 (tenant isolation & Redis/Qdrant setup).

### Phase 5: Persistent Analytics, Monitoring Dashboard & Quality Evaluation
- **Scope:** Async event ingestion into PostgreSQL; admin REST API (`/admin/analytics/summary`, `/timeseries`, `/cache`, `/logs`); monitoring UI showing cost savings, hit rate, model tier distribution, latency p50/p95, and tenant spend; quality evaluation module (optional async LLM-as-a-judge sampling on cache hits & routed cheap-tier responses + reproducible benchmark CLI for threshold/router tuning).
- **Dependencies:** Phases 2 & 3 (complexity scores & PostgreSQL request logs).

### Phase 6: Production Docker Deployment & Observability
- **Scope:** Multi-service `docker-compose.yml` (InferRoute gateway, PostgreSQL, Redis/Redis-Stack, Qdrant, Prometheus, Grafana, optional Dashboard UI); slim API image separating heavy `torch`/`sentence-transformers` into an optional profile or dedicated embedding microservice; structured JSON logging, request IDs, and OpenTelemetry spans; integration test suite against real Dockerized Postgres/Redis/Qdrant.
- **Dependencies:** Phases 1–5.

---

## I. Recommended First Development Milestone

### Milestone 1: Core Stability Fixes + OpenAI-Compatible `/v1/chat/completions` Gateway

**Why this is the smallest safe first milestone:**  
It immediately turns the library into a drop-in OpenAI-compatible proxy that any OpenAI SDK client (`openai` Python/JS SDK, LangChain, Cursor, curl) can point at (`base_url="http://localhost:8000/v1"`), while fixing silent correctness bugs before adding databases, auth, or ML complexity classifiers.

**Exact Deliverables:**
1. **Core Bug Fixes (with unit tests):**
   - Attach `status_code` to `ProviderError` so 4xx responses fail fast in `with_retry()`.
   - Add `"stream_options": {"include_usage": True}` to `OpenAIProvider.stream()`.
   - Fix `LLMRouter.complete()` checking `FALLBACK_CHAIN` before `_select_provider_model()`, and record latency in `_stream_from_provider`.
   - Fix `AnthropicProvider` (`system` message extraction) and `GeminiProvider` (`x-goog-api-key` header instead of URL query param, multi-turn `contents`, safe candidate parsing).
   - Offload `SentenceEncoder.encode()` via `asyncio.to_thread` so FastAPI stays non-blocking.
2. **Gateway Module (`llm_cache_router/gateway/` or `inferroute/api/`):**
   - `POST /v1/chat/completions` supporting OpenAI request schema (`model`, `messages`, `temperature`, `max_tokens`, `stream`), returning standard OpenAI `chat.completion` JSON or SSE `chat.completion.chunk` + `data: [DONE]`, plus diagnostic headers (`X-InferRoute-Cache-Hit`, `X-InferRoute-Provider`, `X-InferRoute-Cost-USD`).
   - `GET /v1/models` listing configured models and `GET /health`.
   - OpenAI-formatted error handler mapping `BudgetExceededError` -> `429`/`402`, `ValueError` -> `400`, `ProviderError`/`AllProvidersFailedError` -> `502`/`503`.
3. **Verification Criteria:**
   - Install/sync dev dependencies and verify existing `92` tests pass.
   - Add `FastAPI TestClient` + `httpx.MockTransport` tests covering OpenAI-compatible non-streaming, SSE streaming, cache hit replay, 4xx non-retry, and OpenAI error formatting—all runnable offline without live API keys.
