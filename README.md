# llm-cache-router

[![PyPI version](https://badge.fury.io/py/llm-cache-router.svg)](https://pypi.org/project/llm-cache-router/)
[![Python versions](https://img.shields.io/pypi/pyversions/llm-cache-router.svg)](https://pypi.org/project/llm-cache-router/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/llm-cache-router.svg)](https://pypi.org/project/llm-cache-router/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/svalench/llm-cache-router/actions/workflows/ci.yml/badge.svg)](https://github.com/svalench/llm-cache-router/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/svalench/llm-cache-router/blob/main/notebooks/playground.ipynb)

> A Python library that combines **semantic caching**, **multi-provider LLM routing**, and **cost tracking** in a single async-first API. Start with the offline demo below to try the cache without an API key.

---

## Table of Contents

- [Gateway and smart routing](#gateway-and-smart-routing)
- [Why llm-cache-router](#why-llm-cache-router)
- [Scope and limitations](#scope-and-limitations)
- [Features](#features)
- [Installation](#installation)
- [Quickstart (offline, no API key)](#quickstart-offline-no-api-key)
- [Docker demo (OpenAI API key required)](#docker-demo-openai-api-key-required)
- [Interactive Playground (Colab)](#interactive-playground-colab)
- [Connect a real provider](#connect-a-real-provider)
- [Streaming](#streaming)
- [Cache Warmup](#cache-warmup)
- [Routing Strategies](#routing-strategies)
- [Cache Backends](#cache-backends)
- [Cache Invalidation, Versioning & Exact Match](#cache-invalidation-versioning--exact-match)
- [Multimodal Messages & Cache Keys](#multimodal-messages--cache-keys)
- [Budget and Cost Tracking](#budget-and-cost-tracking)
- [FastAPI Integration](#fastapi-integration)
- [Async Context Manager](#async-context-manager)
- [Supported Providers](#supported-providers)
- [Architecture](#architecture)
- [Development](#development)
- [Offline cache evaluation](#offline-cache-evaluation)
- [Cache failure policy and metrics](#cache-failure-policy-and-metrics)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why llm-cache-router

Add caching, routing, and usage accounting without running a separate proxy:

- **Reuse responses** — a cache hit avoids another provider call. Savings depend on query repetition, cache settings, model pricing, and acceptable answer reuse; this project does not provide a measured production savings benchmark.
- **Handle provider failures** — configure fallback chains across providers and models.
- **Track cost** — per-model estimates, daily/monthly budget accounting, and Prometheus metrics.

One async API. Six named providers plus OpenAI-compatible endpoints. Three cache backends.

## Scope and limitations

- The package is **beta**. Validate cache correctness, latency, and savings on your own workload before production use.
- Semantic similarity is not a correctness guarantee. The offline demo uses exact matching and a hash encoder; it does not demonstrate semantic understanding or benchmark savings.
- Budgets reserve an estimate before dispatch. Counters are local unless a shared SQLite path is configured. Retain provider-side limits for a hard cap.
- Use trusted embedding models. Explicit semantic mode requires the semantic extra and may download weights. Errors propagate if the encoder cannot load.

## Features

- **Semantic cache** — vector-similarity matching via `sentence-transformers`, not just exact string hashing. Optional `exact_match` mode, key versioning and manual invalidation for correctness-sensitive workloads.
- **Multimodal-aware cache keys** — images, audio, and video blocks are hashed into the query; cache is scoped per requested `model`.
- **Multi-provider routing** across OpenAI, Anthropic, Google Gemini, Ollama, MiniMax, Qwen (Dashscope) and any OpenAI-compatible endpoint (OpenRouter, vLLM, llama.cpp server, LiteLLM proxy, self-hosted inference).
- **Four routing strategies** — SMART, CHEAPEST_FIRST, FASTEST_FIRST and FALLBACK_CHAIN.
- **Pluggable cache backends**: in-memory (FAISS), Redis, Qdrant.
- **Streaming** — native async SSE streaming for every provider, transparent to the cache layer.
- **Cost tracker** with per-model pricing, daily/monthly budget limits and savings accounting.
- **Cache warmup** with controlled concurrency for pre-production pre-loading.
- **FastAPI middleware** + Prometheus metrics endpoint out of the box.
- **Typed** — Pydantic v2 models everywhere, fully typed public API.
- **Tested** — unit tests covering router, cache (incl. multimodal keys, model isolation, invalidation, key versioning), strategies, embeddings, providers, retry, warmup, HTTP middleware, and the offline demo.

> **0.7.0** adds [offline cache evaluation](#offline-cache-evaluation), [detailed metrics and cache failure handling](#cache-failure-policy-and-metrics). See the [changelog and migration notes](https://github.com/svalench/llm-cache-router/blob/main/CHANGELOG.md) for [smart routing and the OpenAI-compatible text gateway](#gateway-and-smart-routing).

## Installation

```bash
pip install llm-cache-router
```

Optional extras:

```bash
pip install "llm-cache-router[gateway]"   # Gateway server
pip install "llm-cache-router[semantic]"  # Sentence encoders and FAISS
pip install "llm-cache-router[redis]"     # Redis cache backend
pip install "llm-cache-router[qdrant]"    # Qdrant vector cache backend
pip install "llm-cache-router[fastapi]"   # FastAPI middleware + Prometheus
pip install "llm-cache-router[all]"       # everything above
pip install "llm-cache-router[dev]"       # tests, ruff, mypy
```

Requires **Python 3.11+**.

The core install uses Pydantic, HTTPX and NumPy. Install the semantic extra for local sentence embeddings and FAISS. Set exact_match explicitly to keep the same behavior across environments. When omitted, the SDK defaults to exact matching without sentence-transformers and semantic matching with it, or when the hash encoder is explicitly selected. Gateway YAML defaults to exact matching.

## Gateway and smart routing

Install `pip install "llm-cache-router[gateway]"`. Copy [gateway.example.yaml](https://github.com/svalench/llm-cache-router/blob/main/gateway.example.yaml) to `router.yaml`. Set `ROUTER_API_KEY` to a new random token for your client, and set `OPENAI_API_KEY` for the upstream provider. Keep both out of version control.

```bash
llm-cache-router serve --config router.yaml --port 8000
# Alternatively, run the bundled example with Docker Compose
docker compose -f compose.gateway.yaml up --build
```

The example sends billable requests on cache misses. The server binds to loopback by default. Put TLS, request-size limits and rate limits in front of any remotely accessible deployment.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["ROUTER_API_KEY"])
answer = client.chat.completions.create(
    model="auto", user="account-42",
    messages=[{"role": "user", "content": "Explain why caching helps."}],
)
print(answer.model, answer.choices[0].message.content)
```

- Public `GET /health`, authenticated `GET /v1/models` and `POST /v1/chat/completions`. Text chat only. Supports system, assistant and user messages, temperature, one token limit, SSE streaming and `stream_options.include_usage`. Unsupported parameters such as tools are rejected.
- Each YAML `keys` entry maps a tenant name to a unique bearer token. Use a distinct secret per tenant. `user` further partitions that tenant's cache. The caller controls this field, so authenticate users in your application and supply it server-side. Omitting it enables sharing inside the tenant. `Cache-Control: no-store` bypasses reads, writes and coalescing. `X-Cache` reports HIT or MISS.
- The Python SDK accepts keyword arguments `tenant_id`, `user_id` and `cache=False` on both `complete` and `stream`. Without IDs, all callers of that router share a cache. Identical concurrent calls share one provider request per router. Stream followers receive a single completed response. Cancelling the leader fails outstanding followers. The SDK retries transient stream failures only before output starts.
- Use `strategy="smart"` with `model="auto"`. List `smart_models` as provider/model keys in ascending capability order. If omitted, configuration order defines the tiers. `router.route(messages)` returns a local decision with `provider_model`, complexity (0–3) and reason. A fixed model bypasses scoring for selection. `invalidate_cache("auto")` invalidates every configured smart tier.
- `balanced` maps greetings, short requests, analysis and code/long context across the ordered tiers. `economy` lowers the score by one, `quality` uses the last tier and `privacy` limits dispatch to loopback Ollama or OpenAI-compatible endpoints and exact memory caching. Ensure your local inference service itself does not forward data. These are deterministic English/Russian heuristics. Measure quality and costs on your workload.

```python
from llm_cache_router import CacheConfig, LLMRouter

router = LLMRouter(
    providers={"ollama": {"models": ["small", "large"]}},
    strategy="smart", optimization="balanced",
    smart_models=["ollama/small", "ollama/large"],
    cache=CacheConfig(exact_match=True),
)
print(router.route([{"role": "user", "content": "Implement a parser"}]))
```

### Worker state and integrations

- Set `state_path` on the router or in YAML to a writable SQLite file on a local disk. Workers using the same file share UTC daily/monthly costs, reservations and FASTEST_FIRST latency averages. Lifetime totals and cache metrics remain local. Keep separate files for independent budgets. A killed worker can leave a conservative reservation until the UTC period resets. Use low-contention local storage. SQLite operations are synchronous.
- Pass an OpenTelemetry tracer via `tracer=trace.get_tracer("my-app")` from your installed OpenTelemetry SDK. Completion and upstream stream-read spans carry the selected model. No prompt text is attached.
- With Django ASGI, assign a worker-local router to `settings.LLM_ROUTER`, add `llm_cache_router.middleware.django.LLMRouterMiddleware` to `MIDDLEWARE`, then use `await request.llm_router.complete(...)` in async views. The host owns router shutdown.


## Quickstart (offline, no API key)

Use a checkout to run the demo from this branch, including changes not yet released to PyPI:

```bash
git clone https://github.com/svalench/llm-cache-router.git
cd llm-cache-router
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install .
llm-cache-router demo
```

After installation, the demo runs **without network requests, API keys, model downloads, Docker, Redis, or Qdrant**. It uses a fixed stub response, an in-memory cache, `embedding_model="hash"`, and `exact_match=True`. `FASTEST_FIRST` avoids the remote pricing refresh used by `CHEAPEST_FIRST`.

Expected output:

```json
{
  "mode": "offline stub / exact-match cache",
  "response": "This is a fixed demo response, not an LLM-generated answer.",
  "first_cache_hit": false,
  "second_cache_hit": true,
  "provider_calls": 1,
  "total_requests": 2,
  "cache_hits": 1,
  "total_cost_usd": 0.0
}
```

The second **identical** request reuses the first response. Each run starts with an empty cache. The zero cost is a property of this stub, not a savings estimate for real models. The demo is included in the installed package; `python -m llm_cache_router.demo` is an equivalent invocation. See [the demo implementation](llm_cache_router/demo.py) for a small custom-provider example.

## Docker demo (OpenAI API key required)

Full demo stack: **Redis + Qdrant + FastAPI** with semantic cache.
This separate example makes billable OpenAI calls on cache misses and may download embedding-model weights. It requires Docker Compose.

```bash
git clone https://github.com/svalench/llm-cache-router.git
cd llm-cache-router
cp .env.example .env
# Edit .env and set OPENAI_API_KEY before starting.
docker compose up --build
```

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is a semantic cache?"}'
```

Switch cache backend in `.env`: `CACHE_BACKEND=redis` (default) or `CACHE_BACKEND=qdrant`.

Details: [examples/demo/README.md](examples/demo/README.md).

## Interactive Playground (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/svalench/llm-cache-router/blob/main/notebooks/playground.ipynb)

Notebook: [notebooks/playground.ipynb](notebooks/playground.ipynb) — installation, caching, streaming, and `router.stats()` with the in-memory backend (no Redis/Qdrant required in Colab). It requires an OpenAI API key, can incur API charges, and may download embedding weights. Similar queries are not guaranteed cache hits.

## Connect a real provider

This example requires `OPENAI_API_KEY` in your environment and makes a billable request on a cache miss. Unlike the offline demo, it uses the default sentence-transformer encoder and may download weights.

```python
import asyncio
import os

from llm_cache_router import CacheConfig, LLMRouter


async def main() -> None:
    async with LLMRouter(
        providers={
            "openai": {
                "api_key": os.environ["OPENAI_API_KEY"],
                "models": ["gpt-4o-mini"],
            },
        },
        cache=CacheConfig(backend="memory", threshold=0.92, ttl=3600),
    ) as router:
        response = await router.complete(
            messages=[{"role": "user", "content": "What is a semantic cache?"}],
            model="gpt-4o-mini",
        )
        print(response.content)
        print(f"cache_hit={response.cache_hit}")
        print(f"total_cost_usd={router.stats().total_cost_usd:.6f}")


asyncio.run(main())
```

## Streaming

All providers (OpenAI, Anthropic, Gemini, Ollama, MiniMax, Qwen) support native SSE streaming. The cache layer is transparent: on a cache hit you receive a single final chunk, on a miss — a real streaming response that is also written to the cache once complete.

```python
async for chunk in router.stream(
    messages=[{"role": "user", "content": "Explain async/await in Python"}],
    model="gpt-4o-mini",
):
    print(chunk.delta, end="", flush=True)
    if chunk.is_final:
        print(f"\nprovider={chunk.provider_used} cost=${chunk.cost_usd:.6f}")
```

## Offline cache evaluation

Run the [bilingual example](https://github.com/svalench/llm-cache-router/tree/0.7.0/examples/cache-evaluation) from a checkout. The [example report](https://github.com/svalench/llm-cache-router/blob/0.7.0/examples/cache-evaluation/report.json) records results on a small synthetic dataset. It cannot predict production accuracy or costs.

```bash
llm-cache-router evaluate --input examples/cache-evaluation/faq.jsonl --exact-only
# For semantic runs, install the semantic extra and prefetch trusted weights once.
python -m pip install 'llm-cache-router[semantic]==0.7.0'
MODEL=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",allow_patterns=["*.json","model.safetensors","1_Pooling/config.json"]))')
llm-cache-router evaluate --input examples/cache-evaluation/faq.jsonl --encoder "$MODEL" --thresholds 0.85,0.90,0.92,0.95 --output report.json
```

The prefetch step needs network access. Evaluation uses only local weights, sends no requests to model providers and never connects to a production cache. The default encoder name is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Select the encoder you intend to deploy. The explicit `--encoder hash` mode only exercises the pipeline and cannot recommend a threshold.

Use one JSON object per line. Give each request a unique, non-sensitive ID. Requests in a group must be able to share the same answer within the same access context. Use distinct groups for hard negatives such as different roles, quantities and negated questions.

```json
{"id":"q1","group":"refund","split":"calibration","model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"How do I request a refund?"}],"tenant_id":"demo","input_tokens":24,"output_tokens":80}
```

- Required fields are `id`, `model` and a nonempty array of text `messages`. Rows without a `group` are counted separately and excluded. Explicit one-item groups can serve as negative examples. Optional fields include `tenant_id`, `user_id`, `temperature`, `max_tokens` and token counts. Use provider/model names for price lookup.
- Each split and threshold starts with a fresh memory cache. Requests run in file order with the same model, history, parameter and access boundaries as the router. Each miss simulates one upstream call and inserts its reference group if eligible. Missed opportunities count misses with an earlier stored answer from the same group and context.
- Precision means correct hits divided by hits, or null without hits. Lookup p50 and p95 measure local searches in milliseconds. Estimated savings include only correct hits and require known bundled prices and supplied token counts. Results include false-hit IDs, never messages or group names.
- Put independent cases in `validation`. The default split is `calibration`. Among thresholds with zero observed false hits on calibration, prefer the most correct hits, then the higher threshold. Report a candidate only if it improves over exact matching on both splits and has no validation errors. Review individual errors before deployment. Small samples can easily miss rare mistakes.

## Cache failure policy and metrics

```python
from llm_cache_router import CacheConfig
cache = CacheConfig(backend="redis", exact_match=True,
                    on_error="bypass", operation_timeout=1.0)
```

The default `on_error="raise"` propagates errors. The optional timeout in seconds applies separately to read and write operations, including retries. In bypass mode, transient transport failures on reads skip the cache for that request and still require budget approval. Write failures return the completed answer without calling the provider again. Authorization, configuration, accounting and cancellation errors propagate. Invalidation and clear operations stay strict.

The SDK field `cache_source` and the gateway header `X-Cache-Source` distinguish `provider`, `exact`, `semantic`, `coalesced`, `bypass` and `cache_error`. SSE headers describe the first chunk. A late write error appears on the final SDK chunk and in metrics. A cached reply carries the original usage counts and incurs zero additional provider cost.

| Existing field | New measurement |
| --- | --- |
| `cache_hits` includes shared in-flight responses | `exact_hits`, `semantic_hits`, `coalesced_requests` |
| `cache_misses` includes explicit bypass | `lookup_misses`, `cache_bypasses`, `cache_read_errors`, `cache_write_errors` |
| `cache_hit_rate` uses all requests | `lookup_hit_rate` uses completed lookups only |
| `provider_usage` counts accounted results | `provider_calls` counts dispatch attempts including built-in retries and fallback |
| `saved_cost_usd` aggregates reuse | `cache_saved_usd`, `coalesced_saved_usd`, `unknown_cost_requests` |

Read these via `router.stats()` or `router.metrics_snapshot()`. Prometheus metrics use the prefix `llm_router_` and counters have the suffix `_total`. Latency gauges `latency_p50_ms` and `latency_p95_ms` cover the last 2,048 successful calls in this process, including time spent consuming streams. The existing `X-Cache` and `cache_hit` remain compatible.

## Cache Warmup

Pre-load the cache with known queries before traffic hits production:

```python
from llm_cache_router.models import WarmupEntry

results = await router.warmup(
    entries=[
        WarmupEntry(
            messages=[{"role": "user", "content": "What is RAG?"}],
            model="gpt-4o-mini",
        ),
        WarmupEntry(
            messages=[{"role": "user", "content": "Explain vector databases"}],
            model="gpt-4o-mini",
        ),
    ],
    concurrency=5,
    skip_cached=True,
)
print(results)  # {"warmed": 2, "skipped": 0, "failed": 0}
```

## Routing Strategies

| Strategy | Description |
|---|---|
| SMART | Selects a configured tier locally from request complexity and operator policy. |
| `CHEAPEST_FIRST` | Compares input prices for the requested model across providers. |
| `FASTEST_FIRST` | Picks the provider with the lowest observed latency (EMA). Every tenth selection can sample an unmeasured alternative using the original request. |
| `FALLBACK_CHAIN` | Tries providers in order, falls back on error/timeout. |

```python
router = LLMRouter(
    providers={
        "openai":    {"api_key": "sk-...",     "models": ["gpt-4o"]},
        "anthropic": {"api_key": "sk-ant-...", "models": ["claude-3-5-sonnet"]},
    },
    strategy=RoutingStrategy.FALLBACK_CHAIN,
    fallback_chain=["openai/gpt-4o", "anthropic/claude-3-5-sonnet"],
)
```

## Cache Backends

### In-memory (FAISS)

Exact mode uses a bounded LRU dictionary. Semantic mode uses FAISS when installed or NumPy otherwise.

```python
cache=CacheConfig(backend="memory", threshold=0.92, ttl=3600, max_entries=10_000)
```

### Redis

Redis exact mode uses one direct GET per lookup. Semantic mode compares candidate vectors on the client. Set redis_candidate_k to bound the number of recently inserted candidates.

```python
cache=CacheConfig(
    backend="redis",
    redis_url="redis://localhost:6379/0",
    redis_namespace="llm_cache_router_prod",
    threshold=0.92,
    ttl=3600,
    max_entries=50_000,
    redis_command_timeout_sec=1.5,
    redis_retry_attempts=3,
    redis_retry_backoff_sec=0.2,
    redis_candidate_k=256,
)
```

### Qdrant

Native vector database for very large caches (millions of entries) and cross-service deployments.

```bash
pip install "llm-cache-router[qdrant]"
```

```python
cache=CacheConfig(
    backend="qdrant",
    qdrant_url="http://localhost:6333",
    qdrant_api_key=None,           # optional for Qdrant Cloud
    qdrant_collection="llm_cache",
    threshold=0.92,
    ttl=3600,
    max_entries=100_000,
)
```

## Cache Invalidation, Versioning & Exact Match

A semantic cache returns answers for *similar* queries — which also means it can serve stale or simply wrong answers. Three tools keep this under control:

### Choosing a safe threshold

The default `threshold=0.92` is deliberately strict, but cosine similarity cannot fully distinguish «how do I reset my password?» from «how do I reset my **admin** password?». If false positives are expensive in your domain:

- raise the threshold (0.95+), or
- enable `exact_match=True` — the cache then requires identical extracted query text within the requested model/key-version scope (not byte-identical raw message objects), or
- treat the cache as an advisory layer and validate downstream.

### Manual invalidation

```python
# Drop cached entries for one model (e.g. after a prompt/model update)
removed = await router.invalidate_cache(model="gpt-4o-mini")

# Drop everything
removed = await router.invalidate_cache()

# Full clear (all models, all key versions)
await router.clear_cache()
```

### Key versioning

Deployed a new system prompt? Bump `key_version` instead of flushing: old entries become invisible immediately and age out via TTL, while the new version starts with a clean slate.

```python
from llm_cache_router.models import CacheConfig

cache = CacheConfig(key_version="2026-09-04-prompt-v2")
```

Works identically across memory, Redis and Qdrant backends.

## Multimodal Messages & Cache Keys

Messages follow the OpenAI-compatible shape: `content` can be a **string** or a **list of blocks** (`text`, `image_url`, Anthropic `image`, audio, video). The router passes your requested `model` into the cache layer so different models never share a hit for the same text.

```python
from llm_cache_router.models import Message, WarmupEntry

messages: list[Message] = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this image?"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,..."},
            },
        ],
    }
]

response = await router.complete(messages=messages, model="gpt-4o-mini")
# Second call with the same text + same image → cache_hit=True
# Same text but a different image → cache miss
# Same messages but model="gpt-4o" → cache miss (different model scope)
```

Warmup supports the same multimodal payloads:

```python
WarmupEntry(
    messages=messages,
    model="gpt-4o-mini",
)
```

Binary media is stored in the cache key as a short `sha256` fingerprint, not the full base64 payload.

## Budget and Cost Tracking

Before each provider call, budgeted routers reserve an estimate based on serialized prompt bytes plus overhead and the output limit (default 1,024 tokens with budgets). Concurrent reservations count against both limits. An unknown price or insufficient balance raises BudgetExceededError before dispatch. Actual usage is reconciled on completion. Missing usage may be estimated, actual overages can still raise after dispatch, and interrupted requests can incur unreported charges.

Costs and savings are estimates. Without budgets, unknown prices contribute zero with cost_known=False. The bundled MiniMax-M2.5 estimate uses [reference rates](https://vercel.com/ai-gateway/models/minimax/minimax-m2.5). Verify provider-specific rates independently.

```python
router = LLMRouter(
    providers={...},
    budget={"daily_usd": 5.0, "monthly_usd": 50.0},
)

stats = router.stats()
print(stats.total_cost_usd)           # total spent since start
print(stats.saved_cost_usd)           # saved via cache hits
print(stats.daily_spend_usd)
print(stats.budget_remaining_usd)     # None if no limit is set
print(stats.cache_hit_rate)           # 0.0–1.0
```

## FastAPI Integration

```bash
pip install "llm-cache-router[fastapi]"
```

```python
from fastapi import FastAPI
from llm_cache_router.middleware.fastapi import (
    add_http_metrics_middleware,
    mount_metrics_endpoint,
)

app = FastAPI()
add_http_metrics_middleware(app=app)
mount_metrics_endpoint(app=app, router=router, path="/metrics")
```

Exposed Prometheus metrics:

- `llm_router_http_requests_total{method,path,status}`
- `llm_router_http_request_duration_seconds_*` (histogram)
- `llm_router_cache_hits_total`, `llm_router_cache_misses_total`
- `llm_router_cost_usd_total`, `llm_router_saved_cost_usd_total`

## Async Context Manager

```python
async with LLMRouter(providers={...}) as router:
    response = await router.complete(messages=[...], model="gpt-4o-mini")
# close() is called automatically — closes provider clients and cache connections
```

## Supported Providers

| Provider | Streaming | Notes |
|---|---|---|
| OpenAI | yes | `gpt-4o`, `gpt-4o-mini`, `o1-*`, etc. |
| OpenAI-compatible | yes | Any endpoint speaking the OpenAI Chat Completions protocol: OpenRouter, vLLM, llama.cpp server, LiteLLM proxy, self-hosted inference |
| Anthropic | yes | Claude 3.5 Sonnet/Haiku, Opus |
| Google Gemini | yes | 1.5 Flash, 1.5 Pro |
| Ollama | yes | Any locally-served model |
| MiniMax | yes | `MiniMax-Text-01` and others |
| Qwen (Dashscope) | yes | `qwen-plus`, `qwen-max`, etc. |

Any OpenAI-compatible endpoint works with a single provider entry — `base_url` is required, `api_key` is optional (local servers often run without one):

```python
router = LLMRouter(
    providers={
        "openai_compatible": {
            "base_url": "http://localhost:8000/v1",  # vLLM / llama.cpp / LiteLLM proxy
            "api_key": "optional",                   # omit for keyless local servers
            "models": ["qwen2.5-32b-instruct"],
        }
    }
)
```

Adding a new provider = subclass `LLMProvider`, then call `register_provider("name", YourProvider)`. See `llm_cache_router/providers/base.py` and the [offline demo](llm_cache_router/demo.py).

## Architecture

```text
llm_cache_router/
  cache/          # memory (FAISS) / redis / qdrant backends
  providers/      # openai, anthropic, gemini, ollama, minimax, qwen
  strategies/     # cheapest, fastest, fallback
  embeddings/     # SentenceEncoder, HashingEncoder
  cost/           # CostTracker with daily/monthly budgets
  middleware/     # FastAPI middleware
  observability/  # Prometheus metrics
  models.py       # Pydantic models (Message, LLMResponse, CacheEntry, ...)
  router.py       # LLMRouter — public entrypoint
  retry.py        # RetryConfig + exponential backoff
  warmup.py       # async warmup helper
```

## Development

```bash
git clone https://github.com/svalench/llm-cache-router.git
cd llm-cache-router

# using uv (recommended)
uv sync --all-extras
uv run pytest

# or plain pip
pip install -e ".[all,dev]"
pytest
```

Code quality is enforced in CI via:

- `ruff check` (lint) and `ruff format --check` (style)
- `mypy --ignore-missing-imports` (type check)
- `pytest` on Python 3.11, 3.12, 3.13 with coverage
- sdist/wheel builds, `twine check --strict`, and an installed-wheel offline smoke check

Tests use fake providers/clients and block outbound connections. They do not validate live provider APIs, semantic-model quality, or real Redis/Qdrant services. For a smaller test setup without PyTorch/model dependencies, see [CONTRIBUTING.md](CONTRIBUTING.md#lightweight-offline-unit-tests).

For an installed-wheel integration run, install the gateway and redis extras plus the OpenAI SDK. With redis-server on PATH, run `python -I tests/smoke_gateway.py`. It starts temporary loopback services and uses a synthetic upstream.

## Roadmap

- **v1.0** — LLM-verified cache hits (cheap re-check of semantic matches on a mini model); pluggable pricing providers.

## Contributing

Pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide. Quick version:

1. Open an issue first for anything larger than a small bug fix.
2. Add tests for new behaviour.
3. Run `ruff check`, `ruff format`, `mypy` and `pytest` before pushing.

## License

MIT — see [LICENSE](LICENSE) for details.

---

## 🇷🇺 Краткое описание (Russian)

**llm-cache-router** — Python-библиотека в статусе beta для семантического кэширования LLM-запросов, мульти-провайдер роутинга и учёта стоимости. Кэш позволяет повторно использовать ответы без вызова провайдера; экономия зависит от нагрузки и настроек, подтверждённого production-бенчмарка здесь нет. Поддерживаются OpenAI, Anthropic, Gemini, Ollama, MiniMax, Qwen и OpenAI-compatible endpoints, три бэкенда кэша (in-memory / Redis / Qdrant), инвалидация и версионирование ключей, точное совпадение, стриминг и FastAPI-middleware с Prometheus-метриками. Бюджет резервируется до запроса. Для общих счётчиков на одном сервере доступен SQLite.

В **v0.7.0** добавлены локальная оценка кэша на размеченных запросах, раздельные метрики и настраиваемая обработка сбоев хранилища.

**Установка:**

```bash
pip install llm-cache-router

# с дополнительными бэкендами
pip install "llm-cache-router[redis]"
pip install "llm-cache-router[qdrant]"
pip install "llm-cache-router[fastapi]"
pip install "llm-cache-router[all]"
```

Требуется **Python 3.11+**. Полная документация и примеры — выше (на английском).

**Демо без API-ключа** — после установки запустите llm-cache-router demo. Для векторного поиска установите llm-cache-router[semantic].
