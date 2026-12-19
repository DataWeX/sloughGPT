# SloughGPT API & SDK Documentation

Reference for the HTTP API served by `apps/api/server` and the SDKs that call it.
The SDK surface is **real** — every method maps to a live backend endpoint. There
are no simulated, in-memory, or local-only API methods.

## Overview

SloughGPT exposes one HTTP surface that both client shells (web `apps/web`,
mobile `apps/mobile`) boot against in the same environment. Core logic lives in
`domain/`; routers are a thin read-model over it.

**One transport agreement for everything.** All API traffic goes through the
`http-client.ts` family (`apiGet`/`apiPost`/…/`streamSSE`) on web and
`api-client.ts` on mobile. No raw `fetch` in app code (sole exception:
`planner-proxy.ts`).

**State has one writer.** Process state is owned by process singletons
(`ServerState`, `LifecycleManager`, `TrainingExecutor`, `OutputBuffer`,
`EventBus`, `ResourceManager`, kv/session managers — all via `get_*()` accessors,
lock-guarded, lazy). Clients subscribe/read via endpoints; they do not write
state.

**Versioned, not forked.** Core-stable endpoints below are the depend-on set for
both shells. Features land on the web with a feature matrix entry; app parity is a
tracked diff, not a second implementation.

---

## Response Envelope

Two sanctioned response styles; both enforced by
`tests/contract/test_api_envelope.py`.

### 1. Envelope (default)

Most endpoints wrap responses via `success_response()`:

```json
{ "status": "success", "data": { ... } }
```

List-returning enveloped endpoints put the array inside `data`
(e.g. `/registry/models` → `data: { "models": [...], "count": N }`).

### 2. Typed

A route registered with `response_model=X` returns the bare typed payload —
`GET /knowledge` → `list[KnowledgeItemOut]`, `POST /shell/exec` →
`ShellExecResponse`, `POST /inference/generate` → `InferResponse`. The type is
the contract (declared in OpenAPI).

SDK client methods unwrap the envelope automatically: enveloped responses unwrap
to `data`, typed responses pass through unchanged. An endpoint must not mix the
two styles.

---

## Shared Core Contract

### Rules

1. **Translate at the edge, never in the core.** A shell may _shape_ responses
   (trim fields, paginate, re-envelope into its own DTO). It must never reach
   past the endpoint layer into `domain/` singletons.
2. **One transport agreement.** All API traffic goes through the SDK/http-client
   family. No raw `fetch` in app code.
3. **State has one writer.** Process state is owned by singletons via
   `get_*()` accessors. Clients read via endpoints; they do not write state.
4. **Versioned, not forked.** Core-stable endpoints are the depend-on set for
   both shells; app parity is a tracked diff.

### Core-stable endpoints (both shells depend on these)

| Group | Endpoints | Purpose |
|-------|-----------|---------|
| Health | `/health`, `/health/live`, `/health/ready`, `/health/detailed`, `/health/summary`, `/health/stream`, `/health/startup-progress`, `/health/services` | Liveness/readiness, phase progress; `summary` and `stream` carry the unified stack `state` object |
| System state | `/system/metrics`, `/system/info`, `/system/disk`, `/system/lifecycle`, `/system/inference-pool` | Server state read-model |
| Streaming | `/system/stream` (SSE output), `/chat` (SSE chat), `/errors/stream`, `/training/stream` | Live state + generation |
| Feeds | `/training/feed`, `/training/feeds`, `/training/live-stream` (SSE) | Live training corpus + arrival stream |
| Executor | `/system/executor`, `/system/executor/{job_id}`, `/result`, `/purge`, `/cancel` | Training job pool |
| Core flows | `/chat`, `/inference/*`, `/models/*`, `/session/*`, `/knowledge`, `/memory`, `/settings/*` | Feature surface shared by both shells |

The complete server-side route list (607 routes across 58 routers) is in
[`docs/routers.md`](routers.md).

---

## Unified stack state (`StateCapture`)

`domain/infrastructure/_internal/state_capture.py` owns **one unified `State` object**
that captures a point-in-time snapshot of every stack surface into a single frozen
dataclass.

`StateCapture` is a singleton with a ring buffer (max 50 snapshots):

| Method | What it does |
|--------|-------------|
| `capture(run_mole=False)` | One-off `State` snapshot; `run_mole=False` skips the Mole probe sweep so health polls never trigger a network probe |
| `record()` | Capture + append to ring buffer |
| `snapshots(limit=10)` | Recent history, oldest first |
| `latest()` | Newest snapshot, or `None` if never recorded |

Each of the 12 data surfaces degrades independently to `{}` if its source is
unavailable — one dead surface never breaks capture. Capture is **read-only by
construction**: it observes and records, never mutates the stack.

The 12 surfaces:

| Surface | What it captures |
|---------|-----------------|
| `server` | Model (loaded, type, provider, checkpoint, soul engine, gen config, torch, training_active), inference (counts, tok/s, latency, errors, uptime), health (score, status, diagnoses) |
| `training` | TrainingState running flag + config (vocab_size, n_layer, n_head, block_size, device, epochs, max_steps) |
| `turbo` | Turbo training dict (status, job_id, progress, loss, learning_rate, ETA) |
| `metacognitive` | Cognitive state snapshot (attention, load, working memory, speed, error rate, confidence) |
| `soul` | Quantum/cognitive engine persisted snapshot (key, schema version) |
| `shell` | History, aliases, env, last session, first_run |
| `kv_cache` | Per-layer paged storage, session count |
| `qualia` | Valence, arousal, dominance, novelty, coherence, beauty |
| `config` | AppConfig dump (model + server sections) |
| `entity_repos` | Knowledge fact count, topics, feed count |
| `sequence` | Training sequence phase, results, running flag |
| `system` | Mole system-probe findings (thermal/load/uptime, severities, scores) |

Access via the `domain.infrastructure` facade:

```python
from domain.infrastructure import get_state_capture

capture = get_state_capture()
state = capture.capture(run_mole=False)   # one-off snapshot, no Mole sweep
capture.record()                          # capture + append to ring buffer
states = capture.snapshots(limit=10)      # recent history, oldest first
```

The `State` object is exposed to clients through:

- **`GET /health/summary`** — includes `"state": <full State dict>` alongside score,
  status, and diagnoses. Additive and degradable: a capture failure never breaks the
  summary.
- **`GET /health/stream`** (SSE) — each snapshot envelope includes `"state"`. Built by
  `_build_health_snapshot` in `routers/health.py`.

Self-training (`scripts/self_train.py`) consumes the same `StateCapture`: it records a
snapshot, reads `snapshots(limit=10)` (deduped by `ts`), and converts each surface into
`(state_description → assessment)` training pairs, merged with Mole finding pairs,
written to `data/feedback.jsonl`, then `SloughGPTTrainer(data_path="experience")`.
One loop, no fourth loop — infra owns capture; training is only a consumer.

---

## Error objects and types

The API has a unified error taxonomy in
`domain/infrastructure/_internal/errors.py`. Every error is an `AppError` subclass:

| Attribute | Meaning |
|-----------|---------|
| `code` | Machine-readable `E_UPPER_CASE` identifier (e.g. `E_MODEL_OOM`) |
| `message` | Developer-facing detail (never shown to users) |
| `user_message` | End-user friendly string |
| `recoverable` | Whether the operation can be retried |
| `http_status` | HTTP status code for the response |
| `details` | Debug payload (stripped in production responses) |
| `cause` | Original exception for chaining |
| `source` | Where the error originated (e.g. `"router.chat"`) |

`ErrorCode` is a `StrEnum` with ~40 canonical codes
(`E_INTERNAL`, `E_NOT_FOUND`, `E_AUTH_MISSING`, `E_MODEL_OOM`, `E_RATE_LIMITED`,
`E_TIMEOUT`, etc.). `ERROR_REGISTRY` maps each code to
`(class_name, http_status, recoverable, default_user_message)`.

Common subclasses:

| Class | Code | Status | Recoverable | User message |
|-------|------|--------|-------------|--------------|
| `AppError` | `E_INTERNAL` | 500 | No | Something went wrong. |
| `ModelError` | `E_MODEL_ERROR` | 503 | No | Model encountered an error. |
| `ModelOOMError` | `E_MODEL_OOM` | 503 | Yes | Model ran out of memory. |
| `ModelTimeoutError` | `E_MODEL_TIMEOUT` | 503 | Yes | Model timed out. |
| `ValidationError` | `E_BAD_REQUEST` | 400 | No | Invalid request. |
| `NotFoundError` | `E_NOT_FOUND` | 404 | No | The requested resource was not found. |
| `AuthError` | `E_AUTH_MISSING` | 401 | No | Authentication failed. |
| `ConflictError` | `E_CONFLICT` | 409 | Yes | Resource is busy or conflicting. |
| `TimeoutAppError` | `E_TIMEOUT` | 408 | Yes | The request timed out. |
| `RecoverableError` | `E_RECOVERABLE` | 503 | Yes | A temporary error occurred. Please try again. |
| `PromptTooLongError` | `E_PROMPT_TOO_LONG` | 413 | Yes | Prompt is too long for the configured prefill limit. |
| `ResourceExhaustedError` | `E_RATE_LIMITED` | 429 | Yes | Too many requests. Please slow down. |
| `FatalError` | `E_FATAL` | 500 | No | A critical error occurred. Please restart the server. |
| `ConfigError` | `E_CONFIG` | 500 | No | Server configuration error. |
| `TaskError` | `E_TASK_ERROR` | 500 | Yes | A background task failed. |
| `NotImplementedAppError` | `E_NOT_IMPLEMENTED` | 501 | No | This feature is not yet implemented. |

HTTP error responses use `error_response()` from `schemas.common` — the single
source of truth for error body shape:

```json
{
  "error": "human-readable message",
  "code": "E_NOT_FOUND",
  "details": { ... },
  "correlation_id": "..."
}
```

This is **flat** — not wrapped in the `status`/`data` success envelope.
`raise_error()` raises by code; `classify_and_raise()` classifies raw Python
exceptions into the best matching `AppError` subclass. `to_sse()` produces an
SSE-compatible dict without stack traces or details.

Error taxonomy (core-stable): `E_INFRA_STARTUP` (503), `E_NOT_FOUND` (404),
`E_DOMAIN` (422/400), `E_AUTH` (401/403).

---

## SSE frame schema

Every SSE endpoint (`/chat`, `/system/stream`, `*/stream`) yields frames as
lines `data: {json}` with no `event:` name, framed per the SSE envelope:

```json
{ "stream": "...", "phase": "token|thinking|MEMORY|TOOL|CONTROL|status|error|...", "status": "...", "data": {...} }
```

`streamSSE` reconnects on last event id; `status: "error"` frames are terminal.

---

## Python SDK (`packages/sdk-py`)

| Class | Methods | Notes |
|-------|---------|-------|
| `SloughGPTClient` | 84 | Sync client (`requests`-based) |
| `AsyncSloughGPTClient` | 27 | Async mirror (`httpx`) |
| `Benchmark` / `SimpleTracker` | — | Local benchmarking / metric tracking |
| `InMemoryCache` | — | TTL cache |

Sync client method groups:

- **Health & system** — `health`, `liveness`, `readiness`, `detailed_health`, `info`, `get_system_metrics`, `get_system_info`, `get_system_disk`, `metrics`, `metrics_prometheus`
- **Generation** — `generate`, `generate_stream`, `chat`, `chat_stream`, `quick_generate`, `quick_chat`
- **Models** — `list_models`, `load_model`, `unload_model`, `get_current_model`, `list_hf_models`
- **Sessions** — `create_session`, `list_sessions`, `get_session`, `delete_session`, `save_session_context`, `get_session_messages`
- **Souls** — `list_souls`, `get_current_soul`, `switch_soul`
- **Knowledge** — `list_knowledge`, `add_knowledge`, `delete_knowledge`, `search_knowledge`, `get_knowledge_stats`, `get_knowledge_topics`, `ingest_knowledge_url`
- **Tokenizer** — `get_tokenizer_stats`, `tokenize`, `train_tokenizer`
- **Personality / companion** — `get_personalities`, `set_personality`, `get_companion_prompt`, `list_companion_presets`
- **Datasets** — `list_datasets`, `get_dataset`, `get_dataset_stats`, `import_dataset_local`, `import_dataset_github`, `import_dataset_url`
- **Training** — `start_training`, `get_training_status`, `list_training_jobs`, `delete_training_job`, `stop_training`, `pause_training`, `resume_training`, `get_training_recovery_stats`, `abandon_recovery`
- **Auto-train** — `start_auto_train`, `stop_auto_train`, `get_auto_train_status`, `list_auto_train_checkpoints`, `delete_auto_train_checkpoint`, `load_auto_train_checkpoint`
- **Feedback & workflow** — `record_feedback`, `get_feedback_stats`, `get_workflow_status`
- **Experiments** — `create_experiment`, `list_experiments`, `get_experiment`, `log_metric`, `log_param`
- **Rate limit** — `get_rate_limit_status`, `check_rate_limit`
- **Security** — `get_audit_log`, `get_security_keys`
- **Security history** — `/security/audit?history=true` cursor pagination
- **Model registry** — `list_registry_models`, `get_registry_model`, `get_registry_best`, `get_registry_stats`
- **Benchmark** — `run_benchmark`, `get_benchmark_metrics`, `get_benchmark_stats`

### Async client

Covers the same surface for the core flows: health, generation, chat, models,
souls, knowledge, metrics, workflow, feedback, training, experiments, tokenizer,
auto-train checkpoints, security keys, and the model registry.

---

## TypeScript SDK (`packages/sdk-ts/typescript-sdk`)

`SloughGPTClient` — 82 async methods mirroring the Python sync client, including
`generateStream`/`chatStream` (SSE), `getSecurityKeys`, and the four registry
methods (`listRegistryModels`, `getRegistryModel`, `getRegistryBest`,
`getRegistryStats`). Primary target for the React Native app (`apps/mobile`).
Also exports `useSloughGPT` (React hook) and an `index.ts` barrel.

---

## CLI (`sloughgpt-cli`)

```
sloughgpt-cli health | info | generate | chat | models | datasets | metrics | registry
registry actions: list | info <id> | best | stats
```

Registry commands proxy the live server registry (`GET /registry/*`); there is no
client-side registry state.

---

## Endpoint Coverage

| Router | Covered by SDK |
|--------|---------------|
| Health (`/health`, `/health/detailed`, `/health/summary`, `/health/stream`) | ✅ |
| Inference (`/inference/generate`, `/inference/generate/stream`, `/chat`) | ✅ |
| Models (`/models`) | ✅ |
| Souls (`/souls`) | ✅ |
| Knowledge (`/knowledge`) | ✅ |
| Tokenizer (`/tokenizer`) | ✅ |
| Token tree (`/token-tree/*`) | ✅ |
| System (`/system/*`) | ✅ |
| Datasets (`/datasets`) | ✅ |
| Training (`/training/*`) | ✅ |
| Feedback / workflow (`/feedback/*`, `/workflow/status`) | ✅ |
| Experiments (`/experiments`) | ✅ |
| Rate limit (`/rate-limit/*`) | ✅ |
| Security (`/security/audit`, `/security/keys`) | ✅ |
| Security history | ✅ |
| Audit instrumentation | ✅ |
| Registry (`/registry/*`) | ✅ |
| Benchmark (`/benchmark/*`) | ✅ |
| Companion (`/companion/*`) | ✅ |
| VM console (`/vm/run`, `/vm/builtins`, `/vm/info`, `/vm/training/jobs/{id}`) | Backend-only — see [`docs/VM_CONSOLE.md`](VM_CONSOLE.md) |
| Other routers (multimodal, agents, shell, LORA eval, user adapters, system executor, etc.) | Backend-only — call via HTTP client or `apps/web` controllers |

### Deleted fake modules

`billing.py`, `webhooks.py`, `dashboard.py`, `auth.py`, and `registry.py` were
removed from the Python SDK. They were local in-memory implementations with **no
backend endpoints**. Any SaaS-style features live server-side only
(`apps/api/server/routers/`). `websocket.py` remains (targets `/ws/generate`).

---

## References

- [`docs/routers.md`](routers.md) — backend router/endpoint reference
- `packages/sdk-py/sloughgpt_sdk/README.md` — Python SDK usage guide
- `packages/sdk-ts/typescript-sdk/README.md` — TypeScript SDK usage guide
- [`AGENTS.md`](../AGENTS.md) — architecture, conventions, and repo map
