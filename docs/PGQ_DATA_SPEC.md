# PGQ Data Structures — Formal Specification

**Status:** Spec-ready — implementation not yet written to this contract.
**Owner:** infra (execution) lane.
**Scope:** `domain/infrastructure/_internal/pugqeep/` — `Task`, `TaskQueue`, `EngineConfig`, and the persistence round-trip.

This is the working contract for the next engineer: what the objects *are*, what invariants they hold, how state persists, and what must be true when it lands. Anything not stated here is undefined.

---

## 1. Purpose

Define a single, versioned data model for queued work and engine configuration so that:

1. A `Task` can be serialized and restored without loss.
2. `TaskQueue` ordering is deterministic and re-derivable from persisted state.
3. `EngineConfig` is a stable, extensible configuration surface.

## 2. Definitions

- **Task** — an immutable-in-shape unit of work with mutable lifecycle fields.
- **Queue** — the coordinator that holds tasks, dispatches, and tracks state.
- **Persistence** — the serialized form used by `save`/`load`.
- **Round-trip** — `load(save(x)) == x` for the persisted subset.

## 3. Data model

### 3.1 `Task`

| Field | Type | Default | Required in payload |
|---|---|---|---|
| `id` | `str` | `uuid4().hex[:12]` | yes |
| `name` | `str` | `""` | yes |
| `data` | `Any` | `None` | yes (opaque) |
| `status` | `TaskStatus` | `PENDING` | yes |
| `priority` | `TaskPriority` | `NORMAL` | yes |
| `tree_id` | `str \| None` | `None` | yes |
| `result` | `Any` | `None` | yes |
| `error` | `str \| None` | `None` | yes |
| `created_at` | `float` | `time.time()` | yes |
| `started_at` | `float \| None` | `None` | yes |
| `completed_at` | `float \| None` | `None` | yes |
| `retries` | `int` | `0` | yes |
| `max_retries` | `int` | `3` | yes |
| `metadata` | `dict[str, Any]` | `{}` | yes |

**Not persisted:** `_done_event` (`threading.Event`). Internal sync signal only.

### 3.2 Enumerations

- `TaskStatus`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED` (string values).
- `TaskPriority`: `LOW=0`, `NORMAL=1`, `HIGH=2`, `URGENT=3`. Higher wins for queue order.

### 3.3 `TaskQueue` fields

`name: str`, `_storage_dir: Path | None`, `_max_size: int` (default 10000), `_tasks: dict[str, Task]`, `_pending: list[str]`, `_running: dict[str, Task]`, `_completed: list[str]`, `_handlers: dict[str, Callable]`, `_paused: bool`, `_callbacks: list[Callable]`, `_worker_queue: Any | None`, `_num_workers: int`.

### 3.4 `EngineConfig`

`name: str` (`"main"`), `max_trees: int` (16), `tree_workers: int` (4), `max_stems: int` (8), `queue_size: int` (128), `poll_interval: float` (0.1), `subprocess: SubprocessConfig`, `restart: RestartPolicy`, `monitor: MonitorConfig`, `retention_limit: int` (`DEFAULT_RETENTION_LIMIT`).

`retention_limit` bounds retained *done processes* before eviction; live processes are never evicted; a dep referenced by a pending dependent is an anchor (0 = evict on report).

## 4. Lifecycle (invariants)

1. `PENDING → RUNNING` on `next()`; `next()` pops the highest-priority, oldest id from `_pending` and skips non-`PENDING`.
2. `RUNNING → COMPLETED` on `complete()`; `RUNNING → FAILED` on `fail()`; both set `completed_at` and fire callbacks. No-op if id not in `_running`.
3. `COMPLETED` and `FAILED` are terminal for this queue (no automatic retry loop in this queue).
4. `submit()` rejects when `len(_tasks) >= _max_size`.
5. `_pending` contains only ids whose task is `PENDING`.

### 4.1 Ordering

`_pending` is ordered by `(-priority.value, created_at)` ascending (highest priority, then oldest). Any read that changes relative order must re-sort via `_sort_pending()`.

## 5. Persistence

**Format** (`{name}.tasks.json`):

```json
{
  "name": "…",
  "tasks": [ { …Task.to_dict()… } ],
  "pending": ["<id>", …]
}
```

Rules:
- `save(path=None)` writes `_storage_dir/{name}.tasks.json`; `load(path)` rebuilds `_tasks` and `_pending`.
- `_running` and `_completed` are **not** persisted (see §6).
- The payload MUST round-trip: `load(save(TaskQueue))` preserves all `Task` fields except `_done_event`.

## 6. Known gaps (specced, tracked for the implementation)

1. **Priority not re-sorted on `load`** — restore must call `_sort_pending()` after reading `_pending` so persisted order is re-derived, not trusted.
2. **`_completed` unbounded** — needs a retention policy or accept unbounded (documented as a risk).
3. **Non-atomic, whole-state rewrite** — persist via temp file + `os.replace`; state is rewritten on every change, so crash window exists (mitigated by atomic replace).
4. **`_running` not persisted** — on load, in-flight tasks are dropped from `_pending`; decide: requeue them as `PENDING` on load (recommended) or explicit loss.

## 7. Acceptance criteria

- Round-trip test: for a populated queue, `load(save(q))` equals `q` on all persisted fields, with `_pending` order matching `_sort_pending()`.
- Priority test: submitting URGENT/NORMAL/LOW in that order yields extraction URGENT, HIGH, NORMAL, LOW.
- Capacity test: submit beyond `_max_size` raises.
- Non-`_running` complete/fail is a no-op (returns `None`).
- Atomicity test: simulate write failure, verify prior file intact (or documented fallback).
- `_running` recovery test: with gap-4 chosen, after load a `RUNNING` task is requeued as `PENDING` (or explicitly dropped and asserted).

## 8. Implementation notes for the next engineer

- Keep `Task` a dataclass; do not add persisted fields without a version bump in this doc.
- Reuse `to_dict`/`from_dict` as the single serializer; do not add a second shape.
- Centralize persistence in one `_persist` path; add atomic write there.
- Prefer deriving ordering from `_pending` ids via `_sort_pending()` rather than trusting file order.
- Add tests to the qeep task_queue suite; run `scripts/run_affected.sh` for touched paths.

## 9. Open questions

- Should `_running` recovery requeue or drop? (recommend requeue)
- Should `_completed` be capped? (recommend cap = `retention_limit` for symmetry)
- Payload versioning: add `version` field for future migrations? (recommend yes)
