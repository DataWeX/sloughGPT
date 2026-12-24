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

**Constructor:** `TaskQueue(name, storage_dir, max_size=10000, retention_limit=None)`. `retention_limit` caps `_completed` ids (oldest evicted first); `None` = no cap.

### 3.2 Enumerations

- `TaskStatus`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED` (string values).
- `TaskPriority`: `LOW=0`, `NORMAL=1`, `HIGH=2`, `URGENT=3`. Higher wins for queue order.

### 3.3 `TaskQueue` fields

`name: str`, `_storage_dir: Path | None`, `_max_size: int` (default 10000), `_retention_limit: int | None` (caps `_completed`; `None` = no cap), `_tasks: dict[str, Task]`, `_pending: list[str]`, `_running: dict[str, Task]`, `_completed: list[str]`, `_handlers: dict[str, Callable]`, `_paused: bool`, `_callbacks: list[Callable]`, `_worker_queue: Any | None` (optional `ProducerConsumerQueue[Task]`), `_num_workers: int`.

**Worker pool (optional):** `start_workers(num_workers, max_queue)` starts `ProducerConsumerQueue[Task]` consumers with handler `_execute_task`; `_pending` is the single source of truth and a background drainer moves `_pending` → worker queue (non-blocking `put_nowait`, peeks under a short lock, pops only on successful put) so overflowed tasks are never stranded. `_execute_task` transitions state under the lock and runs the handler OUTSIDE the lock so CPU-bound work doesn't serialize the pool. `stop_workers` drains, joins the drainer, and flushes. When no workers are running, tasks wait in `_pending` for manual `next()`.

**Persistence (debounced):** canonical state (`_tasks`/`_pending`/`_completed`) lives in memory; `_persist()` only marks `_dirty` and (re)starts a background flusher that writes every `SLO_PGQ_FLUSH_INTERVAL` (default 2s) via `_write_snapshot` → `_atomic_write` (temp + `os.replace`, unique tmp per write). Explicit `save()` and `flush_now()` are synchronous durability points; `stop_workers` flushes final state. Because `_persist` no longer writes on every mutation, a per-submit disk I/O storm is avoided under load.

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
- Payload includes `"version": 1` (format version). `load()` reads it and warns if it exceeds the supported version; missing version defaults to 0 (legacy).
- `_running` and `_completed` are **not** persisted (see §6).
- The payload MUST round-trip: `load(save(TaskQueue))` preserves all `Task` fields except `_done_event`.

## 6. Known gaps (specced, tracked for the implementation)

All four gaps below were fixed in this revision; they remain here as the historical record and as invariants the acceptance tests guard.

1. **Priority re-sorted on `load`** — fixed: `load()` calls `_sort_pending()` after reading `_pending`, so order is derived from live tasks, not trusted file order.
2. **`_completed` retention** — fixed: `retention_limit` caps `_completed`, evicting oldest first; `None` disables.
3. **Atomic persistence** — fixed: writes go to a temp sibling then `os.replace`, so a crash mid-write cannot truncate the state file.
4. **`_running` recovery** — fixed: on `load()`, tasks left in `RUNNING` are requeued as `PENDING` (cleared `started_at`) so a crash cannot silently drop work.

Residual risk (accepted, no config): `_completed` list still holds ids only, so evicted ids are gone from memory and not persisted in the payload; a full queue can still be large (`_tasks` unbounded by task count beyond `max_size`). If these ever matter, add a per-task timestamp field and an eviction policy rather than growing `_completed` back.

## 7. Acceptance criteria

- Round-trip test: for a populated queue, `load(save(q))` equals `q` on all persisted fields, with `_pending` order matching `_sort_pending()`.
- Priority test: submitting URGENT/NORMAL/LOW in that order yields extraction URGENT, HIGH, NORMAL, LOW.
- Capacity test: submit beyond `_max_size` raises.
- Non-`_running` complete/fail is a no-op (returns `None`).
- Atomicity test: simulate write failure, verify prior file intact (or documented fallback).
- `_running` recovery test: with gap-4 chosen, after load a `RUNNING` task is requeued as `PENDING` (or explicitly dropped and asserted).
- Version test: saved payload carries `version == 1`; loading a payload missing `version` (legacy) still works.
- Worker test: `start_workers` → submit → task completes via handler with the right result; missing handler with `max_retries=0` → `FAILED`; worker-queue backpressure preserves all submitted tasks and respects `total`.
- Concurrency test: concurrent `save()` calls on the same queue do not raise `os.replace`/ENOENT on temp files (unique tmp per write).
- Drainer/starvation test: with `num_workers >= 4` and `max_queue` small, overflowed tasks in `_pending` are all dispatched and complete (no stranded tasks, no worker starvation).
- Debounced persistence test: after many `submit`s, the on-disk file may lag (dirty) but `save()`/`flush_now()` capture all in-memory tasks; a flusher thread eventually writes.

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
