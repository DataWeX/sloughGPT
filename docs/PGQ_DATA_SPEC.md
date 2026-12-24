# PGQ Data Structures — Formal Spec

Canonical data structures for `domain/infrastructure/_internal/pugqeep/` (task queue and engine configuration). This doc is the source of truth for shape and invariants; code must not add undeclared fields to persisted payloads without updating this spec.

## 1. `Task` (unit of work)

| Field | Type | Default | Notes |
|---|---|---|---|
| `id` | `str` | `uuid4().hex[:12]` | Unique; primary key |
| `name` | `str` | `""` | Human label |
| `data` | `Any` | `None` | Payload (opaque) |
| `status` | `TaskStatus` | `PENDING` | Lifecycle state |
| `priority` | `TaskPriority` | `NORMAL` | Ordering key |
| `tree_id` | `str \| None` | `None` | Routing key (tree/instance) |
| `result` | `Any` | `None` | Set on completion |
| `error` | `str \| None` | `None` | Set on failure |
| `created_at` | `float` | `time.time()` | Monotonic-ish ordering tiebreak |
| `started_at` | `float \| None` | `None` | Set on dispatch |
| `completed_at` | `float \| None` | `None` | Set on complete/fail |
| `retries` | `int` | `0` | Attempt count |
| `max_retries` | `int` | `3` | Retry budget |
| `metadata` | `dict` | `{}` | Extensible |
| `_done_event` | `threading.Event` | new | Non-persisted; sync signaling |

**Lifecycle:** `PENDING → RUNNING → COMPLETED | FAILED`, or `CANCELLED`. `next()` flips `PENDING → RUNNING`; `complete()`/`fail()` move out of `_running`.

**Persistence:** `to_dict()` includes all fields except `_done_event` and `result` are serialized as-is. `Task.from_dict()` is the inverse.

## 2. `TaskStatus` / `TaskPriority`

- `TaskStatus`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED` (string values).
- `TaskPriority`: `LOW=0`, `NORMAL=1`, `HIGH=2`, `URGENT=3`. Higher value = higher priority; `_task_priority_to_int` maps to a worker queue where lower int = higher priority (URGENT=0).

## 3. `TaskQueue`

| Field | Type | Notes |
|---|---|---|
| `name` | `str` | Queue identity |
| `_storage_dir` | `Path \| None` | `None` = in-memory only |
| `_max_size` | `int` | Default 10000; submit raises when full |
| `_tasks` | `dict[str, Task]` | All tasks by id (incl. completed/failed) |
| `_pending` | `list[str]` | Pending ids, priority-sorted, oldest first |
| `_running` | `dict[str, Task]` | In-flight |
| `_completed` | `list[str]` | Completed ids (unbounded — see §6) |
| `_handlers` | `dict[str, Callable]` | Route by key |
| `_paused` | `bool` | Pause gate |
| `_callbacks` | `list[Callable]` | Completion notifications |
| `_worker_queue` | `Any \| None` | Optional `ProducerConsumerQueue[Task]` |
| `_num_workers` | `int` | Worker count |

**Invariants:**
- `_pending` holds ids of tasks with status `PENDING`; entries are popped only by `next()`.
- `submit()` appends to `_pending` and persists when `storage_dir` is set.
- `complete()`/`fail()` require the id to be in `_running`, otherwise no-op.
- Priority ordering: descending `priority.value`, ascending `created_at` (see `_sort_pending`).

**Persistence format** (`{name}.tasks.json`, atomicity not guaranteed — see §6):
```json
{"name": "...", "tasks": [<Task.to_dict()>], "pending": ["<id>", ...]}
```
`save(path=None)` writes to `_storage_dir/{name}.tasks.json`; `load(path)` rebuilds `_tasks`/`_pending` and leaves `_running` empty.

## 4. `EngineConfig`

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | `str` | `"main"` | Engine name |
| `max_trees` | `int` | `16` | Tree limit |
| `tree_workers` | `int` | `4` | Workers per tree |
| `max_stems` | `int` | `8` | Stem limit |
| `queue_size` | `int` | `128` | Queue capacity |
| `poll_interval` | `float` | `0.1` | Poll cadence (s) |
| `subprocess` | `SubprocessConfig` | default | Child process settings |
| `restart` | `RestartPolicy` | default | Restart policy |
| `monitor` | `MonitorConfig` | default | Monitor settings |
| `retention_limit` | `int` | `DEFAULT_RETENTION_LIMIT` | Done-processes retained before eviction (0 = evict on report); live procs never evicted |

## 5. Known gaps (specced, not yet fixed)

1. **Priority not preserved in pending order on load** — `load()` restores `_pending` verbatim from the file and does not re-sort; if the file is edited the order can drift from `_sort_pending`.
2. **`_completed` unbounded** — grows forever with no retention limit, unlike `retention_limit` (which applies to processes, not tasks).
3. **Persistence is whole-state rewrite** — every `submit`/`complete`/`fail` rewrites the full JSON; not append-only and no atomic write (temp+rename), so a crash mid-write can truncate state.
4. **`_running` not persisted** — a crash loses in-flight tasks; `load()` leaves `_running` empty, so RUNNING tasks vanish from `_pending` and can be dropped.

## 6. Acceptance

Any change to the `Task`/`TaskQueue`/persistence payload MUST update this doc and a parity test asserting `to_dict() == load(save(task).to_dict())` round-trip equality.