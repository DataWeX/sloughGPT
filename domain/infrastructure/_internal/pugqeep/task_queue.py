"""
Task queue — manages tasks with priority, routing, and persistence.

Provides:
  - Priority-based task ordering
  - Tree/instance routing
  - Persistence to disk
  - Pause/resume/cancel support
  - Event callbacks
  - Worker pool via ProducerConsumerQueue (optional threaded execution)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("slo.pugqeep")


class TaskStatus(Enum):
    """Task lifecycle states."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPriority(Enum):
    """Task priority levels."""

    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3


@dataclass
class Task:
    """A unit of work in the queue."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = ""
    data: Any = None
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    tree_id: str | None = None  # assigned tree/instance
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    retries: int = 0
    max_retries: int = 3
    metadata: dict[str, Any] = field(default_factory=dict)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "data": self.data,
            "status": self.status.value,
            "priority": self.priority.value,
            "tree_id": self.tree_id,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "retries": self.retries,
            "max_retries": self.max_retries,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Task:
        return cls(
            id=d["id"],
            name=d.get("name", ""),
            data=d.get("data"),
            status=TaskStatus(d["status"]),
            priority=TaskPriority(d["priority"]),
            tree_id=d.get("tree_id"),
            result=d.get("result"),
            error=d.get("error"),
            created_at=d.get("created_at", 0),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            retries=d.get("retries", 0),
            max_retries=d.get("max_retries", 3),
            metadata=d.get("metadata", {}),
        )


class TaskQueue:
    """Priority task queue with persistence, routing, and optional worker pool."""

    def __init__(
        self,
        name: str = "default",
        storage_dir: Path | None = None,
        max_size: int = 10000,
        retention_limit: int | None = None,
    ):
        """Initialize task queue.

        Args:
            name: Queue name.
            storage_dir: Directory for persistence. None = in-memory only.
            max_size: Maximum tasks in queue.
            retention_limit: Max completed task ids retained (oldest evicted first).
                None = no cap. Mirrors EngineConfig.retention_limit semantics.
        """
        self.name = name
        self._storage_dir = storage_dir
        self._max_size = max_size
        self._retention_limit = retention_limit
        self._tasks: dict[str, Task] = {}
        self._pending: list[str] = []  # task ids, sorted by priority
        self._running: dict[str, Task] = {}
        self._completed: list[str] = []
        self._handlers: dict[str, Callable] = {}
        self._paused = False
        self._callbacks: list[Callable] = []

        # Worker pool (optional — via ProducerConsumerQueue)
        self._worker_queue: Any | None = None  # ProducerConsumerQueue[Task]
        self._num_workers: int = 0
        # Guards the _tasks / _pending / _completed collections against the
        # concurrent submit + worker-complete paths so save() can snapshot them
        # without "dictionary changed size during iteration".
        self._lock = threading.RLock()
        # Debounced persistence: canonical state lives in memory; _persist only
        # marks dirty and a background flusher writes on a timer. Explicit
        # save()/flush_now() remain synchronous for durability points.
        self._dirty = False
        self._flush_thread: threading.Thread | None = None
        self._flush_interval = float(os.getenv("SLO_PGQ_FLUSH_INTERVAL", "2.0"))

    def submit(self, task: Task) -> Task:
        """Submit a task to the queue.

        If workers are running, the task is dispatched automatically.
        Otherwise, it waits in the pending list for manual ``next()`` calls.
        """
        with self._lock:
            if len(self._tasks) >= self._max_size:
                raise ValueError(f"Queue full (max {self._max_size} tasks)")

            self._tasks[task.id] = task

            # _pending is the single source of truth. When workers are running,
            # the drainer moves _pending -> worker queue (tracking _dispatched so
            # nothing is double-dispatched or stranded when the queue is full).
            # When not, tasks wait in _pending for manual next().
            self._pending.append(task.id)
            self._sort_pending()

            if self._storage_dir:
                self._persist()

        logger.debug("TaskQueue[%s]: submitted %s (%s)", self.name, task.id, task.name)
        return task

    @staticmethod
    def _task_priority_to_int(p: TaskPriority) -> int:
        """Map TaskPriority to integer (lower = higher priority) for ProducerConsumerQueue."""
        return {
            TaskPriority.URGENT: 0,
            TaskPriority.HIGH: 1,
            TaskPriority.NORMAL: 2,
            TaskPriority.LOW: 3,
        }.get(p, 2)

    def _enforce_retention(self) -> None:
        """Trim `_completed` to `_retention_limit`, evicting oldest first."""
        if self._retention_limit is None:
            return
        while len(self._completed) > self._retention_limit:
            self._completed.pop(0)

    def submit_many(self, tasks: list[Task]) -> list[Task]:
        """Submit multiple tasks."""
        for task in tasks:
            self.submit(task)
        return tasks

    def next(self) -> Task | None:
        """Get the next task to process (highest priority, oldest first)."""
        if self._paused:
            return None
        with self._lock:
            while self._pending:
                task_id = self._pending.pop(0)
                task = self._tasks.get(task_id)
                if task and task.status == TaskStatus.PENDING:
                    task.status = TaskStatus.RUNNING
                    task.started_at = time.time()
                    self._running[task.id] = task
                    return task
        return None

    def complete(self, task_id: str, result: Any = None) -> Task | None:
        """Mark a task as completed."""
        with self._lock:
            task = self._running.pop(task_id, None)
            if task is None:
                return None

            task.status = TaskStatus.COMPLETED
            task.result = result
            task.completed_at = time.time()
            task._done_event.set()
            self._completed.append(task_id)
            self._enforce_retention()

            if self._storage_dir:
                self._persist()

            self._notify_callbacks(task)
            return task

    def fail(self, task_id: str, error: str) -> Task | None:
        """Mark a task as failed."""
        with self._lock:
            task = self._running.pop(task_id, None)
            if task is None:
                return None

            task.status = TaskStatus.FAILED
            task.error = error
            task.completed_at = time.time()

            # Retry if possible
            if task.retries < task.max_retries:
                task.retries += 1
                task.status = TaskStatus.PENDING
                task.started_at = None
                task.completed_at = None
                self._pending.append(task.id)
                self._sort_pending()
                logger.info(
                    "TaskQueue[%s]: retrying %s (attempt %d)",
                    self.name,
                    task_id,
                    task.retries,
                    extra={"tag": "INFRA"},
                )
            else:
                task._done_event.set()
                self._completed.append(task_id)
                self._enforce_retention()

            if self._storage_dir:
                self._persist()

            self._notify_callbacks(task)
            return task

    def cancel(self, task_id: str) -> Task | None:
        """Cancel a task."""
        with self._lock:
            # Remove from pending
            if task_id in self._pending:
                self._pending.remove(task_id)

            # Mark as cancelled
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.CANCELLED
                task.completed_at = time.time()
                task._done_event.set()

                if self._storage_dir:
                    self._persist()

                self._notify_callbacks(task)

            return task

    def cancel_many(self, task_ids: list[str]) -> list[Task | None]:
        """Cancel multiple tasks by ID."""
        return [self.cancel(tid) for tid in task_ids]

    def cancel_all(self) -> int:
        """Cancel all pending tasks. Returns count of cancelled tasks."""
        cancelled = 0
        for task_id in list(self._pending):
            self.cancel(task_id)
            cancelled += 1
        return cancelled

    def retry(self, task_id: str, reset_retries: bool = False) -> Task | None:
        """Retry a failed or completed task.

        Moves the task back to PENDING status and re-queues it.

        Args:
            task_id: Task ID to retry.
            reset_retries: If True, reset retry counter to 0.

        Returns:
            The re-queued Task, or None if not found/invalid status.
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None

            # Remove from completed list if present
            if task_id in self._completed:
                self._completed.remove(task_id)

            # Remove from running if present
            self._running.pop(task_id, None)

            task.status = TaskStatus.PENDING
            task.error = None
            task.started_at = None
            task.completed_at = None
            if reset_retries:
                task.retries = 0

            self._pending.append(task.id)
            self._sort_pending()

            if self._storage_dir:
                self._persist()

            logger.info("TaskQueue[%s]: retrying %s", self.name, task_id)
            return task

    def retry_all(self, reset_retries: bool = False) -> int:
        """Retry all failed tasks. Returns count of re-queued tasks."""
        retried = 0
        for task in list(self._tasks.values()):
            if task.status == TaskStatus.FAILED:
                self.retry(task.id, reset_retries=reset_retries)
                retried += 1
        return retried

    def submit_batch(
        self, items: list[dict[str, Any]], priority: TaskPriority = TaskPriority.NORMAL
    ) -> list[Task]:
        """Create and submit multiple tasks from dicts.

        Each dict must have at least a "name" key. Optional: "data", "tree_id", "metadata".

        Args:
            items: List of dicts with task parameters.
            priority: Default priority for all tasks (overridden by per-item "priority" if present).

        Returns:
            List of submitted Task objects.
        """
        tasks = []
        for item in items:
            task = Task(
                name=item.get("name", ""),
                data=item.get("data"),
                priority=TaskPriority(item["priority"]) if "priority" in item else priority,
                tree_id=item.get("tree_id"),
                metadata=item.get("metadata", {}),
            )
            self.submit(task)
            tasks.append(task)
        return tasks

    def pause(self) -> None:
        """Pause the queue (no new tasks dispatched)."""
        self._paused = True

    def resume(self) -> None:
        """Resume the queue."""
        self._paused = False

    def register_handler(self, task_name: str, handler: Callable) -> None:
        """Register a handler for a task type."""
        self._handlers[task_name] = handler

    def on_complete(self, callback: Callable) -> None:
        """Register a completion callback."""
        self._callbacks.append(callback)

    def get_task(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def list_tasks(self, status: TaskStatus | None = None) -> list[Task]:
        """List tasks, optionally filtered by status."""
        if status is None:
            return list(self._tasks.values())
        return [t for t in self._tasks.values() if t.status == status]

    def wait_for(self, task_id: str, timeout: float | None = None) -> Task | None:
        """Wait for a specific task to complete.

        Args:
            task_id: Task ID to wait for.
            timeout: Maximum seconds to wait. None = wait forever.

        Returns:
            The completed/failed/cancelled Task, or None if timeout.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return None
        if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            return task
        task._done_event.wait(timeout=timeout)
        return self._tasks.get(task_id)

    def wait_all(self, timeout: float | None = None) -> list[Task]:
        """Wait for all running/pending tasks to complete.

        Args:
            timeout: Maximum seconds to wait. None = wait forever.

        Returns:
            List of completed/failed/cancelled Tasks.
        """
        if not self._pending and not self._running:
            return [
                t
                for t in self._tasks.values()
                if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
            ]

        import threading as _threading

        deadline = time.time() + timeout if timeout else None
        while True:
            has_pending = len(self._pending) > 0
            has_running = len(self._running) > 0
            if not has_pending and not has_running:
                break
            if deadline and time.time() > deadline:
                break
            _threading.Event().wait(0.05)

        return [
            t
            for t in self._tasks.values()
            if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
        ]

    def stats(self) -> dict:
        """Queue statistics."""
        result = {
            "name": self.name,
            "total": len(self._tasks),
            "pending": len(self._pending),
            "running": len(self._running),
            "completed": sum(1 for t in self._tasks.values() if t.status == TaskStatus.COMPLETED),
            "failed": sum(1 for t in self._tasks.values() if t.status == TaskStatus.FAILED),
            "cancelled": sum(1 for t in self._tasks.values() if t.status == TaskStatus.CANCELLED),
            "paused": self._paused,
            "handlers": list(self._handlers.keys()),
        }
        if self._worker_queue is not None:
            result["workers"] = {
                "num_workers": self._num_workers,
                "active": self.workers_active,
                "queue_depth": self.workers_queue_depth,
                **self.workers_metrics,
            }
        return result

    def clear_completed(self) -> int:
        """Remove completed tasks. Returns count removed."""
        count = 0
        for task_id in self._completed[:]:
            task = self._tasks.pop(task_id, None)
            if task:
                count += 1
        self._completed.clear()

        if self._storage_dir:
            self._persist()

        return count

    def save(self, path: Path | None = None) -> Path:
        """Synchronously save queue to disk (durable point).

        Snapshots under the lock and atomically replaces the target, so a crash
        mid-write cannot leave a truncated state file.
        """
        if path is None:
            if self._storage_dir is None:
                raise ValueError("No storage_dir set")
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            path = self._storage_dir / f"{self.name}.tasks.json"

        # Snapshot the collections under the lock so concurrent submit/complete
        # workers cannot change their size mid-iteration.
        with self._lock:
            tasks_snapshot = [t.to_dict() for t in self._tasks.values()]
            pending_snapshot = list(self._pending)

        data = {
            "name": self.name,
            "version": 1,
            "tasks": tasks_snapshot,
            "pending": pending_snapshot,
        }
        self._atomic_write(path, data)
        return path

    def _atomic_write(self, path: Path, data: dict) -> None:
        # Atomic replace: write a unique temp sibling, then rename over the target so a
        # crash mid-write cannot leave a truncated state file. The tmp name is
        # unique per write (pid + uuid) so concurrent saves on the same queue do
        # not clobber each other's temp file.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            tmp.write_text(json.dumps(data, indent=2))
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> TaskQueue:
        """Load queue from disk."""
        data = json.loads(path.read_text())
        version = data.get("version", 0)
        if version > 1:
            logger.warning(
                "TaskQueue[%s]: saved format version %d newer than supported (1); "
                "loading with compatibility assumptions",
                data.get("name", "unknown"),
                version,
            )
        q = cls(name=data["name"])
        for td in data.get("tasks", []):
            task = Task.from_dict(td)
            q._tasks[task.id] = task
        q._pending = data.get("pending", [])
        # Re-derive order from the live tasks rather than trusting file order.
        q._sort_pending()
        # In-flight tasks were not persisted; requeue them so a crash cannot
        # silently drop work.
        for task in q._tasks.values():
            if task.status == TaskStatus.RUNNING:
                task.status = TaskStatus.PENDING
                task.started_at = None
                q._pending.append(task.id)
        q._sort_pending()
        return q

    def _sort_pending(self) -> None:
        """Sort pending tasks by priority (highest first), then by creation time."""
        self._pending.sort(
            key=lambda tid: (
                -self._tasks[tid].priority.value,
                self._tasks[tid].created_at,
            ),
            reverse=False,
        )

    def _persist(self) -> None:
        """Mark state dirty; the background flusher writes it to disk.

        Keeping the canonical state in memory and persisting on a debounce
        (rather than a disk write per mutation) avoids I/O storms under load
        while explicit ``save()`` remains synchronous for durability points.
        """
        self._dirty = True
        if self._flush_thread is None or not self._flush_thread.is_alive():
            self._start_flusher()

    def _start_flusher(self) -> None:
        if self._storage_dir is None or self._flush_thread is not None:
            return
        self._flush_thread = threading.Thread(
            target=self._flush_loop,
            name=f"pgq-flush-{self.name}",
            daemon=True,
        )
        self._flush_thread.start()

    def _flush_loop(self) -> None:
        """Periodically write dirty state to disk."""
        while True:
            time.sleep(self._flush_interval)
            if self._dirty:
                try:
                    self.flush_now()
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "TaskQueue[%s]: background persist failed: %s",
                        self.name,
                        e,
                        extra={"tag": "INFRA"},
                    )

    def flush_now(self) -> None:
        """Force a synchronous write of current state (if persistent)."""
        if self._storage_dir is None:
            self._dirty = False
            return
        try:
            self.save()
            self._dirty = False
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "TaskQueue[%s]: flush_now failed: %s", self.name, e, extra={"tag": "INFRA"}
            )

    def _notify_callbacks(self, task: Task) -> None:
        """Notify completion callbacks."""
        for cb in self._callbacks:
            try:
                cb(task)
            except Exception as e:
                logger.warning(
                    "TaskQueue[%s]: callback error: %s", self.name, e, extra={"tag": "INFRA"}
                )

    # ── Worker pool (ProducerConsumerQueue-backed) ────────────────────

    def start_workers(self, num_workers: int = 2, max_queue: int = 128) -> None:
        """Start worker threads that automatically process submitted tasks.

        Uses ProducerConsumerQueue for bounded execution with backpressure.
        Tasks submitted after ``start_workers()`` are dispatched to workers
        automatically — no need to call ``next()`` / ``complete()`` manually.

        Args:
            num_workers: Number of consumer threads.
            max_queue: Maximum pending tasks before backpressure kicks in.
        """
        if self._worker_queue is not None:
            return  # already running

        from domain.infrastructure._internal.producer_consumer import ProducerConsumerQueue

        self._num_workers = num_workers
        self._worker_queue = ProducerConsumerQueue[Task](
            maxsize=max_queue,
            num_consumers=num_workers,
            handler=self._execute_task,
            name=f"pgq-task-{self.name}",
        )
        self._worker_queue.start()
        # Drainer: the worker queue is bounded; tasks that overflow into _pending
        # (put returns False on a full queue) are re-pushed as capacity frees so
        # they are never stranded. Runs until stop_workers().
        self._drainer = threading.Thread(
            target=self._drain_loop, name=f"pgq-drain-{self.name}", daemon=True
        )
        self._drainer.start()
        logger.info(
            "TaskQueue[%s]: started %d workers (max_queue=%d)",
            self.name,
            num_workers,
            max_queue,
            extra={"tag": "INFRA"},
        )

    def _drain_loop(self) -> None:
        """Periodically move PENDING tasks from _pending into the worker queue.

        The worker queue is bounded (backpressure); when it is full we wait and
        retry so overflowed tasks are dispatched rather than stranded in _pending.
        The lock is held only for tiny critical sections (peek/pop), never across
        a blocking put or sleep, so workers are never starved.
        """
        import time as _time

        while True:
            dispatched_this_pass = False
            while True:
                with self._lock:
                    if self._worker_queue is None or self._paused:
                        if self._worker_queue is None:
                            return
                        # paused: wait outside the lock, retry shortly
                        paused = True
                    else:
                        paused = False
                        if not self._pending:
                            break
                        task_id = self._pending[0]
                        task = self._tasks.get(task_id)
                        if task is None or task.status != TaskStatus.PENDING:
                            # Stale/terminal entry; drop and continue.
                            self._pending.pop(0)
                            dispatched_this_pass = True
                            continue
                        priority = self._task_priority_to_int(task.priority)
                # Peek: don't pop until we know the put succeeds (outside lock).
                # fall through to the non-blocking put below
                if paused:
                    _time.sleep(0.05)
                    continue
                # Non-blocking put outside the lock.
                if self._worker_queue.put_nowait(task, priority=priority):
                    with self._lock:
                        # Re-check it's still the head and still pending; pop it.
                        if (
                            self._pending
                            and self._pending[0] == task_id
                            and self._tasks.get(task_id) is task
                            and task.status == TaskStatus.PENDING
                        ):
                            self._pending.pop(0)
                    dispatched_this_pass = True
                else:
                    # Queue full: back off (outside the lock) and retry.
                    _time.sleep(0.005)
                    break
            if not dispatched_this_pass:
                _time.sleep(0.01)

    def stop_workers(self, timeout: float = 5.0) -> None:
        """Stop worker threads gracefully (drains pending tasks) and flushes state."""
        if self._worker_queue is not None:
            self._worker_queue.stop(timeout=timeout)
            self._worker_queue = None
            self._num_workers = 0
            if getattr(self, "_drainer", None) is not None:
                self._drainer.join(timeout=2)
                self._drainer = None
            # Durability point: flush final state before teardown.
            self.flush_now()
            logger.info("TaskQueue[%s]: workers stopped", self.name, extra={"tag": "INFRA"})

    def _execute_task(self, task: Task) -> None:
        """Worker callback: look up handler and execute the task.

        State transitions are serialized under ``self._lock``; the handler itself
        runs OUTSIDE the lock so CPU-bound work does not block submit/drain/other
        workers (which would otherwise serialize the whole pool behind one lock).
        """
        with self._lock:
            if self._paused:
                return
            # Move task to running state
            if task.id in self._pending:
                self._pending.remove(task.id)
            task.status = TaskStatus.RUNNING
            task.started_at = time.time()
            self._running[task.id] = task
            handler = self._handlers.get(task.name)
            if handler is None:
                logger.warning("TaskQueue[%s]: no handler for task '%s'", self.name, task.name)
                self.fail(task.id, error=f"No handler registered for '{task.name}'")
                return

        # Run the handler outside the lock; report the result back under it.
        try:
            result = handler(task)
        except Exception as e:  # noqa: BLE001
            self.fail(task.id, error=str(e))
            return
        self.complete(task.id, result=result)

    @property
    def workers_active(self) -> int:
        """Number of active worker threads."""
        if self._worker_queue is None:
            return 0
        return self._worker_queue.active_consumers

    @property
    def workers_queue_depth(self) -> int:
        """Number of tasks waiting in the worker queue."""
        if self._worker_queue is None:
            return 0
        return self._worker_queue.qsize

    @property
    def workers_metrics(self) -> dict:
        """Worker queue metrics."""
        if self._worker_queue is None:
            return {}
        return self._worker_queue.metrics
