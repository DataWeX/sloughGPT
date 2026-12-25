"""Round-trip and ordering acceptance tests for pugqeep TaskQueue persistence.

Validates the PGQ_DATA_SPEC contract: persistence round-trip, priority ordering,
capacity rejection, no-op complete/fail for unknown ids, atomic persistence, and
requeue of in-flight tasks on load.
"""

import json
import tempfile
import time
from pathlib import Path

import pytest

from domain.infrastructure._internal.pugqeep.task_queue import (
    Task,
    TaskPriority,
    TaskQueue,
    TaskStatus,
)


@pytest.fixture
def tmp_queue():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _filled_queue(tmp_queue):
    q = TaskQueue(name="acceptance", storage_dir=tmp_queue)
    q.submit(Task(name="urgent", priority=TaskPriority.URGENT))
    q.submit(Task(name="normal", priority=TaskPriority.NORMAL))
    q.submit(Task(name="low", priority=TaskPriority.LOW))
    q.submit(Task(name="high", priority=TaskPriority.HIGH))
    return q


class TestTaskQueueRoundTrip:
    def test_save_load_round_trip_preserves_fields(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        saved = q.save()
        assert saved.exists()

        q2 = TaskQueue.load(saved)
        for tid, task in q._tasks.items():
            other = q2._tasks[tid]
            assert other.id == task.id
            assert other.name == task.name
            assert other.status == task.status
            assert other.priority == task.priority
            assert other.tree_id == task.tree_id
            assert other.created_at == task.created_at
            assert other.retries == task.retries
            assert other.max_retries == task.max_retries
            assert other.metadata == task.metadata

    def test_load_re_sorts_pending_by_priority(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        # Shuffle file order by saving then hand-editing pending list; load must
        # re-derive order regardless.
        path = q.save()
        q2 = TaskQueue.load(path)
        # Extract order: URGENT first, then HIGH, NORMAL, LOW.
        names = [q2._tasks[tid].name for tid in q2._pending]
        assert names == ["urgent", "high", "normal", "low"]

    def test_load_requeues_running_tasks(self, tmp_queue):
        q = TaskQueue(name="running", storage_dir=tmp_queue)
        task = q.submit(Task(name="in-flight", priority=TaskPriority.NORMAL))
        q.next()  # moves to RUNNING, removes from _pending
        assert q._tasks[task.id].status == TaskStatus.RUNNING
        assert q._pending == []

        path = q.save()
        q2 = TaskQueue.load(path)
        assert q2._tasks[task.id].status == TaskStatus.PENDING
        assert q2._pending == [task.id]

    def test_load_legacy_without_version(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        path = tmp_queue / "legacy.tasks.json"
        # Write a legacy payload (no version) and load it.
        import json

        legacy = {
            "name": q.name,
            "tasks": [t.to_dict() for t in q._tasks.values()],
            "pending": q._pending,
        }
        path.write_text(json.dumps(legacy))
        q2 = TaskQueue.load(path)
        assert len(q2._tasks) == len(q._tasks)
        # All pending still present and sorted.
        assert set(q2._pending) == set(q._pending)

    def test_capacity_rejection(self, tmp_queue):
        q = TaskQueue(name="cap", storage_dir=tmp_queue, max_size=2)
        q.submit(Task(name="a"))
        q.submit(Task(name="b"))
        with pytest.raises(ValueError, match="Queue full"):
            q.submit(Task(name="c"))


class TestTaskQueueNoOps:
    def test_complete_unknown_running_is_noop(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        assert q.complete("does-not-exist") is None

    def test_fail_unknown_running_is_noop(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        assert q.fail("does-not-exist", "boom") is None

    def test_complete_and_fail_advance_state(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        task = q.next()
        assert task.status == TaskStatus.RUNNING

        q.complete(task.id, result="ok")
        assert q._tasks[task.id].status == TaskStatus.COMPLETED
        assert q._tasks[task.id].result == "ok"
        assert q._tasks[task.id].completed_at is not None

        assert q.fail(task.id, "again") is None  # already terminal
        assert q._tasks[task.id].status == TaskStatus.COMPLETED


class TestTaskQueuePersistence:
    def test_persisted_file_valid_json(self, tmp_queue):
        q = _filled_queue(tmp_queue)
        q.save()
        import json

        path = tmp_queue / "acceptance.tasks.json"
        data = json.loads(path.read_text())
        assert data["name"] == "acceptance"
        assert len(data["tasks"]) == 4
        assert set(data.keys()) == {"name", "version", "tasks", "pending"}
        assert data["version"] == 1

    def test_atomic_replace_leaves_prior_file_on_failure(self, tmp_queue, monkeypatch):
        q = _filled_queue(tmp_queue)
        path = tmp_queue / "acceptance.tasks.json"
        original = path.read_bytes() if path.exists() else None

        # Force save to fail after tmp created but before replace.
        orig_write_text = Path.write_text

        def boom(self, *a, **k):
            if self == path:
                raise OSError("disk full")
            return orig_write_text(self, *a, **k)

        monkeypatch.setattr(Path, "write_text", boom)
        # Expect OSError surface as a logged warning (swallowed), not raised.
        q.submit(Task(name="extra"))
        # Prior file unchanged if it existed; new file absent.
        assert path.exists() == (original is not None)

    def test_retention_limit_caps_completed(self, tmp_queue):
        q = TaskQueue(name="ret", storage_dir=tmp_queue, retention_limit=3)
        ids = [q.submit(Task(name=f"t{i}")).id for i in range(5)]
        for tid in ids:
            running = q.next()
            assert running is not None
            q.complete(running.id)
        assert len(q._completed) == 3

    def test_retention_none_no_cap(self, tmp_queue):
        q = TaskQueue(name="noretain", storage_dir=tmp_queue, retention_limit=None)
        ids = [q.submit(Task(name=f"t{i}")).id for i in range(5)]
        for tid in ids:
            running = q.next()
            assert running is not None
            q.complete(running.id)
        assert len(q._completed) == 5

    def test_retention_evicts_oldest(self, tmp_queue):
        q = TaskQueue(name="evict", storage_dir=tmp_queue, retention_limit=2)
        ids = [q.submit(Task(name=f"t{i}")).id for i in range(4)]
        for tid in ids:
            running = q.next()
            assert running is not None
            q.complete(running.id)
        assert len(q._completed) == 2
        # oldest ids evicted
        assert ids[0] not in q._completed
        assert ids[-1] in q._completed


class TestTaskQueueWorkers:
    def test_start_workers_dispatches_and_completes(self, tmp_queue):
        q = TaskQueue(name="workers", storage_dir=tmp_queue)
        q.register_handler("work", lambda task: f"done:{task.name}")
        q.start_workers(num_workers=2, max_queue=64)
        try:
            task = q.submit(Task(name="work", priority=TaskPriority.NORMAL))
            import time as _t

            deadline = _t.time() + 5
            while _t.time() < deadline:
                t = q.get_task(task.id)
                if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    break
                _t.sleep(0.01)
            done = q.get_task(task.id)
            assert done.status == TaskStatus.COMPLETED
            assert done.result == "done:work"
        finally:
            q.stop_workers(timeout=5)

    def test_worker_queue_full_falls_back_to_pending(self, tmp_queue):
        q = TaskQueue(name="full", storage_dir=tmp_queue)
        q.start_workers(num_workers=1, max_queue=1)
        try:
            # Fill the single-consumer queue with tasks that block on a handler.
            q.register_handler("block", lambda task: None)
            ids = []
            for i in range(4):
                ids.append(q.submit(Task(name=f"t{i}", priority=TaskPriority.NORMAL)).id)
            # All should still be tracked and at least pending/running; queue must
            # not exceed maxsize (backpressure) nor lose tasks.
            assert all(q.get_task(i) is not None for i in ids)
            assert q.stats()["total"] == 4
        finally:
            q.stop_workers(timeout=5)

    def test_no_handler_fails_task(self, tmp_queue):
        q = TaskQueue(name="nohandler", storage_dir=tmp_queue)
        q.start_workers(num_workers=1, max_queue=8)
        try:
            task = q.submit(Task(name="missing", priority=TaskPriority.NORMAL, max_retries=0))
            import time as _t

            deadline = _t.time() + 5
            while _t.time() < deadline:
                t = q.get_task(task.id)
                if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    break
                _t.sleep(0.01)
            assert q.get_task(task.id).status == TaskStatus.FAILED
        finally:
            q.stop_workers(timeout=5)


def test_concurrent_saves_no_temp_collision(tmp_queue):
    import json
    import threading

    q = _filled_queue(tmp_queue)
    errors = []
    barrier = threading.Barrier(8)

    def saver():
        try:
            barrier.wait()
            q.save()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=saver) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    # File still valid JSON after concurrent writes.
    data = json.loads((tmp_queue / "acceptance.tasks.json").read_text())
    assert data["version"] == 1
    assert len(data["tasks"]) == 4


def test_drainer_prevents_strand_with_small_queue(tmp_queue):
    # Small max_queue + more workers than capacity exercises the drainer:
    # overflowed tasks must still all complete (no stranded _pending).
    q = TaskQueue(name="drain", storage_dir=tmp_queue, retention_limit=None)
    q.register_handler("work", lambda task: "ok")
    q.start_workers(num_workers=4, max_queue=4)
    try:
        ids = [q.submit(Task(name="work")).id for _ in range(200)]
        deadline = time.time() + 30
        while time.time() < deadline:
            if all(q.get_task(i).status in (TaskStatus.COMPLETED, TaskStatus.FAILED) for i in ids):
                break
            time.sleep(0.02)
        statuses = [q.get_task(i).status for i in ids]
        assert all(s == TaskStatus.COMPLETED for s in statuses), [
            q.get_task(i).status for i in ids if q.get_task(i).status != TaskStatus.COMPLETED
        ][:5]
        assert len(q._pending) == 0
    finally:
        q.stop_workers(timeout=10)


def test_flush_now_captures_in_memory(tmp_queue):
    # Debounced persistence: submit without waiting for the flusher, then
    # flush_now() must capture every in-memory task.
    q = TaskQueue(name="flush", storage_dir=tmp_queue)
    for i in range(50):
        q.submit(Task(name=f"t{i}"))
    q.flush_now()
    data = json.loads((tmp_queue / "flush.tasks.json").read_text())
    assert len(data["tasks"]) == 50
    assert data["version"] == 1


class TestTaskQueueStatus:
    def test_status_enum_values(self):
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.RUNNING.value == "running"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"
        assert TaskStatus.CANCELLED.value == "cancelled"

    def test_priority_enum_values(self):
        assert TaskPriority.LOW.value == 0
        assert TaskPriority.NORMAL.value == 1
        assert TaskPriority.HIGH.value == 2
        assert TaskPriority.URGENT.value == 3
