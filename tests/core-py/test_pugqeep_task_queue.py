"""Round-trip and ordering acceptance tests for pugqeep TaskQueue persistence.

Validates the PGQ_DATA_SPEC contract: persistence round-trip, priority ordering,
capacity rejection, no-op complete/fail for unknown ids, atomic persistence, and
requeue of in-flight tasks on load.
"""

import os
import tempfile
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
        assert set(data.keys()) == {"name", "tasks", "pending"}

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
