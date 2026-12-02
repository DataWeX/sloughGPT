"""Tests for EventBuffer — thread-safe ring buffer for dashboard events."""

import threading

from domain.infrastructure._internal.event_buffer import (
    DashboardEvent,
    EventBuffer,
    get_event_buffer,
)


class TestDashboardEvent:
    def test_creation(self):
        e = DashboardEvent(ts=1.0, category="MODEL", message="loaded")
        assert e.ts == 1.0
        assert e.category == "MODEL"
        assert e.message == "loaded"

    def test_to_dict(self):
        e = DashboardEvent(ts=2.0, category="TRAIN", message="step 1")
        d = e.to_dict()
        assert d == {"ts": 2.0, "category": "TRAIN", "message": "step 1"}

    def test_frozen(self):
        e = DashboardEvent(ts=1.0, category="A", message="b")
        try:
            e.ts = 5.0
            raise AssertionError("Should be frozen")
        except AttributeError:
            pass


class TestEventBuffer:
    def test_record_and_recent(self):
        buf = EventBuffer(maxlen=10)
        buf.record("MODEL", "loaded v1")
        buf.record("TRAIN", "step 1")
        events = buf.recent()
        assert len(events) == 2
        assert events[0]["message"] == "step 1"
        assert events[1]["message"] == "loaded v1"

    def test_maxlen_enforced(self):
        buf = EventBuffer(maxlen=3)
        for i in range(5):
            buf.record("SYSTEM", f"event {i}")
        events = buf.recent(10)
        assert len(events) == 3
        assert events[0]["message"] == "event 4"

    def test_custom_timestamp(self):
        buf = EventBuffer()
        buf.record("ERROR", "fail", ts=100.0)
        events = buf.recent()
        assert events[0]["ts"] == 100.0

    def test_clear(self):
        buf = EventBuffer()
        buf.record("MODEL", "a")
        buf.record("TRAIN", "b")
        buf.clear()
        assert buf.recent() == []

    def test_recent_n(self):
        buf = EventBuffer(maxlen=10)
        for i in range(10):
            buf.record("SYSTEM", f"e{i}")
        assert len(buf.recent(3)) == 3
        assert len(buf.recent(1)) == 1

    def test_recent_empty(self):
        buf = EventBuffer()
        assert buf.recent() == []

    def test_thread_safety(self):
        buf = EventBuffer(maxlen=200)
        errors = []

        def writer(n):
            try:
                for i in range(50):
                    buf.record("SYSTEM", f"t{n}-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        events = buf.recent(200)
        assert len(events) == 200


class TestSingleton:
    def test_get_event_buffer_returns_same_instance(self):
        a = get_event_buffer()
        b = get_event_buffer()
        assert a is b


class TestPersistence:
    """Card 20261115_133512 — the log outlives the process."""

    def test_survives_a_fresh_instance(self, tmp_path):
        log = tmp_path / "action-events.jsonl"
        first = EventBuffer(maxlen=10, path=log)
        first.record("TRAIN", "step 1")
        first.record("TRAIN", "step 2")

        second = EventBuffer(maxlen=10, path=log)
        assert [e["message"] for e in second.recent()] == ["step 2", "step 1"]

    def test_replay_is_newest_first_and_bounded(self, tmp_path):
        log = tmp_path / "action-events.jsonl"
        first = EventBuffer(maxlen=3, path=log)
        for i in range(6):
            first.record("SYS", f"e{i}")

        second = EventBuffer(maxlen=3, path=log)
        assert [e["message"] for e in second.recent(10)] == ["e5", "e4", "e3"]

    def test_torn_line_does_not_poison_replay(self, tmp_path):
        log = tmp_path / "action-events.jsonl"
        log.write_text(
            '{"ts":1.0,"category":"SYS","message":"good"}\n'
            '{"ts":2.0,"category":"SYS","mess\n',  # killed mid-append
            encoding="utf-8",
        )
        buf = EventBuffer(maxlen=10, path=log)
        assert [e["message"] for e in buf.recent()] == ["good"]

    def test_rotation_keeps_history_in_previous_file(self, tmp_path):
        log = tmp_path / "action-events.jsonl"
        # Each line is >60 bytes; a 200-byte cap rotates after a few records.
        buf = EventBuffer(maxlen=100, path=log, max_bytes=200)
        for i in range(8):
            buf.record("SYS", f"event number {i}")
        assert log.with_name("action-events.jsonl.1").exists()
        replayed = EventBuffer(maxlen=100, path=log)
        assert len(replayed.recent(100)) >= 4
        assert replayed.recent(1)[0]["message"] == "event number 7"

    def test_clear_removes_the_log(self, tmp_path):
        log = tmp_path / "action-events.jsonl"
        buf = EventBuffer(maxlen=10, path=log)
        buf.record("SYS", "a")
        buf.clear()
        assert not log.exists()
        assert EventBuffer(maxlen=10, path=log).recent() == []

    def test_append_failure_never_raises(self, tmp_path):
        # Parent path is a regular file, so mkdir/open fail with OSError.
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")
        buf = EventBuffer(maxlen=10, path=blocker / "action-events.jsonl")
        buf.record("SYS", "still recorded live")
        assert buf.recent()[0]["message"] == "still recorded live"

    def test_no_path_stays_in_memory(self, tmp_path):
        buf = EventBuffer(maxlen=10)
        buf.record("SYS", "a")
        assert not list(tmp_path.iterdir())
