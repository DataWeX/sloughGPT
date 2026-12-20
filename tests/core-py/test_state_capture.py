"""Tests for state_capture — central stack state snapshot infra.

Hermetic by construction: no network, no browser, no live ports.
ServerState and Mole are degraded/injected so capture never depends on
the live stack. Ring buffer behaviour, snapshot surfaces, and singleton
management are all covered.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from domain.core._internal.mole import MoleReport, run_watch
from domain.core._internal.mole.models import Finding
from domain.infrastructure._internal.health_flow import Severity
from domain.infrastructure._internal.state_capture import (
    State,
    StateCapture,
    get_state_capture,
    reset_state_capture,
)


def _fake_server_state():
    """Return a MagicMock standing in for ServerState with readable defaults."""
    fake_ss = MagicMock()
    fake_ss.model.get.return_value = None
    fake_ss.provider.get.return_value = None
    fake_ss.tokenizer.get.return_value = None
    fake_ss.checkpoint.get.return_value = None
    fake_ss.soul_engine.get.return_value = None
    fake_ss.current_soul.get.return_value = None
    fake_ss.gen_config.get.return_value = None
    fake_ss.model_type.get.return_value = ""
    fake_ss.torch_available = False
    fake_ss.training_active = False
    fake_ss.inference_count = 42
    fake_ss.total_tokens = 1000
    fake_ss.get_tokens_per_second.return_value = 12.5
    fake_ss.get_avg_latency.return_value = 150.0
    fake_ss.request_count = 100
    fake_ss.error_count = 2
    fake_ss.uptime_seconds = 3600.0
    fake_ss.get_model_events.return_value = []
    fake_ss.get_memory_pressure_stats.return_value = {
        "pressure_blocks": 0,
        "gc_cycles": 0,
    }
    fake_ss.get_health_score.return_value = {
        "score": 88,
        "status": "healthy",
        "summary": "All clear.",
        "diagnoses": [],
    }
    return fake_ss


# ──────────────────────────────────────────────────────────────────
# State dataclass
# ──────────────────────────────────────────────────────────────────


class TestState:
    def test_all_surfaces_present(self):
        state = State(
            ts=1234567890.0,
            server={
                "model": {"loaded": False},
                "inference": {"inference_count": 0},
                "health": {"status": "healthy", "score": 100},
            },
            training={"running": False},
            turbo={},
            metacognitive={},
            soul={},
            shell={},
            kv_cache={},
            qualia={},
            config={},
            entity_repos={},
            sequence={},
            system={"findings_count": 0},
        )
        assert state.ts == 1234567890.0
        assert state.server["model"] == {"loaded": False}
        assert state.server["inference"] == {"inference_count": 0}
        assert state.server["health"] == {"status": "healthy", "score": 100}
        assert state.training == {"running": False}
        assert state.system == {"findings_count": 0}

    def test_is_frozen(self):
        state = State(
            ts=1.0,
            server={},
            training={},
            turbo={},
            metacognitive={},
            soul={},
            shell={},
            kv_cache={},
            qualia={},
            config={},
            entity_repos={},
            sequence={},
            system={},
        )
        with pytest.raises(Exception):
            state.ts = 2.0  # frozen dataclass


# ──────────────────────────────────────────────────────────────────
# StateCapture
# ──────────────────────────────────────────────────────────────────


class TestStateCapture:
    def setup_method(self):
        reset_state_capture()

    def test_capture_returns_state(self):
        with (
            patch(
                "domain.infrastructure._internal.state_capture.get_server_state",
                return_value=_fake_server_state(),
            ),
            patch(
                "domain.infrastructure._internal.state_capture.run_mole",
                return_value=MoleReport(),
            ),
        ):
            capture = StateCapture()
            state = capture.capture()
        assert isinstance(state, State)
        assert isinstance(state.ts, float)
        assert set(state.server["model"].keys()) >= {"loaded", "model_type", "provider"}
        assert set(state.server["inference"].keys()) >= {
            "inference_count",
            "tokens_per_second",
            "uptime_seconds",
        }
        assert "status" in (state.server["health"] or {})
        assert "running" in state.training
        assert "findings_count" in state.system

    def test_record_appends_to_ring_buffer(self):
        with patch(
            "domain.infrastructure._internal.state_capture.run_mole",
            return_value=MoleReport(),
        ):
            capture = StateCapture()
            s1 = capture.record()
            s2 = capture.record()
        snaps = capture.snapshots()
        assert len(snaps) == 2
        assert snaps[0].ts == s1.ts
        assert snaps[1].ts == s2.ts

    def test_latest_returns_most_recent(self):
        with patch(
            "domain.infrastructure._internal.state_capture.run_mole",
            return_value=MoleReport(),
        ):
            capture = StateCapture()
            assert capture.latest() is None
            capture.record()
            s2 = capture.record()
        assert capture.latest().ts == s2.ts

    def test_snapshots_limit(self):
        with patch(
            "domain.infrastructure._internal.state_capture.run_mole",
            return_value=MoleReport(),
        ):
            capture = StateCapture()
            for _ in range(10):
                capture.record()
        assert len(capture.snapshots(limit=3)) == 3
        assert len(capture.snapshots()) == 10

    def test_clear_empties_buffer(self):
        with patch(
            "domain.infrastructure._internal.state_capture.run_mole",
            return_value=MoleReport(),
        ):
            capture = StateCapture()
            capture.record()
            capture.clear()
        assert capture.snapshots() == []
        assert capture.latest() is None

    def test_ring_buffer_evicts_oldest(self):
        with patch(
            "domain.infrastructure._internal.state_capture.run_mole",
            return_value=MoleReport(),
        ):
            capture = StateCapture()
            # _MAX_SNAPSHOTS = 50; record 55 to force eviction
            for _ in range(55):
                capture.record()
        snaps = capture.snapshots()
        assert len(snaps) == 50


class TestStateCaptureSingleton:
    def setup_method(self):
        reset_state_capture()

    def test_get_state_capture_returns_same_instance(self):
        a = get_state_capture()
        b = get_state_capture()
        assert a is b

    def test_reset_state_capture_creates_new_instance(self):
        a = get_state_capture()
        reset_state_capture()
        b = get_state_capture()
        assert a is not b


# ──────────────────────────────────────────────────────────────────
# Degradation: Mole unavailable / ServerState unavailable
# ──────────────────────────────────────────────────────────────────


class TestStateCaptureDegradation:
    def setup_method(self):
        reset_state_capture()

    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_mole_unavailable_does_not_break_capture(self, mock_run_mole):
        mock_run_mole.side_effect = RuntimeError("mole down")
        capture = StateCapture()
        state = capture.capture()
        assert isinstance(state, State)
        assert state.system == {"findings": [], "findings_count": 0}

    @patch("domain.infrastructure._internal.state_capture.get_server_state")
    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_server_state_unavailable_does_not_break_capture(
        self, mock_run_mole, mock_get_server_state
    ):
        # run_mole is mocked (empty report) so this server-degradation test
        # stays hermetic; with the shadowing bug fixed, default capture()
        # would otherwise invoke the real sweep.
        mock_run_mole.return_value = MoleReport()
        mock_get_server_state.side_effect = RuntimeError("server state down")
        capture = StateCapture()
        state = capture.capture()
        assert isinstance(state, State)
        assert state.server == {}
        # ServerState entirely unavailable -> empty health dict (not degraded)
        assert state.server == {}

    @patch("domain.infrastructure._internal.state_capture.get_server_state")
    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_full_degradation_returns_valid_state(self, mock_run_mole, mock_get_server_state):
        mock_run_mole.side_effect = RuntimeError("mole down")
        mock_get_server_state.side_effect = RuntimeError("server state down")
        capture = StateCapture()
        state = capture.capture()
        assert isinstance(state.ts, float)
        assert state.server == {}
        assert state.training == {
            "running": False,
            "config": {},
            "complete_enqueued": False,
        }
        assert state.system == {"findings": [], "findings_count": 0}

    def test_capture_without_mole_does_not_call_probes(self):
        """App surfaces (e.g. /health) capture state without running Mole."""
        with (
            patch(
                "domain.infrastructure._internal.state_capture.get_server_state",
                return_value=_fake_server_state(),
            ),
            patch("domain.infrastructure._internal.state_capture.run_mole") as mock_run_mole,
        ):
            capture = StateCapture()
            state = capture.capture(run_mole_sweep=False)
        mock_run_mole.assert_not_called()
        assert isinstance(state, State)
        assert state.server["inference"]["inference_count"] == 42


# ──────────────────────────────────────────────────────────────────
# Wiring: default capture() must actually run the Mole sweep
# ──────────────────────────────────────────────────────────────────


class TestRunMoleWiring:
    """Default capture()/record() must run the Mole sweep.

    Regression: the bool parameter used to shadow the module-level run_mole
    function, so `run_mole(run_sweep=False, ...)` called a bool as a
    function, the TypeError was swallowed, and the sweep silently never
    ran — system findings were always empty on the default path.
    """

    def setup_method(self):
        reset_state_capture()

    @patch("domain.infrastructure._internal.state_capture.get_server_state")
    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_default_capture_runs_sweep_and_populates_system(
        self, mock_run_mole, mock_get_server_state
    ):
        mock_get_server_state.return_value = _fake_server_state()
        mock_run_mole.return_value = MoleReport(
            findings=[
                Finding(
                    source="system",
                    check="system.thermal",
                    severity=Severity.WARN,
                    score=70.0,
                    message="Max zone at 90 C",
                    component="system",
                )
            ]
        )
        capture = StateCapture()
        state = capture.capture()  # default: run_mole_sweep=True, no report
        mock_run_mole.assert_called_once()
        assert state.system["findings_count"] == 1
        assert {f["check"] for f in state.system["findings"]} == {"system.thermal"}

    @patch("domain.infrastructure._internal.state_capture.get_server_state")
    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_record_default_runs_sweep(self, mock_run_mole, mock_get_server_state):
        mock_get_server_state.return_value = _fake_server_state()
        mock_run_mole.return_value = MoleReport()
        capture = StateCapture()
        capture.record()  # default run_mole_sweep=True
        mock_run_mole.assert_called_once()

    @patch("domain.infrastructure._internal.state_capture.get_server_state")
    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_run_mole_false_does_not_call_sweep(self, mock_run_mole, mock_get_server_state):
        mock_get_server_state.return_value = _fake_server_state()
        capture = StateCapture()
        capture.capture(run_mole_sweep=False)
        mock_run_mole.assert_not_called()


# ──────────────────────────────────────────────────────────────────
# Injection: controllable ServerState / Mole for deterministic capture
# ──────────────────────────────────────────────────────────────────


class TestStateCaptureInjection:
    def setup_method(self):
        reset_state_capture()

    def test_capture_uses_injected_server_state_metrics(self):
        with (
            patch(
                "domain.infrastructure._internal.state_capture.get_server_state",
                return_value=_fake_server_state(),
            ),
            patch(
                "domain.infrastructure._internal.state_capture.run_mole",
                return_value=MoleReport(),
            ),
        ):
            capture = StateCapture()
            state = capture.capture()

        assert state.server["model"]["loaded"] is False
        assert state.server["inference"]["inference_count"] == 42
        assert state.server["inference"]["tokens_per_second"] == 12.5
        assert state.server["inference"]["avg_latency_ms"] == 150.0
        assert state.server["inference"]["request_count"] == 100
        assert state.server["inference"]["error_count"] == 2
        assert state.server["inference"]["uptime_seconds"] == 3600.0
        assert state.server["health"]["score"] == 88
        assert state.server["health"]["status"] == "healthy"

    @patch("domain.infrastructure._internal.state_capture.run_mole")
    def test_capture_uses_injected_mole_report(self, mock_run_mole):
        report = MoleReport(
            findings=[
                Finding(
                    source="system",
                    check="system.thermal",
                    severity=Severity.OK,
                    score=100.0,
                    message="Thermal nominal",
                    component="system",
                ),
                Finding(
                    source="system",
                    check="system.load",
                    severity=Severity.WARN,
                    score=65.0,
                    message="Load contended",
                    component="system",
                ),
            ]
        )

        capture = StateCapture()
        state = capture.capture(report=report)

        mock_run_mole.assert_not_called()
        assert state.system["findings_count"] == 2
        checks = {f["check"] for f in state.system["findings"]}
        assert checks == {"system.thermal", "system.load"}


# ──────────────────────────────────────────────────────────────────
# Mole system-finding filtering
# ──────────────────────────────────────────────────────────────────


class TestSystemFindingFilter:
    def setup_method(self):
        reset_state_capture()

    def test_only_system_source_or_component_findings_captured(self):
        report = MoleReport(
            findings=[
                Finding(
                    source="system",
                    check="system.thermal",
                    severity=Severity.OK,
                    score=100.0,
                    message="Thermal nominal",
                    component="system",
                ),
                Finding(
                    source="http",
                    check="api.health_score",
                    severity=Severity.OK,
                    score=95.0,
                    message="API healthy",
                    component="api",
                ),
                Finding(
                    source="journey",
                    check="journey.checkout",
                    severity=Severity.WARN,
                    score=60.0,
                    message="Checkout slow",
                    component="system",
                ),
            ]
        )

        capture = StateCapture()
        state = capture.capture(report=report)

        # 2 system findings: thermal (source=system) and journey.checkout (component=system)
        assert state.system["findings_count"] == 2
        checks = {f["check"] for f in state.system["findings"]}
        assert checks == {"system.thermal", "journey.checkout"}


# ──────────────────────────────────────────────────────────────────
# Integration: Mole watch records state snapshots
# ──────────────────────────────────────────────────────────────────


class TestWatchStateCaptureIntegration:
    """Verify Mole watch cadence records state snapshots via StateCapture."""

    def setup_method(self):
        reset_state_capture()

    def test_watch_records_state_snapshot_on_each_tick(self, tmp_path):
        """run_watch calls get_state_capture().record() on every successful tick."""
        report = MoleReport(
            findings=[
                Finding(
                    source="system",
                    check="system.thermal",
                    severity=Severity.OK,
                    score=100.0,
                    message="Thermal nominal",
                    component="system",
                )
            ]
        )

        capture = get_state_capture()
        assert capture.latest() is None

        run_watch(
            max_ticks=2,
            journal_path=str(tmp_path / "mole.jsonl"),
            run=lambda **kwargs: report,
            sleep=lambda seconds: None,
            context=lambda: {"loadavg": [0.5, 0.5, 0.5], "cpu_count": 4},
        )

        # Both ticks recorded a state snapshot (dedupe by ts within the ring buffer)
        snaps = capture.snapshots()
        assert len(snaps) == 2
        assert all(isinstance(s, State) for s in snaps)
        assert capture.latest().ts == snaps[-1].ts

    def test_watch_state_capture_failure_does_not_break_watch(self, tmp_path):
        """If state capture raises, the watch loop continues unaffected."""
        report = MoleReport()

        with patch(
            "domain.infrastructure._internal.state_capture.get_state_capture",
            side_effect=RuntimeError("capture down"),
        ):
            exit_code = run_watch(
                max_ticks=2,
                journal_path=str(tmp_path / "mole.jsonl"),
                run=lambda **kwargs: report,
                sleep=lambda seconds: None,
            )

        assert exit_code == 0  # watch loop survived capture failure


# ──────────────────────────────────────────────────────────────────
# Facade import
# ──────────────────────────────────────────────────────────────────


def test_state_capture_via_infrastructure_facade():
    """get_state_capture is reachable through domain.infrastructure facade."""
    from domain.infrastructure import get_state_capture as facade_get

    reset_state_capture()
    capture = facade_get()
    assert isinstance(capture, StateCapture)
    reset_state_capture()
