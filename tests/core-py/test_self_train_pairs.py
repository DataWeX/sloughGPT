"""Tests for scripts/self_train.py pair conversion.

The whole-system self-training loop turns Mole findings and unified State
snapshots into (state_description → assessment) training pairs that
load_experience_pairs() reads from data/feedback.jsonl. These tests cover
the pure conversion logic — no training run, no network, no live stack.

``metacognitive`` is a State surface but its snapshot accessor is async, so
sync capture usually yields {}; the pair must still be emitted as an explicit
"no data" assessment rather than being silently dropped (the coverage test
pins that every State surface reaches the corpus).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "self_train.py"


def _load_self_train():
    spec = importlib.util.spec_from_file_location("self_train_under_test", _SCRIPT)
    assert spec is not None and spec.loader is not None, (
        f"self_train.py missing at {_SCRIPT} — whole-system self-training not built"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = _load_self_train()

from domain.core._internal.mole.models import Finding  # noqa: E402
from domain.infrastructure._internal.health_flow import Severity  # noqa: E402
from domain.infrastructure._internal.state_capture import (  # noqa: E402
    State,
    _capture_metacognitive,
)


def _finding(
    check="system.thermal",
    severity=Severity.CRITICAL,
    score=40.0,
    message="Max zone at 97 C",
    detail="",
    component="system",
):
    return Finding(
        source="system",
        check=check,
        severity=severity,
        score=score,
        message=message,
        detail=detail,
        component=component,
    )


def _state(**surfaces) -> State:
    """A State with every surface defaulted to {} and overrides applied."""
    base = dict(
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
    base.update(surfaces)
    return State(ts=0.0, **base)


# ── _mole_finding_to_pair ──────────────────────────────────────────────


class TestMoleFindingToPair:
    def test_critical_with_detail_uses_detail_as_response(self):
        pair = st._mole_finding_to_pair(_finding(detail="zone x86_pkg_temp=97C — check cooling"))
        assert pair["corrected_response"] == "zone x86_pkg_temp=97C — check cooling"
        assert pair["source"] == "mole"
        assert pair["rating"] == 5

    def test_critical_without_detail_emits_remediation(self):
        pair = st._mole_finding_to_pair(_finding(severity=Severity.CRITICAL))
        assert "Investigate" in pair["corrected_response"]
        assert pair["rating"] == 5

    def test_warn_without_detail_emits_monitor(self):
        pair = st._mole_finding_to_pair(_finding(severity=Severity.WARN, score=65.0))
        assert "Monitor" in pair["corrected_response"]
        assert pair["rating"] == 3

    def test_ok_and_info_rate_low(self):
        assert st._mole_finding_to_pair(_finding(severity=Severity.OK))["rating"] == 1
        assert st._mole_finding_to_pair(_finding(severity=Severity.INFO))["rating"] == 1

    def test_user_message_names_component_and_check(self):
        pair = st._mole_finding_to_pair(
            _finding(check="system.thermal", component="system", severity=Severity.WARN, score=70.0)
        )
        assert "system" in pair["user_message"]
        assert "system.thermal" in pair["user_message"]


# ── _collect_mole_pairs ────────────────────────────────────────────────


class TestCollectMolePairs:
    def test_empty_report_yields_no_pairs(self):
        assert st._collect_mole_pairs(st.MoleReport()) == []

    def test_findings_become_pairs(self):
        from domain.core._internal.mole import MoleReport

        report = MoleReport(findings=[_finding(), _finding(severity=Severity.WARN)])
        pairs = st._collect_mole_pairs(report)
        assert len(pairs) == 2
        assert all(p["source"] == "mole" for p in pairs)


# ── _state_to_pairs — metacognitive (the closed gap) ────────────────────


class TestMetacognitivePair:
    def test_degraded_load_emits_remediation(self):
        pairs = st._state_to_pairs(
            _state(
                metacognitive={
                    "attention_level": 0.5,
                    "cognitive_load": 0.95,
                    "working_memory_usage": 0.8,
                    "processing_speed": 1.0,
                    "error_rate": 0.05,
                    "confidence_average": 0.9,
                    "monitoring_level": "ADAPTIVE",
                    "is_monitoring": True,
                }
            )
        )
        meta = [p for p in pairs if p["user_message"].startswith("Metacognitive state")]
        assert len(meta) == 1
        assert "elevated" in meta[0]["corrected_response"]
        assert meta[0]["source"] == "state"

    def test_nominal_state_emits_nominal(self):
        pairs = st._state_to_pairs(
            _state(
                metacognitive={
                    "attention_level": 0.9,
                    "cognitive_load": 0.3,
                    "working_memory_usage": 0.4,
                    "processing_speed": 1.2,
                    "error_rate": 0.01,
                    "confidence_average": 0.95,
                    "monitoring_level": "BASIC",
                    "is_monitoring": True,
                }
            )
        )
        meta = [p for p in pairs if p["user_message"].startswith("Metacognitive state")]
        assert len(meta) == 1
        assert "nominal" in meta[0]["corrected_response"]

    def test_low_confidence_alone_flags(self):
        pairs = st._state_to_pairs(
            _state(
                metacognitive={
                    "cognitive_load": 0.2,
                    "error_rate": 0.0,
                    "confidence_average": 0.4,
                    "is_monitoring": False,
                }
            )
        )
        meta = [p for p in pairs if p["user_message"].startswith("Metacognitive state")]
        assert "elevated" in meta[0]["corrected_response"]

    def test_empty_snapshot_still_emits_no_data_pair(self):
        # The async accessor drops under sync capture — degrade explicitly,
        # never drop the surface.
        pairs = st._state_to_pairs(_state(metacognitive={}))
        meta = [p for p in pairs if p["user_message"].startswith("Metacognitive state")]
        assert len(meta) == 1
        assert "No metacognitive snapshot" in meta[0]["corrected_response"]


# ── _state_to_pairs — full surface coverage ─────────────────────────────


class TestStateSurfaceCoverage:
    def test_every_state_surface_reaches_the_corpus(self):
        """All 12 State surfaces + server.inference/health sub-surfaces produce
        a pair — a captured surface that never reaches training is a dead end."""
        pairs = st._state_to_pairs(_state())
        messages = [p["user_message"] for p in pairs]
        joined = "\n".join(messages)
        for needle in (
            "Model state",  # server.model
            "Inference state",  # server.inference
            "Health state",  # server.health
            "Training state",  # state.training
            "System state",  # state.system (Mole findings)
            "Metacognitive state",  # state.metacognitive  <- the closed gap
            "Turbo training state",  # state.turbo
            "Soul state",  # state.soul
            "Shell state",  # state.shell
            "KV cache state",  # state.kv_cache
            "Qualia state",  # state.qualia
            "Config state",  # state.config
            "Entity repositories",  # state.entity_repos
            "Training sequence state",  # state.sequence
        ):
            assert needle in joined, f"State surface not represented: {needle}"

    def test_pair_count_matches_surface_count(self):
        # 12 State surfaces + server.inference + server.health = 14 pairs.
        pairs = st._state_to_pairs(_state())
        assert len(pairs) == 14

    def test_all_pairs_have_required_keys(self):
        for pair in st._state_to_pairs(_state()):
            assert {"user_message", "corrected_response", "rating", "source"} <= set(pair)
            assert isinstance(pair["rating"], int)
            assert pair["source"] == "state"


# ── _capture_metacognitive — the surface is actually populated ──────────


class TestMetacognitiveCapture:
    def test_capture_reads_sync_attribute_not_dropped(self):
        """Regression: the async getter used to drop under sync capture,
        leaving metacognitive permanently {}. The plain
        current_cognitive_state attribute is read instead."""
        snapshot = _capture_metacognitive()
        assert snapshot, "metacognitive capture returned {} — surface dropped"
        for key in (
            "attention_level",
            "cognitive_load",
            "working_memory_usage",
            "processing_speed",
            "error_rate",
            "confidence_average",
            "monitoring_level",
            "is_monitoring",
        ):
            assert key in snapshot, f"missing metacognitive key: {key}"
        assert isinstance(snapshot["cognitive_load"], (int, float))
        assert isinstance(snapshot["is_monitoring"], bool)

    def test_fresh_monitor_default_is_nominal_not_degraded(self):
        """With the monitor's own thresholds, the default snapshot must read
        nominal — otherwise the pair would flag a healthy default as degraded."""
        pairs = st._state_to_pairs(_state(metacognitive=_capture_metacognitive()))
        meta = [p for p in pairs if p["user_message"].startswith("Metacognitive state")]
        assert len(meta) == 1
        assert "nominal" in meta[0]["corrected_response"]
        assert "No metacognitive snapshot" not in meta[0]["corrected_response"]
