"""Version registry state + transition ledger (apps/api/server/version.py)."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

PY_PATH = Path(__file__).resolve().parents[1] / "version.py"


def _load():
    spec = importlib.util.spec_from_file_location("slo_server_version", PY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


version = _load()
NOW = datetime(2026, 12, 20, tzinfo=UTC)


@pytest.fixture()
def ledger(tmp_path):
    return tmp_path / "version_history.jsonl"


def test_every_feature_has_valid_state_and_dates():
    for name, info in version.FEATURE_VERSIONS.items():
        assert info["state"] in version.VERSION_STATES, name
        assert version._SEMVER_RE.match(info["api"]), name
        assert version._DATE_RE.match(info["releasedAt"]), name
        assert version._DATE_RE.match(info["updatedAt"]), name
        assert info["updatedAt"] >= info["releasedAt"], name


def test_registry_covers_backend_features_and_icons():
    for name in (
        "core",
        "chat",
        "models",
        "training",
        "feedback",
        "datasets",
        "souls",
        "memory",
        "multimodal",
        "vector",
        "security",
        "vm",
        "shell",
        "infer",
        "tokenizer",
        "benchmark",
        "icons",
    ):
        assert name in version.FEATURE_VERSIONS


def test_record_version_transition_appends_entry(ledger):
    entry = version.record_version_transition(
        "core", to_api="1.1.0", reason="add state tracking", now=NOW, path=ledger
    )
    assert entry["kind"] == "version"
    assert entry["from"] == {"api": "1.0.0", "state": "stable"}
    assert entry["to"] == {"api": "1.1.0", "state": "stable"}
    lines = ledger.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["feature"] == "core"


def test_record_state_only_and_both_kinds(ledger):
    entry = version.record_version_transition("chat", to_state="beta", path=ledger)
    assert entry["kind"] == "state"
    # Kind describes the transition vs the registry (recording does not
    # mutate it): chat is 1.0.0/stable, so changing both fields below is a
    # version+state transition. (to_state="stable" would be version-only.)
    entry = version.record_version_transition(
        "chat", to_api="2.0.0", to_state="experimental", path=ledger
    )
    assert entry["kind"] == "version+state"


def test_record_rejects_unknown_feature_bad_values_and_no_change(ledger):
    with pytest.raises(KeyError):
        version.record_version_transition("nope", to_api="1.0.0", path=ledger)
    with pytest.raises(ValueError):
        version.record_version_transition("core", to_api="1.0", path=ledger)
    with pytest.raises(ValueError):
        version.record_version_transition("core", to_state="gold", path=ledger)
    with pytest.raises(ValueError, match="No version/state change"):
        version.record_version_transition("core", path=ledger)
    assert not ledger.exists()


def test_initial_registration_entry_and_duplicate_guard(ledger):
    entry = version.record_version_transition(
        "core", now=NOW, path=ledger, initial=True, reason="Initial registration"
    )
    assert entry["kind"] == "register"
    assert entry["from"] is None
    with pytest.raises(ValueError, match="already has a registration"):
        version.record_version_transition("core", path=ledger, initial=True)


def test_read_history_skips_malformed_lines_and_limits(ledger):
    version.record_version_transition("core", to_api="1.1.0", path=ledger)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write('not json\n\n{"no_feature": true}\n')
    version.record_version_transition("chat", to_state="beta", path=ledger)
    assert len(version.read_version_history(ledger)) == 2
    limited = version.read_version_history(ledger, limit=1)
    assert len(limited) == 1
    assert limited[0]["feature"] == "chat"


def test_read_history_missing_file_is_empty(tmp_path):
    assert version.read_version_history(tmp_path / "absent.jsonl") == []


def test_version_info_includes_transitions(ledger):
    version.record_version_transition("core", to_api="1.1.0", path=ledger)
    info = version.version_info(transitions_path=ledger)
    assert info["features"]["core"]["state"] == "stable"
    assert len(info["transitions"]) == 1
    assert info["transitions"][0]["to"]["api"] == "1.1.0"
