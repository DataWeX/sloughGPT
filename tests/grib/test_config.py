"""
Tests for planner.config — repo-aware path resolution, backend inference,
and the shared status <-> column maps.
"""

import json
from pathlib import Path

import pytest
from grib import config


def _write_board(root: Path) -> Path:
    board = root / ".kanban" / "board.json"
    board.parent.mkdir(parents=True, exist_ok=True)
    board.write_text(json.dumps({"cards": []}))
    return root


# ---------------------------------------------------------------------------
# find_project_root
# ---------------------------------------------------------------------------


def test_find_project_root_finds_nearest_ancestor(tmp_path):
    root = _write_board(tmp_path)
    nested = root / "a" / "b" / "c"
    nested.mkdir(parents=True)
    assert config.find_project_root(nested) == root


def test_find_project_root_finds_jsonl_only(tmp_path):
    """The canonical board.jsonl alone is enough to claim a project root."""
    root = tmp_path
    (root / ".kanban").mkdir()
    (root / ".kanban" / "board.jsonl").write_text(
        '{"schema": "planner/1", "name": "b", "columns": []}\n'
    )
    nested = root / "x" / "y"
    nested.mkdir(parents=True)
    assert config.find_project_root(nested) == root


def test_find_project_root_returns_none_without_board(tmp_path):
    assert config.find_project_root(tmp_path) is None


def test_find_project_root_ignores_board_without_file(tmp_path):
    (tmp_path / ".kanban").mkdir()
    assert config.find_project_root(tmp_path) is None


def test_find_project_root_falls_back_to_package_location(tmp_path, monkeypatch):
    root = _write_board(tmp_path / "proj")
    monkeypatch.setattr(
        config,
        "__file__",
        str(root / "packages" / "grib" / "src" / "grib" / "config.py"),
    )
    (tmp_path / "elsewhere").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert config.find_project_root() == root


def test_find_project_root_explicit_start_ignores_package_fallback(tmp_path, monkeypatch):
    root = _write_board(tmp_path / "proj")
    monkeypatch.setattr(config, "__file__", str(root / "config.py"))
    other = tmp_path / "elsewhere" / "deep"
    other.mkdir(parents=True)
    assert config.find_project_root(other) is None


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def test_default_notes_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIB_NOTES_DIR", str(tmp_path / "env-notes"))
    assert config.default_notes_dir() == tmp_path / "env-notes"


def test_default_board_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIB_BOARD_DIR", str(tmp_path / "env-board"))
    assert config.default_board_dir() == tmp_path / "env-board"


def test_default_dirs_ignore_repo_root_by_default(tmp_path, monkeypatch):
    """Canonical-state flip: repo detection no longer wins by default —
    mutable planner state must not live inside code checkouts (worktrees
    fork it per checkout)."""
    root = _write_board(tmp_path)
    monkeypatch.delenv("GRIB_REPO_LOCAL", raising=False)
    monkeypatch.setattr(config, "find_project_root", lambda start=None: root)
    assert config.default_notes_dir() == config.NOTES_FALLBACK
    assert config.default_board_dir() == config.BOARD_FALLBACK


def test_default_dirs_repo_local_opt_in(tmp_path, monkeypatch):
    root = _write_board(tmp_path)
    monkeypatch.setenv("GRIB_REPO_LOCAL", "1")
    monkeypatch.setattr(config, "find_project_root", lambda start=None: root)
    assert config.default_notes_dir() == root / ".dev-notes"
    assert config.default_board_dir() == root / ".kanban"


def test_repo_local_opt_in_ignores_falsey_values(tmp_path, monkeypatch):
    root = _write_board(tmp_path)
    monkeypatch.setattr(config, "find_project_root", lambda start=None: root)
    for value in ("", "0", "false"):
        monkeypatch.setenv("GRIB_REPO_LOCAL", value)
        assert config.default_board_dir() == config.BOARD_FALLBACK


def test_default_dirs_fall_back_to_user_config(monkeypatch):
    monkeypatch.delenv("GRIB_REPO_LOCAL", raising=False)
    monkeypatch.setattr(config, "find_project_root", lambda start=None: None)
    assert config.default_notes_dir() == config.NOTES_FALLBACK
    assert config.default_board_dir() == config.BOARD_FALLBACK


# ---------------------------------------------------------------------------
# Backend inference
# ---------------------------------------------------------------------------


def test_default_backend_env_override(monkeypatch):
    monkeypatch.setenv("GRIB_BACKEND", "mogdb")
    assert config.default_backend() == "mogdb"


def test_default_backend_ignores_invalid_env(monkeypatch):
    monkeypatch.setenv("GRIB_BACKEND", "bogus")
    assert config.default_backend() in config.BACKENDS


def test_default_backend_infers_mogdb_from_journal(tmp_path):
    notes = tmp_path / "notes"
    (notes / "store").mkdir(parents=True)
    (notes / "store" / "notes.journal.jsonl").write_text("")
    assert config.default_backend(notes_dir=notes) == "mogdb"


def test_default_backend_infers_file_without_journal(tmp_path):
    assert config.default_backend(notes_dir=tmp_path / "notes") == "file"


def test_default_backend_infers_from_default_notes_dir(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    (notes / "store").mkdir(parents=True)
    (notes / "store" / "notes.journal.jsonl").write_text("")
    monkeypatch.setattr(config, "default_notes_dir", lambda: notes)
    monkeypatch.delenv("GRIB_BACKEND", raising=False)
    assert config.default_backend() == "mogdb"


# ---------------------------------------------------------------------------
# Status <-> column maps
# ---------------------------------------------------------------------------


def test_every_status_has_a_column():
    for status in config.STATUSES:
        assert config.STATUS_TO_COLUMN[status] in config.COLUMN_TO_STATUS


def test_status_to_column_mapping():
    expected = {
        "done": "done",
        "verify": "verify",
        "review": "review",
        "wip": "doing",
        "doing": "doing",
        "blocked": "blocked",
        "todo": "ready",
        "open": "ready",
        "ready": "ready",
        "inbox": "inbox",
        "": "ready",
    }
    for status, col in expected.items():
        assert config.STATUS_TO_COLUMN[status] == col


def test_column_to_status_mapping():
    expected = {
        "inbox": "inbox",
        "ready": "open",
        "doing": "wip",
        "review": "review",
        "verify": "verify",
        "blocked": "blocked",
        "done": "done",
    }
    for col, status in expected.items():
        assert config.COLUMN_TO_STATUS[col] == status


def test_status_column_maps_retract():
    # Sync projects note status -> column on every run; if the round trip
    # through COLUMN_TO_STATUS left a column, a parked card would snap back
    # (the revert class of card 20261102_001441).
    for col in config.COLUMN_TO_STATUS:
        assert config.STATUS_TO_COLUMN[config.COLUMN_TO_STATUS[col]] == col


def test_default_columns_match_planner_engine_states():
    # The board vocabulary and the transition engine's states are one
    # vocabulary (card 20261207_044630): a forward move through the engine
    # must never 409 "Unknown state" for a column the board declares.
    pytest.importorskip("planner.engine")
    from grib.kanban import DEFAULT_COLUMNS
    from planner.engine import CardState

    # Set parity: the vocabulary is one; board column order is presentation
    # (blocked parks before done on the board, after it in the enum).
    assert {c["name"] for c in DEFAULT_COLUMNS} == {s.value for s in CardState}
