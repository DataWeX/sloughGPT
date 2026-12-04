"""Tests for scripts/check_lane_claims.py — the lane-claims advisory.

Policy: AGENTS.md "Lane claims" + the coordination-workflow skill.

The contract under test is the one the script's own docstring states —
"Advisory by default: always exit 0" — so the failure paths matter as much
as the happy path. A gate that reddens CI because a card id typo'd or a
store shape drifted would train sessions to bypass it (same reasoning as
tests/test_check_surface_scope.py). ``--strict`` is the ratchet.

Covered: path matching (the correlation the whole script rests on), dirty
path extraction, card path extraction, and both exit-code paths.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_lane_claims as gate  # noqa: E402

# ── matches: prefix/wildcard correlation ──────────────────────────────────


def test_matches_exact_and_prefix() -> None:
    assert gate.matches("scripts/check_lane_claims.py", "scripts/check_lane_claims.py")
    assert gate.matches("scripts/check_lane_claims.py", "scripts")
    assert gate.matches("packages/grib/src/grib/claims.py", "packages/grib")


def test_matches_is_boundary_anchored() -> None:
    """`scripts` must not swallow a sibling directory that merely starts with it."""
    assert not gate.matches("scriptsx/foo.py", "scripts")
    assert not gate.matches("domain/training/x.py", "domain/training/_internal")


def test_matches_wildcard() -> None:
    assert gate.matches("tests/core-py/test_a.py", "tests/core-py/*.py")
    assert not gate.matches("tests/core-py/sub/test_a.py", "tests/core-py/*.py")


# ── dirty_paths: porcelain parsing ────────────────────────────────────────


def test_dirty_paths_reads_porcelain(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "new.py").write_text("x\n")
    (tmp_path / "old.py").write_text("x\n")
    subprocess.run(["git", "add", "old.py"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "old.py").write_text("changed\n")
    paths = gate.dirty_paths(tmp_path)
    assert "new.py" in paths and "old.py" in paths


def test_dirty_paths_outside_git_is_empty(tmp_path: Path) -> None:
    assert gate.dirty_paths(tmp_path) == []


def test_dirty_paths_ignores_hook_env_overrides(tmp_path: Path, monkeypatch) -> None:
    """`cwd` must decide which checkout is read, even under a git hook.

    Git exports GIT_DIR/GIT_WORK_TREE into pre-commit's environment; without
    stripping them, `git status` in a FOREIGN worktree reports OUR files, so
    every foreign checkout appears to share our dirty set (2026-12-04: three
    sessions flagged as "sharing" one file none of them had).
    """
    mine = tmp_path / "mine"
    theirs = tmp_path / "theirs"
    for repo in (mine, theirs):
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        (repo / "tracked.py").write_text("x\n")
        subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"],
            cwd=repo,
            check=True,
        )
    (mine / "tracked.py").write_text("changed\n")  # only MINE is dirty

    # Simulate the hook environment: git pointing at MY checkout...
    monkeypatch.setenv("GIT_DIR", str(mine / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(mine))

    # ...so reading THEIR checkout must still report THEIR (clean) status.
    assert gate.dirty_paths(theirs) == []
    assert gate.dirty_paths(mine) == ["tracked.py"]


# ── card_paths: path tokens from the claimed card ─────────────────────────


def test_card_paths_extracts_repo_paths(tmp_path: Path) -> None:
    from grib.store import PlannerStore

    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    card = store.add_card(
        "advisory",
        description="Owns scripts/check_lane_claims.py and packages/grib/src/grib/claims.py",
    )
    tokens = gate.card_paths(tmp_path, card.id)
    assert "scripts/check_lane_claims.py" in tokens
    assert "packages/grib/src/grib/claims.py" in tokens


def test_card_paths_unknown_card_is_empty(tmp_path: Path) -> None:
    assert gate.card_paths(tmp_path, "nope") == []
    assert gate.card_paths(tmp_path, None) == []


# ── exit codes: advisory first, strict as the ratchet ─────────────────────


def _seed(tmp_path: Path, rows: list[dict]) -> None:
    (tmp_path / "claims.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def test_clean_checkout_is_ok_and_exit_zero(tmp_path: Path, capsys) -> None:
    _seed(tmp_path, [])
    code = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ok" in out


def test_foreign_worktree_claim_warns_but_exits_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    """Advisory contract: a real conflict still exits 0 without --strict."""
    here = "/some/checkout"
    monkeypatch.setattr(gate, "detect_git", lambda: (here, "feat/x"))
    monkeypatch.setattr(gate, "dirty_paths", lambda p: [])
    _seed(
        tmp_path,
        [
            {
                "ts": time.time(),  # fresh heartbeat — within TTL
                "event": "claim",
                "session": "ses-foreign",
                "card_id": None,
                "worktree": here,
                "branch": "feat/x",
                "ttl_min": 120,
            }
        ],
    )
    code = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine"])
    out = capsys.readouterr().out
    assert "ses-foreign" in out and "THEIR checkout" in out
    assert code == 0
    strict = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine", "--strict"])
    assert strict == 1


def test_expired_and_own_claims_are_silent(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(gate, "detect_git", lambda: ("/some/checkout", None))
    monkeypatch.setattr(gate, "dirty_paths", lambda p: [])
    _seed(
        tmp_path,
        [
            {  # heartbeat far past TTL -> expired, never blocks
                "ts": 0.0,
                "event": "claim",
                "session": "ses-dead",
                "card_id": None,
                "worktree": "/some/checkout",
                "branch": None,
                "ttl_min": 120,
            },
            {  # my own claim -> skipped
                "ts": time.time(),  # fresh heartbeat — within TTL
                "event": "claim",
                "session": "ses-mine",
                "card_id": None,
                "worktree": "/other",
                "branch": None,
                "ttl_min": 120,
            },
        ],
    )
    code = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ses-dead" not in out
    assert "ses-mine" not in out.replace("ses-mine)", "")  # header may echo id
    assert "conflict" not in out


def test_dirty_path_overlap_fires(tmp_path: Path, monkeypatch, capsys) -> None:
    from grib.store import PlannerStore

    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    card = store.add_card("x", description="touch scripts/check_lane_claims.py")
    monkeypatch.setattr(gate, "detect_git", lambda: ("/elsewhere", None))
    monkeypatch.setattr(gate, "dirty_paths", lambda p: ["scripts/check_lane_claims.py"])
    _seed(
        tmp_path,
        [
            {
                "ts": time.time(),  # fresh heartbeat — within TTL
                "event": "claim",
                "session": "ses-foreign",
                "card_id": card.id,
                "worktree": "/other-checkout",  # NOT here -> branch (b), not (a)
                "branch": None,
                "ttl_min": 120,
            }
        ],
    )
    code = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine"])
    out = capsys.readouterr().out
    assert code == 0
    assert "dirty path(s) match" in out
    assert "scripts/check_lane_claims.py" in out


def test_card_prose_mention_never_blocks(tmp_path: Path, monkeypatch, capsys) -> None:
    """Prose is intent, not ownership — it must not fail --strict.

    Regression guard for the 2026-11-29 false positive: a card whose
    description named `apps/web` blocked every dirty web file in every
    worktree, though the other session never touched those files.
    """
    from grib.store import PlannerStore

    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    card = store.add_card("x", description="rework apps/web chat panel")
    monkeypatch.setattr(gate, "detect_git", lambda: ("/elsewhere", None))

    def _dirty(p) -> list[str]:
        # Only MY checkout has the file dirty; theirs is clean — so the only
        # finding possible is the card-prose mention.
        return ["apps/web/features/chat/ChatPageSections.tsx"] if str(p) == "/elsewhere" else []

    monkeypatch.setattr(gate, "dirty_paths", _dirty)
    _seed(
        tmp_path,
        [
            {
                "ts": time.time(),
                "event": "claim",
                "session": "ses-foreign",
                "card_id": card.id,
                "worktree": "/other-checkout",  # not here, and no shared dirty file
                "branch": None,
                "ttl_min": 120,
            }
        ],
    )
    strict = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine", "--strict"])
    out = capsys.readouterr().out
    assert strict == 0, "card prose must never block a commit"
    assert "note:" in out and "none blocking" in out


def test_same_file_dirty_in_two_checkouts_blocks(tmp_path: Path, monkeypatch, capsys) -> None:
    """A file dirty in both checkouts is the same-fate pair — that blocks."""
    shared = "apps/web/lib/voice-controller.ts"
    monkeypatch.setattr(gate, "detect_git", lambda: ("/mine", None))

    def _dirty(p) -> list[str]:
        # Mine has the shared file; theirs has it plus an unrelated file.
        return [shared] if str(p) == "/mine" else [shared, "apps/web/other.ts"]

    monkeypatch.setattr(gate, "dirty_paths", _dirty)
    _seed(
        tmp_path,
        [
            {
                "ts": time.time(),
                "event": "claim",
                "session": "ses-foreign",
                "card_id": None,
                "worktree": "/theirs",
                "branch": None,
                "ttl_min": 120,
            }
        ],
    )
    strict = gate.main(["--board-dir", str(tmp_path), "--session", "ses-mine", "--strict"])
    out = capsys.readouterr().out
    assert strict == 1, "a file dirty in two checkouts must block under --strict"
    assert "also dirty in ses-foreign's checkout" in out
    assert shared in out
    assert "conflict(s)" in out
