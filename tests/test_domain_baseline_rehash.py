"""Tests for scripts/domain_baseline_rehash.py — the pre-push drift gate.

The gate must judge the COMMIT being pushed, against the baseline that commit
actually carries, and only for the dirs that push moves. The landed variant
read the baseline from the working tree, so an uncommitted rehash masked a
stale push (green locally, red in CI) — that false-green is pinned here.

CI checks out shallow (no fetch-depth), so every scenario builds its own
fixture repo instead of asserting against this repository's history.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "domain_baseline_rehash.py"


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # The script resolves REPO from its own location, so it runs from a copy
    # inside the fixture — same bytes, fixture as the repo under test.
    return subprocess.run(
        [sys.executable, str(repo / "scripts" / "domain_baseline_rehash.py"), *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Fixture with two domain dirs and a committed, matching baseline."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "domain_baseline_rehash.py")

    for name, body in (("training", "x = 1\n"), ("cognition", "y = 2\n")):
        d = tmp_path / "domain" / name
        d.mkdir(parents=True)
        (d / "mod.py").write_text(body)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "dirs")

    dirs = {
        name: {"tree_hash": _git(tmp_path, "rev-parse", f"HEAD:domain/{name}")}
        for name in ("training", "cognition")
    }
    baseline = tmp_path / "domain" / "domain-baseline.json"
    baseline.write_text(
        json.dumps(
            {"metadata": {"recorded_commit": _git(tmp_path, "rev-parse", "HEAD")}, "dirs": dirs},
            indent=2,
        )
        + "\n"
    )
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "baseline")
    return tmp_path


def _commit_domain_change(repo: Path) -> str:
    """Change a domain dir and commit WITHOUT rehashing -> drift at that sha."""
    (repo / "domain" / "training" / "mod.py").write_text("x = 1  # changed\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "training change, no rehash")
    return _git(repo, "rev-parse", "HEAD")


def test_matching_baseline_is_green(repo: Path) -> None:
    result = _run(repo, "--check", "--rev", "HEAD")

    assert result.returncode == 0, result.stdout + result.stderr


def test_drift_is_caught_at_the_rev(repo: Path) -> None:
    sha = _commit_domain_change(repo)

    result = _run(repo, "--check", "--rev", sha)

    assert result.returncode == 1
    assert "training" in result.stdout
    assert "cognition" not in result.stdout


def test_uncommitted_rehash_cannot_mask_a_stale_push(repo: Path) -> None:
    """The false-green: a fresh working-tree baseline hides a stale commit.

    Rewrite mode updates only the working tree. The landed gate ran `--check`
    with no `--rev`, read that fresh copy, and passed — while the pushed
    commit still carried the stale baseline CI judges.
    """
    _commit_domain_change(repo)
    assert _run(repo).returncode == 0  # rewrite lands in the working tree only
    committed = _git(repo, "show", "HEAD:domain/domain-baseline.json")
    assert (repo / "domain" / "domain-baseline.json").read_text() != committed

    working_tree_says = _run(repo, "--check")  # what the landed gate judged
    pushed_sha_says = _run(repo, "--check", "--rev", "HEAD")

    assert working_tree_says.returncode == 0  # the false-green, pinned
    assert pushed_sha_says.returncode == 1  # what the gate must judge


def test_uncommitted_domain_change_is_not_reported_as_no_drift(repo: Path) -> None:
    """The documented local loop: edit, rehash, commit.

    Before the commit HEAD still holds the old content, so hashing HEAD printed
    "no drift" over a stale baseline and only CI caught the drift. The default
    check must judge the tree the user is about to commit.
    """
    (repo / "domain" / "training" / "mod.py").write_text("x = 1  # changed\n")

    result = _run(repo, "--check")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "training" in result.stdout
    assert "no drift" not in result.stdout


def test_rewrite_hashes_the_working_tree_so_the_commit_is_green(repo: Path) -> None:
    (repo / "domain" / "training" / "mod.py").write_text("x = 1  # changed\n")

    assert _run(repo).returncode == 0
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "training change + rehash")

    assert _run(repo, "--check", "--rev", "HEAD").returncode == 0
    assert _run(repo, "--check").returncode == 0


def test_untracked_domain_dir_must_be_catalogued(repo: Path) -> None:
    """A dir on disk but not in HEAD is a hand-edit case, not silence."""
    newdir = repo / "domain" / "newdir"
    newdir.mkdir()
    (newdir / "mod.py").write_text("z = 3\n")

    result = _run(repo, "--check")

    assert result.returncode == 2
    assert "newdir" in result.stderr


def test_range_that_moves_no_domain_dir_pays_nothing(repo: Path) -> None:
    """A push onto a red base is judged on its own dirs only."""
    drifted = _commit_domain_change(repo)
    (repo / "README.md").write_text("docs\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "non-domain change")
    tip = _git(repo, "rev-parse", "HEAD")

    whole = _run(repo, "--check", "--rev", tip)
    scoped = _run(repo, "--check", "--rev", tip, "--since", drifted)

    assert whole.returncode == 1  # inherited drift exists at the tip...
    assert scoped.returncode == 0  # ...but this range did not move it
    assert "nothing to check" in scoped.stdout


def test_scoped_range_still_judges_the_dirs_it_moves(repo: Path) -> None:
    drifted = _commit_domain_change(repo)
    baseline_sha = _git(repo, "rev-parse", "HEAD^")

    scoped = _run(repo, "--check", "--rev", drifted, "--since", baseline_sha)

    assert scoped.returncode == 1  # the range moved training -> judged
    assert "training" in scoped.stdout


def test_domain_root_files_name_no_dir(repo: Path) -> None:
    """domain/domain-baseline.json alone is not a dir to hash."""
    result = _run(repo, "--check", "--rev", "HEAD", "--since", "HEAD^")

    assert result.returncode == 0
    assert "nothing to check" in result.stdout


def test_since_requires_rev(repo: Path) -> None:
    result = _run(repo, "--check", "--since", "HEAD")

    assert result.returncode == 2
    assert "--since requires --rev" in result.stderr


def test_rev_is_check_only(repo: Path) -> None:
    result = _run(repo, "--rev", "HEAD")

    assert result.returncode == 2
    assert "--check-only" in result.stderr
