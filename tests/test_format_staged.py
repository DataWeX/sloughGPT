"""Tests for scripts/format_staged.py — the env-less pre-commit fallback.

The hook must format what is *staged* without staging anything else: an
unstaged hunk in the same file stays unstaged, and the working-tree copy is
only rewritten when it had no unstaged changes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "format_staged.py"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    return tmp_path


def test_formats_the_staged_blob_and_the_index(repo: Path) -> None:
    target = repo / "a.py"
    target.write_text("x=1\n")

    _git(repo, "add", "a.py")
    result = _run(repo)

    assert result.returncode == 0, result.stderr
    assert _git(repo, "show", ":a.py").stdout == "x = 1\n"
    assert target.read_text() == "x = 1\n"


def test_unstaged_hunks_are_never_staged(repo: Path) -> None:
    target = repo / "a.py"
    target.write_text("x=1\n")
    _git(repo, "add", "a.py")
    target.write_text("x=1\ny=2\n")  # unstaged edit after staging

    result = _run(repo)

    assert result.returncode == 0, result.stderr
    # The index holds the formatted *staged* content...
    assert _git(repo, "show", ":a.py").stdout == "x = 1\n"
    # ...and the developer's unstaged edit is untouched on disk.
    assert target.read_text() == "x=1\ny=2\n"


def test_check_mode_reports_without_writing(repo: Path) -> None:
    target = repo / "a.py"
    target.write_text("x=1\n")
    _git(repo, "add", "a.py")

    result = _run(repo, "--check")

    assert result.returncode == 1
    assert "a.py" in result.stdout
    assert _git(repo, "show", ":a.py").stdout == "x=1\n"


def test_no_staged_python_is_a_noop(repo: Path) -> None:
    (repo / "a.txt").write_text("x")
    _git(repo, "add", "a.txt")

    result = _run(repo)

    assert result.returncode == 0
    assert result.stdout == ""


def test_executable_mode_is_preserved(repo: Path) -> None:
    target = repo / "tool.py"
    target.write_text("x=1\n")
    target.chmod(0o755)
    _git(repo, "add", "tool.py")

    assert _run(repo).returncode == 0

    staged = _git(repo, "ls-files", "--stage", "--", "tool.py").stdout
    assert staged.startswith("100755 ")
    assert _git(repo, "show", ":tool.py").stdout == "x = 1\n"
