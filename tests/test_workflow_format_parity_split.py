"""The pre-commit formatter's tests live with the ruff pin, not in test-root.

Card 20261129_111815. ``scripts/format_staged.py`` is the env-less pre-commit
fallback, and ``tests/test_format_staged.py`` drives it against real git repos
(staged blob vs unstaged hunk, ``--check``, the executable bit) — it invokes
``python -m ruff`` itself, so it needs the formatter installed. Those five cases
ran in ``test-root``, which therefore installed its own ``ruff==0.16.8``: a
second copy of the pin ``lint`` already owns. Two copies drift, and then one job
verifies a different formatter than the other.

The move is only honest if both halves hold: ``lint`` runs the file, so the
behaviour is still gated on every PR, and ``test-root`` does not, so it cannot
fail on a toolchain it no longer installs. Deselecting a test is fine exactly
when another job still runs it — this gate is what makes that "exactly" true.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci_cd.yml"
FORMATTER_TESTS = "tests/test_format_staged.py"


def _job(name: str) -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"][name]


def _run_steps(job: dict) -> list[tuple[str, str]]:
    return [(step.get("name", "?"), step["run"]) for step in job["steps"] if "run" in step]


def test_lint_runs_the_formatter_tests_with_the_pinned_ruff() -> None:
    steps = _run_steps(_job("lint"))
    runners = [(name, run) for name, run in steps if FORMATTER_TESTS in run]
    assert runners, (
        f"lint no longer runs {FORMATTER_TESTS} — the move left the formatter's "
        "behaviour unowned, and test-root ignores it"
    )
    assert any("pytest" in run for _, run in runners), (
        f"lint must invoke pytest for {FORMATTER_TESTS}, not just mention it"
    )
    installed = " ".join(run for _, run in steps if "pip install" in run)
    assert "ruff==0.16.8" in installed, (
        "lint must keep the pinned ruff the formatter tests drive — an unpinned "
        "or missing install makes the moved tests verify a different formatter"
    )


def test_test_root_neither_installs_ruff_nor_collects_the_formatter_tests() -> None:
    steps = _run_steps(_job("test-root"))
    installed = " ".join(run for _, run in steps if "pip install" in run)
    assert "ruff" not in installed, (
        "test-root installs ruff again — the formatter tests live in lint now "
        f"(card 20261129_111815 moved {FORMATTER_TESTS} there)"
    )
    # A `pip install pytest` line is not a pytest invocation (the same trap the
    # testmon split gate hit); only the run step that actually collects counts.
    pytest_runs = [run for _, run in steps if "pytest" in run and "pip install" not in run]
    assert pytest_runs, "test-root has no pytest run step"
    for run in pytest_runs:
        assert f"--ignore={FORMATTER_TESTS}" in run, (
            f"test-root still collects {FORMATTER_TESTS} but no longer installs "
            "the ruff it drives — that is a red job, not a moved gate"
        )


def test_the_moved_file_still_exists() -> None:
    """An ignore pointing at a renamed file silently stops gating anything."""
    assert (REPO_ROOT / FORMATTER_TESTS).is_file()
