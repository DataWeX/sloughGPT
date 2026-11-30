"""Main's full suite keeps the coverage gate and the testmon record in SEPARATE passes.

Card 20261104_085623 follow-up. pytest-cov and pytest-testmon both drive
coverage's ``CTracer``; under xdist their collectors stop out of LIFO order
at session end (``coverage/collector.py``: ``assert self._collectors[-1] is
self``) → INTERNALERROR exit 3 *after* the whole suite passed — main run
44542985298 (2026-11-19): 42596 passed, then
``Expected current collector to be <CTracer>, but it's <CTracer>``.

Each pass alone is CI-proven: ``--cov`` + ``-n auto`` without testmon is the
pre-card behavior; ``--testmon-noselect`` + ``-n auto`` without coverage is
every PR run of #353. This gate fails if a future edit merges them back into
one pytest command, or drops either pass entirely.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci_cd.yml"


def _test_core_py_run_steps() -> list[tuple[str, str]]:
    """(step name, run script) for every run-step of the test-core-py job."""
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["test-core-py"]
    return [
        (step.get("name", "?"), step["run"])
        for step in job["steps"]
        if "run" in step and "pytest" in step.get("run", "")
    ]


def test_coverage_and_testmon_never_share_one_pytest_command() -> None:
    """One pytest invocation may carry --cov XOR --testmon-*, never both."""
    steps = _test_core_py_run_steps()
    assert steps, "test-core-py has no pytest run step"
    for name, run in steps:
        has_cov = "--cov=" in run
        has_testmon = "--testmon" in run
        assert not (has_cov and has_testmon), (
            f"step {name!r} mixes the coverage gate and testmon recording in "
            "one pytest command — two CTracers stop out of LIFO order under "
            "xdist and crash the run after all tests passed (main run "
            "44542985298)"
        )


def test_both_passes_exist() -> None:
    """The split must not be 'solved' by deleting one of the passes."""
    steps = _test_core_py_run_steps()
    assert any("--cov=domain" in run for _, run in steps), (
        "the full-suite coverage gate (fail-under=50) is missing"
    )
    assert any("--testmon-noselect" in run for _, run in steps), (
        "the testmon recording pass is missing — PRs would restore a stale "
        "DB and over-select forever (never under-select, but the closure "
        "degrades to the full suite)"
    )


# ── the emulator-bound file stays out of the shards' critical path ──
# Card 20261128_101813 (CI wall time: measure, then cut the check that
# blocks >20 min). Measured 2026-11-30 over 8 main pushes: test-core-py (4)
# was p50 1466s / p95 2189s, and 87% of that shard's pytest time was ONE
# file (1333s of 1531s, --durations=25 on run 46357377011). Its 23 tests
# emulate an x86 machine for millions of interpreter steps. The cost is the
# TESTMON tracer, not the code: same box, same 23 tests — 29s bare, 30s
# with --cov=domain (no_cover works), >20 min with --testmon-noselect.
# So the lever is placement plus removing the tracer: run it once, alone,
# untraced, in parallel with the shards.

VM_LIFE = "tests/core-py/test_vm_life_program.py"


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def _shell_lines(run: str) -> str:
    """Only the shell lines of a step — comments explain, they do not run.

    (A substring search over the whole block matched the comment that says
    "No --cov", the same defect the devtools boundary gate just fixed: a
    string that names a thing is not a call to it.)
    """
    return "\n".join(line for line in run.splitlines() if not line.lstrip().startswith("#"))


def test_the_emulator_bound_file_runs_once_off_the_shard_path() -> None:
    """Main pushes ignore it in the shards and run it once, in its own job."""
    jobs = _jobs()
    env = jobs["test-core-py"]["env"]
    assert VM_LIFE in env.get("SLO_IGNORE_VM_LIFE", ""), (
        "the shards no longer ignore test_vm_life_program.py — it will set "
        "the critical path for every other core-py test again (87% of "
        "shard 4 measured 2026-11-30)"
    )
    shard_runs = [
        (name, run)
        for name, run in _test_core_py_run_steps()
        if "--cov=domain" in run or "--testmon-noselect" in run
    ]
    assert len(shard_runs) == 2, (
        f"expected the two full-suite passes, found {[n for n, _ in shard_runs]}"
    )
    for name, run in shard_runs:
        assert "$SLO_IGNORE_VM_LIFE" in run, (
            f"step {name!r} does not apply $SLO_IGNORE_VM_LIFE — the ignore "
            "is declared but never passed, so the shards run the file anyway "
            "and it sets the critical path again"
        )

    lifers = [
        (step.get("name", "?"), step["run"])
        for step in jobs["test-vm-life"]["steps"]
        if "run" in step and "-m pytest" in step.get("run", "")
    ]
    assert len(lifers) == 1, (
        f"test-vm-life must run the file in exactly one pytest pass, found "
        f"{[n for n, _ in lifers]} — a second pass is the duplicate work this "
        "job exists to remove"
    )
    name, run = lifers[0]
    command = _shell_lines(run)
    assert VM_LIFE in command, f"step {name!r} does not run {VM_LIFE}"
    assert "--cov" not in command, (
        f"step {name!r} measures coverage — the module is marked no_cover, so "
        "the tracer is pure waste on the most CPU-bound file we have"
    )
    assert "--testmon" not in command, (
        f"step {name!r} turns on the testmon tracer. Measured on the same 23 "
        "tests: 29s bare vs >20 min traced — this file's cost IS the tracer, "
        "so recording it here reintroduces the entire 20 minutes the job "
        "exists to remove"
    )
    assert "--durations" in command, (
        f"step {name!r} drops the straggler profile — the next rebalance "
        "would be a feeling instead of evidence"
    )
    assert jobs["test-vm-life"].get("timeout-minutes"), (
        "test-vm-life has no timeout-minutes (tests/test_workflow_timeouts.py)"
    )


def test_the_shards_still_record_the_vm_modules() -> None:
    """Dropping this file's recording is only safe while its dependencies are
    still recorded by the other core-py VM tests — otherwise a vm.py change
    selects nothing at all on a PR (under-selection is the dangerous
    direction)."""
    record_steps = [run for name, run in _test_core_py_run_steps() if "--testmon-noselect" in run]
    assert record_steps, "main's testmon recording pass is missing"
    # The VM suite is not excluded from the recording pass; only the one
    # emulator-bound file is.
    ignored = [
        line
        for run in record_steps
        for line in run.splitlines()
        if line.strip().startswith("--ignore=")
    ]
    vm_ignores = [i for i in ignored if "vm" in i]
    assert [i for i in vm_ignores if "test_vm_life_program" not in i] == [], (
        f"the recording pass ignores more than the one emulator file: {vm_ignores} "
        "— the other VM tests are what keep a vm.py change selecting on a PR"
    )


def test_the_isolated_file_is_declared_slow_where_the_repo_declares_slowness() -> None:
    """ "Slow" has one home: scripts/slow_paths.txt. CI's isolation is a
    projection of that list, not a second opinion — a file CI pulls out of
    the shards must already be known-slow to the local loop too, and a file
    removed from the list must come back to the shards."""
    declared = {
        line.strip()
        for line in (REPO_ROOT / "scripts" / "slow_paths.txt").read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert VM_LIFE in declared, (
        f"{VM_LIFE} is isolated out of CI's shards but is not in "
        "scripts/slow_paths.txt — the two declarations of 'slow' have drifted"
    )
