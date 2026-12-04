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
    # Two passes, deliberately (card 20261130_132042): select-and-record puts
    # the file's rows into the DB PRs select against, and the untraced
    # backstop keeps a main push exercising the emulator regardless.
    assert len(lifers) == 2, (
        "test-vm-life must run the file in exactly two passes — select-and-record "
        f"plus the untraced backstop — found {[n for n, _ in lifers]}"
    )
    select = [(n, r) for n, r in lifers if "--testmon-forceselect" in r]
    backstop = [(n, r) for n, r in lifers if "--testmon-forceselect" not in r]
    assert len(select) == 1 and len(backstop) == 1, (
        f"expected one select-and-record and one untraced pass, found {[n for n, _ in lifers]}"
    )

    name, run = select[0]
    command = _shell_lines(run)
    assert VM_LIFE in command, f"step {name!r} does not run {VM_LIFE}"
    assert "--testmon-forceselect" in command, (
        f"step {name!r} must force selection: pytest.ini's addopts carry "
        '`-m "not slow"`, and testmon silently DISABLES selection under '
        "-m/-k/--lf. A plain --testmon here records everything again and "
        "looks like a fix while paying the full 40x tracer"
    )
    assert "--testmon-noselect" not in command, (
        f"step {name!r} records everything. Measured on the same 23 tests: "
        "29s bare vs >20 min traced — recording all of them is the cost this "
        "job exists to remove; only a dependency change may select them"
    )
    assert "--cov" not in command, (
        f"step {name!r} measures coverage — the module is marked no_cover, so "
        "the tracer is pure waste on the most CPU-bound file we have"
    )

    name, run = backstop[0]
    command = _shell_lines(run)
    assert VM_LIFE in command, f"step {name!r} does not run {VM_LIFE}"
    assert "--testmon" not in command, (
        f"step {name!r} turns on the testmon tracer. Plain pytest writes no "
        "testmon data (the plugin only initialises under --testmon-*), so "
        "this pass is the 29s run; adding --testmon-* here reintroduces the "
        "entire 20 minutes the job exists to remove"
    )
    assert "--durations" in command, (
        f"step {name!r} drops the straggler profile — the next rebalance "
        "would be a feeling instead of evidence"
    )
    assert jobs["test-vm-life"].get("timeout-minutes"), (
        "test-vm-life has no timeout-minutes (tests/test_workflow_timeouts.py)"
    )
    # 45, not 20: a dependency change selects the file and the tracer runs.
    # 20 would turn the design's one legitimate slow path into a red job.
    assert int(jobs["test-vm-life"]["timeout-minutes"]) >= 45, (
        "test-vm-life's timeout cannot cover the traced select pass (>22 min "
        "measured for all 23) — a real dependency change would fail the job"
    )


def _pip_packages(job: dict) -> set[str]:
    """Packages a job's pip-install steps pin (comments excluded)."""
    packages: set[str] = set()
    for step in job["steps"]:
        for line in _shell_lines(step.get("run", "")).splitlines():
            tokens = line.split()
            if "pip" not in tokens or "install" not in tokens:
                continue
            tail = tokens[tokens.index("install") + 1 :]
            for token in tail:
                if token.startswith("-") or token.startswith("$"):
                    continue
                packages.add(token.split("==")[0])
    return packages


def test_the_two_testmon_writers_share_one_environment_fingerprint() -> None:
    """testmon keys the DB on (environment_name, system_packages,
    python_version). A writer with a different package set inserts a NEW
    environment and DELETEs the old one — ``test_execution`` cascades away
    and the whole recording is wiped ("All tests have to be re-executed").
    The vm-life job writes into the same DB, so its install list must be the
    shards' install list, tracers included."""
    jobs = _jobs()
    shard_pkgs = _pip_packages(jobs["test-core-py"])
    life_pkgs = _pip_packages(jobs["test-vm-life"])
    assert shard_pkgs, "test-core-py has no pip install step to compare"
    assert life_pkgs == shard_pkgs, (
        "test-vm-life installs a different package set than test-core-py — "
        "testmon would delete the canonical recording on the next select "
        f"(only in one: {sorted(life_pkgs ^ shard_pkgs)})"
    )


def test_the_vm_life_recording_reaches_the_db_prs_select() -> None:
    """The fragment is worthless unless main's merge folds it into the DB PRs
    restore — otherwise the file stays 'new' to testmon and every PR pays the
    >22 min tracer again (card 20261130_132042)."""
    jobs = _jobs()
    life = jobs["test-vm-life"]
    restores = [s for s in life["steps"] if s.get("uses") == "actions/cache/restore@v4"]
    assert restores, "test-vm-life restores no testmon DB to select against"
    assert restores[0]["with"]["path"] == ".testmondata"
    uploads = [
        s
        for s in life["steps"]
        if s.get("uses", "").startswith("actions/upload-artifact")
        and s.get("with", {}).get("name") == "vm-life-testmondata"
    ]
    assert uploads, "test-vm-life uploads no recording fragment"

    merge = jobs["test-core-py-record-merge"]
    assert "test-vm-life" in (merge.get("needs") or []), (
        "the merge job does not wait for test-vm-life — its fragment would "
        "never be in the run that saves the selection DB"
    )
    downloads = [
        s
        for s in merge["steps"]
        if s.get("uses", "").startswith("actions/download-artifact")
        and s.get("with", {}).get("name") == "vm-life-testmondata"
    ]
    assert downloads, "the merge job never downloads the vm-life fragment"
    # With `name` set, download-artifact extracts the artifact's contents
    # directly into `path` (default $GITHUB_WORKSPACE) — it does NOT create an
    # artifact-named subdir. A default path would therefore drop the fragment's
    # .testmondata onto the merge's own output file.
    dest = downloads[0].get("with", {}).get("path")
    assert dest and dest not in (".", "${{ github.workspace }}"), (
        "the vm-life artifact download must set a dedicated path — "
        "download-artifact with `name` writes into `path` directly, so the "
        "default would place the fragment's .testmondata on the merge's own "
        f"output path; got path={dest!r}"
    )
    command = _shell_lines(
        "\n".join(step.get("run", "") for step in merge["steps"] if "run" in step)
    )
    assert f"--overlay {dest}/.testmondata" in command, (
        f"the merge does not read the fragment from where it was downloaded "
        f"({dest}/.testmondata) — a mismatch silently merges the wrong file "
        "or nothing at all"
    )
    assert "--overlay vm-life-testmondata/.testmondata" in command, (
        "the fragment is downloaded but not merged — merge_testmon.py --overlay "
        "folds it in without letting a stale row overwrite a fresh shard row"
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


# ── the testmon cache key carries the environment identity ──
# Card 20261204_131712: a key of `testmon-v1-<sha>` with prefix
# `testmon-v1-` restores whatever DB is newest. When that DB was recorded
# under a different package set, testmon deletes it and re-executes the
# whole suite — a FALSE HIT that logs as a successful restore
# (measured 42,706 tests / 11m42s on PR #444). The key must therefore carry
# testmon's own identity triple, and the save must key on the recording it
# actually produced.

TESTMON_ENV_STEP = "testmon_env"
TESTMON_KEY_TEMPLATE = "testmon-v2-${{ steps.testmon_env.outputs.hash }}-${{ github.sha }}"
TESTMON_KEY_PREFIX = "testmon-v2-${{ steps.testmon_env.outputs.hash }}-"
TESTMON_TOOLS = REPO_ROOT / ".github" / "ci-test-tools.txt"


def _cache_steps(job: dict) -> list[dict]:
    return [
        step
        for step in job["steps"]
        if step.get("with", {}).get("path") == ".testmondata"
        and step.get("uses", "").startswith("actions/cache/")
    ]


def _env_key_step(job: dict) -> dict:
    matches = [s for s in job["steps"] if s.get("id") == TESTMON_ENV_STEP]
    assert len(matches) == 1, (
        f"job needs exactly one {TESTMON_ENV_STEP!r} step, found {len(matches)}"
    )
    return matches[0]


def test_every_testmon_cache_key_is_environment_scoped() -> None:
    """Restore and save must name the same identity; a bare sha key is a false hit."""
    jobs = _jobs()
    for job_name in ("test-core-py", "test-vm-life"):
        steps = _cache_steps(jobs[job_name])
        assert len(steps) == 1, f"{job_name}: expected one testmon restore step, found {len(steps)}"
        with_block = steps[0]["with"]
        assert with_block["key"] == TESTMON_KEY_TEMPLATE, (
            f"{job_name}: cache key {with_block['key']!r} does not carry testmon's "
            "environment identity — a recording from another package set would be "
            "restored, then deleted by testmon (PR #444: 42,706 tests, 11m42s)"
        )
        assert [with_block["restore-keys"].strip()] == [TESTMON_KEY_PREFIX], (
            f"{job_name}: restore prefix {with_block['restore-keys']!r} is wider than "
            "the identity-scoped key — restore-keys must not reach past it"
        )

    save = [
        s
        for s in _cache_steps(jobs["test-core-py-record-merge"])
        if s.get("uses", "").startswith("actions/cache/save")
    ]
    assert len(save) == 1, "main's single-writer save step is missing"
    assert save[0]["with"]["key"] == TESTMON_KEY_TEMPLATE, (
        "the save keys the DB differently from the restore — PRs would never find it"
    )


def test_the_live_side_hashes_the_running_environment() -> None:
    """Both recording jobs compute the key from testmon's own functions."""
    jobs = _jobs()
    for job_name in ("test-core-py", "test-vm-life"):
        run = _shell_lines(_env_key_step(jobs[job_name]).get("run", ""))
        assert "scripts/testmon_env_key.py --live" in run, (
            f"{job_name}: identity step does not hash the live environment: {run!r}"
        )


def test_the_save_keys_on_the_recording_it_produced() -> None:
    """The merge job installs nothing, so it must read the identity back from the DB."""
    run = _shell_lines(_env_key_step(_jobs()["test-core-py-record-merge"]).get("run", ""))
    assert "scripts/testmon_env_key.py --db .testmondata" in run, (
        f"the save job does not derive its key from the merged recording: {run!r} — "
        "hashing its own (empty) environment would name a key no PR can match"
    )


def test_both_writers_install_the_same_pinned_tooling_file() -> None:
    """One declaration of the tooling layer, pinned, or the identity drifts.

    testmon's fingerprint is every installed distribution with patch versions
    dropped, so an unpinned tool release changes it; and the two writers must
    resolve to the same set or the vm-life overlay is refused at merge.
    """
    jobs = _jobs()
    for job_name in ("test-core-py", "test-vm-life"):
        install = "\n".join(
            _shell_lines(s.get("run", ""))
            for s in jobs[job_name]["steps"]
            if "pip" in s.get("run", "") and "install" in s.get("run", "")
        )
        assert f"-r {TESTMON_TOOLS.relative_to(REPO_ROOT)}" in install, (
            f"{job_name} does not install the pinned tooling file "
            f"({TESTMON_TOOLS.relative_to(REPO_ROOT)})"
        )
        assert "pip install pytest " not in install, (
            f"{job_name} still installs the pytest stack unpinned alongside the file"
        )

    pins = {
        line.split("==")[0]
        for line in TESTMON_TOOLS.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#") and "==" in line
    }
    unpinned = [
        line
        for line in TESTMON_TOOLS.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#") and "==" not in line
    ]
    assert not unpinned, f"unpinned entries re-open the churn: {unpinned}"
    for tool in (
        "pytest",
        "pytest-asyncio",
        "pytest-cov",
        "pytest-xdist",
        "pytest-timeout",
        "pytest-testmon",
        "pip",
    ):
        assert tool in pins, f"{tool} is not pinned — its next release forces a full PR run"


def test_the_identity_assumes_pytest_ini_declares_no_environment_name() -> None:
    """scripts/testmon_env_key.py hashes environment_name='default'.

    pytest-testmon's default. A `--testmon-env` in pytest.ini (or addopts)
    would make the recorded name differ from the hashed one, and every PR
    would miss the cache while main kept saving under a name nobody asks for.
    """
    pytest_ini = (REPO_ROOT / "pytest.ini").read_text()
    shell_lines = "\n".join(
        line for line in pytest_ini.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--testmon-env" not in shell_lines, (
        "pytest.ini declares a testmon environment name — update "
        "scripts/testmon_env_key.py::ENVIRONMENT_NAME to match"
    )
