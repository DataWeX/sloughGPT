"""Tests for scripts/rollback_watch.py — the rollback detector/writer namer.

The detector's contract is narrow and worth pinning: a file whose content is
*byte-identical to a historical revision* is a rollback; anything else is an
ordinary edit. The watcher's contract is that the write is recorded together
with the processes that were alive around it, because naming the writer is the
whole point (card 20261127_113838).
"""

from __future__ import annotations

import importlib.util
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rollback_watch.py"
HOOK_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "log_git_invocation.sh"

_spec = importlib.util.spec_from_file_location("rollback_watch", SCRIPT)
rw = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(rw)

ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}


def git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=ENV,
    )
    return res.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "test")
    git(root, "config", "commit.gpgsign", "false")
    return root


def commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, content in files.items():
        (repo / name).write_text(content)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


# --------------------------------------------------------------------------- #
# blob identity
# --------------------------------------------------------------------------- #


def test_blob_sha_matches_git_hash_object(repo: Path, tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello\nworld\n")
    expected = (
        subprocess.run(
            ["git", "-C", str(repo), "hash-object", "--stdin"],
            input=sample.read_bytes(),
            capture_output=True,
            check=True,
            env=ENV,
        )
        .stdout.decode()
        .strip()
    )
    assert rw.blob_sha(sample.read_bytes()) == expected


def test_is_within_respects_path_boundaries(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    assert rw.is_within(str(root / "sub" / "f"), str(root))
    assert not rw.is_within(str(tmp_path / "tree-other" / "f"), str(root))


# --------------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------------- #


def test_scan_flags_content_reverted_to_an_ancestor(repo: Path) -> None:
    first = commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    (repo / "a.py").write_text("v1\n")  # back to the first commit's blob

    findings = rw.scan(repo)

    assert findings == [
        {
            "path": "a.py",
            "kind": "reverted",
            "blob": rw.blob_sha(b"v1\n"),
            "head_blob": rw.blob_sha(b"v2\n"),
            "commit": first,
        }
    ]


def test_scan_ignores_an_ordinary_edit(repo: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    (repo / "a.py").write_text("v3 — never committed\n")

    assert rw.scan(repo) == []


def test_scan_skips_path_history_for_uncommitted_content(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary edits must not pay the ~0.5 s rev-list history scan."""
    commit(repo, {"a.py": "v1\n"}, "first")
    (repo / "a.py").write_text("v3 — never committed\n")
    called: list[str] = []
    real = rw.ancestor_blobs

    def tracked(*args):
        called.append(str(args[1]))
        return real(*args)

    monkeypatch.setattr(rw, "ancestor_blobs", tracked)
    assert rw.scan(repo) == []
    assert called == []


def test_scan_ignores_a_file_that_matches_head(repo: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")

    assert rw.scan(repo) == []


def test_scan_flags_a_deleted_tracked_file(repo: Path) -> None:
    commit(repo, {"a.py": "v1\n", "b.py": "b\n"}, "first")
    (repo / "a.py").unlink()

    findings = rw.scan(repo)

    assert findings == [{"path": "a.py", "kind": "deleted", "head_blob": rw.blob_sha(b"v1\n")}]


def test_scan_ignores_untracked_files(repo: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")
    (repo / "scratch.txt").write_text("v1\n")

    assert rw.scan(repo) == []


def test_scan_cli_exit_codes(repo: Path, tmp_path: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")

    clean = subprocess.run(
        [sys.executable, str(SCRIPT), "scan", "--tree", str(repo)],
        capture_output=True,
        text=True,
    )
    assert clean.returncode == 0, clean.stderr

    (repo / "a.py").write_text("v1\n")
    dirty = subprocess.run(
        [sys.executable, str(SCRIPT), "scan", "--tree", str(repo)],
        capture_output=True,
        text=True,
    )
    assert dirty.returncode == 1
    assert "a.py" in dirty.stdout


def test_scan_cli_rejects_a_non_repo(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "scan", "--tree", str(plain)],
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp_path)},
    )

    assert result.returncode == 2


# --------------------------------------------------------------------------- #
# watch (live inotify)
# --------------------------------------------------------------------------- #


def _start_watcher(repo: Path, log: Path, *extra: str) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "watch",
            "--tree",
            str(repo),
            "--log",
            str(log),
            "--sampler-interval",
            "0.05",
            *extra,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 15
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"watcher exited: {proc.stderr.read()}")
        ready, _, _ = select.select([proc.stdout], [], [], 0.1)
        if ready and "watching" in proc.stdout.readline():
            return proc
    proc.kill()
    raise AssertionError("watcher never announced its watches")


def _records(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _wait_for(log: Path, predicate, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for record in _records(log):
            if predicate(record):
                return record
        time.sleep(0.1)
    raise AssertionError(f"no matching record; log={_records(log)}")


def _stop(proc: subprocess.Popen[str]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _install_hook(repo: Path, name: str) -> None:
    hook = repo / ".git" / "hooks" / name
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f'#!/bin/sh\nexec sh "{HOOK_SCRIPT}" {name} "$@"\n')
    hook.chmod(0o755)


def test_watch_records_a_rollback_with_the_ancestor_commit(repo: Path, tmp_path: Path) -> None:
    first = commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    log = tmp_path / "events.jsonl"
    proc = _start_watcher(repo, log)
    try:
        (repo / "a.py").write_text("v1\n")
        record = _wait_for(log, lambda item: item["kind"] == "reverted")
    finally:
        _stop(proc)

    assert record["paths"][0]["path"] == "a.py"
    assert record["paths"][0]["commit"] == first
    assert record["tree"] == str(repo.resolve())
    assert isinstance(record["processes"], list)


def test_watch_attributes_a_git_pathspec_checkout(repo: Path, tmp_path: Path) -> None:
    """The writer is named deterministically: the hook records the live git."""
    commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    _install_hook(repo, "post-checkout")
    log = tmp_path / "events.jsonl"
    git_log = tmp_path / "git-events.tsv"
    env = {**ENV, "SLO_GIT_EVENT_LOG": str(git_log)}
    proc = _start_watcher(repo, log, "--git-event-log", str(git_log))
    try:
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "HEAD~1", "--", "a.py"],
            check=True,
            env=env,
        )
        record = _wait_for(log, lambda item: item["kind"] == "reverted")
    finally:
        _stop(proc)

    invocations = record["git"]["invocations"]
    assert invocations, record
    assert "checkout" in invocations[0]["git"]
    assert str(repo.resolve()) in invocations[0]["git"]


def test_watch_reports_processes_living_inside_the_tree(repo: Path, tmp_path: Path) -> None:
    """A long-lived writer (editor, agent) is in the sampler's evidence."""
    commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    log = tmp_path / "events.jsonl"
    squatter = subprocess.Popen(["sleep", "30"], cwd=repo)
    proc = _start_watcher(repo, log)
    try:
        (repo / "a.py").write_text("v1\n")
        record = _wait_for(log, lambda item: item["kind"] == "reverted")
    finally:
        _stop(proc)
        squatter.kill()
        squatter.wait(timeout=5)

    assert any(entry["pid"] == squatter.pid for entry in record["processes"]), record["processes"]


def test_watch_records_a_bulk_write(repo: Path, tmp_path: Path) -> None:
    commit(repo, {f"f{index}.py": "original\n" for index in range(3)}, "first")
    log = tmp_path / "events.jsonl"
    proc = _start_watcher(repo, log)
    try:
        for index in range(3):
            (repo / f"f{index}.py").write_text(f"rewritten {index}\n")
        record = _wait_for(log, lambda item: item["kind"] == "bulk")
    finally:
        _stop(proc)

    assert {item["path"] for item in record["paths"]} == {"f0.py", "f1.py", "f2.py"}


def test_watch_can_exclude_its_own_deploy_tree(repo: Path, tmp_path: Path) -> None:
    """The watcher must not report its own deployment checkout as a rollback."""
    commit(repo, {"a.py": "v1\n"}, "first")
    commit(repo, {"a.py": "v2\n"}, "second")
    log = tmp_path / "events.jsonl"
    proc = _start_watcher(repo, log, "--exclude-tree", str(repo))
    try:
        time.sleep(0.3)
        (repo / "a.py").write_text("v1\n")
        time.sleep(1.0)
    finally:
        _stop(proc)

    assert _records(log) == []


def test_watch_ignores_ordinary_edits(repo: Path, tmp_path: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")
    log = tmp_path / "events.jsonl"
    proc = _start_watcher(repo, log)
    try:
        (repo / "a.py").write_text("v2 — never committed\n")
        time.sleep(1.0)
    finally:
        _stop(proc)

    assert _records(log) == []


def test_cli_sampler_interval_matches_watcher_default(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI always passes an interval, so a drifted CLI default wins."""
    seen: list[float] = []

    def capture(self) -> int:
        seen.append(self.sampler.interval)
        return 0

    monkeypatch.setattr(rw.Watcher, "run", capture)
    assert rw.main(["watch", "--tree", str(repo)]) == 0
    assert seen == [rw.DEFAULT_SAMPLER_INTERVAL]


def test_sampler_never_names_itself_as_a_writer() -> None:
    snapshot = rw.Sampler()._snapshot()
    assert os.getpid() not in snapshot


def test_sampler_focuses_on_the_event_tree(repo: Path, tmp_path: Path) -> None:
    """A process in another watched worktree is not a writer here."""
    other = tmp_path / "other-tree"
    other.mkdir()
    squatter = subprocess.Popen(["sleep", "30"], cwd=other)
    try:
        sampler = rw.Sampler()
        sampler.poll()
        evidence = sampler.evidence(time.time() - 0.5, [str(repo), str(other)], [str(repo)])
        assert all(entry["pid"] != squatter.pid for entry in evidence)
    finally:
        squatter.terminate()
        squatter.wait(timeout=5)


# --------------------------------------------------------------------------- #
# the hook that makes git attribution deterministic
# --------------------------------------------------------------------------- #


def test_log_git_invocation_records_the_calling_process(repo: Path, tmp_path: Path) -> None:
    commit(repo, {"a.py": "v1\n"}, "first")
    _install_hook(repo, "post-checkout")
    log = tmp_path / "git-events.tsv"
    env = {**ENV, "SLO_GIT_EVENT_LOG": str(log)}

    subprocess.run(
        ["git", "-C", str(repo), "checkout", "-b", "side"],
        env=env,
        check=True,
        capture_output=True,
    )

    fields = log.read_text().splitlines()[-1].split("\t")
    assert len(fields) == 7
    assert fields[1] == "post-checkout"
    assert fields[2] == str(repo.resolve())
    # The git process is found by walking past the husky wrappers.
    assert "checkout" in fields[4]
    assert str(repo.resolve()) in fields[4]
    # Its parent is the process that asked for the write.
    assert "pytest" in fields[6]


def test_log_git_invocation_is_silent_when_disabled(tmp_path: Path) -> None:
    log = tmp_path / "git-events.tsv"
    env = {**os.environ, "SLO_GIT_EVENT_LOG": str(log), "SLO_GIT_EVENT_LOG_DISABLE": "1"}

    result = subprocess.run(
        ["sh", str(HOOK_SCRIPT), "post-checkout"], cwd=tmp_path, env=env, check=False
    )

    assert result.returncode == 0
    assert not log.exists()
