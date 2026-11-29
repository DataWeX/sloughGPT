#!/usr/bin/env python3
"""Name the process behind the recurring worktree rollbacks.

The incident this exists for (card 20261127_113838): a checkout's files
repeatedly revert to ancestor blobs — ``models.py`` back to a 2026-10-09
commit, ``.kanban/board.jsonl`` back to an earlier export, the ``wt`` CLI files
deleted — with no reflog entry and dirty mtimes clustered in one bulk write.
Six occurrences, twice in one morning, once inside an isolated worktree.

Detection alone did not stop it, and ``git status`` cannot see it: the result
looks like an ordinary edit. What is missing is the *writer*. inotify reports
the write but not the pid, so this watcher pairs it with a /proc sampler —
every second it records (pid, cwd, cmdline) — and when a tracked file
lands on a blob that exists only in history it reports the processes that
appeared in the seconds around the write. A ``git checkout -- path`` that
exits in milliseconds is still inside that window.

Two modes:

  scan   one-shot: is the tree rolled back *right now*?  exit 1 if yes.
  watch  long-running: log every rollback / bulk write with process evidence.

Evidence goes to ``~/.local/state/sloughgpt/rollback-watch.jsonl`` (JSONL, one
record per event, rotated at 5 MB) and one summary line per event on stdout.

Exit codes: ``scan`` 0 clean / 1 findings / 2 not a git worktree; ``watch``
runs until SIGTERM/SIGINT (0), or 2 when inotify is unavailable.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import select
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

IN_MODIFY = 0x00000002
IN_ATTRIB = 0x00000004
IN_CLOSE_WRITE = 0x00000008
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ISDIR = 0x40000000

WATCH_MASK = (
    IN_MODIFY
    | IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_CREATE
    | IN_DELETE
    | IN_DELETE_SELF
    | IN_MOVE_SELF
)

_EVENT = struct.Struct("iIII")

# Never walk into these: they are huge, generated, or not the project's source.
SKIP_DIRS = {
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".next",
    "dist",
    "build",
    ".turbo",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
}

DEFAULT_LOG = "~/.local/state/sloughgpt/rollback-watch.jsonl"
DEFAULT_GIT_EVENT_LOG = "~/.local/state/sloughgpt/git-events.jsonl"
MAX_LOG_BYTES = 5 * 1024 * 1024
HEAD_TTL = 30.0
# One constant for the sampler cadence: a CLI default that drifts from the
# Watcher default silently undoes the CPU fix (the CLI always passes its value).
DEFAULT_SAMPLER_INTERVAL = 1.0


# --------------------------------------------------------------------------- #
# git plumbing
# --------------------------------------------------------------------------- #


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


def blob_sha(data: bytes) -> str:
    """The sha git would give this content: ``sha1("blob <len>\\0" + data)``."""
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % len(data))
    digest.update(data)
    return digest.hexdigest()


def file_blob(path: Path) -> str | None:
    try:
        if path.is_symlink():
            return blob_sha(os.readlink(path).encode())
        if path.is_file():
            return blob_sha(path.read_bytes())
    except OSError:
        return None
    return None


def repo_root(tree: Path) -> Path | None:
    res = git(tree, "rev-parse", "--show-toplevel")
    return Path(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip() else None


def git_dir(root: Path) -> Path | None:
    res = git(root, "rev-parse", "--absolute-git-dir")
    return Path(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip() else None


def head_tree(repo: Path) -> dict[str, str]:
    """Tracked path -> blob sha at HEAD (empty when HEAD has no commit)."""
    res = git(repo, "ls-tree", "-r", "-z", "HEAD")
    if res.returncode != 0:
        return {}
    blobs: dict[str, str] = {}
    for entry in res.stdout.split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob":
            blobs[path] = parts[2]
    return blobs


def blob_exists(repo: Path, sha: str) -> bool:
    """Cheap gate before the expensive path-history scan.

    `ancestor_blobs` costs ~0.5 s on this repo (rev-list plus batch-check). An
    ordinary edit's content has never been committed, so its blob is not in the
    object database at all; one `cat-file -e` (~12 ms) rules it out.
    """
    return git(repo, "cat-file", "-e", f"{sha}^{{blob}}").returncode == 0


def ancestor_blobs(repo: Path, path: str, limit: int = 200) -> dict[str, str]:
    """Blob sha -> commit for every revision of ``path`` in history.

    ``rev-list --objects --all -- path`` is *not* usable here: path limiting
    selects the commits, then ``--objects`` lists everything reachable from
    them, which would mark every blob in the repository as an ancestor. Asking
    ``<commit>:<path>`` per commit is exact, and only suspicious files pay it.
    """
    revs = git(repo, "rev-list", "--all", "--", path).stdout.split()[:limit]
    if not revs:
        return {}
    batch = "".join(f"{rev}:{path}\n" for rev in revs)
    res = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check"],
        input=batch,
        capture_output=True,
        text=True,
        check=False,
    )
    found: dict[str, str] = {}
    for rev, line in zip(revs, res.stdout.splitlines()):
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "blob":
            found.setdefault(parts[0], rev)
    return found


def is_within(path: str, root: str) -> bool:
    try:
        real_path = os.path.realpath(path)
        real_root = os.path.realpath(root)
        return os.path.commonpath([real_path, real_root]) == real_root
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# inotify
# --------------------------------------------------------------------------- #


class Inotify:
    """The two syscalls we need, straight from libc — no third-party module."""

    def __init__(self) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        self._add = libc.inotify_add_watch
        self._add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        self._add.restype = ctypes.c_int
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.fd = fd
        self.watches: dict[int, str] = {}
        self.failures: list[tuple[str, str]] = []

    def add(self, path: Path) -> bool:
        wd = self._add(self.fd, os.fsencode(str(path)), WATCH_MASK)
        if wd < 0:
            self.failures.append((str(path), os.strerror(ctypes.get_errno())))
            return False
        self.watches[wd] = str(path)
        return True

    def drop(self, wd: int) -> None:
        self.watches.pop(wd, None)

    def read(self, timeout: float) -> list[tuple[int, int, str]]:
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready:
            return []
        try:
            buf = os.read(self.fd, 256 * 1024)
        except BlockingIOError:
            return []
        events: list[tuple[int, int, str]] = []
        offset = 0
        while offset + _EVENT.size <= len(buf):
            wd, mask, _cookie, length = _EVENT.unpack_from(buf, offset)
            offset += _EVENT.size
            name = buf[offset : offset + length].split(b"\0", 1)[0]
            offset += length
            events.append((wd, mask, os.fsdecode(name)))
        return events

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# /proc sampler — the part that names a writer that already exited
# --------------------------------------------------------------------------- #


class Sampler:
    def __init__(self, interval: float = DEFAULT_SAMPLER_INTERVAL, keep: float = 15.0) -> None:
        self.interval = interval
        self.keep = keep
        self.samples: deque[tuple[float, dict[int, tuple[str, str]]]] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _snapshot(self) -> dict[int, tuple[str, str]]:
        snap: dict[int, tuple[str, str]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            # Our own cmdline lists every watched tree (`--worktrees-from`),
            # so otherwise the sampler names itself as the likely writer on
            # every single event.
            if pid == os.getpid():
                continue
            try:
                raw = Path(f"/proc/{pid}/cmdline").read_bytes()
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                continue
            cmd = raw.replace(b"\0", b" ").decode(errors="replace").strip()
            if cmd:
                snap[pid] = (cwd, cmd)
        return snap

    def poll(self) -> None:
        now = time.time()
        self.samples.append((now, self._snapshot()))
        while self.samples and now - self.samples[0][0] > self.keep:
            self.samples.popleft()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.poll()

    def start(self) -> None:
        self.poll()
        self._thread = threading.Thread(target=self._loop, name="proc-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def evidence(self, ts: float, trees: list[str], focus: list[str] | None = None) -> list[dict]:
        """Processes new since ``ts``, or living/operating inside a watched tree.

        ``focus`` is the tree of this event. Without it, a service whose cwd or
        cmdline mentions *any* watched tree (the gateway, vite, this watcher)
        is named on every event, including events in unrelated worktrees.
        """
        scope = focus or trees
        window = [(t, snap) for t, snap in self.samples if t >= ts - 1.0]
        if not window:
            window = list(self.samples)[-1:]
        baseline = window[0][1] if window else {}
        newest = window[-1][1] if window else {}
        found: list[dict] = []
        for pid, (cwd, cmd) in newest.items():
            inside = any(is_within(cwd, tree) for tree in scope)
            mentions = any(tree in cmd for tree in scope)
            if pid in baseline and not (inside or mentions):
                continue
            likely = mentions or ("git" in cmd.split()[:1] and inside)
            found.append({"pid": pid, "cwd": cwd, "cmd": cmd, "likely": likely})
        found.sort(key=lambda proc: (not proc["likely"], proc["pid"]))
        return found


# --------------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------------- #


def scan(tree: Path) -> list[dict]:
    repo = repo_root(tree)
    if repo is None:
        return []
    head = head_tree(repo)
    findings: list[dict] = []
    for path, head_blob in head.items():
        full = repo / path
        if not full.exists() and not full.is_symlink():
            findings.append({"path": path, "kind": "deleted", "head_blob": head_blob})
            continue
        sha = file_blob(full)
        if sha is None or sha == head_blob:
            continue
        if not blob_exists(repo, sha):
            continue
        ancestors = ancestor_blobs(repo, path)
        if sha in ancestors:
            findings.append(
                {
                    "path": path,
                    "kind": "reverted",
                    "blob": sha,
                    "head_blob": head_blob,
                    "commit": ancestors[sha],
                }
            )
    return findings


# --------------------------------------------------------------------------- #
# watch
# --------------------------------------------------------------------------- #


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def expand_worktrees(repo: Path) -> list[Path]:
    res = git(repo, "worktree", "list", "--porcelain")
    return [
        Path(line[len("worktree ") :])
        for line in res.stdout.splitlines()
        if line.startswith("worktree ")
    ]


def git_invocations(path: Path, ts: float, tree: str, window: float = 10.0) -> list[dict]:
    """Hook records near ``ts`` whose cwd is inside ``tree`` (see log_git_invocation.sh).

    Deterministic attribution for the git case: a pathspec checkout fires
    ``post-checkout`` and the hook records the live ``git`` command line, which
    a /proc sampler cannot be relied on to catch.
    """
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024))
            raw = handle.read().decode(errors="replace")
    except OSError:
        return []
    found: list[dict] = []
    for line in raw.splitlines()[-300:]:
        fields = line.split("\t")
        if len(fields) < 7:
            continue
        try:
            event_ts = float(fields[0])
        except ValueError:
            continue
        if abs(event_ts - ts) > window or not is_within(fields[2], tree):
            continue
        found.append(
            {
                "ts": fields[0],
                "hook": fields[1],
                "cwd": fields[2],
                "git": fields[4],
                "parent": fields[6],
            }
        )
    return found


class Watcher:
    def __init__(
        self,
        trees: list[Path],
        log: Path,
        bulk_window: float = 2.0,
        bulk_count: int = 3,
        sampler_interval: float = DEFAULT_SAMPLER_INTERVAL,
        rescan: float = 60.0,
        worktrees_from: Path | None = None,
        git_event_log: Path | None = None,
        exclude: list[Path] | None = None,
    ) -> None:
        self.roots: dict[str, Path] = {}
        self.gitdirs: dict[str, str] = {}
        self.excluded = {str(repo_root(path) or path.resolve()) for path in (exclude or [])}
        # Lazy, per-path HEAD lookup. Preloading `git ls-tree -r` for 60+ trees
        # cost ~350k path strings / 100 MB RSS and ~12 s of CPU at startup;
        # events are rare, so asking only the path that changed is far cheaper.
        self.head_cache: dict[tuple[str, str], tuple[float, str | None]] = {}
        # The index is the cheap O(1) "is this path tracked?" filter. Without
        # it, every generated file another session writes would cost a
        # `git rev-parse` subprocess — ~15% of a core on a busy machine.
        self.tracked: dict[str, set[str]] = {}
        self.tracked_ts: dict[str, float] = {}
        self.watched: set[str] = set()
        for tree in trees:
            self._register(tree)
        self.log = log
        self.git_event_log = git_event_log
        self.bulk_window = bulk_window
        self.bulk_count = bulk_count
        self.rescan = rescan
        self.worktrees_from = worktrees_from
        self.ino = Inotify()
        self.sampler = Sampler(interval=sampler_interval)
        self.recent: deque[tuple[float, str, str, str]] = deque()
        self.git_events: deque[tuple[float, str]] = deque()
        self.last_bulk = 0.0
        self.stop = False

    # -- setup ------------------------------------------------------------- #

    def _register(self, tree: Path) -> None:
        root = repo_root(tree) or tree.resolve()
        key = str(root)
        if key in self.roots or key in self.excluded:
            return
        self.roots[key] = root
        found = git_dir(root)
        if found is not None:
            self.gitdirs[str(found)] = key

    def _watch_dir(self, directory: Path) -> None:
        self.ino.add(directory)
        try:
            entries = list(os.scandir(directory))
        except OSError:
            return
        for entry in entries:
            if entry.name in SKIP_DIRS or entry.name == ".git":
                continue
            if entry.is_dir(follow_symlinks=False):
                self._watch_dir(Path(entry.path))

    def _watch_tree(self, root: Path) -> None:
        self._watch_dir(root)
        found = git_dir(root)
        if found is not None and found.is_dir():
            self.ino.add(found)  # index / HEAD / ORIG_HEAD live at the top level
            for name in ("logs", "refs"):
                target = found / name
                if target.is_dir():
                    self._watch_dir(target)

    def _add_all(self) -> None:
        if self.worktrees_from is not None:
            for tree in expand_worktrees(self.worktrees_from):
                self._register(tree)
        for key, root in list(self.roots.items()):
            if key in self.watched:
                continue
            self._watch_tree(root)
            self.watched.add(key)

    def _tracked_for(self, tree: str) -> set[str]:
        now = time.time()
        paths = self.tracked.get(tree)
        if paths is not None and now - self.tracked_ts.get(tree, 0.0) < 300:
            return paths
        res = git(self.roots[tree], "ls-files", "-z")
        paths = {path for path in res.stdout.split("\0") if path}
        self.tracked[tree] = paths
        self.tracked_ts[tree] = now
        return paths

    def _head_blob(self, tree: str, rel: str) -> str | None:
        """HEAD blob for one path, cached briefly (commits move HEAD under us)."""
        key = (tree, rel)
        now = time.time()
        cached = self.head_cache.get(key)
        if cached is not None and now - cached[0] < HEAD_TTL:
            return cached[1]
        res = git(self.roots[tree], "rev-parse", "--verify", "--quiet", f"HEAD:{rel}")
        blob = res.stdout.strip() or None
        if len(self.head_cache) > 10_000:
            self.head_cache.clear()
        self.head_cache[key] = (now, blob)
        return blob

    # -- output ------------------------------------------------------------ #

    def _write(self, record: dict) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self.log.stat().st_size > MAX_LOG_BYTES:
                self.log.replace(self.log.with_suffix(self.log.suffix + ".1"))
        except OSError:
            pass
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._print(record)

    def _print(self, record: dict) -> None:
        paths = ", ".join(
            item["path"] + (f"->{item['commit'][:8]}" if item.get("commit") else "")
            for item in record.get("paths", [])[:4]
        )
        if len(record.get("paths", [])) > 4:
            paths += f" (+{len(record['paths']) - 4})"
        likely = [proc for proc in record.get("processes", []) if proc.get("likely")]
        names = "; ".join(f"{proc['pid']} {proc['cmd'][:90]}" for proc in likely[:3])
        git_bits = ", ".join(record.get("git", {}).get("events", [])[:3])
        invocations = record.get("git", {}).get("invocations", [])
        line = f"[{record['kind']}] {record['ts']} {record.get('tree', '')} :: {paths}"
        if invocations:
            line += f" || writer! {invocations[0]['git'][:140]}"
        elif names:
            line += f" || writer? {names}"
        if git_bits:
            line += f" || .git: {git_bits}"
        print(line, flush=True)

    # -- events ------------------------------------------------------------ #

    def _tree_for(self, full: str) -> str | None:
        # Paths come straight from absolute inotify watch dirs — a string
        # prefix is enough. `is_within()`'s two realpath() calls per root per
        # event cost real CPU when 60 worktrees are watched and other sessions
        # are actively writing.
        best: str | None = None
        for key in self.roots:
            if (full == key or full.startswith(key + os.sep)) and (
                best is None or len(key) > len(best)
            ):
                best = key
        return best

    def _git_event(self, full: str) -> bool:
        for gdir, tree in self.gitdirs.items():
            if full == gdir or full.startswith(gdir + os.sep):
                rel = os.path.relpath(full, gdir)
                if rel in {"index", "HEAD", "ORIG_HEAD", "logs/HEAD"}:
                    self.git_events.append((time.time(), rel))
                    while self.git_events and time.time() - self.git_events[0][0] > 10:
                        self.git_events.popleft()
                    # HEAD and the index may just have moved; cached answers
                    # from before the write would make any checkout look like
                    # a rollback.
                    for cache_key in [k for k in self.head_cache if k[0] == tree]:
                        del self.head_cache[cache_key]
                    if rel == "index":
                        self.tracked.pop(tree, None)
                        self.tracked_ts.pop(tree, None)
                return True
        return False

    def _record(self, full: str, mask: int) -> None:
        if self._git_event(full):
            return
        tree = self._tree_for(full)
        if tree is None:
            return
        root = self.roots[tree]
        try:
            rel = str(Path(full).relative_to(root))
        except ValueError:
            return
        ts = time.time()
        if rel not in self._tracked_for(tree):
            return
        head_blob = self._head_blob(tree, rel)

        if mask & (IN_DELETE | IN_MOVED_FROM) and not Path(full).exists():
            if head_blob is None:
                return
            event = {"path": rel, "kind": "deleted", "head_blob": head_blob}
        else:
            if head_blob is None:
                return
            sha = file_blob(Path(full))
            if sha is None or sha == head_blob:
                return
            if not blob_exists(root, sha):
                self.recent.append((ts, tree, rel, "edited"))
                self._maybe_bulk()
                return
            ancestors = ancestor_blobs(root, rel)
            if sha not in ancestors:
                self.recent.append((ts, tree, rel, "edited"))
                self._maybe_bulk()
                return
            event = {
                "path": rel,
                "kind": "reverted",
                "blob": sha,
                "head_blob": head_blob,
                "commit": ancestors[sha],
            }

        self.recent.append((ts, tree, rel, event["kind"]))
        self._emit(event["kind"], tree, [event], ts)
        self._maybe_bulk()

    def _maybe_bulk(self) -> None:
        now = time.time()
        while self.recent and now - self.recent[0][0] > self.bulk_window:
            self.recent.popleft()
        if now - self.last_bulk < self.bulk_window:
            return
        paths: dict[tuple[str, str], str] = {
            (tree, rel): kind for _ts, tree, rel, kind in self.recent
        }
        if len(paths) < self.bulk_count:
            return
        self.last_bulk = now
        per_tree: dict[str, list[dict]] = {}
        for (tree, rel), kind in paths.items():
            per_tree.setdefault(tree, []).append({"path": rel, "kind": kind})
        for tree, items in per_tree.items():
            self._emit("bulk", tree, items, now)

    def _emit(self, kind: str, tree: str, paths: list[dict], ts: float) -> None:
        root = self.roots[tree]
        git_events = [rel for event_ts, rel in self.git_events if ts - event_ts <= 10]
        reflog = git(root, "reflog", "-5", "--format=%h %gs").stdout.splitlines()
        invocations: list[dict] = []
        if self.git_event_log is not None:
            # The hook runs *after* the worktree write, so a rollback event can
            # arrive a few milliseconds before its own attribution line. Retry
            # briefly rather than lose the writer.
            attempts = 1 if kind == "bulk" else 3
            for attempt in range(attempts):
                invocations = git_invocations(self.git_event_log, ts, tree)
                if invocations or attempt == attempts - 1:
                    break
                time.sleep(0.15)
        record = {
            "ts": now_iso(),
            "kind": kind,
            "tree": tree,
            "paths": paths,
            "processes": self.sampler.evidence(ts, list(self.roots), [tree]),
            "git": {
                "events": git_events,
                "reflog": reflog,
                "invocations": invocations,
            },
        }
        self._write(record)

    # -- loop -------------------------------------------------------------- #

    def _on_signal(self, _signum: int, _frame: object) -> None:
        self.stop = True

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        self._add_all()
        self.sampler.start()
        print(
            f"watching {len(self.roots)} tree(s), {len(self.ino.watches)} dirs; log {self.log}",
            flush=True,
        )
        if self.ino.failures:
            detail = "; ".join(f"{path}: {err}" for path, err in self.ino.failures[:3])
            print(
                f"WARNING: {len(self.ino.failures)} inotify_add_watch call(s) failed "
                f"— some dirs are unwatched ({detail})",
                file=sys.stderr,
                flush=True,
            )
        next_rescan = time.time() + self.rescan
        try:
            while not self.stop:
                for wd, mask, name in self.ino.read(0.5):
                    if mask & IN_Q_OVERFLOW:
                        print(
                            "WARNING: inotify queue overflowed — events were lost",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    if mask & IN_IGNORED:
                        self.ino.drop(wd)
                        continue
                    base = self.ino.watches.get(wd)
                    if base is None:
                        continue
                    full = os.path.join(base, name) if name else base
                    if mask & IN_ISDIR:
                        if mask & (IN_CREATE | IN_MOVED_TO):
                            self._watch_tree(Path(full))
                        continue
                    if mask & (IN_CLOSE_WRITE | IN_MOVED_TO | IN_DELETE | IN_MOVED_FROM):
                        self._record(full, mask)
                if time.time() >= next_rescan:
                    self._add_all()
                    next_rescan = time.time() + self.rescan
        finally:
            self.sampler.stop()
            self.ino.close()
        return 0


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


def _log_path(raw: str | None) -> Path:
    return Path(os.path.expanduser(raw or os.environ.get("SLO_ROLLBACK_LOG", DEFAULT_LOG)))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    scan_cmd = sub.add_parser("scan", help="one-shot: report rollbacks present now")
    scan_cmd.add_argument("--tree", required=True, type=Path)
    scan_cmd.add_argument("--json", action="store_true", help="emit JSON findings")

    watch_cmd = sub.add_parser("watch", help="long-running: log rollbacks with evidence")
    watch_cmd.add_argument("--tree", action="append", default=[], type=Path)
    watch_cmd.add_argument(
        "--exclude-tree",
        action="append",
        default=[],
        type=Path,
        help="never watch this tree (e.g. the watcher's own deploy worktree)",
    )
    watch_cmd.add_argument(
        "--worktrees-from",
        type=Path,
        help="a repo whose `git worktree list` is watched (re-expanded periodically)",
    )
    watch_cmd.add_argument("--log", help=f"evidence log (default {DEFAULT_LOG})")
    watch_cmd.add_argument(
        "--git-event-log",
        type=Path,
        help=f"git hook records, read for attribution (default {DEFAULT_GIT_EVENT_LOG})",
    )
    watch_cmd.add_argument("--bulk-window", type=float, default=2.0)
    watch_cmd.add_argument("--bulk-count", type=int, default=3)
    watch_cmd.add_argument("--sampler-interval", type=float, default=DEFAULT_SAMPLER_INTERVAL)
    watch_cmd.add_argument("--rescan", type=float, default=60.0)

    args = parser.parse_args(argv)

    if args.mode == "scan":
        root = repo_root(args.tree)
        if root is None:
            print(f"not a git worktree: {args.tree}", file=sys.stderr)
            return 2
        findings = scan(args.tree)
        if args.json:
            print(json.dumps({"tree": str(root), "findings": findings}, indent=2))
        else:
            for item in findings:
                detail = item.get("commit", "")[:8]
                print(f"{item['kind']:9} {item['path']} {detail}")
        return 1 if findings else 0

    trees = list(args.tree)
    if args.worktrees_from is not None:
        trees.extend(expand_worktrees(args.worktrees_from))
    if not trees:
        parser.error("watch needs --tree and/or --worktrees-from")

    watcher = Watcher(
        trees=trees,
        log=_log_path(args.log),
        bulk_window=args.bulk_window,
        bulk_count=args.bulk_count,
        sampler_interval=args.sampler_interval,
        rescan=args.rescan,
        worktrees_from=args.worktrees_from,
        git_event_log=args.git_event_log
        or _log_path(os.environ.get("SLO_GIT_EVENT_LOG", DEFAULT_GIT_EVENT_LOG)),
        exclude=args.exclude_tree,
    )
    try:
        return watcher.run()
    except OSError as exc:
        print(f"inotify unavailable: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
