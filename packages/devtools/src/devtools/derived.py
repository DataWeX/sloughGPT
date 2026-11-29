"""Derived state: share what git does not track, keyed by content hash.

A worktree shares the object database, so the only thing it copies is *derived*
state — ``node_modules`` and build/test caches. Measured 2026-11-28 on this
repository: 65 worktrees, 9 carrying their own root ``node_modules`` (484 MB
each) and 9 their own ``apps/web`` copy (46 MB), i.e. roughly 5 GB of duplicate
cache. Nothing was wrong with the worktree model; the copy was the defect.

The rule this module implements: **derived state is shared, never copied — and
only when the thing it was derived from is identical.** ``node_modules`` is
shared only when the lane's governing lockfile hashes equal the primary's, so a
lane on a different dependency set never silently runs against someone else's
modules. That is the ``scripts/seed_testmon.py`` precedent (seed from the
freshest recording instead of recomputing) applied to the rest.

Two classes of directory, deliberately treated differently:

* **content-addressed** — ``node_modules`` (gated by the lockfile digest),
  ``.ruff_cache`` and ``.turbo``. Their entries are keyed by input hash, so
  concurrent lanes writing them cannot disagree about what an entry means.
  Safe to share, and they are the ones that cost gigabytes.
* **mutable run state** — ``.pytest_cache`` is **not** shared. Its
  ``lastfailed``/``nodeids`` are the state of *one* run, not of an input hash;
  sharing it would let a ``--lf`` run in one lane skip tests that failed in
  another. It is 9 MB. The Test Rule's selective runs depend on that state
  being local, so the disk win is not worth the wrong answer.

Nothing here deletes, replaces or follows anything: a lane that already has a
real directory keeps it (``skipped``), a symlink that points somewhere else
keeps pointing there, and the primary checkout is only ever read.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from devtools import policy as policy_mod

#: Policy is declared in ``devtools.toml``; this module only reads it. Which
#: caches are safe to share, which lockfiles prove the sharing safe, and which
#: paths are deliberately excluded (with a reason) are decisions a human edits
#: in config, never constants buried in a 200-line module.
_POLICY = policy_mod.load()

#: Lockfiles that define a ``node_modules`` tree, nearest-ancestor wins.
LOCKFILES = _POLICY.derived.lockfiles

#: Content-addressed caches shared unconditionally (no lockfile governs them).
CACHES = _POLICY.derived.shared

#: Never shared, and why — the reason travels with the exclusion so the
#: omission reads as a decision rather than an oversight.
LOCAL_ONLY = _POLICY.derived.never_share

#: How deep to look for nested ``node_modules`` (``apps/web``, ``packages/strui``).
_MAX_DEPTH = _POLICY.derived.max_depth


@dataclass(frozen=True)
class Share:
    """One derived directory and what the plan does with it.

    ``action`` is one of ``linked`` (already shared correctly), ``pending``
    (share it), or ``skipped`` (leave it alone — ``reason`` says why).
    """

    rel: str
    action: str
    reason: str = ""

    def __str__(self) -> str:
        return f"{self.rel}: {self.action}{f' ({self.reason})' if self.reason else ''}"


def digest(path: Path) -> str:
    """Short content hash of a file, or ``""`` when it does not exist."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return ""


def governing_lockfile(tree: Path, rel: str) -> Path | None:
    """The lockfile that produces ``tree/rel`` — nearest ancestor, never above ``tree``."""
    start = (tree / rel).parent
    for parent in [start, *start.parents]:
        for name in LOCKFILES:
            candidate = parent / name
            if candidate.is_file():
                return candidate
        if parent == tree:
            break
    return None


def node_module_dirs(primary: Path) -> list[str]:
    """Every ``node_modules`` in ``primary``, as repo-relative paths.

    Discovered rather than listed: a hardcoded ``apps/web`` would miss the next
    workspace package, and the measurement that motivated this module already
    found four (root, ``apps/web``, ``packages/strui``, ``packages/eslint-config``).
    """
    found: list[str] = []
    if (primary / "node_modules").is_dir():
        found.append("node_modules")
    for depth in range(1, _MAX_DEPTH + 1):
        for candidate in base_glob(primary, depth):
            if (candidate / "node_modules").is_dir():
                found.append(f"{candidate.relative_to(primary).as_posix()}/node_modules")
    return found


def base_glob(primary: Path, depth: int) -> list[Path]:
    """Directories exactly ``depth`` levels below ``primary``.

    Never descends into hidden dirs or into ``node_modules`` itself: the
    measurement that motivated this module found 40+ ``node_modules/<pkg>/
    node_modules`` entries being reported as separate shares, which is noise —
    they are already covered by sharing the enclosing tree, and treating them
    as siblings would create symlinks into a directory that is itself a symlink.
    """
    current = [primary]
    for _ in range(depth):
        nxt: list[Path] = []
        for parent in current:
            try:
                nxt.extend(
                    p
                    for p in parent.iterdir()
                    if p.is_dir() and not p.name.startswith(".") and p.name != "node_modules"
                )
            except OSError:
                continue
        current = nxt
    return current


def candidates(primary: Path) -> list[str]:
    """Derived paths worth sharing, in a stable order.

    The root ``node_modules`` is always listed even when absent, so the report
    can say *why* nothing was shared ("primary has none") instead of staying
    silent on a fresh clone. Nested ones are only listed when they exist —
    there is no way to know which packages will grow one.
    """
    discovered = node_module_dirs(primary)
    root = [] if "node_modules" in discovered else ["node_modules"]
    return [*root, *discovered, *CACHES]


def plan(lane: Path, primary: Path) -> list[Share]:
    """What sharing ``primary``'s derived state into ``lane`` would do.

    Pure inspection — no writes, no deletes. Safe to call to *report* state
    (``wt new``/``wt ls``) as well as to decide what :func:`seed` applies.
    """
    out: list[Share] = []
    for rel in candidates(primary):
        link = lane / rel
        target = primary / rel

        if link.is_symlink():
            try:
                same = Path(os.path.realpath(link)) == Path(os.path.realpath(target))
            except OSError:
                same = False
            if same:
                out.append(Share(rel, "linked"))
            else:
                out.append(Share(rel, "skipped", "already links elsewhere"))
            continue
        if link.exists():
            out.append(Share(rel, "skipped", "real directory in the lane"))
            continue
        if not target.is_dir():
            out.append(Share(rel, "skipped", "primary has none"))
            continue

        if rel.endswith("node_modules"):
            lock = governing_lockfile(primary, rel)
            if lock is None:
                out.append(Share(rel, "skipped", "no governing lockfile"))
                continue
            ours = digest(lock)
            theirs = digest(lane / lock.relative_to(primary))
            if not theirs:
                out.append(Share(rel, "skipped", f"lane has no {lock.name}"))
                continue
            if ours != theirs:
                out.append(Share(rel, "skipped", f"lockfile differs ({ours} != {theirs})"))
                continue
        out.append(Share(rel, "pending"))
    return out


def seed(lane: Path, primary: Path) -> list[Share]:
    """Apply :func:`plan`, sharing derived state into ``lane``.

    Never raises for a filesystem that refuses symlinks (Windows without the
    privilege): the share is reported ``skipped`` with the reason, because a
    lane without a shared cache is slower, not broken.
    """
    applied: list[Share] = []
    for share in plan(lane, primary):
        if share.action != "pending":
            applied.append(share)
            continue
        link = lane / share.rel
        target = primary / share.rel
        try:
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, link, target_is_directory=True)
        except OSError as exc:
            applied.append(
                Share(share.rel, "skipped", f"symlink unavailable: {exc.strerror or exc}")
            )
            continue
        applied.append(Share(share.rel, "linked", f"-> {target}"))
    return applied


def status(lane: Path, primary: Path) -> list[Share]:
    """What is shared into ``lane`` right now (alias of :func:`plan` for readers)."""
    return plan(lane, primary)


def owns(tree: Path) -> list[str]:
    """Derived dirs ``tree`` carries as real directories — a per-lane copy, a leak."""
    out: list[str] = []
    for rel in candidates(tree):
        path = tree / rel
        if path.is_dir() and not path.is_symlink():
            out.append(rel)
    return out
