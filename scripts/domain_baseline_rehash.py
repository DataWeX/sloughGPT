#!/usr/bin/env python3
"""
Recompute the per-dir git tree hashes in domain/domain-baseline.json.

When `tests/core-py/test_domain_baseline.py::TestDirectoryHashDrift` reds:
a domain dir's committed contents changed since the catalogue was recorded.
Placement deserves a second look before the hash moves (that is the point of
the drift gate) — check each printed dir's class/facets/note, adjust them if
the code moved, then:

    python3 scripts/domain_baseline_rehash.py            # rewrite hashes from the working tree
    python3 scripts/domain_baseline_rehash.py --check    # exit 1 on drift vs the working tree

Both default modes judge the working tree, not HEAD: the documented loop is
"edit domain/, rehash, commit", and at that point HEAD still holds the
pre-change content. Hashing HEAD there printed "no drift" over a stale
baseline and only CI caught the drift.

Stdlib only. Rewrites metadata.recorded_commit to HEAD. Never touches
class/facets/consumers/note/debt — this script moves hashes, humans move
classification.

``--rev``/``--since`` exist for the pre-push gate: a push must be judged at the
sha being pushed and against the baseline that would actually be pushed, and
only for the dirs that push moves — otherwise one lane's stale baseline blocks
every other lane's domain push.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "domain" / "domain-baseline.json"
PRUNE = {"__pycache__"}


def git(*args: str, env: dict[str, str] | None = None) -> str:
    res = subprocess.run(
        ["git", *args], cwd=REPO, env=env, capture_output=True, text=True, check=False
    )
    if res.returncode != 0:
        print(f"git {' '.join(args)} failed: {res.stderr.strip()}", file=sys.stderr)
        raise SystemExit(2)
    return res.stdout.strip()


def _ref(rev: str | None) -> str:
    return "HEAD" if rev is None else rev


def dir_names(rev: str | None = None) -> list[str]:
    return sorted(
        n
        for n in git("ls-tree", "-d", "--name-only", f"{_ref(rev)}:domain").splitlines()
        if n and n not in PRUNE
    )


def dir_hashes(rev: str | None = None) -> dict[str, str]:
    """Hash every domain subdir that exists in *rev* (default HEAD).

    The committed tree is the source of truth, not the working tree: the
    baseline describes *committed* contents, so a stale on-disk dir (e.g. a
    ``__pycache__``-only leftover after a move such as ``domain/journeys`` ->
    ``journeys/``) has no tree to hash and used to abort the whole rehash with
    ``rev-parse``.
    """
    names = dir_names(rev)
    if rev is None:
        on_disk = {p.name for p in (REPO / "domain").iterdir() if p.is_dir()}
        untracked = sorted(on_disk - set(names) - PRUNE)
        if untracked:
            print(f"note: ignoring domain dirs absent from HEAD: {untracked}", file=sys.stderr)
    ref = _ref(rev)
    return {n: git("rev-parse", f"{ref}:domain/{n}") for n in names}


def worktree_hashes() -> dict[str, str]:
    """Hash every domain subdir as it exists on disk, tracked or untracked.

    The default ``--check``/rewrite path judges the tree the user is about to
    commit. A throwaway index stages ``domain/`` exactly as ``git add -A``
    would, so the tree hash is what the commit will carry; the real index is
    never touched. New on-disk dirs surface as uncatalogued instead of being
    silently ignored (the ``dir_hashes`` HEAD default does that only for the
    explicit ``--rev`` path, where the commit is the subject).
    """
    with tempfile.TemporaryDirectory(prefix="slo-rehash-") as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", "HEAD", env=env)
        git("add", "-A", "--", "domain", env=env)
        tree = git("write-tree", env=env)
    names = [
        n
        for n in git("ls-tree", "-d", "--name-only", f"{tree}:domain").splitlines()
        if n and n not in PRUNE
    ]
    return {n: git("rev-parse", f"{tree}:domain/{n}") for n in names}


def load_baseline(rev: str | None = None) -> dict:
    """Read domain-baseline.json from *rev*; from the working tree by default.

    ``--rev`` reads it from the commit under test, so an *uncommitted* rehash
    cannot make a stale push look green.
    """
    if rev is None:
        return json.loads(BASELINE.read_text(encoding="utf-8"))
    return json.loads(git("show", f"{rev}:domain/domain-baseline.json"))


def changed_dirs(rev: str, since: str) -> set[str]:
    """domain/ subdirectories whose contents differ between *since* and *rev*."""
    out = git("diff", "--name-only", f"{since}..{rev}", "--", "domain")
    dirs: set[str] = set()
    for line in out.splitlines():
        parts = line.strip().split("/")
        # Only ``domain/<dir>/...``: a file sitting directly in domain/ (such
        # as domain-baseline.json itself) names no directory to hash.
        if len(parts) >= 3 and parts[0] == "domain" and parts[1] not in PRUNE:
            dirs.add(parts[1])
    return dirs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 on drift instead of rewriting (no file changes)",
    )
    parser.add_argument(
        "--rev",
        default=None,
        help="judge this revision instead of the working tree, reading its baseline "
        "from it too (pre-push passes the sha being pushed)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="only consider domain/ dirs changed since this revision "
        "(pre-push: only the dirs this push moves)",
    )
    args = parser.parse_args(argv)

    if args.since and not args.rev:
        parser.error("--since requires --rev: the comparison needs a target tree")
    if not args.check and (args.rev or args.since):
        parser.error("--rev/--since are --check-only; a rewrite always targets HEAD")

    doc = load_baseline(args.rev)
    if args.since:
        keep = changed_dirs(args.rev, args.since)
        if not keep:
            print(f"no domain/ dirs changed since {args.since[:12]} — nothing to check")
            return 0
        current = {n: h for n, h in dir_hashes(args.rev).items() if n in keep}
        # A dir this push deletes has no tree to hash but does have a catalogue
        # entry; that is a hand-edit case, exactly as for an unrestricted run.
        ghosts = sorted(keep - set(current))
        uncatalogued = sorted(set(current) - set(doc["dirs"]))
    else:
        current = dir_hashes(args.rev) if args.rev is not None else worktree_hashes()
        uncatalogued = sorted(set(current) - set(doc["dirs"]))
        ghosts = sorted(set(doc["dirs"]) - set(current))

    drifted = {
        name: (doc["dirs"][name]["tree_hash"], h)
        for name, h in current.items()
        if name in doc["dirs"] and doc["dirs"][name]["tree_hash"] != h
    }

    if uncatalogued or ghosts:
        print(
            f"catalogue mismatch: uncatalogued={uncatalogued} ghosts={ghosts} "
            "— edit domain/domain-baseline.json entries by hand first",
            file=sys.stderr,
        )
        return 2

    if not drifted:
        print("no drift: all dir tree hashes match the baseline")
        return 0

    print(f"drifted dirs ({len(drifted)}) — re-review placement:")
    for name, (old, new) in sorted(drifted.items()):
        print(f"  {name}: {old[:8]} -> {new[:8]}")

    if args.check:
        return 1

    for name, (_, new) in drifted.items():
        doc["dirs"][name]["tree_hash"] = new
    doc["metadata"]["recorded_commit"] = git("rev-parse", "HEAD")
    BASELINE.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rewrote {len(drifted)} hash(es) in {BASELINE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
