#!/usr/bin/env python3
"""Format the staged copy of every Python file (env-less pre-commit fallback).

``.husky/pre-commit`` normally delegates to lint-staged, which needs
``node_modules``; ``git worktree add`` never runs ``npm install``, so most
worktrees have no ``node_modules`` and ``npx lint-staged`` fails (or tries the
network) on every commit. This is the fallback: it formats the **staged blob**
of each Python file and writes the result back to the index.

Two properties that matter:

  * unstaged hunks are never staged — the index is updated blob-by-blob with
    ``git update-index --cacheinfo``, not with ``git add``;
  * the working tree is only rewritten when it had no unstaged changes, so a
    developer's in-progress edit is never clobbered.

Usage:
    scripts/format_staged.py            # format, update the index
    scripts/format_staged.py --check    # report, exit 1 on unformatted
"""

from __future__ import annotations

import subprocess
import sys


def git(*args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], input=stdin, capture_output=True, check=False)


def staged_python_files() -> list[str]:
    out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "--", "*.py")
    if out.returncode != 0:
        raise SystemExit(out.stderr.decode(errors="replace"))
    return [path for path in out.stdout.decode().splitlines() if path]


def staged_mode(path: str) -> str:
    out = git("ls-files", "--stage", "--", path)
    if out.returncode != 0 or not out.stdout.strip():
        return "100644"
    return out.stdout.decode().split(maxsplit=1)[0]


def has_unstaged_changes(path: str) -> bool:
    return git("diff", "--quiet", "--", path).returncode != 0


def format_blob(path: str, blob: bytes) -> bytes:
    res = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "-", "--stdin-filename", path],
        input=blob,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr.decode(errors="replace"))
        raise SystemExit(1)
    return res.stdout


def write_index(path: str, mode: str, blob: bytes) -> None:
    hashed = git("hash-object", "-w", "--stdin", stdin=blob)
    if hashed.returncode != 0:
        raise SystemExit(hashed.stderr.decode(errors="replace"))
    sha = hashed.stdout.decode().strip()
    res = git("update-index", "--cacheinfo", mode, sha, path)
    if res.returncode != 0:
        raise SystemExit(res.stderr.decode(errors="replace"))


def main(argv: list[str]) -> int:
    check = "--check" in argv
    changed: list[str] = []
    for path in staged_python_files():
        staged = git("cat-file", "blob", f":{path}")
        if staged.returncode != 0:
            continue  # gone from the index between the two reads
        formatted = format_blob(path, staged.stdout)
        if formatted == staged.stdout:
            continue
        changed.append(path)
        if check:
            continue
        mode = staged_mode(path)
        unstaged = has_unstaged_changes(path)
        write_index(path, mode, formatted)
        if not unstaged:
            with open(path, "wb") as handle:
                handle.write(formatted)
    if not changed:
        return 0
    if check:
        print("ruff format would change the staged copy of:")
        for path in changed:
            print(f"  {path}")
        return 1
    print("ruff format: reformatted the staged copy of:")
    for path in changed:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
