#!/usr/bin/env python3
"""Derive the pytest-testmon environment identity hash used as a CI cache key.

Card 20261204_131712 (ci(testmon): PR affected-runs re-execute all 42k tests).

``actions/cache`` keys used to be ``testmon-v1-<git sha>`` with the restore
prefix ``testmon-v1-``. That key says nothing about the environment the
recording was made in, so a PR restores whatever DB is newest — and
pytest-testmon then discovers the mismatch and deletes it
(``fetch_or_create_environment`` in ``testmon/db.py`` inserts a new
environment row and DELETEs the old one; ``test_execution`` cascades away):

    testmon: The packages installed in your Python environment have been
    changed. All tests have to be re-executed.

That is a *false hit*: the cache reported success and the run paid the full
suite anyway (measured 42,706 tests / 11m42s, PR #444). Keying on the
identity turns the same moment into an honest miss — ``Cache not found`` —
which degrades through ``scripts/run_affected.sh``'s documented full-record
fallback, exactly the "unknown state is a full run, never a guess" rule.

Why this triple and not ``pip freeze``: the identity is what testmon stores in
its ``environment`` table. ``pip freeze`` omits pip/setuptools and does not
apply testmon's normalization (patch versions dropped, ``UNKNOWN``/``0.0.0``
filtered, pytest-testmon itself ignored), so a freeze hash would drift from
the real identity and re-create the false hit this exists to remove.

Two sides, one hash, equal by construction:

  --live    the running environment, through testmon's own functions (both
            recording jobs have pytest-testmon installed). Hashes
            (environment_name, drop_patch_version(get_system_packages()),
            python_version) — the exact arguments ``_init_for_local_run``
            passes to ``initiate_execution``.
  --db      the merged recording's ``environment`` row, via stdlib sqlite3 —
            so main's save job needs no testmon install and no second
            implementation of the normalization.

If testmon cannot be read at all (API drift), ``--live`` prints a unique,
never-matching token and warns: unknown state is a full run, never a guess.
A wrong intended key would silently hand a foreign DB to testmon.

Usage::

    scripts/testmon_env_key.py --live
    scripts/testmon_env_key.py --db .testmondata
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
import uuid
from pathlib import Path

# pytest-testmon's default when ``--testmon-env`` is absent
# (testmon/testmon_core.py::_init_for_local_run: ``environment or "default"``).
# tests/test_workflow_testmon_split.py fails if pytest.ini configures another.
ENVIRONMENT_NAME = "default"

# The identity triple, in SQLite column order of testmon's ``environment``.
_IDENTITY_SQL = "SELECT environment_name, system_packages, python_version FROM environment"

Triple = tuple[str, str, str]


def identity_hash(environment_name: str, system_packages: str, python_version: str) -> str:
    """16 hex chars over testmon's identity triple (separator can't appear in it)."""
    blob = "\x1f".join((environment_name, system_packages, python_version))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def live_triple() -> Triple:
    """The running environment's identity, as pytest-testmon would record it."""
    from testmon.common import drop_patch_version, get_system_packages

    system_packages = drop_patch_version(get_system_packages())
    python_version = "%d.%d.%d" % sys.version_info[:3]
    return ENVIRONMENT_NAME, system_packages, python_version


def db_triple(path: Path) -> Triple:
    """The identity recorded in ``path`` — exactly one environment row, or error.

    More than one row means the merged DB carries two environments, which
    merge_testmon.py already refuses for the overlay; the cache save takes the
    same conservative exit (no save -> PRs over-select, never under-select).
    """
    uri = f"file:{path}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as con:
            rows = con.execute(_IDENTITY_SQL).fetchall()
    except sqlite3.Error as exc:
        raise SystemExit(f"{path}: not a readable testmon recording ({exc})") from exc

    if len(rows) != 1:
        raise SystemExit(
            f"{path}: expected exactly one environment row, found {len(rows)} — "
            "refusing to key a cache on an ambiguous recording"
        )
    environment_name, system_packages, python_version = rows[0]
    return str(environment_name), str(system_packages), str(python_version)


def live_hash_with_fallback() -> str:
    """``--live`` for CI: a unique token (guaranteed miss) if testmon is unreadable."""
    try:
        return identity_hash(*live_triple())
    except (ImportError, AttributeError) as exc:
        print(
            f"::warning::pytest-testmon identity unavailable ({exc}); "
            "emitting a never-matching key so the cache misses and the run "
            "falls back to a full record",
            file=sys.stderr,
        )
        return f"unkeyed{uuid.uuid4().hex[:9]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true", help="hash the running environment")
    group.add_argument(
        "--db", type=Path, metavar="PATH", help="hash the recording's environment row"
    )
    args = parser.parse_args(argv)

    if args.live:
        print(live_hash_with_fallback())
        return 0

    print(identity_hash(*db_triple(args.db)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
