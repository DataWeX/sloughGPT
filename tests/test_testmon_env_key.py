"""The testmon environment-identity hash that scopes the CI cache key.

Card 20261204_131712. ``actions/cache`` used to key testmon DBs on
``testmon-v1-<sha>``; a PR then restored a recording made under a different
package set, testmon deleted it and re-executed the whole suite (42,706 tests
/ 11m42s, PR #444). ``scripts/testmon_env_key.py`` closes that by hashing the
identity testmon itself stores: ``(environment_name, system_packages,
python_version)``, patch versions dropped.

The two sides must agree by construction, not by a second implementation:

* ``--live`` reads the running env through testmon's own functions;
* ``--db`` reads the ``environment`` row out of the merged recording.

pytest-testmon is a CI-pinned dependency and may not be installed in a local
dev env, so the live side is exercised against a stand-in module — what is
asserted is our adapter's contract (which functions it calls, how it composes
the triple), not the dependency's own behaviour.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pytest

from scripts import testmon_env_key

# The slice of pytest-testmon 2.x's schema this script reads (testmon/db.py
# init_tables: ``environment`` is the only table the identity lives in).
_DDL = """
CREATE TABLE environment (
    id INTEGER PRIMARY KEY ASC,
    environment_name TEXT,
    system_packages TEXT,
    python_version TEXT,
    UNIQUE (environment_name, system_packages, python_version)
);
"""


def _recording(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    with sqlite3.connect(path) as con:
        con.executescript(_DDL)
        con.executemany(
            "INSERT INTO environment (environment_name, system_packages, python_version) VALUES (?, ?, ?)",
            rows,
        )
    return path


def test_identity_hash_is_short_hex_and_field_sensitive() -> None:
    triple = ("default", "numpy 2.4, pytest 9.2", "3.12.16")
    digest = testmon_env_key.identity_hash(*triple)
    assert re.fullmatch(r"[0-9a-f]{16}", digest), digest
    assert digest == testmon_env_key.identity_hash(*triple), "hash must be stable"
    for index in range(3):
        other = list(triple)
        other[index] += "x"
        assert testmon_env_key.identity_hash(*other) != digest, (
            "each identity field must move the key — otherwise a real environment "
            "change would restore a foreign recording"
        )


def test_db_identity_reads_the_single_environment_row(tmp_path: Path) -> None:
    path = _recording(tmp_path / ".testmondata", [("default", "numpy 2.4", "3.12.16")])
    assert testmon_env_key.db_triple(path) == ("default", "numpy 2.4", "3.12.16")


def test_db_identity_refuses_an_ambiguous_recording(tmp_path: Path) -> None:
    """Two environments mean the merge already failed; keying on either would
    hand PRs a DB that only half matches their environment."""
    path = _recording(
        tmp_path / ".testmondata",
        [("default", "numpy 2.4", "3.12.16"), ("default", "numpy 2.5", "3.12.16")],
    )
    with pytest.raises(SystemExit, match="expected exactly one environment row"):
        testmon_env_key.db_triple(path)


def test_db_identity_refuses_a_file_that_is_not_a_recording(tmp_path: Path) -> None:
    path = tmp_path / ".testmondata"
    path.write_text("not a database")
    with pytest.raises(SystemExit, match="not a readable testmon recording"):
        testmon_env_key.db_triple(path)


def test_live_identity_equals_the_recording_it_would_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closed loop: what --live hashes is exactly what testmon stores, so the
    save side (--db) and the restore side (--live) name the same key."""
    (tmp_path / "testmon").mkdir()
    (tmp_path / "testmon" / "__init__.py").write_text("")
    (tmp_path / "testmon" / "common.py").write_text(
        "import re\n"
        "def get_system_packages(ignore=None):\n"
        "    return 'beta 1.2.3, alpha 0.9.1'\n"
        "def drop_patch_version(system_packages):\n"
        "    return re.sub(r'\\b([\\w_-]+\\s\\d+\\.\\d+)\\.\\w+\\b', r'\\1', system_packages)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "testmon", raising=False)
    monkeypatch.delitem(sys.modules, "testmon.common", raising=False)

    environment_name, system_packages, python_version = testmon_env_key.live_triple()
    assert (environment_name, system_packages) == ("default", "beta 1.2, alpha 0.9")
    assert python_version == "%d.%d.%d" % sys.version_info[:3], (
        "the live python_version must be the running interpreter's — testmon "
        "records sys.version_info.major/minor/micro"
    )

    path = _recording(
        tmp_path / ".testmondata", [(environment_name, system_packages, python_version)]
    )
    assert testmon_env_key.identity_hash(*testmon_env_key.db_triple(path)) == (
        testmon_env_key.identity_hash(environment_name, system_packages, python_version)
    ), "live and recorded identities diverged — every PR would miss the cache"


def test_live_falls_back_to_a_never_matching_key(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Unknown state is a full run, never a guess: if testmon cannot be read,
    the key must miss the cache rather than reuse a foreign recording."""
    monkeypatch.setitem(sys.modules, "testmon", None)
    monkeypatch.delitem(sys.modules, "testmon.common", raising=False)

    token = testmon_env_key.live_hash_with_fallback()
    assert token.startswith("unkeyed") and len(token) == len("unkeyed") + 9, token
    assert token != testmon_env_key.live_hash_with_fallback(), "fallback must be unique per run"
    assert "::warning::" in capsys.readouterr().err
