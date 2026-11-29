"""Logging-hygiene ratchet for the two categories the existing gates miss.

Card 20261126_131838 asked for an audit of ``domain/`` + ``apps/api/`` and a
mechanical parity-style gate. Prints and f-string logger calls are already
gated by ``tests/test_domain_print_allowlist.py`` and
``tests/test_code_hygiene.py``; re-checking them here would be redundant (Test
Rule, clause 2). This gate covers only:

  * ``getLogger`` calls that do not declare a literal ``slo.*`` namespace
    (``getLogger(__name__)``, dynamic names, unrelated literals);
  * swallowed exceptions (``except Exception: pass`` and friends).

The baseline is strict: a new finding fails, and a stale entry fails too, so
removing a violation requires ``scripts/audit_logging.py --rehash`` — the
baseline can only shrink through a deliberate, reviewed edit.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import audit_logging as gate  # noqa: E402


def test_scanner_detects_only_the_two_uncovered_categories():
    source = """
import logging
logging.getLogger("slo.test")          # allowed
logging.getLogger(f"slo.{component}")  # allowed
logging.getLogger()                    # root logger: allowed
logging.getLogger(__name__)            # non-slo module namespace
logging.getLogger(name)                # dynamic namespace
try:
    work()
except Exception:
    pass                               # swallowed
try:
    work()
except ValueError as exc:
    raise RuntimeError("wrapped") from exc  # not swallowed
"""
    counts = gate.count_source(source)
    assert counts == {"logger_namespace": 2, "swallowed_exception": 1}


def test_logging_baseline_has_no_growth_or_stale_entries():
    current = gate.audit()
    baseline = gate.load_baseline()
    assert gate.new_findings(current, baseline) == {}, "new logging violations — fix or justify"
    assert gate.stale_baseline(current, baseline) == {}, (
        "baseline entries no longer violated — run scripts/audit_logging.py --rehash"
    )


def test_ratchet_catches_growth_and_stale_entries():
    current = {"logger_namespace": {"a.py": 2, "b.py": 1}, "swallowed_exception": {}}
    baseline = {"logger_namespace": {"a.py": 1, "gone.py": 1}, "swallowed_exception": {}}
    assert gate.new_findings(current, baseline) == {"logger_namespace": {"a.py": 2, "b.py": 1}}
    assert gate.stale_baseline(current, baseline) == {"logger_namespace": {"a.py": 1, "gone.py": 1}}
    shrunk = {"logger_namespace": {"a.py": 1}, "swallowed_exception": {}}
    cleaned = {"logger_namespace": {"a.py": 1}, "swallowed_exception": {}}
    assert gate.new_findings(shrunk, cleaned) == {}
    assert gate.stale_baseline(shrunk, cleaned) == {}
