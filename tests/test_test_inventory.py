"""Test-inventory gate — format (declared envs) + inventory + shrink-only baseline.

Formalizes what is tested and where it runs:
- `docs/TEST_INVENTORY.md` must equal a fresh regeneration (never hand-edited;
  regenerate with `python scripts/gen_test_inventory.py`).
- Every environment id in the generator's `ENVIRONMENTS` declaration must be
  named in `docs/TESTING.md` (the human registry prose).
- Known mechanical gaps (shadowed definitions that never collect, zero-test
  files, root/core-py twin pairs) must match
  `tests/test_inventory_baseline.json` exactly: a NEW gap fails, and FIXING a
  gap also fails until its baseline entry is deleted (shrink-only ratchet,
  the page-baseline / command-parity precedent). `FEATURE:`-tag coverage is
  a floor, not an equality — tagging more files is welcome.

Seeded 2026-12-15 from the full mechanical audit (script methods in
`scripts/gen_test_inventory.py`); see that audit for the evidence behind
each baseline entry.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "tests" / "test_inventory_baseline.json"


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "gen_test_inventory", ROOT / "scripts" / "gen_test_inventory.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gen():
    return _load_generator()


@pytest.fixture(scope="module")
def stats(gen):
    return gen.collect_stats(ROOT)


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def _diff_msg(label: str, actual: set, expected: set) -> str:
    new = sorted(actual - expected)
    fixed = sorted(expected - actual)
    parts = [f"{label} drifted from baseline (shrink-only):"]
    if new:
        parts.append(f"  NEW (fix the code or, if intentional, review-add): {new}")
    if fixed:
        parts.append(f"  FIXED (delete these baseline entries): {fixed}")
    return "\n".join(parts)


def test_inventory_fresh(gen, stats):
    committed = (ROOT / "docs" / "TEST_INVENTORY.md").read_text(encoding="utf-8")
    fresh = gen.render(stats)
    if committed != fresh:
        # Point at the first differing line — a wall of diff helps nobody.
        a_lines, b_lines = committed.splitlines(), fresh.splitlines()
        first = next(
            (i for i, (a, b) in enumerate(zip(a_lines, b_lines)) if a != b),
            min(len(a_lines), len(b_lines)),
        )
        raise AssertionError(
            "docs/TEST_INVENTORY.md is stale (first difference at line "
            f"{first + 1}). Regenerate: python scripts/gen_test_inventory.py"
        )


def test_environments_declared_in_testing_md(gen):
    testing = (ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")
    missing = [e["id"] for e in gen.ENVIRONMENTS if e["id"] not in testing]
    assert not missing, (
        "docs/TESTING.md must name every declared environment id; missing: "
        f"{missing} (add the id to the registry table, or remove it from "
        "ENVIRONMENTS in scripts/gen_test_inventory.py if retired)"
    )


def test_shadowed_definitions_match_baseline(stats, baseline):
    actual = set(stats["python"]["shadowed"])
    expected = set(baseline["shadowed"])
    assert actual == expected, _diff_msg("shadowed definitions", actual, expected)


def test_zero_def_files_match_baseline(stats, baseline):
    actual = set(stats["python"]["zero_def_files"])
    expected = set(baseline["zero_def_files"])
    assert actual == expected, _diff_msg("zero-def files", actual, expected)


def test_twin_pairs_match_baseline(stats, baseline):
    actual = {t["root"] for t in stats["python"]["twins"]}
    expected = set(baseline["twin_roots"])
    assert actual == expected, _diff_msg("root/core-py twin pairs", actual, expected)


def test_feature_tag_coverage_floor(stats, baseline):
    count = len(stats["feature_tag_files"])
    floor = baseline["feature_tag_files_min"]
    assert count >= floor, (
        f"FEATURE:-tagged source files fell to {count} (floor {floor}): "
        "a tag was removed — restore it or lower the floor in "
        "tests/test_inventory_baseline.json with a reviewed edit"
    )
