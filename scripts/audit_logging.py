#!/usr/bin/env python3
"""Audit logging hygiene in ``domain/`` + ``apps/api/`` and ratchet the baseline.

Card 20261126_131838. Two of the four requested patterns are already enforced
elsewhere — f-string logger calls and bare ``except:`` in
``tests/test_code_hygiene.py``, stray prints in
``tests/test_domain_print_allowlist.py`` — so this gate covers only what those
tests do not:

  * ``logger_namespace`` — a ``getLogger(...)`` call that does not declare a
    literal ``slo.*`` namespace (``getLogger(__name__)``, dynamic names,
    unrelated literals). ``getLogger()`` (root) is allowed.
  * ``swallowed_exception`` — ``except Exception/BaseException`` whose body is
    only ``pass``, ``...`` or a docstring. Bare ``except:`` is out of scope
    (already gated), and a re-raise is not swallowed.

Usage::

    python3 scripts/audit_logging.py            # concise report, no mutation
    python3 scripts/audit_logging.py --check    # exit 1 on growth or stale entries
    python3 scripts/audit_logging.py --rehash   # rewrite the baseline to current counts

The baseline is strict in both directions: a new finding fails the gate, and
an entry that no longer matches fails too. It can only shrink through a
deliberate ``--rehash``. Stdlib only — this is a cheap gate that rides along
with any change to the scanned surfaces.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "tests" / "logging-baseline.json"
ROOTS = ("domain", "apps/api")
SKIP_DIRS = frozenset({"__pycache__", ".venv", "node_modules", ".git", "dist", "build"})
CATEGORIES = ("logger_namespace", "swallowed_exception")
SWALLOWED_TYPES = frozenset({"Exception", "BaseException"})


def _is_slo_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("slo")
    )


def _getlogger_ok(call: ast.Call) -> bool:
    """True when the call declares a namespace we can verify statically."""
    if not call.args:
        return True  # root logger, no namespace claim made
    arg = call.args[0]
    if _is_slo_literal(arg):
        return True
    if isinstance(arg, ast.JoinedStr) and arg.values and _is_slo_literal(arg.values[0]):
        return True
    return False


def _is_getlogger(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "getLogger"
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "getLogger"
        and isinstance(func.value, ast.Name)
        and func.value.id == "logging"
    )


def _exception_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_swallowed(handler: ast.ExceptHandler) -> bool:
    if handler.type is None or _exception_name(handler.type) not in SWALLOWED_TYPES:
        return False  # bare except is test_code_hygiene's job; narrow types are fine
    if not handler.body:
        return True
    return all(
        isinstance(stmt, ast.Pass)
        or (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and (stmt.value.value is Ellipsis or isinstance(stmt.value.value, str))
        )
        for stmt in handler.body
    )


def _count_tree(tree: ast.AST) -> dict[str, int]:
    counts = dict.fromkeys(CATEGORIES, 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_getlogger(node):
            if not _getlogger_ok(node):
                counts["logger_namespace"] += 1
        elif isinstance(node, ast.ExceptHandler) and _is_swallowed(node):
            counts["swallowed_exception"] += 1
    return counts


def count_source(source: str) -> dict[str, int]:
    """Count findings in one source string (used by the scanner's own test)."""
    return _count_tree(ast.parse(source))


def audit(repo: Path = REPO) -> dict[str, dict[str, int]]:
    """Return ``{category: {relative_path: count}}`` for all non-zero findings."""
    counts: dict[str, dict[str, int]] = {category: {} for category in CATEGORIES}
    for root in ROOTS:
        for path in sorted((repo / root).rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            rel = path.relative_to(repo).as_posix()
            for category, count in _count_tree(tree).items():
                if count:
                    counts[category][rel] = count
    return counts


def load_baseline() -> dict[str, dict[str, int]]:
    empty = {category: {} for category in CATEGORIES}
    if not BASELINE.exists():  # first-run bootstrap for a new checkout
        return empty
    doc = json.loads(BASELINE.read_text(encoding="utf-8"))
    return {category: dict(doc["counts"].get(category, {})) for category in CATEGORIES}


def new_findings(
    current: dict[str, dict[str, int]], baseline: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    """Findings absent from the baseline or taller than its recorded count."""
    found: dict[str, dict[str, int]] = {}
    for category in CATEGORIES:
        grew = {
            path: count
            for path, count in current[category].items()
            if count > baseline[category].get(path, 0)
        }
        if grew:
            found[category] = grew
    return found


def stale_baseline(
    current: dict[str, dict[str, int]], baseline: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    """Baseline entries whose counts no longer match what is on disk."""
    stale: dict[str, dict[str, int]] = {}
    for category in CATEGORIES:
        changed = {
            path: count
            for path, count in baseline[category].items()
            if current[category].get(path, 0) != count
        }
        if changed:
            stale[category] = changed
    return stale


def rehash(current: dict[str, dict[str, int]]) -> None:
    doc = {
        "schema": 1,
        "roots": list(ROOTS),
        "counts": {category: dict(sorted(current[category].items())) for category in CATEGORIES},
    }
    BASELINE.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="exit 1 on drift (CI mode)")
    group.add_argument(
        "--rehash", action="store_true", help="rewrite the baseline to current counts"
    )
    args = parser.parse_args(argv)

    current = audit()
    baseline = load_baseline()
    grew = new_findings(current, baseline)
    stale = stale_baseline(current, baseline)

    if args.rehash:
        rehash(current)
        print(f"rewrote {BASELINE.relative_to(REPO)}")
        return 0

    for category in CATEGORIES:
        total = sum(current[category].values())
        print(f"{category}: {total} in {len(current[category])} file(s)")
    if grew:
        print(f"NEW findings: {grew}", file=sys.stderr)
    if stale:
        print(f"STALE baseline (rehash after fixing): {stale}", file=sys.stderr)
    if args.check:
        return 1 if grew or stale else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
