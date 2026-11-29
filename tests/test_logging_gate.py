"""Logging quality gate — declare the convention once, check it mechanically.

Documentation (`docs/LOGGING_MIGRATION.md`) says what good logging looks like;
convention alone does not hold at 2am. This is the gate that keeps sessions
honest, same ratchet pattern as `page-baseline.json` and
`command_parity_baseline.json`.

Three rules over the service surfaces (`domain/`, `apps/api/server/`):

1. **No f-string as the first argument of a log call.** ``logger.info(f"...")``
   formats unconditionally, even when the level is filtered out — the classic
   lazy-``%s`` convention; the check covers the whole message expression, so an
   f-string hidden inside a conditional (``f"..." if cond else ""``) is caught
   too. Zero tolerance: the f-string sites on this branch were fixed as part of
   the audit this gate came from, so the baseline starts empty and any entry
   would be a regression. (Scope note: `apps/cli` formats terminal display
   strings for a one-shot user-facing render where eager formatting is
   irrelevant — it is out of scope by design, not grandfathered in the baseline.)

2. **Literal logger namespaces start with ``slo.``.** The documented convention
   is `logging.getLogger("slo.<subsystem>")` (see `docs/LOGGING_MIGRATION.md`),
   and `domain/logging/_internal/bridge.py` routes that prefix. A literal
   namespace outside the convention never reaches the slo.* views. Dynamic
   names (`__name__`, f-string module paths) are a separate, open question and
   are *not* judged here — this rule only pins the literal offenders so they
   cannot multiply, and so they shrink one reviewed edit at a time.

3. **Silent ``except: pass`` may only shrink.** A swallowed exception is a log
   line that never happens: no level, no context, no traceback. 216 handlers
   across 106 files were counted at the gate's introduction (2026-11-28).
   Per-file counts are pinned: a *new* silent handler fails, and — the strict
   half of the ratchet — *fixing* one also fails until the baseline entry is
   deleted, so the baseline cannot rot into a stale blessing.

The baseline is an exact match in both directions, never a subset: adding an
entry or keeping a stale one is an explicit, reviewed edit to
`tests/logging_gate_baseline.json`.

Tests are excluded from the scan (an ``except: pass`` in a test often *is* the
fixture contract), matching how the print allowlist gate treats production code.

Regenerate the baseline after intentional changes:

    ./scripts/python -c "from tests.test_logging_gate import dump_baseline; print(dump_baseline())" \
        > tests/logging_gate_baseline.json
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCOPE_ROOTS = ("domain", "apps/api/server")
BASELINE_PATH = REPO / "tests" / "logging_gate_baseline.json"

LOG_LEVELS = {"debug", "info", "warning", "error", "exception", "critical"}


def _is_logger_receiver(expr: ast.expr) -> bool:
    """True for logger-shaped receivers, false for look-alikes.

    ``parser.error(f"...")`` is argparse, not logging — the receiver has to
    name a logger (``logger``, ``self._audit_logger``, ``_log``, …) or *be* a
    ``getLogger(...)`` call (``logging.getLogger("x").debug(...)``).
    """
    if isinstance(expr, ast.Call):
        func = expr.func
        return (isinstance(func, ast.Name) and func.id == "getLogger") or (
            isinstance(func, ast.Attribute) and func.attr == "getLogger"
        )
    if isinstance(expr, ast.Name):
        return "log" in expr.id.lower()
    if isinstance(expr, ast.Attribute):
        return "log" in expr.attr.lower()
    return False


def _skip(path: Path) -> bool:
    return "__pycache__" in path.parts or any(
        part == "tests" or part.startswith("test_") for part in path.parts
    )


def _scope_files() -> list[Path]:
    files: list[Path] = []
    for root in SCOPE_ROOTS:
        base = REPO / root
        if not base.is_dir():
            continue
        files.extend(p for p in base.rglob("*.py") if not _skip(p.relative_to(REPO)))
    return sorted(files)


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None


def scan() -> dict:
    """Run all three rules over the scope. Returns the baseline-shaped dict."""
    fstring: list[str] = []
    namespaces: dict[str, list[str]] = {}
    swallow: dict[str, int] = {}
    for path in _scope_files():
        tree = _parse(path)
        if tree is None:
            continue
        rel = str(path.relative_to(REPO))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in LOG_LEVELS
                    and node.args
                    and any(isinstance(n, ast.JoinedStr) for n in ast.walk(node.args[0]))
                    and _is_logger_receiver(func.value)
                ):
                    fstring.append(f"{rel}:{node.lineno}")
                is_get_logger = (isinstance(func, ast.Name) and func.id == "getLogger") or (
                    isinstance(func, ast.Attribute) and func.attr == "getLogger"
                )
                if (
                    is_get_logger
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and not node.args[0].value.startswith("slo")
                ):
                    namespaces.setdefault(rel, []).append(node.args[0].value)
            if (
                isinstance(node, ast.ExceptHandler)
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)
            ):
                swallow[rel] = swallow.get(rel, 0) + 1
    return {
        "fstring_log_calls": sorted(fstring),
        "bad_namespaces": {k: sorted(v) for k, v in sorted(namespaces.items())},
        "silent_except_pass": dict(sorted(swallow.items())),
    }


def dump_baseline() -> str:
    """JSON for the baseline file, minus the f-string list (always empty)."""
    data = scan()
    data.pop("fstring_log_calls")
    return json.dumps(data, indent=2, sort_keys=False) + "\n"


def _load_baseline() -> dict:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def test_gate_scope_is_actually_scanned():
    """Fail loudly if the scope moved — otherwise every rule passes vacuously."""
    files = _scope_files()
    assert len(files) > 100, f"only {len(files)} python files found under {SCOPE_ROOTS}"


def test_no_fstring_log_messages():
    """Eager formatting on a filtered level is a cost paid for a line nobody sees."""
    offenders = scan()["fstring_log_calls"]
    assert not offenders, (
        "f-string as first argument of a log call — use lazy %%s formatting so the "
        "string is only built when the level is enabled:\n" + "\n".join(f"  {o}" for o in offenders)
    )


def test_literal_logger_namespaces_match_baseline():
    """Literal namespaces outside slo.* are pinned; only the listed two may exist."""
    found = scan()["bad_namespaces"]
    baseline = _load_baseline()["bad_namespaces"]
    added = {k: v for k, v in found.items() if k not in baseline}
    stale = {k: v for k, v in baseline.items() if k not in found}
    changed = {
        k: (baseline[k], found[k]) for k in baseline if k in found and baseline[k] != found[k]
    }
    assert not added, f"new non-slo.* logger namespace (fix it or review an entry): {added}"
    assert not stale, f"baselined namespace no longer present — delete the entry: {stale}"
    assert not changed, f"namespace set changed — update the baseline entry: {changed}"


def test_silent_except_pass_matches_baseline():
    """The silent-swallow count is a per-file ratchet: it may only shrink."""
    found = scan()["silent_except_pass"]
    baseline = _load_baseline()["silent_except_pass"]
    added = {k: v for k, v in found.items() if k not in baseline}
    new_count = {k: (baseline[k], v) for k, v in found.items() if k in baseline and v > baseline[k]}
    shrank = {k: (baseline[k], v) for k, v in found.items() if k in baseline and v < baseline[k]}
    gone = sorted(k for k in baseline if k not in found)
    assert not added, (
        "new silent except: pass in a production file — log it (logger.debug/"
        "logger.exception) or justify it in a reviewed baseline edit:\n"
        + "\n".join(f"  {k}: {v} handler(s)" for k, v in sorted(added.items()))
    )
    assert not new_count, f"silent handlers grew — baseline may only shrink: {new_count}"
    assert not shrank, (
        "silent handlers fixed — delete these entries from the baseline to lock in "
        f"the win: {shrank}"
    )
    assert not gone, (
        "file left the scan scope with a baseline entry — delete it: "
        f"{sorted(gone)} (if the file was renamed, move its entry)"
    )
