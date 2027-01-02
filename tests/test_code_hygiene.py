"""Code-hygiene ratchet — the 2026-10-04 cleanup sweep, encoded as tests.

Origin: kanban card 0d4ad67b (re-created as 7d5e5a7c after the board
clobber it was filed to investigate). Every pattern below was at ZERO true
violations when this file was written, so the bar is zero forever: new
violations fail, and the fix is either real code or a reviewed allowlist
entry with a reason — never silence.

Enforced here (things ruff does NOT catch):
  1. f-string logger calls — must be lazy: logger.info("x %s", x)
  2. bare ``except:`` — ruff's E722 is disabled in pyproject.toml, so
     this test is the only guard
  3. ``<marker>:`` comment markers — kanban cards are the todo system;
     markers rot in the tree (patterns are self-excluded below)
  4. print() in domain library code — stdout-channel work (TUI renderers,
     CLI tools, protocol handshakes, stderr bootstrap warnings, ``__main__``
     demo entry points) is exempt; new library prints are not
  5. ``from __future__ import annotations`` in domain/ — scope (a), card
     7d5e5a7c: PEP 563 across the tree, so the convention cannot erode
     again (root cause was convention-by-example with zero enforcement)

Deliberately NOT enforced (open / owned elsewhere):
  - ``from __future__ import annotations`` OUTSIDE domain/ (tests, scripts,
    packages) — scope (b) remains open on card 7d5e5a7c if wanted
  - F401 unused imports — owned by ruff (pyproject [tool.ruff.lint])
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

# Never descend into these (a 7.5G node_modules lives under apps/mobile).
SKIP_DIRS = frozenset(
    {
        "node_modules",
        ".venv",
        "__pycache__",
        "dist",
        "build",
        ".git",
        ".next",
        "coverage",
        ".mypy_cache",
        ".ruff_cache",
        "test_results",
    }
)

SCAN_ROOTS = ("domain", "packages", "apps", "scripts")
PY = (".py",)
MARKER_EXTS = (".py", ".ts", ".tsx")

# Scope (a) of card 7d5e5a7c: future-import enforced in the domain trees
# (packages/core-py/domains no longer exists on main — kept for safety).
FUTURE_ROOTS = ("domain", "packages/core-py/domains")

LOGGER_FSTRING = re.compile(r"(?:logger|logging)\.(?:info|warning|error|debug)\(f['\"]")
BARE_EXCEPT = re.compile(r"except\s*:")
# Built from parts so this source file does not match its own scan.
MARKER = re.compile(
    r"\b(?:" + "|".join(("TO" + "DO", "FIX" + "ME", "HA" + "CK", "X" + "XX")) + r"):"
)

# Custom loggers whose contract rejects lazy %-args — there the f-string
# IS the correct call (StructuredLogger.info(message, **fields): one
# positional message only). Extend only via review.
FSTRING_EXEMPT = {
    "packages/avion/src/avion/core/session.py": "avion StructuredLogger.info(message, **fields) — single positional; f-string required",
}

# Existing prints that ARE the product surface (2026-10-04 sweep: 92/92
# legitimate). New files are never pre-exempted; extend only via review.
PRINT_ALLOWLIST = {
    "domain/shell/_internal/world_driver.py": "TUI/world renderer — print is the frame writer",
    "domain/multimodal/_internal/phoneme_encoder_cli.py": "CLI tool — stdout is its output channel",
    "domain/infrastructure/_internal/inference_engine.py": "ENGINE_READY parent-process protocol handshake",
    "domain/infrastructure/_internal/local_model_registry.py": "argparse CLI entrypoint (list/info/save) — checkpoint tables ARE its stdout output",
    "domain/logging/_internal/config.py": "bootstrap warning — cannot log while configuring logging",
    "domain/shell/_internal/input_device.py": "terminal echo in readline()",
    "domain/shell/_internal/vm.py": "guest console: _sys_write sends VM stdout/stderr to the process console (the capsys syscall contract)",
    "domain/shell/_internal/realm_live.py": "argparse CLI run summary",
    "domain/shell/_internal/world_stream.py": "argparse CLI run summary in main() — python -m entry, stdout is its report",
    "domain/training/_internal/lm_eval_char.py": "--json machine-readable stdout mode",
    "packages/avion/src/avion/journeys.py": "argparse CLI journey runner — [PASS]/[FAIL] report IS stdout",
    "domain/shell/_internal/cmds/dashboard.py": "dashboard watch-loop renderer — terminal frames ARE its output",
    "domain/shell/_internal/cmds/status.py": "status --json machine-readable stdout mode (CLI result channel)",
}


def iter_files(exts, roots=SCAN_ROOTS):
    """Yield files under roots, pruning heavy/irrelevant directories."""
    for root in roots:
        base = ROOT / root
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if not name.endswith(exts):
                    continue
                path = Path(dirpath) / name
                if path != SELF:
                    yield path


def line_hits(pattern, exts):
    found = []
    for path in iter_files(exts):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                rel = path.relative_to(ROOT).as_posix()
                found.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    return found


def bare_except_hits():
    """Real ``except:`` handlers via AST, same file scope as ``line_hits``.

    AST rather than the ``BARE_EXCEPT`` line-regex because prose counts as a
    hit under text matching: ``atomic_write.py`` quotes the banned pattern
    (``except: unlink``) while explaining why it exists, and the scanner
    flagged its own rule's documentation. Only a parseable
    ``ExceptHandler`` with no type is a violation; a file that fails to parse
    falls back to the regex so unparsable code stays conservatively covered.
    """
    found = []
    for path in iter_files(PY):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            for lineno, line in enumerate(text.splitlines(), 1):
                if BARE_EXCEPT.search(line):
                    found.append(f"{rel}:{lineno}: {line.strip()[:120]}")
            continue
        lines = text.splitlines()
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                lineno = node.lineno
                line = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
        found.extend(sorted(hits))
    return found


def fmt(found, limit=40):
    body = "\n".join(found[:limit])
    extra = len(found) - limit
    return body + (f"\n... and {extra} more" if extra > 0 else "")


def test_no_fstring_logger_calls():
    """Logging must use lazy %s formatting, not f-strings.

    Exempt: custom loggers that take a single pre-formatted message
    (FSTRING_EXEMPT carries the per-file reason).
    """
    found = line_hits(LOGGER_FSTRING, PY)
    prefixes = tuple(f"{path}:" for path in FSTRING_EXEMPT)
    found = [h for h in found if not h.startswith(prefixes)]
    assert not found, "f-string logger calls (use lazy %s):\n" + fmt(found)


def test_no_bare_except():
    """Bare except: swallows SystemExit/KeyboardInterrupt — catch types.

    AST-based on purpose: a line regex also matches prose *describing* the
    anti-pattern (``atomic_write.py`` documents ``except: unlink``), and a
    guard that fires on documentation gets ignored. Parsing finds only real
    ``ExceptHandler`` nodes with no type, and it catches multi-line
    ``except :`` forms a per-line scan misses.
    """
    found = bare_except_hits()
    assert not found, "bare except clauses (catch explicit types):\n" + fmt(found)


def test_no_todo_markers():
    """Markers rot — follow-ups belong on the kanban board."""
    found = line_hits(MARKER, MARKER_EXTS)
    assert not found, "in-tree task markers (file a card instead):\n" + fmt(found)


def _main_guard_ranges(tree):
    ranges = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        if not (isinstance(test.left, ast.Name) and test.left.id == "__name__"):
            continue
        if not any(isinstance(c, ast.Constant) and c.value == "__main__" for c in test.comparators):
            continue
        end = max(
            (getattr(s, "end_lineno", node.lineno) for s in ast.walk(node)), default=node.lineno
        )
        ranges.append((node.lineno, end))
    return ranges


def test_print_only_in_exempted_stdout_channels():
    """print() in domain library code needs a reason (or an exemption).

    Allowed: listed stdout-channel files, calls with file=..., and calls
    inside an ``if __name__ == "__main__"`` demo/CLI entry guard.
    """
    violations = []
    for path in iter_files(PY, roots=("domain",)):
        rel = path.relative_to(ROOT).as_posix()
        if path.name == "__main__.py":
            continue  # `python -m` entry point — stdout is its interface
        if rel in PRINT_ALLOWLIST:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:
            violations.append(f"{rel}: syntax error: {exc}")
            continue
        guards = _main_guard_ranges(tree)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                continue
            if any(kw.arg == "file" for kw in node.keywords):
                continue  # stderr/stderr-targeted warnings
            if any(lo <= node.lineno <= hi for lo, hi in guards):
                continue  # explicit demo/CLI entry point
            violations.append(
                f"{rel}:{node.lineno}: print() in library path — use the logger, "
                f"or get a channel exemption reviewed into PRINT_ALLOWLIST"
            )
    assert not violations, "library prints without an exemption:\n" + fmt(violations)


def test_domain_files_carry_future_annotations():
    """Scope (a), card 7d5e5a7c: every domain/ file carries PEP 563.

    Root cause this pins: convention-by-example with zero enforcement let
    the import decay across half the tree. Any new or edited domain file
    without it fails here.
    """
    missing, broken = [], []
    for path in iter_files(PY, roots=FUTURE_ROOTS):
        rel = path.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError) as exc:
            broken.append(f"{rel}: {exc}")
            continue
        if not any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        ):
            missing.append(rel)
    assert not broken, "unparseable domain files:\n" + fmt(broken)
    assert not missing, "domain files missing `from __future__ import annotations`:\n" + fmt(
        missing
    )
