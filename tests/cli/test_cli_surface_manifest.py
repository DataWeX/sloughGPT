"""The product CLI surface must be declared, and journey-less entries may only shrink.

Measured 2026-12-01: `sloughgpt --help` exposed 46 visible command groups (48 registered,
two hidden aliases) and nothing tied that set to a user journey. The Page Rule and the
Command Rule each have a mechanical ratchet; the product CLI command set did not. This
gate is that ratchet.

Discovery is **static** (the same contract as ``tests/core-py/test_command_parity.py``):
the source is parsed, never executed, because real parsers have side effects. Declared
surface lives in ``apps/cli/src/command-surface.json``:

    {"untagged_baseline": N,
     "commands": {"<name>": {"tier": "ml|operator|dev",
                             "journey": "<path>#<anchor>" | null,
                             "subcommands": ["..."],
                             "note": "optional"}}}

Rules:
- a registered command that is not declared fails (no silent surface growth);
- a declared command that is not registered fails (no stale declaration);
- declared and discovered subcommands must match exactly;
- a journey citation must resolve to a real heading in a real file;
- the count of ``journey: null`` entries may only shrink — fixing one means lowering
  ``untagged_baseline`` in the same change (strict ratchet).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "apps" / "cli" / "src" / "command-surface.json"
CLI = ROOT / "apps" / "cli" / "src" / "cli.py"
GROUPS = sorted(
    p for p in (ROOT / "apps" / "cli" / "src" / "groups").glob("*.py") if p.name != "__init__.py"
)
TIERS = {"ml", "operator", "dev"}


def _names_from(call: ast.Call) -> str | None:
    """The public name in ``group("x")`` / ``command(name="x", ...)``, if given."""
    for kw in call.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
            return kw.value.value
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _scan(path: Path) -> dict[str, list[str]]:
    """Registered top-level commands and their subcommands in one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    groups: dict[str, str] = {}
    top: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                continue
            attr = dec.func.attr
            base = dec.func.value.id if isinstance(dec.func.value, ast.Name) else None
            if attr == "group" and base == "cli":
                public = _names_from(dec) or node.name
                groups[node.name] = public
                top.setdefault(public, [])
            elif attr == "command" and base == "cli":
                top.setdefault(_names_from(dec) or node.name, [])
            elif attr == "command" and base in groups:
                top[groups[base]].append(_names_from(dec) or node.name)
    for node in ast.walk(tree):
        call = node
        if not isinstance(call, ast.Call):
            continue
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "add_command"):
            continue
        if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "cli"):
            continue
        name = None
        if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
            name = call.args[1].value
        name = name or _names_from(call)
        if name:
            top.setdefault(name, [])
    return top


def registered_surface() -> dict[str, list[str]]:
    surface: dict[str, list[str]] = {}
    for path in [CLI, *GROUPS]:
        for name, subs in _scan(path).items():
            surface.setdefault(name, [])
            for sub in subs:
                if sub not in surface[name]:
                    surface[name].append(sub)
    return surface


def load_manifest() -> dict:
    assert MANIFEST.is_file(), f"missing declared surface: {MANIFEST}"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def slug(heading: str) -> str:
    """GitHub heading anchor: lowercase, drop punctuation, spaces to hyphens."""
    text = heading.strip().lstrip("#").strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s", "-", text)


@pytest.fixture(scope="module")
def registered() -> dict[str, list[str]]:
    return registered_surface()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_manifest()


def test_every_registered_command_is_declared(registered, manifest):
    declared = set(manifest["commands"])
    missing = sorted(set(registered) - declared)
    stale = sorted(declared - set(registered))
    assert not missing, (
        "registered but not declared in apps/cli/src/command-surface.json — declare the command "
        f"with a tier and (if it serves a journey) a citation: {missing}"
    )
    assert not stale, f"declared but no longer registered — remove the stale entries: {stale}"


def test_subcommands_match_declaration(registered, manifest):
    diffs = []
    for name, entry in sorted(manifest["commands"].items()):
        want = sorted(entry.get("subcommands", []))
        got = sorted(registered.get(name, []))
        if want != got:
            diffs.append(f"{name}: declared={want} registered={got}")
    assert not diffs, "subcommand surface drifted from the declaration:\n" + "\n".join(diffs)


def test_tiers_are_valid(manifest):
    bad = {n: e["tier"] for n, e in manifest["commands"].items() if e.get("tier") not in TIERS}
    assert not bad, f"tier must be one of {sorted(TIERS)}: {bad}"


def test_journey_citations_resolve(manifest):
    broken = []
    for name, entry in sorted(manifest["commands"].items()):
        ref = entry.get("journey")
        if ref is None:
            continue
        path, _, anchor = ref.partition("#")
        target = ROOT / path
        if not target.is_file():
            broken.append(f"{name}: missing file {path}")
            continue
        headings = re.findall(r"^#{1,6}\s+(.+)$", target.read_text(encoding="utf-8"), flags=re.M)
        if not any(slug(h) == anchor for h in headings):
            broken.append(f"{name}: no heading #{anchor} in {path}")
    assert not broken, "journey citations do not resolve:\n" + "\n".join(broken)


def test_untagged_surface_only_shrinks(manifest):
    untagged = [n for n, e in manifest["commands"].items() if e.get("journey") is None]
    baseline = manifest["untagged_baseline"]
    assert len(untagged) <= baseline, (
        f"{len(untagged)} commands have no journey but the baseline is {baseline}; "
        "a new command must name a journey (or the declaration must not grow silently)"
    )
    assert len(untagged) >= baseline, (
        f"untagged count dropped to {len(untagged)} — lower untagged_baseline from {baseline} "
        "to keep the ratchet strict (same rule as page-baseline.json)"
    )
