#!/usr/bin/env python3
"""Generate docs/TEST_INVENTORY.md — the mechanical test-case inventory.

One declaration, generated projections (the repo's descriptor pattern):
`ENVIRONMENTS` below is the single declaration of the test environments;
the inventory itself is enumerated from the tree (AST parse of Python
tests, regex scan of web tests, FEATURE-tag scan, journey registry) —
never hand-counted. `tests/test_test_inventory.py` gates freshness
(regenerated == committed) plus a shrink-only baseline of known gaps
(`tests/test_inventory_baseline.json`): fixing a gap means deleting its
baseline entry.

Usage: python scripts/gen_test_inventory.py [--check]
  default  rewrite docs/TEST_INVENTORY.md
  --check  exit 1 if the committed inventory is stale
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "TEST_INVENTORY.md"
TESTING_MD = ROOT / "docs" / "TESTING.md"

# ── The one environment declaration ─────────────────────────────────────
# id, where it runs, trigger/cadence, command, what it proves, what it
# silently skips. Human prose lives in docs/TESTING.md (which must name
# every id below — gated); this table is the machine-checked copy.
ENVIRONMENTS: list[dict[str, str]] = [
    {
        "id": "local-affected",
        "where": "dev machine / any worktree",
        "trigger": "per change",
        "command": "scripts/run_affected.sh",
        "covers": "testmon-selected affected closure",
        "skips": "slow paths deferred to a background phase (exit code = fast phase locally)",
    },
    {
        "id": "local-full",
        "where": "dev machine",
        "trigger": "on demand / testmon recording refresh",
        "command": "RUN_ALL=1 scripts/run_affected.sh",
        "covers": "full Python suite; records the testmon dependency DB",
        "skips": "ini `not slow` deselection and ini ignores still apply",
    },
    {
        "id": "local-make",
        "where": "dev machine",
        "trigger": "manual",
        "command": "make test-py-fast / test-web-lib",
        "covers": "convenience subsets (see Makefile)",
        "skips": "per-target; `test-planner` target is stale (known gap)",
    },
    {
        "id": "live-integration",
        "where": "dev machine with the stack up",
        "trigger": "manual",
        "command": "pytest tests/test_integration.py",
        "covers": "live HTTP/WebSocket API behaviour",
        "skips": "whole module skips unless /health/ready reports ready; slow-marked",
    },
    {
        "id": "journey-sweep",
        "where": "dev machine with dev-stack (never CI)",
        "trigger": "manual",
        "command": "SLO_UX_LIVE=1 python -m journeys",
        "covers": "browser journeys against :5173 + :8000 (Playwright)",
        "skips": "skips via tests/skip_gate_identity.py when stack/Playwright absent",
    },
    {
        "id": "cloud-sandbox",
        "where": "ephemeral cloud container",
        "trigger": "per session",
        "command": "pytest subsets in the sandbox venv",
        "covers": "suites runnable without optional deps / served model",
        "skips": "optional-dep modules error at collection (81 measured 2026-12-15)",
    },
    {
        "id": "ci-pr-selective",
        "where": "GitHub Actions (ci_cd.yml test-core-py)",
        "trigger": "pull_request",
        "command": "run_affected.sh tests/core-py/ (testmon, main-recorded DB)",
        "covers": "affected closure + always-on command-parity seam gate",
        "skips": "9 named files ignored in both modes",
    },
    {
        "id": "ci-main-full",
        "where": "GitHub Actions (ci_cd.yml)",
        "trigger": "push to main",
        "command": "4-shard core-py + coverage record + test-root + test-server",
        "covers": "full-suite backstop; 50% coverage floor; testmon record-merge",
        "skips": "tests/server/ and the 9 ignored files run in no CI job (known gap)",
    },
    {
        "id": "ci-web",
        "where": "GitHub Actions (ci.yml / ci_cd.yml test-web, test-strui)",
        "trigger": "pull_request / push",
        "command": "vitest run (apps/web, strui, sdk-ts) + tsc + build",
        "covers": "frontend unit/component suites",
        "skips": "passWithNoTests; test-web masked when test-strui is red",
    },
    {
        "id": "ci-e2e",
        "where": "GitHub Actions (ci.yml frontend-e2e)",
        "trigger": "pull_request / push (frontend diff only)",
        "command": "cypress run vs vite :5173 + gate spec",
        "covers": "browser-level journeys (22 specs + gate controls)",
        "skips": "step-skipped green on non-frontend diffs; visual specs excluded in config",
    },
    {
        "id": "ci-gates",
        "where": "GitHub Actions (ci.yml / ci_cd.yml contract-gate)",
        "trigger": "pull_request / push",
        "command": "check_feature_tags, board chain, ledger check, router manifest",
        "covers": "seam/contract/board/ledger gates",
        "skips": "—",
    },
    {
        "id": "ci-mobile-gateway",
        "where": "GitHub Actions (mobile.yml / gateway.yml)",
        "trigger": "push/PR on their paths",
        "command": "jest (apps/mobile), cargo test (apps/gateway Rust)",
        "covers": "mobile in-code journeys; gateway inline Rust tests",
        "skips": "jest --passWithNoTests; workflow_call entrypoints have no caller",
    },
]

WEB_ROOTS = ["apps/web", "packages/strui", "packages/sdk-ts", "apps/mobile"]
WEB_PATTERNS = [
    "*.test.ts",
    "*.test.tsx",
    "*.test.js",
    "*.test.jsx",
    "*.spec.ts",
    "*.spec.tsx",
    "*.spec.js",
    "*.spec.jsx",
]
CASE_RE = re.compile(r"(?<![\w.])(?:test|it)\s*(?:\.\s*(?:skip|only|todo|each))?\s*\(")
FEATURE_RE = re.compile(r"FEATURE:")


def _scope_dups(body, scope: str, rel: str, out: list[str]) -> None:
    seen = Counter(
        n.name for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    for name, count in seen.items():
        if count > 1:
            out.append(f"{rel}::{scope}.{name}")


def collect_python(root: Path) -> dict:
    files = sorted((root / "tests").rglob("test_*.py"))
    areas: dict[str, dict] = defaultdict(lambda: {"files": 0, "defs": 0})
    top: list[tuple[int, str]] = []
    shadowed: list[str] = []
    zero_def: list[str] = []
    total_defs = total_async = total_param = 0
    # root-module test names for twin detection
    root_names: dict[str, set[str]] = {}
    twin_names: dict[str, set[str]] = {}

    for path in files:
        rel = str(path.relative_to(root))
        parts = path.relative_to(root / "tests").parts
        area = parts[0] if len(parts) > 1 else "(root)"
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        _scope_dups(tree.body, path.stem, rel, shadowed)
        defs = asyncs = params = 0
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                _scope_dups(node.body, node.name, rel, shadowed)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test"):
                    defs += 1
                    names.add(node.name)
                    if isinstance(node, ast.AsyncFunctionDef):
                        asyncs += 1
                    for d in node.decorator_list:
                        if "parametrize" in ast.unparse(d):
                            params += 1
        areas[area]["files"] += 1
        areas[area]["defs"] += defs
        total_defs += defs
        total_async += asyncs
        total_param += params
        if defs:
            top.append((defs, rel))
        else:
            zero_def.append(rel)
        if path.parent == root / "tests":
            root_names[rel] = names
        if path.name.endswith("__corepy.py"):
            twin_names[rel] = names

    twins = []
    for twin_rel in sorted(twin_names):
        stem = Path(twin_rel).name[: -len("__corepy.py")]
        root_rel = f"tests/{stem}.py"
        if root_rel in root_names:
            twins.append(
                {
                    "root": root_rel,
                    "root_defs": len(root_names[root_rel]),
                    "twin": twin_rel,
                    "twin_defs": len(twin_names[twin_rel]),
                    "overlap": len(root_names[root_rel] & twin_names[twin_rel]),
                }
            )

    return {
        "files": len(files),
        "defs": total_defs,
        "async_defs": total_async,
        "parametrized": total_param,
        "areas": dict(areas),
        "top_files": sorted(top, reverse=True)[:10],
        "shadowed": sorted(shadowed),
        "zero_def_files": sorted(zero_def),
        "twins": twins,
    }


def collect_web(root: Path) -> dict:
    files: list[Path] = []
    seen: set[Path] = set()
    for rel_root in WEB_ROOTS:
        base = root / rel_root
        if not base.is_dir():
            continue
        for pat in WEB_PATTERNS:
            for f in base.rglob(pat):
                if "node_modules" in f.parts or "dist" in f.parts:
                    continue
                if f not in seen:
                    seen.add(f)
                    files.append(f)
    by_root: dict[str, dict] = defaultdict(lambda: {"files": 0, "cases": 0})
    total_cases = 0
    for f in files:
        cases = len(CASE_RE.findall(f.read_text(encoding="utf-8", errors="replace")))
        top = "/".join(f.relative_to(root).parts[:2])
        by_root[top]["files"] += 1
        by_root[top]["cases"] += cases
        total_cases += cases
    return {"files": len(files), "cases": total_cases, "by_root": dict(by_root)}


def collect_feature_tags(root: Path) -> list[str]:
    hits: list[str] = []
    for base_name in ("domain", "apps", "packages"):
        base = root / base_name
        if not base.is_dir():
            continue
        for pat in ("*.py", "*.ts", "*.tsx"):
            for f in base.rglob(pat):
                if any(p in f.parts for p in ("node_modules", "dist", ".next")):
                    continue
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if FEATURE_RE.search(text):
                    hits.append(str(f.relative_to(root)))
    return sorted(hits)


def collect_flows(root: Path) -> list[str]:
    flows_py = root / "packages" / "journeys" / "src" / "journeys" / "flows.py"
    if not flows_py.is_file():
        return []
    tree = ast.parse(flows_py.read_text(encoding="utf-8", errors="replace"))
    return sorted(
        n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("flow_")
    )


def collect_stats(root: Path = ROOT) -> dict:
    return {
        "python": collect_python(root),
        "web": collect_web(root),
        "feature_tag_files": collect_feature_tags(root),
        "flow_builders": collect_flows(root),
    }


def render(stats: dict) -> str:
    py: dict = stats["python"]
    web: dict = stats["web"]
    lines: list[str] = []
    lines.append("# Test Inventory — generated, do not hand-edit")
    lines.append("")
    lines.append(
        "Generated by `scripts/gen_test_inventory.py` from the tree "
        "(AST parse of Python tests, regex scan of web tests). Freshness "
        "is gated by `tests/test_test_inventory.py`; known gaps live in "
        "the shrink-only `tests/test_inventory_baseline.json`. "
        "The environment registry prose lives in `docs/TESTING.md`; "
        "this file's environment table is generated from the single "
        "`ENVIRONMENTS` declaration in the generator script."
    )
    lines.append("")
    lines.append("## Environments (declared set)")
    lines.append("")
    lines.append("| id | where | trigger | command | covers | silently skips |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for env in ENVIRONMENTS:
        lines.append(
            f"| `{env['id']}` | {env['where']} | {env['trigger']} | "
            f"`{env['command']}` | {env['covers']} | {env['skips']} |"
        )
    lines.append("")
    lines.append("## Python cases (by area under `tests/`)")
    lines.append("")
    lines.append(
        f"Files: {py['files']} · definitions (`def test*`): {py['defs']} · "
        f"async: {py['async_defs']} · parametrized functions: {py['parametrized']}. "
        "Definitions are counted by AST before collection: parametrized "
        "expansion, `slow` deselection, ini ignores, and collection "
        "errors make the executed-case count environment-dependent "
        "(48,122 collected / 47,547 selected measured 2026-12-15 in a "
        "sandbox missing optional deps) and therefore not recorded here."
    )
    lines.append("")
    lines.append("| Area | Files | Definitions |")
    lines.append("| --- | ---: | ---: |")
    for area, v in sorted(py["areas"].items(), key=lambda kv: (-kv[1]["defs"], kv[0])):
        lines.append(
            f"| `tests/{'' if area == '(root)' else area + '/'}` | {v['files']} | {v['defs']} |"
        )
    lines.append("")
    lines.append("Largest files:")
    lines.append("")
    for defs, rel in py["top_files"]:
        lines.append(f"- {defs} — `{rel}`")
    lines.append("")
    lines.append("## Web cases (regex estimate)")
    lines.append("")
    lines.append(f"Files: {web['files']} · cases (`test(`/`it(` occurrences): ~{web['cases']}.")
    lines.append("")
    lines.append("| Root | Files | Cases (est.) |")
    lines.append("| --- | ---: | ---: |")
    for key, v in sorted(web["by_root"].items(), key=lambda kv: (-kv[1]["cases"], kv[0])):
        lines.append(f"| `{key}` | {v['files']} | ~{v['cases']} |")
    lines.append("")
    lines.append("## Journey charter")
    lines.append("")
    lines.append(
        "Web flow builders in `packages/journeys/src/journeys/flows.py`: "
        + ", ".join(f"`{n}`" for n in stats["flow_builders"])
        + ". Each links to its `docs/UX_FLOWS.md` spec heading and records "
        "impl/tests/features/owner (`scripts/journey_report.py` prints status)."
    )
    lines.append("")
    lines.append("## Known gaps (baseline-shrink list)")
    lines.append("")
    lines.append(
        f"- Shadowed definitions (defined >1× in one scope, earlier never collected): {len(py['shadowed'])}"
    )
    for s in py["shadowed"]:
        lines.append(f"  - `{s}`")
    lines.append(
        f"- Zero-test files (`test_*.py` with no test functions): {len(py['zero_def_files'])}"
    )
    for z in py["zero_def_files"]:
        lines.append(f"  - `{z}`")
    lines.append(f"- Root/core-py twin pairs: {len(py['twins'])}")
    for t in py["twins"]:
        lines.append(
            f"  - `{t['root']}` ({t['root_defs']}) × `{t['twin']}` "
            f"({t['twin_defs']}), same-name overlap {t['overlap']}"
        )
    lines.append(
        f"- Source files carrying a `FEATURE:` tag: {len(stats['feature_tag_files'])} "
        "(the feature-tag CI guard covers only these)"
    )
    for f in stats["feature_tag_files"]:
        lines.append(f"  - `{f}`")
    lines.append("")
    lines.append(
        "Baseline mechanics: `tests/test_test_inventory.py` compares the "
        "shadowed / zero-def / twin sets against "
        "`tests/test_inventory_baseline.json` (equality — fixing a gap "
        "fails the gate until its entry is deleted) and requires the "
        "FEATURE-tag file count to stay at or above the baseline minimum."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="exit 1 if committed inventory is stale")
    args = ap.parse_args()
    content = render(collect_stats())
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != content:
            print("TEST_INVENTORY.md is stale — regenerate: python scripts/gen_test_inventory.py")
            return 1
        print("TEST_INVENTORY.md fresh")
        return 0
    OUT.write_text(content, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(content.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
