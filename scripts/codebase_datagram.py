#!/usr/bin/env python3
"""
Codebase Datagram — stdlib-only scanner that produces a structured JSON
manifest of the repository.

Usage:
    ./scripts/python scripts/codebase_datagram.py [root] [output.json]

Output (JSON):
{
  "root": "<abs path>",
  "generated_at": "<iso>",
  "python": {
    "<module_path>": {
      "file": "<abs path>",
      "classes": [{name, bases, methods:[{name, args, decorators}], decorators}],
      "functions": [{name, args, decorators}],
      "imports": [{module, names}],
      "endpoints": [{path, method, name, source}],
      "routes": [{path, methods, name}]
    }
  },
  "typescript": {
    "<file>": {
      "components": [{name, props, hooks}],
      "interfaces": [{name, fields}],
      "routes": [{path, method, name}]
    }
  }
}
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


# ── Ignore lists ──────────────────────────────────────────────────────

IGNORE_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules",
    ".mypy_cache", ".tox", "build", "dist", ".next", "out",
}

IGNORE_FILES = {"setup.py", "conftest.py"}

PY_EXTS = {".py"}
TS_EXTS = {".ts", ".tsx"}


# ── Helpers ───────────────────────────────────────────────────────────


def should_ignore(path: Path) -> bool:
    return any(part in IGNORE_DIRS for part in path.parts) or path.name in IGNORE_FILES


def python_module_path(file_path: Path, root: Path) -> str:
    rel = file_path.relative_to(root)
    parts = list(rel.parts[:-1]) + [rel.stem]
    return ".".join(parts)


def arg_list(args: ast.arguments) -> list[str]:
    out: list[str] = []
    for a in args.posonlyargs:
        out.append(a.arg)
    for a in args.args:
        out.append(a.arg)
    if args.vararg:
        out.append("*" + args.vararg.arg)
    for a in args.kwonlyargs:
        out.append(a.arg)
    if args.kwarg:
        out.append("**" + args.kwarg.arg)
    return out


def decorator_names(decorator_list: list[ast.expr]) -> list[str]:
    out: list[str] = []
    for d in decorator_list:
        if isinstance(d, ast.Name):
            out.append(d.id)
        elif isinstance(d, ast.Attribute):
            out.append(d.attr)
        elif isinstance(d, ast.Call):
            if isinstance(d.func, ast.Name):
                out.append(d.func.id)
            elif isinstance(d.func, ast.Attribute):
                out.append(d.func.attr)
    return out


def source_snippet(source: str, node: ast.AST, lines: int = 3) -> str:
    try:
        start = node.lineno - 1
        end = min(start + lines, len(source.splitlines()))
        return "\n".join(source.splitlines()[start:end])
    except Exception:
        return ""


# ── Python parsing ────────────────────────────────────────────────────


def parse_python(file_path: Path, root: Path) -> dict[str, Any]:
    """Parse a single Python file into a datagram record."""
    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as e:
        return {"file": str(file_path), "error": f"SyntaxError: {e}", "classes": [], "functions": [], "imports": [], "endpoints": [], "routes": []}
    except Exception as e:
        return {"file": str(file_path), "error": str(e), "classes": [], "functions": [], "imports": [], "endpoints": [], "routes": []}

    record: dict[str, Any] = {
        "file": str(file_path),
        "classes": [],
        "functions": [],
        "imports": [],
        "endpoints": [],
        "routes": [],
    }

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                record["imports"].append({"module": alias.name, "names": [alias.asname or alias.name]})
        elif isinstance(node, ast.ImportFrom):
            record["imports"].append({
                "module": node.module or "",
                "names": [a.name for a in node.names],
            })
        elif isinstance(node, ast.ClassDef):
            record["classes"].append(parse_class(node, source))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            record["functions"].append(parse_function(node, source))

    # Endpoint detection: @endpoint("...") decorators on methods
    for cls in record["classes"]:
        for method in cls.get("methods", []):
            for dec in method.get("decorators", []):
                if dec == "endpoint":
                    # Try to extract the string arg from the decorator call
                    record["endpoints"].append({
                        "class": cls["name"],
                        "method": method["name"],
                        "source": method["source"],
                    })

    return record


def parse_class(node: ast.ClassDef, source: str) -> dict[str, Any]:
    return {
        "name": node.name,
        "bases": [ast.unparse(b) if hasattr(ast, "unparse") else _base_str(b) for b in node.bases],
        "decorators": decorator_names(node.decorator_list),
        "methods": [parse_method(m, source) for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))],
    }


def parse_function(node: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> dict[str, Any]:
    return {
        "name": node.name,
        "args": arg_list(node.args),
        "decorators": decorator_names(node.decorator_list),
        "async": isinstance(node, ast.AsyncFunctionDef),
        "source": source_snippet(source, node),
    }


def parse_method(node: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> dict[str, Any]:
    return {
        "name": node.name,
        "args": arg_list(node.args),
        "decorators": decorator_names(node.decorator_list),
        "async": isinstance(node, ast.AsyncFunctionDef),
        "source": source_snippet(source, node),
    }


def _base_str(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_base_str(node.value)}.{node.attr}"
    return ast.unparse(node) if hasattr(ast, "unparse") else str(node)


# ── TypeScript parsing (regex-based, lightweight) ─────────────────────


def parse_typescript(file_path: Path) -> dict[str, Any]:
    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return {"file": str(file_path), "error": str(e), "components": [], "interfaces": [], "routes": []}

    record: dict[str, Any] = {"file": str(file_path), "components": [], "interfaces": [], "routes": []}

    # React/Preact components: function/const Name = ...
    for m in re.finditer(
        r"(?:export\s+)?(?:default\s+)?(?:function|const)\s+([A-Z]\w*)\s*(?:=\s*)?(?:\([^)]*\)\s*)?(?:<[^>]+>)?\s*(?:[:=]|$)",
        source,
    ):
        name = m.group(1)
        if name not in ("React", "Component", "PureComponent"):
            record["components"].append({"name": name})

    # Interfaces/types
    for m in re.finditer(r"(?:export\s+)?(?:interface|type)\s+(\w+)", source):
        name = m.group(1)
        if name not in ("Props", "State"):
            record["interfaces"].append({"name": name})

    # Next.js route handlers: export async function GET/POST/etc
    for method in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"):
        for m in re.finditer(rf"export\s+async\s+function\s+{method}\s*\(", source):
            record["routes"].append({"method": method, "file": str(file_path)})

    return record


# ── Main ──────────────────────────────────────────────────────────────


def scan(root: Path) -> dict[str, Any]:
    datagram: dict[str, Any] = {
        "root": str(root.resolve()),
        "generated_at": datetime.now(UTC).isoformat(),
        "python": {},
        "typescript": {},
    }

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored dirs in place
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")]

        for fname in filenames:
            fpath = Path(dirpath) / fname
            if should_ignore(fpath):
                continue

            ext = fpath.suffix.lower()
            if ext in PY_EXTS:
                mod = python_module_path(fpath, root)
                datagram["python"][mod] = parse_python(fpath, root)
            elif ext in TS_EXTS:
                datagram["typescript"][str(fpath)] = parse_typescript(fpath)

    return datagram


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path.cwd()
    output = Path(argv[2]) if len(argv) > 2 else Path("codebase_datagram.json")

    if not root.exists():
        print(f"Root does not exist: {root}", file=sys.stderr)
        return 1

    datagram = scan(root)
    output.write_text(json.dumps(datagram, indent=2), encoding="utf-8")

    total_py = len(datagram["python"])
    total_ts = len(datagram["typescript"])
    total_classes = sum(len(m.get("classes", [])) for m in datagram["python"].values())
    total_funcs = sum(len(m.get("functions", [])) for m in datagram["python"].values())
    total_endpoints = sum(len(m.get("endpoints", [])) for m in datagram["python"].values())

    print(f"Scanned {root}")
    print(f"  Python modules: {total_py}")
    print(f"  TypeScript files: {total_ts}")
    print(f"  Classes: {total_classes}")
    print(f"  Functions: {total_funcs}")
    print(f"  Endpoints (@endpoint): {total_endpoints}")
    print(f"  Wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
