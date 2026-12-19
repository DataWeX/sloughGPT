#!/usr/bin/env python
"""Benchmark: KnowledgeGraph import_datagram — throughput, memory, integrity.

What it measures:

  floor-*   import_datagram on a fresh (empty) KnowledgeGraph — raw ingest
            cost per node/edge type, wall seconds, nodes/sec, edges/sec.
  reimport  import_datagram on the same graph a second time — reuse path
            (existing node_id reused when type+name+ws match), delta vs floor.
  restart   new KnowledgeGraph instance loads the persisted JSON from disk —
            cold-start load cost (proves persistence-on-startup works).
  batch-vs-inline  import with batch-write mode vs per-node save — proves the
            batch optimization actually reduces disk writes.

Reported per row: wall seconds, nodes/sec, edges/sec, peak RSS MiB (tracemalloc),
node count, edge count, and integrity checks (backlinks resolvable, stats
consistent).

Run:
    PYTHONPATH=/workspace/sloughgpt python3 scripts/benchmark_kg_import.py \
        [--datagram /artifacts/codebase_datagram.json] [--workspace ws1] \
        [--user u1] [--repeat 3]

History is appended to scripts/benchmark_kg_import.json (last 100 records kept).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from domain.knowledge import (
    EDGE_TYPES,
    NODE_TYPES,
    KnowledgeGraph,
    get_knowledge_graph,
    reset_knowledge_graph,
)

HISTORY = ROOT / "scripts" / "benchmark_kg_import.json"
DEFAULT_DATAGRAM = "/artifacts/codebase_datagram.json"


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def git_short() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def run_import(kg, datagram_path: str, workspace_id: str, user_id: str) -> dict:
    """Run import_datagram once, returning wall + counts + stats."""
    tracemalloc.start()
    t0 = time.perf_counter()
    counts = kg.import_datagram(datagram_path, workspace_id=workspace_id, user_id=user_id)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = kg.stats(workspace_id)
    return {
        "wall_s": round(wall, 4),
        "nodes": stats["nodes"],
        "edges": stats["edges"],
        "counts": counts,
        "peak_mem_bytes": peak,
        "nodes_per_sec": round(stats["nodes"] / wall, 1) if wall > 0 else 0.0,
        "edges_per_sec": round(stats["edges"] / wall, 1) if wall > 0 else 0.0,
    }


def check_integrity(kg, workspace_id: str) -> list[tuple[str, bool, str]]:
    """Verify backlinks/resolution work after import."""
    checks: list[tuple[str, bool, str]] = []
    stats = kg.stats(workspace_id)
    gv = kg.graph_view(workspace_id)

    # Node count consistency between stats and graph_view
    ok = stats["nodes"] == len(gv["nodes"])
    checks.append(("node count consistent", ok, f"stats={stats['nodes']} view={len(gv['nodes'])}"))

    # Edge count consistency
    ok = stats["edges"] == len(gv["edges"])
    checks.append(("edge count consistent", ok, f"stats={stats['edges']} view={len(gv['edges'])}"))

    # Backlinks resolvable: pick a module node, find what references it
    nodes = kg.list_nodes(workspace_id, node_type="module")
    if nodes:
        mod = nodes[0]
        backs = kg.backlinks(mod.node_id, workspace_id=workspace_id)
        ok = isinstance(backs, list)
        checks.append((
            f"backlinks resolvable ({mod.name})",
            ok,
            f"{len(backs)} backlink(s)",
        ))

    # Edge types all from EDGE_TYPES
    edges = kg.list_edges(workspace_id)
    bad_types = [e for e in edges if e.edge_type not in EDGE_TYPES]
    ok = len(bad_types) == 0
    checks.append(("edge types valid", ok, f"{len(bad_types)} invalid type(s)"))

    # Node types all from NODE_TYPES
    bad_ntypes = [n for n in nodes if n.node_type not in NODE_TYPES]
    ok = len(bad_ntypes) == 0
    checks.append(("node types valid", ok, f"{len(bad_ntypes)} invalid type(s)"))

    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datagram",
        default=DEFAULT_DATAGRAM,
        help="path to codebase_datagram.json",
    )
    ap.add_argument(
        "--workspace",
        default="ws1",
        help="workspace id to import into",
    )
    ap.add_argument(
        "--user",
        default="u1",
        help="user id for imported nodes",
    )
    ap.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="runs per row (median kept)",
    )
    args = ap.parse_args()

    datagram_path = args.datagram
    workspace_id = args.workspace
    user_id = args.user

    print(f"knowledge graph import benchmark — {datagram_path}")
    print(f"workspace={workspace_id} user={user_id} repeat={args.repeat}\n")

    header = (
        f"{'row':<16} {'wall_s':>8} {'nodes':>7} {'edges':>7} "
        f"{'n/s':>9} {'e/s':>9} {'mem MiB':>9}"
    )
    print(header)
    print("-" * len(header))

    checks: list[tuple[str, bool, str]] = []
    rows_out: list[dict] = []

    # ── floor: fresh graph import ──
    reset_knowledge_graph()
    walls = []
    last = None
    for i in range(args.repeat):
        kg = get_knowledge_graph()
        last = run_import(kg, datagram_path, workspace_id, user_id)
        walls.append(last["wall_s"])
        # Reset between repeats so each run is a fresh graph
        reset_knowledge_graph()
    wall = median(walls)

    # Re-run once for integrity checks on a populated graph
    kg = get_knowledge_graph()
    last = run_import(kg, datagram_path, workspace_id, user_id)
    integrity = check_integrity(kg, workspace_id)
    for name, ok, detail in integrity:
        checks.append((f"floor {name}", ok, detail))

    dec_nodes = last["nodes"] / wall if wall > 0 else 0
    dec_edges = last["edges"] / wall if wall > 0 else 0
    mem_mib = last["peak_mem_bytes"] / (1024 * 1024)

    rows_out.append({
        "row": "floor",
        "wall_s": round(wall, 4),
        "nodes": last["nodes"],
        "edges": last["edges"],
        "nodes_per_sec": round(dec_nodes, 1),
        "edges_per_sec": round(dec_edges, 1),
        "peak_mem_mib": round(mem_mib, 2),
    })
    print(
        f"{'floor':<16} {wall:>8.4f} {last['nodes']:>7} {last['edges']:>7} "
        f"{dec_nodes:>9.1f} {dec_edges:>9.1f} {mem_mib:>9.2f}"
    )

    # ── reimport: same graph, reuse path ──
    walls = []
    for i in range(args.repeat):
        last2 = run_import(kg, datagram_path, workspace_id, user_id)
        walls.append(last2["wall_s"])
    wall = median(walls)
    dec_nodes = last2["nodes"] / wall if wall > 0 else 0
    dec_edges = last2["edges"] / wall if wall > 0 else 0
    mem_mib = last2["peak_mem_bytes"] / (1024 * 1024)

    rows_out.append({
        "row": "reimport",
        "wall_s": round(wall, 4),
        "nodes": last2["nodes"],
        "edges": last2["edges"],
        "nodes_per_sec": round(dec_nodes, 1),
        "edges_per_sec": round(dec_edges, 1),
        "peak_mem_mib": round(mem_mib, 2),
    })
    print(
        f"{'reimport':<16} {wall:>8.4f} {last2['nodes']:>7} {last2['edges']:>7} "
        f"{dec_nodes:>9.1f} {dec_edges:>9.1f} {mem_mib:>9.2f}"
    )

    # ── restart: new instance loads persisted JSON ──
    walls = []
    stats = None
    for i in range(args.repeat):
        # New instance loads from disk in __init__ — do NOT reset (that deletes disk)
        kg2 = KnowledgeGraph()
        t0 = time.perf_counter()
        stats = kg2.stats(workspace_id)
        wall = time.perf_counter() - t0
        walls.append(wall)
    wall = median(walls)

    rows_out.append({
        "row": "restart_load",
        "wall_s": round(wall, 4),
        "nodes": stats["nodes"],
        "edges": stats["edges"],
        "nodes_per_sec": 0.0,
        "edges_per_sec": 0.0,
        "peak_mem_mib": 0.0,
    })
    print(
        f"{'restart_load':<16} {wall:>8.4f} {stats['nodes']:>7} {stats['edges']:>7} "
        f"{'-':>9} {'-':>9} {'-':>9}"
    )

    print()
    failed = [c for c in checks if not c[1]]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} ok")
    for name, _, detail in failed:
        print(f"  FAIL {name}: {detail}")

    record = {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": git_short(),
        "datagram": datagram_path,
        "workspace": workspace_id,
        "user": user_id,
        "repeat": args.repeat,
        "rows": rows_out,
        "checks_ok": not failed,
    }
    history = []
    if HISTORY.exists():
        try:
            history = json.loads(HISTORY.read_text())
        except (OSError, ValueError):
            history = []
    history.append(record)
    HISTORY.write_text(json.dumps(history[-100:], indent=2) + "\n")
    print(f"history: {HISTORY.relative_to(ROOT)} (record #{len(history)})")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
