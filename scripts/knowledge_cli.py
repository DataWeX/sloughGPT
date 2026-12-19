"""CLI consumer for KnowledgeGraph — HTTP surface.

Calls the API server over HTTP (urllib, stdlib only). Runs in its own
installed bundle, not in the domain process.

Usage:
  python scripts/knowledge_cli.py --base-url http://localhost:8000 add-node --type module --name mod.a --workspace ws1 --user u1
  python scripts/knowledge_cli.py list-nodes --workspace ws1
  python scripts/knowledge_cli.py backlinks --node-id node:xxx --workspace ws1
  python scripts/knowledge_cli.py import-datagram --datagram-path /artifacts/codebase_datagram.json --workspace ws1 --user u1
  python scripts/knowledge_cli.py stats --workspace ws1
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def _base_url(args: argparse.Namespace) -> str:
    return args.base_url.rstrip("/")


def _get(path: str, base_url: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    url = base_url + path
    if params:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        if query:
            url += "?" + query
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            body = res.read()
            return json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e


def _post(path: str, base_url: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    url = base_url + path
    data = None
    headers: dict[str, str] = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e


def _delete(path: str, base_url: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    url = base_url + path
    if params:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        if query:
            url += "?" + query
    req = urllib.request.Request(url, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2))


# ── Commands ──────────────────────────────────────────────────────────


def cmd_add_node(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body: dict[str, Any] = {
        "node_type": args.type,
        "name": args.name,
        "workspace_id": args.workspace,
    }
    if args.label:
        body["label"] = args.label
    if args.tags:
        body["tags"] = [t for t in args.tags.split(",") if t]
    result = _post("/knowledge-graph/nodes", base, body)
    _print(result)
    return 0


def cmd_add_edge(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body = {
        "source_id": args.source,
        "target_id": args.target,
        "edge_type": args.type,
        "workspace_id": args.workspace,
    }
    result = _post("/knowledge-graph/edges", base, body)
    _print(result)
    return 0


def cmd_list_nodes(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"workspace_id": args.workspace}
    if args.node_type:
        params["node_type"] = args.node_type
    if args.query:
        params["query"] = args.query
    params["limit"] = args.limit
    params["offset"] = args.offset
    result = _get("/knowledge-graph/nodes", base, params)
    _print(result)
    return 0


def cmd_list_edges(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"workspace_id": args.workspace}
    if args.edge_type:
        params["edge_type"] = args.edge_type
    if args.source_id:
        params["source_id"] = args.source_id
    if args.target_id:
        params["target_id"] = args.target_id
    params["limit"] = args.limit
    params["offset"] = args.offset
    result = _get("/knowledge-graph/edges", base, params)
    _print(result)
    return 0


def cmd_backlinks(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"node_id": args.node_id}
    if args.workspace:
        params["workspace_id"] = args.workspace
    result = _get("/knowledge-graph/backlinks", base, params)
    _print(result)
    return 0


def cmd_references(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"node_id": args.node_id}
    if args.workspace:
        params["workspace_id"] = args.workspace
    result = _get("/knowledge-graph/references", base, params)
    _print(result)
    return 0


def cmd_remove_node(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _delete(f"/knowledge-graph/nodes/{args.node_id}", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def cmd_import_datagram(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body: dict[str, Any] = {
        "datagram_path": args.datagram_path,
        "workspace_id": args.workspace,
    }
    if args.user:
        body["user_id"] = args.user
    result = _post("/knowledge-graph/import-datagram", base, body)
    _print(result)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _get("/knowledge-graph/stats", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _get("/knowledge-graph/graph", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Knowledge Graph CLI")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API server base URL")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add-node", help="Add a node")
    p.add_argument("--type", required=True, help="Node type")
    p.add_argument("--name", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--user", required=True, help="User ID (passed to auth)")
    p.add_argument("--label", default="")
    p.add_argument("--tags", default="")
    p.set_defaults(func=cmd_add_node)

    p = sub.add_parser("add-edge", help="Add an edge")
    p.add_argument("--source", required=True, help="Source node ID")
    p.add_argument("--target", required=True, help="Target node ID")
    p.add_argument("--type", required=True, help="Edge type")
    p.add_argument("--workspace", required=True)
    p.add_argument("--user", required=True, help="User ID (passed to auth)")
    p.set_defaults(func=cmd_add_edge)

    p = sub.add_parser("list-nodes", help="List nodes in a workspace")
    p.add_argument("--workspace", required=True)
    p.add_argument("--node-type")
    p.add_argument("--query", default="")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(func=cmd_list_nodes)

    p = sub.add_parser("list-edges", help="List edges in a workspace")
    p.add_argument("--workspace", required=True)
    p.add_argument("--edge-type")
    p.add_argument("--source-id")
    p.add_argument("--target-id")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(func=cmd_list_edges)

    p = sub.add_parser("backlinks", help="Nodes that reference a given node")
    p.add_argument("--node-id", required=True)
    p.add_argument("--workspace")
    p.set_defaults(func=cmd_backlinks)

    p = sub.add_parser("references", help="Nodes that a given node references")
    p.add_argument("--node-id", required=True)
    p.add_argument("--workspace")
    p.set_defaults(func=cmd_references)

    p = sub.add_parser("remove-node", help="Remove a node and its edges")
    p.add_argument("--node-id", required=True)
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_remove_node)

    p = sub.add_parser("import-datagram", help="Import codebase datagram into workspace graph")
    p.add_argument("--datagram-path", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--user", default="")
    p.set_defaults(func=cmd_import_datagram)

    p = sub.add_parser("stats", help="Workspace stats")
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("graph", help="Full graph view for a workspace")
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_graph)

    args = parser.parse_args()
    try:
        return args.func(args)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
