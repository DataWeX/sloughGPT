"""CLI consumer for the Library (FileRegistry domain core) — HTTP surface.

Calls the API server over HTTP (urllib, stdlib only). Runs in its own
installed bundle, not in the domain process.

Usage:
  python scripts/library_cli.py --base-url http://localhost:8000 register --kind upload --path /tmp/file.txt --workspace ws1 --user u1
  python scripts/library_cli.py list --workspace ws1
  python scripts/library_cli.py stats --workspace ws1
  python scripts/library_cli.py verify --workspace ws1
  python scripts/library_cli.py sync-catalog --workspace ws1 --user u1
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


def cmd_register(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body: dict[str, Any] = {
        "kind": args.kind,
        "path": args.path,
        "workspace_id": args.workspace,
    }
    if args.name:
        body["name"] = args.name
    body["source"] = args.source
    if args.tags:
        body["tags"] = [t for t in args.tags.split(",") if t]
    body["shared_with"] = [s for s in (args.shared_with or "").split(",") if s]
    result = _post("/library/register", base, body)
    _print(result)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"workspace_id": args.workspace}
    if args.kind:
        params["kind"] = args.kind
    if args.source:
        params["source"] = args.source
    if args.query:
        params["query"] = args.query
    params["limit"] = args.limit
    params["offset"] = args.offset
    result = _get("/library", base, params)
    _print(result)
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _get(f"/library/{args.file_id}", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _delete(f"/library/{args.file_id}", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def cmd_share(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body = {
        "file_id": args.file_id,
        "from_workspace_id": args.from_workspace,
        "to_workspace_id": args.to_workspace,
    }
    result = _post("/library/share", base, body)
    _print(result)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    base = _base_url(args)
    result = _get("/library/stats", base, {"workspace_id": args.workspace})
    _print(result)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    base = _base_url(args)
    params: dict[str, Any] = {"workspace_id": args.workspace}
    if args.kind:
        params["kind"] = args.kind
    result = _get("/library/verify", base, params)
    _print(result)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body: dict[str, Any] = {"workspace_id": args.workspace, "source": args.source}
    if args.kinds:
        body["kinds"] = [k for k in args.kinds.split(",") if k]
    result = _post("/library/scan", base, body)
    _print(result)
    return 0


def cmd_sync_catalog(args: argparse.Namespace) -> int:
    base = _base_url(args)
    body = {"workspace_id": args.workspace}
    result = _post("/library/sync-catalog", base, body)
    _print(result)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Library CLI")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API server base URL")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("register", help="Register a file")
    p.add_argument("--kind", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--user", required=True, help="User ID (passed to auth, not used by library API directly)")
    p.add_argument("--name", default="")
    p.add_argument("--source", default="local")
    p.add_argument("--tags", default="")
    p.add_argument("--shared-with", default="")
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("list", help="List files in a workspace")
    p.add_argument("--workspace", required=True)
    p.add_argument("--kind")
    p.add_argument("--source")
    p.add_argument("--query", default="")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("get", help="Get a file record")
    p.add_argument("--file-id", required=True)
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_get)

    p = sub.add_parser("remove", help="Remove a file reference")
    p.add_argument("--file-id", required=True)
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_remove)

    p = sub.add_parser("share", help="Share a file with another workspace")
    p.add_argument("--file-id", required=True)
    p.add_argument("--from-workspace", required=True)
    p.add_argument("--to-workspace", required=True)
    p.set_defaults(func=cmd_share)

    p = sub.add_parser("stats", help="Workspace stats")
    p.add_argument("--workspace", required=True)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("verify", help="Verify files exist")
    p.add_argument("--workspace", required=True)
    p.add_argument("--kind")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("scan", help="Scan filesystem and register findings")
    p.add_argument("--workspace", required=True)
    p.add_argument("--source", default="local")
    p.add_argument("--kinds", default="")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("sync-catalog", help="Sync catalog models into workspace")
    p.add_argument("--workspace", required=True)
    p.add_argument("--user", required=True, help="User ID (passed to auth)")
    p.set_defaults(func=cmd_sync_catalog)

    args = parser.parse_args()
    try:
        return args.func(args)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
