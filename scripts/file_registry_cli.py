"""CLI consumer for FileRegistry — terminal surface.

Calls the domain layer directly (in-process, no HTTP).

Usage:
  python scripts/file_registry_cli.py register --kind upload --path /tmp/file.txt --workspace ws1 --user u1
  python scripts/file_registry_cli.py list --workspace ws1
  python scripts/file_registry_cli.py stats --workspace ws1
  python scripts/file_registry_cli.py verify --workspace ws1
  python scripts/file_registry_cli.py sync-catalog --workspace ws1 --user u1
"""

from __future__ import annotations

import argparse
import json
import sys

from domain.infrastructure.file_registry import (
    FILE_KINDS,
    SOURCE_KINDS,
    get_file_registry,
)


def cmd_register(args: argparse.Namespace) -> int:
    fr = get_file_registry()
    record = fr.register(
        kind=args.kind,
        path=args.path,
        user_id=args.user,
        workspace_id=args.workspace,
        name=args.name,
        source=args.source,
        tags=args.tags.split(",") if args.tags else [],
    )
    print(json.dumps(record.to_dict(), indent=2))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    fr = get_file_registry()
    records = fr.list(
        args.workspace,
        kind=args.kind,
        source=args.source,
        query=args.query,
        include_shared=True,
    )
    print(json.dumps([r.to_dict() for r in records], indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    fr = get_file_registry()
    print(json.dumps(fr.stats(args.workspace), indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    fr = get_file_registry()
    print(json.dumps(fr.verify(args.workspace, kind=args.kind), indent=2))
    return 0


def cmd_sync_catalog(args: argparse.Namespace) -> int:
    fr = get_file_registry()
    registered = fr.sync_from_catalog(args.workspace, user_id=args.user)
    print(json.dumps(
        {
            "registered": [r.to_dict() for r in registered],
            "total": len(registered),
            "workspace_id": args.workspace,
        },
        indent=2,
    ))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="FileRegistry CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_register = sub.add_parser("register", help="Register a file")
    p_register.add_argument("--kind", required=True, choices=list(FILE_KINDS))
    p_register.add_argument("--path", required=True)
    p_register.add_argument("--workspace", required=True)
    p_register.add_argument("--user", required=True)
    p_register.add_argument("--name", default="")
    p_register.add_argument("--source", default="local")
    p_register.add_argument("--tags", default="")
    p_register.set_defaults(func=cmd_register)

    p_list = sub.add_parser("list", help="List files in a workspace")
    p_list.add_argument("--workspace", required=True)
    p_list.add_argument("--kind", choices=list(FILE_KINDS))
    p_list.add_argument("--source", choices=list(SOURCE_KINDS))
    p_list.add_argument("--query", default="")
    p_list.set_defaults(func=cmd_list)

    p_stats = sub.add_parser("stats", help="Workspace stats")
    p_stats.add_argument("--workspace", required=True)
    p_stats.set_defaults(func=cmd_stats)

    p_verify = sub.add_parser("verify", help="Verify files exist")
    p_verify.add_argument("--workspace", required=True)
    p_verify.add_argument("--kind", choices=list(FILE_KINDS))
    p_verify.set_defaults(func=cmd_verify)

    p_sync = sub.add_parser("sync-catalog", help="Sync catalog models into workspace")
    p_sync.add_argument("--workspace", required=True)
    p_sync.add_argument("--user", required=True)
    p_sync.set_defaults(func=cmd_sync_catalog)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
