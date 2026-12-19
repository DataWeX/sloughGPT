"""CLI consumer for KnowledgeGraph — terminal surface.

Calls the domain layer directly (in-process, no HTTP).

Usage:
  python scripts/knowledge_cli.py add-node --type module --name mod.a --workspace ws1 --user u1
  python scripts/knowledge_cli.py list-nodes --workspace ws1
  python scripts/knowledge_cli.py backlinks --node-id node:xxx --workspace ws1
  python scripts/knowledge_cli.py import-datagram --datagram-path /artifacts/codebase_datagram.json --workspace ws1 --user u1
  python scripts/knowledge_cli.py stats --workspace ws1
"""

from __future__ import annotations

import argparse
import json
import sys

from domain.knowledge import (
    EDGE_TYPES,
    NODE_TYPES,
    get_knowledge_graph,
)


def cmd_add_node(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    node = kg.add_node(
        node_type=args.type,
        name=args.name,
        workspace_id=args.workspace,
        user_id=args.user,
        label=args.label or args.name,
        tags=args.tags.split(",") if args.tags else [],
    )
    print(json.dumps(node.to_dict(), indent=2))
    return 0


def cmd_add_edge(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    edge = kg.add_edge(
        source_id=args.source,
        target_id=args.target,
        edge_type=args.type,
        workspace_id=args.workspace,
    )
    print(json.dumps(edge.to_dict(), indent=2))
    return 0


def cmd_list_nodes(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    nodes = kg.list_nodes(args.workspace, node_type=args.type, query=args.query)
    print(json.dumps([n.to_dict() for n in nodes], indent=2))
    return 0


def cmd_list_edges(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    edges = kg.list_edges(
        args.workspace,
        edge_type=args.type,
        source_id=args.source,
        target_id=args.target,
    )
    print(json.dumps([e.to_dict() for e in edges], indent=2))
    return 0


def cmd_backlinks(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    nodes = kg.backlinks(args.node_id, workspace_id=args.workspace)
    print(json.dumps([n.to_dict() for n in nodes], indent=2))
    return 0


def cmd_references(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    nodes = kg.references(args.node_id, workspace_id=args.workspace)
    print(json.dumps([n.to_dict() for n in nodes], indent=2))
    return 0


def cmd_import_datagram(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    counts = kg.import_datagram(args.datagram_path, workspace_id=args.workspace, user_id=args.user)
    print(json.dumps({"imported": counts, "workspace_id": args.workspace}, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    kg = get_knowledge_graph()
    print(json.dumps(kg.stats(args.workspace), indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="KnowledgeGraph CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_node = sub.add_parser("add-node", help="Add a node")
    p_node.add_argument("--type", required=True, choices=list(NODE_TYPES))
    p_node.add_argument("--name", required=True)
    p_node.add_argument("--workspace", required=True)
    p_node.add_argument("--user", required=True)
    p_node.add_argument("--label", default="")
    p_node.add_argument("--tags", default="")
    p_node.set_defaults(func=cmd_add_node)

    p_edge = sub.add_parser("add-edge", help="Add an edge")
    p_edge.add_argument("--source", required=True)
    p_edge.add_argument("--target", required=True)
    p_edge.add_argument("--type", required=True, choices=list(EDGE_TYPES))
    p_edge.add_argument("--workspace", required=True)
    p_edge.set_defaults(func=cmd_add_edge)

    p_ln = sub.add_parser("list-nodes", help="List nodes")
    p_ln.add_argument("--workspace", required=True)
    p_ln.add_argument("--type", choices=list(NODE_TYPES))
    p_ln.add_argument("--query", default="")
    p_ln.set_defaults(func=cmd_list_nodes)

    p_le = sub.add_parser("list-edges", help="List edges")
    p_le.add_argument("--workspace", required=True)
    p_le.add_argument("--type", choices=list(EDGE_TYPES))
    p_le.add_argument("--source", default="")
    p_le.add_argument("--target", default="")
    p_le.set_defaults(func=cmd_list_edges)

    p_bl = sub.add_parser("backlinks", help="Who references this node")
    p_bl.add_argument("--node-id", required=True)
    p_bl.add_argument("--workspace")
    p_bl.set_defaults(func=cmd_backlinks)

    p_ref = sub.add_parser("references", help="What this node references")
    p_ref.add_argument("--node-id", required=True)
    p_ref.add_argument("--workspace")
    p_ref.set_defaults(func=cmd_references)

    p_idg = sub.add_parser("import-datagram", help="Import codebase datagram")
    p_idg.add_argument("--datagram-path", required=True)
    p_idg.add_argument("--workspace", required=True)
    p_idg.add_argument("--user", required=True)
    p_idg.set_defaults(func=cmd_import_datagram)

    p_stats = sub.add_parser("stats", help="Workspace stats")
    p_stats.add_argument("--workspace", required=True)
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
