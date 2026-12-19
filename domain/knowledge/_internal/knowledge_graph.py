"""
Knowledge Graph — Obsidian-style local graph over codebase entities + user notes.

Nodes are addressable entities:
- code modules, classes, functions, endpoints (imported from the codebase datagram)
- user notes (markdown files in a workspace, stored per-workspace JSON)

Edges are directed relationships:
- imports, inheritance, calls, references, backlinks

Every node carries ``user_id`` and ``workspace_id`` so a user's graph is scoped
to their workspace. The graph is a catalog of references — it never moves or
owns source files. Persistence is per-workspace JSON at
``~/.cache/sloughgpt/knowledge-graph/<workspace_id>.json``.

Designed to be queried from the UI as a graph view (nodes + edges) and from
code as backlink lookup ("what references this?").
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.shared import utc_now_iso

logger = logging.getLogger("slo.knowledge.graph")

# ── Paths ──────────────────────────────────────────────────────────────


KNOWLEDGE_GRAPH_ROOT = Path(
    os.environ.get(
        "SLO_KNOWLEDGE_GRAPH_DIR",
        Path.home() / ".cache" / "sloughgpt" / "knowledge-graph",
    )
)

# Node types
NODE_MODULE = "module"
NODE_CLASS = "class"
NODE_FUNCTION = "function"
NODE_ENDPOINT = "endpoint"
NODE_NOTE = "note"

NODE_TYPES = (NODE_MODULE, NODE_CLASS, NODE_FUNCTION, NODE_ENDPOINT, NODE_NOTE)

# Edge types
EDGE_IMPORTS = "imports"
EDGE_EXTENDS = "extends"
EDGE_CALLS = "calls"
EDGE_REFERENCES = "references"
EDGE_BACKLINKS = "backlinks"

EDGE_TYPES = (EDGE_IMPORTS, EDGE_EXTENDS, EDGE_CALLS, EDGE_REFERENCES, EDGE_BACKLINKS)


# ── Records ────────────────────────────────────────────────────────────


@dataclass
class KGNode:
    """One node in the knowledge graph."""

    node_id: str
    node_type: str
    name: str
    workspace_id: str
    user_id: str
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "name": self.name,
            "workspace_id": self.workspace_id,
            "user_id": self.user_id,
            "label": self.label,
            "meta": dict(self.meta),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KGNode:
        return cls(
            node_id=str(data.get("node_id", "")),
            node_type=str(data.get("node_type", "")),
            name=str(data.get("name", "")),
            workspace_id=str(data.get("workspace_id", "")),
            user_id=str(data.get("user_id", "")),
            label=str(data.get("label", "")),
            meta=dict(data.get("meta") or {}),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            tags=list(data.get("tags") or []),
        )


@dataclass
class KGEdge:
    """One directed edge in the knowledge graph."""

    edge_id: str
    source_id: str
    target_id: str
    edge_type: str
    workspace_id: str
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
            "workspace_id": self.workspace_id,
            "meta": dict(self.meta),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KGEdge:
        return cls(
            edge_id=str(data.get("edge_id", "")),
            source_id=str(data.get("source_id", "")),
            target_id=str(data.get("target_id", "")),
            edge_type=str(data.get("edge_type", "")),
            workspace_id=str(data.get("workspace_id", "")),
            meta=dict(data.get("meta") or {}),
            created_at=str(data.get("created_at", "")),
        )


# ── Graph ─────────────────────────────────────────────────────────────


class KnowledgeGraph:
    """Thread-safe per-workspace knowledge graph.

    Nodes and edges are persisted per-workspace as JSON. A node is visible
    in a workspace if it belongs to that workspace.
    """

    def __init__(self, graph_root: Path | None = None) -> None:
        self._root = graph_root or KNOWLEDGE_GRAPH_ROOT
        self._lock = threading.RLock()
        self._nodes: dict[str, KGNode] = {}  # node_id -> node
        self._edges: dict[str, KGEdge] = {}  # edge_id -> edge
        self._root.mkdir(parents=True, exist_ok=True)
        # Batch state
        self._batch_depth = 0
        self._dirty_workspaces: set[str] = set()
        # Load all persisted workspaces on startup
        for ws_file in self._root.glob("*.json"):
            ws_id = ws_file.stem
            self._load_workspace(ws_id)

    # ── internal ──────────────────────────────────────────────────────

    def _ws_path(self, workspace_id: str) -> Path:
        return self._root / f"{workspace_id}.json"

    def _load_workspace(self, workspace_id: str) -> None:
        path = self._ws_path(workspace_id)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            for nd in data.get("nodes", []):
                node = KGNode.from_dict(nd)
                self._nodes[node.node_id] = node
            for ed in data.get("edges", []):
                edge = KGEdge.from_dict(ed)
                self._edges[edge.edge_id] = edge
        except Exception as exc:  # noqa: BLE001 — never crash on corrupt store
            logger.warning("KnowledgeGraph load %s: %s", path, exc)

    def _save_workspace(self, workspace_id: str) -> None:
        path = self._ws_path(workspace_id)
        nodes = [n for n in self._nodes.values() if n.workspace_id == workspace_id]
        edges = [e for e in self._edges.values() if e.workspace_id == workspace_id]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "workspace_id": workspace_id,
                        "nodes": [n.to_dict() for n in nodes],
                        "edges": [e.to_dict() for e in edges],
                    },
                    indent=2,
                )
            )
        except Exception as exc:  # noqa: BLE001 — persistence must never break writes
            logger.debug("KnowledgeGraph save %s: %s", path, exc)

    # ── batch mode ─────────────────────────────────────────────────────

    def _begin_batch(self) -> None:
        """Defer per-operation disk saves until :meth:`_end_batch`."""
        self._batch_depth += 1

    def _end_batch(self) -> None:
        """Flush pending disk saves for all dirty workspaces."""
        self._batch_depth = max(0, self._batch_depth - 1)
        if self._batch_depth == 0:
            for ws_id in self._dirty_workspaces:
                self._save_workspace(ws_id)
            self._dirty_workspaces.clear()

    def _maybe_save(self, workspace_id: str) -> None:
        """Save immediately, or defer to batch end if in batch mode."""
        if self._batch_depth > 0:
            self._dirty_workspaces.add(workspace_id)
        else:
            self._save_workspace(workspace_id)

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}:{uuid.uuid4().hex[:8]}"

    # ── public API ────────────────────────────────────────────────────

    def add_node(
        self,
        node_type: str,
        name: str,
        *,
        workspace_id: str,
        user_id: str,
        label: str | None = None,
        meta: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> KGNode:
        """Add or update a node. Returns the node (existing node_id reused if name+type+ws match)."""
        if node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {node_type!r}")

        # Reuse existing node with same type+name+workspace
        for node in self._nodes.values():
            if (
                node.workspace_id == workspace_id
                and node.node_type == node_type
                and node.name == name
            ):
                if meta:
                    node.meta.update(meta)
                if tags:
                    node.tags = sorted(set(node.tags + tags))
                node.updated_at = utc_now_iso()
                self._maybe_save(workspace_id)
                return node

        node = KGNode(
            node_id=self._new_id("node"),
            node_type=node_type,
            name=name,
            workspace_id=workspace_id,
            user_id=user_id,
            label=label or name,
            meta=dict(meta or {}),
            tags=list(tags or []),
        )
        with self._lock:
            self._nodes[node.node_id] = node
            self._maybe_save(workspace_id)
        logger.info(
            "KnowledgeGraph: added %s node '%s' in workspace %s", node_type, name, workspace_id
        )
        return node

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        *,
        workspace_id: str,
        meta: dict[str, Any] | None = None,
    ) -> KGEdge:
        """Add a directed edge between two nodes."""
        if edge_type not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type: {edge_type!r}")
        if source_id not in self._nodes:
            raise ValueError(f"Source node not found: {source_id}")
        if target_id not in self._nodes:
            raise ValueError(f"Target node not found: {target_id}")

        # Reuse existing edge if identical
        for edge in self._edges.values():
            if (
                edge.workspace_id == workspace_id
                and edge.source_id == source_id
                and edge.target_id == target_id
                and edge.edge_type == edge_type
            ):
                if meta:
                    edge.meta.update(meta)
                self._maybe_save(workspace_id)
                return edge

        edge = KGEdge(
            edge_id=self._new_id("edge"),
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            workspace_id=workspace_id,
            meta=dict(meta or {}),
        )
        with self._lock:
            self._edges[edge.edge_id] = edge
            self._maybe_save(workspace_id)
        return edge

    def try_add_node(
        self,
        node_type: str,
        name: str,
        *,
        workspace_id: str,
        user_id: str,
        label: str | None = None,
        meta: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> KGNode | None:
        """Best-effort add_node. Never raises."""
        try:
            return self.add_node(
                node_type=node_type,
                name=name,
                workspace_id=workspace_id,
                user_id=user_id,
                label=label,
                meta=meta,
                tags=tags,
            )
        except Exception as exc:  # noqa: BLE001 — node add must never break write paths
            logger.debug("KnowledgeGraph node add skipped (%s %s): %s", node_type, name, exc)
            return None

    def try_add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        *,
        workspace_id: str,
        meta: dict[str, Any] | None = None,
    ) -> KGEdge | None:
        """Best-effort add_edge. Never raises."""
        try:
            return self.add_edge(
                source_id=source_id,
                target_id=target_id,
                edge_type=edge_type,
                workspace_id=workspace_id,
                meta=meta,
            )
        except Exception as exc:  # noqa: BLE001 — edge add must never break write paths
            logger.debug(
                "KnowledgeGraph edge add skipped (%s -> %s): %s", source_id, target_id, exc
            )
            return None

    def get_node(self, node_id: str, workspace_id: str | None = None) -> KGNode | None:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return None
            if workspace_id is not None and node.workspace_id != workspace_id:
                return None
            return node

    def list_nodes(
        self,
        workspace_id: str,
        *,
        node_type: str | None = None,
        query: str | None = None,
    ) -> list[KGNode]:
        """List nodes visible in a workspace."""
        with self._lock:
            out: list[KGNode] = []
            for node in self._nodes.values():
                if node.workspace_id != workspace_id:
                    continue
                if node_type is not None and node.node_type != node_type:
                    continue
                if query:
                    q = query.lower()
                    if q not in node.name.lower() and q not in node.label.lower():
                        continue
                out.append(node)
            out.sort(key=lambda n: n.updated_at, reverse=True)
            return out

    def list_edges(
        self,
        workspace_id: str,
        *,
        edge_type: str | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
    ) -> list[KGEdge]:
        """List edges visible in a workspace."""
        with self._lock:
            out: list[KGEdge] = []
            for edge in self._edges.values():
                if edge.workspace_id != workspace_id:
                    continue
                if edge_type is not None and edge.edge_type != edge_type:
                    continue
                if source_id is not None and edge.source_id != source_id:
                    continue
                if target_id is not None and edge.target_id != target_id:
                    continue
                out.append(edge)
            return out

    def backlinks(self, node_id: str, workspace_id: str | None = None) -> list[KGNode]:
        """Return nodes that point to ``node_id`` (who references this?)."""
        targets: list[KGNode] = []
        with self._lock:
            for edge in self._edges.values():
                if edge.target_id == node_id:
                    if workspace_id is not None and edge.workspace_id != workspace_id:
                        continue
                    src = self._nodes.get(edge.source_id)
                    if src is not None:
                        targets.append(src)
        return targets

    def references(self, node_id: str, workspace_id: str | None = None) -> list[KGNode]:
        """Return nodes that ``node_id`` points to (what does this reference?)."""
        targets: list[KGNode] = []
        with self._lock:
            for edge in self._edges.values():
                if edge.source_id == node_id:
                    if workspace_id is not None and edge.workspace_id != workspace_id:
                        continue
                    tgt = self._nodes.get(edge.target_id)
                    if tgt is not None:
                        targets.append(tgt)
        return targets

    def remove_node(self, node_id: str, workspace_id: str) -> bool:
        """Remove a node and all edges touching it."""
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None or node.workspace_id != workspace_id:
                return False
            # Remove edges touching this node
            to_remove = [
                eid
                for eid, e in self._edges.items()
                if e.source_id == node_id or e.target_id == node_id
            ]
            for eid in to_remove:
                del self._edges[eid]
            del self._nodes[node_id]
            self._maybe_save(workspace_id)
            return True

    def stats(self, workspace_id: str) -> dict[str, Any]:
        """Counts per node type and edge type for a workspace."""
        nodes = self.list_nodes(workspace_id)
        edges = self.list_edges(workspace_id)
        by_node_type: dict[str, int] = {}
        for n in nodes:
            by_node_type[n.node_type] = by_node_type.get(n.node_type, 0) + 1
        by_edge_type: dict[str, int] = {}
        for e in edges:
            by_edge_type[e.edge_type] = by_edge_type.get(e.edge_type, 0) + 1
        return {
            "workspace_id": workspace_id,
            "nodes": len(nodes),
            "edges": len(edges),
            "by_node_type": by_node_type,
            "by_edge_type": by_edge_type,
        }

    def graph_view(self, workspace_id: str) -> dict[str, Any]:
        """Return full graph view for a workspace: {nodes, edges} as dicts."""
        return {
            "workspace_id": workspace_id,
            "nodes": [n.to_dict() for n in self.list_nodes(workspace_id)],
            "edges": [e.to_dict() for e in self.list_edges(workspace_id)],
        }

    # ── import from codebase datagram ─────────────────────────────────

    def import_datagram(
        self,
        datagram_path: str | Path,
        *,
        workspace_id: str,
        user_id: str,
    ) -> dict[str, int]:
        """Import a codebase datagram JSON into this workspace's graph.

        Each Python module, class, function, and @endpoint becomes a node;
        imports become edges. Returns counts per node type.
        """
        path = Path(datagram_path)
        if not path.exists():
            raise FileNotFoundError(f"Datagram not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8"))
        py_modules = data.get("python", {})

        self._begin_batch()
        try:
            counts: dict[str, int] = {"module": 0, "class": 0, "function": 0, "endpoint": 0, "edge": 0}
            node_id_by_key: dict[str, str] = {}  # "module:path" or "class:mod.Name" -> node_id

            for mod_name, mod_record in py_modules.items():
                mod_file = mod_record.get("file", "")
                mod_node = self.add_node(
                    NODE_MODULE,
                    mod_name,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    label=mod_name,
                    meta={"file": mod_file, "kind": "python_module"},
                )
                node_id_by_key[f"module:{mod_name}"] = mod_node.node_id
                counts["module"] += 1

                # Classes
                for cls in mod_record.get("classes", []):
                    cls_node = self.add_node(
                        NODE_CLASS,
                        cls["name"],
                        workspace_id=workspace_id,
                        user_id=user_id,
                        label=cls["name"],
                        meta={
                            "module": mod_name,
                            "bases": cls.get("bases", []),
                            "decorators": cls.get("decorators", []),
                        },
                    )
                    node_id_by_key[f"class:{mod_name}.{cls['name']}"] = cls_node.node_id
                    counts["class"] += 1
                    # extends edges
                    for base in cls.get("bases", []):
                        base_key = f"class:{mod_name}.{base}"
                        if base_key in node_id_by_key:
                            self.add_edge(
                                cls_node.node_id,
                                node_id_by_key[base_key],
                                EDGE_EXTENDS,
                                workspace_id=workspace_id,
                                meta={"from": "datagram_inheritance"},
                            )
                            counts["edge"] += 1

                # Functions (top-level)
                for fn in mod_record.get("functions", []):
                    fn_node = self.add_node(
                        NODE_FUNCTION,
                        fn["name"],
                        workspace_id=workspace_id,
                        user_id=user_id,
                        label=fn["name"],
                        meta={
                            "module": mod_name,
                            "args": fn.get("args", []),
                            "decorators": fn.get("decorators", []),
                            "async": fn.get("async", False),
                        },
                    )
                    node_id_by_key[f"function:{mod_name}.{fn['name']}"] = fn_node.node_id
                    counts["function"] += 1

                # Endpoints (@endpoint decorators on class methods)
                for ep in mod_record.get("endpoints", []):
                    ep_node = self.add_node(
                        NODE_ENDPOINT,
                        ep["method"],
                        workspace_id=workspace_id,
                        user_id=user_id,
                        label=ep["method"],
                        meta={
                            "class": ep.get("class"),
                            "module": mod_name,
                            "source": ep.get("source", ""),
                        },
                    )
                    node_id_by_key[f"endpoint:{mod_name}.{ep['method']}"] = ep_node.node_id
                    counts["endpoint"] += 1
                    # Edge from class to endpoint
                    cls_key = f"class:{mod_name}.{ep.get('class', '')}"
                    if cls_key in node_id_by_key:
                        self.add_edge(
                            node_id_by_key[cls_key],
                            ep_node.node_id,
                            EDGE_REFERENCES,
                            workspace_id=workspace_id,
                            meta={"from": "datagram_endpoint"},
                        )
                        counts["edge"] += 1

                # Import edges: module -> imported modules
                for imp in mod_record.get("imports", []):
                    imp_module = imp.get("module", "")
                    imp_key = f"module:{imp_module}"
                    if imp_key in node_id_by_key:
                        self.add_edge(
                            mod_node.node_id,
                            node_id_by_key[imp_key],
                            EDGE_IMPORTS,
                            workspace_id=workspace_id,
                            meta={"names": imp.get("names", [])},
                        )
                        counts["edge"] += 1

            return counts
        finally:
            self._end_batch()


# ── Module-level singleton ─────────────────────────────────────────────

_graph: KnowledgeGraph | None = None
_graph_lock = threading.Lock()


def get_knowledge_graph(graph_root: Path | None = None) -> KnowledgeGraph:
    """Get (or create) the singleton KnowledgeGraph."""
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = KnowledgeGraph(graph_root)
    return _graph


def reset_knowledge_graph() -> None:
    """Reset the singleton and clear persisted workspace files (for testing)."""
    global _graph
    with _graph_lock:
        # Clear persisted workspace JSON files regardless of singleton state
        for ws_file in KNOWLEDGE_GRAPH_ROOT.glob("*.json"):
            ws_file.unlink(missing_ok=True)
        if _graph is not None:
            _graph._nodes.clear()
            _graph._edges.clear()
        _graph = None
