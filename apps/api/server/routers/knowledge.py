"""Knowledge Graph API — Obsidian-style graph over code entities + user notes.

Endpoints:
  GET    /knowledge/graph              full graph view (nodes + edges) for a workspace
  GET    /knowledge/nodes              list nodes (filterable by type/query)
  GET    /knowledge/edges              list edges (filterable by type/source/target)
  GET    /knowledge/backlinks          nodes that reference a given node
  GET    /knowledge/references         nodes that a given node references
  POST   /knowledge/nodes              add a node
  POST   /knowledge/edges              add an edge
  DELETE /knowledge/nodes/{node_id}    remove a node and its edges
  POST   /knowledge/import-datagram    import codebase datagram into workspace graph
  GET    /knowledge/stats              counts per node/edge type for a workspace
"""

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query

from infrastructure.auth import require_auth_if_enabled
from schemas.common import classify_and_raise, endpoint, raise_error, success_response

from domain.knowledge import (
    EDGE_TYPES,
    KGEdge,
    KGNode,
    NODE_TYPES,
    get_knowledge_graph,
)

logger = logging.getLogger("slo.knowledge.router")

# In-memory graph singleton (persisted per-workspace to JSON)
_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = get_knowledge_graph()
    return _graph


def _user_id(auth_user: dict | None) -> str:
    if not auth_user:
        raise_error("Authentication required", "E_AUTH_MISSING", status_code=401)
    return str(auth_user.get("sub", "") or "")


class KnowledgeRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/knowledge", tags=["knowledge"])
        self._register_routes()

    def _register_routes(self):
        self.router.add_api_route("/graph", self.graph_view, methods=["GET"])
        self.router.add_api_route("/nodes", self.list_nodes, methods=["GET"])
        self.router.add_api_route("/edges", self.list_edges, methods=["GET"])
        self.router.add_api_route("/backlinks", self.backlinks, methods=["GET"])
        self.router.add_api_route("/references", self.references, methods=["GET"])
        self.router.add_api_route("/nodes", self.add_node, methods=["POST"])
        self.router.add_api_route("/edges", self.add_edge, methods=["POST"])
        self.router.add_api_route("/nodes/{node_id}", self.remove_node, methods=["DELETE"])
        self.router.add_api_route("/import-datagram", self.import_datagram, methods=["POST"])
        self.router.add_api_route("/stats", self.stats, methods=["GET"])

    # ── Graph view ────────────────────────────────────────────────────

    @endpoint("knowledge.graph_view")
    async def graph_view(
        self,
        workspace_id: str = Query(..., description="Workspace to view the graph for"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return the full graph view: all nodes and edges for a workspace."""
        try:
            _user_id(auth_user)
            graph = _get_graph()
            return success_response(data=graph.graph_view(workspace_id))
        except Exception as e:
            classify_and_raise(e, source="knowledge.graph_view")

    # ── Nodes ─────────────────────────────────────────────────────────

    @endpoint("knowledge.list_nodes")
    async def list_nodes(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        node_type: str | None = Query(None, description=f"Filter by node type: {', '.join(NODE_TYPES)}"),
        query: str | None = Query(None, description="Substring match on name or label"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            _user_id(auth_user)
            graph = _get_graph()
            nodes = graph.list_nodes(workspace_id, node_type=node_type, query=query)
            return success_response(
                data=[n.to_dict() for n in nodes],
                meta={"total": len(nodes), "workspace_id": workspace_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge.list_nodes")

    @endpoint("knowledge.add_node")
    async def add_node(
        self,
        payload: dict,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Add a node. Body: {node_type, name, workspace_id, user_id?, label?, meta?, tags?}."""
        try:
            user_id = _user_id(auth_user)
            node_type = payload.get("node_type")
            name = payload.get("name")
            workspace_id = payload.get("workspace_id")

            if not node_type:
                raise_error("Missing required field: node_type", "E_VALIDATION", status_code=422, details={"missing": ["node_type"]})
            if not name:
                raise_error("Missing required field: name", "E_VALIDATION", status_code=422, details={"missing": ["name"]})
            if not workspace_id:
                raise_error("Missing required field: workspace_id", "E_VALIDATION", status_code=422, details={"missing": ["workspace_id"]})
            if node_type not in NODE_TYPES:
                raise_error(f"Unknown node type: {node_type}", "E_VALIDATION", status_code=422, details={"node_type": node_type, "valid": list(NODE_TYPES)})

            graph = _get_graph()
            node = graph.add_node(
                node_type=node_type,
                name=name,
                workspace_id=workspace_id,
                user_id=user_id,
                label=payload.get("label"),
                meta=payload.get("meta") or {},
                tags=payload.get("tags") or [],
            )
            return success_response(data=node.to_dict())
        except Exception as e:
            classify_and_raise(e, source="knowledge.add_node")

    @endpoint("knowledge.remove_node")
    async def remove_node(
        self,
        node_id: str,
        workspace_id: str = Query(..., description="Workspace the node belongs to"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id = _user_id(auth_user)
            graph = _get_graph()
            ok = graph.remove_node(node_id, workspace_id)
            if not ok:
                raise_error("Node not found in this workspace", "E_NOT_FOUND", status_code=404)
            return success_response(data={"removed": True, "node_id": node_id})
        except Exception as e:
            classify_and_raise(e, source="knowledge.remove_node")

    # ── Edges ─────────────────────────────────────────────────────────

    @endpoint("knowledge.list_edges")
    async def list_edges(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        edge_type: str | None = Query(None, description=f"Filter by edge type: {', '.join(EDGE_TYPES)}"),
        source_id: str | None = Query(None, description="Filter by source node_id"),
        target_id: str | None = Query(None, description="Filter by target node_id"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            _user_id(auth_user)
            graph = _get_graph()
            edges = graph.list_edges(
                workspace_id, edge_type=edge_type, source_id=source_id, target_id=target_id
            )
            return success_response(
                data=[e.to_dict() for e in edges],
                meta={"total": len(edges), "workspace_id": workspace_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge.list_edges")

    @endpoint("knowledge.add_edge")
    async def add_edge(
        self,
        payload: dict,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Add an edge. Body: {source_id, target_id, edge_type, workspace_id, meta?}."""
        try:
            user_id = _user_id(auth_user)
            source_id = payload.get("source_id")
            target_id = payload.get("target_id")
            edge_type = payload.get("edge_type")
            workspace_id = payload.get("workspace_id")

            if not source_id:
                raise_error("Missing required field: source_id", "E_VALIDATION", status_code=422, details={"missing": ["source_id"]})
            if not target_id:
                raise_error("Missing required field: target_id", "E_VALIDATION", status_code=422, details={"missing": ["target_id"]})
            if not edge_type:
                raise_error("Missing required field: edge_type", "E_VALIDATION", status_code=422, details={"missing": ["edge_type"]})
            if not workspace_id:
                raise_error("Missing required field: workspace_id", "E_VALIDATION", status_code=422, details={"missing": ["workspace_id"]})
            if edge_type not in EDGE_TYPES:
                raise_error(f"Unknown edge type: {edge_type}", "E_VALIDATION", status_code=422, details={"edge_type": edge_type, "valid": list(EDGE_TYPES)})

            graph = _get_graph()
            edge = graph.add_edge(
                source_id=source_id,
                target_id=target_id,
                edge_type=edge_type,
                workspace_id=workspace_id,
                meta=payload.get("meta") or {},
            )
            return success_response(data=edge.to_dict())
        except Exception as e:
            classify_and_raise(e, source="knowledge.add_edge")

    # ── Backlinks / References ────────────────────────────────────────

    @endpoint("knowledge.backlinks")
    async def backlinks(
        self,
        node_id: str = Query(..., description="Node to find backlinks for"),
        workspace_id: str | None = Query(None, description="Workspace scope"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return nodes that reference the given node (who points to this?)."""
        try:
            _user_id(auth_user)
            graph = _get_graph()
            nodes = graph.backlinks(node_id, workspace_id=workspace_id)
            return success_response(
                data=[n.to_dict() for n in nodes],
                meta={"total": len(nodes), "node_id": node_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge.backlinks")

    @endpoint("knowledge.references")
    async def references(
        self,
        node_id: str = Query(..., description="Node to find references for"),
        workspace_id: str | None = Query(None, description="Workspace scope"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return nodes that the given node references (what does this point to?)."""
        try:
            _user_id(auth_user)
            graph = _get_graph()
            nodes = graph.references(node_id, workspace_id=workspace_id)
            return success_response(
                data=[n.to_dict() for n in nodes],
                meta={"total": len(nodes), "node_id": node_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge.references")

    # ── Import datagram ───────────────────────────────────────────────

    @endpoint("knowledge.import_datagram")
    async def import_datagram(
        self,
        payload: dict,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Import a codebase datagram JSON into this workspace's graph.

        Body: {datagram_path, workspace_id, user_id?}
        """
        try:
            user_id = _user_id(auth_user)
            datagram_path = payload.get("datagram_path")
            workspace_id = payload.get("workspace_id")

            if not datagram_path:
                raise_error("Missing required field: datagram_path", "E_VALIDATION", status_code=422, details={"missing": ["datagram_path"]})
            if not workspace_id:
                raise_error("Missing required field: workspace_id", "E_VALIDATION", status_code=422, details={"missing": ["workspace_id"]})

            graph = _get_graph()
            counts = graph.import_datagram(datagram_path, workspace_id=workspace_id, user_id=user_id)
            return success_response(
                data={"imported": counts, "workspace_id": workspace_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge.import_datagram")

    # ── Stats ─────────────────────────────────────────────────────────

    @endpoint("knowledge.stats")
    async def stats(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            _user_id(auth_user)
            graph = _get_graph()
            return success_response(data=graph.stats(workspace_id))
        except Exception as e:
            classify_and_raise(e, source="knowledge.stats")


router = KnowledgeRouter().router
