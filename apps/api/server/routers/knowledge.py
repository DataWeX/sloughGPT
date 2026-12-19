"""Knowledge Graph API — Obsidian-style graph over code entities + user notes.

Routes:
  GET    /knowledge-graph/graph              full graph view (nodes + edges) for a workspace
  GET    /knowledge-graph/nodes              list nodes (filterable by type/query)
  GET    /knowledge-graph/edges              list edges (filterable by type/source/target)
  GET    /knowledge-graph/backlinks          nodes that reference a given node
  GET    /knowledge-graph/references         nodes that a given node references
  POST   /knowledge-graph/nodes              add a node
  POST   /knowledge-graph/edges              add an edge
  DELETE /knowledge-graph/nodes/{node_id}    remove a node and its edges
  POST   /knowledge-graph/import-datagram    import codebase datagram into workspace graph
  GET    /knowledge-graph/stats              counts per node/edge type for a workspace
"""

import logging

from fastapi import APIRouter, Depends, Query
from infrastructure.auth import require_auth_if_enabled
from pydantic import BaseModel, Field, field_validator
from schemas.common import classify_and_raise, endpoint, raise_error, success_response

from domain.knowledge import (
    EDGE_TYPES,
    NODE_TYPES,
    get_knowledge_graph,
)

from ._shared import user_id_from_auth

logger = logging.getLogger("slo.knowledge.router")

_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = get_knowledge_graph()
    return _graph


# ── Request / response models ──────────────────────────────────────────


class AddNodeRequest(BaseModel):
    node_type: str = Field(..., description=f"Node type: {', '.join(NODE_TYPES)}")
    name: str = Field(..., min_length=1, max_length=255, description="Node name")
    workspace_id: str = Field(..., min_length=1, description="Workspace ID")
    label: str | None = Field(None, max_length=255, description="Display label")
    meta: dict = Field(default_factory=dict, description="Arbitrary metadata")
    tags: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("node_type")
    @classmethod
    def _validate_node_type(cls, v: str) -> str:
        if v not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {v}")
        return v


class RemoveNodeRequest(BaseModel):
    node_id: str = Field(..., min_length=1)
    workspace_id: str = Field(..., min_length=1)


class AddEdgeRequest(BaseModel):
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    edge_type: str = Field(..., description=f"Edge type: {', '.join(EDGE_TYPES)}")
    workspace_id: str = Field(..., min_length=1)
    meta: dict = Field(default_factory=dict)

    @field_validator("edge_type")
    @classmethod
    def _validate_edge_type(cls, v: str) -> str:
        if v not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type: {v}")
        return v


class ListNodesQuery(BaseModel):
    workspace_id: str = Field(..., min_length=1)
    node_type: str | None = Field(None, description=f"Filter by node type: {', '.join(NODE_TYPES)}")
    query: str | None = Field(None, description="Substring match on name or label")
    limit: int = Field(50, ge=1, le=500, description="Max records to return")
    offset: int = Field(0, ge=0, description="Records to skip")

    @field_validator("node_type")
    @classmethod
    def _validate_node_type(cls, v: str | None) -> str | None:
        if v is not None and v not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {v}")
        return v


class ListEdgesQuery(BaseModel):
    workspace_id: str = Field(..., min_length=1)
    edge_type: str | None = Field(None, description=f"Filter by edge type: {', '.join(EDGE_TYPES)}")
    source_id: str | None = Field(None, description="Filter by source node_id")
    target_id: str | None = Field(None, description="Filter by target node_id")
    limit: int = Field(50, ge=1, le=500, description="Max records to return")
    offset: int = Field(0, ge=0, description="Records to skip")

    @field_validator("edge_type")
    @classmethod
    def _validate_edge_type(cls, v: str | None) -> str | None:
        if v is not None and v not in EDGE_TYPES:
            raise ValueError(f"Unknown edge type: {v}")
        return v


class ImportDatagramRequest(BaseModel):
    datagram_path: str = Field(..., min_length=1, description="Path to datagram JSON")
    workspace_id: str = Field(..., min_length=1, description="Workspace ID")
    user_id: str | None = Field(None, min_length=1, description="User ID")


class KnowledgeRouter:
    def __init__(self):
        self.router = APIRouter(prefix="/knowledge-graph", tags=["knowledge-graph"])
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

    @endpoint("knowledge_graph.graph_view")
    async def graph_view(
        self,
        workspace_id: str = Query(..., description="Workspace to view the graph for"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return the full graph view: all nodes and edges for a workspace."""
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            return success_response(data=graph.graph_view(workspace_id))
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.graph_view")

    # ── Nodes ─────────────────────────────────────────────────────────

    @endpoint("knowledge_graph.list_nodes")
    async def list_nodes(
        self,
        params: ListNodesQuery,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            nodes = graph.list_nodes(
                params.workspace_id, node_type=params.node_type, query=params.query
            )
            # Pagination
            total = len(nodes)
            page = nodes[params.offset : params.offset + params.limit]
            return success_response(
                data=[n.to_dict() for n in page],
                meta={
                    "total": total,
                    "returned": len(page),
                    "offset": params.offset,
                    "limit": params.limit,
                    "workspace_id": params.workspace_id,
                },
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.list_nodes")

    @endpoint("knowledge_graph.add_node")
    async def add_node(
        self,
        body: AddNodeRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Add a node."""
        try:
            user_id = user_id_from_auth(auth_user)

            graph = _get_graph()
            node = graph.add_node(
                node_type=body.node_type,
                name=body.name,
                workspace_id=body.workspace_id,
                user_id=user_id,
                label=body.label,
                meta=body.meta,
                tags=body.tags,
            )
            return success_response(data=node.to_dict())
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.add_node")

    @endpoint("knowledge_graph.remove_node")
    async def remove_node(
        self,
        node_id: str,
        workspace_id: str = Query(..., description="Workspace the node belongs to"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            ok = graph.remove_node(node_id, workspace_id)
            if not ok:
                raise_error("Node not found in this workspace", "E_NOT_FOUND", status_code=404)
            return success_response(data={"removed": True, "node_id": node_id})
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.remove_node")

    # ── Edges ─────────────────────────────────────────────────────────

    @endpoint("knowledge_graph.list_edges")
    async def list_edges(
        self,
        params: ListEdgesQuery,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            edges = graph.list_edges(
                params.workspace_id,
                edge_type=params.edge_type,
                source_id=params.source_id,
                target_id=params.target_id,
            )
            # Pagination
            total = len(edges)
            page = edges[params.offset : params.offset + params.limit]
            return success_response(
                data=[e.to_dict() for e in page],
                meta={
                    "total": total,
                    "returned": len(page),
                    "offset": params.offset,
                    "limit": params.limit,
                    "workspace_id": params.workspace_id,
                },
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.list_edges")

    @endpoint("knowledge_graph.add_edge")
    async def add_edge(
        self,
        body: AddEdgeRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Add an edge."""
        try:
            user_id_from_auth(auth_user)

            graph = _get_graph()
            edge = graph.add_edge(
                source_id=body.source_id,
                target_id=body.target_id,
                edge_type=body.edge_type,
                workspace_id=body.workspace_id,
                meta=body.meta,
            )
            return success_response(data=edge.to_dict())
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.add_edge")

    # ── Backlinks / References ────────────────────────────────────────

    @endpoint("knowledge_graph.backlinks")
    async def backlinks(
        self,
        node_id: str = Query(..., description="Node to find backlinks for"),
        workspace_id: str | None = Query(None, description="Workspace scope"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return nodes that reference the given node (who points to this?)."""
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            nodes = graph.backlinks(node_id, workspace_id=workspace_id)
            return success_response(
                data=[n.to_dict() for n in nodes],
                meta={"total": len(nodes), "node_id": node_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.backlinks")

    @endpoint("knowledge_graph.references")
    async def references(
        self,
        node_id: str = Query(..., description="Node to find references for"),
        workspace_id: str | None = Query(None, description="Workspace scope"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Return nodes that the given node references (what does this point to?)."""
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            nodes = graph.references(node_id, workspace_id=workspace_id)
            return success_response(
                data=[n.to_dict() for n in nodes],
                meta={"total": len(nodes), "node_id": node_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.references")

    # ── Import datagram ───────────────────────────────────────────────

    @endpoint("knowledge_graph.import_datagram")
    async def import_datagram(
        self,
        body: ImportDatagramRequest,
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        """Import a codebase datagram JSON into this workspace's graph."""
        try:
            user_id = user_id_from_auth(auth_user)

            graph = _get_graph()
            counts = graph.import_datagram(
                body.datagram_path,
                workspace_id=body.workspace_id,
                user_id=body.user_id or user_id,
            )
            return success_response(
                data={"imported": counts, "workspace_id": body.workspace_id},
            )
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.import_datagram")

    # ── Stats ─────────────────────────────────────────────────────────

    @endpoint("knowledge_graph.stats")
    async def stats(
        self,
        workspace_id: str = Query(..., description="Workspace"),
        auth_user: dict = Depends(require_auth_if_enabled),
    ) -> dict:
        try:
            user_id_from_auth(auth_user)
            graph = _get_graph()
            return success_response(data=graph.stats(workspace_id))
        except Exception as e:
            classify_and_raise(e, source="knowledge_graph.stats")


router = KnowledgeRouter().router
