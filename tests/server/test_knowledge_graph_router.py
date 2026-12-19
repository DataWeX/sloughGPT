"""
Tests for the Knowledge Graph router — Obsidian-style graph over code
entities and user notes (GET/POST/DELETE /knowledge-graph/*).

The KnowledgeRouter delegates to a module-level KnowledgeGraph singleton;
each test resets it and points it at a temp directory so persisted state
never leaks between tests.

Note: query-parameter Pydantic models are bound as request bodies by this
FastAPI version, so GET endpoints that take a query model receive their
fields as a JSON body. Primitive query params use ``params=``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from infrastructure.exception_handlers import register_all_handlers
from infrastructure.auth import require_auth_if_enabled
from apps.api.server.routers.knowledge import router

from domain.knowledge._internal.knowledge_graph import (
    KnowledgeGraph,
    reset_knowledge_graph,
)


@pytest.fixture
def tmp_graph_root(tmp_path: Path) -> Path:
    root = tmp_path / "knowledge-graph"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def app(tmp_graph_root: Path) -> FastAPI:
    _app = FastAPI()
    register_all_handlers(_app)

    async def no_auth():
        return {"sub": "anonymous"}

    _app.dependency_overrides[require_auth_if_enabled] = no_auth

    _patch = patch(
        "apps.api.server.routers.knowledge.get_knowledge_graph",
        side_effect=lambda: KnowledgeGraph(tmp_graph_root),
    )
    _patch.start()
    _app.include_router(router)
    yield _app
    _patch.stop()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _reset_graph():
    reset_knowledge_graph()
    # Also clear the knowledge router's cached graph so state doesn't leak
    # between tests (each test gets a fresh tmp_graph_root).
    import apps.api.server.routers.knowledge as kg_mod
    kg_mod._graph = None
    yield
    reset_knowledge_graph()
    kg_mod._graph = None


WS = "ws-test"
USER = "anonymous"


def get_json(client: TestClient, path: str, **query):
    """GET with Pydantic query-model fields sent as JSON body."""
    return client.request("GET", path, json=query)


class TestGraphView:
    """GET /knowledge-graph/graph"""

    def test_returns_empty_graph_initially(self, client: TestClient):
        resp = client.get("/knowledge-graph/graph", params={"workspace_id": WS})
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["nodes"] == []
        assert body["data"]["edges"] == []


class TestNodes:
    """GET/POST /knowledge-graph/nodes"""

    def test_list_empty_initially(self, client: TestClient):
        resp = get_json(client, "/knowledge-graph/nodes", workspace_id=WS)
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == []
        assert body["meta"]["total"] == 0

    def test_add_and_list_node(self, client: TestClient):
        resp = client.post(
            "/knowledge-graph/nodes",
            json={
                "node_type": "module",
                "name": "my_module",
                "workspace_id": WS,
                "label": "My Module",
            },
        )
        assert resp.status_code == 200
        node = resp.json()["data"]
        assert node["node_type"] == "module"
        assert node["name"] == "my_module"
        assert node["label"] == "My Module"
        assert node["workspace_id"] == WS
        node_id = node["node_id"]

        list_resp = get_json(client, "/knowledge-graph/nodes", workspace_id=WS)
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["meta"]["total"] == 1
        assert body["data"][0]["node_id"] == node_id

    def test_filter_by_node_type(self, client: TestClient):
        client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "class", "name": "MyClass", "workspace_id": WS},
        )
        client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "function", "name": "my_func", "workspace_id": WS},
        )
        resp = get_json(client, "/knowledge-graph/nodes", workspace_id=WS, node_type="class")
        assert resp.status_code == 200
        body = resp.json()
        assert body["meta"]["total"] == 1
        assert body["data"][0]["node_type"] == "class"

    def test_rejects_unknown_node_type(self, client: TestClient):
        resp = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "not-a-type", "name": "x", "workspace_id": WS},
        )
        assert resp.status_code == 422


class TestRemoveNode:
    """DELETE /knowledge-graph/nodes/{node_id}"""

    def test_removes_node(self, client: TestClient):
        add = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "note", "name": "temp", "workspace_id": WS},
        )
        node_id = add.json()["data"]["node_id"]

        resp = client.delete(
            f"/knowledge-graph/nodes/{node_id}",
            params={"workspace_id": WS},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["removed"] is True

        list_resp = get_json(client, "/knowledge-graph/nodes", workspace_id=WS)
        assert list_resp.json()["meta"]["total"] == 0

    def test_404_when_not_found(self, client: TestClient):
        resp = client.delete(
            "/knowledge-graph/nodes/nope-node",
            params={"workspace_id": WS},
        )
        assert resp.status_code == 404


class TestEdges:
    """GET/POST /knowledge-graph/edges"""

    def test_list_empty_initially(self, client: TestClient):
        resp = get_json(client, "/knowledge-graph/edges", workspace_id=WS)
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == []
        assert body["meta"]["total"] == 0

    def test_add_and_list_edge(self, client: TestClient):
        n1 = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "module", "name": "mod_a", "workspace_id": WS},
        ).json()["data"]
        n2 = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "module", "name": "mod_b", "workspace_id": WS},
        ).json()["data"]

        resp = client.post(
            "/knowledge-graph/edges",
            json={
                "source_id": n1["node_id"],
                "target_id": n2["node_id"],
                "edge_type": "imports",
                "workspace_id": WS,
            },
        )
        assert resp.status_code == 200
        edge = resp.json()["data"]
        assert edge["source_id"] == n1["node_id"]
        assert edge["target_id"] == n2["node_id"]
        assert edge["edge_type"] == "imports"
        assert edge["workspace_id"] == WS

        list_resp = get_json(client, "/knowledge-graph/edges", workspace_id=WS)
        assert list_resp.json()["meta"]["total"] == 1

    def test_rejects_unknown_edge_type(self, client: TestClient):
        resp = client.post(
            "/knowledge-graph/edges",
            json={
                "source_id": "a",
                "target_id": "b",
                "edge_type": "not-a-type",
                "workspace_id": WS,
            },
        )
        assert resp.status_code == 422


class TestBacklinksAndReferences:
    """GET /knowledge-graph/backlinks, GET /knowledge-graph/references"""

    def test_backlinks_and_references(self, client: TestClient):
        n1 = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "module", "name": "mod_a", "workspace_id": WS},
        ).json()["data"]
        n2 = client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "module", "name": "mod_b", "workspace_id": WS},
        ).json()["data"]

        client.post(
            "/knowledge-graph/edges",
            json={
                "source_id": n1["node_id"],
                "target_id": n2["node_id"],
                "edge_type": "imports",
                "workspace_id": WS,
            },
        )

        # mod_b is backlinked by mod_a (who points to mod_b)
        bl = client.get(
            "/knowledge-graph/backlinks",
            params={"node_id": n2["node_id"], "workspace_id": WS},
        )
        assert bl.status_code == 200
        assert bl.json()["data"][0]["node_id"] == n1["node_id"]

        # mod_a references mod_b (what mod_a points to)
        ref = client.get(
            "/knowledge-graph/references",
            params={"node_id": n1["node_id"], "workspace_id": WS},
        )
        assert ref.status_code == 200
        assert ref.json()["data"][0]["node_id"] == n2["node_id"]


class TestImportDatagram:
    """POST /knowledge-graph/import-datagram"""

    def test_import_nonexistent_file_returns_404(self, client: TestClient):
        resp = client.post(
            "/knowledge-graph/import-datagram",
            json={"datagram_path": "/tmp/does-not-exist.json", "workspace_id": WS},
        )
        assert resp.status_code == 404


class TestStats:
    """GET /knowledge-graph/stats"""

    def test_returns_counts(self, client: TestClient):
        client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "module", "name": "mod_a", "workspace_id": WS},
        )
        client.post(
            "/knowledge-graph/nodes",
            json={"node_type": "class", "name": "MyClass", "workspace_id": WS},
        )
        resp = client.get("/knowledge-graph/stats", params={"workspace_id": WS})
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"]["workspace_id"] == WS
        # stats returns counts per node/edge type
        assert "nodes" in body["data"] or "by_type" in body["data"] or "total" in body["data"]
