"""
Tests for scripts/knowledge_cli.py — HTTP consumer for the Knowledge Graph API surface.

Mocks ``urllib.request.urlopen`` so no server is needed; each command is
called with an argparse Namespace and the outgoing request (URL, method,
body) is asserted.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

sys_path = Path(__file__).resolve().parents[2] / "scripts"


def _load_cli():
    import importlib.util

    spec = importlib.util.spec_from_file_location("knowledge_cli", sys_path / "knowledge_cli.py")
    mod = importlib.util.module_from_spec(spec)
    import sys as _sys

    _sys.modules["knowledge_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockResponse:
    """Mimics urllib's urlopen return value (context manager + .read())."""

    def __init__(self, body: dict, status: int = 200):
        self._body = json.dumps(body).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


def _namespace(**kw):
    return argparse.Namespace(**kw)


class TestKnowledgeCLI:
    """All knowledge graph CLI commands."""

    @pytest.fixture
    def cli(self):
        return _load_cli()

    @pytest.fixture
    def base(self):
        return "http://localhost:8000"

    # ── add-node ──────────────────────────────────────────────────────

    def test_add_node(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url, req.data))
            return _MockResponse({"data": {"node_id": "node:my_module:abc123"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, type="module", name="my_module", workspace="ws1",
                user="u1", label="My Module", tags="t1,t2",
            )
            code = cli.cmd_add_node(args)
            assert code == 0
        assert len(calls) == 1
        method, url, data = calls[0]
        assert method == "POST"
        assert url == base + "/knowledge-graph/nodes"
        body = json.loads(data)
        assert body["node_type"] == "module"
        assert body["name"] == "my_module"
        assert body["workspace_id"] == "ws1"
        assert body["label"] == "My Module"
        assert body["tags"] == ["t1", "t2"]

    def test_add_node_no_tags(self, cli, base):
        def fake_open(req, *args, **kwargs):
            body = json.loads(req.data)
            # empty tags string -> key not added to body
            assert "tags" not in body
            return _MockResponse({"data": {"node_id": "x"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, type="class", name="MyClass", workspace="ws1",
                user="u1", label="", tags="",
            )
            cli.cmd_add_node(args)

    # ── add-edge ──────────────────────────────────────────────────────

    def test_add_edge(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "POST"
            assert req.full_url == base + "/knowledge-graph/edges"
            return _MockResponse({"data": {"edge_id": "edge:abc123"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, source="node:a", target="node:b", type="imports",
                workspace="ws1", user="u1",
            )
            code = cli.cmd_add_edge(args)
            assert code == 0

    # ── list-nodes ────────────────────────────────────────────────────

    def test_list_nodes(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/knowledge-graph/nodes?workspace_id=ws1&limit=50&offset=0"
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, workspace="ws1", node_type=None, query="",
                limit=50, offset=0,
            )
            code = cli.cmd_list_nodes(args)
            assert code == 0

    def test_list_nodes_with_filters(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert "node_type=module" in req.full_url
            assert "query=foo" in req.full_url
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, workspace="ws1", node_type="module", query="foo",
                limit=10, offset=5,
            )
            cli.cmd_list_nodes(args)

    # ── list-edges ────────────────────────────────────────────────────

    def test_list_edges(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/knowledge-graph/edges?workspace_id=ws1&limit=50&offset=0"
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, workspace="ws1", edge_type=None, source_id=None,
                target_id=None, limit=50, offset=0,
            )
            code = cli.cmd_list_edges(args)
            assert code == 0

    # ── backlinks ─────────────────────────────────────────────────────

    def test_backlinks(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            # urlencode escapes ':' as %3A
            assert req.full_url == base + "/knowledge-graph/backlinks?node_id=node%3Ax"
            return _MockResponse({"data": [], "meta": {"total": 0, "node_id": "node:x"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, node_id="node:x", workspace=None)
            code = cli.cmd_backlinks(args)
            assert code == 0

    def test_backlinks_with_workspace(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert "workspace_id=ws1" in req.full_url
            assert "node_id=node%3Ax" in req.full_url
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, node_id="node:x", workspace="ws1")
            cli.cmd_backlinks(args)

    # ── references ────────────────────────────────────────────────────

    def test_references(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/knowledge-graph/references?node_id=node%3Ax"
            return _MockResponse({"data": [], "meta": {"total": 0, "node_id": "node:x"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, node_id="node:x", workspace=None)
            code = cli.cmd_references(args)
            assert code == 0

    # ── remove-node ───────────────────────────────────────────────────

    def test_remove_node(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "DELETE"
            assert req.full_url == base + "/knowledge-graph/nodes/node:x?workspace_id=ws1"
            return _MockResponse({"data": {"removed": True, "node_id": "node:x"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, node_id="node:x", workspace="ws1")
            code = cli.cmd_remove_node(args)
            assert code == 0

    # ── import-datagram ───────────────────────────────────────────────

    def test_import_datagram(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url, req.data))
            return _MockResponse({"data": {"imported": {"nodes": 0, "edges": 0}}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, datagram_path="/tmp/datagram.json", workspace="ws1", user="u1",
            )
            code = cli.cmd_import_datagram(args)
            assert code == 0
        assert len(calls) == 1
        method, url, data = calls[0]
        assert method == "POST"
        assert url == base + "/knowledge-graph/import-datagram"
        body = json.loads(data)
        assert body["datagram_path"] == "/tmp/datagram.json"
        assert body["workspace_id"] == "ws1"
        assert body["user_id"] == "u1"

    def test_import_datagram_no_user(self, cli, base):
        def fake_open(req, *args, **kwargs):
            body = json.loads(req.data)
            assert "user_id" not in body or body["user_id"] is None
            return _MockResponse({"data": {"imported": {"nodes": 0, "edges": 0}}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, datagram_path="/tmp/datagram.json", workspace="ws1", user="",
            )
            cli.cmd_import_datagram(args)

    # ── stats ─────────────────────────────────────────────────────────

    def test_stats(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/knowledge-graph/stats?workspace_id=ws1"
            return _MockResponse({"data": {"workspace_id": "ws1"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1")
            code = cli.cmd_stats(args)
            assert code == 0

    # ── graph ─────────────────────────────────────────────────────────

    def test_graph(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/knowledge-graph/graph?workspace_id=ws1"
            return _MockResponse({"data": {"nodes": [], "edges": []}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1")
            code = cli.cmd_graph(args)
            assert code == 0
