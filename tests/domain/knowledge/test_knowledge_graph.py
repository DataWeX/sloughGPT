"""Unit tests for KnowledgeGraph — Obsidian-style graph over code entities."""

from __future__ import annotations

import pytest

from domain.knowledge._internal.knowledge_graph import (
    EDGE_TYPES,
    NODE_TYPES,
    KGEdge,
    KGNode,
    KnowledgeGraph,
    reset_knowledge_graph,
)


def test_node_roundtrip() -> None:
    node = KGNode(
        node_id="node:abc",
        node_type="module",
        name="mod.x",
        workspace_id="ws1",
        user_id="u1",
        label="Module X",
        meta={"file": "mod/x.py"},
        tags=["tag1"],
    )
    d = node.to_dict()
    assert d["node_id"] == "node:abc"
    assert d["node_type"] == "module"
    assert d["tags"] == ["tag1"]
    assert d["meta"] == {"file": "mod/x.py"}

    node2 = KGNode.from_dict(d)
    assert node2 == node


def test_edge_roundtrip() -> None:
    edge = KGEdge(
        edge_id="edge:123",
        source_id="node:a",
        target_id="node:b",
        edge_type="references",
        workspace_id="ws1",
        meta={"from": "test"},
    )
    d = edge.to_dict()
    assert d["edge_id"] == "edge:123"
    assert d["source_id"] == "node:a"
    assert d["target_id"] == "node:b"
    assert d["edge_type"] == "references"
    assert d["meta"] == {"from": "test"}

    edge2 = KGEdge.from_dict(d)
    assert edge2 == edge


def test_node_types_and_edge_types() -> None:
    assert "module" in NODE_TYPES
    assert "class" in NODE_TYPES
    assert "function" in NODE_TYPES
    assert "endpoint" in NODE_TYPES
    assert "note" in NODE_TYPES

    assert "imports" in EDGE_TYPES
    assert "extends" in EDGE_TYPES
    assert "calls" in EDGE_TYPES
    assert "references" in EDGE_TYPES
    assert "backlinks" in EDGE_TYPES


def test_add_node_reuse_same_name() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.x", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("module", "mod.x", workspace_id="ws1", user_id="u1")

    # Same node_id reused
    assert n1.node_id == n2.node_id

    # Only one node in workspace
    nodes = kg.list_nodes("ws1")
    assert len(nodes) == 1


def test_add_node_different_workspace_is_separate() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.x", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("module", "mod.x", workspace_id="ws2", user_id="u1")

    assert n1.node_id != n2.node_id

    ws1_nodes = kg.list_nodes("ws1")
    ws2_nodes = kg.list_nodes("ws2")
    assert len(ws1_nodes) == 1
    assert len(ws2_nodes) == 1


def test_add_edge_and_backlinks() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.a", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("class", "ClsB", workspace_id="ws1", user_id="u1")
    e = kg.add_edge(n1.node_id, n2.node_id, "references", workspace_id="ws1")

    assert e.source_id == n1.node_id
    assert e.target_id == n2.node_id
    assert e.edge_type == "references"

    refs = kg.references(n1.node_id, workspace_id="ws1")
    assert len(refs) == 1
    assert refs[0].name == "ClsB"

    backs = kg.backlinks(n2.node_id, workspace_id="ws1")
    assert len(backs) == 1
    assert backs[0].name == "mod.a"


def test_add_edge_unknown_type_raises() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.a", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("module", "mod.b", workspace_id="ws1", user_id="u1")

    with pytest.raises(ValueError):
        kg.add_edge(n1.node_id, n2.node_id, "bogus", workspace_id="ws1")


def test_add_edge_missing_node_raises() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    with pytest.raises(ValueError):
        kg.add_edge("nonexistent", "also-missing", "references", workspace_id="ws1")


def test_remove_node_and_edges() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.a", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("class", "ClsB", workspace_id="ws1", user_id="u1")
    kg.add_edge(n1.node_id, n2.node_id, "references", workspace_id="ws1")

    ok = kg.remove_node(n1.node_id, "ws1")
    assert ok is True

    assert kg.get_node(n1.node_id, workspace_id="ws1") is None

    # Edge touching removed node should be gone
    edges = kg.list_edges("ws1")
    assert len(edges) == 0


def test_try_add_never_raises() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    # Invalid node type -> None
    result = kg.try_add_node("bogus", "x", workspace_id="ws1", user_id="u1")
    assert result is None

    # Missing target node -> None
    result = kg.try_add_edge("nope", "target", "references", workspace_id="ws1")
    assert result is None

    # Valid -> edge
    n1 = kg.add_node("module", "mod.a", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("module", "mod.b", workspace_id="ws1", user_id="u1")
    result = kg.try_add_edge(n1.node_id, n2.node_id, "references", workspace_id="ws1")
    assert result is not None


def test_stats_and_graph_view() -> None:
    reset_knowledge_graph()
    kg = KnowledgeGraph()

    n1 = kg.add_node("module", "mod.a", workspace_id="ws1", user_id="u1")
    n2 = kg.add_node("class", "ClsB", workspace_id="ws1", user_id="u1")
    kg.add_edge(n1.node_id, n2.node_id, "references", workspace_id="ws1")

    stats = kg.stats("ws1")
    assert stats["workspace_id"] == "ws1"
    assert stats["nodes"] == 2
    assert stats["edges"] == 1
    assert stats["by_node_type"]["module"] == 1
    assert stats["by_node_type"]["class"] == 1
    assert stats["by_edge_type"]["references"] == 1

    gv = kg.graph_view("ws1")
    assert gv["workspace_id"] == "ws1"
    assert len(gv["nodes"]) == 2
    assert len(gv["edges"]) == 1


def test_persistence_loads_on_restart() -> None:
    reset_knowledge_graph()
    kg1 = KnowledgeGraph()

    n1 = kg1.add_node("module", "mod.persist", workspace_id="ws1", user_id="u1", label="Persist")

    # New instance loads from disk
    kg2 = KnowledgeGraph()
    got = kg2.get_node(n1.node_id, workspace_id="ws1")
    assert got is not None
    assert got.name == "mod.persist"
    assert got.label == "Persist"
