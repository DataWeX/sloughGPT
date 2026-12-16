"""Planner routes — descriptor projections over grib's journal PlannerStore.

Card 20261113_064113 (API half): the planner capability crosses the server as
projected routes, not a :8787 relay. These tests bind a temporary journal store
so they never touch the canonical ``~/.config/kanban`` state.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_server_dir = str(_REPO / "apps" / "api" / "server")
if _server_dir not in sys.path:
    sys.path.insert(0, _server_dir)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from grib.store import PlannerStore  # noqa: E402
from infrastructure.contract import get_contracts  # noqa: E402
from routers import planner as planner_router  # noqa: E402


@pytest.fixture()
def store(tmp_path: Path) -> PlannerStore:
    return PlannerStore(board_dir=tmp_path / "board", notes_dir=tmp_path / "notes")


@pytest.fixture()
def client(store: PlannerStore, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(planner_router, "_store", lambda: store)
    app = FastAPI()
    app.include_router(planner_router.router)
    from infrastructure.exception_handlers import register_all_handlers

    register_all_handlers(app)
    return TestClient(app)


def _canonical_board(store: PlannerStore) -> None:
    """Board whose columns are the engine's canonical states."""
    columns = [
        {"name": "inbox", "wip_limit": 5, "order": 0},
        {"name": "ready", "wip_limit": 5, "order": 1},
        {"name": "done", "wip_limit": 0, "order": 2},
    ]
    header = {"schema": "planner/1", "name": "Main", "columns": columns}
    store._board_file.write_text(json.dumps(header) + "\n")
    store.add_card(title="A card", column="inbox")


class TestContractRegistration:
    def test_every_route_is_registered_with_its_descriptor(self):
        rows = {
            (r["method"], r["path"]): r
            for r in get_contracts()
            if r["path"].startswith("/api/planner")
        }
        expected = {
            ("GET", "/api/planner/board"),
            ("POST", "/api/planner/board/move"),
            ("POST", "/api/planner/board/transition"),
            ("GET", "/api/planner/notes"),
            ("POST", "/api/planner/notes"),
            ("GET", "/api/planner/notes/{note_id}"),
            ("PUT", "/api/planner/notes/{note_id}"),
            ("DELETE", "/api/planner/notes/{note_id}"),
            ("POST", "/api/planner/sync"),
        }
        assert expected <= set(rows)
        for key in expected:
            row = rows[key]
            assert row["version"] == "1"
            assert row["auth_scope"]
            assert row["operation_id"]

    def test_writes_are_actions_and_reads_are_idempotent(self):
        rows = {
            (r["method"], r["path"]): r
            for r in get_contracts()
            if r["path"].startswith("/api/planner")
        }
        assert rows[("GET", "/api/planner/board")]["idempotent"] is True
        assert rows[("GET", "/api/planner/notes")]["idempotent"] is True
        assert rows[("POST", "/api/planner/board/move")]["idempotent"] is False
        assert rows[("POST", "/api/planner/board/transition")]["idempotent"] is False


class TestAuthScope:
    def test_reads_are_public_and_writes_are_authenticated(self):
        rows = {
            (r["method"], r["path"]): r
            for r in get_contracts()
            if r["path"].startswith("/api/planner")
        }
        assert rows[("GET", "/api/planner/board")]["auth_scope"] == "public"
        assert rows[("GET", "/api/planner/notes")]["auth_scope"] == "public"
        assert rows[("GET", "/api/planner/notes/{note_id}")]["auth_scope"] == "public"
        for key in (
            ("POST", "/api/planner/board/move"),
            ("POST", "/api/planner/board/transition"),
            ("POST", "/api/planner/notes"),
            ("PUT", "/api/planner/notes/{note_id}"),
            ("DELETE", "/api/planner/notes/{note_id}"),
            ("POST", "/api/planner/sync"),
        ):
            assert rows[key]["auth_scope"] == "authenticated", key

    def test_write_needs_a_token_only_when_auth_is_enabled(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        # Default: auth disabled, the dependency is a no-op.
        assert client.post("/api/planner/sync").status_code == 200

        monkeypatch.setenv("SLO_AUTH_REQUIRED", "true")
        assert client.get("/api/planner/board").status_code == 200
        assert client.post("/api/planner/sync").status_code == 401


class TestBoard:
    def test_get_board_serves_the_gui_shape(self, client: TestClient):
        resp = client.get("/api/planner/board")
        assert resp.status_code == 200
        board = resp.json()["board"]
        assert board["name"] == "Main"
        assert [c["name"] for c in board["columns"]] == [
            "inbox",
            "ready",
            "doing",
            "review",
            "verify",
            "blocked",
            "done",
        ]
        assert board["cards"] == []

    def test_move_card(self, client: TestClient, store: PlannerStore):
        store.add_card(title="Move me")
        card_id = store.list_cards()[0].id
        resp = client.post("/api/planner/board/move", json={"card_id": card_id, "column": "doing"})
        assert resp.status_code == 200
        assert resp.json()["card"]["column"] == "doing"

    def test_move_unknown_column_is_rejected(self, client: TestClient, store: PlannerStore):
        store.add_card(title="Move me")
        card_id = store.list_cards()[0].id
        resp = client.post(
            "/api/planner/board/move", json={"card_id": card_id, "column": "not-a-column"}
        )
        assert resp.status_code == 400

    def test_move_missing_card_is_404(self, client: TestClient):
        resp = client.post("/api/planner/board/move", json={"card_id": "nope", "column": "doing"})
        assert resp.status_code == 404


class TestTransition:
    def test_legal_transition_returns_the_engine_result(
        self, client: TestClient, store: PlannerStore
    ):
        _canonical_board(store)
        card_id = store.list_cards()[0].id
        resp = client.post(
            "/api/planner/board/transition",
            json={"card_id": card_id, "to_state": "ready", "actor": "test"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["from_state"] == "inbox"
        assert body["to_state"] == "ready"
        assert body["event"]["actor"] == "test"
        assert store.get_card(card_id).column == "ready"

    def test_rejection_rides_409_with_the_engine_body(
        self, client: TestClient, store: PlannerStore
    ):
        _canonical_board(store)
        card_id = store.list_cards()[0].id
        resp = client.post(
            "/api/planner/board/transition",
            json={"card_id": card_id, "to_state": "done"},
        )
        assert resp.status_code == 409
        body = resp.json()
        assert body["ok"] is False
        assert "Illegal transition" in body["error"]
        assert store.get_card(card_id).column == "inbox"

    def test_transition_syncs_the_linked_note_status(self, client: TestClient, store: PlannerStore):
        # ``doing -> review`` is a legal engine transition AND a column the
        # note-status map knows, so the linked note follows the card.
        columns = [
            {"name": "inbox", "wip_limit": 5, "order": 0},
            {"name": "doing", "wip_limit": 5, "order": 1},
            {"name": "review", "wip_limit": 5, "order": 2},
            {"name": "done", "wip_limit": 0, "order": 3},
        ]
        store._board_file.write_text(
            json.dumps({"schema": "planner/1", "name": "Main", "columns": columns}) + "\n"
        )
        card = store.add_card(title="A card", column="doing")
        note = store.create_note(title="A card", status="wip")
        store.update_note(note.id, card_id=card.id, touch=False)

        resp = client.post(
            "/api/planner/board/transition",
            json={"card_id": card.id, "to_state": "review"},
        )
        assert resp.status_code == 200, resp.text
        assert store.get_note(note.id).status == "review"


class TestNotes:
    def test_create_list_get_update_delete(self, client: TestClient):
        created = client.post(
            "/api/planner/notes",
            json={"title": "A note", "body": "hello", "tags": ["x"], "status": "open"},
        )
        assert created.status_code == 200
        note = created.json()["note"]
        assert note["title"] == "A note"
        assert note["tags"] == ["x"]

        listed = client.get("/api/planner/notes")
        assert [n["id"] for n in listed.json()["notes"]] == [note["id"]]

        got = client.get(f"/api/planner/notes/{note['id']}")
        assert got.status_code == 200
        assert got.json()["note"]["body"] == "hello"

        updated = client.put(f"/api/planner/notes/{note['id']}", json={"status": "done"})
        assert update_ok(updated)
        assert updated.json()["note"]["status"] == "done"

        deleted = client.delete(f"/api/planner/notes/{note['id']}")
        assert deleted.status_code == 200
        assert deleted.json() == {"ok": True}
        assert client.get(f"/api/planner/notes/{note['id']}").status_code == 404

    def test_list_filters_by_tag_and_status(self, client: TestClient):
        client.post("/api/planner/notes", json={"title": "one", "tags": ["a"], "status": "open"})
        client.post("/api/planner/notes", json={"title": "two", "tags": ["b"], "status": "done"})
        assert len(client.get("/api/planner/notes", params={"tag": "a"}).json()["notes"]) == 1
        assert len(client.get("/api/planner/notes", params={"status": "done"}).json()["notes"]) == 1

    def test_list_searches_title_and_body(self, client: TestClient):
        client.post("/api/planner/notes", json={"title": "alpha", "body": "needle"})
        client.post("/api/planner/notes", json={"title": "beta", "body": "hay"})
        hits = client.get("/api/planner/notes", params={"query": "needle"}).json()["notes"]
        assert [n["title"] for n in hits] == ["alpha"]

    def test_create_without_title_is_422(self, client: TestClient):
        assert client.post("/api/planner/notes", json={"body": "x"}).status_code == 422

    def test_unknown_note_update_is_404(self, client: TestClient):
        assert client.put("/api/planner/notes/nope", json={"status": "done"}).status_code == 404


class TestSync:
    def test_sync_reports_added_updated_total(self, client: TestClient, store: PlannerStore):
        # A card already on the board plus a note whose status disagrees: sync
        # links them and moves the card, which is the ``updated`` count.
        store.add_card(title="A card", column="inbox")
        store.create_note(title="A card", status="done")
        resp = client.post("/api/planner/sync")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body) == {"added", "updated", "total"}
        assert body["updated"] >= 1
        assert body["total"] == 1
        assert store.list_cards()[0].column == "done"


def update_ok(resp) -> bool:
    assert resp.status_code == 200, resp.text
    return True
