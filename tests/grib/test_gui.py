"""
Tests for the planner GUI server (stdlib HTTP server + embedded SPA).

Spins up a real ``GuiServer`` on an ephemeral port with temp data dirs and
exercises the REST API over HTTP with httpx. Notes go through the same
``PlannerStore`` (``notes.journal.jsonl``) the CLI uses — one store, no md
side-channel (card 20261113_064113).
"""

import subprocess
import sys
import threading

import httpx
import pytest
from grib.cli import cli_main
from grib.gui import GUI_HTML, GuiHandler, GuiServer, _bind_server, _open_stores
from grib.kanban import KanbanStore
from grib.store import PlannerStore


class _Server:
    def __init__(self, notes_dir, board_dir):
        self.notes_dir = notes_dir
        self.board_dir = board_dir
        note_store, kanban_store = _open_stores(notes_dir, board_dir)
        self._server = GuiServer(
            ("127.0.0.1", 0),
            GuiHandler,
            note_store,
            kanban_store,
        )
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server(tmp_path):
    srv = _Server(tmp_path / "notes", tmp_path / "kanban").start()
    yield srv
    srv.stop()


def _client():
    return httpx.Client(timeout=5.0)


def test_index_serves_spa(server):
    with _client() as c:
        r = c.get(server.base_url + "/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert '<div class="board" id="board">' in r.text
    assert "Grib" in r.text


def test_card_html_note_chip_has_no_tdz_self_reference():
    """Regression: cardHtml used `const n = ... ${n} ...`, a temporal
    dead zone error that crashed board rendering for any card with notes."""
    assert "${c.notes.length} note" in GUI_HTML
    assert "${n} note${n>1" not in GUI_HTML


def test_create_list_and_get_note(server):
    with _client() as c:
        r = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "GUI test note",
                "tags": ["gui", "test"],
                "status": "wip",
                "body": "Some body text",
            },
        )
        assert r.status_code == 200
        created = r.json()["note"]
        assert created["title"] == "GUI test note"
        assert created["tags"] == ["gui", "test"]
        assert created["status"] == "wip"
        assert created["body"] == "Some body text"

        lst = c.get(server.base_url + "/api/notes").json()["notes"]
        assert any(n["id"] == created["id"] for n in lst)

        got = c.get(server.base_url + "/api/notes/" + created["id"])
        assert got.status_code == 200
        assert got.json()["note"]["title"] == "GUI test note"


def test_gui_writes_are_visible_to_the_cli_store(server):
    """Regression (card 20261113_064113): the GUI wrote md, the CLI reads the journal.

    ``core.NoteStore(backend="file")`` globbed ``~/.config/dev-notes/*.md``
    while every CLI note command goes through ``PlannerStore`` →
    ``notes.journal.jsonl``. A GUI drag therefore updated the md note only,
    and the next ``grib sync`` restored the card column from the stale journal.
    """
    with _client() as c:
        created = c.post(server.base_url + "/api/notes", json={"title": "Shared store"})
    assert created.status_code == 200
    note = created.json()["note"]

    journal = server.notes_dir / "notes.journal.jsonl"
    assert journal.is_file(), "the GUI did not write the CLI's journal"
    assert "Shared store" in journal.read_text(encoding="utf-8")

    cli = PlannerStore(notes_dir=server.notes_dir, board_dir=server.board_dir)
    assert cli.get_note(note["id"]) is not None


def test_open_stores_uses_the_cli_journal(tmp_path):
    """The GUI's ``main`` wiring must build the same store the CLI uses."""
    note_store, _kanban = _open_stores(tmp_path / "notes", tmp_path / "kanban")
    assert isinstance(note_store, PlannerStore)
    note = note_store.create_note("One store")
    assert (tmp_path / "notes" / "notes.journal.jsonl").is_file()
    assert PlannerStore(notes_dir=tmp_path / "notes").get_note(note.id) is not None


def test_create_note_requires_title(server):
    with _client() as c:
        r = c.post(server.base_url + "/api/notes", json={"title": "   "})
    assert r.status_code == 400


def test_create_note_rejects_bad_status(server):
    with _client() as c:
        r = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Bad status",
                "status": "nonsense",
            },
        )
    assert r.status_code == 400


def test_create_note_accepts_todo_status(server):
    with _client() as c:
        r = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Backlog",
                "status": "todo",
            },
        )
        assert r.status_code == 200
        assert r.json()["note"]["status"] == "todo"
        r = c.put(server.base_url + "/api/notes/" + r.json()["note"]["id"], json={"status": "todo"})
        assert r.status_code == 200
        assert r.json()["note"]["status"] == "todo"


def test_update_note(server):
    with _client() as c:
        created = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Before",
                "tags": ["a"],
                "status": "open",
            },
        ).json()["note"]
        r = c.put(
            server.base_url + "/api/notes/" + created["id"],
            json={
                "title": "After",
                "status": "done",
                "tags": ["a", "b"],
                "body": "updated",
            },
        )
        assert r.status_code == 200
        note = r.json()["note"]
        assert note["title"] == "After"
        assert note["status"] == "done"
        assert note["tags"] == ["a", "b"]
        assert note["body"] == "updated"


def test_note_author_and_assignee(server):
    with _client() as c:
        created = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Task",
                "author": "bob",
                "assignee": "alice",
            },
        ).json()["note"]
        assert created["author"] == "bob"
        assert created["assignee"] == "alice"
        r = c.put(
            server.base_url + "/api/notes/" + created["id"],
            json={
                "author": "carol",
                "assignee": "dave",
            },
        )
        assert r.status_code == 200
        note = r.json()["note"]
        assert note["author"] == "carol"
        assert note["assignee"] == "dave"


def test_update_unknown_note_404(server):
    with _client() as c:
        r = c.put(server.base_url + "/api/notes/does_not_exist", json={"title": "x"})
    assert r.status_code == 404


def test_delete_note(server):
    with _client() as c:
        created = c.post(server.base_url + "/api/notes", json={"title": "To delete"}).json()["note"]
        r = c.delete(server.base_url + "/api/notes/" + created["id"])
        assert r.status_code == 200
        assert r.json()["ok"] is True
        got = c.get(server.base_url + "/api/notes/" + created["id"])
        assert got.status_code == 404
        r2 = c.delete(server.base_url + "/api/notes/" + created["id"])
        assert r2.status_code == 404


def test_list_filters(server):
    with _client() as c:
        c.post(
            server.base_url + "/api/notes",
            json={
                "title": "alpha",
                "tags": ["core"],
                "status": "wip",
                "body": "zebra stripes",
            },
        )
        c.post(
            server.base_url + "/api/notes",
            json={
                "title": "beta",
                "tags": ["ui"],
                "status": "done",
                "body": "buttons",
            },
        )
        by_tag = c.get(server.base_url + "/api/notes", params={"tag": "core"}).json()["notes"]
        assert [n["title"] for n in by_tag] == ["alpha"]
        by_status = c.get(server.base_url + "/api/notes", params={"status": "done"}).json()["notes"]
        assert [n["title"] for n in by_status] == ["beta"]
        by_query = c.get(server.base_url + "/api/notes", params={"query": "buttons"}).json()[
            "notes"
        ]
        assert [n["title"] for n in by_query] == ["beta"]
        all_notes = c.get(server.base_url + "/api/notes").json()["notes"]
        assert len(all_notes) == 2


def test_board_returns_default_columns(server):
    with _client() as c:
        data = c.get(server.base_url + "/api/board").json()["board"]
    names = [col["name"] for col in data["columns"]]
    assert names == ["inbox", "ready", "doing", "review", "verify", "blocked", "done"]
    assert data["cards"] == []


def test_sync_creates_cards_for_notes(server):
    with _client() as c:
        c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Cardable note",
                "tags": ["x"],
                "status": "open",
            },
        )
        r = c.post(server.base_url + "/api/sync")
        assert r.status_code == 200
        body = r.json()
        assert body["added"] == 1
        assert body["total"] == 1
        board = c.get(server.base_url + "/api/board").json()["board"]
        assert board["cards"][0]["title"] == "Cardable note"
        assert board["cards"][0]["column"] == "ready"


def test_sync_is_idempotent(server):
    with _client() as c:
        c.post(server.base_url + "/api/notes", json={"title": "One card"})
        first = c.post(server.base_url + "/api/sync").json()
        second = c.post(server.base_url + "/api/sync").json()
    assert first["added"] == 1
    assert second["added"] == 0
    assert first["total"] == second["total"] == 1


def test_move_card_syncs_note_status(server):
    with _client() as c:
        created = c.post(
            server.base_url + "/api/notes",
            json={
                "title": "Drag me along",
                "status": "wip",
            },
        ).json()["note"]
        c.post(server.base_url + "/api/sync")
        card = c.get(server.base_url + "/api/board").json()["board"]["cards"][0]
        assert card["title"] == created["title"]
        # status wip projects to the doing column; doing -> review is the
        # engine-legal forward move (doing -> done is not).
        assert card["column"] == "doing"

        r = c.post(server.base_url + "/api/board/move", json={"id": card["id"], "column": "review"})
        assert r.status_code == 200
        assert r.json()["card"]["column"] == "review"

        note = c.get(server.base_url + "/api/notes").json()["notes"][0]
        assert note["id"] == created["id"]
        assert note["status"] == "review"


def test_move_card_bad_column_404(server):
    with _client() as c:
        c.post(server.base_url + "/api/notes", json={"title": "Bounce"})
        c.post(server.base_url + "/api/sync")
        card = c.get(server.base_url + "/api/board").json()["board"]["cards"][0]
        r = c.post(server.base_url + "/api/board/move", json={"id": card["id"], "column": "nope"})
    assert r.status_code == 404


def test_tags_endpoint(server):
    with _client() as c:
        c.post(server.base_url + "/api/notes", json={"title": "t1", "tags": ["core", "gui"]})
        c.post(server.base_url + "/api/notes", json={"title": "t2", "tags": ["core"]})
        tags = c.get(server.base_url + "/api/tags").json()["tags"]
    counts = {t["name"]: t["count"] for t in tags}
    assert counts == {"core": 2, "gui": 1}


def test_stats_endpoint(server):
    with _client() as c:
        c.post(server.base_url + "/api/notes", json={"title": "s1", "status": "open"})
        c.post(server.base_url + "/api/notes", json={"title": "s2", "status": "done"})
        stats = c.get(server.base_url + "/api/stats").json()
    assert stats["total"] == 2
    assert stats["by_status"]["open"] == 1
    assert stats["by_status"]["done"] == 1
    assert stats["today"] == 2


def test_unknown_route_404(server):
    with _client() as c:
        r = c.get(server.base_url + "/api/nope")
    assert r.status_code == 404


def test_bad_json_body_400(server):
    with _client() as c:
        r = c.post(
            server.base_url + "/api/notes",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 400


def test_cli_gui_subcommand_dispatches():
    with pytest.raises(SystemExit) as exc:
        cli_main(["gui", "--help"])
    assert exc.value.code == 0


def test_python_m_dispatch():
    # Subprocesses do NOT inherit pytest's sys.path inserts — the src dir
    # must be passed explicitly or `python -m grib` fails whenever
    # PYTHONPATH isn't ambiently set (CI).
    import os
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[2] / "packages" / "grib" / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "grib", "gui", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0
    assert "Local web interface" in proc.stdout


def test_bind_server_steps_past_occupied_port(tmp_path):
    import socket

    note_store = PlannerStore(notes_dir=tmp_path / "notes")
    kanban_store = KanbanStore(board_dir=tmp_path / "kanban")
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    taken = blocker.getsockname()[1]
    try:
        srv = _bind_server("127.0.0.1", taken, GuiHandler, note_store, kanban_store)
        try:
            # Steps PAST the occupied port — not necessarily to taken+1: when
            # taken+1 is itself occupied (busy CI runner), _bind_server keeps
            # stepping, so pin the invariant (skipped the blocker), not the
            # exact offset (flake: 47383 == 47381 + 1 failed on run 41779589696).
            assert srv.server_address[1] > taken
        finally:
            srv.server_close()
    finally:
        blocker.close()


def test_bind_server_ephemeral_port(tmp_path):
    note_store = PlannerStore(notes_dir=tmp_path / "notes")
    kanban_store = KanbanStore(board_dir=tmp_path / "kanban")
    srv = _bind_server("127.0.0.1", 0, GuiHandler, note_store, kanban_store)
    try:
        assert srv.server_address[1] != 0
    finally:
        srv.server_close()


def test_transition_engine_valid_move(server):
    """POST /api/board/transition through the KanbanEngine — a legal move
    persists and returns the full engine result. Also proves
    ``planner.engine`` is importable (sibling src-layout package)."""
    canonical = {
        "name": "engine-board",
        "columns": [
            {"name": "inbox", "wip_limit": 0, "order": 0},
            {"name": "ready", "wip_limit": 0, "order": 1},
            {"name": "doing", "wip_limit": 3, "order": 2},
            {"name": "review", "wip_limit": 0, "order": 3},
            {"name": "verify", "wip_limit": 0, "order": 4},
            {"name": "done", "wip_limit": 0, "order": 5},
            {"name": "blocked", "wip_limit": 0, "order": 6},
        ],
        "cards": [{"id": "card-ready-1", "title": "Move me", "column": "ready"}],
    }
    with _client() as c:
        imp = c.post(server.base_url + "/api/board/import", json=canonical)
        assert imp.status_code == 200
        r = c.post(
            server.base_url + "/api/board/transition",
            json={"card_id": "card-ready-1", "to_state": "doing", "actor": "tester"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["from_state"] == "ready"
        assert body["to_state"] == "doing"
        board = c.get(server.base_url + "/api/board").json()["board"]
        moved = next(cd for cd in board["cards"] if cd["id"] == "card-ready-1")
        assert moved["column"] == "doing"


def test_transition_engine_errors_are_409_not_500(server):
    """Engine errors are results, not exceptions — including a transition
    FROM the default landing column (ready), which used to raise
    ValueError inside the illegal-transition branch (→ 500)."""
    with _client() as c:
        c.post(server.base_url + "/api/notes", json={"title": "T-card"})
        c.post(server.base_url + "/api/sync")
        card = c.get(server.base_url + "/api/board").json()["board"]["cards"][0]
        # from 'ready' → 'done': illegal, must be 409 not 500
        r = c.post(
            server.base_url + "/api/board/transition",
            json={"card_id": card["id"], "to_state": "done"},
        )
        assert r.status_code == 409
        assert r.json()["ok"] is False
        assert "Illegal transition" in r.json()["error"]
        # unknown target state → 409 with a clean error
        r2 = c.post(
            server.base_url + "/api/board/transition",
            json={"card_id": card["id"], "to_state": "nope"},
        )
        assert r2.status_code == 409
        assert "Unknown state" in r2.json()["error"]


# ----------------------------------------------------------------------
# Board card CRUD (POST/PUT/DELETE /api/board/cards[/id])
# ----------------------------------------------------------------------

def test_create_card_via_gui(server):
    with _client() as c:
        board = c.get(server.base_url + "/api/board").json()["board"]
        col = board["columns"][0]["name"]
        r = c.post(
            server.base_url + "/api/board/cards",
            json={"title": "GUI card", "column": col, "priority": "high", "tags": ["gui", "card"]},
        )
        assert r.status_code == 200
        card = r.json()["card"]
        assert card["title"] == "GUI card"
        assert card["column"] == col
        assert card["priority"] == "high"
        assert card["tags"] == ["gui", "card"]
        assert card["effort"] == 0.0
        # it landed in the board payload
        assert any(cd["id"] == card["id"] for cd in c.get(server.base_url + "/api/board").json()["board"]["cards"])


def test_update_card_edits_and_moves_via_gui(server):
    with _client() as c:
        board = c.get(server.base_url + "/api/board").json()["board"]
        src, dst = board["columns"][0]["name"], board["columns"][1]["name"]
        created = c.post(
            server.base_url + "/api/board/cards",
            json={"title": "Move me", "column": src},
        ).json()["card"]
        r = c.put(
            server.base_url + f"/api/board/cards/{created['id']}",
            json={"title": "Renamed", "column": dst, "effort": 3, "sprint": "S1", "tags": ["x"]},
        )
        assert r.status_code == 200
        card = r.json()["card"]
        assert card["title"] == "Renamed"
        assert card["column"] == dst
        assert card["effort"] == 3.0
        assert card["sprint"] == "S1"
        assert card["tags"] == ["x"]


def test_delete_card_via_gui(server):
    with _client() as c:
        col = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        created = c.post(
            server.base_url + "/api/board/cards", json={"title": "Delete me", "column": col}
        ).json()["card"]
        r = c.delete(server.base_url + f"/api/board/cards/{created['id']}")
        assert r.status_code == 200
        assert r.json() == {"ok": True}
        gone = c.delete(server.base_url + f"/api/board/cards/{created['id']}")
        assert gone.status_code == 404


def test_create_card_validation(server):
    with _client() as c:
        r = c.post(server.base_url + "/api/board/cards", json={"title": "   "})
        assert r.status_code == 400
        assert "title is required" in r.json()["error"]
        r = c.post(
            server.base_url + "/api/board/cards",
            json={"title": "x", "column": "not-a-column"},
        )
        assert r.status_code == 400
        assert "unknown column" in r.json()["error"]


def test_add_and_delete_card_note_via_gui(server):
    with _client() as c:
        col = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        card = c.post(
            server.base_url + "/api/board/cards", json={"title": "With notes", "column": col}
        ).json()["card"]

        r = c.post(
            server.base_url + f"/api/board/cards/{card['id']}/notes",
            json={"text": "first note", "author": "tester"},
        )
        assert r.status_code == 200
        note = r.json()["note"]
        assert note["text"] == "first note"
        assert note["author"] == "tester"

        # visible on the card in the board payload
        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == card["id"])
        assert any(n["id"] == note["id"] and n["text"] == "first note" for n in fresh["notes"])

        # delete it
        d = c.delete(server.base_url + f"/api/board/cards/{card['id']}/notes/{note['id']}")
        assert d.status_code == 200
        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == card["id"])
        assert fresh["notes"] == []

        # missing note → 404
        missing = c.delete(server.base_url + f"/api/board/cards/{card['id']}/notes/nope")
        assert missing.status_code == 404


def test_add_card_note_validation_and_missing_card(server):
    with _client() as c:
        r = c.post(
            server.base_url + "/api/board/cards/anything/notes", json={"text": "   "}
        )
        assert r.status_code == 400
        assert "text is required" in r.json()["error"]
        r = c.post(
            server.base_url + "/api/board/cards/missing-card/notes", json={"text": "hi"}
        )
        assert r.status_code == 404


def test_block_and_unblock_card_via_gui(server):
    with _client() as c:
        col = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        blocker = c.post(
            server.base_url + "/api/board/cards", json={"title": "Blocker", "column": col}
        ).json()["card"]
        target = c.post(
            server.base_url + "/api/board/cards", json={"title": "Target", "column": col}
        ).json()["card"]

        r = c.post(
            server.base_url + f"/api/board/cards/{target['id']}/block",
            json={"blocker_id": blocker["id"]},
        )
        assert r.status_code == 200
        assert blocker["id"] in r.json()["card"]["blocked_by"]

        # visible on the board
        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == target["id"])
        assert blocker["id"] in fresh["blocked_by"]

        u = c.post(
            server.base_url + f"/api/board/cards/{target['id']}/unblock",
            json={"blocker_id": blocker["id"]},
        )
        assert u.status_code == 200
        assert u.json()["card"]["blocked_by"] == []

        # missing blocker_id → 400; missing card → 404
        assert c.post(
            server.base_url + f"/api/board/cards/{target['id']}/block", json={}
        ).status_code == 400
        assert c.post(
            server.base_url + "/api/board/cards/nope/block", json={"blocker_id": blocker["id"]}
        ).status_code == 404


def test_column_crud_via_gui(server):
    with _client() as c:
        # add
        r = c.post(server.base_url + "/api/board/columns", json={"name": "review2", "wip_limit": 3})
        assert r.status_code == 200
        assert r.json()["column"]["name"] == "review2"
        assert r.json()["column"]["wip_limit"] == 3
        cols = [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]
        assert "review2" in cols

        # duplicate → 409
        assert c.post(server.base_url + "/api/board/columns", json={"name": "review2"}).status_code == 409
        # empty name → 400
        assert c.post(server.base_url + "/api/board/columns", json={"name": "  "}).status_code == 400
        # bad wip → 400
        assert c.post(
            server.base_url + "/api/board/columns", json={"name": "x", "wip_limit": "nope"}
        ).status_code == 400

        # rename
        r = c.post(
            server.base_url + "/api/board/columns/rename",
            json={"name": "review2", "new_name": "qa"},
        )
        assert r.status_code == 200
        assert "qa" in [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]
        # rename to existing → 409, missing → 404
        existing = [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]
        conflict = next(n for n in existing if n != "qa")
        assert c.post(
            server.base_url + "/api/board/columns/rename",
            json={"name": "qa", "new_name": conflict},
        ).status_code == 409
        assert c.post(
            server.base_url + "/api/board/columns/rename",
            json={"name": "ghost", "new_name": "y"},
        ).status_code == 404

        # remove (moves cards to ready)
        col0 = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        created = c.post(
            server.base_url + "/api/board/cards", json={"title": "In col0", "column": col0}
        ).json()["card"]
        r = c.post(
            server.base_url + "/api/board/columns/remove",
            json={"name": col0, "move_to": "ready"},
        )
        assert r.status_code == 200
        board = c.get(server.base_url + "/api/board").json()["board"]
        assert col0 not in [cd["name"] for cd in board["columns"]]
        moved = next(cd for cd in board["cards"] if cd["id"] == created["id"])
        assert moved["column"] == "ready"
        # remove missing → 404
        assert c.post(
            server.base_url + "/api/board/columns/remove", json={"name": "ghost"}
        ).status_code == 404


def test_board_has_quick_add_per_column():
    """Each column renders a quick-add input that POSTs a new card to that column."""
    assert 'class="quickadd-input"' in GUI_HTML
    assert '"/api/board/cards"' in GUI_HTML
    assert 'keydown' in GUI_HTML


def test_board_has_tag_filter_and_sort_controls():
    """Board tab exposes a tag filter and a sort control wired into renderBoard."""
    assert 'id="boardTagFilter"' in GUI_HTML
    assert 'id="boardSort"' in GUI_HTML
    assert "function sortCards" in GUI_HTML
    assert "state.boardTag" in GUI_HTML


def test_board_has_bulk_action_bar():
    """Cards have checkboxes and a bulk move/delete bar is wired up."""
    assert 'class="card-check"' in GUI_HTML
    assert 'id="bulkBar"' in GUI_HTML
    assert "function updateBulkBar" in GUI_HTML
    assert 'id="bulkMove"' in GUI_HTML and 'id="bulkDelete"' in GUI_HTML


def test_board_has_select_all_and_shift_range():
    """Selection supports Select all and shift-click range; visibleIds drives ranges."""
    assert 'id="selectAllBtn"' in GUI_HTML
    assert "state.visibleIds" in GUI_HTML
    assert "state.anchorId" in GUI_HTML
    assert "e.shiftKey" in GUI_HTML


def test_update_card_column_move_is_validated_not_forced(server):
    """Regression: the update path used move_card(validate=False, force=True),
    bypassing the kanban engine. A column change must now be validated."""
    with _client() as c:
        board = c.get(server.base_url + "/api/board").json()["board"]
        assert board["columns"][0]["name"] == "inbox"
        created = c.post(
            server.base_url + "/api/board/cards", json={"title": "illegal move", "column": "inbox"}
        ).json()["card"]

        # inbox -> doing is illegal (inbox only goes to ready): must be 409, not 200
        r = c.put(server.base_url + f"/api/board/cards/{created['id']}", json={"column": "doing"})
        assert r.status_code == 409
        assert "illegal transition or WIP" in r.json()["error"]

        # card did not move
        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == created["id"])
        assert fresh["column"] == "inbox"

        # legal move inbox -> ready succeeds
        r2 = c.put(server.base_url + f"/api/board/cards/{created['id']}", json={"column": "ready"})
        assert r2.status_code == 200
        assert r2.json()["card"]["column"] == "ready"


def test_drag_move_endpoint_is_validated(server):
    """POST /api/board/move (drag) must also be engine-validated, not force."""
    with _client() as c:
        created = c.post(
            server.base_url + "/api/board/cards", json={"title": "drag illegal", "column": "inbox"}
        ).json()["card"]
        r = c.post(
            server.base_url + "/api/board/move",
            json={"id": created["id"], "column": "doing"},
        )
        assert r.status_code == 409
        assert "illegal transition or WIP" in r.json()["error"]
        # legal move still works
        ok = c.post(
            server.base_url + "/api/board/move",
            json={"id": created["id"], "column": "ready"},
        )
        assert ok.status_code == 200
        assert ok.json()["card"]["column"] == "ready"


def test_delete_blocker_via_gui_clears_blocked_by(server):
    with _client() as c:
        col = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        blocker = c.post(
            server.base_url + "/api/board/cards", json={"title": "B", "column": col}
        ).json()["card"]
        target = c.post(
            server.base_url + "/api/board/cards", json={"title": "T", "column": col}
        ).json()["card"]
        assert c.post(
            server.base_url + f"/api/board/cards/{target['id']}/block",
            json={"blocker_id": blocker["id"]},
        ).status_code == 200

        assert c.delete(server.base_url + f"/api/board/cards/{blocker['id']}").status_code == 200

        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == target["id"])
        assert fresh["blocked_by"] == []


def test_remove_column_respects_wip_limit_and_force(server):
    with _client() as c:
        c.post(server.base_url + "/api/board/columns", json={"name": "src", "wip_limit": 0})
        c.post(server.base_url + "/api/board/columns", json={"name": "limited", "wip_limit": 1})
        c.post(server.base_url + "/api/board/cards", json={"title": "a", "column": "src"})
        c.post(server.base_url + "/api/board/cards", json={"title": "b", "column": "src"})

        # target 'limited' has WIP 1; moving 2 cards in would exceed -> 409
        r = c.post(
            server.base_url + "/api/board/columns/remove",
            json={"name": "src", "move_to": "limited"},
        )
        assert r.status_code == 409
        assert "WIP limit" in r.json()["error"]
        # column still exists, cards untouched
        assert "src" in [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]

        # unknown move_to -> 400
        assert c.post(
            server.base_url + "/api/board/columns/remove",
            json={"name": "src", "move_to": "nope"},
        ).status_code == 400

        # force override -> 200 and cards moved
        forced = c.post(
            server.base_url + "/api/board/columns/remove",
            json={"name": "src", "move_to": "limited", "force": True},
        )
        assert forced.status_code == 200
        assert forced.json()["moved"] == 2
        board = c.get(server.base_url + "/api/board").json()["board"]
        assert "src" not in [cd["name"] for cd in board["columns"]]
        assert all(cd["column"] == "limited" for cd in board["cards"] if cd["title"] in ("a", "b"))


def test_column_remove_has_wip_override_in_ui():
    """The Columns modal offers a WIP-override retry on remove."""
    assert "force: true" in GUI_HTML
    assert "WIP limit" in GUI_HTML


def test_create_card_respects_wip_limit_and_force(server):
    with _client() as c:
        c.post(server.base_url + "/api/board/columns", json={"name": "full", "wip_limit": 1})
        c.post(server.base_url + "/api/board/cards", json={"title": "first", "column": "full"})
        r = c.post(server.base_url + "/api/board/cards", json={"title": "second", "column": "full"})
        assert r.status_code == 409
        assert "WIP limit" in r.json()["error"]
        forced = c.post(
            server.base_url + "/api/board/cards",
            json={"title": "second", "column": "full", "force": True},
        )
        assert forced.status_code == 200
        # a column with no WIP limit still accepts
        assert c.post(
            server.base_url + "/api/board/cards", json={"title": "inbox", "column": "inbox"}
        ).status_code == 200


def test_create_has_wip_override_in_ui():
    assert "function createCard" in GUI_HTML
    assert "force: true" in GUI_HTML


def test_move_column_endpoint(server):
    with _client() as c:
        for n in ("x", "y", "z"):
            c.post(server.base_url + "/api/board/columns", json={"name": n})
        r = c.post(server.base_url + "/api/board/columns/move", json={"name": "x", "delta": 1})
        assert r.status_code == 200
        cols = [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]
        assert cols.index("y") < cols.index("x") < cols.index("z")

        first = cols[0]
        assert c.post(
            server.base_url + "/api/board/columns/move", json={"name": first, "delta": -1}
        ).status_code == 409
        assert c.post(
            server.base_url + "/api/board/columns/move", json={"name": "ghost", "delta": 1}
        ).status_code == 404
        assert c.post(
            server.base_url + "/api/board/columns/move", json={"name": "x", "delta": 5}
        ).status_code == 400


def test_column_reorder_in_ui():
    assert "data-moveup" in GUI_HTML and "data-movedown" in GUI_HTML
    assert "function moveColumn" in GUI_HTML


def test_notes_tab_has_status_and_tag_filters():
    assert 'id="notesStatusFilter"' in GUI_HTML
    assert 'id="notesTagFilter"' in GUI_HTML
    assert "matchesStatus" in GUI_HTML and "matchesTag" in GUI_HTML


def test_move_column_to_endpoint(server):
    with _client() as c:
        for n in ("p", "q", "r"):
            c.post(server.base_url + "/api/board/columns", json={"name": n})
        r = c.post(
            server.base_url + "/api/board/columns/move_to",
            json={"name": "r", "target": "p", "before": True},
        )
        assert r.status_code == 200
        cols = [cd["name"] for cd in c.get(server.base_url + "/api/board").json()["board"]["columns"]]
        assert cols.index("r") < cols.index("p")
        assert c.post(
            server.base_url + "/api/board/columns/move_to",
            json={"name": "r", "target": "ghost"},
        ).status_code == 404


def test_column_drag_reorder_in_ui():
    assert "col-grip" in GUI_HTML
    assert "colreorder" in GUI_HTML
    assert "columns/move_to" in GUI_HTML


def test_drag_create_card_in_ui():
    assert 'id="newDrag"' in GUI_HTML
    assert '"newcard"' in GUI_HTML
    assert "New card — give it a title" in GUI_HTML


def test_keyboard_select_all_and_clear():
    assert "function clearSelection" in GUI_HTML
    assert "function selectAllVisible" in GUI_HTML
    assert 'e.key === "a"' in GUI_HTML
    assert "select all" in GUI_HTML  # footer hint


def test_checklist_endpoints_via_gui(server):
    with _client() as c:
        col = c.get(server.base_url + "/api/board").json()["board"]["columns"][0]["name"]
        card = c.post(
            server.base_url + "/api/board/cards", json={"title": "with checklist", "column": col}
        ).json()["card"]

        r = c.post(server.base_url + f"/api/board/cards/{card['id']}/checklist", json={"text": "one"})
        assert r.status_code == 200
        item = r.json()["item"]
        c.post(server.base_url + f"/api/board/cards/{card['id']}/checklist", json={"text": "two"})

        t = c.put(
            server.base_url + f"/api/board/cards/{card['id']}/checklist/{item['id']}",
            json={"done": True},
        )
        assert t.status_code == 200 and t.json()["item"]["done"] is True

        board = c.get(server.base_url + "/api/board").json()["board"]
        fresh = next(cd for cd in board["cards"] if cd["id"] == card["id"])
        assert len(fresh["checklist"]) == 2
        assert any(i["text"] == "one" and i["done"] for i in fresh["checklist"])

        assert c.delete(
            server.base_url + f"/api/board/cards/{card['id']}/checklist/{item['id']}"
        ).status_code == 200
        assert c.post(
            server.base_url + f"/api/board/cards/{card['id']}/checklist", json={"text": "  "}
        ).status_code == 400
        assert c.put(
            server.base_url + f"/api/board/cards/{card['id']}/checklist/nope", json={"done": True}
        ).status_code == 404


def test_checklist_editor_in_ui():
    assert 'id="c_checklist"' in GUI_HTML
    assert "function renderChecklist" in GUI_HTML
    assert "checklist" in GUI_HTML


def test_overdue_filter_in_ui():
    assert 'id="overdueToggle"' in GUI_HTML
    assert "boardOverdue" in GUI_HTML
    assert "due_date < today" in GUI_HTML


def test_assignee_filter_in_ui():
    assert 'id="boardAssigneeFilter"' in GUI_HTML
    assert "function fillBoardAssignee" in GUI_HTML
    assert "state.boardAssignee" in GUI_HTML
    assert "c.assignee" in GUI_HTML


def test_board_view_toggle_in_ui():
    assert 'id="viewToggle"' in GUI_HTML
    assert "function renderListBoard" in GUI_HTML
    assert "function visibleCards" in GUI_HTML
    assert "state.boardView" in GUI_HTML


def test_bulk_duplicate_in_ui():
    assert 'id="bulkDuplicate"' in GUI_HTML
    assert "function bulkDuplicate" in GUI_HTML
    assert "(copy)" in GUI_HTML


def test_clear_done_via_gui(server):
    with _client() as c:
        c.post(server.base_url + "/api/board/cards", json={"title": "d1", "column": "done"})
        c.post(server.base_url + "/api/board/cards", json={"title": "d2", "column": "done"})
        c.post(server.base_url + "/api/board/cards", json={"title": "keep", "column": "inbox"})
        r = c.post(server.base_url + "/api/board/clear-done")
        assert r.status_code == 200
        assert r.json()["removed"] == 2
        titles = {cd["title"] for cd in c.get(server.base_url + "/api/board").json()["board"]["cards"]}
        assert "keep" in titles and "d1" not in titles and "d2" not in titles


def test_global_search_and_clear_done_ui():
    assert 'id="searchScope"' in GUI_HTML
    assert "function renderAllSearch" in GUI_HTML
    assert 'id="clearDoneBtn"' in GUI_HTML
    assert "/api/board/clear-done" in GUI_HTML


def test_keyboard_view_overdue_shortcuts():
    assert 'e.key === "v"' in GUI_HTML
    assert 'e.key === "o"' in GUI_HTML
    assert "view" in GUI_HTML and "overdue" in GUI_HTML  # footer hint


def test_card_detail_drawer_in_ui():
    assert 'id="cardDrawer"' in GUI_HTML
    assert "function openCardDrawer" in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML
    assert "drawerEdit" in GUI_HTML and "drawerDelete" in GUI_HTML


def test_drawer_add_note_in_ui():
    assert "drawerNoteAdd" in GUI_HTML
    assert "drawerNoteText" in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML


def test_bulk_tag_ui():
    assert 'id="bulkTag"' in GUI_HTML
    assert 'id="bulkTagAdd"' in GUI_HTML and 'id="bulkTagRemove"' in GUI_HTML
    assert "function bulkSetTag" in GUI_HTML


def test_keyboard_new_card_and_duplicate_shortcuts():
    assert 'e.key === "c"' in GUI_HTML
    assert 'e.key === "d"' in GUI_HTML
    assert "new card" in GUI_HTML and "duplicate" in GUI_HTML


def test_drawer_move_column_in_ui():
    assert 'id="drawerCol"' in GUI_HTML
    assert "Move to" in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML


def test_keyboard_delete_shortcut():
    assert 'e.key === "x"' in GUI_HTML
    assert "delete" in GUI_HTML  # footer hint


def test_stats_board_summary_in_ui():
    assert "Board</div>" in GUI_HTML or ">Board<" in GUI_HTML
    assert "function renderStats" in GUI_HTML
    assert "boardOverdue" in GUI_HTML


def test_drawer_add_tag_in_ui():
    assert 'id="drawerTagInput"' in GUI_HTML
    assert 'id="drawerTagAdd"' in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML


def test_drawer_duplicate_in_ui():
    assert 'id="drawerDuplicate"' in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML


def test_drawer_delete_note_in_ui():
    assert "data-del-note" in GUI_HTML
    assert "function renderCardDrawer" in GUI_HTML


def test_keyboard_move_shortcut():
    assert 'e.key === "m"' in GUI_HTML
    assert "function bulkMovePrompt" in GUI_HTML
    assert "move" in GUI_HTML  # footer hint
