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
    assert "Planner" in r.text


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
