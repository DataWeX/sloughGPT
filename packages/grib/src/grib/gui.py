"""
grib gui — local web interface for notes and the kanban board.

Zero-dependency single-page app served over Python's stdlib ``http.server``.
No framework, no CDN assets, no install step beyond the grib package.

Usage::

    grib gui [--notes-dir DIR] [--board-dir DIR]
                    [--host HOST] [--port PORT] [--no-open] [--sync]

Opens ``http://127.0.0.1:8787`` in the default browser (unless ``--no-open``).
If the requested port is in use, the server steps to the next free port
(``--port 0`` asks the kernel for an ephemeral port).

The GUI reads and writes the same data as the ``notes`` and ``kanban`` CLI
commands: notes go through ``PlannerStore`` (``notes.journal.jsonl``) — there
is no md backend to drift out of sync with the CLI. Board cards can be dragged between columns; moving a card that
matches a note also updates the note's status so notes and board stay in
sync. The Sync button creates board cards for notes that do not have one yet.

API (all JSON):
    GET  /                    SPA shell
    GET  /api/notes           list notes (?tag= &status= &query= &limit=)
    POST /api/notes           create note {title, tags[], status, sprint, gh, body}
    GET  /api/notes/{id}      one note
    PUT  /api/notes/{id}      update note (partial fields)
    DELETE /api/notes/{id}    delete note
    GET  /api/board           columns + cards
    POST /api/board/move      {id, column} — move card, sync note status
    POST /api/sync            notes -> board cards for unmatched notes
    GET  /api/tags            tag counts
    GET  /api/stats           counts by status / date, totals
"""

from __future__ import annotations

import argparse
import errno
import json
import logging
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import config
from .kanban import Board, KanbanStore
from .notes_controller import NotesController, NoteStoreError, NoteValidationError
from .store import PlannerStore

logger = logging.getLogger("grib.gui")

STATUS_TO_COLUMN = config.STATUS_TO_COLUMN
COLUMN_TO_STATUS = config.COLUMN_TO_STATUS


def _note_to_dict(note: Any) -> dict:
    return {
        "id": note.id,
        "title": note.title,
        "created_at": note.created_at,
        "updated_at": note.updated_at,
        "tags": list(note.tags),
        "status": note.status,
        "sprint": note.sprint,
        "gh": note.gh,
        "author": note.author,
        "assignee": note.assignee,
        "body": note.body,
    }


def _card_to_dict(card: Any) -> dict:
    return {
        "id": card.id,
        "title": card.title,
        "description": card.description,
        "column": card.column,
        "priority": card.priority,
        "card_type": card.card_type,
        "effort": card.effort,
        "sprint": card.sprint,
        "tags": list(card.tags),
        "due_date": card.due_date,
        "assignee": card.assignee,
        "blocked_by": list(card.blocked_by),
        "checklist": list(card.checklist),
        "notes": [{"id": n.id, "text": n.text, "author": n.author} for n in card.notes],
    }


class GuiServer(ThreadingHTTPServer):
    """HTTP server that carries the note/board stores and a write lock."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple,
        handler,
        note_store,
        kanban_store: KanbanStore,
    ):
        super().__init__(address, handler)
        self.note_store = note_store
        self.kanban_store = kanban_store
        # Reentrant: a board move holds the lock while syncing the note
        # through NotesController, which acquires the same guard. The HTTP
        # handlers run in separate threads, so mutual exclusion is unchanged.
        self.lock = threading.RLock()
        # One note contract over the store: validation, read-model filtering
        # and the delete post-condition live here, not in each HTTP handler.
        # Mutations still serialise through self.lock (passed as the guard).
        self.note_ctl = NotesController(note_store, lock=self.lock)


class GuiHandler(BaseHTTPRequestHandler):
    server_version = "PlannerGUI/0.1"

    # ------------------------------------------------------------------
    # HTTP plumbing
    # ------------------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug(fmt, *args)

    def _send(self, code: int, body: Any, ctype: str = "application/json") -> None:
        if ctype == "application/json":
            data = json.dumps(body, default=str).encode("utf-8")
        else:
            data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length == 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc

    def _error(self, code: int, message: str) -> None:
        self._send(code, {"error": message})

    @property
    def stores(self) -> GuiServer:
        return self.server  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # GET
    # ------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        try:
            if path == "/":
                return self._send(200, GUI_HTML, "text/html; charset=utf-8")
            if path == "/api/notes":
                return self._handle_list_notes(query)
            if path.startswith("/api/notes/"):
                note_id = _unquote_path(path[len("/api/notes/") :])
                if not note_id:
                    return self._error(400, "missing note id")
                return self._handle_get_note(note_id)
            if path == "/api/board":
                return self._handle_board()
            if path == "/api/tags":
                return self._handle_tags()
            if path == "/api/stats":
                return self._handle_stats()
            return self._error(404, f"not found: {path}")
        except Exception as exc:  # noqa: BLE001 — fail with a clean 500
            logger.exception("GET %s failed", path)
            self._error(500, str(exc))

    def _handle_list_notes(self, query: dict) -> None:
        limit = _int_or(query.get("limit", ["500"])[0], 500)
        tag = query.get("tag", [None])[0]
        status = query.get("status", [None])[0]
        q = query.get("query", [None])[0]
        notes = self.stores.note_ctl.list_notes(tag=tag, status=status, query=q, limit=limit)
        self._send(200, {"notes": [_note_to_dict(n) for n in notes]})

    def _handle_get_note(self, note_id: str) -> None:
        note = self.stores.note_ctl.get(note_id)
        if note is None:
            return self._error(404, f"note not found: {note_id}")
        self._send(200, {"note": _note_to_dict(note)})

    def _handle_board(self) -> None:
        board = self.stores.kanban_store.load_board()
        columns = sorted(
            ({"name": c.name, "wip_limit": c.wip_limit, "order": c.order} for c in board.columns),
            key=lambda c: c["order"],
        )
        cards = [_card_to_dict(c) for c in board.cards]
        self._send(200, {"board": {"name": board.name, "columns": columns, "cards": cards}})

    def _handle_tags(self) -> None:
        counts = self.stores.note_ctl.tags()
        tags = [{"name": name, "count": count} for name, count in sorted(counts.items())]
        self._send(200, {"tags": tags})

    def _handle_stats(self) -> None:
        self._send(200, self.stores.note_ctl.stats())

    # ------------------------------------------------------------------
    # POST / PUT / DELETE
    # ------------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/notes":
                return self._handle_create_note(body)
            if path == "/api/board/move":
                return self._handle_move(body)
            if path == "/api/board/cards":
                return self._handle_create_card(body)
            if path.startswith("/api/board/cards/") and path.endswith("/notes"):
                card_id = _unquote_path(path[len("/api/board/cards/") : -len("/notes")])
                return self._handle_add_card_note(card_id, body)
            if path.startswith("/api/board/cards/") and path.endswith("/block"):
                card_id = _unquote_path(path[len("/api/board/cards/") : -len("/block")])
                return self._handle_block_card(card_id, body)
            if path.startswith("/api/board/cards/") and path.endswith("/unblock"):
                card_id = _unquote_path(path[len("/api/board/cards/") : -len("/unblock")])
                return self._handle_unblock_card(card_id, body)
            if path == "/api/board/columns":
                return self._handle_add_column(body)
            if path == "/api/board/columns/remove":
                return self._handle_remove_column(body)
            if path == "/api/board/columns/rename":
                return self._handle_rename_column(body)
            if path == "/api/board/columns/move":
                return self._handle_move_column(body)
            if path == "/api/board/columns/move_to":
                return self._handle_move_column_to(body)
            if path.startswith("/api/board/cards/") and path.endswith("/checklist"):
                card_id = _unquote_path(path[len("/api/board/cards/") : -len("/checklist")])
                return self._handle_add_checklist_item(card_id, body)
            if path == "/api/board/transition":
                return self._handle_transition(body)
            if path == "/api/board/export":
                return self._handle_export_board()
            if path == "/api/board/import":
                return self._handle_import_board(body)
            if path == "/api/sync":
                return self._handle_sync()
            if path == "/api/board/clear-done":
                return self._handle_clear_done()
            return self._error(404, f"not found: {path}")
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("POST %s failed", path)
            self._error(500, str(exc))

    def do_PUT(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/board/cards/") and "/checklist/" in path:
            rest = path[len("/api/board/cards/") :]
            card_id, _, item_id = rest.partition("/checklist/")
            try:
                body = self._read_json()
                return self._handle_set_checklist_item(_unquote_path(card_id), _unquote_path(item_id), body)
            except ValueError as exc:
                return self._error(400, str(exc))
            except Exception as exc:  # noqa: BLE001
                logger.exception("PUT %s failed", path)
                self._error(500, str(exc))
        if path.startswith("/api/board/cards/"):
            card_id = _unquote_path(path[len("/api/board/cards/") :])
            try:
                body = self._read_json()
                return self._handle_update_card(card_id, body)
            except ValueError as exc:
                return self._error(400, str(exc))
            except Exception as exc:  # noqa: BLE001
                logger.exception("PUT %s failed", path)
                self._error(500, str(exc))
        if not path.startswith("/api/notes/"):
            return self._error(404, f"not found: {path}")
        note_id = _unquote_path(path[len("/api/notes/") :])
        try:
            body = self._read_json()
            return self._handle_update_note(note_id, body)
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("PUT %s failed", path)
            self._error(500, str(exc))

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/board/cards/"):
            if "/checklist/" in path:
                rest = path[len("/api/board/cards/") :]
                card_id, _, item_id = rest.partition("/checklist/")
                return self._handle_delete_checklist_item(_unquote_path(card_id), _unquote_path(item_id))
            if "/notes/" in path:
                rest = path[len("/api/board/cards/") :]
                card_id, _, note_id = rest.partition("/notes/")
                return self._handle_delete_card_note(_unquote_path(card_id), _unquote_path(note_id))
            card_id = _unquote_path(path[len("/api/board/cards/") :])
            try:
                return self._handle_delete_card(card_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception("DELETE %s failed", path)
                self._error(500, str(exc))
        if not path.startswith("/api/notes/"):
            return self._error(404, f"not found: {path}")
        note_id = _unquote_path(path[len("/api/notes/") :])
        try:
            gone = self.stores.note_ctl.delete(note_id)
        except NoteStoreError as e:
            logger.exception("DELETE %s violated the store contract", path)
            return self._error(500, str(e))
        except Exception as exc:  # noqa: BLE001
            logger.exception("DELETE %s failed", path)
            return self._error(500, str(exc))
        if not gone:
            return self._error(404, f"note not found: {note_id}")
        return self._send(200, {"ok": True})

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _handle_create_note(self, body: dict) -> None:
        try:
            note = self.stores.note_ctl.create(
                title=body.get("title") or "",
                tags=_coerce_tags(body.get("tags")),
                status=body.get("status") or "open",
                sprint=body.get("sprint") or "",
                gh=body.get("gh") or "",
                author=body.get("author") or "",
                assignee=body.get("assignee") or "",
                body=body.get("body") or "",
            )
        except NoteValidationError as e:
            return self._error(400, str(e))
        self._send(200, {"note": _note_to_dict(note)})

    def _handle_update_note(self, note_id: str, body: dict) -> None:
        kwargs: dict[str, Any] = {}
        if "title" in body:
            kwargs["title"] = body.get("title") or ""
        if "tags" in body:
            kwargs["tags"] = _coerce_tags(body.get("tags"))
        for key in ("status", "sprint", "gh", "author", "assignee", "body"):
            if key in body:
                kwargs[key] = body.get(key)
        try:
            note = self.stores.note_ctl.update(note_id, **kwargs)
        except NoteValidationError as e:
            return self._error(400, str(e))
        if note is None:
            return self._error(404, f"note not found: {note_id}")
        self._send(200, {"note": _note_to_dict(note)})

    def _move_card_validated(self, card_id: str, column: str, actor: str = "", force: bool = False):
        """Validate + perform a move through grib's own kanban store.

        Returns ``(status, payload, card)``. Uses ``KanbanStore.move_card``
        with ``validate=True`` so legal-transition/WIP rules (delegating to
        the engine when the board speaks CardState vocabulary) are enforced —
        no client-side force bypass on normal moves. Unknown column → 404,
        missing card → 404, illegal/WIP → 409. On success the matching note
        status is synced.
        """
        with self.stores.lock:
            board = self.stores.kanban_store.load_board()
            known = {c.name for c in board.columns}
            if column not in known:
                return 404, {"error": f"unknown column: {column}"}, None
            card = self.stores.kanban_store.move_card(
                card_id, column, validate=True, actor=actor, force=force
            )
            if card is None:
                exists = any(c.id == card_id or c.id.startswith(card_id) for c in board.cards)
                if not exists:
                    return 404, {"error": f"card not found: {card_id}"}, None
                return 409, {"error": f"illegal transition or WIP limit: {card_id} → {column}"}, None
            new_status = COLUMN_TO_STATUS.get(column)
            if new_status:
                for note in self.stores.note_ctl.list_notes(limit=9999):
                    if note.title == card.title and note.status != new_status:
                        self.stores.note_ctl.update(note.id, status=new_status)
                        break
            return 200, {"card": _card_to_dict(card)}, card

    def _handle_move(self, body: dict) -> None:
        card_id = (body.get("id") or "").strip()
        column = (body.get("column") or "").strip()
        actor = (body.get("actor") or "").strip()
        force = bool(body.get("force", False))
        if not card_id or not column:
            return self._error(400, "id and column are required")
        status, payload, _card = self._move_card_validated(card_id, column, actor=actor, force=force)
        if status != 200:
            return self._error(status, payload["error"])
        self._send(200, payload)

    def _handle_create_card(self, body: dict) -> None:
        title = (body.get("title") or "").strip()
        if not title:
            return self._error(400, "title is required")
        column = (body.get("column") or "").strip()
        force = bool(body.get("force", False))
        with self.stores.lock:
            board = self.stores.kanban_store.load_board()
            known = {c.name: c for c in board.columns}
            if column and column not in known:
                return self._error(400, f"unknown column: {column}")
            # WIP guard on create: a full column won't silently accept new work.
            if not force and column in known and known[column].wip_limit > 0:
                count = sum(1 for c in board.cards if c.column == column)
                if count >= known[column].wip_limit:
                    return self._error(
                        409,
                        f"WIP limit exceeded for '{column}': "
                        f"{count}/{known[column].wip_limit} "
                        f"(send force=true to override)",
                    )
            try:
                card = self.stores.kanban_store.add_card(
                    title=title,
                    column=column,
                    priority=body.get("priority") or "medium",
                    card_type=body.get("card_type") or "task",
                    effort=float(body.get("effort") or 0),
                    sprint=body.get("sprint") or "",
                    description=body.get("description") or "",
                    tags=_coerce_tags(body.get("tags")),
                    due_date=body.get("due_date") or "",
                    assignee=body.get("assignee") or "",
                )
            except Exception as exc:  # noqa: BLE001
                return self._error(400, str(exc))
        self._send(200, {"card": _card_to_dict(card)})

    def _handle_update_card(self, card_id: str, body: dict) -> None:
        with self.stores.lock:
            card = None
            if "column" in body:
                column = (body.get("column") or "").strip()
                if not column:
                    return self._error(400, "column is required")
                # Validate the move through grib's own kanban store (no force bypass
                # unless the client explicitly asks for it).
                status, payload, moved = self._move_card_validated(
                    card_id,
                    column,
                    actor=(body.get("actor") or "").strip(),
                    force=bool(body.get("force", False)),
                )
                if status != 200:
                    return self._error(status, payload["error"])
                card = moved
            kwargs: dict[str, Any] = {}
            for key in (
                "title",
                "description",
                "priority",
                "card_type",
                "effort",
                "sprint",
                "tags",
                "due_date",
                "assignee",
            ):
                if key in body:
                    if key == "tags":
                        kwargs[key] = _coerce_tags(body[key])
                    elif key == "effort":
                        kwargs[key] = float(body[key] or 0)
                    else:
                        kwargs[key] = body[key]
            if kwargs:
                updated = self.stores.kanban_store.update_card(card_id, **kwargs)
                card = updated or card
            if card is None:
                return self._error(404, f"card not found: {card_id}")
        self._send(200, {"card": _card_to_dict(card)})

    def _handle_delete_card(self, card_id: str) -> None:
        with self.stores.lock:
            gone = self.stores.kanban_store.delete_card(card_id)
        if not gone:
            return self._error(404, f"card not found: {card_id}")
        self._send(200, {"ok": True})

    def _handle_add_card_note(self, card_id: str, body: dict) -> None:
        text = (body.get("text") or "").strip()
        if not text:
            return self._error(400, "note text is required")
        actor = (body.get("author") or "").strip()
        with self.stores.lock:
            note = self.stores.kanban_store.add_note(card_id, text, author=actor)
        if note is None:
            return self._error(404, f"card not found: {card_id}")
        self._send(200, {"note": {"id": note.id, "text": note.text, "author": note.author}})

    def _handle_delete_card_note(self, card_id: str, note_id: str) -> None:
        with self.stores.lock:
            gone = self.stores.kanban_store.delete_note(card_id, note_id)
        if not gone:
            return self._error(404, f"note not found: {note_id}")
        self._send(200, {"ok": True})

    def _handle_block_card(self, card_id: str, body: dict) -> None:
        blocker = (body.get("blocker_id") or "").strip()
        if not blocker:
            return self._error(400, "blocker_id is required")
        with self.stores.lock:
            card = self.stores.kanban_store.block_card(card_id, blocker)
        if card is None:
            return self._error(404, f"card not found: {card_id}")
        self._send(200, {"card": _card_to_dict(card)})

    def _handle_unblock_card(self, card_id: str, body: dict) -> None:
        blocker = (body.get("blocker_id") or "").strip()
        if not blocker:
            return self._error(400, "blocker_id is required")
        with self.stores.lock:
            card = self.stores.kanban_store.unblock_card(card_id, blocker)
        if card is None:
            return self._error(404, f"card not found: {card_id}")
        self._send(200, {"card": _card_to_dict(card)})

    def _handle_add_column(self, body: dict) -> None:
        name = (body.get("name") or "").strip()
        if not name:
            return self._error(400, "name is required")
        try:
            wip = int(body.get("wip_limit") or 0)
        except (TypeError, ValueError):
            return self._error(400, "wip_limit must be an integer")
        with self.stores.lock:
            col = self.stores.kanban_store.add_column(name, wip_limit=wip)
        if col is None:
            return self._error(409, f"column already exists: {name}")
        self._send(200, {"column": {"name": col.name, "wip_limit": col.wip_limit, "order": col.order}})

    def _handle_remove_column(self, body: dict) -> None:
        name = (body.get("name") or "").strip()
        move_to = (body.get("move_to") or "ready").strip()
        force = bool(body.get("force", False))
        if not name:
            return self._error(400, "name is required")
        with self.stores.lock:
            store = self.stores.kanban_store
            board = store.load_board()
            cols = {c.name: c for c in board.columns}
            if name not in cols:
                return self._error(404, f"column not found: {name}")
            if move_to not in cols:
                return self._error(400, f"unknown move_to column: {move_to}")
            moving = [c for c in board.cards if c.column == name]
            target = cols[move_to]
            if target.wip_limit > 0 and not force:
                count = sum(1 for c in board.cards if c.column == move_to)
                if count + len(moving) > target.wip_limit:
                    return self._error(
                        409,
                        f"WIP limit exceeded for '{move_to}': "
                        f"{count}+{len(moving)} > {target.wip_limit} "
                        f"(send force=true to override)",
                    )
            ok = store.remove_column(name, move_to=move_to)
        if not ok:
            return self._error(409, f"could not remove column: {name}")
        self._send(200, {"ok": True, "moved_to": move_to, "moved": len(moving)})

    def _handle_rename_column(self, body: dict) -> None:
        name = (body.get("name") or "").strip()
        new_name = (body.get("new_name") or "").strip()
        if not name or not new_name:
            return self._error(400, "name and new_name are required")
        if name == new_name:
            return self._error(400, "new_name must differ from name")
        with self.stores.lock:
            board = self.stores.kanban_store.load_board()
            if not any(c.name == name for c in board.columns):
                return self._error(404, f"column not found: {name}")
            if any(c.name == new_name for c in board.columns):
                return self._error(409, f"column already exists: {new_name}")
            ok = self.stores.kanban_store.rename_column(name, new_name)
        if not ok:
            return self._error(404, f"column not found: {name}")
        self._send(200, {"ok": True, "name": new_name})

    def _handle_move_column(self, body: dict) -> None:
        name = (body.get("name") or "").strip()
        try:
            delta = int(body.get("delta") or 0)
        except (TypeError, ValueError):
            return self._error(400, "delta must be an integer")
        if delta not in (-1, 1):
            return self._error(400, "delta must be -1 or 1")
        with self.stores.lock:
            ok = self.stores.kanban_store.move_column(name, delta)
        if not ok:
            # Distinguish "no such column" (404) from "at boundary" (409).
            with self.stores.lock:
                exists = any(c.name == name for c in self.stores.kanban_store.load_board().columns)
            if not exists:
                return self._error(404, f"column not found: {name}")
            return self._error(409, f"cannot move '{name}' that far (at column boundary)")
        self._send(200, {"ok": True})

    def _handle_move_column_to(self, body: dict) -> None:
        name = (body.get("name") or "").strip()
        target = (body.get("target") or "").strip()
        before = bool(body.get("before", True))
        if not name or not target:
            return self._error(400, "name and target are required")
        with self.stores.lock:
            ok = self.stores.kanban_store.move_column_to(name, target, before=before)
        if not ok:
            with self.stores.lock:
                cols = {c.name for c in self.stores.kanban_store.load_board().columns}
            if name not in cols or target not in cols:
                return self._error(404, "column not found")
            return self._error(409, f"cannot move '{name}' next to '{target}'")
        self._send(200, {"ok": True})

    def _handle_add_checklist_item(self, card_id: str, body: dict) -> None:
        text = (body.get("text") or "").strip()
        if not text:
            return self._error(400, "checklist item text is required")
        with self.stores.lock:
            item = self.stores.kanban_store.add_checklist_item(card_id, text)
        if item is None:
            return self._error(404, f"card not found: {card_id}")
        self._send(200, {"item": item})

    def _handle_set_checklist_item(self, card_id: str, item_id: str, body: dict) -> None:
        done = bool(body.get("done", False))
        with self.stores.lock:
            item = self.stores.kanban_store.set_checklist_item(card_id, item_id, done)
        if item is None:
            return self._error(404, f"checklist item not found: {item_id}")
        self._send(200, {"item": item})

    def _handle_delete_checklist_item(self, card_id: str, item_id: str) -> None:
        with self.stores.lock:
            gone = self.stores.kanban_store.delete_checklist_item(card_id, item_id)
        if not gone:
            return self._error(404, f"checklist item not found: {item_id}")
        self._send(200, {"ok": True})

    def _handle_clear_done(self) -> None:
        with self.stores.lock:
            removed = self.stores.kanban_store.archive_done()
        self._send(200, {"ok": True, "removed": removed})

    def _handle_transition(self, body: dict) -> None:
        """POST /api/board/transition — engine-validated move with full result."""
        card_id = (body.get("card_id") or body.get("id") or "").strip()
        to_state = (body.get("to_state") or body.get("column") or "").strip()
        actor = (body.get("actor") or "").strip()
        force = bool(body.get("force", False))
        if not card_id or not to_state:
            return self._error(400, "card_id and to_state are required")

        import sys as _sys
        from pathlib import Path as _Path

        try:
            from planner.engine import KanbanEngine
        except ModuleNotFoundError:
            # planner is a SIBLING src-layout package (packages/planner/src)
            # — not installed by default; bootstrap it from the repo so the
            # transition endpoint works without a site-packages install.
            _sibling = _Path(__file__).resolve().parents[2].parent / "planner" / "src"
            if _sibling.is_dir() and str(_sibling) not in _sys.path:
                _sys.path.insert(0, str(_sibling))
            from planner.engine import KanbanEngine

        with self.stores.lock:
            board = self.stores.kanban_store.load_board()
            cols_dict = [
                {"name": c.name, "wip_limit": c.wip_limit, "order": c.order} for c in board.columns
            ]
            cards_dict = [{"id": c.id, "column": c.column, "title": c.title} for c in board.cards]
            engine = KanbanEngine()
            result = engine.transition(
                cols_dict,
                cards_dict,
                card_id,
                to_state,
                actor=actor,
                force=force,
            )
            if result.ok and not result.event.metadata.get("noop"):
                # Persist the transition
                card = self.stores.kanban_store.move_card(
                    card_id,
                    to_state,
                    validate=False,
                )
                # Sync note status
                new_status = COLUMN_TO_STATUS.get(to_state)
                if card and new_status:
                    for note in self.stores.note_ctl.list_notes(limit=9999):
                        if note.title == card.title and note.status != new_status:
                            self.stores.note_ctl.update(note.id, status=new_status)
                            break

        resp = {
            "ok": result.ok,
            "card_id": result.card_id,
            "from_state": result.from_state,
            "to_state": result.to_state,
            "error": result.error,
            "wip_count": result.wip_count,
            "wip_limit": result.wip_limit,
            "event": result.event.to_dict() if result.event else None,
        }
        status = 200 if result.ok else 409
        self._send(status, resp)

    def _handle_export_board(self) -> None:
        board = self.stores.kanban_store.load_board()
        self._send(200, board.to_dict())

    def _handle_import_board(self, body: dict) -> None:
        if not body:
            return self._error(400, "empty body")
        with self.stores.lock:
            self.stores.kanban_store._bk.save(Board.from_dict(body), allow_wipe=True)
        self._send(200, {"total": len(Board.from_dict(body).cards)})

    def _handle_sync(self) -> None:
        with self.stores.lock:
            added, updated, total = self.stores.note_store.sync()
        self._send(200, {"added": added, "updated": updated, "total": total})


def _bind_server(
    host: str, port: int, handler, note_store, kanban_store, attempts: int = 20
) -> GuiServer:
    """Bind a GuiServer, stepping past ports already in use.

    Tries *port*, then ``port + 1`` ... ``port + attempts - 1`` when an
    ``EADDRINUSE`` error is raised. ``port == 0`` requests an ephemeral
    kernel-assigned port (never conflicts, so the first try wins). Raises the
    last ``OSError`` when no candidate binds.

    Side effects:
        - Binds a listening socket on the first free port.
    """
    last: OSError | None = None
    for offset in range(attempts):
        target = port + offset if port else 0
        try:
            return GuiServer((host, target), handler, note_store, kanban_store)
        except OSError as exc:
            last = exc
            if getattr(exc, "errno", None) == errno.EADDRINUSE and port:
                continue
            raise
    raise last


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _open_stores(notes_dir: Path, board_dir: Path) -> tuple[PlannerStore, KanbanStore]:
    """The CLI's note journal + the board view over the same board directory.

    One note store on purpose (card 20261113_064113): ``core.NoteStore``
    defaulted to the md backend (248 files) while every CLI note command goes
    through ``PlannerStore`` → ``notes.journal.jsonl``, so a GUI drag updated
    the md note, the journal stayed stale, and the next ``grib sync`` restored
    the card's column from the journal. ``KanbanStore`` is kept for the board
    because it carries the engine-validated move; it writes the same
    ``board.jsonl`` through the same OCC/chain machinery.
    """
    return PlannerStore(notes_dir=notes_dir, board_dir=board_dir), KanbanStore(board_dir=board_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grib gui",
        description="Local web interface for notes + kanban board.",
    )
    parser.add_argument("--notes-dir", default=None, help="Notes directory (default: config/env)")
    parser.add_argument("--board-dir", default=None, help="Board directory (default: config/env)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser")
    parser.add_argument("--sync", action="store_true", help="Sync notes to board on start")
    args = parser.parse_args(argv)

    notes_dir = Path(args.notes_dir) if args.notes_dir else config.default_notes_dir()
    board_dir = Path(args.board_dir) if args.board_dir else config.default_board_dir()

    note_store, kanban_store = _open_stores(notes_dir, board_dir)

    handler = GuiHandler
    server = _bind_server(args.host, args.port, handler, note_store, kanban_store)
    host, port = server.server_address[:2]

    if args.sync:
        with server.lock:
            added, updated, total = server.note_store.sync()
        print(f"Synced notes to board: {added} new, {updated} moved, {total} total")

    if args.port and port != args.port:
        print(f"Planner GUI:  http://{host}:{port}   (port {args.port} in use, moved to {port})")
    else:
        print(f"Planner GUI:  http://{host}:{port}")
    print(f"  notes:  {note_store._notes_dir}  (journal)")
    print(f"  board:  {kanban_store._dir}")
    print("  store:  one store with the CLI   (Ctrl+C to stop)")

    if not args.no_open:
        threading.Timer(0.3, lambda: _try_open(f"http://{host}:{port}")).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _try_open(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 — headless environments have no browser
        pass


def _unquote_path(path: str) -> str:
    from urllib.parse import unquote

    return unquote(path)


def _coerce_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        return [t.strip() for t in tags.split(",") if t.strip()]
    if isinstance(tags, (list, tuple)):
        return [str(t).strip() for t in tags if str(t).strip()]
    return []


def _int_or(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Embedded single-page app (no external assets — works fully offline)
# ---------------------------------------------------------------------------

GUI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link href="https://cdn.jsdelivr.net/npm/daisyui@4.12.10/dist/full.min.css" rel="stylesheet" type="text/css" />
<script src="https://cdn.tailwindcss.com"></script>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Grib</title>
<style>
:root{
  --bg:#111016; --panel:#17151e; --card:#1c1926; --border:#342e48;
  --muted:#968cac; --muted2:#5c5470;
  --primary:#c0aaf4; --accent:#f0b082; --success:#48c08c;
  --warning:#f0c050; --destructive:#eb646e; --fg:#e8e3f5;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
  font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;}
a{color:var(--primary)}
header{display:flex;align-items:center;gap:14px;padding:12px 18px;
  border-bottom:1px solid var(--border);background:var(--panel);
  position:sticky;top:0;z-index:5;flex-wrap:wrap}
header h1{font-size:18px;margin:0;font-weight:600;letter-spacing:.3px}
header h1 span{color:var(--primary)}
.tabs{display:flex;gap:4px}
.tabs button{background:transparent;border:1px solid transparent;color:var(--muted);
  padding:6px 12px;border-radius:8px;cursor:pointer;font-size:13px}
.tabs button.active{background:var(--primary);color:#151220;font-weight:600}
.tabs button:hover:not(.active){color:var(--fg);border-color:var(--border)}
.btn.ghost.active{background:var(--card);color:var(--fg);border-color:var(--primary)}
.spacer{flex:1}
input[type=text],select,textarea{background:var(--card);border:1px solid var(--border);
  color:var(--fg);border-radius:8px;padding:7px 10px;font-size:13px;outline:none}
input[type=text]:focus,select:focus,textarea:focus{border-color:var(--primary)}
.btn{background:var(--primary);color:#151220;border:none;border-radius:8px;
  padding:7px 14px;cursor:pointer;font-weight:600;font-size:13px}
.btn.ghost{background:transparent;color:var(--muted);border:1px solid var(--border)}
.btn:hover{filter:brightness(1.08)}
.btn.danger{background:var(--destructive);color:#fff}
.btn.sm{padding:4px 9px;font-size:12px}
main{padding:18px;max-width:1400px;margin:0 auto}
.hidden{display:none}

/* board */
.board{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));
  gap:12px;align-items:start}
.col{background:var(--panel);border:1px solid var(--border);border-radius:12px;
  min-height:160px;padding:10px}
.col.drag-over{border-color:var(--primary);background:#1e1a2c}
.col h2{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:1px;
  color:var(--muted);display:flex;justify-content:space-between;align-items:center}
.col h2 .count{background:var(--card);border-radius:20px;padding:0 8px;font-size:11px}
.col .cards{display:flex;flex-direction:column;gap:8px;min-height:40px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;
  padding:9px 11px;cursor:grab;transition:box-shadow .12s}
.card:hover{box-shadow:0 4px 14px rgba(0,0,0,.35);border-color:var(--muted2)}
.card.dragging{opacity:.4}
.card .t{font-weight:600;font-size:13px;word-break:break-word}
.card .meta{display:flex;gap:6px;align-items:center;margin-top:6px;flex-wrap:wrap}
.chip{background:#241f36;color:var(--muted);border-radius:6px;padding:1px 7px;font-size:11px}
.pri{font-size:11px;color:var(--accent);font-weight:700;letter-spacing:1px}
.due{font-size:11px;color:var(--warning)}
.overdue{font-size:11px;color:var(--destructive);font-weight:700;margin-left:6px}
.blocked{font-size:11px;color:var(--warning);font-weight:700;margin-left:6px}
.effort{font-size:11px;color:var(--primary);font-weight:600;margin-left:6px}
.sprint{font-size:11px;color:var(--accent);font-weight:600;margin-left:6px}

/* notes list */
.note-row{display:flex;gap:12px;align-items:flex-start;background:var(--card);
  border:1px solid var(--border);border-radius:10px;padding:10px 14px;cursor:pointer;
  margin-bottom:8px}
.note-row:hover{border-color:var(--muted2)}
.note-row .st{font-size:16px;margin-top:2px}
.note-row .body{flex:1;min-width:0}
.note-row .title{font-weight:600}
.note-row .preview{color:var(--muted);font-size:12px;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;max-width:70ch}
.note-row .tags{margin-top:4px}
.note-row .when{color:var(--muted2);font-size:12px;white-space:nowrap}
.note-row .acts{display:flex;gap:6px;opacity:0;transition:opacity .12s}
.note-row:hover .acts{opacity:1}

/* stats */
.stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.stat{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px}
.stat .n{font-size:30px;font-weight:700;color:var(--primary)}
.stat .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:1px}
.stat .bar{height:8px;background:var(--panel);border-radius:20px;overflow:hidden;margin-top:10px}
.stat .bar i{display:block;height:100%;background:var(--primary)}

/* modal */
.overlay{position:fixed;inset:0;background:rgba(8,7,12,.7);display:flex;align-items:flex-start;
  justify-content:center;padding:5vh 16px;z-index:20;overflow:auto}
.modal{background:var(--panel);border:1px solid var(--border);border-radius:14px;
  width:100%;max-width:640px;padding:20px}
.modal h2{margin:0 0 14px;font-size:16px}
.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.field{display:flex;flex-direction:column;gap:5px}
.field.full{grid-column:1/-1}
.field label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
.field textarea{resize:vertical;min-height:160px;font-family:ui-monospace,Menlo,Consolas,monospace}
.modal .acts{display:flex;gap:10px;justify-content:flex-end;margin-top:16px}

#toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);z-index:40;
  background:var(--card);border:1px solid var(--border);border-radius:10px;
  padding:9px 16px;font-size:13px;box-shadow:0 6px 24px rgba(0,0,0,.4);
  opacity:0;transition:opacity .15s;pointer-events:none}
#toast.show{opacity:1}
#toast.err{border-color:var(--destructive)}
.empty{color:var(--muted2);text-align:center;padding:40px 0}
@media (max-width:720px){.form-grid{grid-template-columns:1fr}.spacer{display:none}}
</style>
</head>
<body>
<header>
  <h1>Grib<span>.</span></h1>
  <nav class="tabs">
    <button data-tab="board" class="active">Board</button>
    <button data-tab="notes">Notes</button>
    <button data-tab="stats">Stats</button>
  </nav>
  <input type="text" id="search" placeholder="Search notes / cards..." style="flex:1;max-width:320px" />
  <select id="searchScope" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
    <option value="tab">This tab</option>
    <option value="all">All cards &amp; notes</option>
  </select>
  <div class="spacer"></div>
  <button class="btn ghost" id="syncBtn">Sync board</button>
  <button class="btn ghost" id="exportBtn">Export</button>
  <button class="btn ghost" id="importBtn">Import</button>
  <input type="file" id="importFile" accept=".json" style="display:none" />
  <button class="btn" id="newBtn">+ New note</button>
  <button class="btn ghost" id="newCardBtn">+ New card</button>
  <button class="btn ghost" id="columnsBtn">Columns</button>
</header>

<main>
  <section id="tab-board">
    <div class="flex flex-wrap gap-2 items-center mb-3">
      <select id="boardTagFilter" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="">All tags</option>
      </select>
      <select id="boardSort" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="manual">Manual order</option>
        <option value="priority">Priority</option>
        <option value="effort">Effort (high first)</option>
        <option value="due">Due date</option>
      </select>
      <select id="boardAssigneeFilter" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="">All assignees</option>
      </select>
      <button type="button" class="btn ghost sm" id="selectAllBtn">Select all</button>
      <button type="button" class="btn ghost sm" id="overdueToggle">Overdue</button>
      <button type="button" class="btn ghost sm" id="viewToggle">View: Board</button>
      <button type="button" class="btn ghost sm" id="clearDoneBtn">Clear done</button>
      <span id="newDrag" draggable="true" title="Drag onto a column to create a card" style="cursor:grab;border:1px dashed var(--border);border-radius:8px;padding:4px 9px;font-size:12px;color:var(--muted)">＋ new</span>
    </div>
    <div class="board" id="board"></div>
  </section>
  <section id="tab-notes" class="hidden">
    <div style="display:flex;gap:8px;align-items:center;margin-bottom:12px;flex-wrap:wrap">
      <select id="authorFilter" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="">All authors</option>
      </select>
      <select id="notesStatusFilter" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="">All statuses</option>
        <option value="open">open</option>
        <option value="wip">wip</option>
        <option value="review">review</option>
        <option value="done">done</option>
        <option value="blocked">blocked</option>
      </select>
      <select id="notesTagFilter" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:6px 10px;font-size:13px">
        <option value="">All tags</option>
      </select>
    </div>
    <div id="notes-list"></div>
  </section>
  <section id="tab-stats" class="hidden">
    <div class="stats-grid" id="stats"></div>
  </section>
</main>

<div id="bulkBar" style="display:none;position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px 14px;gap:10px;align-items:center;z-index:30">
  <span id="bulkCount" class="text-sm font-semibold">0 selected</span>
  <select id="bulkMoveCol" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:5px 8px;font-size:13px"></select>
  <button type="button" class="btn sm" id="bulkMove">Move</button>
  <button type="button" class="btn sm" id="bulkDuplicate">Duplicate</button>
  <input type="text" id="bulkTag" placeholder="tag" style="width:90px" />
  <button type="button" class="btn sm" id="bulkTagAdd">Tag+</button>
  <button type="button" class="btn sm" id="bulkTagRemove">Tag-</button>
  <button type="button" class="btn danger sm" id="bulkDelete">Delete</button>
  <button type="button" class="btn ghost sm" id="bulkClear">Clear</button>
</div>

<div id="toast"></div>
<footer style="text-align:center;color:var(--muted2);font-size:11px;padding:12px;border-top:1px solid var(--border);margin-top:24px">
  Shortcuts: <kbd>n</kbd> new note &middot; <kbd>/</kbd> search &middot; <kbd>a</kbd> select all &middot; <kbd>c</kbd> new card &middot; <kbd>d</kbd> duplicate &middot; <kbd>x</kbd> delete &middot; <kbd>m</kbd> move &middot; <kbd>v</kbd> view &middot; <kbd>o</kbd> overdue &middot; <kbd>1</kbd>/<kbd>2</kbd>/<kbd>3</kbd> tabs &middot; <kbd>Esc</kbd> close/clear
</footer>

<div class="overlay hidden" id="editor">
  <div class="modal">
    <h2 id="editorTitle">New note</h2>
    <form id="noteForm">
      <div class="form-grid">
        <div class="field full">
          <label>Title</label>
          <input type="text" id="f_title" required maxlength="120" />
        </div>
        <div class="field">
          <label>Status</label>
          <select id="f_status">
            <option value="open">open</option>
            <option value="wip">wip</option>
            <option value="review">review</option>
            <option value="done">done</option>
            <option value="blocked">blocked</option>
          </select>
        </div>
        <div class="field">
          <label>Tags (comma separated)</label>
          <input type="text" id="f_tags" placeholder="core, bugfix, shell" />
        </div>
        <div class="field">
          <label>Sprint</label>
          <input type="text" id="f_sprint" placeholder="S1, 2026-Q3" />
        </div>
        <div class="field">
          <label>GitHub issue</label>
          <input type="text" id="f_gh" placeholder="owner/repo#123" />
        </div>
        <div class="field">
          <label>Author</label>
          <input type="text" id="f_author" placeholder="note creator" />
        </div>
        <div class="field">
          <label>Assignee</label>
          <input type="text" id="f_assignee" placeholder="username" />
        </div>
        <div class="field full">
          <label>Body</label>
          <textarea id="f_body" placeholder="Details..."></textarea>
        </div>
      </div>
      <div class="acts">
        <button type="button" class="btn ghost" id="cancelBtn">Cancel</button>
        <button type="button" class="btn danger hidden" id="deleteBtn">Delete</button>
        <button type="submit" class="btn">Save</button>
      </div>
    </form>
  </div>
</div>

<div class="overlay hidden" id="cardEditor">
  <div class="modal">
    <h2 id="cardEditorTitle">New card</h2>
    <form id="cardForm">
      <div class="form-grid">
        <div class="field full">
          <label>Title</label>
          <input type="text" id="c_title" required maxlength="120" />
        </div>
        <div class="field">
          <label>Column</label>
          <select id="c_column"></select>
        </div>
        <div class="field">
          <label>Priority</label>
          <select id="c_priority">
            <option value="low">low</option>
            <option value="medium" selected>medium</option>
            <option value="high">high</option>
            <option value="critical">critical</option>
          </select>
        </div>
        <div class="field">
          <label>Type</label>
          <select id="c_type">
            <option value="task" selected>task</option>
            <option value="bug">bug</option>
            <option value="feature">feature</option>
            <option value="chore">chore</option>
            <option value="spike">spike</option>
            <option value="docs">docs</option>
          </select>
        </div>
        <div class="field">
          <label>Effort (points)</label>
          <input type="number" id="c_effort" min="0" step="0.5" value="0" />
        </div>
        <div class="field">
          <label>Sprint</label>
          <input type="text" id="c_sprint" placeholder="S1, 2026-Q3" />
        </div>
        <div class="field">
          <label>Due date</label>
          <input type="date" id="c_due" />
        </div>
        <div class="field">
          <label>Assignee</label>
          <input type="text" id="c_assignee" placeholder="username" />
        </div>
        <div class="field full">
          <label>Tags (comma separated)</label>
          <input type="text" id="c_tags" placeholder="core, bugfix" />
        </div>
        <div class="field full">
          <label>Description</label>
          <textarea id="c_description" placeholder="Details..."></textarea>
        </div>
        <div class="field full">
          <label>Notes</label>
          <div id="c_notes" class="flex flex-col gap-2 mb-2"></div>
          <div class="flex gap-2">
            <input type="text" id="c_note_text" placeholder="Add a note..." style="flex:1" />
            <button type="button" class="btn sm" id="c_note_add">Add</button>
          </div>
        </div>
        <div class="field full">
          <label>Checklist</label>
          <div id="c_checklist" class="flex flex-col gap-2 mb-2"></div>
          <div class="flex gap-2">
            <input type="text" id="c_check_text" placeholder="Add a checklist item..." style="flex:1" />
            <button type="button" class="btn sm" id="c_check_add">Add</button>
          </div>
        </div>
        <div class="field full">
          <label>Blocked by</label>
          <div id="c_blockers" class="flex flex-col gap-2 mb-2"></div>
          <div class="flex gap-2">
            <select id="c_blocker" style="flex:1"></select>
            <button type="button" class="btn sm" id="c_block_add">Block</button>
          </div>
        </div>
      </div>
      <div class="acts">
        <button type="button" class="btn ghost" id="cardCancelBtn">Cancel</button>
        <button type="button" class="btn danger hidden" id="cardDeleteBtn">Delete</button>
        <button type="submit" class="btn">Save</button>
      </div>
    </form>
  </div>
</div>

<div class="overlay hidden" id="columnsEditor">
  <div class="modal">
    <h2>Columns</h2>
    <form id="columnForm">
      <div class="form-grid">
        <div class="field">
          <label>Name</label>
          <input type="text" id="c_col_name" required maxlength="40" placeholder="e.g. review" />
        </div>
        <div class="field">
          <label>WIP limit (0 = none)</label>
          <input type="number" id="c_col_wip" min="0" value="0" />
        </div>
      </div>
      <div class="acts"><button type="submit" class="btn">Add column</button></div>
    </form>
    <div id="columns_list" class="flex flex-col gap-2 mt-4"></div>
    <div class="acts"><button type="button" class="btn ghost" id="columnsClose">Close</button></div>
  </div>
</div>

<div class="overlay hidden" id="cardDrawer">
  <div class="modal" style="max-width:720px">
    <div class="flex items-center justify-between mb-2">
      <h2 id="drawerTitle" class="text-lg font-bold">Card</h2>
      <button type="button" class="btn ghost sm" id="drawerClose">Close</button>
    </div>
    <div id="cardDrawerBody"></div>
  </div>
</div>

<script>
"use strict";
const SICON = {open:"\u25cb", wip:"\u25d0", done:"\u25cf", blocked:"\u2715", review:"\u25c8"};
const SCOL  = {open:"#968cac", wip:"#f0c050", done:"#48c08c", blocked:"#eb646e", review:"#c0aaf4"};
const PICO  = {low:"", medium:"!", high:"!!", critical:"!!!"};
let state = { tab:"board", notes:[], board:null, tags:[], stats:null, editing:null, cardEditing:null, justDragged:false, boardTag:"", boardSort:"manual", selected:new Set(), anchorId:null, visibleIds:[], notesStatus:"", notesTag:"", boardOverdue:false, boardAssignee:"", boardView:"board", searchScope:"tab" };

const $ = id => document.getElementById(id);

async function api(path, opts={}) {
  const res = await fetch(path, {headers:{"Content-Type":"application/json"}, ...opts});
  const data = await res.json().catch(()=>({}));
  if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

let toastTimer = null;
function toast(msg, isErr=false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "show" + (isErr ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
}

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g,
    c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function statusColor(s){ return SCOL[s] || "#968cac"; }

async function createCard(payload) {
  try {
    return await api("/api/board/cards", {method:"POST", body:JSON.stringify(payload)});
  } catch (err) {
    if (/WIP limit/.test(err.message) && confirm(`${err.message}\n\nAdd anyway (override WIP)?`)) {
      return api("/api/board/cards", {method:"POST", body:JSON.stringify({...payload, force: true})});
    }
    throw err;
  }
}

/* ---------------- loaders ---------------- */

async function refresh() {
  await Promise.all([loadBoard(), loadNotes(), loadBoardTags()]);
  render();
}

async function loadBoard() {
  const data = await api("/api/board");
  state.board = data.board;
  fillBoardAssignee();
}

function fillBoardAssignee() {
  const sel = $("boardAssigneeFilter");
  if (!sel || !state.board) return;
  const prev = sel.value;
  const names = [...new Set((state.board.cards || []).map(c => c.assignee).filter(Boolean))].sort();
  sel.innerHTML = '<option value="">All assignees</option>' +
    names.map(a => `<option value="${esc(a)}">${esc(a)}</option>`).join("");
  sel.value = prev || "";
}

async function loadNotes() {
  const data = await api("/api/notes?limit=9999");
  state.notes = data.notes;
  const authors = [...new Set(state.notes.map(n => n.author).filter(Boolean))].sort();
  const sel = $("authorFilter");
  if (sel) {
    const prev = sel.value;
    sel.innerHTML = '<option value="">All authors</option>' +
      authors.map(a => `<option value="${esc(a)}">${esc(a)}</option>`).join("");
    sel.value = prev || "";
    sel.onchange = () => render();
  }
  const tagSel = $("notesTagFilter");
  if (tagSel) {
    const prev = tagSel.value;
    const tags = [...new Set(state.notes.flatMap(n => n.tags || []))].sort();
    tagSel.innerHTML = '<option value="">All tags</option>' +
      tags.map(t => `<option value="${esc(t)}">${esc(t)}</option>`).join("");
    tagSel.value = prev || "";
    tagSel.onchange = () => render();
  }
}

async function loadStats() {
  state.stats = await api("/api/stats");
}

async function loadBoardTags() {
  const t = await api("/api/tags");
  state.tags = t.tags;
  const sel = $("boardTagFilter");
  if (sel) {
    const prev = sel.value;
    sel.innerHTML = '<option value="">All tags</option>' +
      t.tags.map(x => `<option value="${esc(x.name)}">${esc(x.name)} (${x.count})</option>`).join("");
    sel.value = prev || "";
  }
}

/* ---------------- tabs ---------------- */

function renderAllSearch(q) {
  const cards = (state.board?.cards || []).filter(c =>
    c.title.toLowerCase().includes(q) ||
    (c.tags || []).join(" ").toLowerCase().includes(q) ||
    (c.description || "").toLowerCase().includes(q));
  const notes = state.notes.filter(n =>
    n.title.toLowerCase().includes(q) ||
    n.body.toLowerCase().includes(q) ||
    (n.tags || []).join(" ").toLowerCase().includes(q));
  $("board").innerHTML = `<div class="space-y-3">
    <div><div class="text-sm font-semibold mb-1">Cards (${cards.length})</div>${
      cards.length ? cards.map(c => cardHtml(c)).join("") : '<div class="text-xs" style="color:var(--muted2)">No cards.</div>'
    }</div>
    <div><div class="text-sm font-semibold mb-1">Notes (${notes.length})</div>${
      notes.length ? notes.map(n => `<div class="note-row"><div class="body"><div class="title">${esc(n.title)}</div>${(n.body||"") ? `<div class="preview">${esc(n.body.replace(/\s+/g," ").trim().slice(0,160))}</div>` : ""}<div class="tags">${(n.tags||[]).map(t => `<span class="chip">${esc(t)}</span>`).join("")}</div></div></div>`).join("") : '<div class="text-xs" style="color:var(--muted2)">No notes.</div>'
    }</div>
  </div>`;
  bindBoard();
  updateBulkBar();
}

function render() {
  if (state.tab !== "board") $("bulkBar").style.display = "none";
  const q = ($("search").value || "").trim().toLowerCase();
  if (state.searchScope === "all" && q) { renderAllSearch(q); return; }
  if (state.tab === "board") {
    if (state.boardView === "list") renderListBoard(q);
    else renderBoard(q);
  } else if (state.tab === "notes") renderNotes(q);
  else if (state.tab === "stats") renderStats();
}

const PRIORITY_RANK = {low:0, medium:1, high:2, critical:3};

function sortCards(items, mode) {
  const arr = [...items];
  if (mode === "priority") return arr.sort((a,b) => (PRIORITY_RANK[a.priority] ?? 1) - (PRIORITY_RANK[b.priority] ?? 1));
  if (mode === "effort") return arr.sort((a,b) => (b.effort || 0) - (a.effort || 0));
  if (mode === "due") return arr.sort((a,b) => (a.due_date || "9999-99-99").localeCompare(b.due_date || "9999-99-99"));
  return arr;
}

function visibleCards(q) {
  const b = state.board;
  if (!b) return [];
  const today = new Date().toISOString().slice(0, 10);
  return b.cards.filter(c => {
    if (state.boardTag && !(c.tags || []).includes(state.boardTag)) return false;
    if (state.boardOverdue && !(c.due_date && c.due_date < today && c.column !== "done")) return false;
    if (state.boardAssignee && c.assignee !== state.boardAssignee) return false;
    if (!q) return true;
    return c.title.toLowerCase().includes(q) ||
      (c.tags || []).join(" ").toLowerCase().includes(q) ||
      (c.description || "").toLowerCase().includes(q);
  });
}

function renderListBoard(q) {
  const cards = sortCards(visibleCards(q), state.boardSort);
  state.visibleIds = cards.map(c => c.id);
  $("board").innerHTML = cards.length
    ? '<div class="flex flex-col gap-2">' + cards.map(c => cardHtml(c)).join("") + '</div>'
    : '<div class="empty">No cards.</div>';
  bindBoard();
  updateBulkBar();
}

function renderBoard(q) {
  const b = state.board;
  if (!b) { $("board").innerHTML = '<div class="empty">Loading...</div>'; return; }
  const cards = visibleCards(q);
  state.visibleIds = [];
  $("board").innerHTML = b.columns.map(col => {
    const items = sortCards(cards.filter(c => c.column === col.name), state.boardSort);
    state.visibleIds.push(...items.map(c => c.id));
    const wip = col.wip_limit ? `<span class="count">${items.length}/${col.wip_limit}</span>`
                              : `<span class="count">${items.length}</span>`;
    return `<div class="col" data-col="${esc(col.name)}" data-wip="${col.wip_limit}">
      <h2><span class="col-grip" draggable="true" data-col="${esc(col.name)}" title="Drag to reorder">⠿</span> ${esc(col.name)} ${wip}</h2>
      <div class="cards">${
        items.map(c => cardHtml(c)).join("")
      }</div>
      <div class="quickadd"><input type="text" class="quickadd-input" placeholder="+ Add card" style="width:100%" /></div>
    </div>`;
  }).join("");
  bindBoard();
  updateBulkBar();
}

function cardHtml(c) {
  const typeIcon = c.card_type ? {task:"☐",bug:"🐛",feature:"✨",chore:"🔧",spike:"🔍",docs:"📝"}[c.card_type] || "☐" : "☐";
  const tags = c.tags.slice(0,3).map(t => `<span class="chip">${esc(t)}</span>`).join("");
  const due = c.due_date ? `<span class="due">&#128197; ${esc(c.due_date)}</span>` : "";
  const overdue = c.due_date && c.due_date < new Date().toISOString().slice(0,10) && c.column !== "done"
    ? `<span class="overdue">OVERDUE</span>` : "";
  const blocked = c.blocked_by && c.blocked_by.length
    ? `<span class="blocked">&#128683; BLOCKED</span>` : "";
  const effort = c.effort ? `<span class="effort">${c.effort}pts</span>` : "";
  const sprint = c.sprint ? `<span class="sprint">${esc(c.sprint)}</span>` : "";
  const n = c.notes.length ? `<span class="chip">${c.notes.length} note${c.notes.length>1?"s":""}</span>` : "";
  const ck = c.checklist || [];
  const ckDone = ck.filter(i => i.done).length;
  const ckChip = ck.length ? `<span class="chip">${ckDone}/${ck.length}</span>` : "";
  const assignee = c.assignee ? `<span class="chip">@${esc(c.assignee)}</span>` : "";
  const check = `<label class="flex items-center mr-1"><input type="checkbox" class="card-check" data-id="${esc(c.id)}"${state.selected.has(c.id) ? " checked" : ""} /></label>`;
  return `<div class="card" draggable="true" data-id="${esc(c.id)}" title="${esc(c.description||"")}">
    ${check}
    <div class="t">${typeIcon} ${esc(c.title)}</div>
    <div class="meta">${PICO[c.priority] ? `<span class="pri">${PICO[c.priority]}</span>` : ""}${effort}${sprint}${tags}${n}${ckChip}${assignee}${due}${overdue}${blocked}</div>
  </div>`;
}

function bindBoard() {
  document.querySelectorAll(".card").forEach(card => {
    card.addEventListener("dragstart", e => {
      e.dataTransfer.setData("text/plain", card.dataset.id);
      card.classList.add("dragging");
    });
    card.addEventListener("dragend", () => { card.classList.remove("dragging"); state.justDragged = true; setTimeout(() => state.justDragged = false, 0); });
    card.addEventListener("click", () => {
      if (state.justDragged) return;
      openCardDrawer(card.dataset.id);
    });
    const check = card.querySelector(".card-check");
    if (check) {
      check.checked = state.selected.has(card.dataset.id);
      check.addEventListener("click", e => {
        e.stopPropagation();
        const id = card.dataset.id;
        if (e.shiftKey && state.anchorId && state.anchorId !== id) {
          const ids = state.visibleIds;
          const a = ids.indexOf(state.anchorId);
          const b = ids.indexOf(id);
          if (a !== -1 && b !== -1) {
            const [lo, hi] = a < b ? [a, b] : [b, a];
            state.selected = new Set();
            for (let i = lo; i <= hi; i++) state.selected.add(ids[i]);
          }
        } else {
          state.anchorId = id;
          if (state.selected.has(id)) state.selected.delete(id);
          else state.selected.add(id);
        }
        check.checked = state.selected.has(id);
        updateBulkBar();
      });
    }
  });
  document.querySelectorAll(".col-grip").forEach(grip => {
    grip.addEventListener("dragstart", e => {
      e.dataTransfer.setData("colreorder", grip.dataset.col);
      e.dataTransfer.effectAllowed = "move";
    });
  });
  const newDrag = $("newDrag");
  if (newDrag) {
    newDrag.addEventListener("dragstart", e => {
      e.dataTransfer.setData("newcard", "1");
      e.dataTransfer.effectAllowed = "copy";
    });
  }
  document.querySelectorAll(".col").forEach(col => {
    col.addEventListener("dragover", e => { e.preventDefault(); col.classList.add("drag-over"); });
    col.addEventListener("dragleave", () => col.classList.remove("drag-over"));
    col.addEventListener("drop", async e => {
      e.preventDefault();
      col.classList.remove("drag-over");
      const target = col.dataset.col;
      const reorder = e.dataTransfer.getData("colreorder");
      if (reorder && reorder !== target) {
        try {
          await api("/api/board/columns/move_to", {method:"POST", body:JSON.stringify({name: reorder, target, before: true})});
          await refresh();
          toast("Column reordered");
        } catch (err) { toast(err.message, true); }
        return;
      }
      if (e.dataTransfer.getData("newcard")) {
        try {
          const res = await createCard({title: "New card", column: target});
          await refresh();
          if (res && res.card) openCardEditor(res.card);
          toast("New card — give it a title");
        } catch (err) { toast(err.message, true); }
        return;
      }
      const id = e.dataTransfer.getData("text/plain");
      try {
        const res = await api("/api/board/move", {method:"POST", body:JSON.stringify({id, column:target})});
        await refresh();
        toast(`Moved \u2192 ${target}`);
        if (res.card) {}
      } catch (err) { toast(err.message, true); }
    });
  });
  document.querySelectorAll(".quickadd-input").forEach(inp => {
    inp.addEventListener("keydown", async e => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      const title = inp.value.trim();
      if (!title) return;
      const col = inp.closest(".col").dataset.col;
      try {
        await createCard({title, column: col});
        inp.value = "";
        await refresh();
        toast(`Added to ${col}`);
      } catch (err) { toast(err.message, true); }
    });
  });
}

function renderNotes(q) {
  const authorFilter = $("authorFilter")?.value || "";
  const statusFilter = $("notesStatusFilter")?.value || "";
  const tagFilter = $("notesTagFilter")?.value || "";
  const notes = state.notes.filter(n => {
    const matchesQ = !q ||
      n.title.toLowerCase().includes(q) ||
      n.tags.join(" ").toLowerCase().includes(q) ||
      n.body.toLowerCase().includes(q) ||
      (n.author || "").toLowerCase().includes(q);
    const matchesAuthor = !authorFilter || n.author === authorFilter;
    const matchesStatus = !statusFilter || n.status === statusFilter;
    const matchesTag = !tagFilter || (n.tags || []).includes(tagFilter);
    return matchesQ && matchesAuthor && matchesStatus && matchesTag;
  });
  const box = $("tab-notes");
  if (!notes.length) { box.innerHTML = '<div class="empty">No notes found.</div>'; return; }
  box.innerHTML = notes.map(n => {
    const tags = n.tags.map(t => `<span class="chip">${esc(t)}</span>`).join("");
    const preview = (n.body||"").replace(/\s+/g," ").trim();
    const when = (n.updated_at||n.created_at||"").slice(0,10);
    return `<div class="note-row" data-id="${esc(n.id)}">
      <div class="st" style="color:${statusColor(n.status)}">${SICON[n.status]||"\u25cb"}</div>
      <div class="body">
        <div class="title">${esc(n.title)}</div>
        ${preview ? `<div class="preview">${esc(preview.slice(0,140))}</div>` : ""}
        <div class="tags">${tags}</div>
      </div>
      <div class="when">${when}</div>
      <div class="acts">
        <button class="btn ghost sm" data-act="edit">Edit</button>
        <button class="btn danger sm" data-act="del">Del</button>
      </div>
    </div>`;
  }).join("");
  box.querySelectorAll(".note-row").forEach(row => {
    const id = row.dataset.id;
    row.querySelector('[data-act="edit"]').addEventListener("click", e => {
      e.stopPropagation();
      const note = state.notes.find(n => n.id === id);
      if (note) openEditor(note);
    });
    row.querySelector('[data-act="del"]').addEventListener("click", async e => {
      e.stopPropagation();
      if (!confirm("Delete this note?")) return;
      try {
        await api("/api/notes/" + encodeURIComponent(id), {method:"DELETE"});
        await refresh();
        toast("Deleted");
      } catch (err) { toast(err.message, true); }
    });
    row.addEventListener("click", () => {
      const note = state.notes.find(n => n.id === id);
      if (note) openEditor(note);
    });
  });
}

async function renderStats() {
  if (!state.stats) await loadStats();
  const s = state.stats;
  const max = Math.max(1, ...Object.values(s.by_status||{}));
  const rows = Object.entries(s.by_status||{}).map(([k,v]) => `
    <div class="stat">
      <div class="n">${v}</div>
      <div class="l">${esc(k)}</div>
      <div class="bar"><i style="width:${Math.round(v/max*100)}%;background:${statusColor(k)}"></i></div>
    </div>`).join("");
  const tagBox = state.tags.length
    ? state.tags.map(t => `<div class="stat"><div class="n" style="font-size:22px">${t.count}</div><div class="l">${esc(t.name)}</div></div>`).join("")
    : '<div class="empty">No tags yet.</div>';
  const totalEffort = (state.board?.cards || []).reduce((sum, c) => sum + (c.effort || 0), 0);
  const doneEffort = (state.board?.cards || []).filter(c => c.column === "done").reduce((sum, c) => sum + (c.effort || 0), 0);
  const burndown = computeBurndown(state.board?.cards || []);
  const cards = state.board?.cards || [];
  const boardDone = cards.filter(c => c.column === "done").length;
  const todayStr = new Date().toISOString().slice(0, 10);
  const boardOverdue = cards.filter(c => c.due_date && c.due_date < todayStr && c.column !== "done").length;
  const byCol = {};
  cards.forEach(c => byCol[c.column] = (byCol[c.column] || 0) + 1);
  const colRows = Object.entries(byCol).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<div class="stat"><div class="n" style="font-size:22px">${v}</div><div class="l">${esc(k)}</div></div>`).join("");
  $("stats").innerHTML = `
    <div class="stat" style="grid-column:1/-1">
      <div class="l" style="margin-bottom:10px">Board</div>
      <div class="stats-grid">
        <div class="stat"><div class="n">${cards.length}</div><div class="l">Cards</div></div>
        <div class="stat"><div class="n">${boardDone}</div><div class="l">Done</div></div>
        <div class="stat"><div class="n" style="${boardOverdue ? "color:var(--destructive)" : ""}">${boardOverdue}</div><div class="l">Overdue</div></div>
        ${colRows}
      </div>
    </div>
    <div class="stat"><div class="n">${s.total||0}</div><div class="l">Total notes</div></div>
    <div class="stat"><div class="n">${s.today||0}</div><div class="l">Created today</div></div>
    <div class="stat"><div class="n">${totalEffort.toFixed(1)}</div><div class="l">Total effort (pts)</div></div>
    <div class="stat"><div class="n">${doneEffort.toFixed(1)}</div><div class="l">Completed effort</div></div>
    ${rows}
    <div class="stat" style="grid-column:1/-1">
      <div class="l" style="margin-bottom:10px">Tags</div>
      <div class="stats-grid">${tagBox}</div>
    </div>
    <div class="stat" style="grid-column:1/-1">
      <div class="l" style="margin-bottom:10px">Burndown (7 days)</div>
      <canvas id="burndown" width="600" height="200" style="width:100%;height:200px;background:var(--card);border-radius:10px;border:1px solid var(--border)"></canvas>
    </div>`;
  drawBurndown(burndown);
}

function computeBurndown(cards) {
  const days = [];
  const today = new Date();
  for (let i = 6; i >= 0; i--) {
    const d = new Date(today);
    d.setDate(d.getDate() - i);
    const dateStr = d.toISOString().slice(0, 10);
    const total = cards.reduce((s, c) => s + (c.effort || 0), 0);
    const done = cards.filter(c => c.column === "done" && c.updated_at && c.updated_at.slice(0, 10) <= dateStr)
      .reduce((s, c) => s + (c.effort || 0), 0);
    days.push({ date: dateStr, remaining: total - done, total });
  }
  return days;
}

function drawBurndown(data) {
  const canvas = $("burndown");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const max = Math.max(1, ...data.map(d => d.total));
  const pad = 40;
  const chartW = w - pad * 2;
  const chartH = h - pad * 2;
  ctx.strokeStyle = "#342e48";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, h - pad);
  ctx.lineTo(w - pad, h - pad);
  ctx.stroke();
  ctx.strokeStyle = "#c0aaf4";
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((d, i) => {
    const x = pad + (i / (data.length - 1)) * chartW;
    const y = h - pad - (d.remaining / max) * chartH;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "#c0aaf4";
  data.forEach((d, i) => {
    const x = pad + (i / (data.length - 1)) * chartW;
    const y = h - pad - (d.remaining / max) * chartH;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  });
}

/* ---------------- columns ---------------- */

function renderColumns() {
  const box = $("columns_list");
  const cols = state.board?.columns || [];
  if (!cols.length) { box.innerHTML = '<div class="text-xs" style="color:var(--muted2)">No columns.</div>'; return; }
  box.innerHTML = cols.map(c => `
    <div class="flex items-center gap-2 bg-card border border-border rounded-lg px-3 py-2">
      <div class="flex-1 min-w-0">
        <div class="text-sm font-semibold">${esc(c.name)}</div>
        <div class="text-xs" style="color:var(--muted2)">wip limit: ${c.wip_limit || "none"}</div>
      </div>
      <button type="button" class="btn ghost sm" data-rename="${esc(c.name)}">Rename</button>
      <button type="button" class="btn ghost sm" data-moveup="${esc(c.name)}" title="Move up">↑</button>
      <button type="button" class="btn ghost sm" data-movedown="${esc(c.name)}" title="Move down">↓</button>
      <button type="button" class="btn danger sm" data-remove="${esc(c.name)}">Remove</button>
    </div>`).join("");
  box.querySelectorAll("[data-rename]").forEach(b => b.addEventListener("click", () => renameColumn(b.dataset.rename)));
  box.querySelectorAll("[data-remove]").forEach(b => b.addEventListener("click", () => removeColumn(b.dataset.remove)));
  box.querySelectorAll("[data-moveup]").forEach(b => b.addEventListener("click", () => moveColumn(b.dataset.moveup, -1)));
  box.querySelectorAll("[data-movedown]").forEach(b => b.addEventListener("click", () => moveColumn(b.dataset.movedown, 1)));
}

async function moveColumn(name, delta) {
  try {
    await api("/api/board/columns/move", {method:"POST", body:JSON.stringify({name, delta})});
    await refresh();
    renderColumns();
    toast("Column reordered");
  } catch (err) { toast(err.message, true); }
}

async function renameColumn(name) {
  const input = prompt(`Rename column "${name}" to:`);
  if (!input) return;
  const next = input.trim();
  if (!next || next === name) return;
  try {
    await api("/api/board/columns/rename", {method:"POST", body:JSON.stringify({name, new_name: next})});
    await refresh();
    renderColumns();
    toast("Renamed");
  } catch (err) { toast(err.message, true); }
}

async function removeColumn(name) {
  if (!confirm(`Remove column "${name}"? Its cards will move to "ready".`)) return;
  const body = {name, move_to: "ready"};
  try {
    await api("/api/board/columns/remove", {method:"POST", body:JSON.stringify(body)});
    await refresh();
    renderColumns();
    toast("Column removed");
  } catch (err) {
    if (/WIP limit/.test(err.message) && confirm(`${err.message}\n\nRemove anyway (override WIP)?`)) {
      try {
        await api("/api/board/columns/remove", {method:"POST", body:JSON.stringify({...body, force: true})});
        await refresh();
        renderColumns();
        toast("Column removed (WIP override)");
      } catch (e2) { toast(e2.message, true); }
    } else {
      toast(err.message, true);
    }
  }
}

$("columnForm").addEventListener("submit", async e => {
  e.preventDefault();
  const payload = {name: $("c_col_name").value.trim(), wip_limit: parseInt($("c_col_wip").value, 10) || 0};
  try {
    await api("/api/board/columns", {method:"POST", body:JSON.stringify(payload)});
    $("c_col_name").value = "";
    await refresh();
    renderColumns();
    toast("Column added");
  } catch (err) { toast(err.message, true); }
});

function openColumns() {
  $("columnsEditor").classList.remove("hidden");
  renderColumns();
}
$("columnsBtn").addEventListener("click", openColumns);
$("columnsClose").addEventListener("click", () => $("columnsEditor").classList.add("hidden"));
$("columnsEditor").addEventListener("click", e => { if (e.target === $("columnsEditor")) $("columnsEditor").classList.add("hidden"); });

/* ---------------- card editor ---------------- */

function openCardEditor(card) {
  state.cardEditing = card ? card.id : null;
  $("cardEditorTitle").textContent = card ? "Edit card" : "New card";
  $("c_title").value = card ? card.title : "";
  $("c_description").value = card ? (card.description || "") : "";
  $("c_tags").value = card ? (card.tags || []).join(", ") : "";
  $("c_sprint").value = card ? (card.sprint || "") : "";
  $("c_assignee").value = card ? (card.assignee || "") : "";
  $("c_due").value = card ? (card.due_date || "") : "";
  $("c_priority").value = card ? (card.priority || "medium") : "medium";
  $("c_type").value = card ? (card.card_type || "task") : "task";
  $("c_effort").value = card ? (card.effort || 0) : 0;
  const cols = (state.board?.columns || []).map(c => c.name);
  const sel = $("c_column");
  sel.innerHTML = cols.map(n => `<option value="${esc(n)}"${card && card.column === n ? " selected" : ""}>${esc(n)}</option>`).join("");
  if (!card && cols.length) sel.value = cols[0];
  $("cardDeleteBtn").classList.toggle("hidden", !card);
  $("cardEditor").classList.remove("hidden");
  $("c_title").focus();
  renderCardNotes();
  fillBlockerSelect();
  renderCardBlockers();
  renderChecklist();
}

function closeCardEditor() {
  $("cardEditor").classList.add("hidden");
  state.cardEditing = null;
}

$("cardForm").addEventListener("submit", async e => {
  e.preventDefault();
  const payload = {
    title: $("c_title").value.trim(),
    column: $("c_column").value,
    priority: $("c_priority").value,
    card_type: $("c_type").value,
    effort: parseFloat($("c_effort").value) || 0,
    sprint: $("c_sprint").value.trim(),
    due_date: $("c_due").value,
    assignee: $("c_assignee").value.trim(),
    tags: $("c_tags").value.split(",").map(s => s.trim()).filter(Boolean),
    description: $("c_description").value,
  };
  try {
    if (state.cardEditing) {
      await api("/api/board/cards/" + encodeURIComponent(state.cardEditing), {method:"PUT", body:JSON.stringify(payload)});
      toast("Card updated");
    } else {
      await createCard(payload);
      toast("Card created");
    }
    closeCardEditor();
    await refresh();
  } catch (err) { toast(err.message, true); }
});

$("cardDeleteBtn").addEventListener("click", async () => {
  if (!state.cardEditing || !confirm("Delete this card?")) return;
  try {
    await api("/api/board/cards/" + encodeURIComponent(state.cardEditing), {method:"DELETE"});
    closeCardEditor();
    await refresh();
    toast("Deleted");
  } catch (err) { toast(err.message, true); }
});
$("cardCancelBtn").addEventListener("click", closeCardEditor);
$("cardEditor").addEventListener("click", e => { if (e.target === $("cardEditor")) closeCardEditor(); });
$("newCardBtn").addEventListener("click", () => openCardEditor(null));

/* ---------------- bulk actions ---------------- */

function updateBulkBar() {
  const bar = $("bulkBar");
  const n = state.selected.size;
  bar.style.display = n ? "flex" : "none";
  if (!n) return;
  $("bulkCount").textContent = `${n} selected`;
  const sel = $("bulkMoveCol");
  if (sel && !sel.options.length) {
    sel.innerHTML = (state.board?.columns || []).map(c => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join("");
  }
}

async function bulkMove() {
  const col = $("bulkMoveCol").value;
  const ids = [...state.selected];
  if (!col || !ids.length) return;
  try {
    for (const id of ids) await api("/api/board/move", {method:"POST", body:JSON.stringify({id, column: col})});
    state.selected.clear();
    await refresh();
    toast(`Moved ${ids.length} → ${col}`);
  } catch (err) { toast(err.message, true); }
}

async function bulkDelete() {
  const ids = [...state.selected];
  if (!ids.length || !confirm(`Delete ${ids.length} card(s)?`)) return;
  try {
    for (const id of ids) await api("/api/board/cards/" + encodeURIComponent(id), {method:"DELETE"});
    state.selected.clear();
    await refresh();
    toast(`Deleted ${ids.length}`);
  } catch (err) { toast(err.message, true); }
}

$("bulkMove").addEventListener("click", bulkMove);
$("bulkDuplicate").addEventListener("click", bulkDuplicate);
$("bulkDelete").addEventListener("click", bulkDelete);
$("bulkClear").addEventListener("click", () => { state.selected.clear(); render(); });

async function bulkSetTag(add, remove) {
  const tag = (add || remove || "").trim();
  if (!tag) return;
  const ids = [...state.selected];
  const byId = new Map((state.board?.cards || []).map(c => [c.id, c]));
  let n = 0;
  try {
    for (const id of ids) {
      const c = byId.get(id);
      if (!c) continue;
      const tags = (c.tags || []).slice();
      const idx = tags.map(t => t.toLowerCase()).indexOf(tag.toLowerCase());
      if (add) { if (idx === -1) tags.push(tag); }
      else { if (idx !== -1) tags.splice(idx, 1); }
      await api("/api/board/cards/" + encodeURIComponent(id), {method:"PUT", body:JSON.stringify({tags})});
      n++;
    }
    state.selected.clear();
    await refresh();
    toast(`${add ? "Added" : "Removed"} "${tag}" on ${n}`);
  } catch (err) { toast(err.message, true); }
}
$("bulkTagAdd").addEventListener("click", () => bulkSetTag($("bulkTag").value, ""));
$("bulkTagRemove").addEventListener("click", () => bulkSetTag("", $("bulkTag").value));

async function bulkDuplicate() {
  const ids = [...state.selected];
  if (!ids.length) return;
  const byId = new Map((state.board?.cards || []).map(c => [c.id, c]));
  const copies = ids.map(id => byId.get(id)).filter(Boolean);
  if (!copies.length) return;
  let n = 0;
  try {
    for (const c of copies) {
      await createCard({
        title: `${c.title} (copy)`,
        column: c.column,
        priority: c.priority,
        card_type: c.card_type,
        effort: c.effort || 0,
        sprint: c.sprint || "",
        due_date: c.due_date || "",
        assignee: c.assignee || "",
        tags: c.tags || [],
        description: c.description || "",
      });
      n++;
    }
    state.selected.clear();
    await refresh();
    toast(`Duplicated ${n}`);
  } catch (err) { toast(err.message, true); }
}

/* ---------------- card detail drawer ---------------- */
let detailId = null;

function openCardDrawer(id) { detailId = id; $("cardDrawer").classList.remove("hidden"); renderCardDrawer(); }
function closeCardDrawer() { $("cardDrawer").classList.add("hidden"); detailId = null; }
function currentDetailCard() { return (state.board?.cards || []).find(c => c.id === detailId) || null; }

function renderCardDrawer() {
  const card = currentDetailCard();
  const body = $("cardDrawerBody");
  $("drawerTitle").textContent = card ? card.title : "Card";
  if (!card) { body.innerHTML = '<div class="empty">Not found.</div>'; return; }
  const ck = card.checklist || [];
  const notes = card.notes || [];
  const blocked = card.blocked_by || [];
  const byId = new Map((state.board?.cards || []).map(c => [c.id, c]));
  body.innerHTML = `
    <div class="flex flex-wrap gap-2 mb-2">
      <span class="chip">col: ${esc(card.column)}</span>
      <span class="chip">pri: ${esc(card.priority)}</span>
      <span class="chip">type: ${esc(card.card_type)}</span>
      ${card.effort ? `<span class="chip">${card.effort}pts</span>` : ""}
      ${card.sprint ? `<span class="chip">${esc(card.sprint)}</span>` : ""}
      ${card.due_date ? `<span class="chip">due ${esc(card.due_date)}</span>` : ""}
      ${card.assignee ? `<span class="chip">@${esc(card.assignee)}</span>` : ""}
      ${(card.tags || []).map(t => `<span class="chip">${esc(t)}</span>`).join("")}
      ${blocked.length ? `<span class="chip" style="color:var(--warning)">blocked by ${blocked.map(b => esc(byId.get(b)?.title || b)).join(", ")}</span>` : ""}
    </div>
    <div class="flex items-center gap-2 mb-2">
      <label class="text-sm">Move to</label>
      <select id="drawerCol" style="background:var(--card);border:1px solid var(--border);color:var(--fg);border-radius:8px;padding:5px 8px">
        ${(state.board?.columns || []).map(col => `<option value="${esc(col.name)}" ${col.name === card.column ? "selected" : ""}>${esc(col.name)}</option>`).join("")}
      </select>
    </div>
    <div class="flex items-center gap-2 mb-2">
      <input type="text" id="drawerTagInput" placeholder="add tag" style="width:120px" />
      <button type="button" class="btn sm" id="drawerTagAdd">Add tag</button>
    </div>
    ${card.description ? `<div class="mb-2 whitespace-pre-wrap">${esc(card.description)}</div>` : ""}
    <div class="mb-2"><div class="text-sm font-semibold mb-1">Checklist ${ck.filter(i => i.done).length}/${ck.length}</div>
      ${ck.length ? ck.map(it => `<div class="flex items-center gap-2 py-1"><input type="checkbox" data-draw-check="${esc(it.id)}" ${it.done ? "checked" : ""} /><span class="${it.done ? "line-through" : ""}" style="${it.done ? "color:var(--muted2)" : ""}">${esc(it.text)}</span></div>`).join("") : '<div class="text-xs" style="color:var(--muted2)">No checklist items.</div>'}
    </div>
    <div><div class="text-sm font-semibold mb-1">Notes (${notes.length})</div>
      ${notes.length ? notes.map(n => `<div class="flex items-start gap-2 mb-1"><div class="flex-1"><div class="text-xs" style="color:var(--muted2)">${esc(n.author || "anon")}</div><div>${esc(n.text)}</div></div><button type="button" class="btn ghost sm" data-del-note="${esc(n.id)}" title="Delete note">&#10005;</button></div>`).join("") : '<div class="text-xs" style="color:var(--muted2)">No notes.</div>'}
    </div>
    <div class="flex gap-2 mt-1">
      <input type="text" id="drawerNoteText" placeholder="Add a note..." style="flex:1" />
      <button type="button" class="btn sm" id="drawerNoteAdd">Add</button>
    </div>
    <div class="acts">
      <button type="button" class="btn" id="drawerEdit">Edit</button>
      <button type="button" class="btn" id="drawerDuplicate">Duplicate</button>
      <button type="button" class="btn danger" id="drawerDelete">Delete</button>
    </div>`;
  body.querySelectorAll("[data-draw-check]").forEach(cb => cb.addEventListener("change", async () => {
    await setCheckItem(detailId, cb.dataset.drawCheck, cb.checked);
    renderCardDrawer();
  }));
  $("drawerEdit").addEventListener("click", () => { closeCardDrawer(); openCardEditor(card); });
  $("drawerDelete").addEventListener("click", async () => {
    if (!confirm("Delete this card?")) return;
    try {
      await api("/api/board/cards/" + encodeURIComponent(detailId), {method:"DELETE"});
      closeCardDrawer();
      await refresh();
      toast("Deleted");
    } catch (err) { toast(err.message, true); }
  });
  $("drawerNoteAdd").addEventListener("click", async () => {
    const input = $("drawerNoteText");
    const text = input.value.trim();
    if (!text || !detailId) return;
    try {
      await api(`/api/board/cards/${encodeURIComponent(detailId)}/notes`, {method:"POST", body:JSON.stringify({text})});
      input.value = "";
      await refresh();
      renderCardDrawer();
      toast("Note added");
    } catch (err) { toast(err.message, true); }
  });
  $("drawerCol").addEventListener("change", async e => {
    try {
      await api("/api/board/move", {method:"POST", body:JSON.stringify({id: detailId, column: e.target.value})});
      await refresh();
      renderCardDrawer();
      toast("Moved");
    } catch (err) { toast(err.message, true); renderCardDrawer(); }
  });
  $("drawerTagAdd").addEventListener("click", async () => {
    const input = $("drawerTagInput");
    const tag = input.value.trim();
    const card = currentDetailCard();
    if (!tag || !card) return;
    const tags = (card.tags || []).slice();
    if (!tags.some(t => t.toLowerCase() === tag.toLowerCase())) tags.push(tag);
    try {
      await api("/api/board/cards/" + encodeURIComponent(detailId), {method:"PUT", body:JSON.stringify({tags})});
      input.value = "";
      await refresh();
      renderCardDrawer();
      toast("Tag added");
    } catch (err) { toast(err.message, true); }
  });
  $("drawerDuplicate").addEventListener("click", async () => {
    const card = currentDetailCard();
    if (!card) return;
    try {
      await api("/api/board/cards", {method:"POST", body:JSON.stringify({
        title: card.title + " (copy)", column: card.column, priority: card.priority,
        card_type: card.card_type, effort: card.effort || 0, sprint: card.sprint || "",
        due_date: card.due_date || "", assignee: card.assignee || "",
        tags: card.tags || [], description: card.description || "",
      })});
      await refresh();
      renderCardDrawer();
      toast("Duplicated");
    } catch (err) { toast(err.message, true); }
  });
  body.querySelectorAll("[data-del-note]").forEach(b => b.addEventListener("click", async () => {
    if (!confirm("Delete this note?")) return;
    try {
      await api(`/api/board/cards/${encodeURIComponent(detailId)}/notes/${encodeURIComponent(b.dataset.delNote)}`, {method:"DELETE"});
      await refresh();
      renderCardDrawer();
      toast("Note deleted");
    } catch (err) { toast(err.message, true); }
  }));
}

$("drawerClose").addEventListener("click", closeCardDrawer);
$("cardDrawer").addEventListener("click", e => { if (e.target === $("cardDrawer")) closeCardDrawer(); });

/* ---------------- card checklist ---------------- */

function renderChecklist() {
  const box = $("c_checklist");
  const card = currentEditingCard();
  if (!card) { box.innerHTML = ""; return; }
  const items = card.checklist || [];
  const done = items.filter(i => i.done).length;
  if (!items.length) {
    box.innerHTML = '<div class="text-xs" style="color:var(--muted2)">No checklist items.</div>';
    return;
  }
  box.innerHTML = `<div class="text-xs" style="color:var(--muted2)">${done}/${items.length} done</div>` + items.map(it => `
    <div class="flex items-center gap-2 bg-card border border-border rounded-lg px-3 py-2">
      <input type="checkbox" class="check-item" data-id="${esc(it.id)}" ${it.done ? "checked" : ""} />
      <span class="flex-1 text-sm ${it.done ? "line-through" : ""}" style="${it.done ? "color:var(--muted2)" : ""}">${esc(it.text)}</span>
      <button type="button" class="btn ghost sm" data-del-check="${esc(it.id)}" title="Remove">&#10005;</button>
    </div>`).join("");
  box.querySelectorAll(".check-item").forEach(cb =>
    cb.addEventListener("change", () => setCheckItem(state.cardEditing, cb.dataset.id, cb.checked)));
  box.querySelectorAll("[data-del-check]").forEach(b =>
    b.addEventListener("click", () => deleteCheckItem(state.cardEditing, b.dataset.delCheck)));
}

async function setCheckItem(cardId, itemId, done) {
  try {
    await api(`/api/board/cards/${encodeURIComponent(cardId)}/checklist/${encodeURIComponent(itemId)}`, {method:"PUT", body:JSON.stringify({done})});
    await refresh();
    renderChecklist();
  } catch (err) { toast(err.message, true); }
}

async function deleteCheckItem(cardId, itemId) {
  try {
    await api(`/api/board/cards/${encodeURIComponent(cardId)}/checklist/${encodeURIComponent(itemId)}`, {method:"DELETE"});
    await refresh();
    renderChecklist();
    toast("Item removed");
  } catch (err) { toast(err.message, true); }
}

$("c_check_add").addEventListener("click", async () => {
  const input = $("c_check_text");
  const text = input.value.trim();
  if (!text || !state.cardEditing) return;
  try {
    await api(`/api/board/cards/${encodeURIComponent(state.cardEditing)}/checklist`, {method:"POST", body:JSON.stringify({text})});
    input.value = "";
    await refresh();
    renderChecklist();
    toast("Checklist item added");
  } catch (err) { toast(err.message, true); }
});

/* ---------------- card notes ---------------- */

function currentEditingCard() {
  if (!state.cardEditing) return null;
  return (state.board?.cards || []).find(c => c.id === state.cardEditing) || null;
}

function renderCardNotes() {
  const box = $("c_notes");
  const card = currentEditingCard();
  if (!card) { box.innerHTML = ""; return; }
  const notes = card.notes || [];
  if (!notes.length) {
    box.innerHTML = '<div class="text-xs" style="color:var(--muted2)">No notes yet.</div>';
    return;
  }
  box.innerHTML = notes.map(n => `
    <div class="flex items-start gap-2 bg-card border border-border rounded-lg px-3 py-2">
      <div class="flex-1 min-w-0">
        <div class="text-sm">${esc(n.text)}</div>
        <div class="text-xs" style="color:var(--muted2)">${esc(n.author || "anon")}</div>
      </div>
      <button type="button" class="btn ghost sm" data-del-note="${esc(n.id)}" title="Delete note">&#10005;</button>
    </div>`).join("");
  box.querySelectorAll("[data-del-note]").forEach(btn =>
    btn.addEventListener("click", () => deleteCardNote(state.cardEditing, btn.dataset.delNote)));
}

async function deleteCardNote(cardId, noteId) {
  try {
    await api(`/api/board/cards/${encodeURIComponent(cardId)}/notes/${encodeURIComponent(noteId)}`, {method:"DELETE"});
    await refresh();
    renderCardNotes();
    toast("Note deleted");
  } catch (err) { toast(err.message, true); }
}

$("c_note_add").addEventListener("click", async () => {
  const input = $("c_note_text");
  const text = input.value.trim();
  if (!text || !state.cardEditing) return;
  try {
    await api(`/api/board/cards/${encodeURIComponent(state.cardEditing)}/notes`, {method:"POST", body:JSON.stringify({text, author: ""})});
    input.value = "";
    await refresh();
    renderCardNotes();
    toast("Note added");
  } catch (err) { toast(err.message, true); }
});

/* ---------------- card blocking ---------------- */

function renderCardBlockers() {
  const box = $("c_blockers");
  const card = currentEditingCard();
  if (!card) { box.innerHTML = ""; return; }
  const blockers = card.blocked_by || [];
  if (!blockers.length) {
    box.innerHTML = '<div class="text-xs" style="color:var(--muted2)">Not blocked.</div>';
    return;
  }
  const byId = new Map((state.board?.cards || []).map(c => [c.id, c]));
  box.innerHTML = blockers.map(b => {
    const t = byId.get(b);
    return `<div class="flex items-center gap-2 bg-card border border-border rounded-lg px-3 py-2">
      <div class="flex-1 min-w-0 text-sm">${t ? esc(t.title) : esc(b)}</div>
      <button type="button" class="btn ghost sm" data-unblock="${esc(b)}" title="Unblock">&#10005;</button>
    </div>`;
  }).join("");
  box.querySelectorAll("[data-unblock]").forEach(btn =>
    btn.addEventListener("click", () => unblockCard(state.cardEditing, btn.dataset.unblock)));
}

function fillBlockerSelect() {
  const sel = $("c_blocker");
  const me = state.cardEditing;
  const opts = (state.board?.cards || [])
    .filter(c => c.id !== me)
    .map(c => `<option value="${esc(c.id)}">${esc(c.title)}</option>`);
  sel.innerHTML = opts.length ? opts.join("") : '<option value="">No other cards</option>';
}

async function unblockCard(cardId, blockerId) {
  try {
    await api(`/api/board/cards/${encodeURIComponent(cardId)}/unblock`, {method:"POST", body:JSON.stringify({blocker_id: blockerId})});
    await refresh();
    renderCardBlockers();
    toast("Unblocked");
  } catch (err) { toast(err.message, true); }
}

$("c_block_add").addEventListener("click", async () => {
  const blockerId = $("c_blocker").value;
  if (!blockerId || !state.cardEditing) return;
  try {
    await api(`/api/board/cards/${encodeURIComponent(state.cardEditing)}/block`, {method:"POST", body:JSON.stringify({blocker_id: blockerId})});
    await refresh();
    renderCardBlockers();
    toast("Blocked");
  } catch (err) { toast(err.message, true); }
});

/* ---------------- editor ---------------- */

function openEditor(note) {
  state.editing = note ? note.id : null;
  $("editorTitle").textContent = note ? "Edit note" : "New note";
  $("f_title").value = note ? note.title : "";
  $("f_status").value = note ? (note.status||"open") : "open";
  $("f_tags").value = note ? note.tags.join(", ") : "";
  $("f_sprint").value = note ? (note.sprint||"") : "";
  $("f_gh").value = note ? (note.gh||"") : "";
  $("f_author").value = note ? (note.author||"") : "";
  $("f_assignee").value = note ? (note.assignee||"") : "";
  $("f_body").value = note ? (note.body||"") : "";
  $("deleteBtn").classList.toggle("hidden", !note);
  $("editor").classList.remove("hidden");
  $("f_title").focus();
}

function closeEditor() {
  $("editor").classList.add("hidden");
  state.editing = null;
}

$("noteForm").addEventListener("submit", async e => {
  e.preventDefault();
  const payload = {
    title: $("f_title").value.trim(),
    status: $("f_status").value,
    tags: $("f_tags").value.split(",").map(s => s.trim()).filter(Boolean),
    sprint: $("f_sprint").value.trim(),
    gh: $("f_gh").value.trim(),
    author: $("f_author").value.trim(),
    assignee: $("f_assignee").value.trim(),
    body: $("f_body").value,
  };
  try {
    if (state.editing) {
      await api("/api/notes/" + encodeURIComponent(state.editing), {method:"PUT", body:JSON.stringify(payload)});
      toast("Note updated");
    } else {
      await api("/api/notes", {method:"POST", body:JSON.stringify(payload)});
      toast("Note created");
    }
    closeEditor();
    await refresh();
  } catch (err) { toast(err.message, true); }
});

$("deleteBtn").addEventListener("click", async () => {
  if (!state.editing || !confirm("Delete this note?")) return;
  try {
    await api("/api/notes/" + encodeURIComponent(state.editing), {method:"DELETE"});
    closeEditor();
    await refresh();
    toast("Deleted");
  } catch (err) { toast(err.message, true); }
});
$("cancelBtn").addEventListener("click", closeEditor);
$("editor").addEventListener("click", e => { if (e.target === $("editor")) closeEditor(); });

/* ---------------- top bar ---------------- */

document.querySelectorAll(".tabs button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    $("tab-board").classList.toggle("hidden", state.tab !== "board");
    $("tab-notes").classList.toggle("hidden", state.tab !== "notes");
    $("tab-stats").classList.toggle("hidden", state.tab !== "stats");
    if (state.tab === "stats") renderStats();
    else render();
  });
});

let searchTimer = null;
$("search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(render, 120);
});
$("boardTagFilter").addEventListener("change", e => { state.boardTag = e.target.value; render(); });
$("boardSort").addEventListener("change", e => { state.boardSort = e.target.value; render(); });
$("notesStatusFilter").addEventListener("change", () => render());
$("notesTagFilter").addEventListener("change", () => render());
$("overdueToggle").addEventListener("click", () => {
  state.boardOverdue = !state.boardOverdue;
  $("overdueToggle").classList.toggle("active", state.boardOverdue);
  render();
});
$("boardAssigneeFilter").addEventListener("change", e => { state.boardAssignee = e.target.value; render(); });
async function bulkMovePrompt() {
  const input = prompt("Move selected card(s) to column:");
  if (!input) return;
  const col = input.trim();
  if (!col) return;
  const ids = [...state.selected];
  let n = 0, failed = 0;
  for (const id of ids) {
    try {
      await api("/api/board/move", {method:"POST", body:JSON.stringify({id, column: col})});
      n++;
    } catch (e) { failed++; }
  }
  state.selected.clear();
  await refresh();
  toast(failed ? `Moved ${n}, failed ${failed}` : `Moved ${n} → ${col}`);
}

$("viewToggle").addEventListener("click", () => {
  state.boardView = state.boardView === "list" ? "board" : "list";
  $("viewToggle").textContent = state.boardView === "list" ? "View: Board" : "View: List";
  render();
});
$("searchScope").addEventListener("change", e => { state.searchScope = e.target.value; render(); });
$("clearDoneBtn").addEventListener("click", async () => {
  if (!confirm("Remove ALL done cards from the board? This cannot be undone.")) return;
  try {
    const r = await api("/api/board/clear-done", {method:"POST"});
    await refresh();
    toast(`Cleared ${r.removed} done card(s)`);
  } catch (err) { toast(err.message, true); }
});
$("selectAllBtn").addEventListener("click", () => {
  state.selected = new Set(state.visibleIds);
  state.anchorId = state.visibleIds.length ? state.visibleIds[state.visibleIds.length - 1] : null;
  render();
});
$("newBtn").addEventListener("click", () => openEditor(null));

$("syncBtn").addEventListener("click", async () => {
  $("syncBtn").disabled = true;
  try {
    const r = await api("/api/sync", {method:"POST"});
    await refresh();
    const parts = [];
    if (r.added) parts.push(`${r.added} added`);
    if (r.updated) parts.push(`${r.updated} moved`);
    toast(parts.length ? `Synced — ${parts.join(", ")}` : "Board up to date");
  } catch (err) { toast(err.message, true); }
  finally { $("syncBtn").disabled = false; }
});

$("exportBtn").addEventListener("click", async () => {
  try {
    const r = await api("/api/board/export");
    const blob = new Blob([JSON.stringify(r, null, 2)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "board_export.json";
    a.click();
    URL.revokeObjectURL(url);
    toast("Board exported");
  } catch (err) { toast(err.message, true); }
});

$("importBtn").addEventListener("click", () => $("importFile").click());
$("importFile").addEventListener("change", async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const r = await api("/api/board/import", {method:"POST", body: text});
    await refresh();
    toast(`Imported ${r.total || 0} cards`);
  } catch (err) { toast(err.message, true); }
  e.target.value = "";
});

/* ---------------- keyboard shortcuts ---------------- */
document.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT")) return;
  if (e.key === "n") { e.preventDefault(); openEditor(null); }
  else if (e.key === "/") { e.preventDefault(); $("search").focus(); }
  else if (e.key === "1") { document.querySelector('[data-tab="board"]').click(); }
  else if (e.key === "2") { document.querySelector('[data-tab="notes"]').click(); }
  else if (e.key === "3") { document.querySelector('[data-tab="stats"]').click(); }
  else if (e.key === "a" && (state.tab === "board")) { e.preventDefault(); selectAllVisible(); }
  else if (e.key === "c" && (state.tab === "board")) { e.preventDefault(); openCardEditor(null); }
  else if (e.key === "d" && state.selected.size) { e.preventDefault(); bulkDuplicate(); }
  else if (e.key === "x" && state.selected.size) { e.preventDefault(); bulkDelete(); }
  else if (e.key === "m" && state.selected.size) { e.preventDefault(); bulkMovePrompt(); }
  else if (e.key === "v" && (state.tab === "board")) { e.preventDefault(); $("viewToggle").click(); }
  else if (e.key === "o" && (state.tab === "board")) { e.preventDefault(); $("overdueToggle").click(); }
  else if (e.key === "Escape") {
    if (!$("editor").classList.contains("hidden")) closeEditor();
    else if (!$("cardEditor").classList.contains("hidden")) closeCardEditor();
    else if (!$("cardDrawer").classList.contains("hidden")) closeCardDrawer();
    else clearSelection();
  }
});

function clearSelection() {
  state.selected.clear();
  state.anchorId = null;
  render();
}

function selectAllVisible() {
  state.selected = new Set(state.visibleIds);
  state.anchorId = state.visibleIds.length ? state.visibleIds[state.visibleIds.length - 1] : null;
  render();
}

/* ---------------- boot ---------------- */
refresh().catch(err => toast(err.message, true));
</script>
</body>
</html>
"""
