"""Planner routes — descriptor projections over grib's journal ``PlannerStore``.

Card 20261113_064113 (API half). The planner capability already exists in
``packages/grib``; today ``/planner`` reaches it through hand-built Next relay
routes that proxy a standalone stdlib ``grib gui`` on :8787. This module mounts
the same capability on the server's own port — one socket, one accept loop, one
middleware chain — by declaring each crossing as a ``ToolSpec`` descriptor and
letting :func:`infrastructure.contract.create_router` derive verb, auth,
validation and OpenAPI metadata.

Two deliberate choices:

* **Raw wire** (``RouteSpec.envelope=False``): the browser client already speaks
  the GUI's shapes — ``{board}``, ``{notes}``, ``{note}``, ``{card}`` and the
  engine's transition result. Success bodies stay byte-identical so the web half
  can swap transport without touching UI code. Errors ride the server's standard
  envelope instead of the GUI's bare ``{"error": ...}``: the client only reads a
  status code off failures, and one error shape per process is the point of the
  contract layer.
* **The journal store**: handlers bind :class:`grib.store.PlannerStore`, never
  the GUI's legacy md store. The journal is where notes↔cards linking lives
  (the ``1060548c6`` revert class).
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse
from grib import config as grib_config
from grib.store import PlannerStore
from infrastructure.contract import RouteSpec, create_router
from schemas.common import raise_error

from domain.agents import ToolParam, ToolSpec

PREFIX = "/api/planner"


def _store() -> PlannerStore:
    """The canonical journal store (``~/.config/kanban`` by default)."""
    return PlannerStore()


def _card_dict(card: Any) -> dict[str, Any]:
    return card.to_dict()


def _note_dict(note: Any) -> dict[str, Any]:
    return note.to_dict()


def _board_payload(store: PlannerStore) -> dict[str, Any]:
    board = store.load_board()
    columns = sorted(
        (
            {
                "name": c.get("name", ""),
                "wip_limit": c.get("wip_limit", 0),
                "order": c.get("order", 0),
            }
            for c in board.columns
        ),
        key=lambda c: (c["order"], c["name"]),
    )
    return {
        "name": board.name,
        "columns": columns,
        "cards": [_card_dict(card) for card in board.cards],
    }


# ── Board ───────────────────────────────────────────────────────────────


async def get_board() -> dict[str, Any]:
    return {"board": await asyncio.to_thread(lambda: _board_payload(_store()))}


async def move_card(card_id: str, column: str) -> dict[str, Any]:
    def run() -> dict[str, Any] | None:
        store = _store()
        try:
            store.validate_column(column)  # vocabulary gate, before any write
        except ValueError as exc:
            raise_error(str(exc), "E_BAD_REQUEST")
        if not store.move_card(card_id, column):
            return None
        card = store.get_card(card_id)
        return {"card": _card_dict(card)} if card is not None else None

    payload = await asyncio.to_thread(run)
    if payload is None:
        raise_error(f"card not found: {card_id}", "E_NOT_FOUND")
    return payload


# ── Cards ───────────────────────────────────────────────────────────────


async def create_card(
    title: str,
    column: str | None = None,
    priority: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    assignee: str | None = None,
    due_date: str | None = None,
    sprint: str | None = None,
    gh: str | None = None,
) -> dict[str, Any]:
    card = await asyncio.to_thread(
        lambda: _store().add_card(
            title=title,
            column=column or "inbox",
            priority=priority or "medium",
            description=description or "",
            tags=tags or [],
            assignee=assignee or "",
            due_date=due_date or "",
            sprint=sprint or "",
            gh=gh or "",
        )
    )
    return {"card": _card_dict(card)}


async def update_card(card_id: str, **fields: Any) -> dict[str, Any]:
    fields = {k: v for k, v in fields.items() if v is not None}
    card = await asyncio.to_thread(lambda: _store().update_card(card_id, **fields))
    if card is None:
        raise_error(f"card not found: {card_id}", "E_NOT_FOUND")
    return {"card": _card_dict(card)}


async def delete_card(card_id: str) -> dict[str, Any]:
    gone = await asyncio.to_thread(lambda: _store().delete_card(card_id))
    if not gone:
        raise_error(f"card not found: {card_id}", "E_NOT_FOUND")
    return {"ok": True}


# ── Card Notes ──────────────────────────────────────────────────────────


async def card_notes(card_id: str, action: str, text: str = "", author: str = "", note_id: str = "") -> dict[str, Any]:
    def run() -> dict[str, Any] | None:
        store = _store()
        card = store.get_card(card_id)
        if card is None:
            return None
        now = datetime.now(UTC).isoformat()
        notes = list(card.notes or [])
        if action == "add":
            if not text.strip():
                raise_error("text is required", "E_BAD_REQUEST")
            note = {
                "id": f"note-{int(time.time() * 1000)}-{random.randrange(1000, 9999)}",
                "text": text.strip(),
                "author": (author or "").strip() or "anon",
                "created_at": now,
            }
            notes.append(note)
        elif action == "update":
            if not note_id or not text.strip():
                raise_error("note_id and text are required", "E_BAD_REQUEST")
            found = False
            for n in notes:
                if n.get("id") == note_id:
                    n["text"] = text.strip()
                    found = True
                    break
            if not found:
                raise_error("note not found", "E_NOT_FOUND")
        elif action == "delete":
            if not note_id:
                raise_error("note_id is required", "E_BAD_REQUEST")
            notes = [n for n in notes if n.get("id") != note_id]
        else:
            raise_error("Unknown action", "E_BAD_REQUEST")

        store.update_card(card_id, notes=notes)
        updated = store.get_card(card_id)
        return {"card": _card_dict(updated)} if updated is not None else None

    payload = await asyncio.to_thread(run)
    if payload is None:
        raise_error(f"card not found: {card_id}", "E_NOT_FOUND")
    return payload


def _transition_payload(
    store: PlannerStore, card_id: str, to_state: str, actor: str, force: bool
) -> dict[str, Any]:
    """Validate with the planner engine, then persist against the journal.

    Mirrors ``grib gui``'s ``/api/board/transition`` exactly: the engine owns
    legality/WIP, the store owns the write. A rejection is a real outcome with a
    body the caller parses — it rides 409, not a generic error envelope.
    """
    from planner.engine import KanbanEngine

    board = store.load_board()
    columns = [
        {"name": c.get("name", ""), "wip_limit": c.get("wip_limit", 0), "order": c.get("order", 0)}
        for c in board.columns
    ]
    cards = [{"id": c.id, "column": c.column, "title": c.title} for c in board.cards]

    result = KanbanEngine().transition(columns, cards, card_id, to_state, actor=actor, force=force)
    if result.ok and result.event is not None and not result.event.metadata.get("noop"):
        store.move_card(result.card_id or card_id, to_state)
        new_status = grib_config.COLUMN_TO_STATUS.get(to_state)
        if new_status:
            # Bookkeeping sync in ONE journal rewrite (touch=False inside:
            # a move must not look like a human edit and flip the note back
            # on the next sync). Was: get_card + list_notes(limit=9999) +
            # a full read-all/write-all update_note per mismatched note.
            store.sync_card_note_status(result.card_id or card_id, new_status)

    return {
        "ok": result.ok,
        "card_id": result.card_id,
        "from_state": result.from_state,
        "to_state": result.to_state,
        "error": result.error,
        "wip_count": result.wip_count,
        "wip_limit": result.wip_limit,
        "event": result.event.to_dict() if result.event else None,
    }


async def transition_card(card_id: str, to_state: str, actor: str = "", force: bool = False):
    payload = await asyncio.to_thread(
        lambda: _transition_payload(_store(), card_id, to_state, actor, force)
    )
    return JSONResponse(status_code=200 if payload["ok"] else 409, content=payload)


# ── Notes ───────────────────────────────────────────────────────────────


async def list_notes(
    tag: str | None = None,
    status: str | None = None,
    query: str | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    def run() -> list[dict[str, Any]]:
        store = _store()
        if query:
            notes = store.search_notes(query)
            if tag:
                notes = [n for n in notes if tag in n.tags]
            if status:
                notes = [n for n in notes if n.status == status]
            notes = notes[:limit]
        else:
            notes = store.list_notes(tag=tag, status=status, limit=limit)
        return [_note_dict(n) for n in notes]

    return {"notes": await asyncio.to_thread(run)}


async def create_note(
    title: str,
    body: str = "",
    status: str = "open",
    tags: list[str] | None = None,
    sprint: str = "",
    gh: str = "",
    assignee: str = "",
) -> dict[str, Any]:
    note = await asyncio.to_thread(
        lambda: _store().create_note(
            title=title,
            body=body,
            status=status,
            tags=tags or [],
            sprint=sprint,
            gh=gh,
            assignee=assignee,
        )
    )
    return {"note": _note_dict(note)}


async def get_note(note_id: str) -> dict[str, Any]:
    note = await asyncio.to_thread(lambda: _store().get_note(note_id))
    if note is None:
        raise_error(f"note not found: {note_id}", "E_NOT_FOUND")
    return {"note": _note_dict(note)}


async def update_note(
    note_id: str,
    title: str | None = None,
    body: str | None = None,
    status: str | None = None,
    tags: list[str] | None = None,
    sprint: str | None = None,
    gh: str | None = None,
    assignee: str | None = None,
) -> dict[str, Any]:
    fields = {
        key: value
        for key, value in {
            "title": title,
            "body": body,
            "status": status,
            "tags": tags,
            "sprint": sprint,
            "gh": gh,
            "assignee": assignee,
        }.items()
        if value is not None
    }

    note = await asyncio.to_thread(lambda: _store().update_note(note_id, **fields))
    if note is None:
        raise_error(f"note not found: {note_id}", "E_NOT_FOUND")
    return {"note": _note_dict(note)}


async def delete_note(note_id: str) -> dict[str, Any]:
    gone = await asyncio.to_thread(lambda: _store().delete_note(note_id))
    if not gone:
        raise_error(f"note not found: {note_id}", "E_NOT_FOUND")
    return {"ok": True}


# ── Sync ────────────────────────────────────────────────────────────────


async def sync_notes() -> dict[str, Any]:
    added, updated, total = await asyncio.to_thread(lambda: _store().sync())
    return {"added": added, "updated": updated, "total": total}


# ── Tags & Stats ────────────────────────────────────────────────────────


async def list_tags() -> dict[str, Any]:
    def run() -> list[dict[str, Any]]:
        store = _store()
        tag_counts = store.get_tags()
        return [{"name": name, "count": count} for name, count in tag_counts.items()]

    return {"tags": await asyncio.to_thread(run)}


async def get_stats() -> dict[str, Any]:
    def run() -> dict[str, Any]:
        store = _store()
        stats = store.get_stats()
        return {
            "total_cards": stats.get("total", 0),
            "by_column": stats.get("byColumn", {}),
            "by_priority": stats.get("byPriority", {}),
            "total_notes": len(store._read_notes()),
        }

    return {"stats": await asyncio.to_thread(run)}


# ── Hash Tree ───────────────────────────────────────────────────────────


def _hashtrees_file() -> Path:
    """Locate the hashtree store next to the board data."""
    root = grib_config.find_project_root()
    if root is None:
        root = Path(grib_config.BOARD_FALLBACK).parent
    return root / ".planner" / "hashtrees" / "trees.jsonl"


def _read_hash_trees() -> dict[str, dict[str, Any]]:
    """Read all hash trees from the JSONL store, keyed by card id."""
    path = _hashtrees_file()
    if not path.exists():
        return {}
    trees: dict[str, dict[str, Any]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            tree = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(tree, dict) and tree.get("root", {}).get("card_id"):
            trees[tree["root"]["card_id"]] = tree
    return trees


async def get_hashtree(card_id: str | None = None) -> dict[str, Any] | None:
    """Read one hash tree by card id, or all hash trees when card_id is omitted."""
    trees = await asyncio.to_thread(_read_hash_trees)
    if card_id:
        tree = trees.get(card_id)
        if tree is None:
            raise_error(f"hash tree not found: {card_id}", "E_NOT_FOUND")
        return tree
    return {"trees": list(trees.values()), "count": len(trees)}


# ── Descriptors ─────────────────────────────────────────────────────────
#
# Reads are ``public`` (the app's local-first default); writes are
# ``authenticated``. That is a deliberate tightening of the relay this replaces:
# the :8787 GUI was reachable only behind the first-party ``x-slo-relay`` guard,
# so mounting a *delete* on the API as anonymous would widen exposure. When
# ``SLO_AUTH_REQUIRED`` is off — the default — ``require_auth_if_enabled`` is a
# no-op, so today's behaviour is unchanged; when it is on, the web client
# already sends the bearer token through ``http-client``.

BOARD_GET = ToolSpec(
    name="planner.board.get",
    description="Read the planner board (columns + cards) from the journal store.",
    parameters=[],
    execute=get_board,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"board": {"type": "object"}}},
)

BOARD_MOVE = ToolSpec(
    name="planner.board.move",
    description="Move a card to another board column.",
    parameters=[
        ToolParam("card_id", "string", "Card id (or unique prefix).", required=True),
        ToolParam("column", "string", "Destination column name.", required=True),
    ],
    execute=move_card,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={"type": "object", "properties": {"card": {"type": "object"}}},
)

BOARD_TRANSITION = ToolSpec(
    name="planner.board.transition",
    description="Engine-validated card transition with WIP enforcement and event log.",
    parameters=[
        ToolParam("card_id", "string", "Card id.", required=True),
        ToolParam("to_state", "string", "Target canonical state.", required=True),
        ToolParam("actor", "string", "Who initiated the move.", required=False),
        ToolParam("force", "boolean", "Admin override of the WIP limit.", required=False),
    ],
    execute=transition_card,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={"type": "object", "properties": {"ok": {"type": "boolean"}}},
)

NOTES_LIST = ToolSpec(
    name="planner.notes.list",
    description="List journal notes, optionally filtered by tag/status or a text query.",
    parameters=[
        ToolParam("tag", "string", "Only notes carrying this tag."),
        ToolParam("status", "string", "Only notes with this status."),
        ToolParam("query", "string", "Substring match over title/body/tags."),
        ToolParam("limit", "integer", "Maximum notes to return (default 500)."),
    ],
    execute=list_notes,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"notes": {"type": "array"}}},
)

NOTES_CREATE = ToolSpec(
    name="planner.notes.create",
    description="Create a journal note.",
    parameters=[
        ToolParam("title", "string", "Note title.", required=True),
        ToolParam("body", "string", "Note body (Markdown)."),
        ToolParam("status", "string", "Note status (default open)."),
        ToolParam("tags", "array", "Tags."),
        ToolParam("sprint", "string", "Sprint label."),
        ToolParam("gh", "string", "GitHub issue/PR reference."),
        ToolParam("assignee", "string", "Assignee session or person."),
    ],
    execute=create_note,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={"type": "object", "properties": {"note": {"type": "object"}}},
)

NOTES_GET = ToolSpec(
    name="planner.notes.get",
    description="Read one journal note by id (or unique prefix).",
    parameters=[ToolParam("note_id", "string", "Note id.", required=True)],
    execute=get_note,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"note": {"type": "object"}}},
)

NOTES_UPDATE = ToolSpec(
    name="planner.notes.update",
    description="Update fields on a journal note (partial).",
    parameters=[
        ToolParam("note_id", "string", "Note id.", required=True),
        ToolParam("title", "string", "New title."),
        ToolParam("body", "string", "New body."),
        ToolParam("status", "string", "New status."),
        ToolParam("tags", "array", "New tags."),
        ToolParam("sprint", "string", "New sprint label."),
        ToolParam("gh", "string", "New GitHub reference."),
        ToolParam("assignee", "string", "New assignee."),
    ],
    execute=update_note,
    auth_scope="authenticated",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"note": {"type": "object"}}},
)

NOTES_DELETE = ToolSpec(
    name="planner.notes.delete",
    description="Delete a journal note.",
    parameters=[ToolParam("note_id", "string", "Note id.", required=True)],
    execute=delete_note,
    auth_scope="authenticated",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"ok": {"type": "boolean"}}},
)

SYNC = ToolSpec(
    name="planner.sync",
    description="Reconcile notes ↔ board (additive; never prunes).",
    parameters=[],
    execute=sync_notes,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={
        "type": "object",
        "properties": {
            "added": {"type": "integer"},
            "updated": {"type": "integer"},
            "total": {"type": "integer"},
        },
    },
)

CARDS_CREATE = ToolSpec(
    name="planner.cards.create",
    description="Create a new kanban card.",
    parameters=[
        ToolParam("title", "string", "Card title.", required=True),
        ToolParam("column", "string", "Destination column name.", required=False),
        ToolParam("priority", "string", "Card priority (low/medium/high/critical).", required=False),
        ToolParam("description", "string", "Card description.", required=False),
        ToolParam("tags", "array", "Tags.", required=False),
        ToolParam("assignee", "string", "Assignee.", required=False),
        ToolParam("due_date", "string", "Due date.", required=False),
        ToolParam("sprint", "string", "Sprint label.", required=False),
        ToolParam("gh", "string", "GitHub reference.", required=False),
    ],
    execute=create_card,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={"type": "object", "properties": {"card": {"type": "object"}}},
)

CARDS_UPDATE = ToolSpec(
    name="planner.cards.update",
    description="Update fields on a kanban card (partial).",
    parameters=[
        ToolParam("card_id", "string", "Card id.", required=True),
        ToolParam("title", "string", "New title.", required=False),
        ToolParam("description", "string", "New description.", required=False),
        ToolParam("column", "string", "New column name.", required=False),
        ToolParam("priority", "string", "New priority.", required=False),
        ToolParam("tags", "array", "New tags.", required=False),
        ToolParam("assignee", "string", "New assignee.", required=False),
        ToolParam("due_date", "string", "New due date.", required=False),
        ToolParam("sprint", "string", "New sprint label.", required=False),
        ToolParam("gh", "string", "New GitHub reference.", required=False),
    ],
    execute=update_card,
    auth_scope="authenticated",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"card": {"type": "object"}}},
)

CARDS_DELETE = ToolSpec(
    name="planner.cards.delete",
    description="Delete a kanban card.",
    parameters=[ToolParam("card_id", "string", "Card id.", required=True)],
    execute=delete_card,
    auth_scope="authenticated",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"ok": {"type": "boolean"}}},
)

CARDS_NOTES = ToolSpec(
    name="planner.cards.notes",
    description="Mutate card notes (add/update/delete) and return the updated card.",
    parameters=[
        ToolParam("card_id", "string", "Card id.", required=True),
        ToolParam("action", "string", "Action: add, update, or delete.", required=True),
        ToolParam("text", "string", "Note text (for add/update).", required=False),
        ToolParam("author", "string", "Note author (for add).", required=False),
        ToolParam("note_id", "string", "Note id (for update/delete).", required=False),
    ],
    execute=card_notes,
    auth_scope="authenticated",
    idempotent=False,
    version="1",
    result={"type": "object", "properties": {"card": {"type": "object"}}},
)

TAGS_LIST = ToolSpec(
    name="planner.tags.list",
    description="List tag counts across all board cards.",
    parameters=[],
    execute=list_tags,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={"type": "object", "properties": {"tags": {"type": "array"}}},
)

STATS_GET = ToolSpec(
    name="planner.stats.get",
    description="Read board and notes statistics.",
    parameters=[],
    execute=get_stats,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={
        "type": "object",
        "properties": {
            "total_cards": {"type": "integer"},
            "by_column": {"type": "object"},
            "by_priority": {"type": "object"},
            "total_notes": {"type": "integer"},
        },
    },
)

HASHTREE = ToolSpec(
    name="planner.hashtree",
    description="Read one card's hash tree (tamper-evidence chain for its notes), or all trees when card_id is omitted.",
    parameters=[ToolParam("card_id", "string", "Card id (optional). If omitted, returns all trees.", required=False)],
    execute=get_hashtree,
    auth_scope="public",
    idempotent=True,
    version="1",
    result={"type": "object"},
)


# ── Routes ──────────────────────────────────────────────────────────────
#
# One router per capability (a ``ToolSpec`` declares *one* capability — the
# sequence form exists for one capability crossing several times, and the
# registry keys on ``(method, path)`` with the declaring spec's name). The
# fragments are flattened into a single module router: ``app.include_router``
# does not resolve nested lazily-included routers on this FastAPI version
# (0.141), so chaining ``include_router`` produced a silent 404 mount.

_router = create_router(
    BOARD_GET,
    RouteSpec(path="/board", summary="Planner board", envelope=False),
    get_board,
    prefix=PREFIX,
    tags=("planner",),
)

for _capability, _route, _handler in (
    (BOARD_MOVE, RouteSpec(path="/board/move", summary="Move a card", envelope=False), move_card),
    (
        BOARD_TRANSITION,
        RouteSpec(path="/transition", summary="Engine-validated transition", envelope=False),
        transition_card,
    ),
    (NOTES_LIST, RouteSpec(path="/notes", summary="List notes", envelope=False), list_notes),
    (NOTES_CREATE, RouteSpec(path="/notes", summary="Create a note", envelope=False), create_note),
    (
        NOTES_GET,
        RouteSpec(path="/notes/{note_id}", summary="Read a note", envelope=False),
        get_note,
    ),
    (
        NOTES_UPDATE,
        RouteSpec(path="/notes/{note_id}", method="PUT", summary="Update a note", envelope=False),
        update_note,
    ),
    (
        NOTES_DELETE,
        RouteSpec(
            path="/notes/{note_id}", method="DELETE", summary="Delete a note", envelope=False
        ),
        delete_note,
    ),
    (CARDS_CREATE, RouteSpec(path="/board/cards", summary="Create a card", envelope=False), create_card),
    (
        CARDS_UPDATE,
        RouteSpec(path="/board/cards/{card_id}", method="PUT", summary="Update a card", envelope=False),
        update_card,
    ),
    (
        CARDS_DELETE,
        RouteSpec(
            path="/board/cards/{card_id}", method="DELETE", summary="Delete a card", envelope=False
        ),
        delete_card,
    ),
    (
        CARDS_NOTES,
        RouteSpec(
            path="/board/cards/{card_id}/notes", method="POST", summary="Mutate card notes", envelope=False
        ),
        card_notes,
    ),
    (TAGS_LIST, RouteSpec(path="/tags", summary="List tags", envelope=False), list_tags),
    (STATS_GET, RouteSpec(path="/stats", summary="Board stats", envelope=False), get_stats),
    (HASHTREE, RouteSpec(path="/hashtree", summary="Hash tree", envelope=False), get_hashtree),
    (SYNC, RouteSpec(path="/sync", summary="Sync notes and board", envelope=False), sync_notes),
):
    _router.routes.extend(
        create_router(
            _capability,
            _route,
            _handler,
            prefix=PREFIX,
            tags=("planner",),
        ).routes
    )

router = _router
