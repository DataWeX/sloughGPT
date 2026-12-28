"""Planner descriptors are projected *and served* by the boot router set.

Behaviour lives in ``tests/core-py/test_planner_router__corepy.py``; this asserts
the other half of card ``20261113_064113`` — that each ``ToolSpec`` in
``routers/planner.py`` reaches the served route table through the generated
manifest. A descriptor that registers but is never included is a 404 the
registry gate cannot see (card ``20261119_105501``'s failure class).
"""

from __future__ import annotations

from fastapi import FastAPI
from infrastructure.contract import REGISTRY
from infrastructure.route_registration import _app_paths, register_routers
from routers import get_all_routers

# Descriptor name -> (method, path) the projection must derive.
EXPECTED = {
    "planner.board.get": ("GET", "/api/planner/board"),
    "planner.board.move": ("POST", "/api/planner/board/move"),
    "planner.board.transition": ("POST", "/api/planner/transition"),
    "planner.notes.list": ("GET", "/api/planner/notes"),
    "planner.notes.create": ("POST", "/api/planner/notes"),
    "planner.notes.get": ("GET", "/api/planner/notes/{note_id}"),
    "planner.notes.update": ("PUT", "/api/planner/notes/{note_id}"),
    "planner.notes.delete": ("DELETE", "/api/planner/notes/{note_id}"),
    "planner.cards.create": ("POST", "/api/planner/board/cards"),
    "planner.cards.update": ("PUT", "/api/planner/board/cards/{card_id}"),
    "planner.cards.delete": ("DELETE", "/api/planner/board/cards/{card_id}"),
    "planner.cards.notes": ("POST", "/api/planner/board/cards/{card_id}/notes"),
    "planner.tags.list": ("GET", "/api/planner/tags"),
    "planner.stats.get": ("GET", "/api/planner/stats"),
    "planner.hashtree": ("GET", "/api/planner/hashtree"),
    "planner.sync": ("POST", "/api/planner/sync"),
}


def test_every_planner_descriptor_is_registered_and_served():
    routers = get_all_routers()
    app = FastAPI()
    register_routers(app, routers)

    rows = {row["name"]: row for row in REGISTRY.routes()}
    served = _app_paths(app)

    for name, (method, path) in EXPECTED.items():
        row = rows.get(name)
        assert row is not None, f"{name} is not in the contract registry"
        assert (row["method"], row["path"]) == (method, path), name
        assert path in served, f"{name} registers but is not mounted ({path})"
