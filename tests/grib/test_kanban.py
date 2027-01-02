"""
Tests for the planner store and CLI — board operations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from grib.cli import main as cli_main
from grib.store import PlannerStore


@pytest.fixture(autouse=True)
def _reset():
    from grib.store import reset_store

    reset_store()
    yield
    reset_store()


@pytest.fixture
def store(tmp_path):
    return PlannerStore(board_dir=tmp_path / "board", notes_dir=tmp_path / "notes")


def _run(store_dir, *parts) -> tuple[int, str]:
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            code = cli_main(["--board-dir", str(store_dir), "--notes-dir", str(store_dir), *parts])
        except SystemExit as e:
            code = e.code or 1
    return code, buf.getvalue()


def _add(store_dir, title, *extra) -> tuple[int, str]:
    return _run(store_dir, "board", "add", title, *extra)


# ── Store tests ──────────────────────────────────────────────────────────


class TestPlannerStore:
    def test_add_card(self, store):
        card = store.add_card("Test card", column="inbox", priority="high")
        assert card.title == "Test card"
        assert card.column == "inbox"
        assert card.priority == "high"
        assert card.id

    def test_get_card(self, store):
        card = store.add_card("Findable")
        found = store.get_card(card.id)
        assert found is not None
        assert found.title == "Findable"

    def test_get_card_missing(self, store):
        assert store.get_card("nonexistent") is None

    def test_update_card(self, store):
        card = store.add_card("Update me")
        updated = store.update_card(card.id, title="Updated", priority="critical")
        assert updated is not None
        assert updated.title == "Updated"
        assert updated.priority == "critical"

    def test_delete_card(self, store):
        card = store.add_card("Delete me")
        assert store.delete_card(card.id) is True
        assert store.get_card(card.id) is None

    def test_delete_card_missing(self, store):
        assert store.delete_card("nonexistent") is False

    def test_move_card(self, store):
        card = store.add_card("Move me", column="inbox")
        assert store.move_card(card.id, "done") is True
        assert store.get_card(card.id).column == "done"

    def test_move_card_missing(self, store):
        assert store.move_card("nonexistent", "done") is False

    def test_list_cards(self, store):
        store.add_card("A", column="inbox")
        store.add_card("B", column="done")
        assert len(store.list_cards()) == 2
        assert len(store.list_cards(column="inbox")) == 1

    def test_list_cards_by_assignee(self, store):
        store.add_card("Mine", assignee="mana")
        store.add_card("Theirs")
        results = store.list_cards(assignee="mana")
        assert [c.title for c in results] == ["Mine"]

    def test_search_cards(self, store):
        store.add_card("Engine tuning", tags=["kernel"], description="sweep the camshaft")
        store.add_card("Paint the wall", tags=["ui"])
        results = store.search_cards("engine")
        assert len(results) == 1
        assert results[0].title == "Engine tuning"

    def test_search_cards_by_tag(self, store):
        store.add_card("A", tags=["kernel"])
        store.add_card("B", tags=["ui"])
        results = store.search_cards("kernel")
        assert len(results) == 1
        assert results[0].title == "A"

    def test_search_cards_by_description(self, store):
        store.add_card("A", description="spinny bits")
        store.add_card("B", description="nothing")
        results = store.search_cards("spinny")
        assert len(results) == 1

    def test_get_tags(self, store):
        store.add_card("A", tags=["kernel", "bug"])
        store.add_card("B", tags=["kernel"])
        tags = store.get_tags()
        assert tags["kernel"] == 2
        assert tags["bug"] == 1

    def test_get_stats(self, store):
        store.add_card("A", column="inbox")
        store.add_card("B", column="done")
        stats = store.get_stats()
        assert stats["total"] == 2
        assert stats["byColumn"]["inbox"] == 1
        assert stats["byColumn"]["done"] == 1

    def test_archive_done(self, store):
        store.add_card("Keep", column="doing")
        store.add_card("Done one", column="done")
        archived = store.archive_done()
        assert archived == 1
        cards = store.list_cards()
        assert len(cards) == 1
        assert cards[0].title == "Keep"

    def test_archive_done_empty(self, store):
        store.add_card("Keep", column="inbox")
        assert store.archive_done() == 0

    def test_block_and_unblock_card(self, store):
        blocker = store.add_card("Blocker")
        blocked = store.add_card("Blocked")
        assert store.block_card(blocked.id, blocker.id) is not None
        assert store.is_blocked(blocked.id) is True
        assert store.unblock_card(blocked.id, blocker.id) is not None
        assert store.is_blocked(blocked.id) is False

    def test_block_duplicate_ignored(self, store):
        blocker = store.add_card("Blocker")
        blocked = store.add_card("Blocked")
        store.block_card(blocked.id, blocker.id)
        store.block_card(blocked.id, blocker.id)
        assert len(store.get_card(blocked.id).blocked_by) == 1

    def test_add_card_with_type(self, store):
        card = store.add_card("Bug fix", card_type="bug")
        assert card.card_type == "bug"

    def test_edit_card_type(self, store):
        card = store.add_card("Task")
        updated = store.update_card(card.id, card_type="feature")
        assert updated.card_type == "feature"

    def test_update_card_ignores_unknown_keys(self, store):
        card = store.add_card("Stable")
        updated = store.update_card(card.id, bogus="x")
        assert updated is not None
        assert store.get_card(card.id).title == "Stable"


# ── CLI tests ────────────────────────────────────────────────────────────


class TestCLI:
    def test_board_add_and_show(self, tmp_path):
        code, out = _add(tmp_path, "My Task", "--column", "inbox", "--priority", "high")
        assert code == 0
        assert "Created" in out

        code, out = _run(tmp_path, "board", "show")
        assert code == 0
        assert "My Task" in out

    def test_board_add_with_all_fields(self, tmp_path):
        code, out = _add(
            tmp_path,
            "Ship v2",
            "--column",
            "doing",
            "--priority",
            "high",
            "--tags",
            "kernel,os",
            "--description",
            "release the kraken",
        )
        assert code == 0

        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        cards = store.list_cards()
        assert len(cards) == 1
        card = cards[0]
        assert card.title == "Ship v2"
        assert card.column == "doing"
        assert card.priority == "high"
        assert card.tags == ["kernel", "os"]
        assert "release the kraken" in card.description

    def test_board_move(self, tmp_path):
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        card = store.add_card("Movable", column="inbox")
        code, out = _run(tmp_path, "board", "move", card.id, "done")
        assert code == 0
        assert "Moved" in out

    def test_board_delete(self, tmp_path):
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        card = store.add_card("Doomed")
        code, out = _run(tmp_path, "board", "delete", card.id)
        assert code == 0
        assert "Deleted" in out

    def test_board_tags(self, tmp_path):
        _add(tmp_path, "A", "--tags", "kernel,bug")
        code, out = _run(tmp_path, "board", "tags")
        assert code == 0
        assert "kernel" in out

    def test_board_stats(self, tmp_path):
        _add(tmp_path, "One", "--column", "done")
        code, out = _run(tmp_path, "board", "stats")
        assert code == 0
        assert "Total cards: 1" in out

    def test_board_show_empty(self, tmp_path):
        code, out = _run(tmp_path, "board", "show")
        assert code == 0
        assert "(empty)" in out

    def test_board_show_unknown_card(self, tmp_path):
        code, out = _run(tmp_path, "board", "show", "00000000_nope")
        assert code == 1

    def test_board_move_unknown_column(self, tmp_path):
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        card = store.add_card("Stay")
        code, out = _run(tmp_path, "board", "move", card.id, "frozen")
        assert code == 1

    def test_board_delete_unknown(self, tmp_path):
        code, out = _run(tmp_path, "board", "delete", "00000000_nope")
        assert code == 1

    def test_note_new_and_list(self, tmp_path):
        code, out = _run(tmp_path, "note", "new", "My Note", "--tags", "dev")
        assert code == 0
        assert "Created note" in out

        code, out = _run(tmp_path, "note", "list")
        assert code == 0
        assert "My Note" in out

    def test_sync(self, tmp_path):
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        store.create_note("Synced Task", status="wip")
        code, out = _run(tmp_path, "sync")
        assert code == 0
        assert "1 new card" in out

    def test_unknown_command(self, tmp_path):
        code, _ = _run(tmp_path, "nonexistent")
        assert code != 0

    def test_no_command_prints_help(self, tmp_path):
        code, out = _run(tmp_path)
        assert code == 0
        assert "usage:" in out

    def test_board_index_then_query_filters(self, tmp_path):
        """`board index` rebuilds the read-only query index; `board query`
        filters through it (both CLI handlers were uncovered, F5 — the
        index class itself is tested in test_board_index.py)."""
        _add(tmp_path, "Indexed Task", "--column", "inbox")
        code, out = _run(tmp_path, "board", "index")
        assert code == 0
        assert "Indexed 1" in out
        code, out = _run(tmp_path, "board", "query", "--column", "inbox")
        assert code == 0
        assert "Indexed Task" in out
        assert "1 card(s)" in out


# ── Column vocabulary ──────────────────────────────────────────────────────


class TestColumnValidation:
    """The column name is a primary key: every write path must reject retired
    or misspelled spellings (in_progress, in-progress, TODO) so the board
    can never drift away from its schema header again."""

    def test_add_rejects_retired_spelling(self, store):
        with pytest.raises(ValueError, match="Invalid column: in_progress"):
            store.add_card("Legacy", column="in_progress")

    def test_add_rejects_case_drift(self, store):
        with pytest.raises(ValueError, match="Invalid column: TODO"):
            store.add_card("Shouty", column="TODO")

    def test_add_accepts_canonical_wip(self, store):
        card = store.add_card("Real work", column="doing")
        assert card.column == "doing"

    def test_rejected_add_writes_nothing(self, store):
        with pytest.raises(ValueError):
            store.add_card("Ghost", column="in_progress")
        assert store.load_board().cards == []

    def test_move_rejects_unknown_column_and_leaves_card(self, store):
        card = store.add_card("Mover", column="inbox")
        with pytest.raises(ValueError, match="Invalid column: in-progress"):
            store.move_card(card.id, "in-progress")
        assert store.get_card(card.id).column == "inbox"

    def test_update_column_rejects_unknown_and_leaves_card(self, store):
        card = store.add_card("Updater", column="inbox")
        with pytest.raises(ValueError, match="Invalid column: in_progress"):
            store.update_card(card.id, column="in_progress")
        assert store.get_card(card.id).column == "inbox"

    def test_valid_move_still_works(self, store):
        card = store.add_card("Mover", column="inbox")
        assert store.move_card(card.id, "review") is True
        assert store.get_card(card.id).column == "review"

    def test_cli_add_rejects_unknown_column(self, tmp_path):
        code, _ = _add(tmp_path, "Nope", "--column", "in_progress")
        assert code == 1
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        assert store.load_board().cards == []

    def test_cli_move_rejects_unknown_column(self, tmp_path):
        code, _ = _add(tmp_path, "Mover")
        assert code == 0
        store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
        card = store.load_board().cards[0]
        code, _ = _run(tmp_path, "board", "move", card.id, "in_progress")
        assert code == 1
        assert store.get_card(card.id).column == "inbox"


class TestReadPathColumnValidation:
    """Defense on READ (card b538ecbd): board.jsonl is hand-editable by
    design, so write-path rejection alone is not enough — load_board() must
    coerce an undeclared column to a real one and warn, instead of producing
    a card that board show never renders while stats counts it (the two
    views then disagree on the total)."""

    HEADER = json.dumps(
        {
            "schema": "planner/1",
            "name": "Main",
            "columns": [
                {"name": "todo"},
                {"name": "wip"},
                {"name": "review"},
                {"name": "done"},
            ],
        }
    )

    def _write_board(self, store, *cards):
        lines = [self.HEADER, *(json.dumps(c) for c in cards)]
        store._board_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_load_board_coerces_undeclared_column(self, store):
        self._write_board(
            store,
            {"id": "good-1", "title": "Good", "column": "wip"},
            {"id": "bad-1", "title": "Hand-edited", "column": "in-progres"},
        )
        cards = {c.id: c for c in store.load_board().cards}
        # The phantom card stays visible (coerced, not dropped); the healthy
        # card's legacy column canonicalizes (wip -> doing) on read.
        assert set(cards) == {"good-1", "bad-1"}
        assert cards["bad-1"].column == "ready"
        assert cards["good-1"].column == "doing"

    def test_load_board_warns_on_undeclared_column(self, store, caplog):
        self._write_board(store, {"id": "bad-1", "title": "Typo", "column": "in-progres"})
        with caplog.at_level("WARNING", logger="grib.store"):
            store.load_board()
        assert any("in-progres" in r.message for r in caplog.records)

    def test_stats_and_load_agree_when_phantom_present(self, store):
        # DONE-WHEN 3: show (header columns) and stats (card counts) must
        # report the same universe once read-path coercion applies.
        self._write_board(
            store,
            {"id": "good-1", "title": "Good", "column": "done"},
            {"id": "bad-1", "title": "Phantom", "column": "in-progres"},
        )
        stats = store.get_stats()
        board = store.load_board()
        assert stats["total"] == len(board.cards) == 2
        assert "in-progres" not in stats["byColumn"]
        assert stats["byColumn"]["ready"] == 1
        declared = {c["name"] for c in board.columns}
        assert set(stats["byColumn"]) <= declared

    def test_repo_board_every_card_in_declared_set(self):
        # Recurrence guard for the REAL artifact (DONE-WHEN 4): three cards
        # sat in a phantom 'in-progress' column for days — invisible to
        # board show, counted by stats, unrepairable by sync (their notes
        # were gone).
        repo_board = Path(__file__).resolve().parents[2] / ".kanban" / "board.jsonl"
        if not repo_board.exists():
            pytest.skip("repo board not present in this checkout")
        store = PlannerStore(board_dir=repo_board.parent)
        board = store.load_board()
        declared = {c["name"] for c in board.columns}
        offenders = [c.id for c in board.cards if c.column not in declared]
        assert offenders == [], f"cards outside declared columns: {offenders}"


def test_move_card_engine_validates_legacy_board_and_alias_targets(tmp_path):
    """A legacy board migrates to canonical columns on load and is then
    engine-validated; legacy target aliases (wip→doing) are accepted and
    illegal canonical transitions are rejected, not forced."""
    from grib.kanban import Board, ColumnDef, KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    legacy = Board(
        name="legacy",
        columns=[
            ColumnDef(name="todo", wip_limit=0, order=0),
            ColumnDef(name="wip", wip_limit=0, order=1),
            ColumnDef(name="review", wip_limit=0, order=2),
            ColumnDef(name="done", wip_limit=0, order=3),
        ],
        cards=[],
    )
    store._bk.save(legacy, allow_wipe=True)

    # loading migrates legacy columns to canonical (todo→ready, wip→doing)
    loaded = store.load_board()
    names = {c.name for c in loaded.columns}
    assert "ready" in names and "doing" in names and "todo" not in names

    card = store.add_card("legacy move", column="ready")
    # legacy target alias "wip" -> doing: ready->doing legal
    moved = store.move_card(card.id, "wip", validate=True)
    assert moved is not None and moved.column == "doing"
    # doing -> done illegal -> rejected, not forced
    assert store.move_card(card.id, "done", validate=True) is None
    after = next(c for c in store.load_board().cards if c.id == card.id)
    assert after.column == "doing"


def test_engine_board_view_maps_legacy_and_rejects_ambiguous():
    from grib.kanban import Board, ColumnDef, _engine_board_view

    ok = Board(
        name="ok",
        columns=[
            ColumnDef(name="todo", wip_limit=0, order=0),
            ColumnDef(name="wip", wip_limit=0, order=1),
            ColumnDef(name="done", wip_limit=0, order=2),
        ],
        cards=[],
    )
    cols, _cards, col_map = _engine_board_view(ok)
    assert col_map == {"todo": "ready", "wip": "doing", "done": "done"}
    assert cols[0]["name"] == "ready" and cols[1]["name"] == "doing"

    # ambiguous: two columns mapping to the same state -> None (no half-validate)
    amb = Board(
        name="amb",
        columns=[
            ColumnDef(name="todo", wip_limit=0, order=0),
            ColumnDef(name="ready", wip_limit=0, order=1),
        ],
        cards=[],
    )
    assert _engine_board_view(amb) is None

    # unmappable column -> None
    bad = Board(
        name="bad",
        columns=[
            ColumnDef(name="todo", wip_limit=0, order=0),
            ColumnDef(name="customcol", wip_limit=0, order=1),
        ],
        cards=[],
    )
    assert _engine_board_view(bad) is None


def test_move_card_unmappable_column_falls_back_to_raw(tmp_path):
    """A board with an unmappable column still allows raw moves (no half-validate)."""
    from grib.kanban import Board, ColumnDef, KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    board = Board(
        name="odd",
        columns=[
            ColumnDef(name="todo", wip_limit=0, order=0),
            ColumnDef(name="customcol", wip_limit=0, order=1),
        ],
        cards=[],
    )
    store._bk.save(board, allow_wipe=True)
    # load normalizes todo→ready but leaves customcol; customcol is unmappable
    card = store.add_card("odd move", column="ready")
    moved = store.move_card(card.id, "customcol", validate=True)
    assert moved is not None
    assert moved.column == "customcol"


def test_delete_card_clears_blocked_by_references(tmp_path):
    """Deleting a blocker must not leave dangling blocked_by references."""
    from grib.kanban import KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    blocker = store.add_card("blocker", column="inbox")
    target = store.add_card("target", column="inbox")
    assert store.block_card(target.id, blocker.id) is not None

    assert store.delete_card(blocker.id) is True
    after = next(c for c in store.load_board().cards if c.id == target.id)
    assert after.blocked_by == []


def test_move_column_reorders_and_respects_bounds(tmp_path):
    from grib.kanban import Board, ColumnDef, KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    board = Board(
        name="b",
        columns=[
            ColumnDef(name="a", wip_limit=0, order=0),
            ColumnDef(name="b", wip_limit=0, order=1),
            ColumnDef(name="c", wip_limit=0, order=2),
        ],
        cards=[],
    )
    store._bk.save(board, allow_wipe=True)

    assert store.move_column("a", 1) is True
    names = [c.name for c in store.load_board().columns]
    assert names == ["b", "a", "c"]
    assert [c.order for c in store.load_board().columns] == [0, 1, 2]

    # boundary: "b" is now first; moving up is a no-op False
    assert store.move_column("b", -1) is False
    # missing column -> False
    assert store.move_column("zzz", 1) is False


def test_move_column_to_before_and_after(tmp_path):
    from grib.kanban import Board, ColumnDef, KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    board = Board(
        name="b",
        columns=[
            ColumnDef(name="a", wip_limit=0, order=0),
            ColumnDef(name="b", wip_limit=0, order=1),
            ColumnDef(name="c", wip_limit=0, order=2),
        ],
        cards=[],
    )
    store._bk.save(board, allow_wipe=True)

    assert store.move_column_to("b", "c", before=False) is True
    assert [x.name for x in store.load_board().columns] == ["a", "c", "b"]
    assert store.move_column_to("c", "a", before=True) is True
    assert [x.name for x in store.load_board().columns] == ["c", "a", "b"]
    # same column -> no-op True
    assert store.move_column_to("a", "a") is True
    # missing target -> False
    assert store.move_column_to("a", "zzz") is False


def test_checklist_crud_and_roundtrip(tmp_path):
    from grib.kanban import KanbanStore

    store = KanbanStore(board_dir=tmp_path / "board")
    card = store.add_card("task with checklist", column="inbox")

    it = store.add_checklist_item(card.id, "write tests")
    assert it is not None and it["done"] is False
    store.add_checklist_item(card.id, "ship it")
    assert store.set_checklist_item(card.id, it["id"], True)["done"] is True

    # persists through reload (to_dict/from_dict round-trip)
    reloaded = store.load_board()
    c = next(x for x in reloaded.cards if x.id == card.id)
    assert len(c.checklist) == 2
    assert any(i["text"] == "write tests" and i["done"] is True for i in c.checklist)
    assert any(i["text"] == "ship it" and i["done"] is False for i in c.checklist)

    assert store.delete_checklist_item(card.id, it["id"]) is True
    after = next(x for x in store.load_board().cards if x.id == card.id)
    assert len(after.checklist) == 1

    # guards
    assert store.add_checklist_item(card.id, "   ") is None
    assert store.set_checklist_item(card.id, "nope", True) is None
    assert store.delete_checklist_item(card.id, "nope") is False
