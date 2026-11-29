"""Namespace the CLI: store-touching commands are reachable under
``grib note ...`` / ``grib board ...``, not only as bare top-level verbs.

The top-level spellings (``grib sync``, ``grib verify``, ...) stay supported
on purpose — docs, ``scripts/kanban_sync.sh`` and other sessions' habits call
them. The nested form is a projection of the SAME handlers, never a
replacement, so both spellings must behave byte-identically.
"""

from __future__ import annotations

import contextlib
import io
import uuid

import pytest
from grib.cli import build_parser
from grib.cli import main as cli_main
from grib.store import reset_store


@pytest.fixture(autouse=True)
def _reset():
    reset_store()
    yield
    reset_store()


def _run(store_dir, *parts) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            code = cli_main(["--board-dir", str(store_dir), "--notes-dir", str(store_dir), *parts])
        except SystemExit as e:
            code = e.code or 1
    return code, buf.getvalue()


def _seed(store_dir, title: str = "Seeded") -> None:
    """Create a note WITHOUT a card.

    Via the CLI, `note new` auto-syncs (_auto_sync), so seeding that way
    would pre-create the card and make every sync assertion see a no-op.
    """
    from grib.store import PlannerStore

    PlannerStore(board_dir=store_dir, notes_dir=store_dir).create_note(title)


# ── Nested paths dispatch to the real handlers ───────────────────────────


def test_board_sync_creates_cards(tmp_path):
    _seed(tmp_path)
    code, out = _run(tmp_path, "board", "sync")
    assert code == 0, out
    assert "1 new card" in out


def test_kanban_alias_sync_dispatches_too(tmp_path):
    """`grib kanban sync` must work — the alias is part of the surface."""
    _seed(tmp_path)
    code, out = _run(tmp_path, "kanban", "sync")
    assert code == 0, out
    assert "1 new card" in out


def test_note_verify_dispatches_to_verify_handler(tmp_path):
    """Exit 1 + verify's own message, not argparse's exit 2 + usage.

    An unregistered nested command would surface as `invalid choice` (2);
    reaching _verify with no match is 1 with `verify: no note matching`.
    """
    ghost = f"definitely-no-note-{uuid.uuid4().hex}"
    code, out = _run(tmp_path, "note", "verify", ghost)
    assert code == 1, out
    assert "verify: no note matching" in out
    assert "invalid choice" not in out


def test_board_snapshot_dispatches(tmp_path):
    _seed(tmp_path)
    _run(tmp_path, "board", "sync")
    repo = tmp_path / "repo"
    repo.mkdir()
    code, out = _run(tmp_path, "board", "snapshot", "--repo", str(repo))
    assert code == 0, out


def test_board_export_dispatches(tmp_path):
    _seed(tmp_path)
    _run(tmp_path, "board", "sync")
    repo = tmp_path / "repo"
    repo.mkdir()
    code, out = _run(tmp_path, "board", "export", "--repo", str(repo))
    assert code == 0, out
    assert (repo / ".kanban" / "board.jsonl").exists()


# ── Both spellings must be equivalent ────────────────────────────────────


def test_sync_spellings_produce_identical_output(tmp_path):
    from grib.store import reset_store

    top = tmp_path / "top"
    nested = tmp_path / "nested"
    top.mkdir()
    nested.mkdir()
    for d in (top, nested):
        reset_store()  # get_store() is a singleton — rebind per directory
        _seed(d)

    reset_store()
    code_a, out_a = _run(top, "sync", "--quiet")
    reset_store()
    code_b, out_b = _run(nested, "board", "sync", "--quiet")

    assert (code_a, out_a) == (code_b, out_b)


def test_verify_spellings_produce_identical_output(tmp_path):
    ghost = f"definitely-no-note-{uuid.uuid4().hex}"
    code_a, out_a = _run(tmp_path, "verify", ghost)
    code_b, out_b = _run(tmp_path, "note", "verify", ghost)

    assert (code_a, out_a) == (code_b, out_b)


# ── Surface shape: both spellings parse, dispatch keys stay aligned ─────


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["sync"], ("sync", None)),
        (["board", "sync"], ("board", "sync")),
        (["kanban", "sync"], ("kanban", "sync")),
        (["verify", "x"], ("verify", None)),
        (["note", "verify", "x"], ("note", "verify")),
        (["notes", "verify", "x"], ("notes", "verify")),
        (["snapshot"], ("snapshot", None)),
        (["board", "snapshot"], ("board", "snapshot")),
        (["export"], ("export", None)),
        (["board", "export"], ("board", "export")),
        # Both-stores admin verbs stay top-level.
        (["migrate"], ("migrate", None)),
        (["gui"], ("gui", None)),
    ],
)
def test_spellings_parse_to_expected_dispatch_keys(argv, expected):
    args = build_parser().parse_args(argv)
    assert (args.command, getattr(args, "subcommand", None)) == expected


def test_nested_sync_exposes_same_flags_as_top_level():
    top = build_parser().parse_args(["sync", "--quiet", "--prune"])
    nested = build_parser().parse_args(["board", "sync", "--quiet", "--prune"])
    assert (top.quiet, top.prune) == (nested.quiet, nested.prune) == (True, True)


def test_nested_verify_exposes_same_flags_as_top_level():
    top = build_parser().parse_args(["verify", "x", "--repo", "/r", "--board-file", "/b"])
    nested = build_parser().parse_args(
        ["note", "verify", "x", "--repo", "/r", "--board-file", "/b"]
    )
    assert (top.note, top.repo, top.board_file) == (
        nested.note,
        nested.repo,
        nested.board_file,
    )


def test_note_update_accepts_an_id_prefix(tmp_path):
    """A prefix that resolves uniquely must work for update, not only show."""
    from grib.store import PlannerStore

    _seed(tmp_path, "Prefixed update")
    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    note_id = store.list_notes()[0].id

    code, out = _run(tmp_path, "note", "update", note_id[:19], "--status", "done")

    assert code == 0, out
    assert store.get_note(note_id).status == "done"


def test_note_delete_accepts_an_id_prefix(tmp_path):
    from grib.store import PlannerStore

    _seed(tmp_path, "Prefixed delete")
    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    note_id = store.list_notes()[0].id

    code, out = _run(tmp_path, "note", "delete", note_id[:19])

    assert code == 0, out
    assert store.get_note(note_id) is None


def test_note_update_still_fails_cleanly_on_a_miss(tmp_path):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code, _ = _run(tmp_path, "note", "update", "no-such-note", "--status", "done")
    assert code == 1
    assert "Note not found" in err.getvalue()


# ── Empty text is never an implicit wipe ─────────────────────────────────
#
# Measured 2026-11-29: `grib note update <id> --body "$(cat missing-file)"`
# passed an empty string and silently replaced a 1,155-character note body
# with nothing; the journal keeps no previous version, so recovery needed a
# backup. An empty value is almost always a shell accident, so it is refused
# and clearing becomes its own explicit flag. Long bodies also stop needing
# shell quoting: `--body-file` / `--description-file` read the text directly.


def _run_err(store_dir, *parts) -> tuple[int, str]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code, _ = _run(store_dir, *parts)
    return code, err.getvalue()


def _note_with_body(store_dir, body: str = "original body"):
    from grib.store import PlannerStore

    store = PlannerStore(board_dir=store_dir, notes_dir=store_dir)
    note = store.create_note("Body guard", body=body)
    return store, note


def test_note_update_refuses_an_empty_body(tmp_path):
    store, note = _note_with_body(tmp_path)

    code, err = _run_err(tmp_path, "note", "update", note.id, "--body", "")

    assert code == 2
    assert "--clear-body" in err
    assert store.get_note(note.id).body == "original body"


def test_note_update_clear_body_is_explicit(tmp_path):
    store, note = _note_with_body(tmp_path)

    code, out = _run(tmp_path, "note", "update", note.id, "--clear-body")

    assert code == 0, out
    assert store.get_note(note.id).body == ""


def test_note_update_reads_the_body_from_a_file(tmp_path):
    store, note = _note_with_body(tmp_path)
    body = "line one\nline two — quotes ' \" and $dollars stay literal\n"
    (tmp_path / "body.txt").write_text(body)

    code, out = _run(tmp_path, "note", "update", note.id, "--body-file", str(tmp_path / "body.txt"))

    assert code == 0, out
    assert store.get_note(note.id).body == body


def test_note_update_rejects_body_with_body_file(tmp_path):
    store, note = _note_with_body(tmp_path)
    (tmp_path / "body.txt").write_text("from file")

    code, err = _run_err(
        tmp_path,
        "note",
        "update",
        note.id,
        "--body",
        "inline",
        "--body-file",
        str(tmp_path / "body.txt"),
    )

    assert code == 2
    assert "mutually exclusive" in err
    assert store.get_note(note.id).body == "original body"


def test_note_update_rejects_clear_body_with_body(tmp_path):
    store, note = _note_with_body(tmp_path)

    code, err = _run_err(tmp_path, "note", "update", note.id, "--clear-body", "--body", "x")

    assert code == 2
    assert "cannot be combined" in err
    assert store.get_note(note.id).body == "original body"


def test_note_update_reports_an_unreadable_body_file(tmp_path):
    store, note = _note_with_body(tmp_path)

    code, err = _run_err(
        tmp_path, "note", "update", note.id, "--body-file", str(tmp_path / "nope.txt")
    )

    assert code == 2
    assert "cannot read" in err
    assert store.get_note(note.id).body == "original body"


def test_board_edit_refuses_an_empty_description(tmp_path):
    """board edit writes the backing note, so it carries the same guard."""
    from grib.store import PlannerStore

    _seed(tmp_path, "Board body guard")
    assert _run(tmp_path, "board", "sync")[0] == 0
    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    card = store.list_cards()[0]
    note = next(n for n in store.list_notes() if n.card_id == card.id)
    store.update_note(note.id, body="original body")

    code, err = _run_err(tmp_path, "board", "edit", card.id, "--description", "")

    assert code == 2
    assert "--clear-description" in err
    assert store.get_note(note.id).body == "original body"


def test_board_edit_reads_the_description_from_a_file(tmp_path):
    from grib.store import PlannerStore

    _seed(tmp_path, "Board file guard")
    assert _run(tmp_path, "board", "sync")[0] == 0
    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    card = store.list_cards()[0]
    (tmp_path / "desc.md").write_text("## from file\n\nno quoting needed\n")

    code, out = _run(
        tmp_path, "board", "edit", card.id, "--description-file", str(tmp_path / "desc.md")
    )

    assert code == 0, out
    note = next(n for n in store.list_notes() if n.card_id == card.id)
    assert store.get_note(note.id).body == "## from file\n\nno quoting needed\n"


def test_note_new_reads_the_body_from_a_file(tmp_path):
    from grib.store import PlannerStore

    (tmp_path / "body.md").write_text("# long body\n\nwith 'quotes' and $signs\n")

    code, out = _run(
        tmp_path, "note", "new", "Filed from a file", "--body-file", str(tmp_path / "body.md")
    )

    assert code == 0, out
    store = PlannerStore(board_dir=tmp_path, notes_dir=tmp_path)
    assert store.list_notes()[0].body == "# long body\n\nwith 'quotes' and $signs\n"


def test_note_new_refuses_an_empty_body(tmp_path):
    code, err = _run_err(tmp_path, "note", "new", "Empty body", "--body", "")

    assert code == 2
    assert "refusing to wipe" in err
