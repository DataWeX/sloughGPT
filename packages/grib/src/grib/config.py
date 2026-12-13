"""
Shared planner configuration — single source of truth for data locations,
storage backend, and status <-> column mappings used by every tool
(``planner``, ``notes``, ``kanban``, ``planner gui``, ``planner sync``).

Resolution order (first match wins):
    1. Explicit CLI flag (per-command).
    2. Environment variable (``GRIB_NOTES_DIR``, ``GRIB_BOARD_DIR``,
       ``GRIB_BACKEND``).
    3. Canonical user config (``~/.config/dev-notes`` and
       ``~/.config/kanban``) — the DEFAULT since the canonical-state flip:
       mutable planner state must not live inside code checkouts, because
       git worktrees fork it per checkout (the 2026-10-27 149-commit local
       fork included 48 kanban/notes commits; sessions found boards with
       divergent state per worktree). One canonical store, every tool
       (CLI, GUI, web proxy) projects from it.
    4. Repository detection — now OPT-IN via ``GRIB_REPO_LOCAL=1``:
       walking up from the current directory, the first ancestor containing
       ``.kanban/board.json`` is treated as the project root, giving
       ``<root>/.dev-notes`` and ``<root>/.kanban``. Use for legacy data
       (see ``grib migrate``) or an intentionally repo-scoped board.

    Repo-local data is imported into the canonical store with
    ``grib migrate`` and exported back into the repo (for versioned
    history) with ``grib snapshot``.
"""

from __future__ import annotations

import os
from pathlib import Path

NOTES_FALLBACK = Path.home() / ".config" / "dev-notes"
BOARD_FALLBACK = Path.home() / ".config" / "kanban"
BACKENDS = ("file", "mogdb")

# Column vocabulary is the planner engine's (``planner.engine.CardState``):
# inbox -> ready -> doing -> review -> verify -> done, blocked lateral.
# The status dialect below is the *note* side; sync projects status ->
# column on every run, so the maps must retract:
# ``STATUS_TO_COLUMN[COLUMN_TO_STATUS[c]] == c`` for every column c, or a
# card parked in that column snaps back on the next sync. Legacy note
# statuses (``todo``) still project; they just land in ``ready`` now.
STATUS_TO_COLUMN = {
    "done": "done",
    "verify": "verify",
    "review": "review",
    "wip": "doing",
    "doing": "doing",
    "blocked": "blocked",
    "todo": "ready",
    "open": "ready",
    "ready": "ready",
    "inbox": "inbox",
    "": "ready",
    None: "ready",
}

COLUMN_TO_STATUS = {
    "inbox": "inbox",
    "ready": "open",
    "doing": "wip",
    "review": "review",
    "verify": "verify",
    "blocked": "blocked",
    "done": "done",
}

# Legacy board column spellings (pre-engine-vocabulary boards). Reads
# normalize through this map at the store boundary — writes stay strict
# (``validate_column`` rejects non-canonical spellings and lists the valid
# ones), so history migrates on load without new writes entering in the
# old spelling.
LEGACY_COLUMN_ALIASES = {
    "todo": "ready",
    "wip": "doing",
    "in_progress": "doing",
    "in-progress": "doing",
}


def normalize_column_name(name: str) -> str:
    """Canonical spelling for a legacy board column name (identity if current)."""
    return LEGACY_COLUMN_ALIASES.get(name, name)


STATUSES = ["inbox", "open", "wip", "doing", "done", "blocked", "review", "verify", "todo"]

STATUS_ICONS = {
    "inbox": "\u25cb",
    "open": "\u25cb",
    "wip": "\u25d0",
    "doing": "\u25d0",
    "done": "\u25cf",
    "blocked": "\u2715",
    "review": "\u25c8",
    "verify": "\u25c8",
    "todo": "\u25cb",
}


def _walk_for_board(start: Path) -> Path | None:
    """Return the nearest ancestor of *start* containing a kanban board —
    ``.kanban/board.jsonl`` (canonical) or the legacy ``.kanban/board.json``."""
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        kanban = candidate / ".kanban"
        if (kanban / "board.jsonl").is_file() or (kanban / "board.json").is_file():
            return candidate
    return None


def find_project_root(start: Path | None = None) -> Path | None:
    """Return the nearest project root that contains a kanban board.

    With an explicit *start*, only *start* and its ancestors are searched.
    Without one, the current directory is searched first, then the directory
    tree of the installed ``planner`` package itself. The package fallback
    keeps every planner tool (``notes``, ``kanban``, ``planner gui``) pointed
    at the repository's board even when launched from a directory outside the
    repo (the package is typically an editable install living inside it).
    Returns ``None`` when no ancestor qualifies.
    """
    if start is not None:
        return _walk_for_board(start)
    root = _walk_for_board(Path(os.getcwd()))
    if root is not None:
        return root
    return _walk_for_board(Path(__file__))


def project_notes_dir(root: Path) -> Path:
    return root / ".dev-notes"


def project_board_dir(root: Path) -> Path:
    return root / ".kanban"


def repo_local_enabled() -> bool:
    """True when ``GRIB_REPO_LOCAL`` opts into per-checkout state."""
    return os.environ.get("GRIB_REPO_LOCAL", "") not in ("", "0", "false", "False")


def default_notes_dir() -> Path:
    """Notes directory: env override > canonical user config > repo-local (opt-in)."""
    env = os.environ.get("GRIB_NOTES_DIR")
    if env:
        return Path(env)
    if repo_local_enabled():
        root = find_project_root()
        if root is not None:
            return project_notes_dir(root)
    return NOTES_FALLBACK


def default_board_dir() -> Path:
    """Board directory: env override > canonical user config > repo-local (opt-in)."""
    env = os.environ.get("GRIB_BOARD_DIR")
    if env:
        return Path(env)
    if repo_local_enabled():
        root = find_project_root()
        if root is not None:
            return project_board_dir(root)
    return BOARD_FALLBACK


def default_backend(notes_dir: Path | None = None) -> str:
    """Storage backend: env override > inferred from the notes directory.

    ``GRIB_BACKEND`` wins when set to a known backend. Otherwise the
    backend is inferred from the resolved notes directory: a MogDB journal
    (``store/notes.journal.jsonl``) selects ``mogdb``; everything else
    defaults to ``file``. Pass *notes_dir* explicitly to infer from a
    directory other than the default.
    """
    backend = os.environ.get("GRIB_BACKEND")
    if backend in BACKENDS:
        return backend
    dir_path = Path(notes_dir or default_notes_dir())
    if (dir_path / "store" / "notes.journal.jsonl").is_file():
        return "mogdb"
    return "file"
