"""
planner.store — unified JSONL store for board cards and notes.

Single source of truth for both kanban cards and dev journal notes,
stored as JSONL files that match the web API format.

Board: <repo>/.kanban/board.jsonl
Notes: <repo>/.dev-notes/store/notes.journal.jsonl

Usage::

    from grib.store import PlannerStore

    store = PlannerStore()
    card = store.add_card("Fix boot order", column="inbox", priority="high")
    note = store.create_note("Debugged init script", status="done")
    store.sync()  # reconcile notes ↔ board
"""

from __future__ import annotations

import fcntl
import hashlib
import heapq
import json
import logging
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from . import config
from .ids import make_readable_id

logger = logging.getLogger("grib.store")

# Journal schema this code writes and can safely rewrite. A line may carry
# ``schema`` (absent = v1, pre-``card_id``); ``_write_notes`` refuses to rewrite
# a store written by a newer grib, because every write serializes ALL notes —
# a model that predates a field would silently truncate it from every line
# (measured 2026-11-28: a stale installed grib erased all 383 card_id links).
SCHEMA_VERSION = 2

# ── Data Models ──────────────────────────────────────────────────────────


@dataclass
class Card:
    """A single kanban card."""

    id: str = ""
    title: str = ""
    description: str = ""
    column: str = "inbox"
    priority: str = "medium"
    tags: list[str] = field(default_factory=list)
    assignee: str = ""
    due_date: str = ""
    sprint: str = ""
    gh: str = ""
    card_type: str = ""
    blocked_by: list[str] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    # Hash chain (canonical ordering + tamper evidence; -1 = not yet chained)
    chain_index: int = -1
    chain_prev: str = ""
    chain_hash: str = ""
    # Edit counter: bumped on every content mutation (update/move/block).
    # Derived metadata — deliberately NOT hashed (see _UNHASHED_FIELDS), so
    # adding it cannot invalidate the stored hashes of legacy cards.
    rev: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Card:
        chain_index = d.get("chain_index", -1)
        rev = d.get("rev", 0)
        return cls(
            id=d.get("id", ""),
            title=d.get("title", ""),
            description=d.get("description", ""),
            column=d.get("column", "inbox"),
            priority=d.get("priority", "medium"),
            tags=d.get("tags", []),
            assignee=d.get("assignee", ""),
            due_date=d.get("due_date", d.get("dueDate", "")),
            sprint=d.get("sprint", ""),
            gh=d.get("gh", ""),
            card_type=d.get("card_type", d.get("type", "")),
            blocked_by=d.get("blocked_by", []),
            notes=d.get("notes", []),
            created_at=d.get("created_at", d.get("createdAt", "")),
            updated_at=d.get("updated_at", d.get("updatedAt", "")),
            chain_index=chain_index if isinstance(chain_index, int) else -1,
            chain_prev=d.get("chain_prev", "") or "",
            chain_hash=d.get("chain_hash", "") or "",
            rev=rev if isinstance(rev, int) else 0,
        )


@dataclass
class Note:
    """A dev journal note."""

    id: str = ""
    title: str = ""
    body: str = ""
    status: str = "open"
    tags: list[str] = field(default_factory=list)
    sprint: str = ""
    gh: str = ""
    assignee: str = ""
    #: Legacy-md field the GUI still exposes (the CLI's ``--author`` maps to
    #: ``assignee``). Stored so the one-store GUI does not drop it.
    author: str = ""
    created_at: str = ""
    updated_at: str = ""
    # The ticket this note belongs to. Written once by sync, then never
    # re-derived: the note id may churn when the note is edited, the card id
    # must not (user ruling 2026-11-27 — the card is the durable record).
    card_id: str = ""
    # Keys this model does not know about, kept verbatim so a round-trip never
    # truncates a field written by a newer grib. The schema guard in
    # ``_write_notes`` refuses to rewrite a store newer than this code, so
    # these survive only when the version is supported.
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("extra", None)
        # Fields a newer writer added ride along untouched.
        d.update(self.extra)
        # Same contract as ``_card_line``: a link that has never been made is
        # absent, not "" — so legacy journal lines stay byte-identical and
        # linking one note does not rewrite the other 400.
        if not d.get("author"):
            d.pop("author", None)
        if not d.get("card_id"):
            d.pop("card_id", None)
        else:
            # Only a line that uses v2 features declares v2, so untouched
            # legacy lines never grow a key they did not have.
            d["schema"] = SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Note:
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        return cls(
            id=d.get("id", ""),
            title=d.get("title", ""),
            body=d.get("body", ""),
            status=d.get("status", "open"),
            tags=d.get("tags", []),
            sprint=d.get("sprint", ""),
            gh=d.get("gh", ""),
            assignee=d.get("assignee", ""),
            author=d.get("author", ""),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
            card_id=d.get("card_id", ""),
            extra={k: v for k, v in d.items() if k not in known},
        )


@dataclass
class Board:
    """The kanban board state."""

    name: str = "Main"
    columns: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"name": "inbox", "wip_limit": 0, "order": 0},
            {"name": "ready", "wip_limit": 0, "order": 1},
            {"name": "doing", "wip_limit": 3, "order": 2},
            {"name": "review", "wip_limit": 2, "order": 3},
            {"name": "verify", "wip_limit": 0, "order": 4},
            {"name": "blocked", "wip_limit": 0, "order": 5},
            {"name": "done", "wip_limit": 0, "order": 6},
        ]
    )
    cards: list[Card] = field(default_factory=list)


# ── Hash chain ────────────────────────────────────────────────────────────

CHAIN_GENESIS = "0" * 64
_CHAIN_FIELDS = ("chain_index", "chain_prev", "chain_hash")
# `rev` is a derived edit counter, not content: excluding it keeps hashes
# recomputable over legacy cards that predate the field (adding it to the
# payload would flag all 1028 pre-existing cards as mutated).
_UNHASHED_FIELDS = _CHAIN_FIELDS + ("rev",)


def _chain_payload(card: Card) -> dict[str, Any]:
    return {k: v for k, v in card.to_dict().items() if k not in _UNHASHED_FIELDS}


def _hash_payload(payload: dict[str, Any], prev_hash: str) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256((prev_hash + "\x00" + blob).encode()).hexdigest()


def chain_hash_for(card: Card, prev_hash: str) -> str:
    """Canonical chain hash: sha256(prev ‖ chain-fields-stripped payload).

    The chain fields themselves are excluded so a card's hash depends only
    on its content and its predecessor — recomputation is well-founded.
    The ``rev`` counter is excluded for forward compatibility (see
    ``_UNHASHED_FIELDS``); the content it counts *is* hashed, so tampering
    with a card's text is still caught.

    This hashes the card's CURRENT (in-memory) content — the form a write
    seals. Verification of a not-yet-migrated board must use
    :func:`stored_hash_for` instead.
    """
    return _hash_payload(_chain_payload(card), prev_hash)


def stored_hash_for(card: Card, prev_hash: str) -> str:
    """Chain hash recomputed over the card AS STORED on disk.

    ``load_board`` canonicalizes legacy column names in memory (``todo`` →
    ``ready``); the stored hashes still seal the legacy spelling until the
    board migrates persistently on its next save. Verifying the canonical
    form against those seals would flag every legacy card as mutated —
    the read-view normalization must not enter the tamper-evidence check.
    ``load_board`` records the stored spelling on ``card._stored_column``;
    cards built any other way verify against their current content.
    """
    payload = _chain_payload(card)
    stored_column = getattr(card, "_stored_column", None)
    if stored_column is not None and "column" in payload:
        payload["column"] = stored_column
    return _hash_payload(payload, prev_hash)


# ── Store ────────────────────────────────────────────────────────────────


# ── Optimistic concurrency (OCC) ─────────────────────────────────────────
# Lost-update guard for the shared JSONL files. Every write funnel reads the
# file, rebuilds full content, and replaces it atomically — without a
# generation check, a writer holding a stale snapshot erases whatever landed
# in between (the "vanishing card" bug, 2026-10-04). Protocol:
#
#   1. read once -> content AND its sha256 token come from THAT read
#   2. build the new content from it
#   3. commit: non-blocking flock (barrier) -> revalidate token adjacent to
#      os.replace -> mismatch/busy raises BoardWriteConflict
#   4. funnel catches, backs off, re-reads, rebuilds (bounded, loud failure)
#
# Reads never lock; the flock covers only the microsecond validate+replace
# and auto-releases if the holder dies. Retry budget: exponential backoff
# with per-call jitter — linear/no-jitter herding exhausted 10 attempts in
# 4/40 hammer runs under box load spikes (2026-10-04 evidence). POSIX-only.

_OCC_ATTEMPTS = 30
_OCC_BACKOFF_S = 0.005  # first retry delay; doubles per attempt
_OCC_BACKOFF_CAP_S = 0.1  # per-sleep ceiling (worst total ≈ 3s, then LOUD)


class BoardWriteConflict(RuntimeError):
    """File generation changed between read and commit (or barrier busy)."""


def _token_of(raw: str) -> str:
    """Generation token for text just read (empty/missing file == ABSENT)."""
    if not raw:
        return "ABSENT"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _current_token(path: Path) -> str:
    """Generation token of the file right now — the validation side."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "ABSENT"
    if not data:
        return "ABSENT"
    return hashlib.sha256(data).hexdigest()


class PlannerStore:
    """Unified JSONL store for board cards and notes."""

    def __init__(
        self,
        board_dir: Path | None = None,
        notes_dir: Path | None = None,
    ) -> None:
        self._board_dir = Path(board_dir) if board_dir else config.default_board_dir()
        self._notes_dir = Path(notes_dir) if notes_dir else config.default_notes_dir()
        self._board_dir.mkdir(parents=True, exist_ok=True)
        self._notes_dir.mkdir(parents=True, exist_ok=True)
        self._board_file = self._board_dir / "board.jsonl"
        self._notes_file = self._notes_dir / "notes.journal.jsonl"

    # ── Board ───────────────────────────────────────────────────────────

    @staticmethod
    def _card_line(card: Card) -> str:
        """Canonical, byte-stable JSONL serialization of a card line.

        ``rev`` is omitted while it is 0: legacy lines (and never-edited
        cards) stay byte-identical to pre-upgrade output, so sealing the
        board after an edit produces a one-line diff instead of rewriting
        all 1000+ cards.
        """
        payload = card.to_dict()
        if not payload.get("rev"):
            payload.pop("rev", None)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _schema_line(name: str, columns: list[dict[str, Any]]) -> str:
        """Canonical serialization of the board header line."""
        return json.dumps(
            {"schema": "planner/1", "name": name, "columns": columns},
            sort_keys=True,
            ensure_ascii=False,
        )

    # ── OCC write path ──────────────────────────────────────────────────

    @staticmethod
    def _lockfile_for(path: Path) -> Path:
        """Stable lockfile next to the protected file — never the data file
        itself (os.replace swaps inodes; a lock on the old inode would lie)."""
        return path.parent / ".commit.lock"

    def _validate_token(self, path: Path, expect: str) -> bool:
        """OCC validation seam (tests patch this): unchanged since *expect*?"""
        return _current_token(path) == expect

    def _commit(self, path: Path, text: str, expect: str) -> None:
        """Guarded commit: non-blocking flock -> revalidate token -> atomic
        replace. Raises BoardWriteConflict for the caller's _occ retry loop."""
        fd = os.open(self._lockfile_for(path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise BoardWriteConflict(f"{path.name}: commit barrier busy") from exc
            if not self._validate_token(path, expect):
                raise BoardWriteConflict(f"{path.name}: changed since read")
            fd2, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".tmp")
            try:
                with os.fdopen(fd2, "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _atomic_write(self, text: str, expect: str | None = None) -> None:
        """Atomic board write (temp + rename, no torn files). *expect* is the
        generation token of the read *text* was built from; None validates
        against a token taken at commit (content not derived from the file,
        so there is nothing to rebuild — conflict stays fatal/loud)."""
        token = expect if expect is not None else _current_token(self._board_file)
        self._commit(self._board_file, text, token)

    def _occ(self, fn: Callable[[], Any]) -> Any:
        """OCC runner: on BoardWriteConflict, back off and re-run *fn* so it
        re-reads and rebuilds. Backoff is exponential with per-call jitter so
        concurrent retryers desynchronize instead of herding (herding burned
        the whole budget in load spikes). Exhaustion raises — loudly."""
        last: BoardWriteConflict | None = None
        rng = random.Random()  # per-call + OS-seeded: distinct across forks
        for attempt in range(1, _OCC_ATTEMPTS + 1):
            try:
                return fn()
            except BoardWriteConflict as exc:
                last = exc
                if attempt < _OCC_ATTEMPTS:
                    delay = min(_OCC_BACKOFF_CAP_S, _OCC_BACKOFF_S * 2 ** (attempt - 1))
                    time.sleep(delay * rng.uniform(0.5, 1.5))
        raise BoardWriteConflict(f"unresolved after {_OCC_ATTEMPTS} OCC attempts: {last}") from last

    @staticmethod
    def _has_schema_header(lines: list[str]) -> bool:
        for raw in lines:
            try:
                if json.loads(raw).get("schema") == "planner/1":
                    return True
            except json.JSONDecodeError:
                continue
        return False

    def _surgical_rewrite(self, replacements: dict[str, str | None]) -> int:
        """Rewrite only the JSONL lines for the given card ids.

        *replacements* maps card id -> canonical next line (None deletes the
        line). Every other line — header, unrelated/note-schema cards, even
        unparsable lines — is preserved byte-for-byte. Writes happen only when
        the file actually changed, atomically.

        OCC: read + generation token come from one snapshot; on conflict the
        read/rebuild re-runs (replacements are idempotent by id), so a
        concurrent write landing between our read and our replace can never
        be erased. A concurrent change to the same card line is last-writer-
        wins (semantic conflict, not a lost update).

        Returns:
            Number of lines matched and replaced.
        """
        if not self._board_file.exists():
            return 0

        def attempt() -> tuple[int, bool]:
            old_text = self._board_file.read_text(encoding="utf-8")
            token = _token_of(old_text)
            # Parse each line once; both seal strategies build on this.
            entries: list[tuple[str, Any]] = []
            for raw in old_text.splitlines():
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj: Any = json.loads(stripped)
                except json.JSONDecodeError:
                    obj = None  # unparsable line: preserved raw below
                entries.append((raw, obj))
            out = self._incremental_seal_lines(entries, replacements)
            sealed = out is not None
            matched = 0
            if not sealed:
                out = []
                for raw, obj in entries:
                    if isinstance(obj, dict) and obj.get("id") in replacements:
                        new_line = replacements[obj["id"]]
                        matched += 1
                        if new_line is not None:
                            # Preserve legacy keys the Card round-trip drops
                            # (note-schema ``body``): fresh line over the
                            # original, fresh wins on conflicts.
                            out.append(
                                json.dumps(
                                    {**obj, **json.loads(new_line)},
                                    sort_keys=True,
                                    ensure_ascii=False,
                                )
                            )
                        continue
                    out.append(raw)
            new_text = "\n".join(out) + "\n" if out else ""
            if new_text != old_text:
                self._atomic_write(new_text, expect=token)
            return (len(replacements) if sealed else matched), sealed

        matched, sealed = self._occ(attempt)
        if matched and not sealed:
            # Seal-at-write (card 20261109_112756): the rewritten line's
            # content changed, invalidating its own hash link and every
            # successor's. Re-chain immediately so verify_chain() != []
            # means tampering — not routine editing.
            self.compute_chains()
        return matched

    def _incremental_seal_lines(
        self, entries: list[tuple[str, Any]], replacements: dict[str, str | None]
    ) -> list[str] | None:
        """Replacement lines with the chain re-sealed inline, or ``None``.

        The common edit (move/update one card) leaves the topological
        chain order untouched, so the full ``compute_chains`` re-seal —
        a re-read, a second full parse, a merge/rewrite of every line —
        is pure waste: the hash of each card depends only on its content
        and its predecessor, so changing card *k* invalidates only the
        suffix from *k*. This builder re-seals exactly that suffix in
        the single read/parse the rewrite already did, one atomic write.

        Eligibility is strict — any doubt returns ``None`` and the
        caller falls back to the full seal path unchanged:

        - no deletions (they shift every successor's index);
        - every replacement targets exactly one chained card (id+title
          line, no duplicate ids) and leaves topo inputs (``id``,
          ``created_at``, ``blocked_by``) unchanged;
        - chained lines form one contiguous block (else the full path's
          block-emitting reorder would move lines around them);
        - the stored chain verifies against current content (index,
          prev-link, and hash per card, with ``load_board``'s column
          canonicalization applied) — a broken board takes the full
          path's heal-on-edit, exactly as before;
        - prefix cards' columns are already canonical, since only
          suffix lines are rewritten here (the full path would
          canonicalize them during its load).

        Under those conditions the output is identical to what the
        write-then-``compute_chains`` path produces for a board this
        code sealed: prefix hashes verify unchanged, order is the same
        topological order, suffix hashes recompute from the same prev.
        """
        if not replacements or any(line is None for line in replacements.values()):
            return None
        # Chained cards, in file order == load_board order.
        positions: list[tuple[int, dict[str, Any]]] = []
        for idx, (_raw, obj) in enumerate(entries):
            if isinstance(obj, dict) and obj.get("id") and obj.get("title"):
                positions.append((idx, obj))
        if not positions:
            return None
        ids = [obj["id"] for _idx, obj in positions]
        if len(set(ids)) != len(ids) or not set(replacements) <= set(ids):
            return None
        entry_idxs = [idx for idx, _obj in positions]
        if entry_idxs != list(range(entry_idxs[0], entry_idxs[0] + len(entry_idxs))):
            return None
        pos_of = {obj["id"]: pos for pos, (_idx, obj) in enumerate(positions)}

        # Declared columns last-header-wins, mirroring load_board.
        declared: list[str] | None = None
        for _raw, obj in entries:
            if isinstance(obj, dict) and obj.get("schema") == "planner/1" and obj.get("columns"):
                names: list[str] = []
                for col in obj["columns"]:
                    name = config.normalize_column_name(col.get("name", ""))
                    if name not in names:
                        names.append(name)
                declared = names
        if declared is None:
            declared = [c["name"] for c in Board().columns]
        declared_set = set(declared)
        fallback = "ready" if "ready" in declared_set else (declared[0] if declared else "ready")

        def canonical(card: Card) -> Card:
            # Mirrors load_board's per-card column coercion exactly.
            card.column = config.normalize_column_name(card.column)
            if card.column not in declared_set:
                card.column = fallback
            return card

        # The stored chain must verify against current content, or the
        # full path's heal-on-edit owns this write.
        prev = CHAIN_GENESIS
        for pos, (_idx, obj) in enumerate(positions):
            card = canonical(Card.from_dict(obj))
            if (
                card.chain_index != pos
                or card.chain_prev != prev
                or card.chain_hash != chain_hash_for(card, prev)
            ):
                return None
            prev = card.chain_hash

        merged: dict[str, dict[str, Any]] = {}
        first = len(positions)
        for rid, line in replacements.items():
            _idx, obj = positions[pos_of[rid]]
            try:
                fresh = json.loads(line)
            except json.JSONDecodeError:
                return None
            merged_obj = {**obj, **fresh}
            old_card = Card.from_dict(obj)
            new_card = Card.from_dict(merged_obj)
            if (new_card.id, new_card.created_at, list(new_card.blocked_by or [])) != (
                old_card.id,
                old_card.created_at,
                list(old_card.blocked_by or []),
            ):
                return None  # topo inputs changed → full re-chain
            merged[rid] = merged_obj
            first = min(first, pos_of[rid])

        # Prefix lines stay byte-for-byte; only sealed-canonical columns
        # survive that (the full path would rewrite spellings on load).
        for pos in range(first):
            raw_column = positions[pos][1].get("column", "inbox")
            if (
                config.normalize_column_name(raw_column) != raw_column
                or raw_column not in declared_set
            ):
                return None

        out = [raw for raw, _obj in entries]
        prev = positions[first - 1][1].get("chain_hash", "") if first else CHAIN_GENESIS
        for pos in range(first, len(positions)):
            entry_idx, obj = positions[pos]
            merged_obj = merged.get(obj["id"], obj)
            card = canonical(Card.from_dict(merged_obj))
            card.chain_index = pos
            card.chain_prev = prev
            card.chain_hash = chain_hash_for(card, prev)
            prev = card.chain_hash
            # Same legacy-key merge _reorder_cards performs: original
            # line under the fresh canonical line, fresh wins.
            out[entry_idx] = json.dumps(
                {**merged_obj, **json.loads(self._card_line(card))},
                sort_keys=True,
                ensure_ascii=False,
            )
        return out

    def _append_card(self, card: Card) -> None:
        """Append a single card line, adding the schema header only if missing.

        Existing lines (including old note-schema cards) are preserved
        byte-for-byte, so add operations produce a one-line diff.

        OCC: this "append" is a full rebuild from a read snapshot — without
        the generation check, two concurrent adds erase each other's line
        (the original vanishing-card bug). Rebuild re-runs on conflict.
        """

        def attempt() -> None:
            raw = self._board_file.read_text(encoding="utf-8") if self._board_file.exists() else ""
            token = _token_of(raw)
            body = [line for line in raw.splitlines() if line.strip()]
            out = list(body)
            if not self._has_schema_header(body):
                board = self.load_board()
                out.insert(0, self._schema_line(board.name, board.columns))
            out.append(self._card_line(card))
            self._atomic_write("\n".join(out) + "\n", expect=token)

        self._occ(attempt)
        # Seal-at-write (card 20261109_112756): the appended line lands
        # unchained (chain_index -1) — re-chain so the board verifies the
        # moment add_card returns.
        self.compute_chains()

    def _read_board_lines(self) -> list[dict[str, Any]]:
        if not self._board_file.exists():
            return []
        lines: list[dict[str, Any]] = []
        for raw in self._board_file.read_text().splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                lines.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return lines

    def _write_board(self, board: Board) -> None:
        lines: list[str] = []
        lines.append(self._schema_line(board.name, board.columns))
        for card in board.cards:
            lines.append(self._card_line(card))
        expect = _current_token(self._board_file)
        self._atomic_write("\n".join(lines) + "\n" if lines else "", expect=expect)

    def load_board(self) -> Board:
        """Load every card, coercing undeclared columns to the fallback.

        The JSONL is hand-editable by design, so defense belongs on READ too
        (card b538ecbd): a retired or misspelled spelling — ``in-progress``,
        ``TODO`` — is downgraded to ``ready`` with a warning instead of
        silently yielding a card that header-driven readers (board show)
        never render while stats counts it. Write paths reject non-canonical
        spellings via :meth:`validate_column`. Pre-engine-vocabulary boards
        (``todo``/``wip`` columns, card 20261207_044630) are the one
        exception on read: legacy names canonicalize via
        ``config.LEGACY_COLUMN_ALIASES`` so the existing board keeps working
        and migrates persistently on the next save.
        """
        lines = self._read_board_lines()
        board = Board()
        header_renames: list[str] = []
        for obj in lines:
            if obj.get("schema") == "planner/1" and obj.get("columns"):
                board.name = obj.get("name", "Main")
                seen: set[str] = set()
                deduped: list[dict[str, Any]] = []
                for col in obj["columns"]:
                    raw_name = col.get("name", "")
                    name = config.normalize_column_name(raw_name)
                    if name != raw_name and raw_name not in header_renames:
                        header_renames.append(raw_name)
                    if name in seen:
                        continue
                    seen.add(name)
                    col["name"] = name
                    deduped.append(col)
                board.columns = deduped
            elif obj.get("id") and obj.get("title"):
                board.cards.append(Card.from_dict(obj))
        declared = [c.get("name") for c in board.columns]
        declared_set = set(declared)
        fallback = "ready" if "ready" in declared_set else (declared[0] if declared else "ready")
        renamed: dict[str, int] = {}
        for card in board.cards:
            # Remember the on-disk spelling: chain verification seals the
            # stored form (see stored_hash_for), writes seal this one.
            card._stored_column = card.column  # type: ignore[attr-defined]
            canonical = config.normalize_column_name(card.column)
            if canonical != card.column:
                renamed[card.column] = renamed.get(card.column, 0) + 1
                card.column = canonical
            if card.column not in declared_set:
                logger.warning(
                    "Card %s has undeclared column %r — coercing to %r (declared: %s)",
                    card.id,
                    card.column,
                    fallback,
                    ", ".join(declared),
                )
                card.column = fallback
        for legacy_name in header_renames:
            if legacy_name not in renamed:
                logger.warning(
                    "Legacy column %r in board header normalized to %r; "
                    "the board migrates persistently on next save",
                    legacy_name,
                    config.normalize_column_name(legacy_name),
                )
        for legacy_name, count in sorted(renamed.items()):
            logger.warning(
                "Legacy column %r normalized to %r for %d card(s); "
                "the board migrates persistently on next save",
                legacy_name,
                config.normalize_column_name(legacy_name),
                count,
            )
        return board

    def column_names(self) -> list[str]:
        """The board's column vocabulary, read from its schema header.

        Stops at the first ``planner/1`` header line (normally line 1) and
        skips other lines with a cheap substring test, so ``add_card`` — the
        hot path measured by ``scripts/benchmark_board_write.py`` — never
        pays a full-board decode just to check a spelling. A board with no
        header falls back to the defaults ``_append_card`` would insert.
        """
        if self._board_file.exists():
            with self._board_file.open(encoding="utf-8") as fh:
                for raw in fh:
                    if '"schema"' not in raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("schema") == "planner/1" and obj.get("columns"):
                        names: list[str] = []
                        for c in obj["columns"]:
                            name = config.normalize_column_name(c.get("name", ""))
                            if name not in names:
                                names.append(name)
                        return names
        return [c["name"] for c in Board().columns]

    def validate_column(self, column: str) -> str:
        """Return *column* when it names a real board column, else raise.

        The single source of truth for the column vocabulary: every write
        path (CLI add/move, ``update_card``, sync) funnels through here, so a
        retired or misspelled spelling — ``in_progress``, ``in-progress``,
        ``TODO``, legacy ``todo``/``wip`` — can never enter the board again.
        Reads forgive at the boundary instead of raising: ``load_board()``
        canonicalizes legacy names (``config.LEGACY_COLUMN_ALIASES``) and
        coerces anything still undeclared to the fallback, with a warning
        (stale data stays visible and consistently counted, never silently
        filtered). ``column_names()`` likewise returns the canonical
        vocabulary of a legacy-headed board, so canonical writes validate
        against pre-migration data.
        """
        valid = self.column_names()
        if column not in valid:
            raise ValueError(f"Invalid column: {column}. Valid: {', '.join(valid)}")
        return column

    def save_board(self, board: Board) -> None:
        self._write_board(board)

    def get_card(self, card_id: str) -> Card | None:
        cards = [Card.from_dict(obj) for obj in self._read_board_lines() if obj.get("title")]
        return self._resolve_card(cards, card_id)

    @staticmethod
    def _resolve_card(cards: list[Card], card_id: str) -> Card | None:
        """Resolve ``card_id``: exact → prefix → substring, most-recent on ties.

        Ids are timestamped (``20261115_081635_uxdatasets-…``), so a user
        reaching for the human slug never matches a startswith probe — the
        substring tier is what makes ``grib board move uxdatasets …`` work
        without spelling out the whole id (card 20261115_081635_ux…).
        """
        lower = card_id.lower()
        matches = [c for c in cards if c.id.lower() == lower]
        if not matches:
            matches = [c for c in cards if c.id.lower().startswith(lower)]
        if not matches:
            matches = [c for c in cards if lower in c.id.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            matches.sort(
                key=lambda c: c.updated_at or c.created_at or c.id,
                reverse=True,
            )
            logger.warning(
                "Ambiguous card id '%s' (%d matches); using most recently updated: %s",
                card_id,
                len(matches),
                matches[0].id,
            )
            return matches[0]
        return None

    def add_card(
        self,
        title: str,
        column: str = "inbox",
        priority: str = "medium",
        description: str = "",
        tags: list[str] | None = None,
        assignee: str = "",
        due_date: str = "",
        sprint: str = "",
        gh: str = "",
        card_type: str = "",
        id: str = "",
    ) -> Card:
        self.validate_column(column)
        now = datetime.now(UTC).isoformat()
        board = self.load_board()
        taken = {c.id for c in board.cards}
        if id and id in taken:
            raise ValueError(f"card id already exists: {id}")
        card = Card(
            id=id or make_readable_id(title, taken),
            title=title,
            description=description,
            column=column,
            priority=priority,
            tags=tags or [],
            assignee=assignee,
            due_date=due_date,
            sprint=sprint,
            gh=gh,
            card_type=card_type,
            created_at=now,
            updated_at=now,
        )
        self._append_card(card)
        return card

    def update_card(self, card_id: str, **kwargs: Any) -> Card | None:
        if "column" in kwargs:
            self.validate_column(kwargs["column"])
        board = self.load_board()
        target = self._resolve_card(board.cards, card_id)
        if target is None:
            return None
        for key, value in kwargs.items():
            if hasattr(target, key):
                setattr(target, key, value)
        target.rev += 1
        target.updated_at = datetime.now(UTC).isoformat()
        self._surgical_rewrite({target.id: self._card_line(target)})
        return target

    def delete_card(self, card_id: str) -> bool:
        target = self.get_card(card_id)
        if target is None:
            return False
        return self._surgical_rewrite({target.id: None}) > 0

    def move_card(self, card_id: str, to_column: str) -> bool:
        self.validate_column(to_column)
        board = self.load_board()
        target = self._resolve_card(board.cards, card_id)
        if target is None:
            return False
        for card in board.cards:
            if card.id == target.id:
                card.column = to_column
                card.rev += 1
                card.updated_at = datetime.now(UTC).isoformat()
                self._surgical_rewrite({target.id: self._card_line(card)})
                return True
        return False

    def list_cards(self, column: str | None = None, assignee: str | None = None) -> list[Card]:
        board = self.load_board()
        cards = board.cards
        if column:
            column = config.normalize_column_name(column)
            cards = [c for c in cards if c.column == column]
        if assignee:
            cards = [c for c in cards if c.assignee == assignee]
        return cards

    def search_cards(self, query: str) -> list[Card]:
        q = query.lower()
        return [
            c
            for c in self.load_board().cards
            if q in c.title.lower()
            or q in c.description.lower()
            or any(q in t.lower() for t in c.tags)
        ]

    def archive_done(self) -> int:
        """Remove all cards in 'done' column. Returns count archived."""
        board = self.load_board()
        done_ids = [c.id for c in board.cards if c.column == "done"]
        archived = len(done_ids)
        if archived:
            self._surgical_rewrite(dict.fromkeys(done_ids))
        return archived

    def block_card(self, card_id: str, blocker_id: str) -> Card | None:
        board = self.load_board()
        target = self._resolve_card(board.cards, card_id)
        if target is None:
            return None
        # Resolve the blocker to its canonical id too (slug → full id), so
        # blocked_by never stores a key the exact-id readers can't follow.
        blocker = self.get_card(blocker_id)
        blocker_key = blocker.id if blocker else blocker_id
        if blocker_key not in target.blocked_by:
            target.blocked_by.append(blocker_key)
            target.rev += 1
            target.updated_at = datetime.now(UTC).isoformat()
            self._surgical_rewrite({target.id: self._card_line(target)})
        return target

    def unblock_card(self, card_id: str, blocker_id: str) -> Card | None:
        board = self.load_board()
        target = self._resolve_card(board.cards, card_id)
        if target is None:
            return None
        # Tolerate both spellings: legacy block_card stored the raw string
        # (possibly a slug), current code stores the canonical id.
        candidates = {blocker_id}
        blocker = self.get_card(blocker_id)
        if blocker is not None:
            candidates.add(blocker.id)
        for key in candidates:
            if key in target.blocked_by:
                target.blocked_by.remove(key)
                target.rev += 1
                target.updated_at = datetime.now(UTC).isoformat()
                self._surgical_rewrite({target.id: self._card_line(target)})
                break
        return target

    def is_blocked(self, card_id: str) -> bool:
        card = self.get_card(card_id)
        return bool(card.blocked_by) if card else False

    def get_tags(self) -> dict[str, int]:
        tag_counts: dict[str, int] = {}
        for card in self.load_board().cards:
            for tag in card.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        return tag_counts

    def get_stats(self) -> dict[str, Any]:
        board = self.load_board()
        by_column: dict[str, int] = {}
        by_priority: dict[str, int] = {}
        for card in board.cards:
            by_column[card.column] = by_column.get(card.column, 0) + 1
            by_priority[card.priority] = by_priority.get(card.priority, 0) + 1
        ids = [c.id for c in board.cards]
        titles = [c.title for c in board.cards]
        return {
            "total": len(board.cards),
            "byColumn": by_column,
            "byPriority": by_priority,
            "columns": len(board.columns),
            # Integrity diagnostics: the hash chain is position-based and
            # stays green while id/title duplication exists (card 08baf13f),
            # so surface both as counts — 0/0 = healthy board.
            "uniqueIds": len(set(ids)),
            "dupIdLines": len(ids) - len(set(ids)),
            "titleCollisions": len(titles) - len(set(titles)),
        }

    # ── Notes ───────────────────────────────────────────────────────────

    def _read_notes_with_token(self) -> tuple[list[Note], str]:
        """Read the journal AND its generation token from ONE snapshot (OCC)."""
        raw = self._notes_file.read_text(encoding="utf-8") if self._notes_file.exists() else ""
        notes: list[Note] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                notes.append(Note.from_dict(json.loads(stripped)))
            except json.JSONDecodeError:
                continue
        return notes, _token_of(raw)

    def _read_notes(self) -> list[Note]:
        return self._read_notes_with_token()[0]

    def _write_notes(self, notes: list[Note], expect: str | None = None) -> None:
        """Atomic + guarded notes write (was a bare write_text — the notes
        journal had BOTH lost-update and torn-file exposure)."""
        for n in notes:
            try:
                found = int(n.extra.get("schema", 1))
            except (TypeError, ValueError):
                found = 1
            if found > SCHEMA_VERSION:
                raise RuntimeError(
                    f"notes.journal.jsonl contains schema v{found}; this grib "
                    f"writes v{SCHEMA_VERSION}. Upgrade this checkout instead of "
                    "rewriting the store (a stale writer would drop every field "
                    "it does not model)."
                )
        lines = [json.dumps(n.to_dict(), ensure_ascii=False) for n in notes]
        text = "\n".join(lines) + "\n" if lines else ""
        token = expect if expect is not None else _current_token(self._notes_file)
        self._commit(self._notes_file, text, token)

    def list_notes(
        self,
        tag: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[Note]:
        notes = self._read_notes()
        if tag:
            notes = [n for n in notes if tag in n.tags]
        if status:
            notes = [n for n in notes if n.status == status]
        return notes[:limit]

    def get_note(self, note_id: str) -> Note | None:
        notes = self._read_notes()
        lower = note_id.lower()
        matches = [n for n in notes if n.id.lower() == lower]
        if not matches:
            matches = [n for n in notes if n.id.lower().startswith(lower)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            matches.sort(
                key=lambda n: n.updated_at or n.created_at or n.id,
                reverse=True,
            )
            logger.warning(
                "Ambiguous note id '%s' (%d matches); using most recently updated: %s",
                note_id,
                len(matches),
                matches[0].id,
            )
            return matches[0]
        return None

    def create_note(
        self,
        title: str,
        body: str = "",
        status: str = "open",
        tags: list[str] | None = None,
        sprint: str = "",
        gh: str = "",
        assignee: str = "",
        author: str = "",
    ) -> Note:
        now = datetime.now(UTC).isoformat()
        note = Note(
            id=make_readable_id(title, (n.id for n in self._read_notes())),
            title=title,
            body=body,
            status=status,
            tags=tags or [],
            sprint=sprint,
            gh=gh,
            assignee=assignee,
            author=author,
            created_at=now,
            updated_at=now,
        )

        def attempt() -> Note:
            notes, token = self._read_notes_with_token()
            notes.append(note)
            self._write_notes(notes, expect=token)
            return note

        return self._occ(attempt)

    def update_note(self, note_id: str, **kwargs: Any) -> Note | None:
        """Update fields on a note.

        ``touch=False`` marks a bookkeeping write (sync linking ``card_id``):
        it must not bump ``updated_at``, because that timestamp is what picks
        the winning note when a ticket has several — linking would otherwise
        make the last-linked note look like the latest human edit and flip the
        card's column on every sync.
        """
        touch = kwargs.pop("touch", True)

        def attempt() -> Note | None:
            notes, token = self._read_notes_with_token()
            for i, note in enumerate(notes):
                if note.id == note_id:
                    for key, value in kwargs.items():
                        if hasattr(note, key):
                            setattr(note, key, value)
                    if touch:
                        note.updated_at = datetime.now(UTC).isoformat()
                    notes[i] = note
                    self._write_notes(notes, expect=token)
                    return note
            return None

        return self._occ(attempt)

    def sync_card_note_status(self, card_id: str, status: str) -> int:
        """Set ``status`` on every note linked to a card, in ONE journal rewrite.

        The planner-transition bookkeeping sync (``touch=False`` semantics:
        never bump ``updated_at``, or linking would look like the latest
        human edit and flip the card on the next sync — see ``update_note``).
        ``card_id`` accepts any form ``get_card`` resolves (exact/prefix/
        substring); notes link by canonical card id. Returns how many notes
        changed; no write at all when nothing is linked or already in sync.
        Replaces the per-note ``list_notes`` + ``update_note`` loop, which
        paid a full read-all + write-all of the notes journal per note.
        """
        card = self.get_card(card_id)
        if card is None:
            return 0

        def attempt() -> int:
            notes, token = self._read_notes_with_token()
            changed = 0
            for note in notes:
                if note.card_id == card.id and note.status != status:
                    note.status = status
                    changed += 1
            if changed:
                self._write_notes(notes, expect=token)
            return changed

        return self._occ(attempt)

    def delete_note(self, note_id: str) -> bool:

        def attempt() -> bool:
            notes, token = self._read_notes_with_token()
            original_len = len(notes)
            notes = [n for n in notes if n.id != note_id]
            if len(notes) < original_len:
                self._write_notes(notes, expect=token)
                return True
            return False

        return self._occ(attempt)

    def search_notes(self, query: str) -> list[Note]:
        q = query.lower()
        return [
            n
            for n in self._read_notes()
            if q in n.title.lower() or q in n.body.lower() or any(q in t.lower() for t in n.tags)
        ]

    # ── Chain ───────────────────────────────────────────────────────────

    @staticmethod
    def _chain_order(cards: list[Card]) -> tuple[list[Card], list[str]]:
        """Topological order over ``blocked_by``, stable by (created_at, id).

        Returns ``(ordered cards, cycle-involved card ids)``. Cards caught in
        a dependency cycle (or downstream of one) cannot be topologically
        placed, so they are appended in stable order — every card still gets
        an index and the call never hangs.
        """
        known = {c.id for c in cards}
        dependents: dict[str, list[int]] = {}
        indegree = [0] * len(cards)
        for idx, card in enumerate(cards):
            seen: set[str] = set()
            for dep in card.blocked_by:
                if not isinstance(dep, str) or dep not in known or dep in seen:
                    continue
                seen.add(dep)
                dependents.setdefault(dep, []).append(idx)
                indegree[idx] += 1

        def key(idx: int) -> tuple[str, str]:
            card = cards[idx]
            return (str(card.created_at or ""), str(card.id))

        heap: list[tuple[tuple[str, str], int]] = [
            (key(i), i) for i in range(len(cards)) if indegree[i] == 0
        ]
        heapq.heapify(heap)
        emitted = [False] * len(cards)
        order: list[int] = []
        while heap:
            _, idx = heapq.heappop(heap)
            emitted[idx] = True
            order.append(idx)
            for nxt in dependents.get(cards[idx].id, ()):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    heapq.heappush(heap, (key(nxt), nxt))
        leftover = [i for i in range(len(cards)) if not emitted[i]]
        if leftover:
            leftover.sort(key=key)
            order.extend(leftover)
        cycles = sorted({cards[i].id for i in leftover})
        return [cards[i] for i in order], cycles

    def _reorder_cards(self, ordered: list[Card]) -> None:
        """Rewrite managed card lines in *ordered* sequence.

        Schema headers, unparsable lines, and any other non-card content are
        preserved byte-for-byte in place; card lines are emitted as one block
        at the position of the first card line. No write when unchanged.
        """
        if not self._board_file.exists():
            return

        def attempt() -> None:
            old_text = self._board_file.read_text(encoding="utf-8")
            token = _token_of(old_text)
            id_set = {c.id for c in ordered}
            # Line-level merge (card 20261109_112756): the file line may
            # carry legacy keys the Card round-trip drops (note-schema
            # ``body``, web-shaped ``root_hash``); the fresh card line
            # carries the canonical chain fields. Fresh wins on conflicts —
            # the seal is authoritative — while legacy keys survive, so
            # re-sealing never loses data.
            orig: dict[str, dict[str, Any]] = {}
            for raw in old_text.splitlines():
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                    orig[obj["id"]] = obj
            fresh = [self._card_line(c) for c in ordered]
            card_lines = [
                json.dumps(
                    {**orig[c.id], **json.loads(line)},
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if c.id in orig
                else line
                for c, line in zip(ordered, fresh)
            ]
            out: list[str] = []
            emitted = False
            for raw in old_text.splitlines():
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    out.append(raw)
                    continue
                cid = obj.get("id") if isinstance(obj, dict) else None
                if isinstance(cid, str) and cid in id_set:
                    if not emitted:
                        out.extend(card_lines)
                        emitted = True
                    continue
                out.append(raw)
            if not emitted:
                out.extend(card_lines)
            new_text = "\n".join(out) + "\n" if out else ""
            if new_text != old_text:
                self._atomic_write(new_text, expect=token)

        self._occ(attempt)

    def compute_chains(self) -> list[str]:
        """Assign the canonical hash chain to every card; reorder the file.

        Chain order is topological over ``blocked_by`` (so a blocker always
        gets a lower ``chain_index`` than the cards it blocks), stable by
        ``(created_at, id)``. Idempotent: recomputing an unchanged board
        yields identical hashes. Returns cycle-involved card ids.
        """
        board = self.load_board()
        ordered, cycles = self._chain_order(board.cards)
        prev = CHAIN_GENESIS
        for index, card in enumerate(ordered):
            card.chain_index = index
            card.chain_prev = prev
            card.chain_hash = chain_hash_for(card, prev)
            prev = card.chain_hash
        self._reorder_cards(ordered)
        return cycles

    def verify_chain(self) -> list[int]:
        """Chain indices failing verification; empty list means intact.

        Three invariants: file sequence == chain sequence, each stored link
        matches its predecessor's stored hash, and every card is chained.
        A mutated card is flagged at its own index — untouched successors
        keep verifying against their stored (stale) predecessor hash.

        Column spelling is equivalence-classed (see ``stored_hash_for``):
        the stored seal matches if it hashes either the as-stored legacy
        spelling (pre-migration board) or the canonical spelling the
        current vocabulary reads (post-migration board, or a spelling-only
        hand edit). Writes always seal the canonical form, so the two
        acceptance forms converge on the next save.
        """
        cards = self.load_board().cards
        broken: set[int] = set()
        for position, card in enumerate(cards):
            if card.chain_index != position:
                broken.add(card.chain_index)
        prev = CHAIN_GENESIS
        for card in cards:
            if card.chain_index < 0:
                broken.add(-1)
                continue
            if card.chain_prev != prev or card.chain_hash not in (
                stored_hash_for(card, prev),
                chain_hash_for(card, prev),
            ):
                broken.add(card.chain_index)
            prev = card.chain_hash
        return sorted(broken)

    # ── Sync ────────────────────────────────────────────────────────────

    def orphan_cards(self) -> list[Card]:
        """Cards whose title matches no note — sync drift, reported only.

        Matching mirrors ``sync()`` exactly: by title, with an empty note
        title normalised to ``(untitled)``. Read-only by design — cards made
        with ``grib board add`` carry no note either, so anything acting on
        this list needs an explicit opt-in (``sync(prune=True)``).
        """
        titles = {n.title or "(untitled)" for n in self.list_notes(limit=9999)}
        return [c for c in self.load_board().cards if c.title not in titles]

    def sync(self, prune: bool = False) -> tuple[int, int, int]:
        """Reconcile notes ↔ board. Returns (added, updated, total).

        The default only ever adds and updates: a card whose note was deleted
        stays put, because hand-added cards have no note either and deleting
        one is a data-loss path. ``prune=True`` opts into removing orphans.
        """
        all_notes = self.list_notes(limit=9999)
        board = self.load_board()
        by_id = {c.id: c for c in board.cards}
        by_title = {c.title: c for c in board.cards}
        added = 0
        updated = 0

        # One ticket, many notes (user ruling 2026-11-28). A note that already
        # links belongs to its card, full stop — the title is display data and
        # a rename must never move a note onto another ticket. Only UNLINKED
        # notes are grouped by title, and they all attach to one card: the
        # notes are the ticket's history, not competing tickets. Only the
        # column decision needs a single winner — the most recently updated
        # note — so a settled board stays net-zero instead of re-applying
        # conflicting statuses on every run.
        linked: dict[str, list[Note]] = {}
        unlinked: dict[str, list[Note]] = {}
        for note in all_notes:
            card = by_id.get(note.card_id) if note.card_id else None
            if card is not None:
                linked.setdefault(card.id, []).append(note)
            else:
                unlinked.setdefault(note.title or "(untitled)", []).append(note)

        def rank(note: Note) -> tuple[str, str, str]:
            return (note.updated_at or "", note.created_at or "", note.id or "")

        def apply(card: Card, group: list[Note], title: str) -> None:
            """Link every note to *card*; the latest note decides its state."""
            nonlocal updated
            winner = max(group, key=rank)
            col = config.STATUS_TO_COLUMN.get((winner.status or "").lower(), "ready")

            by_id[card.id] = card
            by_title.setdefault(title, card)
            for note in group:
                if note.card_id != card.id:
                    self.update_note(note.id, card_id=card.id, touch=False)

            if len(group) > 1:
                logger.warning(
                    "Notes %s share the title %r — %d notes on one card %s; "
                    "column follows %s (latest update)",
                    ", ".join(sorted(n.id for n in group)),
                    title,
                    len(group),
                    card.id,
                    winner.id,
                )

            # The card is a projection: its title follows the winning note,
            # while the card id stays the durable ticket id.
            if winner.title and card.title != winner.title:
                self.update_card(card.id, title=winner.title)
                card = by_id[card.id] = self.get_card(card.id) or card
                updated += 1

            if card.column != col:
                self.move_card(card.id, col)
                updated += 1
            if winner.assignee and card.assignee != winner.assignee:
                self.update_card(card.id, assignee=winner.assignee)
                updated += 1
            # Description mirrors the winning note's body verbatim. Unlike
            # title/assignee, an empty body means "cleared" (board edit
            # --clear-description), not "unset" — so no truthiness guard,
            # or a cleared note could never clear the card. Card 20261205_064756:
            # description used to be write-once at add_card, leaving board
            # show / GUI tooltip / full-text search on stale text.
            if (winner.body or "") != (card.description or ""):
                self.update_card(card.id, description=winner.body or "")
                card = by_id[card.id] = self.get_card(card.id) or card
                updated += 1

        for card_id, group in sorted(linked.items()):
            apply(by_id[card_id], group, group[0].title or "(untitled)")

        for title, group in sorted(unlinked.items()):
            winner = max(group, key=rank)
            card = by_title.get(title)
            if card is None:
                # Name the ticket after its earliest note: the card keeps that
                # id forever, even when the note id churns later.
                origin = min(group, key=lambda n: (n.created_at or "", n.id or ""))
                card = self.add_card(
                    title=title,
                    column=config.STATUS_TO_COLUMN.get((winner.status or "").lower(), "ready"),
                    tags=list(winner.tags or []),
                    description=winner.body or "",
                    assignee=winner.assignee or "",
                    sprint=winner.sprint or "",
                    gh=winner.gh or "",
                    id=origin.id,
                )
                added += 1
            apply(card, group, title)

        # Opt-in only: drop cards left behind by a deleted note, then reseal.
        # Computed after the loop so freshly added cards are never candidates.
        if prune:
            for card in self.orphan_cards():
                self.delete_card(card.id)

        # Reconcile, then seal the board: chain recomputation is idempotent
        # and rewrites cards in canonical order (blockers before blocked).
        self.compute_chains()

        total = len(self.load_board().cards)
        return added, updated, total


# ── Module-level singleton ───────────────────────────────────────────────

_store: PlannerStore | None = None


def get_store(
    board_dir: Path | None = None,
    notes_dir: Path | None = None,
) -> PlannerStore:
    global _store
    if _store is None:
        _store = PlannerStore(board_dir=board_dir, notes_dir=notes_dir)
    return _store


def reset_store() -> None:
    global _store
    _store = None
