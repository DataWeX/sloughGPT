"""Tests for hash-chained card ordering — chain_index/chain_prev/chain_hash.

The chain gives the board a canonical order (topological over blocked_by,
stable by (created_at, id)) plus tamper evidence: verify_chain() returns the
chain_index of every card whose stored link fails recomputation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from grib.store import CHAIN_GENESIS, PlannerStore, reset_store


@pytest.fixture(autouse=True)
def _reset():
    reset_store()
    yield
    reset_store()


@pytest.fixture
def store(tmp_path: Path) -> PlannerStore:
    return PlannerStore(board_dir=tmp_path / "board", notes_dir=tmp_path / "notes")


def _file_card_ids(store: PlannerStore) -> list[str]:
    lines = [json.loads(raw) for raw in store._board_file.read_text().splitlines() if raw.strip()]
    return [obj["id"] for obj in lines if isinstance(obj, dict) and obj.get("title")]


class TestChainCompute:
    def test_card_has_chain_fields_default(self, store: PlannerStore):
        card = store.add_card("x")
        assert card.chain_index == -1
        assert card.chain_prev == ""
        assert card.chain_hash == ""

    def test_compute_assigns_dense_indices_and_orders_file(self, store: PlannerStore):
        a = store.add_card("a")
        b = store.add_card("b")
        c = store.add_card("c")
        cycles = store.compute_chains()
        assert cycles == []
        cards = store.load_board().cards
        assert [x.chain_index for x in cards] == [0, 1, 2]
        assert cards[0].chain_prev == CHAIN_GENESIS
        # file sequence follows the chain
        assert _file_card_ids(store) == [a.id, b.id, c.id]

    def test_compute_is_idempotent(self, store: PlannerStore):
        store.add_card("a")
        store.add_card("b")
        store.compute_chains()
        first = [(c.chain_prev, c.chain_hash) for c in store.load_board().cards]
        store.compute_chains()
        second = [(c.chain_prev, c.chain_hash) for c in store.load_board().cards]
        assert first == second

    def test_chain_deterministic_across_stores(self, tmp_path: Path):
        def build(root: Path) -> list[tuple[str, str]]:
            (root / "board").mkdir(parents=True)
            lines = [
                json.dumps(
                    {
                        "schema": "planner/1",
                        "name": "Main",
                        "columns": [{"name": "todo", "wip_limit": 0, "order": 0}],
                    }
                )
            ]
            for i in range(3):
                lines.append(
                    json.dumps(
                        {
                            "id": f"card-{i}",
                            "title": f"t{i}",
                            "column": "todo",
                            "blocked_by": [],
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "updated_at": "2026-01-01T00:00:00+00:00",
                        },
                        sort_keys=True,
                    )
                )
            (root / "board" / "board.jsonl").write_text("\n".join(lines) + "\n")
            s = PlannerStore(board_dir=root / "board", notes_dir=root / "notes")
            s.compute_chains()
            return [(c.chain_prev, c.chain_hash) for c in s.load_board().cards]

        assert build(tmp_path / "one") == build(tmp_path / "two")

    def test_topo_beats_creation_order(self, store: PlannerStore):
        blocked = store.add_card("blocked")  # created FIRST
        blocker = store.add_card("blocker")  # created SECOND
        store.block_card(blocked.id, blocker.id)
        store.compute_chains()
        idx = {c.id: c.chain_index for c in store.load_board().cards}
        assert idx[blocker.id] < idx[blocked.id]

    def test_cycle_reported_and_still_indexed(self, store: PlannerStore):
        a = store.add_card("a")
        b = store.add_card("b")
        store.block_card(a.id, b.id)
        store.block_card(b.id, a.id)
        cycles = store.compute_chains()
        assert set(cycles) == {a.id, b.id}
        assert sorted(c.chain_index for c in store.load_board().cards) == [0, 1]

    def test_unknown_blocker_ignored(self, store: PlannerStore):
        card = store.add_card("solo")
        card.blocked_by = ["does-not-exist"]
        store.update_card(card.id, blocked_by=card.blocked_by)
        cycles = store.compute_chains()
        assert cycles == []
        assert store.load_board().cards[0].chain_index == 0


class TestChainVerify:
    def test_verify_passes_after_compute(self, store: PlannerStore):
        store.add_card("a")
        store.add_card("b")
        store.compute_chains()
        assert store.verify_chain() == []

    def test_every_mutation_keeps_chain_sealed(self, store: PlannerStore):
        """Seal-at-write (card 20261109_112756): every sanctioned mutation
        leaves the chain intact, so ``verify_chain() != []`` now means
        tampering — not routine editing."""
        a = store.add_card("a")
        assert store.verify_chain() == []
        b = store.add_card("b")
        assert store.verify_chain() == []
        store.update_card(a.id, title="renamed")
        assert store.verify_chain() == []
        store.move_card(b.id, "doing")
        assert store.verify_chain() == []
        store.block_card(b.id, a.id)
        assert store.verify_chain() == []
        store.unblock_card(b.id, a.id)
        assert store.verify_chain() == []
        assert store.delete_card(a.id) is True
        assert store.verify_chain() == []

    def test_verify_flags_mutation(self, store: PlannerStore):
        a = store.add_card("a")
        store.add_card("b")
        store.compute_chains()
        # Tamper the way an attacker (or careless hand-edit) would — a raw
        # file write. The sanctioned update path re-seals now
        # (card 20261109_112756), so it can no longer simulate tampering.
        text = store._board_file.read_text()
        line_a = next(raw for raw in text.splitlines() if f'"id": "{a.id}"' in raw)
        store._atomic_write(
            text.replace(line_a, line_a.replace('"title": "a"', '"title": "tampered"'))
        )
        assert store.verify_chain() == [0]

    def test_verify_flags_unchained(self, store: PlannerStore):
        store.add_card("a")
        # The sanctioned add re-seals now (card 20261109_112756); simulate
        # a hand-appended unchained line with a raw write.
        text = store._board_file.read_text()
        store._atomic_write(text + json.dumps({"id": "sneaky", "title": "Unchained"}) + "\n")
        assert store.verify_chain() == [-1]

    def test_verify_flags_reordered_file(self, store: PlannerStore):
        a = store.add_card("a")
        b = store.add_card("b")
        store.compute_chains()
        # swap the two card lines without touching their payloads
        text = store._board_file.read_text()
        line_a = next(raw for raw in text.splitlines() if f'"id": "{a.id}"' in raw)
        line_b = next(raw for raw in text.splitlines() if f'"id": "{b.id}"' in raw)
        store._atomic_write(
            text.replace(line_a, "\x00").replace(line_b, line_a).replace("\x00", line_b)
        )
        assert store.verify_chain() != []


class TestChainSync:
    def test_sync_chains_and_orders(self, store: PlannerStore):
        store.create_note("note-card", status="todo")
        added, _updated, total = store.sync()
        assert total == 1
        assert added == 1
        cards = store.load_board().cards
        assert [c.chain_index for c in cards] == [0]
        assert store.verify_chain() == []
        assert _file_card_ids(store) == [cards[0].id]


class TestCardRevision:
    """`rev` — the per-card edit counter used for change tracking.

    `rev` is derived metadata: it is excluded from the chain payload, so
    bumping it never invalidates a stored hash and legacy lines that predate
    the field verify exactly as before.
    """

    def test_new_card_starts_at_rev_zero(self, store: PlannerStore):
        card = store.add_card("fresh")
        assert card.rev == 0
        assert store.get_card(card.id).rev == 0

    def test_update_bumps_rev_and_persists(self, store: PlannerStore):
        card = store.add_card("editable")
        store.update_card(card.id, title="edited once")
        assert store.get_card(card.id).rev == 1
        store.update_card(card.id, priority="high")
        assert store.get_card(card.id).rev == 2
        # survives a re-seal (chain recomputation rewrites every line)
        store.compute_chains()
        assert store.get_card(card.id).rev == 2
        assert store.verify_chain() == []

    def test_move_bumps_rev(self, store: PlannerStore):
        card = store.add_card("movable")
        store.move_card(card.id, "doing")
        assert store.get_card(card.id).rev == 1
        assert store.get_card(card.id).column == "doing"

    def test_block_and_unblock_bump_rev(self, store: PlannerStore):
        blocker = store.add_card("blocker")
        card = store.add_card("blocked")
        store.block_card(card.id, blocker.id)
        assert store.get_card(card.id).rev == 1
        store.block_card(card.id, blocker.id)  # no-op: already blocked
        assert store.get_card(card.id).rev == 1
        store.unblock_card(card.id, blocker.id)
        assert store.get_card(card.id).rev == 2

    def test_rev_excluded_from_chain_payload(self, store: PlannerStore):
        """Same content at different revs must hash identically — the
        property that keeps legacy (pre-rev) card hashes valid."""
        from grib.store import chain_hash_for

        card = store.add_card("hash-stable")
        store.compute_chains()
        base = store.get_card(card.id)
        with_zero = chain_hash_for(base, base.chain_prev)
        bumped = store.get_card(card.id)
        bumped.rev = 7
        assert chain_hash_for(bumped, bumped.chain_prev) == with_zero

    def test_legacy_line_without_rev_field_still_verifies(self, store: PlannerStore):
        """A board line stripped of `rev` (as any pre-upgrade card is)
        must still pass chain verification."""
        store.add_card("legacy-ish")
        store.add_card("second")
        store.compute_chains()
        assert store.verify_chain() == []

        # rewrite the first card line without its rev key
        text = store._board_file.read_text()
        lines = text.splitlines()
        stripped = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                stripped.append(raw)
                continue
            if isinstance(obj, dict) and "rev" in obj:
                del obj["rev"]
                stripped.append(json.dumps(obj, sort_keys=True, ensure_ascii=False))
            else:
                stripped.append(raw)
        store._atomic_write("\n".join(stripped) + "\n")

        assert store.verify_chain() == []
        # and re-reading it gives the field a sane default
        first = next(c for c in store.load_board().cards if c.chain_index == 0)
        assert first.rev == 0


def _seed(store: PlannerStore, n: int = 5) -> list:
    """n ready cards, sealed; returned in chain order."""
    for i in range(n):
        store.add_card(f"card-{i}", column="ready")
    store.compute_chains()
    return store.load_board().cards


def _lines_by_id(store: PlannerStore) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in store._board_file.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("title"):
            out[obj["id"]] = raw
    return out


class TestIncrementalSeal:
    """_surgical_rewrite re-seals only the suffix from the edited card.

    The equivalence pin: after an incremental seal, a full
    compute_chains() must be a no-op (byte-identical file) — the fast
    path produces exactly what the slow path would have.
    """

    def test_move_middle_card_seals_suffix_prefix_untouched(self, store: PlannerStore):
        cards = _seed(store)
        before = _lines_by_id(store)
        target = cards[2]

        assert store.move_card(target.id, "doing") is True

        assert store.verify_chain() == []
        moved = store.get_card(target.id)
        assert moved.column == "doing"
        assert moved.chain_index == 2  # order preserved: plain column move
        after = _lines_by_id(store)
        for earlier in cards[:2]:
            assert after[earlier.id] == before[earlier.id], "prefix lines stay byte-identical"

    def test_incremental_output_matches_full_recompute_bytes(self, store: PlannerStore):
        cards = _seed(store)
        store.move_card(cards[1].id, "doing")
        store.update_card(cards[3].id, title="renamed card")
        sealed = store._board_file.read_text()

        store.compute_chains()
        assert store._board_file.read_text() == sealed

    def test_update_title_rehashes_suffix_only(self, store: PlannerStore):
        cards = _seed(store)
        before = {c.id: c.chain_hash for c in cards}

        store.update_card(cards[2].id, title="changed")
        assert store.verify_chain() == []

        after = {c.id: c.chain_hash for c in store.load_board().cards}
        assert after[cards[0].id] == before[cards[0].id]
        assert after[cards[1].id] == before[cards[1].id]
        assert after[cards[2].id] != before[cards[2].id]  # content changed
        assert after[cards[3].id] != before[cards[3].id]  # prev link moved

    def test_block_card_still_orders_topologically(self, store: PlannerStore):
        cards = _seed(store)
        # cards[0] becomes blocked by cards[4]: full path must reorder so
        # the blocker precedes it in the file.
        store.block_card(cards[0].id, cards[4].id)
        assert store.verify_chain() == []
        ordered = _file_card_ids(store)
        assert ordered.index(cards[4].id) < ordered.index(cards[0].id)

    def test_delete_card_shifts_and_verifies(self, store: PlannerStore):
        cards = _seed(store)
        assert store.delete_card(cards[1].id) is True
        assert store.verify_chain() == []
        remaining = store.load_board().cards
        assert [c.chain_index for c in remaining] == [0, 1, 2, 3]

    def test_broken_chain_heals_on_next_move(self, store: PlannerStore):
        cards = _seed(store)
        # Tamper: change content without re-sealing (hash now stale).
        lines = _lines_by_id(store)
        tampered = json.loads(lines[cards[0].id])
        tampered["title"] = "forged"
        text = store._board_file.read_text().replace(
            lines[cards[0].id], json.dumps(tampered, sort_keys=True)
        )
        store._atomic_write(text)
        assert store.verify_chain() != []

        store.move_card(cards[3].id, "doing")
        assert store.verify_chain() == []  # full-path heal, as before

    def test_legacy_column_spelling_canonicalizes_in_suffix(self, store: PlannerStore):
        cards = _seed(store)
        # Sealed content says "ready"; hand-edit the stored spelling to
        # the legacy "todo" (load_board canonicalizes on read, so the
        # chain still verifies — the incremental path must too, and
        # must write the canonical spelling back for suffix cards).
        lines = _lines_by_id(store)
        last = json.loads(lines[cards[-1].id])
        last["column"] = "todo"
        text = store._board_file.read_text().replace(
            lines[cards[-1].id], json.dumps(last, sort_keys=True, ensure_ascii=False)
        )
        store._atomic_write(text)
        assert store.verify_chain() == []

        store.move_card(cards[0].id, "doing")
        assert store.verify_chain() == []
        written = json.loads(_lines_by_id(store)[cards[-1].id])
        assert written["column"] == "ready"
