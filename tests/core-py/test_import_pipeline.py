"""Tests for the import→cruncher pipeline (import_pipeline.py)."""

from __future__ import annotations

import json
from pathlib import Path

from domain.training._internal.cruncher.import_pipeline import (
    CrunchImportResult,
    crunch_imported_dataset,
    crunch_records,
)
from domain.training._internal.cruncher.snapshot import SnapshotStore


def _good_text(i: int) -> str:
    """Substantive text that clears the quality gate (>=20 chars, alpha-rich)."""
    topics = (
        "The mitochondria is the powerhouse of the cell.",
        "Photosynthesis converts sunlight into chemical energy stored in glucose.",
        "Newton's laws describe the relationship between motion and force.",
        "The water cycle moves liquid through evaporation and condensation.",
        "Vaccines train the immune system to recognize specific pathogens.",
    )
    return f"{topics[i % len(topics)]} Record number {i}."


def _write_corpus(tmp_path: Path, lines: list[dict]) -> Path:
    p = tmp_path / "corpus.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return p


def _store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "crunched")


class TestCrunchImportedDataset:
    def test_seals_snapshot_from_seed_messages_format(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path,
            [
                {
                    "messages": [
                        {"role": "user", "content": "What is a cell?"},
                        {"role": "assistant", "content": _good_text(0)},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "What is photosynthesis?"},
                        {"role": "assistant", "content": _good_text(1)},
                    ]
                },
            ],
        )
        res = crunch_imported_dataset(corpus, "seed_ds", store=_store(tmp_path), sources=["seed"])
        assert res.sealed is True
        assert res.ref is not None
        assert res.ref.version == 1
        assert res.records_seen == 2
        assert res.records_kept == 2
        assert res.dropped_quality == 0
        assert res.error is None

    def test_handles_import_content_format(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path,
            [
                {"content": _good_text(2), "path": "physics.md"},
                {"content": _good_text(3), "path": "chemistry.md"},
            ],
        )
        res = crunch_imported_dataset(corpus, "bio_ds", store=_store(tmp_path), sources=["local"])
        assert res.sealed is True
        assert res.records_seen == 2
        assert res.records_kept == 2

    def test_rerun_dedups_and_does_not_re_seal(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path,
            [
                {
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": _good_text(4)},
                    ]
                },
            ],
        )
        store = _store(tmp_path)
        first = crunch_imported_dataset(corpus, "dedup_ds", store=store, sources=["seed"])
        assert first.sealed is True
        assert first.ref.version == 1
        second = crunch_imported_dataset(corpus, "dedup_ds", store=store, sources=["seed"])
        assert second.sealed is False
        assert second.ref is None
        assert second.records_kept == 0
        assert second.dropped_duplicate >= 1
        assert store.versions("dedup_ds") == [1]  # no v2 created

    def test_missing_corpus_returns_error_without_crash(self, tmp_path: Path):
        res = crunch_imported_dataset(
            tmp_path / "does_not_exist.jsonl", "nope", store=_store(tmp_path)
        )
        assert res.sealed is False
        assert res.ref is None
        assert res.error is not None
        assert "not found" in res.error

    def test_empty_corpus_returns_error_without_crash(self, tmp_path: Path):
        corpus = _write_corpus(tmp_path, [])
        res = crunch_imported_dataset(corpus, "empty_ds", store=_store(tmp_path))
        assert res.sealed is False
        assert res.ref is None
        assert res.error is not None

    def test_skips_malformed_lines(self, tmp_path: Path):
        p = tmp_path / "corpus.jsonl"
        with p.open("w", encoding="utf-8") as f:
            f.write("{not valid json\n")
            f.write(
                json.dumps({"messages": [{"role": "assistant", "content": _good_text(0)}]}) + "\n"
            )
            f.write("\n")
        res = crunch_imported_dataset(p, "malformed_ds", store=_store(tmp_path))
        assert res.sealed is True
        assert res.records_kept == 1

    def test_dataset_id_defaults_to_parent_dir(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path / "my_import",
            [{"messages": [{"role": "assistant", "content": _good_text(0)}]}],
        )
        res = crunch_imported_dataset(corpus, store=_store(tmp_path))
        assert res.dataset_id == "my_import"
        assert res.ref.version == 1


class TestCrunchRecords:
    def test_accepts_record_iterable(self, tmp_path: Path):
        records = iter([_good_text(0), _good_text(1)])
        res = crunch_records(records, "iter_ds", store=_store(tmp_path))
        assert res.sealed is True
        assert res.records_seen == 2
        assert res.records_kept == 2

    def test_result_shape(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path,
            [{"content": _good_text(2), "path": "a.txt"}],
        )
        res = crunch_imported_dataset(
            corpus, "shape_ds", store=_store(tmp_path), sources=["s1", "s2"]
        )
        assert isinstance(res, CrunchImportResult)
        assert res.sealed is True
        assert "s1" in res.sources and "s2" in res.sources
        # The corpus path is auto-added as an additional source.
        assert any("corpus.jsonl" in s for s in res.sources)


class TestSealedSnapshotTrainable:
    def test_sealed_snapshot_has_manifest_and_train_txt(self, tmp_path: Path):
        corpus = _write_corpus(
            tmp_path,
            [{"messages": [{"role": "assistant", "content": _good_text(0)}]}],
        )
        res = crunch_imported_dataset(corpus, "train_ds", store=_store(tmp_path))
        assert res.sealed is True
        assert (res.ref.path / "manifest.json").is_file()
        assert (res.ref.path / "train.txt").is_file()
        manifest = json.loads((res.ref.path / "manifest.json").read_text())
        assert manifest["schema_version"] == "1.0"
        assert "cruncher" in manifest  # cruncher extras are additive
        assert manifest["cruncher"]["stats"]["records_kept"] >= 1
