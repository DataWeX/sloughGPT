"""Import→cruncher pipeline — turn imported source data into sealed snapshots.

The import endpoints (`/datasets/import/{local,github,huggingface,url,...}`)
dump raw source data into `datasets/<name>/corpus.jsonl` but never clean it,
quality-gate it, dedup it, or seal it into a trainable snapshot. This module
bridges that gap: it reads an imported corpus, runs every record through the
Cruncher pipeline (PII scrub → quality gate → near-dup dedup → immutable
snapshot), and seals a versioned manifest the trainer can consume via
`cruncher/adapter.py` (`data_path="<manifest.json>"`).

No new training loop — the trainer consumes sealed snapshots exactly like any
other SloughGPT Standard v1 manifest dataset. One dataset → one pipeline run →
one sealed version.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .clean import QualityThresholds
from .pipeline import Cruncher
from .snapshot import SnapshotRef, SnapshotStore

logger = logging.getLogger("slo.training.cruncher.import_pipeline")


@dataclass
class CrunchImportResult:
    """Outcome of crunching one imported dataset."""

    dataset_id: str
    ref: SnapshotRef | None
    records_seen: int = 0
    records_kept: int = 0
    dropped_quality: int = 0
    dropped_duplicate: int = 0
    pii_replacements: int = 0
    sources: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def sealed(self) -> bool:
        return self.ref is not None


def _iter_corpus_texts(corpus_path: Path) -> Iterable[str]:
    """Yield trainable text records from a corpus JSONL.

    Handles two line shapes produced by importers / seed files:

    * Import format: ``{"content": "<text>", "path": "<source>"}`` — yields
      the ``content`` string.
    * Chat SFT format: ``{"messages": [{"role","content"}, ...]}`` — yields
      each assistant turn's content (the model's own output, train ≡ serve).

    Malformed lines are skipped with a warning — a live tail must not die on
    one bad record.
    """
    with corpus_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "import pipeline: corpus line %d: bad JSON, skipped",
                    lineno,
                    extra={"tag": "TRAIN"},
                )
                continue
            if not isinstance(rec, dict):
                continue
            messages = rec.get("messages")
            if isinstance(messages, list):
                for msg in messages:
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        content = msg.get("content")
                        if isinstance(content, str) and content.strip():
                            yield content
                continue
            content = rec.get("content")
            if isinstance(content, str) and content.strip():
                yield content


def crunch_records(
    records: Iterable[str],
    dataset_id: str,
    *,
    store: SnapshotStore | None = None,
    quality: QualityThresholds | None = None,
    source: str | None = None,
    sources: list[str] | None = None,
    mix: dict[str, float] | None = None,
    domain: str = "general",
) -> CrunchImportResult:
    """Crunch an iterable of raw text records into a sealed snapshot.

    Each record is PII-scrubbed, quality-gated, and deduped against the entire
    persisted corpus history (cross-snapshot dedup on by default). The kept
    records are then sealed as the next immutable version of *dataset_id*.

    Returns a :class:`CrunchImportResult` with the sealed :class:`SnapshotRef`
    (or ``None`` if nothing kept / nothing to seal).
    """
    store = store or SnapshotStore()
    cruncher = Cruncher(
        dataset_id,
        store=store,
        quality=quality,
    )
    result = cruncher.crunch_stream(records, source=source)
    sources_list = list(dict.fromkeys([*(sources or []), *(result.sources or [])]))

    if not cruncher._buffer:
        return CrunchImportResult(
            dataset_id=dataset_id,
            ref=None,
            records_seen=result.records_seen,
            records_kept=result.records_kept,
            dropped_quality=result.dropped_quality,
            dropped_duplicate=result.dropped_duplicate,
            pii_replacements=result.pii_replacements,
            sources=sources_list,
            error="no records kept after cleaning/gating/dedup",
        )

    try:
        ref = cruncher.seal(
            sources=sources_list,
            mix=mix,
            domain=domain,
        )
    except Exception as exc:  # seal failure must not crash the importer
        logger.warning("import pipeline: seal failed for %s: %s", dataset_id, exc)
        return CrunchImportResult(
            dataset_id=dataset_id,
            ref=None,
            records_seen=result.records_seen,
            records_kept=result.records_kept,
            dropped_quality=result.dropped_quality,
            dropped_duplicate=result.dropped_duplicate,
            pii_replacements=result.pii_replacements,
            sources=sources_list,
            error=str(exc),
        )

    return CrunchImportResult(
        dataset_id=dataset_id,
        ref=ref,
        records_seen=result.records_seen,
        records_kept=result.records_kept,
        dropped_quality=result.dropped_quality,
        dropped_duplicate=result.dropped_duplicate,
        pii_replacements=result.pii_replacements,
        sources=sources_list,
    )


def crunch_imported_dataset(
    corpus_path: Path | str,
    dataset_id: str | None = None,
    *,
    store: SnapshotStore | None = None,
    quality: QualityThresholds | None = None,
    sources: list[str] | None = None,
    mix: dict[str, float] | None = None,
    domain: str = "general",
) -> CrunchImportResult:
    """Crunch an imported `corpus.jsonl` (from ``DataImporter``) into a snapshot.

    Args:
        corpus_path: Path to the imported ``corpus.jsonl``.
        dataset_id: Dataset identity. Defaults to the corpus file's parent
            directory name (the import name used by ``DataImporter``).
        sources: Provenance strings recorded in the snapshot manifest.
    """
    path = Path(corpus_path)
    if not path.is_file():
        return CrunchImportResult(
            dataset_id=dataset_id or path.parent.name,
            ref=None,
            error=f"corpus not found: {path}",
        )
    if dataset_id is None:
        dataset_id = path.parent.name
    return crunch_records(
        _iter_corpus_texts(path),
        dataset_id,
        store=store,
        quality=quality,
        source=str(path),
        sources=sources,
        mix=mix,
        domain=domain,
    )


__all__ = [
    "CrunchImportResult",
    "crunch_records",
    "crunch_imported_dataset",
]
