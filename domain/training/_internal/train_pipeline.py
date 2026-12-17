#!/usr/bin/env python3
"""
SloughGPT Training Pipeline (SloNet-native)

Trains :class:`domain.models.SloughGPTModel` on pure NumPy via SloNet. There is
no external framework dependency anywhere in the training path: the optimizer is
``SloAdamW`` (decoupled weight decay), scheduling is
``domain.training._internal.lr_schedulers``, and checkpoints are ``.soul``
(self-contained weights + vocab + training state) with a ``.npz`` fallback.

Features:
- Gradient accumulation
- EMA-smoothed loss reporting (honest curve, tracks raw loss both ways)
- Automatic ``.soul`` checkpointing with rotation
- LoRA fine-tuning (optional, flag-gated)
- Learning rate scheduling
- Resume from ``.soul`` / ``.npz``
- Cancel / pause events + progress callback (API / CLI integration)

Eval semantics: ``docs/policies/CONTRIBUTING.md`` (*Checkpoint vocabulary*).
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from domain.training._internal.tracking import ExperimentTracker

try:
    from domain.models import SloughGPTModel
except (ImportError, ModuleNotFoundError):  # pragma: no cover (domain.models always importable)
    SloughGPTModel = None  # type: ignore[assignment,misc]
from domain.infrastructure._internal.pugqeep.singleton import spawn_loop
from domain.shared._internal.feature_flags import is_enabled
from domain.slolib._internal.gpu import dispatch_stats, known_backends, removed_backend_reason
from domain.training._internal import adapter_registry
from domain.training._internal.adapter_registry import BatchArray
from domain.training._internal.checkpoint_utils import ext
from domain.training._internal.curriculum import AlgorithmicCurriculum
from domain.training._internal.unified_tokenizer import UnifiedTokenizer
from domain.training._internal.real_life_adapter import (
    RealLifeAudioBatchArray,
    RealLifeCodeBatchArray,
    RealLifeExeBatchArray,
    RealLifeImageBatchArray,
)ract_state_dict, normalize_raw_checkpoint
from domain.training._internal.experience_adapter import (
    is_experience_source,
    load_experience_text,
)
from domain.training._internal.lora import LoRAConfig, apply_lora_to_model
from domain.training._internal.quality_scorer import compute_data_quality
from domain.training._internal.slonet import Tensor, cross_entropy, load_checkpoint_npz
from domain.training._internal.step_strategy import (
    EwcStrategy,
    OwnedObjectiveStrategy,
    StepStrategy,
)
from domain.training._internal.trace import StepTrace, fingerprint_array, fingerprint_batch
from domain.training._internal.trainer_protocol import TrainResult
from domain.training._internal.training_feed import is_feed_source, load_feed_text
from domain.training._internal.training_handler import (
    clip_gradients,
    zero_grads,
)

logger = logging.getLogger("slo.trainer")


__all__ = [
    "TextDataset",
    "prepare_data",
    "TrainerConfig",
    "SloughGPTTrainer",
]


# =============================================================================
# Data Utilities
# =============================================================================


class TextDataset:
    """Character-level text dataset (numpy-backed)."""

    def __init__(self, data, block_size):
        if not isinstance(data, np.ndarray):
            data = np.asarray(data, dtype=np.int64)
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def validate_training_data(text: str, min_chars: int = 200) -> None:
    """Validate training data before training starts.

    Args:
        text: The training text corpus.
        min_chars: Minimum character count required.

    Raises:
        ValueError: If data is invalid or insufficient.
    """
    if not text:
        raise ValueError("Training data is empty")

    if len(text) < min_chars:
        raise ValueError(f"Training data too short: {len(text)} chars (minimum {min_chars})")

    # Check for binary/non-printable content
    printable_ratio = sum(1 for c in text[:1000] if c.isprintable() or c in "\n\r\t") / min(
        1000, len(text)
    )
    if printable_ratio < 0.8:
        raise ValueError(
            f"Training data appears to be binary (only {printable_ratio:.0%} printable characters)"
        )

    # Check for sufficient diversity
    unique_chars = len(set(text))
    if unique_chars < 10:
        raise ValueError(f"Training data lacks diversity: only {unique_chars} unique characters")

    # Check for minimum token count (rough estimate: 1 token ~ 4 chars)
    estimated_tokens = len(text) // 4
    if estimated_tokens < 50:
        raise ValueError(
            f"Training data too short for training: ~{estimated_tokens} tokens (minimum ~50)"
        )


_VALID_ROLES = {"user", "assistant", "system"}


def validate_conversation_data(path: str, max_errors: int = 10) -> dict:
    """Validate JSONL conversation dataset for training.

    Args:
        path: Path to JSONL file with {"messages": [...]} per line.
        max_errors: Max errors to collect before stopping.

    Returns:
        Dict with valid_count, error_count, errors (list of str).
    """
    import json

    valid_count = 0
    error_count = 0
    errors: list[str] = []

    with open(path, encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                error_count += 1
                if len(errors) < max_errors:
                    errors.append(f"Line {line_num}: invalid JSON: {e}")
                continue

            messages = obj.get("messages")
            if not isinstance(messages, list) or len(messages) == 0:
                error_count += 1
                if len(errors) < max_errors:
                    errors.append(f"Line {line_num}: missing or empty 'messages' array")
                continue

            line_ok = True
            for i, msg in enumerate(messages):
                role = msg.get("role")
                content = msg.get("content")

                if role not in _VALID_ROLES:
                    error_count += 1
                    line_ok = False
                    if len(errors) < max_errors:
                        errors.append(f"Line {line_num}, msg {i}: invalid role '{role}'")
                    break

                if not isinstance(content, str) or not content.strip():
                    error_count += 1
                    line_ok = False
                    if len(errors) < max_errors:
                        errors.append(f"Line {line_num}, msg {i}: empty content")
                    break

            if line_ok:
                valid_count += 1

    return {
        "valid_count": valid_count,
        "error_count": error_count,
        "errors": errors,
    }


def _dataset_identity(data_path, data) -> tuple[str, str, str]:
    """Derive the dataset identity recorded on a ``.soul`` (card 20261104_081626).

    ``ModelLoader`` proves two checkpoints are interchangeable by comparing
    ``base_model`` AND a non-empty, equal ``dataset_signature`` — this is the
    producer half of that contract, which until now was never written, so
    every recorded signature was ``""`` and family aliases
    (``sloughgpt``/``slonet``/…) refused with a candidate listing.

    Args:
        data_path: the trainer's data spec — inspected ONLY to classify the
            source, never hashed. Path-based identities break the moment a
            file is renamed while its content is unchanged.
        data: the resolved token-id array this run actually trained on.

    Returns:
        ``(signature, reason, recipe)``:
        - ``signature`` — 64 hex chars for a reproducible source, ``""`` for a
          live one.
        - ``reason`` — ``""``, or why no signature was recorded.
        - ``recipe`` — versioned hashing recipe (``blake2b256/tokens/v1``),
          stamped into metadata so a future algorithm change is a visible,
          reviewable event instead of a silent invalidation of every
          previously recorded signature.

    Live sources (``feed:``/``http(s)://``/``experience``) deliberately record
    NO signature: the stream keeps growing during training, so two runs over
    the same URL ingest different records and any signature would claim an
    equivalence that does not hold. ``""`` is the honest answer, and the loader
    already treats empty as *refuse*.
    """
    recipe = "blake2b256/tokens/v1"
    if isinstance(data_path, str) and (
        is_feed_source(data_path) or is_experience_source(data_path)
    ):
        return "", "live-source-not-reproducible", recipe
    # A list spec (names / (name, ratio) tuples) is a static blend, so it
    # still hashes — only a str can name a live source.
    return fingerprint_array(np.asarray(data, dtype=np.int64)), "", recipe


def _is_batch_array(data_path: Any) -> bool:
    """True for an adapter-produced ``BatchArray``, never for a str/list.

    The ``BatchArray`` Protocol is structural (``__len__``/``__getitem__``/
    ``__iter__``), so ``isinstance`` alone also matches ``str`` and ``list`` —
    the two doors the trainer already has. The spine must widen the door, not
    swallow the existing ones (ADR-002 §2: one door for adapters).
    """
    return isinstance(data_path, BatchArray) and not isinstance(data_path, (str, list))


def _spec_paths(data_path: Any) -> list[str]:
    """Corpus paths inside a trainer data spec.

    The shapes ``load_corpus_text`` accepts: a plain ``str``, a plain
    list of names, the curriculum's ``[(path, ratio), ...]`` mix, and an
    adapter ``BatchArray`` (declared source, never its records). Used
    wherever a single path is needed from a spec that may be a blend —
    checkpoint naming and soul metadata (a mix must not leak into either
    as a python repr).

    Args:
        data_path: the trainer's data spec.

    Returns:
        Non-empty corpus paths in spec order (empty for a void spec).
    """
    if not data_path:
        return []
    if isinstance(data_path, str):
        return [data_path]
    if _is_batch_array(data_path):
        # The adapter declares its source (a real file path, e.g. the seed);
        # the array's ITEMS are corpus content and must never leak into
        # checkpoint names or soul metadata (ADR-002 §2).
        source = getattr(data_path, "source", None)
        return [str(source)] if source else []
    paths: list[str] = []
    for item in data_path:
        p = item[0] if isinstance(item, (list, tuple)) and item else item
        if p:
            paths.append(str(p))
    return paths


def _measure_and_gate(
    data: np.ndarray, itos: dict, *, min_quality: float, max_toxicity: float
) -> tuple[dict[str, float], float | None]:
    """Compute data-quality metrics for a token stream and enforce the gates.

    Shared by construction and curriculum stage swaps so every corpus
    entering the trainer passes the same ``min_data_quality`` /
    ``max_toxicity_rate`` gates. Non-gate failures fall back to zeroed
    metrics (logged); gate violations raise — byte-identical semantics to
    the historical inline construction block.

    Args:
        data: token-id array to sample (first 50k ids decoded via ``itos``).
        itos: id → token mapping used for the decode.
        min_quality: ``TrainerConfig.min_data_quality`` gate.
        max_toxicity: ``TrainerConfig.max_toxicity_rate`` gate.

    Returns:
        ``(quality_metrics, avg_quality)`` — ``avg_quality`` is ``None``
        only on the non-gate fallback path.
    """
    try:
        raw_text = "".join(itos.get(int(i), "") for i in data[: min(50000, len(data))])
        quality = compute_data_quality(raw_text)
        avg_quality = quality.get("avg_quality")
        tox_rate = quality.get("toxicity_rate", 0)
        logger.info(
            "Data quality: avg=%.2f repetition=%.2f diversity=%.2f language=%.2f toxicity=%.2f",
            quality["avg_quality"],
            quality["repetition_rate"],
            quality["diversity"],
            quality["language_quality"],
            tox_rate,
            extra={"tag": "TRAIN"},
        )
        if tox_rate > 0.3:
            logger.warning(
                "High toxicity detected in training data (%.2f). Consider cleaning the data.",
                tox_rate,
                extra={"tag": "TRAIN"},
            )

        # Enforce quality gates
        avg_q = quality.get("avg_quality", 0)
        if avg_q < min_quality:
            raise ValueError(
                f"Data quality too low: avg_quality={avg_q:.2f} (minimum={min_quality}). "
                "Improve your training data or lower min_data_quality in config."
            )
        if tox_rate > max_toxicity:
            raise ValueError(
                f"Data toxicity too high: toxicity_rate={tox_rate:.2f} (maximum={max_toxicity}). "
                "Remove harmful content from training data or increase max_toxicity_rate in config."
            )
        return quality, avg_quality
    except Exception as e:
        if "Data quality too low" in str(e) or "Data toxicity too high" in str(e):
            raise
        logger.warning("Data quality computation failed, using defaults: %s", e)
        return (
            {
                "avg_quality": 0.0,
                "repetition_rate": 0.0,
                "diversity": 0.0,
                "language_quality": 0.0,
                "toxicity_rate": 0.0,
            },
            None,
        )


def _resolve_dataset_path(name: str) -> Path | None:
    """Resolve one corpus entry to a readable file.

    An explicit file path (what ``curriculum.json`` mixes carry) wins, then
    the ``data/<name>/input.txt`` dataset-directory convention — the same
    precedence the str branch has always used. ``None`` means unresolvable;
    the caller warns and skips (never silently substitutes).
    """
    direct = Path(name)
    if direct.is_file():
        return direct
    alt = Path("data") / name / "input.txt"
    if alt.is_file():
        return alt
    return None


def _read_corpus_file(path: Path) -> str:
    """Read one corpus file.

    Canonical text corpora (e.g. tinyshakespeare's 32,777 cached records)
    carry the corpus in each record's ``text`` field when the file is
    ``.jsonl`` — extract it, never the JSON syntax around it. Only ``text``
    is extracted: other record shapes (pair datasets like user/assistant …)
    keep their pre-existing raw-read behaviour. Malformed lines and records
    without ``text`` are skipped; join with newlines. When no record has a
    text field, fall back to the raw read.
    """
    with open(path, encoding="utf-8") as f:
        if path.suffix != ".jsonl":
            return f.read()
        raw = f.read()
    texts = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            t = rec.get("text")
            if isinstance(t, str) and t:
                texts.append(t)
    return "\n".join(texts) if texts else raw


def backfill_soul_dataset_signature(soul_path, *, data_path=None, block_size=128):
    """Record a missing ``dataset_signature`` on an existing ``.soul``.

    The producer half (card 20261104_081626) signs every soul it writes;
    souls saved before that land carry ``""``, and the loader refuses them
    for ``dataset:<sig>`` / family-alias lookups. This repairs ONE such soul
    honestly (card 20261117_111044):

    - Recomputes the signature from the soul's own recorded
      ``training_dataset`` (or *data_path*) with the SAME recipe the trainer
      uses, so the back-filled value equals what a fresh retrain records —
      the loader then compares like with like.
    - Copies the original aside (``<path>.bak-YYYYMMDD``) BEFORE writing:
      this rewrites an identity file, and the file-safety rule wants a
      byte-identical restore point.
    - Refuses (``ValueError``, file untouched) when a signature already
      exists — never overwrite an identity — and refuses live sources
      (``feed:``/``http(s)``/``experience``), which have no reproducible
      signature to back-fill.

    Returns:
        ``{"path", "dataset_signature", "backup_path", "integrity_hash"}``.
    """
    from domain.inference._internal.slo_format import (
        read_soul_identity,
        update_soul_identity_fields,
    )

    identity = read_soul_identity(soul_path)
    if identity.get("dataset_signature"):
        raise ValueError(f"{soul_path} already records a dataset_signature — refusing to overwrite")
    source = data_path or identity.get("training_dataset")
    if not source:
        raise ValueError(f"{soul_path} records no training_dataset — pass data_path explicitly")
    if isinstance(source, str) and (is_feed_source(source) or is_experience_source(source)):
        raise ValueError(
            f"live source ({source}) has no reproducible signature — refusing to back-fill"
        )

    data, *_ = prepare_data(source, block_size)
    signature, reason, recipe = _dataset_identity(source, data)
    if not signature:
        raise ValueError(f"no signature derivable for {source} ({reason}) — refusing to back-fill")

    import shutil

    backup_path = f"{soul_path}.bak-{time.strftime('%Y%m%d')}"
    shutil.copy2(soul_path, backup_path)

    result = update_soul_identity_fields(
        soul_path,
        {"dataset_signature": signature},
        metadata_changes={"dataset_signature_recipe": recipe},
    )
    return {
        "path": soul_path,
        "dataset_signature": signature,
        "backup_path": backup_path,
        "integrity_hash": result["integrity_hash"],
    }


def load_corpus_text(data_path, block_size=128) -> str:
    """Resolve a training source to its raw corpus text.

    The single corpus-resolution path: ``prepare_data`` and the API-side
    tokenizer seam both load through here, so a tokenizer always trains on
    exactly the text the trainer will see.

    Args:
        data_path: path to a text file, a dataset name (resolved against
            ``datasets/<name>/input.txt``), a list of dataset names, a list of
            ``(name, ratio)`` tuples, a training feed specification
            (``feed:<source>`` / ``http(s)://...`` — see training_feed), or an
            adapter-produced ``BatchArray`` whose records render to text.
        block_size: context window (used by experience loading only).

    Returns:
        The corpus text.
    """
    if _is_batch_array(data_path):
        # One door for adapters (ADR-002 §2): an adapter's records render to
        # the SAME text stream the str/list doors resolve, so tokenize →
        # split → gate → checkpoint downstream never forks per source shape.
        # Items are normalized (trailing newlines stripped, one "\n" between
        # records) so no adapter's render convention can double up or glue
        # records together.
        parts = [str(item).rstrip("\n") for item in data_path]
        text = "\n".join(parts) + ("\n" if parts else "")
        logger.info(
            "Loaded BatchArray: %d records, %d chars",
            len(parts),
            len(text),
            extra={"tag": "TRAIN"},
        )
    elif isinstance(data_path, str) and is_experience_source(data_path):
        corpus = None
        feedback = None
        if isinstance(data_path, str) and data_path.startswith("experience:"):
            # experience:<corpus_path> optional single override
            rest = data_path[len("experience:") :]
            if rest and rest not in ("chat", "owned"):
                corpus = rest
        text, _pairs = load_experience_text(
            corpus_path=corpus,
            feedback_path=feedback,
            block_size=block_size,
        )
        logger.info(
            "Loaded owned experience: %d chars",
            len(text),
            extra={"tag": "TRAIN"},
        )
    elif isinstance(data_path, str) and is_feed_source(data_path):
        text = load_feed_text(data_path)
    elif isinstance(data_path, list) and data_path and isinstance(data_path[0], tuple):
        datasets_with_ratios = data_path
        all_texts = []
        total_len = 0

        for ds_name, ratio in datasets_with_ratios:
            path = _resolve_dataset_path(ds_name)
            if path is not None:
                ds_text = _read_corpus_file(path)
                target_len = int(len(ds_text) * ratio)
                all_texts.append((ds_text, target_len))
                total_len += target_len
            else:
                logger.warning(
                    "dataset %s not found, skipping",
                    ds_name,
                    extra={"tag": "TRAIN"},
                )

        if not all_texts:
            raise ValueError("No valid datasets found")

        text = ""
        for text_chunk, target_len in all_texts:
            text += text_chunk[:target_len]

        logger.info(
            "Combined %d datasets: %d chars",
            len(datasets_with_ratios),
            total_len,
            extra={"tag": "TRAIN"},
        )

    elif isinstance(data_path, list):
        datasets = data_path
        texts = []
        for ds_name in datasets:
            path = _resolve_dataset_path(ds_name)
            if path is not None:
                texts.append(_read_corpus_file(path))
            else:
                logger.warning(
                    "dataset %s not found, skipping",
                    ds_name,
                    extra={"tag": "TRAIN"},
                )
        text = "".join(texts)

    else:
        if data_path is None:
            raise FileNotFoundError("No data_path provided and no default dataset found")
        path = Path(data_path)
        if not path.is_file():
            # Try as a dataset name under data/
            alt = Path("data") / data_path / "input.txt"
            if alt.is_file():
                path = alt
            else:
                raise FileNotFoundError(
                    f"Data file not found: '{data_path}' (tried '{path}' and '{alt}')"
                )
        # .jsonl text-field extraction lives in _read_corpus_file (shared
        # with the list/tuple branches) — one reading of the rule.
        text = _read_corpus_file(path)

    return text


def prepare_data(data_path, block_size=128, tokenizer=None):
    """Prepare training data from a text file, feed, or multiple datasets with ratios.

    Args:
        data_path: path to a text file, a dataset name (resolved against
            ``datasets/<name>/input.txt``), a list of dataset names, a list of
            ``(name, ratio)`` tuples, a training feed specification
            (``feed:<source>`` / ``http(s)://...`` — see training_feed), or an
            adapter-produced ``BatchArray`` whose records render to text.
        block_size: context window (used for logging only).
        tokenizer: optional SloBPE-compatible tokenizer (e.g. a trained
            TokenTree). When provided, the corpus is tokenized with it and the
            returned vocabulary is the tokenizer's, not the raw char set.

    Returns:
        (data, vocab_size, stoi, itos) — ``data`` is ``np.int64`` token ids.
    """
    text = load_corpus_text(data_path, block_size=block_size)

    if tokenizer is not None:
        data = np.asarray(tokenizer.encode(text), dtype=np.int64)
        vocab_size = tokenizer.vocab_size
        stoi = dict(tokenizer.stoi)
        itos = dict(tokenizer.itos)
        validate_training_data(text)
        logger.info(
            "Data: %d tokens, vocab %d (tokenized)",
            len(data),
            vocab_size,
            extra={"tag": "TRAIN"},
        )
        return data, vocab_size, stoi, itos

    validate_training_data(text)

    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = dict(enumerate(chars))
    data = np.asarray([stoi[c] for c in text], dtype=np.int64)

    logger.info(
        "Data: %d tokens, %d chars",
        len(data),
        len(chars),
        extra={"tag": "TRAIN"},
    )
    return data, len(chars), stoi, itos


# =============================================================================
# Training Configuration
# =============================================================================


@dataclass(slots=True)
class TrainerConfig:
    """Training configuration with sensible defaults."""

    # Model
    vocab_size: int = 256
    n_embed: int = 64
    n_layer: int = 2
    n_head: int = 4
    block_size: int = 64
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    epochs: int = 10
    max_steps: int | None = None
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Scheduler
    scheduler_type: str = "cosine"
    warmup_steps: int = 100
    min_lr: float = 1e-5

    # Checkpointing - uses .soul format
    checkpoint_dir: str = "models/auto-training"
    checkpoint_interval: int = 500
    save_best_only: bool = False
    max_checkpoints: int = 5

    # LoRA
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    # frozen base is the permanent default; opt out only for dense-through-
    # adapter experiments (the escape hatch — same spirit as freeze_base)
    lora_freeze_base: bool = True

    # Logging / eval
    log_interval: int = 10
    eval_interval: int = 100

    # Data quality gates
    min_data_quality: float = 1.0
    max_toxicity_rate: float = 0.5

    # Live feed ingestion (0 = disabled). When > 0 AND data_path is a feed
    # spec, new corpus records stream into the train batch source on this timer.
    # Vocabulary stays fixed (unknown chars map to token 0), so model dimensions
    # never change mid-run; eval remains on the initial snapshot.
    feed_refresh_interval: float = 0.0

    # Self-gen flywheel (0 = disabled). Every ``selfgen_interval`` train steps
    # the trainer samples its own live model; gated continuations are appended
    # to the ``selfgen`` feed source and mixed into train batches at
    # ``selfgen_quota`` — the quota keeps the static dataset in every batch
    # mix, which is the anti-collapse control for self-training.
    selfgen_interval: int = 0
    selfgen_quota: float = 0.25
    selfgen_samples: int = 4
    selfgen_max_tokens: int = 64
    selfgen_temperature: float = 0.9
    selfgen_min_quality: float = 1.0
    selfgen_prompts: list[str] | None = None
    selfgen_source: str = "selfgen"
    selfgen_local_base: str | None = None  # testing hook (mirrors feed local_base)

    # Early stopping (0 = disabled; stop if no improvement for N evals)
    early_stopping_patience: int = 5

    # EWC (Elastic Weight Consolidation) — prevents catastrophic forgetting
    use_ewc: bool = False
    ewc_lambda: float = 1000.0  # Regularization strength
    ewc_num_samples: int = 200  # Samples for Fisher estimation
    ewc_ema_decay: float = 0.9  # EMA decay for Fisher estimation

    # Owned objective (goal 13): beyond next-token when experience metadata present.
    # Collapses to pure next-token when no metadata is available.
    use_owned_objective: bool = False
    owned_tool_weight: float = 0.3
    owned_memory_weight: float = 0.2

    # Device — resolved by ``SloughGPTTrainer._setup_device`` (see there).
    # ``"cpu"`` (default) pins the NumPy backend for the run; ``"auto"`` is the
    # opt-in to whatever the accelerator probe found; ``"cuda"``/``"metal"``/
    # ``"opencl"`` are declarations that either resolve or refuse loudly.
    # The accepted vocabulary comes from ``gpu.known_backends()`` — one
    # declaration, so this field cannot drift from the seam behind it.
    device: str = "cpu"

    # ── Algorithmic curriculum (Real/Fair/Good Life) ──────────────────
    # Maps modality name → data directory path. When provided, the trainer
    # builds per-modality adapters and an AlgorithmicCurriculum that
    # allocates batch slots based on per-modality loss EMA (battery metaphor).
    # When None, the legacy single data_path path is used.
    curriculum_adapters: dict[str, str] | None = None
    # Curriculum hyperparameters
    curriculum_min_ratio: float = 0.05
    curriculum_max_ratio: float = 0.60
    curriculum_smoothing: float = 0.99
    curriculum_plateau_window: int = 500
    curriculum_plateau_threshold: float = 0.001

    def __post_init__(self):
        # ``None``/blank come from API payloads that did not set device.
        self.device = str(self.device).strip().lower() if self.device else "cpu"
        # ``torch`` was removed (SloNet's NumPy engine is the only training
        # backend); say so instead of listing it as a typo.
        removed = removed_backend_reason(self.device)
        if removed is not None:
            raise ValueError(f"device={self.device!r} is not supported: {removed}")
        if self.device != "auto" and self.device not in known_backends():
            raise ValueError(
                f"device must be 'auto' or one of {sorted(known_backends())}, got {self.device!r}"
            )

        # Validate hyperparameters
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.n_embed < 1:
            raise ValueError(f"n_embed must be >= 1, got {self.n_embed}")
        if self.n_layer < 1:
            raise ValueError(f"n_layer must be >= 1, got {self.n_layer}")
        if self.n_head < 1:
            raise ValueError(f"n_head must be >= 1, got {self.n_head}")
        if self.block_size < 8:
            raise ValueError(f"block_size must be >= 8, got {self.block_size}")
        if self.dropout < 0 or self.dropout > 1:
            raise ValueError(f"dropout must be 0-1, got {self.dropout}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.min_lr < 0:
            raise ValueError(f"min_lr must be >= 0, got {self.min_lr}")
        if self.n_head > self.n_embed:
            raise ValueError(f"n_head ({self.n_head}) must be <= n_embed ({self.n_embed})")
        if self.n_embed % self.n_head != 0:
            raise ValueError(
                f"n_embed ({self.n_embed}) must be divisible by n_head ({self.n_head})"
            )
        if self.block_size > self.n_embed * 4:
            import warnings

            warnings.warn(
                f"block_size ({self.block_size}) > 4*n_embed ({self.n_embed * 4}) may cause instability",
                UserWarning,
                stacklevel=2,
            )
        if self.feed_refresh_interval < 0:
            raise ValueError(
                f"feed_refresh_interval must be >= 0, got {self.feed_refresh_interval}"
            )
        if self.selfgen_interval < 0:
            raise ValueError(f"selfgen_interval must be >= 0, got {self.selfgen_interval}")
        if not 0.0 <= self.selfgen_quota <= 1.0:
            raise ValueError(f"selfgen_quota must be in [0, 1], got {self.selfgen_quota}")
        if self.selfgen_samples < 1:
            raise ValueError(f"selfgen_samples must be >= 1, got {self.selfgen_samples}")
        if not 0.0 <= self.selfgen_min_quality <= 5.0:
            raise ValueError(
                f"selfgen_min_quality must be in [0, 5], got {self.selfgen_min_quality}"
            )


# =============================================================================
# Training State Serialization (for .soul metadata embedding)
# =============================================================================


def _make_json_safe(obj):
    """Recursively convert numpy arrays to JSON-safe types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _remove_checkpoint_artifacts(stale: Path) -> None:
    """Unlink a stale ``.soul`` and every sibling that shares its name.

    A checkpoint is a file family: the ``.soul`` weights, its ``.meta.json`` /
    ``.points.json`` sidecars, and the externalized optimizer state
    (``.optimizer.dat`` / legacy ``.optimizer.json.gz`` — full-name and
    stem-name conventions both occur). Unlinking only the ``.soul`` leaves
    orphaned multi-MB moment blobs behind (observed after a pruned periodic
    checkpoint in the tinyshakespeare run dir).

    Both prune sites — ``_prune_stale_checkpoints`` (window) and
    ``_enforce_disk_limit`` (byte budget) — call this so the cleanup can
    never drift between them. All unlinks are ``OSError``-tolerant: a sibling
    that vanished mid-scan is already handled by whoever removed it.
    """
    from domain.inference._internal.soul_meta_slim import STATE_SUFFIX, STATE_SUFFIX_BIN

    candidates = [
        stale,
        Path(str(stale) + ".meta.json"),
        stale.parent / (stale.stem + ".meta.json"),
        stale.parent / (stale.stem + ".points.json"),
    ]
    for state_suffix in (STATE_SUFFIX, STATE_SUFFIX_BIN):
        candidates.append(Path(str(stale) + state_suffix))
        candidates.append(stale.parent / (stale.stem + state_suffix))
    for candidate in candidates:
        try:
            if candidate.exists():
                candidate.unlink()
        except OSError:
            pass


def _state_dict_as_arrays(optimizer, params):
    """``state_dict`` with moment buffers as numpy snapshots (as_arrays=True).

    Slo optimizers take the kwarg so the checkpoint path gets bytes
    end-to-end — no ``tolist()`` of millions of floats per save. Custom or
    legacy optimizers without the kwarg fall back to their list form; the
    manifest encoder handles both. A TypeError raised *inside* ``state_dict``
    re-raises on the plain call, so it still surfaces as the logged
    serialization failure instead of being swallowed here.
    """
    try:
        return optimizer.state_dict(params=params, as_arrays=True)
    except TypeError:
        return optimizer.state_dict(params=params)


def _load_soul_checkpoint(path: str) -> dict[str, Any] | None:
    """Load a .soul checkpoint and return a dict compatible with _restore_from_checkpoint_bundle.

    Returns:
        Dict with keys: model_state_dict, step, epoch, optimizer_state_dict (optional),
        scheduler_state_dict (optional), accumulation_step (optional).
    """
    from domain.inference._internal.slo_format import load_soul

    soul_profile, state_dict = load_soul(path)
    result: dict[str, Any] = {
        "model_state_dict": state_dict,
        "step": 0,
        "epoch": 0,
    }

    # Carry the content-addressed version record so a resumed run can name its
    # parent (the checkpoint it continued from) instead of claiming "genesis".
    metadata = soul_profile.metadata or {}
    version = metadata.get("version")
    if isinstance(version, dict) and version.get("id"):
        result["version"] = version

    # Extract training state embedded in metadata. base_dir = the soul's own
    # directory: since phase 2 the header carries a hash-pinned state_ref and
    # the bytes live in the sibling .optimizer.dat — without the directory
    # context the ref would not resolve and resume would silently degrade to
    # fresh momentum (the documented no-base_dir semantics, never a raise).
    training = soul_profile.metadata.get("training_state") if soul_profile.metadata else None
    if isinstance(training, dict):
        parsed = _parse_training_state_metadata(
            {"training_state": training},
            base_dir=Path(path).parent,
        )
        result["step"] = parsed.get("step", 0)
        result["epoch"] = parsed.get("epoch", 0)
        result["accumulation_step"] = parsed.get("accumulation_step", 0)
        result["completed_epochs"] = parsed.get("completed_epochs")
        if "optimizer" in parsed:
            result["optimizer_state_dict"] = parsed["optimizer"]
        if "scheduler" in parsed:
            result["scheduler_state_dict"] = parsed["scheduler"]

    return result


def _build_training_state_metadata(
    optimizer=None,
    scheduler=None,
    step=0,
    epoch=0,
    completed_epochs=0,
    accumulation_step=0,
    params=None,
    include_optimizer_state=True,
    initial_lr=None,
) -> dict:
    """Build a JSON-serializable dict of training state for embedding in .soul metadata.

    Args:
        optimizer: SloAdamW / SloAdam / SloSGD (or None).
        scheduler: LRScheduler (or None).
        step: Current global training step.
        epoch: Current epoch.
        completed_epochs: Number of fully completed epochs so far (honest
            epochs_trained claim; a mid-epoch save reports the completed count).
        accumulation_step: Current gradient accumulation step.
        params: List of model parameters (for SloAdamW/SloAdam/SloSGD name-based
            state).
        include_optimizer_state: If False, the bulky per-parameter momentum
            buffers (``optimizer["state"]``) are dropped; optimizer
            hyperparameters are still embedded so a resume can rebuild a
            fresh-momentum optimizer. Keeps checkpoint metadata small.
        initial_lr: The learning rate from config (before scheduler decay).
            When provided, this is written into ``optimizer.hyperparameters.lr``
            instead of the scheduler-decayed value — the decayed lr is useless
            for metadata since it reflects the final (often near-zero) value,
            not the lr used during training.

    Returns:
        Dict ready to embed in soul.metadata["training_state"].
    """
    state: dict = {
        "step": step,
        "epoch": epoch,
        "completed_epochs": completed_epochs,
        "accumulation_step": accumulation_step,
    }
    if optimizer is not None:
        try:
            opt_state = (
                _state_dict_as_arrays(optimizer, params)
                if params is not None
                else optimizer.state_dict()
            )
            if not include_optimizer_state and isinstance(opt_state, dict):
                # Momentum buffers dwarf the weights themselves; hyperparameters
                # alone let resume recreate a working (fresh-momentum) optimizer.
                opt_state = dict(opt_state)
                opt_state.pop("state", None)
            # Override scheduler-decayed lr with the config lr so metadata
            # records the lr used during training, not the near-zero tail.
            if initial_lr is not None and isinstance(opt_state, dict):
                hyper = opt_state.get("hyperparameters")
                if isinstance(hyper, dict):
                    hyper["lr"] = initial_lr
            # Moments become base64 manifests here: bytes end-to-end from the
            # optimizer buffers to the sidecar, never Python float lists (the
            # old _make_json_safe walk over millions of floats cost ~10 s per
            # periodic save — training-throughput card 20261107).
            if isinstance(opt_state, dict) and isinstance(opt_state.get("state"), dict):
                from domain.inference._internal.soul_meta_slim import to_state_manifest

                opt_state["state"] = to_state_manifest(opt_state["state"])
            state["optimizer"] = _make_json_safe(opt_state)
        except Exception as e:
            logger.warning(
                "train_pipeline: optimizer state serialization failed",
                extra={
                    "error": str(e),
                },
            )
    if scheduler is not None:
        try:
            sched_state = scheduler.state_dict()
            # Persist initial_lr in scheduler state so resume can rebuild
            # the warmup schedule from the correct starting point.
            if initial_lr is not None and isinstance(sched_state, dict):
                sched_state["initial_lr"] = initial_lr
            state["scheduler"] = _make_json_safe(sched_state)
        except Exception as e:
            logger.warning(
                "train_pipeline: scheduler state serialization failed",
                extra={
                    "error": str(e),
                },
            )
    return state


def _parse_training_state_metadata(metadata: dict, base_dir=None) -> dict:
    """Extract training state from .soul metadata (inverse of _build_...).

    Converts nested lists back to numpy arrays where appropriate so that
    optimizer.load_state_dict() can consume them.

    ``base_dir`` (str | Path) is the directory holding the meta's gzip sibling:
    when ``optimizer.state`` was externalized as a ``state_ref`` (slim sidecar),
    it is resolved hash-pinned from there. Without ``base_dir`` a ref degrades
    to an empty ``state`` — the same fresh-momentum resume semantics as
    ``include_optimizer_state=False`` — never an error.

    Returns:
        Dict with keys: step, epoch, completed_epochs (optional),
        accumulation_step, optimizer (optional), scheduler (optional).
    """

    def _to_numpy(obj):
        if isinstance(obj, list):
            return np.array(obj, dtype=np.float64)
        return obj

    raw = metadata.get("training_state", {})
    result: dict = {
        "step": raw.get("step", 0),
        "epoch": raw.get("epoch", 0),
        "accumulation_step": raw.get("accumulation_step", 0),
    }
    if "completed_epochs" in raw:
        result["completed_epochs"] = raw.get("completed_epochs")
    opt_raw = raw.get("optimizer")
    if isinstance(opt_raw, dict):
        opt = dict(opt_raw)
        opt.get("hyperparameters", {})
        state = opt.get("state")
        ref = opt.get("state_ref")
        if (
            (not isinstance(state, dict) or not state)
            and isinstance(ref, dict)
            and base_dir is not None
        ):
            from domain.inference._internal.soul_meta_slim import load_state_file

            loaded = load_state_file(ref, base_dir)
            if loaded is not None:
                state = loaded
        # Header-embedded manifests → ndarray (legacy lists pass through to
        # _to_numpy below; a corrupt manifest degrades like a missing ref).
        if isinstance(state, dict) and state:
            from domain.inference._internal.soul_meta_slim import from_state_manifest

            decoded = from_state_manifest(state)
            state = decoded if isinstance(decoded, dict) else {}
        if not isinstance(state, dict):
            state = {}
        # Convert nested lists in state back to numpy arrays. Flat buffers
        # (SGD-style {name: buffer}) carry no per-moment dict — keep them flat.
        converted_state = {}
        for name, buffers in state.items():
            if isinstance(buffers, dict):
                converted_state[name] = {k: _to_numpy(v) for k, v in buffers.items()}
            else:
                converted_state[name] = _to_numpy(buffers)
        opt["state"] = converted_state
        opt.pop("state_ref", None)
        result["optimizer"] = opt
    sched_raw = raw.get("scheduler")
    if isinstance(sched_raw, dict):
        result["scheduler"] = sched_raw
    return result


# =============================================================================
# Checkpoint Manager
# =============================================================================


class CheckpointManager:
    """Reads checkpoints written by :class:`SloughGPTTrainer`.

    A resume-only manager: ``SloughGPTTrainer.save`` / ``save_checkpoint`` are
    the single writers (periodic checkpoints embed optimizer momentum for exact
    resume; final checkpoints strip it for a compact artifact), while this class
    locates and loads the most recent checkpoint for crash-resume.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_from_path(path: str) -> dict[str, Any] | None:
        """Load a training checkpoint from an explicit path (.soul or .npz).

        Args:
            path: Absolute or relative path to a ``.soul`` or ``.npz`` checkpoint.

        Returns:
            Loaded checkpoint bundle (``model_state_dict`` plus metadata) or
            ``None`` when the file is missing or uses an unsupported format.

        Side effects:
            - logs a warning when the file is missing or unsupported
        """
        p = Path(path).expanduser()
        if not p.is_file():
            logger.warning(
                "Checkpoint file not found: %s",
                p,
                extra={"tag": "TRAIN"},
            )
            return None
        if p.suffix == ".soul":
            return _load_soul_checkpoint(str(p))
        if p.suffix == ".npz":
            return load_checkpoint_npz(str(p))
        logger.warning(
            "Unsupported checkpoint format: %s (use .soul or .npz)",
            p,
            extra={"tag": "TRAIN"},
        )
        return None

    @staticmethod
    def is_resumable(path: str) -> bool:
        """Cheap, parse-free check that ``path`` is a resumable checkpoint.

        Unlike :meth:`load_from_path`, this never reads the file contents — it
        only verifies the path exists and uses a supported extension, so it can
        be used to resolve a resume path without paying a full load.

        Returns:
            True when ``path`` is an existing ``.soul`` or ``.npz`` file,
            False otherwise.
        """
        p = Path(path).expanduser()
        return p.is_file() and p.suffix in (".soul", ".npz")

    def _candidates_newest_first(self) -> list[Path]:
        """Checkpoint files under ``checkpoint_dir``, newest modification first.

        In-progress temp artifacts (``*.tmp`` / ``*.tmp.npz``) written during an
        atomic save are excluded, so an orphaned temp (from a crash between the
        write and the rename) never surfaces as a resume candidate.
        """
        return sorted(
            [
                p
                for p in list(self.checkpoint_dir.glob("*.soul"))
                + list(self.checkpoint_dir.glob("*.npz"))
                if not (p.name.endswith(".tmp") or p.name.endswith(".tmp.npz"))
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    def latest_path(self) -> str | None:
        """Return the path of the most recently modified checkpoint, if any.

        This is a pure path lookup — it does not validate the file's contents.
        Use :meth:`latest_valid_path` to skip unreadable (e.g. partially
        written) checkpoints.

        Returns:
            Absolute path to the newest ``.soul`` or ``.npz`` file under
            ``checkpoint_dir``, or ``None`` when the directory holds no
            checkpoints.
        """
        candidates = self._candidates_newest_first()
        return str(candidates[0]) if candidates else None

    def load_latest_with_path(self) -> tuple[str | None, dict[str, Any] | None]:
        """Load the newest readable checkpoint and return its path and bundle.

        Single-load primitive: iterates checkpoints newest-first and returns
        the first ``(path, bundle)`` that parses successfully, skipping
        unreadable (e.g. partially written) files. Prefer this over calling
        :meth:`latest_valid_path` then :meth:`load_latest`, which would load
        the same checkpoint twice.

        Returns:
            ``(path, bundle)`` for the newest loadable checkpoint, or
            ``(None, None)`` when no checkpoint in the directory loads.

        Side effects:
            - logs a warning per skipped unreadable checkpoint
        """
        for p in self._candidates_newest_first():
            try:
                bundle = CheckpointManager.load_from_path(str(p))
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable checkpoint %s: %s",
                    p,
                    exc,
                    extra={"tag": "TRAIN"},
                )
                continue
            if bundle is not None:
                return str(p), bundle
        return None, None

    def latest_valid_path(self) -> str | None:
        """Path of the most recent checkpoint that actually loads.

        Iterates checkpoints newest-first and returns the first one that
        parses successfully, skipping corrupt or partially-written files (each
        skipped file is logged). A crash mid-write can leave a ``.soul`` as the
        newest file; this method falls back to the previous good checkpoint
        instead of failing.

        Returns:
            Path of the newest loadable ``.soul``/``.npz`` under
            ``checkpoint_dir``, or ``None`` when no checkpoint loads.

        Side effects:
            - logs a warning per skipped unreadable checkpoint
        """
        return self.load_latest_with_path()[0]

    def load_latest(self) -> dict[str, Any] | None:
        """Load the most recent readable ``.soul`` or ``.npz`` checkpoint.

        Unlike :meth:`latest_path`, this skips unreadable checkpoints and
        returns the newest one that parses (crash-resilient resume).

        Returns:
            The loaded checkpoint bundle, or ``None`` when no checkpoint in
            the directory loads.

        Side effects:
            - logs a warning per skipped unreadable checkpoint
        """
        return self.load_latest_with_path()[1]


# =============================================================================
# Main Trainer
# =============================================================================


# Steps between explicit cyclic-GC collections during training. A companion
# resident-memory trigger lives in _gc_parked_step: graph garbage scales with
# model size, so a fixed step interval alone OOMs big models long before the
# first collection.
_GC_COLLECT_EVERY_STEPS = 50
# Resident-memory growth since the last collection that also forces one.
_GC_COLLECT_EVERY_RSS_GROWTH = int(
    os.environ.get("SLO_GC_RSS_GROWTH_BYTES", str(2 * 1024 * 1024 * 1024))
)


def _rss_bytes() -> int | None:
    """Resident set size of this process, or None where /proc is unavailable."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None


def _gc_parked(fn):
    """Park the cyclic GC for a whole training run.

    Each train step allocates millions of short-lived temporaries plus
    cyclic autograd-graph garbage; at default thresholds CPython runs full
    cyclic collections constantly (~90% of loop wall time — measured 2.9 vs
    31+ steps/s with GC parked). The 31+ figure is a parked-GC
    micro-measurement on a small config, NOT whole-run throughput: real
    runs vary with model size and count eval/checkpoint pauses against
    elapsed time (card 20261107_113837). Benchmarks are the source of
    truth: ``scripts/benchmark_slonet_training.py``. Refcounting still
    frees acyclic temps instantly. Toggling per step does NOT work: re-enabling lets the
    over-threshold allocation counter trip an immediate collection, so the
    collector stays parked for the entire run and state restores once, in
    the finally, on every exit path.
    """
    import gc

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        was_enabled = gc.isenabled()
        if was_enabled:
            gc.disable()
        try:
            return fn(*args, **kwargs)
        finally:
            gc.collect()
            if was_enabled:
                gc.enable()

    return wrapper


def _gc_parked_step(fn):
    """Reclaim cyclic garbage periodically during a parked training run.

    No GC state changes here (the surrounding ``_gc_parked`` run owns
    that); an explicit collection runs every ``_GC_COLLECT_EVERY_STEPS``
    steps **or** once resident memory has grown by
    ``_GC_COLLECT_EVERY_RSS_GROWTH`` bytes since the last one. The byte
    trigger matters because autograd-graph garbage scales with model size:
    the medium benchmark config leaks ~0.8 GB/step, so the step interval
    alone hit ~40 GB before its first collection and OOMed at step ~15.
    Also safe standalone: a bare ``gc.collect()`` never hurts.
    """
    import gc

    state = {"steps": 0, "rss": None}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            state["steps"] += 1
            rss = _rss_bytes()
            collect = state["steps"] % _GC_COLLECT_EVERY_STEPS == 0
            if not collect and rss is not None:
                if state["rss"] is None:
                    state["rss"] = rss
                elif rss - state["rss"] >= _GC_COLLECT_EVERY_RSS_GROWTH:
                    collect = True
            if collect:
                gc.collect()
                state["rss"] = _rss_bytes()

    return wrapper


def _device_scoped(fn):
    """Pin this trainer's resolved accelerator for the duration of the call.

    ``slonet._get_accelerator()`` consults a thread-local pin before global
    detection. Training runs in a worker thread, so the pin is scoped to that
    run: ``device="cpu"`` silences the GPU for this job only and leaves
    inference (or a second job) in the same process untouched. Reading
    ``self._accelerator`` at call time keeps the decorator harmless for objects
    that never ran ``_setup_device`` (``__new__`` test doubles).
    """

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        from domain.slolib._internal.gpu import pop_accelerator, push_accelerator

        previous = push_accelerator(getattr(self, "_accelerator", None))
        try:
            return fn(self, *args, **kwargs)
        finally:
            pop_accelerator(previous)

    return wrapper


class SloughGPTTrainer:
    """
    Unified trainer for SloughGPTModel (pure NumPy / SloNet).

    Satisfies :class:`domain.training._internal.trainer_protocol.TrainerProtocol` structurally (``train()``).

    Features:
    - Gradient accumulation
    - Automatic checkpointing (``.soul`` includes ``stoi``/``itos``/``chars`` for eval)
    - LoRA fine-tuning
    - Learning rate scheduling

    Eval semantics: ``docs/policies/CONTRIBUTING.md`` (*Checkpoint vocabulary*).
    """

    _is_training: bool = False

    @property
    def is_training(self) -> bool:
        """Whether training is in progress."""
        return self._is_training

    def stop(self) -> None:
        """Request early stopping."""
        self._is_training = False

    def __init__(
        self,
        data_path: str | Sequence[str] | BatchArray,
        config: TrainerConfig | None = None,
        # Legacy parameters (for backward compatibility)
        vocab_size: int | None = None,
        n_embed: int = 64,
        n_layer: int = 2,
        n_head: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
        batch_size: int = 32,
        epochs: int = 10,
        lr: float = 3e-4,
        max_steps: int | None = None,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        checkpoint_dir: str = "checkpoints",
        checkpoint_interval: int = 500,
        save_best_only: bool = False,
        max_checkpoints: int = 5,
        scheduler_type: str = "cosine",
        warmup_steps: int = 100,
        min_lr: float = 1e-5,
        weight_decay: float = 0.01,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        device: str | None = None,
        soul_name: str | None = None,
        personality: dict | None = None,
        log_interval: int = 10,
        eval_interval: int = 100,
        experiment_tracker: ExperimentTracker | None = None,
        tokenizer: Any | None = None,
        feed_refresh_interval: float = 0.0,
        use_owned_objective: bool = False,
        owned_tool_weight: float = 0.3,
        owned_memory_weight: float = 0.2,
        strategies: Sequence[StepStrategy] | None = None,
        # Algorithmic curriculum (Real/Fair/Good Life)
        curriculum_adapters: dict[str, str] | None = None,
    ):
        # Handle both TrainerConfig and legacy parameters
        if config is not None:
            self.config = config
        else:
            self.config = TrainerConfig(
                vocab_size=vocab_size or 256,
                n_embed=n_embed,
                n_layer=n_layer,
                n_head=n_head,
                block_size=block_size,
                dropout=dropout,
                batch_size=batch_size,
                epochs=epochs,
                max_steps=max_steps,
                learning_rate=lr,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=max_grad_norm,
                checkpoint_dir=checkpoint_dir,
                checkpoint_interval=checkpoint_interval,
                save_best_only=save_best_only,
                max_checkpoints=max_checkpoints,
                scheduler_type=scheduler_type,
                warmup_steps=warmup_steps,
                min_lr=min_lr,
                weight_decay=weight_decay,
                use_lora=use_lora,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                device=device or "auto",
                log_interval=log_interval,
                eval_interval=eval_interval,
                feed_refresh_interval=feed_refresh_interval,
                use_owned_objective=use_owned_objective,
                owned_tool_weight=owned_tool_weight,
                owned_memory_weight=owned_memory_weight,
            )

        if curriculum_adapters is not None:
            self.config.curriculum_adapters = curriculum_adapters

        self.data_path = data_path
        self.soul_name = soul_name or "sloughgpt"
        self._personality = personality
        self.tokenizer = tokenizer
        self._experiment_tracker = experiment_tracker
        self._best_val_loss = float("inf")
        self._train_loss_at_best = 0.0
        self._ema_loss = None  # exponential moving average of train loss
        self._ema_alpha = 0.3  # smoothing factor (0=ignore new, 1=no smoothing)
        self._last_checkpoint_path = None  # path of last saved checkpoint
        self._last_train_loss = None  # last raw train loss for fallback
        # Version id of the checkpoint this run resumed from (content hash,
        # see model_versions.py). The next save records it as ``parent`` so a
        # resume chain is a real lineage graph, not a free-text string.
        self._parent_version_id: str | None = None
        self._patience_counter = 0  # early stopping: evals since last improvement
        self._best_model_path = None  # path to best checkpoint
        self._best_checkpoint_loss = float("inf")  # best train loss for save_best_only
        self._early_stopped = False  # True if early stopping triggered
        self._quality_scores: list[float] = []  # rolling quality scores of training data
        self._avg_quality: float | None = None  # running average quality
        # Per-step reduction set (see trace.py): bounded ring of the last 128
        # StepTrace receipts + the grad norm of the current step (None until
        # an accumulation boundary computes one).
        self._step_traces: deque[StepTrace] = deque(maxlen=128)
        self._last_grad_norm: float | None = None
        self._trace_fingerprint: str = ""
        self._trace_tokens: int = 0

        self.device = self._setup_device()
        self.config.device = self.device

        logger.info(
            "Using device: %s",
            self.device,
            extra={"tag": "TRAIN"},
        )

        # ADR-002 §4 — the trainer's real boot: import every adapter module
        # once (module cache → idempotent) so a broken adapter dies here, at
        # construction, never mid-epoch.
        adapter_registry.boot()

        # Prepare data — prefer corpus-derived vocab unless caller sets ``vocab_size`` (legacy path)
        # or supplies a full ``TrainerConfig`` (advanced; caller must match data).
        self.data, data_vocab_size, self.stoi, self.itos = prepare_data(
            data_path, self.config.block_size, tokenizer=tokenizer
        )

        # Dataset identity — computed HERE, not in save(): ``self.data`` is the
        # corpus exactly as this run resolved it, and save() runs every
        # checkpoint interval (500 steps) so hashing there would be a repeated
        # O(corpus) cost on the training path. Re-reading the file at save time
        # would be worse than wasteful: feed/experience sources re-resolve to
        # DIFFERENT bytes than were trained on, so the signature would describe
        # data this run never saw. Hashes token ids, not raw bytes — same text
        # under a different tokenizer yields a model that cannot consume the
        # other's data, so interchangeability requires the same ids too.
        (
            self.dataset_signature,
            self.dataset_signature_reason,
            self.dataset_signature_recipe,
        ) = _dataset_identity(data_path, self.data)
        if config is not None and self.config.vocab_size > 0:
            self.vocab_size = self.config.vocab_size
        elif vocab_size is not None:
            self.vocab_size = vocab_size
            self.config.vocab_size = vocab_size
        else:
            self.vocab_size = data_vocab_size
            self.config.vocab_size = data_vocab_size

        # Split data
        n = int(0.9 * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

        # Validate data length vs training params
        min_samples = self.config.block_size * self.config.batch_size
        if len(self.train_data) < min_samples:
            raise ValueError(
                f"Training data too small: {len(self.train_data)} samples but "
                f"block_size * batch_size = {min_samples}. "
                f"Reduce batch_size/block_size or add more data."
            )

        # Live feed ingestion: when configured on a feed data_path, a
        # FeedBatchSampler streams new corpus records into the train batch
        # source on a timer (see TrainerConfig.feed_refresh_interval).
        self._feed_sampler = self._build_feed_sampler_if_configured()
        # Owned data (goal 14): ExperienceSampler streams chat+feedback when
        # data_path is an experience source (and feed is not also configured).
        self._owned_metadata: dict | None = None
        self._experience_sampler = self._build_experience_sampler_if_configured()
        self._owned_objective = self._build_owned_objective_if_configured()
        # Step strategies: the single per-step seam (MetaTrainer injects here;
        # legacy EWC/owned attrs are wrapped by _iter_strategies, not copied).
        self.strategies: list[StepStrategy] = list(strategies or ())

        # Self-gen flywheel: producer gates model-generated continuations at
        # the corpus write boundary; the sampler mixes them into train batches
        # at config.selfgen_quota (0 = disabled).
        self._selfgen_producer = None
        self._selfgen_sampler = None
        self._selfgen_mix_rng = np.random.default_rng(42)
        self._build_selfgen_if_configured()

        # ── Algorithmic curriculum (Real/Fair/Good Life) ──────────────
        # When curriculum_adapters is configured, the trainer builds per-modality
        # adapters and an AlgorithmicCurriculum that allocates batch slots based
        # on per-modality loss EMA (battery metaphor). Bypasses the legacy
        # single data_path get_batch path.
        self._curriculum = None
        self._curriculum_adapters: dict[str, Any] = {}
        if self.config.curriculum_adapters:
            self._build_curriculum()

        # Compute data quality metrics
        self._data_quality, self._avg_quality = _measure_and_gate(
            self.data,
            self.itos,
            min_quality=self.config.min_data_quality,
            max_toxicity=self.config.max_toxicity_rate,
        )

        # Create model
        self._create_model()

        # Setup optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Setup checkpointing (resume-only manager; save_checkpoint is the writer)
        self.checkpoint_manager = CheckpointManager(self.config.checkpoint_dir)

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.accumulation_step = 0
        self._curriculum_last_modalities: list[str] | None = None

        logger.info(
            "Train: %d, Val: %d",
            len(self.train_data),
            len(self.val_data),
            extra={"tag": "TRAIN"},
        )

    def _setup_device(self) -> str:
        """Resolve ``TrainerConfig.device`` to a real backend and record it.

        The autograd engine is NumPy, so a device is *a compute backend*, not a
        second model: ``"cpu"`` pins NumPy for this run (a GPU host must not
        silently take over — that is what ``"cpu"`` already claimed and, before
        this, did not do), ``"auto"`` takes the accelerator probe's choice, and
        ``"cuda"``/``"metal"``/``"opencl"`` are declarations that either resolve
        or raise. ``train/evaluate/generate`` push the resolved backend as a
        thread-local pin, so two jobs in one process cannot fight over it.
        """
        from domain.slolib._internal.gpu import accelerator_for

        try:
            accelerator = accelerator_for(self.config.device)
        except (RuntimeError, ValueError) as e:
            raise RuntimeError(
                f"device={self.config.device!r} cannot be used on this host: {e}"
            ) from e
        self._accelerator = accelerator
        logger.info(
            "Device: requested=%s resolved=%s (%s)",
            self.config.device,
            accelerator.name,
            accelerator.device_type,
            extra={"tag": "TRAIN"},
        )
        return accelerator.name

    def _create_model(self):
        """Create and setup the model (optionally wrapped with LoRA)."""
        logger.info(
            "=== Creating Model ===",
            extra={"tag": "TRAIN"},
        )
        self.model = SloughGPTModel(
            vocab_size=self.vocab_size,
            n_embed=self.config.n_embed,
            n_layer=self.config.n_layer,
            n_head=self.config.n_head,
            block_size=self.config.block_size,
            dropout=self.config.dropout,
        )

        logger.info(
            "Model: SloughGPTModel (RoPE, SwiGLU, RMSNorm, SDPA)",
            extra={"tag": "TRAIN"},
        )
        logger.info(
            "Base model params: %d",
            self.model.num_parameters(),
            extra={"tag": "TRAIN"},
        )

        # Apply LoRA
        if self.config.use_lora:
            logger.info(
                "=== Applying LoRA ===",
                extra={"tag": "TRAIN"},
            )
            lora_config = LoRAConfig(
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                # SlonNet RUNTIME names (SloMultiHeadAttention.W_q…,
                # SloFeedForward.w1…) — the checkpoint vocabulary (q_proj…)
                # never matches _walk_slo_tree, so attention silently stayed
                # dense under a "LoRA" run (card 20261101_052145).
                target_modules=["W_q", "W_k", "W_v", "W_o", "w1", "w2", "w3"],
            )
            self.model = apply_lora_to_model(
                self.model, config=lora_config, freeze_base=self.config.lora_freeze_base
            )
            lora_params = sum(p.numel() for n, p in self.model.named_parameters() if "lora_" in n)
            total = sum(p.numel() for p in self.model.parameters())
            logger.info(
                "LoRA params: %d (%.1f%%)",
                lora_params,
                100 * lora_params / total,
                extra={"tag": "TRAIN"},
            )

        # Initialize EWC if enabled (prevents catastrophic forgetting)
        self._ewc = None
        # Post-run snapshot toggle: ON by default (the continual-learning
        # resume path wants a snapshot after every run). The curriculum
        # runner switches it off and owns snapshots at its named stage
        # boundaries instead — train()'s anonymous per-run snapshot would
        # otherwise double the (expensive) Fisher estimation every stage.
        self.ewc_snapshot_after_train = True
        if self.config.use_ewc:
            from domain.training._internal.ewc import EwcContinualLearner, EWCParameters

            ewc_params = EWCParameters(
                lambda_ewc=self.config.ewc_lambda,
                num_samples=self.config.ewc_num_samples,
                ema_decay=self.config.ewc_ema_decay,
            )
            self._ewc = EwcContinualLearner(self.model, params=ewc_params)
            logger.info(
                "EWC enabled: lambda=%.1f samples=%d",
                self.config.ewc_lambda,
                self.config.ewc_num_samples,
                extra={"tag": "TRAIN"},
            )

    def _create_optimizer(self):
        """Create SloAdamW optimizer with decoupled weight decay."""
        from domain.training._internal.slonet import create_optimizer

        # Single optimizer creation site (create_optimizer) — the owned-path
        # optimizer (AdamW + decoupled decay) is decided here, not per loop.
        return create_optimizer(
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _create_scheduler(self):
        """Create learning rate scheduler with adaptive defaults."""
        from domain.training._internal.lr_schedulers import create_scheduler

        if self.config.max_steps:
            total_steps = self.config.max_steps
        else:
            steps_per_epoch = (
                len(self.train_data) // self.config.block_size // self.config.batch_size
            )
            total_steps = steps_per_epoch * self.config.epochs

        # Adaptive learning rate based on model size
        param_count = sum(p.numel() for p in self.model.parameters())
        if param_count < 1_000_000:  # < 1M params: small model
            max_lr = self.config.learning_rate
            min_lr = self.config.min_lr
        elif param_count < 10_000_000:  # 1M-10M params: medium model
            max_lr = self.config.learning_rate * 0.5
            min_lr = self.config.min_lr * 0.5
        else:  # > 10M params: large model
            max_lr = self.config.learning_rate * 0.25
            min_lr = self.config.min_lr * 0.25

        return create_scheduler(
            self.optimizer,
            scheduler_type=self.config.scheduler_type,
            total_steps=total_steps,
            warmup_steps=self.config.warmup_steps,
            min_lr=min_lr,
            max_lr=max_lr,
        )

    @property
    def training_model(self):
        """Get the model for training (single-process CPU; always the raw model)."""
        return self.model

    def get_batch(self, split: str = "train") -> tuple:
        """Get a batch of data as numpy arrays.

        Uses vectorized advanced indexing instead of Python-level loops
        for O(1) batch construction regardless of batch_size.

        When live feed ingestion is configured, the train split streams from
        the FeedBatchSampler (fixed vocab, timer refresh); val stays on the
        initial snapshot. The self-gen flywheel mixes in at most
        ``selfgen_quota`` of train batches (anti-collapse: the static data
        always keeps its share).
        """
        if split == "train" and self._selfgen_sampler is not None:
            if self._selfgen_mix_rng.random() < self.config.selfgen_quota:
                x, y = self._selfgen_sampler.get_batch(self.config.batch_size)
                return x.astype(np.int64), y.astype(np.int64)
        if split == "train" and self._experience_sampler is not None:
            x, y = self._experience_sampler.get_batch(self.config.batch_size)
            return x.astype(np.int64), y.astype(np.int64)
        if split == "train" and self._feed_sampler is not None:
            x, y = self._feed_sampler.get_batch(self.config.batch_size)
            return x.astype(np.int64), y.astype(np.int64)
        # Algorithmic curriculum (Real/Fair/Good Life): per-modality adapters
        # emit token arrays; trainer splits into x/y like legacy batches.
        if split == "train" and self._curriculum is not None:
            sample = self._curriculum.sample_batch(self.config.batch_size)
            tokens = sample["tokens"]  # (B, T) int64
            self._curriculum_last_modalities = sample["modality"]
            block_size = self.config.block_size
            x = tokens[:, :-1] if tokens.shape[1] > block_size + 1 else tokens[:, :block_size]
            y = tokens[:, 1:] if tokens.shape[1] > block_size + 1 else tokens[:, 1:block_size + 1]
            # Truncate/pad to block_size
            if x.shape[1] > block_size:
                x = x[:, :block_size]
                y = y[:, :block_size]
            elif x.shape[1] < block_size:
                pad = np.full((x.shape[0], block_size - x.shape[1]), 262146, dtype=np.int64)  # PAD
                x = np.concatenate([x, pad], axis=1)
                y = np.concatenate([y, pad], axis=1)
            return x.astype(np.int64), y.astype(np.int64)
        data = self.train_data if split == "train" else self.val_data
        batch_size = self.config.batch_size
        block_size = self.config.block_size

        idx = np.random.randint(0, len(data) - block_size, size=batch_size)
        offsets = np.arange(block_size)
        x = data[idx[:, None] + offsets]
        y = data[idx[:, None] + offsets + 1]
        return x, y

    def _build_feed_sampler_if_configured(self):
        """Build the live feed sampler, or None when not configured.

        Requires ``config.feed_refresh_interval > 0`` AND a feed data_path
        (``feed:<source>`` / ``http(s)://...``). FeedBatchSampler owns the
        offset cursor and the refresh timer; unknown characters map to token 0
        so the fixed model vocabulary never resizes (embedding/output dims are
        stable while new records stream in).
        """
        from domain.training._internal.training_feed import FeedBatchSampler

        if self.config.feed_refresh_interval <= 0:
            return None
        if not is_feed_source(self.data_path):
            logger.warning(
                "feed_refresh_interval set but data_path %r is not a feed spec — "
                "live ingestion ignored",
                self.data_path,
                extra={"tag": "TRAIN"},
            )
            return None
        if self.data_path.startswith("feed:"):
            source = self.data_path.split(":", 1)[1]
            feed_url = None
        else:
            source = "api-conversations"
            feed_url = self.data_path
        sampler = FeedBatchSampler(
            stoi=self.stoi,
            block_size=self.config.block_size,
            feed_url=feed_url,
            source=source,
            refresh_interval=self.config.feed_refresh_interval,
            use_prompt_engine=True,
        )
        logger.info(
            "Live feed ingestion enabled for %s (interval=%.1fs, %d pairs)",
            self.data_path,
            self.config.feed_refresh_interval,
            sampler.stats()["pairs"],
            extra={"tag": "TRAIN"},
        )
        return sampler

    def _build_selfgen_if_configured(self):
        """Build the self-gen producer + sampler, or stay None when disabled.

        Requires ``config.selfgen_interval > 0``. The producer resolves (and
        creates if needed) the self-gen corpus; the FeedBatchSampler drains it
        with unknown chars mapped to token 0, same fixed-vocab contract as the
        live feed path. Corpus seeding happens here so a first-ever run starts
        with prompts before the model generates anything.
        """
        if self.config.selfgen_interval <= 0:
            return None
        from domain.training._internal.selfgen import (
            SelfGenProducer,
            resolve_corpus_path,
        )

        prompts = list(self.config.selfgen_prompts or [])
        if not prompts:
            head = "".join(self.itos.get(int(i), "") for i in self.data[:2048])
            prompts = SelfGenProducer.prompts_from_text(head, count=8)
        if not prompts:
            logger.warning(
                "selfgen_interval set but no prompts derivable — self-gen disabled",
                extra={"tag": "TRAIN"},
            )
            return None

        corpus_path = resolve_corpus_path(
            self.config.selfgen_source, local_base=self.config.selfgen_local_base
        )
        producer = SelfGenProducer(
            corpus_path, prompts, min_quality=self.config.selfgen_min_quality
        )
        producer.ensure_corpus()
        self._selfgen_producer = producer
        self._selfgen_sampler = self._make_selfgen_sampler()
        logger.info(
            "Self-gen flywheel enabled (interval=%d, quota=%.2f, samples=%d, corpus=%s)",
            self.config.selfgen_interval,
            self.config.selfgen_quota,
            self.config.selfgen_samples,
            corpus_path,
            extra={"tag": "TRAIN"},
        )
        return producer

    def _make_selfgen_sampler(self):
        """Build the FeedBatchSampler draining the self-gen corpus (or None)."""
        from domain.training._internal.training_feed import FeedBatchSampler

        try:
            return FeedBatchSampler(
                stoi=self.stoi,
                block_size=self.config.block_size,
                source=self.config.selfgen_source,
                refresh_interval=0.0,  # explicit refresh after each round
                local_base=self.config.selfgen_local_base,
                max_pairs=1024,
            )
        except Exception as exc:
            logger.warning(
                "self-gen sampler unavailable (%s) — flywheel disabled",
                exc,
                extra={"tag": "TRAIN"},
            )
            self._selfgen_producer = None
            return None

    def _selfgen_round(self) -> dict[str, float]:
        """Generate → gate → append → refresh for one self-gen round.

        Uses the trainer's own live model (train ≡ serve via ``generate``);
        any failure is logged and swallowed — generation must never kill the
        training run.
        """
        producer = self._selfgen_producer
        if producer is None:
            return {}
        accepted = 0
        prompts = producer.next_prompts(self.config.selfgen_samples)
        producer.rounds += 1  # count the attempt so failures don't re-log round 1
        try:
            for prompt in prompts:
                text = self.generate(
                    prompt,
                    max_tokens=self.config.selfgen_max_tokens,
                    temperature=self.config.selfgen_temperature,
                )
                continuation = text[len(prompt) :] if text.startswith(prompt) else text
                if producer.accept(prompt, continuation):
                    accepted += 1
            if accepted and self._selfgen_sampler is not None:
                self._selfgen_sampler.refresh()
        except Exception as exc:
            logger.warning(
                "self-gen round %d failed (training continues): %s",
                producer.rounds,
                exc,
                extra={"tag": "TRAIN"},
            )
        finally:
            self.model.train()  # generate() switched to eval; restore (train_step also resets)
        if accepted:
            logger.info(
                "Self-gen round %d: %d/%d accepted (written=%d, corpus=%s)",
                producer.rounds,
                accepted,
                len(prompts),
                producer.written,
                producer.corpus_path,
                extra={"tag": "TRAIN"},
            )
        return {"selfgen_accepted": float(accepted), "selfgen_written": float(producer.written)}

    def _build_experience_sampler_if_configured(self):
        """Build ExperienceSampler when data_path is an owned-experience source."""
        if not is_experience_source(self.data_path):
            return None
        if is_feed_source(self.data_path):
            return None  # feed path owns streaming when both somehow match
        from domain.training._internal.experience_adapter import ExperienceSampler

        sampler = ExperienceSampler(
            stoi=self.stoi,
            block_size=self.config.block_size,
            seed=42,
        )
        stats = sampler.stats()
        logger.info(
            "Owned experience sampler enabled (%d pairs, %d tokens)",
            stats["pairs"],
            stats["tokens"],
            extra={"tag": "TRAIN"},
        )
        # Metadata for OwnedObjective: prefer feedback-style high ratings as
        # a simple memory-consolidation signal; tool_success defaults off.
        self._owned_metadata = {
            "memory_match": np.ones(max(1, stats["pairs"]), dtype=np.float32),
        }
        return sampler

    def _build_owned_objective_if_configured(self):
        """Construct OwnedObjective when config.use_owned_objective is true (goal 13)."""
        if not getattr(self.config, "use_owned_objective", False):
            return None
        from domain.training._internal.owned_objective import (
            OwnedObjective,
            OwnedObjectiveConfig,
        )

        obj = OwnedObjective(
            OwnedObjectiveConfig(
                tool_success_weight=float(self.config.owned_tool_weight),
                memory_weight=float(self.config.owned_memory_weight),
            )
        )
        logger.info(
            "Owned objective enabled (tool_w=%.2f mem_w=%.2f)",
            self.config.owned_tool_weight,
            self.config.owned_memory_weight,
            extra={"tag": "TRAIN"},
        )
        return obj

    def _build_curriculum(self):
        """Build per-modality adapters + AlgorithmicCurriculum (Real/Fair/Good Life).

        Adapters emit BatchArray[np.ndarray] where __getitem__ → (T,) int64 in
        the unified vocabulary. The curriculum allocates batch slots based on
        per-modality loss EMA — battery metaphor: high loss = drain = more steps,
        plateau = charge = fewer steps.
        """
        adapters: dict[str, Any] = {}
        tok = UnifiedTokenizer()
        for modality, data_path in self.config.curriculum_adapters.items():
            if modality == "image":
                adapters["image"] = RealLifeImageBatchArray(data_path, tok)
            elif modality == "audio":
                adapters["audio"] = RealLifeAudioBatchArray(data_path, tok)
            elif modality == "code":
                adapters["code"] = RealLifeCodeBatchArray(data_path, tok)
            elif modality == "exe":
                adapters["exe"] = RealLifeExeBatchArray(data_path, tok)
            else:
                raise ValueError(
                    f"Unknown curriculum modality: {modality}. "
                    f"Expected one of: image, audio, code, exe."
                )

        self._curriculum_adapters = adapters
        self._curriculum = AlgorithmicCurriculum(
            adapters=adapters,
            min_ratio=self.config.curriculum_min_ratio,
            max_ratio=self.config.curriculum_max_ratio,
            smoothing=self.config.curriculum_smoothing,
            plateau_window=self.config.curriculum_plateau_window,
            plateau_threshold=self.config.curriculum_plateau_threshold,
        )
        logger.info(
            "Algorithmic curriculum enabled: modalities=%s",
            ", ".join(adapters.keys()),
            extra={"tag": "TRAIN"},
        )

    def _get_train_loader(self, num_batches: int = 10):
        """Generate training batches for EWC Fisher estimation."""
        for _ in range(num_batches):
            yield self.get_batch("train")

    @_gc_parked_step
    def _iter_strategies(self) -> list[StepStrategy]:
        """Strategies active for this step, in composition order.

        Legacy trainer attributes are wrapped as strategies so their inline
        behavior is preserved exactly (EWC penalty first when snapshots exist,
        then the owned objective with its ``owned_`` metric namespacing);
        injected strategies (MetaTrainer) run after them.
        """
        active: list[StepStrategy] = []
        if self._ewc is not None:
            active.append(EwcStrategy(self._ewc))
        if self._owned_objective is not None:
            active.append(OwnedObjectiveStrategy(self._owned_objective))
        active.extend(self.strategies)
        return active

    def train_step(self) -> dict[str, float]:
        """Execute a single training step on the pure numpy SloNet path."""
        model = self.training_model
        model.train()
        self._last_grad_norm = None  # fresh step; set below if a boundary clips

        x, y = self.get_batch("train")
        # Replay anchors for this step's StepTrace (cheap blake2b receipt —
        # raw batches are never shipped, they are regenerable from these).
        self._trace_fingerprint = fingerprint_batch(x)
        self._trace_tokens = int(x.size)
        scale_factor = 1.0 / self.config.gradient_accumulation_steps

        logits, loss = model(x, y)

        # NaN/Inf guard: skip corrupted batches to prevent model corruption
        loss_val = loss.item()
        if not np.isfinite(loss_val):
            logger.warning(
                "train_step: non-finite loss (%s), skipping batch",
                loss_val,
                extra={"tag": "TRAIN"},
            )
            self._nan_count = getattr(self, "_nan_count", 0) + 1
            if self._nan_count > 10:
                raise RuntimeError(f"Too many NaN losses ({self._nan_count}), aborting training")
            return {"loss": self._ema_loss or 0.0, "raw_loss": loss_val, "skipped": True}

        self._nan_count = 0

        # Record loss to training monitor
        try:
            from domain.training._internal.monitor import get_training_monitor

            monitor = get_training_monitor()
            monitor.record_loss(
                loss_val, epoch=getattr(self, "current_epoch", 0), step=self.global_step
            )
        except Exception:
            pass

        # Step strategies — the single per-step seam (StepStrategy): legacy EWC
        # and the owned objective compose first in their historical order, then
        # any injected strategies (MetaTrainer). Metric keys are final.
        strategy_metrics: dict[str, float] = {}
        for strategy in self._iter_strategies():
            loss, step_metrics = strategy.compute(
                model, x, y, loss, logits=logits, metadata=self._owned_metadata
            )
            if step_metrics:
                strategy_metrics.update(step_metrics)

        (loss * scale_factor).backward()
        self.accumulation_step += 1
        raw_loss = loss.item() / scale_factor
        # EMA smoothing: true exponential moving average that may rise with
        # batch noise, so the reported curve tracks the raw loss honestly
        # instead of freezing at a one-way floor.
        if self._ema_loss is None:
            ema = raw_loss
        else:
            ema = self._ema_alpha * raw_loss + (1 - self._ema_alpha) * self._ema_loss
        self._ema_loss = ema
        self._last_train_loss = raw_loss
        metrics = {"loss": self._ema_loss, "raw_loss": raw_loss}
        if strategy_metrics:
            for k, v in strategy_metrics.items():
                metrics[k] = v

        # Algorithmic curriculum: update per-modality EMA loss & charge.
        if self._curriculum is not None and self._curriculum_last_modalities:
            for modality in set(self._curriculum_last_modalities):
                self._curriculum.update(raw_loss, modality)
            self._curriculum_last_modalities = None

        if self.accumulation_step >= self.config.gradient_accumulation_steps:
            params = [p for p in model.parameters() if p.grad is not None]
            if self.config.max_grad_norm > 0 and params:
                total_norm = clip_gradients(params, self.config.max_grad_norm)
                self._last_grad_norm = float(total_norm)

                # Record gradient norm to training monitor
                try:
                    from domain.training._internal.monitor import get_training_monitor

                    monitor = get_training_monitor()
                    monitor.record_gradient(
                        total_norm, epoch=getattr(self, "current_epoch", 0), step=self.global_step
                    )
                except Exception:
                    pass

            self.optimizer.step(params)
            zero_grads(list(model.parameters()))
            if self.scheduler is not None:
                self.scheduler.step()
            self.accumulation_step = 0

        return metrics

    def _assemble_step_trace(
        self,
        metrics: dict[str, float],
        dispatch_before: dict[str, int],
        dispatch_after: dict[str, int],
    ) -> StepTrace:
        """Build one step's reduction-set receipt (see trace.py).

        Counter fields are deltas across the caller's snapshot window —
        exactly the compute between ``dispatch_before`` and ``dispatch_after``
        — so eval/selfgen/logging between steps never pollutes a step's
        residency numbers.
        """
        lr = self.scheduler.get_last_lr()[0] if self.scheduler else self.config.learning_rate
        delta = {k: dispatch_after[k] - dispatch_before[k] for k in dispatch_before}
        return StepTrace(
            step=int(self.global_step),
            batch_fingerprint=self._trace_fingerprint,
            tokens_this_step=self._trace_tokens,
            loss=float(metrics["loss"]),
            raw_loss=float(metrics.get("raw_loss", metrics["loss"])),
            lr=float(lr),
            grad_norm=self._last_grad_norm,
            skipped=bool(metrics.get("skipped", False)),
            steps_per_s=round(self._steps_per_sec(), 3),
            device=str(self.device),
            gpu_matmuls=int(delta["gpu_matmuls"]),
            cpu_matmuls=int(delta["cpu_matmuls"]),
            fallbacks=int(delta["fallbacks"]),
            h2d_bytes=int(delta["h2d_bytes"]),
            d2h_bytes=int(delta["d2h_bytes"]),
        )

    def get_step_trace(self, step: int | None = None) -> StepTrace | None:
        """The reduction-set receipt for ``step`` (default: the latest).

        Returns None before the first step or when ``step`` has aged out of
        the bounded ring (last 128 steps). This is the debug surface: after
        any "why is training slow?" report, step 1's trace answers which
        path the matmuls took.
        """
        traces = getattr(self, "_step_traces", None)
        if not traces:
            return None
        if step is None:
            return traces[-1]
        for trace in reversed(traces):
            if trace.step == step:
                return trace
        return None

    @_device_scoped
    def evaluate(self, num_batches: int = 10) -> dict[str, float]:
        """Evaluate the model on the validation split.

        Uses 10 batches — sufficient for loss estimation while keeping the
        per-eval cost low.
        """
        import time as _time

        eval_start = _time.monotonic()

        model = self.training_model
        model.eval()

        total_loss = 0.0
        steps = 0

        for _ in range(num_batches):
            x, y = self.get_batch("val")
            _, loss = model(x, y)
            loss_val = loss.item()
            if np.isfinite(loss_val):
                total_loss += loss_val
                steps += 1
            else:
                logger.debug("evaluate: non-finite loss (%s), skipping batch", loss_val)

        avg_loss = total_loss / max(steps, 1)
        elapsed_ms = (_time.monotonic() - eval_start) * 1000
        logger.info(
            "train_pipeline: evaluate complete",
            extra={
                "eval_loss": round(avg_loss, 4),
                "eval_ppl": round(float(np.exp(avg_loss)), 2),
                "batches": num_batches,
                "elapsed_ms": round(elapsed_ms, 1),
            },
        )
        return {"eval_loss": avg_loss, "eval_ppl": float(np.exp(avg_loss))}

    def _restore_from_checkpoint_bundle(self, checkpoint: dict[str, Any]) -> None:
        """Load weights (required) and best-effort training state from a loaded checkpoint dict."""
        normalized = normalize_raw_checkpoint(checkpoint)
        version = normalized.get("version")
        if isinstance(version, dict) and version.get("id"):
            self._parent_version_id = str(version["id"])
        state = extract_state_dict(normalized)
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            logger.warning(
                "Strict state_dict load failed (%s); retrying with strict=False",
                exc,
                extra={"tag": "TRAIN"},
            )
            incomp = self.model.load_state_dict(state, strict=False)
            if incomp is not None and (incomp.missing_keys or incomp.unexpected_keys):
                logger.warning(
                    "Partial load: missing=%s unexpected=%s",
                    incomp.missing_keys,
                    incomp.unexpected_keys,
                    extra={"tag": "TRAIN"},
                )

        opt = normalized.get("optimizer_state_dict")
        if isinstance(opt, dict) and opt:
            try:
                params = (
                    list(self.model.parameters()) if hasattr(self.model, "parameters") else None
                )
                self.optimizer.load_state_dict(opt, params=params)
            except Exception as exc:
                logger.warning(
                    "Could not load optimizer_state_dict (fresh optimizer): %s",
                    exc,
                    extra={"tag": "TRAIN"},
                )

        sched = normalized.get("scheduler_state_dict")
        if self.scheduler is not None and isinstance(sched, dict) and sched:
            try:
                self.scheduler.load_state_dict(sched)
            except Exception as exc:
                logger.warning(
                    "Could not load scheduler_state_dict (fresh LR schedule): %s",
                    exc,
                    extra={"tag": "TRAIN"},
                )

        self.global_step = int(normalized.get("step", 0))
        self.current_epoch = int(normalized.get("epoch", 0))
        self.accumulation_step = int(normalized.get("accumulation_step", 0))

        st = normalized.get("stoi")
        it = normalized.get("itos")
        if isinstance(st, dict) and isinstance(it, dict) and st and it:
            self.stoi = st
            self.itos = it
            self.vocab_size = len(st)

        logger.info(
            "Resumed from step %s epoch %s",
            self.global_step,
            self.current_epoch,
            extra={"tag": "TRAIN"},
        )

    def _progress_denominator(self, steps_per_epoch: int) -> int:
        """Estimated total optimizer steps for UI progress (caps ``max_steps`` vs epoch budget)."""
        pe = max(1, steps_per_epoch)
        epoch_budget = max(1, pe * max(1, self.config.epochs))
        if self.config.max_steps is not None:
            return max(1, min(int(self.config.max_steps), epoch_budget))
        return epoch_budget

    def _steps_per_epoch(self) -> int:
        """Optimizer steps in one full pass over the training data (0 when no data)."""
        if getattr(self, "train_data", None) is None:
            return 0
        return len(self.train_data) // self.config.block_size // self.config.batch_size

    @property
    def _completed_epochs(self) -> int:
        """Fully completed epochs of training, derived from the absolute step count.

        Computed as ``global_step // steps_per_epoch`` so the value stays honest
        across mid-epoch checkpoints and resume boundaries (the trainer restarts
        an epoch's inner loop at the resumed step, so per-process epoch counting
        would drift; the absolute step count does not).
        """
        spe = self._steps_per_epoch()
        return self.global_step // spe if spe else 0

    def _training_elapsed(self) -> float:
        """Seconds since training start (0 before the loop begins)."""
        start = getattr(self, "_training_start_time", None)
        if start is None:
            return 0.0
        return max(0.0, time.time() - start)

    def _steps_per_sec(self) -> float:
        """Whole-run optimizer steps per second (``global_step / elapsed``).

        Not a rolling window: eval and checkpoint pauses count against
        elapsed time, so this understates raw step compute after heavy IO
        (the "1.4 steps/s" symptom in card 20261107_113837 — since fixed
        by the binary optimizer sidecar, 16.5s → 0.47s per save).
        """
        elapsed = self._training_elapsed()
        if elapsed <= 0 or self.global_step <= 0:
            return 0.0
        return self.global_step / elapsed

    def _eta_seconds(self, steps_per_epoch: int) -> float | None:
        """Estimated seconds until the final step, or None when speed is 0."""
        total = self._progress_denominator(steps_per_epoch)
        remaining = max(0, total - self.global_step)
        sps = self._steps_per_sec()
        if sps <= 0 or remaining <= 0:
            return None
        return remaining / sps

    @staticmethod
    def _format_eta(seconds: float | None) -> str:
        """Render a seconds value as a human ETA string (``--`` when unknown)."""
        if seconds is None or seconds < 0:
            return "--"
        total_s = int(seconds)
        m, s = divmod(total_s, 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}h {m:02d}m"
        if m:
            return f"{m}m {s:02d}s"
        return f"{s}s"

    @_gc_parked
    @_device_scoped
    def train(
        self,
        resume: bool = False,
        resume_path: str | None = None,
        resume_checkpoint: dict[str, Any] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Full training loop.

        Args:
            resume: If True, load a checkpoint and continue training. The
                checkpoint comes from ``resume_checkpoint`` when provided,
                otherwise ``resume_path``, otherwise the latest readable
                checkpoint under ``checkpoint_dir``. An explicit ``resume_path``
                that cannot be loaded raises :class:`ValueError`; an implicit
                resume (no path) with no checkpoint logs a warning and starts
                fresh.
            resume_path: Optional checkpoint path (.soul or .npz). Accepts full
                ``CheckpointManager`` bundles (model + optimizer + scheduler + step/epoch) and
                **weights-only** bundles (``model_state_dict`` or flat tensors) as normalized
                by :func:`domain.training._internal.checkpoint_utils.normalize_raw_checkpoint`. Optimizer
                and scheduler load are best-effort.
            resume_checkpoint: Optional pre-loaded checkpoint bundle to restore
                from, bypassing all disk I/O. Takes precedence over
                ``resume_path`` and ``latest``. Callers that already resolved
                and loaded a checkpoint (e.g. crash recovery, which uses
                :meth:`CheckpointManager.load_latest_with_path`) hand it here so
                the checkpoint is loaded exactly once.
            on_progress: Optional callback invoked on a throttled schedule with a dict
                containing at least: ``global_step``, ``epoch`` (1-based), ``epochs``,
                ``steps_per_epoch``, ``progress_percent`` (0--99 while running),
                ``train_loss`` (last batch), optional ``eval_loss``, ``learning_rate``.
            cancel_event: Optional threading.Event — if set, training stops cooperatively.
            pause_event: Optional threading.Event — if set, training loop sleeps until cleared.

        Raises:
            ValueError: When ``resume`` is True and an explicit ``resume_path``
                is missing, uses an unsupported format, or is unreadable
                (corrupt/truncated). The path is never silently replaced by a
                different checkpoint. Also raised when ``resume_checkpoint`` is
                provided without ``resume=True`` — a pre-loaded bundle must
                never be silently discarded.
        """
        if resume_checkpoint is not None and not isinstance(resume_checkpoint, dict):
            raise ValueError(
                "resume_checkpoint must be a checkpoint bundle dict (as returned by "
                "load_from_path / load_latest_with_path), got "
                f"{type(resume_checkpoint).__name__}"
            )
        if resume_checkpoint is not None and not resume:
            raise ValueError(
                "resume_checkpoint requires resume=True: a pre-loaded bundle is "
                "only consumed when resuming training"
            )
        if resume:
            if resume_checkpoint is not None:
                checkpoint = resume_checkpoint
            elif resume_path:
                try:
                    checkpoint = CheckpointManager.load_from_path(resume_path)
                except Exception as exc:
                    raise ValueError(
                        f"Cannot resume from '{resume_path}': checkpoint is unreadable ({exc})"
                    ) from exc
                if checkpoint is None:
                    raise ValueError(
                        f"Cannot resume from '{resume_path}': checkpoint missing or unsupported "
                        "(use a .soul or .npz file)"
                    )
            else:
                checkpoint = self.checkpoint_manager.load_latest()
            if checkpoint:
                self._restore_from_checkpoint_bundle(checkpoint)
            else:
                logger.warning(
                    "Resume requested but no checkpoint found under %s — starting fresh",
                    self.checkpoint_manager.checkpoint_dir,
                    extra={"tag": "TRAIN"},
                )

        logger.info(
            "Training config: %s",
            self.config,
            extra={"tag": "TRAIN"},
        )
        logger.info(
            "Total parameters: %s",
            f"{sum(p.numel() for p in self.model.parameters()):,}",
            extra={"tag": "TRAIN"},
        )
        if self._experiment_tracker is not None:
            n_params = sum(p.numel() for p in self.model.parameters())
            self._experiment_tracker.log_metrics(
                {"meta/total_parameters": float(n_params)},
                step=0,
            )

        def _emit_progress(
            *,
            steps_per_epoch: int,
            train_loss: float | None = None,
            eval_loss: float | None = None,
            done: bool = False,
            done_reason: str | None = None,
        ) -> None:
            if on_progress is None:
                return
            denom = self._progress_denominator(steps_per_epoch)
            pct = 100 if done else min(99, int(100 * self.global_step / denom))
            lr = self.scheduler.get_last_lr()[0] if self.scheduler else self.config.learning_rate
            sps = self._steps_per_sec()
            eta = None if sps <= 0 else max(0, int((denom - self.global_step) / sps))
            last_trace = self.get_step_trace()
            # step_trace flag gates only the trace-derived residency keys —
            # absent (not lying zeros) when off; "device" is unconditional.
            residency = (
                {
                    "gpu_matmuls": last_trace.gpu_matmuls if last_trace else 0,
                    "cpu_matmuls": last_trace.cpu_matmuls if last_trace else 0,
                    "fallbacks": last_trace.fallbacks if last_trace else 0,
                }
                if is_enabled("step_trace")
                else {}
            )
            try:
                on_progress(
                    {
                        "global_step": int(self.global_step),
                        "epoch": int(self.current_epoch + 1),
                        "epochs": int(self.config.epochs),
                        "steps_per_epoch": int(steps_per_epoch),
                        "total_steps": int(denom),
                        "progress_percent": int(pct),
                        "train_loss": train_loss,
                        "eval_loss": eval_loss,
                        "learning_rate": float(lr),
                        "steps_per_sec": round(sps, 2),
                        "eta_s": eta,
                        "elapsed_s": round(self._training_elapsed(), 1),
                        "done": done,
                        "done_reason": done_reason,
                        "avg_quality": self._avg_quality,
                        # StepTrace residency tripwires (additive): which path
                        # did this step's eligible matmuls actually take?
                        "device": str(self.device),
                        **residency,
                    }
                )
            except Exception:
                self._progress_fail_count = getattr(self, "_progress_fail_count", 0) + 1
                if self._progress_fail_count <= 3:
                    logger.exception(
                        "on_progress callback failed (attempt %d)",
                        self._progress_fail_count,
                        extra={"tag": "TRAIN"},
                    )
                if self._progress_fail_count == 3:
                    logger.warning(
                        "on_progress callback failed 3 times — UI may show stale progress",
                        extra={"tag": "TRAIN"},
                    )

        self._is_training = True
        self._training_start_time = time.time()

        # Record dashboard event
        try:
            from domain.infrastructure._internal.event_buffer import get_event_buffer

            epochs = self.config.epochs
            max_steps = self.config.max_steps or "unlimited"
            get_event_buffer().record("TRAIN", f"started epochs={epochs} max_steps={max_steps}")
        except Exception as exc:
            logger.debug("Failed to record training start event: %s", exc)

        for epoch in range(self.current_epoch, self.config.epochs):
            self.current_epoch = epoch

            if not self._is_training:
                logger.info(
                    "Training stopped at epoch %d",
                    epoch,
                    extra={"tag": "TRAIN"},
                )
                break

            logger.info(
                "Epoch %d/%d",
                epoch + 1,
                self.config.epochs,
                extra={"tag": "TRAIN"},
            )

            model = self.training_model
            model.train()

            train_loss = 0.0
            steps_per_epoch = (
                len(self.train_data) // self.config.block_size // self.config.batch_size
            )

            if steps_per_epoch == 0:
                raise ValueError(
                    f"Training data too small for block_size={self.config.block_size} "
                    f"and batch_size={self.config.batch_size}: only {len(self.train_data)} "
                    f"samples available, need at least {self.config.block_size * self.config.batch_size}"
                )

            if on_progress and steps_per_epoch > 0:
                _emit_progress(steps_per_epoch=steps_per_epoch, train_loss=None)

            for _step in range(steps_per_epoch):
                if self.config.max_steps and self.global_step >= self.config.max_steps:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    logger.info(
                        "Training cancelled at step %d",
                        self.global_step,
                        extra={"tag": "TRAIN"},
                    )
                    # Stop the whole run (not just this epoch): clear the
                    # in-progress flag so the next epoch iteration exits, and
                    # break the step loop. Final save still runs so a cancelled
                    # long-run leaves a resumable checkpoint.
                    self._is_training = False
                    break
                if pause_event is not None and pause_event.is_set():
                    logger.info(
                        "Training paused at step %d — waiting for resume",
                        self.global_step,
                        extra={"tag": "TRAIN"},
                    )
                    while pause_event.is_set():
                        if cancel_event is not None and cancel_event.is_set():
                            self._is_training = False
                            break
                        time.sleep(0.5)
                    if cancel_event is not None and cancel_event.is_set():
                        self._is_training = False
                        break

                # Emission seam for the step_trace flag: the dispatch counters
                # in slolib.gpu accumulate unconditionally — only assembling the
                # receipt into the ring is gated (tripwire stays live when off).
                trace_on = is_enabled("step_trace")
                dispatch_before = dispatch_stats() if trace_on else {}
                metrics = self.train_step()
                train_loss += metrics["loss"]
                self.global_step += 1
                # Per-step reduction-set receipt: counters delta across exactly
                # this step's compute (eval/selfgen/log work lands outside the
                # snapshot window), plus control signals and replay anchors.
                if trace_on:
                    self._step_traces.append(
                        self._assemble_step_trace(metrics, dispatch_before, dispatch_stats())
                    )

                # Self-gen flywheel: generate gated continuations with the
                # live model on schedule; failures never stop the run.
                if (
                    self._selfgen_producer is not None
                    and self.global_step % self.config.selfgen_interval == 0
                ):
                    self._selfgen_round()

                if self.global_step % self.config.log_interval == 0:
                    lr = (
                        self.scheduler.get_last_lr()[0]
                        if self.scheduler
                        else self.config.learning_rate
                    )
                    denom = self._progress_denominator(steps_per_epoch)
                    pct = min(100, int(100 * self.global_step / denom))
                    sps = self._steps_per_sec()
                    eta = self._eta_seconds(steps_per_epoch)
                    logger.info(
                        "Step %d/%d | Loss: %.4f | LR: %.2e | %d%% | %.1f steps/s | ETA %s",
                        self.global_step,
                        denom,
                        metrics["loss"],
                        lr,
                        pct,
                        sps,
                        self._format_eta(eta),
                        extra={"tag": "TRAIN"},
                    )
                    if self._experiment_tracker is not None:
                        self._experiment_tracker.log_metrics(
                            {
                                "train/loss": float(metrics["loss"]),
                                "train/learning_rate": float(lr),
                            },
                            step=int(self.global_step),
                        )

                if on_progress:
                    # Emit progress: every step for first 20 steps (smooth start),
                    # then every 5 steps (smooth chart without flooding SSE)
                    emit_interval = 1 if self.global_step <= 20 else 5
                    if self.global_step == 1 or self.global_step % emit_interval == 0:
                        _emit_progress(
                            steps_per_epoch=steps_per_epoch, train_loss=float(metrics["loss"])
                        )

                # Evaluation
                if self.global_step % self.config.eval_interval == 0:
                    eval_metrics = self.evaluate()
                    logger.info(
                        "Eval | Loss: %.4f | PPL: %.2f",
                        eval_metrics["eval_loss"],
                        eval_metrics["eval_ppl"],
                        extra={"tag": "TRAIN"},
                    )

                    # Check convergence
                    try:
                        from domain.training._internal.monitor import get_training_monitor

                        monitor = get_training_monitor()
                        monitor.check_convergence(epoch=getattr(self, "current_epoch", 0))
                    except Exception:
                        pass

                    if self._experiment_tracker is not None:
                        self._experiment_tracker.log_metrics(
                            {
                                "eval/loss": float(eval_metrics["eval_loss"]),
                                "eval/perplexity": float(eval_metrics["eval_ppl"]),
                            },
                            step=int(self.global_step),
                        )

                    if eval_metrics["eval_loss"] < self._best_val_loss:
                        self._best_val_loss = eval_metrics["eval_loss"]
                        self._patience_counter = 0
                        self.save_checkpoint(eval_metrics)
                        self._best_model_path = self._last_checkpoint_path
                    else:
                        self._patience_counter += 1

                    # Train loss plateau detection (independent of eval loss)
                    if hasattr(self, "_recent_train_losses"):
                        self._recent_train_losses.append(float(metrics["loss"]))
                        if len(self._recent_train_losses) > 10:
                            self._recent_train_losses.pop(0)
                        # Check if train loss has plateaued (std dev < 0.001 over last 10 evals)
                        if len(self._recent_train_losses) >= 5:
                            import numpy as _np

                            _std = float(_np.std(self._recent_train_losses[-10:]))
                            if _std < 0.001:
                                logger.info(
                                    "Train loss plateau detected (std=%.6f over last %d evals)",
                                    _std,
                                    min(len(self._recent_train_losses), 10),
                                    extra={"tag": "TRAIN"},
                                )
                    else:
                        self._recent_train_losses = [float(metrics["loss"])]

                    # Early stopping
                    if (
                        self.config.early_stopping_patience > 0
                        and self._patience_counter >= self.config.early_stopping_patience
                    ):
                        logger.info(
                            "Early stopping: no improvement for %d evals",
                            self._patience_counter,
                            extra={"tag": "TRAIN"},
                        )
                        self._early_stopped = True
                        self._is_training = False
                        if on_progress:
                            _emit_progress(
                                steps_per_epoch=steps_per_epoch,
                                train_loss=float(metrics["loss"]),
                                eval_loss=float(eval_metrics["eval_loss"]),
                                done=True,
                                done_reason=f"early_stopping:{self._patience_counter}",
                            )
                        break

                    if on_progress:
                        _emit_progress(
                            steps_per_epoch=steps_per_epoch,
                            train_loss=float(metrics["loss"]),
                            eval_loss=float(eval_metrics["eval_loss"]),
                        )

                # Checkpoint. With save_best_only, periodic (train-loss) saves
                # are skipped unless the loss is a new best; eval-improvement
                # and final saves are never gated. checkpoint_interval=0
                # disables periodic checkpoints entirely (final save remains).
                if (
                    self.config.checkpoint_interval
                    and self.global_step % self.config.checkpoint_interval == 0
                ):
                    if self.config.save_best_only and metrics["loss"] >= self._best_checkpoint_loss:
                        logger.info(
                            "Skipping periodic checkpoint (save_best_only; loss %.4f not a new best)",
                            float(metrics["loss"]),
                            extra={"tag": "TRAIN"},
                        )
                    else:
                        self._best_checkpoint_loss = metrics["loss"]
                        self.save_checkpoint({"loss": metrics["loss"]})

            if self.config.max_steps and self.global_step >= self.config.max_steps:
                break

        if not self._early_stopped:
            # Report the last observed loss, never a fabricated value. The soul
            # profile's final_train_loss is re-derived from _last_train_loss.
            self.save_checkpoint({"loss": self._last_train_loss}, is_final=True)
            if self._experiment_tracker is not None:
                self._experiment_tracker.log_metrics(
                    {
                        "train/best_eval_loss": float(self._best_val_loss),
                        "train/final_step": float(self.global_step),
                    },
                    step=int(self.global_step),
                )

        self._is_training = False

        # Save EWC snapshot after training (for continual learning)
        if self._ewc is not None and self.ewc_snapshot_after_train:
            self.save_ewc_snapshot(
                f"task_{int(time.time())}",
                f"train_{getattr(self.config, 'dataset', 'unknown')}",
            )

        # final_loss: prefer best eval loss, fall back to last train loss
        final_loss = self._best_val_loss
        if final_loss is None or (isinstance(final_loss, float) and final_loss == float("inf")):
            final_loss = self._last_train_loss

        # Record dashboard event
        try:
            from domain.infrastructure._internal.event_buffer import get_event_buffer

            final_loss_str = f"{final_loss:.4f}" if final_loss is not None else "n/a"
            get_event_buffer().record(
                "TRAIN", f"completed step={self.global_step} loss={final_loss_str}"
            )
        except Exception as exc:
            logger.debug("Failed to record training completion event: %s", exc)
        checkpoint_name = ""
        model_path = ""
        # Prefer best model path (set on eval improvement) over last checkpoint
        best = self._best_model_path or self._last_checkpoint_path
        if best:
            p = Path(best)
            checkpoint_name = p.name
            model_path = str(p)

        # Record training outcome for adaptive learning
        try:
            import time as _outcome_time

            from domain.training._internal.outcome_tracker import (
                TrainingOutcome,
                TrainingOutcomeTracker,
            )

            outcome = TrainingOutcome(
                run_id=f"train_{int(_outcome_time.time() * 1000)}",
                timestamp=_outcome_time.time(),
                dataset=getattr(self.config, "dataset", ""),
                dataset_size=getattr(self, "_dataset_size", 0),
                model=getattr(self.config, "model", "slnet"),
                method="finetune" if getattr(self.config, "use_lora", False) else "distill",
                epochs=getattr(self.config, "epochs", 0),
                batch_size=getattr(self.config, "batch_size", 0),
                learning_rate=getattr(self.config, "learning_rate", 0.0),
                max_seq_length=getattr(self.config, "block_size", 0),
                warmup_steps=getattr(self.config, "warmup_steps", 0),
                weight_decay=getattr(self.config, "weight_decay", 0.0),
                use_lora=getattr(self.config, "use_lora", False),
                lora_rank=getattr(self.config, "lora_rank", 0),
                lora_alpha=getattr(self.config, "lora_alpha", 0),
                final_loss=float(final_loss) if final_loss is not None else 0.0,
                best_loss=float(self._best_val_loss) if self._best_val_loss is not None else 0.0,
                training_time_s=(
                    time.time() - self._start_time if hasattr(self, "_start_time") else 0.0
                ),
                converged=not self._early_stopped and self._last_train_loss is not None,
                early_stopped=self._early_stopped,
            )
            tracker = TrainingOutcomeTracker()
            tracker.record(outcome)
        except Exception as exc:
            logger.debug("Failed to record training outcome: %s", exc)

        return TrainResult(
            success=True,
            best_eval_loss=self._best_val_loss,
            global_step=self.global_step,
            final_loss=final_loss,
            total_steps=self.global_step,
            epochs_completed=self._completed_epochs,
            model_path=self._best_model_path or model_path,
            checkpoint_name=checkpoint_name,
            avg_quality=self._avg_quality,
            data_quality=getattr(self, "_data_quality", None),
        )

    def save_ewc_snapshot(self, task_id: str, task_name: str | None = None) -> bool:
        """Consolidate current weights as EWC task ``task_id``.

        Saves a task snapshot (Fisher estimate + parameter anchor) and makes
        it the active penalty target (``current_task``), so the next
        training run's ``ewc_loss()`` penalizes drift from this point.
        Curriculum stage boundaries call this with the stage's name after
        the stage completes.

        Args:
            task_id: snapshot key — the stage name for curriculum runs.
            task_name: human-readable label; defaults to ``task_id``.

        Returns:
            ``True`` when the snapshot was saved, ``False`` when EWC is not
            enabled for this trainer or the estimation failed (logged).
        """
        if self._ewc is None:
            return False

        def _loss_fn(outputs, targets):
            # ewc.py's contract: loss_fn(logits, targets) — it calls this
            # after `outputs = self.model(inputs)`, so the CE is computed
            # straight from logits (the trainer's model(x, y) signature
            # never reaches this path; using it unpacked the (batch, block)
            # target array into two names and every snapshot silently failed).
            if not isinstance(outputs, Tensor):
                outputs = Tensor(np.asarray(outputs, dtype=np.float32))
            if not isinstance(targets, Tensor):
                targets = Tensor(np.asarray(targets, dtype=np.int64))
            return cross_entropy(outputs, targets)

        try:
            self._ewc.save_task_snapshot(
                task_id=task_id,
                task_name=task_name or task_id,
                train_loader=self._get_train_loader(),
                loss_fn=_loss_fn,
            )
            self._ewc.current_task = task_id
            logger.info("EWC snapshot saved", extra={"tag": "TRAIN", "task": task_id})
            return True
        except Exception as exc:
            logger.debug("EWC snapshot save failed: %s", exc)
            return False

    def swap_stage_data(self, data_path: Any, *, epochs: int | None = None) -> None:
        """Replace the training corpus mid-run for a curriculum stage transition.

        Model, optimizer, ``global_step`` and EWC consolidation history all
        persist across the swap; the corpus and stage-local bookkeeping
        (epoch counter, early-stopping/eval baselines, rolling quality
        scores) reset for the new stage. The stage gets a fresh scheduler
        horizon — the construction horizon would pin later stages at
        ``min_lr`` once they step past it (warmup re-runs per stage by
        design).

        The new corpus is tokenized through the EXISTING ``stoi`` — never a
        corpus-order rebuild: a fresh ``prepare_data`` would assign
        different ids to the same characters and silently remap everything
        the model learned. Characters absent from the stage-1 vocabulary
        map to token 0 (the documented unknown-char behaviour), so the
        vocabulary can never drift.

        Args:
            data_path: static dataset spec — a path, a dataset name, or a
                ``(path, ratio)`` list (as built by
                ``curriculum.compute_stage_mix``). Live sources (feed /
                experience) are refused: their samplers are bound to the
                original source at construction.
            epochs: stage epoch budget (sets ``config.epochs``).

        Raises:
            RuntimeError: called while ``train()`` is in flight, or for a
                live (feed/experience) source.
            FileNotFoundError: the new corpus does not resolve.
            ValueError: ``epochs < 1``, or the stage corpus violates the
                ``min_data_quality`` / ``max_toxicity_rate`` gates (state
                is left untouched when any of these raise).
        """
        if self._is_training:
            raise RuntimeError("cannot swap training data while train() is in flight")

        paths = [data_path] if isinstance(data_path, str) else [p for p, _ in data_path]
        for p in paths:
            if is_feed_source(p) or is_experience_source(p):
                raise RuntimeError(
                    f"curriculum stages must be static datasets; refusing live source {p!r}"
                )
        if epochs is not None and epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")

        # Load + tokenize + gate FIRST through the existing vocab — trainer
        # state stays untouched if anything below raises.
        text = load_corpus_text(data_path, block_size=self.config.block_size)
        validate_training_data(text)
        if self.tokenizer is not None:
            data = np.asarray(self.tokenizer.encode(text), dtype=np.int64)
            stoi = dict(self.tokenizer.stoi)
            itos = dict(self.tokenizer.itos)
            unknown = 0
        else:
            unknown = sum(1 for c in text if c not in self.stoi)
            data = np.asarray([self.stoi.get(c, 0) for c in text], dtype=np.int64)
            stoi, itos = self.stoi, self.itos
        quality, avg_quality = _measure_and_gate(
            data,
            itos,
            min_quality=self.config.min_data_quality,
            max_toxicity=self.config.max_toxicity_rate,
        )

        # ── commit the swap ──
        self.data_path = data_path
        self.data = data
        self.stoi = stoi
        self.itos = itos
        self._data_quality = quality
        self._avg_quality = avg_quality

        # Split data (same 90/10 as construction)
        n = int(0.9 * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

        if epochs is not None:
            self.config.epochs = epochs

        # Stage-local resets — cross-stage state (model, optimizer,
        # global_step, _ewc snapshots, _step_traces) deliberately untouched.
        self.current_epoch = 0
        self._early_stopped = False
        self._patience_counter = 0
        self._best_val_loss = float("inf")
        self._best_checkpoint_loss = float("inf")
        self._best_model_path = None
        self._train_loss_at_best = 0.0
        self._last_train_loss = None
        self._ema_loss = None
        self._quality_scores = []

        # Fresh schedule horizon for the new stage budget (uses the new
        # train_data split and the updated config.epochs).
        self.scheduler = self._create_scheduler()

        # Identity follows the data this stage actually trains on.
        (
            self.dataset_signature,
            self.dataset_signature_reason,
            self.dataset_signature_recipe,
        ) = _dataset_identity(self.data_path, self.data)

        if unknown:
            logger.warning(
                "stage swap: %d chars outside the existing vocabulary map to token 0",
                unknown,
                extra={"tag": "TRAIN"},
            )
        logger.info(
            "stage data swapped: %d tokens, epochs=%s",
            len(self.data),
            self.config.epochs,
            extra={"tag": "TRAIN"},
        )

    def save_checkpoint(self, metrics: dict[str, float] | None = None, is_final: bool = False):
        """Save a checkpoint in ``.soul`` format with vocab.

        Periodic checkpoints (``is_final=False``) carry full optimizer state so
        a crashed run resumes exactly — since phase 2 the .soul header holds a
        hash-pinned ``state_ref`` and the bytes live in the fsynced sibling
        ``<x>.optimizer.dat`` (resolved on load via the soul's base_dir). The
        final checkpoint (``is_final=True``) drops momentum buffers entirely —
        keeping the delivered artifact small, since it is intended for
        inference, not resume.

        Args:
            metrics: Optional training metrics to record (informational only;
                serialization reads tracked ``_last_train_loss`` /
                ``_best_val_loss``, never a fabricated placeholder).
            is_final: True on the last save of a run; prunes older checkpoints
                and strips optimizer momentum buffers from the artifact.

        Side effects:
            - writes ``<checkpoint_dir>/<dataset>_<timestamp>.soul``
            - prunes stale checkpoints via ``_prune_stale_checkpoints``

        Returns:
            None.
        """
        chars_list: list[str] | None = None
        if self.itos is not None:
            try:
                chars_list = [self.itos[i] for i in range(self.vocab_size)]
            except (KeyError, TypeError):
                chars_list = None

        checkpoint_dir = Path(
            self.config.checkpoint_dir
            if hasattr(self.config, "checkpoint_dir")
            else "models/auto-training"
        )  # pragma: no cover (TrainerConfig always has checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Generate descriptive checkpoint name from dataset
        timestamp = int(time.time())
        soul_name = getattr(self, "soul_name", "assistant")

        # Extract dataset name from path for checkpoint name
        data_path = getattr(self, "data_path", "")
        if data_path:
            # e.g. "/Users/mac/sloughGPT/datasets/python_flask/corpus.jsonl" -> "python_flask"
            # A curriculum mix [(path, ratio), ...] names the checkpoint
            # after its first corpus entry (Path() rejects the list).
            paths = _spec_paths(data_path)
            ds_name = Path(paths[0]).parent.name if paths else soul_name
        else:  # pragma: no cover (trainer always has data_path)
            ds_name = soul_name

        checkpoint_path = checkpoint_dir / f"{ds_name}_{timestamp}"

        # Compute training duration
        start_t = getattr(self, "_training_start_time", None)
        training_duration = round(time.time() - start_t, 1) if start_t else None

        # Enforce MAX_CHECKPOINT_DISK_MB: prune oldest checkpoints if total size exceeds limit
        self._enforce_disk_limit(checkpoint_dir)

        # Save in .soul format with vocab; periodic checkpoints keep optimizer
        # state (accurate resume), final artifact strips momentum buffers.
        self.save(
            str(checkpoint_path),
            stoi=self.stoi,
            itos=self.itos,
            chars=chars_list,
            training_duration=training_duration,
            include_optimizer_state=not is_final,
            avg_quality=self._avg_quality,
            is_final=is_final,
        )
        self._last_checkpoint_path = str(checkpoint_path) + ".soul"
        self._prune_stale_checkpoints(keep_final=is_final)

    def _enforce_disk_limit(self, checkpoint_dir: Path) -> None:
        """Delete oldest checkpoints if total disk usage exceeds MAX_CHECKPOINT_DISK_MB."""
        from .state import MAX_CHECKPOINT_DISK_MB

        # Every stat pass tolerates a vanished file: concurrent savers share
        # this directory, and _prune_stale_checkpoints unlinks stale .soul
        # files between our glob and our stat (FileNotFoundError escaped here
        # and failed test_thread_safety — card 20261105_160000). A file that
        # disappeared mid-scan is already accounted for by whoever removed it.
        try:
            files = sorted(
                checkpoint_dir.glob("*.soul"),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            return
        try:
            total_bytes = sum(f.stat().st_size for f in files)
        except OSError:
            return
        limit_bytes = MAX_CHECKPOINT_DISK_MB * 1024 * 1024
        while total_bytes > limit_bytes and len(files) > 1:
            oldest = files.pop(0)
            try:
                total_bytes -= oldest.stat().st_size
            except OSError:
                continue
            _remove_checkpoint_artifacts(oldest)
            logger.info(
                "Pruned checkpoint %s (disk limit %dMB)", oldest.name, MAX_CHECKPOINT_DISK_MB
            )

    def _prune_stale_checkpoints(self, keep_final: bool = False) -> None:
        """Delete stale ``.soul`` checkpoints so the directory never accumulates files.

        During training only the ``max_checkpoints`` newest files are kept, so a
        crashed run can still be resumed (``--resume-latest`` scans by mtime). On
        the final save all older checkpoints are removed, leaving a single model
        file.

        Args:
            keep_final: If True, keep only the newest checkpoint (the just-written
                final one); otherwise keep the ``max_checkpoints`` newest files.

        Side effects:
            - unlinks stale ``.soul`` files under ``config.checkpoint_dir``
              together with their ``.meta.json``/``.points.json`` sidecars and
              externalized optimizer state (``.optimizer.dat``/``.optimizer.json.gz``)
            - rewires ``_best_model_path`` so it never points at a deleted file
              (on final saves it points at the final checkpoint; otherwise it is
              reset to None when the best checkpoint was pruned by the window)

        Returns:
            None.
        """
        checkpoint_dir = Path(self.config.checkpoint_dir)
        if not checkpoint_dir.is_dir():
            return
        try:
            files = sorted(
                checkpoint_dir.glob("*.soul"),
                key=lambda p: (p.stat().st_mtime, p.name),
                reverse=True,
            )
        except OSError:
            return

        keep_count = 1 if keep_final else max(1, int(getattr(self.config, "max_checkpoints", 5)))
        keep = {str(p) for p in files[:keep_count]}
        for stale in files[keep_count:]:
            # Full file family: .soul + meta/points sidecars + optimizer state
            # (.optimizer.dat / legacy .optimizer.json.gz) — never orphan them.
            _remove_checkpoint_artifacts(stale)

        if keep_final and self._last_checkpoint_path:
            # The just-written final checkpoint is the newest file (kept above);
            # rewire the best reference in case it pointed at a pruned checkpoint.
            self._best_model_path = self._last_checkpoint_path
        elif self._best_model_path and self._best_model_path not in keep:
            self._best_model_path = None

    def save(
        self,
        path: str,
        format: str | None = None,
        stoi=None,
        itos=None,
        chars=None,
        training_duration=None,
        include_optimizer_state: bool = True,
        avg_quality: float | None = None,
        is_final: bool = False,
        compile_slnc: bool | None = None,
    ):
        """Save the model in ``.soul`` format (the only SloNet checkpoint format).

        Args:
            path: Output path, with or without the ``.soul`` extension —
                the extension is appended exactly once (callers pass both
                bare stems and full ``..._trained.soul`` paths).
            format: DEPRECATED and ignored. Retained for backward compatibility;
                ``SloughGPTTrainer.save()`` always writes ``.soul`` regardless of
                this value. Passing a non-None value emits a
                ``DeprecationWarning``.
            stoi: String-to-index vocab map embedded in soul metadata so the
                checkpoint is self-contained for char-level inference.
            itos: Index-to-string vocab map embedded in soul metadata.
            chars: Ordered character list used to rebuild ``itos`` when
                ``itos`` alone is insufficient; derived from ``itos`` when not
                provided.
            training_duration: Training duration in seconds, embedded into
                metadata when provided.
            include_optimizer_state: If True, embed the full optimizer state
                (step, hyperparameters, and per-parameter momentum buffers) so
                a mid-training run resumes exactly. If False, only step and
                hyperparameters are embedded — momentum buffers are dropped,
                keeping the checkpoint small; a resume rebuilds the optimizer
                with fresh             momentum. Pass False for final delivered artifacts
                that only need inference weights.
            compile_slnc: If True (or env ``SLO_COMPILE_SLNC=1`` when None),
                also write a sibling ``.slnc`` via the soul→slnc bridge so the
                checkpoint is servable through the mmap load path without a
                separate compile step.

        Returns:
            None.

        Side effects:
            - Writes ``<path>.soul`` and its ``<path>.soul.meta.json``.
            - Optionally writes ``<path>.slnc`` when compilation is enabled.
        """
        if format is not None:
            warnings.warn(
                f"The `format` parameter is deprecated and ignored — "
                f"SloughGPTTrainer.save() always writes .soul (got {format!r})",
                DeprecationWarning,
                stacklevel=2,
            )

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        from domain.inference import create_soul_profile, save_soul
        from domain.inference._internal.slo_format import PersonalityCore

        # Honest metadata: only claim a loss that was actually observed. A save
        # before any training step has neither a train loss nor an eval loss,
        # so both serialize as null rather than fabricated 0.0 values.
        final_train_loss = self._last_train_loss
        final_val_loss = None if self._best_val_loss == float("inf") else self._best_val_loss

        # Honest metadata: only claim what actually happened. A save before any
        # training step has no observed loss, so epochs serialize as 0 rather
        # than the config's target epoch count. Fully completed epochs come
        # from the absolute step count (global_step // steps_per_epoch), so a
        # mid-epoch stop reports the completed epochs, not the entered count.
        epochs_trained = self._completed_epochs

        # Content-addressed identity (card 20261125_124628): the artifact's
        # version id is a hash of the weights as written, plus a parent pointer
        # to the checkpoint it continued from. Metadata-only — no serving path
        # changes, and checkpoints written before this record still load (the
        # field is simply absent). Adapter saves are separable (merged=False);
        # the reader merges on load, which is deterministic.
        from .model_versions import version_metadata

        _use_lora = bool(getattr(self.config, "use_lora", False))
        version = version_metadata(
            self.model.state_dict() if hasattr(self.model, "state_dict") else {},
            parent=self._parent_version_id or "genesis",
            kind="adapter" if _use_lora else "fine-tune",
            merged=not _use_lora,
        )

        soul = create_soul_profile(
            name=self.soul_name,
            base_model="sloughgpt",
            training_dataset=(
                self.data_path
                if isinstance(self.data_path, str)
                else ", ".join(_spec_paths(self.data_path))
            ),
            epochs_trained=epochs_trained,
            final_train_loss=final_train_loss,
            final_val_loss=final_val_loss,
            personality=PersonalityCore(**self._personality) if self._personality else None,
            lineage="sloughgpt",
            # Passed as the kwarg (not assigned after) so create_soul_profile's
            # integrity_hash — computed from to_dict() at the end of this
            # function — already covers it. Assigning afterwards would leave a
            # window where the profile's own hash disagrees with its fields.
            dataset_signature=self.dataset_signature,
            version_metadata=version,
            tags=["sloughgpt", "trained", "soul"],
        )
        # Why a live source recorded no signature — otherwise "" looks like an
        # oversight rather than the deliberate refusal it is.
        if self.dataset_signature_reason:
            soul.metadata["dataset_signature_reason"] = self.dataset_signature_reason
        soul.metadata["dataset_signature_recipe"] = self.dataset_signature_recipe
        # Bake vocab into soul metadata so checkpoint is self-contained
        _stoi = stoi or self.stoi
        _itos = itos or self.itos
        if _stoi is not None:
            soul.metadata["stoi"] = _stoi
        if _itos is not None:
            soul.metadata["itos"] = _itos
        if chars is not None:
            soul.metadata["chars"] = chars
        elif _itos is not None:
            try:
                soul.metadata["chars"] = [_itos[i] for i in range(len(_stoi))]
            except (KeyError, TypeError):
                pass
        soul.metadata["vocab_size"] = self.vocab_size
        # Persist architecture flags + FFN width so from_soul / soul_to_slnc
        # rebuild the exact trained architecture (RoPE/RMSNorm, not abs/LN).
        _intermediate = None
        try:
            _w1 = self.model.blocks[0].ff.w1.weight
            _intermediate = int(_w1.shape[0])
        except Exception:
            _intermediate = getattr(self.config, "intermediate_size", None)
        # Record the FFN activation the model was actually built with. A gated
        # FFN (w1/w3) is not the same thing as SiLU: this model gates GELU, and
        # silently reloading it as SwiGLU serves a different function than it
        # trained (measured 2.3-logit drift, fluent-wrong text). The weights
        # cannot distinguish the two, so the truth has to be written down.
        try:
            _activation = self.model.blocks[0].ff.act_name
        except Exception:
            _activation = getattr(self.config, "activation", "gelu")
        soul.metadata["config"] = {
            "n_embed": self.config.n_embed,
            "n_layer": self.config.n_layer,
            "n_head": self.config.n_head,
            "block_size": self.config.block_size,
            "vocab_size": self.vocab_size,
            "model_type": "sloughgpt",
            "use_rope": True,
            "norm_type": "rms_norm",
            "activation": _activation,
            "max_seq_len": getattr(self.model, "max_seq_len", 2048),
        }
        if _intermediate:
            soul.metadata["config"]["intermediate_size"] = int(_intermediate)

        # Persist the adapter recipe. The weights are saved in separable form
        # (frozen base + lora_A/lora_B siblings), and folding them back needs
        # alpha — without this, a reader can infer rank from the shapes but not
        # the scale, and has to guess. merged=False records that the tensors on
        # disk are still separable (compile/from_soul merge on read).
        if getattr(self.config, "use_lora", False):
            soul.metadata["lora"] = {
                "rank": int(getattr(self.config, "lora_rank", 8)),
                "alpha": float(getattr(self.config, "lora_alpha", 16)),
                "merged": False,
            }

        if training_duration is not None:
            soul.metadata["training_duration_s"] = training_duration
        if avg_quality is not None:
            soul.metadata["avg_quality"] = avg_quality

        # Embed the tokenizer (e.g. a trained TokenTree) so the .soul is fully
        # self-contained and inference can reproduce BPE-level encoding.
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "to_dict"):
            soul.metadata["tokenizer"] = {
                "type": "token_tree",
                "tree": tokenizer.to_dict(),
            }

        # Embed training state so the .soul is self-contained for resume:
        # hyperparameters ride inline; since phase 2 the momentum buffers
        # leave the header into the fsynced sibling .optimizer.dat (a
        # hash-pinned state_ref, resolved on load via base_dir). Momentum
        # buffers are omitted entirely when include_optimizer_state=False
        # (final artifacts) — they dwarf the weights and are not needed for
        # inference; resume rebuilds a fresh-momentum optimizer from the
        # embedded hyperparameters.
        soul.metadata["training_state"] = _build_training_state_metadata(
            optimizer=getattr(self, "optimizer", None),
            scheduler=getattr(self, "scheduler", None),
            step=getattr(self, "global_step", getattr(self, "_step", 0)),
            epoch=getattr(self, "current_epoch", getattr(self, "_epoch", 0)),
            completed_epochs=getattr(self, "_completed_epochs", 0),
            accumulation_step=getattr(self, "accumulation_step", 0),
            params=list(self.model.parameters()) if hasattr(self.model, "parameters") else None,
            include_optimizer_state=include_optimizer_state,
            initial_lr=self.config.learning_rate,
        )

        # Callers hand over both bare stems ("auto", "<ds>_<ts>") and full
        # paths already carrying the extension ("<stem>_trained.soul" from
        # local_api/legacy/execution/from_feedback). save() owns the
        # extension, so append exactly once — a blind append produced
        # ``qt_trained.soul.soul`` (+ .soul.soul.meta.json), job_cbc6162a.
        output_path = path if path.endswith(".soul") else path + ".soul"
        save_soul(self.model, output_path, soul_profile=soul)

        logger.info("Model saved to %s", output_path, extra={"tag": "TRAIN"})

        # Optional post-train .slnc compile (owned architecture, goal 12).
        # Default follows SLO_COMPILE_SLNC=1 when compile_slnc is None.
        if compile_slnc is None:
            compile_slnc = os.environ.get("SLO_COMPILE_SLNC", "0").strip() in ("1", "true", "yes")
        if compile_slnc:
            try:
                from domain.infrastructure._internal.soul_to_slnc import soul_to_slnc

                slnc_out = path + ".slnc"
                soul_to_slnc(output_path, slnc_out)
                logger.info("Also compiled %s", slnc_out, extra={"tag": "TRAIN"})
            except Exception as e:
                logger.warning("Post-train .slnc compile failed: %s", e, extra={"tag": "TRAIN"})

        # Auto-compress checkpoint into pugqeep Points for efficient inference.
        # Final saves only: periodic checkpoints sit beside a fresh .soul,
        # which is the primary artifact (points.json is merely its fallback),
        # so clustering on every save is pure overhead (pure-Python k-means
        # costs ~18s even for a 21K-param model). Runs in a background daemon
        # thread so run completion is never blocked; safe because points are
        # fallback-only (missing/incomplete points just fall back to .soul).
        # Use wait_for_compression() when the points are actually needed.
        if is_final:
            self._compress_in_background(output_path)

    def _compress_in_background(self, output_path: str) -> None:
        """Compress a final checkpoint without blocking run completion."""

        def _work() -> None:
            try:
                from domain.training._internal.executor import compress_checkpoint

                result = compress_checkpoint(output_path, n_clusters=16)
                if result:
                    logger.info(
                        "Compressed %s: %.1fx ratio (%d points)",
                        output_path,
                        result.get("compression_ratio", 0),
                        result.get("point_count", 0),
                        extra={"tag": "TRAIN"},
                    )
            except Exception as exc:
                logger.debug("Pugqeep compression skipped: %s", exc, extra={"tag": "TRAIN"})

        thread = spawn_loop(_work, name="pugqeep-compress")
        self._compress_thread = thread

    def wait_for_compression(self, timeout: float | None = None) -> bool:
        """Block until background checkpoint compression finishes.

        Returns True when no compression is running (or it completed),
        False on timeout. Points are fallback-only, so callers that don't
        need them can skip waiting entirely.
        """
        thread = getattr(self, "_compress_thread", None)
        if thread is None or not thread.is_alive():
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    @_device_scoped
    def generate(self, prompt: str, max_tokens: int = 200, temperature: float = 0.8) -> str:
        """Generate text."""
        self.model.eval()
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(prompt)
            out = self.model.generate(
                np.array([ids], dtype=np.int64),
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
            out = np.asarray(out)
            return self.tokenizer.decode(out[0].tolist())
        idx = np.array([[self.stoi.get(c, 0) for c in prompt]], dtype=np.int64)
        out = self.model.generate(idx, max_new_tokens=max_tokens, temperature=temperature)
        out = np.asarray(out)

        text = "".join([self.itos.get(int(i), "?") for i in out[0]])
        return text


# =============================================================================
# Entry Point
# =============================================================================


def main():
    """Main entry point for standalone training."""
    import argparse

    _epilog = (
        "checkpoints in --checkpoint-dir are .soul files and include "
        "stoi/itos/chars for char-LM eval. "
        "See docs/policies/CONTRIBUTING.md (Checkpoint vocabulary)."
    )
    parser = argparse.ArgumentParser(
        description="SloughGPT Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_epilog,
    )
    parser.add_argument("--data", default="datasets/shakespeare/input.txt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-embed", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--save-best-only", action="store_true")
    parser.add_argument("--max-checkpoints", type=int, default=5)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from this checkpoint (.soul or .npz)",
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Resume from newest checkpoint in --checkpoint-dir",
    )
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()

    if args.resume and args.resume_latest:
        parser.error("use either --resume PATH or --resume-latest, not both")

    trainer = SloughGPTTrainer(
        data_path=args.data,
        n_embed=args.n_embed,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_size=args.block_size,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        max_steps=args.max_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
        save_best_only=args.save_best_only,
        max_checkpoints=args.max_checkpoints,
        use_lora=args.lora,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_alpha),
    )

    try:
        if args.resume_latest:
            trainer.train(resume=True, resume_path=None)
        elif args.resume:
            trainer.train(resume=True, resume_path=args.resume)
        else:
            trainer.train()
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    logger.info("=== Generated Text ===")
    logger.info("%s", trainer.generate("First"))


if __name__ == "__main__":  # pragma: no cover (entry-point guard)
    main()
