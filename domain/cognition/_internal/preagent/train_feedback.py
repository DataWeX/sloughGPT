"""Training feedback — approved Preagent corrections into SloughGPTTrainer.

Writes corrected (user_msg, assistant_msg) pairs to ``data/feedback.jsonl``,
which the existing experience adapter reads via ``load_experience_pairs()``.
``SloughGPTTrainer`` with ``data_path="experience"`` picks them up through
``ExperienceSampler`` — the single training loop, no fourth loop.

Scatter gate (goal 19): this module writes data only. It does not import
``training_handler``, ``train_pipeline``, or ``SloughGPTTrainer``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_FEEDBACK_PATH = Path("data/feedback.jsonl")


def write_corrected_pair(
    user_msg: str,
    corrected_response: str,
    source_op_id: str | None = None,
    rating: int = 5,
    feedback_path: str | Path = DEFAULT_FEEDBACK_PATH,
) -> Path:
    """Append an approved corrected pair to the feedback corpus.

    The pair is written in the feedback record shape that
    ``_load_feedback_pairs`` already reads: ``{"user_message", "corrected_response",
    "rating"}``. A rating of 5 (max) ensures it passes the >= 4 threshold.

    Args:
        user_msg: The user turn that triggered the correction.
        corrected_response: The assistant response that should have been given.
        source_op_id: The Preagent op id that produced this correction.
        rating: Feedback rating (1-5). Must be >= 4 to be picked up.
        feedback_path: Destination JSONL file.

    Returns:
        The path the pair was appended to.
    """
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "user_message": user_msg,
        "corrected_response": corrected_response,
        "rating": rating,
        "source_op_id": source_op_id,
        "ts": datetime.now(timezone.utc).isoformat(),
    }

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return path


def feedback_path_exists(path: str | Path = DEFAULT_FEEDBACK_PATH) -> bool:
    """Check whether the feedback corpus has any pairs."""
    return Path(path).exists()


def count_pairs(path: str | Path = DEFAULT_FEEDBACK_PATH) -> int:
    """Count non-empty lines in the feedback corpus."""
    p = Path(path)
    if not p.exists():
        return 0
    count = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count
