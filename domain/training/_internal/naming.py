"""Run identity — one declaration of how a training run is named.

A run's name must identify the run. Two runs of the same method used to share
the literal name (``"turbo"``, ``"auto-train"``), so the notification dock and
the job list rendered identical twins you could not tell apart — measured
2026-12-03: the live store held 10 coexisting interrupted ``turbo`` rows, every
one of them projecting the same "Training interrupted" card.

    run_label("turbo", "turbo_1787129411")        -> "turbo-1787129411"
    run_label("auto-train", "task_8d90e699a110")  -> "auto-train-8d90e699a110"

The method stays the prefix so existing filters, greps and log colours keep
matching; only the run id is appended. An explicitly requested name always wins
— this is the fallback, not a rename of user-chosen labels.
"""

from __future__ import annotations


def run_label(prefix: str, run_id: str) -> str:
    """``<prefix>-<run id>``, with the id's namespace stripped (``job_``, ``task_``)."""
    tail = run_id.rsplit("_", 1)[-1] if "_" in run_id else run_id
    return f"{prefix}-{tail}" if tail else prefix
