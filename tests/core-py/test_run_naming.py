"""A training run's name identifies the run (card 20261203_074748).

The defect this pins: ``turbo`` and ``auto-train`` jobs were all named after
their *method*, so N interrupted runs of the same method projected N identical
"Training interrupted" cards — in the dock and in the job list. The name is the
only identifier either surface shows.
"""

from __future__ import annotations

import pytest

from domain.training import run_label


@pytest.mark.parametrize(
    "prefix,run_id,expected",
    [
        ("turbo", "turbo_1787129411", "turbo-1787129411"),
        ("auto-train", "task_8d90e699a110", "auto-train-8d90e699a110"),
        ("auto-train-sessions", "task_c48d3d78529a", "auto-train-sessions-c48d3d78529a"),
        ("distill", "recovery_job_d7865fb1", "distill-d7865fb1"),
        ("turbo", "1787129411", "turbo-1787129411"),
    ],
)
def test_name_carries_the_run_id(prefix, run_id, expected):
    assert run_label(prefix, run_id) == expected


def test_method_stays_the_prefix():
    # Existing filters, greps and log colours key off the method name.
    for prefix in ("turbo", "auto-train", "auto-train-sessions"):
        assert run_label(prefix, f"{prefix}_1787129411").startswith(prefix)


def test_two_runs_of_one_method_are_distinguishable():
    # The whole point: this pair used to render as two identical
    # "Training interrupted / turbo" entries.
    first = run_label("turbo", "turbo_1787129411")
    second = run_label("turbo", "turbo_1787129428")
    assert first != second


def test_an_empty_run_id_degrades_to_the_prefix():
    assert run_label("turbo", "") == "turbo"
