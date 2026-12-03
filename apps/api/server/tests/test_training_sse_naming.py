"""A streamed training run's name identifies the run (card 20261203_074748).

The auto-train SSE entry point is the one that produced the identical twins:
``runtime_job["name"] = task_name`` meant every run was called "auto-train", so
N interrupted runs projected N indistinguishable "Training interrupted" cards.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from training.sse_stream import build_training_sse_response


async def test_streamed_run_name_carries_its_task_id(tmp_path):
    tq = MagicMock()
    tq.start = AsyncMock()
    tq.enqueue = AsyncMock(return_value="task_8d90e699a110")
    runtime = MagicMock()

    with (
        patch("domain.infrastructure.task_queue.get_task_queue", return_value=tq),
        patch("training.runtime.get_training_runtime", return_value=runtime),
        patch("domain.infrastructure.cancel_manager.get_cancel_manager", return_value=MagicMock()),
    ):
        await build_training_sse_response(
            MagicMock(),
            {"data_path": "/tmp/x.jsonl"},
            task_name="auto-train",
            task_type="training",
            cm_label="auto-train",
            checkpoints_dir=tmp_path,
        )

    job = runtime.register.call_args.args[1]
    assert job["name"] == "auto-train-8d90e699a110"
    assert job["name"] != "auto-train"
