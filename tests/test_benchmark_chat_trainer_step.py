"""Contract gate for the chat-step benchmark's thread-matrix self-exec.

The BLAS matrix is one subprocess per variant (OpenBLAS reads the env at import
and the training stack re-pins it). A child must never see ``--thread-matrix``
— that would recurse — and it must own its ``--json`` path instead of doubling
the parent's.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_chat_trainer_step.py"
_spec = importlib.util.spec_from_file_location("benchmark_chat_trainer_step", _SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_child_args_drop_the_matrix_flags():
    argv = [
        "--steps",
        "20",
        "--thread-matrix",
        "--matrix-threads",
        "1,2",
        "--json",
        "old.json",
    ]
    child = _mod.matrix_child_args(argv, "/tmp/new.json")
    assert "--thread-matrix" not in child
    assert "--matrix-threads" not in child
    assert "1,2" not in child
    assert "old.json" not in child
    assert child[-2:] == ["--json", "/tmp/new.json"]
    assert "20" in child


def test_child_args_keep_measurement_flags_and_handle_equals_forms():
    argv = ["--steps=5", "--matrix-threads=1,8", "--json=/tmp/x.json", "--chars", "1000"]
    child = _mod.matrix_child_args(argv, "/tmp/y.json")
    assert child == ["--steps=5", "--chars", "1000", "--json", "/tmp/y.json"]
