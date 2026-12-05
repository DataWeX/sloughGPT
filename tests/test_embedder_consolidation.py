"""Consolidation gate: the embedder rides the shared step + optimizer.

Sibling of the chat-trainer gate in ``tests/test_chat_trainer.py``. The owned
update math (backward → clip → step → zero) lives in one place; a consumer that
re-derives it is the duplication class this gate guards against.

This module is deliberately NOT ``@slow``-marked: the gate is a source check,
and ``tests/core-py/test_slo_embedder.py`` is wholly slow-marked (so a gate
there would never run in the default CI selection).
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EMBEDDER_SRC = REPO / "domain" / "inference" / "_internal" / "slo_embedder.py"


def test_train_embedder_no_longer_owns_the_update_loop():
    """The embedder's training loop must ride the shared optimizer + clip seam.

    Red-first: while ``train_embedder`` builds its own optimizer inline
    (``SloAdam(lr=lr)``) and owns the manual gradient clip, this test is red; it
    turns green once the run rides ``create_optimizer`` / ``clip_gradients``.
    """
    src = EMBEDDER_SRC.read_text()

    assert "SloAdam(lr=lr)" not in src, (
        "train_embedder still owns the optimizer step (SloAdam) — migrate onto the shared optimizer"
    )
    assert "clip_gradients" in src, (
        "train_embedder still owns the gradient clip — migrate onto the shared clip_gradients seam"
    )
