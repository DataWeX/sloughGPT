"""
forward_pass.py — Unified forward pass interface for all transformer engines.

Any model loaded into the NPU must implement ForwardPassable:
  - forward_pass(input_ids) -> ForwardPassResult

Both SloTransformer (numpy) and NativeEngine (C) implement this.
The NPU calls forward_pass() without knowing which backend is running.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(eq=False)
class ForwardPassResult:
    """Result of a single forward pass through any transformer engine."""

    logits: np.ndarray  # (batch, seq_len, vocab_size)
    forward_time_ms: float = 0.0
    model_name: str = ""
    cached_tokens: int = 0  # how many tokens were in KV cache before this call
    engine: str = "unknown"  # "numpy" or "c"

    @property
    def shape(self):
        return list(self.logits.shape)

    def __eq__(self, other: object) -> bool:
        """Value equality, including the ``logits`` array.

        The generated dataclass ``__eq__`` compared fields as a tuple, and a
        tuple comparison short-circuits on *identity* — so two results from
        separate forward passes fell through to ``bool(a.logits == b.logits)``
        and raised ``ValueError: truth value of an array is ambiguous``.
        Comparisons here are explicit: ``np.array_equal`` for the array.
        """
        if not isinstance(other, ForwardPassResult):
            return NotImplemented
        return (
            np.array_equal(self.logits, other.logits)
            and self.forward_time_ms == other.forward_time_ms
            and self.model_name == other.model_name
            and self.cached_tokens == other.cached_tokens
            and self.engine == other.engine
        )

    # Mutable ndarray field: value hashing would be unstable, and the
    # dataclass-generated __eq__ this replaces already made the type
    # unhashable (eq=True, frozen=False).
    __hash__ = None  # type: ignore[assignment]


@runtime_checkable
class ForwardPassable(Protocol):
    """Any transformer that can run a forward pass on token IDs."""

    def forward_pass(self, input_ids: np.ndarray) -> ForwardPassResult:
        """
        Run a forward pass through the model.

        Args:
            input_ids: int64 array of shape (batch, seq_len) containing token IDs

        Returns:
            ForwardPassResult with logits array of shape (batch, seq_len, vocab_size)
        """
        ...


def timed_forward(
    model: ForwardPassable, input_ids: np.ndarray, model_name: str = ""
) -> ForwardPassResult:
    """Run forward_pass() with automatic timing."""
    t0 = time.monotonic()
    result = model.forward_pass(input_ids)
    result.forward_time_ms = (time.monotonic() - t0) * 1000
    result.model_name = model_name
    return result
