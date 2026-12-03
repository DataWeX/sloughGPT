"""Content-addressed model versions — weight identity + parent pointers.

Card ``20261125_124628``. The ``.soul`` header already carries
``dataset_signature`` (the content hash of the tokens a run trained on) and a
free-text ``lineage``; neither identifies the *weights* that were produced.
Two runs of the same recipe on the same corpus can differ, and two different
recipes can converge on byte-identical weights. A version id has to be a hash
of the artifact itself.

This module is the leaf that computes that id — the same role
``trace.fingerprint_array`` plays for datasets, and it follows the same two
rules: the recipe is declared once (``blake2b256/weights/v1``) and the bytes
are streamed through the hash instead of materialised as one ``tobytes()``
copy.

What is hashed, and what is deliberately not:

* every ``numpy.ndarray`` (or torch tensor) entry, ordered by name, with its
  dtype and shape folded into the digest — so a different dtype, a different
  shape, or a renamed key cannot collide with the original;
* **not** non-array entries. ``SloughGPTModel.state_dict()`` includes its
  ``config`` dict as a non-array value; architecture that matters to the
  weights already shows up in their shapes, and hashing a config would make
  identity depend on cosmetic fields (dropout, learning rate, log interval).

The id identifies the artifact **as written**. An adapter save is separable
(``merged=False``), so its id covers the frozen base + ``lora_A``/``lora_B``
siblings, not the merged model a reader builds — that merge is deterministic,
so the mapping stays one-to-one and the metadata records ``merged`` alongside
it.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

#: Versioned hashing recipe. Bumping it invalidates every prior id on purpose:
#: an id must always mean "this exact function over these exact bytes".
WEIGHTS_RECIPE = "blake2b256/weights/v1"

#: Bytes fed to blake2b per ``update``. Bounds extra memory to one block
#: regardless of tensor size — a 2.5 GB state dict must not allocate another
#: 2.5 GB just to be identified (the load-peak lesson from 20261202_141322).
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def _as_array(value: Any) -> np.ndarray | None:
    """Return ``value`` as a numpy array, or ``None`` when it is not weights.

    Covers numpy arrays (SloNet, SloughGPTModel) and torch tensors
    (``save_soul`` accepts "any object with ``state_dict()``"), without
    importing torch — the loaders must stay runnable without it.
    """
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().numpy()
    return None


def _update_array(digest: Any, name: str, array: np.ndarray) -> None:
    """Fold one named array into ``digest`` (name, dtype, shape, bytes)."""
    digest.update(b"name\0")
    digest.update(name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(f"dtype={array.dtype};shape={tuple(int(d) for d in array.shape)}\0".encode())
    # ``ascontiguousarray`` returns the same object when already C-contiguous,
    # so the common path is zero-copy; the reshape only normalises 0-d arrays.
    flat = np.ascontiguousarray(array).reshape(-1)
    view = memoryview(flat).cast("B")
    for start in range(0, len(view), _HASH_CHUNK_BYTES):
        digest.update(view[start : start + _HASH_CHUNK_BYTES])


def state_dict_version(state_dict: dict[str, Any]) -> str:
    """Content hash of a state dict — the model version id (64 hex chars).

    Order-independent (keys are sorted), layout-normalised (non-contiguous
    inputs are copied before hashing), and streamed (peak extra memory is one
    :data:`_HASH_CHUNK_BYTES` block). Non-array entries are skipped — see the
    module docstring.
    """
    digest = hashlib.blake2b(digest_size=32)
    digest.update(WEIGHTS_RECIPE.encode("utf-8") + b"\0")
    for name in sorted(state_dict):
        array = _as_array(state_dict[name])
        if array is not None:
            _update_array(digest, name, array)
    return digest.hexdigest()


def version_metadata(
    state_dict: dict[str, Any],
    *,
    parent: str | None = None,
    kind: str = "fine-tune",
    merged: bool = True,
) -> dict[str, Any]:
    """Build the ``metadata["version"]`` record stamped into a ``.soul``.

    Args:
        state_dict: The weights as saved (``model.state_dict()``).
        parent: Version id this artifact descends from, ``"genesis"`` for a
            run with no checkpoint input, or ``None`` for caller-decided.
        kind: ``"fine-tune"`` (weights moved), ``"adapter"`` (separable LoRA
            siblings), or ``"merge"`` (a promotion event, e.g. merge-back).
        merged: Whether the tensors written are the merged model or the
            separable form a reader merges on load.
    """
    record: dict[str, Any] = {
        "id": state_dict_version(state_dict),
        "recipe": WEIGHTS_RECIPE,
        "kind": kind,
        "merged": bool(merged),
    }
    if parent is not None:
        record["parent"] = parent
    return record
