#!/usr/bin/env python3
"""
Inference Example — train a tiny model, save it, reload it, and generate text.

Runs on the pure-NumPy SloNet path (no PyTorch required). Demonstrates the
full inference loop:

  train (tiny) -> generate text -> save .soul -> reload -> generate int64 ids -> decode

The token-level contract is exercised explicitly: ``model.generate`` returns
an int64 Tensor of token IDs (``np.asarray``-compatible), which the tokenizer
decodes back to text.

Run from the repo root:  python examples/inference.py
"""

from __future__ import annotations

import os
import sys
import tempfile

# Allow running as a plain script (``python examples/inference.py``) by putting
# the repo root on the path so ``import domain`` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from domain.models import ModelLoader
from domain.training._internal.slonet import Tensor
from domain.training._internal.train_pipeline import SloughGPTTrainer

# Tiny, self-contained corpus so the example is runnable with no data files.
CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "a quick brown fox runs over the lazy dog. "
    "the lazy dog sleeps while the quick brown fox jumps. "
    "a sleepy lazy dog watches the quick brown fox run. "
) * 12


def main() -> None:
    print("=" * 60)
    print("SloughGPT Inference Example (pure NumPy SloNet)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp:
        data_path = os.path.join(tmp, "corpus.txt")
        with open(data_path, "w") as f:
            f.write(CORPUS)

        print("\n[1/4] Training tiny model (demo only, not production)...")
        trainer = SloughGPTTrainer(
            data_path=data_path,
            n_embed=64,
            n_layer=4,
            n_head=4,
            block_size=64,
            batch_size=32,
            # epochs sets the epoch budget; max_steps only caps it. With a small
            # corpus one epoch is a single step, so the budget must be large
            # enough to actually train (the old demo used epochs=1 and trained
            # ~2 steps). 400 epochs at ~1 step/epoch gives 400 steps.
            epochs=400,
            lr=3e-3,
        )
        trainer.train()

        prompt = "the quick"

        print("\n[2/4] Generate text (text-level API)...")
        text = trainer.generate(prompt, max_tokens=40, temperature=0.8)
        print(f"  prompt:    {prompt!r}")
        print(f"  generated: {text!r}")

        print("\n[3/4] Save .soul and reload it...")
        soul_path = os.path.join(tmp, "demo_model")
        trainer.save(soul_path)  # trainer.save appends ".soul"
        soul_path += ".soul"
        loaded = ModelLoader.load(soul_path)
        print(
            f"  loaded: {type(loaded).__name__} "
            f"(vocab={loaded.config()['vocab_size']}, "
            f"n_layer={loaded.config()['n_layer']})"
        )

        print("\n[4/4] Token-level generate from the loaded model (int64 contract)...")
        enc = getattr(trainer, "tokenizer", None)
        if enc is not None:
            ids = np.asarray(enc.encode(prompt), dtype=np.int64).reshape(1, -1)
            decode = lambda toks: enc.decode(list(toks))  # noqa: E731
        else:
            ids = np.array([[trainer.stoi.get(c, 0) for c in prompt]], dtype=np.int64)
            decode = lambda toks: "".join(trainer.itos.get(int(t), "?") for t in toks)  # noqa: E731
        out = loaded.generate(ids, max_new_tokens=40, temperature=0.7, eos_token=None)
        assert isinstance(out, Tensor), f"expected Tensor, got {type(out).__name__}"
        arr = np.asarray(out)
        assert arr.dtype == np.int64, f"expected int64 token ids, got {arr.dtype}"
        assert arr.ndim == 2 and arr.shape[0] == 1
        decoded = decode(arr[0])
        print(
            f"  token ids: Tensor dtype={out.dtype} shape={out.shape}; np.asarray dtype={arr.dtype}"
        )
        print(f"  decoded: {decoded!r}")

    print("\nDone.")


if __name__ == "__main__":
    main()
