#!/usr/bin/env python3
"""
Train on a real, varied text corpus and generate coherent continuations.

Unlike ``examples/inference.py`` (a fast smoke test on a tiny repeated string),
this trains on real prose and reports objective quality metrics plus samples,
so you can see the model learn distribution rather than memorize one sentence.

Corpus (default): ``data/corpora/alice_wonderland.txt`` — Alice's Adventures in
Wonderland, Project Gutenberg #11, public domain, cleaned of the Gutenberg
header/footer. Swap in any text file with ``--data``.

A from-scratch char transformer needs real steps/scale to produce coherent
prose; at the defaults below (~1500 steps, 128/2) the model generates
recognizably in-distribution Wonderland text. More data/steps or a pretrained
checkpoint improve it further; see the printed metrics.

``--seed`` (default 0) fixes weight init, batch sampling, and sampling, so
printed metrics and samples are reproducible rather than a one-off draw.

Run from the repo root:  python examples/train_real.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Allow running as a plain script (``python examples/train_real.py``) by putting
# the repo root on the path so ``import domain`` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from domain.training._internal.slonet import isolated_rng
from domain.training._internal.train_pipeline import SloughGPTTrainer, TrainerConfig

DEFAULT_CORPUS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "corpora",
    "alice_wonderland.txt",
)

PROMPTS = [
    "Alice was beginning to",
    "the rabbit",
    "Curiouser and curiouser",
]


def perplexity(loss: float) -> float:
    return float(np.exp(loss))


def sample_stats(text: str) -> dict:
    """Cheap degeneracy/diversity signals for a generated sample."""
    if not text:
        return {"length": 0, "unique_char_ratio": 0.0, "max_single_char_run": 0}
    max_run = best = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            best += 1
            max_run = max(max_run, best)
        else:
            best = 1
    return {
        "length": len(text),
        "unique_char_ratio": round(len(set(text)) / len(text), 3),
        "max_single_char_run": max_run,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DEFAULT_CORPUS)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--n-embed", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (default 0)")
    ap.add_argument("--eval-chars", type=int, default=4000)
    ap.add_argument("--out", default=None, help="save path (no extension); appends .soul")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"corpus not found: {args.data}")

    text = open(args.data, encoding="utf-8").read()
    split = int(len(text) * 0.95)
    train_text, val_text = text[:split], text[split:]
    print(
        f"corpus: {args.data} ({len(text):,} chars) | train {len(train_text):,} | val {len(val_text):,}"
    )

    cfg = TrainerConfig(
        vocab_size=0,
        n_embed=args.n_embed,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_size=args.block_size,
        dropout=0.1,
        batch_size=args.batch_size,
        epochs=200,  # budget comfortably covers --steps; max_steps caps the run
        max_steps=args.steps,
        learning_rate=args.lr,
        warmup_steps=100,
        min_lr=1e-5,
        checkpoint_dir="/tmp/sloughgpt_real_checkpoints",
        log_interval=100000,
        eval_interval=100000,
        checkpoint_interval=100000,
    )

    t0 = time.time()
    # Fixed seed => reproducible weight init (private RNG stream via
    # isolated_rng, immune to background threads) and batch sampling (global
    # stream), so printed metrics are a stable baseline rather than a one-off.
    np.random.seed(args.seed)
    with isolated_rng(args.seed):
        trainer = SloughGPTTrainer(data_path=args.data, config=cfg)
        trainer.train()
    dt = time.time() - t0
    print(f"trained {trainer.global_step} steps in {dt:.1f}s")

    model = trainer.model
    model.eval()

    def evaluate(s: str) -> tuple[float, float]:
        ids = np.array([trainer.stoi.get(c, 0) for c in s], dtype=np.int64)
        # Score in block-sized windows: the model's context is block_size, so
        # a single forward over thousands of tokens would exceed it and produce
        # a meaningless loss. Average per-token loss/accuracy across windows.
        block = cfg.block_size
        losses: list[float] = []
        correct = 0
        total = 0
        for start in range(0, len(ids) - block, block):
            chunk = ids[start : start + block + 1]
            logits, loss = model.forward(chunk[:-1][None, :], chunk[1:][None, :])
            losses.append(float(loss.data))
            correct += int((logits.data.argmax(-1).ravel() == chunk[1:]).sum())
            total += block
        if not losses:
            return float("nan"), 0.0
        return float(np.mean(losses)), correct / max(total, 1)

    val_slice = val_text[: args.eval_chars]
    v_loss, v_acc = evaluate(val_slice)
    t_loss, t_acc = evaluate(train_text[-args.eval_chars :])
    print(f"held-out: loss={v_loss:.4f} perplexity={perplexity(v_loss):.2f} acc={v_acc:.3f}")
    print(f"train   : loss={t_loss:.4f} acc={t_acc:.3f}")

    print("\n--- generation (greedy) ---")
    for prompt in PROMPTS:
        out = trainer.generate(prompt, max_tokens=100, temperature=0.0)
        stats = sample_stats(out)
        print(f"\n{prompt!r}\n{out}")
        print(
            f"  [len={stats['length']} unique_char_ratio={stats['unique_char_ratio']} "
            f"max_single_char_run={stats['max_single_char_run']}]"
        )

    print("\n--- generation (sampled T=0.9) ---")
    for prompt in PROMPTS[:2]:
        out = trainer.generate(prompt, max_tokens=100, temperature=0.9, top_p=0.95)
        print(f"\n{prompt!r}\n{out}")

    if args.out:
        trainer.save(args.out)
        print(f"\nsaved: {args.out}.soul")


if __name__ == "__main__":
    main()
