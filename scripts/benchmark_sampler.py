"""Sampler benchmark — nucleus filtering and the per-token draw (card 20261204_145200).

Answers ONE question with numbers: what does one decode step's *sampling* cost,
before and after the full-vocabulary ranking was removed? The transformer
forward pass is measured elsewhere (`benchmark_slonet.py`, `benchmark_decode_slope.py`);
this isolates the piece that runs once per generated token at V=50k.

Two operations are timed against the implementations they replaced:

* ``_apply_top_p``  — old: ``np.argsort`` over the vocabulary (a full 50k
  permutation). New: a value-only ``np.sort`` plus a threshold mask.
* ``SloTransformer._sample_token`` — old: full argsort + ``np.random.choice(p=...)``.
  New: the same mask plus an inverse-CDF draw.

The legacy bodies are reproduced here as the baseline, exactly as the tests do
for ``_apply_top_p``; they are a measuring stick, not a second implementation.

Distributions are chosen to bracket real decode logits, because the shape
decides the answer:

* ``peaked-lm``   — Zipf(1.5) tail: a realistic trained-LM shape, nucleus ~60 tokens.
* ``spike``       — one dominant logit plus a tied floor: the tie-heavy case that
  makes ``np.argpartition`` degenerate to 2-5 ms, so partial selection was rejected.
* ``broad``       — N(0, 1.5) logits: nucleus ~21k tokens (most of the vocabulary).
* ``near-uniform`` — N(0, 0.05) logits: nucleus ~45k tokens; top-p barely truncates.

Usage:
    ./scripts/python scripts/benchmark_sampler.py
    ./scripts/python scripts/benchmark_sampler.py --vocab 32000 --reps 500
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
import time

# Before numpy: OpenBLAS reads these once at library load.
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ.get("SLO_OPENBLAS_NUM_THREADS", "1"))
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("SLO_OMP_NUM_THREADS", "1"))

import numpy as np

from domain.training._internal.slonet import SloTransformer, _apply_top_p

# ── legacy baselines (the code these replaced) ──────────────────────────────


def legacy_apply_top_p(logits: np.ndarray, p: float) -> np.ndarray:
    """Full-vocabulary argsort + masked logits, as `_apply_top_p` used to be."""
    if p <= 0.0 or p >= 1.0:
        return logits
    sorted_idx = np.argsort(-logits, axis=-1)
    sorted_logits = np.take_along_axis(logits, sorted_idx, axis=-1)
    probs = np.exp(sorted_logits - sorted_logits.max(axis=-1, keepdims=True))
    probs = probs / (probs.sum(axis=-1, keepdims=True) + 1e-10)
    cumsum = np.cumsum(probs, axis=-1)
    remove = cumsum > p
    remove[:, 1:] = remove[:, :-1]
    remove[:, 0] = False
    for b in range(logits.shape[0]):
        logits[b, sorted_idx[b, remove[b]]] = -1e9
    return logits


def legacy_sample_token(model, logits, temperature, top_k, top_p, penalty, generated):
    """Full-vocabulary argsort + ``np.random.choice``, as `_sample_token` used to be."""
    if logits.ndim > 1:
        logits = logits[0]
    if penalty != 1.0:
        for t in generated:
            if logits[t] > 0:
                logits[t] /= penalty
            else:
                logits[t] *= penalty
    if temperature < 1e-6:
        return int(np.argmax(logits))
    logits = logits / max(temperature, 1e-8)
    if top_k is not None and top_k > 0:
        top_k = min(top_k, len(logits))
        indices = np.argpartition(logits, -top_k)[-top_k:]
        logits_full = np.full_like(logits, -np.inf)
        logits_full[indices] = logits[indices]
        logits = logits_full
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_idx = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_idx]
        cumsum = np.cumsum(np.exp(sorted_logits - sorted_logits.max()))
        cutoff = cumsum > top_p * cumsum[-1]
        cutoff[0] = False
        sorted_logits[cutoff] = -np.inf
        logits = np.full_like(logits, -np.inf)
        logits[sorted_idx] = sorted_logits
    peak = logits.max()
    if not np.isfinite(peak):
        return int(np.argmax(np.where(np.isnan(logits), -np.inf, logits)))
    probs = np.exp(logits - peak)
    return int(np.random.choice(len(probs), p=probs / probs.sum()))


# ── distributions ──────────────────────────────────────────────────────────


def distributions(vocab: int, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rank = np.arange(1, vocab + 1, dtype=np.float64)
    zipf = (-1.5 * np.log(rank)).astype(np.float32)
    spike = np.full(vocab, -12.0, dtype=np.float32)
    spike[vocab // 7] = 0.0
    return {
        "peaked-lm (zipf 1.5)": zipf,
        "spike (1 hot + tied floor)": spike,
        "broad (N(0,1.5))": (rng.normal(size=vocab) * 1.5).astype(np.float32),
        "near-uniform (N(0,.05))": (rng.normal(size=vocab) * 0.05).astype(np.float32),
    }


def nucleus_size(probs: np.ndarray, p: float) -> int:
    ranked = np.sort(probs)[::-1]
    cumsum = np.cumsum(ranked)
    return int(np.searchsorted(cumsum, p * probs.sum(), side="right")) + 1


# ── timing ─────────────────────────────────────────────────────────────────


def best_of(fn, reps: int, rounds: int = 5) -> float:
    """Microseconds per call, best round (the least-noisy estimator)."""
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        best = min(best, (time.perf_counter() - t0) / reps)
    return best * 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=50_257)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    model = SloTransformer.__new__(SloTransformer)  # _sample_token only touches the logits
    cases = distributions(args.vocab)

    print(
        f"vocab={args.vocab}  top_p={args.top_p}  reps={args.reps}  (us per token, lower is better)"
    )
    print()
    print(
        f"{'distribution':28s} {'nucleus':>8s} {'op':16s} {'legacy':>9s} {'new':>9s} {'speedup':>8s}"
    )
    print("-" * 84)

    worst = float("inf")
    for name, logits in cases.items():
        probs = np.exp(logits - logits.max())
        size = nucleus_size(probs, args.top_p)
        row = np.expand_dims(logits.copy(), 0)
        drawn = {logits[0]}

        old_p = best_of(lambda: legacy_apply_top_p(row.copy(), args.top_p), args.reps)
        new_p = best_of(lambda: _apply_top_p(row.copy(), args.top_p), args.reps)
        old_s = best_of(
            lambda: legacy_sample_token(model, logits.copy(), 1.0, None, args.top_p, 1.0, drawn),
            args.reps,
        )
        new_s = best_of(
            lambda: model._sample_token(logits.copy(), 1.0, None, args.top_p, 1.0, drawn),
            args.reps,
        )

        for op, old, new in (("_apply_top_p", old_p, new_p), ("_sample_token", old_s, new_s)):
            speedup = old / new
            worst = min(worst, speedup)
            print(f"{name:28s} {size:8d} {op:16s} {old:8.0f}u {new:8.0f}u {speedup:7.2f}x")

    print("-" * 84)
    print(f"worst case across all distributions: {worst:.2f}x")
    if worst < 1.0:
        print("REGRESSION: at least one case is slower than the code it replaced")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
