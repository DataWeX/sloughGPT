#!/usr/bin/env python
"""Same-family distill run — card 20261127_114009.

The design correction to card 20261126_105302 (run 1 paired a SloTransformer
teacher with an LSTM-family student — dissimilar bases, needing projection).
This run implements the user's ruling: the student IS a SloTransformer,
initialized FROM the teacher's weights, the teacher is frozen scaffolding,
and what remains is one model. Text is not the medium — the signal is
logit-level, same-form.

Phase A — train an in-domain teacher on the distill_corpus TRAIN split via
          chat_trainer.train_on_text (raw text — no User:/Assistant: template).
Phase B — student = same config (build_chat_model), init = teacher + noise;
          print the init KL(teacher||student) (the zero-delta check:
          exact copy = 0 = dead loss, benchmark_logit_distill.py section 2).
Phase C — DistillationTrainer (frozen teacher; alpha*CE + beta*KL) on train.
Phase D — CE / perplexity on the held-out slice for student AND teacher.

In-process (same process → function call), no server, no downloads, seeds 42.
Encode / windowing / eval / distill-epoch helpers are imported from run 1's
``distill_corpus_eval`` — same data path, no duplication.

Usage:
    ./scripts/python scripts/distill_same_family.py [--teacher-epochs 2] ...
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

# Run 1's helpers — encode/window/eval/train, the exact distill.py data path.
from distill_corpus_eval import encode, eval_ce, make_blocks, train

from domain.training import DistillationConfig, DistillationTrainer
from domain.training._internal.chat_trainer import (
    ChatTrainConfig,
    build_chat_model,
    train_on_text,
)
from domain.training._internal.distill_corpus_adapter import _render
from domain.training._internal.distillation import DistillationLoss
from domain.training._internal.slonet import Tensor, no_grad

DEFAULT_DATA = "data/distill_corpus"


def forward_logits(model: object, bx: np.ndarray) -> Tensor:
    """One forward pass → logits Tensor (eval_ce's pattern, exposed for KL)."""
    out = model(bx)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    if not isinstance(logits, Tensor):
        logits = Tensor(np.asarray(logits, dtype=np.float32))
    return logits


def copy_with_noise(dst: object, src: object, scale: float, rng) -> None:
    """dst := src (+ noise). scale=0 is an exact copy — the zero-delta trap.

    Architecture identity is asserted, not assumed: a shape drift would
    otherwise silently truncate the zip and leave part of the student at
    random init (benchmark_logit_distill.py's copy_with_noise, plus guards).
    """
    dp, sp = list(dst.parameters()), list(src.parameters())
    assert len(dp) == len(sp), f"param count drift: {len(dp)} vs {len(sp)}"
    for p_d, p_s in zip(dp, sp):
        assert p_d.data.shape == p_s.data.shape, (
            f"shape drift: {p_d.data.shape} vs {p_s.data.shape}"
        )
        noise = rng.normal(0.0, scale, p_s.data.shape).astype(p_s.data.dtype)
        p_d.data[...] = p_s.data + noise


def init_kl_signal(
    teacher: object, student: object, xs: np.ndarray, *, temp: float, batch: int, n: int = 4
) -> float:
    """Mean KL(teacher || student) over the first batches — must be > 0.

    Exact-copy init gives exactly 0 (no gradient anywhere); the 1% noise is
    what lets the phase-C loss move the student.
    """
    loss_fn = DistillationLoss(DistillationConfig(temperature=temp, alpha=0.0, beta=1.0))
    total, count = 0.0, 0
    with no_grad():
        for start in range(0, min(len(xs), batch * n), batch):
            bx = xs[start : start + batch]
            _, losses = loss_fn(
                forward_logits(student, bx), forward_logits(teacher, bx), labels=None
            )
            total += float(losses.get("soft_loss", 0.0))
            count += 1
    return total / max(count, 1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", default=DEFAULT_DATA, help="dataset dir (input.txt + heldout.jsonl)")
    ap.add_argument("--teacher-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2, help="distill epochs")
    ap.add_argument("--batch", type=int, default=16, help="distill batch")
    ap.add_argument("--teacher-batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--embed", type=int, default=64, help="n_embed (teacher AND student)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4, help="teacher LR (chat trainer default)")
    ap.add_argument("--noise", type=float, default=0.01, help="student init noise scale")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5, help="CE weight")
    ap.add_argument("--beta", type=float, default=0.5, help="KL weight")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    args = ap.parse_args()

    t0 = time.time()
    np.random.seed(args.seed)  # distill.py seeds both RNGs at job start

    # ── corpus (run 1's exact load path) ───────────────────────────────
    data_dir = Path(args.data)
    train_text = (data_dir / "input.txt").read_text(encoding="utf-8")
    held_records = [
        json.loads(line)
        for line in (data_dir / "heldout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    held_text = "\n".join(_render(r.get("messages", [])) for r in held_records)
    print(
        f"data: {data_dir} (train {len(train_text):,} chars / heldout {len(held_records)} records)",
        flush=True,
    )

    # ── phase A: in-domain teacher, raw text ───────────────────────────
    config = ChatTrainConfig(
        n_embed=args.embed,
        n_layer=args.layers,
        n_head=args.heads,
        block_size=args.block,
        dropout=0.0,
        epochs=args.teacher_epochs,
        lr=args.lr,
        batch_size=args.teacher_batch,
        warmup_steps=0,
        eval_interval=14000,  # diagnostics only (checkpoint gates on epoch loss); each eval ≈ 5 min
        log_interval=2000,
        val_split=0.1,
        checkpoint_dir=args.checkpoint_dir,
        soul_name="distill-family-teacher",
    )
    progress: list[tuple[int, float]] = []

    def on_step(step, loss, epoch, total_steps=0, **_kw):
        progress.append((step, float(loss)))
        print(f"  teacher step {step}/{total_steps} epoch={epoch} loss={loss:.4f}", flush=True)

    print(
        f"phase A: teacher = SloTransformer {args.embed}d/{args.layers}L/{args.heads}H, "
        f"{args.teacher_epochs} epochs, batch {args.teacher_batch} (raw text, no template)",
        flush=True,
    )
    t_phase = time.time()
    teacher, t_meta = train_on_text(train_text, config, on_step=on_step)
    wall_a = time.time() - t_phase
    stoi = t_meta["stoi"]
    vocab_size = t_meta["vocab_size"]
    curve = f"{progress[0][1]:.4f} -> {progress[-1][1]:.4f}" if progress else "n/a"
    print(
        f"phase A done ({wall_a:.1f}s): final_loss={t_meta['final_loss']:.4f}, "
        f"teacher curve {curve}, checkpoint={t_meta['checkpoint']} (vocab {vocab_size})",
        flush=True,
    )

    # ── blocks (run 1's exact windowing, teacher's vocab) ──────────────
    train_ids, train_dropped = encode(train_text, stoi)
    held_ids, held_dropped = encode(held_text, stoi)
    train_x, train_y = make_blocks(train_ids, args.block)
    held_x, held_y = make_blocks(held_ids, args.block)
    print(
        f"train: {len(train_text):,} chars -> {len(train_ids):,} ids "
        f"({train_dropped:,} outside vocab), {len(train_x):,} blocks",
        flush=True,
    )
    print(
        f"heldout: {len(held_text):,} chars -> {len(held_ids):,} ids "
        f"({held_dropped:,} outside vocab), {len(held_x):,} blocks "
        f"({len(held_records)} records)",
        flush=True,
    )
    if len(train_x) == 0 or len(held_x) == 0:
        raise SystemExit("no blocks — not enough data")

    # Teacher reference BEFORE any student exists (frozen teacher never moves).
    t_train = eval_ce(teacher, train_x, train_y)
    t_held = eval_ce(teacher, held_x, held_y)
    print(
        f"teacher CE: train {t_train:.4f} nats (ppl {math.exp(t_train):.2f}), "
        f"heldout {t_held:.4f} nats (ppl {math.exp(t_held):.2f})",
        flush=True,
    )

    # ── phase B: student = teacher + noise (same config → same arch) ───
    student = build_chat_model(config, vocab_size)
    copy_with_noise(student, teacher, args.noise, np.random.default_rng(args.seed))
    kl0 = init_kl_signal(teacher, student, train_x, temp=args.temperature, batch=args.batch)
    print(
        f"phase B: student = same config, init = teacher + {args.noise} noise; "
        f"init KL soft = {kl0:.6f} ({'signal OK' if kl0 > 0 else 'DEAD — zero delta!'})",
        flush=True,
    )
    if not kl0 > 0:
        raise SystemExit("init KL is zero — the student would never move")

    # ── phase C: distill (frozen teacher; DistillationTrainer freezes it) ──
    trainer = DistillationTrainer(
        teacher,
        student,
        DistillationConfig(temperature=args.temperature, alpha=args.alpha, beta=args.beta),
    )
    print(
        f"phase C: distill epochs={args.epochs}, batch={args.batch} "
        f"(alpha={args.alpha} CE + beta={args.beta} KL, frozen teacher, trainer's lr)",
        flush=True,
    )
    t_phase = time.time()
    epoch_avgs = train(
        trainer, train_x, train_y, epochs=args.epochs, batch=args.batch, seed=args.seed
    )
    wall_c = time.time() - t_phase
    print(f"phase C done ({wall_c:.1f}s)", flush=True)

    # ── phase D: eval ──────────────────────────────────────────────────
    print("evaluating...", flush=True)
    s_train = eval_ce(student, train_x, train_y)
    s_held = eval_ce(student, held_x, held_y)
    uniform = math.log(vocab_size)

    print()
    print("== RESULT ==")
    print(f"  teacher train curve    : {curve}")
    print(f"  distill loss curve     : {' -> '.join(f'{v:.4f}' for v in epoch_avgs)}")
    print(f"  init KL signal         : {kl0:.6f}")
    print(f"  student CE train       : {s_train:.4f} nats  (ppl {math.exp(s_train):.2f})")
    print(f"  student CE heldout     : {s_held:.4f} nats  (ppl {math.exp(s_held):.2f})")
    print(f"  teacher CE train       : {t_train:.4f} nats  (ppl {math.exp(t_train):.2f})")
    print(f"  teacher CE heldout     : {t_held:.4f} nats  (ppl {math.exp(t_held):.2f})")
    print(f"  uniform-{vocab_size:<4} baseline   : {uniform:.4f} nats  (ppl {vocab_size})")
    print(
        f"  student vs teacher     : heldout ppl {math.exp(s_held):.2f} "
        f"vs {math.exp(t_held):.2f} (delta {math.exp(t_held) - math.exp(s_held):+.2f})"
    )
    print(f"  wall                   : {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
