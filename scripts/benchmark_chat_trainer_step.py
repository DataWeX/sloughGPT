#!/usr/bin/env python3
"""Benchmark the real chat-trainer step (card 20261127_114009).

Measures ms/step THROUGH the production path — ``train_on_text`` with
``log_interval=1`` so the trainer's own ``on_step`` callback fires every
step and wall-deltas between callbacks are the step time. No loop is
re-implemented here: dataset build, forward/backward, optimizer step and
logging are exactly what the distill run pays.

One epoch over a text slice sized to ~--steps steps (slice length is derived
from the args, so the run ends naturally — no control-flow hack), then the
trainer's normal final eval + checkpoint write (tiny at this slice).

Env is read at interpreter start, so run one process per variant::

    ./scripts/python scripts/benchmark_chat_trainer_step.py
    SLO_ACCEL_BACKEND=cpu ./scripts/python scripts/benchmark_chat_trainer_step.py
    SLO_OPENBLAS_NUM_THREADS=4 ./scripts/python scripts/benchmark_chat_trainer_step.py

``SLO_OPENBLAS_NUM_THREADS`` is the honoured BLAS knob: ``resource_manager``
re-applies it when the training stack imports and pins the already-loaded
OpenBLAS through its C API. Plain ``OPENBLAS_NUM_THREADS`` alone is overwritten
at that import (it is still printed in the header for context).

``--thread-matrix`` runs the 1/2/4/8 variants in one command (one subprocess per
variant, since the env is read at import)::

    ./scripts/python scripts/benchmark_chat_trainer_step.py --thread-matrix

Prints the env header it ran under (accel backend, BLAS threads) so variant
lines are self-describing. Exit 0 measured.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_CORPUS = Path("data/distill_corpus/input.txt")
DEFAULT_MATRIX = "1,2,4,8"


def matrix_child_args(argv: list[str], json_path: str) -> list[str]:
    """Build one matrix variant's argv: drop the matrix flags, own the --json.

    Keeps the recursion explicit: a child must never see ``--thread-matrix``,
    or it would spawn the whole matrix again.
    """
    out: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--thread-matrix":
            continue
        if arg in ("--matrix-threads", "--json"):
            skip_next = True
            continue
        if arg.startswith("--matrix-threads=") or arg.startswith("--json="):
            continue
        out.append(arg)
    out.extend(["--json", json_path])
    return out


def run_thread_matrix(args: argparse.Namespace) -> int:
    """Measure the same run under each BLAS thread count, then print a table."""
    threads = tuple(int(x) for x in args.matrix_threads.split(",") if x.strip())
    rows: list[tuple[int, float, float]] = []
    script = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as td:
        for n in threads:
            out = Path(td) / f"threads_{n}.json"
            cmd = [sys.executable, script, *matrix_child_args(sys.argv[1:], str(out))]
            env = dict(os.environ, SLO_OPENBLAS_NUM_THREADS=str(n))
            print(f"--- variant SLO_OPENBLAS_NUM_THREADS={n}", flush=True)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                sys.stderr.write(proc.stderr)
                return proc.returncode
            data = json.loads(out.read_text(encoding="utf-8"))
            rows.append((n, float(data["ms_step_mean"]), float(data["k_tok_s"])))

    baseline = rows[0][1] if rows else float("nan")
    print("\nBLAS thread matrix (same args, one subprocess per variant):")
    print(f"{'threads':>8}  {'ms/step':>10}  {'k tok/s':>9}")
    for n, ms, tps in rows:
        print(f"{n:>8}  {ms:>10.1f}  {tps:>9.1f}  ({ms / baseline:.2f}x vs {rows[0][0]} thread)")

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "matrix": [
                        {"threads": n, "ms_step_mean": ms, "k_tok_s": tps} for n, ms, tps in rows
                    ]
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=40, help="approximate steps to measure")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--embed", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=3, help="leading steps excluded from stats")
    ap.add_argument(
        "--chars",
        type=int,
        default=0,
        help="dataset chars (0 = derive from --steps). Full-size slices reproduce the "
        "real run's working set (get_batch reconverts the whole id list per batch).",
    )
    ap.add_argument("--data", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument(
        "--thread-matrix",
        action="store_true",
        help="run the same measurement under each BLAS thread count (one subprocess per variant)",
    )
    ap.add_argument(
        "--matrix-threads",
        default=DEFAULT_MATRIX,
        help=f"comma-separated thread counts for --thread-matrix (default {DEFAULT_MATRIX})",
    )
    args = ap.parse_args()

    if args.thread_matrix:
        return run_thread_matrix(args)

    # slice length: one sample per train char, batch of `batch` per step
    n_chars = args.chars or (args.steps * args.batch + args.block + 64)
    if args.data.exists():
        text = args.data.read_text(encoding="utf-8")[:n_chars]
        source = str(args.data)
    else:  # content-independent cost — any text of the right size measures the step
        text = ("the quick brown fox jumps over the lazy dog. " * (n_chars // 44 + 1))[:n_chars]
        source = "synthetic"

    from domain.training._internal.chat_trainer import ChatTrainConfig, train_on_text

    class _StepLimit(Exception):
        """Stops the one-epoch run after --steps measured (full-size slices would
        otherwise train the whole 14K-step epoch before returning)."""

    deltas: list[float] = []
    last = [0.0]
    losses: list[float] = []

    def on_step(step, loss, epoch, total_steps=0, **_kw):
        now = time.perf_counter()
        if last[0]:
            deltas.append(now - last[0])
        last[0] = now
        losses.append(float(loss))
        if len(deltas) >= args.steps:
            raise _StepLimit

    meta: dict = {}
    with tempfile.TemporaryDirectory() as td:
        config = ChatTrainConfig(
            n_embed=args.embed,
            n_layer=args.layers,
            n_head=args.heads,
            block_size=args.block,
            dropout=0.0,
            epochs=1,
            lr=args.lr,
            batch_size=args.batch,
            warmup_steps=0,
            eval_interval=10**9,  # mid-run eval is not the step under test
            log_interval=1,  # on_step EVERY step — the measurement tap
            val_split=0.1,
            checkpoint_dir=td,
            soul_name="bench-step",
        )
        t0 = time.perf_counter()
        try:
            model, meta = train_on_text(text, config, on_step=on_step)
        except _StepLimit:
            pass  # bounded run — stats come from the deltas, no trainer meta
        wall = time.perf_counter() - t0

    body = deltas[args.warmup :] or deltas
    mean = statistics.fmean(body) if body else float("nan")
    med = statistics.median(body) if body else float("nan")
    tok_s = (args.batch * args.block / mean) / 1000 if body else float("nan")

    print(
        f"env: SLO_ACCEL_BACKEND={os.environ.get('SLO_ACCEL_BACKEND', 'auto')!r} "
        f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'default')!r} "
        f"threads={threading.active_count()} cpus={os.cpu_count()}"
    )
    print(
        f"cfg: {args.embed}d/{args.layers}L/{args.heads}H block={args.block} "
        f"batch={args.batch} vocab={meta.get('vocab_size', '?')} source={source}"
    )
    print(
        f"steps: {len(deltas)} measured (warmup {min(args.warmup, len(deltas))} excluded)  "
        f"ms/step mean={mean * 1000:.1f} p50={med * 1000:.1f} "
        f"max={max(body, default=0) * 1000:.1f}  {tok_s:.1f}k tok/s"
    )
    if losses:
        final = f"  (final {meta['final_loss']:.4f})" if meta else "  (bounded)"
        print(f"loss: {losses[0]:.4f} -> {losses[-1]:.4f}{final}")
    print(f"wall: {wall:.1f}s total (incl. dataset+final eval+ckpt)")

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "env": {
                        "accel": os.environ.get("SLO_ACCEL_BACKEND", "auto"),
                        "blas": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
                    },
                    "cfg": {
                        "embed": args.embed,
                        "layers": args.layers,
                        "heads": args.heads,
                        "block": args.block,
                        "batch": args.batch,
                        "vocab": meta.get("vocab_size"),
                    },
                    "steps": len(deltas),
                    "ms_step_mean": mean * 1000,
                    "ms_step_p50": med * 1000,
                    "k_tok_s": tok_s,
                    "wall_s": wall,
                    "final_loss": meta.get("final_loss"),
                    "vocab": meta.get("vocab_size"),
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
