"""Integration test for ``examples/train_real.py``.

The example trains on a real corpus and reports held-out loss/perplexity plus
generation samples. Quality thresholds need thousands of steps (a from-scratch
char model needs ~1500+ steps on ~140k chars to leave the degenerate phase),
so this test asserts the *contract*: it runs, reports held-out metrics, and
prints generations -- not that the output is coherent.

A smoke budget (40 steps, tiny model) keeps this in a couple of seconds.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "train_real.py"
CORPUS = REPO_ROOT / "data" / "corpora" / "alice_wonderland.txt"


def _run(*extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--steps",
            "40",
            "--n-embed",
            "32",
            "--n-layer",
            "1",
            "--n-head",
            "2",
            "--batch-size",
            "8",
            "--eval-chars",
            "300",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_example_runs_and_reports_metrics_and_generation():
    proc = _run()
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout
    assert "held-out: loss=" in out and "perplexity=" in out, out[-2000:]
    assert "train   : loss=" in out, out[-2000:]
    assert "generation (greedy)" in out, out[-2000:]
    assert "generation (sampled T=0.9)" in out, out[-2000:]
    # Every configured prompt produced non-empty output.
    for prompt in ("'Alice was beginning to'", "'the rabbit'", "'Curiouser and curiouser'"):
        assert prompt in out, out[-2000:]
    assert "saved" not in out  # no --out given: must not silently write checkpoints


def test_example_is_reproducible_with_seed():
    first = _run()
    second = _run()
    assert first.returncode == 0, first.stderr[-2000:]
    assert second.returncode == 0, second.stderr[-2000:]

    def held_out(proc):
        return [ln for ln in proc.stdout.splitlines() if ln.startswith("held-out:")]

    assert held_out(first), "expected a held-out metric line"
    assert held_out(first) == held_out(second)


def test_example_missing_corpus_exits_nonzero():
    proc = _run("--data", "/nonexistent/no-such-corpus.txt")
    assert proc.returncode != 0
    assert "corpus not found" in proc.stderr or "corpus not found" in proc.stdout


def test_example_writes_checkpoint_with_out_flag(tmp_path):
    out = tmp_path / "ckpt"
    proc = _run("--steps", "10", "--out", str(out))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (tmp_path / "ckpt.soul").exists()
