"""
Lazy-guard autoload benchmark (card 20261101_144013, scope B).

Measures the two halves of the boot model-load path on the real ``.slnc``:

* **header-only construction** — ``SloNetChatProvider.lazy_from_slnc``: config +
  tensor table only, no weight pages faulted in. This is what readiness now
  waits for.
* **materialisation** — ``materialize_model()``: the full 2.5 GB read, moved off
  the readiness path onto a background thread 15 s later.

Each case runs in its **own child process** because peak RSS (``VmHWM``) is a
per-process high-water mark and the second load in a process inherits the first
one's page cache — comparing them in one process would measure the cache, not
the code.

Phase attribution (card 20261129_090037)
---------------------------------------
``VmHWM`` says how high the whole load went, never *which phase* paid for it,
and a single whole-load gate therefore cannot tell "the float32 staging came
back" from "the quantize pass is copying one tensor at a time". A 10 ms RSS
sampler plus one marker at the ``DirectWeightLoader.load`` return splits the
eager load into two attributed phases:

* **weights** — mmap read → float32 parameter buffers, up to the loader
  returning. Gated at ``--max-weights-peak-ratio`` (1.05× artifact): this is the
  phase the "drop the float32 staging" work is about, and the old fallback
  (``get_weights_dict_parallel`` dequantising the whole artifact before the
  plan) shows up here as ~2.9×. Measured 2489 MB on the 2521 MB Qwen2.5-0.5B
  artifact = 0.99×.
* **post-load** — quantization, region release, ``malloc_trim``, tokenizer, KV
  manager. Reported, not gated on its own, because its two movements oppose
  each other: the retained delta is *negative* (``free_quantized_originals``
  drops each float32 weight once its int8 copy exists, ~1.3 GB) while the peak
  rises by whatever the quantize pass holds on top of the weight. That rise was
  ~470 MB (the 544 MB embedding copied whole and then quantized with
  whole-matrix temporaries, measured at 9.25× the tensor) until card
  `20261202_141322` chunked the pass: measured 2026-12-03 on a cache-less
  artifact, post-load peak +114 MB and whole-load peak 1.04× artifact, against
  2.71× before. Both are printed; the whole-process peak gate
  (``--max-peak-ratio``, 1.10×) is what bounds them, and a return of the old
  staging shows up in the weights phase first. The gate was 1.35× until the
  chunked pass landed (measured 1.04× cache-less, 1.02× cached); 1.10× locks
  that in with room for writeback and allocator noise, where 1.05× would flake
  on a cold page cache.

``first_token_ms`` is measured after the load and reported, not gated: it is the
number a load-time warm-up would buy, and on this box it swings between runs
(0.7-2.7 s), so it is evidence, not a threshold.

Note on the LM-head transpose cache (``_get_weight_T_contig``): it duplicates
the head's float32 matrix (544 MB) only when quantization is *off* — the
production flags quantize the head and ``free_quantized_originals`` replaces its
float32 data with a one-element placeholder, so the warm-up has nothing to copy.
A load measured without ``quantize=True`` therefore shows ~0.5 GB that
production never pays; this benchmark always uses the production flags.

The remaining gates are ratios that hold regardless of machine: header-only
construction has to be far cheaper than an eager load (default 5×), and
materialisation has to land within 1.5× of the eager load that does the same
work (it is the same call).

Usage:
    ./scripts/python scripts/benchmark_lazy_autoload.py
    ./scripts/python scripts/benchmark_lazy_autoload.py --json out.json
    ./scripts/python scripts/benchmark_lazy_autoload.py --model Qwen/Qwen2.5-0.5B-Instruct
Exit code is non-zero when a gate fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (
    str(_REPO),
    str(_REPO / "packages" / "downcraft"),
    str(_REPO / "packages" / "core-py"),
    str(_REPO / "packages" / "mogdb" / "src"),
    str(_REPO / "apps" / "api" / "server"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _peak_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


class _RssSampler:
    """10 ms RSS sampler with phase marks.

    ``VmHWM`` cannot attribute a peak to a phase, so the peak is sampled and
    cut at the boundaries the caller marks. ``mark`` also appends its own
    reading, so a boundary is never inferred from a neighbouring tick.
    """

    __slots__ = ("_interval", "_samples", "_stop", "_thread")

    def __init__(self, interval_s: float = 0.01) -> None:
        self._interval = interval_s
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._samples.append((time.perf_counter(), _rss_mb()))
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def mark(self) -> tuple[float, float]:
        """Record a boundary; returns ``(timestamp, rss_mb)``."""
        stamp = time.perf_counter()
        rss = _rss_mb()
        self._samples.append((stamp, rss))
        return stamp, rss

    def peak_until(self, stamp: float) -> float:
        """Highest RSS sampled at or before *stamp* (0.0 when there is none)."""
        values = [rss for ts, rss in list(self._samples) if ts <= stamp]
        return max(values) if values else 0.0


@contextmanager
def _weights_marker(sampler: _RssSampler):
    """Mark the "weights are in, extras are not" boundary of a load.

    The provider exposes no such seam, so the marker wraps
    ``DirectWeightLoader.load`` — the one call that separates the mmap read
    from everything the provider does afterwards. The class attribute is
    restored on exit, so a failing load cannot leak the patch.
    """
    from domain.infrastructure._internal import weight_loader

    original = weight_loader.DirectWeightLoader.load
    marks: list[tuple[float, float]] = []

    def _marked(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        marks.append(sampler.mark())
        return result

    weight_loader.DirectWeightLoader.load = _marked
    try:
        yield marks
    finally:
        weight_loader.DirectWeightLoader.load = original


def _first_token_ms(provider) -> float:
    """Time a one-token generation on the loaded provider.

    This is the latency a load-time warm-up would buy, so it is reported next
    to the post-load memory that any such warm-up costs. Reported, never gated:
    it swings between runs on a shared box. Mirrors
    ``benchmark_owned_path._first_token_ms``.
    """
    started = time.perf_counter()
    try:
        provider.generate("Hi", max_new_tokens=1, temperature=0.0)
    except Exception:
        pass
    return round((time.perf_counter() - started) * 1000.0, 1)


def _provider_kwargs(model_id: str) -> dict:
    """Production flags, identical to ``startup._try_lazy_guard_autoload``."""
    return {
        "model_id": model_id,
        "quantize": True,
        "quant_bits": 8,
        "quant_mode": "symmetric",
        "free_quantized_originals": True,
    }


def _case_eager(model_id: str) -> dict:
    from domain.inference._internal.slonet_provider import SloNetChatProvider
    from domain.infrastructure.model_resolver import get_model_dir

    slnc = str(get_model_dir(model_id) / "model.slnc")
    sampler = _RssSampler()
    sampler.start()
    try:
        with _weights_marker(sampler) as marks:
            started = time.perf_counter()
            provider = SloNetChatProvider.from_slnc(slnc, **_provider_kwargs(model_id))
            elapsed = time.perf_counter() - started
    finally:
        end_stamp, end_rss = sampler.mark()
        sampler.stop()

    assert provider._model is not None, "eager load produced no model"
    if not marks:
        raise AssertionError("DirectWeightLoader.load never ran — weights phase unmeasured")
    weights_stamp, weights_rss = marks[-1]
    weights_peak = sampler.peak_until(weights_stamp)

    peak_rss = _peak_rss_mb()
    resident_rss = _rss_mb()
    first_token_ms = _first_token_ms(provider)

    return {
        "case": "eager",
        "slnc_mb": round(os.path.getsize(slnc) / 1e6, 1),
        "load_s": round(elapsed, 3),
        "weights_s": round(weights_stamp - started, 3),
        "post_load_s": round(end_stamp - weights_stamp, 3),
        "weights_peak_rss_mb": round(weights_peak, 1),
        "post_load_peak_delta_mb": round(sampler.peak_until(end_stamp) - weights_peak, 1),
        "post_load_delta_mb": round(end_rss - weights_rss, 1),
        "first_token_ms": first_token_ms,
        "peak_rss_mb": round(peak_rss, 1),
        "resident_rss_mb": round(resident_rss, 1),
    }


def _case_lazy(model_id: str) -> dict:
    from domain.inference._internal.slonet_provider import SloNetChatProvider
    from domain.infrastructure.model_resolver import get_model_dir

    slnc = str(get_model_dir(model_id) / "model.slnc")

    started = time.perf_counter()
    provider = SloNetChatProvider.lazy_from_slnc(slnc, **_provider_kwargs(model_id))
    construct_s = time.perf_counter() - started
    if provider._model is not None:
        raise AssertionError("lazy_from_slnc materialised weights — it must be header-only")
    construct_rss = _rss_mb()

    sampler = _RssSampler()
    sampler.start()
    try:
        with _weights_marker(sampler) as marks:
            started = time.perf_counter()
            provider.materialize_model()
            materialise_s = time.perf_counter() - started
    finally:
        end_stamp, end_rss = sampler.mark()
        sampler.stop()

    assert provider._model is not None, "materialize_model produced no model"
    if not marks:
        raise AssertionError("DirectWeightLoader.load never ran — weights phase unmeasured")
    weights_stamp, weights_rss = marks[-1]
    weights_peak = sampler.peak_until(weights_stamp)

    return {
        "case": "lazy",
        "slnc_mb": round(os.path.getsize(slnc) / 1e6, 1),
        "construct_s": round(construct_s, 3),
        "construct_rss_mb": round(construct_rss, 1),
        "materialise_s": round(materialise_s, 3),
        "weights_s": round(weights_stamp - started, 3),
        "post_load_s": round(end_stamp - weights_stamp, 3),
        "weights_peak_rss_mb": round(weights_peak, 1),
        "post_load_peak_delta_mb": round(sampler.peak_until(end_stamp) - weights_peak, 1),
        "post_load_delta_mb": round(end_rss - weights_rss, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "resident_rss_mb": round(_rss_mb(), 1),
    }


def _spawn(case: str, model_id: str, timeout_s: float) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", case, "--model", model_id]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{case} case failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    payload = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not payload:
        raise RuntimeError(f"{case} case printed no result:\n{proc.stdout[-2000:]}")
    return json.loads(payload[-1])


def _print_phase(label: str, seconds: float, rss: str) -> None:
    print(f"{label:<32} {seconds:>8.2f} {rss:>10}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--case", choices=["eager", "lazy"], default="", help=argparse.SUPPRESS)
    ap.add_argument(
        "--min-ratio", type=float, default=5.0, help="header vs eager gate (default 5×)"
    )
    ap.add_argument("--max-materialise-ratio", type=float, default=1.5)
    ap.add_argument(
        "--max-peak-ratio",
        type=float,
        default=1.10,
        help="whole-process peak RSS gate as a multiple of the artifact size (default 1.10×)",
    )
    ap.add_argument(
        "--max-weights-peak-ratio",
        type=float,
        default=1.05,
        help="weights-phase peak RSS gate as a multiple of the artifact size (default 1.05×)",
    )
    ap.add_argument("--timeout", type=float, default=600.0, help="per-case timeout in seconds")
    ap.add_argument("--json", default="", help="write results to this path")
    args = ap.parse_args()

    if args.case == "eager":
        print(json.dumps(_case_eager(args.model)))
        return 0
    if args.case == "lazy":
        print(json.dumps(_case_lazy(args.model)))
        return 0

    try:
        eager = _spawn("eager", args.model, args.timeout)
        lazy = _spawn("lazy", args.model, args.timeout)
    except Exception as e:  # pragma: no cover - environment failure
        print(f"FAIL: {e}", file=sys.stderr)
        return 2

    ratio = eager["load_s"] / lazy["construct_s"] if lazy["construct_s"] > 0 else 0.0
    weights_peak_ratio = eager["weights_peak_rss_mb"] / eager["slnc_mb"]
    peak_ratio = max(eager["peak_rss_mb"], lazy["peak_rss_mb"]) / eager["slnc_mb"]

    print(f"model: {args.model}   .slnc: {eager['slnc_mb']:.0f} MB")
    print()
    print(f"{'phase':<32} {'seconds':>8} {'RSS':>10}")
    _print_phase("eager from_slnc", eager["load_s"], f"{eager['peak_rss_mb']:>9.0f}M")
    _print_phase(
        "  weights peak (mmap -> params)",
        eager["weights_s"],
        f"{eager['weights_peak_rss_mb']:>9.0f}M",
    )
    _print_phase(
        "  post-load retained",
        eager["post_load_s"],
        f"{eager['post_load_delta_mb']:>+9.0f}M",
    )
    _print_phase(
        "lazy construct (header)", lazy["construct_s"], f"{lazy['construct_rss_mb']:>9.0f}M"
    )
    _print_phase(
        "lazy materialise (deferred)", lazy["materialise_s"], f"{lazy['peak_rss_mb']:>9.0f}M"
    )
    _print_phase(
        "  weights peak (mmap -> params)",
        lazy["weights_s"],
        f"{lazy['weights_peak_rss_mb']:>9.0f}M",
    )
    _print_phase(
        "  post-load retained",
        lazy["post_load_s"],
        f"{lazy['post_load_delta_mb']:>+9.0f}M",
    )
    print()
    print(
        f"ready-before-weights: {lazy['construct_s']:.2f}s vs {eager['load_s']:.2f}s eager "
        f"({ratio:.1f}× cheaper, gate >= {args.min_ratio:.1f}×)"
    )
    print(
        f"weights phase peak: {eager['weights_peak_rss_mb']:.0f} MB / {eager['slnc_mb']:.0f} MB "
        f"artifact = {weights_peak_ratio:.2f}× (gate <= {args.max_weights_peak_ratio:.2f}×)"
    )
    print(
        f"post-load: peak +{eager['post_load_peak_delta_mb']:.0f} MB "
        f"(largest float32 copy during quantize), retained {eager['post_load_delta_mb']:+.0f} MB "
        "(originals freed)"
    )
    print(f"first token: {eager['first_token_ms']:.0f} ms after load (reported, not gated)")
    print(
        f"peak RSS (whole load): eager {eager['peak_rss_mb']:.0f} MB / "
        f"lazy {lazy['peak_rss_mb']:.0f} MB = {peak_ratio:.2f}× artifact "
        f"(gate <= {args.max_peak_ratio:.2f}×)"
    )

    failures: list[str] = []
    if ratio < args.min_ratio:
        failures.append(f"header-only {ratio:.2f}× cheaper than eager, gate {args.min_ratio:.2f}×")
    if weights_peak_ratio > args.max_weights_peak_ratio:
        failures.append(
            f"weights phase {weights_peak_ratio:.2f}× artifact, gate "
            f"{args.max_weights_peak_ratio:.2f}× — float32 staging is back in the load path"
        )
    if peak_ratio > args.max_peak_ratio:
        failures.append(
            f"peak RSS {peak_ratio:.2f}× artifact, gate {args.max_peak_ratio:.2f}× — "
            "plan or per-region page release regressed"
        )
    if lazy["materialise_s"] > eager["load_s"] * args.max_materialise_ratio:
        failures.append(
            f"materialise {lazy['materialise_s']:.2f}s vs eager {eager['load_s']:.2f}s "
            f"(> {args.max_materialise_ratio:.1f}× — same call, so this is overhead)"
        )

    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
    else:
        print("PASS: lazy construction is header-only and the weights phase is artifact-sized")

    payload = {
        "model": args.model,
        "ratio": round(ratio, 2),
        "peak_ratio": round(peak_ratio, 2),
        "weights_peak_ratio": round(weights_peak_ratio, 2),
        "first_token_ms": eager["first_token_ms"],
        "eager": eager,
        "lazy": lazy,
        "failures": failures,
        "passed": not failures,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
