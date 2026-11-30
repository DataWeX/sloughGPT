#!/usr/bin/env python3
"""Benchmark quant weight load: DEFLATE npz vs stored npz vs mmap container.

Measures what a cold model load pays in the quantized sidecar. int8 weights
are high entropy, so DEFLATE saves little disk but costs seconds of CPU on
every boot. The mmap container maps the file read-only: weights live in the
OS page cache and are never copied into anonymous RAM.

Each variant runs in its own child process so peak RSS is per-load, and each
runs twice (second run is page-cache warm, the steady state a restart sees).

Usage:
    python scripts/benchmark_quant_load.py --path models/.../model.slnc.quant.npz
    python scripts/benchmark_quant_load.py --synthetic       # no real artifact needed
    python scripts/benchmark_quant_load.py --path ... --json  # machine-readable
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_REPEATS = 2


def _proc_rss() -> dict[str, float]:
    """Current RSS split (MB): anonymous (heap) vs file-backed (page cache)."""
    fields: dict[str, float] = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key in {"VmRSS", "RssAnon", "RssFile"}:
                    fields[key] = round(int(value.split()[0]) / 1024, 1)
    except OSError:
        pass
    return {
        "rss_mb": fields.get("VmRSS", 0.0),
        "anon_mb": fields.get("RssAnon", 0.0),
        "rss_file_mb": fields.get("RssFile", 0.0),
    }


def _worker(mode: str, *paths: str) -> int:
    from domain.infrastructure._internal.quantization import Quantine

    engine = Quantine()
    t0 = time.perf_counter()
    if mode == "mmap":
        loaded = engine.load_mmap(paths[0], paths[1])
    else:
        loaded = engine.load_weights(paths[0])
    elapsed = time.perf_counter() - t0
    payload = {
        "elapsed_s": round(elapsed, 3),
        "arrays": len(loaded),
        **_proc_rss(),
    }
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


def _make_synthetic(dest: Path, *, compress: bool) -> None:
    """~120 MB int8 archive shaped like a quantized transformer cache."""
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}
    meta = {
        "scale": 0.01,
        "zero_point": 0,
        "bits": 8,
        "mode": "symmetric",
        "dtype_code": 5,  # UINT8 for int8 storage
        "original_shape": [2048, 2048],
        "original_dtype": "float32",
    }
    for i in range(24):
        arrays[f"blocks.{i}.w"] = rng.integers(-127, 128, size=(2048, 2048), dtype=np.int8)
        arrays[f"_meta_blocks.{i}.w"] = np.array(json.dumps(meta), dtype=object)
    with open(dest, "wb") as handle:
        (np.savez_compressed if compress else np.savez)(handle, **arrays)


def _run_child(mode: str, *paths: Path) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, "--worker", mode, *map(str, paths)],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"worker {mode} failed: {out.stderr[-500:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def _best(mode: str, *paths: Path) -> dict:
    runs = [_run_child(mode, *paths) for _ in range(_REPEATS)]
    best = min(runs, key=lambda r: r["elapsed_s"])
    best["file_mb"] = round(sum(p.stat().st_size for p in paths) / 1e6, 1)
    best["runs"] = [r["elapsed_s"] for r in runs]
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, help="real .quant.npz cache to benchmark")
    parser.add_argument("--synthetic", action="store_true", help="generate a ~120 MB archive")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("worker_paths", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        return _worker(args.worker, *args.worker_paths)

    if not args.path and not args.synthetic:
        parser.error("pass --path or --synthetic")

    with tempfile.TemporaryDirectory(prefix="quant-load-") as tmp:
        tmpdir = Path(tmp)
        if args.path:
            with np.load(args.path, allow_pickle=True) as zf:
                arrays = {key: np.asarray(zf[key]) for key in zf.files}
            infos = _infos_from_npz(arrays)
            compressed = tmpdir / "compressed.quant.npz"
            stored = tmpdir / "stored.quant.npz"
            with open(compressed, "wb") as handle:
                np.savez_compressed(handle, **arrays)
            with open(stored, "wb") as handle:
                np.savez(handle, **arrays)
        else:
            compressed = tmpdir / "compressed.quant.npz"
            stored = tmpdir / "stored.quant.npz"
            _make_synthetic(compressed, compress=True)
            _make_synthetic(stored, compress=False)
            with np.load(stored, allow_pickle=True) as zf:
                infos = _infos_from_npz({key: np.asarray(zf[key]) for key in zf.files})

        mmap_bin = tmpdir / "stored.quant.mmap.bin"
        mmap_index = tmpdir / "stored.quant.mmap.json"
        from domain.infrastructure._internal.quantization import Quantine

        Quantine().save_mmap(str(mmap_bin), str(mmap_index), infos)
        # Drop the in-process arrays before spawning workers: a forked child
        # inherits the parent's RSS high-water mark and would report it as its
        # own peak (the arrays are no longer needed to run the benchmark).
        del arrays, infos
        gc.collect()

        results = {
            "npz-deflate": _best("npz", compressed),
            "npz-stored": _best("npz", stored),
            "mmap": _best("mmap", mmap_bin, mmap_index),
        }

    base = results["npz-deflate"]["elapsed_s"]
    if args.json:
        print(
            json.dumps(
                {
                    "results": results,
                    "speedup_vs_deflate": {
                        name: round(base / r["elapsed_s"], 2) if r["elapsed_s"] else 0.0
                        for name, r in results.items()
                    },
                }
            )
        )
    else:
        print(
            f"{'format':14s} {'file MB':>9s} {'load s':>8s} {'rss MB':>8s} {'anon MB':>8s} {'page MB':>8s}"
        )
        for name, r in results.items():
            print(
                f"{name:14s} {r['file_mb']:9.1f} {r['elapsed_s']:8.3f} "
                f"{r['rss_mb']:8.1f} {r['anon_mb']:8.1f} {r['rss_file_mb']:8.1f}"
            )
        print()
        for name, r in results.items():
            speed = base / r["elapsed_s"] if r["elapsed_s"] else 0.0
            print(f"{name:14s} {speed:5.2f}x faster than DEFLATE")
    return 0


def _infos_from_npz(arrays: dict[str, np.ndarray]):
    """Rebuild TensorInfos from a loaded npz mapping (name + _meta_ pairs)."""
    from domain.infrastructure._internal.quantization import QuantMeta, TensorInfo

    infos = {}
    for key, arr in arrays.items():
        if key.startswith("_meta_"):
            continue
        meta = QuantMeta.from_dict(json.loads(str(arrays[f"_meta_{key}"].item())))
        infos[key] = TensorInfo(name=key, array=arr, meta=meta)
    return infos


if __name__ == "__main__":
    raise SystemExit(main())
