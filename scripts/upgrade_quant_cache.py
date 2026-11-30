#!/usr/bin/env python3
"""Upgrade a ``.quant.npz`` cache to the zero-copy mmap container.

New loads map the quantized weights read-only from a flat file (see
``Quantine.save_mmap``), so the weights stay in the OS page cache instead of
being inflated and copied into anonymous RAM. Caches written by older
versions are ``.npz``; this tool rewrites one in place as
``<stem>.quant.mmap.bin`` + ``<stem>.quant.mmap.json``.

The original ``.npz`` is kept unless ``--remove-npz`` is passed, so the
upgrade is reversible.

Usage:
    python scripts/upgrade_quant_cache.py <path> [<path> ...]
    python scripts/upgrade_quant_cache.py --dry-run <path>
    python scripts/upgrade_quant_cache.py --remove-npz models/.../model.slnc.quant.npz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from domain.infrastructure._internal.quantization import Quantine


def _targets(npz_path: Path) -> tuple[Path, Path]:
    base = npz_path.with_suffix("")  # model.slnc.quant
    return (
        base.with_suffix(base.suffix + ".mmap.bin"),
        base.with_suffix(base.suffix + ".mmap.json"),
    )


def upgrade(npz_path: Path, *, dry_run: bool, remove_npz: bool) -> bool:
    """Write the mmap container next to ``npz_path``. Returns True if written."""
    if not npz_path.exists():
        print(f"skip (missing): {npz_path}")
        return False

    bin_path, index_path = _targets(npz_path)
    if (
        bin_path.exists()
        and index_path.exists()
        and bin_path.stat().st_mtime >= npz_path.stat().st_mtime
    ):
        print(f"already mapped: {bin_path}")
        return False

    print(f"source npz ({npz_path.stat().st_size / 1e6:.1f} MB): {npz_path}")
    if dry_run:
        print(f"  dry-run: would write {bin_path.name} + {index_path.name}")
        return False

    t0 = time.perf_counter()
    engine = Quantine()
    infos = engine.load_weights(str(npz_path))
    engine.save_mmap(str(bin_path), str(index_path), infos)
    elapsed = time.perf_counter() - t0
    print(f"  wrote {len(infos)} tensors, {bin_path.stat().st_size / 1e6:.1f} MB in {elapsed:.2f}s")

    if remove_npz:
        npz_path.unlink()
        print(f"  removed {npz_path}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help=".quant.npz cache(s) to upgrade")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    parser.add_argument(
        "--remove-npz", action="store_true", help="delete the source npz on success"
    )
    args = parser.parse_args(argv)

    rewritten = sum(
        upgrade(path, dry_run=args.dry_run, remove_npz=args.remove_npz) for path in args.paths
    )
    print(f"done: {rewritten}/{len(args.paths)} upgraded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
