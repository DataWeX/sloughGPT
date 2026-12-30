#!/usr/bin/env python3
"""
Local model registry — manage your own .soul and .slnc checkpoints.

No HuggingFace dependency. Scans models/ for local checkpoints,
shows metadata, and provides save/load helpers.

Usage:
    python3 scripts/tools/local_model_registry.py list
    python3 scripts/tools/local_model_registry.py info <path>
    python3 scripts/tools/local_model_registry.py save <source> [--name NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

# Ensure repo root is importable
sys.path.insert(0, "/workspace/sloughgpt")

from domain.shared import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__).resolve())
MODELS_DIR = REPO_ROOT / "models"
MODEL_SUFFIXES = (".soul", ".slnc", ".safetensors", ".gguf")


def _fingerprint(path: Path) -> str:
    """Cheap content fingerprint: magic bytes + size + head chunk."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(4096)
        return hashlib.sha256(head + str(size).encode()).hexdigest()[:16]
    except OSError:
        return "unknown"


def _sniff_magic(path: Path) -> str:
    """Read first 4 bytes to identify format."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        if magic == b"SLNC":
            return "slnc"
        if magic == b"SLOU":
            return "soul"
        if magic == b"GGUF":
            return "gguf"
        return "unknown"
    except OSError:
        return "error"


def cmd_list(args) -> int:
    """List all local model checkpoints."""
    if not MODELS_DIR.exists():
        print(f"No models directory: {MODELS_DIR}")
        return 0

    entries = []
    for path in sorted(MODELS_DIR.rglob("*")):
        if path.is_file() and path.suffix in MODEL_SUFFIXES:
            entries.append(path)

    if not entries:
        print("No local model checkpoints found.")
        print(f"Expected in: {MODELS_DIR}")
        print(f"Supported formats: {', '.join(MODEL_SUFFIXES)}")
        return 0

    print(f"{'FILE':<50} {'FORMAT':<8} {'SIZE (MB)':>10} {'FINGERPRINT':<18}")
    print("-" * 90)
    for path in entries:
        rel = path.relative_to(REPO_ROOT)
        fmt = _sniff_magic(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        fp = _fingerprint(path)
        print(f"{str(rel):<50} {fmt:<8} {size_mb:>10.2f} {fp:<18}")

    print(f"\n{len(entries)} checkpoint(s) found in {MODELS_DIR}")
    return 0


def cmd_info(args) -> int:
    """Show detailed info for a local checkpoint."""
    path = Path(args.path)
    if not path.is_absolute():
        path = REPO_ROOT / path

    if not path.exists():
        print(f"Not found: {path}")
        return 1

    if path.suffix not in MODEL_SUFFIXES:
        print(f"Not a model file (expected {MODEL_SUFFIXES}): {path}")
        return 1

    print(f"Path:        {path}")
    print(f"Format:      {_sniff_magic(path)}")
    print(f"Size:        {path.stat().st_size:,} bytes ({path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Fingerprint: {_fingerprint(path)}")

    # For .slnc, parse header
    if path.suffix == ".slnc":
        try:
            from domain.infrastructure._internal.slnc.parser import SLNCParser
            parser = SLNCParser(str(path))
            print(f"Magic:       {parser._header_data[:4] if hasattr(parser, '_header_data') else 'N/A'}")
            print(f"Tensor count: {getattr(parser, '_tensor_count', 'N/A')}")
        except Exception as e:
            print(f"Parse error: {e}")

    # For .soul, show file size only (binary format, no quick header parser)
    if path.suffix == ".soul":
        print("Format:      .soul (Slo Unit) — personality + weights")

    return 0


def cmd_save(args) -> int:
    """Save/copy a checkpoint into models/."""
    source = Path(args.source)
    if not source.is_absolute():
        source = Path.cwd() / source

    if not source.exists():
        print(f"Source not found: {source}")
        return 1

    if source.suffix not in MODEL_SUFFIXES:
        print(f"Not a model file (expected {MODEL_SUFFIXES}): {source}")
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    name = args.name or source.name
    dest = MODELS_DIR / name

    if dest.exists() and not args.force:
        print(f"Destination already exists: {dest}")
        print("Use --force to overwrite.")
        return 1

    shutil.copy2(source, dest)
    print(f"Saved: {dest}")
    print(f"Format: {_sniff_magic(dest)}")
    print(f"Size:   {dest.stat().st_size / (1024*1024):.2f} MB")
    print(f"FP:     {_fingerprint(dest)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manage local model checkpoints (no HuggingFace)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List local checkpoints")
    p_list.set_defaults(func=cmd_list)

    p_info = sub.add_parser("info", help="Show checkpoint details")
    p_info.add_argument("path", help="Path to checkpoint file")
    p_info.set_defaults(func=cmd_info)

    p_save = sub.add_parser("save", help="Save/copy checkpoint to models/")
    p_save.add_argument("source", help="Source checkpoint file")
    p_save.add_argument("--name", help="Destination filename")
    p_save.add_argument("--force", action="store_true", help="Overwrite existing")
    p_save.set_defaults(func=cmd_save)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
