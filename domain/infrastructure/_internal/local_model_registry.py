"""Local model registry — manage your own .soul and .slnc checkpoints.

No HuggingFace dependency. Scans models/ for local checkpoints,
shows metadata, and provides save/load helpers.

This module lives in infrastructure (not scripts) so it can be imported
by the API server, CLI, and UI without path hacks.

Usage::
    from domain.infrastructure._internal.local_model_registry import (
        list_local_models, get_model_info, save_model,
    )

    models = list_local_models()
    info = get_model_info(Path("models/gpt2.slnc"))
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.infrastructure._internal.artifact_registry import (
    MODEL_SUFFIXES,
    _fingerprint as _artifact_fingerprint,
    _sniff as _artifact_sniff,
)

# Re-export suffixes for callers
LOCAL_MODEL_SUFFIXES = MODEL_SUFFIXES


@dataclass
class LocalModelInfo:
    """Metadata for a single local model checkpoint."""

    path: Path
    name: str
    format: str
    size_bytes: int
    fingerprint: str
    relative_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.relative_path or str(self.path),
            "format": self.format,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024 * 1024), 2),
            "fingerprint": self.fingerprint,
        }


def _repo_root() -> Path:
    from domain.shared import find_repo_root

    return find_repo_root(Path(__file__).resolve())


def _models_dir() -> Path:
    return _repo_root() / "models"


def _sniff_format(path: Path) -> str:
    """Read first 4 bytes to identify format."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        if magic == b"SLNC":
            return "slnc"
        if magic[:4] == b"SLOU" or magic[:3] == b"SOUL":
            return "soul"
        if magic == b"GGUF":
            return "gguf"
        if magic[:4] in (b"\x80\x02\x80", b"PK\x03\x04"):
            return "safetensors"
        return "unknown"
    except OSError:
        return "error"


def _fingerprint(path: Path) -> str:
    """Cheap content fingerprint: head chunk + size."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(4096)
        return hashlib.sha256(head + str(size).encode()).hexdigest()[:16]
    except OSError:
        return "unknown"


def list_local_models(root: Path | None = None) -> list[LocalModelInfo]:
    """Scan *root* (default: repo_root/models) for local checkpoints.

    Returns a list of LocalModelInfo, sorted by name.
    """
    base = root or _models_dir()
    if not base.exists():
        return []

    results: list[LocalModelInfo] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in LOCAL_MODEL_SUFFIXES:
            continue
        info = LocalModelInfo(
            path=path,
            name=path.name,
            format=_sniff_format(path),
            size_bytes=path.stat().st_size,
            fingerprint=_fingerprint(path),
            relative_path=str(path.relative_to(_repo_root())),
        )
        results.append(info)

    return results


def get_model_info(path: str | Path) -> LocalModelInfo | None:
    """Get metadata for a single checkpoint file.

    Returns None if the file doesn't exist or isn't a model file.
    """
    p = Path(path)
    if not p.is_absolute():
        p = _repo_root() / p

    if not p.exists() or not p.is_file():
        return None
    if p.suffix not in LOCAL_MODEL_SUFFIXES:
        return None

    return LocalModelInfo(
        path=p,
        name=p.name,
        format=_sniff_format(p),
        size_bytes=p.stat().st_size,
        fingerprint=_fingerprint(p),
        relative_path=str(p.relative_to(_repo_root())),
    )


def save_model(source: str | Path, name: str | None = None, force: bool = False) -> LocalModelInfo:
    """Copy a checkpoint into models/ and return its info.

    Raises FileExistsError if destination exists and force=False.
    """
    src = Path(source)
    if not src.is_absolute():
        src = Path.cwd() / src

    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source not found: {src}")
    if src.suffix not in LOCAL_MODEL_SUFFIXES:
        raise ValueError(f"Not a model file (expected {LOCAL_MODEL_SUFFIXES}): {src}")

    dest_dir = _models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    dest_name = name or src.name
    dest = dest_dir / dest_name

    if dest.exists() and not force:
        raise FileExistsError(f"Destination already exists: {dest} (use force=True to overwrite)")

    shutil.copy2(src, dest)
    return get_model_info(dest)  # type: ignore[return-value]


def format_table(models: list[LocalModelInfo]) -> str:
    """Format model list as a printable table."""
    if not models:
        return "No local model checkpoints found."

    lines = [
        f"{'FILE':<50} {'FORMAT':<8} {'SIZE (MB)':>10} {'FINGERPRINT':<18}",
        "-" * 90,
    ]
    for m in models:
        lines.append(
            f"{m.relative_path:<50} {m.format:<8} {m.size_bytes / (1024*1024):>10.2f} {m.fingerprint:<18}"
        )
    lines.append(f"\n{len(models)} checkpoint(s) found in {_models_dir()}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _cli_list(args) -> int:
    models = list_local_models()
    print(format_table(models))
    return 0


def _cli_info(args) -> int:
    info = get_model_info(args.path)
    if info is None:
        print(f"Not found or not a model file: {args.path}")
        return 1
    print(f"Name:        {info.name}")
    print(f"Path:        {info.path}")
    print(f"Format:      {info.format}")
    print(f"Size:        {info.size_bytes:,} bytes ({info.size_bytes / (1024*1024):.2f} MB)")
    print(f"Fingerprint: {info.fingerprint}")

    if info.format == "slnc":
        try:
            from domain.infrastructure._internal.slnc.parser import SLNCParser

            parser = SLNCParser(str(info.path))
            print(f"Parser:      OK (mmap opened)")
        except Exception as e:
            print(f"Parse error: {e}")

    return 0


def _cli_save(args) -> int:
    try:
        info = save_model(args.source, name=args.name, force=args.force)
        print(f"Saved: {info.path}")
        print(f"Format: {info.format}")
        print(f"Size:   {info.size_bytes / (1024*1024):.2f} MB")
        print(f"FP:     {info.fingerprint}")
        return 0
    except (FileNotFoundError, ValueError, FileExistsError) as e:
        print(f"Error: {e}")
        return 1


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Manage local model checkpoints (no HuggingFace)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List local checkpoints")
    p_list.set_defaults(func=_cli_list)

    p_info = sub.add_parser("info", help="Show checkpoint details")
    p_info.add_argument("path", help="Path to checkpoint file")
    p_info.set_defaults(func=_cli_info)

    p_save = sub.add_parser("save", help="Save/copy checkpoint to models/")
    p_save.add_argument("source", help="Source checkpoint file")
    p_save.add_argument("--name", help="Destination filename")
    p_save.add_argument("--force", action="store_true", help="Overwrite existing")
    p_save.set_defaults(func=_cli_save)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
