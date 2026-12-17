"""
Real Life adapters — raw sensory → token arrays via frozen tokenizers.

Each adapter emits BatchArray[np.ndarray] where __getitem__(i) → (T,) int64
in the UNIFIED vocabulary space. No labels, no supervision — pure self-supervised
next-token training data.

Real Life = raw sensory streams (images, audio, executables, code-as-text).
The model learns by compressing: predict next patch/byte/frame.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
import numpy as np

from domain.training._internal.adapter_registry import BatchArray, AdapterSpec, register
from domain.training._internal.unified_tokenizer import UnifiedTokenizer, SPECIAL_TOKENS

# ── Image adapter ──


class RealLifeImageBatchArray:
    """Map-style view over a directory of images → token arrays."""

    def __init__(self, image_dir: str, tokenizer: UnifiedTokenizer):
        self.tokenizer = tokenizer
        self.paths = sorted(Path(image_dir).glob("*.png")) + sorted(
            Path(image_dir).glob("*.jpg")
        ) + sorted(Path(image_dir).glob("*.jpeg")) + sorted(
            Path(image_dir).glob("*.webp")
        )
        self.source = str(Path(image_dir).resolve())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:  # (T,) int64
        return self.tokenizer.encode_image(self.paths[i])

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self)):
            yield self[i]


# ── Audio adapter ──


class RealLifeAudioBatchArray:
    """Map-style view over a directory of audio files → token arrays."""

    def __init__(self, audio_dir: str, tokenizer: UnifiedTokenizer):
        self.tokenizer = tokenizer
        self.paths = (
            sorted(Path(audio_dir).glob("*.wav"))
            + sorted(Path(audio_dir).glob("*.mp3"))
            + sorted(Path(audio_dir).glob("*.flac"))
            + sorted(Path(audio_dir).glob("*.ogg"))
        )
        self.source = str(Path(audio_dir).resolve())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:  # (T,) int64
        return self.tokenizer.encode_audio(self.paths[i])

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self)):
            yield self[i]


# ── Code adapter ──
# Code IS text — same tokenizer, different file extensions


class RealLifeCodeBatchArray:
    """Map-style view over source code files → token arrays.

    Code is text, so it uses the text tokenizer. Stored in the same [0, 65536)
    range as prose. The model learns code structure from tokens alone.
    """

    EXTENSIONS = (".py", ".js", ".ts", ".rs", ".go", ".java", ".c", ".cpp", ".h", ".rb", ".php", ".swift", ".kt", ".scala", ".sh", ".sql", ".html", ".css", ".json", ".toml", ".yaml", ".yml", ".md", ".rst", ".txt")

    def __init__(self, code_dir: str, tokenizer: UnifiedTokenizer):
        self.tokenizer = tokenizer
        self.paths = []
        for ext in self.EXTENSIONS:
            self.paths.extend(sorted(Path(code_dir).rglob(f"*{ext}")))
        self.source = str(Path(code_dir).resolve())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:  # (T,) int64
        text = Path(self.paths[i]).read_text(encoding="utf-8", errors="replace")
        return self.tokenizer.encode_text(text)

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self)):
            yield self[i]


# ── Executable adapter ──


class RealLifeExeBatchArray:
    """Map-style view over executable binaries → token arrays.

    Byte-level encoding: each byte → token in [196608, 196864).
    No disassembly, no labels — pure byte compression.
    """

    EXTENSIONS = (".bin", ".exe", ".so", ".dll", ".elf", ".o", ".obj")

    def __init__(self, exe_dir: str, tokenizer: UnifiedTokenizer):
        self.tokenizer = tokenizer
        self.paths = []
        for ext in self.EXTENSIONS:
            self.paths.extend(sorted(Path(exe_dir).rglob(f"*{ext}")))
        self.source = str(Path(exe_dir).resolve())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:  # (T,) int64
        return self.tokenizer.encode_exe(self.paths[i])

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self)):
            yield self[i]


# ── Adapter specs for registration ──


def _build_image_adapter(image_dir: str) -> RealLifeImageBatchArray:
    tok = UnifiedTokenizer()
    return RealLifeImageBatchArray(image_dir, tok)


def _build_audio_adapter(audio_dir: str) -> RealLifeAudioBatchArray:
    tok = UnifiedTokenizer()
    return RealLifeAudioBatchArray(audio_dir, tok)


def _build_code_adapter(code_dir: str) -> RealLifeCodeBatchArray:
    tok = UnifiedTokenizer()
    return RealLifeCodeBatchArray(code_dir, tok)


def _build_exe_adapter(exe_dir: str) -> RealLifeExeBatchArray:
    tok = UnifiedTokenizer()
    return RealLifeExeBatchArray(exe_dir, tok)


# Registration happens at import time (fail-fast via registry)
# These are declared here but registered by the caller after data paths are known.
# See adapter_registry.BOOT_MODULES for auto-registration.

# ── Adapter registration (fail-fast at import time) ──


def _make_image_adapter(data_path: str) -> RealLifeImageBatchArray:
    """Build image adapter from data directory path."""
    tok = UnifiedTokenizer()
    return RealLifeImageBatchArray(data_path, tok)


def _make_audio_adapter(data_path: str) -> RealLifeAudioBatchArray:
    """Build audio adapter from data directory path."""
    tok = UnifiedTokenizer()
    return RealLifeAudioBatchArray(data_path, tok)


def _make_code_adapter(data_path: str) -> RealLifeCodeBatchArray:
    """Build code adapter from data directory path."""
    tok = UnifiedTokenizer()
    return RealLifeCodeBatchArray(data_path, tok)


def _make_exe_adapter(data_path: str) -> RealLifeExeBatchArray:
    """Build exe adapter from data directory path."""
    tok = UnifiedTokenizer()
    return RealLifeExeBatchArray(data_path, tok)


SPEC_IMAGE = AdapterSpec(
    name="real-life-images",
    task="real-life",
    consumes=("image-records",),
    produces=RealLifeImageBatchArray,
    build=_make_image_adapter,
    module=__name__,
    sampler="token-stream",
    block_size=None,
)
register(SPEC_IMAGE)

SPEC_AUDIO = AdapterSpec(
    name="real-life-audio",
    task="real-life",
    consumes=("audio-records",),
    produces=RealLifeAudioBatchArray,
    build=_make_audio_adapter,
    module=__name__,
    sampler="token-stream",
    block_size=None,
)
register(SPEC_AUDIO)

SPEC_CODE = AdapterSpec(
    name="real-life-code",
    task="real-life",
    consumes=("code-records",),
    produces=RealLifeCodeBatchArray,
    build=_make_code_adapter,
    module=__name__,
    sampler="token-stream",
    block_size=None,
)
register(SPEC_CODE)

SPEC_EXE = AdapterSpec(
    name="real-life-exe",
    task="real-life",
    consumes=("exe-records",),
    produces=RealLifeExeBatchArray,
    build=_make_exe_adapter,
    module=__name__,
    sampler="token-stream",
    block_size=None,
)
register(SPEC_EXE)


__all__ = [
    "RealLifeImageBatchArray",
    "RealLifeAudioBatchArray",
    "RealLifeCodeBatchArray",
    "RealLifeExeBatchArray",
    "UnifiedTokenizer",
    "SPEC_IMAGE",
    "SPEC_AUDIO",
    "SPEC_CODE",
    "SPEC_EXE",
]
