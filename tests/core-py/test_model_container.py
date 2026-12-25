"""Tests for domain.infrastructure._internal.model_container.ModelContainer.

The container takes charge of file handling (resolve weights → compile to
.slnc via the streaming compiler → mmap load via NumpyEngine) and exposes a
structured caller interface (generate / generate_stream / unload / status).
Iteration is left to grib.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from domain.infrastructure._internal.model_container import ModelContainer

GPT2_CFG = {
    "architectures": ["gpt2"],
    "n_layer": 1,
    "n_embd": 32,
    "n_head": 4,
    "n_inner": 64,
    "vocab_size": 200,
    "n_positions": 128,
}


class _MockTokenizer:
    """Minimal tokenizer with encode/decode/eos_token_id for tests."""

    def __init__(self) -> None:
        self.eos_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids) -> str:
        return "generated"


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header = {}
    offset = 0
    blobs = []
    for name, (dtype_str, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"".join(blobs))


def _gpt2_weights(seed: int = 0) -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {
        "h.0.ln_1.weight": ("F32", rng.standard_normal(32).astype(np.float32)),
        "h.0.ln_1.bias": ("F32", rng.standard_normal(32).astype(np.float32)),
        "h.0.attn.c_attn.weight": ("F32", rng.standard_normal((32, 96)).astype(np.float32)),
        "h.0.attn.c_attn.bias": ("F32", rng.standard_normal(96).astype(np.float32)),
        "h.0.attn.c_proj.weight": ("F32", rng.standard_normal((32, 32)).astype(np.float32)),
        "h.0.attn.c_proj.bias": ("F32", rng.standard_normal(32).astype(np.float32)),
        "h.0.ln_2.weight": ("F32", rng.standard_normal(32).astype(np.float32)),
        "h.0.ln_2.bias": ("F32", rng.standard_normal(32).astype(np.float32)),
        "h.0.mlp.c_fc.weight": ("F32", rng.standard_normal((32, 64)).astype(np.float32)),
        "h.0.mlp.c_fc.bias": ("F32", rng.standard_normal(64).astype(np.float32)),
        "h.0.mlp.c_proj.weight": ("F32", rng.standard_normal((64, 32)).astype(np.float32)),
        "h.0.mlp.c_proj.bias": ("F32", rng.standard_normal(32).astype(np.float32)),
        "ln_f.weight": ("F32", rng.standard_normal(32).astype(np.float32)),
        "ln_f.bias": ("F32", rng.standard_normal(32).astype(np.float32)),
        "wte.weight": ("F32", rng.standard_normal((200, 32)).astype(np.float32)),
        "wpe.weight": ("F32", rng.standard_normal((128, 32)).astype(np.float32)),
    }


class TestModelContainerLifecycle:
    def test_load_returns_false_when_no_weights(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.get_model_dir",
            lambda model_id: tmp_path,
        )
        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.load_model_config",
            lambda model_id: GPT2_CFG,
        )
        container = ModelContainer()
        assert container.load("fake/model") is False
        assert container.is_ready is False
        assert container.model_id is None

    def test_load_ready_status_unload(self, tmp_path: Path, monkeypatch) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(GPT2_CFG))
        _write_safetensors(model_dir / "model.safetensors", _gpt2_weights())

        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.get_model_dir",
            lambda model_id: model_dir,
        )
        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.load_model_config",
            lambda model_id: GPT2_CFG,
        )

        container = ModelContainer()
        assert container.load("fake/model", tokenizer=_MockTokenizer()) is True
        assert container.is_ready is True
        assert container.model_id == "fake/model"

        st = container.status()
        assert st["ready"] is True
        assert st["model_id"] == "fake/model"
        assert st["engine"] == "NumpyEngine"

        container.unload()
        assert container.is_ready is False
        assert container.model_id is None

    def test_generate_requires_load(self) -> None:
        container = ModelContainer()
        with pytest.raises(RuntimeError, match="No model loaded"):
            container.generate("prompt")

    def test_generate_stream_requires_load(self) -> None:
        container = ModelContainer()

        async def _run() -> None:
            with pytest.raises(RuntimeError):
                async for _ in container.generate_stream("prompt"):
                    pass

        asyncio.run(_run())


class TestModelContainerGenerate:
    def test_generate_returns_string(self, tmp_path: Path, monkeypatch) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(GPT2_CFG))
        _write_safetensors(model_dir / "model.safetensors", _gpt2_weights())

        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.get_model_dir",
            lambda model_id: model_dir,
        )
        monkeypatch.setattr(
            "domain.infrastructure._internal.model_container.load_model_config",
            lambda model_id: GPT2_CFG,
        )

        container = ModelContainer()
        assert container.load("fake/model", tokenizer=_MockTokenizer()) is True
        text = container.generate("hello", max_new_tokens=2)
        assert isinstance(text, str)
        container.unload()
