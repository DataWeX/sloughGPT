"""Tests for domain.infrastructure._internal.model_registry.ModelRegistry.

The registry manages multiple ModelContainer instances keyed by model_id,
providing modular interoperability: shared containers, load/unload/switch,
thread-safe lifecycle. Iteration is left to grib.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from domain.infrastructure._internal.model_container import ModelContainer
from domain.infrastructure._internal.model_registry import ModelRegistry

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


class TestModelRegistryBasic:
    def test_registry_starts_empty(self) -> None:
        registry = ModelRegistry()
        assert len(registry) == 0
        assert registry.list_loaded() == []
        assert registry.is_loaded("gpt2") is False
        assert registry.get("gpt2") is None

    def test_load_and_get_returns_same_container(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        c1 = registry.load("gpt2", tokenizer=_MockTokenizer())
        assert registry.is_loaded("gpt2") is True
        assert registry.list_loaded() == ["gpt2"]
        assert len(registry) == 1

        c2 = registry.get("gpt2")
        assert c2 is c1  # same instance shared

    def test_unload_removes_container(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        registry.load("gpt2", tokenizer=_MockTokenizer())
        assert registry.is_loaded("gpt2") is True

        assert registry.unload("gpt2") is True
        assert registry.is_loaded("gpt2") is False
        assert registry.list_loaded() == []
        assert len(registry) == 0

        # Unloading again returns False
        assert registry.unload("gpt2") is False

    def test_unload_all(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        registry.load("gpt2", tokenizer=_MockTokenizer())
        registry.load("gpt2-2", tokenizer=_MockTokenizer())
        assert len(registry) == 2

        count = registry.unload_all()
        assert count == 2
        assert len(registry) == 0


class TestModelRegistrySwitch:
    def test_switch_unloads_others(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        registry.load("gpt2", tokenizer=_MockTokenizer())
        registry.load("other", tokenizer=_MockTokenizer())
        assert len(registry) == 2

        active = registry.switch("gpt2", tokenizer=_MockTokenizer())
        assert active.model_id == "gpt2"
        assert registry.list_loaded() == ["gpt2"]
        assert len(registry) == 1


class TestModelRegistryStatus:
    def test_status_shape(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        registry.load("gpt2", tokenizer=_MockTokenizer())

        st = registry.status()
        assert st["loaded_count"] == 1
        assert st["loaded_models"] == ["gpt2"]
        assert st["loading"] == []
        assert "containers" in st
        assert st["containers"]["gpt2"]["ready"] is True
        assert st["containers"]["gpt2"]["slnc_path"] is not None
        assert st["containers"]["gpt2"]["slnc_path"].endswith(".slnc")


class TestModelRegistryContainerIsLoaderOnly:
    def test_container_exposes_slnc_path_not_engine(self, tmp_path: Path, monkeypatch) -> None:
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

        registry = ModelRegistry()
        container = registry.load("gpt2", tokenizer=_MockTokenizer())

        # Container is loader-only: exposes slnc_path + config, not generate/engine.
        assert container.is_ready is True
        assert container.slnc_path is not None
        assert container.slnc_path.endswith(".slnc")
        assert container.config is not None
        assert not hasattr(container, "generate")
        assert not hasattr(container, "engine")
        assert not hasattr(container, "generate_stream")

        st = registry.status()
        assert st["containers"]["gpt2"]["slnc_path"] is not None
