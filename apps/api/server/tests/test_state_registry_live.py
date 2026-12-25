"""Live integration: server state reads loaded models from the ModelRegistry.

Proves the runtime wiring — not just the unit fallback. After the app's real
lifespan has started, this loads a safetensors model into the process-wide
registry singleton, empties the core model AtomicRef, and drives /info so
``state.model`` resolves from the registry and reports it loaded.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from domain.infrastructure._internal.server_state import get_server_state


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


GPT2_CFG = {
    "architectures": ["gpt2"],
    "n_layer": 1,
    "n_embd": 32,
    "n_head": 4,
    "n_inner": 64,
    "vocab_size": 200,
    "n_positions": 128,
}


def _gpt2_weights() -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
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


class _FakeTokenizer:
    eos_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids) -> str:
        return "generated"


@pytest.fixture
def live_app(tmp_path: Path, monkeypatch):
    """App whose lifespan ran, plus a model loaded into the registry singleton.

    The registry load uses the real container path (safetensors -> .slnc ->
    NumpyEngine), so this exercises the same code a runtime model switch would.
    """
    from domain.infrastructure._internal import model_container
    from domain.infrastructure.model_registry import get_model_registry

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(GPT2_CFG))
    _write_safetensors(model_dir / "model.safetensors", _gpt2_weights())

    # Tokenizer file so the container can resolve one.
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE"}, "vocab": {}, "merges": []})
    )

    monkeypatch.setattr(model_container, "get_model_dir", lambda model_id: model_dir)
    monkeypatch.setattr(model_container, "load_model_config", lambda model_id: GPT2_CFG)

    from main import app

    reg = get_model_registry()
    reg.unload_all()
    container = reg.load("gpt2-live", tokenizer=_FakeTokenizer())
    yield app, reg, container
    reg.unload("gpt2-live")


class TestRegistryFallbackLive:
    def test_state_model_falls_back_to_registry_engine(self, live_app):
        app, reg, container = live_app
        core = get_server_state()
        # Empty the AtomicRef so state.model MUST read from the registry.
        core.model.set(None)
        core.model_type.set("gpt2-live")

        import state

        assert state.model is container.engine

    def test_info_reports_registry_model_loaded(self, live_app):
        app, reg, container = live_app
        core = get_server_state()
        core.model.set(None)
        core.model_type.set("gpt2-live")

        with TestClient(app) as client:
            resp = client.get("/info")
        assert resp.status_code == 200
        body = resp.json()
        # state.model fell back to the registry engine, so /info reports it
        # loaded even though the AtomicRef is empty.
        assert body["model"]["loaded"] is True
        assert body["model"]["type"] == "gpt2-live"

    def test_state_model_none_when_registry_empty(self, live_app):
        app, reg, container = live_app
        reg.unload_all()
        core = get_server_state()
        core.model.set(None)
        core.model_type.set("gpt2-live")

        import state

        assert state.model is None