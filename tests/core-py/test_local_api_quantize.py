"""The shell's in-process ``/models/quantize`` writes the mmap cache.

Card 20261129_153451 retired the DEFLATE ``.quant.npz`` sidecar in favour of a
zero-copy mmap container (``<model>.quant.mmap.bin`` + ``.quant.mmap.json``)
plus ``.quant.json`` metadata. ``SloNetChatProvider.from_slnc`` shipped that
contract, but the on-demand writers were left behind (card 20261130_062322
declared them a non-goal). This pins the shell writer — ``local_api`` — to the
same contract: it must emit the container and never re-create the retired npz.

Run: ./scripts/python -m pytest tests/core-py/test_local_api_quantize.py -x -q
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from domain.shell._internal import local_api


class _Layer:
    """Minimal SloLinear stand-in — only ``weight.data`` + ``set_quantized_weight``."""

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self.weight = SimpleNamespace(data=rng.standard_normal((8, 8)).astype(np.float32))
        self.quantized = None

    def set_quantized_weight(self, info) -> None:
        self.quantized = info


class _Model:
    """Only ``named_parameters`` is touched by the shell quantize path."""

    def named_parameters(self):
        return iter(())


def test_local_quantize_writes_mmap_container_not_npz(tmp_path):
    slnc = tmp_path / "tiny.slnc"
    slnc.write_bytes(b"")

    provider = SimpleNamespace(
        _model=_Model(),
        _model_path=str(slnc),
        _quant_engine=None,
    )
    layers = {"block0.proj": _Layer()}

    with (
        patch(
            "domain.models.get_provider",
            side_effect=lambda name: provider if name == "slonet" else None,
        ),
        patch(
            "domain.infrastructure.quantization.walk_slo_linears",
            return_value=layers,
        ),
    ):
        out = local_api._post_models_quantize(None, None, {"bits": 8, "mode": "symmetric"})

    assert out["status"] == "ok"
    assert out["layers_quantized"] == 1
    assert slnc.with_suffix(".slnc.quant.mmap.bin").exists()
    assert slnc.with_suffix(".slnc.quant.mmap.json").exists()
    assert slnc.with_suffix(".slnc.quant.json").exists()
    assert not slnc.with_suffix(".slnc.quant.npz").exists()
