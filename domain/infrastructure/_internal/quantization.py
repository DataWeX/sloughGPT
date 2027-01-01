"""
Per-tensor quantization engine with calibration support.

Provides accurate per-tensor quantization while maintaining the existing
data flow (numpy arrays). Every tensor can be independently quantized
with its own scale/zero_point, and quantization error is tracked per tensor.

Quantization modes:
  - symmetric: scale only, zero_point = 0 (default, simpler)
  - asymmetric: scale + zero_point (handles shifted distributions)
  - clip_percentile: clip outliers before quantizing (improves accuracy)

Design:
  TensorInfo wraps every weight tensor and exposes .as_float() to get the
  dequantized value. The quantized kernel checks info.is_quantized and
  routes accordingly. No changes needed to the model's forward pass.

Usage:
    from .quantization import Quantine, TensorInfo

    engine = Quantine(bits=8, mode="asymmetric", clip_percentile=0.999)
    info = engine.quantize(name="blocks.0.q_proj.weight", arr=weight_array)

    # In the forward pass:
    weight = info.as_float()  # dequantized on the fly
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from domain.infrastructure._internal.quant_core.numeric import (
    dequant_zp,
    encode_round_div,
    encode_round_div_zp,
    pack_int4_rows,
    symmetric_scale,
)
from domain.infrastructure._internal.quant_core.numeric import (
    pack_int4 as _pack_int4,
)
from domain.infrastructure._internal.quant_core.numeric import (
    unpack_int4 as _unpack_int4,
)


def walk_slo_linears(model) -> dict:
    """Find all SloLinear layers in a SloTransformer model.

    SloTransformer stores sub-modules in a plain list (``model.layers``)
    rather than via ``nn.ModuleList`` or ``named_modules()``, so standard
    PyTorch module walking does not work. This function manually walks
    the known structure:

    - ``layers[-1]`` — lm_head (output projection, SloLinear)
    - ``blocks[i].attn.W_q/W_k/W_v/W_o`` — attention projections
    - ``blocks[i].ff.w1/w2/w3`` — feed-forward projections

    Returns:
        dict of ``{name: SloLinear_layer}``.
    """
    from domain.training._internal.slonet import SloLinear

    layers = {}

    # Output projection (lm_head)
    if hasattr(model, "layers") and len(model.layers) >= 1:
        lm_head = model.layers[-1]
        if isinstance(lm_head, SloLinear):
            layers["lm_head"] = lm_head

    # Transformer blocks
    if hasattr(model, "blocks"):
        for i, block in enumerate(model.blocks):
            if hasattr(block, "attn"):
                for proj in ("W_q", "W_k", "W_v", "W_o"):
                    p = getattr(block.attn, proj, None)
                    if isinstance(p, SloLinear):
                        layers[f"blocks.{i}.attn.{proj}"] = p
            if hasattr(block, "ff"):
                for proj in ("w1", "w2", "w3"):
                    p = getattr(block.ff, proj, None)
                    if isinstance(p, SloLinear):
                        layers[f"blocks.{i}.ff.{proj}"] = p

    return layers


def walk_hf_linears(model) -> dict:
    """Find all nn.Linear layers in a HuggingFace model.

    Unlike SloNet models (which store layers in plain Python lists),
    HuggingFace models use standard ``nn.Module`` hierarchy, so
    ``named_modules()`` works. This function extracts all ``nn.Linear``
    layers, which are the targets for int8/int4 quantization.

    Returns:
        dict of ``{name: nn.Linear_layer}``.
    """
    layers = {}
    for name, module in model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name == "Linear" and hasattr(module, "weight"):
            layers[name] = module
    return layers


# Try to load AVX2-accelerated int8 GEMM
def _numpy_fallback(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pure-numpy int8 GEMM fallback."""
    return np.matmul(a.astype(np.int32), b.astype(np.int32).T)


def _int4_numpy_fallback(A: np.ndarray, B_packed: np.ndarray, K: int) -> np.ndarray:
    """Pure-numpy int4 GEMM fallback: unpack to int8 then matmul."""
    N = B_packed.shape[0]
    B_unpacked = np.zeros((N, K), dtype=np.int8)
    for j in range(N):
        for k in range(K):
            if k % 2 == 0:
                nib = int(B_packed[j, k // 2]) & 0x0F
            else:
                nib = (int(B_packed[j, k // 2]) >> 4) & 0x0F
            B_unpacked[j, k] = np.int8((nib ^ 8) - 8)
    return np.matmul(A.astype(np.int32), B_unpacked.astype(np.int32).T)


_c_matmul = _numpy_fallback
_c_matmul_int4 = _int4_numpy_fallback

logger = logging.getLogger("slo.infrastructure.quantization")

try:
    from domain.infrastructure._internal.quant_core.wrapper import (
        HAS_AVX2,
        HAS_AVX512,
        matmul_int4_c,
        matmul_int8_c,
        matmul_int8_f32_c,
    )

    if HAS_AVX2:
        _c_matmul = matmul_int8_c
        _c_matmul_int4 = matmul_int4_c
        logger.info("Using AVX2 int8 + int4 GEMM (quant_core)", extra={"tag": "INFRA"})
except Exception:
    matmul_int8_f32_c = None


# ── Adaptive quantization dispatch ─────────────────────────────────
#
# The AVX2 int8 GEMM kernel does not beat numpy's float32 BLAS at every
# shape. On AVX512-equipped hosts numpy fp32 runs 512-bit FMA while the C
# kernel is 256-bit, so for single-token decode (M=1, the normal generation
# shape) int8 only pulls ahead once the weight matrix is large enough to be
# memory-bound — measured crossover is K ≳ 1024. Quantizing small layers
# makes decode *slower* (activation-quantize + dequantize overhead with no
# compute savings). Adaptive quantization applies int8 only where it wins,
# so every embed dim either speeds up or stays on fp32 — never regresses.


# Coupled to the runtime so callers that force the fallback path off still
# see the true state.
def _has_int8_kernel() -> bool:
    try:
        return bool(HAS_AVX2)
    except NameError:
        return False


# Crossover K (embed / inner dim) below which fp32 beats int8 for M=1 decode,
# per active kernel. Measured on AVX512 host: the AVX-512 VNNI kernel wins from
# ~K=512 (AVX2 only won from ~K=1024). Lower means small embeds can quantize.
def _crossover_k() -> int:
    try:
        return 512 if bool(HAS_AVX512) else 1024
    except NameError:
        return 1024


QUANT_CROSSOVER_K = _crossover_k()

# Element budget for one chunk of the per-channel quantize pass (card
# 20261202_141322). The quantize loop used to build whole-matrix float32
# copies of the weight alongside the int8 result — measured at 9.25x the
# matrix on Qwen2.5-0.5B's 544 MB embedding — which the eager loader paid out
# of its peak while the float32 parameter still had to be freed after. Row
# scales and the encoding are row-local and element-wise, so chunking is
# bit-identical (test_chunked_pass_is_bit_identical_to_whole_matrix pins the
# bytes) and the transient cost becomes one chunk instead of the tensor.
# 4 Mi elements = 16 MB float32.
_QUANTIZE_CHUNK_ELEMENTS = 4 * 1024 * 1024


def should_quantize_row(k: int, crossover_k: int = QUANT_CROSSOVER_K) -> bool:
    """Return True when int8 GEMM is expected to beat fp32 for a weight row.

    Uses the memory-bound crossover: int8 helps once the weight matrix is
    large enough to stream from DRAM. A layer with inner dimension ``k`` is
    quantized only when ``k >= crossover_k``.
    """
    if not _has_int8_kernel():
        return False
    return int(k) >= int(crossover_k)


def apply_adaptive_quantization(
    model,
    bits: int = 8,
    mode: str = "symmetric",
    crossover_k: int = QUANT_CROSSOVER_K,
) -> dict:
    """Quantize a SloNet model, but only layers where int8 actually wins.

    Walks every ``SloLinear`` in ``model`` and calls ``set_quantized_weight``
    only when the layer's inner dimension ``K`` is large enough that the AVX2
    int8 GEMM beats numpy fp32 (see ``should_quantize_row``). Small embed
    layers — where int8 is slower than fp32 — are left on fp32, so quantization
    never regresses inference on small models.

    Args:
        model: SloughGPTModel (or any model with ``walk_slo_linears`` support).
        bits: Quantization bit width (8 or 4).
        mode: "symmetric" or "asymmetric".
        crossover_k: Inner-dimension threshold; layers with K < this stay fp32.

    Returns:
        dict with ``quantized`` (number of layers quantized), ``total``
        (number of quantizable linear layers found), ``left_fp32`` (number of
        layers below crossover left on fp32).
    """
    engine = Quantine(bits=bits, mode=mode)
    linears = walk_slo_linears(model)
    quantized = 0
    left_fp32 = 0
    for name, module in linears.items():
        w = getattr(module, "weight", None)
        if w is None or not hasattr(w, "data"):
            continue
        inner = w.data.shape[-1] if w.data.ndim >= 1 else 0
        if module._quant_info is not None:  # already quantized
            quantized += 1
            continue
        if not should_quantize_row(inner, crossover_k=crossover_k):
            left_fp32 += 1
            continue
        info = engine.quantize(name, w.data)
        if info.is_quantized:
            module.set_quantized_weight(info)
            quantized += 1
    return {"quantized": quantized, "total": len(linears), "left_fp32": left_fp32}


class QuantMode(Enum):
    SYMMETRIC = "symmetric"  # scale only, zero_point=0
    ASYMMETRIC = "asymmetric"  # scale + zero_point


class QuantDtype(Enum):
    INT8 = "int8"
    UINT8 = "uint8"
    INT4 = "int4"


@dataclass
class QuantMeta:
    """Quantization metadata for a single tensor.

    ``scale`` is a float for per-tensor quantization or an ``(N,)`` float32
    array for per-channel (per output row) quantization.
    """

    scale: float | np.ndarray
    zero_point: int
    bits: int
    mode: str
    dtype_code: int  # numpy dtype code for quantized storage
    original_shape: tuple[int, ...]
    original_dtype: str  # e.g. "float32"
    # Error metrics (set after calibration)
    mse: float = 0.0  # mean squared error vs original
    max_abs_error: float = 0.0  # worst-case absolute error
    cosine_sim: float = 1.0  # cosine similarity (1.0 = perfect)

    @property
    def is_per_channel(self) -> bool:
        """True when per-channel (one scale per output row) is in use."""
        return isinstance(self.scale, np.ndarray)

    def to_dict(self) -> dict:
        scale = self.scale
        if isinstance(scale, np.ndarray):
            scale = scale.tolist()
        return {
            "scale": scale,
            "zero_point": self.zero_point,
            "bits": self.bits,
            "mode": self.mode,
            "dtype_code": self.dtype_code,
            "original_shape": list(self.original_shape),
            "original_dtype": self.original_dtype,
            "mse": self.mse,
            "max_abs_error": self.max_abs_error,
            "cosine_sim": self.cosine_sim,
        }

    @classmethod
    def from_dict(cls, d: dict) -> QuantMeta:
        scale = d["scale"]
        if isinstance(scale, list):
            scale = np.asarray(scale, dtype=np.float32)
        return cls(
            scale=scale,
            zero_point=d["zero_point"],
            bits=d["bits"],
            mode=d["mode"],
            dtype_code=d["dtype_code"],
            original_shape=tuple(d["original_shape"]),
            original_dtype=d["original_dtype"],
            mse=d.get("mse", 0.0),
            max_abs_error=d.get("max_abs_error", 0.0),
            cosine_sim=d.get("cosine_sim", 1.0),
        )


@dataclass
class TensorInfo:
    """Wraps a weight tensor with optional quantization metadata.

    Provides transparent access: code can always call .as_float() to get
    the dequantized tensor regardless of whether it's quantized or not.
    """

    name: str
    array: np.ndarray  # either float32 original or int8/int4 quantized
    meta: QuantMeta | None = None

    @property
    def is_quantized(self) -> bool:
        return self.meta is not None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.meta.original_shape if self.meta else self.array.shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.meta.original_dtype) if self.meta else self.array.dtype

    @property
    def nbytes(self) -> int:
        return self.array.nbytes

    def as_float(self) -> np.ndarray:
        """Return dequantized float32 array.

        If not quantized, returns the original array (possibly cast to float32).
        If quantized, dequantizes using scale and zero_point.
        """
        if not self.is_quantized:
            if self.array.dtype != np.float32:
                return self.array.astype(np.float32)
            return self.array

        signed = (
            (self.meta.mode == "symmetric") if self.is_quantized and self.meta.bits == 4 else True
        )
        return _dequantize(
            self.array,
            scale=self.meta.scale,
            zero_point=self.meta.zero_point,
            bits=self.meta.bits,
            original_shape=self.meta.original_shape,
            signed=signed,
        )

    def quantized_bytes(self) -> int:
        """Size of the quantized representation in bytes."""
        if not self.is_quantized:
            return self.array.nbytes
        return self.array.nbytes

    def compression_ratio(self) -> float:
        """Original size / quantized size."""
        if not self.is_quantized:
            return 1.0
        original = int(np.prod(self.meta.original_shape)) * 4  # float32 = 4 bytes
        if self.meta.bits == 4:
            # Packed int4: each byte stores 2 values, so quantized_bytes reflects packed size
            return original / max(self.quantized_bytes(), 1)
        return original / max(self.quantized_bytes(), 1)


class Quantine:
    """Per-tensor quantization engine with calibration support.

    Each tensor gets independently quantized with its own scale/zero_point.
    Supports symmetric and asymmetric modes, optional outlier clipping, and
    error metrics for quality assurance.

    Args:
        bits: 8 or 4 (quantized bit width)
        mode: "symmetric" or "asymmetric"
        clip_percentile: if set (0.0-1.0), clip outliers before computing
            scale. E.g., 0.999 clips the top 0.1% of values.
    """

    # Tensors that should NEVER be quantized (embeddings, final norm)
    SKIP_PREFIXES = ("tok_emb.", "pos_emb.", "norm.")

    # Tensors that are sensitive and should use higher precision
    SENSITIVE_PREFIXES = ("attn_norm.", "ff_norm.")

    def __init__(
        self,
        bits: int = 8,
        mode: str = "symmetric",
        clip_percentile: float | None = None,
        skip_quantize_if_error_above: float = 2.0,
    ):
        if bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {bits}")

        self._bits = bits
        self._mode = QuantMode(mode)
        self._clip_pct = clip_percentile
        self._error_threshold = skip_quantize_if_error_above

        # Dtype for quantized storage
        self._quant_dtype = np.int8 if bits == 8 else np.int8  # int4 packs into int8

        # Per-tensor error report
        self._error_report: dict[str, QuantMeta] = {}

        logger.info(
            "Quantine: bits=%d, mode=%s, clip=%.3f, error_threshold=%.3f",
            bits,
            mode,
            clip_percentile or 0.0,
            skip_quantize_if_error_above,
            extra={"tag": "INFRA"},
        )

    def should_skip(self, name: str) -> bool:
        """Check if this tensor should NOT be quantized."""
        for prefix in self.SKIP_PREFIXES:
            if name.startswith(prefix):
                return True
        return False

    def is_sensitive(self, name: str) -> bool:
        """Check if this tensor needs special care."""
        for prefix in self.SENSITIVE_PREFIXES:
            if name.startswith(prefix):
                return True
        return False

    def quantize(self, name: str, arr: np.ndarray) -> TensorInfo:
        """Quantize a single weight tensor.

        Args:
            name: tensor name (e.g. "blocks.0.q_proj.weight")
            arr: float32 weight array

        Returns:
            TensorInfo with quantized array and metadata
        """
        if self.should_skip(name):
            return TensorInfo(name=name, array=arr)

        # Per-channel quantization for 2D weight matrices in symmetric mode.
        # A single per-tensor scale collapses the whole matrix to one scale,
        # which destroys LLM logits (a few outlier rows dominate). One scale
        # per output row matches GPTQ/AWQ-style weight schemes. Applies to
        # both int8 and int4 — per-tensor int4 measured a forward logit
        # cosine of -0.40 on Qwen (weight cosine 0.44 on down-projections).
        if (
            self._bits in (8, 4)
            and self._mode == QuantMode.SYMMETRIC
            and arr.ndim == 2
            and arr.shape[0] > 1
        ):
            return self._quantize_per_channel(name, arr)

        flat = arr.flatten().astype(np.float32)

        # Apply clipping if configured
        if self._clip_pct is not None:
            lo = np.percentile(flat, (1.0 - self._clip_pct) * 100)
            hi = np.percentile(flat, self._clip_pct * 100)
            flat_clipped = np.clip(flat, lo, hi)
        else:
            flat_clipped = flat
            lo, hi = float(flat.min()), float(flat.max())

        # Compute scale and zero_point
        if self._mode == QuantMode.SYMMETRIC:
            scale, zero_point = self._compute_symmetric(flat_clipped)
        else:
            scale, zero_point = self._compute_asymmetric(flat_clipped)

        # Quantize
        quantized = self._encode(flat_clipped, scale, zero_point)

        # Compute error metrics
        _signed = self._mode == QuantMode.SYMMETRIC
        dequantized = _dequantize(
            quantized, scale, zero_point, self._bits, arr.shape, signed=_signed
        )
        mse = float(np.mean((flat - dequantized.flatten()) ** 2))
        max_err = float(np.max(np.abs(flat - dequantized.flatten())))
        cos_sim = float(_cosine_similarity(flat, dequantized.flatten()))

        # Decision: skip quantization if error too high for this tensor
        # Use relative threshold: MSE / std^2 must be below threshold
        var = float(np.var(flat))
        relative_mse = mse / max(var, 1e-10)
        if relative_mse > self._error_threshold:
            logger.warning(
                "Quantine: skipping %s — rel_mse %.4f > threshold %.4f (var=%.6f)",
                name,
                relative_mse,
                self._error_threshold,
                var,
                extra={"tag": "INFRA"},
            )
            return TensorInfo(name=name, array=arr)

        meta = QuantMeta(
            scale=scale,
            zero_point=zero_point,
            bits=self._bits,
            mode=self._mode.value,
            dtype_code=5,  # UINT8 for int8 storage
            original_shape=arr.shape,
            original_dtype=str(arr.dtype),
            mse=mse,
            max_abs_error=max_err,
            cosine_sim=cos_sim,
        )

        # Reshape to original shape for matmul compatibility (int8)
        # For int4 (packed), keep flat since packed size differs from original shape
        quantized_reshaped = quantized if self._bits == 4 else quantized.reshape(arr.shape)

        self._error_report[name] = meta

        return TensorInfo(name=name, array=quantized_reshaped, meta=meta)

    @staticmethod
    def _row_scales(arr: np.ndarray, qmax: int) -> np.ndarray:
        """Per-output-row symmetric scale, ``(N, 1)`` float32, computed in chunks.

        Row max comes from the TRUE row maximum (no percentile clipping — see
        ``_quantize_per_channel``: clipping then overflowing the grid destroys
        outlier channels). The chunking keeps the ``|x|`` temporary block-sized
        instead of tensor-sized.
        """
        rows_per_chunk = max(1, _QUANTIZE_CHUNK_ELEMENTS // max(arr.shape[1], 1))
        scale = np.empty((arr.shape[0], 1), dtype=np.float32)
        for start in range(0, arr.shape[0], rows_per_chunk):
            block = arr[start : start + rows_per_chunk]
            row_max = np.maximum(np.max(np.abs(block), axis=1, keepdims=True), 1e-10)
            scale[start : start + rows_per_chunk] = (row_max / qmax).astype(np.float32)
        return scale

    def _encode_rows_measured(
        self,
        arr: np.ndarray,
        scale: np.ndarray,
        qmin: int,
        qmax: int,
        zero_point: int = 0,
    ) -> tuple[np.ndarray, float, float, float, float]:
        """Quantize ``(N, K)`` rows in chunks; return codes and error metrics.

        Row scales are row-local and the encoding is element-wise, so a chunk
        boundary is invisible in the output: the codes and the scale are
        bit-identical to one whole-matrix pass (pinned by
        ``test_chunked_pass_is_bit_identical_to_whole_matrix``). The metrics are
        the same quantities accumulated per block in float64, so no full-size
        float32 or float64 temporary ever co-resides with the weight.

        Returns:
            ``(codes (N, K) int8, mse, max_abs_error, cosine_sim, variance)``
        """
        rows_per_chunk = max(1, _QUANTIZE_CHUNK_ELEMENTS // max(arr.shape[1], 1))
        quantized = np.empty(arr.shape, dtype=np.int8)
        sum_sq = 0.0
        sum_x = 0.0
        sum_a2 = 0.0
        sum_b2 = 0.0
        sum_ab = 0.0
        max_err = 0.0
        for start in range(0, arr.shape[0], rows_per_chunk):
            block = arr[start : start + rows_per_chunk]
            block_scale = scale[start : start + rows_per_chunk]
            if self._mode == QuantMode.SYMMETRIC:
                codes = encode_round_div(block, block_scale, qmin, qmax).astype(np.int8)
            else:
                codes = encode_round_div_zp(block, block_scale, zero_point, qmin, qmax).astype(
                    np.int8
                )
            quantized[start : start + rows_per_chunk] = codes
            if self._mode == QuantMode.SYMMETRIC:
                block_deq = codes.astype(np.float32) * block_scale
            else:
                # decode is (q - zero_point) * scale, matching _dequantize
                block_deq = (codes.astype(np.float32) - zero_point) * block_scale
            b64 = block.astype(np.float64).ravel()
            d64 = block_deq.astype(np.float64).ravel()
            diff = b64 - d64
            sum_sq += float(diff @ diff)
            max_err = max(max_err, float(np.max(np.abs(diff))))
            sum_x += float(np.sum(b64))
            sum_a2 += float(b64 @ b64)
            sum_b2 += float(d64 @ d64)
            sum_ab += float(b64 @ d64)

        n = float(arr.size)
        mse = sum_sq / n
        norm_a = float(np.sqrt(sum_a2))
        norm_b = float(np.sqrt(sum_b2))
        denom = norm_a * norm_b
        cos_sim = 1.0 if denom < 1e-10 else float(sum_ab / denom)
        var = max(sum_a2 / n - (sum_x / n) ** 2, 0.0)
        return quantized, mse, max_err, cos_sim, var

    def _quantize_per_channel(self, name: str, arr: np.ndarray) -> TensorInfo:
        """Quantize a 2D weight matrix with one scale per output row.

        Each row (output feature) gets its own scale computed from that row's
        absolute max, so outlier rows no longer force a coarse global scale
        across the entire matrix. This is what restores LLM logit quality under
        int8 and int4 weight-only quantization.

        For int4 the per-row grid is packed two values per byte (low nibble =
        even index, high nibble = odd index), matching ``_pack_int4``.

        Args:
            name: tensor name (e.g. "blocks.0.q_proj.weight")
            arr: float32 2D weight array (out_features, in_features)

        Returns:
            TensorInfo with int8 ``(N, K)`` or packed int4 ``(N, K // 2)``
            array and per-row scale metadata
        """
        # Never copy the weight: callers pass the parameter's own buffer and
        # free it after the quantized array exists, so a full float32 copy here
        # is spent out of the load peak for nothing.
        arr = np.asarray(arr, dtype=np.float32)

        # Per-row scale from the TRUE row maximum (no percentile clipping).
        # Clipping here would clamp outlier weights to the 99.9th percentile,
        # then the raw outlier overflows the grid and is clipped to +/-qmax,
        # losing its true magnitude. A single outlier weight aligned with a large
        # activation can destroy that output channel (measured forward cosine
        # drop 0.9999 -> 0.67 on Qwen FFN down-projections).
        #
        # int4 uses a divisor of 8 (scale = row_max / 8) while still coding
        # into the signed [-8, 7] grid, so the negative extreme is exact and
        # the positive extreme saturates at code 7. int8 keeps the conventional
        # qmax divisor (row_max / 127).
        qmax = (2 ** (self._bits - 1)) - 1  # 127 for int8, 7 for int4
        qmin = -qmax - 1  # -128 for int8, -8 for int4
        scale_divisor = 8 if self._bits == 4 else qmax

        # Chunked, so no full-size float32 temporary ever co-resides with the
        # weight: row scales are row-local and the encoding is element-wise, so
        # a row block quantizes to exactly the bytes the whole-matrix pass would
        # produce (bit-identical; pinned by
        # test_chunked_pass_is_bit_identical_to_whole_matrix). The error
        # metrics are the same quantities accumulated per block in float64.
        scale = self._row_scales(arr, scale_divisor)
        quantized, mse, max_err, cos_sim, var = self._encode_rows_measured(arr, scale, qmin, qmax)

        if self._bits == 4:
            # Pack per row: two signed int4 values per byte (pack_int4_rows
            # preserves the low-nibble-even / high-nibble-odd layout that
            # int4_matmul and the C kernel expect, so per-channel int4 stays
            # fused-path compatible).
            quantized = pack_int4_rows(quantized)

        # Variance from the accumulated sums (E[x²] − E[x]²): np.var on the
        # float32 matrix materialises a whole-matrix `x - mean` copy, which is
        # exactly the transient this pass removes.
        relative_mse = mse / max(var, 1e-10)
        if relative_mse > self._error_threshold:
            logger.warning(
                "Quantine: skipping %s — rel_mse %.4f > threshold %.4f (var=%.6f)",
                name,
                relative_mse,
                self._error_threshold,
                var,
                extra={"tag": "INFRA"},
            )
            return TensorInfo(name=name, array=arr)

        meta = QuantMeta(
            scale=scale[:, 0].copy(),  # (N,) per-row scales
            zero_point=0,
            bits=self._bits,
            mode=self._mode.value,
            dtype_code=5,  # UINT8 for int8 storage
            original_shape=arr.shape,
            original_dtype=str(arr.dtype),
            mse=mse,
            max_abs_error=max_err,
            cosine_sim=cos_sim,
        )
        self._error_report[name] = meta
        return TensorInfo(name=name, array=quantized, meta=meta)

    def dequantize_to_float(self, info: TensorInfo) -> np.ndarray:
        """Dequantize a TensorInfo to float32. Convenience method."""
        return info.as_float()

    def quantize_with_scale(
        self,
        name: str,
        arr: np.ndarray,
        scale: float,
        zero_point: int = 0,
    ) -> TensorInfo:
        """Quantize using a pre-computed scale (skip calibration).

        Useful for re-applying the same quantization from saved metadata
        without re-analyzing the weight distribution.

        Args:
            name: tensor name
            arr: float32 weight array
            scale: pre-computed quantization scale
            zero_point: pre-computed zero point

        Returns:
            TensorInfo with quantized array and metadata (no error metrics)
        """
        if self.should_skip(name):
            return TensorInfo(name=name, array=arr)

        # Read-only: never copy the weight (see ``_quantize_per_channel``).
        arr = np.asarray(arr, dtype=np.float32)
        _signed = self._mode == QuantMode.SYMMETRIC

        if isinstance(scale, np.ndarray) and arr.ndim == 2:
            # Per-channel re-apply through the same chunked core as a fresh
            # quantization, so the pre-quantized-cache paths (Priority 2/3 in
            # SloNetChatProvider) do not pay the old whole-matrix transients.
            if self._mode == QuantMode.SYMMETRIC:
                qmax = (2 ** (self._bits - 1)) - 1
                qmin = -qmax - 1
            elif self._bits == 4:
                qmin, qmax = 0, 15
            else:
                qmin, qmax = -128, 127
            scale_row = np.asarray(scale, dtype=np.float32).reshape(-1, 1)
            quantized, mse, max_err, cos_sim, _var = self._encode_rows_measured(
                arr, scale_row, qmin, qmax, zero_point
            )
            if self._bits == 4:
                quantized = pack_int4_rows(quantized)
            meta = QuantMeta(
                scale=scale,
                zero_point=zero_point,
                bits=self._bits,
                mode=self._mode.value,
                dtype_code=5,
                original_shape=arr.shape,
                original_dtype=str(arr.dtype),
                mse=mse,
                max_abs_error=max_err,
                cosine_sim=cos_sim,
            )
            self._error_report[name] = meta
            return TensorInfo(name=name, array=quantized, meta=meta)

        if isinstance(scale, np.ndarray):
            # Per-channel re-apply: keep 2D layout so per-row scales align.
            quantized = self._encode(arr, scale, zero_point)
            dequantized = _dequantize(
                quantized, scale, zero_point, self._bits, arr.shape, signed=_signed
            )
            quantized_reshaped = quantized
        else:
            flat = arr.flatten()
            quantized = self._encode(flat, scale, zero_point)
            dequantized = _dequantize(
                quantized, scale, zero_point, self._bits, arr.shape, signed=_signed
            )
            quantized_reshaped = quantized if self._bits == 4 else quantized.reshape(arr.shape)

        flat = arr.flatten()
        mse = float(np.mean((flat - dequantized.flatten()) ** 2))
        max_err = float(np.max(np.abs(flat - dequantized.flatten())))
        cos_sim = float(_cosine_similarity(flat, dequantized.flatten()))

        meta = QuantMeta(
            scale=scale,
            zero_point=zero_point,
            bits=self._bits,
            mode=self._mode.value,
            dtype_code=5,
            original_shape=arr.shape,
            original_dtype=str(arr.dtype),
            mse=mse,
            max_abs_error=max_err,
            cosine_sim=cos_sim,
        )
        self._error_report[name] = meta
        return TensorInfo(name=name, array=quantized_reshaped, meta=meta)

    def error_report(self) -> dict[str, dict[str, Any]]:
        """Get per-tensor quantization error metrics."""
        return {name: meta.to_dict() for name, meta in self._error_report.items()}

    def summary(self) -> dict[str, Any]:
        """Get aggregate quantization summary."""
        if not self._error_report:
            return {"tensors": 0}

        mses = [m.mse for m in self._error_report.values()]
        cos_sims = [m.cosine_sim for m in self._error_report.values()]
        max_errs = [m.max_abs_error for m in self._error_report.values()]

        return {
            "tensors": len(self._error_report),
            "bits": self._bits,
            "mode": self._mode.value,
            "avg_mse": float(np.mean(mses)),
            "max_mse": float(np.max(mses)),
            "avg_cosine_sim": float(np.mean(cos_sims)),
            "min_cosine_sim": float(np.min(cos_sims)),
            "avg_max_abs_error": float(np.mean(max_errs)),
            "worst_tensor": max(self._error_report.keys(), key=lambda k: self._error_report[k].mse),
        }

    def _compute_symmetric(self, flat: np.ndarray) -> tuple[float, int]:
        """Symmetric quantization: scale = max_abs / divisor, zero_point = 0.

        int8 uses max_abs / 127; int4 uses max_abs / 8 with codes in the
        signed [-8, 7] grid, so the negative extreme is exact and the positive
        extreme saturates at code 7 (see ``_quantize_per_channel``).
        """
        qmax = (2 ** (self._bits - 1)) - 1  # 127 for int8, 7 for int4
        divisor = 8 if self._bits == 4 else qmax
        scale = symmetric_scale(np.max(np.abs(flat)), divisor)
        return float(scale), 0

    def _compute_asymmetric(self, flat: np.ndarray) -> tuple[float, int]:
        """Asymmetric quantization: maps [lo, hi] → [qmin, qmax].

        Handles non-zero-centered distributions better than symmetric.
        For 8-bit: maps to signed int8 [-128, 127].
        For 4-bit: maps to unsigned int4 [0, 15].

        The encode formula: q = clip(round(x / scale) + zero_point, qmin, qmax)
        The decode formula: x = (q - zero_point) * scale

        For 8-bit, zero_point = round(-128 - lo / scale) so that
        lo maps to -128 and hi maps to 127.  For 4-bit, zero_point = round(-lo / scale)
        so that lo maps to 0 and hi maps to 15.
        """
        lo = float(np.min(flat))
        hi = float(np.max(flat))

        # Avoid division by zero
        range_val = hi - lo
        if range_val < 1e-10:
            return 1.0, 0

        if self._bits == 8:
            # Signed int8: [-128, 127]
            scale = range_val / 255
            zero_point = int(np.round(-128 - lo / scale))
        else:
            # Unsigned int4: [0, 15]
            scale = range_val / 15
            zero_point = int(np.round(-lo / scale))

        return float(scale), zero_point

    def _encode(self, data: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """Encode float32 array to quantized integer array.

        For int8: returns int8 array of same length.
        For int4: returns packed int8 array with two values per byte (half the length).

        When ``scale`` is an ``(N,)`` ndarray (per-channel), ``data`` must be a
        2D ``(N, K)`` array and the scale is broadcast per output row.
        """
        if self._mode == QuantMode.SYMMETRIC:
            if self._bits == 8:
                if isinstance(scale, np.ndarray):
                    s = scale.reshape(-1, 1)
                    return encode_round_div(data, s, -128, 127).astype(np.int8)
                return encode_round_div(data, scale, -128, 127).astype(np.int8)
            else:
                # int4 symmetric: range [-8, 7]
                q = encode_round_div(data, scale, -8, 7).astype(np.int8)
                return _pack_int4(q)
        else:
            # Asymmetric
            if self._bits == 8:
                return encode_round_div_zp(data, scale, zero_point, -128, 127).astype(np.int8)
            # int4 asymmetric: range [0, 15]
            q = encode_round_div_zp(data, scale, zero_point, 0, 15).astype(np.int8)
            return _pack_int4(q)

    def save_metadata(self, path: str):
        """Save quantization metadata to JSON file."""
        report = {name: meta.to_dict() for name, meta in self._error_report.items()}
        Path(path).write_text(json.dumps(report, indent=2))
        logger.info(
            "Quantine: saved metadata for %d tensors to %s",
            len(report),
            path,
            extra={"tag": "INFRA"},
        )

    def load_metadata(self, path: str):
        """Load quantization metadata from JSON file."""
        raw = json.loads(Path(path).read_text())
        self._error_report = {name: QuantMeta.from_dict(d) for name, d in raw.items()}
        logger.info(
            "Quantine: loaded metadata for %d tensors from %s",
            len(self._error_report),
            path,
            extra={"tag": "INFRA"},
        )

    def save_weights(self, path: str, tensor_infos: dict[str, TensorInfo]):
        """Save quantized weight arrays + metadata to .npz archive.

        The archive contains:
          - For each tensor name: ``{name}`` — quantized array (int8)
          - ``_meta_{name}`` — JSON string with scale/zero_point/bits/mode/shape

        Stored uncompressed (``np.savez``, not ``savez_compressed``): int8
        weights are high entropy, so DEFLATE only saves ~15% of disk while
        costing ~3.7s to inflate on every boot. Uncompressed loads in ~0.54s
        (measured 2026-11-29 on the Qwen2.5-0.5B cache).

        Args:
            path: Output `.npz` path (e.g. ``model.slnc.quant.npz``)
            tensor_infos: dict of ``{tensor_name: TensorInfo}`` from quantize()
        """
        arrays = {}
        for name, info in tensor_infos.items():
            if info.is_quantized and info.meta is not None:
                arrays[name] = info.array
                arrays[f"_meta_{name}"] = np.array(json.dumps(info.meta.to_dict()), dtype=object)
        np.savez(path, **arrays)
        logger.info(
            "Quantine: saved %d quantized weight arrays to %s",
            sum(1 for k in arrays if not k.startswith("_meta_")),
            path,
            extra={"tag": "INFRA"},
        )

    #: Cap on DEFLATE inflation threads (override: SLO_QUANT_LOAD_WORKERS).
    _DEFAULT_LOAD_WORKERS = min(8, os.cpu_count() or 4)

    @classmethod
    def _load_worker_count(cls, n_arrays: int) -> int:
        """Threads to use for parallel npz inflation (never more than entries)."""
        try:
            cap = int(os.environ.get("SLO_QUANT_LOAD_WORKERS", ""))
        except ValueError:
            cap = 0
        if cap <= 0:
            cap = cls._DEFAULT_LOAD_WORKERS
        return max(1, min(cap, n_arrays))

    def load_weights(self, path: str) -> dict[str, TensorInfo]:
        """Load quantized weight arrays from .npz archive.

        New archives are stored uncompressed (see ``save_weights``) and load in
        ~0.5s. Legacy archives written by older versions are DEFLATE-compressed
        (505 MB raw / 421 MB stored, ratio only 1.15× — int8 weights are high
        entropy). One zlib stream inflates at ~82 MB/s, so a serial loop costs
        ~4 s per boot. zlib releases the GIL, so the entries are inflated
        concurrently, each worker on its own ``NpzFile`` (a shared handle
        serialises reads through ``zipfile``'s internal lock and buys nothing).

        Returns:
            dict of ``{tensor_name: TensorInfo}`` — ready for set_quantized_weight()
        """
        t0 = time.monotonic()
        with np.load(path, allow_pickle=True) as inventory:
            keys = list(inventory.files)
        names = sorted({k[len("_meta_") :] if k.startswith("_meta_") else k for k in keys})
        meta_keys = set(keys)

        workers = self._load_worker_count(len(names))
        # Interleave rather than chunk: the handful of large tensors (lm_head
        # alone is 136 MB) then spread across workers instead of serialising.
        chunks = [names[i::workers] for i in range(workers)] if names else []

        def _load_chunk(chunk: list[str]) -> dict[str, tuple[np.ndarray, QuantMeta]]:
            loaded: dict[str, tuple[np.ndarray, QuantMeta]] = {}
            with np.load(path, allow_pickle=True) as zf:
                for name in chunk:
                    meta_key = f"_meta_{name}"
                    if meta_key not in meta_keys:
                        continue
                    meta = QuantMeta.from_dict(json.loads(str(zf[meta_key].item())))
                    arr = np.asarray(zf[name])
                    # np.load already hands back C-contiguous writable arrays;
                    # the old unconditional .copy(order="C") was a redundant
                    # 505 MB memcpy and a matching transient peak in RSS.
                    if not arr.flags.c_contiguous:
                        arr = np.ascontiguousarray(arr)
                    loaded[name] = (arr, meta)
            return loaded

        if workers <= 1:
            parts = [_load_chunk(names)]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="quant-load") as pool:
                parts = list(pool.map(_load_chunk, chunks))

        flat: dict[str, tuple[np.ndarray, QuantMeta]] = {}
        for part in parts:
            flat.update(part)

        result: dict[str, TensorInfo] = {}
        for name in names:
            if name not in flat:
                logger.warning(
                    "Quantine: missing metadata for %s, skipping", name, extra={"tag": "INFRA"}
                )
                continue
            arr, meta = flat[name]
            result[name] = TensorInfo(name=name, array=arr, meta=meta)
            # Track error metrics so summary() reflects the loaded weights
            self._error_report[name] = meta

        logger.info(
            "Quantine: loaded %d quantized weight arrays from %s in %.2fs (%d workers)",
            len(result),
            path,
            time.monotonic() - t0,
            workers,
            extra={"tag": "INFRA"},
        )
        return result

    #: Byte alignment for mmap entries. The AVX2 kernel takes unaligned loads,
    #: but 64-byte alignment keeps every tensor on a cache-line boundary.
    _MMAP_ALIGN = 64

    def save_mmap(
        self,
        data_path: str,
        index_path: str,
        tensor_infos: dict[str, TensorInfo],
    ) -> None:
        """Write quantized arrays to a flat, memory-mappable container.

        ``data_path`` holds each tensor's raw bytes back-to-back at 64-byte
        aligned offsets; ``index_path`` is a small JSON manifest (name, dtype,
        shape, offset, nbytes, quant metadata). ``load_mmap`` maps the data
        file read-only, so weights live in the OS page cache instead of being
        copied into anonymous RAM.

        Both files are written to temporaries and atomically replaced, so a
        crash mid-write cannot leave a half-written cache behind.
        """
        entries: list[dict[str, Any]] = []
        offset = 0
        tmp_data = Path(f"{data_path}.tmp")
        tmp_index = Path(f"{index_path}.tmp")
        try:
            with open(tmp_data, "wb") as handle:
                for name in sorted(tensor_infos):
                    info = tensor_infos[name]
                    if not info.is_quantized or info.meta is None:
                        continue
                    arr = np.ascontiguousarray(info.array)
                    pad = (-offset) % self._MMAP_ALIGN
                    if pad:
                        handle.write(b"\0" * pad)
                        offset += pad
                    handle.write(arr.tobytes(order="C"))
                    entries.append(
                        {
                            "name": name,
                            "dtype": arr.dtype.str,
                            "shape": list(arr.shape),
                            "offset": offset,
                            "nbytes": arr.nbytes,
                            "meta": info.meta.to_dict(),
                        }
                    )
                    offset += arr.nbytes

            doc = {
                "version": 1,
                "data": Path(data_path).name,
                "total_bytes": offset,
                "entries": entries,
            }
            tmp_index.write_text(json.dumps(doc), encoding="utf-8")
            os.replace(tmp_data, data_path)
            os.replace(tmp_index, index_path)
        finally:
            for tmp in (tmp_data, tmp_index):
                if tmp.exists():
                    tmp.unlink()

        logger.info(
            "Quantine: wrote mmap container for %d tensors to %s (%.1f MB)",
            len(entries),
            data_path,
            offset / 1e6,
            extra={"tag": "INFRA"},
        )

    def load_mmap(self, data_path: str, index_path: str) -> dict[str, TensorInfo]:
        """Load quantized arrays as read-only memory maps.

        The arrays are views into ``data_path`` — zero copy, shared across
        processes through the page cache. Callers must treat them as read-only;
        the int8 GEMM kernel only reads the weight buffer.
        """
        doc = json.loads(Path(index_path).read_text(encoding="utf-8"))
        if doc.get("version") != 1:
            raise ValueError(f"Unsupported quant mmap index version: {doc.get('version')!r}")

        entries = doc.get("entries", [])
        result: dict[str, TensorInfo] = {}
        if not entries:
            return result

        size = Path(data_path).stat().st_size
        total = int(doc.get("total_bytes", -1))
        if size < total:
            raise ValueError(f"Truncated quant mmap data: {size} bytes on disk < {total} indexed")

        mapping = np.memmap(data_path, dtype=np.uint8, mode="r")
        for entry in entries:
            offset = int(entry["offset"])
            nbytes = int(entry["nbytes"])
            if offset < 0 or offset + nbytes > size:
                raise ValueError(f"Quant mmap entry out of bounds: {entry['name']}")
            dtype = np.dtype(entry["dtype"])
            arr = mapping[offset : offset + nbytes].view(dtype).reshape(tuple(entry["shape"]))
            meta = QuantMeta.from_dict(entry["meta"])
            result[entry["name"]] = TensorInfo(name=entry["name"], array=arr, meta=meta)
            self._error_report[entry["name"]] = meta

        logger.info(
            "Quantine: mapped %d quantized tensors from %s (%.1f MB, zero copy)",
            len(result),
            data_path,
            total / 1e6,
            extra={"tag": "INFRA"},
        )
        return result

    @staticmethod
    def suggest_format(
        sample_weight: np.ndarray | None = None,
        quality_threshold: float = 0.98,
        min_speed_ratio: float = 0.8,
    ) -> dict[str, Any]:
        """Auto-select the best precision format for the current hardware.

        Benchmarks fp32, int8, and int4 matmul performance on a representative
        weight matrix and returns the format that gives the best speed/quality
        trade-off.

        Without AVX2, int8/int4 numpy matmuls promote to int32/fp32 internally,
        so fp32 is usually fastest on CPU. On GPU with tensor cores, fp16 is
        the best choice (handled by the accelerator's ``set_precision()``).

        Args:
            sample_weight: Float32 weight matrix to benchmark with. If ``None``,
                a random 1024×1024 matrix is used.
            quality_threshold: Minimum cosine similarity to accept a quantized
                format (default 0.98).
            min_speed_ratio: Minimum throughput ratio vs the fastest format to
                still be considered (default 0.8 = 80% of peak).

        Returns:
            dict with keys:
            - ``format``: ``"fp32"``, ``"int8"``, or ``"int4"``
            - ``bits``: 32, 8, or 4
            - ``reason``: human-readable explanation
            - ``benchmark``: dict of per-format timing/quality
        """
        import time

        if sample_weight is None:
            w = np.random.randn(1024, 1024).astype(np.float32)
        else:
            w = np.asarray(sample_weight, dtype=np.float32)
            if w.ndim == 1:
                w = w.reshape(-1, 1)

        results: dict[str, dict[str, Any]] = {}

        # Benchmark helper: 20 matmuls, return avg time
        def _bench(weight: np.ndarray) -> float:
            x = np.random.randn(1, weight.shape[0]).astype(np.float32)
            t0 = time.perf_counter()
            for _ in range(20):
                x @ weight
            return (time.perf_counter() - t0) / 20

        # Check AVX2 availability
        try:
            from domain.infrastructure._internal.quant_core.wrapper import HAS_AVX2

            has_avx2 = bool(HAS_AVX2)
        except Exception:
            has_avx2 = False

        # fp32 baseline
        t_fp32 = _bench(w)
        results["fp32"] = {
            "time_s": t_fp32,
            "throughput": 1.0 / max(t_fp32, 1e-10),
            "cosine_sim": 1.0,
            "bits": 32,
        }

        # int8: quantize → matmul with recovered weights
        flat = w.flatten()
        max_abs = max(np.max(np.abs(flat)), 1e-10)
        scale_i8 = max_abs / 127.0
        w_i8 = encode_round_div(w, scale_i8, -128, 127).astype(np.int8)
        w_i8_fp32 = w_i8.astype(np.float32) * scale_i8
        t_i8 = _bench(w_i8_fp32)
        cos8 = float(_cosine_similarity(flat, w_i8_fp32.flatten()))
        results["int8"] = {
            "time_s": t_i8,
            "throughput": 1.0 / max(t_i8, 1e-10),
            "cosine_sim": cos8,
            "bits": 8,
        }

        # int4: quantize → dequantize → matmul
        # int4 uses the engine grid: divisor 8 (scale = max_abs / 8)
        scale_i4 = max_abs / 8.0
        q_i4 = encode_round_div(flat, scale_i4, -8, 7).astype(np.int8)
        packed = _pack_int4(q_i4)
        w_i4_fp32 = _dequantize(packed, scale_i4, 0, 4, w.shape, signed=True)
        t_i4 = _bench(w_i4_fp32)
        cos4 = float(_cosine_similarity(flat, w_i4_fp32.flatten()))
        results["int4"] = {
            "time_s": t_i4,
            "throughput": 1.0 / max(t_i4, 1e-10),
            "cosine_sim": cos4,
            "bits": 4,
        }

        # Pick best format
        best = "fp32"
        best_tp = results["fp32"]["throughput"]

        for fmt in ("int8", "int4"):
            r = results[fmt]
            if (
                r["cosine_sim"] >= quality_threshold
                and r["throughput"] >= best_tp * min_speed_ratio
            ):
                if r["throughput"] > best_tp:
                    best = fmt
                    best_tp = r["throughput"]

        return {
            "format": best,
            "bits": results[best]["bits"],
            "reason": (
                f"Selected {best} (bits={results[best]['bits']}) "
                f"fp32={results['fp32']['time_s'] * 1000:.2f}ms "
                f"int8={results['int8']['time_s'] * 1000:.2f}ms cos={results['int8']['cosine_sim']:.4f} "
                f"int4={results['int4']['time_s'] * 1000:.2f}ms cos={results['int4']['cosine_sim']:.4f}"
                f"{' avx2=1' if has_avx2 else ''}"
            ),
            "benchmark": results,
        }


# ══════════════════════════════════════════════════════════════════════════════
# int4 packing / unpacking — implemented in quant_core.numeric, re-exported
# above as _pack_int4 / _unpack_int4 (tests + slonet/wrapper import them here)
# ══════════════════════════════════════════════════════════════════════════════


def _dequantize(
    quantized: np.ndarray,
    scale: float,
    zero_point: int,
    bits: int,
    original_shape: tuple[int, ...],
    signed: bool = True,
) -> np.ndarray:
    """Dequantize integer array to float32.

    For symmetric mode (zero_point=0): result = quantized * scale
    For asymmetric mode: result = (quantized - zero_point) * scale

    Handles both int8 (one value per byte) and packed int4 (two values per byte).

    Args:
        quantized: quantized integer array (int8 or packed int4)
        scale: quantization scale
        zero_point: quantization zero point
        bits: 8 or 4
        original_shape: shape to reshape result to
        signed: for int4 unpacking, True for symmetric ([-8,7]), False for asymmetric ([0,15])
    """
    flat = quantized.flatten()

    if bits == 4:
        # Unpack int4 first
        n_original = int(np.prod(original_shape))
        flat = _unpack_int4(flat, n_original, signed=signed)

    if isinstance(scale, np.ndarray):
        # Per-channel scale: one scale per output row (N, K array).
        s = scale.reshape(-1, 1).astype(np.float32)
        if bits == 4:
            # Packed int4 was unpacked into `flat` above — reshape to the
            # original (N, K) grid before applying the per-row scale.
            # Rows are padded to an even width when packed, so an odd K needs
            # per-row unpacking: a flat unpack would truncate the last row's
            # pad nibble and shift every following value (pre-existing bug).
            k = original_shape[-1]
            if quantized.ndim == 2 and quantized.shape[-1] * 2 != k:
                # Packed rows are padded to an even width, so an odd 2-D K needs
                # per-row unpacking; a flat unpack would truncate the last row's
                # pad nibble and shift every following value (pre-existing bug).
                # 1-D packing pads once at the end, so the flat path is correct.
                rows = [
                    _unpack_int4(quantized[i].reshape(-1), k, signed=signed)
                    for i in range(quantized.shape[0])
                ]
                grid = np.stack(rows).astype(np.float32)
            else:
                grid = flat.reshape(original_shape).astype(np.float32)
        else:
            grid = quantized if quantized.ndim >= 2 else quantized.reshape(original_shape)
            grid = grid.astype(np.float32)
        return dequant_zp(grid, s, zero_point)

    # Symmetric (zero_point == 0) and asymmetric share one decode — subtracting
    # an exact 0 never changes float bits, so this is bit-identical to the old
    # `flat.astype(np.float32) * scale` fast path.
    return dequant_zp(flat, scale, zero_point).reshape(original_shape)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two flat arrays.

    Returns 1.0 for identical vectors, 0.0 for orthogonal, -1.0 for opposite.
    Returns 1.0 if both vectors are zero (vacuously similar).
    """
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)

    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)

    if norm_a < 1e-10 and norm_b < 1e-10:
        return 1.0  # both zero — vacuously similar
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0  # one zero, one not

    return float(np.dot(a_flat, b_flat) / (norm_a * norm_b))


def quantize_state_dict(
    state_dict: dict[str, np.ndarray],
    bits: int = 8,
    mode: str = "symmetric",
    clip_percentile: float | None = None,
) -> dict[str, TensorInfo]:
    """Quantize an entire state dict.

    Args:
        state_dict: name → float32 array
        bits: 8 or 4
        mode: "symmetric" or "asymmetric"
        clip_percentile: outlier clipping percentile

    Returns:
        Dict mapping name → TensorInfo (quantized or original)
    """
    engine = Quantine(bits=bits, mode=mode, clip_percentile=clip_percentile)
    result = {}
    for name, arr in state_dict.items():
        result[name] = engine.quantize(name, arr)

    # Log summary
    summary = engine.summary()
    if summary["tensors"] > 0:
        logger.info(
            "quantize_state_dict: %d tensors, avg_mse=%.6f, avg_cosine=%.4f, worst=%s",
            summary["tensors"],
            summary["avg_mse"],
            summary["avg_cosine_sim"],
            summary["worst_tensor"],
            extra={"tag": "INFRA"},
        )

    return result


# ══════════════════════════════════════════════════════════════════════════════
# Quantized matmul kernels (int8 GEMM for real speedup)
# ══════════════════════════════════════════════════════════════════════════════


def quantize_activation(
    x: np.ndarray,
    scale: float,
    zero_point: int = 0,
) -> np.ndarray:
    """Quantize a float32 activation to int8.

    Uses the weight's scale for symmetric quantization (weight-only quantization).
    This avoids needing a separate activation scale — the weight scale acts as
    the shared quantization grid.

    Args:
        x: float32 activation array (any shape)
        scale: quantization scale (from the weight's QuantMeta)
        zero_point: quantization zero point (0 for symmetric)

    Returns:
        int8 array with same shape
    """
    if zero_point == 0:
        return encode_round_div(x, scale, -128, 127).astype(np.int8)
    else:
        return encode_round_div_zp(x, scale, zero_point, -128, 127).astype(np.int8)


# ── KV-cache quantize/dequantize fast path ─────────────────────────────────
#
# In decode these run 48×/token on tiny slices ((1,1,2,64) ints in, full
# cache out) where numpy's ufunc-chain + axis-reduction dispatch costs ~16µs
# and ~8µs respectively — ~1ms/token of interpreter overhead. A compiled
# kernel does the identical arithmetic elementwise (same f32 divisions,
# round-half-to-even, clip bounds → bit-identical output) in ~2-3µs.
# Built lazily; any shape/dtype/contiguity outside the fast-path contract
# falls back to the numpy implementation below.

_nb_kv_kernels = None


def _get_nb_kv_kernels():
    """Return (quantize_fn, dequantize_fn) or (None, None) when numba is
    unavailable. Failures degrade to the numpy path, never raise.

    The value IS the ready-test (``is not None``) — a separate built-flag
    would be published before the value exists, and concurrent callers
    would unpack None (card 20261125_123719). ``(None, None)`` is non-None,
    so a numba failure stays cached instead of rebuilding per call."""
    global _nb_kv_kernels
    if _nb_kv_kernels is not None:
        return _nb_kv_kernels
    try:
        from numba import njit

        @njit(cache=True)
        def _qk(x):
            B, T, KH, E = x.shape
            out = np.empty(x.shape, dtype=np.int8)
            scale = np.empty((B, T, KH, 1), dtype=np.float32)
            for b in range(B):
                for t in range(T):
                    for kh in range(KH):
                        m = np.float32(0.0)
                        for e in range(E):
                            v = x[b, t, kh, e]
                            a = v if v >= np.float32(0.0) else -v
                            if a > m:
                                m = a
                        if m > np.float32(0.0):
                            s = m / np.float32(127.0)
                        else:
                            s = np.float32(1.0) / np.float32(127.0)
                        scale[b, t, kh, 0] = s
                        for e in range(E):
                            q = np.rint(x[b, t, kh, e] / s)
                            if q < np.float32(-128.0):
                                q = np.float32(-128.0)
                            elif q > np.float32(127.0):
                                q = np.float32(127.0)
                            out[b, t, kh, e] = np.int8(q)
            return out, scale

        @njit(cache=True)
        def _dq(x, scale):
            B, T, KH, E = x.shape
            out = np.empty(x.shape, dtype=np.float32)
            for b in range(B):
                for t in range(T):
                    for kh in range(KH):
                        s = scale[b, t, kh, 0]
                        for e in range(E):
                            out[b, t, kh, e] = x[b, t, kh, e] * s
            return out

        _nb_kv_kernels = (_qk, _dq)
    except Exception:  # numba missing/broken → numpy path
        _nb_kv_kernels = (None, None)
    return _nb_kv_kernels


def quantize_kv_tensor(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-token, per-head symmetric int8 quantization for KV cache entries.

    Each (token, head) vector of the input is quantized with its own scale so
    the cache can be stored as int8 (4x less memory than float32) and
    dequantized exactly with a broadcast multiply.

    Args:
        x: float32 array of shape ``(B, T, K_H, E)`` — K or V for a block.

    Returns:
        Tuple of ``(x_int8, scale)`` where ``x_int8`` has shape
        ``(B, T, K_H, E)`` (int8) and ``scale`` has shape ``(B, T, K_H, 1)``
        (float32).         Dequantization is ``x_int8.astype(np.float32) * scale``.
        Zero vectors use a guard scale of ``1/127`` so no division by zero
        occurs and the row quantizes to zero (dequantizing returns zero).
    """
    if x.ndim == 4 and x.dtype == np.float32 and x.flags.c_contiguous and x.size <= 262144:
        qk, _ = _get_nb_kv_kernels()
        if qk is not None:
            return qk(x)
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    safe_max = np.where(max_abs > 0.0, max_abs, np.float32(1.0))
    scale = (safe_max / np.float32(127.0)).astype(np.float32)
    x_int8 = encode_round_div(x, scale, -128, 127).astype(np.int8)
    return x_int8, scale


def dequantize_kv_tensor(x_int8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize an int8 KV cache tensor back to float32.

    Args:
        x_int8: int8 array of shape ``(B, T, K_H, E)``.
        scale: float32 scale array of shape ``(B, T, K_H, 1)`` produced by
            :func:`quantize_kv_tensor`.

    Returns:
        float32 array of shape ``(B, T, K_H, E)``.
    """
    if (
        x_int8.ndim == 4
        and x_int8.dtype == np.int8
        and x_int8.flags.c_contiguous
        and isinstance(scale, np.ndarray)
        and scale.dtype == np.float32
        and scale.flags.c_contiguous
        and x_int8.size <= 262144
    ):
        _, dq = _get_nb_kv_kernels()
        if dq is not None:
            return dq(x_int8, scale)
    return dequant_zp(x_int8, scale, 0)


def _ensure_2d_packed(b_packed: np.ndarray, orig_k: int) -> np.ndarray:
    """Reshape packed int4 array from 1D ``(N * K // 2,)`` to 2D ``(N, K // 2)``."""
    if b_packed.ndim == 1:
        n = b_packed.shape[0] * 2 // orig_k
        return b_packed.reshape(n, orig_k // 2)
    return b_packed


def int4_matmul(
    a: np.ndarray,
    b_packed: np.ndarray,
    a_scale: float,
    b_scale: float,
    orig_k: int,
    a_zero_point: int = 0,
    b_zero_point: int = 0,
) -> np.ndarray:
    """INT4 × INT8 matrix multiplication with float32 output.

    ``b_packed`` is a uint8 array storing two signed int4 values per byte
    (low nibble = even index, high nibble = odd index). May be 1D
    ``(N * K // 2,)`` or 2D ``(N, K // 2)``.

    Uses AVX2 C extension if available, otherwise falls back to
    unpack→int8→numpy.

    Args:
        a: int8 matrix (M, K) — activations
        b_packed: uint8 array — packed int4 weights (1D or 2D)
        a_scale: quantization scale for a
        b_scale: quantization scale for b
        orig_k: original (unpacked) dimension K
        a_zero_point: zero point for a (0 for symmetric)
        b_zero_point: zero point for b (0 for symmetric)

    Returns:
        float32 result matrix (M, N)
    """
    b_packed = _ensure_2d_packed(b_packed, orig_k)
    if a_zero_point == 0 and b_zero_point == 0:
        accum = _c_matmul_int4(a, b_packed, orig_k)
        return accum.astype(np.float32) * (a_scale * b_scale)
    else:
        # Vectorized unpack: nibble split across the whole packed array
        # (low nibble = even index, high nibble = odd index), sign-extended
        # with (nib ^ 8) - 8 — identical to the C kernel's signed layout.
        N = b_packed.shape[0]
        b_unpacked = _unpack_int4(b_packed.ravel(), N * orig_k, signed=True).reshape(N, orig_k)
        return int8_matmul(a, b_unpacked, a_scale, b_scale, a_zero_point, b_zero_point)


def int8_matmul(
    a: np.ndarray,
    b: np.ndarray,
    a_scale: float,
    b_scale: float | np.ndarray,
    a_zero_point: int = 0,
    b_zero_point: int = 0,
) -> np.ndarray:
    """INT8 matrix multiplication with float32 output.

    Computes: result = a_dequantized @ b_dequantized.T
    where a is (M, K) and b is (N, K) — weight is stored transposed.

    For symmetric quantization (zero_point=0):
        result_fp32 = (a_int8 @ b_int8.T) * a_scale * b_scale

    ``b_scale`` may be a per-channel ``(N,)`` array — one scale per output
    row of ``b`` — which broadcasts against the ``(M, N)`` result.

    Args:
        a: int8 matrix (M, K) — activations
        b: int8 matrix (N, K) — weights (stored transposed, as produced by Quantine)
        a_scale: scale for matrix a
        b_scale: scale for matrix b (float or per-row ``(N,)`` array)
        a_zero_point: zero point for a (0 for symmetric)
        b_zero_point: zero point for b (0 for symmetric)

    Returns:
        float32 result matrix (M, N)
    """
    # Int32 accumulation (avoids overflow for typical sizes)
    if a_zero_point == 0 and b_zero_point == 0:
        # Pure symmetric: result = a @ b.T
        # Use AVX2 C extension if available, else numpy
        accum = _c_matmul(a, b)
        return accum.astype(np.float32) * (a_scale * b_scale)
    else:
        # Asymmetric: need to account for zero points
        a_sum = a.astype(np.int32).sum(axis=-1, keepdims=True)
        b_sum = b.astype(np.int32).sum(axis=-1, keepdims=True)

        accum = _c_matmul(a, b)
        accum = (
            accum
            - a_zero_point * b_sum.T
            - b_zero_point * a_sum
            + a.shape[-1] * a_zero_point * b_zero_point
        )
        return accum.astype(np.float32) * (a_scale * b_scale)


def quantized_linear(
    x: np.ndarray,
    weight_int8: np.ndarray,
    weight_scale: float | np.ndarray,
    weight_zero_point: int = 0,
    bias: np.ndarray | None = None,
    x_scale: float | None = None,
    x_zero_point: int = 0,
) -> np.ndarray:
    """Quantized linear layer: x @ weight.T + bias.

    Performs:
        1. Quantize x to int8 using x_scale (or weight_scale for weight-only)
        2. int8 × int8 → int32 matmul
        3. Dequantize result to float32
        4. Add bias

    ``weight_scale`` may be a float (per-tensor) or an ``(N,)`` per-output-row
    array (per-channel), in which case each output feature is scaled by its own
    factor after the int8 matmul.

    Args:
        x: float32 input (..., in_features)
        weight_int8: int8 weight matrix (out_features, in_features) — as stored by Quantine
        weight_scale: quantization scale for weight (float or per-row ``(N,)`` array)
        weight_zero_point: zero point for weight
        bias: optional float32 bias (out_features,)
        x_scale: quantization scale for x (if None, uses weight_scale)
        x_zero_point: zero point for x (0 for symmetric)

    Returns:
        float32 output (..., out_features)
    """
    orig_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])  # (M, K)

    # Fused fast path: per-token symmetric W8A8, one C call for
    # quantize → GEMM → dequantize → bias (skips the numpy elementwise
    # passes and the extra int32→float32 round trip).
    if (
        x_scale is None
        and x_zero_point == 0
        and weight_zero_point == 0
        and weight_int8.dtype == np.int8
        and matmul_int8_f32_c is not None
    ):
        fused = matmul_int8_f32_c(x_flat, weight_int8, weight_scale, bias)
        if fused is not None:
            return fused.reshape(orig_shape[:-1] + (weight_int8.shape[0],))

    # Compute activation scale dynamically from x (weight-only quantization)
    if x_scale is not None:
        act_scale = x_scale
    else:
        # Per-token activation scale: one scale per row (token) so each token
        # uses its own dynamic range. A single per-tensor scale (x_max over the
        # whole matrix) degrades W8A8 quality — a few large outlier tokens waste
        # the int8 grid for every other token, and the error compounds across
        # layers. Per-token scaling is standard in LLM int8 inference.
        row_max = np.max(np.abs(x_flat), axis=1, keepdims=True)
        act_scale = np.where(row_max > 0, row_max / 127.0, 1.0)

    # Quantize activation
    x_int8 = quantize_activation(x_flat, act_scale, x_zero_point)

    # INT8 matmul: x_int8 (M, K) @ weight_int8.T (K, N) → (M, N)
    # weight_int8 is (N, K), int8_matmul expects b as (N, K) and does b.T internally
    result = int8_matmul(
        x_int8,
        weight_int8,
        a_scale=act_scale,
        b_scale=weight_scale,
        a_zero_point=x_zero_point,
        b_zero_point=weight_zero_point,
    )

    # Add bias
    if bias is not None:
        result = result + bias

    return result.reshape(orig_shape[:-1] + (weight_int8.shape[0],))


def int4_quantized_linear(
    x: np.ndarray,
    weight_packed: np.ndarray,
    weight_scale: float,
    weight_zero_point: int,
    orig_k: int,
    bias: np.ndarray | None = None,
    x_scale: float | np.ndarray | None = None,
) -> np.ndarray:
    """Quantized linear layer with packed int4 weights: x @ weight.T + bias.

    ``weight_packed`` is (N, K//2) uint8 — two signed int4 values per byte
    (low nibble = even index, high nibble = odd index).

    Uses AVX2 C kernel if available (inline unpack during dot product),
    otherwise falls back to unpack→int8→numpy.

    Args:
        x: float32 input (..., in_features=K)
        weight_packed: uint8 packed int4 weight matrix (out_features=N, K//2)
        weight_scale: quantization scale for weight
        weight_zero_point: zero point for weight (0 for symmetric)
        orig_k: original (unpacked) dimension K
        bias: optional float32 bias (out_features,)

    Returns:
        float32 output (..., out_features)
    """
    orig_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])  # (M, K)

    # Compute activation scale dynamically
    if x_scale is not None:
        act_scale = x_scale
    else:
        # Per-token activation scale (same rationale as quantized_linear —
        # a per-tensor scale wastes the int8 grid on outlier tokens).
        row_max = np.max(np.abs(x_flat), axis=1, keepdims=True)
        act_scale = np.where(row_max > 0, row_max / 127.0, 1.0)

    # Quantize activation to int8
    x_int8 = quantize_activation(x_flat, act_scale, 0)

    # Int4 GEMM
    result = int4_matmul(
        x_int8,
        weight_packed,
        a_scale=act_scale,
        b_scale=weight_scale,
        orig_k=orig_k,
        a_zero_point=0,
        b_zero_point=weight_zero_point,
    )

    if bias is not None:
        result = result + bias

    # Determine number of output features from packed array
    n = weight_packed.shape[0] if weight_packed.ndim == 2 else weight_packed.shape[0] * 2 // orig_k
    return result.reshape(orig_shape[:-1] + (n,))


class QuantizedLinear:
    """Quantized linear layer with pure-numpy forward — no torch dependency.

    Stores the quantized weight data and dequantizes on the fly during
    forward(). Weight memory drops from float32 (4 bytes/elem) to int8
    (1 byte/elem).

    Usage::

        ql = QuantizedLinear.from_linear(original_linear, tensor_info)
        out = ql(x)  # numpy in, numpy out (delegates to forward_numpy)
    """

    def __init__(
        self, weight_int8, scale, zero_point, bias, bits, original_shape, mode="symmetric"
    ):
        self.weight_int8 = np.asarray(weight_int8, dtype=np.int8)
        self.scale = scale if isinstance(scale, np.ndarray) else np.float32(scale)
        self.zero_point = np.int32(zero_point)
        self.bias = np.asarray(bias, dtype=np.float32).copy() if bias is not None else None
        self.bits = bits
        self.original_shape = original_shape
        self.mode = mode
        self._dequantized_cache = None

    @classmethod
    def from_linear(cls, linear_module, tensor_info):
        """Create a QuantizedLinear from a quantized nn.Linear module.

        Args:
            linear_module: The original nn.Linear with quantized weight data
            tensor_info: TensorInfo with quantized array + meta
        """
        bias = None
        if hasattr(linear_module, "bias") and linear_module.bias is not None:
            bias = linear_module.bias.data.cpu().numpy().astype(np.float32).copy()
        return cls(
            weight_int8=tensor_info.array,
            scale=tensor_info.meta.scale,
            zero_point=tensor_info.meta.zero_point,
            bias=bias,
            bits=tensor_info.meta.bits,
            original_shape=tensor_info.meta.original_shape,
            mode=tensor_info.meta.mode,
        )

    def dequantize(self):
        """Dequantize the int8 weight back to float32 (cached)."""
        if self._dequantized_cache is not None:
            return self._dequantized_cache
        signed = (self.mode == "symmetric") if self.bits == 4 else True
        w = _dequantize(
            self.weight_int8,
            scale=self.scale,
            zero_point=self.zero_point,
            bits=self.bits,
            original_shape=self.original_shape,
            signed=signed,
        )
        self._dequantized_cache = w
        return w

    def forward_numpy(self, x):
        """Forward pass using numpy (for inference without torch)."""
        w = self.dequantize()
        result = np.matmul(x, w.T)
        if self.bias is not None:
            result = result + self.bias
        return result

    def __call__(self, x):
        """Forward pass — delegates to numpy implementation."""
        return self.forward_numpy(x)
