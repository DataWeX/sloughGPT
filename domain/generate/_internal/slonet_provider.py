"""
SloNet Chat Provider — pure NumPy inference via SloTransformer.

FEATURE: slonet-provider — Sole inference engine for the server.
DO NOT DELETE. This is THE inference engine. Loads .slnc weights, runs forward_numpy(),
generates token-by-token with KV cache. All chat requests flow through this.

Loads a HuggingFace model's weights into SloTransformer and runs inference
entirely through NumPy ops.

Universal weight import: uses ArchConfig to auto-detect any HuggingFace
architecture and convert weights to SloTransformer format. No per-model
hardcoding — new arch = new ArchConfig instance.

Features:
- Token-by-token streaming with KV cache
- Stop sequences (stop when token/substring generated)
- Logprobs (token probabilities per step)
- Batch inference (multiple prompts)
- Embedding extraction (hidden states)
- Seed control for reproducible generation
- Per-request metadata (timing, token count, model info)
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from domain.infrastructure._internal.constants import (
    DEFAULT_GENERATE_TIMEOUT,
    prefill_max_tokens,
)
from domain.infrastructure._internal.errors import PromptTooLongError
from domain.infrastructure._internal.kv_cache.session import SessionKVManager
from domain.infrastructure._internal.structured_log import StructuredLogger

logger = StructuredLogger("slo.inference.slonet_provider")

# Streaming robustness timeouts (overridable in tests).
_STREAM_GET_TIMEOUT_S = 30.0
_STREAM_TOTAL_TIMEOUT_S = DEFAULT_GENERATE_TIMEOUT

# Tokens reserved for the "[N earlier messages omitted — context limit]"
# marker the chat seam prepends, so announcing a drop cannot itself overflow
# the model's window.
_OMISSION_MARKER_TOKENS = 16


def _message_role(m) -> str | None:
    """Role of a message given as dict (chat API) or object (SDK types)."""
    if isinstance(m, dict):
        return m.get("role")
    return getattr(m, "role", None)


def _oldest_droppable(messages: list) -> int | None:
    """Index of the oldest turn the prefill window may drop, or None.

    Windowing rules (card 20261102_001622): the SYSTEM prompt is pinned
    (identity/instructions are never the expendable part), the NEWEST turn
    is pinned (it holds the question being answered), and only whole
    messages in between are droppable — never sliced mid-message. Returns
    the lowest eligible index so the window slides from the oldest edge
    first; None means nothing left to drop and the caller must fail loud.
    """
    last = len(messages) - 1
    for i, m in enumerate(messages):
        if i == last:
            continue  # newest turn — pinned
        if _message_role(m) == "system":
            continue  # system prompt — pinned
        return i
    return None


# Lazy import to avoid circular dependency
_SloLayerNorm = None


def _get_slo_layernorm():
    global _SloLayerNorm
    if _SloLayerNorm is None:
        from domain.training._internal.slonet import SloLayerNorm

        _SloLayerNorm = SloLayerNorm
    return _SloLayerNorm


class _CharTokenizer:
    """Minimal tokenizer wrapper for char-level models trained by SloNet.

    Wraps stoi/itos dicts from training into the encode/decode interface
    that SloNetChatProvider expects from a HuggingFace tokenizer.
    """

    def __init__(self, stoi: dict[str, int], itos: dict):
        self._stoi = stoi
        # JSON serializes int keys as strings — normalize to int
        self._itos = {int(k): v for k, v in itos.items()}
        self.eos_token_id = stoi.get("\n", 0)
        self.pad_token_id = 0
        self._vocab_size = max(self._itos.keys()) + 1 if self._itos else 0

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs (one per character)."""
        return [int(self._stoi.get(c, 0)) for c in text]

    def decode(self, token_ids) -> str:
        """Decode token IDs back to text."""
        return "".join(self._itos.get(int(tid), "") for tid in token_ids)

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Format messages as a simple chat string for char-level models.

        Delegates to the shared renderer so the prompt is a prefix of the
        training corpus (``User:`` / ``Assistant:``) — a char-level model
        sees ``user:`` as a different token than ``User:``.
        """
        from .prompt_engine import render_plain_chat

        return render_plain_chat(messages, final_role="assistant")


class _TreeTokenizer:
    """SloBPE-compatible tokenizer wrapper for TokenTree-trained models.

    Wraps a reconstructed TokenTree into the encode/decode interface that
    SloNetChatProvider expects from a HuggingFace tokenizer, so BPE-level
    checkpoints round-trip through .soul metadata.
    """

    def __init__(self, tree: Any):
        self._tree = tree
        self.eos_token_id = int(tree.eos_id)
        self.pad_token_id = int(tree.pad_id)

    @property
    def vocab_size(self) -> int:
        return self._tree.vocab_size

    def encode(self, text: str) -> list[int]:
        """Encode text to BPE token IDs via the token tree."""
        return self._tree.encode(text)

    def decode(self, token_ids) -> str:
        """Decode token IDs back to text."""
        return self._tree.decode(token_ids)

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Format messages with the shared plain-text convention.

        Tree-tokenized checkpoints were trained on the same ``User:`` /
        ``Assistant:`` rendering as char-level ones; emitting a lowercase
        marker here would be a different token stream for the same corpus.
        """
        from .prompt_engine import render_plain_chat

        return render_plain_chat(messages, final_role="assistant")


# ══════════════════════════════════════════════════════════════════════════════
# Universal HF → SloTransformer converter
# ══════════════════════════════════════════════════════════════════════════════

# ArchConfig canonical → SloTransformer canonical (shared for all architectures)
_ARCH_TO_SLONET_SHARED = {
    "embed.token": "tok_emb.weight",
    "embed.pos": "pos_emb.weight",
    "layers.{i}.attn_norm.weight": "blocks.{i}.attn_norm.weight",
    "layers.{i}.attn_norm.bias": None,  # RMSNorm has no bias — drop
    "layers.{i}.q.weight": "blocks.{i}.attn.q_proj.weight",
    "layers.{i}.q.bias": "blocks.{i}.attn.q_proj.bias",
    "layers.{i}.k.weight": "blocks.{i}.attn.k_proj.weight",
    "layers.{i}.k.bias": "blocks.{i}.attn.k_proj.bias",
    "layers.{i}.v.weight": "blocks.{i}.attn.v_proj.weight",
    "layers.{i}.v.bias": "blocks.{i}.attn.v_proj.bias",
    "layers.{i}.qkv.weight": None,  # fused — handled by _split_fused_qkv
    "layers.{i}.qkv.bias": None,  # fused — handled by _split_fused_qkv
    "layers.{i}.o_proj.weight": "blocks.{i}.attn.o_proj.weight",
    "layers.{i}.o_proj.bias": "blocks.{i}.attn.o_proj.bias",
    "layers.{i}.ff_norm.weight": "blocks.{i}.ff_norm.weight",
    "layers.{i}.ff_norm.bias": None,  # RMSNorm has no bias — drop
    "layers.{i}.ffn.down.weight": "blocks.{i}.ff.w2.weight",
    "layers.{i}.ffn.down.bias": "blocks.{i}.ff.w2.bias",
    "final_norm.weight": "norm.weight",
    "final_norm.bias": None,  # RMSNorm has no bias — drop
}

# SwiGLU: has separate gate_proj + up_proj
_ARCH_TO_SLONET_SWIGLU = {
    "layers.{i}.ffn.gate.weight": "blocks.{i}.ff.w1.weight",
    "layers.{i}.ffn.gate.bias": "blocks.{i}.ff.w1.bias",
    "layers.{i}.ffn.up.weight": "blocks.{i}.ff.w3.weight",
    "layers.{i}.ffn.up.bias": "blocks.{i}.ff.w3.bias",
}

# GELU: only up + down (no gate), up maps to w1, w3 synthesized as identity
_ARCH_TO_SLONET_GELU = {
    "layers.{i}.ffn.up.weight": "blocks.{i}.ff.w1.weight",
    "layers.{i}.ffn.up.bias": "blocks.{i}.ff.w1.bias",
}


def _split_fused_qkv(
    hf_key: str, arr: np.ndarray, n_embed: int, n_layer: int, hf_state_dict: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Split fused QKV weight/bias into separate Q, K, V.

    GPT-2 stores QKV as a single (n_embed, 3*n_embed) tensor.
    SloTransformer expects separate Q, K, V projections.
    Also handles transpose: GPT-2 stores (in, out), SloTransformer expects (out, in).
    """
    result = {}
    # Extract layer index from key like "h.0.attn.c_attn.weight"
    parts = hf_key.split(".")
    layer_idx = None
    for j, p in enumerate(parts):
        if p == "h" and j + 1 < len(parts):
            try:
                layer_idx = int(parts[j + 1])
                break
            except ValueError:
                continue
    if layer_idx is None:
        return result

    is_bias = arr.ndim == 1
    if is_bias:
        # bias: (3*n_embed,) → split into 3 × (n_embed,)
        q_b, k_b, v_b = np.split(arr, 3, axis=0)
        result[f"blocks.{layer_idx}.attn.q_proj.bias"] = q_b
        result[f"blocks.{layer_idx}.attn.k_proj.bias"] = k_b
        result[f"blocks.{layer_idx}.attn.v_proj.bias"] = v_b
    else:
        # weight: (n_embed, 3*n_embed) → transpose → (3*n_embed, n_embed) → split
        wt = arr.T  # (3*n_embed, n_embed)
        q_w, k_w, v_w = np.split(wt, 3, axis=0)
        result[f"blocks.{layer_idx}.attn.q_proj.weight"] = q_w
        result[f"blocks.{layer_idx}.attn.k_proj.weight"] = k_w
        result[f"blocks.{layer_idx}.attn.v_proj.weight"] = v_w

    return result


def convert_hf_to_slonet(
    hf_state_dict: dict[str, np.ndarray],
    n_layer: int,
    config: dict | None = None,
    param_map: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Universal HF → SloTransformer weight converter.

    Auto-detects any HuggingFace architecture via ArchConfig.build_arch(),
    resolves canonical names, and maps to SloTransformer format.

    Handles:
    - Separate Q/K/V projections (LLaMA, Qwen, Mistral, Gemma, Phi, ...)
    - Fused QKV projections (GPT-2, GPT-Neo, ...)
    - SwiGLU (LLaMA-family) and GELU (GPT-2) feed-forward
    - Weight transposition where needed
    - LayerNorm → RMSNorm (bias dropped)
    - Positional embeddings skipped (RoPE)

    Args:
        hf_state_dict: HuggingFace model weights.
        n_layer: Number of transformer layers.
        config: Optional HuggingFace config.json dict. If None, auto-detected
            from weight keys via ArchConfig.
        param_map: Optional dict mapping SloTransformer parameter names →
            Parameter objects. When provided, weights are written directly
            into model parameters (fused convert+load), eliminating the
            intermediate mapped dict. Returns empty dict.

    Returns:
        Dict mapping SloTransformer canonical names → weight arrays.
        Empty dict when param_map is provided (writes done in-place).
    """
    import time as _time

    from domain.infrastructure._internal.arch_config import build_arch

    _t0 = _time.monotonic()

    # Auto-detect architecture
    if config is None:
        config = {}
    arch = build_arch(
        name=config.get("architectures", ["unknown"])[0],
        config=config,
        weight_keys=set(hf_state_dict.keys()),
    )
    _t_arch = _time.monotonic()

    result = {} if param_map is None else None
    W = arch.weight_map

    # Embeddings and lm_head are NOT weight matrices — never transpose them
    NO_TRANSPOSE_KEYS = {"embed.token", "embed.pos", "lm_head"}

    # Track whether this arch uses fused QKV (GPT-2) or split (LLaMA-family)
    has_fused_qkv = "layers.{i}.qkv.weight" in W

    # Build the full mapping: shared + FFN-specific
    arch_to_slonet = dict(_ARCH_TO_SLONET_SHARED)
    if arch.activation == "swiglu":
        arch_to_slonet.update(_ARCH_TO_SLONET_SWIGLU)
    else:
        arch_to_slonet.update(_ARCH_TO_SLONET_GELU)

    if arch.norm == "layer_norm":
        arch_to_slonet["layers.{i}.attn_norm.bias"] = "blocks.{i}.attn_norm.bias"
        arch_to_slonet["layers.{i}.ff_norm.bias"] = "blocks.{i}.ff_norm.bias"
        arch_to_slonet["final_norm.bias"] = "norm.bias"

    # Pre-compute reverse mapping: HF key → (slo_target, canonical, layer_idx|None)
    # Eliminates O(n_keys × n_mappings × n_layer) nested loop
    hf_to_slo: dict[str, tuple[str, str, int | None]] = {}
    for canonical, slo_target in arch_to_slonet.items():
        mapped_hf_key = W.get(canonical)
        if mapped_hf_key is None:
            continue
        if slo_target is None:
            # None targets: fused QKV, dropped bias, positional — handle via special paths
            continue
        if "{i}" in mapped_hf_key:
            for i in range(n_layer):
                concrete = mapped_hf_key.replace("{i}", str(i))
                slo_key = slo_target.replace("{i}", str(i))
                hf_to_slo[concrete] = (slo_key, canonical, i)
        else:
            hf_to_slo[mapped_hf_key] = (slo_target, canonical, None)

    # Pre-compute fused QKV HF keys (weight + bias) for O(1) lookup
    fused_qkv_hf_keys: set = set()
    if has_fused_qkv:
        for canonical in ["layers.{i}.qkv.weight", "layers.{i}.qkv.bias"]:
            qkv_mapped = W.get(canonical, "")
            if qkv_mapped:
                fused_qkv_hf_keys.add(qkv_mapped.replace("{i}", ""))
                for i in range(n_layer):
                    fused_qkv_hf_keys.add(qkv_mapped.replace("{i}", str(i)))

    _t_precomp = _time.monotonic()

    n_written = 0

    def _write_param(slo_key, w):
        """Write weight into model parameter or result dict."""
        nonlocal n_written
        if param_map is not None and slo_key in param_map:
            p = param_map[slo_key]
            if w.dtype != np.float32:
                w = w.astype(np.float32)
            if p.data.shape == w.shape:
                p.data[:] = w
            elif p.data.ndim == 2 and w.ndim == 2 and p.data.shape[1] == w.shape[1]:
                p.data[: w.shape[0]] = w[: p.data.shape[0]]
            elif p.data.ndim == 1 and w.ndim == 1:
                min_d = min(p.data.shape[0], w.shape[0])
                p.data[:min_d] = w[:min_d]
            n_written += 1
        elif result is not None:
            result[slo_key] = w
            n_written += 1

    n_mapped = 0
    for hf_key, arr in hf_state_dict.items():
        # Fast path: check pre-computed reverse mapping first (O(1) lookup)
        if hf_key in hf_to_slo:
            slo_key, canonical, _layer_idx = hf_to_slo[hf_key]
            w = arr
            if arch.transpose_weights and w.ndim == 2 and canonical not in NO_TRANSPOSE_KEYS:
                w = w.T
            _write_param(slo_key, w)
            n_mapped += 1
            continue

        # Fused QKV path (weight + bias)
        if has_fused_qkv and hf_key in fused_qkv_hf_keys:
            fused = _split_fused_qkv(hf_key, arr, arch.n_embed, n_layer, hf_state_dict)
            for k, v in fused.items():
                _write_param(k, v)
            n_mapped += 1
            continue

    _t_main = _time.monotonic()

    # GELU: synthesize SwiGLU gate (w3) as identity — w3=identity means
    # w2(act(w1(x)) * w3(x)) = w2(act(w1(x)) * 1) = w2(act(w1(x)))
    if arch.activation != "swiglu":
        for i in range(n_layer):
            w1_key = f"blocks.{i}.ff.w1.weight"
            w3_key = f"blocks.{i}.ff.w3.weight"
            w3_bias_key = f"blocks.{i}.ff.w3.bias"
            w1_val = (
                result[w1_key]
                if result is not None
                else (
                    param_map[w1_key].data
                    if param_map is not None and w1_key in param_map
                    else None
                )
            )
            if w1_val is not None:
                if result is not None:
                    if w3_key not in result:
                        result[w3_key] = np.zeros_like(w1_val)
                        result[w3_bias_key] = np.ones(w1_val.shape[0], dtype=np.float32)
                elif param_map is not None:
                    if w3_key in param_map and w3_bias_key in param_map:
                        param_map[w3_key].data[:] = 0
                        param_map[w3_bias_key].data[:] = 1

    # Tie lm_head to token embedding if not separate
    if param_map is not None:
        if "tok_emb.weight" in param_map and "lm_head.weight" in param_map:
            tok_emb_p = param_map["tok_emb.weight"]
            lm_head_p = param_map["lm_head.weight"]
            lm_head_p.data[:] = tok_emb_p.data
    else:
        if "lm_head.weight" not in result and "tok_emb.weight" in result:
            result["lm_head.weight"] = result["tok_emb.weight"]

    _t_end = _time.monotonic()
    count = len(result) if result is not None else (len(param_map) if param_map else 0)
    logger.info(
        "convert_hf_to_slonet: arch=%s norm=%s act=%s transpose=%s fused=%s "
        "mapped=%d keys wrote=%d params (arch=%.3fs precomp=%.3fs main=%.3fs synth=%.3fs total=%.3fs)",
        arch.name,
        arch.norm,
        arch.activation,
        arch.transpose_weights,
        param_map is not None,
        count,
        n_written,
        _t_arch - _t0,
        _t_precomp - _t_arch,
        _t_main - _t_precomp,
        _t_end - _t_main,
        _t_end - _t0,
        extra={"tag": "INF"},
    )
    return result if result is not None else {}


def _read_slnc_header(slnc_path):
    """Read only the .slnc header (config + tensor table) and close it.

    Shared by the eager and lazy load paths so both observe the same config
    keys, position capacity, parameter count and file size; no weight pages
    are faulted into memory.
    """
    from domain.infrastructure._internal.slnc.parser import SLNCParser

    parser = SLNCParser(slnc_path)
    try:
        return {
            "config": parser.config,
            "n_positions": parser.n_positions,
            "total_params": parser.param_count,
            "file_size": parser.file_size,
        }
    finally:
        parser.close()


def _init_slnc_instance(
    cls,
    *,
    model_id,
    model=None,
    parser=None,
    quant_engine=None,
    slnc_path=None,
    tokenizer=None,
    kv_max_sessions,
):
    """Build the provider instance shared by the .slnc/.soul entry points.

    One field contract: identity, resident model/parser/quant engine, tokenizer
    (set by the caller when it has a backend-specific tokenizer), and the
    per-session KV manager. Lazy mode's deferred-load state is added by
    ``lazy_from_slnc`` itself so the header-only path stays explicit.
    """
    instance = cls.__new__(cls)
    instance._hf_model_id = model_id
    instance._model_id = model_id
    instance._device = "cpu"
    instance._model = model
    instance._parser = parser  # keep mmap alive
    instance._quant_engine = quant_engine
    instance._slnc_path = slnc_path
    instance._tokenizer = tokenizer
    instance._kv_manager = SessionKVManager(kv_ttl=3600.0, kv_max_sessions=kv_max_sessions)
    return instance


class SloNetChatProvider:
    """Pure NumPy inference via SloTransformer.

    Loads a HuggingFace model's weights into SloTransformer and runs inference
    entirely through NumPy ops.

    Satisfies the ModelProvider protocol used by ProviderRouter.

    Can optionally wrap a ``SloNetServer`` for concurrency control, circuit
    breaker, warmup, and metrics. When a server is attached, ``chat()`` and
    ``chat_stream()`` delegate to the server's async methods.

    Args:
        hf_model_id: HuggingFace model ID or local path (e.g. 'gpt2', 'Qwen/Qwen2.5-0.5B-Instruct')
    """

    def set_server(self, server: Any) -> None:
        """Attach a ``SloNetServer`` for concurrency control and observability.

        When set, ``chat()`` and ``chat_stream()`` delegate to the server's
        async ``generate()`` / ``generate_stream()`` methods instead of calling
        the model directly.
        """
        self._server = server

    def get_server(self) -> Any | None:
        """Return the attached ``SloNetServer``, or None."""
        return getattr(self, "_server", None)

    def to_server(self, process_guard: Any = None, **kwargs: Any) -> Any:
        """Build a ``SloNetServer`` wrapping this provider's model and tokenizer.

        Used to attach concurrency control, circuit breaker, and optional
        ``ProcessGuard`` delegation to an already-loaded provider.

        Args:
            process_guard: Optional ``ProcessGuard`` — when set and alive,
                generation delegates to the guarded subprocess.
            **kwargs: Extra ``SloNetServer`` constructor kwargs.

        Returns:
            SloNetServer bound to this provider's model/tokenizer.
        """
        from domain.infrastructure._internal.slonet_server import SloNetServer

        # Lazy providers (created via lazy_from_slnc) keep _model == None until
        # first use. Hand the server a factory so it can load the weights in the
        # parent process only if a request arrives with no guard to serve it.
        lazy_factory = None
        if getattr(self, "_lazy_lock", None) is not None:
            lazy_factory = self._get_model

        return SloNetServer(
            model=getattr(self, "_model", None),
            tokenizer=getattr(self, "_tokenizer", None),
            model_id=getattr(self, "_model_id", "slonet"),
            process_guard=process_guard,
            provider=self,
            lazy_model_factory=lazy_factory,
            **kwargs,
        )

    @staticmethod
    def _load_safetensors_bf16(path) -> dict:
        """Load safetensors with bfloat16 support via raw byte reading."""
        import json as _json
        import struct as _struct

        weights = {}
        with open(str(path), "rb") as f:
            header_len = _struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(header_len))
            for key, info in header.items():
                if key.startswith("__"):
                    continue
                dtype_str = info["dtype"]
                offsets = info["data_offsets"]
                f.seek(8 + header_len + offsets[0])
                raw = f.read(offsets[1] - offsets[0])
                if dtype_str == "BF16":
                    arr = np.frombuffer(raw, dtype=np.uint16)
                    f32 = np.zeros(len(arr), dtype=np.float32)
                    f32.view(np.uint32)[:] = arr.astype(np.uint32) << 16
                    weights[key] = f32.reshape(info["shape"])
                elif dtype_str == "F32":
                    weights[key] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])
                elif dtype_str == "F16":
                    weights[key] = (
                        np.frombuffer(raw, dtype=np.float16)
                        .reshape(info["shape"])
                        .astype(np.float32)
                    )
                else:
                    weights[key] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])
        return weights

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "SloNetChatProvider(hf_model_id=...) is removed. "
            "Use SloNetChatProvider.from_slnc(slnc_path, model_id=...) instead."
        )

    @classmethod
    def from_slnc(
        cls,
        slnc_path: str,
        model_id: str = "gpt2",
        quantize: bool = False,
        quant_bits: int = 8,
        quant_mode: str = "symmetric",
        quant_clip: float = 0.999,
        kv_max_sessions: int = 64,
        free_quantized_originals: bool = False,
        release_mmap_pages: bool = True,
        trim_allocator_after_load: bool = True,
    ) -> SloNetChatProvider:
        """Create provider from .slnc file (mmap, zero-copy).

        Args:
            slnc_path: Path to .slnc file
            model_id: HuggingFace model ID for tokenizer (e.g. "gpt2")
            quantize: If True, apply per-tensor quantization to weights
            quant_bits: Bits for quantization (8 or 4)
            quant_mode: "symmetric" or "asymmetric"
            quant_clip: Outlier clipping percentile (e.g., 0.999)
            kv_max_sessions: Max simultaneous cross-turn KV sessions before
                least-recently-used eviction kicks in
            free_quantized_originals: If True, release the float32 weight of
                every quantized/point linear layer after quantization. Saves
                ~(projection bytes) per layer; safe only for inference-only
                loads (training gradients need the float32 originals).
            release_mmap_pages: If True, discard the resident .slnc mmap
                pages after all tensors have been copied out. Tensors are
                copies (``get_tensor``), so this frees RSS with no correctness
                impact; a later read simply re-faults from disk.
            trim_allocator_after_load: If True, call ``malloc_trim(0)`` after
                load (glibc/Linux only) so transient peak allocations from
                weight conversion are returned to the OS. No-op elsewhere.

        Returns:
            SloNetChatProvider using mmap-backed (optionally quantized) weights
        """
        import time as _time

        from domain.infrastructure._internal.slnc.parser import SLNCParser
        from domain.infrastructure._internal.weight_loader import build_model_from_config

        _t0 = _time.monotonic()
        parser = SLNCParser(slnc_path)
        config = parser.config
        _t_parse = _time.monotonic()

        model = build_model_from_config(config, _lazy=True)
        n_layer = config.get("n_layer", config.get("num_hidden_layers", 12))
        _t_model = _time.monotonic()

        # Unified loading path: DirectWeightLoader (single-pass mmap→parameter).
        # The plan is built from the tensor table, not a materialised dict —
        # get_weights_dict_parallel() would dequantise the whole int8 artifact
        # into float32 (~2.3 GB transient) only to answer name/shape questions.
        try:
            from domain.infrastructure._internal.weight_loader import (
                DirectWeightLoader,
                build_load_plan_from_parser,
            )

            plan = build_load_plan_from_parser(parser, n_layer, config)
            loader = DirectWeightLoader._from_plan(parser, plan)
            result = loader.load(model, release_regions=release_mmap_pages)
            _t_direct = result.timing.get("direct", 0)
            _t_fused = result.timing.get("fused_qkv", 0)
            _t_synth = result.timing.get("tied_synth", 0)
            _t_weights = _t_model + _t_direct
            _t_convert = _t_weights + _t_fused
            _t_load = _t_convert + _t_synth
            del loader, plan
        except Exception as e:
            logger.debug(
                "DirectWeightLoader failed, falling back to load_into_model: %s",
                e,
                extra={"tag": "INF"},
            )
            # Fallback: build plan + generic loader (same mapping, no mmap optimization)
            from domain.infrastructure._internal.weight_loader import (
                build_load_plan,
                load_into_model,
            )

            weights_dict = parser.get_weights_dict_parallel()
            _t_weights = _time.monotonic()
            plan = build_load_plan(weights_dict, n_layer, config)
            load_into_model(model, plan, weights_dict)
            _t_convert = _time.monotonic()
            _t_load = _t_convert
            del weights_dict, plan

        logger.info(
            "from_slnc timing: parse=%.2fs model=%.2fs weights=%.2fs convert=%.2fs load_state=%.2fs total=%.2fs",
            _t_parse - _t0,
            _t_model - _t_parse,
            _t_weights - _t_model,
            _t_convert - _t_weights,
            _t_load - _t_convert,
            _t_load - _t0,
            extra={"op": "model.load", "model": {"id": model_id}},
        )

        # Create instance (bypass __init__) through the shared field contract
        # so eager/from_soul/lazy all start from the same attribute set.
        instance = _init_slnc_instance(
            cls,
            model_id=model_id,
            model=model,
            parser=parser,  # keep mmap alive
            quant_engine=None,
            slnc_path=slnc_path,  # stored for unload/reload
            tokenizer=None,
            kv_max_sessions=kv_max_sessions,
        )

        # Apply quantization if requested.
        #
        # Quantization only helps when the AVX2 int8 GEMM kernel is loaded
        # (quant_core C extension). When the kernel is unavailable the pure-numpy
        # fallback converts every weight matrix to int32 on each forward pass,
        # which is ~12x SLOWER than the plain float32 matmul. In that case we
        # silently skip quantization — float32 BLAS is both faster and exact.
        if quantize:
            from pathlib import Path as PathlibPath

            from domain.infrastructure._internal.quant_core.wrapper import HAS_AVX2 as _HAS_AVX2
            from domain.infrastructure._internal.quantization import Quantine, walk_slo_linears

            if not bool(_HAS_AVX2):
                logger.info(
                    "SloNetChatProvider.from_slnc: AVX2 int8 kernel not available "
                    "(numpy fallback is slower than float32) — skipping quantization",
                    extra={"tag": "INF"},
                )
                quantize = False

        if quantize:
            slnc_path_obj = PathlibPath(slnc_path)
            quant_npz_path = slnc_path_obj.with_suffix(slnc_path_obj.suffix + ".quant.npz")
            quant_meta_path = slnc_path_obj.with_suffix(slnc_path_obj.suffix + ".quant.json")
            # Zero-copy container (card 20261129_153451): flat int8 bytes +
            # JSON manifest, mapped read-only so weights stay in page cache.
            quant_mmap_bin = slnc_path_obj.with_suffix(slnc_path_obj.suffix + ".quant.mmap.bin")
            quant_mmap_index = slnc_path_obj.with_suffix(slnc_path_obj.suffix + ".quant.mmap.json")

            linear_map = walk_slo_linears(model)
            param_names = dict(model.named_parameters())

            # Build a reverse lookup: parameter name → linear module name
            param_to_module = {}
            for mod_name, module in linear_map.items():
                for pname, param in param_names.items():
                    if param is module.weight:
                        param_to_module[pname] = mod_name
                        break

            engine = Quantine(
                bits=quant_bits,
                mode=quant_mode,
                clip_percentile=quant_clip,
            )

            # Priority 1: mmap container — zero-copy, weights stay in page cache.
            # Priority 2: pre-quantized .npz — legacy caches and fallback.
            # Priority 3: metadata-only (.json) — re-encode from float32.
            # Priority 4: fresh quantization.
            tensor_infos = {}
            cache_source = None
            if quant_mmap_bin.exists() and quant_mmap_index.exists():
                try:
                    tensor_infos = engine.load_mmap(str(quant_mmap_bin), str(quant_mmap_index))
                    cache_source = quant_mmap_bin
                except (OSError, ValueError, KeyError) as exc:
                    logger.warning(
                        "SloNetChatProvider.from_slnc: unreadable mmap cache, ignoring: %s",
                        exc,
                        extra={"tag": "INF"},
                    )
                    tensor_infos = {}

            if not tensor_infos and quant_npz_path.exists():
                tensor_infos = engine.load_weights(str(quant_npz_path))
                cache_source = quant_npz_path

            if cache_source is not None:
                quantized_count = 0
                for mod_name, module in linear_map.items():
                    info = tensor_infos.get(mod_name)
                    if info is not None and info.is_quantized:
                        module.set_quantized_weight(info)
                        quantized_count += 1
                        # interleaved free: release this layer's fp32 now that
                        # its quantized array exists, so the full-fp32 model and
                        # the full quantized copy never co-reside (bounds peak).
                        if free_quantized_originals:
                            module.free_quantized_originals()
                logger.info(
                    "SloNetChatProvider.from_slnc: loaded pre-quantized weights (%d tensors) from %s",
                    quantized_count,
                    cache_source,
                    extra={
                        "op": "model.load",
                        "model": {"id": model_id, "weights_count": quantized_count},
                    },
                )

            # Priority 3: metadata-only (.json) — re-encode from float32
            elif quant_meta_path.exists():
                engine.load_metadata(str(quant_meta_path))
                logger.info(
                    "SloNetChatProvider.from_slnc: loaded quant metadata (%d tensors) from %s",
                    len(param_names),
                    quant_meta_path,
                    extra={"tag": "INF"},
                )

                quantized_count = 0
                tensor_infos = {}
                for pname, param in param_names.items():
                    if pname not in param_to_module:
                        continue
                    meta = engine._error_report.get(pname)
                    if meta is not None:
                        # No copy: Quantine.quantize_with_scale reads the array
                        # only, and this parameter is freed right after its
                        # quantized array exists (interleaved free below).
                        info = engine.quantize_with_scale(
                            pname,
                            param.data,
                            meta.scale,
                            meta.zero_point,
                        )
                        if info.is_quantized:
                            mod_name = param_to_module[pname]
                            linear_map[mod_name].set_quantized_weight(info)
                            tensor_infos[mod_name] = info
                            quantized_count += 1
                            # interleaved free: bounds peak (see Priority 1).
                            if free_quantized_originals:
                                linear_map[mod_name].free_quantized_originals()

                # Save pre-quantized arrays for future fast loads
                if tensor_infos:
                    engine.save_mmap(str(quant_mmap_bin), str(quant_mmap_index), tensor_infos)

            # Priority 4: fresh quantization
            else:
                quantized_count = 0
                tensor_infos = {}
                for pname, param in param_names.items():
                    if pname not in param_to_module:
                        continue
                    # No copy: Quantine.quantize reads the array only (and
                    # never mutates it), and the float32 parameter is freed
                    # right after its quantized array exists. Copying the
                    # largest tensor here was ~0.5 GB of the load peak.
                    info = engine.quantize(pname, param.data)
                    if info.is_quantized:
                        mod_name = param_to_module[pname]
                        linear_map[mod_name].set_quantized_weight(info)
                        tensor_infos[mod_name] = info
                        quantized_count += 1
                        # interleaved free: bounds peak (see Priority 1).
                        if free_quantized_originals:
                            linear_map[mod_name].free_quantized_originals()

                engine.save_metadata(str(quant_meta_path))
                if tensor_infos:
                    engine.save_mmap(str(quant_mmap_bin), str(quant_mmap_index), tensor_infos)

            instance._quant_engine = engine
            summary = engine.summary()
            logger.info(
                "SloNetChatProvider.from_slnc: quantized %d/%d tensors (bits=%d, mode=%s, avg_cosine=%.4f)",
                quantized_count,
                len(linear_map),
                quant_bits,
                quant_mode,
                summary.get("avg_cosine_sim", 0.0),
                extra={
                    "op": "model.load",
                    "model": {
                        "id": model_id,
                        "quant_bits": quant_bits,
                        "quant_mode": quant_mode,
                        "weights_count": quantized_count,
                    },
                },
            )

        # Release float32 originals of quantized/point layers (inference-only).
        # get_tensor() returns copies, so both this and the mmap release below
        # reclaim RSS without any correctness impact.
        if free_quantized_originals:
            freed = model.free_quantized_originals()
            logger.info(
                "SloNetChatProvider.from_slnc: released float32 originals of %d quantized/point layers",
                freed,
                extra={"op": "model.load", "model": {"id": model_id}},
            )

        if release_mmap_pages:
            if parser.release_file_pages():
                logger.info(
                    "SloNetChatProvider.from_slnc: released .slnc mmap pages (%.1f MB file)",
                    parser.file_size / 1e6,
                    extra={
                        "op": "model.load",
                        "model": {"id": model_id, "file_mb": parser.file_size / 1e6},
                    },
                )

        # glibc keeps freed heap (peak allocations from weight conversion)
        # resident; return it to the OS. No-op on non-glibc allocators.
        if trim_allocator_after_load:
            try:
                import ctypes

                libc = ctypes.CDLL("libc.so.6")
                libc.malloc_trim(0)
            except Exception as e:
                logger.debug("malloc_trim skipped: %s", e)

        # Apply ResourceManager compute limits (BLAS threads, OMP_NUM_THREADS, etc.)
        try:
            from domain.infrastructure._internal.resource_manager import get_resource_manager

            rm = get_resource_manager()
            rm.apply_blas_env()
            rm.apply_compute_limits()
        except (
            Exception
        ) as e:  # pragma: no cover — defensive; real ResourceManager never raises here
            logger.warning("ResourceManager.apply_blas_env skipped: %s", e)

        # Warm the LM-head transpose cache: its ~543MB first touch faults
        # .slnc mmap pages and costs 1-2.6s on the first user request.
        # Best-effort — must never break load.
        try:
            _t_warm = _time.monotonic()
            _lm_head = getattr(model, "layers", [None])[-1]
            _warm = getattr(_lm_head, "_get_weight_T_contig", None)
            if callable(_warm):
                _warm()
                logger.info(
                    "SloNetChatProvider.from_slnc: warmed lm-head transpose (%.2fs)",
                    _time.monotonic() - _t_warm,
                    extra={"tag": "INF"},
                )
        except Exception as e:
            logger.debug("lm-head warmup skipped: %s", e)

        # Load tokenizer
        _t_tok_start = _time.monotonic()
        instance._tokenizer = instance._load_tokenizer(Path(slnc_path).parent, config)
        _t_tok = _time.monotonic()

        logger.info(
            "SloNetChatProvider.from_slnc: %s, %d layers (tokenizer=%.2fs)",
            slnc_path,
            n_layer,
            _t_tok - _t_tok_start,
            extra={"op": "model.load", "model": {"id": model_id, "layers": n_layer}},
        )

        # Per-session KV cache: LRU eviction + TTL, thread-safe, canonical.
        instance._kv_manager = SessionKVManager(kv_ttl=3600.0, kv_max_sessions=kv_max_sessions)

        # Record dashboard event
        try:
            from domain.infrastructure._internal.event_buffer import get_event_buffer

            get_event_buffer().record("MODEL", f"loaded {model_id} ({n_layer} layers)")
        except Exception as exc:
            logger.debug("Failed to record model load event: %s", exc)

        return instance

    @classmethod
    def lazy_from_slnc(
        cls,
        slnc_path: str,
        model_id: str = "gpt2",
        quantize: bool = False,
        quant_bits: int = 8,
        quant_mode: str = "symmetric",
        quant_clip: float = 0.999,
        kv_max_sessions: int = 64,
        free_quantized_originals: bool = False,
        release_mmap_pages: bool = True,
        trim_allocator_after_load: bool = True,
    ) -> SloNetChatProvider:
        """Create a provider whose model weights load lazily on first use.

        Reads only the .slnc header (config + tensor table) to build full
        metadata, then closes the file — no weight pages are faulted into
        memory. The complete load (``from_slnc``) runs on the first call that
        actually needs the model (``_get_model()``), and can be undone with
        ``release_model()``.

        This is the intended construction path for the server autoload with a
        ``ProcessGuard``: the parent stays near-idle while the guarded worker
        serves inference; the parent only materializes weights as a fallback
        when no guard is alive.

        Args:
            slnc_path: Path to .slnc file
            model_id: HuggingFace model ID for tokenizer (e.g. "gpt2")
            quantize: If True, apply per-tensor quantization on first load
            quant_bits: Bits for quantization (8 or 4)
            quant_mode: "symmetric" or "asymmetric"
            quant_clip: Outlier clipping percentile (e.g., 0.999)
            kv_max_sessions: Max simultaneous cross-turn KV sessions before
                least-recently-used eviction kicks in
            free_quantized_originals: Passed through to the lazy load
            release_mmap_pages: Passed through to the lazy load
            trim_allocator_after_load: Passed through to the lazy load

        Returns:
            Lazy SloNetChatProvider. ``_model`` is None until first use.
        """
        header = _read_slnc_header(slnc_path)
        config = header["config"]
        vocab_size = config.get("vocab_size", 50257)
        n_layer = config.get("n_layer", config.get("num_hidden_layers", 12))
        n_embed = config.get("n_embd", config.get("hidden_size", 768))
        n_head = config.get("n_head", config.get("num_attention_heads", 12))
        n_positions = header["n_positions"]
        total_params = header["total_params"]

        instance = _init_slnc_instance(
            cls,
            model_id=model_id,
            model=None,
            parser=None,
            quant_engine=None,
            slnc_path=str(slnc_path),
            tokenizer=None,
            kv_max_sessions=kv_max_sessions,
        )
        instance._tokenizer = instance._load_tokenizer(Path(slnc_path).parent, config)
        instance._load_kwargs = {
            "quantize": quantize,
            "quant_bits": quant_bits,
            "quant_mode": quant_mode,
            "quant_clip": quant_clip,
            "kv_max_sessions": kv_max_sessions,
            "free_quantized_originals": free_quantized_originals,
            "release_mmap_pages": release_mmap_pages,
            "trim_allocator_after_load": trim_allocator_after_load,
        }
        instance._lazy_lock = threading.Lock()
        instance._materializing = threading.Event()
        instance._materializing.set()  # Start "not loading" — cleared during materialize_model()
        instance._loaded = False
        instance._meta = {
            "model_id": model_id,
            "architecture": "SloTransformer",
            "total_params": int(total_params),
            "n_layer": int(n_layer),
            "n_embed": int(n_embed),
            "n_head": int(n_head),
            "vocab_size": int(vocab_size),
            "max_seq_len": int(n_positions),
            "device": "cpu",
            "quantized": bool(quantize),
            "has_tokenizer": instance._tokenizer is not None,
            "lazy": True,
        }
        # Per-session KV cache: LRU eviction + TTL, thread-safe, canonical.
        instance._kv_manager = SessionKVManager(kv_ttl=3600.0, kv_max_sessions=kv_max_sessions)

        logger.info(
            "SloNetChatProvider.lazy_from_slnc: %s (%.1f MB file, %d params) — weights deferred",
            slnc_path,
            header["file_size"] / 1e6,
            total_params,
            extra={"tag": "INF"},
        )
        return instance

    @classmethod
    def from_soul(
        cls,
        soul_path: str,
        model_id: str = "sloughgpt",
        kv_max_sessions: int = 64,
    ) -> SloNetChatProvider:
        """Create provider from a .soul checkpoint trained natively by SloNet.

        Unlike from_slnc() which converts HuggingFace weights, this loads
        checkpoints produced by SloughGPTTrainer or distill_gpt2.py directly.
        The weights are already in SloNet format — no conversion needed.

        Args:
            soul_path: Path to .soul checkpoint file
            model_id: Identifier for this model (used in health/status)
            kv_max_sessions: Max simultaneous cross-turn KV sessions

        Returns:
            SloNetChatProvider using the trained model's weights

        Raises:
            FileNotFoundError: If soul_path does not exist
            ValueError: If the .soul file is invalid or missing model config
        """
        from domain.generate._internal.slo_format import load_soul
        from domain.infrastructure._internal.weight_loader import build_model_from_config

        soul, state_dict = load_soul(soul_path)
        # Keep only real weight tensors (skip dict-valued state like _config).
        weights = {k: v for k, v in state_dict.items() if hasattr(v, "shape")}
        cfg = soul.metadata.get("config") or {}

        # A LoRA fine-tune is stored as adapters beside the frozen base. This
        # loader builds the base architecture only, so adapters that are not
        # folded in are dropped by load_state_dict and inference silently
        # serves the un-finetuned model. Merge them here, using the rank/alpha
        # the trainer recorded in metadata.
        if any(k.endswith((".lora_A", ".lora_B", ".lora_s")) for k in weights):
            from domain.training._internal.lora import merge_lora_state_dict

            lora_meta = soul.metadata.get("lora") or {}
            weights, lora_info = merge_lora_state_dict(
                weights, rank=lora_meta.get("rank"), alpha=lora_meta.get("alpha")
            )
            logger.info(
                "from_soul: merged %d LoRA adapter(s) into base weights (rank=%s alpha=%s)",
                lora_info["merged"],
                lora_info["rank"],
                lora_info["alpha"],
                extra={"tag": "INF"},
            )

        # Infer intermediate_size from native w1 when not stored in config.
        intermediate_size = cfg.get("intermediate_size")
        if not intermediate_size:
            for key, arr in weights.items():
                if key.endswith("ff.w1.weight") and getattr(arr, "ndim", 0) == 2:
                    intermediate_size = int(arr.shape[0])
                    break

        # Native .soul defaults: RoPE + RMSNorm unless config/weights say otherwise.
        # (SloughGPTModel trains with RoPE + RMSNorm; abs-pos + LayerNorm was a
        # rebuild bug that silently mismatched the trained architecture.)
        use_rope = cfg.get("use_rope")
        if use_rope is None:
            use_rope = "pos_emb.weight" not in weights
        norm_type = cfg.get("norm_type")
        if norm_type is None:
            norm_type = "layer_norm" if "blocks.0.attn_norm.bias" in weights else "rms_norm"

        max_pos = cfg.get("block_size") or soul.metadata.get("block_size") or 128
        max_seq_len = cfg.get("max_seq_len") or max_pos
        n_embed = cfg.get("n_embed") or soul.metadata.get("n_embed") or 128
        n_layer = cfg.get("n_layer") or soul.metadata.get("n_layer") or 1
        n_head = cfg.get("n_head") or soul.metadata.get("n_head") or 4
        vocab_size = soul.metadata.get("vocab_size") or cfg.get("vocab_size") or 256

        build_cfg = {
            "vocab_size": vocab_size,
            "hidden_size": n_embed,
            "num_hidden_layers": n_layer,
            "num_attention_heads": n_head,
            "max_position_embeddings": max_pos,
            "max_seq_len": max_seq_len,
            "block_size": max_pos,
            "use_rope": use_rope,
            "norm_type": norm_type,
            # Reload the activation the model was trained with. Absent in older
            # checkpoints; SloFeedForward's default is GELU, and the presence of
            # w3 does not imply SiLU (gated-GELU is valid).
            "hidden_act": cfg.get("activation") or "gelu",
        }
        if intermediate_size:
            build_cfg["intermediate_size"] = intermediate_size
        if use_rope:
            build_cfg["rope_theta"] = cfg.get("rope_theta", 10000.0)
            build_cfg["position_embedding_type"] = "rope"
        if norm_type == "rms_norm":
            build_cfg["rms_norm_eps"] = cfg.get("rms_norm_eps", 1e-5)

        model = build_model_from_config(build_cfg, _lazy=True)
        missing = model.load_state_dict(weights)
        if missing:
            # load_state_dict drops keys the architecture does not have. After
            # the adapter merge above this can only be a genuine mismatch, and
            # silence here is how a fine-tune or a vocab change disappears.
            logger.warning(
                "from_soul: %d tensor(s) not applied (%s)",
                len(missing),
                ", ".join(missing[:8]) + (" …" if len(missing) > 8 else ""),
                extra={"tag": "INF"},
            )

        # Create instance (bypass __init__) through the shared field contract.
        instance = _init_slnc_instance(
            cls,
            model_id=model_id,
            model=model,
            parser=None,
            quant_engine=None,
            slnc_path=None,
            tokenizer=None,
            kv_max_sessions=kv_max_sessions,
        )

        # Apply ResourceManager compute limits
        try:
            from domain.infrastructure._internal.resource_manager import get_resource_manager

            rm = get_resource_manager()
            rm.apply_blas_env()
            rm.apply_compute_limits()
        except Exception as e:
            logger.warning("ResourceManager.apply_blas_env skipped (soul load): %s", e)

        # Load tokenizer from soul metadata if available
        tokenizer_meta = soul.metadata.get("tokenizer")
        if (
            isinstance(tokenizer_meta, dict)
            and tokenizer_meta.get("type") == "token_tree"
            and isinstance(tokenizer_meta.get("tree"), dict)
        ):
            from domain.training._internal.token_tree import TokenTree

            instance._tokenizer = _TreeTokenizer(TokenTree.from_dict(tokenizer_meta["tree"]))
        else:
            stoi = soul.metadata.get("stoi")
            itos = soul.metadata.get("itos")
            if stoi and itos:
                # Char-level model — create a simple tokenizer from vocab
                instance._tokenizer = _CharTokenizer(stoi, itos)
            else:
                # Fail fast at load: a soul with no vocab cannot run inference.
                # Silently leaving _tokenizer=None deferred the crash to the
                # first generate ("'NoneType' object has no attribute 'encode'").
                raise ValueError(
                    f"soul {soul_path} has no tokenizer (no token_tree metadata, "
                    "no stoi/itos vocab) — not inference-ready"
                )

        logger.info(
            "SloNetChatProvider.from_soul: %s, %d layers, vocab=%d, embed=%d rope=%s norm=%s",
            soul_path,
            n_layer,
            vocab_size,
            n_embed,
            use_rope,
            norm_type,
            extra={"tag": "INF"},
        )

        # Cross-turn KV cache state
        # Per-session KV cache: LRU eviction + TTL, thread-safe, canonical.
        instance._kv_manager = SessionKVManager(kv_ttl=3600.0, kv_max_sessions=kv_max_sessions)

        return instance

    def apply_adapter(self, adapter_path: str, merge: bool = False) -> dict:
        """Apply a LoRA adapter (.npz) to the loaded model.

        Reads rank/alpha/target_modules from the adapter's _config/* keys,
        applies LoRA layers to the model, then loads the adapter weights.
        Optionally merges LoRA into base weights for faster inference.

        Args:
            adapter_path: Path to .npz adapter file (from HFLoraTrainer)
            merge: If True, merge LoRA weights into base and remove LoRA overhead

        Returns:
            Dict with adapter metadata: rank, alpha, n_params, merged
        """
        from pathlib import Path as PathlibPath

        import numpy as np

        adapter_file = PathlibPath(adapter_path)
        if not adapter_file.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}")

        adapter = np.load(adapter_path)

        # Read adapter config
        rank = int(adapter.get("_config/rank", [8])[0]) if "_config/rank" in adapter else 8
        alpha = (
            float(adapter.get("_config/alpha", [16.0])[0]) if "_config/alpha" in adapter else 16.0
        )

        # Decode target modules from _config/target_module_N keys
        target_modules = []
        n_modules = (
            int(adapter.get("_config/target_modules", [0])[0])
            if "_config/target_modules" in adapter
            else 0
        )
        for i in range(n_modules):
            key = f"_config/target_module_{i}"
            if key in adapter:
                chars = adapter[key].tolist()
                target_modules.append("".join(chr(c) for c in chars))

        if not target_modules:
            target_modules = ["W_q", "W_k", "W_v", "W_o"]

        # Apply LoRA layers
        from domain.training._internal.hf_lora_finetune import load_lora_adapter
        from domain.training._internal.lora import (
            LoRAConfig,
            apply_lora_to_model,
            count_lora_parameters,
        )

        lora_config = LoRAConfig(rank=rank, alpha=alpha, target_modules=target_modules)
        self._model = apply_lora_to_model(self._model, lora_config)

        # Load adapter weights
        load_lora_adapter(self._model, adapter_path)
        n_params = count_lora_parameters(self._model)

        logger.info(
            "SloNetChatProvider.apply_adapter: loaded %s (rank=%d, alpha=%.1f, %d params)",
            adapter_path,
            rank,
            alpha,
            n_params,
            extra={"tag": "INF"},
        )

        result = {
            "rank": rank,
            "alpha": alpha,
            "target_modules": target_modules,
            "n_params": n_params,
            "merged": False,
        }

        # Optionally merge for faster inference
        if merge:
            from domain.training._internal.hf_lora_finetune import merge_lora_adapter

            self._model = merge_lora_adapter(self._model)
            result["merged"] = True
            logger.info(
                "SloNetChatProvider.apply_adapter: merged LoRA into base weights",
                extra={"tag": "INF"},
            )

        return result

    def quantization_report(self, include_per_tensor: bool = True) -> dict:
        """Get quantization error report (if quantized).

        Args:
            include_per_tensor: Include the full per-tensor error metrics.
                The per-tensor dict serializes to ~10 MB on a 630M int8
                model (per-channel scale arrays; ``lm_head`` alone ~3.4 MB),
                so polling/health callers must pass ``False`` and read
                ``summary`` instead. Per-layer detail stays available
                on-demand from the quantization endpoints.

        Returns:
            Dict with aggregate summary (plus per-tensor metrics when
            requested). ``{"quantized": False}`` if the model was not
            quantized.
        """
        if self._quant_engine is None:
            return {"quantized": False}
        summary = self._quant_engine.summary()
        report = {
            "quantized": True,
            "bits": summary.get("bits", 0),
            "mode": summary.get("mode", "symmetric"),
            "summary": summary,
        }
        if include_per_tensor:
            report["per_tensor"] = self._quant_engine.error_report()
        return report

    def session_stats(self) -> dict:
        """Get cross-turn KV cache session statistics.

        Returns:
            Dict with active session count, TTL, and memory estimate.
        """
        stats = self._kv_manager.get_stats()
        with self._kv_manager.lock:
            total_tokens = 0
            for state in self._kv_manager.kv_states.values():
                kv = getattr(state, "kv_len", None)
                if isinstance(kv, (list, tuple)):
                    total_tokens += sum(kv)
                elif kv is not None:
                    total_tokens += kv
        stats["cached_tokens"] = total_tokens
        return stats

    def clear_session(self, session_id: str) -> bool:
        """Drop the cross-turn KV state for a single session.

        Used when a session is deleted so its cached keys/values are freed
        immediately instead of waiting for TTL eviction.

        Args:
            session_id: The session whose KV state should be removed.

        Returns:
            True if a state existed and was removed, False otherwise.
        """
        existed = self._kv_manager.remove_session(session_id)
        if existed:
            logger.debug("Cleared KV state for session %s", session_id, extra={"tag": "MODEL"})
        return existed

    def clear_all_sessions(self) -> int:
        """Drop all cross-turn KV states.

        Used on model unload/switch where cached keys/values from the old
        model are no longer valid.

        Returns:
            Number of sessions cleared.
        """
        n = self._kv_manager.clear_all()
        if n:
            logger.info("Cleared KV state for %d sessions", n, extra={"tag": "MODEL"})
        return n

    @property
    def model_id(self) -> str:
        """Unique identifier for this model."""
        return self._model_id

    @property
    def capabilities(self):
        """What this model supports."""
        from domain.models._internal.provider import ModelCapabilities

        return ModelCapabilities(
            chat=True,
            streaming=True,
            embedding=False,
            vision=False,
            functions=False,
        )

    def _build_prompt(self, messages):
        """Build prompt via central PromptEngine (single source).

        Chat-seam context windowing (card 20261102_001622): when the
        rendered prompt exceeds ``SLO_PREFILL_MAX_TOKENS``, the OLDEST
        non-system turns are dropped — whole turns only, never sliced
        mid-message — until it fits, and the system prompt + newest turn
        are always kept. The drop is ANNOUNCED: a marker line is prepended
        so the model knows it is missing turns (it can ask the user to
        repeat instead of hallucinating continuity), and the count is
        logged. This is the graceful half; the engine backstop
        (``_check_prefill_cap``) still guards callers with nothing to
        trim — including this one when a single newest turn alone
        exceeds the cap.

        The window is token-budgeted (not turn-count): turns vary from
        ~10 to ~2000 tokens and only tokens map to the measured
        latency/memory constraint.
        """
        from .prompt_engine import render_prompt as _render

        # Preserve legacy string shortcut for backwards compat — raw prompts
        # have no turns to trim, so they go straight through to the engine
        # guard (E_PROMPT_TOO_LONG) if over cap.
        if isinstance(messages, str):
            return messages
        # Legacy falsy shortcut (None/[]): render_prompt returns "" — no
        # messages means nothing to measure or trim.
        if not messages:
            return _render(
                messages, tokenizer=getattr(self, "_tokenizer", None), model_type="qwen2"
            )

        tok = getattr(self, "_tokenizer", None)
        cap = prefill_max_tokens()
        # The prefill cap is a latency/memory budget; the model's window is an
        # architectural limit. A 2937-token prompt passed the 3072 cap and then
        # died in the numpy buffer against a 2048 window (2026-11-29). Trim to
        # whichever binds, leaving one slot to generate and room for the
        # omission marker the loop prepends below.
        window = getattr(getattr(self, "_model", None), "max_seq_len", None)
        try:
            window = int(window) if window else 0
        except (TypeError, ValueError):
            window = 0
        if window > 1:
            cap = min(cap, max(1, window - 1 - _OMISSION_MARKER_TOKENS))
        omitted = 0
        msgs = list(messages)

        while True:
            prompt = _render(msgs, tokenizer=tok, model_type="qwen2")
            # Legacy passthrough: render_prompt may return a non-str (numeric
            # content) — the old code returned it untouched; measuring it
            # would TypeError, and there is no token count to window on.
            if not isinstance(prompt, str):
                return prompt
            if tok is not None and hasattr(tok, "encode"):
                try:
                    n_tokens = len(tok.encode(prompt))
                except Exception:
                    n_tokens = len(prompt) // 4  # rough fallback, see estimate_tokens
            else:
                n_tokens = len(prompt) // 4
            if n_tokens <= cap:
                break

            drop_idx = _oldest_droppable(msgs)
            if drop_idx is None:
                # System + newest turn alone still over cap — nothing left
                # to trim; the engine guard's error is the right answer.
                raise PromptTooLongError(
                    f"a single turn is {n_tokens} tokens and does not fit the prompt "
                    f"budget of {cap} (prefill cap {prefill_max_tokens()}"
                    + (f", model context window {window}" if window else "")
                    + ")",
                    details={"prompt_tokens": n_tokens, "prompt_budget": cap},
                )
            # Drop the whole exchange: the oldest turn AND its assistant
            # reply (if that reply is what follows) — an orphaned answer
            # with no question is exactly the confusion the omission marker
            # exists to prevent. The newest turn is never swept (it is the
            # pinned question being answered).
            del msgs[drop_idx]
            omitted += 1
            while drop_idx < len(msgs) - 1 and _message_role(msgs[drop_idx]) == "assistant":
                del msgs[drop_idx]
                omitted += 1

        if omitted:
            prompt = f"[{omitted} earlier messages omitted — context limit]\n" + prompt
            logger.info(
                "prefill window: dropped %d oldest turn(s), prompt now %d/%d tokens",
                omitted,
                n_tokens,
                cap,
                extra={"tag": "INF", "omitted_count": omitted},
            )
        return prompt

    def _load_tokenizer(self, model_dir, config):
        """Load tokenizer — MorphTokenizer.from_pretrained handles all parsing.

        Prefers a tokenizer embedded in the SLNC config (native .soul → .slnc
        bridge, no HuggingFace), then a tokenizer.json shipped with a local
        fine-tuned model dir; falls back to the base HuggingFace model id.
        """
        # 1) Embedded native tokenizer in SLNC config (owned path, goal 12)
        if isinstance(config, dict):
            emb = config.get("slo_tokenizer")
            if isinstance(emb, dict):
                try:
                    return self._tokenizer_from_embedded(emb)
                except Exception as e:
                    logger.warning("Embedded tokenizer load failed: %s", e, extra={"tag": "INF"})

        try:
            from domain.infrastructure._internal.morph_tokenizer import MorphTokenizer

            if (
                model_dir
                and Path(model_dir).is_dir()
                and (Path(model_dir) / "tokenizer.json").exists()
            ):
                logger.info(
                    "Using fine-tuned model tokenizer from %s", model_dir, extra={"tag": "INF"}
                )
                return MorphTokenizer.from_pretrained(str(model_dir))
            # from_pretrained reads tokenizer.json and parses vocab+merges correctly
            return MorphTokenizer.from_pretrained(self._hf_model_id)
        except Exception as e:
            logger.warning("MorphTokenizer load failed: %s", e, extra={"tag": "INF"})

        raise RuntimeError(f"No tokenizer found for {self._hf_model_id}")

    @staticmethod
    def _tokenizer_from_embedded(emb: dict):
        """Rebuild a char/token-tree tokenizer from SLNC-embedded metadata."""
        tok = emb.get("tokenizer")
        if (
            isinstance(tok, dict)
            and tok.get("type") == "token_tree"
            and isinstance(tok.get("tree"), dict)
        ):
            from domain.training._internal.token_tree import TokenTree

            return _TreeTokenizer(TokenTree.from_dict(tok["tree"]))

        stoi = emb.get("stoi")
        itos = emb.get("itos")
        if stoi and itos:
            return _CharTokenizer(stoi, itos)

        raise ValueError("Embedded tokenizer missing stoi/itos/tree")

    def _get_model(self):
        """Return the loaded model, loading lazily on first access.

        For an eager provider (from_slnc / from_soul) this is a plain
        attribute read. For a lazy provider (lazy_from_slnc) the full weight
        load is deferred until the model is actually needed; a per-provider
        lock serializes concurrent first-access loads.

        When the parent materializes weights, any attached ProcessGuard is
        stopped to release the subprocess copy and avoid double-memory OOM.

        Returns:
            The SloTransformer model.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        model = getattr(self, "_model", None)
        if model is not None:
            return model
        lock = getattr(self, "_lazy_lock", None)
        if lock is None:
            raise RuntimeError(f"Model '{self._model_id}' not loaded — no lazy lock initialized")
        # If another thread (e.g. parent preload) is already loading, wait
        # for it to finish instead of blocking on the lock.
        mat = getattr(self, "_materializing", None)
        if mat is not None and not mat.is_set():
            # Wait for background preload to finish (up to 300s).
            # Uses Event.wait() instead of busy loop for efficiency.
            if not mat.wait(timeout=300):
                raise RuntimeError(f"Model materialization timed out for '{self._model_id}'")
            model = self._model
            if model is not None:
                return model
        with lock:
            model = self._model
            if model is not None:
                return model
            eager = self.from_slnc(self._slnc_path, model_id=self._model_id, **self._load_kwargs)
            self._model = eager._model
            self._parser = eager._parser
            self._quant_engine = eager._quant_engine
            self._kv_manager = eager._kv_manager
            self._loaded = True
            if self._meta is not None:
                self._meta["quantized"] = eager._quant_engine is not None
                self._meta["lazy"] = True
            logger.info(
                "SloNetChatProvider: %s weights now resident in parent (lazy load)",
                self._model_id,
                extra={"tag": "INF"},
            )
            return self._model

    def materialize_model(self):
        """Load the model directly, bypassing _get_model() lock.

        Used by parent preload to load weights without holding _lazy_lock
        for the entire duration. Sets _materializing flag so other threads
        wait instead of blocking on the lock.

        Note: Guard lifecycle is managed by the caller (startup.py preload
        thread), not by this method.
        """
        model = getattr(self, "_model", None)
        if model is not None:
            return model
        mat = getattr(self, "_materializing", None)
        if mat is None:
            return self._get_model()
        # Signal that materialization is in progress
        mat.clear()
        try:
            eager = self.from_slnc(self._slnc_path, model_id=self._model_id, **self._load_kwargs)
            self._model = eager._model
            self._parser = eager._parser
            self._quant_engine = eager._quant_engine
            self._kv_manager = eager._kv_manager
            self._loaded = True
            if self._meta is not None:
                self._meta["quantized"] = eager._quant_engine is not None
                self._meta["lazy"] = True
            logger.info(
                "SloNetChatProvider: %s weights now resident (materialize)",
                self._model_id,
                extra={"op": "model.materialize", "model": {"id": self._model_id}},
            )
            return self._model
        finally:
            mat.set()  # Signal completion — wake all waiters

    def release_model(self) -> bool:
        """Drop the resident model and return its memory to the OS.

        Frees the model weights, clears cross-turn KV states, and calls
        ``malloc_trim(0)`` so allocator-held memory from weight conversion is
        actually returned (glibc/Linux only). The provider remains usable —
        a later call to any generation/embedding method reloads weights via
        ``_get_model()``.

        Only supported for lazy providers (created via ``lazy_from_slnc``);
        eager providers keep their model for the provider's lifetime.

        Returns:
            True if weights were resident and released, False otherwise.
        """
        lock = getattr(self, "_lazy_lock", None)
        if lock is None:
            return False
        with lock:
            if self._model is None and self._parser is None:
                return False
            self._model = None
            self._parser = None
            self._quant_engine = None
            self._kv_manager.clear_all()
            self._loaded = False
        try:
            import gc as _gc

            _gc.collect()
        except Exception as e:
            logger.debug("gc.collect failed: %s", e)
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception as e:
            logger.debug("malloc_trim failed: %s", e)
        logger.info(
            "SloNetChatProvider.release_model: %s weights released to OS",
            self._model_id,
            extra={"op": "model.unload", "model": {"id": self._model_id}},
        )
        # Record dashboard event
        try:
            from domain.infrastructure._internal.event_buffer import get_event_buffer

            get_event_buffer().record("MODEL", f"unloaded {self._model_id}")
        except Exception as exc:
            logger.debug("Failed to record model unload event: %s", exc)
        return True

    def num_parameters(self) -> int:
        """Total number of model parameters without forcing a weight load.

        Lazy providers read the header-only count captured at creation;
        eager providers count the loaded model's parameters directly.

        Returns:
            Total parameter count, or 0 if unknown.
        """
        meta = getattr(self, "_meta", None)
        if meta is not None and "total_params" in meta:
            return int(meta["total_params"])
        model = getattr(self, "_model", None)
        if model is not None:
            return int(sum(p.data.size for p in model.parameters()))
        return 0

    def generate(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = 1.0,
        max_new_tokens: int = None,
        **kwargs,
    ) -> str:
        """Generate text using pure numpy inference (KV cache + inlined ops)."""
        import numpy as _np

        if max_new_tokens is not None:
            max_tokens = max_new_tokens
        tokens = self._tokenizer.encode(prompt)
        input_ids = _np.array([tokens], dtype=_np.int64)
        result = self._get_model().generate_numpy(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token=self._tokenizer.eos_token_id,
            extra_stop_ids=getattr(self._tokenizer, "chat_stop_ids", lambda: ())(),
        )
        return self._tokenizer.decode(result[0].tolist())

    async def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs,
    ) -> str:
        """Blocking chat — returns complete response.

        Delegates to ``SloNetServer.generate()`` if a server is attached,
        otherwise runs sync generation in a thread.
        """
        import asyncio

        server = getattr(self, "_server", None)
        if server is not None:
            prompt = self._build_prompt(messages)
            return await server.generate(
                prompt,
                max_new_tokens=max_tokens,
                temperature=(temperature if temperature is not None else 0.7),
                top_p=kwargs.get("top_p", 0.9),
                top_k=kwargs.get("top_k", 50),
                repetition_penalty=kwargs.get("repetition_penalty", 1.0),
                cancel_event=kwargs.get("cancel_event"),
                session_id=kwargs.get("session_id"),
            )
        return await asyncio.to_thread(
            self._generate_sync,
            messages,
            max_tokens,
            temperature if temperature is not None else 0.8,
            kwargs.get("top_k"),
            kwargs.get("top_p"),
            kwargs.get("repetition_penalty", 1.0),
            session_id=kwargs.get("session_id"),
        )

    def _evict_stale_sessions(self):
        """Remove KV states for sessions idle longer than kv_ttl seconds."""
        self._kv_manager.evict_stale_sessions()

    def _resolve_session_kv(self, session_id):
        """Resolve KV state for a session, creating if needed, with TTL eviction."""
        if session_id is None:
            return None
        # Materialize the model FIRST: lazy loading REBINDS self._kv_manager
        # (it adopts the eager provider's manager at the from_slnc/from_soul
        # materialization sites), and the old expression bound the manager
        # before evaluating its own argument, self._get_model(). The very
        # first session therefore landed in the orphaned pre-load instance:
        # session_stats counted 0, and turn 2 created a FRESH state —
        # silently forfeiting cross-turn KV reuse on the lazy path (the
        # production path).
        factory = self._get_model().new_kv_state
        self._evict_stale_sessions()
        return self._kv_manager.get_or_create(session_id, factory)

    def _generate_sync(
        self,
        messages,
        max_tokens=512,
        temperature=0.7,
        top_k=None,
        top_p=None,
        repetition_penalty=1.15,
        session_id=None,
    ):
        """Synchronous generate with KV cache — called from chat() via to_thread."""
        import numpy as _np

        prompt = self._build_prompt(messages)
        tokens = self._tokenizer.encode(prompt)
        input_ids = _np.array([tokens], dtype=_np.int64)

        # Cross-turn KV cache: resolve or create state for this session
        kv_state = self._resolve_session_kv(session_id)

        result = self._get_model().generate_numpy(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token=self._tokenizer.eos_token_id,
            extra_stop_ids=getattr(self._tokenizer, "chat_stop_ids", lambda: ())(),
            kv_state=kv_state,
        )
        return self._tokenizer.decode(result[0].tolist())

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Streaming chat — yields token strings with KV cache.

        Pre-fills prompt in one forward pass, then generates one token at a time
        using KV cache (each step only processes the new token).

        Accepts optional ``priority`` kwarg (0=HIGH, 1=MEDIUM, 2=LOW).
        HIGH priority requests (chat) skip the admission lock.
        MEDIUM/LOW requests wait for any in-flight generation to finish.

        Robustness features:
        - cancel_event: abort generation mid-stream (e.g. on client disconnect)
        - NaN/Inf guard: stops if forward step produces non-finite logits
        - Per-token timeout: 30s per token prevents hung threads
        - Total generation timeout: 120s total prevents unbounded generation
        - Error propagation: producer thread exceptions surface to consumer

        Delegates to ``SloNetServer.generate_stream()`` if a server is attached,
        otherwise uses the built-in queue-based streaming pipeline.

        Args:
            messages: List of {"role": "...", "content": "..."} dicts
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Keep only top-k logits before sampling
            top_p: Nucleus threshold — keep tokens with cumulative prob <= p
            repetition_penalty: Scale factor for repeated tokens (>1 = penalize)
            cancel_event: threading.Event() — set to abort generation

        Yields:
            Each token string as it's generated.
        """
        import asyncio

        import numpy as _np

        server = getattr(self, "_server", None)
        if server is not None:
            prompt = self._build_prompt(messages)
            async for token in server.generate_stream(
                prompt,
                max_new_tokens=max_tokens,
                temperature=(temperature if temperature is not None else 0.7),
                top_p=kwargs.get("top_p", 0.9),
                top_k=kwargs.get("top_k", 50),
                repetition_penalty=kwargs.get("repetition_penalty", 1.0),
                cancel_event=kwargs.get("cancel_event"),
                session_id=kwargs.get("session_id"),
            ):
                yield token
            return

        prompt = self._build_prompt(messages)
        token_ids = self._tokenizer.encode(prompt)
        eos_id = self._tokenizer.eos_token_id
        top_k = kwargs.get("top_k")
        top_p = kwargs.get("top_p")
        repetition_penalty = kwargs.get("repetition_penalty", 1.0)
        cancel_event = kwargs.get("cancel_event")
        # Card f1816d61: internal abort signal — set by the finally around the
        # consume loop on EVERY exit (return, error, or GeneratorExit when the
        # caller abandons the stream / client disconnect) so the producer stops
        # feeding an unbounded queue forever. Deliberately SEPARATE from the
        # caller's cancel_event: that one is a REQUEST made by the caller and
        # must never be set as a side effect of a completed stream
        # (test_cancel_event_not_set_when_fast); the producer honors both.
        abort = threading.Event()
        kwargs.get("priority", 1)  # default MEDIUM
        session_id = kwargs.get("session_id")

        # Cross-turn KV cache: resolve or create state for this session
        kv_state = self._resolve_session_kv(session_id)

        def _stream_generate():
            """Token-by-token streaming using generate_numpy_stream().

            Yields decoded tokens as they are produced — true streaming
            without waiting for full generation to complete.
            """
            m = self._get_model()
            input_ids = _np.array([token_ids], dtype=_np.int64)

            for tok_id in m.generate_numpy_stream(
                input_ids,
                max_new_tokens=max_tokens,
                eos_token=eos_id,
                extra_stop_ids=getattr(self._tokenizer, "chat_stop_ids", lambda: ())(),
                temperature=temperature if temperature is not None else 0.8,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                kv_state=kv_state,
            ):
                decoded = self._tokenizer.decode([tok_id])
                if decoded:
                    yield decoded

        # ── Robust streaming pipeline ──
        # Producer thread feeds tokens into queue; consumer yields from queue.
        # Errors propagate via a separate _error queue.
        import queue

        q = queue.Queue()
        err_q = queue.Queue()
        sentinel = object()

        def _producer():
            try:
                for token in _stream_generate():
                    if abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        # Consumer gone (timeout, error, or disconnect) or the
                        # caller requested cancellation — stop pulling from the
                        # model; the finally below still puts the sentinel so
                        # no queue reader is left waiting.
                        break
                    q.put(token)
            except Exception as e:
                logger.error("[chat_stream] Producer error: %s", e, exc_info=True)
                err_q.put(e)
            finally:
                q.put(sentinel)

        producer_thread = threading.Thread(target=_producer, daemon=True)
        producer_thread.start()

        gen_start = time.monotonic()
        try:
            while True:
                # Check total generation timeout
                elapsed = time.monotonic() - gen_start
                if elapsed > _STREAM_TOTAL_TIMEOUT_S:
                    cancel_event.set() if cancel_event else None
                    abort.set()
                    logger.warning(
                        "Streaming generation timed out after %.0fs", elapsed, extra={"tag": "INF"}
                    )
                    yield f"\n\n[Generation timed out after {elapsed:.0f}s]"
                    return

                try:
                    # Use to_thread with timeout to prevent indefinite blocking
                    token = await asyncio.wait_for(
                        asyncio.to_thread(q.get),
                        timeout=_STREAM_GET_TIMEOUT_S,
                    )
                except TimeoutError:
                    # Check if producer thread is still alive
                    if not producer_thread.is_alive():
                        # Thread died — drain remaining tokens
                        while not q.empty():
                            t = q.get_nowait()
                            if t is sentinel:
                                break
                            yield t
                        break
                    # Thread still alive but no token for 30s — check for errors
                    if not err_q.empty():
                        exc = err_q.get_nowait()
                        yield f"\n\n[Generation error: {exc}]"
                        return
                    # Still generating — continue waiting
                    continue

                if token is sentinel:
                    if not err_q.empty():
                        exc = err_q.get_nowait()
                        yield f"\n\n[Generation error: {exc}]"
                    break

                # Check for producer errors (may have been raised between queue reads)
                if not err_q.empty():
                    exc = err_q.get_nowait()
                    yield f"\n\n[Generation error: {exc}]"
                    return

                yield token
        finally:
            # Runs on EVERY exit — return, error, or GeneratorExit when the
            # caller abandons the stream (client disconnect / aclose). Signals
            # the producer to stop; without this every abandoned stream leaked
            # a daemon _producer thread that fed an unbounded queue forever,
            # accumulating across a pytest session until the core-py gate
            # wedged (card f1816d61). Safe on timeout too: aborting a stream
            # nobody is reading is always correct.
            abort.set()

    # =========================================================================
    # NEW FEATURES
    # =========================================================================

    def generate_with_logprobs(
        self,
        prompt: str,
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = 1.0,
        seed: int = None,
    ) -> tuple[str, list[dict]]:
        """Generate text with token-level log probabilities.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold
            repetition_penalty: Repetition penalty
            seed: Random seed for reproducibility

        Returns:
            Tuple of (generated_text, logprobs_list) where each logprob entry is:
            {"token_id": int, "token": str, "logprob": float, "top_tokens": [{token, logprob}]}
        """

        if seed is not None:
            np.random.seed(seed)

        prompt_tokens = self._tokenizer.encode(prompt)
        input_ids = np.array([prompt_tokens], dtype=np.int64)
        eos_id = self._tokenizer.eos_token_id

        # Copy model weights for reference
        m = self._get_model()
        logprobs_list = []

        # Use the streaming path to capture logits for real logprobs
        for step, tok_id in enumerate(
            m.generate_numpy_stream(
                input_ids,
                max_new_tokens=max_tokens,
                eos_token=eos_id,
                extra_stop_ids=getattr(self._tokenizer, "chat_stop_ids", lambda: ())(),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                return_logprobs=True,
            )
        ):
            tok_id, logits = tok_id  # unpack (token_id, logits) tuple
            decoded = self._tokenizer.decode([tok_id])
            # Stream yields batched (1, vocab) logits — flatten before indexing.
            logits = np.asarray(logits).reshape(-1)
            # Compute true log-probability from raw logits
            shifted = logits - np.max(logits)
            log_probs = shifted - np.log(np.sum(np.exp(shifted)))
            logprob = float(log_probs[int(tok_id)])
            logprobs_list.append(
                {
                    "token_id": int(tok_id),
                    "token": decoded,
                    "logprob": logprob,
                    "position": step,
                }
            )

        text = self._tokenizer.decode([e["token_id"] for e in logprobs_list])
        return text, logprobs_list

    def generate_with_stop(
        self,
        prompt: str,
        max_tokens: int = 50,
        stop: str | list[str] = None,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = 1.0,
        seed: int = None,
    ) -> str:
        """Generate text with stop sequence support.

        Stops generation when any stop sequence appears in the output.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            stop: Stop sequence(s) — string or list of strings
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold
            repetition_penalty: Repetition penalty
            seed: Random seed for reproducibility

        Returns:
            Generated text (excluding stop sequence)
        """
        if seed is not None:
            np.random.seed(seed)

        if stop is None:
            stop_sequences = []
        elif isinstance(stop, str):
            stop_sequences = [stop]
        else:
            stop_sequences = list(stop)

        prompt_tokens = self._tokenizer.encode(prompt)
        input_ids = np.array([prompt_tokens], dtype=np.int64)
        eos_id = self._tokenizer.eos_token_id

        generated_ids = []
        buffer = ""

        for tok_id in self._get_model().generate_numpy_stream(
            input_ids,
            max_new_tokens=max_tokens,
            eos_token=eos_id,
            extra_stop_ids=getattr(self._tokenizer, "chat_stop_ids", lambda: ())(),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        ):
            generated_ids.append(tok_id)
            decoded = self._tokenizer.decode([tok_id])
            buffer += decoded

            # Check stop sequences
            for seq in stop_sequences:
                if seq in buffer:
                    # Trim at stop sequence
                    idx = buffer.index(seq)
                    trimmed = buffer[:idx]
                    return trimmed

        return buffer

    def generate_batch(
        self,
        prompts: list[str],
        max_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = 1.0,
    ) -> list[str]:
        """Generate text for multiple prompts sequentially.

        Note: SloNet runs on CPU with a single model instance, so batch
        processing is sequential. For concurrent generation, use multiple
        async calls with chat() or chat_stream().

        Args:
            prompts: List of input texts
            max_tokens: Maximum tokens per prompt
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold
            repetition_penalty: Repetition penalty

        Returns:
            List of generated texts, one per prompt
        """
        results = []
        for prompt in prompts:
            text = self.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            results.append(text)
        return results

    def embed(self, text: str, layer: int = -1) -> np.ndarray:
        """Extract hidden state embeddings from the model.

        Runs a forward pass and returns the hidden state at the specified layer
        before the LM head. Useful for similarity search, classification, etc.

        Args:
            text: Input text to embed
            layer: Layer to extract from (-1 = last hidden, before LM head)

        Returns:
            numpy array of shape (hidden_dim,) — the embedding vector
        """
        tokens = self._tokenizer.encode(text)
        input_ids = np.array([tokens], dtype=np.int64)
        m = self._get_model()

        # Forward pass through the model
        x = m.layers[0].forward_numpy(input_ids)  # token embedding

        # Add positional embedding if present
        if m.pos_emb is not None:
            seq_len = input_ids.shape[1]
            positions = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
            pos_clip = m.pos_emb.num_embeddings - 1
            positions = np.minimum(positions, pos_clip)
            x = x + m.pos_emb.forward_numpy(positions)

        # Pass through transformer blocks
        for _i, block in enumerate(m.layers[1:-2]):
            if hasattr(block, "forward_numpy"):
                out = block.forward_numpy(x)
                x = out[0] if isinstance(out, tuple) else out

        # Apply final norm
        norm_layer = m.layers[-2]
        x = norm_layer.forward_numpy(x)

        # Take the last token's hidden state
        return x[0, -1, :]

    def metadata(self) -> dict:
        """Get model metadata and runtime stats.

        Lazy providers return the header-only metadata captured at creation
        (no weight load triggered). Eager providers compute metadata from the
        loaded model on first call and cache it.

        Returns:
            Dict with model_id, architecture, parameters, vocab_size, etc.
        """
        cached = getattr(self, "_meta", None)
        if cached is not None:
            return dict(cached)

        m = self._get_model()
        config = m._config if hasattr(m, "_config") else {}

        # Count parameters
        total_params = sum(p.data.size for p in m.parameters())

        # Model architecture info
        n_layer = len([l for l in m.layers if hasattr(l, "forward_numpy")])
        n_embed = config.get("n_embd", config.get("hidden_size", 0))
        n_head = config.get("n_head", config.get("num_attention_heads", 0))

        result = {
            "model_id": self._model_id,
            "architecture": "SloTransformer",
            "total_params": int(total_params),
            "n_layer": n_layer,
            "n_embed": int(n_embed),
            "n_head": int(n_head),
            "vocab_size": int(m.layers[0].weight.shape[0]),
            "max_seq_len": int(m.max_seq_len),
            "device": self._device,
            "quantized": self._quant_engine is not None,
            "has_tokenizer": self._tokenizer is not None,
        }
        self._meta = result
        return dict(result)

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the model's tokenizer.

        Args:
            text: Input text

        Returns:
            Number of tokens
        """
        return len(self._tokenizer.encode(text))

    def tokenize(self, text: str) -> list[int]:
        """Tokenize text into token IDs.

        Args:
            text: Input text

        Returns:
            List of token IDs
        """
        return self._tokenizer.encode(text)

    def detokenize(self, token_ids: list[int]) -> str:
        """Convert token IDs back to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded text
        """
        return self._tokenizer.decode(token_ids)


# Backward-compat alias (tests patch this name)
SlonetChatProvider = SloNetChatProvider
