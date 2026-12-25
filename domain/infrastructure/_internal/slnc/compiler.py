from __future__ import annotations

"""
.slnc compiler — converts safetensors to memory-mapped format.

Pipeline:
  1. Parse source (safetensors or numpy dict)
  2. Compute layout (tensor offsets in computation order)
  3. Write header (magic + metadata + config + optional header CRC)
  4. Write tensor table (offsets + checksums)
  5. Write tensor data (computation order)
  6. Verify (optional integrity check)

Usage:
    from domain.infrastructure._internal.slnc.compiler import SLNCCompiler

    compiler = SLNCCompiler()
    compiler.compile("gpt2", output="models/gpt2.slnc")
    compiler.compile_from_dict(config, weights, output="custom.slnc")
"""

import json
import logging
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

from domain.infrastructure._internal.quant_core.numeric import encode_round_div
from domain.infrastructure._internal.slnc.spec import (
    FLAG_QUANTIZED_INT8,
    MAGIC,
    MAX_NAME_LEN,
    MAX_NDIM,
    MAX_TENSOR_COUNT,
    VERSION,
    SLNCConfig,
    _align,
    _align_offset,
    compute_header_size,
    compute_tensor_table_size,
    dtype_to_code,
)
from domain.shared import find_repo_root

logger = logging.getLogger("slo.infrastructure.slnc.compiler")

#: Upper bound on bytes materialized for a single tensor while streaming.
#: Peak RAM stays flat regardless of model/tensor size — the 0.5B embedding
#: alone is ~544 MB at float32, so a per-tensor buffer would OOM small hosts.
STREAM_CHUNK_BYTES = 8 * 1024 * 1024


# ══════════════════════════════════════════════════════════════════════════════
# Block tensor definitions (computation order)
# ══════════════════════════════════════════════════════════════════════════════

GPT2_BLOCK_LAYOUT = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.c_attn.weight",
    "attn.c_attn.bias",
    "attn.c_proj.weight",
    "attn.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
]

GPT2_NON_BLOCK_LAYOUT = [
    "ln_f.weight",
    "ln_f.bias",
    "wte.weight",
    "wpe.weight",
]

LLAMA_BLOCK_LAYOUT = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]

LLAMA_NON_BLOCK_LAYOUT = [
    "model.norm.weight",
    "model.embed_tokens.weight",
    "model.lm_head.weight",
]

# Native SloTransformer keys (SloughGPTTrainer / .soul checkpoints)
NATIVE_BLOCK_LAYOUT = [
    "attn_norm.weight",
    "attn.q_proj.weight",
    "attn.q_proj.bias",
    "attn.k_proj.weight",
    "attn.k_proj.bias",
    "attn.v_proj.weight",
    "attn.v_proj.bias",
    "attn.o_proj.weight",
    "attn.o_proj.bias",
    "ff_norm.weight",
    "ff.w1.weight",
    "ff.w1.bias",
    "ff.w2.weight",
    "ff.w2.bias",
    "ff.w3.weight",
    "ff.w3.bias",
]

NATIVE_NON_BLOCK_LAYOUT = [
    "norm.weight",
    "tok_emb.weight",
    "pos_emb.weight",
    "lm_head.weight",
]

_ARCH_LAYOUTS = {
    "gpt2": (GPT2_BLOCK_LAYOUT, GPT2_NON_BLOCK_LAYOUT, "h.{i}."),
    "llama": (LLAMA_BLOCK_LAYOUT, LLAMA_NON_BLOCK_LAYOUT, "model.layers.{i}."),
    "native": (NATIVE_BLOCK_LAYOUT, NATIVE_NON_BLOCK_LAYOUT, "blocks.{i}."),
}


def _detect_arch(weight_keys: set[str]) -> str:
    """Architecture from tensor key names (HF export / native / GPT-2)."""
    if (
        "model.embed_tokens.weight" in weight_keys
        and "model.layers.0.self_attn.q_proj.weight" in weight_keys
    ):
        return "llama"
    if "tok_emb.weight" in weight_keys:
        return "native"
    if "wte.weight" in weight_keys:
        return "gpt2"
    return "gpt2"


def _ordered_tensor_names(config: dict, available: set[str]) -> list[str]:
    """Tensor keys in computation order, restricted to those present in *available*.

    Single source of ordering for both the in-memory and streaming compilers:
    biases follow their weight, an absent tied LM head is omitted (the loader
    reconstructs the tie from absence), and unknown layouts fall back to GPT-2.
    """
    block_layout, non_block_layout, prefix_template = _ARCH_LAYOUTS[_detect_arch(available)]

    names: list[str] = []
    for layer_idx in range(config.get("n_layer", config.get("num_hidden_layers", 12))):
        prefix = prefix_template.format(i=layer_idx)
        for tensor_name in block_layout:
            key = prefix + tensor_name
            if key in available:
                names.append(key)
            if tensor_name.endswith(".weight"):
                bias_key = prefix + tensor_name[: -len(".weight")] + ".bias"
                if bias_key in available and bias_key not in (
                    prefix + t for t in block_layout
                ):
                    names.append(bias_key)

    names.extend(name for name in non_block_layout if name in available)
    return names


class SLNCCompiler:
    """Compiles model weights into .slnc format.

    When `quantize="int8"` (or True), tensor data is stored as int8 with
    per-tensor float32 scale (save=int8, load=float32 via parser de-quant).
    """

    def __init__(self, config: SLNCConfig | None = None):
        self._config = config or SLNCConfig()
        self._tensor_entries: list[tuple[str, int, bytes, np.dtype, int, int, float]] = []
        # (name, offset, data_bytes, dtype, ndim, crc32, scale)

    def compile(
        self,
        model_id: str,
        output: str | None = None,
        quantize: bool | str = False,
    ) -> str:
        """Compile HuggingFace model to .slnc.

        Args:
            model_id: HuggingFace model ID
            output: Output path. Defaults to models/<model_id>.slnc

        Returns:
            Path to created .slnc file
        """
        from domain.infrastructure._internal.model_resolver import (
            find_safetensors as _find_safetensors,
        )
        from domain.infrastructure._internal.model_resolver import (
            get_model_dir as _get_model_dir,
        )
        from domain.infrastructure._internal.model_resolver import (
            load_model_config,
        )

        config = load_model_config(model_id)
        model_dir = _get_model_dir(model_id)
        safetensors_path = _find_safetensors(model_dir)
        if safetensors_path is None:
            raise FileNotFoundError(f"No .safetensors for {model_id}")

        if output is None:
            repo_root = find_repo_root(Path(__file__).resolve())
            models_dir = repo_root / "models"
            models_dir.mkdir(exist_ok=True)
            output = str(models_dir / f"{model_id.replace('/', '_')}.slnc")

        try:
            from domain.infrastructure._internal.model_protector import protect_model

            protect_model(model_id, [output])
        except Exception as e:
            logger.debug("Could not protect .slnc file: %s", e)

        # Stream-compile: peak RAM is O(largest tensor) instead of O(all weights).
        # A 0.5B model is ~2 GB at float32; read_weights + compile_from_dict
        # needs 4-6 GB and OOMs on constrained hosts.
        return StreamingSLNCCompiler().compile_from_safetensors(
            safetensors_path, config, output, quantize=quantize
        )

    def compile_from_directory(
        self,
        model_dir: str,
        output: str,
        config_path: str | None = None,
        quantize: bool | str = False,
    ) -> str:
        """Compile a local fine-tuned model directory to .slnc."""
        directory = Path(model_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        cfg_path = Path(config_path) if config_path else directory / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"No config.json in {model_dir}")
        with open(cfg_path) as f:
            config = json.load(f)

        from domain.infrastructure._internal.model_resolver import (
            find_safetensors as _find_safetensors,
        )

        safetensors_path = _find_safetensors(directory)
        if safetensors_path is None:
            raise FileNotFoundError(f"No .safetensors in {model_dir}")

        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Stream-compile: peak RAM is O(largest tensor) instead of O(all weights).
        return StreamingSLNCCompiler().compile_from_safetensors(
            safetensors_path, config, str(out_path), quantize=quantize
        )

    def read_weights(
        self,
        safetensors_path: Path,
        on_tensor: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Read all weight arrays from a safetensors file.

        Args:
            safetensors_path: Path to the ``model.safetensors`` file.
            on_tensor: Optional callback ``(name, read_count, total)`` invoked
                after each tensor is read (used to drive progress bars).

        Returns:
            Dict mapping tensor names to numpy arrays. BF16/F16 are widened
            to float32; I64/I32 are preserved for integer tensors.
        """
        import json as _json

        weights: dict[str, np.ndarray] = {}
        read_count = 0
        with open(str(safetensors_path), "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(header_len))
            total = sum(1 for k in header if not k.startswith("__"))
            for key, info in header.items():
                if key.startswith("__"):
                    continue
                read_count += 1
                dtype_str = info["dtype"]
                offsets = info["data_offsets"]
                f.seek(8 + header_len + offsets[0])
                raw = f.read(offsets[1] - offsets[0])
                if dtype_str == "BF16":
                    arr = np.frombuffer(raw, dtype=np.uint16)
                    f32 = np.zeros(len(arr), dtype=np.float32)
                    f32.view(np.uint32)[:][:] = arr.astype(np.uint32) << 16
                    weights[key] = f32.reshape(info["shape"])
                elif dtype_str == "F32":
                    weights[key] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])
                elif dtype_str == "F16":
                    weights[key] = (
                        np.frombuffer(raw, dtype=np.float16)
                        .reshape(info["shape"])
                        .astype(np.float32)
                    )
                elif dtype_str == "I64":
                    weights[key] = np.frombuffer(raw, dtype=np.int64).reshape(info["shape"])
                elif dtype_str == "I32":
                    weights[key] = np.frombuffer(raw, dtype=np.int32).reshape(info["shape"])
                else:
                    weights[key] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"])
                if on_tensor is not None and total > 0:
                    on_tensor(key, read_count, total)
        return weights

    def compile_from_dict(
        self,
        config: dict,
        weights: dict[str, np.ndarray],
        output: str,
        quantize: bool | str = False,
    ) -> str:
        """Compile from config + weight dict.

        Args:
            config: HuggingFace config.json
            weights: Dict mapping tensor names to numpy arrays
            output: Output file path
            quantize: If "int8" or True, store as int8 with per-tensor scale
                      (save=int8, load=float32). Default False = float32.

        Returns:
            Path to created .slnc file
        """
        logger.info("Compiling %s (%d tensors)", output, len(weights), extra={"tag": "INFRA"})

        # Validate tensor count
        if len(weights) > MAX_TENSOR_COUNT:
            raise ValueError(f"Too many tensors: {len(weights)} (max {MAX_TENSOR_COUNT})")

        # Build tensor list in computation order
        tensor_list = self._order_tensors(config, weights)

        # Tied-head dedup (card 20261122_085516): a byte-identical lm_head is
        # pure duplication — the loader already reconstructs the tie from
        # ABSENCE (weight_loader.build_load_plan: "if lm_head.weight not in
        # loaded_params"), so writing both stored the tied head twice
        # (measured on the shipped Qwen2.5-0.5B: 630M params vs 494M real,
        # +0.5 GB disk, +0.64 GB load RAM).
        #
        # Detection is a BYTE COMPARISON, never a config flag: a stale
        # tie_word_embeddings config must never silently drop a genuinely
        # untied head. Both naming conventions are covered (HF export keys +
        # native keys); GPT-2's wte pair too.
        tensor_list, _tied = self._dedup_tied_head(tensor_list)
        if _tied:
            # Informational marker so tooling can tell "tied" from "lost".
            config = {**config, "tied_embeddings": True}

        # Nothing may vanish between input and file. _order_tensors emits only
        # keys its fixed layout knows, so anything else (LoRA adapters, new
        # buffers, a renamed projection) was silently absent from the .slnc —
        # a compiled model that is quietly not the model that was trained.
        # The tied head is the one deliberate omission, and only when the byte
        # comparison above proved it is a duplicate.
        written = {name for name, _ in tensor_list}
        dropped = [k for k in weights if k not in written]
        if config.get("tied_embeddings"):
            dropped = [k for k in dropped if k not in ("lm_head.weight", "model.lm_head.weight")]
        if dropped:
            logger.warning(
                "%d tensor(s) not in the layout were dropped from %s: %s",
                len(dropped),
                output,
                ", ".join(sorted(dropped)[:10]) + (" …" if len(dropped) > 10 else ""),
                extra={"tag": "INFRA"},
            )

        # Validate ndim for all tensors
        for name, tensor in tensor_list:
            if len(tensor.shape) > MAX_NDIM:
                raise ValueError(f"Tensor {name} has {len(tensor.shape)} dims (max {MAX_NDIM})")

        # Quantize flag
        do_quant = quantize is True or (isinstance(quantize, str) and quantize.lower() == "int8")
        quantized = bool(do_quant)

        # Build shape lookup (O(1) instead of O(n²))
        shape_map = {name: tensor.shape for name, tensor in tensor_list}

        # Compute layout
        config_json = json.dumps(config, sort_keys=True).encode()
        header_size = compute_header_size(config_json)

        # Compute tensor entries (need quantized dtype/size for sizing)
        entries_for_size = []
        for name, tensor in tensor_list:
            ndim = len(tensor.shape)
            if quantized:
                dtype = np.dtype(np.int8)
                dummy = b"\x00" * int(np.prod(tensor.shape))
            else:
                dtype = tensor.dtype
                dummy = tensor.tobytes()
            entries_for_size.append((name, 0, dummy, ndim, dtype, 0))

        tensor_table_size = compute_tensor_table_size(entries_for_size, quantized=quantized)

        # Compute offsets
        data_start = _align(header_size + tensor_table_size)
        current_offset = data_start

        self._tensor_entries = []
        for name, tensor in tensor_list:
            if quantized:
                arr = tensor.astype(np.float32, copy=False)
                max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
                scale = max_abs / 127.0 if max_abs > 0 else 1.0
                q = encode_round_div(arr, scale, -127, 127).astype(np.int8)
                tensor_bytes = q.tobytes()
                stor_dtype = np.dtype(np.int8)
                crc = _crc32(tensor_bytes)
                dtype_to_code(stor_dtype)
                ndim = len(tensor.shape)
                if self._config.align_tensors:
                    current_offset = _align_offset(current_offset)
                self._tensor_entries.append(
                    (name, current_offset, tensor_bytes, stor_dtype, ndim, crc, scale)
                )
                current_offset += len(tensor_bytes)
            else:
                tensor_bytes = tensor.tobytes()
                crc = _crc32(tensor_bytes)
                dtype_to_code(tensor.dtype)
                ndim = len(tensor.shape)
                if self._config.align_tensors:
                    current_offset = _align_offset(current_offset)
                self._tensor_entries.append(
                    (name, current_offset, tensor_bytes, tensor.dtype, ndim, crc, 1.0)
                )
                current_offset += len(tensor_bytes)

        # Compute flags
        flags = self._config.to_flags()
        if quantized:
            flags |= FLAG_QUANTIZED_INT8

        # Write file
        with open(output, "wb") as f:
            # Header: magic + version + flags
            f.write(MAGIC)
            f.write(struct.pack("<I", VERSION))
            f.write(struct.pack("<I", flags))

            # Model metadata (64 bytes)
            n_layer = config.get("n_layer", config.get("num_hidden_layers", 0))
            n_embd = config.get("n_embd", config.get("hidden_size", 0))
            n_head = config.get("n_head", config.get("num_attention_heads", 0))
            n_inner = config.get("n_inner", config.get("intermediate_size", n_embd * 4))
            vocab_size = config.get("vocab_size", 0)
            n_positions = config.get("n_positions", config.get("max_position_embeddings", 1024))
            block_count = n_layer
            tensor_count = len(tensor_list)

            f.write(struct.pack("<I", n_layer))
            f.write(struct.pack("<I", n_embd))
            f.write(struct.pack("<I", n_head))
            f.write(struct.pack("<I", n_inner))
            f.write(struct.pack("<I", vocab_size))
            f.write(struct.pack("<I", n_positions))
            f.write(struct.pack("<I", block_count))
            f.write(struct.pack("<I", self._compute_block_size(config)))
            f.write(struct.pack("<I", tensor_count))
            f.write(struct.pack("<I", data_start))

            # Reserved region (24 bytes): header_crc + unused
            reserved_start_pos = f.tell()
            f.write(b"\x00" * 24)  # placeholder for header CRC

            # Config JSON
            f.write(struct.pack("<I", len(config_json)))
            f.write(config_json)

            # Pad to alignment
            current = f.tell()
            if current < header_size:
                f.write(b"\x00" * (header_size - current))

            # Write header CRC into reserved region
            if self._config.write_header_crc:
                f_pos = f.tell()
                f.seek(0)
                header_data = f.read(header_size)
                f.seek(f_pos)

                header_crc = _crc32(header_data)
                f.seek(reserved_start_pos)
                f.write(struct.pack("<I", header_crc))
                f.seek(f_pos)

            # Tensor table (variable-length entries)
            is_quant = bool(flags & FLAG_QUANTIZED_INT8)
            for entry in self._tensor_entries:
                if len(entry) == 7:
                    name, offset, data_bytes, dtype, ndim, crc, scale = entry
                else:
                    name, offset, data_bytes, dtype, ndim, crc = entry  # compat
                    scale = 1.0
                name_bytes = name.encode()
                if len(name_bytes) > MAX_NAME_LEN:
                    raise ValueError(
                        f"Tensor name too long: {name} ({len(name_bytes)} > {MAX_NAME_LEN})"
                    )

                f.write(struct.pack("<I", len(name_bytes)))
                f.write(name_bytes)
                f.write(struct.pack("<Q", offset))
                f.write(struct.pack("<I", len(data_bytes)))
                f.write(struct.pack("<I", ndim))
                shape = shape_map[name]
                for dim in shape:
                    f.write(struct.pack("<I", dim))
                f.write(struct.pack("<I", dtype_to_code(dtype)))
                f.write(struct.pack("<I", crc))
                if is_quant:
                    f.write(struct.pack("<f", float(scale)))

            # Pad to data start
            current = f.tell()
            if current < data_start:
                f.write(b"\x00" * (data_start - current))

            # Tensor data (computation order, aligned)
            for entry in self._tensor_entries:
                if len(entry) == 7:
                    name, offset, data_bytes, dtype, ndim, crc, scale = entry
                else:
                    name, offset, data_bytes, dtype, ndim, crc = entry
                # Pad to alignment before writing
                current_pos = f.tell()
                if current_pos < offset:
                    f.write(b"\x00" * (offset - current_pos))
                f.write(data_bytes)

        return output

    # (head, embedding) naming conventions carrying a tied LM head.
    _TIED_HEAD_PAIRS: tuple[tuple[str, str], ...] = (
        ("model.lm_head.weight", "model.embed_tokens.weight"),  # HF export
        ("lm_head.weight", "tok_emb.weight"),  # native SloTransformer
        ("lm_head.weight", "wte.weight"),  # GPT-2
    )

    def _dedup_tied_head(
        self, tensor_list: list[tuple[str, np.ndarray]]
    ) -> tuple[list[tuple[str, np.ndarray]], bool]:
        """Drop a byte-identical tied LM head (card 20261122_085516).

        Returns (tensor_list, tied). Detection compares the actual tensors —
        never a config flag — so a stale ``tie_word_embeddings`` can never
        silently drop a genuinely untied head. The loader reconstructs the
        tie from the head's absence (``weight_loader.build_load_plan``), so
        the canonical embedding is all the file needs.
        """
        by_name = dict(tensor_list)
        for head, emb in self._TIED_HEAD_PAIRS:
            head_t = by_name.get(head)
            emb_t = by_name.get(emb)
            if head_t is None or emb_t is None:
                continue
            if head_t.shape == emb_t.shape and np.array_equal(head_t, emb_t):
                logger.info(
                    "Dropping %s: byte-identical to %s (tied embedding)",
                    head,
                    emb,
                    extra={"tag": "INFRA"},
                )
                return [(n, t) for n, t in tensor_list if n != head], True
        return tensor_list, False

    def _order_tensors(
        self, config: dict, weights: dict[str, np.ndarray]
    ) -> list[tuple[str, np.ndarray]]:
        """Order tensors in computation order. Auto-detects GPT-2 vs LLaMA/Qwen."""
        weight_keys = set(weights.keys())
        result = [(name, weights[name]) for name in _ordered_tensor_names(config, weight_keys)]

        # Tied LM head synthesized from the token embedding when the source
        # omits it; _dedup_tied_head then drops the duplicate so the file
        # stores one copy (the loader reconstructs the tie from absence).
        if "model.lm_head.weight" not in weight_keys and "model.embed_tokens.weight" in weight_keys:
            result.append(("model.lm_head.weight", weights["model.embed_tokens.weight"]))
        elif "lm_head.weight" not in weight_keys and "tok_emb.weight" in weight_keys:
            result.append(("lm_head.weight", weights["tok_emb.weight"]))

        return result

    def _compute_block_size(self, config: dict) -> int:
        """Compute bytes per transformer block."""
        n_embd = config.get("n_embd", config.get("hidden_size", 768))
        n_inner = config.get("n_inner", config.get("intermediate_size", n_embd * 4))

        has_rope = (
            config.get("rope_theta") is not None or config.get("position_embedding_type") == "rope"
        )

        if has_rope:
            shapes = {
                "input_layernorm.weight": (n_embd,),
                "self_attn.q_proj.weight": (n_embd, n_embd),
                "self_attn.k_proj.weight": (n_embd, n_embd),
                "self_attn.v_proj.weight": (n_embd, n_embd),
                "self_attn.o_proj.weight": (n_embd, n_embd),
                "post_attention_layernorm.weight": (n_embd,),
                "mlp.gate_proj.weight": (n_embd, n_inner),
                "mlp.up_proj.weight": (n_embd, n_inner),
                "mlp.down_proj.weight": (n_inner, n_embd),
            }
        else:
            shapes = {
                "ln_1.weight": (n_embd,),
                "ln_1.bias": (n_embd,),
                "attn.c_attn.weight": (n_embd, 3 * n_embd),
                "attn.c_attn.bias": (3 * n_embd,),
                "attn.c_proj.weight": (n_embd, n_embd),
                "attn.c_proj.bias": (n_embd,),
                "ln_2.weight": (n_embd,),
                "ln_2.bias": (n_embd,),
                "mlp.c_fc.weight": (n_embd, n_inner),
                "mlp.c_fc.bias": (n_inner,),
                "mlp.c_proj.weight": (n_inner, n_embd),
                "mlp.c_proj.bias": (n_embd,),
            }

        return sum(int(np.prod(s)) * 4 for s in shapes.values())


def _crc32(data: bytes) -> int:
    """Compute CRC32 checksum."""
    import zlib

    return zlib.crc32(data) & 0xFFFFFFFF


def _xxhash64(data: bytes) -> int:
    """Compute xxHash64 (fast hash for tensor names)."""
    try:
        import xxhash

        return xxhash.xxh64(data).intdigest()
    except ImportError:
        return _crc32(data) | (_crc32(data[::-1]) << 32)


# Safetensors dtype string -> (numpy dtype, itemsize)
_SAFETENSORS_DTYPES: dict[str, tuple[Any, int]] = {
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),  # widened to float32 below
    "I64": (np.int64, 8),
    "I32": (np.int32, 4),
}


def _safetensors_dtype_to_numpy(dtype_str: str) -> np.dtype:
    """Map a safetensors dtype string to a numpy dtype (storage dtype, no widening)."""
    np_dtype, _ = _SAFETENSORS_DTYPES.get(dtype_str, (np.float32, 4))
    return np.dtype(np_dtype)


def _safetensors_storage_dtype(dtype_str: str) -> np.dtype:
    """dtype actually stored in the .slnc for a safetensors tensor.

    Matches ``compile_from_dict``: F16/BF16 are widened to float32, I64/I32
    are preserved, everything else is the storage dtype. The width must match
    what is written, or offsets drift and the file fails to parse.
    """
    if dtype_str in ("F16", "BF16"):
        return np.dtype(np.float32)
    return _safetensors_dtype_to_numpy(dtype_str)


def _safetensors_raw_to_numpy(
    raw: bytes, dtype_str: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Convert raw safetensor bytes to a numpy array.

    BF16/F16 are widened to float32 to match the existing compiler behavior
    (the .slnc file stores float32 when not quantized). I64/I32 are preserved.
    """
    np_dtype, _ = _SAFETENSORS_DTYPES.get(dtype_str, (np.float32, 4))
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if dtype_str == "BF16":
        f32 = np.zeros(arr.shape, dtype=np.float32)
        f32.view(np.uint32)[:][:] = arr.astype(np.uint32) << 16
        return f32
    if dtype_str == "F16":
        return arr.astype(np.float32)
    return arr


def _crc32_update(data: bytes, crc: int) -> int:
    """Incrementally update a CRC32 (equals _crc32 of the concatenation)."""
    import zlib

    return zlib.crc32(data, crc) & 0xFFFFFFFF


def _widen_to_f32(raw: bytes, dtype_str: str) -> np.ndarray:
    """Widen one chunk of safetensor bytes to float32, matching compile_from_dict.

    BF16 needs the special shift (uint16 -> uint32 << 16 -> float32 view);
    F16 widens directly; F32 passes through; I64/I32 convert.
    """
    arr = np.frombuffer(raw, dtype=_safetensors_dtype_to_numpy(dtype_str))
    if dtype_str == "BF16":
        f32 = np.zeros(arr.shape, dtype=np.float32)
        f32.view(np.uint32)[:] = arr.astype(np.uint32) << 16
        return f32
    if dtype_str == "F16":
        return arr.astype(np.float32)
    return arr.astype(np.float32, copy=False)


def _tied_duplicate(
    f,
    header: dict,
    header_data_offset: int,
    head: str,
    emb: str,
    chunk: int = STREAM_CHUNK_BYTES,
) -> bool:
    """Whether two safetensors tensors are byte-identical, streamed in chunks.

    Exact byte comparison (no hashing) with O(chunk) memory — the head and its
    embedding can each be hundreds of MB (0.5B embed ~544 MB float32), so
    materializing either one would defeat the streaming memory bound.
    """
    a = header[head]["data_offsets"]
    b = header[emb]["data_offsets"]
    if (a[1] - a[0]) != (b[1] - b[0]):
        return False
    if header[head].get("dtype") != header[emb].get("dtype"):
        return False
    if tuple(header[head]["shape"]) != tuple(header[emb]["shape"]):
        return False

    pos_a = header_data_offset + a[0]
    pos_b = header_data_offset + b[0]
    remaining = a[1] - a[0]
    while remaining > 0:
        n = min(chunk, remaining)
        f.seek(pos_a)
        fa = f.read(n)
        f.seek(pos_b)
        fb = f.read(n)
        if fa != fb:
            return False
        pos_a += n
        pos_b += n
        remaining -= n
    return True


class StreamingSLNCCompiler(SLNCCompiler):
    """Memory-efficient .slnc compiler that streams tensors one at a time.

    The implementation used by ``SLNCCompiler.compile`` /
    ``compile_from_directory`` and by the model loaders, so converting a
    HuggingFace checkpoint never materializes every tensor or even a whole
    tensor. Peak RAM is O(STREAM_CHUNK_BYTES) instead of O(total_model_size):
    a 0.5B model is ~2 GB at float32, and the old read_weights +
    compile_from_dict path needed 4-6 GB (OOM on constrained hosts).

    Uses the same layout and encoding as ``compile_from_dict``; the only
    difference is *when* tensor data is materialized (one at a time vs. all
    at once). A tied LM head is dropped when byte-identical to its embedding
    (the loader reconstructs the tie from absence), matching
    ``compile_from_dict``.
    """

    def compile_from_safetensors(
        self,
        safetensors_path: Path,
        config: dict,
        output: str,
        quantize: bool | str = False,
        on_tensor: Callable[[str, int, int], None] | None = None,
    ) -> str:
        """Compile a safetensors file to .slnc, streaming one tensor at a time.

        Peak memory is O(STREAM_CHUNK_BYTES) regardless of tensor size: tensor
        data is read, transformed and written in fixed-size chunks (the 0.5B
        embedding alone is ~544 MB at float32). A tied LM head is dropped when
        byte-identical to its embedding (the loader reconstructs the tie from
        absence), matching ``compile_from_dict``.
        """
        import struct
        import json as _json

        do_quant = quantize is True or (
            isinstance(quantize, str) and quantize.lower() == "int8"
        )

        # ── Pass 1: read safetensors header only (metadata, no tensor data) ──
        with open(str(safetensors_path), "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = _json.loads(f.read(header_len))
            header_data_offset = 8 + header_len

            weight_keys = {k for k in header if not k.startswith("__")}

            # Tied-head dedup (card 20261122_085516): a byte-identical LM head
            # is pure duplication — the loader reconstructs the tie from
            # ABSENCE, so drop it and keep the file/load RAM at the real size.
            # Streamed in chunks so a 544 MB embedding never enters RAM.
            for head, emb in self._TIED_HEAD_PAIRS:
                if head in weight_keys and emb in weight_keys and _tied_duplicate(
                    f, header, header_data_offset, head, emb
                ):
                    logger.info(
                        "Dropping %s: byte-identical to %s (tied embedding)",
                        head,
                        emb,
                        extra={"tag": "INFRA"},
                    )
                    weight_keys.discard(head)

        # Ordered tensor metadata (name, shape, dtype_str, st_offset, st_size),
        # sharing the single ordering implementation with compile_from_dict.
        tensor_meta: list[tuple[str, tuple[int, ...], str, int, int]] = []
        for name in _ordered_tensor_names(config, weight_keys):
            info = header[name]
            offs = info["data_offsets"]
            tensor_meta.append(
                (name, tuple(info["shape"]), info["dtype"], offs[0], offs[1] - offs[0])
            )

        if len(tensor_meta) > MAX_TENSOR_COUNT:
            raise ValueError(f"Too many tensors: {len(tensor_meta)} (max {MAX_TENSOR_COUNT})")

        # Validate ndim
        for name, shape, _, _, _ in tensor_meta:
            if len(shape) > MAX_NDIM:
                raise ValueError(f"Tensor {name} has {len(shape)} dims (max {MAX_NDIM})")

        # Build shape lookup
        shape_map = {name: shape for name, shape, _, _, _ in tensor_meta}

        # ── Compute layout ──
        config_json = json.dumps(config, sort_keys=True).encode()
        header_size = compute_header_size(config_json)

        # Compute tensor entry sizes (for table sizing)
        entries_for_size = []
        for name, shape, dtype_str, _, _ in tensor_meta:
            ndim = len(shape)
            if do_quant:
                dummy_size = int(np.prod(shape))  # int8
            else:
                storage_dtype = _safetensors_storage_dtype(dtype_str)
                dummy_size = int(np.prod(shape)) * storage_dtype.itemsize
            entries_for_size.append((name, 0, dummy_size, ndim, None, 0))

        tensor_table_size = compute_tensor_table_size(entries_for_size, quantized=do_quant)

        # Compute offsets
        data_start = _align(header_size + tensor_table_size)
        current_offset = data_start

        self._tensor_entries: list[tuple[str, int, int, np.dtype, int, int, float]] = []
        for name, shape, dtype_str, _, _ in tensor_meta:
            ndim = len(shape)
            if do_quant:
                stor_dtype = np.dtype(np.int8)
                tensor_bytes_size = int(np.prod(shape))
            else:
                stor_dtype = _safetensors_storage_dtype(dtype_str)
                tensor_bytes_size = int(np.prod(shape)) * stor_dtype.itemsize

            if self._config.align_tensors:
                current_offset = _align_offset(current_offset)
            self._tensor_entries.append(
                (name, current_offset, tensor_bytes_size, stor_dtype, ndim, 0, 1.0)
            )
            current_offset += tensor_bytes_size

        # Compute flags
        flags = self._config.to_flags()
        if do_quant:
            flags |= FLAG_QUANTIZED_INT8

        # ── Write file ──
        with open(output, "wb") as f:
            # Header: magic + version + flags
            f.write(MAGIC)
            f.write(struct.pack("<I", VERSION))
            f.write(struct.pack("<I", flags))

            # Model metadata (64 bytes)
            n_layer_val = config.get("n_layer", config.get("num_hidden_layers", 0))
            n_embd = config.get("n_embd", config.get("hidden_size", 0))
            n_head = config.get("n_head", config.get("num_attention_heads", 0))
            n_inner = config.get("n_inner", config.get("intermediate_size", n_embd * 4))
            vocab_size = config.get("vocab_size", 0)
            n_positions = config.get("n_positions", config.get("max_position_embeddings", 1024))
            block_count = n_layer_val
            tensor_count = len(tensor_meta)

            f.write(struct.pack("<I", n_layer_val))
            f.write(struct.pack("<I", n_embd))
            f.write(struct.pack("<I", n_head))
            f.write(struct.pack("<I", n_inner))
            f.write(struct.pack("<I", vocab_size))
            f.write(struct.pack("<I", n_positions))
            f.write(struct.pack("<I", block_count))
            f.write(struct.pack("<I", self._compute_block_size(config)))
            f.write(struct.pack("<I", tensor_count))
            f.write(struct.pack("<I", data_start))

            # Reserved region (24 bytes)
            reserved_start_pos = f.tell()
            f.write(b"\x00" * 24)  # placeholder for header CRC

            # Config JSON
            f.write(struct.pack("<I", len(config_json)))
            f.write(config_json)

            # Pad to alignment
            current = f.tell()
            if current < header_size:
                f.write(b"\x00" * (header_size - current))

            # Write header CRC
            if self._config.write_header_crc:
                f_pos = f.tell()
                f.seek(0)
                header_data = f.read(header_size)
                f.seek(f_pos)
                header_crc = _crc32(header_data)
                f.seek(reserved_start_pos)
                f.write(struct.pack("<I", header_crc))
                f.seek(f_pos)

            # Tensor table (with crc=0 and scale=1.0 placeholders; both patched
            # after each tensor is streamed so peak memory stays O(tensor))
            is_quant = bool(flags & FLAG_QUANTIZED_INT8)
            crc_positions: list[int] = []  # file position of each crc field
            scale_positions: list[int] = []  # file position of each quant scale
            for entry in self._tensor_entries:
                name, offset, data_bytes, dtype, ndim, crc, scale = entry
                name_bytes = name.encode()
                if len(name_bytes) > MAX_NAME_LEN:
                    raise ValueError(
                        f"Tensor name too long: {name} ({len(name_bytes)} > {MAX_NAME_LEN})"
                    )

                f.write(struct.pack("<I", len(name_bytes)))
                f.write(name_bytes)
                f.write(struct.pack("<Q", offset))
                f.write(struct.pack("<I", data_bytes))
                f.write(struct.pack("<I", ndim))
                shape = shape_map[name]
                for dim in shape:
                    f.write(struct.pack("<I", dim))
                f.write(struct.pack("<I", dtype_to_code(dtype)))
                crc_positions.append(f.tell())  # position of crc field
                f.write(struct.pack("<I", crc))  # crc=0 placeholder
                if is_quant:
                    scale_positions.append(f.tell())
                    f.write(struct.pack("<f", float(scale)))

            # Pad to data start
            current = f.tell()
            if current < data_start:
                f.write(b"\x00" * (data_start - current))

            # ── Tensor data — stream one tensor at a time ──
            header_data_offset = 8 + header_len
            end_of_data = data_start

            with open(str(safetensors_path), "rb") as sf:
                # Build lookups: name -> (st_offset, st_size) and name -> dtype_str
                st_lookup = {name: (st_off, st_size) for name, _, _, st_off, st_size in tensor_meta}
                dtype_lookup = {name: dtype_str for name, _, dtype_str, _, _ in tensor_meta}

                for i, entry in enumerate(self._tensor_entries):
                    name, offset, data_bytes_size, dtype, ndim, _, scale = entry

                    # Align before writing
                    current_pos = f.tell()
                    if current_pos < offset:
                        f.write(b"\x00" * (offset - current_pos))

                    # Read raw tensor data from safetensors (one tensor at a time,
                    # in fixed-size chunks so peak RAM is O(STREAM_CHUNK_BYTES)
                    # rather than O(tensor size)).
                    st_off, st_size = st_lookup[name]
                    dtype_str = dtype_lookup[name]

                    # Align before writing
                    current_pos = f.tell()
                    if current_pos < offset:
                        f.write(b"\x00" * (offset - current_pos))
                    elif current_pos > offset:
                        f.seek(offset)

                    crc = 0
                    if do_quant:
                        # Pass 1: max |value| over the whole tensor (chunked)
                        max_abs = 0.0
                        sf.seek(header_data_offset + st_off)
                        remaining = st_size
                        while remaining > 0:
                            raw = sf.read(min(STREAM_CHUNK_BYTES, remaining))
                            if not raw:
                                break
                            arr_f32 = _widen_to_f32(raw, dtype_str)
                            if arr_f32.size:
                                max_abs = max(max_abs, float(np.max(np.abs(arr_f32))))
                            remaining -= len(raw)
                        scale_val = max_abs / 127.0 if max_abs > 0 else 1.0

                        # Pass 2: quantize chunk-wise and write int8 output
                        sf.seek(header_data_offset + st_off)
                        remaining = st_size
                        while remaining > 0:
                            raw = sf.read(min(STREAM_CHUNK_BYTES, remaining))
                            if not raw:
                                break
                            arr_f32 = _widen_to_f32(raw, dtype_str)
                            q = encode_round_div(arr_f32, scale_val, -127, 127).astype(np.int8)
                            chunk_bytes = q.tobytes()
                            f.write(chunk_bytes)
                            crc = _crc32_update(chunk_bytes, crc)
                            remaining -= len(raw)
                    else:
                        # Non-quantized: widen F16/BF16 to float32, copy F32/I64/I32.
                        sf.seek(header_data_offset + st_off)
                        remaining = st_size
                        while remaining > 0:
                            raw = sf.read(min(STREAM_CHUNK_BYTES, remaining))
                            if not raw:
                                break
                            if dtype_str in ("F16", "BF16"):
                                chunk_bytes = _widen_to_f32(raw, dtype_str).tobytes()
                            else:
                                chunk_bytes = raw  # F32/I64/I32 already the stored dtype
                            f.write(chunk_bytes)
                            crc = _crc32_update(chunk_bytes, crc)
                            remaining -= len(raw)

                    # Patch CRC in tensor table (go back, write, return to end)
                    crc_pos = crc_positions[i]
                    f.seek(crc_pos)
                    f.write(struct.pack("<I", crc))
                    if is_quant:
                        f.seek(scale_positions[i])
                        f.write(struct.pack("<f", float(scale_val)))
                    f.seek(offset + data_bytes_size)

                    if on_tensor is not None:
                        on_tensor(name, i + 1, len(self._tensor_entries))

        return output
