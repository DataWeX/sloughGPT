"""soul → slnc bridge — pure format conversion for the owned architecture.

Converts a native ``.soul`` checkpoint (SloughGPTTrainer output) into a
``.slnc`` file without any HuggingFace import. Tensor names stay identity
(native layout); tokenizer/vocab metadata is embedded in the SLNC config
so ``from_slnc`` can rebuild a char/tree tokenizer without HF.

Usage:
    from domain.infrastructure._internal.soul_to_slnc import soul_to_slnc
    soul_to_slnc("models/slonet-native/foo.soul", "models/slonet-native/foo.slnc")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("slo.infrastructure.soul_to_slnc")


def build_slnc_config_from_soul(soul: Any, state_dict: dict) -> dict:
    """Build an SLNC config dict from soul metadata + weights (no HF)."""
    meta = soul.metadata if hasattr(soul, "metadata") else {}
    cfg = meta.get("config") or {}
    n_embed = int(
        cfg.get("n_embed")
        or next(
            (v.shape[1] for k, v in state_dict.items() if k == "tok_emb.weight" and v.ndim == 2),
            128,
        )
    )
    n_layer = int(
        cfg.get("n_layer") or sum(1 for k in state_dict if k.endswith(".attn_norm.weight")) or 1
    )
    n_head = int(cfg.get("n_head") or 4)
    block_size = int(cfg.get("block_size") or 128)
    # Training block size is not the serving context. RoPE models carry no
    # absolute position table, so their usable window is max_seq_len (the
    # trainer's config), and capping n_positions at block_size made a compiled
    # checkpoint reject any prompt longer than one training window — a chat
    # system prompt alone overflows 128. Learned-position models are still
    # pinned to their table's size.
    max_positions = int(cfg.get("max_seq_len") or block_size)
    vocab_size = int(meta.get("vocab_size") or cfg.get("vocab_size") or 256)

    # Intermediate dim from w1/w3 (out features)
    n_inner = n_embed * 4
    for k, v in state_dict.items():
        if k.endswith(".ff.w1.weight") and v.ndim == 2:
            n_inner = int(v.shape[0])
            break

    use_rope = True if cfg.get("use_rope") is None else bool(cfg["use_rope"])
    positions = max_positions if use_rope else block_size

    # Activation is a property of the trained function, not of weight topology:
    # a gated FFN (w1/w3) gates GELU just as validly as SiLU. Presence of w3
    # therefore says nothing about the activation — inferring "swiglu" from it
    # served GELU checkpoints (e.g. this model, and GPT-2's synthesized gate)
    # through a SiLU forward. Older .soul files predate the field and were
    # trained with SloFeedForward's GELU default.
    _act = str(cfg.get("activation") or "gelu").lower()
    _hidden_act = "silu" if _act in ("silu", "swiglu") else "gelu"

    config: dict[str, Any] = {
        "architectures": ["SloTransformer"],
        "model_type": str(cfg.get("model_type") or "sloughgpt"),
        "n_embd": n_embed,
        "hidden_size": n_embed,
        "n_layer": n_layer,
        "num_hidden_layers": n_layer,
        "n_head": n_head,
        "num_attention_heads": n_head,
        "n_positions": positions,
        "max_position_embeddings": positions,
        # Provenance: the window the model was trained in, distinct from the
        # window it can serve.
        "training_block_size": block_size,
        "n_inner": n_inner,
        "intermediate_size": n_inner,
        "vocab_size": vocab_size,
        "native_arch": True,
        "native_activation": "swiglu" if _hidden_act == "silu" else "gelu",
        # SloughGPTModel trains with RoPE — mark it so build_model_from_config
        # reconstructs the same architecture (no absolute pos_emb).
        "position_embedding_type": "rope",
        "rope_theta": 10000.0,
        # Explicit arch flags (also present in newer .soul config blocks).
        "use_rope": use_rope,
        "norm_type": cfg.get("norm_type") or "rms_norm",
        # SloughGPTModel / SloTransformer default norm is RMSNorm
        "rms_norm_eps": 1e-5,
        # build_model_from_config maps silu → SwiGLU, everything else → GELU.
        "hidden_act": _hidden_act,
        "slo_tokenizer": _embed_tokenizer(meta),
    }
    return config


def _embed_tokenizer(meta: dict) -> dict | None:
    """Embed tokenizer/vocab info so from_slnc need not hit HuggingFace."""
    stoi = meta.get("stoi")
    itos = meta.get("itos")
    tok = meta.get("tokenizer")
    chars = meta.get("chars")
    if not stoi and not itos and not tok:
        return None
    payload: dict[str, Any] = {}
    if isinstance(tok, dict):
        # token_tree or other structured tokenizer — pass through
        payload["type"] = tok.get("type", "unknown")
        payload["tokenizer"] = tok
    else:
        payload["type"] = "char"
    if stoi:
        payload["stoi"] = stoi
    if itos:
        # JSON keys may be ints; keep as-is for roundtrip via _CharTokenizer
        payload["itos"] = itos
    if chars:
        payload["chars"] = chars
    if meta.get("vocab_size"):
        payload["vocab_size"] = meta["vocab_size"]
    return payload


def soul_to_slnc(
    soul_path: str | Path,
    slnc_path: str | Path,
    quantize: bool | str = False,
) -> str:
    """Compile a native ``.soul`` checkpoint into ``.slnc``.

    Args:
        soul_path: Path to the ``.soul`` file.
        slnc_path: Output ``.slnc`` path.
        quantize: Passed through to ``SLNCCompiler.compile_from_dict``.

    Returns:
        Path to the created ``.slnc`` file.

    Raises:
        FileNotFoundError: If ``soul_path`` does not exist.
        ValueError: If the soul file is invalid.
    """
    from domain.inference._internal.slo_format import load_soul
    from domain.infrastructure._internal.slnc.compiler import SLNCCompiler

    soul_path = Path(soul_path)
    slnc_path = Path(slnc_path)
    if not soul_path.exists():
        raise FileNotFoundError(f".soul not found: {soul_path}")

    soul, state_dict = load_soul(str(soul_path))
    if not state_dict:
        raise ValueError(f"Empty .soul (no weights): {soul_path}")

    # Fold LoRA/IA3 adapters into the base weights. The .slnc layout has no
    # slot for adapters, so compiling without this merge produced a file that
    # was byte-smaller than the fine-tune it claimed to be: the base model
    # with the trained delta silently gone. Merging makes the artifact the
    # model (the checkpoint keeps the separable adapter form).
    from domain.training._internal.lora import merge_lora_state_dict

    lora_meta = getattr(soul, "metadata", None) or {}
    lora_meta = lora_meta.get("lora") or {}
    state_dict, lora_info = merge_lora_state_dict(
        state_dict, rank=lora_meta.get("rank"), alpha=lora_meta.get("alpha")
    )
    if lora_info["merged"]:
        logger.info(
            "soul_to_slnc: merged %d LoRA adapter(s) into base weights (rank=%s alpha=%s)",
            lora_info["merged"],
            lora_info["rank"],
            lora_info["alpha"],
            extra={"tag": "INFRA"},
        )

    # Ensure lm_head exists for native layout ordering (tied weights)
    if "lm_head.weight" not in state_dict and "tok_emb.weight" in state_dict:
        state_dict = dict(state_dict)
        state_dict["lm_head.weight"] = state_dict["tok_emb.weight"]

    config = build_slnc_config_from_soul(soul, state_dict)
    if lora_info["merged"]:
        # Provenance: the .slnc carries merged weights, not a pristine base.
        config["lora_merged"] = lora_info["merged"]
        config["lora_rank"] = lora_info["rank"]
        config["lora_alpha"] = lora_info["alpha"]
    slnc_path.parent.mkdir(parents=True, exist_ok=True)

    out = SLNCCompiler().compile_from_dict(config, state_dict, str(slnc_path), quantize=quantize)
    logger.info(
        "soul_to_slnc: %s → %s (%d tensors, vocab=%s)",
        soul_path,
        out,
        len(state_dict),
        config.get("vocab_size"),
        extra={"tag": "INFRA"},
    )
    return out
