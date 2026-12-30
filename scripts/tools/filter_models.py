#!/usr/bin/env python3
"""
Filter HuggingFace models from the SloughGPT registry.

Usage:
    python3 scripts/tools/filter_models.py --org google --size small
    python3 scripts/tools/filter_models.py --tag chat --tag instruction --max-memory-fp16 8
    python3 scripts/tools/filter_models.py --quant q4_k_m --min-params 1000000000 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

# Allow running from repo root without install
sys.path.insert(0, "/workspace/sloughgpt")

from domain.training._internal.huggingface.model_map import (
    HF_MODELS,
    ModelSize,
    search_models,
)


def _row(m) -> dict[str, Any]:
    return {
        "model_id": m.model_id,
        "name": m.name,
        "size": m.size.value,
        "params": m.params,
        "context_length": m.context_length,
        "recommended_quantization": m.recommended_quantization,
        "memory_fp16_gb": m.memory_fp16_gb,
        "memory_int8_gb": m.memory_int8_gb,
        "memory_q4_gb": m.memory_q4_gb,
        "organization": m.organization,
        "tags": m.tags,
        "description": m.description,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Filter HuggingFace models from the SloughGPT registry."
    )
    parser.add_argument("--org", help="Filter by organization (e.g. google, meta, microsoft)")
    parser.add_argument(
        "--size",
        choices=[s.value for s in ModelSize],
        help="Filter by size tier: small, medium, large, xlarge",
    )
    parser.add_argument(
        "--tag",
        action="append",
        help="Filter by tag (can repeat, e.g. --tag chat --tag instruction)",
    )
    parser.add_argument("--min-params", type=int, help="Minimum parameter count")
    parser.add_argument("--max-params", type=int, help="Maximum parameter count")
    parser.add_argument("--min-context", type=int, help="Minimum context length")
    parser.add_argument("--quant", help="Filter by recommended quantization (e.g. q4_k_m, fp16)")
    parser.add_argument(
        "--max-memory-fp16", type=float, help="Max fp16 memory in GB"
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit results as JSON"
    )
    args = parser.parse_args()

    results = search_models(
        organization=args.org,
        size=ModelSize(args.size) if args.size else None,
        tags=args.tag,
    )

    if args.min_params is not None:
        results = [m for m in results if m.params >= args.min_params]
    if args.max_params is not None:
        results = [m for m in results if m.params <= args.max_params]
    if args.min_context is not None:
        results = [m for m in results if m.context_length >= args.min_context]
    if args.quant:
        results = [m for m in results if m.recommended_quantization == args.quant]
    if args.max_memory_fp16 is not None:
        results = [m for m in results if m.memory_fp16_gb <= args.max_memory_fp16]

    if args.json:
        print(json.dumps([_row(m) for m in results], indent=2))
        return 0

    if not results:
        print("No models matched.")
        return 0

    print(
        f"{'MODEL_ID':<40} {'SIZE':<8} {'PARAMS':>12} {'CTX':>6} {'QUANT':<12} {'FP16_GB':>8} {'ORG':<14} TAGS"
    )
    print("-" * 120)
    for m in results:
        print(
            f"{m.model_id:<40} {m.size.value:<8} {m.params:>12,} {m.context_length:>6} "
            f"{m.recommended_quantization:<12} {m.memory_fp16_gb:>8.1f} {m.organization:<14} {','.join(m.tags)}"
        )
    print(f"\n{len(results)} model(s) matched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
