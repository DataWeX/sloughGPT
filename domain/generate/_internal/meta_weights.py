"""Meta-weight nudge seam — single declaration.

Feedback-driven sampling adjustments (temperature, top_p, top_k,
repetition_penalty). ONE implementation; the generate engine and the
inference router both import from here.

Facts that govern the result (card 20261101_182428):
  * SAFE_BAND (domain.feedback) — the ONE generation-safe authority. Applied
    to every feedback-moved, non-explicit value at the merge seam, so a cache
    hit, a mock, or an unbanded producer can never restore the repetition-loop
    hazard (repetition_penalty < 1 REWARDS emitted tokens, so a finished
    answer replays until max_tokens).
  * _SCHEMA_BOUNDS — wire validation; mirrors GenerateRequest Field
    constraints (drift-gated by tests/test_meta_weights_clamp.py).
  * SLO_META_WEIGHT_NUDGE — env gate, default "0" (dark). Ships off because
    feedback steering belongs to the context stack
    (domain/context -> ContextCore -> prompt). Set "1" to restore the
    sampler-side nudge for A/B measurement.
  * The cache holds the NUDGE (user_id + message_hash -> delta), never the
    merged result, so one request's explicit field set never leaks into
    another's.
  * Explicit params (model_fields_set) pass through verbatim — user intent
    outranks a derived heuristic.
  * Silent feedback (nudge == 0) never bands user config; a base already
    outside SAFE_BAND makes feedback abstain entirely.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Collection
from typing import Any

from domain.feedback import SAFE_BAND

logger = logging.getLogger("slo.generate.meta_weights")

# SCHEMA bounds only — what the wire accepts (GenerateRequest Field
# constraints). Nudged values are clamped here so a feedback-derived
# adjustment can never push a defaulted param outside the schema the request
# itself is validated against.
#
# This is NOT the generation-safety bound (card 20261101_182428): schema
# validity and generation safety are different facts. rep 0.5 is schema-valid
# and actively REWARDS repetition — safety lives in ONE place, SAFE_BAND,
# applied to every feedback-moved value in the merge loop.
_SCHEMA_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0.0, 500.0),
    "repetition_penalty": (0.5, 2.0),
}

# 5-second nudge cache (user_id + message hash -> delta). Holds the NUDGE,
# never the merged result, so one request's explicit set never leaks into
# another's.
_META_WEIGHT_CACHE: dict[str, tuple[float, dict[str, float]]] = {}
_META_WEIGHT_CACHE_TTL = 5.0  # seconds
_META_WEIGHT_CACHE_MAX = 1000
_META_WEIGHT_CACHE_LOCK = threading.Lock()

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _meta_weight_nudge_enabled() -> bool:
    """Whether feedback may still move sampling parameters."""
    return (
        os.environ.get("SLO_META_WEIGHT_NUDGE", "0").strip().lower() in _TRUTHY
    )


def _apply_meta_weights(
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    user_message: str,
    user_id: str = "default",
    explicit: Collection[str] = (),
    on_cache_clear: Callable[[int], None] | None = None,
) -> dict[str, float]:
    """Apply feedback-driven meta-weight adjustments to generation params.

    Returns a dict of parameters to pass to the provider. Non-explicit params
    that feedback moved are clamped into SAFE_BAND (the one generation-safe
    authority) before the schema clamp.

    Disabled by default (``SLO_META_WEIGHT_NUDGE=0``) returns the caller's
    params untouched.

    ``on_cache_clear(n)``, when given, is invoked with the number of entries
    discarded when the cache overflows — the router plugs ``safe_audit_log``
    here; the engine logs only.
    """
    requested = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }

    if not _meta_weight_nudge_enabled():
        return dict(requested)

    cache_key = f"{user_id}:{hash(user_message)}"
    now = time.monotonic()

    nudge: dict[str, float] | None = None
    with _META_WEIGHT_CACHE_LOCK:
        cached = _META_WEIGHT_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _META_WEIGHT_CACHE_TTL:
            nudge = cached[1]

    if nudge is None:
        try:
            from domain.feedback import get_meta_weight_manager

            manager = get_meta_weight_manager()
            adj = manager.get_adjustment(
                user_message=user_message,
                k=5,
                user_id=user_id,
            )
            neutral = manager.neutral_weights
            nudge = {
                "temperature": adj.temperature - neutral.temperature,
                "top_p": adj.top_p - neutral.top_p,
                "top_k": adj.top_k - neutral.top_k,
                "repetition_penalty": adj.repetition_penalty - neutral.repetition_penalty,
            }
            if adj.temperature > 1.2 or adj.top_k < 10:
                logger.warning(
                    "Meta-weight adjustment produced extreme values: temp=%.2f top_k=%d user=%s",
                    adj.temperature,
                    adj.top_k,
                    user_id,
                )
            with _META_WEIGHT_CACHE_LOCK:
                _META_WEIGHT_CACHE[cache_key] = (now, nudge)
                if len(_META_WEIGHT_CACHE) > _META_WEIGHT_CACHE_MAX:
                    n = len(_META_WEIGHT_CACHE)
                    logger.info(
                        "Meta-weight cache overflow, clearing %d entries", n
                    )
                    if on_cache_clear is not None:
                        try:
                            on_cache_clear(n)
                        except Exception:
                            logger.debug("on_cache_clear callback failed", exc_info=True)
                    _META_WEIGHT_CACHE.clear()
        except Exception as e:
            logger.debug("Meta-weight adjustment failed: %s", e)
            nudge = {}

    merged: dict[str, float] = {}
    for param, value in requested.items():
        if param in explicit:
            # Explicit user intent: pydantic already validated it against the
            # request schema — pass through verbatim.
            merged[param] = value
            continue
        n = nudge.get(param, 0)
        nudged = value + n
        if n:
            # Generation safety at the USE seam: the band must hold for every
            # path a nudge can arrive on — a cache hit, a mock, an unbanded
            # producer — not just inside get_adjustment().
            lo_b, hi_b = SAFE_BAND[param]
            nudged = (
                min(max(nudged, lo_b), hi_b) if lo_b <= value <= hi_b else value
            )
        lo, hi = _SCHEMA_BOUNDS[param]
        nudged = min(max(nudged, lo), hi)
        if param == "top_k":
            nudged = int(round(nudged))
        merged[param] = nudged
    return merged


__all__ = [
    "SAFE_BAND",
    "_SCHEMA_BOUNDS",
    "_META_WEIGHT_CACHE",
    "_META_WEIGHT_CACHE_TTL",
    "_META_WEIGHT_CACHE_MAX",
    "_META_WEIGHT_CACHE_LOCK",
    "_meta_weight_nudge_enabled",
    "_apply_meta_weights",
]
