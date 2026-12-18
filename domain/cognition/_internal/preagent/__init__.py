"""Preagent — core self-loop monitor agent.

Public API:
    from domain.cognition._internal.preagent import Intent, ReplayBuffer, evaluate, suggest, OpSpec, registry

Layers:
    monitor   — observe I/O at domain seams, write .txt replays
    evaluate  — actual vs. intended, external verifiers only
    suggest   — AST-based patch candidates (suggest-only)
    apply     — human-gated (grib self-loop approve <op-id>)
    train     — approved pairs into SloughGPTTrainer (no fourth loop)
"""

from domain.cognition._internal.preagent.intent import Intent
from domain.cognition._internal.preagent.replay import ReplayBuffer
from domain.cognition._internal.preagent.evaluate import evaluate
from domain.cognition._internal.preagent.suggest import suggest
from domain.cognition._internal.preagent.ops import OpSpec, registry

__all__ = [
    "Intent",
    "ReplayBuffer",
    "evaluate",
    "suggest",
    "OpSpec",
    "registry",
]
