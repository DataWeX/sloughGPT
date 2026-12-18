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
from domain.cognition._internal.preagent.health import (
    HealthObservation,
    observe_all,
    observe_mole,
    observe_local,
    write_observations,
)
from domain.cognition._internal.preagent.catering import CateringPlan, cater_from_mole
from domain.cognition._internal.preagent.ops import (
    OpSpec,
    PendingOp,
    registry,
)
from domain.cognition._internal.preagent.train_feedback import (
    DEFAULT_FEEDBACK_PATH,
    count_pairs,
    feedback_path_exists,
    write_corrected_pair,
)

__all__ = [
    "Intent",
    "ReplayBuffer",
    "evaluate",
    "suggest",
    "HealthObservation",
    "observe_all",
    "observe_mole",
    "observe_local",
    "write_observations",
    "CateringPlan",
    "cater_from_mole",
    "OpSpec",
    "PendingOp",
    "registry",
    "write_corrected_pair",
    "count_pairs",
    "feedback_path_exists",
    "DEFAULT_FEEDBACK_PATH",
]
