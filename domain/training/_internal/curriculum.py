"""
AlgorithmicCurriculum — loss-weighted, battery-metaphor curriculum.

No fixed ratios. No manual step boundaries. The curriculum ADAPTS based on
model behavior:

  - Voltage = EMA loss per modality (high = drains fast, needs more training)
  - Charge  = plateau detection (low slope = charged enough, back off)
  - Phase   = derived from charge levels (real-life → fair-life → good-life)

Like a battery: modalities with high loss are "discharged" and get more
allocation. When loss plateaus, the modality is "charged" and allocation drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import logging
import numpy as np

logger = logging.getLogger("slo.curriculum")


@dataclass
class CurriculumState:
    """Runtime state for algorithmic curriculum."""

    step: int = 0
    modality_losses: dict[str, list[float]] = field(default_factory=dict)
    modality_steps: dict[str, int] = field(default_factory=dict)
    total_tokens_seen: dict[str, int] = field(default_factory=dict)
    # "Charge" per modality: 0.0 = needs training, 1.0 = saturated
    modality_charge: dict[str, float] = field(default_factory=dict)


class AlgorithmicCurriculum:
    """
    Curriculum that allocates training budget based on per-modality loss.

    Principles:
    - Track EMA loss per modality (like battery voltage)
    - Allocate more steps to modalities with higher loss (draining faster)
    - Reduce allocation when loss plateaus (charged)
    - Auto-transition phases based on convergence, not step counts
    """

    def __init__(
        self,
        adapters: dict[str, Any],  # modality_name → BatchArray
        min_ratio: float = 0.05,
        max_ratio: float = 0.60,
        smoothing: float = 0.99,
        plateau_window: int = 500,
        plateau_threshold: float = 0.001,
        seed: int = 42,
    ):
        self.adapters = adapters
        self.modalities = list(adapters.keys())
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.smoothing = smoothing
        self.plateau_window = plateau_window
        self.plateau_threshold = plateau_threshold
        self.rng = np.random.default_rng(seed)

        self.state = CurriculumState()
        for m in self.modalities:
            self.state.modality_charge[m] = 0.0
            self.state.modality_steps[m] = 0
            self.state.total_tokens_seen[m] = 0
            self.state.modality_losses[m] = []

        self._ema_losses: dict[str, float] = {}
        self._loss_history: dict[str, list[float]] = {m: [] for m in self.modalities}

    # ── Sampling ──────────────────────────────────────────────────────

    def sample_batch(self, batch_size: int) -> dict[str, Any]:
        """
        Sample a mixed batch according to CURRENT learned ratios.

        Returns:
            dict with:
              - tokens: (B, T) int64 padded token array
              - modality: list[str] length B (modality per sample)
              - metadata: list[dict] length B (adapter name, idx)
        """
        ratios = self.compute_ratios()
        allocations = self._allocate_batch(batch_size, ratios)

        batch_tokens = []
        batch_modality = []
        batch_metadata = []

        for modality in self.modalities:
            count = allocations.get(modality, 0)
            if count == 0:
                continue
            adapter = self.adapters[modality]
            adapter_len = len(adapter)
            if adapter_len == 0:
                continue
            for _ in range(count):
                idx = int(self.rng.integers(0, adapter_len))
                tokens = adapter[idx]  # (T,) int64
                batch_tokens.append(tokens)
                batch_modality.append(modality)
                batch_metadata.append({"adapter": modality, "idx": idx})
                self.state.total_tokens_seen[modality] = (
                    self.state.total_tokens_seen.get(modality, 0) + len(tokens)
                )
                self.state.modality_steps[modality] = (
                    self.state.modality_steps.get(modality, 0) + 1
                )

        if not batch_tokens:
            # Fallback: sample from first available adapter
            mod = self.modalities[0]
            adapter = self.adapters[mod]
            idx = int(self.rng.integers(0, len(adapter)))
            batch_tokens = [adapter[idx]]
            batch_modality = [mod]
            batch_metadata = [{"adapter": mod, "idx": idx}]

        # Pad to same length
        max_len = max(len(t) for t in batch_tokens)
        pad_token = 262146  # PAD
        padded = np.full((len(batch_tokens), max_len), pad_token, dtype=np.int64)
        for i, t in enumerate(batch_tokens):
            padded[i, : len(t)] = t

        return {
            "tokens": padded,
            "modality": batch_modality,
            "metadata": batch_metadata,
        }

    # ── Ratio computation ─────────────────────────────────────────────

    def compute_ratios(self) -> dict[str, float]:
        """Compute allocation ratios from EMA losses.

        Inverse loss weighting: higher loss → higher allocation.
        Clamped to [min_ratio, max_ratio].
        """
        if not self._ema_losses:
            # Cold start: uniform
            n = len(self.modalities)
            return {m: 1.0 / n for m in self.modalities}

        # Inverse loss weighting
        inv_losses = {
            m: 1.0 / max(self._ema_losses.get(m, 1.0), 1e-6) for m in self.modalities
        }
        total = sum(inv_losses.values())
        ratios = {m: v / total for m, v in inv_losses.items()}

        # Clamp to bounds
        for m in ratios:
            ratios[m] = float(np.clip(ratios[m], self.min_ratio, self.max_ratio))

        # Renormalize
        total = sum(ratios.values())
        if total > 0:
            ratios = {m: v / total for m, v in ratios.items()}

        return ratios

    def _allocate_batch(self, batch_size: int, ratios: dict[str, float]) -> dict[str, int]:
        """Allocate integer batch slots from ratios (largest remainder method)."""
        exact = {m: v * batch_size for m, v in ratios.items()}
        floors = {m: int(np.floor(v)) for m, v in exact.items()}
        remainders = {m: v - floors[m] for m, v in exact.items()}

        allocated = sum(floors.values())
        remaining = batch_size - allocated

        # Give remaining slots to largest remainders
        sorted_mods = sorted(remainders, key=remainders.get, reverse=True)
        for m in sorted_mods[:remaining]:
            floors[m] += 1

        return floors

    # ── Update ────────────────────────────────────────────────────────

    def update(self, loss: float, modality: str):
        """Call after each step with the loss and which modality it came from.

        Updates EMA loss and charge for the modality.
        """
        # EMA of loss per modality
        if modality not in self._ema_losses:
            self._ema_losses[modality] = loss
        else:
            self._ema_losses[modality] = (
                self.smoothing * self._ema_losses[modality]
                + (1 - self.smoothing) * loss
            )

        self._loss_history[modality].append(loss)
        self.state.modality_losses.setdefault(modality, []).append(loss)

        # Update "charge" — how saturated is this modality?
        history = self._loss_history[modality]
        if len(history) >= self.plateau_window:
            recent = history[-self.plateau_window:]
            slope = (recent[-1] - recent[0]) / self.plateau_window
            if abs(slope) < self.plateau_threshold:
                # Plateaued → increase charge (learned enough)
                self.state.modality_charge[modality] = min(
                    1.0, self.state.modality_charge[modality] + 0.01
                )
            else:
                # Still learning → discharge slightly
                self.state.modality_charge[modality] = max(
                    0.0, self.state.modality_charge[modality] - 0.001
                )

        self.state.step += 1

    # ── Phase ─────────────────────────────────────────────────────────

    def phase(self) -> str:
        """Current curriculum phase derived from charges, not step counts.

        Returns: "real-life" | "fair-life" | "good-life"
        """
        charges = self.state.modality_charge

        # Real Life: raw sensory modalities not yet charged
        sensory = {"image", "audio", "code", "exe"}
        if any(charges.get(m, 0) < 0.3 for m in sensory if m in charges):
            return "real-life"

        # Fair Life: sensory charged, reasoning not charged
        if charges.get("reasoning", 0) < 0.3:
            return "fair-life"

        # Good Life: everything charged
        return "good-life"

    def should_include_modality(self, modality: str) -> bool:
        """Whether to include a modality at current phase."""
        phase = self.phase()
        if phase == "real-life":
            return modality in {"image", "audio", "code", "exe"}
        elif phase == "fair-life":
            return modality in {"image", "audio", "reasoning"}
        else:  # good-life
            return modality == "reasoning"

    # ── Logging ───────────────────────────────────────────────────────

    def log_state(self) -> dict[str, Any]:
        """Return current curriculum state for logging."""
        return {
            "step": self.state.step,
            "phase": self.phase(),
            "ratios": self.compute_ratios(),
            "charges": dict(self.state.modality_charge),
            "ema_losses": dict(self._ema_losses),
            "steps_per_modality": dict(self.state.modality_steps),
            "tokens_per_modality": dict(self.state.total_tokens_seen),
        }


__all__ = [
    "AlgorithmicCurriculum",
    "CurriculumState",
]
