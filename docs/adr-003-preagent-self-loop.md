# ADR-003: Preagent — core self-loop agent

**Status:** proposed  
**Date:** 2026-12-18  
**Surface:** `domain/cognition/_internal/preagent/` (new), first seam `domain/agents/` tool execution  
**Plugin:** Mole (read-only monitoring, suggest-only)

## Problem

The stack has agent infrastructure (ToolSpec, AgentLoop, Mole plugin, `/self-train` router, session exporter, scatter gate) but no single core agent that owns the observe → evaluate → suggest → [approve] → apply → train loop. Changes drift across surfaces without a central evaluation point, and there is no path from observed stack behavior back into the single `SloughGPTTrainer` loop.

## Decision

Introduce **Preagent** as the core internal agent:

- **Health layer** (`health.py`) — observes stack health via Mole plugin (`run_mole()`), converts Mole `Finding`s into `HealthObservation` records, writes to `.txt` replay buffer. Mole is the health plugin; Preagent consumes it.
- **Catering layer** (`catering.py`) — self-catering: takes Mole findings, evaluates against `Intent` descriptors, emits `PatchCandidate`s for self-healing fixes. Suggest-only; never applies.
- **Evaluate layer** (`evaluate.py`) — `evaluate()` not `judge()`. Compares actual replay behavior against `Intent` descriptors using external verifiers only (owning tests, `gen_ts_contracts --check`, benchmark). Preagent cannot evaluate itself.
- **Suggest layer** (`suggest.py`) — AST-based patch candidates. Suggest-only; never applies.
- **Apply layer** — human-gated via `grib self-loop approve <op-id>` or `POST /self-loop/ops/{id}/approve`. Audit trail recorded (op id, principal, timestamp, diff hash).
- **Train layer** — approved corrected (input, expected_output) pairs flow into `SloughGPTTrainer` via the existing `selfgen_*` adapter seam. No fourth loop (scatter gate enforced).

## Replay format: `.txt`, not JSONL

Replay records are written as plain text blocks, one per observed call:

```
ts=2026-12-18T00:00:00Z op=health.observe domain=health module=preagent.health.api
input: {"component": "api", "check": "api.health_score"}
output: {"severity": "warn", "score": 65.0, "message": "...", "detail": "..."}
latency_ms: 0.0
error: false
descriptor_version: 1
---
```

Rationale: `.txt` is human-readable, grep-able, and dependency-free. JSONL is intentionally off — no schema enforcement at write time; evaluation happens at read time in `evaluate.py`.

## Turn structure (OOP, bigger than chat)

A `Turn` is not a chat pair. It is:

```
Turn {
  user: str
  assistant: str
  tool_calls: list[ToolCall]
  observations: list[Observation]
  synthesis: str
  verdict: str          # pass / fail / needs_review
  tags: dict[str, str]  # simple key-value metadata, not over-engineered
  metadata: dict[str, any]
}
```

Tags are simple key-value pairs (e.g. `{"domain": "agents", "seam": "tool_execute"}`). No nested schema, no versioning overhead.

## Permissions (`ops.py`)

Every op carries `auth_scope`, `requires_approval`, `idempotent`, `version`:

| Op | auth_scope | requires_approval | idempotent |
|----|-----------|-------------------|------------|
| observe | self_loop:read | no | yes |
| evaluate | self_loop:evaluate | no | yes |
| suggest | self_loop:suggest | no | yes |
| health | self_loop:read | no | yes |
| cater | self_loop:suggest | no | yes |
| apply | self_loop:write | yes | no |
| train | self_loop:train | yes | no |
| rollback | self_loop:write | yes | no |

Enforcement is centralized in `registry.execute` — no scattered permission checks. Preagent daemon holds only read/evaluate/suggest/health/cater scopes. Apply/train/rollback require human escalation.

## Mole

Mole is a plugin consumed by Preagent, not the agent itself. `domain/core/_internal/mole/` provides `run_mole()` (one-pass probe sweep) and `run_watch()` (always-on cadence). Preagent calls `run_mole()` for health observations and catering input. Mole remains suggest-only, read-only by construction.

## Self-train

Built into `domain/training/` via `SloughGPTTrainer`, not a separate router surface. Preagent feeds approved pairs into the single loop.

## Model family storage (follow-up surface, not phase 1)

Extend `.slnc` `integrity_hash` addressing to model variants = hash(tensor set + config + code descriptor). Content-addressable, enabling family spawning. Deferred to a separate card/surface.

## Constraints honored

- One surface per change unit (phase 1 = `domain/cognition/_internal/preagent/` only).
- No new training loop; scatter gate pins `loss.backward` + `optimizer.step` pair signal.
- Mole = plugin; self-train = built-in; turns = OOP structure bigger than chat.
- Evaluate, not judge — external verifiers dispose; Preagent proposes.
