# sloughGPT Agent v3 — resources we have, resources we need

This is the product-knowledge plan for **intelligent agents** — what the current
stack already owns, and the concrete gaps a "v3" push would close. It exists so
we never re-invent what's already built (core rule: check before building) and
so the v3 plan is anchored on the code, not on vibes.

Status: planning / working doc. It is **not** a ledger (that is `AGENT_SYNC.md`)
and **not** the model roadmap (`ROADMAP.md`). It is the agent-work resource list:
which seams exist, which are duplicated, and which a v3 effort must build or
consolidate.

---

## 1. What we already own (audited 2026-12-03, `domain/agents/_internal/`)

The stack is real and mature — four interlocking layers plus supporting guards.
A v3 effort starts from these, not from scratch.

| Layer | File | What it provides |
|---|---|---|
| **Tool contract (canonical)** | `tools.py` | `ToolSpec` descriptor: `parameters` stored once, `params` derives the JSON Schema view (endpoint-rule pattern). `ToolRegistry` (chat/model-driven) registers 12 default tools. `normalize_args` alias repair. |
| **Agent loop (canonical, headless)** | `loop.py` | `AgentLoop.run(task, infer, tools)` — flat infer→decode→execute cycle, `max_iters`, `validate_args` fail-closed. |
| **Chat-turn streaming adapter** | `agentic.py` | `agentic_stream` — live tokens + loop events on one stream, fence guard so raw `tool_call` wire format never leaks, `_AttachmentTap` (images out-of-band). |
| **Wire protocol (one parser, two codecs)** | `protocol.py` | `decode/encode_tool_block` — canonical fenced ` ```tool_call ```json `, tool-named fences, legacy `[[TOOL:]]`. Aggressive repair ladder + strictness floor. |
| **Provider bridge** | `provider_infer.py` | `make_provider_infer` wraps any ModelProvider into the loop's `InferFn`; teaches the fence protocol via prompt; re-attributes `tool`-role → `user`. |
| **Legacy agent engine** | `agents.py` (1349 ln) | The OLD `Agent`/`ToolRunner` — `_plan_next` (model replan + keyword fallback + deterministic build), `SecurityConfig`/`SecurityBoundary`, `ToolCapability` enum, `execute_stream`. Consolidation target. |
| **Agent CRUD + facade** | `system.py` | File-backed `data/agents/*.json` registry, `AgentSystem.execute/execute_stream`, 5 default agents. |
| **Multi-agent orchestration** | `multi.py` | `MultiAgentOrchestrator` — LLM plans subtasks, topological levels, parallel exec, forward-context, compose. Four built-in agents. |
| **Browser automation (computer use)** | `computer_use.py` + `devtools_follower.py` | Playwright + DevTools telemetry. Currently E2E/test-tier, not model-reasoned. |
| **Run persistence** | `run_history.py` | `AgentRunStore` (MogDB) — start/append/complete/fail, training export, consciousness `record_experience` side-channel. |
| **Background routines** | `routines.py` | Scheduled prompts fanned to one agent or the orchestrator, onto the shared `TaskQueue`. |
| **Workspace artifacts** | `workspace.py` | Scaffold/write project files under `data/agent-projects/`, path-guarded. |
| **Guards** | `code_guard.py`, `path_guard.py` | The ONE blocked-code-pattern list and the ONE path blocklist, shared. |

**SSE surface** (`apps/api/server/routers/agents.py`): `execute/stream`,
`orchestrate`, `loop`, plus `GET /agents/runs`. Routines stream in
`agent_routines.py`. Web floor in `apps/web/app/(app)/agents/`.

**Already-canonical invariants to preserve:**
- One tool declaration (`ToolSpec`) → JSON Schema, `validate_args`, and HTTP
  validation (`create_router`) all project from it.
- One wire parser (`protocol.decode`) → every provider/loop shares it.
- One code-block list (`code_guard.BLOCKED_PATTERNS`) and one path blocklist
  (`path_guard`).

---

## 2. The gaps a v3 push must close (audit findings)

These are the honest gaps, from reading the code — each names the seam it
belongs to.

### G1. Planning / reflection / sub-goal decomposition is missing from the canonical loop
`AgentLoop` (`loop.py`) is a flat infer→decode→execute cycle. Planning
(`_plan_next`, model replan over observations, keyword fallback) lives only in
the legacy `agents.py::Agent`. v3 needs planning in/shared by `AgentLoop`.

### G2. Three divergent loops (the ledger already flags this)
`agents.py::Agent.execute_stream` (ToolRunner, `ToolCapability`) vs
`loop.py::AgentLoop` (ToolSpec) vs `multi.py` orchestration (own prompt
building). The 2026-10-23 consolidation intent ("one loop to replace the four
copies") is incomplete. v3 must unify.

### G3. Two tool vocabularies that don't align
`ToolCapability` enum (agents page) vs `ToolRegistry` ToolSpec names (chat /
AgentLoop). `citation`/`memory`/`terminal` are capability strings with no spec
counterpart; `image_gen`/`file_qa`/`workspace_*` are specs with no capability.
v3 needs one capability→spec declaration.

### G4. No persistent agent memory / session state in the loop
`AgentLoop`/`Agent` keep only run-local messages/observations. No
summarization, memory-grounded retrieval, or long-term memory wired into the
loop. Only `AgentRunStore` (history) + consciousness `record_experience`
side-channel + chat's `remember_facts_async`. v3 needs agent memory that feeds
prior knowledge back across runs.

### G5. Legacy `[[TOOL:]]` marker implemented twice
`protocol._decode_legacy` AND `models/.../tool_use.py::ToolUseProcessor` — a
documented migration flag day. v3 should finish the removal.

### G6. Multi-agent is not AgentLoop-based; string tool names + legacy pattern table
`_try_execute_tool`/`detect_tool_intent`, no agent-to-agent message passing
(only forward-context strings), critic exists but orchestration only composes
results. v3 wants a ToolSpec-driven sub-agent loop and a real critic loop.

### G7. Approval is synchronous and loop-local
`ApproveFn` is a caller callable; no async human-in-the-loop approver, no
per-tool policy registry. v3 wants a mid-stream approver + policy.

### G8. No tool-call retry / self-correction policy
`validate_args` fails; the model sees the error as round-2 feedback, but no
structured retry budget or arg-repair loop.

### G9. No per-tool-call trace/telemetry store
`AgentRunStore` stores run records; no structured trace usable for debugging
v3 agent behavior.

### G10. Small correctness debt
Duplicate `AgentConfig.inference_tier` field; unused
`SecurityConfig.blocked_patterns`.

### G11. Computer use is app-E2E-coupled, not a model-reasoned browser agent
`packages/avion` has the CDP/Playwright primitives + an agent/exercise loop, but
it is a **separate surface** not wired into `AgentLoop`/the tool registry. A v3
"computer-use agent" needs screenshots→model→action loops wired in.

### G12. No user/agent memory persisted per session for the loop to recall
The chat surface has context; the `Agent`/`AgentLoop` paths are stateless
w.r.t. past sessions.

---

## 3. Protocol-contract seam (the design pending sign-off)

Card `20261123_135626` (moodboard, still `todo`): the tool-call protocol
contract lives in multiple places that must stay in sync — `PROTOCOL_HEADER`
text, the fence parser in `agentic.py` (`_guard`), and each provider's prompt
renderer. A provider that doesn't re-attribute `tool`-role messages silently
loses tool outputs. **State in two places = drift waiting to happen.**

Next step (per the card): a `ProtocolContract` descriptor declared once, with
projections — prompt-header render, fence parser, provider adapter. Expert
review first, then Gen. This is the highest-leverage v3 seam to make canonical.

---

## 4. External references already gathered

The moodboard for card `20261123_135626` fetched: **Anthropic "Building
effective agents"**, **the MCP specification**, **agents.md**, plus
function-calling documentation. These are the standing references for v3 agent
design; the working hypotheses (planning, memory, tool-granting) map to
patterns in them.

---

## 5. v3 resource shortlist (what a build would touch)

Priority-ordered by leverage, each a concrete seam already named in §2:

1. **Unify the loop** (G2) — one `AgentLoop` with planning folded in (G1),
   multi-agent and `Agent` both riding it (G6).
2. **One tool vocabulary** (G3) — capability→spec mapping, `detect_tool_intent`
   deprecated.
3. **Agent memory** (G4, G12) — persistent per-session memory wired into the
   loop, fed by `AgentRunStore`/consciousness.
4. **`ProtocolContract` descriptor** (§3) — kill the header/parser/provider
   drift.
5. **Finish the legacy-marker flag day** (G5).
6. **Async approval + policy registry** (G7), **retry policy** (G8),
   **per-tool trace** (G9).
7. **Wire computer-use into the loop** (G11) — screenshots→model→action.
8. **Correctness debt** (G10).

---

## Source

Audit of `domain/agents/_internal/` (all 17 files), `apps/api/server/routers/agents.py`,
`apps/web/app/(app)/agents/`, and the agent design intent in `AGENT_SYNC.md`.
Performed 2026-12-03. Registry source: `journeys/flows.py` + `docs/UX_FLOWS.md`.
