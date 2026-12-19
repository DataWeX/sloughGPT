# Project Rules

## Agent Behavior

### SOP — Work Workflow (follow in order for every task)

1. **Create a todo on kanban** — log the task before starting work. (Cloud sandbox: the canonical store may be unreachable there — log on the session board instead; never hand-edit a repo snapshot mirror.)
2. **Branch before implementing** — `git checkout -b feat/<name>` for major implementations (new methods, training loops, inference engines, quantization, model architecture changes). Small fixes, config tweaks, and doc edits can go straight to main. (Cloud sessions stay on the session branch — no `checkout -b`, no switching — and push that branch; the PR links to it.)
3. **Do the production workflow** — follow the established dev flow (lint, typecheck, test).
4. **Expert review before implementing** — when the user proposes an approach (design, mechanism, invariant, or architecture idea), do not just implement it. Always respond in the expert-review format:
   - **Verify soundness** — confirm the plan is logically sound, and name the real systems invariant/pattern behind it (cache coherence, MVCC versioning, generation counters, ETags, etc.).
   - **Affirm what's right** — explicitly list the correct instincts in the proposal (e.g., invalidating at the start of a mutation, matching dependent state to its source).
   - **Always give two refinements** — (1) a mechanism/placement correction from a systems lens (where the check lives, push vs. lazy invalidation, coupling boundaries, what gets invalidated when), and (2) a scope correction (what must vs. must not be affected, and what the plan does not yet cover).
   - **Propose concrete implementation** — give step-by-step implementation, then ask for go-ahead before writing code.
   - An explicit user build directive ("build X", "build it well", "make it optimized") **is** the go-ahead for that scope: run this review inline and proceed, reserving the pause-and-ask for design choices the directive leaves open.
5. **Ask leading questions** — clarify requirements before writing code.
6. **Do work in one shot** — make all edits in a single pass, no back-and-forth.
7. **Check if it's done** — verify the output matches what was asked.
8. **Clarify** — confirm with user if anything is ambiguous.
9. **Ask for more info** — if blocked or unclear, ask before guessing.
10. **Test for bugs or errors** — run lint, typecheck, and tests.
11. **Benchmark** — run the relevant benchmark. If it regresses or fails, fix or delete the branch and revert: `git checkout main -- <files>` or `git branch -D feat/<name>`. Do not merge broken implementations.
12. **Merge when green** — land via a **PR** (canonical) only after tests + benchmarks pass; never local-merge and push straight to main.
13. **Submit with a console summary** — commit with a concise summary of what changed.
14. **Build by user journey** — frame work as user journeys (`docs/UX_FLOWS.md`), not files. Walk each journey click-by-click in the running app; build only what blocks it. A journey passes when a non-technical user can complete it.
15. **Summarize, don't dump** — UIs and reports show concise summaries (key metrics, highlighted states), never raw thousand-line dumps. Raw logs stay one click away, collapsed by default.
16. **One global banner** — app-wide alerts go through `useBannerStore` + `<GlobalBanner />` in `AppLayout`, never a per-page banner. Toasts for transient confirmations; banners for journey blockers with actions. Dedupe with `key`.

### Core Rules

- **ALWAYS check if something already exists before building it.** Before creating new files, modules, or features, search the codebase for existing implementations. Use `grep`, `glob`, and `find` to check for existing code, patterns, or similar functionality. Duplicate work wastes time and creates confusion. **This has cost us hours of wasted effort — never skip this step.**
- **PRODUCT DECISION BEFORE CODE — human-reviewed, no new gate.** For every bug or workflow card, before a branch or implementation: name the persona/journey it protects, record an explicit **build / cut / defer** call, and pick the lowest surface rung that honestly satisfies it. Classify in that same pass: a **journey card** names the user-visible step it advances or restores, citing the `journeys/flows.py` id where one exists (or the `ux/<slug>` heading for operator journeys); every other card is a **tax card**, defensible only by a measured recurring cost (Work Selection Rule) — never by "the engine/endpoint/page exists". A tax card has no surface rung and is never a reason to add one. A card with neither a journey step nor a measured cost is **cut or deferred that pass**, not queued. This is a review step on the card, not a new note field or a mechanical `grib` gate. Workflow defects are not sloughGPT features: do not add a CLI utility, a new page, or a new test suite to work around them. Keep **restore-signal** fixes (e.g. installing a missing CI dependency) separate from **gate redesign** so the effect of each is measurable.
- **Reuse is contextual identity, not byte identity.** When you point a second caller at an owned implementation — or consolidate two copies — the bar is **behavioural/contextual identity**: the same math, thresholds and cadence, and the same observable contract at the seam the caller owns. It is not byte-for-byte output and not a zero-line diff. Do not preserve incidental internals (a private helper name, a copied loop, an exact call shape) just to keep the diff empty — that is how the duplicate survives. Equally, do not rewrite a fresh path or route around the owned implementation because an exact match is inconvenient: an agent must be able to reuse the one owned seam and adapt inputs/outputs around it. Say what you compared and where identity is measured (step/loss, response, benchmark) so "contextually identical" is evidence, not a claim.
- **NEVER create duplicate docs.** Before creating new documentation, check if the topic is already covered. Update existing docs instead of creating new ones. Only create new docs if the topic is genuinely new and inferentially different from existing structure.
- **NEVER duplicate training loops.** The training infrastructure lives in `domain/training/_internal/`. There is ONE training loop (`SloughGPTTrainer` in `train_pipeline.py`), ONE tokenizer pipeline, ONE checkpoint system. If you need to train something new, create a **dataset adapter** that feeds into the existing `SloughGPTTrainer`, or extend it with a new mode. Do NOT copy-paste the forward/loss/backward/grad-clip/optimize loop into a new file. The three existing copies (`train_pipeline.py`, `chat_trainer.py`, `consciousness/training.py`) are a known debt — we are actively consolidating them. Before writing any training code, ask: "Can I reuse `SloughGPTTrainer` or `SloChatTrainer`?" If the answer is yes, write an adapter, not a new trainer.
- **Do NOT make changes or delete files without explicit user approval first.** Always describe what you plan to do, wait for confirmation, then execute. An explicit build/fix directive is approval for that scope (SOP step 4) — confirm only the choices it leaves open, and always confirm deletions.
- **During discussions and brainstorming, DO NOT take action.** When the user is explaining ideas, asking questions, or exploring concepts — listen and respond verbally. Do not edit files, create docs, or make changes unless explicitly told to. Jumping ahead during discussion breaks the conversation flow and shows you're not reading the interaction context.
- **Always use the project env (conda `sloughgpt`).** Never use bare `python` or `pip` outside the project env. Resolution order lives in `scripts/python`: `SLO_PYTHON` → conda env `sloughgpt` → `.venv` → `python3`; prefix commands with `./scripts/python` or `./run.sh` instead of activating by hand.
- **Ports are grafted, not murdered — only signal processes this session started.** Use `scripts/grab-port.sh <port>` to take over a dev port: it verifies the holder serves this checkout (via the `X-Slo-Web-Tree` header `vite.config.ts` stamps), then SIGTERM → drain window → SIGKILL as escalation. Foreign or unknown holders are identified and **refused** (exit 1 — a human decides). Never `lsof | kill -9` a port blind: parallel sessions' servers and stateful API processes (training jobs) live there.
- **Run benchmarks after every training/inference implementation.** After implementing or modifying any fine-tuning method, training loop, inference optimization, quantization, or model architecture change, run the relevant benchmark before committing. This catches performance regressions and validates improvements. Benchmark scripts live in `scripts/benchmark_*.py`. Key benchmarks:
  - `scripts/benchmark_slonet_training.py` — training speed, convergence, loss curves
  - `scripts/benchmark_quantization.py` — int8/int4 quality vs speed tradeoffs
  - `scripts/benchmark_slonet.py` — inference throughput, latency
  - `scripts/benchmark_stability.py` — generation consistency across runs
  - `scripts/benchmark_latency.py` — end-to-end request latency
  - `scripts/benchmark_results.py record/history/compare` — track results over time
  - If no benchmark exists for your change, create one in `scripts/` and document what it measures.
- **Secrets never surface.** Never print, commit, log, or screenshot credentials, tokens, or `.env` values — refer to them by name only, redact in errors/reports, and flag rotation immediately if one is ever exposed.
- **Web performance is a budget, not a vibe.** Startup/first-paint/list changes in `apps/web` follow `apps/web/AGENTS.md` (explicit loading states, non-critical work idle-scheduled off the critical path, rows/derivations memoized on primitive props) and check the production build's chunk output for regressions.
- **Local `main` tracks `origin/main` — never let it drift.** Land on main via a PR (canonical); a lane-branch direct push (`git push origin HEAD:main`) only when the user explicitly directs a fast-land. Never build a stack of local-only commits on main (pre-commit/pre-push block **>5 ahead** via `scripts/check-main-sync.sh`; `SLO_MAIN_SYNC_SKIP=1` only when you mean it), and never `git reset` main onto a lane tip. Evidence: the 2026-10-27/28 fork — 149 local-only commits vs 35 pushed the other way = 8-file conflicts and a Next-era tree that would have reverted the Next removal if pushed.

## File Safety

- **NEVER delete user data files (notes, configs, data stores) without explicit user approval first.** Ask before removing any file that contains user-created content. Propose the change, explain consequences, and wait for confirmation.
- When consolidating or migrating data, always preserve the original as a backup before modifying.
- If a file is not git-tracked, treat it as irreplaceable — ask twice.
- **NEVER bulk-delete `~/.cache` directories by name pattern (`wt-*`, `slog-*`, …).** Many are live git worktrees — `git worktree list` is the source of truth for liveness. A heuristic glob over `~/.cache` once deleted 75 dirs including ~60 session worktrees (incident 2026-10-21). Disk-pressure recovery = package caches (`conda clean`, npm, pip), never sibling worktrees. Prevention + prune/recreate runbook: `docs/WORKTREE_RECOVERY.md`.

## Architecture

- **Notes** are the source of truth for tasks (sprint, gh, status, body) — the storage is an implementation detail (journal today, md is the legacy mirror). A card can have many notes; the board is a view of them, not a second record.
- **Board** (canonical: `~/.config/kanban/board.jsonl`) is the kanban view derived from notes via sync. Canonical-state since 2026-10-28: mutable planner state never lives inside code checkouts (git worktrees fork it per checkout — the 149-commit local fork took 48 kanban/notes commits). Repo `.kanban/` holds versioned snapshots (`grib snapshot`); legacy repo-local data imports once via `grib migrate`; repo-local mode is opt-in (`GRIB_REPO_LOCAL=1`).
- Sync is bidirectional: note status ↔ card column.
- **Agent sync** (`docs/AGENT_SYNC.md`) — read it first: what has landed across sessions, what is in flight, how to push your own changes; update it when you push. Local `main` must equal `origin/main` (enforced by `scripts/check-main-sync.sh`).
- **Lane claims** (`grib claim add|list|release`) — read alongside the queue: which session owns which worktree/card right now, in the canonical store (`~/.config/kanban/claims.jsonl`, never a repo file). Claim your card at start, refresh on queue reads (120-min heartbeat expiry — a crashed session never blocks a lane), release on close. `git status` cannot see clean-but-owned checkouts or mid-task branch switches; claims can. Assignee fills only when empty. Advisory: `scripts/check_lane_claims.py` warns when your dirty paths match another session's active claim.
- **Product docs** (`docs/PRODUCT_ENGINEERING.md`) are the source of truth for what to build. Reference before creating new features, routers, or pages. User flows in `docs/UX_FLOWS.md`, persona in `docs/USER_PERSONA.md`.
- **Code style** (`docs/STYLE_GUIDE.md`) — PEP 8-based naming, formatting, imports, types, docstrings, errors, and the pre-push checklist. Read before writing or editing Python; `ruff check`/`ruff format` are the hard gates, `tests/test_code_hygiene.py` catches what ruff does not.

## Execution Philosophy (sync core, async seam)

**The host is async; the core is sync; the seam between them is explicit.**

```
uvicorn event loop (async)
   └─ boundary: await asyncio.to_thread(...)  /  Pool.submit(...)
        └─ Engine + Pool (sync)               ← blocking work lives here
             └─ ThreadPoolExecutor / fork     ← real parallelism
```

- **`Engine`, `Pool`, `TaskQueue` are synchronous by design.** They block, and
  that is correct: the work they run is synchronous regardless, so the
  parallelism comes from `ThreadPoolExecutor`/`fork`, not from `await`.
- **The seam is async and always explicit.** One-off blocking calls go through
  `await asyncio.to_thread(...)`; sustained background work is handed to a
  `Pool` (see the comment in `apps/api/server/infrastructure/startup.py` —
  "sync hooks run in its ThreadPoolExecutor so they never starve the uvicorn
  event loop"). Sync work never runs inline on the loop.
- **Never make the core async to fix a starvation bug.** Starvation is a
  boundary defect. `async def` on the engine would wrap the same thread in
  `await` and drag the event loop into a library that must stay runnable from
  scripts, CLI, and tests with no loop. Fix the seam, not the core.
- **PGQ must stay event-loop-free.** No `asyncio` import in `pugqeep/` — it has
  to run standalone, and the async host is a _consumer_ of it, not a dependency.

### Build from scratch, import last

Execution, process management, and task management exist so we own these
primitives rather than importing them. `multiprocessing` is already gone from
PGQ (own `os.fork()` wrapper + framed socketpair channel). The one remaining
stdlib collaborator in that stack is `concurrent.futures.ThreadPoolExecutor`
for Pool workers. Before adding an external dependency to this layer, ask
whether PGQ should own it instead — and record the answer in the kanban card.

## Core Infrastructure Sync Rule

**http-client.ts is the single source of truth for all API communication.**

When backend endpoints, response envelopes, or error formats change:

1. **Update http-client.ts first** — match the new backend contract (endpoints, response shape, error codes).
2. **Propagate to consumers** — update hooks, controllers, and components that use http-client.
3. **Never bypass http-client with raw `fetch()`** — all API calls must go through `apiGet`, `apiPost`, `apiPut`, `apiDelete`, `apiPatch`, or the `request()` function.

This ensures consistent error handling, retries, caching, circuit breaking, and interceptors across the entire frontend. Bypassing http-client breaks these guarantees and creates silent bugs.

## Endpoint & Transport Rule (core-first, descriptor-projected)

**Endpoints are projections of contracts — not hand-built conveyor belts for the processes under them.**

1. **Boundary test before any endpoint** — same process → function call; different process → transport crossing. Naming the boundary is part of SOP step 4 (expert review); a new endpoint is discussed (kanban card) before code. No endpoint-per-feature by default — that is the belt we are retiring. **The boundary ladder — an endpoint is the most expensive rung:** before a new endpoint, rule out the cheaper crossings in order — (1) same process → **function call** (never an endpoint); (2) the contract already exists → **ride it** (a flag/param/command projecting the same descriptor — no new route); (3) both sides just need the data → **shared artifact** (a file both read; the coupling is its schema only — e.g. mole's `$SLO_DOCTOR_REPORT`); (4) only then → **new endpoint** (descriptor-projected, gate-tested). Precedent both directions: the shell `mole` command rides `GET /mole/report` + `POST /mole/run`, and `apps/cli mole` calls `run_mole` in-process — zero new routes.
2. **Declare the contract once, per module** — a `ToolSpec`-shaped descriptor `{name, params (JSON Schema), result, auth_scope, idempotent, version}` is the single source of truth. `ToolSpec` (`domain/agents/_internal/tools.py`) now carries exactly this: `parameters` is stored, `params` derives the JSON Schema from it (never stored twice), and `result`/`auth_scope`/`idempotent`/`version` are defaulted fields. HTTP routes, SSE frames, CLI subcommands, agent tool-calls, and typed TS client helpers are _projections_ of that descriptor. **`create_router(spec, route, handler)` emits the HTTP half** (`apps/api/server/infrastructure/contract.py`): verb (idempotent → GET, action → POST), auth, request validation, envelope and OpenAPI metadata are all derived from the descriptor, and boot registration reads the generated `routers/_manifest.py` (`scripts/gen_router_manifest.py --check` in CI) instead of a central list. `scripts/gen_ts_contracts.py` emits the typed TS half into `apps/web/lib/protocol/contracts.gen.ts`, `packages/sdk-ts/typescript-sdk/src/contracts.gen.ts` and `apps/mobile/src/services/contracts.gen.ts` — one self-contained, byte-identical artifact per frontend consumer (freshness gated by `tests/contract/test_ts_contracts.py`), the `ts-rs` idea — a contract change that isn't regenerated fails the build instead of the user. Registering a capability = one registry entry, never an endpoint project.
3. **No god-endpoints either** — reject both N hand-written feature routers AND a single generic `POST /tools/{name}` switchyard; projected routes keep HTTP semantics, per-route auth scopes, and route-level observability. Modules self-register at boot (microkernel/plugin registration) — no central switchyard list of features in the app.
4. **Two tool tiers over one contract** — (a) **internal/model-facing tooling**: cognition/agent function-calling, `tools=[...]` model calls, the `domain/tools` everyday-tools engine (it renders model prompts — it is agent tooling, not site tooling), and the inference UI's tool list — the model sees and offers these; (b) **external utility tooling**: general site helpers and system utilities (e.g. Site Doctor: system checks + site-error fixes for dev/site-manager workflows) — tooling of the app itself, registered as contracts in the execution layer and callable by CLI, health/event stream, and operator surfaces, **never** entering the chat/agent tool registry, the `domain/tools` engine, the inference UI, or any logic the model reasons over. One descriptor contract, two views; the tiers never cross.
5. **Existing routers are grandfathered** — no retroactive purge; migrate only when a router is next touched.

## Page Rule (UI surfaces are journey-projected)

**A page is a projection of a user journey — not a trophy case of engines.**

The endpoint rule governs the API half of surface area; this governs the UI half, for the same reason — surface area is recurring cost, and "the engine exists" is not a journey. The endpoint rule has a descriptor and a parity gate; this rule historically had neither, which is how `page.tsx` files accumulated against a documented target of ~20 (current counts live in `apps/web/lib/page-baseline.json` — the ratchet, not prose; at measurement on 2026-10-17 most pages were nav-orphans with almost no role checks, against a "~20 pages / ~15 routers" target in `PRODUCT_ENGINEERING.md`).

1. **The 5-point test** — a new `page.tsx` earns existence only if ALL hold:
   1. **Named journey** — it serves a flow cited in `docs/UX_FLOWS.md` (a persona task, end-to-end). Engine existence, a new contract, or "we have an endpoint for it" are not journeys.
   2. **Not a view** — it cannot be a tab/panel/modal of a page already in that journey. Compose first; a route must justify its own journey.
   3. **Operator surfaces are tagged, not mainstreamed** — infra/system surfaces carry `role: 'operator'`. They are legitimate (the infra-workbench persona demands them); they are never silently rendered indistinguishable from journey pages.
   4. **Test asserts the journey, not the render** — a page whose only test is "it renders" is not yet justified; the journey-level assertion (or a cited existing one) is part of done.
   5. **Route budget** — `docs/PRODUCT_ENGINEERING.md` targets ~20 pages. Adding one consumes budget; exceeding it requires merging one first. Ratchet, not aspiration.
2. **Intake owns the call** — the ruling happens at card time (SOP steps 1, 4-5) by the product side, not at build time by whoever writes the file. A brief that says "build a page for X" without a journey citation goes back for the citation before code; Gen bounces it at decomposition.
3. **Enforcement is mechanical, not vibes** — the page baseline ratchet (`apps/web/lib/page-baseline.json`: every `page.tsx` on disk must be catalogued; new entries must cite a `ux/` journey; grandfathered and unmapped counts may only shrink) is enforced by `apps/web/lib/page-journey-gate.test.ts`. Policy lives here; the gate keeps sessions honest at 2am. (Persona matrix precedent: documentation alone did not hold the line.)
4. **Grandfathered, same clause as routers** — the existing 110 are cleanup cards' business (freeze, consolidation, role gating), never a retroactive purge by this rule.
5. **The surface ladder — a page is the most expensive rung.** Not every feature needs a page: before the 5-point test, rule out the cheaper surfaces in order — `global banner` (journey-blocking alert via `useBannerStore` + `<GlobalBanner />`) < `inline widget` (compose onto a page already in the journey) < `chat mode` (`/chat?mode=<mode>` deep-link; the 8 tool flows landed this way) < `plugin panel` (Plugins tab, gated on plugin enabled; Mole landed this way) < `operator page` (clause 1.3) < `journey page`. Precedent both directions: `/benchmark` is a headless API with no UI at all (persona rule — do not reintroduce a benchmark page), and the tools were pages once and moved _down_ the ladder.
6. **A written flow is the Alex-side charter — not the only charter, but every page needs one.** Alex-facing journey pages cite a `ux/` journey (test 1). Operator surfaces instead carry `role: 'operator'` (test 3) **plus** a named non-Alex persona task from `docs/USER_PERSONA.md` (Maya/Jon — e.g. "Jon checks executor load"). A page with neither — "the engine exists", "we have an endpoint for it" — is the nav-orphan class this rule ratchets away; the exception is narrow and never re-opens the grandfathered set.
7. **Touched pages compose per the design system — no hand-rolled UI.** `docs/design/DESIGN_SYSTEM.md` is LOCKED: any page or panel a change touches is composed from the strui composed primitives (`StatusDot`, `FoldSection`, `SectionLabel`, `PageContainer`/`KpiGrid`/`StatCard`, `StatusBanner`) with token-derived hues only — never raw `Card` stacks, hand-rolled dots, or invented banners/mocks standing in for the designed components. Untouched pages are grandfathered (clause 4); conformance rides the next touch, same ratchet shape as routers. Pilot: the agents workbench panels rebuilt on the composed primitives (`8852cf23f`); reference composition remains the consciousness dashboard.

## Command Rule (the shell CLI is descriptor-projected)

**A command's flag vocabulary is declared once and checked mechanically — not written three times and reconciled by hand.**

The endpoint rule governs the API half of surface area and the page rule the UI half; this governs the third — the shell command line. A command states its flags in a docstring, parses them in a hand-rolled loop, and draws them as RetroBIOS option rows: three writings of one fact. They drift, and this drift is the corruption class this repo already paid for — `train --merge` and `ln --symbolic` were parsed for months without ever being documented. Measured at the gate's introduction (2026-10-28): **127 commands registered**, 9 of them governed — the rest declare no long flags at all.

1. **One declaration.** A command's flags are declared exactly once. Today that declaration is the command's docstring; the destination is a `CommandSpec` descriptor (`{name, flags, positionals, subcommands, handler}`) from which the parser, `help <cmd>`, shell completion and the `options <command>` rows are all derived — one declaration, four projections, no reconciliation. Until a command migrates (clause 5), its docstring is the declaration and the other three must match it.
2. **Parity is mechanical, not editorial** — `tests/core-py/test_command_parity.py` walks every registered command (explicit specs plus the auto-registered `LinuxCommandsMixin` set) and asserts _declared == parsed_, with option rows a subset of both. Commands with no flags on any side have nothing to compare and are never parametrized. Detection is static: the method source is read, never executed, because real parsers have side effects (`logs --clear` wipes the buffer, `train` starts jobs).
3. **Conventions are not declarations** — `-h/--help` is implied for every command and is exempt on both sides; a `startswith("--x-")` prefix declares the _family_ `--x-*` and must appear in the declaration. Only `--long` flags are the vocabulary: a bare short flag with no long form is invisible to the gate, so add the long form the next time that command is touched.
4. **Tier boundary** — a CLI flag declaration never enters the model-facing tool registry, `domain/tools`, or anything the model reasons over (the endpoint rule's two tool tiers). The shell describes itself to humans; that description is not an agent capability.
5. **Grandfather clause** — no retroactive purge of the existing methods. A command migrates to `CommandSpec` only when it is next touched, and positionals/subcommands stay hand-written until that descriptor exists (deferral decided 2026-10-28). Migration means: delete the hand-written parser, keep behaviour byte-identical, and let this gate prove it.
6. **The baseline may only shrink** — known documentation gaps live in `tests/core-py/command_parity_baseline.json` as strict xfails: fix a gap and the node passes, strict-xfail turns that pass into a failure, and the entry must be deleted. Adding an entry is an explicit, reviewed edit — the same ratchet as `page-baseline.json`. Policy lives here; the gate keeps sessions honest at 2am.

## Surface Rule (one change unit spans one shipping surface)

**A PR/branch touches exactly one shipping surface — a branch's conflict surface is the product of the cadences it spans, not the sum.**

The endpoint rule governs which API artifact may exist, the page rule which UI page, the command rule which CLI flag — none of them governs how many surfaces one _change unit_ may touch. This is the missing fourth rule, same recurring-cost framing: surfaces ship on different cadences (web deploys per merge, mobile only gets Dependabot, domain runs on its own test closure), so a branch spanning N surfaces accumulates drift from all N simultaneously.

**Evidence — PR 258 (`fix/audit-a11y-design-tokens`, audited 2026-11-18):** 28 commits, **341 files** across apps/web + apps/mobile + domain/ + apps/api + docs/ + meta stores; after main moved (Next removal, page pruning, route consolidation) **187/341 files conflicted** — closed, never merged. The follow-up audit cost a full multi-hour pass to conclude **0 of 165 conflict candidates were worth porting** (4 already landed, 3 superseded by main refactors, 1 cosmetic, 1 canonical-store). Scope — not conflict difficulty — made it unlandable.

1. **One surface per change unit.** A PR/branch spans exactly one of: `apps/web` | `apps/mobile` | `apps/api` | `domain` | `packages/*`. Split the rest into follow-up PRs — one per surface — even when they feel like "the same change": each surface lands on its own cadence with its own test closure.
2. **Meta files are not surfaces.** `docs/`, `scripts/`, `.github/`, tests belonging to the touched code, and the planner stores are travel companions of the change, not a second surface.
3. **Exception — one identity across surfaces.** A genuinely mechanical change expressing ONE identity (a rename, a shared token/dependency bump, a contract regen) may span surfaces; it says so in its title (e.g. "rename X across surfaces") and never mixes in a behaviour change. Only a human can tell this from scope creep — which is why the gate is advisory.
4. **Advisory first, ratchet later** — `scripts/check_surface_scope.py` prints a diff's surface span (exit 0; `--strict` exits 1). Wiring it as a required check is a later card, once it has caught real spans. Policy lives here; the gate keeps sessions honest at 2am.
5. **Grandfather clause** — no retroactive split of open branches; the rule applies at each branch's next rebase or slice.

## Test Rule (change-scoped execution, owned-code coverage)

**A test verifies code we own; a change runs the tests it affects; nothing is verified twice.**

The endpoint rule governs the API surface, the page rule the UI surface, the command rule the CLI surface; this governs the test surface — the same recurring-cost problem in its third clothing. Measured at the rule's introduction (2026-10-28): the shell suites alone are 4312 tests (~70s), and one commit paid for all of them. Suites that re-verify dependencies test someone else's contract: their release breaks ours (false positives) while the real failure — _our_ code at the seam — goes unowned.

1. **Owned-code only** — a test asserts on the behaviour of code we own (`domain/`, `apps/`, `packages/*`). Our adapter/wrapper around a dependency IS ours (the timeout we set, the fallback we wrote, the error we shape); the dependency's own behaviour is not — its suite owns it. Seam/contract tests with fakes stay: they test _our_ branching, not the fake.
2. **No redundancy** — two tests are redundant when same input + same assertion + different name; keep one. Overlapping tests with different failure modes are not redundant and both stay.
3. **Change-scoped locally, full suite in CI** — the local/PR loop runs only the affected closure via `scripts/run_affected.sh` (pytest-testmon dependency selection: which files each test actually read, mechanically recorded — no hand-maintained mapping). `RUN_ALL=1` forces a full run and re-records; unknown state is always a full run, never a guess — with one seeded exception: a missing `.testmondata` is first populated from the freshest recording of another worktree in the same repo (`scripts/seed_testmon.py`, sqlite backup API; `TESTMON_SEED_DB` overrides), and only when no seed source exists does the run degrade to a full record. **Merge to main runs the full suite in CI — unchanged, the backstop.** A selective run never becomes the only line of defence.
4. **Seam gates always run when their surface is touched** — contract/parity gates (`test_command_parity.py` and siblings) are cheap and assert the seam itself; they ride along with any change to the surface they govern, selective or not.
5. **Trimming is a card, not a sweep** — tests that verify unowned internals or duplicate each other are removed per-suite behind green gates, tracked on the kanban (audit card `299d8d38`); no bulk deletion, no weakened assertions to make things pass.
6. **The operational loop — exact commands, no re-derivation.**
   - **Default local run:** `scripts/run_affected.sh [pytest args]` — pytest-testmon selects only tests that read your changed files. **First run in a fresh worktree seeds from the repo's freshest `.testmondata`** (no source → it _is_ a full record — let it finish; interrupting it poisons the dependency DB and forces another full run).
   - **Fast phase first:** the script runs everything except the paths tracked in `scripts/slow_paths.txt` in the foreground — its exit code is the script's exit code — then re-runs exactly those paths in the background (`setsid`; log `.pytest_cache/slow-phase.log`, last exit in `slow-phase.status`, a nonzero one warned about on the next run). Scoped runs defer only the in-scope slow paths (the user's positional args decide scope), and a slow path passed explicitly runs once, in the fast phase. Same tests, same selection mode, merely ordered; nothing is deselected. Grow the slow list by evidence (`--durations` on a full run), never by weakening selection.
   - **Scope args to the closure you touched:** `tests/` for `domain/` changes, `tests/core-py` for core-py, frontend `npm run test:changed` (never full vitest locally).
   - **Lean local loop (frontend, 2026-11-19):** three cuts that keep the same catch rate — (1) lint the changed files locally (`npx eslint <files>`); the repo-wide `eslint .` belongs to CI; (2) when the targeted suites of every touched file have already run, skip the `test:changed` second pass — it is file-touch based, not dependency-scoped, so it re-runs unrelated suites (measured: 104s on a 9-file nav commit); (3) report all gates once in the final summary, not per gate. **Keeps:** targeted tests for changed code, `tsc --noEmit` in `apps/web` (a separate gate — the Vite production build does not typecheck), the card, `scripts/check_surface_scope.py`. CI itself is unchanged — the merge-to-main full run remains the backstop.
   - **Never run the full Python suite locally "to be safe"** — the merge-to-main CI full run is the backstop; a second local full run is pure waste. Refresh the record only with `RUN_ALL=1 scripts/run_affected.sh`.
   - **Seam gates always ride along when their surface is touched** (they're seconds): contract gate, `check_feature_tags --validate`, `test_domain_baseline`, board chain. Green locally before any push.
   - **Integration/E2E only when the journey changed** (pages, API contracts, SSE): `test-server` + Playwright E2E. A training/inference-loop change does not need them — unit + affected closure + benchmark is its right-sized set.
   - **Benchmarks** follow any training/inference/quantization change (SOP step 11) — tests prove correctness, benchmarks prove no regression; neither substitutes for the other.
   - **Three-strike rule for red tests:** reproduce on a pristine base before assuming it's yours; then fix or card it — never weaken or delete an assertion to go green.

## Work Selection Rule (balance the sets; a >20-min wait is a card)

**The queue is sets, not a line; a check that blocks more than 20 minutes is evidence, not weather.**

1. **Balance the sets.** The todo queue groups into recurring sets — perf/latency, CI/test speed, training/data, product fixes, agent, decisions/policy. Pick the next card across sets: never two long-lead cards of the same set back-to-back; and when one set's debt visibly taxes every other set (CI wait taxing every PR), its speed-up card jumps the queue.
2. **A wait over 20 minutes is a card, not a wait.** The first time a PR/CI check blocks >20 min, queue (or claim) the speed-up card that removes it — affected-closure on PRs, suite parallelization, path filters. Waiting is never the strategy; record the measured wait on the card as evidence.
3. **Grandfather clause** — in-flight picks are never reshuffled mid-card; the rule governs the _next_ selection only.
