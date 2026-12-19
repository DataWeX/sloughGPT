# User Persona

Source of truth for who we build for. Every feature, page, endpoint, and CLI
command must serve at least one named persona below — or it is cut.

Primary: **Alex**. Secondary: **Maya**. Tertiary: **Jon**. Quaternary: **Sam**.

A page with no persona citation is a nav-orphan (`docs/PRODUCT_ENGINEERING.md`
Page Rule). Operator surfaces (`role: 'operator'`) must carry a Maya or Jon
task from this file.

---

## Primary: Alex the Hobbyist AI Tinkerer

Non-technical owner. The model is *theirs*, not a layer stack.

**Wants:** personal AI trained on their own data; pick data → click train →
use it; understand it without a PhD. One-click training (defaults work 90% of
cases).

**Doesn't want:** KL divergence / LoRA rank / GRPO; 15-parameter forms; jargon
in the UI ("RLHF", "nucleus sampling", "gradient accumulation"); model names,
token counts, session IDs, `E_PROMPT_TOO_LONG` error codes.

**Interacts:** 80% chat, 10% check training, 10% tweak settings. Reads a
tooltip or two, never documentation. Wants to _see_ results (loss went down,
personality changed), not numbers.

**UX principles:** one-click defaults; jargon-free UI ("training quality" not
"LoRA rank"); progressive disclosure (results first, expert settings behind a
toggle); plain language; visual not numerical (down-arrow loss chart, not
"1.2345"); transparency on demand.

**Anti-patterns:** "New chat" reset as primary action; model-name or parameter
sliders on chat; hard error codes; README required to train.

**Success:** "I trained an AI on my notes and it talks like me." "3 clicks to
train." **Failure:** "I don't know what half these settings do."

**Decision gate:** if it can't be explained to Alex in one sentence without an
acronym, it doesn't ship on Alex's surface. Ship via Maya's API or cut it.

**Built surface:** `0-home` → `app/(app)/page.tsx`; Feature #1 chat →
`app/(app)/chat/page.tsx`; Feature #12 train → `app/(app)/training/page.tsx`
(`TrainingPipeline` Data→Configure→Train→Results, `DataStep`, `ConfigureStep`,
`TrainStep`, `ResultsStep`); `TrainingModeChoice` (dataset/text/quick/chats,
one Start only); `LossChart` (d3, down-arrow = good).

**Not yet built:** before/after comparison (flow 12 step 7); mobile "+ Context"
pinned note (flow 1); voice transcript saved in history (flow 7).

---

## Secondary: Maya the Platform Builder

Codes daily (TS/Python), ships AI features in apps, runs evals in CI,
self-hosts models.

**Wants:** programmable model platform (APIs + SDK: Chat/Train/Datasets/
Models/Souls/Knowledge/Tools/Benchmark — not clicks); weighted programmable
bench (`config/bench_weights.yaml`) as CI gate; model + tokenizer + contract
versioned as one unit; `benchmark/score` + `model-stack` programmable.

**Doesn't want:** black-box chat UI hiding metrics/logs/model files; magic
deleting the model when a dataset is removed; `data/` vs `.cache` duality.

**Interacts:** 40% API/SDK, 30% eval/bench, 20% train, 10% chat sanity-check.
Expects CCGT (Cognitive + Core + Gateway + Training) on every feature.

**UX principles:** everything is an endpoint; contracts versioned (model +
tokenizer + contract ship together); benches are gates (`bench score > 80`
blocks CI); no magic deletion (stacking datasets never deletes `.soul`).

**Anti-patterns:** click-only features with no API equivalent; unversioned /
uncomparable checkpoints; bare perplexity as bench output.

**Decision gate:** if Maya can't script it, it's not a platform feature. Surface
via API/SDK first, UI second.

**Built surface:** `routers/workspaces.py`; `app/(app)/workspace/page.tsx`;
`app/(app)/datasets/page.tsx` + `dataset/[id]/page.tsx`; `app/(app)/models/
page.tsx`; `app/(app)/souls/page.tsx`; `app/(app)/benchmark/page.tsx` (hidden
deep-link, no Alex sidebar entry; headless `POST /benchmark/score`); `app/(app)/
tokenizer/page.tsx`; `app/(app)/adapters/page.tsx`.

**Not yet built:** ModelStack wired as a real consumer (card `66bf07ef` —
metadata plane, zero production callers); `benchmark/score` programmable.

---

## Tertiary: Jon the Infra Builder

Platform/infra engineer. Runs own GPU box or shared cluster, builds model
destination + repo + infra for himself on shared hardware.

**Wants:** model destination & repo they control (push/pull `.soul`/`.slnc`,
version on their infra); infra they build themselves on shared hardware; no
vendor-locked store decimating `.soul` on cache clear; single `Just-Cache`
they can `rsync`.

**Doesn't want:** vendor-locked store decimating `.soul`; UI hiding model path
/ registry / executor logs; `data/` vs `.cache` split.

**Interacts:** 50% infra/repo (`registry`, `model-stack`, `executor`,
`cache_tags`), 30% train/bench, 20% API. Lives in `domain/infrastructure` +
`apps/api/server/routers/system.py` + `training/executor`. Expects CCGT — infra
is a domain, not plumbing.

**UX principles:** infra is a domain (system views expose executor + inference
+ cache); model file is sacred (copy-on-write; `data/` deletes never touch
`.soul`); everything observable; single cache (`Just-Cache` rsync-able).

**Anti-patterns:** cache clear deleting `.soul`; model path hidden behind
abstraction with no escape hatch; `data/` vs `.cache` split to reconcile.

**Decision gate:** if it touches model storage, cache, or executor, Jon's
invariants (no magic delete, single cache, observable system view) are
non-negotiable.

**Built surface:** `app/(app)/monitoring/page.tsx`, `app/(app)/system/page.tsx`;
`apps/api/server/routers/system.py`; `app/(app)/agents/page.tsx` +
`agents/[id]/page.tsx` (`ux/agents` operator flow); `app/(app)/planner/page.tsx`,
`app/(app)/kanban/page.tsx` (`ux/kanban` operator flow).

**Not yet built:** ModelStack not wired (card `66bf07ef`); ProcessGuard compute
isolation (`training/executor` not gating); Just-Cache single source of truth.

---

## Quaternary: Sam the Workspace Owner

Owns one team deployment — accountable for seats, spend, audit trail. Not a
builder (Maya/Jon), not a trainer.

**Wants:** one tenant, many workspaces; seats/roles changeable without a deploy
(owner / admin / member / viewer); spend visible per member / workspace /
period with a real limit; an audit trail (who invited whom, who changed a
permission, who pulled a dataset); shared data — team-wide datasets, not silos.

**Doesn't want:** individual silos; admin surface only as CLI flag or JSON
endpoint; inviting someone without seeing whether they accepted; usage number
they can't reconcile with a bill.

**Interacts:** 50% members & permissions, 30% usage/cost review, 20% audit.
Lives in `/workspace` (five tabs: `?tab=members|data|usage|settings`) — web,
not CLI. Does not train models personally.

**UX principles:** web-first admin (no CLI-only / JSON-only admin surfaces);
reconcilable numbers (overview matches usage page); one-click offboarding;
invite visibility.

**Anti-patterns:** admin actions only via CLI flag / raw JSON; usage numbers
that disagree between pages; siloed personal files invisible to the team.

**Decision gate:** if an admin action requires SSH, a CLI flag, or a raw JSON
call, it's not done for Sam. Web UI first.

**Built surface:** `app/(app)/workspace/page.tsx` — one page, five tabs
(`?tab=members|data|usage|settings`), card `20261201_102959` (`06b10ae2c`).
Tab is URL state; every section is a link; retired routes 307 into their tab.
Backing: `routers/workspaces.py`, `auth/_internal/rbac.py`, `routers/users.py`,
`routers/datasets.py` + `kb.py`, `domain/billing` `TokenBillingService`,
`routers/settings.py` + `tokens.py`.

**Not yet built:** self-serve signup / invite acceptance, SSO, billing/invoice
page, role-scoped audit export (gaps named at card `20261201_102959` line 166);
usage & cost page wired to a real `TokenBillingService` number.

---

## Workspace surface (Sam's charter)

| Surface | Route | Backing contract |
|---|---|---|
| Workspace overview | `/workspace` | `routers/workspaces.py` + `auth` Tenant/Workspace |
| Members & roles | `/workspace?tab=members` | `routers/workspaces.py`, `Users` |
| Per-member permissions | `/workspace?tab=members` | `auth/_internal/rbac.py` |
| Member directory | `/workspace?tab=members` | `routers/users.py` |
| Shared data | `/workspace?tab=data` | `routers/datasets.py`, `kb.py` |
| Usage & cost | `/workspace?tab=usage` | `domain/billing` `TokenBillingService` |
| Audit trail | `/workspace?tab=usage` | `routers/users.py` (`users` audit) |
| Workspace settings / API keys | `/workspace?tab=settings` | `routers/settings.py`, `tokens.py` |

---

## Feature Visibility Matrix

| Feature | Alex | Maya | Jon | Sam |
|---|---|---|---|---|
| Chat | ✅ Core | ✅ API | ✅ API | — |
| Dataset selector | ✅ Core | ✅ SDK | ✅ SDK | ✅ Shared data |
| Train button | ✅ Core | ✅ API | ✅ API + executor | — |
| Loss chart | ✅ After training | ✅ API + bench | ✅ API + bench | — |
| Benchmark weighted | ❌ Hidden | ✅ CI gate | ✅ Compute gate | — |
| ModelStack | ❌ Hidden | ✅ never delete `.soul` | ✅ destination + repo | — |
| Just-Cache | ❌ Hidden | ✅ Core | ✅ rsync | — |
| Model destination/repo | ❌ Hidden | 🔧 Power | ✅ Core | — |
| Shared hardware / infra | ❌ Hidden | ⚠️ Advanced | ✅ Core | — |
| Compute isolation | ❌ Hidden | ⚠️ Advanced | ✅ Core | — |
| Learning rate / batch size | ⚠️ Advanced only | ✅ Tunable | ✅ Tunable | — |
| Members & roles | — | — | — | ✅ Core |
| Spend / usage | — | — | — | ✅ Core |
| Audit trail | — | — | — | ✅ Core |

Legend: ✅ Core = primary surface; 🔧 Power = behind a toggle; ⚠️ Advanced =
expert-only; ❌ Hidden = never shown to this persona.

---

## Decision rules

1. **Every surface needs a persona.** No persona → nav-orphan → cut or cite one.
2. **Alex's surface is jargon-free.** Acronym → doesn't ship on Alex's surface.
3. **Operator surfaces tag `role: 'operator'`** + carry a Maya or Jon task
   (Page Rule clause 1.3).
4. **One surface per change unit.** Don't bundle Alex UI + Jon infra in one
   branch (Surface Rule).
5. **Benchmark has no Alex sidebar entry.** Hidden deep-link + headless API for
   Maya/Jon CI gating only.
6. **Surface reality check.** Before citing a persona, confirm the route +
   component + router exist. "Built surface" / "Not yet built" are the source of
   truth — gaps are intentional, not oversights.
