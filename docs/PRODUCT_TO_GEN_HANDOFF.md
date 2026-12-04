# Product → Gen handoff: the product decision as the unit of build

> The working agreement between **product** (what we build, why, for whom) and
> **Gen** (who builds it, routes it, verifies it landed). This is the seam:
> a product decision enters here and leaves as a coordinated rollout that pulls
> in builders, systems engineers, and product developers by role — never as a
> single engineer writing code in isolation.

This doc does **not** restate the mechanics of routing, verification, or card
closing — those live in `AGENTS.md` (SOP, product-decision rule, Page/Endpoint/
Surface/Test rules) and the **coordination-workflow skill** (lane claims,
briefs, verify-don't-trust, close-with-evidence). This doc owns one thing:
**what a product decision looks like when it is handed to Gen, and how Gen is
steered to be product-facing rather than build-facing.**

## The single rule

**Gen receives a _product decision_, not a task.** A decision names a persona
and the journey step it protects, makes the **build / cut / defer** call, and
picks the lowest surface rung that honestly satisfies it. Gen's job is then to
_realise that decision_ — decompose it into engineering briefs, route each to
the right specialist, verify the outcome against the decision's own bar (not
against "green CI"), and report back in product terms.

A brief that says "make the training notifications less confusing" is a task;
Gen would guess. A decision that says **"Alex sees why a run is in front of
them (run id + age), stale rows fall away after 24h, and two same-name runs
are no longer indistinguishable — build it on the dock + job list, defer any
notification-history surface"** is a product decision; Gen can route and
verify it.

## The handoff contract — what the PM writes

A decision handed to Gen carries exactly these fields. Anything a card
originally carries but a _product_ decision must state, it states here:

| Field                   | What it means                                                                                                                  | Rule it serves                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| **Persona**             | Who this is for (`Alex`, `Maya`, `Jon`).                                                                                       | `USER_PERSONA.md`; a surface with no persona is a nav-orphan.              |
| **Journey step**        | The user-visible step advanced or restored, citing `journeys/flows.py` id or `ux/<slug>`.                                      | AGENTS.md product-decision rule; a **journey card**.                       |
| **Build / cut / defer** | The explicit call, with the deferral named if deferred.                                                                        | AGENTS.md core rule; never queued on "the engine exists".                  |
| **Tax cost**            | If it is a _tax_ card (not a journey step): the measured recurring cost (e.g. "CI wait taxes every PR").                       | A tax card is defensible only by a measured cost, and has no surface rung. |
| **Surface rung**        | The cheapest honest rung: `global banner` < `inline widget` < `chat mode` < `plugin panel` < `operator page` < `journey page`. | Page Rule surface ladder.                                                  |
| **Definition of done**  | The _observable_ evidence a person would accept, in product terms.                                                             | Gen's `goal.md` loop exit condition.                                       |
| **Scope boundaries**    | What must NOT be touched or affected.                                                                                          | Surface Rule: one shipping surface per change unit.                        |

## Making Gen product-facing — the steering, not the wiring

"Product-facing" does not mean Gen writes a product doc. It means **Gen is
steered toward a product outcome and pulls the right specialist _by role_ per
the decision's nature**:

- **A journey card** → Gen routes to `product-designer` (what to build) then
  `ui-ux-pro-max`/`designer`/`frontend-agent` (how it looks), with a
  `systems-engineer` or `qa-developer` only if the decision touches their
  layer. Product outcome is the bar.
- **A tax card** → Gen routes to the _cheapest_ engineer that removes the cost
  (`general`, `systems-engineer`, `cleanup`), measured by the recorded cost,
  never by adding a surface. No product-designer step — it is not a journey.
- **Builders, systems engineers, and product developers are roles Gen calls,
  not identities Gen becomes.** Gen decomposes, routes, verifies, and reports;
  the hands-on specialist does the work in its own worktree (coordination-workflow
  discipline).

## The PM's verify, in product terms

Gen verifies gates. The **PM** verifies the _decision was realised_: re-walk
the journey step as the persona would (AGENTS.md SOP step 14 — build by user
journey), and confirm the diff is confined to the surface the decision named.
A rollout is done when the journey step works for a non-technical user, not
when the branch is green.

## What this does NOT do

- It does not replace `ROADMAP.md` (intent/sequence/release) or
  `PRODUCT_ENGINEERING.md` (what/why + route detail). The decision _sources_
  those; it does not restate them.
- It does not replace the coordination-workflow skill — it is the contract
  _feeding_ it.
- It does not govern in-flight cards. A card gets this discipline when it is
  next touched (grandfather clause).

## The default: the PM owns the call, Gen owns the rollout

| Decision                                                   | Owned by                              |
| ---------------------------------------------------------- | ------------------------------------- |
| Is it a journey card or a tax card?                        | PM (product decision, human-reviewed) |
| Build / cut / defer?                                       | PM                                    |
| Surface rung?                                              | PM                                    |
| Decompose the decision into engineering briefs             | Gen                                   |
| Route each brief to a specialist by role                   | Gen                                   |
| Verify gates (run them, don't trust)                       | Gen                                   |
| Realise the decision for the persona (re-walk the journey) | PM                                    |
| Close the card with evidence                               | PM (note → board → sync)              |
