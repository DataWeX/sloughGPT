# Testing Guide

This document covers the testing infrastructure for sloughGPT across both the Python backend and Vite + React frontend.

## Test environments & inventory (declared — read this first)

Testing is formalized the same way as pages, flags, and routes: **one
declaration, generated projections, a mechanical gate.** The declared
environment set below is the single source of truth for _where tests
run_; `docs/TEST_INVENTORY.md` is the generated inventory of _what
cases exist_ (regenerate with `python scripts/gen_test_inventory.py` —
never hand-edit). `tests/test_test_inventory.py` gates both: inventory
freshness, environment-id parity with this section, and a shrink-only
baseline (`tests/test_inventory_baseline.json`) of today's known gaps
(shadowed definitions, zero-test files, root/core-py twins) — fixing a
gap means deleting its baseline entry.

| Environment id      | Where                                       | Trigger             |
| ------------------- | ------------------------------------------- | ------------------- |
| `local-affected`    | dev machine / any worktree                  | per change          |
| `local-full`        | dev machine                                 | on demand           |
| `local-make`        | dev machine                                 | manual              |
| `live-integration`  | dev machine with the stack up               | manual              |
| `journey-sweep`     | dev machine with dev-stack (never CI)       | manual              |
| `cloud-sandbox`     | ephemeral cloud container                   | per session         |
| `ci-pr-selective`   | GitHub Actions `ci_cd.yml` test-core-py     | pull_request        |
| `ci-main-full`      | GitHub Actions `ci_cd.yml`                  | push to main        |
| `ci-web`            | GitHub Actions `ci.yml` / `test-web`        | PR / push           |
| `ci-e2e`            | GitHub Actions `ci.yml` frontend-e2e        | PR / push (FE diff) |
| `ci-gates`          | GitHub Actions feature-tags/board/contract  | PR / push           |
| `ci-mobile-gateway` | GitHub Actions `mobile.yml` / `gateway.yml` | push/PR paths       |

Per-environment commands, coverage, and silent-skip behaviour are in
the generated table in `docs/TEST_INVENTORY.md` (sourced from the
`ENVIRONMENTS` declaration in `scripts/gen_test_inventory.py`). Two
facts worth knowing before trusting any green checkmark: the `slow`
suite has no CI home (local background phase or `make test-py-slow`
only), and `tests/server/` currently runs in no CI job — both are
recorded as known gaps in the baseline, not folklore.

Case mapping rule: a Python test file's _area_ is its first path
component under `tests/`; web cases map by their root package. Journey
cases additionally declare their flow in `journeys/flows.py`
(`impl`/`tests`/`features`/`owner`), printed by
`scripts/journey_report.py`.

## Test Overview

| Stack    | Framework                      | Location         | Run Command                                    |
| -------- | ------------------------------ | ---------------- | ---------------------------------------------- |
| Frontend | Vitest + React Testing Library | `apps/web/`      | `cd apps/web && npm test`                      |
| Backend  | pytest                         | `tests/core-py/` | `python -m pytest tests/core-py -n auto -x -q` |

## Frontend Testing

### Framework

- **Vitest** with jsdom environment
- **React Testing Library** for component tests
- **@testing-library/user-event** for user interactions
- **@testing-library/jest-dom** for DOM matchers

### Test File Convention

Tests live alongside source files as `*.test.tsx`:

```
apps/web/app/(app)/brainstorm/
├── page.tsx
└── page.test.tsx
```

### Running Tests

```bash
cd apps/web

# Run all tests
npm test

# Run specific test file
npm test -- consciousness/page.test.tsx

# Run with coverage
npm test -- --coverage

# Run in watch mode
npm test -- --watch
```

### Test Helper

Use `apps/web/lib/__test-helper.ts` for consistent mocking:

```typescript
import { createMockController } from '@/lib/__test-helper'

const consciousnessController = createMockController()
vi.mock('@/lib/consciousness-controller', () => ({
  consciousnessController,
}))
```

### Common Mock Patterns

**LocaleProvider:**

```tsx
import { LocaleProvider } from '@/hooks/useLocale'

render(
  <LocaleProvider>
    <Component />
  </LocaleProvider>,
)
```

**Router navigation (`@/vite/next-compat/navigation`):**

```typescript
// App code imports the router from the Vite compat shim, never from `next/*`,
// so this is the module a test has to mock.
vi.mock('@/vite/next-compat/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), back: vi.fn() }),
  usePathname: () => '/current/path',
  useParams: () => ({}),
  useSearchParams: () => new URLSearchParams(),
}))
```

**Notifications (`@/lib/notify`):**

```typescript
// The spy must live inside vi.hoisted: vi.mock factories are hoisted above
// the test module's own declarations, so a top-level `const spy = vi.fn()`
// throws "Cannot access before initialization" (TDZ) when the SUT imports.
const { addToast } = vi.hoisted(() => ({ addToast: vi.fn() }))

vi.mock('@/lib/notify', () => ({
  notify: { toast: addToast, banner: vi.fn() },
  // legacy reader shape, for components still reading store state
  useToastStore: (selector) => selector({ addToast }),
}))
```

**Strui Components:**

```typescript
vi.mock('@sloughgpt/strui', () => ({
  Button: ({ children, ...props }) => <button {...props}>{children}</button>,
  Card: ({ children }) => <div data-testid="card">{children}</div>,
  // ... other components
}))
```

### Component Test Structure

```tsx
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { LocaleProvider } from '@/hooks/useLocale'
import MyComponent from './page'

const renderWithProviders = (ui: React.ReactElement) => {
  return render(<LocaleProvider>{ui}</LocaleProvider>)
}

describe('MyComponent', () => {
  it('renders correctly', () => {
    renderWithProviders(<MyComponent />)
    expect(screen.getByText('Expected Text')).toBeInTheDocument()
  })

  it('handles user interaction', async () => {
    const user = userEvent.setup()
    renderWithProviders(<MyComponent />)
    await user.click(screen.getByRole('button', { name: /click me/i }))
    expect(screen.getByText('Result')).toBeInTheDocument()
  })
})
```

## Backend Testing

### Framework

- **pytest** with parallel execution (`-n auto`)
- **pytest-asyncio** for async tests

### Canonical test roots

**One test root: `tests/`** (cards `20261127_083246` + `20261128_054045`;
`pytest.ini` `testpaths = tests`, matching `pyproject.toml`). New tests go
here, grouped by the surface they gate:

| Root                                            | Contents                                                    |
| ----------------------------------------------- | ----------------------------------------------------------- |
| `tests/`                                        | flat root — API, SDK, training, inference, security, gates  |
| `tests/core-py/`                                | core-py unit tests (moved 2026-10-25)                       |
| `tests/cli/`                                    | CLI tests (moved 2026-11-27 from `apps/cli/tests`)          |
| `tests/wire-py/`                                | wire tests (moved 2026-11-27 from `packages/wire-py/tests`) |
| `tests/server/`                                 | HTTP/API coverage                                           |
| `tests/contract/`                               | endpoint/contract gates                                     |
| `tests/{grib,planner,mogdb,devtools}/`          | package suites (moved 2026-11-28)                           |
| `tests/{avion,downcraft,chargectl,aml,sdk-py}/` | never-run suites, now in CI (moved 2026-11-28)              |
| `tests/{bawl,infra-lib}/`                       | last unwired suites, ported on ruling (2026-11-30)          |

Only one legacy root still lives outside `tests/`: `apps/api/server/tests/`
(107 files, runs in its own cwd-based CI job — a separate slice). `bawl` (97
tests) and `infra-lib` (61) were ported on the card's keep-or-drop ruling;
`infra-lib` stays a fork of the canonical `domain/` cancel-manager, so its
suite deliberately pins the fork's behaviour while `tests/core-py/` pins the
canonical one.

- Every gate command and every piece of test evidence must **name the tree it
  was measured in** (e.g. `tests/server/…` is the flat root), so baselines are
  never compared across layouts.
- The CI root job collects `tests/` and runs it with
  `--import-mode=importlib` (shared basenames like `test_control.py` exist
  across suites); import roots come from `pytest.ini` `pythonpath` plus the
  root `conftest.py`, so a bare `python -m pytest` works with no editable
  installs beyond mogdb.

### Running Tests

```bash
# Run all tests (parallel)
python -m pytest -n auto -x -q

# Run specific test file
python -m pytest tests/core-py/test_training_infrastructure.py

# Run with coverage
python -m pytest --cov=domain tests/

# Verbose output
python -m pytest -v tests/
```

### Test File Convention

Tests live in `tests/core-py/`:

```
tests/core-py/
├── test_training_infrastructure.py
├── test_training_export_presets.py
├── test_inference.py
└── ...
```

## Test Coverage

### Current Status

| Component                | Coverage | Tests             |
| ------------------------ | -------- | ----------------- |
| Consciousness pages      | 100%     | 26 page tests     |
| Consciousness components | 100%     | 5 component tests |
| Consciousness hooks      | 100%     | 6 hook tests      |
| Consciousness lib        | 100%     | 3 lib tests       |
| Navigation               | 100%     | 8 tests           |
| Hooks/Lib                | 95%+     | 1793 tests        |
| Features/Chat            | 95%+     | 1467 tests        |
| Tools pages              | 100%     | 7 page tests      |

### Achieving High Coverage

1. **Test all states:** Render, loading, error, empty, success
2. **Test user interactions:** Clicks, form submissions, navigation
3. **Mock external dependencies:** API calls, navigation, stores
4. **Use shared helpers:** `createMockController()` for consistency

## CI/CD Integration

Tests run automatically on:

- Pull request creation
- Push to main branch
- Manual trigger via GitHub Actions

### Pre-commit Hooks

```bash
# Run lint and typecheck before commit
npm run lint && npm run typecheck
```

## Writing New Tests

### Checklist

- [ ] Test file follows `*.test.tsx` convention
- [ ] Component renders without errors
- [ ] All interactive elements have click handlers tested
- [ ] Loading states are handled
- [ ] Error states are handled
- [ ] Empty states are handled
- [ ] External dependencies are mocked
- [ ] LocaleProvider wraps test component
- [ ] Tests are isolated (no shared state)

### Example Template

```tsx
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { LocaleProvider } from '@/hooks/useLocale'
import { YourComponent } from './page'

// Mock external dependencies
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn() }),
}))

const renderWithProviders = (ui: React.ReactElement) => {
  return render(<LocaleProvider>{ui}</LocaleProvider>)
}

describe('YourComponent', () => {
  it('renders correctly', () => {
    renderWithProviders(<YourComponent />)
    expect(screen.getByText('Expected')).toBeInTheDocument()
  })

  it('handles click', async () => {
    const user = userEvent.setup()
    renderWithProviders(<YourComponent />)
    await user.click(screen.getByRole('button'))
    // Assert behavior
  })
})
```

## Mole (the one monitoring app — not `scripts/test-doctor.py`)

`scripts/test-doctor.py` diagnoses the **test suite** (why a pytest run
failed). **Mole** is the one monitoring app: it watches the running stack
(read-only probes, triage) and heals — by diagnosing and
**proposing** fixes, suggest-only (it never applies anything on its own).
There is nothing else to name: module, URLs, and CLI all say Mole
(`domain/core/_internal/mole`, the `/mole` URLs). Grandfathered literals kept:
`$SLO_DOCTOR_*` env vars, `~/.cache/slog-mole/`, `scripts/test-mole.py`.

- **What it probes** (six — `system` first, then the local file probes
  `gates` + `benchmarks`, then the network probes `http` + `sse` + `journey`):
  **system** — host thermal/load/uptime read-only from `/sys` and `/proc`
  (readers are hermetic in tests, never raise: missing sensors degrade to an
  explicit finding, not a crash); API health/errors (`/health*`, `/errors/*`);
  `/health/stream` cadence + payload size (flags >256 KB frames and >8s
  stalls); the UX journey sweep report (`journeys`); the newest
  full-suite gate artifact vs the drift baseline (`~/.cache/slog-gates`;
  env `SLO_GATES_DIR` / `SLO_GATES_DRIFT_MAX` / `SLO_GATES_FULL_PASSED`);
  and stored benchmark records vs thresholds — the verdict comes from
  `scripts/benchmark_results.py` itself (`~/.local/share/sloughgpt/
benchmark_results`; env `SLO_BENCH_DATA_DIR`).
- **Sibling, standalone:** `scripts/site_doctor_probe.py` — the read-only
  **route/stream triage** probe (Site Doctor). It walks the router manifest
  (~246 routes, no write verbs) and judges each streaming route on its
  **first read**, bounded in bytes and seconds, separating the outcomes that
  need different owners: `ok` / `heartbeat-only` / `silent` / `dropped` /
  `closed-empty`. It is a script, not a Mole probe — run it directly; exits
  non-zero only under `--strict`, so it can gate CI once the baseline is
  clean. Pinned against the routers by
  `tests/contract/test_site_doctor_probe.py`.
- **Placement:** wiring lives in `domain/core/_internal/mole/` (the
  "body of the system" — system-level ops); probes are seams onto the
  core components.
- **Surface strategy:** ambient/float — no web section or widget; silently
  journaled ticks, change-only events, and a floating presence only
  if/when a web surface is explicitly approved. Gets things done, then
  stays out of your hair.

```bash
# Full summary (~15s, no browser):                        exit 0/1/2
.venv/bin/python -m domain.core._internal.mole
# Read existing journey report instead of sweeping:
.venv/bin/python -m domain.core._internal.mole --no-sweep
# Machine-readable report on stdout; also written to the report path:
.venv/bin/python -m domain.core._internal.mole --json
# --window N (SSE seconds), --skip gates,benchmarks,sse,http,journey,system, --report PATH, --strict
```

**Exit codes:** `0` ok/info · `1` warn (with `--strict`: info too) ·
`2` critical (e.g. API unreachable, oversized SSE frames).

**Report path:** `${SLO_DOCTOR_REPORT:-~/.cache/slog-doctor/findings-report.json}`
(JSON, `schema_version: 1`, findings ranked worst-first).

### Always-on monitoring: cadence + journal

Mole runs the same read-only probes on a cadence: every tick journaled, an
event only when the findings' _identity set_ changes — identity = source +
check + severity + component. Payload counters (p95, health score, frame
sizes) jitter every sweep and are hashed away, so the same finding never
alerts twice. No AI anywhere; suggest-only — Mole never applies anything.
Placement: `domain/core/_internal/mole/` — one package: probes, report,
watch (a newly registered probe is picked up on the next tick).

```bash
# Watch mode (default is the one-pass sweep above):
.venv/bin/python -m domain.core._internal.mole --watch
# Watch at 30s cadence, one event line per change, journal every tick:
# --interval S · --max-ticks N · --skip http|sse|journey|gates|benchmarks|system · --journal PATH
# --strict (info → nonzero, same rule as the report run) · --quiet (journal only)
# --json (change events as one JSON object each)
```

**Journal:** `${SLO_MOLE_JOURNAL:-~/.cache/slog-doctor/mole-journal.jsonl}` —
one JSON line per tick: `ts`, `tick`, `context` (loadavg + cpu_count — the
machine state the finding was taken on), `fingerprint`, `changed`,
`overall`, `exit`, `summary`. A failing tick is journaled with `error` and
contained — the loop never dies mid-run.

**Exit codes:** `0` ok/info · `1` warn · `2` critical; `2` also for a
watch-error tick, `130` on Ctrl-C.

### App surface

| Endpoint           | Data                    | Notes                                                                                                                                                                                                            |
| ------------------ | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /mole/report` | `{report, path, age_s}` | reads `$SLO_DOCTOR_REPORT`; missing/corrupt file → `report: null` + `age_s: null` (empty state, **not** an error); `age_s` = seconds since `report.ts`                                                           |
| `POST /mole/run`   | `{report}`              | **light run**: `system` + `gates` + `benchmarks` + `http` + `sse` (6s window) + journey findings from disk, written atomically, then returned; the browser sweep is **never** triggered here (`run_sweep=False`) |

The `/mole` page (`apps/web/app/(app)/mole/page.tsx`) fetches the report
on mount and after every run, then shows the overall severity pill + severity
counts + report age, a live component strip (inference / engines-system from
`useLiveStatus`), and the findings grouped worst-first with each detail folded
behind a disclosure.

```bash
# Router + probe/report + Mole monitoring tests
.venv/bin/python -m pytest tests/server/test_mole_router.py tests/core-py/test_mole_probes.py tests/core-py/test_mole.py -q
# Page + component tests (worktree: add --config /tmp/opencode/vitest-worktree.config.ts)
node_modules/.bin/vitest run "app/(app)/mole/page.test.tsx" components/mole/
```
