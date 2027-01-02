# Live Testing & Infrastructure Bootstrap

How to get from a fresh clone to a booted, probed, test-green stack — and the
record of the 2027-01-02 infrastructure pass that established it.

## The three commands

```bash
make bootstrap     # ./scripts/bootstrap.sh — .venv + requirements-live.txt + import check
make live          # boot the real API on a free port, probe it over HTTP, tear down
make live-check ARGS="--base-url http://localhost:8000"   # probe a stack you already run
```

Equivalent explicit forms:

```bash
./scripts/bootstrap.sh                                  # lean (recommended)
./scripts/bootstrap.sh --full                           # + apps/api/server/requirements.txt extras
./scripts/python scripts/live_smoke.py --report live-report.json
./scripts/python scripts/live_smoke.py --base-url http://localhost:8000 --web-url http://localhost:5173
```

- **`scripts/bootstrap.sh`** is idempotent. It uses `python3` (override with
  `SLO_BOOTSTRAP_PYTHON`), requires Python ≥ 3.11, creates `.venv` if absent,
  installs **`requirements-live.txt`** — the lean closure that boots the
  server and runs the core suites with **no torch/transformers** — then
  verifies by compiling `domain/` + `apps/api/server/` and importing
  `domain.shared`. `scripts/python` resolves `.venv` automatically (a conda
  env named `sloughgpt` still takes precedence, per
  `domain.shared.find_server_python`).
- **`scripts/live_smoke.py`** is the boot-level gate unit tests can't give:
  compile gate → supervised server boot (`-m apps.api.server.main`, free
  port, `SLO_STARTUP_PROFILE=quick`, auth off) → readiness wait → probes of
  `/health`, `/health/live`, `/health/ready`, `/health/summary`,
  `/openapi.json` (≥100 paths), `/docs`, `/`, and unknown-route 404 → clean
  process-group teardown. Exit 0 iff all checks pass; `--report` writes JSON.
  With `--base-url` it probes any running stack (dev server, compose, CI)
  without booting. CI runs it as the **`Live stack smoke`** job
  (`.github/workflows/ci.yml`, Python 3.11).

## Canonical test invocations

Root `pytest.ini` is the single pytest config (there is deliberately no
`[tool.pytest.ini_options]` in `pyproject.toml`). Two roots, run separately —
mixing them in one invocation breaks on the `tests` package aliasing in
`tests/conftest.py`:

```bash
# Root suites (mogdb, core, journeys-vertical, infrastructure, ...)
./scripts/python -m pytest tests/mogdb tests/test_infrastructure.py -q

# Server suites (1,655 tests) — from the server dir, its own rootdir config:
cd apps/api/server && ../../scripts/python -m pytest tests/ -q -n auto
```

User journeys: `./scripts/python -m avion journeys --flows packages/journeys/flows.toml --list` enumerates the
`packages/journeys/flows.toml` registry without a browser; full browser runs need
avion + a browser driver and a live web+API stack
(`SLO_WEB_URL`/`SLO_API_URL`, see `avion.journeys` in packages/avion).

## Container images

All Python images build from the **repo-root context** and copy the full
Python trees (`domain/`, `apps/api/`, `packages/`, `config/`) with an
explicit `PYTHONPATH` mirroring `scripts/python`'s layout discovery — the
server boots by walking to the repo root, so partial copies cannot import
`domain`. CPU images install `requirements-live.txt` (no torch; SloNet/NumPy
is the default engine); `Dockerfile.gpu` is the one image that installs
torch/CUDA. Healthchecks probe with the Python interpreter (slim images
have no curl). `scripts/check_dockerfile_contexts.py` gates every `COPY`
source against `.dockerignore`; `.github/workflows/dockerfile-rot.yml`
build-checks every image including `Dockerfile.test`.

```bash
docker build -f infra/docker/Dockerfile -t sloughgpt:api .        # published API image
docker build -f infra/docker/Dockerfile.test -t sloughgpt:test .  # self-contained test image
docker compose -f infra/docker/docker-compose.yml up -d api       # or the full stack
```

Port env is **`SLO_API_PORT`** (compose, Dockerfiles, dev-stack, live smoke
all agree; `SLO_PORT` is accepted as a fallback alias in
`apps/api/server/config.py`).

## 2027-01-02 pass — what was broken and what now passes

Found by actually booting the stack on a fresh clone (Python 3.11):

| # | Defect | Fix |
|---|--------|-----|
| 1 | Server wouldn't import on Python 3.11: PEP 695 generics (`class X[T]`) in 5 files and PEP 701 f-strings in 4 more — while pyproject/README claimed ≥3.9 and two Dockerfiles shipped 3.11. | Rewrote to `TypeVar`/`Generic` + hoisted strings; floor declared honestly as ≥3.11 (`pyproject.toml`, README). Whole tree now compiles on 3.11; CI smoke job guards it. |
| 2 | Published API/CLI/dev/GPU Dockerfiles copied no `domain/` tree (and pip-installed `-e .` over a tree without it) — images could never import the app. Runtime healthchecks called `curl`, absent in slim. CLI `CMD` pointed at a nonexistent path. | Rewrote all images: full trees, explicit `PYTHONPATH`, lean deps, interpreter healthchecks, correct CLI entrypoint. |
| 3 | `apps/api/server/Dockerfile`: unquoted `pip install fastapi>=0.100.0` (shell redirect bug) + server-dir-only context. | Rewritten root-context, requirements-file based. |
| 4 | `Dockerfile.test` unbuildable since 2026-06-21 (`.dockerignore` excluded its `tests/` COPY; baselined as accepted rot), stale CMD naming a nonexistent test file, torch deps CI had dropped. | `.dockerignore` narrowed, image repaired, baseline entry retired, added to rot-gate matrix. Context gate: **86 COPY sources, 0 baselined rot**. |
| 5 | `tests/test_infrastructure.py` skipped wholesale without torch (module-level `importorskip`). | Per-test `skipif` on the two torch-patching tests; other 25 tests now run torch-free. |
| 6 | `test_llm_v1_router` 4 reds: tests patched `InferRouter` methods with bare `AsyncMock`; `InferRouter.__init__` registers routes from them and modern FastAPI can't introspect a Mock's signature. | Patch with real async functions. |
| 7 | `SLO_PORT` set by compose/Dockerfiles but server reads `SLO_API_PORT` (ignored with only a warning). | Canonicalised on `SLO_API_PORT` everywhere + alias fallback in config. |
| 8 | Duplicate dead `[tool.pytest.ini_options]` in pyproject (warning on every run). | Removed; `pytest.ini` is sole config. |
| 9 | No reproducible lean bootstrap: `setup.sh` defaults to a torch install; nothing documented the minimal closure. | `requirements-live.txt` + `scripts/bootstrap.sh` + `make bootstrap/live/live-check`. |
| 10 | `lz4` imported at module level by `domain/infrastructure/_internal/compressed_transfer.py` but declared in no requirements file — fresh installs died at collection. | Declared in `pyproject.toml` + `requirements-live.txt`. |
| 11 | `tests/contract/test_router_boundary.py` had a SyntaxError on Python < 3.12 (double quote embedded in a nested string inside a double-quoted f-string) — collection error invisible to the compile gate, which didn't cover `tests/`. | Hoisted the substitution into a helper; live-smoke compile phase now covers `tests/` + `packages/` too. |

Measured live results (this sandbox, Python 3.11.2):

- `make live` / `scripts/live_smoke.py`: **9/9 checks pass** (boot ~5 s;
  632 OpenAPI paths; `/health` honestly `degraded` with no model loaded).
- `tests/mogdb`: **288 passed**. `test_health_router`: **25 passed**.
  `test_infrastructure`: **25 passed, 2 torch-only skipped**.
  `test_journeys_vertical`: **3 passed**. `test_llm_v1_router`: **32 passed**
  (4 reds before the harness fix in row 6). `test_compressed_transfer` +
  `test_router_boundary`: **39 passed** (the two collection errors in rows
  10–11).
- Server suite (`apps/api/server/tests/`, 1,655 collected): **1,654 passed,
  1 skipped** on the full re-run after all fixes.
- Root suite: **51,436 tests collect** (2 collection errors pre-fix, rows
  10–11; 0 after). A full root run was not executed in the authoring
  sandbox (2 cores); the suites above plus CI's sharded jobs cover it.
- Journeys registry: `avion journeys --list` enumerates all 9 web flows
  (`17-plugins` built in the follow-up pass: Plugins tab → Installed
  Plugins → Mole site-checks card or empty state, with a new role-based
  `s_click_button` step helper in `avion.journeys` — flows are metadata in
  `flows.toml`, interpreted by the avion testing package);
  browser execution needs a driver/browser not present in the sandbox.
- Web (Node 22, `npm ci --ignore-scripts` from the workspace root):
  `npx tsc --noEmit` in `apps/web` clean; `npm run test:lib` **1,898 passed
  (146 files)**; Vite dev server booted live and served the app shell
  (`<title>sloughGPT</title>`). Note the dev server's API-relay plugin
  answers non-HTML requests by proxying to the API on :8000 — with no API
  up you get its `502 {"error":"api relay ..."}` JSON instead of the SPA;
  boot the API first (or use `scripts/dev-stack.sh`).
- Docker builds require a Docker host (not available in the authoring
  sandbox): validated statically by `check_dockerfile_contexts.py` +
  `check_dockerignore.py` (both exit 0) and by the rot-gate workflow in CI.

Not covered here: browser journeys (`-m journeys` full runs need a browser
driver), the Rust gateway binary (no cargo in sandbox), and model-backed
inference (no weights; SloNet training/inference is covered by the
core-py suites under `tests/core-py/`).
