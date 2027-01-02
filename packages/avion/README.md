# avion

**User journey and usability testing package** — a computer-use agent plus a
metadata-driven journey library. Avion finds, clicks, types, waits, and
reports; journeys themselves are *data* (a `flows.toml` registry) that avion
interprets and runs, so testing any web app's user journeys needs no test
code of its own.

Formerly `voyager` → `arken` (`Arken`/`ArkenConfig` remain as aliases; the
`arken/` package re-exports avion).

## Install

```bash
pip install avion                  # core: session, agent, journeys engine (stdlib only)
pip install "avion[playwright]"    # Playwright backend (browser journeys)
pip install "avion[cdp]"           # CDP backend (attach to a running browser)
pip install "avion[desktop]"       # desktop backend (AT-SPI + screenshots)
```

## Drive a browser

```python
from avion import Avion, ElementLocator

async with Avion(base_url="http://localhost:5175") as a:
    await a.goto("/chat")
    await a.click_text("Start Training")
    await a.fill(ElementLocator.css("input[name=q]"), "hello")
```

Sync callers use `SyncRunner` (`avion.sync`) — one persistent loop, not a
second API. Page controls beyond the core `Backend` (`wait_for_function`,
`set_viewport_size`, `focus`, `press_element`) are the optional
`PageControls` protocol; `click`/`fill` accept `force=`.

## Run user journeys

Journeys are declared as metadata — identity, spec link, traceability, and
steps-as-data — in a `flows.toml`. `AvionApp` composes the registry, the
runner config (target URLs, browser, report paths from the `SLO_*` env
contract), and the live sweep into one object:

```python
from avion import AvionApp

app = AvionApp(flows_path="flows.toml")
web = app.list_flows("web")            # mobile flows have no live steps
await app.run_flows()                  # sweep + JSON report
await app.run_flow("1-chat")           # one journey
diff = app.compare_runs(app.list_runs()[-1])   # recorded-run comparison
```

Or from the CLI:

```bash
avion journeys --flows flows.toml --list
avion journeys --flows flows.toml --flow 1-chat --headed
avion journeys --flows flows.toml --record   # screenshots per step + diff vs previous run
```

Avion ships no journey definitions of its own — any app's registry works
the same way. (In this monorepo, SloughGPT's journeys live in
`packages/journeys/flows.toml`.)

## What's inside

- **Agent** — perception-action loop (`avion.ai`), skill library, vision,
  verifier, challenges, curriculum/learning.
- **Backends** — Playwright, CDP, Selenium, API, CLI, Appium, Desktop
  behind one `Backend` protocol.
- **Recording** — event recorder/replay (own stdlib-only logger: append-only
  JSONL journal is the source of truth, sinks are pluggable via
  `avion.events`), step traces + checkpoint screenshots, recorded-run
  comparison (`avion.recording.compare`).
- **CLI** — `avion` (CDP-driven: open/snapshot/click/fill/wait/shot/repl/
  record/run/agent/cockpit) plus the `journeys` subcommand above.
