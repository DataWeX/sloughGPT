"""Data-driven journeys for the avion testing package.

Avion is the user journey / usability testing package; *journeys themselves
are declared as metadata* — this package ships no journey definitions, it
interprets them. In-tree definitions live at
``packages/journeys/flows.toml`` (SloughGPT's flows); any app's flows.toml
works the same way.

APIs:
  - Step factories (``s_goto``, ``s_wait``, ...) — the programmatic API.
  - :func:`build_steps` — the metadata API: declarative step data (one
    mapping per step, ``{"op": "wait", "text": "Chat"}``) becomes avion
    ``TaskStep`` objects.
  - :class:`Flow` + :func:`load_flows` — parse a flows.toml registry into
    journey models with traceability fields (spec/impl/tests/owner).
  - :func:`run_flows` / :func:`journeys_main` — the live sweep runner
    (``python -m avion journeys --flows flows.toml``).

Engine note: the Playwright backend on Firefox — chromium never commits
navigations on some hardware, which is a backend concern, not a step concern.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ASSISTANT_BUBBLE = '[aria-label="Message from Assistant"]'


def _step(name: str, fn: Callable[[dict[str, Any]], Any], optional: bool = False):
    from avion.core.task import TaskStep

    async def action(ctx: dict[str, Any]) -> None:
        res = fn(ctx)
        if hasattr(res, "__await__"):
            await res

    return TaskStep(name=name, action=action, optional=optional)


def s_goto(url: str, verify: str | None = None):
    async def action(ctx):
        ok = await ctx["arken"].goto(url)
        assert ok, f"goto failed: {url}"
        # Full reloads re-show the StartupOverlay (aria-label="Startup progress")
        # for every stage — wait until it fully unmounts, sustained, before asserting.
        page = ctx["backend"].page
        deadline = time.monotonic() + 60
        gone_since: float | None = None
        while time.monotonic() < deadline:
            n = await page.locator('[aria-label="Startup progress"]').count()
            if n == 0:
                if gone_since is None:
                    gone_since = time.monotonic()
                elif time.monotonic() - gone_since >= 1.0:
                    break
            else:
                gone_since = None
            await asyncio.sleep(0.25)
        else:
            raise AssertionError("boot overlay never dismissed")
        if verify:
            found = await ctx["arken"].wait_for_text(verify, timeout=25)
            assert found, f"after goto: missing text {verify!r}"

    return _step(f"goto {url}", action)


def s_click(text: str, optional: bool = False, timeout: float = 10):
    async def action(ctx):
        from avion.core.element import ElementLocator

        await ctx["arken"].find(ElementLocator.text(text), timeout=timeout)
        await ctx["arken"].click_text(text)

    return _step(f"click '{text}'", action, optional=optional)


def s_click_button(name: str, timeout: float = 15):
    """Click the button whose accessible name is exactly ``name``.

    For tab bars and toolbars where the label also appears in surrounding
    headings — plain text search can resolve to the first, possibly
    non-clickable, match (e.g. a page title containing "Plugins" before the
    Plugins tab does).
    """

    async def action(ctx):
        page = ctx["backend"].page
        btn = page.get_by_role("button", name=name, exact=True).first
        await btn.wait_for(timeout=int(timeout * 1000))
        await btn.click()

    return _step(f"click button '{name}'", action)


def s_wait(text: str, timeout: float = 20):
    async def action(ctx):
        ok = await ctx["arken"].wait_for_text(text, timeout=timeout)
        assert ok, f"text not found: {text!r}"

    return _step(f"wait '{text}'", action)


def s_any_text(texts: tuple[str, ...], timeout: float = 20):
    """Succeed when any one of ``texts`` appears.

    For screens with more than one honest end state — e.g. voice mode either
    listens or degrades with a plain-language notice depending on whether the
    runner box has a microphone. Asserting a single branch is what let a
    journey wait forever on copy the app had stopped rendering.
    """

    async def action(ctx):
        page = ctx["backend"].page
        deadline = time.monotonic() + timeout
        while True:
            for text in texts:
                if await page.get_by_text(text, exact=False).count():
                    return
            if time.monotonic() >= deadline:
                raise AssertionError(f"none of {texts!r} appeared within {timeout}s")
            await asyncio.sleep(0.25)

    return _step(f"any of {texts!r}", action)


def s_send(prompt: str, reply_timeout: float = 90):
    """Fill the composer, press Enter, wait for the assistant bubble."""

    async def action(ctx):
        page = ctx["backend"].page  # async Playwright page — every call awaits
        ta = page.locator("textarea").last
        await ta.wait_for(timeout=20000)
        await ta.fill(prompt)
        await ta.press("Enter")
        await page.locator(ASSISTANT_BUBBLE).first.wait_for(timeout=reply_timeout * 1000)

    return _step("send + assistant reply", action)


def s_fill(selector: str, text: str, description: str | None = None):
    """Fill the field at ``selector`` (no submit) — form journeys that are not the chat composer."""

    async def action(ctx):
        page = ctx["backend"].page
        loc = page.locator(selector).first
        await loc.wait_for(timeout=20000)
        await loc.fill(text)

    return _step(f"fill {description or selector}", action)


def s_exists(selector: str, description: str, timeout: float = 15):
    async def action(ctx):
        page = ctx["backend"].page
        deadline = time.monotonic() + timeout
        while True:
            if await page.locator(selector).count() > 0:
                return
            if time.monotonic() >= deadline:
                raise AssertionError(f"missing: {description}")
            await asyncio.sleep(0.25)

    return _step(f"exists: {description}", action)


def s_upload(path: str):
    async def action(ctx):
        page = ctx["backend"].page
        await page.locator("input[type=file]").first.set_input_files(path)
        await ctx["arken"].wait_for_text(os.path.basename(path), timeout=15)

    return _step(f"upload {os.path.basename(path)}", action)


def s_note(description: str, fn: Callable[[dict[str, Any]], Any]):
    """Record an observation (never fails the flow unless fn raises)."""
    return _step(description, fn)


# ── Metadata interpreter ────────────────────────────────────────────────────
# One mapping per step; required keys per op (all other keys optional):
#   goto         url, verify?
#   wait         text, timeout?
#   click        text, optional?, timeout?
#   click_button name, timeout?
#   fill         selector, text, description?
#   send         prompt, reply_timeout?
#   any_text     texts (list), timeout?
#   exists       selector, description, timeout?
#   upload       path
# ``note`` is intentionally not data-expressible (it wraps a callable);
# programmatic callers use s_note directly.

_OPS = {
    "goto": lambda s: s_goto(s["url"], verify=s.get("verify")),
    "wait": lambda s: s_wait(s["text"], timeout=s.get("timeout", 20)),
    "click": lambda s: s_click(
        s["text"], optional=s.get("optional", False), timeout=s.get("timeout", 10)
    ),
    "click_button": lambda s: s_click_button(s["name"], timeout=s.get("timeout", 15)),
    "fill": lambda s: s_fill(s["selector"], s["text"], description=s.get("description")),
    "send": lambda s: s_send(s["prompt"], reply_timeout=s.get("reply_timeout", 90)),
    "any_text": lambda s: s_any_text(tuple(s["texts"]), timeout=s.get("timeout", 20)),
    "exists": lambda s: s_exists(
        s["selector"], s["description"], timeout=s.get("timeout", 15)
    ),
    "upload": lambda s: s_upload(s["path"]),
}


def build_steps(step_data: Sequence[Mapping[str, Any]]) -> list:
    """Interpret declarative step data into avion TaskSteps.

    Raises ValueError on an unknown op — a typo'd journey must fail at load
    time, not mid-sweep in a browser.
    """
    steps = []
    for entry in step_data:
        op = entry.get("op")
        factory = _OPS.get(op)
        if factory is None:
            raise ValueError(
                f"unknown journey step op: {op!r} (known: {', '.join(sorted(_OPS))})"
            )
        steps.append(factory(entry))
    return steps


# ── Journey metadata model + loader ─────────────────────────────────────────
# A journey *definition* is data (see packages/journeys/flows.toml in-tree).
# Flow is avion's model of one declared journey; load_flows parses a TOML
# registry file into Flows. Traceability fields (spec/features/impl/tests/
# owner) are opaque to avion — they ride along for reporters and gates.


@dataclass
class Flow:
    id: str
    label: str
    url: str
    spec: str
    surface: str = "web"  # "web" | "mobile"
    features: tuple[str, ...] = ()  # spec headings exercised
    impl: tuple[str, ...] = ()  # repo-relative implementation paths
    tests: tuple[str, ...] = ()  # repo-relative asserting test files
    owner: str = ""
    step_data: tuple[dict[str, Any], ...] = ()

    def build(self) -> list:
        """Interpret this flow's step data into avion TaskSteps ([] if none)."""
        return build_steps(list(self.step_data)) if self.step_data else []


def load_flows(path: str | Path) -> list[Flow]:
    """Parse a flows.toml registry file into Flow objects (file order kept)."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    flows: list[Flow] = []
    for raw in data["flows"]:
        surface = raw.get("surface", "web")
        if surface not in ("web", "mobile"):
            raise ValueError(f"{path}: {raw['id']}: unknown surface {surface!r}")
        flows.append(
            Flow(
                id=raw["id"],
                label=raw["label"],
                url=raw.get("url", ""),
                spec=raw["spec"],
                surface=surface,
                features=tuple(raw.get("features", ())),
                impl=tuple(raw.get("impl", ())),
                tests=tuple(raw.get("tests", ())),
                owner=raw.get("owner", ""),
                step_data=tuple(raw.get("steps", ())),
            )
        )
    return flows


def get_flow(flows: Sequence[Flow], flow_id: str) -> Flow:
    for flow in flows:
        if flow.id == flow_id:
            return flow
    raise KeyError(flow_id)


# ── Live sweep runner ───────────────────────────────────────────────────────
# Generic sweep machinery (boot avion, run Tasks, screenshots, recorded-run
# diffs, JSON report). Target/report defaults honour the in-tree SloughGPT
# env contract (SLO_WEB_URL, SLO_API_URL, SLO_JOURNEY_BROWSER,
# SLO_JOURNEY_CACHE/SHOTS/REPORT/RUNS) so existing stacks need no changes.


def _cache_root() -> str:
    return os.environ.get("SLO_JOURNEY_CACHE", os.path.expanduser("~/.cache/slog-journeys"))


@dataclass
class RunnerConfig:
    web_url: str = "http://localhost:5175"
    api_url: str = "http://localhost:8000"
    browser: str = "firefox"
    shots_dir: str = ""
    report_path: str = ""

    def __post_init__(self) -> None:
        cache = _cache_root()
        if not self.shots_dir:
            self.shots_dir = os.path.join(cache, "shots", "ux")
        if not self.report_path:
            self.report_path = os.path.join(cache, "ux-flows-report.json")

    @classmethod
    def from_env(cls) -> RunnerConfig:
        return cls(
            web_url=os.environ.get("SLO_WEB_URL", "http://localhost:5175"),
            api_url=os.environ.get("SLO_API_URL", "http://localhost:8000"),
            browser=os.environ.get("SLO_JOURNEY_BROWSER", "firefox"),
            shots_dir=os.environ.get("SLO_JOURNEY_SHOTS", ""),
            report_path=os.environ.get("SLO_JOURNEY_REPORT", ""),
        )


REPORT = RunnerConfig().report_path  # default report path (no env consulted)


def _http_ok(url: str, timeout: float = 5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def _shot_hook(page: Any, shots_dir: Path, counter: dict[str, int]):
    """Per-step checkpoint screenshot for Task.on_step (observational)."""
    from avion.recording.compare import shot_name

    seen: dict[str, int] = {}

    async def hook(step_name: str, status: str) -> None:
        counter["n"] += 1
        filename, _key = shot_name(counter["n"], step_name, seen)
        try:
            await page.screenshot(path=str(shots_dir / filename))
        except Exception:
            pass  # a dead page must never fail the journey

    return hook


def _finalize_run(run_dir: Path, results: list[dict[str, Any]], config: RunnerConfig) -> None:
    """Write run.json, diff vs the previous run, prune history (bounded)."""
    from avion.recording.compare import (
        COMPARISON_NAME,
        RUN_META,
        compare_runs,
        git_sha,
        list_runs,
        prune_runs,
        render_summary,
        runs_root,
    )

    meta = {
        "id": run_dir.name,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "web": config.web_url,
        "browser": config.browser,
        "git": git_sha(),
        "flows": [
            {"id": r["task"], "status": r["status"], "duration_s": r.get("duration_s")}
            for r in results
        ],
        "passed": sum(1 for r in results if r["status"] == "passed"),
        "failed": sum(1 for r in results if r["status"] != "passed"),
    }
    (run_dir / RUN_META).write_text(json.dumps(meta, indent=2))

    runs = [p for p in list_runs(runs_root()) if p != run_dir]
    if runs:
        previous = runs[-1]  # list_runs is oldest-first; runs[-1] is the newest other
        try:
            cmp = compare_runs(previous, run_dir)
            (run_dir / COMPARISON_NAME).write_text(json.dumps(cmp.to_dict(), indent=2))
            print("\n" + render_summary(cmp), flush=True)
            print(f"comparison: {run_dir / COMPARISON_NAME}", flush=True)
        except (OSError, ValueError) as exc:
            print(f"comparison skipped: {exc}", flush=True)
    else:
        print(f"\nrecorded run {run_dir.name} (first run — nothing to compare yet)", flush=True)

    removed = prune_runs(runs_root())
    if removed:
        print(f"pruned {len(removed)} old run(s) — history stays bounded", flush=True)


async def run_flows(
    flows: Sequence[Flow],
    headed: bool = False,
    strict_errors: bool = False,
    record: bool = False,
    config: RunnerConfig | None = None,
) -> int:
    """Run web flows against a live stack; write the JSON report; return exit code."""
    from avion import Avion
    from avion.backends.playwright import PlaywrightBackend
    from avion.core.task import Task

    config = config or RunnerConfig.from_env()
    os.makedirs(config.shots_dir, exist_ok=True)
    backend = PlaywrightBackend(headless=not headed, browser_type=config.browser)
    console_errors: list[str] = []
    network_errors: list[str] = []

    results: list[dict[str, Any]] = []
    run_dir: Path | None = None
    if record:
        from avion.recording.compare import new_run_id, runs_root

        run_dir = runs_root() / new_run_id()
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"recording run -> {run_dir}", flush=True)

    def persist() -> dict[str, Any]:
        """Write the report after every flow — a crash mid-run must not lose results."""
        report = {
            "started_web": config.web_url,
            "browser": config.browser,
            "flows": results,
            "passed": sum(1 for r in results if r["status"] == "passed"),
            "failed": sum(1 for r in results if r["status"] != "passed"),
            "console_error_count": len(console_errors),
            "network_error_count": len(network_errors),
            "console_errors_sample": console_errors[:20],
            "network_errors_sample": network_errors[:20],
        }
        with open(config.report_path, "w") as f:
            json.dump(report, f, indent=2)
        return report

    a = Avion(base_url=config.web_url)
    await a.start(backend)
    page = backend.page
    page.on(
        "console",
        lambda m: console_errors.append(m.text[:300]) if m.type == "error" else None,
    )
    page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"[:300]))
    page.on(
        "response",
        lambda r: network_errors.append(f"{r.status} {r.url[:160]}") if r.status >= 400 else None,
    )

    for flow in flows:
        t0 = time.perf_counter()
        task = Task(name=flow.id, description=flow.label, steps=flow.build())
        shot_counter = {"n": 0}
        if run_dir is not None:
            shots_dir = run_dir / flow.id / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            task.on_step = _shot_hook(page, shots_dir, shot_counter)
        result = await a.run_task(task)
        dur = time.perf_counter() - t0
        rec = result.to_dict()
        rec["label"] = flow.label
        rec["url"] = flow.url
        rec["spec"] = flow.spec
        rec["duration_s"] = round(dur, 2)
        if run_dir is not None:
            flow_dir = run_dir / flow.id
            flow_dir.mkdir(parents=True, exist_ok=True)
            (flow_dir / "result.json").write_text(json.dumps(rec, indent=2))
        if result.status.value != "passed":
            try:
                shot = os.path.join(config.shots_dir, f"{flow.id}-FAIL.png")
                await page.screenshot(path=shot)
                rec["screenshot"] = shot
            except Exception:
                pass
        results.append(rec)
        mark = "PASS" if result.status.value == "passed" else "FAIL"
        print(
            f"[{mark}] {flow.id:14s} {flow.label} ({dur:.1f}s) {result.error}".rstrip(),
            flush=True,
        )
        persist()

    try:
        print(a._reporter.report("terminal"))
    except Exception:
        pass

    await a.stop()

    report = persist()
    print(
        f"\n{report['passed']}/{len(results)} journeys passed | "
        f"console_errors={report['console_error_count']} "
        f"network_errors={report['network_error_count']}",
        flush=True,
    )
    print(f"report: {config.report_path}", flush=True)
    if run_dir is not None:
        _finalize_run(run_dir, results, config)

    failed = report["failed"]
    if strict_errors and (console_errors or network_errors):
        print("strict-errors: console/network errors present → failing")
        failed = max(failed, 1)
    return 1 if failed else 0


def journeys_main(
    argv: list[str] | None = None,
    *,
    flows: Sequence[Flow] | None = None,
    flows_path: str | Path | None = None,
) -> int:
    """CLI for metadata-defined journeys: ``avion journeys --flows flows.toml``.

    Programmatic callers may pass pre-loaded ``flows``; otherwise the TOML
    registry is loaded from ``--flows`` (or ``flows_path``). Only web flows
    run live; ``--list`` prints them.
    """
    ap = argparse.ArgumentParser(
        prog="avion journeys",
        description="Run metadata-defined user journeys against a live stack.",
    )
    ap.add_argument("--flows", help="path to a flows.toml registry file")
    ap.add_argument("--flow", action="append", help="run only these flow ids (repeatable)")
    ap.add_argument("--list", action="store_true", help="list flow ids and exit")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--strict-errors", action="store_true", help="fail on console/network errors")
    ap.add_argument(
        "--record",
        action="store_true",
        help="record steps+screenshots into a run dir and diff vs the previous run",
    )
    args = ap.parse_args(argv)

    if flows is None:
        path = args.flows or flows_path
        if not path:
            print("journeys: pass --flows PATH (a flows.toml registry file)")
            return 2
        flows = load_flows(path)
    web_flows = [f for f in flows if f.surface == "web"]

    if args.list:
        for f in web_flows:
            print(f"{f.id:14s} {f.label:32s} {f.spec}")
        return 0

    selected = web_flows
    if args.flow:
        wanted = set(args.flow)
        selected = [f for f in web_flows if f.id in wanted or f.id.split("-", 1)[-1] in wanted]
        if not selected:
            print(f"no flows match {sorted(wanted)}")
            return 2

    config = RunnerConfig.from_env()
    if not _http_ok(f"{config.api_url}/health"):
        print(f"API not reachable at {config.api_url}/health — start the API first")
        return 2
    if not _http_ok(f"{config.web_url}/"):
        print(f"web not reachable at {config.web_url}/ — start the web server first")
        return 2

    return asyncio.run(
        run_flows(
            selected,
            headed=args.headed,
            strict_errors=args.strict_errors,
            record=args.record,
            config=config,
        )
    )
