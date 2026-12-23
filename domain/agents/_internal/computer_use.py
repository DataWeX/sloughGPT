"""
Computer-Use Agent — navigates the sloughGPT web UI via Playwright.

Provides a high-level API for browser automation with built-in DevTools
monitoring: captures console logs, network requests, performance metrics,
and error events during navigation, plus per-step tracking and an
analytics report.

The agent is composable: pass any object with browser methods as
``backend=`` (a test mock, a ReAct framework's driver, …) and the agent
calls its methods directly.  When omitted, an internal Playwright backend
is used.

Usage:
    from domain.agents._internal.computer_use import ComputerUseAgent

    async with ComputerUseAgent() as agent:
        await agent.navigate("/training")
        await agent.click_button("Train")
        await agent.fill_input("epochs", "5")
        await agent.wait_for_text("Training complete")
        report = agent.devtools_report()

    # Step-tracked actions (DevTools follower behavior built in by default)
    async with ComputerUseAgent() as agent:
        await agent.navigate_step("/training")
        await agent.click_step("Train")
        report = agent.report()

    # Framework-agnostic: any caller drives via act/observe
    obs = agent.observe()                         # {"url", "title", "errors", …}
    result = agent.act({"type": "click", "target": "Train"})

    # Composable: pass any backend with browser methods via backend=
    agent = ComputerUseAgent(backend=my_custom_driver)

Requirements:
    playwright install chromium
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("slo.agents.computer_use")


# =====================================================================
# Data shapes
# =====================================================================


@dataclass
class DevToolsEntry:
    kind: str  # console, network, performance, error
    timestamp: float
    data: dict[str, Any]


@dataclass
class NavigationResult:
    url: str
    status: int
    body_length: int
    duration_s: float
    errors: list[str] = field(default_factory=list)


@dataclass
class ClickResult:
    element: str
    found: bool
    duration_s: float
    error: str | None = None


@dataclass
class FillResult:
    element: str
    value: str
    success: bool
    error: str | None = None


@dataclass
class DevToolsReport:
    console_messages: list[dict[str, Any]]
    network_requests: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    performance: dict[str, Any]
    total_console: int
    total_requests: int
    total_errors: int
    summary: str


@dataclass
class StepRecord:
    step: int
    action: str
    url: str
    timestamp: float
    duration_s: float
    console_count: int
    request_count: int
    error_count: int
    console_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)
    success: bool = True
    detail: str = ""


@dataclass
class NetworkAnalytics:
    total_requests: int = 0
    failed_requests: int = 0
    avg_latency_ms: float = 0
    max_latency_ms: float = 0
    slowest_url: str = ""
    by_status: dict[str, int] = field(default_factory=dict)
    by_type: dict[str, int] = field(default_factory=dict)


@dataclass
class ConsoleAnalytics:
    total_messages: int = 0
    errors: int = 0
    warnings: int = 0
    info: int = 0
    error_categories: dict[str, int] = field(default_factory=dict)
    most_common_error: str = ""


@dataclass
class StepPerformance:
    action: str
    duration_s: float
    url: str
    errors: int
    requests: int
    console_errors: int


@dataclass
class FollowerReport:
    steps: list[StepRecord]
    total_steps: int
    total_console: int
    total_requests: int
    total_errors: int
    total_console_errors: int
    total_failed_requests: int
    duration_s: float
    all_console_errors: list[dict[str, Any]]
    all_failed_requests: list[dict[str, Any]]
    summary: str
    network: NetworkAnalytics | None = None
    console: ConsoleAnalytics | None = None
    step_perf: list[StepPerformance] | None = None

    def to_json(self) -> str:
        data = {
            "steps": [
                {
                    "step": s.step,
                    "action": s.action,
                    "url": s.url,
                    "duration_s": round(s.duration_s, 3),
                    "console_count": s.console_count,
                    "request_count": s.request_count,
                    "error_count": s.error_count,
                    "console_errors": s.console_errors,
                    "failed_requests": s.failed_requests,
                    "success": s.success,
                    "detail": s.detail,
                }
                for s in self.steps
            ],
            "totals": {
                "steps": self.total_steps,
                "console": self.total_console,
                "requests": self.total_requests,
                "errors": self.total_errors,
                "console_errors": self.total_console_errors,
                "failed_requests": self.total_failed_requests,
                "duration_s": round(self.duration_s, 3),
            },
            "summary": self.summary,
        }
        if self.network:
            data["network"] = {
                "total_requests": self.network.total_requests,
                "failed_requests": self.network.failed_requests,
                "avg_latency_ms": round(self.network.avg_latency_ms, 1),
                "max_latency_ms": round(self.network.max_latency_ms, 1),
                "slowest_url": self.network.slowest_url,
                "by_status": self.network.by_status,
                "by_type": self.network.by_type,
            }
        if self.console:
            data["console"] = {
                "total_messages": self.console.total_messages,
                "errors": self.console.errors,
                "warnings": self.console.warnings,
                "info": self.console.info,
                "error_categories": self.console.error_categories,
                "most_common_error": self.console.most_common_error,
            }
        if self.step_perf:
            data["step_performance"] = [
                {
                    "action": sp.action,
                    "duration_s": round(sp.duration_s, 3),
                    "url": sp.url,
                    "errors": sp.errors,
                    "requests": sp.requests,
                    "console_errors": sp.console_errors,
                }
                for sp in self.step_perf
            ]
        return json.dumps(data, indent=2)


# =====================================================================
# Default Playwright backend (internal, not part of the public seam)
# =====================================================================


class _PlaywrightBackend:
    """Default Playwright backend. Internal — not part of the public seam."""

    def __init__(
        self,
        headless: bool = True,
        viewport_width: int = 1280,
        viewport_height: int = 720,
    ):
        self.headless = headless
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._on_event: Any = None
        self._console_messages: list[dict[str, Any]] = []
        self._network_requests: list[dict[str, Any]] = []
        self._errors: list[dict[str, Any]] = []

    def set_event_handler(self, handler: Any) -> None:
        self._on_event = handler

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, data)
            except Exception:
                logger.debug("backend event handler failed for %s", kind)

    def _setup_listeners(self) -> None:
        page = self._page
        page.on("console", self._on_console)
        page.on("pageerror", self._on_page_error)
        page.on("request", self._on_request)
        page.on("response", self._on_response)

    def _on_console(self, msg) -> None:
        entry = {"type": msg.type, "text": msg.text, "timestamp": time.time()}
        self._console_messages.append(entry)
        self._emit("console", entry)

    def _on_page_error(self, error) -> None:
        entry = {"message": str(error), "timestamp": time.time()}
        self._errors.append(entry)
        self._emit("error", entry)

    def _on_request(self, request) -> None:
        entry = {"url": request.url, "method": request.method, "timestamp": time.time()}
        self._network_requests.append(entry)
        self._emit("request", entry)

    def _on_response(self, response) -> None:
        for req in self._network_requests:
            if req["url"] == response.url and "status" not in req:
                req["status"] = response.status
                req["duration_ms"] = (time.time() - req["timestamp"]) * 1000
                break

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.headless)
        self._context = await self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height}
        )
        self._page = await self._context.new_page()
        self._setup_listeners()
        logger.info("Playwright backend started")

    async def stop(self) -> None:
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()
        logger.info("Playwright backend stopped")

    @property
    def page(self) -> Any:
        return self._page

    async def navigate(self, url: str, timeout: int = 20000) -> NavigationResult:
        t0 = time.time()
        try:
            resp = await self._page.goto(url, wait_until="load", timeout=timeout)
            status = resp.status if resp else 0
            try:
                await self._page.wait_for_function(
                    "() => !document.body.innerText.includes('Connecting...')",
                    timeout=15000,
                )
            except Exception:
                pass
            body = await self._page.inner_text("body")
            return NavigationResult(
                url=url, status=status, body_length=len(body), duration_s=time.time() - t0
            )
        except Exception as exc:
            return NavigationResult(
                url=url, status=0, body_length=0, duration_s=time.time() - t0,
                errors=[str(exc)],
            )

    async def click(self, target: str, kind: str = "button", timeout: int = 5000) -> ClickResult:
        t0 = time.time()
        try:
            el = self._page.get_by_role("link" if kind == "link" else "button", name=target).first
            await el.click(timeout=timeout, force=True)
            return ClickResult(element=target, found=True, duration_s=time.time() - t0)
        except Exception as exc:
            return ClickResult(
                element=target, found=False, duration_s=time.time() - t0, error=str(exc)
            )

    async def fill(
        self, target: str, value: str, kind: str = "placeholder", timeout: int = 5000
    ) -> FillResult:
        try:
            inp = (
                self._page.get_by_label(target).first
                if kind == "label"
                else self._page.locator(f"input[placeholder='{target}']").first
            )
            await inp.fill(value)
            return FillResult(element=target, value=value, success=True)
        except Exception as exc:
            return FillResult(
                element=target, value=value, success=False, error=str(exc)
            )

    async def wait_for_text(self, text: str, timeout: int = 10000) -> bool:
        try:
            await self._page.wait_for_function(
                f"() => document.body.innerText.includes('{text}')", timeout=timeout
            )
            return True
        except Exception:
            return False

    async def get_body_text(self) -> str:
        return await self._page.inner_text("body")

    async def get_url(self) -> str:
        return self._page.url

    async def take_screenshot(self, path: str) -> None:
        await self._page.screenshot(path=path, full_page=True)

    async def evaluate(self, expression: str) -> Any:
        return await self._page.evaluate(expression)

    def devtools_entries(self) -> list[DevToolsEntry]:
        entries: list[DevToolsEntry] = []
        for m in self._console_messages:
            entries.append(DevToolsEntry(kind="console", timestamp=m["timestamp"], data=m))
        for e in self._errors:
            entries.append(DevToolsEntry(kind="error", timestamp=e["timestamp"], data=e))
        for r in self._network_requests:
            entries.append(DevToolsEntry(kind="network", timestamp=r["timestamp"], data=r))
        entries.sort(key=lambda e: e.timestamp)
        return entries

    def clear_logs(self) -> None:
        self._console_messages.clear()
        self._network_requests.clear()
        self._errors.clear()


# =====================================================================
# ComputerUseAgent — DevTools built in by default
# =====================================================================


class ComputerUseAgent:
    """Browser automation agent with DevTools monitoring built in by default.

    Accepts any backend object with browser methods (start/stop/page/
    navigate/click/fill/wait_for_text/…) via ``backend=``.  The default
    backend is Playwright.

    DevTools following is built in: every action is recorded as a step,
    and ``report()``/``to_json()`` produce an analytics summary.  There is
    no separate follower class needed — this agent is the follower.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:5173",
        api_url: str = "http://localhost:8000",
        headless: bool = True,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        backend: Any = None,
    ):
        self.base_url = base_url
        self.api_url = api_url
        self.headless = headless
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._devtools_log: list[DevToolsEntry] = []
        self._console_messages: list[dict[str, Any]] = []
        self._network_requests: list[dict[str, Any]] = []
        self._errors: list[dict[str, Any]] = []
        self._performance: dict[str, Any] = {}
        self._step_counter = 0

        # Step tracking / follower state (built in by default)
        self._steps: list[StepRecord] = []
        self._start_time: float = 0
        self._console_snapshot_idx = 0
        self._network_snapshot_idx = 0

        if backend is not None:
            self._backend = backend
        else:
            self._backend = _PlaywrightBackend(
                headless=headless,
                viewport_width=viewport_width,
                viewport_height=viewport_height,
            )
            self._backend.set_event_handler(self._on_backend_event)

    def _on_backend_event(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "console":
            self._console_messages.append(data)
            self._devtools_log.append(
                DevToolsEntry(
                    kind="console",
                    timestamp=data.get("timestamp", time.time()),
                    data=data,
                )
            )
        elif kind == "error":
            self._errors.append(data)
            self._devtools_log.append(
                DevToolsEntry(
                    kind="error",
                    timestamp=data.get("timestamp", time.time()),
                    data=data,
                )
            )
        elif kind == "request":
            self._network_requests.append(data)
            self._devtools_log.append(
                DevToolsEntry(
                    kind="network",
                    timestamp=data.get("timestamp", time.time()),
                    data=data,
                )
            )

    async def start(self) -> None:
        await self._backend.start()
        self._page = self._backend.page
        self._start_time = time.time()
        logger.info("ComputerUseAgent started (base=%s)", self.base_url)

    async def stop(self) -> None:
        await self._backend.stop()
        logger.info("ComputerUseAgent stopped")

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *args):
        await self.stop()

    # ── Navigation ─────────────────────────────────────────────

    async def navigate(self, path: str, timeout: int = 20000) -> NavigationResult:
        t0 = time.time()
        url = f"{self.base_url}{path}"
        try:
            result = await self._backend.navigate(url, timeout)
            return NavigationResult(
                url=result.url,
                status=result.status,
                body_length=result.body_length,
                duration_s=time.time() - t0,
                errors=list(result.errors),
            )
        except Exception as exc:
            return NavigationResult(
                url=url, status=0, body_length=0, duration_s=time.time() - t0,
                errors=[str(exc)],
            )

    async def reload(self, ignore_cache: bool = False) -> NavigationResult:
        t0 = time.time()
        try:
            await self._backend.page.reload(
                wait_until="load", timeout=20000, ignore_cache=ignore_cache
            )
            body = await self._backend.page.inner_text("body")
            return NavigationResult(
                url=self._backend.page.url,
                status=200,
                body_length=len(body),
                duration_s=time.time() - t0,
            )
        except Exception as exc:
            return NavigationResult(
                url=self._backend.page.url,
                status=0,
                body_length=0,
                duration_s=time.time() - t0,
                errors=[str(exc)],
            )

    # ── Interaction ────────────────────────────────────────────

    async def click_button(self, name: str, timeout: int = 5000) -> ClickResult:
        t0 = time.time()
        try:
            result = await self._backend.click(name, kind="button", timeout=timeout)
            return ClickResult(
                element=result.element,
                found=result.found,
                duration_s=time.time() - t0,
                error=result.error,
            )
        except Exception as exc:
            return ClickResult(
                element=name, found=False, duration_s=time.time() - t0, error=str(exc)
            )

    async def click_link(self, name: str, timeout: int = 5000) -> ClickResult:
        t0 = time.time()
        try:
            result = await self._backend.click(name, kind="link", timeout=timeout)
            return ClickResult(
                element=result.element,
                found=result.found,
                duration_s=time.time() - t0,
                error=result.error,
            )
        except Exception as exc:
            return ClickResult(
                element=name, found=False, duration_s=time.time() - t0, error=str(exc)
            )

    async def click_selector(self, selector: str, timeout: int = 5000) -> ClickResult:
        t0 = time.time()
        try:
            el = self._backend.page.locator(selector).first
            await el.click(timeout=timeout, force=True)
            return ClickResult(element=selector, found=True, duration_s=time.time() - t0)
        except Exception as exc:
            return ClickResult(
                element=selector, found=False, duration_s=time.time() - t0, error=str(exc)
            )

    async def fill_input(self, placeholder: str, value: str) -> FillResult:
        try:
            result = await self._backend.fill(placeholder, value, kind="placeholder")
            return FillResult(
                element=result.element,
                value=result.value,
                success=result.success,
                error=result.error,
            )
        except Exception as exc:
            return FillResult(
                element=placeholder, value=value, success=False, error=str(exc)
            )

    async def fill_by_label(self, label: str, value: str) -> FillResult:
        try:
            result = await self._backend.fill(label, value, kind="label")
            return FillResult(
                element=result.element,
                value=result.value,
                success=result.success,
                error=result.error,
            )
        except Exception as exc:
            return FillResult(
                element=label, value=value, success=False, error=str(exc)
            )

    async def select_option(self, label: str, value: str) -> ClickResult:
        t0 = time.time()
        try:
            sel = self._backend.page.get_by_label(label).first
            await sel.select_option(value)
            return ClickResult(element=label, found=True, duration_s=time.time() - t0)
        except Exception as exc:
            return ClickResult(
                element=label, found=False, duration_s=time.time() - t0, error=str(exc)
            )

    async def press_key(self, key: str) -> None:
        await self._backend.page.keyboard.press(key)

    # ── Queries ────────────────────────────────────────────────

    async def get_body_text(self) -> str:
        return await self._backend.get_body_text()

    async def get_page_title(self) -> str:
        return await self._backend.page.title()

    async def get_url(self) -> str:
        return await self._backend.get_url()

    async def element_exists(self, role: str, name: str = "") -> bool:
        try:
            if name:
                count = await self._backend.page.get_by_role(role, name=name).count()
            else:
                count = await self._backend.page.get_by_role(role).count()
            return count > 0
        except Exception:
            return False

    async def wait_for_text(self, text: str, timeout: int = 10000) -> bool:
        try:
            return await self._backend.wait_for_text(text, timeout)
        except Exception:
            return False

    async def wait_for_selector(self, selector: str, timeout: int = 10000) -> bool:
        try:
            await self._backend.page.wait_for_selector(selector, timeout=timeout)
            return True
        except Exception:
            return False

    async def take_screenshot(self, path: str) -> None:
        await self._backend.take_screenshot(path)

    async def evaluate(self, expression: str) -> Any:
        return await self._backend.evaluate(expression)

    # ── DevTools ───────────────────────────────────────────────

    async def collect_performance(self) -> dict[str, Any]:
        try:
            perf = await self._backend.page.evaluate(
                """() => {
                const perf = performance;
                const entries = perf.getEntriesByType('navigation');
                const nav = entries.length > 0 ? entries[0] : null;
                return {
                    domContentLoaded: nav ? nav.domContentLoadedEventEnd : 0,
                    loadEvent: nav ? nav.loadEventEnd : 0,
                    domInteractive: nav ? nav.domInteractive : 0,
                    responseTime: nav ? nav.responseEnd - nav.requestStart : 0,
                    resourceCount: perf.getEntriesByType('resource').length,
                    memoryUsed: perf.memory ? perf.memory.usedJSHeapSize : 0,
                    memoryTotal: perf.memory ? perf.memory.totalJSHeapSize : 0,
                };
            }"""
            )
            self._performance = perf
            return perf
        except Exception:
            return {}

    def devtools_report(self) -> DevToolsReport:
        return DevToolsReport(
            console_messages=list(self._console_messages),
            network_requests=list(self._network_requests),
            errors=list(self._errors),
            performance=dict(self._performance),
            total_console=len(self._console_messages),
            total_requests=len(self._network_requests),
            total_errors=len(self._errors),
            summary=self._build_summary(),
        )

    def _build_summary(self) -> str:
        parts = [
            f"Console: {len(self._console_messages)} messages",
            f"Network: {len(self._network_requests)} requests",
            f"Errors: {len(self._errors)} page errors",
        ]
        if self._performance:
            parts.append(f"Memory: {self._performance.get('memoryUsed', 0) / 1024 / 1024:.1f}MB")
        return " | ".join(parts)

    def clear_logs(self) -> None:
        self._devtools_log.clear()
        self._console_messages.clear()
        self._network_requests.clear()
        self._errors.clear()
        self._performance.clear()
        self._backend.clear_logs()

    # ── Step recording ─────────────────────────────────────────

    def step(self, description: str) -> dict[str, Any]:
        self._step_counter += 1
        return {
            "step": self._step_counter,
            "description": description,
            "timestamp": time.time(),
            "url": self._page.url if self._page else "",
            "console_count": len(self._console_messages),
            "error_count": len(self._errors),
        }

    def get_full_log(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": entry.kind,
                "timestamp": entry.timestamp,
                "data": entry.data,
            }
            for entry in self._devtools_log
        ]

    # ── Follower step-wrapped actions (built in by default) ─────

    def _take_snapshot(self) -> tuple[int, int, int]:
        return (
            len(self._console_messages),
            len(self._network_requests),
            len(self._errors),
        )

    def _get_new_items(self, snapshot: tuple[int, int, int]) -> dict:
        console_start = self._console_snapshot_idx
        network_start = self._network_snapshot_idx
        self._console_snapshot_idx = snapshot[0]
        self._network_snapshot_idx = snapshot[1]

        new_console = self._console_messages[console_start : snapshot[0]]
        new_network = self._network_requests[network_start : snapshot[1]]

        console_errors = [
            f"{m['type']}: {m['text'][:100]}"
            for m in new_console
            if m.get("type") in ("error", "warning")
        ]
        failed_requests = [
            f"{r.get('method', 'GET')} {r['url'][:80]} -> {r.get('status', '?')}"
            for r in new_network
            if r.get("status", 200) >= 400
        ]

        return {
            "console_errors": console_errors,
            "failed_requests": failed_requests,
        }

    async def _record_step(
        self, action: str, detail: str = "", coro=None
    ) -> StepRecord:
        self._step_counter += 1
        snapshot_before = self._take_snapshot()
        t0 = time.time()

        record = StepRecord(
            step=self._step_counter,
            action=action,
            url=self._page.url if self._page else "",
            timestamp=t0,
            duration_s=0,
            console_count=snapshot_before[0],
            request_count=snapshot_before[1],
            error_count=snapshot_before[2],
        )

        try:
            if coro is not None:
                await coro
        except Exception:
            pass

        try:
            await self.collect_performance()
        except Exception:
            pass

        snapshot_after = self._take_snapshot()
        new_items = self._get_new_items(snapshot_after)

        record.duration_s = time.time() - t0
        record.console_count = snapshot_after[0]
        record.request_count = snapshot_after[1]
        record.error_count = snapshot_after[2]
        record.console_errors = new_items["console_errors"]
        record.failed_requests = new_items["failed_requests"]
        record.success = record.error_count == 0 and not record.console_errors
        record.detail = detail

        self._steps.append(record)
        logger.info(
            "[Step %d] %s | console=%d network=%d errors=%d%s",
            record.step,
            action,
            record.console_count,
            record.request_count,
            record.error_count,
            f" | {record.detail}" if record.detail else "",
        )

        return record

    async def navigate_step(self, path: str) -> StepRecord:
        return await self._record_step(f"navigate to {path}", coro=self.navigate(path))

    async def click_step(self, name: str, kind: str = "button") -> StepRecord:
        result = (
            await self.click_button(name)
            if kind == "button"
            else await self.click_link(name)
        )
        return await self._record_step(
            f"click {kind} '{name}'",
            detail=f"found={result.found}" + (f" error={result.error}" if result.error else ""),
        )

    async def fill_step(
        self, target: str, value: str, kind: str = "placeholder"
    ) -> StepRecord:
        result = (
            await self.fill_by_label(target, value)
            if kind == "label"
            else await self.fill_input(target, value)
        )
        return await self._record_step(
            f"fill '{target}' = '{value}'",
            detail=f"success={result.success}",
        )

    async def wait_step(self, text: str, timeout: int = 10000) -> StepRecord:
        found = await self.wait_for_text(text, timeout)
        return await self._record_step(f"wait for '{text}'", detail=f"found={found}")

    async def screenshot_step(self, path: str) -> StepRecord:
        await self.take_screenshot(path)
        return await self._record_step(f"screenshot -> {path}")

    # ── Follower report (built in by default) ────────────────────

    def _compute_network_analytics(self) -> NetworkAnalytics:
        requests = self._network_requests
        total = len(requests)
        failed = sum(1 for r in requests if r.get("status", 200) >= 400)

        latencies = [r.get("latency_ms", 0) for r in requests if r.get("latency_ms")]
        avg_lat = sum(latencies) / len(latencies) if latencies else 0
        max_lat = max(latencies) if latencies else 0
        slowest = ""
        for r in requests:
            if r.get("latency_ms", 0) == max_lat and max_lat > 0:
                slowest = r.get("url", "")[:120]
                break

        by_status: dict[str, int] = Counter()
        by_type: dict[str, int] = Counter()
        for r in requests:
            status = str(r.get("status", "?"))
            by_status[status] += 1
            rtype = r.get("resourceType", "other")
            by_type[rtype] += 1

        return NetworkAnalytics(
            total_requests=total,
            failed_requests=failed,
            avg_latency_ms=avg_lat,
            max_latency_ms=max_lat,
            slowest_url=slowest,
            by_status=dict(by_status),
            by_type=dict(by_type),
        )

    def _compute_console_analytics(self) -> ConsoleAnalytics:
        messages = self._console_messages
        errors = [m for m in messages if m.get("type") == "error"]
        warnings = [m for m in messages if m.get("type") == "warning"]
        infos = [m for m in messages if m.get("type") == "info"]

        categories: dict[str, int] = Counter()
        for m in errors:
            text = m.get("text", "")
            if "TypeError" in text:
                categories["TypeError"] += 1
            elif "ReferenceError" in text:
                categories["ReferenceError"] += 1
            elif "SyntaxError" in text:
                categories["SyntaxError"] += 1
            elif "network" in text.lower() or "fetch" in text.lower():
                categories["NetworkError"] += 1
            else:
                categories["Other"] += 1

        most_common = ""
        if categories:
            most_common = categories.most_common(1)[0][0]

        return ConsoleAnalytics(
            total_messages=len(messages),
            errors=len(errors),
            warnings=len(warnings),
            info=len(infos),
            error_categories=dict(categories),
            most_common_error=most_common,
        )

    def _compute_step_perf(self) -> list[StepPerformance]:
        return [
            StepPerformance(
                action=s.action,
                duration_s=s.duration_s,
                url=s.url,
                errors=s.error_count,
                requests=s.request_count,
                console_errors=len(s.console_errors),
            )
            for s in self._steps
        ]

    def report(self) -> FollowerReport:
        total_console = len(self._console_messages)
        total_requests = len(self._network_requests)
        total_errors = len(self._errors)

        all_console_errors = [
            {"type": m["type"], "text": m["text"][:200], "timestamp": m["timestamp"]}
            for m in self._console_messages
            if m.get("type") in ("error",)
        ]
        all_failed_requests = [
            {"url": r["url"][:200], "method": r.get("method", "GET"), "status": r.get("status")}
            for r in self._network_requests
            if r.get("status", 200) >= 400
        ]

        total_duration = time.time() - self._start_time if self._start_time else 0

        network = self._compute_network_analytics()
        console = self._compute_console_analytics()
        step_perf = self._compute_step_perf()

        parts = [
            f"Steps: {len(self._steps)}",
            f"Console: {total_console} ({console.errors} err, {console.warnings} warn)",
            f"Network: {total_requests} ({network.failed_requests} failed, {network.avg_latency_ms:.0f}ms avg)",
            f"Errors: {total_errors}",
            f"Duration: {total_duration:.1f}s",
        ]
        if console.most_common_error:
            parts.append(f"Top error: {console.most_common_error}")

        return FollowerReport(
            steps=list(self._steps),
            total_steps=len(self._steps),
            total_console=total_console,
            total_requests=total_requests,
            total_errors=total_errors,
            total_console_errors=len(all_console_errors),
            total_failed_requests=len(all_failed_requests),
            duration_s=total_duration,
            all_console_errors=all_console_errors,
            all_failed_requests=all_failed_requests,
            summary=" | ".join(parts),
            network=network,
            console=console,
            step_perf=step_perf,
        )

    def clear(self) -> None:
        self._steps.clear()
        self._step_counter = 0
        self._console_snapshot_idx = 0
        self._network_snapshot_idx = 0
        self.clear_logs()

    # ── Framework-agnostic seam ─────────────────────────────────

    def observe(self) -> dict[str, Any]:
        """Return current page state as a plain dict (observe step)."""
        return {
            "url": self._page.url if self._page else "",
            "title": "",
            "body_text": "",
            "console_errors": [
                m["text"] for m in self._console_messages if m.get("type") == "error"
            ],
            "page_errors": [e["message"] for e in self._errors],
            "console_count": len(self._console_messages),
            "error_count": len(self._errors),
        }

    def act(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one structured action and return {"ok", "action", "result", "observation"}.

        Action types: navigate / click / fill / wait_for_text / press_key / screenshot.
        """
        action_type = action.get("type", "")

        async def _run() -> dict[str, Any]:
            if action_type == "navigate":
                res = await self.navigate(action.get("path", "/"))
                return {"ok": res.status > 0, "result": res}
            if action_type == "click":
                res = await self.click_button(action.get("target", ""))
                if action.get("kind") == "link":
                    res = await self.click_link(action.get("target", ""))
                return {"ok": res.found, "result": res}
            if action_type == "fill":
                res = await self.fill_input(action.get("target", ""), action.get("value", ""))
                return {"ok": res.success, "result": res}
            if action_type == "wait_for_text":
                ok = await self.wait_for_text(action.get("text", ""))
                return {"ok": ok, "result": {"found": ok}}
            if action_type == "press_key":
                await self.press_key(action.get("key", "Enter"))
                return {"ok": True, "result": {"key": action.get("key")}}
            if action_type == "screenshot":
                await self.take_screenshot(action.get("path", "/tmp/screenshot.png"))
                return {"ok": True, "result": {"path": action.get("path")}}
            return {"ok": False, "result": {"error": f"unknown action type: {action_type!r}"}}

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                # Called from within a running event loop (e.g. ReAct framework
                # calling act() from sync code).  Run on the loop and block.
                future = asyncio.run_coroutine_threadsafe(_run(), loop)
                result = future.result(timeout=30)
            else:
                result = asyncio.run(_run())
        except Exception as exc:
            result = {"ok": False, "result": {"error": str(exc)}}

        result["action"] = action_type
        try:
            result["observation"] = self.observe()
        except Exception:
            result["observation"] = {}
        return result


# DevToolsFollower is an alias — DevTools follower behavior is built into
# ComputerUseAgent by default.  Kept for backward compatibility.
DevToolsFollower = ComputerUseAgent

__all__ = [
    "ComputerUseAgent",
    "DevToolsFollower",
    "DevToolsEntry",
    "NavigationResult",
    "ClickResult",
    "FillResult",
    "DevToolsReport",
    "StepRecord",
    "NetworkAnalytics",
    "ConsoleAnalytics",
    "StepPerformance",
    "FollowerReport",
    "_PlaywrightBackend",
]
