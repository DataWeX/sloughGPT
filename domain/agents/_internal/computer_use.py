"""
Computer-Use Agent — navigates the sloughGPT web UI via Playwright.

Provides a high-level API for browser automation with built-in DevTools
monitoring: captures console logs, network requests, performance metrics,
and error events during navigation.

The agent is composable: pass any object with browser methods as
``backend=`` (a test mock, a ReAct framework's driver, …) and the agent
calls its methods directly.  When omitted, a Playwright backend is used.

Usage:
    from domain.agents._internal.computer_use import ComputerUseAgent

    async with ComputerUseAgent() as agent:
        await agent.navigate("/training")
        await agent.click_button("Train")
        await agent.fill_input("epochs", "5")
        await agent.wait_for_text("Training complete")
        report = agent.devtools_report()

    # Framework-agnostic: any caller drives via act/observe
    obs = agent.observe()                         # {"url", "title", "body_text", "errors", …}
    result = agent.act({"type": "click", "target": "Train"})

Requirements:
    playwright install chromium
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("slo.agents.computer_use")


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
                url=url, status=0, body_length=0, duration_s=time.time() - t0, errors=[str(exc)]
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


class ComputerUseAgent:
    """Browser automation agent with DevTools monitoring.

    Accepts any backend object with browser methods (start/stop/page/
    navigate/click/fill/wait_for_text/…) via ``backend=``.  The default
    backend is Playwright.

    All public methods are async and safe to call from any event loop or
    framework (ReAct, etc.).  ``act``/``observe`` give a simple
    action⇄observation seam for frameworks that drive via dicts.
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

    # ── Framework-agnostic seam ────────────────────────────────

    def observe(self) -> dict[str, Any]:
        """Return current page state as a plain dict (observe step).

        Synchronous — does not await the page, so safe to call from any
        event loop or thread.  ``title``/``body_text`` are empty until an
        async query fetches them.
        """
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
            result = asyncio.run(_run())
        except Exception as exc:
            result = {"ok": False, "result": {"error": str(exc)}}

        result["action"] = action_type
        try:
            result["observation"] = self.observe()
        except Exception:
            result["observation"] = {}
        return result
