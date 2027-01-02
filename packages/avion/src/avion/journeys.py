"""Data-driven journey steps for the avion testing package.

Avion is the user journey / usability testing engine; *journeys themselves
are declared as metadata* (see ``packages/journeys/src/journeys/flows.toml``
for SloughGPT's own). This module is the interpreter: declarative step data
(one mapping per step, ``{"op": "wait", "text": "Chat"}``) becomes avion
``TaskStep`` objects via the factories below, and :func:`build_steps` is the
dispatch from data to factories.

Step factories (``s_goto``, ``s_wait``, ...) are the programmatic API;
``build_steps`` is the metadata API. Both end at the same TaskSteps.

Engine note: the Playwright backend on Firefox — chromium never commits
navigations on some hardware, which is a backend concern, not a step concern.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping, Sequence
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
