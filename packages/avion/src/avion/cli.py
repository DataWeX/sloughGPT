"""avion CLI — drive a debuggable Chromium from the terminal.

Python-side parity with the chrome-devtools MCP verbs, over raw CDP.
One invocation = one CDP session; the browser keeps its state between
invocations, so ``open`` then ``click`` operate on the same page.

Usage::

    avion open http://localhost:3000/chat
    avion snapshot
    avion click "#send"            # --by css|text|testid|label|role|xpath [--nth N]
                                   # multi-match: identify the set, click every rendered match
    avion --widget click "#send"   # same, with the live-state panel in the page
    avion fill "input[name=q]" "hello"
    avion wait "Start Training" --timeout 15
    avion shot page.png
    avion console --errors
    avion network --json
    avion launch --profile x           # own a browser; --no-wait detaches it
    avion run flow.json --profile x    # complete a recorded flow (or --cdp attach)
    avion agent "sign in and search" --soul model.soul --profile x  # our model drives the loop
    avion repl --record flow.json      # author a flow by driving; avion run completes it
    avion repl
    avion record http://x/ --out rec/ --fps 3 --target element --selector "#app"
    avion stop rec/                    # recover a recording whose process died
    avion view rec/                    # one self-contained HTML player (scrubber + boxes)
    avion compare runA runB            # diff two journey runs (steps + screenshots)
    avion export rec/ --mp4            # capability-gated: needs imageio-ffmpeg

One invocation = one CDP session, but ``console``/``network`` keep history:
each session appends what it captured to a per-endpoint store, and ``open``
starts a fresh capture — so ``open`` then ``click`` then ``console`` reports
the errors the page produced, not an empty list.

Environment: AVION_CDP_URL overrides the debug endpoint
(default ws://localhost:9222). Requires a Chromium started with
``--remote-debugging-port=9222`` — on hosts without unprivileged
user namespaces add ``--no-sandbox --password-store=basic`` so
navigation cannot stall — and ``pip install websockets``.
AVION_STATE_DIR relocates the capture store (default: $TMPDIR/avion).
AVION_WIDGET=1 (or the global ``--widget`` flag) shows the live-state
overlay panel in the page — match set, hidden/clicked flags, recording
badge; it never appears in ``shot`` captures.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from avion.events.models import Event, EventType

_DEFAULT_CDP = os.environ.get("AVION_CDP_URL", "ws://localhost:9222")
_HINT = (
    "Start one with:\n"
    "  chromium --headless --no-sandbox --password-store=basic"
    " --remote-debugging-port=9222\n"
    "(or set AVION_CDP_URL to an existing debug endpoint)"
)


def _state_dir() -> Path:
    """Where captured console/network events live between invocations."""
    override = os.environ.get("AVION_STATE_DIR")
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / "avion"


def _events_path(cdp_url: str) -> Path:
    key = hashlib.sha1(cdp_url.encode()).hexdigest()[:16]
    return _state_dir() / f"events-{key}.json"


def _load_events(cdp_url: str) -> dict[str, list]:
    """Events captured by earlier invocations against this endpoint."""
    try:
        data = json.loads(_events_path(cdp_url).read_text())
    except (OSError, ValueError):
        return {"console": [], "network": []}
    return {
        "console": list(data.get("console", [])),
        "network": list(data.get("network", [])),
    }


def _reset_events(cdp_url: str) -> None:
    try:
        _events_path(cdp_url).unlink()
    except OSError:
        pass


def _merge(history: list[dict[str, Any]], live: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """History plus this session's replay, never repeating a known entry."""
    out = list(history)
    for entry in live:
        if entry not in history:
            out.append(entry)
    return out


def _persist_events(cdp_url: str, backend: Any) -> None:
    """Append this session's capture to the endpoint's store (atomic write)."""
    existing = _load_events(cdp_url)
    data = {
        "console": existing["console"] + backend.console_entries(),
        "network": existing["network"] + backend.network_entries(),
    }
    path = _events_path(cdp_url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    except OSError:
        pass  # capture is best-effort; never fail the command over it


def _fail(msg: str, code: int = 1) -> int:
    print(f"avion: {msg}", file=sys.stderr)
    return code


async def _session(cdp_url: str, fn: Callable[[Any], Any], cmd: str | None = None) -> int:
    """Run one command against a live CDP endpoint; map errors to exits."""
    from avion.backends.cdp import CdpBackend

    backend = CdpBackend(cdp_url=cdp_url)
    try:
        await backend.start()
    except Exception as e:
        print(f"avion: cannot reach Chromium at {cdp_url}: {e}", file=sys.stderr)
        print(_HINT, file=sys.stderr)
        return 2
    if cmd == "open":
        _reset_events(cdp_url)  # a new journey starts a fresh capture
    # Chrome re-sends its buffered console to every new client. A command that
    # drives the page must drop it (or each run would duplicate the previous
    # run's output); console/network keep it so attaching late still reports
    # what the page said.
    if cmd not in ("console", "network"):
        backend.clear_events()
    try:
        result = await fn(backend)
        return int(result) if isinstance(result, int) else 0
    except Exception as e:
        return _fail(str(e))
    finally:
        await backend.stop()
        if cmd not in ("console", "network"):
            _persist_events(cdp_url, backend)


def _locator(value: str, by: str):
    from avion.core.element import ElementLocator, Selector, SelectorStrategy

    if by == "css":
        return ElementLocator.css(value)
    if by == "text":
        return ElementLocator.text(value)
    if by == "testid":
        return ElementLocator.test_id(value)
    if by == "label":
        return ElementLocator.label(value)
    if by == "role":
        return ElementLocator.role(value)
    if by == "xpath":
        return ElementLocator(selectors=(Selector(SelectorStrategy.XPATH, value),))
    raise SystemExit(_fail(f"unknown --by {by!r} (css|text|testid|label|role|xpath)"))


# ── commands ────────────────────────────────────────────────────────────


async def _cmd_open(b, url: str, widget=None) -> int:
    await b.navigate(url)
    await b.wait_for_timeout(400)
    title = await b.get_title()
    final_url = await b.get_url()
    print(f"{final_url}  ({title})")
    # Push AFTER the navigation: this is the self-healing re-injection —
    # the new page gets the panel with its first frame, no listener needed.
    await _push(
        widget,
        {"action": "open", "url": final_url, "title": title, "ts": _now(), "code": 0},
    )
    return 0


async def _cmd_snapshot(b) -> int:
    url = await b.get_url()
    title = await b.get_title()
    print(f"URL:   {url}")
    print(f"Title: {title}")
    tree = await b.get_accessibility_tree()
    if not tree:
        # A backend without an accessibility API says so; an empty listing here
        # would read as "the page has nothing on it".
        print("A11y:  none exposed by this backend")
        return 0
    lines = _snapshot_lines(tree)
    print(f"A11y:  {len(lines)} named nodes")
    for line in lines[:40]:
        print(line)
    if len(lines) > 40:
        print(f"  ... {len(lines) - 40} more")
    return 0


def _snapshot_lines(tree: dict[str, Any], indent: str = "  ") -> list[str]:
    """One indented line per node that says where it is or what it holds.

    The tree is the normalized {role, name, children} shape every backend
    emits, not Chrome's raw AX nodes, which this command used to unpack.
    """
    name = str(tree.get("name") or tree.get("text") or "")
    pos = tree.get("pos")
    lines = []
    if name or pos:
        role = str(tree.get("role", "generic"))
        lines.append(f"{indent}{role:<14} {name[:80]}{' @ ' + pos if pos else ''}")
    for child in tree.get("children") or []:
        lines.extend(_snapshot_lines(child, indent + "  "))
    return lines


async def _fail_missing(b, value: str, by: str) -> int:
    """Not-found path: the failure line, then the near-miss report.

    Best-effort by construction: a backend without ``near_miss`` (or a
    page that errors while probing) degrades to the plain line — the
    report must never turn a clean miss into a crash.
    """
    code = _fail(f"element not found ({by}): {value}")
    near = getattr(b, "near_miss", None)
    if near is None:
        return code
    try:
        lines = await near(_locator(value, by))
    except Exception:
        return code
    if lines:
        print("near-miss:", file=sys.stderr)
        for line in lines:
            print(f"  {line}", file=sys.stderr)
    return code


def _widget_enabled(args: argparse.Namespace) -> bool:
    """Whether the live-state widget overlay is on for this invocation."""
    return bool(getattr(args, "widget", False)) or os.environ.get("AVION_WIDGET") == "1"


def _widget_bridge(b, enabled: bool):
    """A WidgetBridge over ``b`` when the widget is on, else None.

    Backends without ``evaluate`` (pre-overlay fakes) simply get no
    widget — the overlay is debug sugar, never a capability requirement.
    """
    if not enabled or not hasattr(b, "evaluate"):
        return None
    from avion.interact.widget import WidgetBridge

    return WidgetBridge(b)


async def _push(widget, frame: dict[str, Any]) -> None:
    """Push one state frame; a None widget (off) is the common case."""
    if widget is not None:
        await widget.push(frame)


def _now() -> str:
    return time.strftime("%H:%M:%S")


async def _quiet_eval(b, expr: str) -> None:
    """Evaluate best-effort: capture hygiene must never fail a verb."""
    try:
        await b.evaluate(expr)
    except Exception:
        pass


async def _resolve_matches(b, loc) -> list:
    """Every match for ``loc`` — the identify-first input of ``click``.

    Degrades to the single-match path for backends that only implement
    ``find_element`` (pre-multi fakes), so a 1-element result is exactly
    what the old code saw. ``find_elements`` is authoritative when the
    backend has it — every real backend defines ``find_element`` as its
    first match, so calling both would only double the probes.
    """
    find_all = getattr(b, "find_elements", None)
    if find_all is not None:
        found = await find_all(loc)
        if isinstance(found, list):
            return found
    el = await b.find_element(loc)
    return [el] if el is not None else []


def _rendered(el) -> bool:
    """Whether a resolved match is visible enough to be worth clicking.

    Only an explicit ``False`` skips: a backend that never populated the
    flag (fakes, degraded descriptors) gets the benefit of the doubt —
    absence of evidence is not evidence of hiding.
    """
    return getattr(el, "is_visible", True) is not False


async def _cmd_click(
    b,
    value: str,
    by: str,
    nth: int | None = None,
    widget=None,
    recording: bool = False,
) -> tuple[int, list]:
    """Click the resolved match set — identify first, then act.

    Every match is resolved and reported BEFORE the first click (the
    identify block, printed only when there is more than one); each
    RENDERED match is then clicked, hidden ones skipped with a stderr
    report; ``nth`` picks exactly one (1-based, matching the printed
    ordinals, regardless of visibility — an explicit pick is the user's
    call).

    The multi loop runs BACKWARD over the original indices, and each hit
    is re-resolved at click time (CDP re-evaluates ``(all)[i]`` against
    the live DOM), so a hit that removes elements can never shift a
    target not yet clicked — worst case a stale index degrades to a
    no-op, never to a different element. Log lines are stamped with the
    ORIGINAL set ordinals (what was identified), not re-numbered ones.
    When nothing is rendered, fall back to the first match (what the
    pre-multi click did) and say so on stderr.

    Returns ``(exit code, elements actually clicked)`` — the hit list
    feeds per-hit recording in ``_dispatch``; empty on failure. A unique
    match keeps the pre-multi output byte for byte.

    With ``widget``, one frame is pushed at the exit mirroring the
    identify block exactly (same ``provenance()`` strings, same ordinals,
    ``clicked``/``hidden`` flags) — the on-screen twin of stdout. The
    frame is built only when the overlay is on: zero cost when off.
    """
    loc = _locator(value, by)
    elements = await _resolve_matches(b, loc)
    if not elements:
        code = await _fail_missing(b, value, by)
        await _push(
            widget,
            {
                "action": "click",
                "by": by,
                "value": value,
                "ts": _now(),
                "recording": recording,
                "code": code,
                "error": "no match",
                "matches": [],
            },
        )
        return code, []
    total = len(elements)

    frame: dict[str, Any] | None = None
    if widget is not None:
        frame = {
            "action": "click",
            "by": by,
            "value": value,
            "nth": nth,
            "ts": _now(),
            "recording": recording,
            "code": 0,
            "matches": [
                {
                    "n": i + 1,
                    "desc": el.provenance(),
                    "hidden": not _rendered(el),
                    "clicked": False,
                }
                for i, el in enumerate(elements)
            ],
        }

    if total > 1:
        # Identify the whole set BEFORE touching the page.
        print(f"{total} matches for {by}: {value}:")
        for el in elements:
            print(f"  {el.provenance()}")

    if nth is not None:
        if not 1 <= nth <= total:
            code = _fail(f"--nth {nth} out of range: {value!r} matched {total}")
            if frame is not None:
                frame["code"] = code
                frame["error"] = f"--nth {nth} out of range"
                await _push(widget, frame)
            return code, []
        picked = [elements[nth - 1]]
        await b.click(picked[0])
        print(f"clicked {by}: {value} → {picked[0].provenance()}")
        if frame is not None:
            frame["matches"][nth - 1]["clicked"] = True
            await _push(widget, frame)
        return 0, picked

    if total == 1:
        # Unique match: pre-multi behaviour, byte for byte.
        await b.click(elements[0])
        print(f"clicked {by}: {value} → {elements[0].provenance()}")
        if frame is not None:
            frame["matches"][0]["clicked"] = True
            await _push(widget, frame)
        return 0, elements

    rendered = [i for i, el in enumerate(elements) if _rendered(el)]
    if not rendered:
        print(
            f"note: all {total} matches are hidden — clicking the first match anyway",
            file=sys.stderr,
        )
        await b.click(elements[0])
        print(f"clicked {by}: {value} → {elements[0].provenance()}")
        if frame is not None:
            frame["matches"][0]["clicked"] = True
            frame["note"] = f"all {total} hidden \u2014 clicked first match anyway"
            await _push(widget, frame)
        return 0, [elements[0]]

    rendered_set = set(rendered)
    for i, el in enumerate(elements):
        if i not in rendered_set:
            print(f"skipping hidden match {i + 1}/{total}: {el.provenance()}", file=sys.stderr)

    hits: list = []
    for i in sorted(rendered, reverse=True):  # backward: mutation safety
        el = elements[i]
        await b.click(el)
        hits.append(el)
        print(f"clicked {by}: {value} → {el.provenance()}")
    if frame is not None:
        # Identity, not index: hits are the same objects, in execution order.
        hit_ids = {id(el) for el in hits}
        for row, el in zip(frame["matches"], elements):
            row["clicked"] = id(el) in hit_ids
        await _push(widget, frame)
    return 0, hits


async def _cmd_fill(b, value: str, text: str, by: str, widget=None) -> int:
    element = await b.find_element(_locator(value, by))
    if element is None:
        code = await _fail_missing(b, value, by)
        await _push(
            widget,
            {
                "action": "fill",
                "by": by,
                "value": value,
                "ts": _now(),
                "code": code,
                "error": "no match",
            },
        )
        return code
    await b.fill(element, text)
    print(f"filled {by}: {value} → {element.provenance()}")
    # The filled text goes to the panel (this screen, this run) but never
    # into recordings — flow events carry value LENGTH only, as before.
    await _push(
        widget,
        {"action": "fill", "by": by, "value": value, "text": text, "ts": _now(), "code": 0},
    )
    return 0


async def _cmd_wait(b, text: str, timeout: float, widget=None) -> int:
    if await b.wait_for_text(text, timeout=timeout):
        print(f"found: {text}")
        await _push(widget, {"action": "wait", "value": text, "ts": _now(), "code": 0})
        return 0
    code = _fail(f"timeout after {timeout}s: {text!r} not on page")
    await _push(
        widget,
        {"action": "wait", "value": text, "ts": _now(), "code": code, "error": "timeout"},
    )
    return code


async def _cmd_shot(b, path: str, widget=None) -> int:
    """Screenshot with capture hygiene — the panel never lands in a capture.

    Hide/restore run unconditionally when the backend can evaluate: a
    plain ``shot`` after ``--widget open`` must not capture the panel
    either. Both expressions are no-ops on a page without the panel, and
    failures are swallowed — a capture must never fail over the overlay.
    The ``widget`` bridge is used when given (it self-disables on
    failure); otherwise the expressions are evaluated quietly.
    """
    from avion.interact.widget import _HIDE_EXPR, _RESTORE_EXPR

    if widget is not None:
        await widget.hide()
    elif hasattr(b, "evaluate"):
        await _quiet_eval(b, _HIDE_EXPR)
    try:
        data = await b.screenshot()
    finally:
        if widget is not None:
            await widget.restore()
        elif hasattr(b, "evaluate"):
            await _quiet_eval(b, _RESTORE_EXPR)
    with open(path, "wb") as fh:
        fh.write(data)
    print(f"wrote {path} ({len(data)} bytes)")
    return 0


async def _cmd_console(
    b, errors_only: bool, as_json: bool, history: list[dict[str, Any]] | None = None
) -> int:
    entries = _merge(history or [], b.console_entries())
    if errors_only:
        entries = [e for e in entries if e["level"] in ("error", "assert")]
    if as_json:
        print(json.dumps(entries, indent=2))
        return 0
    if not entries:
        print("(no console output)")
        return 0
    for e in entries:
        print(f"[{e['level']}] {e['text']}")
    return 0


async def _cmd_network(b, as_json: bool, history: list[dict[str, Any]] | None = None) -> int:
    entries = _merge(history or [], b.network_entries())
    if as_json:
        print(json.dumps(entries, indent=2))
        return 0
    if not entries:
        print("(no network activity)")
        return 0
    for e in entries:
        status = e.get("error") or e.get("status", "?")
        print(f"{status}  {e.get('method', '')}  {e.get('url', '')}")
    return 0


async def _repl_loop(backend, recorder=None, session=None, widget=None) -> None:
    """Read verb-args lines until quit — shared by ``repl`` and ``record``.

    Teardown belongs to the caller (each command finalizes its own artifacts);
    this only drives dispatch, so recording gets the exact same verb
    semantics as a plain REPL session. The widget is created by the CALLER
    and passed in: ``repl`` enables it, ``record`` never does (its frame
    captures must stay widget-free).
    """
    while True:
        try:
            line = await asyncio.get_event_loop().run_in_executor(
                None, lambda: sys.stdin.readline()
            )
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        if line in ("quit", "exit", "q"):
            break
        try:
            code = await _dispatch(
                backend,
                shlex.split(line),
                in_session=True,
                recorder=recorder,
                session=session,
                widget=widget,
            )
        except SystemExit as e:
            code = int(e.code or 1)
        if code:
            print(f"(exit {code})")


async def _cmd_repl(
    cdp_url: str, record_path: str | None = None, widget_enabled: bool = False
) -> int:
    """Persistent session: read verb-args lines until quit."""
    from avion.backends.cdp import CdpBackend

    backend = CdpBackend(cdp_url=cdp_url)
    try:
        await backend.start()
    except Exception as e:
        print(f"avion: cannot reach Chromium at {cdp_url}: {e}", file=sys.stderr)
        print(_HINT, file=sys.stderr)
        return 2
    recorder = None
    if record_path:
        from avion.events.recorder import EventRecorder

        recorder = EventRecorder(session_name="repl")
        print(f"avion repl — connected to {cdp_url} (quit to exit) — RECORDING -> {record_path}")
    else:
        print(f"avion repl — connected to {cdp_url} (quit to exit)")
    # The overlay appears immediately (not after the first verb) and every
    # subsequent push re-injects it if the page navigated away.
    widget = _widget_bridge(backend, widget_enabled)
    await _push(
        widget,
        {"action": "connected", "ts": _now(), "recording": recorder is not None},
    )
    try:
        await _repl_loop(backend, recorder=recorder, widget=widget)
    finally:
        await backend.stop()
        _persist_events(cdp_url, backend)
        if recorder is not None:
            recorder.save(record_path)
            print(f"recorded {len(recorder)} events -> {record_path}")
    return 0


def _stamp(session, data: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Event data carrying the shared-clock stamp — passthrough without a session."""
    if session is None:
        return data
    return session.stamp(data)


async def _event_rect(session, backend, locator) -> dict[str, Any] | None:
    """Element rect for a recorded event; None when not recording or unresolvable."""
    if session is None:
        return None
    try:
        return await session.event_rect(backend, locator)
    except Exception:
        return None  # rect is overlay sugar — never fail a verb over it


def _hit_rect(session, el) -> dict[str, Any] | None:
    """Identify-time rect of a clicked hit — geometry of what was targeted.

    Per-hit (the element's own cached box), unlike the locator-level
    ``_event_rect`` which always resolves the FIRST match: with several
    hits every event needs its own box, and the pre-click box is the
    honest one — a click that removes its target would otherwise resolve
    no rect at all, or worse, the NEXT match's. Session-gated like
    ``_event_rect``; anything unresolvable degrades to None, never raises.
    """
    if session is None:
        return None
    bb = getattr(el, "bounding_box", None)
    if not isinstance(bb, dict):
        return None
    try:
        rect = {k: float(bb.get(k, 0.0) or 0.0) for k in ("x", "y", "width", "height")}
    except (TypeError, ValueError):
        return None
    return rect if rect["width"] > 0 else None


async def _dispatch(
    backend, argv: list[str], in_session: bool = False, recorder=None, session=None, widget=None
) -> int:
    """Run one command against an existing backend (repl/record path).

    ``session`` is a RecordingSession: when present, replayable events are
    stamped with the shared clock (``_t_ns``) and click/fill resolve their
    element rect so box derivation has per-event geometry. ``widget`` (when
    the caller enabled the live-state overlay) receives one frame per verb;
    ``recording`` tells the frame whether an EventRecorder is running.
    """
    verb, rest = argv[0], argv[1:]
    if verb == "open" and len(rest) >= 1:
        code = await _cmd_open(backend, rest[0], widget=widget)
        rec = _replayable(recorder, code)
        if rec is not None:
            rec.record(EventType.NAVIGATE, name=rest[0], data=_stamp(session))
        return code
    if verb == "snapshot":
        return await _cmd_snapshot(backend)
    if verb == "click" and len(rest) >= 1:
        by, rest = _pop_by(rest)
        nth, rest = _pop_nth(rest)
        code, hits = await _cmd_click(
            backend, rest[0], by, nth, widget=widget, recording=recorder is not None
        )
        rec = _replayable(recorder, code)
        if rec is not None:
            loc = _locator(rest[0], by)
            # The click resolved the element (a find) — record that as the
            # evidence barrier first, exactly like session-driven
            # recordings, so replay settles after submits instead of
            # racing them. Unparseable (xpath) names are skipped as
            # noise by replay itself. ONE barrier for the whole set: the
            # locator resolved, however many hits follow.
            rec.record(EventType.ELEMENT_FOUND, name=loc.describe(), data=_stamp(session))
            # One CLICK per hit (execution order), each carrying ITS OWN
            # identify-time rect — a locator-level rect would describe the
            # first match for every event. Replay re-drives each event by
            # locator, so multi-hit recordings stay replayable.
            for el in hits:
                click_data: dict[str, Any] = {}
                rect = _hit_rect(session, el)
                if rect is not None:
                    click_data["rect"] = rect
                rec.record(
                    EventType.CLICK,
                    name=loc.describe(),
                    data=_stamp(session, click_data),
                )
        return code
    if verb == "fill" and len(rest) >= 2:
        by, rest = _pop_by(rest)
        code = await _cmd_fill(backend, rest[0], rest[1], by, widget=widget)
        rec = _replayable(recorder, code)
        if rec is not None:
            loc = _locator(rest[0], by)
            rec.record(EventType.ELEMENT_FOUND, name=loc.describe(), data=_stamp(session))
            rect = await _event_rect(session, backend, loc)
            data: dict[str, Any] = {"value": rest[1]}
            if rect is not None:
                data["rect"] = rect
            rec.record(EventType.FILL, name=loc.describe(), data=_stamp(session, data))
        return code
    if verb == "wait" and len(rest) >= 1:
        timeout = 10.0
        if "--timeout" in rest:
            i = rest.index("--timeout")
            timeout = float(rest[i + 1])
            rest = rest[:i] + rest[i + 2 :]
        code = await _cmd_wait(backend, rest[0], timeout, widget=widget)
        rec = _replayable(recorder, code)
        if rec is not None:
            from avion.core.element import ElementLocator

            # Shared-clock stamp: the wait's discovery lands on the SAME
            # monotonic axis as frames and every other event, so the viewer
            # aligns this step too (an unstamped step falls back to the
            # previous mapping — degraded, not broken).
            rec.record(
                EventType.ELEMENT_FOUND,
                name=ElementLocator.text(rest[0]).describe(),
                data=_stamp(session),
            )
        return code
    if verb == "shot" and len(rest) >= 1:
        return await _cmd_shot(backend, rest[0], widget=widget)
    if verb == "console":
        return await _cmd_console(backend, "--errors" in rest, "--json" in rest)
    if verb == "network":
        return await _cmd_network(backend, "--json" in rest)
    if verb == "help":
        print("verbs: open snapshot click fill wait shot console network quit")
        print("quote arguments with spaces: fill 'input[name=q]' \"hello world\"")
        return 0
    return _fail(f"unknown or incomplete command: {' '.join(argv)}")


def _replayable(recorder, code: int):
    """Record only what replay can re-drive: successes, when recording.

    A failed verb is a typo the human retries — putting it in the flow
    would break every future run of it.
    """
    return recorder if recorder is not None and code == 0 else None


def _pop_by(rest: list[str]) -> tuple[str, list[str]]:
    """Strip optional ``--by <strategy>``; return strategy + remaining args."""
    by = "css"
    if "--by" in rest:
        i = rest.index("--by")
        by = rest[i + 1]
        rest = rest[:i] + rest[i + 2 :]
    return by, rest


def _pop_nth(rest: list[str]) -> tuple[int | None, list[str]]:
    """Strip optional ``--nth <n>``; return the 1-based pick + remaining args.

    Mirrors ``_pop_by`` (one flag, stripped from anywhere in the arg
    list). A malformed value fails loudly — same class as an unknown
    ``--by`` — instead of silently clicking the wrong match; the range
    check against the actual match count lives in ``_cmd_click``.
    """
    nth = None
    if "--nth" in rest:
        i = rest.index("--nth")
        if i + 1 >= len(rest):
            raise SystemExit(_fail("--nth requires a match number (1-based)"))
        try:
            nth = int(rest[i + 1])
        except ValueError:
            raise SystemExit(_fail(f"--nth requires an integer, got {rest[i + 1]!r}")) from None
        rest = rest[:i] + rest[i + 2 :]
    return nth, rest


def _load_flow_events(path: str) -> list[Event]:
    """Events from a flow file saved by ``EventRecorder.save()``.

    A malformed file surfaces as ``ValueError`` — the CLI turns that into a
    loud message and exit 1, never a traceback.
    """
    payload = json.loads(Path(path).read_text())
    raw = payload.get("events") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        raise ValueError(f"no events in flow file: {path}")
    try:
        return [Event.from_dict(d) for d in raw]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed event in {path}: {exc}") from exc


def _cmd_launch(args: argparse.Namespace) -> int:
    """Own a browser start: visible until Enter, or detached with --no-wait."""
    from avion.launch import Profile, launch_chromium

    launched = launch_chromium(Profile(args.profile), headless=args.headless, extra_args=args.arg)
    print(f"launched profile={args.profile} pid={launched.process.pid}")
    print(f"endpoint={launched.endpoint.base_ws_url}")
    if args.no_wait:
        # Detach: the browser outlives this invocation — that is the point
        # (persistent profile, other verbs attach to it).
        print(f"detach: export AVION_CDP_URL={launched.endpoint.base_ws_url}")
        return 0
    print("browser running — press Enter to stop it...", flush=True)
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass
    launched.stop()
    print("stopped.")
    return 0


async def _cmd_run(args: argparse.Namespace) -> int:
    """Complete a recorded flow: own a profile browser or attach via --cdp."""
    from avion.backends.cdp import CdpBackend
    from avion.events.replay import ReplayConfig
    from avion.flow import complete_flow
    from avion.launch import Profile, launch_chromium

    try:
        events = _load_flow_events(args.flow)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))

    launched = None
    if args.profile:
        launched = launch_chromium(
            Profile(args.profile), headless=not args.headed, extra_args=args.arg
        )
        target: Any = launched
        print(f"running flow on profile={args.profile} ({len(events)} events)", file=sys.stderr)
    else:
        target = CdpBackend(cdp_url=args.cdp)
        print(f"running flow on {args.cdp} ({len(events)} events)", file=sys.stderr)
    outcome = None
    try:
        outcome = await complete_flow(
            events,
            target,
            base_url=args.base_url,
            config=ReplayConfig(dry_run=args.dry_run),
        )
    except Exception as exc:
        return _fail(f"flow run failed: {exc}")
    finally:
        # On a challenge yield the browser STAYS OPEN — a parked browser
        # on the challenge page is the handoff, not debris to reap.
        if launched is not None and not (outcome is not None and outcome.needs_human):
            launched.stop()
    if args.json:
        print(json.dumps(outcome.to_dict(), indent=2))
    else:
        # Summarize, don't dump: one status line + the failures, nothing else.
        mark = "completed" if outcome.completed else "FAILED"
        print(
            f"{mark}: {outcome.steps_done}/{outcome.steps_total} steps — final: {outcome.final_url}"
        )
        for step in outcome.failed_steps:
            print(
                f"  step {step.get('event_seq', '?')} {step.get('action', '')}:"
                f" {step.get('error') or 'failed'}"
            )
        if outcome.needs_human:
            ch = outcome.challenge or {}
            print(
                f"needs a human: {ch.get('evidence', 'challenge page')} —"
                " close the browser when you're done with it"
            )
    if outcome.needs_human:
        return 3  # distinct from 1 (failed steps): a human must take over
    return 0 if outcome.completed else 1


def _build_agent_model(args: argparse.Namespace):
    """Resolve the agent's model: --soul, --http, or the AVION_SOUL env."""
    from avion.ai.slo import SloModel

    if args.soul:
        return SloModel.from_soul(args.soul)
    if args.http:
        api_key = args.api_key or os.environ.get("AVION_API_KEY")
        if api_key:
            return SloModel.from_chat_api(args.http, api_key=api_key, model=args.model)
        return SloModel.from_http(args.http)
    soul = os.environ.get("AVION_SOUL")
    if soul:
        return SloModel.from_soul(soul)
    return None


async def _cmd_agent(args: argparse.Namespace) -> int:
    """Drive the agent loop with our own model — own a profile or attach."""
    from avion.ai.agent import Agent, AgentConfig
    from avion.backends.cdp import CdpBackend
    from avion.launch import Profile, launch_chromium

    model = _build_agent_model(args)
    if model is None:
        return _fail("agent needs a model: --soul PATH, --http URL, or AVION_SOUL set")

    launched = None
    if args.profile:
        launched = launch_chromium(
            Profile(args.profile), headless=not args.headed, extra_args=args.arg
        )
        backend: Any = launched.backend
        print(f"agent on profile={args.profile} model={model.model_name}", file=sys.stderr)
    else:
        backend = CdpBackend(cdp_url=args.cdp)
        print(f"agent on {args.cdp} model={model.model_name}", file=sys.stderr)
    agent = Agent(model=model, config=AgentConfig(max_steps=args.max_steps))
    result = None
    try:
        await agent.start(backend=backend)
        result = await agent.run(args.task)
        await agent.stop()
    except Exception as exc:
        return _fail(f"agent run failed: {exc}")
    finally:
        # A challenge yield keeps the browser open — the parked page is
        # the human's handoff (same policy as `avion run`).
        if launched is not None and not (
            result is not None and result.stop_reason == "needs_human"
        ):
            launched.stop()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        # Summarize, don't dump: status, steps, why it stopped, then errors.
        mark = "done" if result.success else "FAILED"
        print(f"{mark}: {result.steps_taken} steps — stop: {result.stop_reason}")
        for line in (result.error or "").splitlines()[:5]:
            print(f"  {line}")
        if result.stop_reason == "needs_human":
            ch = result.challenge or {}
            print(
                f"needs a human: {ch.get('evidence', 'challenge page')} —"
                " close the browser when you're done with it"
            )
    if result.stop_reason == "needs_human":
        return 3  # distinct from 1 (failed): a human must take over
    return 0 if result.success else 1


async def _cmd_cockpit(args: argparse.Namespace) -> int:
    """Live agent console window — direct a running agent while it works.

    Serves the four-pane console (log/work/message/terminal) and drains
    its commands at step boundaries; --window opens it as its own
    browser window, --pin keeps that window on top (wmctrl, best-effort).
    Model: --soul, --http, or the AVION_SOUL env (same as `avion agent`).
    Browser: --profile owns a launch; otherwise the global --cdp flag
    (before the subcommand) or AVION_CDP_URL attaches.
    """
    from avion.ai.agent import Agent, AgentConfig
    from avion.ai.control import CommandInbox
    from avion.backends.cdp import CdpBackend
    from avion.cockpit import Cockpit, EventStream
    from avion.launch import Profile, launch_chromium

    model = _build_agent_model(args)
    if model is None:
        return _fail("cockpit needs a model: --soul PATH, --http URL, or AVION_SOUL set")

    launched = None
    if args.profile:
        launched = launch_chromium(
            Profile(args.profile), headless=not args.headed, extra_args=args.arg
        )
        backend: Any = launched.backend
        print(f"cockpit on profile={args.profile} model={model.model_name}", file=sys.stderr)
    else:
        backend = CdpBackend(cdp_url=args.cdp)
        print(f"cockpit on {args.cdp} model={model.model_name}", file=sys.stderr)

    inbox = CommandInbox()
    agent = Agent(model=model, config=AgentConfig(max_steps=args.max_steps), inbox=inbox)
    events = EventStream()
    agent.on_step(
        lambda step: events.emit(
            "step",
            {
                "step": step.step_number,
                "action": step.action.action_type.value if step.action else "",
                "observation": (step.observation or "")[:200],
                "reward": step.reward,
            },
        )
    )
    result_box: dict[str, Any] = {"result": None}

    def state() -> dict[str, Any]:
        result = result_box["result"]
        control = agent.control
        cfg = agent.config
        return {
            "task": args.task,
            "model": model.model_name,
            "running": result is None,
            "done": result is not None,
            "paused": control.paused,
            "stopped": control.stopped,
            "steps": agent.step_count,
            "instructions": control.instructions,
            "messages": list(control.messages),
            "params": {
                "max_steps": cfg.max_steps,
                "deadline_ms": cfg.deadline_ms,
                "action_delay_ms": cfg.action_delay_ms,
                "step_timeout": cfg.step_timeout,
            },
            "stop_reason": result.stop_reason if result else "",
            "transcript": result.transcript_path if result else "",
        }

    cockpit = Cockpit(
        inbox=inbox,
        events=events,
        state=state,
        records=lambda: agent.control_records,
        host=args.host,
        port=args.port,
    )
    result = None
    try:
        await agent.start(backend=backend)
        url = await cockpit.start()
        print(f"console: {url}", file=sys.stderr)
        if args.window:
            if not cockpit.open_window(url, pin=args.pin, extra_args=args.arg):
                print(f"could not open a window — open {url} in a browser instead", file=sys.stderr)
        elif args.pin:
            print("--pin only applies to --window (ignored)", file=sys.stderr)
        result = await agent.run(args.task)
        result_box["result"] = result
        # one beat so the console can fetch final state/events before shutdown
        await asyncio.sleep(0.3)
    except Exception as exc:
        return _fail(f"cockpit run failed: {exc}")
    finally:
        await cockpit.stop()
        await agent.stop()
        # the console window stays open for the operator — it is the handoff
        if launched is not None and not (
            result is not None and result.stop_reason == "needs_human"
        ):
            launched.stop()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        # Summarize, don't dump: one status line + why it stopped, then errors.
        if result.success:
            mark = "done"
        elif result.stop_reason == "stopped":
            mark = "stopped"
        else:
            mark = "FAILED"
        print(f"{mark}: {result.steps_taken} steps — stop: {result.stop_reason}")
        for line in (result.error or "").splitlines()[:5]:
            print(f"  {line}")
        if result.stop_reason == "needs_human":
            ch = result.challenge or {}
            print(
                f"needs a human: {ch.get('evidence', 'challenge page')} —"
                " close the browser when you're done with it"
            )
    if result.stop_reason == "needs_human":
        return 3  # distinct from 1 (failed): a human must take over
    if result.stop_reason == "stopped":
        return 0  # operator-initiated stop is a clean end, not a failure
    return 0 if result.success else 1


# ── recording commands ──────────────────────────────────────────────────


def _cmd_stop(args: argparse.Namespace) -> int:
    """Close a recording dir: derive boxes from what's on disk, finalize.

    The recovery path for a ``record`` process that died before finishing —
    boxes are derived data, so this never touches the frames.
    """
    from avion.recording import RecordingArtifact, rebuild_boxes

    try:
        artifact = RecordingArtifact.load(args.dir)
    except FileNotFoundError as e:
        return _fail(str(e))
    except (OSError, ValueError) as exc:
        return _fail(f"stop: {exc}")
    summary = rebuild_boxes(artifact, completed=True)
    print(
        f"stopped: {summary['frame_count']} frames \u00b7 "
        f"{summary['event_count']} events \u00b7 {summary['box_count']} boxes "
        f"-> {args.dir}"
    )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    """Render a recording into ONE self-contained HTML viewer (file:// safe)."""
    from avion.flow import build_flow, save_html
    from avion.flow.viewer import RecordingData
    from avion.recording import RecordingArtifact, rebuild_boxes

    try:
        artifact = RecordingArtifact.load(args.dir)
    except FileNotFoundError as e:
        return _fail(str(e))
    except (OSError, ValueError) as exc:
        return _fail(f"view: {exc}")
    if artifact.frames and not artifact.boxes_path.exists():
        # boxes.jsonl is derived — rebuild rather than render a blind player.
        rebuild_boxes(artifact, completed=False)
        artifact = RecordingArtifact.load(args.dir)
    payload = artifact.read_events()
    graph = build_flow(
        payload.get("events", []),
        session_name=payload.get("session", "") or str(artifact.manifest.get("id", "")),
    )
    recording = RecordingData.from_artifact(artifact)
    out = Path(args.out) if args.out else artifact.root / "viewer.html"
    save_html(graph, str(out), recording=recording)
    # Summarize, don't dump: one line, the numbers that matter.
    print(
        f"wrote {out} ({len(recording.frames)} frames \u00b7 "
        f"{len(graph.steps)} steps \u00b7 {recording.box_count} boxes"
        + (f" \u00b7 {recording.truncated} frames omitted" if recording.truncated else "")
        + ")"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Diff two recorded journey runs — step traces + checkpoint screenshots.

    Exit codes follow diff(1): 0 identical, 1 changed, 2 error — advisory
    today, gate-ready tomorrow.
    """
    from avion.recording.compare import compare_runs, render_summary

    try:
        cmp = compare_runs(
            args.old,
            args.new,
            pixel_tol=args.pixel_tol,
            changed_frac=args.changed_frac,
        )
    except FileNotFoundError as e:
        return _fail(str(e), 2)
    except OSError as exc:
        return _fail(f"compare: {exc}", 2)
    if args.json:
        print(json.dumps(cmp.to_dict(), indent=2))
    else:
        print(render_summary(cmp))
    return 1 if cmp.changed else 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Capability-gated export: mp4 when the encoder exists, a stated reason
    when it doesn't — never a traceback, never a silent no-op."""
    from avion.recording import export_mp4, export_summary

    if args.mp4 is None:
        report = export_summary(Path(args.dir))
        if not report.get("ok"):
            return _fail(str(report.get("error") or "export failed"))
        if args.json:
            print(json.dumps(report, indent=2))
            return 0
        mp4 = "mp4 ready" if report.get("mp4") else str(report.get("error", "mp4 unavailable"))
        print(
            f"{args.dir}: {report.get('frames', 0)} frames \u00b7 "
            f"{report.get('events', 0)} events \u00b7 {report.get('boxes', 0)} boxes "
            f"\u00b7 {mp4}"
        )
        return 0
    out = Path(args.mp4) if args.mp4 else None
    result = export_mp4(Path(args.dir), out, rebuild=bool(args.rebuild))
    if not result.get("ok"):
        # Exact capability message, verbatim (contract-tested) — no prefix,
        # no decoration: the reason IS the report.
        print(str(result.get("error") or "export failed"), file=sys.stderr)
        return 1
    print(f"wrote {result['out']} ({result['frames']} frames @ {result['fps']:g} fps)")
    return 0


async def _cmd_record(args: argparse.Namespace) -> int:
    """Drive verbs while sampling frames into a recording artifact."""
    from avion.backends.cdp import CdpBackend
    from avion.events.recorder import EventRecorder
    from avion.recording import RecordingSession, new_recording_id

    out = Path(args.out) if args.out else Path("recordings") / new_recording_id()
    try:
        session = RecordingSession(
            out,
            fps=args.fps,
            target=args.target,
            rect=args.rect,
            selector=args.selector,
            by=args.by,
        )
    except ValueError as e:
        return _fail(str(e))

    backend = CdpBackend(cdp_url=args.cdp)
    try:
        await backend.start()
    except Exception as e:
        print(f"avion: cannot reach Chromium at {args.cdp}: {e}", file=sys.stderr)
        print(_HINT, file=sys.stderr)
        return 2

    recorder = EventRecorder(session_name=f"record:{session.recording_id}")
    # Capture mode: the frame loop screenshots via the session, not via
    # _cmd_shot — hide any panel a previous --widget run left on the page.
    # It stays hidden (record verbs carry no widget), and the next
    # --widget push's render() unhides it.
    from avion.interact.widget import _HIDE_EXPR

    await _quiet_eval(backend, _HIDE_EXPR)
    summary: dict[str, Any] = {"ok": False, "error": "recording never began"}
    fatal: str = ""
    try:
        await session.begin(backend, recorder, url=args.url)
        print(
            f"avion record — target={args.target} @ {session.fps:g} fps "
            f"-> {session.artifact.root} (quit to stop)"
        )
        await _repl_loop(backend, recorder=recorder, session=session)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        fatal = str(e)
        print(f"avion: record failed: {e}", file=sys.stderr)
    finally:
        if session.artifact is not None:
            # Close the artifact even after a mid-run failure: the frames on
            # disk are real, and stop/view can still derive boxes from them.
            summary = session.finalize(recorder)
        await backend.stop()
        _persist_events(args.cdp, backend)
    if fatal:
        return _fail(fatal)
    if not summary.get("ok"):
        return _fail(str(summary.get("error") or "recording failed"))
    print(
        f"recorded {summary['frames_written']} frames "
        f"({summary.get('dropped_frames', 0)} dropped) \u00b7 "
        f"{summary['event_count']} events \u00b7 {summary['box_count']} boxes "
        f"-> {summary['path']}"
    )
    return 0


# ── parser / entry ──────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="avion", description="Drive a debuggable Chromium over CDP.")
    p.add_argument("--cdp", default=_DEFAULT_CDP, help="CDP websocket endpoint")
    p.add_argument(
        "--widget",
        action="store_true",
        help=(
            "show the live-state widget overlay in the page: match set with "
            "ordinals, hidden/clicked flags, recording badge (also AVION_WIDGET=1; "
            "never appears in shot captures)"
        ),
    )
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("open", help="navigate to a URL")
    sp.add_argument("url")

    sub.add_parser("snapshot", help="url, title and named a11y nodes")

    sp = sub.add_parser("click", help="click an element")
    sp.add_argument("selector")
    sp.add_argument(
        "--by", default="css", choices=["css", "text", "testid", "label", "role", "xpath"]
    )
    sp.add_argument(
        "--nth",
        type=int,
        default=None,
        help="click only the Nth match, 1-based (default: every rendered match)",
    )

    sp = sub.add_parser("fill", help="fill an input")
    sp.add_argument("selector")
    sp.add_argument("text")
    sp.add_argument(
        "--by", default="css", choices=["css", "text", "testid", "label", "role", "xpath"]
    )

    sp = sub.add_parser("wait", help="wait until page text appears")
    sp.add_argument("text")
    sp.add_argument("--timeout", type=float, default=10.0)

    sp = sub.add_parser("shot", help="save a PNG screenshot")
    sp.add_argument("path")

    sp = sub.add_parser("console", help="show captured console output")
    sp.add_argument("--errors", action="store_true", help="errors only")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("network", help="show captured network requests")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("repl", help="interactive session (same verbs)")
    sp.add_argument(
        "--record",
        metavar="FLOW_JSON",
        default=None,
        help="record successful verbs into a flow file avion run can complete",
    )

    sp = sub.add_parser(
        "record",
        help="record frames + events into a viewer-ready recording artifact",
        description=(
            "Samples 2-5 fps frames on its own thread while you drive verbs "
            "in a REPL (same verbs as `avion repl`). Quit to finalize; "
            "`avion view <dir>` renders the player, `avion stop <dir>` "
            "recovers a recording whose process died."
        ),
    )
    sp.add_argument("url", nargs="?", default=None, help="optional page to open first")
    sp.add_argument("--out", default=None, help="artifact dir (default: recordings/<id>)")
    sp.add_argument("--fps", type=float, default=3.0, help="frame rate, clamped to 2-5")
    sp.add_argument(
        "--target",
        default="full",
        choices=["full", "rect", "element"],
        help="capture target: full frame, --rect crop, or one element",
    )
    sp.add_argument("--rect", default=None, metavar="X,Y,W,H", help="crop rect (--target rect)")
    sp.add_argument("--selector", default=None, help="element selector (--target element)")
    sp.add_argument(
        "--by",
        default="css",
        choices=["css", "text", "testid", "label", "role", "xpath"],
        help="selector strategy for --target element",
    )

    sp = sub.add_parser("stop", help="finalize a recording dir (derive boxes, close manifest)")
    sp.add_argument("dir", help="recording artifact directory")

    sp = sub.add_parser("view", help="render a recording into one self-contained HTML viewer")
    sp.add_argument("dir", help="recording artifact directory")
    sp.add_argument("--out", default=None, help="output HTML (default: <dir>/viewer.html)")

    sp = sub.add_parser(
        "compare",
        help="diff two journey runs: step traces + screenshots (exit 0 same, 1 changed, 2 error)",
    )
    sp.add_argument("old", help="older run directory")
    sp.add_argument("new", help="newer run directory")
    sp.add_argument(
        "--pixel-tol",
        type=int,
        default=8,
        metavar="N",
        help="per-channel delta (0-255) ignored as noise (default 8)",
    )
    sp.add_argument(
        "--changed-frac",
        type=float,
        default=0.005,
        metavar="F",
        help="fraction of pixels that must differ to flag a shot (default 0.005)",
    )
    sp.add_argument("--json", action="store_true", help="print the full comparison as JSON")

    sp = sub.add_parser(
        "export",
        help="export a recording (mp4 is capability-gated: needs imageio-ffmpeg)",
    )
    sp.add_argument("dir", help="recording artifact directory")
    sp.add_argument(
        "--mp4",
        nargs="?",
        const="",
        default=None,
        metavar="OUT",
        help="encode to mp4 (default <dir>/export.mp4); without it: a capability report",
    )
    sp.add_argument("--rebuild", action="store_true", help="re-derive boxes before encoding")
    sp.add_argument("--json", action="store_true", help="print the capability report as JSON")

    sp = sub.add_parser(
        "journeys",
        help="run metadata-defined journeys from a flows.toml registry "
        "(remaining args pass through: --flows/--flow/--list/--headed/--strict-errors/--record)",
    )
    sp.add_argument("rest", nargs=argparse.REMAINDER)

    sp = sub.add_parser("launch", help="start a persistent-profile browser")
    sp.add_argument("--profile", default="default", help="named profile (logins persist in it)")
    sp.add_argument("--headless", action="store_true", help="run without a visible window")
    sp.add_argument(
        "--no-wait",
        action="store_true",
        help="detach: leave it running and print its endpoint",
    )
    sp.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="CHROMIUM_ARG",
        help="extra chromium arg, repeatable (use --arg=--no-sandbox for dashed values)",
    )

    sp = sub.add_parser(
        "run",
        help="complete a recorded flow (an EventRecorder save file)",
        description=(
            "Owns a browser with --profile; otherwise attaches to the global "
            "--cdp flag (before the subcommand) or AVION_CDP_URL."
        ),
    )
    sp.add_argument("flow", help="flow JSON saved by EventRecorder.save()")
    sp.add_argument("--profile", default=None, help="launch and own this profile's browser")
    sp.add_argument("--base-url", default="", help="base URL for relative navigations")
    sp.add_argument(
        "--headed",
        action="store_true",
        help="show the window when launching (default: headless)",
    )
    sp.add_argument("--dry-run", action="store_true", help="resolve every locator, touch nothing")
    sp.add_argument("--json", action="store_true", help="print the full report as JSON")
    sp.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="CHROMIUM_ARG",
        help="extra chromium arg when launching, repeatable (use --arg=--no-sandbox)",
    )

    sp = sub.add_parser(
        "agent",
        help="run the agent loop with our own model (computer use)",
        description=(
            "Model: --soul (local .soul checkpoint, our engine, no network), "
            "--http (a running inference server), or the AVION_SOUL env var. "
            "Browser: --profile owns a launch; otherwise the global --cdp "
            "flag (before the subcommand) or AVION_CDP_URL attaches."
        ),
    )
    sp.add_argument("task", help="what the agent should do, in words")
    sp.add_argument("--soul", default=None, help="local .soul checkpoint for our own engine")
    sp.add_argument("--http", default=None, help="base URL of a running inference server")
    sp.add_argument(
        "--api-key",
        default=None,
        help=(
            "API key for --http: switches it to the hosted chat-completions "
            "wire shape (Authorization: Bearer). Prefer the AVION_API_KEY "
            "env so the key stays out of shell history and process lists."
        ),
    )
    sp.add_argument(
        "--model",
        default=None,
        help="model id for hosted chat-completions providers that require one",
    )
    sp.add_argument("--profile", default=None, help="launch and own this profile's browser")
    sp.add_argument("--max-steps", type=int, default=50, help="step cap (AgentConfig default: 50)")
    sp.add_argument(
        "--headed", action="store_true", help="show the window when launching (default: headless)"
    )
    sp.add_argument("--json", action="store_true", help="print the full trajectory as JSON")
    sp.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="CHROMIUM_ARG",
        help="extra chromium arg when launching, repeatable (use --arg=--no-sandbox)",
    )

    sp = sub.add_parser(
        "cockpit",
        help="live agent console — four-pane web window to direct a running agent",
        description=(
            "Serves the console (log / work / message / terminal) and streams a "
            "running agent loop: send pause/resume/stop, instructions, messages "
            "and params (set_params) while it works; commands apply at step "
            "boundaries. Model: --soul (local .soul checkpoint), --http (a running "
            "inference server), or the AVION_SOUL env var. Browser: --profile owns "
            "a launch; otherwise the global --cdp flag (before the subcommand) or "
            "AVION_CDP_URL attaches. --window opens the console as its own browser "
            "window; --pin keeps it always on top (X11, needs wmctrl)."
        ),
    )
    sp.add_argument("task", nargs="?", default="describe what you see on the current page")
    sp.add_argument("--soul", default=None, help="local .soul checkpoint for our own engine")
    sp.add_argument("--http", default=None, help="base URL of a running inference server")
    sp.add_argument(
        "--api-key",
        default=None,
        help=(
            "API key for --http: switches it to the hosted chat-completions "
            "wire shape (Authorization: Bearer). Prefer the AVION_API_KEY "
            "env so the key stays out of shell history and process lists."
        ),
    )
    sp.add_argument(
        "--model",
        default=None,
        help="model id for hosted chat-completions providers that require one",
    )
    sp.add_argument("--profile", default=None, help="launch and own this profile's browser")
    sp.add_argument("--max-steps", type=int, default=50, help="step cap (AgentConfig default: 50)")
    sp.add_argument(
        "--headed", action="store_true", help="show the window when launching (default: headless)"
    )
    sp.add_argument(
        "--port", type=int, default=0, help="console port (0 = ephemeral, printed on start)"
    )
    sp.add_argument("--host", default="127.0.0.1", help="console bind address")
    sp.add_argument(
        "--window",
        action="store_true",
        help="open the console as its own browser window (not a tab)",
    )
    sp.add_argument(
        "--pin",
        action="store_true",
        help="keep the console window always on top (X11, needs wmctrl; with --window)",
    )
    sp.add_argument("--json", action="store_true", help="print the final trajectory as JSON")
    sp.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="CHROMIUM_ARG",
        help="extra chromium arg when launching, repeatable (use --arg=--no-sandbox)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    # ``journeys`` passes its remaining args through untouched (its own
    # --flows/--flow/... parser lives in avion.journeys). Intercept before
    # the main parse: argparse treats options after a positional REMAINDER
    # as unrecognized once any known flag precedes the subcommand.
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "journeys":
        from avion.journeys import journeys_main

        return journeys_main(argv[1:])
    args = build_parser().parse_args(argv)
    if not args.cmd:
        build_parser().print_help()
        return 0
    if args.cmd == "journeys":
        from avion.journeys import journeys_main

        return journeys_main(args.rest)
    if args.cmd == "repl":
        return asyncio.run(
            _cmd_repl(args.cdp, record_path=args.record, widget_enabled=_widget_enabled(args))
        )
    if args.cmd == "record":
        return asyncio.run(_cmd_record(args))
    if args.cmd == "stop":
        return _cmd_stop(args)
    if args.cmd == "view":
        return _cmd_view(args)
    if args.cmd == "compare":
        return _cmd_compare(args)
    if args.cmd == "export":
        return _cmd_export(args)
    if args.cmd == "launch":
        return _cmd_launch(args)
    if args.cmd == "run":
        return asyncio.run(_cmd_run(args))
    if args.cmd == "agent":
        return asyncio.run(_cmd_agent(args))
    if args.cmd == "cockpit":
        return asyncio.run(_cmd_cockpit(args))

    async def run(b) -> int:
        # One-shot commands share the overlay when enabled: the bridge is
        # created here (per session), pushes happen inside the _cmd_* verbs
        # so the one-shot and repl paths cannot drift apart.
        w = _widget_bridge(b, _widget_enabled(args))
        if args.cmd == "open":
            return await _cmd_open(b, args.url, widget=w)
        if args.cmd == "snapshot":
            return await _cmd_snapshot(b)
        if args.cmd == "click":
            code, _hits = await _cmd_click(b, args.selector, args.by, nth=args.nth, widget=w)
            return code
        if args.cmd == "fill":
            return await _cmd_fill(b, args.selector, args.text, args.by, widget=w)
        if args.cmd == "wait":
            return await _cmd_wait(b, args.text, args.timeout, widget=w)
        if args.cmd == "shot":
            return await _cmd_shot(b, args.path, widget=w)
        if args.cmd == "console":
            history = _load_events(args.cdp)["console"]
            return await _cmd_console(b, args.errors, args.json, history=history)
        if args.cmd == "network":
            history = _load_events(args.cdp)["network"]
            return await _cmd_network(b, args.json, history=history)
        return _fail(f"unknown command {args.cmd}")

    return asyncio.run(_session(args.cdp, run, cmd=args.cmd))


if __name__ == "__main__":
    raise SystemExit(main())
