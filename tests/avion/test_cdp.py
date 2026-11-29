"""CDP backend + CLI tests — real Chromium over the DevTools protocol.

Degrades explicitly: skips with a stated reason when Chromium or
websockets is unavailable (never a silent pass, never a crash).
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from avion.core.element import ElementLocator


def _find_chromium() -> str | None:
    env = os.environ.get("AVION_CHROMIUM")
    if env and Path(env).exists():
        return env
    cache = Path.home() / ".cache" / "ms-playwright"
    if cache.is_dir():
        for pattern in (
            "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
            "chromium-*/chrome-linux/chrome",
        ):
            hits = sorted(cache.glob(pattern))
            if hits:
                return str(hits[-1])
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        from shutil import which

        found = which(name)
        if found:
            return found
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


HAS_WEBSOCKETS = importlib.util.find_spec("websockets") is not None


@pytest.fixture(scope="module")
def chromium_ws(request):
    """Launch a debuggable headless Chromium; yield its CDP endpoint."""
    if not HAS_WEBSOCKETS:
        pytest.skip("websockets not installed — CDP unavailable (pip install websockets)")
    binary = _find_chromium()
    if binary is None:
        pytest.skip("no Chromium binary found (AVION_CHROMIUM or ms-playwright cache)")
    port = _free_port()
    user_dir = tempfile.mkdtemp(prefix="avion-cdp-test-")
    args = [binary]
    if "headless-shell" not in binary:
        args += ["--headless=new"]
    args += [
        f"--remote-debugging-port={port}",
        f"--user-data-dir={user_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-sandbox",  # unprivileged userns is AppArmor-blocked here
        "--password-store=basic",  # keyring DBus lookups stall Page.navigate
        "--disable-gpu",
        "about:blank",
    ]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(base + "/json/version", timeout=1) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.2)
    if not ready:
        proc.terminate()
        pytest.skip(f"Chromium did not expose /json/version on :{port}")
    yield f"ws://127.0.0.1:{port}"
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


PAGE = """<!doctype html>
<html><head><title>Avion CDP Fixture</title></head>
<body>
  <h1>Hello Journey</h1>
  <button id="go" onclick="console.error('go-err'); window.__clicked = true">Go</button>
  <input name="q" />
  <input type="checkbox" id="agree" onchange="window.__checked = this.checked" />
  <select id="pick" onchange="window.__picked = this.value">
    <option value="a">a</option>
    <option value="b">b</option>
  </select>
</body></html>
"""


@pytest.fixture(scope="module")
def http_url():
    """Serve PAGE on a local port; yield the base URL."""
    root = tempfile.mkdtemp(prefix="avion-http-")
    (Path(root) / "index.html").write_text(PAGE)
    handler = lambda *a, **kw: SimpleHTTPRequestHandler(  # noqa: E731
        *a, directory=root, **kw
    )
    server = ThreadingHTTPServer(("127.0.0.1", _free_port()), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html"
    server.shutdown()


@pytest.fixture(autouse=True)
def _isolated_cli_state(tmp_path, monkeypatch):
    """Keep the CLI capture store out of the shared $TMPDIR."""
    monkeypatch.setenv("AVION_STATE_DIR", str(tmp_path))


def _backend(chromium_ws):
    from avion.backends.cdp import CdpBackend

    return CdpBackend(cdp_url=chromium_ws)


async def _poll(fn, timeout=5.0):
    """Poll ``fn`` until truthy. Yields to the loop so the CDP reader can run."""
    import asyncio

    deadline = time.time() + timeout
    while time.time() < deadline:
        value = fn()
        if value:
            return value
        await asyncio.sleep(0.05)
    return fn()


# ── backend ─────────────────────────────────────────────────────────────


async def test_navigate_evaluate_title(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        assert await b.wait_for_text("Hello Journey", timeout=5)
        assert (await b.get_title()) == "Avion CDP Fixture"
        assert await b.evaluate("1 + 1") == 2
    finally:
        await b.stop()


async def test_console_capture_and_errors_filter(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        await b.evaluate("console.error('boom-err'); console.log('info-line')")
        entries = await _poll(
            lambda: b.console_entries() if len(b.console_entries()) >= 2 else None
        )
        assert entries, "no console entries captured"
        texts = [e["text"] for e in entries]
        assert any("boom-err" in t for t in texts), texts
        errors = b.console_entries(errors_only=True)
        assert all(e["level"] in ("error", "assert") for e in errors)
        assert any("boom-err" in e["text"] for e in errors), errors
        b.clear_events()
        assert b.console_entries() == []
    finally:
        await b.stop()


async def test_exception_captured_as_console_error(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        # evaluate-time throw: raises, and is recorded for console --errors
        with pytest.raises(RuntimeError, match="kaboom"):
            await b.evaluate("(function(){ throw new Error('kaboom'); })()")
        entries = await _poll(
            lambda: [
                e for e in b.console_entries() if "kaboom" in e["text"] and e["level"] == "error"
            ]
        )
        assert entries, b.console_entries()
        # async throw: arrives via Runtime.exceptionThrown (no evaluate involved)
        await b.evaluate("setTimeout(() => { throw new Error('later-boom'); }, 0)")
        entries = await _poll(lambda: [e for e in b.console_entries() if "later-boom" in e["text"]])
        assert entries, b.console_entries()
        assert all(e["level"] in ("error", "assert") for e in entries)
    finally:
        await b.stop()


async def test_wait_for_text_times_out(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        assert await b.wait_for_text("Hello Journey", timeout=2) is True
        assert await b.wait_for_text("no-such-string", timeout=0.4) is False
    finally:
        await b.stop()


async def test_network_capture(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        entries = await _poll(
            lambda: [e for e in b.network_entries() if "index.html" in e.get("url", "")]
        )
        assert entries, b.network_entries()
        assert entries[0]["status"] == 200
    finally:
        await b.stop()


async def test_click_and_fill_over_cdp(chromium_ws, http_url):
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        # navigate returns on commit — the target may not be parsed yet
        button = await b.wait_for(ElementLocator.css("#go"), timeout=5)
        await b.click(button)
        assert await b.evaluate("window.__clicked === true")
        field = await b.find_element(ElementLocator.css("input[name=q]"))
        assert field is not None
        await b.fill(field, "typed-value")
        assert await b.evaluate("document.querySelector('input[name=q]').value") == "typed-value"
    finally:
        await b.stop()


async def test_check_uncheck_select_over_cdp(chromium_ws, http_url):
    """The JS these build once silently failed — evaluate now surfaces it."""
    b = _backend(chromium_ws)
    await b.start()
    try:
        await b.navigate(http_url)
        box = await b.wait_for(ElementLocator.css("#agree"), timeout=5)
        await b.check(box)
        assert await b.evaluate("document.querySelector('#agree').checked") is True
        await b.uncheck(box)
        assert await b.evaluate("document.querySelector('#agree').checked") is False

        pick = await b.wait_for(ElementLocator.css("#pick"), timeout=5)
        await b.select_option(pick, "b")
        assert await b.evaluate("document.querySelector('#pick').value") == "b"
    finally:
        await b.stop()


def test_missing_websockets_gives_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "websockets", None)
    from avion.backends.cdp import _websockets

    with pytest.raises(ImportError) as exc:
        _websockets()
    assert "pip install websockets" in str(exc.value)


# ── CLI ─────────────────────────────────────────────────────────────────


def test_cli_help_and_no_args(capsys):
    from avion.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "snapshot" in out and "console" in out


def test_cli_connect_failure_is_actionable(capsys):
    from avion.cli import main

    code = main(["--cdp", "ws://127.0.0.1:1", "open", "http://example.invalid"])
    assert code == 2
    err = capsys.readouterr().err
    assert "remote-debugging-port" in err


def test_cli_journey_one_shots(chromium_ws, http_url, capsys):
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "wait", "Hello Journey", "--timeout", "5"]) == 0
    assert main(["--cdp", chromium_ws, "click", "#go"]) == 0
    assert main(["--cdp", chromium_ws, "snapshot"]) == 0
    out = capsys.readouterr().out
    assert "Avion CDP Fixture" in out
    assert main(["--cdp", chromium_ws, "click", "#does-not-exist"]) == 1
    err = capsys.readouterr().err
    assert "not found" in err
    assert main(["--cdp", chromium_ws, "wait", "nope-text", "--timeout", "0.3"]) == 1


def test_cli_click_state_persists_across_invocations(chromium_ws, http_url, capsys):
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Go"]) == 0
    capsys.readouterr()
    # separate session, same browser: the click stuck
    from avion.backends.cdp import CdpBackend

    async def check():
        b = CdpBackend(cdp_url=chromium_ws)
        await b.start()
        try:
            return await b.evaluate("window.__clicked === true")
        finally:
            await b.stop()

    import asyncio

    assert asyncio.run(check()) is True


def test_cli_click_logs_resolved_element(chromium_ws, http_url, capsys):
    """click reports the element the resolution site hit — tag#id, content, rect."""
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "#go"]) == 0
    out = capsys.readouterr().out
    assert "clicked css: #go → button#go 'Go' @" in out
    assert " (match" not in out  # unique css match: no ordinal noise


def test_cli_fill_logs_resolved_element(chromium_ws, http_url, capsys):
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "fill", "input[name=q]", "hello"]) == 0
    out = capsys.readouterr().out
    assert "filled css: input[name=q] → input @" in out


def test_cli_text_click_logs_match_ordinal(chromium_ws, tmp_path, capsys):
    """Two elements match the text: the log says WHICH one was hit (1 of 2)."""
    from avion.cli import main

    page = tmp_path / "ambig.html"
    page.write_text(
        "<!doctype html><title>Ambig</title><body>"
        "<button id='a'>Go</button><button id='b'>Go</button></body>"
    )
    assert main(["--cdp", chromium_ws, "open", page.as_uri()]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Go"]) == 0
    out = capsys.readouterr().out
    assert "clicked text: Go → button#a 'Go' @" in out
    assert "(match 1/2)" in out


def _eval_js(chromium_ws, expr):
    """Fresh-session evaluate — the state check after a CLI invocation."""
    import asyncio

    from avion.backends.cdp import CdpBackend

    async def run():
        b = CdpBackend(cdp_url=chromium_ws)
        await b.start()
        try:
            return await b.evaluate(expr)
        finally:
            await b.stop()

    return asyncio.run(run())


def test_cli_click_multi_matches_clicks_all_rendered(chromium_ws, tmp_path, capsys):
    """Identify the whole match set first, then click every rendered match.

    Hidden ones are skipped with a stderr report; click lines carry the
    ORIGINAL set ordinals in execution (backward) order.
    """
    from avion.cli import main

    page = tmp_path / "multi.html"
    page.write_text(
        "<!doctype html><title>Multi</title><body>"
        "<button id='a' onclick='window.__a=(window.__a||0)+1'>Go</button>"
        "<button id='b' onclick='window.__b=(window.__b||0)+1'>Go</button>"
        "<button id='c' style='display:none' onclick='window.__c=(window.__c||0)+1'>Go</button>"
        "</body>"
    )
    assert main(["--cdp", chromium_ws, "open", page.as_uri()]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Go"]) == 0
    out = capsys.readouterr()
    # identify first: the whole set with ordinals, hidden marked
    assert "3 matches for text: Go:" in out.out
    assert "button#a 'Go'" in out.out and "(match 1/3)" in out.out
    assert "button#c 'Go'" in out.out and "(hidden)" in out.out
    # hidden skipped with a report
    assert "skipping hidden match 3/3" in out.err
    # click lines: original set ordinals, backward execution order
    lines = [ln for ln in out.out.splitlines() if ln.startswith("clicked text:")]
    assert len(lines) == 2
    assert "button#b" in lines[0] and "(match 2/3)" in lines[0]
    assert "button#a" in lines[1] and "(match 1/3)" in lines[1]
    # side effects: a and b clicked exactly once, hidden c untouched
    assert _eval_js(chromium_ws, "[window.__a||0, window.__b||0, window.__c||0]") == [1, 1, 0]


def test_cli_click_nth_picks_one_match(chromium_ws, tmp_path, capsys):
    """--nth N picks one match from the identified set (1-based)."""
    from avion.cli import main

    page = tmp_path / "nth.html"
    page.write_text(
        "<!doctype html><title>Nth</title><body>"
        "<button id='a' onclick='window.__a=(window.__a||0)+1'>Go</button>"
        "<button id='b' onclick='window.__b=(window.__b||0)+1'>Go</button>"
        "</body>"
    )
    assert main(["--cdp", chromium_ws, "open", page.as_uri()]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Go", "--nth", "2"]) == 0
    out = capsys.readouterr()
    assert "2 matches for text: Go:" in out.out  # the set is still identified
    lines = [ln for ln in out.out.splitlines() if ln.startswith("clicked text:")]
    assert len(lines) == 1
    assert "button#b" in lines[0] and "(match 2/2)" in lines[0]
    assert _eval_js(chromium_ws, "[window.__a||0, window.__b||0]") == [0, 1]


def test_cli_click_all_hidden_falls_back_to_first(chromium_ws, tmp_path, capsys):
    """Nothing rendered: fall back to the first match (pre-multi behaviour)
    and say so — a silent zero-click would read as success."""
    from avion.cli import main

    page = tmp_path / "hidden.html"
    page.write_text(
        "<!doctype html><title>Hidden</title><body>"
        "<button id='a' style='display:none' onclick='window.__a=(window.__a||0)+1'>Go</button>"
        "<button id='b' style='display:none' onclick='window.__b=(window.__b||0)+1'>Go</button>"
        "</body>"
    )
    assert main(["--cdp", chromium_ws, "open", page.as_uri()]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Go"]) == 0
    out = capsys.readouterr()
    assert "all 2 matches are hidden" in out.err
    assert "clicking the first match anyway" in out.err
    lines = [ln for ln in out.out.splitlines() if ln.startswith("clicked text:")]
    assert len(lines) == 1 and "button#a" in lines[0]
    # JS click() fires on display:none — the first match took the hit
    assert _eval_js(chromium_ws, "[window.__a||0, window.__b||0]") == [1, 0]


def test_cli_miss_prints_near_miss_report(chromium_ws, tmp_path, capsys):
    """Not-found explains WHY: candidates containing the text + rejection reasons."""
    from avion.cli import main

    page = tmp_path / "near.html"
    page.write_text(
        "<!doctype html><title>Near</title><body>"
        "<div id='a'>Dismiss <div id='b'>Dismiss b <div id='c'>c</div></div></div>"
        "<div id='d'>Dismiss here <span id='e'>e</span></div></body>"
    )
    assert main(["--cdp", chromium_ws, "open", page.as_uri()]) == 0
    assert main(["--cdp", chromium_ws, "click", "--by", "text", "Dismiss"]) == 1
    err = capsys.readouterr().err
    assert "element not found (text): Dismiss" in err
    assert "near-miss:" in err
    # every element containing the needle is a non-leaf — all three listed
    assert "3 candidate(s), none matched" in err
    assert "<div#a>" in err and "<div#b>" in err and "<div#d>" in err
    assert "has child elements (not a leaf)" in err


def test_cli_role_strategy_reports_unsupported(chromium_ws, http_url, capsys):
    """A strategy the backend cannot resolve says so instead of a bare miss."""
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    assert main(["--cdp", chromium_ws, "click", "--by", "role", "button"]) == 1
    err = capsys.readouterr().err
    assert "element not found (role): button" in err
    assert "unsupported by this backend" in err


def test_cli_module_invocation():
    """python -m avion --help works as a subprocess (packaging check)."""
    src = str(Path(__file__).resolve().parents[2] / "packages" / "avion" / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "avion", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": src},
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "snapshot" in proc.stdout


def test_cli_console_and_network_survive_separate_invocations(chromium_ws, http_url, capsys):
    """Each CLI run is a new process — history must outlive the session."""
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    assert main(["--cdp", chromium_ws, "click", "#go"]) == 0
    capsys.readouterr()
    # a *later* process still sees what the earlier sessions captured
    assert main(["--cdp", chromium_ws, "console", "--errors"]) == 0
    assert "go-err" in capsys.readouterr().out
    assert main(["--cdp", chromium_ws, "network", "--json"]) == 0
    assert "index.html" in capsys.readouterr().out
    # `open` starts a fresh capture: repeated opens do not pile up history.
    # (Network has no replay, so it shows the reset exactly.)
    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    capsys.readouterr()
    assert main(["--cdp", chromium_ws, "network", "--json"]) == 0
    out = capsys.readouterr().out
    assert out.count("index.html") == 1, out
    # the reload replaced the document, so the old error is gone from both
    # Chrome's buffer and the journey's capture — a genuinely fresh start
    assert main(["--cdp", chromium_ws, "console", "--errors"]) == 0
    assert "go-err" not in capsys.readouterr().out


def test_cli_repeated_reads_do_not_grow_history(chromium_ws, http_url, capsys):
    """Chrome replays its console buffer to every attach — reads must not
    re-append it, or history grows by one copy per invocation."""
    from avion.cli import main

    assert main(["--cdp", chromium_ws, "open", http_url]) == 0
    assert main(["--cdp", chromium_ws, "click", "#go"]) == 0
    counts = []
    for _ in range(4):
        capsys.readouterr()
        assert main(["--cdp", chromium_ws, "console", "--errors"]) == 0
        counts.append(capsys.readouterr().out.count("go-err"))
    assert counts == [1, 1, 1, 1], counts
