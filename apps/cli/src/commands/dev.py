"""
Dev commands - Development server, health checks, and API status.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

try:  # developer tooling ships with the repository, not the wheel
    from devtools.tree import web_tree_id
except ImportError:  # pragma: no cover - wheel install

    def web_tree_id(root=None):  # type: ignore[misc]
        """No devtools: the dev server is unstamped (``grab-port.sh`` refuses)."""
        return "no-devtools"


from utils.formatting import format_time

from domain.infrastructure._internal.pugqeep.singleton import get_engine
from domain.logging import get_global
from domain.shared import find_server_python

log = get_global()

# Component loggers — each gets its own dock in output
api_log = log.child("api")
web_log = log.child("web")
mobile_log = log.child("mobile")


_LOG_BUF = 500  # max lines kept per panel


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _PinnedStream:
    """Stream wrapper that keeps a :class:`StatusBlock` pinned to the bottom.

    A status block redraws by moving the cursor up N rows — correct only while
    nothing else writes in between. Child-process output (the Vite config
    warnings) and log records do exactly that, so the redraw cleared the wrong
    rows and left a second copy of the block behind. Erasing the block around
    every foreign write turns it into a pinned region: foreign text appears
    above it, the block stays at the bottom, exactly one copy.

    Only ``write`` is intercepted — everything else forwards to the real
    stream (``isatty`` so callers still see a TTY, ``fileno`` for subprocesses).
    """

    def __init__(self, stream, block):
        self._stream = stream
        self._block = block
        self._busy = False

    def write(self, text):
        if self._busy or not text:
            return self._stream.write(text)
        self._busy = True
        try:
            self._block.erase()
            self._stream.write(text)
            self._block.draw()
        finally:
            self._busy = False

    def flush(self):
        try:
            self._stream.flush()
        except (OSError, ValueError):
            pass

    def isatty(self):
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def fileno(self):
        return self._stream.fileno()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class StatusBlock:
    """A status block that redraws in place — it never scrolls, and never duplicates.

    Status lines go straight to the logger's stream, not through ``log.info``.
    That indirection was the first bug: the human formatter emits *two* physical
    lines per record whenever a logger name is present (the message, then a
    dim ``slo`` meta line), while this block counted one line per update — so
    each redraw cleared half of itself and the rest scrolled down, reprinting
    the whole block on every poll ("looping down" in ``sloughgpt dev``).

    The second bug was interleaving: anything written between two redraws (a
    Vite warning, an engine log line) left the cursor below the block, so the
    next redraw cleared the wrong rows and a copy stayed on screen. The logger's
    stream is therefore wrapped in :class:`_PinnedStream` for the block's
    lifetime: foreign writes erase the block, print, and redraw it underneath.

    TTY: redraw over the previous block (no timestamps, no log levels — a
    status block is not a log record). Unchanged content writes nothing.
    Non-TTY: print once, then stay quiet.
    """

    def __init__(self, logger):
        self._log = logger
        self._lines: list[str] = []
        self._rendered = 0
        self._raw = getattr(logger, "_stream", None)
        self._is_tty = bool(
            self._raw is not None and hasattr(self._raw, "isatty") and self._raw.isatty()
        )
        self._printed = False
        self._pin = None
        self._detached = False
        if self._is_tty:
            self._pin = _PinnedStream(self._raw, self)
            try:
                logger._stream = self._pin
            except AttributeError:  # a logger without a mutable stream
                self._pin = None

    def detach(self) -> None:
        """Release the pin — usually when a full-screen TUI takes the terminal.

        After this the block stops drawing entirely: the dashboard renders the
        same state, and a redraw from the poll thread would paint over its frame.
        """
        self._detached = True
        if self._pin is None:
            return
        try:
            if getattr(self._log, "_stream", None) is self._pin:
                self._log._stream = self._raw
        except AttributeError:
            pass
        self._pin = None

    @staticmethod
    def _fit(text: str, width: int) -> str:
        """Truncate on visible width so a long line never wraps into an extra
        physical row the cursor arithmetic does not know about."""
        if len(_ANSI_RE.sub("", text)) <= width:
            return text
        out: list[str] = []
        seen = 0
        i = 0
        while i < len(text) and seen < width:
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
            out.append(text[i])
            seen += 1
            i += 1
        return "".join(out) + "\033[0m"

    def _raw_write(self, text: str) -> None:
        """Write to the real stream. Callers own the logger lock."""
        try:
            self._raw.write(text)
            self._raw.flush()
        except (OSError, ValueError):
            pass

    def erase(self) -> None:
        """Clear the rendered rows and leave the cursor at the top of them."""
        if not self._rendered:
            return
        chunks = [f"\033[{self._rendered}A"]
        chunks.extend("\033[2K\n" for _ in range(self._rendered))
        chunks.append(f"\033[{self._rendered}A")
        self._raw_write("".join(chunks))
        self._rendered = 0

    def draw(self) -> None:
        """Draw the block at the cursor and remember how many rows it occupies."""
        width = max(20, shutil.get_terminal_size().columns - 1)
        body = [self._fit(line, width) for line in self._lines]
        if not body:
            return
        self._raw_write("".join(line + "\n" for line in body))
        self._rendered = len(body)

    def update(self, *lines: str) -> None:
        """Redraw the block. No-op when the content did not change."""
        if self._detached:
            return
        new = tuple(lines)
        if new == tuple(self._lines):
            return
        self._lines = list(new)
        if self._raw is None:
            return

        if not self._is_tty:
            if not self._printed:
                self._raw_write("\n".join(new) + "\n")
                self._printed = True
            return

        lock = getattr(self._log, "_lock", None)
        if lock is None:
            self.erase()
            self.draw()
            return
        with lock:
            self.erase()
            self.draw()


def _kill_port(port: int):
    """Kill process running on port."""
    import shlex

    result = subprocess.run(
        shlex.split(f"lsof -ti:{port}"),
        capture_output=True,
        text=True,
    )
    for pid in result.stdout.strip().split():
        if pid.isdigit():
            subprocess.run(["kill", "-9", pid], capture_output=True)


def _check_port(port: int) -> bool:
    """Check if a port is responding."""
    try:
        import urllib.request

        urllib.request.urlopen(f"http://localhost:{port}/", timeout=1)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _is_eaddrinuse(lines: deque) -> bool:
    """Check if output contains EADDRINUSE error."""
    for line in lines:
        if "EADDRINUSE" in line or "address already in use" in line.lower():
            return True
    return False


def _handle_eaddrinuse(port: int, service: str = "web"):
    """Display helpful EADDRINUSE error with remediation steps."""
    log.blank()
    log.key_value(service, f"port {port} in use")

    # Find what's using the port
    import shlex

    try:
        result = subprocess.run(
            shlex.split(f"lsof -ti:{port}"),
            capture_output=True,
            text=True,
            timeout=3,
        )
        pids = [pid for pid in result.stdout.strip().split() if pid.isdigit()]
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pids = []  # lsof missing or hung — skip pid listing, keep the hint

    if pids:
        for pid in pids:
            try:
                with open(f"/proc/{pid}/comm") as f:
                    proc_name = f.read().strip()
            except (FileNotFoundError, PermissionError):
                proc_name = "unknown"
            log.key_value("pid", f"{pid} ({proc_name})")
        log.blank()

    log.command(f"lsof -ti:{port} | xargs kill -9", "kill")
    if service == "api":
        log.command(f"slo dev --port {port + 1}", "or use another port")
    else:
        log.command("PORT=3001 slo dev --web-port 3001", "or use another port")


def _extract_error_lines(lines: deque, max_lines: int = 40) -> list[str]:
    """Extract the most useful error lines from captured output.

    Shows the actual error instead of shutdown noise. Priority:
    1. Lines with CRITICAL/ERROR/exception/traceback/failed keywords
    2. Lines showing startup phase progress
    3. Lines showing lifecycle transitions
    4. Last N lines as fallback
    """
    all_lines = list(lines)
    if not all_lines:
        return ["(no output captured)"]

    # Noise to suppress — shutdown hook completions, uvicorn boilerplate
    noise_re = re.compile(
        r"(Shutdown hook .* completed in|Application shutdown complete|"
        r"Finished server process|Waiting for application (startup|shutdown)|"
        r"Application startup complete|Uvicorn running on)",
    )

    # Phase 1: Find actual errors and critical messages, plus traceback context.
    # Tracebacks have the shape:
    #   Traceback (most recent call last):
    #     File "path", line N, in func
    #       code
    #     ErrorType: message
    # The File/code lines don't match error keywords, so we track traceback
    # blocks and include them whole.
    error_keywords = re.compile(
        r"(CRITICAL|ERROR|exception|traceback|failed|error|crashed|timed out|refused|exit code|ModuleNotFoundError|ImportError)",
        re.IGNORECASE,
    )
    traceback_header = re.compile(r"^\s*Traceback \(most recent call last\):")
    traceback_file_line = re.compile(r"^\s*File \".*\", line \d+")
    traceback_indented = re.compile(r"^\s{2,}\S")  # 2+ spaces then non-space

    error_lines = []
    in_traceback = False
    for l in all_lines:
        if error_keywords.search(l):
            error_lines.append(l)
            # If this line looks like it starts a new traceback block,
            # capture the context that follows.
            if traceback_header.search(l):
                in_traceback = True
        elif in_traceback:
            if traceback_file_line.search(l) or traceback_indented.search(l):
                error_lines.append(l)
            else:
                in_traceback = False

    # Phase 2: Find startup phase progress lines
    phase_keywords = re.compile(
        r"(Phase \d|lifecycle|startup|registering_routers|model_load|ready|preparing|Starting SloughGPT)",
        re.IGNORECASE,
    )
    phase_lines = [l for l in all_lines if phase_keywords.search(l) and not noise_re.search(l)]

    # Deduplicate while preserving order
    seen = set()
    result = []
    for l in error_lines + phase_lines:
        if l not in seen:
            seen.add(l)
            result.append(l)

    if result:
        return result[-max_lines:]

    # Fallback: last N non-noise lines
    useful = [l for l in all_lines if not noise_re.search(l)]
    return useful[-max_lines:] if useful else all_lines[-max_lines:]


# Seconds the CLI waits for ``GET /health`` to start answering.
#
# ``/health`` cannot respond before the FastAPI lifespan yields (main.py), and
# the lifespan blocks on Stage READY, whose ``model_ready`` hook polls for up to
# 120s under a 130s hook timeout (server infrastructure/startup.py). Real boots
# also spend ~40s in Stage CRITICAL before READY even begins, so the worst case
# is roughly 155s. Anything below that kills a healthy server mid-model-load
# and reports a bogus "error".
API_STARTUP_TIMEOUT = 180

# Log markers that report startup progress (``slo.startup`` logger output).
_PHASE_PREFIXES = ("Phase", "Stage", "Startup complete")


def _latest_startup_phase(lines) -> str:
    """Most recent ``startup Phase``/``startup Stage`` marker, status-line sized.

    A server that has not bound its socket has no HTTP endpoint to poll, so
    its stdout is the only progress signal while the CLI waits. Returns an
    empty string when the log carries no marker yet.
    """
    for line in reversed(lines):
        if "startup " not in line:
            continue
        marker = line.split("startup ", 1)[1].strip()
        if marker.startswith(_PHASE_PREFIXES):
            return marker[:72]
    return ""


def _check_api_ready(port: int) -> bool:
    """Check if API health endpoint responds."""
    try:
        import urllib.request

        urllib.request.urlopen(f"http://localhost:{port}/health", timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _served_web_tree(port: int, timeout: float = 1.0) -> str | None:
    """The ``X-Slo-Web-Tree`` of whatever answers on *port*, or ``None``.

    ``Accept: text/html`` is load-bearing: the Vite relay in
    ``apps/web/vite/api-relay-plugin.ts`` answers the SPA shell only for
    document requests, and the tree header rides the dev server's own
    response. A data request is forwarded to the Python API and comes back
    with no header at all — which would look like "not our web" forever.
    """
    import urllib.request

    try:  # developer tooling ships with the repository, not the wheel
        from devtools.tree import WEB_TREE_HEADER
    except ImportError:  # pragma: no cover - wheel install
        return None

    request = urllib.request.Request(f"http://localhost:{port}/", headers={"Accept": "text/html"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.headers.get(WEB_TREE_HEADER)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _check_our_web(port: int, tree_id: str) -> bool:
    """True only when *our* Vite answers on *port*.

    A plain port probe said "ok" for any listener. Port 3000 is this command's
    default web port and the box runs many sessions, so a foreign Vite (or any
    server) on it made `dev` report a healthy web UI while this tree's Vite had
    never started. The header is the identity; its absence is a no.
    """
    return _served_web_tree(port) == tree_id


def _bring_up_web(
    port: int,
    tree_id: str,
    *,
    alive=None,
    attempts: int = 60,
    sleep=time.sleep,
    on_status=None,
) -> str:
    """Wait for our web dev server and return the verdict: ok | timeout | error.

    The verdict is returned once and shown as-is. The bug this replaces set
    ``web_status = "ok"`` unconditionally after the wait loop, so a web server
    that never answered was reported healthy — the screen said "ok" while the
    page was blank.
    """
    if on_status is not None:
        on_status("waiting...")
    for _ in range(attempts):
        if _check_our_web(port, tree_id):
            if on_status is not None:
                on_status("ok")
            return "ok"
        if alive is not None and not alive():
            if on_status is not None:
                on_status("error")
            return "error"
        sleep(1)
    if on_status is not None:
        on_status("timeout")
    return "timeout"


def _is_port_bound(port: int) -> bool:
    """Check if a port is bound (in use) by any process."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


def _find_free_port(start: int) -> int:
    """Find the next free port starting from *start*."""
    for offset in range(100):
        candidate = start + offset
        if not _is_port_bound(candidate):
            return candidate
    return start  # fallback


def _resolve_dev_ports(api_port: int, web_port: int) -> tuple[int, int]:
    """Resolve both dev ports once, before anything is spawned.

    ``dev`` only shifts a busy port — it never reuses a healthy listener:
    ``/health`` exposes no repo identity, so reusing could silently attach
    this session to another checkout's backend instead of this tree's
    ``--reload`` server. One resolution point keeps the TUI status block,
    readiness poll, cleanup, and the web's baked API URL all in agreement.
    """
    resolved_api = api_port
    resolved_web = web_port
    if _is_port_bound(api_port):
        resolved_api = _find_free_port(api_port + 1)
        log.warning(f"API port {api_port} busy, using {resolved_api}")
    if _is_port_bound(web_port):
        resolved_web = _find_free_port(web_port + 1)
        log.warning(f"Web port {web_port} busy, using {resolved_web}")
    return resolved_api, resolved_web


def _get_startup_progress(port: int) -> dict | None:
    """Fetch startup progress from /health/startup-progress."""
    try:
        import json
        import urllib.request

        resp = urllib.request.urlopen(f"http://localhost:{port}/health/startup-progress", timeout=2)
        data = json.loads(resp.read())
        return data.get("data", data)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _wait_for_api_with_progress(port: int, timeout: int = API_STARTUP_TIMEOUT) -> bool:
    """Wait for API with live spinner showing startup phases."""
    from utils.progress import Spinner

    phase_names = {
        "initializing": "Initializing",
        "task_queue": "Task queue",
        "config": "Config",
        "loading_model": "Loading model",
        "wandb_server": "W&B metrics",
        "multimodal": "Multimodal",
        "model_registry": "Model registry",
        "registering_routers": "Routes",
        "ready": "Ready",
    }

    spinner = Spinner(text="Waiting for API")
    spinner.start()

    for elapsed in range(timeout):
        if _check_api_ready(port):
            spinner.stop("API ready")
            return True

        progress = _get_startup_progress(port)
        if progress:
            phase = progress.get("phase", "initializing")
            step = progress.get("step", 0)
            total = progress.get("total", 8)
            name = phase_names.get(phase, phase)
            spinner.text = f"[{step}/{total}] {name}"
        else:
            spinner.text = "Waiting for API"

        time.sleep(1)

    spinner.stop("Timed out")
    return False


def _read_stream(
    stream,
    lines: deque,
    stop: threading.Event,
    echo: bool = True,
    echo_event: threading.Event = None,
):
    """Read lines from a subprocess stream into a deque until stop is set.

    Args:
        stream: subprocess stdout/stderr pipe.
        lines: deque to accumulate lines (for later inspection on failure).
        stop: threading.Event to signal shutdown.
        echo: if True, print each line to stdout in real-time.
        echo_event: if provided, suppress echo until this event is set.
                    Useful for suppressing output during progress bar display.
    """
    waiting = echo_event is not None and not echo_event.is_set()
    try:
        for line in iter(stream.readline, ""):
            if stop.is_set():
                break
            if line:
                clean = line.rstrip("\n\r")
                lines.append(clean)
                # Check if echo should be enabled now
                if waiting and echo_event and echo_event.is_set():
                    waiting = False
                if echo and not waiting:
                    print(clean, flush=True)
            else:
                break
    except ValueError:
        pass
    finally:
        stream.close()


def _repo_root() -> Path:
    """Get the repository root from this file's location."""
    from domain.shared import find_repo_root

    return find_repo_root(str(Path(__file__).resolve()))


def _node_env(env: dict) -> dict:
    """Return a copy of env with nvm-installed node/npx/npm prepended to PATH."""
    env = dict(env)
    nvm_dir = os.environ.get("NVM_DIR", os.path.expanduser("~/.nvm"))
    nvm_bin = os.path.join(nvm_dir, "versions", "node")
    if os.path.isdir(nvm_bin):
        for entry in os.listdir(nvm_bin):
            candidate = os.path.join(nvm_bin, entry, "bin")
            if os.path.isdir(candidate) and candidate not in env.get("PATH", ""):
                env["PATH"] = candidate + os.pathsep + env.get("PATH", "")
    return env


def _web_dev_env(env: dict, web_port: int, api_port: int | None = None) -> dict:
    """Env for the web dev server — ``PORT`` plus the API origin.

    The port that actually binds comes from ``_web_dev_cmd``'s ``--port``
    argv (vite ignores ``PORT``); ``PORT`` is kept so any dev script that
    reads it still lands on the requested port.

    When ``api_port`` (the resolved dev API port) is given and the caller
    hasn't set ``NEXT_PUBLIC_API_URL``, it is injected here: vite.config.ts
    evaluates ``?? 'http://localhost:8000'`` once at config load, so a
    shifted API port must reach the web process as env *before spawn* or
    the UI silently talks to a different backend. An explicit value —
    including empty string (same-origin gateway mode) — always wins.
    """
    out = {**_node_env(env), "PORT": str(web_port)}
    if api_port is not None and "NEXT_PUBLIC_API_URL" not in out:
        out["NEXT_PUBLIC_API_URL"] = f"http://localhost:{api_port}"
    return out


def _package_dev_script(web_root: Path) -> str:
    """The web app's package.json ``dev`` script ("" when missing/unreadable)."""
    try:
        data = json.loads((web_root / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    scripts = data.get("scripts")
    return str(scripts.get("dev", "")) if isinstance(scripts, dict) else ""


def _web_dev_cmd(web_port: int) -> list[str]:
    """npm argv for the web dev server.

    Vite ignores ``PORT`` and needs ``--port``/``--host`` argv, so a dev
    script containing ``vite`` gets both flags. Any other dev script — or
    an unreadable package.json — gets the plain form: no argv is passed
    to a script whose flag set we cannot read.
    """
    dev_script = _package_dev_script(_repo_root() / "apps" / "web")
    if "vite" in dev_script:
        return ["npm", "run", "dev", "--", "--port", str(web_port), "--host", "0.0.0.0"]
    return ["npm", "run", "dev"]


def _find_main_checkout(root: Path) -> Path | None:
    """Resolve the primary checkout when ``root`` is a lane, else ``None``.

    The ``node_modules`` symlink is checked first because it is free and it is
    the convention a seeded lane always carries; the authoritative answer comes
    from :func:`devtools.tree.main_checkout_of`. The git query lives there, not
    here: worktree layout is developer tooling, and the product CLI does not
    run ``git worktree`` on its own (tests/test_devtools_boundary.py).

    A missing/broken devtools or git means "no wiring", never a crash — npm's
    own module error stays the visible one.
    """
    nm = root / "node_modules"
    if nm.is_symlink():
        target = nm.resolve()
        if (target.parent / "apps").is_dir():
            return target.parent
    try:
        from devtools.tree import main_checkout_of
    except ImportError:  # pragma: no cover - wheel install
        return None
    return main_checkout_of(root)


def _ensure_web_node_modules(root: Path) -> None:
    """Wire ``apps/web/node_modules`` in a worktree to the main checkout's copy.

    The web app keeps its own local npm install (vite,
    @vitejs/plugin-react — not hoisted to the repo root), so a worktree
    with only a root-level node_modules symlink dies at ``vite.config.ts``
    with "Cannot find module '@vitejs/plugin-react'". Lazily wire the web
    app's ``node_modules`` to the main checkout's copy at spawn instead of
    requiring a per-worktree ``npm install``.

    Idempotent. No-ops when already wired (real checkout or prior run), on
    the main checkout itself, or when the main copy is missing. Replaces
    only a missing, cache-only, or dangling dir; aborts rather than
    deletes when unexpected content is present.
    """
    web_nm = root / "apps" / "web" / "node_modules"
    if (web_nm / "@vitejs" / "plugin-react").exists():
        return  # already wired (real checkout, full install, or prior run)
    main = _find_main_checkout(root)
    if main is None:
        return  # main checkout itself (or undetectable) — leave as-is
    source = main / "apps" / "web" / "node_modules"
    if not (source / "@vitejs" / "plugin-react").exists():
        return  # nothing to wire from — npm's own error stays visible
    if web_nm.is_symlink():
        web_nm.unlink()  # dangling or stale symlink
    elif web_nm.is_dir():
        # Replace only when the dir is absent or holds nothing but the
        # regenerable vite cache; other entries may be real installs.
        if any(p.name != ".vite" for p in web_nm.iterdir()):
            log.info(
                f"web: {web_nm} has local packages — leaving untouched; "
                "run npm install in apps/web if vite fails"
            )
            return
        shutil.rmtree(web_nm)
    elif web_nm.exists():
        return  # a file, not a dir — not ours to touch
    web_nm.parent.mkdir(parents=True, exist_ok=True)
    web_nm.symlink_to(source, target_is_directory=True)
    log.info(f"web: wired apps/web/node_modules → {source}")


def cmd_dev(args):
    """Start API and Web servers with a live TUI dashboard."""
    # ── Pre-flight: check if model needs download ─────────
    _preflight_model_check(args)

    root = _repo_root()
    model = getattr(args, "model", None) or os.environ.get("SLOUGHGT_MODEL_PATH", "")
    api_port = getattr(args, "port", 8000)
    web_port = getattr(args, "web_port", 3000)
    watch_web = getattr(args, "watch_web", False)
    # One resolution before the status block, both spawns, and the readiness
    # poll read these variables — every consumer must see the same ports.
    api_port, web_port = _resolve_dev_ports(api_port, web_port)

    # ── Signal handlers — installed before any spawn ──────
    # Flag-only: the dashboard loop notices `shutdown` and the `finally`
    # below owns cleanup. Registered at entry so an interrupt during
    # startup (cli.py's default_int_handler would otherwise escape as a
    # bare "Interrupted") still reaches the cleanup path.
    shutdown = [False]

    def _signal_handler(sig, frame):
        shutdown[0] = True

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ── In-place status block during startup ──────────────
    from domain.logging._internal.cli_logger import _A
    from domain.logging._internal.cli_logger import _c as ansi_c

    status_block = StatusBlock(log)
    api_status = "starting"
    web_status = "starting"

    def _update_startup_status():
        api_color = _A.GREEN if api_status == "ready" else _A.YELLOW
        web_color = _A.GREEN if web_status == "ready" else _A.YELLOW
        status_block.update(
            ansi_c("  SloughGPT", _A.BOLD, log._colors),
            f"  API: http://localhost:{api_port}  {ansi_c(api_status, api_color, log._colors)}",
            f"  Web: http://localhost:{web_port}  {ansi_c(web_status, web_color, log._colors)}",
        )

    _update_startup_status()

    status = {"api": "starting", "web": "starting", "api_ready": False, "web_ready": False}
    api_lines: deque = deque(maxlen=_LOG_BUF)
    web_lines: deque = deque(maxlen=_LOG_BUF)

    # ── Start API ────────────────────────────────────────
    env = _node_env(os.environ.copy())
    env["FORCE_COLOR"] = "1"
    if model:
        env["SLOUGHGT_MODEL_PATH"] = model
    web_env = _web_dev_env(env, web_port, api_port)
    npm_cmd = _web_dev_cmd(web_port)

    python = Path(find_server_python(root))
    # Process kind: both servers run as engine-supervised commands —
    # live status via engine.list_processes(), and Engine.stop()/atexit
    # reaps them if the finally below never runs (docs/plans/
    # 2026-09-20-execution-consolidation.md, routing kind "process").
    engine = get_engine()
    api_proc = engine.spawn_command(
        [
            str(python),
            "-m",
            "uvicorn",
            "apps.api.server.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(api_port),
            "--reload",
        ],
        name="dev-api",
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    stop_event = threading.Event()
    api_thread = threading.Thread(
        target=_read_stream, args=(api_proc.stdout, api_lines, stop_event), daemon=True
    )
    api_thread.start()

    # ── Start Web ────────────────────────────────────────
    web_cwd = root / "apps/web"
    _ensure_web_node_modules(root)

    if watch_web:
        web_proc = engine.spawn_command(
            [
                "npx",
                "nodemon",
                "--watch",
                "app",
                "--watch",
                "components",
                "--watch",
                "lib",
                "--watch",
                "hooks",
                "-e",
                "ts,tsx,js,jsx",
                *npm_cmd,
            ],
            name="dev-web",
            cwd=str(web_cwd),
            env=web_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    else:
        web_proc = engine.spawn_command(
            npm_cmd,
            name="dev-web",
            cwd=str(web_cwd),
            env=web_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    web_thread = threading.Thread(
        target=_read_stream, args=(web_proc.stderr, web_lines, stop_event), daemon=True
    )
    web_thread.start()

    # ── Wait for readiness (async poll) ──────────────────
    # `shutdown` (declared at function entry) is read by _poll_services on
    # every iteration; a late binding raises NameError, killing the thread.

    def _poll_services():
        for _ in range(API_STARTUP_TIMEOUT * 2):
            if shutdown[0]:
                return
            if status["api_ready"] and status["web_ready"]:
                break
            if not status["api_ready"] and _check_api_ready(api_port):
                status["api_ready"] = True
                status["api"] = "ready"
                _update_startup_status()
            if not status["web_ready"] and _check_our_web(web_port, web_tree_id(root)):
                status["web_ready"] = True
                status["web"] = "ready"
                _update_startup_status()
            # Check if the API process died (import error, port conflict, crash)
            if not status["api_ready"] and api_proc.poll() is not None:
                if _is_eaddrinuse(api_lines):
                    status["api"] = "eaddrinuse"
                else:
                    status["api"] = "error"
                    log.error(f"API server exited (code {api_proc.returncode})")
                    for line in _extract_error_lines(api_lines):
                        log.info(f"  | {line}")
                _update_startup_status()
                break
            # Check if web process died
            if not status["web_ready"] and web_proc.poll() is not None:
                if _is_eaddrinuse(web_lines):
                    status["web"] = "eaddrinuse"
                else:
                    status["web"] = "error"
                    log.error(f"Web server exited (code {web_proc.returncode})")
                    for line in _extract_error_lines(web_lines):
                        log.info(f"  | {line}")
                _update_startup_status()
                break
            if not status["api_ready"]:
                phase = _latest_startup_phase(api_lines)
                if phase and phase != status["api"]:
                    status["api"] = f"waiting... {phase}"
                    _update_startup_status()
            time.sleep(0.5)
        else:
            # Budget exhausted — report it instead of showing "waiting" forever
            if not status["api_ready"] and not shutdown[0]:
                status["api"] = "error"
                _update_startup_status()
                log.error(f"API did not become ready within {API_STARTUP_TIMEOUT}s")
                for line in _extract_error_lines(api_lines):
                    log.info(f"  | {line}")
            if not status["web_ready"] and not shutdown[0]:
                status["web"] = "error"
                _update_startup_status()
                log.error(
                    f"Web did not answer on http://localhost:{web_port} within "
                    f"{API_STARTUP_TIMEOUT}s (API is up; the UI is not)"
                )
                for line in _extract_error_lines(web_lines):
                    log.info(f"  | {line}")

    poll_thread = threading.Thread(target=_poll_services, name="slo-dev-poll", daemon=True)
    poll_thread.start()

    # The dashboard owns the whole terminal from here: release the pinned
    # status block, or its redraws would fight the dashboard's frame.
    status_block.detach()

    # ── TUI Dashboard ────────────────────────────────────
    from core.tui import DevDashboard, TabConfig

    dashboard = DevDashboard(
        title="SloughGPT Dev Server",
        tabs=[
            TabConfig("api", "API", api_lines, port=api_port, url_path="/docs"),
            TabConfig("web", "Web", web_lines, port=web_port),
        ],
        info={
            "Repository": str(root),
            "Model": model or "default",
            "Python": str(python),
        },
    )

    eaddrinuse_port = [None]  # Track EADDRINUSE for error display

    def _stop_check() -> bool:
        if shutdown[0]:
            return True
        dashboard.set_status("api", status["api"])
        dashboard.set_status("web", status["web"])
        if status["web"] == "eaddrinuse":
            eaddrinuse_port[0] = (web_port, "web")
            return True
        if status["api"] == "eaddrinuse":
            eaddrinuse_port[0] = (api_port, "api")
            return True
        # Either service dying ends the session — nothing here restarts them,
        # and a dead service with no error report leaves the TUI stuck forever.
        return status["api"] == "error" or status["web"] == "error"

    try:
        dashboard.serve(stop_check=_stop_check)
    finally:
        stop_event.set()
        # Own the poll thread: a normal shutdown never sets `shutdown[0]`
        # (only the signal handler does), so _poll_services would otherwise
        # keep looping its full API_STARTUP_TIMEOUT*2 budget (~180s) on a
        # daemon thread after `cmd_dev` returns — a CPU leak that also
        # corrupted a later test's shared `time` mock. Signal the loop and
        # wait for it to park.
        shutdown[0] = True
        poll_thread.join(timeout=2)
        _cleanup(api_proc, web_proc, api_port, web_port)
        if eaddrinuse_port[0]:
            port, service = eaddrinuse_port[0]
            _handle_eaddrinuse(port, service)
        else:
            _print_summary(api_lines, web_lines, status, api_port, web_port)


def _cleanup(api_proc, web_proc, api_port, web_port):
    """Terminate spawned subprocesses and free the ports they own.

    A proc of None means the service was reused (started by someone else):
    its port must not be killed, or our shutdown would take down a foreign
    healthy server.
    """
    for proc in [api_proc, web_proc]:
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
    if api_proc is not None:
        _kill_port(api_port)
    if web_proc is not None:
        _kill_port(web_port)


def _cleanup_once(freed: list[bool], *args) -> None:
    """Free one ownership claim's children and ports, at most once.

    The signal handler and the readiness/error paths own the same children,
    and only the handler is guarded by ``shutdown``. A signal that lands in
    the wait loop's *last* iteration has no following iteration to reach that
    guard, so the loop exits by exhaustion and the error path cleans up a
    second time. ``_kill_port`` kills whoever holds the port *now* - not the
    PID we spawned - so that second call can take down a foreign process
    which bound the port in between. The claim is freed exactly once,
    whatever the signal timing.
    """
    if freed[0]:
        return
    freed[0] = True
    _cleanup(*args)


def _print_summary(api_lines, web_lines, status, api_port=8000, web_port=3000):
    """Print a clean shutdown summary to the normal console."""
    log.blank()
    log.header("Dev Server Stopped")

    st = status.get("api", "error")
    color = "green" if st == "ready" else "red"
    log.status("API Server", f"http://localhost:{api_port}", color if color == "green" else "error")

    st = status.get("web", "error")
    color = "green" if st == "ready" else "red"
    log.status("Web Server", f"http://localhost:{web_port}", color if color == "green" else "error")

    log.blank()
    log.info(f"API logs: {len(api_lines)} lines")
    log.info(f"Web logs: {len(web_lines)} lines")
    log.success("Done")


def cmd_serve(args):
    """Start HTTP inference server.

    With --web: starts full FastAPI server + Vite web UI and opens browser.
    With --mobile: starts FastAPI server + React Native metro bundler.
    Without flags: starts the full FastAPI server only (API-only mode).

    Before starting, checks if the autoload model needs downloading and
    prompts the user for confirmation if it's over 50 MB.
    """
    # ── Pre-flight: check if model needs download ─────────
    _preflight_model_check(args)

    web = getattr(args, "web", False)
    mobile = getattr(args, "mobile", False)

    if web and mobile:
        log.error("Cannot use --web and --mobile together. Pick one.")
        return

    if mobile:
        _cmd_api_and_mobile(args)
        return

    if web:
        _cmd_api_and_web(args)
        return

    # ── API-only mode ────────────────────────────────────
    _cmd_api_only(args)


def _preflight_model_check(args):
    """Check if the configured autoload model is cached; prompt if download needed.

    Respects ``--auto-download`` flag and ``SLO_AUTO_DOWNLOAD`` env var.
    """
    model_id = (
        getattr(args, "model", None)
        or os.environ.get("SLO_AUTOLOAD_MODEL", "")
        or os.environ.get("SLOUGHGT_MODEL_PATH", "")
    )
    if not model_id:
        return

    # Only check HuggingFace IDs (local paths don't need download)
    if "/" in model_id or not Path(model_id).exists():
        from core.permissions import PermissionsManager

        pm = PermissionsManager(auto_yes=getattr(args, "auto_download", False))
        if not pm.confirm_autoload_download(model_id):
            log.info("Server start cancelled")
            raise SystemExit(0)


def _cmd_api_only(args):
    """Start FastAPI server only (no web frontend)."""
    root = _repo_root()
    api_port = getattr(args, "port", 8000)

    # ── Reuse existing healthy API or find free port ─────────────
    api_reused = False
    if _check_api_ready(api_port):
        api_reused = True
    elif _is_port_bound(api_port):
        api_port = _find_free_port(api_port + 1)

    # ── In-place status block ───────────────────────────────────
    from domain.logging._internal.cli_logger import _A
    from domain.logging._internal.cli_logger import _c as ansi_c

    status = StatusBlock(log)
    api_status = "ok (reusing)" if api_reused else "starting"
    shutdown = [False]
    freed = [False]  # the spawned API + its port: one claim, freed once

    def _update_status():
        # A shutdown already ran (or is running): its final status
        # block must not be overwritten by a lingering startup update.
        if shutdown[0]:
            return
        api_color = _A.GREEN if "ok" in api_status else _A.YELLOW
        status.update(
            ansi_c("  SloughGPT API", _A.BOLD, log._colors),
            f"  API: http://{args.host}:{api_port}  {ansi_c(api_status, api_color, log._colors)}",
        )

    _update_status()

    env = os.environ.copy()
    env["FORCE_COLOR"] = "1"
    model = getattr(args, "model", None) or os.environ.get("SLOUGHGT_MODEL_PATH", "")
    if model:
        env["SLOUGHGT_MODEL_PATH"] = model
    for k in ("SLO_AUTOLOAD_MODEL", "SLO_API_PORT", "HF_TOKEN"):
        if k in os.environ:
            env[k] = os.environ[k]

    api_lines: deque = deque(maxlen=_LOG_BUF)
    stop_event = threading.Event()

    api_proc = None

    # ── Signal handlers — installed before any long wait ──────────
    # Registered at spawn time so an interrupt during the (up to 180s)
    # readiness wait cleans up instead of escaping to main() as a bare
    # "Interrupted" and orphaning the spawned uvicorn.

    def _sig_handler(sig, frame):
        if shutdown[0]:
            return
        shutdown[0] = True
        status.update(
            ansi_c("  SloughGPT API", _A.BOLD, log._colors),
            f"  API: http://{args.host}:{api_port}",
            "",
            "  Shutting down...",
        )
        stop_event.set()
        _cleanup_once(freed, api_proc, None, api_port, 0)
        status.update(
            ansi_c("  SloughGPT API", _A.BOLD, log._colors),
            f"  API: http://{args.host}:{api_port}",
            "",
            f"  {ansi_c('ok', _A.GREEN, log._colors)} Stopped",
        )

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    if shutdown[0]:
        return
    if not api_reused:
        python = Path(find_server_python(root))
        api_proc = subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                "apps.api.server.main:app",
                "--host",
                args.host,
                "--port",
                str(api_port),
            ],
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        api_thread = threading.Thread(
            target=_read_stream, args=(api_proc.stdout, api_lines, stop_event), daemon=True
        )
        api_thread.start()

    if not api_reused:
        api_status = "waiting..."
        _update_status()
        api_ready = False
        for _ in range(API_STARTUP_TIMEOUT):
            if shutdown[0]:
                return
            if _check_api_ready(api_port):
                api_ready = True
                break
            phase = _latest_startup_phase(api_lines)
            if phase and phase != api_status:
                api_status = f"waiting... {phase}"
                _update_status()
            time.sleep(1)
        if not api_ready:
            api_status = "error"
            _update_status()
            api_log.info("Relevant output:")
            for line in _extract_error_lines(api_lines):
                api_log.info(f"  | {line}")
            stop_event.set()
            # Own the spawned API here — returning without cleanup leaks it.
            _cleanup_once(freed, api_proc, None, api_port, 0)
            return

    if shutdown[0]:
        return

    api_status = "ok"
    status.update(
        ansi_c("  SloughGPT API", _A.BOLD, log._colors),
        f"  API: http://{args.host}:{api_port}",
        "",
        f"  {ansi_c('ok', _A.GREEN, log._colors)} Ready",
        "",
        "  Press Ctrl+C to stop",
    )

    try:
        if api_proc is not None:
            api_proc.wait()
        else:
            while not shutdown[0]:
                time.sleep(1)
    except KeyboardInterrupt:
        if not shutdown[0]:
            shutdown[0] = True
            stop_event.set()
            if api_proc is not None:
                try:
                    api_proc.terminate()
                    api_proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    api_proc.kill()
            status.update(
                ansi_c("  SloughGPT API", _A.BOLD, log._colors),
                f"  API: http://{args.host}:{api_port}",
                "",
                f"  {ansi_c('ok', _A.GREEN, log._colors)} Stopped",
            )


def _cmd_api_and_mobile(args):
    """Start FastAPI server + React Native metro bundler."""
    root = _repo_root()
    api_port = getattr(args, "port", 8000)
    mobile_root = root / "apps" / "mobile"

    if not (mobile_root / "package.json").is_file():
        mobile_log.error(f"App not found at {mobile_root}")
        return

    # ── Reuse existing healthy API or find free port ─────────────
    api_reused = False
    if _check_api_ready(api_port):
        api_reused = True
    elif _is_port_bound(api_port):
        api_port = _find_free_port(api_port + 1)

    # ── In-place status block ───────────────────────────────────
    from domain.logging._internal.cli_logger import _A
    from domain.logging._internal.cli_logger import _c as ansi_c

    status = StatusBlock(log)
    api_status = "ok (reusing)" if api_reused else "starting"
    mobile_status = "starting"
    shutdown = [False]
    freed = [False]  # the spawned children + their ports: one claim, freed once

    def _update_status():
        # A shutdown already ran (or is running): its final status
        # block must not be overwritten by a lingering startup update.
        if shutdown[0]:
            return
        api_color = _A.GREEN if "ok" in api_status else _A.YELLOW
        mobile_color = _A.GREEN if "ok" in mobile_status else _A.YELLOW
        status.update(
            ansi_c("  SloughGPT", _A.BOLD, log._colors),
            f"  API:    http://{args.host}:{api_port}  {ansi_c(api_status, api_color, log._colors)}",
            f"  Mobile: metro bundler (8081)  {ansi_c(mobile_status, mobile_color, log._colors)}",
        )

    _update_status()

    # ── Build env ─────────────────────────────────────────
    env = os.environ.copy()
    env["FORCE_COLOR"] = "1"
    env["GIO_USE_PORTAL"] = "0"

    nvm_dir = os.environ.get("NVM_DIR", os.path.expanduser("~/.nvm"))
    nvm_bin = os.path.join(nvm_dir, "versions", "node")
    if os.path.isdir(nvm_bin):
        for entry in os.listdir(nvm_bin):
            candidate = os.path.join(nvm_bin, entry, "bin")
            if os.path.isdir(candidate) and candidate not in env.get("PATH", ""):
                env["PATH"] = candidate + os.pathsep + env.get("PATH", "")

    model = getattr(args, "model", None) or os.environ.get("SLOUGHGT_MODEL_PATH", "")
    if model:
        env["SLOUGHGT_MODEL_PATH"] = model
    for k in ("SLO_AUTOLOAD_MODEL", "SLO_API_PORT", "HF_TOKEN"):
        if k in os.environ:
            env[k] = os.environ[k]

    env["API_BASE_URL"] = f"http://{args.host}:{api_port}"

    # ── Start FastAPI server ──────────────────────────────
    api_lines: deque = deque(maxlen=_LOG_BUF)
    mobile_lines: deque = deque(maxlen=_LOG_BUF)
    stop_event = threading.Event()

    api_proc = None
    mobile_proc = None
    api_url = f"http://{args.host}:{api_port}"

    # ── Signal handlers — installed before any spawn/wait ─────────
    # Registered before the API and metro spawns so an interrupt during
    # the readiness waits cleans up instead of escaping to main() as a
    # bare "Interrupted" and orphaning both children.
    def _sig_handler(sig, frame):
        if shutdown[0]:
            return
        shutdown[0] = True
        status.update(
            ansi_c("  SloughGPT", _A.BOLD, log._colors),
            f"  API:    {api_url}",
            "  Mobile: metro bundler (8081)",
            "",
            "  Shutting down...",
        )
        stop_event.set()
        _cleanup_once(freed, api_proc, mobile_proc, api_port, 8081)
        status.update(
            ansi_c("  SloughGPT", _A.BOLD, log._colors),
            f"  API:    {api_url}",
            "  Mobile: metro bundler (8081)",
            "",
            f"  {ansi_c('ok', _A.GREEN, log._colors)} Stopped",
        )

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    if shutdown[0]:
        return
    if not api_reused:
        python = Path(find_server_python(root))
        api_proc = subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                "apps.api.server.main:app",
                "--host",
                args.host,
                "--port",
                str(api_port),
            ],
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        api_thread = threading.Thread(
            target=_read_stream, args=(api_proc.stdout, api_lines, stop_event), daemon=True
        )
        api_thread.start()

    # ── Start React Native metro bundler ──────────────────
    mobile_env = {**env, "PORT": "8081"}
    mobile_proc = subprocess.Popen(
        ["npx", "react-native", "start"],
        cwd=str(mobile_root),
        env=mobile_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    mobile_thread = threading.Thread(
        target=_read_stream, args=(mobile_proc.stderr, mobile_lines, stop_event), daemon=True
    )
    mobile_thread.start()

    # ── Wait for API readiness ────────────────────────────
    if not api_reused:
        api_status = "waiting..."
        _update_status()
        api_ready = False
        for _ in range(API_STARTUP_TIMEOUT):
            if shutdown[0]:
                return
            if _check_api_ready(api_port):
                api_ready = True
                break
            phase = _latest_startup_phase(api_lines)
            if phase and phase != api_status:
                api_status = f"waiting... {phase}"
                _update_status()
            time.sleep(1)
        if not api_ready:
            api_status = "error"
            _update_status()
            api_log.info("Relevant output:")
            for line in _extract_error_lines(api_lines):
                api_log.info(f"  | {line}")
            stop_event.set()
            _cleanup_once(freed, api_proc, mobile_proc, api_port, 8081)
            return

    if shutdown[0]:
        return

    api_status = "ok"
    _update_status()

    # ── Wait for metro bundler ────────────────────────────
    mobile_status = "waiting..."
    _update_status()
    for _ in range(30):
        if shutdown[0]:
            return
        if _check_port(8081):
            mobile_status = "ok"
            _update_status()
            break
        if mobile_proc.poll() is not None:
            mobile_status = "error"
            _update_status()
            mobile_log.info("Relevant metro output:")
            for line in _extract_error_lines(mobile_lines):
                mobile_log.info(f"  | {line}")
            stop_event.set()
            _cleanup_once(freed, api_proc, mobile_proc, api_port, 8081)
            return
        time.sleep(1)
    else:
        mobile_status = "timeout"
        _update_status()

    if shutdown[0]:
        return

    # ── Ready ─────────────────────────────────────────────
    status.update(
        ansi_c("  SloughGPT", _A.BOLD, log._colors),
        f"  API:    {api_url}",
        "  Mobile: metro bundler (8081)",
        "",
        f"  {ansi_c('ok', _A.GREEN, log._colors)} All services ready",
        "",
        "  Press Ctrl+C to stop",
    )

    # ── Monitor loop ──────────────────────────────────────
    try:
        while not shutdown[0]:
            time.sleep(2)
            # The handler may have run during the sleep — its cleanup
            # already terminated the children; re-check before the body
            # would mistake those exits for crashes and restart them.
            if shutdown[0]:
                break
            if api_proc is not None and api_proc.poll() is not None:
                api_status = "error"
                _update_status()
                break
            if mobile_proc.poll() is not None:
                mobile_status = "restarting..."
                _update_status()
                mobile_proc = subprocess.Popen(
                    ["npx", "react-native", "start"],
                    cwd=str(mobile_root),
                    env=mobile_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                mobile_thread = threading.Thread(
                    target=_read_stream,
                    args=(mobile_proc.stderr, mobile_lines, stop_event),
                    daemon=True,
                )
                mobile_thread.start()
                mobile_status = "ok"
                _update_status()
    except KeyboardInterrupt:
        pass
    finally:
        if not shutdown[0]:
            stop_event.set()
            _cleanup_once(freed, api_proc, mobile_proc, api_port, 8081)


def _cmd_api_and_web(args):
    """Start full FastAPI server + Vite web frontend with browser auto-open."""
    root = _repo_root()
    api_port = getattr(args, "port", 8000)
    web_port = getattr(args, "web_port", 3000)
    shutdown = [False]
    freed = [False]  # the spawned children + their ports: one claim, freed once

    # ── Stream buffers + signal handlers — first thing in the command
    # bash backgrounds (`cmd &`) start with SIGINT set to ignore and
    # CPython honours the inherited disposition: any interrupt before
    # our handler was installed was silently dropped (Ctrl+C did
    # nothing, forever, depending on startup timing) and SIGTERM was
    # default-kill (leaking whatever had been spawned). Registered at
    # function entry the handler covers the entire lifecycle; the
    # startup flow checks `shutdown` at each phase boundary so the
    # main thread stops where it stands.
    api_lines: deque = deque(maxlen=_LOG_BUF)
    web_lines: deque = deque(maxlen=_LOG_BUF)
    stop_event = threading.Event()
    api_ready_event = threading.Event()  # suppress echo until API is ready

    def _sig_handler(sig, frame):
        if shutdown[0]:
            return
        shutdown[0] = True
        log.blank()
        log.info("Shutting down...")
        stop_event.set()
        _cleanup_once(freed, api_proc, web_proc, api_port, web_port)
        log.success("Stopped")

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    # ── Reuse existing healthy services or find free ports ────────
    api_reused = False
    web_reused = False
    if _check_api_ready(api_port):
        api_reused = True
    elif _is_port_bound(api_port):
        api_port = _find_free_port(api_port + 1)

    if _check_our_web(web_port, web_tree_id(root)):
        web_reused = True
    elif _is_port_bound(web_port):
        web_port = _find_free_port(web_port + 1)

    # ── In-place status block ───────────────────────────────────
    from domain.logging._internal.cli_logger import _A
    from domain.logging._internal.cli_logger import _c as ansi_c

    status = StatusBlock(log)
    api_status = "ok (reusing)" if api_reused else "starting"
    web_status = "ok (reusing)" if web_reused else "starting"

    def _update_status():
        # A shutdown already ran (or is running): its final status
        # block must not be overwritten by a lingering startup update.
        if shutdown[0]:
            return
        # Only print status when TTY cursor manipulation works
        # Otherwise print once at the end when both services are ready
        api_color = _A.GREEN if "ok" in api_status else _A.YELLOW
        web_color = _A.GREEN if "ok" in web_status else _A.YELLOW
        status.update(
            ansi_c("  SloughGPT", _A.BOLD, log._colors),
            f"  API: http://{args.host}:{api_port}  {ansi_c(api_status, api_color, log._colors)}",
            f"  Web: http://localhost:{web_port}  {ansi_c(web_status, web_color, log._colors)}",
        )

    # ── Build env with model overrides ──────────────────────────
    env = os.environ.copy()
    env["FORCE_COLOR"] = "1"

    # Suppress GNOME keyring warnings (epiphany secret storage)
    env["GIO_USE_PORTAL"] = "0"

    # Ensure nvm-installed node/npx/npm are on PATH for subprocesses
    env = _node_env(env)

    model = getattr(args, "model", None) or os.environ.get("SLOUGHGT_MODEL_PATH", "")
    if model:
        env["SLOUGHGT_MODEL_PATH"] = model
    # Pass through training-relevant env vars
    for k in ("SLO_AUTOLOAD_MODEL", "SLO_API_PORT", "HF_TOKEN"):
        if k in os.environ:
            env[k] = os.environ[k]

    # ── Start FastAPI server ─────────────────────────────────────
    if shutdown[0]:
        return
    python = Path(find_server_python(root))
    api_proc = None
    web_proc = None
    if not api_reused:
        api_proc = subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                "apps.api.server.main:app",
                "--host",
                args.host,
                "--port",
                str(api_port),
            ],
            cwd=str(root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        api_thread = threading.Thread(
            target=_read_stream,
            args=(api_proc.stdout, api_lines, stop_event),
            kwargs={"echo_event": api_ready_event},
            daemon=True,
        )
        api_thread.start()

    # ── Start Web frontend (vite dev — no Node build step) ───────
    # The site's own build is `vite build` → apps/web/dist-vite, served by
    # the gateway (card d484f48a); `serve --web` runs the dev server the
    # same way `slo dev` does, through the one argv seam `_web_dev_cmd`.
    web_root = root / "apps" / "web"
    web_env = _web_dev_env(env, web_port, api_port)

    if not web_reused:
        _ensure_web_node_modules(root)
        web_proc = subprocess.Popen(
            _web_dev_cmd(web_port),
            cwd=str(web_root.resolve()),
            env=web_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        web_thread = threading.Thread(
            target=_read_stream,
            args=(web_proc.stderr, web_lines, stop_event),
            kwargs={"echo_event": api_ready_event},
            daemon=True,
        )
        web_thread.start()

    # ── Wait for API readiness ────────────────────────────────────
    if not api_reused:
        api_status = "waiting..."
        _update_status()
        api_ready = False
        for _ in range(API_STARTUP_TIMEOUT):
            if shutdown[0]:
                return
            if _check_api_ready(api_port):
                api_ready = True
                break
            phase = _latest_startup_phase(api_lines)
            if phase and phase != api_status:
                api_status = f"waiting... {phase}"
                _update_status()
            time.sleep(1)
        if not api_ready:
            api_status = "error"
            _update_status()
            api_log.info("Relevant output:")
            for line in _extract_error_lines(api_lines):
                api_log.info(f"  | {line}")
            stop_event.set()
            _cleanup_once(freed, api_proc, web_proc, api_port, web_port)
            return

    # API ready — enable echo on stream threads
    api_ready_event.set()
    api_status = "ok"
    _update_status()

    # ── Wait for web readiness ────────────────────────────────────
    def _set_web_status(value: str) -> None:
        nonlocal web_status
        web_status = value
        _update_status()

    web_status = _bring_up_web(
        web_port,
        web_tree_id(root),
        alive=lambda: not shutdown[0] and (web_proc is None or web_proc.poll() is None),
        on_status=_set_web_status,
    )
    if shutdown[0]:
        return
    if web_status == "error":
        if _is_eaddrinuse(web_lines):
            _handle_eaddrinuse(web_port, "web")
        else:
            web_log.info("Relevant web output:")
            for line in _extract_error_lines(web_lines):
                web_log.info(f"  | {line}")
        stop_event.set()
        _cleanup_once(freed, api_proc, web_proc, api_port, web_port)
        return

    # ── Ready ────────────────────────────────────────────────────
    web_url = f"http://localhost:{web_port}"
    api_status = "ok"
    if web_status != "ok":
        # The API is usable; the web UI is not. Say so — this screen used to
        # print "ok" here unconditionally, after the wait had already timed out.
        log.warning(f"Web is not answering on {web_url} — API is up, web is not")
    _update_status()

    # ── Auto-open browser ────────────────────────────────────────
    def _open_browser():
        time.sleep(1.5)
        try:
            webbrowser.open(web_url)
        except OSError:
            pass

    browser_thread = threading.Thread(target=_open_browser, daemon=True)
    browser_thread.start()

    # ── Monitor loop: restart crashed web, detect API death ─────
    try:
        while not shutdown[0]:
            time.sleep(2)
            # The handler may have run during the sleep — its cleanup
            # already terminated the children; re-check before the body
            # would mistake those exits for crashes and restart them.
            if shutdown[0]:
                break
            # API crashed (only if we own the process)
            if api_proc is not None and api_proc.poll() is not None:
                log.error(f"API server exited (code {api_proc.returncode})")
                break
            # Web crashed — restart it (unless EADDRINUSE)
            if web_proc is not None and web_proc.poll() is not None:
                if _is_eaddrinuse(web_lines):
                    _handle_eaddrinuse(web_port, "web")
                    break
                log.warning(f"Web server exited (code {web_proc.returncode}), restarting...")
                web_proc = subprocess.Popen(
                    _web_dev_cmd(web_port),
                    cwd=str(web_root.resolve()),
                    env=web_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                web_thread = threading.Thread(
                    target=_read_stream, args=(web_proc.stderr, web_lines, stop_event), daemon=True
                )
                web_thread.start()
    except KeyboardInterrupt:
        pass
    finally:
        owned = not shutdown[0]
        if owned:
            shutdown[0] = True
            stop_event.set()
        # A handler/error path may already have freed the claim; the guard
        # makes this a no-op then, and a single free otherwise.
        _cleanup_once(freed, api_proc, web_proc, api_port, web_port)
        if owned:
            log.success("Stopped")


def cmd_health(args):
    """Check API health status."""
    import requests

    base_url = f"http://{args.host}:{args.port}"

    log.header("API Health Check")
    log.key_value("Endpoint", f"{base_url}/health")

    try:
        import time

        start = time.time()
        response = requests.get(f"{base_url}/health", timeout=5)
        elapsed = time.time() - start

        if response.status_code == 200:
            data = response.json()
            log.success(f"Healthy ({format_time(elapsed)})")
            log.blank()

            for key, value in data.items():
                log.key_value(key, str(value))
        else:
            log.error(f"Unhealthy (HTTP {response.status_code})")
            log.info(response.text)
    except requests.ConnectionError:
        log.error("API not reachable")
        log.info(f"Is the server running on {base_url}?")
    except Exception as e:
        log.error(f"Health check failed: {e}")


def cmd_api_status(args):
    """Show detailed API status."""
    import requests

    base_url = f"http://{args.host}:{args.port}"

    log.header("SloughGPT API Status")

    endpoints = [
        ("Health", f"{base_url}/health"),
        ("Detailed Health", f"{base_url}/health/detailed"),
        ("Rate Limit", f"{base_url}/rate-limit/status"),
        ("Cache Stats", f"{base_url}/cache/stats"),
        ("Security", f"{base_url}/security/keys"),
    ]

    for name, url in endpoints:
        try:
            r = requests.get(url, timeout=3)
            if r.status_code == 200:
                log.status(name, "OK", "ok")
            else:
                log.status(name, f"HTTP {r.status_code}", "warn")
        except requests.RequestException:
            log.status(name, "Not reachable", "error")

    # Check metrics
    try:
        r = requests.get(f"{base_url}/metrics", timeout=5)
        if r.status_code == 200:
            data = r.json()
            log.blank()
            log.section("Metrics")
            log.key_value("WebSocket Connections", str(data.get("websocket_connections", "N/A")))
            log.key_value("Active Clients", str(data.get("active_clients", "N/A")))
            log.key_value("CPU", f"{data.get('system', {}).get('cpu_percent', 'N/A')}%")
            log.key_value("Memory", f"{data.get('system', {}).get('memory_percent', 'N/A')}%")
    except requests.RequestException:
        log.info("  (metrics endpoint not available)")


def cmd_api_test(args):
    """Test API endpoints."""
    import time

    import requests

    base_url = f"http://{args.host}:{args.port}"

    log.header("API Endpoint Tests")

    # Test generation
    log.step("Testing /generate...")
    try:
        start = time.time()
        r = requests.post(
            f"{base_url}/generate",
            json={"prompt": "Hello world", "max_new_tokens": 10},
            timeout=30,
        )
        elapsed = time.time() - start
        if r.status_code == 200:
            log.success(f"Generation OK ({format_time(elapsed)})")
        else:
            log.error(f"Generation failed ({r.status_code})")
    except Exception as e:
        log.error(f"Generation: {e}")

    # Test health
    log.step("Testing /health...")
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        if r.status_code == 200:
            log.success("Health OK")
        else:
            log.error(f"Health failed ({r.status_code})")
    except Exception as e:
        log.error(f"Health: {e}")


def cmd_api_auth(args):
    """Test API authentication."""
    import requests

    base_url = f"http://{args.host}:{args.port}"

    log.header("API Authentication Test")

    log.step("Testing generate without auth...")
    try:
        r = requests.post(
            f"{base_url}/generate", json={"prompt": "Hello", "max_new_tokens": 5}, timeout=10
        )
        if r.status_code == 200:
            log.status("No Auth", "Open (200)", "ok")
        else:
            log.status("No Auth", f"Protected ({r.status_code})", "warn")
    except Exception as e:
        log.error(str(e))

    log.step("Testing token endpoint...")
    try:
        r = requests.post(f"{base_url}/auth/token", json={"api_key": "test-key"}, timeout=10)
        if r.status_code == 401:
            log.status("Token", "Rejected bad key (401)", "ok")
        elif r.status_code == 200:
            log.status("Token", "Accepted", "info")
        else:
            log.status("Token", f"HTTP {r.status_code}", "warn")
    except Exception as e:
        log.info(f"No auth endpoint: {e}")

    log.step("Testing verify endpoint...")
    try:
        r = requests.post(
            f"{base_url}/auth/verify", headers={"Authorization": "Bearer invalid"}, timeout=10
        )
        log.status(
            "Verify", f"HTTP {r.status_code}", "ok" if r.status_code in (401, 403) else "warn"
        )
    except Exception as e:
        log.info(f"No verify endpoint: {e}")


def cmd_hf_serve(args):
    """Serve a HuggingFace model via API."""
    import requests

    base_url = f"http://{args.host}:{args.port}"

    log.header("Serving HuggingFace Model")
    log.key_value("Model", args.model)
    log.key_value("API", base_url)

    try:
        response = requests.post(
            f"{base_url}/models/load",
            json={"model_id": args.model, "mode": args.mode, "device": args.device},
            timeout=120,
        )
        if response.ok:
            log.success(f"Model loaded: {response.json()}")
        else:
            log.error(f"Failed: {response.text}")
    except Exception as e:
        log.error(f"API error: {e}")
        log.info("Make sure the API server is running: python3 cli.py dev")
