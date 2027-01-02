#!/usr/bin/env python3
"""Live-stack smoke test: boot the real API server and probe it over HTTP.

This is the "does the thing actually run" gate the unit suites cannot give:
it compiles the tree under the running interpreter (the Python-version floor
gate), boots ``apps.api.server.main`` as a supervised subprocess on a free
port, waits for ``/health``, then asserts the public HTTP contract —
health surfaces, OpenAPI schema, docs page, and 404 behaviour. No model is
required: a model-less boot is a legitimate degraded state, and the probes
accept it honestly (`not_ready` readiness, `degraded` overall status).

Usage:
    python scripts/live_smoke.py                    # boot + probe (default)
    python scripts/live_smoke.py --port 8000        # boot on a specific port
    python scripts/live_smoke.py --base-url http://localhost:8000
                                                    # probe an already-running stack
                                                    # (dev server, docker compose, ...)
    python scripts/live_smoke.py --web-url http://localhost:5173
                                                    # also GET-check the web UI
    python scripts/live_smoke.py --report live-report.json
    python scripts/live_smoke.py --skip-compile     # skip the compileall phase

Exit code 0 iff every check passes. Stdlib-only: runs under any interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "live-smoke-server.log"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _project_python() -> str:
    wrapper = ROOT / "scripts" / "python"
    if wrapper.is_file() and os.access(wrapper, os.R_OK):
        return str(wrapper)
    return sys.executable


def _get(url: str, timeout: float = 10.0) -> tuple[int, Any, str]:
    """Return (status, parsed_json_or_None, raw_text). HTTP errors don't raise."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        status = e.code
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        parsed = None
    return status, parsed, body


class Checker:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def check(self, name: str, fn) -> None:
        started = time.monotonic()
        try:
            detail = fn() or ""
            ok = True
        except Exception as e:  # noqa: BLE001 — a smoke harness reports, not crashes
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.results.append(
            {
                "check": name,
                "ok": ok,
                "detail": detail,
                "ms": round((time.monotonic() - started) * 1000),
            }
        )
        mark = "PASS" if ok else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"  [{mark}] {name} ({self.results[-1]['ms']}ms){suffix}")


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def compile_phase(checker: Checker) -> None:
    def _run() -> str:
        import compileall

        silent = all(
            compileall.compile_dir(str(ROOT / d), quiet=1)
            for d in ("domain", "apps", "packages", "journeys", "tests")
        )
        _expect(bool(silent), "compileall failed — interpreter below the 3.11 floor?")
        return (
            f"python {sys.version_info.major}.{sys.version_info.minor} "
            "compiles domain/+apps/+packages/+journeys/+tests/"
        )

    checker.check("compile-tree", _run)


def probe_phase(checker: Checker, base: str, web_url: str | None) -> None:
    def health() -> str:
        status, body, _ = _get(f"{base}/health")
        _expect(status == 200, f"GET /health -> {status}")
        data = (body or {}).get("data", {})
        _expect("timestamp" in data or "status" in data, f"/health payload missing keys: {sorted(data)[:6]}")
        return f"overall={data.get('status')} model_loaded={data.get('model_loaded')}"

    def health_live() -> str:
        status, body, _ = _get(f"{base}/health/live")
        _expect(status == 200, f"GET /health/live -> {status}")
        _expect((body or {}).get("data", {}).get("status") == "alive", f"liveness != alive: {body}")
        return "alive"

    def health_ready() -> str:
        status, body, _ = _get(f"{base}/health/ready")
        _expect(status == 200, f"GET /health/ready -> {status}")
        checks = (body or {}).get("data", {}).get("checks", {})
        _expect("app_lifecycle" in checks, f"readiness checks missing app_lifecycle: {checks}")
        return f"app={checks.get('app_lifecycle')} model={checks.get('model')} mogdb={checks.get('mogdb')}"

    def health_summary() -> str:
        status, body, _ = _get(f"{base}/health/summary")
        _expect(status == 200, f"GET /health/summary -> {status}")
        score = (body or {}).get("data", {}).get("score")
        _expect(isinstance(score, int), f"summary score not int: {score!r}")
        return f"score={score}"

    def openapi() -> str:
        status, body, _ = _get(f"{base}/openapi.json")
        _expect(status == 200, f"GET /openapi.json -> {status}")
        paths = (body or {}).get("paths", {})
        _expect(len(paths) >= 100, f"only {len(paths)} paths — router registration broken?")
        return f"{len(paths)} paths"

    def docs() -> str:
        status, _, raw = _get(f"{base}/docs")
        _expect(status == 200, f"GET /docs -> {status}")
        _expect("swagger" in raw.lower(), "docs page is not Swagger UI")
        return "swagger-ui served"

    def not_found() -> str:
        status, _, _ = _get(f"{base}/definitely-not-a-route-slo-smoke")
        _expect(status == 404, f"unknown route -> {status}, expected 404")
        return "404"

    def root() -> str:
        status, _, _ = _get(f"{base}/")
        _expect(status in (200, 307, 308), f"GET / -> {status}")
        return f"-> {status}"

    checker.check("health", health)
    checker.check("health-live", health_live)
    checker.check("health-ready", health_ready)
    checker.check("health-summary", health_summary)
    checker.check("openapi", openapi)
    checker.check("docs", docs)
    checker.check("root", root)
    checker.check("unknown-route-404", not_found)

    if web_url:
        def web() -> str:
            status, _, raw = _get(web_url.rstrip("/"), timeout=10)
            _expect(status == 200, f"GET {web_url} -> {status}")
            _expect("<html" in raw.lower(), "web URL did not return HTML")
            return f"{len(raw)} bytes"

        checker.check("web-ui", web)


def boot_server(port: int, bind_host: str) -> subprocess.Popen:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logf = open(LOG_PATH, "a", buffering=1)
    env = dict(os.environ)
    env.update(
        {
            "SLO_API_PORT": str(port),
            "SLO_HOST": bind_host,
            "SLO_AUTH_REQUIRED": "false",
            "SLO_STARTUP_PROFILE": "quick",
            "PYTHONUNBUFFERED": "1",
        }
    )
    cmd = [_project_python(), "-m", "apps.api.server.main", "--port", str(port)]
    print(f"boot: {' '.join(cmd)}  (log: {LOG_PATH})")
    return subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=10)


def wait_healthy(base: str, proc: subprocess.Popen | None, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-15:])
            except OSError:
                pass
            raise RuntimeError(
                f"server exited early (code {proc.returncode}). Log tail:\n{tail}"
            )
        try:
            status, _, _ = _get(f"{base}/health", timeout=2)
            if status == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server not healthy within {timeout:.0f}s (log: {LOG_PATH})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", help="probe this already-running API instead of booting one")
    ap.add_argument("--web-url", help="also GET-check this web UI URL")
    ap.add_argument("--port", type=int, default=0, help="port for the booted server (0 = free port)")
    ap.add_argument("--bind-host", default="127.0.0.1", help="bind host for the booted server")
    ap.add_argument("--timeout", type=float, default=120.0, help="boot readiness timeout (s)")
    ap.add_argument("--report", help="write JSON report to this path")
    ap.add_argument("--keep-server", action="store_true", help="leave the booted server running")
    ap.add_argument("--skip-compile", action="store_true", help="skip the compileall phase")
    args = ap.parse_args(argv)

    checker = Checker()
    booted: subprocess.Popen | None = None
    base = args.base_url.rstrip("/") if args.base_url else None
    port = args.port or _free_port()

    print(f"sloughGPT live smoke — base={base or f'boot-on:{port}'}")
    try:
        if not args.skip_compile:
            compile_phase(checker)
        if base is None:
            booted = boot_server(port, args.bind_host)
            wait_healthy(f"http://127.0.0.1:{port}", booted, args.timeout)
            base = f"http://127.0.0.1:{port}"
            print(f"boot: healthy at {base}")
        probe_phase(checker, base, args.web_url)
    except Exception as e:  # noqa: BLE001
        checker.check("boot", lambda e=e: (_ for _ in ()).throw(e))
    finally:
        if booted is not None and not args.keep_server:
            stop_server(booted)
            print("boot: server stopped")

    passed = sum(1 for r in checker.results if r["ok"])
    report = {
        "base_url": base,
        "booted": booted is not None,
        "passed": passed,
        "failed": len(checker.results) - passed,
        "checks": checker.results,
    }
    print(f"live-smoke: {passed}/{len(checker.results)} checks passed")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"live-smoke: report -> {args.report}")
    return 0 if passed == len(checker.results) and checker.results else 1


if __name__ == "__main__":
    sys.exit(main())
