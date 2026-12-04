"""Tests for apps/cli/src/commands/dev.py — dev server and health commands."""

import io
import json
import os
import re
import signal
import sys
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "apps", "cli", "src"))


@pytest.fixture(autouse=True)
def mock_log(monkeypatch):
    fake_log = MagicMock()
    import commands.dev as mod

    monkeypatch.setattr(mod, "log", fake_log)
    return fake_log


class TestHelpers:
    def test_repo_root_returns_path(self):
        from commands.dev import _repo_root

        root = _repo_root()
        assert root.exists()
        assert (root / "apps").is_dir()

    def test_check_port_closed(self):
        from commands.dev import _check_port

        assert _check_port(1) is False

    def test_check_api_ready_closed(self):
        from commands.dev import _check_api_ready

        assert _check_api_ready(1) is False

    def test_get_startup_progress_none(self):
        from commands.dev import _get_startup_progress

        assert _get_startup_progress(1) is None


class TestCmdHealth:
    def test_server_down_logs_error(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_health

        monkeypatch.setattr(requests, "get", MagicMock(side_effect=requests.ConnectionError))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        cmd_health(args)
        mock_log.header.assert_called_with("API Health Check")
        mock_log.error.assert_called_with("API not reachable")

    def test_server_up_logs_success(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_health

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "ok", "model_loaded": True}
        monkeypatch.setattr(requests, "get", MagicMock(return_value=mock_resp))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        cmd_health(args)
        mock_log.success.assert_called()
        assert "Healthy" in mock_log.success.call_args[0][0]

    def test_server_up_displays_keys(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_health

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "ok", "model": "gpt2"}
        monkeypatch.setattr(requests, "get", MagicMock(return_value=mock_resp))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        cmd_health(args)
        kv_keys = [c[0][0] for c in mock_log.key_value.call_args_list]
        assert "Endpoint" in kv_keys


class TestCmdApiStatus:
    def test_server_down_logs_not_reachable(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_api_status

        monkeypatch.setattr(requests, "get", MagicMock(side_effect=requests.ConnectionError))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        cmd_api_status(args)
        mock_log.header.assert_called_with("SloughGPT API Status")
        mock_log.status.assert_called()

    def test_endpoints_checked(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_api_status

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        monkeypatch.setattr(requests, "get", MagicMock(return_value=mock_resp))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        cmd_api_status(args)
        assert mock_log.status.call_count >= 4


class TestCmdApiTest:
    def test_server_down_logs_error(self, mock_log, monkeypatch):
        import requests
        from commands.dev import cmd_api_test

        monkeypatch.setattr(requests, "get", MagicMock(side_effect=requests.ConnectionError))
        monkeypatch.setattr(requests, "post", MagicMock(side_effect=requests.ConnectionError))
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        args.endpoint = "/health"
        cmd_api_test(args)
        mock_log.header.assert_called_with("API Endpoint Tests")


class _Screen:
    """Minimal terminal model: interprets ``\\n``, ``\\x1b[nA`` (up) and ``\\x1b[2K``.

    Lets a test assert what the user actually sees after N redraws, instead of
    asserting which logger methods were called.
    """

    def __init__(self):
        self.lines = [""]
        self.row = 0
        self.col = 0
        self.writes = 0

    def isatty(self):
        return True

    def flush(self):
        pass

    def write(self, text):
        self.writes += 1
        i = 0
        while i < len(text):
            if text.startswith("\x1b[", i):
                m = re.match(r"\x1b\[(\d*)([A-Za-z])", text[i:])
                if not m:
                    i += 1
                    continue
                num = int(m.group(1) or 1)
                cmd = m.group(2)
                if cmd == "A":
                    self.row = max(0, self.row - num)
                    self.col = 0
                elif cmd == "K":
                    self.lines[self.row] = ""
                i += m.end()
                continue
            ch = text[i]
            if ch == "\n":
                self.row += 1
                self.col = 0
                while len(self.lines) <= self.row:
                    self.lines.append("")
            else:
                row = self.lines[self.row]
                if self.col < len(row):
                    row = row[: self.col] + ch + row[self.col + 1 :]
                else:
                    row = row + " " * (self.col - len(row)) + ch
                self.lines[self.row] = row
                self.col += 1
            i += 1

    def visible(self):
        return [ln.rstrip() for ln in self.lines if ln.strip()]


def _logger(stream):
    logger = MagicMock()
    logger._lock = threading.Lock()
    logger._colors = False
    logger._stream = stream
    return logger


class TestStatusBlock:
    """The status block redraws in place — it must never scroll."""

    def test_redraw_does_not_scroll(self):
        """The 2026-11-27 defect: every poll reprinted the whole block.

        Status lines used to go through ``log.info``, whose human formatter
        emits two physical lines per record (message + dim logger-name meta)
        while the block counted one — so each redraw cleared half of itself
        and the rest scrolled down.
        """
        from commands.dev import StatusBlock

        screen = _Screen()
        block = StatusBlock(_logger(screen))

        for _ in range(6):
            block.update(
                "  SloughGPT",
                "  API: http://localhost:8000  ok",
                "  Web: http://localhost:3000  waiting...",
            )

        assert screen.visible() == [
            "  SloughGPT",
            "  API: http://localhost:8000  ok",
            "  Web: http://localhost:3000  waiting...",
        ]

    def test_state_transitions_overwrite_the_same_rows(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        block = StatusBlock(_logger(screen))

        block.update("  SloughGPT", "  API: starting", "  Web: starting")
        block.update("  SloughGPT", "  API: waiting... loading", "  Web: starting")
        block.update("  SloughGPT", "  API: ready", "  Web: ready")

        assert screen.visible() == ["  SloughGPT", "  API: ready", "  Web: ready"]

    def test_shrinking_block_leaves_no_orphan_rows(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        block = StatusBlock(_logger(screen))

        block.update("  a", "  b", "  c")
        block.update("  only")

        assert screen.visible() == ["  only"]

    def test_unchanged_update_writes_nothing(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        block = StatusBlock(_logger(screen))
        block.update("  a", "  b")
        writes = screen.writes

        block.update("  a", "  b")

        assert screen.writes == writes

    def test_status_lines_never_go_through_the_log_formatter(self):
        """No INF prefix, no second meta line — a status block is not a record."""
        from commands.dev import StatusBlock

        logger = _logger(_Screen())
        block = StatusBlock(logger)
        block.update("  a", "  b")

        assert logger.info.call_count == 0

    def test_non_tty_prints_once(self):
        from commands.dev import StatusBlock

        stream = io.StringIO()  # isatty() is False
        block = StatusBlock(_logger(stream))

        block.update("  Line 1", "  Line 2")
        block.update("  Line 3")

        assert stream.getvalue() == "  Line 1\n  Line 2\n"

    def test_long_lines_are_truncated_to_the_terminal_width(self, monkeypatch):
        from commands.dev import StatusBlock

        monkeypatch.setattr(
            "commands.dev.shutil.get_terminal_size", lambda *a, **k: os.terminal_size((40, 24))
        )
        screen = _Screen()
        block = StatusBlock(_logger(screen))
        block.update("x" * 200)

        assert len(screen.visible()[0]) <= 39


class TestStatusBlockPinnedRegion:
    """Foreign output between redraws must not leave a second copy behind.

    The reported screen was: status block, Vite config warnings, then the whole
    block again. The cursor sat below the interleaved text, so the redraw's
    cursor-up cleared the wrong rows.
    """

    @staticmethod
    def _real_logger(screen):
        from domain.logging import CLILogger

        return CLILogger("slo.dev", stream=screen, colors=False)

    def test_foreign_output_lands_above_the_block(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        logger = self._real_logger(screen)
        block = StatusBlock(logger)

        block.update("  SloughGPT", "  API: starting", "  Web: waiting")
        logger.info("(!) Your Vite config uses features unsupported by configLoader")
        block.update("  SloughGPT", "  API: ok", "  Web: ok")

        visible = screen.visible()
        assert visible.count("  SloughGPT") == 1, "block duplicated:\n" + "\n".join(visible)
        assert any("Vite config" in line for line in visible)
        assert visible[-2:] == ["  API: ok", "  Web: ok"]

    def test_many_interleaved_writes_keep_exactly_one_block(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        logger = self._real_logger(screen)
        block = StatusBlock(logger)

        for i in range(5):
            block.update("  SloughGPT", f"  API: phase-{i}")
            logger.info(f"warning {i}")
        block.update("  SloughGPT", "  API: ok")

        visible = screen.visible()
        assert visible.count("  SloughGPT") == 1
        assert visible[-1] == "  API: ok"
        assert sum(line.startswith("warning") or "warning" in line for line in visible) >= 1

    def test_detach_restores_the_real_stream(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        logger = self._real_logger(screen)
        raw = logger._stream
        block = StatusBlock(logger)
        assert logger._stream is not raw

        block.detach()

        assert logger._stream is raw

    def test_detach_stops_redrawing_over_the_dashboard(self):
        from commands.dev import StatusBlock

        screen = _Screen()
        logger = self._real_logger(screen)
        block = StatusBlock(logger)
        block.update("  SloughGPT", "  API: starting")
        block.detach()
        before = screen.visible()

        block.update("  SloughGPT", "  API: ok")

        assert screen.visible() == before


class TestPortHelpers:
    """Tests for port utility functions."""

    def test_is_port_bound_free(self):
        from commands.dev import _is_port_bound

        assert _is_port_bound(49999) is False

    def test_find_free_port_same_if_free(self):
        from commands.dev import _find_free_port

        assert _find_free_port(49999) == 49999

    def test_find_free_port_skips_bound(self):
        import socket

        from commands.dev import _find_free_port, _is_port_bound

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("localhost", 49998))
            sock.listen(1)
            assert _is_port_bound(49998) is True
            result = _find_free_port(49998)
            assert result != 49998
            assert result >= 49998
        finally:
            sock.close()


class TestResolveDevPorts:
    """`slo dev` resolves both ports once, up front: free stays, busy shifts.

    Shift-only — dev never reuses a healthy listener (no repo identity in
    /health; reuse could attach to another checkout's backend).
    """

    @staticmethod
    def _bound_socket():
        """A listening socket on a kernel-assigned port, plus that port."""
        import socket

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("localhost", 0))
        sock.listen(1)
        return sock, sock.getsockname()[1]

    @staticmethod
    def _free_port() -> int:
        """A port that is free right now (bind-then-close, kernel-assigned)."""
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("localhost", 0))
            return sock.getsockname()[1]

    def test_free_ports_unchanged(self):
        from commands.dev import _resolve_dev_ports

        api, web = self._free_port(), self._free_port()
        while web == api:  # bind(0)-after-close may hand back the same port
            web = self._free_port()
        assert _resolve_dev_ports(api, web) == (api, web)

    def test_busy_api_shifts_web_untouched(self):
        from commands.dev import _resolve_dev_ports

        sock, busy = self._bound_socket()
        free_web = self._free_port()
        try:
            api, web = _resolve_dev_ports(busy, free_web)
        finally:
            sock.close()
        assert api != busy and api > busy, "busy API port must shift"
        assert web == free_web, "free web port must not move"

    def test_busy_web_shifts_api_untouched(self):
        from commands.dev import _resolve_dev_ports

        sock, busy = self._bound_socket()
        free_api = self._free_port()
        while free_api == busy:
            free_api = self._free_port()
        try:
            api, web = _resolve_dev_ports(free_api, busy)
        finally:
            sock.close()
        assert api == free_api, "free API port must not move"
        assert web != busy and web > busy, "busy web port must shift"

    def test_both_busy_shift_both(self):
        from commands.dev import _resolve_dev_ports

        s1, busy_api = self._bound_socket()
        s2, busy_web = self._bound_socket()
        try:
            api, web = _resolve_dev_ports(busy_api, busy_web)
        finally:
            s1.close()
            s2.close()
        assert api != busy_api and api > busy_api
        assert web != busy_web and web > busy_web


class TestCleanup:
    """Tests for _cleanup function handling None processes."""

    def test_cleanup_with_none_processes(self):
        """_cleanup should not crash when api_proc or web_proc is None."""
        from commands.dev import _cleanup

        with patch("commands.dev._kill_port") as kp:
            _cleanup(None, None, 8000, 3000)
        kp.assert_not_called()  # nothing was spawned → no port is ours to kill

    def test_cleanup_never_kills_reused_api_port(self):
        """api_proc=None means a reused (foreign) API — its port stays."""
        from commands.dev import _cleanup

        mock_web_proc = MagicMock()
        mock_web_proc.poll.return_value = None
        with patch("commands.dev._kill_port") as kp:
            _cleanup(None, mock_web_proc, 8000, 3000)
        mock_web_proc.terminate.assert_called_once()
        kp.assert_called_once_with(3000)

    def test_cleanup_never_kills_reused_web_port(self):
        """web_proc=None means a reused (foreign) web — its port stays."""
        from commands.dev import _cleanup

        mock_api_proc = MagicMock()
        mock_api_proc.poll.return_value = None
        with patch("commands.dev._kill_port") as kp:
            _cleanup(mock_api_proc, None, 8000, 3000)
        mock_api_proc.terminate.assert_called_once()
        kp.assert_called_once_with(8000)

    def test_cleanup_kills_both_ports_it_spawned(self):
        """Both procs spawned → both ports freed (stragglers incl.)."""
        from commands.dev import _cleanup

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        with patch("commands.dev._kill_port") as kp:
            _cleanup(mock_proc, mock_proc, 8000, 3000)
        assert [c.args for c in kp.call_args_list] == [(8000,), (3000,)]

    def test_cleanup_with_api_proc_none(self):
        """_cleanup should handle api_proc=None and a valid web_proc."""
        from commands.dev import _cleanup

        mock_web_proc = MagicMock()
        mock_web_proc.poll.return_value = None
        with patch("commands.dev._kill_port"):
            _cleanup(None, mock_web_proc, 8000, 3000)
        mock_web_proc.terminate.assert_called_once()

    def test_cleanup_with_web_proc_none(self):
        """_cleanup should handle web_proc=None and a valid api_proc."""
        from commands.dev import _cleanup

        mock_api_proc = MagicMock()
        mock_api_proc.poll.return_value = None
        with patch("commands.dev._kill_port"):
            _cleanup(mock_api_proc, None, 8000, 3000)
        mock_api_proc.terminate.assert_called_once()

    def test_cleanup_skips_already_terminated(self):
        """_cleanup should not terminate processes that already exited."""
        from commands.dev import _cleanup

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0  # already exited
        with patch("commands.dev._kill_port"):
            _cleanup(mock_proc, mock_proc, 8000, 3000)
        mock_proc.terminate.assert_not_called()


class TestCmdApiAndWebMonitorLoop:
    """Tests for _cmd_api_and_web monitor loop handling web_proc=None."""

    def test_monitor_loop_web_proc_none_no_crash(self, mock_log, monkeypatch, tmp_path):
        """Monitor loop should not crash when web_proc is None (web reused)."""
        from commands.dev import _cmd_api_and_web

        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        args.web_port = 3000

        with (
            patch("commands.dev._check_api_ready", return_value=True),
            patch("commands.dev._check_our_web", return_value=True),
            patch("commands.dev._check_port", return_value=True),
            patch("commands.dev._repo_root", return_value=tmp_path),
            patch("commands.dev._cleanup"),
            patch("commands.dev.signal"),
            patch("commands.dev.webbrowser"),
            patch("commands.dev.time") as mock_time,
        ):
            mock_time.sleep.side_effect = [None, None, KeyboardInterrupt]

            # web_reused=True only when the responder is OUR tree's Vite
            # (_check_our_web), which means web_proc stays None.
            _cmd_api_and_web(args)

            # Should not raise AttributeError: 'NoneType' object has no attribute 'poll'
            # The function should complete without crashing


class TestStartupBudget:
    """The CLI's API-wait budget must cover the server's real startup cost."""

    def test_budget_covers_stage_ready_worst_case(self):
        from commands.dev import API_STARTUP_TIMEOUT

        # Stage READY's model_ready hook polls 120s (startup.py) under a 130s
        # hook timeout, and Stage CRITICAL spends ~40s before READY begins.
        # A budget below that kills a healthy server mid-model-load and
        # reports it as "error".
        assert API_STARTUP_TIMEOUT >= 160

    def test_no_hardcoded_90s_api_waits_remain(self):
        import commands.dev as mod

        src = open(mod.__file__).read()
        assert "range(90)" not in src, "reintroduced a hardcoded 90s API wait"
        assert "timeout=90" not in src, "reintroduced a hardcoded 90s API wait"
        # every readiness loop must be driven by the shared budget
        assert src.count("API_STARTUP_TIMEOUT") >= 5


class TestLatestStartupPhase:
    """The wait loops surface the API's own startup markers while polling."""

    def test_returns_latest_phase_marker(self):
        from commands.dev import _latest_startup_phase

        lines = [
            "06:46:15 INF [START] startup Phase: all routers registered (61 routes)",
            "06:46:30 INF [START] startup Phase 4: loading model Qwen (background)",
            "06:47:00 INF [SYS] startup Startup complete — server ready for requests",
        ]
        assert _latest_startup_phase(lines) == "Startup complete — server ready for requests"

    def test_prefers_stage_markers_over_older_phases(self):
        from commands.dev import _latest_startup_phase

        lines = [
            "06:46:30 INF [START] startup Phase 4: loading model (background)",
            "06:46:30 INF [START] startup Stage READY: running 2 hooks",
        ]
        assert _latest_startup_phase(lines) == "Stage READY: running 2 hooks"

    def test_empty_when_no_marker(self):
        from commands.dev import _latest_startup_phase

        assert _latest_startup_phase([]) == ""
        assert _latest_startup_phase(["06:46:15 INF [INFRA] quantization Quarantine"]) == ""

    def test_ignores_non_startup_lines_and_truncates(self):
        from commands.dev import _latest_startup_phase

        lines = ["noise", "no marker here"]
        assert _latest_startup_phase(lines) == ""
        long_marker = "Phase 4: loading model " + "x" * 200
        out = _latest_startup_phase([f"INF startup {long_marker}"])
        assert len(out) <= 72


class TestWebDevEnv:
    """The web dev server must receive the requested port via PORT."""

    def test_sets_port_and_keeps_other_env(self, monkeypatch, tmp_path):
        from commands.dev import _web_dev_env

        monkeypatch.setenv("NVM_DIR", str(tmp_path))  # no versions/node → PATH untouched
        out = _web_dev_env({"PATH": "/base/bin", "FORCE_COLOR": "1"}, 3999)
        assert out["PORT"] == "3999"
        assert out["FORCE_COLOR"] == "1"
        assert out["PATH"] == "/base/bin"

    def test_prepends_nvm_node_to_path(self, monkeypatch, tmp_path):
        from commands.dev import _web_dev_env

        nvm = tmp_path / "nvm"
        bin_dir = nvm / "versions" / "node" / "v22.0.0" / "bin"
        bin_dir.mkdir(parents=True)
        monkeypatch.setenv("NVM_DIR", str(nvm))

        out = _web_dev_env({"PATH": "/base/bin"}, 3000)
        assert out["PATH"].split(os.pathsep) == [str(bin_dir), "/base/bin"]

    def test_node_env_does_not_mutate_input(self, monkeypatch, tmp_path):
        from commands.dev import _node_env

        nvm = tmp_path / "nvm"
        (nvm / "versions" / "node" / "v22.0.0" / "bin").mkdir(parents=True)
        monkeypatch.setenv("NVM_DIR", str(nvm))

        base = {"PATH": "/base/bin"}
        out = _node_env(base)
        assert base == {"PATH": "/base/bin"}
        assert out["PATH"].split(os.pathsep)[0].startswith(str(nvm))

    def test_injects_api_url_from_resolved_port(self):
        from commands.dev import _web_dev_env

        out = _web_dev_env({"PATH": "/base"}, 3000, 8001)
        assert out["NEXT_PUBLIC_API_URL"] == "http://localhost:8001"

    def test_explicit_api_url_wins_over_injection(self):
        from commands.dev import _web_dev_env

        out = _web_dev_env(
            {"PATH": "/base", "NEXT_PUBLIC_API_URL": "https://api.example"},
            3000,
            8001,
        )
        assert out["NEXT_PUBLIC_API_URL"] == "https://api.example"

    def test_explicit_empty_api_url_preserved(self):
        """Empty string means same-origin gateway mode — must not be clobbered."""
        from commands.dev import _web_dev_env

        out = _web_dev_env({"PATH": "/base", "NEXT_PUBLIC_API_URL": ""}, 3000, 8001)
        assert out["NEXT_PUBLIC_API_URL"] == ""

    def test_no_api_port_no_injection(self):
        from commands.dev import _web_dev_env

        out = _web_dev_env({"PATH": "/base"}, 3999)
        assert "NEXT_PUBLIC_API_URL" not in out


class TestCmdDevWebPort:
    """`slo dev --web-port N` must make the dev server listen on N.

    Vite ignores PORT, so the port reaches it as `--port` argv — and which
    channel is legal depends on package.json's dev script: a vite script
    gets `--port`/`--host`, any other script gets the plain npm form (no
    argv we cannot validate against a script we cannot read). Getting
    neither used to leave the real server on its default while the
    readiness check polled the requested port.
    """

    @pytest.mark.parametrize("watch_web", [False, True])
    @pytest.mark.parametrize(
        ("dev_script", "expected_tail"),
        [
            ("next dev", ["npm", "run", "dev"]),
            ("vite", ["npm", "run", "dev", "--", "--port", "3999", "--host", "0.0.0.0"]),
        ],
    )
    def test_web_subprocess_receives_web_port(
        self, mock_log, monkeypatch, tmp_path, watch_web, dev_script, expected_tail
    ):
        import commands.dev as mod

        web_root = tmp_path / "apps" / "web"
        web_root.mkdir(parents=True)
        (web_root / "package.json").write_text(
            json.dumps({"scripts": {"dev": dev_script}}), encoding="utf-8"
        )

        spawn_calls = []

        def fake_spawn(argv, **kwargs):
            spawn_calls.append((list(argv), kwargs))
            proc = MagicMock()
            proc.poll.return_value = None
            return proc

        fake_engine = MagicMock()
        fake_engine.spawn_command.side_effect = fake_spawn

        class FakeDashboard:
            def __init__(self, *a, **k):
                pass

            def serve(self, stop_check=None):
                return None

        with (
            patch("commands.dev.get_engine", return_value=fake_engine),
            patch("commands.dev._repo_root", return_value=tmp_path),
            patch("commands.dev._read_stream"),
            patch("commands.dev._preflight_model_check"),
            patch("commands.dev._check_api_ready", return_value=False),
            patch("commands.dev._check_port", return_value=False),
            patch("commands.dev._is_port_bound", return_value=False),
            patch("commands.dev._kill_port"),
            patch("commands.dev._cleanup"),
            patch("commands.dev.find_server_python", return_value="/usr/bin/python3"),
            patch("commands.dev.signal"),
            patch("commands.dev.time"),
            patch("core.tui.DevDashboard", FakeDashboard),
        ):
            args = MagicMock()
            args.model = None
            args.port = 8000
            args.web_port = 3999
            args.watch_web = watch_web
            args.host = "localhost"

            mod.cmd_dev(args)

        web_calls = [c for c in spawn_calls if c[0] and c[0][0] in ("npm", "npx")]
        assert web_calls, f"web subprocess never spawned: {spawn_calls}"
        cmd, kwargs = web_calls[0]
        assert cmd[-len(expected_tail) :] == expected_tail
        assert kwargs["env"]["PORT"] == "3999"


class TestWebDevCmd:
    """package.json's dev script decides how the port reaches the server."""

    @pytest.fixture
    def web_root(self, tmp_path, monkeypatch):
        root = tmp_path / "apps" / "web"
        root.mkdir(parents=True)
        monkeypatch.setattr("commands.dev._repo_root", lambda: tmp_path)
        return root

    def test_non_vite_script_gets_plain_npm_run_dev(self, web_root):
        """No argv is passed to a dev script whose flags we cannot read."""
        from commands.dev import _web_dev_cmd

        (web_root / "package.json").write_text('{"scripts": {"dev": "next dev"}}')
        assert _web_dev_cmd(3999) == ["npm", "run", "dev"]

    def test_vite_script_appends_port_and_host(self, web_root):
        from commands.dev import _web_dev_cmd

        (web_root / "package.json").write_text('{"scripts": {"dev": "vite"}}')
        assert _web_dev_cmd(3999) == [
            "npm",
            "run",
            "dev",
            "--",
            "--port",
            "3999",
            "--host",
            "0.0.0.0",
        ]

    def test_missing_package_json_falls_back_to_plain_form(self, web_root):
        from commands.dev import _web_dev_cmd

        assert _web_dev_cmd(3000) == ["npm", "run", "dev"]

    def test_malformed_package_json_falls_back_to_plain_form(self, web_root):
        from commands.dev import _web_dev_cmd

        (web_root / "package.json").write_text("{not json")
        assert _web_dev_cmd(3000) == ["npm", "run", "dev"]

    def test_package_json_without_scripts_defaults(self, web_root):
        from commands.dev import _web_dev_cmd

        (web_root / "package.json").write_text('{"name": "web"}')
        assert _web_dev_cmd(3000) == ["npm", "run", "dev"]


class TestNoNextBuildInCli:
    """`serve --web` must not reach for a Next build (card d484f48a follow-through).

    `apps/api/server/main.py --web` was retired onto the vite/gateway path
    (gateway serves dist-vite), but the CLI kept building
    `.next/standalone` and spawning `node server.js` — so the same
    user-facing flag meant two different things depending on which layer
    you called. The web child now always goes through the `_web_dev_cmd`
    argv seam, the same path `slo dev` uses.
    """

    @staticmethod
    def _src() -> str:
        import commands.dev as mod

        return open(mod.__file__, encoding="utf-8").read()

    def test_no_next_build_standalone_or_node_server(self):
        src = self._src()
        for forbidden in ('"npx", "next"', ".next/standalone", '"node", "server.js"'):
            assert forbidden not in src, f"Next-era serve path reintroduced: {forbidden}"

    def test_no_nextauth_env_in_serve_path(self):
        assert "NEXTAUTH_URL" not in self._src(), "NextAuth env leaked back into the CLI"

    def test_serve_web_spawns_through_the_argv_seam(self):
        # spawn + monitor-loop restart — both must use the one seam
        assert self._src().count("_web_dev_cmd(web_port)") >= 2


class TestCmdDevFailureReporting:
    """A dead, port-busy, or timing-out service must end the session with a clear message.

    Previously only web death was noticed, `status["api"]` could never become
    "error", and `_stop_check` required both services to be in error — so a
    crashed or port-conflicted API left the TUI showing "starting" forever.
    """

    @staticmethod
    def _scaffold(
        monkeypatch,
        tmp_path,
        stopped,
        api_dead=False,
        web_dead=False,
        api_eaddrinuse=False,
        web_eaddrinuse=False,
    ):
        import commands.dev as mod

        api_marker = object()
        web_marker = object()
        seen = {"api": False, "web": False}

        def fake_popen(cmd, **kwargs):
            proc = MagicMock()
            is_npm = bool(cmd) and cmd[0] in ("npm", "npx")
            svc = "web" if is_npm else "api"
            if is_npm:
                proc.stderr = web_marker
            else:
                proc.stdout = api_marker
            einuse = web_eaddrinuse if is_npm else api_eaddrinuse
            dead = web_dead if is_npm else api_dead
            if einuse:
                # Exit only after the EADDRINUSE line has been captured, so
                # _is_eaddrinuse() sees it deterministically (the read thread
                # appends the line, then the poll reports death).
                proc.poll.side_effect = lambda *a, **k: 1 if seen[svc] else None
            else:
                proc.poll.return_value = 1 if dead else None
            proc.returncode = 1 if (dead or einuse) else None
            return proc

        def fake_read(stream, lines, *a, **k):
            which = "api" if stream is api_marker else "web"
            if (which == "api" and api_eaddrinuse) or (which == "web" and web_eaddrinuse):
                lines.append("ERROR: [Errno 98] address already in use")
            seen[which] = True

        class FakeDashboard:
            def __init__(self, *a, **k):
                pass

            def set_status(self, *a, **k):
                pass

            def serve(self, stop_check=None):
                import time as _t

                for _ in range(400):  # up to 8s for the poll thread to react
                    if stop_check is None or stop_check():
                        stopped.append(True)
                        return
                    _t.sleep(0.02)
                stopped.append(False)

        ctx = (
            patch("commands.dev.subprocess.Popen", side_effect=fake_popen),
            patch(
                "commands.dev.subprocess.run",
                return_value=MagicMock(stdout="", returncode=0),
            ),
            patch("commands.dev._repo_root", return_value=tmp_path),
            patch("commands.dev._read_stream", side_effect=fake_read),
            patch("commands.dev._preflight_model_check"),
            patch("commands.dev._check_api_ready", return_value=False),
            patch("commands.dev._check_port", return_value=False),
            # Keep resolution deterministic: these tests assert on exact
            # ports, so a busy host port must not trigger a shift.
            patch("commands.dev._is_port_bound", return_value=False),
            patch("commands.dev._kill_port"),
            patch("commands.dev._cleanup"),
            patch("commands.dev.find_server_python", return_value="/usr/bin/python3"),
            patch("commands.dev.signal"),
            patch("commands.dev.time"),
            patch("core.tui.DevDashboard", FakeDashboard),
        )
        return mod, ctx

    @staticmethod
    def _run(mod, ctx, args):
        import time as real_time

        with ExitStack() as stack:
            for c in ctx:
                stack.enter_context(c)
            # Real (tiny) sleeps so background threads get scheduled while the
            # poll loop runs; fully no-op sleeps starve them under the GIL.
            mod.time.sleep.side_effect = lambda s: real_time.sleep(0.005)
            mod.cmd_dev(args)

    @staticmethod
    def _args(web_port=4590):
        args = MagicMock()
        args.model = None
        args.port = 8177
        args.web_port = web_port
        args.watch_web = False
        args.host = "localhost"
        return args

    @staticmethod
    def _error_messages(mock_log):
        return [str(c[0][0]) for c in mock_log.error.call_args_list]

    def test_api_death_reports_and_stops(self, mock_log, monkeypatch, tmp_path):
        stopped = []
        mod, ctx = self._scaffold(monkeypatch, tmp_path, stopped, api_dead=True)
        self._run(mod, ctx, self._args())

        assert stopped == [True], "session must stop when the API dies"
        assert any("API server exited" in m for m in self._error_messages(mock_log)), (
            f"no API death message: {self._error_messages(mock_log)}"
        )

    def test_web_death_reports_and_stops(self, mock_log, monkeypatch, tmp_path):
        stopped = []
        mod, ctx = self._scaffold(monkeypatch, tmp_path, stopped, web_dead=True)
        self._run(mod, ctx, self._args())

        assert stopped == [True], "session must stop when the web server dies"
        assert any("Web server exited" in m for m in self._error_messages(mock_log)), (
            f"no web death message: {self._error_messages(mock_log)}"
        )

    def test_api_timeout_reports_error_instead_of_waiting_forever(
        self, mock_log, monkeypatch, tmp_path
    ):
        stopped = []
        mod, ctx = self._scaffold(monkeypatch, tmp_path, stopped)  # both alive, never ready
        self._run(mod, ctx, self._args())

        assert stopped == [True], "session must stop when the startup budget runs out"
        assert any("did not become ready within" in m for m in self._error_messages(mock_log)), (
            f"no timeout message: {self._error_messages(mock_log)}"
        )

    def test_api_eaddrinuse_gets_remediation_hint(self, mock_log, monkeypatch, tmp_path):
        stopped = []
        mod, ctx = self._scaffold(monkeypatch, tmp_path, stopped, api_eaddrinuse=True)
        self._run(mod, ctx, self._args())

        assert stopped == [True], "session must stop when the API port is busy"
        assert not any("API server exited" in m for m in self._error_messages(mock_log)), (
            "port conflict must use the remediation path, not the generic death message"
        )
        kv = [c[0] for c in mock_log.key_value.call_args_list]
        assert ("api", "port 8177 in use") in kv, f"no api remediation: {kv}"
        cmds = [str(c[0][0]) for c in mock_log.command.call_args_list]
        assert any("kill -9" in m for m in cmds), f"no kill hint: {cmds}"

    def test_web_eaddrinuse_gets_remediation_hint(self, mock_log, monkeypatch, tmp_path):
        stopped = []
        mod, ctx = self._scaffold(monkeypatch, tmp_path, stopped, web_eaddrinuse=True)
        self._run(mod, ctx, self._args(web_port=4591))

        assert stopped == [True], "session must stop when the web port is busy"
        assert not any("Web server exited" in m for m in self._error_messages(mock_log)), (
            "port conflict must use the remediation path, not the generic death message"
        )
        kv = [c[0] for c in mock_log.key_value.call_args_list]
        assert ("web", "port 4591 in use") in kv, f"no web remediation: {kv}"

    def test_cmd_dev_leaves_no_poll_thread_behind(self, mock_log, monkeypatch, tmp_path):
        """A normal `cmd_dev --web` shutdown must not leak its poll thread.

        _poll_services runs on a daemon thread (named `slo-dev-poll`) and only
        the signal handler sets `shutdown[0]`, so without an explicit join in
        the finally a plain stop left it looping its full API_STARTUP_TIMEOUT*2
        budget (~180s) *after* `cmd_dev` returned. That thread then woke during
        a later test that patches `commands.dev.time`, called the shared mock's
        `time.sleep`, and corrupted the test's sleep counter — the CI-only
        `test_sigint_in_final_wait_sleep` flake (observed counts 10/11/13).

        This drives the both-alive-never-ready path with REAL sleeps so the poll
        thread is guaranteed still alive when `cmd_dev` returns; the finally
        must join it. (`FakeDashboard.serve` caps at ~8s; real sleeps are fine.)
        """
        import time as real_time

        mod, ctx = self._scaffold(monkeypatch, tmp_path, [])  # both alive, never ready
        with ExitStack() as stack:
            for c in ctx:
                stack.enter_context(c)
            # Real sleeps: the poll thread must still be mid-loop when `cmd_dev`
            # returns, so a missing join is observable.
            mod.time.sleep.side_effect = real_time.sleep
            mod.cmd_dev(self._args())

        alive = [t.name for t in threading.enumerate() if "poll" in t.name and t.is_alive()]
        assert not alive, f"cmd_dev returned with its poll thread still alive: {alive}"


class TestApiOnlySignalHandling:
    """_cmd_api_only must own its spawned API on every exit path."""

    @staticmethod
    def _args():
        args = MagicMock()
        args.host = "localhost"
        args.port = 8000
        args.model = None
        return args

    @staticmethod
    def _mock_proc():
        proc = MagicMock()
        proc.stdout = io.StringIO("")
        proc.poll.return_value = None
        return proc

    @staticmethod
    def _ctx():
        return [
            patch("commands.dev._check_api_ready", return_value=False),
            patch("commands.dev._is_port_bound", return_value=False),
            patch("commands.dev.find_server_python", return_value="/usr/bin/python3"),
            patch("commands.dev.subprocess"),
            patch("commands.dev._kill_port"),
            patch("commands.dev.time"),
        ]

    @staticmethod
    def _set_budget(monkeypatch, _cmd_api_only, budget):
        """Set the budget on the module the function actually reads.

        `monkeypatch.setattr(mod, "API_STARTUP_TIMEOUT", n)` reads as correct but
        silently measures nothing when two module objects exist for one file:
        `tests/cli/conftest.py` puts `apps/cli/src` on sys.path (→ `commands.dev`),
        while root-collection files import `apps.cli.src.commands.*` (→ a second
        object, same source). Then the patched attribute and the attribute the
        loop reads are different dicts. CI caught exactly that: this test asked
        for 3 and the loop ran 10 — the neighbouring test's budget.

        Patching `_cmd_api_only.__globals__` is dict-identity-proof: it is the
        dict the loop reads, by definition.
        """
        monkeypatch.setitem(_cmd_api_only.__globals__, "API_STARTUP_TIMEOUT", budget)
        assert _cmd_api_only.__globals__["API_STARTUP_TIMEOUT"] == budget

    def test_startup_timeout_terminates_spawned_api(self, mock_log, monkeypatch):
        """Budget exhausted → the spawned uvicorn is terminated, port freed."""
        import time as real_time

        from commands.dev import _cmd_api_only

        proc = self._mock_proc()
        self._set_budget(monkeypatch, _cmd_api_only, 2)

        with ExitStack() as stack:
            subs, kp, t = (stack.enter_context(c) for c in self._ctx()[3:])
            for c in self._ctx()[:3]:
                stack.enter_context(c)
            subs.Popen.return_value = proc
            t.sleep.side_effect = lambda s: real_time.sleep(0.005)
            _cmd_api_only(self._args())

        proc.terminate.assert_called_once(), "startup timeout leaked the spawned API"
        kp.assert_called_once_with(8000)

    def test_startup_sigint_terminates_spawned_api(self, mock_log, monkeypatch):
        """A SIGINT during the wait loop runs the registered handler's cleanup."""
        import os
        import time as real_time

        from commands.dev import _cmd_api_only

        proc = self._mock_proc()
        self._set_budget(monkeypatch, _cmd_api_only, 10)
        ready_calls = {"n": 0}

        def ready(port):
            ready_calls["n"] += 1
            if ready_calls["n"] == 2:
                # first call is the reuse probe; this one is inside the wait loop
                os.kill(os.getpid(), signal.SIGINT)
            return False

        old_int = signal.getsignal(signal.SIGINT)
        old_term = signal.getsignal(signal.SIGTERM)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch("commands.dev._check_api_ready", side_effect=ready))
                for c in self._ctx()[1:3]:
                    stack.enter_context(c)
                subs, kp, t = (stack.enter_context(c) for c in self._ctx()[3:])
                subs.Popen.return_value = proc
                t.sleep.side_effect = lambda s: real_time.sleep(0.005)
                _cmd_api_only(self._args())
        finally:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)

        assert ready_calls["n"] >= 2, "wait loop never ran"
        proc.terminate.assert_called_once(), "SIGINT during wait leaked the spawned API"
        kp.assert_called_once_with(8000)

    def test_sigint_in_final_wait_sleep_frees_the_port_once(self, mock_log, monkeypatch):
        """A signal in the LAST loop iteration must not clean the claim twice.

        There is no next iteration there, so the loop exits by exhaustion and
        never reaches its top-of-loop ``if shutdown[0]: return`` — the timeout
        path then calls _cleanup a second time, after the handler already did.
        _kill_port() kills whoever holds the port *now*, not the PID we
        spawned, so the second call can take down a foreign process that bound
        the port in between.
        """
        import os
        import time as real_time

        from commands.dev import _cmd_api_only

        proc = self._mock_proc()
        budget = 3
        self._set_budget(monkeypatch, _cmd_api_only, budget)
        sleeps = {"n": 0}

        def sleep_and_signal(_seconds):
            sleeps["n"] += 1
            real_time.sleep(0.001)
            if sleeps["n"] == budget:  # final iteration: no guard follows
                os.kill(os.getpid(), signal.SIGINT)

        old_int = signal.getsignal(signal.SIGINT)
        old_term = signal.getsignal(signal.SIGTERM)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch("commands.dev._check_api_ready", return_value=False))
                for c in self._ctx()[1:3]:
                    stack.enter_context(c)
                subs, kp, t = (stack.enter_context(c) for c in self._ctx()[3:])
                subs.Popen.return_value = proc
                t.sleep.side_effect = sleep_and_signal
                _cmd_api_only(self._args())
        finally:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)

        # Threshold, not exact count: SIGINT delivery is asynchronous. After the
        # budget-th sleep queues the signal, the loop may spin a few extra
        # iterations before the handler sets shutdown[0] on a CPU-loaded runner.
        # What matters is the signal fired at-or-after the budget-th iteration
        # and the claim was freed exactly once (sibling test
        # test_startup_sigint_terminates_spawned_api uses the same >= pattern).
        assert sleeps["n"] >= budget, "wait loop ended before the signal fired"
        kp.assert_called_once_with(8000)

    def test_signal_registration_precedes_spawn_in_every_variant(self):
        """Registration must sit before the first spawn in every serve/dev path:
        an interrupt in the gap escapes to main() as a bare "Interrupted" and
        orphans the children."""
        import commands.dev as mod

        src = open(mod.__file__).read()
        for fn in ("cmd_dev", "_cmd_api_only", "_cmd_api_and_mobile"):
            part = src.split(f"def {fn}(", 1)[1]
            nxt = part.find("\ndef ")
            body = part[: nxt if nxt != -1 else len(part)]
            reg = body.find("signal.signal(signal.SIGINT")
            # Spawn seam: raw Popen, or engine.spawn_command after the
            # process-kind migration — whichever site appears first is the
            # first child spawn for this variant.
            sites = [
                i for i in (body.find("subprocess.Popen"), body.find("spawn_command")) if i != -1
            ]
            spawn = min(sites) if sites else -1
            assert reg != -1, f"{fn}: no SIGINT registration found"
            assert spawn != -1, f"{fn}: no spawn site (Popen/spawn_command) found"
            assert reg < spawn, (
                f"{fn}: SIGINT registered after spawn — an interrupt in the gap "
                "orphan-leaks the children"
            )


class TestEnsureWebNodeModules:
    """Lazily wire apps/web/node_modules in a git worktree to the main checkout.

    Regression for cosmic-tiger 2026-10-28: `slo dev` in a worktree died at
    vite.config.ts with "Cannot find module '@vitejs/plugin-react'" — the web
    app keeps a local node_modules that root-level worktree symlinks don't
    cover, so npm's walk-up from apps/web never finds it.
    """

    @staticmethod
    def _mk_main_checkout(tmp_path: Path, with_web_nm: bool = True) -> Path:
        """Fake main checkout: apps/, packages/, apps/web/node_modules with the plugin."""
        main = tmp_path / "main"
        (main / "apps" / "web").mkdir(parents=True)
        (main / "packages").mkdir()
        if with_web_nm:
            (main / "apps" / "web" / "node_modules" / "@vitejs" / "plugin-react").mkdir(
                parents=True
            )
        return main

    @staticmethod
    def _mk_worktree(tmp_path: Path, main: Path) -> Path:
        """Fake worktree: root node_modules symlinked to the main checkout's."""
        wt = tmp_path / "wt"
        (wt / "apps" / "web").mkdir(parents=True)
        (wt / "node_modules").symlink_to(main / "node_modules", target_is_directory=True)
        return wt

    def test_already_wired_is_noop(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        web_nm = main / "apps" / "web" / "node_modules"
        _ensure_web_node_modules(main)
        assert not web_nm.is_symlink()  # untouched, not re-pointed
        assert (web_nm / "@vitejs" / "plugin-react").exists()

    def test_main_checkout_without_web_nm_is_noop(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path, with_web_nm=False)
        _ensure_web_node_modules(main)
        assert not (main / "apps" / "web" / "node_modules").exists()

    def test_worktree_missing_dir_gets_symlink(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        wt = self._mk_worktree(tmp_path, main)
        _ensure_web_node_modules(wt)
        wired = wt / "apps" / "web" / "node_modules"
        assert wired.is_symlink()
        assert wired.resolve() == (main / "apps" / "web" / "node_modules").resolve()

    def test_worktree_cache_only_dir_replaced(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        wt = self._mk_worktree(tmp_path, main)
        cache_only = wt / "apps" / "web" / "node_modules" / ".vite" / "deps"
        cache_only.mkdir(parents=True)
        _ensure_web_node_modules(wt)
        wired = wt / "apps" / "web" / "node_modules"
        assert wired.is_symlink()
        assert wired.resolve() == (main / "apps" / "web" / "node_modules").resolve()

    def test_worktree_foreign_content_aborts(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        wt = self._mk_worktree(tmp_path, main)
        foreign = wt / "apps" / "web" / "node_modules" / "left-pad"
        foreign.mkdir(parents=True)
        _ensure_web_node_modules(wt)
        wired = wt / "apps" / "web" / "node_modules"
        assert not wired.is_symlink()  # never delete content we didn't create
        assert foreign.exists()

    def test_git_fallback_detects_worktree(self, tmp_path, mock_log, monkeypatch):
        """Worktree without a root node_modules symlink — detected via git."""
        import subprocess

        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        (main / ".git").mkdir()
        (main / "pyproject.toml").write_text("[project]\nname='x'\n")
        wt = tmp_path / "wt-git"
        wt.mkdir()
        (wt / "apps" / "web").mkdir(parents=True)

        def fake_run(cmd, **kwargs):
            if cmd[:3] == ["git", "-C", str(wt)] and "worktree" in cmd:
                out = f"worktree {main}\nHEAD aaa\n\nworktree {wt}\nHEAD bbb\ndetached\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out)
            return subprocess.CompletedProcess(cmd, 1, stdout="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        _ensure_web_node_modules(wt)
        wired = wt / "apps" / "web" / "node_modules"
        assert wired.is_symlink()
        assert wired.resolve() == (main / "apps" / "web" / "node_modules").resolve()

    def test_not_a_worktree_without_web_nm_is_noop(self, tmp_path, mock_log, monkeypatch):
        """No symlink, git says we ARE the main checkout — leave everything alone."""
        import subprocess

        from commands.dev import _ensure_web_node_modules

        root = self._mk_main_checkout(tmp_path, with_web_nm=False)
        (root / ".git").mkdir()

        def fake_run(cmd, **kwargs):
            if "worktree" in cmd:
                out = f"worktree {root}\nHEAD aaa\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out)
            return subprocess.CompletedProcess(cmd, 1, stdout="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        _ensure_web_node_modules(root)
        assert not (root / "apps" / "web" / "node_modules").exists()

    def test_dangling_symlink_replaced(self, tmp_path, mock_log):
        from commands.dev import _ensure_web_node_modules

        main = self._mk_main_checkout(tmp_path)
        wt = self._mk_worktree(tmp_path, main)
        dangling = wt / "apps" / "web" / "node_modules"
        dangling.symlink_to(tmp_path / "gone", target_is_directory=True)
        _ensure_web_node_modules(wt)
        assert dangling.is_symlink()
        assert dangling.resolve() == (main / "apps" / "web" / "node_modules").resolve()


@contextmanager
def _serve(*, status: int = 200, headers: dict[str, str] | None = None, seen: list | None = None):
    """A local HTTP server answering with fixed status/headers (ephemeral port)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    headers = headers or {}
    seen = seen if seen is not None else []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(dict(self.headers))
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", httpd.server_address[1], seen
    finally:
        httpd.shutdown()
        httpd.server_close()


class TestWebIdentity:
    """`X-Slo-Web-Tree`, mirrored from apps/web/vite.config.ts."""

    def test_id_is_sha256_of_the_real_web_dir(self, tmp_path):
        """The recipe the dev server stamps and the CLI must recompute."""
        import hashlib

        from devtools.tree import web_tree_id

        root = tmp_path / "checkout"
        (root / "apps" / "web").mkdir(parents=True)
        expected = hashlib.sha256(str((root / "apps" / "web").resolve()).encode()).hexdigest()[:16]
        assert web_tree_id(root) == expected

    def test_this_tree_id_is_the_package_tree(self):
        from devtools import tree

        assert tree.web_tree_id() == tree.web_tree_id(tree.package_tree())
        assert len(tree.web_tree_id()) == 16

    def test_two_checkouts_get_different_ids(self, tmp_path):
        from devtools.tree import web_tree_id

        a, b = tmp_path / "a", tmp_path / "b"
        for root in (a, b):
            (root / "apps" / "web").mkdir(parents=True)
        assert web_tree_id(a) != web_tree_id(b)


class TestCheckOurWeb:
    """Port-open is not readiness: a foreign listener must not read as ours."""

    def test_our_web_is_ready(self):
        from commands.dev import _check_our_web
        from devtools.tree import web_tree_id

        with _serve(headers={"X-Slo-Web-Tree": web_tree_id()}) as (_url, port, _seen):
            assert _check_our_web(port, web_tree_id()) is True

    def test_foreign_tree_is_not_ready(self):
        from commands.dev import _check_our_web

        with _serve(headers={"X-Slo-Web-Tree": "deadbeefdeadbeef"}) as (_url, port, _seen):
            assert _check_our_web(port, "0123456789abcdef") is False

    def test_listener_without_the_header_is_not_ready(self):
        """The relay answers data requests 200 with no header — not our SPA."""
        from commands.dev import _check_our_web

        with _serve() as (_url, port, _seen):
            assert _check_our_web(port, "0123456789abcdef") is False

    def test_nothing_listening_is_not_ready(self):
        import socket

        from commands.dev import _check_our_web

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        assert _check_our_web(port, "0123456789abcdef") is False

    def test_probe_asks_for_the_spa_shell(self):
        """Without `Accept: text/html` the relay answers data and sends no header."""
        from commands.dev import _check_our_web

        with _serve(headers={"X-Slo-Web-Tree": "abc123abc123abc1"}, seen=[]) as (
            _url,
            port,
            seen,
        ):
            _check_our_web(port, "abc123abc123abc1")
        assert seen and "text/html" in seen[0].get("Accept", "")


class TestBringUpWeb:
    """The verdict returned is the verdict shown — no upgrade to "ok"."""

    def test_never_ready_is_timeout_not_ok(self):
        import socket

        from commands.dev import _bring_up_web

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        seen: list[str] = []
        verdict = _bring_up_web(
            port, "0123456789abcdef", attempts=2, sleep=lambda _s: None, on_status=seen.append
        )
        assert verdict == "timeout"
        assert "ok" not in seen

    def test_our_web_is_ok(self):
        from commands.dev import _bring_up_web
        from devtools.tree import web_tree_id

        with _serve(headers={"X-Slo-Web-Tree": web_tree_id()}) as (_url, port, _seen):
            seen: list[str] = []
            verdict = _bring_up_web(
                port, web_tree_id(), attempts=1, sleep=lambda _s: None, on_status=seen.append
            )
        assert verdict == "ok"
        assert seen == ["waiting...", "ok"]

    def test_dead_process_is_an_error(self):
        from commands.dev import _bring_up_web

        seen: list[str] = []
        verdict = _bring_up_web(
            1,
            "0123456789abcdef",
            attempts=5,
            sleep=lambda _s: None,
            alive=lambda: False,
            on_status=seen.append,
        )
        assert verdict == "error"
        assert "ok" not in seen
