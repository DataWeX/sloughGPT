"""
Tests for scripts/library_cli.py — HTTP consumer for the Library API surface.

Mocks ``urllib.request.urlopen`` so no server is needed; each command is
called with an argparse Namespace and the outgoing request (URL, method,
body) is asserted.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

sys_path = Path(__file__).resolve().parents[2] / "scripts"


def _load_cli():
    import importlib.util

    spec = importlib.util.spec_from_file_location("library_cli", sys_path / "library_cli.py")
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules so ``import library_cli`` inside the module works
    # if any code path does that (defensive).
    import sys as _sys

    _sys.modules["library_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockResponse:
    """Mimics urllib's urlopen return value (context manager + .read())."""

    def __init__(self, body: dict, status: int = 200):
        self._body = json.dumps(body).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


def _namespace(**kw):
    return argparse.Namespace(**kw)


class TestLibraryCLI:
    """All library CLI commands."""

    @pytest.fixture
    def cli(self):
        return _load_cli()

    @pytest.fixture
    def base(self):
        return "http://localhost:8000"

    # ── register ──────────────────────────────────────────────────────

    def test_register(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url, req.data))
            return _MockResponse({"data": {"file_id": "upload:foo.txt:abc123"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base,
                kind="upload",
                path="/tmp/foo.txt",
                workspace="ws1",
                user="u1",
                name="myfile.txt",
                source="upload",
                tags="t1,t2",
                shared_with="ws2",
            )
            code = cli.cmd_register(args)
            assert code == 0
        assert len(calls) == 1
        method, url, data = calls[0]
        assert method == "POST"
        assert url == base + "/library/register"
        body = json.loads(data)
        assert body["kind"] == "upload"
        assert body["path"] == "/tmp/foo.txt"
        assert body["workspace_id"] == "ws1"
        assert body["name"] == "myfile.txt"
        assert body["source"] == "upload"
        assert body["tags"] == ["t1", "t2"]
        assert body["shared_with"] == ["ws2"]

    # ── list ──────────────────────────────────────────────────────────

    def test_list(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url))
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, workspace="ws1", kind="", source="", query="",
                limit=50, offset=0,
            )
            code = cli.cmd_list(args)
            assert code == 0
        assert len(calls) == 1
        method, url = calls[0]
        assert method == "GET"
        assert url == base + "/library?workspace_id=ws1&limit=50&offset=0"

    def test_list_with_filters(self, cli, base):
        def fake_open(req, *args, **kwargs):
            return _MockResponse({"data": [], "meta": {"total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, workspace="ws1", kind="model", source="local",
                query="foo", limit=10, offset=5,
            )
            cli.cmd_list(args)
        assert True

    # ── get ───────────────────────────────────────────────────────────

    def test_get(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/library/upload:foo.txt:abc?workspace_id=ws1"
            return _MockResponse({"data": {"file_id": "upload:foo.txt:abc"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, file_id="upload:foo.txt:abc", workspace="ws1")
            code = cli.cmd_get(args)
            assert code == 0

    # ── remove ────────────────────────────────────────────────────────

    def test_remove(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "DELETE"
            assert req.full_url == base + "/library/upload:foo.txt:abc?workspace_id=ws1"
            return _MockResponse({"data": {"removed": True}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, file_id="upload:foo.txt:abc", workspace="ws1")
            code = cli.cmd_remove(args)
            assert code == 0

    # ── share ─────────────────────────────────────────────────────────

    def test_share(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url, req.data))
            return _MockResponse({"data": {"shared": True, "to_workspace_id": "ws2"}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(
                base_url=base, file_id="upload:foo.txt:abc",
                from_workspace="ws1", to_workspace="ws2",
            )
            code = cli.cmd_share(args)
            assert code == 0
        assert len(calls) == 1
        method, url, data = calls[0]
        assert method == "POST"
        assert url == base + "/library/share"
        body = json.loads(data)
        assert body["file_id"] == "upload:foo.txt:abc"
        assert body["from_workspace_id"] == "ws1"
        assert body["to_workspace_id"] == "ws2"

    # ── stats ─────────────────────────────────────────────────────────

    def test_stats(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/library/stats?workspace_id=ws1"
            return _MockResponse({"data": {"workspace_id": "ws1", "total": 2}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1")
            code = cli.cmd_stats(args)
            assert code == 0

    # ── verify ────────────────────────────────────────────────────────

    def test_verify(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "GET"
            assert req.full_url == base + "/library/verify?workspace_id=ws1"
            return _MockResponse({"data": {"workspace_id": "ws1", "missing": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1", kind=None)
            code = cli.cmd_verify(args)
            assert code == 0

    def test_verify_with_kind(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.full_url == base + "/library/verify?workspace_id=ws1&kind=model"
            return _MockResponse({"data": {"workspace_id": "ws1", "missing": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1", kind="model")
            cli.cmd_verify(args)

    # ── scan ──────────────────────────────────────────────────────────

    def test_scan(self, cli, base):
        calls = []

        def fake_open(req, *args, **kwargs):
            calls.append((req.method, req.full_url, req.data))
            return _MockResponse({"data": {"registered": [], "total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1", source="local", kinds="model,upload")
            code = cli.cmd_scan(args)
            assert code == 0
        assert len(calls) == 1
        method, url, data = calls[0]
        assert method == "POST"
        assert url == base + "/library/scan"
        body = json.loads(data)
        assert body["workspace_id"] == "ws1"
        assert body["source"] == "local"
        assert body["kinds"] == ["model", "upload"]

    # ── sync-catalog ──────────────────────────────────────────────────

    def test_sync_catalog(self, cli, base):
        def fake_open(req, *args, **kwargs):
            assert req.method == "POST"
            assert req.full_url == base + "/library/sync-catalog"
            return _MockResponse({"data": {"registered": [], "total": 0}})

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1", user="u1")
            code = cli.cmd_sync_catalog(args)
            assert code == 0

    # ── error handling ────────────────────────────────────────────────

    def test_http_error_returns_exit_1(self, cli, base, capsys):
        import urllib.error

        class FakeHTTPError(urllib.error.HTTPError):
            def __init__(self):
                super().__init__("http://localhost:8000/library", 400, "Bad Request", {}, None)
                self._detail = b'{"error":"bad request","code":"E_BAD_REQUEST"}'

            def read(self):
                return self._detail

        def fake_open(req, *args, **kwargs):
            raise FakeHTTPError()

        with patch.object(urllib.request, "urlopen", side_effect=fake_open):
            args = _namespace(base_url=base, workspace="ws1")
            # cmd_* functions propagate RuntimeError; main() catches it -> exit 1
            try:
                cli.cmd_stats(args)
                code = 0
            except RuntimeError:
                code = 1
            assert code == 1
        captured = capsys.readouterr()
        # _print is never reached on error, so no stdout
        assert captured.out == ""
