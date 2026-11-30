"""Shell `mole` command — flag parity with POST /mole/run (card 20261122_153256).

The API half landed first (MoleRunBody: window_s + skip). This pins the shell
projection: same vocabulary, same bounds, same known-probe allowlist, local
dispatch mirroring the remote contract, zero new endpoints (boundary ladder
rung 2).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from domain.shell._internal import local_api
from domain.shell._internal.cmds import discover


class _FakeSpinner:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeConsole:
    def __init__(self):
        self.lines: list[str] = []
        self.json_payloads: list[object] = []

    def spinner(self, message=""):
        self.lines.append(f"spinner:{message}")
        return _FakeSpinner()

    def status(self, kind, message, detail=""):
        self.lines.append(f"{kind}:{message}")

    def note(self, message):
        self.lines.append(f"note:{message}")

    def kvlist(self, items, indent=2):
        self.lines.extend(f"{k}={v}" for k, v in items)

    def json(self, data, indent=2):
        self.json_payloads.append(data)


class _FakeApi:
    def __init__(self, result=None):
        self.result = result if result is not None else {"report": {"overall": "ok"}}
        self.calls: list[tuple[str, dict]] = []

    def mole_report(self):
        self.calls.append(("report", {}))
        return self.result

    def mole_run(self, **kwargs):
        self.calls.append(("run", kwargs))
        return self.result


@pytest.fixture
def mole_mod():
    return discover()["mole"]._mod or __import__(
        "domain.shell._internal.cmds.mole", fromlist=["run"]
    )


class TestDiscoveryAndDeclaration:
    def test_mole_is_discoverable(self):
        assert "mole" in discover()

    def test_flags_declared_once_in_docstring(self, mole_mod):
        doc = mole_mod.run.__doc__ or ""
        for flag in ("--report", "--json", "--window", "--skip"):
            assert flag in doc, f"{flag} missing from the one declaration"


class TestCommandView:
    def test_default_runs_light_probes_with_spinner(self, mole_mod, monkeypatch):
        monkeypatch.setattr(mole_mod, "_summary_lines", lambda report: ["mole: overall OK"])
        out, api = _FakeConsole(), _FakeApi()
        code = mole_mod.run([], out, api, {})

        assert code == 0
        assert api.calls == [("run", {"window_s": None, "skip": []})]
        assert any(line.startswith("spinner:") for line in out.lines)
        assert any("mole: overall OK" in line for line in out.lines)

    def test_flags_reach_the_contract(self, mole_mod, monkeypatch):
        monkeypatch.setattr(mole_mod, "_summary_lines", lambda report: ["ok"])
        out, api = _FakeConsole(), _FakeApi()
        code = mole_mod.run(
            ["--window", "12.5", "--skip", "sse", "--skip", "journey"], out, api, {}
        )

        assert code == 0
        assert api.calls == [("run", {"window_s": 12.5, "skip": ["sse", "journey"]})]

    def test_report_is_read_only(self, mole_mod, monkeypatch):
        monkeypatch.setattr(mole_mod, "_summary_lines", lambda report: ["stored"])
        out, api = _FakeConsole(), _FakeApi()
        code = mole_mod.run(["--report"], out, api, {})

        assert code == 0
        assert [name for name, _ in api.calls] == ["report"]
        assert any("stored" in line for line in out.lines)

    def test_json_emits_the_raw_contract(self, mole_mod):
        out, api = _FakeConsole(), _FakeApi({"report": {"overall": "ok"}, "path": "/tmp/r"})
        code = mole_mod.run(["--json", "--report"], out, api, {})

        assert code == 0
        assert out.json_payloads == [api.result]

    @pytest.mark.parametrize("window", ["0", "301", "abc"])
    def test_window_matches_api_bounds(self, mole_mod, window):
        out, api = _FakeConsole(), _FakeApi()
        code = mole_mod.run(["--window", window], out, api, {})
        assert code == 2
        assert api.calls == []
        assert any("window" in line for line in out.lines)

    def test_unknown_probe_refused_before_a_run(self, mole_mod):
        out, api = _FakeConsole(), _FakeApi()
        code = mole_mod.run(["--skip", "telepathy"], out, api, {})
        assert code == 2
        assert api.calls == []
        assert any("telepathy" in line for line in out.lines)


class TestTransportSeam:
    def test_shell_commands_call_the_projected_paths(self):
        from domain.shell._internal.commands import ShellCommands

        rc = MagicMock(return_value={"status": "success", "data": {"report": {}}})
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("domain.shell._internal.commands._api_get", rc)
            assert ShellCommands.mole_report() == {"report": {}}
            rc.assert_called_once_with("/mole/report")

        rp = MagicMock(return_value={"status": "success", "data": {"report": {}}})
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("domain.shell._internal.commands._api_post", rp)
            assert ShellCommands.mole_run(window_s=9.0, skip=["sse"]) == {"report": {}}
            rp.assert_called_once_with("/mole/run", {"window_s": 9.0, "skip": ["sse"]})

    def test_local_report_route_mirrors_api(self, monkeypatch):
        monkeypatch.setattr(local_api, "default_report_path", lambda: "/tmp/mole-report.json")
        monkeypatch.setattr(
            local_api,
            "read_report",
            lambda path: ({"overall": "ok"}, 1.5),
        )
        result = local_api.dispatch_get("/mole/report")

        assert result["status"] == "success"
        assert result["data"] == {
            "report": {"overall": "ok"},
            "path": "/tmp/mole-report.json",
            "age_s": 1.5,
        }

    def test_local_run_route_forwards_params_and_never_sweeps(self, monkeypatch):
        captured = {}

        class _Report:
            def to_dict(self):
                return {"overall": "ok"}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return _Report()

        monkeypatch.setattr(local_api, "run_mole", fake_run)
        result = local_api.dispatch_post("/mole/run", {"window_s": 12.0, "skip": ["sse"]})

        assert captured == {
            "run_sweep": False,
            "window_s": 12.0,
            "skip": ("sse",),
            "write": True,
        }
        assert result == {"status": "success", "data": {"report": {"overall": "ok"}}}

    def test_local_run_validates_like_the_api(self, monkeypatch):
        def fake_run(**_kwargs):
            raise AssertionError("invalid body must not reach the domain")

        monkeypatch.setattr(local_api, "run_mole", fake_run)
        bad_window = local_api.dispatch_post("/mole/run", {"window_s": 0})
        bad_probe = local_api.dispatch_post("/mole/run", {"skip": ["telepathy"]})

        assert bad_window["status"] == "error"
        assert bad_probe["status"] == "error"


def test_report_contract_is_still_one_descriptor():
    """Both projections keep the API's optional-body shape; no new route."""
    from apps.api.server.routers.mole import MoleRunBody

    body = MoleRunBody(window_s=9, skip=["sse"])
    assert body.window_s == 9
    assert body.skip == ["sse"]
