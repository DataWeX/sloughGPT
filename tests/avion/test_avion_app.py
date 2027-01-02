"""avion.app.AvionApp: the composed app interface over the journeys engine.

AvionApp bundles a flows.toml registry + RunnerConfig + the live sweep
behind one object. These tests pin that composition (registry access,
surface filtering, run delegation, CLI) without a browser: the sweep
engine (``avion.journeys.run_flows``) is monkeypatched where the app
delegates to it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from avion.app import AvionApp
from avion.journeys import RunnerConfig, load_flows

_REGISTRY = (
    '[[flows]]\n'
    'id = "1-chat"\nlabel = "Chat"\nurl = "/chat"\n'
    'spec = "### 1. Chat That Remembers Me"\nowner = "web lane"\n\n'
    '[[flows]]\n'
    'id = "0-home"\nlabel = "Home"\nurl = "/"\n'
    'spec = "## Navigation & Layout (Plain English)"\n\n'
    '[[flows]]\n'
    'id = "m1-organize"\nlabel = "Organize"\nurl = ""\n'
    'spec = "### Mobile: Organize"\nsurface = "mobile"\n'
)


@pytest.fixture()
def flows_path(tmp_path):
    path = tmp_path / "flows.toml"
    path.write_text(_REGISTRY, encoding="utf-8")
    return path


def test_app_loads_registry_and_filters_surfaces(flows_path):
    app = AvionApp(flows_path=flows_path)
    assert [f.id for f in app.list_flows()] == ["1-chat", "0-home", "m1-organize"]
    assert [f.id for f in app.list_flows("web")] == ["1-chat", "0-home"]
    assert [f.id for f in app.list_flows("mobile")] == ["m1-organize"]
    assert [f.id for f in app.flows] == ["1-chat", "0-home", "m1-organize"]


def test_app_get_flow_hit_and_miss(flows_path):
    app = AvionApp(flows_path=flows_path)
    assert app.get_flow("m1-organize").surface == "mobile"  # all surfaces
    with pytest.raises(KeyError):
        app.get_flow("nope")


def test_app_preset_flows_need_no_path(flows_path):
    app = AvionApp(flows=load_flows(flows_path))
    assert app.get_flow("1-chat").label == "Chat"


def test_app_without_flows_or_path_errors_only_on_use():
    app = AvionApp()  # construction is lazy; --flows may still arrive via main()
    with pytest.raises(ValueError, match="no flows"):
        _ = app.flows


def test_report_path_reflects_config():
    config = RunnerConfig(report_path="/tmp/custom-report.json")
    assert AvionApp(flows=[], config=config).report_path == "/tmp/custom-report.json"


def _capture_engine(monkeypatch):
    calls: dict = {}

    async def fake_run_flows(flows, headed=False, strict_errors=False, record=False, config=None):
        calls["flows"] = list(flows)
        calls["headed"] = headed
        calls["strict_errors"] = strict_errors
        calls["record"] = record
        calls["config"] = config
        return 7

    monkeypatch.setattr("avion.journeys.run_flows", fake_run_flows)
    return calls


def test_run_flows_defaults_to_web_and_passes_app_config(flows_path, monkeypatch):
    calls = _capture_engine(monkeypatch)
    app = AvionApp(flows_path=flows_path)

    rc = asyncio.run(app.run_flows(headed=True))

    assert rc == 7
    assert [f.id for f in calls["flows"]] == ["1-chat", "0-home"]  # web only
    assert calls["headed"] is True
    assert calls["strict_errors"] is False
    assert calls["record"] is False
    assert calls["config"] is app.config


def test_run_flows_explicit_selection_passes_through(flows_path, monkeypatch):
    calls = _capture_engine(monkeypatch)
    app = AvionApp(flows_path=flows_path)
    flow = app.get_flow("1-chat")

    asyncio.run(app.run_flows([flow], strict_errors=True, record=True))

    assert calls["flows"] == [flow]
    assert calls["strict_errors"] is True
    assert calls["record"] is True


def test_run_flow_by_id(flows_path, monkeypatch):
    calls = _capture_engine(monkeypatch)
    app = AvionApp(flows_path=flows_path)

    asyncio.run(app.run_flow("0-home"))

    assert [f.id for f in calls["flows"]] == ["0-home"]


def test_main_list_needs_no_browser(flows_path, capsys):
    app = AvionApp(flows_path=flows_path)
    assert app.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "1-chat" in out and "0-home" in out
    assert "m1-organize" not in out  # --list prints web flows only


def test_main_flows_flag_selects_registry(flows_path, capsys):
    assert AvionApp().main(["--flows", str(flows_path), "--list"]) == 0
    assert "1-chat" in capsys.readouterr().out


def test_main_without_any_flows_returns_2(capsys):
    assert AvionApp().main(["--list"]) == 2
    assert "--flows" in capsys.readouterr().out


def test_package_root_exports_app_interface():
    import avion

    assert avion.AvionApp is AvionApp
    for name in ("Flow", "RunnerConfig", "build_steps", "get_flow", "load_flows", "run_flows"):
        assert hasattr(avion, name), f"avion root must export {name}"
    assert "AvionApp" in avion.__all__


# ── recorded runs: listing + comparison through the app ─────────────────────


def _make_run(root: Path, run_id: str, flow_id: str, step_status: str) -> Path:
    """Minimal recorded run dir: run.json + one flow's result.json (no shots)."""
    run = root / run_id
    (run / flow_id).mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"id": run_id}), encoding="utf-8")
    (run / flow_id / "result.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "steps": [{"name": "goto /", "status": step_status, "duration_ms": 1.0}],
            }
        ),
        encoding="utf-8",
    )
    return run


@pytest.fixture()
def runs_root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("SLO_JOURNEY_RUNS", str(root))
    return root


def test_list_runs_oldest_first_skips_non_runs(runs_root):
    _make_run(runs_root, "2026-01-01T00-00-00", "0-home", "passed")
    _make_run(runs_root, "2026-01-02T00-00-00", "0-home", "passed")
    (runs_root / "scratch").mkdir()  # no run.json -> not a recorded run

    app = AvionApp(flows=[])
    assert [p.name for p in app.list_runs()] == [
        "2026-01-01T00-00-00",
        "2026-01-02T00-00-00",
    ]


def test_compare_runs_defaults_to_previous_run(runs_root):
    _make_run(runs_root, "2026-01-01T00-00-00", "0-home", "passed")
    new = _make_run(runs_root, "2026-01-02T00-00-00", "0-home", "failed")

    result = AvionApp(flows=[]).compare_runs(new)

    assert result["old"] == "2026-01-01T00-00-00"
    assert result["new"] == "2026-01-02T00-00-00"
    assert result["changed"] is True
    [flow] = result["flows"]
    assert flow["flow"] == "0-home"
    assert flow["old_status"] == flow["new_status"] == "passed"
    assert flow["changed"] is True  # the step flipped passed -> failed
    assert [(s["kind"], s["detail"]) for s in flow["steps"]] == [("status", "passed -> failed")]


def test_compare_runs_explicit_old_run(runs_root):
    old = _make_run(runs_root, "2026-01-01T00-00-00", "0-home", "passed")
    new = _make_run(runs_root, "2026-01-02T00-00-00", "0-home", "passed")

    result = AvionApp(flows=[]).compare_runs(new, old)

    assert result["changed"] is False  # identical runs


def test_compare_runs_without_previous_raises(runs_root):
    only = _make_run(runs_root, "2026-01-01T00-00-00", "0-home", "passed")

    with pytest.raises(ValueError, match="no previous recorded run"):
        AvionApp(flows=[]).compare_runs(only)
