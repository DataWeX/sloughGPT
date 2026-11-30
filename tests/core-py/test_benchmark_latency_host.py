"""Host-snapshot instrumentation for ``scripts/benchmark_latency.py``.

Card 20261102_001616 recorded a ~5.6x latency "regression" that turned out to
be a host artefact: governor ``powersave`` held all eight cores at ~800 MHz
(max 4100 MHz) under load ~21, while the inference path was byte-identical.
These tests pin the fields that make that visible, so a throttled box can
never again read as a code regression.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_module():
    path = ROOT / "scripts" / "benchmark_latency.py"
    spec = importlib.util.spec_from_file_location("benchmark_latency_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bl = _load_module()


def test_read_sysfs_int_parses_and_tolerates_garbage(tmp_path):
    good = tmp_path / "freq"
    good.write_text("800000\n")
    assert bl._read_sysfs_int(good) == 800000

    assert bl._read_sysfs_int(tmp_path / "missing") is None

    bad = tmp_path / "bad"
    bad.write_text("not-a-number")
    assert bl._read_sysfs_int(bad) is None


def test_host_snapshot_carries_clock_share_when_cpufreq_is_exposed():
    snap = bl._host_snapshot()

    if "cpu_mhz_mean" not in snap:
        pytest.skip("cpufreq is not exposed on this host")

    assert 0 < snap["cpu_pct_of_max"] <= 100
    assert snap["cpu_mhz_mean"] <= snap["cpu_boost_mhz"]
    assert isinstance(snap["cpu_governor"], str) and snap["cpu_governor"]
