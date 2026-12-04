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


def _fake_cpu(
    root: Path,
    *,
    cur_khz: int,
    scaling_max_khz: int,
    cpuinfo_max_khz: int | None,
) -> Path:
    """One cpu with a cpufreq policy dir, so the snapshot is testable off-host."""
    freq = root / "cpu0" / "cpufreq"
    freq.mkdir(parents=True)
    (freq / "scaling_cur_freq").write_text(f"{cur_khz}\n")
    (freq / "scaling_max_freq").write_text(f"{scaling_max_khz}\n")
    if cpuinfo_max_khz is not None:
        (freq / "cpuinfo_max_freq").write_text(f"{cpuinfo_max_khz}\n")
    (freq / "scaling_governor").write_text("powersave\n")
    return root


def test_cpu_clock_snapshot_uses_hardware_ceiling_not_policy_max(tmp_path):
    """intel_pstate/HWP: cur can exceed scaling_max_freq (boost). The ratio
    must use cpuinfo_max_freq and stay <= 100 (main run 47332898037: 131)."""
    root = _fake_cpu(
        tmp_path,
        cur_khz=2_600_000,
        scaling_max_khz=2_000_000,
        cpuinfo_max_khz=4_100_000,
    )
    snap = bl._cpu_clock_snapshot(root)

    assert snap["cpu_pct_of_max"] == 63  # 2600 / 4100, not 2600 / 2000
    assert snap["cpu_boost_mhz"] == 4100
    assert snap["cpu_mhz_mean"] <= snap["cpu_boost_mhz"]


def test_cpu_clock_snapshot_clamps_when_cur_exceeds_every_ceiling(tmp_path):
    root = _fake_cpu(
        tmp_path,
        cur_khz=4_200_000,
        scaling_max_khz=4_100_000,
        cpuinfo_max_khz=4_100_000,
    )
    snap = bl._cpu_clock_snapshot(root)

    assert snap["cpu_pct_of_max"] == 100
    assert snap["cpu_boost_mhz"] >= snap["cpu_mhz_mean"]


def test_cpu_clock_snapshot_without_hardware_max_falls_back_to_policy(tmp_path):
    root = _fake_cpu(
        tmp_path,
        cur_khz=800_000,
        scaling_max_khz=4_100_000,
        cpuinfo_max_khz=None,
    )
    snap = bl._cpu_clock_snapshot(root)

    assert snap["cpu_pct_of_max"] == 20
    assert snap["cpu_boost_mhz"] == 4100
