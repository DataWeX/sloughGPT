"""
Latency benchmark: measures inference speed and compares against a stored baseline.

Usage:
    python scripts/benchmark_latency.py          # run and compare to baseline
    python scripts/benchmark_latency.py --update  # update baseline
    python scripts/benchmark_latency.py --ci      # exit non-zero if regression >20%
    python scripts/benchmark_latency.py --url http://localhost:8010  # target another server
    python scripts/benchmark_latency.py --json-out run.json  # dump metrics for
        `benchmark_results.py record --kind latency --json-file run.json`
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

BASELINE_FILE = Path("data/benchmark_latency_baseline.json")
SAMPLE_PROMPTS = [
    "hello world",
    "what is the meaning of life",
    "tell me a story about a cat",
    "how does machine learning work",
    "write a poem about winter",
]

# Mirror of /chat's rate limit (apps/api/server/infrastructure/
# rate_limit_middleware.py: RATE_LIMIT_REQUESTS per RATE_LIMIT seconds —
# 10 req / 60 s at time of writing). Spacing must stay comfortably UNDER
# that budget: the pre-spacing version fired 15 requests back-to-back,
# requests 11+ got 429'd and silently dropped, and the survivors reported
# a fake ~8 ms min (the "rate-limit trap" recorded on card
# 20261102_001616_latency-regression-56x). Keep the margin >= 1 s.
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_S = 60.0
SPACING_S = RATE_LIMIT_WINDOW_S / RATE_LIMIT_REQUESTS + 1.0  # 7.0 s


def _host_snapshot() -> dict:
    """Host context for comparing runs — a latency number without this is
    half a data point.

    Load + memory + swap serve the 2026-11-02 regression card's leads; CPU
    clock + governor serve the one that falsified it: on 2026-11-30 the box
    sat at ~800 MHz on every core (governor ``powersave``, max 4100 MHz)
    under load ~21, which alone accounts for the "5.6x regression" — the
    inference path was byte-identical. Record the clock so a throttled host
    is never mistaken for a code regression again.
    """
    snap: dict = {}
    try:
        snap["load1"] = os.getloadavg()[0]
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemAvailable", "SwapTotal", "SwapFree"):
                snap[key + "_kB"] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    snap.update(_cpu_clock_snapshot())
    return snap


def _read_sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


CPU_ROOT = Path("/sys/devices/system/cpu")


def _cpu_clock_snapshot(root: Path = CPU_ROOT) -> dict:
    """Mean/max CPU clock (MHz) + governor, when cpufreq is exposed.

    Absent on macOS/Windows/containers without cpufreq — never fatal, just
    an absent field. ``cpu_pct_of_max`` is the headline: <50% means the
    numbers below are not comparable to a baseline measured at full clock.

    The ceiling is the **hardware** maximum (``cpuinfo_max_freq``) when it is
    exposed, not the current policy maximum (``scaling_max_freq``): on a
    boosting box (intel_pstate/HWP) ``scaling_cur_freq`` can exceed the policy
    max, which made the ratio read 131% and reddened CI (run 47332898037,
    ``test_host_snapshot_carries_clock_share_when_cpufreq_is_exposed``). The
    ratio is clamped to 100 so "at or above full clock" is the strongest
    claim a throttled box can never reach. ``cpu_boost_mhz`` is the highest
    clock we can attribute (ceiling or observed, whichever is larger), so
    ``cpu_mhz_mean <= cpu_boost_mhz`` always holds.
    """
    cur: list[int] = []
    ceilings: list[int] = []
    for cpu_dir in sorted(root.glob("cpu[0-9]*")):
        freq_dir = cpu_dir / "cpufreq"
        cur_khz = _read_sysfs_int(freq_dir / "scaling_cur_freq")
        if cur_khz is None:
            continue
        cur.append(cur_khz // 1000)
        for name in ("cpuinfo_max_freq", "scaling_max_freq"):
            max_khz = _read_sysfs_int(freq_dir / name)
            if max_khz:
                ceilings.append(max_khz // 1000)
    if not cur:
        return {}

    snap: dict = {
        "cpu_mhz_mean": round(sum(cur) / len(cur)),
        "cpu_mhz_min": min(cur),
        "cpu_mhz_max": max(cur),
    }
    governor = root / "cpu0" / "cpufreq" / "scaling_governor"
    try:
        snap["cpu_governor"] = governor.read_text().strip()
    except OSError:
        pass
    if ceilings:
        top = max(max(ceilings), max(cur))
        snap["cpu_boost_mhz"] = top
        snap["cpu_pct_of_max"] = min(100, round(100 * (sum(cur) / len(cur)) / top))
    return snap


def _first_token_ms(sse_body: str) -> float | None:
    """Read the server's first-token timestamp from a /chat done frame."""
    for line in sse_body.splitlines():
        if not line.startswith("data: "):
            continue
        try:
            frame = json.loads(line[6:])
        except ValueError:
            continue
        if not isinstance(frame, dict):
            continue
        value = (frame.get("meta") or {}).get("first_token_ms")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def measure_latency(url: str = "http://localhost:8000", runs: int = 5) -> dict:
    """Measure chat latency for sample prompts (rate-limit-safe spacing)."""
    import json as _json
    import urllib.error
    import urllib.request

    latencies = []
    ttbs = []
    first_tokens: list[float] = []
    rate_limited = 0
    for prompt in SAMPLE_PROMPTS:
        for _ in range(runs):
            payload = _json.dumps(
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 20,
                    "temperature": 0.01,
                    "session_id": f"bench-{uuid.uuid4().hex[:8]}",
                }
            ).encode()
            req = urllib.request.Request(
                f"{url}/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    # /chat is an SSE stream: urlopen returns when the
                    # HEADERS land (8-28 ms), so clocking here measures
                    # time-to-first-byte, NOT generation — drain the body
                    # to EOF first. (Found by a "98.8% improvement" run
                    # that was measuring TTFB all along.)
                    first_byte = time.perf_counter() - start
                    body = bytearray()
                    while chunk := resp.read(65536):
                        body.extend(chunk)
                latencies.append(time.perf_counter() - start)
                ttbs.append(first_byte)
                # The done frame carries the server's first-token timing —
                # TTFB only measures the header flush (~12 ms here).
                first = _first_token_ms(body.decode("utf-8", errors="replace"))
                if first is not None:
                    first_tokens.append(first)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    rate_limited += 1
                print(f"[WARN] Request failed: {e}", file=sys.stderr)
            except Exception as e:
                print(f"[WARN] Request failed: {e}", file=sys.stderr)
            # Pace to the rate-limit budget AFTER the request (its own
            # latency time is part of the window too).
            time.sleep(SPACING_S)

    if not latencies:
        return {"error": "no successful requests"}

    result = {
        "mean_ms": (sum(latencies) / len(latencies)) * 1000,
        "min_ms": min(latencies) * 1000,
        "max_ms": max(latencies) * 1000,
        "p50_ms": sorted(latencies)[len(latencies) // 2] * 1000,
        "p95_ms": sorted(latencies)[int(len(latencies) * 0.95)] * 1000,
        "sample_count": len(latencies),
        # TTFB is only the SSE header flush; first_token_ms (from the done
        # frame) is the queue+prefill+first-token split the regression needs.
        "ttfb_mean_ms": (sum(ttbs) / len(ttbs)) * 1000,
        "ttfb_max_ms": max(ttbs) * 1000,
        "timestamp": time.time(),
        "host": _host_snapshot(),
        "spacing_s": SPACING_S,
        "rate_limited": rate_limited,
    }
    if first_tokens:
        result["first_token_mean_ms"] = sum(first_tokens) / len(first_tokens)
        result["first_token_max_ms"] = max(first_tokens)
        result["first_token_samples"] = len(first_tokens)
    if rate_limited:
        # Loud, never silent: dropped samples poison the stats (429s also
        # come back FAST, which fakes a great min).
        result["error"] = f"{rate_limited} requests rate-limited (429) — stats unreliable"
    return result


def load_baseline() -> dict:
    if BASELINE_FILE.exists():
        with open(BASELINE_FILE) as f:
            return json.load(f)
    return {}


def save_baseline(data: dict):
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(BASELINE_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"[BASELINE] Saved to {BASELINE_FILE}")


def main():
    argv = sys.argv[1:]
    args = set(argv)
    update = "--update" in args
    ci_mode = "--ci" in args
    url = "http://localhost:8000"
    if "--url" in args:
        idx = argv.index("--url")
        if idx + 1 < len(argv):
            url = argv[idx + 1]
        else:
            print("[FAIL] --url requires a value", file=sys.stderr)
            sys.exit(2)

    json_out = None
    if "--json-out" in args:
        idx = argv.index("--json-out")
        if idx + 1 < len(argv):
            json_out = argv[idx + 1]
        else:
            print("[FAIL] --json-out requires a value", file=sys.stderr)
            sys.exit(2)

    print(f"[BENCH] Measuring latency against {url}...")
    result = measure_latency(url=url, runs=3)

    if json_out:
        Path(json_out).write_text(json.dumps(result, indent=2, default=str))
        print(f"[BENCH] JSON written to {json_out}")

    if "error" in result:
        print(f"[FAIL] {result['error']}")
        sys.exit(1)

    host = result.get("host") or {}
    pct = host.get("cpu_pct_of_max")
    if isinstance(pct, int) and pct < 50:
        print(
            f"[WARN] CPU at {pct}% of max clock "
            f"({host.get('cpu_mhz_mean')} MHz of {host.get('cpu_boost_mhz')} MHz, "
            f"governor={host.get('cpu_governor', '?')}, load1={host.get('load1', '?')}) "
            "— this run is NOT comparable to a full-clock baseline. "
            "Set the governor to performance/schedutil on a quiet box first.",
            file=sys.stderr,
        )

    print(f"  mean: {result['mean_ms']:.1f} ms  ({result['sample_count']} samples)")
    print(f"  min:  {result['min_ms']:.1f} ms")
    print(f"  max:  {result['max_ms']:.1f} ms")
    print(f"  p50:  {result['p50_ms']:.1f} ms")
    print(f"  p95:  {result['p95_ms']:.1f} ms")
    if "ttfb_mean_ms" in result:
        print(f"  ttfb: {result['ttfb_mean_ms']:.1f} ms mean / {result['ttfb_max_ms']:.1f} ms max")
    if "first_token_mean_ms" in result:
        print(
            f"  first token: {result['first_token_mean_ms']:.1f} ms mean / "
            f"{result['first_token_max_ms']:.1f} ms max "
            f"({result['first_token_samples']} samples)"
        )

    if update:
        save_baseline(result)
        print("[BENCH] Baseline updated")
        return

    baseline = load_baseline()
    if not baseline:
        print("[BENCH] No baseline found. Run with --update to create one.")
        return

    change = ((result["mean_ms"] - baseline["mean_ms"]) / baseline["mean_ms"]) * 100
    print(f"  vs baseline: {baseline['mean_ms']:.1f} ms → Δ{change:+.1f}%")

    if change > 20:
        print(f"[REGRESSION] {change:.1f}% slower than baseline (>20% threshold)")
        if ci_mode:
            sys.exit(1)
    elif change < -20:
        print(f"[IMPROVEMENT] {change:.1f}% faster than baseline")
    else:
        print("[OK] Within acceptable range (±20%)")


if __name__ == "__main__":
    main()
