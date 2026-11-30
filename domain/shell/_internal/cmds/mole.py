"""mole — run the light probes, or read the last stored report.

Flags (one declaration, per the Command Rule):

    --report          read the stored report only; never run probes
    --json            emit the raw response contract instead of a summary
    --window N        SSE observation window in seconds (1-300, default 6)
    --skip PROBE      skip a registered probe; repeat for more than one

Default: a spinner-light run through ``POST /mole/run`` with a summary and
the report path. Both views ride the existing mole contract — zero new
endpoints (Endpoint Rule boundary ladder, rung 2).
"""

from __future__ import annotations

from ..commands import ShellCommands
from ..console import Console

help = "Run Mole light probes or read the last report"

_TOP_FINDINGS = 5


def _known_probes() -> set[str]:
    """Lazy import — the shell boots without loading the probe registry."""
    from domain.core import known_probe_names

    return set(known_probe_names())


def _parse(argv: list[str]) -> tuple[dict, str | None]:
    """Pure flag parse. Returns (params, error) — no domain imports on error."""
    params: dict = {"report": False, "json": False, "window": None, "skip": []}
    i = 0
    while i < len(argv):
        flag = argv[i]
        if flag in ("--report", "--json"):
            params[flag[2:]] = True
        elif flag in ("--window", "--skip"):
            if i + 1 >= len(argv):
                return params, f"{flag} needs a value"
            value = argv[i + 1]
            i += 1
            if flag == "--window":
                try:
                    window = float(value)
                except ValueError:
                    return params, f"--window needs a number, got {value!r}"
                if not 1 <= window <= 300:
                    return params, f"--window must be between 1 and 300, got {value!r}"
                params["window"] = window
            else:
                params["skip"].append(value)
        else:
            return params, f"unknown flag {flag!r}"
        i += 1

    skip = params["skip"]
    if skip:
        unknown = set(skip) - _known_probes()
        if unknown:
            return params, f"unknown probe(s): {', '.join(sorted(unknown))}"
    return params, None


def _summary_lines(report: dict) -> list[str]:
    """Summary-first rendering; full detail stays in the report file."""
    summary = report.get("summary") or {}
    counts = summary.get("by_severity") or {}
    lines = [
        "mole: overall {overall} — {critical} critical, {warn} warn, "
        "{info} info, {ok} ok ({total} findings)".format(
            overall=str(report.get("overall", "unknown")).upper(),
            critical=counts.get("critical", 0),
            warn=counts.get("warn", 0),
            info=counts.get("info", 0),
            ok=counts.get("ok", 0),
            total=summary.get("total", 0),
        )
    ]
    probes = report.get("probes") or []
    if probes:
        rendered = ", ".join(
            f"{p['name']}={'skipped' if p.get('ok') is None else ('ok' if p.get('ok') else 'FAILED')}"
            for p in probes
            if isinstance(p, dict)
        )
        lines.append(f"probes: {rendered}")
    interesting = [f for f in (report.get("findings") or []) if f.get("severity") != "ok"]
    for finding in interesting[:_TOP_FINDINGS]:
        lines.append(
            f"  [{str(finding.get('severity', 'info')).upper():8s}] "
            f"{finding.get('source', '?')}/{finding.get('check', '?')}: "
            f"{finding.get('message', '')}"
        )
    if len(interesting) > _TOP_FINDINGS:
        lines.append(f"  … {len(interesting) - _TOP_FINDINGS} more finding(s) in the report file")
    if not interesting:
        lines.append("  no issues — all checks nominal")
    return lines


def _failed(result: object) -> str | None:
    if not isinstance(result, dict):
        return None
    for key in ("error", "message"):
        if result.get(key) and result.get("status") != "success":
            return str(result[key])
    return None


def run(argv: list[str], out: Console, api: ShellCommands, env: dict[str, str]) -> int:
    """Run Mole light probes (default), or --report to read the stored one.

    Flags: --report (read-only), --json (raw contract), --window N (1-300s),
    --skip PROBE (repeatable). See the module docstring for the full contract.
    """
    params, error = _parse(argv)
    if error is not None:
        out.status("error", error)
        return 2

    if params["json"]:
        result = (
            api.mole_report()
            if params["report"]
            else api.mole_run(window_s=params["window"], skip=params["skip"])
        )
        out.json(result)
        return 0 if not _failed(result) else 1

    if params["report"]:
        result = api.mole_report()
    else:
        with out.spinner("Running Mole"):
            result = api.mole_run(window_s=params["window"], skip=params["skip"])

    problem = _failed(result)
    if problem is not None:
        out.status("error", problem)
        return 1

    report = result.get("report") if isinstance(result, dict) else None
    if not isinstance(report, dict):
        out.status("warn", "No Mole report yet — run 'mole' to generate one")
        return 0
    for line in _summary_lines(report):
        out.note(line)
    if isinstance(result, dict) and result.get("path"):
        out.note(f"report: {result['path']}")
    return 0
