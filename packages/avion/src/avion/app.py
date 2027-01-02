"""AvionApp — avion's composed application interface for user journeys.

Avion is the user journey / usability testing package. Everything about
running journeys — the flows registry, the runner config (target URLs,
browser, cache/report paths from the environment), and the sweep itself —
is composed here behind one object, so callers (the ``avion journeys``
CLI, scripts, probes, tests) never reach into the engine internals in
:mod:`avion.journeys` directly.

Usage::

    app = AvionApp(flows_path="packages/journeys/flows.toml")
    web = app.list_flows("web")
    flow = app.get_flow("1-chat")
    await app.run_flows([flow])          # one sweep, report written
    await app.run_flow("1-chat")         # convenience for a single journey
    app.main(["--flows", "flows.toml", "--list"])   # the CLI form
    runs = app.list_runs()               # recorded runs, oldest first
    diff = app.compare_runs(runs[-1])    # latest vs previous, JSON-ready dict

Journey *definitions* stay metadata (a flows.toml — see
:func:`avion.journeys.load_flows`); this package ships no journey content,
it interprets and runs whatever registry it is given.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import avion.journeys as _engine
from avion.journeys import Flow, RunnerConfig, _http_ok


class AvionApp:
    """Composed journey-testing application: registry + config + sweep.

    Construct with a ``flows_path`` (a flows.toml registry, loaded lazily
    on first use) or pre-loaded ``flows``; both may be omitted when the
    CLI's ``--flows`` flag will supply the path in :meth:`main`. The
    runner config defaults to ``RunnerConfig.from_env()`` (``SLO_*`` env
    contract) resolved at construction time.
    """

    def __init__(
        self,
        flows_path: str | Path | None = None,
        *,
        flows: Sequence[Flow] | None = None,
        config: RunnerConfig | None = None,
    ) -> None:
        self.flows_path = flows_path
        self._flows: list[Flow] | None = list(flows) if flows is not None else None
        self.config = config if config is not None else RunnerConfig.from_env()

    # ── registry ──────────────────────────────────────────────────────

    @property
    def flows(self) -> list[Flow]:
        """All loaded flows (web + mobile), loading from flows_path once."""
        if self._flows is None:
            if not self.flows_path:
                raise ValueError(
                    "AvionApp has no flows: pass flows= or flows_path= "
                    "(or --flows to main())"
                )
            self._flows = _engine.load_flows(self.flows_path)
        return list(self._flows)

    @property
    def report_path(self) -> str:
        """Where the sweep writes its JSON report (from the runner config)."""
        return self.config.report_path

    def list_flows(self, surface: str | None = None) -> list[Flow]:
        """Flows in the registry, optionally filtered by surface (\"web\"/\"mobile\")."""
        flows = self.flows
        if surface is not None:
            flows = [f for f in flows if f.surface == surface]
        return flows

    def get_flow(self, flow_id: str) -> Flow:
        """The flow with ``flow_id`` across all surfaces (KeyError if absent)."""
        return _engine.get_flow(self.flows, flow_id)

    # ── execution ─────────────────────────────────────────────────────

    async def run_flows(
        self,
        flows: Sequence[Flow] | None = None,
        *,
        headed: bool = False,
        strict_errors: bool = False,
        record: bool = False,
    ) -> int:
        """Run flows against the configured live stack; return exit code.

        With no argument, runs the web flows of the app's registry (mobile
        flows have no live steps). The JSON report is written to
        :attr:`report_path` as flows complete.
        """
        selected = list(flows) if flows is not None else self.list_flows("web")
        return await _engine.run_flows(
            selected,
            headed=headed,
            strict_errors=strict_errors,
            record=record,
            config=self.config,
        )

    async def run_flow(self, flow_id: str, **kwargs: Any) -> int:
        """Run one journey by id (looked up across all surfaces)."""
        return await self.run_flows([self.get_flow(flow_id)], **kwargs)

    # ── recorded runs ─────────────────────────────────────────────────

    def list_runs(self) -> list[Path]:
        """Recorded run dirs in the runs root (``SLO_JOURNEY_RUNS``), oldest first."""
        from avion.recording.compare import list_runs as _list_runs

        return _list_runs()

    def compare_runs(
        self, new_run: str | Path, old_run: str | Path | None = None
    ) -> dict[str, Any]:
        """Diff a recorded run against the previous one (or an explicit dir).

        Returns the JSON-ready comparison (per-flow status transitions,
        step diffs, screenshot diffs — see ``avion.recording.compare``).
        With ``old_run`` omitted, the newest other recorded run is used;
        raises ``ValueError`` when there is none.
        """
        from avion.recording.compare import compare_runs as _compare_runs

        new = Path(new_run)
        if old_run is None:
            others = [p for p in self.list_runs() if p != new]
            if not others:
                raise ValueError(f"no previous recorded run to compare {new.name} against")
            old = others[-1]
        else:
            old = Path(old_run)
        return _compare_runs(old, new).to_dict()

    # ── CLI ───────────────────────────────────────────────────────────

    def main(self, argv: list[str] | None = None) -> int:
        """CLI for metadata-defined journeys: ``avion journeys --flows flows.toml``.

        ``--flows`` on the command line selects the registry only when the
        app was not constructed with pre-loaded flows (programmatic flows
        win, matching the historical ``journeys_main`` contract). Only web
        flows run live; ``--list`` prints them.
        """
        ap = argparse.ArgumentParser(
            prog="avion journeys",
            description="Run metadata-defined user journeys against a live stack.",
        )
        ap.add_argument("--flows", help="path to a flows.toml registry file")
        ap.add_argument("--flow", action="append", help="run only these flow ids (repeatable)")
        ap.add_argument("--list", action="store_true", help="list flow ids and exit")
        ap.add_argument("--headed", action="store_true", help="show the browser window")
        ap.add_argument("--strict-errors", action="store_true", help="fail on console/network errors")
        ap.add_argument(
            "--record",
            action="store_true",
            help="record steps+screenshots into a run dir and diff vs the previous run",
        )
        args = ap.parse_args(argv)

        if self._flows is None and args.flows:
            self.flows_path = args.flows
        if self._flows is None and not self.flows_path:
            print("journeys: pass --flows PATH (a flows.toml registry file)")
            return 2
        web_flows = self.list_flows("web")

        if args.list:
            for f in web_flows:
                print(f"{f.id:14s} {f.label:32s} {f.spec}")
            return 0

        selected = web_flows
        if args.flow:
            wanted = set(args.flow)
            selected = [f for f in web_flows if f.id in wanted or f.id.split("-", 1)[-1] in wanted]
            if not selected:
                print(f"no flows match {sorted(wanted)}")
                return 2

        if not _http_ok(f"{self.config.api_url}/health"):
            print(f"API not reachable at {self.config.api_url}/health — start the API first")
            return 2
        if not _http_ok(f"{self.config.web_url}/"):
            print(f"web not reachable at {self.config.web_url}/ — start the web server first")
            return 2

        return asyncio.run(
            self.run_flows(
                selected,
                headed=args.headed,
                strict_errors=args.strict_errors,
                record=args.record,
            )
        )


__all__ = ["AvionApp"]
