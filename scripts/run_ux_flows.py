#!/usr/bin/env python3
"""
Run the UX_FLOWS user journeys (docs/UX_FLOWS.md) against a live stack.

Engine: avion (packages/avion, formerly voyager/arken) on Firefox — chromium
never commits navigations on this hardware.

This is a thin shim over avion's canonical journey runner
``avion.journeys.journeys_main`` (one runner, one behaviour). It historically
carried its own copy of the runner — which still double-started a browser
(an eager default-chromium start before the intended backend) and drifted
from the canonical fix. The body now delegates to ``journeys_main`` with the
in-tree metadata (``packages/journeys/flows.toml`` — journeys are data,
avion is the testing engine) so this script and
``python -m avion journeys --flows packages/journeys/flows.toml`` can never
diverge again. The documented CLI/env contract below is preserved.

Usage:
    scripts/python scripts/run_ux_flows.py                # all journeys
    scripts/python scripts/run_ux_flows.py --flow 1-chat
    scripts/python scripts/run_ux_flows.py --list
    scripts/python scripts/run_ux_flows.py --strict-errors

Env:
    SLO_WEB_URL         default http://localhost:5175
    SLO_API_URL         default http://localhost:8000
    SLO_JOURNEY_BROWSER firefox (default) | chromium
"""

from __future__ import annotations

import os
import sys

# Avion's src (for ``from avion.journeys import journeys_main``) — the same
# path setup this script has always provided, so behaviour is unchanged for
# callers that invoke it directly rather than via ``python -m avion journeys``.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "packages", "avion", "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from avion.journeys import journeys_main  # noqa: E402  (path setup must precede import)

_FLOWS_TOML = os.path.join(ROOT, "packages", "journeys", "flows.toml")

if __name__ == "__main__":
    sys.exit(journeys_main(flows_path=_FLOWS_TOML))
