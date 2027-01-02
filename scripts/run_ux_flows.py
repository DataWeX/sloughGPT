#!/usr/bin/env python3
"""
Run the UX_FLOWS user journeys (docs/UX_FLOWS.md) against a live stack.

Engine: avion (packages/avion, formerly voyager/arken) on Firefox — chromium
never commits navigations on this hardware.

This is a thin shim over the canonical runner ``journeys.runner`` (one runner,
one behaviour). It historically carried its own copy of the runner — which
still double-started a browser (an eager default-chromium start before the
intended backend) and drifted from the canonical fix. The body now delegates
to ``journeys.runner.main`` so the script and ``python -m journeys`` can never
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

# The ``journeys`` package src (packages/journeys/src) and avion's src (for
# the lazy ``from avion import ...`` inside the runner) — the same path setup
# this script has always provided, so behaviour is unchanged for callers that
# invoke it directly rather than via ``python -m journeys``.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    os.path.join(ROOT, "packages", "journeys", "src"),
    os.path.join(ROOT, "packages", "avion", "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from journeys.runner import main  # noqa: E402  (path setup must precede import)

if __name__ == "__main__":
    sys.exit(main())
