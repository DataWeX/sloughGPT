"""
API Routers Package
Modular API endpoints organized by feature.

All router imports are deferred to ``get_all_routers()`` to avoid pulling in
heavy dependencies (JAX, sentence-transformers, PyTorch) at module-load time.
This cuts API cold-start from ~100s to ~8s.

The list of modules comes from the generated ``routers/_manifest.py`` — add a
router by dropping the file in and running ``scripts/gen_router_manifest.py``
(no central switchyard edit, and ``--check`` fails CI when it is stale).
"""

import logging

from fastapi import APIRouter

from routers._manifest import ROUTER_MODULES

logger = logging.getLogger("slo.routers")

__all__ = [
    "ROUTER_MODULES",
    "get_all_routers",
]

_cached_routers: list[APIRouter] | None = None


def _try_import_router(module_name: str, attribute: str = "router") -> APIRouter | None:
    """Import a single router module, returning None on failure."""
    try:
        import importlib

        mod = importlib.import_module(f".{module_name}", package=__name__)
        return getattr(mod, attribute)
    except Exception:
        logger.warning("Router '%s' failed to import — skipping", module_name, exc_info=True)
        return None


def get_all_routers() -> list[APIRouter]:
    """Get all routers for main.py to include.

    Imports are deferred to first call to avoid 90s+ cold-start from
    transitive heavy imports (JAX via datasets, sentence-transformers, etc.).
    Individual router failures are caught so one broken module cannot prevent
    all other routes from registering.
    """
    global _cached_routers
    if _cached_routers is not None:
        return _cached_routers

    # Note: "health", "consciousness", "status" and "dashboard" are registered
    # directly in main.py pre-lifespan (needed during model load). Do NOT list
    # them in the manifest — scripts/gen_router_manifest.py keeps that exclusion
    # in sync with main.py's own imports.
    loaded: list[APIRouter] = []
    for name in ROUTER_MODULES:
        r = _try_import_router(name)
        if r is not None:
            loaded.append(r)

    # Routers assembled at boot outside the generated manifest. The training
    # surface lives in the ``training`` package (not ``routers/``), so the
    # manifest generator cannot see it; it used to be registered ad-hoc in
    # startup's phase-6 block, which left the contract gate's served view —
    # built from get_all_routers() — blind to /training/* (card
    # 20261121_102122). Reading them here keeps ONE source of truth for the
    # boot router set across the server, the gate and the tests, through the
    # same ``register_routers`` assembler.
    for extra in _get_extra_boot_routers():
        loaded.append(extra)

    # Cache the ASSEMBLED set, not just the manifest half: caching before the
    # extras were appended meant every caller after the first got the manifest
    # only, so a second app in the same process (two TestClient lifespans)
    # served no /training/* route at all — 404 on /training/checkpoints and
    # /training/export-text in test-root (card 20261201_082159).
    _cached_routers = loaded

    return _cached_routers


def _get_extra_boot_routers() -> list[APIRouter]:
    """Routers registered at boot outside the generated manifest (best effort).

    Deferred import: one broken extra must not take the boot down — the
    assembler skips routers that fail to import, exactly like manifest
    modules.
    """
    try:
        from training.router import router as training_router

        return [training_router]
    except Exception:
        logger.warning("Router 'training' failed to import — skipping", exc_info=True)
        return []
