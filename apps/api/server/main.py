#!/usr/bin/env python3
"""
SloughGPT Model Server — thin entry point (~240 lines).

Startup phases, middleware, exception handlers, and auth have been
extracted into the ``server/infrastructure/`` package.  This file
only handles:

  1. Python path bootstrapping (``sys.path``, ``HF_HOME``)
  2. Structured logging initialisation
  3. CORS middleware
  4. Lifespan delegating to ``StartupOrchestrator``
  5. The ``__main__`` entry point (argument parsing, uvicorn launch)

Backward-compatible re-exports are provided so existing consumers
(``from main import app``, ``from main import audit_logger`` etc.)
continue to work unchanged.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ── Path bootstrapping (must happen before any domain imports) ────────
# Script-mode entry (`python apps/api/server/main.py` — how slough-api.service
# starts) puts only this file's directory on sys.path, so the repo root is not
# importable yet and `domain` cannot be resolved. Put the root on sys.path with
# a minimal marker walk FIRST, then `find_repo_root` becomes importable and
# stays the single source of truth for `_REPO_ROOT`. Importing it before this
# point is what crash-looped slough-api for ~12h with
# `ModuleNotFoundError: No module named 'domain'` (the editable install only
# maps `apps` and `domains`, and the plural tree was deleted in 8e1a0c75c).
_HERE = Path(__file__).resolve()
for _ancestor in (_HERE, *_HERE.parents):
    if (_ancestor / "domain" / "__init__.py").is_file() and (_ancestor / "apps").is_dir():
        if str(_ancestor) not in sys.path:
            sys.path.insert(0, str(_ancestor))
        break

from domain.shared import find_repo_root, find_shared_root  # noqa: E402  (resolvable now)

_REPO_ROOT = find_repo_root(_HERE)
# Model weights are machine-local and heavy — they live in the MAIN checkout
# and are shared by every linked worktree, never copied per worktree. Using
# the worktree's own root here pointed HF_HOME at an empty
# ``<worktree>/models/hf-cache``, so a worktree saw no models at all (the
# loader failed in ~2 ms with "No .slnc or .soul file found" while 3.8 GB of
# weights sat in the main checkout).
_SHARED_ROOT = find_shared_root(_HERE)
_SERVER_ROOT = _HERE.parent
_SGLOADER_ROOT = _REPO_ROOT / "packages" / "downcraft"
_CHARGECTL_ROOT = _REPO_ROOT / "packages" / "chargectl" / "src"
_GRIB_ROOT = _REPO_ROOT / "packages" / "grib" / "src"
_JOURNEYS_ROOT = _REPO_ROOT / "packages" / "journeys" / "src"

_HF_CACHE = _SHARED_ROOT / "models" / "hf-cache"
_HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_CACHE))

for _p in (_SERVER_ROOT, _SGLOADER_ROOT, _CHARGECTL_ROOT, _GRIB_ROOT, _JOURNEYS_ROOT, _REPO_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import state as server_state  # noqa: E402

# ── Warning suppression ──────────────────────────────────────────────
warnings.filterwarnings("ignore", category=DeprecationWarning, module="urllib3")
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")

# ── Structured logging (centralized) ─────────────────────────────────
from domain.logging._internal.config import setup_logging  # noqa: E402

_log_setup = setup_logging()
logger = logging.getLogger("slo")
logger.info(
    "Logging: level=%s log_dir=%s",
    _log_setup["level"],
    _log_setup["log_dir"],
    extra={"tag": "START"},
)


# ── Config ──────────────────────────────────────────────────────────
from config import ServerConfig  # noqa: E402

cfg = ServerConfig.from_env()


# ── Lifespan ────────────────────────────────────────────────────────
_pgq_engine = None  # PGQ core infra engine instance


@asynccontextmanager
async def lifespan(app_inst: FastAPI):
    """Delegate startup phases to ``StartupOrchestrator``."""
    global _pgq_engine
    _install_stack_dump_timer()

    # Hydrate feature flags from config/feature_flags.json BEFORE any startup
    # phase reads a flag (orchestration phases and provider setup call
    # is_enabled). Without this the registry keeps code defaults and the config
    # file is dead — card 60917072. Non-fatal: a malformed/missing config logs
    # a warning and boot proceeds on defaults.
    try:
        from domain.shared._internal.feature_flags import FeatureFlags

        FeatureFlags.load_config()
    except Exception as exc:  # pragma: no cover — defensive, never block boot
        logger.warning("Feature flag config load failed (non-fatal): %s", exc)

    try:
        from infrastructure.startup import StartupOrchestrator

        profile = os.environ.get("SLO_STARTUP_PROFILE", "full")
        orch = StartupOrchestrator(app_inst, cfg, profile=profile)
        await orch.run()

        # Wire new typed config system (deferred from module level)
        try:
            from domain.infrastructure._internal.config import get_config

            _new_cfg = get_config()
            logger.info(
                "Config: %s @ %s:%d",
                _new_cfg.model.name,
                _new_cfg.server.host,
                _new_cfg.server.port,
                extra={"tag": "START"},
            )
        except Exception as exc:
            logger.warning("New config system unavailable: %s", exc, extra={"tag": "START"})

        # Start PGQ core infra engine (background thread)
        try:
            from domain.infrastructure.pugqeep import PGQ

            _pgq_engine = PGQ("sloughgpt")
            logger.info("PGQ core engine created", extra={"tag": "START"})
        except Exception as e:
            logger.warning("PGQ engine creation failed (non-fatal): %s", e, extra={"tag": "START"})

        # Start auto-trainer if SLO_AUTO_TRAIN=1
        try:
            from domain.training._internal.auto_trainer import start_auto_trainer_if_enabled

            start_auto_trainer_if_enabled()
        except Exception as e:
            logger.warning("AutoTrainer startup failed (non-fatal): %s", e, extra={"tag": "START"})

        # Auto-ingest repo docs into production RAG (if empty)
        # Moved off the critical path: importing rag_service chains through
        # rag.py → HybridRetriever and blocks the lifespan.
        from domain.infrastructure._internal.pugqeep.singleton import get_engine

        def _rag_init_and_ingest():
            try:
                from domain.cognition import get_rag_service

                _rag = get_rag_service()
                if _rag.stats().get("total_chunks", 0) == 0:
                    try:
                        _rag.auto_ingest_directory(
                            str(find_repo_root(Path(__file__).resolve())), max_files=150
                        )
                    except Exception as e:
                        logger.debug("RAG auto-ingest failed: %s", e)
            except Exception as e:
                logger.debug("RAG init skipped: %s", e)

        # Process kind (routing table in docs/plans/2026-09-20-execution-
        # consolidation.md): engine spawn is never dropped, unlike a bounded
        # FAF submit — RAG init must run.
        get_engine().spawn(_rag_init_and_ingest, name="rag-init")

        # Warm the soul index off the critical path. SloManager no longer scans
        # in __init__ (a trained .soul embeds ~41 MB of Adam optimizer state as
        # JSON — ~2.2 s per file, 11 s observed on the 2026-11-03 cold start).
        try:
            from domain.inference._internal.slo_manager import warm_soul_index_async

            warm_soul_index_async()
        except Exception as e:
            logger.debug("Soul index warm skipped: %s", e, extra={"tag": "START"})

        # Start background daemons (moved from pre-uvicorn to post-startup).
        # The feedback workflow parses/aggregates adapters before returning
        # (observed ~9 s of the 40 s cold start), so it runs on the shared
        # engine like rag-init above — background work must not gate readiness.
        get_engine().spawn(_start_feedback_workflow, name="feedback-workflow")
        _start_health_monitor()
        _start_watchdog()

        # Start idle manager if configured
        if cfg.idle_timeout_seconds > 0:
            try:
                from domain.infrastructure.model_server import get_idle_manager

                idle_mgr = get_idle_manager()
                idle_mgr._idle_timeout_s = cfg.idle_timeout_seconds
                logger.info(
                    "Idle manager active: timeout=%ss",
                    cfg.idle_timeout_seconds,
                    extra={"tag": "IDLE"},
                )
            except Exception as e:
                logger.warning("Idle manager startup failed (non-fatal): %s", e)

        # Yield to uvicorn — server is running
        try:
            Path("/tmp/slo-yield-marker").write_text(f"pre-yield {time.time()}\n")
        except OSError as e:
            logger.debug("yield marker write failed (non-fatal): %s", e)
        yield
        try:
            Path("/tmp/slo-yield-marker").write_text(f"post-yield {time.time()}\n")
        except OSError as e:
            logger.debug("yield marker write failed (non-fatal): %s", e)

        # Stop idle manager
        try:
            from domain.infrastructure.model_server import get_idle_manager

            get_idle_manager().shutdown()
        except Exception as e:
            logger.warning("Idle manager shutdown failed: %s", e)

        # Stop auto-trainer
        try:
            from domain.training._internal.auto_trainer import stop_auto_trainer

            stop_auto_trainer()
        except (ImportError, AttributeError) as e:
            logger.debug("Auto-trainer shutdown skipped: %s", e)

        # Stop PGQ engine
        if _pgq_engine is not None:
            try:
                _pgq_engine.stop()
                logger.info("PGQ engine stopped", extra={"tag": "START"})
            except Exception as e:
                logger.debug("PGQ engine shutdown skipped: %s", e)

        await orch.shutdown()
    except Exception as exc:
        logger.critical("Startup failed: %s", exc, exc_info=True)
        yield
        raise
    finally:
        _cancel_stack_dump_timer()


# fd the periodic dump writes to — a named seam so tests can capture it.
_STACK_DUMP_FD = 2
# The single dumper thread and its stop signal; install/cancel own them.
_STACK_DUMP_STOP: threading.Event | None = None
_STACK_DUMP_THREAD: threading.Thread | None = None


def _dump_thread_stacks(fd: int = _STACK_DUMP_FD) -> None:
    """Write every thread's Python stack to *fd* as one buffered write.

    ``sys._current_frames()`` runs under the GIL, and frame teardown also
    requires the GIL, so the snapshot can never observe a freed frame: the
    returned frame objects pin themselves, and each frame holds a strong
    ref to its parent (``f_back``), keeping the whole chain alive while we
    format it. The GIL is the invariant the old implementation broke.

    Replaced ``faulthandler.dump_traceback_later(interval, repeat=True)``,
    whose C-level walk of raw ``_PyInterpreterFrame`` pointers runs from a
    timer/signal context WITHOUT the GIL and races normal frame teardown.
    That race was not theoretical: slough-api SIGSEGV'd 23 times over
    2026-10-31..11-02 (every 4-14 min under load, and during idle
    startup), and all 3 retained cores died at the identical instruction —
    ``dump_frame``, ``Python/traceback.c:1259`` (``code->co_filename`` off
    a stale frame), frames #0 offset ``python3.12 + 0x1a3c7b`` each.

    Side effects:
        - one ``os.write`` to *fd* (stderr by default → journald)
    """
    frames = sys._current_frames()
    parts: list[str] = []
    for tid, frame in frames.items():
        if frame is None:
            continue
        parts.append(f"Thread 0x{tid:015x} (most recent call first):\n")
        parts.extend(traceback.format_stack(frame))
    os.write(fd, "".join(parts).encode("utf-8", "replace"))


def _stack_dump_loop(interval: float, stop: threading.Event) -> None:
    """Dump every *interval* seconds until *stop* is set; never raise."""
    while not stop.wait(interval):
        try:
            _dump_thread_stacks()
        except Exception as exc:
            logger.warning("periodic stack dump failed: %s", exc, extra={"tag": "START"})


def _install_stack_dump_timer() -> None:
    """Periodically dump all thread stacks to stderr when ``SLO_DUMP_STACKS=1``.

    Hang diagnosis aid: when a request stalls, the periodic dump shows which
    thread and source line is blocked (e.g. a sync call hogging the event
    loop). Off by default; interval configurable via ``SLO_DUMP_STACKS_INTERVAL``
    seconds (default 30).

    Runs as a Python thread instead of faulthandler's repeating timer —
    see ``_dump_thread_stacks`` for the crash this swap replaces. The
    install is idempotent: a second call stops the previous dumper first.

    Side effects:
        - starts one daemon thread writing stack dumps to stderr
    """
    global _STACK_DUMP_STOP, _STACK_DUMP_THREAD
    if os.environ.get("SLO_DUMP_STACKS", "0").lower() not in ("1", "true", "yes"):
        return
    try:
        interval = float(os.environ.get("SLO_DUMP_STACKS_INTERVAL", "30"))
        _cancel_stack_dump_timer()
        stop = threading.Event()
        thread = threading.Thread(
            target=_stack_dump_loop,
            args=(interval, stop),
            name="stack-dump",
            daemon=True,
        )
        thread.start()
        _STACK_DUMP_STOP, _STACK_DUMP_THREAD = stop, thread
        logger.info(
            "stack dump active every %ss (SLO_DUMP_STACKS=1, gil-safe)",
            interval,
            extra={"tag": "START"},
        )
    except Exception as exc:
        logger.warning("stack dump thread not installed: %s", exc, extra={"tag": "START"})


def _cancel_stack_dump_timer() -> None:
    """Stop the dumper thread installed by ``_install_stack_dump_timer``.

    Idempotent — safe to call when nothing is installed (lifespan's
    ``finally`` runs unconditionally). Joins briefly so a test or a fast
    restart never races a half-written dump.
    """
    global _STACK_DUMP_STOP, _STACK_DUMP_THREAD
    stop, thread = _STACK_DUMP_STOP, _STACK_DUMP_THREAD
    _STACK_DUMP_STOP, _STACK_DUMP_THREAD = None, None
    if stop is None or thread is None:
        return
    try:
        stop.set()
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning("stack dump thread still draining after 5s")
    except Exception as e:
        logger.warning("Stack dump cancel failed: %s", e)


# ── FastAPI application ─────────────────────────────────────────────
app = FastAPI(
    title="SloughGPT API",
    description="SloughGPT Model Inference API with HuggingFace models",
    version="1.0.0",
    docs_url="/docs",
    lifespan=lifespan,
)


@app.get("/openapi.json", include_in_schema=False)
async def export_openapi_spec():
    """Export the OpenAPI spec as JSON."""
    from fastapi.responses import JSONResponse

    return JSONResponse(content=app.openapi())


# Selective GZip compression — skips SSE streaming (text/event-stream) and
# small responses (<500 bytes). Large JSON payloads (/datasets/export,
# /training/export-text, /training/metrics) get compressed for bandwidth savings.
from infrastructure.compression import SelectiveGZipMiddleware  # noqa: E402

# Compression tuning from env (SLO_COMPRESS_MIN_BYTES / SLO_COMPRESS_MAX_BYTES /
# SLO_COMPRESS_LEVEL). Defaults keep the tuned behavior when unset.
app.add_middleware(
    SelectiveGZipMiddleware,
    minimum_size=int(os.getenv("SLO_COMPRESS_MIN_BYTES", "500")),
    maximum_size=int(os.getenv("SLO_COMPRESS_MAX_BYTES", str(8 * 1024 * 1024))),
    compresslevel=int(os.getenv("SLO_COMPRESS_LEVEL", "6")),
)

# Register structured middleware from the infrastructure package.
# NOTE: CORSMiddleware is registered LAST (after all other middleware) so it is
# outermost in the middleware stack. In Starlette, the last add_middleware() call
# wraps everything added before it. CORSMiddleware must be outermost because:
#   1. It must intercept OPTIONS preflight before any other middleware can
#      return a non-CORS response (e.g. 429 from rate limiter).
#   2. It must add Access-Control-* headers to ALL responses, including error
#      responses from inner middleware (429, 504, etc.).
# Without this, the browser sees responses without CORS headers and fires
# TypeError: NetworkError when attempting to fetch resource.
from infrastructure.middleware import register_all_middleware  # noqa: E402

register_all_middleware(app, request_timeout=cfg.request_timeout_seconds)

# Auth middleware — enforces JWT at middleware level (before CORS)
try:
    from infrastructure.auth_middleware import AuthMiddleware

    app.add_middleware(AuthMiddleware)
    logger.info("AuthMiddleware registered", extra={"op": "infra.startup"})
except Exception as exc:
    logger.warning("AuthMiddleware skipped: %s", exc, extra={"op": "infra.startup"})

# CORS must be outermost — added after all other middleware so it wraps them.
# Two rules: an explicit origin list (LAN IPs, deployed domains) plus a
# PROGRAMMATIC loopback rule — any localhost/127.0.0.1/[::1] origin on ANY
# port. The list used to be ports-only (3000, 5173, 5175, 8000), so a fresh
# dev port (5174) silently failed every fetch and SSE with
# "No Access-Control-Allow-Origin" — the browser then reported a running
# backend as dead. One regex, no per-port maintenance.
# Set SLO_CORS_LOCAL_ORIGIN_REGEX= (empty) to disable the loopback rule.
_CORS_LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "SLO_CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://localhost:5175,"
        "http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:5175,"
        "http://localhost:8000",
    ).split(","),
    allow_origin_regex=os.environ.get("SLO_CORS_LOCAL_ORIGIN_REGEX", _CORS_LOCAL_ORIGIN_REGEX),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Browsers can only read cross-origin response headers listed here.
    # request.ts:192 already reads Retry-After to honor 429 bucket resets;
    # unexposed it reads null and the client backoff (500ms/1000ms) lands
    # in the same exhausted bucket — the retry amplification from card
    # 20261119_091258. X-RateLimit-* is the rest of that header family
    # (domain/infrastructure/_internal/rate_limiter.py). Card 20261119_124725.
    expose_headers=["Retry-After", "X-RateLimit-Remaining", "X-RateLimit-Limit"],
    # Explicit so the preflight-amortization contract is documented, not
    # inherited: one OPTIONS per (origin, path, method) per 10 minutes (the
    # measured first-load preflight cost is ~22 round trips per origin and
    # zero on every load inside the window — card 342d729f).
    max_age=600,
)

# Register health/status routes IMMEDIATELY — before lifespan runs.
# During the 25-40s model loading phase, the frontend must still get
# real responses from /health, /health/startup-progress, /health/summary
# instead of connection errors.  These lightweight routers have zero
# heavy imports.
from routers.bootstrap import router as _bootstrap_router
from routers.consciousness import router as _consciousness_router
from routers.dashboard import router as _dashboard_router
from routers.health import router as _health_router
from routers.status import router as _status_router

app.include_router(_health_router)
app.include_router(_consciousness_router)
app.include_router(_status_router)
app.include_router(_dashboard_router)
app.include_router(_bootstrap_router)
# Health/status/dashboard/bootstrap routes are now registered pre-lifespan.
# _phase6_routers() skips them by checking existing route prefixes.

# Feature routers are registered by StartupOrchestrator._phase6_routers()
# during the lifespan context.  Tests that need routes without lifespan
# should import and register only the specific router they test.

# Register exception handlers.
from infrastructure.exception_handlers import register_all_handlers  # noqa: E402

register_all_handlers(app)


# ── Meta-weight manager ─────────────────────────────────────────────
_meta_weight_manager = None


def get_meta_weight_manager():
    """Lazy load meta-weight manager to avoid import issues."""
    global _meta_weight_manager
    if _meta_weight_manager is None:
        try:
            from domain.feedback import get_meta_weight_manager as _get_manager

            _meta_weight_manager = _get_manager()
        except ImportError:
            return None
    return _meta_weight_manager


# ── Backward-compatible re-exports ─────────────────────────────────
# Consumers still import from main.py (e.g. ``from main import audit_logger``).
# These symbols used to be defined inline but now live in the ``server/infrastructure/``
# package.  The re-exports below ensure zero-changes for existing callers.

from config import gen_config as gen_config_reexport  # noqa: E402

server_state.gen_config = gen_config_reexport

from infrastructure.auth import get_audit_logger, get_jwt_auth  # noqa: E402

jwt_auth = get_jwt_auth()
audit_logger = get_audit_logger()

# Security settings (kept as module-level globals for legacy imports)
from settings import get_security_settings  # noqa: E402

_sec = get_security_settings()
JWT_SECRET = _sec.jwt_secret
JWT_ALGORITHM = _sec.jwt_algorithm
JWT_EXPIRATION_HOURS = _sec.jwt_expiration_hours
VALID_API_KEYS = _sec.valid_api_keys


# ── Background daemons (callable from __main__) ─────────────────────
def _start_feedback_workflow() -> None:
    """Start the automated feedback workflow at server startup."""
    try:
        from domain.feedback import get_feedback_workflow

        auto_start = os.environ.get("SLO_AUTO_WORKFLOW", "true").lower() == "true"
        if not auto_start:
            logger.info(
                "SLO_AUTO_WORKFLOW is false; skipping workflow startup", extra={"tag": "START"}
            )
            return

        workflow = get_feedback_workflow()
        if not workflow._running:
            workflow.start()
            logger.info("Feedback workflow started automatically", extra={"tag": "START"})

        # Wire the active server model so background training has a model to
        # incrementally fine-tune on feedback (falls back to auto-train student
        # if present). No-op if no model is loaded yet.
        try:
            import state as server_state

            model = getattr(server_state, "model", None)
            tokenizer = getattr(server_state, "tokenizer", None)
            if model is not None and tokenizer is not None:
                workflow.set_model(model, tokenizer)
        except Exception as e:
            logger.debug("Feedback workflow model wiring skipped: %s", e)
    except Exception as e:
        logger.warning(
            "Failed to start feedback workflow",
            extra={"context": {"error": str(e)}, "tag": "START"},
        )


def _start_health_monitor() -> None:
    """Start the model health monitor background thread at server startup."""
    try:
        from domain.feedback._internal.model_health import get_health_monitor

        enabled = os.environ.get("SLO_HEALTH_MONITOR", "true").lower() == "true"
        if not enabled:
            logger.info(
                "SLO_HEALTH_MONITOR is false; skipping health monitor startup",
                extra={"tag": "START"},
            )
            return

        interval = int(os.environ.get("SLO_HEALTH_INTERVAL", "300"))
        monitor = get_health_monitor()
        monitor.start_auto_monitoring(interval_seconds=interval)
        logger.info(
            "Model health monitor started",
            extra={"context": {"interval_seconds": interval}, "tag": "START"},
        )
    except Exception as e:
        logger.warning(
            "Failed to start health monitor", extra={"context": {"error": str(e)}, "tag": "START"}
        )


def _start_watchdog() -> None:
    """Start the health watchdog that auto-recovers from server crashes."""
    try:
        from domain.infrastructure.watchdog import get_watchdog

        enabled = os.environ.get("SLO_WATCHDOG", "true").lower() == "true"
        if not enabled:
            logger.info("SLO_WATCHDOG is false; skipping watchdog startup", extra={"tag": "START"})
            return

        import time

        _startup_time = time.time()
        _WATCHDOG_GRACE_SECS = 120

        watchdog = get_watchdog()

        def _check_health() -> bool:
            """Quick health check — model loaded, provider registered, circuit breaker healthy."""
            try:
                if time.time() - _startup_time < _WATCHDOG_GRACE_SECS:
                    return True
                if server_state.training_active:
                    return True
                from domain.models._internal.provider import get_provider

                router = get_provider("default")
                if router is None:
                    if os.environ.get("SLO_AUTOLOAD_MODEL", ""):
                        return False
                    return True
                # Check if the underlying ModelServer's circuit breaker is open
                server = getattr(router, "_server", None)
                if server is not None:
                    cb = getattr(server, "_circuit_breaker", None)
                    if cb is not None and cb.state.value == "open":
                        return False
                    status = getattr(server, "_status", None)
                    if status is not None and status.value == "error":
                        return False
                return True
            except Exception:
                return False

        def _recover() -> bool:
            """Log-only recovery — model reload from a watchdog thread is dangerous
            (memory pressure, provider state corruption, 45s+ blocking on GIL/I/O).
            If recovery is truly needed, call /models/load manually.
            """
            logger.warning(
                "Watchdog detected %d consecutive health failures. "
                "Manual recovery required — model inference may be degraded.",
                watchdog._consecutive_failures,
                extra={"tag": "START"},
            )
            return False

        watchdog.set_health_check_fn(_check_health)
        watchdog.set_recovery_fn(_recover)
        watchdog.start(poll_interval=15, max_failures=3)
        logger.info(
            "Health watchdog started (poll=15s, max_failures=3, recovery=log-only)",
            extra={"tag": "START"},
        )
    except Exception as e:
        logger.warning("Failed to start watchdog: %s", e, extra={"tag": "START"})


# ── Entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import signal
    import subprocess

    import uvicorn

    # Ignore SIGHUP so server survives shell session close
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def _handle_uncaught_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical(
            "Unhandled exception: %s", exc_value, exc_info=(exc_type, exc_value, exc_tb)
        )

    sys.excepthook = _handle_uncaught_exception

    parser = argparse.ArgumentParser(description="SloughGPT API Server")
    parser.add_argument(
        "--reload",
        action="store_true",
        default=cfg.reload,
        help="Enable auto-reload on file changes",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind (default: from config or 8000)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        default=cfg.enable_web,
        help="(deprecated) the site is served statically by the gateway — "
        "this flag no longer spawns a Node server",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        default=False,
        help="Run as daemon (detach from terminal)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Kill existing process on port and start fresh (default: connect to existing)",
    )
    args = parser.parse_args()

    # Daemonize if requested — use subprocess to avoid fork() issues
    if args.daemon:
        import subprocess as sp

        cmd = [sys.executable, __file__]
        if args.port:
            cmd += ["--port", str(args.port)]
        if args.force:
            cmd += ["--force"]
        proc = sp.Popen(
            cmd,
            stdin=sp.DEVNULL,
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
            start_new_session=True,
        )
        logger.info("Server started as daemon (PID %s)", proc.pid)
        sys.exit(0)

    bind_port = args.port or cfg.port

    # ── Singleton gate ────────────────────────────────────────────────
    # Detect whether the port is in use.  If it is, determine whether
    # the occupant is a healthy SloughGPT server or something else.
    # Without --force: healthy server -> exit 0 (reuse); non-server -> exit 1.
    # With --force: kill everything on the port and proceed.
    import socket as _sock

    _port_open = True
    try:
        with _sock.create_connection(("127.0.0.1", bind_port), timeout=1.0):
            _port_open = False
    except (ConnectionRefusedError, OSError, TimeoutError) as e:
        logger.debug("port %s free (%s)", bind_port, e)

    if not _port_open:
        # Something is listening -- is it a SloughGPT server?
        import urllib.request as _urllib_request

        _is_server = False
        try:
            req = _urllib_request.Request(f"http://127.0.0.1:{bind_port}/health", method="GET")
            with _urllib_request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    _is_server = True
        except Exception as e:
            logger.debug("Health check on port %d failed: %s", bind_port, e)

        if _is_server and not args.force:
            logger.info(
                "Server already running on port %d -- exiting (use --force to replace)",
                bind_port,
                extra={"tag": "START"},
            )
            sys.exit(0)

        if args.force:
            try:
                pids = (
                    subprocess.check_output(
                        ["lsof", "-ti", f":{bind_port}"],
                        timeout=5,
                    )
                    .decode()
                    .strip()
                    .split()
                )
                for pid in pids:
                    if pid and pid != str(os.getpid()):
                        os.kill(int(pid), 9)
                        logger.warning(
                            "Killed process %s on port %d (--force)",
                            pid,
                            bind_port,
                            extra={"tag": "START"},
                        )
            except Exception as e:
                logger.warning("Failed to force-kill processes on port %d: %s", bind_port, e)
        elif not _is_server:
            # Port occupied by a non-server process
            try:
                pids = (
                    subprocess.check_output(
                        ["lsof", "-ti", f":{bind_port}"],
                        timeout=5,
                    )
                    .decode()
                    .strip()
                    .split()
                )
                pids = [p for p in pids if p and p != str(os.getpid())]
                if pids:
                    logger.error(
                        "Port %d occupied by process %s (not a SloughGPT server). "
                        "Use --force to kill it.",
                        bind_port,
                        ",".join(pids),
                        extra={"tag": "START"},
                    )
                    sys.exit(1)
            except Exception as e:
                logger.warning("Failed to detect processes on port %d: %s", bind_port, e)

    # Background daemons start AFTER uvicorn binds (moved from pre-uvicorn)
    # They are now started in the lifespan context below.
    logger.info(
        "Starting SloughGPT server",
        extra={"context": {"port": bind_port, "reload": args.reload}, "tag": "START"},
    )

    # Web frontend — retired from this process. The site is now a static
    # build (`npm run build:vite` → apps/web/dist-vite) served by the gateway
    # as its document root (MAN_STATIC_DIR), so the API no longer spawns Node
    # at all. Dev still runs `vite dev` (slough-web.service).
    if args.web:
        logger.warning(
            "--web is retired: build the site with 'npm run build:vite' in "
            "apps/web and let the gateway serve it (no Node spawned)",
            extra={"context": {"port": bind_port}, "tag": "START"},
        )

    uvicorn_kw: dict = {
        "app": app,
        "host": cfg.host,
        "port": bind_port,
        "log_level": cfg.log_level.lower(),
    }
    # Prefer faster event loop / HTTP parser when available.
    try:
        import uvloop  # noqa: F401

        uvicorn_kw["loop"] = "uvloop"
    except ImportError:
        logger.debug("uvloop unavailable, using uvicorn default loop")
    try:
        import httptools  # noqa: F401

        uvicorn_kw["http"] = "httptools"
    except ImportError:
        logger.debug("httptools unavailable, using uvicorn default parser")

    # Multi-worker mode requires uvicorn to own the app import string.
    if cfg.workers > 1:
        uvicorn_kw["workers"] = cfg.workers
        uvicorn_kw["app"] = "main:app"
    if args.reload:
        uvicorn_kw["reload"] = True
        uvicorn_kw["app"] = "main:app"
        uvicorn_kw["reload_includes"] = [
            "apps/api/server/**/*.py",
            "domain/**/*.py",
        ]
        uvicorn_kw["reload_excludes"] = [
            ".*/**",
            "node_modules/**",
            "__pycache__/**",
            "*.pyc",
            ".git/**",
            ".venv/**",
            "venv/**",
            "env/**",
            "build/**",
            "dist/**",
            ".next/**",
            "data/**",
            "datasets/**",
            "models/**",
            "tests/**",
            "logs/**",
            "checkpoints/**",
            "apps/web/**",
            "apps/cli/**",
        ]

    try:
        uvicorn.run(**uvicorn_kw)
    except KeyboardInterrupt:
        logger.info("Interrupted by user", extra={"tag": "START"})
    except Exception as e:
        logger.critical("Server crashed: %s", e, exc_info=True)
        sys.exit(1)
