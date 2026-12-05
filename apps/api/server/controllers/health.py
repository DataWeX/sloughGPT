"""
Health Controller - Business logic for system health
"""

import json
import logging
import time
from datetime import datetime
from typing import Any, Optional

import psutil

logger = logging.getLogger(__name__)

_health_start_time = datetime.now()


def _get_executor_stats() -> dict[str, Any] | None:
    """Get TrainingExecutor pool stats if available."""
    try:
        from domain.training import peek_training_executor

        ex = peek_training_executor()
        if ex is None:
            return None
        return {
            "active_jobs": ex.active_count(),
            "max_workers": ex._max_workers,
            "total_tracked": len(ex._jobs),
        }
    except Exception:
        logger.debug("TrainingExecutor stats unavailable", exc_info=True)
        return None


def _get_process_guard_status() -> dict[str, Any] | None:
    """Get ProcessGuard status from the ModelsController if available."""
    try:
        from controllers.models import get_models_controller

        ctrl = get_models_controller()
        return ctrl.get_process_guard_status()
    except Exception:
        logger.debug("ProcessGuard status unavailable", exc_info=True)
        return None


def _get_mps_monitor_info() -> dict[str, Any] | None:
    """Get MPS GPU memory monitor status if available."""
    try:
        from domain.infrastructure.mps_monitor import get_mps_monitor

        mon = get_mps_monitor()
        return {
            "usage": round(mon.get_usage(), 3),
            "locked_to_cpu": mon.is_locked_to_cpu(),
        }
    except Exception:
        logger.debug("MPS monitor info unavailable", exc_info=True)
        return None


def _get_model_state() -> str:
    """Explicit model lifecycle state for the health surfaces.

    Precedence: resident model → holder (``degraded``/``materialising``) →
    serving provider → ``absent``. The holder only ever contributes its two
    *in-flight* values: ``loaded`` is implied by an actual handle and
    ``absent`` is what an unload falls back to, so a stale holder value can
    never outlive the thing it describes.

    Registry entries are deliberately not consulted: models on disk are not a
    serving handle, and treating them as one is how a restart reported
    ready-with-no-provider (card 20261104_053224).
    """
    try:
        import state as server_state

        if server_state.model is not None:
            return "loaded"
        from infrastructure.model_state import get_model_state as _read_holder

        holder = _read_holder()
        if holder in ("degraded", "materialising"):
            return holder
        if server_state.provider is not None:
            return "loaded"
        return "absent"
    except Exception:
        logger.debug("Model state check failed", exc_info=True)
        return "absent"


def _is_model_loading() -> bool:
    """Check if the server is currently loading a model in the background.

    Returns True when:
    1. ModelLoader reports a load in progress (eager/manual loads), OR
    2. the lifecycle holder says weights are ``materialising`` (the lazy
       preload window).

    Uptime is no longer part of this decision (card 20261104_053224): it is
    reported as a diagnostic in ``/health/detailed`` and decides nothing.
    """
    try:
        from domain.infrastructure.model_loader import ModelLoader

        if ModelLoader.is_loading():
            return True
        return _get_model_state() == "materialising"
    except Exception:
        logger.debug("Model loading check failed", exc_info=True)
        return False


def _get_mogdb_health() -> dict[str, Any] | None:
    """Check MogDB storage health: disk usage, journal sizes, write latency."""
    try:
        from pathlib import Path

        from domain.shared import find_repo_root

        data_root = find_repo_root(Path(__file__).resolve()) / "data"
        mogdb_dirs = list(data_root.glob("*_mogdb"))

        if not mogdb_dirs:
            return {"status": "no_collections", "total_size_bytes": 0}

        total_size = 0
        journals = []
        for d in mogdb_dirs:
            for f in d.glob("*.journal.jsonl"):
                size = f.stat().st_size
                total_size += size
                journals.append({"file": str(f.relative_to(data_root)), "size_bytes": size})
            for f in d.glob("*.mogdb"):
                size = f.stat().st_size
                total_size += size

        # Write latency test: write a tiny doc and measure time
        import time

        from mogdb import MogDB

        test_path = data_root / "_health_check_mogdb"
        try:
            db = MogDB(str(test_path))
            col = db.collection("_ping")
            start = time.monotonic()
            col.insert_one({"ts": time.time()})
            elapsed_ms = (time.monotonic() - start) * 1000
            col.drop()
            db.close()
        except Exception:
            logger.debug("MogDB write latency test failed", exc_info=True)
            elapsed_ms = -1
        finally:
            import shutil

            if test_path.exists():
                shutil.rmtree(test_path, ignore_errors=True)

        # Flag if any journal > 50MB (needs compaction)
        large_journals = [j for j in journals if j["size_bytes"] > 50 * 1024 * 1024]

        return {
            "status": "ok" if not large_journals else "needs_compaction",
            "total_size_bytes": total_size,
            "collection_count": len(mogdb_dirs),
            "write_latency_ms": round(elapsed_ms, 2),
            "large_journals": large_journals,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def _is_app_ready() -> bool:
    """True only when the app has finished startup (routers registered).

    Health must not report the model as loaded until the lifecycle reaches
    RUNNING — otherwise clients see ``model_loaded: true`` during the startup
    window and hit routes that are not registered yet (404 "Not Found").

    Reads from ``STARTUP_PHASE`` (set by the startup orchestrator) instead of
    creating the lifecycle singleton, which would race with
    ``StartupOrchestrator._init_lifecycle()`` when health routes are queried
    pre-lifespan.
    """
    try:
        from startup_progress import STARTUP_PHASE

        return STARTUP_PHASE.get("phase") in ("running", "ready")
    except Exception:
        logger.debug("Startup phase check failed", exc_info=True)
        return True


def _get_model_info() -> tuple[bool, str | None]:
    """Get model info from registry, controller, or server_state."""
    loaded, model_type, _ = _get_model_info_with_registry()
    if loaded and not _is_app_ready():
        return False, model_type
    return loaded, model_type


def _get_model_info_with_registry() -> tuple[bool, str | None, dict[str, Any]]:
    """Get model info and registry health in a single query."""
    registry_health: dict[str, Any] = {}

    # Check ModelRegistry first (most authoritative)
    try:
        from domain.infrastructure.model_registry import get_model_registry

        registry = get_model_registry()
        registry_health = registry.health_summary()
        if registry_health.get("healthy") and registry_health.get("default_model"):
            return True, registry_health["default_model"], registry_health
    except ImportError:
        logger.debug("ModelRegistry not available for health check")

    # Fallback: check models controller
    try:
        from controllers.models import get_models_controller

        ctrl = get_models_controller()
        current = ctrl.get_current_model()
        if current:
            return True, current.get("model_id"), registry_health
    except ImportError:
        logger.debug("Models controller not available for health check")

    # Fallback: check server_state (used by autoload in lifespan)
    try:
        import state as server_state

        if server_state.model is not None:
            return True, server_state.model_type, registry_health
        if server_state.provider is not None:
            return True, server_state.model_type, registry_health
    except ImportError:
        logger.debug("Server state not available for health check")

    return False, None, registry_health


def _get_model_device() -> str | None:
    """Resolve the active model's device string for health reporting.

    Order: models controller first (authoritative — it holds the resolved
    device after availability validation in ``_resolve_device``), then the
    ModelRegistry default model, then ``None``.

    Returns:
        The resolved device string (e.g. ``"cpu"``, ``"mps"``, ``"cuda"``),
        or None when no model is loaded.
    """
    try:
        from controllers.models import get_models_controller

        ctrl = get_models_controller()
        current = ctrl.get_current_model()
        if current and current.get("device"):
            return current["device"]
    except ImportError:
        logger.debug("Models controller not available for device detection")
    try:
        from domain.infrastructure.model_registry import get_model_registry

        registry = get_model_registry()
        health = registry.health_summary()
        if health.get("healthy"):
            for m in health.get("models", []):
                if m.get("is_default") and m.get("device"):
                    return m["device"]
    except Exception as e:
        logger.debug("GPU device detection failed: %s", e)
    return None


#: Staged-loader stage -> lifecycle phase. Stage.READY is the first stage
#: where inference can answer; BACKGROUND only adds non-critical subsystems,
#: so it must not hold the verdict down.
_STAGE_PHASES = {0: "init", 1: "starting", 2: "ready", 3: "running"}


def _get_lifecycle_info() -> dict[str, Any]:
    """Lifecycle phase, readiness and profile info.

    Phase and readiness come from the staged loader — the boot path the API
    process actually runs. Reading them from the lifecycle manager instead
    reported ``init``/not-running forever, because that manager is started
    only by the embeddable instance (``domain/infrastructure/_internal/
    instance.py``), never by ``startup.py``: the verdict could never leave
    ``degraded`` whatever the server did.

    The manager still owns the facts the loader cannot see — the configured
    profile, in-flight count, and the drain state, which is an explicit
    shutdown signal and therefore outranks the boot stage. It is also the
    fallback for consumers that run the loader-free embeddable path.
    """
    info: dict[str, Any] = {}

    try:
        from infrastructure.staged_loader import Stage, get_staged_loader

        status = get_staged_loader().get_status()
        stage = int(status.get("stage_value") or 0)
        info.update(
            phase=_STAGE_PHASES.get(stage, "running" if stage > 3 else "init"),
            is_running=stage >= int(Stage.READY),
            uptime=round(float(status.get("elapsed_seconds") or 0.0), 1),
            stage=status.get("stage", "init"),
        )
    except Exception:
        logger.debug("Staged loader unavailable for lifecycle info", exc_info=True)

    try:
        from domain.infrastructure import get_lifecycle_manager

        mgr = get_lifecycle_manager()
        info.setdefault("phase", mgr.phase.value)
        info.setdefault("is_running", mgr.is_running())
        info.setdefault("uptime", round(mgr.uptime_seconds, 1))
        info["profile"] = mgr.get_profile().value
        info["is_draining"] = mgr.is_draining()
        info["in_flight"] = mgr.in_flight_count
        if info["is_draining"]:
            info["phase"] = "draining"
            info["is_running"] = False
    except Exception as exc:
        info.setdefault("phase", "unavailable")
        info.setdefault("profile", "unknown")
        info.setdefault("is_running", False)
        info["error"] = str(exc)

    return info


def _get_inference_stats() -> dict[str, Any]:
    """Get inference stats from models controller"""
    try:
        from controllers.models import get_models_controller

        ctrl = get_models_controller()
        return ctrl.get_inference_stats()
    except ImportError:
        return {}
    except Exception:
        logger.debug("Inference stats unavailable", exc_info=True)
        return {}


def _get_quantization_info() -> dict[str, Any]:
    """Get quantization status from the active provider."""
    try:
        from domain.models import get_provider

        provider = get_provider("slonet-native")
        if provider is None:
            provider = get_provider("slonet")
        if provider is None:
            provider = get_provider("hf-default")
        if provider is not None and hasattr(provider, "quantization_report"):
            # Health contract: never ship per_tensor. It serializes to
            # ~10 MB (per-channel scales, lm_head ~3.4 MB alone) and every
            # health surface (/health, /health/detailed, /health/stream
            # SSE every 3s) would repeat it per poll per client. The UI
            # reads only summary/bits/mode; per-layer detail stays on the
            # on-demand quantization endpoints.
            report = provider.quantization_report(include_per_tensor=False)
            report.pop("per_tensor", None)
            return report
        return {}
    except Exception:
        logger.debug("Quantization info unavailable", exc_info=True)
        return {}


def _get_kv_session_info() -> dict[str, Any]:
    """Get cross-turn KV cache session stats from the active provider.

    Surfaces ``SloNetChatProvider.session_stats()`` (active sessions, cached
    tokens, TTL). Returns ``{"enabled": False}`` when no provider exposes it.
    """
    try:
        from domain.models import get_provider

        provider = get_provider("slonet-native")
        if provider is None:
            provider = get_provider("slonet")
        if provider is not None and hasattr(provider, "session_stats"):
            stats = provider.session_stats()
            stats["enabled"] = True
            return stats
        return {"enabled": False}
    except Exception:
        logger.debug("KV session stats unavailable", exc_info=True)
        return {"enabled": False}


def _build_status_message(
    model_loaded: bool,
    model_type: str | None,
    model_loading: bool,
    current_soul: str | None,
    request_count: int,
    error_count: int,
    lifecycle: dict[str, Any],
) -> str:
    """Build a human-readable status message incorporating lifecycle phase."""
    phase = lifecycle.get("phase", "unknown")
    profile = lifecycle.get("profile", "unknown")

    if lifecycle.get("is_draining"):
        return f"Draining — completing {lifecycle.get('in_flight', 0)} in-flight requests."

    if not lifecycle.get("is_running", False):
        return f"Starting — phase={phase}, profile={profile}."

    if model_loading:
        # Checked before model_loaded: during the preload window a provider
        # makes model_loaded True while weights are still landing, and
        # "Ready — model loaded" for a model that is not loaded yet is the
        # exact lie this ordering prevents.
        msg = "Loading model weights — this takes about a minute on first start."
    elif model_loaded:
        msg = (
            f"Ready — {model_type or 'model'} loaded"
            + (f" with {current_soul} personality" if current_soul else "")
            + f". Served {request_count} requests."
            + (f" {error_count} errors." if error_count > 0 else "")
        )
    else:
        msg = f"Server running, no model loaded. Profile: {profile}."
    return msg


def _get_resource_allocation() -> dict[str, Any]:
    """Get CPU topology resource allocation."""
    try:
        from domain.infrastructure.resource_manager import get_resource_manager

        rm = get_resource_manager()
        return {
            "mode": rm.mode,
            "compute_threads": rm.compute_threads,
            "io_threads": rm.io_threads,
            "omp_num_threads": rm.omp_num_threads,
            "mkl_num_threads": rm.mkl_num_threads,
            "openblas_num_threads": rm.openblas_num_threads,
            "numexpr_num_threads": rm.numexpr_num_threads,
            "inference_pool_size": rm.inference_pool_size,
            "train_pool_size": rm.train_pool_size,
            "task_queue_workers": rm.task_queue_workers,
            "dataloader_workers": rm.dataloader_workers,
            "concurrent_reads": rm.concurrent_reads,
            "concurrent_writes": rm.concurrent_writes,
            "process_guard_concurrent": rm.process_guard_concurrent,
        }
    except Exception:
        logger.debug("Resource allocation unavailable", exc_info=True)
        return {}


def _get_memory_pressure_stats() -> dict[str, Any]:
    """Get memory pressure monitor stats for health reporting."""
    try:
        from domain.infrastructure.memory_pressure import get_memory_pressure_monitor

        return get_memory_pressure_monitor().stats()
    except Exception:
        logger.debug("Memory pressure stats unavailable", exc_info=True)
        return {}


_cached_process: Optional["psutil.Process"] = None


def _get_process() -> "psutil.Process":
    """Return a cached psutil.Process instance for the current process."""
    global _cached_process
    if _cached_process is None:
        _cached_process = psutil.Process()
    return _cached_process


def _get_process_info() -> dict[str, Any]:
    """Compute real process metrics for the current server process.

    Uses psutil for file descriptors/threads/memory and the stdlib ``gc``
    module for garbage-collector generation counts. Returns ``{}`` (the
    frontend falls back to placeholder values) when any read fails.

    Returns:
        dict with keys open_files, threads, process_cpu_percent,
        process_memory_percent, rss_mb, gc_gen0, gc_gen1, gc_gen2.

    Side effects:
        - reads process stats via psutil and gc (no mutation)
    """
    try:
        import gc

        proc = _get_process()
        info: dict[str, Any] = {
            "threads": proc.num_threads(),
            "process_cpu_percent": round(proc.cpu_percent(interval=None), 1),
            "process_memory_percent": round(proc.memory_percent(), 1),
            "rss_mb": proc.memory_info().rss // (1024 * 1024),
        }
        try:
            gen0, gen1, gen2 = gc.get_count()
            info["gc_gen0"] = gen0
            info["gc_gen1"] = gen1
            info["gc_gen2"] = gen2
        except Exception as e:
            logger.debug("GC gen tracking failed: %s", e)
        return info
    except Exception:
        logger.debug("Process info unavailable", exc_info=True)
        return {}


def _derive_verdict(lifecycle: dict[str, Any], health_score: dict[str, Any]) -> str:
    """The health verdict, as one opinion shared by every health view.

    This is the single source of truth for ``status``. ``/health`` and
    ``/health/detailed`` both call it, so they cannot disagree — the defect
    this function exists to prevent, where the operator-facing endpoint
    answered ``"healthy"`` while the detailed one answered ``"init"`` for
    the same process.

    Weighted, in the order the signals actually matter:

    1. **Lifecycle gates everything.** A process that has not reached RUNNING
       is not healthy whatever its score says. That is not a theoretical
       concern: the composite score is computed from request/latency/throughput
       counters, and on a freshly booted server those are all *absent rather
       than bad* — so it happily scored 92/"healthy" for a process still parked
       in ``init``. Absence of evidence is not health, and a score that cannot
       see the lifecycle must not be the thing that declares it.
    2. **Otherwise the weighted score decides.** ``health_flow`` already
       combines errors, latency, throughput, uptime and resources into
       ``healthy``/``degraded``/``unhealthy``, with a per-check diagnosis and
       severity behind it. Re-deriving any of that here would be a second
       scoring system, and a second scoring system is how two endpoints end up
       telling two stories.

    ``status`` is deliberately a *verdict*, not a phase: the phase stays
    available in ``lifecycle.phase`` for anything that needs to know why.
    """
    if not lifecycle.get("is_running", False):
        return "degraded"
    return str(health_score.get("status") or "degraded")


def _get_basic_health_score() -> dict[str, Any]:
    """The weighted composite score, for the basic view.

    ``/health`` and ``/health/detailed`` must carry the same score, because a
    verdict with no reasoning behind it is not something an agent can act on —
    it can only alert. Guarded, because the verdict has to be produced even
    when server state is unavailable: ``degraded`` is the honest reading of a
    score we could not compute, and inventing ``healthy`` in its place is the
    exact failure this file is being corrected for.
    """
    try:
        from domain.infrastructure.server_state import get_server_state

        return get_server_state().get_health_score(
            cpu_percent=psutil.cpu_percent(interval=None),
            memory_percent=psutil.virtual_memory().percent,
        )
    except Exception:
        logger.debug("health score unavailable for basic health", exc_info=True)
        return {
            "score": 0,
            "status": "degraded",
            "summary": "health score unavailable",
            "diagnoses": [],
        }


class HealthController:
    """Controller for system health"""

    _CACHE_TTL = 2.0  # seconds

    def __init__(self):
        self._cache: dict[str, Any] = {}
        self._cache_time: float = 0.0
        # Warm up psutil cpu_percent — first call always returns 0.0
        try:
            psutil.cpu_percent(interval=None)
            psutil.Process().cpu_percent(interval=None)
        except Exception as e:
            logger.debug("CPU percent sampling failed: %s", e)

    def get_basic_health(self) -> dict[str, Any]:
        """Get basic health status with flow-based summary."""
        model_loaded, model_type = _get_model_info()
        inference_stats = _get_inference_stats()
        lifecycle = _get_lifecycle_info()
        model_state = _get_model_state()
        model_loading = _is_model_loading()
        # Derived, never seeded: this used to be the literal "healthy", which
        # made the operator-facing endpoint green on a process that had never
        # reported itself running. It now comes from the same function
        # /health/detailed uses, so the two views cannot drift apart.
        health_score = _get_basic_health_score()
        result: dict[str, Any] = {
            "status": _derive_verdict(lifecycle, health_score),
            "health_score": health_score,
            "timestamp": datetime.now().isoformat(),
            "model_loaded": model_loaded,
            "model_loading": model_loading,
            "model_state": model_state,
            "model_type": model_type,
            "device": _get_model_device(),
            "is_inferencing": inference_stats.get("is_inferencing", False),
            "inference_count": inference_stats.get("inference_count", 0),
            "lifecycle": lifecycle,
        }

        # Status message from lifecycle + model state
        result["status_message"] = _build_status_message(
            model_loaded,
            model_type,
            model_loading,
            None,
            0,
            0,
            lifecycle,
        )

        if model_loaded:
            try:
                import state as server_state

                if server_state.model is not None:
                    model = server_state.model
                    if hasattr(model, "parameters") and callable(
                        getattr(model, "parameters", None)
                    ):
                        result["num_parameters"] = sum(p.numel() for p in model.parameters())
                elif server_state.provider is not None:
                    meta = server_state.provider.metadata()
                    if meta and meta.get("total_params"):
                        result["num_parameters"] = meta["total_params"]
            except Exception as e:
                logger.debug("Model parameter counting failed: %s", e)

        # Quantization status
        quant_info = _get_quantization_info()
        if quant_info:
            result["quantization"] = quant_info

        # Cross-turn KV cache session stats
        kv_sessions = _get_kv_session_info()
        if kv_sessions.get("enabled"):
            result["kv_sessions"] = kv_sessions

        # Training executor pool status
        executor_stats = _get_executor_stats()
        if executor_stats:
            result["training_pool"] = executor_stats

        # Resource allocation from CPU topology
        result["resource_allocation"] = _get_resource_allocation()

        # Idle manager status
        try:
            from domain.infrastructure.model_server import get_idle_manager

            idle_mgr = get_idle_manager()
            import state as server_state

            model_id = server_state.model_type or "unknown"
            idle_info = idle_mgr.get_idle_info(model_id)
            if idle_info:
                result["idle"] = idle_info
        except Exception:
            logger.debug("Idle manager status unavailable", exc_info=True)

        # Memory pressure stats (so clients know why inference may be blocked)
        result["memory_pressure"] = _get_memory_pressure_stats()

        return result

    def get_detailed_health(self) -> dict[str, Any]:
        """Get detailed health with system metrics and GPU info (cached up to CACHE_TTL seconds)."""
        now = time.monotonic()
        if self._cache and (now - self._cache_time) < self._CACHE_TTL:
            return self._cache

        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        model_loaded, model_type, registry_health = _get_model_info_with_registry()
        inference_stats = _get_inference_stats()
        model_state = _get_model_state()
        model_loading = _is_model_loading()
        uptime = (datetime.now() - _health_start_time).total_seconds()

        gpu_info: dict[str, Any] = {}
        degraded: list[str] = []
        try:
            from domain.slolib import get_accelerator

            acc = get_accelerator()
            gpu_info = {
                "backend": acc.name,
                "device_type": acc.device_type,
                "vram_gb": round(acc.vram_gb(), 2),
                "tier": acc.compute_tier,
                "memory_hint": json.dumps(acc.memory_hint()),
            }
        except Exception as e:
            gpu_info = {"backend": "unknown", "error": str(e)}
            degraded.append("gpu")

        # Add ServerState counters if available
        try:
            from domain.infrastructure.server_state import get_server_state

            ss = get_server_state()
            request_count = ss.request_count
            error_count = ss.error_count
            current_soul = ss.current_soul.get()
            avg_latency = ss.get_avg_latency()
            p95_latency = ss.get_p95_latency()
            requests_per_min = ss.get_requests_per_minute()
            path_latencies = ss.get_path_latencies(5)
            recent_errors = ss.get_error_history(5)
            inference_count = ss.inference_count
            total_tokens = ss.total_tokens
            tokens_per_sec = ss.get_tokens_per_second()
            avg_tokens_per_req = ss.get_avg_tokens_per_request()
            health_score = ss.get_health_score(cpu_percent=cpu, memory_percent=mem.percent)
            model_metrics = ss.get_model_metrics()
            model_events = ss.get_model_events(10)
            ss.record_trend_snapshots()
            health_history = ss.get_health_history(20)
            memory_history = ss.get_memory_history(10)
            rate_violations = ss.get_rate_limit_violations(5)
        except Exception as e:
            logger.warning("Failed to load server state for detailed health: %s", e)
            degraded.append("server_state")
            request_count = 0
            error_count = 0
            current_soul = None
            avg_latency = 0.0
            p95_latency = 0.0
            requests_per_min = 0.0
            path_latencies = []
            recent_errors = []
            inference_count = 0
            total_tokens = 0
            tokens_per_sec = 0.0
            avg_tokens_per_req = 0.0
            health_score = {"score": 0, "status": "unknown"}
            model_metrics = []
            model_events = []
            health_history = []
            memory_history = []
            rate_violations = []

        lifecycle = _get_lifecycle_info()

        # Staged loader info
        try:
            from infrastructure.staged_loader import get_staged_loader

            staged_loader = get_staged_loader()
            startup_progress = staged_loader.get_status()
        except Exception:
            startup_progress = {
                "stage": "unknown",
                "stage_value": 0,
                "elapsed_seconds": 0,
                "errors": {},
                "stages": {},
            }

        # Version info
        try:
            from version import version_info as _version_info

            versions = _version_info()
        except Exception:
            logger.debug("Version info unavailable", exc_info=True)
            versions = {}

        result = {
            "status": _derive_verdict(lifecycle, health_score),
            "uptime_seconds": uptime,
            "timestamp": datetime.now().isoformat(),
            "request_count": request_count,
            "error_count": error_count,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "requests_per_minute": requests_per_min,
            "path_latencies": path_latencies,
            "recent_errors": recent_errors,
            "inference_count": inference_count,
            "total_tokens": total_tokens,
            "tokens_per_sec": tokens_per_sec,
            "avg_tokens_per_request": avg_tokens_per_req,
            "health_score": health_score,
            "model_metrics": model_metrics,
            "model_events": model_events,
            "health_history": health_history,
            "memory_history": memory_history,
            "rate_violations": rate_violations,
            "degraded": degraded,
            "system": {
                "cpu_percent": round(cpu, 1),
                "memory_percent": round(mem.percent, 1),
                "memory_available_mb": mem.available // (1024 * 1024),
                **_get_process_info(),
            },
            "gpu": gpu_info,
            "mps_monitor": _get_mps_monitor_info(),
            "model_loaded": model_loaded,
            "model_loading": model_loading,
            "model_state": model_state,
            "model_type": model_type,
            "device": _get_model_device(),
            "soul": current_soul,
            "inference": inference_stats,
            "registry": registry_health,
            "quantization": _get_quantization_info(),
            "kv_sessions": _get_kv_session_info(),
            "lifecycle": lifecycle,
            "startup_progress": startup_progress,
            "training_pool": _get_executor_stats(),
            "resource_allocation": _get_resource_allocation(),
            "process_guard": _get_process_guard_status(),
            "memory_pressure": _get_memory_pressure_stats(),
            "versions": versions,
            "status_message": _build_status_message(
                model_loaded,
                model_type,
                model_loading,
                current_soul,
                request_count,
                error_count,
                lifecycle,
            ),
        }
        self._cache = result
        self._cache_time = now
        return result

    def get_liveness(self) -> dict[str, Any]:
        """Kubernetes liveness probe"""
        return {"status": "alive"}

    def get_readiness(self) -> dict[str, Any]:
        """Kubernetes readiness probe — keyed off explicit lifecycle state.

        Card 20261104_053224: uptime and registry entries never decide here.
        The lazy path installs a serving provider before weights land, so
        ``materialising`` is ready (and says so); a process with no model, no
        provider and nothing in flight is ``no_provider`` and never ready,
        however healthy its registry looks.
        """
        checks = {}
        ready = True

        # 1. App lifecycle must be in running/ready phase
        app_ready = _is_app_ready()
        checks["app_lifecycle"] = "ready" if app_ready else "starting"
        if not app_ready:
            ready = False

        # 2. Model lifecycle state (never uptime, never registry-only)
        model_state = _get_model_state()
        if model_state == "loaded":
            checks["model"] = "loaded"
        elif model_state == "materialising":
            # Provider installed, weights landing: the guard serves while the
            # parent materialises — ready, with the real state on the record.
            checks["model"] = "materialising"
        elif model_state == "degraded":
            # The scheduled preload failed; materialise-on-first-request may
            # still rescue it, but right now this process cannot serve.
            checks["model"] = "degraded"
            ready = False
        else:  # absent
            try:
                from domain.infrastructure.model_loader import ModelLoader

                loading = ModelLoader.is_loading()
            except Exception:
                loading = False
            checks["model"] = "loading" if loading else "no_provider"
            ready = False

        # 3. MogDB storage must be writable
        mogdb_health = _get_mogdb_health()
        if mogdb_health:
            checks["mogdb"] = mogdb_health.get("status", "unknown")
            if mogdb_health.get("status") == "error":
                ready = False

        return {
            "status": "ready" if ready else "not_ready",
            "checks": checks,
        }


_health_controller: HealthController | None = None


def get_health_controller() -> HealthController:
    global _health_controller
    if _health_controller is None:
        _health_controller = HealthController()
    return _health_controller
