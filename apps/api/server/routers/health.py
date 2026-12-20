"""
Health Router — REST health endpoints and SSE live stream.

Endpoints:
    GET /health          — Basic health: model state, device, inference stats, lifecycle
    GET /health/live     — Kubernetes liveness probe
    GET /health/ready    — Kubernetes readiness probe
    GET /health/detailed — Full system health: CPU, memory, GPU, registry, trends
    GET /health/startup-progress — Current startup phase string
    GET /health/debug    — Debug subset: model state, metrics, histories, errors
    GET /health/model    — Model health monitor stats (perplexity, loss trends)
    GET /health/summary  — Condensed health score with diagnoses
    GET /health/stream   — SSE: pushes full snapshot every 3 seconds

All endpoints return the standard response envelope
``{"status": "success", "data": {...}}`` via ``success_response()``.

Side effects:
    - Controller methods read from ServerState, psutil, ModelRegistry
    - ``/health/detailed`` records trend snapshots on each call
    - ``/health/stream`` holds the connection open until client disconnect
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import asdict
from typing import Any

from controllers.health import get_health_controller
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from schemas.common import endpoint, success_response
from startup_progress import STARTUP_PHASE

logger = logging.getLogger("slo.health")


def _response_cache_snapshot() -> dict:
    """Response-cache stats for the status bar; never breaks health.

    An unobservable cache turns into an unexplained latency cliff, so the hit
    rate travels with the health summary rather than living only in logs. Every
    failure mode (module missing, cache construction error) degrades to ``{}``.
    """
    try:
        from domain.inference import get_response_cache

        return get_response_cache().get_stats()
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("response cache stats unavailable: %s", e)
        return {}


def _prefix_cache_snapshot() -> dict:
    """Cross-session KV prefix-table stats for the status bar; never breaks health.

    Same argument as ``_response_cache_snapshot``: a cache nobody can observe
    becomes an unexplained latency cliff. This one has a second job — it proves
    that *session-less* traffic is actually contributing prefixes, which is the
    only way the table can ever save a prefill (a session already resumes from
    its own KV). Absent model, foreign-process engine, or stats failure all
    degrade to ``{}``.
    """
    try:
        import state as server_state

        model = server_state.model
        stats = getattr(model, "prefix_cache_stats", None)
        return stats() if callable(stats) else {}
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("prefix cache stats unavailable: %s", e)
        return {}


logger = logging.getLogger(__name__)


class HealthRouter:
    """Routes for ``/health/*`` endpoints.

    Delegates all business logic to ``HealthController``. Each handler
    calls the controller in a thread pool (via ``asyncio.to_thread``) to
    avoid blocking the event loop on psutil reads or registry queries.
    """

    def __init__(self):
        self.router = APIRouter(prefix="/health", tags=["health"])
        self.HEALTH_STREAM_INTERVAL = 3.0
        # A snapshot slower than the cadence is merely late. One that has taken
        # 3x the cadence is stuck — and a stuck health stream that says nothing
        # is indistinguishable from a healthy one to any observer. Past this
        # bound we report the stall instead of going quiet.
        self.HEALTH_SNAPSHOT_STALL_S = self.HEALTH_STREAM_INTERVAL * 3
        self._register_routes()

    def _register_routes(self):
        """Bind all health endpoints to their handler methods."""
        self.router.add_api_route("", self.health, methods=["GET"])
        self.router.add_api_route("/live", self.liveness, methods=["GET"])
        self.router.add_api_route("/ready", self.readiness, methods=["GET"])
        self.router.add_api_route("/detailed", self.detailed_health, methods=["GET"])
        self.router.add_api_route("/startup-progress", self.startup_progress, methods=["GET"])
        self.router.add_api_route("/startup-status", self.startup_status, methods=["GET"])
        self.router.add_api_route("/startup-history", self.startup_history, methods=["GET"])
        self.router.add_api_route("/startup-diagnostics", self.startup_diagnostics, methods=["GET"])
        self.router.add_api_route("/startup-config", self.startup_config, methods=["GET"])
        self.router.add_api_route("/startup-health", self.startup_health, methods=["GET"])
        self.router.add_api_route("/startup-compare", self.startup_compare, methods=["GET"])
        self.router.add_api_route("/startup-rollback", self.startup_rollback, methods=["GET"])
        self.router.add_api_route(
            "/startup-stream", self.startup_stream, methods=["GET"], response_model=None
        )
        self.router.add_api_route("/debug", self.debug_info, methods=["GET"])
        self.router.add_api_route("/model", self.model_health, methods=["GET"])
        self.router.add_api_route("/summary", self.health_summary, methods=["GET"])
        self.router.add_api_route(
            "/stream", self.health_stream, methods=["GET"], response_model=None
        )
        self.router.add_api_route("/services", self.services_health, methods=["GET"])

    @endpoint("health.health")
    async def health(self) -> dict:
        """Basic health status.

        Returns model loaded state, device, inference count, lifecycle
        phase, and resource allocation. This is the primary health check
        for load balancers and monitoring dashboards.

        During cold start, ``get_basic_health`` can block on first-time
        module imports (psutil, controllers.models, lifecycle) when the
        model-load thread is also importing. A 5-second timeout with a
        lightweight fallback prevents the CLI's 90s startup timer from
        firing on a healthy server.

        Returns:
            Envelope with ``model_loaded``, ``model_type``, ``device``,
            ``is_inferencing``, ``lifecycle``, ``resource_allocation``.
        """
        ctrl = get_health_controller()
        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(ctrl.get_basic_health),
                timeout=5.0,
            )
        except (TimeoutError, Exception):
            # Fast fallback during cold start — read lightweight sources only
            import state as server_state

            data = {
                "status": "healthy",
                "model_loaded": server_state.model is not None or server_state.provider is not None,
                "model_type": getattr(server_state, "model_type", None),
                "lifecycle": {"phase": STARTUP_PHASE.get("phase", "initializing")},
                "model_loading": STARTUP_PHASE.get("phase") == "loading_model",
            }
        return success_response(data=data)

    @endpoint("health.liveness")
    async def liveness(self) -> dict:
        """Kubernetes liveness probe.

        Returns alive=True when the process is running. Does NOT check
        model readiness — use ``/health/ready`` for that.

        Returns:
            Envelope with ``status: "alive"``.
        """
        ctrl = get_health_controller()
        return success_response(data=await asyncio.to_thread(ctrl.get_liveness))

    @endpoint("health.readiness")
    async def readiness(self) -> dict:
        """Kubernetes readiness probe.

        Returns ready=True when the service can accept traffic. Returns
        ready=False during startup before routers are registered.

        Returns:
            Envelope with ``status: "ready"``.
        """
        ctrl = get_health_controller()
        return success_response(data=await asyncio.to_thread(ctrl.get_readiness))

    @endpoint("health.detailed_health")
    async def detailed_health(self) -> dict:
        """Full system health with system metrics and GPU info.

        Includes everything from ``/health`` plus CPU/memory percentages,
        GPU backend and VRAM, registry health, training pool status,
        health score with diagnoses, trend histories, and recent errors.

        Cached for 2 seconds to avoid redundant psutil reads under
        concurrent polling.

        Returns:
            Envelope with ``system``, ``gpu``, ``registry``,
            ``health_score``, ``health_history``, ``memory_history``,
            ``recent_errors``, all basic health fields, and unified
            stack ``state`` (read-only, degradable).
        """
        ctrl = get_health_controller()
        data = await asyncio.to_thread(ctrl.get_detailed_health)

        # Unified stack state — every surface (server, training, turbo,
        # metacognitive, soul, shell, kv_cache, qualia, config, entity repos,
        # sequence, system), owned by infrastructure and read-only. Additive
        # and degradable: a capture failure never breaks detailed.
        try:
            from domain.infrastructure import get_state_capture

            data["state"] = asdict(get_state_capture().capture(run_mole_sweep=False))
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Unified state capture unavailable for /health/detailed: %s", exc)

        return success_response(data=data)

    @endpoint("health.startup_progress")
    async def startup_progress(self) -> dict:
        """Current startup phase with staged loader status.

        Returns the lifecycle phase string (e.g. "running", "starting",
        "draining") from the startup progress tracker, plus the staged
        loader stage, timing information, hook statuses, and errors.

        Returns:
            Envelope with the current phase string and staged loader info.
        """
        from infrastructure.staged_loader import get_staged_loader

        loader = get_staged_loader()
        data = dict(STARTUP_PHASE)
        data["staged_loader"] = loader.get_status()
        return success_response(data=data)

    @endpoint("health.startup_status")
    async def startup_status(self) -> dict:
        """Detailed startup diagnostics.

        Returns comprehensive startup information including:
        - Current stage and elapsed time
        - Model load progress (0.0 to 1.0)
        - Per-hook timing and status
        - Per-stage timing
        - Preloader status
        - Module cache stats
        - Any errors encountered

        Returns:
            Envelope with detailed startup diagnostics.
        """
        from infrastructure.staged_loader import get_staged_loader
        from infrastructure.startup_cache import get_startup_cache
        from infrastructure.startup_preloader import get_preload_status

        loader = get_staged_loader()
        status = loader.get_status()
        preload = get_preload_status()
        cache = get_startup_cache()
        cache_stats = cache.get_stats()

        status["preloader"] = {
            "running": preload.running,
            "finished": preload.finished,
            "total_modules": preload.total_modules,
            "completed": preload.completed,
            "succeeded": preload.succeeded,
            "failed": preload.failed,
            "total_duration_ms": preload.total_duration_ms,
        }
        status["module_cache"] = cache_stats.to_dict()
        return success_response(data=status)

    @endpoint("health.startup_history")
    async def startup_history(self) -> dict:
        """Startup performance history.

        Returns recent startup records, performance statistics,
        per-stage timing breakdowns, alerts, and optimization suggestions.

        Returns:
            Envelope with startup history, stats, stage breakdown, alerts, and suggestions.
        """
        from infrastructure.startup_history import get_startup_history

        history = get_startup_history()
        return success_response(
            data={
                "records": history.get_records(limit=10),
                "stats": history.get_stats(),
                "stage_stats": history.get_stage_stats(),
                "slow_startups": history.get_slow_startups(threshold_seconds=60.0),
                "alerts": history.get_alerts(),
                "suggestions": history.get_optimization_suggestions(),
            }
        )

    @endpoint("health.startup_diagnostics")
    async def startup_diagnostics(self) -> dict:
        """Startup diagnostics for debugging.

        Returns comprehensive startup debugging information including:
        - Current stage and timing
        - Model load progress
        - Per-hook status and timing
        - Error details
        - System resource usage during startup
        - Environment configuration

        Returns:
            Envelope with detailed startup diagnostics.
        """
        import psutil
        from infrastructure.staged_loader import get_staged_loader
        from infrastructure.startup_history import get_startup_history

        loader = get_staged_loader()
        history = get_startup_history()

        # Get current process info
        process = psutil.Process()
        mem_info = process.memory_info()

        # Get environment config
        import os

        env_config = {
            "autoload_model": os.environ.get("SLO_AUTOLOAD_MODEL", ""),
            "autoload_device": os.environ.get("SLO_AUTOLOAD_DEVICE", ""),
            "wanDB_enabled": os.environ.get("SLO_WANDB", "0") == "1",
            "log_level": os.environ.get("SLO_LOG_LEVEL", "INFO"),
        }

        return success_response(
            data={
                "stage": loader.stage_name,
                "stage_value": int(loader.stage),
                "elapsed_seconds": round(loader.elapsed, 1),
                "model_progress": round(loader._model_progress, 2),
                "model_progress_message": loader._model_progress_message,
                "hooks": {name: info.to_dict() for name, info in loader._hook_infos.items()},
                "errors": dict(loader._errors),
                "memory_mb": round(mem_info.rss / 1024 / 1024, 1),
                "pid": process.pid,
                "env_config": env_config,
                "history_stats": history.get_stats(),
            }
        )

    @endpoint("health.startup_config")
    async def startup_config(self) -> dict:
        """Startup configuration.

        Returns the current startup configuration including disabled
        hooks, custom timeouts, and stage overrides.

        Returns:
            Envelope with startup configuration.
        """
        from infrastructure.startup_config import get_startup_config

        config = get_startup_config()
        return success_response(data=config.to_dict())

    @endpoint("health.startup_health")
    async def startup_health(self) -> dict:
        """Quick startup health check.

        Returns a simple status indicating whether startup is complete.
        Useful for load balancers and monitoring systems that need a
        quick check without the full diagnostics payload.

        Returns:
            Envelope with startup health status.
        """
        from infrastructure.staged_loader import Stage, get_staged_loader

        loader = get_staged_loader()
        stage = loader.stage

        # Determine health based on stage
        if stage >= Stage.BACKGROUND:
            status = "healthy"
            message = "Startup complete"
        elif stage >= Stage.READY:
            status = "starting"
            message = "Model loading"
        elif stage >= Stage.CRITICAL:
            status = "starting"
            message = "Core services initializing"
        else:
            status = "initializing"
            message = "Server starting"

        return success_response(
            data={
                "status": status,
                "message": message,
                "stage": loader.stage_name,
                "elapsed_seconds": round(loader.elapsed, 1),
            }
        )

    @endpoint("health.startup_compare")
    async def startup_compare(self, run_a: int = 0, run_b: int = 1) -> dict:
        """Compare two startup runs.

        Args:
            run_a: Index of first run (0 = oldest, -1 = most recent)
            run_b: Index of second run

        Returns:
            Envelope with comparison of two startup runs.
        """
        from infrastructure.startup_history import get_startup_history

        history = get_startup_history()
        records = history.get_records(limit=50)

        # Handle negative indices
        if run_a < 0:
            run_a = len(records) + run_a
        if run_b < 0:
            run_b = len(records) + run_b

        comparison = history.compare_runs(run_a, run_b)
        if comparison is None:
            return success_response(
                data={
                    "error": "Invalid run indices",
                    "available_runs": len(records),
                }
            )

        return success_response(data=comparison)

    @endpoint("health.startup_rollback")
    async def startup_rollback(self) -> dict:
        """Startup rollback status and controls.

        Returns the current rollback state, registered actions,
        and provides an endpoint to trigger rollback manually.

        Returns:
            Envelope with rollback status.
        """
        from infrastructure.startup_rollback import get_startup_rollback

        rollback = get_startup_rollback()
        return success_response(data=rollback.get_status())

    @endpoint("health.startup_benchmark")
    async def startup_benchmark(self) -> dict:
        """Startup benchmark comparison.

        Compares current startup against historical averages and
        provides performance grade and recommendations.

        Returns:
            Envelope with benchmark results.
        """
        from infrastructure.staged_loader import get_staged_loader
        from infrastructure.startup_history import get_startup_history

        history = get_startup_history()
        loader = get_staged_loader()
        stats = history.get_stats()

        current_duration = loader.elapsed
        avg_duration = stats.get("avg_duration", 0)
        p50_duration = stats.get("p50_duration", 0)
        p95_duration = stats.get("p95_duration", 0)

        # Calculate performance grade
        if avg_duration == 0:
            grade = "N/A"
            percentile = 0
        elif current_duration <= p50_duration:
            grade = "A"
            percentile = 90
        elif current_duration <= avg_duration:
            grade = "B"
            percentile = 70
        elif current_duration <= p95_duration:
            grade = "C"
            percentile = 50
        else:
            grade = "D"
            percentile = 20

        # Generate recommendations
        recommendations = []
        if current_duration > avg_duration * 1.5:
            recommendations.append("Startup is significantly slower than average")
        if current_duration > 120:
            recommendations.append("Consider disabling non-essential hooks")
        if stats.get("failure_rate", 0) > 0.1:
            recommendations.append("High failure rate detected - check system resources")

        return success_response(
            data={
                "current_duration": round(current_duration, 2),
                "avg_duration": round(avg_duration, 2),
                "p50_duration": round(p50_duration, 2),
                "p95_duration": round(p95_duration, 2),
                "grade": grade,
                "percentile": percentile,
                "recommendations": recommendations,
                "sample_size": stats.get("count", 0),
            }
        )

    @endpoint("health.startup_health")
    async def startup_health_check(self) -> dict:
        """Startup health check aggregation.

        Combines all startup metrics into a single health status.
        Returns overall status, component statuses, and any issues.

        Returns:
            Envelope with aggregated startup health.
        """
        from infrastructure.staged_loader import get_staged_loader
        from infrastructure.startup_cache import get_startup_cache
        from infrastructure.startup_history import get_startup_history
        from infrastructure.startup_preloader import get_preload_status
        from infrastructure.startup_rollback import get_startup_rollback

        loader = get_staged_loader()
        history = get_startup_history()
        preload = get_preload_status()
        cache = get_startup_cache()
        rollback = get_startup_rollback()

        # Determine overall health
        issues = []
        status = "healthy"

        # Check loader status
        if loader.current_stage.name == "INIT":
            status = "starting"
        elif loader.current_stage.name == "CRITICAL":
            status = "initializing"

        # Check for errors
        loader_status = loader.get_status()
        errors = loader_status.get("errors", {})
        if errors:
            issues.extend([f"Hook error: {name}: {err}" for name, err in errors.items()])
            status = "degraded"

        # Check history for failures
        stats = history.get_stats()
        if stats.get("failure_rate", 0) > 0.2:
            issues.append(f"High failure rate: {stats['failure_rate']:.0%}")
            status = "degraded"

        # Check cache performance
        cache_stats = cache.get_stats()
        if cache_stats.total_misses > cache_stats.total_hits and cache_stats.total_hits > 0:
            issues.append("Low cache hit rate")

        # Check rollback state
        rollback_status = rollback.get_status()
        if rollback_status.get("failure_count", 0) > 0:
            issues.append(f"Rollback recorded {rollback_status['failure_count']} failures")

        return success_response(
            data={
                "status": status,
                "stage": loader.current_stage.name,
                "elapsed": round(loader.elapsed, 2),
                "model_progress": round(loader.model_progress, 2),
                "preloader_running": preload.running,
                "cache_entries": cache_stats.entries,
                "issues": issues,
                "components": {
                    "loader": "ok" if not errors else "error",
                    "history": "ok",
                    "preloader": "ok" if preload.finished or not preload.running else "running",
                    "cache": "ok",
                    "rollback": "ok" if not rollback_status.get("failure_count") else "warning",
                },
            }
        )

    @endpoint("health.startup_export")
    async def startup_export(self) -> dict:
        """Export startup history data.

        Returns all startup records with full details for external
        analysis or backup purposes.

        Returns:
            Envelope with exported startup data.
        """
        from infrastructure.startup_cache import get_startup_cache
        from infrastructure.startup_history import get_startup_history
        from infrastructure.startup_profiler import get_profiler

        history = get_startup_history()
        profiler = get_profiler()
        cache = get_startup_cache()

        return success_response(
            data={
                "records": history.export_history(),
                "stats": history.get_stats(),
                "profile": profiler.get_profile().to_dict(),
                "cache_stats": cache.get_stats().to_dict(),
                "exported_at": time.time(),
            }
        )

    @endpoint("health.startup_webhooks")
    async def startup_webhooks(self) -> dict:
        """Startup webhook notifications status.

        Returns registered webhooks, recent deliveries,
        and delivery statistics.

        Returns:
            Envelope with webhook status.
        """
        from infrastructure.startup_webhooks import get_webhook_manager

        manager = get_webhook_manager()
        return success_response(data=manager.get_status())

    async def startup_stream(self, request: Request) -> StreamingResponse:
        """SSE stream for real-time startup progress updates.

        Pushes startup status every 1 second during startup.
        Stops pushing once the server reaches BACKGROUND stage.

        Returns:
            SSE stream with startup progress events.
        """
        from infrastructure.staged_loader import get_staged_loader

        async def generate():
            loader = get_staged_loader()
            event_count = 0

            while True:
                # Check if client disconnected
                if await request.is_disconnected():
                    break

                # Get current status
                status = loader.get_status()
                stage = status.get("stage", "unknown")

                # Send event
                data = json.dumps(
                    {
                        "stream": "startup",
                        "data": {
                            "stage": stage,
                            "stage_value": status.get("stage_value", 0),
                            "elapsed_seconds": status.get("elapsed_seconds", 0),
                            "model_progress": status.get("model_progress", 0),
                            "model_progress_message": status.get("model_progress_message", ""),
                            "hooks": status.get("hooks", {}),
                            "errors": status.get("errors", {}),
                        },
                        "event": f"startup_{stage}",
                        "id": event_count,
                    }
                )
                yield f"data: {data}\n\n"
                event_count += 1

                # Stop pushing once we reach BACKGROUND stage
                if stage in ("background", "ready"):
                    # Send final event
                    final_data = json.dumps(
                        {
                            "stream": "startup",
                            "data": {
                                "stage": "complete",
                                "stage_value": 3,
                                "elapsed_seconds": status.get("elapsed_seconds", 0),
                                "model_progress": 1.0,
                                "model_progress_message": "Startup complete",
                            },
                            "event": "startup_complete",
                            "id": event_count,
                        }
                    )
                    yield f"data: {final_data}\n\n"
                    break

                # Wait before next update
                await asyncio.sleep(1.0)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @endpoint("health.startup_profile")
    async def startup_profile(self) -> dict:
        """Startup profiling with detailed timing breakdowns.

        Returns per-hook timing, per-stage totals, and a summary
        of the most recent startup. Useful for identifying bottlenecks.

        Returns:
            Envelope with startup profile data.
        """
        from infrastructure.startup_profiler import get_profiler

        profiler = get_profiler()
        profile = profiler.get_profile()
        return success_response(
            data={
                "profile": profile.to_dict(),
                "summary": profiler.get_summary(),
            }
        )

    @endpoint("health.debug_info")
    async def debug_info(self) -> dict:
        """Debug information for troubleshooting.

        Subset of ``/health/detailed`` focused on model state, inference
        metrics, and error histories. Lighter than detailed health —
        does not read CPU/memory or GPU info.

        Returns:
            Envelope with ``model_loaded``, ``model_type``, ``soul``,
            ``health_score``, ``model_metrics``, ``recent_errors``.
        """
        ctrl = get_health_controller()
        detailed = await asyncio.to_thread(ctrl.get_detailed_health)
        return success_response(
            data={
                "model_loaded": detailed.get("model_loaded", False),
                "model_type": detailed.get("model_type"),
                "soul": detailed.get("soul"),
                "uptime_seconds": detailed.get("uptime_seconds", 0),
                "request_count": detailed.get("request_count", 0),
                "error_count": detailed.get("error_count", 0),
                "inference_count": detailed.get("inference_count", 0),
                "total_tokens": detailed.get("total_tokens", 0),
                "tokens_per_sec": detailed.get("tokens_per_sec", 0),
                "avg_tokens_per_request": detailed.get("avg_tokens_per_request", 0),
                "avg_latency_ms": detailed.get("avg_latency_ms", 0),
                "requests_per_minute": detailed.get("requests_per_minute", 0),
                "health_score": detailed.get("health_score", {}),
                "model_metrics": detailed.get("model_metrics", []),
                "model_events": detailed.get("model_events", []),
                "health_history": detailed.get("health_history", []),
                "memory_history": detailed.get("memory_history", []),
                "rate_violations": detailed.get("rate_violations", []),
                "path_latencies": detailed.get("path_latencies", []),
                "recent_errors": detailed.get("recent_errors", []),
                "cpu_percent": detailed.get("system", {}).get("cpu_percent"),
                "memory_percent": detailed.get("system", {}).get("memory_percent"),
                "gpu_backend": detailed.get("gpu", {}).get("backend"),
            }
        )

    @endpoint("health.model_health")
    async def model_health(self) -> dict:
        """Model health monitor stats.

        Returns perplexity trends, loss history, and quality scores from
        the model health monitor. Lazy-attaches the current model on
        first call if not already set.

        Side effects:
            Attaches ``server_state.model`` to the health monitor on
            first call when the model is loaded but monitor is uninitialised.

        Returns:
            Envelope with ``status: "ok"`` plus monitor stats, or raises
            a classified error if the monitor is unavailable.
        """
        from domain.feedback import get_health_monitor

        mon = get_health_monitor()
        import state as server_state

        if server_state.model is not None and mon._model is None:
            mon.set_model(server_state.model, server_state.tokenizer)
        stats = mon.get_stats()
        return success_response(data={"status": "ok", **stats})

    @endpoint("health.health_summary")
    async def health_summary(self) -> dict:
        """Condensed health score and key metrics.

        Returns the numeric health score (0-100), status label, human
        summary, and top-level system metrics. Designed for the frontend
        status bar — lighter than ``/health/detailed``.

        During cold start, ``get_detailed_health`` can block on first-time
        module imports. A 5-second timeout with a lightweight fallback
        prevents the frontend status bar from hanging.

        Returns:
            Envelope with ``score``, ``status``, ``summary``,
            ``diagnoses``, ``model_loaded``, ``cpu_percent``,
            ``memory_percent``.
        """
        ctrl = get_health_controller()
        try:
            detailed = await asyncio.wait_for(
                asyncio.to_thread(ctrl.get_detailed_health),
                timeout=5.0,
            )
            hs = detailed.get("health_score", {})
            data = {
                "score": hs.get("score", 0),
                "status": hs.get("status", "unknown"),
                "summary": hs.get("summary", ""),
                "diagnoses": hs.get("diagnoses", []),
                "model_loaded": detailed.get("model_loaded", False),
                "model_loading": detailed.get("model_loading", False),
                "model_type": detailed.get("model_type"),
                "soul": detailed.get("soul"),
                "uptime_seconds": detailed.get("uptime_seconds", 0),
                "request_count": detailed.get("request_count", 0),
                "error_count": detailed.get("error_count", 0),
                "tokens_per_sec": detailed.get("tokens_per_sec", 0),
                "cpu_percent": detailed.get("system", {}).get("cpu_percent"),
                "memory_percent": detailed.get("system", {}).get("memory_percent"),
            }
        except (TimeoutError, Exception):
            # Fast fallback during cold start
            import state as server_state

            data = {
                "score": 0,
                "status": "starting",
                "summary": "Server is starting up.",
                "diagnoses": [],
                "model_loaded": server_state.model is not None or server_state.provider is not None,
                "model_loading": STARTUP_PHASE.get("phase") == "loading_model",
                "model_type": getattr(server_state, "model_type", None),
                "soul": None,
                "uptime_seconds": 0,
                "request_count": 0,
                "error_count": 0,
                "tokens_per_sec": 0,
                "cpu_percent": None,
                "memory_percent": None,
            }
        data["response_cache"] = _response_cache_snapshot()
        data["kv_prefix_cache"] = _prefix_cache_snapshot()

        # Unified stack state — every surface (server, training, turbo,
        # metacognitive, soul, shell, kv_cache, qualia, config, entity repos,
        # sequence, system), owned by infrastructure and read-only. Additive
        # and degradable: a capture failure never breaks the summary.
        try:
            from domain.infrastructure import get_state_capture

            data["state"] = asdict(get_state_capture().capture(run_mole_sweep=False))
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Unified state capture unavailable for /health/summary: %s", exc)

        return success_response(data=data)

    def _build_health_snapshot(self, ctrl) -> dict:
        """Build a single SSE health snapshot.

        Calls the controller synchronously — runs in a thread pool from
        the async ``health_stream`` generator. Returns a complete standard
        envelope ``{stream, phase, status, data, meta, message}``.

        Args:
            ctrl: The ``HealthController`` instance.

        Returns:
            Standard SSE envelope dict ready for JSON serialisation.
        """
        detailed = ctrl.get_detailed_health()
        hs = detailed.get("health_score", {})
        sp = detailed.get("startup_progress", {}) or {}

        # Unified stack state — every surface (server, training, turbo,
        # metacognitive, soul, shell, kv_cache, qualia, config, entity repos,
        # sequence, system), owned by infrastructure and read-only. Additive
        # and degradable: a capture failure never breaks the stream.
        try:
            from domain.infrastructure import get_state_capture

            state_snapshot = asdict(get_state_capture().capture(run_mole_sweep=False))
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Unified state capture unavailable for health stream: %s", exc)
            state_snapshot = {}

        return {
            "stream": "health",
            "phase": "HEALTH",
            "status": "working",
            "data": {
                "model_loaded": detailed.get("model_loaded", False),
                "model_loading": detailed.get("model_loading", False),
                "model_type": detailed.get("model_type"),
                "soul": detailed.get("soul"),
                "is_inferencing": detailed.get("is_inferencing", False),
                "inference_count": detailed.get("inference_count", 0),
                "uptime_seconds": detailed.get("uptime_seconds", 0),
                "request_count": detailed.get("request_count", 0),
                "error_count": detailed.get("error_count", 0),
                "tokens_per_sec": detailed.get("tokens_per_sec", 0),
                "avg_latency_ms": detailed.get("avg_latency_ms", 0),
                "requests_per_minute": detailed.get("requests_per_minute", 0),
                "total_tokens": detailed.get("total_tokens", 0),
                "avg_tokens_per_request": detailed.get("avg_tokens_per_request", 0),
                "cpu_percent": detailed.get("system", {}).get("cpu_percent"),
                "memory_percent": detailed.get("system", {}).get("memory_percent"),
                # Startup stage — the StartupOverlay clears only when it sees
                # stage "ready"/"background". These were missing, leaving the
                # overlay stuck on "Connecting" forever. Both the flat fields
                # (read by useLiveStatus) and the full object are included.
                "startup_stage": sp.get("stage", "unknown"),
                "startup_stage_value": sp.get("stage_value", 0),
                "startup_elapsed": sp.get("elapsed_seconds", 0),
                "startup_model_progress": sp.get("model_progress", 0),
                "startup_model_progress_message": sp.get("model_progress_message", ""),
                "startup_hooks": sp.get("hooks", {}),
                "startup_progress": sp,
                "health_score": hs.get("score", 0),
                "health_status": hs.get("status", "unknown"),
                "health_summary": hs.get("summary", ""),
                # The verdict, not the score's opinion of it. The stream is
                # the view StatusBar and the banner consume, so it has to
                # answer the same question /health answers — omitting these
                # made the live view green while /health said "Starting".
                "status": detailed.get("status", "degraded"),
                "status_message": detailed.get("status_message", ""),
                "lifecycle": detailed.get("lifecycle", {}),
                "diagnoses": hs.get("diagnoses", []),
                "num_parameters": detailed.get("num_parameters"),
                "quantization": detailed.get("quantization"),
                "training_pool": detailed.get("training_pool"),
                "model_metrics": detailed.get("model_metrics", []),
                "model_events": detailed.get("model_events", []),
                "health_history": detailed.get("health_history", []),
                "memory_history": detailed.get("memory_history", []),
                "rate_violations": detailed.get("rate_violations", []),
                "path_latencies": detailed.get("path_latencies", []),
                "recent_errors": detailed.get("recent_errors", []),
                # Unified stack state — every surface (server, training, turbo,
                # metacognitive, soul, shell, kv_cache, qualia, config, entity repos,
                # sequence, system), owned by infrastructure and read-only.
                "state": state_snapshot,
            },
            "meta": {"ts": time.time()},
            "message": hs.get("summary", ""),
        }

    @endpoint("health.health_stream")
    async def health_stream(self, request: Request) -> StreamingResponse:
        """SSE endpoint pushing health snapshots every 3 seconds.

        Holds the connection open until the client disconnects. Each
        event is a ``data:`` line containing the full health snapshot
        envelope (same shape as ``/health/detailed`` but wrapped in the
        standard SSE envelope).

        Args:
            request: FastAPI Request — checked for disconnect each cycle.

        Returns:
            StreamingResponse with ``text/event-stream`` content type.
        """
        ctrl = get_health_controller()

        async def generate() -> AsyncGenerator[str, None]:
            # The snapshot build runs as ONE long-lived task that this loop
            # polls, rather than being awaited inline. Two separate reasons:
            #
            # 1. Visibility. `_build_health_snapshot` -> `get_detailed_health()`
            #    is synchronous and unbounded. Awaited inline, a subsystem check
            #    that blocks (a lock, a subprocess, a network call) wedges the
            #    stream with no signal whatsoever — and this is the one stream
            #    an observer most needs to be able to distinguish from a dead
            #    process. Polling keeps us speaking while it is stuck.
            #
            # 2. Lifetime. `asyncio.wait_for(asyncio.to_thread(...))` abandons
            #    the *future* on timeout, not the thread underneath it. Retrying
            #    that naively every cycle spawns a fresh pool thread per cycle
            #    (measured on 3.12.14: live threads 2->3->4->5 over four cycles).
            #    Shielding a single task means exactly one build is ever in
            #    flight (measured: flat at 2 across ten cycles).
            #
            # The `task.done()` check below is load-bearing, not an optimisation.
            # A build can finish *during* a cycle whose wait timed out. Without
            # it the next cycle sees the task already done, discards the
            # finished result and starts another build — so the stream stalls
            # forever and re-spawns a thread each time a build completes.
            task: asyncio.Task | None = None

            def _frame(payload: dict[str, Any]) -> str:
                return "data: " + json.dumps(payload, default=str) + "\n\n"

            def _stall_frame() -> str:
                waited = self.HEALTH_SNAPSHOT_STALL_S
                return _frame(
                    {
                        "stream": "health",
                        "phase": "STALL",
                        # Still "working", not "error": the stream is alive and
                        # the check may yet return. Clients keying on `status`
                        # are unaffected; clients reading `phase` get a
                        # distinct signal. (`health-blocks.ts` reads neither.)
                        "status": "working",
                        "data": {
                            "stalled": True,
                            "waited_seconds": round(waited, 1),
                            "interval_seconds": self.HEALTH_STREAM_INTERVAL,
                        },
                        "message": (
                            f"health check has not returned in {waited:.0f}s; "
                            "a subsystem is likely blocked"
                        ),
                    }
                )

            def _error_frame(exc: Exception) -> str:
                return _frame(
                    {
                        "stream": "health",
                        "phase": "ERROR",
                        "status": "error",
                        "data": {"error": str(exc)},
                        "message": str(exc),
                    }
                )

            while True:
                if await request.is_disconnected():
                    break

                if task is None:
                    task = asyncio.create_task(asyncio.to_thread(self._build_health_snapshot, ctrl))

                try:
                    snapshot = await asyncio.wait_for(
                        asyncio.shield(task), timeout=self.HEALTH_SNAPSHOT_STALL_S
                    )
                    frame = _frame(snapshot)
                    task = None  # consumed — the next cycle starts a new build
                except TimeoutError:
                    if not task.done():
                        logger.warning(
                            "Health stream snapshot stalled after %.1fs",
                            self.HEALTH_SNAPSHOT_STALL_S,
                        )
                        frame = _stall_frame()
                    else:
                        # Finished during this cycle's wait: take the result
                        # rather than throwing it away and building again.
                        try:
                            frame = _frame(await task)
                        except Exception as exc:
                            logger.warning("Health stream snapshot failed: %s", exc)
                            frame = _error_frame(exc)
                        task = None
                except Exception as exc:
                    logger.warning("Health stream snapshot failed: %s", exc)
                    frame = _error_frame(exc)
                    task = None

                yield frame
                await asyncio.sleep(self.HEALTH_STREAM_INTERVAL)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @endpoint("health.services")
    async def services_health(self) -> dict:
        """Health check for all subsystems: training, settings, plugins, cloud."""
        services = {}
        # Training
        try:
            from domain.training import TrainingOutcomeTracker

            tracker = TrainingOutcomeTracker()
            stats = tracker.get_stats()
            services["training"] = {"status": "ok", "total_runs": stats.get("total_runs", 0)}
        except Exception as e:
            services["training"] = {"status": "error", "error": str(e)}
        # Settings
        try:
            from domain.settings import get_settings

            ps = get_settings()
            services["settings"] = {"status": "ok", "sections": list(vars(ps.settings).keys())}
        except Exception as e:
            services["settings"] = {"status": "error", "error": str(e)}
        # Plugins
        try:
            from domain.plugins import PluginManager

            pm = PluginManager()
            services["plugins"] = {"status": "ok", "loaded": len(pm.list_plugins())}
        except Exception as e:
            services["plugins"] = {"status": "error", "error": str(e)}
        # Adaptive engine
        try:
            from domain.training import AdaptiveConfigEngine

            AdaptiveConfigEngine()
            services["adaptive"] = {"status": "ok"}
        except Exception as e:
            services["adaptive"] = {"status": "error", "error": str(e)}
        healthy = all(s["status"] == "ok" for s in services.values())
        return success_response(
            data={"status": "healthy" if healthy else "degraded", "services": services}
        )


router = HealthRouter().router
