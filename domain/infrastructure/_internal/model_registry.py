"""Model registry — manages multiple ModelContainer instances and engine
registrations.

Modular interoperability layer: keyed by model_id, it owns load / unload /
switch lifecycle across containers so callers (API, CLI, background jobs)
share a single runtime model instance instead of each re-loading weights.

Thread-safe: all mutating operations hold ``_lock``. Iteration/versioning is
left to grib.

Usage::

    registry = ModelRegistry()
    registry = ModelRegistry()
    container = registry.load("gpt2")  # loader-only: container.slnc_path + config
    registry.register_engine("gpt2", slonet_provider)  # serving engine
    text = registry.get("gpt2").generate("Hello", max_new_tokens=20)  # via registered engine
    registry.unload("gpt2")
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from .model_container import ModelContainer

logger = logging.getLogger("slo.infrastructure.model_registry")


class _RegisteredModel:
    """Lightweight adapter wrapping an in-memory model + tokenizer.

    Exposes the engine interface (``get_metrics_snapshot``/``set_status``/
    ``metrics``/``metadata``/``generate``) so list/health/reset operate
    uniformly alongside containers. Generation delegates to the model when a
    tokenizer is available.
    """

    def __init__(
        self,
        model_id: str,
        model: Any,
        tokenizer: Any,
    ):
        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.metrics = _Metrics()
        self.metadata = {"name": model_id}

    def get_metrics_snapshot(self) -> dict:
        return {"status": "ready", "metrics": {}, "model_id": self.model_id}

    def set_status(self, status: Any) -> None:
        self._status = status

    @property
    def status(self) -> Any:
        return getattr(self, "_status", "ready")

    async def generate(self, prompt: str, **kwargs: Any) -> dict:
        generate = getattr(self.model, "generate", None)
        if generate is None or self.tokenizer is None:
            raise RuntimeError(f"Model '{self.model_id}' has no generation path")
        result = generate(prompt, **kwargs)
        if hasattr(result, "generate"):  # HF pipeline object
            out = result(prompt, **kwargs)
            text = out[0]["generated_text"] if out else ""
            return {"text": text, "tokens_generated": 0}
        return {"text": str(result), "tokens_generated": 0}


class _Metrics:
    """Minimal metrics bag so adapters expose the same shape as ModelServer."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_time = 0.0


class ModelRegistry:
    """Registry of loaded model containers and engine registrations.

    Owns one ``ModelContainer`` per model_id (container = loader/compiler:
    safetensors -> .slnc via streaming compiler -> NumpyEngine). Also owns
    engine registrations (``register_engine``/``register``) for providers
    such as SloNetChatProvider that serve as the runtime engine.

    Loads are serialized so two callers asking for the same model share one
    container; different models can coexist until explicitly unloaded.
    """

    def __init__(self) -> None:
        self._containers: dict[str, ModelContainer] = {}
        self._servers: dict[str, Any] = {}
        self._default_id: str | None = None
        self._lock = threading.Lock()
        self._loading: set[str] = set()

    # ── lifecycle ──────────────────────────────────────────────────────

    def load(
        self,
        model_id: str,
        tokenizer: Any = None,
        verify: bool = False,
        replace: bool = False,
    ) -> ModelContainer:
        """Return a loaded container for *model_id*, loading if needed.

        If a container is already loaded for *model_id*, it is returned
        (callers share the instance). If *replace* is True, any existing
        container is unloaded first and a fresh one loaded.

        Args:
            model_id: Model identifier.
            tokenizer: Optional tokenizer passed to the container.
            verify: Run a trivial forward pass to verify the load.
            replace: Unload any existing container before loading.

        Returns:
            The loaded ``ModelContainer``.

        Raises:
            RuntimeError: If the model fails to load.
        """
        with self._lock:
            existing = self._containers.get(model_id)
            if existing is not None and not replace:
                logger.debug(
                    "ModelRegistry: reusing container for %s", model_id,
                    extra={"tag": "MODEL"},
                )
                return existing

            if replace and existing is not None:
                self._unload_locked(model_id)

            # Avoid duplicate concurrent loads of the same model.
            if model_id in self._loading:
                raise RuntimeError(f"Model {model_id} is already being loaded")

            self._loading.add(model_id)

        try:
            container = ModelContainer()
            ok = container.load(model_id, tokenizer=tokenizer, verify=verify)
            if not ok:
                raise RuntimeError(f"ModelContainer.load({model_id}) returned False")
        finally:
            with self._lock:
                self._loading.discard(model_id)
                if ok:
                    self._containers[model_id] = container

            logger.info(
                "ModelRegistry: loaded %s (total loaded=%d)",
                model_id, len(self._containers), extra={"tag": "MODEL"},
            )
            return container

    def get(self, model_id: str | None = None) -> Any:
        """Return the loaded container/engine by ID, or the default if omitted."""
        with self._lock:
            mid = model_id or self._default_id
            if mid is None:
                logger.debug("model_registry: no model_id and no default set")
                return None
            if mid in self._containers:
                return self._containers[mid]
            if mid in self._servers:
                return self._servers[mid]
            logger.debug(
                "model_registry: model '%s' not found (available: %s)",
                mid, list(self._containers) + list(self._servers),
            )
            return None

    def unload(self, model_id: str) -> bool:
        """Unload the container for *model_id*. Returns True if one was unloaded."""
        with self._lock:
            return self._unload_locked(model_id)

    def _unload_locked(self, model_id: str) -> bool:
        """Unload assuming the caller holds ``_lock``."""
        container = self._containers.pop(model_id, None)
        if container is None:
            return False
        container.unload()
        logger.debug(
            "ModelRegistry: unloaded %s", model_id, extra={"tag": "MODEL"},
        )
        return True

    def unload_all(self) -> int:
        """Unload every loaded container. Returns count unloaded."""
        with self._lock:
            count = len(self._containers)
            for model_id in list(self._containers):
                self._containers[model_id].unload()
            self._containers.clear()
        logger.info(
            "ModelRegistry: unloaded all (%d)", count, extra={"tag": "MODEL"},
        )
        return count

    # ── engine API (richer surface for providers / callers) ──────────────

    def register(
        self,
        model_id: str,
        model: Any,
        tokenizer: Any,
        make_default: bool = False,
        generate_timeout: float = 30.0,
        max_concurrent: int | None = None,
        enable_circuit_breaker: bool = True,
        process_guard: Any | None = None,
        idle_timeout_s: float = 0.0,
    ) -> _RegisteredModel:
        """Register an in-memory model + tokenizer under *model_id*.

        Accepts the full historical keyword set for API compatibility; the
        runtime engine remains the container path. Returns an adapter that
        exposes the engine interface.
        """
        adapter = _RegisteredModel(model_id, model, tokenizer)
        with self._lock:
            self._servers[model_id] = adapter
            if make_default or self._default_id is None:
                self._default_id = model_id
        logger.info(
            "ModelRegistry: registered '%s' (timeout=%ss)",
            model_id, generate_timeout, extra={"tag": "MODEL"},
        )
        self._emit_event("model.registered", model_id, replaced=model_id in self._containers)
        return adapter

    def register_engine(
        self, engine_id: str, provider: Any, make_default: bool = False
    ) -> None:
        """Register an inference engine provider under *engine_id*."""
        with self._lock:
            self._servers[engine_id] = provider
            if make_default or self._default_id is None:
                self._default_id = engine_id
        logger.info(
            "ModelRegistry: registered engine '%s' (make_default=%s)",
            engine_id, make_default, extra={"tag": "MODEL"},
        )
        self._emit_event("model.registered", engine_id, engine=True, make_default=make_default)

    def unregister(self, model_id: str) -> bool:
        """Unregister a model/engine (rich API). Returns True if removed."""
        with self._lock:
            server = self._servers.pop(model_id, None)
            if server is None:
                container = self._containers.pop(model_id, None)
                if container is None:
                    return False
                container.unload()
                if self._default_id == model_id:
                    self._default_id = next(iter(self._containers), None)
                logger.info(
                    "ModelRegistry: unregistered container '%s'", model_id,
                    extra={"tag": "MODEL"},
                )
                return True
            if hasattr(server, "set_status"):
                server.set_status("unloaded")
            if self._default_id == model_id:
                self._default_id = next(iter(self._servers), None)
        logger.info(
            "ModelRegistry: unregistered '%s'", model_id, extra={"tag": "MODEL"},
        )
        self._emit_event("model.unregistered", model_id)
        return True

    def iter_servers(self) -> list[tuple[str, Any]]:
        """Snapshot (model_id, entry) for all registered engines/containers."""
        with self._lock:
            items: list[tuple[str, Any]] = [
                (mid, self._servers[mid]) for mid in self._servers
            ]
            items += [(mid, self._containers[mid]) for mid in self._containers]
            return items

    def list_models(self) -> list[dict]:
        """List all registered models with status, metrics, and default flag."""
        with self._lock:
            entries: list[dict] = []
            for mid, server in self._servers.items():
                try:
                    entry = server.get_metrics_snapshot()
                except Exception:
                    entry = {"status": getattr(server, "status", "unknown")}
                if not isinstance(entry, dict):
                    entry = {"status": str(entry)}
                entry["model_id"] = mid
                entry["is_default"] = mid == self._default_id
                entries.append(entry)
            for mid, container in self._containers.items():
                cstatus = container.status()
                entry = dict(cstatus)
                entry["model_id"] = mid
                entry["is_default"] = mid == self._default_id
                entries.append(entry)
            return entries

    @property
    def default_id(self) -> str | None:
        """The default model id (explicitly set, or first loaded entry)."""
        with self._lock:
            if self._default_id is not None:
                return self._default_id
            if self._servers:
                return next(iter(self._servers), None)
            return next(iter(self._containers), None)

    @default_id.setter
    def default_id(self, model_id: str | None) -> None:
        with self._lock:
            if model_id is None:
                return
            if model_id in self._servers or model_id in self._containers:
                self._default_id = model_id

    def switch(
        self, model_id: str, tokenizer: Any = None, verify: bool = False
    ) -> ModelContainer:
        """Unload all other models and load *model_id* as the active one.

        Useful when only one model can be resident in memory at a time.
        Returns the newly loaded container.
        """
        with self._lock:
            others = [mid for mid in self._containers if mid != model_id]
            for mid in others:
                self._containers[mid].unload()
                self._containers.pop(mid, None)
            existing = self._containers.get(model_id)
            if existing is not None:
                return existing

        return self.load(model_id, tokenizer=tokenizer, verify=verify, replace=True)

    async def generate(
        self, prompt: str, model_id: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Generate using the specified or default registered engine/entry.

        Delegates generation to the registered engine (``SloNetChatProvider``
        or similar) or container. Generation is owned by the engine — the
        registry only routes to it.
        """
        entry = self.get(model_id)
        if entry is None:
            raise RuntimeError(
                "No model registered"
                + (f" (requested '{model_id}')" if model_id else "")
            )
        if isinstance(entry, ModelContainer):
            # Container is loader-only; delegate generation to SloNetChatProvider
            # built from the container's compiled .slnc artifact.
            slnc_path = entry.slnc_path
            if slnc_path is None:
                raise RuntimeError(
                    f"Container '{model_id or self._default_id}' has no .slnc path"
                )
            from domain.inference._internal.slonet_provider import SloNetChatProvider

            provider = SloNetChatProvider.from_slnc(
                slnc_path,
                model_id=entry.model_id or "unknown",
                tokenizer=entry.tokenizer,
            )
            result = provider.generate(prompt, **kwargs)
            if hasattr(result, "__await__"):
                result = await result
            if isinstance(result, dict):
                return result
            return {"text": str(result), "tokens_generated": 0}
        if hasattr(entry, "generate"):
            result = entry.generate(prompt, **kwargs)
            if hasattr(result, "__await__"):
                result = await result
            if isinstance(result, dict):
                return result
            return {"text": str(result), "tokens_generated": 0}
        raise RuntimeError(
            f"Entry '{model_id or self._default_id}' has no generation path"
        )

    def _emit_event(self, event_name: str, model_id: str, **extra: Any) -> None:
        """Emit a model registry event; never raises."""
        try:
            from domain.infrastructure._internal import event_bus

            bus = event_bus.get_event_bus()
        except Exception as exc:
            logger.debug("Silent exception: %s", exc, extra={"tag": "MODEL"})
            return
        data = {"model_id": model_id}
        data.update(extra)
        try:
            bus.emit_sync(event_name, data, source="model_registry")
        except Exception as exc:
            logger.debug("Silent exception: %s", exc, extra={"tag": "MODEL"})

    def reset_metrics(self) -> None:
        """Reset all engine metrics counters and set status READY.

        Safe to call when nothing is registered — no-op.
        """
        from domain.infrastructure._internal.model_status import ModelStatus

        with self._lock:
            servers = list(self._servers.items())
        for mid, server in servers:
            try:
                metrics = getattr(server, "metrics", None)
                if metrics is not None:
                    server.metrics = type(metrics)()
                if hasattr(server, "set_status"):
                    server.set_status(ModelStatus.READY)
            except Exception as exc:  # pragma: no cover — defensive
                logger.warning(
                    "ModelRegistry: reset_metrics failed for '%s': %s",
                    mid, exc, extra={"tag": "MODEL"},
                )

    # ── status ─────────────────────────────────────────────────────────

    def list_loaded(self) -> list[str]:
        """Return model IDs of currently loaded containers."""
        with self._lock:
            return sorted(self._containers.keys())

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._containers or model_id in self._servers

    def status(self) -> dict[str, Any]:
        """Structured summary of all loaded containers."""
        with self._lock:
            return {
                "loaded_count": len(self._containers),
                "loaded_models": sorted(self._containers.keys()),
                "loading": sorted(self._loading),
                "containers": {
                    mid: c.status() for mid, c in self._containers.items()
                },
            }

    def health_summary(self) -> dict[str, Any]:
        """Health-shaped summary across engines and containers.

        Exposes the keys the older engine-backed registry exposed so health
        consumers don't need to know about containers.
        """
        models = self.list_models()

        def status_of(m: dict) -> str:
            status = m.get("status")
            if status:
                return str(status)
            return "ready" if m.get("ready") else "unknown"

        loaded = [m for m in models if status_of(m) in ("ready", "degraded")]
        degraded = any(status_of(m) == "degraded" for m in models)
        errors = [m for m in models if status_of(m) == "error"]
        return {
            "models_loaded": len(loaded),
            "models_registered": len(models),
            "healthy": bool(models) and not degraded and not errors,
            "degraded": degraded,
            "has_errors": bool(errors),
            "default_model": self.default_id,
            "models": models,
        }

    def __len__(self) -> int:
        with self._lock:
            return len(self._containers) + len(self._servers)

    def __contains__(self, model_id: str) -> bool:
        return self.is_loaded(model_id)


# Module-level singleton
_registry_instance = None
_registry_lock = threading.Lock()


def get_model_registry():
    """Return the process-wide ModelRegistry singleton."""
    global _registry_instance
    if _registry_instance is None:
        with _registry_lock:
            if _registry_instance is None:
                _registry_instance = ModelRegistry()
    return _registry_instance
