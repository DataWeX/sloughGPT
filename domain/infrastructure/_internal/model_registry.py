"""Model registry — manages multiple ModelContainer instances.

Modular interoperability layer: keyed by model_id, it owns load / unload /
switch lifecycle across containers so callers (API, CLI, background jobs)
share a single runtime model instance instead of each re-loading weights.

Thread-safe: all mutating operations hold ``_lock``. Iteration/versioning is
left to grib.

Usage::

    registry = ModelRegistry()
    engine = registry.load("gpt2").engine  # or container.generate(...)
    text = registry.get("gpt2").generate("Hello", max_new_tokens=20)
    registry.unload("gpt2")
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from .model_container import ModelContainer

logger = logging.getLogger("slo.infrastructure.model_registry")


class ModelRegistry:
    """Registry of loaded model containers.

    Owns one ``ModelContainer`` per model_id. Loads are serialized so two
    callers asking for the same model share one container; different models
    can coexist until explicitly unloaded.
    """

    def __init__(self) -> None:
        self._containers: dict[str, ModelContainer] = {}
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

    def get(self, model_id: str) -> ModelContainer | None:
        """Return the loaded container for *model_id*, or None if not loaded."""
        with self._lock:
            return self._containers.get(model_id)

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

    def switch(self, model_id: str, tokenizer: Any = None, verify: bool = False) -> ModelContainer:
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

    # ── status ─────────────────────────────────────────────────────────

    def list_loaded(self) -> list[str]:
        """Return model IDs of currently loaded containers."""
        with self._lock:
            return sorted(self._containers.keys())

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._containers

    @property
    def default_id(self) -> str | None:
        """The first loaded model id, or None if nothing is loaded.

        The container registry has no explicit default concept; the oldest
        loaded model serves as the default for health/reporting consumers.
        """
        with self._lock:
            return next(iter(self._containers), None)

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
        """Health-shaped summary for the controller/health route.

        Exposes the same keys the older engine-backed registry exposed so
        health consumers don't need to know about containers.
        """
        with self._lock:
            containers = dict(self._containers)
        models = []
        healthy = degraded = has_errors = False
        for mid, container in containers.items():
            status = container.status()
            healthy = healthy or bool(status.get("ready"))
            if status.get("ready"):
                pass
            # Containers don't carry a degraded/error flag in the new model;
            # treat a non-ready container as degraded and a hard error as error.
            ready = bool(status.get("ready"))
            if not ready:
                degraded = True
            models.append(
                {
                    "model_id": mid,
                    "is_default": mid == self.default_id,
                    "ready": ready,
                    "engine": status.get("engine"),
                }
            )
        default_id = self.default_id
        if default_id is None and models:
            default_id = models[0]["model_id"]
        return {
            "models_loaded": len(containers),
            "models_registered": len(containers),
            "healthy": bool(containers) and not degraded and not has_errors,
            "degraded": degraded,
            "has_errors": has_errors,
            "default_model": default_id,
            "models": models,
        }

    def __len__(self) -> int:
        with self._lock:
            return len(self._containers)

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
