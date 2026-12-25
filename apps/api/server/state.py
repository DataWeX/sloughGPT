"""
Shared server state — thread-safe global variables with atomic access.

Backward-compatible module that delegates to the ``ServerState`` singleton.

All reads and writes go through ``get_server_state()`` so there is a single
source of truth.  The old ``import state; state.model = x`` pattern still works.

Allows::

    import state
    state.model = new_model
    m = state.model
"""

from __future__ import annotations

from threading import Lock
from typing import Any

from domain.infrastructure.server_state import get_server_state
from domain.infrastructure.model_registry import get_model_registry

# Names that map directly to ServerState AtomicRef fields
_DIRECT_REFS = frozenset(
    {
        "model",
        "tokenizer",
        "model_type",
        "checkpoint",
        "soul_engine",
        "current_soul",
        "gen_config",
        "model_request_logger",
        "provider",
    }
)

# Names that map to plain attributes on ServerState
_PLAIN_ATTRS = frozenset(
    {
        "torch_available",
        "training_active",
    }
)

# Legacy names that no longer exist on ServerState but may be referenced
_DEPRECATED = frozenset(
    {
        "autoload_skipped",
        "_self_train_proc",
    }
)

# Lazy singleton: the process-wide ModelRegistry is the source of truth for
# loaded model containers. server_state.model falls back to it when the
# AtomicRef is None.
_registry_lock = Lock()


def _get_registry() -> "ModelRegistry":
    """Return the process-wide ModelRegistry singleton."""
    return get_model_registry()


def __getattr__(name: str) -> Any:
    """Resolve ``state.model`` to the underlying value via ServerState.

    ``state.model`` falls back to the ``ModelRegistry``: when the
    ServerState AtomicRef is ``None`` but a model is loaded in the registry
    under ``state.model_type``, the registry's container (loader artifact)
    is returned. This makes server state read from the registry as a source
    of truth.

    ``state.model_registry`` returns the module-level ModelRegistry singleton.
    """
    if name == "model_registry":
        return _get_registry()
    if name in _DIRECT_REFS:
        value = getattr(get_server_state(), name).get()
        if value is not None:
            return value
        # Fall back to the registry for 'model' when the AtomicRef is empty.
        if name == "model":
            model_type = getattr(get_server_state(), "model_type").get()
            if model_type is not None:
                container = _get_registry().get(model_type)
                if container is not None and container.is_ready:
                    # Return the engine when present (legacy behavior),
                    # otherwise the loader-only container itself.
                    return getattr(container, "engine", container)
        return None
    if name in _PLAIN_ATTRS:
        return getattr(get_server_state(), name)
    if name in _DEPRECATED:
        return None
    raise AttributeError(f"module 'state' has no attribute '{name}'")


def __setattr__(name: str, value: Any) -> None:
    """Resolve ``state.model = x`` to ``ServerState.model.set(x)``."""
    if name in _DIRECT_REFS:
        getattr(get_server_state(), name).set(value)
        return
    if name in _PLAIN_ATTRS:
        setattr(get_server_state(), name, value)
        return
    if name in _DEPRECATED:
        return  # silently ignore deprecated writes
    raise AttributeError(f"module 'state' has no attribute '{name}'")
