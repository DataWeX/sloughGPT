"""infrastructure — Core infrastructure (config, event bus, lifecycle, errors).

Public API:
    AppConfig, get_config, reload_config
    EventBus, get_event_bus
    LifecycleManager, LifecyclePhase
    AppError, ErrorCode
    SloughInstance (lazy — embeddable core facade, card 20261116_095706)
"""

from __future__ import annotations

from domain.infrastructure._internal import artifact_registry
from domain.infrastructure._internal.config import (
    AppConfig,
    ConfigManager,
    get_config,
    get_config_manager,
    reload_config,
    set_config_manager,
)
from domain.infrastructure._internal.database import get_db
from domain.infrastructure._internal.errors import (
    AppError,
    ErrorCode,
    classify_exception,
    emit_error_event,
)
from domain.infrastructure._internal.event_buffer import get_event_buffer
from domain.infrastructure._internal.event_bus import (
    EventBus,
    get_event_bus,
)
from domain.infrastructure._internal.lifecycle import (
    LifecycleManager,
    LifecyclePhase,
)
from domain.infrastructure._internal.output_buffer import get_server_buffer

_LAZY_IMPORTS = {
    "get_event_buffer": ("._internal.event_buffer", "get_event_buffer"),
    "get_server_buffer": ("._internal.output_buffer", "get_server_buffer"),
    "get_lifecycle_manager": ("._internal.lifecycle", "get_lifecycle_manager"),
    "try_register": ("._internal.artifact_registry", "try_register"),
    "SLNCCompiler": ("._internal.slnc.compiler", "SLNCCompiler"),
    "DatasetRepository": ("._internal.entity_repositories", "DatasetRepository"),
    "KnowledgeRepository": ("._internal.entity_repositories", "KnowledgeRepository"),
    "artifact_registry": ("._internal.artifact_registry", None),
    # Lazy: hf_hub imports `requests` + `downcraft` at module scope, so it is
    # kept off the cold-start path (peer manifest serving is a rare call).
    "build_model_manifest": ("._internal.hf_hub", "build_model_manifest"),
    "resolve_cached_path": ("._internal.hf_hub", "resolve_cached_path"),
    # Route-surface reads (card 20261101_140447) — mapped to the _internal
    # modules because that is what reads them today: tests/test_training_distill
    # patches domain.infrastructure._internal.{model_registry,server_state}
    # and consumed through this facade, so the facade binds there (facade
    # binding rule: map to the module the tests actually patch). Consumers
    # that import domain.infrastructure.server_state directly (lora.py,
    # routers/souls.py, …) bypass this entry; AppError is already eager here.
    "get_model_registry": ("._internal.model_registry", "get_model_registry"),
    "get_server_state": ("._internal.server_state", "get_server_state"),
    "get_state_capture": ("._internal.state_capture", "get_state_capture"),
    # Embeddable core facade (card 20261116_095706) — lazy so importing the
    # barrel for route-surface reads never pulls the instance/lifecycle
    # machinery onto the cold-start path.
    "SloughInstance": ("._internal.instance", "SloughInstance"),
    "create_instance": ("._internal.instance", "create_instance"),
}


def __getattr__(name):
    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        import importlib

        mod = importlib.import_module(module_path, package=__name__)
        return mod if attr is None else getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AppConfig",
    "get_config",
    "reload_config",
    "ConfigManager",
    "get_config_manager",
    "set_config_manager",
    "get_db",
    "EventBus",
    "get_event_bus",
    "LifecycleManager",
    "LifecyclePhase",
    "get_lifecycle_manager",
    "AppError",
    "ErrorCode",
    "artifact_registry",
    "build_model_manifest",
    "classify_exception",
    "resolve_cached_path",
    "emit_error_event",
    "get_event_buffer",
    "get_server_buffer",
    "try_register",
    "SLNCCompiler",
    "DatasetRepository",
    "KnowledgeRepository",
    # Route-surface reads (card 20261101_140447)
    "get_model_registry",
    "get_server_state",
    "get_state_capture",
    # Embeddable core facade (card 20261116_095706)
    "SloughInstance",
    "create_instance",
]
