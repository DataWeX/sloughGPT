"""Tests for apps/api/server/state.py — ModelRegistry integration.

server.state.model falls back to the ModelRegistry when the ServerState
AtomicRef is None but a model is loaded in the registry under
state.model_type.
"""

from __future__ import annotations

import pytest

import state


class _AtomicRef:
    """Minimal AtomicRef stand-in for tests."""

    def __init__(self, initial=None):
        self._value = initial

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _FakeServerState:
    def __init__(self):
        self.model = _AtomicRef(None)
        self.model_type = _AtomicRef(None)
        self.provider = _AtomicRef(None)
        self.tokenizer = _AtomicRef(None)
        self.checkpoint = _AtomicRef(None)
        self.soul_engine = _AtomicRef(None)
        self.current_soul = _AtomicRef(None)
        self.gen_config = _AtomicRef(None)
        self.model_request_logger = _AtomicRef(None)


class _FakeContainer:
    def __init__(self, model_id, engine):
        self._model_id = model_id
        self._engine = engine

    @property
    def is_ready(self):
        return self._engine is not None

    @property
    def engine(self):
        return self._engine

    @property
    def model_id(self):
        return self._model_id

    def status(self):
        return {"model_id": self._model_id, "ready": self.is_ready}


class TestStateRegistryFallback:
    def _reset(self, fake):
        """Point state.get_server_state at a fake and reset module state."""
        state.get_server_state = lambda: fake
        # Clear any shadowed model_registry from __dict__ and reset _registry
        state.__dict__.pop("model_registry", None)
        state._registry = None

    def test_model_registry_returns_singleton(self):
        self._reset(_FakeServerState())
        registry1 = state.model_registry
        registry2 = state.model_registry
        assert registry1 is registry2
        from domain.infrastructure._internal.model_registry import ModelRegistry

        assert isinstance(registry1, ModelRegistry)

    def test_model_returns_atomicref_value_when_set(self, monkeypatch):
        fake = _FakeServerState()
        fake.model.set("direct-model")
        self._reset(fake)
        monkeypatch.setattr(state, "get_server_state", lambda: fake)
        assert state.model == "direct-model"

    def test_model_falls_back_to_registry_engine(self, monkeypatch):
        fake = _FakeServerState()
        fake.model.set(None)  # AtomicRef empty
        fake.model_type.set("gpt2")
        self._reset(fake)
        monkeypatch.setattr(state, "get_server_state", lambda: fake)

        engine = object()
        container = _FakeContainer("gpt2", engine)
        reg = state.model_registry
        reg._containers["gpt2"] = container

        assert state.model is engine

    def test_model_returns_none_when_nothing_loaded(self, monkeypatch):
        fake = _FakeServerState()
        fake.model.set(None)
        fake.model_type.set(None)
        self._reset(fake)
        monkeypatch.setattr(state, "get_server_state", lambda: fake)
        assert state.model is None

    def test_model_returns_none_when_registry_has_no_container(
        self, monkeypatch
    ):
        fake = _FakeServerState()
        fake.model.set(None)
        fake.model_type.set("gpt2")
        self._reset(fake)
        monkeypatch.setattr(state, "get_server_state", lambda: fake)
        # Registry has no "gpt2" container
        assert state.model is None
