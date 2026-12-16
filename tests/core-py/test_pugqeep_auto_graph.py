"""PGQ compute graph: edge-carried values, cycle validation, failure
cascade — and auto_calculate ported onto the graph as a chunk chain.

The graph semantics under test are the ones a compute graph needs and
the old depends_on gating lacked: values flow along edges (fan-in via
dep_results), cycles fail fast instead of pending forever, and a
failed dependency fails its dependents instead of stranding them.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from domain.infrastructure._internal.pugqeep.auto_graph import build_auto_calculate_graph
from domain.infrastructure._internal.pugqeep.engine import Engine, ProcessStatus


def _wait_all_done(engine: Engine, procs, timeout: float = 20.0) -> None:
    """Drive dispatch until every proc reaches a terminal state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        engine.dispatch()
        if all(p.is_done for p in procs):
            return
        time.sleep(0.05)
    raise AssertionError(f"procs not done within {timeout}s: {[p.status for p in procs]}")


class TestDepResultsEdges:
    def test_fan_in_receives_both_dep_results(self):
        engine = Engine("test-auto-graph")
        engine.tree("t", pool_workers=2)
        try:
            a = engine.spawn(lambda: 2, name="a", tree="t")
            b = engine.spawn(lambda: 3, name="b", tree="t")

            def _sum(dep_results=None):
                return dep_results[a.id] + dep_results[b.id]

            c = engine.spawn(
                _sum, name="c", tree="t", depends_on=[a.id, b.id], pass_dep_results=True
            )
            _wait_all_done(engine, [a, b, c])
            assert c.status == ProcessStatus.COMPLETED
            assert c.result == 5
        finally:
            engine.stop()


class TestCycleValidation:
    def test_cycle_raises(self):
        engine = Engine("test-auto-graph")
        try:
            a = engine.spawn(lambda: 1, name="a")
            b = engine.spawn(lambda: 2, name="b", depends_on=[a.id])
            a.depends_on = [b.id]
            with pytest.raises(ValueError, match="cycle"):
                engine.validate_graph()
        finally:
            engine.stop()

    def test_acyclic_graph_validates(self):
        engine = Engine("test-auto-graph")
        try:
            a = engine.spawn(lambda: 1, name="a")
            b = engine.spawn(lambda: 2, name="b", depends_on=[a.id])
            c = engine.spawn(lambda: 3, name="c", depends_on=[a.id, b.id])
            engine.validate_graph()
            assert c.depends_on == [a.id, b.id]
        finally:
            engine.stop()


class TestFailureCascade:
    def test_failed_dep_fails_dependent_without_running_it(self):
        engine = Engine("test-auto-graph")
        engine.tree("t", pool_workers=2)
        ran: list[bool] = []
        try:

            def _boom():
                raise RuntimeError("boom")

            def _child(dep_results=None):
                ran.append(True)
                return "should not run"

            dep = engine.spawn(_boom, name="dep", tree="t")
            child = engine.spawn(
                _child, name="child", tree="t", depends_on=[dep.id], pass_dep_results=True
            )
            _wait_all_done(engine, [dep, child])
            assert dep.status == ProcessStatus.FAILED
            assert child.status == ProcessStatus.FAILED
            assert dep.id in child.error
            assert ran == []
        finally:
            engine.stop()


def _tiny_model(activation: str):
    from domain.training._internal.slonet import SloTransformer

    rng = np.random.default_rng(1)
    model = SloTransformer(
        vocab_size=128,
        n_embed=32,
        n_layer=2,
        n_head=4,
        max_seq_len=64,
        activation=activation,
    )
    prompt = [int(t) for t in rng.integers(0, 128, size=8)]
    return model, prompt


class TestAutoCalculateGraph:
    @pytest.mark.parametrize("activation", ["gelu", "silu"])
    def test_chunk_chain_matches_direct_calculate(self, activation):
        model, prompt = _tiny_model(activation)
        engine = Engine("test-auto-graph")
        engine.tree("t", pool_workers=2)
        try:
            procs = build_auto_calculate_graph(engine, model, prompt, [5, 5, 10])
            _wait_all_done(engine, procs)
            assert [p.status for p in procs] == [ProcessStatus.COMPLETED] * 3
            direct = model.auto_calculate(prompt, max_new_tokens=20, temperature=0.0)
            assert procs[-1].result == direct
        finally:
            engine.stop()

    def test_stop_token_short_circuits_later_chunks(self):
        model, prompt = _tiny_model("gelu")
        eos = model.auto_calculate(prompt, max_new_tokens=5, temperature=0.0)[-1]
        engine = Engine("test-auto-graph")
        engine.tree("t", pool_workers=2)
        try:
            procs = build_auto_calculate_graph(
                engine, model, prompt, [5, 5], temperature=0.0, eos_token=eos
            )
            _wait_all_done(engine, procs)
            # Stop semantics match one direct call: generation ends at
            # the first EOS sampled, later chunks return ids unchanged.
            direct = model.auto_calculate(prompt, 10, temperature=0.0, eos_token=eos)
            assert procs[-1].result == direct
            assert procs[-1].result[-1] == eos
            assert len(procs[-1].result) < len(prompt) + 10
        finally:
            engine.stop()
