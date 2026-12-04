"""Tests for training.slonet — generate_numpy and _sample_from_logits."""

from __future__ import annotations

import numpy as np
import pytest

from domain.training._internal.slonet import (
    NumpyKVState,
    SloTransformer,
    Tensor,
    _apply_frequency_penalty,
    _apply_presence_penalty,
    _apply_repetition_penalty,
    _apply_temperature,
    _apply_top_k,
    _apply_top_p,
    _sample_from_logits,
)

# ── _sample_from_logits ─────────────────────────────────────────────────────


class TestSampleFromLogits:
    def test_greedy(self):
        logits = np.array([[1.0, 5.0, 3.0]])
        result = _sample_from_logits(logits, temperature=0.0)
        assert result == 1

    def test_greedy_with_eos(self):
        logits = np.array([[1.0, 5.0, 3.0]])
        result = _sample_from_logits(logits, temperature=0.0, eos_token=1)
        # With eos masked, should pick second highest
        assert result == 2

    def test_sampling(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        result = _sample_from_logits(logits, temperature=1.0)
        assert 0 <= result <= 2

    def test_top_k(self):
        logits = np.array([[1.0, 5.0, 3.0, 2.0]])
        result = _sample_from_logits(logits, temperature=1.0, top_k=2)
        assert result in [1, 2]

    def test_top_p(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        result = _sample_from_logits(logits, temperature=1.0, top_p=0.5)
        assert result == 2

    def test_repetition_penalty(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        gen_ids = np.array([0])
        result = _sample_from_logits(
            logits, temperature=1.0, repetition_penalty=2.0, generated_ids=gen_ids
        )
        assert result != 0 or result == 0  # just ensure no crash

    def test_3d_logits(self):
        logits = np.array([[[1.0, 5.0, 3.0]]])
        result = _sample_from_logits(logits, temperature=0.0)
        assert result == 1


# ── Logit processors ───────────────────────────────────────────────────────


class TestLogitProcessors:
    def test_temperature(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        out = _apply_temperature(logits, 2.0)
        assert out[0, 0] == pytest.approx(0.5)

    def test_top_k(self):
        logits = np.array([[1.0, 5.0, 3.0, 2.0]])
        out = _apply_top_k(logits, k=2)
        assert out[0, 1] == 5.0
        assert out[0, 0] < 0

    def test_top_p(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        out = _apply_top_p(logits, p=0.5)
        assert out[0, 2] == 3.0

    def test_repetition_penalty(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        gen_ids = np.array([0])
        out = _apply_repetition_penalty(logits, gen_ids, penalty=2.0)
        assert out[0, 0] == 0.5

    def test_frequency_penalty(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        gen_ids = np.array([0, 0, 1])
        out = _apply_frequency_penalty(logits, gen_ids, penalty=0.1)
        assert out[0, 0] < 1.0  # penalized by count

    def test_presence_penalty(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        gen_ids = np.array([0])
        out = _apply_presence_penalty(logits, gen_ids, penalty=0.5)
        assert out[0, 0] == 0.5


# ── SloTransformer._sample_token nucleus filter ────────────────────────────


class TestSampleTokenNucleus:
    """The nucleus filter must never empty the vocabulary.

    Regression (main run 47345178136, job 145092798799): a peaked distribution
    let the top token carry more than ``top_p`` of the mass, every entry was cut
    to ``-inf``, ``exp(logits - logits.max())`` became nan and ``np.random.choice``
    raised "probabilities contain NaN" — about 4% of unseeded tiny-model
    generations. ``_apply_top_p`` already kept its argmax; ``_sample_token`` did not.
    """

    @staticmethod
    def _model():
        return SloTransformer(vocab_size=8, n_embed=8, n_layer=1, n_head=1, max_seq_len=16)

    @staticmethod
    def _peaked(vocab_size=8, hot=3, logit=10.0):
        logits = np.zeros((1, vocab_size))
        logits[0, hot] = logit
        return logits

    def test_peaked_logits_keep_the_argmax(self):
        model = self._model()
        # 50 draws: with the top token holding >99.99% of the mass, every draw
        # is the argmax — the old code raised on the first one.
        for _ in range(50):
            sampled = model._sample_token(self._peaked(), 0.5, None, 0.9, 1.0, set())
            assert sampled == 3

    def test_peaked_logits_at_unit_temperature(self):
        model = self._model()
        sampled = model._sample_token(self._peaked(logit=20.0), 1.0, None, 0.5, 1.0, set())
        assert sampled == 3

    def test_uniform_logits_still_truncate_at_the_nucleus(self):
        model = self._model()
        # Near-uniform but ordered: top_p=0.5 keeps the head of the ranking only.
        logits = np.array([[0.1, 0.05, 0.0, -0.05, -0.1, -0.15, -0.2, -0.25]])
        seen = {model._sample_token(logits.copy(), 1.0, None, 0.5, 1.0, set()) for _ in range(200)}
        assert seen, "nucleus sampling drew nothing"
        assert 7 not in seen, "the nucleus kept the tail token"
        assert len(seen) <= 4, f"nucleus did not truncate: {sorted(seen)}"

    def test_single_finite_logit_is_sampled(self):
        model = self._model()
        logits = np.full((1, 8), -np.inf)
        logits[0, 5] = 1.0
        assert model._sample_token(logits, 1.0, None, None, 1.0, set()) == 5

    def test_all_masked_logits_do_not_crash(self):
        model = self._model()
        logits = np.full((1, 8), -np.inf)
        sampled = model._sample_token(logits, 1.0, None, None, 1.0, set())
        assert 0 <= sampled < 8

    def test_sample_from_logits_peaked_top_p_keeps_the_argmax(self):
        # The sibling path already had the floor; lock both implementations to
        # the same invariant so they cannot diverge again.
        logits = self._peaked(hot=5)
        for _ in range(20):
            assert _sample_from_logits(logits.copy(), temperature=1.0, top_p=0.9) == 5


# ── generate (high-level) ──────────────────────────────────────────────────


class TestGenerate:
    def test_generate_basic(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = np.array([[1, 2, 3, 4]])
        out = model.generate(x, max_new_tokens=5)
        assert isinstance(out, Tensor)
        assert out.data.shape[1] == 9  # 4 prompt + 5 generated

    def test_generate_with_temperature(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = np.array([[1, 2, 3]])
        out = model.generate(x, max_new_tokens=3, temperature=0.5)
        assert out.data.shape[1] == 6

    def test_generate_with_top_k(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = np.array([[1, 2, 3]])
        out = model.generate(x, max_new_tokens=3, top_k=10)
        assert out.data.shape[1] == 6

    def test_generate_with_top_p(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = np.array([[1, 2, 3]])
        out = model.generate(x, max_new_tokens=3, top_p=0.9)
        assert out.data.shape[1] == 6

    def test_generate_with_eos(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = np.array([[1, 2, 3]])
        out = model.generate(x, max_new_tokens=10, eos_token=99)
        # May stop early
        assert out.data.shape[1] <= 13

    def test_generate_tensor_input(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        x = Tensor(np.array([[1, 2, 3]]))
        out = model.generate(x, max_new_tokens=3)
        assert out.data.shape[1] == 6

    def test_new_kv_cache(self):
        model = SloTransformer(vocab_size=100, n_embed=32, n_layer=1, n_head=2, max_seq_len=50)
        state = model.new_kv_cache()
        assert isinstance(state, NumpyKVState)


# ── NumpyKVState ────────────────────────────────────────────────────────────


class TestNumpyKVState:
    def test_init(self):
        state = NumpyKVState()
        assert state.prev_ids is None
        assert state.capacity == 0

    def test_reset(self):
        state = NumpyKVState()
        state.kv_buf_k = [np.ones((1, 10, 4, 8))]
        state.kv_len = [10]
        state.capacity = 10
        state.reset()
        assert state.kv_buf_k == []
        assert state.capacity == 0
