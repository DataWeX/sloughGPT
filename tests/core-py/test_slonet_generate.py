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
    _nucleus_mask,
    _nucleus_ranking,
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


# ── nucleus by partial selection ───────────────────────────────────────────


def _reference_apply_top_p(logits: np.ndarray, p: float) -> np.ndarray:
    """The full-sort implementation `_apply_top_p` used before the selection split."""
    if p <= 0.0 or p >= 1.0:
        return logits
    sorted_idx = np.argsort(-logits, axis=-1)
    sorted_logits = np.take_along_axis(logits, sorted_idx, axis=-1)
    probs = np.exp(sorted_logits - sorted_logits.max(axis=-1, keepdims=True))
    probs = probs / (probs.sum(axis=-1, keepdims=True) + 1e-10)
    cumsum = np.cumsum(probs, axis=-1)
    remove = cumsum > p
    remove[:, 1:] = remove[:, :-1]
    remove[:, 0] = False  # always keep at least the top token
    for b in range(logits.shape[0]):
        logits[b, sorted_idx[b, remove[b]]] = -1e9
    return logits


def _reference_nucleus_mask(probs: np.ndarray, p: float, *, keep_boundary: bool) -> np.ndarray:
    """Rank by full sort, apply the prefix rule, return the kept set as a mask.

    ``kind="stable"`` makes the tie order index order, which is the tie-break
    `_nucleus_mask` documents; a quicksort reference would be arbitrary there.
    """
    order = np.argsort(-probs, kind="stable")
    cumsum = np.cumsum(probs[order])
    crossing = int(np.searchsorted(cumsum, p * probs.sum(), side="right"))
    keep = crossing + 1 if keep_boundary else crossing
    keep = min(max(keep, 1), len(order))
    mask = np.zeros(probs.shape[0], dtype=bool)
    mask[order[:keep]] = True
    return mask


class TestNucleusMask:
    """`_nucleus_mask` must keep exactly the set the full sort kept.

    The nucleus is a prefix of the probability ranking, but only the *set*
    matters to both callers, so the mask is the contract. The risk is a
    one-token drift at the boundary, so every case compares against the
    full-sort reference.
    """

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("vocab", [7, 64, 300])
    @pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.999])
    def test_apply_top_p_mask_matches_full_sort(self, seed, vocab, p):
        rng = np.random.default_rng(seed)
        logits = (rng.normal(size=(1, vocab)) * 2.0).astype(np.float32)
        expected = _reference_apply_top_p(logits.copy(), p)
        actual = _apply_top_p(logits.copy(), p)
        np.testing.assert_array_equal(actual != -1e9, expected != -1e9)

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("keep_boundary", [True, False])
    @pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.999])
    def test_mask_matches_full_sort(self, seed, keep_boundary, p):
        rng = np.random.default_rng(seed)
        logits = (rng.normal(size=512) * 1.5).astype(np.float32)
        probs = np.exp(logits - logits.max())
        expected = _reference_nucleus_mask(probs, p, keep_boundary=keep_boundary)
        actual = _nucleus_mask(probs, p, keep_boundary=keep_boundary)
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("keep_boundary", [True, False])
    @pytest.mark.parametrize("p", [0.05, 0.5, 0.9])
    def test_boundary_ties_keep_exactly_the_rule_count(self, keep_boundary, p):
        # Every token identical: the cutoff falls inside one huge tie group, so
        # the fill-by-lowest-index rule is what decides membership. The mask
        # must hold exactly the rule's count — not the whole tie group.
        probs = np.ones(500, dtype=np.float64)
        expected = _reference_nucleus_mask(probs, p, keep_boundary=keep_boundary)
        actual = _nucleus_mask(probs, p, keep_boundary=keep_boundary)
        np.testing.assert_array_equal(actual, expected)
        assert int(actual.sum()) == int(expected.sum()) < 500

    def test_floor_is_the_argmax(self):
        logits = np.zeros(64)
        logits[17] = 12.0
        probs = np.exp(logits - logits.max())
        for keep_boundary in (True, False):
            mask = _nucleus_mask(probs, 0.01, keep_boundary=keep_boundary)
            assert np.flatnonzero(mask).tolist() == [17]

    def test_uniform_distribution_spans_the_vocabulary(self):
        # Degenerate case: with p=0.9 the nucleus covers almost everything, so
        # the cutoff must land near the end of the ranking, not truncate early.
        probs = np.ones(500, dtype=np.float64)
        mask = _nucleus_mask(probs, 0.9, keep_boundary=False)
        assert 449 <= int(mask.sum()) <= 450

    def test_apply_top_p_still_mutates_in_place(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        out = _apply_top_p(logits, p=0.5)
        assert out is logits  # callers rely on the in-place contract
        assert out[0, 0] == -1e9

    def test_no_drift_on_a_large_peaked_vocabulary(self):
        # 50k vocab, one dominant token: the kept set must be that token alone.
        logits = np.zeros(50_257, dtype=np.float32)
        logits[4321] = 30.0
        probs = np.exp(logits - logits.max())
        mask = _nucleus_mask(probs, 0.9, keep_boundary=False)
        assert np.flatnonzero(mask).tolist() == [4321]

    def test_above_mean_reduction_matches_full_sort(self):
        # The fast path the benchmark measures: a Zipf(1.5) tail where the
        # above-mean tokens already carry p, so the tail is never ordered. It
        # must be byte-identical to the full sort -- and it must actually be the
        # reduced path, or this test would pass while proving nothing.
        vocab = 50_257
        logits = (-1.5 * np.log(np.arange(1, vocab + 1))).astype(np.float32)
        probs = np.exp(logits - logits.max())
        ranked = _nucleus_ranking(probs, 0.9 * probs.sum(), probs.sum())
        assert len(ranked) < vocab, "the reduction did not fire; test is vacuous"
        for keep_boundary in (True, False):
            expected = _reference_nucleus_mask(probs, 0.9, keep_boundary=keep_boundary)
            actual = _nucleus_mask(probs, 0.9, keep_boundary=keep_boundary)
            np.testing.assert_array_equal(actual, expected)

    def test_tie_heavy_peaked_row_matches_full_sort(self):
        # The shape that made partial selection slow: one spike plus 50k tied
        # floor tokens, with a nucleus spanning ~29k of them. The mask must be
        # identical to the full sort's, not merely the same size.
        logits = np.where(np.arange(50_257) == 7, 0.0, -12.0).astype(np.float32)
        probs = np.exp(logits - logits.max())
        for keep_boundary in (True, False):
            expected = _reference_nucleus_mask(probs, 0.9, keep_boundary=keep_boundary)
            actual = _nucleus_mask(probs, 0.9, keep_boundary=keep_boundary)
            np.testing.assert_array_equal(actual, expected)
            assert 20_000 < int(actual.sum()) < 40_000  # the nucleus really is huge

    def test_degenerate_total_falls_back_to_the_first_token(self):
        probs = np.zeros(16, dtype=np.float32)
        mask = _nucleus_mask(probs, 0.9, keep_boundary=False)
        assert np.flatnonzero(mask).tolist() == [0]

    def test_p_one_is_a_no_op(self):
        logits = np.arange(8, dtype=np.float32).reshape(1, 8)
        np.testing.assert_array_equal(_apply_top_p(logits.copy(), 1.0), logits)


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


# ── generate_numpy parity with the training forward ────────────────────────


class TestGenerateNumpyParity:
    """The serving path must run the same function the model was trained with.

    ``generate_numpy``/``generate_numpy_stream`` flatten the block FFN into one
    ``[w1; w3]`` matmul. That inlined path used to hardcode SiLU, so every GELU
    block (``SloFeedForward``'s default) decoded from a different activation than
    it trained with — fluent-but-wrong text at a loss that looked fine. Greedy
    tokens are the observable contract; compare them for both activations.
    """

    @staticmethod
    def _model(activation):
        # vocab=128 / seed=1 makes a GELU model whose first greedy token differs
        # from a SiLU decode, so the old hardcoded-SiLU path fails immediately.
        rng = np.random.default_rng(1)
        model = SloTransformer(
            vocab_size=128,
            n_embed=32,
            n_layer=2,
            n_head=4,
            max_seq_len=64,
            activation=activation,
        )
        return model, np.array([rng.integers(0, 128, size=8).tolist()], dtype=np.int64)

    @pytest.mark.parametrize("activation", ["gelu", "silu"])
    def test_greedy_matches_generate(self, activation):
        model, ids = self._model(activation)
        ref = np.asarray(
            model.generate(ids.copy(), max_new_tokens=20, temperature=0.0).data
        ).reshape(-1)
        got = np.asarray(
            model.generate_numpy(ids.copy(), max_new_tokens=20, temperature=0.0).token_ids
        ).reshape(-1)
        np.testing.assert_array_equal(got, ref)

    @pytest.mark.parametrize("activation", ["gelu", "silu"])
    def test_stream_matches_generate(self, activation):
        model, ids = self._model(activation)
        ref = np.asarray(
            model.generate(ids.copy(), max_new_tokens=20, temperature=0.0).data
        ).reshape(-1)
        streamed = list(model.generate_numpy_stream(ids.copy(), max_new_tokens=20, temperature=0.0))
        assert streamed == ref[ids.shape[1] :].tolist()

    @pytest.mark.parametrize("activation", ["gelu", "silu"])
    def test_auto_calculate_matches_generate_numpy_greedy(self, activation):
        # The autoregressive step core must produce the identical
        # bitstream as the batched serving loop — one model function,
        # two drivers. Boundary types are plain Python ints.
        model, ids = self._model(activation)
        prompt = ids[0].tolist()
        ref = np.asarray(
            model.generate_numpy(ids.copy(), max_new_tokens=20, temperature=0.0).token_ids
        ).reshape(-1)
        got = model.auto_calculate(prompt, max_new_tokens=20, temperature=0.0)
        assert all(type(t) is int for t in got)
        assert got == ref.tolist()

    def test_auto_calculate_step_loop_matches_auto_calculate(self):
        model, ids = self._model("gelu")
        prompt = ids[0].tolist()
        state = model.auto_calculate_state(prompt)
        manual = list(prompt)
        for _ in range(12):
            nxt = model.auto_calculate_step(state, temperature=0.0)
            assert nxt is not None and type(nxt) is int
            manual.append(nxt)
        assert manual == model.auto_calculate(prompt, max_new_tokens=12, temperature=0.0)
        assert state.token_ids == manual
        assert state.generated_ids == manual[len(prompt) :]
        assert state.done is False

    def test_auto_calculate_step_stops_at_eos(self):
        model, ids = self._model("gelu")
        prompt = ids[0].tolist()
        eos = model.auto_calculate(prompt, max_new_tokens=1, temperature=0.0)[-1]
        got = model.auto_calculate(prompt, max_new_tokens=20, temperature=0.0, eos_token=eos)
        assert got == prompt + [eos]
        state = model.auto_calculate_state(prompt)
        assert model.auto_calculate_step(state, temperature=0.0, eos_token=eos) == eos
        assert state.done is True
        assert model.auto_calculate_step(state, temperature=0.0, eos_token=eos) is None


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
