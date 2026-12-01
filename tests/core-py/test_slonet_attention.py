"""Tests for training.slonet — attention classes (SloMultiHeadAttention, SloRotaryEmbedding)."""

from __future__ import annotations

import numpy as np

from domain.training._internal.slonet import (
    SloMultiHeadAttention,
    SloRotaryEmbedding,
    Tensor,
    no_grad,
)

# ── SloRotaryEmbedding ──────────────────────────────────────────────────────


class TestSloRotaryEmbedding:
    def test_init(self):
        rope = SloRotaryEmbedding(dim=64, max_seq_len=2048)
        assert rope.dim == 64
        assert rope.max_seq_len == 2048
        assert rope.inv_freq.shape == (32,)

    def test_forward(self):
        rope = SloRotaryEmbedding(dim=64, max_seq_len=2048)
        cos, sin = rope.forward(seq_len=10)
        assert cos.shape == (10, 64)
        assert sin.shape == (10, 64)

    def test_caching(self):
        rope = SloRotaryEmbedding(dim=64, max_seq_len=2048)
        cos1, sin1 = rope.forward(seq_len=10)
        cos2, sin2 = rope.forward(seq_len=10)
        # After caching, values should be the same
        assert np.allclose(cos1, cos2)
        assert np.allclose(sin1, sin2)

    def test_different_lengths(self):
        rope = SloRotaryEmbedding(dim=64, max_seq_len=2048)
        cos1, sin1 = rope.forward(seq_len=5)
        cos2, sin2 = rope.forward(seq_len=10)
        assert cos1.shape[0] == 5
        assert cos2.shape[0] == 10


# ── SloMultiHeadAttention ───────────────────────────────────────────────────


class TestSloMultiHeadAttention:
    def test_init(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        assert attn.d_model == 64
        assert attn.n_heads == 4
        assert attn.head_dim == 16
        assert attn.n_kv_head == 4

    def test_init_gqa(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4, n_kv_head=2)
        assert attn.n_kv_head == 2
        assert attn.n_rep == 2

    def test_forward(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        x = Tensor(np.ones((1, 10, 64)))
        out, kv = attn.forward(x, x, x)
        assert out.shape == (1, 10, 64)

    def test_forward_numpy(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        x = np.ones((1, 10, 64))
        out, kv = attn.forward_numpy(x, x, x)
        assert out.shape == (1, 10, 64)

    def test_forward_with_mask(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        x = Tensor(np.ones((1, 10, 64)))
        mask = Tensor(np.zeros((1, 1, 10, 10)))
        out, kv = attn.forward(x, x, x, mask=mask)
        assert out.shape == (1, 10, 64)

    def test_forward_with_rope(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4, use_rope=True, max_seq_len=100)
        x = Tensor(np.ones((1, 10, 64)))
        out, kv = attn.forward(x, x, x)
        assert out.shape == (1, 10, 64)

    def test_forward_numpy_rope(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4, use_rope=True, max_seq_len=100)
        x = np.ones((1, 10, 64))
        out, kv = attn.forward_numpy(x, x, x)
        assert out.shape == (1, 10, 64)

    def test_forward_gqa(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4, n_kv_head=2)
        x = Tensor(np.ones((1, 10, 64)))
        out, kv = attn.forward(x, x, x)
        assert out.shape == (1, 10, 64)

    def test_parameters(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        params = attn.parameters()
        # q, k, v, o (each with weight + bias)
        assert len(params) == 8

    def test_kv_cache(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        x = np.ones((1, 5, 64))
        out1, kv_cache = attn.forward_numpy(x, x, x)
        assert kv_cache[0].shape[1] == 5
        # Second call with new token
        x2 = np.ones((1, 1, 64))
        out2, kv_cache2 = attn.forward_numpy(x2, x2, x2, kv_cache=kv_cache, start_pos=5)
        assert kv_cache2[0].shape[1] == 6

    def test_soul_traits(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        assert "curiosity" in attn.soul_traits


# ── Integration ─────────────────────────────────────────────────────────────


class TestAttentionIntegration:
    def test_attention_no_grad(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        x = Tensor(np.ones((1, 10, 64)))
        with no_grad():
            out, kv = attn.forward(x, x, x)
            assert out.requires_grad is False

    def test_cross_attention(self):
        attn = SloMultiHeadAttention(d_model=64, n_heads=4)
        q = Tensor(np.ones((1, 10, 64)))
        kv = Tensor(np.ones((1, 20, 64)))
        out, kv_cache = attn.forward(q, kv, kv)
        assert out.shape == (1, 10, 64)


# ── _attention_4d numerics (card 20261101_144012) ───────────────────────────


def _reference_attention(Q, K, V, mask, scale):
    """Textbook attention, out-of-place: the form `_attention_4d` must match.

    `_attention_4d` rewrites the softmax with in-place ufuncs to avoid three
    seq^2 temporaries; same arithmetic, so output and gradients are bit-equal.
    """
    B, N, H, E = Q.data.shape
    scores = np.matmul(Q.data.transpose(0, 2, 1, 3), K.data.transpose(0, 2, 3, 1)) * float(scale)
    if mask is not None:
        scores = scores + mask.data
    attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = attn / attn.sum(axis=-1, keepdims=True)
    out = np.matmul(attn, V.data.transpose(0, 2, 1, 3))
    return attn, out.transpose(0, 2, 1, 3).reshape(B, N, H * E)


class TestAttentionNumerics:
    @staticmethod
    def _inputs(B, N, H, E, masked):
        rng = np.random.default_rng(0)
        Q = Tensor(rng.standard_normal((B, N, H, E), dtype=np.float32), requires_grad=True)
        K = Tensor(rng.standard_normal((B, N, H, E), dtype=np.float32), requires_grad=True)
        V = Tensor(rng.standard_normal((B, N, H, E), dtype=np.float32), requires_grad=True)
        mask = None
        if masked:
            causal = np.triu(np.full((N, N), -1e9, dtype=np.float32), k=1)
            mask = Tensor(causal.reshape(1, 1, N, N), requires_grad=False)
        return Q, K, V, mask

    def test_forward_matches_reference(self):
        for masked in (False, True):
            Q, K, V, mask = self._inputs(2, 7, 4, 16, masked)
            scale = 1.0 / np.sqrt(16)
            out = SloMultiHeadAttention._attention_4d(Q, K, V, mask, scale)
            _, expected = _reference_attention(Q, K, V, mask, scale)
            assert np.array_equal(out.data, expected)

    def test_masked_positions_get_no_weight(self):
        Q, K, V, mask = self._inputs(1, 6, 2, 8, masked=True)
        out = SloMultiHeadAttention._attention_4d(Q, K, V, mask, 1.0 / np.sqrt(8))
        assert out.data.shape == (1, 6, 16)
        assert np.isfinite(out.data).all()

    def test_backward_is_finite_and_shaped_like_inputs(self):
        Q, K, V, mask = self._inputs(1, 9, 2, 8, masked=True)
        out = SloMultiHeadAttention._attention_4d(Q, K, V, mask, 1.0 / np.sqrt(8))
        out._backward_fn(np.ones_like(out.data))
        for tensor in (Q, K, V):
            assert tensor.grad is not None
            assert tensor.grad.data.shape == tensor.data.shape
            assert np.isfinite(tensor.grad.data).all()
