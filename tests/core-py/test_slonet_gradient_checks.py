"""Gradient checks for all backward functions in slonet.

Uses numerical differentiation (finite differences) to verify analytical gradients.
This catches formula bugs that pattern-matching audits miss.
"""

import numpy as np
import pytest

from domain.training._internal.slonet import (
    SloLinear,
    SloTransformer,
    Tensor,
    _add,
    _apply_rope_t,
    _conv2d,
    _layernorm,
    _matmul,
    _max,
    _maxpool2d,
    _mean,
    _mul,
    _pow,
    _reshape,
    _rmsnorm,
    _rotate_half_t,
    _softmax,
    _sum,
    cross_entropy,
    flatten,
    gelu,
    log_softmax,
    normalize,
    pairwise_distance,
    relu,
    sigmoid,
    silu,
    tanh,
)


@pytest.fixture(autouse=True)
def _seed():
    """Fix random seed before every test for reproducibility."""
    np.random.seed(42)


def _numerical_grad(fn, inputs, eps=1e-4, n_check=30):
    """Compute numerical gradient of fn w.r.t. each input using finite differences."""
    numerical = []
    for _xi, x in enumerate(inputs):
        flat = x.data.ravel()
        g = np.zeros_like(flat, dtype=np.float64)
        check_indices = np.random.choice(len(flat), min(n_check, len(flat)), replace=False)
        for i in check_indices:
            orig = float(flat[i])
            flat[i] = orig + eps
            for xx in inputs:
                xx.grad = None
            r = fn()
            if isinstance(r, tuple):
                r = r[0]
            y_plus = r.data.ravel().astype(np.float64).copy()
            flat[i] = orig - eps
            for xx in inputs:
                xx.grad = None
            r = fn()
            if isinstance(r, tuple):
                r = r[0]
            y_minus = r.data.ravel().astype(np.float64).copy()
            flat[i] = orig
            g[i] = (y_plus.sum() - y_minus.sum()) / (2 * eps)
        numerical.append(g.reshape(x.data.shape))
    return numerical


def _analytical_grad(fn, inputs):
    """Compute analytical gradient by calling backward()."""
    for x in inputs:
        x.grad = None
    r = fn()
    if isinstance(r, tuple):
        r = r[0]
    r.backward()
    return [x.grad.data.copy().astype(np.float64) for x in inputs]


def _check_grad(name, fn_factory, eps=1e-4, atol=1e-3, n_check=30):
    """Check analytical vs numerical gradient. Returns (pass_bool, details)."""
    fn, inputs = fn_factory()
    analytical = _analytical_grad(fn, inputs)
    numerical = _numerical_grad(fn, inputs, eps=eps, n_check=n_check)
    failures = []
    for i, (a, n) in enumerate(zip(analytical, numerical, strict=False)):
        mask = np.abs(n.ravel()) > 1e-6
        if mask.sum() == 0:
            continue
        diff = np.abs(a.ravel()[mask] - n.ravel()[mask])
        rel = diff / (np.abs(n.ravel()[mask]) + 1e-8)
        max_abs = diff.max()
        max_rel = rel.max()
        if max_abs > atol and max_rel > 0.10:
            failures.append(f"  input{i}: max_abs={max_abs:.6f} max_rel={max_rel:.6f}")
    return len(failures) == 0, failures


R = {"requires_grad": True}


class TestGradientChecks:
    """Numerical gradient checks for all backward functions."""

    def test_add(self):
        def f():
            a = Tensor([1.0, 2.0], **R)
            b = Tensor([3.0, 4.0], **R)
            return lambda: _add(a, b), [a, b]

        ok, details = _check_grad("add", f)
        assert ok, "\n".join(details)

    def test_mul(self):
        def f():
            a = Tensor([1.0, 2.0], **R)
            b = Tensor([3.0, 4.0], **R)
            return lambda: _mul(a, b), [a, b]

        ok, details = _check_grad("mul", f)
        assert ok, "\n".join(details)

    def test_pow(self):
        def f():
            p = Tensor([1.0, 2.0, 3.0], **R)
            return lambda: _pow(p, 3.0), [p]

        ok, details = _check_grad("pow", f)
        assert ok, "\n".join(details)

    def test_matmul(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            W = Tensor(np.random.randn(4, 2), **R)
            return lambda: _matmul(x, W), [x, W]

        ok, details = _check_grad("matmul", f)
        assert ok, "\n".join(details)

    def test_matmul_batched(self):
        def f():
            x = Tensor(np.random.randn(2, 3, 4), **R)
            W = Tensor(np.random.randn(2, 4, 5), **R)
            return lambda: _matmul(x, W), [x, W]

        ok, details = _check_grad("matmul_batched", f)
        assert ok, "\n".join(details)

    def test_matmul_1d_3d(self):
        def f():
            a = Tensor(np.random.randn(4), **R)
            b = Tensor(np.random.randn(2, 4, 3), **R)
            return lambda: _matmul(a, b), [a, b]

        ok, details = _check_grad("matmul_1d_3d", f)
        assert ok, "\n".join(details)

    def test_matmul_3d_2d(self):
        def f():
            a = Tensor(np.random.randn(2, 3, 4), **R)
            b = Tensor(np.random.randn(4, 5), **R)
            return lambda: _matmul(a, b), [a, b]

        ok, details = _check_grad("matmul_3d_2d", f)
        assert ok, "\n".join(details)

    def test_softmax(self):
        def f():
            x = Tensor(np.random.randn(2, 3), **R)
            return lambda: _softmax(x), [x]

        ok, details = _check_grad("softmax", f)
        assert ok, "\n".join(details)

    def test_sigmoid(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: sigmoid(x), [x]

        ok, details = _check_grad("sigmoid", f)
        assert ok, "\n".join(details)

    def test_tanh(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: tanh(x), [x]

        ok, details = _check_grad("tanh", f)
        assert ok, "\n".join(details)

    def test_relu(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: relu(x), [x]

        ok, details = _check_grad("relu", f)
        assert ok, "\n".join(details)

    def test_gelu(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: gelu(x), [x]

        ok, details = _check_grad("gelu", f)
        assert ok, "\n".join(details)

    def test_silu(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: silu(x), [x]

        ok, details = _check_grad("silu", f)
        assert ok, "\n".join(details)

    def test_log_softmax(self):
        def f():
            x = Tensor(np.random.randn(5), **R)
            return lambda: log_softmax(x), [x]

        ok, details = _check_grad("log_softmax", f)
        assert ok, "\n".join(details)

    def test_cross_entropy(self):
        def f():
            x = Tensor(np.random.randn(4, 5), **R)
            t = Tensor(np.array([0, 2, 1, 3]))
            return lambda: cross_entropy(x, t), [x]

        ok, details = _check_grad("cross_entropy", f, eps=1e-3)
        assert ok, "\n".join(details)

    def test_layernorm(self):
        def f():
            x = Tensor(np.random.randn(2, 4), **R)
            w = Tensor(np.random.randn(4), **R)
            b = Tensor(np.random.randn(4), **R)
            return lambda: _layernorm(x, w, b), [x, w, b]

        ok, details = _check_grad("layernorm", f)
        assert ok, "\n".join(details)

    def test_rmsnorm(self):
        def f():
            x = Tensor(np.random.randn(2, 4), **R)
            w = Tensor(np.random.randn(4), **R)
            return lambda: _rmsnorm(x, w), [x, w]

        ok, details = _check_grad("rmsnorm", f)
        assert ok, "\n".join(details)

    def test_normalize(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: normalize(x), [x]

        ok, details = _check_grad("normalize", f)
        assert ok, "\n".join(details)

    def test_pairwise_distance(self):
        def f():
            x1 = Tensor(np.random.randn(2, 4), **R)
            x2 = Tensor(np.random.randn(2, 4), **R)
            return lambda: pairwise_distance(x1, x2), [x1, x2]

        ok, details = _check_grad("pairwise_distance", f)
        assert ok, "\n".join(details)

    def test_conv2d(self):
        def f():
            x = Tensor(np.random.randn(1, 1, 5, 5), **R)
            w = Tensor(np.random.randn(2, 1, 3, 3), **R)
            b = Tensor(np.random.randn(2), **R)
            return lambda: _conv2d(x, w, b), [x, w, b]

        ok, details = _check_grad("conv2d", f, eps=1e-4, atol=5e-3)
        assert ok, "\n".join(details)

    def test_maxpool2d(self):
        def f():
            x = Tensor(np.random.randn(1, 1, 4, 4), **R)
            return lambda: _maxpool2d(x, 2, 2), [x]

        ok, details = _check_grad("maxpool2d", f)
        assert ok, "\n".join(details)

    def test_flatten(self):
        def f():
            x = Tensor(np.random.randn(2, 3), **R)
            return lambda: flatten(x), [x]

        ok, details = _check_grad("flatten", f)
        assert ok, "\n".join(details)

    def test_transpose(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: x.T(), [x]

        ok, details = _check_grad("transpose", f)
        assert ok, "\n".join(details)

    def test_reshape(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: _reshape(x, (4, 3)), [x]

        ok, details = _check_grad("reshape", f)
        assert ok, "\n".join(details)

    def test_slice(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: x[:, 1:3], [x]

        ok, details = _check_grad("slice", f)
        assert ok, "\n".join(details)

    def test_sum(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: _sum(x), [x]

        ok, details = _check_grad("sum", f)
        assert ok, "\n".join(details)

    def test_mean(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: _mean(x), [x]

        ok, details = _check_grad("mean", f)
        assert ok, "\n".join(details)

    def test_max(self):
        def f():
            x = Tensor(np.random.randn(3, 4), **R)
            return lambda: _max(x), [x]

        ok, details = _check_grad("max", f)
        assert ok, "\n".join(details)

    def test_SloLinear(self):
        def f():
            lin = SloLinear(8, 4)
            x = Tensor(np.random.randn(2, 8), **R)
            return lambda: lin(x), [x, lin.weight, lin.bias]

        ok, details = _check_grad("SloLinear", f)
        assert ok, "\n".join(details)


class TestForwardFnConsistency:
    """Verify forward_fn (JVP) matches backward gradient.

    For each op, forward mode (JVP) and backward mode (VJP) must agree:
    t_out . grad = (d_out/d_in . t_in).sum()
    """

    def test_add_forward_backward(self):
        a = Tensor([1.0, 2.0], **R)
        b = Tensor([3.0, 4.0], **R)
        out = _add(a, b)
        t_a = np.array([1.0, 0.0])
        t_b = np.array([0.0, 1.0])
        fwd_out = out._forward_fn(t_a, t_b)
        out.backward()
        vjp_a = (a.grad.data * t_a).sum() + (b.grad.data * t_b).sum()
        # forward: t_out = t_a + t_b; backward gives a.grad + b.grad (broadcast)
        # for this simple add, a.grad=[1,1], b.grad=[1,1]
        # vjp = 1*1 + 0*1 + 0*1 + 1*1 = 2
        # fwd_out = [1,1]; sum = 2
        assert np.allclose(fwd_out.sum(), vjp_a, atol=1e-5)

    def test_mul_forward_backward(self):
        a = Tensor([2.0, 3.0], **R)
        b = Tensor([4.0, 5.0], **R)
        out = _mul(a, b)
        t_a = np.array([1.0, 0.0])
        t_b = np.array([0.0, 1.0])
        fwd_out = out._forward_fn(t_a, t_b)
        out.backward()
        vjp = (a.grad.data * t_a).sum() + (b.grad.data * t_b).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_matmul_forward_backward(self):
        x = Tensor(np.random.randn(2, 3), **R)
        W = Tensor(np.random.randn(3, 4), **R)
        out = _matmul(x, W)
        t_x = np.random.randn(2, 3)
        t_W = np.random.randn(3, 4)
        fwd_out = out._forward_fn(t_x, t_W)
        out.backward()
        vjp = (x.grad.data * t_x).sum() + (W.grad.data * t_W).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_softmax_forward_backward(self):
        x = Tensor(np.random.randn(2, 3), **R)
        out = _softmax(x)
        t_x = np.random.randn(2, 3)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_sigmoid_forward_backward(self):
        x = Tensor(np.random.randn(4), **R)
        out = sigmoid(x)
        t_x = np.random.randn(4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_tanh_forward_backward(self):
        x = Tensor(np.random.randn(4), **R)
        out = tanh(x)
        t_x = np.random.randn(4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_relu_forward_backward(self):
        x = Tensor(np.random.randn(4), **R)
        out = relu(x)
        t_x = np.random.randn(4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_gelu_forward_backward(self):
        x = Tensor(np.random.randn(4), **R)
        out = gelu(x)
        t_x = np.random.randn(4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_silu_forward_backward(self):
        x = Tensor(np.random.randn(4), **R)
        out = silu(x)
        t_x = np.random.randn(4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_layernorm_forward_backward(self):
        x = Tensor(np.random.randn(2, 4), **R)
        w = Tensor(np.random.randn(4), **R)
        b = Tensor(np.random.randn(4), **R)
        out = _layernorm(x, w, b)
        t_x = np.random.randn(2, 4)
        t_w = np.random.randn(4)
        t_b = np.random.randn(4)
        fwd_out = out._forward_fn(t_x, t_w, t_b)
        out.backward()
        vjp = (x.grad.data * t_x).sum() + (w.grad.data * t_w).sum() + (b.grad.data * t_b).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-4)

    def test_rmsnorm_forward_backward(self):
        x = Tensor(np.random.randn(2, 4), **R)
        w = Tensor(np.random.randn(4), **R)
        out = _rmsnorm(x, w)
        t_x = np.random.randn(2, 4)
        t_w = np.random.randn(4)
        fwd_out = out._forward_fn(t_x, t_w)
        out.backward()
        vjp = (x.grad.data * t_x).sum() + (w.grad.data * t_w).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-4)

    def test_cross_entropy_forward_backward(self):
        x = Tensor(np.random.randn(4, 5), **R)
        t = Tensor(np.array([0, 2, 1, 3]))
        out = cross_entropy(x, t)
        t_x = np.random.randn(4, 5)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out, vjp, atol=1e-4)

    def test_log_softmax_forward_backward(self):
        x = Tensor(np.random.randn(4, 5), **R)
        out = log_softmax(x)
        t_x = np.random.randn(4, 5)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)

    def test_sum_forward_backward(self):
        x = Tensor(np.random.randn(3, 4), **R)
        out = _sum(x)
        t_x = np.random.randn(3, 4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out, vjp, atol=1e-5)

    def test_mean_forward_backward(self):
        x = Tensor(np.random.randn(3, 4), **R)
        out = _mean(x)
        t_x = np.random.randn(3, 4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out, vjp, atol=1e-5)

    def test_max_forward_backward(self):
        x = Tensor(np.random.randn(3, 4), **R)
        out = _max(x)
        t_x = np.random.randn(3, 4)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out, vjp, atol=1e-5)

    def test_pow_forward_backward(self):
        x = Tensor(np.random.randn(3) + 1.0, **R)
        out = _pow(x, 3.0)
        t_x = np.random.randn(3)
        fwd_out = out._forward_fn(t_x)
        out.backward()
        vjp = (x.grad.data * t_x).sum()
        assert np.allclose(fwd_out.sum(), vjp, atol=1e-5)


class TestTrainingConvergence:
    """Verify the full model trains end-to-end."""

    def test_convergence(self):
        np.random.seed(42)
        model = SloTransformer(
            vocab_size=256,
            n_embed=64,
            n_layer=2,
            n_head=2,
            block_size=32,
            dropout=0.0,
        )
        from domain.training._internal.slonet import SloAdamW

        opt = SloAdamW(lr=1e-3)
        x = np.random.randint(0, 256, (4, 32))
        y = np.random.randint(0, 256, (4, 32))
        losses = []
        for _step in range(100):
            logits, _ = model.forward(Tensor(x, _copy=False))
            loss = cross_entropy(logits.reshape(-1, 256), Tensor(y.reshape(-1)))
            loss.backward()
            opt.step(model.parameters())
            losses.append(float(loss.data))
        assert losses[-1] < losses[0], f"No convergence: {losses[0]:.4f} -> {losses[-1]:.4f}"
        assert losses[-1] < 0.1, f"Loss too high at end: {losses[-1]:.4f}"


class TestRepeatedBackward:
    """A backward pass must never inherit the previous pass's gradients.

    Regression (card 20261104_084408): ``SloLinear._get_weight_T`` cached the
    transposed weight as a *graph node* on the layer. That node is not in
    ``parameters()``, so ``zero_grads`` never cleared its gradient, and every
    ``backward()`` added the new term on top of the previous step's. The real
    weight's gradient then grew 1x, 2x, 3x with the step count — invisible at
    step 1, and poison for every run after it.
    """

    def _grads(self, model, x, y) -> list[np.ndarray]:
        from domain.training._internal.training_handler import zero_grads

        zero_grads(model.parameters())
        logits, _ = model.forward(Tensor(x, _copy=False))
        loss = cross_entropy(logits.reshape(-1, 256), Tensor(y.reshape(-1)))
        loss.backward()
        return [
            np.array(p.grad.data, copy=True) if p.grad is not None else None
            for p in model.parameters()
        ]

    def test_repeated_backward_does_not_accumulate(self):
        np.random.seed(0)
        model = SloTransformer(
            vocab_size=256,
            n_embed=64,
            n_layer=2,
            n_head=2,
            block_size=32,
            dropout=0.0,
        )
        x = np.random.randint(0, 256, (4, 32))
        y = np.random.randint(0, 256, (4, 32))

        first = self._grads(model, x, y)
        for repeat in range(3):
            again = self._grads(model, x, y)
            for index, (expected, actual) in enumerate(zip(first, again, strict=True)):
                if expected is None:
                    assert actual is None, f"param {index}: grad appeared on repeat {repeat + 1}"
                    continue
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-6,
                    atol=1e-9,
                    err_msg=(
                        f"param {index} (shape {expected.shape}): gradient on repeat "
                        f"{repeat + 1} differs from the first pass — a graph node is "
                        "leaking state between backward passes"
                    ),
                )


class TestRoPEBackward:
    """RoPE's backward is a *transpose*, not the forward rotation again.

    ``rotate_half`` is a 90° rotation ``R``, so the VJP of
    ``x*cos + rotate_half(x)*sin`` is ``g*cos - rotate_half(g)*sin``. The
    forward form (+sin) was used as the backward for months: attention still
    trained, so losses fell to the unigram floor and stopped, and no test
    noticed because the forward was correct. This finite-difference check is
    the guard.
    """

    @staticmethod
    def _rope_angles(n: int, e: int) -> tuple[np.ndarray, np.ndarray]:
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, e, 2) / e))
        freqs = np.outer(np.arange(n, dtype=np.float64), inv_freq)
        emb = np.concatenate([freqs, freqs], axis=-1).reshape(1, n, 1, e)
        return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

    def test_rope_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        n, e = 4, 8
        cos, sin = self._rope_angles(n, e)
        q0 = rng.standard_normal((1, n, 1, e)).astype(np.float32)
        k0 = rng.standard_normal((1, n, 1, e)).astype(np.float32)
        gq = rng.standard_normal((1, n, 1, e)).astype(np.float32)
        gk = rng.standard_normal((1, n, 1, e)).astype(np.float32)

        def loss_of(qd, kd):
            q = Tensor(qd, requires_grad=True)
            k = Tensor(kd, requires_grad=True)
            qo, ko = _apply_rope_t(q, k, cos, sin)
            return (qo * Tensor(gq)).sum() + (ko * Tensor(gk)).sum(), q, k

        total, q, k = loss_of(q0, k0)
        total.backward()
        analytic_q, analytic_k = q.grad.data.copy(), k.grad.data.copy()

        eps = 1e-3
        numeric_q = np.zeros_like(q0, dtype=np.float64)
        for idx in np.ndindex(q0.shape):
            delta = np.zeros_like(q0)
            delta[idx] = eps
            plus = loss_of(q0 + delta, k0)[0].data.astype(np.float64).sum()
            minus = loss_of(q0 - delta, k0)[0].data.astype(np.float64).sum()
            numeric_q[idx] = (plus - minus) / (2 * eps)

        numeric_k = np.zeros_like(k0, dtype=np.float64)
        for idx in np.ndindex(k0.shape):
            delta = np.zeros_like(k0)
            delta[idx] = eps
            plus = loss_of(q0, k0 + delta)[0].data.astype(np.float64).sum()
            minus = loss_of(q0, k0 - delta)[0].data.astype(np.float64).sum()
            numeric_k[idx] = (plus - minus) / (2 * eps)

        for name, analytic, numeric in (
            ("q", analytic_q, numeric_q),
            ("k", analytic_k, numeric_k),
        ):
            np.testing.assert_allclose(
                analytic,
                numeric,
                rtol=5e-2,
                atol=2e-3,
                err_msg=(
                    f"RoPE backward for {name} is not the transpose of its forward — "
                    "the gradient picks up a reflected rotation"
                ),
            )


class TestRotateHalfBackward:
    """The primitive's VJP is -R (R is a 90° rotation, R^T = -R).

    RoPE composes this primitive instead of hand-writing a composite
    backward, so this finite-difference check is the one place the sign
    is pinned for every consumer. Forward-mode tangent matches too:
    the op is linear, so the tangent is R applied to the tangent.
    """

    def test_rotate_half_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        x0 = rng.standard_normal((1, 4, 1, 8)).astype(np.float32)
        g = rng.standard_normal((1, 4, 1, 8)).astype(np.float32)

        def loss_of(xd):
            x = Tensor(xd, requires_grad=True)
            out = _rotate_half_t(x)
            return (out * Tensor(g)).sum(), x, out

        total, x, out = loss_of(x0)
        total.backward()
        analytic = x.grad.data.copy()

        eps = 1e-3
        numeric = np.zeros_like(x0, dtype=np.float64)
        for idx in np.ndindex(x0.shape):
            delta = np.zeros_like(x0)
            delta[idx] = eps
            plus = loss_of(x0 + delta)[0].data.astype(np.float64).sum()
            minus = loss_of(x0 - delta)[0].data.astype(np.float64).sum()
            numeric[idx] = (plus - minus) / (2 * eps)

        np.testing.assert_allclose(
            analytic,
            numeric,
            rtol=5e-2,
            atol=2e-3,
            err_msg="rotate_half VJP must be -rotate_half(g) (R^T = -R for a 90° rotation)",
        )

        # Forward-mode: tangent of R(x) is R(tangent).
        tangent = rng.standard_normal((1, 4, 1, 8)).astype(np.float32)
        np.testing.assert_array_equal(
            out._forward_fn(tangent), _rotate_half_t(Tensor(tangent)).data
        )
