"""
HybridTensor — drop-in Tensor API with an opt-in flat-graph backend.

``use_flat_graph()`` is a thread-local flag. When set, every op creates a
``FlatTensor`` (from ``tensor_flat.py``) instead of a slonet ``Tensor`` — no
``_children`` tuples, no ``_backward_fn`` closures, no reference cycles,
zero cyclic-GC thrashing. When unset, ``HybridTensor`` behaves exactly like a
slonet ``Tensor`` (delegates to it, autograd graph fully preserved).

Usage::

    from domain.training._internal.tensor_hybrid import HybridTensor, use_flat_graph, no_grad

    # Default: slonet-backed, fully backward-compatible
    x = HybridTensor(np.ones((4, 4)), requires_grad=True)

    # Opt-in: flat graph, zero GC thrashing for large models
    with use_flat_graph():
        x = HybridTensor(np.ones((4, 4)), requires_grad=True)
        loss = (x @ x).sum()
        loss.backward()   # dispatches through _opcode_backward, closure-free
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np

from domain.training._internal.tensor_flat import (
    FlatTensor,
    flat_add,
    flat_cross_entropy,
    flat_gelu,
    flat_layernorm,
    flat_matmul,
    flat_mean,
    flat_mul,
    flat_neg,
    flat_pow,
    flat_relu,
    flat_reshape,
    flat_rmsnorm,
    flat_sigmoid,
    flat_silu,
    flat_softmax,
    flat_sub,
    flat_sum,
    flat_tanh,
    flat_transpose,
    get_graph,
    no_grad as flat_no_grad,
    tensor as flat_tensor,
)

from domain.training._internal.slonet import (
    OpCode,
    Tensor,
    _add,
    _layernorm,
    _matmul,
    _mean,
    _mul,
    _neg,
    _pow,
    _rmsnorm,
    _slice,
    _softmax,
    _sub,
    _sum,
    _transpose,
    cross_entropy,
    gelu,
    no_grad as slonet_no_grad,
    relu,
    sigmoid,
    silu,
    softmax,
    tanh,
)

_local = __import__("threading").local()


def _flat_mode() -> bool:
    return getattr(_local, "flat", False)


def _set_flat_mode(value: bool) -> None:
    _local.flat = value


@contextmanager
def use_flat_graph(enabled: bool = True):
    """Opt into the flat-graph (zero-reference-cycle) tensor backend.

    While active, every op constructs a ``FlatTensor`` via ``tensor_flat``
    instead of a slonet ``Tensor``. Backward dispatches through
    ``FlatTensorGraph.backward()`` — module-level opcode handlers, no closures,
    no cycles. Slonet-owned code paths are untouched when this is off.
    """
    prev = _flat_mode()
    _set_flat_mode(bool(enabled))
    try:
        yield
    finally:
        _set_flat_mode(prev)


def clear_flat_graph():
    """Drop all flat-graph tensor state (O(1) handle reset)."""
    from domain.training._internal.tensor_flat import clear_graph

    clear_graph()


# ---------------------------------------------------------------------------
# HybridTensor
# ---------------------------------------------------------------------------


class HybridTensor:
    """User-facing tensor that delegates to slonet Tensor or FlatTensor.

    The underlying object (``self._t`` or ``self._f``) is preserved through
    ops, so the autograd graph stays intact in both modes.
    """

    __slots__ = ("_t", "_f", "_flat")

    def __init__(self, data, requires_grad: bool = False, _flat: bool | None = None):
        if _flat is None:
            _flat = _flat_mode()
        self._flat = bool(_flat)
        if self._flat:
            self._t = None
            if isinstance(data, FlatTensor):
                self._f = data
            else:
                self._f = flat_tensor(data, requires_grad=requires_grad)
        else:
            self._f = None
            if isinstance(data, Tensor):
                self._t = data
                if requires_grad:
                    self._t.requires_grad = True
            else:
                self._t = Tensor(data, requires_grad=requires_grad)

    # -- properties mirroring slonet Tensor ----------------------------------
    @property
    def data(self) -> np.ndarray:
        if self._flat:
            return self._f.data
        return self._t.data

    @data.setter
    def data(self, value: np.ndarray):
        if self._flat:
            self._f.data = value
        else:
            self._t.data = value

    @property
    def grad(self):
        if self._flat:
            g = self._f.grad
            return HybridTensor(g, _flat=True) if g is not None else None
        return self._t.grad

    @grad.setter
    def grad(self, value):
        if self._flat:
            if value is None:
                self._f.grad = None
            elif isinstance(value, HybridTensor):
                self._f.grad = value._f.data
            else:
                self._f.grad = value
        else:
            self._t.grad = value

    @property
    def shape(self):
        if self._flat:
            return self._f.shape
        return self._t.shape

    @property
    def requires_grad(self) -> bool:
        if self._flat:
            return self._f.requires_grad
        return self._t.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool):
        if self._flat:
            self._f.requires_grad = value
        else:
            self._t.requires_grad = value

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __repr__(self) -> str:
        if self._flat:
            return f"HybridTensor(shape={self.shape}, flat)"
        return repr(self._t)

    # -- conversions ----------------------------------------------------------
    def item(self) -> float:
        if self._flat:
            return self._f.item()
        return self._t.item()

    def numpy(self) -> np.ndarray:
        return self.data

    def tolist(self):
        return self.data.tolist()

    def detach(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.detach().data, requires_grad=False, _flat=True)
        return HybridTensor(self._t.detach().data, requires_grad=False, _flat=False)

    def clone(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.clone().data, requires_grad=self.requires_grad, _flat=True)
        return HybridTensor(self._t.clone().data, requires_grad=self.requires_grad, _flat=False)

    def T(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.T(), requires_grad=self.requires_grad, _flat=True)
        r = self._t.T()
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def t(self) -> "HybridTensor":
        return self.T()

    def reshape(self, *s) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.reshape(*s), requires_grad=self.requires_grad, _flat=True)
        r = self._t.reshape(*s)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def view(self, *shape) -> "HybridTensor":
        return self.reshape(*shape)

    def sum(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.sum(), requires_grad=self.requires_grad, _flat=True)
        r = self._t.sum()
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def mean(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.mean(), requires_grad=self.requires_grad, _flat=True)
        r = self._t.mean()
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def max(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(self._f.max(), requires_grad=self.requires_grad, _flat=True)
        r = self._t.max()
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def transpose(self, dim0: int, dim1: int) -> "HybridTensor":
        if self._flat:
            data = np.transpose(self.data, [dim1 if i == dim0 else dim0 if i == dim1 else i for i in range(self.data.ndim)])
            return HybridTensor(data, requires_grad=self.requires_grad, _flat=True)
        r = self._t.transpose(dim0, dim1)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def unsqueeze(self, dim: int) -> "HybridTensor":
        return HybridTensor(np.expand_dims(self.data, axis=dim), requires_grad=False, _flat=self._flat)

    def squeeze(self, dim=None) -> "HybridTensor":
        return HybridTensor(
            self.data.squeeze() if dim is None else self.data.squeeze(axis=dim),
            requires_grad=False,
            _flat=self._flat,
        )

    def repeat(self, *sizes) -> "HybridTensor":
        return HybridTensor(np.tile(self.data, sizes), requires_grad=False, _flat=self._flat)

    def flatten(self, start_dim=0, end_dim=-1) -> "HybridTensor":
        d = self.data
        if end_dim < 0:
            end_dim = d.ndim + end_dim + 1
        shape = d.shape[:start_dim] + (int(np.prod(d.shape[start_dim:end_dim])),) + d.shape[end_dim:]
        return HybridTensor(d.reshape(shape), requires_grad=self.requires_grad, _flat=self._flat)

    def contiguous(self) -> "HybridTensor":
        return HybridTensor(np.ascontiguousarray(self.data), requires_grad=self.requires_grad, _flat=self._flat)

    def zero_(self):
        if self._flat:
            self._f.data.fill(0.0)
        else:
            self._t.data.fill(0.0)
        return self

    def fill_(self, val):
        if self._flat:
            self._f.data.fill(float(val))
        else:
            self._t.data.fill(float(val))
        return self

    def to(self, device=None, dtype=None, non_blocking=False):
        out = self.data
        if dtype is not None:
            out = out.astype(dtype)
        return HybridTensor(out, requires_grad=self.requires_grad, _flat=self._flat)

    def cpu(self):
        return self

    def float(self):
        return self.to(dtype=np.float32)

    def long(self):
        return self.to(dtype=np.int64)

    def int(self):
        return self.to(dtype=np.int32)

    def half(self):
        return self.to(dtype=np.float16)

    def double(self):
        return self.to(dtype=np.float64)

    def argmax(self, dim=None) -> "HybridTensor":
        return HybridTensor(np.argmax(self.data, axis=dim), requires_grad=False, _flat=self._flat)

    def argmin(self, dim=None) -> "HybridTensor":
        return HybridTensor(np.argmin(self.data, axis=dim), requires_grad=False, _flat=self._flat)

    def eq(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.equal(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def ne(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.not_equal(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def gt(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.greater(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def lt(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.less(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def ge(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.greater_equal(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def le(self, other) -> "HybridTensor":
        o = other.data if isinstance(other, HybridTensor) else other
        return HybridTensor(np.less_equal(self.data, o).astype(np.float32), requires_grad=False, _flat=self._flat)

    def all(self, dim=None, keepdim=False) -> "HybridTensor":
        return HybridTensor(np.all(self.data, axis=dim, keepdims=keepdim).astype(np.float32), requires_grad=False, _flat=self._flat)

    def any(self, dim=None, keepdim=False) -> "HybridTensor":
        return HybridTensor(np.any(self.data, axis=dim, keepdims=keepdim).astype(np.float32), requires_grad=False, _flat=self._flat)

    def gather(self, dim, index) -> "HybridTensor":
        idx = index.data if isinstance(index, HybridTensor) else index
        return HybridTensor(np.take_along_axis(self.data, idx.astype(int), axis=dim), requires_grad=False, _flat=self._flat)

    def clamp(self, min_val=None, max_val=None) -> "HybridTensor":
        return HybridTensor(np.clip(self.data, min_val, max_val), requires_grad=False, _flat=self._flat)

    def abs(self) -> "HybridTensor":
        return HybridTensor(np.abs(self.data), requires_grad=False, _flat=self._flat)

    def sqrt(self) -> "HybridTensor":
        return HybridTensor(np.sqrt(self.data), requires_grad=False, _flat=self._flat)

    def topk(self, k, dim=-1):
        idx = np.argpartition(self.data, -k, axis=dim)
        sorted_idx = np.take_along_axis(
            idx, np.argsort(np.take_along_axis(self.data, idx, axis=dim), axis=dim), axis=dim
        )
        vals = np.take_along_axis(self.data, sorted_idx, axis=dim)
        return (
            HybridTensor(vals, requires_grad=False, _flat=self._flat),
            HybridTensor(sorted_idx, requires_grad=False, _flat=self._flat),
        )

    def __len__(self):
        return len(self.data)

    def __bool__(self):
        if self.data.ndim == 0 and self.data.size == 1:
            return bool(self.data.item())
        raise RuntimeError("bool value of HybridTensor with more than one value is ambiguous")

    # -- arithmetic -----------------------------------------------------------
    def _other(self, other):
        if isinstance(other, HybridTensor):
            return other
        if isinstance(other, Tensor):
            return HybridTensor(other, requires_grad=False, _flat=self._flat)
        return HybridTensor(other, requires_grad=False, _flat=self._flat)

    def __add__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_add(self._f, o._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _add(self._t, o._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __radd__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_add(o._f, self._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _add(o._t, self._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __sub__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_sub(self._f, o._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _sub(self._t, o._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __rsub__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_sub(o._f, self._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _sub(o._t, self._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __mul__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_mul(self._f, o._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _mul(self._t, o._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __rmul__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_mul(o._f, self._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _mul(o._t, self._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __neg__(self):
        if self._flat:
            return HybridTensor(flat_neg(self._f), requires_grad=self.requires_grad, _flat=True)
        r = _neg(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def __pow__(self, p):
        if self._flat:
            return HybridTensor(flat_pow(self._f, p), requires_grad=self.requires_grad, _flat=True)
        r = _pow(self._t, p)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def __truediv__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_mul(self._f, flat_pow(o._f, -1)), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _mul(self._t, _pow(o._t, -1))
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __matmul__(self, other):
        o = self._other(other)
        if self._flat:
            return HybridTensor(flat_matmul(self._f, o._f), requires_grad=self.requires_grad or o.requires_grad, _flat=True)
        r = _matmul(self._t, o._t)
        return HybridTensor(r, requires_grad=self.requires_grad or o.requires_grad, _flat=False)

    def __getitem__(self, key):
        if self._flat:
            return HybridTensor(flat_slice(self._f, key), requires_grad=self.requires_grad, _flat=True)
        r = _slice(self._t, key)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def __setitem__(self, key, value):
        v = value.data if isinstance(value, (HybridTensor, Tensor)) else value
        if self._flat:
            self._f.data[key] = np.asarray(v, dtype=np.float32)
        else:
            self._t.data[key] = np.asarray(v, dtype=np.float32)

    def __array__(self):
        return self.data

    # -- activations / losses -------------------------------------------------
    def sigmoid(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_sigmoid(self._f), requires_grad=self.requires_grad, _flat=True)
        r = sigmoid(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def tanh(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_tanh(self._f), requires_grad=self.requires_grad, _flat=True)
        r = tanh(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def relu(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_relu(self._f), requires_grad=self.requires_grad, _flat=True)
        r = relu(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def gelu(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_gelu(self._f), requires_grad=self.requires_grad, _flat=True)
        r = gelu(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def silu(self) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_silu(self._f), requires_grad=self.requires_grad, _flat=True)
        r = silu(self._t)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def softmax(self, dim=-1) -> "HybridTensor":
        if self._flat:
            return HybridTensor(flat_softmax(self._f, dim=dim), requires_grad=self.requires_grad, _flat=True)
        r = softmax(self._t, dim=dim)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def cross_entropy(self, targets) -> "HybridTensor":
        t = targets._f if isinstance(targets, HybridTensor) and targets._flat else targets
        if self._flat:
            return HybridTensor(flat_cross_entropy(self._f, t), requires_grad=True, _flat=True)
        r = cross_entropy(self._t, t)
        return HybridTensor(r, requires_grad=True, _flat=False)

    def layernorm(self, weight, bias, eps=1e-5) -> "HybridTensor":
        w = weight._f if isinstance(weight, HybridTensor) and weight._flat else weight
        b = bias._f if isinstance(bias, HybridTensor) and bias._flat else bias
        if self._flat:
            return HybridTensor(flat_layernorm(self._f, w, b, eps=eps), requires_grad=self.requires_grad, _flat=True)
        r = _layernorm(self._t, w, b, eps=eps)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def rmsnorm(self, weight, eps=1e-5) -> "HybridTensor":
        w = weight._f if isinstance(weight, HybridTensor) and weight._flat else weight
        if self._flat:
            return HybridTensor(flat_rmsnorm(self._f, w, eps=eps), requires_grad=self.requires_grad, _flat=True)
        r = _rmsnorm(self._t, w, eps=eps)
        return HybridTensor(r, requires_grad=self.requires_grad, _flat=False)

    def swiglu(self, gate) -> "HybridTensor":
        g = gate._f if isinstance(gate, HybridTensor) and gate._flat else gate
        if self._flat:
            from domain.training._internal.tensor_flat import flat_swiglu

            return HybridTensor(flat_swiglu(self._f, g), requires_grad=self.requires_grad or gate.requires_grad, _flat=True)
        raise NotImplementedError("swiglu slonet path not exposed; use flat mode")

    # -- backward -------------------------------------------------------------
    def backward(self):
        if self._flat:
            self._f.backward()
            return
        self._t.backward()

    def zero_grad(self):
        if self._flat:
            get_graph().zero_grads()
        else:
            if self._t.grad is not None:
                self._t.grad.data.fill(0.0)

    # -- compatibility aliases ------------------------------------------------
    @property
    def id(self):
        return self._f.handle if self._flat else self._t.id

    def numpy_copy(self):
        return self.data.copy()


def tensor(data, requires_grad: bool = False, flat: bool | None = None) -> HybridTensor:
    """Construct a HybridTensor; ``flat`` overrides the thread-local flag."""
    return HybridTensor(data, requires_grad=requires_grad, _flat=flat)


def zeros(shape, requires_grad: bool = False, flat: bool | None = None) -> HybridTensor:
    return HybridTensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad, _flat=flat)


def ones(shape, requires_grad: bool = False, flat: bool | None = None) -> HybridTensor:
    return HybridTensor(np.ones(shape, dtype=np.float32), requires_grad=requires_grad, _flat=flat)


def randn(shape, requires_grad: bool = False, flat: bool | None = None) -> HybridTensor:
    return HybridTensor(np.random.randn(*shape).astype(np.float32), requires_grad=requires_grad, _flat=flat)


# Re-export the no_grad context so a single import covers both engines.
class no_grad:
    def __enter__(self):
        self._slonet = slonet_no_grad.__enter__(slonet_no_grad())
        self._flat = flat_no_grad.__enter__(flat_no_grad())
        return self

    def __exit__(self, *args):
        slonet_no_grad.__exit__(self._slonet, *args)
        flat_no_grad.__exit__(self._flat, *args)

    def __call__(self, func):
        import functools

        @functools.wraps(func)
        def wrapper(*a, **kw):
            with self:
                return func(*a, **kw)
        return wrapper
