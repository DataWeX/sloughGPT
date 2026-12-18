"""
Flat tensor graph engine — zero reference cycles, zero cyclic-GC thrashing.

All tensor state lives in flat NumPy arrays indexed by integer handles.
Tensors are lightweight ``FlatTensor`` objects carrying just a handle and a
graph reference — no ``_children`` tuples, no ``_backward_fn`` closures.
Backward ops dispatch off an ``OpCode`` enum instead.

This module is self-contained: it does not import from slonet.py, so it can
be used as a standalone autograd engine or as the opt-in zero-GC backend for
slonet's ``Tensor`` via ``use_flat_graph()``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable

import numpy as np


class OpCode(IntEnum):
    """Backward operations — opcodes + indices, no closures."""
    ADD = 0
    SUB = 1
    MUL = 2
    DIV = 3
    NEG = 4
    MATMUL = 5
    TRANSPOSE = 6
    RESHAPE = 7
    SUM = 8
    MEAN = 9
    SILU = 10
    GELU = 11
    RMS_NORM = 12
    LAYER_NORM = 13
    SOFTMAX = 14
    LOG_SOFTMAX = 15
    CROSS_ENTROPY = 16
    SLICE = 17
    REPEAT = 18
    CLAMP = 19
    POW = 20
    SWIGLU = 21
    SIGMOID = 22
    TANH = 23
    RELU = 24
    MAX = 25


@dataclass(slots=True)
class FlatTensorGraph:
    """
    All tensor state in flat NumPy arrays. Tensors are integer handles.

    ``clear()`` resets ``next_handle`` to 0 — O(1), arrays are reused.
    No Python objects in the arrays, no closures, no reference cycles.
    """

    _capacity: int = 4096

    data: list = None
    grads: list = None
    requires_grad: np.ndarray = None
    shapes: list = None
    ops: list = None
    next_handle: int = 0

    def __post_init__(self):
        self.data = [None] * self._capacity
        self.grads = [None] * self._capacity
        self.requires_grad = np.zeros(self._capacity, dtype=np.bool_)
        self.shapes = [()] * self._capacity
        self.ops = [None] * self._capacity

    def _ensure_capacity(self, needed: int):
        if needed < self._capacity:
            return
        new_cap = max(self._capacity * 2, needed)
        self.data.extend([None] * (new_cap - self._capacity))
        self.grads.extend([None] * (new_cap - self._capacity))
        self.requires_grad = np.resize(self.requires_grad, new_cap)
        self.shapes.extend([()] * (new_cap - self._capacity))
        self.ops.extend([None] * (new_cap - self._capacity))
        self._capacity = new_cap

    def new_tensor(self, arr: np.ndarray, requires_grad: bool = False) -> int:
        self._ensure_capacity(self.next_handle + 1)
        h = self.next_handle
        self.next_handle += 1

        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)

        self.data[h] = arr
        self.shapes[h] = arr.shape
        self.requires_grad[h] = requires_grad
        if requires_grad:
            self.grads[h] = np.zeros_like(arr)
        return h

    def record_op(self, out_h: int, op: OpCode, children: tuple, aux: Any = None):
        self.ops[out_h] = (op, children, aux)

    def backward(self, loss_h: int, retain_graph: bool = False):
        visited = np.zeros(self.next_handle, dtype=np.bool_)
        topo: list = []
        stack = [(loss_h, False)]

        while stack:
            h, expanded = stack.pop()
            if expanded:
                topo.append(h)
                continue
            if visited[h]:
                continue
            visited[h] = True
            stack.append((h, True))
            op_info = self.ops[h]
            if op_info:
                _, children, _ = op_info
                for c in reversed(children):
                    if not visited[c]:
                        stack.append((c, False))

        # Seed the loss gradient with 1.0 (d loss / d loss). Overwrite any
        # pre-allocated zeros from new_tensor(requires_grad=...).
        self.grads[loss_h] = np.ones_like(self.data[loss_h])

        for h in reversed(topo):
            grad = self.grads[h]
            if grad is None:
                continue
            op_info = self.ops[h]
            if not op_info:
                continue
            op, children, aux = op_info
            self._backward_op(op, h, children, aux, grad)

        if not retain_graph:
            for h in topo:
                if self.ops[h] is not None:  # not a leaf
                    self.data[h] = None
                    self.shapes[h] = ()
                    self.ops[h] = None

    def _backward_op(self, op: OpCode, out_h: int, children: tuple, aux: Any, grad: np.ndarray):
        if op == OpCode.ADD:
            a, b = children
            _a_shape, _b_shape = aux
            if self.requires_grad[a]:
                ga = _broadcast_back(grad, _a_shape)
                self._accumulate_grad(a, ga)
            if self.requires_grad[b]:
                gb = _broadcast_back(grad, _b_shape)
                self._accumulate_grad(b, gb)
        elif op == OpCode.MUL:
            a, b = children
            _a_shape, _b_shape = aux
            if self.requires_grad[a]:
                ga = _broadcast_back(grad * self.data[b], _a_shape)
                self._accumulate_grad(a, ga)
            if self.requires_grad[b]:
                gb = _broadcast_back(grad * self.data[a], _b_shape)
                self._accumulate_grad(b, gb)
        elif op == OpCode.MATMUL:
            a, b = children
            _a_shape, _b_shape, _a_ndim, _b_ndim = aux
            if self.requires_grad[a]:
                if _a_ndim == 1 and _b_ndim >= 3:
                    ga = (grad[:, np.newaxis, :] * self.data[b]).sum(axis=(0, 2))
                elif _b_ndim >= 2:
                    ga = grad @ np.swapaxes(self.data[b], -2, -1)
                else:
                    ga = grad * self.data[b]
                if ga.shape != _a_shape:
                    ga = ga.reshape(_a_shape)
                self._accumulate_grad(a, ga)
            if self.requires_grad[b]:
                if _a_ndim == 1:
                    if _b_ndim == 1:
                        gb = self.data[a] * grad
                    elif _b_ndim == 2:
                        gb = self.data[a][:, np.newaxis] * grad[np.newaxis, :]
                    else:
                        gb = self.data[a][np.newaxis, :, np.newaxis] * grad[:, np.newaxis, :]
                elif _b_ndim == 1:
                    gb = np.matmul(self.data[a].reshape(-1, _a_shape[-1]).T, grad.ravel())
                elif _a_ndim >= 2 and _b_ndim >= 3:
                    gb = np.matmul(np.swapaxes(self.data[a], -2, -1), grad)
                else:
                    a_flat = self.data[a].reshape(-1, _a_shape[-1])
                    g_flat = grad.reshape(-1, _b_shape[-1])
                    gb = np.matmul(a_flat.T, g_flat)
                if gb.shape != _b_shape:
                    gb = gb.reshape(_b_shape)
                self._accumulate_grad(b, gb)
        elif op == OpCode.NEG:
            a = children[0]
            if self.requires_grad[a]:
                self._accumulate_grad(a, -grad)
        elif op == OpCode.POW:
            a = children[0]
            p = aux
            if self.requires_grad[a]:
                ga = p * (self.data[a] ** (p - 1)) * grad
                self._accumulate_grad(a, ga)
        elif op == OpCode.TRANSPOSE:
            a = children[0]
            _ndim = aux
            if self.requires_grad[a]:
                tg = (
                    grad.T
                    if _ndim == 2
                    else np.transpose(grad, list(range(_ndim - 2)) + [_ndim - 1, _ndim - 2])
                )
                self._accumulate_grad(a, tg)
        elif op == OpCode.RESHAPE:
            a = children[0]
            if self.requires_grad[a]:
                self._accumulate_grad(a, grad.reshape(self.shapes[a]))
        elif op == OpCode.SLICE:
            a = children[0]
            key = aux
            if self.requires_grad[a]:
                full = np.zeros(self.shapes[a], dtype=np.float32)
                if _basic_index(key):
                    full[key] += grad
                else:
                    np.add.at(full, key, grad)
                self._accumulate_grad(a, full)
        elif op == OpCode.SUM:
            a = children[0]
            if self.requires_grad[a]:
                self._accumulate_grad(a, np.full_like(self.data[a], grad))
        elif op == OpCode.MEAN:
            a = children[0]
            n = aux
            if self.requires_grad[a]:
                self._accumulate_grad(a, np.full_like(self.data[a], grad / n))
        elif op == OpCode.MAX:
            a = children[0]
            if self.requires_grad[a]:
                mask = self.data[a] == self.data[a].max()
                self._accumulate_grad(a, np.where(mask, grad, 0.0))
        elif op == OpCode.SIGMOID:
            a = children[0]
            s = aux
            if self.requires_grad[a]:
                self._accumulate_grad(a, s * (1 - s) * grad)
        elif op == OpCode.TANH:
            a = children[0]
            t = aux
            if self.requires_grad[a]:
                self._accumulate_grad(a, (1 - t * t) * grad)
        elif op == OpCode.RELU:
            a = children[0]
            if self.requires_grad[a]:
                self._accumulate_grad(a, np.where(self.data[a] > 0, grad, 0.0))
        elif op == OpCode.SILU:
            a = children[0]
            s, d = aux
            if self.requires_grad[a]:
                d_silu = s + d * s * (1 - s)
                self._accumulate_grad(a, d_silu * grad)
        elif op == OpCode.GELU:
            a = children[0]
            d_gelu = aux
            if self.requires_grad[a]:
                self._accumulate_grad(a, d_gelu * grad)
        elif op == OpCode.SOFTMAX:
            if aux is not None:
                s, dim = aux
                a = children[0]
                if self.requires_grad[a]:
                    sg = np.sum(s * grad, axis=dim, keepdims=True)
                    self._accumulate_grad(a, s * (grad - sg))
        elif op == OpCode.CROSS_ENTROPY:
            logits = children[0]
            _probs, n, t, ndim, orig_shape = aux
            if self.requires_grad[logits]:
                probs = _probs.copy()
                probs[np.arange(n), t] -= 1
                probs /= n
                if ndim > 2:
                    grad_val = probs.reshape(orig_shape) * grad
                else:
                    grad_val = probs * grad
                self._accumulate_grad(logits, grad_val)
        elif op == OpCode.LAYER_NORM:
            x, weight, bias = children
            normed, var, eps, d_ndim = aux
            sum_axes = tuple(range(grad.ndim - 1))
            norm_axis = -1 if d_ndim > 2 else 1
            if self.requires_grad[x]:
                g_hat = grad * self.data[weight] / np.sqrt(var + eps)
                gx = (
                    g_hat
                    - g_hat.mean(axis=norm_axis, keepdims=True)
                    - normed * (g_hat * normed).mean(axis=norm_axis, keepdims=True)
                )
                self._accumulate_grad(x, gx)
            if self.requires_grad[weight]:
                gw = (grad * normed).sum(axis=sum_axes)
                self._accumulate_grad(weight, gw)
            if self.requires_grad[bias]:
                gb = grad.sum(axis=sum_axes)
                self._accumulate_grad(bias, gb)
        elif op == OpCode.RMS_NORM:
            x, weight = children
            x_normed, rms, eps, d_ndim = aux
            _N = self.data[x].shape[-1]
            sum_axes = tuple(range(grad.ndim - 1))
            if self.requires_grad[x]:
                g_yw = grad * self.data[weight]
                gx = g_yw / rms - self.data[x] * (g_yw * self.data[x]).sum(axis=-1, keepdims=True) / (_N * rms**3)
                self._accumulate_grad(x, gx)
            if self.requires_grad[weight]:
                gw = (grad * x_normed).sum(axis=sum_axes)
                self._accumulate_grad(weight, gw)
        elif op == OpCode.SWIGLU:
            a, b = children
            if self.requires_grad[a]:
                sig = 1.0 / (1.0 + np.exp(-self.data[a]))
                d_swiglu = sig * (1.0 + self.data[a] * (1.0 - sig))
                self._accumulate_grad(a, grad * d_swiglu)
            if self.requires_grad[b]:
                sig = 1.0 / (1.0 + np.exp(-self.data[a]))
                self._accumulate_grad(b, grad * sig)

    def _accumulate_grad(self, h: int, g: np.ndarray):
        if not self.requires_grad[h]:
            return
        if self.grads[h] is None:
            self.grads[h] = g.copy()
        else:
            self.grads[h] += g

    def zero_grads(self):
        for h in range(self.next_handle):
            if self.grads[h] is not None:
                self.grads[h].fill(0.0)

    def get_data(self, h: int) -> np.ndarray:
        return self.data[h]

    def get_grad(self, h: int) -> np.ndarray | None:
        return self.grads[h]

    def clear(self):
        self.next_handle = 0


_thread_graph = threading.local()


def get_graph() -> FlatTensorGraph:
    if not hasattr(_thread_graph, 'graph'):
        _thread_graph.graph = FlatTensorGraph()
    return _thread_graph.graph


def clear_graph():
    get_graph().clear()


# ---------------------------------------------------------------------------
# FlatTensor — lightweight user-facing object (handle + graph ref only)
# ---------------------------------------------------------------------------


class FlatTensor:
    __slots__ = ('handle', '_graph')

    def __init__(self, handle: int, graph: FlatTensorGraph = None):
        self.handle = handle
        self._graph = graph or get_graph()

    @property
    def data(self) -> np.ndarray:
        return self._graph.data[self.handle]

    @data.setter
    def data(self, value: np.ndarray):
        self._graph.data[self.handle] = value

    @property
    def grad(self) -> np.ndarray | None:
        return self._graph.grads[self.handle]

    @grad.setter
    def grad(self, value: np.ndarray | None):
        self._graph.grads[self.handle] = value

    @property
    def shape(self) -> tuple:
        return self._graph.shapes[self.handle]

    @property
    def requires_grad(self) -> bool:
        return self._graph.requires_grad[self.handle]

    @requires_grad.setter
    def requires_grad(self, value: bool):
        self._graph.requires_grad[self.handle] = value

    def backward(self):
        self._graph.backward(self.handle)

    def item(self) -> float:
        return float(self.data.flat[0])

    def numpy(self) -> np.ndarray:
        return self.data

    def detach(self) -> 'FlatTensor':
        return FlatTensor(self._graph.new_tensor(self.data.copy(), requires_grad=False), self._graph)

    def clone(self) -> 'FlatTensor':
        return FlatTensor(self._graph.new_tensor(self.data.copy(), requires_grad=self.requires_grad), self._graph)

    def T(self) -> 'FlatTensor':
        if self.data.ndim != 2:
            raise RuntimeError("T() expects a 2D tensor")
        return flat_transpose(self)

    def view(self, *shape) -> 'FlatTensor':
        return flat_reshape(self, shape)

    def reshape(self, *shape) -> 'FlatTensor':
        return flat_reshape(self, shape)

    def sum(self) -> 'FlatTensor':
        return flat_sum(self)

    def mean(self) -> 'FlatTensor':
        return flat_mean(self)

    def tolist(self):
        return self.data.tolist()

    def __add__(self, other):
        return flat_add(self, other if isinstance(other, FlatTensor) else _wrap(other))

    def __radd__(self, other):
        return flat_add(_wrap(other), self)

    def __mul__(self, other):
        return flat_mul(self, other if isinstance(other, FlatTensor) else _wrap(other))

    def __rmul__(self, other):
        return flat_mul(_wrap(other), self)

    def __matmul__(self, other):
        return flat_matmul(self, other if isinstance(other, FlatTensor) else _wrap(other))

    def __neg__(self):
        return flat_neg(self)

    def __repr__(self):
        return f"FlatTensor(handle={self.handle}, shape={self.shape})"


def _wrap(arr) -> FlatTensor:
    """Wrap a raw array or scalar into a FlatTensor (no grad)."""
    if isinstance(arr, FlatTensor):
        return arr
    return FlatTensor(get_graph().new_tensor(np.asarray(arr, dtype=np.float32), requires_grad=False))


# ---------------------------------------------------------------------------
# Op constructors — each creates a new handle and records the opcode
# ---------------------------------------------------------------------------


def _new_output(
    a: FlatTensor,
    b: FlatTensor | None,
    op: OpCode,
    compute_fn: Callable,
    children: tuple,
    aux=None,
) -> FlatTensor:
    g = a._graph
    b_data = b.data if b else None
    out_data = compute_fn(a.data, b_data)
    out_h = g.new_tensor(
        out_data,
        requires_grad=a.requires_grad or (b.requires_grad if b else False),
    )
    g.record_op(out_h, op, (a.handle, b.handle) if b else (a.handle,), aux)
    return FlatTensor(out_h, g)


def flat_add(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return _new_output(
        a, b, OpCode.ADD,
        lambda x, y: x + y,
        (a.handle, b.handle),
        aux=(a.shape, b.shape),
    )


def flat_mul(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return _new_output(
        a, b, OpCode.MUL,
        lambda x, y: x * y,
        (a.handle, b.handle),
        aux=(a.shape, b.shape),
    )


def flat_neg(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.NEG,
        lambda x, _: -x,
        (a.handle,),
    )


def flat_sub(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return flat_add(a, flat_neg(b))


def flat_pow(a: FlatTensor, p) -> FlatTensor:
    return _new_output(
        a, None, OpCode.POW,
        lambda x, _: x ** p,
        (a.handle,),
        aux=p,
    )


def flat_matmul(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return _new_output(
        a, b, OpCode.MATMUL,
        lambda x, y: np.matmul(x, y),
        (a.handle, b.handle),
        aux=(a.shape, b.shape, a.data.ndim, b.data.ndim),
    )


def flat_transpose(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.TRANSPOSE,
        lambda x, _: x.T,
        (a.handle,),
        aux=a.data.ndim,
    )


def flat_reshape(a: FlatTensor, shape) -> FlatTensor:
    return _new_output(
        a, None, OpCode.RESHAPE,
        lambda x, _: x.reshape(shape),
        (a.handle,),
        aux=shape,
    )


def flat_slice(a: FlatTensor, key) -> FlatTensor:
    return _new_output(
        a, None, OpCode.SLICE,
        lambda x, _: x[key] if isinstance(key, tuple) else x[(key,)],
        (a.handle,),
        aux=key if isinstance(key, tuple) else (key,),
    )


def flat_sum(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.SUM,
        lambda x, _: x.sum(),
        (a.handle,),
    )


def flat_mean(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.MEAN,
        lambda x, _: x.mean(),
        (a.handle,),
        aux=a.data.size,
    )


def flat_max(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.MAX,
        lambda x, _: np.array(x.max()),
        (a.handle,),
    )


def flat_sigmoid(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.SIGMOID,
        lambda x, _: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))),
        (a.handle,),
        aux=None,  # s recomputed in backward from x
    )


def flat_tanh(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.TANH,
        lambda x, _: np.tanh(x),
        (a.handle,),
        aux=None,  # t recomputed in backward from x
    )


def flat_relu(a: FlatTensor) -> FlatTensor:
    return _new_output(
        a, None, OpCode.RELU,
        lambda x, _: np.maximum(x, 0),
        (a.handle,),
    )


def flat_silu(a: FlatTensor) -> FlatTensor:
    s = 1.0 / (1.0 + np.exp(-a.data))
    return _new_output(
        a, None, OpCode.SILU,
        lambda x, _: x * s,
        (a.handle,),
        aux=(s, a.data),
    )


def flat_gelu(a: FlatTensor) -> FlatTensor:
    d = a.data
    _GELU_C = float(np.sqrt(2 / np.pi))
    _GELU_K = 0.044715
    tv = np.tanh(_GELU_C * (d + _GELU_K * (d * d * d)))
    t = 0.5 * d * (1.0 + tv)
    d_gelu = 0.5 * (1.0 + tv) + 0.5 * d * (1.0 - tv * tv) * _GELU_C * (1.0 + 3.0 * _GELU_K * (d * d))
    return _new_output(
        a, None, OpCode.GELU,
        lambda x, _: t,
        (a.handle,),
        aux=d_gelu,
    )


def flat_softmax(a: FlatTensor, dim: int = -1) -> FlatTensor:
    d = a.data
    meaned = d - d.max(axis=dim, keepdims=True)
    exp_d = np.exp(meaned)
    s = exp_d / exp_d.sum(axis=dim, keepdims=True)
    return _new_output(
        a, None, OpCode.SOFTMAX,
        lambda x, _: s,
        (a.handle,),
        aux=(s, dim),
    )


def flat_cross_entropy(logits: FlatTensor, targets: FlatTensor) -> FlatTensor:
    orig_shape = logits.data.shape
    ndim = logits.data.ndim
    logits_2d = logits.data.reshape(-1, orig_shape[-1]) if ndim > 2 else logits.data
    mx = logits_2d.max(axis=-1, keepdims=True)
    diff = logits_2d - mx
    lp = diff - np.log(np.exp(diff).sum(axis=-1, keepdims=True))
    n = lp.shape[0]
    t = targets.data.astype(int).flatten()
    t = np.clip(t, 0, lp.shape[-1] - 1)
    loss = -lp[np.arange(n), t].mean()
    _probs = np.exp(lp)
    out_h = get_graph().new_tensor(np.array(loss, dtype=np.float32), requires_grad=True)
    get_graph().record_op(
        out_h,
        OpCode.CROSS_ENTROPY,
        (logits.handle, targets.handle),
        aux=(_probs, n, t, ndim, orig_shape),
    )
    return FlatTensor(out_h, get_graph())


def flat_layernorm(x: FlatTensor, weight: FlatTensor, bias: FlatTensor, eps: float = 1e-5) -> FlatTensor:
    d = x.data
    mean = d.mean(axis=-1, keepdims=True)
    var = d.var(axis=-1, keepdims=True)
    normed = (d - mean) / np.sqrt(var + eps)
    result = normed * weight.data + bias.data
    out_h = get_graph().new_tensor(result, requires_grad=x.requires_grad)
    get_graph().record_op(
        out_h,
        OpCode.LAYER_NORM,
        (x.handle, weight.handle, bias.handle),
        aux=(normed, var, eps, d.ndim),
    )
    return FlatTensor(out_h, get_graph())


def flat_rmsnorm(x: FlatTensor, weight: FlatTensor, eps: float = 1e-5) -> FlatTensor:
    d = x.data
    rms = np.sqrt(np.mean(d**2, axis=-1, keepdims=True) + eps)
    x_normed = d / rms
    result = x_normed * weight.data
    out_h = get_graph().new_tensor(result, requires_grad=x.requires_grad)
    get_graph().record_op(
        out_h,
        OpCode.RMS_NORM,
        (x.handle, weight.handle),
        aux=(x_normed, rms, eps, d.ndim),
    )
    return FlatTensor(out_h, get_graph())


def flat_swiglu(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return _new_output(
        a, b, OpCode.SWIGLU,
        lambda x, y: x * (1.0 / (1.0 + np.exp(-x))) * y,
        (a.handle, b.handle),
    )


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def tensor(arr: np.ndarray, requires_grad: bool = False) -> FlatTensor:
    return FlatTensor(get_graph().new_tensor(arr, requires_grad=requires_grad))


def zeros(shape, requires_grad: bool = False) -> FlatTensor:
    return FlatTensor(get_graph().new_tensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad))


def ones(shape, requires_grad: bool = False) -> FlatTensor:
    return FlatTensor(get_graph().new_tensor(np.ones(shape, dtype=np.float32), requires_grad=requires_grad))


def randn(shape, requires_grad: bool = False) -> FlatTensor:
    return FlatTensor(get_graph().new_tensor(np.random.randn(*shape).astype(np.float32), requires_grad=requires_grad))


# ---------------------------------------------------------------------------
# no_grad context manager
# ---------------------------------------------------------------------------


_NO_GRAD = False


class no_grad:
    def __enter__(self):
        global _NO_GRAD
        self._prev = _NO_GRAD
        _NO_GRAD = True
        return self

    def __exit__(self, *args):
        global _NO_GRAD
        _NO_GRAD = self._prev

    def __call__(self, func):
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper


def _basic_index(key: tuple) -> bool:
    for k in key:
        if k is None or k is Ellipsis:
            continue
        if isinstance(k, slice):
            continue
        if isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
            continue
        return False
    return True


def _broadcast_back(g: np.ndarray, shape: tuple) -> np.ndarray:
    if g.ndim > len(shape):
        g = g.sum(axis=tuple(range(g.ndim - len(shape))), keepdims=False)
    elif g.ndim < len(shape):
        g = g.reshape((1,) * (len(shape) - g.ndim) + g.shape)
    needs_broadcast = False
    for i, d in enumerate(shape):
        if i < g.ndim:
            if d == 1 and g.shape[i] > 1:
                g = np.sum(g, axis=i, keepdims=True)
            elif g.shape[i] == 1 and d != 1:
                needs_broadcast = True
    if needs_broadcast:
        g = np.broadcast_to(g, shape)
    return g.copy()
