"""
Hybrid Tensor — Tensor object API backed by flat integer handle graph.

User code sees Tensor objects with .data, .grad, .backward().
Internally: flat graph of integer handles, no Python object cycles.
"""

from __future__ import annotations

import numpy as np
import threading
from dataclasses import dataclass
from typing import Any, Callable
from enum import IntEnum


class OpCode(IntEnum):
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


@dataclass(slots=True)
class FlatGraph:
    """Internal flat tensor graph — no Python objects, no cycles."""
    _capacity: int = 4096
    
    data: list[np.ndarray] = None
    grads: list[np.ndarray | None] = None
    requires_grad: np.ndarray = None
    shapes: list[tuple[int, ...]] = None
    ops: list[tuple[OpCode, tuple[int, ...], Any] | None] = None
    next_handle: int = 0
    
    def __post_init__(self):
        self.data = [None] * self._capacity
        self.grads = [None] * self._capacity
        self.requires_grad = np.zeros(self._capacity, dtype=np.bool_)
        self.shapes = [()] * self._capacity
        self.ops = [None] * self._capacity
    
    def _ensure(self, n: int):
        if n < self._capacity:
            return
        new_cap = max(self._capacity * 2, n)
        self.data.extend([None] * (new_cap - self._capacity))
        self.grads.extend([None] * (new_cap - self._capacity))
        self.requires_grad = np.resize(self.requires_grad, new_cap)
        self.shapes.extend([()] * (new_cap - self._capacity))
        self.ops.extend([None] * (new_cap - self._capacity))
        self._capacity = new_cap
    
    def new_tensor(self, arr: np.ndarray, requires_grad: bool = False) -> int:
        self._ensure(self.next_handle + 1)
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
    
    def record(self, out_h: int, op: OpCode, children: tuple[int, ...], aux: Any = None):
        self.ops[out_h] = (op, children, aux)
    
    def backward(self, loss_h: int, retain_graph: bool = False):
        visited = np.zeros(self.next_handle, dtype=np.bool_)
        topo = []
        stack = [(loss_h, False)]
        
        while stack:
            h, expanded = stack.pop()
            if visited[h]:
                continue
            if expanded:
                topo.append(h)
                visited[h] = True
                continue
            visited[h] = True
            stack.append((h, True))
            op_info = self.ops[h]
            if op_info:
                _, children, _ = op_info
                for c in reversed(children):
                    if not visited[c]:
                        stack.append((c, False))
        
        if self.grads[loss_h] is None:
            self.grads[loss_h] = np.ones_like(self.data[loss_h])
        
        for h in reversed(topo):
            grad = self.grads[h]
            if grad is None:
                continue
            op_info = self.ops[h]
            if not op_info:
                continue
            
            op, children, aux = op_info
            self._bwd(op, h, children, aux, grad)
        
        if not retain_graph:
            for h in topo:
                if self.ops[h] is not None:
                    self.data[h] = None
                    self.shapes[h] = ()
                    self.ops[h] = None
    
    def _bwd(self, op: OpCode, out_h: int, children: tuple[int, ...], aux: Any, grad: np.ndarray):
        if op == OpCode.ADD:
            a, b = children
            self._acc(a, _broadcast(grad, self.shapes[a]))
            self._acc(b, _broadcast(grad, self.shapes[b]))
        elif op == OpCode.MUL:
            a, b = children
            self._acc(a, _broadcast(grad * self.data[b], self.shapes[a]))
            self._acc(b, _broadcast(grad * self.data[a], self.shapes[b]))
        elif op == OpCode.MATMUL:
            a, b = children
            self._matmul_bwd(a, b, grad)
        elif op == OpCode.SILU:
            a = children[0]
            x = self.data[a]
            sig = 1.0 / (1.0 + np.exp(-x))
            self._acc(a, grad * sig * (1.0 + x * (1.0 - sig)))
        elif op == OpCode.GELU:
            a = children[0]
            x = self.data[a]
            cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
            self._acc(a, grad * cdf)
        elif op == OpCode.SWIGLU:
            a, b = children
            self._acc(a, grad * self._swiglu_grad(self.data[a]))
            self._acc(b, grad * self._sigmoid(self.data[a]))
        elif op == OpCode.SUM:
            a = children[0]
            self._acc(a, np.ones_like(self.data[a]) * grad)
    
    def _matmul_bwd(self, a: int, b: int, grad: np.ndarray):
        a_data = self.data[a]
        b_data = self.data[b]
        a_req = self.requires_grad[a]
        b_req = self.requires_grad[b]
        
        if a_req or self.grads[a] is not None:
            ga = grad @ b_data.swapaxes(-2, -1) if b_data.ndim >= 2 else grad * b_data
            self._acc(a, ga.reshape(self.shapes[a]))
        if b_req or self.grads[b] is not None:
            gb = a_data.swapaxes(-2, -1) @ grad if a_data.ndim >= 2 else a_data * grad
            self._acc(b, gb.reshape(self.shapes[b]))
    
    def _acc(self, h: int, g: np.ndarray):
        if not self.requires_grad[h]:
            return
        if self.grads[h] is None:
            self.grads[h] = g.copy()
        else:
            self.grads[h] += g
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))
    
    def _swiglu_grad(self, x: np.ndarray) -> np.ndarray:
        sig = self._sigmoid(x)
        return sig * (1.0 + x * (1.0 - sig))
    
    def zero_grads(self):
        for h in range(self.next_handle):
            if self.grads[h] is not None:
                self.grads[h].fill(0.0)
    
    def clear(self):
        self.next_handle = 0


_thread_graph = threading.local()

def _get_graph() -> FlatGraph:
    if not hasattr(_thread_graph, 'graph'):
        _thread_graph.graph = FlatGraph()
    return _thread_graph.graph


def _broadcast(g: np.ndarray, target: tuple) -> np.ndarray:
    if g.shape == target:
        return g
    extra = g.ndim - len(target)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    for i, (gd, td) in enumerate(zip(g.shape, target)):
        if gd != td and td == 1:
            g = g.sum(axis=i, keepdims=True)
    return g


# =============================================================================
# Tensor — user-facing object, delegates to flat graph
# =============================================================================

class Tensor:
    """
    Hybrid tensor: familiar API, flat graph internals.
    
    - .data -> graph.data[handle]
    - .grad -> graph.grads[handle] 
    - .backward() -> graph.backward(handle)
    - ops return new Tensor with new handle
    """
    __slots__ = ('_handle', '_graph')
    
    def __init__(
        self,
        data=None,
        requires_grad: bool = False,
        _handle: int = None,
        _graph: FlatGraph = None,
        _children: tuple = (),  # ignored — kept for compat
        _copy: bool = True,
        _raw: bool = False,
    ):
        g = _graph or _get_graph()
        
        if _handle is not None:
            # Constructed from graph handle (internal use)
            self._handle = _handle
            self._graph = g
            return
        
        if data is None:
            raise ValueError("data is required when _handle is not provided")
        
        # Constructed from data (user use)
        if isinstance(data, np.ndarray):
            if not _raw and data.dtype != np.float32:
                data = data.astype(np.float32)
            elif _copy and not _raw:
                data = data.copy()
        elif isinstance(data, (list, memoryview)):
            data = np.array(data, dtype=np.float32) if not _raw else np.array(data)
        elif hasattr(data, "detach"):  # PyTorch tensor
            data = data.detach().cpu().numpy().astype(np.float32)
        else:
            data = np.asarray(data, dtype=np.float32) if not _raw else np.asarray(data)
        
        self._handle = g.new_tensor(data, requires_grad=requires_grad)
        self._graph = g
    
    # ---- Properties (delegate to graph) ----
    
    @property
    def data(self) -> np.ndarray:
        return self._graph.data[self._handle]
    
    @property
    def grad(self) -> 'Tensor | None':
        g_data = self._graph.grads[self._handle]
        if g_data is None:
            return None
        # Return a view tensor (no graph connection)
        return Tensor(g_data, _graph=self._graph, _raw=True)
    
    @grad.setter
    def grad(self, value):
        if value is None:
            self._graph.grads[self._handle] = None
        elif isinstance(value, Tensor):
            self._graph.grads[self._handle] = value.data
        else:
            self._graph.grads[self._handle] = np.asarray(value, dtype=np.float32)
    
    @property
    def shape(self) -> tuple:
        return self._graph.shapes[self._handle]
    
    @property
    def requires_grad(self) -> bool:
        return self._graph.requires_grad[self._handle]
    
    @requires_grad.setter
    def requires_grad(self, value: bool):
        self._graph.requires_grad[self._handle] = value
    
    # ---- PyTorch-compat ----
    
    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, handle={self._handle})"
    
    def __len__(self):
        if self.data.ndim == 0:
            raise TypeError("len() of 0-d tensor")
        return self.data.shape[0]
    
    def item(self):
        return float(self.data.flat[0])
    
    def tolist(self):
        return self.data.tolist()
    
    def dim(self) -> int:
        return self.data.ndim
    
    def numel(self) -> int:
        return int(np.prod(self.shape))
    
    def size(self, dim=None):
        if dim is None:
            return self.shape
        return self.shape[dim]
    
    def squeeze(self, dim=None):
        return self._wrap(self.data.squeeze() if dim is None else self.data.squeeze(axis=dim), requires_grad=False)
    
    def unsqueeze(self, dim: int):
        return self._wrap(np.expand_dims(self.data, axis=dim), requires_grad=False)
    
    def view(self, *shape):
        return self._wrap(self.data.reshape(shape), requires_grad=self.requires_grad)
    
    def reshape(self, *s):
        return self.view(*s)
    
    def transpose(self, dim0, dim1):
        return self._wrap(np.swapaxes(self.data, dim0, dim1), requires_grad=self.requires_grad)
    
    def permute(self, *dims):
        return self._wrap(np.transpose(self.data, dims), requires_grad=self.requires_grad)
    
    def contiguous(self):
        return self
    
    def clone(self):
        return Tensor(self.data.copy(), requires_grad=self.requires_grad)
    
    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False)
    
    def cpu(self):
        return self
    
    def numpy(self):
        return self.data
    
    def float(self):
        if self.data.dtype != np.float32:
            return Tensor(self.data.astype(np.float32), requires_grad=self.requires_grad)
        return self
    
    def half(self):
        return Tensor(self.data.astype(np.float16), requires_grad=self.requires_grad, _raw=True)
    
    def to(self, device=None, dtype=None, non_blocking=False):
        if dtype is not None:
            if hasattr(dtype, "_np"):
                dtype = dtype._np
            if dtype in (np.float16, np.float32, np.float64, "float16", "float32", "float64"):
                return Tensor(self.data.astype(np.float32), requires_grad=self.requires_grad)
            elif dtype in (np.int8, np.int16, np.int32, np.int64, "int8", "int16", "int32", "int64"):
                return Tensor(self.data.astype(dtype), requires_grad=self.requires_grad, _raw=True)
        return self
    
    def requires_grad_(self, req=True):
        self.requires_grad = req
        return self
    
    def zero_(self):
        self.data.fill(0.0)
        return self
    
    def fill_(self, val):
        self.data.fill(val)
        return self
    
    # ---- Comparison ops (return non-differentiable mask) ----
    
    def _cmp(self, other, op):
        o = other.data if isinstance(other, Tensor) else other
        return Tensor(op(self.data, o).astype(np.float32), requires_grad=False)
    
    def __eq__(self, other): return self._cmp(other, lambda x, y: x == y)
    def __ne__(self, other): return self._cmp(other, lambda x, y: x != y)
    def __lt__(self, other): return self._cmp(other, lambda x, y: x < y)
    def __le__(self, other): return self._cmp(other, lambda x, y: x <= y)
    def __gt__(self, other): return self._cmp(other, lambda x, y: x > y)
    def __ge__(self, other): return self._cmp(other, lambda x, y: x >= y)
    
    # ---- Math ops (create new handle, record in graph) ----
    
    def _wrap(self, arr: np.ndarray, requires_grad: bool = False) -> 'Tensor':
        return Tensor(arr, requires_grad=requires_grad, _graph=self._graph)
    
    def _binary(self, other, op: OpCode, compute_fn: Callable) -> 'Tensor':
        o = other if isinstance(other, Tensor) else Tensor(other, _graph=self._graph)
        out_data = compute_fn(self.data, o.data)
        req = self.requires_grad or o.requires_grad
        out_h = self._graph.new_tensor(out_data, requires_grad=req)
        self._graph.record(out_h, op, (self._handle, o._handle))
        return Tensor(_handle=out_h, _graph=self._graph)
    
    def _unary(self, op: OpCode, compute_fn: Callable) -> 'Tensor':
        out_data = compute_fn(self.data)
        out_h = self._graph.new_tensor(out_data, requires_grad=self.requires_grad)
        self._graph.record(out_h, op, (self._handle,))
        return Tensor(_handle=out_h, _graph=self._graph)
    
    def __add__(self, other):
        from domain.training._internal.slonet import _accel_op
        return self._binary(other, OpCode.ADD, lambda x, y: _accel_op("add", x, y, lambda u, v: u + v))
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __sub__(self, other):
        from domain.training._internal.slonet import _accel_op
        return self._binary(other, OpCode.SUB, lambda x, y: _accel_op("sub", x, y, lambda u, v: u - v))
    
    def __rsub__(self, other):
        o = other if isinstance(other, Tensor) else Tensor(other, _graph=self._graph)
        return o.__sub__(self)
    
    def __mul__(self, other):
        from domain.training._internal.slonet import _accel_op
        return self._binary(other, OpCode.MUL, lambda x, y: _accel_op("mul", x, y, lambda u, v: u * v))
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __truediv__(self, other):
        from domain.training._internal.slonet import _accel_op
        return self._binary(other, OpCode.DIV, lambda x, y: _accel_op("div", x, y, lambda u, v: u / v))
    
    def __neg__(self):
        return self._unary(OpCode.NEG, lambda x: -x)
    
    def __pow__(self, p):
        return self._unary(OpCode.POW, lambda x: x ** p)
    
    def __matmul__(self, other):
        return self._binary(other, OpCode.MATMUL, lambda x, y: _matmul_flat(x, y))
    
    def T(self):
        return self._unary(OpCode.TRANSPOSE, lambda x: x.T)
    
    def sum(self):
        out_h = self._graph.new_tensor(self.data.sum(), requires_grad=self.requires_grad)
        self._graph.record(out_h, OpCode.SUM, (self._handle,))
        return Tensor(_handle=out_h, _graph=self._graph)
    
    def mean(self):
        out_h = self._graph.new_tensor(self.data.mean(), requires_grad=self.requires_grad)
        self._graph.record(out_h, OpCode.MEAN, (self._handle,))
        return Tensor(_handle=out_h, _graph=self._graph)
    
    def max(self):
        return self._unary(OpCode.MAX, lambda x: np.array(x.max(), dtype=np.float32))
    
    def abs(self):
        return self._unary(OpCode.ABS, lambda x: np.abs(x))
    
    def sqrt(self):
        return self._unary(OpCode.SQRT, lambda x: np.sqrt(np.maximum(x, 0)))
    
    def clamp(self, min_val=None, max_val=None):
        return self._unary(OpCode.CLAMP, lambda x: np.clip(x, min_val, max_val))
    
    def softmax(self, dim=-1):
        return self._unary(OpCode.SOFTMAX, lambda x: softmax_np(x, dim))
    
    def log_softmax(self, dim=-1):
        return self._unary(OpCode.LOG_SOFTMAX, lambda x: log_softmax_np(x, dim))
    
    def backward(self):
        self._graph.backward(self._handle)
    
    def forward_grad(self, tangents: dict = None) -> dict:
        # Not implemented in hybrid yet — falls back to original if needed
        raise NotImplementedError("forward_grad not yet in hybrid")
    
    def jvp(self, v: 'Tensor') -> 'Tensor':
        raise NotImplementedError("jvp not yet in hybrid")


# ---- Activation functions (record in graph) ----

def silu(x: Tensor) -> Tensor:
    return x._unary(OpCode.SILU, lambda a: a * (1.0 / (1.0 + np.exp(-a))))

def gelu(x: Tensor) -> Tensor:
    return x._unary(OpCode.GELU, lambda a: 0.5 * a * (1.0 + np.tanh(np.sqrt(2/np.pi) * (a + 0.044715 * a**3))))

def _swiglu(h1: Tensor, h3: Tensor) -> Tensor:
    from domain.training._internal.slonet import _swiglu as _orig
    out_data = _orig(h1.data, h3.data)
    req = h1.requires_grad or h3.requires_grad
    out_h = h1._graph.new_tensor(out_data, requires_grad=req)
    h1._graph.record(out_h, OpCode.SWIGLU, (h1._handle, h3._handle))
    return Tensor(_handle=out_h, _graph=h1._graph)


# ---- Matmul (uses existing _matmul logic) ----

def _matmul_flat(a_data, b_data):
    """Matmul using the same accelerator seam as slonet.py."""
    from domain.slolib._internal.gpu import count_dispatch
    out_elems = a_data.shape[-2] * b_data.shape[-1] if a_data.ndim >= 2 else 1
    _use_acc = out_elems >= 16384
    if _use_acc:
        # Lazy accelerator — same pin logic as slonet
        try:
            from domain.training._internal.slonet import _get_accelerator
            acc = _get_accelerator()
            _use_acc = acc is not None and acc.name != "cpu"
        except Exception:
            _use_acc = False
    if _use_acc:
        try:
            from domain.training._internal.slonet import _get_accelerator
            acc = _get_accelerator()
            result = acc.matmul(a_data, b_data)
            count_dispatch("gpu_matmuls")
        except Exception:
            count_dispatch("fallbacks")
            count_dispatch("cpu_matmuls")
            result = np.matmul(a_data, b_data)
    else:
        if out_elems >= 16384:
            count_dispatch("cpu_matmuls")
        result = np.matmul(a_data, b_data)
    return result


# ---- Softmax helpers ----

def softmax_np(x: np.ndarray, dim: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=dim, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=dim, keepdims=True)

def log_softmax_np(x: np.ndarray, dim: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=dim, keepdims=True)
    lse = x_max + np.log(np.sum(np.exp(x - x_max), axis=dim, keepdims=True))
    return x - lse


# ---- Cross entropy ----

def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Cross entropy loss — records as single op for backward."""
    logits_data = logits.data
    targets_data = targets.data.astype(np.int64)
    
    # Flatten for batch computation
    if logits_data.ndim > 2:
        logits_data = logits_data.reshape(-1, logits_data.shape[-1])
        targets_data = targets_data.reshape(-1)
    
    # Stable log_softmax + nll
    log_probs = log_softmax_np(logits_data, dim=-1)
    nll = -log_probs[np.arange(len(targets_data)), targets_data]
    loss_data = np.mean(nll)
    
    req = logits.requires_grad
    out_h = logits._graph.new_tensor(loss_data, requires_grad=req)
    logits._graph.record(out_h, OpCode.CROSS_ENTROPY, (logits._handle, targets._handle))
    return Tensor(_handle=out_h, _graph=logits._graph)


# ---- no_grad context ----

_no_grad_state = threading.local()

class no_grad:
    """Disable gradient tracking — graph still used but requires_grad=False on new tensors."""
    def __enter__(self):
        _no_grad_state.enabled = True
        return self
    
    def __exit__(self, *args):
        _no_grad_state.enabled = False
    
    def __call__(self, func):
        import functools
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper


def _check_no_grad() -> bool:
    return getattr(_no_grad_state, 'enabled', False)


# Patch Tensor.__init__ to respect no_grad
_orig_init = Tensor.__init__

def _patched_init(self, *args, **kwargs):
    if _check_no_grad():
        kwargs['requires_grad'] = False
    _orig_init(self, *args, **kwargs)

Tensor.__init__ = _patched_init


# ---- Global functions ----

def tensor(arr: np.ndarray, requires_grad: bool = False) -> Tensor:
    """Create tensor — respects no_grad context."""
    if _check_no_grad():
        requires_grad = False
    return Tensor(arr, requires_grad=requires_grad)

def zeros(*shape, requires_grad: bool = False) -> Tensor:
    return tensor(np.zeros(shape, dtype=np.float32), requires_grad)

def ones(*shape, requires_grad: bool = False) -> Tensor:
    return tensor(np.ones(shape, dtype=np.float32), requires_grad)

def randn(*shape, requires_grad: bool = False) -> Tensor:
    return tensor(np.random.randn(*shape).astype(np.float32), requires_grad)

def empty(*shape, requires_grad: bool = False) -> Tensor:
    return tensor(np.empty(shape, dtype=np.float32), requires_grad)


# ---- Graph management ----

def get_graph() -> FlatGraph:
    return _get_graph()

def clear_graph():
    _get_graph().clear()

def zero_grads():
    _get_graph().zero_grads()


# ---- Export for drop-in replacement ----

__all__ = [
    'Tensor',
    'FlatGraph',
    'OpCode',
    'tensor',
    'zeros',
    'ones', 
    'randn',
    'empty',
    'no_grad',
    'silu',
    'gelu',
    '_swiglu',
    'cross_entropy',
    'get_graph',
    'clear_graph',
    'zero_grads',
]