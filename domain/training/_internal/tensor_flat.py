"""
Flat tensor graph — no Python objects in the autograd hot path.
All tensors are integer handles into flat NumPy arrays.
"""

from __future__ import annotations

import numpy as np
import threading
from dataclasses import dataclass
from typing import Any, Callable
from enum import IntEnum


class OpCode(IntEnum):
    """Backward operations — no closures, just opcodes + indices."""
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
class FlatTensorGraph:
    """
    All tensor state in flat NumPy arrays. Tensors are integer handles (indices).
    
    No Python objects, no closures, no reference cycles.
    """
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
    
    def record_op(self, out_h: int, op: OpCode, children: tuple[int, ...], aux: Any = None):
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
            self._backward_op(op, h, children, aux, grad)
        
        if not retain_graph:
            # Free intermediate data (keep leaf gradients)
            for h in topo:
                if self.ops[h] is not None:  # not a leaf
                    self.data[h] = None
                    self.shapes[h] = ()
                    self.ops[h] = None
    
    def _backward_op(self, op: OpCode, out_h: int, children: tuple[int, ...], aux: Any, grad: np.ndarray):
        if op == OpCode.ADD:
            a, b = children
            self._accumulate_grad(a, _broadcast_back(grad, self.shapes[a]))
            self._accumulate_grad(b, _broadcast_back(grad, self.shapes[b]))
        elif op == OpCode.MUL:
            a, b = children
            self._accumulate_grad(a, _broadcast_back(grad * self.data[b], self.shapes[a]))
            self._accumulate_grad(b, _broadcast_back(grad * self.data[a], self.shapes[b]))
        elif op == OpCode.MATMUL:
            a, b = children
            self._matmul_backward(a, b, grad)
        elif op == OpCode.SILU:
            a = children[0]
            x = self.data[a]
            sig = 1.0 / (1.0 + np.exp(-x))
            self._accumulate_grad(a, grad * sig * (1.0 + x * (1.0 - sig)))
        elif op == OpCode.GELU:
            a = children[0]
            x = self.data[a]
            cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
            self._accumulate_grad(a, grad * cdf)
        elif op == OpCode.SWIGLU:
            a, b = children
            self._accumulate_grad(a, grad * self._swiglu_grad(self.data[a]))
            self._accumulate_grad(b, grad * self._sigmoid(self.data[a]))
        elif op == OpCode.SUM:
            a = children[0]
            self._accumulate_grad(a, np.ones_like(self.data[a]) * grad)
    
    def _matmul_backward(self, a: int, b: int, grad: np.ndarray):
        a_data = self.data[a]
        b_data = self.data[b]
        a_req = self.requires_grad[a]
        b_req = self.requires_grad[b]
        
        if a_req or self.grads[a] is not None:
            if b_data.ndim >= 2:
                ga = grad @ b_data.swapaxes(-2, -1)
            else:
                ga = grad * b_data
            self._accumulate_grad(a, ga.reshape(self.shapes[a]))
        if b_req or self.grads[b] is not None:
            if a_data.ndim >= 2:
                gb = a_data.swapaxes(-2, -1) @ grad
            else:
                gb = a_data * grad
            self._accumulate_grad(b, gb.reshape(self.shapes[b]))
    
    def _accumulate_grad(self, h: int, g: np.ndarray):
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


class FlatTensor:
    __slots__ = ('handle', '_graph')
    
    def __init__(self, handle: int, graph: FlatTensorGraph = None):
        self.handle = handle
        self._graph = graph or get_graph()
    
    @property
    def data(self) -> np.ndarray:
        return self._graph.data[self.handle]
    
    @property
    def grad(self) -> np.ndarray | None:
        return self._graph.grads[self.handle]
    
    @property
    def shape(self) -> tuple:
        return self._graph.shapes[self.handle]
    
    @property
    def requires_grad(self) -> bool:
        return self._graph.requires_grad[self.handle]
    
    def backward(self):
        self._graph.backward(self.handle)
    
    def __add__(self, other):
        return flat_add(self, other)
    def __mul__(self, other):
        return flat_mul(self, other)
    def __matmul__(self, other):
        return flat_matmul(self, other)
    
    def __repr__(self):
        return f"FlatTensor({self.handle}, shape={self.shape})"


def _new_output(a: FlatTensor, b: FlatTensor | None, op: OpCode, compute_fn: Callable, children: tuple, aux=None) -> FlatTensor:
    g = a._graph
    out_data = compute_fn(a.data, b.data if b else None)
    out_h = g.new_tensor(out_data, requires_grad=a.requires_grad or (b.requires_grad if b else False))
    g.record_op(out_h, op, (a.handle, b.handle) if b else (a.handle,), aux)
    return FlatTensor(out_h, g)


def flat_add(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    from domain.training._internal.slonet import _accel_op
    return _new_output(a, b, OpCode.ADD, lambda x, y: _accel_op("add", x, y, lambda u, v: u + v), (a.handle, b.handle))

def flat_mul(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    from domain.training._internal.slonet import _accel_op
    return _new_output(a, b, OpCode.MUL, lambda x, y: _accel_op("mul", x, y, lambda u, v: u * v), (a.handle, b.handle))

def flat_matmul(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    return _new_output(a, b, OpCode.MATMUL, lambda x, y: _matmul_flat(x, y), (a.handle, b.handle))

def _matmul_flat(a_data, b_data):
    from domain.slolib._internal.gpu import count_dispatch
    from domain.training._internal.slonet import _get_accelerator
    out_elems = a_data.shape[-2] * b_data.shape[-1] if a_data.ndim >= 2 else 1
    _use_acc = out_elems >= 16384
    if _use_acc:
        acc = _get_accelerator()
        _use_acc = acc is not None and acc.name != "cpu"
    if _use_acc:
        try:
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

def flat_silu(a: FlatTensor) -> FlatTensor:
    return _new_output(a, None, OpCode.SILU, lambda x, _: x * (1.0 / (1.0 + np.exp(-x))), (a.handle,))

def flat_gelu(a: FlatTensor) -> FlatTensor:
    return _new_output(a, None, OpCode.GELU, lambda x, _: 0.5 * x * (1.0 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3))), (a.handle,))

def flat_swiglu(a: FlatTensor, b: FlatTensor) -> FlatTensor:
    from domain.training._internal.slonet import _swiglu as _orig_swiglu
    return _new_output(a, b, OpCode.SWIGLU, lambda x, y: _orig_swiglu(x, y), (a.handle, b.handle))

def no_grad():
    pass

def tensor(arr: np.ndarray, requires_grad: bool = False) -> FlatTensor:
    return FlatTensor(get_graph().new_tensor(arr, requires_grad))