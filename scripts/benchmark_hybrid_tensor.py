#!/usr/bin/env python3
"""
Benchmark: Current Tensor vs FlatTensor vs HybridTensor.
"""

from __future__ import annotations

import gc
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Current
from domain.training._internal.slonet import (
    Tensor as CurrentTensor,
    _swiglu,
    _matmul,
    no_grad as current_no_grad,
)

# Flat
from domain.training._internal.tensor_flat import (
    FlatTensor,
    get_graph as get_flat_graph,
    tensor as flat_tensor,
    flat_add,
    flat_mul,
    flat_matmul,
    flat_silu,
    flat_gelu,
    flat_swiglu,
)

# Hybrid
from domain.training._internal.tensor_hybrid import (
    Tensor as HybridTensor,
    get_graph as get_hybrid_graph,
    tensor as hybrid_tensor,
    silu as hybrid_silu,
    gelu as hybrid_gelu,
    _swiglu as hybrid_swiglu,
    cross_entropy as hybrid_cross_entropy,
    clear_graph as hybrid_clear,
)


def bench_current(steps=50, batch=16, seq=64, embed=256):
    print(f"\n=== Current Tensor (slonet.py) ===")
    # Warmup
    for _ in range(5):
        x = CurrentTensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w = CurrentTensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        y = x @ w
        loss = y.sum()
        loss.backward()
    
    gc.collect()
    gc.disable()
    tracemalloc.start()
    
    start = time.perf_counter()
    for _ in range(steps):
        x = CurrentTensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w1 = CurrentTensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = CurrentTensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = CurrentTensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        
        h1 = x @ w1
        h2 = x @ w2
        gate = _swiglu(h1.data, h2.data)
        gate = CurrentTensor(gate, requires_grad=True, _children=(h1, h2))
        out = gate @ w3
        loss = out.sum()
        loss.backward()
        
        for t in [x, w1, w2, w3, h1, h2, gate, out, loss]:
            t.grad = None
            t._children = ()
            t._backward_fn = None
    
    end = time.perf_counter()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    gc.enable()
    gc.collect()
    
    print(f"  Time: {end-start:.3f}s, {(end-start)/steps*1000:.2f}ms/step, {peak/1024/1024:.1f}MB")
    return end - start, peak


def bench_flat(steps=50, batch=16, seq=64, embed=256):
    print(f"\n=== FlatTensor (tensor_flat.py) ===")
    g = get_flat_graph()
    g.clear()
    
    for _ in range(5):
        x = flat_tensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w1 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = flat_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        h1 = flat_matmul(x, w1)
        h2 = flat_matmul(x, w2)
        gate = flat_swiglu(h1, h2)
        out = flat_matmul(gate, w3)
        loss_h = g.new_tensor(out.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (out.handle,), None)
        FlatTensor(loss_h, g).backward()
        g.zero_grads()
    
    g.clear()
    gc.collect()
    gc.disable()
    tracemalloc.start()
    
    start = time.perf_counter()
    for _ in range(steps):
        x = flat_tensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w1 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = flat_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        h1 = flat_matmul(x, w1)
        h2 = flat_matmul(x, w2)
        gate = flat_swiglu(h1, h2)
        out = flat_matmul(gate, w3)
        loss_h = g.new_tensor(out.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (out.handle,), None)
        FlatTensor(loss_h, g).backward()
        g.zero_grads()
    
    end = time.perf_counter()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    gc.enable()
    gc.collect()
    
    print(f"  Time: {end-start:.3f}s, {(end-start)/steps*1000:.2f}ms/step, {peak/1024/1024:.1f}MB")
    return end - start, peak


def bench_hybrid(steps=50, batch=16, seq=64, embed=256):
    print(f"\n=== HybridTensor (tensor_hybrid.py) ===")
    hybrid_clear()
    
    for _ in range(5):
        x = hybrid_tensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w1 = hybrid_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = hybrid_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = hybrid_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        h1 = x @ w1
        h2 = x @ w2
        gate = hybrid_swiglu(h1, h2)
        out = gate @ w3
        loss = out.sum()
        loss.backward()
        hybrid_clear()
    
    hybrid_clear()
    gc.collect()
    gc.disable()
    tracemalloc.start()
    
    start = time.perf_counter()
    for _ in range(steps):
        x = hybrid_tensor(np.random.randn(batch, seq, embed).astype(np.float32), requires_grad=True)
        w1 = hybrid_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = hybrid_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = hybrid_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        h1 = x @ w1
        h2 = x @ w2
        gate = hybrid_swiglu(h1, h2)
        out = gate @ w3
        loss = out.sum()
        loss.backward()
        hybrid_clear()
    
    end = time.perf_counter()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    gc.enable()
    gc.collect()
    
    print(f"  Time: {end-start:.3f}s, {(end-start)/steps*1000:.2f}ms/step, {peak/1024/1024:.1f}MB")
    return end - start, peak


def bench_gc_pressure(steps=200):
    print(f"\n=== GC Pressure Test ({steps} steps, no zero_grad) ===")
    
    # Current
    gc.collect()
    gc.enable()
    print("  Current Tensor...")
    start = time.perf_counter()
    tensors = []
    for _ in range(steps):
        x = CurrentTensor(np.random.randn(32, 64, 256).astype(np.float32), requires_grad=True)
        w = CurrentTensor(np.random.randn(256, 1024).astype(np.float32), requires_grad=True)
        y = x @ w
        loss = y.sum()
        loss.backward()
        tensors.append(loss)
    current_time = time.perf_counter() - start
    print(f"    Time: {current_time:.3f}s")
    tensors.clear()
    gc.collect()
    
    # Flat
    g = get_flat_graph()
    g.clear()
    print("  FlatTensor...")
    start = time.perf_counter()
    for _ in range(steps):
        x = flat_tensor(np.random.randn(32, 64, 256).astype(np.float32), requires_grad=True)
        w = flat_tensor(np.random.randn(256, 1024).astype(np.float32), requires_grad=True)
        y = flat_matmul(x, w)
        loss_h = g.new_tensor(y.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (y.handle,), None)
        FlatTensor(loss_h, g).backward()
    flat_time = time.perf_counter() - start
    print(f"    Time: {flat_time:.3f}s, Handles: {g.next_handle}")
    g.clear()
    gc.collect()
    
    # Hybrid
    hybrid_clear()
    print("  HybridTensor...")
    start = time.perf_counter()
    for _ in range(steps):
        x = hybrid_tensor(np.random.randn(32, 64, 256).astype(np.float32), requires_grad=True)
        w = hybrid_tensor(np.random.randn(256, 1024).astype(np.float32), requires_grad=True)
        y = x @ w
        loss = y.sum()
        loss.backward()
    hybrid_time = time.perf_counter() - start
    print(f"    Time: {hybrid_time:.3f}s")
    hybrid_clear()
    gc.collect()
    
    print(f"  Speedups: Flat={current_time/flat_time:.2f}x, Hybrid={current_time/hybrid_time:.2f}x")


if __name__ == "__main__":
    print("=" * 60)
    print("AUTOGRAD BENCHMARK: Current vs Flat vs Hybrid")
    print("=" * 60)
    
    try:
        c_time, c_mem = bench_current()
        f_time, f_mem = bench_flat()
        h_time, h_mem = bench_hybrid()
        
        print(f"\n=== SUMMARY ===")
        print(f"  Current: {c_time:.3f}s ({c_mem/1024/1024:.1f}MB)")
        print(f"  Flat:    {f_time:.3f}s ({f_mem/1024/1024:.1f}MB)  speedup={c_time/f_time:.2f}x")
        print(f"  Hybrid:  {h_time:.3f}s ({h_mem/1024/1024:.1f}MB)  speedup={c_time/h_time:.2f}x")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        bench_gc_pressure(100)
    except Exception as e:
        print(f"GC pressure error: {e}")
        import traceback
        traceback.print_exc()