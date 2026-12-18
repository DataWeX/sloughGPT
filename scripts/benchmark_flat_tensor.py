#!/usr/bin/env python3
"""
Benchmark: Current Tensor vs FlatTensor autograd.

Measures the hot path: forward + backward on transformer-like graph.
"""

from __future__ import annotations

import gc
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

# Add repo root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Current implementation
from domain.training._internal.slonet import (
    Tensor as CurrentTensor,
    _swiglu,
    _matmul,
    no_grad as current_no_grad,
)

# Flat implementation
sys.path.insert(0, str(ROOT / "domain" / "training" / "_internal"))
from tensor_flat import (
    FlatTensor,
    get_graph,
    tensor as flat_tensor,
    flat_add,
    flat_mul,
    flat_matmul,
    flat_silu,
    flat_gelu,
    flat_swiglu,
    no_grad as flat_no_grad,
)


def benchmark_current(batch_size=32, seq_len=128, embed=512, steps=100):
    """Benchmark current Tensor implementation."""
    print(f"\n=== Current Tensor (slonet.py) ===")
    print(f"Batch: {batch_size}, Seq: {seq_len}, Embed: {embed}, Steps: {steps}")
    
    # Warmup
    for _ in range(10):
        x = CurrentTensor(np.random.randn(batch_size, seq_len, embed).astype(np.float32), requires_grad=True)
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
    
    gc.collect()
    gc.disable()
    
    tracemalloc.start()
    start_mem = tracemalloc.get_traced_memory()[0]
    
    start = time.perf_counter()
    for step in range(steps):
        x = CurrentTensor(np.random.randn(batch_size, seq_len, embed).astype(np.float32), requires_grad=True)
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
        
        # Clear grads manually (trainer does this)
        for t in [x, w1, w2, w3, h1, h2, gate, out, loss]:
            t.grad = None
            t._children = ()
            t._backward_fn = None
    
    end = time.perf_counter()
    peak_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    
    gc.enable()
    gc.collect()
    
    elapsed = end - start
    print(f"  Total time: {elapsed:.3f}s")
    print(f"  Per step: {elapsed/steps*1000:.2f}ms")
    print(f"  Peak memory: {peak_mem/1024/1024:.1f}MB")
    print(f"  Steps/sec: {steps/elapsed:.1f}")
    
    return elapsed, peak_mem


def benchmark_flat(batch_size=32, seq_len=128, embed=512, steps=100):
    """Benchmark flat tensor graph."""
    print(f"\n=== FlatTensor (tensor_flat.py) ===")
    print(f"Batch: {batch_size}, Seq: {seq_len}, Embed: {embed}, Steps: {steps}")
    
    g = get_graph()
    g.clear()
    
    # Warmup
    for _ in range(10):
        x = flat_tensor(np.random.randn(batch_size, seq_len, embed).astype(np.float32), requires_grad=True)
        w1 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = flat_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        
        h1 = flat_matmul(x, w1)
        h2 = flat_matmul(x, w2)
        gate = flat_swiglu(h1, h2)
        out = flat_matmul(gate, w3)
        loss = FlatTensor(g.new_tensor(out.data.sum(), requires_grad=True), g)
        # Hack: record sum op
        g.record_op(loss.handle, 8, (out.handle,), None)  # SUM
        loss.backward()
        g.zero_grads()
    
    g.clear()
    gc.collect()
    gc.disable()
    
    tracemalloc.start()
    start_mem = tracemalloc.get_traced_memory()[0]
    
    start = time.perf_counter()
    for step in range(steps):
        x = flat_tensor(np.random.randn(batch_size, seq_len, embed).astype(np.float32), requires_grad=True)
        w1 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w2 = flat_tensor(np.random.randn(embed, embed * 4).astype(np.float32), requires_grad=True)
        w3 = flat_tensor(np.random.randn(embed * 4, embed).astype(np.float32), requires_grad=True)
        
        h1 = flat_matmul(x, w1)
        h2 = flat_matmul(x, w2)
        gate = flat_swiglu(h1, h2)
        out = flat_matmul(gate, w3)
        loss_h = g.new_tensor(out.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (out.handle,), None)  # SUM
        loss = FlatTensor(loss_h, g)
        loss.backward()
        g.zero_grads()
    
    end = time.perf_counter()
    peak_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    
    gc.enable()
    gc.collect()
    
    elapsed = end - start
    print(f"  Total time: {elapsed:.3f}s")
    print(f"  Per step: {elapsed/steps*1000:.2f}ms")
    print(f"  Peak memory: {peak_mem/1024/1024:.1f}MB")
    print(f"  Steps/sec: {steps/elapsed:.1f}")
    
    return elapsed, peak_mem


def benchmark_gc_pressure(steps=100):
    """Test GC behavior under sustained graph growth."""
    print(f"\n=== GC Pressure Test ({steps} steps, no zero_grad) ===")
    
    # Current: let graph grow
    gc.collect()
    gc.enable()
    
    print("  Current Tensor (graph accumulates)...")
    start = time.perf_counter()
    tensors = []
    for step in range(steps):
        x = CurrentTensor(np.random.randn(32, 64, 256).astype(np.float32), requires_grad=True)
        w = CurrentTensor(np.random.randn(256, 1024).astype(np.float32), requires_grad=True)
        y = x @ w
        loss = y.sum()
        loss.backward()
        tensors.append(loss)  # Keep reference = graph grows
    current_time = time.perf_counter() - start
    print(f"    Time: {current_time:.3f}s")
    
    # Clear
    tensors.clear()
    gc.collect()
    
    # Flat: graph accumulates handles
    print("  FlatTensor (graph accumulates)...")
    g = get_graph()
    g.clear()
    
    start = time.perf_counter()
    for step in range(steps):
        x = flat_tensor(np.random.randn(32, 64, 256).astype(np.float32), requires_grad=True)
        w = flat_tensor(np.random.randn(256, 1024).astype(np.float32), requires_grad=True)
        y = flat_matmul(x, w)
        loss_h = g.new_tensor(y.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (y.handle,), None)
        loss = FlatTensor(loss_h, g)
        loss.backward()
        # Don't zero_grads - let graph grow
    flat_time = time.perf_counter() - start
    print(f"    Time: {flat_time:.3f}s")
    print(f"    Handles created: {g.next_handle}")
    g.clear()
    gc.collect()
    
    print(f"  Speedup: {current_time/flat_time:.2f}x")


def benchmark_memory_scaling():
    """Test memory scaling with graph depth."""
    print(f"\n=== Memory Scaling (graph depth) ===")
    
    for depth in [10, 50, 100, 200]:
        print(f"\n  Depth: {depth}")
        
        # Current
        gc.collect()
        x = CurrentTensor(np.random.randn(16, 64, 256).astype(np.float32), requires_grad=True)
        tensors = [x]
        for i in range(depth):
            w = CurrentTensor(np.random.randn(256, 256).astype(np.float32), requires_grad=True)
            x = x @ w
            tensors.append(x)
        loss = x.sum()
        loss.backward()
        
        import psutil
        process = psutil.Process()
        current_mem = process.memory_info().rss / 1024 / 1024
        
        # Flat
        g = get_graph()
        g.clear()
        x = flat_tensor(np.random.randn(16, 64, 256).astype(np.float32), requires_grad=True)
        for i in range(depth):
            w = flat_tensor(np.random.randn(256, 256).astype(np.float32), requires_grad=True)
            x = flat_matmul(x, w)
        loss_h = g.new_tensor(x.data.sum(), requires_grad=True)
        g.record_op(loss_h, 8, (x.handle,), None)
        loss = FlatTensor(loss_h, g)
        loss.backward()
        
        flat_mem = process.memory_info().rss / 1024 / 1024
        
        print(f"    Current: {current_mem:.1f}MB")
        print(f"    Flat: {flat_mem:.1f}MB")
        print(f"    Savings: {(current_mem - flat_mem)/current_mem*100:.1f}%")


if __name__ == "__main__":
    print("=" * 60)
    print("AUTOGRAD BENCHMARK: Current Tensor vs FlatTensor")
    print("=" * 60)
    
    # Main benchmark
    steps = 20
    embed = 256
    batch = 16
    seq = 64
    
    try:
        current_time, current_mem = benchmark_current(batch, seq, embed, steps)
        flat_time, flat_mem = benchmark_flat(batch, seq, embed, steps)
        
        print(f"\n=== SUMMARY ===")
        print(f"  Speedup: {current_time/flat_time:.2f}x")
        print(f"  Memory reduction: {(current_mem - flat_mem)/current_mem*100:.1f}%")
        print(f"  Current: {current_time/steps*1000:.2f}ms/step, {current_mem/1024/1024:.1f}MB")
        print(f"  Flat:    {flat_time/steps*1000:.2f}ms/step, {flat_mem/1024/1024:.1f}MB")
        
    except Exception as e:
        print(f"Benchmark error: {e}")
        import traceback
        traceback.print_exc()
    
    # GC pressure test
    try:
        benchmark_gc_pressure(200)
    except Exception as e:
        print(f"GC pressure test error: {e}")
    
    # Memory scaling
    try:
        benchmark_memory_scaling()
    except Exception as e:
        print(f"Memory scaling test error: {e}")


# To run:
# python scripts/benchmark_flat_tensor.py