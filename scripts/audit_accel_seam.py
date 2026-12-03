"""Seam audit: what crosses CPU<->accelerator in one SloNet fwd+bwd, per call site.

Counts bytes at the ACCELERATOR BOUNDARY (a transparent proxy around the
backend), so an op that never reaches the device reports zero by construction.
The production counters cannot be used for this: `h2d_bytes`/`d2h_bytes` are
only incremented inside the CUDA backend's `matmul`, so on the pre-policy code
they silently miss the elementwise traffic this audit exists to measure.

Call-site label = the last SloLinear entered. Ops that run just outside a linear
(residual adds, gradient accumulation) inherit that block's last linear.

Usage (repo or worktree root):

    ./scripts/python scripts/audit_accel_seam.py
"""

import time
from collections import defaultdict

import numpy as np

import domain.training._internal.slonet as sl
from domain.training._internal.slonet import SloLinear, SloTransformer, Tensor

STATS = defaultdict(lambda: {"calls": 0, "h2d": 0, "d2h": 0, "time": 0.0})
_ctx = {"name": "?", "op": "?"}


class _ProxyAcc:
    """Transparent accelerator proxy: counts what actually moves across PCIe."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def _site(self):
        return STATS[f"{_ctx['op']}@{_ctx['name']}"]

    def to_device(self, a):
        if isinstance(a, np.ndarray):
            self._site()["h2d"] += a.nbytes
        return self.inner.to_device(a)

    def from_device(self, r):
        # `r` is a device array on the way back, so count by nbytes: an
        # isinstance(np.ndarray) check here silently misses elementwise d2h.
        n = getattr(r, "nbytes", 0)
        if n:
            self._site()["d2h"] += n
        return self.inner.from_device(r)

    def matmul(self, a, b):
        site = self._site()
        for x in (a, b):
            if isinstance(x, np.ndarray):
                site["h2d"] += x.nbytes
        out = self.inner.matmul(a, b)
        if isinstance(out, np.ndarray):
            site["d2h"] += out.nbytes
        return out


def install():
    orig_matmul = sl._matmul
    orig_accel = sl._accel_op

    def matmul(a, b):
        prev = _ctx["op"]
        _ctx["op"] = "matmul"
        st = STATS[f"matmul@{_ctx['name']}"]
        st["calls"] += 1
        t0 = time.perf_counter()
        try:
            return orig_matmul(a, b)
        finally:
            st["time"] += time.perf_counter() - t0
            _ctx["op"] = prev

    def accel_op(op_name, *args, **kwargs):
        prev = _ctx["op"]
        _ctx["op"] = op_name
        st = STATS[f"{op_name}@{_ctx['name']}"]
        st["calls"] += 1
        t0 = time.perf_counter()
        try:
            return orig_accel(op_name, *args, **kwargs)
        finally:
            st["time"] += time.perf_counter() - t0
            _ctx["op"] = prev

    sl._matmul = matmul
    sl._accel_op = accel_op

    real_get = sl._get_accelerator
    proxy = {}

    def get_accelerator():
        acc = real_get()
        if acc is None or getattr(acc, "name", "cpu") == "cpu":
            return acc
        if proxy.get("acc") is None or proxy["acc"].inner is not acc:
            proxy["acc"] = _ProxyAcc(acc)
        return proxy["acc"]

    sl._get_accelerator = get_accelerator
    # The seam calls `_get_accelerator` directly, but the backend is also reached
    # through module-level references in a few paths; the proxy is installed on
    # the lookup function, which all seam call sites go through.


def name_linears(net):
    """Label every SloLinear.forward so ops are attributed to a layer."""
    seen = set()
    stack = [net]
    while stack:
        m = stack.pop()
        if id(m) in seen:
            continue
        seen.add(id(m))
        if isinstance(m, SloLinear):
            orig = m.forward

            def wrapped(x, _o=orig, _n=m.name):
                _ctx["name"] = _n
                return _o(x)

            m.forward = wrapped
        for value in vars(m).values():
            if isinstance(value, (list, tuple)):
                stack.extend(v for v in value if hasattr(v, "forward"))
            elif hasattr(value, "forward"):
                stack.append(value)


def timed(fn, n=20):
    fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    block = 512
    net = SloTransformer(vocab_size=1024, n_embed=256, n_layer=4, n_head=8, block_size=block)
    net.max_seq_len = block
    name_linears(net)
    install()

    ids = np.random.default_rng(0).integers(0, 1024, (1, block)).astype(np.int64)

    def step():
        _ctx["name"] = "?"
        logits, _ = net.forward(Tensor(ids, requires_grad=False))
        _ctx["name"] = "loss.backward"
        logits.backward()

    step()  # warmup: BLAS threads + CUDA context
    STATS.clear()
    step()

    rows = sorted(STATS.items(), key=lambda kv: kv[1]["h2d"] + kv[1]["d2h"], reverse=True)
    th = sum(v["h2d"] for _, v in rows)
    td = sum(v["d2h"] for _, v in rows)
    tt = sum(v["time"] for _, v in rows)

    print(
        f"one fwd+bwd | block={block} n_embed=256 layers=4 heads=8 | "
        f"{th / 1e6:.1f} MB h2d, {td / 1e6:.1f} MB d2h, {tt * 1e3:.0f} ms in seam calls\n"
    )

    print(f"{'call site':34s} {'calls':>6s} {'h2d MB':>8s} {'d2h MB':>8s} {'ms':>7s}")
    for key, v in rows[:14]:
        print(
            f"{key:34s} {v['calls']:6d} {v['h2d'] / 1e6:8.2f} {v['d2h'] / 1e6:8.2f} "
            f"{v['time'] * 1e3:7.2f}"
        )
    rest = rows[14:]
    if rest:
        print(
            f"{'... ' + str(len(rest)) + ' more sites':34s} "
            f"{sum(v['calls'] for _, v in rest):6d} "
            f"{sum(v['h2d'] for _, v in rest) / 1e6:8.2f} "
            f"{sum(v['d2h'] for _, v in rest) / 1e6:8.2f} "
            f"{sum(v['time'] for _, v in rest) * 1e3:7.2f}"
        )

    by_op = defaultdict(lambda: {"calls": 0, "h2d": 0, "d2h": 0, "time": 0.0})
    for key, v in rows:
        g = by_op[key.split("@")[0]]
        for f in ("calls", "h2d", "d2h", "time"):
            g[f] += v[f]
    print(f"\n{'op':10s} {'calls':>6s} {'h2d MB':>8s} {'d2h MB':>8s} {'ms':>7s} {'% seam':>7s}")
    for op, v in sorted(by_op.items(), key=lambda kv: kv[1]["time"], reverse=True):
        print(
            f"{op:10s} {v['calls']:6d} {v['h2d'] / 1e6:8.2f} {v['d2h'] / 1e6:8.2f} "
            f"{v['time'] * 1e3:7.2f} {100 * v['time'] / tt if tt else 0:6.0f}%"
        )

    # Unwrap the audit proxy: this section measures the backend itself, and
    # must not add to the call-site stats above.
    acc = sl._get_accelerator()
    acc = getattr(acc, "inner", acc)
    rng = np.random.default_rng(1)
    print(
        f"\ncpu vs accelerator+xfer, same shapes (median of 20), backend={acc.name if acc else None}:"
    )

    def report(label, cpu_ms, acc_ms):
        print(
            f"  {label:32s} cpu {cpu_ms:7.2f} ms   accel {acc_ms:7.2f} ms   {cpu_ms / acc_ms:5.2f}x"
        )

    for label, a_shape, b_shape in [
        ("matmul 512x256 @ 256x256", (512, 256), (256, 256)),
        ("matmul 512x1024 @ 1024x256", (512, 1024), (1024, 256)),
        ("matmul logits 512x256 @ 256x1024", (512, 256), (256, 1024)),
        ("matmul attn QK 8x512x64 @ 8x64x512", (8, 512, 64), (8, 64, 512)),
    ]:
        a = rng.standard_normal(a_shape, dtype=np.float32)
        b = rng.standard_normal(b_shape, dtype=np.float32)
        cpu = timed(lambda: np.matmul(a, b))
        acc_ms = timed(lambda: acc.matmul(a, b)) if acc is not None else float("nan")
        report(label, cpu, acc_ms)

    for label, shape, op in [
        ("add 0.5 MB", (512, 256), "add"),
        ("add 2 MB", (512, 1024), "add"),
        ("add 8.4 MB", (512, 1024, 4), "add"),
        ("mul 8.4 MB", (512, 1024, 4), "mul"),
        ("add 33.6 MB", (512, 4096, 4), "add"),
        ("add 134 MB", (512, 16384, 4), "add"),
    ]:
        a = rng.standard_normal(shape, dtype=np.float32)
        b = rng.standard_normal(shape, dtype=np.float32)
        np_fn = (lambda: a + b) if op == "add" else (lambda: a * b)
        acc_fn = lambda: acc.from_device(getattr(acc, op)(acc.to_device(a), acc.to_device(b)))
        cpu = timed(np_fn)
        acc_ms = timed(acc_fn) if acc is not None else float("nan")
        report(f"{op} {label.split(' ', 1)[1]}", cpu, acc_ms)


if __name__ == "__main__":
    main()
