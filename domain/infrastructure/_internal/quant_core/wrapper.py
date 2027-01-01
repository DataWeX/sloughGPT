"""
ctypes wrapper for the AVX2-accelerated int8 and int4 GEMM libraries.

Functions
---------
matmul_int8_c(A, B) → ndarray
    C[i,j] = Σₖ A[i,k] · B[j,k]  using AVX2 if available, else numpy.

matmul_int4_c(A, B_packed) → ndarray
    C[i,j] = Σₖ A[i,k] · unpack_int4(B_packed[j,k])  using AVX2 if available,
    else numpy (via unpack→int8→matmul).

_build_all() → bool
    Try to compile all C libraries. Returns True if at least one succeeded.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import time

import numpy as np

logger = logging.getLogger("slo.quant_core")

# ── Paths ──────────────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))

# Platform-specific shared library extension
if sys.platform == "darwin":
    _EXT = ".dylib"
elif sys.platform == "win32":
    _EXT = ".dll"
else:
    _EXT = ".so"

_SRCS = {
    "matmul_int8": os.path.join(_HERE, "matmul_int8.c"),
    "matmul_int4": os.path.join(_HERE, "matmul_int4.c"),
}
_DYLIBS = {name: os.path.join(_HERE, f"{name}{_EXT}") for name in _SRCS}


# ── Build ──────────────────────────────────────────────────────────

_CPU_FEATURES_CACHE: set[str] | None = None


def _cpu_features() -> set[str]:
    """CPU feature set of the BUILD machine (== run machine: these libs are
    compiled locally on demand). Cached; empty set where unreadable."""
    global _CPU_FEATURES_CACHE
    if _CPU_FEATURES_CACHE is None:
        feats: set[str] = set()
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("flags") or line.startswith("Features"):
                        feats |= set(line.split(":", 1)[1].split())
        except OSError:
            pass
        _CPU_FEATURES_CACHE = feats
    return _CPU_FEATURES_CACHE


def _target_flags() -> list[str]:
    """gcc flags for THIS cpu.

    AVX-512 codegen is only enabled when the CPU actually has AVX-512F+BW+VNNI.
    The C kernels are CPUID-gated at runtime, but passing -mavx512f also lets
    gcc emit scalar EVEX (e.g. vrndscales) OUTSIDE any guard — instant SIGILL
    on non-AVX-512 CPUs (i5-9300H repro). Build ISA must match run ISA.
    """
    feats = _cpu_features()
    flags: list[str] = []
    if "avx2" in feats:
        # -fno-tree-vectorize is part of the decode-lane GEMV config: keeps
        # gcc from auto-vectorizing outside the explicitly-gated intrinsics
        # (matmul_int8.c build note); stamp machinery recompiles on change.
        flags.append("-mavx2")
        flags.append("-fno-tree-vectorize")
    if {"avx512f", "avx512bw", "avx512vnni"} <= feats:
        flags += ["-mavx512f", "-mavx512bw", "-mavx512vnni", "-fno-tree-vectorize"]
    return flags


def _stamp_path(name: str) -> str:
    return _DYLIBS[name] + ".buildflags"


def _stamp_matches(name: str) -> bool:
    """True when the lib was built with exactly the current target flags."""
    try:
        with open(_stamp_path(name)) as f:
            return f.read().strip() == " ".join(_target_flags())
    except OSError:
        return False


def _write_stamp(name: str) -> None:
    try:
        with open(_stamp_path(name), "w") as f:
            f.write(" ".join(_target_flags()))
    except OSError:
        pass


def _compiler_candidates() -> list[list[str]]:
    """Compile-command prefixes to try, in order: gcc, then zig cc / cc / clang.

    gcc is the documented toolchain and stays first so existing builds are
    unchanged. On gcc-less hosts, zig cc (from the ziglang package or a ``zig``
    on PATH) can produce the same AVX2-gated kernel, then cc/clang. Returns []
    when none exist so the caller falls back to numpy.
    """
    import shutil

    candidates: list[list[str]] = []
    if shutil.which("gcc"):
        candidates.append(["gcc"])
    zig = None
    try:
        import ziglang  # noqa: F401

        zig = os.path.join(os.path.dirname(ziglang.__file__), "zig")
    except Exception:
        zig = None
    if zig and os.path.exists(zig):
        candidates.append([zig, "cc"])
    elif shutil.which("zig"):
        candidates.append(["zig", "cc"])
    for name in ("cc", "clang"):
        if shutil.which(name):
            candidates.append([name])
    seen, out = set(), []
    for c in candidates:
        key = tuple(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _build_one(name: str) -> bool:
    """Compile a single C extension, trying gcc then zig cc / cc / clang.

    Flags come from ``_target_flags()`` (this machine's CPUID): AVX-512
    BW + VNNI only when the CPU has them, plain AVX2 otherwise, baseline
    as last resort. The C kernels additionally CPUID-gate their AVX-512
    paths at runtime; the flag gating exists because gcc emits scalar EVEX
    outside those guards when -mavx512f is passed (SIGILL on older CPUs).

    Returns:
        True if the library was compiled successfully.
    """
    src = _SRCS[name]
    dylib = _DYLIBS[name]
    try:
        if not os.path.exists(src):
            logger.warning("quant_core: source not found: %s", src, extra={"tag": "INFRA"})
            return False

        flags = _target_flags()

        def _run(cc_cmd, extra_flags):
            return subprocess.run(
                [*cc_cmd, "-O3", *extra_flags, "-shared", "-fPIC", "-pthread", "-o", dylib, src],
                capture_output=True,
                text=True,
                timeout=60,
            )

        last_err = ""
        for cc_cmd in _compiler_candidates():
            result = _run(cc_cmd, flags)
            if result.returncode != 0 and flags:
                result = _run(cc_cmd, [])
            if result.returncode == 0:
                _write_stamp(name)
                logger.info(
                    "quant_core: compiled %s [%s] via %s",
                    dylib,
                    " ".join(flags) or "baseline",
                    " ".join(cc_cmd),
                    extra={"tag": "INFRA"},
                )
                return True
            last_err = result.stderr
        logger.warning(
            "quant_core: no usable C compiler (gcc/zig cc/cc/clang) — using numpy fallback; "
            "last error: %s",
            last_err,
            extra={"tag": "INFRA"},
        )
        return False
    except Exception as exc:
        logger.warning(
            "quant_core: %s build error (%s) — using numpy fallback",
            name,
            exc,
            extra={"tag": "INFRA"},
        )
        return False


def _build_all(force: bool = False) -> bool:
    """Compile all C extensions. Returns True if at least one succeeded.

    A library is (re)built when its shared object is missing or older than the
    C source (stale libs silently mask kernel edits). Pass ``force=True`` to
    always recompile.

    Returns:
        True if at least one library is available after building.
    """
    ok = False
    for name in _SRCS:
        src = _SRCS[name]
        dylib = _DYLIBS[name]
        if force or not os.path.exists(dylib) or not _stamp_matches(name):
            ok = _build_one(name) or ok
            continue
        # Rebuild if the source is newer than the compiled library.
        try:
            if os.path.exists(src) and os.path.getmtime(src) > os.path.getmtime(dylib):
                ok = _build_one(name) or ok
                continue
        except OSError:
            pass
        ok = True
    return ok


# ── Native library loading ─────────────────────────────────────────

_LIB = None
_HAS_SWIGLU = False


def _load_lib():
    """Load the shared libraries, building them first if needed."""
    global _LIB
    if _LIB is not None:
        return True

    # Build both if needed
    _build_all()

    # Load int8 library
    try:
        _LIB = ctypes.CDLL(_DYLIBS["matmul_int8"])
        _LIB.matmul_int8.argtypes = [
            ctypes.c_void_p,  # A
            ctypes.c_void_p,  # B
            ctypes.c_void_p,  # C (output)
            ctypes.c_int,  # M
            ctypes.c_int,  # N
            ctypes.c_int,  # K
        ]
        _LIB.matmul_int8.restype = None
        _LIB.matmul_int8_f32.argtypes = [
            ctypes.c_void_p,  # A (float32)
            ctypes.c_void_p,  # B (int8)
            ctypes.c_void_p,  # B_scale (float)
            ctypes.c_void_p,  # bias (float, nullable)
            ctypes.c_void_p,  # C (float32 output)
            ctypes.c_int,  # M
            ctypes.c_int,  # N
            ctypes.c_int,  # K
            ctypes.c_int,  # b_scale_per_row
        ]
        _LIB.matmul_int8_f32.restype = None
        has_int8 = True
    except Exception as exc:
        logger.warning("quant_core: int8 lib load failed (%s)", exc, extra={"tag": "INFRA"})
        has_int8 = False

    # Expose whether the AVX-512 VNNI kernel is active (compiled + supported).
    global HAS_AVX512
    HAS_AVX512 = False
    try:
        if has_int8 and hasattr(_LIB, "quant_core_has_avx512"):
            _LIB.quant_core_has_avx512.restype = ctypes.c_int
            HAS_AVX512 = bool(_LIB.quant_core_has_avx512())
    except Exception:
        HAS_AVX512 = False

    # Expose per-call kernel selection (smart per-shape dispatch).
    # Guard on ``has_int8``: when the build/load failed ``_LIB`` is still
    # ``None``, and dereferencing it here raises at *import* time — turning
    # an ordinary numpy-fallback situation (missing .c source, no gcc) into
    # a collection error for every importer of this module.
    if has_int8 and _LIB is not None:
        _LIB.matmul_int8_select_kernel = getattr(_LIB, "matmul_int8_select_kernel", None)
        _LIB.matmul_int8_kernel = getattr(_LIB, "matmul_int8_kernel", None)
        if _LIB.matmul_int8_select_kernel is not None:
            _LIB.matmul_int8_select_kernel.argtypes = [ctypes.c_int]
            _LIB.matmul_int8_select_kernel.restype = None
        if _LIB.matmul_int8_kernel is not None:
            _LIB.matmul_int8_kernel.argtypes = []
            _LIB.matmul_int8_kernel.restype = ctypes.c_int

    # Vectorized SwiGLU kernel (present only on freshly built .so files).
    global _HAS_SWIGLU
    _HAS_SWIGLU = False
    try:
        if has_int8 and hasattr(_LIB, "swiglu_f32"):
            _LIB.swiglu_f32.argtypes = [
                ctypes.c_void_p,  # h1 (float32)
                ctypes.c_void_p,  # h3 (float32)
                ctypes.c_void_p,  # out (float32)
                ctypes.c_int,  # n
            ]
            _LIB.swiglu_f32.restype = None
            _HAS_SWIGLU = True
    except Exception:
        _HAS_SWIGLU = False

    # Load int4 library (separate dylib)
    has_int4 = False
    try:
        _lib4 = ctypes.CDLL(_DYLIBS["matmul_int4"])
        _lib4.matmul_int4.argtypes = [
            ctypes.c_void_p,  # A
            ctypes.c_void_p,  # B_packed
            ctypes.c_void_p,  # C (output)
            ctypes.c_int,  # M
            ctypes.c_int,  # N
            ctypes.c_int,  # K
        ]
        _lib4.matmul_int4.restype = None
        # Attach to _LIB so hasattr and call syntax work
        _LIB.matmul_int4 = _lib4.matmul_int4
        has_int4 = True
    except Exception as exc:
        logger.info("quant_core: matmul_int4 not available (%s)", exc, extra={"tag": "INFRA"})

    if has_int4 or has_int8:
        return True
    logger.warning("quant_core: no library loaded", extra={"tag": "INFRA"})
    return False


# ── Public API ─────────────────────────────────────────────────────


def matmul_int8_c(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """int8 GEMM using AVX2-accelerated C library.

    Args:
        A: int8 array, shape (M, K)
        B: int8 array, shape (N, K)  — **not** transposed

    Returns:
        int32 array, shape (M, N)

    Falls back to numpy if the C library is unavailable.
    """
    if not _load_lib():
        return _fallback(A, B)

    M, K = A.shape
    N = B.shape[0]
    assert B.shape[1] == K, f"B.shape[1]={B.shape[1]} != K={K}"

    _set_kernel_for_shape(M)

    C = np.zeros((M, N), dtype=np.int32)
    _LIB.matmul_int8(
        A.ctypes.data,
        B.ctypes.data,
        C.ctypes.data,
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(K),
    )
    return C


def matmul_int8_f32_c(
    A: np.ndarray,
    B: np.ndarray,
    B_scale: float | np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fused float32 activation → quantized int8 → GEMM → float32 output.

    Performs the whole per-token symmetric W8A8 linear in one C call:
    quantize each row of ``A`` (scale = max|row|/127), int8 GEMM against
    ``B``, then dequantize with per-row ``B_scale`` and add ``bias``.

    Args:
        A: float32 activations, shape (M, K)
        B: int8 weights, shape (N, K)
        B_scale: weight scale — float (per-tensor) or ``(N,)`` float32 per-row
        bias: optional float32 bias, shape (N,)

    Returns:
        float32 result, shape (M, N), or None when the C library is
        unavailable so the caller can fall back to the unfused path.
    """
    if not _load_lib() or not hasattr(_LIB, "matmul_int8_f32"):
        return None

    M, K = A.shape
    _set_kernel_for_shape(M)
    N = B.shape[0]
    assert B.shape[1] == K, f"B.shape[1]={B.shape[1]} != K={K}"

    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.int8)
    if not isinstance(B_scale, np.ndarray):
        b_scale_arr = np.asarray([float(B_scale)], dtype=np.float32)
        b_scale_per_row = 0
    else:
        # ravel() view only — C reads B_scale const, so the defensive .copy()
        # here was a per-call N-float alloc+memcpy (~1.8MB/token in decode).
        b_scale_arr = np.asarray(B_scale, dtype=np.float32).ravel()
        assert b_scale_arr.shape[0] == N, f"B_scale has {b_scale_arr.shape[0]} rows, expected {N}"
        b_scale_per_row = 1
    bias_ptr = None
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        assert bias.shape[0] == N
        bias_ptr = bias.ctypes.data

    C = np.empty((M, N), dtype=np.float32)
    _LIB.matmul_int8_f32(
        A.ctypes.data,
        B.ctypes.data,
        b_scale_arr.ctypes.data,
        bias_ptr,
        C.ctypes.data,
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(K),
        ctypes.c_int(b_scale_per_row),
    )
    return C


def swiglu_f32_c(h1: np.ndarray, h3: np.ndarray) -> np.ndarray | None:
    """SiLU(h1) * h3 through the vectorized C kernel.

    ~10x faster than the numba/libm fallback (which calls scalar expf per
    element): AVX2 lanes through a degree-5 exp polynomial with max relative
    error ~2e-7.

    Args:
        h1: float32 gate input, C-contiguous (decode's ``(1, N)`` slices
            qualify; strided prefill slices do not).
        h3: float32 up projection, same shape/contiguity as ``h1``.

    Returns:
        float32 result with ``h1``'s shape, or None when the library or the
        input layout is unsupported so the caller falls back to numba/numpy.
    """
    if not _load_lib() or not _HAS_SWIGLU:
        return None
    if (
        h1.dtype != np.float32
        or h3.dtype != np.float32
        or h1.shape != h3.shape
        or not h1.flags.c_contiguous
        or not h3.flags.c_contiguous
    ):
        return None
    out = np.empty(h1.shape, dtype=np.float32)
    _LIB.swiglu_f32(
        h1.ctypes.data,
        h3.ctypes.data,
        out.ctypes.data,
        ctypes.c_int(h1.size),
    )
    return out


def matmul_int4_c(A: np.ndarray, B_packed: np.ndarray, K: int) -> np.ndarray:
    """int4×int8 GEMM using AVX2-accelerated C library (packed int4).

    Args:
        A: int8 array, shape (M, K)
        B_packed: uint8 array, shape (N, K//2) — packed int4, two values per byte
        K: original (unpacked) dimension

    Returns:
        int32 array, shape (M, N)

    Falls back to numpy (unpack→int8→matmul) if the C library is unavailable.
    """
    if not _load_lib() or not hasattr(_LIB, "matmul_int4"):
        return _fallback_int4(A, B_packed, K)

    M = A.shape[0]
    N = B_packed.shape[0]
    assert A.shape[1] == K, f"A.shape[1]={A.shape[1]} != K={K}"
    assert B_packed.shape[1] == K // 2, f"B_packed.shape[1]={B_packed.shape[1]} != K/2={K // 2}"

    C = np.zeros((M, N), dtype=np.int32)
    _LIB.matmul_int4(
        A.ctypes.data,
        B_packed.ctypes.data,
        C.ctypes.data,
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(K),
    )
    return C


def _fallback(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pure-numpy fallback for int8 matmul."""
    return np.matmul(A.astype(np.int32), B.astype(np.int32).T)


def _fallback_int4(A: np.ndarray, B_packed: np.ndarray, K: int) -> np.ndarray:
    """Vectorized pure-numpy fallback for int4 matmul."""
    from ..quantization import _unpack_int4 as _vectorized_unpack_int4

    N = B_packed.shape[0]
    # Vectorized unpack: all rows at once using the shared utility
    n_total = N * K
    flat = _vectorized_unpack_int4(B_packed.ravel(), n_total, signed=True)
    B_unpacked = flat.reshape(N, K).astype(np.int8)
    return _fallback(A, B_unpacked)


# ── Check at import time ──────────────────────────────────────────

HAS_AVX2 = _load_lib()
if not HAS_AVX2:
    HAS_AVX512 = False  # no native kernel; set by _load_lib when present
if HAS_AVX2:
    if hasattr(_LIB, "matmul_int4"):
        logger.info("quant_core: AVX2 int8 + int4 GEMM loaded", extra={"tag": "INFRA"})
    else:
        logger.info("quant_core: AVX2 int8 GEMM loaded", extra={"tag": "INFRA"})
else:
    logger.info("quant_core: using numpy fallback for all quantized GEMM", extra={"tag": "INFRA"})


# ── Smart per-shape kernel dispatch ──────────────────────────────────
#
# No single int8 kernel wins everywhere. Measured on this host under sustained
# load (warmup + median-of-7):
#   * decode (M=1)      AVX2 wins 1.31–1.84×
#   * prefill/batch     AVX-512 wins (AVX2 12–30% slower)
# So route each GEMM by batch size: AVX2 for single-token decode, AVX-512 for
# batched work. This is the honest benchmark-backed default — the in-process
# microbenchmark is unreliable here because a long AVX-512 burst first engages
# the frequency downclock, which brief interleaved timings never see.
#
# Overrides (in priority order):
#   MAN_QUANT_KERNEL=2|512|auto   explicit pin (used by the A/B harness);
#                                 handled in C, honored below.
#   MAN_SMART_DISPATCH=0          disable smart routing, use hardware default
#   (anything else)               use the benchmark-backed per-shape policy

_K_AVX2 = 1
_K_AVX512 = 2

# Last kernel actually pushed to C — avoids a ctypes call (≈5µs) on every
# matmul when the policy hasn't changed (decode is ~100 GEMMs/token, all M=1).
_last_kernel_pushed: int | None = None

# os.environ.get() costs ~1µs each and the dispatch policy reads two keys per
# GEMM (~200 reads/token in decode) — cache them behind a short TTL. The A/B
# harness and benchmark scripts pin these at process start, so a 50ms TTL is
# invisible to every real caller while staying responsive to interactive
# toggles.
_ENV_TTL = 0.05
_env_cache_t = -1e9
_env_pin: str | None = None
_env_mode = "1"


def _decode_only(m: int) -> bool:
    """True for single-token decode, where AVX2 beats AVX-512 on this host."""
    return m <= 1


def policy_kernel(m: int) -> int:
    """Benchmark-backed kernel for batch ``m``.

    AVX2 for decode (M≤1); AVX-512 for batched work when it is compiled in and
    supported, else AVX2. AVX2 is the tie/preference default.
    """
    if _decode_only(m):
        return _K_AVX2
    return _K_AVX512 if HAS_AVX512 and HAS_AVX2 else _K_AVX2


def _set_kernel_for_shape(m: int) -> None:
    """Set the C kernel for the next GEMM of batch size ``m`` (no-op when the
    previous call already selected the same kernel)."""
    global _last_kernel_pushed, _env_cache_t, _env_pin, _env_mode
    if not HAS_AVX2 or _LIB.matmul_int8_select_kernel is None:
        return
    now = time.monotonic()
    if now - _env_cache_t > _ENV_TTL:
        _env_cache_t = now
        _env_pin = os.environ.get("MAN_QUANT_KERNEL")
        _env_mode = os.environ.get("MAN_SMART_DISPATCH", "1")
    if _env_pin:
        return  # explicit pin already handled in C
    if _env_mode == "0":
        want = 0
    else:
        want = policy_kernel(m)
    if want == _last_kernel_pushed:
        return
    _LIB.matmul_int8_select_kernel(want)
    _last_kernel_pushed = want
