"""Native intbirth shim — axiom's C++ integer kernels, llmopt calling
conventions.

Adopts the axiom-lab `intbirth` extension (pybind11, built at
$AXIOM_BUILD_DIR, default <axiom sibling checkout>/build-rel) when the
.so imports; otherwise falls back to pure-numpy implementations with
identical semantics. The contract is llmopt/intmath.py's (the certified
integer core, RESULTS 2026-07-31/08-01 R1a/R1b/R2/R3a):

- ``rdiv``: round-half-away integer division, ONE function
  program-wide (P3-form equality proven on all integers, axiom relay
  2026-07-31-4). Rounding PLACEMENT stays the caller's spec.
- ``int_gemm(a, w)``: a[r,K] @ w[N,K]^T -> [r,N] — the torch
  ``int_mm`` convention from intmath.py, exact int64.
- ``int_gemm_nt(a, w)``: a[r,K] @ w[K,N] -> [r,N].
- ``int_gemm_xty(x, y)``: x[r,K]^T @ y[r,N] -> [K,N] (the dW outer
  form).

All four take/return numpy int64 (the native module's boundary type);
torch callers go through ``.numpy()`` at the edge. Never score the
adoption by weight distance — parity here is FUNCTION-space
bit-identity on the outputs (tests/test_intbirth_native.py), per the
2026-07-06 joint-perm closure.
"""
import os
import sys
from pathlib import Path

import numpy as np

# Repo-relative default (public-repo rule: no machine-identifying
# absolute paths in committed code); AXIOM_BUILD_DIR overrides.
_DEFAULT_BUILD = str(Path(__file__).resolve().parents[3]
                     / "axiom" / "build-rel")
AXIOM_BUILD_DIR = os.environ.get("AXIOM_BUILD_DIR", _DEFAULT_BUILD)

_native = None
NATIVE_IMPORT_ERROR: str | None = None  # why the fallback is active
try:
    if os.path.isdir(AXIOM_BUILD_DIR):
        if AXIOM_BUILD_DIR not in sys.path:
            sys.path.append(AXIOM_BUILD_DIR)
        import intbirth as _native  # noqa: F401
    else:
        NATIVE_IMPORT_ERROR = f"no such dir: {AXIOM_BUILD_DIR}"
except Exception as e:  # record WHY, never guess from silence (I3)
    _native = None
    NATIVE_IMPORT_ERROR = f"{type(e).__name__}: {e}"

HAVE_NATIVE = _native is not None
available = HAVE_NATIVE  # legacy-style flag; same truth


# ------------------------------------------------ pure-python fallback
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def _as_i64(a):
    """Coerce to contiguous int64, REFUSING non-integral, non-finite, or
    out-of-range inputs — an exact-integer core must never silently truncate
    1.9 to 1 or wrap Inf / 2^63 into UB int64 (I2)."""
    arr = np.asarray(a)
    if arr.dtype.kind == "c":
        raise TypeError("complex input rejected by exact int64 op")
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite float input (NaN/Inf) to an exact int64 op")
        if not np.all(arr == np.trunc(arr)):
            raise ValueError("non-integral float input to an exact "
                             "int64 op — round explicitly first")
        # 2^63 is exact in IEEE-754 float64 (9223372036854775808.0); largest
        # representable float64 strictly below 2^63 is 2^63 - 1024 <= INT64_MAX.
        f64 = arr.astype(np.float64, copy=False)
        if not np.all((f64 >= -9223372036854775808.0) & (f64 < 9223372036854775808.0)):
            raise OverflowError("float input out of signed int64 range [-2^63, 2^63 - 1]")
    elif arr.dtype == np.uint64:
        if arr.size > 0 and bool(np.any(arr > np.uint64(_I64_MAX))):
            raise OverflowError("uint64 input exceeds signed int64 max (2^63 - 1)")
    elif arr.dtype.kind == "O":
        for v in arr.flat:
            if isinstance(v, float) or not isinstance(v, (int, np.integer)):
                raise TypeError("object input must contain exact integers")
            if int(v) < _I64_MIN or int(v) > _I64_MAX:
                raise OverflowError("python int exceeds signed int64 range [-2^63, 2^63 - 1]")
    return np.ascontiguousarray(arr.astype(np.int64))


def _py_rdiv(x, d):
    """Round-half-away division, elementwise; d a python int scalar > 0.

    Mirrors intmath.rdiv (sign-symmetric): sign(x)*((|x|+d//2)//d).
    """
    x = _as_i64(x)
    d = int(d)
    if d <= 0:
        raise ValueError(f"rdiv requires positive divisor d > 0, got {d}")
    d_half = d // 2
    if x.size > 0:
        if bool(np.any(x == _I64_MIN)):
            raise OverflowError("rdiv signed int64 overflow on INT64_MIN")
        ax = np.abs(x)
        if d_half > 0 and bool(np.any(ax > _I64_MAX - d_half)):
            raise OverflowError("rdiv signed int64 overflow in |x| + d // 2")
        return np.sign(x) * ((ax + d_half) // d)
    return np.sign(x) * ((np.abs(x) + d_half) // d)


def _py_int_gemm(a, w):
    """a[r,K] @ w[N,K]^T -> [r,N], exact int64."""
    return _as_i64(a) @ _as_i64(w).T


def _py_int_gemm_nt(a, w):
    """a[r,K] @ w[K,N] -> [r,N], exact int64."""
    return _as_i64(a) @ _as_i64(w)


def _py_int_gemm_xty(x, y):
    """x[r,K]^T @ y[r,N] -> [K,N] (the dW outer form), exact int64."""
    return _as_i64(x).T @ _as_i64(y)


# ------------------------------------------------------- public bind
if HAVE_NATIVE:
    def rdiv(x, d):
        """Native round-half-away division (intbirth.rdiv)."""
        xi = _as_i64(x)
        di = int(d)
        if di <= 0:
            raise ValueError(f"rdiv requires positive divisor d > 0, got {di}")
        if xi.size > 0 and bool(np.any(xi == _I64_MIN)):
            raise OverflowError("rdiv signed int64 overflow on INT64_MIN")
        return _native.rdiv(xi, di)

    def int_gemm(a, w):
        """Native a[r,K] @ w[N,K]^T -> [r,N] (intbirth.int_gemm)."""
        return _native.int_gemm(_as_i64(a), _as_i64(w))

    def int_gemm_nt(a, w):
        """Native a[r,K] @ w[K,N] -> [r,N] (intbirth.int_gemm_nt)."""
        return _native.int_gemm_nt(_as_i64(a), _as_i64(w))

    def int_gemm_xty(x, y):
        """Native x[r,K]^T @ y[r,N] -> [K,N] (intbirth.int_gemm_xty)."""
        return _native.int_gemm_xty(_as_i64(x), _as_i64(y))
else:
    rdiv = _py_rdiv
    int_gemm = _py_int_gemm
    int_gemm_nt = _py_int_gemm_nt
    int_gemm_xty = _py_int_gemm_xty

# The fallbacks stay importable under their own names so the parity
# battery can run native-vs-python on the same process.
py_rdiv = _py_rdiv
py_int_gemm = _py_int_gemm
py_int_gemm_nt = _py_int_gemm_nt
py_int_gemm_xty = _py_int_gemm_xty
