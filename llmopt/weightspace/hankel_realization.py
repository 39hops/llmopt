"""Phase F `§4 Foundations A–E`, `§5 RATIONAL-KRYLOV-SHARED-1`, `§6 HANKEL-REALIZATION-0`,
`§8 KOOPMAN-REPRESENTATION-0`, and `§9 PROJECTION-MEMORY-RESOLVENT-0`:

100% `scipy`-free (`numpy` + `Fraction` + `struct`/`zlib`) implementation of:
  1. True multi-query self-decoding containers for Shared Polynomial Krylov (`WMQK`)
     and Shared Rational Krylov (`WMRK`), executable in a cold fresh Python subprocess
     with zero in-memory basis arrays or uncharged closures.
  2. Exact `Fraction` Hankel factorization `H = O @ K`, Jordan/dark-mode rank theorems,
     SISO/MIMO Ho–Kalman SVD minimal realization (`WHKL`), Matrix Pencil pole recovery,
     and doubling-Lyapunov Gramian balanced truncation.
  3. Exact block-linear Mori–Zwanzig elimination (`K(t) = B exp(t D) C`,
     `K_hat(s) = B (s I - D)^{-1} C`) and state-vs-memory rational resolvent closures.
  4. Koopman observable closure (`EDMD`, exact 3D nonlinear invariant subspace, delay
     coordinates, spurious spectral-pollution diagnostics, and `O(k)` composition DAG
     vs degree-`2^k` expanded polynomial explosion).
"""

from __future__ import annotations

from fractions import Fraction
import math
import struct
import time
from typing import Any
import zlib

import numpy as np

from llmopt.weightspace.rational_krylov import (
    UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES,
    StructuredOperatorFixture,
    build_rational_krylov_operator_fixtures,
    expm_small_np,
)

_WMQK_MAGIC = b"WMQK"  # Shared Multi-Query Polynomial Krylov container
_WMRK_MAGIC = b"WMRK"  # Shared Multi-Query Rational Krylov container
_WHKL_MAGIC = b"WHKL"  # Minimal Ho-Kalman LTI realization container

UNAMORTIZED_SHARED_POLY_KRYLOV_BYTES = 184
UNAMORTIZED_HANKEL_LTI_DECODER_BYTES = 148

_OP_ID_TO_KEY = {
    1: "F1_Diag_IllCond_1e4",
    2: "F3_Laplacian_1D_Tridiag",
    3: "F4_Laplacian_2D_16x16",
    4: "F5_Banded_Pentadiag_SPD",
}
_OP_KEY_TO_ID = {v: k for k, v in _OP_ID_TO_KEY.items()}

_FUNC_ID_TO_KIND = {
    1: "exp_minus_t",
    2: "resolvent",
    3: "fractional_power",
}
_FUNC_KIND_TO_ID = {v: k for k, v in _FUNC_ID_TO_KIND.items()}


# ==============================================================================
# 1. Shared Polynomial vs Shared Rational Multi-Query Calculus & Containers (§5)
# ==============================================================================


def make_canonical_initial_vector(n_dim: int, init_vec_id: int = 1) -> tuple[np.ndarray, bytes]:
    """Deterministic initial vector reconstructible purely from `(n_dim, init_vec_id)`."""
    if init_vec_id == 1:
        b = np.ones(n_dim, dtype=np.float64) / math.sqrt(n_dim)
        return b, struct.pack("<BH", 1, n_dim)
    if init_vec_id == 2:
        idx = np.arange(n_dim, dtype=np.float64)
        raw = np.exp(-0.5 * ((idx - 0.35 * n_dim) / (0.12 * n_dim)) ** 2) + 0.3 * np.cos(
            3.0 * math.pi * idx / n_dim
        )
        b = raw / max(float(np.linalg.norm(raw)), 1e-15)
        return b, struct.pack("<BH", 2, n_dim)
    raise ValueError(f"Unsupported init_vec_id {init_vec_id}")


def eval_projected_scalar_func(
    a_proj: np.ndarray,
    b_proj: np.ndarray,
    func_kind: str,
    param: float,
    is_spd: bool = True,
) -> np.ndarray:
    """Evaluate `f_theta(A_m) b_m` on projected `(k x k)` matrix `A_m`."""
    k = a_proj.shape[0]
    if func_kind == "resolvent":
        return np.linalg.solve(a_proj + float(param) * np.eye(k), b_proj)
    if is_spd:
        evals, evecs = np.linalg.eigh(0.5 * (a_proj + a_proj.T))
        evals_pos = np.maximum(evals, 1e-15)
        if func_kind == "exp_minus_t":
            f_ev = np.exp(-float(param) * evals_pos)
        elif func_kind == "fractional_power":
            f_ev = evals_pos ** (-float(param))
        else:
            raise ValueError(f"Unknown func_kind {func_kind}")
        return evecs @ (f_ev * (evecs.T @ b_proj))
    if func_kind == "exp_minus_t":
        return expm_small_np(-float(param) * a_proj) @ b_proj
    raise ValueError(f"Unsupported non-SPD func_kind {func_kind}")


def build_shared_polynomial_krylov_basis(
    op: StructuredOperatorFixture,
    b_vec: np.ndarray,
    m_dim: int,
) -> dict[str, Any]:
    """Build an orthonormal polynomial Krylov basis `V in R^{n x k}` (`K_k(A, b)`)
    once and project `A_k = V^T A V` for reuse across arbitrarily many queries."""
    t0 = time.perf_counter()
    n = op.n_dim
    k_max = min(int(m_dim), n)
    b_norm = float(np.linalg.norm(b_vec))
    v_cols: list[np.ndarray] = [np.asarray(b_vec, dtype=np.float64) / max(b_norm, 1e-30)]

    for _ in range(max(k_max - 1, 0)):
        w = op.matvec(v_cols[-1])
        for _pass in range(2):
            for vj in v_cols:
                w = w - float(np.dot(vj, w)) * vj
        wn = float(np.linalg.norm(w))
        if wn <= 1e-13:
            break
        v_cols.append(w / wn)

    v_mat = np.column_stack(v_cols)
    av_mat = np.column_stack([op.matvec(v_mat[:, i]) for i in range(v_mat.shape[1])])
    a_proj = v_mat.T @ av_mat
    b_proj = np.zeros(v_mat.shape[1], dtype=np.float64)
    b_proj[0] = b_norm
    build_us = (time.perf_counter() - t0) * 1e6
    ortho_defect = float(np.linalg.norm(v_mat.T @ v_mat - np.eye(v_mat.shape[1]), ord="fro"))
    peak_ws_bytes = int(v_mat.nbytes + av_mat.nbytes + a_proj.nbytes + n * 8)
    return {
        "v_basis": v_mat,
        "a_proj": a_proj,
        "b_proj": b_proj,
        "b_norm": b_norm,
        "eff_dim": int(v_mat.shape[1]),
        "build_wall_us": build_us,
        "orthogonality_defect": ortho_defect,
        "peak_workspace_bytes": peak_ws_bytes,
    }


def build_shared_rational_krylov_basis(
    op: StructuredOperatorFixture,
    b_vec: np.ndarray,
    poles_mu: np.ndarray,
) -> dict[str, Any]:
    """Build an orthonormal shifted-resolvent rational Krylov basis
    `span{b, (A + mu_1 I)^{-1} v_1, ...}` once, tracking max shifted-solve residual."""
    t0 = time.perf_counter()
    n = op.n_dim
    poles = np.asarray(poles_mu, dtype=np.float64).ravel()
    b_norm = float(np.linalg.norm(b_vec))
    v_cols: list[np.ndarray] = [np.asarray(b_vec, dtype=np.float64) / max(b_norm, 1e-30)]
    max_solve_rel_res = 0.0

    for mu in poles:
        if len(v_cols) >= n:
            break
        rhs = v_cols[-1]
        w_raw = op.shifted_solve(rhs, float(mu))
        res = float(np.linalg.norm((op.matvec(w_raw) + float(mu) * w_raw) - rhs)) / max(
            float(np.linalg.norm(rhs)), 1e-30
        )
        max_solve_rel_res = max(max_solve_rel_res, res)
        w = w_raw.copy()
        for _pass in range(2):
            for vj in v_cols:
                w = w - float(np.dot(vj, w)) * vj
        wn = float(np.linalg.norm(w))
        if wn <= 1e-13:
            break
        v_cols.append(w / wn)

    v_mat = np.column_stack(v_cols)
    av_mat = np.column_stack([op.matvec(v_mat[:, i]) for i in range(v_mat.shape[1])])
    a_proj = v_mat.T @ av_mat
    b_proj = np.zeros(v_mat.shape[1], dtype=np.float64)
    b_proj[0] = b_norm
    build_us = (time.perf_counter() - t0) * 1e6
    ortho_defect = float(np.linalg.norm(v_mat.T @ v_mat - np.eye(v_mat.shape[1]), ord="fro"))
    peak_ws_bytes = int(v_mat.nbytes + av_mat.nbytes + a_proj.nbytes + n * 16)
    return {
        "v_basis": v_mat,
        "a_proj": a_proj,
        "b_proj": b_proj,
        "b_norm": b_norm,
        "poles_mu": poles,
        "eff_dim": int(v_mat.shape[1]),
        "build_wall_us": build_us,
        "orthogonality_defect": ortho_defect,
        "max_shifted_solve_rel_residual": max_solve_rel_res,
        "peak_workspace_bytes": peak_ws_bytes,
    }


def build_block_shared_rational_krylov(
    op: StructuredOperatorFixture,
    b_block: np.ndarray,
    poles_mu: np.ndarray,
) -> dict[str, Any]:
    """Block Rational Krylov shared subspace `span{B, (A + mu_1 I)^{-1} V_1, ...}`
    reused across multiple initial vectors `B in R^{n x r}` and multiple query parameters."""
    t0 = time.perf_counter()
    b_mat = np.asarray(b_block, dtype=np.float64)
    n, r_rhs = b_mat.shape
    q0, _ = np.linalg.qr(b_mat, mode="reduced")
    v_cols: list[np.ndarray] = [q0[:, j] for j in range(q0.shape[1])]

    for mu in np.asarray(poles_mu, dtype=np.float64).ravel():
        if len(v_cols) >= n:
            break
        block_src = v_cols[-r_rhs:]
        for src in block_src:
            if len(v_cols) >= n:
                break
            w = op.shifted_solve(src, float(mu))
            for _pass in range(2):
                for vj in v_cols:
                    w = w - float(np.dot(vj, w)) * vj
            wn = float(np.linalg.norm(w))
            if wn > 1e-13:
                v_cols.append(w / wn)

    v_mat = np.column_stack(v_cols)
    av_mat = np.column_stack([op.matvec(v_mat[:, i]) for i in range(v_mat.shape[1])])
    a_proj = v_mat.T @ av_mat
    b_proj = v_mat.T @ b_mat  # (eff_dim, r_rhs)
    build_us = (time.perf_counter() - t0) * 1e6
    return {
        "v_basis": v_mat,
        "a_proj": a_proj,
        "b_proj": b_proj,
        "eff_dim": int(v_mat.shape[1]),
        "r_rhs": int(r_rhs),
        "build_wall_us": build_us,
        "peak_workspace_bytes": int(v_mat.nbytes + av_mat.nbytes + a_proj.nbytes + b_mat.nbytes),
    }


def _pack_quantized_weight_matrix(w_mat: np.ndarray, weight_bits: int) -> bytes:
    """Pack `(Q, k)` query projection weights in `16`-bit (`fp32` row scale + `int16`),
    `32`-bit (`fp32`), or `64`-bit (`fp64`)."""
    q_cnt, k_dim = w_mat.shape
    if weight_bits == 16:
        parts: list[bytes] = []
        for q in range(q_cnt):
            row = w_mat[q]
            sc = max(float(np.max(np.abs(row))), 1e-30)
            q_int = np.clip(np.round(row / sc * 32767.0), -32767, 32767).astype("<i2")
            parts.append(struct.pack("<f", sc) + q_int.tobytes())
        return b"".join(parts)
    if weight_bits == 32:
        return w_mat.astype("<f4").tobytes()
    if weight_bits == 64:
        return w_mat.astype("<f8").tobytes()
    raise ValueError(f"Unsupported weight_bits {weight_bits}")


def _unpack_quantized_weight_matrix(buf: bytes, offset: int, q_cnt: int, k_dim: int, weight_bits: int) -> tuple[np.ndarray, int]:
    if weight_bits == 16:
        out = np.empty((q_cnt, k_dim), dtype=np.float64)
        cur = offset
        row_b = 4 + 2 * k_dim
        for q in range(q_cnt):
            sc = float(struct.unpack("<f", buf[cur : cur + 4])[0])
            q_int = np.frombuffer(buf[cur + 4 : cur + row_b], dtype="<i2").astype(np.float64)
            out[q] = (q_int / 32767.0) * sc
            cur += row_b
        return out, cur
    if weight_bits == 32:
        nb = 4 * q_cnt * k_dim
        arr = np.frombuffer(buf[offset : offset + nb], dtype="<f4").astype(np.float64).reshape(q_cnt, k_dim)
        return arr, offset + nb
    if weight_bits == 64:
        nb = 8 * q_cnt * k_dim
        arr = np.frombuffer(buf[offset : offset + nb], dtype="<f8").astype(np.float64).reshape(q_cnt, k_dim)
        return arr, offset + nb
    raise ValueError(f"Unsupported weight_bits {weight_bits}")


def encode_multiquery_shared_krylov_container(
    *,
    is_rational: bool,
    op_key: str,
    init_vec_id: int,
    n_dim: int,
    func_kind: str,
    query_params: np.ndarray,
    weights_q_by_k: np.ndarray,
    poles_mu: np.ndarray | None = None,
    cached_v_basis: np.ndarray | None = None,
    pole_bits: int = 32,
    weight_bits: int = 16,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a COMPLETE self-decoding multi-query `WMQK` (polynomial) or `WMRK` (rational)
    artifact with CRC-32, charging operator spec, initial-state spec, query parameters
    `theta_1..theta_Q`, poles (if rational), per-query weights (with per-row scales!),
    and optional cached basis `V` (`storage_mode=2`)."""
    magic = _WMRK_MAGIC if is_rational else _WMQK_MAGIC
    op_id = _OP_KEY_TO_ID[op_key]
    fn_id = _FUNC_KIND_TO_ID[func_kind]
    storage_mode = 2 if cached_v_basis is not None else 1
    q_arr = np.asarray(query_params, dtype=np.float64).ravel()
    w_mat = np.asarray(weights_q_by_k, dtype=np.float64)
    q_cnt, k_dim = w_mat.shape
    assert len(q_arr) == q_cnt

    poles_arr = np.asarray(poles_mu, dtype=np.float64).ravel() if (is_rational and poles_mu is not None) else np.zeros(0)
    m_poles = len(poles_arr)

    # Header (16 bytes): magic(4), ver(1), op_id(1), init_id(1), fn_id(1),
    # storage_mode(1), pole_bits(1), weight_bits(1), reserved(1), n_dim(H), k_dim(B), m_poles(B), q_cnt(H) -> 18 bytes
    hdr = struct.pack(
        "<4sBBBBBBBBHBBH",
        magic,
        1,
        op_id,
        int(init_vec_id),
        fn_id,
        storage_mode,
        int(pole_bits) if is_rational else 0,
        int(weight_bits),
        0,
        int(n_dim),
        int(k_dim),
        int(m_poles),
        int(q_cnt),
    )
    # Query parameters (fp32, 4*Q bytes):
    q_bytes = q_arr.astype("<f4").tobytes()

    # Poles (if rational and storage_mode == 1 or recorded):
    if is_rational and m_poles > 0:
        if pole_bits == 16:
            clamped = np.clip(poles_arr, -65504.0, 65504.0)
            p_bytes = clamped.astype("<f2").tobytes()
        elif pole_bits == 32:
            p_bytes = poles_arr.astype("<f4").tobytes()
        elif pole_bits == 64:
            p_bytes = poles_arr.astype("<f8").tobytes()
        else:
            raise ValueError(f"Unsupported pole_bits {pole_bits}")
    else:
        p_bytes = b""

    w_bytes = _pack_quantized_weight_matrix(w_mat, weight_bits)

    if storage_mode == 2:
        assert cached_v_basis is not None and cached_v_basis.shape == (n_dim, k_dim)
        v_bytes = cached_v_basis.astype("<f4").tobytes()
    else:
        v_bytes = b""

    body = hdr + q_bytes + p_bytes + w_bytes + v_bytes
    crc = zlib.crc32(body) & 0xFFFFFFFF
    blob = body + struct.pack("<I", crc)
    dep_b = UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES if is_rational else UNAMORTIZED_SHARED_POLY_KRYLOV_BYTES
    return blob, {
        "magic": magic.decode("ascii"),
        "storage_mode": "cached_basis_fp32" if storage_mode == 2 else "compact_generator_regen",
        "header_and_op_init_bytes": len(hdr),
        "query_params_bytes": len(q_bytes),
        "poles_bytes": len(p_bytes),
        "weights_payload_bytes": len(w_bytes),
        "cached_basis_bytes": len(v_bytes),
        "crc_bytes": 4,
        "container_bytes_amortized": len(blob),
        "dependency_bytes_unamortized": dep_b,
        "total_bytes_unamortized": len(blob) + dep_b,
    }


def decode_and_execute_multiquery_container(blob: bytes) -> dict[str, Any]:
    """Independently verify CRC-32, reconstruct operator & initial vector purely from
    the serialized header, regenerate or unpack basis `V` (`0` external arrays/closures!),
    and materialize all `Q` outputs `(Q, n_dim)`."""
    t0 = time.perf_counter()
    if len(blob) < 22:
        raise ValueError("Multi-query Krylov container too short")
    magic = blob[:4]
    if magic not in (_WMQK_MAGIC, _WMRK_MAGIC):
        raise ValueError(f"Unexpected magic {magic!r}")
    expected_crc = struct.unpack("<I", blob[-4:])[0]
    actual_crc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("Multi-query Krylov container CRC-32 mismatch")

    (
        _,
        ver,
        op_id,
        init_id,
        fn_id,
        storage_mode,
        pole_bits,
        weight_bits,
        _,
        n_dim,
        k_dim,
        m_poles,
        q_cnt,
    ) = struct.unpack("<4sBBBBBBBBHBBH", blob[:18])
    if ver != 1:
        raise ValueError(f"Unsupported version {ver}")

    cur = 18
    qb = 4 * q_cnt
    q_params = np.frombuffer(blob[cur : cur + qb], dtype="<f4").astype(np.float64)
    cur += qb

    is_rational = magic == _WMRK_MAGIC
    if is_rational and m_poles > 0:
        dt_p = {16: "<f2", 32: "<f4", 64: "<f8"}[int(pole_bits)]
        pb = (int(pole_bits) // 8) * m_poles
        poles_dec = np.frombuffer(blob[cur : cur + pb], dtype=dt_p).astype(np.float64)
        cur += pb
    else:
        poles_dec = np.zeros(0, dtype=np.float64)

    w_mat, cur = _unpack_quantized_weight_matrix(blob, cur, q_cnt, k_dim, int(weight_bits))

    if storage_mode == 2:
        vb = 4 * n_dim * k_dim
        v_mat = np.frombuffer(blob[cur : cur + vb], dtype="<f4").astype(np.float64).reshape(n_dim, k_dim)
        cur += vb
        regen_us = 0.0
    else:
        t_reg = time.perf_counter()
        fixtures = build_rational_krylov_operator_fixtures(n_dim=int(n_dim))
        op = fixtures[_OP_ID_TO_KEY[int(op_id)]]
        b_vec, _ = make_canonical_initial_vector(int(n_dim), int(init_id))
        if is_rational:
            built = build_shared_rational_krylov_basis(op, b_vec, poles_dec)
        else:
            built = build_shared_polynomial_krylov_basis(op, b_vec, int(k_dim))
        v_mat = built["v_basis"][:, :k_dim]
        regen_us = (time.perf_counter() - t_reg) * 1e6

    if cur != len(blob) - 4:
        raise ValueError(f"Trailing unparsed bytes in container ({cur} != {len(blob) - 4})")

    t_mat = time.perf_counter()
    outputs = w_mat @ v_mat.T  # (Q, n_dim)
    mat_us = (time.perf_counter() - t_mat) * 1e6
    total_us = (time.perf_counter() - t0) * 1e6
    return {
        "magic": magic.decode("ascii"),
        "op_key": _OP_ID_TO_KEY[int(op_id)],
        "func_kind": _FUNC_ID_TO_KIND[int(fn_id)],
        "n_dim": int(n_dim),
        "k_dim": int(k_dim),
        "q_cnt": int(q_cnt),
        "query_params": q_params,
        "poles_mu": poles_dec,
        "outputs": outputs,
        "basis_regen_us": regen_us,
        "dense_materialization_us": mat_us,
        "total_cold_decode_exec_us": total_us,
    }


# ==============================================================================
# 2. Exact `Q` & Numerical Hankel Factorization and Minimal Realization (§4, §6)
# ==============================================================================


def exact_rational_rank(mat: list[list[Fraction]]) -> int:
    """Exact Gauss-Jordan row-echelon rank over `Q` (`0` floating-point rounding)."""
    if not mat or not mat[0]:
        return 0
    m = len(mat)
    n = len(mat[0])
    a = [[Fraction(mat[i][j]) for j in range(n)] for i in range(m)]
    rank = 0
    for col in range(n):
        pivot = None
        for row in range(rank, m):
            if a[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        pv = a[rank][col]
        a[rank] = [x / pv for x in a[rank]]
        for row in range(m):
            if row != rank and a[row][col] != 0:
                fac = a[row][col]
                a[row] = [a[row][j] - fac * a[rank][j] for j in range(n)]
        rank += 1
    return rank


def _mat_mul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(a), len(b), len(b[0])
    return [[sum((a[i][s] * b[s][j] for s in range(k)), Fraction(0, 1)) for j in range(n)] for i in range(m)]


def _mat_inv_q(a_in: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a_in)
    aug = [
        [Fraction(a_in[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0, 1) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            raise ValueError("Singular matrix over Q")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def verify_exact_rational_hankel_realization_suite() -> dict[str, Any]:
    """Exact `Fraction` verification of Foundation A & B:
    - `H = O @ K` entrywise identity,
    - `rank(H) == n_min` on minimal distinct-pole and Jordan-block systems,
    - Short-window nilpotent counterexample (`rank(H_{2,2}) = 0 < 4`),
    - Dark unreachable & unobservable modes (`n_phys = 4`, `rank(O)=3`, `rank(K)=3`, `rank(H)=2`),
    - `GL_n(Q)` similarity invariance (`T A T^{-1} != A`, identical `y_k`),
    - Rational generating function `G(z) = C (I - z A)^{-1} b` exact series convergence."""

    def _audit_siso_q(
        a_q: list[list[Fraction]],
        b_q: list[list[Fraction]],
        c_q: list[list[Fraction]],
        r_win: int,
        s_win: int,
    ) -> dict[str, Any]:
        n = len(a_q)
        eye = [[Fraction(1 if i == j else 0, 1) for j in range(n)] for i in range(n)]
        powers = [eye]
        for _ in range(r_win + s_win):
            powers.append(_mat_mul_q(powers[-1], a_q))
        y_seq = [_mat_mul_q(_mat_mul_q(c_q, powers[k]), b_q)[0][0] for k in range(r_win + s_win)]
        o_mat = [_mat_mul_q(c_q, powers[i])[0] for i in range(r_win)]
        k_cols = [[_mat_mul_q(powers[j], b_q)[row][0] for j in range(s_win)] for row in range(n)]
        ok_prod = _mat_mul_q(o_mat, k_cols)
        h_mat = [[y_seq[i + j] for j in range(s_win)] for i in range(r_win)]
        return {
            "exact_H_eq_OK": h_mat == ok_prod,
            "rank_O": exact_rational_rank(o_mat),
            "rank_K": exact_rational_rank(k_cols),
            "rank_H": exact_rational_rank(h_mat),
            "y_seq": y_seq,
        }

    # 1. Distinct 3-pole minimal system:
    a1 = [
        [Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1, 3), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1, 5)],
    ]
    b1 = [[Fraction(1)], [Fraction(1)], [Fraction(1)]]
    c1 = [[Fraction(1), Fraction(2), Fraction(-1)]]
    res1 = _audit_siso_q(a1, b1, c1, 4, 4)

    # 2. Repeated eigenvalue WITH 2x2 Jordan block vs WITHOUT Jordan coupling:
    a_jordan = [
        [Fraction(1, 2), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1, 3)],
    ]
    b_jordan = [[Fraction(0)], [Fraction(1)], [Fraction(1)]]
    c_jordan = [[Fraction(1), Fraction(0), Fraction(1)]]
    res_jordan = _audit_siso_q(a_jordan, b_jordan, c_jordan, 4, 4)

    a_diag_rep = [
        [Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1, 3)],
    ]
    res_diag_rep = _audit_siso_q(a_diag_rep, b1, c1, 4, 4)

    # 3. Short-window nilpotent shift J_4 counterexample:
    a_nil4 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    b_nil4 = [[Fraction(0)], [Fraction(0)], [Fraction(0)], [Fraction(1)]]
    c_nil4 = [[Fraction(1), Fraction(0), Fraction(0), Fraction(0)]]
    res_nil_short = _audit_siso_q(a_nil4, b_nil4, c_nil4, 2, 2)
    res_nil_full = _audit_siso_q(a_nil4, b_nil4, c_nil4, 4, 4)

    # 4. 4-state system with 2 minimal modes + 1 unreachable dark mode + 1 unobservable unstable dark mode:
    a_dark = [
        [Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1, 3), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(9, 10), Fraction(0)],   # unreachable: b[2] = 0
        [Fraction(0), Fraction(0), Fraction(0), Fraction(6, 5)],    # unobservable unstable: c[3] = 0!
    ]
    b_dark = [[Fraction(1)], [Fraction(1)], [Fraction(0)], [Fraction(1)]]
    c_dark = [[Fraction(1), Fraction(-1), Fraction(2), Fraction(0)]]
    res_dark = _audit_siso_q(a_dark, b_dark, c_dark, 4, 4)

    # 5. GL_3(Q) similarity transform gauge twin:
    t_sim = [
        [Fraction(1), Fraction(2), Fraction(-1)],
        [Fraction(0), Fraction(1), Fraction(3)],
        [Fraction(2), Fraction(-1), Fraction(1)],
    ]
    t_inv = _mat_inv_q(t_sim)
    a1_sim = _mat_mul_q(_mat_mul_q(t_sim, a1), t_inv)
    b1_sim = _mat_mul_q(t_sim, b1)
    c1_sim = _mat_mul_q(c1, t_inv)
    res1_sim = _audit_siso_q(a1_sim, b1_sim, c1_sim, 4, 4)

    # 6. Generating function G(z) = C (I - z A)^{-1} b at z = 1/3 (< 1 / rho(A) = 2):
    z_q = Fraction(1, 3)
    i_minus_za = [
        [Fraction(1 if i == j else 0, 1) - z_q * a1[i][j] for j in range(3)]
        for i in range(3)
    ]
    g_exact = _mat_mul_q(_mat_mul_q(c1, _mat_inv_q(i_minus_za)), b1)[0][0]
    # Partial sum of 40 exact Markov parameters:
    res1_long = _audit_siso_q(a1, b1, c1, 21, 21)
    g_series_40 = sum((res1_long["y_seq"][k] * (z_q**k) for k in range(40)), Fraction(0, 1))
    gen_err = abs(float(g_exact - g_series_40))

    return {
        "distinct_3pole_minimal": {
            "exact_H_eq_OK": res1["exact_H_eq_OK"],
            "rank_O": res1["rank_O"],
            "rank_K": res1["rank_K"],
            "rank_H": res1["rank_H"],
        },
        "jordan_2x2_plus_1_vs_diag_repeated": {
            "jordan_rank_H": res_jordan["rank_H"],
            "diag_repeated_rank_H": res_diag_rep["rank_H"],
            "jordan_exact_H_eq_OK": res_jordan["exact_H_eq_OK"],
        },
        "nilpotent_delay4_window_counterexample": {
            "short_window_2x2_rank_H": res_nil_short["rank_H"],
            "full_window_4x4_rank_H": res_nil_full["rank_H"],
        },
        "dark_4state_unreachable_and_unobservable": {
            "n_physical": 4,
            "rank_O": res_dark["rank_O"],
            "rank_K": res_dark["rank_K"],
            "rank_H_minimal": res_dark["rank_H"],
            "exact_H_eq_OK": res_dark["exact_H_eq_OK"],
        },
        "gl3_similarity_gauge_invariance": {
            "internal_A_equal": a1 == a1_sim,
            "markov_outputs_identical_over_Q": res1["y_seq"] == res1_sim["y_seq"],
        },
        "generating_function_resolvent_identity": {
            "z_eval": str(z_q),
            "g_resolvent_exact_q": str(g_exact),
            "series_40term_abs_err": gen_err,
        },
    }


def ho_kalman_svd_realization(
    markov_params: np.ndarray,
    order: int | None = None,
    sv_rel_tol: float = 1e-6,
) -> dict[str, Any]:
    """SISO / MIMO Ho–Kalman / Kung SVD minimal state-space realization from
    impulse-response Markov parameters `M_0, ..., M_{L-1}` (`M_k = C A^k B`).
    Accepts shape `(L,)` (SISO) or `(L, p_out, q_in)` (MIMO)."""
    arr = np.asarray(markov_params, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None, None]
    n_seq, p_out, q_in = arr.shape
    half = (n_seq - 1) // 2
    if half < 1:
        raise ValueError("Need at least 3 Markov parameters for Ho-Kalman realization")

    h0 = np.zeros((half * p_out, half * q_in), dtype=np.float64)
    h1 = np.zeros((half * p_out, half * q_in), dtype=np.float64)
    for i in range(half):
        for j in range(half):
            h0[i * p_out : (i + 1) * p_out, j * q_in : (j + 1) * q_in] = arr[i + j]
            h1[i * p_out : (i + 1) * p_out, j * q_in : (j + 1) * q_in] = arr[i + j + 1]

    u, s_vals, vt = np.linalg.svd(h0, full_matrices=False)
    if order is None:
        s0 = max(float(s_vals[0]), 1e-30)
        r = int(np.sum(s_vals > sv_rel_tol * s0))
        r = max(1, r)
    else:
        r = max(1, min(int(order), len(s_vals)))

    ur = u[:, :r]
    sr_sqrt = np.sqrt(np.maximum(s_vals[:r], 1e-30))
    sr_inv_sqrt = 1.0 / sr_sqrt
    vr = vt[:r, :].T

    a_hat = (sr_inv_sqrt[:, None] * (ur.T @ h1 @ vr)) * sr_inv_sqrt[None, :]
    o_hat = ur * sr_sqrt[None, :]
    k_hat = sr_sqrt[:, None] * vr.T
    c_hat = o_hat[:p_out, :]
    b_hat = k_hat[:, :q_in]

    return {
        "A_hat": a_hat,
        "B_hat": b_hat,
        "C_hat": c_hat,
        "inferred_order": int(r),
        "hankel_singular_values": s_vals,
        "hankel_cond_r": float(s_vals[0] / max(s_vals[r - 1], 1e-30)),
    }


def encode_lti_realization_container(a_mat: np.ndarray, b_mat: np.ndarray, c_mat: np.ndarray) -> bytes:
    """Self-decoding `WHKL` CRC-32 container for an order-`r` minimal LTI realization."""
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    c = np.asarray(c_mat, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    if c.ndim == 1:
        c = c[None, :]
    r = a.shape[0]
    p_out, q_in = c.shape[0], b.shape[1]
    hdr = struct.pack("<4sBBBB", _WHKL_MAGIC, 1, int(r), int(p_out), int(q_in))
    pay = a.astype("<f4").tobytes() + b.astype("<f4").tobytes() + c.astype("<f4").tobytes()
    body = hdr + pay
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_lti_realization_container(blob: bytes) -> dict[str, Any]:
    if len(blob) < 12 or blob[:4] != _WHKL_MAGIC:
        raise ValueError("Invalid WHKL header")
    if (zlib.crc32(blob[:-4]) & 0xFFFFFFFF) != struct.unpack("<I", blob[-4:])[0]:
        raise ValueError("WHKL CRC-32 mismatch")
    _, _, r, p_out, q_in = struct.unpack("<4sBBBB", blob[:8])
    cur = 8
    na = 4 * r * r
    nb = 4 * r * q_in
    nc = 4 * p_out * r
    a = np.frombuffer(blob[cur : cur + na], dtype="<f4").astype(np.float64).reshape(r, r)
    cur += na
    b = np.frombuffer(blob[cur : cur + nb], dtype="<f4").astype(np.float64).reshape(r, q_in)
    cur += nb
    c = np.frombuffer(blob[cur : cur + nc], dtype="<f4").astype(np.float64).reshape(p_out, r)
    return {"A": a, "B": b, "C": c, "order": int(r)}


def matrix_pencil_poles(y_seq: np.ndarray, order: int) -> np.ndarray:
    """Hua–Sarkar Matrix Pencil pole estimation on scalar sequence `y_0..y_{N-1}`."""
    y = np.asarray(y_seq, dtype=np.float64).ravel()
    n_tot = len(y)
    l_pen = n_tot // 2
    y_mat = np.empty((n_tot - l_pen, l_pen + 1), dtype=np.float64)
    for i in range(n_tot - l_pen):
        y_mat[i] = y[i : i + l_pen + 1]
    y1 = y_mat[:, :-1]
    y2 = y_mat[:, 1:]
    u, s, vt = np.linalg.svd(y1, full_matrices=False)
    r = min(int(order), len(s))
    s_inv = 1.0 / np.maximum(s[:r], 1e-30)
    z_mat = (s_inv[:, None] * (u[:, :r].T @ y2 @ vt[:r, :].T))
    return np.linalg.eigvals(z_mat)


def solve_discrete_lyapunov_doubling(a_mat: np.ndarray, q_mat: np.ndarray, max_iters: int = 40) -> np.ndarray:
    """Smith squared-doubling iteration for `X - A X A^T = Q` (`scipy`-free, quadratic convergence)."""
    ak = np.asarray(a_mat, dtype=np.float64).copy()
    xk = np.asarray(q_mat, dtype=np.float64).copy()
    for _ in range(max_iters):
        delta = ak @ xk @ ak.T
        xk_next = xk + delta
        if float(np.linalg.norm(delta, ord="fro")) <= 1e-14 * max(float(np.linalg.norm(xk_next, ord="fro")), 1.0):
            return 0.5 * (xk_next + xk_next.T)
        xk = xk_next
        ak = ak @ ak
    return 0.5 * (xk + xk.T)


def balanced_truncation_discrete(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    r_keep: int,
) -> dict[str, Any]:
    """Square-root Gramian balanced truncation for stable discrete LTI `(A, B, C)` (`0` scipy)."""
    wc = solve_discrete_lyapunov_doubling(a_mat, b_mat @ b_mat.T)
    wo = solve_discrete_lyapunov_doubling(a_mat.T, c_mat.T @ c_mat)

    ec, vc = np.linalg.eigh(wc)
    lc = vc * np.sqrt(np.maximum(ec, 0.0))[None, :]
    eo, vo = np.linalg.eigh(wo)
    lo = vo * np.sqrt(np.maximum(eo, 0.0))[None, :]

    u, hsv, vt = np.linalg.svd(lo.T @ lc, full_matrices=False)
    r = max(1, min(int(r_keep), len(hsv)))
    s_inv_sqrt = 1.0 / np.sqrt(np.maximum(hsv[:r], 1e-30))
    t_left = (lo @ u[:, :r]) * s_inv_sqrt[None, :]
    t_right = (lc @ vt[:r, :].T) * s_inv_sqrt[None, :]

    a_red = t_left.T @ a_mat @ t_right
    b_red = t_left.T @ b_mat
    c_red = c_mat @ t_right
    return {
        "A_red": a_red,
        "B_red": b_red,
        "C_red": c_red,
        "hankel_singular_values": hsv,
        "tail_error_bound_2sum": float(2.0 * np.sum(hsv[r:])),
    }


# ==============================================================================
# 3. Exact Block-Linear Mori–Zwanzig Projection–Memory–Resolvent Engine (§4, §9)
# ==============================================================================


def run_mori_zwanzig_block_linear_comparison(
    a_sys: np.ndarray,
    b_coup: np.ndarray,
    c_coup: np.ndarray,
    d_bath: np.ndarray,
    x0: np.ndarray,
    z0: np.ndarray,
    *,
    dt: float = 0.04,
    n_steps: int = 200,
    arx_lags: int = 10,
    fir_lags: int = 25,
    resolvent_modes: int = 2,
) -> dict[str, Any]:
    """Compare Full Markovian `(x, z)` vs Memoryless Reduced vs Finite-History ARX
    vs Exact/Learned FIR Memory Convolution vs Rational Resolvent Auxiliary-Mode Closure
    on exact Foundation E `dx/dt = A x + B z, dz/dt = C x + D z`."""
    nx = a_sys.shape[0]
    nz = d_bath.shape[0]
    m_full = np.block([[a_sys, b_coup], [c_coup, d_bath]])
    phi_dt = expm_small_np(dt * m_full)

    # 1. Exact Full-State Rollout:
    traj_full = np.zeros((n_steps + 1, nx + nz), dtype=np.float64)
    traj_full[0, :nx] = x0
    traj_full[0, nx:] = z0
    for k in range(n_steps):
        traj_full[k + 1] = phi_dt @ traj_full[k]
    x_true = traj_full[:, :nx]

    # Verify exact analytical MZ Volterra integral against full-state ODE (`z_0` included!):
    # dx/dt = A x + B exp(t D) z_0 + int_0^t B exp((t-s) D) C x(s) ds
    kernels = np.array([b_coup @ expm_small_np((m * dt) * d_bath) @ c_coup for m in range(n_steps + 1)])
    x_mz_quad = np.zeros((n_steps + 1, nx), dtype=np.float64)
    x_mz_quad[0] = x0
    for k in range(n_steps):
        # Trapezoidal memory integral + midpoint step for verification:
        mem = np.zeros(nx, dtype=np.float64)
        for j in range(k + 1):
            wt = 0.5 if (j == 0 or j == k) and k > 0 else (0.0 if k == 0 else 1.0)
            mem += wt * dt * (kernels[k - j] @ x_true[j])
        orth_force = b_coup @ (expm_small_np((k * dt) * d_bath) @ z0)
        rhs_k = a_sys @ x_true[k] + orth_force + mem
        x_mz_quad[k + 1] = x_mz_quad[k] + dt * rhs_k
    mz_identity_euler_check_rmse = float(np.sqrt(np.mean((x_mz_quad - x_true) ** 2)))

    # 2. Memoryless Reduced Model (`dx/dt = A x`, ignoring bath):
    phi_a = expm_small_np(dt * a_sys)
    x_nomem = np.zeros((n_steps + 1, nx), dtype=np.float64)
    x_nomem[0] = x0
    for k in range(n_steps):
        x_nomem[k + 1] = phi_a @ x_nomem[k]

    # 3. Finite-History ARX (fit on a separate training trajectory with `z_tr(0) = 0`, evaluate on `(x0, z0)`):
    rng = np.random.default_rng(20261209)
    x_tr_list, y_tr_list = [], []
    for _ in range(6):
        s_cur = np.zeros(nx + nz, dtype=np.float64)
        s_cur[:nx] = rng.normal(size=nx)
        xs_tr = np.zeros((n_steps + 1, nx), dtype=np.float64)
        xs_tr[0] = s_cur[:nx]
        for k in range(n_steps):
            s_cur = phi_dt @ s_cur
            xs_tr[k + 1] = s_cur[:nx]
        for k in range(arx_lags, n_steps):
            feat = xs_tr[k - arx_lags + 1 : k + 1][::-1].ravel()
            x_tr_list.append(feat)
            y_tr_list.append(xs_tr[k + 1])
    x_design = np.asarray(x_tr_list)
    y_design = np.asarray(y_tr_list)
    w_arx = np.linalg.solve(
        x_design.T @ x_design + 1e-8 * np.eye(x_design.shape[1]),
        x_design.T @ y_design,
    )
    x_arx = np.zeros((n_steps + 1, nx), dtype=np.float64)
    # Warm-start from assuming zero pre-history or short initial step:
    hist_buf = np.zeros((arx_lags, nx), dtype=np.float64)
    hist_buf[0] = x0
    x_arx[0] = x0
    for k in range(n_steps):
        x_next = hist_buf.ravel() @ w_arx
        x_arx[k + 1] = x_next
        hist_buf[1:] = hist_buf[:-1]
        hist_buf[0] = x_next

    # 4. Truncated FIR Memory Convolution (`L = fir_lags` steps of `K(m dt)`, `z_0` assumed `0`):
    x_fir = np.zeros((n_steps + 1, nx), dtype=np.float64)
    x_fir[0] = x0
    for k in range(n_steps):
        max_j = min(k + 1, fir_lags)
        mem_fir = np.zeros(nx, dtype=np.float64)
        for lag in range(max_j):
            wt = 0.5 if lag == 0 and k > 0 else 1.0
            mem_fir += wt * dt * (kernels[lag] @ x_fir[k - lag])
        # Heun 2nd-order step on x + memory:
        k1 = a_sys @ x_fir[k] + mem_fir
        x_pred = x_fir[k] + dt * k1
        k2 = a_sys @ x_pred + mem_fir + 0.5 * dt * (kernels[0] @ x_pred)
        x_fir[k + 1] = x_fir[k] + 0.5 * dt * (k1 + k2)

    # 5. Rational Resolvent Auxiliary-Mode Closure (`r = resolvent_modes` via balanced truncation of bath `(D, C, B)`!):
    # Discrete bath subsystem `z_{k+1} = exp(dt D) z_k + int exp(s D) ds C x_k`:
    ed = expm_small_np(dt * d_bath)
    # Exact zero-order-hold bath input matrix via augmented exponential:
    aug_d = np.zeros((nz + nx, nz + nx), dtype=np.float64)
    aug_d[:nz, :nz] = dt * d_bath
    aug_d[:nz, nz:] = dt * c_coup
    ed_aug = expm_small_np(aug_d)
    bd_disc = ed_aug[:nz, nz:]
    bt_bath = balanced_truncation_discrete(ed, bd_disc, b_coup, r_keep=min(resolvent_modes, nz))
    ar_b, br_b, cr_b = bt_bath["A_red"], bt_bath["B_red"], bt_bath["C_red"]
    r_eff = ar_b.shape[0]

    # Coupled reduced auxiliary-mode Markovian integrator (`state = (x, m_aux)` of dim `nx + r_eff`, `0` history buffer!):
    m_red_cts_approx = np.zeros((n_steps + 1, nx), dtype=np.float64)
    m_red_cts_approx[0] = x0
    m_aux = np.zeros(r_eff, dtype=np.float64)
    for k in range(n_steps):
        force_m = cr_b @ m_aux
        # Midpoint-coupled step:
        m_next = ar_b @ m_aux + br_b @ m_red_cts_approx[k]
        force_next = cr_b @ m_next
        rhs1 = a_sys @ m_red_cts_approx[k] + force_m
        xp = m_red_cts_approx[k] + dt * rhs1
        rhs2 = a_sys @ xp + force_next
        m_red_cts_approx[k + 1] = m_red_cts_approx[k] + 0.5 * dt * (rhs1 + rhs2)
        m_aux = m_next

    # Laplace resolvent check at s = 2.0 + |alpha(D)|:
    eigs_d = np.linalg.eigvals(d_bath)
    alpha_d = float(np.max(np.real(eigs_d)))
    s_test = max(0.0, alpha_d) + 2.0
    k_hat_exact = b_coup @ np.linalg.solve(s_test * np.eye(nz) - d_bath, c_coup)
    taus = np.linspace(0.0, 25.0, 2501)
    dtau = taus[1] - taus[0]
    k_hat_quad = np.zeros_like(k_hat_exact)
    for idx_t, tau in enumerate(taus):
        w_t = 0.5 if (idx_t == 0 or idx_t == len(taus) - 1) else 1.0
        k_hat_quad += w_t * dtau * math.exp(-s_test * float(tau)) * (b_coup @ expm_small_np(float(tau) * d_bath) @ c_coup)
    laplace_resolvent_err = float(np.linalg.norm(k_hat_exact - k_hat_quad, ord="fro"))

    def _rmse(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - x_true) ** 2)))

    return {
        "nx": int(nx),
        "nz": int(nz),
        "bath_spectral_abscissa": round(alpha_d, 6),
        "mz_variation_of_constants_euler_rmse": round(mz_identity_euler_check_rmse, 6),
        "laplace_resolvent_quadrature_err": round(laplace_resolvent_err, 8),
        "arms": {
            "Full_Markovian": {
                "retained_state_dim": int(nx + nz),
                "history_len": 0,
                "repr_bytes": int(16 + 4 * (nx + nz) ** 2),
                "memory_buffer_bytes": 0,
                "horizon_rmse": 0.0,
            },
            "Reduced_NoMemory": {
                "retained_state_dim": int(nx),
                "history_len": 0,
                "repr_bytes": int(16 + 4 * nx * nx),
                "memory_buffer_bytes": 0,
                "horizon_rmse": round(_rmse(x_nomem), 6),
            },
            "Reduced_FiniteHistory_ARX": {
                "retained_state_dim": int(nx),
                "history_len": int(arx_lags),
                "repr_bytes": int(16 + 4 * w_arx.size),
                "memory_buffer_bytes": int(8 * arx_lags * nx),
                "horizon_rmse": round(_rmse(x_arx), 6),
            },
            "Reduced_FIR_MemoryKernel": {
                "retained_state_dim": int(nx),
                "history_len": int(fir_lags),
                "repr_bytes": int(16 + 4 * (nx * nx + fir_lags * nx * nx)),
                "memory_buffer_bytes": int(8 * fir_lags * nx),
                "horizon_rmse": round(_rmse(x_fir), 6),
            },
            "Reduced_RationalResolvent_AuxModes": {
                "retained_state_dim": int(nx + r_eff),
                "history_len": 0,
                "repr_bytes": int(16 + 4 * (nx * nx + r_eff * r_eff + r_eff * nx + nx * r_eff)),
                "memory_buffer_bytes": 0,
                "horizon_rmse": round(_rmse(m_red_cts_approx), 6),
                "bath_hsv": [round(float(v), 6) for v in bt_bath["hankel_singular_values"]],
            },
        },
    }


# ==============================================================================
# 4. Koopman Observable Closure & Dictionary Calculus (§8)
# ==============================================================================


def lift_koopman_observables(x_pts: np.ndarray, dict_kind: str) -> np.ndarray:
    """Lift state vectors `X in R^{N x d}` into observable dictionary `Psi(X) in R^{N x M}`.
    First `d` columns of non-delay dictionaries are ALWAYS the identity coordinates `x`
    so state readout is exact projection `C = [I_d, 0]`."""
    x = np.asarray(x_pts, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n_pts, d = x.shape

    if dict_kind == "linear_dmd":
        return np.column_stack([x, np.ones(n_pts)])

    if dict_kind == "exact_3d_invariant":
        # For x_{k+1, 1} = a * x_{k, 1}, x_{k+1, 2} = b * x_{k, 2} + c * x_{k, 1}^2:
        assert d >= 2
        return np.column_stack([x[:, 0], x[:, 1], x[:, 0] ** 2])

    if dict_kind == "poly_deg4":
        cols = [x[:, j] for j in range(d)] + [np.ones(n_pts)]
        for deg in range(2, 5):
            for j in range(d):
                cols.append(x[:, j] ** deg)
        if d >= 2:
            cols.append(x[:, 0] * x[:, 1])
            cols.append((x[:, 0] ** 2) * x[:, 1])
            cols.append(x[:, 0] * (x[:, 1] ** 2))
        return np.column_stack(cols)

    if dict_kind == "poly_deg8":
        cols = [x[:, j] for j in range(d)] + [np.ones(n_pts)]
        for deg in range(2, 9):
            for j in range(d):
                cols.append(x[:, j] ** deg)
        return np.column_stack(cols)

    if dict_kind == "fourier_trig":
        cols = [x[:, j] for j in range(d)] + [np.ones(n_pts)]
        for freq in range(1, 5):
            for j in range(d):
                cols.append(np.sin(freq * math.pi * x[:, j]))
                cols.append(np.cos(freq * math.pi * x[:, j]))
        return np.column_stack(cols)

    if dict_kind == "rational_dict":
        cols = [x[:, j] for j in range(d)] + [np.ones(n_pts)]
        for j in range(d):
            cols.append(x[:, j] / (1.0 + x[:, j] ** 2))
            cols.append(1.0 / (1.0 + x[:, j] ** 2))
            cols.append((x[:, j] ** 2) / (1.0 + 4.0 * (x[:, j] ** 2)))
        return np.column_stack(cols)

    if dict_kind == "mixed_math_ir":
        cols = [x[:, j] for j in range(d)] + [np.ones(n_pts)]
        for j in range(d):
            cols.append(x[:, j] ** 2)
            cols.append(x[:, j] * (1.0 - x[:, j]))
            cols.append(np.sin(x[:, j]))
            cols.append(np.cos(x[:, j]))
        if d >= 2:
            cols.append(x[:, 0] * x[:, 1])
        if d >= 3:
            cols.append(x[:, 0] * x[:, 2])
            cols.append(x[:, 0] * x[:, 1])
        return np.column_stack(cols)

    raise ValueError(f"Unknown Koopman dictionary {dict_kind}")


def fit_edmd_koopman_and_diagnose(
    x_curr: np.ndarray,
    x_next: np.ndarray,
    dict_kind: str,
    x_test_traj: np.ndarray,
    ridge: float = 1e-9,
) -> dict[str, Any]:
    """Fit finite-dimensional Koopman approximation `Psi(x_{k+1}) ≈ Psi(x_k) @ K_T`
    via ridge-stabilized EDMD, measure closure defect, spectral radius / spurious
    eigenvalues, and compare multi-step linear rollout in observable space
    (`psi_{k+1} = psi_k @ K_T`, WITHOUT re-lifting!) against true `x_test_traj`."""
    t0 = time.perf_counter()
    xc = np.asarray(x_curr, dtype=np.float64)
    xn = np.asarray(x_next, dtype=np.float64)
    xt = np.asarray(x_test_traj, dtype=np.float64)
    if xc.ndim == 1:
        xc = xc[:, None]
        xn = xn[:, None]
        xt = xt[:, None]
    d = xc.shape[1]

    psi_c = lift_koopman_observables(xc, dict_kind)
    psi_n = lift_koopman_observables(xn, dict_kind)
    m_obs = psi_c.shape[1]

    gram = psi_c.T @ psi_c + ridge * np.eye(m_obs)
    k_t = np.linalg.solve(gram, psi_c.T @ psi_n)  # Psi_next ≈ Psi_curr @ K_T

    pred_n = psi_c @ k_t
    closure_defect = float(np.linalg.norm(psi_n - pred_n, ord="fro") / max(float(np.linalg.norm(psi_n, ord="fro")), 1e-30))
    one_step_state_rmse = float(np.sqrt(np.mean((pred_n[:, :d] - xn) ** 2)))

    eigs = np.linalg.eigvals(k_t.T)
    spec_rad = float(np.max(np.abs(eigs)))
    cond_psi = float(np.linalg.cond(psi_c))

    # Multi-step PURE LINEAR rollout in lifted space (`psi_k = psi_0 @ K_T^k`):
    horizon = len(xt) - 1
    psi_cur = lift_koopman_observables(xt[0:1], dict_kind)[0]
    rollout = np.zeros_like(xt)
    rollout[0] = xt[0]
    for step in range(horizon):
        psi_cur = psi_cur @ k_t
        if not np.all(np.isfinite(psi_cur)) or float(np.max(np.abs(psi_cur))) > 1e8:
            rollout[step + 1 :] = np.nan
            break
        rollout[step + 1] = psi_cur[:d]

    fit_us = (time.perf_counter() - t0) * 1e6
    step5_idx = min(5, horizon)
    step20_idx = min(20, horizon)
    rmse_5 = float(np.sqrt(np.mean((rollout[1 : step5_idx + 1] - xt[1 : step5_idx + 1]) ** 2))) if np.all(np.isfinite(rollout[: step5_idx + 1])) else float("inf")
    rmse_20 = float(np.sqrt(np.mean((rollout[1 : step20_idx + 1] - xt[1 : step20_idx + 1]) ** 2))) if np.all(np.isfinite(rollout[: step20_idx + 1])) else float("inf")

    return {
        "dict_kind": dict_kind,
        "basis_dim": int(m_obs),
        "closure_rel_defect": round(closure_defect, 8),
        "one_step_state_rmse": round(one_step_state_rmse, 8),
        "multi_step_5_rmse": round(rmse_5, 8) if math.isfinite(rmse_5) else 1e9,
        "multi_step_20_rmse": round(rmse_20, 8) if math.isfinite(rmse_20) else 1e9,
        "spectral_radius": round(spec_rad, 6),
        "n_unstable_spurious_eigs_gt_1p01": int(np.sum(np.abs(eigs) > 1.01)),
        "dictionary_cond2": round(min(cond_psi, 1e18), 4),
        "repr_bytes_fp32": int(16 + 4 * m_obs * m_obs),
        "fit_wall_us": round(fit_us, 2),
    }
