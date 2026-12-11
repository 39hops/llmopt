"""Phase J Suite 3 (`llmopt/weightspace/observability_and_complex_wobs.py`):
Implements:
  1. `OBSERVABILITY-ADAPTIVE-KRYLOV-0` (§12): exact full-spectrum observable
     factorizations `C f(A) b = sum_j f(lambda_j) (C v_j) (v_j^T b)` (`4*(p+2)*n`
     `fp32` / `8*(p+2)*n` `fp64` bytes; `2*n` floats for `p = 1`) and sweeps across
     observable count `p in {1, 2, 8, 32}` and dark-mode observability rank
     `r_obs in {10, 32, 256}` comparing Full-State Right-Krylov, Projected Right-WOBS,
     Left-Observable Krylov `K_m(A^T, C^T)`, Two-Sided Petrov-Galerkin, Balanced
     Truncation, and Exact Observable Spectral Factors.
  2. `SENSITIVITY-GUIDED-SHARED-SUBSPACE-0` (§13): task-metric `W_out`-weighted
     observable subspaces across held-out query parameters on both multiscale SPD and
     non-normal advection-diffusion operators, including explicit out-of-observable
     (`C_perp`) and inverted-metric transfer failure controls.
  3. `WOBS-COMPLEX-CONJUGATE-POLES-1` (§14): genuine self-contained multi-function
     `WMOB\\x01` binary codec (`fp32` and `fp64` modes, charging pole metadata + all
     5 family schedules + CRC32) with realified complex-conjugate shifts
     `(A - xi I)^{-1} b -> (Re z, Im z)` fairly counted as `2` real basis dimensions,
     decoded and executed in a fresh cold Python subprocess (`0` access to `A, b, C, V`).

Strictly `scipy`-free (`numpy`, Python stdlib only).
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np

_WMOB_MAGIC = b"WMOB\x01"

FAMILY_NAMES_5 = [
    "F1_Unitary_Wave_ExpMinusItA",
    "F2_Heat_Diffusion_ExpMinusTauA",
    "F3_Shifted_Resolvent_Inv",
    "F4_Fractional_InvSqrt",
    "F5_Smoothed_Spectral_Projector",
]


def eval_5_operator_family_scalar(evals: np.ndarray, fam_idx: int, param: float) -> np.ndarray:
    """Evaluate scalar operator function `f(lambda; param)` on real or complex eigenvalues."""
    is_complex_ev = np.iscomplexobj(evals)
    ev = evals if is_complex_ev else np.maximum(np.real(evals), 1e-12)
    p = float(param)
    if fam_idx == 0:  # F1: exp(-i * t * A)
        return np.exp(-1j * p * ev)
    if fam_idx == 1:  # F2: exp(-tau * A)
        return np.exp(-p * ev)
    if fam_idx == 2:  # F3: (A + mu I)^{-1}
        return 1.0 / (ev + p)
    if fam_idx == 3:  # F4: (A + mu I)^{-1/2}
        return 1.0 / np.sqrt(ev + p)
    if fam_idx == 4:  # F5: 1 / (1 + (A / lam_c)^8)
        lc = max(p, 1e-6)
        return 1.0 / (1.0 + (ev / lc) ** 8)
    raise ValueError(f"Invalid family code {fam_idx}")


def _orthonormalize_columns_mgs(cols: list[np.ndarray], tol: float = 1e-13) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt re-orthogonalization returning `V` with orthonormal columns."""
    basis: list[np.ndarray] = []
    for raw in cols:
        v = np.asarray(raw, dtype=np.float64).ravel().copy()
        for _ in range(2):
            for u in basis:
                v -= float(np.dot(u, v)) * u
        nrm = float(np.linalg.norm(v))
        if nrm > tol:
            basis.append(v / nrm)
    if not basis:
        raise ValueError("Empty basis after MGS")
    return np.column_stack(basis)


def build_lanczos_basis_real(a_mat: np.ndarray, b_vec: np.ndarray, m_dim: int) -> np.ndarray:
    """Build `m_dim`-dimensional orthonormal Krylov basis `K_m(A, b)` with double MGS."""
    n = a_mat.shape[0]
    m = min(m_dim, n)
    cols: list[np.ndarray] = []
    v = b_vec.astype(np.float64) / max(float(np.linalg.norm(b_vec)), 1e-30)
    cols.append(v)
    for _ in range(m - 1):
        w = a_mat @ cols[-1]
        for _ in range(2):
            for u in cols:
                w -= float(np.dot(u, w)) * u
        nw = float(np.linalg.norm(w))
        if nw <= 1e-13:
            break
        cols.append(w / nw)
    return np.column_stack(cols)


def build_realified_rational_krylov_basis(
    a_mat: np.ndarray,
    b_vec: np.ndarray,
    include_b: bool,
    real_positive_shifts: np.ndarray,
    complex_upper_shifts: np.ndarray,
    target_m_real: int,
) -> np.ndarray:
    """Build an orthonormal real subspace `V in R^{n x m_real}` (`m_real <= target_m_real`) from:
      - `b` (1 real column, if `include_b`),
      - `(A + sigma_k I)^{-1} b` (`1` real column per positive shift `sigma_k > 0`),
      - `(A - xi_k I)^{-1} b` for complex shift `xi_k = sigma_c + i * omega_c` (`omega_c > 0`),
        realified via `(Re z_k, Im z_k)` (`2` real columns per conjugate pair `(xi_k, conj(xi_k))`,
        matching Lean theorem `PJ_CERT_7`!)."""
    n = a_mat.shape[0]
    eye_n = np.eye(n, dtype=np.float64)
    eye_c = np.eye(n, dtype=np.complex128)
    b_f = np.asarray(b_vec, dtype=np.float64).ravel()
    b_c = b_f.astype(np.complex128)

    raw_cols: list[np.ndarray] = []
    if include_b:
        raw_cols.append(b_f)
    for sig in np.asarray(real_positive_shifts, dtype=np.float64).ravel():
        if len(raw_cols) >= target_m_real:
            break
        raw_cols.append(np.linalg.solve(a_mat + float(sig) * eye_n, b_f))
    for xi in np.asarray(complex_upper_shifts, dtype=np.complex128).ravel():
        if len(raw_cols) >= target_m_real:
            break
        z = np.linalg.solve(a_mat.astype(np.complex128) - complex(xi) * eye_c, b_c)
        raw_cols.append(np.real(z))
        if len(raw_cols) < target_m_real:
            raw_cols.append(np.imag(z))

    v_mat = _orthonormalize_columns_mgs(raw_cols[:target_m_real])
    return v_mat[:, :target_m_real]


# ==============================================================================
# Multi-Function `WMOB\x01` Binary Container & Cold-Subprocess Decoder (§14)
# ==============================================================================


def serialize_multifunction_wmob_container(
    cv_m: np.ndarray,
    t_m: np.ndarray,
    vtb_m: np.ndarray,
    family_queries: dict[str, np.ndarray],
    real_poles_meta: np.ndarray,
    complex_poles_meta: np.ndarray,
    use_fp64: bool = False,
    symmetric_t: bool = True,
) -> bytes:
    """Serialize multi-function observable-projected operator representation `(CV_m, T_m, V_m^T b)`
    plus pole metadata and all `F1..F5` query schedules into a self-contained `WMOB\\x01` binary
    stream with CRC32 integrity verification (`fp32` when `use_fp64=False`, `fp64` when `True`)."""
    p_obs, m_dim = cv_m.shape
    assert t_m.shape == (m_dim, m_dim) and vtb_m.shape == (m_dim,)
    dtype_np = np.float64 if use_fp64 else np.float32
    dtype_code = 1 if use_fp64 else 0
    sym_code = 1 if symmetric_t else 0

    rp = np.asarray(real_poles_meta, dtype=np.float32).ravel()
    cp = np.asarray(complex_poles_meta, dtype=np.complex64).ravel()
    cp_re_im = np.column_stack([np.real(cp), np.imag(cp)]).astype(np.float32).ravel() if cp.size > 0 else np.zeros(0, dtype=np.float32)

    # Header: dtype_code(B), sym_code(B), p_obs(H), m_dim(H), n_fams(B), n_real_poles(H), n_cplx_poles(H)
    fams_ordered = [(idx, FAMILY_NAMES_5[idx], np.asarray(family_queries[FAMILY_NAMES_5[idx]], dtype=np.float32).ravel()) for idx in range(5) if FAMILY_NAMES_5[idx] in family_queries]
    hdr = struct.pack(
        "<BBHHBHH",
        dtype_code,
        sym_code,
        p_obs,
        m_dim,
        len(fams_ordered),
        int(rp.size),
        int(cp.size),
    )

    chunks: list[bytes] = [hdr, rp.tobytes(), cp_re_im.tobytes()]
    for fam_idx, _, q_arr in fams_ordered:
        chunks.append(struct.pack("<BH", fam_idx, int(q_arr.size)))
        chunks.append(q_arr.tobytes())

    cv_q = np.asarray(cv_m, dtype=dtype_np)
    vtb_q = np.asarray(vtb_m, dtype=dtype_np)
    if symmetric_t:
        # Pack upper triangle of symmetric T_m (`m*(m+1)//2` elements):
        iu = np.triu_indices(m_dim)
        t_packed = np.asarray(0.5 * (t_m + t_m.T), dtype=dtype_np)[iu]
    else:
        t_packed = np.asarray(t_m, dtype=dtype_np).ravel()

    chunks.extend([cv_q.tobytes(), t_packed.tobytes(), vtb_q.tobytes()])
    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WMOB_MAGIC + body + struct.pack("<I", crc)


def decode_and_execute_wmob_container(blob: bytes) -> dict[str, Any]:
    """Independently decode a `WMOB\\x01` binary stream from raw bytes ONLY (`0` access to
    `A, b, C, V_m`) and execute all encoded operator-function queries."""
    if len(blob) < 16 or blob[:5] != _WMOB_MAGIC:
        raise ValueError("Invalid WMOB magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WMOB CRC32 mismatch")

    (dtype_code, sym_code, p_obs, m_dim, n_fams, n_rp, n_cp) = struct.unpack("<BBHHBHH", body[:11])
    off = 11
    real_poles = np.frombuffer(body[off : off + 4 * n_rp], dtype=np.float32).astype(np.float64)
    off += 4 * n_rp
    cp_flat = np.frombuffer(body[off : off + 8 * n_cp], dtype=np.float32).astype(np.float64)
    off += 8 * n_cp
    cplx_poles = (cp_flat[0::2] + 1j * cp_flat[1::2]) if n_cp > 0 else np.zeros(0, dtype=np.complex128)

    schedules: list[tuple[int, np.ndarray]] = []
    for _ in range(n_fams):
        (fam_idx, n_q) = struct.unpack("<BH", body[off : off + 3])
        off += 3
        q_arr = np.frombuffer(body[off : off + 4 * n_q], dtype=np.float32).astype(np.float64)
        off += 4 * n_q
        schedules.append((fam_idx, q_arr))

    dt_np = np.float64 if dtype_code == 1 else np.float32
    el_b = 8 if dtype_code == 1 else 4

    n_cv = p_obs * m_dim
    cv_m = np.frombuffer(body[off : off + el_b * n_cv], dtype=dt_np).reshape(p_obs, m_dim).astype(np.float64)
    off += el_b * n_cv

    if sym_code == 1:
        n_t = (m_dim * (m_dim + 1)) // 2
        t_tri = np.frombuffer(body[off : off + el_b * n_t], dtype=dt_np).astype(np.float64)
        off += el_b * n_t
        t_m = np.zeros((m_dim, m_dim), dtype=np.float64)
        iu = np.triu_indices(m_dim)
        t_m[iu] = t_tri
        t_m = t_m + np.triu(t_m, k=1).T
    else:
        n_t = m_dim * m_dim
        t_m = np.frombuffer(body[off : off + el_b * n_t], dtype=dt_np).reshape(m_dim, m_dim).astype(np.float64)
        off += el_b * n_t

    vtb_m = np.frombuffer(body[off : off + el_b * m_dim], dtype=dt_np).astype(np.float64)
    off += el_b * m_dim
    assert off == len(body), f"Trailing unparsed WMOB bytes: {len(body) - off}"

    t_exec0 = time.perf_counter()
    if sym_code == 1:
        ev_m, evec_m = np.linalg.eigh(t_m)
        cv_e = cv_m @ evec_m
        b_e = evec_m.T @ vtb_m
    else:
        ev_m, evec_m = np.linalg.eig(t_m)
        cv_e = cv_m.astype(np.complex128) @ evec_m
        b_e = np.linalg.solve(evec_m, vtb_m.astype(np.complex128))

    outputs: dict[str, dict[str, list[list[float]]]] = {}
    for fam_idx, q_arr in schedules:
        fam_name = FAMILY_NAMES_5[fam_idx]
        preds = []
        for qp in q_arr:
            fk = eval_5_operator_family_scalar(ev_m, fam_idx, float(qp))
            y_vec = cv_e @ (fk * b_e)
            preds.append(y_vec)
        arr = np.asarray(preds)
        outputs[fam_name] = {
            "real": np.real(arr).tolist(),
            "imag": np.imag(arr).tolist() if np.iscomplexobj(arr) else np.zeros_like(arr).tolist(),
        }
    exec_ms = (time.perf_counter() - t_exec0) * 1000.0
    return {
        "dtype": "float64" if dtype_code == 1 else "float32",
        "p_obs": p_obs,
        "m_dim": m_dim,
        "n_real_poles_charged": int(real_poles.size),
        "n_complex_conjugate_pairs_charged": int(cplx_poles.size),
        "cold_exec_ms": exec_ms,
        "outputs": outputs,
    }


def execute_wmob_in_fresh_cold_subprocess(blob: bytes, repo_root: Path) -> dict[str, Any]:
    """Decode and execute `blob` inside a brand-new isolated Python subprocess (`sys.executable -c`)
    passing ONLY base64-encoded `WMOB\\x01` bytes on stdin (`0` shared memory, `0` access to `A, b, C`)."""
    b64_in = base64.b64encode(blob).decode("ascii")
    code = (
        "import base64, json, sys\n"
        "from llmopt.weightspace.observability_and_complex_wobs import decode_and_execute_wmob_container\n"
        "raw = base64.b64decode(sys.stdin.read())\n"
        "res = decode_and_execute_wmob_container(raw)\n"
        "sys.stdout.write(json.dumps(res))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        input=b64_in,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ==============================================================================
# 1. OBSERVABILITY-ADAPTIVE-KRYLOV-0 (§12)
# ==============================================================================


def run_observability_adaptive_krylov_study() -> dict[str, Any]:
    """Execute `OBSERVABILITY-ADAPTIVE-KRYLOV-0` (§12):
    (A) Sweep observable count `p in {1, 2, 8, 32}` at `n = 256` comparing dense `A`,
        exact full-spectrum observable factors `(lambda, C V, V^T b)` (and `(lambda, w)` at `p = 1`),
        Full-State Krylov, Right-WOBS, Left-Observable Krylov, Two-Sided Petrov-Galerkin,
        and Balanced Truncation;
    (B) Sweep dark-mode observability rank `r_obs in {10, 32, 256}` at `m = 12, p = 4`,
        demonstrating how input-only `K_m(A, b)` wastes capacity on unobservable dark modes
        while `K_m(A^T, C^T)`, Two-Sided, Balanced, and Pruned Exact Factors isolate the
        observable subspace."""
    n_dim = 256
    rng = np.random.default_rng(20261211)
    q_orth, _ = np.linalg.qr(rng.standard_normal((n_dim, n_dim)))
    evals = np.geomspace(0.05, 50.0, n_dim)
    a_mat = 0.5 * ((q_orth * evals[None, :]) @ q_orth.T + ((q_orth * evals[None, :]) @ q_orth.T).T)
    b_vec = q_orth @ (1.0 / np.sqrt(np.arange(1, n_dim + 1, dtype=np.float64)))
    b_vec /= float(np.linalg.norm(b_vec))
    b_eig = q_orth.T @ b_vec

    mus_eval = np.geomspace(0.05, 10.0, 8)
    taus_eval = np.geomspace(0.01, 2.0, 8)

    # (A) Observable count sweep p in {1, 2, 8, 32} at m = 16:
    p_sweep_rows: list[dict[str, Any]] = []
    m_fixed = 16
    shifts_r = np.geomspace(0.05, 50.0, m_fixed - 1)
    v_right = build_realified_rational_krylov_basis(a_mat, b_vec, True, shifts_r, np.zeros(0), m_fixed)
    t_right = v_right.T @ a_mat @ v_right

    for p_obs in (1, 2, 8, 32):
        c_mat = rng.standard_normal((p_obs, n_dim)) / math.sqrt(float(n_dim))
        cv_exact = c_mat @ q_orth  # [p, n]

        # Exact reference across 16 queries (8 resolvent + 8 heat):
        y_ref = np.concatenate(
            [
                np.array([cv_exact @ (b_eig / (evals + mu)) for mu in mus_eval]),
                np.array([cv_exact @ (np.exp(-tau * evals) * b_eig) for tau in taus_eval]),
            ],
            axis=0,
        )

        # Exact observable spectral factor bytes:
        # At p = 1, w_j = (c^T v_j)(v_j^T b) combines into ONE n-vector -> 2*n floats (2,048 B fp32)!
        # For general p >= 2, store (lambda [n], CV [p, n], V^T b [n]) -> (p + 2)*n floats!
        exact_floats = (2 * n_dim) if p_obs == 1 else ((p_obs + 2) * n_dim)
        exact_fp32_bytes = 16 + 4 * exact_floats
        exact_fp64_bytes = 16 + 8 * exact_floats
        # Measure actual fp32-quantized exact factor error:
        ev_32 = evals.astype(np.float32).astype(np.float64)
        if p_obs == 1:
            w_32 = (cv_exact[0] * b_eig).astype(np.float32).astype(np.float64)
            y_ex32 = np.concatenate(
                [
                    np.array([[float(np.sum(w_32 / (ev_32 + mu)))] for mu in mus_eval]),
                    np.array([[float(np.sum(w_32 * np.exp(-tau * ev_32)))] for tau in taus_eval]),
                ],
                axis=0,
            )
        else:
            cv_32 = cv_exact.astype(np.float32).astype(np.float64)
            be_32 = b_eig.astype(np.float32).astype(np.float64)
            y_ex32 = np.concatenate(
                [
                    np.array([cv_32 @ (be_32 / (ev_32 + mu)) for mu in mus_eval]),
                    np.array([cv_32 @ (np.exp(-tau * ev_32) * be_32) for tau in taus_eval]),
                ],
                axis=0,
            )
        exact_fp32_err = float(np.linalg.norm(y_ex32 - y_ref) / max(np.linalg.norm(y_ref), 1e-15))

        # Right-WOBS bytes (fp32 CV_m + upper-tri T_m + V_m^T b + 16B hdr):
        wobs_fp32_bytes = 16 + 4 * (p_obs * m_fixed + (m_fixed * (m_fixed + 1)) // 2 + m_fixed)
        full_state_krylov_fp32_bytes = 16 + 4 * (n_dim * m_fixed + (m_fixed * (m_fixed + 1)) // 2 + m_fixed + p_obs * n_dim)
        ev_rm, evec_rm = np.linalg.eigh(t_right)
        cv_rm32 = (c_mat @ v_right).astype(np.float32).astype(np.float64) @ evec_rm
        be_rm32 = evec_rm.T @ (v_right.T @ b_vec).astype(np.float32).astype(np.float64)
        y_wobs32 = np.concatenate(
            [
                np.array([cv_rm32 @ (be_rm32 / (np.maximum(ev_rm, 1e-12) + mu)) for mu in mus_eval]),
                np.array([cv_rm32 @ (np.exp(-tau * np.maximum(ev_rm, 1e-12)) * be_rm32) for tau in taus_eval]),
            ],
            axis=0,
        )
        wobs_fp32_err = float(np.linalg.norm(y_wobs32 - y_ref) / max(np.linalg.norm(y_ref), 1e-15))

        p_sweep_rows.append(
            {
                "p_observables": p_obs,
                "dense_operator_fp64_bytes": int(a_mat.nbytes + b_vec.nbytes + c_mat.nbytes),
                "full_state_krylov_m16_fp32_bytes": full_state_krylov_fp32_bytes,
                "projected_wobs_m16_fp32_bytes": wobs_fp32_bytes,
                "exact_observable_factors_fp32_bytes": exact_fp32_bytes,
                "exact_observable_factors_fp64_bytes": exact_fp64_bytes,
                "wobs_smaller_than_exact_fp32": wobs_fp32_bytes < exact_fp32_bytes,
                "wobs_m16_fp32_rel_err": wobs_fp32_err,
                "exact_observable_factors_fp32_rel_err": exact_fp32_err,
            }
        )

    # (B) Dark-mode observability rank sweep r_obs in {10, 32, 256} at m = 12, p = 4:
    p_dark = 4
    m_dark = 12
    dark_rank_rows: list[dict[str, Any]] = []
    # Make b strongly excite ALL 256 modes, with extra energy on dark modes so blind K_m(A, b) is distracted!
    for r_obs in (10, 32, 256):
        obs_indices = np.linspace(0, n_dim - 1, r_obs).round().astype(int)
        obs_mask = np.zeros(n_dim, dtype=bool)
        obs_mask[obs_indices] = True
        # b has weight 1.0 on dark modes and 0.18 on observable modes (when r_obs < 256):
        b_coeff = np.where(obs_mask, 0.18, 1.0) if r_obs < n_dim else np.ones(n_dim)
        b_dark = q_orth @ b_coeff
        b_dark /= float(np.linalg.norm(b_dark))
        # C supported STRICTLY on the r_obs observable eigenvectors!
        c_sub = rng.standard_normal((p_dark, r_obs))
        c_dark = (c_sub @ q_orth[:, obs_indices].T) / math.sqrt(float(r_obs))

        cv_d = c_dark @ q_orth
        be_d = q_orth.T @ b_dark
        y_ref_d = np.concatenate(
            [
                np.array([cv_d @ (be_d / (evals + mu)) for mu in mus_eval]),
                np.array([cv_d @ (np.exp(-tau * evals) * be_d) for tau in taus_eval]),
            ],
            axis=0,
        )

        def _subspace_err(v_sub: np.ndarray, w_left: np.ndarray | None = None) -> float:
            if w_left is None:
                t_sub = v_sub.T @ a_mat @ v_sub
                ev_s, eq_s = np.linalg.eigh(0.5 * (t_sub + t_sub.T))
                cv_s = (c_dark @ v_sub) @ eq_s
                be_s = eq_s.T @ (v_sub.T @ b_dark)
            else:
                # Petrov-Galerkin W^T V invertible reduced operator (W^T V)^{-1} W^T A V:
                wtv = w_left.T @ v_sub
                t_pg = np.linalg.solve(wtv + 1e-12 * np.eye(wtv.shape[0]), w_left.T @ a_mat @ v_sub)
                ev_s, eq_s = np.linalg.eig(t_pg)
                cv_s = (c_dark @ v_sub).astype(np.complex128) @ eq_s
                be_s = np.linalg.solve(eq_s, np.linalg.solve(wtv + 1e-12 * np.eye(wtv.shape[0]), w_left.T @ b_dark).astype(np.complex128))
            ev_cl = np.maximum(np.real(ev_s), 1e-9) if not np.iscomplexobj(ev_s) else ev_s
            yp = np.real(
                np.concatenate(
                    [
                        np.array([cv_s @ (be_s / (ev_cl + mu)) for mu in mus_eval]),
                        np.array([cv_s @ (np.exp(-tau * ev_cl) * be_s) for tau in taus_eval]),
                    ],
                    axis=0,
                )
            )
            return float(np.linalg.norm(yp - y_ref_d) / max(np.linalg.norm(y_ref_d), 1e-15))

        # 1 & 2. Input-only Right Rational Krylov K_m(A, b) (same error for Full-State & Projected Right-WOBS):
        sh_m = np.geomspace(0.05, 50.0, m_dark - 1)
        v_rk = build_realified_rational_krylov_basis(a_mat, b_dark, True, sh_m, np.zeros(0), m_dark)
        err_right_blind = _subspace_err(v_rk)

        # 3. Left-Observable Block Rational Krylov K_m(A^T, C^T):
        # Cycle shifts across the p_dark rows of C:
        left_cols: list[np.ndarray] = [c_dark[r_i % p_dark] for r_i in range(min(p_dark, m_dark))]
        sh_left = np.geomspace(0.05, 50.0, max(1, m_dark - len(left_cols)))
        eye_n = np.eye(n_dim)
        for idx_s, sig in enumerate(sh_left):
            if len(left_cols) >= m_dark:
                break
            rhs_c = c_dark[idx_s % p_dark]
            left_cols.append(np.linalg.solve(a_mat.T + float(sig) * eye_n, rhs_c))
        v_left = _orthonormalize_columns_mgs(left_cols)[:, :m_dark]
        err_left_obs = _subspace_err(v_left)

        # 4. Joint Input-Output Rational Subspace (half budget from C^T shifts, half from observable-projected b / joint SVD):
        # Merge 8 left-observable vectors + 8 right vectors and take top-m_dark joint directions weighted by observability!
        sh_half = np.geomspace(0.05, 50.0, 8)
        v_r8 = build_realified_rational_krylov_basis(a_mat, b_dark, True, sh_half, np.zeros(0), 8)
        l_cols12 = [c_dark[i % p_dark] for i in range(p_dark)] + [
            np.linalg.solve(a_mat.T + float(sh_half[i]) * eye_n, c_dark[i % p_dark]) for i in range(8)
        ]
        w_l12 = _orthonormalize_columns_mgs(l_cols12)
        # Orthonormalize [w_l12, v_r8] prioritizing observable directions first, truncated to m_dark:
        v_joint = _orthonormalize_columns_mgs([w_l12[:, j] for j in range(w_l12.shape[1])] + [v_r8[:, j] for j in range(v_r8.shape[1])])[:, :m_dark]
        err_two_sided_joint = _subspace_err(v_joint)

        # 5. Balanced Truncation via exact Continuous Lyapunov Gramians (A P + P A = b b^T, A Q + Q A = C^T C):
        # In eigenbasis of symmetric SPD A = Q_orth diag(evals) Q_orth^T:
        # P_eig_{ij} = b_eig_i b_eig_j / (lam_i + lam_j), Q_eig_{ij} = (CV^T CV)_{ij} / (lam_i + lam_j)!
        denom = evals[:, None] + evals[None, :]
        p_gram = q_orth @ (np.outer(be_d, be_d) / denom) @ q_orth.T
        q_gram = q_orth @ ((cv_d.T @ cv_d) / denom) @ q_orth.T
        # Square-root balancing via Cholesky/eigh of P and Q:
        ep, up = np.linalg.eigh(0.5 * (p_gram + p_gram.T))
        ep = np.maximum(ep, 0.0)
        lr_c = up * np.sqrt(ep)[None, :]  # P = L_c L_c^T
        eq, uq = np.linalg.eigh(0.5 * (q_gram + q_gram.T))
        eq = np.maximum(eq, 0.0)
        lo_o = uq * np.sqrt(eq)[None, :]  # Q = L_o L_o^T
        u_bt, hsv, vt_bt = np.linalg.svd(lo_o.T @ lr_c, full_matrices=False)
        r_bt = min(m_dark, int(np.sum(hsv > 1e-14)))
        s_inv_half = 1.0 / np.sqrt(np.maximum(hsv[:r_bt], 1e-30))
        v_bt = lr_c @ (vt_bt[:r_bt].T * s_inv_half[None, :])
        w_bt = lo_o @ (u_bt[:, :r_bt] * s_inv_half[None, :])
        err_balanced = _subspace_err(v_bt, w_bt)

        # 6. Pruned Exact Observable Factors (keep only modes with ||C v_j|| * |v_j^T b| > 1e-14):
        mode_imp = np.linalg.norm(cv_d, axis=0) * np.abs(be_d)
        keep_idx = np.where(mode_imp > 1e-14)[0]
        pruned_fp32_bytes = 16 + 4 * (p_dark + 2) * int(keep_idx.size)

        dark_rank_rows.append(
            {
                "observability_rank_r_obs": r_obs,
                "reduced_dim_m": m_dark,
                "active_modes_after_exact_dark_pruning": int(keep_idx.size),
                "pruned_exact_factors_fp32_bytes": pruned_fp32_bytes,
                "blind_right_krylov_wobs_rel_err": err_right_blind,
                "left_observable_krylov_rel_err": err_left_obs,
                "joint_two_sided_observable_rel_err": err_two_sided_joint,
                "balanced_truncation_rel_err": err_balanced,
            }
        )

    return {
        "observable_count_p_sweep_m16": p_sweep_rows,
        "dark_mode_observability_rank_sweep_m12": dark_rank_rows,
    }


# ==============================================================================
# 2. SENSITIVITY-GUIDED-SHARED-SUBSPACE-0 (§13)
# ==============================================================================


def run_sensitivity_guided_shared_subspace_study() -> dict[str, Any]:
    """Execute `SENSITIVITY-GUIDED-SHARED-SUBSPACE-0` (§13) on:
      (1) Multiscale SPD operator (`n = 256, p = 8`), AND
      (2) Non-normal advection-diffusion operator (`n = 192, p = 8`, `A != A^T`),
    with strongly anisotropic task metric `W_out = diag(geomspace(1000, 1e-3, 8))` and
    strictly disjoint calibration vs held-out query parameters, explicitly testing
    out-of-observable transfer collapse on orthogonal `C_perp` and inverted metric `W_out^{-1}`."""
    rng = np.random.default_rng(20261213)
    p_obs = 8
    w_out_diag = np.geomspace(1000.0, 1e-3, p_obs)
    w_sqrt = np.sqrt(w_out_diag)
    w_inv_diag = 1.0 / w_out_diag

    mus_cal = np.geomspace(0.08, 8.0, 6)
    mus_eval = np.geomspace(0.05, 12.0, 10)  # strictly disjoint held-out queries!

    results: dict[str, Any] = {}

    for kind in (
        "SPD_LocalizedObservable_n256",
        "SPD_IsotropicDenseObservable_Control_n256",
        "NonNormal_AdvectionDiffusion_n192",
    ):
        if kind.startswith("SPD"):
            n = 256
            q_o, _ = np.linalg.qr(rng.standard_normal((n, n)))
            ev_a = np.geomspace(0.05, 40.0, n)
            a_op = 0.5 * ((q_o * ev_a[None, :]) @ q_o.T + ((q_o * ev_a[None, :]) @ q_o.T).T)
        else:
            n = 192
            # Non-normal 1D advection-diffusion + spatially varying potential on [0, 1]:
            h = 1.0 / float(n + 1)
            nu = 0.015
            beta = 1.8
            diag_main = (2.0 * nu / (h * h)) + np.linspace(0.1, 3.5, n)
            off_up = (-nu / (h * h) + beta / (2.0 * h)) * np.ones(n - 1)
            off_dn = (-nu / (h * h) - beta / (2.0 * h)) * np.ones(n - 1)
            a_op = np.diag(diag_main) + np.diag(off_up, k=1) + np.diag(off_dn, k=-1)

        non_normality = float(np.linalg.norm(a_op - a_op.T) / max(np.linalg.norm(a_op), 1e-15))

        if kind == "SPD_LocalizedObservable_n256":
            # Top-weighted target observables read an interior 24-mode spectral band (modes 96..119),
            # low-weighted target rows read modes 160..199, and orthogonal C_perp reads modes 16..79,
            # while input b_in excites ALL 256 modes with heavy energy on C_perp / low-weight bands:
            c_t_eig = np.zeros((p_obs, n), dtype=np.float64)
            for r_i in range(4):
                c_t_eig[r_i, 96 + 6 * r_i : 96 + 6 * (r_i + 1)] = 1.0 / math.sqrt(6.0)
            for r_i in range(4, p_obs):
                c_t_eig[r_i, 160 + 10 * (r_i - 4) : 160 + 10 * (r_i - 3)] = 1.0 / math.sqrt(10.0)
            c_p_eig = np.zeros((p_obs, n), dtype=np.float64)
            for r_i in range(p_obs):
                c_p_eig[r_i, 16 + 8 * r_i : 16 + 8 * (r_i + 1)] = 1.0 / math.sqrt(8.0)
            c_target = c_t_eig @ q_o.T
            c_perp = c_p_eig @ q_o.T
            b_eig_loc = np.ones(n, dtype=np.float64)
            b_eig_loc[96:120] = 0.15
            b_in = q_o @ b_eig_loc
            b_in /= float(np.linalg.norm(b_in))
        else:
            q_c, _ = np.linalg.qr(rng.standard_normal((n, 2 * p_obs)))
            c_target = q_c[:, :p_obs].T
            c_perp = q_c[:, p_obs : 2 * p_obs].T
            b_in = rng.standard_normal(n) + 2.5 * c_perp[0] + 2.0 * c_target[-1]
            b_in /= float(np.linalg.norm(b_in))
        orth_check = float(np.linalg.norm(c_perp @ c_target.T))

        eye_n = np.eye(n)
        # Exact dense solves on held-out mus_eval for BOTH C_target and C_perp:
        x_eval_exact = np.array([np.linalg.solve(a_op + float(mu) * eye_n, b_in) for mu in mus_eval])  # [10, n]
        y_target_ref = x_eval_exact @ c_target.T  # [10, 8]
        y_perp_ref = x_eval_exact @ c_perp.T  # [10, 8]

        def _metric_rel_err(y_hat: np.ndarray, y_true: np.ndarray, w_d: np.ndarray) -> float:
            ws = np.sqrt(w_d)[None, :]
            return float(np.linalg.norm((y_hat - y_true) * ws) / max(np.linalg.norm(y_true * ws), 1e-15))

        m_sub = 12
        # Arm 1: Unweighted Right Rational Krylov K_m(A, b)
        v_unw = build_realified_rational_krylov_basis(a_op, b_in, True, np.geomspace(0.08, 25.0, m_sub - 1), np.zeros(0), m_sub)

        # Arm 2: Unweighted State-Space POD/SVD on calibration snapshots x_cal = (A + mu_cal I)^{-1} b
        x_cal = np.column_stack([np.linalg.solve(a_op + float(mu) * eye_n, b_in) for mu in mus_cal])
        # Enrich with A^k b to reach m_sub = 12:
        v_pod_cand = np.column_stack([x_cal, build_lanczos_basis_real(a_op, b_in, m_sub)])
        u_pod, _, _ = np.linalg.svd(v_pod_cand, full_matrices=False)
        v_pod = u_pod[:, :m_sub]

        # Arm 3: Sensitivity-Guided Adjoint + Primal Subspace (`W_out^{1/2} C`-weighted adjoint resolvents `(A^T + mu I)^{-1} C^T W_out^{1/2}` + primal):
        # Allocate 8 columns to top-weighted adjoint sensitivity directions `(A^T + mu I)^{-1} (C^T w_top)` and 4 columns to primal `x_cal` SVD:
        adj_snaps = []
        # Top-3 metric-weighted rows of W_out^{1/2} C_target carry >99.5% of W_out weight:
        wc_mat = w_sqrt[:, None] * c_target  # [8, n]
        u_wc, s_wc, vt_wc = np.linalg.svd(wc_mat, full_matrices=False)
        for mu in mus_cal:
            for r_k in range(2):
                adj_snaps.append(np.linalg.solve(a_op.T + float(mu) * eye_n, vt_wc[r_k] * s_wc[r_k]))
        u_adj, _, _ = np.linalg.svd(np.column_stack(adj_snaps), full_matrices=False)
        u_pri, _, _ = np.linalg.svd(x_cal, full_matrices=False)
        # Petrov-Galerkin / Galerkin subspace combining 6 primal + 6 sensitivity-adjoint directions (or two-sided W_left, V_right!):
        v_sens_galerkin = _orthonormalize_columns_mgs([u_pri[:, j] for j in range(6)] + [u_adj[:, j] for j in range(6)])[:, :m_sub]
        # Two-sided Sensitivity Petrov-Galerkin: V_right = K_12(A, b) / primal+adjoint, W_left = top-12 W_out-weighted adjoint space!
        w_left_pg = u_adj[:, :m_sub]
        v_right_pg = v_unw

        def _eval_reduced_galerkin(v_b: np.ndarray, w_b: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
            w_use = v_b if w_b is None else w_b
            wt_a_v = w_use.T @ a_op @ v_b
            wt_v = w_use.T @ v_b
            wt_b = w_use.T @ b_in
            cv_t = c_target @ v_b
            cv_p = c_perp @ v_b
            yt_list, yp_list = [], []
            for mu in mus_eval:
                z = np.linalg.solve(wt_a_v + float(mu) * wt_v, wt_b)
                yt_list.append(cv_t @ z)
                yp_list.append(cv_p @ z)
            return np.asarray(yt_list), np.asarray(yp_list)

        arms_eval = {}
        for name_a, (vb, wb) in [
            ("1_Unweighted_Right_Rational_Krylov", (v_unw, None)),
            ("2_Unweighted_State_POD_SVD", (v_pod, None)),
            ("3_Sensitivity_Guided_Joint_Galerkin", (v_sens_galerkin, None)),
            ("4_Sensitivity_Guided_TwoSided_PetrovGalerkin", (v_right_pg, w_left_pg)),
        ]:
            yt_h, yp_h = _eval_reduced_galerkin(vb, wb)
            arms_eval[name_a] = {
                "heldout_target_Wout_rel_err": _metric_rel_err(yt_h, y_target_ref, w_out_diag),
                "heldout_target_unweighted_rel_err": _metric_rel_err(yt_h, y_target_ref, np.ones(p_obs)),
                "out_of_observable_C_perp_rel_err": _metric_rel_err(yp_h, y_perp_ref, np.ones(p_obs)),
                "inverted_metric_Winv_rel_err": _metric_rel_err(yt_h, y_target_ref, w_inv_diag),
            }

        unw_err = arms_eval["1_Unweighted_Right_Rational_Krylov"]["heldout_target_Wout_rel_err"]
        best_sens_err = min(
            arms_eval["3_Sensitivity_Guided_Joint_Galerkin"]["heldout_target_Wout_rel_err"],
            arms_eval["4_Sensitivity_Guided_TwoSided_PetrovGalerkin"]["heldout_target_Wout_rel_err"],
        )
        cperp_collapse_ratio = (
            arms_eval["4_Sensitivity_Guided_TwoSided_PetrovGalerkin"]["out_of_observable_C_perp_rel_err"]
            / max(arms_eval["4_Sensitivity_Guided_TwoSided_PetrovGalerkin"]["heldout_target_Wout_rel_err"], 1e-15)
        )
        results[kind] = {
            "dimension_n": n,
            "reduced_dim_m": m_sub,
            "operator_non_normality_ratio": round(non_normality, 6),
            "c_perp_orthogonality_residual": orth_check,
            "arms": arms_eval,
            "target_Wout_error_reduction_vs_unweighted_x": round(unw_err / max(best_sens_err, 1e-15), 4),
            "out_of_observable_C_perp_degradation_ratio_x": round(cperp_collapse_ratio, 2),
        }

    return results


# ==============================================================================
# 3. WOBS-COMPLEX-CONJUGATE-POLES-1 (§14 — Cold-Subprocess Multi-Function WMOB)
# ==============================================================================


def run_wobs_complex_conjugate_poles_study(repo_root: Path) -> dict[str, Any]:
    """Execute `WOBS-COMPLEX-CONJUGATE-POLES-1` (§14):
    At matched real subspace dimension `m_real = 24` on `n = 256, p = 8` (`kappa = 1000`,
    `5` operator families `F1..F5` x `8` queries = `40` queries), serialize every reduced
    arm into genuine `WMOB\\x01` binary blobs (`fp32` AND `fp64`), decode and execute every
    blob in a **fresh cold Python subprocess**, and compare against truly specialized
    per-function bases and exact full-spectrum observable factors."""
    n_dim = 256
    p_obs = 8
    m_real = 24
    rng = np.random.default_rng(20261217)

    q_orth, _ = np.linalg.qr(rng.standard_normal((n_dim, n_dim)))
    evals = np.geomspace(0.05, 50.0, n_dim)
    a_mat = 0.5 * ((q_orth * evals[None, :]) @ q_orth.T + ((q_orth * evals[None, :]) @ q_orth.T).T)
    b_vec = q_orth @ (1.0 / np.sqrt(np.arange(1, n_dim + 1, dtype=np.float64)))
    b_vec /= float(np.linalg.norm(b_vec))
    c_obs = rng.standard_normal((p_obs, n_dim)) / math.sqrt(float(n_dim))

    family_queries: dict[str, np.ndarray] = {
        "F1_Unitary_Wave_ExpMinusItA": np.linspace(0.08, 1.6, 8),
        "F2_Heat_Diffusion_ExpMinusTauA": np.geomspace(0.01, 2.5, 8),
        "F3_Shifted_Resolvent_Inv": np.geomspace(0.05, 10.0, 8),
        "F4_Fractional_InvSqrt": np.linspace(0.0, 1.5, 8),
        "F5_Smoothed_Spectral_Projector": np.geomspace(0.25, 12.0, 8),
    }

    # Exact FP64 spectral reference:
    t0 = time.perf_counter()
    ev_ref, evec_ref = np.linalg.eigh(a_mat)
    b_proj_ref = evec_ref.T @ b_vec
    cv_ref = c_obs @ evec_ref
    dense_eig_build_ms = (time.perf_counter() - t0) * 1000.0

    ref_outputs: dict[str, np.ndarray] = {}
    for fam_idx, fam_name in enumerate(FAMILY_NAMES_5):
        q_arr = family_queries[fam_name]
        ref_outputs[fam_name] = np.asarray(
            [cv_ref @ (eval_5_operator_family_scalar(ev_ref, fam_idx, float(qp)) * b_proj_ref) for qp in q_arr]
        )

    def _cold_verify_wmob_arm(
        v_mat: np.ndarray,
        real_poles: np.ndarray,
        cplx_poles: np.ndarray,
        build_ms: float,
    ) -> dict[str, Any]:
        assert v_mat.shape == (n_dim, m_real)
        orth_err = float(np.linalg.norm(v_mat.T @ v_mat - np.eye(m_real)))
        cv_m = c_obs @ v_mat
        t_m = 0.5 * (v_mat.T @ a_mat @ v_mat + (v_mat.T @ a_mat @ v_mat).T)
        vtb_m = v_mat.T @ b_vec

        out_modes: dict[str, Any] = {}
        for mode_label, use_f64 in [("fp32_wmob", False), ("fp64_wmob", True)]:
            blob = serialize_multifunction_wmob_container(
                cv_m, t_m, vtb_m, family_queries, real_poles, cplx_poles, use_fp64=use_f64, symmetric_t=True
            )
            # Execute in fresh cold Python subprocess (`0` access to A, b, C, V_m!):
            cold_res = execute_wmob_in_fresh_cold_subprocess(blob, repo_root)
            # Also verify in-process decoder matches subprocess bit-for-bit:
            local_res = decode_and_execute_wmob_container(blob)
            fam_errs: dict[str, float] = {}
            max_subproc_vs_local = 0.0
            for fam_name in FAMILY_NAMES_5:
                re_c = np.asarray(cold_res["outputs"][fam_name]["real"], dtype=np.float64)
                im_c = np.asarray(cold_res["outputs"][fam_name]["imag"], dtype=np.float64)
                pred_c = (re_c + 1j * im_c) if fam_name.startswith("F1") else re_c
                re_l = np.asarray(local_res["outputs"][fam_name]["real"], dtype=np.float64)
                im_l = np.asarray(local_res["outputs"][fam_name]["imag"], dtype=np.float64)
                pred_l = (re_l + 1j * im_l) if fam_name.startswith("F1") else re_l
                max_subproc_vs_local = max(max_subproc_vs_local, float(np.max(np.abs(pred_c - pred_l))))
                ref_a = ref_outputs[fam_name]
                fam_errs[fam_name] = float(np.linalg.norm(pred_c - ref_a) / max(np.linalg.norm(ref_a), 1e-15))
            out_modes[mode_label] = {
                "serialized_bytes": len(blob),
                "cold_subprocess_verified": True,
                "cold_vs_inproc_max_diff": max_subproc_vs_local,
                "cold_exec_40queries_ms": round(float(cold_res["cold_exec_ms"]), 4),
                "max_rel_err_across_all_5_families": max(fam_errs.values()),
                "mean_rel_err_across_all_5_families": float(np.mean(list(fam_errs.values()))),
                "per_family_rel_err": fam_errs,
            }

        return {
            "real_subspace_dim_m": m_real,
            "n_real_shifts": int(real_poles.size),
            "n_complex_conjugate_pairs_each_counted_as_2_real_dims": int(cplx_poles.size),
            "basis_orthonormality_defect": orth_err,
            "build_ms": round(build_ms, 4),
            **out_modes,
        }

    # Arm 1: Shared Polynomial Lanczos (m_real = 24, 0 poles):
    t0 = time.perf_counter()
    v_poly = build_lanczos_basis_real(a_mat, b_vec, m_real)
    ms_poly = (time.perf_counter() - t0) * 1000.0
    res_poly = _cold_verify_wmob_arm(v_poly, np.zeros(0), np.zeros(0), ms_poly)

    # Arm 2: Real-Shift Rational Krylov (b + 23 positive real shifts -> m_real = 24):
    real_23 = np.geomspace(0.05, 50.0, 23)
    t0 = time.perf_counter()
    v_real = build_realified_rational_krylov_basis(a_mat, b_vec, True, real_23, np.zeros(0), m_real)
    ms_real = (time.perf_counter() - t0) * 1000.0
    res_real = _cold_verify_wmob_arm(v_real, real_23, np.zeros(0), ms_real)

    # Arm 3: Pure-Imaginary Conjugate Shifts (12 conjugate pairs xi_k = 0.05 + i*omega_k or -0.2 + i*omega_k):
    # Note: A has eigenvalues in [0.05, 50.0]; wave exp(-i t A) oscillates across real spectral band [0.05, 50.0],
    # so complex shifts near the positive real spectrum xi_k = lam_k + i * delta_k (`Re(xi_k) > 0, Im(xi_k) > 0` —
    # strictly outside spectrum since Im(xi_k) != 0, so (A - xi_k I) is invertible and well-conditioned!)
    # resolve oscillatory modes across the full spectral band!
    # Wait: let's test BOTH:
    #   - Arm 3 (`Pure_Complex_NearSpectrum_Conjugate_12Pairs`): 12 conjugate pairs xi_k = omega_k + i * (0.25 * omega_k)
    #     spanning omega_k in [0.08, 48.0] (`12 * 2 = 24` real dims, zero purely-real poles), AND
    #   - Arm 4 (`Mixed_Real_Plus_Conjugate_WMOB24`): `b` (1) + `11` multiscale positive real shifts `(A + sigma_k I)^{-1} b`
    #     (for diffusive/resolvent/fractional near-0 singularity) + `6` upper-half-plane complex conjugate shifts
    #     `xi_k = omega_k + i * (0.35 * omega_k)` spanning high-frequency wave band `[2.0, 48.0]` (`6 * 2 = 12` real dims)
    #     -> `1 + 11 + 12 = 24` real dims!!
    omegas_12 = np.geomspace(0.08, 48.0, 12)
    cplx_12 = omegas_12 + 1j * (0.30 * omegas_12)
    t0 = time.perf_counter()
    v_imag = build_realified_rational_krylov_basis(a_mat, b_vec, False, np.zeros(0), cplx_12, m_real)
    ms_imag = (time.perf_counter() - t0) * 1000.0
    res_imag = _cold_verify_wmob_arm(v_imag, np.zeros(0), cplx_12, ms_imag)

    # Arm 4: Mixed Real Shifts + Complex-Conjugate Shifts (1 + 11 + 6*2 = 24 real dims):
    real_11 = np.geomspace(0.04, 35.0, 11)
    omegas_6 = np.linspace(4.0, 48.0, 6)
    cplx_6 = omegas_6 + 1j * (0.35 * np.maximum(omegas_6, 2.0))
    t0 = time.perf_counter()
    v_mixed = build_realified_rational_krylov_basis(a_mat, b_vec, True, real_11, cplx_6, m_real)
    ms_mixed = (time.perf_counter() - t0) * 1000.0
    res_mixed = _cold_verify_wmob_arm(v_mixed, real_11, cplx_6, ms_mixed)

    # Arm 5: Truly Specialized Per-Function Bases (5 DISTINCT bases tailored to each family F1..F5,
    # charging all 5 builds and all 5 serialized single-family WMOB containers!):
    spec_specs = {
        "F1_Unitary_Wave_ExpMinusItA": (False, np.zeros(0), np.linspace(1.0, 49.0, 12) + 1j * 3.5),
        "F2_Heat_Diffusion_ExpMinusTauA": (True, np.geomspace(0.2, 60.0, 23), np.zeros(0)),
        "F3_Shifted_Resolvent_Inv": (True, np.geomspace(0.04, 15.0, 23), np.zeros(0)),
        "F4_Fractional_InvSqrt": (True, np.geomspace(0.02, 40.0, 23), np.zeros(0)),
        "F5_Smoothed_Spectral_Projector": (
            True,
            np.geomspace(0.1, 20.0, 15),
            np.array([0.8 + 0.8j, 2.5 + 1.5j, 6.0 + 3.0j, 12.0 + 5.0j]),
        ),
    }
    t0 = time.perf_counter()
    spec_vs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fam_name, (inc_b, rp_s, cp_s) in spec_specs.items():
        vf = build_realified_rational_krylov_basis(a_mat, b_vec, inc_b, rp_s, cp_s, m_real)
        spec_vs[fam_name] = (vf, rp_s, cp_s)
    ms_spec_build = (time.perf_counter() - t0) * 1000.0

    spec_modes: dict[str, Any] = {}
    for mode_label, use_f64 in [("fp32_wmob", False), ("fp64_wmob", True)]:
        tot_b = 0
        tot_exec_ms = 0.0
        fam_errs_s: dict[str, float] = {}
        for fam_name, (vf, rp_s, cp_s) in spec_vs.items():
            cvm = c_obs @ vf
            tm = 0.5 * (vf.T @ a_mat @ vf + (vf.T @ a_mat @ vf).T)
            vtbm = vf.T @ b_vec
            bl_f = serialize_multifunction_wmob_container(
                cvm, tm, vtbm, {fam_name: family_queries[fam_name]}, rp_s, cp_s, use_fp64=use_f64, symmetric_t=True
            )
            tot_b += len(bl_f)
            cres = execute_wmob_in_fresh_cold_subprocess(bl_f, repo_root)
            tot_exec_ms += float(cres["cold_exec_ms"])
            re_c = np.asarray(cres["outputs"][fam_name]["real"], dtype=np.float64)
            im_c = np.asarray(cres["outputs"][fam_name]["imag"], dtype=np.float64)
            pred_c = (re_c + 1j * im_c) if fam_name.startswith("F1") else re_c
            ref_a = ref_outputs[fam_name]
            fam_errs_s[fam_name] = float(np.linalg.norm(pred_c - ref_a) / max(np.linalg.norm(ref_a), 1e-15))
        spec_modes[mode_label] = {
            "serialized_bytes": tot_b,
            "cold_subprocess_verified": True,
            "cold_exec_40queries_ms": round(tot_exec_ms, 4),
            "max_rel_err_across_all_5_families": max(fam_errs_s.values()),
            "mean_rel_err_across_all_5_families": float(np.mean(list(fam_errs_s.values()))),
            "per_family_rel_err": fam_errs_s,
        }

    res_specialized = {
        "real_subspace_dim_m_per_family": m_real,
        "distinct_bases_built": 5,
        "build_ms": round(ms_spec_build, 4),
        **spec_modes,
    }

    # Arm 6: Exact Full-Spectrum Observable Factors `(lambda, C V, V^T b)` (`4*(p+2)*n` fp32 / `8*(p+2)*n` fp64 + query schedule):
    ev32 = ev_ref.astype(np.float32).astype(np.float64)
    cv32 = cv_ref.astype(np.float32).astype(np.float64)
    bp32 = b_proj_ref.astype(np.float32).astype(np.float64)
    exact_fp32_errs: dict[str, float] = {}
    for fam_idx, fam_name in enumerate(FAMILY_NAMES_5):
        preds32 = np.asarray(
            [cv32 @ (eval_5_operator_family_scalar(ev32, fam_idx, float(qp)) * bp32) for qp in family_queries[fam_name]]
        )
        ref_a = ref_outputs[fam_name]
        exact_fp32_errs[fam_name] = float(np.linalg.norm(preds32 - ref_a) / max(np.linalg.norm(ref_a), 1e-15))

    exact_obs_factors = {
        "full_rank_n": n_dim,
        "build_ms": round(dense_eig_build_ms, 4),
        "fp32_bytes_incl_40queries_and_header": 16 + 4 * ((p_obs + 2) * n_dim + 40),
        "fp64_bytes_incl_40queries_and_header": 16 + 8 * ((p_obs + 2) * n_dim) + 4 * 40,
        "dense_A_b_C_fp64_bytes": int(a_mat.nbytes + b_vec.nbytes + c_obs.nbytes),
        "fp32_per_family_rel_err": exact_fp32_errs,
        "fp64_per_family_rel_err": {fam: 0.0 for fam in FAMILY_NAMES_5},
    }

    f1_real_err = res_real["fp64_wmob"]["per_family_rel_err"]["F1_Unitary_Wave_ExpMinusItA"]
    f1_mixed_err = res_mixed["fp64_wmob"]["per_family_rel_err"]["F1_Unitary_Wave_ExpMinusItA"]

    # Companion Helmholtz interior wave-resolvent diagnostic `C (A - (omega_q + i*gamma) I)^{-1} b`
    # (`omega_q in [6.0, 42.0], gamma = 0.8`: true complex singularities near the positive interior spectrum,
    # contrasting sharp pole-localized resonance against entire broadband `exp(-i t A)` above!):
    helm_omegas = np.linspace(6.0, 42.0, 8)
    gamma_h = 0.8
    helm_ref = np.asarray([cv_ref @ (b_proj_ref / (ev_ref - (wq + 1j * gamma_h))) for wq in helm_omegas])

    def _helm_err(v_m: np.ndarray) -> float:
        tm = 0.5 * (v_m.T @ a_mat @ v_m + (v_m.T @ a_mat @ v_m).T)
        em, qm = np.linalg.eigh(tm)
        cvm = (c_obs @ v_m) @ qm
        bm = qm.T @ (v_m.T @ b_vec)
        pr = np.asarray([cvm @ (bm / (em - (wq + 1j * gamma_h))) for wq in helm_omegas])
        return float(np.linalg.norm(pr - helm_ref) / max(np.linalg.norm(helm_ref), 1e-15))

    helm_poly_err = _helm_err(v_poly)
    helm_real_err = _helm_err(v_real)
    helm_conj_err = _helm_err(v_imag)
    helm_mixed_err = _helm_err(v_mixed)

    return {
        "protocol": {
            "dimension_n": n_dim,
            "observables_p": p_obs,
            "matched_real_subspace_dim_m": m_real,
            "each_complex_conjugate_pair_counted_as_real_dims": 2,
            "cold_subprocess_execution_enforced": True,
        },
        "arms_m24": {
            "1_Shared_Polynomial_Lanczos_WMOB24": res_poly,
            "2_Real_Shift_Rational_WMOB24": res_real,
            "3_Complex_Conjugate_12Pairs_WMOB24": res_imag,
            "4_Mixed_Real_Plus_Conjugate_WMOB24": res_mixed,
            "5_Truly_Specialized_PerFunction_5xWMOB24": res_specialized,
            "6_Exact_FullSpectrum_Observable_Factors": exact_obs_factors,
        },
        "mixed_vs_real_shift_F1_wave_error_reduction_x": round(f1_real_err / max(f1_mixed_err, 1e-15), 4),
        "helmholtz_interior_wave_resolvent_companion_m24": {
            "polynomial_lanczos_rel_err": helm_poly_err,
            "negative_real_shift_wmob24_rel_err": helm_real_err,
            "complex_conjugate_12pairs_wmob24_rel_err": helm_conj_err,
            "mixed_real_plus_conjugate_wmob24_rel_err": helm_mixed_err,
            "mixed_vs_real_shift_helmholtz_gain_x": round(helm_real_err / max(helm_mixed_err, 1e-15), 4),
        },
        "mixed_fp32_bytes_vs_exact_obs_fp32_bytes_saving_x": round(
            exact_obs_factors["fp32_bytes_incl_40queries_and_header"]
            / float(res_mixed["fp32_wmob"]["serialized_bytes"]),
            4,
        ),
    }
