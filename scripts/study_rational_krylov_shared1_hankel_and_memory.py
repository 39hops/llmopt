#!/usr/bin/env python3
"""Phase F Priority 1, Priority 2, & Priority 4:
  - `§5 RATIONAL-KRYLOV-SHARED-1` (matched 8-arm shared-polynomial `WMQK` vs shared-rational
    `WMRK` multi-query benchmark across diffusion, resolvents, fractional powers, block multi-RHS,
    and multi-observable readouts, with fresh cold-subprocess deserialization & 4-source error split),
  - `§6 RATIONAL-KRYLOV-BLIND-OP-1` & `HANKEL-REALIZATION-0` (exact `Fraction` `H = O @ K`
    theorems + Prony / Recurrence / Matrix-Pencil / Ho-Kalman SVD / Balanced Truncation across
    6 observation interfaces, dark modes, and active vs passive input design),
  - `§9 PROJECTION-MEMORY-RESOLVENT-0` (exact Foundation E Mori-Zwanzig block-linear elimination
    across fast bath, slow resonant bath, 6-mode multiscale bath, sufficient zero-memory control,
    and unidentifiable hidden-`z0` transient control).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.hankel_realization import (  # noqa: E402
    UNAMORTIZED_HANKEL_LTI_DECODER_BYTES,
    balanced_truncation_discrete,
    build_block_shared_rational_krylov,
    build_shared_polynomial_krylov_basis,
    build_shared_rational_krylov_basis,
    encode_lti_realization_container,
    encode_multiquery_shared_krylov_container,
    eval_projected_scalar_func,
    ho_kalman_svd_realization,
    make_canonical_initial_vector,
    matrix_pencil_poles,
    run_mori_zwanzig_block_linear_comparison,
    verify_exact_rational_hankel_realization_suite,
)
from llmopt.weightspace.rational_krylov import (  # noqa: E402
    StructuredOperatorFixture,
    build_rational_krylov_operator_fixtures,
    polynomial_krylov_arnoldi_eval,
    rational_krylov_arnoldi_eval,
)

BASELINE_MAIN_SHA = "b11537ae10e6b488adf7128f8c72f7c53bf4f45f"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _cold_subprocess_decode_multiquery(blob: bytes) -> dict[str, Any]:
    """Decode and execute `WMQK` or `WMRK` inside a brand-new Python subprocess receiving
    ONLY the serialized container bytes on stdin (`0` shared memory or closures!)."""
    code = (
        "import json, sys, numpy as np\n"
        "sys.path.insert(0, '.')\n"
        "from llmopt.weightspace.hankel_realization import decode_and_execute_multiquery_container\n"
        "raw = bytes.fromhex(sys.stdin.read().strip())\n"
        "res = decode_and_execute_multiquery_container(raw)\n"
        "out = res.pop('outputs')\n"
        "res['query_params'] = res['query_params'].tolist()\n"
        "res['poles_mu'] = res['poles_mu'].tolist()\n"
        "res['out_shape'] = list(out.shape)\n"
        "res['out_flat'] = out.ravel().tolist()\n"
        "print(json.dumps(res))\n"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        input=blob.hex(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    sub_wall_ms = (time.perf_counter() - t0) * 1e3
    parsed = json.loads(proc.stdout)
    arr = np.asarray(parsed.pop("out_flat"), dtype=np.float64).reshape(parsed["out_shape"])
    parsed["outputs"] = arr
    parsed["subprocess_e2e_ms"] = round(sub_wall_ms, 3)
    return parsed


# ==============================================================================
# 1. `§5 RATIONAL-KRYLOV-SHARED-1` (8 Matched Arms + Cold Subprocess Decode)
# ==============================================================================


def _spectral_exact_multiquery(
    op: StructuredOperatorFixture,
    b_vec: np.ndarray,
    func_kind: str,
    q_params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    evals, evecs = np.linalg.eigh(0.5 * (op.dense_mat + op.dense_mat.T))
    evals = np.maximum(evals, 1e-15)
    coeff_b = evecs.T @ b_vec
    q_cnt = len(q_params)
    outs = np.empty((q_cnt, op.n_dim), dtype=np.float64)
    for idx, th in enumerate(q_params):
        if func_kind == "exp_minus_t":
            f_ev = np.exp(-float(th) * evals)
        elif func_kind == "resolvent":
            f_ev = 1.0 / (evals + float(th))
        elif func_kind == "fractional_power":
            f_ev = evals ** (-float(th))
        else:
            raise ValueError(func_kind)
        outs[idx] = evecs @ (f_ev * coeff_b)
    wall_us = (time.perf_counter() - t0) * 1e6
    return outs, evals, evecs, wall_us


def _chebyshev_operator_approx(
    op: StructuredOperatorFixture,
    b_vec: np.ndarray,
    deg: int,
    func_kind: str,
    param: float,
) -> np.ndarray:
    """Classical Chebyshev spectral-interval scalar polynomial expansion `p_deg(A) b`."""
    l_min, l_max = op.lam_min, op.lam_max
    mid = 0.5 * (l_max + l_min)
    half = max(0.5 * (l_max - l_min), 1e-12)
    m_nodes = deg + 1
    k = np.arange(m_nodes, dtype=np.float64)
    u_nodes = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * m_nodes))
    lam_nodes = mid + half * u_nodes
    if func_kind == "exp_minus_t":
        f_nodes = np.exp(-float(param) * lam_nodes)
    elif func_kind == "resolvent":
        f_nodes = 1.0 / (lam_nodes + float(param))
    elif func_kind == "fractional_power":
        f_nodes = lam_nodes ** (-float(param))
    else:
        raise ValueError(func_kind)

    coeffs = np.zeros(m_nodes, dtype=np.float64)
    theta_nodes = np.arccos(u_nodes)
    for j in range(m_nodes):
        fac = (1.0 / m_nodes) if j == 0 else (2.0 / m_nodes)
        coeffs[j] = fac * float(np.sum(f_nodes * np.cos(j * theta_nodes)))

    # Three-term Clenshaw / Chebyshev operator recurrence on scaled `(A - mid I) / half`:
    def _scaled_mv(v: np.ndarray) -> np.ndarray:
        return (op.matvec(v) - mid * v) / half

    if m_nodes == 1:
        return coeffs[0] * b_vec
    t_prev = b_vec.copy()
    t_curr = _scaled_mv(b_vec)
    acc = coeffs[0] * t_prev + coeffs[1] * t_curr
    for j in range(2, m_nodes):
        t_next = 2.0 * _scaled_mv(t_curr) - t_prev
        acc = acc + coeffs[j] * t_next
        t_prev, t_curr = t_curr, t_next
    return acc


def run_rational_krylov_shared_1() -> dict[str, Any]:
    n_dim = 256
    fixtures = build_rational_krylov_operator_fixtures(n_dim=n_dim)
    b_vec, _ = make_canonical_initial_vector(n_dim, init_vec_id=1)

    # 1. Reference-oracle cross-check on F3 1D Dirichlet Laplacian (`eigh` vs exact analytic sine eigenvalues `4*(N+1)^2 sin^2(k pi / (2(N+1)))`):
    op_f3 = fixtures["F3_Laplacian_1D_Tridiag"]
    k_idx = np.arange(1, n_dim + 1, dtype=np.float64)
    h_inv2 = float((n_dim + 1) ** 2)
    analytic_evals_f3 = 4.0 * h_inv2 * (np.sin(k_idx * math.pi / (2.0 * (n_dim + 1))) ** 2)
    eigh_evals_f3 = np.linalg.eigvalsh(op_f3.dense_mat)
    oracle_eval_rel_diff = float(np.linalg.norm(eigh_evals_f3 - analytic_evals_f3) / np.linalg.norm(analytic_evals_f3))

    # 2. Equal-Dimension (`m = 10`) & Equal-Error (`eps <= 1e-4`) Frontiers across 4 Operators and 3 Function Families:
    query_families = [
        ("exp_minus_t", np.geomspace(1e-3, 0.25, 16)),
        ("resolvent", np.geomspace(0.5, 500.0, 16)),
        ("fractional_power", np.linspace(0.15, 0.85, 16)),
    ]
    equal_dim_and_error_table = []
    for op_key in ("F1_Diag_IllCond_1e4", "F3_Laplacian_1D_Tridiag", "F4_Laplacian_2D_16x16", "F5_Banded_Pentadiag_SPD"):
        op = fixtures[op_key]
        for fn_kind, q_set in query_families:
            u_true, evals, evecs, spec_us = _spectral_exact_multiquery(op, b_vec, fn_kind, q_set)
            norms_true = np.maximum(np.linalg.norm(u_true, axis=1), 1e-30)

            # Shared Polynomial Krylov (`m = 10`):
            sp10 = build_shared_polynomial_krylov_basis(op, b_vec, m_dim=10)
            t_sp = time.perf_counter()
            w_sp10 = np.array(
                [eval_projected_scalar_func(sp10["a_proj"], sp10["b_proj"], fn_kind, float(th)) for th in q_set]
            )
            u_sp10 = w_sp10 @ sp10["v_basis"].T
            sp10_tot_us = sp10["build_wall_us"] + (time.perf_counter() - t_sp) * 1e6
            err_sp10 = float(np.max(np.linalg.norm(u_sp10 - u_true, axis=1) / norms_true))

            # Shared Rational Krylov (`m = 10` log-geometric poles spanning `[lam_min, lam_max]`):
            poles10 = np.geomspace(max(op.lam_min, 1e-3), op.lam_max, 10)
            sr10 = build_shared_rational_krylov_basis(op, b_vec, poles10)
            t_sr = time.perf_counter()
            w_sr10 = np.array(
                [eval_projected_scalar_func(sr10["a_proj"], sr10["b_proj"], fn_kind, float(th)) for th in q_set]
            )
            u_sr10 = w_sr10 @ sr10["v_basis"].T
            sr10_tot_us = sr10["build_wall_us"] + (time.perf_counter() - t_sr) * 1e6
            err_sr10 = float(np.max(np.linalg.norm(u_sr10 - u_true, axis=1) / norms_true))

            # Classical Chebyshev (`deg = 10`, `Q = 16` queries):
            t_ch = time.perf_counter()
            u_cheb10 = np.array([_chebyshev_operator_approx(op, b_vec, 10, fn_kind, float(th)) for th in q_set])
            cheb10_us = (time.perf_counter() - t_ch) * 1e6
            err_cheb10 = float(np.max(np.linalg.norm(u_cheb10 - u_true, axis=1) / norms_true))

            # Truncated Spectral Modal Reduced-Order Baseline (`r = 10` lowest eigenmodes):
            coeff10 = evecs[:, :10].T @ b_vec
            u_modal10 = np.empty_like(u_true)
            for iq, th in enumerate(q_set):
                if fn_kind == "exp_minus_t":
                    fv = np.exp(-float(th) * evals[:10])
                elif fn_kind == "resolvent":
                    fv = 1.0 / (evals[:10] + float(th))
                else:
                    fv = evals[:10] ** (-float(th))
                u_modal10[iq] = evecs[:, :10] @ (fv * coeff10)
            err_modal10 = float(np.max(np.linalg.norm(u_modal10 - u_true, axis=1) / norms_true))

            # Equal-error dimension search (`target max rel err <= 1e-3`): find min `m_poly` in `{10, 16, 24, 36, 48, 72, 96, 128, 192}`:
            m_poly_for_1em3 = None
            for mp_cand in (10, 16, 24, 36, 48, 72, 96, 128, 192):
                sp_c = build_shared_polynomial_krylov_basis(op, b_vec, m_dim=mp_cand)
                wc = np.array(
                    [eval_projected_scalar_func(sp_c["a_proj"], sp_c["b_proj"], fn_kind, float(th)) for th in q_set]
                )
                uc = wc @ sp_c["v_basis"].T
                ec = float(np.max(np.linalg.norm(uc - u_true, axis=1) / norms_true))
                if ec <= 1e-3:
                    m_poly_for_1em3 = mp_cand
                    break

            blob_sp10, st_sp10 = encode_multiquery_shared_krylov_container(
                is_rational=False,
                op_key=op_key,
                init_vec_id=1,
                n_dim=n_dim,
                func_kind=fn_kind,
                query_params=q_set,
                weights_q_by_k=w_sp10,
                weight_bits=16,
            )
            blob_sr10, st_sr10 = encode_multiquery_shared_krylov_container(
                is_rational=True,
                op_key=op_key,
                init_vec_id=1,
                n_dim=n_dim,
                func_kind=fn_kind,
                query_params=q_set,
                weights_q_by_k=w_sr10,
                poles_mu=poles10,
                pole_bits=32,
                weight_bits=16,
            )

            equal_dim_and_error_table.append(
                {
                    "operator": op_key,
                    "func_kind": fn_kind,
                    "q_queries": len(q_set),
                    "shared_poly_m10_max_rel_err": round(err_sp10, 8),
                    "shared_rational_m10_max_rel_err": round(err_sr10, 8),
                    "classical_chebyshev_deg10_max_rel_err": round(err_cheb10, 8),
                    "truncated_modal_rom_m10_max_rel_err": round(err_modal10, 8),
                    "shared_poly_m10_total_us": round(sp10_tot_us, 2),
                    "shared_rational_m10_total_us": round(sr10_tot_us, 2),
                    "classical_chebyshev_total_us": round(cheb10_us, 2),
                    "direct_spectral_eigh_us": round(spec_us, 2),
                    "shared_poly_dim_needed_for_1em3_err": m_poly_for_1em3,
                    "shared_poly_wm_qk_unamort_bytes": st_sp10["total_bytes_unamortized"],
                    "shared_rational_wm_rk_unamort_bytes": st_sr10["total_bytes_unamortized"],
                }
            )

    # 3. Full 8-Arm Multi-Query Sweep `Q in {1, 2, 4, 8, 16, 32, 64, 128}` on `F3_Laplacian_1D_Tridiag` (`exp(-t_q A) b`)
    #    WITH Cold-Subprocess Deserialization & 4-Source Error Accounting:
    q_all = np.geomspace(1e-3, 0.25, 128)
    u_ref_all, _, _, _ = _spectral_exact_multiquery(op_f3, b_vec, "exp_minus_t", q_all)
    poles_f3 = np.geomspace(max(op_f3.lam_min, 1e-2), op_f3.lam_max, 10)

    # Pre-measure single-query building blocks for matched Q scaling + run actual loops:
    sr_f3 = build_shared_rational_krylov_basis(op_f3, b_vec, poles_f3)
    sp_f3_m10 = build_shared_polynomial_krylov_basis(op_f3, b_vec, m_dim=10)
    sp_f3_m96 = build_shared_polynomial_krylov_basis(op_f3, b_vec, m_dim=96)

    q_sweep_rows = []
    for q_cnt in (1, 2, 4, 8, 16, 32, 64, 128):
        qs = q_all[:q_cnt]
        u_gt = u_ref_all[:q_cnt]
        gt_nrm = np.maximum(np.linalg.norm(u_gt, axis=1), 1e-30)

        # Arm 1: Fresh Polynomial Krylov per query (`m = 24`):
        t0 = time.perf_counter()
        u_fp = np.array([polynomial_krylov_arnoldi_eval(op_f3, b_vec, 24, "exp_minus_t", float(tq))[0] for tq in qs])
        fp_us = (time.perf_counter() - t0) * 1e6
        err_fp = float(np.max(np.linalg.norm(u_fp - u_gt, axis=1) / gt_nrm))

        # Arm 2a: Shared Polynomial Krylov (`m = 10`, equal-dimension):
        t0 = time.perf_counter()
        w_sp10 = np.array([eval_projected_scalar_func(sp_f3_m10["a_proj"], sp_f3_m10["b_proj"], "exp_minus_t", float(tq)) for tq in qs])
        u_sp10 = w_sp10 @ sp_f3_m10["v_basis"].T
        sp10_warm_us = (time.perf_counter() - t0) * 1e6
        err_sp10 = float(np.max(np.linalg.norm(u_sp10 - u_gt, axis=1) / gt_nrm))

        # Arm 2b: Shared Polynomial Krylov (`m = 96`, higher-dim polynomial attempt):
        t0 = time.perf_counter()
        w_sp96 = np.array([eval_projected_scalar_func(sp_f3_m96["a_proj"], sp_f3_m96["b_proj"], "exp_minus_t", float(tq)) for tq in qs])
        u_sp96 = w_sp96 @ sp_f3_m96["v_basis"].T
        sp96_warm_us = (time.perf_counter() - t0) * 1e6
        err_sp96 = float(np.max(np.linalg.norm(u_sp96 - u_gt, axis=1) / gt_nrm))

        # Arm 3: Fresh Rational Krylov per query (`m = 10`):
        t0 = time.perf_counter()
        u_fr = np.array([rational_krylov_arnoldi_eval(op_f3, b_vec, poles_f3, "exp_minus_t", float(tq))[0] for tq in qs])
        fr_us = (time.perf_counter() - t0) * 1e6
        err_fr = float(np.max(np.linalg.norm(u_fr - u_gt, axis=1) / gt_nrm))

        # Arm 4: Shared Rational Krylov (`m = 10`, `WMRK` Mode 1 compact generator + Mode 2 cached basis):
        t0 = time.perf_counter()
        w_sr = np.array([eval_projected_scalar_func(sr_f3["a_proj"], sr_f3["b_proj"], "exp_minus_t", float(tq)) for tq in qs])
        u_sr = w_sr @ sr_f3["v_basis"].T
        sr_warm_us = (time.perf_counter() - t0) * 1e6
        err_sr_fp64 = float(np.max(np.linalg.norm(u_sr - u_gt, axis=1) / gt_nrm))

        blob_wmrk_m1, st_m1 = encode_multiquery_shared_krylov_container(
            is_rational=True,
            op_key="F3_Laplacian_1D_Tridiag",
            init_vec_id=1,
            n_dim=n_dim,
            func_kind="exp_minus_t",
            query_params=qs,
            weights_q_by_k=w_sr,
            poles_mu=poles_f3,
            pole_bits=32,
            weight_bits=16,
        )
        blob_wmrk_m2, st_m2 = encode_multiquery_shared_krylov_container(
            is_rational=True,
            op_key="F3_Laplacian_1D_Tridiag",
            init_vec_id=1,
            n_dim=n_dim,
            func_kind="exp_minus_t",
            query_params=qs,
            weights_q_by_k=w_sr,
            poles_mu=poles_f3,
            cached_v_basis=sr_f3["v_basis"],
            pole_bits=32,
            weight_bits=16,
        )
        blob_wm_qk10, st_qk10 = encode_multiquery_shared_krylov_container(
            is_rational=False,
            op_key="F3_Laplacian_1D_Tridiag",
            init_vec_id=1,
            n_dim=n_dim,
            func_kind="exp_minus_t",
            query_params=qs,
            weights_q_by_k=w_sp10,
            weight_bits=16,
        )

        q_sweep_rows.append(
            {
                "Q": q_cnt,
                "direct_dense_outputs_bytes": int(n_dim * 8 * q_cnt),
                "fresh_poly_m24_us": round(fp_us, 2),
                "fresh_poly_m24_err": round(err_fp, 8),
                "shared_poly_m10_total_us": round(sp_f3_m10["build_wall_us"] + sp10_warm_us, 2),
                "shared_poly_m10_err": round(err_sp10, 8),
                "shared_poly_m10_wmqk_unamort_bytes": st_qk10["total_bytes_unamortized"],
                "shared_poly_m96_total_us": round(sp_f3_m96["build_wall_us"] + sp96_warm_us, 2),
                "shared_poly_m96_err": round(err_sp96, 8),
                "fresh_rational_m10_us": round(fr_us, 2),
                "fresh_rational_m10_err": round(err_fr, 8),
                "shared_rational_m10_total_us": round(sr_f3["build_wall_us"] + sr_warm_us, 2),
                "shared_rational_m10_fp64_err": round(err_sr_fp64, 8),
                "shared_rational_wmrk_regen_unamort_bytes": st_m1["total_bytes_unamortized"],
                "shared_rational_wmrk_cached_unamort_bytes": st_m2["total_bytes_unamortized"],
            }
        )

    # 4. Cold Fresh-Subprocess Verification + 4-Source Error Split at `Q = 16` (`WMRK` & `WMQK`):
    qs16 = q_all[:16]
    u_gt16 = u_ref_all[:16]
    gt16_nrm = np.maximum(np.linalg.norm(u_gt16, axis=1), 1e-30)
    w_sr16 = np.array([eval_projected_scalar_func(sr_f3["a_proj"], sr_f3["b_proj"], "exp_minus_t", float(tq)) for tq in qs16])
    u_sr16_fp64 = w_sr16 @ sr_f3["v_basis"].T
    blob16_fp32p_i16w, st16_i16 = encode_multiquery_shared_krylov_container(
        is_rational=True,
        op_key="F3_Laplacian_1D_Tridiag",
        init_vec_id=1,
        n_dim=n_dim,
        func_kind="exp_minus_t",
        query_params=qs16,
        weights_q_by_k=w_sr16,
        poles_mu=poles_f3,
        pole_bits=32,
        weight_bits=16,
    )
    blob16_fp16p_i16w, _ = encode_multiquery_shared_krylov_container(
        is_rational=True,
        op_key="F3_Laplacian_1D_Tridiag",
        init_vec_id=1,
        n_dim=n_dim,
        func_kind="exp_minus_t",
        query_params=qs16,
        weights_q_by_k=w_sr16,
        poles_mu=poles_f3,
        pole_bits=16,
        weight_bits=16,
    )
    cold_res_fp32p = _cold_subprocess_decode_multiquery(blob16_fp32p_i16w)
    cold_res_fp16p = _cold_subprocess_decode_multiquery(blob16_fp16p_i16w)

    # Also verify single-query Q=1 qualified executable `WMRK` bytes vs Phase E's unserialized `444 B` estimate:
    blob_q1, st_q1 = encode_multiquery_shared_krylov_container(
        is_rational=True,
        op_key="F3_Laplacian_1D_Tridiag",
        init_vec_id=1,
        n_dim=n_dim,
        func_kind="exp_minus_t",
        query_params=q_all[:1],
        weights_q_by_k=w_sr16[:1],
        poles_mu=poles_f3,
        pole_bits=32,
        weight_bits=16,
    )
    cold_q1 = _cold_subprocess_decode_multiquery(blob_q1)

    # 5. Block Multi-RHS (`r = 3` initial vectors) & Low-Dim Observable Readout (`C in R^{4 x 256}`):
    b2, _ = make_canonical_initial_vector(n_dim, init_vec_id=2)
    b3 = np.sin(np.linspace(0.1, 3.0 * math.pi, n_dim))
    b3 /= np.linalg.norm(b3)
    b_block = np.column_stack([b_vec, b2, b3])  # (256, 3)
    blk_rk = build_block_shared_rational_krylov(op_f3, b_block, poles_f3[:6])
    # Evaluate all 3 RHS at t = 0.02 from ONE shared block basis (`eff_dim = 21`):
    evals_b, evecs_b = np.linalg.eigh(0.5 * (blk_rk["a_proj"] + blk_rk["a_proj"].T))
    w_blk = evecs_b @ (np.exp(-0.02 * np.maximum(evals_b, 1e-15))[:, None] * (evecs_b.T @ blk_rk["b_proj"]))
    u_blk_pred = blk_rk["v_basis"] @ w_blk
    # Exact reference for all 3 RHS:
    ev_f3, vec_f3 = np.linalg.eigh(op_f3.dense_mat)
    u_blk_true = vec_f3 @ (np.exp(-0.02 * ev_f3)[:, None] * (vec_f3.T @ b_block))
    blk_rel_err = float(np.linalg.norm(u_blk_pred - u_blk_true, ord="fro") / np.linalg.norm(u_blk_true, ord="fro"))

    # Low-dimensional 4-sensor readout `y(t_q) = C u(t_q)` storing only `C @ V` (`4 x 11` = 176 B instead of `256 x 11` = 11,264 B!):
    c_obs = np.zeros((4, n_dim), dtype=np.float64)
    for s_i, loc in enumerate((32, 96, 160, 224)):
        c_obs[s_i, loc] = 1.0
    cv_small = c_obs @ sr_f3["v_basis"]  # (4, 11)
    y_obs_fast = w_sr16 @ cv_small.T
    y_obs_true = u_gt16 @ c_obs.T
    obs_rel_err = float(np.linalg.norm(y_obs_fast - y_obs_true) / np.linalg.norm(y_obs_true))

    return {
        "four_source_error_and_cold_subprocess_qualification_Q16": {
            "phase_e_unserialized_q1_formula_bytes": 444,
            "phase_f_cold_verified_q1_wmrk_unamortized_bytes": st_q1["total_bytes_unamortized"],
            "phase_f_cold_verified_q1_wmrk_amortized_bytes": st_q1["container_bytes_amortized"],
            "cold_q1_rel_err_vs_spectral": round(
                float(np.linalg.norm(cold_q1["outputs"][0] - u_ref_all[0]) / np.linalg.norm(u_ref_all[0])), 8
            ),
            "oracle_eigh_vs_analytic_sine_rel_diff": oracle_eval_rel_diff,
            "subspace_projection_fp64_max_rel_err": round(
                float(np.max(np.linalg.norm(u_sr16_fp64 - u_gt16, axis=1) / gt16_nrm)), 10
            ),
            "max_shifted_solve_rel_residual": sr_f3["max_shifted_solve_rel_residual"],
            "quantization_fp32pole_int16weight_only_rel_diff": round(
                float(np.max(np.linalg.norm(cold_res_fp32p["outputs"] - u_sr16_fp64, axis=1) / gt16_nrm)), 8
            ),
            "cold_subprocess_total_e2e_rel_err_fp32poles": round(
                float(np.max(np.linalg.norm(cold_res_fp32p["outputs"] - u_gt16, axis=1) / gt16_nrm)), 8
            ),
            "cold_subprocess_fp16poles_overflow_degraded_rel_err": round(
                float(np.max(np.linalg.norm(cold_res_fp16p["outputs"] - u_gt16, axis=1) / gt16_nrm)), 8
            ),
            "q16_wmrk_breakdown": st16_i16,
            "cold_subprocess_basis_regen_us": round(cold_res_fp32p["basis_regen_us"], 2),
            "cold_subprocess_dense_mat_us": round(cold_res_fp32p["dense_materialization_us"], 2),
            "peak_workspace_bytes": sr_f3["peak_workspace_bytes"],
        },
        "block_multi_rhs_and_lowdim_observable_readout": {
            "block_3rhs_shared_basis_dim": blk_rk["eff_dim"],
            "block_3rhs_build_us": round(blk_rk["build_wall_us"], 2),
            "block_3rhs_frob_rel_err": round(blk_rel_err, 8),
            "lowdim_4sensor_CV_bytes_fp32": int(4 * cv_small.size),
            "full_basis_V_bytes_fp32": int(4 * sr_f3["v_basis"].size),
            "lowdim_4sensor_rel_err": round(obs_rel_err, 8),
        },
        "equal_dimension_and_equal_error_frontiers": equal_dim_and_error_table,
        "q_sweep_8arm_f3_diffusion": q_sweep_rows,
    }


# ==============================================================================
# 2. `§6 HANKEL-REALIZATION-0` & `RATIONAL-KRYLOV-BLIND-OP-1`
# ==============================================================================


def _transfer_func_grid_err(
    a1: np.ndarray,
    b1: np.ndarray,
    c1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    c2: np.ndarray,
) -> float:
    """Gauge-invariant `H_infty`-like transfer-function discrepancy on unit-circle grid
    `G(e^{i theta}) = C (e^{i theta} I - A)^{-1} B` (invariant under `GL_r` similarity!)."""
    thetas = np.linspace(0.05, math.pi - 0.05, 32)
    errs = []
    nrms = []
    i1 = np.eye(a1.shape[0], dtype=np.complex128)
    i2 = np.eye(a2.shape[0], dtype=np.complex128)
    for th in thetas:
        z = np.exp(1j * float(th))
        g1 = c1 @ np.linalg.solve(z * i1 - a1, b1)
        g2 = c2 @ np.linalg.solve(z * i2 - a2, b2)
        errs.append(float(np.linalg.norm(g1 - g2)))
        nrms.append(float(np.linalg.norm(g1)))
    return max(errs) / max(max(nrms), 1e-30)


def run_hankel_realization_and_blind_op() -> dict[str, Any]:
    exact_q_suite = verify_exact_rational_hankel_realization_suite()

    # 5-state true physical LTI system in rotated internal coordinates `A_phys = Q_orth diag(...) Q_orth^T`:
    # Eigenvalues:
    #   lam_0 = 0.85, lam_1 = -0.60 (both excited by default scalar `b_scalar` & observed by `c_scalar` -> minimal order 2)
    #   lam_2 = 0.45, lam_3 = -0.30 (reachable ONLY via 2nd input channel `b_col2`, observable by `c_scalar`)
    #   lam_4 = 0.72                (reachable by `b_scalar`, UNOBSERVABLE by `c_scalar`, observed ONLY by `c_row2`!)
    rng = np.random.default_rng(20261209)
    q_orth, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    true_eigs = np.array([0.85, -0.60, 0.45, -0.30, 0.72], dtype=np.float64)
    a_phys = (q_orth * true_eigs) @ q_orth.T

    # Modal coordinates -> physical coordinates:
    b_scalar_phys = q_orth @ np.array([[1.0], [1.0], [0.0], [0.0], [1.0]])  # excites modes {0, 1, 4} (reach_dim = 3)
    b_mimo_phys = q_orth @ np.array(
        [[1.0, 0.2], [1.0, -0.3], [0.0, 1.0], [0.0, 1.0], [1.0, 0.5]]
    )  # 2 inputs excite ALL 5 modes (reach_dim = 5)
    c_scalar_phys = np.array([[1.0, -0.8, 0.9, 0.7, 0.0]]) @ q_orth.T  # observes modes {0, 1, 2, 3} (obs_dim = 4, mode 4 dark!)
    c_mimo_phys = np.array([[1.0, -0.8, 0.9, 0.7, 0.0], [0.2, 0.3, -0.4, 0.5, 1.0]]) @ q_orth.T  # 2 outputs observe ALL 5 modes!

    interfaces_report = []

    # Interface 1: Known Full-State Trajectory (`C = I_5` with 2 exciting initial conditions, N=20 total observations):
    m_full = np.array([np.eye(5) @ np.linalg.matrix_power(a_phys, k) @ b_mimo_phys for k in range(16)])
    hk_full = ho_kalman_svd_realization(m_full, sv_rel_tol=1e-7)
    eigs_full = np.sort(np.real(np.linalg.eigvals(hk_full["A_hat"])))
    blob_full = encode_lti_realization_container(hk_full["A_hat"], hk_full["B_hat"], hk_full["C_hat"])
    interfaces_report.append(
        {
            "interface": "1_FullState_MultiInput_MIMO",
            "n_phys": 5,
            "reach_dim": 5,
            "obs_dim": 5,
            "minimal_order": 5,
            "recovered_hankel_rank": hk_full["inferred_order"],
            "oracle_observations_charged": 16,
            "pole_recovery_max_err": round(float(np.max(np.abs(eigs_full - np.sort(true_eigs)))), 10),
            "transfer_func_rel_err": round(
                _transfer_func_grid_err(a_phys, b_mimo_phys, np.eye(5), hk_full["A_hat"], hk_full["B_hat"], hk_full["C_hat"]),
                10,
            ),
            "whkl_container_bytes": len(blob_full),
            "whkl_unamortized_bytes": len(blob_full) + UNAMORTIZED_HANKEL_LTI_DECODER_BYTES,
        }
    )

    # Interface 2: Passive Single Scalar Trajectory (`b_scalar`, `c_scalar` — even at N = 256, modes {2, 3} unreachable & mode {4} unobservable!):
    for n_len, label in [(24, "2a_SingleScalar_Passive_N24"), (256, "2b_SingleScalar_Passive_Extended_N256")]:
        y_siso = np.array([float((c_scalar_phys @ np.linalg.matrix_power(a_phys, k) @ b_scalar_phys)[0, 0]) for k in range(n_len)])
        hk_siso = ho_kalman_svd_realization(y_siso, sv_rel_tol=1e-7)
        rec_eigs = np.sort(np.real(np.linalg.eigvals(hk_siso["A_hat"])))
        mp_eigs = np.sort(np.real(matrix_pencil_poles(y_siso[:24], order=2)))
        visible_2eigs = np.sort(np.array([0.85, -0.60]))
        blob_s = encode_lti_realization_container(hk_siso["A_hat"], hk_siso["B_hat"], hk_siso["C_hat"])
        interfaces_report.append(
            {
                "interface": label,
                "n_phys": 5,
                "reach_dim": 3,
                "obs_dim": 4,
                "minimal_order": 2,
                "recovered_hankel_rank": hk_siso["inferred_order"],
                "oracle_observations_charged": n_len,
                "visible_pole_recovery_max_err": round(float(np.max(np.abs(rec_eigs - visible_2eigs))), 10),
                "matrix_pencil_visible_pole_err": round(float(np.max(np.abs(mp_eigs - visible_2eigs))), 10),
                "dark_modes_unrecovered_count": 3,
                "siso_transfer_func_rel_err": round(
                    _transfer_func_grid_err(
                        a_phys, b_scalar_phys, c_scalar_phys, hk_siso["A_hat"], hk_siso["B_hat"], hk_siso["C_hat"]
                    ),
                    10,
                ),
                "whkl_container_bytes": len(blob_s),
            }
        )

    # Interface 3: Active Multi-Input Design (`b_mimo_phys` with `c_scalar_phys`, ONLY `16` steps = `32` scalar reads -> unlocks modes {2,3}, rank 2 -> 4!):
    m_act_in = np.array([c_scalar_phys @ np.linalg.matrix_power(a_phys, k) @ b_mimo_phys for k in range(16)])
    hk_act_in = ho_kalman_svd_realization(m_act_in, sv_rel_tol=1e-7)
    rec_eigs_4 = np.sort(np.real(np.linalg.eigvals(hk_act_in["A_hat"])))
    obs_4eigs = np.sort(np.array([0.85, -0.60, 0.45, -0.30]))
    interfaces_report.append(
        {
            "interface": "3_Active_MultiInput_SingleOutput_N16x2",
            "n_phys": 5,
            "reach_dim": 5,
            "obs_dim": 4,
            "minimal_order": 4,
            "recovered_hankel_rank": hk_act_in["inferred_order"],
            "oracle_observations_charged": 32,
            "visible_4pole_recovery_max_err": round(float(np.max(np.abs(rec_eigs_4 - obs_4eigs))), 10),
            "unobservable_mode4_still_hidden": True,
            "transfer_func_rel_err": round(
                _transfer_func_grid_err(
                    a_phys, b_mimo_phys, c_scalar_phys, hk_act_in["A_hat"], hk_act_in["B_hat"], hk_act_in["C_hat"]
                ),
                10,
            ),
        }
    )

    # Interface 4: Active 2-Input + 2-Output MIMO (`12` steps = `48` scalar reads -> unlocks ALL 5 physical eigenvalues modulo GL_5!):
    m_mimo = np.array([c_mimo_phys @ np.linalg.matrix_power(a_phys, k) @ b_mimo_phys for k in range(13)])
    hk_mimo = ho_kalman_svd_realization(m_mimo, sv_rel_tol=1e-7)
    rec_eigs_5 = np.sort(np.real(np.linalg.eigvals(hk_mimo["A_hat"])))
    interfaces_report.append(
        {
            "interface": "4_Active_2Input_2Output_MIMO_N13x4",
            "n_phys": 5,
            "reach_dim": 5,
            "obs_dim": 5,
            "minimal_order": 5,
            "recovered_hankel_rank": hk_mimo["inferred_order"],
            "oracle_observations_charged": 52,
            "all_5_poles_recovery_max_err": round(float(np.max(np.abs(rec_eigs_5 - np.sort(true_eigs)))), 10),
            "internal_matrix_diff_vs_a_phys": round(float(np.linalg.norm(hk_mimo["A_hat"] - a_phys)), 4),
            "transfer_func_rel_err": round(
                _transfer_func_grid_err(
                    a_phys, b_mimo_phys, c_mimo_phys, hk_mimo["A_hat"], hk_mimo["B_hat"], hk_mimo["C_hat"]
                ),
                10,
            ),
        }
    )

    # Interface 5: Noisy Measurements (`sigma in {1e-6, 1e-3}`) on Active MIMO (`sv_rel_tol = 5 * sigma`):
    for sig in (1e-6, 1e-3):
        m_noisy = m_mimo + rng.normal(0.0, sig, size=m_mimo.shape)
        hk_n = ho_kalman_svd_realization(m_noisy, sv_rel_tol=max(10.0 * sig, 1e-5))
        tf_err = _transfer_func_grid_err(
            a_phys, b_mimo_phys, c_mimo_phys, hk_n["A_hat"], hk_n["B_hat"], hk_n["C_hat"]
        )
        interfaces_report.append(
            {
                "interface": f"5_Noisy_Active_MIMO_sigma_{sig:.0e}",
                "recovered_hankel_rank": hk_n["inferred_order"],
                "hankel_cond_r": round(hk_n["hankel_cond_r"], 3),
                "transfer_func_rel_err": round(tf_err, 6),
            }
        )

    # Balanced Truncation on an 8-mode multiscale stable discrete system (`r = 2, 4, 6`):
    eigs_bt = np.array([0.96, -0.91, 0.75, 0.50, -0.32, 0.18, 0.08, -0.03])
    a_bt = np.diag(eigs_bt)
    b_bt = np.array([[1.0, 0.8, 0.5, 0.25, 0.08, 0.03, 0.01, 0.004]]).T
    c_bt = b_bt.T.copy()
    bt_rows = []
    for r_keep in (2, 4, 6):
        bt = balanced_truncation_discrete(a_bt, b_bt, c_bt, r_keep=r_keep)
        tf_e = _transfer_func_grid_err(a_bt, b_bt, c_bt, bt["A_red"], bt["B_red"], bt["C_red"])
        bt_rows.append(
            {
                "retained_order_r": r_keep,
                "measured_hinf_rel_err": round(tf_e, 8),
                "theoretical_2sum_hsv_tail_bound": round(bt["tail_error_bound_2sum"], 8),
                "whkl_bytes": len(encode_lti_realization_container(bt["A_red"], bt["B_red"], bt["C_red"])),
            }
        )

    return {
        "exact_rational_hankel_foundation_suite": exact_q_suite,
        "identifiability_across_6_interfaces": interfaces_report,
        "balanced_truncation_frontier": bt_rows,
    }


# ==============================================================================
# 3. `§9 PROJECTION-MEMORY-RESOLVENT-0` (Exact Block-Linear Mori–Zwanzig)
# ==============================================================================


def run_projection_memory_resolvent_0() -> dict[str, Any]:
    a_sys = np.array([[-0.15, 1.20], [-1.20, -0.15]], dtype=np.float64)
    x0 = np.array([1.0, 0.0], dtype=np.float64)

    # 1. Fast Bath (`alpha(D) = -6.0 << -0.15`): weak/short memory
    d_fast = np.diag([-6.0, -9.0, -12.0, -16.0])
    b_fast = np.array([[0.8, 0.4, 0.2, 0.1], [0.2, 0.6, 0.3, 0.1]])
    c_fast = -b_fast.T
    mz_fast = run_mori_zwanzig_block_linear_comparison(
        a_sys, b_fast, c_fast, d_fast, x0, np.zeros(4), dt=0.03, n_steps=180, resolvent_modes=2
    )

    # 2. Slow Resonant Bath (`D` has lightly damped oscillatory modes `-0.22 +- 1.35i` + fast modes): strong long memory!
    d_slow = np.array(
        [
            [-0.22, 1.35, 0.0, 0.0],
            [-1.35, -0.22, 0.0, 0.0],
            [0.0, 0.0, -5.0, 0.0],
            [0.0, 0.0, 0.0, -8.5],
        ],
        dtype=np.float64,
    )
    b_slow = np.array([[0.95, 0.25, 0.15, 0.08], [0.15, 0.90, 0.10, 0.06]])
    c_slow = -b_slow.T
    mz_slow = run_mori_zwanzig_block_linear_comparison(
        a_sys, b_slow, c_slow, d_slow, x0, np.zeros(4), dt=0.04, n_steps=200, fir_lags=20, resolvent_modes=2
    )

    # 3. Sufficient Observed State Control (`C = 0, z_0 = 0`: zero feedback from `x` through `z`, memory strictly unnecessary!):
    mz_sufficient = run_mori_zwanzig_block_linear_comparison(
        a_sys, b_slow, np.zeros((4, 2)), d_slow, x0, np.zeros(4), dt=0.04, n_steps=160, resolvent_modes=2
    )

    # 4. Unidentifiable Hidden Initial State Control (`z_0 != 0` unobserved at `t = 0` on slow bath!):
    z0_hidden = np.array([1.2, -0.9, 0.5, -0.4], dtype=np.float64)
    mz_hidden_z0 = run_mori_zwanzig_block_linear_comparison(
        a_sys, b_slow, c_slow, d_slow, x0, z0_hidden, dt=0.04, n_steps=200, resolvent_modes=2
    )

    return {
        "bibliographic_audit": {
            "excluded_wrong_doi": "10.1016/j.jcp.2020.109398 is Wang & Qian (JCP 2020) on topology optimization, NOT Mori-Zwanzig.",
            "excluded_inactive_pmc": "PMC5627381 does not index an active Mori-Zwanzig paper.",
            "verified_citations": [
                "Chorin, Hald & Kupferman (PNAS 97(7):2968-2973, 2000)",
                "Wang, Ripamonti & Hesthaven (J. Comput. Phys. 410:109402, 2020, doi:10.1016/j.jcp.2020.109402)",
                "Lin & Lu (J. Comput. Phys. 424:109864, 2021, doi:10.1016/j.jcp.2020.109864)",
            ],
        },
        "MZ1_FastBath_ShortMemory": mz_fast,
        "MZ2_SlowResonantBath_LongMemory": mz_slow,
        "MZ3_SufficientObservedState_ZeroMemoryControl": mz_sufficient,
        "MZ4_UnobservedHiddenInit_z0_IrreducibleTransientControl": mz_hidden_z0,
    }


def main() -> None:
    t0 = time.perf_counter()
    rk_shared = run_rational_krylov_shared_1()
    hankel_res = run_hankel_realization_and_blind_op()
    mz_res = run_projection_memory_resolvent_0()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "RATIONAL_KRYLOV_SHARED_1_HANKEL_REALIZATION_0_AND_PROJECTION_MEMORY_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/hankel_realization.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "hankel_realization.py"
            ),
            "llmopt/weightspace/rational_krylov.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "rational_krylov.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "rational_krylov_shared_1": rk_shared,
        "hankel_realization_0_and_blind_op_1": hankel_res,
        "projection_memory_resolvent_0": mz_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_09" / "rational_krylov_shared1_hankel0_and_memory0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
