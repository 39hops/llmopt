"""Phase E Priority 2 (`§7 RATIONAL-KRYLOV-0`):
Evaluates rational operator-generated representations `q(A)^{-1} K_m(A, b)` against
polynomial Krylov (`Lanczos`), 3-term `Chebyshev`, `Conjugate Gradient`, lifted scalar
Padé, and fast structured direct solvers (`O(n)` Thomas tridiagonal, `O(n)` banded
`LDL^T`, `O(n log n)` 2D-DST spectral) across:
  - `3` matrix-function families: `exp(-t A) b`, `(A + mu I)^{-1} b`, `A^{-1/2} b`,
  - `6` operator fixtures (`n = 256`): ill-conditioned diagonal (`kappa = 10^4`),
    clustered-outlier diagonal, 1D discrete Laplacian, `16 x 16` 2D Laplacian,
    pentadiagonal banded SPD, and nonnormal convection-diffusion `L_1D + Pe * D_1`,
  - `6` pole-selection strategies (uniform, log-geometric spectral, repeated single-shift,
    adaptive residual-guided greedy RKFIT-lite, perturbed misplaced negative control,
    and diagnostic oracle poles) + `32`-bit vs `16`-bit pole quantization sensitivity,
  - Shared-resolvent multi-query experiment `u(t_q) ≈ sum_j omega_j(t_q) (A + mu_j I)^{-1} b`
    across `Q in {1, 2, 4, 8, 16, 32, 64, 128}` diffusion times, pricing cached basis
    vectors vs on-demand `WRKR` regeneration vs per-query solve vs direct dense output
    storage (pinning exact crossover `Q*` and `Omega(n)` materialization lower bound),
  - Exact `Fraction` small-SPD resolvent verification + Prony trajectory pole recovery
    vs internal `O(n)` operator similarity non-identifiability.

Emits `logs/research_2026_12_08/rational_krylov0.json`.
"""

from __future__ import annotations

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

from llmopt.weightspace.rational_krylov import (  # noqa: E402
    UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES,
    StructuredOperatorFixture,
    adaptive_greedy_rational_krylov_eval,
    build_rational_krylov_operator_fixtures,
    cg_shifted_solve_np,
    chebyshev_operator_func_eval,
    decode_rational_krylov_container,
    encode_rational_krylov_container,
    expm_small_np,
    identify_poles_from_scalar_trajectory_vs_gauge_nonuniqueness,
    polynomial_krylov_arnoldi_eval,
    rational_krylov_arnoldi_eval,
    select_rational_poles_mu,
    sqrtm_inv_small_np,
    verify_exact_rational_spd_resolvent_and_enclosure,
)

OUT_DIR = ROOT / "logs" / "research_2026_12_08"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def _exact_reference_eval(op: StructuredOperatorFixture, b: np.ndarray, func_kind: str, param: float) -> np.ndarray:
    if func_kind == "resolvent":
        return op.shifted_solve(b, float(param))
    if op.is_spd:
        evals, evecs = np.linalg.eigh(0.5 * (op.dense_mat + op.dense_mat.T))
        evals = np.maximum(evals, 1e-15)
        f_ev = np.exp(-float(param) * evals) if func_kind == "exp_minus_t" else (1.0 / np.sqrt(evals))
        return evecs @ (f_ev * (evecs.T @ b))
    if func_kind == "exp_minus_t":
        return expm_small_np(-float(param) * op.dense_mat) @ b
    return sqrtm_inv_small_np(op.dense_mat) @ b


def run_subspace_and_pole_frontier() -> dict[str, Any]:
    n_dim = 256
    fixtures = build_rational_krylov_operator_fixtures(n_dim)
    rng = np.random.default_rng(20261208)
    # Smooth + multi-frequency unit-norm initial state `b`:
    grid_x = np.linspace(0.0, 1.0, n_dim)
    b_vec = np.sin(math.pi * grid_x) + 0.5 * np.sin(5.0 * math.pi * grid_x) + 0.25 * rng.normal(size=n_dim)
    b_vec = b_vec / float(np.linalg.norm(b_vec))

    tasks = [
        ("exp_minus_t", 0.02, "Stiff Diffusion exp(-0.02 A)b"),
        ("inv_sqrt", 1.0, "Fractional Inverse Sqrt A^{-1/2}b"),
        ("resolvent", 2.5, "Shifted Resolvent (A + 2.5 I)^{-1}b"),
    ]
    m_ladder = [2, 4, 8, 12, 16]

    frontier_by_fixture: dict[str, Any] = {}
    for op_idx, (fname, op) in enumerate(fixtures.items()):
        fx_res: dict[str, Any] = {
            "is_spd": op.is_spd,
            "lam_min": round(op.lam_min, 4),
            "lam_max": round(op.lam_max, 4),
            "spectral_cond_est": round(op.lam_max / max(op.lam_min, 1e-12), 2),
            "nonnormality_commutator_frob": round(
                float(np.linalg.norm(op.dense_mat.T @ op.dense_mat - op.dense_mat @ op.dense_mat.T, ord="fro")), 4
            ),
            "operator_generator_bytes": op.generator_bytes,
            "structured_solver": op.solver_desc,
            "tasks": {},
        }

        for fkind, fparam, fdesc in tasks:
            u_ref = _exact_reference_eval(op, b_vec, fkind, fparam)
            ref_norm = max(float(np.linalg.norm(u_ref)), 1e-30)

            # Time fast structured direct solve (for resolvent) or eigendecomposition reference:
            t0 = time.perf_counter()
            if fkind == "resolvent":
                for _ in range(10):
                    _ = op.shifted_solve(b_vec, fparam)
                direct_structured_us = ((time.perf_counter() - t0) / 10.0) * 1e6
            else:
                _ = _exact_reference_eval(op, b_vec, fkind, fparam)
                direct_structured_us = (time.perf_counter() - t0) * 1e6

            by_m: dict[str, Any] = {}
            for m_deg in m_ladder:
                # 1. Polynomial Krylov (Lanczos / Arnoldi):
                t0 = time.perf_counter()
                u_poly, st_poly = polynomial_krylov_arnoldi_eval(op, b_vec, m_deg, fkind, fparam)
                poly_us = (time.perf_counter() - t0) * 1e6
                poly_rel_err = float(np.linalg.norm(u_poly - u_ref)) / ref_norm

                # 2. Chebyshev 3-term operator recurrence (SPD / real-spectrum baseline):
                t0 = time.perf_counter()
                u_cheb, st_cheb = chebyshev_operator_func_eval(op, b_vec, m_deg, fkind, fparam)
                cheb_us = (time.perf_counter() - t0) * 1e6
                cheb_rel_err = float(np.linalg.norm(u_cheb - u_ref)) / ref_norm

                # 3. Conjugate Gradient (when fkind == "resolvent" and op.is_spd):
                cg_rel_err = None
                cg_us = None
                if fkind == "resolvent" and op.is_spd:
                    t0 = time.perf_counter()
                    u_cg, _ = cg_shifted_solve_np(op, b_vec, fparam, max_iters=m_deg)
                    cg_us = round((time.perf_counter() - t0) * 1e6, 2)
                    cg_rel_err = float(np.linalg.norm(u_cg - u_ref)) / ref_norm

                # 4. Rational Krylov — Log-Geometric Spectral Poles:
                poles_geom = select_rational_poles_mu(
                    "log_geometric_spectral", m_deg, op.lam_min, op.lam_max, fkind, fparam
                )
                t0 = time.perf_counter()
                u_rk_geom, st_rk_geom = rational_krylov_arnoldi_eval(op, b_vec, poles_geom, fkind, fparam)
                rk_geom_us = (time.perf_counter() - t0) * 1e6
                rk_geom_err = float(np.linalg.norm(u_rk_geom - u_ref)) / ref_norm

                # Serialize into WRKR container (32b poles + 16b weights vs 16b poles + 16b weights):
                wrkr_32, brk_32 = encode_rational_krylov_container(
                    op_idx + 1, 1, n_dim, poles_geom[: st_rk_geom["shifted_solves"]], st_rk_geom["projected_weights"], pole_bits=32, weight_bits=16
                )
                dec_32 = decode_rational_krylov_container(wrkr_32)
                u_rk_q32 = st_rk_geom["v_basis"] @ dec_32["weights_proj"]
                rk_q32_err = float(np.linalg.norm(u_rk_q32 - u_ref)) / ref_norm

                wrkr_16, _ = encode_rational_krylov_container(
                    op_idx + 1, 1, n_dim, poles_geom[: st_rk_geom["shifted_solves"]], st_rk_geom["projected_weights"], pole_bits=16, weight_bits=16
                )
                dec_16 = decode_rational_krylov_container(wrkr_16)
                # Re-solve basis with 16-bit quantized poles to measure true pole-precision sensitivity!
                u_rk_p16, _ = rational_krylov_arnoldi_eval(op, b_vec, np.maximum(dec_16["poles_mu"], 1e-4), fkind, fparam)
                rk_p16_err = float(np.linalg.norm(u_rk_p16 - u_ref)) / ref_norm

                # 5. Rational Krylov — Adaptive Greedy Residual-Guided Poles:
                t0 = time.perf_counter()
                u_rk_adap, _, _ = adaptive_greedy_rational_krylov_eval(op, b_vec, m_deg, fkind, fparam)
                rk_adap_us = (time.perf_counter() - t0) * 1e6
                rk_adap_err = float(np.linalg.norm(u_rk_adap - u_ref)) / ref_norm

                # 6. Rational Krylov — Repeated Single-Shift Pole (1 factorization reused m times):
                poles_rep = select_rational_poles_mu("repeated_single_pole", m_deg, op.lam_min, op.lam_max, fkind, fparam)
                u_rk_rep, _ = rational_krylov_arnoldi_eval(op, b_vec, poles_rep, fkind, fparam)
                rk_rep_err = float(np.linalg.norm(u_rk_rep - u_ref)) / ref_norm

                # 7. Rational Krylov — Perturbed Misplaced Poles (Negative Control):
                poles_bad = select_rational_poles_mu("perturbed_misplaced_negctrl", m_deg, op.lam_min, op.lam_max, fkind, fparam)
                u_rk_bad, _ = rational_krylov_arnoldi_eval(op, b_vec, poles_bad, fkind, fparam)
                rk_bad_err = float(np.linalg.norm(u_rk_bad - u_ref)) / ref_norm

                # 8. Diagnostic Oracle Poles:
                poles_ora = select_rational_poles_mu("oracle_target_tuned", m_deg, op.lam_min, op.lam_max, fkind, fparam)
                u_rk_ora, _ = rational_krylov_arnoldi_eval(op, b_vec, poles_ora, fkind, fparam)
                rk_ora_err = float(np.linalg.norm(u_rk_ora - u_ref)) / ref_norm

                by_m[str(m_deg)] = {
                    "poly_krylov_rel_l2_err": poly_rel_err,
                    "poly_krylov_us": round(poly_us, 2),
                    "chebyshev_3term_rel_l2_err": cheb_rel_err,
                    "chebyshev_3term_us": round(cheb_us, 2),
                    "cg_rel_l2_err": cg_rel_err,
                    "cg_us": cg_us,
                    "rk_log_geom_rel_l2_err": rk_geom_err,
                    "rk_log_geom_us": round(rk_geom_us, 2),
                    "rk_log_geom_wrkr_bytes": brk_32["total_container_bytes"] + op.generator_bytes,
                    "rk_log_geom_wrkr_plus_unamortized_solver_bytes": (
                        brk_32["total_container_bytes"] + op.generator_bytes + UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES
                    ),
                    "rk_quantized_32b_poles_16b_weights_err": rk_q32_err,
                    "rk_quantized_16b_poles_err": rk_p16_err,
                    "rk_wrkr_16b_poles_bytes": len(wrkr_16) + op.generator_bytes,
                    "rk_adaptive_greedy_rel_l2_err": rk_adap_err,
                    "rk_adaptive_greedy_us": round(rk_adap_us, 2),
                    "rk_repeated_single_pole_err": rk_rep_err,
                    "rk_misplaced_poles_negctrl_err": rk_bad_err,
                    "rk_diagnostic_oracle_poles_err": rk_ora_err,
                    "max_shifted_solve_residual_l2": st_rk_geom["max_shifted_solve_residual_l2"],
                    "max_shifted_system_cond": round(st_rk_geom["max_shifted_system_cond"], 2),
                    "peak_workspace_bytes": st_rk_geom["peak_workspace_bytes"],
                }

            fx_res["tasks"][fkind] = {
                "description": fdesc,
                "param": fparam,
                "direct_structured_reference_us": round(direct_structured_us, 2),
                "by_subspace_m": by_m,
            }
        frontier_by_fixture[fname] = fx_res
    return frontier_by_fixture


def run_shared_resolvent_amortization_experiment() -> dict[str, Any]:
    """Evaluate `u(t_q) = exp(-t_q * A) b` across `Q in {1, 2, 4, 8, 16, 32, 64, 128}`
    diffusion times `t_q in [1e-3, 0.5]` on `F3_Laplacian_1D_Tridiag` (`n = 256`),
    using a shared `m = 10`-pole Rational Krylov basis `V_10`:
      Mode 1 (`Cached_Shared_Basis_Vm`): build `V_m` (`n x (m+1)`) + `A_m` ONCE (`cold`),
             then each query `t_q` evaluates `exp(-t_q A_m) e_1` (`11 x 11`) + `V_m @ y_q` (`O(m n)`!).
      Mode 2 (`Compact_WRKR_Regenerate`): retain only `56 B` generator + `10` poles + `Q` small
             `11`-coeff weight vectors (`18 + 26*Q` bytes), regenerating `V_m` on demand.
      Mode 3 (`Per_Query_Polynomial_Lanczos_m24`): run fresh `m = 24` polynomial Lanczos per `t_q`.
      Mode 4 (`Direct_Store_Dense_Outputs`): store all `Q` dense `float64` vectors (`2048 * Q` bytes)."""
    n_dim = 256
    op = build_rational_krylov_operator_fixtures(n_dim)["F3_Laplacian_1D_Tridiag"]
    grid_x = np.linspace(0.0, 1.0, n_dim)
    b_vec = np.sin(math.pi * grid_x) + 0.4 * np.sin(4.0 * math.pi * grid_x)
    b_vec = b_vec / float(np.linalg.norm(b_vec))

    m_shared = 10
    poles_shared = select_rational_poles_mu("log_geometric_spectral", m_shared, op.lam_min, op.lam_max)

    # Time one-time shared basis build:
    t0 = time.perf_counter()
    _, st_shared = rational_krylov_arnoldi_eval(op, b_vec, poles_shared, "exp_minus_t", 0.01)
    cold_basis_build_us = (time.perf_counter() - t0) * 1e6
    v_basis = st_shared["v_basis"]  # [256, 11]
    a_proj = st_shared["a_proj"]  # [11, 11]
    evals_p, evecs_p = np.linalg.eigh(0.5 * (a_proj + a_proj.T))
    evals_p = np.maximum(evals_p, 1e-15)
    e1_p = np.zeros(a_proj.shape[0], dtype=np.float64)
    e1_p[0] = 1.0

    cached_basis_bytes = int(v_basis.nbytes + a_proj.nbytes) + op.generator_bytes
    q_counts = [1, 2, 4, 8, 16, 32, 64, 128]
    t_all = np.geomspace(1e-3, 0.25, max(q_counts))
    u_refs = [_exact_reference_eval(op, b_vec, "exp_minus_t", float(tq)) for tq in t_all]

    rows_q: list[dict[str, Any]] = []
    for q_cnt in q_counts:
        ts = t_all[:q_cnt]
        # Mode 1: Shared basis evaluation across Q queries:
        t0 = time.perf_counter()
        errs_shared: list[float] = []
        for idx_q, tq in enumerate(ts):
            yq = evecs_p @ (np.exp(-float(tq) * evals_p) * (evecs_p.T @ e1_p))
            uq = v_basis @ yq
            errs_shared.append(float(np.linalg.norm(uq - u_refs[idx_q])) / max(float(np.linalg.norm(u_refs[idx_q])), 1e-30))
        warm_queries_us = (time.perf_counter() - t0) * 1e6
        total_shared_us = cold_basis_build_us + warm_queries_us

        # Mode 3: Per-query polynomial Lanczos m=24 (note m=24 still struggles on stiff Laplacian!):
        t0 = time.perf_counter()
        errs_poly24: list[float] = []
        for idx_q, tq in enumerate(ts):
            up, _ = polynomial_krylov_arnoldi_eval(op, b_vec, 24, "exp_minus_t", float(tq))
            errs_poly24.append(float(np.linalg.norm(up - u_refs[idx_q])) / max(float(np.linalg.norm(u_refs[idx_q])), 1e-30))
        poly24_total_us = (time.perf_counter() - t0) * 1e6

        compact_wrkr_multi_bytes = (
            op.generator_bytes
            + 18
            + 4 * m_shared
            + q_cnt * (4 + 2 * (m_shared + 1))
            + UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES
        )
        direct_dense_outputs_bytes = q_cnt * n_dim * 8

        rows_q.append(
            {
                "num_queries_Q": q_cnt,
                "shared_rk_m10_mean_rel_err": float(np.mean(errs_shared)),
                "per_query_poly_m24_mean_rel_err": float(np.mean(errs_poly24)),
                "shared_rk_total_wall_us_incl_cold_build": round(total_shared_us, 2),
                "shared_rk_amortized_us_per_query": round(total_shared_us / q_cnt, 2),
                "per_query_poly_m24_total_wall_us": round(poly24_total_us, 2),
                "cached_shared_basis_bytes": cached_basis_bytes + q_cnt * 2 * (m_shared + 1),
                "compact_wrkr_regenerate_total_bytes_incl_solver": compact_wrkr_multi_bytes,
                "direct_dense_float64_outputs_bytes": direct_dense_outputs_bytes,
            }
        )

    # Exact byte crossover Q* where `cached_shared_basis_bytes < direct_dense_float64_outputs_bytes`:
    q_byte_crossover = next(
        (r["num_queries_Q"] for r in rows_q if r["cached_shared_basis_bytes"] < r["direct_dense_float64_outputs_bytes"]),
        None,
    )
    q_time_crossover = next(
        (r["num_queries_Q"] for r in rows_q if r["shared_rk_total_wall_us_incl_cold_build"] < r["per_query_poly_m24_total_wall_us"]),
        None,
    )
    return {
        "n_dim": n_dim,
        "shared_poles_m": m_shared,
        "cold_basis_build_us": round(cold_basis_build_us, 2),
        "cached_basis_vs_dense_outputs_byte_crossover_Q": q_byte_crossover,
        "shared_rk_vs_per_query_poly24_wall_crossover_Q": q_time_crossover,
        "output_materialization_work_note": "Materializing each length-n dense output u(t_q) requires Omega(n) FLOPs (m*n matvec) and 8*n bytes.",
        "by_query_count_Q": rows_q,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exact_q = verify_exact_rational_spd_resolvent_and_enclosure()
    blind_id = identify_poles_from_scalar_trajectory_vs_gauge_nonuniqueness()
    frontier = run_subspace_and_pole_frontier()
    shared_res = run_shared_resolvent_amortization_experiment()
    wall_s = time.perf_counter() - t0
    payload = {
        "experiment": "RATIONAL_KRYLOV_0",
        "git_sha": _git_sha(),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "exact_rational_Q_and_spectral_enclosure": exact_q,
        "blind_trajectory_pole_recovery_vs_O_n_gauge": blind_id,
        "operator_and_pole_frontier": frontier,
        "shared_resolvent_multi_query_amortization": shared_res,
    }
    out_path = OUT_DIR / "rational_krylov0.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s")


if __name__ == "__main__":
    main()
