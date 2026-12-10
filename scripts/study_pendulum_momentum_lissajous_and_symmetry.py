"""Phase H `§§3–6 PENDULUM-MOMENTUM-0-LISSAJOUS-0-AND-SYMMETRY-KOOPMAN-0`:
1. `PENDULUM-ASYMPTOTIC-MOMENTUM-0` (§3): Planar double-pendulum mass matrix, momentum vs
   angular-velocity distinction, `mpmath dps=70` Hamilton/Jacobian verification, high-momentum
   `O(R^{-2})` finite-rescaled-time convergence vs fixed-physical-time separatrix breakdown,
   zero-gravity `J = p1 + p2` conservation & singularity-regularized elliptic quadrature vs ODE,
   momentum-plane maps across `R in {4, 8, 16, 32}` and 3 angle slices (`(0,0)`, `(pi/2,0)`,
   `(0.6,-0.3)`), separatrix vs stationary-arm ray attribution, and separate angular `Delta_phi(R)`
   (`~ R^{-2}`) vs transverse physical `w_perp(R)` (`~ R^{-1}`) ridge-width scaling.
2. `LISSAJOUS-REPRESENTATION-EQUIVALENCE-0` (§4): 8-family trajectory representation benchmark
   across 6 periodic/quasiperiodic/normal-mode/damped/nonlinear/chaotic fixtures + 2D
   Lissajous–Chebyshev node sampling (`arXiv:1511.04564`).
3. `HAMILTONIAN-SYMMETRY-QUOTIENT-0` (§5) & `SYMMETRY-KOOPMAN-KRYLOV-0` (§6): Spatial parity
   vs time reversal, half-grid quotient simulation savings, `O(g/R^2)` fixed-slice central
   symmetry defect, and parity-separated `P_+ (+) P_-` Koopman/Krylov block-diagonalization.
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

import mpmath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.double_pendulum_regimes import (  # noqa: E402
    compute_batch_ftle_and_diagnostics,
    double_pendulum_hamiltonian,
    double_pendulum_jacobian,
    double_pendulum_mass_matrix,
    double_pendulum_vf,
    evaluate_lissajous_8family_benchmark,
    integrate_double_pendulum_rk4,
    run_symmetry_quotient_and_parity_koopman_benchmark,
    separatrix_and_stationary_angles,
    zero_gravity_relative_period_quadrature,
)

BASELINE_MAIN_SHA = "86a45e2ccfd76f17400ce6729d9995c82c864192"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def run_pendulum_asymptotic_momentum_study() -> dict[str, Any]:
    # (A) mpmath dps=70 verification of mass matrix, momentum vs velocity, Hamilton's eqs, & Jacobian:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 70
    try:
        z_ref = np.array([0.53, -0.87, 1.92, -1.14], dtype=np.float64)
        m_mat, m_inv, det_d = double_pendulum_mass_matrix(float(z_ref[0]), float(z_ref[1]))
        vel = m_inv @ z_ref[2:]
        p_roundtrip_err = float(np.linalg.norm(m_mat @ vel - z_ref[2:]))

        def _mp_ham(qv1: Any, qv2: Any, pv1: Any, pv2: Any, gv: Any = mpmath.mpf("1")) -> Any:
            cc = mpmath.cos(qv1 - qv2)
            dd = 2 - cc * cc
            return (pv1 * pv1 - 2 * cc * pv1 * pv2 + 2 * pv2 * pv2) / (2 * dd) - gv * (
                2 * mpmath.cos(qv1) + mpmath.cos(qv2)
            )

        q1m, q2m, p1m, p2m = [mpmath.mpf(float(v)) for v in z_ref]
        h_step = mpmath.mpf("1e-25")
        mp_grad = [
            (_mp_ham(q1m + h_step, q2m, p1m, p2m) - _mp_ham(q1m - h_step, q2m, p1m, p2m)) / (2 * h_step),
            (_mp_ham(q1m, q2m + h_step, p1m, p2m) - _mp_ham(q1m, q2m - h_step, p1m, p2m)) / (2 * h_step),
            (_mp_ham(q1m, q2m, p1m + h_step, p2m) - _mp_ham(q1m, q2m, p1m - h_step, p2m)) / (2 * h_step),
            (_mp_ham(q1m, q2m, p1m, p2m + h_step) - _mp_ham(q1m, q2m, p1m, p2m - h_step)) / (2 * h_step),
        ]
        mp_vf = np.array(
            [float(mp_grad[2]), float(mp_grad[3]), float(-mp_grad[0]), float(-mp_grad[1])],
            dtype=np.float64,
        )
        vf_f64 = double_pendulum_vf(z_ref, g=1.0)
        vf_vs_mpmath_err = float(np.max(np.abs(vf_f64 - mp_vf)))

        # Verify 4x4 analytical Jacobian via complex-step in mpmath:
        jac_an = double_pendulum_jacobian(z_ref, g=1.0)
        jac_mp = np.zeros((4, 4), dtype=np.float64)
        h_cs = mpmath.mpf("1e-30")

        def _mp_vf_vec(zv: list[Any]) -> list[Any]:
            cc = mpmath.cos(zv[0] - zv[1])
            ss = mpmath.sin(zv[0] - zv[1])
            dd = 2 - cc * cc
            dq1 = (zv[2] - cc * zv[3]) / dd
            dq2 = (2 * zv[3] - cc * zv[2]) / dd
            dh0 = ss * dq1 * dq2
            return [dq1, dq2, -dh0 - 2 * mpmath.sin(zv[0]), dh0 - mpmath.sin(zv[1])]

        base_z = [q1m, q2m, p1m, p2m]
        for col in range(4):
            zc = list(base_z)
            zc[col] = zc[col] + mpmath.mpc(0, h_cs)
            vc = _mp_vf_vec(zc)
            for row in range(4):
                jac_mp[row, col] = float(mpmath.im(vc[row]) / h_cs)
        jac_vs_mpmath_err = float(np.max(np.abs(jac_an - jac_mp)))
    finally:
        mpmath.mp.dps = old_dps

    # (B) High-momentum scaling p = R*P, tau = R*t:
    # 1. Fixed finite rescaled horizon tau = 2.5 on regular initial state (q=(0.4, -0.3), P=(1.2, 0.5)):
    q_reg = np.array([0.40, -0.30], dtype=np.float64)
    p_unit_reg = np.array([1.20, 0.50], dtype=np.float64)
    tau_fixed = 2.5
    z_inf_reg, _ = integrate_double_pendulum_rk4(
        np.concatenate([q_reg, p_unit_reg]),
        t_final=tau_fixed,
        n_steps=1200,
        g=0.0,
    )
    r_values = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    scaling_rows: list[dict[str, Any]] = []
    # Also test fixed PHYSICAL time t_phys = 8.0 (tau = 8 * R!) near separatrix (q=(0, 0), P=(1.0, 3.98)):
    q_near_sep = np.array([0.0, 0.0], dtype=np.float64)
    p_near_sep = np.array([1.0, 3.98], dtype=np.float64)
    t_phys_long = 8.0

    for r_val in r_values:
        # Physical system integrated to t = tau_fixed / R, then rescaled P(tau) = p(t)/R:
        z_phys_r, _ = integrate_double_pendulum_rk4(
            np.concatenate([q_reg, r_val * p_unit_reg]),
            t_final=tau_fixed / r_val,
            n_steps=1200,
            g=1.0,
        )
        z_phys_rescaled = np.concatenate([z_phys_r[:2], z_phys_r[2:] / r_val])
        # Direct H_R = H0 + (1/R^2) V integrated over tau_fixed with effective gravity g_eff = 1 / R^2:
        z_hr, _ = integrate_double_pendulum_rk4(
            np.concatenate([q_reg, p_unit_reg]),
            t_final=tau_fixed,
            n_steps=1200,
            g=1.0 / (r_val * r_val),
        )
        phys_vs_hr_diff = float(np.linalg.norm(z_phys_rescaled - z_hr))
        err_tau_fixed = float(np.linalg.norm(z_hr - z_inf_reg))

        # Fixed long physical time near separatrix (tau = R * t_phys_long):
        steps_long = int(400 * r_val)
        z_long_g, _ = integrate_double_pendulum_rk4(
            np.concatenate([q_near_sep, r_val * p_near_sep]),
            t_final=t_phys_long,
            n_steps=steps_long,
            g=1.0,
        )
        z_long_g0, _ = integrate_double_pendulum_rk4(
            np.concatenate([q_near_sep, r_val * p_near_sep]),
            t_final=t_phys_long,
            n_steps=steps_long,
            g=0.0,
        )
        rescaled_long_diff = float(
            np.linalg.norm(
                np.concatenate([z_long_g[:2] - z_long_g0[:2], (z_long_g[2:] - z_long_g0[2:]) / r_val])
            )
        )
        scaling_rows.append(
            {
                "R": r_val,
                "phys_vs_HR_equivalence_err": phys_vs_hr_diff,
                "fixed_rescaled_tau2p5_err_to_g0": round(err_tau_fixed, 10),
                "err_times_R_squared": round(err_tau_fixed * r_val * r_val, 8),
                "fixed_physical_t8_near_separatrix_err": round(rescaled_long_diff, 6),
            }
        )

    log_r = np.log([row["R"] for row in scaling_rows])
    log_e = np.log([row["fixed_rescaled_tau2p5_err_to_g0"] for row in scaling_rows])
    slope_tau_fixed = float(np.polyfit(log_r, log_e, 1)[0])

    # (C) Zero-gravity J conservation & 4-regime elliptic quadrature vs ODE period benchmark:
    quad_cases = [
        ("Libration_Moderate", np.array([0.0, 0.0, 2.0, 1.0], dtype=np.float64)),  # J=3, E0=3/2 < J^2/2=4.5
        ("Near_Separatrix_Libration", np.array([0.0, 0.0, 1.0, 3.85], dtype=np.float64)),  # close to p2=4*p1
        ("Full_Relative_Rotation", np.array([0.0, 0.0, 1.0, 5.20], dtype=np.float64)),  # E0 > J^2/2
        ("Zero_J_CounterRotation", np.array([0.0, 0.0, 2.5, -2.5], dtype=np.float64)),  # J = 0
    ]
    quad_rows: list[dict[str, Any]] = []
    for cname, z0_c in quad_cases:
        e0_c = float(double_pendulum_hamiltonian(z0_c, g=0.0))
        j0_c = float(z0_c[2] + z0_c[3])
        t0_q = time.perf_counter()
        q_info = zero_gravity_relative_period_quadrature(e0_c, j0_c, n_quad=48)
        quad_us = (time.perf_counter() - t0_q) * 1e6
        t_per = float(q_info["period"])

        # Integrate 1 exact quadrature period at g = 0 and check return of relative state (cos(Delta), sin(Delta), Delta_dot) & J drift:
        t0_ode = time.perf_counter()
        z_after_1per, _ = integrate_double_pendulum_rk4(z0_c, t_final=t_per, n_steps=4000, g=0.0)
        ode_us = (time.perf_counter() - t0_ode) * 1e6
        j_drift = abs(float(z_after_1per[2] + z_after_1per[3]) - j0_c)
        e_drift = abs(float(double_pendulum_hamiltonian(z_after_1per, g=0.0)) - e0_c)
        d0 = float(z0_c[0] - z0_c[1])
        d1 = float(z_after_1per[0] - z_after_1per[1])
        # Relative angle mod 2*pi return error:
        rel_angle_return_err = math.hypot(math.cos(d1) - math.cos(d0), math.sin(d1) - math.sin(d0))
        quad_rows.append(
            {
                "case": cname,
                "regime": q_info["regime"],
                "E0": round(e0_c, 8),
                "J": round(j0_c, 8),
                "E_sep_half_J2": round(0.5 * j0_c * j0_c, 8),
                "quadrature_period": round(t_per, 10),
                "quadrature_exec_us": round(quad_us, 2),
                "rk4_4000step_exec_us": round(ode_us, 2),
                "quadrature_speedup_x": round(ode_us / max(quad_us, 1e-9), 1),
                "one_period_rel_angle_return_err": float(rel_angle_return_err),
                "J_conservation_abs_drift": float(j_drift),
                "E0_conservation_abs_drift": float(e_drift),
            }
        )

    # (D) Momentum-plane angular scans across 3 initial angle slices & R in {4, 8, 16, 32}
    # testing alignment with gravity-free separatrices vs stationary-arm rays:
    slices = [
        ("Slice_A_Aligned_0_0", (0.0, 0.0)),
        ("Slice_B_Orthogonal_pi2_0", (0.5 * math.pi, 0.0)),
        ("Slice_C_Asymmetric_0p6_neg0p3", (0.6, -0.3)),
    ]
    n_ang = 360
    phis_deg = np.linspace(0.0, 360.0, n_ang, endpoint=False)
    phis_rad = np.deg2rad(phis_deg)
    slice_summaries: dict[str, Any] = {}

    for sname, (q1_0, q2_0) in slices:
        theory_angs = separatrix_and_stationary_angles(q1_0, q2_0)
        per_r: dict[str, Any] = {}
        for r_scale in (4.0, 8.0, 16.0, 32.0):
            # Evaluate over rescaled horizon tau = 14.0 -> physical t = 14.0 / R so each R executes ~3-6 full swings:
            t_hor = 14.0 / r_scale
            z0_ring = np.column_stack(
                [
                    np.full(n_ang, q1_0),
                    np.full(n_ang, q2_0),
                    r_scale * np.cos(phis_rad),
                    r_scale * np.sin(phis_rad),
                ]
            )
            diag = compute_batch_ftle_and_diagnostics(z0_ring, t_final=t_hor, n_steps=420, g=1.0)
            # Rescaled FTLE per unit rescaled time tau = R*t is ftle / R:
            ftle_tau = diag["ftle"] / r_scale
            # Measure FTLE at exact predicted separatrix angles vs stationary-arm angles:
            def _interp_ring(arr_vals: np.ndarray, deg_target: float) -> float:
                idx_f = (deg_target % 360.0) / (360.0 / n_ang)
                i0 = int(math.floor(idx_f)) % n_ang
                i1 = (i0 + 1) % n_ang
                w = idx_f - math.floor(idx_f)
                return float((1.0 - w) * arr_vals[i0] + w * arr_vals[i1])

            sep_ftles = [_interp_ring(ftle_tau, a) for a in theory_angs["separatrix_ray_angles_deg"]]
            stat1_ftles = [_interp_ring(ftle_tau, a) for a in theory_angs["stationary_arm1_dq1_zero_angles_deg"]]
            stat2_ftles = [_interp_ring(ftle_tau, a) for a in theory_angs["stationary_arm2_dq2_zero_angles_deg"]]
            zeroj_ftles = [_interp_ring(ftle_tau, a) for a in theory_angs["zero_J_counter_rotation_angles_deg"]]

            # Locate empirical local maxima of relative-winding gradient |d(winding)/d(phi)| (the sharp regime-transition arms!):
            wind = diag["relative_winding_delta"]
            dwind = np.abs(np.roll(wind, -1) - np.roll(wind, 1))
            top4_idx = np.argsort(dwind)[::-1]
            emp_peaks: list[float] = []
            for idx_cand in top4_idx:
                ang_c = float(phis_deg[idx_cand])
                if all(min(abs(ang_c - p), 360.0 - abs(ang_c - p)) > 12.0 for p in emp_peaks):
                    emp_peaks.append(round(ang_c, 3))
                if len(emp_peaks) == 4:
                    break
            emp_peaks.sort()

            # Angular distance from each theoretical separatrix ray to nearest empirical transition peak:
            sep_peak_errs = [
                round(min(min(abs(sa - ep), 360.0 - abs(sa - ep)) for ep in emp_peaks), 3)
                for sa in theory_angs["separatrix_ray_angles_deg"]
            ]

            per_r[f"R_{int(r_scale)}"] = {
                "mean_ftle_tau_ring": round(float(np.mean(ftle_tau)), 6),
                "max_ftle_tau_ring": round(float(np.max(ftle_tau)), 6),
                "ftle_tau_at_separatrix_rays_mean": round(float(np.mean(sep_ftles)), 6),
                "ftle_tau_at_stationary_arm1_mean": round(float(np.mean(stat1_ftles)), 6),
                "ftle_tau_at_stationary_arm2_mean": round(float(np.mean(stat2_ftles)), 6),
                "ftle_tau_at_zero_J_rays_mean": round(float(np.mean(zeroj_ftles)), 6),
                "empirical_winding_jump_ray_angles_deg": emp_peaks,
                "separatrix_to_empirical_ray_errors_deg": sep_peak_errs,
                "max_rel_energy_drift": float(np.max(diag["rel_energy_drift"])),
                "total_flips_on_ring": int(np.sum(diag["flip_count"])),
                # Downsampled 72-angle profile for plotting at R=16:
                "profile_72deg_ftle_tau": (
                    [round(float(v), 5) for v in ftle_tau[::5]] if r_scale == 16.0 else []
                ),
                "profile_72deg_winding": (
                    [round(float(v), 4) for v in wind[::5]] if r_scale == 16.0 else []
                ),
            }
        slice_summaries[sname] = {
            "initial_angles_rad": [round(q1_0, 6), round(q2_0, 6)],
            "theoretical_rays": theory_angs,
            "scale_sweep": per_r,
        }

    # (E) High-resolution local angular zoom around the Delta0 = 0 separatrix ray p2 = 4*p1
    # (phi_sep = atan(4) = 1.3258176636680326 rad = 75.9637565 deg) to measure BOTH angular ridge width
    # Delta_phi(R) and transverse physical momentum thickness w_perp(R) = R * Delta_phi(R):
    phi_sep = math.atan(4.0)
    ridge_width_rows: list[dict[str, Any]] = []
    for r_scale in (4.0, 8.0, 16.0, 32.0):
        # Scan window scaled around phi_sep with 401 points so narrow ridges at R=32 are well-resolved:
        half_win = min(0.45, 3.2 / (r_scale * r_scale) * 4.5)
        dphis = np.linspace(-half_win, half_win, 401)
        phis_zoom = phi_sep + dphis
        z0_zoom = np.column_stack(
            [
                np.zeros(401),
                np.zeros(401),
                r_scale * np.cos(phis_zoom),
                r_scale * np.sin(phis_zoom),
            ]
        )
        # Fixed rescaled horizon tau = 18.0 -> physical t = 18.0 / R:
        diag_z = compute_batch_ftle_and_diagnostics(z0_zoom, t_final=18.0 / r_scale, n_steps=600, g=1.0)
        ftle_tau_z = diag_z["ftle"] / r_scale
        # Measure full-width above half-maximum (or above threshold 0.12 in rescaled FTLE_tau, where bulk libration/rotation sits near ~0.02):
        peak_val = float(np.max(ftle_tau_z))
        base_val = float(np.percentile(ftle_tau_z, 10))
        half_thresh = base_val + 0.5 * (peak_val - base_val)
        above = np.where(ftle_tau_z >= half_thresh)[0]
        ang_width_rad = float(dphis[above[-1]] - dphis[above[0]]) if len(above) >= 2 else 0.0
        phys_perp_width = r_scale * ang_width_rad
        peak_offset_deg = math.degrees(float(dphis[int(np.argmax(ftle_tau_z))]))
        ridge_width_rows.append(
            {
                "R": r_scale,
                "peak_ftle_tau": round(peak_val, 6),
                "peak_offset_from_p2_eq_4p1_deg": round(peak_offset_deg, 5),
                "angular_fwhm_rad": round(ang_width_rad, 7),
                "angular_fwhm_deg": round(math.degrees(ang_width_rad), 5),
                "transverse_physical_momentum_width_R_dphi": round(phys_perp_width, 6),
                "ang_width_times_R_squared": round(ang_width_rad * r_scale * r_scale, 5),
            }
        )

    lr_w = np.log([r["R"] for r in ridge_width_rows])
    la_w = np.log([max(r["angular_fwhm_rad"], 1e-12) for r in ridge_width_rows])
    lp_w = np.log([max(r["transverse_physical_momentum_width_R_dphi"], 1e-12) for r in ridge_width_rows])
    ang_width_exponent = float(np.polyfit(lr_w, la_w, 1)[0])
    phys_width_exponent = float(np.polyfit(lr_w, lp_w, 1)[0])

    # Also compute a compact 33 x 33 2D momentum-plane grid at q0=(0,0), p1, p2 in [-16, 16] for receipt-driven plotting:
    g2d = np.linspace(-16.0, 16.0, 33)
    p2d = np.array([[x, y] for y in g2d for x in g2d], dtype=np.float64)
    z2d = np.column_stack([np.zeros((p2d.shape[0], 2)), p2d])
    diag_2d = compute_batch_ftle_and_diagnostics(z2d, t_final=1.2, n_steps=320, g=1.0)
    ftle_grid_33x33 = np.round(diag_2d["ftle"].reshape(33, 33), 4).tolist()
    wind_grid_33x33 = np.round(diag_2d["relative_winding_delta"].reshape(33, 33), 3).tolist()

    return {
        "oracle_mechanics_verification": {
            "momentum_velocity_roundtrip_err": p_roundtrip_err,
            "hamilton_vf_vs_mpmath70_max_err": vf_vs_mpmath_err,
            "analytical_jacobian_vs_mpmath70_complex_step_max_err": jac_vs_mpmath_err,
        },
        "high_momentum_rescaling_convergence": {
            "fixed_rescaled_tau": tau_fixed,
            "empirical_loglog_exponent_vs_R": round(slope_tau_fixed, 5),
            "theoretical_exponent": -2.0,
            "rows": scaling_rows,
        },
        "zero_gravity_quadrature_vs_ode": quad_rows,
        "momentum_plane_slice_sweeps": slice_summaries,
        "separatrix_ridge_width_scaling": {
            "target_separatrix_ray": "p2 = 4 * p1 (phi = atan(4) = 75.96376 deg at Delta0 = 0)",
            "angular_width_power_law_exponent": round(ang_width_exponent, 4),
            "physical_transverse_width_power_law_exponent": round(phys_width_exponent, 4),
            "rows": ridge_width_rows,
        },
        "momentum_plane_2d_grid_q0_origin": {
            "grid_axis_p": [round(float(v), 2) for v in g2d],
            "ftle_33x33": ftle_grid_33x33,
            "relative_winding_33x33": wind_grid_33x33,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    s3_pendulum = run_pendulum_asymptotic_momentum_study()
    s4_lissajous = evaluate_lissajous_8family_benchmark()
    s5_s6_symmetry = run_symmetry_quotient_and_parity_koopman_benchmark()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PENDULUM_MOMENTUM_0_LISSAJOUS_0_AND_SYMMETRY_KOOPMAN_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/double_pendulum_regimes.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "double_pendulum_regimes.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "section_3_pendulum_asymptotic_momentum": s3_pendulum,
        "section_4_lissajous_representation_equivalence": s4_lissajous,
        "section_5_6_symmetry_quotient_and_parity_koopman": s5_s6_symmetry,
    }

    out_path = ROOT / "logs" / "research_2026_12_10h" / "pendulum_momentum0_lissajous0_and_symmetry_koopman0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"R_slope={s3_pendulum['high_momentum_rescaling_convergence']['empirical_loglog_exponent_vs_R']}, "
        f"ang_w_exp={s3_pendulum['separatrix_ridge_width_scaling']['angular_width_power_law_exponent']}, "
        f"quot_speedup={s5_s6_symmetry['half_grid_quotient_execution']['measured_wall_speedup_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
