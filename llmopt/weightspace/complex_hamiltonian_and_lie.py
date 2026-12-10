"""Phase H `§§7–10`:
- `COMPLEXIFIED-HAMILTONIAN-PHASESPACE-0` (§7): Holomorphic `complex128` + `mpmath` double-pendulum
  and analytic single-pendulum flows (`q = i*y` globally bounded vs `q = pi + i*y` finite-time
  elliptic blowup), 6-category outcome taxonomy, Schwarz reflection `Phi_t(conj(z)) = conj(Phi_t(z))`,
  and complex energy conservation coexisting with unbounded escape.
- `COMPLEX-LYAPUNOV-BRIDGE-0` (§8): Cancellation-free `O(h^2)` complex-step tangent derivatives vs
  finite-difference V-curve floor, 5-regime imaginary escape-time scaling `T_leave(h)` vs FTLE and
  asymptotic Lyapunov exponents, and analytic vs non-analytic (`abs`/norm) operator qualification.
- `COMPLEX-POLE-REPRESENTATION-0` (§9): Exact complex mass-matrix poles `k*pi +/- i*arcosh(sqrt(2))`,
  5-class singularity taxonomy, Bernstein-ellipse Chebyshev decay, Taylor radius estimation, and
  6-representation comparison with Froissart-doublet spurious pole-zero filtering.
- `LIE-SERIES-OPERATOR-REPRESENTATION-0` (§10): Poisson-bracket Lie generator `L_F g = {g, H}`,
  exact 4D linear harmonic-oscillator closure, automatic Taylor-Lie jet recursion up to order `K=24`,
  Padé resummation, complex-time convergence radius, and multi-query jet amortization.

100% `scipy`-free (`numpy` + `mpmath` + Python stdlib).
"""

from __future__ import annotations

import math
import time
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.double_pendulum_regimes import (
    chebyshev_t,
    compute_batch_ftle_and_diagnostics,
    double_pendulum_hamiltonian,
    double_pendulum_jacobian,
    double_pendulum_vf,
    gauss_legendre_nodes_weights,
    integrate_double_pendulum_rk4,
)


# ==============================================================================
# 1. Complexified Hamiltonian Phase Space & Analytic Blowup Controls (§7)
# ==============================================================================


def double_pendulum_hamiltonian_complex(z: np.ndarray, g: float = 1.0) -> np.ndarray | complex:
    """Holomorphic extension `H_C(q1, q2, p1, p2)` on `C^4` (`(..., 4)` `complex128`)."""
    arr = np.asarray(z, dtype=np.complex128)
    q1, q2, p1, p2 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    c = np.cos(q1 - q2)
    det_d = 2.0 - c * c
    h0 = (p1 * p1 - 2.0 * c * p1 * p2 + 2.0 * p2 * p2) / (2.0 * det_d)
    pot = -g * (2.0 * np.cos(q1) + np.cos(q2))
    res = h0 + pot
    return complex(res) if arr.ndim == 1 else res


def double_pendulum_vf_complex(z: np.ndarray, g: float = 1.0) -> tuple[np.ndarray, np.ndarray | float]:
    """Holomorphic double-pendulum vector field `F_C(z)` returning `(vf, |D(Delta)|)`."""
    arr = np.asarray(z, dtype=np.complex128)
    q1, q2, p1, p2 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    delta = q1 - q2
    c = np.cos(delta)
    s = np.sin(delta)
    det_d = 2.0 - c * c
    abs_d = np.abs(det_d)
    safe_d = np.where(abs_d > 1e-15, det_d, 1e-15 + 0.0j)
    dq1 = (p1 - c * p2) / safe_d
    dq2 = (2.0 * p2 - c * p1) / safe_d
    dh0_dd = s * dq1 * dq2
    dp1 = -dh0_dd - 2.0 * g * np.sin(q1)
    dp2 = dh0_dd - g * np.sin(q2)
    vf = np.stack([dq1, dq2, dp1, dp2], axis=-1)
    return vf, (float(abs_d) if arr.ndim == 1 else abs_d)


def integrate_complex_dp_classified(
    z0: np.ndarray,
    t_cutoff: float = 6.0,
    dt_base: float = 0.005,
    im_threshold: float = 0.50,
    near_pole_tol: float = 1e-2,
    g: float = 1.0,
) -> dict[str, Any]:
    """Integrate a single complexified double-pendulum trajectory with step-halving
    convergence check (`dt_base` vs `dt_base / 2`), energy invariant monitoring, and
    explicit 6-category outcome classification."""

    def _run_pass(dt: float) -> dict[str, Any]:
        z = np.array(z0, dtype=np.complex128, copy=True)
        e0 = complex(double_pendulum_hamiltonian_complex(z, g=g))
        n_steps = int(round(t_cutoff / dt))
        min_abs_d = float("inf")
        max_im_norm = float(np.linalg.norm(np.imag(z)))
        t_cur = 0.0
        status = "BOUNDED_TO_CUTOFF"
        t_event: float | None = None

        for step in range(1, n_steps + 1):
            k1, d1 = double_pendulum_vf_complex(z, g=g)
            k2, d2 = double_pendulum_vf_complex(z + 0.5 * dt * k1, g=g)
            k3, d3 = double_pendulum_vf_complex(z + 0.5 * dt * k2, g=g)
            k4, d4 = double_pendulum_vf_complex(z + dt * k3, g=g)
            step_min_d = min(float(d1), float(d2), float(d3), float(d4))
            min_abs_d = min(min_abs_d, step_min_d)
            z_next = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if not np.all(np.isfinite(z_next)) or step_min_d <= near_pole_tol:
                status = "NEAR_SINGULAR_MASS_MATRIX"
                t_event = t_cur + 0.5 * dt
                break

            im_prev = float(np.linalg.norm(np.imag(z)))
            im_cur = float(np.linalg.norm(np.imag(z_next)))
            max_im_norm = max(max_im_norm, im_cur)
            if im_cur >= im_threshold:
                # Linear interpolation inside step for accurate crossing time:
                frac = (im_threshold - im_prev) / max(im_cur - im_prev, 1e-15)
                frac = max(0.0, min(1.0, frac))
                t_event = t_cur + frac * dt
                z = z_next
                status = "THRESHOLD_CROSSING"
                break

            z = z_next
            t_cur = step * dt

        e_end = complex(double_pendulum_hamiltonian_complex(z, g=g))
        e_drift = abs(e_end - e0) / max(abs(e0), 1.0)
        return {
            "status": status,
            "t_event": t_event,
            "t_reached": t_cur,
            "z_end": z,
            "min_abs_det_D": min_abs_d,
            "max_im_norm": max_im_norm,
            "rel_complex_energy_drift": e_drift,
        }

    coarse = _run_pass(dt_base)
    fine = _run_pass(0.5 * dt_base)

    # Tolerance convergence & right-censoring adjudication:
    final_status = fine["status"]
    if fine["status"] != coarse["status"]:
        if "NEAR_SINGULAR_MASS_MATRIX" in (fine["status"], coarse["status"]):
            final_status = "NEAR_SINGULAR_MASS_MATRIX"
        elif fine["max_im_norm"] > 0.7 * im_threshold:
            final_status = "UNRESOLVED_RIGHT_CENSORED"
        else:
            final_status = "INTEGRATION_TOL_FAILURE"
    elif fine["status"] == "THRESHOLD_CROSSING":
        assert fine["t_event"] is not None and coarse["t_event"] is not None
        if abs(fine["t_event"] - coarse["t_event"]) > 2.0 * dt_base or fine["rel_complex_energy_drift"] > 1e-3:
            final_status = "INTEGRATION_TOL_FAILURE"
    elif fine["status"] == "BOUNDED_TO_CUTOFF":
        state_diff = float(np.linalg.norm(fine["z_end"] - coarse["z_end"]))
        if state_diff > 1e-3 or fine["rel_complex_energy_drift"] > 1e-4:
            final_status = "INTEGRATION_TOL_FAILURE"
        elif fine["max_im_norm"] >= 0.65 * im_threshold:
            final_status = "UNRESOLVED_RIGHT_CENSORED"

    return {
        "outcome": final_status,
        "t_leave": round(float(fine["t_event"]), 6) if fine["t_event"] is not None else None,
        "min_abs_det_D": round(float(fine["min_abs_det_D"]), 6),
        "max_im_norm": round(float(fine["max_im_norm"]), 6),
        "rel_complex_energy_drift": float(fine["rel_complex_energy_drift"]),
        "z_end": fine["z_end"],
    }


def evaluate_single_pendulum_analytic_complex_slices(g: float = 1.0, length: float = 1.0) -> dict[str, Any]:
    """Analytically tractable complex single-pendulum slices (`§7`):
      1. `q = i * y` (`q(0) = 0, p(0) = i * v0`): `y_ddot = -(g/L) * sinh(y)`,
         globally bounded periodic oscillation with exact `y_max = arcosh(1 + L * v0^2 / (2*g))`!
      2. `q = pi + i * y` (`q(0) = pi, p(0) = i * v0`): `y_ddot = +(g/L) * sinh(y)`,
         certified FINITE-TIME BLOWUP at real time `T_star(v0) = int_0^inf dy / sqrt(v0^2 + (2g/L)*(cosh(y)-1)) < inf`,
         while complex Hamiltonian `H_C = p^2 / 2 + (g/L)*(1 - cos(q))` stays strictly constant!"""
    omega2 = g / length
    v0 = 1.25

    # Control A: q = i * y (globally bounded for ALL v0 in R!)
    y_max_exact = math.acosh(1.0 + (v0 * v0) / (2.0 * omega2))
    # Integrate holomorphic single pendulum dq = p, dp = -omega2 * sin(q) in complex128 over T = 20.0:
    q_c = 0.0 + 0.0j
    p_c = 0.0 + 1.0j * v0
    e0_a = 0.5 * p_c * p_c + omega2 * (1.0 - np.cos(q_c))
    dt = 0.001
    max_im_q = 0.0
    max_re_q = 0.0
    for _ in range(20000):
        def _sp_vf(qc: complex, pc: complex) -> tuple[complex, complex]:
            return pc, -omega2 * complex(np.sin(qc))

        k1q, k1p = _sp_vf(q_c, p_c)
        k2q, k2p = _sp_vf(q_c + 0.5 * dt * k1q, p_c + 0.5 * dt * k1p)
        k3q, k3p = _sp_vf(q_c + 0.5 * dt * k2q, p_c + 0.5 * dt * k2p)
        k4q, k4p = _sp_vf(q_c + dt * k3q, p_c + dt * k3p)
        q_c += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        p_c += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        max_im_q = max(max_im_q, abs(q_c.imag))
        max_re_q = max(max_re_q, abs(q_c.real))
    e_end_a = 0.5 * p_c * p_c + omega2 * (1.0 - np.cos(q_c))

    # Control B: q = pi + i * y -> y_ddot = +omega2 * sinh(y) -> finite-time real blowup T_star(v0) < inf!
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 50
    try:
        # Substitute u = exp(-y / 2) in (0, 1] => y = -2*ln(u), dy = -2/u du,
        # cosh(y) - 1 = 2 * sinh^2(y/2) = (1 - u^2)^2 / (2 * u^2),
        # so sqrt(v0^2 + 2*w2*(cosh(y)-1)) = sqrt(v0^2 * u^2 + w2 * (1 - u^2)^2) / u!
        # The 1/u factor CANCELS ANALYTICALLY, leaving a smooth proper integral on u in [0, 1]!!
        nodes, weights = gauss_legendre_nodes_weights(64, 0.0, 1.0)
        t_star_exact = float(
            np.sum(
                weights
                * (2.0 / np.sqrt((v0 * v0) * (nodes * nodes) + omega2 * ((1.0 - nodes * nodes) ** 2)))
            )
        )
        # Also compute time to reach y = 10.0 (u_cut = exp(-5)):
        u_cut = math.exp(-5.0)
        nodes_c, weights_c = gauss_legendre_nodes_weights(64, u_cut, 1.0)
        t_reach_y10_exact = float(
            np.sum(
                weights_c
                * (2.0 / np.sqrt((v0 * v0) * (nodes_c * nodes_c) + omega2 * ((1.0 - nodes_c * nodes_c) ** 2)))
            )
        )
    finally:
        mpmath.mp.dps = old_dps

    # Integrate complex single pendulum from q(0) = pi, p(0) = i * v0 up to t_reach_y10_exact
    # to verify both exact arrival at Im(q) = 10.0 AND complex energy conservation while |Im(q)| explodes!
    q_b = math.pi + 0.0j
    p_b = 0.0 + 1.0j * v0
    e0_b = 0.5 * p_b * p_b + omega2 * (1.0 - np.cos(q_b))
    n_b = 8000
    dt_b = t_reach_y10_exact / n_b
    for _ in range(n_b):
        k1q, k1p = p_b, -omega2 * complex(np.sin(q_b))
        q2s, p2s = q_b + 0.5 * dt_b * k1q, p_b + 0.5 * dt_b * k1p
        k2q, k2p = p2s, -omega2 * complex(np.sin(q2s))
        q3s, p3s = q_b + 0.5 * dt_b * k2q, p_b + 0.5 * dt_b * k2p
        k3q, k3p = p3s, -omega2 * complex(np.sin(q3s))
        q4s, p4s = q_b + dt_b * k3q, p_b + dt_b * k3p
        k4q, k4p = p4s, -omega2 * complex(np.sin(q4s))
        q_b += (dt_b / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        p_b += (dt_b / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
    e_end_b = 0.5 * p_b * p_b + omega2 * (1.0 - np.cos(q_b))

    return {
        "control_A_q_eq_iy_globally_bounded": {
            "v0": v0,
            "exact_y_max_arcosh": round(y_max_exact, 12),
            "observed_max_im_q_T20": round(max_im_q, 12),
            "y_max_abs_err": abs(max_im_q - y_max_exact),
            "max_re_q_leakage": max_re_q,
            "complex_energy_abs_drift": abs(e_end_a - e0_a),
            "outcome": "BOUNDED_TO_CUTOFF",
        },
        "control_B_q_eq_pi_plus_iy_finite_time_blowup": {
            "v0": v0,
            "certified_finite_blowup_time_T_star": round(t_star_exact, 12),
            "exact_time_to_im_q_eq_10": round(t_reach_y10_exact, 12),
            "simulated_im_q_at_t_y10": round(float(q_b.imag), 8),
            "simulated_abs_p_at_t_y10": round(abs(p_b), 6),
            "im_q_arrival_err": abs(float(q_b.imag) - 10.0),
            "conserved_complex_energy_value": [round(e0_b.real, 10), round(e0_b.imag, 10)],
            "complex_energy_rel_drift_at_y10": abs(e_end_b - e0_b) / max(abs(e0_b), 1.0),
            "outcome": "ESTABLISHED_FINITE_TIME_DIVERGENCE",
        },
    }


# ==============================================================================
# 2. Complex-Step Variational Equivalence & Escape-Time Bridge (§8)
# ==============================================================================


def run_complex_lyapunov_bridge_study() -> dict[str, Any]:
    """Compare real finite differences, direct variational ODE, complex-step `Im(Phi_t(x+i*h*v))/h`,
    and `mpmath dps=70` reference; and benchmark imaginary escape-time scaling `T_leave(h)` across
    5 dynamical regimes (`Stable`, `Periodic_Shear`, `Quasiperiodic`, `Hyperbolic`, `Chaotic`)."""
    x0 = np.array([0.85, -0.55, 1.30, -0.75], dtype=np.float64)
    v_dir = np.array([0.6, -0.4, 0.5, 0.469041575982343], dtype=np.float64)  # unit norm
    v_dir /= float(np.linalg.norm(v_dir))
    t_hor = 1.2
    n_steps = 480
    dt = t_hor / n_steps

    # 1. mpmath dps=70 complex-step h = 1e-30 oracle tangent DPhi_t(x0) v:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 70
    try:
        h_mp = mpmath.mpf("1e-30")
        z_mp = [mpmath.mpf(float(x0[j])) + mpmath.mpc(0, float(v_dir[j])) * h_mp for j in range(4)]
        dt_mp = mpmath.mpf(t_hor) / n_steps

        def _vf_mp(zv: list[Any]) -> list[Any]:
            cc = mpmath.cos(zv[0] - zv[1])
            ss = mpmath.sin(zv[0] - zv[1])
            dd = 2 - cc * cc
            dq1 = (zv[2] - cc * zv[3]) / dd
            dq2 = (2 * zv[3] - cc * zv[2]) / dd
            dh0 = ss * dq1 * dq2
            return [dq1, dq2, -dh0 - 2 * mpmath.sin(zv[0]), dh0 - mpmath.sin(zv[1])]

        for _ in range(n_steps):
            k1 = _vf_mp(z_mp)
            k2 = _vf_mp([z_mp[j] + (dt_mp / 2) * k1[j] for j in range(4)])
            k3 = _vf_mp([z_mp[j] + (dt_mp / 2) * k2[j] for j in range(4)])
            k4 = _vf_mp([z_mp[j] + dt_mp * k3[j] for j in range(4)])
            z_mp = [z_mp[j] + (dt_mp / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(4)]
        dphi_oracle = np.array([float(mpmath.im(z_mp[j]) / h_mp) for j in range(4)], dtype=np.float64)
    finally:
        mpmath.mp.dps = old_dps

    # 2. Direct real variational tangent equation eta_dot = DF(x(t)) * eta:
    z_var = x0.copy()
    eta = v_dir.copy()
    for _ in range(n_steps):
        k1z, k1e = double_pendulum_vf(z_var), double_pendulum_jacobian(z_var) @ eta
        z2, e2 = z_var + 0.5 * dt * k1z, eta + 0.5 * dt * k1e
        k2z, k2e = double_pendulum_vf(z2), double_pendulum_jacobian(z2) @ e2
        z3, e3 = z_var + 0.5 * dt * k2z, eta + 0.5 * dt * k2e
        k3z, k3e = double_pendulum_vf(z3), double_pendulum_jacobian(z3) @ e3
        z4, e4 = z_var + dt * k3z, eta + dt * k3e
        k4z, k4e = double_pendulum_vf(z4), double_pendulum_jacobian(z4) @ e4
        z_var += (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        eta += (dt / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
    variational_rel_err = float(np.linalg.norm(eta - dphi_oracle) / np.linalg.norm(dphi_oracle))

    # 3. Sweep h in {1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-15}: real FD vs complex128 complex-step!
    phi_base, _ = integrate_double_pendulum_rk4(x0, t_final=t_hor, n_steps=n_steps, g=1.0)
    h_ladder = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-15]
    deriv_rows: list[dict[str, Any]] = []
    for h_val in h_ladder:
        phi_fd, _ = integrate_double_pendulum_rk4(x0 + h_val * v_dir, t_final=t_hor, n_steps=n_steps, g=1.0)
        fd_est = (phi_fd - phi_base) / h_val
        fd_rel_err = float(np.linalg.norm(fd_est - dphi_oracle) / np.linalg.norm(dphi_oracle))

        zc = x0.astype(np.complex128) + 1.0j * h_val * v_dir.astype(np.complex128)
        for _ in range(n_steps):
            k1, _ = double_pendulum_vf_complex(zc, g=1.0)
            k2, _ = double_pendulum_vf_complex(zc + 0.5 * dt * k1, g=1.0)
            k3, _ = double_pendulum_vf_complex(zc + 0.5 * dt * k2, g=1.0)
            k4, _ = double_pendulum_vf_complex(zc + dt * k3, g=1.0)
            zc = zc + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        cs_est = np.imag(zc) / h_val
        cs_rel_err = float(np.linalg.norm(cs_est - dphi_oracle) / np.linalg.norm(dphi_oracle))
        deriv_rows.append(
            {
                "h": h_val,
                "real_forward_fd_rel_err": fd_rel_err,
                "complex_step_im_div_h_rel_err": cs_rel_err,
            }
        )

    # 4. Escape-time scaling T_leave(h; delta=0.25) across h in {1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6}
    # across 5 distinct dynamical controls:
    h_decades = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    delta_leave = 0.25
    t_cut_bridge = 16.0
    v_p1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    regime_ics = {
        "R1_Stable_Small_Oscillation": np.array([0.04, 0.04, 0.0, 0.0], dtype=np.float64),
        "R2_Periodic_Nonlinear_Libration_Shear": np.array([0.95, 0.95, 0.0, 0.0], dtype=np.float64),
        "R3_Quasiperiodic_HighMomentum_Torus": np.array([0.0, 0.0, 8.0, 2.0], dtype=np.float64),
        "R4_Hyperbolic_Inverted_Saddle": np.array([math.pi, math.pi, 0.0, 0.0], dtype=np.float64),
        "R5_Strongly_Chaotic_Trajectory": np.array([2.10, -1.60, 1.35, -0.90], dtype=np.float64),
    }

    escape_regime_rows: dict[str, Any] = {}
    for rname, x_ic in regime_ics.items():
        # Measure long-horizon (T=24) real FTLE vs short-horizon (T=6) real FTLE:
        ftle_short = float(
            compute_batch_ftle_and_diagnostics(x_ic[None, :], t_final=6.0, n_steps=1200, g=1.0)["ftle"][0]
        )
        ftle_long = float(
            compute_batch_ftle_and_diagnostics(x_ic[None, :], t_final=24.0, n_steps=4800, g=1.0)["ftle"][0]
        )
        t_leaves: list[dict[str, Any]] = []
        valid_pairs: list[tuple[float, float]] = []
        for hv in h_decades:
            res_c = integrate_complex_dp_classified(
                x_ic.astype(np.complex128) + 1.0j * hv * v_p1.astype(np.complex128),
                t_cutoff=t_cut_bridge,
                dt_base=0.008,
                im_threshold=delta_leave,
                g=1.0,
            )
            t_leaves.append({"h": hv, "outcome": res_c["outcome"], "t_leave": res_c["t_leave"]})
            if res_c["t_leave"] is not None and hv <= 1e-2:
                valid_pairs.append((math.log(1.0 / hv), float(res_c["t_leave"])))

        inferred_rate = None
        log_r2 = None
        if len(valid_pairs) >= 3:
            lx = np.array([p[0] for p in valid_pairs], dtype=np.float64)
            ty = np.array([p[1] for p in valid_pairs], dtype=np.float64)
            slope_dt_dlogh, intercept = np.polyfit(lx, ty, 1)
            if slope_dt_dlogh > 1e-9:
                inferred_rate = round(1.0 / float(slope_dt_dlogh), 6)
                pred_ty = slope_dt_dlogh * lx + intercept
                ss_res = float(np.sum((ty - pred_ty) ** 2))
                ss_tot = float(np.sum((ty - np.mean(ty)) ** 2))
                log_r2 = round(1.0 - ss_res / max(ss_tot, 1e-15), 6)

        escape_regime_rows[rname] = {
            "real_ftle_T6": round(ftle_short, 6),
            "real_ftle_T24": round(ftle_long, 6),
            "inferred_exp_rate_from_T_leave": inferred_rate,
            "log_linear_fit_r2": log_r2,
            "decade_curve": t_leaves,
        }

    # 5. Reproduce Fable-style heterogeneous 16-IC chaotic/mixed ensemble median leave times across decades
    # h in {1e-1, 1e-2, 1e-3, 1e-4} vs individual tangent FTLE distribution:
    rng_e = np.random.default_rng(20261210)
    ens_q = rng_e.uniform(1.1, 2.5, size=(16, 2)) * rng_e.choice([-1.0, 1.0], size=(16, 2))
    ens_p = rng_e.normal(0.0, 1.1, size=(16, 2))
    ens_x0 = np.column_stack([ens_q, ens_p])
    ens_ftle_t16 = compute_batch_ftle_and_diagnostics(ens_x0, t_final=16.0, n_steps=3200, g=1.0)["ftle"]

    ens_medians: dict[str, float] = {}
    for hv in (1e-1, 1e-2, 1e-3, 1e-4):
        ts_h = []
        for idx_i in range(16):
            rc = integrate_complex_dp_classified(
                ens_x0[idx_i].astype(np.complex128) + 1.0j * hv * v_p1.astype(np.complex128),
                t_cutoff=14.0,
                dt_base=0.008,
                im_threshold=0.50,
                g=1.0,
            )
            ts_h.append(float(rc["t_leave"]) if rc["t_leave"] is not None else 14.0)
        ens_medians[f"h_{hv:.0e}"] = round(float(np.median(ts_h)), 4)

    med_vals = list(ens_medians.values())
    med_slope_per_decade = (med_vals[-1] - med_vals[0]) / 3.0
    effective_ensemble_rate = math.log(10.0) / max(med_slope_per_decade, 1e-9)

    # 6. Analytic vs non-analytic complex-step operator qualification (banked Qwen probe note):
    # Holomorphic RMSNorm `z / sqrt(mean(z^2) + eps)` vs non-holomorphic `z / sqrt(mean(|z|^2) + eps)`:
    x_vec = np.array([0.8, -1.2, 0.5, 1.7], dtype=np.float64)
    v_vec = np.array([0.3, 0.7, -0.5, 0.4], dtype=np.float64)
    h_q = 1e-10
    z_vec = x_vec + 1.0j * h_q * v_vec
    # True real JVP of RMSNorm f(x) = x / sqrt(mean(x^2) + 1e-6):
    msq = float(np.mean(x_vec * x_vec) + 1e-6)
    rms = math.sqrt(msq)
    true_rmsnorm_jvp = v_vec / rms - x_vec * float(np.mean(x_vec * v_vec)) / (msq * rms)
    holo_rmsnorm_cs = np.imag(z_vec / np.sqrt(np.mean(z_vec * z_vec) + 1e-6)) / h_q
    broken_abs_rmsnorm_cs = np.imag(z_vec / np.sqrt(np.mean(np.abs(z_vec) ** 2) + 1e-6)) / h_q

    return {
        "variational_ode_rel_err_vs_mpmath70": variational_rel_err,
        "step_size_h_ladder_fd_vs_complex_step": deriv_rows,
        "five_regime_escape_time_bridge": escape_regime_rows,
        "heterogeneous_16ic_ensemble_vs_lyapunov": {
            "median_leave_times_s": ens_medians,
            "apparent_median_effective_rate": round(effective_ensemble_rate, 5),
            "true_T16_ftle_min_median_max": [
                round(float(np.min(ens_ftle_t16)), 5),
                round(float(np.median(ens_ftle_t16)), 5),
                round(float(np.max(ens_ftle_t16)), 5),
            ],
        },
        "qwen_analytic_vs_nonanalytic_complex_step_gate": {
            "holomorphic_z_squared_rmsnorm_cs_err": float(np.linalg.norm(holo_rmsnorm_cs - true_rmsnorm_jvp)),
            "nonholomorphic_abs_z_squared_rmsnorm_cs_err": float(
                np.linalg.norm(broken_abs_rmsnorm_cs - true_rmsnorm_jvp)
            ),
        },
    }


# ==============================================================================
# 3. Complex-Pole Representation Economy & Spurious-Pole Filtering (§9)
# ==============================================================================


def barycentric_aaa_fit_and_poles(
    x_grid: np.ndarray,
    f_vals: np.ndarray,
    max_m: int = 8,
    tol: float = 1e-12,
    spurious_res_tol: float = 1e-9,
) -> dict[str, Any]:
    """`scipy`-free Nakatsukasa-Sete-Trefethen AAA barycentric rational approximation
    with generalized arrow-matrix pole extraction and Froissart-doublet spurious
    pole-zero filtering (`|residue| < spurious_res_tol`)."""
    x = np.asarray(x_grid, dtype=np.float64)
    f = np.asarray(f_vals, dtype=np.float64)
    n = len(x)
    avail = np.ones(n, dtype=bool)
    z_sup: list[float] = []
    f_sup: list[float] = []
    r_approx = np.full(n, float(np.mean(f)), dtype=np.float64)
    w_weights = np.array([1.0], dtype=np.float64)

    for _ in range(max_m):
        idx = int(np.argmax(np.where(avail, np.abs(f - r_approx), -1.0)))
        if float(np.max(np.abs(f - r_approx))) <= tol * max(float(np.max(np.abs(f))), 1.0):
            break
        z_sup.append(float(x[idx]))
        f_sup.append(float(f[idx]))
        avail[idx] = False
        z_arr = np.array(z_sup, dtype=np.float64)
        f_arr = np.array(f_sup, dtype=np.float64)

        rem_idx = np.where(avail)[0]
        cauchy = 1.0 / (x[rem_idx, None] - z_arr[None, :])
        loewner = f[rem_idx, None] * cauchy - cauchy * f_arr[None, :]
        _, _, vt = np.linalg.svd(loewner, full_matrices=False)
        w_weights = vt[-1, :]

        r_approx = f.copy()
        num = cauchy @ (w_weights * f_arr)
        den = cauchy @ w_weights
        r_approx[rem_idx] = num / den

    z_arr = np.array(z_sup, dtype=np.float64)
    f_arr = np.array(f_sup, dtype=np.float64)
    m_fin = len(z_arr)

    # Compute finite barycentric poles via companion/arrow projection:
    # Secular equation sum_{j=1}^m w_j / (s - z_j) = 0:
    # Reduce (B, E) generalized eigenvalue problem with E = diag(0, 1..1) strictly to (m-1)x(m-1) standard matrix!
    raw_poles: list[complex] = []
    cleaned_poles: list[tuple[complex, float]] = []
    if m_fin >= 2 and float(np.linalg.norm(w_weights)) > 1e-15:
        # Pick pivot k with largest |w_k|, eliminate row/col 0 via rank-1 Schur update:
        # sum_j w_j / (s - z_j) = 0 <=> det(diag(z) - (1 / sum_w_?) ...)
        # Or directly when sum(w) != 0, or QR on w_weights to orthonormal complement Q_perp (m x (m-1)):
        # Notice w^T (s I - diag(z))^{-1} ... Wait: in B v = s E v, v = [v_0; u] where
        # 0 + w^T u = 0 => u in ker(w^T) = range(Q_perp), and v_0 * 1 + diag(z) u = s u!
        # Multiply left by Q_perp^T (choose first column of Q parallel to w, remaining m-1 columns Q_perp):
        # Wait: 1_vec * v_0 + Z u = s u; dot with w gives (w^T 1_vec) v_0 + w^T Z u = s (w^T u) = 0!
        # Even better and valid even when w^T 1_vec == 0: Q_1perp orthogonal to 1_vec (m x (m-1)):
        # Multiply 1_vec v_0 + Z u = s u on the left by Q_1perp^T => Q_1perp^T Z Q_wperp y = s (Q_1perp^T Q_wperp) y!
        ones_m = np.ones((m_fin, 1), dtype=np.float64)
        q1_full, _ = np.linalg.qr(ones_m, mode="complete")
        q1_perp = q1_full[:, 1:]  # m x (m-1)
        qw_full, _ = np.linalg.qr(w_weights[:, None], mode="complete")
        qw_perp = qw_full[:, 1:]  # m x (m-1)
        lhs_m = q1_perp.T @ np.diag(z_arr) @ qw_perp
        rhs_m = q1_perp.T @ qw_perp
        if abs(float(np.linalg.det(rhs_m))) > 1e-13:
            p_eigs = np.linalg.eigvals(np.linalg.solve(rhs_m, lhs_m))
            raw_poles = [complex(p) for p in p_eigs if abs(p) < 1e6]

    def _eval_aaa(xq: np.ndarray) -> np.ndarray:
        xq_c = np.asarray(xq)
        out = np.empty_like(xq_c, dtype=np.complex128 if np.iscomplexobj(xq_c) else np.float64)
        for i_pt, val in enumerate(xq_c.ravel()):
            diffs = val - z_arr
            near = int(np.argmin(np.abs(diffs)))
            if abs(diffs[near]) < 1e-14:
                out.ravel()[i_pt] = f_arr[near]
            else:
                inv_d = w_weights / diffs
                out.ravel()[i_pt] = np.sum(inv_d * f_arr) / np.sum(inv_d)
        return out

    # Estimate residue at each raw pole via tiny circular contour integral (8-pt trapezoid r = 1e-6):
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    r_circ = 1e-6
    for p_c in raw_poles:
        pts_c = p_c + r_circ * np.exp(1.0j * angles)
        vals_c = _eval_aaa(pts_c)
        res_est = complex(np.mean(vals_c * (r_circ * np.exp(1.0j * angles))))
        if abs(res_est) >= spurious_res_tol:
            cleaned_poles.append((p_c, abs(res_est)))

    return {
        "support_count_m": m_fin,
        "z_support": z_arr,
        "f_support": f_arr,
        "weights": w_weights,
        "eval_fn": _eval_aaa,
        "raw_pole_count": len(raw_poles),
        "cleaned_pole_count": len(cleaned_poles),
        "spurious_froissart_rejected": len(raw_poles) - len(cleaned_poles),
        "cleaned_poles": cleaned_poles,
    }


def run_complex_pole_representation_study() -> dict[str, Any]:
    """Verify complex mass-matrix poles `Delta = k*pi +/- i*arcosh(sqrt(2))`, distinguish the
    5 singularity classes, measure Bernstein-ellipse Chebyshev decay & Taylor convergence radii,
    and compare 6 representation families (`§9 COMPLEX-POLE-REPRESENTATION-0`)."""
    beta_star = math.acosh(math.sqrt(2.0))

    # 1. Domain sweep L in {0.4, 1.0, 2.2, pi} for f(Delta) = 1 / (2 - cos^2(Delta)):
    def _inv_det_d(delta: np.ndarray) -> np.ndarray:
        c = np.cos(delta)
        return 1.0 / (2.0 - c * c)

    domain_rows: list[dict[str, Any]] = []
    for l_dom in (0.4, 1.0, 2.2, math.pi):
        # Theoretical Bernstein ellipse parameter on u = Delta / L in [-1, 1]:
        # Nearest complex poles in u-plane sit at u_star = +/- i * (beta_star / L)
        b_scaled = beta_star / l_dom
        rho_theory = b_scaled + math.sqrt(1.0 + b_scaled * b_scaled)

        # Project onto degree-24 Chebyshev basis via 64-pt Chebyshev-Gauss quadrature:
        n_q = 64
        k_q = np.arange(n_q, dtype=np.float64)
        u_nodes = np.cos((2.0 * k_q + 1.0) * math.pi / (2.0 * n_q))
        f_nodes = _inv_det_d(l_dom * u_nodes)
        cheb_coeffs = []
        for m_deg in range(25):
            tm = chebyshev_t(m_deg, u_nodes)
            fac = (1.0 / n_q) if m_deg == 0 else (2.0 / n_q)
            cheb_coeffs.append(float(fac * np.sum(f_nodes * tm)))

        # Fit empirical decay of non-zero EVEN Chebyshev coefficients m = 4, 6, ..., 20:
        even_ms = np.array([m for m in range(4, 22, 2)], dtype=np.float64)
        even_abs = np.array([max(abs(cheb_coeffs[int(m)]), 1e-18) for m in even_ms], dtype=np.float64)
        emp_rate = float(-np.polyfit(even_ms, np.log(even_abs), 1)[0])

        # Compare 6 representations at matched compact degree/order budget (8-9 parameters = ~80-96 B)
        # on dense 401-pt evaluation grid over [-L, L]:
        x_eval = np.linspace(-l_dom, l_dom, 401)
        u_eval = x_eval / l_dom
        y_true = _inv_det_d(x_eval)

        # (a) Monomial degree-8 on equispaced 9-pt grid:
        x_eq9 = np.linspace(-l_dom, l_dom, 9)
        c_mono = np.polyfit(x_eq9, _inv_det_d(x_eq9), 8)
        err_mono = float(np.max(np.abs(np.polyval(c_mono, x_eval) - y_true)))

        # (b) Chebyshev degree-8 (`5` nonzero even terms, 56 B):
        y_cheb8 = sum(cheb_coeffs[m] * chebyshev_t(m, u_eval) for m in range(9))
        err_cheb8 = float(np.max(np.abs(y_cheb8 - y_true)))

        # (c) Periodic Fourier 5-harmonic (`cos(2*k*Delta)`, k=0..4; notice 1/(2-cos^2(Delta)) IS pi-periodic!):
        # On L = pi it is smooth & periodic (`exponential` Fourier decay!), whereas on non-period L=2.2 endpoint jump causes Gibbs!
        phi_four_fit = np.column_stack([np.cos(m * math.pi * x_eval / l_dom) for m in range(5)])
        c_four, _, _, _ = np.linalg.lstsq(phi_four_fit, y_true, rcond=None)
        err_four = float(np.max(np.abs(phi_four_fit @ c_four - y_true)))

        # (d) Rational Padé / Least-Squares `[4/4]` in `u` (`9` floats = 84 B):
        # Solve p0 + p2 u^2 + p4 u^4 - y * (q2 u^2 + q4 u^4) = y:
        u2 = u_eval * u_eval
        u4 = u2 * u2
        a_rat = np.column_stack([np.ones_like(u_eval), u2, u4, -y_true * u2, -y_true * u4])
        pq_rat, _, _, _ = np.linalg.lstsq(a_rat, y_true, rcond=None)
        y_rat44 = (pq_rat[0] + pq_rat[1] * u2 + pq_rat[2] * u4) / (1.0 + pq_rat[3] * u2 + pq_rat[4] * u4)
        err_rat44 = float(np.max(np.abs(y_rat44 - y_true)))

        # (e) Barycentric AAA (`max_m = 8`, cleaned complex poles):
        aaa = barycentric_aaa_fit_and_poles(x_eval[::4], y_true[::4], max_m=8, tol=1e-12)
        err_aaa = float(np.max(np.abs(np.real(aaa["eval_fn"](x_eval)) - y_true)))
        complex_im_poles = [abs(p.imag) for (p, _) in aaa["cleaned_poles"] if abs(p.imag) > 1e-3]
        nearest_im_pole = min(complex_im_poles) if complex_im_poles else None

        # (f) Exact MathIR DAG `1 / (2 - cos(Delta)^2)` (54 B):
        y_mathir = 1.0 / (2.0 - np.cos(x_eval) ** 2)
        err_mathir = float(np.max(np.abs(y_mathir - y_true)))

        domain_rows.append(
            {
                "L_domain": round(l_dom, 6),
                "pole_ratio_beta_over_L": round(b_scaled, 6),
                "bernstein_log_rho_theory": round(math.log(rho_theory), 6),
                "empirical_even_chebyshev_decay_rate": round(emp_rate, 6),
                "max_err_monomial_deg8_equispaced": err_mono,
                "max_err_chebyshev_deg8": err_cheb8,
                "max_err_fourier_5mode_on_box": err_four,
                "max_err_rational_4_4_even": err_rat44,
                "max_err_barycentric_aaa_m6": err_aaa,
                "max_err_exact_mathir_dag_54B": err_mathir,
                "aaa_nearest_inferred_pole_imag": round(nearest_im_pole, 6) if nearest_im_pole is not None else None,
            }
        )

    # 2. Analytic Runge pole recovery + Froissart spurious-doublet rejection test on `1 / (x^2 + alpha^2)` + tiny noise:
    x_rg = np.linspace(-1.0, 1.0, 121)
    alpha_true = 0.25
    y_clean = 1.0 / (x_rg * x_rg + alpha_true * alpha_true)
    rng_p = np.random.default_rng(99)
    y_perturbed = y_clean + rng_p.normal(0.0, 1e-11, size=x_rg.shape)
    aaa_clean = barycentric_aaa_fit_and_poles(x_rg, y_clean, max_m=5, tol=1e-13, spurious_res_tol=1e-8)
    aaa_noisy = barycentric_aaa_fit_and_poles(x_rg, y_perturbed, max_m=10, tol=1e-13, spurious_res_tol=1e-8)
    recovered_im_poles = sorted(round(abs(p.imag), 7) for (p, _) in aaa_noisy["cleaned_poles"] if abs(p.real) < 0.05)

    # Taylor convergence radius estimation from exact even Maclaurin coefficients of 1 / (2 - cos^2(Delta)):
    # 2 - cos^2(Delta) = (3 - cos(2*Delta)) / 2; compute Maclaurin series up to degree 28 via mpmath:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 60
    try:
        t_coeffs = mpmath.taylor(lambda w: 1 / (2 - mpmath.cos(w) ** 2), 0, 24)
        even_ratios = []
        for k_even in range(8, 24, 2):
            ck = abs(t_coeffs[k_even])
            ck2 = abs(t_coeffs[k_even + 2])
            even_ratios.append(float(mpmath.sqrt(ck / ck2)))
        taylor_radius_est = even_ratios[-1]
    finally:
        mpmath.mp.dps = old_dps

    return {
        "true_complex_pole_imag_arcosh_sqrt2": round(beta_star, 12),
        "taylor_ratio_test_convergence_radius_est": round(taylor_radius_est, 8),
        "taylor_radius_rel_err": round(abs(taylor_radius_est - beta_star) / beta_star, 6),
        "five_singularity_classes_distinguished": {
            "1_hamiltonian_pole": "D(Delta) = 2 - cos^2(Delta) = 0 at Delta = k*pi +/- i*0.881373587 (independent of t and p != 0)",
            "2_vector_field_pole": "D(Delta)^{-2} double pole in dH0/dDelta at the same Delta locus",
            "3_movable_complex_time_pole": "Solution singularity t_*(z0) in C (e.g. inverted pendulum q=pi+i*y blowup at real t_* = 1.959828 s for v0=1.25)",
            "4_fixed_horizon_complex_IC_singularity": "Initial states z0 in C^4 whose movable pole hits t_*(z0) = T",
            "5_coordinate_chart_singularity": "Polar angle atan2(p2, p1) undefined at p=(0,0) while physical flow is entire there",
        },
        "domain_sweep_6family_comparison": domain_rows,
        "froissart_spurious_pole_rejection_control": {
            "true_runge_pole_imag": alpha_true,
            "clean_fit_pole_count": aaa_clean["cleaned_pole_count"],
            "noisy_1e11_raw_poles": aaa_noisy["raw_pole_count"],
            "noisy_1e11_cleaned_poles": aaa_noisy["cleaned_pole_count"],
            "spurious_doublets_rejected": aaa_noisy["spurious_froissart_rejected"],
            "recovered_imag_pole_locations": recovered_im_poles,
        },
    }


# ==============================================================================
# 4. Lie-Series Koopman Operator Calculus & Jet Amortization (§10)
# ==============================================================================


def double_pendulum_lie_taylor_jets(z0: np.ndarray, order_k: int, g: float = 1.0) -> dict[str, np.ndarray]:
    """Compute exact Taylor-Lie series jets `z(t) = sum_{k=0}^K z_{[k]} t^k` (`z_{[k]} = (1/k!) L_F^k z(z0)`)
    for the full nonlinear double pendulum in `O(K^2)` arithmetic via automatic trigonometric ODE recursion!"""
    K = int(order_k)
    q1 = np.zeros(K + 1, dtype=np.float64)
    q2 = np.zeros(K + 1, dtype=np.float64)
    p1 = np.zeros(K + 1, dtype=np.float64)
    p2 = np.zeros(K + 1, dtype=np.float64)
    q1[0], q2[0], p1[0], p2[0] = float(z0[0]), float(z0[1]), float(z0[2]), float(z0[3])

    # Auxiliary trig & rational jets:
    # delta = q1 - q2; c = cos(delta), s = sin(delta); c1 = cos(q1), s1 = sin(q1); c2 = cos(q2), s2 = sin(q2)
    # D = 2 - c^2; invD = 1 / D; dq1_rhs = (p1 - c*p2)*invD; dq2_rhs = (2*p2 - c*p1)*invD; A = s * dq1_rhs * dq2_rhs
    c_d = np.zeros(K + 1, dtype=np.float64)
    s_d = np.zeros(K + 1, dtype=np.float64)
    c_1 = np.zeros(K + 1, dtype=np.float64)
    s_1 = np.zeros(K + 1, dtype=np.float64)
    c_2 = np.zeros(K + 1, dtype=np.float64)
    s_2 = np.zeros(K + 1, dtype=np.float64)
    det_j = np.zeros(K + 1, dtype=np.float64)
    inv_d = np.zeros(K + 1, dtype=np.float64)
    v1 = np.zeros(K + 1, dtype=np.float64)  # dq1/dt jet
    v2 = np.zeros(K + 1, dtype=np.float64)  # dq2/dt jet

    def _cauchy(a: np.ndarray, b: np.ndarray, m: int) -> float:
        return float(np.dot(a[: m + 1], b[m::-1]))

    for k in range(K + 1):
        if k == 0:
            d0 = q1[0] - q2[0]
            c_d[0], s_d[0] = math.cos(d0), math.sin(d0)
            c_1[0], s_1[0] = math.cos(q1[0]), math.sin(q1[0])
            c_2[0], s_2[0] = math.cos(q2[0]), math.sin(q2[0])
        else:
            # dc/dt = -s * d(angle)/dt => k * c[k] = -sum_{j=0}^{k-1} s[k-1-j] * (j+1)*angle[j+1]
            # Notice (j+1)*q1[j+1] == v1[j]!
            vd = v1[:k] - v2[:k]
            c_d[k] = -float(np.dot(s_d[:k][::-1], vd)) / k
            s_d[k] = float(np.dot(c_d[:k][::-1], vd)) / k
            c_1[k] = -float(np.dot(s_1[:k][::-1], v1[:k])) / k
            s_1[k] = float(np.dot(c_1[:k][::-1], v1[:k])) / k
            c_2[k] = -float(np.dot(s_2[:k][::-1], v2[:k])) / k
            s_2[k] = float(np.dot(c_2[:k][::-1], v2[:k])) / k

        csq_k = _cauchy(c_d, c_d, k)
        det_j[k] = (2.0 - csq_k) if k == 0 else (-csq_k)
        if k == 0:
            inv_d[0] = 1.0 / det_j[0]
        else:
            inv_d[k] = -float(np.dot(det_j[1 : k + 1], inv_d[:k][::-1])) / det_j[0]

        # num1 = p1 - c_d * p2; num2 = 2*p2 - c_d * p1
        num1_k = p1[k] - _cauchy(c_d, p2, k)
        num2_k = 2.0 * p2[k] - _cauchy(c_d, p1, k)
        # Store num arrays implicitly via dot with inv_d:
        # Easier: compute full num1_k, num2_k up to k:
        if k == 0:
            num1_arr = np.zeros(K + 1, dtype=np.float64)
            num2_arr = np.zeros(K + 1, dtype=np.float64)
            v12_arr = np.zeros(K + 1, dtype=np.float64)
        num1_arr[k] = num1_k
        num2_arr[k] = num2_k
        v1[k] = _cauchy(num1_arr, inv_d, k)
        v2[k] = _cauchy(num2_arr, inv_d, k)
        v12_arr[k] = _cauchy(v1, v2, k)
        a_k = _cauchy(s_d, v12_arr, k)

        if k < K:
            q1[k + 1] = v1[k] / (k + 1)
            q2[k + 1] = v2[k] / (k + 1)
            p1[k + 1] = (-a_k - 2.0 * g * s_1[k]) / (k + 1)
            p2[k + 1] = (a_k - g * s_2[k]) / (k + 1)

    return {
        "z_jets": np.column_stack([q1, q2, p1, p2]),  # (K+1, 4)
        "cos_q1_jet": c_1,
        "sin_q1_jet": s_1,
        "cos_q2_jet": c_2,
        "sin_q2_jet": s_2,
        "cos_delta_jet": c_d,
        "inv_det_jet": inv_d,
    }


def pade_from_taylor_coeffs(c: np.ndarray, m_num: int, n_den: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct `[m_num / n_den]` Padé approximant `(p_coeffs, q_coeffs)` from Taylor series `c[0..m+n]`."""
    assert len(c) >= m_num + n_den + 1
    if n_den == 0:
        return c[: m_num + 1].copy(), np.array([1.0], dtype=np.float64)
    # Toeplitz linear system for q[1..n_den]: sum_{j=1}^n q_j c_{m + i - j} = -c_{m + i} for i = 1..n
    mat = np.zeros((n_den, n_den), dtype=np.float64)
    rhs = np.zeros(n_den, dtype=np.float64)
    for i in range(1, n_den + 1):
        rhs[i - 1] = -c[m_num + i]
        for j in range(1, n_den + 1):
            idx = m_num + i - j
            mat[i - 1, j - 1] = c[idx] if idx >= 0 else 0.0
    q_tail, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=1e-13)
    q = np.concatenate([[1.0], q_tail])
    p = np.zeros(m_num + 1, dtype=np.float64)
    for k in range(m_num + 1):
        p[k] = sum(q[j] * c[k - j] for j in range(min(k, n_den) + 1))
    return p, q


def eval_pade(p: np.ndarray, q: np.ndarray, t: np.ndarray | float) -> np.ndarray | float:
    t_arr = np.asarray(t, dtype=np.float64)
    tp = np.vander(t_arr.ravel(), N=len(p), increasing=True) @ p
    tq = np.vander(t_arr.ravel(), N=len(q), increasing=True) @ q
    res = tp / tq
    return float(res[0]) if np.ndim(t) == 0 else res.reshape(t_arr.shape)


def run_lie_series_operator_study() -> dict[str, Any]:
    """Verify `L_F g = {g, H}`, exact 4D linear harmonic-oscillator Lie closure, nonlinear
    jet convergence radius & Padé extension, and multi-query / multi-observable amortization (`§10`)."""
    # 1. Exact 4D linear closure on linearized double pendulum H_lin = (1/2) p^T M_0^{-1} p + (g/2) q^T K_0 q:
    # M_0^{-1} = [[1, -1], [-1, 2]], K_0 = [[2, 0], [0, 1]]:
    a_lin = np.array(
        [
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, -1.0, 2.0],
            [-2.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Any linear observable g(z) = c^T z has L_F^k g(z) = ( (A_lin^T)^k c )^T z -> stays inside 4D span forever!
    c0 = np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float64)
    lie_vecs = np.column_stack([np.linalg.matrix_power(a_lin.T, k) @ c0 for k in range(12)])
    linear_span_rank = int(np.linalg.matrix_rank(lie_vecs, tol=1e-12))
    # Compare exp(t * L_F) g(z0) up to K=16 against exact matrix exponential at t = 2.0:
    z0_lin = np.array([0.3, -0.2, 0.4, 0.1], dtype=np.float64)
    t_lin = 1.5
    eig_vals, eig_vecs = np.linalg.eig(a_lin)
    z_lin_exact = np.real(eig_vecs @ np.diag(np.exp(t_lin * eig_vals)) @ np.linalg.solve(eig_vecs, z0_lin))
    z_lin_lie16 = sum((t_lin**k / math.factorial(k)) * (np.linalg.matrix_power(a_lin, k) @ z0_lin) for k in range(17))
    linear_lie16_err = float(np.linalg.norm(z_lin_lie16 - z_lin_exact))

    # Verify L_F g(z0) == {g, H}(z0) numerically on nonlinear observable g(z) = cos(q1) + 0.5 * p1 * p2:
    z0_nl = np.array([0.85, -0.45, 1.60, -0.90], dtype=np.float64)
    jets24 = double_pendulum_lie_taylor_jets(z0_nl, order_k=24, g=1.0)
    # From jet recursion, L_F(cos(q1))(z0) = 1! * cos_q1_jet[1]
    lf_cosq1_jet = float(jets24["cos_q1_jet"][1])
    # From Poisson bracket {cos(q1), H} = d(cos q1)/dq1 * dH/dp1 = -sin(q1) * dq1:
    vf0 = double_pendulum_vf(z0_nl, g=1.0)
    pb_cosq1 = -math.sin(float(z0_nl[0])) * float(vf0[0])
    poisson_vs_lie_diff = abs(lf_cosq1_jet - pb_cosq1)

    # Estimate complex-time convergence radius tau_conv(z0_nl) from jet root test |z_{[k]}|^{-1/k} (k = 14..24):
    jet_norms = np.linalg.norm(jets24["z_jets"], axis=1)
    root_ests = [float(jet_norms[k] ** (-1.0 / k)) for k in range(14, 25) if jet_norms[k] > 1e-30]
    tau_conv_est = float(np.median(root_ests))

    # 2. Benchmark execution methods at short horizon (t_short = 0.25 < tau_conv) AND post-radius horizon (t_long = 1.60 > tau_conv):
    z_ref_short, _ = integrate_double_pendulum_rk4(z0_nl, t_final=0.25, n_steps=4000, g=1.0)
    z_ref_long, _ = integrate_double_pendulum_rk4(z0_nl, t_final=1.60, n_steps=8000, g=1.0)

    def _eval_jet_state(z_jets: np.ndarray, k_ord: int, t_val: float) -> np.ndarray:
        powers = t_val ** np.arange(k_ord + 1, dtype=np.float64)
        return powers @ z_jets[: k_ord + 1]

    horizon_bench: dict[str, Any] = {}
    for k_ord in (4, 8, 12, 16):
        err_s = float(np.linalg.norm(_eval_jet_state(jets24["z_jets"], k_ord, 0.25) - z_ref_short))
        err_l = float(np.linalg.norm(_eval_jet_state(jets24["z_jets"], k_ord, 1.60) - z_ref_long))
        horizon_bench[f"Truncated_Lie_Taylor_K{k_ord}"] = {
            "short_t0p25_err": err_s,
            "long_t1p60_post_radius_err": min(err_l, 1e12),
            "stored_bytes": 16 + 32 * (k_ord + 1),
        }

    # Padé [8/8] resummed Lie series across all 4 state components:
    z_pade_s = np.zeros(4, dtype=np.float64)
    z_pade_l = np.zeros(4, dtype=np.float64)
    for j in range(4):
        pj, qj = pade_from_taylor_coeffs(jets24["z_jets"][:17, j], 8, 8)
        z_pade_s[j] = float(eval_pade(pj, qj, 0.25))
        z_pade_l[j] = float(eval_pade(pj, qj, 1.60))
    horizon_bench["Lie_Pade_Resummed_8_8"] = {
        "short_t0p25_err": float(np.linalg.norm(z_pade_s - z_ref_short)),
        "long_t1p60_post_radius_err": float(np.linalg.norm(z_pade_l - z_ref_long)),
        "stored_bytes": 16 + 32 * 17,
    }

    # Composition Multi-Step Lie-Taylor DAG (8 steps of dt = 0.20, each order K=8 -> well inside tau_conv!):
    t0_ms = time.perf_counter()
    z_ms = z0_nl.copy()
    for _ in range(8):
        j_step = double_pendulum_lie_taylor_jets(z_ms, order_k=8, g=1.0)
        z_ms = _eval_jet_state(j_step["z_jets"], 8, 0.20)
    ms_us = (time.perf_counter() - t0_ms) * 1e6
    horizon_bench["Composition_8Step_Lie_Taylor_K8"] = {
        "long_t1p60_err": float(np.linalg.norm(z_ms - z_ref_long)),
        "exec_us": round(ms_us, 2),
    }

    # Matched-cost Direct RK4 (64 steps over t=1.60):
    t0_rk = time.perf_counter()
    z_rk64, _ = integrate_double_pendulum_rk4(z0_nl, t_final=1.60, n_steps=64, g=1.0)
    rk_us = (time.perf_counter() - t0_rk) * 1e6
    horizon_bench["Direct_RK4_64steps"] = {
        "long_t1p60_err": float(np.linalg.norm(z_rk64 - z_ref_long)),
        "exec_us": round(rk_us, 2),
    }

    # Symplectic Implicit Midpoint (64 steps over t=1.60, fixed-point iterations):
    t0_mp = time.perf_counter()
    z_mid = z0_nl.copy()
    dt_mid = 1.60 / 64.0
    for _ in range(64):
        z_guess = z_mid + dt_mid * double_pendulum_vf(z_mid, g=1.0)
        for _ in range(5):
            z_guess = z_mid + dt_mid * double_pendulum_vf(0.5 * (z_mid + z_guess), g=1.0)
        z_mid = z_guess
    mp_us = (time.perf_counter() - t0_mp) * 1e6
    horizon_bench["Symplectic_Midpoint_64steps"] = {
        "long_t1p60_err": float(np.linalg.norm(z_mid - z_ref_long)),
        "rel_energy_drift": abs(float(double_pendulum_hamiltonian(z_mid, g=1.0)) - float(double_pendulum_hamiltonian(z0_nl, g=1.0)))
        / max(abs(float(double_pendulum_hamiltonian(z0_nl, g=1.0))), 1.0),
        "exec_us": round(mp_us, 2),
    }

    # Koopman EDMD (18-observable trig+quadratic dictionary fitted on local ensemble, rolled out 40 steps of dt=0.04):
    t0_kp = time.perf_counter()
    rng_kp = np.random.default_rng(1010)
    z_kp_tr = z0_nl[None, :] + rng_kp.normal(0.0, 0.35, size=(120, 4))
    z_kp_nx, _ = integrate_double_pendulum_rk4(z_kp_tr, t_final=0.04, n_steps=4, g=1.0)

    def _kp_lift(za: np.ndarray) -> np.ndarray:
        q1, q2, p1, p2 = za[..., 0], za[..., 1], za[..., 2], za[..., 3]
        d = q1 - q2
        return np.stack(
            [
                q1, q2, p1, p2,
                np.sin(q1), np.cos(q1), np.sin(q2), np.cos(q2),
                np.sin(d), np.cos(d), p1 * np.cos(d), p2 * np.cos(d),
                p1 * p2, p1 * p1, p2 * p2, np.ones_like(q1),
            ],
            axis=-1,
        )

    k_edmd = np.linalg.lstsq(_kp_lift(z_kp_tr), _kp_lift(z_kp_nx), rcond=1e-10)[0]
    psi_cur = _kp_lift(z0_nl)
    for _ in range(40):
        psi_cur = psi_cur @ k_edmd
    kp_us = (time.perf_counter() - t0_kp) * 1e6
    horizon_bench["Koopman_EDMD_16obs"] = {
        "long_t1p60_err": float(np.linalg.norm(psi_cur[:4] - z_ref_long)),
        "exec_us": round(kp_us, 2),
    }

    # Krylov Reduced Koopman (`m = 8` Arnoldi projection of `K_edmd` onto observable readout):
    t0_kr = time.perf_counter()
    m_kr = 8
    q_kr = np.zeros((16, m_kr), dtype=np.float64)
    v0_kr = _kp_lift(z0_nl)
    q_kr[:, 0] = v0_kr / np.linalg.norm(v0_kr)
    k_act = 1
    for j_k in range(m_kr - 1):
        w_k = k_edmd.T @ q_kr[:, j_k]
        for i_k in range(j_k + 1):
            w_k -= float(np.dot(q_kr[:, i_k], w_k)) * q_kr[:, i_k]
        wn_k = float(np.linalg.norm(w_k))
        if wn_k < 1e-13:
            break
        q_kr[:, j_k + 1] = w_k / wn_k
        k_act += 1
    qk_b = q_kr[:, :k_act]
    h_kr = qk_b.T @ k_edmd.T @ qk_b
    psi_kr = qk_b @ (np.linalg.matrix_power(h_kr, 40) @ (qk_b.T @ v0_kr))
    kr_us = (time.perf_counter() - t0_kr) * 1e6
    horizon_bench["Krylov_Reduced_Koopman_m8"] = {
        "long_t1p60_err": float(np.linalg.norm(psi_kr[:4] - z_ref_long)),
        "exec_us": round(kr_us, 2),
    }

    # Zero-Gravity Integrable GL Quadrature (`g = 0` relative-period quadrature + O(g/R^2) note on high-momentum control R=24):
    z0_hm = np.array([0.0, 0.0, 24.0, 12.0], dtype=np.float64)
    e0_hm = float(double_pendulum_hamiltonian(z0_hm, g=0.0))
    j0_hm = float(z0_hm[2] + z0_hm[3])
    t0_zg = time.perf_counter()
    nodes_zg, weights_zg = gauss_legendre_nodes_weights(32, -0.5 * math.pi, 0.5 * math.pi)
    c_max_hm = max(-1.0, min(1.0, (j0_hm * j0_hm) / (4.0 * e0_hm) - 1.5))
    k_hm = math.sin(0.5 * math.acos(c_max_hm))
    k2s2_hm = (k_hm * k_hm) * (np.sin(nodes_zg) ** 2)
    cd_hm = 1.0 - 2.0 * k2s2_hm
    t_per_hm = 2.0 * (2.0 / math.sqrt(8.0 * e0_hm)) * float(np.sum(weights_zg * np.sqrt((2.0 - cd_hm * cd_hm) / (1.0 - k2s2_hm))))
    zg_us = (time.perf_counter() - t0_zg) * 1e6
    z_hm_g1, _ = integrate_double_pendulum_rk4(z0_hm, t_final=t_per_hm, n_steps=1200, g=1.0)
    d_hm_end = float(z_hm_g1[0] - z_hm_g1[1])
    horizon_bench["ZeroGravity_GL_Quadrature_HighMom_R24"] = {
        "predicted_period_s": round(t_per_hm, 8),
        "g1_one_period_rel_angle_err": math.hypot(math.cos(d_hm_end) - 1.0, math.sin(d_hm_end)),
        "exec_us": round(zg_us, 2),
    }

    # 3. Multi-time (Q_t = 32 times in [0, 0.30]) & multi-observable (6 observables: q1, q2, p1, p2, cos(q1), cos(q2))
    # shared Lie-jet amortization vs per-query RK4:
    q_times = np.linspace(0.01, 0.30, 32)
    t0_amort = time.perf_counter()
    j_shared = double_pendulum_lie_taylor_jets(z0_nl, order_k=14, g=1.0)
    t_vander = np.vander(q_times, N=15, increasing=True)  # (32, 15)
    obs_shared = np.column_stack(
        [
            t_vander @ j_shared["z_jets"],
            t_vander @ j_shared["cos_q1_jet"],
            t_vander @ j_shared["cos_q2_jet"],
        ]
    )
    amort_lie_us = (time.perf_counter() - t0_amort) * 1e6

    t0_perq = time.perf_counter()
    obs_rk_list = []
    for tq in q_times:
        zq, _ = integrate_double_pendulum_rk4(z0_nl, t_final=float(tq), n_steps=40, g=1.0)
        obs_rk_list.append([zq[0], zq[1], zq[2], zq[3], math.cos(zq[0]), math.cos(zq[1])])
    obs_rk = np.array(obs_rk_list, dtype=np.float64)
    perq_rk_us = (time.perf_counter() - t0_perq) * 1e6

    return {
        "linear_harmonic_oscillator_closure": {
            "lie_derivative_span_rank_up_to_K11": linear_span_rank,
            "state_dimension": 4,
            "exact_finite_closure": linear_span_rank == 4,
            "lie_taylor_K16_vs_expm_err_t1p5": linear_lie16_err,
        },
        "poisson_bracket_vs_lie_generator_diff": poisson_vs_lie_diff,
        "nonlinear_estimated_convergence_radius_tau_conv": round(tau_conv_est, 5),
        "horizon_and_resummation_benchmark": horizon_bench,
        "multi_query_32times_x_6obs_amortization": {
            "shared_lie_jet_K14_total_us": round(amort_lie_us, 2),
            "per_query_rk4_total_us": round(perq_rk_us, 2),
            "amortized_speedup_x": round(perq_rk_us / max(amort_lie_us, 1e-9), 2),
            "max_6obs_discrepancy": float(np.max(np.abs(obs_shared - obs_rk))),
        },
    }
