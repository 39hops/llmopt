#!/usr/bin/env python3
"""Learning Dynamics, Phase-Space Portraits, Classical Dynamical Reference
Systems (Logistic Map, Harmonic Oscillator, Hamiltonian Double Pendulum),
Precision Horizon, Edge of Stability, and Parameter Divergence vs Functional
Convergence (`LEARNING-DYNAMICS-AND-STABILITY-1`, §4A–§4E).
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ============================================================================
# Pure-NumPy Kuhn-Munkres (Hungarian) + Hyperoctahedral 2-Layer Alignment
# ============================================================================


def _linear_sum_assignment_np(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) Kuhn-Munkres min-cost bipartite matching in pure NumPy
    (preserves `llmopt`'s `scipy`-free runtime contract)."""
    c = np.asarray(cost, dtype=np.float64)
    n, m = c.shape
    assert n <= m
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_ind = np.zeros(n, dtype=np.int64)
    for j in range(1, m + 1):
        if p[j] > 0:
            col_ind[p[j] - 1] = j - 1
    return np.arange(n, dtype=np.int64), col_ind


def _align_2layer_tanh_hyperoctahedral(
    params_ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    params_mov: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_sweeps: int = 5,
) -> float:
    """Align `params_mov = (W1, b1, W2, b2, W3, b3)` onto `params_ref` over the exact
    odd-activation hyperoctahedral symmetry group `B_{H1} x B_{H2}` (`tanh(-z) = -tanh(z)`)
    via alternating signed bipartite matching (Git-Re-Basin with signs).
    Returns `min_{g in B_H1 x B_H2} ||theta_ref - g . theta_mov||_2`."""
    w1_r, b1_r, w2_r, b2_r, w3_r, b3_r = [np.array(x, dtype=np.float64, copy=True) for x in params_ref]
    w1_m, b1_m, w2_m, b2_m, w3_m, b3_m = [np.array(x, dtype=np.float64, copy=True) for x in params_mov]
    h1 = w1_r.shape[0]
    h2 = w2_r.shape[0]

    for _ in range(n_sweeps):
        # Match Layer 1 (`i_ref` <- `s * j_mov`): affects `(W1[i], b1[i])` and column `W2[:, i]`
        cost1 = np.zeros((h1, h1), dtype=np.float64)
        sign1 = np.ones((h1, h1), dtype=np.float64)
        for i in range(h1):
            for j in range(h1):
                c_pos = (
                    np.sum((w1_r[i] - w1_m[j]) ** 2)
                    + (b1_r[i] - b1_m[j]) ** 2
                    + np.sum((w2_r[:, i] - w2_m[:, j]) ** 2)
                )
                c_neg = (
                    np.sum((w1_r[i] + w1_m[j]) ** 2)
                    + (b1_r[i] + b1_m[j]) ** 2
                    + np.sum((w2_r[:, i] + w2_m[:, j]) ** 2)
                )
                if c_neg < c_pos:
                    cost1[i, j] = c_neg
                    sign1[i, j] = -1.0
                else:
                    cost1[i, j] = c_pos
                    sign1[i, j] = 1.0
        _, col1 = _linear_sum_assignment_np(cost1)
        s1 = np.array([sign1[i, col1[i]] for i in range(h1)], dtype=np.float64)
        w1_m = w1_m[col1] * s1[:, None]
        b1_m = b1_m[col1] * s1
        w2_m = w2_m[:, col1] * s1[None, :]

        # Match Layer 2 (`i_ref` <- `s * j_mov`): affects `(W2[i, :], b2[i])` and column `W3[:, i]`
        cost2 = np.zeros((h2, h2), dtype=np.float64)
        sign2 = np.ones((h2, h2), dtype=np.float64)
        for i in range(h2):
            for j in range(h2):
                c_pos = (
                    np.sum((w2_r[i] - w2_m[j]) ** 2)
                    + (b2_r[i] - b2_m[j]) ** 2
                    + np.sum((w3_r[:, i] - w3_m[:, j]) ** 2)
                )
                c_neg = (
                    np.sum((w2_r[i] + w2_m[j]) ** 2)
                    + (b2_r[i] + b2_m[j]) ** 2
                    + np.sum((w3_r[:, i] + w3_m[:, j]) ** 2)
                )
                if c_neg < c_pos:
                    cost2[i, j] = c_neg
                    sign2[i, j] = -1.0
                else:
                    cost2[i, j] = c_pos
                    sign2[i, j] = 1.0
        _, col2 = _linear_sum_assignment_np(cost2)
        s2 = np.array([sign2[i, col2[i]] for i in range(h2)], dtype=np.float64)
        w2_m = w2_m[col2] * s2[:, None]
        b2_m = b2_m[col2] * s2
        w3_m = w3_m[:, col2] * s2[None, :]

    sq = (
        np.sum((w1_r - w1_m) ** 2)
        + np.sum((b1_r - b1_m) ** 2)
        + np.sum((w2_r - w2_m) ** 2)
        + np.sum((b2_r - b2_m) ** 2)
        + np.sum((w3_r - w3_m) ** 2)
        + np.sum((b3_r - b3_m) ** 2)
    )
    return float(np.sqrt(max(0.0, sq)))


# ============================================================================
# §4A: Exact Momentum Quadratic Stability, Spiral Roots & Update Starvation
# ============================================================================


def _run_4a_analytical_momentum_and_conditioning() -> dict[str, Any]:
    """Verify exact roots of Heavy-Ball momentum `r^2 - (1 + beta - eta*lam)*r + beta = 0`:
      - Overdamped real roots: `0 < eta*lam < (1 - sqrt(beta))^2`
      - Critical damping: `eta*lam = (1 - sqrt(beta))^2`, `r_+ = r_- = sqrt(beta)`
      - Complex-conjugate spiral disk: `(1 - sqrt(beta))^2 < eta*lam < (1 + sqrt(beta))^2`, `|r_+-| == sqrt(beta)`
      - High-curvature real oscillatory: `(1 + sqrt(beta))^2 < eta*lam < 2*(1 + beta)`
      - Divergence threshold: `eta*lam > 2*(1 + beta)`
    Plus multidimensional Hilbert conditioning & precision update-starvation floor."""
    beta_ref = 0.81  # sqrt(beta) == 0.9 exactly!
    crit_low = (1.0 - math.sqrt(beta_ref)) ** 2  # 0.01
    crit_high = (1.0 + math.sqrt(beta_ref)) ** 2  # 3.61
    div_bound = 2.0 * (1.0 + beta_ref)  # 3.62

    probe_points = [
        ("overdamped", 0.004),
        ("critical_damping", crit_low),
        ("underdamped_spiral_mid", 1.00),
        ("underdamped_spiral_fast", 2.80),
        ("oscillatory_real_near_edge", 3.615),
        ("stability_boundary", div_bound),
        ("divergent_supercritical", 3.70),
    ]
    regime_checks: list[dict[str, Any]] = []
    max_complex_mod_err = 0.0
    max_matrix_eig_err = 0.0

    for label, el in probe_points:
        b_coef = -(1.0 + beta_ref - el)
        disc = b_coef * b_coef - 4.0 * beta_ref
        r1 = 0.5 * (-b_coef + cmath.sqrt(disc))
        r2 = 0.5 * (-b_coef - cmath.sqrt(disc))
        rho = max(abs(r1), abs(r2))

        # Compare against explicit 2x2 companion state-transition matrix `T`:
        t_mat = np.array([[1.0 + beta_ref - el, -beta_ref], [1.0, 0.0]], dtype=np.float64)
        eigs_np = np.linalg.eigvals(t_mat)
        rho_np = float(np.max(np.abs(eigs_np)))
        max_matrix_eig_err = max(max_matrix_eig_err, abs(rho - rho_np))
        if disc < -1e-14:
            max_complex_mod_err = max(max_complex_mod_err, abs(abs(r1) - math.sqrt(beta_ref)))

        regime_checks.append(
            {
                "regime": label,
                "eta_lambda": round(el, 6),
                "discriminant": round(disc, 8),
                "is_complex_conjugate": bool(disc < -1e-14),
                "spectral_radius": round(rho, 8),
                "phase_angle_rad": round(abs(cmath.phase(r1)), 6),
            }
        )

    # Dense 29x29 `(eta*lam, beta)` atlas for Figure 2a:
    el_grid = np.linspace(0.0, 4.1, 29)
    beta_grid = np.linspace(0.0, 0.96, 29)
    rho_atlas = np.zeros((29, 29), dtype=np.float64)
    for bi, bv in enumerate(beta_grid):
        for ei, ev in enumerate(el_grid):
            bc = -(1.0 + bv - ev)
            dc = bc * bc - 4.0 * bv
            rt1 = 0.5 * (-bc + cmath.sqrt(dc))
            rt2 = 0.5 * (-bc - cmath.sqrt(dc))
            rho_atlas[bi, ei] = min(max(abs(rt1), abs(rt2)), 1.6)

    # Multidimensional conditioned quadratic (`d = 6`, log-spaced spectrum `1e-5 .. 1.0`, `kappa = 1e5`):
    lams = np.geomspace(1e-5, 1.0, 6)
    rng = np.random.default_rng(42)
    q_orth, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    a_mat = q_orth @ np.diag(lams) @ q_orth.T
    w_star = np.array([1.0, -0.5, 0.25, -0.75, 0.4, 0.9], dtype=np.float64)
    b_rhs = a_mat @ w_star

    # Compare GD (`eta = 2 / (lam_min + lam_max)`), Polyak Heavy-Ball, and Direct QR at 1,500 steps:
    lam_min, lam_max = float(lams[0]), float(lams[-1])
    eta_gd = 2.0 / (lam_min + lam_max)
    sqrt_k = math.sqrt(lam_max / lam_min)
    eta_hb = 4.0 / ((math.sqrt(lam_max) + math.sqrt(lam_min)) ** 2)
    beta_hb = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2

    w_gd = np.zeros(6, dtype=np.float64)
    w_hb = np.zeros(6, dtype=np.float64)
    v_hb = np.zeros(6, dtype=np.float64)
    for _ in range(1500):
        g_gd = a_mat @ w_gd - b_rhs
        w_gd = w_gd - eta_gd * g_gd
        g_hb = a_mat @ w_hb - b_rhs
        v_hb = beta_hb * v_hb + g_hb
        w_hb = w_hb - eta_hb * v_hb

    w_qr = np.linalg.solve(a_mat, b_rhs)

    # Precision update-starvation floor on scalar `f(w) = 0.5 * lam_slow * (w - 1)^2` starting at `w_0 = 1.25`:
    # When `eta * lam_slow * |w - 1| < 0.5 * ulp(1.0)`, `fl(w - eta*g) == w` (exact stagnation!).
    lam_slow = 1e-4
    eta_step = 0.5  # `eta * lam_slow = 5e-5`
    starvation_by_dtype: dict[str, Any] = {}
    for dt_name, dt_torch in [
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("float32", torch.float32),
        ("float64", torch.float64),
    ]:
        wt = torch.tensor(1.25, dtype=dt_torch)
        one_t = torch.tensor(1.0, dtype=dt_torch)
        step_scale = torch.tensor(eta_step * lam_slow, dtype=dt_torch)
        stalled_step = None
        for st in range(1, 40001):
            w_next = wt - step_scale * (wt - one_t)
            if float(w_next) == float(wt):
                stalled_step = st
                break
            wt = w_next
        ulp_at_1 = float(torch.finfo(dt_torch).eps)
        predicted_stall_err = 0.5 * ulp_at_1 / (eta_step * lam_slow)
        starvation_by_dtype[dt_name] = {
            "eps_ulp_at_1": ulp_at_1,
            "stalled_at_step": stalled_step,
            "final_abs_err_to_optimum": abs(float(wt) - 1.0),
            "predicted_starvation_radius_half_ulp_over_eta_lam": predicted_stall_err,
        }

    return {
        "beta_reference": beta_ref,
        "critical_damping_eta_lam": round(crit_low, 6),
        "oscillatory_upper_eta_lam": round(crit_high, 6),
        "divergence_threshold_eta_lam": round(div_bound, 6),
        "max_complex_root_modulus_error_vs_sqrt_beta": max_complex_mod_err,
        "max_companion_matrix_eig_error": max_matrix_eig_err,
        "regime_probes": regime_checks,
        "conditioned_quadratic_kappa_1e5_1500steps": {
            "gd_l2_error": float(np.linalg.norm(w_gd - w_star)),
            "polyak_heavy_ball_l2_error": float(np.linalg.norm(w_hb - w_star)),
            "direct_qr_solve_l2_error": float(np.linalg.norm(w_qr - w_star)),
            "heavy_ball_speedup_factor_in_log_err": round(
                math.log10(max(float(np.linalg.norm(w_hb - w_star)), 1e-16))
                / max(math.log10(max(float(np.linalg.norm(w_gd - w_star)), 1e-16)), -1e-12),
                2,
            ),
        },
        "precision_update_starvation_floor": starvation_by_dtype,
        "atlas_grid": {
            "eta_lam": [round(float(v), 4) for v in el_grid],
            "beta": [round(float(v), 4) for v in beta_grid],
            "spectral_radius_clipped": [[round(float(v), 4) for v in row] for row in rho_atlas],
        },
    }


# ============================================================================
# §4B: Classical Dynamical Reference Systems (Logistic, Oscillator, Double Pendulum)
# ============================================================================


def _double_pendulum_rhs(state: np.ndarray, g: float = 9.81) -> np.ndarray:
    """Exact Euler-Lagrange RHS for equal-mass equal-length planar double pendulum
    (`m1 = m2 = 1`, `l1 = l2 = 1`), `state = [th1, th2, w1, w2]`."""
    th1, th2, w1, w2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    d = th1 - th2
    cd = math.cos(d)
    sd = math.sin(d)
    den = 2.0 - cd * cd  # m1=m2=1 => 2 - cos^2(th1 - th2) >= 1.0 always nonsingular!
    dw1 = (-g * (2.0 * math.sin(th1) - math.sin(th2) * cd) - sd * (w2 * w2 + w1 * w1 * cd)) / den
    dw2 = (2.0 * sd * (w1 * w1 + g * math.cos(th1) + 0.5 * w2 * w2 * cd)) / den
    return np.array([w1, w2, dw1, dw2], dtype=np.float64)


def _double_pendulum_energy_and_p2(state: np.ndarray, g: float = 9.81) -> tuple[float, float]:
    """Total mechanical energy `H` (zero at downward equilibrium `th1=th2=0` shifted by `+3g`)
    and canonical conjugate momentum `p_2 = dL/dw_2 = w_2 + w_1 * cos(th1 - th2)`."""
    th1, th2, w1, w2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    t_kin = w1 * w1 + 0.5 * w2 * w2 + w1 * w2 * math.cos(th1 - th2)
    v_pot = g * (2.0 * (1.0 - math.cos(th1)) + (1.0 - math.cos(th2)))
    p2 = w2 + w1 * math.cos(th1 - th2)
    return t_kin + v_pot, p2


def _rk4_step(rhs_fn, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = rhs_fn(y)
    k2 = rhs_fn(y + 0.5 * dt * k1)
    k3 = rhs_fn(y + 0.5 * dt * k2)
    k4 = rhs_fn(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _integrate_dp(y0: np.ndarray, dt: float, n_steps: int, sample_stride: int = 20) -> dict[str, Any]:
    y = np.array(y0, dtype=np.float64, copy=True)
    e0, _ = _double_pendulum_energy_and_p2(y)
    max_rel_e_drift = 0.0
    poincare_th2: list[float] = []
    poincare_p2: list[float] = []
    traj_th1: list[float] = []
    traj_th2: list[float] = []
    traj_p2: list[float] = []

    for st in range(n_steps):
        y_next = _rk4_step(_double_pendulum_rhs, y, dt)
        e_cur, p2_cur = _double_pendulum_energy_and_p2(y_next)
        max_rel_e_drift = max(max_rel_e_drift, abs(e_cur - e0) / max(abs(e0), 1e-15))

        # Poincare section: upward-crossing `th1 == 0 (mod 2*pi)` with `w1 > 0`
        s0 = math.sin(float(y[0]))
        s1 = math.sin(float(y_next[0]))
        c0 = math.cos(float(y[0]))
        if s0 <= 0.0 < s1 and c0 > 0.5 and float(y_next[2]) > 0.0:
            frac = -s0 / max(s1 - s0, 1e-15)
            y_sec = y + frac * (y_next - y)
            _, p2_sec = _double_pendulum_energy_and_p2(y_sec)
            th2_wrapped = ((float(y_sec[1]) + math.pi) % (2.0 * math.pi)) - math.pi
            poincare_th2.append(round(th2_wrapped, 5))
            poincare_p2.append(round(p2_sec, 5))

        if st % sample_stride == 0 and len(traj_th1) < 220:
            traj_th1.append(round(float(y_next[0]), 5))
            traj_th2.append(round(float(y_next[1]), 5))
            traj_p2.append(round(p2_cur, 5))
        y = y_next

    return {
        "final_state": y,
        "initial_energy": e0,
        "max_relative_energy_drift": max_rel_e_drift,
        "poincare_count": len(poincare_th2),
        "poincare_th2": poincare_th2[:250],
        "poincare_p2": poincare_p2[:250],
        "traj_th1": traj_th1,
        "traj_th2": traj_th2,
        "traj_p2": traj_p2,
    }


def _benettin_ftle_dp(y0: np.ndarray, dt: float = 1e-3, renorm_steps: int = 25, n_cycles: int = 800) -> float:
    """Compute maximal finite-time Lyapunov exponent (FTLE) via Benettin periodic
    tangent renormalization (`delta_0 = 1e-8`)."""
    eps = 1e-8
    y = np.array(y0, dtype=np.float64, copy=True)
    rng = np.random.default_rng(12345)
    u = rng.standard_normal(4)
    u /= np.linalg.norm(u)
    y_pert = y + eps * u
    log_sum = 0.0
    for _ in range(n_cycles):
        for _ in range(renorm_steps):
            y = _rk4_step(_double_pendulum_rhs, y, dt)
            y_pert = _rk4_step(_double_pendulum_rhs, y_pert, dt)
        diff = y_pert - y
        dist = float(np.linalg.norm(diff))
        log_sum += math.log(max(dist / eps, 1e-30))
        y_pert = y + (eps / max(dist, 1e-30)) * diff
    total_t = n_cycles * renorm_steps * dt
    return log_sum / total_t


def _run_4b_classical_dynamical_systems() -> dict[str, Any]:
    # 1. Logistic map `x_{t+1} = r * x_t * (1 - x_t)`:
    r_vals = np.linspace(2.8, 4.0, 121)
    bif_r: list[float] = []
    bif_x: list[list[float]] = []
    ftle_vals: list[float] = []
    for rv in r_vals:
        x = 0.314159265
        for _ in range(800):
            x = float(rv) * x * (1.0 - x)
        lyap_acc = 0.0
        attr_pts: list[float] = []
        for st in range(400):
            deriv = abs(float(rv) * (1.0 - 2.0 * x))
            lyap_acc += math.log(max(deriv, 1e-15))
            x = float(rv) * x * (1.0 - x)
            if st >= 388:
                attr_pts.append(round(x, 4))
        bif_r.append(round(float(rv), 4))
        bif_x.append(attr_pts)
        ftle_vals.append(round(lyap_acc / 400.0, 5))

    # Specific check at Ulam point `r = 4.0` (`lambda == ln(2) = 0.69314718`) & period-3 window `r = 3.83`:
    x_ulam = 0.314159265
    for _ in range(500):
        x_ulam = 4.0 * x_ulam * (1.0 - x_ulam)
    ulam_lyap = sum(
        math.log(max(abs(4.0 * (1.0 - 2.0 * (x_ulam := 4.0 * x_ulam * (1.0 - x_ulam)))), 1e-15))
        for _ in range(4000)
    ) / 4000.0

    x_p3 = 0.314159265
    for _ in range(1000):
        x_p3 = 3.83 * x_p3 * (1.0 - x_p3)
    p3_lyap = sum(
        math.log(max(abs(3.83 * (1.0 - 2.0 * (x_p3 := 3.83 * x_p3 * (1.0 - x_p3)))), 1e-15))
        for _ in range(2000)
    ) / 2000.0

    # 2. Conservative (`gamma = 0`) vs Dissipative (`gamma = 0.25`) Harmonic Oscillator (`w0 = 2.0`):
    w0 = 2.0

    def _ho_rhs_factory(gamma: float):
        def _rhs(s: np.ndarray) -> np.ndarray:
            return np.array([s[1], -2.0 * gamma * s[1] - (w0 * w0) * s[0]], dtype=np.float64)
        return _rhs

    s_cons = np.array([1.0, 0.0], dtype=np.float64)
    s_diss = np.array([1.0, 0.0], dtype=np.float64)
    e0_ho = 0.5 * (w0 * w0) * 1.0
    for _ in range(5000):
        s_cons = _rk4_step(_ho_rhs_factory(0.0), s_cons, 1e-3)
        s_diss = _rk4_step(_ho_rhs_factory(0.25), s_diss, 1e-3)
    e_cons_end = 0.5 * float(s_cons[1] ** 2) + 0.5 * (w0 * w0) * float(s_cons[0] ** 2)
    e_diss_end = 0.5 * float(s_diss[1] ** 2) + 0.5 * (w0 * w0) * float(s_diss[0] ** 2)

    # 3. Exact Hamiltonian Double Pendulum:
    # Step-halving RK4 4th-order convergence test (`T = 1.0s`, `dt = 2e-3, 1e-3, 5e-4`):
    y0_test = np.array([1.4, 1.8, 0.0, 0.0], dtype=np.float64)
    y_h2 = _integrate_dp(y0_test, 2e-3, 500)["final_state"]
    y_h1 = _integrate_dp(y0_test, 1e-3, 1000)["final_state"]
    y_h05 = _integrate_dp(y0_test, 5e-4, 2000)["final_state"]
    rk4_order_ratio = float(np.linalg.norm(y_h2 - y_h1) / max(np.linalg.norm(y_h1 - y_h05), 1e-30))

    # Low-energy quasiperiodic torus (`th1 = 0.20, th2 = 0.25`, `T = 60s` for clean Poincare curve)
    # vs High-energy chaotic (`th1 = 2.20, th2 = 2.40`, `T = 60s`):
    y0_reg = np.array([0.20, 0.25, 0.0, 0.0], dtype=np.float64)
    y0_cha = np.array([2.20, 2.40, 0.0, 0.0], dtype=np.float64)
    dp_reg = _integrate_dp(y0_reg, 1e-3, 60000, sample_stride=25)
    dp_cha = _integrate_dp(y0_cha, 1e-3, 60000, sample_stride=25)
    ftle_reg = _benettin_ftle_dp(y0_reg, dt=1e-3, renorm_steps=25, n_cycles=800)
    ftle_cha = _benettin_ftle_dp(y0_cha, dt=1e-3, renorm_steps=25, n_cycles=800)

    # Direct twin perturbation horizon in chaotic double pendulum (`delta_0 = 1e-9`, `T = 12s`):
    ya = y0_cha.copy()
    yb = y0_cha + np.array([1e-9, 0.0, 0.0, 0.0], dtype=np.float64)
    cha_sep_curve: list[dict[str, float]] = []
    for st in range(12001):
        if st % 500 == 0:
            cha_sep_curve.append({"t_s": round(st * 1e-3, 2), "state_l2_sep": float(np.linalg.norm(ya - yb))})
        ya = _rk4_step(_double_pendulum_rhs, ya, 1e-3)
        yb = _rk4_step(_double_pendulum_rhs, yb, 1e-3)

    return {
        "logistic_map": {
            "ulam_r4_ftle": round(ulam_lyap, 6),
            "exact_ln2": round(math.log(2.0), 6),
            "ulam_abs_err": abs(ulam_lyap - math.log(2.0)),
            "period3_window_r383_ftle": round(p3_lyap, 6),
            "r_grid": bif_r,
            "ftle_grid": ftle_vals,
            "attractor_samples": bif_x,
        },
        "harmonic_oscillator_5s": {
            "conservative_rel_energy_drift": abs(e_cons_end - e0_ho) / e0_ho,
            "dissipative_energy_ratio_end_over_start": e_diss_end / e0_ho,
            "theoretical_phase_area_contraction_exp_minus_2gamma_t": math.exp(-2.0 * 0.25 * 5.0),
        },
        "double_pendulum": {
            "rk4_step_halving_ratio_expected_16": round(rk4_order_ratio, 3),
            "low_energy_quasiperiodic": {
                "initial_energy": round(dp_reg["initial_energy"], 5),
                "max_relative_energy_drift_60s": dp_reg["max_relative_energy_drift"],
                "benettin_ftle_per_s": round(ftle_reg, 5),
                "poincare_crossings": dp_reg["poincare_count"],
                "poincare_th2": dp_reg["poincare_th2"],
                "poincare_p2": dp_reg["poincare_p2"],
                "traj_th1": dp_reg["traj_th1"],
                "traj_th2": dp_reg["traj_th2"],
                "traj_p2": dp_reg["traj_p2"],
            },
            "high_energy_chaotic": {
                "initial_energy": round(dp_cha["initial_energy"], 5),
                "max_relative_energy_drift_60s": dp_cha["max_relative_energy_drift"],
                "benettin_ftle_per_s": round(ftle_cha, 5),
                "poincare_crossings": dp_cha["poincare_count"],
                "poincare_th2": dp_cha["poincare_th2"],
                "poincare_p2": dp_cha["poincare_p2"],
                "traj_th1": dp_cha["traj_th1"],
                "traj_th2": dp_cha["traj_th2"],
                "traj_p2": dp_cha["traj_p2"],
                "twin_1e9_separation_curve": cha_sep_curve,
            },
        },
    }


# ============================================================================
# §4C, §4D, §4E: Parameter Divergence vs Functional Convergence, Precision Horizon & EoS
# ============================================================================


class _TwoLayerTanh(nn.Module):
    def __init__(self, h: int = 16, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1, h, dtype=dtype)
        self.fc2 = nn.Linear(h, h, dtype=dtype)
        self.fc3 = nn.Linear(h, 1, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

    def numpy_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.fc1.weight.detach().double().cpu().numpy().copy(),
            self.fc1.bias.detach().double().cpu().numpy().copy(),
            self.fc2.weight.detach().double().cpu().numpy().copy(),
            self.fc2.bias.detach().double().cpu().numpy().copy(),
            self.fc3.weight.detach().double().cpu().numpy().copy(),
            self.fc3.bias.detach().double().cpu().numpy().copy(),
        )

    def flat_vec(self) -> np.ndarray:
        return np.concatenate([p.reshape(-1) for p in self.numpy_tuple()])


def _make_base_init(seed: int, h: int = 16) -> _TwoLayerTanh:
    torch.manual_seed(seed)
    net = _TwoLayerTanh(h=h, dtype=torch.float64)
    with torch.no_grad():
        net.fc1.weight.mul_(1.6)
        net.fc1.bias.mul_(1.2)
        net.fc2.weight.mul_(0.85)
        net.fc3.weight.mul_(0.55)
    return net


def _step_stateful_momentum(
    net: _TwoLayerTanh,
    moms: list[torch.Tensor],
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    lr: float,
    beta: float,
) -> float:
    net.zero_grad()
    pred = net(x_b)
    loss = torch.mean((pred - y_b) ** 2)
    loss.backward()
    with torch.no_grad():
        for p, m in zip(net.parameters(), moms):
            assert p.grad is not None
            m.mul_(beta).add_(p.grad)
            p.sub_(m, alpha=lr)
    return float(loss.detach().double().cpu())


def _run_4cde_neural_trajectories_precision_and_eos() -> dict[str, Any]:
    L = 2.0
    x_tr_np = np.linspace(-L, L, 96)
    y_tr_np = np.sin(0.5 * math.pi * x_tr_np) + 0.4 * (0.5 * (3.0 * (x_tr_np / L) ** 2 - 1.0))
    x_te_np = np.linspace(-L, L, 512)
    y_te_np = np.sin(0.5 * math.pi * x_te_np) + 0.4 * (0.5 * (3.0 * (x_te_np / L) ** 2 - 1.0))

    x_tr64 = torch.tensor(x_tr_np[:, None], dtype=torch.float64)
    y_tr64 = torch.tensor(y_tr_np[:, None], dtype=torch.float64)
    x_te64 = torch.tensor(x_te_np[:, None], dtype=torch.float64)

    # --- 4C: Perturbation ladder (`delta_0 in {1e-14, 1e-10, 1e-6, 1e-2}` + exact gauge-permuted twin)
    # in BOTH laminar (`lr=0.035`) and high-LR catapult (`lr=0.135`) momentum regimes (`beta=0.85`, 800 steps) ---
    checkpoints = [0, 50, 150, 300, 500, 800]
    pert_regimes: dict[str, Any] = {}

    for reg_name, lr_val in [("laminar_lr0035", 0.035), ("catapult_chaotic_lr0135", 0.135)]:
        by_delta: dict[str, Any] = {}
        for d_label, delta0 in [
            ("delta_1e-14", 1e-14),
            ("delta_1e-10", 1e-10),
            ("delta_1e-6", 1e-6),
            ("delta_1e-2", 1e-2),
            ("exact_gauge_twin_d0_O1", -1.0),
        ]:
            seed_runs: list[list[dict[str, float]]] = []
            for seed in (101, 202, 303):
                net_a = _make_base_init(seed)
                net_b = _make_base_init(seed)
                rng_p = np.random.default_rng(9000 + seed)

                with torch.no_grad():
                    if delta0 < 0.0:
                        # Apply exact hyperoctahedral permutation + sign flip on Layer 1 & Layer 2!
                        perm1 = torch.tensor(rng_p.permutation(16), dtype=torch.long)
                        sgn1 = torch.tensor(rng_p.choice([-1.0, 1.0], size=16), dtype=torch.float64)
                        net_b.fc1.weight.copy_(net_a.fc1.weight[perm1] * sgn1[:, None])
                        net_b.fc1.bias.copy_(net_a.fc1.bias[perm1] * sgn1)
                        net_b.fc2.weight.copy_(net_a.fc2.weight[:, perm1] * sgn1[None, :])
                    else:
                        # Unit-norm random perturbation of exact norm `delta0` across parameters:
                        noise_tensors = [torch.tensor(rng_p.standard_normal(tuple(p.shape)), dtype=torch.float64) for p in net_b.parameters()]
                        tot_nrm = math.sqrt(sum(float(torch.sum(nt * nt)) for nt in noise_tensors))
                        for p, nt in zip(net_b.parameters(), noise_tensors):
                            p.add_(nt * (delta0 / tot_nrm))

                mom_a = [torch.zeros_like(p) for p in net_a.parameters()]
                mom_b = [torch.zeros_like(p) for p in net_b.parameters()]

                # Minibatch schedule (`batch_size = 32`, identical batch order for twin A & twin B!):
                rng_b = np.random.default_rng(7700 + seed)
                rows_s: list[dict[str, float]] = []

                for st in range(max(checkpoints) + 1):
                    if st in checkpoints:
                        with torch.no_grad():
                            fa = net_a(x_te64).squeeze(-1).numpy()
                            fb = net_b(x_te64).squeeze(-1).numpy()
                            la = float(np.mean((fa - y_te_np) ** 2))
                            lb = float(np.mean((fb - y_te_np) ** 2))
                            d_func = float(np.sqrt(np.mean((fa - fb) ** 2)))
                            d_param = float(np.linalg.norm(net_a.flat_vec() - net_b.flat_vec()))
                            d_mom = float(
                                math.sqrt(sum(float(torch.sum((ma - mb) ** 2)) for ma, mb in zip(mom_a, mom_b)))
                            )
                            d_state = math.hypot(d_param, d_mom)
                            d_gauge = _align_2layer_tanh_hyperoctahedral(net_a.numpy_tuple(), net_b.numpy_tuple())
                            rows_s.append(
                                {
                                    "step": st,
                                    "d_param": d_param,
                                    "d_state_theta_mom": d_state,
                                    "d_gauge": d_gauge,
                                    "d_func_l2": d_func,
                                    "d_loss_abs": abs(la - lb),
                                    "heldout_mse_a": la,
                                }
                            )
                    if st == max(checkpoints):
                        break
                    idx_b = rng_b.choice(x_tr_np.shape[0], size=32, replace=False)
                    xb = x_tr64[idx_b]
                    yb = y_tr64[idx_b]
                    _step_stateful_momentum(net_a, mom_a, xb, yb, lr=lr_val, beta=0.85)
                    _step_stateful_momentum(net_b, mom_b, xb, yb, lr=lr_val, beta=0.85)
                seed_runs.append(rows_s)

            mean_traj: list[dict[str, Any]] = []
            for ci, st in enumerate(checkpoints):
                mean_traj.append(
                    {
                        "step": st,
                        "mean_d_param": float(np.mean([sr[ci]["d_param"] for sr in seed_runs])),
                        "mean_d_state": float(np.mean([sr[ci]["d_state_theta_mom"] for sr in seed_runs])),
                        "mean_d_gauge": float(np.mean([sr[ci]["d_gauge"] for sr in seed_runs])),
                        "mean_d_func_l2": float(np.mean([sr[ci]["d_func_l2"] for sr in seed_runs])),
                        "mean_d_loss_abs": float(np.mean([sr[ci]["d_loss_abs"] for sr in seed_runs])),
                        "mean_heldout_mse": float(np.mean([sr[ci]["heldout_mse_a"] for sr in seed_runs])),
                    }
                )
            by_delta[d_label] = mean_traj
        pert_regimes[reg_name] = by_delta

    # --- 4D: Precision Horizon (`FP64` reference vs `FP32` vs `BF16`, `n=3` seeds) ---
    prec_comparison: dict[str, Any] = {}
    for reg_name, lr_val in [("laminar_lr0035", 0.035), ("catapult_chaotic_lr0135", 0.135)]:
        dtype_rows: dict[str, Any] = {"float32_vs_float64": [], "bfloat16_vs_float64": []}
        per_seed_f32: list[list[dict[str, float]]] = []
        per_seed_bf16: list[list[dict[str, float]]] = []

        for seed in (101, 202, 303):
            net64 = _make_base_init(seed)
            net32 = _TwoLayerTanh(h=16, dtype=torch.float32)
            netbf = _TwoLayerTanh(h=16, dtype=torch.bfloat16)
            with torch.no_grad():
                for p64, p32, pbf in zip(net64.parameters(), net32.parameters(), netbf.parameters()):
                    p32.copy_(p64.to(torch.float32))
                    pbf.copy_(p64.to(torch.bfloat16))
            m64 = [torch.zeros_like(p) for p in net64.parameters()]
            m32 = [torch.zeros_like(p) for p in net32.parameters()]
            mbf = [torch.zeros_like(p) for p in netbf.parameters()]

            rng_b = np.random.default_rng(7700 + seed)
            s_f32, s_bf = [], []
            for st in range(max(checkpoints) + 1):
                if st in checkpoints:
                    with torch.no_grad():
                        f64 = net64(x_te64).squeeze(-1).numpy()
                        f32 = net32(x_te64.to(torch.float32)).double().squeeze(-1).numpy()
                        fbf = netbf(x_te64.to(torch.bfloat16)).double().squeeze(-1).numpy()
                        s_f32.append(
                            {
                                "step": st,
                                "d_param": float(np.linalg.norm(net64.flat_vec() - net32.flat_vec())),
                                "d_gauge": _align_2layer_tanh_hyperoctahedral(net64.numpy_tuple(), net32.numpy_tuple()),
                                "d_func_l2": float(np.sqrt(np.mean((f64 - f32) ** 2))),
                                "heldout_mse": float(np.mean((f32 - y_te_np) ** 2)),
                            }
                        )
                        s_bf.append(
                            {
                                "step": st,
                                "d_param": float(np.linalg.norm(net64.flat_vec() - netbf.flat_vec())),
                                "d_gauge": _align_2layer_tanh_hyperoctahedral(net64.numpy_tuple(), netbf.numpy_tuple()),
                                "d_func_l2": float(np.sqrt(np.mean((f64 - fbf) ** 2))),
                                "heldout_mse": float(np.mean((fbf - y_te_np) ** 2)),
                            }
                        )
                if st == max(checkpoints):
                    break
                idx_b = rng_b.choice(x_tr_np.shape[0], size=32, replace=False)
                _step_stateful_momentum(net64, m64, x_tr64[idx_b], y_tr64[idx_b], lr=lr_val, beta=0.85)
                _step_stateful_momentum(
                    net32, m32, x_tr64[idx_b].to(torch.float32), y_tr64[idx_b].to(torch.float32), lr=lr_val, beta=0.85
                )
                _step_stateful_momentum(
                    netbf, mbf, x_tr64[idx_b].to(torch.bfloat16), y_tr64[idx_b].to(torch.bfloat16), lr=lr_val, beta=0.85
                )
            per_seed_f32.append(s_f32)
            per_seed_bf16.append(s_bf)

        for ci, st in enumerate(checkpoints):
            dtype_rows["float32_vs_float64"].append(
                {
                    "step": st,
                    "mean_d_param": float(np.mean([s[ci]["d_param"] for s in per_seed_f32])),
                    "mean_d_gauge": float(np.mean([s[ci]["d_gauge"] for s in per_seed_f32])),
                    "mean_d_func_l2": float(np.mean([s[ci]["d_func_l2"] for s in per_seed_f32])),
                    "mean_heldout_mse": float(np.mean([s[ci]["heldout_mse"] for s in per_seed_f32])),
                }
            )
            dtype_rows["bfloat16_vs_float64"].append(
                {
                    "step": st,
                    "mean_d_param": float(np.mean([s[ci]["d_param"] for s in per_seed_bf16])),
                    "mean_d_gauge": float(np.mean([s[ci]["d_gauge"] for s in per_seed_bf16])),
                    "mean_d_func_l2": float(np.mean([s[ci]["d_func_l2"] for s in per_seed_bf16])),
                    "mean_heldout_mse": float(np.mean([s[ci]["heldout_mse"] for s in per_seed_bf16])),
                }
            )
        prec_comparison[reg_name] = dtype_rows

    # --- 4E: Edge of Stability (`EoS`) Full-Batch Gradient Descent Sharpness Hovering (`2 / eta`) ---
    # Use a `1 -> 12 -> 12 -> 1` tanh network (`181` parameters) under full-batch GD at `eta = 0.14` (`2/eta = 14.286`)
    # vs small-step `eta = 0.025` (`2/eta = 80.0`), computing EXACT top Hessian eigenvalue via Hessian-vector products!
    def _top_hessian_eig(net: nn.Module, x_in: torch.Tensor, y_in: torch.Tensor, n_power: int = 25) -> float:
        params = [p for p in net.parameters() if p.requires_grad]
        pred = net(x_in)
        loss = torch.mean((pred - y_in) ** 2)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        g_flat = torch.cat([g.reshape(-1) for g in grads])
        torch.manual_seed(99)
        v = torch.randn_like(g_flat)
        v = v / torch.linalg.norm(v)
        eig = 0.0
        for _ in range(n_power):
            hv_parts = torch.autograd.grad(torch.dot(g_flat, v), params, retain_graph=True)
            hv = torch.cat([h.reshape(-1).detach() for h in hv_parts])
            eig = float(torch.dot(v, hv))
            nrm = float(torch.linalg.norm(hv))
            if nrm < 1e-15:
                break
            v = hv / nrm
        return eig

    eos_runs: dict[str, Any] = {}
    for run_label, eta_gd in [("eos_gd_eta014", 0.14), ("laminar_gd_eta0025", 0.025)]:
        torch.manual_seed(2026)
        net_e = _TwoLayerTanh(h=12, dtype=torch.float64)
        with torch.no_grad():
            net_e.fc1.weight.mul_(1.8)
            net_e.fc2.weight.mul_(1.2)
            net_e.fc3.weight.mul_(0.9)
        trace_e: list[dict[str, float]] = []
        for st in range(601):
            if st % 12 == 0:
                lam_max = _top_hessian_eig(net_e, x_tr64, y_tr64)
                with torch.no_grad():
                    tr_mse = float(torch.mean((net_e(x_tr64) - y_tr64) ** 2))
                    te_mse = float(np.mean((net_e(x_te64).squeeze(-1).numpy() - y_te_np) ** 2))
                trace_e.append(
                    {
                        "step": st,
                        "train_mse": tr_mse,
                        "heldout_mse": te_mse,
                        "lambda_max_hessian": lam_max,
                        "two_over_eta": 2.0 / eta_gd,
                    }
                )
            if st == 600:
                break
            net_e.zero_grad()
            loss_e = torch.mean((net_e(x_tr64) - y_tr64) ** 2)
            loss_e.backward()
            with torch.no_grad():
                for p in net_e.parameters():
                    assert p.grad is not None
                    p.sub_(p.grad, alpha=eta_gd)
        eos_runs[run_label] = {
            "eta": eta_gd,
            "stability_ceiling_2_over_eta": round(2.0 / eta_gd, 4),
            "max_sharpness_reached": round(max(r["lambda_max_hessian"] for r in trace_e), 4),
            "final_train_mse": trace_e[-1]["train_mse"],
            "final_heldout_mse": trace_e[-1]["heldout_mse"],
            "trajectory": trace_e,
        }

    # --- Retained 19M Transformer Trajectory vs Function Evidence (`OMA1`, `FMEL2`, `RDC1`, `PRGD0`) ---
    retained_19m: dict[str, Any] = {}
    oma1_p = REPO / "logs" / "oma1" / "stage0.json"
    fmel2_p = REPO / "logs" / "fmel2" / "ladder.json"
    rdc1_p = REPO / "logs" / "rdc1" / "control.json"
    prgd0_p = REPO / "logs" / "prgd0" / "desk.json"

    if oma1_p.exists():
        oma1 = json.loads(oma1_p.read_text())
        wb = oma1["cells"]["B"]["p0d"]
        wa = oma1["cells"]["A"]["p0d"]
        retained_19m["oma1_cpu_vs_mps_900steps"] = {
            "writer_B_leg_norm": wb["leg_norm"],
            "writer_B_cpu_vs_mps_rel_param_drift": wb["rho_cpu"],
            "writer_B_mps_run_to_run_rel_param_drift": wb["mps_pair_distance_over_leg"],
            "writer_B_heldout_ce_abs_diff": abs(wb["dce"]),
            "writer_A_cpu_vs_mps_rel_param_drift": wa["rho_env"],
            "writer_A_heldout_ce_abs_diff": abs(wa["dce"]),
        }
    if fmel2_p.exists():
        fmel2 = json.loads(fmel2_p.read_text())
        adj = fmel2["adjudication"]
        retained_19m["fmel2_8220step_perturbation_ladder"] = {
            "gate_C_120": fmel2["gate"]["C"]["total"],
            "gate_e1_120": fmel2["gate"]["e1"]["total"],
            "gate_booked_end_120": fmel2["gate"]["booked_end"]["total"],
            "n_H_rel_leg": adj["n_H"],
            "R_H_superlinear_ratio": adj["R_H"],
            "dce_H_heldout_ce_diff": adj["bar4_function"]["dce_H"],
            "function_verdict": adj["bar4_function"]["label"],
        }
    if rdc1_p.exists() and prgd0_p.exists():
        rdc1 = json.loads(rdc1_p.read_text())
        prgd0 = json.loads(prgd0_p.read_text())
        radj = rdc1["adjudication"]
        retained_19m["rdc1_and_prgd0_random_direction_amplification"] = {
            "rdc1_write_gains_G_H_at_8220": radj["G_H"],
            "rdc1_moment_gain_G_M_H_at_8220": radj["G_M_H"],
            "rdc1_rel_leg_n_H_at_8220": radj["n_H"],
            "rdc1_dce_H_at_8220": radj["bar4_function"]["dce_H"],
            "rdc1_gates_C_R1_R2_R3_out_of_120": {k: v["total"] for k, v in rdc1["gate"].items()},
            "prgd0_participation_rank_by_horizon": {
                h: round(prgd0["gram_by_horizon"][h]["global"]["participation_rank"], 4)
                for h in prgd0["gram_by_horizon"]
            },
        }

    return {
        "perturbation_ladder_trajectories": pert_regimes,
        "precision_horizon_fp64_fp32_bf16": prec_comparison,
        "edge_of_stability_hessian_trajectories": eos_runs,
        "retained_19m_transformer_trajectory_invariance": retained_19m,
    }


def main() -> None:
    t0 = time.perf_counter()
    p4a = _run_4a_analytical_momentum_and_conditioning()
    p4b = _run_4b_classical_dynamical_systems()
    p4cde = _run_4cde_neural_trajectories_precision_and_eos()

    out = {
        "study": "LEARNING-DYNAMICS-AND-STABILITY-1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "part_4a_momentum_quadratic_and_starvation": p4a,
        "part_4b_classical_dynamical_systems": p4b,
        "part_4cde_neural_divergence_precision_and_eos": p4cde,
    }
    out_path = REPO / "logs" / "research_2026_12_06b" / "learning_dynamics_and_stability.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
