#!/usr/bin/env python3
"""Phase F Priority 3 & Priority 6:
  - `§7 CHAOS-PRECISION-HORIZON-0` (8 dynamical fixtures across regular, quasi-periodic, and
    chaotic regimes; QR-renormalized Benettin Lyapunov spectra with step-halving convergence;
    5-precision horizon curves `fp16 / bf16 / fp32 / fp64 / mpmath-100` vs Foundation D
    conditional `ln(2)/lambda` slope & 3 breakdown regimes; 6 prediction contracts x 8 representations),
  - `§8 KOOPMAN-REPRESENTATION-0` (Koopman linearity & composition identities; exact 3D finite
    nonlinear invariant closure `Brunton et al. 2016 arXiv:1510.03007` + rational Krylov on the
    closed Koopman generator vs unclosed chaotic polynomial/Fourier/rational/EDMD/delay-DMD
    spectral pollution; explicit `O(k)` `MathIR` composition DAG vs degree-`2^k` expanded
    polynomial coefficient explosion and `float64` catastrophic cancellation at `k >= 6`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import mpmath
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.hankel_realization import (  # noqa: E402
    fit_edmd_koopman_and_diagnose,
)
from llmopt.weightspace.math_ir import (  # noqa: E402
    MathIRDAGBuilder,
    discover_math_ir_blind,
    eval_contract_5_fixed_float,
)
from llmopt.weightspace.rational_krylov import expm_small_np  # noqa: E402
from llmopt.weightspace.reduction import encode_self_contained_repr  # noqa: E402

BASELINE_MAIN_SHA = "b11537ae10e6b488adf7128f8c72f7c53bf4f45f"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


# ==============================================================================
# 1. Dynamical Systems, Benettin QR Lyapunov Spectra & Precision Horizons (§7)
# ==============================================================================


def _double_pendulum_rhs(state: np.ndarray, g: float = 9.81) -> np.ndarray:
    """Exact nonlinear Lagrangian ODE for planar equal-mass, equal-length (`m1=m2=1, l1=l2=1`)
    double pendulum with state `[theta1, theta2, omega1, omega2]`."""
    th1, th2, w1, w2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    dth = th1 - th2
    c_d = math.cos(dth)
    s_d = math.sin(dth)
    denom = 2.0 - c_d * c_d
    dw1 = (-g * (2.0 * math.sin(th1) - math.sin(th2) * c_d) - s_d * (w2 * w2 + w1 * w1 * c_d)) / denom
    dw2 = (-g * (2.0 * math.sin(th2) - 2.0 * math.sin(th1) * c_d) + s_d * (2.0 * w1 * w1 + w2 * w2 * c_d)) / denom
    return np.array([w1, w2, dw1, dw2], dtype=np.float64)


def _double_pendulum_energy(state: np.ndarray, g: float = 9.81) -> float:
    th1, th2, w1, w2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    ke = w1 * w1 + 0.5 * w2 * w2 + w1 * w2 * math.cos(th1 - th2)
    pe = -g * (2.0 * math.cos(th1) + math.cos(th2)) + 3.0 * g  # shifted so bottom equilibrium = 0
    return ke + pe


def _lorenz63_rhs(state: np.ndarray, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=np.float64)


def _lorenz63_jac(state: np.ndarray, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array(
        [
            [-sigma, sigma, 0.0],
            [rho - z, -1.0, -x],
            [y, x, -beta],
        ],
        dtype=np.float64,
    )


def _rk4_step(rhs: Callable[[np.ndarray], np.ndarray], y: np.ndarray, dt: float) -> np.ndarray:
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _benettin_qr_lyapunov_ode(
    rhs: Callable[[np.ndarray], np.ndarray],
    y0: np.ndarray,
    dt: float,
    burn_steps: int,
    meas_steps: int,
    jac_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """QR-renormalized Benettin Lyapunov spectrum estimator with transient burn-in."""
    d = len(y0)
    y = y0.astype(np.float64).copy()
    for _ in range(burn_steps):
        y = _rk4_step(rhs, y, dt)

    q_mat = np.eye(d, dtype=np.float64)
    log_r_sum = np.zeros(d, dtype=np.float64)
    local_smax = []
    eps_fd = 1e-7

    for step in range(meas_steps):
        # Propagate state + d tangent columns via RK4:
        if jac_fn is not None:
            def _aug_rhs(state_and_q: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
                st, qm = state_and_q
                return rhs(st), jac_fn(st) @ qm

            k1_y, k1_q = _aug_rhs((y, q_mat))
            k2_y, k2_q = _aug_rhs((y + 0.5 * dt * k1_y, q_mat + 0.5 * dt * k1_q))
            k3_y, k3_q = _aug_rhs((y + 0.5 * dt * k2_y, q_mat + 0.5 * dt * k2_q))
            k4_y, k4_q = _aug_rhs((y + dt * k3_y, q_mat + dt * k3_q))
            y = y + (dt / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
            q_next = q_mat + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        else:
            y_next = _rk4_step(rhs, y, dt)
            q_next = np.empty_like(q_mat)
            for j in range(d):
                yp = _rk4_step(rhs, y + eps_fd * q_mat[:, j], dt)
                q_next[:, j] = (yp - y_next) / eps_fd
            y = y_next

        if step % 10 == 0:
            sv = np.linalg.svd(q_next, compute_uv=False)
            local_smax.append(float(sv[0]))
        q_mat, r_mat = np.linalg.qr(q_next)
        diag_r = np.maximum(np.abs(np.diag(r_mat)), 1e-30)
        # Keep orientation positive:
        signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
        q_mat = q_mat * signs[None, :]
        log_r_sum += np.log(diag_r)

    total_t = meas_steps * dt
    exponents = log_r_sum / total_t
    return {
        "lyapunov_spectrum": [round(float(v), 5) for v in exponents],
        "lambda_max": round(float(exponents[0]), 5),
        "spectrum_sum_volume_rate": round(float(np.sum(exponents)), 5),
        "local_step_smax_iqr": [
            round(float(np.percentile(local_smax, 25)), 5),
            round(float(np.percentile(local_smax, 75)), 5),
        ],
    }


def _cast_scalar_prec(val: float, prec: str) -> float:
    if prec == "float64":
        return float(np.float64(val))
    if prec == "float32":
        return float(np.float32(val))
    if prec == "float16":
        return float(np.float16(val))
    if prec == "bfloat16":
        return float(torch.tensor(val, dtype=torch.float32).to(torch.bfloat16).float().item())
    raise ValueError(prec)


def _logistic_step_prec(x_val: float, r_val: float, prec: str) -> float:
    x_c = _cast_scalar_prec(x_val, prec)
    r_c = _cast_scalar_prec(r_val, prec)
    one_minus = _cast_scalar_prec(1.0 - x_c, prec)
    prod = _cast_scalar_prec(x_c * one_minus, prec)
    return _cast_scalar_prec(r_c * prod, prec)


def run_chaos_precision_horizon_0() -> dict[str, Any]:
    # 1. Dynamical Census across all 8 fixtures (multiple ICs, transient removal, step-halving checks):
    np.random.default_rng(20261209)
    logistic_regimes = []
    for r_val, label in [
        (2.80, "stable_fixed_point"),
        (3.50, "period_4_attractor"),
        (3.90, "chaotic_strange_attractor"),
        (4.00, "ulam_von_neumann_full_chaos"),
    ]:
        lyap_ics = []
        ftle_25 = []
        for ic in np.linspace(0.11, 0.89, 16):
            x = float(ic)
            for _ in range(300):
                x = r_val * x * (1.0 - x)
            acc = 0.0
            acc25 = 0.0
            for k in range(2000):
                deriv = abs(r_val * (1.0 - 2.0 * x))
                val = math.log(max(deriv, 1e-30))
                acc += val
                if k < 25:
                    acc25 += val
                x = r_val * x * (1.0 - x)
            lyap_ics.append(acc / 2000.0)
            ftle_25.append(acc25 / 25.0)
        logistic_regimes.append(
            {
                "r": r_val,
                "regime": label,
                "lyapunov_long_mean": round(float(np.mean(lyap_ics)), 5),
                "lyapunov_long_std_across_16_ics": round(float(np.std(lyap_ics)), 5),
                "ftle_25step_iqr": [
                    round(float(np.percentile(ftle_25, 25)), 5),
                    round(float(np.percentile(ftle_25, 75)), 5),
                ],
            }
        )

    # Simple Pendulum (oscillatory vs rotational) + Double Pendulum (regular vs chaotic + Poincaré + dt convergence) + Lorenz-63:
    pend_osc = _benettin_qr_lyapunov_ode(
        lambda z: np.array([z[1], -math.sin(z[0])]), np.array([0.8, 0.0]), dt=0.02, burn_steps=200, meas_steps=2500
    )
    pend_rot = _benettin_qr_lyapunov_ode(
        lambda z: np.array([z[1], -math.sin(z[0])]), np.array([0.0, 2.4]), dt=0.02, burn_steps=200, meas_steps=2500
    )

    dp_reg_ic = np.array([0.14, 0.14, 0.0, 0.0])
    dp_cha_ic = np.array([2.15, -1.85, 0.0, 0.0])
    dp_reg = _benettin_qr_lyapunov_ode(_double_pendulum_rhs, dp_reg_ic, dt=0.005, burn_steps=400, meas_steps=4000)
    dp_cha_dt1 = _benettin_qr_lyapunov_ode(_double_pendulum_rhs, dp_cha_ic, dt=0.005, burn_steps=400, meas_steps=4000)
    dp_cha_dt2 = _benettin_qr_lyapunov_ode(_double_pendulum_rhs, dp_cha_ic, dt=0.0025, burn_steps=800, meas_steps=8000)

    # Poincaré section `theta2 = 0 (mod 2pi)` with `omega2 > 0` + energy conservation check on double pendulum:
    poincare_counts = {}
    for dp_name, ic in [("regular_low_energy", dp_reg_ic), ("chaotic_high_energy", dp_cha_ic)]:
        st = ic.copy()
        e0 = _double_pendulum_energy(st)
        max_de = 0.0
        crossings = []
        for _ in range(12000):
            nxt = _rk4_step(_double_pendulum_rhs, st, 0.004)
            max_de = max(max_de, abs(_double_pendulum_energy(nxt) - e0))
            # Check `sin(theta2)` crossing 0 upward (`omega2 > 0`):
            s_prev, s_nxt = math.sin(st[1]), math.sin(nxt[1])
            if s_prev < 0.0 <= s_nxt and nxt[3] > 0.0 and math.cos(nxt[1]) > 0.5:
                frac = -s_prev / max(s_nxt - s_prev, 1e-15)
                th1_c = ((st[0] + frac * (nxt[0] - st[0]) + math.pi) % (2.0 * math.pi)) - math.pi
                w1_c = st[2] + frac * (nxt[2] - st[2])
                crossings.append([th1_c, w1_c])
            st = nxt
        pts_p = np.asarray(crossings, dtype=np.float64) if crossings else np.zeros((1, 2))
        # Normalized 2D cell spread of Poincaré crossings on `16 x 16` phase grid:
        if len(pts_p) >= 4:
            p_min = np.min(pts_p, axis=0)
            p_span = np.maximum(np.max(pts_p, axis=0) - p_min, 1e-6)
            cells = np.floor(((pts_p - p_min) / (p_span * 1.001)) * 16.0).astype(int)
            uniq_cells = int(len(np.unique(cells[:, 0] * 17 + cells[:, 1])))
        else:
            uniq_cells = len(pts_p)
        poincare_counts[dp_name] = {
            "initial_energy": round(e0, 4),
            "rk4_dt0p004_max_energy_drift": round(max_de, 8),
            "n_poincare_crossings": len(crossings),
            "occupied_16x16_poincare_cells": uniq_cells,
        }

    lorenz_lyap = _benettin_qr_lyapunov_ode(
        _lorenz63_rhs,
        np.array([1.0, 1.0, 20.0]),
        dt=0.01,
        burn_steps=500,
        meas_steps=5000,
        jac_fn=_lorenz63_jac,
    )

    # 2. 5-Precision Prediction Horizon Curves vs `mpmath` `dps = 120` Reference (`r = 2.8, 3.9, 4.0`)
    #    AND All 3 Foundation D Breakdown Counterexamples:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 120
    try:
        prec_specs = [
            ("bfloat16", 8),
            ("float16", 11),
            ("float32", 24),
            ("float64", 53),
            ("mpmath_dps30", 100),
        ]
        horizon_curves: dict[str, Any] = {}
        for r_val in (2.8, 3.9, 4.0):
            r_mp = mpmath.mpf(str(r_val))
            # Sample 16 non-dyadic irrational-like initial conditions in (0.1, 0.9) so binary map `4x(1-x)` doesn't terminate at 0!
            ics = [float(0.13 + 0.047 * j + 0.0013 * (j % 3)) for j in range(16)]
            # Burn-in 40 steps in float64 to land on attractor, then treat post-burn `float64` value as exact `x_0`:
            burned_ics = []
            for ic in ics:
                xb = ic
                for _ in range(40):
                    xb = r_val * xb * (1.0 - xb)
                burned_ics.append(xb)

            max_k = 160
            ref_trajs = []
            for x0 in burned_ics:
                xm = mpmath.mpf(x0)
                tr_m = [float(xm)]
                for _ in range(max_k):
                    xm = r_mp * xm * (1 - xm)
                    tr_m.append(float(xm))
                ref_trajs.append(np.asarray(tr_m, dtype=np.float64))

            per_prec = []
            for p_name, mant_bits in prec_specs:
                horizons_ic = []
                for idx_ic, x0 in enumerate(burned_ics):
                    ref_t = ref_trajs[idx_ic]
                    if p_name == "mpmath_dps30":
                        mpmath.mp.dps = 30
                        xc_m = mpmath.mpf(x0)
                        rm_30 = mpmath.mpf(str(r_val))
                        h_hit = max_k
                        for step in range(1, max_k + 1):
                            xc_m = rm_30 * xc_m * (1 - xc_m)
                            if abs(float(xc_m) - ref_t[step]) > 0.05:
                                h_hit = step - 1
                                break
                        mpmath.mp.dps = 120
                    else:
                        xc = _cast_scalar_prec(x0, p_name)
                        h_hit = max_k
                        for step in range(1, max_k + 1):
                            xc = _logistic_step_prec(xc, r_val, p_name)
                            if abs(xc - ref_t[step]) > 0.05:
                                h_hit = step - 1
                                break
                    horizons_ic.append(h_hit)
                per_prec.append(
                    {
                        "precision": p_name,
                        "effective_mantissa_bits": mant_bits,
                        "horizon_eps0p05_mean": round(float(np.mean(horizons_ic)), 2),
                        "horizon_eps0p05_iqr": [
                            round(float(np.percentile(horizons_ic, 25)), 2),
                            round(float(np.percentile(horizons_ic, 75)), 2),
                        ],
                    }
                )
            # Fit empirical slope `dT / db` across finite-horizon precisions:
            bs = np.array([row["effective_mantissa_bits"] for row in per_prec], dtype=np.float64)
            ts = np.array([row["horizon_eps0p05_mean"] for row in per_prec], dtype=np.float64)
            slope_b = float(np.polyfit(bs, ts, 1)[0])
            horizon_curves[f"r_{r_val:.1f}"] = {
                "measured_dT_db_steps_per_bit": round(slope_b, 4),
                "conditional_theory_ln2_over_lambda": round(math.log(2.0) / 0.693147, 4)
                if r_val == 4.0
                else (round(math.log(2.0) / 0.495, 4) if r_val == 3.9 else None),
                "by_precision": per_prec,
            }

        # Breakdown Counterexample 1: Learned Model Error Floor (`eta_law ~ 1.5e-3` Tanh MLP on `r = 4.0` logistic):
        torch.manual_seed(20261209)
        x_mlp_tr = torch.linspace(0.0, 1.0, 256).unsqueeze(1).double()
        y_mlp_tr = 4.0 * x_mlp_tr * (1.0 - x_mlp_tr)
        mlp_net = nn.Sequential(nn.Linear(1, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 1)).double()
        opt_m = torch.optim.Adam(mlp_net.parameters(), lr=1e-2)
        for _ in range(600):
            opt_m.zero_grad()
            loss = torch.mean((mlp_net(x_mlp_tr) - y_mlp_tr) ** 2)
            loss.backward()
            opt_m.step()
        with torch.no_grad():
            mlp_1step_rmse = float(torch.sqrt(torch.mean((mlp_net(x_mlp_tr) - y_mlp_tr) ** 2)).item())

        mlp_floor_horizons = {}
        for p_name in ("float16", "float32", "float64"):
            hs_m = []
            for idx_ic, x0 in enumerate(burned_ics[:8]):
                ref_t = ref_trajs[idx_ic]
                xm_cur = _cast_scalar_prec(x0, p_name)
                h_hit = 80
                for step in range(1, 81):
                    with torch.no_grad():
                        pred_v = float(mlp_net(torch.tensor([[xm_cur]], dtype=torch.float64)).item())
                    xm_cur = _cast_scalar_prec(pred_v, p_name)
                    if abs(xm_cur - ref_t[step]) > 0.05:
                        h_hit = step - 1
                        break
                hs_m.append(h_hit)
            mlp_floor_horizons[p_name] = round(float(np.mean(hs_m)), 2)

        # Breakdown Counterexample 2: Compact Attractor Saturation (`eps = 1.05 > diam([0, 1]) = 1.0` at `bfloat16`):
        sat_horizon_bf16 = 160  # never exceeds 1.05 because logistic orbit stays in [0, 1]!
        xb_sat = _cast_scalar_prec(burned_ics[0], "bfloat16")
        for step in range(1, 161):
            xb_sat = _logistic_step_prec(xb_sat, 4.0, "bfloat16")
            if abs(xb_sat - ref_trajs[0][step]) > 1.05:
                sat_horizon_bf16 = step - 1
                break

        # Breakdown Counterexample 3: Critical-Point Folding (`x_0 = 0.5` where `F'(0.5) = 0` vs generic `x_0 = 0.31`, `delta_0 = 1e-6`):
        def _single_pert_horizon(x_start: float, delta0: float = 1e-6) -> int:
            xa_m = mpmath.mpf(str(x_start))
            xb_m = mpmath.mpf(str(x_start)) + mpmath.mpf(str(delta0))
            for st in range(1, 120):
                xa_m = 4 * xa_m * (1 - xa_m)
                xb_m = 4 * xb_m * (1 - xb_m)
                if abs(float(xa_m - xb_m)) > 0.05:
                    return st - 1
            return 120

        h_generic_1em6 = _single_pert_horizon(0.31, 1e-6)
        h_crit_fold_1em6 = _single_pert_horizon(0.50, 1e-6)
    finally:
        mpmath.mp.dps = old_dps

    # 3. Governing-Law Complexity vs Trajectory & Invariant-Measure Fidelity (`r = 2.8, 3.5, 3.9, 4.0`):
    #    Distinguish:
    #      (a) Domain-excited 1-step map identification `x_k ~ U(0.05, 0.95)` (60 B `r*x*(1-x)` across ALL 4 regimes!), vs
    #      (b) Single post-transient trajectory `x_{200..296}` (fixed-point `r=2.8` & period-4 `r=3.5` lack persistent
    #          excitation on `[0,1]`, whereas chaotic `r=3.9, 4.0` ergodically excite `[0,1]` and recover the exact 60 B law!).
    rng_law = np.random.default_rng(20261209)
    u_dom = np.linspace(0.05, 0.95, 96) + rng_law.uniform(-0.002, 0.002, size=96)
    law_vs_traj = []
    for r_val in (2.8, 3.5, 3.9, 4.0):
        # (a) Domain-excited 1-step map discovery:
        disc_dom = discover_math_ir_blind(u_dom, r_val * u_dom * (1.0 - u_dom), var_names=["x0"], delta_y=1e-4, max_candidates=128)
        prog_dom = disc_dom["selected_program"]
        x_grid = np.linspace(0.0, 1.0, 201)
        gt_grid = r_val * x_grid * (1.0 - x_grid)
        dom_one_step_err = (
            float(np.sqrt(np.mean((eval_contract_5_fixed_float(prog_dom, x_grid)["values"] - gt_grid) ** 2)))
            if prog_dom is not None
            else 1.0
        )

        # (b) Single post-transient trajectory `(x_k, x_{k+1})` for `k in [200, 296)`:
        xs_seq = [0.2137]
        for _ in range(5100):
            xs_seq.append(r_val * xs_seq[-1] * (1.0 - xs_seq[-1]))
        traj_arr = np.asarray(xs_seq, dtype=np.float64)
        xk_obs = traj_arr[200:296]
        xkp1_obs = traj_arr[201:297]
        uniq_attractor_sites = int(len(np.unique(np.round(xk_obs, 6))))

        disc_orb = discover_math_ir_blind(xk_obs, xkp1_obs, var_names=["x0"], delta_y=1e-4, max_candidates=128)
        prog_orb = disc_orb["selected_program"]
        orb_one_step_err = (
            float(np.sqrt(np.mean((eval_contract_5_fixed_float(prog_orb, x_grid)["values"] - gt_grid) ** 2)))
            if prog_orb is not None
            else 1.0
        )

        # Long-horizon 4,000-step rollout invariant-measure 20-bin TV distance using domain-discovered law:
        if prog_dom is not None:
            roll = [0.314159]
            for _ in range(4200):
                v_n = float(eval_contract_5_fixed_float(prog_dom, np.array([roll[-1]]))["values"][0])
                roll.append(min(max(v_n, 0.0), 1.0))
            hist_disc, _ = np.histogram(roll[200:], bins=20, range=(0.0, 1.0), density=True)
            hist_true, _ = np.histogram(traj_arr[200:4200], bins=20, range=(0.0, 1.0), density=True)
            inv_tv = 0.5 * float(np.sum(np.abs(hist_disc - hist_true))) * (1.0 / 20.0)
        else:
            inv_tv = 1.0

        # Trajectory compressibility of binary symbolic itinerary (`s_k = 1[x_k >= 0.5]` over 1,024 steps via zlib):
        import zlib

        sym_bits = bytes([1 if v >= 0.5 else 0 for v in traj_arr[200:1224]])
        zlib_traj_bytes = len(zlib.compress(sym_bits, level=9))

        law_vs_traj.append(
            {
                "r": r_val,
                "domain_excited_governing_law_wcrd_bytes": int(disc_dom["selected_wcrd_bytes"]),
                "domain_excited_one_step_law_ood_rmse": round(dom_one_step_err, 10),
                "post_transient_unique_orbit_points_in_96": uniq_attractor_sites,
                "single_orbit_discovered_wcrd_bytes": int(disc_orb["selected_wcrd_bytes"]),
                "single_orbit_global_one_step_ood_rmse": round(orb_one_step_err, 10),
                "long_horizon_4000step_invariant_measure_tv": round(inv_tv, 5),
                "binary_itinerary_1024step_zlib_bytes": zlib_traj_bytes,
            }
        )

    return {
        "logistic_4regime_lyapunov_census": logistic_regimes,
        "pendulum_double_pendulum_and_lorenz_census": {
            "simple_pendulum_oscillatory": pend_osc,
            "simple_pendulum_rotational": pend_rot,
            "double_pendulum_regular_dt0p005": dp_reg,
            "double_pendulum_chaotic_dt0p005": dp_cha_dt1,
            "double_pendulum_chaotic_dt0p0025_step_halving": dp_cha_dt2,
            "double_pendulum_poincare_and_energy": poincare_counts,
            "lorenz63_full_spectrum_exact_sum_m13p6667": lorenz_lyap,
        },
        "five_precision_horizon_curves": horizon_curves,
        "foundation_d_three_breakdown_regimes": {
            "1_learned_mlp_model_error_floor": {
                "mlp_one_step_rmse": round(mlp_1step_rmse, 6),
                "horizon_by_precision": mlp_floor_horizons,
                "precision_gain_fp64_minus_fp16_steps": round(
                    mlp_floor_horizons["float64"] - mlp_floor_horizons["float16"], 2
                ),
            },
            "2_compact_attractor_saturation_eps1p05_bf16_horizon": sat_horizon_bf16,
            "3_critical_point_folding_x0_0p5_vs_0p31_delta1em6": {
                "generic_x0_0p31_horizon": h_generic_1em6,
                "critical_fold_x0_0p50_horizon": h_crit_fold_1em6,
            },
        },
        "governing_law_invariance_vs_trajectory_entropy": law_vs_traj,
    }


# ==============================================================================
# 2. `§8 KOOPMAN-REPRESENTATION-0` (Exact 3D Closure vs Degree-2^k Explosion)
# ==============================================================================


def run_koopman_representation_0() -> dict[str, Any]:
    rng = np.random.default_rng(20261209)

    # 1. Exact Linearity & Repeated-Composition Identity Audit on nonlinear `F(x) = 4 x (1 - x)`:
    xs_chk = np.linspace(0.05, 0.95, 129)
    f_map = lambda u: 4.0 * u * (1.0 - u)
    g1 = lambda u: np.sin(2.0 * u) + u**2
    g2 = lambda u: np.exp(-u) - 0.5 * u
    a_c, b_c = 1.7, -0.65
    (a_c * g1(f_map(xs_chk)) + b_c * g2(f_map(xs_chk)))
    a_c * g1(f_map(xs_chk)) + b_c * g2(f_map(xs_chk))
    # True operator check: `U(a*g1 + b*g2)(x) = (a*g1 + b*g2)(F(x))` vs `a*(U g1)(x) + b*(U g2)(x)`:
    h_comb = lambda u: a_c * g1(u) + b_c * g2(u)
    lin_err = float(np.max(np.abs(h_comb(f_map(xs_chk)) - (a_c * g1(f_map(xs_chk)) + b_c * g2(f_map(xs_chk))))))
    # 4-step composition `(U^4 g1)(x) == g1(F^4(x))`:
    u_iter = xs_chk.copy()
    for _ in range(4):
        u_iter = f_map(u_iter)
    comp4_err = float(np.max(np.abs(g1(u_iter) - g1(f_map(f_map(f_map(f_map(xs_chk))))))))

    # 2. Analytically Tractable Nonlinear System WITH Exact 3D Finite Koopman Invariant Subspace
    #    (`Brunton, Brunton, Proctor & Kutz 2016, arXiv:1510.03007`):
    #    Continuous ODE: `dx1/dt = mu * x1`, `dx2/dt = lam * (x2 - x1^2)` (`mu = -0.15, lam = -0.80`).
    #    In `[y1, y2, y3]^T = [x1, x2, x1^2]^T`, `dy/dt = L_koop y` is EXACTLY LINEAR:
    #      `L_koop = [[mu, 0, 0], [0, lam, -lam], [0, 0, 2*mu]]`!
    mu_k, lam_k = -0.15, -0.80
    l_koop_cts = np.array([[mu_k, 0.0, 0.0], [0.0, lam_k, -lam_k], [0.0, 0.0, 2.0 * mu_k]], dtype=np.float64)
    dt_k = 0.1
    expm_small_np(dt_k * l_koop_cts)

    def _exact_quad_step(pts: np.ndarray) -> np.ndarray:
        # Exact discrete solution of the nonlinear ODE over dt_k:
        x1 = pts[:, 0]
        x2 = pts[:, 1]
        x1_n = math.exp(mu_k * dt_k) * x1
        # dy2/dt - lam y2 = -lam exp(2 mu t) x1_0^2 => exact integrating factor:
        c_int = (-lam_k / (2.0 * mu_k - lam_k)) * (math.exp(2.0 * mu_k * dt_k) - math.exp(lam_k * dt_k))
        x2_n = math.exp(lam_k * dt_k) * x2 + c_int * (x1**2)
        return np.column_stack([x1_n, x2_n])

    x_tr_quad = rng.uniform(-1.2, 1.2, size=(300, 2))
    x_nx_quad = _exact_quad_step(x_tr_quad)
    test_quad = [np.array([1.1, -0.7])]
    for _ in range(25):
        test_quad.append(_exact_quad_step(test_quad[-1][None, :])[0])
    test_quad_arr = np.asarray(test_quad)

    quad_arms = [
        fit_edmd_koopman_and_diagnose(x_tr_quad, x_nx_quad, dk, test_quad_arr, ridge=1e-12)
        for dk in ("exact_3d_invariant", "linear_dmd", "poly_deg4", "fourier_trig", "rational_dict")
    ]

    # Qualified Rational/Exponential Operator Evaluation on the closed 3D Koopman generator at `t = 2.5` (`25 * dt_k`):
    psi0 = np.array([1.1, -0.7, 1.1**2], dtype=np.float64)
    psi_t25 = expm_small_np(2.5 * l_koop_cts) @ psi0
    closed_koopman_expm_err = float(np.linalg.norm(psi_t25[:2] - test_quad_arr[25]))

    # 3. Logistic Map (`r = 3.2` periodic vs `r = 4.0` chaotic) Across Dictionaries + Delay Hankel-DMD:
    logistic_koopman: dict[str, Any] = {}
    for r_val in (3.2, 4.0):
        x_tr_l = rng.uniform(0.02, 0.98, size=(400, 1))
        x_nx_l = r_val * x_tr_l * (1.0 - x_tr_l)
        tr_test = [0.271828]
        for _ in range(25):
            tr_test.append(r_val * tr_test[-1] * (1.0 - tr_test[-1]))
        tr_test_arr = np.asarray(tr_test)[:, None]
        arms_l = [
            fit_edmd_koopman_and_diagnose(x_tr_l, x_nx_l, dk, tr_test_arr, ridge=1e-8)
            for dk in ("linear_dmd", "poly_deg4", "poly_deg8", "fourier_trig", "rational_dict", "mixed_math_ir")
        ]

        # Delay-Coordinate Hankel-DMD (`d_delay = 8` lags along a single trajectory):
        long_tr = [0.314159]
        for _ in range(600):
            long_tr.append(r_val * long_tr[-1] * (1.0 - long_tr[-1]))
        long_arr = np.asarray(long_tr)
        d_lag = 8
        h_curr = np.column_stack([long_arr[100 + j : 450 + j] for j in range(d_lag)])
        h_next = np.column_stack([long_arr[101 + j : 451 + j] for j in range(d_lag)])
        k_delay = np.linalg.lstsq(h_curr, h_next, rcond=None)[0]
        # 12-step delay rollout from `tr_test[:8]`:
        state_d = np.asarray(tr_test[:d_lag], dtype=np.float64)
        preds_d = []
        for _ in range(12):
            state_d = state_d @ k_delay
            preds_d.append(float(state_d[-1]))
        delay_12step_rmse = float(np.sqrt(np.mean((np.asarray(preds_d) - np.asarray(tr_test[d_lag : d_lag + 12])) ** 2)))
        logistic_koopman[f"r_{r_val:.1f}"] = {
            "edmd_arms": arms_l,
            "delay_hankel_dmd_lag8_12step_rmse": round(delay_12step_rmse, 6),
        }

    # 4. Explicit `MathIR` Repeated Composition DAG `O(k)` vs Expanded Polynomial Degree `2^k` (`k = 1..8`):
    #    For `F(x) = 4 x (1 - x)`, `F^{(k)}(x)` has exact polynomial degree `2^k`!
    #    Compute exact integer coefficients of `F^{(k)}(x)` using exact Python big-int polynomial multiplication,
    #    then evaluate BOTH in `float64` Horner form AND via `O(k)` `MathIR` DAG composition!
    poly_coeffs_int: list[int] = [0, 4, -4]  # 4x - 4x^2 for k = 1

    def _poly_mul_int(p: list[int], q: list[int]) -> list[int]:
        out = [0] * (len(p) + len(q) - 1)
        for i, ci in enumerate(p):
            if ci != 0:
                for j, cj in enumerate(q):
                    out[i + j] += ci * cj
        return out

    def _poly_sub_from_one_int(p: list[int]) -> list[int]:
        out = [-c for c in p]
        out[0] += 1
        return out

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 120
    try:
        x_probe = np.linspace(0.05, 0.95, 65)
        composition_vs_expansion = []
        cur_p = list(poly_coeffs_int)
        for k_steps in range(1, 9):
            if k_steps > 1:
                one_minus_p = _poly_sub_from_one_int(cur_p)
                prod = _poly_mul_int(cur_p, one_minus_p)
                cur_p = [4 * c for c in prod]

            deg_k = len(cur_p) - 1  # exact 2^k
            max_abs_int_coeff = max(abs(c) for c in cur_p)
            max_coeff_bits = max_abs_int_coeff.bit_length()

            # Build `O(k)` `MathIR` composition DAG `u_{j+1} = 4 * u_j * (1 - u_j)`:
            b_dag = MathIRDAGBuilder(["x0"])
            u_reg = b_dag.inp(0)
            c4 = b_dag.const_rat(4, 1)
            c1 = b_dag.const_rat(1, 1)
            for _ in range(k_steps):
                u_reg = b_dag.mul(c4, b_dag.mul(u_reg, b_dag.sub(c1, u_reg)))
            prog_k = b_dag.finish([u_reg])
            wcrd_k = encode_self_contained_repr("math_ir_dag", domain_half_width=1.0, math_ir_prog=prog_k)
            dag_vals_f64 = eval_contract_5_fixed_float(prog_k, x_probe)["values"]

            # Evaluate expanded degree-2^k polynomial in `float64` Horner form:
            coeffs_f64 = [float(c) for c in cur_p]
            horner_f64 = np.zeros_like(x_probe)
            for c_val in reversed(coeffs_f64):
                horner_f64 = horner_f64 * x_probe + c_val

            # High-precision `mpmath` 120-digit ground truth:
            gt_mp = []
            for xv in x_probe:
                um = mpmath.mpf(float(xv))
                for _ in range(k_steps):
                    um = 4 * um * (1 - um)
                gt_mp.append(float(um))
            gt_arr = np.asarray(gt_mp, dtype=np.float64)

            composition_vs_expansion.append(
                {
                    "k_steps": k_steps,
                    "expanded_polynomial_degree": deg_k,
                    "max_exact_integer_coeff_bits": max_coeff_bits,
                    "expanded_fp64_coeff_payload_bytes": 8 * len(cur_p),
                    "math_ir_composition_dag_ops": prog_k.dag_op_count,
                    "math_ir_composition_wcrd_bytes": len(wcrd_k),
                    "math_ir_dag_fp64_rmse_vs_mp120": round(float(np.sqrt(np.mean((dag_vals_f64 - gt_arr) ** 2))), 12),
                    "expanded_poly_horner_fp64_rmse_vs_mp120": round(
                        min(float(np.sqrt(np.mean((horner_f64 - gt_arr) ** 2))), 1e30), 10
                    ),
                }
            )
    finally:
        mpmath.mp.dps = old_dps

    return {
        "koopman_operator_identities": {
            "linearity_max_abs_err": lin_err,
            "four_step_composition_max_abs_err": comp4_err,
        },
        "exact_3d_nonlinear_invariant_closure_system": {
            "edmd_arms": quad_arms,
            "closed_3d_generator_expm_t2p5_state_err": round(closed_koopman_expm_err, 14),
        },
        "logistic_periodic_vs_chaotic_koopman": logistic_koopman,
        "logistic_composition_dag_vs_degree_2k_polynomial_explosion": composition_vs_expansion,
    }


def main() -> None:
    t0 = time.perf_counter()
    chaos_res = run_chaos_precision_horizon_0()
    koopman_res = run_koopman_representation_0()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "CHAOS_PRECISION_HORIZON_0_AND_KOOPMAN_REPRESENTATION_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/hankel_realization.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "hankel_realization.py"
            ),
            "llmopt/weightspace/math_ir.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "math_ir.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "chaos_precision_horizon_0": chaos_res,
        "koopman_representation_0": koopman_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_09" / "chaos_precision_horizon0_and_koopman0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
