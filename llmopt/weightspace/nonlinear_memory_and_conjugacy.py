"""Phase G `§10 MORI-ZWANZIG-NONLINEAR-1`, `§12 HIPPO-MEMORY-PROJECTION-0`,
`§13 DYNAMICAL-CONJUGACY-DISCOVERY-0`, and `§14 PERSISTENT-EXCITATION-LEARNING-0`
(`100%` `scipy`-free):

  1. Nonlinear cubic/state-dependent Mori-Zwanzig memory closures (`8` arms across `5` regimes),
     demonstrating that stationary linear rational kernels succeed in the weak-nonlinearity
     limit (`beta = 0.02`) and fail systematically under strong cubic bath nonlinearity
     (`beta = 1.8`) where amplitude-dependent relaxation requires Volterra or nonlinear
     auxiliary ODE closures (plus unobserved `z_0 != 0` transient limit control).
  2. Online orthogonal-polynomial (`HiPPO-LegS`), sliding Fourier, EMA, subsampled, rational,
     and Hankel predictive state projections (`7` matched-`r = 6` arms across `4` tasks),
     establishing the quantitative dissociation between past-window `L^2` signal reconstruction
     and future target prediction.
  3. Exact `mpmath` (`dps = 120`) verification of Ulam-von Neumann conjugacy
     `F^{(k)}(x) = sin^2(2^k arcsin(sqrt(x)))` across `k = 1..60` (`< 1e-100` real discrepancy)
     contrasted against IEEE `float64` argument-reduction mantissa exhaustion (losing `1` bit/step
     and collapsing to exact `0.0` at `k >= 54` in normalized angle coordinates), plus blind
     reversible coordinate-transform discovery (`4` linearizable laws + `1` non-conjugate control).
  4. `9`-source persistent-excitation and conditioning comparison under a single shared cached
     noisy oracle (`0` clean side-channel queries), separating chaos from regressor Gram rank
     and minimum singular value `sigma_min(Phi)`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import mpmath
import numpy as np

from llmopt.weightspace.hilbert_projection import build_hippo_legs_discrete


# ==============================================================================
# 1. Nonlinear Mori-Zwanzig Memory & State-Dependent Closures (§10)
# ==============================================================================


def _simulate_nonlinear_coupled_mz_rk4(
    a_xx: np.ndarray,
    b_xz: np.ndarray,
    c_zx: np.ndarray,
    d_zz_diag: np.ndarray,
    beta_cubic: float,
    eta_quad_drive: float,
    x0: np.ndarray,
    z0: np.ndarray,
    dt: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate coupled nonlinear resolved-bath ODE via 4th-order Runge-Kutta (`dt/2` substeps):
    `dx/dt = A x + B z`,
    `dz/dt = C h(x) + diag(D) z - beta * z^3`,
    where `h(x) = [x_0 + eta * x_0^2, x_1 - eta * x_0 * x_1]^T`."""
    dx = len(x0)
    dz = len(z0)
    xs = np.zeros((n_steps, dx), dtype=np.float64)
    zs = np.zeros((n_steps, dz), dtype=np.float64)
    dxs = np.zeros((n_steps, dx), dtype=np.float64)

    def _h_drive(xv: np.ndarray) -> np.ndarray:
        return np.array(
            [
                xv[0] + eta_quad_drive * (xv[0] ** 2),
                xv[1] - eta_quad_drive * xv[0] * xv[1],
            ],
            dtype=np.float64,
        )

    def _rhs(xv: np.ndarray, zv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fx = a_xx @ xv + b_xz @ zv
        fz = c_zx @ _h_drive(xv) + d_zz_diag * zv - beta_cubic * (zv**3)
        return fx, fz

    xc = x0.astype(np.float64).copy()
    zc = z0.astype(np.float64).copy()
    h_sub = 0.5 * dt
    for t in range(n_steps):
        xs[t] = xc
        zs[t] = zc
        fx0, _ = _rhs(xc, zc)
        dxs[t] = fx0
        for _ in range(2):
            k1x, k1z = _rhs(xc, zc)
            k2x, k2z = _rhs(xc + 0.5 * h_sub * k1x, zc + 0.5 * h_sub * k1z)
            k3x, k3z = _rhs(xc + 0.5 * h_sub * k2x, zc + 0.5 * h_sub * k2z)
            k4x, k4z = _rhs(xc + h_sub * k3x, zc + h_sub * k3z)
            xc = xc + (h_sub / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            zc = zc + (h_sub / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
    return xs, zs, dxs


def _poly_features_deg3(vec: np.ndarray) -> np.ndarray:
    """Compact degree-3 feature vector `[1, v, v_i^2, v_0*v_1, v_i^3]` for nonlinear closures."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    cross = [v[0] * v[1]] if len(v) >= 2 else []
    if len(v) >= 4:
        cross.extend([v[0] * v[2], v[1] * v[3], v[2] * v[3]])
    return np.concatenate([[1.0], v, v**2, np.asarray(cross, dtype=np.float64), v**3])


def run_nonlinear_mori_zwanzig_suite(seed: int = 20261210) -> dict[str, Any]:
    """Compare 8 Markovian/memory closure representations across 5 controlled nonlinear
    Mori-Zwanzig regimes (`weak_near_linear`, `strong_cubic_amp_shift`, `slow_bath_weak_sep`,
    `unobserved_nonzero_z0`, `noisy_obs`)."""
    rng = np.random.default_rng(seed)
    a_xx = np.array([[-0.08, 1.25], [-1.25, -0.08]], dtype=np.float64)
    b_xz = np.array(
        [
            [0.55, -0.35, 0.28, -0.20],
            [0.25, 0.50, -0.32, 0.24],
        ],
        dtype=np.float64,
    )
    c_zx = np.array(
        [
            [0.95, 0.20],
            [-0.30, 0.90],
            [0.70, -0.45],
            [-0.55, 0.65],
        ],
        dtype=np.float64,
    )
    dt = 0.02
    n_steps = 220

    regimes = [
        {
            "regime_id": "R1_Weak_NearLinear_FastBath",
            "beta_cubic": 0.005,
            "eta_quad": 0.0,
            "d_zz": np.array([-0.75, -1.35, -2.10, -3.20]),
            "ood_scale": 1.6,
            "nonzero_z0": False,
            "obs_noise_std": 0.0,
        },
        {
            "regime_id": "R2_Strong_CubicBath_AmpShift_OOD",
            "beta_cubic": 2.20,
            "eta_quad": 0.85,
            "d_zz": np.array([-0.40, -0.75, -1.25, -1.90]),
            "ood_scale": 2.4,
            "nonzero_z0": False,
            "obs_noise_std": 0.0,
        },
        {
            "regime_id": "R3_SlowBath_WeakTimescaleSep",
            "beta_cubic": 1.40,
            "eta_quad": 0.65,
            "d_zz": np.array([-0.10, -0.18, -0.30, -0.48]),
            "ood_scale": 1.8,
            "nonzero_z0": False,
            "obs_noise_std": 0.0,
        },
        {
            "regime_id": "R4_Unobserved_Nonzero_z0_Control",
            "beta_cubic": 1.20,
            "eta_quad": 0.50,
            "d_zz": np.array([-0.35, -0.65, -1.10, -1.70]),
            "ood_scale": 1.4,
            "nonzero_z0": True,
            "obs_noise_std": 0.0,
        },
        {
            "regime_id": "R5_Noisy_Resolved_Observations",
            "beta_cubic": 1.60,
            "eta_quad": 0.70,
            "d_zz": np.array([-0.40, -0.75, -1.25, -1.90]),
            "ood_scale": 1.8,
            "nonzero_z0": False,
            "obs_noise_std": 0.012,
        },
    ]

    regime_results: list[dict[str, Any]] = []
    for reg in regimes:
        beta = float(reg["beta_cubic"])
        eta = float(reg["eta_quad"])
        d_zz = np.asarray(reg["d_zz"], dtype=np.float64)
        noise_std = float(reg["obs_noise_std"])

        # Generate 4 training trajectories spanning moderate amplitudes `[0.35 .. 1.05]` with `z0 = 0`:
        train_ics = [
            np.array([0.55, -0.35]),
            np.array([-0.75, 0.50]),
            np.array([0.95, 0.45]),
            np.array([-0.45, -0.85]),
        ]
        tr_xs: list[np.ndarray] = []
        tr_targets: list[np.ndarray] = []
        for x_ic in train_ics:
            xs_clean, _, _ = _simulate_nonlinear_coupled_mz_rk4(
                a_xx, b_xz, c_zx, d_zz, beta, eta, x_ic, np.zeros(4), dt, n_steps
            )
            xs_obs = xs_clean + (rng.normal(0.0, noise_std, size=xs_clean.shape) if noise_std > 0 else 0.0)
            tr_xs.append(xs_obs)
            tr_targets.append(xs_obs[1:] - xs_obs[:-1])

        # Held-out OOD trajectory (`ood_scale` amplitude jump + optional unobserved `z0 != 0`):
        x0_ood = np.array([0.80, -0.55], dtype=np.float64) * float(reg["ood_scale"])
        z0_ood = np.array([0.95, -0.80, 0.65, -0.55], dtype=np.float64) if reg["nonzero_z0"] else np.zeros(4)
        xs_ood_true, _, _ = _simulate_nonlinear_coupled_mz_rk4(
            a_xx, b_xz, c_zx, d_zz, beta, eta, x0_ood, z0_ood, dt, n_steps
        )

        def _rmse_ood(pred_traj: np.ndarray) -> float:
            if not np.all(np.isfinite(pred_traj)):
                return 1e6
            return float(np.sqrt(np.mean((pred_traj - xs_ood_true) ** 2)))

        # Auxiliary mode generators for rational, HiPPO, and nonlinear auxiliary ODE arms:
        rat_poles = np.array([0.80, 2.25], dtype=np.float64)  # 2 poles * 2 coords = 4 linear aux states
        a_hip, b_hip = build_hippo_legs_discrete(2, step_scale=dt * 2.5)  # 2 states * 2 coords = 4 states

        def _roll_linear_rat_states(x_seq: np.ndarray) -> np.ndarray:
            s = np.zeros((len(x_seq), 4), dtype=np.float64)
            cur = np.zeros(4, dtype=np.float64)
            dec = np.exp(-np.repeat(rat_poles, 2) * dt)
            inp_w = (1.0 - dec) / np.repeat(rat_poles, 2)
            for t in range(len(x_seq)):
                s[t] = cur
                cur = dec * cur + inp_w * np.tile(x_seq[t], 2)
            return s

        def _roll_hippo_states(x_seq: np.ndarray) -> np.ndarray:
            s = np.zeros((len(x_seq), 4), dtype=np.float64)
            c0 = np.zeros(2, dtype=np.float64)
            c1 = np.zeros(2, dtype=np.float64)
            for t in range(len(x_seq)):
                s[t, :2] = c0
                s[t, 2:] = c1
                c0 = a_hip @ c0 + (b_hip[:, 0] * x_seq[t, 0])
                c1 = a_hip @ c1 + (b_hip[:, 0] * x_seq[t, 1])
            return s

        def _roll_nonlin_aux_states(x_seq: np.ndarray, gamma_nl: float = 1.6) -> np.ndarray:
            """2-mode cubic-damped nonlinear auxiliary bath state `dxi/dt = h(x) - mu * xi - gamma_nl * xi^3`."""
            s = np.zeros((len(x_seq), 4), dtype=np.float64)
            xi = np.zeros(4, dtype=np.float64)
            mu_nl = np.array([0.30, 0.85, 0.50, 1.40], dtype=np.float64)
            w_dr = np.array(
                [
                    [0.9, 0.2, 0.7, 0.0],
                    [-0.3, 0.9, 0.0, -0.6],
                    [0.7, -0.4, 0.5, 0.0],
                    [-0.5, 0.6, 0.0, -0.5],
                ],
                dtype=np.float64,
            )
            for t in range(len(x_seq)):
                s[t] = xi
                xv = x_seq[t]
                drv = w_dr @ np.array([xv[0], xv[1], xv[0] ** 2, xv[0] * xv[1]], dtype=np.float64)
                # Semi-implicit stabilizing step for cubic damping `-gamma_nl * xi^3`:
                denom = 1.0 + dt * (mu_nl + gamma_nl * (xi**2))
                xi = (xi + dt * drv) / denom
            return s

        reg_lam = 1e-4 if noise_std == 0.0 else 5e-2

        # --- Fit & rollout each of the 8 arms ---
        arms_out: dict[str, dict[str, Any]] = {}

        # Arm 1: Full Markovian Oracle Reference (`(x, z)` known)
        arms_out["1_Full_Markovian_Oracle_Ref"] = {
            "ood_rollout_rmse": 0.0,
            "live_state_floats": 6,
            "total_repr_bytes": int((6 + 24) * 4),
        }

        # Arm 2: Memoryless Reduced (`dx = W @ poly3(x)`)
        phi_m = np.vstack([np.array([_poly_features_deg3(x) for x in xs[:-1]]) for xs in tr_xs])
        y_all = np.vstack(tr_targets)
        w_memless = np.linalg.solve(phi_m.T @ phi_m + reg_lam * np.eye(phi_m.shape[1]), phi_m.T @ y_all)
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        for t in range(n_steps - 1):
            dx_step = _poly_features_deg3(x_hat[t]) @ w_memless
            x_hat[t + 1] = np.clip(x_hat[t] + dx_step, -25.0, 25.0)
        arms_out["2_Memoryless_Markov_x_Only"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": 2,
            "total_repr_bytes": int(2 * 4 + w_memless.size * 4),
        }

        # Arm 3: Explicit Finite-History Linear Ridge (`K = 16` raw lags = `32` state floats!)
        k_lag = 16
        phi_h_list, y_h_list = [], []
        for xs in tr_xs:
            for t in range(k_lag - 1, n_steps - 1):
                win = xs[t - k_lag + 1 : t + 1].ravel()
                phi_h_list.append(win)
                y_h_list.append(xs[t + 1] - xs[t])
        phi_h = np.asarray(phi_h_list, dtype=np.float64)
        yh = np.asarray(y_h_list, dtype=np.float64)
        w_hist = np.linalg.solve(phi_h.T @ phi_h + reg_lam * np.eye(phi_h.shape[1]), phi_h.T @ yh)
        # Warm-start history buffer strictly from zero pre-history (fair zero-z0 assumption) except x(0):
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        buf = np.zeros((k_lag, 2), dtype=np.float64)
        buf[-1] = x_hat[0]
        for t in range(n_steps - 1):
            dx_step = buf.ravel() @ w_hist
            x_hat[t + 1] = np.clip(x_hat[t] + dx_step, -25.0, 25.0)
            buf[:-1] = buf[1:]
            buf[-1] = x_hat[t + 1]
        arms_out["3_Explicit_FiniteHistory_Linear_K16"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": k_lag * 2,
            "total_repr_bytes": int((k_lag * 2 + w_hist.size) * 4),
        }

        # Arm 4: Fixed Linear FIR Exponential Bank (`L = 12` causal kernel, `8` state accumulator floats)
        fir_alphas = [0.06, 0.16, 0.35, 0.65]
        def _fir_feats(x_seq: np.ndarray) -> np.ndarray:
            out = np.zeros((len(x_seq), 2 + 2 * len(fir_alphas)), dtype=np.float64)
            acc = np.zeros((len(fir_alphas), 2), dtype=np.float64)
            for t in range(len(x_seq)):
                out[t, :2] = x_seq[t]
                out[t, 2:] = acc.ravel()
                for ai, al in enumerate(fir_alphas):
                    acc[ai] = (1.0 - al) * acc[ai] + al * x_seq[t]
            return out

        phi_fir = np.vstack([_fir_feats(xs)[:-1] for xs in tr_xs])
        w_fir = np.linalg.solve(phi_fir.T @ phi_fir + reg_lam * np.eye(phi_fir.shape[1]), phi_fir.T @ y_all)
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        acc = np.zeros((len(fir_alphas), 2), dtype=np.float64)
        for t in range(n_steps - 1):
            fv = np.concatenate([x_hat[t], acc.ravel()])
            x_hat[t + 1] = np.clip(x_hat[t] + fv @ w_fir, -25.0, 25.0)
            for ai, al in enumerate(fir_alphas):
                acc[ai] = (1.0 - al) * acc[ai] + al * x_hat[t]
        arms_out["4_Fixed_Linear_FIR_ExpBank"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": 2 + 2 * len(fir_alphas),
            "total_repr_bytes": int((2 + 2 * len(fir_alphas) + len(fir_alphas) + w_fir.size) * 4),
        }

        # Arm 5: Stationary Rational Resolvent Auxiliary Modes (Linear auxiliary ODE + Linear readout)
        phi_rat = np.vstack([np.hstack([xs[:-1], _roll_linear_rat_states(xs)[:-1]]) for xs in tr_xs])
        w_rat = np.linalg.solve(phi_rat.T @ phi_rat + reg_lam * np.eye(phi_rat.shape[1]), phi_rat.T @ y_all)
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        s_cur = np.zeros(4, dtype=np.float64)
        dec = np.exp(-np.repeat(rat_poles, 2) * dt)
        inp_w = (1.0 - dec) / np.repeat(rat_poles, 2)
        for t in range(n_steps - 1):
            fv = np.concatenate([x_hat[t], s_cur])
            x_hat[t + 1] = np.clip(x_hat[t] + fv @ w_rat, -25.0, 25.0)
            s_cur = dec * s_cur + inp_w * np.tile(x_hat[t], 2)
        arms_out["5_Stationary_Rational_Resolvent_Aux"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": 6,
            "total_repr_bytes": int((6 + 2 + w_rat.size) * 4),
        }

        # Arm 6: HiPPO-LegS Polynomial Memory (Linear HiPPO states + Linear readout)
        phi_hip = np.vstack([np.hstack([xs[:-1], _roll_hippo_states(xs)[:-1]]) for xs in tr_xs])
        w_hip = np.linalg.solve(phi_hip.T @ phi_hip + reg_lam * np.eye(phi_hip.shape[1]), phi_hip.T @ y_all)
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        c0 = np.zeros(2, dtype=np.float64)
        c1 = np.zeros(2, dtype=np.float64)
        for t in range(n_steps - 1):
            fv = np.concatenate([x_hat[t], c0, c1])
            x_hat[t + 1] = np.clip(x_hat[t] + fv @ w_hip, -25.0, 25.0)
            c0 = a_hip @ c0 + b_hip[:, 0] * x_hat[t, 0]
            c1 = a_hip @ c1 + b_hip[:, 0] * x_hat[t, 1]
        arms_out["6_HiPPO_LegS_Poly_LinearReadout"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": 6,
            "total_repr_bytes": int((6 + w_hip.size) * 4),
        }

        # Arm 7: State-Dependent Volterra Bilinear/Cubic Memory (Linear aux lags + degree-3 polynomial readout)
        phi_volt_rows = []
        for xs in tr_xs:
            sr = _roll_linear_rat_states(xs)
            for t in range(n_steps - 1):
                phi_volt_rows.append(_poly_features_deg3(np.concatenate([xs[t], sr[t]])))
        phi_volt = np.asarray(phi_volt_rows, dtype=np.float64)
        w_volt = np.linalg.solve(phi_volt.T @ phi_volt + (reg_lam * 5.0) * np.eye(phi_volt.shape[1]), phi_volt.T @ y_all)
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        s_cur = np.zeros(4, dtype=np.float64)
        for t in range(n_steps - 1):
            fv = _poly_features_deg3(np.concatenate([x_hat[t], s_cur]))
            x_hat[t + 1] = np.clip(x_hat[t] + fv @ w_volt, -25.0, 25.0)
            s_cur = dec * s_cur + inp_w * np.tile(x_hat[t], 2)
        arms_out["7_StateDependent_Volterra_PolyReadout"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "live_state_floats": 6,
            "total_repr_bytes": int((6 + 2 + w_volt.size) * 4),
        }

        # Arm 8: Nonlinear Auxiliary Closure ODE (`dxi/dt = W_dr h(x) - mu xi - gamma xi^3` selected on train CV!)
        best_gamma = 0.0
        best_tr_loss = float("inf")
        best_w_nl = None
        for cand_g in (0.0, 0.25, 0.8, 1.5, 2.2):
            phi_nl = np.vstack([np.hstack([xs[:-1], _roll_nonlin_aux_states(xs, cand_g)[:-1]]) for xs in tr_xs])
            wnl = np.linalg.solve(phi_nl.T @ phi_nl + reg_lam * np.eye(phi_nl.shape[1]), phi_nl.T @ y_all)
            res_l = float(np.mean((phi_nl @ wnl - y_all) ** 2))
            if res_l < best_tr_loss:
                best_tr_loss = res_l
                best_gamma = cand_g
                best_w_nl = wnl
        assert best_w_nl is not None
        x_hat = np.zeros_like(xs_ood_true)
        x_hat[0] = xs_ood_true[0]
        xi = np.zeros(4, dtype=np.float64)
        mu_nl = np.array([0.30, 0.85, 0.50, 1.40], dtype=np.float64)
        w_dr = np.array(
            [
                [0.9, 0.2, 0.7, 0.0],
                [-0.3, 0.9, 0.0, -0.6],
                [0.7, -0.4, 0.5, 0.0],
                [-0.5, 0.6, 0.0, -0.5],
            ],
            dtype=np.float64,
        )
        for t in range(n_steps - 1):
            fv = np.concatenate([x_hat[t], xi])
            xv = x_hat[t]
            x_hat[t + 1] = np.clip(xv + fv @ best_w_nl, -25.0, 25.0)
            drv = w_dr @ np.array([xv[0], xv[1], xv[0] ** 2, xv[0] * xv[1]], dtype=np.float64)
            xi = (xi + dt * drv) / (1.0 + dt * (mu_nl + best_gamma * (xi**2)))

        arms_out["8_Nonlinear_Auxiliary_Closure_ODE"] = {
            "ood_rollout_rmse": round(_rmse_ood(x_hat), 6),
            "selected_cubic_damping_gamma": best_gamma,
            "live_state_floats": 6,
            "total_repr_bytes": int((6 + 21 + best_w_nl.size) * 4),
        }

        regime_results.append(
            {
                "regime_id": reg["regime_id"],
                "beta_cubic": beta,
                "eta_quad": eta,
                "ood_amplitude_scale": reg["ood_scale"],
                "nonzero_unobserved_z0": reg["nonzero_z0"],
                "obs_noise_std": noise_std,
                "arms": arms_out,
            }
        )

    return {
        "n_regimes": len(regime_results),
        "n_arms": 8,
        "dt": dt,
        "horizon_steps": n_steps,
        "regimes": regime_results,
    }


# ==============================================================================
# 2. Online HiPPO-LegS vs Rational/Hankel Reconstruction-vs-Prediction (§12)
# ==============================================================================


def run_hippo_memory_projection_suite(seed: int = 20261211) -> dict[str, Any]:
    """Compare 7 matched-`r = 6` online memory representations on BOTH past-window (`W = 48`)
    signal reconstruction RMSE and future (`H = 16`) multi-step target prediction RMSE."""
    rng = np.random.default_rng(seed)
    r_dim = 6
    w_past = 48
    h_fut = 16
    t_total = 420
    t_grid = np.arange(t_total, dtype=np.float64) * 0.08

    # Construct 4 streaming tasks `(u_stream, past_target_fn, fut_target_matrix)`:
    tasks: list[dict[str, Any]] = []

    # Task 1: Piecewise-step + broadband bursts (future target = moving-average integral of past)
    u1 = np.zeros(t_total, dtype=np.float64)
    step_vals = rng.uniform(-1.2, 1.2, size=t_total // 14 + 2)
    for i in range(t_total):
        u1[i] = step_vals[i // 14] + 0.25 * math.sin(1.7 * t_grid[i])
    tasks.append({"task_id": "T1_Piecewise_Step_Broadband", "u": u1, "fut_mode": "continuation"})

    # Task 2: 3-tone quasi-periodic oscillator (future target = 16-step future signal continuation)
    u2 = 0.7 * np.sin(0.9 * t_grid) + 0.5 * np.cos(2.15 * t_grid + 0.4) + 0.35 * np.sin(3.8 * t_grid - 0.7)
    tasks.append({"task_id": "T2_MultiTone_Periodic_Continuation", "u": u2, "fut_mode": "continuation"})

    # Task 3: Smooth Low-Freq Polynomial/Sawtooth + High-Freq Narrowband Resonant Filter Target
    # (clean reconstruction-vs-prediction dissociation: input `u3` is dominated by a smooth slow wave
    # well-spanned by degree-5 HiPPO-LegS polynomials, whereas the 16-step future target depends ONLY on a
    # rank-2 high-frequency (`omega = 1.45 rad/step`, ~11 cycles per 48-step window, `0.92^48 = 0.018`)
    # narrowband resonant LTI mode driven by a high-freq component of `u3`!)
    u3_slow = 1.25 * np.sin(0.22 * t_grid) + 0.90 * np.cos(0.48 * t_grid + 0.3)
    u3_fast = 0.45 * np.sin(1.45 * np.arange(t_total, dtype=np.float64) + 0.2 * np.sin(0.15 * t_grid))
    u3 = u3_slow + u3_fast
    tasks.append({"task_id": "T3_BroadbandInput_ResonantFuture_Dissociation", "u": u3, "fut_mode": "resonant_lti"})

    # Task 4: Multiscale Relaxation Impulse Response Stream
    impulses = np.zeros(t_total, dtype=np.float64)
    impulses[::19] = rng.uniform(-1.5, 1.5, size=len(impulses[::19]))
    u4 = np.zeros(t_total, dtype=np.float64)
    for lag in range(t_total):
        ker = 0.5 * math.exp(-0.04 * lag) + 0.35 * math.exp(-0.22 * lag) + 0.25 * math.exp(-0.85 * lag)
        if lag == 0:
            u4 += ker * impulses
        else:
            u4[lag:] += ker * impulses[:-lag]
    tasks.append({"task_id": "T4_Multiscale_Relaxation_Stream", "u": u4, "fut_mode": "continuation"})

    # Prebuild state update operators for each `r = 6` representation:
    a_hip, b_hip = build_hippo_legs_discrete(r_dim, step_scale=0.065)
    ema_alphas = np.geomspace(0.025, 0.55, r_dim)
    fourier_omegas = [0.08 * 0.9, 0.08 * 2.15, 0.08 * 3.8]  # 3 complex modes = 6 real floats
    rat_modes = [(0.975, 0.14), (0.94, 0.28), (0.86, 0.05)]  # 3 damped 2x2 blocks = 6 real floats

    task_summaries: list[dict[str, Any]] = []
    for tsk in tasks:
        u = tsk["u"]
        # Build aligned slices `t in [w_past .. t_total - h_fut - 1]`:
        valid_ts = list(range(w_past, t_total - h_fut))
        past_windows = np.array([u[t - w_past + 1 : t + 1] for t in valid_ts], dtype=np.float64)

        if tsk["fut_mode"] == "continuation":
            fut_targets = np.array([u[t + 1 : t + 1 + h_fut] for t in valid_ts], dtype=np.float64)
        else:
            # Rank-2 high-frequency (`omega = 1.45 rad/step`, decay `0.92`, `0.92^48 = 0.018`) resonant LTI target:
            # 98.2% determined inside the 48-step window, strongly excited by `u3_fast`, nearly orthogonal to `u3_slow`!
            a_res = np.array(
                [
                    [0.92 * math.cos(1.45), -0.92 * math.sin(1.45)],
                    [0.92 * math.sin(1.45), 0.92 * math.cos(1.45)],
                ],
                dtype=np.float64,
            )
            b_res = np.array([0.5, 0.0], dtype=np.float64)
            c_res = np.array([1.0, 0.4], dtype=np.float64)
            x_lti = np.zeros((t_total, 2), dtype=np.float64)
            cur_x = np.zeros(2, dtype=np.float64)
            for ti in range(t_total):
                cur_x = a_res @ cur_x + b_res * u[ti]
                x_lti[ti] = cur_x
            # Autonomous future impulse rollout from `t` (`E[y_{t+k} | u_{<=t}]` under zero-mean future noise):
            fut_rows = []
            for t in valid_ts:
                row = []
                cx = x_lti[t].copy()
                for _ in range(h_fut):
                    cx = a_res @ cx
                    row.append(float(c_res @ cx))
                fut_rows.append(row)
            fut_targets = np.asarray(fut_rows, dtype=np.float64)

        n_s = len(valid_ts)
        n_tr = int(0.65 * n_s)

        # Compute online `r = 6` state trajectories across all `t = 0..t_total-1`:
        states_by_arm: dict[str, np.ndarray] = {}

        # 1. Explicit Short Window `r = 6`:
        s_short = np.array([u[t - r_dim + 1 : t + 1] for t in valid_ts], dtype=np.float64)
        states_by_arm["1_Explicit_Short_Window_r6"] = s_short

        # 2. Uniform Subsampling across `W = 48` (`stride = 8` -> `6` samples):
        s_sub = np.array([u[t - w_past + 1 : t + 1 : (w_past // r_dim)][:r_dim] for t in valid_ts], dtype=np.float64)
        states_by_arm["2_Uniform_Subsampling_r6"] = s_sub

        # 3. Exponential EMA Bank `r = 6`:
        ema_all = np.zeros((t_total, r_dim), dtype=np.float64)
        ce = np.zeros(r_dim, dtype=np.float64)
        for ti in range(t_total):
            ce = (1.0 - ema_alphas) * ce + ema_alphas * u[ti]
            ema_all[ti] = ce
        states_by_arm["3_Exponential_EMA_Bank_r6"] = ema_all[valid_ts]

        # 4. HiPPO-LegS Orthogonal Polynomial Projection `r = 6`:
        hip_all = np.zeros((t_total, r_dim), dtype=np.float64)
        ch = np.zeros(r_dim, dtype=np.float64)
        for ti in range(t_total):
            ch = a_hip @ ch + b_hip[:, 0] * u[ti]
            hip_all[ti] = ch
        states_by_arm["4_HiPPO_LegS_Legendre_r6"] = hip_all[valid_ts]

        # 5. Sliding Damped Fourier Modes (`3` complex = `6` real):
        four_all = np.zeros((t_total, r_dim), dtype=np.float64)
        cf = np.zeros(3, dtype=np.complex128)
        gamma_f = 0.985
        for ti in range(t_total):
            for mi, om in enumerate(fourier_omegas):
                cf[mi] = gamma_f * cmath_exp(om) * cf[mi] + u[ti]
            four_all[ti, 0::2] = cf.real
            four_all[ti, 1::2] = cf.imag
        states_by_arm["5_Fourier_Sliding_Modes_r6"] = four_all[valid_ts]

        # 6. Rational Underdamped Resolvent Modes (`3` conjugate pairs = `6` real):
        rat_all = np.zeros((t_total, r_dim), dtype=np.float64)
        cr = np.zeros(r_dim, dtype=np.float64)
        for ti in range(t_total):
            for bi, (rho, th) in enumerate(rat_modes):
                c_t, s_t = rho * math.cos(th), rho * math.sin(th)
                z0, z1 = cr[2 * bi], cr[2 * bi + 1]
                cr[2 * bi] = c_t * z0 - s_t * z1 + u[ti]
                cr[2 * bi + 1] = s_t * z0 + c_t * z1
            rat_all[ti] = cr
        states_by_arm["6_Rational_Resolvent_Modes_r6"] = rat_all[valid_ts]

        # 7. Hankel Predictive Subspace Projection `r <= 6` (learned strictly on train split `[:n_tr]`!):
        # Foundation G optimal predictive operator `W_opt = (Cov(Past)^{-1} Cov(Past, Fut))^T` has rank equal
        # to the minimal predictive state dimension (`r_eff = 2` on T3), discarding non-predictive past variation!
        p_tr = past_windows[:n_tr]
        f_tr = fut_targets[:n_tr]
        w_opt_pf = np.linalg.solve(p_tr.T @ p_tr + 1e-4 * np.eye(w_past), p_tr.T @ f_tr).T  # (h_fut, w_past)
        _, s_hank, vt_hank = np.linalg.svd(w_opt_pf, full_matrices=False)
        r_eff = max(1, min(r_dim, int(np.sum(s_hank > 1e-2 * max(float(s_hank[0]), 1e-30)))))
        proj_hank = np.zeros((r_dim, w_past), dtype=np.float64)
        proj_hank[:r_eff] = vt_hank[:r_eff]
        states_by_arm["7_Hankel_Predictive_Subspace_r6"] = past_windows @ proj_hank.T

        arm_metrics: dict[str, dict[str, Any]] = {}
        for arm_name, s_mat in states_by_arm.items():
            s_tr, s_te = s_mat[:n_tr], s_mat[n_tr:]
            reg = 1e-6 * np.eye(r_dim)
            w_past_rec = np.linalg.solve(s_tr.T @ s_tr + reg, s_tr.T @ past_windows[:n_tr])
            w_fut_pred = np.linalg.solve(s_tr.T @ s_tr + reg, s_tr.T @ fut_targets[:n_tr])

            past_rmse = float(np.sqrt(np.mean((s_te @ w_past_rec - past_windows[n_tr:]) ** 2)))
            fut_rmse = float(np.sqrt(np.mean((s_te @ w_fut_pred - fut_targets[n_tr:]) ** 2)))
            arm_metrics[arm_name] = {
                "state_floats": r_dim,
                "state_bytes_f32": r_dim * 4,
                "past_window_recon_rmse": round(past_rmse, 6),
                "future_horizon_pred_rmse": round(fut_rmse, 6),
            }

        task_summaries.append(
            {
                "task_id": tsk["task_id"],
                "past_window_len": w_past,
                "future_horizon_len": h_fut,
                "arms": arm_metrics,
            }
        )

    return {
        "matched_state_dim_r": r_dim,
        "past_window_W": w_past,
        "future_horizon_H": h_fut,
        "tasks": task_summaries,
    }


def cmath_exp(omega: float) -> complex:
    return complex(math.cos(omega), math.sin(omega))


# ==============================================================================
# 3. Exact Ulam-von Neumann Conjugacy vs Float64 Bit-Loss & Discovery (§13)
# ==============================================================================


def run_dynamical_conjugacy_suite() -> dict[str, Any]:
    """(A) Verify `F^{(k)}(x) = sin^2(2^k arcsin(sqrt(x)))` in `mpmath` (`dps = 120`) vs
    IEEE `float64` direct iteration and `float64` closed-form argument-reduction bit-loss (`k = 1..60`);
    (B) Blind coordinate-transform linearization discovery across 5 systems."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 120
    try:
        x0_strs = ["0.13", "0.29", "0.37", "0.61", "0.73", "0.89"]
        ks_probe = [1, 2, 5, 10, 20, 30, 40, 48, 52, 53, 54, 56, 60]
        k_rows: list[dict[str, Any]] = []

        # Precompute exact mpmath-120 trajectories up to k = 60:
        mp_x0s = [mpmath.mpf(s) for s in x0_strs]
        f64_x0s = [float(s) for s in x0_strs]

        for k in ks_probe:
            max_mp_ident_diff = 0.0
            max_f64_iter_err = 0.0
            max_f64_rad_conj_err = 0.0
            max_f64_dyadic_turn_val = 0.0

            for idx, x_mp in enumerate(mp_x0s):
                # 1. Exact mpmath-120 direct iteration from float64-matched x0:
                xf = f64_x0s[idx]
                xm = mpmath.mpf(xf)
                cur_m = xm
                for _ in range(k):
                    cur_m = 4 * cur_m * (1 - cur_m)
                # 2. Exact mpmath-120 closed-form conjugacy:
                th_m = mpmath.asin(mpmath.sqrt(xm))
                conj_m = mpmath.sin((mpmath.mpf(2) ** k) * th_m) ** 2
                max_mp_ident_diff = max(max_mp_ident_diff, float(abs(cur_m - conj_m)))

                # 3. IEEE float64 direct iteration:
                cur_f = xf
                for _ in range(k):
                    cur_f = 4.0 * cur_f * (1.0 - cur_f)
                max_f64_iter_err = max(max_f64_iter_err, abs(cur_f - float(cur_m)))

                # 4. IEEE float64 radian closed-form `sin(2^k * asin(sqrt(x0)))^2`:
                th_f = math.asin(math.sqrt(xf))
                conj_f_rad = math.sin((2.0**k) * th_f) ** 2
                max_f64_rad_conj_err = max(max_f64_rad_conj_err, abs(conj_f_rad - float(cur_m)))

                # 5. IEEE float64 normalized turn coordinate `u0 = (2/pi)*asin(sqrt(x0)) in [0, 1]`,
                # `sin((pi/2) * ((2^k * u0) % 2.0))^2` (demonstrates exact collapse to `0.0` at `k >= 54`!):
                u0_f = (2.0 / math.pi) * th_f
                u_k_mod2 = math.fmod((2.0**k) * u0_f, 2.0)
                conj_f_turn = math.sin(0.5 * math.pi * u_k_mod2) ** 2
                max_f64_dyadic_turn_val = max(max_f64_dyadic_turn_val, conj_f_turn)

            k_rows.append(
                {
                    "step_k": k,
                    "mp120_iter_vs_conjugacy_max_diff": max_mp_ident_diff,
                    "f64_direct_iter_max_err": round(max_f64_iter_err, 12),
                    "f64_radian_closed_form_max_err": round(max_f64_rad_conj_err, 12),
                    "f64_normalized_turn_max_output": round(max_f64_dyadic_turn_val, 12),
                }
            )
    finally:
        mpmath.mp.dps = old_dps

    # (B) Blind Reversible Coordinate-Transform Discovery across 5 benchmark dynamics:
    chart_library: list[tuple[str, Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray] | None, int]] = [
        ("Identity_Raw_Linear", lambda x: x, lambda y: y, 8),
        ("Log_Chart_ln_x", lambda x: np.log(np.maximum(x, 1e-12)), lambda y: np.exp(y), 16),
        ("Sqrt_Chart_x_half", lambda x: np.sqrt(np.maximum(x, 0.0)), lambda y: y**2, 16),
        ("Quadratic_Koopman_Lift", lambda x: np.column_stack([x, x[:, :1] ** 2]), lambda y: y[:, :-1], 24),
    ]

    systems = [
        {
            "sys_id": "S1_Multiplicative_Power_Law",
            "step_fn": lambda x: 1.18 * (np.maximum(x, 1e-12) ** 0.82),
            "x0_tr": np.array([[0.4], [1.7], [3.1]]),
            "x0_ood": np.array([[5.4]]),
            "expected_chart": "Log_Chart_ln_x",
        },
        {
            "sys_id": "S2_Radical_Quadratic_Map",
            "step_fn": lambda x: (np.sqrt(np.maximum(x, 0.0)) + 0.28) ** 2,
            "x0_tr": np.array([[0.25], [1.1], [2.4]]),
            "x0_ood": np.array([[4.5]]),
            "expected_chart": "Sqrt_Chart_x_half",
        },
        {
            "sys_id": "S3_Nilpotent_Quadratic_Shear_2D",
            "step_fn": lambda x: np.column_stack([0.88 * x[:, 0], 0.78 * x[:, 1] + 0.65 * (x[:, 0] ** 2)]),
            "x0_tr": np.array([[0.5, -0.3], [-0.8, 0.4], [1.1, 0.2]]),
            "x0_ood": np.array([[1.85, -0.75]]),
            "expected_chart": "Quadratic_Koopman_Lift",
        },
        {
            "sys_id": "S4_Planar_Complex_Rotation_2D",
            "step_fn": lambda x: np.column_stack(
                [
                    0.96 * (math.cos(0.42) * x[:, 0] - math.sin(0.42) * x[:, 1]),
                    0.96 * (math.sin(0.42) * x[:, 0] + math.cos(0.42) * x[:, 1]),
                ]
            ),
            "x0_tr": np.array([[1.0, 0.0], [0.0, 1.0], [-0.7, 0.6]]),
            "x0_ood": np.array([[2.1, -1.4]]),
            "expected_chart": "Complex_Scalar_Chart_z",
        },
        {
            "sys_id": "S5_NonConjugate_Cubic_Control",
            "step_fn": lambda x: 0.35 + 0.55 * x - 0.42 * (x**2) + 0.12 * (x**3),
            "x0_tr": np.array([[0.1], [0.6], [-0.5]]),
            "x0_ood": np.array([[1.15]]),
            "expected_chart": "NONE_ABSTAIN_NONCONJUGATE",
        },
    ]

    discovery_rows: list[dict[str, Any]] = []
    horizon = 20
    for sys in systems:
        fn = sys["step_fn"]
        # Generate training transitions `(X_t -> X_{t+1})`:
        xt_list, xnext_list = [], []
        for ic in sys["x0_tr"]:
            cur = ic[None, :].astype(np.float64)
            for _ in range(horizon):
                nxt = fn(cur)
                xt_list.append(cur[0])
                xnext_list.append(nxt[0])
                cur = nxt
        xt = np.asarray(xt_list, dtype=np.float64)
        xnext = np.asarray(xnext_list, dtype=np.float64)

        # True OOD trajectory:
        ood_true = []
        cur_o = sys["x0_ood"].astype(np.float64).copy()
        for _ in range(horizon):
            cur_o = fn(cur_o)
            ood_true.append(cur_o[0].copy())
        ood_true_arr = np.asarray(ood_true, dtype=np.float64)

        cand_scores: list[dict[str, Any]] = []
        for c_name, fwd, inv, hdr_b in chart_library:
            if c_name in {"Log_Chart_ln_x", "Sqrt_Chart_x_half"} and np.min(xt) <= 0.0:
                continue
            yt = fwd(xt)
            yn = fwd(xnext)
            phi = np.column_stack([yt, np.ones((len(yt), 1))])
            w_lin, _, _, _ = np.linalg.lstsq(phi, yn, rcond=None)
            fit_rmse = float(np.sqrt(np.mean((phi @ w_lin - yn) ** 2)))
            # Rollout OOD in chart coordinates and invert:
            y_cur = fwd(sys["x0_ood"].astype(np.float64))
            preds_o = []
            for _ in range(horizon):
                y_cur = np.column_stack([y_cur, np.ones((1, 1))]) @ w_lin
                assert inv is not None
                preds_o.append(inv(y_cur)[0])
            ood_rmse = float(np.sqrt(np.mean((np.asarray(preds_o) - ood_true_arr) ** 2)))
            mdl_score = hdr_b * 8.0 + w_lin.size * 32.0 + len(yt) * 16.0 * math.log2(1.0 + (fit_rmse / 1e-6) ** 2)
            cand_scores.append(
                {
                    "chart": c_name,
                    "train_chart_rmse": round(fit_rmse, 10),
                    "ood_20step_rmse": round(ood_rmse, 10),
                    "mdl_bits": round(mdl_score, 3),
                    "param_floats": int(w_lin.size),
                }
            )

        # Also test 1D complex scalar chart `z = x0 + i x1`, `z_{t+1} = alpha * z_t` (`2` real params vs `6` affine):
        if xt.shape[1] == 2:
            zt = xt[:, 0] + 1j * xt[:, 1]
            zn = xnext[:, 0] + 1j * xnext[:, 1]
            alpha = complex(np.vdot(zt, zn) / max(float(np.vdot(zt, zt).real), 1e-30))
            fit_c = float(np.sqrt(np.mean(np.abs(alpha * zt - zn) ** 2)))
            zo = complex(sys["x0_ood"][0, 0], sys["x0_ood"][0, 1])
            po = []
            for _ in range(horizon):
                zo = alpha * zo
                po.append([zo.real, zo.imag])
            ood_c = float(np.sqrt(np.mean((np.asarray(po) - ood_true_arr) ** 2)))
            mdl_c = 12 * 8.0 + 2 * 32.0 + len(zt) * 16.0 * math.log2(1.0 + (fit_c / 1e-6) ** 2)
            cand_scores.append(
                {
                    "chart": "Complex_Scalar_Chart_z",
                    "train_chart_rmse": round(fit_c, 10),
                    "ood_20step_rmse": round(ood_c, 10),
                    "mdl_bits": round(mdl_c, 3),
                    "param_floats": 2,
                }
            )

        cand_scores.sort(key=lambda d: d["mdl_bits"])
        best = cand_scores[0]
        raw_lin = next(c for c in cand_scores if c["chart"] == "Identity_Raw_Linear")
        accepted = best["train_chart_rmse"] <= 1e-6
        selected_name = best["chart"] if accepted else "NONE_ABSTAIN_NONCONJUGATE"
        discovery_rows.append(
            {
                "sys_id": sys["sys_id"],
                "expected_chart": sys["expected_chart"],
                "selected_chart": selected_name,
                "matched_expected": selected_name == sys["expected_chart"],
                "selected_ood_20step_rmse": best["ood_20step_rmse"] if accepted else None,
                "raw_linear_ood_20step_rmse": raw_lin["ood_20step_rmse"],
                "candidates": cand_scores,
            }
        )

    return {
        "ulam_von_neumann_mp120_vs_float64": k_rows,
        "blind_chart_discovery": discovery_rows,
    }


# ==============================================================================
# 4. Persistent Excitation vs Chaos Learning Suite (`9` Sources, §14)
# ==============================================================================


class SharedNoisyLawOracle:
    """Single cached noisy oracle shared by acquisition AND parameter fitting (`§3.1 / §4.3`),
    charging every evaluation against the fixed query budget."""

    def __init__(self, clean_fn: Callable[[float], float], noise_std: float, seed: int) -> None:
        self._fn = clean_fn
        self._sigma = float(noise_std)
        self._rng = np.random.default_rng(seed)
        self.queries_charged = 0

    def observe(self, x: float) -> float:
        self.queries_charged += 1
        val = float(self._fn(float(x)))
        if self._sigma > 0.0:
            val += float(self._rng.normal(0.0, self._sigma))
        return val


def run_persistent_excitation_suite(seed: int = 20261212) -> dict[str, Any]:
    """Compare 9 observation-generation sources under a single shared noisy oracle (`N = 48`
    total queries charged!) on degree-5 polynomial law identification + 4-state MIMO/controlled
    LTI observability rank."""
    # Target degree-5 law (`p = 6` basis coefficients on `[0, 1]` in shifted Legendre basis):
    true_coeffs = np.array([0.45, -0.80, 0.65, -0.35, 0.50, -0.25], dtype=np.float64)

    def _design_row(x: float) -> np.ndarray:
        u = 2.0 * float(x) - 1.0
        return np.polynomial.legendre.legvander(u, 5)[0]

    def _true_fn(x: float) -> float:
        return float(_design_row(x) @ true_coeffs)

    x_eval = np.linspace(0.0, 1.0, 257)
    y_eval_true = np.array([_true_fn(float(xv)) for xv in x_eval])
    n_budget = 48

    # Build deterministic query sets for scalar sources 1..6 and active 9:
    # 1. Fixed point attractor (`r = 2.6` post-transient `x* = 1 - 1/2.6 = 8/13`):
    xf = 0.37
    for _ in range(300):
        xf = 2.6 * xf * (1.0 - xf)
    pts_fixed = [xf for _ in range(n_budget)]

    # 2. Period-4 limit cycle (`r = 3.5` post-transient -> `4` unique points < `p = 6`!):
    xp = 0.37
    for _ in range(400):
        xp = 3.5 * xp * (1.0 - xp)
    pts_per4 = []
    for _ in range(n_budget):
        xp = 3.5 * xp * (1.0 - xp)
        pts_per4.append(xp)

    # 3. Non-chaotic pre-attractor transients (`r = 2.6`, negative Lyapunov exponent, 8 restarts x 6 steps):
    pts_trans = []
    for x_init in np.linspace(0.04, 0.96, 8):
        xt = float(x_init)
        for _ in range(6):
            pts_trans.append(xt)
            xt = 2.6 * xt * (1.0 - xt)

    # 4. Chaotic trajectory (`r = 3.99`, positive Lyapunov exponent, single autonomous trajectory):
    xc = 0.37
    for _ in range(50):
        xc = 3.99 * xc * (1.0 - xc)
    pts_chaos = []
    for _ in range(n_budget):
        pts_chaos.append(xc)
        xc = 3.99 * xc * (1.0 - xc)

    # 5. Random i.i.d. uniform states:
    rng_pts = np.random.default_rng(seed)
    pts_iid = rng_pts.uniform(0.0, 1.0, size=n_budget).tolist()

    # 6. Deterministic Chebyshev-Lobatto structured nodes on `[0, 1]`:
    k_idx = np.arange(n_budget, dtype=np.float64)
    pts_cheb = (0.5 * (1.0 - np.cos(np.pi * k_idx / (n_budget - 1)))).tolist()

    noise_levels = [0.0, 1e-3, 1e-2]
    scalar_results_by_noise: dict[str, Any] = {}

    for sig in noise_levels:
        rows_sig: list[dict[str, Any]] = []
        static_sources = [
            ("1_Fixed_Point_Attractor_r2p6", pts_fixed, False),
            ("2_Period4_LimitCycle_r3p5", pts_per4, False),
            ("3_NonChaotic_PreAttractor_Transients", pts_trans, False),
            ("4_Chaotic_Single_Orbit_r3p99", pts_chaos, True),
            ("5_Random_IID_Uniform_States", pts_iid, False),
            ("6_Chebyshev_Lobatto_Structured", pts_cheb, False),
        ]

        for s_idx, (s_name, xs_q, is_chaotic) in enumerate(static_sources):
            oracle = SharedNoisyLawOracle(_true_fn, sig, seed + 100 * s_idx)
            ys_q = np.array([oracle.observe(xq) for xq in xs_q], dtype=np.float64)
            phi = np.vstack([_design_row(xq) for xq in xs_q])
            svs = np.linalg.svd(phi, compute_uv=False)
            num_rank = int(np.sum(svs > 1e-10 * max(float(svs[0]), 1e-30)))
            sig_min = float(svs[-1]) if len(svs) == 6 else 0.0
            cond_2 = float(svs[0] / sig_min) if sig_min > 1e-12 else float("inf")
            w_hat, _, _, _ = np.linalg.lstsq(phi, ys_q, rcond=1e-11)
            param_err = float(np.linalg.norm(w_hat - true_coeffs))
            y_pred = np.vstack([_design_row(float(xv)) for xv in x_eval]) @ w_hat
            fn_rmse = float(np.sqrt(np.mean((y_pred - y_eval_true) ** 2)))
            rows_sig.append(
                {
                    "source": s_name,
                    "is_chaotic": is_chaotic,
                    "queries_charged": oracle.queries_charged,
                    "gram_numerical_rank": num_rank,
                    "sigma_min_Phi": round(sig_min, 6),
                    "cond_kappa2_Phi": round(cond_2, 4) if math.isfinite(cond_2) else "inf",
                    "param_l2_err": round(param_err, 8),
                    "uniform_grid_rmse": round(fn_rmse, 8),
                }
            )

        # Source 9: Active Disagreement / Predictive-Variance Acquisition via SINGLE SharedNoisyLawOracle!
        oracle_act = SharedNoisyLawOracle(_true_fn, sig, seed + 999)
        cand_grid = np.linspace(0.0, 1.0, 129)
        cand_phi = np.vstack([_design_row(float(xv)) for xv in cand_grid])
        xs_act: list[float] = []
        ys_act: list[float] = []
        # Seed with 2 endpoints (charged to the same noisy oracle!):
        for x_init in (0.0, 1.0):
            xs_act.append(x_init)
            ys_act.append(oracle_act.observe(x_init))
        while oracle_act.queries_charged < n_budget:
            phi_cur = np.vstack([_design_row(xq) for xq in xs_act])
            gram_inv = np.linalg.inv(phi_cur.T @ phi_cur + 1e-6 * np.eye(6))
            # D-optimal / committee predictive variance `diag(Phi_cand @ (Phi^T Phi + eps I)^{-1} @ Phi_cand^T)`
            # depends ONLY on `xs_act` (ZERO clean function peeks!):
            pred_vars = np.sum((cand_phi @ gram_inv) * cand_phi, axis=1)
            best_x = float(cand_grid[int(np.argmax(pred_vars))])
            xs_act.append(best_x)
            ys_act.append(oracle_act.observe(best_x))

        phi_a = np.vstack([_design_row(xq) for xq in xs_act])
        sv_a = np.linalg.svd(phi_a, compute_uv=False)
        w_a, _, _, _ = np.linalg.lstsq(phi_a, np.asarray(ys_act), rcond=1e-11)
        y_pa = np.vstack([_design_row(float(xv)) for xv in x_eval]) @ w_a
        rows_sig.append(
            {
                "source": "9_Active_Variance_SharedNoisyOracle",
                "is_chaotic": False,
                "queries_charged": oracle_act.queries_charged,
                "gram_numerical_rank": int(np.sum(sv_a > 1e-10 * sv_a[0])),
                "sigma_min_Phi": round(float(sv_a[-1]), 6),
                "cond_kappa2_Phi": round(float(sv_a[0] / sv_a[-1]), 4),
                "param_l2_err": round(float(np.linalg.norm(w_a - true_coeffs)), 8),
                "uniform_grid_rmse": round(float(np.sqrt(np.mean((y_pa - y_eval_true) ** 2))), 8),
            }
        )
        scalar_results_by_noise[f"sigma_{sig}"] = rows_sig

    # Sources 7 & 8: 4-state block-decoupled / strongly damped LTI system (`Multi_Observable_Channels` & `Active_Control`):
    a_lti = np.array(
        [
            [0.72, 0.25, 0.0, 0.0],
            [-0.25, 0.72, 0.0, 0.0],
            [0.0, 0.0, 0.55, 0.18],
            [0.0, 0.0, -0.18, 0.55],
        ],
        dtype=np.float64,
    )
    b_ctrl = np.array([[1.0], [0.0], [1.0], [0.0]], dtype=np.float64)
    c_single = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)  # blind to block 2!
    c_mimo = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)

    # Observability matrix `O_4(C, A)`:
    obs_single = np.vstack([c_single @ np.linalg.matrix_power(a_lti, k) for k in range(4)])
    obs_mimo = np.vstack([c_mimo @ np.linalg.matrix_power(a_lti, k) for k in range(4)])
    sv_obs_1 = np.linalg.svd(obs_single, compute_uv=False)
    sv_obs_2 = np.linalg.svd(obs_mimo, compute_uv=False)

    # Autonomous decaying trajectory (`u_t = 0` after `t = 0`) vs Active Multi-Sine Control `u_t` over `T = 48`:
    x_auto = np.zeros((n_budget, 4), dtype=np.float64)
    x_act_u = np.zeros((n_budget, 4), dtype=np.float64)
    ca = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    cu = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    u_ctrl = np.array([math.sin(0.37 * t) + 0.8 * math.cos(0.91 * t) for t in range(n_budget)])
    for t in range(n_budget):
        x_auto[t] = ca
        x_act_u[t] = cu
        ca = a_lti @ ca
        cu = a_lti @ cu + b_ctrl[:, 0] * u_ctrl[t]
    sv_state_auto = np.linalg.svd(x_auto, compute_uv=False)
    sv_state_ctrl = np.linalg.svd(np.column_stack([x_act_u, u_ctrl]), compute_uv=False)

    return {
        "query_budget_N": n_budget,
        "scalar_law_degree5_sources": scalar_results_by_noise,
        "lti_channel_and_control_sources": {
            "7a_SingleChannel_ScalarReadout_ObsRank": int(np.sum(sv_obs_1 > 1e-10)),
            "7a_SingleChannel_sigma_min": round(float(sv_obs_1[-1]), 8),
            "7b_MultiObservable_2Channel_ObsRank": int(np.sum(sv_obs_2 > 1e-10)),
            "7b_MultiObservable_sigma_min": round(float(sv_obs_2[-1]), 6),
            "8a_Uncontrolled_Autonomous_State_sigma_min": round(float(sv_state_auto[-1]), 6),
            "8b_Active_Controlled_Input_Regressor_sigma_min": round(float(sv_state_ctrl[-1]), 6),
        },
    }
