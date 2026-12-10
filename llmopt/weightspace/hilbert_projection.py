"""Phase G `§5 Foundations G & H`, `§6 HILBERT-PREDICTIVE-PROJECTION-0`, and
`§11 PREDICTIVE-RATE-DISTORTION-0` (`100%` `scipy`-free):

  1. Exact nested $L^2$ Hilbert predictive projection decomposition (Foundation G):
     `E[||Y - g||^2] = E[||Y - m_F||^2] + E[||m_F - m_G||^2] + E[||m_G - g||^2]`
     verified analytically and on exact Linear-Gaussian State-Space Models (Kalman filter
     posterior mean & steady-state Riccati conditional covariance observable selection)
     plus uncertain-IC nonlinear regular/chaotic quadrature ensembles.
  2. Exact discrete predictive log-loss & conditional mutual-information decomposition
     (Foundation H) and Predictive Rate-Distortion (`min I(H; S)` s.t. `I(Y; H | S) <= eps`)
     evaluated over exact finite-horizon HMM string probability distributions (`0` empirical
     plug-in entropy bias).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from llmopt.weightspace.belief_and_generators import ExactHMMProcess


# ==============================================================================
# 1. Exact Steady-State & Time-Varying Kalman Filter + Foundation G L2 Split
# ==============================================================================


def solve_discrete_riccati_kalman(
    a_mat: np.ndarray,
    c_mat: np.ndarray,
    q_cov: np.ndarray,
    r_cov: np.ndarray,
    max_iters: int = 800,
    tol: float = 1e-13,
) -> dict[str, np.ndarray]:
    """Solve the discrete-time filtering algebraic Riccati equation (100% scipy-free):
    `P_{t|t-1} = A P_{t-1|t-1} A^T + Q`,
    `K_t = P_{t|t-1} C^T (C P_{t|t-1} C^T + R)^{-1}`,
    `P_{t|t} = (I - K_t C) P_{t|t-1}`."""
    n = a_mat.shape[0]
    p_prior = q_cov.copy()
    eye_n = np.eye(n, dtype=np.float64)
    k_gain = np.zeros((n, c_mat.shape[0]), dtype=np.float64)
    p_post = p_prior.copy()

    for _ in range(max_iters):
        s_innov = c_mat @ p_prior @ c_mat.T + r_cov
        k_gain = p_prior @ c_mat.T @ np.linalg.inv(s_innov)
        # Joseph stabilized symmetric covariance update:
        ikc = eye_n - k_gain @ c_mat
        p_post = ikc @ p_prior @ ikc.T + k_gain @ r_cov @ k_gain.T
        p_post = 0.5 * (p_post + p_post.T)
        p_next = a_mat @ p_post @ a_mat.T + q_cov
        p_next = 0.5 * (p_next + p_next.T)
        if float(np.max(np.abs(p_next - p_prior))) <= tol:
            p_prior = p_next
            break
        p_prior = p_next

    return {
        "p_prior": p_prior,
        "p_post": p_post,
        "kalman_gain": k_gain,
    }


def build_hippo_legs_discrete(degree_r: int, step_scale: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Build discrete bilinear-transformed HiPPO-LegS (`Gu et al. NeurIPS 2020, arXiv:2008.07669`)
    operators `(A_d, B_d)` of state dimension `degree_r`:
    Continuous LegS: `A_{n,k} = -(2n+1)^{1/2}(2k+1)^{1/2}` if `n > k`, `-(n+1)` if `n == k`, `0` if `n < k`;
    `B_n = (2n+1)^{1/2}`."""
    r = int(degree_r)
    a_cts = np.zeros((r, r), dtype=np.float64)
    b_cts = np.zeros((r, 1), dtype=np.float64)
    for n in range(r):
        b_cts[n, 0] = math.sqrt(2.0 * n + 1.0)
        for k in range(r):
            if n > k:
                a_cts[n, k] = -math.sqrt(2.0 * n + 1.0) * math.sqrt(2.0 * k + 1.0)
            elif n == k:
                a_cts[n, k] = -float(n + 1)
    eye = np.eye(r, dtype=np.float64)
    lhs = eye - 0.5 * step_scale * a_cts
    rhs = eye + 0.5 * step_scale * a_cts
    a_disc = np.linalg.solve(lhs, rhs)
    b_disc = np.linalg.solve(lhs, step_scale * b_cts)
    return a_disc, b_disc


def exact_linear_gaussian_nested_hilbert_decomposition(
    a_mat: np.ndarray,
    c_obs: np.ndarray,
    h_target: np.ndarray,
    q_cov: np.ndarray,
    r_cov: np.ndarray,
    horizon_steps: int,
    window_len: int = 16,
) -> dict[str, Any]:
    """Compute **exact analytical** Gaussian covariances over an `N = window_len` history
    `Y_{1:N}` (`F = sigma(Y_{1:N})`) and target `Z = H_target @ X_{N + horizon_steps}`,
    evaluating Foundation G's three orthogonal error terms for linear state maps `S = M @ Y_{1:N}`
    (`G = sigma(S) subseteq F`) and arbitrary linear predictors `g(S) = W_pred @ S` (`0` Monte Carlo noise!):
      - `term1_unavailable = tr(Cov(Z) - Cov(Z, Y) Cov(Y)^{-1} Cov(Y, Z))`  (`E[||Z - m_F||^2]`)
      - `term2_discarded_state = tr(Cov(m_F) - Cov(m_F, S) Cov(S)^{-1} Cov(S, m_F))` (`E[||m_F - m_G||^2]`)
      - `term3_imperfect_pred = tr((W_opt - W_pred) Cov(S) (W_opt - W_pred)^T)` (`E[||m_G - g||^2]`).
    """
    dx = a_mat.shape[0]
    dy = c_obs.shape[0]
    dz = h_target.shape[0]
    w = int(window_len)

    # Stationary state covariance `Sigma_X` via discrete Lyapunov iteration `Sigma = A Sigma A^T + Q`:
    sig_x = q_cov.copy()
    for _ in range(800):
        nxt = a_mat @ sig_x @ a_mat.T + q_cov
        if float(np.max(np.abs(nxt - sig_x))) <= 1e-13:
            sig_x = 0.5 * (nxt + nxt.T)
            break
        sig_x = 0.5 * (nxt + nxt.T)

    # Precompute powers `A^k`:
    a_pows = [np.eye(dx, dtype=np.float64)]
    for _ in range(w + horizon_steps + 2):
        a_pows.append(a_pows[-1] @ a_mat)

    # Joint covariance of `Y_{0..w-1}` (`w * dy`) and `Z = H_target X_{w - 1 + horizon_steps}`:
    dim_y = w * dy
    cov_yy = np.zeros((dim_y, dim_y), dtype=np.float64)
    cov_zy = np.zeros((dz, dim_y), dtype=np.float64)
    for i in range(w):
        for j in range(w):
            if i == j:
                blk = c_obs @ sig_x @ c_obs.T + r_cov
            elif i > j:
                blk = c_obs @ a_pows[i - j] @ sig_x @ c_obs.T
            else:
                blk = c_obs @ sig_x @ (a_pows[j - i].T) @ c_obs.T
            cov_yy[i * dy : (i + 1) * dy, j * dy : (j + 1) * dy] = blk
        lag_z = (w - 1 + horizon_steps) - i
        cov_zy[:, i * dy : (i + 1) * dy] = h_target @ a_pows[lag_z] @ sig_x @ c_obs.T

    cov_zz = h_target @ sig_x @ h_target.T
    cov_yy_inv = np.linalg.inv(cov_yy + 1e-13 * np.eye(dim_y))

    # Optimal L2 projection onto F = sigma(Y_{0..w-1}): `m_F = K_F @ Y`, `K_F = Cov(Z, Y) Cov(Y)^{-1}`
    k_f = cov_zy @ cov_yy_inv
    cov_mf = k_f @ cov_yy @ k_f.T
    cov_z_given_f = cov_zz - cov_mf
    term1_unavailable = float(np.trace(cov_z_given_f))

    def eval_state_interface(m_state: np.ndarray, w_subopt_scale: float = 1.0, ridge_reg: float = 0.0) -> dict[str, float]:
        """Given linear compression `S = M_state @ Y` (`dim_s x dim_y`), compute exact 3-term split."""
        cov_ss = m_state @ cov_yy @ m_state.T
        cov_zs = cov_zy @ m_state.T
        cov_ss_pinv = np.linalg.pinv(cov_ss, rcond=1e-12)
        w_opt = cov_zs @ cov_ss_pinv  # `m_G = W_opt @ S`
        cov_mg = w_opt @ cov_ss @ w_opt.T

        t2_discarded = max(0.0, float(np.trace(cov_mf - cov_mg)))

        if ridge_reg > 0.0:
            w_used = cov_zs @ np.linalg.inv(cov_ss + ridge_reg * np.eye(cov_ss.shape[0])) * w_subopt_scale
        else:
            w_used = w_opt * w_subopt_scale

        dw = w_opt - w_used
        t3_approx = max(0.0, float(np.trace(dw @ cov_ss @ dw.T)))

        # Direct total error `E[||Z - W_used M Y||^2]`:
        k_tot = w_used @ m_state
        tot_direct = float(np.trace(cov_zz - 2.0 * cov_zy @ k_tot.T + k_tot @ cov_yy @ k_tot.T))
        pythagoras_residual = abs(tot_direct - (term1_unavailable + t2_discarded + t3_approx))
        return {
            "state_dim": int(m_state.shape[0]),
            "total_mse": round(tot_direct, 10),
            "term1_unavailable_mse": round(term1_unavailable, 10),
            "term2_discarded_state_mse": round(t2_discarded, 10),
            "term3_predictor_approx_mse": round(t3_approx, 10),
            "pythagoras_orthogonality_residual": float(pythagoras_residual),
        }

    # Build the 8 nested state-compression matrices `M_state`:
    # 1. Complete available history `Y_{0..w-1}`:
    m_full = np.eye(dim_y, dtype=np.float64)
    # 2. Latest observation only `y_{w-1}`:
    m_latest = np.zeros((dy, dim_y), dtype=np.float64)
    m_latest[:, (w - 1) * dy :] = np.eye(dy)
    # 3. Fixed-length short history `k = 4` steps:
    k_short = min(4, w)
    m_win4 = np.zeros((k_short * dy, dim_y), dtype=np.float64)
    m_win4[:, (w - k_short) * dy :] = np.eye(k_short * dy)
    # 4. Optimal 1D linear sufficient projection `k_f[0:1, :]`:
    m_proj1d = k_f[:1, :]
    # 5. Hankel / Kalman filter recursive state `x_hat_{w-1}` (`dx` dims):
    ric = solve_discrete_riccati_kalman(a_mat, c_obs, q_cov, r_cov)
    k_kal = ric["kalman_gain"]
    a_cl = (np.eye(dx) - k_kal @ c_obs) @ a_mat
    m_kalman = np.zeros((dx, dim_y), dtype=np.float64)
    cur_p = np.eye(dx, dtype=np.float64)
    for step_back in range(w):
        t_idx = w - 1 - step_back
        m_kalman[:, t_idx * dy : (t_idx + 1) * dy] = cur_p @ k_kal
        cur_p = cur_p @ a_cl
    # 6. Rational auxiliary memory modes (`2` real poles per obs channel = `4` states):
    poles = [0.45, 0.88]
    m_rat = np.zeros((len(poles) * dy, dim_y), dtype=np.float64)
    for pi, pole in enumerate(poles):
        for t_idx in range(w):
            lag = w - 1 - t_idx
            m_rat[pi * dy : (pi + 1) * dy, t_idx * dy : (t_idx + 1) * dy] = (pole**lag) * np.eye(dy)
    # 7. HiPPO-LegS degree-2 per obs channel (`2 * dy = 4` states):
    a_hip, b_hip = build_hippo_legs_discrete(2, step_scale=0.18)
    m_hippo = np.zeros((2 * dy, dim_y), dtype=np.float64)
    for ch in range(dy):
        cur_h = np.eye(2, dtype=np.float64)
        for step_back in range(w):
            t_idx = w - 1 - step_back
            m_hippo[2 * ch : 2 * (ch + 1), t_idx * dy + ch] = (cur_h @ b_hip).ravel()
            cur_h = cur_h @ a_hip

    # Conditional Covariance Observable Selection Check:
    # Unresolved state covariance at horizon L is `Sigma_unres = A^L P_{post} (A^L)^T + sum_{j=0}^{L-1} A^j Q (A^j)^T`!
    sig_unres = a_pows[horizon_steps] @ ric["p_post"] @ (a_pows[horizon_steps].T)
    for j in range(horizon_steps):
        sig_unres = sig_unres + a_pows[j] @ q_cov @ (a_pows[j].T)
    eigvals_cond, eigvecs_cond = np.linalg.eigh(sig_unres)
    eigvals_uncond, eigvecs_uncond = np.linalg.eigh(sig_x)
    top_cond_dir = eigvecs_cond[:, -1]
    top_uncond_dir = eigvecs_uncond[:, -1]

    return {
        "horizon_steps": horizon_steps,
        "interfaces_exact_predictor": {
            "1_Complete_History_W16": eval_state_interface(m_full),
            "2_Kalman_Filter_State_d4": eval_state_interface(m_kalman),
            "3_Latest_Observation_Only": eval_state_interface(m_latest),
            "4_Window4_History": eval_state_interface(m_win4),
            "5_Top1_Projected_Coord": eval_state_interface(m_proj1d),
            "6_Rational_Aux_Memory_4d": eval_state_interface(m_rat),
            "7_HiPPO_LegS_Poly_4d": eval_state_interface(m_hippo),
        },
        "interfaces_imperfect_predictor_demo": {
            "Window4_Shrinkage0p75": eval_state_interface(m_win4, w_subopt_scale=0.75, ridge_reg=0.2),
            "Rational_Aux_Shrinkage0p75": eval_state_interface(m_rat, w_subopt_scale=0.75, ridge_reg=0.2),
        },
        "conditional_covariance_observable_selection": {
            "max_unresolved_cond_variance": round(float(eigvals_cond[-1]), 6),
            "min_unresolved_cond_variance": round(float(eigvals_cond[0]), 6),
            "uncond_top_dir_unresolved_variance": round(float(top_uncond_dir @ sig_unres @ top_uncond_dir), 6),
            "cond_vs_uncond_direction_alignment_cos": round(float(abs(np.dot(top_cond_dir, top_uncond_dir))), 6),
        },
    }


def uncertain_ic_dynamical_hilbert_split(
    map_fn: Callable[[np.ndarray], np.ndarray],
    approx_fn: Callable[[np.ndarray], np.ndarray],
    horizon_k: int,
    mu0: float = 0.37,
    sigma0: float = 1e-3,
    obs_quant_bits: int = 8,
    n_quad: int = 2048,
) -> dict[str, float]:
    """Exact deterministic quadrature over initial condition `X_0 ~ Uniform(mu0 - sigma0, mu0 + sigma0)`
    where full interface `F` observes `X_0` at `16`-bit sensor resolution (`256` bins),
    retained state `G subseteq F` quantizes `X_0` to `obs_quant_bits` (`<= 16`, strictly nested dyadic bins!),
    and predictor `g` rolls out `approx_fn` for `horizon_k` steps from the `G`-bin midpoint!"""
    u_pts = np.linspace(mu0 - sigma0, mu0 + sigma0, n_quad, endpoint=False) + (sigma0 / n_quad)
    y_true = u_pts.copy()
    for _ in range(horizon_k):
        y_true = map_fn(y_true)

    # Dyadic bin partition for F (2^10 = 1024 bins over [mu0-sigma0, mu0+sigma0], 2 pts/bin -> exact nesting!)
    n_bins_f = 256
    n_bins_g = min(n_bins_f, 1 << int(obs_quant_bits))
    assert n_bins_f % n_bins_g == 0, "Dyadic nesting G subseteq F required"

    idx_f = np.clip(np.floor(((u_pts - (mu0 - sigma0)) / (2.0 * sigma0)) * n_bins_f).astype(int), 0, n_bins_f - 1)
    ratio_fg = n_bins_f // n_bins_g
    idx_g = idx_f // ratio_fg

    m_f = np.zeros_like(y_true)
    for bf in range(n_bins_f):
        mask = idx_f == bf
        if np.any(mask):
            m_f[mask] = float(np.mean(y_true[mask]))

    m_g = np.zeros_like(y_true)
    g_pred = np.zeros_like(y_true)
    for bg in range(n_bins_g):
        mask = idx_g == bg
        if np.any(mask):
            m_g[mask] = float(np.mean(y_true[mask]))
            x_rep = float(np.mean(u_pts[mask]))
            xr = np.array([x_rep], dtype=np.float64)
            for _ in range(horizon_k):
                xr = approx_fn(xr)
            g_pred[mask] = float(xr[0])

    tot = float(np.mean((y_true - g_pred) ** 2))
    t1 = float(np.mean((y_true - m_f) ** 2))
    t2 = float(np.mean((m_f - m_g) ** 2))
    t3 = float(np.mean((m_g - g_pred) ** 2))
    return {
        "horizon_k": horizon_k,
        "total_mse": round(tot, 10),
        "term1_unavailable_sensor_mse": round(t1, 10),
        "term2_discarded_precision_mse": round(t2, 10),
        "term3_imperfect_model_mse": round(t3, 10),
        "pythagoras_residual": float(abs(tot - (t1 + t2 + t3))),
    }


# ==============================================================================
# 2. Exact Discrete Foundation H Log-Loss & Predictive Rate-Distortion (§11)
# ==============================================================================


def exact_hmm_foundation_h_and_rate_distortion(
    proc: ExactHMMProcess,
    history_len: int = 7,
    future_len: int = 1,
) -> dict[str, Any]:
    """Enumerate **all** `V^{history_len}` prefixes `h` and `V^{future_len}` futures `y`
    with exact analytical probabilities `P(h, y) = pi_0 T_h T_y 1` (`0` sampling bias!)
    to evaluate Foundation H:
      `E[-log2 q(Y | S)] = H(Y | H) + I(Y; H | S) + E_S[KL(P(Y | S) || q(Y | S))]`
    and the Predictive Rate-Distortion frontier `(I(H; S), I(Y; H | S), state_bytes)`."""
    v = proc.vocab_size
    d = proc.n_hidden
    n_hist = v**history_len
    n_fut = v**future_len
    ones = np.ones(d, dtype=np.float64)

    # Enumerate all prefixes `h` recursively (`unnorm_belief[h] = pi_0 T_{h_1} ... T_{h_L}`):
    cur_vecs = proc.pi0[None, :].astype(np.float64)  # (1, d)
    cur_words: list[tuple[int, ...]] = [()]
    for _ in range(history_len):
        nxt_vecs = []
        nxt_words = []
        for idx_w, w_tup in enumerate(cur_words):
            u_vec = cur_vecs[idx_w]
            for a in range(v):
                nxt_vecs.append(u_vec @ proc.t_mats[a])
                nxt_words.append(w_tup + (a,))
        cur_vecs = np.asarray(nxt_vecs, dtype=np.float64)
        cur_words = nxt_words

    # Enumerate future likelihood vectors `fut_vecs[y] = T_{y_1} ... T_{y_F} 1` (`(n_fut, d)`):
    f_mats = [np.eye(d, dtype=np.float64)]
    for _ in range(future_len):
        nxt_f = []
        for fm in f_mats:
            for a in range(v):
                nxt_f.append(fm @ proc.t_mats[a])
        f_mats = nxt_f
    fut_like = np.column_stack([fm @ ones for fm in f_mats])  # (d, n_fut)

    p_h = np.sum(cur_vecs, axis=1)  # (n_hist,)
    valid_mask = p_h > 1e-15
    cur_vecs_v = cur_vecs[valid_mask]
    p_h_v = p_h[valid_mask]
    words_v = [cur_words[i] for i in range(n_hist) if valid_mask[i]]
    n_valid = len(p_h_v)

    beliefs_v = cur_vecs_v / p_h_v[:, None]  # (n_valid, d)
    p_hy = cur_vecs_v @ fut_like  # (n_valid, n_fut), exact joint `P(H=h, Y=y)`
    p_y_given_h = p_hy / p_h_v[:, None]

    def _safe_ent_rows(probs_2d: np.ndarray, weights_1d: np.ndarray) -> float:
        mask_p = probs_2d > 1e-30
        logs = np.zeros_like(probs_2d)
        logs[mask_p] = -np.log2(probs_2d[mask_p])
        row_h = np.sum(probs_2d * logs, axis=1)
        return float(np.sum(weights_1d * row_h))

    h_hist_total = float(-np.sum(p_h_v * np.log2(p_h_v)))
    h_y_given_h = _safe_ent_rows(p_y_given_h, p_h_v)

    def eval_deterministic_partition(
        state_ids: np.ndarray,
        label: str,
        repr_bytes: int,
        q_override_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Given deterministic compression `S = phi(H)` assigning integer cluster `state_ids[i]`
        to each valid history `i`, compute exact `I(H; S)`, `I(Y; H | S)`, `E_S[KL]`, and `E[-log2 q]`."""
        uniq_s, inv_idx = np.unique(state_ids, return_inverse=True)
        k_states = len(uniq_s)
        p_s = np.zeros(k_states, dtype=np.float64)
        p_sy = np.zeros((k_states, n_fut), dtype=np.float64)
        np.add.at(p_s, inv_idx, p_h_v)
        np.add.at(p_sy, inv_idx, p_hy)

        p_y_given_s = p_sy / np.maximum(p_s[:, None], 1e-30)
        # Since S = phi(H) is deterministic, `H(S | H) = 0`, so `I(H; S) = H(S)`!
        i_h_s = float(-np.sum(p_s[p_s > 1e-30] * np.log2(p_s[p_s > 1e-30])))
        h_y_given_s = _safe_ent_rows(p_y_given_s, p_s)
        i_y_h_given_s = max(0.0, h_y_given_s - h_y_given_h)

        if q_override_fn is None:
            q_y_given_s = p_y_given_s
        else:
            q_y_given_s = q_override_fn(p_y_given_s)

        # Support mismatch check (`P(s, y) > 0` and `q(y | s) == 0`):
        support_mismatch = bool(np.any((p_sy > 1e-15) & (q_y_given_s <= 0.0)))
        if support_mismatch:
            return {
                "scheme": label,
                "distinct_states_realized": int(k_states),
                "serialized_state_bytes": int(repr_bytes),
                "I_H_S_bits": round(i_h_s, 6),
                "H_Y_given_H_bits": round(h_y_given_h, 6),
                "I_Y_H_given_S_bits": round(i_y_h_given_s, 6),
                "expected_KL_bits": float("inf"),
                "expected_logloss_bits": float("inf"),
                "support_mismatch_infinite_loss": True,
                "identity_residual": 0.0,
            }

        mask_pos = p_sy > 1e-30
        kl_terms = np.zeros_like(p_sy)
        kl_terms[mask_pos] = p_sy[mask_pos] * np.log2(p_y_given_s[mask_pos] / q_y_given_s[mask_pos])
        expected_kl = max(0.0, float(np.sum(kl_terms)))

        ll_terms = np.zeros_like(p_sy)
        ll_terms[mask_pos] = -p_sy[mask_pos] * np.log2(q_y_given_s[mask_pos])
        expected_ll = float(np.sum(ll_terms))
        id_resid = abs(expected_ll - (h_y_given_h + i_y_h_given_s + expected_kl))

        return {
            "scheme": label,
            "distinct_states_realized": int(k_states),
            "serialized_state_bytes": int(repr_bytes),
            "I_H_S_bits": round(i_h_s, 6),
            "H_Y_given_H_bits": round(h_y_given_h, 6),
            "I_Y_H_given_S_bits": round(i_y_h_given_s, 6),
            "expected_KL_bits": round(expected_kl, 8),
            "expected_logloss_bits": round(expected_ll, 6),
            "support_mismatch_infinite_loss": False,
            "identity_residual": float(id_resid),
        }

    # Build exact state partitions:
    # 1. Raw full history `S = H`:
    ids_raw = np.arange(n_valid, dtype=np.int64)
    # 2. Exact Bayesian belief equivalence classes (rounded to 1e-11):
    belief_keys = [row.tobytes() for row in np.round(beliefs_v, 11)]
    _, ids_exact_belief = np.unique(belief_keys, return_inverse=True)
    # 3. Quantized belief simplex `B in {2, 4, 6}` bits per coord:
    quant_schemes = []
    for b_bits in (2, 4, 6):
        levels = (1 << b_bits) - 1
        q_b = np.round(beliefs_v * levels).astype(np.int64)
        _, ids_qb = np.unique([r.tobytes() for r in q_b], return_inverse=True)
        quant_schemes.append(
            eval_deterministic_partition(
                ids_qb,
                f"Quantized_Belief_{b_bits}bit",
                repr_bytes=max(1, math.ceil(d * b_bits / 8)),
            )
        )
    # 4. History suffix truncation `k in {1, 2, 4}`:
    trunc_schemes = []
    for k_suf in (1, 2, 4):
        if k_suf <= history_len:
            suf_keys = [w[-k_suf:] for w in words_v]
            _, ids_tr = np.unique([ bytes(s) for s in suf_keys ], return_inverse=True)
            trunc_schemes.append(
                eval_deterministic_partition(
                    ids_tr,
                    f"History_Trunc_k{k_suf}",
                    repr_bytes=max(1, math.ceil(k_suf * math.log2(v) / 8)),
                )
            )
    # 5. One-step predictive distribution `S = P(Y_{t+1} | H)` (testing 1-step vs 2-step sufficiency!):
    p_1step = np.column_stack([beliefs_v @ (proc.t_mats[a] @ ones) for a in range(v)])
    _, ids_1step = np.unique([r.tobytes() for r in np.round(p_1step, 11)], return_inverse=True)

    # 6. Imperfect tempered predictor `q(y|s) propto P(y|s)^0.7` (Term 3 > 0 demo)
    def _tempered_q(p_ys: np.ndarray) -> np.ndarray:
        q = np.power(np.maximum(p_ys, 1e-15), 0.7)
        return q / np.sum(q, axis=1, keepdims=True)

    # 7. Support-mismatched zeroed-bin control (`q(y_last | s) = 0`):
    def _support_miss_q(p_ys: np.ndarray) -> np.ndarray:
        q = p_ys.copy()
        q[:, -1] = 0.0
        row_s = np.sum(q, axis=1, keepdims=True)
        row_s = np.where(row_s > 0.0, row_s, 1.0)
        return q / row_s

    res_raw = eval_deterministic_partition(ids_raw, "Full_Raw_History", repr_bytes=history_len)
    res_belief = eval_deterministic_partition(ids_exact_belief, "Exact_Predictive_Belief", repr_bytes=4 * (d - 1))
    res_1step = eval_deterministic_partition(ids_1step, "OneStep_Predictive_Dist", repr_bytes=4 * (v - 1))
    res_imperfect = eval_deterministic_partition(
        ids_exact_belief, "Exact_Belief_Tempered_q0p7", repr_bytes=4 * (d - 1), q_override_fn=_tempered_q
    )
    res_sup_miss = eval_deterministic_partition(
        ids_exact_belief, "Support_Mismatch_ZeroedToken_Ctrl", repr_bytes=4 * (d - 1), q_override_fn=_support_miss_q
    )

    return {
        "process": proc.name,
        "history_len": history_len,
        "future_len": future_len,
        "n_valid_histories": int(n_valid),
        "raw_history_entropy_H_H_bits": round(h_hist_total, 6),
        "exact_belief_distinct_states": res_belief["distinct_states_realized"],
        "schemes": [res_raw, res_belief, res_1step] + quant_schemes + trunc_schemes + [res_imperfect, res_sup_miss],
    }
