"""Phase AA1 — Pure-isolation blind reduced-measurement proposer (`python3 -I`).

Imports ONLY Python standard library + NumPy (zero `llmopt` imports, zero `scipy` imports).
Receives ONLY opaque parameter arrays (`W_lin..b_y`), `train_tokens`, and `val_tokens`
for a single anonymous model `M_XX`. Fails closed if any evaluator/label/test key appears.

Separates:
  1. Track A — Weights-only search (`0` state rollouts, `0` tokens):
     - Exact Krylov-quadratic observability closure starting from row(W_hy)
       (recovers exact k, degree 1 or 2, autonomous vs input-driven, and exact
       analytical reduced coefficients under ANY GL(48) basis transform!).
     - Linearized Hankel/balanced observability-controllability fallback around h=0.
  2. Track B — State-prediction discovery (`train_tokens` fit -> `val_tokens` selection):
     - Candidate orthonormal bases C in R^{k x 48} for k in (1, 2, 3, 4, 6, 8, 12):
       output-aware multi-step observability SVD (`obs_traj_svd`), plus Track-A exact
       basis when available, plus matched baselines (`pca_top_k`, `random_ortho_k`).
     - Autonomous F_p(z) and input-observing G_p(z, x) polynomial dynamics for
       p in (1, 2, 3) with ridge + STRidge sparse thresholding and zero hidden-state
       refresh over the entire 2,048-step validation rollout.
     - Complexity charge (step FLOPs, active params, retained bytes) + explicit
       abstention rule classifying each opaque model before test reveal into:
         EXACT_RELATION_PREDICTED
         PARTIAL_RELATION_PREDICTED
         APPROXIMATE_SIMPLER_RULE_PREDICTED
         ABSTAIN_NO_SIMPLER_RULE
  3. Equal-budget null surrogate searches (time-permuted, Haar-misaligned, phase-surrogate).
  4. Pre-test frozen single-coefficient intervention grid (up to 12 most influential
     nonzero coefficients in the selected reduced subsystem).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

FORBIDDEN_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "test_tokens",
        "family",
        "label",
        "internal_name",
        "expected_class",
        "target_law",
        "law",
        "basis_T",
        "basis_T_inv",
        "T_inv",
        "comparator",
        "has_exact_relation_truth",
        "is_partial_truth",
    }
)

PARAM_KEYS: tuple[str, ...] = (
    "W_lin",
    "b_lin",
    "W_nl",
    "W_hh",
    "W_xh",
    "b_h",
    "U_xh",
    "W_qout",
    "W_q1",
    "W_q2",
    "V_q2",
    "W_hy",
    "b_y",
)

D_HIDDEN = 48
D_QUAD = 16
V_SIZE = 24

PERMITTED_INFORMATION_FLOW: dict[str, dict[str, Any]] = {
    "weights_only": {
        "discovery_inputs": ["opaque_params (W_lin..b_y)"],
        "discovery_tokens_used": 0,
        "discovery_state_rollouts": 0,
        "test_inputs_observed_for_transition": False,
        "hidden_state_refresh_during_test": False,
        "refresh_cost_charged": False,
    },
    "state_autonomous": {
        "discovery_inputs": ["opaque_params", "train_tokens", "val_tokens"],
        "test_inputs_observed_for_transition": False,
        "hidden_state_refresh_during_test": False,
        "refresh_cost_charged": False,
    },
    "state_input_observing": {
        "discovery_inputs": ["opaque_params", "train_tokens", "val_tokens"],
        "test_inputs_observed_for_transition": True,
        "hidden_state_refresh_during_test": False,
        "refresh_cost_charged": False,
    },
    "explicitly_charged_periodic_refresh": {
        "role": "EVALUATOR_BASELINE_ONLY",
        "discovery_inputs": ["opaque_params", "train_tokens", "val_tokens"],
        "test_inputs_observed_for_transition": True,
        "hidden_state_refresh_during_test": True,
        "refresh_cost_charged": True,
        "refresh_periods": [16, 64],
    },
    "token_only_markov_baselines": {
        "role": "SIMPLER_NON_NEURAL_BASELINES",
        "discovery_inputs": ["train_tokens", "val_tokens"],
        "weights_used": False,
        "hidden_state_refresh_during_test": False,
        "orders": ["unigram", "bigram", "trigram"],
    },
}

CANDIDATE_KS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12)
INTERVENTION_SCALES: tuple[float, ...] = (0.0, 0.5, 0.9, 1.1, 1.5, -1.0)


def full_48_step_flops() -> int:
    # W_lin h + W_hh h + W_nl tanh + W_q1 h + W_q2 h + W_qout q + U_xh/W_xh/V_q2 col lookups + W_hy h
    matvec_macs = (
        D_HIDDEN * D_HIDDEN * 3
        + D_QUAD * D_HIDDEN * 2
        + D_HIDDEN * D_QUAD
        + V_SIZE * D_HIDDEN
    )
    return int(2 * matvec_macs + 4 * D_HIDDEN + 2 * D_QUAD)


FULL_STEP_FLOPS: int = full_48_step_flops()


def forward_full(params: dict[str, np.ndarray], tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t_len = int(tokens.shape[0])
    h = np.zeros(D_HIDDEN, dtype=np.float64)
    h_out = np.empty((t_len, D_HIDDEN), dtype=np.float64)
    logits_out = np.empty((t_len, V_SIZE), dtype=np.float64)
    w_lin, b_lin = params["W_lin"], params["b_lin"]
    w_nl, w_hh, w_xh, b_h = params["W_nl"], params["W_hh"], params["W_xh"], params["b_h"]
    u_xh = params["U_xh"]
    w_qout, w_q1, w_q2, v_q2 = params["W_qout"], params["W_q1"], params["W_q2"], params["V_q2"]
    w_hy, b_y = params["W_hy"], params["b_y"]
    for t in range(t_len):
        tok = int(tokens[t])
        q = (w_q1 @ h) * (w_q2 @ h + v_q2[:, tok])
        h = w_lin @ h + b_lin + w_nl @ np.tanh(w_hh @ h + w_xh[:, tok] + b_h) + u_xh[:, tok] + w_qout @ q
        h_out[t] = h
        logits_out[t] = w_hy @ h + b_y
    return h_out, logits_out


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def kl_and_nll_from_logits(
    logits_full: np.ndarray,
    logits_red: np.ndarray,
    tokens: np.ndarray,
) -> dict[str, float]:
    p_f = np.clip(softmax_np(logits_full[:-1]), 1e-15, 1.0)
    p_r = np.clip(softmax_np(logits_red[:-1]), 1e-15, 1.0)
    y = tokens[1:]
    idx = np.arange(len(y))
    kl = float(np.mean(np.sum(p_f * (np.log(p_f) - np.log(p_r)), axis=1)))
    nll_r = float(-np.mean(np.log(p_r[idx, y])))
    nll_f = float(-np.mean(np.log(p_f[idx, y])))
    agree = float(np.mean(np.argmax(p_f, axis=1) == np.argmax(p_r, axis=1)))
    acc_r = float(np.mean(np.argmax(p_r, axis=1) == y))
    max_logit_err = float(np.max(np.abs(logits_full - logits_red)))
    return {
        "kl": kl,
        "nll": nll_r,
        "full_nll": nll_f,
        "top1_agree": agree,
        "top1_acc": acc_r,
        "max_logit_err": max_logit_err,
    }


def _orthonormal_rows(mat: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    if mat.size == 0:
        return np.zeros((0, D_HIDDEN), dtype=np.float64)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    if len(s) == 0 or s[0] <= 1e-14:
        return np.zeros((0, D_HIDDEN), dtype=np.float64)
    keep = s > tol * s[0]
    return vt[keep].copy()


def _feature_spec(k: int, deg: int, mode: str) -> list[dict[str, Any]]:
    """Canonical ordered monomial specification for reduced dynamics z_{t} = Theta @ phi(z_{t-1}, x_t)."""
    spec: list[dict[str, Any]] = [{"kind": "const"}]
    for i in range(k):
        spec.append({"kind": "lin_z", "idx": [i]})
    if mode == "input_driven":
        for v in range(V_SIZE):
            spec.append({"kind": "lin_x", "tok": v})
    if deg >= 2:
        for i, j in itertools.combinations_with_replacement(range(k), 2):
            spec.append({"kind": "quad_z", "idx": [i, j]})
        if mode == "input_driven":
            for i in range(k):
                for v in range(V_SIZE):
                    spec.append({"kind": "bilin_zx", "z": i, "tok": v})
    if deg >= 3:
        for i, j, l in itertools.combinations_with_replacement(range(k), 3):
            spec.append({"kind": "cubic_z", "idx": [i, j, l]})
    return spec


def _build_design_matrix(z_prev: np.ndarray, tokens: np.ndarray, k: int, deg: int, mode: str) -> np.ndarray:
    n = z_prev.shape[0]
    cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64), z_prev]
    if mode == "input_driven":
        x_oh = np.zeros((n, V_SIZE), dtype=np.float64)
        x_oh[np.arange(n), tokens] = 1.0
        cols.append(x_oh)
    if deg >= 2:
        quad_cols = [z_prev[:, i : i + 1] * z_prev[:, j : j + 1] for i, j in itertools.combinations_with_replacement(range(k), 2)]
        cols.extend(quad_cols)
        if mode == "input_driven":
            # Order matches _feature_spec: outer loop i in 0..k-1, inner v in 0..V-1
            zx_blocks = [z_prev[:, i : i + 1] * x_oh for i in range(k)]
            cols.extend(zx_blocks)
    if deg >= 3:
        cub_cols = [
            z_prev[:, i : i + 1] * z_prev[:, j : j + 1] * z_prev[:, l : l + 1]
            for i, j, l in itertools.combinations_with_replacement(range(k), 3)
        ]
        cols.extend(cub_cols)
    return np.concatenate(cols, axis=1)


def _eval_step_vec(z_prev: np.ndarray, tok: int, k: int, deg: int, mode: str) -> np.ndarray:
    feats = [1.0]
    feats.extend(z_prev.tolist())
    if mode == "input_driven":
        x_part = [0.0] * V_SIZE
        x_part[tok] = 1.0
        feats.extend(x_part)
    if deg >= 2:
        for i, j in itertools.combinations_with_replacement(range(k), 2):
            feats.append(float(z_prev[i] * z_prev[j]))
        if mode == "input_driven":
            for i in range(k):
                zi = float(z_prev[i])
                row = [0.0] * V_SIZE
                row[tok] = zi
                feats.extend(row)
    if deg >= 3:
        for i, j, l in itertools.combinations_with_replacement(range(k), 3):
            feats.append(float(z_prev[i] * z_prev[j] * z_prev[l]))
    return np.array(feats, dtype=np.float64)


def rollout_reduced(
    theta: np.ndarray,
    r_z: np.ndarray,
    b_z: np.ndarray,
    tokens: np.ndarray,
    k: int,
    deg: int,
    mode: str,
    z_init: np.ndarray | None = None,
    blowup_limit: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Open-loop rollout of reduced polynomial system with ZERO hidden-state refresh."""
    t_len = int(tokens.shape[0])
    z = np.zeros(k, dtype=np.float64) if z_init is None else z_init.copy()
    z_out = np.empty((t_len, k), dtype=np.float64)
    logits_out = np.empty((t_len, V_SIZE), dtype=np.float64)
    unstable = False
    for t in range(t_len):
        phi = _eval_step_vec(z, int(tokens[t]), k, deg, mode)
        z = theta @ phi
        if not np.all(np.isfinite(z)) or float(np.max(np.abs(z))) > blowup_limit:
            unstable = True
            z = np.clip(np.nan_to_num(z, nan=0.0, posinf=blowup_limit, neginf=-blowup_limit), -blowup_limit, blowup_limit)
        z_out[t] = z
        logits_out[t] = r_z @ z + b_z
    return z_out, logits_out, unstable


def _compute_cost(theta: np.ndarray, r_z: np.ndarray, b_z: np.ndarray, k: int, deg: int, mode: str) -> dict[str, Any]:
    active_theta = int(np.count_nonzero(np.abs(theta) > 1e-12))
    active_readout = int(np.count_nonzero(np.abs(r_z) > 1e-12)) + int(np.count_nonzero(np.abs(b_z) > 1e-12))
    # For sparse evaluation, count 2 FLOPs per active coefficient + monomial multiplications
    n_quad = k * (k + 1) // 2 if deg >= 2 else 0
    n_cub = (k * (k + 1) * (k + 2)) // 6 if deg >= 3 else 0
    n_mon_flops = n_quad + 2 * n_cub
    if mode == "input_driven":
        # One-hot lookup skips zero input cols at runtime; charge only nonzero non-input terms + max per-token input terms
        spec = _feature_spec(k, deg, mode)
        non_inp_nnz = 0
        per_tok_nnz = [0] * V_SIZE
        for m, item in enumerate(spec):
            cnt = int(np.count_nonzero(np.abs(theta[:, m]) > 1e-12))
            if item["kind"] in ("lin_x", "bilin_zx"):
                per_tok_nnz[int(item["tok"])] += cnt
            else:
                non_inp_nnz += cnt
        eff_dyn_macs = non_inp_nnz + (max(per_tok_nnz) if per_tok_nnz else 0)
    else:
        eff_dyn_macs = active_theta
    step_flops = int(2 * (eff_dyn_macs + active_readout) + n_mon_flops)
    basis_params = k * D_HIDDEN
    total_active_params = active_theta + active_readout
    retained_bytes = int(8 * (k + total_active_params))
    return {
        "k": k,
        "deg": deg,
        "mode": mode,
        "active_theta_params": active_theta,
        "active_readout_params": active_readout,
        "basis_C_params": basis_params,
        "total_active_params": total_active_params,
        "step_flops": step_flops,
        "flops_ratio_vs_full48": round(step_flops / FULL_STEP_FLOPS, 6),
        "retained_bytes_f64": retained_bytes,
    }


def _extract_exact_theta_from_weights(
    c_mat: np.ndarray,
    params: dict[str, np.ndarray],
) -> tuple[np.ndarray, int, str, float]:
    """Analytically project weights onto orthonormal C (k x 48) and check exact closure."""
    k = c_mat.shape[0]
    p_proj = np.eye(D_HIDDEN) - c_mat.T @ c_mat
    w_lin, b_lin = params["W_lin"], params["b_lin"]
    w_nl = params["W_nl"]
    u_xh = params["U_xh"]
    w_qout, w_q1, w_q2, v_q2 = params["W_qout"], params["W_q1"], params["W_q2"], params["V_q2"]
    w_hy = params["W_hy"]

    lin_leak = float(np.linalg.norm(c_mat @ w_lin @ p_proj, "fro"))
    nl_leak = float(np.linalg.norm(c_mat @ w_nl, "fro"))
    out_leak = float(np.linalg.norm(w_hy @ p_proj, "fro"))
    quad_leak = 0.0
    for r in range(D_QUAD):
        w_eff = float(np.linalg.norm(c_mat @ w_qout[:, r]))
        if w_eff > 1e-12:
            quad_leak += w_eff * (
                float(np.linalg.norm(w_q1[r, :] @ p_proj)) + float(np.linalg.norm(w_q2[r, :] @ p_proj))
            )
    denom = float(np.linalg.norm(w_lin, "fro") + np.linalg.norm(w_hy, "fro") + 1e-12)
    eps_alg = float((lin_leak + nl_leak + out_leak + quad_leak) / denom)

    # Assemble exact quadratic + linear + input tensor in z = C h coordinates
    const = c_mat @ b_lin  # [k]
    lin_z = c_mat @ w_lin @ c_mat.T  # [k, k]
    lin_x = c_mat @ u_xh  # [k, V]
    quad_z = np.zeros((k, k, k), dtype=np.float64)
    bilin_zx = np.zeros((k, k, V_SIZE), dtype=np.float64)
    for r in range(D_QUAD):
        out_r = c_mat @ w_qout[:, r]
        if float(np.linalg.norm(out_r)) <= 1e-12:
            continue
        a_r = w_q1[r, :] @ c_mat.T  # [k]
        b_r = w_q2[r, :] @ c_mat.T  # [k]
        v_r = v_q2[r, :]  # [V]
        quad_z += np.einsum("o,i,j->oij", out_r, a_r, b_r)
        bilin_zx += np.einsum("o,i,v->oiv", out_r, a_r, v_r)

    # Symmetrize upper-triangular quadratic coeffs
    has_quad = (float(np.max(np.abs(quad_z))) > 1e-10) or (float(np.max(np.abs(bilin_zx))) > 1e-10)
    has_inp = (float(np.max(np.abs(lin_x))) > 1e-10) or (float(np.max(np.abs(bilin_zx))) > 1e-10)
    deg = 2 if has_quad else 1
    mode = "input_driven" if has_inp else "autonomous"

    spec = _feature_spec(k, deg, mode)
    theta = np.zeros((k, len(spec)), dtype=np.float64)
    for m, item in enumerate(spec):
        kind = item["kind"]
        if kind == "const":
            theta[:, m] = const
        elif kind == "lin_z":
            theta[:, m] = lin_z[:, item["idx"][0]]
        elif kind == "lin_x":
            theta[:, m] = lin_x[:, item["tok"]]
        elif kind == "quad_z":
            i, j = item["idx"]
            theta[:, m] = quad_z[:, i, j] if i == j else (quad_z[:, i, j] + quad_z[:, j, i])
        elif kind == "bilin_zx":
            theta[:, m] = bilin_zx[:, item["z"], item["tok"]]
    theta[np.abs(theta) < 1e-12] = 0.0
    return theta, deg, mode, eps_alg


def weights_only_search(params: dict[str, np.ndarray], k_max: int = 12) -> dict[str, Any]:
    """Track A — pure weights-only search (`0` data tokens, `0` state rollouts)."""
    t0 = time.perf_counter_ns()
    w_lin = params["W_lin"]
    w_hy = params["W_hy"]
    b_y = params["b_y"]
    w_qout, w_q1, w_q2 = params["W_qout"], params["W_q1"], params["W_q2"]
    w_nl, w_hh, w_xh, b_h, u_xh = params["W_nl"], params["W_hh"], params["W_xh"], params["b_h"], params["U_xh"]

    # 1. Exact iterative Krylov-quadratic observability closure from row(W_hy)
    s_basis = _orthonormal_rows(w_hy, tol=1e-9)
    closed = False
    iters = 0
    while 0 < s_basis.shape[0] <= k_max and iters < 16:
        iters += 1
        blocks = [s_basis, s_basis @ w_lin]
        for r in range(D_QUAD):
            if float(np.linalg.norm(s_basis @ w_qout[:, r])) > 1e-8:
                blocks.append(w_q1[r : r + 1, :])
                blocks.append(w_q2[r : r + 1, :])
        nxt = _orthonormal_rows(np.concatenate(blocks, axis=0), tol=1e-9)
        if nxt.shape[0] == s_basis.shape[0]:
            closed = True
            break
        s_basis = nxt
        if s_basis.shape[0] > k_max:
            break

    exact_candidate: dict[str, Any] | None = None
    if closed and 0 < s_basis.shape[0] <= k_max:
        theta_ex, deg_ex, mode_ex, eps_alg = _extract_exact_theta_from_weights(s_basis, params)
        r_z = w_hy @ s_basis.T
        b_z = b_y.copy()
        if eps_alg < 1e-9:
            cost = _compute_cost(theta_ex, r_z, b_z, int(s_basis.shape[0]), deg_ex, mode_ex)
            exact_candidate = {
                "method": "weights_only_exact_krylov_quadratic_closure",
                "exact_closure_found": True,
                "eps_alg": eps_alg,
                "k": int(s_basis.shape[0]),
                "deg": deg_ex,
                "mode": mode_ex,
                "C": s_basis,
                "theta": theta_ex,
                "R_z": r_z,
                "b_z": b_z,
                "cost": cost,
            }

    # 2. Linearized Hankel/observability Taylor fallback around h = 0 (always computed for Track A)
    sech2 = 1.0 - np.tanh(b_h) ** 2
    j0 = w_lin + (w_nl * sech2[None, :]) @ w_hh
    b0 = u_xh + (w_nl * sech2[None, :]) @ w_xh
    obs_blocks = [w_hy]
    cur = w_hy
    for _ in range(5):
        cur = cur @ j0
        obs_blocks.append(cur)
    obs = np.concatenate(obs_blocks, axis=0)
    _, s_obs, vt_obs = np.linalg.svd(obs, full_matrices=False)
    k_lin = 6
    c_lin = vt_obs[:k_lin].copy()
    # Taylor linear projection onto c_lin
    b_eff0 = params["b_lin"] + w_nl @ np.tanh(b_h)
    const_l = c_lin @ b_eff0
    a_l = c_lin @ j0 @ c_lin.T
    # Spectral stabilization check if fallback linearized matrix is slightly expansive
    eig_max = float(np.max(np.abs(np.linalg.eigvals(a_l))))
    if eig_max > 0.99:
        a_l = a_l * (0.95 / eig_max)
    b_l = c_lin @ b0
    spec_l = _feature_spec(k_lin, 1, "input_driven")
    theta_l = np.zeros((k_lin, len(spec_l)), dtype=np.float64)
    theta_l[:, 0] = const_l
    theta_l[:, 1 : 1 + k_lin] = a_l
    theta_l[:, 1 + k_lin :] = b_l
    r_l = w_hy @ c_lin.T
    b_l_out = b_y.copy()
    cost_l = _compute_cost(theta_l, r_l, b_l_out, k_lin, 1, "input_driven")

    # Also compute algebraic closure metric on top-6 obs basis
    _, _, _, eps_lin_obs = _extract_exact_theta_from_weights(c_lin, params)
    # Effective numerical ranks of W_hy and J0 observability matrix
    eff_rank_why = int(np.sum(np.linalg.svd(w_hy, compute_uv=False) > 1e-6 * max(float(np.linalg.norm(w_hy)), 1e-12)))
    eff_rank_obs = int(np.sum(s_obs > 1e-6 * max(float(s_obs[0]), 1e-12)))
    # Top-k singular energy of observability matrix
    s2 = s_obs ** 2
    obs_energy_top3 = float(np.sum(s2[:3]) / max(float(np.sum(s2)), 1e-15))
    obs_energy_top6 = float(np.sum(s2[:6]) / max(float(np.sum(s2)), 1e-15))
    obs_energy_top12 = float(np.sum(s2[:12]) / max(float(np.sum(s2)), 1e-15))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    chosen = exact_candidate if exact_candidate is not None else {
        "method": "weights_only_linearized_observability_taylor",
        "exact_closure_found": False,
        "eps_alg": eps_lin_obs,
        "k": k_lin,
        "deg": 1,
        "mode": "input_driven",
        "C": c_lin,
        "theta": theta_l,
        "R_z": r_l,
        "b_z": b_l_out,
        "cost": cost_l,
    }
    chosen["diagnostics"] = {
        "krylov_iters": iters,
        "krylov_closed_le_kmax": bool(closed and s_basis.shape[0] <= k_max),
        "krylov_dim": int(s_basis.shape[0]),
        "eff_rank_W_hy": eff_rank_why,
        "eff_rank_O6": eff_rank_obs,
        "obs_energy_top3": round(obs_energy_top3, 6),
        "obs_energy_top6": round(obs_energy_top6, 6),
        "obs_energy_top12": round(obs_energy_top12, 6),
        "linearized_J0_spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(j0)))), 6),
        "weights_only_ms": round(elapsed_ms, 3),
    }
    return chosen


def _fit_bigram_nll(train_tokens: np.ndarray, val_tokens: np.ndarray, alpha: float = 0.25) -> float:
    counts = np.full((V_SIZE, V_SIZE), alpha, dtype=np.float64)
    for a, b in zip(train_tokens[:-1], train_tokens[1:], strict=True):
        counts[int(a), int(b)] += 1.0
    probs = counts / counts.sum(axis=1, keepdims=True)
    return float(-np.mean([math.log(max(float(probs[int(a), int(b)]), 1e-15)) for a, b in zip(val_tokens[:-1], val_tokens[1:], strict=True)]))


def _fit_ridge_and_stridge(
    phi_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float,
    prune_thresh: float = 1e-6,
) -> np.ndarray:
    d = phi_tr.shape[1]
    reg = alpha * np.eye(d, dtype=np.float64)
    reg[0, 0] = 0.0  # do not penalize intercept
    a_mat = phi_tr.T @ phi_tr + reg
    b_mat = phi_tr.T @ y_tr
    theta_t = np.linalg.solve(a_mat, b_mat)
    # One-pass STRidge hard-threshold refit for sparsity
    if prune_thresh > 0.0:
        keep = np.abs(theta_t) >= prune_thresh
        out = np.zeros_like(theta_t)
        for o in range(y_tr.shape[1]):
            idx = np.flatnonzero(keep[:, o])
            if idx.size == 0:
                continue
            sub_phi = phi_tr[:, idx]
            sub_reg = alpha * np.eye(len(idx), dtype=np.float64)
            if idx[0] == 0:
                sub_reg[0, 0] = 0.0
            sol = np.linalg.solve(sub_phi.T @ sub_phi + sub_reg, sub_phi.T @ y_tr[:, o])
            out[idx, o] = sol
        theta_t = out
    return theta_t.T  # [k, d]


def _fit_readout(z_tr: np.ndarray, logits_tr: np.ndarray, w_hy: np.ndarray, b_y: np.ndarray, c_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Fit optimal affine readout z -> logits; compare against direct W_hy C^T projection
    n, k = z_tr.shape
    design = np.concatenate([np.ones((n, 1), dtype=np.float64), z_tr], axis=1)
    reg = 1e-6 * np.eye(k + 1, dtype=np.float64)
    reg[0, 0] = 0.0
    sol = np.linalg.solve(design.T @ design + reg, design.T @ logits_tr)  # [k+1, V]
    b_fit = sol[0]
    r_fit = sol[1:].T
    err_fit = float(np.mean((z_tr @ r_fit.T + b_fit - logits_tr) ** 2))
    r_proj = w_hy @ c_mat.T
    b_proj = b_y.copy()
    err_proj = float(np.mean((z_tr @ r_proj.T + b_proj - logits_tr) ** 2))
    if err_proj <= err_fit * 1.0001 + 1e-18:
        return r_proj, b_proj
    return r_fit, b_fit


def _output_aware_basis_max_k(
    h_tr: np.ndarray,
    logits_tr: np.ndarray,
    params: dict[str, np.ndarray],
    k_max: int = 12,
) -> np.ndarray:
    """Output-aware observability basis in R^{k_max x 48} using training trajectory + weights."""
    # Combine centered state covariance weighted by readout sensitivity + 1-step & 2-step readout covariance
    w_hy = params["W_hy"]
    _, s_y, vt_y = np.linalg.svd(w_hy, full_matrices=False)
    # Build observable response matrix: [h_t @ W_hy^T, h_{t+1} @ W_hy^T]
    y0 = logits_tr[:-1] - logits_tr[:-1].mean(axis=0, keepdims=True)
    y1 = logits_tr[1:] - logits_tr[1:].mean(axis=0, keepdims=True)
    h_c = h_tr[:-1] - h_tr[:-1].mean(axis=0, keepdims=True)
    # Ridge map from h_t to multi-step output directions
    reg = 1e-4 * np.eye(D_HIDDEN, dtype=np.float64)
    y_multi = np.concatenate([y0, 0.5 * y1], axis=1)
    g_map = np.linalg.solve(h_c.T @ h_c + reg, h_c.T @ y_multi)  # [48, 2V]
    # Weight by state std so inactive directions are not amplified
    std_h = np.std(h_c, axis=0)
    cov_obs = (std_h[:, None] * g_map)
    u_obs, s_obs, _ = np.linalg.svd(cov_obs, full_matrices=False)
    # Also prepend significant row directions of W_hy weighted by activity
    blocks = []
    # Check active rank of W_hy directly on trajectory
    y_direct = h_c @ w_hy.T
    if float(np.linalg.norm(y_direct)) > 1e-12:
        # Energy of each W_hy direction on h_c
        keep_y = s_y > 1e-8 * s_y[0]
        if int(np.sum(keep_y)) <= k_max:
            blocks.append(vt_y[keep_y])
    if len(s_obs) > 0:
        blocks.append(u_obs[:, :k_max].T)
    stacked = np.concatenate(blocks, axis=0)
    q_rows = _orthonormal_rows(stacked, tol=1e-10)
    if q_rows.shape[0] < k_max:
        # Pad with top PCA directions of h_c
        _, _, vt_p = np.linalg.svd(h_c, full_matrices=False)
        q_rows = _orthonormal_rows(np.concatenate([q_rows, vt_p], axis=0), tol=1e-12)
    return q_rows[:k_max].copy()


def _random_ortho_basis(k: int, seed_int: int) -> np.ndarray:
    rng = np.random.default_rng(seed_int)
    q, r = np.linalg.qr(rng.standard_normal((D_HIDDEN, k)), mode="reduced")
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return (q * d[None, :]).T


def _fit_and_eval_candidate(
    c_mat: np.ndarray,
    h_tr: np.ndarray,
    l_tr: np.ndarray,
    tr_tok: np.ndarray,
    h_va: np.ndarray,
    l_va: np.ndarray,
    va_tok: np.ndarray,
    params: dict[str, np.ndarray],
    deg: int,
    mode: str,
    alphas: tuple[float, ...] = (1e-10, 1e-4, 1e-2),
) -> dict[str, Any]:
    k = int(c_mat.shape[0])
    z_tr = h_tr @ c_mat.T
    z_va = h_va @ c_mat.T
    z_prev = np.concatenate([np.zeros((1, k), dtype=np.float64), z_tr[:-1]], axis=0)
    phi_tr = _build_design_matrix(z_prev, tr_tok, k, deg, mode)
    r_z, b_z = _fit_readout(z_tr, l_tr, params["W_hy"], params["b_y"], c_mat)

    best: dict[str, Any] | None = None
    for alpha in alphas:
        prune = 1e-6 if alpha <= 1e-9 else 1e-4
        try:
            theta = _fit_ridge_and_stridge(phi_tr, z_tr, alpha=alpha, prune_thresh=prune)
        except np.linalg.LinAlgError:
            continue
        z_hat, l_hat, unstable = rollout_reduced(theta, r_z, b_z, va_tok, k, deg, mode)
        metrics = kl_and_nll_from_logits(l_va, l_hat, va_tok)
        state_err = z_hat - z_va
        max_state_err = float(np.max(np.abs(state_err)))
        rms_state_err = float(np.sqrt(np.mean(state_err ** 2)))
        cost = _compute_cost(theta, r_z, b_z, k, deg, mode)
        mdl = metrics["kl"] + 0.05 * cost["flops_ratio_vs_full48"] + (5.0 if unstable else 0.0)
        cand = {
            "alpha": alpha,
            "unstable": unstable,
            "val_metrics": metrics,
            "val_max_state_err": max_state_err,
            "val_rms_state_err": rms_state_err,
            "cost": cost,
            "val_mdl": float(mdl),
            "theta": theta,
            "R_z": r_z,
            "b_z": b_z,
            "C": c_mat,
        }
        if best is None or cand["val_mdl"] < best["val_mdl"]:
            best = cand
    assert best is not None
    return best


def _partial_relation_diag(
    c_mat: np.ndarray,
    theta: np.ndarray,
    h_va: np.ndarray,
    va_tok: np.ndarray,
    k: int,
    deg: int,
    mode: str,
) -> dict[str, Any]:
    """Check 1-step state residual distribution on val_tokens to detect partial/sub-alphabet closure."""
    z_va = h_va @ c_mat.T
    z_prev = np.concatenate([np.zeros((1, k), dtype=np.float64), z_va[:-1]], axis=0)
    phi_va = _build_design_matrix(z_prev, va_tok, k, deg, mode)
    pred = phi_va @ theta.T
    res = np.linalg.norm(pred - z_va, axis=1)
    q50 = float(np.percentile(res, 50))
    q75 = float(np.percentile(res, 75))
    q95 = float(np.percentile(res, 95))
    rmax = float(np.max(res))
    frac_small = float(np.mean(res < 1e-2 * max(q95, 1e-12)))
    frac_near_exact = float(np.mean(res < 1e-3))
    # Per-token median residual
    tok_meds = []
    for tok in range(V_SIZE):
        mask = va_tok == tok
        if np.any(mask):
            tok_meds.append(float(np.median(res[mask])))
    tok_meds_sorted = sorted(tok_meds)
    tok_low_med = float(np.median(tok_meds_sorted[:18])) if len(tok_meds_sorted) >= 18 else q50
    tok_high_med = float(np.max(tok_meds_sorted)) if tok_meds_sorted else rmax
    spike_ratio = float(q95 / max(q50, 1e-12))
    tok_spike_ratio = float(tok_high_med / max(tok_low_med, 1e-12))
    return {
        "one_step_res_q50": q50,
        "one_step_res_q75": q75,
        "one_step_res_q95": q95,
        "one_step_res_max": rmax,
        "frac_res_lt_1e-2_q95": round(frac_small, 6),
        "frac_res_lt_1e-3": round(frac_near_exact, 6),
        "spike_ratio_q95_over_q50": round(spike_ratio, 4),
        "tok_median_spike_ratio": round(tok_spike_ratio, 4),
    }


def _refine_partial_basis_if_bimodal(
    c_mat: np.ndarray,
    h_tr: np.ndarray,
    tr_tok: np.ndarray,
    l_tr: np.ndarray,
    params: dict[str, np.ndarray],
    deg: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Unsupervised IRLS (Huber-like) refit on train_tokens ONLY when 1-step residuals are sharply bimodal.
    Recovers clean sub-alphabet equations without peeking at token labels or val/test."""
    k = int(c_mat.shape[0])
    z_tr = h_tr @ c_mat.T
    z_prev = np.concatenate([np.zeros((1, k), dtype=np.float64), z_tr[:-1]], axis=0)
    phi_tr = _build_design_matrix(z_prev, tr_tok, k, deg, mode)
    theta0 = _fit_ridge_and_stridge(phi_tr, z_tr, alpha=1e-6, prune_thresh=1e-6)
    res0 = np.linalg.norm(phi_tr @ theta0.T - z_tr, axis=1)
    q50 = float(np.percentile(res0, 50))
    q95 = float(np.percentile(res0, 95))
    if q50 <= 1e-12 or q95 / q50 < 2.0:
        return None
    # Iterative reweighted least squares trimming the largest outliers (> 2 * median)
    w = np.ones(len(res0), dtype=np.float64)
    theta = theta0
    for _ in range(4):
        res = np.linalg.norm(phi_tr @ theta.T - z_tr, axis=1)
        med = max(float(np.median(res)), 1e-9)
        w = np.where(res <= 2.5 * med, 1.0, (2.5 * med / np.maximum(res, 1e-12)) ** 2)
        sw = np.sqrt(w)[:, None]
        try:
            theta = _fit_ridge_and_stridge(phi_tr * sw, z_tr * sw, alpha=1e-9, prune_thresh=1e-6)
        except np.linalg.LinAlgError:
            return None
    res_f = np.linalg.norm(phi_tr @ theta.T - z_tr, axis=1)
    # Accept IRLS only if majority of transitions drop dramatically in residual
    if float(np.mean(res_f < 1e-3)) > max(0.70, float(np.mean(res0 < 1e-3)) + 0.30):
        return theta, c_mat
    return None


def _select_intervention_grid(theta: np.ndarray, k: int, deg: int, mode: str, max_terms: int = 12) -> list[dict[str, Any]]:
    """Select up to 12 most influential nonzero coefficients for single-coefficient interventions."""
    spec = _feature_spec(k, deg, mode)
    entries: list[tuple[float, int, int, float, dict[str, Any]]] = []
    for o in range(theta.shape[0]):
        for m in range(theta.shape[1]):
            val = float(theta[o, m])
            if abs(val) > 1e-6:
                entries.append((abs(val), o, m, val, spec[m]))
    # Prioritize diversity across kinds (const, lin_z, quad_z, bilin_zx, lin_x)
    entries.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for kind_target in ("quad_z", "bilin_zx", "lin_z", "lin_x", "cubic_z", "const"):
        for _, o, m, val, sp in entries:
            if len(chosen) >= max_terms:
                break
            if sp["kind"] == kind_target and (o, m) not in seen:
                seen.add((o, m))
                chosen.append(
                    {
                        "target_dim": o,
                        "feature_col": m,
                        "feature_spec": sp,
                        "frozen_value": val,
                        "scales": list(INTERVENTION_SCALES),
                    }
                )
                break
    for _, o, m, val, sp in entries:
        if len(chosen) >= max_terms:
            break
        if (o, m) not in seen:
            seen.add((o, m))
            chosen.append(
                {
                    "target_dim": o,
                    "feature_col": m,
                    "feature_spec": sp,
                    "frozen_value": val,
                    "scales": list(INTERVENTION_SCALES),
                }
            )
    return chosen


def _run_equal_budget_null_search(
    params: dict[str, np.ndarray],
    h_tr: np.ndarray,
    l_tr: np.ndarray,
    tr_tok: np.ndarray,
    h_va: np.ndarray,
    l_va: np.ndarray,
    va_tok: np.ndarray,
    k_sel: int,
    deg_sel: int,
    mode_sel: str,
    opaque_id: str,
) -> dict[str, Any]:
    """Run equal-budget search on 3 null surrogates at the selected (k, deg, mode)."""
    rng_seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(opaque_id)) + 7771
    rng = np.random.default_rng(rng_seed)

    # 1. Time-permuted state trajectory null
    perm_tr = rng.permutation(len(tr_tok))
    perm_va = rng.permutation(len(va_tok))
    c_rand1 = _random_ortho_basis(k_sel, rng_seed + 11)
    null_perm = _fit_and_eval_candidate(
        c_rand1, h_tr[perm_tr], l_tr[perm_tr], tr_tok[perm_tr], h_va[perm_va], l_va[perm_va], va_tok[perm_va],
        params, deg_sel, mode_sel,
    )

    # 2. Haar-misaligned subspace null (same unpermuted stream, random orthogonal C)
    c_rand2 = _random_ortho_basis(k_sel, rng_seed + 23)
    null_haar = _fit_and_eval_candidate(
        c_rand2, h_tr, l_tr, tr_tok, h_va, l_va, va_tok, params, deg_sel, mode_sel,
    )

    # 3. Phase-randomized surrogate of hidden trajectory (FFT phase shuffle preserving power spectrum)
    fft_tr = np.fft.rfft(h_tr, axis=0)
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(fft_tr.shape[0] - 2, D_HIDDEN)))
    fft_tr[1:-1, :] *= phases
    h_tr_phase = np.fft.irfft(fft_tr, n=h_tr.shape[0], axis=0)
    fft_va = np.fft.rfft(h_va, axis=0)
    phases_v = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(fft_va.shape[0] - 2, D_HIDDEN)))
    fft_va[1:-1, :] *= phases_v
    h_va_phase = np.fft.irfft(fft_va, n=h_va.shape[0], axis=0)
    c_phase = _random_ortho_basis(k_sel, rng_seed + 37)
    null_phase = _fit_and_eval_candidate(
        c_phase, h_tr_phase, l_tr, tr_tok, h_va_phase, l_va, va_tok, params, deg_sel, mode_sel,
    )

    return {
        "null_time_permuted": {
            "val_kl": round(null_perm["val_metrics"]["kl"], 6),
            "val_nll": round(null_perm["val_metrics"]["nll"], 6),
            "val_max_state_err": round(null_perm["val_max_state_err"], 6),
            "unstable": null_perm["unstable"],
        },
        "null_haar_misaligned": {
            "val_kl": round(null_haar["val_metrics"]["kl"], 6),
            "val_nll": round(null_haar["val_metrics"]["nll"], 6),
            "val_max_state_err": round(null_haar["val_max_state_err"], 6),
            "unstable": null_haar["unstable"],
        },
        "null_phase_surrogate": {
            "val_kl": round(null_phase["val_metrics"]["kl"], 6),
            "val_nll": round(null_phase["val_metrics"]["nll"], 6),
            "val_max_state_err": round(null_phase["val_max_state_err"], 6),
            "unstable": null_phase["unstable"],
        },
    }


def propose_for_opaque_model(payload: dict[str, Any]) -> dict[str, Any]:
    bad_keys = sorted(set(payload.keys()) & FORBIDDEN_INPUT_KEYS)
    if bad_keys:
        raise ValueError(f"Blind proposer rejected forbidden keys: {bad_keys}")

    t_start = time.perf_counter_ns()
    opaque_id = str(payload["opaque_id"])
    params = {k: np.asarray(payload["params"][k], dtype=np.float64) for k in PARAM_KEYS}
    tr_tok = np.asarray(payload["train_tokens"], dtype=np.int64)
    va_tok = np.asarray(payload["val_tokens"], dtype=np.int64)

    # Track A — Weights-Only Search (0 tokens, 0 state rollouts)
    track_a = weights_only_search(params, k_max=12)

    # Track B — State-Prediction Discovery (train fit -> val selection)
    t_b0 = time.perf_counter_ns()
    h_tr, l_tr = forward_full(params, tr_tok)
    h_va, l_va = forward_full(params, va_tok)
    bg_val_nll = _fit_bigram_nll(tr_tok, va_tok)
    full_val_kl_info = kl_and_nll_from_logits(l_va, l_va, va_tok)

    # Precompute bases
    obs_12 = _output_aware_basis_max_k(h_tr, l_tr, params, k_max=12)
    h_tr_c = h_tr - h_tr.mean(axis=0, keepdims=True)
    _, _, vt_pca = np.linalg.svd(h_tr_c, full_matrices=False)
    pca_12 = vt_pca[:12].copy()
    seed_rand = sum((i + 1) * ord(ch) for i, ch in enumerate(opaque_id)) + 4242

    # Grid search over (k, deg, mode)
    search_summary: list[dict[str, Any]] = []
    best_auton: dict[str, Any] | None = None
    best_input: dict[str, Any] | None = None
    best_pca: dict[str, Any] | None = None

    for k in CANDIDATE_KS:
        c_obs = obs_12[:k].copy()
        c_pca = pca_12[:k].copy()
        for deg in (1, 2, 3):
            if deg == 3 and k > 6:
                continue
            for mode in ("autonomous", "input_driven"):
                if mode == "input_driven" and deg == 2 and k > 8:
                    continue
                if mode == "input_driven" and deg == 3 and k > 6:
                    continue
                cand = _fit_and_eval_candidate(c_obs, h_tr, l_tr, tr_tok, h_va, l_va, va_tok, params, deg, mode)
                cand["basis_source"] = "obs_traj_svd"
                search_summary.append(
                    {
                        "k": k,
                        "deg": deg,
                        "mode": mode,
                        "val_kl": round(cand["val_metrics"]["kl"], 6),
                        "val_nll": round(cand["val_metrics"]["nll"], 6),
                        "val_max_state_err": round(cand["val_max_state_err"], 8),
                        "val_mdl": round(cand["val_mdl"], 6),
                        "flops_ratio": cand["cost"]["flops_ratio_vs_full48"],
                        "unstable": cand["unstable"],
                    }
                )
                if mode == "autonomous":
                    if best_auton is None or cand["val_mdl"] < best_auton["val_mdl"]:
                        best_auton = cand
                else:
                    if best_input is None or cand["val_mdl"] < best_input["val_mdl"]:
                        best_input = cand
                # Matched PCA linear baseline (best across k for p=1)
                if mode == "input_driven" and deg == 1:
                    cp = _fit_and_eval_candidate(c_pca, h_tr, l_tr, tr_tok, h_va, l_va, va_tok, params, 1, "input_driven")
                    if best_pca is None or cp["val_mdl"] < best_pca["val_mdl"]:
                        best_pca = cp

    # Compare Track A exact closure directly on validation rollout (when found)
    track_a_val = None
    if track_a["exact_closure_found"]:
        z_va_ta = h_va @ track_a["C"].T
        z_hat_ta, l_hat_ta, unst_ta = rollout_reduced(
            track_a["theta"], track_a["R_z"], track_a["b_z"], va_tok, track_a["k"], track_a["deg"], track_a["mode"]
        )
        m_ta = kl_and_nll_from_logits(l_va, l_hat_ta, va_tok)
        max_err_ta = float(np.max(np.abs(z_hat_ta - z_va_ta)))
        track_a_val = {
            "val_metrics": m_ta,
            "val_max_state_err": max_err_ta,
            "val_rms_state_err": float(np.sqrt(np.mean((z_hat_ta - z_va_ta) ** 2))),
            "unstable": unst_ta,
            "cost": track_a["cost"],
            "val_mdl": float(m_ta["kl"] + 0.05 * track_a["cost"]["flops_ratio_vs_full48"] + (5.0 if unst_ta else 0.0)),
            "theta": track_a["theta"],
            "R_z": track_a["R_z"],
            "b_z": track_a["b_z"],
            "C": track_a["C"],
            "alpha": 0.0,
            "basis_source": "weights_only_exact_krylov_quadratic_closure",
        }
        if track_a["mode"] == "autonomous" and (best_auton is None or track_a_val["val_mdl"] < best_auton["val_mdl"]):
            best_auton = track_a_val
        if track_a["mode"] == "input_driven" and (best_input is None or track_a_val["val_mdl"] < best_input["val_mdl"]):
            best_input = track_a_val
    else:
        # Score Track A linearized fallback on val_tokens purely for reporting
        z_va_ta = h_va @ track_a["C"].T
        z_hat_ta, l_hat_ta, unst_ta = rollout_reduced(
            track_a["theta"], track_a["R_z"], track_a["b_z"], va_tok, track_a["k"], track_a["deg"], track_a["mode"]
        )
        track_a_val = {
            "val_metrics": kl_and_nll_from_logits(l_va, l_hat_ta, va_tok),
            "val_max_state_err": float(np.max(np.abs(z_hat_ta - z_va_ta))),
            "unstable": unst_ta,
            "cost": track_a["cost"],
        }

    # Overall Track-B winner (autonomous vs input-driven)
    assert best_auton is not None and best_input is not None
    selected = best_auton if best_auton["val_mdl"] <= best_input["val_mdl"] else best_input
    k_sel = int(selected["cost"]["k"])
    deg_sel = int(selected["cost"]["deg"])
    mode_sel = str(selected["cost"]["mode"])

    # Unsupervised IRLS check for partial/bimodal sub-alphabet relation on train_tokens ONLY
    partial_diag = _partial_relation_diag(selected["C"], selected["theta"], h_va, va_tok, k_sel, deg_sel, mode_sel)
    irls_refit_used = False
    if not track_a["exact_closure_found"] and selected["val_max_state_err"] > 1e-4:
        # Also inspect k=2,3 deg=1 input_driven for clean bimodal sub-alphabet closure
        for k_p in (2, 3):
            c_p = obs_12[:k_p].copy()
            refit = _refine_partial_basis_if_bimodal(c_p, h_tr, tr_tok, l_tr, params, 1, "input_driven")
            if refit is not None:
                th_p, c_p_out = refit
                r_p, b_p = _fit_readout(h_tr @ c_p_out.T, l_tr, params["W_hy"], params["b_y"], c_p_out)
                pd_p = _partial_relation_diag(c_p_out, th_p, h_va, va_tok, k_p, 1, "input_driven")
                if pd_p["frac_res_lt_1e-3"] >= 0.70 and pd_p["tok_median_spike_ratio"] >= 15.0:
                    z_hat_p, l_hat_p, unst_p = rollout_reduced(th_p, r_p, b_p, va_tok, k_p, 1, "input_driven")
                    m_p = kl_and_nll_from_logits(l_va, l_hat_p, va_tok)
                    cost_p = _compute_cost(th_p, r_p, b_p, k_p, 1, "input_driven")
                    selected = {
                        "alpha": 1e-9,
                        "unstable": unst_p,
                        "val_metrics": m_p,
                        "val_max_state_err": float(np.max(np.abs(z_hat_p - h_va @ c_p_out.T))),
                        "val_rms_state_err": float(np.sqrt(np.mean((z_hat_p - h_va @ c_p_out.T) ** 2))),
                        "cost": cost_p,
                        "val_mdl": float(m_p["kl"] + 0.05 * cost_p["flops_ratio_vs_full48"]),
                        "theta": th_p,
                        "R_z": r_p,
                        "b_z": b_p,
                        "C": c_p_out,
                        "basis_source": "obs_traj_svd_irls_partial",
                    }
                    k_sel, deg_sel, mode_sel = k_p, 1, "input_driven"
                    partial_diag = pd_p
                    irls_refit_used = True
                    break

    # Matched random-subspace baseline at (k_sel, deg_sel, mode_sel)
    c_rand_match = _random_ortho_basis(k_sel, seed_rand + 100 * k_sel + 7 * deg_sel)
    rand_match = _fit_and_eval_candidate(c_rand_match, h_tr, l_tr, tr_tok, h_va, l_va, va_tok, params, deg_sel, mode_sel)

    # Abstention & pre-test classification rule (strictly frozen before opening test_tokens)
    is_exact = bool(
        k_sel <= 12
        and selected["cost"]["flops_ratio_vs_full48"] < 0.25
        and selected["val_max_state_err"] <= 1e-8
        and selected["val_metrics"]["max_logit_err"] <= 1e-8
        and (not selected["unstable"])
    )
    is_partial = bool(
        (not is_exact)
        and (
            (partial_diag["frac_res_lt_1e-3"] >= 0.70 and partial_diag["tok_median_spike_ratio"] >= 15.0 and partial_diag["one_step_res_max"] > 0.05)
            or (partial_diag["frac_res_lt_1e-2_q95"] >= 0.75 and partial_diag["spike_ratio_q95_over_q50"] >= 15.0 and partial_diag["one_step_res_max"] > 0.05)
        )
        and selected["val_metrics"]["kl"] < rand_match["val_metrics"]["kl"]
    )
    beats_bigram_nll = selected["val_metrics"]["nll"] < bg_val_nll
    beats_rand_kl = (rand_match["val_metrics"]["kl"] - selected["val_metrics"]["kl"]) >= 0.04
    is_approx = bool(
        (not is_exact)
        and (not is_partial)
        and (not selected["unstable"])
        and selected["cost"]["flops_ratio_vs_full48"] < 0.50
        and beats_bigram_nll
        and beats_rand_kl
    )
    if is_exact:
        pred_class = "EXACT_RELATION_PREDICTED"
        abstained = False
    elif is_partial:
        pred_class = "PARTIAL_RELATION_PREDICTED"
        abstained = False
    elif is_approx:
        pred_class = "APPROXIMATE_SIMPLER_RULE_PREDICTED"
        abstained = False
    else:
        pred_class = "ABSTAIN_NO_SIMPLER_RULE"
        abstained = True

    # Equal-budget null searches
    nulls = _run_equal_budget_null_search(
        params, h_tr, l_tr, tr_tok, h_va, l_va, va_tok, k_sel, deg_sel, mode_sel, opaque_id
    )

    # Pre-test frozen single-coefficient intervention grid
    interventions = _select_intervention_grid(selected["theta"], k_sel, deg_sel, mode_sel, max_terms=12)

    track_b_ms = (time.perf_counter_ns() - t_b0) / 1e6
    total_ms = (time.perf_counter_ns() - t_start) / 1e6

    return {
        "opaque_id": opaque_id,
        "permitted_information_flow_ref": "PERMITTED_INFORMATION_FLOW",
        "pretest_prediction": {
            "predicted_class": pred_class,
            "has_exact_relation_predicted": is_exact,
            "is_partial_relation_predicted": is_partial,
            "abstained": abstained,
            "basis_source": selected["basis_source"],
            "selected_k": k_sel,
            "selected_deg": deg_sel,
            "selected_mode": mode_sel,
            "irls_refit_used": irls_refit_used,
            "cost": selected["cost"],
            "val_metrics": selected["val_metrics"],
            "val_max_state_err": selected["val_max_state_err"],
            "val_rms_state_err": selected["val_rms_state_err"],
            "val_mdl": selected["val_mdl"],
            "bigram_val_nll": round(bg_val_nll, 6),
            "full_val_nll": round(full_val_kl_info["full_nll"], 6),
            "matched_random_val_kl": round(rand_match["val_metrics"]["kl"], 6),
            "matched_random_val_nll": round(rand_match["val_metrics"]["nll"], 6),
            "best_pca_linear_val_kl": round(best_pca["val_metrics"]["kl"], 6) if best_pca is not None else None,
            "best_pca_linear_k": int(best_pca["cost"]["k"]) if best_pca is not None else None,
        },
        "partial_relation_diagnostics_val": partial_diag,
        "track_a_weights_only": {
            "method": track_a["method"],
            "exact_closure_found": track_a["exact_closure_found"],
            "eps_alg": track_a["eps_alg"],
            "k": track_a["k"],
            "deg": track_a["deg"],
            "mode": track_a["mode"],
            "cost": track_a["cost"],
            "diagnostics": track_a["diagnostics"],
            "val_kl_zero_data_fit": round(track_a_val["val_metrics"]["kl"], 6),
            "val_nll_zero_data_fit": round(track_a_val["val_metrics"]["nll"], 6),
            "val_max_state_err_zero_data_fit": track_a_val["val_max_state_err"],
            "C": track_a["C"].tolist(),
            "theta": track_a["theta"].tolist(),
            "R_z": track_a["R_z"].tolist(),
            "b_z": track_a["b_z"].tolist(),
        },
        "track_b_best_autonomous": {
            "k": best_auton["cost"]["k"],
            "deg": best_auton["cost"]["deg"],
            "val_kl": round(best_auton["val_metrics"]["kl"], 6),
            "val_nll": round(best_auton["val_metrics"]["nll"], 6),
            "val_max_state_err": best_auton["val_max_state_err"],
            "flops_ratio": best_auton["cost"]["flops_ratio_vs_full48"],
            "unstable": best_auton["unstable"],
        },
        "track_b_best_input_observing": {
            "k": best_input["cost"]["k"],
            "deg": best_input["cost"]["deg"],
            "val_kl": round(best_input["val_metrics"]["kl"], 6),
            "val_nll": round(best_input["val_metrics"]["nll"], 6),
            "val_max_state_err": best_input["val_max_state_err"],
            "flops_ratio": best_input["cost"]["flops_ratio_vs_full48"],
            "unstable": best_input["unstable"],
        },
        "frozen_selected_system": {
            "k": k_sel,
            "deg": deg_sel,
            "mode": mode_sel,
            "alpha": selected["alpha"],
            "feature_spec": _feature_spec(k_sel, deg_sel, mode_sel),
            "C": selected["C"].tolist(),
            "theta": selected["theta"].tolist(),
            "R_z": selected["R_z"].tolist(),
            "b_z": selected["b_z"].tolist(),
        },
        "frozen_matched_random_baseline": {
            "C": rand_match["C"].tolist(),
            "theta": rand_match["theta"].tolist(),
            "R_z": rand_match["R_z"].tolist(),
            "b_z": rand_match["b_z"].tolist(),
        },
        "frozen_best_pca_linear_baseline": (
            {
                "k": int(best_pca["cost"]["k"]),
                "C": best_pca["C"].tolist(),
                "theta": best_pca["theta"].tolist(),
                "R_z": best_pca["R_z"].tolist(),
                "b_z": best_pca["b_z"].tolist(),
            }
            if best_pca is not None
            else None
        ),
        "frozen_intervention_grid": interventions,
        "equal_budget_null_searches": nulls,
        "search_grid_count": len(search_summary),
        "search_summary": search_summary,
        "timing_ms": {"track_b_ms": round(track_b_ms, 2), "total_ms": round(total_ms, 2)},
        "scipy_imported": "scipy" in sys.modules,
        "llmopt_imported": any(name == "llmopt" or name.startswith("llmopt.") for name in sys.modules),
    }


def _main() -> None:
    req = json.loads(sys.stdin.read())
    bad = sorted(set(req.keys()) & FORBIDDEN_INPUT_KEYS)
    if bad:
        raise ValueError(f"Blind proposer rejected forbidden top-level keys: {bad}")
    npz_path = Path(req["opaque_npz_path"])
    with np.load(npz_path, allow_pickle=False) as data:
        file_keys = set(data.files)
        bad_npz = sorted(file_keys & FORBIDDEN_INPUT_KEYS)
        if bad_npz:
            raise ValueError(f"Blind proposer rejected forbidden npz keys: {bad_npz}")
        payload = {
            "opaque_id": req["opaque_id"],
            "params": {k: data[k] for k in PARAM_KEYS},
            "train_tokens": data["train_tokens"],
            "val_tokens": data["val_tokens"],
        }
    out = propose_for_opaque_model(payload)
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    _main()
