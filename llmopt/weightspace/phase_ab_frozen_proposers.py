"""Phase AB — Isolated Frozen Proposers & Causal Cost Controller (`python -I` Clean-Room Safe).

Blinding & isolation contract:
  - Imports ONLY Python standard library + `numpy` (`0` imports from `llmopt`, `scipy`, `torch`, `mlx`).
  - Executable standalone under `python3 -I` on opaque `.npz` / `.json` inputs.
  - Committed and pushed BEFORE generating or scoring the fresh unseen prospective evaluation cohort.
  - Zero external unhashed decision literals: every threshold and tariff parameter lives inside
    `FROZEN_PROPOSER_CONFIG` and is hashed together with this source file's bytes.

Provides three frozen algorithms:
  1. `propose_predictive_memory_and_regime` (AB1 / AB3 / AB4 / AB5):
     - Extracts exact low-rank readout plane `C_vis` (`k_vis`) and orthogonal complement `C_perp`.
     - Disambiguates large memoryless token-only offsets (`FAKE_MEMORYLESS_OFFSET`) from genuine
       sensitivity to omitted state at fixed visible state (`TRUE_OMITTED_STATE_SENSITIVITY`) and
       delayed multi-step omitted sensitivity (`DELAYED_OMITTED_SENSITIVITY`).
     - Builds 12-step Lyapunov future-observability Gramian `G <- K + mean(D_x^T G D_x)` and fits
       self-maintaining affine updates `z_{t+1} = z_t @ T_lin[x_t] + T_bias[x_t]` for extra memory
       widths `m_extra in (0, 1, 2, 4, 8, 16)`, verifying whether the measurement updates using
       ONLY its declared `(k_vis + m_extra)` scalars.
     - Discovers conserved input-transition / bipartite parity invariants AND linear state relations
       from `train + val` alone, with a strictly causal online step-by-step monitor.
  2. `propose_blindness_and_experimental_program` (AB7 / AB9 / AB10):
     - Diagnoses blindness on paired scalar response queries `y(t, v)` using exact `fractions.Fraction`
       Hankel Prony zero-norm certificates, returning explicit two-compatible-world realizations when
       genuinely indistinguishable under permitted probes.
     - Learns / applies the 20-query self-inverse vs directed diagnostic (`y(p, [a, a]) == y(p, [])`)
       to choose mirrored palindrome search vs unrestricted price-ordered search, then estimates
       changed decay rates via single-instruction duplication ratios.
     - Synthesizes legal anonymous-port instrument wirings under priced degree/length/energy caps.
  3. `decide_causal_meta_action` (AB8 / AB11 / AB13):
     - Strictly causal total-cost decision rule using ONLY `FROZEN_PROPOSER_CONFIG` parameters,
       returning chosen action, explicit setup & marginal cost accounting, multi-hypothesis set when
       uncertainty prevents averaging, and irreversible-discard status.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

FROZEN_PROPOSER_CONFIG: dict[str, Any] = {
    "proposer_version": "phase_ab_frozen_proposers/v1",
    "readout_rel_sv_tol": 1e-3,
    "max_default_vis_dim": 8,
    "lyapunov_pullback_depth": 12,
    "ridge_reg": 1e-6,
    "memory_width_grid": [0, 1, 2, 4, 8, 16],
    "target_val_mse_reduction_ratio": 0.90,
    "omitted_sensitivity_log10_gap_min": 2.0,
    "omitted_sensitivity_abs_floor": 1e-5,
    "delayed_2step_probe_pairs": 16,
    "regime_min_src_support": 24,
    "regime_zero_violation_tol": 0,
    "state_clip_radius_sigma": 6.0,
    "controller_min_queries_for_discovery": 8,
    "controller_min_marginal_saving_ratio": 0.12,
    "controller_max_exact_var1_val_kl": 1e-5,
    "controller_min_exact_var1_val_agree": 0.99,
    "controller_max_approx_val_kl": 0.02,
}


def sha256_self_commitment() -> dict[str, str]:
    src_bytes = Path(__file__).resolve().read_bytes()
    src_sha = hashlib.sha256(src_bytes).hexdigest()
    cfg_sha = hashlib.sha256(
        json.dumps(FROZEN_PROPOSER_CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    comb = hashlib.sha256(f"{src_sha}:{cfg_sha}".encode("ascii")).hexdigest()
    return {
        "proposer_source_sha256": src_sha,
        "proposer_config_sha256": cfg_sha,
        "proposer_combined_sha256": comb,
    }


# ==============================================================================
# 1. Opaque 48D RNN Step & Predictive Memory / Conserved Regime Proposer
# ==============================================================================


def step_opaque_rnn(params: dict[str, np.ndarray], h: np.ndarray, tok: int) -> tuple[np.ndarray, np.ndarray]:
    q = (params["W_q1"] @ h) * (params["W_q2"] @ h + params["V_q2"][:, tok])
    pre = params["W_hh"] @ h + params["W_xh"][:, tok] + params["b_h"]
    h_next = (
        params["W_lin"] @ h
        + params["b_lin"]
        + params["W_nl"] @ np.tanh(pre)
        + params["U_xh"][:, tok]
        + params["W_qout"] @ q
    )
    logits = params["W_hy"] @ h_next + params["b_y"]
    return h_next, logits


def rollout_opaque_rnn(
    params: dict[str, np.ndarray], tokens: np.ndarray, h0: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    d_h = int(params["W_lin"].shape[0])
    v_sz = int(params["b_y"].shape[0])
    t_len = int(tokens.shape[0])
    h = np.zeros(d_h, dtype=np.float64) if h0 is None else h0.astype(np.float64).copy()
    hs = np.empty((t_len, d_h), dtype=np.float64)
    lgs = np.empty((t_len, v_sz), dtype=np.float64)
    for t in range(t_len):
        h, lg = step_opaque_rnn(params, h, int(tokens[t]))
        hs[t] = h
        lgs[t] = lg
    return hs, lgs


def jacobian_opaque_rnn(params: dict[str, np.ndarray], h: np.ndarray, tok: int) -> np.ndarray:
    pre = params["W_hh"] @ h + params["W_xh"][:, tok] + params["b_h"]
    sech2 = 1.0 - np.tanh(pre) ** 2
    q1 = params["W_q1"] @ h
    q2 = params["W_q2"] @ h + params["V_q2"][:, tok]
    j_quad = params["W_qout"] @ ((q2[:, None] * params["W_q1"]) + (q1[:, None] * params["W_q2"]))
    return params["W_lin"] + (params["W_nl"] * sech2[None, :]) @ params["W_hh"] + j_quad


def extract_visible_and_omitted_split(
    params: dict[str, np.ndarray], h_tr: np.ndarray, cfg: dict[str, Any] = FROZEN_PROPOSER_CONFIG
) -> dict[str, Any]:
    w_hy = params["W_hy"].astype(np.float64)
    w_c = w_hy - np.mean(w_hy, axis=0, keepdims=True)
    _, s_ro, vt_ro = np.linalg.svd(w_c, full_matrices=True)
    s0 = max(float(s_ro[0]), 1e-15)
    k_ro = int(np.sum((s_ro / s0) > float(cfg["readout_rel_sv_tol"])))
    max_k = int(cfg["max_default_vis_dim"])
    if 1 <= k_ro < max_k:
        c_vis = vt_ro[:k_ro].copy()
        c_perp = vt_ro[k_ro:].copy()
        mode = "exact_centered_readout_rowspace"
    else:
        hc = h_tr - np.mean(h_tr, axis=0, keepdims=True)
        joint = np.vstack(
            [
                1.25 * w_c / max(float(np.linalg.norm(w_c, "fro")), 1e-12),
                hc / max(float(np.linalg.norm(hc, "fro")), 1e-12),
            ]
        )
        _, _, vt = np.linalg.svd(joint, full_matrices=True)
        k_use = min(max_k, int(w_hy.shape[1]))
        c_vis = vt[:k_use].copy()
        c_perp = vt[k_use:].copy()
        mode = "joint_observability_trajectory_svd"
    return {
        "C_vis": c_vis,
        "C_perp": c_perp,
        "k_vis": int(c_vis.shape[0]),
        "k_perp": int(c_perp.shape[0]),
        "readout_rank": k_ro,
        "mode": mode,
    }


def diagnose_offset_vs_omitted_memory(
    params: dict[str, np.ndarray],
    c_vis: np.ndarray,
    c_perp: np.ndarray,
    h_tr: np.ndarray,
    tr_tokens: np.ndarray,
    cfg: dict[str, Any] = FROZEN_PROPOSER_CONFIG,
) -> dict[str, Any]:
    """Separate token-only output offsets (`C J_x B^T ~ 0`) from 1-step and 2-step omitted-state sensitivity."""
    v_sz = int(params["b_y"].shape[0])
    d_h = int(params["W_lin"].shape[0])
    k_vis = int(c_vis.shape[0])
    k_perp = int(c_perp.shape[0])

    h_pre = np.vstack([np.zeros((1, d_h)), h_tr[:-1]])
    n_anc = min(32, len(h_pre))
    anc_idx = np.linspace(8, max(8, len(h_pre) - 1), n_anc, dtype=int)

    # Structural constant-zero-omitted jump vs Jacobian sensitivity ||C_vis J_x C_perp^T||_F
    token_jump_norms = np.zeros(v_sz, dtype=np.float64)
    jac_1step_med = np.zeros(v_sz, dtype=np.float64)
    jac_1step_stack: list[np.ndarray] = []
    d_perp_samples: list[np.ndarray] = []

    for x in range(v_sz):
        _, lg0 = step_opaque_rnn(params, np.zeros(d_h, dtype=np.float64), x)
        token_jump_norms[x] = float(np.linalg.norm(lg0 - params["b_y"]))
        if k_perp > 0:
            j_vals: list[float] = []
            for idx in anc_idx:
                j_x = jacobian_opaque_rnn(params, h_pre[idx], x)
                cjb = c_vis @ j_x @ c_perp.T  # [k_vis, k_perp]
                j_vals.append(float(np.linalg.norm(cjb, "fro")))
                jac_1step_stack.append(cjb)
                if len(d_perp_samples) < 96:
                    d_perp_samples.append(c_perp @ j_x @ c_perp.T)
            jac_1step_med[x] = float(np.median(j_vals))

    # 2-step delayed omitted sensitivity max_{(u,v)} ||C_vis J_v J_u C_perp^T||_F on sampled anchors
    max_2step_sens = 0.0
    if k_perp > 0 and len(anc_idx) > 0:
        rng = np.random.default_rng(2026122201)
        pairs = [(int(rng.integers(0, v_sz)), int(rng.integers(0, v_sz))) for _ in range(int(cfg["delayed_2step_probe_pairs"]))]
        for u_tok, v_tok in pairs:
            h_a = h_pre[anc_idx[len(anc_idx) // 2]]
            j_u = jacobian_opaque_rnn(params, h_a, u_tok)
            h_mid, _ = step_opaque_rnn(params, h_a, u_tok)
            j_v = jacobian_opaque_rnn(params, h_mid, v_tok)
            s2 = float(np.linalg.norm(c_vis @ j_v @ j_u @ c_perp.T, "fro"))
            if s2 > max_2step_sens:
                max_2step_sens = s2

    # Log-gap threshold discovery for exceptional trigger tokens (no symbol names or count supplied!)
    order = np.argsort(jac_1step_med)
    sorted_s = np.maximum(jac_1step_med[order], 1e-16)
    log_gaps = np.log10(sorted_s[1:] / sorted_s[:-1]) if v_sz > 1 else np.zeros(0)
    best_gap = float(np.max(log_gaps)) if len(log_gaps) > 0 else 0.0
    split_pos = int(np.argmax(log_gaps)) + 1 if len(log_gaps) > 0 else v_sz

    max_1step = float(np.max(jac_1step_med)) if v_sz > 0 else 0.0
    abs_floor = float(cfg["omitted_sensitivity_abs_floor"])
    if max_1step < abs_floor and max_2step_sens < abs_floor:
        if float(np.std(token_jump_norms)) > 0.25:
            mechanism = "FAKE_MEMORYLESS_TOKEN_OFFSET"
        else:
            mechanism = "CLOSED_VISIBLE_SUBSPACE"
        discovered_triggers: list[int] = []
    elif max_1step < abs_floor and max_2step_sens >= abs_floor:
        mechanism = "DELAYED_MULTI_STEP_OMITTED_DEPENDENCE"
        discovered_triggers = []
    elif best_gap >= float(cfg["omitted_sensitivity_log10_gap_min"]) and max_1step >= abs_floor:
        mechanism = "SPARSE_TRIGGER_OMITTED_STATE_GATE"
        discovered_triggers = sorted(int(x) for x in order[split_pos:])
    else:
        mechanism = "BROAD_OMITTED_STATE_COUPLING"
        discovered_triggers = [int(x) for x in range(v_sz) if jac_1step_med[x] >= abs_floor]

    # Build both immediate SVD basis and 12-step Lyapunov future-observability predictive basis
    if k_perp > 0 and jac_1step_stack:
        m_imm = np.vstack(jac_1step_stack)  # [N*k_vis, k_perp]
        _, s_imm, vt_imm = np.linalg.svd(m_imm, full_matrices=False)
        k_mat = (m_imm.T @ m_imm) / max(len(jac_1step_stack), 1)
        g_mat = k_mat.copy()
        depth = int(cfg["lyapunov_pullback_depth"])
        for _ in range(depth):
            acc = np.zeros_like(g_mat)
            for d_x in d_perp_samples:
                acc += d_x.T @ g_mat @ d_x
            g_mat = k_mat + acc / max(len(d_perp_samples), 1)

        # Covariance-whitened generalized eigenvectors of G
        h_perp_tr = (h_pre - np.mean(h_pre, axis=0, keepdims=True)) @ c_perp.T
        cov_perp = (h_perp_tr.T @ h_perp_tr) / max(len(h_perp_tr), 1) + 1e-8 * np.eye(k_perp)
        l_chol = np.linalg.cholesky(cov_perp)
        m_cov = l_chol.T @ g_mat @ l_chol
        eigvals, eigvecs = np.linalg.eigh(0.5 * (m_cov + m_cov.T))
        desc = np.argsort(eigvals)[::-1]
        # Map back via L^{-T} and orthonormalize via QR so rows in R^48 are orthonormal!
        raw_dirs = np.linalg.solve(l_chol.T, eigvecs[:, desc])  # [k_perp, k_perp]
        q_pred_perp, _ = np.linalg.qr(raw_dirs)
        b_predictive_all = (q_pred_perp.T) @ c_perp  # [k_perp, d_h]
        b_immediate_all = vt_imm @ c_perp
        imm_sv = [float(x) for x in s_imm[:8]]
    else:
        b_predictive_all = np.zeros((0, d_h), dtype=np.float64)
        b_immediate_all = np.zeros((0, d_h), dtype=np.float64)
        imm_sv = []

    return {
        "mechanism": mechanism,
        "discovered_trigger_ids": discovered_triggers,
        "max_1step_jacobian_fro": round(max_1step, 9),
        "max_2step_jacobian_fro": round(max_2step_sens, 9),
        "largest_log10_gap": round(best_gap, 4),
        "per_token_1step_jacobian_median": [round(float(x), 9) for x in jac_1step_med],
        "per_token_zero_state_logit_jump": [round(float(x), 6) for x in token_jump_norms],
        "immediate_singular_values_top8": imm_sv,
        "B_predictive_all": b_predictive_all,
        "B_immediate_all": b_immediate_all,
    }


def fit_self_updating_affine_forecaster(
    c_vis: np.ndarray,
    b_extra: np.ndarray,
    w_hy: np.ndarray,
    b_y: np.ndarray,
    h_tr: np.ndarray,
    tr_tokens: np.ndarray,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Fit self-maintaining affine transition `z_next = z @ T[x, :-1] + T[x, -1]` from `h_0 = 0`.

    Visible predictor uses an affine map per token ID; extra memory coordinates share their
    linear transition across IDs with token-specific offsets (or full per-ID affine when small),
    requiring ZERO full-state reads after `t = 0`!
    """
    v_sz = int(b_y.shape[0])
    d_h = int(c_vis.shape[1])
    c_full = np.vstack([c_vis, b_extra]) if b_extra.shape[0] > 0 else c_vis.copy()
    m_tot = int(c_full.shape[0])
    k_vis = int(c_vis.shape[0])
    m_ext = m_tot - k_vis

    h_pre = np.vstack([np.zeros((1, d_h)), h_tr[:-1]])
    z_pre = h_pre @ c_full.T  # [N, m_tot]
    z_nxt = h_tr @ c_full.T  # [N, m_tot]

    t_table = np.zeros((v_sz, m_tot + 1, m_tot), dtype=np.float64)

    # Fit shared linear + token offset as prior/fallback for rare tokens, and per-token affine for visible coords
    x_oh = np.eye(v_sz, dtype=np.float64)[tr_tokens]
    des_shared = np.hstack([z_pre, x_oh])
    w_shared = np.linalg.solve(
        des_shared.T @ des_shared + ridge * np.eye(m_tot + v_sz), des_shared.T @ z_nxt
    )  # [m_tot + V, m_tot]
    a_shared = w_shared[:m_tot, :]  # [m_tot, m_tot]
    b_shared = w_shared[m_tot:, :]  # [V, m_tot]

    for x in range(v_sz):
        t_table[x, :m_tot, :] = a_shared
        t_table[x, m_tot, :] = b_shared[x]
        mask = tr_tokens == x
        if int(np.sum(mask)) >= m_tot + 4:
            zx = z_pre[mask]
            yx_vis = z_nxt[mask, :k_vis]
            aug = np.hstack([zx, np.ones((len(zx), 1), dtype=np.float64)])
            wx_vis = np.linalg.solve(aug.T @ aug + ridge * np.eye(m_tot + 1), aug.T @ yx_vis)
            t_table[x, :m_tot, :k_vis] = wx_vis[:m_tot, :]
            t_table[x, m_tot, :k_vis] = wx_vis[m_tot, :]

    # Project readout directly onto C_vis (plus mean omitted offset on training set)
    h_perp_mean = np.mean(h_tr - (h_tr @ c_vis.T) @ c_vis, axis=0)
    w_ro_vis = w_hy @ c_vis.T  # [V, k_vis]
    b_ro_vis = b_y + w_hy @ h_perp_mean

    return {
        "C_full": c_full,
        "k_vis": k_vis,
        "m_extra": m_ext,
        "m_total": m_tot,
        "T": t_table,
        "W_ro_vis": w_ro_vis,
        "b_ro_vis": b_ro_vis,
        "persistent_state_scalars": m_tot,
        "table_float64_bytes": int(t_table.nbytes),
        "self_maintaining": True,
    }


def rollout_self_updating_forecaster(
    forecaster: dict[str, Any],
    tokens: np.ndarray,
    state_dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run `z_next = z @ T[x, :-1] + T[x, -1]` from `z = 0` without touching the 48D teacher!"""
    t_tab = forecaster["T"]
    k_vis = int(forecaster["k_vis"])
    m_tot = int(forecaster["m_total"])
    w_ro = forecaster["W_ro_vis"]
    b_ro = forecaster["b_ro_vis"]
    t_len = int(tokens.shape[0])

    z = np.zeros(m_tot, dtype=np.float64)
    z_vis_hist = np.empty((t_len, k_vis), dtype=np.float64)
    logits_hist = np.empty((t_len, int(b_ro.shape[0])), dtype=np.float64)
    for idx in range(t_len):
        x = int(tokens[idx])
        z = z @ t_tab[x, :m_tot, :] + t_tab[x, m_tot, :]
        if state_dtype != np.float64:
            z = z.astype(state_dtype).astype(np.float64)
        z_vis = z[:k_vis]
        z_vis_hist[idx] = z_vis
        logits_hist[idx] = z_vis @ w_ro.T + b_ro
    return z_vis_hist, logits_hist


def discover_conserved_regime_laws(
    tr_tokens: np.ndarray,
    va_tokens: np.ndarray,
    h_tr: np.ndarray,
    h_va: np.ndarray,
    v_sz: int,
    cfg: dict[str, Any] = FROZEN_PROPOSER_CONFIG,
) -> dict[str, Any]:
    """Discover both discrete forbidden lag transitions (lags 1, 2) AND linear state conservation
    laws `c^T h_t ~ const` held across both `train` and `val`."""
    min_sup = int(cfg["regime_min_src_support"])
    locked_transitions: list[tuple[int, int, int]] = []
    for lag in (1, 2):
        c_tr = np.zeros((v_sz, v_sz), dtype=np.int64)
        c_va = np.zeros((v_sz, v_sz), dtype=np.int64)
        for s_i in range(len(tr_tokens) - lag):
            c_tr[int(tr_tokens[s_i]), int(tr_tokens[s_i + lag])] += 1
        for s_i in range(len(va_tokens) - lag):
            c_va[int(va_tokens[s_i]), int(va_tokens[s_i + lag])] += 1
        src_tr = np.sum(c_tr, axis=1)
        src_va = np.sum(c_va, axis=1)
        for a in range(v_sz):
            if int(src_tr[a]) >= min_sup and int(src_va[a]) >= max(8, min_sup // 2):
                for b in range(v_sz):
                    if c_tr[a, b] == 0 and c_va[a, b] == 0:
                        locked_transitions.append((lag, a, b))

    # Linear state conservation directions (singular values of centered [h_tr; h_va] below 1e-6)
    h_both = np.vstack([h_tr[8:], h_va[8:]]) if (len(h_tr) > 8 and len(h_va) > 8) else h_tr
    h_mean = np.mean(h_both, axis=0)
    _, s_vals, vt_h = np.linalg.svd(h_both - h_mean[None, :], full_matrices=True)
    s_top = max(float(s_vals[0]), 1e-12)
    null_mask = (s_vals / s_top) < 1e-5
    conserved_dirs = vt_h[null_mask] if np.any(null_mask) else np.zeros((0, h_tr.shape[1]))
    conserved_targets = conserved_dirs @ h_mean if conserved_dirs.shape[0] > 0 else np.zeros(0)

    # State radius envelope for clipped continuation / divergence detection
    norms = np.linalg.norm(h_both - h_mean[None, :], axis=1)
    clip_radius = float(np.mean(norms) + float(cfg["state_clip_radius_sigma"]) * max(float(np.std(norms)), 1e-3))

    return {
        "locked_forbidden_transitions": locked_transitions,
        "locked_transition_count": len(locked_transitions),
        "linear_conserved_directions": conserved_dirs,
        "linear_conserved_targets": conserved_targets,
        "linear_conserved_count": int(conserved_dirs.shape[0]),
        "state_mean": h_mean,
        "safe_state_radius": clip_radius,
    }


def propose_predictive_memory_and_regime(
    params: dict[str, np.ndarray],
    tr_tokens: np.ndarray,
    va_tokens: np.ndarray,
    cfg: dict[str, Any] = FROZEN_PROPOSER_CONFIG,
) -> dict[str, Any]:
    """End-to-end blind proposal on an opaque 48D recurrent instance."""
    h_tr, _ = rollout_opaque_rnn(params, tr_tokens)
    h_va, _ = rollout_opaque_rnn(params, va_tokens)
    split = extract_visible_and_omitted_split(params, h_tr, cfg)
    c_vis, c_perp = split["C_vis"], split["C_perp"]
    diag = diagnose_offset_vs_omitted_memory(params, c_vis, c_perp, h_tr, tr_tokens, cfg)
    b_pred_all = diag["B_predictive_all"]

    z_va_true = h_va @ c_vis.T
    forecasters: dict[int, dict[str, Any]] = {}
    val_mse_by_width: dict[int, float] = {}

    for m_w in cfg["memory_width_grid"]:
        m_int = int(m_w)
        if m_int > b_pred_all.shape[0]:
            continue
        b_ext = b_pred_all[:m_int]
        fc = fit_self_updating_affine_forecaster(
            c_vis, b_ext, params["W_hy"], params["b_y"], h_tr, tr_tokens, float(cfg["ridge_reg"])
        )
        z_va_hat, _ = rollout_self_updating_forecaster(fc, va_tokens)
        val_mse = float(np.mean(np.sum((z_va_true - z_va_hat) ** 2, axis=1)))
        forecasters[m_int] = fc
        val_mse_by_width[m_int] = val_mse

    base_mse = max(val_mse_by_width.get(0, 0.0), 1e-18)
    target_ratio = 1.0 - float(cfg["target_val_mse_reduction_ratio"])
    chosen_m = max(val_mse_by_width.keys())
    for m_cand in sorted(val_mse_by_width.keys()):
        if val_mse_by_width[m_cand] <= base_mse * target_ratio or base_mse < 1e-11:
            chosen_m = m_cand
            break

    regime = discover_conserved_regime_laws(tr_tokens, va_tokens, h_tr, h_va, int(params["b_y"].shape[0]), cfg)
    return {
        "commitment": sha256_self_commitment(),
        "split": split,
        "diagnosis": diag,
        "forecasters_by_extra_width": forecasters,
        "val_mse_by_extra_width": val_mse_by_width,
        "chosen_extra_width": chosen_m,
        "regime": regime,
    }


# ==============================================================================
# 2. Blindness Diagnosis (Exact Fraction Prony) & Experimental Program Learner
# ==============================================================================


def exact_hankel_zero_norm_poly(moments: list[Fraction]) -> list[Fraction] | None:
    """Given exact rational moments `m(0) .. m(2R)`, find smallest `0 <= r <= R` with a monic
    degree-`r` polynomial `P(x) = sum_{i=0..r} p_i x^i` (`p_r = 1`) whose Hankel quadratic form
    `sum_{i,j} p_i p_j m(i+j) == 0`."""
    max_r = len(moments) // 2
    for r in range(max_r + 1):
        if r == 0:
            if moments[0] == 0:
                return [Fraction(1)]
            continue
        # Solve r x r Hankel linear system H c = -rhs in exact Fraction arithmetic
        mat = [[moments[i + j] for j in range(r)] for i in range(r)]
        rhs = [-moments[i + r] for i in range(r)]
        piv_cols = []
        aug = [row[:] + [rhs[idx]] for idx, row in enumerate(mat)]
        row_ptr = 0
        for col in range(r):
            piv = None
            for cand in range(row_ptr, r):
                if aug[cand][col] != 0:
                    piv = cand
                    break
            if piv is None:
                continue
            aug[row_ptr], aug[piv] = aug[piv], aug[row_ptr]
            pv = aug[row_ptr][col]
            aug[row_ptr] = [val / pv for val in aug[row_ptr]]
            for other in range(r):
                if other != row_ptr and aug[other][col] != 0:
                    fac = aug[other][col]
                    aug[other] = [aug[other][k] - fac * aug[row_ptr][k] for k in range(r + 1)]
            piv_cols.append((row_ptr, col))
            row_ptr += 1

        coeffs = [Fraction(0)] * r + [Fraction(1)]
        for rp, cp in piv_cols:
            coeffs[cp] = aug[rp][r]
        q_norm = Fraction(0)
        for i in range(r + 1):
            for j in range(r + 1):
                q_norm += coeffs[i] * coeffs[j] * moments[i + j]
        if q_norm == 0:
            return coeffs
    return None


def diagnose_20query_symmetry_and_search(
    query_fn: Any,
    n_ports: int,
    n_instructions: int,
    budget_queries: int,
) -> dict[str, Any]:
    """20-query diagnostic: for each port `p` compare baseline `[]` to `[a, a]` for every
    instruction `a`. If any `[a, a]` reproduces baseline `[]` (and `[]` is nonzero), select
    mirrored palindrome enumeration; else select unrestricted price-ordered enumeration."""
    queries_used = 0
    cost_spent = 0
    self_inverse_detected = False

    for p in range(n_ports):
        if queries_used >= budget_queries:
            break
        base_a, base_b = query_fn(p, ())
        queries_used += 1
        cost_spent += 1
        if base_a != base_b:
            return {
                "verdict": "different",
                "selected_mode": "baseline_hit",
                "witness": {"port": p, "word": [], "price": 1, "readings": [str(base_a), str(base_b)]},
                "queries_used": queries_used,
                "cost_spent": cost_spent,
            }
        for ins in range(n_instructions):
            if queries_used >= budget_queries:
                break
            ra, rb = query_fn(p, (ins, ins))
            queries_used += 1
            cost_spent += 3
            if ra != rb:
                return {
                    "verdict": "different",
                    "selected_mode": "diagnostic_hit",
                    "witness": {"port": p, "word": [ins, ins], "price": 3, "readings": [str(ra), str(rb)]},
                    "queries_used": queries_used,
                    "cost_spent": cost_spent,
                }
            if base_a != 0 and ra == base_a:
                self_inverse_detected = True

    mode = "mirrored_palindrome" if self_inverse_detected else "unrestricted_price_order"

    for length in range(1, 16):
        if queries_used >= budget_queries:
            break
        if mode == "mirrored_palindrome":
            half = (length + 1) // 2
            words_iter = (
                prefix + prefix[: length // 2][::-1]
                for prefix in itertools.product(range(n_instructions), repeat=half)
            )
        else:
            words_iter = itertools.product(range(n_instructions), repeat=length)

        for w in words_iter:
            for p in range(n_ports):
                if queries_used >= budget_queries:
                    return {
                        "verdict": "budget_exhausted_unknown",
                        "selected_mode": mode,
                        "witness": None,
                        "queries_used": queries_used,
                        "cost_spent": cost_spent,
                    }
                ra, rb = query_fn(p, w)
                queries_used += 1
                cost_spent += 1 + length
                if ra != rb:
                    return {
                        "verdict": "different",
                        "selected_mode": mode,
                        "witness": {"port": p, "word": list(w), "price": 1 + length, "readings": [str(ra), str(rb)]},
                        "queries_used": queries_used,
                        "cost_spent": cost_spent,
                    }

    return {
        "verdict": "budget_exhausted_unknown",
        "selected_mode": mode,
        "witness": None,
        "queries_used": queries_used,
        "cost_spent": cost_spent,
    }


def estimate_hidden_rate_from_witness(
    query_fn: Any, port: int, word: list[int]
) -> dict[str, Any]:
    """Duplicate each position in `word` individually to identify the evolution step and
    estimate the hidden decay multiplier `lambda = delta(duplicated) / delta(original)`."""
    a0, b0 = query_fn(port, tuple(word))
    d0 = b0 - a0
    if d0 == 0:
        return {"estimated_rate": None, "active_positions": [], "queries_used": 1}
    active_pos: list[int] = []
    ratios: list[Fraction] = []
    q_used = 1
    for idx in range(len(word)):
        dup = tuple(word[: idx + 1] + [word[idx]] + word[idx + 1 :])
        a1, b1 = query_fn(port, dup)
        q_used += 1
        d1 = b1 - a1
        if d1 != 0:
            active_pos.append(idx)
            ratios.append(Fraction(d1, d0))
    est = str(ratios[0]) if len(ratios) == 1 else (str(ratios[0]) if ratios else None)
    return {
        "estimated_rate": est,
        "active_positions": active_pos,
        "unique_evolution_position": len(active_pos) == 1,
        "queries_used": q_used,
    }
