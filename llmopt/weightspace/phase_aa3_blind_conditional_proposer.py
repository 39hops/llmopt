"""Phase AA3 — Isolated Blind Conditional Information, Regime & Switching Proposer.

Blinding & isolation contract:
  - Uses Python stdlib + `numpy` ONLY (`0` imports from `llmopt`, `scipy`, or `torch`).
  - Executable under `python -I` against an isolated directory of opaque `.npz` files
    containing ONLY model weight arrays (`W_lin..b_y`), `train_tokens`, and `val_tokens`.
  - Receives ZERO test tokens, ZERO exception/delimiter symbol lists, ZERO grammar or
    phase-invariant hints, and ZERO planted subspace transforms.
  - Frozen (SHA-256 committed) BEFORE drawing the fresh blinded confirmation controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

D_HIDDEN = 48
D_QUAD = 16
PARAM_KEYS = (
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    z = logits - m
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


def _softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(logits))


def step_full_48d(params: dict[str, np.ndarray], h: np.ndarray, tok: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-step exact 48D model update + 24D readout (20,960 FLOPs/step)."""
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


def forward_full_48d(
    params: dict[str, np.ndarray],
    tokens: np.ndarray,
    h0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = int(tokens.shape[0])
    v_size = int(params["b_y"].shape[0])
    h = np.zeros(D_HIDDEN, dtype=np.float64) if h0 is None else h0.astype(np.float64).copy()
    h_seq = np.empty((t_len, D_HIDDEN), dtype=np.float64)
    logits_seq = np.empty((t_len, v_size), dtype=np.float64)
    for t in range(t_len):
        h, lg = step_full_48d(params, h, int(tokens[t]))
        h_seq[t] = h
        logits_seq[t] = lg
    return h_seq, logits_seq


def full_step_flops(v_size: int = 24) -> int:
    # W_q1 (16*48*2) + W_q2 (16*48*2) + mul/add (32) + W_hh (48*48*2) + W_nl (48*48*2)
    # + W_lin (48*48*2) + W_qout (48*16*2) + vec adds/tanh (~48*8) + W_hy (v*48*2)
    return 20960 if v_size == 24 else (18656 + 2 * v_size * D_HIDDEN)


def extract_readout_preserving_basis(
    params: dict[str, np.ndarray],
    h_train: np.ndarray,
    max_k: int = 8,
) -> dict[str, Any]:
    """Build orthonormal visible basis `C_vis` (`k_vis x 48`) and complement `C_perp`.

    Fixes the AA0 basis-stacking defect: when centered readout `W_hy` has low numerical
    rank `k_ro < max_k` (e.g. a 2D readout plane), `C_vis` preserves the exact readout
    subspace WITHOUT rotating it into trajectory nuisance directions!
    """
    w_hy = params["W_hy"].astype(np.float64)
    w_hy_centered = w_hy - np.mean(w_hy, axis=0, keepdims=True)
    _, s_ro, vt_ro = np.linalg.svd(w_hy_centered, full_matrices=True)
    s0 = max(float(s_ro[0]), 1e-15)
    k_ro = int(np.sum((s_ro / s0) > 1e-3))

    if 1 <= k_ro < max_k:
        c_vis = vt_ro[:k_ro].copy()
        c_perp = vt_ro[k_ro:].copy()
        mode = "exact_low_rank_readout_plane"
    else:
        # Output-sensitivity-weighted trajectory SVD so selected coordinates carry both energy & logit leverage
        h_c = h_train - np.mean(h_train, axis=0, keepdims=True)
        # Weight state covariance by (I + ||W_hy||_col) via joint observability-trajectory Gramian
        obs_op = w_hy_centered / max(float(np.linalg.norm(w_hy_centered, "fro")), 1e-12)
        traj_op = h_c / max(float(np.linalg.norm(h_c, "fro")), 1e-12)
        joint = np.vstack([1.25 * obs_op, traj_op])
        _, _, vt = np.linalg.svd(joint, full_matrices=True)
        k_use = min(max_k, D_HIDDEN)
        c_vis = vt[:k_use].copy()
        c_perp = vt[k_use:].copy()
        mode = "output_weighted_trajectory_svd"

    h_c_all = h_train - np.mean(h_train, axis=0, keepdims=True)
    total_e = max(float(np.sum(h_c_all * h_c_all)), 1e-12)
    vis_e = float(np.sum((h_c_all @ c_vis.T) ** 2))
    energy_share = vis_e / total_e

    return {
        "C_vis": c_vis,
        "C_perp": c_perp,
        "k_vis": int(c_vis.shape[0]),
        "readout_numerical_rank": k_ro,
        "visible_energy_share": round(energy_share, 6),
        "basis_mode": mode,
    }


def detect_conditional_omitted_state_requirements(
    params: dict[str, np.ndarray],
    c_vis: np.ndarray,
    c_perp: np.ndarray,
    h_train: np.ndarray,
    train_tokens: np.ndarray,
    h_val: np.ndarray,
    val_tokens: np.ndarray,
) -> dict[str, Any]:
    """Rank all symbols WITHOUT any delimiter mask along three separate axes:
      1. Structural linear+token residual in `C_vis`
      2. Reachable-history omitted-state variation (holding `(z_t, x)` fixed, swapping reachable `h_perp`)
      3. Controlled orthogonal intervention variation + local omitted-state Jacobian `||d z^+ / d h_perp||_F`

    Separates:
      - `EXACT_CLOSED` (zero residual & zero omitted-state sensitivity on all symbols)
      - `FAKE_MEMORYLESS_OFFSET` (large structural jump on specific symbols, ZERO omitted-state sensitivity)
      - `TRUE_OMITTED_STATE_GATE` (clean regular symbols, spiked omitted-state sensitivity on discovered triggers)
      - `DENSE_COUPLED` (broad omitted-state coupling across most symbols)
    """
    v_size = int(params["b_y"].shape[0])
    k_vis = int(c_vis.shape[0])
    k_perp = int(c_perp.shape[0])

    # Pre-states h_{t-1} driving token[t] -> h_t
    h_pre_tr = np.vstack([np.zeros((1, D_HIDDEN)), h_train[:-1]])
    z_pre_tr = h_pre_tr @ c_vis.T
    z_nxt_tr = h_train @ c_vis.T

    h_pre_va = np.vstack([np.zeros((1, D_HIDDEN)), h_val[:-1]])
    z_pre_va = h_pre_va @ c_vis.T
    z_nxt_va = h_val @ c_vis.T

    # Structural linear projection in C_vis (including zero-state tanh baseline W_nl @ tanh(b_h)!)
    a_struct = c_vis @ params["W_lin"] @ c_vis.T
    u_struct = c_vis @ params["U_xh"]  # [k_vis, V]
    b_struct = c_vis @ (params["b_lin"] + params["W_nl"] @ np.tanh(params["b_h"]))

    # Fitted VAR(1) + per-token offset table on train_tokens
    # z_{t} ~ A_fit z_{t-1} + U_fit[:, x_t]
    x_onehot_tr = np.eye(v_size, dtype=np.float64)[train_tokens]
    design_tr = np.hstack([z_pre_tr, x_onehot_tr])
    reg = 1e-6 * np.eye(k_vis + v_size, dtype=np.float64)
    w_var1 = np.linalg.solve(design_tr.T @ design_tr + reg, design_tr.T @ z_nxt_tr)  # [k_vis + V, k_vis]

    design_va = np.hstack([z_pre_va, np.eye(v_size, dtype=np.float64)[val_tokens]])
    pred_fit_va = design_va @ w_var1
    pred_struct_va = (z_pre_va @ a_struct.T) + u_struct[:, val_tokens].T + b_struct[None, :]

    res_struct_va = np.linalg.norm(z_nxt_va - pred_struct_va, axis=1)
    res_fit_va = np.linalg.norm(z_nxt_va - pred_fit_va, axis=1)

    # Sample reachable omitted histories from validation trajectory & controlled orthogonal perturbations
    rng = np.random.default_rng(20261221)
    n_anchor = min(48, len(h_pre_va))
    anchor_idx = np.linspace(16, len(h_pre_va) - 1, n_anchor, dtype=int)
    n_swap = min(24, len(h_pre_va))
    swap_idx = np.linspace(8, len(h_pre_va) - 1, n_swap, dtype=int)
    reachable_h_perp = h_pre_va[swap_idx] @ c_perp.T  # [n_swap, k_perp]
    perp_std_scale = float(np.std(reachable_h_perp)) if k_perp > 0 else 0.0
    ctrl_dirs = rng.standard_normal((16, k_perp))
    if k_perp > 0:
        ctrl_dirs /= np.maximum(np.linalg.norm(ctrl_dirs, axis=1, keepdims=True), 1e-12)
        ctrl_deltas = ctrl_dirs * max(perp_std_scale * math.sqrt(k_perp), 0.25)
    else:
        ctrl_deltas = np.zeros((16, 0))

    per_token: list[dict[str, Any]] = []
    jac_rows_for_triggers: list[tuple[int, float, np.ndarray]] = []

    for tok in range(v_size):
        mask = val_tokens == tok
        struct_med = float(np.median(res_struct_va[mask])) if np.any(mask) else 0.0
        fit_med = float(np.median(res_fit_va[mask])) if np.any(mask) else 0.0

        reach_vars: list[float] = []
        ctrl_vars: list[float] = []
        jac_norms: list[float] = []
        tok_jac_acc = np.zeros((k_vis, D_HIDDEN), dtype=np.float64)

        if k_perp > 0:
            for a_i in anchor_idx[:24]:
                z_a = z_pre_va[a_i]
                h_vis_part = c_vis.T @ z_a
                h_perp_base = c_perp @ h_pre_va[a_i]

                # (B1) Hold (z_a, tok) fixed, vary h_perp across actual reachable trajectories!
                z_outs_reach = np.empty((n_swap, k_vis), dtype=np.float64)
                for s_i in range(n_swap):
                    h_mix = h_vis_part + c_perp.T @ reachable_h_perp[s_i]
                    h_nx, _ = step_full_48d(params, h_mix, tok)
                    z_outs_reach[s_i] = c_vis @ h_nx
                reach_spread = float(np.sqrt(np.sum(np.var(z_outs_reach, axis=0))))
                reach_vars.append(reach_spread)

                # (B2) Hold (z_a, tok) fixed, apply controlled orthogonal interventions in span(C_perp)
                z_outs_ctrl = np.empty((len(ctrl_deltas), k_vis), dtype=np.float64)
                for c_i in range(len(ctrl_deltas)):
                    h_ctrl = h_vis_part + c_perp.T @ (h_perp_base + ctrl_deltas[c_i])
                    h_nx, _ = step_full_48d(params, h_ctrl, tok)
                    z_outs_ctrl[c_i] = c_vis @ h_nx
                ctrl_vars.append(float(np.sqrt(np.sum(np.var(z_outs_ctrl, axis=0)))))

                # Analytic local Jacobian d(C_vis F(h, tok)) / d h_perp at h_pre_va[a_i]
                h_cur = h_pre_va[a_i]
                pre = params["W_hh"] @ h_cur + params["W_xh"][:, tok] + params["b_h"]
                sech2 = 1.0 - np.tanh(pre) ** 2
                q1_h = params["W_q1"] @ h_cur
                q2_h = params["W_q2"] @ h_cur + params["V_q2"][:, tok]
                j_quad = params["W_qout"] @ (
                    (q2_h[:, None] * params["W_q1"]) + (q1_h[:, None] * params["W_q2"])
                )
                j_full = params["W_lin"] + (params["W_nl"] * sech2[None, :]) @ params["W_hh"] + j_quad
                j_vis_full = c_vis @ j_full
                j_vis_perp = j_vis_full @ c_perp.T
                jac_norms.append(float(np.linalg.norm(j_vis_perp, "fro")))
                tok_jac_acc += np.abs(j_vis_full)
                _ = tok_jac_acc
                # Accumulate signed right-space directions via J^T J
                jac_rows_for_triggers.append((tok, reach_spread, j_vis_full @ (c_perp.T @ c_perp)))

        reach_med = float(np.median(reach_vars)) if reach_vars else 0.0
        ctrl_med = float(np.median(ctrl_vars)) if ctrl_vars else 0.0
        jac_med = float(np.median(jac_norms)) if jac_norms else 0.0
        per_token.append(
            {
                "token_id": tok,
                "val_count": int(np.sum(mask)),
                "structural_residual_median": round(struct_med, 9),
                "fitted_var1_residual_median": round(fit_med, 9),
                "reachable_omitted_state_spread": round(reach_med, 9),
                "controlled_omitted_state_spread": round(ctrl_med, 9),
                "local_omitted_jacobian_fro_median": round(jac_med, 9),
            }
        )

    reach_arr = np.array([r["reachable_omitted_state_spread"] for r in per_token], dtype=np.float64)
    ctrl_arr = np.array([r["controlled_omitted_state_spread"] for r in per_token], dtype=np.float64)
    struct_arr = np.array([r["structural_residual_median"] for r in per_token], dtype=np.float64)
    fit_arr = np.array([r["fitted_var1_residual_median"] for r in per_token], dtype=np.float64)

    # Unsupervised outlier split without any target count or mask:
    # Base floor from lower half of symbols
    base_reach = max(float(np.median(np.sort(reach_arr)[: max(v_size // 2, 1)])), 1e-12)
    base_ctrl = max(float(np.median(np.sort(ctrl_arr)[: max(v_size // 2, 1)])), 1e-12)
    base_struct = max(float(np.median(np.sort(struct_arr)[: max(v_size // 2, 1)])), 1e-12)

    # Discovered omitted-history trigger symbols: large reachable OR controlled omitted-state spread
    omitted_trigger_ids = [
        int(t)
        for t in range(v_size)
        if (
            (reach_arr[t] > max(20.0 * base_reach, 3e-4) or ctrl_arr[t] > max(20.0 * base_ctrl, 3e-4))
            and base_reach < 5e-3
        )
    ]
    # Discovered memoryless nonlinear-offset symbols: large structural jump, negligible omitted-state spread!
    memoryless_jump_ids = [
        int(t)
        for t in range(v_size)
        if (
            struct_arr[t] > max(20.0 * base_struct, 5e-3)
            and reach_arr[t] < 1e-6
            and ctrl_arr[t] < 1e-6
        )
    ]

    if float(np.max(reach_arr)) < 1e-6 and float(np.max(ctrl_arr)) < 1e-6:
        if len(memoryless_jump_ids) > 0 and float(np.max(fit_arr)) < 1e-4:
            regime_class = "FAKE_MEMORYLESS_NONLINEAR_OFFSET"
        elif float(np.max(fit_arr)) < 1e-6:
            regime_class = "EXACT_CLOSED_SUBSPACE"
        else:
            regime_class = "CLOSED_NONLINEAR_SUBSPACE"
    elif 1 <= len(omitted_trigger_ids) <= (v_size // 2):
        regime_class = "TRUE_CONDITIONAL_OMITTED_STATE_GATE"
    else:
        regime_class = "DENSE_OMITTED_STATE_COUPLING"

    # Extract predictive auxiliary subspace `C_aux` (gate read directions + 1-step Krylov predecessors)
    c_aux = np.zeros((0, D_HIDDEN), dtype=np.float64)
    if regime_class == "TRUE_CONDITIONAL_OMITTED_STATE_GATE":
        trig_set = set(omitted_trigger_ids)
        j_stack = np.vstack([row[2] for row in jac_rows_for_triggers if row[0] in trig_set])
        _, s_j, vt_j = np.linalg.svd(j_stack, full_matrices=False)
        k_gate = int(min(6, np.sum((s_j / max(float(s_j[0]), 1e-15)) > 1e-2)))
        k_gate = max(k_gate, 2)
        g_dirs = vt_j[:k_gate]
        # Add 1-step linearized pullback g_dirs @ (W_lin + 0.5 * W_nl @ W_hh) projected to C_perp
        w_eff = params["W_lin"] + 0.5 * (params["W_nl"] @ params["W_hh"])
        krylov = np.vstack([g_dirs, g_dirs @ w_eff])
        # Orthogonalize against C_vis
        krylov_perp = krylov - (krylov @ c_vis.T) @ c_vis
        _, s_k, vt_k = np.linalg.svd(krylov_perp, full_matrices=False)
        k_aux_use = min(8, int(np.sum(s_k > 1e-6)))
        c_aux = vt_k[:k_aux_use].copy()

    ranking_by_omitted = [
        r["token_id"]
        for r in sorted(
            per_token,
            key=lambda x: (x["reachable_omitted_state_spread"] + x["controlled_omitted_state_spread"]),
            reverse=True,
        )
    ]

    return {
        "conditional_class": regime_class,
        "discovered_omitted_trigger_tokens": omitted_trigger_ids,
        "discovered_memoryless_offset_tokens": memoryless_jump_ids,
        "unsupervised_token_ranking_by_omitted_spread": ranking_by_omitted,
        "baseline_regular_omitted_spread": round(base_reach, 10),
        "max_omitted_spread": round(float(np.max(reach_arr)), 9),
        "predictive_aux_dim": int(c_aux.shape[0]),
        "C_aux": c_aux,
        "w_var1": w_var1,
        "per_token_diagnostics": per_token,
    }


def detect_conserved_input_regime_invariants(
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    v_size: int,
) -> dict[str, Any]:
    """Automatically discover conserved transition / bipartite parity invariants from
    `train_tokens` + `val_tokens` ALONE without any grammar, digit, operator, or bracket hints!

    Looks for statistically locked forbidden transitions `(lag, u, v)` where:
      - `count_train(u ->_lag v) == 0` AND `count_val(u ->_lag v) == 0`
      - Marginal expectation in train `count(u) * count(v) / N >= 14.0` (`e^-14 < 1e-6`)
      - Token `u` also belongs to a bipartite / complementary support split where another
        frequent token `u'` DOES transition to `v` frequently (`>= 15` times) while avoiding
        `u`'s own frequent targets (`>= 15` times)! This distinguishes a conserved parity/phase
        regime lock from universal syntax rules or accidental rare prose bigrams.
    """
    n_tr = len(train_tokens)
    n_va = len(val_tokens)
    marg_tr = np.bincount(train_tokens, minlength=v_size).astype(np.float64)

    locked_forbidden: list[tuple[int, int, int]] = []
    bipartite_locks: list[dict[str, Any]] = []

    # Precompute lag-1 predecessor sets & successor sets to distinguish a state/parity split
    # within the SAME syntactic slot (e.g. two symbols sharing predecessors & common successors
    # yet partitioning another successor group) from unrelated parts of speech (e.g. filler vs bracket)!
    c_tr_lag1 = np.zeros((v_size, v_size), dtype=np.int64)
    if n_tr > 1:
        np.add.at(c_tr_lag1, (train_tokens[:-1], train_tokens[1:]), 1)
    pred_sets = [{int(p) for p in range(v_size) if c_tr_lag1[p, u] >= 3} for u in range(v_size)]
    succ_sets = [{int(s) for s in range(v_size) if c_tr_lag1[u, s] >= 5} for u in range(v_size)]

    for lag in (1, 2, 3):
        if n_tr <= lag or n_va <= lag:
            continue
        c_tr = np.zeros((v_size, v_size), dtype=np.int64)
        np.add.at(c_tr, (train_tokens[:-lag], train_tokens[lag:]), 1)
        c_va = np.zeros((v_size, v_size), dtype=np.int64)
        np.add.at(c_va, (val_tokens[:-lag], val_tokens[lag:]), 1)

        # Check complementary bipartite parity blocks (u1, u2) x (v1, v2) within same syntactic slot
        seen_forb: set[tuple[int, int]] = set()
        for u1 in range(v_size):
            if marg_tr[u1] < 40:
                continue
            for u2 in range(u1 + 1, v_size):
                if marg_tr[u2] < 40:
                    continue
                p_union = len(pred_sets[u1] | pred_sets[u2])
                pred_jacc = len(pred_sets[u1] & pred_sets[u2]) / max(p_union, 1)
                common_succ = len(succ_sets[u1] & succ_sets[u2])
                if pred_jacc < 0.70 or common_succ < 1:
                    continue
                # Tokens reachable by u1 ONLY vs u2 ONLY in BOTH train and val
                u1_only = [
                    v
                    for v in range(v_size)
                    if c_tr[u1, v] >= 12
                    and c_tr[u2, v] == 0
                    and c_va[u2, v] == 0
                    and (marg_tr[u2] * marg_tr[v] / n_tr) >= 6.0
                ]
                u2_only = [
                    v
                    for v in range(v_size)
                    if c_tr[u2, v] >= 12
                    and c_tr[u1, v] == 0
                    and c_va[u1, v] == 0
                    and (marg_tr[u1] * marg_tr[v] / n_tr) >= 6.0
                ]
                if u1_only and u2_only:
                    bipartite_locks.append(
                        {
                            "lag": lag,
                            "left_pair": [int(u1), int(u2)],
                            "u1_allowed_u2_forbidden": [int(v) for v in u1_only],
                            "u2_allowed_u1_forbidden": [int(v) for v in u2_only],
                        }
                    )
                    for v in u1_only:
                        seen_forb.add((u2, v))
                    for v in u2_only:
                        seen_forb.add((u1, v))
        for u, v in sorted(seen_forb):
            locked_forbidden.append((lag, int(u), int(v)))

    # Calibrate violation count on val_tokens (must be 0 by construction, establishing 0% val alarm rate)
    val_violations = count_regime_violations(val_tokens, locked_forbidden)
    return {
        "has_conserved_regime_lock": len(locked_forbidden) > 0,
        "locked_forbidden_transitions_count": len(locked_forbidden),
        "locked_forbidden_transitions": [
            {"lag": lag, "src": u, "dst": v} for (lag, u, v) in locked_forbidden
        ],
        "bipartite_parity_locks": bipartite_locks,
        "val_calibration_violations": val_violations["total_violations"],
    }


def count_regime_violations(
    tokens: np.ndarray,
    locked_forbidden: list[tuple[int, int, int]],
) -> dict[str, Any]:
    forb_by_lag: dict[int, set[tuple[int, int]]] = {}
    for lag, u, v in locked_forbidden:
        forb_by_lag.setdefault(lag, set()).add((u, v))
    first_violation_step: int | None = None
    total = 0
    per_step_alarm = np.zeros(len(tokens), dtype=bool)
    for t in range(len(tokens)):
        tok_t = int(tokens[t])
        for lag, pairs in forb_by_lag.items():
            if t >= lag and (int(tokens[t - lag]), tok_t) in pairs:
                total += 1
                per_step_alarm[t] = True
                if first_violation_step is None:
                    first_violation_step = t
    return {
        "total_violations": total,
        "first_violation_step_zero_based": first_violation_step,
        "per_step_alarm": per_step_alarm,
    }


def _quad_features(z: np.ndarray, tok: int, v_size: int) -> np.ndarray:
    k = len(z)
    x = np.zeros(v_size, dtype=np.float64)
    x[tok] = 1.0
    triu_i, triu_j = np.triu_indices(k)
    zz = z[triu_i] * z[triu_j]
    zx = np.outer(z, x).ravel()
    return np.concatenate([[1.0], z, x, zz, zx])


def _quad_features_batch(z_mat: np.ndarray, tokens: np.ndarray, v_size: int) -> np.ndarray:
    n_s, k = z_mat.shape
    x_oh = np.eye(v_size, dtype=np.float64)[tokens]
    triu_i, triu_j = np.triu_indices(k)
    zz = z_mat[:, triu_i] * z_mat[:, triu_j]
    zx = (z_mat[:, :, None] * x_oh[:, None, :]).reshape(n_s, k * v_size)
    return np.hstack([np.ones((n_s, 1)), z_mat, x_oh, zz, zx])


def fit_and_certify_reduced_models(
    params: dict[str, np.ndarray],
    c_vis: np.ndarray,
    h_train: np.ndarray,
    train_tokens: np.ndarray,
    h_val: np.ndarray,
    val_tokens: np.ndarray,
) -> dict[str, Any]:
    """Fit linear `VAR(1)` and degree-2 polynomial dynamics on the SAME visible basis `C_vis`,
    and calibrate validation-only stability boundaries (`R_stab_norm`, `R_innov_max`, spectral radius)."""
    v_size = int(params["b_y"].shape[0])
    k = int(c_vis.shape[0])

    z_pre_tr = np.vstack([np.zeros((1, k)), (h_train[:-1] @ c_vis.T)])
    z_nxt_tr = h_train @ c_vis.T
    h_val_logits = h_val @ params["W_hy"].T + params["b_y"][None, :]

    # Reduced readout W_hy_z, b_y_z fitted on train (exact when W_hy lies in span(C_vis))
    z_tr_aug = np.hstack([z_nxt_tr, np.ones((len(z_nxt_tr), 1))])
    logits_tr = h_train @ params["W_hy"].T + params["b_y"][None, :]
    ro_sol = np.linalg.solve(
        z_tr_aug.T @ z_tr_aug + 1e-8 * np.eye(k + 1),
        z_tr_aug.T @ logits_tr,
    )
    r_z = ro_sol[:k].T  # [V, k]
    b_z = ro_sol[k]  # [V]

    # 1. Linear VAR(1) + token table
    x_tr = np.eye(v_size, dtype=np.float64)[train_tokens]
    d_lin = np.hstack([z_pre_tr, x_tr])
    w_lin_red = np.linalg.solve(d_lin.T @ d_lin + 1e-4 * np.eye(k + v_size), d_lin.T @ z_nxt_tr)
    a_var1 = w_lin_red[:k].T  # [k, k]
    u_var1 = w_lin_red[k:].T  # [k, V]
    rho_var1 = float(np.max(np.abs(np.linalg.eigvals(a_var1))))

    # 2. Quadratic degree-2 ridge on the exact same basis
    d_quad = _quad_features_batch(z_pre_tr, train_tokens, v_size)
    n_f = d_quad.shape[1]
    reg_q = 1e-2 * np.eye(n_f, dtype=np.float64)
    reg_q[0, 0] = 1e-8
    w_quad_red = np.linalg.solve(d_quad.T @ d_quad + reg_q, d_quad.T @ z_nxt_tr)  # [n_f, k]

    # Open-loop rollout on VALIDATION ONLY to calibrate stability boundaries & model selection
    z_v_lin = np.zeros(k, dtype=np.float64)
    z_v_quad = np.zeros(k, dtype=np.float64)
    val_norms_quad: list[float] = []
    val_diffs_lin_quad: list[float] = []
    logits_v_lin = np.empty((len(val_tokens), v_size), dtype=np.float64)
    logits_v_quad = np.empty((len(val_tokens), v_size), dtype=np.float64)
    quad_val_clipped = False

    for t in range(len(val_tokens)):
        tok = int(val_tokens[t])
        z_v_lin = a_var1 @ z_v_lin + u_var1[:, tok]
        qf = _quad_features(z_v_quad, tok, v_size)
        z_q_raw = qf @ w_quad_red
        if not np.all(np.isfinite(z_q_raw)) or float(np.max(np.abs(z_q_raw))) > 25.0:
            quad_val_clipped = True
            z_v_quad = np.clip(np.nan_to_num(z_q_raw, nan=0.0, posinf=25.0, neginf=-25.0), -25.0, 25.0)
        else:
            z_v_quad = z_q_raw
        val_norms_quad.append(float(np.linalg.norm(z_v_quad)))
        val_diffs_lin_quad.append(float(np.linalg.norm(z_v_quad - z_v_lin)))
        logits_v_lin[t] = r_z @ z_v_lin + b_z
        logits_v_quad[t] = r_z @ z_v_quad + b_z

    p_teacher_va = _softmax(h_val_logits[:-1])
    lp_teacher_va = _log_softmax(h_val_logits[:-1])
    lp_lin_va = _log_softmax(logits_v_lin[:-1])
    lp_quad_va = _log_softmax(logits_v_quad[:-1])
    y_va = val_tokens[1:]
    idx_va = np.arange(len(y_va))

    nll_teacher_va = float(-np.mean(lp_teacher_va[idx_va, y_va]))
    nll_lin_va = float(-np.mean(lp_lin_va[idx_va, y_va]))
    nll_quad_va = float(-np.mean(lp_quad_va[idx_va, y_va]))
    kl_lin_va = float(np.mean(np.sum(p_teacher_va * (lp_teacher_va - lp_lin_va), axis=1)))
    kl_quad_va = float(np.mean(np.sum(p_teacher_va * (lp_teacher_va - lp_quad_va), axis=1)))

    top1_t_va = np.argmax(h_val_logits[:-1], axis=1)
    agree_lin_va = float(np.mean(np.argmax(logits_v_lin[:-1], axis=1) == top1_t_va))
    agree_quad_va = float(np.mean(np.argmax(logits_v_quad[:-1], axis=1) == top1_t_va))
    z_va_true = h_val @ c_vis.T
    z_tr_mean = np.mean(z_nxt_tr, axis=0, keepdims=True)
    denom_va = max(float(np.sum((z_va_true - z_tr_mean) ** 2)), 1e-12)
    z_lin_seq = np.zeros_like(z_va_true)
    zc = np.zeros(k, dtype=np.float64)
    for t in range(len(val_tokens)):
        zc = a_var1 @ zc + u_var1[:, int(val_tokens[t])]
        z_lin_seq[t] = zc
    r2_lin_va = 1.0 - float(np.sum((z_va_true - z_lin_seq) ** 2)) / denom_va
    teacher_val_max_h_norm = max(float(np.max(np.linalg.norm(h_val, axis=1))), 1.0)

    # Validation-only stability boundary: 1.45x max validation norm & 1.60x max (quad - var1) divergence
    r_stab_norm = max(1.45 * max(val_norms_quad, default=1.0), 1e-6)
    r_stab_div = max(1.60 * max(val_diffs_lin_quad, default=0.5), 0.25)

    return {
        "k_vis": k,
        "R_z": r_z,
        "b_z": b_z,
        "A_var1": a_var1,
        "U_var1": u_var1,
        "rho_var1": round(rho_var1, 6),
        "W_quad": w_quad_red,
        "quad_n_features": n_f,
        "quad_val_unstable": bool(quad_val_clipped or rho_var1 >= 0.999),
        "val_teacher_nll": round(nll_teacher_va, 6),
        "val_var1_nll": round(nll_lin_va, 6),
        "val_quad_nll": round(nll_quad_va, 6),
        "val_var1_kl": round(kl_lin_va, 6),
        "val_quad_kl": round(kl_quad_va, 6),
        "val_var1_top1_agree": round(agree_lin_va, 6),
        "val_quad_top1_agree": round(agree_quad_va, 6),
        "val_var1_state_r2": round(r2_lin_va, 6),
        "teacher_val_max_h_norm": round(teacher_val_max_h_norm, 6),
        "val_stability_norm_bound": round(r_stab_norm, 6),
        "val_stability_divergence_bound": round(r_stab_div, 6),
    }


def analyze_opaque_model(npz_path: Path) -> dict[str, Any]:
    """Full blind analysis of a single opaque model archive (`train_tokens` + `val_tokens` ONLY)."""
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        if "test_tokens" in keys:
            raise RuntimeError("BLINDING VIOLATION: test_tokens present in proposer input archive")
        params = {k: z[k].astype(np.float64) for k in PARAM_KEYS}
        train_tokens = z["train_tokens"].astype(np.int64)
        val_tokens = z["val_tokens"].astype(np.int64)

    v_size = int(params["b_y"].shape[0])
    h_train, _ = forward_full_48d(params, train_tokens)
    h_val, _ = forward_full_48d(params, val_tokens)

    basis_info = extract_readout_preserving_basis(params, h_train, max_k=8)
    cond_info = detect_conditional_omitted_state_requirements(
        params,
        basis_info["C_vis"],
        basis_info["C_perp"],
        h_train,
        train_tokens,
        h_val,
        val_tokens,
    )
    regime_info = detect_conserved_input_regime_invariants(train_tokens, val_tokens, v_size)
    red_info = fit_and_certify_reduced_models(
        params,
        basis_info["C_vis"],
        h_train,
        train_tokens,
        h_val,
        val_tokens,
    )

    # Automatic controller policy selection from validation evidence ONLY:
    c_cls = cond_info["conditional_class"]
    if c_cls in ("EXACT_CLOSED_SUBSPACE", "FAKE_MEMORYLESS_NONLINEAR_OFFSET", "CLOSED_NONLINEAR_SUBSPACE"):
        # Check if VAR(1) + token table already gets near-zero KL (< 1e-5), else use degree-2 if stable
        if red_info["val_var1_kl"] < 1e-5:
            policy = "CLOSED_VAR1_TABLE"
        elif not red_info["quad_val_unstable"] and red_info["val_quad_kl"] < red_info["val_var1_kl"]:
            policy = "CLOSED_QUAD_GUARDED"
        else:
            policy = "CLOSED_VAR1_TABLE"
    elif c_cls == "TRUE_CONDITIONAL_OMITTED_STATE_GATE":
        policy = "PREDICTIVE_SELECTIVE_RETENTION_WITH_CHARGED_TRIGGER"
    else:
        # Dense coupled RNN: require BOTH bounded validation KL AND real predictive state/decision fidelity
        # (catches near-uniform chaotic 48D reservoirs where trivial zero predictions have tiny KL yet <55% agreement & low R^2!)
        best_val_kl = min(red_info["val_var1_kl"], red_info["val_quad_kl"] if not red_info["quad_val_unstable"] else 99.0)
        best_agree = max(
            red_info["val_var1_top1_agree"],
            red_info["val_quad_top1_agree"] if not red_info["quad_val_unstable"] else 0.0,
        )
        e_share = float(basis_info.get("visible_energy_share", 1.0))
        if best_val_kl > 0.42 or (best_agree < 0.56 and e_share < 0.42):
            policy = "ABSTAIN_FULL_48D_FALLBACK"
        elif not red_info["quad_val_unstable"] and (red_info["val_quad_kl"] + 0.015 < red_info["val_var1_kl"]):
            policy = "SWITCHING_QUAD_WITH_REGIME_AND_STABILITY_FALLBACK"
        else:
            policy = "GUARDED_VAR1_WITH_REGIME_FALLBACK"

    # Fit 10D (C_vis + C_aux) predictive auxiliary model if C_aux is non-empty
    c_aux: np.ndarray = cond_info["C_aux"]
    aux_model: dict[str, Any] | None = None
    if c_aux.shape[0] > 0:
        c_ext = np.vstack([basis_info["C_vis"], c_aux])  # [k_vis + k_aux, 48]
        k_ext = int(c_ext.shape[0])
        z_ext_tr = h_train @ c_ext.T
        z_ext_pre = np.vstack([np.zeros((1, k_ext)), z_ext_tr[:-1]])
        x_tr_oh = np.eye(v_size, dtype=np.float64)[train_tokens]
        d_ext = np.hstack([z_ext_pre, x_tr_oh])
        w_ext = np.linalg.solve(d_ext.T @ d_ext + 1e-4 * np.eye(k_ext + v_size), d_ext.T @ z_ext_tr)
        aux_model = {
            "C_ext": c_ext,
            "k_ext": k_ext,
            "A_ext": w_ext[:k_ext].T,
            "U_ext": w_ext[k_ext:].T,
        }

    return {
        "basis": basis_info,
        "conditional": cond_info,
        "regime": regime_info,
        "reduced": red_info,
        "aux_model": aux_model,
        "selected_policy": policy,
    }


def rollout_controller_on_stream(
    params: dict[str, np.ndarray],
    proposal: dict[str, Any],
    tokens: np.ndarray,
    mode: str = "auto",
) -> dict[str, Any]:
    """Execute causal step-by-step rollout with full FLOP and byte accounting.

    Modes:
      - `auto`: runs `proposal["selected_policy"]`
      - `unguarded_quad`: raw degree-2 surrogate without regime or stability switching
      - `var1_only`: pure reduced `VAR(1)` + token table
      - `late_warning_only`: `k_vis` on regular steps, reacts ONLY when trigger token arrives
        (proving late warning comes too late once omitted history was discarded!)
      - `predictive_krylov_aux`: fits & runs `k_vis + k_aux` reduced model continuously
      - `predictive_selective_retention`: retains omitted state buffer continuously while
        skipping full 24-way readout on regular steps and executing exact gate step on triggers
      - `full_48d`: full 48D baseline
    """
    v_size = int(params["b_y"].shape[0])
    t_len = int(tokens.shape[0])
    c_vis: np.ndarray = proposal["basis"]["C_vis"]
    k = int(c_vis.shape[0])
    red = proposal["reduced"]
    r_z: np.ndarray = red["R_z"]
    b_z: np.ndarray = red["b_z"]
    a_var1: np.ndarray = red["A_var1"]
    u_var1: np.ndarray = red["U_var1"]
    w_quad: np.ndarray = red["W_quad"]
    n_qf: int = red["quad_n_features"]
    r_norm: float = red["val_stability_norm_bound"]
    r_div: float = red["val_stability_divergence_bound"]
    h_max_safe: float = float(red.get("teacher_val_max_h_norm", 6.0))
    quad_val_bad: bool = bool(red.get("quad_val_unstable", False))

    def _safe_lift(z_vec: np.ndarray) -> np.ndarray:
        h_cand = c_vis.T @ z_vec
        if not np.all(np.isfinite(h_cand)):
            return np.zeros(D_HIDDEN, dtype=np.float64)
        nm = float(np.linalg.norm(h_cand))
        if nm > h_max_safe:
            h_cand = h_cand * (h_max_safe / nm)
        return h_cand

    locked = [
        (int(d["lag"]), int(d["src"]), int(d["dst"]))
        for d in proposal["regime"]["locked_forbidden_transitions"]
    ]
    viol_info = count_regime_violations(tokens, locked)
    step_alarms: np.ndarray = viol_info["per_step_alarm"]
    triggers = set(proposal["conditional"]["discovered_omitted_trigger_tokens"])

    policy = proposal["selected_policy"] if mode == "auto" else mode
    full_flops_1 = full_step_flops(v_size)
    var1_flops_1 = 2 * k * k + k + 2 * v_size * k
    quad_flops_1 = 2 * n_qf * k + 3 * n_qf + 2 * v_size * k

    logits_out = np.empty((t_len, v_size), dtype=np.float64)
    z_cur = np.zeros(k, dtype=np.float64)
    h_shadow = np.zeros(D_HIDDEN, dtype=np.float64)
    regime_shifted = False
    fallback_steps = 0
    trigger_steps = 0
    stability_trips = 0
    regime_trips = 0
    total_flops = 0
    resident_bytes = 8 * k

    for t in range(t_len):
        tok = int(tokens[t])

        if policy in ("ABSTAIN_FULL_48D_FALLBACK", "full_48d"):
            h_shadow, lg = step_full_48d(params, h_shadow, tok)
            logits_out[t] = lg
            fallback_steps += 1
            total_flops += full_flops_1
            resident_bytes = max(resident_bytes, 8 * D_HIDDEN)
            continue

        if policy == "var1_only" or policy == "CLOSED_VAR1_TABLE":
            z_cur = a_var1 @ z_cur + u_var1[:, tok]
            logits_out[t] = r_z @ z_cur + b_z
            total_flops += var1_flops_1
            continue

        if policy == "unguarded_quad":
            qf = _quad_features(z_cur, tok, v_size)
            z_raw = qf @ w_quad
            if not np.all(np.isfinite(z_raw)) or float(np.max(np.abs(z_raw))) > 50.0:
                stability_trips += 1
                z_cur = np.clip(np.nan_to_num(z_raw, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
            else:
                z_cur = z_raw
            logits_out[t] = r_z @ z_cur + b_z
            total_flops += quad_flops_1
            continue

        if policy == "late_warning_only":
            # Keeps ONLY z_cur on regular tokens; tries to run full 48D step ONLY when trigger arrives
            # by lifting h_approx = C_vis^T z_cur (omitted history h_perp was discarded -> 0!)
            if tok in triggers:
                trigger_steps += 1
                h_lift = c_vis.T @ z_cur
                h_nx, lg = step_full_48d(params, h_lift, tok)
                z_cur = c_vis @ h_nx
                logits_out[t] = lg
                total_flops += full_flops_1 + 4 * D_HIDDEN * k
            else:
                z_cur = a_var1 @ z_cur + u_var1[:, tok]
                logits_out[t] = r_z @ z_cur + b_z
                total_flops += var1_flops_1
            continue

        if policy == "predictive_krylov_aux" and proposal.get("aux_model") is not None:
            am = proposal["aux_model"]
            c_ext_m: np.ndarray = am["C_ext"]
            k_ext_m: int = am["k_ext"]
            if t == 0:
                h_shadow = np.zeros(k_ext_m, dtype=np.float64)
            resident_bytes = max(resident_bytes, 8 * k_ext_m)
            if tok in triggers:
                trigger_steps += 1
                # Lift retained (k_vis + k_aux) state into 48D to fire exact nonlinear gate on trigger!
                h_lift = c_ext_m.T @ h_shadow
                h_nx, lg = step_full_48d(params, h_lift, tok)
                h_shadow = c_ext_m @ h_nx
                z_cur = h_shadow[:k]
                logits_out[t] = lg
                total_flops += full_flops_1 + 4 * D_HIDDEN * k_ext_m
            else:
                h_shadow = am["A_ext"] @ h_shadow + am["U_ext"][:, tok]
                z_cur = h_shadow[:k]
                logits_out[t] = r_z @ z_cur + b_z
                total_flops += 2 * k_ext_m * k_ext_m + k_ext_m + 2 * v_size * k
            continue

        if policy == "PREDICTIVE_SELECTIVE_RETENTION_WITH_CHARGED_TRIGGER" or policy == "predictive_selective_retention":
            # Continuously retains omitted state h_shadow before triggers arrive, while using cheap
            # k_vis reduced readout on regular steps and exact 48D gate + projection on trigger steps!
            resident_bytes = max(resident_bytes, 8 * D_HIDDEN)
            if tok in triggers:
                trigger_steps += 1
                # Sync visible coordinates into retained omitted history and execute charged full step
                h_sync = h_shadow + c_vis.T @ (z_cur - (c_vis @ h_shadow))
                h_shadow, lg = step_full_48d(params, h_sync, tok)
                z_cur = c_vis @ h_shadow
                logits_out[t] = lg
                fallback_steps += 1
                total_flops += full_flops_1 + 4 * D_HIDDEN * k
            else:
                # Advance retained reservoir state without 24x48 readout, advance visible fast VAR(1)
                q = (params["W_q1"] @ h_shadow) * (params["W_q2"] @ h_shadow + params["V_q2"][:, tok])
                pre = params["W_hh"] @ h_shadow + params["W_xh"][:, tok] + params["b_h"]
                h_shadow = (
                    params["W_lin"] @ h_shadow
                    + params["b_lin"]
                    + params["W_nl"] @ np.tanh(pre)
                    + params["U_xh"][:, tok]
                    + params["W_qout"] @ q
                )
                z_cur = a_var1 @ z_cur + u_var1[:, tok]
                logits_out[t] = r_z @ z_cur + b_z
                # Charge BOTH the state-only retention (18,656 FLOPs) AND the reduced VAR1 readout!
                total_flops += (full_flops_1 - 2 * v_size * D_HIDDEN) + var1_flops_1
            continue

        # Switching controller (`SWITCHING_QUAD_WITH_REGIME_AND_STABILITY_FALLBACK`, `CLOSED_QUAD_GUARDED`, `GUARDED_VAR1_WITH_REGIME_FALLBACK`)
        # Validation-only gate: if quadratic already clipped on validation, never run quadratic at test time!
        if "QUAD" in policy and quad_val_bad:
            policy = "GUARDED_VAR1_WITH_REGIME_FALLBACK"

        if step_alarms[t] and not regime_shifted:
            regime_shifted = True
            regime_trips += 1
            # Reconstruct/sync 48D fallback state from current z_cur within validation state ball (fully charged!)
            h_shadow = _safe_lift(z_cur)
            total_flops += 2 * D_HIDDEN * k

        if regime_shifted:
            h_shadow, lg = step_full_48d(params, h_shadow, tok)
            z_cur = c_vis @ h_shadow
            logits_out[t] = lg
            fallback_steps += 1
            resident_bytes = max(resident_bytes, 8 * D_HIDDEN)
            total_flops += full_flops_1 + 2 * D_HIDDEN * k
            continue

        if "QUAD" in policy:
            z_lin_ref = a_var1 @ z_cur + u_var1[:, tok]
            qf = _quad_features(z_cur, tok, v_size)
            z_q = qf @ w_quad
            total_flops += quad_flops_1 + 2 * k * k
            if (
                not np.all(np.isfinite(z_q))
                or float(np.linalg.norm(z_q)) > r_norm
                or float(np.linalg.norm(z_q - z_lin_ref)) > r_div
            ):
                stability_trips += 1
                regime_shifted = True
                h_shadow = _safe_lift(z_lin_ref)
                h_shadow, lg = step_full_48d(params, h_shadow, tok)
                z_cur = c_vis @ h_shadow
                logits_out[t] = lg
                fallback_steps += 1
                resident_bytes = max(resident_bytes, 8 * D_HIDDEN)
                total_flops += full_flops_1 + 4 * D_HIDDEN * k
            else:
                z_cur = z_q
                logits_out[t] = r_z @ z_cur + b_z
        else:
            if not np.all(np.isfinite(z_cur)) or float(np.linalg.norm(z_cur)) > max(2.0 * r_norm, 25.0):
                stability_trips += 1
                regime_shifted = True
                h_shadow = np.zeros(D_HIDDEN, dtype=np.float64)
                h_shadow, lg = step_full_48d(params, h_shadow, tok)
                z_cur = c_vis @ h_shadow
                logits_out[t] = lg
                fallback_steps += 1
                resident_bytes = max(resident_bytes, 8 * D_HIDDEN)
                total_flops += full_flops_1 + 2 * D_HIDDEN * k
            else:
                z_cur = a_var1 @ z_cur + u_var1[:, tok]
                logits_out[t] = r_z @ z_cur + b_z
                total_flops += var1_flops_1

    lp = _log_softmax(logits_out[:-1])
    y = tokens[1:]
    unfloored_nll = float(-np.mean(lp[np.arange(len(y)), y]))
    return {
        "policy_executed": policy,
        "unfloored_nll": round(unfloored_nll, 6),
        "logits": logits_out,
        "fallback_steps": fallback_steps,
        "trigger_steps": trigger_steps,
        "stability_trips": stability_trips,
        "regime_trips": regime_trips,
        "first_regime_violation_step": viol_info["first_violation_step_zero_based"],
        "total_regime_violations": viol_info["total_violations"],
        "mean_charged_flops_per_step": round(total_flops / max(t_len, 1), 2),
        "flops_ratio_vs_full_48d": round((total_flops / max(t_len, 1)) / full_flops_1, 4),
        "peak_resident_state_bytes": resident_bytes,
    }


def _json_summary(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_policy": proposal["selected_policy"],
        "k_vis": proposal["basis"]["k_vis"],
        "readout_numerical_rank": proposal["basis"]["readout_numerical_rank"],
        "basis_mode": proposal["basis"]["basis_mode"],
        "conditional_class": proposal["conditional"]["conditional_class"],
        "discovered_omitted_trigger_tokens": proposal["conditional"]["discovered_omitted_trigger_tokens"],
        "discovered_memoryless_offset_tokens": proposal["conditional"]["discovered_memoryless_offset_tokens"],
        "unsupervised_top5_omitted_tokens": proposal["conditional"]["unsupervised_token_ranking_by_omitted_spread"][:5],
        "predictive_aux_dim": proposal["conditional"]["predictive_aux_dim"],
        "has_conserved_regime_lock": proposal["regime"]["has_conserved_regime_lock"],
        "locked_forbidden_transitions_count": proposal["regime"]["locked_forbidden_transitions_count"],
        "bipartite_parity_locks": proposal["regime"]["bipartite_parity_locks"],
        "val_var1_kl": proposal["reduced"]["val_var1_kl"],
        "val_quad_kl": proposal["reduced"]["val_quad_kl"],
        "val_stability_norm_bound": proposal["reduced"]["val_stability_norm_bound"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated blind conditional proposer (stdlib + numpy only).")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    if any(m.startswith("llmopt") or m.startswith("scipy") or m.startswith("torch") for m in sys.modules):
        raise RuntimeError("Isolation violation: forbidden package imported in blind proposer")

    results: dict[str, Any] = {}
    for npz_p in sorted(args.input_dir.glob("*.npz")):
        prop = analyze_opaque_model(npz_p)
        results[npz_p.stem] = _json_summary(prop)

    out = {
        "schema_version": "phase_aa3_blind_conditional_proposals/v1",
        "proposer_sha256": _sha256_file(Path(__file__).resolve()),
        "isolated_flag_I": bool(getattr(sys.flags, "isolated", 0)),
        "models": results,
    }
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
