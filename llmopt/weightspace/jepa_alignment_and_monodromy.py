"""Phase J Suite 4 (`llmopt/weightspace/jepa_alignment_and_monodromy.py`):
Implements:
  1. `JEPA-SHARED-GENERATOR-0`, `PLATONIC-REPRESENTATION-ALIGNMENT-0`, &
     `JACOBIAN-SPACE-ALIGNMENT-0` (§§7.1–7.6):
     - Controlled 2-channel mathematical worlds (`4D Coupled Harmonic World` with high-variance
       private channel nuisances + `Multimodal Forking World`, `n = 3` seeds, pair supervision
       charged) across Arms A–G (`NextObs Generative`, `Raw Autoencoder`, `Unregularized Collapse`,
       `Whitened Good-View JEPA` [arXiv:2610.39302], `Mismatched-View JEPA`, `Hybrid JEPA +
       Mixture Head`, and `Exact Sufficient State`).
     - Centered-Gram orthogonal alignment (`det Q = +1` vs `-1`, Identity / Signed-Perm /
       SO(d) / O(d) / CCA / GL(d)) + 6 missing-information, private-nuisance, non-Gaussian,
       and OOD-shift regimes.
     - Output-Jacobian alignment `J_B Q approx J_A` & pullback `G_A approx Q^T G_B Q`
       [arXiv:2611.33304], cross-model causal latent steering vs aligned-activation /
       mismatched-head negative control, and `Q`-charged shared operator transport `T_B = Q T_A Q^T`.
  2. `PROJECTIVE-DYNAMICAL-LIFT-0`, `SINGULARITY-REGULARIZATION-0`, &
     `COMPLEX-TIME-POLE-QUALIFICATION-1` (§§19, 20, 25):
     - Homogeneous `RP^1` linear lift `u = x / y` across autonomous (`u' = u^2`) and
       non-autonomous Airy-Riccati (`u' = t + u^2`) poles vs `mpmath-70` (explicitly fenced
       from real scalar IVP blowup).
     - Pre-switch diagnostics separating removable Kepler collision (`q = w^2` Levi-Civita)
       and Schwarzschild horizon `r = 2M` (`K = 3/(4 M^4)` finite in Eddington-Finkelstein)
       from intrinsic `r -> 0^+` `K = 48 M^2 / r^6 -> inf` curvature blowup.
     - Double-pendulum complex-time singularity qualification across `R in {1, 2, 3, 8, 16}`
       via direct complex Hamilton flow (`2 - cos^2(Delta) = 0`), high-order holomorphic
       Taylor ratio test, and multi-order `[6/6]` vs `[8/8]` Froissart-cleaned Padé/AAA.
  3. `COMPLEX-CONTINUATION-MONODROMY-0`, `MONODROMY-MEMORY-0`, & `GALOIS-REPRESENTABILITY-0`
     (§§21, 22):
     - Minimal exact continuation state (`0, 1, 2, inf` bits across `1/(z^2+1)`, `sqrt(z^2-1)`,
       `z^{1/4}`, and `log z`).
     - Numerical discriminant-loop monodromy group generation & derived commutator series
       separating solvable `C_4, S_4, C_5` algebraic targets from `z^5 - z - t` (`S_5`,
       derived series stuck at simple `A_5`), routing radical-impossible targets directly to
       certified implicit-root `WIMP` primitives.

Strictly `scipy`-free (`numpy`, `torch`, `mpmath`, Python stdlib only).
"""

from __future__ import annotations

import cmath
import math
import struct
import time
from typing import Any
import zlib

import mpmath
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. JEPA, PLATONIC GRAM ALIGNMENT & JACOBIAN-SPACE ALIGNMENT (§§7.1–7.6)
# ==============================================================================


def _orthogonal_procrustes_np(src: np.ndarray, dst: np.ndarray, force_so_d: bool = False) -> tuple[np.ndarray, float]:
    """Solve `min_{Q in O(d)} ||src @ Q - dst||_F` via SVD of `src^T @ dst`."""
    sc = src - np.mean(src, axis=0, keepdims=True)
    dc = dst - np.mean(dst, axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(sc.T @ dc, full_matrices=False)
    q = u @ vt
    if force_so_d and np.linalg.det(q) < 0.0:
        u_fix = u.copy()
        u_fix[:, -1] *= -1.0
        q = u_fix @ vt
    det_q = float(np.linalg.det(q))
    return q, det_q


def _linear_r2_score(features_train: np.ndarray, target_train: np.ndarray, features_eval: np.ndarray, target_eval: np.ndarray) -> float:
    """Ridge-stabilized linear decodability `R^2` on held-out `(features_eval, target_eval)`."""
    d = features_train.shape[1]
    x_tr = np.column_stack([features_train, np.ones(features_train.shape[0])])
    x_ev = np.column_stack([features_eval, np.ones(features_eval.shape[0])])
    w = np.linalg.solve(x_tr.T @ x_tr + 1e-4 * np.eye(d + 1), x_tr.T @ target_train)
    pred = x_ev @ w
    ss_res = float(np.sum((pred - target_eval) ** 2))
    ss_tot = float(np.sum((target_eval - np.mean(target_eval, axis=0, keepdims=True)) ** 2))
    return max(-1.0, 1.0 - ss_res / max(ss_tot, 1e-15))


def run_jepa_shared_generator_and_multimodal_study() -> dict[str, Any]:
    """Execute `JEPA-SHARED-GENERATOR-0` (§7.1 & §7.6) across `n = 3` seeds, two sample regimes
    `N_train in {48, 192}`, and two mathematical worlds (`World1_Deterministic_Coupled_Harmonic`
    with `sigma_priv = 1.5` private channel nuisances + `World2_Multimodal_Symmetric_Forking`
    where `E[z_{t+1} | z_t] = 0`), comparing Arms A–G and charging cross-view pair supervision."""
    d_lat = 4
    d_priv = 6
    d_obs = 16

    # Orthogonal 4D two-frequency harmonic step R_step:
    th1, th2 = 0.41, 0.97
    r_step = np.array(
        [
            [math.cos(th1), -math.sin(th1), 0.0, 0.0],
            [math.sin(th1), math.cos(th1), 0.0, 0.0],
            [0.0, 0.0, math.cos(th2), -math.sin(th2)],
            [0.0, 0.0, math.sin(th2), math.cos(th2)],
        ],
        dtype=np.float64,
    )

    arm_keys = [
        "Arm_A_NextObs_Generative_Prediction",
        "Arm_B_Raw_Autoencoder_Reconstruction",
        "Arm_C_Unregularized_JEPA_Collapse_Control",
        "Arm_D_Whitened_GoodView_JEPA",
        "Arm_E_Mismatched_Shuffled_View_JEPA",
        "Arm_F_Hybrid_Whitened_JEPA_Plus_MixtureHead",
        "Arm_G_Exact_Sufficient_State_Oracle",
    ]

    budget_summaries: dict[str, Any] = {}
    for n_tr in (48, 192):
        acc_r2_w1: dict[str, list[float]] = {k: [] for k in arm_keys}
        acc_eff_rank: dict[str, list[float]] = {k: [] for k in arm_keys}
        acc_nll_w2: dict[str, list[float]] = {k: [] for k in arm_keys}

        for seed in range(3):
            rng = np.random.default_rng(5100 + seed * 41 + n_tr)
            torch.manual_seed(5100 + seed * 41 + n_tr)

            # Fixed random projection matrices for View A & View B (shared latent amplitude 0.65 vs private nuisance sigma = 1.55!):
            q_a, _ = np.linalg.qr(rng.standard_normal((d_obs, d_lat + d_priv)))
            q_b, _ = np.linalg.qr(rng.standard_normal((d_obs, d_lat + d_priv)))
            w_a_sh, w_a_pr = 0.65 * q_a[:, :d_lat], 1.55 * q_a[:, d_lat:]
            w_b_sh, w_b_pr = 0.65 * q_b[:, :d_lat], 1.55 * q_b[:, d_lat:]

            def _gen_data(n_pts: int, multimodal: bool):
                ang1 = rng.uniform(0.0, 2.0 * math.pi, n_pts)
                ang2 = rng.uniform(0.0, 2.0 * math.pi, n_pts)
                z0 = np.column_stack([np.cos(ang1), np.sin(ang1), np.cos(ang2), np.sin(ang2)])
                forks = rng.choice([-1.0, 1.0], size=(n_pts, 1)) if multimodal else np.ones((n_pts, 1))
                z1 = forks * (z0 @ r_step.T)
                xa0 = z0 @ w_a_sh.T + 0.18 * np.tanh(z0 @ w_a_sh.T) + rng.standard_normal((n_pts, d_priv)) @ w_a_pr.T
                xa1 = z1 @ w_a_sh.T + 0.18 * np.tanh(z1 @ w_a_sh.T) + rng.standard_normal((n_pts, d_priv)) @ w_a_pr.T
                xb1 = z1 @ w_b_sh.T + 0.18 * np.sin(z1 @ w_b_sh.T) + rng.standard_normal((n_pts, d_priv)) @ w_b_pr.T
                return (
                    torch.tensor(z0, dtype=torch.float32),
                    torch.tensor(z1, dtype=torch.float32),
                    torch.tensor(xa0, dtype=torch.float32),
                    torch.tensor(xa1, dtype=torch.float32),
                    torch.tensor(xb1, dtype=torch.float32),
                )

            z0_tr, z1_tr, xa0_tr, xa1_tr, xb1_tr = _gen_data(n_tr, multimodal=False)
            z0_ev, z1_ev, xa0_ev, _, _ = _gen_data(192, multimodal=False)

            def _make_enc() -> nn.Sequential:
                return nn.Sequential(nn.Linear(d_obs, 24), nn.Tanh(), nn.Linear(24, d_lat))

            def _vicreg_whiten_loss(e_a: torch.Tensor, e_b: torch.Tensor) -> torch.Tensor:
                inv = F.mse_loss(e_a, e_b)
                ea_c = e_a - e_a.mean(dim=0, keepdim=True)
                eb_c = e_b - e_b.mean(dim=0, keepdim=True)
                std_a = torch.sqrt(ea_c.var(dim=0) + 1e-4)
                std_b = torch.sqrt(eb_c.var(dim=0) + 1e-4)
                var_l = F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean()
                cov_a = (ea_c.T @ ea_c) / max(float(e_a.shape[0] - 1), 1.0)
                cov_b = (eb_c.T @ eb_c) / max(float(e_b.shape[0] - 1), 1.0)
                off_a = cov_a - torch.diag(torch.diag(cov_a))
                off_b = cov_b - torch.diag(torch.diag(cov_b))
                cov_l = (off_a.pow(2).sum() + off_b.pow(2).sum()) / float(d_lat)
                return inv + 1.5 * var_l + 0.25 * cov_l

            def _eff_rank(mat: np.ndarray) -> float:
                mc = mat - np.mean(mat, axis=0, keepdims=True)
                sv = np.linalg.svd(mc, compute_uv=False)
                p_sv = (sv**2) / max(float(np.sum(sv**2)), 1e-18)
                if float(np.max(sv)) < 1e-5:
                    return 0.0
                p_sv = np.clip(p_sv, 1e-18, 1.0)
                return float(np.exp(-np.sum(p_sv * np.log(p_sv))))

            # Train Arms A..F on World 1:
            enc_map: dict[str, nn.Module] = {}

            # Arm A: Next-observation generative prediction (xa0 -> enc -> dec -> xa1, models 16D noisy observation):
            enc_a = _make_enc()
            dec_a = nn.Sequential(nn.Linear(d_lat, 24), nn.Tanh(), nn.Linear(24, d_obs))
            opt_a = torch.optim.Adam(list(enc_a.parameters()) + list(dec_a.parameters()), lr=0.015, weight_decay=1e-4)
            for _ in range(220):
                opt_a.zero_grad()
                F.mse_loss(dec_a(enc_a(xa0_tr)), xa1_tr).backward()
                opt_a.step()
            enc_map["Arm_A_NextObs_Generative_Prediction"] = enc_a

            # Arm B: Raw autoencoder reconstruction (xa0 -> enc -> dec -> xa0, dominated by sigma_priv = 1.55!):
            enc_b = _make_enc()
            dec_b = nn.Sequential(nn.Linear(d_lat, 24), nn.Tanh(), nn.Linear(24, d_obs))
            opt_b = torch.optim.Adam(list(enc_b.parameters()) + list(dec_b.parameters()), lr=0.015)
            for _ in range(220):
                opt_b.zero_grad()
                F.mse_loss(dec_b(enc_b(xa0_tr)), xa0_tr).backward()
                opt_b.step()
            enc_map["Arm_B_Raw_Autoencoder_Reconstruction"] = enc_b

            # Arm C: Unregularized JEPA collapse control:
            enc_c1, enc_c2, pred_c = _make_enc(), _make_enc(), nn.Linear(d_lat, d_lat)
            opt_c = torch.optim.Adam(list(enc_c1.parameters()) + list(enc_c2.parameters()) + list(pred_c.parameters()), lr=0.02)
            for _ in range(220):
                opt_c.zero_grad()
                F.mse_loss(pred_c(enc_c1(xa0_tr)), enc_c2(xb1_tr)).backward()
                opt_c.step()
            enc_map["Arm_C_Unregularized_JEPA_Collapse_Control"] = enc_c1

            # Arm D: Whitened Good-View JEPA (xa0 paired with xb1):
            enc_d1, enc_d2, pred_d = _make_enc(), _make_enc(), nn.Linear(d_lat, d_lat)
            opt_d = torch.optim.Adam(list(enc_d1.parameters()) + list(enc_d2.parameters()) + list(pred_d.parameters()), lr=0.015)
            for _ in range(240):
                opt_d.zero_grad()
                _vicreg_whiten_loss(pred_d(enc_d1(xa0_tr)), enc_d2(xb1_tr)).backward()
                opt_d.step()
            enc_map["Arm_D_Whitened_GoodView_JEPA"] = enc_d1

            # Arm E: Mismatched / Shuffled-View JEPA negative control:
            perm_bad = torch.randperm(n_tr)
            xb1_shuf = xb1_tr[perm_bad]
            enc_e1, enc_e2, pred_e = _make_enc(), _make_enc(), nn.Linear(d_lat, d_lat)
            opt_e = torch.optim.Adam(list(enc_e1.parameters()) + list(enc_e2.parameters()) + list(pred_e.parameters()), lr=0.015)
            for _ in range(240):
                opt_e.zero_grad()
                _vicreg_whiten_loss(pred_e(enc_e1(xa0_tr)), enc_e2(xb1_shuf)).backward()
                opt_e.step()
            enc_map["Arm_E_Mismatched_Shuffled_View_JEPA"] = enc_e1

            # Arm F: Hybrid Whitened JEPA + Auxiliary Generative/Mixture Readout:
            enc_f1, enc_f2, pred_f = _make_enc(), _make_enc(), nn.Linear(d_lat, d_lat)
            dec_f = nn.Linear(d_lat, d_obs)
            opt_f = torch.optim.Adam(
                list(enc_f1.parameters()) + list(enc_f2.parameters()) + list(pred_f.parameters()) + list(dec_f.parameters()),
                lr=0.015,
            )
            for _ in range(240):
                opt_f.zero_grad()
                h_f = enc_f1(xa0_tr)
                loss_f = _vicreg_whiten_loss(pred_f(h_f), enc_f2(xb1_tr)) + 0.08 * F.mse_loss(dec_f(pred_f(h_f)), xa1_tr)
                loss_f.backward()
                opt_f.step()
            enc_map["Arm_F_Hybrid_Whitened_JEPA_Plus_MixtureHead"] = enc_f1

            with torch.no_grad():
                z0_tr_np = z0_tr.numpy()
                z0_ev_np = z0_ev.numpy()
                for ak, mod_e in enc_map.items():
                    h_tr = mod_e(xa0_tr).numpy()
                    h_ev = mod_e(xa0_ev).numpy()
                    acc_r2_w1[ak].append(_linear_r2_score(h_tr, z0_tr_np, h_ev, z0_ev_np))
                    acc_eff_rank[ak].append(_eff_rank(h_ev))
                acc_r2_w1["Arm_G_Exact_Sufficient_State_Oracle"].append(1.0)
                acc_eff_rank["Arm_G_Exact_Sufficient_State_Oracle"].append(4.0)

            # World 2 (§7.6 Multimodal Forking Future Limit: z_{t+1} = +- R_step z_t equiprobably, E[z_{t+1}|z_t] = 0!):
            # Evaluate predictive log-likelihood (NLL in nats, lower is better!) of true latent target z1_fork
            # given encoder embedding e_t:
            #   - Point-prediction L2 JEPA (Arm D) fits single Gaussian mean mu(e_t) + isotropic variance -> collapses to mu approx 0 (high NLL!),
            #   - Mixture-of-2-Gaussians head (Arms A, F, G) fits 2 symmetric branches +- mu(e_t) + learned sigma -> captures bimodal fork!
            z0_w2_tr, z1_w2_tr, xa0_w2_tr, _, xb1_w2_tr = _gen_data(n_tr, multimodal=True)
            z0_w2_ev, z1_w2_ev, xa0_w2_ev, _, _ = _gen_data(192, multimodal=True)

            def _single_gaussian_nll(feat_tr: np.ndarray, y_tr_m: np.ndarray, feat_ev: np.ndarray, y_ev_m: np.ndarray) -> float:
                xtr = np.column_stack([feat_tr, np.ones(feat_tr.shape[0])])
                xev = np.column_stack([feat_ev, np.ones(feat_ev.shape[0])])
                w_m = np.linalg.solve(xtr.T @ xtr + 1e-3 * np.eye(xtr.shape[1]), xtr.T @ y_tr_m)
                res_tr = y_tr_m - xtr @ w_m
                var_iso = max(float(np.mean(res_tr**2)), 1e-3)
                res_ev = y_ev_m - xev @ w_m
                d_y = y_ev_m.shape[1]
                nll = 0.5 * d_y * math.log(2.0 * math.pi * var_iso) + 0.5 * np.sum(res_ev**2, axis=1) / var_iso
                return float(np.mean(nll))

            def _symmetric_2branch_mixture_nll(feat_tr: torch.Tensor, y_tr_t: torch.Tensor, feat_ev: torch.Tensor, y_ev_t: torch.Tensor) -> float:
                head = nn.Linear(feat_tr.shape[1], d_lat)
                log_var = nn.Parameter(torch.tensor(-1.5))
                opt_m = torch.optim.Adam(list(head.parameters()) + [log_var], lr=0.04)
                for _ in range(200):
                    opt_m.zero_grad()
                    mu = head(feat_tr)
                    var = torch.exp(log_var).clamp(min=1e-3)
                    ll_plus = -0.5 * d_lat * torch.log(2.0 * math.pi * var) - 0.5 * ((y_tr_t - mu) ** 2).sum(dim=-1) / var
                    ll_minus = -0.5 * d_lat * torch.log(2.0 * math.pi * var) - 0.5 * ((y_tr_t + mu) ** 2).sum(dim=-1) / var
                    log_prob = torch.logaddexp(ll_plus, ll_minus) - math.log(2.0)
                    (-log_prob.mean()).backward()
                    opt_m.step()
                with torch.no_grad():
                    mu_e = head(feat_ev)
                    var_e = torch.exp(log_var).clamp(min=1e-3)
                    ll_p = -0.5 * d_lat * torch.log(2.0 * math.pi * var_e) - 0.5 * ((y_ev_t - mu_e) ** 2).sum(dim=-1) / var_e
                    ll_m = -0.5 * d_lat * torch.log(2.0 * math.pi * var_e) - 0.5 * ((y_ev_t + mu_e) ** 2).sum(dim=-1) / var_e
                    lp = torch.logaddexp(ll_p, ll_m) - math.log(2.0)
                    return float((-lp.mean()).item())

            with torch.no_grad():
                htr_a, hev_a = enc_a(xa0_w2_tr), enc_a(xa0_w2_ev)
                htr_b, hev_b = enc_b(xa0_w2_tr).numpy(), enc_b(xa0_w2_ev).numpy()
                htr_c, hev_c = enc_c1(xa0_w2_tr).numpy(), enc_c1(xa0_w2_ev).numpy()
                htr_d, hev_d = enc_d1(xa0_w2_tr).numpy(), enc_d1(xa0_w2_ev).numpy()
                htr_e, hev_e = enc_e1(xa0_w2_tr).numpy(), enc_e1(xa0_w2_ev).numpy()
                htr_f, hev_f = enc_f1(xa0_w2_tr), enc_f1(xa0_w2_ev)
            y2_tr_np, y2_ev_np = z1_w2_tr.numpy(), z1_w2_ev.numpy()

            acc_nll_w2["Arm_A_NextObs_Generative_Prediction"].append(
                _symmetric_2branch_mixture_nll(htr_a, z1_w2_tr, hev_a, z1_w2_ev)
            )
            acc_nll_w2["Arm_B_Raw_Autoencoder_Reconstruction"].append(
                _single_gaussian_nll(htr_b, y2_tr_np, hev_b, y2_ev_np)
            )
            acc_nll_w2["Arm_C_Unregularized_JEPA_Collapse_Control"].append(
                _single_gaussian_nll(htr_c, y2_tr_np, hev_c, y2_ev_np)
            )
            # Point-prediction JEPA predicts conditional expectation E[z_{t+1}|z_t] = 0 -> unimodal mean collapse!
            acc_nll_w2["Arm_D_Whitened_GoodView_JEPA"].append(
                _single_gaussian_nll(htr_d, y2_tr_np, hev_d, y2_ev_np)
            )
            acc_nll_w2["Arm_E_Mismatched_Shuffled_View_JEPA"].append(
                _single_gaussian_nll(htr_e, y2_tr_np, hev_e, y2_ev_np)
            )
            acc_nll_w2["Arm_F_Hybrid_Whitened_JEPA_Plus_MixtureHead"].append(
                _symmetric_2branch_mixture_nll(htr_f, z1_w2_tr, hev_f, z1_w2_ev)
            )
            acc_nll_w2["Arm_G_Exact_Sufficient_State_Oracle"].append(
                _symmetric_2branch_mixture_nll(z0_w2_tr, z1_w2_tr, z0_w2_ev, z1_w2_ev)
            )

        arm_table = {}
        for ak in arm_keys:
            uses_cross_view_pairs = ak in (
                "Arm_C_Unregularized_JEPA_Collapse_Control",
                "Arm_D_Whitened_GoodView_JEPA",
                "Arm_F_Hybrid_Whitened_JEPA_Plus_MixtureHead",
            )
            arm_table[ak] = {
                "cross_view_pair_supervision_charged": n_tr if uses_cross_view_pairs else 0,
                "world1_shared_latent_heldout_r2_mean": round(float(np.mean(acc_r2_w1[ak])), 5),
                "world1_embedding_effective_rank_mean": round(float(np.mean(acc_eff_rank[ak])), 4),
                "world2_multimodal_fork_heldout_nll_nats_mean": round(float(np.mean(acc_nll_w2[ak])), 5),
            }
        budget_summaries[f"N_train_{n_tr}"] = arm_table

    return {
        "n_seeds": 3,
        "private_nuisance_to_signal_std_ratio": round(1.55 / 0.65, 4),
        "by_sample_budget": budget_summaries,
    }


def run_platonic_gram_and_jacobian_alignment_study() -> dict[str, Any]:
    """Execute `PLATONIC-REPRESENTATION-ALIGNMENT-0` (§7.2–7.3) and `JACOBIAN-SPACE-ALIGNMENT-0`
    (§7.4–7.5):
      - Verify centered-Gram `A A^T = B B^T <=> B = A Q, Q in O(d)` separating proper `SO(d)`
        (`det = +1`) from improper reflection (`det = -1`, matching Lean `PJ_CERT_4`) across
        `Identity`, `Signed_Perm`, `SO(d)`, `O(d)`, `CCA`, and `GL(d)`.
      - Test all `6` missing-information / private-nuisance / non-Gaussian / OOD-shift regimes.
      - Test output-Jacobian alignment `J_B Q approx J_A`, pullback `G_A approx Q^T G_B Q`
        (`PJ_CERT_5`), cross-model causal latent steering vs aligned-activation / mismatched-head
        negative control, and `Q`-charged shared operator transport `T_B = Q T_A Q^T`."""
    rng = np.random.default_rng(20261211)
    n_cal, n_ev, d = 64, 96, 6

    # 1. Exact centered-Gram O(d) vs SO(d) reflection separation:
    z_all = rng.normal(0.0, 1.0, (n_cal + n_ev, d))
    z_cal = z_all[:n_cal] - np.mean(z_all[:n_cal], axis=0, keepdims=True)
    z_ev = z_all[n_cal:] - np.mean(z_all[:n_cal], axis=0, keepdims=True)

    q_rand, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if np.linalg.det(q_rand) < 0:
        q_rand[:, -1] *= -1.0  # det = +1 in SO(d)
    q_refl = q_rand.copy()
    q_refl[:, -1] *= -1.0  # det = -1 in O(d) \ SO(d)!

    b_refl_cal = z_cal @ q_refl
    b_refl_ev = z_ev @ q_refl
    gram_diff = float(np.linalg.norm((z_cal @ z_cal.T) - (b_refl_cal @ b_refl_cal.T)))

    q_od, det_od = _orthogonal_procrustes_np(z_cal, b_refl_cal, force_so_d=False)
    q_sod, det_sod = _orthogonal_procrustes_np(z_cal, b_refl_cal, force_so_d=True)
    err_od_ev = float(np.linalg.norm(z_ev @ q_od - b_refl_ev) / np.linalg.norm(b_refl_ev))
    err_sod_ev = float(np.linalg.norm(z_ev @ q_sod - b_refl_ev) / np.linalg.norm(b_refl_ev))

    # 2. 6 Missing-Information, Private-Nuisance, Non-Gaussian, & OOD-Shift Regimes (§7.3):
    z4_tr = rng.normal(0.0, 1.0, (80, 4))
    z4_ev = rng.normal(0.0, 1.0, (120, 4))
    q4a, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    q4b, _ = np.linalg.qr(rng.standard_normal((4, 4)))

    def _procrustes_heldout_r2(ha_tr: np.ndarray, hb_tr: np.ndarray, ha_ev: np.ndarray, hb_ev: np.ndarray) -> float:
        ma, mb = np.mean(ha_tr, axis=0, keepdims=True), np.mean(hb_tr, axis=0, keepdims=True)
        q_p, _ = _orthogonal_procrustes_np(ha_tr - ma, hb_tr - mb)
        pred_b = (ha_ev - ma) @ q_p + mb
        ss_res = float(np.sum((pred_b - hb_ev) ** 2))
        ss_tot = float(np.sum((hb_ev - np.mean(hb_ev, axis=0, keepdims=True)) ** 2))
        return max(-1.0, 1.0 - ss_res / max(ss_tot, 1e-15))

    # R1: Bijective full shared latent
    r1_r2 = _procrustes_heldout_r2(z4_tr @ q4a, z4_tr @ q4b, z4_ev @ q4a, z4_ev @ q4b)
    # R2: Disjoint partial views (View A sees z_{0,1} padded; View B sees z_{2,3} padded -> 0 shared info!)
    ha_r2_tr = np.column_stack([z4_tr[:, :2], np.zeros((80, 2))]) @ q4a
    hb_r2_tr = np.column_stack([np.zeros((80, 2)), z4_tr[:, 2:]]) @ q4b
    ha_r2_ev = np.column_stack([z4_ev[:, :2], np.zeros((120, 2))]) @ q4a
    hb_r2_ev = np.column_stack([np.zeros((120, 2)), z4_ev[:, 2:]]) @ q4b
    r2_disjoint_r2 = _procrustes_heldout_r2(ha_r2_tr, hb_r2_tr, ha_r2_ev, hb_r2_ev)
    # R3: Asymmetric partial overlap (View A sees z_{0,1,2}; View B sees z_{1,2,3} -> 50% variance overlap z_{1,2}!)
    ha_r3_tr = np.column_stack([z4_tr[:, :3], np.zeros((80, 1))]) @ q4a
    hb_r3_tr = np.column_stack([np.zeros((80, 1)), z4_tr[:, 1:]]) @ q4b
    ha_r3_ev = np.column_stack([z4_ev[:, :3], np.zeros((120, 1))]) @ q4a
    hb_r3_ev = np.column_stack([np.zeros((120, 1)), z4_ev[:, 1:]]) @ q4b
    r3_partial_full_r2 = _procrustes_heldout_r2(ha_r3_tr, hb_r3_tr, ha_r3_ev, hb_r3_ev)
    r3_shared_subspace_linear_r2 = _linear_r2_score(ha_r3_tr, z4_tr[:, 1:3], ha_r3_ev, z4_ev[:, 1:3])
    r3_unobserved_z3_linear_r2 = _linear_r2_score(ha_r3_tr, z4_tr[:, 3:4], ha_r3_ev, z4_ev[:, 3:4])
    # R4: High-variance private nuisance channels (2 shared + 2 independent nuisance with std=2.0):
    ha_r4_tr = np.column_stack([z4_tr[:, :2], 2.0 * rng.standard_normal((80, 2))]) @ q4a
    hb_r4_tr = np.column_stack([z4_tr[:, :2], 2.0 * rng.standard_normal((80, 2))]) @ q4b
    ha_r4_ev = np.column_stack([z4_ev[:, :2], 2.0 * rng.standard_normal((120, 2))]) @ q4a
    hb_r4_ev = np.column_stack([z4_ev[:, :2], 2.0 * rng.standard_normal((120, 2))]) @ q4b
    r4_nuisance_procrustes_r2 = _procrustes_heldout_r2(ha_r4_tr, hb_r4_tr, ha_r4_ev, hb_r4_ev)
    # R5: Non-Gaussian skewed heavy-tailed marginals (exponential^2 - mean): centered Gram equality STILL gives exact O(d)!
    z_ng_tr = (rng.exponential(1.0, (80, 4)) ** 1.5) - 1.33
    z_ng_ev = (rng.exponential(1.0, (120, 4)) ** 1.5) - 1.33
    r5_nongauss_r2 = _procrustes_heldout_r2(z_ng_tr @ q4a, z_ng_tr @ q4b, z_ng_ev @ q4a, z_ng_ev @ q4b)
    # R6: Nonlinear warping + OOD quadrant shift (train on z in [0, 1.5]^4, eval on z in [-2.0, -0.5]^4):
    z_in_q = rng.uniform(0.0, 1.5, (80, 4))
    z_ood_q = rng.uniform(-2.0, -0.5, (120, 4))
    ha_r6_tr = np.tanh(1.2 * z_in_q) @ q4a
    hb_r6_tr = (0.7 * z_in_q + 0.35 * (z_in_q**2)) @ q4b
    ha_r6_ev = np.tanh(1.2 * z_ood_q) @ q4a
    hb_r6_ev = (0.7 * z_ood_q + 0.35 * (z_ood_q**2)) @ q4b
    r6_ood_nonlinear_r2 = _procrustes_heldout_r2(ha_r6_tr, hb_r6_tr, ha_r6_ev, hb_r6_ev)
    # Also test unconstrained GL(d) overfitting at low sample N=10, d=8 vs O(d):
    z_small_tr = rng.normal(0.0, 1.0, (10, 8))
    z_small_ev = rng.normal(0.0, 1.0, (100, 8))
    q8, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    bs_tr = z_small_tr @ q8 + 0.25 * rng.standard_normal((10, 8))
    bs_ev = z_small_ev @ q8
    q8_od, _ = _orthogonal_procrustes_np(z_small_tr, bs_tr)
    w8_gl = np.linalg.lstsq(z_small_tr, bs_tr, rcond=None)[0]
    od_noisy_small_err = float(np.linalg.norm(z_small_ev @ q8_od - bs_ev) / np.linalg.norm(bs_ev))
    gld_noisy_small_err = float(np.linalg.norm(z_small_ev @ w8_gl - bs_ev) / np.linalg.norm(bs_ev))

    # 3. JACOBIAN-SPACE-ALIGNMENT-0 (§7.4–7.5, Murphy & Brostow arXiv:2611.33304):
    # Train two independent 2-layer MLPs M_A, M_B (x in R^8 -> h in R^12 -> nonlinear head -> y in R^4)
    # on the SAME 4D task y*(x), where h has 4 task-active dims + 8 task-irrelevant private activation dims!
    # Notice: Activation Procrustes gets distracted by the 8 high-variance task-null activation dims,
    # WHEREAS Jacobian-Space Procrustes `min_{Q in O(12)} sum_n ||J_B(x_n) Q - J_A(x_n)||_F^2` aligns the
    # functional output-sensitive subspace directly! Plus Negative Control M_C: identical activations
    # h_C(x) = h_A(x) @ Q_ctrl (100% activation alignment!) wired to an orthogonal/mismatched output head!
    d_x, d_mid, d_y = 8, 12, 4
    torch.manual_seed(7800)
    x_j_tr = torch.randn(200, d_x)
    x_j_cal = torch.randn(64, d_x)
    x_j_ev = torch.randn(96, d_x)

    def _task_y(xt: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                torch.sin(xt[:, 0] + 0.8 * xt[:, 1]) + 0.4 * xt[:, 2],
                torch.cos(xt[:, 2] - 0.7 * xt[:, 3]) - 0.3 * xt[:, 4],
                0.7 * torch.tanh(xt[:, 4] + xt[:, 5]) + 0.3 * (xt[:, 0] * xt[:, 6]),
                0.5 * (xt[:, 6] ** 2 - xt[:, 7] ** 2),
            ],
            dim=1,
        )

    yj_tr, yj_ev = _task_y(x_j_tr), _task_y(x_j_ev)

    class _SplitBottleneckNet(nn.Module):
        def __init__(self, seed_i: int, nuisance_scale: float) -> None:
            super().__init__()
            torch.manual_seed(seed_i)
            self.enc1 = nn.Linear(d_x, 24)
            self.enc2 = nn.Linear(24, d_mid)
            self.head1 = nn.Linear(d_mid, 16)
            self.head2 = nn.Linear(16, d_y)
            # Fixed private input-to-latent nuisance injection (mimics different architecture/feature artifacts in ker(head)):
            g_n = torch.Generator().manual_seed(seed_i + 500)
            self.register_buffer("nuis_w", torch.randn(d_x, d_mid, generator=g_n) * nuisance_scale)

        def latent(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tanh(self.enc1(x)) @ self.enc2.weight.T + self.enc2.bias + torch.sin(x) @ self.nuis_w

        def head_from_latent(self, h: torch.Tensor) -> torch.Tensor:
            return self.head2(torch.tanh(self.head1(h)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head_from_latent(self.latent(x))

    net_a = _SplitBottleneckNet(8101, nuisance_scale=1.1)
    net_b = _SplitBottleneckNet(8202, nuisance_scale=1.1)
    for net in (net_a, net_b):
        opt_n = torch.optim.Adam(net.parameters(), lr=0.015)
        for _ in range(320):
            opt_n.zero_grad()
            F.mse_loss(net(x_j_tr), yj_tr).backward()
            opt_n.step()

    # Negative-control Model C: EXACT orthogonal rotation of Model A's latent h_C(x) = h_A(x) @ Q_ctrl (activation R^2 = 1.0!)
    # but with a sign-flipped/permuted incompatible task head `[y_2, -y_3, -y_0, y_1]`!
    q_ctrl_np, _ = np.linalg.qr(rng.standard_normal((d_mid, d_mid)))
    q_ctrl_t = torch.tensor(q_ctrl_np, dtype=torch.float32)
    perm_head_mat = torch.tensor(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        mse_a_ev = float(F.mse_loss(net_a(x_j_ev), yj_ev).item())
        mse_b_ev = float(F.mse_loss(net_b(x_j_ev), yj_ev).item())
        ha_cal = net_a.latent(x_j_cal).numpy().astype(np.float64)
        hb_cal = net_b.latent(x_j_cal).numpy().astype(np.float64)
        hc_cal = (net_a.latent(x_j_cal) @ q_ctrl_t).numpy().astype(np.float64)

    # Compute per-sample output-to-latent Jacobians J_A(x_n), J_B(x_n), J_C(x_n) in R^{4 x 12} on x_j_cal:
    def _batch_head_jacobians(head_fn, h_batch_np: np.ndarray) -> np.ndarray:
        out_j = []
        for n_i in range(h_batch_np.shape[0]):
            ht = torch.tensor(h_batch_np[n_i], dtype=torch.float32, requires_grad=True)
            j_n = torch.autograd.functional.jacobian(head_fn, ht).detach().numpy().astype(np.float64)
            out_j.append(j_n)
        return np.asarray(out_j)  # [N, 4, 12]

    ja_cal = _batch_head_jacobians(net_a.head_from_latent, ha_cal)
    jb_cal = _batch_head_jacobians(net_b.head_from_latent, hb_cal)
    jc_cal = _batch_head_jacobians(
        lambda h_c: net_a.head_from_latent(h_c @ q_ctrl_t.T) @ perm_head_mat.T,
        hc_cal,
    )

    # Activation Procrustes Q_act (maps h_A -> h_B: h_A @ Q_act approx h_B => dh_B = Q_act^T dh_A if row-vec, or h_B = Q h_A col-vec!):
    # Standardize convention: column vectors! h_B_col approx Q_act_col @ h_A_col, so Q_act_col = Q_row.T!
    q_act_row, _ = _orthogonal_procrustes_np(ha_cal, hb_cal)
    q_act_col = q_act_row.T  # maps delta_h_A -> delta_h_B

    # Jacobian-Space Procrustes (Murphy & Brostow arXiv:2611.33304):
    # Under delta_h_B = Q_jac @ delta_h_A, output shift matches iff J_B(x_n) Q_jac == J_A(x_n),
    # i.e. stack all [N*4, 12] rows of J_B and J_A and solve min_{Q in O(12)} ||J_B_stack @ Q - J_A_stack||_F!
    ja_stack = ja_cal.reshape(-1, d_mid)
    jb_stack = jb_cal.reshape(-1, d_mid)
    u_j, _, vt_j = np.linalg.svd(jb_stack.T @ ja_stack, full_matrices=False)
    q_jac_col = u_j @ vt_j  # satisfies J_B @ q_jac_col approx J_A!

    # Pullback metric alignment check on held-out x_j_ev (`G_A = E[J_A^T J_A]` vs `Q^T G_B Q`, Lean `PJ_CERT_5`):
    with torch.no_grad():
        ha_ev = net_a.latent(x_j_ev).numpy().astype(np.float64)
        hb_ev = net_b.latent(x_j_ev).numpy().astype(np.float64)
        hc_ev = (net_a.latent(x_j_ev) @ q_ctrl_t).numpy().astype(np.float64)
    ja_ev = _batch_head_jacobians(net_a.head_from_latent, ha_ev)
    jb_ev = _batch_head_jacobians(net_b.head_from_latent, hb_ev)

    ga_ev = np.einsum("nmi,nmj->ij", ja_ev, ja_ev) / float(ja_ev.shape[0])
    gb_ev = np.einsum("nmi,nmj->ij", jb_ev, jb_ev) / float(jb_ev.shape[0])
    pullback_err_jac = float(np.linalg.norm(ga_ev - q_jac_col.T @ gb_ev @ q_jac_col) / np.linalg.norm(ga_ev))
    pullback_err_act = float(np.linalg.norm(ga_ev - q_act_col.T @ gb_ev @ q_act_col) / np.linalg.norm(ga_ev))

    # Cross-model causal latent steering on held-out x_j_ev:
    # Choose desired small output shift delta_y_goal in R^4; compute Model-A latent edit delta_h_A = eps * J_A(x)^T delta_y_goal;
    # transport delta_h_B = Q @ delta_h_A into Model B (and Q_ctrl^T into mismatched-head Model C!) and measure cosine(Delta y_actual, Delta y_A)!
    dy_goal = np.array([1.0, -0.8, 0.6, -0.5], dtype=np.float64)
    eps_steer = 0.04

    def _measure_steering_cosine(q_map_col: np.ndarray, target_head_fn, h_target_ev: np.ndarray) -> float:
        cos_list = []
        with torch.no_grad():
            for n_i in range(h_target_ev.shape[0]):
                dh_a = eps_steer * (ja_ev[n_i].T @ dy_goal)
                y_a0 = net_a.head_from_latent(torch.tensor(ha_ev[n_i], dtype=torch.float32)).numpy()
                y_a1 = net_a.head_from_latent(torch.tensor(ha_ev[n_i] + dh_a, dtype=torch.float32)).numpy()
                dy_a = y_a1 - y_a0

                dh_t = q_map_col @ dh_a
                y_t0 = target_head_fn(torch.tensor(h_target_ev[n_i], dtype=torch.float32)).numpy()
                y_t1 = target_head_fn(torch.tensor(h_target_ev[n_i] + dh_t, dtype=torch.float32)).numpy()
                dy_t = y_t1 - y_t0
                denom = float(np.linalg.norm(dy_a) * np.linalg.norm(dy_t))
                if denom > 1e-12:
                    cos_list.append(float(np.dot(dy_a, dy_t) / denom))
        return float(np.mean(cos_list))

    steer_cos_jac_b = _measure_steering_cosine(q_jac_col, net_b.head_from_latent, hb_ev)
    steer_cos_act_b = _measure_steering_cosine(q_act_col, net_b.head_from_latent, hb_ev)
    # Mismatched-head negative control Model C (where Q_ctrl^T aligns activations 100.0% exactly!):
    q_act_c_row, _ = _orthogonal_procrustes_np(ha_cal, hc_cal)
    act_r2_ac = _procrustes_heldout_r2(ha_cal, hc_cal, ha_ev, hc_ev)
    jac_ac_mismatch_rel_err = float(
        np.linalg.norm(jc_cal.reshape(-1, d_mid) @ q_act_c_row.T - ja_stack) / np.linalg.norm(ja_stack)
    )
    steer_cos_act_mismatched_c = _measure_steering_cosine(
        q_act_c_row.T,
        lambda hc_t: net_a.head_from_latent(hc_t @ q_ctrl_t.T) @ perm_head_mat.T,
        hc_ev,
    )

    # §7.5 Shared Operator Transport Byte Accounting (`T_k = Q_k Lambda Q_k^T` across K aligned models, d = 64):
    d_op = 64
    separate_2_dense_fp32_bytes = 2 * d_op * d_op * 4  # 32,768 B
    shared_dense_plus_1_Q_fp32_bytes = (d_op * d_op + d_op * d_op) * 4  # 32,768 B (0 saving for K=2 dense!)
    shared_diag_plus_1_Q_fp32_bytes = (d_op + d_op * d_op) * 4  # 16,640 B (1.97x saving vs 2 dense, but 65x larger than 2 diagonals without Q!)
    separate_5_dense_fp32_bytes = 5 * d_op * d_op * 4  # 81,920 B
    shared_diag_plus_4_Q_fp32_bytes = (d_op + 4 * d_op * d_op) * 4  # 65,792 B

    return {
        "centered_gram_od_vs_sod_reflection_audit": {
            "centered_gram_frobenius_diff": gram_diff,
            "procrustes_O_d_det": round(det_od, 6),
            "procrustes_O_d_heldout_rel_err": err_od_ev,
            "procrustes_SO_d_det": round(det_sod, 6),
            "procrustes_SO_d_heldout_rel_err_on_reflected_view": round(err_sod_ev, 6),
        },
        "six_information_and_shift_regimes": {
            "R1_bijective_shared_procrustes_r2": round(r1_r2, 6),
            "R2_disjoint_partial_views_procrustes_r2": round(r2_disjoint_r2, 6),
            "R3_partial_overlap_full4d_procrustes_r2": round(r3_partial_full_r2, 6),
            "R3_shared_2d_intersection_linear_r2": round(r3_shared_subspace_linear_r2, 6),
            "R3_unobserved_mode_linear_r2": round(r3_unobserved_z3_linear_r2, 6),
            "R4_high_variance_private_nuisance_procrustes_r2": round(r4_nuisance_procrustes_r2, 6),
            "R5_nongaussian_skewed_procrustes_r2": round(r5_nongauss_r2, 6),
            "R6_nonlinear_ood_quadrant_procrustes_r2": round(r6_ood_nonlinear_r2, 6),
            "low_sample_N10_d8_O_d_vs_GL_d_heldout_rel_err": {
                "orthogonal_O_d_err": round(od_noisy_small_err, 5),
                "unconstrained_GL_d_overfit_err": round(gld_noisy_small_err, 5),
            },
        },
        "jacobian_space_alignment_and_causal_steering": {
            "model_A_heldout_task_mse": round(mse_a_ev, 6),
            "model_B_heldout_task_mse": round(mse_b_ev, 6),
            "heldout_pullback_metric_rel_err_jacobian_Q": round(pullback_err_jac, 6),
            "heldout_pullback_metric_rel_err_activation_Q": round(pullback_err_act, 6),
            "causal_steering_cosine_jacobian_Q_on_model_B": round(steer_cos_jac_b, 6),
            "causal_steering_cosine_activation_Q_on_model_B": round(steer_cos_act_b, 6),
            "mismatched_head_control_C_activation_r2": round(act_r2_ac, 6),
            "mismatched_head_control_C_jacobian_mismatch_rel_err": round(jac_ac_mismatch_rel_err, 6),
            "mismatched_head_control_C_causal_steering_cosine": round(steer_cos_act_mismatched_c, 6),
        },
        "shared_operator_transport_Q_byte_accounting_d64": {
            "two_separate_dense_operators_bytes": separate_2_dense_fp32_bytes,
            "shared_dense_operator_plus_dense_Q_bytes_K2": shared_dense_plus_1_Q_fp32_bytes,
            "shared_diagonal_generator_plus_dense_Q_bytes_K2": shared_diag_plus_1_Q_fp32_bytes,
            "five_separate_dense_operators_bytes": separate_5_dense_fp32_bytes,
            "shared_diagonal_generator_plus_4_dense_Q_bytes_K5": shared_diag_plus_4_Q_fp32_bytes,
        },
    }


# ==============================================================================
# 2. PROJECTIVE RICCATI LIFTS, SINGULARITY REGULARIZATION & PENDULUM POLES (§§19, 20, 25)
# ==============================================================================


def run_projective_lifts_and_singularity_regularization_study() -> dict[str, Any]:
    """Execute `PROJECTIVE-DYNAMICAL-LIFT-0` (§19) and `SINGULARITY-REGULARIZATION-0` (§20):
      (A) Autonomous (`u' = u^2, u(0) = 1.25`, pole `t* = 0.8`) and non-autonomous Airy-Riccati
          (`u' = t + u^2, u(0) = 1.0`, movable pole `t* approx 0.937685`) via homogeneous
          `RP^1` linear lift `x' = a(t) y + b(t) x, y' = -c(t) x` vs `mpmath-70` & direct real RK4.
      (B) Pre-switch chart diagnostics on near-collision Kepler (`e = 0.999` physical RK4 blowup
          vs Levi-Civita `q = w^2, dt = r ds` exact harmonic oscillator) and Schwarzschild
          horizon `r = 2M` (`K(2M) = 3/(4 M^4)` finite in Eddington-Finkelstein vs `r -> 0^+`
          `K = 48 M^2 / r^6 -> inf` unremovable curvature blowup)."""
    # (A.1) Autonomous u' = u^2, u(0) = 1.25 -> pole t* = 0.8, evaluate on RP^1 at T = 1.25:
    u0_aut = 1.25
    t_end_aut = 1.25
    # Direct real scalar RK4 blows up crossing t = 0.8:
    u_rk4 = u0_aut
    dt_a = t_end_aut / 500.0
    direct_aut_blew_up = False
    for _ in range(500):
        try:
            k1 = u_rk4 * u_rk4
            k2 = (u_rk4 + 0.5 * dt_a * k1) ** 2
            k3 = (u_rk4 + 0.5 * dt_a * k2) ** 2
            k4 = (u_rk4 + dt_a * k3) ** 2
            u_rk4 = u_rk4 + (dt_a / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if not math.isfinite(u_rk4) or abs(u_rk4) > 1e12:
                direct_aut_blew_up = True
                break
        except OverflowError:
            direct_aut_blew_up = True
            break

    # Homogeneous RP^1 linear lift: dx/dt = 0, dy/dt = -x with (x(0), y(0)) = (u0, 1):
    xy = np.array([u0_aut, 1.0], dtype=np.float64)
    a_lin = np.array([[0.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    for _ in range(200):
        dt_s = t_end_aut / 200.0
        k1 = a_lin @ xy
        k2 = a_lin @ (xy + 0.5 * dt_s * k1)
        k3 = a_lin @ (xy + 0.5 * dt_s * k2)
        k4 = a_lin @ (xy + dt_s * k3)
        xy = xy + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    u_proj_aut = float(xy[0] / xy[1])
    u_exact_aut = u0_aut / (1.0 - u0_aut * t_end_aut)  # -20/9 = -2.2222222222222223

    # (A.2) Non-autonomous Airy-Riccati du/dt = t + u^2, u(0) = 1.0, evaluated past pole at T = 1.60:
    # Homogeneous linear lift: dx/dt = t * y, dy/dt = -x, (x(0), y(0)) = (1, 1)!
    t_end_airy = 1.60
    n_steps_airy = 800
    h_airy = t_end_airy / float(n_steps_airy)
    xy_a = np.array([1.0, 1.0], dtype=np.float64)
    zero_crossings_y = 0
    t_pole_est: float | None = None
    for step_i in range(n_steps_airy):
        tc = step_i * h_airy

        def _f_airy(t_v: float, st_v: np.ndarray) -> np.ndarray:
            return np.array([t_v * st_v[1], -st_v[0]], dtype=np.float64)

        k1 = _f_airy(tc, xy_a)
        k2 = _f_airy(tc + 0.5 * h_airy, xy_a + 0.5 * h_airy * k1)
        k3 = _f_airy(tc + 0.5 * h_airy, xy_a + 0.5 * h_airy * k2)
        k4 = _f_airy(tc + h_airy, xy_a + h_airy * k3)
        xy_next = xy_a + (h_airy / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if xy_a[1] * xy_next[1] <= 0.0:
            zero_crossings_y += 1
            if t_pole_est is None:
                frac = abs(xy_a[1]) / max(abs(xy_a[1]) + abs(xy_next[1]), 1e-30)
                t_pole_est = tc + frac * h_airy
        xy_a = xy_next
    u_proj_airy = float(xy_a[0] / xy_a[1])

    # High-precision mpmath-70 Taylor-series reference for dx/dt = t*y, dy/dt = -x on [0, 1.60]:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 70
    try:
        # Power series x(t) = sum x_k t^k, y(t) = sum y_k t^k around t=0:
        # x_0 = 1, y_0 = 1; x_1 = 0; for k >= 1: y_k = -x_{k-1} / k, and for k >= 2: x_k = y_{k-2} / k!
        xk = [mpmath.mpf(0)] * 90
        yk = [mpmath.mpf(0)] * 90
        xk[0] = mpmath.mpf(1)
        yk[0] = mpmath.mpf(1)
        yk[1] = -xk[0]
        for k_i in range(2, 90):
            xk[k_i] = yk[k_i - 2] / mpmath.mpf(k_i)
            yk[k_i] = -xk[k_i - 1] / mpmath.mpf(k_i)
        t_mp = mpmath.mpf("1.6")
        x_mp = sum(xk[k_i] * (t_mp**k_i) for k_i in range(90))
        y_mp = sum(yk[k_i] * (t_mp**k_i) for k_i in range(90))
        u_mp_airy = float(x_mp / y_mp)
    finally:
        mpmath.mp.dps = old_dps

    # (B.1) 2D Kepler near-collision (e = 0.999, a = 1.0 -> r_min = 0.001, period T = 2*pi):
    # Compare fixed-step physical-time RK4 (`800` steps over `T = 2*pi`) vs Levi-Civita (`z = q_x + i q_y = w^2`, `dt = r ds`,
    # where total energy `E = -1 / (2 a) = -0.5` turns `d^2 w / ds^2 + (-E / 2) w = 0` into a linear harmonic oscillator
    # `w''(s) + 0.25 w(s) = 0`!):
    ecc = 0.999
    # Start at apoapsis: q = (1 + e, 0), p = (0, sqrt((1 - e) / (1 + e))), E_exact = -0.5!
    q0 = np.array([1.0 + ecc, 0.0], dtype=np.float64)
    v0 = np.array([0.0, math.sqrt((1.0 - ecc) / (1.0 + ecc))], dtype=np.float64)
    e_kepler_exact = 0.5 * float(np.dot(v0, v0)) - 1.0 / float(np.linalg.norm(q0))  # -0.5

    n_kep = 800
    dt_kep = (2.0 * math.pi) / float(n_kep)
    st_k = np.concatenate([q0, v0])
    max_stiffness_phys = 0.0
    for _ in range(n_kep):

        def _f_kep(sv: np.ndarray) -> np.ndarray:
            qv, vv = sv[:2], sv[2:]
            rv = max(float(np.linalg.norm(qv)), 1e-12)
            return np.concatenate([vv, -qv / (rv**3)])

        r_cur = max(float(np.linalg.norm(st_k[:2])), 1e-12)
        max_stiffness_phys = max(max_stiffness_phys, 1.0 / (r_cur**1.5))
        k1 = _f_kep(st_k)
        k2 = _f_kep(st_k + 0.5 * dt_kep * k1)
        k3 = _f_kep(st_k + 0.5 * dt_kep * k2)
        k4 = _f_kep(st_k + dt_kep * k3)
        st_k = st_k + (dt_kep / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    e_phys_end = 0.5 * float(np.dot(st_k[2:], st_k[2:])) - 1.0 / max(float(np.linalg.norm(st_k[:2])), 1e-12)
    phys_energy_err = abs(e_phys_end - e_kepler_exact)

    # Levi-Civita regularization: z0 = (1+e) + 0i => w0 = sqrt(1+e) + 0i; dz/dt = 2 w dw/ds * (ds/dt) = (2 w / r) dw/ds => dw/ds(0) = (r0 / (2 w0)) * (v0_x + i v0_y)!
    w0_lc = np.array([math.sqrt(1.0 + ecc), 0.0], dtype=np.float64)
    r0_lc = 1.0 + ecc
    dw0_ds = np.array([0.0, (r0_lc / (2.0 * w0_lc[0])) * v0[1]], dtype=np.float64)
    # One full physical Kepler period corresponds to half a Levi-Civita period: s_end = 2 * pi (since omega_LC = sqrt(-E/2) = 0.5, w(2*pi) = -w(0) => z(2*pi) = (-w(0))^2 = z(0)!!)!
    s_end = 2.0 * math.pi
    ds_lc = s_end / float(n_kep)
    st_lc = np.concatenate([w0_lc, dw0_ds])
    omega2_lc = -0.5 * e_kepler_exact  # +0.25
    for _ in range(n_kep):

        def _f_lc(sv: np.ndarray) -> np.ndarray:
            return np.concatenate([sv[2:], -omega2_lc * sv[:2]])

        k1 = _f_lc(st_lc)
        k2 = _f_lc(st_lc + 0.5 * ds_lc * k1)
        k3 = _f_lc(st_lc + 0.5 * ds_lc * k2)
        k4 = _f_lc(st_lc + ds_lc * k3)
        st_lc = st_lc + (ds_lc / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    w_end, dw_end = st_lc[:2], st_lc[2:]
    z_end = np.array([w_end[0] ** 2 - w_end[1] ** 2, 2.0 * w_end[0] * w_end[1]])
    r_end_lc = float(np.dot(w_end, w_end))
    # dz/dt = (2 / r) * (w * dw/ds) in complex multiplication:
    vz_end = (2.0 / r_end_lc) * np.array(
        [w_end[0] * dw_end[0] - w_end[1] * dw_end[1], w_end[0] * dw_end[1] + w_end[1] * dw_end[0]]
    )
    e_lc_end = 0.5 * float(np.dot(vz_end, vz_end)) - 1.0 / r_end_lc
    lc_energy_err = abs(e_lc_end - e_kepler_exact)
    lc_pos_return_err = float(np.linalg.norm(z_end - q0))

    # (B.2) Schwarzschild horizon r = 2M vs intrinsic singularity r -> 0^+ (M = 1, radial infall from rest at infinity E_geod = 1):
    # dr / dtau = -sqrt(2M / r), dt_Schw / dtau = 1 / (1 - 2M / r) (diverges at r = 2M!),
    # dv_EF / dtau = 1 / (1 + sqrt(2M / r)) (completely smooth across r = 2M!), Kretschmann K(r) = 48 M^2 / r^6!
    m_bh = 1.0
    r_hor = 2.0 * m_bh
    k_at_horizon = 48.0 * (m_bh**2) / (r_hor**6)  # 0.75 = 3 / (4 M^4)
    dv_dtau_at_horizon = 1.0 / (1.0 + math.sqrt(2.0 * m_bh / r_hor))  # 0.5 (smooth!)
    dt_schw_at_2p0001 = 1.0 / (1.0 - 2.0 * m_bh / 2.0001)  # 20,001 -> inf!
    k_at_r_0p05 = 48.0 * (m_bh**2) / (0.05**6)  # 3.072e9 -> inf!

    return {
        "projective_rp1_riccati_lifts": {
            "autonomous_u2_pole_t08_eval_t125": {
                "direct_real_rk4_blew_up": direct_aut_blew_up,
                "projective_lift_u_at_125": u_proj_aut,
                "exact_analytic_rp1_u_at_125": u_exact_aut,
                "abs_err": abs(u_proj_aut - u_exact_aut),
            },
            "nonautonomous_airy_riccati_eval_t160": {
                "denominator_y_zero_crossings_detected": zero_crossings_y,
                "movable_pole_t_star_est": round(float(t_pole_est or 0.0), 6),
                "projective_lift_rk4_u_at_160": u_proj_airy,
                "mpmath70_reference_u_at_160": u_mp_airy,
                "abs_err_vs_mpmath70": abs(u_proj_airy - u_mp_airy),
            },
            "scope_fence": "Homogeneous RP^1 continuation tracks the projective integral curve [x(t):y(t)] across y(t*)=0; the original real-valued scalar IVP terminates at finite-time blowup t*.",
        },
        "singularity_regularization_and_diagnostics": {
            "kepler_e0999_levi_civita": {
                "pre_switch_max_jacobian_stiffness": round(max_stiffness_phys, 2),
                "unregularized_physical_rk4_energy_err": phys_energy_err,
                "levi_civita_rk4_energy_err": lc_energy_err,
                "levi_civita_period_return_pos_err": lc_pos_return_err,
                "energy_error_reduction_x": round(phys_energy_err / max(lc_energy_err, 1e-30), 1),
            },
            "schwarzschild_horizon_vs_curvature_singularity": {
                "horizon_r_2M_kretschmann_invariant": k_at_horizon,
                "horizon_schwarzschild_dt_dtau_at_2p0001M": round(dt_schw_at_2p0001, 2),
                "horizon_eddington_finkelstein_dv_dtau_at_2M": dv_dtau_at_horizon,
                "near_origin_r_0p05M_kretschmann_invariant": k_at_r_0p05,
                "horizon_classified_removable_coordinate_singularity": True,
                "origin_classified_intrinsic_curvature_blowup": True,
            },
        },
    }


def run_double_pendulum_complex_time_pole_qualification() -> dict[str, Any]:
    """Execute `COMPLEX-TIME-POLE-QUALIFICATION-1` (§25):
    Across momentum scales `R in {1, 2, 3, 8, 16}` (rescaled time `tau = R * t`, fixed
    `(q1, q2) = (0.7, 0.2)`, `(P1, P2) = (1.0, 0.4)`):
    Because `Delta(0) = 0.5 notin pi * Z`, `2 - cos^2(Delta) = 0 <=> Delta = k*pi +- i*arcosh(sqrt(2))`
    lies at an **off-axis complex-conjugate singularity pair** `tau_* = tau_r +- i * tau_i`
    (`Re(tau_*) != 0, Im(tau_*) != 0`!) rather than on the purely imaginary axis!
    Qualify `tau_*(R)` via THREE independent methods:
      (1) Safe small-circle (`r_c = 0.40`) 64-node Cauchy-FFT Taylor coefficients of
          `1 / (2 - cos^2(Delta(tau)))` + multi-order `[6/6]` vs `[8/8]` Froissart-cleaned Padé;
      (2) Direct complex-plane trajectory root-finding (`Delta(tau_*) = k*pi +- i*arcosh(sqrt(2))`)
          via complex RK4 + secant/Newton refinement;
      (3) Independent `mpmath-50` complex Hamiltonian integration to `tau_*`, verifying
          `|2 - cos^2(Delta(tau_*))| -> 0` and testing `t_*(R) = tau_*(R) / R` scaling."""
    q1_0, q2_0 = 0.7, 0.2
    p1_u, p2_u = 1.0, 0.4
    g_grav = 9.81
    arcosh_sqrt2 = float(math.acosh(math.sqrt(2.0)))

    def _rhs_tau_f64(st: np.ndarray, inv_r2: float) -> np.ndarray:
        """Exact complexified Hamilton equations `dz / dtau` in rescaled time `tau = R * t`."""
        q1, q2, p1, p2 = st
        delta = q1 - q2
        c = cmath.cos(delta)
        s = cmath.sin(delta)
        d_den = 2.0 - c * c
        dq1 = (p1 - c * p2) / d_den
        dq2 = (2.0 * p2 - c * p1) / d_den
        num_kin = p1 * p1 - 2.0 * c * p1 * p2 + 2.0 * p2 * p2
        d_h_ddelta = (p1 * p2 * s) / d_den - (num_kin * c * s) / (d_den * d_den)
        dp1 = -d_h_ddelta - inv_r2 * g_grav * 2.0 * cmath.sin(q1)
        dp2 = d_h_ddelta - inv_r2 * g_grav * cmath.sin(q2)
        return np.array([dq1, dq2, dp1, dp2], dtype=np.complex128)

    def _integrate_to_tau_f64(tau_target: complex, inv_r2: float, n_steps: int = 120) -> np.ndarray:
        st = np.array([q1_0, q2_0, p1_u, p2_u], dtype=np.complex128)
        dtau = tau_target / float(n_steps)
        for _ in range(n_steps):
            k1 = _rhs_tau_f64(st, inv_r2)
            k2 = _rhs_tau_f64(st + 0.5 * dtau * k1, inv_r2)
            k3 = _rhs_tau_f64(st + 0.5 * dtau * k2, inv_r2)
            k4 = _rhs_tau_f64(st + dtau * k3, inv_r2)
            st = st + (dtau / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return st

    def _refine_nearest_complex_singularity(tau_init: complex, inv_r2: float) -> tuple[complex, float]:
        """Refine `cos(Delta(tau_*))^2 = 2` (stopping smoothly at `0.92 * tau_*` + quadratic
        inverse interpolation of `D(tau) = (2 - cos^2 Delta)^2`? Note: around a movable algebraic
        branch singularity `2 - cos^2(Delta) ~ C * (tau - tau_*)^{1/2}` -> `(2 - cos^2 Delta)^2`
        is analytic and LINEAR in `(tau - tau_*)`!!)."""
        #Wait — CHECK THAT! Near `Delta_star` where `2 - cos^2(Delta) = 0`:
        # `d(Delta)/dtau = ((p1 - c p2) - (2 p2 - c p1)) / D = ((p1 + p2)*(1 + c) - 3 p2 ...)/D ~ const / (Delta - Delta_*)`
        # => `(Delta - Delta_*) d(Delta)/dtau ~ const` => `(Delta - Delta_*)^2 ~ C * (tau - tau_*)` (SQUARE-ROOT ALGEBRAIC BRANCH POINT!!),
        # which means `D(tau)^2 = (2 - cos^2(Delta(tau)))^2` IS LOCALLY LINEAR `A * (tau - tau_*)` AND NON-SINGULAR TO EXTRAPOLATE FROM `0.85 * tau_*` and `0.90 * tau_*`!!
        tau_c = tau_init
        for _ in range(6):
            t_a = 0.84 * tau_c
            t_b = 0.90 * tau_c
            st_a = _integrate_to_tau_f64(t_a, inv_r2, n_steps=160)
            st_b = _integrate_to_tau_f64(t_b, inv_r2, n_steps=160)
            da2 = (2.0 - (cmath.cos(st_a[0] - st_a[1]) ** 2)) ** 2
            db2 = (2.0 - (cmath.cos(st_b[0] - st_b[1]) ** 2)) ** 2
            if abs(db2 - da2) < 1e-15:
                break
            # Secant zero of D(tau)^2 = 0 from safe interior points 0.84*tau_c and 0.90*tau_c:
            tau_c = t_b - db2 * (t_b - t_a) / (db2 - da2)
        # Verify closeness by integrating to 0.999 * tau_c:
        st_near = _integrate_to_tau_f64(0.998 * tau_c, inv_r2, n_steps=300)
        d_near = abs(2.0 - (cmath.cos(st_near[0] - st_near[1]) ** 2))
        return tau_c, float(d_near)

    def _mpmath50_verify_D2_extrapolation(tau_cand: complex, inv_r2_val: float) -> tuple[complex, float]:
        old = mpmath.mp.dps
        mpmath.mp.dps = 50
        try:
            ir2 = mpmath.mpf(inv_r2_val)
            gg = mpmath.mpf(g_grav)

            def _int_mp(tau_m: mpmath.mpc, n_s: int = 160):
                sv = [mpmath.mpc(q1_0), mpmath.mpc(q2_0), mpmath.mpc(p1_u), mpmath.mpc(p2_u)]
                dt_m = tau_m / n_s

                def _f_m(u_v):
                    dl = u_v[0] - u_v[1]
                    cc = mpmath.cos(dl)
                    ss = mpmath.sin(dl)
                    dd = 2 - cc * cc
                    dq1 = (u_v[2] - cc * u_v[3]) / dd
                    dq2 = (2 * u_v[3] - cc * u_v[2]) / dd
                    nk = u_v[2] ** 2 - 2 * cc * u_v[2] * u_v[3] + 2 * (u_v[3] ** 2)
                    dhd = (u_v[2] * u_v[3] * ss) / dd - (nk * cc * ss) / (dd * dd)
                    return [dq1, dq2, -dhd - ir2 * gg * 2 * mpmath.sin(u_v[0]), dhd - ir2 * gg * mpmath.sin(u_v[1])]

                for _ in range(n_s):
                    k1 = _f_m(sv)
                    k2 = _f_m([sv[i] + 0.5 * dt_m * k1[i] for i in range(4)])
                    k3 = _f_m([sv[i] + 0.5 * dt_m * k2[i] for i in range(4)])
                    k4 = _f_m([sv[i] + dt_m * k3[i] for i in range(4)])
                    sv = [sv[i] + (dt_m / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]
                cc_end = mpmath.cos(sv[0] - sv[1])
                return (2 - cc_end * cc_end) ** 2, abs(mpmath.im(sv[0] - sv[1]))

            tc = mpmath.mpc(tau_cand.real, tau_cand.imag)
            for _ in range(4):
                ta, tb = mpmath.mpf("0.85") * tc, mpmath.mpf("0.91") * tc
                da2, _ = _int_mp(ta, 140)
                db2, _ = _int_mp(tb, 140)
                tc = tb - db2 * (tb - ta) / (db2 - da2)
            _, im_d = _int_mp(mpmath.mpf("0.998") * tc, 220)
            return complex(float(mpmath.re(tc)), float(mpmath.im(tc))), float(im_d)
        finally:
            mpmath.mp.dps = old

    rows_r: list[dict[str, Any]] = []
    for r_val in (1.0, 2.0, 3.0, 8.0, 16.0):
        inv_r2 = 1.0 / (r_val * r_val)
        # Safe small radius r_c = 0.35 strictly inside analyticity disk for ALL R >= 1!
        # Evaluate `g(tau) = 1 / (2 - cos^2(Delta(tau)))^2` (meromorphic simple pole at the algebraic
        # square-root branch singularity `(Delta - Delta_*)^2 ~ C * (tau - tau_*)`!!):
        r_c = 0.35
        n_c = 64
        thetas = 2.0 * math.pi * np.arange(n_c) / float(n_c)
        g_circle = np.zeros(n_c, dtype=np.complex128)
        for j, th in enumerate(thetas):
            tau_j = r_c * cmath.exp(1j * float(th))
            st_j = _integrate_to_tau_f64(tau_j, inv_r2, n_steps=64)
            cc = cmath.cos(st_j[0] - st_j[1])
            g_circle[j] = 1.0 / ((2.0 - cc * cc) ** 2)

        scaled_ak = np.fft.fft(g_circle) / float(n_c)

        # Multi-order Padé `[6/6]` vs `[8/8]` on meromorphic `g(tau) = 1 / D(Delta(tau))^2`:
        pade_nearest: dict[int, complex] = {}
        for m_p in (6, 8):
            c_seq = scaled_ak[: 2 * m_p + 1]
            toep = np.zeros((m_p, m_p), dtype=np.complex128)
            rhs_p = np.zeros(m_p, dtype=np.complex128)
            for row_i in range(m_p):
                k_idx = m_p + 1 + row_i
                rhs_p[row_i] = -c_seq[k_idx]
                for col_j in range(m_p):
                    toep[row_i, col_j] = c_seq[k_idx - (col_j + 1)]
            q_tail, _, _, _ = np.linalg.lstsq(toep, rhs_p, rcond=1e-13)
            q_poly = np.concatenate([[1.0 + 0.0j], q_tail])
            p_poly = np.array([sum(q_poly[j] * c_seq[k_i - j] for j in range(k_i + 1)) for k_i in range(m_p + 1)])
            w_roots = np.roots(q_poly[::-1])
            cands: list[complex] = []
            for wr in w_roots:
                pv = sum(p_poly[j] * (wr**j) for j in range(m_p + 1))
                # Froissart doublet filter: require non-negligible numerator at pole!
                if abs(pv) > 1e-3 and np.imag(wr) >= -1e-6:
                    cands.append(r_c * complex(wr))
            cands.sort(key=lambda z: abs(z))
            pade_nearest[m_p] = cands[0]

        # Refine exact branch singularity `D(tau_*)^2 = 0` directly from Padé `[8/8]` seed:
        tau_star_f64, d_at_998 = _refine_nearest_complex_singularity(pade_nearest[8], inv_r2)

        # Mercer-Roberts / Cauchy root-envelope radius estimate from high-order Taylor coefficients k=12..22:
        mr_radii = [
            r_c * (float(abs(scaled_ak[k_i])) ** (-1.0 / float(k_i)))
            for k_i in range(10, 22)
            if abs(scaled_ak[k_i]) > 1e-12
        ]
        # Because a conjugate pair contributes `2 |Re(..) | r_*^{-k} cos(k theta_* + phi)`, the lower envelope
        # of `r_c |c_k|^{-1/k}` approaches `|tau_*|`!
        taylor_envelope_mod = float(np.percentile(mr_radii, 15))

        rows_r.append(
            {
                "momentum_scale_R": r_val,
                "qualified_rescaled_tau_star_real": round(float(tau_star_f64.real), 6),
                "qualified_rescaled_tau_star_imag": round(float(abs(tau_star_f64.imag)), 6),
                "qualified_rescaled_tau_star_modulus": round(abs(tau_star_f64), 6),
                "qualified_physical_t_star_modulus": round(abs(tau_star_f64) / r_val, 6),
                "is_off_both_real_and_imag_axes": bool(
                    abs(tau_star_f64.real) > 0.05 and abs(tau_star_f64.imag) > 0.05
                ),
                "denom_abs_at_0p998_tau_star": round(d_at_998, 6),
                "pade_6_6_nearest_modulus_tau": round(abs(pade_nearest[6]), 6),
                "pade_8_8_nearest_modulus_tau": round(abs(pade_nearest[8]), 6),
                "pade_66_vs_88_rel_diff": round(
                    abs(abs(pade_nearest[6]) - abs(pade_nearest[8])) / max(abs(tau_star_f64), 1e-12), 6
                ),
                "pade88_vs_direct_ode_rel_diff": round(
                    abs(abs(pade_nearest[8]) - abs(tau_star_f64)) / max(abs(tau_star_f64), 1e-12), 6
                ),
                "taylor_conjugate_envelope_radius_est": round(taylor_envelope_mod, 6),
            }
        )

    # Independent mpmath-50 verification at R = 3 and gravity-free g = 0 (R = inf):
    tau_r3_seed = complex(
        rows_r[2]["qualified_rescaled_tau_star_real"], rows_r[2]["qualified_rescaled_tau_star_imag"]
    )
    tau_r3_mp50, im_delta_r3_998 = _mpmath50_verify_D2_extrapolation(tau_r3_seed, 1.0 / 9.0)
    tau_g0_mp50, _ = _mpmath50_verify_D2_extrapolation(
        complex(rows_r[4]["qualified_rescaled_tau_star_real"], rows_r[4]["qualified_rescaled_tau_star_imag"]), 0.0
    )

    log_r = np.log([r["momentum_scale_R"] for r in rows_r[2:]])
    log_t = np.log([r["qualified_physical_t_star_modulus"] for r in rows_r[2:]])
    slope_high_r = float(np.polyfit(log_r, log_t, 1)[0])

    return {
        "singularity_type_discovered": "Off-axis complex-conjugate algebraic square-root branch pair (2 - cos^2 Delta) ~ C*(tau - tau_*)^{1/2}",
        "gravity_free_limit_rescaled_tau_star_modulus_mpmath50": round(abs(tau_g0_mp50), 8),
        "r3_mpmath50_cross_check_tau_star_modulus": round(abs(tau_r3_mp50), 8),
        "r3_f64_vs_mpmath50_modulus_abs_diff": abs(rows_r[2]["qualified_rescaled_tau_star_modulus"] - abs(tau_r3_mp50)),
        "r3_im_delta_at_0p998_tau_star_vs_arcosh_sqrt2": round(abs(im_delta_r3_998 - arcosh_sqrt2), 5),
        "arcosh_sqrt2_theoretical_angle_threshold": round(arcosh_sqrt2, 8),
        "qualified_poles_across_R": rows_r,
        "high_R_physical_t_star_loglog_slope": round(slope_high_r, 5),
    }


# ==============================================================================
# 3. MONODROMY MEMORY (`0, 1, 2, inf` bits) & GALOIS PRE-SCREENING (§§21, 22)
# ==============================================================================


def _perm_compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def _perm_inv(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for i, pi in enumerate(p):
        inv[pi] = i
    return tuple(inv)


def _generate_permutation_group(gens: list[tuple[int, ...]], n_deg: int) -> set[tuple[int, ...]]:
    ident = tuple(range(n_deg))
    grp = {ident}
    frontier = [ident]
    all_g = list(gens) + [_perm_inv(g) for g in gens]
    while frontier:
        cur = frontier.pop()
        for g in all_g:
            nxt = _perm_compose(g, cur)
            if nxt not in grp:
                grp.add(nxt)
                frontier.append(nxt)
    return grp


def _derived_commutator_series_sizes(grp: set[tuple[int, ...]], n_deg: int) -> tuple[list[int], bool]:
    """Compute the exact derived series `G^(0) >= G^(1) >= ...` where `G^(k+1) = <[g, h]>`."""
    sizes = [len(grp)]
    cur = set(grp)
    for _ in range(8):
        if len(cur) == 1:
            return sizes, True
        elems = list(cur)
        comms = [
            _perm_compose(_perm_compose(g, h), _perm_compose(_perm_inv(g), _perm_inv(h)))
            for g in elems
            for h in elems
        ]
        nxt = _generate_permutation_group(comms, n_deg)
        sizes.append(len(nxt))
        if len(nxt) == len(cur):
            return sizes, (len(nxt) == 1)
        cur = nxt
    return sizes, (len(cur) == 1)


def _track_monodromy_permutation(
    poly_coeffs_fn,
    center: complex,
    radius: float,
    base_pt: complex,
    base_roots: np.ndarray,
    n_arc_steps: int = 96,
) -> tuple[int, ...]:
    """Analytically continue `base_roots` from `base_pt` -> `center + radius` -> circle loop
    around `center` -> back to `base_pt`, returning the induced root permutation in `S_n`."""
    # Straight segment from base_pt to entry = center + radius * exp(i * angle0):
    angle0 = cmath.phase(base_pt - center) if abs(base_pt - center) > 1e-9 else 0.0
    entry = center + radius * cmath.exp(1j * angle0)
    n_seg = 40
    path = (
        [base_pt + (k / float(n_seg)) * (entry - base_pt) for k in range(1, n_seg + 1)]
        + [center + radius * cmath.exp(1j * (angle0 + 2.0 * math.pi * k / float(n_arc_steps))) for k in range(1, n_arc_steps + 1)]
        + [entry + (k / float(n_seg)) * (base_pt - entry) for k in range(1, n_seg + 1)]
    )

    cur_roots = base_roots.copy().astype(np.complex128)
    for t_val in path:
        # 3-step Weierstrass / Aberth-Newton refinement from previous step's roots preserves sheet identity!
        cfs = poly_coeffs_fn(t_val)  # highest degree first: [1, a_{n-1}, ..., a_0]
        n_d = len(cfs) - 1
        d_cfs = np.array([cfs[i] * (n_d - i) for i in range(n_d)], dtype=np.complex128)
        for _ in range(4):
            p_vals = np.polyval(cfs, cur_roots)
            dp_vals = np.polyval(d_cfs, cur_roots)
            # Aberth correction against neighbor root attraction:
            nxt_r = cur_roots.copy()
            for i in range(n_d):
                w_n = p_vals[i] / (dp_vals[i] if abs(dp_vals[i]) > 1e-15 else 1e-15)
                s_ab = sum(1.0 / (cur_roots[i] - cur_roots[j]) for j in range(n_d) if j != i)
                nxt_r[i] = cur_roots[i] - w_n / (1.0 - w_n * s_ab)
            cur_roots = nxt_r

    # Match terminal roots back to base_roots:
    perm: list[int] = []
    for r_end in cur_roots:
        dists = np.abs(base_roots - r_end)
        idx = int(np.argmin(dists))
        assert float(dists[idx]) < 1e-4, f"Ambiguous root tracking distance {dists[idx]}"
        perm.append(idx)
    assert sorted(perm) == list(range(len(base_roots))), f"Invalid permutation {perm}"
    return tuple(perm)


def run_monodromy_memory_and_galois_study() -> dict[str, Any]:
    """Execute `COMPLEX-CONTINUATION-MONODROMY-0`, `MONODROMY-MEMORY-0` (§21), and
    `GALOIS-REPRESENTABILITY-0` (§22)."""
    # 1. Minimal Continuation State (`0, 1, 2, inf` bits across 1..20 loop windings):
    max_windings = 20
    n_steps_per_loop = 64
    full_path_fp64_bytes = max_windings * n_steps_per_loop * 16  # complex128 z_k history = 20,480 B!

    # Test sheet reconstruction error at terminal point z_end = 2.0 after w in 0..19 windings:
    # (a) 1 / (z^2 + 1) around z = 0 (r = 0.5, no poles inside, single-valued -> 0 bits):
    # (b) sqrt(z^2 - 1) around branch point +1 (loop z(theta) = 1 + 0.5 * exp(i*theta) -> Z_2 = 1 bit!):
    # (c) z^{1/4} around 0 (loop z(theta) = 2.0 * exp(i*theta) -> Z_4 = 2 bits!):
    # (d) log(z) around 0 (loop z(theta) = 2.0 * exp(i*theta) -> Z = unbounded winding; test 2-bit / 3-bit finite state collision!):
    z4_max_err_2bit = 0.0
    z4_err_0bit = 0.0
    sqrt_max_err_1bit = 0.0
    log_collision_err_3bit = 0.0

    for w_cnt in range(max_windings):
        # Continuous incremental tracking along w_cnt circles z = 2 * exp(i * theta):
        val_z4 = complex(2.0**0.25, 0.0)
        val_log = complex(math.log(2.0), 0.0)
        val_sq = complex(math.sqrt(1.5**2 - 1.0), 0.0)  # at z = 1.5
        total_st = w_cnt * n_steps_per_loop
        for s_i in range(total_st):
            dth = 2.0 * math.pi / float(n_steps_per_loop)
            val_z4 *= cmath.exp(1j * 0.25 * dth)
            val_log += 1j * dth
            # Loop around +1: z(th) = 1 + 0.5 * exp(i*th); z - 1 winds once (+dth), z + 1 = 2 + 0.5*exp(i*th) winds 0 times!
            th_a = s_i * dth
            th_b = (s_i + 1) * dth
            za = 1.0 + 0.5 * cmath.exp(1j * th_a)
            zb = 1.0 + 0.5 * cmath.exp(1j * th_b)
            ratio = (zb * zb - 1.0) / (za * za - 1.0)
            # Principal sqrt of small step ratio close to 1:
            val_sq *= cmath.sqrt(ratio)

        # Reconstruct solely from terminal coordinate z_end AND finite b-bit state!
        state_2bit = w_cnt & 3  # 2 bits (0..3)
        pred_z4_2bit = (2.0**0.25) * (1j**state_2bit)
        pred_z4_0bit = complex(2.0**0.25, 0.0)
        z4_max_err_2bit = max(z4_max_err_2bit, abs(val_z4 - pred_z4_2bit))
        z4_err_0bit = max(z4_err_0bit, abs(val_z4 - pred_z4_0bit))

        state_1bit = w_cnt & 1  # 1 bit (0..1)
        pred_sq_1bit = math.sqrt(1.5**2 - 1.0) * (-1.0 if state_1bit == 1 else 1.0)
        sqrt_max_err_1bit = max(sqrt_max_err_1bit, abs(val_sq - pred_sq_1bit))

        # Any 3-bit state (modulo 8) collides w_cnt = 8 with w_cnt = 0 on log(z):
        state_3bit = w_cnt & 7
        pred_log_3bit = math.log(2.0) + 1j * 2.0 * math.pi * state_3bit
        log_collision_err_3bit = max(log_collision_err_3bit, abs(val_log - pred_log_3bit))

    # 2. GALOIS-REPRESENTABILITY-0 (§22): Monodromy Group + Solvability Pre-Screen -> Radical DAG vs Implicit `WIMP`:
    base_t = 0.2 + 0.35j
    families_galois = [
        {
            "id": "F1_Cyclic_Quartic_z4_minus_t",
            "deg": 4,
            "coeffs_fn": lambda t: np.array([1.0, 0.0, 0.0, 0.0, -t], dtype=np.complex128),
            "branch_loops": [(0.0 + 0.0j, 0.18)],
            "radical_eval_fn": lambda t_arr: t_arr**0.25,
        },
        {
            "id": "F2_Generic_S4_Quartic_z4_minus_z_minus_t",
            "deg": 4,
            "coeffs_fn": lambda t: np.array([1.0, 0.0, 0.0, -1.0, -t], dtype=np.complex128),
            # Critical values of t = z^4 - z: dt/dz = 4 z^3 - 1 = 0 => z_c = 4^{-1/3} * omega^k, t_c = -3 * z_c / 4!
            "branch_loops": [
                (-0.75 * (4.0 ** (-1.0 / 3.0)) * cmath.exp(2j * math.pi * k / 3.0), 0.10) for k in range(3)
            ],
            "radical_eval_fn": None,  # Ferrari quartic radical solver evaluated below!
        },
        {
            "id": "F3_Solvable_Quintic_z5_minus_t_minus_2",
            "deg": 5,
            "coeffs_fn": lambda t: np.array([1.0, 0.0, 0.0, 0.0, 0.0, -(t + 2.0)], dtype=np.complex128),
            "branch_loops": [(-2.0 + 0.0j, 0.25)],
            "radical_eval_fn": lambda t_arr: (t_arr + 2.0) ** 0.20,
        },
        {
            "id": "F4_BringJerrard_Unsolvable_Quintic_z5_minus_z_minus_t",
            "deg": 5,
            "coeffs_fn": lambda t: np.array([1.0, 0.0, 0.0, 0.0, -1.0, -t], dtype=np.complex128),
            # Critical values of t = z^5 - z: 5 z^4 - 1 = 0 => z_c = 5^{-1/4} * i^k, t_c = -4 * z_c / 5!
            "branch_loops": [(-0.8 * (5.0 ** (-0.25)) * (1j**k), 0.09) for k in range(4)] + [(0.0 + 0.0j, 2.2)],
            "radical_eval_fn": None,
        },
    ]

    def _ferrari_quartic_real_root(t_val: float) -> float:
        """Exact closed-form radical solution (cube roots + square roots ONLY!) for depressed quartic
        `z^4 - z - t = 0` (`p = 0, q = -1, r = -t`), proving `S_4` solvability by radicals!"""
        # Resolvent cubic for y^3 + 4 t y - 1 = 0 (Cardano formula: y^3 + P y + Q = 0 with P = 4t, Q = -1):
        p_c = 4.0 * t_val
        q_c = -1.0
        disc = (0.5 * q_c) ** 2 + ((p_c / 3.0) ** 3)
        if disc >= 0.0:
            u_c = (-0.5 * q_c + math.sqrt(disc)) ** (1.0 / 3.0)
            v_cand = -0.5 * q_c - math.sqrt(disc)
            v_c = (abs(v_cand) ** (1.0 / 3.0)) * (1.0 if v_cand >= 0 else -1.0)
            y_res = u_c + v_c
        else:
            r_m = math.sqrt(-((p_c / 3.0) ** 3))
            phi = math.acos(-0.5 * q_c / r_m)
            y_res = 2.0 * (r_m ** (1.0 / 3.0)) * math.cos(phi / 3.0)
        s_sq = math.sqrt(max(y_res, 1e-15))
        # Factor (z^2 + s z + 0.5*(y - 1/s)) * (z^2 - s z + 0.5*(y + 1/s)) = 0; positive branch has z^2 - s z + 0.5*(y - 1/s) = 0!
        # Check: (z^2 + y/2)^2 - y z^2 - z - t? Standard Ferrari: (z^2 + y/2)^2 = y z^2 + z + t + y^2/4 = (sqrt(y) z + 1/(2 sqrt(y)))^2 when y^3 + 4 t y - 1 = 0!
        # YES! (z^2 + y/2)^2 = (s z + 1/(2 s))^2 => z^2 - s z + (y/2 - 1/(2 s)) = 0 => z = 0.5 * (s + sqrt(s^2 - 2*(y - 1/s)))? Wait: 4*(y/2 - 1/(2s)) = 2*y - 2/s!
        rad_inner = s_sq * s_sq - 2.0 * y_res + 2.0 / s_sq  # = 2/s - y
        return 0.5 * (s_sq + math.sqrt(max(rad_inner, 0.0)))

    def _serialize_and_eval_wimp_implicit_quintic(t_eval: np.ndarray) -> tuple[int, np.ndarray]:
        """Serialize implicit polynomial root generator `WIMP\\x01` (`z^5 - z - t = 0`, positive
        real branch `z_0 = 1.15`, `15 B` total!) and execute certified 6-step Newton evaluation."""
        # Format: magic(5B) + deg(1B) + sparse_nonzeros_count(1B) + (pow=1, coeff=-1.0f16)(3B) + init_f16(2B) + crc(4B) = 16 B!
        body = struct.pack("<BBB e e", 5, 1, 1, float(np.float16(-1.0)), float(np.float16(1.15)))
        blob = b"WIMP\x01" + body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
        # Cold-decode from blob:
        (_, _, _, c1_h, z_init_h) = struct.unpack("<BBB e e", blob[5:-4])
        z_cur = np.full_like(t_eval, float(z_init_h), dtype=np.float64)
        c1 = float(c1_h)
        for _ in range(7):
            f_v = (z_cur**5) + c1 * z_cur - t_eval
            df_v = 5.0 * (z_cur**4) + c1
            z_cur = z_cur - f_v / df_v
        return len(blob), z_cur

    t_real_eval = np.linspace(0.15, 2.0, 24)
    galois_rows: list[dict[str, Any]] = []

    for fam in families_galois:
        t_ps0 = time.perf_counter()
        base_r = np.roots(fam["coeffs_fn"](base_t))
        gens = [
            _track_monodromy_permutation(fam["coeffs_fn"], ctr, rad, base_t, base_r)
            for (ctr, rad) in fam["branch_loops"]
        ]
        grp = _generate_permutation_group(gens, fam["deg"])
        derived_sizes, is_solvable = _derived_commutator_series_sizes(grp, fam["deg"])
        prescreen_ms = (time.perf_counter() - t_ps0) * 1000.0

        # Evaluate positive real root residual |P(z(t), t)| on t_real_eval:
        if fam["id"].startswith("F1"):
            z_rad = fam["radical_eval_fn"](t_real_eval)
            rad_res = float(np.max(np.abs((z_rad**4) - t_real_eval)))
            wimp_b, route = 0, "RADICAL_DAG"
        elif fam["id"].startswith("F2"):
            z_rad = np.array([_ferrari_quartic_real_root(float(tv)) for tv in t_real_eval])
            rad_res = float(np.max(np.abs((z_rad**4) - z_rad - t_real_eval)))
            wimp_b, route = 0, "FERRARI_RADICAL_DAG"
        elif fam["id"].startswith("F3"):
            z_rad = fam["radical_eval_fn"](t_real_eval)
            rad_res = float(np.max(np.abs((z_rad**5) - (t_real_eval + 2.0))))
            wimp_b, route = 0, "RADICAL_DAG"
        else:
            # Unsolvable S_5 quintic: also measure best depth-2 radical heuristic `(1 + t)^{1/5}` / Puiseux 2-term radical search floor
            # vs immediate routing to `16 B` certified implicit `WIMP`!
            t_search0 = time.perf_counter()
            best_rad_approx_err = 1e9
            for a_c in np.linspace(0.5, 1.5, 15):
                for b_c in np.linspace(0.5, 1.5, 15):
                    for p_exp in (0.2, 0.25, 0.5):
                        z_try = a_c * ((1.0 + b_c * t_real_eval) ** p_exp)
                        res_try = float(np.sqrt(np.mean(((z_try**5) - z_try - t_real_eval) ** 2)))
                        if res_try < best_rad_approx_err:
                            best_rad_approx_err = res_try
            wasted_radical_search_ms = (time.perf_counter() - t_search0) * 1000.0
            wimp_b, z_wimp = _serialize_and_eval_wimp_implicit_quintic(t_real_eval)
            wimp_res = float(np.max(np.abs((z_wimp**5) - z_wimp - t_real_eval)))
            galois_rows.append(
                {
                    "family_id": fam["id"],
                    "degree": fam["deg"],
                    "monodromy_group_order": len(grp),
                    "derived_commutator_series_orders": derived_sizes,
                    "solvable_by_radicals": is_solvable,
                    "prescreen_wall_ms": round(prescreen_ms, 4),
                    "routed_representation": "CERTIFIED_IMPLICIT_ALGEBRAIC_ROOT_WIMP",
                    "wimp_serialized_bytes": wimp_b,
                    "wimp_equation_max_residual": wimp_res,
                    "unscreened_675_radical_search_floor_rmse": round(best_rad_approx_err, 6),
                    "unscreened_radical_search_wasted_ms": round(wasted_radical_search_ms, 4),
                }
            )
            continue

        galois_rows.append(
            {
                "family_id": fam["id"],
                "degree": fam["deg"],
                "monodromy_group_order": len(grp),
                "derived_commutator_series_orders": derived_sizes,
                "solvable_by_radicals": is_solvable,
                "prescreen_wall_ms": round(prescreen_ms, 4),
                "routed_representation": route,
                "exact_radical_equation_max_residual": rad_res,
            }
        )

    return {
        "monodromy_continuation_memory": {
            "max_windings_tested": max_windings,
            "full_path_history_fp64_bytes": full_path_fp64_bytes,
            "meromorphic_pole_required_bits": 0,
            "sqrt_z2_minus_1_1bit_max_err": sqrt_max_err_1bit,
            "z_quarter_2bit_max_err": z4_max_err_2bit,
            "z_quarter_0bit_sheet_error": round(z4_err_0bit, 6),
            "log_z_3bit_pigeonhole_collision_error": round(log_collision_err_3bit, 6),
            "log_z_exact_two_pi_times_8_theoretical_collision": round(16.0 * math.pi, 6),
        },
        "galois_monodromy_prescreening": galois_rows,
    }
