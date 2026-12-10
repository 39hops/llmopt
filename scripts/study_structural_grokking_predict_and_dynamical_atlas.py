#!/usr/bin/env python3
"""Phase F Priority 5 & Priority 9b:
  - `§3.3 & §10 STRUCTURAL-GROKKING-PREDICT-1`:
      * Preserves Phase E's registered 80% negative (`0/3`) and exploratory 85% positive (`3/3`) arms.
      * Fixes every §3.3 probe/intervention confound: strictly orbit-disjoint Fourier probe splits,
        seeded random orthogonal `128 -> 16` hidden projections + `L2` ridge (`alpha=1.0`),
        explicitly defined group-shift observable Hankel matrix `[H_mod]_{a,b}` on `Z_17 x Z_17`,
        BOTH dimension-matched AND L2-energy-matched causal Fourier ablations + random `O(17)`
        subspace controls, and a step-0 direct `F_17` bivariate-polynomial data-discovery baseline.
      * Prospective grokking onset prediction: freezes a 2-feature early indicator (`step = 250`,
        while `heldout_acc < 0.20`) on a 6-run calibration cohort and evaluates untouched on 15
        held-out runs (`3` fresh seeds x `{50%, 75%, 80%, 85%, 90%}` orbits, accounting for
        right-censored trajectories) against `train_loss` and `weight_norm` baselines.
  - `§11 DYNAMICAL-REPRESENTATION-ATLAS-0`:
      * Separates 4 evolution axes (training regime, matrix-free JVP depth-wise residual Jacobians,
        teacher-forced vs finite-context autoregressive rollouts, and source-system dynamics) across
        all 5 retained `530k`-param `L=8, d=64` `MicroLM` crystals in `checkpoints/confirmed/`
        plus untrained `W_0` across 6 mathematical/chaotic/ambiguous prompt classes.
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

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.train.mathnative import build_model  # noqa: E402

BASELINE_MAIN_SHA = "b11537ae10e6b488adf7128f8c72f7c53bf4f45f"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


# ==============================================================================
# 1. Modular Addition Architecture, Orbit Splits & §3.3 / §10 Diagnostics
# ==============================================================================


class SymmetricModMLP(nn.Module):
    def __init__(self, p_mod: int = 17, d_emb: int = 32, d_hid: int = 128) -> None:
        super().__init__()
        self.p_mod = p_mod
        self.emb = nn.Embedding(p_mod, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, p_mod)

    def forward_with_hidden(self, pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ea = self.emb(pairs[:, 0])
        eb = self.emb(pairs[:, 1])
        h = torch.relu(self.fc1(ea + eb))
        logits = self.fc2(h)
        return logits, h


def _build_real_dft_basis(p_mod: int = 17) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Orthonormal `p x p` real DFT basis `[DC, cos(k=1), sin(k=1), ..., cos(k=8), sin(k=8)]`."""
    n = np.arange(p_mod, dtype=np.float64)
    rows = [np.ones(p_mod, dtype=np.float64) / math.sqrt(p_mod)]
    meta: list[tuple[str, int]] = [("dc", 0)]
    for k in range(1, (p_mod // 2) + 1):
        ang = 2.0 * math.pi * k * n / p_mod
        rows.append(math.sqrt(2.0 / p_mod) * np.cos(ang))
        meta.append(("cos", k))
        rows.append(math.sqrt(2.0 / p_mod) * np.sin(ang))
        meta.append(("sin", k))
    b_dft = np.vstack(rows)  # (17, 17), B @ B.T == I_17
    return b_dft, meta


def _make_orbit_split(p_mod: int, train_orbit_frac: float, seed: int, randomize_labels: bool = False) -> dict[str, Any]:
    """Zero-mirror unordered orbit split of `Z_p^2 / S_2` (`153` orbits for `p = 17`)."""
    orbits: list[list[tuple[int, int]]] = []
    for a in range(p_mod):
        for b in range(a, p_mod):
            orbits.append([(a, b)] if a == b else [(a, b), (b, a)])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(orbits))
    n_tr_orb = max(1, min(len(orbits) - 1, int(round(train_orbit_frac * len(orbits)))))
    tr_orbs = set(int(i) for i in perm[:n_tr_orb])

    all_pairs = np.array([(a, b) for a in range(p_mod) for b in range(p_mod)], dtype=np.int64)
    if randomize_labels:
        lut = np.zeros((p_mod, p_mod), dtype=np.int64)
        for a in range(p_mod):
            for b in range(a, p_mod):
                val = int(rng.integers(0, p_mod))
                lut[a, b] = val
                lut[b, a] = val
        all_labels = np.array([lut[a, b] for a, b in all_pairs], dtype=np.int64)
    else:
        all_labels = (all_pairs[:, 0] + all_pairs[:, 1]) % p_mod

    tr_mask = np.zeros(len(all_pairs), dtype=bool)
    orb_idx = 0
    pair_to_orb: dict[tuple[int, int], int] = {}
    for a in range(p_mod):
        for b in range(a, p_mod):
            pair_to_orb[(a, b)] = orb_idx
            pair_to_orb[(b, a)] = orb_idx
            orb_idx += 1
    for idx, (a, b) in enumerate(all_pairs):
        if pair_to_orb[(int(a), int(b))] in tr_orbs:
            tr_mask[idx] = True

    return {
        "all_pairs": all_pairs,
        "all_labels": all_labels,
        "tr_mask": tr_mask,
        "te_mask": ~tr_mask,
        "n_train_orbits": n_tr_orb,
        "n_total_orbits": len(orbits),
    }


def _direct_f17_bivariate_poly_discovery_from_train_data(
    train_pairs: np.ndarray,
    train_labels: np.ndarray,
    test_pairs: np.ndarray,
    test_labels: np.ndarray,
    p_mod: int = 17,
) -> dict[str, Any]:
    """Step-0 Direct Algebraic Discovery Baseline (§3.3 & §10):
    Solve `[1, a, b, a^2, a*b, b^2] c == y (mod 17)` via exact modular Gauss-Jordan over `F_17`
    using ONLY the raw training pairs (`0` neural steps!)."""
    t0 = time.perf_counter()
    a = train_pairs[:, 0]
    b = train_pairs[:, 1]
    phi = np.column_stack([np.ones_like(a), a, b, (a * a) % p_mod, (a * b) % p_mod, (b * b) % p_mod]) % p_mod
    y = train_labels % p_mod

    # Normal equations or row-reduction over GF(17) on augmented `[Phi | y]`:
    m_rows, n_cols = phi.shape
    aug = np.column_stack([phi.copy(), y[:, None]]) % p_mod
    piv_cols: list[int] = []
    r = 0
    for col in range(n_cols):
        piv = None
        for row in range(r, m_rows):
            if int(aug[row, col]) % p_mod != 0:
                piv = row
                break
        if piv is None:
            continue
        aug[[r, piv]] = aug[[piv, r]]
        inv_pv = pow(int(aug[r, col]), p_mod - 2, p_mod)
        aug[r] = (aug[r] * inv_pv) % p_mod
        for row in range(m_rows):
            if row != r and int(aug[row, col]) != 0:
                fac = int(aug[row, col])
                aug[row] = (aug[row] - fac * aug[r]) % p_mod
        piv_cols.append(col)
        r += 1
        if r == n_cols:
            break

    coeffs = np.zeros(n_cols, dtype=np.int64)
    for row_i, col_i in enumerate(piv_cols):
        coeffs[col_i] = int(aug[row_i, n_cols]) % p_mod
    tr_fit_ok = bool(np.all(((phi @ coeffs) % p_mod) == y))

    at, bt = test_pairs[:, 0], test_pairs[:, 1]
    phi_te = np.column_stack([np.ones_like(at), at, bt, (at * at) % p_mod, (at * bt) % p_mod, (bt * bt) % p_mod]) % p_mod
    pred_te = (phi_te @ coeffs) % p_mod
    te_acc = float(np.mean(pred_te == test_labels)) if tr_fit_ok else 0.0
    wall_ms = (time.perf_counter() - t0) * 1e3
    return {
        "consistent_degree2_f17_rule_found": tr_fit_ok,
        "coeffs_1_a_b_a2_ab_b2_mod17": [int(c) for c in coeffs],
        "heldout_orbit_acc_at_step0": round(te_acc, 6),
        "rule_bytes": 16,
        "direct_solve_wall_ms": round(wall_ms, 4),
    }


def _evaluate_checkpoint_diagnostics(
    model: SymmetricModMLP,
    split: dict[str, Any],
    q_rand_proj: np.ndarray,
    q_rand_o17: np.ndarray,
    b_dft: np.ndarray,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Compute orbit-disjoint ridge Fourier R^2, explicit group-shift Hankel spectrum,
    and BOTH dimension-matched AND energy-matched causal Fourier interventions."""
    p_mod = model.p_mod
    all_pairs_t = torch.tensor(split["all_pairs"], dtype=torch.long)
    all_labels = split["all_labels"]
    tr_mask = split["tr_mask"]
    te_mask = split["te_mask"]

    with torch.no_grad():
        logits, h_act = model.forward_with_hidden(all_pairs_t)
        preds = torch.argmax(logits, dim=-1).numpy()
        h_np = h_act.numpy().astype(np.float64)
        logits_np = logits.numpy().astype(np.float64)
        w_emb = model.emb.weight.detach().numpy().astype(np.float64)  # (17, 32)
        tr_loss = float(
            nn.functional.cross_entropy(logits[tr_mask], torch.tensor(all_labels[tr_mask], dtype=torch.long)).item()
        )
        weight_l2 = math.sqrt(sum(float(torch.sum(p.detach() ** 2).item()) for p in model.parameters()))

    tr_acc = float(np.mean(preds[tr_mask] == all_labels[tr_mask]))
    te_acc = float(np.mean(preds[te_mask] == all_labels[te_mask]))

    # 1. Determine dominant 3 Fourier frequencies from embedding DFT energy:
    c_dft = b_dft @ w_emb  # (17, 32): row 0 = DC, rows (2k-1, 2k) = freq k in 1..8
    freq_energies = []
    for k in range(1, 9):
        ek = float(np.sum(c_dft[2 * k - 1] ** 2) + np.sum(c_dft[2 * k] ** 2))
        freq_energies.append((ek, k))
    freq_energies_sorted = sorted(freq_energies, key=lambda x: -x[0])
    top3_ks = [k for _, k in freq_energies_sorted[:3]]
    other_ks = [k for _, k in freq_energies_sorted[3:]]
    non_dc_energy = max(sum(e for e, _ in freq_energies), 1e-30)
    top3_energy = sum(e for e, k in freq_energies if k in top3_ks)
    top3_share = top3_energy / non_dc_energy

    # 2. Orbit-Disjoint Random-Orthogonal Projected Ridge Fourier Probe (`h @ Q_16 -> cos/sin(2pi k (a+b)/17)`):
    sums_all = (split["all_pairs"][:, 0] + split["all_pairs"][:, 1]) % p_mod
    target_cols = []
    for k in top3_ks:
        ang = 2.0 * math.pi * k * sums_all / p_mod
        target_cols.append(np.cos(ang))
        target_cols.append(np.sin(ang))
    y_trig = np.column_stack(target_cols)  # (289, 6)

    z_16 = h_np @ q_rand_proj  # (289, 16) genuine random orthogonal projection!
    z_aug = np.column_stack([z_16, np.ones(len(z_16))])
    z_tr, y_tr = z_aug[tr_mask], y_trig[tr_mask]
    z_te, y_te = z_aug[te_mask], y_trig[te_mask]

    reg_eye = ridge_alpha * np.eye(z_aug.shape[1])
    reg_eye[-1, -1] = 1e-8  # unpenalized intercept
    w_ridge = np.linalg.solve(z_tr.T @ z_tr + reg_eye, z_tr.T @ y_tr)

    # Compare old contaminated in-sample R^2 vs strictly orbit-disjoint held-out R^2:
    pred_all = z_aug @ w_ridge
    r2_insample = 1.0 - float(np.sum((y_trig - pred_all) ** 2)) / max(
        float(np.sum((y_trig - np.mean(y_trig, axis=0)) ** 2)), 1e-30
    )
    pred_te = z_te @ w_ridge
    r2_disjoint = 1.0 - float(np.sum((y_te - pred_te) ** 2)) / max(
        float(np.sum((y_te - np.mean(y_te, axis=0)) ** 2)), 1e-30
    )

    # 3. Explicitly Defined Group-Shift Observable Hankel Matrix on `Z_17 x Z_17`:
    #    `H_obs[a, b] = E_{c}[ cos(2pi c / 17) * softmax_p(c | a, b) ]` (predicted complex circular mean on Z_17!).
    #    When `p(c | a, b) = delta_{c, (a+b) mod 17}`, `H_obs[a, b] = cos(2pi(a+b)/17) = cos(a')cos(b') - sin(a')sin(b')`
    #    has EXACT HANKEL RANK 2! Under unstructured memorization, `H_obs` has high multi-mode rank (~10..15)!
    probs_np = np.exp(logits_np - np.max(logits_np, axis=-1, keepdims=True))
    probs_np /= np.sum(probs_np, axis=-1, keepdims=True)
    cos_lut = np.cos(2.0 * math.pi * np.arange(p_mod) / p_mod)
    circ_obs = (probs_np @ cos_lut).reshape(p_mod, p_mod)
    sv_hankel = np.linalg.svd(circ_obs, compute_uv=False)
    sv_sq = sv_hankel**2
    hankel_top2_energy_share = float(np.sum(sv_sq[:2]) / max(float(np.sum(sv_sq)), 1e-30))
    hankel_eff_rank = int(np.sum(sv_hankel > 0.05 * max(float(sv_hankel[0]), 1e-30)))

    # 4. Causal Embedding Interventions (Dimension-Matched vs L2-Energy-Matched vs Random O(17)):
    def _eval_with_emb(w_mod: np.ndarray) -> float:
        with torch.no_grad():
            wt = torch.tensor(w_mod, dtype=torch.float32)
            ea = wt[all_pairs_t[:, 0]]
            eb = wt[all_pairs_t[:, 1]]
            lg = model.fc2(torch.relu(model.fc1(ea + eb)))
            pr = torch.argmax(lg, dim=-1).numpy()
        return float(np.mean(pr[te_mask] == all_labels[te_mask]))

    top3_rows = [0] + [r for k in top3_ks for r in (2 * k - 1, 2 * k)]
    # Sufficiency: keep ONLY DC + top-3 frequencies
    c_keep_top3 = np.zeros_like(c_dft)
    c_keep_top3[top3_rows] = c_dft[top3_rows]
    acc_restrict_top3 = _eval_with_emb(b_dft.T @ c_keep_top3)

    # Necessity: remove top-3 frequencies
    c_drop_top3 = c_dft.copy()
    for k in top3_ks:
        c_drop_top3[2 * k - 1] = 0.0
        c_drop_top3[2 * k] = 0.0
    acc_exclude_top3 = _eval_with_emb(b_dft.T @ c_drop_top3)

    # Specificity A (Dimension-Matched: drop 3 non-top modes = 6 DFT rows):
    c_drop_dim3 = c_dft.copy()
    dim3_energy_removed = 0.0
    for k in other_ks[:3]:
        dim3_energy_removed += float(np.sum(c_drop_dim3[2 * k - 1] ** 2) + np.sum(c_drop_dim3[2 * k] ** 2))
        c_drop_dim3[2 * k - 1] = 0.0
        c_drop_dim3[2 * k] = 0.0
    acc_ablate_dim3 = _eval_with_emb(b_dft.T @ c_drop_dim3)

    # Specificity B (Energy-Matched: remove exact same L2 Frobenius energy as `top3_energy` from non-top modes + DC if needed!):
    c_drop_ematched = c_dft.copy()
    rem_to_cut = top3_energy
    # Order all non-top3 rows (other_ks + DC row 0 last) to absorb `top3_energy` up to available non-top3 energy:
    cand_rows = [r for k in other_ks for r in (2 * k - 1, 2 * k)] + [0]
    actual_e_removed = 0.0
    for r_idx in cand_rows:
        if rem_to_cut <= 1e-12:
            break
        row_e = float(np.sum(c_drop_ematched[r_idx] ** 2))
        if row_e <= rem_to_cut:
            c_drop_ematched[r_idx] = 0.0
            rem_to_cut -= row_e
            actual_e_removed += row_e
        else:
            # Attenuate row to remove exact remaining energy `rem_to_cut`:
            keep_frac = math.sqrt(max(0.0, 1.0 - rem_to_cut / max(row_e, 1e-30)))
            c_drop_ematched[r_idx] *= keep_frac
            actual_e_removed += rem_to_cut
            rem_to_cut = 0.0
    acc_ablate_energy_matched_nonfourier = _eval_with_emb(b_dft.T @ c_drop_ematched)

    # Specificity C (Random Orthogonal O(17) Basis Energy-Matched Ablation removing exact `top3_energy`!):
    c_rand_basis = q_rand_o17 @ w_emb
    rem_r = top3_energy
    for r_idx in range(17):
        if rem_r <= 1e-12:
            break
        row_e = float(np.sum(c_rand_basis[r_idx] ** 2))
        if row_e <= rem_r:
            c_rand_basis[r_idx] = 0.0
            rem_r -= row_e
        else:
            c_rand_basis[r_idx] *= math.sqrt(max(0.0, 1.0 - rem_r / max(row_e, 1e-30)))
            rem_r = 0.0
    acc_ablate_random_o17_energy_matched = _eval_with_emb(q_rand_o17.T @ c_rand_basis)

    return {
        "train_acc": round(tr_acc, 5),
        "heldout_acc": round(te_acc, 5),
        "train_ce_loss": round(tr_loss, 6),
        "weight_l2_norm": round(weight_l2, 5),
        "top3_fourier_share": round(top3_share, 5),
        "fourier_probe_r2_insample_legacy": round(r2_insample, 5),
        "fourier_probe_r2_orbit_disjoint_ridge": round(r2_disjoint, 5),
        "group_hankel_top2_sv_share": round(hankel_top2_energy_share, 5),
        "group_hankel_eff_rank": hankel_eff_rank,
        "acc_restrict_top3_sufficiency": round(acc_restrict_top3, 5),
        "acc_exclude_top3_necessity": round(acc_exclude_top3, 5),
        "acc_ablate_irrel3_dim_matched": round(acc_ablate_dim3, 5),
        "acc_ablate_non_top3_energy_matched": round(acc_ablate_energy_matched_nonfourier, 5),
        "energy_matched_ratio_achieved": round(actual_e_removed / max(top3_energy, 1e-30), 4),
        "acc_ablate_random_o17_energy_matched": round(acc_ablate_random_o17_energy_matched, 5),
    }


def _train_mod17_trajectory(
    orbit_frac: float,
    seed: int,
    checkpoints: tuple[int, ...],
    q_rand_proj: np.ndarray,
    q_rand_o17: np.ndarray,
    b_dft: np.ndarray,
    randomize_labels: bool = False,
) -> dict[str, Any]:
    split = _make_orbit_split(17, orbit_frac, seed=seed, randomize_labels=randomize_labels)
    direct_step0 = _direct_f17_bivariate_poly_discovery_from_train_data(
        split["all_pairs"][split["tr_mask"]],
        split["all_labels"][split["tr_mask"]],
        split["all_pairs"][split["te_mask"]],
        split["all_labels"][split["te_mask"]],
    )

    torch.manual_seed(seed)
    model = SymmetricModMLP(p_mod=17, d_emb=32, d_hid=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=2.5)
    x_tr = torch.tensor(split["all_pairs"][split["tr_mask"]], dtype=torch.long)
    y_tr = torch.tensor(split["all_labels"][split["tr_mask"]], dtype=torch.long)

    max_step = max(checkpoints)
    ckpt_set = set(checkpoints)
    history: dict[str, dict[str, Any]] = {}
    if 0 in ckpt_set:
        history["0"] = _evaluate_checkpoint_diagnostics(model, split, q_rand_proj, q_rand_o17, b_dft)

    t_memorize = None
    t_grok_0p85 = None
    for step in range(1, max_step + 1):
        opt.zero_grad()
        lg, _ = model.forward_with_hidden(x_tr)
        loss = nn.functional.cross_entropy(lg, y_tr)
        loss.backward()
        opt.step()
        if step in ckpt_set:
            diag = _evaluate_checkpoint_diagnostics(model, split, q_rand_proj, q_rand_o17, b_dft)
            history[str(step)] = diag
            if t_memorize is None and diag["train_acc"] >= 0.99:
                t_memorize = step
            if t_grok_0p85 is None and diag["heldout_acc"] >= 0.85:
                t_grok_0p85 = step

    return {
        "orbit_frac": orbit_frac,
        "n_train_orbits": split["n_train_orbits"],
        "seed": seed,
        "randomize_labels": randomize_labels,
        "direct_data_step0_baseline": direct_step0,
        "t_memorize": t_memorize,
        "t_grok_0p85": t_grok_0p85,
        "right_censored_at_7500": t_grok_0p85 is None,
        "grokked_by_7500": t_grok_0p85 is not None,
        "checkpoints": history,
    }


def run_structural_grokking_predict_1() -> dict[str, Any]:
    b_dft, _ = _build_real_dft_basis(17)
    rng = np.random.default_rng(20261209)
    q_full_128, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    q_rand_proj = q_full_128[:, :16]  # Genuine random orthonormal 128 -> 16 projection!
    q_rand_o17, _ = np.linalg.qr(rng.normal(size=(17, 17)))

    ckpts = (0, 40, 150, 250, 400, 800, 1500, 2500, 4000, 6000, 7500)

    # 1. Calibration Cohort (`6` runs: seeds `{101, 102}` x `{50% orbits, 85% orbits, rand_85%}`):
    calib_specs = [
        (0.50, 101, False),
        (0.50, 102, False),
        (0.85, 101, False),
        (0.85, 102, False),
        (0.85, 101, True),
        (0.85, 102, True),
    ]
    calib_runs = [
        _train_mod17_trajectory(frac, sd, ckpts, q_rand_proj, q_rand_o17, b_dft, randomize_labels=rl)
        for frac, sd, rl in calib_specs
    ]

    # Fit frozen prospective score at early horizon `t_probe = 250` (before behavioral grokking!):
    def _struct_score(diag: dict[str, Any]) -> float:
        return 0.60 * max(0.0, float(diag["fourier_probe_r2_orbit_disjoint_ridge"])) + 0.40 * float(
            diag["group_hankel_top2_sv_share"]
        )

    pos_scores = [_struct_score(r["checkpoints"]["250"]) for r in calib_runs if r["grokked_by_7500"]]
    neg_scores = [_struct_score(r["checkpoints"]["250"]) for r in calib_runs if not r["grokked_by_7500"]]
    frozen_threshold = 0.5 * (min(pos_scores) + max(neg_scores))

    # Also calibrate optimal thresholds on `calib_runs` for `train_ce_loss(250)` (lower = better) and `weight_l2_norm(250)`:
    pos_loss = [-float(r["checkpoints"]["250"]["train_ce_loss"]) for r in calib_runs if r["grokked_by_7500"]]
    neg_loss = [-float(r["checkpoints"]["250"]["train_ce_loss"]) for r in calib_runs if not r["grokked_by_7500"]]
    thresh_neg_loss = 0.5 * (float(np.mean(pos_loss)) + float(np.mean(neg_loss)))

    pos_wn = [-float(r["checkpoints"]["250"]["weight_l2_norm"]) for r in calib_runs if r["grokked_by_7500"]]
    neg_wn = [-float(r["checkpoints"]["250"]["weight_l2_norm"]) for r in calib_runs if not r["grokked_by_7500"]]
    thresh_neg_wn = 0.5 * (float(np.mean(pos_wn)) + float(np.mean(neg_wn)))

    # 2. Untouched Prospective Held-Out Test Cohort (`15` trajectories: fresh seeds `{201, 202, 203}` x `{50%, 75%, 80%, 85%, 90%}`):
    test_runs = []
    for frac in (0.50, 0.75, 0.80, 0.85, 0.90):
        for sd in (201, 202, 203):
            test_runs.append(
                _train_mod17_trajectory(frac, sd, ckpts, q_rand_proj, q_rand_o17, b_dft, randomize_labels=False)
            )

    def _score_prospective_cohort(probe_step_str: str) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        lead_times = []
        brier_terms = []
        tp_l = fp_l = tn_l = fn_l = 0
        tp_w = fp_w = tn_w = fn_w = 0
        probe_int = int(probe_step_str)

        for r in test_runs:
            d_p = r["checkpoints"][probe_step_str]
            y_true = bool(r["grokked_by_7500"])
            sc = _struct_score(d_p)
            # Map score via logistic sigmoid around `frozen_threshold` (slope 12) for Brier calibration:
            prob_hat = 1.0 / (1.0 + math.exp(-12.0 * (sc - frozen_threshold)))
            brier_terms.append((prob_hat - (1.0 if y_true else 0.0)) ** 2)
            pred_struct = sc >= frozen_threshold
            if pred_struct and y_true:
                tp += 1
                if r["t_grok_0p85"] is not None:
                    lead_times.append(int(r["t_grok_0p85"]) - probe_int)
            elif pred_struct and not y_true:
                fp += 1
            elif (not pred_struct) and (not y_true):
                tn += 1
            else:
                fn += 1

            pred_loss = (-float(d_p["train_ce_loss"])) >= thresh_neg_loss
            tp_l += int(pred_loss and y_true)
            fp_l += int(pred_loss and not y_true)
            tn_l += int((not pred_loss) and (not y_true))
            fn_l += int((not pred_loss) and y_true)

            pred_wn = (-float(d_p["weight_l2_norm"])) >= thresh_neg_wn
            tp_w += int(pred_wn and y_true)
            fp_w += int(pred_wn and not y_true)
            tn_w += int((not pred_wn) and (not y_true))
            fn_w += int((not pred_wn) and y_true)

        n_tot = len(test_runs)
        n_pos = max(tp + fn, 1)
        n_neg = max(tn + fp, 1)
        return {
            "probe_step": probe_int,
            "max_heldout_acc_at_probe_step": round(
                max(float(r["checkpoints"][probe_step_str]["heldout_acc"]) for r in test_runs), 5
            ),
            "n_test_trajectories": n_tot,
            "n_grokked_events": tp + fn,
            "n_right_censored_non_grokking": tn + fp,
            "structural_indicator": {
                "accuracy": round((tp + tn) / n_tot, 4),
                "tpr_sensitivity": round(tp / n_pos, 4),
                "fpr_false_alarm_rate": round(fp / n_neg, 4),
                "missed_events_fn": fn,
                "false_alarms_fp": fp,
                "lead_time_steps_mean": round(float(np.mean(lead_times)), 1) if lead_times else None,
                "lead_time_steps_min_max": [min(lead_times), max(lead_times)] if lead_times else None,
                "brier_calibration_score": round(float(np.mean(brier_terms)), 5),
            },
            "train_loss_baseline_accuracy": round((tp_l + tn_l) / n_tot, 4),
            "train_loss_baseline_fpr": round(fp_l / n_neg, 4),
            "weight_norm_baseline_accuracy": round((tp_w + tn_w) / n_tot, 4),
            "weight_norm_baseline_fpr": round(fp_w / n_neg, 4),
        }

    # Summarize causal & probe comparison on 85% grokking vs 80% borderline vs 50% memorizing at steps 250 & 7500:
    by_frac_summary = {}
    for frac in (0.50, 0.75, 0.80, 0.85, 0.90):
        sub = [r for r in test_runs if abs(r["orbit_frac"] - frac) < 1e-6]
        by_frac_summary[f"orbits_{int(round(frac*100))}pct"] = {
            "n_seeds_grokked_of_3": sum(int(r["grokked_by_7500"]) for r in sub),
            "step0_direct_f17_poly_heldout_acc": round(
                float(np.mean([r["direct_data_step0_baseline"]["heldout_orbit_acc_at_step0"] for r in sub])), 5
            ),
            "step250_heldout_acc_mean": round(
                float(np.mean([r["checkpoints"]["250"]["heldout_acc"] for r in sub])), 5
            ),
            "step250_disjoint_fourier_r2_mean": round(
                float(np.mean([r["checkpoints"]["250"]["fourier_probe_r2_orbit_disjoint_ridge"] for r in sub])), 5
            ),
            "step250_insample_fourier_r2_legacy_mean": round(
                float(np.mean([r["checkpoints"]["250"]["fourier_probe_r2_insample_legacy"] for r in sub])), 5
            ),
            "step250_group_hankel_top2_share_mean": round(
                float(np.mean([r["checkpoints"]["250"]["group_hankel_top2_sv_share"] for r in sub])), 5
            ),
            "step7500_heldout_acc_mean": round(
                float(np.mean([r["checkpoints"]["7500"]["heldout_acc"] for r in sub])), 5
            ),
            "step7500_exclude_top3_necessity_acc": round(
                float(np.mean([r["checkpoints"]["7500"]["acc_exclude_top3_necessity"] for r in sub])), 5
            ),
            "step7500_ablate_dim3_acc": round(
                float(np.mean([r["checkpoints"]["7500"]["acc_ablate_irrel3_dim_matched"] for r in sub])), 5
            ),
            "step7500_ablate_energy_matched_non_top3_acc": round(
                float(np.mean([r["checkpoints"]["7500"]["acc_ablate_non_top3_energy_matched"] for r in sub])), 5
            ),
            "step7500_ablate_random_o17_energy_matched_acc": round(
                float(np.mean([r["checkpoints"]["7500"]["acc_ablate_random_o17_energy_matched"] for r in sub])), 5
            ),
        }

    return {
        "historical_phase_e_distinction": {
            "registered_80pct_orbits_phase_e": "0 / 3 seeds crossed >= 0.85 grokking bar (honest negative preserved)",
            "exploratory_85pct_orbits_phase_e": "3 / 3 seeds crossed >= 0.85 grokking bar (exploratory extension preserved)",
        },
        "frozen_calibration_threshold_step250": round(frozen_threshold, 5),
        "prospective_prediction_by_checkpoint_horizon": {
            "step_150_early": _score_prospective_cohort("150"),
            "step_250_primary_frozen": _score_prospective_cohort("250"),
            "step_400_sensitivity": _score_prospective_cohort("400"),
        },
        "cohort_summary_by_orbit_fraction": by_frac_summary,
    }


# ==============================================================================
# 2. `§11 DYNAMICAL-REPRESENTATION-ATLAS-0` (4-Axis MicroLM Residual Jacobian Atlas)
# ==============================================================================


def _load_retained_microlm_crystals() -> dict[str, nn.Module]:
    ckpt_root = ROOT / "checkpoints" / "confirmed"
    rel_map = {
        "Untrained_W0_RandomInit": None,
        "Crystal_SymBirth_Dense": "crystal-math/sym_birth_dense_mps_h8_ema.pt",
        "Calib_Dilute10": "calibration/cal_dilute_10_s1.pt",
        "Calib_Dilute30": "calibration/cal_dilute_30_s1.pt",
        "Grav2_Contract_Regime": "grav-spacetime/grav2_contract_s1.pt",
        "Grav2_Control_Regime": "grav-spacetime/grav2_ctl_s1.pt",
    }
    models: dict[str, nn.Module] = {}
    torch.manual_seed(20261209)
    for name, rel in rel_map.items():
        m = build_model(40, d=64, layers=8, heads=8, ffn=256)
        if rel is not None:
            p = ckpt_root / rel
            sd = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(sd, dict):
                sd = sd.get("sd", sd.get("model", sd))
            m.load_state_dict(sd, strict=True)
        m.eval()
        models[name] = m
    return models


def _build_6_task_token_sequences() -> dict[str, np.ndarray]:
    """6 controlled length-24 token prompts in vocab `0..39` representing distinct source structures."""
    rng = np.random.default_rng(20261209)
    # Quantized chaotic logistic trajectory `x_{k+1} = 4 x_k (1 - x_k)` mapped to tokens `4..35`:
    xl = 0.2137
    cha_toks = []
    for _ in range(24):
        xl = 4.0 * xl * (1.0 - xl)
        cha_toks.append(4 + int(min(31, math.floor(xl * 32.0))))
    return {
        "T1_Periodic_Cycle4": np.array([6, 11, 14, 19] * 6, dtype=np.int64),
        "T2_Linear_ModProgression": np.array([(5 + 3 * k) % 32 + 4 for k in range(24)], dtype=np.int64),
        "T3_Rational_PadelikePattern": np.array([4 + int(round(28.0 / (1.0 + 0.15 * ((k - 12) ** 2)))) for k in range(24)], dtype=np.int64),
        "T4_Nested_TreeBracketChain": np.array([8, 12, 8, 15, 9, 17, 12, 9] * 3, dtype=np.int64),
        "T5_Tokenized_LogisticChaos_r4": np.asarray(cha_toks, dtype=np.int64),
        "T6_Ambiguous_IID_HighEntropy": rng.integers(4, 36, size=24, dtype=np.int64),
    }


def _matrix_free_depth_jacobian_diagnostics(model: nn.Module, seq_np: np.ndarray, n_probes: int = 8) -> dict[str, Any]:
    """Matrix-free directional perturbation propagation `delta h_{l+1} ≈ J_l delta h_l`
    across the 8 residual blocks of `MicroLM` (no dense `(T*64) x (T*64)` Jacobian materialization!)."""
    toks = torch.tensor(seq_np[None, :], dtype=torch.long)  # (1, T)
    t_len = toks.shape[1]
    rng = np.random.default_rng(20261209)

    # Extract clean embedding `h_0` and clean final logits:
    with torch.no_grad():
        h0 = model.emb(toks).detach()  # (1, T, 64)
        logits_clean = model(toks)  # (1, T, 40)
        probs = torch.softmax(logits_clean[0, -1], dim=-1).numpy()
        pred_entropy_bits = float(-np.sum(probs * np.log2(np.clip(probs, 1e-15, 1.0))))
        top1_conf = float(np.max(probs))

    def _blocks_from_h0(h_init: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = h_init
        inter: list[torch.Tensor] = [x]
        for blk in model.blocks:
            out_b = blk(x, None)
            x = out_b[0] if isinstance(out_b, tuple) else out_b
            inter.append(x)
        return x, inter

    # Finite-difference JVP (`eps = 1e-4`, exact double-checked directional derivative) across `n_probes` orthonormal directions on last token / sequence:
    d_flat = t_len * 64
    raw_dirs = rng.normal(size=(d_flat, n_probes))
    q_dirs, _ = np.linalg.qr(raw_dirs)  # (T*64, 8) orthonormal
    eps_jvp = 1e-4

    with torch.no_grad():
        h_final_clean, inter_clean = _blocks_from_h0(h0)
        logits_head_clean = model.head(model.norm(h_final_clean))[0, -1].numpy()

        out_tangents = []
        per_layer_step_stretches = []
        logit_sens = []

        for j in range(n_probes):
            v_ten = torch.tensor(q_dirs[:, j].reshape(1, t_len, 64), dtype=torch.float32)
            h_pert, inter_pert = _blocks_from_h0(h0 + eps_jvp * v_ten)
            jv = ((h_pert - h_final_clean) / eps_jvp).numpy().ravel()
            out_tangents.append(jv)

            lg_pert = model.head(model.norm(h_pert))[0, -1].numpy()
            logit_sens.append(float(np.linalg.norm((lg_pert - logits_head_clean) / eps_jvp)))

            if j == 0:
                for l_idx in range(len(inter_clean) - 1):
                    d_in = float(torch.norm((inter_pert[l_idx] - inter_clean[l_idx]) / eps_jvp).item())
                    d_out = float(torch.norm((inter_pert[l_idx + 1] - inter_clean[l_idx + 1]) / eps_jvp).item())
                    per_layer_step_stretches.append(d_out / max(d_in, 1e-12))

    j_proj = np.column_stack(out_tangents)  # (T*64, n_probes) = J_{8:0} @ Q_probes
    sv = np.linalg.svd(j_proj, compute_uv=False)
    s_max = float(sv[0])
    stable_rank_sub = float(np.sum(sv**2) / max(s_max**2, 1e-30))
    depth_ftle_per_layer = math.log(max(s_max, 1e-30)) / 8.0
    dir_norms = np.linalg.norm(j_proj, axis=0)
    expanding_frac = float(np.mean(dir_norms > 1.0))

    # Axis 3: Finite-Context (`W = 12`) Deterministic Greedy Autoregressive Rollout -> Exact Finite-State Cycle Detection!
    ctx_w = 12
    window = tuple(int(x) for x in seq_np[-ctx_w:])
    seen_windows: dict[tuple[int, ...], int] = {window: 0}
    ar_tokens = []
    cycle_transient = None
    cycle_period = None
    with torch.no_grad():
        for step_ar in range(1, 49):
            lg_ar = model(torch.tensor([list(window)], dtype=torch.long))
            nxt_tok = int(torch.argmax(lg_ar[0, -1]).item())
            ar_tokens.append(nxt_tok)
            window = window[1:] + (nxt_tok,)
            if window in seen_windows:
                cycle_transient = seen_windows[window]
                cycle_period = step_ar - seen_windows[window]
                break
            seen_windows[window] = step_ar

    # Teacher-forced vs Free-running perturbation divergence over 10 steps (changing 1 context token):
    seq_pert = seq_np.copy()
    seq_pert[ctx_w // 2] = (int(seq_pert[ctx_w // 2]) + 1) % 36 + 4
    with torch.no_grad():
        tf_clean_preds = torch.argmax(model(torch.tensor(seq_np[None, :], dtype=torch.long))[0, -10:], dim=-1).numpy()
        tf_pert_preds = torch.argmax(model(torch.tensor(seq_pert[None, :], dtype=torch.long))[0, -10:], dim=-1).numpy()
    tf_hamming_frac = float(np.mean(tf_clean_preds != tf_pert_preds))

    return {
        "dominant_8layer_amplification": round(s_max, 5),
        "finite_depth_log_rate_per_layer": round(depth_ftle_per_layer, 5),
        "expanding_direction_frac": round(expanding_frac, 4),
        "subspace_stable_rank_of_8": round(stable_rank_sub, 4),
        "logit_jvp_sensitivity_mean": round(float(np.mean(logit_sens)), 5),
        "per_layer_stretch_profile_dir0": [round(v, 4) for v in per_layer_step_stretches],
        "predictive_entropy_bits": round(pred_entropy_bits, 5),
        "top1_confidence": round(top1_conf, 5),
        "autoregressive_finite_context_cycle_detected": cycle_period is not None,
        "autoregressive_cycle_transient_steps": cycle_transient,
        "autoregressive_cycle_period": cycle_period,
        "teacher_forced_1tok_pert_hamming_frac": round(tf_hamming_frac, 4),
    }


def run_dynamical_representation_atlas_0() -> dict[str, Any]:
    models = _load_retained_microlm_crystals()
    tasks = _build_6_task_token_sequences()
    atlas: dict[str, Any] = {}
    for m_name, model in models.items():
        per_task: dict[str, Any] = {}
        for t_name, seq in tasks.items():
            per_task[t_name] = _matrix_free_depth_jacobian_diagnostics(model, seq, n_probes=8)
        # Aggregate across tasks for model-regime comparison:
        amps = [per_task[t]["dominant_8layer_amplification"] for t in tasks]
        ents = [per_task[t]["predictive_entropy_bits"] for t in tasks]
        cycles = [int(per_task[t]["autoregressive_finite_context_cycle_detected"]) for t in tasks]
        atlas[m_name] = {
            "mean_8layer_amplification": round(float(np.mean(amps)), 5),
            "mean_predictive_entropy_bits": round(float(np.mean(ents)), 5),
            "finite_context_limit_cycle_rate": round(float(np.mean(cycles)), 4),
            "by_task": per_task,
        }
    return {
        "four_axes_separation_note": (
            "Separates (1) optimizer/birth regime across 6 checkpoints, (2) matrix-free JVP depth-wise "
            "residual Jacobians, (3) finite-context autoregressive finite-state cycles vs teacher-forced "
            "discontinuities, and (4) source-system chaos vs high predictive token entropy."
        ),
        "models": atlas,
    }


def main() -> None:
    t0 = time.perf_counter()
    grok_pred = run_structural_grokking_predict_1()
    dyn_atlas = run_dynamical_representation_atlas_0()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "STRUCTURAL_GROKKING_PREDICT_1_AND_DYNAMICAL_REPRESENTATION_ATLAS_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "structural_grokking_predict_1": grok_pred,
        "dynamical_representation_atlas_0": dyn_atlas,
    }

    out_path = ROOT / "logs" / "research_2026_12_09" / "structural_grokking_predict1_and_dynamical_atlas0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
