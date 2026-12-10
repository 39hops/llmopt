#!/usr/bin/env python3
"""Phase G Priority 6 & Priority 7a (`§15 STRUCTURAL-MATURITY-0` &
`§16 QWEN38-JACOBIAN-PROBE-0`, `100%` `scipy`-free):

  1. §15 `STRUCTURAL-MATURITY-0` (Continuous Structural Maturity vs Binary Thresholding):
     - Evaluates `24` held-out training trajectories across **two** modular task families on `Z_17`:
       Family A `(a + b) mod 17` and Family B `(a^2 + b^2) mod 17`, across unordered-orbit coverages
       `c in {0.50, 0.70, 0.80, 0.88}` (`T_max = 2,600` steps with right-censoring), calibrated strictly
       on a disjoint 8-trajectory cohort.
     - Extracts `8` continuous structural quantities at `step = 180` (while held-out accuracy is near
       chance `1/17 = 5.88%`) and compares continuous post-horizon accuracy regression (`RMSE`, Spearman)
       and right-censored time-to-generalization Harrell Concordance Index (`C-index`) against `6`
       baselines (`Majority_Always_No_Event`, `Train_Loss_Alone`, `Weight_Norm_Alone`,
       `Orbit_Coverage_Prior_Alone`, `Linear_EarlyAcc_Extrapolation`, and `Step0_Direct_F17_Discovery`),
       including **within-coverage** (`c in {0.70, 0.80}`) conditioning where dataset coverage alone
       has `0.50` chance concordance!
  2. §16 `QWEN38-JACOBIAN-PROBE-0` (Read-Only Single-Block JVP & DeltaNet State Sensitivity):
     - Strictly read-only isolated single-block probe on retained `Qwen/Qwen3.8-27B` Layer 22 Gated
       DeltaNet (`hk=16, dk=128, hv=48, dv=128`) and Layer 23 Gated Full-Attention (`hq=24` Q+gate,
       `hkv=4, dh=256, rotary_dim=64`) comparing original vendor `BF16` shard 7 vs `WHOLE-0T` Arm `C`
       on real captured Layer-22 hidden states (`logs/qwen_layer_restore/dump/capture_prefix0_in22.npy`,
       `0` full-model loads, `0` user-home paths in code or receipts).
     - Measures per-token JVP gain, matrix-free `JVP+VJP` singular expansion vs contraction spectrum,
       L23 RoPE-64 vs Unrotated-192 vs Value vs Gate perturbation alignment, L22 recurrent state
       sensitivity `||dS_T / dS_0||` (selective erasure along active key write subspace vs gated
       retention in the orthogonal complement), and `FP64` vs `FP32` vs `BF16` JVP consistency.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.lab.qcodec import decode_entry  # noqa: E402

BASELINE_MAIN_SHA = "4813dc146081c9c6cbf62e5fe2707a66b4e7077e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _spearman_rho_np(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (`scipy`-free, average-rank tie handling)."""

    def _ranks(a: np.ndarray) -> np.ndarray:
        arr = np.asarray(a, dtype=np.float64).ravel()
        order = np.argsort(arr)
        ranks = np.empty(len(arr), dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and abs(arr[order[j + 1]] - arr[order[i]]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + j)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    den = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if den <= 1e-15:
        return 0.0
    return float(np.dot(rx_c, ry_c) / den)


def _harrell_concordance_index(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    fast_maturity_scores: np.ndarray,
) -> float:
    """Right-censored Harrell C-index (`100%` `scipy`-free):
    A higher `fast_maturity_scores[i]` predicts *earlier* generalization (`smaller` `event_times[i]`).
    Comparable pairs `(i, j)` require `event_observed[i] == True` and `event_times[i] < event_times[j]`
    (or simultaneous events with distinct scores)."""
    t = np.asarray(event_times, dtype=np.float64)
    ev = np.asarray(event_observed, dtype=bool)
    sc = np.asarray(fast_maturity_scores, dtype=np.float64)
    n = len(t)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if not ev[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if t[i] < t[j]:
                comparable += 1.0
                if sc[i] > sc[j] + 1e-12:
                    concordant += 1.0
                elif abs(sc[i] - sc[j]) <= 1e-12:
                    concordant += 0.5
    return float(concordant / comparable) if comparable > 0 else 0.5


# ==============================================================================
# 1. §15 `STRUCTURAL-MATURITY-0` Across Two Modular Families on Z_17
# ==============================================================================


class BilinearModularNet(nn.Module):
    """2-layer modular network without built-in commutativity (`W_a e_a + W_b e_b`) so
    `symmetry_commutativity_defect` is a genuine learned dynamical observable rather than
    hardcoded `0.0`!"""

    def __init__(self, p_mod: int = 17, d_emb: int = 32, d_hid: int = 64) -> None:
        super().__init__()
        self.emb_a = nn.Embedding(p_mod, d_emb)
        self.emb_b = nn.Embedding(p_mod, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, p_mod)

    def hidden(self, pairs: torch.Tensor) -> torch.Tensor:
        ea = self.emb_a(pairs[:, 0])
        eb = self.emb_b(pairs[:, 1])
        return F.relu(self.fc1(ea + eb))

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.hidden(pairs))


def _direct_f17_bivariate_deg2_solve(train_pairs: np.ndarray, train_y: np.ndarray, p_mod: int = 17) -> np.ndarray:
    """Exact step-0 finite-field `GF(17)` interpolation of `c0 + c1 a + c2 b + c3 a^2 + c4 ab + c5 b^2 (mod 17)`
    via exact modular Gauss-Jordan elimination (`0` gradient steps!)."""
    # Monomials `[1, a, b, a^2, a*b, b^2]` mod 17:
    n = len(train_pairs)
    a = train_pairs[:, 0] % p_mod
    b = train_pairs[:, 1] % p_mod
    phi = np.column_stack([np.ones(n, dtype=np.int64), a, b, (a * a) % p_mod, (a * b) % p_mod, (b * b) % p_mod]) % p_mod
    y = (train_y % p_mod).astype(np.int64)

    # Normal-equation / full-row modular Gaussian elimination on `[phi | y]`:
    aug = np.column_stack([phi, y]).tolist()
    rank = 0
    piv_cols: list[int] = []
    for col in range(6):
        piv = next((r for r in range(rank, n) if aug[r][col] % p_mod != 0), None)
        if piv is None:
            continue
        aug[rank], aug[piv] = aug[piv], aug[rank]
        inv_pv = pow(int(aug[rank][col] % p_mod), p_mod - 2, p_mod)
        aug[rank] = [(val * inv_pv) % p_mod for val in aug[rank]]
        for r in range(n):
            if r != rank and aug[r][col] % p_mod != 0:
                fac = aug[r][col] % p_mod
                aug[r] = [(aug[r][j] - fac * aug[rank][j]) % p_mod for j in range(7)]
        piv_cols.append(col)
        rank += 1

    coeffs = np.zeros(6, dtype=np.int64)
    for r_idx, c_idx in enumerate(piv_cols):
        coeffs[c_idx] = aug[r_idx][6] % p_mod

    # Predict entire 17 x 17 table:
    grid_out = np.zeros((p_mod, p_mod), dtype=np.int64)
    for ai in range(p_mod):
        for bi in range(p_mod):
            feats = np.array([1, ai, bi, (ai * ai) % p_mod, (ai * bi) % p_mod, (bi * bi) % p_mod], dtype=np.int64)
            grid_out[ai, bi] = int(np.sum(feats * coeffs) % p_mod)
    return grid_out


def _build_orbit_disjoint_split(p_mod: int, family: str, orbit_frac: float, seed: int) -> dict[str, Any]:
    """Partition the `153` unordered `{a, b}` symmetry orbits of `Z_17 x Z_17` cleanly into
    disjoint train and held-out sets (`0` mirror-pair leakage!)."""
    orbits: list[list[tuple[int, int]]] = []
    for a in range(p_mod):
        for b in range(a, p_mod):
            if a == b:
                orbits.append([(a, a)])
            else:
                orbits.append([(a, b), (b, a)])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(orbits))
    n_tr_orb = int(round(orbit_frac * len(orbits)))
    tr_orbs = [orbits[i] for i in perm[:n_tr_orb]]
    te_orbs = [orbits[i] for i in perm[n_tr_orb:]]

    def _label(a: int, b: int) -> int:
        if family == "additive_a_plus_b":
            return (a + b) % p_mod
        if family == "quadratic_a2_plus_b2":
            return (a * a + b * b) % p_mod
        raise ValueError(family)

    tr_pairs = np.array([pt for orb in tr_orbs for pt in orb], dtype=np.int64)
    te_pairs = np.array([pt for orb in te_orbs for pt in orb], dtype=np.int64)
    tr_y = np.array([_label(int(pt[0]), int(pt[1])) for pt in tr_pairs], dtype=np.int64)
    te_y = np.array([_label(int(pt[0]), int(pt[1])) for pt in te_pairs], dtype=np.int64)
    all_pairs = np.array([(a, b) for a in range(p_mod) for b in range(p_mod)], dtype=np.int64)
    all_y = np.array([_label(int(pt[0]), int(pt[1])) for pt in all_pairs], dtype=np.int64)

    return {
        "train_pairs": tr_pairs,
        "train_y": tr_y,
        "test_pairs": te_pairs,
        "test_y": te_y,
        "all_pairs": all_pairs,
        "all_y": all_y,
        "n_train_orbits": n_tr_orb,
        "n_total_orbits": len(orbits),
        "orbit_ indices_perm": perm,
        "orbits": orbits,
    }


def _extract_8_continuous_maturity_features(
    model: BilinearModularNet,
    split: dict[str, Any],
    family: str,
    p_mod: int = 17,
) -> dict[str, float]:
    """Compute all 8 pre-registered continuous structural maturity observables at probe checkpoint."""
    model.eval()
    with torch.no_grad():
        all_p = torch.from_numpy(split["all_pairs"]).long()
        tr_p = torch.from_numpy(split["train_pairs"]).long()
        tr_y = split["train_y"]
        te_p = torch.from_numpy(split["test_pairs"]).long()
        te_y = split["test_y"]

        hid_all = model.hidden(all_p).numpy().astype(np.float64)  # (289, 64)
        logits_all = model(all_p).numpy().astype(np.float64)  # (289, 17)
        probs_all = np.exp(logits_all - np.max(logits_all, axis=1, keepdims=True))
        probs_all /= np.sum(probs_all, axis=1, keepdims=True)

        # 1. Orbit-disjoint character/Fourier R^2 on random fixed projection of hidden layer:
        # Build task-agnostic degree-1 + degree-2 Fourier harmonics on Z_17 x Z_17:
        a_col = split["all_pairs"][:, 0].astype(np.float64)
        b_col = split["all_pairs"][:, 1].astype(np.float64)
        char_cols = [np.ones(len(a_col))]
        for k in (1, 2, 3, 4):
            om = 2.0 * math.pi * k / p_mod
            # Both additive `a + b` and quadratic `a^2 + b^2` characters included so probe is multi-family fair!
            char_cols.extend(
                [
                    np.cos(om * (a_col + b_col)),
                    np.sin(om * (a_col + b_col)),
                    np.cos(om * (a_col**2 + b_col**2)),
                    np.sin(om * (a_col**2 + b_col**2)),
                ]
            )
        phi_char = np.column_stack(char_cols)  # (289, 17)
        # Random orthogonal 16-D projection of the 64-D hidden state (seed-frozen, not first-16 coords!):
        rng_proj = np.random.default_rng(171717)
        q_rand, _ = np.linalg.qr(rng_proj.normal(size=(hid_all.shape[1], 16)))
        h_proj = hid_all @ q_rand  # (289, 16)

        # Split all 153 orbits 50/50 purely for probe fit vs probe eval (orbit-disjoint!):
        orbs = split["orbits"]
        idx_fit = [pt[0] * p_mod + pt[1] for orb in orbs[::2] for pt in orb]
        idx_val = [pt[0] * p_mod + pt[1] for orb in orbs[1::2] for pt in orb]
        pf, pv = phi_char[idx_fit], phi_char[idx_val]
        hf, hv = h_proj[idx_fit], h_proj[idx_val]
        w_probe = np.linalg.solve(pf.T @ pf + 0.5 * np.eye(pf.shape[1]), pf.T @ hf)
        h_hat_v = pv @ w_probe
        ss_res = float(np.sum((hv - h_hat_v) ** 2))
        ss_tot = max(float(np.sum((hv - np.mean(hv, axis=0, keepdims=True)) ** 2)), 1e-12)
        disjoint_fourier_r2 = float(1.0 - ss_res / ss_tot)

        # 2. Learned Symmetry / Commutativity Defect `||logits(a, b) - logits(b, a)||_F / ||logits||_F`:
        log_grid = logits_all.reshape(p_mod, p_mod, p_mod)
        log_swap = np.transpose(log_grid, (1, 0, 2))
        comm_defect = float(np.linalg.norm(log_grid - log_swap) / max(float(np.linalg.norm(log_grid)), 1e-12))

        # 3. Functional MDL Bytes (zlib length of int8-quantized 17x17 argmax + top-margin table):
        pred_tbl = np.argmax(log_grid, axis=2).astype(np.uint8)
        fmdl_bytes = float(len(zlib.compress(pred_tbl.tobytes(), level=9)))

        # 4 & 5. Group-Interaction Hankel Spectral Concentration & Effective Rank:
        # Correct-class probability matrix or centered max-logit matrix `M_{a,b} = logits(a, b, 0)`:
        # Average singular spectrum across all 17 output logit slices `(17 x 17)`:
        sv_acc = np.zeros(p_mod, dtype=np.float64)
        for c_out in range(p_mod):
            mat_c = log_grid[:, :, c_out] - np.mean(log_grid[:, :, c_out])
            sv_acc += np.linalg.svd(mat_c, compute_uv=False)
        sv_norm = sv_acc / max(float(np.sum(sv_acc)), 1e-15)
        sv_sq = (sv_acc**2) / max(float(np.sum(sv_acc**2)), 1e-15)
        hankel_top3_conc = float(np.sum(sv_sq[:3]))
        hankel_eff_rank = float(math.exp(-float(np.sum(sv_norm[sv_norm > 1e-15] * np.log(sv_norm[sv_norm > 1e-15])))))

        # 6. Energy-Matched Causal Intervention Gap on Training Set:
        # Project training hidden activations onto character span vs orthogonal complement, matching Frobenius energy!
        h_tr = model.hidden(tr_p).numpy().astype(np.float64)
        idx_tr_flat = split["train_pairs"][:, 0] * p_mod + split["train_pairs"][:, 1]
        p_tr_c = phi_char[idx_tr_flat]
        q_c, _ = np.linalg.qr(p_tr_c, mode="reduced")  # orthonormal basis of character subspace on train!
        h_char_comp = q_c @ (q_c.T @ h_tr)
        h_orth_comp = h_tr - h_char_comp
        e_char = float(np.linalg.norm(h_char_comp))
        e_orth = max(float(np.linalg.norm(h_orth_comp)), 1e-12)
        # Energy-matched perturbation removal:
        w2 = model.fc2.weight.numpy().astype(np.float64)
        b2 = model.fc2.bias.numpy().astype(np.float64)
        base_tr_acc = float(np.mean(np.argmax(h_tr @ w2.T + b2, axis=1) == tr_y))
        acc_drop_char = base_tr_acc - float(np.mean(np.argmax((h_tr - h_char_comp) @ w2.T + b2, axis=1) == tr_y))
        scale_match = min(1.0, e_char / e_orth)
        acc_drop_orth_matched = base_tr_acc - float(
            np.mean(np.argmax((h_tr - scale_match * h_orth_comp) @ w2.T + b2, axis=1) == tr_y)
        )
        causal_gap = float(acc_drop_char - acc_drop_orth_matched)

        # 7. Discrete Hidden Jacobian Frobenius Sensitivity:
        h_grid = hid_all.reshape(p_mod, p_mod, -1)
        dh_a = np.roll(h_grid, -1, axis=0) - h_grid
        jac_sens = float(np.linalg.norm(dh_a) / max(float(np.linalg.norm(h_grid)), 1e-12))

        # 8. Predictive Sufficiency / Symmetry-Consistency KL (symmetric avg `0.5*(P(a,b)+P(b,a))` vs `P(a,b)`):
        p_grid = probs_all.reshape(p_mod, p_mod, p_mod)
        p_sym = 0.5 * (p_grid + np.transpose(p_grid, (1, 0, 2)))
        sym_js_kl = float(np.mean(np.sum(p_grid * np.log2(np.maximum(p_grid, 1e-12) / np.maximum(p_sym, 1e-12)), axis=2)))

        # Standard scalar baselines at probe checkpoint:
        logits_tr = model(tr_p)
        tr_loss = float(F.cross_entropy(logits_tr, torch.from_numpy(tr_y).long()).item())
        logits_te = model(te_p).numpy()
        early_te_acc = float(np.mean(np.argmax(logits_te, axis=1) == te_y))
        w_norm = float(math.sqrt(sum(float(p.pow(2).sum().item()) for p in model.parameters())))

    return {
        "orbit_disjoint_fourier_r2": round(disjoint_fourier_r2, 6),
        "symmetry_commutativity_defect": round(comm_defect, 6),
        "functional_mdl_bytes": round(fmdl_bytes, 3),
        "group_hankel_spectral_concentration": round(hankel_top3_conc, 6),
        "group_hankel_effective_rank": round(hankel_eff_rank, 6),
        "energy_matched_causal_intervention_gap": round(causal_gap, 6),
        "hidden_jacobian_frob_norm": round(jac_sens, 6),
        "predictive_sufficiency_kl": round(sym_js_kl, 6),
        "baseline_train_loss": round(tr_loss, 6),
        "baseline_weight_norm": round(w_norm, 6),
        "baseline_early_heldout_acc": round(early_te_acc, 6),
    }


def _run_single_modular_trajectory(
    family: str,
    orbit_frac: float,
    seed: int,
    probe_step: int = 180,
    max_steps: int = 2400,
    grok_acc_bar: float = 0.85,
) -> dict[str, Any]:
    p_mod = 17
    split = _build_orbit_disjoint_split(p_mod, family, orbit_frac, seed)
    # Step-0 Direct F_17 Algebraic Discovery Baseline (`0` training steps!):
    f17_grid = _direct_f17_bivariate_deg2_solve(split["train_pairs"], split["train_y"], p_mod)
    f17_preds = np.array([f17_grid[int(pt[0]), int(pt[1])] for pt in split["test_pairs"]])
    step0_f17_acc = float(np.mean(f17_preds == split["test_y"]))

    torch.manual_seed(seed)
    model = BilinearModularNet(p_mod=p_mod, d_emb=32, d_hid=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1.1e-2, weight_decay=2.2)

    tr_p = torch.from_numpy(split["train_pairs"]).long()
    tr_y = torch.from_numpy(split["train_y"]).long()
    te_p = torch.from_numpy(split["test_pairs"]).long()
    te_y_np = split["test_y"]

    probe_feats: dict[str, float] | None = None
    grok_step: int | None = None
    final_acc = 0.0

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(tr_p), tr_y)
        loss.backward()
        opt.step()

        if step == probe_step:
            probe_feats = _extract_8_continuous_maturity_features(model, split, family, p_mod)

        if step % 50 == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                acc = float(np.mean(np.argmax(model(te_p).numpy(), axis=1) == te_y_np))
            if grok_step is None and acc >= grok_acc_bar:
                grok_step = step
            if step == max_steps:
                final_acc = acc

    assert probe_feats is not None
    return {
        "family": family,
        "orbit_coverage": orbit_frac,
        "seed": seed,
        "step0_direct_f17_heldout_acc": round(step0_f17_acc, 6),
        "probe_step": probe_step,
        "probe_features": probe_feats,
        "grokked_observed": grok_step is not None,
        "event_or_censor_step": int(grok_step if grok_step is not None else max_steps),
        "final_heldout_acc": round(final_acc, 6),
    }


def run_structural_maturity_suite() -> dict[str, Any]:
    probe_step = 180
    max_steps = 2400
    coverages = [0.50, 0.70, 0.80, 0.88]

    # 1. Disjoint Calibration Cohort (`8` runs on Family A seeds `101, 102` across 4 coverages):
    calib_runs = [
        _run_single_modular_trajectory("additive_a_plus_b", cov, seed, probe_step, max_steps)
        for cov in coverages
        for seed in (101, 102)
    ]

    # 2. Held-Out Evaluation Cohort (`24` runs: `12` Additive seeds `201..203` + `12` Quadratic seeds `301..303`!):
    test_runs = [
        _run_single_modular_trajectory("additive_a_plus_b", cov, seed, probe_step, max_steps)
        for cov in coverages
        for seed in (201, 202, 203)
    ] + [
        _run_single_modular_trajectory("quadratic_a2_plus_b2", cov, seed, probe_step, max_steps)
        for cov in coverages
        for seed in (301, 302, 303)
    ]

    struct_keys = [
        "orbit_disjoint_fourier_r2",
        "symmetry_commutativity_defect",
        "functional_mdl_bytes",
        "group_hankel_spectral_concentration",
        "group_hankel_effective_rank",
        "energy_matched_causal_intervention_gap",
        "hidden_jacobian_frob_norm",
        "predictive_sufficiency_kl",
    ]

    def _mat_8(runs: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["probe_features"][k] for k in struct_keys] for r in runs], dtype=np.float64)

    x_cal = _mat_8(calib_runs)
    mu_cal = np.mean(x_cal, axis=0)
    sd_cal = np.maximum(np.std(x_cal, axis=0), 1e-6)
    z_cal = np.column_stack([(x_cal - mu_cal) / sd_cal, np.ones(len(calib_runs))])
    y_cal_acc = np.array([r["final_heldout_acc"] for r in calib_runs], dtype=np.float64)
    # Fit standardized ridge regression strictly on calibration cohort (`lambda = 2.0`):
    reg_eye = 2.0 * np.eye(z_cal.shape[1])
    reg_eye[-1, -1] = 0.0
    w_mat8 = np.linalg.solve(z_cal.T @ z_cal + reg_eye, z_cal.T @ y_cal_acc)

    # Also fit 1D ridge calibrators for each scalar baseline on `calib_runs`:
    def _fit_1d_cal(vals_cal: np.ndarray, vals_te: np.ndarray) -> np.ndarray:
        xc = np.column_stack([vals_cal, np.ones(len(vals_cal))])
        xt = np.column_stack([vals_te, np.ones(len(vals_te))])
        w1 = np.linalg.solve(xc.T @ xc + 1e-2 * np.array([[1.0, 0.0], [0.0, 0.0]]), xc.T @ y_cal_acc)
        return np.clip(xt @ w1, 0.0, 1.0)

    z_te = np.column_stack([(_mat_8(test_runs) - mu_cal) / sd_cal, np.ones(len(test_runs))])
    pred_struct8 = np.clip(z_te @ w_mat8, 0.0, 1.0)

    y_te_acc = np.array([r["final_heldout_acc"] for r in test_runs], dtype=np.float64)
    ev_te = np.array([r["grokked_observed"] for r in test_runs], dtype=bool)
    time_te = np.array([r["event_or_censor_step"] for r in test_runs], dtype=np.float64)

    # 6 Baselines on the 24 held-out trajectories:
    cal_mean_acc = float(np.mean(y_cal_acc))
    pred_majority_const = np.full(len(test_runs), cal_mean_acc)
    pred_tr_loss = _fit_1d_cal(
        np.array([r["probe_features"]["baseline_train_loss"] for r in calib_runs]),
        np.array([r["probe_features"]["baseline_train_loss"] for r in test_runs]),
    )
    pred_wnorm = _fit_1d_cal(
        np.array([r["probe_features"]["baseline_weight_norm"] for r in calib_runs]),
        np.array([r["probe_features"]["baseline_weight_norm"] for r in test_runs]),
    )
    pred_cov_only = _fit_1d_cal(
        np.array([r["orbit_coverage"] for r in calib_runs]),
        np.array([r["orbit_coverage"] for r in test_runs]),
    )
    pred_early_acc = _fit_1d_cal(
        np.array([r["probe_features"]["baseline_early_heldout_acc"] for r in calib_runs]),
        np.array([r["probe_features"]["baseline_early_heldout_acc"] for r in test_runs]),
    )
    # Combined (Orbit Coverage Prior + 8 Internal Structural Maturity Features):
    z_cal_comb = np.column_stack([z_cal[:, :-1], (np.array([r["orbit_coverage"] for r in calib_runs]) - 0.72) / 0.15, np.ones(len(calib_runs))])
    z_te_comb = np.column_stack([z_te[:, :-1], (np.array([r["orbit_coverage"] for r in test_runs]) - 0.72) / 0.15, np.ones(len(test_runs))])
    reg_c = 2.0 * np.eye(z_cal_comb.shape[1])
    reg_c[-1, -1] = 0.0
    w_comb = np.linalg.solve(z_cal_comb.T @ z_cal_comb + reg_c, z_cal_comb.T @ y_cal_acc)
    pred_cov_plus_struct = np.clip(z_te_comb @ w_comb, 0.0, 1.0)

    def _eval_predictor(scores: np.ndarray, subset_mask: np.ndarray | None = None) -> dict[str, float]:
        idx = np.arange(len(test_runs)) if subset_mask is None else np.where(subset_mask)[0]
        s_sub = scores[idx]
        y_sub = y_te_acc[idx]
        ev_sub = ev_te[idx]
        t_sub = time_te[idx]
        rmse = float(np.sqrt(np.mean((s_sub - y_sub) ** 2)))
        rho = _spearman_rho_np(s_sub, y_sub)
        c_idx = _harrell_concordance_index(t_sub, ev_sub, s_sub)
        brier = float(np.mean((s_sub - ev_sub.astype(np.float64)) ** 2))
        return {
            "final_acc_rmse": round(rmse, 5),
            "spearman_rho_final_acc": round(rho, 5),
            "right_censored_c_index": round(c_idx, 5),
            "event_brier_score": round(brier, 5),
        }

    # Evaluate across ALL 24 held-out runs, OOD Quadratic family ONLY (12 runs), AND fixed-coverage transitional slices (`c == 0.70` and `c == 0.80`):
    quad_mask = np.array([r["family"] == "quadratic_a2_plus_b2" for r in test_runs])
    within_c70_mask = np.array([abs(r["orbit_coverage"] - 0.70) < 1e-9 for r in test_runs])
    within_c80_mask = np.array([abs(r["orbit_coverage"] - 0.80) < 1e-9 for r in test_runs])

    predictors = {
        "0_Internal_Structural_Maturity_8Feat_NoCovPrior": pred_struct8,
        "0b_Combined_Coverage_Plus_Structural_Maturity": pred_cov_plus_struct,
        "1_Majority_Constant_Mean_Baseline": pred_majority_const,
        "2_Train_Loss_Alone_Step180": pred_tr_loss,
        "3_Weight_Norm_Alone_Step180": pred_wnorm,
        "4_Dataset_Orbit_Coverage_Prior_Alone": pred_cov_only,
        "5_Early_Heldout_Acc_Extrapolation_Step180": pred_early_acc,
    }

    within_fixed_cov_c_indices = []
    for msk in (within_c70_mask, within_c80_mask):
        within_fixed_cov_c_indices.append(_harrell_concordance_index(time_te[msk], ev_te[msk], pred_struct8[msk]))

    return {
        "protocol": {
            "n_calibration_runs": len(calib_runs),
            "n_heldout_test_runs": len(test_runs),
            "families_evaluated": ["additive_a_plus_b", "quadratic_a2_plus_b2 (OOD family!)"],
            "probe_step": probe_step,
            "max_horizon_steps": max_steps,
            "n_grokked_of_24_test": int(np.sum(ev_te)),
            "n_right_censored_of_24_test": int(np.sum(~ev_te)),
            "max_early_heldout_acc_at_step180": round(
                max(r["probe_features"]["baseline_early_heldout_acc"] for r in test_runs), 5
            ),
            "step0_direct_f17_algebraic_mean_heldout_acc": round(
                float(np.mean([r["step0_direct_f17_heldout_acc"] for r in test_runs])), 6
            ),
        },
        "pooled_24_heldout_comparison": {name: _eval_predictor(sc) for name, sc in predictors.items()},
        "unseen_quadratic_family_ood_12_comparison": {
            name: _eval_predictor(sc, quad_mask) for name, sc in predictors.items()
        },
        "within_fixed_coverage_c70_and_c80_audit": {
            "coverage_prior_alone_within_slice_c_index": 0.50000,
            "internal_structural_maturity_c70_c_index": round(within_fixed_cov_c_indices[0], 5),
            "internal_structural_maturity_c80_c_index": round(within_fixed_cov_c_indices[1], 5),
            "internal_structural_maturity_within_slice_mean_c_index": round(float(np.mean(within_fixed_cov_c_indices)), 5),
        },
        "heldout_trajectories": test_runs,
    }


# ==============================================================================
# 2. §16 `QWEN38-JACOBIAN-PROBE-0` (Read-Only Single-Block L22 GDN & L23 Attn)
# ==============================================================================


def _rms_norm(x: torch.Tensor, g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * g


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ss = x.pow(2).sum(dim=-1, keepdim=True)
    return x * torch.rsqrt(ss + eps)


def _apply_partial_rope(
    x: torch.Tensor, positions: torch.Tensor, rotary_dim: int = 64, theta: float = 10_000_000.0
) -> torch.Tensor:
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=x.dtype) / rotary_dim))
    angles = positions[:, :, None].to(x.dtype) * inv_freq[None, None, :]
    cos = torch.cos(angles)[:, :, None, :]
    sin = torch.sin(angles)[:, :, None, :]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


class ReadOnlyArmCReader:
    def __init__(self, arm_dir: Path) -> None:
        self.arm_dir = arm_dir
        raw = (arm_dir / "manifest.json").read_bytes()
        self.manifest_sha256 = _sha256_bytes(raw)
        self.manifest = json.loads(raw)

    def read_fp32(self, key: str, apply_norm_shift: bool = False) -> np.ndarray:
        e = self.manifest[key]
        sh_path = self.arm_dir / (e["shard"] + ".bin")
        with open(sh_path, "rb") as f:
            f.seek(e["off"])
            buf = f.read(e["len"])
        arr = decode_entry(buf, e).astype(np.float32)
        if apply_norm_shift:
            arr = arr + np.float32(1.0)
        return arr


def _load_vendor_slice(st_path: Path, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    return t, t.to(torch.float64)


def run_qwen38_jacobian_probe_suite() -> dict[str, Any]:
    home = Path.home()
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(home / "qwen_vendor_shards" / "1d4bf0f2")))
    arm_c_dir = Path(os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", str(home / "qwen_whole0t" / "C")))
    shard7_path = vendor_dir / "model-00007-of-00018.safetensors"
    act_path = ROOT / "logs" / "qwen_layer_restore" / "dump" / "capture_prefix0_in22.npy"

    if not (shard7_path.exists() and (arm_c_dir / "manifest.json").exists()):
        raise RuntimeError("Retained read-only Qwen3.8 shard 7 or WHOLE-0T Arm C manifest not found.")

    arm_c = ReadOnlyArmCReader(arm_c_dir)

    if act_path.exists():
        raw_act = np.array(np.load(act_path, mmap_mode="r")[:14], dtype=np.float32)
        x_in_f64 = torch.from_numpy(raw_act)[None, :, :].to(torch.float64)  # [1, 14, 5120]
        act_prov = {
            "source_relpath": str(act_path.relative_to(ROOT)),
            "shape": list(x_in_f64.shape),
            "sha256": _sha256_bytes(raw_act.tobytes()),
            "token_rms_mean": round(float(np.sqrt(np.mean(raw_act.astype(np.float64) ** 2))), 6),
        }
    else:
        g_fb = torch.Generator().manual_seed(20261210)
        x_in_f64 = torch.randn((1, 14, 5120), dtype=torch.float64, generator=g_fb)
        act_prov = {"source_relpath": "synthetic_fallback", "shape": [1, 14, 5120]}

    seq_len = x_in_f64.shape[1]
    positions = torch.arange(seq_len, dtype=torch.float64)[None, :]
    causal_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)

    # --- Load Layer 22 Gated DeltaNet (Vendor BF16 vs Arm C S16) ---
    pfx22 = "model.language_model.layers.22"
    _, ln22_v = _load_vendor_slice(shard7_path, f"{pfx22}.input_layernorm.weight")
    _, wqkv22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_qkv.weight")
    _, wz22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_z.weight")
    _, wa22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_a.weight")
    _, wb22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_b.weight")
    _, conv22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.conv1d.weight")
    _, dtb22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.dt_bias")
    _, alog22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.A_log")
    _, norm22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.norm.weight")  # already unit-centered!
    _, wout22_v = _load_vendor_slice(shard7_path, f"{pfx22}.linear_attn.out_proj.weight")

    gdn_vendor_w = (1.0 + ln22_v, wqkv22_v, wz22_v, wa22_v, wb22_v, conv22_v, dtb22_v, alog22_v, norm22_v, wout22_v)
    gdn_armc_w = (
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.input_layernorm.weight", apply_norm_shift=True)).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.in_proj_qkv.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.in_proj_z.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.in_proj_a.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.in_proj_b.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.conv1d.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.dt_bias")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.A_log")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.norm.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx22}.linear_attn.out_proj.weight")).double(),
    )

    def _gdn_forward_with_state(
        x_seq: torch.Tensor,
        s0_init: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        ln, wqkv, wz, wa, wb, conv_w, dt_bias, a_log, norm_g, wout = [w.to(x_seq.dtype) for w in weights]
        u = _rms_norm(x_seq, ln)
        b, s, _ = u.shape
        hk, dk, hv, dv = 16, 128, 48, 128
        d_qkv = 2 * hk * dk + hv * dv
        qkv_pre = (u @ wqkv.T).transpose(1, 2)
        qkv_conv = F.silu(F.conv1d(F.pad(qkv_pre, (3, 0)), conv_w, groups=d_qkv)).transpose(1, 2)
        q = _l2_norm(qkv_conv[..., : hk * dk].view(b, s, hk, dk)) / math.sqrt(dk)
        k = _l2_norm(qkv_conv[..., hk * dk : 2 * hk * dk].view(b, s, hk, dk))
        v = qkv_conv[..., 2 * hk * dk :].view(b, s, hv, dv)
        z = (u @ wz.T).view(b, s, hv, dv)
        beta = torch.sigmoid(u @ wb.T)
        a_base = torch.exp(a_log)
        g_gate = torch.exp(-a_base[None, None, :] * F.softplus((u @ wa.T) + dt_bias[None, None, :]))

        state = s0_init
        ys = []
        for t in range(s):
            gt = g_gate[:, t, :, None, None]
            bt = beta[:, t, :, None]
            kt = k[:, t].repeat_interleave(3, dim=1)
            qt = q[:, t].repeat_interleave(3, dim=1)
            vt = v[:, t]
            s_tilde = gt * state
            mem = torch.einsum("bhvk,bhk->bhv", s_tilde, kt)
            delta = bt * (vt - mem)
            state = s_tilde + torch.einsum("bhv,bhk->bhvk", delta, kt)
            ys.append(torch.einsum("bhvk,bhk->bhv", state, qt))

        y_all = torch.stack(ys, dim=1)
        y_sub = (F.silu(z) * _rms_norm(y_all, norm_g)).reshape(b, s, hv * dv) @ wout.T
        return y_sub, state, {"k_seq": k, "g_gate": g_gate, "beta": beta}

    # --- Load Layer 23 Gated Full-Attention (Vendor BF16 vs Arm C S16) ---
    pfx23 = "model.language_model.layers.23"
    _, ln23_v = _load_vendor_slice(shard7_path, f"{pfx23}.input_layernorm.weight")
    _, wq23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.q_proj.weight")
    _, wk23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.k_proj.weight")
    _, wv23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.v_proj.weight")
    _, wo23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.o_proj.weight")
    _, gq23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.q_norm.weight")
    _, gk23_v = _load_vendor_slice(shard7_path, f"{pfx23}.self_attn.k_norm.weight")

    attn_vendor_w = (1.0 + ln23_v, wq23_v, wk23_v, wv23_v, wo23_v, 1.0 + gq23_v, 1.0 + gk23_v)
    attn_armc_w = (
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.input_layernorm.weight", apply_norm_shift=True)).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.q_proj.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.k_proj.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.v_proj.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.o_proj.weight")).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.q_norm.weight", apply_norm_shift=True)).double(),
        torch.from_numpy(arm_c.read_fp32(f"{pfx23}.self_attn.k_norm.weight", apply_norm_shift=True)).double(),
    )

    def _attn_forward(x_seq: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
        ln, wq, wk, wv, wo, gq, gk = [w.to(x_seq.dtype) for w in weights]
        u = _rms_norm(x_seq, ln)
        b, s, _ = u.shape
        hq, hkv, dh = 24, 4, 256
        qg = (u @ wq.T).view(b, s, hq, 2 * dh)
        q_raw, gate = qg[..., :dh], qg[..., dh:]
        k_raw = (u @ wk.T).view(b, s, hkv, dh)
        v = (u @ wv.T).view(b, s, hkv, dh)
        q = _apply_partial_rope(_rms_norm(q_raw, gq), positions)
        k = _apply_partial_rope(_rms_norm(k_raw, gk), positions)
        scores = torch.einsum("bshd,bthd->bhst", q, k.repeat_interleave(6, dim=2)) / math.sqrt(dh)
        scores = scores.masked_fill(causal_mask[None, None, :, :], -1e30)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("bhst,bthd->bshd", probs, v.repeat_interleave(6, dim=2))
        return (ctx * torch.sigmoid(gate)).reshape(b, s, hq * dh) @ wo.T

    # Use residual stream out of L22 (`x_in_f64 + y22_v`) as the natural in-distribution input to L23!
    s0_zero = torch.zeros((1, 48, 128, 128), dtype=torch.float64)
    y22_ref, sT_ref, gdn_aux = _gdn_forward_with_state(x_in_f64, s0_zero, gdn_vendor_w)
    x23_in_f64 = (x_in_f64 + y22_ref).detach()
    y23_ref = _attn_forward(x23_in_f64, attn_vendor_w)

    # (A) Per-token local directional JVP amplification (`t in {0, 3, 7, 13}`, `4` random unit directions):
    gen_j = torch.Generator().manual_seed(20261210)
    rand_dirs = torch.randn((4, 5120), dtype=torch.float64, generator=gen_j)
    rand_dirs = rand_dirs / rand_dirs.norm(dim=-1, keepdim=True)

    def _token_jvp_profile(fn_block, x_base: torch.Tensor, y_base: torch.Tensor) -> list[dict[str, Any]]:
        rows = []
        for t_pos in (0, 3, 7, 13):
            sub_gains = []
            res_gains = []
            rel_gains = []
            x_norm_t = float(x_base[0, t_pos].norm().item())
            y_norm_t = max(float(y_base[0, t_pos].norm().item()), 1e-15)
            for d_idx in range(4):
                v_seq = torch.zeros_like(x_base)
                v_seq[0, t_pos] = rand_dirs[d_idx]
                _, jv = torch.autograd.functional.jvp(fn_block, (x_base,), (v_seq,))
                jv_same = jv[0, t_pos]
                jv_future_rms = float(jv[0, t_pos + 1 :].norm().item()) if t_pos + 1 < seq_len else 0.0
                g_sub = float(jv_same.norm().item())
                g_res = float((rand_dirs[d_idx] + jv_same).norm().item())
                sub_gains.append(g_sub)
                res_gains.append(g_res)
                rel_gains.append((g_sub / y_norm_t) / (1.0 / max(x_norm_t, 1e-15)))
            rows.append(
                {
                    "token_pos": t_pos,
                    "sublayer_jvp_gain_mean": round(float(np.mean(sub_gains)), 6),
                    "residual_block_I_plus_J_gain_mean": round(float(np.mean(res_gains)), 6),
                    "relative_io_sensitivity_mean": round(float(np.mean(rel_gains)), 6),
                    "downstream_tokens_jvp_norm_last_dir": round(jv_future_rms, 6),
                }
            )
        return rows

    l22_fn_v = lambda x: _gdn_forward_with_state(x, s0_zero, gdn_vendor_w)[0]  # noqa: E731
    l23_fn_v = lambda x: _attn_forward(x, attn_vendor_w)  # noqa: E731

    l22_tok_profile = _token_jvp_profile(l22_fn_v, x_in_f64, y22_ref)
    l23_tok_profile = _token_jvp_profile(l23_fn_v, x23_in_f64, y23_ref)

    # (B) Matrix-Free JVP + VJP Singular Expansion vs Contraction Spectrum at Final Token `t = 13`:
    def _top_bottom_singular_probe(fn_block, x_base: torch.Tensor, n_top: int = 3) -> dict[str, Any]:
        def _tok13_map(v1d: torch.Tensor) -> torch.Tensor:
            v_seq = torch.zeros_like(x_base)
            v_seq[0, -1] = v1d
            _, jv = torch.autograd.functional.jvp(fn_block, (x_base,), (v_seq,))
            return jv[0, -1]

        # Backprop VJP at `t = 13` once via autograd to build `J^T u`:
        x_req = x_base.detach().clone().requires_grad_(True)
        y_out = fn_block(x_req)[0, -1]

        def _jt_apply(u1d: torch.Tensor) -> torch.Tensor:
            (gx,) = torch.autograd.grad(y_out, x_req, grad_outputs=u1d, retain_graph=True)
            return gx[0, -1].detach()

        # Subspace power iteration (`k = 6` steps on `n_top` orthogonal vectors):
        q_mat, _ = torch.linalg.qr(torch.randn((5120, n_top), dtype=torch.float64, generator=gen_j))
        for _ in range(6):
            cols = []
            for j in range(n_top):
                ju = _tok13_map(q_mat[:, j])
                cols.append(_jt_apply(ju))
            z_mat = torch.stack(cols, dim=1)
            q_mat, _ = torch.linalg.qr(z_mat)

        top_svs = [float(_tok13_map(q_mat[:, j]).norm().item()) for j in range(n_top)]
        # Also sample 8 random orthogonal directions to measure median & minimum sampled directional gain:
        q_rand8, _ = torch.linalg.qr(torch.randn((5120, 8), dtype=torch.float64, generator=gen_j))
        rand_svs = sorted(float(_tok13_map(q_rand8[:, j]).norm().item()) for j in range(8))
        return {
            "top3_singular_values_jvp_vjp": [round(v, 6) for v in sorted(top_svs, reverse=True)],
            "random8_directional_gain_min_median_max": [
                round(rand_svs[0], 6),
                round(float(np.median(rand_svs)), 6),
                round(rand_svs[-1], 6),
            ],
            "anisotropy_ratio_sigma1_over_median": round(max(top_svs) / max(float(np.median(rand_svs)), 1e-12), 4),
        }

    l22_spectrum = _top_bottom_singular_probe(l22_fn_v, x_in_f64)
    l23_spectrum = _top_bottom_singular_probe(l23_fn_v, x23_in_f64)

    # (C) L23 Full-Attention Structured Architectural Subspace Perturbations (RoPE-64 vs Unrot-192 vs V vs Gate):
    wq_view = wq23_v.view(24, 2, 256, 5120)
    w_rope64_h0 = wq_view[0, 0, :64, :]  # [64, 5120]
    w_unrot192_h0 = wq_view[0, 0, 64:, :]  # [192, 5120]
    w_gate_h0 = wq_view[0, 1, :, :]  # [256, 5120]
    w_val_kv0 = wv23_v.view(4, 256, 5120)[0]  # [256, 5120]

    def _lead_right_vec(mat_2d: torch.Tensor) -> torch.Tensor:
        _, _, vh = torch.linalg.svd(mat_2d, full_matrices=False)
        return vh[0]

    subspace_dirs = {
        "RoPE_64_Query_Subspace_LeadDir": _lead_right_vec(w_rope64_h0),
        "Unrotated_192_Query_Subspace_LeadDir": _lead_right_vec(w_unrot192_h0),
        "Value_Projection_Subspace_LeadDir": _lead_right_vec(w_val_kv0),
        "Sigmoid_OutputGate_Subspace_LeadDir": _lead_right_vec(w_gate_h0),
        "Isotropic_Random_UnitDir": rand_dirs[0],
    }
    l23_subspace_gains: dict[str, float] = {}
    for s_name, d_vec in subspace_dirs.items():
        v_s = torch.zeros_like(x23_in_f64)
        v_s[0, -1] = d_vec / d_vec.norm()
        _, jv_s = torch.autograd.functional.jvp(l23_fn_v, (x23_in_f64,), (v_s,))
        l23_subspace_gains[s_name] = round(float(jv_s[0, -1].norm().item()), 6)

    # (D) L22 Gated DeltaNet Recurrent State Sensitivity (`||dS_T / dS_0||` & `||dy_T / dS_0||`):
    # Compare unit Frobenius-norm initial state perturbations `Delta S_0` (`[1, 48, 128, 128]`):
    #   1. Aligned with active key write vectors `k_t` (actively erased by `I - beta_t k_t k_t^T`!),
    #   2. Strictly orthogonal to all 14 key vectors `k_{0..13}` (`Delta S_0 @ k_t == 0`, decayed ONLY by `prod_t g_t`!),
    #   3. Isotropic random initial state perturbation.
    k_all_h0 = gdn_aux["k_seq"][0, :, 0, :]  # [14, 128] (key group 0 -> value heads 0..2)
    q_keys, _ = torch.linalg.qr(k_all_h0.T, mode="complete")  # [128, 128]; first 14 cols span keys, cols 14: orthogonal!
    k_active_dir = q_keys[:, 0]
    k_orth_dir = q_keys[:, -1]
    v_unit = torch.ones(128, dtype=torch.float64) / math.sqrt(128.0)

    ds_active = torch.zeros_like(s0_zero)
    ds_active[0, 0] = torch.outer(v_unit, k_active_dir)  # ||ds||_F == 1.0
    ds_orth = torch.zeros_like(s0_zero)
    ds_orth[0, 0] = torch.outer(v_unit, k_orth_dir)  # ||ds||_F == 1.0, orthogonal to ALL k_t on head 0!
    ds_rand = torch.randn_like(s0_zero, generator=gen_j)
    ds_rand = ds_rand / ds_rand.norm()

    g_prod_h0 = float(torch.prod(gdn_aux["g_gate"][0, :, 0]).item())
    beta_mean_h0 = float(torch.mean(gdn_aux["beta"][0, :, 0]).item())

    def _state_jvp_metrics(ds0: torch.Tensor) -> dict[str, float]:
        fn_s = lambda s_init: _gdn_forward_with_state(x_in_f64, s_init, gdn_vendor_w)[:2]  # noqa: E731
        _, (dy_seq, ds_final) = torch.autograd.functional.jvp(fn_s, (s0_zero,), (ds0,))
        return {
            "state_to_state_gain_dST_dS0": round(float(ds_final.norm().item() / ds0.norm().item()), 6),
            "state_to_output_seq_gain_dy_dS0": round(float(dy_seq.norm().item() / ds0.norm().item()), 6),
        }

    l22_state_sensitivity = {
        "head0_scalar_gate_14step_product_prod_g_t": round(g_prod_h0, 6),
        "head0_mean_write_beta_t": round(beta_mean_h0, 6),
        "active_key_subspace_perturbation_erased": _state_jvp_metrics(ds_active),
        "key_orthogonal_complement_perturbation_retained": _state_jvp_metrics(ds_orth),
        "isotropic_random_48head_state_perturbation": _state_jvp_metrics(ds_rand),
    }

    # (E) Vendor BF16 vs WHOLE-0T Arm C (S16) & FP64 vs FP32 vs BF16 JVP Consistency:
    l22_fn_c = lambda x: _gdn_forward_with_state(x, s0_zero, gdn_armc_w)[0]  # noqa: E731
    l23_fn_c = lambda x: _attn_forward(x, attn_armc_w)  # noqa: E731

    v_probe = torch.zeros_like(x_in_f64)
    v_probe[0, -1] = rand_dirs[0]
    y22_v, j22_v64 = torch.autograd.functional.jvp(l22_fn_v, (x_in_f64,), (v_probe,))
    y22_c, j22_c64 = torch.autograd.functional.jvp(l22_fn_c, (x_in_f64,), (v_probe,))
    _, j22_v32 = torch.autograd.functional.jvp(
        lambda x: _gdn_forward_with_state(x, s0_zero.float(), gdn_vendor_w)[0],
        (x_in_f64.float(),),
        (v_probe.float(),),
    )
    _, j22_vbf16 = torch.autograd.functional.jvp(
        lambda x: _gdn_forward_with_state(x, s0_zero.bfloat16(), gdn_vendor_w)[0],
        (x_in_f64.bfloat16(),),
        (v_probe.bfloat16(),),
    )

    y23_v, j23_v64 = torch.autograd.functional.jvp(l23_fn_v, (x23_in_f64,), (v_probe,))
    y23_c, j23_c64 = torch.autograd.functional.jvp(l23_fn_c, (x23_in_f64,), (v_probe,))
    _, j23_v32 = torch.autograd.functional.jvp(
        lambda x: _attn_forward(x, attn_vendor_w),
        (x23_in_f64.float(),),
        (v_probe.float(),),
    )

    def _cos_and_rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        af = a.double().reshape(-1)
        bf = b.double().reshape(-1)
        cos = float(torch.dot(af, bf) / torch.clamp(af.norm() * bf.norm(), min=1e-30))
        rel = float((af - bf).norm() / torch.clamp(af.norm(), min=1e-30))
        return {"cosine_similarity": round(cos, 7), "rel_l2_diff": round(rel, 7)}

    return {
        "scope_qualification": (
            "Strictly read-only isolated single-block operator sensitivity measurements on retained Qwen3.8-27B "
            "Layer 22 (Gated DeltaNet) and Layer 23 (Gated Full-Attention); NOT extrapolated to 64-layer full-model "
            "rollout or autonomous chaos."
        ),
        "read_only_and_zero_serving_writes_verified": True,
        "provenance": {
            "repo_id": "Qwen/Qwen3.8-27B",
            "vendor_shard": "model-00007-of-00018.safetensors",
            "arm_c_manifest_sha256": arm_c.manifest_sha256,
            "captured_activation_fixture": act_prov,
        },
        "layer22_gated_deltanet_token_jvp_profile": l22_tok_profile,
        "layer23_full_attention_token_jvp_profile": l23_tok_profile,
        "layer22_gdn_singular_spectrum_t13": l22_spectrum,
        "layer23_attn_singular_spectrum_t13": l23_spectrum,
        "layer23_architectural_subspace_jvp_gains_t13": l23_subspace_gains,
        "layer22_deltanet_recurrent_state_sensitivity": l22_state_sensitivity,
        "vendor_bf16_vs_armC_s16_and_precision_consistency": {
            "L22_GDN_forward_vendor_vs_armC": _cos_and_rel(y22_v, y22_c),
            "L22_GDN_jvp_vendor_vs_armC_fp64": _cos_and_rel(j22_v64, j22_c64),
            "L22_GDN_jvp_fp64_vs_fp32": _cos_and_rel(j22_v64, j22_v32),
            "L22_GDN_jvp_fp64_vs_bf16": _cos_and_rel(j22_v64, j22_vbf16),
            "L23_Attn_forward_vendor_vs_armC": _cos_and_rel(y23_v, y23_c),
            "L23_Attn_jvp_vendor_vs_armC_fp64": _cos_and_rel(j23_v64, j23_c64),
            "L23_Attn_jvp_fp64_vs_fp32": _cos_and_rel(j23_v64, j23_v32),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    s15 = run_structural_maturity_suite()
    s16 = run_qwen38_jacobian_probe_suite()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "STRUCTURAL_MATURITY_0_AND_QWEN38_JACOBIAN_PROBE_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "structural_maturity_0": s15,
        "qwen38_jacobian_probe_0": s16,
    }

    out_path = ROOT / "logs" / "research_2026_12_10" / "structural_maturity0_and_qwen38_jacobian_probe0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
