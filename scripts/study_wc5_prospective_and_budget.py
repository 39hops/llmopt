"""WEIGHT-CIRCUIT-5: Prospective 5-seed (`3,000`-subject) spectral qualification,
failed-fit resampling audit, parameter-range OOD test, direct zero-classifier
functional reconstruction across domains L in {1, 2, 3}, corrected x^5 Legendre
identity check, and wall-clock computational budget comparison (`PRE-REG WEIGHT-CIRCUIT-5-PROSPECTIVE`).
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmopt.weightspace.circuits import (
    _legendre_polys_rational,
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_circuit26,
    extract_gauge_poly_paths17,
    extract_gauge_wiener_legendre_general,
    extract_gauge_wiener_legendre_spec,
)
import scripts.study_weight_space_circuits as wc1

OUT_JSON = REPO / "logs" / "research_2026_12_05" / "wc5_prospective_and_budget.json"
PROSPECTIVE_SEEDS = (101, 102, 103, 104, 105)


def _gl_quadrature_1d(n_pts: int, max_deg: int):
    nodes, weights = np.polynomial.legendre.leggauss(n_pts)
    u = torch.tensor(nodes, dtype=torch.float64)
    w = torch.tensor(weights, dtype=torch.float64) * 0.5
    p_cols = [torch.ones_like(u)]
    if max_deg >= 1:
        p_cols.append(u.clone())
    for m in range(1, max_deg):
        nxt = ((2 * m + 1) * u * p_cols[m] - m * p_cols[m - 1]) / (m + 1)
        p_cols.append(nxt)
    p_tilde = torch.stack(
        [math.sqrt(2 * m + 1) * p_cols[m] for m in range(max_deg + 1)], dim=1
    )
    return u, w, p_tilde


def _eval_mlp_1d_f64(weights: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    w64 = [t.double() for t in weights]
    xg = (x[:, None] if x.ndim == 1 else x).double()
    h1 = torch.tanh(xg @ w64[0].T + w64[1])
    h2 = torch.tanh(h1 @ w64[2].T + w64[3])
    return (h2 @ w64[4].T + w64[5])[:, 0]


def _extract_direct_spatial_grid(weights: list[torch.Tensor], k_pts: int, L: float = 2.0) -> torch.Tensor:
    xg = torch.linspace(-L, L, k_pts, dtype=torch.float64)
    return _eval_mlp_1d_f64(weights, xg).float()


def train_frozen_wc5_classifier(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    eval_sets: dict[str, torch.Tensor],
    y_te: torch.Tensor,
    seed: int,
    n_classes: int = 4,
    *,
    epochs: int = 350,
    lr: float = 4e-3,
    wd: float = 1e-3,
    seed_offset: int = 500,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Frozen prospective classifier specified in PRE-REG WEIGHT-CIRCUIT-5-PROSPECTIVE."""
    torch.manual_seed(seed + seed_offset)
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True)
    inv_sd = torch.where(sd > 1e-4, 1.0 / sd.clamp(min=1e-4), torch.zeros_like(sd))
    x_tr_n = ((x_tr - mu) * inv_sd).clamp(-10.0, 10.0)

    clf = nn.Sequential(
        nn.Linear(x_tr.shape[1], 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, n_classes),
    )
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        logits = clf(x_tr_n)
        loss = nn.functional.cross_entropy(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    clf.eval()
    accs: dict[str, float] = {}
    preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, x_ev in eval_sets.items():
            x_ev_n = ((x_ev - mu) * inv_sd).clamp(-10.0, 10.0)
            pr = clf(x_ev_n).argmax(dim=-1)
            preds[k] = pr
            accs[k] = float((pr == y_te).float().mean())
    return accs, preds


def build_norm_matched_split_with_audit(
    n_subjects: int,
    seed: int,
    split_tag: str,
    exclude: set[tuple[str, tuple[float, float, float]]],
    *,
    mse_threshold: float | None = 0.008,
    coeff_drawer=None,
) -> tuple[list[wc1.CircSubject], dict]:
    """Build sphere-projected Regime N subjects while recording exact candidate/rejection counts."""
    if coeff_drawer is None:
        coeff_drawer = wc1.draw_coeffs_4
    need_per_fam = n_subjects // len(wc1.FAMILIES_4)
    by_fam: dict[int, list[wc1.CircSubject]] = {k: [] for k in range(len(wc1.FAMILIES_4))}
    attempted_by_fam = {fam: 0 for fam in wc1.FAMILIES_4}
    rejected_by_fam = {fam: 0 for fam in wc1.FAMILIES_4}
    rejected_mses: list[float] = []

    round_idx = 0
    while any(len(by_fam[k]) < need_per_fam for k in range(len(wc1.FAMILIES_4))):
        cand_specs = []
        for k, fam in enumerate(wc1.FAMILIES_4):
            rem = need_per_fam - len(by_fam[k])
            if rem <= 0:
                continue
            mult = 1 if mse_threshold is None else 2
            for m in range(max(1, rem * mult)):
                rng = random.Random(f"wc5-{split_tag}-{fam}-{seed}-{round_idx}-{m}")
                coeffs = coeff_drawer(rng)
                if (fam, coeffs) in exclude:
                    continue
                exclude.add((fam, coeffs))
                cand_specs.append((fam, k, coeffs, rng.randrange(2**31) + 17))
        round_idx += 1
        if not cand_specs:
            continue
        ws_n, mses_n = wc1.fit_batch_mlps(cand_specs, norm_matched=True)
        for idx, (fam, k, coeffs, _) in enumerate(cand_specs):
            if len(by_fam[k]) >= need_per_fam:
                continue
            attempted_by_fam[fam] += 1
            mse_val = float(mses_n[idx])
            if mse_threshold is None or mse_val < mse_threshold:
                by_fam[k].append(wc1.CircSubject(fam, k, coeffs, ws_n[idx], mse_val))
            else:
                rejected_by_fam[fam] += 1
                rejected_mses.append(mse_val)
        if round_idx > 16:
            raise RuntimeError("Exceeded max rounds in build_norm_matched_split_with_audit")

    subs: list[wc1.CircSubject] = []
    for i in range(need_per_fam):
        for k in range(len(wc1.FAMILIES_4)):
            subs.append(by_fam[k][i])

    x_dense = torch.linspace(-2.0, 2.0, 256)
    fit_rmses = []
    for s in subs:
        y_true = wc1.eval_target_4(s.family, s.coeffs, x_dense[:, None])[:, 0].double()
        y_pred = _eval_mlp_1d_f64(s.weights, x_dense)
        fit_rmses.append(float((y_pred - y_true).pow(2).mean().sqrt()))

    total_attempted = sum(attempted_by_fam.values())
    total_rejected = sum(rejected_by_fam.values())
    audit = {
        "n_accepted": len(subs),
        "total_attempted": total_attempted,
        "total_rejected_mse_ge_0p008": total_rejected,
        "rejection_rate": round(total_rejected / max(total_attempted, 1), 5),
        "attempted_by_family": attempted_by_fam,
        "rejected_by_family": rejected_by_fam,
        "accepted_fit_rmse_mean": round(float(np.mean(fit_rmses)), 6),
        "accepted_fit_rmse_p95": round(float(np.percentile(fit_rmses, 95)), 6),
        "accepted_fit_rmse_max": round(float(np.max(fit_rmses)), 6),
        "accepted_fit_rmse_gt_0p08_count": int(sum(1 for r in fit_rmses if r > 0.08)),
        "rejected_norm_mse_mean": round(float(np.mean(rejected_mses)), 6) if rejected_mses else 0.0,
    }
    return subs, audit


def _paired_ci_stats(
    arm_preds_concat: torch.Tensor,
    ref_preds_concat: torch.Tensor,
    y_concat: torch.Tensor,
    arm_seed_accs: list[float],
    ref_seed_accs: list[float],
    rng_seed: int = 20261205,
) -> dict:
    """Exact paired per-subject McNemar/bootstrap 95% CI (N = 1,000 test subjects) + 5-seed paired t-interval."""
    arm_ok = (arm_preds_concat == y_concat).double().numpy()
    ref_ok = (ref_preds_concat == y_concat).double().numpy()
    diff_item = arm_ok - ref_ok  # in {-1, 0, +1}, length 1000
    mean_diff = float(np.mean(diff_item))

    # 4,000-draw paired subject-level bootstrap over the 1,000 held-out test items
    # (note: subject-level resampling conditional on the 5 trained classifiers; see seed_paired_t_95ci_df4 for cross-seed uncertainty)
    rng = np.random.default_rng(rng_seed)
    n_items = len(diff_item)
    boot_idx = rng.integers(0, n_items, size=(4000, n_items))
    boot_means = diff_item[boot_idx].mean(axis=1)
    ci_boot_lo, ci_boot_hi = np.percentile(boot_means, [2.5, 97.5])

    # 5-seed paired difference t-interval (df = 4, t_{0.975, 4} = 2.776445)
    seed_diffs = np.array(arm_seed_accs, dtype=np.float64) - np.array(ref_seed_accs, dtype=np.float64)
    sd_seed = float(np.std(seed_diffs, ddof=1))
    se_seed = sd_seed / math.sqrt(len(seed_diffs))
    t_crit_df4 = 2.7764451051977987

    n_arm_only = int(np.sum((arm_ok == 1) & (ref_ok == 0)))
    n_ref_only = int(np.sum((arm_ok == 0) & (ref_ok == 1)))

    return {
        "mean_delta": round(mean_diff, 5),
        "seed_deltas": [round(float(d), 5) for d in seed_diffs],
        "wins_out_of_5_seeds": int(np.sum(seed_diffs > 0)),
        "ties_out_of_5_seeds": int(np.sum(seed_diffs == 0)),
        "bootstrap_95ci_1000items": [round(float(ci_boot_lo), 5), round(float(ci_boot_hi), 5)],
        "seed_paired_t_95ci_df4": [
            round(float(np.mean(seed_diffs) - t_crit_df4 * se_seed), 5),
            round(float(np.mean(seed_diffs) + t_crit_df4 * se_seed), 5),
        ],
        "discordant_pairs_arm_vs_ref": [n_arm_only, n_ref_only],
    }


def _make_gauge_and_broken_twins(subs: list[wc1.CircSubject], seed_tag: int):
    g_twins = []
    r_twins = []
    for idx, s in enumerate(subs):
        gen = torch.Generator().manual_seed(seed_tag * 10000 + idx + 1)
        p1 = torch.randperm(wc1.HIDDEN, generator=gen)
        p2 = torch.randperm(wc1.HIDDEN, generator=gen)
        s1 = torch.randint(0, 2, (wc1.HIDDEN,), generator=gen) * 2 - 1
        s2 = torch.randint(0, 2, (wc1.HIDDEN,), generator=gen) * 2 - 1
        g_twins.append(apply_hyperoctahedral_gauge(s.weights, p1, s1, p2, s2))
        r_twins.append(apply_row_only_perm(s.weights, p1, p2))
    return g_twins, r_twins


def _extract_all_frozen_arms(weights_list: list[list[torch.Tensor]]) -> dict[str, torch.Tensor]:
    p17 = []
    c26 = []
    wc3_15 = []
    pure5_m4 = []
    kurt15_m4 = []
    unaliased19_m6 = []
    pure7_m6 = []
    g5 = []
    g8 = []
    g16 = []
    g32 = []

    for w in weights_list:
        p17.append(extract_gauge_poly_paths17(w))
        c26.append(extract_gauge_circuit26(w))
        v_wc3 = extract_gauge_wiener_legendre_spec(w)
        wc3_15.append(v_wc3)
        pure5_m4.append(v_wc3[:5])
        kurt15_m4.append(
            extract_gauge_wiener_legendre_general(
                w, max_deg=4, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="empirical_kurtosis"
            )
        )
        v_m6 = extract_gauge_wiener_legendre_general(
            w, max_deg=6, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="wiener_gaussian"
        )
        unaliased19_m6.append(v_m6)
        pure7_m6.append(v_m6[:7])
        g5.append(_extract_direct_spatial_grid(w, 5))
        g8.append(_extract_direct_spatial_grid(w, 8))
        g16.append(_extract_direct_spatial_grid(w, 16))
        g32.append(_extract_direct_spatial_grid(w, 32))

    return {
        "PolyPaths17": torch.stack(p17),
        "Circuit26_OriginJet5": torch.stack(c26),
        "WC3_Full15d_M4": torch.stack(wc3_15),
        "Frozen_PureSpec5d_M4": torch.stack(pure5_m4),
        "Frozen_EmpiricalKurtosis15d_M4": torch.stack(kurt15_m4),
        "Frozen_Unaliased19d_M6": torch.stack(unaliased19_m6),
        "Frozen_PureSpec7d_M6": torch.stack(pure7_m6),
        "DirectSpatialGrid_5pt": torch.stack(g5),
        "DirectSpatialGrid_8pt": torch.stack(g8),
        "DirectSpatialGrid_16pt": torch.stack(g16),
        "DirectSpatialGrid_32pt": torch.stack(g32),
    }


def run_part1_prospective_cohort_a() -> dict:
    """5 fresh seeds (101..105), 600 subjects/seed = 3,000 subjects (400 train / 200 test per seed)."""
    seed_audits = {}
    arm_names = (
        "PolyPaths17",
        "Circuit26_OriginJet5",
        "WC3_Full15d_M4",
        "Frozen_PureSpec5d_M4",
        "Frozen_EmpiricalKurtosis15d_M4",
        "Frozen_Unaliased19d_M6",
        "Frozen_PureSpec7d_M6",
        "DirectSpatialGrid_5pt",
        "DirectSpatialGrid_8pt",
        "DirectSpatialGrid_16pt",
        "DirectSpatialGrid_32pt",
    )
    intact_by_arm: dict[str, list[float]] = {a: [] for a in arm_names}
    gauge_by_arm: dict[str, list[float]] = {a: [] for a in arm_names}
    broken_by_arm: dict[str, list[float]] = {a: [] for a in arm_names}
    wc1_hp_intact_by_arm: dict[str, list[float]] = {a: [] for a in arm_names}
    preds_by_arm: dict[str, list[torch.Tensor]] = {a: [] for a in arm_names}
    y_te_all: list[torch.Tensor] = []

    for seed in PROSPECTIVE_SEEDS:
        used: set = set()
        tr_subs, tr_audit = build_norm_matched_split_with_audit(400, seed, "train", used, mse_threshold=0.008)
        te_subs, te_audit = build_norm_matched_split_with_audit(200, seed + 1000, "test", used, mse_threshold=0.008)
        seed_audits[f"seed_{seed}"] = {"train": tr_audit, "test": te_audit}

        g_twins, r_twins = _make_gauge_and_broken_twins(te_subs, seed)
        feats_tr = _extract_all_frozen_arms([s.weights for s in tr_subs])
        feats_te_i = _extract_all_frozen_arms([s.weights for s in te_subs])
        feats_te_g = _extract_all_frozen_arms(g_twins)
        feats_te_r = _extract_all_frozen_arms(r_twins)

        y_tr = torch.tensor([s.label for s in tr_subs], dtype=torch.long)
        y_te = torch.tensor([s.label for s in te_subs], dtype=torch.long)
        y_te_all.append(y_te)

        for arm in arm_names:
            accs, preds = train_frozen_wc5_classifier(
                feats_tr[arm],
                y_tr,
                {"intact": feats_te_i[arm], "gauge": feats_te_g[arm], "broken": feats_te_r[arm]},
                y_te,
                seed=seed,
            )
            intact_by_arm[arm].append(accs["intact"])
            gauge_by_arm[arm].append(accs["gauge"])
            broken_by_arm[arm].append(accs["broken"])
            preds_by_arm[arm].append(preds["intact"])

            # Sensitivity check with original WC1 classifier hyperparameters (epochs=250, lr=3e-3)
            accs_wc1, _ = wc1.train_and_eval_feature_mlp(
                feats_tr[arm], y_tr, {"intact": feats_te_i[arm]}, y_te, seed=seed
            )
            wc1_hp_intact_by_arm[arm].append(accs_wc1["intact"])

    y_concat = torch.cat(y_te_all, dim=0)
    preds_concat = {a: torch.cat(preds_by_arm[a], dim=0) for a in arm_names}

    arm_summary = {}
    for arm in arm_names:
        vals_i = intact_by_arm[arm]
        vals_g = gauge_by_arm[arm]
        vals_r = broken_by_arm[arm]
        arm_summary[arm] = {
            "feature_dim": int(
                {
                    "PolyPaths17": 17,
                    "Circuit26_OriginJet5": 26,
                    "WC3_Full15d_M4": 15,
                    "Frozen_PureSpec5d_M4": 5,
                    "Frozen_EmpiricalKurtosis15d_M4": 15,
                    "Frozen_Unaliased19d_M6": 19,
                    "Frozen_PureSpec7d_M6": 7,
                    "DirectSpatialGrid_5pt": 5,
                    "DirectSpatialGrid_8pt": 8,
                    "DirectSpatialGrid_16pt": 16,
                    "DirectSpatialGrid_32pt": 32,
                }[arm]
            ),
            "zero_spatial_grid": not arm.startswith("DirectSpatialGrid"),
            "intact_per_seed": [round(v, 4) for v in vals_i],
            "intact_mean": round(float(np.mean(vals_i)), 5),
            "intact_sd": round(float(np.std(vals_i, ddof=1)), 5),
            "gauge_mean": round(float(np.mean(vals_g)), 5),
            "gauge_drop": round(float(np.mean(vals_i) - np.mean(vals_g)), 6),
            "broken_mean": round(float(np.mean(vals_r)), 5),
            "wc1_hyperparam_sensitivity_mean": round(float(np.mean(wc1_hp_intact_by_arm[arm])), 5),
        }

    paired_vs_c26 = {}
    paired_vs_wc3 = {}
    for arm in (
        "WC3_Full15d_M4",
        "Frozen_PureSpec5d_M4",
        "Frozen_EmpiricalKurtosis15d_M4",
        "Frozen_Unaliased19d_M6",
        "Frozen_PureSpec7d_M6",
    ):
        paired_vs_c26[arm] = _paired_ci_stats(
            preds_concat[arm],
            preds_concat["Circuit26_OriginJet5"],
            y_concat,
            intact_by_arm[arm],
            intact_by_arm["Circuit26_OriginJet5"],
        )
        if arm != "WC3_Full15d_M4":
            paired_vs_wc3[arm] = _paired_ci_stats(
                preds_concat[arm],
                preds_concat["WC3_Full15d_M4"],
                y_concat,
                intact_by_arm[arm],
                intact_by_arm["WC3_Full15d_M4"],
            )

    # Unfiltered cohort control (zero resampling: mse_threshold=None on seed 101, 400 train / 200 test)
    used_raw: set = set()
    tr_raw, tr_raw_audit = build_norm_matched_split_with_audit(400, 101, "raw_tr", used_raw, mse_threshold=None)
    te_raw, te_raw_audit = build_norm_matched_split_with_audit(200, 1101, "raw_te", used_raw, mse_threshold=None)
    f_tr_raw = _extract_all_frozen_arms([s.weights for s in tr_raw])
    f_te_raw = _extract_all_frozen_arms([s.weights for s in te_raw])
    y_tr_raw = torch.tensor([s.label for s in tr_raw], dtype=torch.long)
    y_te_raw = torch.tensor([s.label for s in te_raw], dtype=torch.long)
    unfiltered_accs = {}
    for arm in arm_names:
        ac_r, _ = train_frozen_wc5_classifier(
            f_tr_raw[arm], y_tr_raw, {"intact": f_te_raw[arm]}, y_te_raw, seed=101
        )
        unfiltered_accs[arm] = round(ac_r["intact"], 4)

    return {
        "prospective_seeds": list(PROSPECTIVE_SEEDS),
        "n_train_per_seed": 400,
        "n_test_per_seed": 200,
        "total_subjects_fit": 3000,
        "total_held_out_test_subjects": 1000,
        "resampling_and_failed_fit_audit": seed_audits,
        "unfiltered_no_resampling_control_seed101": {
            "train_audit": tr_raw_audit,
            "test_audit": te_raw_audit,
            "intact_accuracy_by_arm": unfiltered_accs,
        },
        "arm_summary": arm_summary,
        "paired_differences_vs_Circuit26_OriginJet5": paired_vs_c26,
        "paired_differences_vs_WC3_Full15d_M4": paired_vs_wc3,
    }


def run_part2_parameter_ood_and_reconstruction() -> dict:
    """True parameter-subinterval OOD + direct zero-classifier functional reconstruction across domains L in {1, 2, 3}."""
    # 2a. Parameter-range OOD: interior band vs disjoint extrapolation band
    def _draw_interior(rng: random.Random) -> tuple[float, float, float]:
        amp = round(rng.uniform(0.85, 1.35) * rng.choice((-1.0, 1.0)), 4)
        freq = round(rng.uniform(0.88, 1.12), 4)
        phase = round(rng.uniform(-0.28, 0.28), 4)
        return (amp, freq, phase)

    def _draw_extrapolation_ood(rng: random.Random) -> tuple[float, float, float]:
        amp = round(rng.uniform(0.65, 1.55) * rng.choice((-1.0, 1.0)), 4)
        freq = round(
            rng.uniform(0.60, 0.80) if rng.random() < 0.5 else rng.uniform(1.20, 1.45),
            4,
        )
        phase = round(
            rng.uniform(-0.65, -0.35) if rng.random() < 0.5 else rng.uniform(0.35, 0.65),
            4,
        )
        return (amp, freq, phase)

    used_ood: set = set()
    tr_in, _ = build_norm_matched_split_with_audit(
        400, 301, "in_tr", used_ood, mse_threshold=0.012, coeff_drawer=_draw_interior
    )
    te_in, _ = build_norm_matched_split_with_audit(
        200, 302, "in_te", used_ood, mse_threshold=0.012, coeff_drawer=_draw_interior
    )
    te_ood, ood_audit = build_norm_matched_split_with_audit(
        200, 303, "ood_te", used_ood, mse_threshold=0.015, coeff_drawer=_draw_extrapolation_ood
    )

    f_tr_in = _extract_all_frozen_arms([s.weights for s in tr_in])
    f_te_in = _extract_all_frozen_arms([s.weights for s in te_in])
    f_te_ood = _extract_all_frozen_arms([s.weights for s in te_ood])
    y_tr_in = torch.tensor([s.label for s in tr_in], dtype=torch.long)
    y_te_in = torch.tensor([s.label for s in te_in], dtype=torch.long)
    y_te_ood = torch.tensor([s.label for s in te_ood], dtype=torch.long)

    param_ood_results = {}
    for arm in (
        "PolyPaths17",
        "Circuit26_OriginJet5",
        "WC3_Full15d_M4",
        "Frozen_PureSpec5d_M4",
        "Frozen_Unaliased19d_M6",
        "DirectSpatialGrid_16pt",
        "DirectSpatialGrid_32pt",
    ):
        accs_in, _ = train_frozen_wc5_classifier(
            f_tr_in[arm], y_tr_in, {"in_band": f_te_in[arm]}, y_te_in, seed=301
        )
        accs_ood, _ = train_frozen_wc5_classifier(
            f_tr_in[arm], y_tr_in, {"ood_band": f_te_ood[arm]}, y_te_ood, seed=301
        )
        param_ood_results[arm] = {
            "in_band_acc": round(accs_in["in_band"], 4),
            "ood_extrapolation_acc": round(accs_ood["ood_band"], 4),
            "ood_drop": round(accs_in["in_band"] - accs_ood["ood_band"], 4),
        }

    # 2b. Direct Zero-Classifier Functional Reconstruction across 8 diverse families & domains L in {1, 2, 3}
    recon_families = (
        "smooth_poly_p3",
        "runge_rat",
        "gaussian_bump",
        "osc_sin_2pi",
        "osc_sin_3pi",
        "nonsmooth_abs_kink",
        "nonsmooth_relu",
        "localized_tanh_step",
    )

    def _eval_recon_target(fam: str, amp: float, shift: float, u: torch.Tensor) -> torch.Tensor:
        z = u - shift
        if fam == "smooth_poly_p3":
            return amp * 0.5 * (5.0 * z.pow(3) - 3.0 * z)
        if fam == "runge_rat":
            return amp * (1.0 / (1.0 + 3.5 * z.pow(2)) - 0.45)
        if fam == "gaussian_bump":
            return amp * (torch.exp(-2.8 * z.pow(2)) - 0.5)
        if fam == "osc_sin_2pi":
            return amp * torch.sin(2.0 * math.pi * z)
        if fam == "osc_sin_3pi":
            return amp * torch.sin(3.0 * math.pi * z)
        if fam == "nonsmooth_abs_kink":
            return amp * (torch.abs(z - 0.15) - 0.5)
        if fam == "nonsmooth_relu":
            return amp * (torch.relu(z - 0.05) - 0.25)
        if fam == "localized_tanh_step":
            return amp * torch.tanh(6.0 * z)
        raise ValueError(fam)

    # Fit 16 norm-matched MLPs per family on [-2, 2] (128 total)
    x_fit = torch.linspace(-2.0, 2.0, 192)[:, None]
    u_fit = x_fit / 2.0
    dims = [(wc1.HIDDEN, 1), (wc1.HIDDEN,), (wc1.HIDDEN, wc1.HIDDEN), (wc1.HIDDEN,), (1, wc1.HIDDEN), (1,)]
    init_per_idx: list[list[torch.Tensor]] = [[] for _ in range(6)]
    y_targets = []
    meta_specs = []
    for f_idx, fam in enumerate(recon_families):
        for s_idx in range(16):
            rng = random.Random(f"wc5-recon-{fam}-{s_idx}")
            amp = rng.uniform(0.8, 1.3) * rng.choice((-1.0, 1.0))
            shift = rng.uniform(-0.25, 0.25)
            gen = torch.Generator().manual_seed(7000 + f_idx * 100 + s_idx)
            for k, d in enumerate(dims):
                init_per_idx[k].append(torch.randn(d, generator=gen) * (0.7 / math.sqrt(d[-1])))
            y_targets.append(_eval_recon_target(fam, amp, shift, u_fit))
            meta_specs.append((fam, amp, shift))

    bw = [torch.stack(init_per_idx[k]).detach() for k in range(6)]
    wc1.project_batch_norms_inplace(bw)
    for t in bw:
        t.requires_grad_(True)
    y_batch = torch.stack(y_targets)
    xg = x_fit[None, :, :].expand(len(meta_specs), -1, -1)
    opt = torch.optim.Adam(bw[:5], lr=0.03)
    for _ in range(600):
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2))
        loss = (pred - y_batch).pow(2).mean(dim=(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        wc1.project_batch_norms_inplace(bw)

    recon_ws = [[bw[k][b].detach().clone() for k in range(6)] for b in range(len(meta_specs))]

    u_gl, w_gl, p_tilde_12 = _gl_quadrature_1d(256, max_deg=12)
    u_sup = torch.linspace(-1.0, 1.0, 513, dtype=torch.float64)
    # Orthonormal Legendre basis on u_sup up to degree 12
    p_sup_cols = [torch.ones_like(u_sup), u_sup.clone()]
    for m in range(1, 12):
        p_sup_cols.append(((2 * m + 1) * u_sup * p_sup_cols[m] - m * p_sup_cols[m - 1]) / (m + 1))
    p_tilde_sup = torch.stack([math.sqrt(2 * m + 1) * p_sup_cols[m] for m in range(13)], dim=1)

    recon_by_family_M_at_L2 = {}
    for fam in recon_families:
        idxs = [i for i, (f, _, _) in enumerate(meta_specs) if f == fam]
        fam_entry = {}
        for m_deg in (4, 6, 8, 12):
            mode_errs = []
            ise_wc_list = []
            rmse_wc_list = []
            linf_wc_list = []
            rmse_true_proj_list = []
            tail_share_list = []
            for i in idxs:
                w = recon_ws[i]
                f_gl = _eval_mlp_1d_f64(w, 2.0 * u_gl)
                f_sup = _eval_mlp_1d_f64(w, 2.0 * u_sup)
                f_hat_true = (f_gl[:, None] * p_tilde_12[:, : m_deg + 1] * w_gl[:, None]).sum(dim=0)

                det = extract_gauge_wiener_legendre_general(
                    w,
                    max_deg=m_deg,
                    domain_half_width=2.0,
                    unaliased_gaunt=True,
                    saturation_mode="mackay",
                    ortho_mode="empirical_kurtosis",
                    return_details=True,
                )
                f_hat_wc = det["f_hat"]  # [m_deg + 1]
                mode_errs.append(float((f_hat_wc - f_hat_true).pow(2).mean().sqrt()))

                # Reconstruct on GL and sup grids:
                rec_wc_gl = p_tilde_12[:, : m_deg + 1] @ f_hat_wc
                rec_wc_sup = p_tilde_sup[:, : m_deg + 1] @ f_hat_wc
                rec_true_gl = p_tilde_12[:, : m_deg + 1] @ f_hat_true

                # Normalized L^2([-L, L], dx/(2L)) ISE & unnormalized dx ISE (= 2*L * norm_ise)
                norm_ise_wc = float(((f_gl - rec_wc_gl).pow(2) * w_gl).sum())
                ise_wc_list.append(4.0 * norm_ise_wc)  # int_{-2}^2 (f - f_tilde)^2 dx
                rmse_wc_list.append(math.sqrt(norm_ise_wc))
                linf_wc_list.append(float((f_sup - rec_wc_sup).abs().max()))

                norm_ise_true = float(((f_gl - rec_true_gl).pow(2) * w_gl).sum())
                rmse_true_proj_list.append(math.sqrt(norm_ise_true))

                tot_var = float(((f_gl - f_hat_true[0]).pow(2) * w_gl).sum())
                tail_energy = max(0.0, tot_var - float(f_hat_true[1:].pow(2).sum()))
                tail_share_list.append(tail_energy / max(tot_var, 1e-12))

            fam_entry[f"M_{m_deg}"] = {
                "mode_coeff_rmse": round(float(np.mean(mode_errs)), 5),
                "wc_zero_grid_ise_dx": round(float(np.mean(ise_wc_list)), 5),
                "wc_zero_grid_l2_rmse": round(float(np.mean(rmse_wc_list)), 5),
                "wc_zero_grid_linf_max": round(float(np.mean(linf_wc_list)), 5),
                "exact_oracle_trunc_l2_rmse": round(float(np.mean(rmse_true_proj_list)), 5),
                "unexplained_tail_energy_fraction_R_gt_M": round(float(np.mean(tail_share_list)), 5),
            }
        recon_by_family_M_at_L2[fam] = fam_entry

    # Domain sensitivity across L in {1.0, 2.0, 3.0} at M = 6
    domain_sensitivity_M6 = {}
    for L_val in (1.0, 2.0, 3.0):
        rmses = []
        linfs = []
        tail_shares = []
        for w in recon_ws:
            f_gl = _eval_mlp_1d_f64(w, L_val * u_gl)
            f_sup = _eval_mlp_1d_f64(w, L_val * u_sup)
            f_hat_true = (f_gl[:, None] * p_tilde_12[:, :7] * w_gl[:, None]).sum(dim=0)
            det = extract_gauge_wiener_legendre_general(
                w,
                max_deg=6,
                domain_half_width=L_val,
                unaliased_gaunt=True,
                saturation_mode="mackay",
                ortho_mode="empirical_kurtosis",
                return_details=True,
            )
            f_hat_wc = det["f_hat"]
            rec_gl = p_tilde_12[:, :7] @ f_hat_wc
            rec_sup = p_tilde_sup[:, :7] @ f_hat_wc
            rmses.append(math.sqrt(float(((f_gl - rec_gl).pow(2) * w_gl).sum())))
            linfs.append(float((f_sup - rec_sup).abs().max()))
            tot_var = float(((f_gl - f_hat_true[0]).pow(2) * w_gl).sum())
            tail_shares.append(max(0.0, tot_var - float(f_hat_true[1:].pow(2).sum())) / max(tot_var, 1e-12))
        domain_sensitivity_M6[f"L_{L_val:.1f}"] = {
            "wc_m6_l2_rmse": round(float(np.mean(rmses)), 5),
            "wc_m6_linf_max": round(float(np.mean(linfs)), 5),
            "tail_energy_fraction_R_gt_6": round(float(np.mean(tail_shares)), 5),
        }

    # 2c. Exact rational proof of x^5 Legendre expansion:
    # P_1(x) = x, P_3(x) = (5 x^3 - 3 x)/2, P_5(x) = (63 x^5 - 70 x^3 + 15 x)/8
    leg_q = _legendre_polys_rational(5)
    # Verify (8*P_5 + 28*P_3 + 27*P_1) / 63 == x^5
    comb_x5 = [Fraction(0)] * 6
    for deg_idx, weight in ((1, Fraction(27, 63)), (3, Fraction(28, 63)), (5, Fraction(8, 63))):
        for k_pow, c_val in enumerate(leg_q[deg_idx]):
            comb_x5[k_pow] += weight * c_val
    exact_x5_verified = comb_x5 == [
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(1),
    ]

    return {
        "parameter_subinterval_ood": {
            "ood_test_fit_audit": ood_audit,
            "accuracy_by_arm": param_ood_results,
        },
        "direct_zero_classifier_reconstruction_L2": recon_by_family_M_at_L2,
        "domain_sensitivity_M6": domain_sensitivity_M6,
        "exact_x5_legendre_identity_verification": {
            "formula": "x^5 = (8/63)*P_5(x) + (4/9)*P_3(x) + (3/7)*P_1(x) = (8*P_5 + 28*P_3 + 27*P_1)/63",
            "p1_coeff_exact": str(Fraction(27, 63)),
            "p3_coeff_exact": str(Fraction(28, 63)),
            "p5_coeff_exact": str(Fraction(8, 63)),
            "historical_wc4_prose_typo_was": "28/45 (instead of 28/63 = 4/9)",
            "exact_polynomial_identity_verified": exact_x5_verified,
        },
    }


def run_part3_wallclock_budget() -> dict:
    """Measure exact extraction + reconstruction wall-clock cost (us/network) vs direct K-point spatial evaluation."""
    used: set = set()
    subs, _ = build_norm_matched_split_with_audit(200, 555, "bench", used, mse_threshold=0.008)
    ws_list = [s.weights for s in subs]

    # Precompute GL quadrature nodes/bases for fair K-point spatial projection timing
    gl_cache = {k: _gl_quadrature_1d(k, max_deg=min(6, k - 1)) for k in (5, 8, 16, 32)}
    _, _, p_sup_6 = _gl_quadrature_1d(32, max_deg=6)

    def _bench_fn(fn, n_warm: int = 20) -> float:
        for w in ws_list[:n_warm]:
            fn(w)
        t0 = time.perf_counter()
        for w in ws_list:
            fn(w)
        dt = time.perf_counter() - t0
        return (dt * 1e6) / len(ws_list)

    us_poly17 = _bench_fn(extract_gauge_poly_paths17)
    us_c26 = _bench_fn(extract_gauge_circuit26)
    us_wc3_m4 = _bench_fn(extract_gauge_wiener_legendre_spec)
    us_wc4_m4_kurt = _bench_fn(
        lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=4, unaliased_gaunt=True, ortho_mode="empirical_kurtosis", sort_sums=False
        )
    )
    us_wc4_m6_unaliased = _bench_fn(
        lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=6, unaliased_gaunt=True, ortho_mode="wiener_gaussian", sort_sums=False
        )
    )
    us_wc4_m6_sorted = _bench_fn(
        lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=6, unaliased_gaunt=True, ortho_mode="wiener_gaussian", sort_sums=True
        )
    )
    us_wc4_m8_unaliased = _bench_fn(
        lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=8, unaliased_gaunt=True, ortho_mode="wiener_gaussian", sort_sums=False
        )
    )

    spatial_eval_us = {}
    spatial_gl_proj_us = {}
    for k in (5, 8, 16, 32):
        u_k, w_k, p_k = gl_cache[k]
        x_k = 2.0 * u_k
        spatial_eval_us[f"K_{k}_forward_only"] = round(
            _bench_fn(lambda w, x=x_k: _eval_mlp_1d_f64(w, x)), 2
        )
        spatial_gl_proj_us[f"K_{k}_forward_plus_legendre_proj"] = round(
            _bench_fn(lambda w, x=x_k, wk=w_k, pk=p_k: (_eval_mlp_1d_f64(w, x)[:, None] * pk * wk[:, None]).sum(dim=0)),
            2,
        )

    # Reconstruction evaluation time once 7 Legendre modes f_hat[0..6] are extracted (32 points)
    f_hat_dummy = torch.randn(7, dtype=torch.float64)
    t0 = time.perf_counter()
    for _ in range(2000):
        _ = p_sup_6 @ f_hat_dummy
    us_eval_from_modes_32pt = ((time.perf_counter() - t0) * 1e6) / 2000.0

    return {
        "n_networks_timed": len(ws_list),
        "zero_grid_extractors_us_per_network": {
            "PolyPaths17_zero_tanh": round(us_poly17, 2),
            "Circuit26_OriginJet5": round(us_c26, 2),
            "WC3_Full15d_M4": round(us_wc3_m4, 2),
            "WC4_M4_Unaliased_EmpKurt_unsorted": round(us_wc4_m4_kurt, 2),
            "WC4_M6_Unaliased_unsorted": round(us_wc4_m6_unaliased, 2),
            "WC4_M6_Unaliased_bit_sorted": round(us_wc4_m6_sorted, 2),
            "WC4_M8_Unaliased_unsorted": round(us_wc4_m8_unaliased, 2),
        },
        "direct_spatial_evaluation_us_per_network": spatial_eval_us,
        "direct_spatial_gl_projection_us_per_network": spatial_gl_proj_us,
        "reconstructed_32pt_eval_from_modes_us": round(us_eval_from_modes_32pt, 3),
        "cost_ratio_WC3_M4_vs_8pt_spatial": round(us_wc3_m4 / max(spatial_eval_us["K_8_forward_only"], 1e-6), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    part1 = run_part1_prospective_cohort_a()
    part2 = run_part2_parameter_ood_and_reconstruction()
    part3 = run_part3_wallclock_budget()

    report = {
        "experiment": "WEIGHT-CIRCUIT-5-PROSPECTIVE",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "part1_prospective_5seed_3000_subjects": part1,
        "part2_parameter_ood_and_functional_reconstruction": part2,
        "part3_computational_cost_budget": part3,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_sec": report["elapsed_sec"],
                "c26_5seed": part1["arm_summary"]["Circuit26_OriginJet5"]["intact_mean"],
                "wc3_15d_5seed": part1["arm_summary"]["WC3_Full15d_M4"]["intact_mean"],
                "pure5d_m4_5seed": part1["arm_summary"]["Frozen_PureSpec5d_M4"]["intact_mean"],
                "emp_kurt_m4_5seed": part1["arm_summary"]["Frozen_EmpiricalKurtosis15d_M4"]["intact_mean"],
                "unaliased_m6_5seed": part1["arm_summary"]["Frozen_Unaliased19d_M6"]["intact_mean"],
                "pure7d_m6_5seed": part1["arm_summary"]["Frozen_PureSpec7d_M6"]["intact_mean"],
                "grid8_5seed": part1["arm_summary"]["DirectSpatialGrid_8pt"]["intact_mean"],
                "grid32_5seed": part1["arm_summary"]["DirectSpatialGrid_32pt"]["intact_mean"],
                "x5_identity_exact": part2["exact_x5_legendre_identity_verification"][
                    "exact_polynomial_identity_verified"
                ],
                "wc3_us": part3["zero_grid_extractors_us_per_network"]["WC3_Full15d_M4"],
                "grid8_us": part3["direct_spatial_evaluation_us_per_network"]["K_8_forward_only"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
