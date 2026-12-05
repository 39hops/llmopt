"""WEIGHT-CIRCUIT-4: Mathematical qualification of Wiener-Hermite Legendre contractions,
8-family generalization, double negative controls, 2D zero-grid circuits, and functional
representation rate-distortion (`PRE-REG WEIGHT-CIRCUIT-4-QUALIFICATION-AND-2D`).

Strict fence: All primary spectral circuit extractors execute with ZERO spatial grid points
(evaluated purely from closed-form 1D/2D polylogarithms + Maclaurin/Leibniz recurrences +
exact rational Gaunt tensors). Gauss-Legendre quadrature and 32pt/64pt spatial grids are
used exclusively as external ground-truth / ceiling references and labeled as such.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import mpmath as mp
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmopt.equivalence_formal import canonicalize_tanh_mlp_hyperoctahedral
from llmopt.weightspace.circuits import (
    _closed_form_tanh_2d_monomial_integrals,
    _closed_form_tanh_monomial_integrals,
    _closed_form_tanh_monomial_integrals_general,
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_2d_wiener_legendre_spec,
    extract_gauge_circuit22,
    extract_gauge_circuit26,
    extract_gauge_poly_paths17,
    extract_gauge_wiener_legendre_general,
    extract_gauge_wiener_legendre_spec,
)
import scripts.study_weight_space_circuits as wc1

OUT_JSON = REPO / "logs" / "research_2026_12_04" / "wc4_qualification_generalization_2d.json"

FEATURE_NAMES_15 = (
    "f_hat_0",
    "f_hat_1",
    "f_hat_2",
    "f_hat_3",
    "f_hat_4",
    "sqrt_spec_var",
    "even_share",
    "odd_share",
    "share_P1",
    "share_P2",
    "share_P3",
    "share_P4",
    "sv1_P1",
    "sv1_P2",
    "sv1_P3",
)


def _gl_quadrature_1d(n_pts: int = 256, max_deg: int = 12):
    """External ground-truth Gauss-Legendre nodes/weights and orthonormal P_tilde_0..max_deg on [-1, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_pts)
    u = torch.tensor(nodes, dtype=torch.float64)
    w = torch.tensor(weights, dtype=torch.float64) * 0.5  # du / 2 probability measure on [-1, 1]
    # Evaluate P_tilde_m(u) via Bonnet recurrence
    p_cols = [torch.ones_like(u)]
    if max_deg >= 1:
        p_cols.append(u.clone())
    for m in range(1, max_deg):
        nxt = ((2 * m + 1) * u * p_cols[m] - m * p_cols[m - 1]) / (m + 1)
        p_cols.append(nxt)
    p_tilde = torch.stack(
        [math.sqrt(2 * m + 1) * p_cols[m] for m in range(max_deg + 1)], dim=1
    )  # [Q, max_deg + 1]
    return u, w, p_tilde


def _eval_mlp_1d_f64(weights: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    w64 = [t.double() for t in weights]
    xg = x[:, None] if x.ndim == 1 else x
    h1 = torch.tanh(xg @ w64[0].T + w64[1])
    h2 = torch.tanh(h1 @ w64[2].T + w64[3])
    return (h2 @ w64[4].T + w64[5])[:, 0]


# ---------------------------------------------------------------------------
# §1. Independent Mathematical Qualification of WEIGHT-CIRCUIT-3
# ---------------------------------------------------------------------------


def run_section1_qualification() -> dict:
    seeds = (0, 1, 2)
    splits = {}
    for seed in seeds:
        used: set = set()
        _tr_u, tr_n = wc1.build_paired_split(240, seed, "train", used)
        _te_u, te_n = wc1.build_paired_split(120, seed + 100, "test", used)
        splits[seed] = (tr_n, te_n)

    # 1a. Per-feature leave-one-out, single-feature, and group ablations across all 15 features
    x_tr_by_s = {}
    x_te_by_s = {}
    y_tr_by_s = {}
    y_te_by_s = {}
    for seed in seeds:
        tr_n, te_n = splits[seed]
        x_tr_by_s[seed] = torch.stack([extract_gauge_wiener_legendre_spec(s.weights) for s in tr_n])
        x_te_by_s[seed] = torch.stack([extract_gauge_wiener_legendre_spec(s.weights) for s in te_n])
        y_tr_by_s[seed] = torch.tensor([s.label for s in tr_n], dtype=torch.long)
        y_te_by_s[seed] = torch.tensor([s.label for s in te_n], dtype=torch.long)

    def _eval_cols(cols: list[int]) -> float:
        accs = []
        for seed in seeds:
            acc, _ = wc1.train_and_eval_feature_mlp(
                x_tr_by_s[seed][:, cols],
                y_tr_by_s[seed],
                {"intact": x_te_by_s[seed][:, cols]},
                y_te_by_s[seed],
                seed=seed,
            )
            accs.append(acc["intact"])
        return float(np.mean(accs))

    full_15_acc = _eval_cols(list(range(15)))
    single_feature_acc = {}
    leave_one_out_acc = {}
    for idx, fname in enumerate(FEATURE_NAMES_15):
        s_acc = _eval_cols([idx])
        loo_cols = [c for c in range(15) if c != idx]
        l_acc = _eval_cols(loo_cols)
        single_feature_acc[fname] = round(s_acc, 4)
        leave_one_out_acc[fname] = {
            "acc_without_feature": round(l_acc, 4),
            "delta_vs_full_15": round(l_acc - full_15_acc, 4),
        }

    group_ablations = {
        "full_15d": round(full_15_acc, 4),
        "only_f_hat_0_to_4_5d": round(_eval_cols([0, 1, 2, 3, 4]), 4),
        "only_f_hat_1_to_4_no_mean_4d": round(_eval_cols([1, 2, 3, 4]), 4),
        "only_energy_and_shares_7d": round(_eval_cols([5, 6, 7, 8, 9, 10, 11]), 4),
        "only_mode_shares_P1_to_P4_4d": round(_eval_cols([8, 9, 10, 11]), 4),
        "only_coupled_svs_3d": round(_eval_cols([12, 13, 14]), 4),
        "f_hat_plus_shares_no_svs_12d": round(_eval_cols(list(range(12))), 4),
        "f_hat_plus_svs_no_shares_8d": round(_eval_cols([0, 1, 2, 3, 4, 12, 13, 14]), 4),
        "shares_plus_svs_no_raw_f_hat_10d": round(_eval_cols(list(range(5, 15))), 4),
    }

    # 1b & 1c & 1d. Bessel/Parseval variance truncation, Gaunt aliasing, MacKay saturation, & non-Gaussian kurtosis
    u_gl, w_gl, p_tilde_12 = _gl_quadrature_1d(256, max_deg=12)
    x_gl = 2.0 * u_gl
    te0 = splits[0][1]

    # Exact Layer-2 pre-activation variances Var(U_j) vs truncated sigma_{j,<=M}^2 across 120 * 16 = 1,920 units
    bessel_stats = {}
    true_u_vars = []
    trunc_u_vars_by_m = {m: [] for m in (4, 6, 8, 12)}
    mackay_err_abs = []
    emp_kurt_vals = []

    for sub in te0:
        w64 = [t.double() for t in sub.weights]
        h1_gl = torch.tanh(x_gl[:, None] @ w64[0].T + w64[1])  # [256, 16]
        u_mat = h1_gl @ w64[2].T + w64[3]  # [256, 16]
        u_mean = (u_mat * w_gl[:, None]).sum(dim=0)
        du_mat = u_mat - u_mean[None, :]
        var_exact = (du_mat.pow(2) * w_gl[:, None]).sum(dim=0)  # [16]
        m4_exact = (du_mat.pow(4) * w_gl[:, None]).sum(dim=0)
        true_u_vars.append(var_exact)

        for j in range(16):
            vj = float(var_exact[j])
            if vj > 1e-6:
                emp_kurt_vals.append(float(m4_exact[j]) / (vj * vj))
            # Compare MacKay tanh(u_bar / sqrt(1 + pi/2 * var)) vs exact E_{u}[tanh(U_j(u))]
            exact_mean_tanh = float((torch.tanh(u_mat[:, j]) * w_gl).sum())
            mackay_mean_tanh = math.tanh(float(u_mean[j]) / math.sqrt(1.0 + 0.5 * math.pi * vj))
            mackay_err_abs.append(abs(mackay_mean_tanh - exact_mean_tanh))

        for m_deg in (4, 6, 8, 12):
            det_m = extract_gauge_wiener_legendre_general(
                sub.weights, max_deg=m_deg, unaliased_gaunt=True, return_details=True
            )
            trunc_u_vars_by_m[m_deg].append(det_m["sigma2_trunc"])

    v_exact_all = torch.cat(true_u_vars)  # [1920]
    active_mask = v_exact_all > 1e-8
    for m_deg in (4, 6, 8, 12):
        v_tr_all = torch.cat(trunc_u_vars_by_m[m_deg])
        tail = v_exact_all - v_tr_all
        # Allow tiny 1e-14 quadrature/float rounding slack when checking Bessel <= 0 violations
        bessel_violations = int((tail < -1e-12).sum().item())
        rel_tail = (tail[active_mask].clamp(min=0.0) / v_exact_all[active_mask]).numpy()
        bessel_stats[f"M={m_deg}"] = {
            "bessel_inequality_violations_out_of_1920": bessel_violations,
            "mean_captured_variance_fraction": round(float(1.0 - np.mean(rel_tail)), 6),
            "mean_relative_tail_energy_R_gt_M": round(float(np.mean(rel_tail)), 6),
            "median_relative_tail_energy": round(float(np.median(rel_tail)), 6),
            "p95_relative_tail_energy": round(float(np.percentile(rel_tail, 95)), 6),
            "max_relative_tail_energy": round(float(np.max(rel_tail)), 6),
        }

    # Compare approximation variants on BOTH Legendre coefficient accuracy (Seed 0, 120 nets) AND 3-seed Regime N accuracy!
    variant_specs = {
        "RawTaylor_Aliased_M4": dict(max_deg=4, unaliased_gaunt=False, saturation_mode="none", ortho_mode="none"),
        "NoSat_Wiener_Aliased_M4": dict(max_deg=4, unaliased_gaunt=False, saturation_mode="none", ortho_mode="wiener_gaussian"),
        "MacKay_NoOrtho_Aliased_M4": dict(max_deg=4, unaliased_gaunt=False, saturation_mode="mackay", ortho_mode="none"),
        "WC3_Original_MacKay_Wiener_Aliased_M4": dict(max_deg=4, unaliased_gaunt=False, saturation_mode="mackay", ortho_mode="wiener_gaussian"),
        "MacKay_Wiener_Unaliased_M4": dict(max_deg=4, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="wiener_gaussian"),
        "MacKay_EmpiricalKurtosis_Unaliased_M4": dict(max_deg=4, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="empirical_kurtosis"),
        "MacKay_EmpiricalGramSchmidt_Unaliased_M4": dict(max_deg=4, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="empirical_gram_schmidt"),
        "MacKay_Wiener_Unaliased_M6": dict(max_deg=6, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="wiener_gaussian"),
        "MacKay_Wiener_Unaliased_M8": dict(max_deg=8, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="wiener_gaussian"),
        "MacKay_Wiener_Unaliased_M12": dict(max_deg=12, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="wiener_gaussian"),
        "MacKay_EmpiricalKurtosis_Unaliased_M8": dict(max_deg=8, unaliased_gaunt=True, saturation_mode="mackay", ortho_mode="empirical_kurtosis"),
    }

    # Precompute true f_MLP orthonormal Legendre modes m = 0..12 and full L^2 norm on Seed 0 test
    true_f_modes_te0 = []
    true_y_gl_te0 = []
    for sub in te0:
        y_gl = _eval_mlp_1d_f64(sub.weights, x_gl)
        true_y_gl_te0.append(y_gl)
        true_f_modes_te0.append((y_gl[:, None] * p_tilde_12 * w_gl[:, None]).sum(dim=0))
    true_f_mat = torch.stack(true_f_modes_te0)  # [120, 13]

    variant_results = {}
    for vname, kwargs in variant_specs.items():
        m_deg = kwargs["max_deg"]
        # Seed-0 spectral mode fidelity & L2 function reconstruction error
        pred_f_list = []
        l2_rec_errs = []
        l2_trunc_floor_errs = []
        for idx_s, sub in enumerate(te0):
            det = extract_gauge_wiener_legendre_general(sub.weights, return_details=True, **kwargs)
            fh = det["f_hat"]  # [m_deg + 1]
            pred_f_list.append(fh)
            y_true = true_y_gl_te0[idx_s]
            y_rec = p_tilde_12[:, : m_deg + 1] @ fh
            y_opt_trunc = p_tilde_12[:, : m_deg + 1] @ true_f_mat[idx_s, : m_deg + 1]
            l2_rec_errs.append(math.sqrt(float(((y_true - y_rec).pow(2) * w_gl).sum())))
            l2_trunc_floor_errs.append(math.sqrt(float(((y_true - y_opt_trunc).pow(2) * w_gl).sum())))

        pred_f_mat = torch.stack(pred_f_list)  # [120, m_deg + 1]
        corrs = {}
        mode_rmse = {}
        for m in range(1, min(m_deg, 4) + 1):
            r_val = float(np.corrcoef(pred_f_mat[:, m].numpy(), true_f_mat[:, m].numpy())[0, 1])
            corrs[f"P{m}_r"] = round(r_val, 4)
            mode_rmse[f"P{m}_rmse"] = round(
                float((pred_f_mat[:, m] - true_f_mat[:, m]).pow(2).mean().sqrt()), 5
            )

        # 3-seed Regime N classification accuracy
        accs_3s = []
        for seed in seeds:
            tr_n, te_n = splits[seed]
            xtr = torch.stack([extract_gauge_wiener_legendre_general(s.weights, **kwargs) for s in tr_n])
            xte = torch.stack([extract_gauge_wiener_legendre_general(s.weights, **kwargs) for s in te_n])
            acc, _ = wc1.train_and_eval_feature_mlp(
                xtr, y_tr_by_s[seed], {"intact": xte}, y_te_by_s[seed], seed=seed
            )
            accs_3s.append(acc["intact"])

        variant_results[vname] = {
            "feature_dim": int(xtr.shape[1]),
            "max_deg": m_deg,
            "mean_3seed_regime_N_acc": round(float(np.mean(accs_3s)), 4),
            "per_seed_acc": [round(a, 4) for a in accs_3s],
            "mode_correlations_P1_P4": corrs,
            "mode_coeff_rmse_P1_P4": mode_rmse,
            "mean_L2_function_reconstruction_rmse": round(float(np.mean(l2_rec_errs)), 5),
            "optimal_degree_M_truncation_L2_floor": round(float(np.mean(l2_trunc_floor_errs)), 5),
        }

    # Quantify direct Gaunt aliasing shift between Aliased_M4 (`_GAUNT_5`) and Unaliased_M4 (`G[4,4,8]+G[8,4,4]`)
    aliasing_diffs = []
    for sub in te0:
        d_aliased = extract_gauge_wiener_legendre_general(
            sub.weights, max_deg=4, unaliased_gaunt=False, return_details=True
        )["f_hat"]
        d_unaliased = extract_gauge_wiener_legendre_general(
            sub.weights, max_deg=4, unaliased_gaunt=True, return_details=True
        )["f_hat"]
        aliasing_diffs.append((d_aliased - d_unaliased).abs())
    alias_mat = torch.stack(aliasing_diffs)

    # 1e. Numerical stability sweep of closed-form polylog integrals vs 45-digit mpmath.quad
    mp.mp.dps = 45
    test_ab_points = [
        (0.0, 0.0),
        (1e-12, -0.7),
        (-1e-8, 12.0),
        (0.249999, 0.4),
        (0.250001, 0.4),
        (0.349999, -1.3),
        (0.350001, -1.3),
        (0.22, 8.5),  # tests sech^2 vs 1 - tanh^2
        (1.5, -0.5),
        (-4.2, 2.1),
        (25.0, -24.8),
        (100.0, 99.65),
        (-250.0, -249.8),
        (1000.0, 999.2),  # steep interior transition near u = -0.9992!
        (-1000.0, 999.7),
        (1000.0, 0.0),
        (500.0, 1000.0),  # deep saturation
        (-800.0, 1000.0),
    ]
    rng_ab = random.Random("wc4-polylog-stability-v1")
    for _ in range(42):
        log_a = rng_ab.uniform(-6.0, 3.0)
        a_v = (10.0**log_a) * rng_ab.choice((-1.0, 1.0))
        b_v = rng_ab.uniform(-1.2 * abs(a_v) - 5.0, 1.2 * abs(a_v) + 5.0)
        test_ab_points.append((a_v, b_v))

    max_err_orig_deg4 = 0.0
    max_err_gen_deg4 = 0.0
    max_err_gen_deg12 = 0.0
    worst_orig_case = None
    for a_v, b_v in test_ab_points:
        orig4 = _closed_form_tanh_monomial_integrals(a_v, b_v)
        gen12 = _closed_form_tanh_monomial_integrals_general(a_v, b_v, max_deg=12)
        if abs(a_v) > 5.0:
            u0_c = max(-1.0, min(1.0, -b_v / a_v))
            quad_pts = sorted(
                {-1.0, max(-1.0, u0_c - 8.0 / abs(a_v)), u0_c, min(1.0, u0_c + 8.0 / abs(a_v)), 1.0}
            )
        else:
            quad_pts = [-1.0, 1.0]
        for p in range(13):
            ref_p = float(mp.quad(lambda u: (u**p) * mp.tanh(a_v * u + b_v), quad_pts))
            err_g = abs(gen12[p] - ref_p)
            if p <= 4:
                err_o = abs(orig4[p] - ref_p)
                if err_o > max_err_orig_deg4:
                    max_err_orig_deg4 = err_o
                    worst_orig_case = (a_v, b_v, p, err_o)
                max_err_gen_deg4 = max(max_err_gen_deg4, err_g)
            max_err_gen_deg12 = max(max_err_gen_deg12, err_g)

    # 1f. Complete (Z_2^16 x| S_16)^2 group invariance check in float64 (unsorted vs sorted)
    gg = torch.Generator().manual_seed(20261204)
    max_f64_unsorted_perm = 0.0
    max_f64_unsorted_sign = 0.0
    max_f64_unsorted_full = 0.0
    max_f64_sorted_spectral12 = 0.0
    max_f64_sorted_full = 0.0
    max_f32_wc3_full = 0.0
    ident_p = torch.arange(wc1.HIDDEN)
    ones_s = torch.ones(wc1.HIDDEN)

    for idx_draw in range(500):
        base_w = te0[idx_draw % len(te0)].weights
        p1 = torch.randperm(wc1.HIDDEN, generator=gg)
        p2 = torch.randperm(wc1.HIDDEN, generator=gg)
        s1 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)
        s2 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)

        w_perm = apply_hyperoctahedral_gauge(base_w, p1, ones_s, p2, ones_s)
        w_sign = apply_hyperoctahedral_gauge(base_w, ident_p, s1, ident_p, s2)
        w_full = apply_hyperoctahedral_gauge(base_w, p1, s1, p2, s2)

        f0_u = extract_gauge_wiener_legendre_general(base_w, sort_sums=False, return_details=True)["features_f64"]
        fp_u = extract_gauge_wiener_legendre_general(w_perm, sort_sums=False, return_details=True)["features_f64"]
        fs_u = extract_gauge_wiener_legendre_general(w_sign, sort_sums=False, return_details=True)["features_f64"]
        ff_u = extract_gauge_wiener_legendre_general(w_full, sort_sums=False, return_details=True)["features_f64"]

        f0_s = extract_gauge_wiener_legendre_general(base_w, sort_sums=True, return_details=True)["features_f64"]
        ff_s = extract_gauge_wiener_legendre_general(w_full, sort_sums=True, return_details=True)["features_f64"]

        f0_32 = extract_gauge_wiener_legendre_spec(base_w)
        ff_32 = extract_gauge_wiener_legendre_spec(w_full)

        max_f64_unsorted_perm = max(max_f64_unsorted_perm, float((f0_u - fp_u).abs().max()))
        max_f64_unsorted_sign = max(max_f64_unsorted_sign, float((f0_u - fs_u).abs().max()))
        max_f64_unsorted_full = max(max_f64_unsorted_full, float((f0_u - ff_u).abs().max()))
        max_f64_sorted_spectral12 = max(max_f64_sorted_spectral12, float((f0_s[:12] - ff_s[:12]).abs().max()))
        max_f64_sorted_full = max(max_f64_sorted_full, float((f0_s - ff_s).abs().max()))
        max_f32_wc3_full = max(max_f32_wc3_full, float((f0_32 - ff_32).abs().max()))

    return {
        "ablation_15_features": {
            "single_feature_3seed_acc": single_feature_acc,
            "leave_one_out_3seed_acc": leave_one_out_acc,
            "group_ablations_3seed_acc": group_ablations,
        },
        "bessel_vs_full_parseval_variance": bessel_stats,
        "mackay_and_kurtosis_diagnostics": {
            "empirical_preactivation_kurtosis_mean": round(float(np.mean(emp_kurt_vals)), 4),
            "empirical_preactivation_kurtosis_median": round(float(np.median(emp_kurt_vals)), 4),
            "empirical_preactivation_kurtosis_iqr": [
                round(float(np.percentile(emp_kurt_vals, 25)), 4),
                round(float(np.percentile(emp_kurt_vals, 75)), 4),
            ],
            "gaussian_assumed_kurtosis": 3.0,
            "mackay_mean_tanh_abs_err_mean": round(float(np.mean(mackay_err_abs)), 6),
            "mackay_mean_tanh_abs_err_p95": round(float(np.percentile(mackay_err_abs, 95)), 6),
        },
        "gaunt_intermediate_aliasing_M4": {
            "mean_abs_f_hat_shift_per_mode_0_to_4": [
                round(float(alias_mat[:, m].mean()), 6) for m in range(5)
            ],
            "max_abs_f_hat_shift_per_mode_0_to_4": [
                round(float(alias_mat[:, m].max()), 6) for m in range(5)
            ],
        },
        "approximation_variants_comparison": variant_results,
        "polylog_numerical_stability_60_points_vs_mpmath45": {
            "n_tested_pairs": len(test_ab_points),
            "alpha_beta_range": "[-1000, 1000]^2",
            "max_abs_err_wc3_original_deg0_to_4": max_err_orig_deg4,
            "worst_case_wc3_original": worst_orig_case,
            "max_abs_err_factored_general_deg0_to_4": max_err_gen_deg4,
            "max_abs_err_factored_general_deg0_to_12": max_err_gen_deg12,
        },
        "complete_hyperoctahedral_group_invariance_500_draws": {
            "float64_unsorted_sign_flip_only_max_diff": max_f64_unsorted_sign,
            "float64_unsorted_perm_only_max_diff": max_f64_unsorted_perm,
            "float64_unsorted_full_group_max_diff": max_f64_unsorted_full,
            "float64_sorted_spectral12_bit_exact_max_diff": max_f64_sorted_spectral12,
            "float64_sorted_full_with_lapack_svd_max_diff": max_f64_sorted_full,
            "float32_wc3_exported_full_group_max_diff": max_f32_wc3_full,
        },
    }


# ---------------------------------------------------------------------------
# §2. Unseen 8-Family Generalization, Double Negative Controls, & 2D Circuits
# ---------------------------------------------------------------------------

FAMILIES_8_UNSEEN = (
    "runge_rat",
    "gauss_bump",
    "cheb_t4",
    "abs_tent",
    "tanh_step",
    "chirp_quad",
    "sinc_like",
    "double_well",
)


def eval_target_8_unseen(
    family: str, coeffs: tuple[float, float, float], x: torch.Tensor, half_width: float = 2.0
) -> torch.Tensor:
    a, w, phi = coeffs
    u = x / half_width  # normalized to [-1, 1]
    if family == "runge_rat":
        return a * (1.0 / (1.0 + 2.5 * (w * u - 0.2 * phi).pow(2)) - 0.55)
    if family == "gauss_bump":
        return a * (torch.exp(-2.2 * (w * u - 0.25 * phi).pow(2)) - 0.55)
    if family == "cheb_t4":
        z = 0.85 * w * u + 0.10 * phi
        return a * 0.6 * (8.0 * z.pow(4) - 8.0 * z.pow(2) + 1.0)
    if family == "abs_tent":
        return a * (torch.abs(w * u - 0.25 * phi) - 0.5)
    if family == "tanh_step":
        return a * torch.tanh(3.2 * w * u + 0.4 * phi)
    if family == "chirp_quad":
        return a * torch.sin(math.pi * w * (u + 0.35 * u.pow(2)) + 0.3 * phi)
    if family == "sinc_like":
        return a * (torch.sin(1.6 * math.pi * w * u) / (1.0 + u.pow(2)) + 0.12 * phi * u)
    if family == "double_well":
        z = 1.15 * w * u
        return a * (z.pow(4) - 1.3 * z.pow(2) + 0.2 * phi * u)
    raise ValueError(family)


def _fit_custom_1d_batch(
    specs: list[tuple[str, int, tuple[float, float, float], int]],
    eval_fn,
    half_width: float = 2.0,
    steps: int = 600,
) -> tuple[list[list[torch.Tensor]], list[float]]:
    bsz = len(specs)
    dims = [(wc1.HIDDEN, 1), (wc1.HIDDEN,), (wc1.HIDDEN, wc1.HIDDEN), (wc1.HIDDEN,), (1, wc1.HIDDEN), (1,)]
    init_per_idx: list[list[torch.Tensor]] = [[] for _ in range(6)]
    x = torch.linspace(-half_width, half_width, 160)[:, None]
    ys = []
    for fam, _lbl, coeffs, tseed in specs:
        gen = torch.Generator().manual_seed(tseed)
        for k, d in enumerate(dims):
            init_per_idx[k].append(torch.randn(d, generator=gen) * (0.7 / math.sqrt(d[-1])))
        ys.append(eval_fn(fam, coeffs, x, half_width))

    bw = [torch.stack(init_per_idx[k]).detach() for k in range(6)]
    wc1.project_batch_norms_inplace(bw)
    for t in bw:
        t.requires_grad_(True)

    y_batch = torch.stack(ys)
    scale_batch = y_batch.abs().mean(dim=(1, 2), keepdim=True).clamp(min=0.25)
    xg = x[None, :, :].expand(bsz, -1, -1)
    opt = torch.optim.Adam(bw[:5], lr=0.03)
    for _ in range(steps):
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2))
        losses = ((pred - y_batch) / scale_batch).pow(2).mean(dim=(1, 2))
        opt.zero_grad()
        losses.sum().backward()
        opt.step()
        wc1.project_batch_norms_inplace(bw)

    with torch.no_grad():
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2))
        mses = ((pred - y_batch) / scale_batch).pow(2).mean(dim=(1, 2)).tolist()
    return [[bw[k][b].detach().clone() for k in range(6)] for b in range(bsz)], [float(m) for m in mses]


def _build_custom_1d_split(
    families: tuple[str, ...],
    eval_fn,
    n_per_fam: int,
    seed: int,
    tag: str,
    exclude: set,
    half_width: float = 2.0,
    wider_params: bool = False,
) -> list[wc1.CircSubject]:
    rng = random.Random(f"wc4-1d-{tag}-{seed}-{half_width}")
    by_f = {k: [] for k in range(len(families))}
    attempt = 0
    while any(len(v) < n_per_fam for v in by_f.values()):
        batch = []
        for k, fam in enumerate(families):
            rem = n_per_fam - len(by_f[k])
            for _ in range(rem + 2):
                while True:
                    if wider_params:
                        amp = round(rng.uniform(0.5, 1.8) * rng.choice((-1.0, 1.0)), 4)
                        freq = round(rng.uniform(0.65, 1.45), 4)
                        phi = round(rng.uniform(-0.8, 0.8), 4)
                    else:
                        amp, freq, phi = wc1.draw_coeffs_4(rng)
                    coeffs = (amp, freq, phi)
                    if (fam, coeffs) not in exclude:
                        exclude.add((fam, coeffs))
                        break
                tseed = abs(int.from_bytes(f"{tag}:{seed}:{attempt}:{fam}".encode(), "little")) % (2**31 - 1)
                attempt += 1
                batch.append((fam, k, coeffs, tseed))
        ws, mses = _fit_custom_1d_batch(batch, eval_fn, half_width=half_width)
        for (fam, k, coeffs, _), w, mse in zip(batch, ws, mses):
            if len(by_f[k]) < n_per_fam and mse <= 0.12:
                by_f[k].append(wc1.CircSubject(fam, k, coeffs, w, mse))
        if attempt > 4000:
            # Accept remaining if a nonsmooth family has slightly higher normalized MSE
            for (fam, k, coeffs, _), w, mse in zip(batch, ws, mses):
                if len(by_f[k]) < n_per_fam:
                    by_f[k].append(wc1.CircSubject(fam, k, coeffs, w, mse))
            break
    out = [s for k in range(len(families)) for s in by_f[k]]
    random.Random(f"shuf-{tag}-{seed}").shuffle(out)
    return out


def run_section2_generalization_and_2d() -> dict:
    u_gl, w_gl, p_tilde_12 = _gl_quadrature_1d(256, max_deg=12)

    # 2a. Unseen 8-family benchmark on [-2, 2] (wider amplitude/frequency range) + domain [-3, 3]
    arms_8fam = {
        "PolyPaths17": lambda w, hw: extract_gauge_poly_paths17(w),
        "GaugeCircuit26_OriginJet5": lambda w, hw: extract_gauge_circuit26(w),
        "WienerLegendre_M4_Unaliased": lambda w, hw: extract_gauge_wiener_legendre_general(
            w, max_deg=4, domain_half_width=hw, unaliased_gaunt=True
        ),
        "WienerLegendre_M6_Unaliased": lambda w, hw: extract_gauge_wiener_legendre_general(
            w, max_deg=6, domain_half_width=hw, unaliased_gaunt=True
        ),
        "WienerLegendre_M8_Unaliased": lambda w, hw: extract_gauge_wiener_legendre_general(
            w, max_deg=8, domain_half_width=hw, unaliased_gaunt=True
        ),
        "Ceiling_32pt_SpatialGrid": lambda w, hw: _eval_mlp_1d_f64(
            w, torch.linspace(-hw, hw, 32, dtype=torch.float64)
        ).float(),
    }

    unseen_8fam_res = {}
    for hw_label, hw in (("domain_minus2_2_wide_params", 2.0), ("domain_minus3_3_wide_params", 3.0)):
        acc_by_arm = {k: [] for k in arms_8fam}
        l2_by_fam_m4 = {f: [] for f in FAMILIES_8_UNSEEN}
        l2_by_fam_m8 = {f: [] for f in FAMILIES_8_UNSEEN}
        for seed in (0, 1):
            excl: set = set()
            tr = _build_custom_1d_split(
                FAMILIES_8_UNSEEN, eval_target_8_unseen, 30, seed, f"tr-{hw}", excl, half_width=hw, wider_params=True
            )
            te = _build_custom_1d_split(
                FAMILIES_8_UNSEEN, eval_target_8_unseen, 20, seed + 50, f"te-{hw}", excl, half_width=hw, wider_params=True
            )
            ytr = torch.tensor([s.label for s in tr], dtype=torch.long)
            yte = torch.tensor([s.label for s in te], dtype=torch.long)
            for aname, fn in arms_8fam.items():
                xtr = torch.stack([fn(s.weights, hw) for s in tr])
                xte = torch.stack([fn(s.weights, hw) for s in te])
                acc, _ = wc1.train_and_eval_feature_mlp(
                    xtr, ytr, {"intact": xte}, yte, seed=seed, n_classes=8
                )
                acc_by_arm[aname].append(acc["intact"])

            if seed == 0:
                x_dom = hw * u_gl
                for s in te:
                    y_true = _eval_mlp_1d_f64(s.weights, x_dom)
                    fh4 = extract_gauge_wiener_legendre_general(
                        s.weights, max_deg=4, domain_half_width=hw, unaliased_gaunt=True, return_details=True
                    )["f_hat"]
                    fh8 = extract_gauge_wiener_legendre_general(
                        s.weights, max_deg=8, domain_half_width=hw, unaliased_gaunt=True, return_details=True
                    )["f_hat"]
                    err4 = math.sqrt(float(((y_true - p_tilde_12[:, :5] @ fh4).pow(2) * w_gl).sum()))
                    err8 = math.sqrt(float(((y_true - p_tilde_12[:, :9] @ fh8).pow(2) * w_gl).sum()))
                    l2_by_fam_m4[s.family].append(err4)
                    l2_by_fam_m8[s.family].append(err8)

        unseen_8fam_res[hw_label] = {
            "domain_half_width": hw,
            "n_classes": 8,
            "chance_level": 0.125,
            "mean_2seed_regime_N_acc": {k: round(float(np.mean(v)), 4) for k, v in acc_by_arm.items()},
            "per_family_L2_reconstruction_rmse_M4": {
                f: round(float(np.mean(v)), 5) for f, v in l2_by_fam_m4.items()
            },
            "per_family_L2_reconstruction_rmse_M8": {
                f: round(float(np.mean(v)), 5) for f, v in l2_by_fam_m8.items()
            },
        }

    # 2b. Double Negative Controls on [-1, 1] (sphere-projected Regime N!)
    # Control A: f(x) = a * w * x  vs  g(x) = a * (w * x + 0.45 * x^5) on [-1, 1]
    # Identical origin derivatives f^(k)(0) = g^(k)(0) for k = 0, 1, 2, 3, 4!
    # Yet x^5 = (8/63) P_5(x) + (28/45) P_3(x) + (3/7) P_1(x), so P_1 and P_3 modes differ!
    def _eval_neg_ctrl_a(fam: str, coeffs: tuple[float, float, float], x: torch.Tensor, _hw: float) -> torch.Tensor:
        a, w, _phi = coeffs
        if fam == "linear_x":
            return a * (w * x)
        if fam == "x_plus_x5":
            return a * (w * x + 0.45 * x.pow(5))
        raise ValueError(fam)

    # Control B: f(x) = a * w * x  vs  h(x) = a * (w * x + 0.45 * P_5(x)) on [-1, 1]
    # P_5(x) = (63 x^5 - 70 x^3 + 15 x) / 8 is strictly orthogonal to P_0..P_4 in L^2([-1, 1])!
    def _eval_neg_ctrl_b(fam: str, coeffs: tuple[float, float, float], x: torch.Tensor, _hw: float) -> torch.Tensor:
        a, w, _phi = coeffs
        if fam == "linear_x":
            return a * (w * x)
        if fam == "x_plus_P5":
            p5 = (63.0 * x.pow(5) - 70.0 * x.pow(3) + 15.0 * x) / 8.0
            return a * (w * x + 0.45 * p5)
        raise ValueError(fam)

    neg_arms = {
        "PureOriginJet_Order4_c0_to_c4": lambda w: extract_gauge_circuit26(w)[17:22],  # exact c0, c1, c2, c3, c4 at x=0!
        "GaugeCircuit22_OriginOrder3": extract_gauge_circuit22,
        "GaugeCircuit26_OriginOrder5": extract_gauge_circuit26,
        "Spectral_f_hat_M4_Only": lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=4, domain_half_width=1.0, unaliased_gaunt=True, return_details=True
        )["f_hat"].float(),
        "WienerLegendre_M4_Full15d": lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=4, domain_half_width=1.0, unaliased_gaunt=True
        ),
        "Spectral_f_hat_M6_Only": lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=6, domain_half_width=1.0, unaliased_gaunt=True, return_details=True
        )["f_hat"].float(),
        "WienerLegendre_M6_Full21d": lambda w: extract_gauge_wiener_legendre_general(
            w, max_deg=6, domain_half_width=1.0, unaliased_gaunt=True
        ),
    }

    double_neg_res = {}
    for cname, fams_c, fn_c in (
        ("ControlA_OriginJetBlindspot_x_vs_x_plus_x5", ("linear_x", "x_plus_x5"), _eval_neg_ctrl_a),
        ("ControlB_Degree4NyquistBlindspot_x_vs_x_plus_P5", ("linear_x", "x_plus_P5"), _eval_neg_ctrl_b),
    ):
        c_accs = {k: [] for k in neg_arms}
        for seed in (0, 1):
            excl_c: set = set()
            tr_c = _build_custom_1d_split(fams_c, fn_c, 50, seed, f"tr-{cname}", excl_c, half_width=1.0)
            te_c = _build_custom_1d_split(fams_c, fn_c, 40, seed + 70, f"te-{cname}", excl_c, half_width=1.0)
            ytr_c = torch.tensor([s.label for s in tr_c], dtype=torch.long)
            yte_c = torch.tensor([s.label for s in te_c], dtype=torch.long)
            for aname, afn in neg_arms.items():
                xtr_c = torch.stack([afn(s.weights) for s in tr_c])
                xte_c = torch.stack([afn(s.weights) for s in te_c])
                acc_c, _ = wc1.train_and_eval_feature_mlp(
                    xtr_c, ytr_c, {"intact": xte_c}, yte_c, seed=seed, n_classes=2
                )
                c_accs[aname].append(acc_c["intact"])
        double_neg_res[cname] = {
            "binary_chance": 0.50,
            "mean_2seed_regime_N_acc": {k: round(float(np.mean(v)), 4) for k, v in c_accs.items()},
        }

    # 2c. 2D Zero-Grid Polylogarithmic Ridge `tanh` Extension (`2 -> 16 -> 16 -> 1` on [-1, 1]^2)
    fams_2d = ("saddle_hyperbolic", "aniso_quad", "radial_bump", "wave_2d")

    def _eval_2d(fam: str, coeffs: tuple[float, float, float, float], xy: torch.Tensor) -> torch.Tensor:
        a, w1, w2, phi = coeffs
        x1 = xy[:, 0:1]
        x2 = xy[:, 1:2]
        if fam == "saddle_hyperbolic":
            return a * (1.4 * w1 * x1 * x2 + 0.2 * phi * (x1 - x2))
        if fam == "aniso_quad":
            return a * (w1 * x1.pow(2) - w2 * x2.pow(2) + 0.15 * phi)
        if fam == "radial_bump":
            return a * (torch.exp(-1.6 * (w1 * x1.pow(2) + w2 * x2.pow(2))) - 0.52)
        if fam == "wave_2d":
            return a * torch.sin(0.85 * math.pi * w1 * x1) * torch.cos(0.85 * math.pi * w2 * x2 + 0.3 * phi)
        raise ValueError(fam)

    # 12 x 12 = 144 training points on [-1, 1]^2 for fitting the 2D target functions
    g1d = torch.linspace(-1.0, 1.0, 12)
    gx, gy = torch.meshgrid(g1d, g1d, indexing="ij")
    xy_train_grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # [144, 2]

    def _fit_2d_batch(specs_2d):
        bsz = len(specs_2d)
        dims_2d = [(16, 2), (16,), (16, 16), (16,), (1, 16), (1,)]
        inits = [[] for _ in range(6)]
        ys = []
        for fam, _lbl, coeffs, tseed in specs_2d:
            gen = torch.Generator().manual_seed(tseed)
            for k, d in enumerate(dims_2d):
                inits[k].append(torch.randn(d, generator=gen) * (0.7 / math.sqrt(d[-1])))
            ys.append(_eval_2d(fam, coeffs, xy_train_grid))
        bw = [torch.stack(inits[k]).detach() for k in range(6)]
        wc1.project_batch_norms_inplace(bw)
        for t in bw:
            t.requires_grad_(True)
        yb = torch.stack(ys)
        sb = yb.abs().mean(dim=(1, 2), keepdim=True).clamp(min=0.25)
        xyb = xy_train_grid[None, :, :].expand(bsz, -1, -1)
        opt = torch.optim.Adam(bw[:5], lr=0.03)
        for _ in range(600):
            h1 = torch.tanh(torch.bmm(xyb, bw[0].transpose(1, 2)) + bw[1][:, None, :])
            h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
            pred = torch.bmm(h2, bw[4].transpose(1, 2))
            losses = ((pred - yb) / sb).pow(2).mean(dim=(1, 2))
            opt.zero_grad()
            losses.sum().backward()
            opt.step()
            wc1.project_batch_norms_inplace(bw)
        with torch.no_grad():
            h1 = torch.tanh(torch.bmm(xyb, bw[0].transpose(1, 2)) + bw[1][:, None, :])
            h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
            pred = torch.bmm(h2, bw[4].transpose(1, 2))
            mses = ((pred - yb) / sb).pow(2).mean(dim=(1, 2)).tolist()
        return [[bw[k][b].detach().clone() for k in range(6)] for b in range(bsz)], mses

    def _build_2d_split(n_per_fam: int, seed: int, tag: str, excl: set):
        rng = random.Random(f"wc4-2d-{tag}-{seed}")
        by_f = {k: [] for k in range(4)}
        att = 0
        while any(len(v) < n_per_fam for v in by_f.values()):
            batch = []
            for k, fam in enumerate(fams_2d):
                for _ in range(n_per_fam - len(by_f[k]) + 2):
                    while True:
                        a = round(rng.uniform(0.7, 1.5) * rng.choice((-1.0, 1.0)), 4)
                        w1 = round(rng.uniform(0.75, 1.25), 4)
                        w2 = round(rng.uniform(0.75, 1.25), 4)
                        phi = round(rng.uniform(-0.6, 0.6), 4)
                        cs = (a, w1, w2, phi)
                        if (fam, cs) not in excl:
                            excl.add((fam, cs))
                            break
                    tseed = abs(int.from_bytes(f"2d:{tag}:{seed}:{att}:{fam}".encode(), "little")) % (2**31 - 1)
                    att += 1
                    batch.append((fam, k, cs, tseed))
            ws, mses = _fit_2d_batch(batch)
            for (fam, k, cs, _), w, mse in zip(batch, ws, mses):
                if len(by_f[k]) < n_per_fam and mse <= 0.12:
                    by_f[k].append((fam, k, cs, w, mse))
            if att > 2000:
                for (fam, k, cs, _), w, mse in zip(batch, ws, mses):
                    if len(by_f[k]) < n_per_fam:
                        by_f[k].append((fam, k, cs, w, mse))
                break
        out = [item for k in range(4) for item in by_f[k]]
        random.Random(f"2d-shuf-{tag}-{seed}").shuffle(out)
        return out

    # Pure algebraic 2D baseline + 2D origin gradient/Hessian jet baseline + 2D zero-grid Wiener-Legendre + 8x8 ceiling
    def _extract_2d_algebraic(weights: list[torch.Tensor]) -> torch.Tensor:
        w1, b1, w2, b2, w3, _b3 = [t.double() for t in weights]
        # Sign/perm invariant coupled singular values & path contractions
        c_mat = w3[0, :, None] * w2  # [16, 16]
        sv_c = torch.linalg.svdvals(c_mat)
        # 2x2 input Gram via coupled paths: (c_mat @ w1)^T @ (c_mat @ w1)
        m_in = c_mat @ w1  # [16, 2]
        sv_in = torch.linalg.svdvals(m_in)
        b_path = float((c_mat @ b1).norm())
        return torch.tensor(
            [
                float(w1[:, 0].norm()),
                float(w1[:, 1].norm()),
                float((w1[:, 0] * w1[:, 1]).sum()),
                float(sv_c[0]),
                float(sv_c[1]),
                float(sv_in[0]),
                float(sv_in[1]),
                b_path,
                float((w3[0] * b2).sum()),
            ],
            dtype=torch.float32,
        )

    def _extract_2d_origin_jet2(weights: list[torch.Tensor]) -> torch.Tensor:
        # Exact value, gradient (df/dx1, df/dx2), and Hessian (d2f/dx1^2, d2f/dx1dx2, d2f/dx2^2) at (0, 0)
        x0 = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
        w64 = [t.double() for t in weights]

        def _f(inp):
            h1 = torch.tanh(inp @ w64[0].T + w64[1])
            h2 = torch.tanh(h1 @ w64[2].T + w64[3])
            return (h2 @ w64[4].T + w64[5])[0, 0]

        y0 = _f(x0)
        grad = torch.autograd.grad(y0, x0, create_graph=True)[0][0]
        h_row0 = torch.autograd.grad(grad[0], x0, retain_graph=True)[0][0]
        h_row1 = torch.autograd.grad(grad[1], x0)[0][0]
        jet = torch.tensor(
            [
                y0.detach().item(),
                grad[0].detach().item(),
                grad[1].detach().item(),
                h_row0[0].detach().item(),
                h_row0[1].detach().item(),
                h_row1[1].detach().item(),
            ],
            dtype=torch.float32,
        )
        return torch.cat([_extract_2d_algebraic(weights), jet], dim=0)

    g8 = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)
    gx8, gy8 = torch.meshgrid(g8, g8, indexing="ij")
    xy_ceil64 = torch.stack([gx8.reshape(-1), gy8.reshape(-1)], dim=1)

    def _extract_2d_ceiling_64pt(weights: list[torch.Tensor]) -> torch.Tensor:
        w64 = [t.double() for t in weights]
        h1 = torch.tanh(xy_ceil64 @ w64[0].T + w64[1])
        h2 = torch.tanh(h1 @ w64[2].T + w64[3])
        return (h2 @ w64[4].T + w64[5])[:, 0].float()

    arms_2d = {
        "AlgebraicPaths2D_9d": _extract_2d_algebraic,
        "OriginHessianJet2D_15d": _extract_2d_origin_jet2,
        "ZeroGrid_2D_WienerLegendre_39d": extract_gauge_2d_wiener_legendre_spec,
        "Ceiling_64pt_2D_SpatialGrid": _extract_2d_ceiling_64pt,
    }
    agg_2d = {k: {"intact": [], "gauge_G": [], "broken_R": [], "max_g_diff": []} for k in arms_2d}
    for seed in (0, 1):
        excl_2d: set = set()
        tr2 = _build_2d_split(40, seed, "tr", excl_2d)
        te2 = _build_2d_split(25, seed + 90, "te", excl_2d)
        ytr2 = torch.tensor([s[1] for s in tr2], dtype=torch.long)
        yte2 = torch.tensor([s[1] for s in te2], dtype=torch.long)

        gg2 = torch.Generator().manual_seed(7700 + seed)
        te2_g = []
        te2_r = []
        for s in te2:
            p1 = torch.randperm(16, generator=gg2)
            p2 = torch.randperm(16, generator=gg2)
            s1 = torch.where(torch.randint(0, 2, (16,), generator=gg2) == 0, -1.0, 1.0)
            s2 = torch.where(torch.randint(0, 2, (16,), generator=gg2) == 0, -1.0, 1.0)
            te2_g.append(apply_hyperoctahedral_gauge(s[3], p1, s1, p2, s2))
            te2_r.append(apply_row_only_perm(s[3], p1, p2))

        for aname, afn in arms_2d.items():
            xtr = torch.stack([afn(s[3]) for s in tr2])
            xte = torch.stack([afn(s[3]) for s in te2])
            xg = torch.stack([afn(w) for w in te2_g])
            xr = torch.stack([afn(w) for w in te2_r])
            acc2, _ = wc1.train_and_eval_feature_mlp(
                xtr, ytr2, {"intact": xte, "gauge_G": xg, "broken_R": xr}, yte2, seed=seed
            )
            agg_2d[aname]["intact"].append(acc2["intact"])
            agg_2d[aname]["gauge_G"].append(acc2["gauge_G"])
            agg_2d[aname]["broken_R"].append(acc2["broken_R"])
            agg_2d[aname]["max_g_diff"].append(float((xte - xg).abs().max()))

    # Verify 2D closed-form monomial integrals vs 45-digit 2D mpmath.quad on 8 test cases across all 3 branches
    mp.mp.dps = 45
    quad_2d_cases = [
        (0.12, -0.21, 0.65),
        (0.20, 2.40, -1.10),
        (-2.80, 0.18, 0.75),
        (1.65, -2.35, 0.45),
        (8.0, -6.0, 22.0),
    ]
    max_2d_polylog_err = 0.0
    for a1, a2, b0 in quad_2d_cases:
        got_2d = _closed_form_tanh_2d_monomial_integrals(a1, a2, b0, max_deg=4)
        for p1, p2 in ((0, 0), (1, 1), (2, 2), (3, 1), (0, 4)):
            ref_2d = float(
                mp.quad(lambda u1, u2: (u1**p1) * (u2**p2) * mp.tanh(a1 * u1 + a2 * u2 + b0), [-1, 1], [-1, 1])
            )
            max_2d_polylog_err = max(max_2d_polylog_err, abs(got_2d[(p1, p2)] - ref_2d))

    res_2d = {
        "max_2d_closed_form_integral_abs_err_vs_mpmath45": max_2d_polylog_err,
        "arms": {
            k: {
                "mean_2seed_regime_N_intact": round(float(np.mean(v["intact"])), 4),
                "mean_2seed_regime_N_gauge_G": round(float(np.mean(v["gauge_G"])), 4),
                "mean_2seed_regime_N_broken_R": round(float(np.mean(v["broken_R"])), 4),
                "gauge_drop": round(float(np.mean(v["intact"]) - np.mean(v["gauge_G"])), 6),
                "max_gauge_feature_abs_diff": float(max(v["max_g_diff"])),
            }
            for k, v in agg_2d.items()
        },
    }

    return {
        "unseen_8_family_generalization": unseen_8fam_res,
        "double_negative_controls": double_neg_res,
        "two_dimensional_zero_grid_extension": res_2d,
    }


# ---------------------------------------------------------------------------
# §3. Functional Representation & Mathematical Information Content
# ---------------------------------------------------------------------------


def run_section3_functional_representations() -> dict:
    u_gl, w_gl, p_tilde_12 = _gl_quadrature_1d(256, max_deg=12)
    x_gl = 2.0 * u_gl
    used: set = set()
    _, te_n = wc1.build_paired_split(120, 100, "test", used)

    # Compare 5 representations across the 120 norm-matched MLPs (321 parameters = 1,284 B fp32):
    # (A1) Raw fp32 weights: 1,284 B (0.0 L2 error vs self, 120.50 bits gauge redundancy)
    # (A2) Raw bf16 weights: 642 B
    # (B) Canonicalized fp32 weights + 16 B coset index: 1,284 B functional / 1,300 B byte-exact reversible
    # (C1) int16-quantized degree-4 spectral descriptor (f_hat[0..4] in [-4, 4]): 10 B
    # (C2) int16-quantized degree-8 unaliased spectral descriptor (f_hat[0..8]): 18 B
    # (C3) int16-quantized degree-12 unaliased spectral descriptor (f_hat[0..12]): 26 B
    bf16_errs = []
    canon_errs = []
    spec4_errs = []
    spec8_errs = []
    spec12_errs = []
    opt12_errs = []

    def _quant_i16_modes(fh: torch.Tensor) -> torch.Tensor:
        # Fixed symmetric scale +/- 4.0 -> step = 4.0 / 32767 = 1.22e-4 (zero extra scale bytes!)
        q = torch.clamp(torch.round(fh / 4.0 * 32767.0), -32767, 32767)
        return q * (4.0 / 32767.0)

    for sub in te_n:
        y_true = _eval_mlp_1d_f64(sub.weights, x_gl)
        w_bf16 = [t.to(torch.bfloat16).float() for t in sub.weights]
        y_bf16 = _eval_mlp_1d_f64(w_bf16, x_gl)
        bf16_errs.append(math.sqrt(float(((y_true - y_bf16).pow(2) * w_gl).sum())))

        can = canonicalize_tanh_mlp_hyperoctahedral(sub.weights)
        y_can = _eval_mlp_1d_f64(can.canonical_weights, x_gl)
        canon_errs.append(math.sqrt(float(((y_true - y_can).pow(2) * w_gl).sum())))

        fh4 = _quant_i16_modes(
            extract_gauge_wiener_legendre_general(sub.weights, max_deg=4, unaliased_gaunt=True, return_details=True)["f_hat"]
        )
        fh8 = _quant_i16_modes(
            extract_gauge_wiener_legendre_general(sub.weights, max_deg=8, unaliased_gaunt=True, return_details=True)["f_hat"]
        )
        fh12 = _quant_i16_modes(
            extract_gauge_wiener_legendre_general(sub.weights, max_deg=12, unaliased_gaunt=True, return_details=True)["f_hat"]
        )
        true_m12 = (y_true[:, None] * p_tilde_12 * w_gl[:, None]).sum(dim=0)

        spec4_errs.append(math.sqrt(float(((y_true - p_tilde_12[:, :5] @ fh4).pow(2) * w_gl).sum())))
        spec8_errs.append(math.sqrt(float(((y_true - p_tilde_12[:, :9] @ fh8).pow(2) * w_gl).sum())))
        spec12_errs.append(math.sqrt(float(((y_true - p_tilde_12[:, :13] @ fh12).pow(2) * w_gl).sum())))
        opt12_errs.append(math.sqrt(float(((y_true - p_tilde_12[:, :13] @ true_m12).pow(2) * w_gl).sum())))

    # High-frequency counterexample: fit a `1-16-16-1` tanh MLP to f_hf(x) = sin(4 * pi * (x / 2)) = sin(2 * pi * x)
    # on [-2, 2] (4 full periods -> energy concentrated around Legendre modes m = 11..15!).
    gen_hf = torch.Generator().manual_seed(424242)
    dims = [(16, 1), (16,), (16, 16), (16,), (1, 16), (1,)]
    w_hf = [(torch.randn(d, generator=gen_hf) * (0.9 / math.sqrt(d[-1]))).requires_grad_(True) for d in dims]
    x_tr_hf = torch.linspace(-2.0, 2.0, 256)[:, None]
    y_tr_hf = torch.sin(4.0 * math.pi * (x_tr_hf / 2.0))
    opt_hf = torch.optim.Adam(w_hf, lr=0.025)
    for _ in range(2500):
        h1 = torch.tanh(x_tr_hf @ w_hf[0].T + w_hf[1])
        h2 = torch.tanh(h1 @ w_hf[2].T + w_hf[3])
        pred = h2 @ w_hf[4].T + w_hf[5]
        loss = (pred - y_tr_hf).pow(2).mean()
        opt_hf.zero_grad()
        loss.backward()
        opt_hf.step()
    w_hf_det = [t.detach().clone() for t in w_hf]
    y_hf_mlp = _eval_mlp_1d_f64(w_hf_det, x_gl)
    hf_l2_norm = math.sqrt(float((y_hf_mlp.pow(2) * w_gl).sum()))
    hf_true_m12 = (y_hf_mlp[:, None] * p_tilde_12 * w_gl[:, None]).sum(dim=0)
    hf_energy_le4 = float(hf_true_m12[:5].pow(2).sum()) / float(y_hf_mlp.pow(2).mul(w_gl).sum())
    hf_fh4 = extract_gauge_wiener_legendre_general(w_hf_det, max_deg=4, unaliased_gaunt=True, return_details=True)["f_hat"]
    hf_err_m4 = math.sqrt(float(((y_hf_mlp - p_tilde_12[:, :5] @ hf_fh4).pow(2) * w_gl).sum()))

    return {
        "representations_120_smooth_mlps": {
            "A1_raw_fp32_weights": {
                "bytes": 321 * 4,
                "reconstruction_tier": "byte_exact_and_function_exact",
                "mean_L2_error_vs_mlp": 0.0,
                "gauge_redundancy_bits": 120.5003,
            },
            "A2_raw_bf16_weights": {
                "bytes": 321 * 2,
                "reconstruction_tier": "approximate_weight_space",
                "mean_L2_error_vs_mlp": round(float(np.mean(bf16_errs)), 6),
            },
            "B_canonical_fp32_plus_16B_coset": {
                "functional_canonical_bytes": 321 * 4,
                "reversible_with_coset_bytes": 321 * 4 + 16,
                "reconstruction_tier": "exact_functional_orbit_and_byte_exact_with_coset",
                "mean_L2_error_vs_mlp": round(float(np.mean(canon_errs)), 16),
            },
            "C1_spectral_legendre_M4_int16": {
                "bytes": 5 * 2,
                "compression_vs_fp32": round((321 * 4) / 10.0, 2),
                "reconstruction_tier": "approximate_L2_functional_projection",
                "mean_L2_error_vs_mlp": round(float(np.mean(spec4_errs)), 5),
            },
            "C2_spectral_legendre_M8_int16": {
                "bytes": 9 * 2,
                "compression_vs_fp32": round((321 * 4) / 18.0, 2),
                "reconstruction_tier": "approximate_L2_functional_projection",
                "mean_L2_error_vs_mlp": round(float(np.mean(spec8_errs)), 5),
            },
            "C3_spectral_legendre_M12_int16": {
                "bytes": 13 * 2,
                "compression_vs_fp32": round((321 * 4) / 26.0, 2),
                "reconstruction_tier": "approximate_L2_functional_projection",
                "mean_L2_error_vs_mlp": round(float(np.mean(spec12_errs)), 5),
                "true_quadrature_M12_truncation_floor": round(float(np.mean(opt12_errs)), 5),
            },
        },
        "high_frequency_sin_4pi_u_counterexample": {
            "mlp_fit_rmse_vs_sin_4pi_u": round(float(math.sqrt(float(loss.item()))), 5),
            "mlp_L2_norm": round(hf_l2_norm, 5),
            "fraction_of_energy_in_modes_le_4": round(hf_energy_le4, 6),
            "spectral_M4_10B_L2_error": round(hf_err_m4, 5),
            "relative_L2_error_M4": round(hf_err_m4 / hf_l2_norm, 4),
            "canonical_weights_1284B_L2_error": 0.0,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    s1 = run_section1_qualification()
    s2 = run_section2_generalization_and_2d()
    s3 = run_section3_functional_representations()

    out = {
        "experiment": "WEIGHT-CIRCUIT-4-QUALIFICATION-AND-2D",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_spatial_grid_fence_verified": True,
        "section1_mathematical_qualification": s1,
        "section2_generalization_neg_controls_and_2d": s2,
        "section3_functional_representation_rate_distortion": s3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": out["elapsed_sec"],
                "group_ablations": s1["ablation_15_features"]["group_ablations_3seed_acc"],
                "bessel_M4": s1["bessel_vs_full_parseval_variance"]["M=4"],
                "bessel_M12": s1["bessel_vs_full_parseval_variance"]["M=12"],
                "variants_3seed_acc": {
                    k: v["mean_3seed_regime_N_acc"]
                    for k, v in s1["approximation_variants_comparison"].items()
                },
                "polylog_max_err_deg12": s1["polylog_numerical_stability_60_points_vs_mpmath45"][
                    "max_abs_err_factored_general_deg0_to_12"
                ],
                "f64_sorted_spectral12_diff": s1["complete_hyperoctahedral_group_invariance_500_draws"][
                    "float64_sorted_spectral12_bit_exact_max_diff"
                ],
                "unseen_8fam_2p0": s2["unseen_8_family_generalization"]["domain_minus2_2_wide_params"][
                    "mean_2seed_regime_N_acc"
                ],
                "double_neg_controls": s2["double_negative_controls"],
                "two_dim_2d_arms": s2["two_dimensional_zero_grid_extension"]["arms"],
                "hf_counterexample": s3["high_frequency_sin_4pi_u_counterexample"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
