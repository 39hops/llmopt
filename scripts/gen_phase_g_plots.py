#!/usr/bin/env python3
"""Generate all 8 Phase G publication figures strictly from committed JSON receipts in
`logs/research_2026_12_10/*.json` (`0` hardcoded experimental numbers, `0` user-home paths).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_10"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((RECEIPT_DIR / name).read_text())


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 170,
        }
    )


def plot_g01(r_rec: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)

    rows = r_rec["section_4_2_frozen_domain_equal_error_Q_sweep"]
    qs = [r["Q"] for r in rows]
    b_poly = [r["equal_err_1e3_poly_wmqk_unamort_bytes"] for r in rows]
    b_rat = [r["shared_rational_m11_wmrk_unamort_bytes"] for r in rows]
    b_wobs = [r["observable_4sensor_wobs_unamort_bytes"] for r in rows]

    ax1.plot(qs, b_poly, "o-", lw=2.0, color="#d95f02", label="Equal-Err Poly m=128 (WMQK, <=1e-3)")
    ax1.plot(qs, b_rat, "s-", lw=2.0, color="#1b9e77", label="Shared Rational m=11 (WMRK, <=4e-4)")
    ax1.plot(qs, b_wobs, "^-", lw=2.0, color="#7570b3", label="4-Sensor Observable Only (WOBS)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(qs)
    ax1.set_xticklabels([str(q) for q in qs])
    ax1.set_xlabel("Query Reuse Count Q (Frozen t_max = 0.25 at All Q)")
    ax1.set_ylabel("Total Unamortized Bytes (incl. C_dep)")
    ax1.set_title("A. Frozen-Domain Equal-Error Operator Byte Frontier")
    err96 = rows[-1]["fixed_poly_m96_err"]
    ax1.text(
        0.04,
        0.92,
        f"Fixed Poly m=96: err={err96:.4f} > 1e-3\n(INFEASIBLE_UNDER_CONTRACT)",
        transform=ax1.transAxes,
        fontsize=8.0,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff3cd", "ec": "#d95f02", "alpha": 0.9},
    )
    ax1.legend(loc="lower right")

    m3 = r_rec["section_4_5_mess3_bootstrap_occupancy_bias_resolution"]
    sc_rows = m3["contiguous_block16_jackknife_trajectory_scaling"]
    ns = [r["trajectory_len_N"] for r in sc_rows]
    slopes = [r["full_sample_finite_grid_slope"] for r in sc_rows]
    ci_lo = [r["full_sample_finite_grid_slope"] - r["contiguous_block16_ci95"][0] for r in sc_rows]
    ci_hi = [r["contiguous_block16_ci95"][1] - r["full_sample_finite_grid_slope"] for r in sc_rows]

    x_pos = np.arange(len(ns) + 2)
    vals = [
        m3["full_sample_slope_phase_f"],
        m3["analytical_multinomial_expected_boot_slope"],
        *slopes,
    ]
    yerr_lo = [0.0, m3["analytical_multinomial_expected_boot_slope"] - m3["phase_f_observed_bootstrap_ci95"][0], *ci_lo]
    yerr_hi = [0.0, m3["phase_f_observed_bootstrap_ci95"][1] - m3["analytical_multinomial_expected_boot_slope"], *ci_hi]
    colors = ["#4c72b0", "#c44e52", "#55a868", "#55a868", "#55a868"]
    ax2.bar(x_pos, vals, color=colors, alpha=0.82, width=0.58)
    ax2.errorbar(x_pos[1:], vals[1:], yerr=[yerr_lo[1:], yerr_hi[1:]], fmt="none", ecolor="black", capsize=4, lw=1.3)
    ax2.set_ylim(1.34, 1.46)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["N=8.8k\nFull", "N=8.8k\nE[Boot]", "N=4k\nBlk-JK", "N=16k\nBlk-JK", "N=64k\nBlk-JK"])
    ax2.set_ylabel("Finite-Grid Box Scaling Slope (g=8..64)")
    lean_tot = r_rec["section_17_lean_transcendental_and_reverification"]["total_lean_theorems_verified_across_suites"]
    ax2.set_title(f"B. Mess3 Occupancy Bias & Block-JK ({lean_tot}/25 Lean Verified)")

    out_p = out_dir / "fig_g01_reconciliation_krylov_mess3_and_lean25_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g02(r_hilb: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    h1 = r_hilb["hilbert_predictive_projection_0"]["linear_gaussian_4d_horizon1"]
    exact_if = h1["interfaces_exact_predictor"]
    imp_if = h1["interfaces_imperfect_predictor_demo"]
    items = [
        ("Full W16", exact_if["1_Complete_History_W16"]),
        ("Kalman d4", exact_if["2_Kalman_Filter_State_d4"]),
        ("RatAux 4d", exact_if["6_Rational_Aux_Memory_4d"]),
        ("HiPPO 4d", exact_if["7_HiPPO_LegS_Poly_4d"]),
        ("Win-4", exact_if["4_Window4_History"]),
        ("Latest y_t", exact_if["3_Latest_Observation_Only"]),
        ("Win-4 Shrink", imp_if["Window4_Shrinkage0p75"]),
    ]
    labels = [k for k, _ in items]
    t1 = np.array([d["term1_unavailable_mse"] for _, d in items])
    t2 = np.array([d["term2_discarded_state_mse"] for _, d in items])
    t3 = np.array([d["term3_predictor_approx_mse"] for _, d in items])
    xp = np.arange(len(items))

    ax1.bar(xp, t1, label="Term 1: Unavailable Interface E[||Z - m_F||^2]", color="#4c72b0", width=0.6)
    ax1.bar(xp, t2, bottom=t1, label="Term 2: Discarded State E[||m_F - m_G||^2]", color="#dd8452", width=0.6)
    ax1.bar(xp, t3, bottom=t1 + t2, label="Term 3: Predictor Approx E[||m_G - g||^2]", color="#c44e52", width=0.6)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("Exact Analytical Prediction MSE")
    ax1.set_title("A. Foundation G Orthogonal 3-Term L2 Split (4D SSM)")
    ax1.legend(loc="upper left", fontsize=7.6)

    q_rows = r_hilb["hilbert_predictive_projection_0"]["uncertain_ic_regular_vs_chaotic_quadrature_splits"]
    ks = [r["horizon_k"] for r in q_rows]
    reg_tot = [max(r["regular_r2p8_exact_model"]["total_mse"], 1e-11) for r in q_rows]
    ch_t12 = [
        max(
            r["chaotic_r4p0_exact_model"]["term1_unavailable_sensor_mse"]
            + r["chaotic_r4p0_exact_model"]["term2_discarded_precision_mse"],
            1e-11,
        )
        for r in q_rows
    ]
    ch_imp_t3 = [max(r["chaotic_r4p0_perturbed_model_3p985"]["term3_imperfect_model_mse"], 1e-11) for r in q_rows]

    ax2.plot(ks, reg_tot, "o-", lw=2.0, color="#1b9e77", label="Regular r=2.8 (4-bit IC, Exact Law)")
    ax2.plot(ks, ch_t12, "s-", lw=2.0, color="#4c72b0", label="Chaotic r=4.0 (4-bit IC Uncertainty Only, Term 3=0)")
    ax2.plot(ks, ch_imp_t3, "^--", lw=2.0, color="#c44e52", label="Chaotic r=4.0 + Model Error (r_hat=3.985, Term 3)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Prediction Horizon k Steps")
    ax2.set_ylabel("Quadrature Prediction MSE (log scale)")
    ax2.set_title("B. Regular Contraction vs Chaotic Uncertainty Expansion")
    ax2.legend(loc="lower right", fontsize=7.6)

    out_p = out_dir / "fig_g02_foundation_g_hilbert_3way_decomposition_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g03(r_hilb: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    prd = r_hilb["predictive_rate_distortion_0"]
    ev_s = {s["scheme"]: s for s in prd["even_process_infinite_markov_L1"]["schemes"]}
    l4_s = {s["scheme"]: s for s in prd["hmm4_lumpable_4to2_L1"]["schemes"]}

    ev_trunc_x = [ev_s[k]["I_H_S_bits"] for k in ("History_Trunc_k1", "History_Trunc_k2", "History_Trunc_k4", "Full_Raw_History")]
    ev_trunc_y = [ev_s[k]["I_Y_H_given_S_bits"] for k in ("History_Trunc_k1", "History_Trunc_k2", "History_Trunc_k4", "Full_Raw_History")]
    ax1.plot(ev_trunc_x, ev_trunc_y, "o--", color="#d95f02", lw=1.8, label="Even Process: Suffix Trunc k=1,2,4,9")
    ax1.scatter(
        [ev_s["Exact_Predictive_Belief"]["I_H_S_bits"]],
        [ev_s["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"]],
        s=95,
        marker="*",
        color="#1b9e77",
        zorder=5,
        label="Even Process: Exact Belief (I(Y;H|S)=0)",
    )

    l4_trunc_x = [l4_s[k]["I_H_S_bits"] for k in ("History_Trunc_k1", "History_Trunc_k2", "History_Trunc_k4", "Full_Raw_History")]
    l4_trunc_y = [l4_s[k]["I_Y_H_given_S_bits"] for k in ("History_Trunc_k1", "History_Trunc_k2", "History_Trunc_k4", "Full_Raw_History")]
    ax1.plot(l4_trunc_x, l4_trunc_y, "s:", color="#7570b3", lw=1.8, label="Lumpable 4->2 HMM: Suffix Trunc k=1,2,4,8")
    ax1.scatter(
        [l4_s["Exact_Predictive_Belief"]["I_H_S_bits"]],
        [l4_s["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"]],
        s=75,
        marker="D",
        color="#4c72b0",
        zorder=5,
        label="Lumpable 4->2: Quotient Belief (I(Y;H|S)=0)",
    )
    ax1.set_xlabel("Retained State Rate I(H; S) [bits]")
    ax1.set_ylabel("Predictive Distortion I(Y; H | S) [bits]")
    ax1.set_title("A. Foundation H Predictive Rate-Distortion Frontier")
    ax1.legend(loc="upper right", fontsize=7.6)

    h5 = prd["hmm5_one_step_vs_two_step_sufficiency_contrast"]
    s_l1 = {s["scheme"]: s for s in h5["L1_target"]["schemes"]}
    s_l2 = {s["scheme"]: s for s in h5["L2_target"]["schemes"]}
    cats = ["History\nTrunc k=1", "One-Step Dist\nP(Y_{t+1}|H)", "Exact Belief\nb_t = P(Z_t|H)", "Tempered q^0.7\n(KL Term 3)"]
    loss_l1 = [
        s_l1["History_Trunc_k1"]["I_Y_H_given_S_bits"],
        s_l1["OneStep_Predictive_Dist"]["I_Y_H_given_S_bits"],
        s_l1["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"],
        s_l1["Exact_Belief_Tempered_q0p7"]["expected_KL_bits"],
    ]
    loss_l2 = [
        s_l2["History_Trunc_k1"]["I_Y_H_given_S_bits"],
        s_l2["OneStep_Predictive_Dist"]["I_Y_H_given_S_bits"],
        s_l2["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"],
        s_l2["Exact_Belief_Tempered_q0p7"]["expected_KL_bits"],
    ]
    xb = np.arange(len(cats))
    w = 0.35
    ax2.bar(xb - w / 2, loss_l1, width=w, color="#4c72b0", label="1-Step Target Y_{t+1}")
    ax2.bar(xb + w / 2, loss_l2, width=w, color="#c44e52", label="2-Step Target Y_{t+1:t+2}")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Excess Predictive Log-Loss above H(Y|H) [bits]")
    ax2.set_title("B. HMM5: 1-Step Sufficiency != Multi-Step Sufficiency")
    ax2.legend(loc="upper right")

    out_p = out_dir / "fig_g03_foundation_h_predictive_rate_distortion_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g04(r_rt: dict[str, Any], r_rec: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    rt = r_rt["adaptive_operator_runtime_0"]
    arms = rt["arm_summaries"]
    order = [
        ("Always Direct", "1_Always_Direct_Baseline"),
        ("Fixed Rule", "3_Fixed_Modality_Rule"),
        ("Always Reduced", "2_Always_Reduced_Fixed"),
        ("Learned Top-1", "6a_Genuine_Learned_Top1_Router"),
        ("Learned Top-2", "6b_Genuine_Learned_Top2_Fallback_Router"),
        ("Det Planner", "4_Deterministic_Cost_Planner_Top1"),
        ("Search+Fallback", "5_Bounded_Search_Fallback_Planner"),
    ]
    names = [lbl for lbl, _ in order]
    solved_tot = [
        arms[k]["feasible_workloads_of_14_solvable"] + arms[k]["clean_wabs_abstentions_of_2_unsolvable"]
        for _, k in order
    ]
    wall_ms = [arms[k]["total_wall_us_incl_train"] / 1000.0 for _, k in order]
    fit_all_ms = rt["genuine_fit_all_supported_plans_total_us"] / 1000.0

    xp = np.arange(len(order))
    ax1.bar(xp, solved_tot, color="#1b9e77", alpha=0.82, width=0.56, label="Contract-Satisfied / Clean WABS (of 16)")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(names, rotation=24, ha="right")
    ax1.set_ylim(0, 18.5)
    ax1.set_ylabel("Workloads Satisfied / Cleanly Abstained (of 16)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xp, wall_ms, "o-", color="#c44e52", lw=2.0, label="Total Wall Time incl. Train [ms]")
    ax1_r.axhline(fit_all_ms, ls="--", color="#7570b3", lw=1.4, label=f"Genuine Fit-All ({fit_all_ms:.1f} ms)")
    ax1_r.set_ylabel("Cumulative Wall Time [ms]", color="#c44e52")
    ax1.set_title("A. Genuine Selective Dispatch (0 Unused Invocations)")
    ax1_r.legend(loc="upper left", fontsize=7.5)

    c4 = r_rec["section_4_2_cold_subprocess_4stage_timing_Q16"]
    stages = [
        "OS Process\nSpawn",
        "Python+Lib\nImport",
        "WMRK Basis\nRegen (m=11)",
        "WOBS Sensor\nProj (p=4)",
        "WMRK Dense\nMat (n=256)",
    ]
    vals_us = [
        c4["stage1_os_process_spawn_us"],
        c4["stage1b_python_and_module_import_us"],
        c4["stage2_wmrk_basis_regeneration_us"],
        c4["stage3_wobs_observable_only_proj_exec_us"],
        c4["stage4_wmrk_dense_output_materialization_us"],
    ]
    ax2.barh(np.arange(len(stages)), vals_us, color=["#8c8c8c", "#4c72b0", "#d95f02", "#1b9e77", "#7570b3"], height=0.56)
    ax2.set_xscale("log")
    ax2.set_yticks(np.arange(len(stages)))
    ax2.set_yticklabels(stages)
    ax2.set_xlabel("Measured Stage Latency [microseconds, log scale]")
    warm = rt["warm_artifact_cache_qualification_top5_op_workloads"]
    ax2.set_title(f"B. Cold-Subprocess 4-Stage Split (Warm Cache {warm['warm_vs_cold_speedup']:.2f}x)")

    out_p = out_dir / "fig_g04_adaptive_operator_runtime_selective_dispatch_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g05(r_rt: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    ms = r_rt["mathematical_search_and_stability_0"]
    b2 = ms["strategy_comparison_by_eval_budget"]["budget_2"]
    b6 = ms["strategy_comparison_by_eval_budget"]["budget_6"]
    strats = [
        ("Flat Enum", "Flat_Enumeration"),
        ("BFS Memo", "Breadth_First_Memo"),
        ("Learned Heur", "Best_First_LearnedHeuristic"),
        ("Beam W=2", "Beam_Width2"),
        ("Iter Deep", "Iterative_Deepening"),
        ("Best-First Det", "Best_First_DetCost"),
        ("Float-EqSat", "Bounded_EqSat_FloatAware"),
    ]
    xp = np.arange(len(strats))
    w = 0.36
    ax1.bar(xp - w / 2, [b2[k]["solved_of_9_solvable"] for _, k in strats], width=w, color="#4c72b0", label="Tight Budget = 2 Evals")
    ax1.bar(xp + w / 2, [b6[k]["solved_of_9_solvable"] for _, k in strats], width=w, color="#1b9e77", label="Budget = 6 Evals")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lbl for lbl, _ in strats], rotation=22, ha="right")
    ax1.set_ylim(0, 10.5)
    ax1.set_ylabel("Stable Realizations Found (of 9 Solvable)")
    ax1.set_title("A. Search Strategy Recovery (Pole Trap P08 100% Rejected)")
    ax1.legend(loc="lower right")

    fronts = {f["problem_id"]: f["realizations"] for f in ms["representation_stability_frontiers"]}
    pairs = [
        ("P01\nsqrt diff", fronts["P01_Radical_Cancellation_LargeX"][0], fronts["P01_Radical_Cancellation_LargeX"][-1]),
        ("P02\nexpm1", fronts["P02_Expm1_NearZero"][0], fronts["P02_Expm1_NearZero"][-1]),
        ("P03\nlog1p", fronts["P03_Log1p_NearZero"][0], fronts["P03_Log1p_NearZero"][-1]),
        ("P04\nCitardauq", fronts["P04_Citardauq_Quadratic_Root"][0], fronts["P04_Citardauq_Quadratic_Root"][-1]),
        ("P05\n(x-1)^7", fronts["P05_Expanded_vs_Factored_Root7"][0], fronts["P05_Expanded_vs_Factored_Root7"][-1]),
        ("P06\nF^(5) DAG", fronts["P06_Logistic5_ExpandedDeg32_vs_DAG"][0], fronts["P06_Logistic5_ExpandedDeg32_vs_DAG"][1]),
        ("P09\n1-cos(x)", fronts["P09_OneMinusCos_HalfAngle"][0], fronts["P09_OneMinusCos_HalfAngle"][-1]),
    ]
    xf = np.arange(len(pairs))
    naive_err = [max(p[1]["forward_rel_err_f64"], 1e-16) for p in pairs]
    stable_err = [max(p[2]["forward_rel_err_f64"], 1e-16) for p in pairs]
    ax2.bar(xf - w / 2, naive_err, width=w, color="#c44e52", label="Algebraically Equivalent Naive / Expanded")
    ax2.bar(xf + w / 2, stable_err, width=w, color="#1b9e77", label="Search-Discovered Stable / DAG Form")
    ax2.set_yscale("log")
    ax2.set_xticks(xf)
    ax2.set_xticklabels([p[0] for p in pairs])
    ax2.set_ylabel("IEEE float64 Max Forward Rel Error vs mpmath-90")
    ax2.set_title("B. Exact Real Equivalence != Float64 Numerical Equivalence")
    ax2.legend(loc="upper left", fontsize=7.6)

    out_p = out_dir / "fig_g05_mathematical_search_and_float64_stability_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g06(r_nl: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    regs = r_nl["mori_zwanzig_nonlinear_1"]["regimes"]
    reg_labels = ["R1 Weak\nbeta=0.005", "R2 Cubic\nOOD 2.4x", "R3 Slow\nBath", "R4 Hidden\nz0 != 0", "R5 Noisy\nsig=0.012"]
    a_memless = [r["arms"]["2_Memoryless_Markov_x_Only"]["ood_rollout_rmse"] for r in regs]
    a_rat = [r["arms"]["5_Stationary_Rational_Resolvent_Aux"]["ood_rollout_rmse"] for r in regs]
    a_hippo = [r["arms"]["6_HiPPO_LegS_Poly_LinearReadout"]["ood_rollout_rmse"] for r in regs]
    a_volt = [r["arms"]["7_StateDependent_Volterra_PolyReadout"]["ood_rollout_rmse"] for r in regs]
    a_nlode = [r["arms"]["8_Nonlinear_Auxiliary_Closure_ODE"]["ood_rollout_rmse"] for r in regs]

    xr = np.arange(len(regs))
    w = 0.16
    ax1.bar(xr - 2 * w, a_memless, width=w, color="#8c8c8c", label="Memoryless x-Only")
    ax1.bar(xr - w, a_rat, width=w, color="#4c72b0", label="Stationary Linear Rational")
    ax1.bar(xr, a_hippo, width=w, color="#dd8452", label="HiPPO-LegS Linear")
    ax1.bar(xr + w, a_volt, width=w, color="#7570b3", label="Volterra Degree-3")
    ax1.bar(xr + 2 * w, a_nlode, width=w, color="#1b9e77", label="Nonlinear Aux Closure ODE")
    ax1.set_yscale("log")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("220-Step OOD Rollout RMSE (log scale)")
    ax1.set_title("A. Nonlinear Mori-Zwanzig: Stationary vs Cubic Aux Memory")
    ax1.legend(loc="lower right", fontsize=7.2, ncol=2)

    t3 = next(
        t for t in r_nl["hippo_memory_projection_0"]["tasks"] if "Dissociation" in t["task_id"]
    )["arms"]
    arm_pts = [
        ("ShortWin (r=6)", "1_Explicit_Short_Window_r6", "#8c8c8c"),
        ("Subsample (r=6)", "2_Uniform_Subsampling_r6", "#dd8452"),
        ("EMA Bank (r=6)", "3_Exponential_EMA_Bank_r6", "#c44e52"),
        ("HiPPO-LegS (r=6)", "4_HiPPO_LegS_Legendre_r6", "#1b9e77"),
        ("Fourier (r=6)", "5_Fourier_Sliding_Modes_r6", "#7570b3"),
        ("Rational (r=6)", "6_Rational_Resolvent_Modes_r6", "#937860"),
        ("Hankel Pred (r=6)", "7_Hankel_Predictive_Subspace_r6", "#4c72b0"),
    ]
    for lbl, key, col in arm_pts:
        px = t3[key]["past_window_recon_rmse"]
        py = t3[key]["future_horizon_pred_rmse"]
        ax2.scatter([px], [py], s=85, color=col, label=lbl, zorder=4)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("48-Step Past-Window Reconstruction RMSE (lower = better memory)")
    ax2.set_ylabel("16-Step Resonant Future Prediction RMSE (lower = better prediction)")
    ax2.set_title("B. Past-Reconstruction vs Future-Prediction Dissociation")
    ax2.legend(loc="lower left", fontsize=7.4)

    out_p = out_dir / "fig_g06_nonlinear_mori_zwanzig_and_hippo_dissociation_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g07(r_nl: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    uv = r_nl["dynamical_conjugacy_discovery_0"]["ulam_von_neumann_mp120_vs_float64"]
    ks = [r["step_k"] for r in uv]
    mp_diff = [max(r["mp120_iter_vs_conjugacy_max_diff"], 1e-123) for r in uv]
    f64_it = [max(r["f64_direct_iter_max_err"], 1e-17) for r in uv]
    f64_cf = [max(r["f64_radian_closed_form_max_err"], 1e-17) for r in uv]

    ax1.plot(ks, mp_diff, "o-", color="#1b9e77", lw=2.0, label="mpmath-120: |F^(k)(x) - sin^2(2^k theta_0)|")
    ax1.plot(ks, f64_it, "s-", color="#4c72b0", lw=1.9, label="float64 Direct Iteration Error vs mpmath-120")
    ax1.plot(ks, f64_cf, "^--", color="#c44e52", lw=1.9, label="float64 Closed-Form sin^2(2^k theta_0) Error")
    ax1.axvline(53, ls=":", color="black", lw=1.2, label="53-Bit Significand Horizon (k=53)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Iteration Depth k (r = 4 Chaotic Logistic Map)")
    ax1.set_ylabel("Max Absolute Discrepancy (log scale)")
    ax1.set_title("A. Exact Conjugacy vs Float64 1-Bit/Step Exhaustion")
    ax1.legend(loc="center left", fontsize=7.4)

    exc = r_nl["persistent_excitation_learning_0"]["scalar_law_degree5_sources"]["sigma_0.01"]
    src_labels = [
        "Fixed Pt\n(r=2.6)",
        "Period-4\n(r=3.5)",
        "Damped\nTransients",
        "Chaotic\nOrbit",
        "Random\nIID",
        "Chebyshev\nNodes",
        "Active Var\n(SharedNoisy)",
    ]
    sig_mins = [r["sigma_min_Phi"] for r in exc]
    rmses = [r["uniform_grid_rmse"] for r in exc]
    xe = np.arange(len(exc))

    ax2.bar(xe, sig_mins, color="#4c72b0", alpha=0.80, width=0.55, label="Regressor sigma_min(Phi)")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(src_labels, rotation=22, ha="right")
    ax2.set_ylabel("Design Minimum Singular Value sigma_min(Phi)", color="#4c72b0")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xe, rmses, "D-", color="#c44e52", lw=2.0, label="Law Recovery RMSE (sigma=0.01)")
    ax2_r.set_yscale("log")
    ax2_r.set_ylabel("Noisy Law-Recovery RMSE [log]", color="#c44e52")
    ax2.set_title("B. Persistent Excitation: Conditioning Beats Chaos")
    ax2_r.legend(loc="upper right", fontsize=7.6)

    out_p = out_dir / "fig_g07_conjugacy_bitloss_and_persistent_excitation_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_g08(r_sm: dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    sm = r_sm["structural_maturity_0"]
    pooled = sm["pooled_24_heldout_comparison"]
    quad = sm["unseen_quadratic_family_ood_12_comparison"]
    within = sm["within_fixed_coverage_c70_and_c80_audit"]

    arms_m = [
        ("Train Loss\nAlone", "2_Train_Loss_Alone_Step180"),
        ("Weight Norm\nAlone", "3_Weight_Norm_Alone_Step180"),
        ("Majority\nConst", "1_Majority_Constant_Mean_Baseline"),
        ("Internal 8-Feat\nMaturity", "0_Internal_Structural_Maturity_8Feat_NoCovPrior"),
        ("Combined\nCov+Struct", "0b_Combined_Coverage_Plus_Structural_Maturity"),
        ("Orbit Coverage\nPrior Alone", "4_Dataset_Orbit_Coverage_Prior_Alone"),
    ]
    xm = np.arange(len(arms_m))
    w = 0.35
    ax1.bar(xm - w / 2, [pooled[k]["right_censored_c_index"] for _, k in arms_m], width=w, color="#4c72b0", label="Pooled 24 Runs (2 Families)")
    ax1.bar(xm + w / 2, [quad[k]["right_censored_c_index"] for _, k in arms_m], width=w, color="#1b9e77", label="Unseen Quadratic Family (12 OOD)")
    ax1.axhline(0.5, ls="--", color="gray", lw=1.1, label="Random Concordance (0.50)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([lbl for lbl, _ in arms_m], rotation=22, ha="right")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Right-Censored Time-to-Grok Harrell C-Index")
    ax1.set_title(
        f"A. Maturity vs Coverage Prior (Within-Cov C={within['internal_structural_maturity_within_slice_mean_c_index']:.2f})"
    )
    ax1.legend(loc="upper left", fontsize=7.4)

    qw = r_sm["qwen38_jacobian_probe_0"]
    st_s = qw["layer22_deltanet_recurrent_state_sensitivity"]
    sub_g = qw["layer23_architectural_subspace_jvp_gains_t13"]
    sp22 = qw["layer22_gdn_singular_spectrum_t13"]
    sp23 = qw["layer23_attn_singular_spectrum_t13"]

    bars_q = [
        ("L22 State\nKey-Active", st_s["active_key_subspace_perturbation_erased"]["state_to_state_gain_dST_dS0"], "#c44e52"),
        ("L22 State\nKey-Orth (prod g)", st_s["key_orthogonal_complement_perturbation_retained"]["state_to_state_gain_dST_dS0"], "#1b9e77"),
        ("L23 Random\nDir JVP", sub_g["Isotropic_Random_UnitDir"], "#8c8c8c"),
        ("L23 RoPE-64\nLead Dir", sub_g["RoPE_64_Query_Subspace_LeadDir"], "#4c72b0"),
        ("L23 Output\nGate Dir", sub_g["Sigmoid_OutputGate_Subspace_LeadDir"], "#dd8452"),
        ("L23 Top-1\nsigma_1(J)", sp23["top3_singular_values_jvp_vjp"][0], "#7570b3"),
        ("L22 Top-1\nsigma_1(J)", sp22["top3_singular_values_jvp_vjp"][0], "#d95f02"),
    ]
    xq = np.arange(len(bars_q))
    ax2.bar(xq, [b[1] for b in bars_q], color=[b[2] for b in bars_q], width=0.58, alpha=0.88)
    ax2.set_yscale("log")
    ax2.set_xticks(xq)
    ax2.set_xticklabels([b[0] for b in bars_q], rotation=24, ha="right")
    ax2.set_ylabel("Isolated-Block Operator Jacobian Gain ||J v|| / ||v||")
    ax2.set_title("B. Qwen3.8-27B L22 DeltaNet & L23 Full-Attn JVP Probe")

    out_p = out_dir / "fig_g08_structural_maturity_null_and_qwen38_jacobian_2026_12_10.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _setup_style()
    r_rec = _load_json("phase_g_reconciliation0_and_lean_transcendental1.json")
    r_hilb = _load_json("hilbert_predictive_projection0_and_rate_distortion0.json")
    r_rt = _load_json("adaptive_runtime0_search_eval0_and_stability0.json")
    r_nl = _load_json("nonlinear_mz1_hippo0_conjugacy0_and_excitation0.json")
    r_sm = _load_json("structural_maturity0_and_qwen38_jacobian_probe0.json")

    paths = [
        plot_g01(r_rec, out_dir),
        plot_g02(r_hilb, out_dir),
        plot_g03(r_hilb, out_dir),
        plot_g04(r_rt, r_rec, out_dir),
        plot_g05(r_rt, out_dir),
        plot_g06(r_nl, out_dir),
        plot_g07(r_nl, out_dir),
        plot_g08(r_sm, out_dir),
    ]
    for p in paths:
        print(f"[plot] {p.name} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
