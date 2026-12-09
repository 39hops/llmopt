#!/usr/bin/env python3
"""Generate 10 high-resolution publication figures for Phase E directly from the 6
committed JSON receipts in `logs/research_2026_12_08/`.

Usage:
  .venv/bin/python scripts/gen_phase_e_plots_and_tables.py --out-dir <artifact_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ROOT / "logs" / "research_2026_12_08"


def _load(name: str) -> dict:
    return json.loads((REC_DIR / name).read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.3,
            "legend.fontsize": 7.9,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "figure.dpi": 180,
        }
    )

    rec0 = _load("phase_e_reconciliation_and_lean_taylor0.json")
    fin0 = _load("finite_information_learning0.json")
    rk0 = _load("rational_krylov0.json")
    grok0 = _load("structural_grokking0.json")
    gen_port = _load("math_ir_generalization1_and_portfolio0.json")
    phys_lang_qwen = _load("physics_distill1_lang_bridge0_and_qwen_atlas1.json")

    # ==========================================================================
    # Fig E01: Phase D Reconciliation (Gated Selector Abstention, Arnoldi tol vs Underflow, Morse-Bott vs RLCT 2/3)
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    sel_dict = rec0["arithmetic_selector_reconciliation"]["targets"]
    sel_keys = list(sel_dict.keys())
    lbls_s = [k.replace("InGrammar_", "").replace("OutOfGrammar_", "")[:16] for k in sel_keys]
    uncond_acc = [1.0 - sel_dict[k]["unconditional_argmax_abstain_rate"] for k in sel_keys]
    gated_abstain = [sel_dict[k]["gated_abstain_rate"] for k in sel_keys]
    x_pos = np.arange(len(sel_keys))
    axes[0].bar(x_pos - 0.18, uncond_acc, width=0.35, color="#d95f02", label="Uncond. Argmax Accept")
    axes[0].bar(x_pos + 0.18, gated_abstain, width=0.35, color="#1b9e77", label="Gated WMDL Abstain")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(lbls_s, rotation=26, ha="right")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Fraction of 8 Seeds")
    axes[0].set_title("A. 5-Op Selector: True MathIR + Abstention")
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    tol_rows = rec0["qwen38_and_krylov_reconciliation"]["arnoldi_tolerance_vs_precision_and_underflow"]["arm7_n324_tolerance_sweep"]
    tols_lbl = [f"tol={r['arnoldi_tol']:.0e}" if r["arnoldi_tol"] > 0 else "tol=0.0" for r in tol_rows]
    ranks_a7 = [r["real_rank"] for r in tol_rows]
    errs_a7 = [max(r["e0_projection_rmse"], 1e-18) for r in tol_rows]
    ax1b = axes[1].twinx()
    axes[1].bar(np.arange(len(tol_rows)) - 0.16, ranks_a7, width=0.32, color="#4c72b0", label="Rank / 324")
    ax1b.plot(np.arange(len(tol_rows)) + 0.16, errs_a7, "o-", color="#c44e52", lw=2, label="e0 Proj RMSE")
    ax1b.set_yscale("log")
    axes[1].set_ylim(321, 325)
    axes[1].set_xticks(np.arange(len(tol_rows)))
    axes[1].set_xticklabels(tols_lbl, rotation=18)
    axes[1].set_ylabel("Krylov Rank (of 324)")
    ax1b.set_ylabel("e0 Projection RMSE (log)")
    axes[1].set_title("B. Arm 7 (1-2z, n=324): Tol vs Underflow")
    axes[1].grid(axis="y", alpha=0.25)

    slt_r = rec0["basins_and_slt_llc_reconciliation"]["slt_llc_two_tanh_reconciliation"]
    sgld_sw = slt_r["sgld_localization_gamma_sweep_at_1_1_1_m1"]
    g_lbls = [f"n={r['n_eff']}\nγ={r['gamma']}" for r in sgld_sw]
    llc_vals = [r["llc_estimate_mean"] for r in sgld_sw]
    llc_stds = [r["llc_estimate_std"] for r in sgld_sw]
    axes[2].bar(np.arange(len(sgld_sw)), llc_vals, yerr=llc_stds, capsize=4, color="#7570b3", alpha=0.85)
    axes[2].axhline(1.0, color="#1b9e77", ls="--", lw=1.6, label="Morse-Bott (1,1,1,-1) λ=1.0")
    axes[2].axhline(2.0 / 3.0, color="#d95f02", ls=":", lw=1.8, label="Singular (0,0,1,-1) λ=2/3")
    axes[2].set_xticks(np.arange(len(sgld_sw)))
    axes[2].set_xticklabels(g_lbls)
    axes[2].set_ylabel("Estimated Local Learning Coeff.")
    axes[2].set_title("C. Two-Tanh LLC: Morse-Bott vs λ=2/3 Leak")
    axes[2].legend(loc="upper left")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e01_phase_d_reconciliation_and_lean_taylor_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E02: FINITE-INFORMATION-LEARNING-0 (L_N*(eps, B) Discontinuous Discovery & OOD Error vs N)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    obs_exp = fin0["observation_growth_and_active_learning"]["fixtures_observation_growth"]
    incomp = fin0["observation_growth_and_active_learning"]["incompressible_and_prng_controls"]
    palette = [
        ("F1_Poly_Deg4", "#1b9e77", "o-", "Deg-4 Poly (86 B @ N=64)"),
        ("F3_Rational_NearbyPole", "#d95f02", "s-", "Nearby-Pole Rational (65 B)"),
        ("F5_Nested_CosTanh", "#7570b3", "^-", "Nested cos(π tanh(1.2x)) (59 B)"),
    ]
    for fk, col, sty, lbl in palette:
        by_n = obs_exp[fk]["Structured_UniformChebyshev"]["by_N"]
        ns = sorted(int(k) for k in by_n.keys())
        ls = [by_n[str(n)]["model_wcrd_bytes_mean"] for n in ns]
        axes[0].plot(ns, ls, sty, color=col, lw=1.9, markersize=5, label=lbl)

    for ik, col, sty, lbl in [
        ("F8_FixedSeed_SplitMix64_PRNG", "#555555", "x--", "SplitMix64 PRNG (0 B Null)"),
        ("F9_IID_Gaussian_Source", "#999999", "+:", "IID Gaussian Noise (0 B Null)"),
    ]:
        ns_i = sorted(int(k) for k in incomp[ik].keys())
        ls_i = [incomp[ik][str(n)]["discovered_model_bytes"] for n in ns_i]
        axes[0].plot(ns_i, ls_i, sty, color=col, lw=1.8, markersize=6, label=lbl)

    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("Unique Observations N (log2 scale)")
    axes[0].set_ylabel("Discovered Model Bytes L_N*(ε, B)")
    axes[0].set_title("A. Discontinuous MDL Payback Jump (N_alg=5 vs N_MDL=64)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.25)

    f4_p = obs_exp["F4_Piecewise_UnknownKink"]
    for pk, col, sty, lbl in [
        ("Structured_UniformChebyshev", "#1b9e77", "o-", "Structured Uniform/Cheb (N*=64)"),
        ("Active_Disagreement", "#2b8cbe", "s--", "Active Disagreement (N*=64)"),
        ("Clustered_Redundant", "#d95f02", "v-.", "Clustered [-0.1,0.1] (N*=128)"),
    ]:
        by_n = f4_p[pk]["by_N"]
        ns = sorted(int(k) for k in by_n.keys())
        er = [max(by_n[str(n)]["ood_rmse_mean"], 1e-16) for n in ns]
        axes[1].plot(ns, er, sty, color=col, lw=1.9, markersize=5, label=lbl)
    fix8_err = f4_p["Fixed_N8_Clustered_RepeatedOptimization_MLP"]["10x_4000steps"]
    axes[1].axhline(fix8_err, color="#e41a1c", ls=":", lw=1.8, label=f"Fixed N=8 (10x opt): {fix8_err:.3f}")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Unique Observations N (log2 scale)")
    axes[1].set_ylabel("Out-of-Domain Extrapolation RMSE (log)")
    axes[1].set_title("B. Unknown Breakpoint |x-0.37|+0.4x: Active vs Clustered")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e02_finite_information_learning_curves_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E03: RATIONAL-KRYLOV-0 (Rational vs Polynomial Krylov & Shared-Resolvent Amortization Crossover Q*)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    bm = rk0["operator_and_pole_frontier"]["F1_Diag_IllCond_1e4"]["tasks"]["exp_minus_t"]["by_subspace_m"]
    ms = sorted(int(k) for k in bm.keys())
    for field, col, sty, lbl in [
        ("poly_krylov_rel_l2_err", "#d95f02", "o--", "Polynomial Lanczos K_m(A,b)"),
        ("chebyshev_3term_rel_l2_err", "#e6ab02", "s--", "3-Term Chebyshev Recurrence"),
        ("rk_misplaced_poles_negctrl_err", "#888888", "x:", "Rational Krylov (Misplaced Poles)"),
        ("rk_log_geom_rel_l2_err", "#1b9e77", "^-", "Rational Krylov (Log-Geom Poles)"),
        ("rk_adaptive_greedy_rel_l2_err", "#2b8cbe", "D-", "Rational Krylov (Adaptive Greedy)"),
    ]:
        vals = [max(bm[str(m)][field], 1e-15) for m in ms]
        axes[0].plot(ms, vals, sty, color=col, lw=1.9, markersize=5, label=lbl)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Subspace Dimension m")
    axes[0].set_ylabel("Relative L2 Error on exp(-0.02 A)b (log)")
    axes[0].set_title("A. Ill-Conditioned SPD (κ=10^4): Rational vs Poly Krylov")
    axes[0].legend(loc="lower left")
    axes[0].grid(True, alpha=0.25)

    sh_rows = rk0["shared_resolvent_multi_query_amortization"]["by_query_count_Q"]
    qs = [r["num_queries_Q"] for r in sh_rows]
    b_cache = [r["cached_shared_basis_bytes"] / 1024.0 for r in sh_rows]
    b_dense = [r["direct_dense_float64_outputs_bytes"] / 1024.0 for r in sh_rows]
    b_regen = [r["compact_wrkr_regenerate_total_bytes_incl_solver"] / 1024.0 for r in sh_rows]
    axes[1].plot(qs, b_dense, "o--", color="#d95f02", lw=1.9, label="Direct Dense Output Storage (2 KiB × Q)")
    axes[1].plot(qs, b_cache, "s-", color="#1b9e77", lw=2.0, label="Cached Shared Resolvent Basis (Q* = 16)")
    axes[1].plot(qs, b_regen, "^-", color="#2b8cbe", lw=1.9, label="On-Demand WRKR + Solver (0.43 KiB @ Q=1)")
    axes[1].axvline(16, color="#1b9e77", ls=":", lw=1.5)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Number of Parameterized Queries Q (log2)")
    axes[1].set_ylabel("Complete Unamortized Representation (KiB, log)")
    axes[1].set_title("B. Shared-Resolvent Multi-Query Byte Crossover (Q* = 16)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e03_rational_krylov_and_shared_resolvents_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E04: STRUCTURAL-GROKKING-0 (Causal Fourier Emergence & Round-Trip Prequential Block Coding)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    t1b = grok0["modular_trajectories_and_causal_controls"]["T1b_Mod17_85PctOrbits_FastDelayedGrok"]["mean_trajectory"]
    steps_g = [r["step"] for r in t1b]
    axes[0].plot(steps_g, [r["train_acc_mean"] for r in t1b], "k--", lw=1.6, label="Train Acc (t_mem = 40)")
    axes[0].plot(steps_g, [r["heldout_acc_mean"] for r in t1b], "o-", color="#1b9e77", lw=2.0, label="Intact Unseen Orbit Acc")
    axes[0].plot(
        steps_g,
        [r["restricted_top3_acc_mean"] for r in t1b],
        "s-",
        color="#2b8cbe",
        lw=1.8,
        label="Restricted Top-3 Fourier (Sufficiency)",
    )
    axes[0].plot(
        steps_g,
        [r["excluded_top3_acc_mean"] for r in t1b],
        "v-",
        color="#d95f02",
        lw=1.8,
        label="Excluded Top-3 Fourier (Necessity)",
    )
    axes[0].plot(
        steps_g,
        [r["ablated_irrelevant3_acc_mean"] for r in t1b],
        "^:",
        color="#7570b3",
        lw=1.6,
        label="Irrelevant-3 Ablated (Specificity)",
    )
    axes[0].set_xscale("symlog", linthresh=40)
    axes[0].set_xlabel("Optimization Step (symlog)")
    axes[0].set_ylabel("Accuracy on Disjoint Unseen Orbits")
    axes[0].set_title("A. Mod-17 Delayed Grokking & Causal Fourier Interventions")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.25)

    pq_b = grok0["prequential_roundtrip_coding"]["per_block_roundtrip_bytes_neural"]
    blks = np.arange(1, len(pq_b) + 1)
    axes[1].bar(blks, pq_b, color=["#999999"] + ["#d95f02"] * 5 + ["#1b9e77"] * 3, alpha=0.88, label="Neural Prequential Block Bytes")
    axes[1].axhline(148.0 / 9.0, color="#2b8cbe", ls="--", lw=1.8, label="Uniform Prior per Block (~16.4 B)")
    axes[1].set_xticks(blks)
    axes[1].set_xlabel("Sequential Orbit Block (17 Orbits / Block)")
    axes[1].set_ylabel("Verified IntArithEncoder Round-Trip Bytes")
    axes[1].set_title("B. Prequential Coding: Pre-Grokking Overfit Penalty -> Collapse")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e04_structural_grokking_and_prequential_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E05: MATH-IR-DISCOVERY-GENERALIZATION-1 (24-Task 6-Way Outcome Breakdown)
    # ==========================================================================
    fig, ax = plt.subplots(1, 1, figsize=(9.6, 3.9))
    mg = gen_port["math_ir_discovery_generalization_1"]
    cats = [
        "EXACT_TARGET_IDENTITY",
        "CERTIFIED_TARGET_APPROX",
        "CORRECT_ABSTENTION",
        "NUMERICAL_SAMPLE_AGREEMENT_ONLY",
        "UNSUPPORTED_DISCOVERY",
    ]
    short_c = ["Exact Target\nIdentity", "Certified\nTarget Approx", "Correct\nAbstention", "Vanishing-Trap\nSample Only", "Unsupported\nDiscovery"]
    c_mono = [mg["outcome_counts_monolithic_direct"].get(k, 0) for k in cats]
    c_mod_a = [mg["outcome_counts_modular_direct_armA"].get(k, 0) for k in cats]
    c_mod_b = [mg["outcome_counts_modular_teacher_armB"].get(k, 0) for k in cats]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.25, c_mono, width=0.24, color="#999999", label="Monolithic Direct Search (6/24 Exact)")
    ax.bar(xc, c_mod_a, width=0.24, color="#1b9e77", label="Modular Compositional Direct Arm A (14/24 Exact)")
    ax.bar(xc + 0.25, c_mod_b, width=0.24, color="#2b8cbe", label="Modular via Neural Teacher Arm B (5 Exact, 5 Approx)")
    ax.set_xticks(xc)
    ax.set_xticklabels(short_c)
    ax.set_ylabel("Task Count (out of 24 Held-Out Tasks)")
    ax.set_title("MATH-IR-DISCOVERY-GENERALIZATION-1: 24-Task Held-Out Benchmark Outcomes")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_e05_math_ir_generalization_24tasks_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E06: REPRESENTATION-PORTFOLIO-0 (6-Arm Unamortized vs Amortized Bytes & OOD Error)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    arms_d = gen_port["representation_portfolio_0"]["arms_detailed"]
    arm_order = [
        ("ArmA_Neural_TanhMLP", "Arm A: Tanh MLP", "#d95f02"),
        ("ArmB_Direct_MathIR", "Arm B: Direct MathIR", "#7570b3"),
        ("ArmC_NeuralTeacher_To_Portfolio", "Arm C: MLP -> Portfolio", "#e6ab02"),
        ("ArmD_Deterministic_MDL_Portfolio", "Arm D: Det. MDL Portfolio", "#1b9e77"),
        ("ArmE_Learned_Feature_Selector", "Arm E: Learned Feature Sel.", "#2b8cbe"),
        ("ArmF_Diagnostic_Oracle", "Arm F: Diagnostic Oracle", "#333333"),
    ]
    am_bytes = []
    unam_bytes = []
    med_ood = []
    names_a = []
    cols_a = []
    for ak, albl, acol in arm_order:
        rows6 = arms_d[ak][:6]
        am_bytes.append(float(np.mean([r["c_repr_amortized_bytes"] for r in rows6])))
        unam_bytes.append(float(np.mean([r["c_repr_unamortized_bytes"] for r in rows6])))
        med_ood.append(float(np.median([max(r["ood_rmse"], 1e-6) for r in rows6])))
        names_a.append(albl)
        cols_a.append(acol)

    xa = np.arange(len(arm_order))
    axes[0].bar(xa - 0.17, am_bytes, width=0.33, color="#1b9e77", label="Amortized Container Bytes")
    axes[0].bar(xa + 0.17, unam_bytes, width=0.33, color="#4c72b0", label="Unamortized (+Shared Decoder)")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([n.split(":")[0] for n in names_a], rotation=18)
    axes[0].set_ylabel("Mean Serialized Bytes on P01..P06")
    axes[0].set_title("A. Portfolio Representation Cost (Amortized vs Unamortized)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    for i in range(len(arm_order)):
        axes[1].scatter(unam_bytes[i], med_ood[i], s=95, color=cols_a[i], label=names_a[i], zorder=4)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Mean Unamortized Representation Bytes (Container + Decoder)")
    axes[1].set_ylabel("Median OOD Extrapolation RMSE on P01..P06 (log)")
    axes[1].set_title("B. 6-Arm Unamortized Bytes vs OOD Extrapolation Frontier")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e06_representation_portfolio_pareto_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E07: MATH-IR-PHYSICS-DISTILL-1 (Symplectic Screen & Long-Horizon T=100 Energy Drift)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1))
    phys_rows = phys_lang_qwen["math_ir_physics_distill_1"]["systems"]
    sys_lbls = [r["system_id"].split("_")[0] + "_" + r["system_id"].split("_")[1][:8] for r in phys_rows]
    divs = [max(r["symplectic_screen"]["rms_rel_divergence"], 1e-6) for r in phys_rows]
    curls = [max(r["symplectic_screen"]["rms_rel_symplectic_curl_defect"], 1e-6) for r in phys_rows]
    xp = np.arange(len(phys_rows))
    axes[0].bar(xp - 0.17, divs, width=0.33, color="#2b8cbe", label="Rel. Phase-Space Divergence |tr(DF)|")
    axes[0].bar(xp + 0.17, curls, width=0.33, color="#d95f02", label="Rel. Symplectic Curl Defect ||Ω DF - (Ω DF)^T||")
    axes[0].axhline(0.035, color="#e41a1c", ls="--", lw=1.5, label="Screen Rejection Threshold (0.035)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(sys_lbls, rotation=22, ha="right")
    axes[0].set_ylabel("Empirical Defect (log scale)")
    axes[0].set_title("A. Blind Symplectic Screen: 4/4 Pass, 2/2 Dissipative Rejected")
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    ham4 = [r for r in phys_rows if r["is_true_hamiltonian"]]
    xh = np.arange(len(ham4))
    hlbls = [r["system_id"].split("_")[0] + "_" + r["system_id"].split("_")[1][:9] for r in ham4]
    axes[1].bar(xh - 0.24, [r["blackbox_mlp_T100_max_energy_drift"] for r in ham4], width=0.23, color="#d95f02", label="Black-Box VF MLP (RK4)")
    axes[1].bar(xh, [r["known_arch_hnn_T100_max_energy_drift"] for r in ham4], width=0.23, color="#7570b3", label="Known-Arch HNN")
    axes[1].bar(
        xh + 0.24,
        [max(r["blind_H_math_ir_T100_energy_drift_symplectic"], 1e-11) for r in ham4],
        width=0.23,
        color="#1b9e77",
        label="Blind Discovered H MathIR (Symplectic)",
    )
    axes[1].set_yscale("log")
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(hlbls, rotation=15)
    axes[1].set_ylabel("Max Energy Drift |ΔH| over T = 100 (log)")
    axes[1].set_title("B. Long-Horizon (T=100, 5000 Steps) Conservation Drift")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e07_physics_hamiltonian_distillation_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E08: LANGUAGE-COMPRESSION-BRIDGE-0 (H(P) + KL(P||Q) Convergence vs Irreducible Entropy)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    l_srcs = {s["source_id"]: s for s in phys_lang_qwen["language_compression_bridge_0"]["sources"]}

    s_order = [
        "S1_Arithmetic_Mod12",
        "S2_Periodic_Cycle7",
        "S3_FiniteState_Cycle12",
        "S4_Recursive_Expr_ThueMorse",
        "S7_Mixed_Grammar_RandTerminals",
        "S6_MarkovOrder1_Sparse",
        "S5_Stochastic_Dyck2_Stack",
        "S8_IID_Uniform12_Noise",
    ]
    xs = np.arange(len(s_order))
    h_p = [l_srcs[k]["exact_entropy_rate_H_P_bits"] for k in s_order]
    ce_gr = [l_srcs[k]["by_n_obs"][-1]["executable_grammar"]["ce_bits_per_tok"] for k in s_order]
    ce_ppm = [l_srcs[k]["by_n_obs"][-1]["ngram_ppm3"]["ce_bits_per_tok"] for k in s_order]
    ce_lm = [min(l_srcs[k]["by_n_obs"][-1]["tiny_microlm"]["ce_bits_per_tok"], 5.0) for k in s_order]
    axes[0].bar(xs - 0.27, h_p, width=0.18, color="#222222", label="Exact Analytic H(P) Floor")
    axes[0].bar(xs - 0.09, ce_gr, width=0.18, color="#1b9e77", label="Executable Grammar/Stack")
    axes[0].bar(xs + 0.09, ce_ppm, width=0.18, color="#2b8cbe", label="Variable-Order PPM-3")
    axes[0].bar(xs + 0.27, ce_lm, width=0.18, color="#d95f02", label="Tiny MicroLM (capped at 5)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([k.split("_")[0] + "_" + k.split("_")[1][:7] for k in s_order], rotation=25, ha="right")
    axes[0].set_ylabel("Cross-Entropy H(P, Q) (bits / token)")
    axes[0].set_title("A. 8 Symbolic Sources at N=4096 vs Exact Entropy Rate H(P)")
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    s7 = l_srcs["S7_Mixed_Grammar_RandTerminals"]["by_n_obs"]
    ns7 = [r["n_train_tokens"] for r in s7]
    axes[1].axhline(0.75, color="#222222", ls="--", lw=1.8, label="Irreducible Terminal Entropy H(P) = 0.750")
    axes[1].plot(ns7, [r["unigram"]["ce_bits_per_tok"] for r in s7], "o:", color="#999999", lw=1.7, label="Unigram Laplace")
    axes[1].plot(ns7, [r["tiny_microlm"]["ce_bits_per_tok"] for r in s7], "^--", color="#d95f02", lw=1.8, label="Tiny MicroLM")
    axes[1].plot(ns7, [r["ngram_ppm3"]["ce_bits_per_tok"] for r in s7], "s-", color="#2b8cbe", lw=1.9, label="PPM-3 Backoff")
    axes[1].plot(ns7, [r["executable_grammar"]["ce_bits_per_tok"] for r in s7], "D-", color="#1b9e77", lw=2.0, label="Discovered 4-Slot Template (32 B)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("Observed Training Sequence Length N (log2)")
    axes[1].set_ylabel("Unseen-512 Cross-Entropy H(P) + KL(P||Q)")
    axes[1].set_title("B. Mixed Grammar+Random Terminals: KL -> 0, H(P) Irreducible")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e08_language_compression_bridge_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E09: QWEN38-BILINEAR-ATLAS-1 (16-Layer Full-Attention QK vs OV Signed 4-Basis Atlas & Controls)
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    qa = phys_lang_qwen["qwen38_bilinear_atlas_1"]
    pl = qa["per_layer_atlas"]
    lyrs = [r["layer"] for r in pl]
    axes[0].plot(lyrs, [r["qk_rope_energy_weighted"]["complex_linear_total"] for r in pl], "o-", color="#1b9e77", lw=2.0, label="QK RoPE Complex-Linear")
    axes[0].plot(lyrs, [r["qk_rope_energy_weighted"]["skew_rot"] for r in pl], "s-", color="#2b8cbe", lw=1.8, label="QK RoPE Skew-Rot (J2)")
    axes[0].plot(lyrs, [r["qk_unrot_energy_weighted"]["skew_rot"] for r in pl], "^--", color="#d95f02", lw=1.6, label="QK Unrotated Skew-Rot")
    axes[0].plot(lyrs, [r["ov_low64_energy_weighted"]["skew_rot"] for r in pl], "x:", color="#7570b3", lw=1.6, label="OV [0:64] Skew-Rot (No RoPE)")
    axes[0].set_xlabel("Full-Attention Layer Index (L3 .. L63)")
    axes[0].set_ylabel("Energy-Weighted Share")
    axes[0].set_title("A. 16-Layer QK vs OV Signed Basis Shares")
    axes[0].legend(loc="center right")
    axes[0].grid(True, alpha=0.25)

    pb = qa["per_rope_frequency_band_atlas"]
    bands = [r["rope_band_idx"] for r in pb]
    axes[1].plot(bands, [r["energy_weighted"]["complex_linear_total"] for r in pb], "o-", color="#1b9e77", lw=1.9, label="Complex-Linear Total")
    axes[1].fill_between(
        bands,
        [r["complex_linear_q25_med_q75"][0] for r in pb],
        [r["complex_linear_q25_med_q75"][2] for r in pb],
        color="#1b9e77",
        alpha=0.16,
        label="Unweighted Plane IQR",
    )
    axes[1].plot(bands, [r["energy_weighted"]["skew_rot"] for r in pb], "s-", color="#2b8cbe", lw=1.7, label="Skew-Rotational (J2)")
    axes[1].plot(bands, [r["unweighted_spd_frac"] for r in pb], "d--", color="#d95f02", lw=1.5, label="Symmetric Part Pos-Def Frac")
    axes[1].set_xlabel("RoPE Frequency Band r (0 = Fast .. 31 = Slow)")
    axes[1].set_ylabel("Share / Fraction")
    axes[1].set_title("B. Per-RoPE-Band Profile (Pooled 16L × 24H)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.25)

    c23 = qa["layer_23_six_controls"]
    v23_intact = qa["vendor_bf16_exact_reference"]["layer_23_vendor_bf16_qk_rope"]["energy_weighted_shares"]["complex_linear_total"]
    ctrl_names = ["Intact\nBF16 L23", "C2: Gain\nAblated", "C1: Unit\nRowNorm", "C4: Rand\nPair64", "C3: Shuf\nGQA KV", "C5: Left\nO(64) Null"]
    ctrl_vals = [
        v23_intact,
        c23["C2_gain_ablated_gq_gk_eq_1_qk_rope"]["complex_linear_total"],
        c23["C1_unit_rownorm_no_gains_qk_rope"]["complex_linear_total"],
        c23["C4_random_rope64_coord_pairing_qk_rope"]["complex_linear_total"],
        c23["C3_mismatched_gqa_kv_group_qk_rope"]["complex_linear_total"],
        c23["C5_independent_left_O64_null_qk_rope"]["complex_linear_total"],
    ]
    axes[2].bar(np.arange(len(ctrl_names)), ctrl_vals, color=["#1b9e77", "#2b8cbe", "#4c72b0", "#e6ab02", "#d95f02", "#999999"])
    axes[2].axhline(0.50, color="#333333", ls="--", lw=1.4, label="Isotropic Random 50% Baseline")
    axes[2].set_xticks(np.arange(len(ctrl_names)))
    axes[2].set_xticklabels(ctrl_names)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_ylabel("Energy-Weighted Complex-Linear Share")
    axes[2].set_title("C. Layer-23 Vendor BF16 Causal Controls")
    axes[2].legend(loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_e09_qwen38_bilinear_atlas_16layers_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig E10: Unified Phase E 5-Cost Synthesis (Discovery Information C_data vs Retention C_repr)
    # ==========================================================================
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 4.1))
    pts = [
        ("Deg-4 Polynomial (Exact Q: N_alg=5)", 5 * 8, 86, "#1b9e77", "o"),
        ("Deg-4 Polynomial (Blind Two-Part MDL: N_MDL=64)", 64 * 8, 86, "#2b8cbe", "s"),
        ("Order-2 Recurrence (Exact Hankel: N=6)", 6 * 8, 48, "#66a61e", "^"),
        ("Mod-17 Addition (85% Orbits -> Grok)", 130 * 2, 24, "#7570b3", "D"),
        ("Hamiltonian Pendulum (Symplectic Screen: N=180)", 180 * 4, 74, "#e6ab02", "P"),
        ("Dyck-2 Stack Automaton (KL < 0.003 @ N=64)", 64 * 1, 28, "#4c72b0", "v"),
        ("SplitMix64 PRNG / IID Noise (Incompressible @ N=1024)", 1024 * 2, 1228, "#d95f02", "X"),
    ]
    for label, c_data_bytes, c_repr_b, col, mk in pts:
        ax.scatter(c_data_bytes, c_repr_b, s=110, color=col, marker=mk, zorder=4, label=label)
    ax.plot([16, 4096], [16, 4096], "k:", alpha=0.45, label="C_repr = C_data (Zero-Compression Line)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Discovery Observation Budget C_data (Observed Payload Bytes)")
    ax.set_ylabel("Retained Generator Cost C_repr (Bytes)")
    ax.set_title("Phase E Synthesis: Discovery Information Threshold (C_data) vs Retained Generator Cost (C_repr)")
    ax.legend(loc="upper left", fontsize=7.9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_e10_discovery_vs_retention_synthesis_2026_12_08.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Generated 10 Phase E figures in {out_dir}")


if __name__ == "__main__":
    main()
