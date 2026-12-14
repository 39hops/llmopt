"""Generate the 6 multi-panel publication figures for Phase O directly from the 6 committed
JSON receipts under `logs/research_2026_12_14o/`.

Usage:
    .venv/bin/python scripts/gen_phase_o_figures.py --out-dir <artifact-or-output-dir>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_14o"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def gen_fig_o01(r1: dict[str, Any], r2: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), constrained_layout=True)

    # Panel A: Ambient vs Reduced HPT Reconciliation (`dim C = 92 -> dim H = 8`, 32 queries)
    ax = axes[0]
    hpt = r1["hpt_ambient_vs_reduced_reconciliation_1"]
    labels = ["Full Ambient\nRREF (92-D)", "Dense Ambient\nBPL Transfer", "Sparse Ambient\nBPL Transfer", "Pre-Projected\nReduced (8-D)"]
    vals = [
        hpt["full_ambient_rref_32queries_ms"],
        hpt["class_C_dense_ambient_bpl_transfer_32queries_ms"],
        hpt["class_B_sparse_ambient_bpl_transfer_32queries_ms"],
        hpt["class_A_preprojected_reduced_coord_32queries_ms"],
    ]
    colors = ["#4c566a", "#bf616a", "#2e8b57", "#1f77b4"]
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    ax.set_yscale("log")
    ax.set_ylabel("32-Query Exact-Q Wall Time (ms, log)")
    ax.set_title("A. HPT Ambient vs Reduced Cost (§3.5)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.1, max(vals) * 3.2)

    # Panel B: Hardened WCRT\x01 Modulo-3 Standalone Replay & 12 Adversarial Mutations
    ax = axes[1]
    m3 = r1["hardened_mod3_qualification_1"]
    cats = ["Cone Pairs\n(/100)", "G_72 Orbits", "R^5 Ray-Free\nCones (/10)", "Lean 4\nTheorems", "Adversarial\nMuts Rejected"]
    c_vals = [
        m3["cone_pairs_verified"] / 100.0,
        m3["orbits_verified"],
        m3["direct_R5_ray_free_stage1_farkas"]["direct_R5_caratheodory_farkas_verified"] / 10.0,
        r1["lean_158_verification"]["cumulative_theorems_checked"],
        m3["adversarial_mutations_rejected"],
    ]
    bars2 = ax.bar(cats, c_vals, color=["#3b6998", "#5e81ac", "#2e8b57", "#6a5acd", "#d08770"], width=0.58)
    raw_lbls = [
        f"{m3['cone_pairs_verified']}",
        f"{m3['orbits_verified']}",
        f"{m3['direct_R5_ray_free_stage1_farkas']['direct_R5_caratheodory_farkas_verified']}/1056",
        "158/158",
        "12/12",
    ]
    for b, lbl in zip(bars2, raw_lbls):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 7, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Verified Count (scaled where noted)")
    ax.set_title("B. Hardened Mod-3 & 158/158 Lean (§3.1, §33)")
    ax.set_ylim(0, max(c_vals) * 1.18)

    # Panel C: Compiled C++23 Exact Accumulator Qualification
    ax = axes[2]
    benches = {b["fixture"]: b for b in r2["compiled_exact_accumulator_qualification_1"]["benchmarks"]}
    q_lat = benches["Qwen38_L23_v_proj_K5120"]["latency_us"]
    k_lat = benches["Kimi_K3_L43_LatentDown_K7168"]["latency_us"]
    methods = ["cblas_sdot", "compiled_fma_dot2", "prevalidated_int128", "stack_kulisch_640b", "axiom_cpp23_bigint", "python_kulisch_dyadic"]
    m_names = ["Accelerate\nsdot", "Compiled\nFMA Dot2", "Pre-Check\n__int128", "Stack 640b\nKulisch RNE", "axiom C++23\nax::bigint", "Python\nKulisch"]
    x_pos = np.arange(len(methods))
    w = 0.36
    ax.bar(x_pos - w / 2, [q_lat[m] for m in methods], w, label="Qwen3.8 L23 (K=5120)", color="#1f77b4")
    ax.bar(x_pos + w / 2, [k_lat[m] for m in methods], w, label="Kimi-K3 L43 (K=7168)", color="#ff7f0e")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_names, fontsize=7.8)
    ax.set_ylabel("Latency per Dot Product (us, log)")
    ax.set_title("C. Compiled C++23 Exact Accumulators (§7)")
    ax.legend(loc="upper left")

    out = out_dir / "fig_o01_general_bpl_mod3_hardened_and_compiled_exact_acc_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def gen_fig_o02(r2: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), constrained_layout=True)

    # Panel A: Global 248,077-Vocab Certified Logit Margin Escalation
    ax = axes[0]
    lm = r2["certified_logit_margin_escalation_0"]
    up = lm["upstream_hidden_state_perturbation_conditioning"]
    etas = [f"eta={r['hidden_state_l2_error_bound_eta']:.0e}" if r["hidden_state_l2_error_bound_eta"] > 0 else "eta=0\n(Stored h_t)" for r in up]
    certs = [r["uniquely_certified_tokens_out_of_402"] for r in up]
    bars = ax.bar(etas, certs, color=["#2e8b57", "#3b6998", "#5e81ac", "#81a1c1"], width=0.55)
    ax.axhline(402, color="#bf616a", linestyle="--", linewidth=1.1, label="Total Held-Out Tokens (402)")
    for b, c in zip(bars, certs):
        ax.text(b.get_x() + b.get_width() / 2, c + 3, f"{c}/402", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 440)
    ax.set_ylabel("Uniquely Certified Global Argmax Tokens")
    ax.set_title("A. Global 248,077-Vocab Argmax Cert (§9)")
    ax.legend(loc="lower right")

    # Panel B: Optimal-Decoding Weight-Bit Monotonicity & FMA vs Starved BF16
    ax = axes[1]
    ja = r2["joint_weight_rank_accumulator_allocation_0"]
    bits = [3, 4, 5, 6, 8, 16]
    errs = [max(e, 1e-6) for e in ja["weight_bit_ladder_errors_fp64"]]
    ax.plot(bits, errs, marker="o", linewidth=2.0, color="#1f77b4", label="Exact FP64 Accumulator")
    fma_e = ja["modern_bf16_mul_fp32_fma_vs_bf16_seq_starvation"]["bf16_mul_fp32_fma_rel_err"]
    seq_e = ja["modern_bf16_mul_fp32_fma_vs_bf16_seq_starvation"]["bf16_seq_starved_rel_err"]
    ax.axhline(fma_e, color="#2e8b57", linestyle="--", label=f"16b BF16->FP32 FMA ({fma_e:.4f})")
    ax.axhline(seq_e, color="#bf616a", linestyle=":", linewidth=1.8, label=f"16b Starved BF16 Seq ({seq_e:.4f})")
    ax.set_yscale("log")
    ax.set_xlabel("Weight Bit-Width (b_W)")
    ax.set_ylabel("Relative Task Error (log)")
    ax.set_title("B. Weight-Bit Monotonicity & FMA Floor (§10)")
    ax.legend(loc="upper right")

    # Panel C: Precision-Convergence Structural Diagnostics (24..1024 bits)
    ax = axes[2]
    pd = r2["precision_convergence_structural_diagnostics_0"]
    precs = pd["precisions_bits"]
    styles = [
        ("B_fixed_stored_bf16_rope_defect_plateau", "B: Stored BF16 RoPE Floor", "#bf616a", "s"),
        ("D_algorithmic_4term_taylor_floor", "D: 4-Term Taylor Floor", "#d08770", "^"),
        ("C_resynthesized_exact_so2_commutator", "C: Exact SO(2) Commutator", "#2e8b57", "o"),
        ("E_hilbert_8x8_linear_solve_err", "E: 8x8 Hilbert Linear Solve", "#1f77b4", "d"),
    ]
    case_map = {c["case"]: c["errors_by_prec_24_to_1024"] for c in pd["cases"]}
    for key, lbl, col, mk in styles:
        ys = [math.log10(max(v, 1e-315)) for v in case_map[key]]
        ax.plot(precs, ys, marker=mk, linewidth=1.8, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(precs)
    ax.set_xticklabels([str(p) for p in precs])
    ax.set_xlabel("Working Precision p (bits, log2)")
    ax.set_ylabel("log10(Error)")
    ax.set_title("C. Precision-Convergence Diagnostics (§11)")
    ax.legend(loc="lower left")

    out = out_dir / "fig_o02_global_248k_logit_margins_joint_alloc_and_interval_hd_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def gen_fig_o03(r3: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.0), constrained_layout=True)

    # Panel A: 14 Workloads True Error vs Prospective Certified Bound
    ax = axes[0]
    wls = r3["certified_adaptive_engine_and_residual_runtime_1"]["workloads"]
    xs = np.arange(len(wls))
    true_e = [math.log10(max(w["true_external_error"], 1e-18)) for w in wls]
    cert_b = [math.log10(max(w["prospective_certified_bound"], 1e-18)) for w in wls]
    ax.plot(xs, cert_b, marker="s", linewidth=1.8, color="#1f77b4", label="Prospective Certified Bound")
    ax.plot(xs, true_e, marker="o", linestyle="--", linewidth=1.5, color="#2e8b57", label="True External Oracle Error")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"W{i+1:02d}" for i in range(len(wls))], rotation=45)
    ax.set_ylabel("log10(Error) (floor at -18 for exact 0)")
    ax.set_title("A. Flagship A Engine Soundness (14/14 Actions)")
    ax.legend(loc="upper right")

    # Panel B: Practical Terminal Resistor Network Reduction (N=64, 256, 625)
    ax = axes[1]
    gl = r3["practical_terminal_network_reduction_0"]["grid_ladder"]
    ns = [f"N={g['nodes_N']}\n(|T|={g['terminals_T']})" for g in gl]
    xp = np.arange(len(gl))
    w = 0.27
    ax.bar(xp - w, [g["full_solve_64q_ms"] for g in gl], w, label="Full Solve (64q)", color="#4c566a")
    ax.bar(xp, [g["schur_one_time_build_ms"] + g["schur_64q_eval_only_ms"] for g in gl], w, label="Kron/Schur Build+64q", color="#1f77b4")
    ax.bar(xp + w, [g["schur_64q_eval_only_ms"] * 100.0 for g in gl], w, label="Kron/Schur 64q Eval (x100)", color="#2e8b57")
    ax.set_yscale("log")
    ax.set_xticks(xp)
    ax.set_xticklabels(ns)
    ax.set_ylabel("Wall Time (ms, log)")
    ax.set_title("B. Resistor Network Kron/Schur (§6)")
    ax.legend(loc="upper left")

    # Panel C: Dynamic 4-Hole Punctured Mesh HPT vs Ambient RREF & Top-SVD Control
    ax = axes[2]
    mh = r3["homological_perturbation_practical_mesh_1"]
    cats = ["Ambient RREF\n16 Edits (ms)", "Ambient BPL\n16 Edits (ms)", "5-Step Morse\nRebuilds (ms)", "Hodge L_1\nTrue Holes", "Top-8 SVD\nRetained Holes"]
    vals = [
        mh["full_ambient_exact_q_rref_16_edits_ms"],
        mh["ambient_bpl_16_hole_sealing_edits_ms"],
        mh["dynamic_dimension_changing_5step_morse_rebuilds"]["rebuild_5steps_ms"],
        float(mh["hodge_l1_true_beta1_zero_modes"]),
        float(mh["top8_svd_retained_beta1_zero_modes"]) + 0.08,
    ]
    bars = ax.bar(cats, vals, color=["#4c566a", "#2e8b57", "#5e81ac", "#6a5acd", "#bf616a"], width=0.56)
    lbls = [
        f"{mh['full_ambient_exact_q_rref_16_edits_ms']:.1f} ms",
        f"{mh['ambient_bpl_16_hole_sealing_edits_ms']:.1f} ms",
        f"{mh['dynamic_dimension_changing_5step_morse_rebuilds']['rebuild_5steps_ms']:.1f} ms",
        "4 / 4",
        "0 / 4",
    ]
    for b, lb in zip(bars, lbls):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, lb, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Milliseconds or Retained Hole Count")
    ax.set_title("C. 4-Hole Surface Mesh HPT vs SVD (§26)")
    ax.set_ylim(0, max(vals) * 1.18)

    out = out_dir / "fig_o03_certified_adaptive_engine_resistor_schur_and_mesh_hpt_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def gen_fig_o04(r4: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.0), constrained_layout=True)

    # Panel A: Conditional Information Repair across 8 Qwen3.8 L23 Mechanisms
    ax = axes[0]
    mechs = r4["conditional_information_repair_0"]["part_b_qwen38_l23_8_mechanisms"]
    short = ["S0:Base", "S1:+5thBit", "S2:TaskWRPR", "S3:FrobSVD", "S4:SparseK", "S5:Blk32", "S6:Redund", "S7:ker(C)"]
    kibs = [m["side_bytes"] / 1024.0 for m in mechs]
    bits_rec = [m["I_YS_given_Z_recovered_bits"] for m in mechs]
    cols = ["#4c566a", "#1f77b4", "#2e8b57", "#ff7f0e", "#d08770", "#5e81ac", "#b48ead", "#bf616a"]
    offsets = [(0, -13), (4, 4), (4, 4), (4, 4), (4, 4), (4, 4), (6, 5), (4, 4)]
    for kb, br, lb, co, off in zip(kibs, bits_rec, short, cols, offsets):
        ax.scatter(kb, br, s=75, color=co, zorder=4)
        ax.annotate(lb, (kb, br), textcoords="offset points", xytext=off, fontsize=7.8)
    ax.set_xlabel("Side-Channel Cost C(S) (KiB)")
    ax.set_ylabel("Recovered I(Y; S | Z) (bits/token)")
    ax.set_title("A. Conditional Info Repair on Qwen L23 (§13)")
    ax.set_xlim(-1.5, max(kibs) * 1.24)
    ax.set_ylim(-6.5, max(bits_rec) * 1.16)

    # Panel B: Conditional Bit Utility & Mobius Synergy
    ax = axes[1]
    bs = r4["conditional_bit_utility_and_synergy_0"]
    xor_s = bs["xor_parity_synergy_vs_greedy"]
    wa_s = bs["weight_x_accumulator_cross_resource_synergy"]
    cats = ["XOR Greedy\n1-Bit (2b)", "XOR Mobius\n2-Bit (2b)", "Sign x MSB\nQwen L23", "W x Acc\nLin-MSE", "W x Acc\nInfo (bits)"]
    vals = [
        xor_s["greedy_1bit_2budget_mi_bits"],
        xor_s["synergy_aware_2budget_mi_bits"],
        bs["qwen38_l23_4bit_bitplane_mobius"]["sign_x_msb_pairwise_mobius_synergy"],
        wa_s["linear_mse_additive_noise_interaction"],
        wa_s["pairwise_mobius_synergy"],
    ]
    bars = ax.bar(cats, vals, color=["#bf616a", "#2e8b57", "#1f77b4", "#4c566a", "#6a5acd"], width=0.56)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.06, f"{v:+.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Predictive MI (bits) or Fidelity Utility")
    ax.set_title("B. Boolean Mobius Bit & Resource Synergy (§14)")
    ax.set_ylim(-0.15, max(vals) * 1.18)

    # Panel C: Sensitivity-Analyticity Dissociation & Larger-R Counterexample
    ax = axes[2]
    sa = r4["sensitivity_analyticity_and_gauge_radius_0"]
    ga = sa["gauge_analytic_radius_optimization_and_counterexample"]
    cats3 = ["RMSNorm\nJ_perp / J_par", "SiLU Hadamard\nR_had / R_id", "Hadamard Deg-6\nErr Reduction", "Ill-Cond 20x R\nW4 Err Worsen"]
    vals3 = [
        sa["rmsnorm_equal_radius_sensitivity_dissociation"]["tangential_over_radial_sensitivity_ratio_x"],
        sa["silu_equal_sensitivity_radius_anisotropy"]["hadamard_radius_expansion_x"],
        ga["orthogonal_hadamard_taylor_error_reduction_x"],
        ga["counterexample_error_worsening_factor_x"],
    ]
    bars3 = ax.bar(cats3, vals3, color=["#1f77b4", "#2e8b57", "#6a5acd", "#bf616a"], width=0.54)
    ax.set_yscale("log")
    for b, v in zip(bars3, vals3):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3, f"{v:.1f}x" if v < 1000 else f"{v:.1e}x", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Dimensionless Ratio (x, log scale)")
    ax.set_title("C. Sensitivity vs Analyticity & Gauge (§23–24)")
    ax.set_ylim(1.0, max(vals3) * 8.0)

    out = out_dir / "fig_o04_conditional_info_repair_bit_synergy_and_analytic_atlas_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def gen_fig_o05(r5: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    em = r5["shared_law_transformer_representation_emergence_0"]
    fams = [
        ("A_Isomorphic_DisjointAlphabet", "Fam A\nIsomorphic"),
        ("B_Shared_Quadratic_Intermediate", "Fam B\nShared Quad"),
        ("C_Unrelated_Linear_vs_Multiplicative", "Fam C\nUnrelated"),
        ("D_Conflicting_AntiAligned", "Fam D\nAnti-Aligned"),
    ]
    archs = [
        ("Separate_Transformers", "Separate", "#4c566a"),
        ("Joint_Dense", "Joint Dense", "#1f77b4"),
        ("Shared_Trunk_Dual_Head", "Shared Trunk", "#2e8b57"),
        ("Standard_FullDim_MoE", "Full-Dim MoE", "#ff7f0e"),
        ("Shared_Latent_MoE", "Latent MoE", "#6a5acd"),
    ]

    # Panel A: Cross-Task Subspace Overlap & Held-Out Eval Accuracy across 4 Families x 5 Transformer Arms
    ax = axes[0]
    xp = np.arange(len(fams))
    w = 0.15
    for idx, (ak, albl, col) in enumerate(archs):
        ys = [em["families"][fk][ak]["mean_cross_task_subspace_overlap"] for fk, _ in fams]
        ax.bar(xp + (idx - 2) * w, ys, w, label=albl, color=col)
    ax.set_xticks(xp)
    ax.set_xticklabels([fl for _, fl in fams])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Cross-Task Layer-1 Subspace Overlap")
    ax.set_title("A. Flagship B Emergent Subspace Sharing (§16)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4)

    # Panel B: Causal LatentMoE vs Standard Full-Dim MoE Inter-Expert Overlap
    ax = axes[1]
    fd_vals = [em["families"][fk]["Standard_FullDim_MoE"]["mean_moe_overlap_final_over_haar_x"] for fk, _ in fams]
    lt_vals = [em["families"][fk]["Shared_Latent_MoE"]["mean_moe_overlap_final_over_haar_x"] for fk, _ in fams]
    w2 = 0.34
    ax.bar(xp - w2 / 2, fd_vals, w2, label="Standard Full-Dim MoE", color="#ff7f0e")
    ax.bar(xp + w2 / 2, lt_vals, w2, label="Shared-Latent MoE", color="#6a5acd")
    ax.axhline(1.0, color="#4c566a", linestyle=":", label="Haar Random (1.0x)")
    ax.set_xticks(xp)
    ax.set_xticklabels([fl for _, fl in fams])
    ax.set_ylabel("Expert Subspace Overlap / Haar (x)")
    ax.set_title("B. Causal LatentMoE Redundancy Test (§16, §21)")
    ax.legend(loc="upper right")

    # Panel C: Ordered Optimizer Mobius Spectrum (Contract R1 vs Contract R2)
    ax = axes[2]
    om = r5["ordered_optimizer_mobius_and_operator_algebra_0"]
    e_r1 = om["ordered_optimizer_mobius_32subsets"]["contract_R1_order_l1_energies_k1_to_5"]
    e_r2 = om["ordered_optimizer_mobius_32subsets"]["contract_R2_order_l1_energies_k1_to_5"]
    ks = [1, 2, 3, 4, 5]
    xk = np.arange(len(ks))
    ax.bar(xk - 0.18, [max(e_r1[str(k)], 1e-8) for k in ks], 0.35, label="R1: Stateful AdamW Replay", color="#bf616a")
    ax.bar(xk + 0.18, [max(e_r2[str(k)], 1e-8) for k in ks], 0.35, label="R2: Frozen Vector Sum", color="#1f77b4")
    ax.set_yscale("log")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"Order k={k}" for k in ks])
    ax.set_ylabel("L1 Boolean Mobius Energy (log)")
    p_sp = om["chronological_24_permutations_order_sensitivity"]
    ax.set_title(f"C. Optimizer Mobius (24-Perm dR1={p_sp['contract_R1_stateful_adamw_loss_spread']:.4f})")
    ax.legend(loc="upper right")

    out = out_dir / "fig_o05_transformer_emergence_lab_latent_moe_and_opt_mobius_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def gen_fig_o06(r6: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    # Panel A: Compositional Gauge Orbit Optimization on Kimi-K3 KDA & MLA (G0..G6)
    ax = axes[0]
    fops = r6["compositional_gauge_orbit_optimization_0"]["factorized_operator_optimizations"]
    g_short = ["G0:Id", "G1:InfDiag", "G2:TaskDiag", "G3:Had128", "G4:Diag+Had", "G5:Perm", "G6:SVD_B"]
    xg = np.arange(len(g_short))
    ax.bar(xg - 0.18, [g["quantized_task_rel_err"] for g in fops[0]["gauges"][:7]], 0.35, label="Kimi-K3 L44 KDA (r=128)", color="#1f77b4")
    ax.bar(xg + 0.18, [g["quantized_task_rel_err"] for g in fops[1]["gauges"][:7]], 0.35, label="Kimi-K3 L43 MLA (r=512)", color="#2e8b57")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_short, rotation=30, ha="right")
    ax.set_ylabel("Cold WRPR\\x02 W4 Relative Error")
    ax.set_title("A. Compositional Gauge Orbit (§20, Adv G7=181.8)")
    ax.legend(loc="upper left")

    # Panel B: Compiled C++23 Packed-Nibble Factorized Repair Execution (T=1, 8, 64, 356)
    ax = axes[1]
    pk = r6["packed_factorized_repair_execution_2"]["batches"]
    ts = [f"T={b['T']}" for b in pk]
    xt = np.arange(len(pk))
    w = 0.21
    ax.bar(xt - 1.5 * w, [b["packed_w4_ms"] for b in pk], w, label="Packed W4 (2.79 MB)", color="#5e81ac")
    ax.bar(xt - 0.5 * w, [b["packed_wrpr_w4_r32_ms"] for b in pk], w, label="Packed WRPR (2.98 MB)", color="#2e8b57")
    ax.bar(xt + 0.5 * w, [b["packed_w5_ms"] for b in pk], w, label="Packed W5 (3.44 MB)", color="#ff7f0e")
    ax.bar(xt + 1.5 * w, [b["percall_dense_remat_plus_blas_ms"] for b in pk], w, label="Remat+BLAS (20.97 MB)", color="#bf616a")
    ax.set_yscale("log")
    ax.set_xticks(xt)
    ax.set_xticklabels(ts)
    ax.set_ylabel("Compiled C++23 Kernel Latency (ms, log)")
    ax.set_title("B. Packed-Nibble Factorized Execution (§22)")
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel C: Kimi-K3.1 DSA Indexer Top-32 Sparse Recall & Qwen Late Vendor BF16
    ax = axes[2]
    dsa_rows = [r for r in r6["qwen_late_kimi_dsa_and_matched_window_0"]["kimi_k31_dsa_indexer_activation_geometry"]["rows"] if "heavy_outlier" in r["probe_distribution"]]
    ql_rows = r6["qwen_late_kimi_dsa_and_matched_window_0"]["qwen38_vendor_bf16_l51_l63_late_layers"]["layers"]
    cats_c = [f"K3.1 L{r['layer']}\nDSA Top32" for r in dsa_rows] + [f"Qwen L{r['layer']}\n1-Err" for r in ql_rows]
    xc = np.arange(len(cats_c))
    base_v = [r["top32_recall_direct_w4"] for r in dsa_rows] + [1.0 - r["v_to_o_composed_rel_err"]["w4"] for r in ql_rows]
    imp_v = [r["top32_recall_hadamard128_w4"] for r in dsa_rows] + [1.0 - r["v_to_o_composed_rel_err"]["wrpr_w4_r32"] for r in ql_rows]
    ax.bar(xc - 0.18, base_v, 0.35, label="Direct W4 Base", color="#4c566a")
    ax.bar(xc + 0.18, imp_v, 0.35, label="Had128+W4 (DSA) / WRPR (Qwen)", color="#2e8b57")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=7.8)
    ax.set_ylim(0.80, 0.98)
    ax.set_ylabel("Top-32 Recall (DSA) or 1 - RelErr (Qwen Late)")
    m5 = r6["mod5_stage1_batched_farkas_screen_1"]
    ax.set_title(f"C. Kimi DSA & Qwen L51-63 (Mod-5: {m5['stage1_4quad_closed_orbits']}/1200)")
    ax.legend(loc="lower left", fontsize=7.6)

    out = out_dir / "fig_o06_compositional_gauge_packed_exec_kimi_dsa_and_mod5_2026_12_14.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase O 6 multi-panel figures from committed receipts.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RECEIPT_DIR / "figures",
        help="Target directory for rendered PNG figures.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _setup_style()
    r1 = _load("phase_o_reconciliation0_general_bpl1_mod3_hardened1_and_lean158.json")
    r2 = _load("compiled_exact_acc1_selective_esc0_logit_margins0_joint_alloc0_and_crt0.json")
    r3 = _load("certified_adaptive_engine0_residual_runtime1_resistor_schur0_and_mesh_hpt1.json")
    r4 = _load("conditional_info_repair0_bit_synergy0_hier_budget0_blackbox1_and_analytic0.json")
    r5 = _load("transformer_emergence0_opt_mobius0_error_gram_blind0_and_res_complex0.json")
    r6 = _load("compositional_gauge0_packed_exec2_kimi_qwen_late_and_mod5_screen1.json")

    outs = [
        gen_fig_o01(r1, r2, out_dir),
        gen_fig_o02(r2, out_dir),
        gen_fig_o03(r3, out_dir),
        gen_fig_o04(r4, out_dir),
        gen_fig_o05(r5, out_dir),
        gen_fig_o06(r6, out_dir),
    ]
    for p in outs:
        print(f"[OK] Rendered {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
