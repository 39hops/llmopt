#!/usr/bin/env python3
"""Generate the 6 multi-panel publication figures for Phase Q directly from the 6 committed
JSON receipts under `logs/research_2026_12_15q/`.

Usage:
    .venv/bin/python scripts/gen_phase_q_figures.py --out-dir <artifact-or-output-dir>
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
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_15q"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def gen_fig_q01(r1: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Fixed-Area Rectangular Shared-Index AM-GM Price vs Hardware Stride Fence
    ax = axes[0]
    sw = r1["shared_index_geometry_8_fixtures"]["fixtures"][3]["amgm_aspect_sweep"]
    ratios = [float(x["aspect_ratio_x_over_y"]) for x in sw]
    prices = [float(x["price_w_bits"]) for x in sw]
    amgm_lb = [float(x["amgm_lower_bound_bits"]) for x in sw]
    ax.semilogx(ratios, prices, "o-", base=2, color="#1f77b4", lw=2.0, label="Planar Price (x+y) log2(8)")
    ax.semilogx(ratios, amgm_lb, "--", base=2, color="#d95f02", lw=1.6, label="AM-GM Lower Bound (24.0 b)")
    ax.set_xlabel("Aspect Ratio x / y (Fixed Area x*y = 16)")
    ax.set_ylabel("Shared-Index Spectral Price (bits)")
    ax.set_title("A. Planar Shared-Index AM-GM Minimum (PQ_CERT_2)")
    ax.legend(loc="upper center")

    # Panel B: Contraction Placement & Fusion Speedups + Strassen Hardware Counterexample
    ax = axes[1]
    wks = r1["geometric_lower_bounds_and_contraction_fusion"]["practical_workloads"]
    lbls = ["W1: Low-Rank\nCut (r=48)", "W2: Shared\nInterior Copy", "W3: LatentMoE\n6-Exp Fusion", "W4: Strassen\nvs AMX BLAS"]
    spds = [float(w["speedup_x"]) for w in wks]
    cols = ["#2e8b57" if s >= 1.0 else "#bf616a" for s in spds]
    bars = ax.bar(lbls, spds, color=cols, width=0.55)
    ax.axhline(1.0, color="#444444", ls="--", lw=1.2, label="1.0x Parity")
    for b, v in zip(bars, spds):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylim(0, max(spds) * 1.18)
    ax.set_ylabel("Measured M3 Pro Wall Speedup (x)")
    ax.set_title("B. Geometric Contraction Wins vs AMX Counterexample")
    ax.legend(loc="upper right")

    # Panel C: Simultaneous Adelic Smith-Factor Rank-Loss Inequality Across Scales
    ax = axes[2]
    sc_rows = r1["adelic_multispace_lifting"]["simultaneous_adelic_smith_comparison"]["scale_sweep"]
    lams = [float(r["scale_lambda"]) for r in sc_rows]
    lhs = [float(r["sum_prime_rank_losses"]) for r in sc_rows]
    rhs = [float(r["archimedean_rhs_lambda_ln_fro"]) for r in sc_rows]
    ax.plot(lams, rhs, "s--", color="#6a5acd", lw=1.8, label="Archimedean Bound lam * ln ||T||_F")
    ax.plot(lams, lhs, "o-", color="#2e8b57", lw=2.0, label="Sum_p Prime Smith-Factor Rank Loss")
    ax.set_xlabel("Scale Parameter lambda")
    ax.set_ylabel("Rank-Loss Functional (nats)")
    ax.set_title("C. Simultaneous Adelic Smith Comparison (§7)")
    ax.legend(loc="upper left")

    out = out_dir / "fig_q01_arithmetic_tensor_geometry_and_adelic_bounds_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_q02(r2: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Deconfounded 11-Arm Precision-Law-Emergence Factorial Re-Qualification
    ax = axes[0]
    arms = r2["precision_law_emergence_factorial_and_3way_mathir"]["factorial_arms_3seed"]
    short_ids = [a["arm_id"].split("_")[0] for a in arms]
    accs = [float(a["mean_heldout_acc"]) * 100.0 for a in arms]
    cols = ["#bf616a" if v < 50.0 else ("#d95f02" if v < 90.0 else "#2e8b57") for v in accs]
    ax.bar(short_ids, accs, color=cols, width=0.62)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Factorial Arm (F1..F8 MasterFP32, F9 AMP, F10 BF16 Starved, F11 Kahan)")
    ax.set_ylabel("3-Seed Held-Out Accuracy (%)")
    ax.set_title("A. Deconfounded 11-Arm Precision Factorial (§9.2)")

    # Panel B: 24b..4,096b Precision-Convergence Hidden-Structure Ladder
    ax = axes[1]
    lad = r2["exact_computational_integrity_and_4096b_convergence"]["precision_convergence_ladder_24b_to_4096b"]["ladder"]
    bits = [int(row["working_bits"]) for row in lad]
    r1_j = [max(-450.0, float(row["r1_jacobi_artifact_log10_norm"])) for row in lad]
    r2_d = [max(-450.0, float(row["r2_tiny_defect_2neg180_det_log10"])) for row in lad]
    ax.semilogx(bits, r1_j, "o--", base=2, color="#1f77b4", lw=1.7, label="Regime 1: Pure Jacobi Artifact (-> 0)")
    ax.semilogx(bits, r2_d, "s-", base=2, color="#d95f02", lw=2.0, label="Regime 2: Structural Defect (53/9 * 2^-180)")
    ax.set_xlabel("Working Significand Precision (bits, 24b..4,096b)")
    ax.set_ylabel("log10 Magnitude (clipped at -450)")
    ax.set_title("B. Artifact Decay vs Genuine 2^-180 Plateau (§12)")
    ax.legend(loc="lower left")

    # Panel C: Exact Rational Neural Denominator Explosion (Quadratic vs ReLU over Q)
    ax = axes[2]
    t_poly = r2["exact_vs_approximate_neural_computation"]["exact_q_poly_sq_6step_trajectory"]
    t_relu = r2["exact_vs_approximate_neural_computation"]["exact_q_relu_8step_trajectory"]
    ax.semilogy(
        [int(x["step"]) for x in t_poly],
        [int(x["max_param_denominator_bits"]) for x in t_poly],
        "o-",
        color="#bf616a",
        lw=2.0,
        label="Exact Q Quadratic MLP (~3^t bit explosion)",
    )
    ax.semilogy(
        [int(x["step"]) for x in t_relu],
        [int(x["max_param_denominator_bits"]) for x in t_relu],
        "s--",
        color="#2e8b57",
        lw=1.8,
        label="Exact Q ReLU MLP (linear bit growth)",
    )
    ax.set_xlabel("Exact Rational GD Step t")
    ax.set_ylabel("Max Parameter Denominator Bit-Length (log10)")
    ax.set_title("C. Exact Rational Neural Denominator Growth (§13)")
    ax.legend(loc="upper left")

    out = out_dir / "fig_q02_deconfounded_factorial_4096b_ladder_and_exact_q_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_q03(r3: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Systematic Compositional Generalization Across Partitions A, B, C, D, E
    ax = axes[0]
    fams = r3["systematic_compositional_generalization_A_to_H"]["models_and_baselines_partitions_A_to_H"]
    pick_models = [
        f
        for f in fams
        if any(
            tag in f["model_family"]
            for tag in ("Primitive_MLP", "Joint_Dense", "Shared_Latent_MoE", "Recurrent_Stack_GRU", "Explicit_Symbolic")
        )
    ]
    p_keys = [
        ("Part A\n(Seen Ops)", "Partition_A_unseen_operands"),
        ("Part E\n(Syntax Eq)", "Partition_E_equivalent_syntax"),
        ("Part B\n(New Comb)", "Partition_B_new_combination"),
        ("Part C\n(New Tree)", "Partition_C_new_tree"),
        ("Part D\n(Depth 4)", "Partition_D_greater_depth"),
    ]
    x_pos = np.arange(len(p_keys))
    width = 0.15
    palette = ["#1f77b4", "#2e8b57", "#d95f02", "#bf616a", "#6a5acd"]
    for idx, fm in enumerate(pick_models[:5]):
        vals = [float(fm["partition_accuracy"].get(pk, 0.0)) * 100.0 for _, pk in p_keys]
        short_lbl = fm["model_family"].replace("Compositional_", "").replace("B8_Explicit_", "")[:18]
        ax.bar(x_pos + (idx - 2) * width, vals, width=width, color=palette[idx], label=short_lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for lbl, _ in p_keys])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Compositional Partitions A-E (§16)")
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel B: 8 Controlled Recombination Curricula (Accessibility vs Zero-Shot vs Few-Shot)
    ax = axes[1]
    arms = r3["concept_recombination_8_curricula"]["arms"]
    c_lbls = [a["curriculum_arm"].split("_")[0] for a in arms]
    z_acc = [float(a["intermediate_f_ridge_decodability_on_gf"]) * 100.0 for a in arms]
    zs_gf = [float(a["zeroshot_recombination_gf_acc"]) * 100.0 for a in arms]
    fs_gf = [float(a["fewshot_64ex_150step_gf_acc"]) * 100.0 for a in arms]
    xc = np.arange(len(arms))
    ax.plot(xc, z_acc, "o-", color="#1f77b4", lw=1.9, label="Linear Ridge z_f Accessibility")
    ax.plot(xc, zs_gf, "s--", color="#bf616a", lw=1.7, label="Zero-Shot Recombination g(f,d)")
    ax.plot(xc, fs_gf, "^-", color="#2e8b57", lw=1.8, label="Few-Shot Adaptation g(f,d)")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy / Decodability (%)")
    ax.set_title("B. 8 Recombination Curricula C1-C8 (§17)")
    ax.legend(loc="best")

    # Panel C: Unsupplied-Grammar CSE DAG Extraction Charged Representation Economy
    ax = axes[2]
    ext = r3["unsupplied_compositional_symbolic_extraction"]
    cases = [
        ("Grokked NN\n(a+b)^2-c", ext["blackbox_neural_f_extraction_3way_500pts"]),
        ("Degree-4\n((a+b)c+d)^2", ext["degree4_g_unsupplied_extraction"]),
        ("Rational Inv\na/(b^2+1)+c", ext["rational_inv_unsupplied_extraction"]),
        ("Shared CSE\nh(u=a+b)", ext["shared_subexpression_cse_extraction"]),
    ]
    raw_b = [int(c["serialized_program_bytes"]) for _, c in cases]
    tot_b = [int(c["total_charged_representation_bytes"]) for _, c in cases]
    xe = np.arange(len(cases))
    ax.bar(xe - 0.18, raw_b, width=0.34, color="#2e8b57", label="Raw Serialized CSE DAG Bytes")
    ax.bar(xe + 0.18, tot_b, width=0.34, color="#6a5acd", label="Total Charged (+Grammar+Interp)")
    ax.set_xticks(xe)
    ax.set_xticklabels([nm for nm, _ in cases])
    ax.set_ylabel("Serialized Bytes")
    ax.set_title("C. Unsupplied CSE Symbolic Extraction (§24)")
    ax.legend(loc="upper left")

    out = out_dir / "fig_q03_compositional_generalization_curricula_and_cse_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_q04(r4: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Multiscale Polynomial Composition Recovery Across 24b..1,024b
    ax = axes[0]
    plad = r4["high_precision_compositional_learning"]["multiscale_polynomial_composition_24b_to_1024b"]["precision_ladder"]
    wb = [int(x["working_bits"]) for x in plad]
    e_c2 = [max(1e-18, float(x["rel_err_meso_c2_2neg32"])) for x in plad]
    e_c3 = [max(1e-18, min(10.0, float(x["rel_err_micro_c3_2neg75"]))) for x in plad]
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.plot(wb, e_c2, "o-", color="#1f77b4", lw=2.0, label="Meso Scale c2 = 2^-32 Rel Err")
    ax.plot(wb, e_c3, "s--", color="#bf616a", lw=2.0, label="Micro Scale c3 = 2^-75 Rel Err")
    ax.set_xlabel("Working Precision (bits, 24b..1,024b)")
    ax.set_ylabel("Relative Coefficient Error (floor 1e-18)")
    ax.set_title("A. Multiscale Compositional Precision Thresholds (§18)")
    ax.legend(loc="lower left")

    # Panel B: Parameter Trajectory Divergence vs Functional Equivalence Convergence
    ax = axes[1]
    div = r4["numerical_perturbation_trajectory_divergence"]["grokking_trajectory_divergence_vs_functional_convergence"]
    sts = [int(x["step"]) for x in div]
    p_div = [float(x["fp32_vs_fp64_rel_param_l2_divergence"]) * 100.0 for x in div]
    f_agr = [float(x["fp32_vs_fp64_heldout_functional_agreement"]) * 100.0 for x in div]
    ax.plot(sts, f_agr, "o-", color="#2e8b57", lw=2.0, label="FP32 vs FP64 Functional Agreement (%)")
    ax2 = ax.twinx()
    ax2.plot(sts, p_div, "s--", color="#d95f02", lw=1.9, label="FP32 vs FP64 Param L2 Divergence (%)")
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Held-Out Functional Agreement (%)", color="#2e8b57")
    ax2.set_ylabel("Relative Parameter L2 Divergence (%)", color="#d95f02")
    ax.set_ylim(0, 106)
    ax.set_title("B. Parameter Divergence vs Functional Convergence (§19)")

    # Panel C: 25-Checkpoint Stable-Rank Lifecycle (Shared_Latent_MoE vs Random Memorization Control)
    ax = axes[2]
    lc = r4["learning_phase_transitions_and_complexity_triad"]
    moe_s = lc["shared_latent_moe_25ckpts"]
    mem_s = lc["random_memorization_control_25ckpts"]
    st25 = [int(x["step"]) for x in moe_s]
    ax.plot(
        st25,
        [float(x["weight_matrix_mean_stable_rank"]) for x in moe_s],
        "o-",
        color="#1f77b4",
        lw=2.0,
        ms=3.8,
        label="Shared_Latent_MoE Weight Stable Rank",
    )
    ax.plot(
        st25,
        [float(x["final_hidden_stable_rank"]) for x in moe_s],
        "^--",
        color="#2e8b57",
        lw=1.7,
        ms=3.5,
        label="Shared_Latent_MoE EQ-Act Stable Rank",
    )
    ax.plot(
        st25,
        [float(x["weight_matrix_mean_stable_rank"]) for x in mem_s],
        ":",
        color="#bf616a",
        lw=1.8,
        label="Random-Label Memorization Control",
    )
    ax.set_xlabel("Training Step (25 Checkpoints, 0..3,600)")
    ax.set_ylabel("Stable Rank (||M||_F^2 / ||M||_2^2)")
    ax.set_title("C. 25-Checkpoint Compression-Then-Specialization (§20)")
    ax.legend(loc="upper right", fontsize=7.2)

    out = out_dir / "fig_q04_multiscale_precision_divergence_and_25ckpt_lifecycle_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_q05(r5: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: 9-Site Layer-2 Shared_Latent_MoE Causal Bottleneck Localization
    ax = axes[0]
    sites = r5["layer2_latent_moe_8site_causal_patching"]["eight_site_localization_sweep"]
    s_lbls = [s["site_id"].split("_")[0] for s in sites]
    z_dec = [float(s["z_linear_decode_acc"]) * 100.0 for s in sites]
    rest = [float(s["clean_pz_subspace_restoration_joint_acc"]) * 100.0 for s in sites]
    ctrl = [float(s["ctrl_matched_norm_random_hit"]) * 100.0 for s in sites]
    xs = np.arange(len(sites))
    ax.plot(xs, z_dec, "o-", color="#1f77b4", lw=1.9, label="Linear Decode z=(a+b)^2 (%)")
    ax.plot(xs, rest, "s-", color="#2e8b57", lw=2.1, label="Causal P_z Joint Restoration (%)")
    ax.plot(xs, ctrl, "x--", color="#bf616a", lw=1.4, label="Random-Subspace Control (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbls)
    ax.set_ylim(-3, 102)
    ax.set_xlabel("Architectural Site (S1=L1, S3=L2 PostAttn, S4=Norm2, S5=Latent24, S9=Final)")
    ax.set_ylabel("Accuracy / Causal Restoration (%)")
    ax.set_title("A. Shared_Latent_MoE Layer-2 Causal Localization (§22)")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel B: 3-Slot Unknown Symbol Alignment (Active Bilinear Cross-Probes vs SA)
    ax = axes[1]
    sym = r5["single_slot_interventional_symbol_alignment"]
    q3 = sym["quadratic_3slot_mod19"]
    d8 = sym["non_abelian_dihedral_d8_3slot"]
    bars_lbl = ["Phase P 3-Slot\nSimul. SA", "Single-Slot\nOnly (Sign Amb)", "Active Cross-Probe\n(380 Queries)", "Non-Abelian D8\n(48 Queries)"]
    bars_val = [
        float(q3["phase_p_simultaneous_3slot_sa_acc"]) * 100.0,
        float(q3["single_slot_only_without_crossprobe_acc"]) * 100.0,
        float(q3["active_crossprobe_exact_6859_acc"]) * 100.0,
        float(d8["functional_4096_acc"]) * 100.0,
    ]
    cols = ["#bf616a", "#d95f02", "#2e8b57", "#1f77b4"]
    b_objs = ax.bar(bars_lbl, bars_val, color=cols, width=0.56)
    for b, v in zip(b_objs, bars_val):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Full-Domain Functional Accuracy (%)")
    ax.set_title("B. O(p^2) Interventional 3-Slot Symbol Alignment (§23)")

    # Panel C: Geometry-Aware Fused C++23/NEON & MLX Metal Kernel Latency
    ax = axes[2]
    kn = r5["geometry_aware_fused_kernels"]
    rm = kn["fused_residual_orth_rmsnorm_fwd_vjp_dg"]
    wr = kn["shared_index_multiquery_packed_wrpr_v4"]
    k_lbls = [
        "Unfused 3-Pass\nRes+RMSNorm",
        "Fused NEON\nRes+OrthRMS",
        "WRPR v4\nB=1 Unshared",
        "WRPR v4\nB=32 Shared",
        "MLX Metal\nQuant B=32",
        "AMX FP32\nBLAS B=32",
    ]
    k_us = [
        float(rm["unfused_3pass_us"]),
        float(rm["fused_neon_us"]),
        float(wr["b1_unshared_per_token_us"]),
        float(wr["b32_shared_unpack_per_token_us"]),
        float(wr["mlx_metal_baseline"]["native_mlx_quantized_matmul_b32_per_tok_us"]),
        float(wr["predecoded_fp32_amx_blas_b32_per_token_us"]),
    ]
    k_cols = ["#d95f02", "#2e8b57", "#bf616a", "#1f77b4", "#6a5acd", "#222222"]
    ax.bar(k_lbls, k_us, color=k_cols, width=0.58)
    ax.set_yscale("log")
    ax.set_ylabel("Latency (microseconds, log10)")
    ax.set_title("C. Geometry-Aware Fused Kernels & Baselines (§27)")
    ax.tick_params(axis="x", rotation=22)

    out = out_dir / "fig_q05_layer2_moe_patching_symbol_align_and_kernels_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_q06(r6: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Kimi-K3 / K3.1-Pro Shared-Input Right-Singular Subspace Enrichment Over Haar
    ax = axes[0]
    sc = r6["kimi_structural_visibility_and_arithmetic_geometry"]["shared_input_right_subspace_coupling"]
    mla = sc["mla_qa_vs_kva_shared_x7168"]
    exps = sc["intra_expert_w1_vs_w3_shared_z3584"]
    c_names = ["K3 MLA\n(q_a, kv_a)", "K3.1 MLA\n(q_a, kv_a)"] + [
        f"{e['model'].upper()} Exp{e['expert_idx']}\n(w1, w3)" for e in exps
    ]
    c_enr = [float(mla["k3"]["enrichment_over_haar_x"]), float(mla["k31"]["enrichment_over_haar_x"])] + [
        float(e["enrichment_over_haar_x"]) for e in exps
    ]
    ax.bar(c_names, c_enr, color="#1f77b4", width=0.56)
    ax.axhline(1.0, color="#bf616a", ls="--", lw=1.4, label="Haar Random Null (1.0x)")
    ax.set_ylabel("Top-32 Right-Subspace Overlap / Haar (x)")
    ax.set_title("A. Kimi Shared-Index Input-Subspace Coupling (§25)")
    ax.legend(loc="upper right")

    # Panel B: Cross-Checkpoint Exact Delta Container WKDL v1 Storage Accounting (MB)
    ax = axes[1]
    st = r6["cross_checkpoint_exact_delta_wkdl_v1"]["storage_accounting_bytes"]
    mib = float(1 << 20)
    d_lbls = [
        "Raw Target\nK3.1",
        "Standalone\nLZMA K3.1",
        "WKDL v1\nMarginal",
        "Shuffled Ref\nControl",
        "2-Ckpt Pair\nStandalone",
        "2-Ckpt Pair\nWKDL Charged",
    ]
    d_vals = [
        float(st["standalone_raw_k31"]) / mib,
        float(st["standalone_lzma_k31"]) / mib,
        float(st["wkdl_v1_delta_plus_metadata"]) / mib,
        float(st["shuffled_unrelated_reference_wkdl_bytes"]) / mib,
        float(st["two_checkpoint_archive_standalone_lzma_bytes"]) / mib,
        float(st["two_checkpoint_archive_wkdl_charged_bytes"]) / mib,
    ]
    d_cols = ["#888888", "#1f77b4", "#2e8b57", "#bf616a", "#d95f02", "#6a5acd"]
    ax.bar(d_lbls, d_vals, color=d_cols, width=0.58)
    ax.set_ylabel("Serialized Size (MiB)")
    ax.set_title("B. Cold Bit-Exact WKDL v1 Delta Accounting (§26)")
    ax.tick_params(axis="x", rotation=20)

    # Panel C: Modulo-5 100k-Orbit Stage-1 vs Stage-3 Full-Cone Bilinear CAD Accounting
    ax = axes[2]
    cad = r6["mod5_survivor_bilinear_stage3_cad"]
    s1_surv = int(cad["replayed_100k_stream_survivors"])
    s3_cls = int(cad["stage3_full_cone_closed_survivors"])
    s3_opn = int(cad["stage3_remaining_open_at_budget"])
    m_lbls = ["Stage-1\nSurvivors", "Stage-3 Full-Cone\nClosed (Exact Q)", "Remaining Open\nat 2,500-Node Cap"]
    m_vals = [s1_surv, s3_cls, s3_opn]
    m_cols = ["#1f77b4", "#2e8b57", "#d95f02"]
    b_m = ax.bar(m_lbls, m_vals, color=m_cols, width=0.52)
    for b, v in zip(b_m, m_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v}", ha="center", va="bottom", fontsize=8.8)
    ax.set_ylim(0, max(m_vals) * 1.18 + 10)
    ax.set_ylabel("Canonical G_400 Orbits (out of 171 Survivors)")
    ax.set_title("C. Mod-5 Full-Cone Bilinear Stage-3 CAD (§28)")

    out = out_dir / "fig_q06_kimi_shared_cuts_wkdl_delta_and_mod5_cad_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase Q publication figures from JSON receipts.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _setup_style()
    r1 = _load("arithmetic_tensor_geometry0_lower_bounds0_multispace0_and_lean192.json")
    r2 = _load("phase_q_reconciliation1_exact_integrity0_provenance0_and_alg_kernels0.json")
    r3 = _load("compositional_learning0_systematic_gen0_recombination0_and_extraction1.json")
    r4 = _load("high_prec_learning0_traj_divergence0_phase_transitions0_and_complexity0.json")
    r5 = _load("layer2_latent_moe1_single_slot_align1_and_geom_fused_kernels1.json")
    r6 = _load("kimi_visibility_geom1_cross_ckpt_exact_delta0_and_mod5_stage3_cad1.json")

    paths = [
        gen_fig_q01(r1, out_dir),
        gen_fig_q02(r2, out_dir),
        gen_fig_q03(r3, out_dir),
        gen_fig_q04(r4, out_dir),
        gen_fig_q05(r5, out_dir),
        gen_fig_q06(r6, out_dir),
    ]
    for p in paths:
        print(f"[OK] Generated {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
