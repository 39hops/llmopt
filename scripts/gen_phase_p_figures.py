"""Generate the 6 multi-panel publication figures for Phase P directly from the 6 committed
JSON receipts under `logs/research_2026_12_15p/`.

Usage:
    .venv/bin/python scripts/gen_phase_p_figures.py --out-dir <artifact-or-output-dir>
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
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_15p"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def gen_fig_p01(r1: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.9), constrained_layout=True)

    # Panel A: CAME_v2 11-cell Decision Atlas (Certified Bound vs True Oracle Error)
    ax = axes[0]
    cells = r1["came_v2_prospective_soundness_and_decision_atlas_2"]["joint_decision_atlas_11_cells"]
    xs = np.arange(len(cells))
    certs = [max(1e-33, float(c["certified_bound"])) for c in cells]
    errs = [max(1e-33, float(c["actual_oracle_error"])) for c in cells]
    ax.semilogy(xs, certs, "o-", color="#1f77b4", lw=1.8, label="CAME_v2 Certified Bound")
    ax.semilogy(xs, errs, "s--", color="#2e8b57", lw=1.5, label="Actual Exact-Q / mp100 Error")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"C{i+1:02d}" for i in range(len(cells))], rotation=35)
    ax.set_ylabel("Error / Bound (log10, floor 1e-33)")
    ax.set_title("A. CAME_v2 11-Cell Soundness (11/11 Sound)")
    ax.legend(loc="upper left")

    # Panel B: Dot2 Veltkamp/FMA Product-Residual Repair & 3x=1 Trap
    ax = axes[1]
    d2 = r1["compensated_dot2_product_residual_repair_1"]
    t3 = r1["came_v2_prospective_soundness_and_decision_atlas_2"]["adversarial_3x_eq_1_trap"]
    lbls = [
        "Phase O\nTwoSum-Only\n(|err| trap)",
        "Repaired\nVeltkamp Dot2\n(|err| trap)",
        "Naive FP64\n64-D Cancel",
        "Veltkamp Dot2\n64-D Cancel",
        "CAME_v2 3x=1\nCert Bound",
    ]
    vals = [
        max(1e-33, abs(d2["phase_o_broken_twosum_only_value"] - d2["exact_dyadic_value"])),
        1e-33,
        max(1e-33, d2["high_cancellation_64d_test"]["naive_fp64_abs_error"]),
        max(1e-33, d2["high_cancellation_64d_test"]["veltkamp_dot2_abs_error"]),
        max(1e-33, t3["came_v2_sound_nonzero_bound_at_1e16"]),
    ]
    cols = ["#bf616a", "#2e8b57", "#d08770", "#1f77b4", "#6a5acd"]
    bars = ax.bar(lbls, vals, color=cols, width=0.56)
    ax.set_yscale("log")
    ax.set_ylim(1e-34, 1e-12)
    ax.set_ylabel("Absolute Error / Bound (log)")
    ax.set_title("B. Veltkamp Dot2 & 3x=1 Sound Repair (§3.1-3.2)")
    for b, v in zip(bars, vals):
        txt = "0 (exact)" if v <= 1.1e-33 else f"{v:.1e}"
        ax.text(b.get_x() + b.get_width() / 2, v * 2.5, txt, ha="center", va="bottom", fontsize=7.6)

    # Panel C: Qwen3.8 248,077-Vocab Sound FE_UPWARD Certificate Funnel
    ax = axes[2]
    q248 = r1["global_qwen_248k_logit_certificate_sound_repair_1"]
    f_lbls = [
        "Total Token x Vocab\nCompetitors",
        "Total Surviving\nContenders",
        "Stage-1 Certified\n(1-Survivor, 0 Dots)",
        "Stage-2 Multi-Surv\nTokens",
        "Actual Kulisch\nDots Executed",
    ]
    f_vals = [
        q248["total_token_vocab_competitors"],
        q248["surviving_contenders_total"],
        q248["single_survivor_tokens_certified_at_stage1"],
        q248["multi_survivor_tokens_escalated_to_stage2"],
        q248["actual_exact_kulisch_dot_products_executed"],
    ]
    b3 = ax.bar(f_lbls, f_vals, color=["#4c566a", "#5e81ac", "#2e8b57", "#d08770", "#bf616a"], width=0.56)
    ax.set_yscale("log")
    ax.set_ylim(1, 4e8)
    ax.set_ylabel("Count (log10)")
    ax.set_title("C. Qwen3.8 248k FE_UPWARD Argmax Funnel (§3.3)")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    for b, v in zip(b3, f_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.35, f"{v:,}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    out = out_dir / "fig_p01_typed_bpl_came2_dot2_and_248k_sound_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_p02(r2: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.0), constrained_layout=True)

    # Panel A: 7-Regime x 9-Decoder Held-Out Excess Predictive Loss Heatmap
    ax = axes[0]
    table = r2["computational_information_accessibility_frontier_0"]["regime_frontier_table"]
    reg_names = [row["regime_id"].split("_")[0] + "_" + row["regime_id"].split("_")[1] for row in table]
    dec_names = [d["decoder"].split("_")[0] + "_" + d["decoder"].split("_")[1] for d in table[0]["decoders"]]
    mat = np.array([[d["excess_risk_D_hat_minus_H_YX_bits"] for d in row["decoders"]] for row in table])
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=2.1)
    ax.set_xticks(np.arange(len(dec_names)))
    ax.set_xticklabels(dec_names, rotation=38, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(reg_names)))
    ax.set_yticklabels(reg_names, fontsize=8)
    ax.set_title("A. 9-Decoder x 7-Regime Excess Loss (bits, §4)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Retention (Add Info S) vs Interpretation (Upgrade Decoder F)
    ax = axes[1]
    pa = r2["irreducible_loss_vs_decoder_mismatch_and_disjoint_qwen_1"]["part_A_controlled_intervention_comparison"]
    s1 = pa["scenario1_sufficient_Z_weak_linear_decoder"]
    s2 = pa["scenario2_starved_Z_missing_information"]
    s3 = pa["scenario3_joint_retention_and_decoder_synergy"]
    cats = ["S1: Suff Z\n+Raw S (Lin)", "S1: Suff Z\nFrozen+Walsh", "S2: Starved Z\nFrozen+Walsh", "S2: Starved Z\n+Missing S", "S3: Joint\nAdd S+Walsh"]
    v_b = [
        s1["intervention_A_add_4_raw_bits_linear_excess_bits"],
        s1["intervention_B_frozen_Z4b_upgrade_walsh_decoder_excess_bits"],
        s2["intervention_B_frozen_Z2b_upgrade_walsh_decoder_excess_bits"],
        s2["intervention_A_add_2_missing_bits_linear_excess_bits"],
        s3["joint_A_plus_B_add_S_and_walsh_excess_bits"],
    ]
    bars = ax.bar(cats, v_b, color=["#bf616a", "#2e8b57", "#bf616a", "#1f77b4", "#6a5acd"], width=0.56)
    ax.set_ylim(0, 2.35)
    ax.set_ylabel("Held-Out Excess Predictive Loss (bits)")
    ax.set_title("B. Add Information vs Upgrade Decoder (§5)")
    for b, v in zip(bars, v_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8)

    # Panel C: Disjoint Qwen3.8 L23 (180 Cal vs 222 Held-Out, 0 Overlap)
    ax = axes[2]
    pb = r2["irreducible_loss_vs_decoder_mismatch_and_disjoint_qwen_1"]["part_B_disjoint_qwen38_l23_cold_repair"]
    mechs = [m for m in pb["cold_mechanisms"] if m["mechanism"] != "S6_FrozenZ_Linear_OutputDecoder_Only"]
    m_lbls = [m["mechanism"].split("_")[0] for m in mechs]
    cal_e = [m["calibration_180tok_rel_l2_err"] for m in mechs]
    ev_e = [m["heldout_222tok_rel_l2_err"] for m in mechs]
    x_i = np.arange(len(mechs))
    ax.bar(x_i - 0.18, cal_e, width=0.35, color="#88c0d0", label="Calibration (180 tok)")
    ax.bar(x_i + 0.18, ev_e, width=0.35, color="#1f77b4", label="Disjoint Held-Out (222 tok)")
    ax.set_xticks(x_i)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel("Relative L2 Task Output Error")
    ax.set_title("C. Disjoint Qwen3.8 L23 Repair (S2a Overfit vs S2c)")
    ax.legend(loc="upper right")

    out = out_dir / "fig_p02_info_accessibility_frontier_and_qwen_disjoint_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_p03(r3: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Packed WRPR v3 Latency Across T in {1, 8, 64, 356}
    ax = axes[0]
    batches = r3["simd_neon_amx_metal_packed_wrpr_kernel_3"]["batches_T_1_8_64_356"]
    ts = [b["T"] for b in batches]
    t1_sp = r3["simd_neon_amx_metal_packed_wrpr_kernel_3"]["t1_neon_v3_speedup_over_phase_o_scalar_x"]
    ax.loglog(ts, [b["scalar_cpp_wrpr_ms"] for b in batches], "o--", color="#bf616a", label="Phase O Scalar C++")
    ax.loglog(ts, [b["neon_v3_wrpr_ms"] for b in batches], "s-", color="#1f77b4", label=f"NEON v3 Packed WRPR ({t1_sp:.2f}x)")
    ax.loglog(ts, [b["metal_custom_wrpr_warm_ms"] for b in batches], "^-", color="#6a5acd", label="Metal Custom WRPR GPU")
    ax.loglog(ts, [b["predecoded_amx_blas_warm_ms"] for b in batches], "d-", color="#2e8b57", label="Pre-Decoded AMX BLAS")
    ax.set_xlabel("Batch Token Count T")
    ax.set_ylabel("Kernel Latency (ms, log)")
    ax.set_title("A. Packed WRPR v3 NEON & Metal vs AMX (§14)")
    ax.legend(loc="upper left")

    # Panel B: Cancellation-Free Orthogonal RMSNorm VJP Across 7 Regimes
    ax = axes[1]
    rms = r3["fused_forward_backward_kernels_and_higher_order_0"]["rmsnorm_cancellation_aware_jvp_vjp"]["regimes_tested"]
    r_lbls = ["Tangential", "NearRad 1e-2", "NearRad 1e-4", "PureRadial", "NearZero", "ExactZero", "Outlier 150x"]
    x_r = np.arange(len(rms))
    ax.semilogy(x_r, [max(1e-17, r["unfused_bf16_vjp_rel_err"]) for r in rms], "o--", color="#bf616a", label="Unfused BF16 VJP")
    ax.semilogy(x_r, [max(1e-17, r["fused_orth_metal_fp32_vjp_rel_err"]) for r in rms], "^-", color="#d08770", label="Fused Orth Metal FP32")
    ax.semilogy(x_r, [max(1e-17, r["fused_orth_fp64_vjp_rel_err"]) for r in rms], "s-", color="#2e8b57", label="Fused Orth CPU FP64")
    ax.set_xticks(x_r)
    ax.set_xticklabels(r_lbls, rotation=28, ha="right")
    ax.set_ylabel("Relative VJP L2 Error (log)")
    ax.set_title("B. Orthogonal-Split RMSNorm VJP (§15)")
    ax.legend(loc="center left")

    # Panel C: Physical Vector Coupling ||Delta_WA||_2 / (||e_W||_2 + ||e_A||_2)
    ax = axes[2]
    creg = r3["representation_arithmetic_physical_coupling_0"]["regimes"]
    c_keys = list(creg.keys())
    c_short = [k.split("_")[0] + "_" + k.split("_")[1] for k in c_keys]
    c_vals = [max(1e-7, creg[k]["physical_Delta_WA_rel_to_sum_marginals"]) for k in c_keys]
    b_c = ax.bar(c_short, c_vals, color=["#4c566a", "#1f77b4", "#bf616a", "#6a5acd", "#d08770", "#2e8b57"], width=0.56)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#bf616a", ls=":", lw=1.2, label="Super-Additive Threshold (1.0)")
    ax.set_ylim(1e-7, 8.0)
    ax.set_ylabel("||Delta_WA||_2 / (||e_W||_2 + ||e_A||_2) (log)")
    ax.set_title("C. Physical Representation-Arithmetic Coupling (§11)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend(loc="upper right")
    for b, v in zip(b_c, c_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.35, f"{v:.2e}" if v < 1e-2 else f"{v:.2f}x", ha="center", va="bottom", fontsize=7.5)

    out = out_dir / "fig_p03_fused_kernels_hier_simd_wrpr3_and_coupling_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_p04(r4: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.0), constrained_layout=True)

    # Panel A: Deconfounded Sample-Space CKA vs Feature-Space V_k Across Controls & 4k Grokked Arms
    ax = axes[0]
    sc = r4["deconfounded_alignment_and_controls"]["synthetic_controls_pp_cert_7"]
    comp = r4["deconfounded_alignment_and_controls"]["separate_vs_joint_repaired_comparison_on_B"]
    names = ["Ctrl1:\nSameSub/DiffFn", "Ctrl2:\nRotBasis/SameFn", "Separate\n4k Grokked", "Sep IdentInit\n4k Grokked", "Joint_Dense\n4k Grokked"]
    vk_vals = [
        sc["Ctrl1_SameFeatureSubspace_DifferentFunction"]["centered_feature_subspace_vk"],
        sc["Ctrl2_OrthogonalRotatedBasis_IdenticalFunction"]["centered_feature_subspace_vk"],
        comp["Separate_Transformers_feature_vk"],
        comp["Separate_IdenticalInit_feature_vk"],
        comp["Joint_Dense_feature_vk"],
    ]
    cka_vals = [
        sc["Ctrl1_SameFeatureSubspace_DifferentFunction"]["centered_sample_cka"],
        sc["Ctrl2_OrthogonalRotatedBasis_IdenticalFunction"]["centered_sample_cka"],
        comp["Separate_Transformers_sample_cka"],
        comp["Separate_IdenticalInit_sample_cka"],
        comp["Joint_Dense_sample_cka"],
    ]
    xi = np.arange(len(names))
    ax.bar(xi - 0.18, vk_vals, width=0.35, color="#d08770", label="Feature-Space V_k (Coord)")
    ax.bar(xi + 0.18, cka_vals, width=0.35, color="#1f77b4", label="Centered Sample CKA (Func)")
    ax.set_xticks(xi)
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Alignment Score [0, 1]")
    ax.set_title("A. Functional CKA vs Coordinate V_k (§3.5, §7)")
    ax.legend(loc="upper right")

    # Panel B: Flagship B 7-Level Causal Law Hierarchy & Counterfactual z -> z (+) delta
    ax = axes[1]
    ch = r4["causal_7_level_law_hierarchy"]
    arms_c = [
        ("Joint_Dense", ch["Joint_Dense_FamilyB"], "#1f77b4"),
        ("Dual_Head", ch["Shared_Trunk_Dual_Head_FamilyB"], "#2e8b57"),
        ("Latent_MoE", ch["Shared_Latent_MoE_FamilyB"], "#6a5acd"),
        ("Ctrl_Unrel_C", ch["NegativeControl_Unrelated_FamilyC"], "#d08770"),
        ("Ctrl_Mem_LUT", ch["NegativeControl_Memorized_RandomLUT"], "#bf616a"),
    ]
    lv_lbls = ["L1:\nHeldOut", "L2:\nAlgComp", "L3:\nCommut", "L4:\nRelabel", "L5:\nCF Shift", "L6:\nPatchSuff", "L7:\nMathIR"]
    xl = np.arange(len(lv_lbls))
    for label, d_c, col in arms_c:
        ys = [
            d_c["L1_heldout_generalization_acc"],
            d_c["L2_algebraic_composition_cancellation_acc"],
            d_c["L3_group_invariance_and_equivariance"]["ab_commutativity_rate"],
            d_c["L4_frozen_trunk_symbol_relabeling_acc"],
            d_c["L5_counterfactual_latent_shift_z_to_z_plus_delta"]["joint_both_tasks_counterfactual_hit_rate"],
            d_c["L6_causal_subspace_necessity_and_sufficiency"]["corrupted_ab_patched_Pz_restored_acc"],
            d_c["L7_executable_mathir_extraction"]["exhaustive_13718_domain_exact_fraction"],
        ]
        ax.plot(xl, ys, "o-", lw=1.7, color=col, label=label)
    ax.set_xticks(xl)
    ax.set_xticklabels(lv_lbls, fontsize=7.8)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("Success / Exact Match Fraction")
    ax.set_title("B. 7-Level Causal Mathematical Law Hierarchy (§6)")
    ax.legend(loc="center left", fontsize=7.3)

    # Panel C: Closed Numerical Precision -> Learning -> Causal Circuit Feedback Loop
    ax = axes[2]
    pols = r4["numerical_precision_law_emergence_feedback_loop"]["policies"]
    p_keys = list(pols.keys())
    p_short = ["P1:FP32", "P2:AMP", "P3:BF16\nStarved", "P4:BF16\nKahan", "P5:Naive\nCancelBwd", "P6:Fused\nOrthBwd"]
    xp = np.arange(len(p_keys))
    ev_accs = [pols[k]["mean_final_eval_acc"] for k in p_keys]
    cf_hits = [pols[k]["mean_level5_causal_counterfactual_hit"] for k in p_keys]
    starv = [pols[k]["mean_starved_update_fraction"] for k in p_keys]
    ax.bar(xp - 0.22, ev_accs, width=0.22, color="#1f77b4", label="Held-Out Acc")
    ax.bar(xp, cf_hits, width=0.22, color="#2e8b57", label="L5 Causal CF Hit")
    ax.bar(xp + 0.22, starv, width=0.22, color="#bf616a", label="Starved Update Frac")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_short, fontsize=7.6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Fraction [0, 1]")
    ax.set_title("C. Execution Precision -> Law Emergence Loop (§18)")
    ax.legend(loc="upper right", fontsize=7.4)

    out = out_dir / "fig_p04_causal_law_emergence_grokking4k_and_precision_loop_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_p05(r5: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Visibility Ladder Level-0 Isolated Frobenius vs Level-3 7168-D Block Error
    ax = axes[0]
    vt = r5["compositional_visibility_ladder_levels_0_to_5"]["level_3_complete_7168_latent_moe_pathway"][
        "w2_matched_byte_visibility_test"
    ]
    cats = ["Pure 3-Bit\n(7168 Block)", "L0 Unweighted\n(Isolated Fro)", "L3 Pathway-Wt\n(Isolated Fro)", "L0 Unweighted\n(7168 Block)", "L3 Pathway-Wt\n(7168 Block)"]
    vals = [
        vt["end_to_end_7168_block_rel_err_pure_3bit"],
        vt["isolated_w2_rel_fro_level0_unweighted"],
        vt["isolated_w2_rel_fro_level3_pathway_weighted"],
        vt["end_to_end_7168_block_rel_err_level0_unweighted"],
        vt["end_to_end_7168_block_rel_err_level3_pathway_weighted"],
    ]
    bars = ax.bar(cats, vals, color=["#4c566a", "#88c0d0", "#d08770", "#bf616a", "#2e8b57"], width=0.56)
    ax.set_ylabel("Relative Error")
    ax.set_title("A. Kimi L43 Level-0 vs Level-3 Visibility (§10.1)")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, max(vals) * 1.18)

    # Panel B: Charged Conditional Redundancy Net Byte Savings (%)
    ax = axes[1]
    cr = r5["conditional_redundancy_charged"]
    c_lbls = [
        "Intra w1->w3\nE8M0 Scale",
        "Intra w1->w3\nE2M1 Nibble",
        "Inter E0->E1\nE8M0 Scale",
        "K3->K3.1\nE8M0 Scale",
        "K3->K3.1\nE2M1 Nibble",
        "K3->K3.1\nup_proj BF16",
    ]
    c_sav = [
        cr["intra_expert_w1_to_w3_e8m0_scale"]["coding"]["net_B_byte_saving_pct"],
        cr["intra_expert_w1_to_w3_e2m1_nibble"]["coding"]["net_B_byte_saving_pct"],
        cr["inter_expert_e0_to_e1_e8m0_scale"]["coding"]["net_B_byte_saving_pct"],
        cr["cross_version_k3_to_k31_e8m0_scale"]["coding"]["net_B_byte_saving_pct"],
        cr["cross_version_k3_to_k31_e2m1_nibble"]["coding"]["net_B_byte_saving_pct"],
        cr["cross_version_k3_to_k31_up_proj_bf16_top1024"]["net_B_byte_saving_pct"],
    ]
    cols_b = ["#2e8b57" if v > 0 else "#bf616a" for v in c_sav]
    b2 = ax.bar(c_lbls, c_sav, color=cols_b, width=0.56)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_ylabel("Charged Net C(B|A)+C_meta Saving vs C(B) (%)")
    ax.set_title("B. Conditional Redundancy Across Kimi L43 (§10.2)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for b, v in zip(b2, c_sav):
        off = 1.2 if v >= 0 else -3.5
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va="bottom", fontsize=7.6)

    # Panel C: Native QAT MXFP4 (4.25 b/w) vs Uniform INT4/INT5 Lattice Controls
    ax = axes[2]
    lat = r5["native_mxfp4_lattice_controls"]
    l_lbls = ["Native QAT\nMXFP4 (4.25 b/w)", "Uniform INT4\nBlk64 (4.25 b/w)", "Uniform INT5\nBlk64 (5.25 b/w)"]
    l_errs = [
        lat["native_qat_mxfp4_self_rel_err"],
        lat["posthoc_uniform_int4_blk64_level3_rel_err"],
        lat["posthoc_uniform_int5_blk64_level3_rel_err"],
    ]
    b3 = ax.bar(l_lbls, l_errs, color=["#2e8b57", "#bf616a", "#d08770"], width=0.52)
    ax.set_ylim(0, max(l_errs) * 1.25 + 0.02)
    ax.set_ylabel("Level-3 7168-D Pathway Relative Error")
    ax.set_title("C. Native MXFP4 Lattice vs Uniform PTQ (§10.4)")
    for b, v in zip(b3, l_errs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    out = out_dir / "fig_p05_kimi_compositional_visibility_and_conditional_redundancy_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_p06(r6: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel A: Passive Resistor Storage Crossover Across 7 (N, |T|) Regimes
    ax = axes[0]
    regs = r6["sparse_kron_observable_amortization_1"]["regimes"]
    r_lbls = [f"N={r['N']}\n|T|={r['T']}" for r in regs]
    xr = np.arange(len(regs))
    ax.semilogy(xr, [r["storage_bytes"]["csr_12B"] for r in regs], "o-", color="#1f77b4", label="CSR Graph (12 B/nnz)")
    ax.semilogy(xr, [r["storage_bytes"]["sparse_cholesky_L_12B"] for r in regs], "s--", color="#d08770", label="Sparse Cholesky L (fill-in)")
    ax.semilogy(xr, [r["storage_bytes"]["dense_kron_TxT_fp64"] for r in regs], "^-", color="#bf616a", label="Dense Kron |T|x|T|")
    ax.semilogy(xr, [r["storage_bytes"]["rank2_terminal_adjoint_fp64"] for r in regs], "d-", color="#2e8b57", label="Rank-2 Terminal Adjoint")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.6)
    ax.set_ylabel("Retained Representation Size (Bytes, log)")
    ax.set_title("A. Sparse vs Kron Storage Crossover (§22)")
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel B: Amortized Total Wall Time `build + Q * query` (N=1024,|T|=16 vs N=256,|T|=160)
    ax = axes[1]
    qs = [1, 10, 50, 500]
    reg_small_t = next(r for r in regs if r["N"] == 1024 and r["T"] == 16)
    reg_large_t = next(r for r in regs if r["N"] == 256 and r["T"] == 160)
    ax.loglog(qs, [reg_small_t["amortized_total_us"][f"Q_{q}"]["sparse_cholesky_total_us"] for q in qs], "s--", color="#1f77b4", label="N=1024,T=16 Sparse Chol")
    ax.loglog(qs, [reg_small_t["amortized_total_us"][f"Q_{q}"]["dense_kron_total_us"] for q in qs], "o-", color="#1f77b4", label="N=1024,T=16 Dense Kron")
    ax.loglog(qs, [reg_large_t["amortized_total_us"][f"Q_{q}"]["sparse_cholesky_total_us"] for q in qs], "s--", color="#bf616a", label="N=256,T=160 Sparse Chol")
    ax.loglog(qs, [reg_large_t["amortized_total_us"][f"Q_{q}"]["dense_kron_total_us"] for q in qs], "o-", color="#bf616a", label="N=256,T=160 Dense Kron")
    ax.loglog(qs, [reg_large_t["amortized_total_us"][f"Q_{q}"]["rank2_observable_total_us"] for q in qs], "^-", color="#2e8b57", label="N=256,T=160 Rank-2 Obs")
    ax.set_xlabel("Number of Terminal Queries Q")
    ax.set_ylabel("Total Build + Query Time (us, log)")
    ax.set_title("B. Multi-Query Amortization Crossover (§22)")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel C: 100,000-Orbit Multi-Chunk Mod-5 G_400 Survivor Census
    ax = axes[2]
    m5 = r6["streamed_mod5_stage2_3_survivor_census_2"]
    chunks = m5["chunk_manifests_10x10k"]["chunks"]
    c_ids = [f"Ch{c['chunk_id']}" for c in chunks]
    survs = [c["stage1_survivors"] for c in chunks]
    bars = ax.bar(c_ids, survs, color="#6a5acd", width=0.58)
    ax.axhline(np.mean(survs), color="#bf616a", ls="--", lw=1.2, label=f"Mean {np.mean(survs):.1f} / 10k (99.829% Closed)")
    ax.set_ylim(0, max(survs) * 1.35)
    ax.set_ylabel("Stage-1 Survivors per 10,000-Orbit Chunk")
    ax.set_title("C. 100,000-Orbit Mod-5 Census (171/171 Audited in Q)")
    ax.legend(loc="upper right")
    for b, v in zip(bars, survs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=7.8)

    out = out_dir / "fig_p06_sparse_kron_amortization_and_mod5_100k_census_2026_12_15.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase P publication figures from JSON receipts.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Target directory for PNG figures.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    r1 = _load("phase_p_reconciliation0_typed_bpl2_came2_dot2_and_248k_sound1.json")
    r2 = _load("info_accessibility_frontier0_irreducible_vs_decoder0_and_qwen_disjoint1.json")
    r3 = _load("fused_kernels0_hier_simd_exact2_packed_wrpr3_and_phys_coupling0.json")
    r4 = _load("causal_law_emergence0_grokking_4k_1_precision_law0_and_lie_mobius0.json")
    r5 = _load("kimi_compositional_visibility0_conditional_redundancy0_and_native_lattice0.json")
    r6 = _load("sparse_kron_amortization1_and_streamed_mod5_survivor_census2.json")

    paths = [
        gen_fig_p01(r1, args.out_dir),
        gen_fig_p02(r2, args.out_dir),
        gen_fig_p03(r3, args.out_dir),
        gen_fig_p04(r4, args.out_dir),
        gen_fig_p05(r5, args.out_dir),
        gen_fig_p06(r6, args.out_dir),
    ]
    for p in paths:
        print(f"[OK] Wrote {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
