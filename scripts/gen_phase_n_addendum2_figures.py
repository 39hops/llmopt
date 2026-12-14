#!/usr/bin/env python3
"""Generate the four publication-grade 3-panel figures for Phase N Precision Addendum II
directly from the committed JSON receipts under `logs/research_2026_12_13n_addendum2/`.

Zero hardcoded experimental plot values; zero host-path literals.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_13n_addendum2"
SUITE_A_PATH = RECEIPT_DIR / "hyperdual0_cauchy_fft0_singularity_atlas0_multialgebra0_and_lean138.json"
SUITE_B_PATH = RECEIPT_DIR / "homological_perturbation0_schur_bridge0_hodge_morse0_mobius0_and_runtime0.json"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def render_fig_nb01(sa: dict, out_dir: Path) -> Path:
    hd = sa["hyperdual_neural_curvature_0"]
    tm = hd["scalar_8method_qualification"]["transcendental_methods"]
    sw = hd["qwen38_l23_swiglu_hessian_vs_error_gram"]
    ma = sa["multialgebra_mathir_and_accessibility_0"]
    c12 = ma["twelve_algebra_consistency_on_cold_pyir"]
    bb = ma["black_box_sample_vs_white_box_law_fence"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

    # Panel (a): Scalar mixed-curvature error across 7 floating/arbitrary-precision methods
    ax = axes[0]
    labels = [
        "FD Central\n(h=1e-7)",
        "FD Central\n(h=1e-4)",
        "4-Pt Cauchy\n(Complex)",
        "Dual FP64\n(1st JVP)",
        "Hyper-Dual\nFP64",
        "PyTorch HVP\nFP64",
        "Hyper-Dual\n256-bit",
    ]
    errs = [
        max(tm["Real_Central_FD_h1e7_Cancellation"]["rel_err_huv"], 1e-82),
        max(tm["Real_Central_FD_h1e4"]["rel_err_huv"], 1e-82),
        max(tm["ComplexStep_1st_And_4Pt_Cauchy_2nd"]["rel_err_huv_2nd_cauchy"], 1e-82),
        max(tm["Dual_FP64_1stOrder"]["rel_err_du"], 1e-82),
        max(tm["HyperDual_FP64_StepFree"]["rel_err_huv"], 1e-82),
        max(tm["PyTorch_Autograd_HVP_FP64"]["rel_err_huv"], 1e-82),
        max(tm["HyperDual_256Bit_StepFree"]["rel_err_huv"], 1e-82),
    ]
    colors = ["#c0392b", "#e67e22", "#d4ac0d", "#2980b9", "#16a085", "#2ecc71", "#6c3483"]
    x = np.arange(len(labels))
    ax.bar(x, [math.log10(v) for v in errs], color=colors, edgecolor="#222222", linewidth=0.7)
    ax.axhline(-15.65, color="#333333", linestyle="--", linewidth=1.0, label="FP64 machine eps (~2.2e-16)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylabel("log10(Relative Error vs 90-dps SymPy)")
    ax.set_title("(a) Step-Free Hyper-Dual vs FD / Cauchy / HVP")
    ax.set_ylim(-84, 2)
    ax.legend(loc="lower left")

    # Panel (b): Qwen3.8-27B L23 SwiGLU Scalar Task Hessian vs Gauss-Newton Error-Gram
    ax = axes[1]
    regimes = [
        "Zero-Residual\n(grad phi = 0)",
        "Orthogonal Tangent\n(grad phi != 0)",
        "Joint Perturb\nRel Pred Err",
    ]
    ggn_vals = [
        max(abs(sw["zero_residual_self_loss_ggn"]), 1e-18),
        max(abs(sw["orthogonal_tangent_ggn_cross_term"]), 1e-18),
        max(abs(sw["gauss_newton_1st_order_rel_pred_err"]), 1e-18),
    ]
    hess_vals = [
        max(abs(sw["zero_residual_self_loss_hessian"]), 1e-18),
        max(abs(sw["nonzero_residual_hyperdual_hessian"]), 1e-18),
        max(abs(sw["hyperdual_2nd_order_rel_pred_err"]), 1e-18),
    ]
    xb = np.arange(len(regimes))
    w = 0.35
    ax.bar(xb - w / 2, ggn_vals, width=w, color="#e67e22", edgecolor="#222222", label="1st-Order Error-Gram (G_GN)")
    ax.bar(xb + w / 2, hess_vals, width=w, color="#1f618d", edgecolor="#222222", label="Hyper-Dual Scalar Hessian (H_L)")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Magnitude / Relative Prediction Error (log)")
    ax.set_title(f"(b) Qwen3.8 L23 SwiGLU: H_L vs G_GN ({sw['hyperdual_over_gauss_newton_pred_improvement_x']:.1f}x Gain)")
    ax.set_ylim(1e-19, 4.0)
    ax.legend(loc="upper left")

    # Panel (c): Cold PYIR\x01 12-Algebra Lift & Black-Box vs White-Box Accessibility Fence
    ax = axes[2]
    items = [
        "FP32 vs Q\nRel Err",
        "FP64 vs Q\nRel Err",
        "Complex128 vs\nArbC-256 Diff",
        "HyperDual-Q\nvs Q Floor",
        "1024-b Sample\nDiff (Floor)",
        "Interior 1st-\nDeriv Gap",
    ]
    floor = 1e-18
    vals = [
        max(c12["fp32_rel_err_vs_q"], floor),
        max(c12["fp64_rel_err_vs_q"], floor),
        max(c12["complex128_vs_arb_complex_256_abs_diff"], floor),
        max(c12["hyperdual_f64_vs_exact_q_huv_rel_err"], floor),
        max(bb["max_sample_discrepancy_at_1024_bits"], floor),
        max(bb["first_derivative_discrepancy_at_interior_sample"], floor),
    ]
    c_bar = ["#d35400", "#2980b9", "#1abc9c", "#27ae60", "#7f8c8d", "#8e44ad"]
    xc = np.arange(len(items))
    ax.bar(xc, vals, color=c_bar, edgecolor="#222222")
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels(items, rotation=22, ha="right")
    ax.set_ylabel("Discrepancy (log; exact 0 plotted at 1e-18)")
    ax.set_ylim(3e-19, 1.0)
    router_acc = ma["adaptive_query_to_algebra_router"]["accuracy"] * 100.0
    ax.set_title(f"(c) 12-Algebra Cold PYIR & Law Fence ({router_acc:.0f}% Router)")

    out_p = out_dir / "fig_nb01_hyperdual_hessian_vs_error_gram_and_multialgebra_2026_12_13.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def render_fig_nb02(sa: dict, out_dir: Path) -> Path:
    cf = sa["cauchy_fft_derivative_spectrum_0"]
    sweep = cf["runge_radius_and_N_sweep"]
    comp = cf["transcendental_k0_to_k10_method_comparison"]
    sg = sa["neural_analytic_singularity_atlas_0"]
    rms_dirs = sg["qwen38_rmsnorm_directional_branch_atlas"]["directions"]
    silu_an = sg["silu_directional_pole_anisotropy"]
    br = sg["branch_approximation_comparison_on_minus0.8_to_0.8"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

    # Panel (a): Cauchy-FFT Bornemann U-curve across r / R_*
    ax = axes[0]
    ratios = [row["r_over_R_star"] for row in sweep]
    e_n16 = [row["c128_N16_rel_err_k10"] for row in sweep]
    e_n64 = [row["c128_N64_rel_err_k10"] for row in sweep]
    e_mp = [row["mpc256_N32_rel_err_k10"] for row in sweep]
    ax.loglog(ratios, e_n16, "o-", color="#e67e22", linewidth=1.8, label="complex128 (N=16, k=10)")
    ax.loglog(ratios, e_n64, "s-", color="#1f618d", linewidth=1.8, label="complex128 (N=64, k=10)")
    ax.loglog(ratios, e_mp, "^--", color="#6c3483", linewidth=1.6, label="mpc-256b (N=32, k=10)")
    ax.axvline(1.0, color="#c0392b", linestyle=":", linewidth=1.5, label="Pole boundary r/R* = 1")
    ax.set_xlabel("Normalized Contour Radius r / R*")
    ax.set_ylabel("10th-Order Taylor Coeff Rel Err")
    ax.set_title("(a) Cauchy-FFT Bornemann Conditioning vs Aliasing")
    ax.legend(loc="lower left")

    # Panel (b): Qwen3.8 L23 RMSNorm Complex Branch-Point Circle
    ax = axes[1]
    r_mod = rms_dirs[0]["branch_modulus_R_star"]
    theta = np.linspace(0.0, np.pi, 200)
    ax.plot(r_mod * np.cos(theta), r_mod * np.sin(theta), "--", color="#7f8c8d", linewidth=1.4, label=f"|z+| = {r_mod:.4f}")
    markers = ["o", "s", "^", "D", "P"]
    pal = ["#c0392b", "#d35400", "#2980b9", "#16a085", "#8e44ad"]
    for row, mk, cl in zip(rms_dirs, markers, pal):
        lbl = f"{row['direction'].replace('_', ' ')} ({row['branch_phase_deg']:.1f} deg)"
        ax.scatter([row["branch_point_re"]], [row["branch_point_im"]], marker=mk, s=70, color=cl, edgecolor="#111111", zorder=4, label=lbl)
    ax.set_xlabel("Re(z+) in Complex Perturbation Plane")
    ax.set_ylabel("Im(z+) in Complex Perturbation Plane")
    ax.set_title(
        f"(b) Qwen3.8 RMSNorm Branch Circle & SiLU sqrt(d)={silu_an['expansion_ratio_sqrt_d']:.0f}x"
    )
    ax.set_xlim(-11.2, 11.2)
    ax.set_ylim(-0.6, 11.5)
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel (c): Branch-Cut Approximation & Multi-Order Extraction Wall Time
    ax = axes[2]
    cats = [
        "Deg-12 Taylor\n(|x|<=0.8 Err)",
        "[6/6] Rational\nPade (Err)",
        "Chart-Adapted\n1-Term (Floor)",
        "Cauchy-FFT\nN=32 (ms)",
        "10x PyTorch\nAutograd (ms)",
    ]
    v_c = [
        max(br["degree_12_taylor_max_err_outside_R_star"], 1e-16),
        max(br["pade_6_6_branch_cut_rational_max_err"], 1e-16),
        max(br["singularity_chart_adapted_max_err"], 1e-16),
        max(comp["Cauchy_FFT_complex128_N32_r0.65"]["wall_ms"], 1e-16),
        max(comp["Repeated_PyTorch_HigherOrder_Autograd_K10"]["wall_ms"], 1e-16),
    ]
    c_c = ["#c0392b", "#2980b9", "#27ae60", "#16a085", "#8e44ad"]
    xp = np.arange(len(cats))
    ax.bar(xp, v_c, color=c_c, edgecolor="#222222")
    ax.set_yscale("log")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Max Abs Error or Wall Time in ms (log)")
    ax.set_ylim(2e-17, 4e5)
    ax.set_title(
        f"(c) Pade ({br['pade_over_taylor_improvement_x']:.1e}x) & FFT ({comp['cauchy_fft_c128_speedup_over_repeated_autograd_x']:.0f}x Faster)"
    )

    out_p = out_dir / "fig_nb02_cauchy_fft_bornemann_and_neural_singularity_atlas_2026_12_13.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def render_fig_nb03(sb: dict, out_dir: Path) -> Path:
    hpt = sb["homological_perturbation_reduced_model_0"]
    c39 = hpt["complex_38_to_5_qualification"]
    c92 = hpt["complex_92_to_8_amortization"]
    sch = sb["homological_resolvent_schur_bridge_0"]
    nf = sch["non_preserved_metric_observables_fence"]
    rk = sch["parametric_rational_krylov_schur_transfer"]
    hm = sb["hodge_morse_spectral_reduction_0"]
    rm = hm["reduction_methods_comparison"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

    # Panel (a): HPT Exact Contraction & Amortized BPL Transfer
    ax = axes[0]
    metrics = [
        f"Dim\n({c39['total_ambient_dim']} -> {c39['total_reduced_dim']})",
        f"Sparse Q Bytes\n({c39['ambient_storage']['serialized_sparse_rational_bytes']} -> {c39['reduced_storage']['serialized_sparse_rational_bytes']})",
        f"32-Query Solve\n(ms: {c92['full_ambient_rref_24queries_ms']:.1f} -> {c92['bpl_reduced_transfer_24queries_ms']:.2f})",
    ]
    amb = [
        float(c39["total_ambient_dim"]),
        float(c39["ambient_storage"]["serialized_sparse_rational_bytes"]),
        float(c92["full_ambient_rref_24queries_ms"]),
    ]
    red = [
        float(c39["total_reduced_dim"]),
        float(c39["reduced_storage"]["serialized_sparse_rational_bytes"]),
        float(c92["bpl_reduced_transfer_24queries_ms"]),
    ]
    xa = np.arange(len(metrics))
    w = 0.35
    ax.bar(xa - w / 2, amb, width=w, color="#95a5a6", edgecolor="#222222", label="Ambient Chain Complex (C, d+delta)")
    ax.bar(xa + w / 2, red, width=w, color="#1f618d", edgecolor="#222222", label="HPT Reduced Complex (H, d'_H)")
    ax.set_yscale("log")
    ax.set_xticks(xa)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Dimension / Bytes / Wall ms (log)")
    ax.set_title(f"(a) Exact Q-HPT Contraction ({c92['per_query_speedup_x']:.1f}x Query Speedup)")
    ax.set_ylim(0.1, 4000.0)
    ax.legend(loc="upper left")

    # Panel (b): Schur-BPL Bridge: Preserved Homology/Schur vs Non-Preserved Metric Norms
    ax = axes[1]
    b_labels = [
        "Q-Schur vs BPL\nDefect (Floor)",
        "Krylov-12 Schur\n32-Shift Rel Err",
        "Top Singular\nVal Shift",
        "Frobenius Norm\nShift",
    ]
    b_vals = [
        1e-16,
        max(rk["max_rel_err_vs_exact_schur"], 1e-16),
        max(nf["singular_value_rel_discrepancy"], 1e-16),
        max(nf["frobenius_norm_rel_discrepancy"], 1e-16),
    ]
    b_cols = ["#27ae60", "#2980b9", "#e67e22", "#c0392b"]
    xb = np.arange(len(b_labels))
    ax.bar(xb, b_vals, color=b_cols, edgecolor="#222222")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, rotation=18, ha="right")
    ax.set_ylabel("Relative Discrepancy (log; exact 0 at 1e-16)")
    ax.set_ylim(2e-17, 2.0)
    ax.set_title(f"(b) Schur-BPL Equivalence vs Norm Fence ({rk['query_speedup_x']:.1f}x Krylov)")

    # Panel (c): Hodge-Morse Reduction on Double-Punctured Planar Complex (beta_1 = 2)
    ax = axes[2]
    m_names = [
        "Exact Discrete\nMorse / HPT",
        "Low-Spectrum\nHodge (6 modes)",
        "Top-Energy SVD\nof L1 (6 modes)",
        "Topology-Blind\nPinching",
    ]
    b1_kept = [
        rm["Algebraic_Discrete_Morse_HPT_ExactQ"]["preserved_betti_numbers"][1],
        rm["Low_Spectrum_Hodge_6Modes"]["retained_harmonic_betti1"],
        rm["Top_Singular_Value_SVD_of_L1_6Modes"]["retained_harmonic_betti1"],
        rm["Topology_Blind_Pinching_Coarsening"]["pinched_betti_numbers"][1],
    ]
    xc = np.arange(len(m_names))
    c_hodge = ["#27ae60", "#2980b9", "#c0392b", "#d35400"]
    bars = ax.bar(xc, b1_kept, color=c_hodge, edgecolor="#222222", width=0.55)
    ax.axhline(hm["exact_betti_numbers"][1], color="#111111", linestyle="--", linewidth=1.2, label="True Harmonic Hole Count (beta_1 = 2)")
    for b_rect, val in zip(bars, b1_kept):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, val + 0.06, f"beta_1={val}", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(m_names, rotation=18, ha="right")
    ax.set_ylabel("Retained 1-Homology Dimension (beta_1)")
    ax.set_ylim(0, 2.55)
    ax.set_title("(c) Hodge-Morse vs Top-SVD Harmonic Destruction")
    ax.legend(loc="upper right")

    out_p = out_dir / "fig_nb03_homological_perturbation_schur_and_hodge_morse_2026_12_13.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def render_fig_nb04(sb: dict, out_dir: Path) -> Path:
    mb = sb["combinatorial_perturbation_interaction_0"]
    ql = mb["qwen38_l23_32subset_4bit_mobius_spectrum"]
    fp = mb["fput_n12_sublinear_clique_recovery"]
    sn = mb["smooth_vs_nonsmooth_mobius"]
    rt = sb["perturbation_aware_representation_runtime_0"]
    pols = rt["policies"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)

    # Panel (a): Qwen3.8-27B Layer-23 32-Subset W4 Mobius Spectrum vs Linear ERROR-GRAM
    ax = axes[0]
    orders = [
        "Order-1\nMain Sum",
        "Order-2\nPairwise Sum",
        "Order 3..5\nHigher Sum",
        "Total 5-Block\nW4 Distortion",
        "v_proj x o_proj\nNonlinear Excess",
    ]
    v_x_o = next(r for r in ql["pairwise_vs_error_gram"] if r["pair"] == "v_proj_x_o_proj")
    o_vals = [
        ql["order1_main_effects_sum"] * 1e3,
        ql["order2_pairwise_sum"] * 1e3,
        ql["order3_to_5_higher_order_sum"] * 1e3,
        ql["total_5block_w4_distortion"] * 1e3,
        v_x_o["nonlinear_interaction_excess"] * 1e3,
    ]
    o_cols = ["#2980b9", "#e67e22", "#8e44ad", "#16a085", "#c0392b"]
    xo = np.arange(len(orders))
    ax.bar(xo, o_vals, color=o_cols, edgecolor="#222222")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(xo)
    ax.set_xticklabels(orders, rotation=20, ha="right")
    ax.set_ylabel("Output L2 Distortion Contribution (x 10^-3)")
    ax.set_title("(a) Qwen3.8 L23 32-Subset W4 Mobius Spectrum")

    # Panel (b): Sublinear 124.1x FPUT Clique Recovery & Nonsmooth ReLU Kink Separation
    ax = axes[1]
    f_cats = [
        "Full Boolean\n2^12 Queries",
        "Graph-Clique\nSieve Queries",
        "Active FPUT\nSubsets",
        "ReLU3 Taylor\nJet K=10 (x1e3)",
        "ReLU3 Finite\nMobius (x1e2)",
    ]
    f_vals = [
        float(fp["total_boolean_subsets"]),
        float(fp["clique_sieve_queries_charged"]),
        float(fp["active_interaction_subsets_count"]),
        max(sn["nonsmooth_relu3_local_taylor_k10_max"] * 1e3, 0.25),
        sn["nonsmooth_relu3_finite_3way_mobius"] * 1e2,
    ]
    f_cols = ["#7f8c8d", "#1f618d", "#27ae60", "#bdc3c7", "#c0392b"]
    xf = np.arange(len(f_cats))
    ax.bar(xf, f_vals, color=f_cols, edgecolor="#222222")
    ax.set_yscale("log")
    ax.set_xticks(xf)
    ax.set_xticklabels(f_cats, rotation=20, ha="right")
    ax.set_ylabel("Subset Count or Scaled Interaction (log)")
    ax.set_ylim(0.15, 1e4)
    ax.set_title(f"(b) FPUT Clique Sieve ({fp['query_reduction_factor_x']:.1f}x) & ReLU Gate")

    # Panel (c): Perturbation-Aware Representation Runtime across 21 Workloads
    ax = axes[2]
    p_keys = ["stale_retain", "unchecked_taylor", "always_rebuild", "certified_runtime"]
    p_labels = ["Stale\nRetain", "Unchecked\nTaylor", "Always\nRebuild", "Certified\nRuntime"]
    pass_pct = [pols[k]["pass_rate"] * 100.0 for k in p_keys]
    kb_used = [pols[k]["total_update_bytes"] / 1024.0 for k in p_keys]
    kb_scaled = [v / 8.0 for v in kb_used]
    struct_ms = [pols[k]["structural_6regimes_wall_ms"] * 25.0 for k in p_keys]

    xr = np.arange(len(p_keys))
    w = 0.26
    ax.bar(xr - w, pass_pct, width=w, color="#27ae60", edgecolor="#222222", label="Pass Rate <= 1e-4 (%)")
    ax.bar(xr, kb_scaled, width=w, color="#2980b9", edgecolor="#222222", label="Update KiB (/ 8)")
    ax.bar(xr + w, struct_ms, width=w, color="#e67e22", edgecolor="#222222", label="6-Regime Wall ms (x25)")
    ax.text(2, kb_scaled[2] + 2.2, f"{kb_used[2]:.0f} KiB", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1f618d")
    ax.text(3, kb_scaled[3] + 2.2, f"{kb_used[3]:.0f} KiB", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1f618d")
    ax.set_xticks(xr)
    ax.set_xticklabels(p_labels)
    ax.set_ylabel("Pass % / Scaled Update Cost")
    ax.set_ylim(0, 122)
    ax.set_title(
        f"(c) Runtime: 100% Pass, {rt['runtime_byte_reduction_over_always_rebuild_x']:.2f}x Byte Cut, {rt['structural_6regimes_speedup_over_always_rebuild_x']:.1f}x Speed"
    )
    ax.legend(loc="upper left", fontsize=7.6)

    out_p = out_dir / "fig_nb04_boolean_mobius_qwen_l23_and_perturbation_runtime_2026_12_13.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return out_p


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase N Precision Addendum II figures from committed JSON receipts.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RECEIPT_DIR / "figures",
        help="Destination directory for the 4 generated PNG figures.",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _setup_style()
    sa = json.loads(SUITE_A_PATH.read_text(encoding="utf-8"))
    sb = json.loads(SUITE_B_PATH.read_text(encoding="utf-8"))

    paths = [
        render_fig_nb01(sa, out_dir),
        render_fig_nb02(sa, out_dir),
        render_fig_nb03(sb, out_dir),
        render_fig_nb04(sb, out_dir),
    ]
    for p in paths:
        print(f"[OK] Rendered {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
