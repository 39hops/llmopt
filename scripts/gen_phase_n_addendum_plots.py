"""Generate all 4 Phase N Addendum publication figures directly from the committed JSON
receipts under `logs/research_2026_12_13n_addendum/*.json` (`0` hardcoded experimental numbers,
`0` machine-local paths).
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
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_13n_addendum"
DEFAULT_OUT_DIR = RECEIPT_DIR / "plots"


def _load_json(name: str) -> dict:
    return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))


def _style_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "figure.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def build_all_figures(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _style_rc()

    r1 = _load_json("extended_precision_oracle0_exact_dyadic0_and_lean124.json")
    r2 = _load_json("info_loss_decomp0_and_arbprec_complex_step_atlas2.json")
    written: list[Path] = []

    # --------------------------------------------------------------------------
    # Figure NA1: Extended-Precision Neural Oracle (Precision Convergence, KDA Nullspace vs Lattice Floor, Symmetry Decay)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    # Panel A: Multi-precision operator action convergence (`BF16 -> 1024b`)
    ax = axes[0]
    mp_rows = r1["extended_precision_neural_oracle_0"]["multi_precision_operator_convergence"]
    prec_keys = [
        ("BF16", "bf16_seq_rel_l2"),
        ("FP16", "fp16_seq_rel_l2"),
        ("FP32", "fp32_blas_rel_l2"),
        ("FP64", "fp64_rel_l2"),
        ("113b", "prec_113b_rel_l2"),
        ("256b", "prec_256b_rel_l2"),
        ("512b", "prec_512b_rel_l2"),
    ]
    colors_a = ["#1b9e77", "#d95f02", "#2b5c8f", "#7570b3"]
    pick_ops = [0, 2, 3, 4]
    short_names = ["Qwen3.8 L23 q_proj", "Kimi-K3 LatentMoE", "K3.1 DSA weights_proj", "Kimi-K3 QAT MXFP4 w1"]
    xp = np.arange(len(prec_keys))
    for col, idx_op, sname in zip(colors_a, pick_ops, short_names):
        row = mp_rows[idx_op]
        ys = [max(float(row[k]), 1e-170) for _, k in prec_keys]
        ax.semilogy(xp, ys, marker="o", linewidth=1.8, markersize=4.5, color=col, label=sname)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for lbl, _ in prec_keys])
    ax.set_ylabel("Rel L2 error vs exact dyadic truth (log)")
    ax.set_title("A. Retained Operator Precision Convergence")
    ax.legend(loc="upper right", fontsize=6.9)

    # Panel B: Factorized KDA Algebraic Nullspace (`sigma_9`) vs Unfactorized Checkpoint Floor (`sigma_24`)
    ax = axes[1]
    gs = r1["extended_precision_neural_oracle_0"]["gram_squaring_vs_direct_svd_and_nullspace"]
    kda_x = ["FP32\nGram", "FP32\nDirect", "FP64\nDirect", "128b\nJacobi", "256b\nJacobi", "512b\nJacobi"]
    kda_y = [
        max(gs["kda_sigma9_nullspace_ghost_fp32_gram_sqrt"], 1e-170),
        max(gs["kda_sigma9_nullspace_ghost_fp32_direct"], 1e-170),
        max(gs["kda_sigma9_nullspace_ghost_fp64_direct"], 1e-170),
        max(gs["kda_sigma9_nullspace_128b_jacobi"], 1e-170),
        max(gs["kda_sigma9_nullspace_256b_jacobi"], 1e-170),
        max(gs["kda_sigma9_nullspace_512b_jacobi"], 1e-170),
    ]
    q23_floor = [
        gs["qwen38_l23_unfactorized_24x24_sigma24_fp64"],
        gs["qwen38_l23_unfactorized_24x24_sigma24_fp64"],
        gs["qwen38_l23_unfactorized_24x24_sigma24_fp64"],
        gs["qwen38_l23_unfactorized_24x24_sigma24_128b"],
        gs["qwen38_l23_unfactorized_24x24_sigma24_256b"],
        gs["qwen38_l23_unfactorized_24x24_sigma24_256b"],
    ]
    xk = np.arange(len(kda_x))
    ax.semilogy(xk, kda_y, marker="s", linewidth=2.0, color="#cb181d", label="Kimi-K3 KDA fb@fa sigma_9 (exact 0)")
    ax.semilogy(xk, q23_floor, marker="^", linestyle="--", linewidth=1.8, color="#2b5c8f", label="Qwen3.8 q_proj sigma_24 (lattice floor)")
    ax.set_xticks(xk)
    ax.set_xticklabels(kda_x)
    ax.set_ylabel("Trailing singular value magnitude (log)")
    ax.set_title("B. True Nullspace Decay vs Checkpoint Lattice Floor")
    ax.legend(loc="lower left", fontsize=6.8)

    # Panel C: Irrational RoPE SO(2) Exact Symmetry Decay vs Broken-Symmetry Plateau
    ax = axes[2]
    sym_rows = r1["extended_precision_neural_oracle_0"]["irrational_rope_symmetry_vs_broken_plateau"]
    xs = np.arange(len(sym_rows))
    ax.semilogy(
        xs,
        [max(r["exact_rope_so2_symmetry_rel_defect"], 1e-315) for r in sym_rows],
        marker="o",
        linewidth=2.0,
        color="#1b9e77",
        label="Exact RoPE SO(2) (theta=pi/7)",
    )
    ax.semilogy(
        xs,
        [max(r["broken_1e5_anisotropic_rel_defect"], 1e-315) for r in sym_rows],
        marker="D",
        linestyle="--",
        linewidth=1.9,
        color="#d95f02",
        label="Broken 1e-5 anisotropic gauge",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([r["precision"] for r in sym_rows], rotation=22)
    ax.set_ylabel("Relative inner-product invariance defect")
    ax.set_title("C. Exact Irrational Symmetry vs Broken Plateau")
    ax.legend(loc="lower left", fontsize=7.0)

    p1 = out_dir / "fig_na01_extended_precision_oracle_nullspace_and_symmetry_2026_12_13.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    written.append(p1)

    # --------------------------------------------------------------------------
    # Figure NA2: Exact Dyadic Superaccumulator vs Float/Dot2/Ozaki & Certified Interval Arithmetic
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    # Panel A: 7-method accuracy across retained Kimi-K3 (K=7168) and adversarial cancellation fixtures
    ax = axes[0]
    db = r1["exact_dyadic_neural_arithmetic_0"]["seven_method_dot_product_benchmark"]
    pick_fx = [db[0], db[1], db[4], db[5]]
    fx_lbls = ["Qwen3.8\nK=5120", "Kimi-K3\nK=7168", "Adversarial\n2^28 Stall", "Adversarial\n2^60 Cancel"]
    xf = np.arange(len(pick_fx))
    w_bar = 0.18

    def _sr(v: float | None) -> float:
        return 1.0 if v is None else max(float(v), 1e-18)

    ax.bar(xf - 1.5 * w_bar, [_sr(r["rel_err_seq_bf16"]) for r in pick_fx], width=w_bar, label="BF16 Seq", color="#cb181d")
    ax.bar(xf - 0.5 * w_bar, [_sr(r["rel_err_seq_fp32"]) for r in pick_fx], width=w_bar, label="FP32 Seq", color="#d95f02")
    ax.bar(xf + 0.5 * w_bar, [_sr(r["rel_err_dot2_compensated_fp32"]) for r in pick_fx], width=w_bar, label="FP32 Dot2", color="#2b5c8f")
    ax.bar(xf + 1.5 * w_bar, [_sr(r["rel_err_seq_fp64"]) for r in pick_fx], width=w_bar, label="FP64 Seq", color="#7570b3")
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 10.0)
    ax.set_xticks(xf)
    ax.set_xticklabels(fx_lbls)
    ax.set_ylabel("Rel error vs exact Kulisch dyadic (0.0)")
    ax.set_title("A. Dyadic Truth vs Float, Dot2 & Cancellation")
    ax.legend(loc="lower right", fontsize=6.9)

    # Panel B: Kulisch Superaccumulator Bit Width & Speedup vs GCD `Fraction`
    ax = axes[1]
    all_fx_lbls = ["Qwen\n5120", "Kimi\n7168", "MXFP4\n3072", "Smol\n576", "Adv\n2^28", "Adv\n2^60"]
    xb = np.arange(len(db))
    wb2 = 0.34
    b_kul = ax.bar(xb - wb2 / 2, [r["kulisch_peak_accumulator_bits"] for r in db], width=wb2, color="#1b9e77", label="Kulisch aligned int bits")
    ax.bar(xb + wb2 / 2, [r["fraction_peak_numerator_bits"] + r["fraction_peak_denominator_bits"] for r in db], width=wb2, color="#7570b3", label="Fraction num+den bits")
    for b_rect, row in zip(b_kul, db):
        ax.text(
            b_rect.get_x() + b_rect.get_width() / 2,
            b_rect.get_height() + 4,
            f"{row['dyadic_speedup_over_fraction_gcd_x']:.1f}x",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(all_fx_lbls)
    ax.set_ylabel("Peak representation bits (speedup over GCD)")
    ax.set_title("B. Kulisch Width & GCD-Free Dyadic Speedup")
    ax.legend(loc="upper right", fontsize=6.9)

    # Panel C: Outward-Rounded Certified Interval Widths (`mpmath.iv` + `axiom ax::dyi`)
    ax = axes[2]
    iv_rows = r1["exact_dyadic_neural_arithmetic_0"]["certified_outward_interval_nonlinear_enclosures"]["rows"]
    p_iv = [str(r["interval_prec_bits"]) + "b" for r in iv_rows]
    xi = np.arange(len(iv_rows))
    ax.semilogy(xi, [max(r["rmsnorm_max_interval_width"], 1e-170) for r in iv_rows], marker="o", linewidth=1.9, color="#2b5c8f", label="RMSNorm (mpmath.iv)")
    ax.semilogy(xi, [max(r["silu_max_interval_width"], 1e-170) for r in iv_rows], marker="s", linewidth=1.9, color="#1b9e77", label="SiLU (mpmath.iv)")
    ax.semilogy(xi, [max(r["softmax_max_interval_width"], 1e-170) for r in iv_rows], marker="^", linewidth=1.9, color="#d95f02", label="Causal Softmax (mpmath.iv)")
    ax_diff = r1["exact_dyadic_neural_arithmetic_0"]["readonly_axiom_cpp23_differential_verification"]
    if ax_diff.get("axiom_available_locally"):
        dyi_q = ax_diff["fixture_rows"][0]["ax_dyi_outward_intervals"]
        dyi_x = [1, 2, 3]
        dyi_w = [max(dyi_q[f"prec_{pb}"]["interval_width"], 1e-170) for pb in (128, 256, 512)]
        ax.semilogy(dyi_x, dyi_w, marker="D", linestyle="--", linewidth=1.9, color="#cb181d", label="axiom C++23 ax::dyi (128..512b)")
    ax.set_xticks(xi)
    ax.set_xticklabels(p_iv)
    ax.set_ylabel("Certified outward interval width (log)")
    ax.set_title("C. Outward Interval Enclosures (100% Contained)")
    ax.legend(loc="upper right", fontsize=6.8)

    p2 = out_dir / "fig_na02_exact_dyadic_kulisch_axiom_and_intervals_2026_12_13.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    written.append(p2)

    # --------------------------------------------------------------------------
    # Figure NA3: Numerical Information-Loss Decomposition & Joint Weight-Accumulator-Repair Frontier
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    # Panel A: 2D Weight Format x Accumulator Precision Task-Error Frontier
    ax = axes[0]
    g_rows = r2["numerical_information_loss_decomposition_0"]["joint_weight_accumulator_and_structural_repair_frontier"]["grid_rows"]
    g_map = {r["representation"]: r for r in g_rows}
    ex_order = ["BF16_Seq", "FP16_Seq", "FP16_Pairwise", "FP32_Seq", "FP32_Dot2", "Exact_Dyadic"]
    ex_lbls = ["BF16\nSeq", "FP16\nSeq", "FP16\nTree", "FP32\nSeq", "FP32\nDot2", "Exact\nDyadic"]
    xe = np.arange(len(ex_order))
    series_g = [
        ("Uniform_4Bit", "Uniform 4-Bit", "#d95f02", "o", "-"),
        ("Uniform_5Bit", "Uniform 5-Bit", "#7570b3", "s", "--"),
        ("WRPR_v2_4Bit_Plus_r6", "WRPR\\x02 (4b+r6)", "#1b9e77", "D", "-"),
        ("Uniform_8Bit", "Uniform 8-Bit", "#2b5c8f", "^", "-"),
        ("Vendor_BF16", "Vendor BF16", "#cb181d", "v", "-"),
    ]
    for key_r, lbl_r, col_r, mk_r, ls_r in series_g:
        vals = [max(float(g_map[key_r][em]), 1e-9) for em in ex_order]
        ax.semilogy(xe, vals, marker=mk_r, linestyle=ls_r, linewidth=1.85, color=col_r, label=lbl_r)
    ax.set_xticks(xe)
    ax.set_xticklabels(ex_lbls)
    ax.set_ylabel("Task-metric G rel L2 error vs exact BF16")
    ax.set_title("A. Weight Bits x Accumulator Bottleneck Frontier")
    ax.legend(loc="lower left", fontsize=6.7)

    # Panel B: 5-Stage Telescoping Execution Breakdown (`E_act, E_prod, E_acc, E_nonlin, E_crosslayer`)
    ax = axes[1]
    tc = r2["numerical_information_loss_decomposition_0"]["five_stage_telescoping_execution_breakdown"]["cases"]
    st_keys = ["rel_e_act", "rel_e_prod", "rel_e_acc", "rel_e_nonlin", "rel_e_crosslayer"]
    st_lbls = ["E_act", "E_prod", "E_acc", "E_nonlin", "E_cross"]
    xt = np.arange(len(st_keys))
    wt_b = 0.25
    for idx_c, (case_d, lbl_c, col_c) in enumerate(
        zip(
            tc,
            ["Pure BF16 Pipe", "FP32 Mul + BF16 Acc", "FP32 Mul + FP32 Acc"],
            ["#cb181d", "#d95f02", "#1b9e77"],
        )
    ):
        ys_t = [max(float(case_d[sk]), 1e-10) for sk in st_keys]
        ax.bar(xt + (idx_c - 1) * wt_b, ys_t, width=wt_b, color=col_c, label=lbl_c)
    ax.set_yscale("log")
    ax.set_ylim(1e-10, 1.0)
    ax.set_xticks(xt)
    ax.set_xticklabels(st_lbls)
    ax.set_ylabel("Stage relative L2 contribution (1e-10 = exact 0)")
    ax.set_title("B. 5-Stage Telescoping Execution Breakdown")
    ax.legend(loc="upper left", fontsize=6.8)

    # Panel C: Qwen3.8 L22 GatedDeltaNet Recurrent State Horizon Drift (`T = 4..256`)
    ax = axes[2]
    rec_rows = r2["numerical_information_loss_decomposition_0"]["qwen38_l22_gdn_recurrent_horizon_drift"]["rows"]
    xr = np.arange(len(rec_rows))
    ax.semilogy(xr, [r["bf16_state_rel_l2"] for r in rec_rows], marker="o", linewidth=1.9, color="#cb181d", label="BF16 State")
    ax.semilogy(xr, [r["fp16_state_rel_l2"] for r in rec_rows], marker="s", linewidth=1.9, color="#d95f02", label="FP16 State")
    ax.semilogy(xr, [r["fp32_state_rel_l2"] for r in rec_rows], marker="^", linewidth=1.9, color="#2b5c8f", label="FP32 State")
    ax.semilogy(xr, [r["fp64_state_rel_l2"] for r in rec_rows], marker="D", linewidth=1.9, color="#1b9e77", label="FP64 State")
    ax.set_xticks(xr)
    ax.set_xticklabels([f"T={r['horizon_T']}" for r in rec_rows])
    ax.set_ylabel("Rel L2 error vs 256-bit state reference")
    ax.set_title("C. Qwen3.8 L22 GDN Recurrent State Drift")
    ax.legend(loc="center right", fontsize=7.0)

    p3 = out_dir / "fig_na03_info_loss_decomposition_frontier_and_gdn_drift_2026_12_13.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    written.append(p3)

    # --------------------------------------------------------------------------
    # Figure NA4: Arbitrary-Precision Complex-Step Atlas 2 (Step Underflow, Cauchy Higher-Order Jets, Pendulum Puiseux)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    # Panel A: Perturbation step h (1e-1 .. 1e-400) across FD64, complex64, complex128, mpc-256b, mpc-512b
    ax = axes[0]
    sw_rows = r2["arbitrary_precision_complex_step_atlas_2"]["perturbation_step_x_precision_sweep"]
    xs_h = np.arange(len(sw_rows))
    ax.semilogy(xs_h, [max(r["fp64_central_fd_rel_err"], 1e-170) for r in sw_rows], marker="x", linestyle=":", linewidth=1.6, color="#7570b3", label="FP64 Central FD")
    ax.semilogy(xs_h, [max(r["complex64_rel_err"], 1e-170) for r in sw_rows], marker="^", linewidth=1.7, color="#d95f02", label="complex64 (FP32)")
    ax.semilogy(xs_h, [max(r["complex128_rel_err"], 1e-170) for r in sw_rows], marker="o", linewidth=1.9, color="#cb181d", label="complex128 (FP64)")
    ax.semilogy(xs_h, [max(r["mpc_256b_rel_err"], 1e-170) for r in sw_rows], marker="s", linewidth=1.9, color="#2b5c8f", label="mpc-256b")
    ax.semilogy(xs_h, [max(r["mpc_512b_rel_err"], 1e-170) for r in sw_rows], marker="D", linewidth=1.9, color="#1b9e77", label="mpc-512b")
    ax.set_xticks(xs_h[::2])
    ax.set_xticklabels([sw_rows[i]["h_step"] for i in range(0, len(sw_rows), 2)])
    ax.set_ylabel("1st-order JVP rel L2 error on Qwen3.8 L23")
    ax.set_title("A. Step Sweep & IEEE Subnormal Underflow Cliffs")
    ax.legend(loc="lower left", fontsize=6.7)

    # Panel B: Higher-Order Cauchy Root-of-Unity Contour Derivatives (`k = 1..10`)
    ax = axes[1]
    ho_rows = r2["arbitrary_precision_complex_step_atlas_2"]["higher_order_cauchy_contour_derivatives"]["rows"]
    xk_h = np.arange(len(ho_rows))
    ax.semilogy(xk_h, [max(r["complex128_rel_err"], 1e-170) for r in ho_rows], marker="o", linewidth=2.0, color="#cb181d", label="complex128 (53b)")
    ax.semilogy(xk_h, [max(r["mpc_113b_rel_err"], 1e-170) for r in ho_rows], marker="^", linewidth=1.8, color="#d95f02", label="mpc-113b (Binary128)")
    ax.semilogy(xk_h, [max(r["mpc_256b_rel_err"], 1e-170) for r in ho_rows], marker="s", linewidth=1.9, color="#2b5c8f", label="mpc-256b")
    ax.semilogy(xk_h, [max(r["mpc_512b_rel_err"], 1e-170) for r in ho_rows], marker="D", linewidth=1.9, color="#1b9e77", label="mpc-512b")
    ax.set_xticks(xk_h)
    ax.set_xticklabels([f"k={r['derivative_order_k']}" for r in ho_rows])
    ax.set_ylabel("Rel error vs SymPy exact k-th derivative")
    ax.set_title("B. Higher-Order Cauchy Jets: O(u_p/h^k) Wall")
    ax.legend(loc="lower right", fontsize=6.8)

    # Panel C: Near-Singularity Double-Pendulum Puiseux `C^{0, 1/3}` Branch Probing (`t_* - t -> 10^-20`)
    ax = axes[2]
    pb_rows = r2["arbitrary_precision_complex_step_atlas_2"]["near_singularity_puiseux_and_rmsnorm_branch_sweeps"]["double_pendulum_puiseux_c0_1third_sweep"]
    xp_b = np.arange(len(pb_rows))
    ax.semilogy(xp_b, [max(r["complex128_puiseux_exponent_rel_err"], 1e-80) for r in pb_rows], marker="o", linewidth=2.0, color="#cb181d", label="complex128 (+1/3 Puiseux err)")
    ax.semilogy(xp_b, [max(r["mpc_256b_puiseux_exponent_rel_err"], 1e-80) for r in pb_rows], marker="s", linewidth=2.0, color="#1b9e77", label="mpc-256b (+1/3 Puiseux err)")
    ax.set_xticks(xp_b)
    ax.set_xticklabels([r["distance_to_branch_t_star_minus_t"] for r in pb_rows])
    ax.set_xlabel("Branch distance t_* - t")
    ax.set_ylabel("Rel error on Puiseux exponent +1/3")
    ax.set_title("C. Near-Branch S06 Pendulum Puiseux Recovery")
    ax.legend(loc="center left", fontsize=6.9)

    p4 = out_dir / "fig_na04_arbprec_complex_step_cauchy_jets_and_puiseux_2026_12_13.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    written.append(p4)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    written = build_all_figures(args.out_dir)
    for p in written:
        print(f"[OK] Rendered {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
