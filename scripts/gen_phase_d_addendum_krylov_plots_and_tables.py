"""Generate receipt-driven Phase D Addendum figures (`fig_d13`..`fig_d16`) and
programmatic Markdown summary tables from `logs/research_2026_12_07e/krylov_representation0_and_operator_cost0.json`."""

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
RECEIPT_PATH = ROOT / "logs" / "research_2026_12_07e" / "krylov_representation0_and_operator_cost0.json"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 11.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig_d13(rec: dict[str, Any], out_dir: Path) -> Path:
    ops = rec["part2_structured_operator_cost0"]["operators_7x_strategies"]
    cond = rec["part2_structured_operator_cost0"]["conditioning_and_quantization_sweep"]
    under = rec["part2_structured_operator_cost0"]["claude_2304_monomial_float64_underflow_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # Panel A: 7 structured operators latency comparison
    op_order = [
        ("ForwardShift_Jn", "Forward Shift $J_n$", "explicit_dense_powers", "matrix_free_horner", "closed_form_fft_toeplitz"),
        ("CyclicShift_Cn", "Cyclic Shift $C_n$", "explicit_dense_powers", "matrix_free_horner", "closed_form_fft_dft"),
        ("PlaneRotations_2x2_RoPE", "2x2 Plane Rot. $R(\\theta)$", "explicit_dense_powers", "matrix_free_2x2_horner", "closed_form_R_k_theta"),
        ("Circulant_Operator", "Circulant $\\mathrm{Circ}(a)$", "explicit_dense_powers", "dense_horner", "closed_form_fft_spectral"),
        ("Diagonal_GridMultiplication", "Diagonal Grid $M_u$", "explicit_dense_powers", "matrix_free_horner", "closed_form_vectorized_horner"),
        ("Kronecker_2D_Laplacian_16x16", "2D Laplacian $L_{16\\times 16}$", "explicit_dense_powers", "matrix_free_2d_stencil_horner", "chebyshev_3term_stencil"),
        ("ClaudeBlock_SparseNilpotent_n258", "Claude Block $S_{258}$", "explicit_dense_powers", "reorthogonalized_arnoldi_basis_gen", "sparse_csr_horner"),
    ]

    y_pos = np.arange(len(op_order))
    h = 0.25
    v_pow = [ops[k]["latency_us"][c1] for k, _, c1, _, _ in op_order]
    v_mid = [ops[k]["latency_us"][c2] for k, _, _, c2, _ in op_order]
    v_fast = [ops[k]["latency_us"][c3] for k, _, _, _, c3 in op_order]

    ax1.barh(y_pos + h, v_pow, height=h, color="#c0392b", alpha=0.88, label="Explicit Dense Matrix Powers")
    ax1.barh(y_pos, v_mid, height=h, color="#e67e22", alpha=0.88, label="Matrix-Free Horner / Reorth. Arnoldi")
    ax1.barh(y_pos - h, v_fast, height=h, color="#1f77b4", alpha=0.92, label="Closed-Form $R(k\\theta)$ / FFT / Sparse Fast")

    for idx, (vp, vf) in enumerate(zip(v_pow, v_fast)):
        sp = vp / max(vf, 1e-9)
        ax1.text(vf * 1.15, y_pos[idx] - h, f"{sp:.0f}x faster", va="center", ha="left", fontsize=7.8, color="#0b4f6c", fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(8.0, 9.0e4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _, _, _ in op_order])
    ax1.invert_yaxis()
    ax1.set_xlabel("Evaluation Latency for Degree $m = 48$ ($\\mu$s, log scale)")
    ax1.set_title("A. Structured Operator Calculus Speedup ($n = 256..258, m = 48$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel B: Conditioning & quantized coefficient blowup
    degs = [r["degree_m"] for r in cond]
    m_fp64 = [r["monomial_fp64_rmse"] for r in cond]
    m_q8 = [r["monomial_q8_rmse"] for r in cond]
    m_q16 = [r["monomial_q16_rmse"] for r in cond]
    c_q8 = [r["chebyshev_q8_rmse"] for r in cond]
    c_q16 = [r["chebyshev_q16_rmse"] for r in cond]

    ax2.plot(degs, m_q8, "s--", color="#c0392b", lw=2.0, label="Monomial Krylov (8-bit coeffs, $\\kappa_2 \\to 4.9\\times 10^{17}$)")
    ax2.plot(degs, m_q16, "^-.", color="#e67e22", lw=1.8, label="Monomial Krylov (16-bit coeffs)")
    ax2.plot(degs, c_q8, "o--", color="#2980b9", lw=1.9, label="3-Term Chebyshev Clenshaw (8-bit, $\\kappa_2 \\leq 9.8$)")
    ax2.plot(degs, c_q16, "d-", color="#27ae60", lw=2.1, label="3-Term Chebyshev Clenshaw (16-bit)")
    ax2.plot(degs, m_fp64, "k:", lw=1.4, alpha=0.75, label="Unquantized FP64 Reference")

    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 1e3)
    ax2.set_xlabel("Polynomial / Krylov Degree $m$")
    ax2.set_ylabel("Reconstruction RMSE on Runge $1 / (1 + 9 u^2)$ (log scale)")
    ax2.set_title("B. Monomial Vandermonde Collapse vs 3-Term Chebyshev Conditioning")
    ax2.annotate(
        f"Claude $n=2304$ raw $S^m e_0$:\n$\\|\\cdot\\|_2^2$ underflows @ $m = {under['observed_float64_l2_norm_sq_underflow_degree']}$,\nvector $= 0$ @ $m = {under['observed_float64_vector_allzero_underflow_degree']} \\ll 2304$",
        xy=(20, m_q16[4]),
        xytext=(5.0, 18.0),
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff8e7", "ec": "#d35400", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d35400", "lw": 1.1},
    )
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.7)

    fig.tight_layout(pad=1.4)
    out_p = out_dir / "fig_d13_structured_operator_cost_and_conditioning_2026_12_07.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def plot_fig_d14(rec: dict[str, Any], out_dir: Path) -> Path:
    p3 = rec["part3_krylov_dct_inpainting_deconfounding"]
    arms = p3["arms_7way_causal_deconfounding"]
    tik_ref = p3["full_space_tikhonov_reference_missing_rmse_mean"]
    trap = p3["noncyclic_invariant_subspace_trap_control"]
    kac = p3["kac_gaussian_polynomial_root_audit_deg64"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # Panel A: 50%-masked 2D DCT inpainting RMSE vs real subspace rank
    a1 = arms["Arm1_ClaudeBlock_Canonical_e0_Arnoldi"]
    a2 = arms["Arm2_TrivialShift_Jn_Canonical_e0"]
    a3 = arms["Arm3_Direct_2D_DCT_LowPass"]
    a4 = arms["Arm4_ClaudeBlock_ComplexGaussian"]
    a5 = arms["Arm5_TrivialShift_Jn_ComplexGaussian"]

    ax1.plot([r["real_rank"] for r in a3], [r["missing_pixel_rmse_mean"] for r in a3], "-", color="#95a5a6", lw=4.2, alpha=0.55, label="Arm 3: Direct 2D DCT Low-Pass (no operator)")
    ax1.plot([r["real_rank"] for r in a2], [r["missing_pixel_rmse_mean"] for r in a2], "s--", color="#27ae60", lw=2.0, ms=5.5, label="Arm 2: Trivial Shift $J_n + e_0$ (0.0 diff vs DCT)")
    ax1.plot([r["real_rank"] for r in a1], [r["missing_pixel_rmse_mean"] for r in a1], "o:", color="#1f77b4", lw=1.9, ms=4.2, label="Arm 1: Claude Block $S + e_0$ (exact match)")
    ax1.plot([r["real_rank"] for r in a4], [r["missing_pixel_rmse_mean"] for r in a4], "^-", color="#c0392b", lw=2.0, ms=5.0, label="Arm 4: Claude Block $S +$ Complex Gaussian")
    ax1.plot([r["real_rank"] for r in a5], [r["missing_pixel_rmse_mean"] for r in a5], "v--", color="#8e44ad", lw=1.7, ms=4.5, label="Arm 5: Trivial Shift $J_n +$ Complex Gaussian")
    ax1.axhline(tik_ref, color="#2c3e50", ls="-.", lw=1.3, label=f"Full-Space Tikhonov Ref ({tik_ref:.4f})")

    ax1.annotate(
        "Optimal 2D DCT low-pass\n(rank 64/324 = 19.8%, RMSE 0.0280;\n0% from ISP coupled-block $S$)",
        xy=(64, 0.028),
        xytext=(82, 0.145),
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eef9f1", "ec": "#27ae60", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#27ae60", "lw": 1.1},
    )
    ax1.annotate(
        "Kac plateau until 100% rank\n(rank 312/324 = 96.3%: RMSE 0.505;\ncollapses only at full rank 324/324)",
        xy=(312, 0.505),
        xytext=(125, 0.415),
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fdf0ed", "ec": "#c0392b", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.1},
    )

    ax1.set_xlim(0, 334)
    ax1.set_ylim(0.0, 0.62)
    ax1.set_xlabel("Realified Subspace Dimension / Rank (out of $n = 324 = 18\\times 18$)")
    ax1.set_ylabel("50%-Masked Missing-Pixel Inpainting RMSE (5-mask mean)")
    ax1.set_title("A. Deconfounding Canonical vs Gaussian 2D DCT Inpainting")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.53), frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Causal Kac root-location rescue (full-data projection RMSE, log scale)
    a6 = arms["Arm6_Shift_OuterSeed_MinPhase_RootAt2p0"]
    a7 = arms["Arm7_Shift_InnerRoot2Tap_RootAt0p5"]

    ax2.plot([r["real_rank"] for r in a1], [max(r["full_data_projection_rmse"], 1e-16) for r in a1], "o-", color="#1f77b4", lw=2.0, ms=4.8, label="Canonical $e_0$ ($X(z) = 1$, no unit-disk roots)")
    ax2.plot([r["real_rank"] for r in a6], [max(r["full_data_projection_rmse"], 1e-16) for r in a6], "d--", color="#16a085", lw=2.1, ms=5.2, label="Arm 6: Minimum-Phase Outer Seed ($\\tilde{x}_k = 0.5^k$, root $2.0 > 1$)")
    ax2.plot([r["real_rank"] for r in a4], [max(r["full_data_projection_rmse"], 1e-16) for r in a4], "^-", color="#c0392b", lw=1.9, ms=4.8, label=f"Arm 4: Gaussian Kac Seed ({kac['fraction_inside_unit_disk']*100:.0f}% roots inside $|z|<1$)")
    ax2.plot([r["real_rank"] for r in a7], [max(r["full_data_projection_rmse"], 1e-16) for r in a7], "s-.", color="#d35400", lw=1.9, ms=4.8, label="Arm 7: Inner-Root 2-Tap $1 - 2z$ (root $z = 0.5 < 1$, float64 loss)")
    ax2.scatter([trap["realified_rank"]], [trap["full_data_projection_rmse"]], marker="X", s=95, color="#2c3e50", zorder=6, label=f"Non-Cyclic $\\ker(S^{{10}})$ Trap (halts at rank {trap['realified_rank']})")

    ax2.set_yscale("log")
    ax2.set_xlim(0, 334)
    ax2.set_ylim(3e-16, 2.0)
    ax2.set_xlabel("Realified Subspace Dimension / Rank (out of $n = 324$)")
    ax2.set_ylabel("Full-Data Orthogonal Projection RMSE (log scale)")
    ax2.set_title("B. Causal Mechanism: Kac Unit-Disk Root Inversion in $\\mathbb{C}[z]/(z^n)$")
    ax2.annotate(
        "Outer seed rescues low-degree\ndecay without canonical $e_0$!\n(rank 32 RMSE = 0.0309)",
        xy=(32, 0.0309),
        xytext=(58, 1.5e-6),
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#e8f8f5", "ec": "#16a085", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#16a085", "lw": 1.1},
    )
    ax2.annotate(
        "Inner root $z=0.5$ needs $2^{323} > 2^{53}$ dynamic\nrange $\\Rightarrow$ float64 loses cyclicity (rank 323/324)!",
        xy=(323, 0.457),
        xytext=(92, 1.2e-11),
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fef5e7", "ec": "#d35400", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d35400", "lw": 1.1},
    )
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout(pad=1.4)
    out_p = out_dir / "fig_d14_claude_block_vs_shift_and_kac_deconvolution_2026_12_07.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def plot_fig_d15(rec: dict[str, Any], out_dir: Path) -> Path:
    t8 = rec["part4_krylov_vs_mathematical_bases"]["targets_11way_comparison"]
    t_keys = [
        ("F1_Poly_Deg4", "F1: Poly\nDeg 4"),
        ("F2_Periodic_MultiHarmonic", "F2: Multi-\nHarmonic"),
        ("F3_Runge_NearbyPole", "F3: Runge\n$1/(1+16x^2)$"),
        ("F4_Piecewise_AbsKink", "F4: Kink\n$|x-0.3|-x/4$"),
        ("F5_Compositional_CosTanh", "F5: Composed\n$\\cos(\\pi\\tanh)$"),
        ("F6_RandomGaussian_NegControl", "F6: Noise\n(Neg Ctrl)"),
    ]

    fams = [
        ("Krylov_ClaudeBlock_Gaussian_Seeded_Rank18", "ClaudeBlock + Seeded Gauss (76 B)", "#c0392b"),
        ("Krylov_Monomial_DiagMul_M16_16b", "Krylov Monomial $M_u$ (50-62 B)", "#e67e22"),
        ("Krylov_3TermChebyshev_DiagMul_M16_16b", "Krylov 3-Term Chebyshev (50-62 B)", "#2980b9"),
        ("Legendre_Multiband_WCRD_17modes", "Legendre Multiband WCRD (49 B)", "#16a085"),
        ("Fourier_WCRD_H8_17coeffs", "Fourier WCRD (50 B)", "#8e44ad"),
        ("Pade_Rational_Cheb_4_4_16b", "Pade Rational [4/4] (36 B)", "#d35400"),
        ("Executable_MathIR_DAG_WCRD", "Executable MathIR DAG (0-143 B)", "#27ae60"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.3), gridspec_kw={"width_ratios": [1.32, 1.0]})

    x_idx = np.arange(len(t_keys))
    w = 0.115
    floor_eps = 1e-7
    for f_i, (fk, flbl, fcol) in enumerate(fams):
        offset = (f_i - (len(fams) - 1) / 2.0) * w
        vals = [max(t8[tk][fk]["rmse"], floor_eps) for tk, _ in t_keys]
        ax1.bar(x_idx + offset, vals, width=w, color=fcol, alpha=0.90, label=flbl)

    ax1.set_yscale("log")
    ax1.set_ylim(4e-8, 3.5)
    ax1.axhline(floor_eps, color="#27ae60", ls=":", lw=1.2)
    ax1.text(
        0.05,
        1.55e-7,
        "Exact 0.0 RMSE floor (MathIR DAG on F1..F5)",
        fontsize=7.5,
        color="#145a32",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#27ae60", "alpha": 0.90},
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([tl for _, tl in t_keys])
    ax1.set_ylabel("Reconstruction RMSE on $u \\in [-1, 1]$ (log scale)")
    ax1.set_title("A. Byte-Matched Accuracy Across 6 Mathematical Function Classes")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel B: Complete (T, x, c) Byte Budget vs Geometric-Mean Structured RMSE (F1..F5)
    struct_keys = [tk for tk, _ in t_keys[:5]]
    all_fams_b = [
        ("Krylov_ClaudeBlock_ExplicitComplexVec_Rank18", "ClaudeBlock + Raw Complex $x$\n(2,136 B, 249 $\\mu$s)", "#7f1d1d", "X"),
        ("Krylov_ClaudeBlock_Gaussian_Seeded_Rank18", "ClaudeBlock + PRNG Seed $x$\n(76 B, 249 $\\mu$s)", "#c0392b", "^"),
        ("Krylov_Monomial_DiagMul_M16_16b", "Krylov Monomial (59.6 B, 16 $\\mu$s)", "#e67e22", "s"),
        ("Adaptive_PWLinear_Spline_WCRD_11knots", "Adaptive Spline (60 B, 1.4 $\\mu$s)", "#5d6d7e", "P"),
        ("Fourier_WCRD_H8_17coeffs", "Fourier WCRD (50 B, 31 $\\mu$s)", "#8e44ad", "D"),
        ("Legendre_Multiband_WCRD_17modes", "Legendre WCRD (49 B, 32 $\\mu$s)", "#16a085", "v"),
        ("Krylov_3TermChebyshev_DiagMul_M16_16b", "Krylov 3-Term Chebyshev (59.6 B)", "#2980b9", "o"),
        ("Pade_Rational_Cheb_4_4_16b", "Pade [4/4] (36 B, 11 $\\mu$s)", "#d35400", "p"),
        ("Executable_MathIR_DAG_WCRD", "Executable MathIR DAG (98.2 B, exact 0)", "#27ae60", "*"),
    ]

    offsets_txt = {
        "Krylov_ClaudeBlock_ExplicitComplexVec_Rank18": (-155, -24),
        "Krylov_ClaudeBlock_Gaussian_Seeded_Rank18": (9, -8),
        "Krylov_Monomial_DiagMul_M16_16b": (10, -2),
        "Adaptive_PWLinear_Spline_WCRD_11knots": (10, 4),
        "Fourier_WCRD_H8_17coeffs": (10, 8),
        "Legendre_Multiband_WCRD_17modes": (10, -10),
        "Krylov_3TermChebyshev_DiagMul_M16_16b": (10, -21),
        "Pade_Rational_Cheb_4_4_16b": (-10, -35),
        "Executable_MathIR_DAG_WCRD": (10, 4),
    }

    for fk, lbl, col, mk in all_fams_b:
        mean_b = float(np.mean([t8[tk][fk]["total_bytes"] for tk in struct_keys]))
        gmean_rmse = float(
            np.exp(np.mean([math.log(max(t8[tk][fk]["rmse"], floor_eps)) for tk in struct_keys]))
        )
        sz = 155 if mk == "*" else 85
        ax2.scatter([mean_b], [gmean_rmse], color=col, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.5)
        dx, dy = offsets_txt[fk]
        ax2.annotate(
            lbl,
            xy=(mean_b, gmean_rmse),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color=col,
            fontweight="bold" if mk in ("*", "X", "p") else "normal",
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(20, 4200)
    ax2.set_ylim(4e-8, 3.0)
    ax2.set_xlabel("Complete Serialized $(T, x, c)$ Container Bytes (log scale)")
    ax2.set_ylabel("Geometric-Mean RMSE Across F1..F5 (log scale)")
    ax2.set_title("B. Full $(T, x, c)$ Byte Accounting Pareto Frontier")

    fig.tight_layout(pad=1.4)
    out_p = out_dir / "fig_d15_krylov_vs_bases_byte_budget_pareto_2026_12_07.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def plot_fig_d16(rec: dict[str, Any], out_dir: Path) -> Path:
    ops = rec["part2_structured_operator_cost0"]["operators_7x_strategies"]
    under = rec["part2_structured_operator_cost0"]["claude_2304_monomial_float64_underflow_audit"]
    t11 = rec["part4_krylov_vs_mathematical_bases"]["targets_11way_comparison"]
    s_keys = ["F1_Poly_Deg4", "F2_Periodic_MultiHarmonic", "F3_Runge_NearbyPole", "F4_Piecewise_AbsKink", "F5_Compositional_CosTanh"]

    sp_rot = ops["PlaneRotations_2x2_RoPE"]["latency_us"]["explicit_dense_powers"] / ops["PlaneRotations_2x2_RoPE"]["latency_us"]["closed_form_R_k_theta"]
    sp_circ = ops["Circulant_Operator"]["latency_us"]["explicit_dense_powers"] / ops["Circulant_Operator"]["latency_us"]["closed_form_fft_spectral"]
    sp_j = ops["ForwardShift_Jn"]["latency_us"]["explicit_dense_powers"] / ops["ForwardShift_Jn"]["latency_us"]["closed_form_fft_toeplitz"]
    sp_cheb = ops["Diagonal_GridMultiplication"]["latency_us"]["explicit_dense_powers"] / ops["Diagonal_GridMultiplication"]["latency_us"]["chebyshev_clenshaw_3term"]
    ir_evs = [t11[tk]["Executable_MathIR_DAG_WCRD"]["eval_us"] for tk in s_keys]
    ir_bs = [t11[tk]["Executable_MathIR_DAG_WCRD"]["total_bytes"] for tk in s_keys]

    rows = [
        "2x2 Plane Rotations $R(\\theta)^k = R(k\\theta)$ (RoPE / Heavy-Ball)",
        "Circulant / Shift FFT Functional Calculus ($C_n, J_n$)",
        "3-Term Chebyshev Operator Recurrence $T_k(A)x$",
        "Claude Block + Canonical Seed ($S, e_0$) + External 2D DCT",
        "Claude Block + Complex Gaussian Seed ($S, g$)",
        "Executable Compositional MathIR DAG ($f \\circ g$, Poles, Kinks)",
    ]
    cols = [
        "1. Compact $(T,x)$\nMathIR Overhead",
        "2. Outer / Aligned\nSpectral Prior",
        "3. Conditioning &\nLow-Bit Stability",
        "4. Sub-Matrix-Power\nExecution Cost",
        "5. Net Representation\nEconomy Verdict",
    ]
    # Scores: 2 = Economical / Strong PASS, 1 = Qualified / Conditional, 0 = Fails / Dominated
    scores = np.array(
        [
            [2, 2, 2, 2, 2],
            [2, 2, 2, 2, 2],
            [2, 2, 2, 1, 2],
            [2, 1, 1, 1, 0],
            [1, 0, 0, 0, 0],
            [2, 2, 2, 2, 2],
        ],
        dtype=float,
    )
    cell_text = [
        ["26 B schedule", "Exact harmonic", "Unitary ($\\kappa_2 = 1$)", f"{sp_rot:.1f}x speedup", "ECONOMICAL (Exact Lie Hom.)"],
        ["18-20 B rule", "Fourier / Toeplitz", "Unitary / bounded", f"{sp_circ:.0f}x-{sp_j:.0f}x (FFT)", "ECONOMICAL (Fast Convolution)"],
        ["23 B WKRY hdr", "Minimax $[-1,1]$", "$\\kappa_2 \\leq 9.8$ (8-bit OK)", f"{sp_cheb:.0f}x vs powers", "CANONICAL (= Orthogonal Poly)"],
        ["24 B + $e_0$ (0 B)", "100% from 2D DCT", f"$\\|\\cdot\\|_2^2=0$@{under['observed_float64_l2_norm_sq_underflow_degree']}, $v=0$@{under['observed_float64_vector_allzero_underflow_degree']}", "0% gain over DCT", "SUBSUMED ($\\mathcal{K}_m(S,e_0) \\equiv \\mathrm{DCT}$)"],
        ["76 B (2,136 B raw $x$)", "Kac inner roots!", "float64 rank loss", "Needs 100% rank", "NOT ECONOMICAL (0% Compress.)"],
        [f"{min(ir_bs)}-{max(ir_bs)} B WCRD", "Nonlinear + poles", "6 exact contracts", f"{min(ir_evs):.0f}-{max(ir_evs):.0f} $\\mu$s DAG", "DOMINATES Compositional / Poles"],
    ]

    fig, ax = plt.subplots(figsize=(12.6, 4.7))
    cmap = matplotlib.colors.ListedColormap(["#fadbd8", "#fcf3cf", "#d4efdf"])
    ax.imshow(scores, cmap=cmap, aspect="auto", vmin=0, vmax=2)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontweight="bold", fontsize=8.8)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows, fontweight="bold", fontsize=8.7)
    ax.xaxis.tick_top()

    for r in range(len(rows)):
        for c in range(len(cols)):
            txt_col = "#78281f" if scores[r, c] == 0 else ("#7d6608" if scores[r, c] == 1 else "#145a32")
            ax.text(
                c,
                r,
                cell_text[r][c],
                ha="center",
                va="center",
                fontsize=7.3 if c == 4 else 8.0,
                color=txt_col,
                fontweight="bold" if c == 4 else "normal",
            )

    for r in range(len(rows) + 1):
        ax.axhline(r - 0.5, color="#bdc3c7", lw=0.9)
    for c in range(len(cols) + 1):
        ax.axvline(c - 0.5, color="#bdc3c7", lw=0.9)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.suptitle(
        "When Is $u = p(T)x$ Economical? Four Necessary Conditions vs Orthogonal Bases & Executable MathIR",
        y=0.99,
        fontweight="bold",
        fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = out_dir / "fig_d16_operator_calculus_economy_regime_diagram_2026_12_07.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def generate_markdown_tables(rec: dict[str, Any], out_dir: Path) -> Path:
    ops = rec["part2_structured_operator_cost0"]["operators_7x_strategies"]
    p3 = rec["part3_krylov_dct_inpainting_deconfounding"]
    arms = p3["arms_7way_causal_deconfounding"]
    t8 = rec["part4_krylov_vs_mathematical_bases"]["targets_11way_comparison"]

    lines: list[str] = []
    lines.append("# Phase D Addendum Programmatic Receipt Tables (`2026-12-07`)\n")

    # Table 1: STRUCTURED-OPERATOR-COST-0
    lines.append("## Table A1 — `STRUCTURED-OPERATOR-COST-0` (`n = 256..258`, Degree `m = 48`)\n")
    lines.append("| Operator Class | Dense Bytes | Compact / `MathIR` Bytes | Explicit Powers ($\\mu$s) | Matrix-Free Horner ($\\mu$s) | Fast Calculus ($\\mu$s) | Speedup | Max Abs Diff |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    rows_t1 = [
        ("Forward Shift $J_{256}$", ops["ForwardShift_Jn"]["operator_storage_bytes"]["dense_fp64"], f"{ops['ForwardShift_Jn']['operator_storage_bytes']['math_ir_index_rule']} B (rule)", ops["ForwardShift_Jn"]["latency_us"]["explicit_dense_powers"], ops["ForwardShift_Jn"]["latency_us"]["matrix_free_horner"], ops["ForwardShift_Jn"]["latency_us"]["closed_form_fft_toeplitz"], ops["ForwardShift_Jn"]["max_abs_diff_fft_vs_powers"]),
        ("Cyclic Shift $C_{256}$", ops["CyclicShift_Cn"]["operator_storage_bytes"]["dense_fp64"], f"{ops['CyclicShift_Cn']['operator_storage_bytes']['math_ir_mod_index_rule']} B (mod)", ops["CyclicShift_Cn"]["latency_us"]["explicit_dense_powers"], ops["CyclicShift_Cn"]["latency_us"]["matrix_free_horner"], ops["CyclicShift_Cn"]["latency_us"]["closed_form_fft_dft"], ops["CyclicShift_Cn"]["max_abs_diff_fft_vs_powers"]),
        ("Claude Block $S_{258}$ (`nnz=704`)", ops["ClaudeBlock_SparseNilpotent_n258"]["operator_storage_bytes"]["dense_complex128"], f"{ops['ClaudeBlock_SparseNilpotent_n258']['operator_storage_bytes']['parametric_generator_seed_spec']} B (param)", ops["ClaudeBlock_SparseNilpotent_n258"]["latency_us"]["explicit_dense_powers"], ops["ClaudeBlock_SparseNilpotent_n258"]["latency_us"]["sparse_csr_horner"], ops["ClaudeBlock_SparseNilpotent_n258"]["latency_us"]["sparse_csr_horner"], ops["ClaudeBlock_SparseNilpotent_n258"]["max_abs_diff_sparse_horner_vs_dense_powers"]),
        ("Diagonal Grid $M_u$", ops["Diagonal_GridMultiplication"]["operator_storage_bytes"]["dense_fp64"], f"{ops['Diagonal_GridMultiplication']['operator_storage_bytes']['math_ir_linspace_spec']} B (grid)", ops["Diagonal_GridMultiplication"]["latency_us"]["explicit_dense_powers"], ops["Diagonal_GridMultiplication"]["latency_us"]["matrix_free_horner"], ops["Diagonal_GridMultiplication"]["latency_us"]["closed_form_vectorized_horner"], ops["Diagonal_GridMultiplication"]["max_abs_diff_vectorized_vs_powers"]),
        ("2x2 Plane Rotations $R(\\theta)$", ops["PlaneRotations_2x2_RoPE"]["operator_storage_bytes"]["dense_fp64"], f"{ops['PlaneRotations_2x2_RoPE']['operator_storage_bytes']['math_ir_rope_schedule']} B (RoPE)", ops["PlaneRotations_2x2_RoPE"]["latency_us"]["explicit_dense_powers"], ops["PlaneRotations_2x2_RoPE"]["latency_us"]["matrix_free_2x2_horner"], ops["PlaneRotations_2x2_RoPE"]["latency_us"]["closed_form_R_k_theta"], ops["PlaneRotations_2x2_RoPE"]["max_abs_diff_closed_form_vs_powers"]),
        ("Circulant $\\mathrm{Circ}(a)$", ops["Circulant_Operator"]["operator_storage_bytes"]["dense_fp64"], f"{ops['Circulant_Operator']['operator_storage_bytes']['first_column_fp64']} B ($a_0$)", ops["Circulant_Operator"]["latency_us"]["explicit_dense_powers"], ops["Circulant_Operator"]["latency_us"]["dense_horner"], ops["Circulant_Operator"]["latency_us"]["closed_form_fft_spectral"], ops["Circulant_Operator"]["max_abs_diff_fft_vs_powers"]),
        ("2D Laplacian $L_{16\\times 16}$", ops["Kronecker_2D_Laplacian_16x16"]["operator_storage_bytes"]["dense_fp64"], f"{ops['Kronecker_2D_Laplacian_16x16']['operator_storage_bytes']['math_ir_2d_stencil']} B (stencil)", ops["Kronecker_2D_Laplacian_16x16"]["latency_us"]["explicit_dense_powers"], ops["Kronecker_2D_Laplacian_16x16"]["latency_us"]["matrix_free_2d_stencil_horner"], ops["Kronecker_2D_Laplacian_16x16"]["latency_us"]["matrix_free_2d_stencil_horner"], ops["Kronecker_2D_Laplacian_16x16"]["max_abs_diff_stencil_vs_powers"]),
    ]
    for name, db, cb, t_pow, t_hor, t_fast, diff in rows_t1:
        lines.append(f"| {name} | {db:,} B | {cb} | {t_pow:.1f} | {t_hor:.1f} | {t_fast:.1f} | {t_pow/t_fast:.1f}x | `{diff:.2e}` |")

    # Table 2: 7-arm 2D DCT deconfounding
    lines.append("\n## Table A2 — `KRYLOV-REPRESENTATION-0` Part A: 7-Arm Causal Deconfounding (`n = 324 = 18x18`)\n")
    lines.append("| Arm (`Operator + Seed`) | Rank @ $m=15$ | Miss RMSE @ $m=15$ | Rank @ $m=31$ | Miss RMSE @ $m=31$ | Rank @ $m=63$ | Miss RMSE @ $m=63$ | Near-Full Rank ($96\\%+$) Miss RMSE | Full-Rank ($324$) Proj RMSE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _find_deg(arr: list[dict[str, Any]], d: int) -> dict[str, Any]:
        for item in arr:
            if item["degree_m"] == d:
                return item
        return arr[-2]

    arm_labels = [
        ("Arm1_ClaudeBlock_Canonical_e0_Arnoldi", "1. Claude Block $S + e_0$"),
        ("Arm2_TrivialShift_Jn_Canonical_e0", "2. Trivial Shift $J_n + e_0$"),
        ("Arm3_Direct_2D_DCT_LowPass", "3. Direct 2D DCT Low-Pass"),
        ("Arm4_ClaudeBlock_ComplexGaussian", "4. Claude Block $S +$ Complex Gaussian"),
        ("Arm5_TrivialShift_Jn_ComplexGaussian", "5. Trivial Shift $J_n +$ Complex Gaussian"),
        ("Arm6_Shift_OuterSeed_MinPhase_RootAt2p0", "6. Shift $J_n +$ Outer Seed ($0.5^k, z_{\\mathrm{root}}=2.0$)"),
        ("Arm7_Shift_InnerRoot2Tap_RootAt0p5", "7. Shift $J_n +$ Inner Seed ($1-2z, z_{\\mathrm{root}}=0.5$)"),
    ]
    for ak, albl in arm_labels:
        arr = arms[ak]
        r15, r31, r63 = _find_deg(arr, 15), _find_deg(arr, 31), _find_deg(arr, 63)
        r_nf = arr[-2]
        r_end = arr[-1]
        lines.append(
            f"| {albl} | {r15['real_rank']} | `{r15['missing_pixel_rmse_mean']:.4f}` | {r31['real_rank']} | `{r31['missing_pixel_rmse_mean']:.4f}` | {r63['real_rank']} | `{r63['missing_pixel_rmse_mean']:.4f}` | `{r_nf['missing_pixel_rmse_mean']:.4f}` (rk {r_nf['real_rank']}) | `{r_end['full_data_projection_rmse']:.2e}` (rk {r_end['real_rank']}) |"
        )

    # Table 3: Complete (T, x, c) byte budget across 11 arms x 6 targets
    lines.append("\n## Table A3 — `KRYLOV-REPRESENTATION-0` Part B: Complete `(T, x, c)` Byte-Budget & Accuracy Matrix (`11` Arms)\n")
    lines.append("| Representation Family | Mean Bytes (F1..F5) | Eval ($\\mu$s) | F1 Poly4 RMSE | F2 Harmonic RMSE | F3 Runge Pole RMSE | F4 Abs Kink RMSE | F5 $\\cos(\\pi\\tanh)$ RMSE | F6 Noise RMSE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    fam_rows = [
        ("Krylov_Monomial_DiagMul_M16_16b", "Krylov Monomial $M_u$ (`WKRY` 16b)"),
        ("Krylov_3TermChebyshev_DiagMul_M16_16b", "Krylov 3-Term Chebyshev (`WKRY` 16b)"),
        ("Krylov_Shift_Canonical_DCT_M16_16b", "Krylov Shift/Claude $+ e_0$ 1D DCT (`WKRY` 16b)"),
        ("Krylov_Shift_OuterSeed_DCT_M16_16b", "Krylov Shift $+$ Outer $0.5^k$ 1D DCT (`WKRY` 16b)"),
        ("Krylov_ClaudeBlock_Gaussian_Seeded_Rank18", "ClaudeBlock + Seeded Gauss (`WKRY` rk 18)"),
        ("Krylov_ClaudeBlock_ExplicitComplexVec_Rank18", "ClaudeBlock + Raw Complex $x$ (`WKRY` rk 18)"),
        ("Fourier_WCRD_H8_17coeffs", "Fourier Basis (`WCRD` 17 coeffs)"),
        ("Legendre_Multiband_WCRD_17modes", "Legendre Multiband (`WCRD` 8x16b+9x8b)"),
        ("Adaptive_PWLinear_Spline_WCRD_11knots", "Adaptive PW-Linear Spline (`WCRD` 11 knots)"),
        ("Pade_Rational_Cheb_4_4_16b", "Pade Rational `[4/4]` (`WPAD` Chebyshev 16b)"),
        ("Executable_MathIR_DAG_WCRD", "Executable `MathIR` DAG (`WCRD` / `0 B` null)"),
    ]
    s_keys = ["F1_Poly_Deg4", "F2_Periodic_MultiHarmonic", "F3_Runge_NearbyPole", "F4_Piecewise_AbsKink", "F5_Compositional_CosTanh"]
    for fk, flbl in fam_rows:
        mb = float(np.mean([t8[tk][fk]["total_bytes"] for tk in s_keys]))
        mev = float(np.mean([t8[tk][fk]["eval_us"] for tk in s_keys]))
        cells = [f"`{t8[tk][fk]['rmse']:.2e}`" if t8[tk][fk]["rmse"] > 0 else "`0.0`" for tk in s_keys + ["F6_RandomGaussian_NegControl"]]
        lines.append(f"| {flbl} | {mb:.1f} B | {mev:.1f} | {' | '.join(cells)} |")

    out_md = out_dir / "phase_d_addendum_krylov_tables.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    p13 = plot_fig_d13(rec, args.out_dir)
    p14 = plot_fig_d14(rec, args.out_dir)
    p15 = plot_fig_d15(rec, args.out_dir)
    p16 = plot_fig_d16(rec, args.out_dir)
    pmd = generate_markdown_tables(rec, args.out_dir)
    for p in (p13, p14, p15, p16, pmd):
        print(f"Generated {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
