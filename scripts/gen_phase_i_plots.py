"""Generate 8 publication-grade receipt-driven figures for Phase I (`§§2–14`) directly
from the committed JSON receipts under `logs/research_2026_12_10i/`.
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
REC_DIR = ROOT / "logs" / "research_2026_12_10i"


def _load(name: str) -> dict:
    return json.loads((REC_DIR / name).read_text(encoding="utf-8"))


def generate_all_plots(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "figure.dpi": 170,
        }
    )

    r_lean = _load("phase_i_foundations_ps_and_lean_adaptive_adjoint0.json")
    r_geom = _load("adaptive_geometry0_superposition0_and_multiview0.json")
    r_bdir = _load("bidirectional_search0_and_tangent_adjoint0.json")
    r_spec = _load("shared_spectral0_complex_time0_and_gradflow0.json")
    r_grok = _load("grokking_capacity0_landscape0_and_lang_bridge1.json")

    saved: list[Path] = []

    # ------------------------------------------------------------------
    # Fig I01: Lean 45/45 Verification Ladder + Coifman-Wickerhauser 677 Cuts
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    suites = [
        ("Phase E\nTaylor", r_lean["lean_verification_suites"]["phase_e_taylor_reverification"]["num_theorems_checked"]),
        ("Phase F\nHam/Gronwall", r_lean["lean_verification_suites"]["phase_f_polynomial_hamiltonian_reverification"]["num_theorems_checked"]),
        ("Phase G\nTransc. Sympl.", r_lean["lean_verification_suites"]["phase_g_transcendental_pendulum_reverification"]["num_theorems_checked"]),
        ("Phase H\nDouble Pend.", r_lean["lean_verification_suites"]["phase_h_double_pendulum_reverification"]["num_theorems_checked"]),
        ("Phase I (New)\nFound. P-S", r_lean["lean_verification_suites"]["lean_adaptive_adjoint_spectral_0"]["num_theorems_checked"]),
    ]
    labels_s = [s[0] for s in suites]
    counts_s = [s[1] for s in suites]
    cum_s = np.cumsum(counts_s)
    xs = np.arange(len(suites))
    bars = ax1.bar(xs, counts_s, color=["#5B8FF9", "#5AD8A6", "#5D7092", "#F6BD16", "#E8684A"], width=0.56)
    ax1.plot(xs, cum_s, color="#1D3557", marker="o", lw=2.0, label="Cumulative Verified (45/45)")
    for b, c in zip(bars, counts_s):
        ax1.text(b.get_x() + b.get_width() / 2, c * 0.45, f"{c}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    for x_i, cv in zip(xs, cum_s):
        ax1.text(x_i, cv + 2.0, f"sum={cv}", ha="center", va="bottom", fontsize=8.0, color="#1D3557")
    ax1.set_xticks(xs, labels_s)
    ax1.set_ylim(0, 53)
    ax1.set_ylabel("Machine-Checked Theorems (0 sorry)")
    ax1.set_title("A. Lean 4 v4.33.0-rc2 Verification Suite (45/45 Total)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left")

    cw_sigs = r_geom["adaptive_representation_geometry_0"]["coifman_wickerhauser_n16_exhaustive_verification"]["signals"]
    sig_names = [r["signal"].replace("_", "\n") for r in cw_sigs]
    dp_costs = [r["dp_best_cost"] for r in cw_sigs]
    ex_min = [r["exhaustive_min_cost"] for r in cw_sigs]
    ex_max = [r["exhaustive_max_cost"] for r in cw_sigs]
    x2 = np.arange(len(cw_sigs))
    w = 0.26
    ax2.bar(x2 - w, dp_costs, width=w, color="#2A9D8F", label="Bottom-Up DP O(N log N)")
    ax2.bar(x2, ex_min, width=w, color="#457B9D", label="Exhaustive Min (677 Cuts)")
    ax2.bar(x2 + w, ex_max, width=w, color="#E76F51", alpha=0.8, label="Worst Valid Basis Cut")
    ax2.set_xticks(x2, sig_names)
    ax2.set_ylim(0, max(ex_max) * 1.24)
    ax2.set_ylabel("Additive Shannon Packet Entropy")
    ax2.set_title("B. Coifman-Wickerhauser Best-Basis DP vs All 677 Cuts (N=16)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    p1 = out_dir / "fig_i01_foundations_and_lean45_verification_2026_12_10.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Fig I02: Adaptive Representation Geometry Pre-Fit Dispatch (§3)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    arm_sum = r_geom["adaptive_representation_geometry_0"]["summary_by_arm"]
    arm_order = [
        "Always_Chebyshev",
        "Always_Fourier",
        "Single_Diagnostic_Raw_Rule",
        "PreFit_9Diag_Geometry_Top1",
        "PreFit_9Diag_TwoTry_SelfChecked",
        "Genuine_Fit_All_Portfolio",
    ]
    short_names = [
        "Always Cheb",
        "Always Fourier",
        "1-Diag Rule",
        "PreFit 9-Diag\nTop-1",
        "PreFit 9-Diag\nTwo-Try",
        "Fit-All (8x)\nPortfolio",
    ]
    pass_rates = [100.0 * arm_sum[a]["clean_supported_12_pass_rate_le_0p08"] for a in arm_order]
    wall_ms = [arm_sum[a]["total_discovery_wall_ms"] for a in arm_order]
    unused_calls = [arm_sum[a]["total_unused_fitter_invocations"] for a in arm_order]

    colors_a = ["#8D99AE", "#8D99AE", "#F4A261", "#2A9D8F", "#1D3557", "#E63946"]
    offsets_a = [(-8, 8), (6, -12), (8, 5), (7, 4), (8, -4), (-18, 8)]
    for nm, wm, pr, col, off in zip(short_names, wall_ms, pass_rates, colors_a, offsets_a):
        ax1.scatter(wm, pr, s=115, color=col, zorder=4)
        ax1.annotate(nm.replace("\n", " "), (wm, pr), xytext=off, textcoords="offset points", fontsize=8.0)
    ax1.set_xlim(0, max(wall_ms) * 1.38)
    ax1.set_ylim(25, 108)
    ax1.set_xlabel("Total Discovery + Dispatch Wall Time Across 16 Tasks (ms)")
    ax1.set_ylabel("Clean Supported Accuracy Pass Rate (<= 0.08 RMSE, %)")
    ax1.set_title("A. Pre-Fit 9-Diagnostic Routing Speed vs Accuracy Frontier")
    ax1.grid(alpha=0.28)

    y_pos = np.arange(len(arm_order))
    total_calls = [16.0 * arm_sum[a]["mean_fitter_invocations"] for a in arm_order]
    ax2.barh(y_pos - 0.17, total_calls, height=0.34, color="#457B9D", label="Total Fitter Invocations")
    ax2.barh(y_pos + 0.17, unused_calls, height=0.34, color="#E63946", label="Unused Discarded Fitter Calls")
    for yi, tc, uc in zip(y_pos, total_calls, unused_calls):
        ax2.text(max(tc, uc) + 2.0, yi, f"tot={int(round(tc))}, unused={uc}", va="center", fontsize=8.0)
    ax2.set_yticks(y_pos, short_names)
    ax2.set_xlim(0, max(total_calls) * 1.42)
    ax2.set_xlabel("Runtime Fitter Invocations Across 16 Tasks")
    ax2.set_title("B. Hard Runtime Fitter Invocation Accounting")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    p2 = out_dir / "fig_i02_adaptive_geometry_prefit_routing_2026_12_10.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Fig I03: Classical Frame Superposition (§4) & Multiview Discovery (§6)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    f_rows = r_geom["sparse_representation_superposition_0"]["classical_frame_superposition"]["frame_rows"]
    ms_lat = [6, 12, 18, 24]
    for reg, lbl, col, mk in [
        ("sparse_s2", "Sparse s=2 (OMP)", "#2A9D8F", "o"),
        ("moderate_s5", "Moderate s=5 (OMP)", "#457B9D", "s"),
        ("dense_negative_control_s20", "Dense Control s=20", "#E76F51", "^"),
        ("correlated_negative_control_rho0995_s2", "Correlated rho=0.995 (s=2)", "#D62828", "x"),
    ]:
        vals = [next(r["omp_sparse_rel_rmse"] for r in f_rows if r["latent_dim_m"] == m and r["regime"] == reg) for m in ms_lat]
        ax1.plot(ms_lat, vals, marker=mk, lw=2.0, color=col, label=lbl)
    ax1.set_xticks(ms_lat)
    ax1.set_xlabel("Latent Embedding Dimension m (Encoding p=24 Features)")
    ax1.set_ylabel("Recovered Coefficient Relative RMSE")
    ax1.set_title("A. Classical Frame Superposition vs Sparsity & Coherence")
    ax1.set_ylim(-0.04, 1.34)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="upper right")

    mv_laws = r_geom["multiview_mathematical_discovery_0"]["laws"]
    law_short = ["M1 Cheb\nT10-0.5T3", "M2 Damped\nExpCos", "M3 Aliased\nCos(22pi x)", "M4 Complex\nConj. Pole", "M5 Riccati\nTan(0.95x)", "M6 Nodal\nNon-Ident."]
    x_m = np.arange(len(mv_laws))
    v1_e = [max(r["v1_raw_monomial_n32"]["ood_rmse"], 1e-10) for r in mv_laws]
    v2_e = [max(r["v2_multiview_same_n32"]["ood_rmse"], 1e-10) for r in mv_laws]
    v3_e = [max(r["v3_extra_real_n64"]["ood_rmse"], 1e-10) for r in mv_laws]
    v4_e = [max(r["v4_value_plus_deriv_jet_n32"]["ood_rmse"], 1e-10) for r in mv_laws]
    v5_e = [max(r["v5_complex_circle_n32"]["ood_rmse"], 1e-10) for r in mv_laws]
    bw = 0.16
    ax2.bar(x_m - 2 * bw, v1_e, width=bw, label="V1 Raw Monom (N=32)", color="#8D99AE")
    ax2.bar(x_m - bw, v2_e, width=bw, label="V2 Multiview (Same N=32, +0q)", color="#2A9D8F")
    ax2.bar(x_m, v3_e, width=bw, label="V3 Extra Real (N=64)", color="#457B9D")
    ax2.bar(x_m + bw, v4_e, width=bw, label="V4 Value+Deriv Jet (64q)", color="#F4A261")
    ax2.bar(x_m + 2 * bw, v5_e, width=bw, label="V5 Complex Circle (32q)", color="#6D597A")
    ax2.set_yscale("log")
    ax2.set_xticks(x_m, law_short, fontsize=8.0)
    ax2.set_ylim(1e-11, 250.0)
    ax2.set_ylabel("Off-Grid / OOD RMSE (log scale)")
    ax2.set_title("B. Deterministic Multiview (+0 Queries) vs New Oracle Information")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.4, ncol=2)

    fig.tight_layout()
    p3 = out_dir / "fig_i03_sparse_superposition_and_multiview_2026_12_10.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Fig I04: Bidirectional Guarded Search Meet-in-the-Middle (§7)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    bs_sum = r_bdir["bidirectional_math_search_0"]["summary_by_arm"]
    bs_arms = [
        "Forward_BFS",
        "Backward_Goal_Regression",
        "Bounded_Equality_Saturation",
        "Forward_BestFirst",
        "Bidirectional_BestFirst_SharedTT",
        "Bidirectional_MeetInMiddle_BFS",
        "Specialized_PolyNorm_Oracle",
    ]
    bs_lbls = [
        "Forward BFS",
        "Backward Reg.",
        "Bounded EqSat",
        "Forward Best-1st",
        "Bidir. Best-1st\n(Shared TT)",
        "Bidir. Meet-in-\nMiddle BFS",
        "PolyNorm Oracle\n(2/11 Poly Only)",
    ]
    mean_nodes = [bs_sum[a]["mean_nodes_visited"] for a in bs_arms]
    solved_cnt = [bs_sum[a]["valid_tasks_solved"] for a in bs_arms]
    y_b = np.arange(len(bs_arms))
    cols_b = ["#E76F51", "#E76F51", "#F4A261", "#457B9D", "#2A9D8F", "#1D3557", "#6D597A"]
    ax1.barh(y_b, mean_nodes, color=cols_b, height=0.58)
    for yi, mn, sc in zip(y_b, mean_nodes, solved_cnt):
        ax1.text(mn + 1.5, yi, f"{mn:.1f} nodes ({sc}/11 valid, 0 unsound)", va="center", fontsize=8.0)
    ax1.set_yticks(y_b, bs_lbls)
    ax1.set_xlim(0, max(mean_nodes) * 1.82)
    ax1.set_xlabel("Mean Nodes Visited Across Valid Tasks")
    ax1.set_title("A. 7 Search Arms: Node Expansions & Guarded Soundness")
    ax1.grid(axis="x", alpha=0.25)

    per_rows = r_bdir["bidirectional_math_search_0"]["per_task_arm_rows"]
    depths = sorted({r["shortest_depth"] for r in per_rows if r["expect_valid"]})
    for arm_k, lbl_k, col_k, mk_k in [
        ("Forward_BFS", "Forward Unidirectional BFS", "#E76F51", "o"),
        ("Forward_BestFirst", "Forward Heuristic Best-First", "#457B9D", "s"),
        ("Bidirectional_MeetInMiddle_BFS", "Bidirectional Meet-in-the-Middle", "#1D3557", "^"),
    ]:
        d_means = [
            float(np.mean([r["nodes_visited"] for r in per_rows if r["expect_valid"] and r["arm"] == arm_k and r["shortest_depth"] == d]))
            for d in depths
        ]
        ax2.plot(depths, d_means, marker=mk_k, lw=2.1, color=col_k, label=lbl_k)
    ax2.set_xticks(depths)
    ax2.set_xlabel("Shortest Valid Rewrite Proof Depth d")
    ax2.set_ylabel("Mean Visited Nodes")
    ax2.set_title("B. Unidirectional vs Meet-in-the-Middle Scaling")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    p4 = out_dir / "fig_i04_bidirectional_search_meet_in_middle_2026_12_10.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # Fig I05: Tangent-Adjoint Duality Crossover & Precision Allocation (§8)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    dc_rows = r_bdir["tangent_adjoint_duality_0"]["dimension_crossover_7methods"]["dimension_crossover_rows"]
    shapes = [(4, 4), (48, 1), (1, 48)]
    sh_lbls = ["(n=4, m=4)\nBalanced", "(n=48, m=1)\nMany-to-Scalar", "(n=1, m=48)\nScalar-to-Many"]
    x_s = np.arange(len(shapes))
    w_s = 0.19
    for idx_m, (m_key, m_lbl, col_m) in enumerate(
        [
            ("Discrete_Forward_JVP", "Forward JVP", "#457B9D"),
            ("Complex_Step_Directional", "Complex-Step (h=1e-20)", "#6D597A"),
            ("Discrete_Reverse_FullTape", "Reverse VJP (Full Tape)", "#2A9D8F"),
            ("Checkpointed_Reverse_SqrtK", "Reverse VJP (sqrt(K) Ckpt)", "#F4A261"),
        ]
    ):
        ms_vals = [
            next(r["wall_ms"] for r in dc_rows if r["n_inputs"] == nin and r["m_outputs"] == mout and r["method"] == m_key)
            for nin, mout in shapes
        ]
        ax1.bar(x_s + (idx_m - 1.5) * w_s, ms_vals, width=w_s, color=col_m, label=m_lbl)
    ax1.set_yscale("log")
    ax1.set_xticks(x_s, sh_lbls)
    ax1.set_ylim(0.2, 400.0)
    ax1.set_ylabel("Execution Wall Time (ms, log scale)")
    ax1.set_title("A. Forward Tangent vs Reverse Adjoint (n, m) Crossover")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.8)

    pa = r_bdir["tangent_adjoint_duality_0"]["adjoint_guided_precision_allocation"]
    stages = np.arange(1, pa["n_stages"] + 1)
    bits_alloc = pa["adjoint_allocated_bits_per_stage"]
    ax2.plot(stages, bits_alloc, marker="o", lw=2.2, color="#1D3557", label=f"Adjoint Water-Filling (RMSE={pa['adjoint_guided_output_rmse']:.5f})")
    ax2.axhline(8.0, ls="--", lw=1.8, color="#E76F51", label=f"Uniform 8-Bit Budget (RMSE={pa['uniform_8bit_output_rmse']:.5f})")
    ax2.text(
        6.5,
        12.4,
        f"Matched 8.0 bits/param (24,576 bits)\n{pa['distortion_reduction_vs_uniform_x']:.2f}x Lower Output Distortion",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F1FAEE", "edgecolor": "#2A9D8F"},
    )
    ax2.set_xticks(stages)
    ax2.set_ylim(2, 14.5)
    ax2.set_xlabel("Compositional Dynamical Stage k (Decaying Sensitivity)")
    ax2.set_ylabel("Allocated Quantization Bits b_k")
    ax2.set_title("B. Adjoint-Guided Mixed-Precision Bit Allocation")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.tight_layout()
    p5 = out_dir / "fig_i05_tangent_adjoint_duality_and_precision_2026_12_10.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # ------------------------------------------------------------------
    # Fig I06: Complex-Time Semigroup/Contour (§9) & Shared Spectral (§10)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sh24 = r_spec["shared_spectral_calculus_0"]["arms_by_m"]["m_24"]
    fams5 = [
        "F1_Unitary_Wave_ExpMinusItA",
        "F2_Heat_Diffusion_ExpMinusTauA",
        "F3_Shifted_Resolvent_Inv",
        "F4_Fractional_InvSqrt",
        "F5_Smoothed_Spectral_Projector",
    ]
    fam_lbls = ["F1 Unitary\nexp(-itA)b", "F2 Heat\nexp(-tau A)b", "F3 Resolvent\n(A+mu I)^-1 b", "F4 Frac.\nA^-1/2 b", "F5 Spectral\nProjector"]
    x_f = np.arange(len(fams5))
    wf = 0.25
    for idx_a, (ak, albl, acol) in enumerate(
        [
            ("Shared_Polynomial_Krylov_WMQK", "Shared Poly Krylov (m=24)", "#457B9D"),
            ("Shared_Rational_Krylov_WOBS", "Shared Rational WOBS (m=24)", "#2A9D8F"),
            ("Truncated_Spectral_TopM", "Truncated Bottom-24 Eigs", "#E76F51"),
        ]
    ):
        errs = [max(sh24[ak]["per_family_rel_err"][f], 1e-15) for f in fams5]
        ax1.bar(x_f + (idx_a - 1) * wf, errs, width=wf, color=acol, label=albl)
    ax1.set_yscale("log")
    ax1.set_xticks(x_f, fam_lbls, fontsize=8.2)
    ax1.set_ylim(1e-15, 5.0)
    ax1.set_ylabel("Relative L2 Observable Error Across 8 Queries")
    ax1.set_title("A. One Shared Subspace Serving 5 Distinct Operator Families")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8)

    ct = r_spec["complex_time_operator_and_singularity_0"]
    ric = ct["riccati_blowup_contour_continuation"]
    ct_bars_lbl = [
        "Real-Axis RK4\n(Crosses Pole t*=0.8)",
        "Complex Semicircle\nDetour Contour",
        "[1/1] Pade Pole\nLocalization",
        "[1/1] Pade Post-Pole\nContinuation",
    ]
    ct_errs = [
        10.0,  # capped overflow marker
        max(ric["complex_contour_detour_abs_err"], 1e-16),
        max(ric["aaa_pade_pole_localization_err"], 1e-16),
        max(ric["aaa_pade_post_pole_continuation_err"], 1e-16),
    ]
    xb2 = np.arange(4)
    b2 = ax2.bar(xb2, ct_errs, color=["#E63946", "#2A9D8F", "#1D3557", "#457B9D"], width=0.52)
    ax2.set_yscale("log")
    ax2.set_xticks(xb2, ct_bars_lbl, fontsize=8.0)
    ax2.set_ylim(1e-17, 350.0)
    ax2.text(b2[0].get_x() + b2[0].get_width() / 2, 16.0, "BLOWUP\n(inf)", ha="center", color="#E63946", fontweight="bold", fontsize=8.2)
    for bi, val in zip(b2[1:], ct_errs[1:]):
        ax2.text(bi.get_x() + bi.get_width() / 2, val * 2.5, f"{val:.1e}", ha="center", fontsize=8.0)
    ax2.set_ylabel("Absolute Error at Post-Blowup t = 1.6 (log scale)")
    ax2.set_title("B. Complex-Time Detour Continuation Around Real Blowup (u'=u^2)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p6 = out_dir / "fig_i06_complex_time_and_shared_spectral_2026_12_10.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    # ------------------------------------------------------------------
    # Fig I07: Imaginary-Time Projection (§11) & Gradient-Flow Starvation (§12)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    im_rows = r_spec["imaginary_time_projection_0"]["method_comparison_rows"]
    im_methods = [
        "Normalized_Imaginary_Time_40steps",
        "Shifted_Power_Iteration_40steps",
        "Lanczos_Krylov_m16",
        "Inverse_Iteration_6solves",
        "Shift_And_Invert_4solves",
        "Rational_Krylov_m8",
    ]
    im_short = ["Imag-Time\n(40 steps)", "Shifted Power\n(40 steps)", "Lanczos\n(m=16)", "Inverse Iter\n(6 solves)", "Shift-Invert\n(4 solves)", "Rat. Krylov\n(m=8)"]
    xi = np.arange(len(im_methods))
    gap_big = [max(next(r["subspace_sin_theta_err"] for r in im_rows if r["method"] == m and "0p40" in r["gap_regime"]), 1e-12) for m in im_methods]
    gap_tiny = [max(next(r["subspace_sin_theta_err"] for r in im_rows if r["method"] == m and "0p015" in r["gap_regime"]), 1e-12) for m in im_methods]
    ax1.bar(xi - 0.17, gap_big, width=0.34, color="#2A9D8F", label="Well-Gapped (Delta=0.40)")
    ax1.bar(xi + 0.17, gap_tiny, width=0.34, color="#E76F51", label="Tiny Spectral Gap (Delta=0.015)")
    ax1.set_yscale("log")
    ax1.set_xticks(xi, im_short, fontsize=8.0)
    ax1.set_ylim(1e-13, 3.0)
    ax1.set_ylabel("Ground Subspace Angle Error sin(theta)")
    ax1.set_title("A. Ground-State Projection Across Spectral Gaps")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left")

    prec_rows = r_spec["gradient_flow_spectral_0"]["precision_slow_mode_starvation"]
    p_names = [r["precision"] for r in prec_rows]
    slow_errs = [max(r["slowest_mode_lam5e4_abs_err"], 1e-9) for r in prec_rows]
    l2_errs = [max(r["final_l2_rel_err"], 1e-9) for r in prec_rows]
    xp = np.arange(len(p_names))
    ax2.bar(xp - 0.17, l2_errs, width=0.34, color="#457B9D", label="Total L2 Relative Residual")
    ax2.bar(xp + 0.17, slow_errs, width=0.34, color="#D62828", label="Slowest Eigenmode |w_1 - w*_1|")
    for idx_p, r in enumerate(prec_rows):
        st = r["exact_stall_step"]
        txt = f"stalls@{st}" if st is not None else "no stall"
        ax2.text(idx_p, max(l2_errs[idx_p], slow_errs[idx_p]) * 1.6, txt, ha="center", fontsize=8.0)
    ax2.set_yscale("log")
    ax2.set_xticks(xp, p_names)
    ax2.set_ylim(1e-10, 5.0)
    ax2.set_ylabel("Residual Error After 2,500 GD Steps (kappa=2000)")
    ax2.set_title("B. Masterless Low-Precision Slow-Mode Update Starvation")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left")

    fig.tight_layout()
    p7 = out_dir / "fig_i07_imaginary_time_and_gradient_flow_starvation_2026_12_10.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7)

    # ------------------------------------------------------------------
    # Fig I08: Grokking Capacity Separation (§5) & Language Bridge (§14)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    gs = r_grok["grokking_discovery_retention_0"]["mod17_grouped_summary"]
    widths = [6, 12, 24, 64]
    acc_c65 = [next(r["mean_heldout_orbit_acc"] for r in gs if r["width_d"] == d and r["depth_L"] == 1 and r["optimizer"] == "AdamW" and r["precision"] == "fp32" and r["orbit_coverage"] == 0.65) for d in widths]
    acc_c85 = [next(r["mean_heldout_orbit_acc"] for r in gs if r["width_d"] == d and r["depth_L"] == 1 and r["optimizer"] == "AdamW" and r["precision"] == "fp32" and r["orbit_coverage"] == 0.85) for d in widths]
    acc_l2_c85 = [next(r["mean_heldout_orbit_acc"] for r in gs if r["width_d"] == d and r["depth_L"] == 2 and r["optimizer"] == "AdamW" and r["precision"] == "fp32" and r["orbit_coverage"] == 0.85) for d in [12, 24, 64]]
    xg = np.arange(len(widths))
    ax1.plot(xg, [100.0 * v for v in acc_c65], marker="s", lw=1.9, color="#F4A261", label="L=1 AdamW fp32 (65% Orbits)")
    ax1.plot(xg, [100.0 * v for v in acc_c85], marker="o", lw=2.1, color="#457B9D", label="L=1 AdamW fp32 (85% Orbits)")
    ax1.plot([1, 2, 3], [100.0 * v for v in acc_l2_c85], marker="^", lw=2.3, color="#2A9D8F", label="L=2 AdamW fp32 (85%: 3/3 @ d=64)")
    sgd_24 = next(r["mean_heldout_orbit_acc"] for r in gs if r["config"] == "d24_L1_SGD_fp32_c85")
    bf16_24 = next(r["mean_heldout_orbit_acc"] for r in gs if r["config"] == "d24_L1_AdamW_bf16_c85")
    ax1.scatter([2], [100.0 * sgd_24], color="#E63946", marker="X", s=95, zorder=5, label="SGD fp32 @ d=24 (85%)")
    ax1.scatter([2], [100.0 * bf16_24], color="#6D597A", marker="D", s=80, zorder=5, label="Masterless bf16 @ d=24 (85%)")
    min_expr_d = r_grok["grokking_discovery_retention_0"]["analytic_minimum_expression_certificate"]["exact_100pct_relu_circuit_min_width_d"]
    ret_b = r_grok["grokking_discovery_retention_0"]["analytic_minimum_expression_certificate"]["distilled_executable_math_ir_mod17_bytes"]
    l1_bytes = [next(r["network_param_bytes"] for r in gs if r["width_d"] == d and r["depth_L"] == 1 and r["optimizer"] == "AdamW" and r["precision"] == "fp32" and r["orbit_coverage"] == 0.85) for d in widths]
    ax1.axhline(100.0, ls=":", color="#1D3557", alpha=0.7, label=f"Analytic Min-Expr d={min_expr_d} & MathIR ({ret_b} B)")
    ax1.set_xticks(xg, [f"d={d}\n({nb} B)" for d, nb in zip(widths, l1_bytes)])
    ax1.set_ylim(-4, 112)
    ax1.set_ylabel("Held-Out Orbit Accuracy on (a+b) mod 17 (%)")
    ax1.set_title("A. Expression vs Neural Discovery vs MathIR Retention")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.5)

    lb_rows = r_grok["language_representation_bridge_1"]["all_source_predictor_rows"]
    src_ids = [
        "S1_Periodic_FSM",
        "S2_EvenProcess_HMM",
        "S3_ThueMorse_Substitutive",
        "S4_Dyck2_BoundedStack",
        "S5_Mixed_Grammar_Plus_Noise",
    ]
    src_lbls = ["S1 Periodic\nFSM", "S2 EvenProc\nSofic HMM", "S3 Thue-\nMorse", "S4 Dyck-2\nStack (V=4)", "S5 Noisy\nGrammar"]
    xl = np.arange(len(src_ids))
    wl = 0.21
    for idx_p, (pk, plbl, pcol) in enumerate(
        [
            ("Explicit_kGram_Markov", "4-Gram Markov", "#8D99AE"),
            ("Predictive_Belief_Automaton", "Belief Automaton", "#457B9D"),
            ("Executable_Stack_Rule_DSL", "Stack/Rule DSL", "#2A9D8F"),
            ("Tiny_Neural_Sequence_MLP", "Tiny Neural MLP", "#F4A261"),
        ]
    ):
        bpts = [next(r["achieved_total_bpt"] for r in lb_rows if r["source_id"] == s and r["predictor"] == pk) for s in src_ids]
        ax2.bar(xl + (idx_p - 1.5) * wl, bpts, width=wl, color=pcol, label=plbl)
    true_h = [max(next(r["true_source_entropy_bpt"] for r in lb_rows if r["source_id"] == s), 0.16) for s in src_ids]
    ax2.plot(xl, true_h, "k*", markersize=8, label="True Source Entropy h_mu")
    ax2.set_yscale("log")
    ax2.set_xticks(xl, src_lbls, fontsize=8.0)
    ax2.set_ylim(0.12, 220.0)
    ax2.set_ylabel("Complete Lossless Two-Part Rate (bits/tok, log)")
    ax2.set_title("B. 5-Source Causal Compression Bridge (30/30 Round-Trips)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6, ncol=2)

    fig.tight_layout()
    p8 = out_dir / "fig_i08_grokking_capacity_landscape_and_lang_2026_12_10.png"
    fig.savefig(p8)
    plt.close(fig)
    saved.append(p8)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG plots")
    args = parser.parse_args()
    paths = generate_all_plots(args.out_dir)
    print(f"[done] generated {len(paths)} Phase I figures in {args.out_dir.name}")


if __name__ == "__main__":
    main()
