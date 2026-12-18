#!/usr/bin/env python3
"""Generate the 6 multi-panel publication figures for Phase R directly from the 6 committed
JSON receipts under `logs/research_2026_12_17r/`.

Usage:
    .venv/bin/python scripts/gen_phase_r_figures.py --out-dir <artifact-or-output-dir>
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
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_17r"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def gen_fig_r01(r1: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: End-to-End 128b..8192b Convergence vs FP64 Source-Taint Floor
    ax = axes[0]
    rows = r1["end_to_end_extreme_precision_reference_8192b"]["convergence_vs_8192b_reference"]
    bits = [int(r["working_bits"]) for r in rows]
    lg_err = [float(r["log10_logit_err"]) for r in rows]
    up_err = [float(r["log10_update_err"]) for r in rows]
    taint_floor = np.log10(
        max(1e-300, float(r1["end_to_end_extreme_precision_reference_8192b"]["source_constant_taint_audit_at_2048b"]["fp64_literal_tainted_2048b_err"]))
    )
    ax.semilogx(bits, lg_err, "o-", base=2, color="#1f77b4", lw=2.0, label="Clean Q-Parsed Logit Err")
    ax.semilogx(bits, up_err, "s--", base=2, color="#2e8b57", lw=1.8, label="Clean Q-Parsed AdamW Update Err")
    ax.axhline(taint_floor, color="#bf616a", ls=":", lw=2.0, label=f"FP64 Source-Taint Floor ({taint_floor:.1f})")
    ax.set_xlabel("Working Precision (bits, vs 8,192-bit Reference)")
    ax.set_ylabel("log10(Max Error vs 8,192b Ref)")
    ax.set_title("A. End-to-End 8,192-Bit Reference Convergence")
    ax.legend(loc="lower left")

    # Panel B: Certified Rounding-Boundary Two-Region Lock (Mobius Synergy = +1.0)
    ax = axes[1]
    lk = r1["global_precision_demotion_and_mobius_atlas"]["certified_rounding_boundary_two_region_synergy_lock"]
    lbls = ["Both\nBF16", "Promote\nAcc Only", "Promote\nMaster Only", "Promote\nBoth FP32"]
    vals = [
        100.0 * float(lk["progress_both_bf16"]),
        100.0 * float(lk["progress_promote_acc_only_fp32"]),
        100.0 * float(lk["progress_promote_master_only_fp32"]),
        100.0 * float(lk["progress_promote_both_fp32"]),
    ]
    cols = ["#bf616a", "#bf616a", "#bf616a", "#2e8b57"]
    bars = ax.bar(lbls, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Target Parameter Convergence (%)")
    ax.set_title(f"B. Rounding-Boundary Lock (Mobius = +{lk['exact_boolean_mobius_synergy']:.1f})")

    # Panel C: Continuous KKT Precision Allocation vs Ceiling & Discrete Hardware B&B
    ax = axes[2]
    ca = r1["certified_global_precision_resource_allocation"]
    reg_idx = [f"R{i+1}" for i in range(6)]
    p_cont = ca["continuous_lagrangian_kkt_allocation"]["continuous_optimal_bits"]
    p_ceil = ca["continuous_lagrangian_kkt_allocation"]["ceiling_integer_bits"]
    p_hw = ca["discrete_hardware_bnb_vs_uniform"]["optimal_discrete_bits"]
    x = np.arange(len(reg_idx))
    w = 0.26
    ax.bar(x - w, p_cont, width=w, color="#1f77b4", label="Continuous KKT p_l*")
    ax.bar(x, p_ceil, width=w, color="#6a5acd", label="Certified Integer Ceil")
    ax.bar(x + w, p_hw, width=w, color="#2e8b57", label="Discrete Hardware B&B")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_idx)
    ax.set_ylabel("Allocated Significand Precision (bits)")
    ax.set_title("C. Global KKT vs Discrete Hardware Allocation")
    ax.legend(loc="lower right")

    out = out_dir / "fig_r01_extreme_ref_8192b_mobius_lock_and_kkt_alloc_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_r02(r2: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: 64..65,536-bit Exact Multiplication Ladder vs GMP, MPFR & CPython
    ax = axes[0]
    lad = r2["bitwise_hierarchical_arithmetic_64_to_65536b"]["width_ladder_results"]
    b_all = [int(r["bits"]) for r in lad]
    kara = [float(r["karatsuba_ns"]) for r in lad]
    gmp_p = [float(r["gmp_mpz_pure_ns"]) for r in lad]
    gmp_c = [float(r["gmp_mpz_conversion_charged_ns"]) for r in lad]
    cpy = [float(r["cpython_int_ns"]) for r in lad]
    ax.loglog(b_all, gmp_p, "o-", base=2, color="#2e8b57", lw=2.0, label="C GMP mpz_mul (Pure)")
    ax.loglog(b_all, gmp_c, "^--", base=2, color="#1f77b4", lw=1.6, label="C GMP (Conversion Charged)")
    ax.loglog(b_all, kara, "s-", base=2, color="#d95f02", lw=1.8, label="C++23 Custom Karatsuba")
    ax.loglog(b_all, cpy, "d:", base=2, color="#bf616a", lw=1.6, label="CPython PyLong")
    ax.set_yscale("log", base=10)
    ax.set_xlabel("Operand Bit Width (64 to 65,536 bits)")
    ax.set_ylabel("Exact Multiply Latency (ns, log10)")
    ax.set_title("A. 64b-65,536b Exact Multiply Crossover vs GMP")
    ax.legend(loc="upper left")

    # Panel B: Delayed Carry-Save NEON & Residue-Native Matrix Chain Speedups
    ax = axes[1]
    cs_spd = float(r2["bitwise_hierarchical_arithmetic_64_to_65536b"]["delayed_carry_save_neon_200x4096b"]["speedup_over_immediate_ripple"])
    rns_spd = float(r2["residue_native_exact_computation"]["matrix_chain_4x_24x24_exact"]["speedup_over_direct_python_bigint"])
    ms_st = float(r2["multiscale_residual_and_expansion_arithmetic"]["structured_vs_haar_multiscale_operator_economy"]["structured_outlier_plus_lowrank"]["multiscale_gain_over_matched_5bit"])
    ms_hr = float(r2["multiscale_residual_and_expansion_arithmetic"]["structured_vs_haar_multiscale_operator_economy"]["isotropic_haar_negative_control"]["multiscale_gain_over_matched_5bit"])
    lbls = ["NEON Carry-Save\nvs Ripple (4096b)", "Residue-Native\n4-Mat Chain", "Multiscale Decomp\n(Structured)", "Multiscale Decomp\n(Isotropic Haar)"]
    vals = [cs_spd, rns_spd, ms_st, ms_hr]
    cols = ["#2e8b57" if v >= 1.0 else "#bf616a" for v in vals]
    bars = ax.bar(lbls, vals, color=cols, width=0.55)
    ax.axhline(1.0, color="#444444", ls="--", lw=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("Speedup / Error-Reduction Factor (x)")
    ax.set_title("B. Carry-Save, RNS & Structured vs Haar Multiscale")

    # Panel C: 4-Limb Expansion Ladder & Regimes C vs D Working Precision Contrast
    ax = axes[2]
    exp_d = r2["multiscale_residual_and_expansion_arithmetic"]["four_scale_cancellation_expansion_ladder"]
    reg_c = r2["observable_vs_state_reconstruction_precision"]["regime_c_working_precision_bottleneck_exact_state"]
    reg_d = r2["observable_vs_state_reconstruction_precision"]["regime_d_state_representation_bottleneck"]
    c_lbls = ["FP64\n4-Scale", "FP64x2\nEFT", "FP64x4\n4-Limb", "Regime C:\n128b Work", "Regime D:\nExact Work"]
    c_errs = [
        max(1e-20, float(exp_d["fp64_rel_err"])),
        max(1e-20, float(exp_d["fp64x2_eft_rel_err"])),
        max(1e-20, float(exp_d["fp64x4_4limb_rel_err"])),
        max(1e-20, float(reg_c["mp128_working_rel_err"])),
        max(1e-20, float(reg_d["q4_state_exact_kulisch_work_abs_err"])),
    ]
    log_c = [np.log10(v) for v in c_errs]
    ax.bar(c_lbls, log_c, color=["#bf616a", "#1f77b4", "#2e8b57", "#2e8b57", "#d95f02"], width=0.55)
    ax.axhline(0.0, color="#444444", lw=1.0)
    ax.set_ylabel("log10(Error) [-20 = Exact 0.0 Floor]")
    ax.set_title("C. Expansion Ladder & State vs Work Bottlenecks")

    out = out_dir / "fig_r02_bitwise_65536b_crossover_rns_and_expansions_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_r03(r3: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: 12-Architecture Novel Depth-4 Composition g(f(a,b,c), d)
    ax = axes[0]
    arch_d = r3["primitive_mastery_and_12arch_variable_binding"]["architecture_12way_3seed_summary"]
    order = [
        ("A01", "A01_Ordinary_Dense_Transformer"),
        ("A02", "A02_Shared_Trunk_Aux_Transformer"),
        ("A03", "A03_Shared_Latent_MoE_Transformer"),
        ("A04", "A04_Recurrent_GRU_Sequence"),
        ("A05", "A05_Independent_Specialists_Unwired"),
        ("A06", "A06_Learned_Latent_Pipe_Unaligned"),
        ("A07", "A07_Learned_Linear_Adapter_Latent_Pipe"),
        ("A08", "A08_Differentiable_Register_Slot_Machine"),
        ("A09", "A09_Learned_Pointer_Binding_Learned_Modules"),
        ("A10", "A10_Typed_Op_Router_Learned_Modules"),
        ("A11", "A11_Explicitly_Wired_Learned_Specialists"),
        ("A12", "A12_Explicit_Symbolic_RPN_Interpreter"),
    ]
    s_lbls = [k[0] for k in order]
    s_accs = [100.0 * float(arch_d[k[1]]["EV_D4_gf_sequential"]["mean"]) for k in order]
    cols = ["#2e8b57" if v >= 90.0 else ("#1f77b4" if v >= 50.0 else "#bf616a") for v in s_accs]
    ax.bar(s_lbls, s_accs, color=cols, width=0.65)
    ax.set_ylim(0, 112)
    ax.set_xlabel("Architecture (A01-A04 Mono, A05-A07 Pipe, A08-A12 Explicit/Learned Slot)")
    ax.set_ylabel("3-Seed Novel Depth-4 g(f(x), d) Acc (%)")
    ax.set_title("A. Variable Binding Bridges Compositional Cliff")

    # Panel B: Intermediate Interface Compatibility Curves Across N_cal
    ax = axes[1]
    ifc = r3["intermediate_interface_compatibility"]
    n_cals = [int(x) for x in ifc["sample_budgets_tested"]]
    curves = ifc["adapter_accuracy_vs_calibration_samples"]
    for key, lbl, style, col in (
        ("Identity_ZeroShot", "Identity (Zero-Shot)", "x:", "#bf616a"),
        ("Coordinate_Permutation", "Coord Permutation", "d--", "#d95f02"),
        ("Affine_Map", "Affine Adapter", "s-", "#1f77b4"),
        ("Fourier_Group_Adapted", "Z_19 Fourier Group Hub", "o-", "#2e8b57"),
        ("Explicit_Symbolic_Decode_Reencode", "Symbolic Decode+Reencode", "^--", "#6a5acd"),
    ):
        ys = [100.0 * float(curves[key][str(n)]) for n in n_cals]
        ax.plot(n_cals, ys, style, color=col, lw=1.8, label=lbl)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Calibration Samples N_cal (Disjoint from Train & Eval)")
    ax.set_ylabel("Composed f_1 -> g_1 Held-Out Accuracy (%)")
    ax.set_title("B. Cross-Specialist Interface Adapter Sample Curves")
    ax.legend(loc="center right")

    # Panel C: Layer-2 Skip-vs-RMSNorm Bifurcation & 2-Intermediate Uplift
    ax = axes[2]
    l2 = r3["layer2_bifurcation_and_two_intermediate_uplift"]
    bf = l2["layer2_bifurcation_mechanism_dissection"]
    up2 = l2["two_intermediate_f11_explicit_slot_routing_uplift"]
    b_lbls = ["I1: S3\nPre-Split", "I2: S4\nFFN Only", "I3: Skip\nOnly", "I4: S4 +\nSkip Dual", "2-Inter\nMono (Q)", "2-Inter\nSlot (R)"]
    b_vals = [
        100.0 * float(bf["I1_patch_s3_before_bifurcation_restoration"]),
        100.0 * float(bf["I2_patch_s4_ffn_branch_only_restoration"]),
        100.0 * float(bf["I3_patch_residual_skip_branch_only_restoration"]),
        100.0 * float(bf["I4_dual_branch_patch_s4_plus_skip_restoration"]),
        100.0 * float(up2["phase_q_monolithic_shared_latent_moe_acc"]),
        100.0 * float(up2["learned_slot_router_3seed_mean_acc"]),
    ]
    b_cols = ["#1f77b4", "#d95f02", "#bf616a", "#2e8b57", "#bf616a", "#2e8b57"]
    bars = ax.bar(b_lbls, b_vals, color=b_cols, width=0.58)
    for b, v in zip(bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Joint Causal Restoration / Held-Out Acc (%)")
    ax.set_title("C. Layer-2 Bifurcation Proof & 2-Intermediate Uplift")

    out = out_dir / "fig_r03_compositional_binding_interfaces_and_layer2_bifurcation_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_r04(r4: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Blind 4-Layer Mixed Multiscale Peeling Across Working Precision
    ax = axes[0]
    ml = r4["hierarchical_multiscale_law_discovery_8_to_1024b"]
    lad = ml["four_layer_blind_mixed_discovery_ladder"]
    p_bits = [int(r["working_bits"]) for r in lad]
    n_disc = [int(r["n_scales_discovered"]) for r in lad]
    greedy_1 = int(ml["unrefitted_greedy_vs_orthogonal_active_refit_at_1100b"]["unrefitted_greedy_scales_discovered"])
    fp64_pre = int(ml["adversarial_and_identifiability_controls"]["prerounded_fp64_source_at_1200b_discovered_count"])
    ax.plot(p_bits, n_disc, "o-", color="#2e8b57", lw=2.2, label="MGS Active-Set Joint Refit")
    ax.axhline(greedy_1, color="#bf616a", ls="--", lw=1.7, label=f"Unrefitted Greedy Peeling ({greedy_1}/4)")
    ax.axhline(fp64_pre, color="#d95f02", ls=":", lw=1.8, label=f"Pre-Rounded FP64 @ 1,200b ({fp64_pre}/4)")
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("Working Precision (bits)")
    ax.set_ylabel("Blind Mixed Laws Recovered (0, 2^-32, 2^-128, 2^-512)")
    ax.set_title("A. Hierarchical Multiscale Blind Law Discovery")
    ax.legend(loc="lower right")

    # Panel B: Symbolic Lazy State vs Materialized Fraction Growth
    ax = axes[1]
    sy = r4["symbolic_exact_state_vs_materialized_arithmetic"]
    wa = sy["workload_a_iterated_cubic_power_t12"]
    wb = sy["workload_b_6step_quadratic_neural_lazy_dag_vs_materialized"]
    s_lbls = ["Factored t=12\n(v2=-531k)", "Materialized\nFraction t=9", "Lazy CSE DAG\n6-Step Quad", "Materialized\n6-Step Quad"]
    s_bits = [
        float(wa["factored_state_bytes_at_t12"]) * 8.0,
        float(wa["materialized_t9_total_bits"]),
        float(wb["lazy_cse_dag_serialized_bytes"]) * 8.0,
        float(wb["materialized_fraction_total_bits"]),
    ]
    bars = ax.bar(s_lbls, s_bits, color=["#2e8b57", "#bf616a", "#1f77b4", "#d95f02"], width=0.55)
    ax.set_yscale("log", base=10)
    for b, v in zip(bars, s_bits):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{int(v):,}b", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(100, max(s_bits) * 5.0)
    ax.set_ylabel("Representation Size (bits, log10)")
    ax.set_title("B. Lazy Symbolic Exact State vs Materialized Q")

    # Panel C: Reusable Library Macro Synthesis vs Flat Enumeration
    ax = axes[2]
    syn = r4["reusable_library_and_egraph_mathir_extraction"]["flat_vs_reusable_library_synthesis"]
    fl_ev = float(syn["flat_primitives"]["candidate_evaluations"])
    lb_ev = float(syn["reusable_library_macros"]["candidate_evaluations"])
    fl_ms = float(syn["flat_primitives"]["discovery_ms"])
    lb_ms = float(syn["reusable_library_macros"]["discovery_ms"])
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, [fl_ev / 1e3, fl_ms], width=w, color="#bf616a", label="Flat Primitives (Failed @ Cap)")
    ax.bar(x + w / 2, [lb_ev / 1e3, lb_ms], width=w, color="#2e8b57", label="Reusable Library Macros (Exact)")
    ax.set_yscale("log", base=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["Candidate Evals (x1,000)", "Discovery Wall Time (ms)"])
    ax.set_ylabel("Search Cost (log10; 54.93x Fewer Evals)")
    ax.set_title("C. Reusable Macro Library vs Flat MathIR Search")
    ax.legend(loc="upper right")

    out = out_dir / "fig_r04_multiscale_peeling_1024b_lazy_symbolic_and_library_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_r05(r5: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: 5p - 5 Linear-Query Quadratic Symbol Alignment vs Phase Q p^2 + p
    ax = axes[0]
    od = r5["linear_query_quadratic_symbol_alignment_5p_minus_5"]["odd_prime_5p_minus_5_verification"]
    primes = [3, 5, 7, 19, 23, 31]
    q_5pm5 = [int(od[f"p_{p}"]["measured_distinct_queries"]) for p in primes]
    q_pq = [int(od[f"p_{p}"]["phase_q_p2_plus_p_queries"]) for p in primes]
    q_lb = [int(od[f"p_{p}"]["injective_dof_lower_bound_3p_minus_5"]) for p in primes]
    ax.plot(primes, q_pq, "s--", color="#bf616a", lw=1.8, label="Phase Q Bilinear (p^2 + p)")
    ax.plot(primes, q_5pm5, "o-", color="#2e8b57", lw=2.2, label="Phase R Linear-Query (5p - 5)")
    ax.plot(primes, q_lb, "^:", color="#1f77b4", lw=1.6, label="Injective DOF Lower Bound (3p - 5)")
    ax.set_yscale("log", base=10)
    ax.set_xlabel("Odd Prime Modulus p (30/30 Exact Trials Each)")
    ax.set_ylabel("Distinct Black-Box Oracle Queries (log10)")
    ax.set_title("A. 5p - 5 Linear-Query Quadratic Symbol Alignment")
    ax.legend(loc="upper left")

    # Panel B: Functional Quotient Training Stability vs Gauge-Twin Future-Learning Divergence
    ax = axes[1]
    nm = r5["functional_quotient_training_stability_and_lifecycle"]["nine_metric_trajectory_comparisons"]
    arms = [
        ("FP64 vs\nFP32", nm["fp64_vs_fp32"]),
        ("FP64 vs\nBF16-Fwd", nm["fp64_vs_bf16_fwd_fp32_master"]),
        ("FP64 vs\nGauge Twin", nm["fp64_vs_exact_positive_diagonal_gauge_twin"]),
    ]
    x = np.arange(len(arms))
    w = 0.25
    ax.bar(x - w, [float(a[1]["raw_param_rel_l2"]) for a in arms], width=w, color="#bf616a", label="Raw Param Rel-L2")
    ax.bar(x, [float(a[1]["centered_logit_rel_l2"]) for a in arms], width=w, color="#2e8b57", label="Current Logit Rel-L2")
    ax.bar(x + w, [float(a[1]["future_learning_40step_logit_divergence"]) for a in arms], width=w, color="#1f77b4", label="40-Step Future Div")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_ylabel("Relative Distance / Divergence")
    ax.set_title("B. Gauge Twin: 0 Current Diff vs Future Divergence")
    ax.legend(loc="upper left")

    # Panel C: CAME_v4 Selective Replay & Dual-Adjoint Certified Tightening
    ax = axes[2]
    c4 = r5["came_v4_adaptive_ball_and_dual_adjoint"]
    sr = c4["selective_replay_vs_uniform_1024b_ball"]
    da = c4["certified_dual_adjoint_observable_16queries"]
    lbls_c = ["Selective\nReplay (ms)", "Uniform\n1024b (ms)", "Primal-Only\nBound (x1e6)", "Dual-Adjoint\nBound (x1e21)"]
    vals_c = [
        float(sr["selective_replay_ms"]),
        float(sr["uniform_1024b_ball_ms"]),
        float(da["primal_fp32_only_bound_q0"]) * 1e6,
        float(da["dual_corrected_certified_bound_q0"]) * 1e21,
    ]
    bars = ax.bar(lbls_c, vals_c, color=["#2e8b57", "#bf616a", "#d95f02", "#1f77b4"], width=0.55)
    for b, v in zip(bars, vals_c):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, max(vals_c) * 1.18)
    ax.set_ylabel("Latency (ms) / Scaled Certified Error Bound")
    ax.set_title(f"C. CAME_v4: {sr['speedup_over_uniform_1024b']:.2f}x Replay & 1.68e15x Dual Tightening")

    out = out_dir / "fig_r05_linear_query_5pm5_quotient_comms_and_came_v4_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def gen_fig_r06(r6: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Read-Only Kimi-K3.1 L43 MLA Shared Input-Subspace Compression
    ax = axes[0]
    mla = r6["kimi_shared_input_subspace_compression"]["mla_qa_kva_7168d_shared_subspace_compression"]
    f_keys = [
        ("Indep\nINT4", "F2_Independent_INT4_Block64"),
        ("Indep\nr=48+INT4", "F3_Independent_LowRank48_Plus_INT4"),
        ("Shared\nr=96+INT4", "F4_Shared_RightSingular96_Plus_INT4"),
        ("TaskShared\nr=96+INT4", "F5_TaskWeighted_JointShared96_Plus_INT4"),
        ("Shared64+\nOutlier8", "F6_Shared64_Plus_SparseOutlier8_INT4"),
    ]
    x = np.arange(len(f_keys))
    w = 0.34
    st_err = [100.0 * float(mla[k[1]]["heldout_structured_output_rel_err"]) for k in f_keys]
    iso_err = [100.0 * float(mla[k[1]]["heldout_isotropic_output_rel_err"]) for k in f_keys]
    ax.bar(x - w / 2, st_err, width=w, color="#2e8b57", label="Held-Out Structured Rel-Err (%)")
    ax.bar(x + w / 2, iso_err, width=w, color="#1f77b4", label="Held-Out Isotropic Rel-Err (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([k[0] for k in f_keys])
    ax.set_ylabel("Cold-Decoded MLA Pair Output Rel-Err (%)")
    ax.set_title("A. Kimi-K3.1 L43 Shared Input-Subspace Compression")
    ax.legend(loc="upper right")

    # Panel B: WKDL v2 Uncapped 149.8 MiB Storage & O(1) Random-Access Latency
    ax = axes[1]
    wk = r6["multi_checkpoint_wkdl_v2_random_access_and_streaming"]
    st = wk["uncapped_storage_accounting_bytes"]
    mb_lbls = ["Raw\nK3.1", "Standalone\nzlib-6", "Standalone\nlzma-1", "WKDL v2\nDelta+Idx", "2-Ckpt\nStandalone", "2-Ckpt\nWKDL v2"]
    mb_vals = [
        float(st["raw_k31_bytes"]) / (1 << 20),
        float(st["standalone_zlib6_k31_bytes"]) / (1 << 20),
        float(st["standalone_lzma1_k31_bytes"]) / (1 << 20),
        float(st["wkdl_v2_container_bytes"]) / (1 << 20),
        float(st["two_checkpoint_standalone_lzma1_bytes"]) / (1 << 20),
        float(st["two_checkpoint_wkdl_v2_charged_bytes"]) / (1 << 20),
    ]
    cols_w = ["#888888", "#d95f02", "#1f77b4", "#2e8b57", "#bf616a", "#2e8b57"]
    bars = ax.bar(mb_lbls, mb_vals, color=cols_w, width=0.58)
    for b, v in zip(bars, mb_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, max(mb_vals) * 1.18)
    ax.set_ylabel("Charged Size (MiB, Uncapped 24 Tensors)")
    o1 = wk["o1_cold_random_access_benchmark"]
    ax.set_title(
        f"B. Uncapped WKDL v2 (O(1) Seek: {o1['cold_32kib_decode_us_at_24_tensors']:.0f} vs {o1['cold_32kib_decode_us_at_2400_tensors']:.0f} us)"
    )

    # Panel C: Mod-5 Diagonal Blow-Up Stage-3 CAD Closure & Lean 4 Cumulative Propositions
    ax = axes[2]
    m5 = r6["mod5_diagonal_blowup_stage3_and_tensor_geometry"]
    ln = r6["lean_formal_verification_214"]
    c_lbls = ["Mod-5 Stage-3\nPhase Q (Box)", "Mod-5 Stage-3\nPhase R (Weyl)", "Lean 4\nPrior (E-Q)", "Lean 4\nPhase R Cumul."]
    c_vals = [
        float(m5["phase_q_stage3_baseline_closed"]),
        float(m5["diagonal_blowup_full_cone_closed_survivors"]),
        float(ln["prior_propositions_count"]),
        float(ln["cumulative_lean_propositions_verified"]),
    ]
    bars = ax.bar(c_lbls, c_vals, color=["#bf616a", "#2e8b57", "#1f77b4", "#2e8b57"], width=0.55)
    for b, v in zip(bars, c_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 4.0, f"{int(v)}", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylim(0, max(c_vals) * 1.16)
    ax.set_ylabel("Exact Full-Cone Orbits Closed / Lean Theorems")
    ax.set_title("C. Mod-5 Diagonal Blow-Up CAD & 214/214 Lean 4")

    out = out_dir / "fig_r06_kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean214_2026_12_17.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    r1 = _load("phase_r_reconciliation0_extreme_ref0_demotion0_and_mobius0.json")
    r2 = _load("bitwise_hier_arith0_residue_native0_multiscale_res0_and_state_obs0.json")
    r3 = _load("primitive_mastery1_variable_binding1_interfaces0_and_layer2_causal1.json")
    r4 = _load("multiscale_law_discovery0_identifiability0_and_symbolic_exact_state0.json")
    r5 = _load("linear_query_align2_quotient_comms0_traj_stability0_and_came_v4.json")
    r6 = _load("kimi_subspace_comp0_wkdl_v2_mod5_diag_blowup2_and_lean214.json")

    outs = [
        gen_fig_r01(r1, args.out_dir),
        gen_fig_r02(r2, args.out_dir),
        gen_fig_r03(r3, args.out_dir),
        gen_fig_r04(r4, args.out_dir),
        gen_fig_r05(r5, args.out_dir),
        gen_fig_r06(r6, args.out_dir),
    ]
    for p in outs:
        print(f"[fig] {p.name} ({p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
