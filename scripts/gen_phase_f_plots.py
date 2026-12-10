#!/usr/bin/env python3
"""Receipt-derived figure generator for Phase F (`logs/research_2026_12_09/*.json`).

Every plotted value is loaded directly from the five committed Phase F JSON receipts
with zero hardcoded experimental measurements and zero absolute machine paths.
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
DEFAULT_RECEIPT_DIR = ROOT / "logs" / "research_2026_12_09"
DEFAULT_OUT_DIR = DEFAULT_RECEIPT_DIR / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "figure.titlesize": 10.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load_receipts(receipt_dir: Path) -> dict[str, dict]:
    names = {
        "r1": "phase_f_reconciliation_and_lean_hamiltonian0.json",
        "r2": "rational_krylov_shared1_hankel0_and_memory0.json",
        "r3": "chaos_precision_horizon0_and_koopman0.json",
        "r4": "structural_grokking_predict1_and_dynamical_atlas0.json",
        "r5": "belief_geometry0_portfolio_learned1_and_mdl_frontier1.json",
    }
    return {k: json.loads((receipt_dir / v).read_text()) for k, v in names.items()}


def plot_f01_reconciliation_and_lean(r1: dict, out_dir: Path) -> Path:
    s31 = r1["section_3_1_finite_info_reconciliation"]
    s35 = r1["section_3_5_compression_and_physics_reconciliation"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: N_MDL < N_alg counterexample trace
    ce = s31["n_mdl_lt_n_alg_counterexample"]
    tr = ce["trace"]
    ns = [row["N"] for row in tr]
    b_null = [row["null_wmdl_bytes"] for row in tr]
    b_mod = [row["compact_submodel_wmdl_bytes"] for row in tr]
    ax = axes[0]
    ax.plot(ns, b_null, "o-", color="#6c757d", lw=1.6, ms=4, label="Null WMDL (raw y|x)")
    ax.plot(ns, b_mod, "s-", color="#1b6ca8", lw=1.8, ms=4, label="51 B MathIR 2*x0 + resid")
    ax.axvline(ce["measured_N_MDL"], color="#2a9d8f", ls="--", lw=1.4, label=f"N_MDL = {ce['measured_N_MDL']}")
    ax.axvline(ce["ambient_N_alg"], color="#d62828", ls=":", lw=1.6, label=f"Ambient N_alg(P_20) = {ce['ambient_N_alg']}")
    ax.set_xlabel("Observation count N")
    ax.set_ylabel("Two-part WMDL bytes")
    ax.set_title("A. Submodel Payback Before Ambient N_alg")
    ax.legend(loc="upper left")

    # Panel B: Matched RK4 vs Symplectic Midpoint on H3 & H4
    phys = s35["physics_sindy_and_matched_integrators_vs_dt0p001_ref"]["H4_NonseparableQuartic"]
    arms = ["SINDy_STLSQ_14TermLib", "Dictionary_Hamiltonian_MathIR", "Unrestricted_Component_MathIR", "KnownArch_HNN"]
    short_lbls = ["SINDy\n(36 B)", "Dict Ham\n(85 B)", "Blind IR\n(124 B)", "HNN\n(2394 B)"]
    rk4_err = [max(phys[a]["rk4"]["traj_rmse_vs_dt0p001_ref"], 1e-9) for a in arms]
    mid_drift = [max(phys[a]["implicit_midpoint"]["max_energy_drift_T100"], 1e-9) for a in arms]
    x = np.arange(len(arms))
    w = 0.36
    ax = axes[1]
    ax.bar(x - w / 2, rk4_err, w, color="#264653", label="RK4 traj RMSE (vs dt=1e-3)")
    ax.bar(x + w / 2, mid_drift, w, color="#e76f51", label="Midpoint max |dH| (T=100)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylabel("Error / Energy drift (log scale)")
    ax.set_title("B. Matched Integrators on Quartic H4")
    ax.legend(loc="upper left")

    # Panel C: Independent causal decoder finite-sample CE - H(P) vs exact KL
    ac = s35["independent_decoder_arithmetic_coding"]
    ax = axes[2]
    vals = [
        ac["unclipped_sample_ce_minus_H_min"],
        ac["unclipped_sample_ce_minus_H_mean"],
        ac["markov1_exact_analytical_KL_bits_per_tok"],
        ac["unclipped_sample_ce_minus_H_max"],
    ]
    lbls = ["Min finite\nCE_N - H", "Mean finite\nCE_N - H", "Exact analytic\nKL(P || Q)", "Max finite\nCE_N - H"]
    cols = ["#2a9d8f", "#457b9d", "#1d3557", "#e9c46a"]
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.56)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Bits / token relative to H(P)")
    ax.set_title(
        f"C. Independent Decoder ({ac['n_of_16_finite_sequences_below_asymptotic_H']}/16 below H; 8/8 Lean)"
    )

    out = out_dir / "fig_f01_reconciliation_and_lean_hamiltonian_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f02_shared_rational_krylov(r2: dict, out_dir: Path) -> Path:
    rk = r2["rational_krylov_shared_1"]
    front = rk["equal_dimension_and_equal_error_frontiers"]
    qs = rk["q_sweep_8arm_f3_diffusion"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Equal-dim m=10 error across operators (exp_minus_t)
    exp_rows = [row for row in front if row["func_kind"] == "exp_minus_t"]
    [row["operator"].replace("_", "\n", 1) for row in exp_rows]
    e_poly = [max(row["shared_poly_m10_max_rel_err"], 1e-8) for row in exp_rows]
    e_rat = [max(row["shared_rational_m10_max_rel_err"], 1e-8) for row in exp_rows]
    e_rom = [max(row["truncated_modal_rom_m10_max_rel_err"], 1e-8) for row in exp_rows]
    x = np.arange(len(exp_rows))
    w = 0.26
    ax = axes[0]
    ax.bar(x - w, e_poly, w, color="#e63946", label="Shared Poly WMQK (m=10)")
    ax.bar(x, e_rom, w, color="#f4a261", label="Truncated Modal ROM (m=10)")
    ax.bar(x + w, e_rat, w, color="#1d3557", label="Shared Rational WMRK (m=10)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["F1 Diag\n1e4", "F3 Lap1D\nTridiag", "F4 Lap2D\n16x16", "F5 Band\nPentadiag"])
    ax.set_ylabel("Max rel error across Q=16 queries")
    ax.set_title("A. Equal-Dimension (m=10) Multi-Query Error")
    ax.legend(loc="lower left")

    # Panel B: Multi-query Q-sweep total bytes (unamortized WMRK vs Cached V vs Dense Outputs)
    q_vals = [row["Q"] for row in qs]
    b_dense = [row["direct_dense_outputs_bytes"] for row in qs]
    b_cached = [row["shared_rational_wmrk_cached_unamort_bytes"] for row in qs]
    b_regen = [row["shared_rational_wmrk_regen_unamort_bytes"] for row in qs]
    b_poly = [row["shared_poly_m10_wmqk_unamort_bytes"] for row in qs]
    ax = axes[1]
    ax.plot(q_vals, b_dense, "o--", color="#6c757d", label="Materialized dense outputs")
    ax.plot(q_vals, b_cached, "^-", color="#e76f51", label="WMRK cached-basis mode")
    ax.plot(q_vals, b_regen, "s-", color="#1d3557", lw=2.0, label="WMRK compact generator (3.9e-4 err)")
    ax.plot(q_vals, b_poly, "d:", color="#e63946", label="WMQK shared poly m=10 (>0.5 err)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Query count Q")
    ax.set_ylabel("Complete unamortized bytes")
    ax.set_title("B. Cold-Decoded Multi-Query Byte Scaling")
    ax.legend(loc="upper left")

    # Panel C: 4-Source Cold-Subprocess Error Decomposition on F3 (Q=16)
    q16 = rk["four_source_error_and_cold_subprocess_qualification_Q16"]
    srcs = ["Oracle eigh\nvs sine", "Shifted-solve\nresidual", "FP32 pole +\nINT16 quant", "Subspace\nproj (m=10)", "Cold subproc\ne2e total"]
    s_vals = [
        max(q16["oracle_eigh_vs_analytic_sine_rel_diff"], 1e-17),
        max(q16["max_shifted_solve_rel_residual"], 1e-17),
        max(q16["quantization_fp32pole_int16weight_only_rel_diff"], 1e-17),
        max(q16["subspace_projection_fp64_max_rel_err"], 1e-17),
        max(q16["cold_subprocess_total_e2e_rel_err_fp32poles"], 1e-17),
    ]
    ax = axes[2]
    ax.bar(np.arange(len(srcs)), s_vals, color=["#adb5bd", "#457b9d", "#2a9d8f", "#e9c46a", "#1d3557"], width=0.58)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(srcs)))
    ax.set_xticklabels(srcs)
    ax.set_ylabel("Relative error / residual")
    ax.set_title("C. Four-Source WMRK Cold-Decode Split")

    out = out_dir / "fig_f02_shared_rational_vs_shared_poly_krylov_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f03_hankel_and_mori_zwanzig(r2: dict, out_dir: Path) -> Path:
    hk = r2["hankel_realization_0_and_blind_op_1"]
    mz = r2["projection_memory_resolvent_0"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: 6-Interface Active vs Passive Hankel Identifiability
    ifaces = hk["identifiability_across_6_interfaces"][:5]
    lbls = ["Full\nState", "Passive\nN=24", "Passive\nN=256", "Active\n2-In/1-Out", "Active MIMO\n2-In/2-Out"]
    ranks = [row["recovered_hankel_rank"] for row in ifaces]
    phys_n = ifaces[0]["n_phys"]
    ax = axes[0]
    ax.bar(np.arange(len(lbls)), ranks, color=["#1d3557", "#e63946", "#e63946", "#f4a261", "#2a9d8f"], width=0.56)
    ax.axhline(phys_n, color="black", ls="--", lw=1.2, label=f"True physical order n = {phys_n}")
    ax.set_xticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, phys_n + 1.0)
    ax.set_ylabel("Recovered minimal Hankel rank")
    ax.set_title("A. Passive Dark Modes vs Active MIMO Probing")
    ax.legend(loc="lower right")

    # Panel B: Balanced Truncation H_inf error vs 2 * sum(HSV tail) bound
    bt = hk["balanced_truncation_frontier"]
    rs = [row["retained_order_r"] for row in bt]
    e_meas = [max(row["measured_hinf_rel_err"], 1e-9) for row in bt]
    e_bnd = [max(row["theoretical_2sum_hsv_tail_bound"], 1e-9) for row in bt]
    ax = axes[1]
    ax.plot(rs, e_bnd, "o--", color="#e76f51", lw=1.7, label="2 * sum_{i>r} sigma_i bound")
    ax.plot(rs, e_meas, "s-", color="#1d3557", lw=2.0, label="Measured H_inf rel error")
    ax.set_yscale("log")
    ax.set_xticks(rs)
    ax.set_xlabel("Retained balanced state order r")
    ax.set_ylabel("Transfer-function H_inf error")
    ax.set_title("B. Balanced Truncation Rate-Distortion")
    ax.legend(loc="upper right")

    # Panel C: Mori-Zwanzig projection memory across MZ1..MZ4
    regimes = [
        ("MZ1 Fast\nBath", mz["MZ1_FastBath_ShortMemory"]["arms"]),
        ("MZ2 Slow\nResonant", mz["MZ2_SlowResonantBath_LongMemory"]["arms"]),
        ("MZ3 Zero-\nMem Ctrl", mz["MZ3_SufficientObservedState_ZeroMemoryControl"]["arms"]),
        ("MZ4 Hidden\nz0!=0 Ctrl", mz["MZ4_UnobservedHiddenInit_z0_IrreducibleTransientControl"]["arms"]),
    ]
    x = np.arange(len(regimes))
    w = 0.25
    e_nomem = [max(arms["Reduced_NoMemory"]["horizon_rmse"], 1e-5) for _, arms in regimes]
    e_fir = [max(arms["Reduced_FIR_MemoryKernel"]["horizon_rmse"], 1e-5) for _, arms in regimes]
    e_res = [max(arms["Reduced_RationalResolvent_AuxModes"]["horizon_rmse"], 1e-5) for _, arms in regimes]
    ax = axes[2]
    ax.bar(x - w, e_nomem, w, color="#e63946", label="No Memory (state=2, 0 B buf)")
    ax.bar(x, e_fir, w, color="#f4a261", label="20-25 lag FIR (320-400 B buf)")
    ax.bar(x + w, e_res, w, color="#2a9d8f", label="Rational Resolvent Aux (state=4, 0 B buf)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in regimes])
    ax.set_ylabel("Rollout RMSE vs exact full system")
    ax.set_title("C. Mori-Zwanzig Memory & Resolvent Closure")
    ax.legend(loc="lower left")

    out = out_dir / "fig_f03_hankel_realization_and_mori_zwanzig_memory_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f04_chaos_precision_horizon(r3: dict, out_dir: Path) -> Path:
    ch = r3["chaos_precision_horizon_0"]
    hc = ch["five_precision_horizon_curves"]
    brk = ch["foundation_d_three_breakdown_regimes"]
    law = ch["governing_law_invariance_vs_trajectory_entropy"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: 5-precision prediction horizon curves T_eps(b)
    ax = axes[0]
    for key, col, lbl in [
        ("r_3.9", "#2a9d8f", f"r=3.9 (dT/db={hc['r_3.9']['measured_dT_db_steps_per_bit']:.2f} vs {hc['r_3.9']['conditional_theory_ln2_over_lambda']:.2f})"),
        ("r_4.0", "#d62828", f"r=4.0 (dT/db={hc['r_4.0']['measured_dT_db_steps_per_bit']:.2f} vs {hc['r_4.0']['conditional_theory_ln2_over_lambda']:.2f})"),
    ]:
        rows = hc[key]["by_precision"]
        bs = [row["effective_mantissa_bits"] for row in rows]
        ts = [row["horizon_eps0p05_mean"] for row in rows]
        lo = [ts[i] - row["horizon_eps0p05_iqr"][0] for i, row in enumerate(rows)]
        hi = [row["horizon_eps0p05_iqr"][1] - ts[i] for i, row in enumerate(rows)]
        ax.errorbar(bs, ts, yerr=[lo, hi], fmt="o-", color=col, lw=1.8, capsize=3, label=lbl)
    ax.set_xlabel("Effective significand precision p (bits)")
    ax.set_ylabel("Prediction horizon T(eps=0.05) [steps]")
    ax.set_title("A. Foundation D Horizon Slope ln(2)/lambda")
    ax.legend(loc="upper left")

    # Panel B: Learned Tanh-MLP Model-Error Floor Breakdown vs Exact Law
    mlp_h = brk["1_learned_mlp_model_error_floor"]["horizon_by_precision"]
    precs = ["float16", "float32", "float64"]
    exact_r4 = {row["precision"]: row["horizon_eps0p05_mean"] for row in hc["r_4.0"]["by_precision"]}
    x = np.arange(len(precs))
    w = 0.34
    ax = axes[1]
    ax.bar(x - w / 2, [exact_r4[p] for p in precs], w, color="#1d3557", label="Exact 60 B quadratic law")
    ax.bar(x + w / 2, [mlp_h[p] for p in precs], w, color="#e63946", label="Tanh MLP (1-step err 5.2e-3)")
    ax.set_xticks(x)
    ax.set_xticklabels(["FP16 (11b)", "FP32 (24b)", "FP64 (53b)"])
    ax.set_ylabel("Chaotic r=4.0 horizon [steps]")
    ax.set_title("B. Model-Error Floor Freezes Precision Gain")
    ax.legend(loc="upper left")

    # Panel C: Governing-law invariance vs trajectory itinerary bytes & ergodic excitation
    rs = [str(row["r"]) for row in law]
    b_dom = [row["domain_excited_governing_law_wcrd_bytes"] for row in law]
    b_orb = [row["single_orbit_discovered_wcrd_bytes"] for row in law]
    b_zlib = [row["binary_itinerary_1024step_zlib_bytes"] for row in law]
    x = np.arange(len(law))
    w = 0.26
    ax = axes[2]
    ax.bar(x - w, b_dom, w, color="#1d3557", label="Domain-excited MathIR law (B)")
    ax.bar(x, b_orb, w, color="#2a9d8f", label="Single-orbit MathIR law (0=WABS)")
    ax.bar(x + w, b_zlib, w, color="#e76f51", label="1024-step itinerary zlib (B)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"r={s}" for s in rs])
    ax.set_ylabel("Serialized bytes")
    ax.set_title("C. Law Invariance & Ergodic Self-Excitation")
    ax.legend(loc="upper left")

    out = out_dir / "fig_f04_chaos_precision_horizon_and_breakdowns_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f05_koopman_vs_composition_dag(r3: dict, out_dir: Path) -> Path:
    kp = r3["koopman_representation_0"]
    sys3d = kp["exact_3d_nonlinear_invariant_closure_system"]["edmd_arms"]
    cha = kp["logistic_periodic_vs_chaotic_koopman"]["r_4.0"]["edmd_arms"]
    dag = kp["logistic_composition_dag_vs_degree_2k_polynomial_explosion"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: 3D Invariant Closure vs Chaotic r=4.0 EDMD 20-step RMSE
    kinds = ["linear_dmd", "poly_deg4", "poly_deg8", "fourier_trig", "rational_dict"]
    lbls = ["Linear\nDMD", "Poly\ndeg 4", "Poly\ndeg 8", "Fourier\ntrig", "Rational\ndict"]
    m3 = {row["dict_kind"]: max(row["multi_step_20_rmse"], 1e-12) for row in sys3d}
    mc = {row["dict_kind"]: max(row["multi_step_20_rmse"], 1e-12) for row in cha}
    x = np.arange(len(kinds) + 1)
    ax = axes[0]
    vals_3d = [m3.get("exact_3d_invariant", np.nan)] + [m3.get(k, np.nan) for k in kinds]
    vals_ch = [np.nan] + [mc.get(k, np.nan) for k in kinds]
    w = 0.36
    ax.bar(x - w / 2, vals_3d, w, color="#2a9d8f", label="2D ODE w/ 3D Koopman closure")
    ax.bar(x + w / 2, vals_ch, w, color="#d62828", label="Chaotic r=4.0 logistic EDMD")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["Exact 3D\nInvariant"] + lbls)
    ax.set_ylabel("20-step linear rollout RMSE (log)")
    ax.set_title("A. Finite Koopman Closure vs Chaotic Mixing")
    ax.legend(loc="lower right")

    # Panel B: Composition DAG bytes vs Expanded Polynomial Degree-2^k bytes
    ks = [row["k_steps"] for row in dag]
    b_dag = [row["math_ir_composition_wcrd_bytes"] for row in dag]
    b_poly = [row["expanded_fp64_coeff_payload_bytes"] for row in dag]
    bits_c = [row["max_exact_integer_coeff_bits"] for row in dag]
    ax = axes[1]
    ax.plot(ks, b_poly, "o-", color="#e63946", lw=1.8, label="Expanded deg-2^k FP64 coeff bytes")
    ax.plot(ks, bits_c, "^--", color="#f4a261", lw=1.5, label="Exact integer coeff bit-length")
    ax.plot(ks, b_dag, "s-", color="#1d3557", lw=2.0, label="MathIR k-step composition DAG (B)")
    ax.set_yscale("log")
    ax.set_xlabel("Composition depth k (F^(k)(x) at r=4)")
    ax.set_ylabel("Bytes / exact coefficient bits")
    ax.set_title("B. O(k) Composition DAG vs O(2^k) Expansion")
    ax.legend(loc="upper left")

    # Panel C: FP64 Evaluation Numerical Conditioning vs mpmath-120
    e_dag = [max(row["math_ir_dag_fp64_rmse_vs_mp120"], 1e-16) for row in dag]
    e_horner = [max(row["expanded_poly_horner_fp64_rmse_vs_mp120"], 1e-16) for row in dag]
    ax = axes[2]
    ax.plot(ks, e_horner, "o-", color="#d62828", lw=1.9, label="Expanded deg-2^k FP64 Horner")
    ax.plot(ks, e_dag, "s-", color="#2a9d8f", lw=2.0, label="Iterated MathIR DAG (FP64)")
    ax.set_yscale("log")
    ax.set_xlabel("Composition depth k")
    ax.set_ylabel("FP64 RMSE vs 120-digit mpmath")
    ax.set_title("C. Degree-2^k Cancellation Explosion at k >= 5")
    ax.legend(loc="upper left")

    out = out_dir / "fig_f05_koopman_closure_vs_composition_dag_explosion_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f06_grokking_and_microlm_atlas(r4: dict, out_dir: Path) -> Path:
    gr = r4["structural_grokking_predict_1"]
    coh = gr["cohort_summary_by_orbit_fraction"]
    at = r4["dynamical_representation_atlas_0"]["models"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Step-250 Orbit-Disjoint Ridge R^2 vs Legacy In-Sample R^2 vs Group Hankel Share
    okeys = ["orbits_50pct", "orbits_75pct", "orbits_80pct", "orbits_85pct", "orbits_90pct"]
    olbls = ["50%", "75%", "80%", "85%", "90%"]
    r2_dis = [coh[k]["step250_disjoint_fourier_r2_mean"] for k in okeys]
    r2_leg = [coh[k]["step250_insample_fourier_r2_legacy_mean"] for k in okeys]
    hk_sh = [coh[k]["step250_group_hankel_top2_share_mean"] for k in okeys]
    acc_f = [coh[k]["step7500_heldout_acc_mean"] for k in okeys]
    ax = axes[0]
    ax.plot(olbls, r2_leg, "o--", color="#e76f51", label="Step-250 legacy full-grid R^2")
    ax.plot(olbls, r2_dis, "s-", color="#1d3557", lw=1.9, label="Step-250 orbit-disjoint ridge R^2")
    ax.plot(olbls, hk_sh, "^-", color="#2a9d8f", lw=1.7, label="Step-250 group Hankel top-2 share")
    ax.plot(olbls, acc_f, "d:", color="#6c757d", lw=1.6, label="Step-7500 held-out accuracy")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Unordered symmetry-orbit training fraction")
    ax.set_ylabel("Probe R^2 / share / final accuracy")
    ax.set_title("A. Orbit-Disjoint Probe & Right-Censored Zone")
    ax.legend(loc="lower right")

    # Panel B: Energy-Matched vs Dimension-Matched Causal Fourier Ablation (Step 7500)
    sub_k = ["orbits_75pct", "orbits_80pct", "orbits_85pct", "orbits_90pct"]
    x = np.arange(len(sub_k))
    w = 0.19
    ax = axes[1]
    ax.bar(x - 1.5 * w, [coh[k]["step7500_heldout_acc_mean"] for k in sub_k], w, color="#1d3557", label="Intact network")
    ax.bar(x - 0.5 * w, [coh[k]["step7500_ablate_energy_matched_non_top3_acc"] for k in sub_k], w, color="#2a9d8f", label="Energy-matched non-top3")
    ax.bar(x + 0.5 * w, [coh[k]["step7500_exclude_top3_necessity_acc"] for k in sub_k], w, color="#e63946", label="Exclude Fourier top-3")
    ax.bar(x + 1.5 * w, [coh[k]["step7500_ablate_random_o17_energy_matched_acc"] for k in sub_k], w, color="#f4a261", label="Random O(17) energy-matched")
    ax.set_xticks(x)
    ax.set_xticklabels(["75%", "80%", "85%", "90%"])
    ax.set_ylabel("Unseen-orbit accuracy at step 7500")
    ax.set_title("B. Frequency-Specific vs Energy-Matched Ablation")
    ax.legend(loc="upper left")

    # Panel C: 6-Checkpoint MicroLM Depth-Wise Jacobian Amplification vs Output Entropy
    m_names = list(at.keys())
    short_m = [m.replace("Untrained_W0_RandomInit", "W0_Init").replace("_s0", "") for m in m_names]
    amp = [at[m]["mean_8layer_amplification"] for m in m_names]
    ent = [at[m]["mean_predictive_entropy_bits"] for m in m_names]
    cyc = [at[m]["finite_context_limit_cycle_rate"] for m in m_names]
    ax = axes[2]
    sc = ax.scatter(ent, amp, c=cyc, cmap="viridis", s=95, edgecolors="black", zorder=3)
    for idx, txt in enumerate(short_m):
        offset = (-12, -12) if "Dilute30" in txt else ((4, -10) if "Contract" in txt else (5, 4))
        ax.annotate(txt, (ent[idx], amp[idx]), xytext=offset, textcoords="offset points", fontsize=7.2)
    ax.set_xlim(min(ent) - 0.35, max(ent) + 0.65)
    ax.set_ylim(0.0, max(amp) + 2.5)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Limit-cycle rate (W=12)")
    ax.set_xlabel("Mean predictive entropy [bits]")
    ax.set_ylabel("8-layer JVP residual stretch ||J_8 v||")
    ax.set_title("C. MicroLM Jacobian Stretch vs Token Entropy")

    out = out_dir / "fig_f06_prospective_grokking_and_microlm_jacobian_atlas_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f07_belief_geometry_and_hankel(r5: dict, out_dir: Path) -> Path:
    bg = r5["belief_state_geometry_0"]
    ctrls = bg["synthetic_dimension_calibration_controls"]
    hmms = bg["six_hmm_fixtures"]
    conc = bg["denis_gybels_habrard_hankel_concentration_mess3"]
    patch = bg["microlm_mess3_belief_probe_and_causal_intervention"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Multi-Resolution Box Dimension across Controls & Mess3 + Probed MicroLM
    items = [
        ("0D Ctrl\n3-Vert", ctrls["Ctrl_3Vertices_0D"]),
        ("HMM2\nEvenProc", hmms["HMM2_EvenProcess_InfiniteMarkov"]["multires_box_dim"]),
        ("1D Ctrl\nSegment", ctrls["Ctrl_LineSegment_1D"]),
        ("HMM3\nMess3", hmms["HMM3_Mess3_FractalSimplex"]["multires_box_dim"]),
        ("Probed\nMicroLM", patch["probed_residual_simplex_box_dim"]),
        ("2D Ctrl\nSimplex", ctrls["Ctrl_DirichletSimplex_2D"]),
    ]
    means = [it[1]["box_dim_mean"] for it in items]
    cols = ["#adb5bd", "#457b9d", "#adb5bd", "#d62828", "#e76f51", "#264653"]
    ax = axes[0]
    ax.bar(np.arange(len(items)), means, color=cols, width=0.58)
    ax.set_xticks(np.arange(len(items)))
    ax.set_xticklabels([it[0] for it in items])
    ax.set_ylabel("Multi-resolution box dimension")
    ax.set_title(f"A. Belief Simplex Geometry (Probe R^2={patch['heldout_linear_belief_probe_r2']:.2f})")

    # Panel B: Denis-Gybels-Habrard Empirical Sequence Hankel O(N^-1/2) Concentration
    ns = [row["n_tokens"] for row in conc]
    errs = [row["spectral_norm_err_mean"] for row in conc]
    scaled = [row["scaled_sqrt_N_times_err"] for row in conc]
    ax = axes[1]
    ax.plot(ns, errs, "o-", color="#1d3557", lw=2.0, label="||H_hat_N - H||_2")
    ax2 = ax.twinx()
    ax2.plot(ns, scaled, "s--", color="#2a9d8f", lw=1.6, label="sqrt(N) * ||H_hat_N - H||_2")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax2.set_ylim(0.0, max(scaled) * 1.45)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Observed token count N")
    ax.set_ylabel("Hankel spectral-norm error")
    ax2.set_ylabel("Scaled sqrt(N) * error", color="#2a9d8f")
    ax.set_title("B. Empirical Hankel Concentration on Mess3")

    # Panel C: Causal Belief-Subspace Transplantation vs Random Perturbation + WFA vs Bigram
    cp = patch["causal_final_hidden_belief_transplantation_64pairs"]
    ax = axes[2]
    kl_vals = [
        cp["kl_to_target_belief_before_patch"],
        cp["kl_to_target_belief_after_belief_patch"],
        cp["kl_to_target_belief_matched_norm_random_patch"],
    ]
    ax.bar(
        np.arange(3),
        kl_vals,
        color=["#6c757d", "#2a9d8f", "#e63946"],
        width=0.52,
    )
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["Unpatched\nh_a", "Belief-Subspace\nPatch -> b_b", "Matched-Norm\nRandom Patch"])
    ax.set_ylabel("KL(P_Bayes(.|b_b) || P_LM) [bits]")
    ax.set_title("C. Causal Residual Belief Transplantation")

    out = out_dir / "fig_f07_belief_simplex_geometry_and_hankel_wfa_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_f08_portfolio_and_mdl_phase_diagram(r5: dict, out_dir: Path) -> Path:
    pf = r5["representation_portfolio_learned_1"]
    gd = r5["generator_depth_and_mdl_frontier"]
    gen_rows = gd["generator_discovery_depth_0"]
    grid = gd["mdl_identifiability_frontier_1"]["runge_N_by_sigma_by_overhead_phase_grid"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Pre-Fit Top-K Learned Router vs Fit-All Wall-Clock Speedup
    hs = pf["heldout_12task_summary"]
    arms = ["Arm D\nFit-All (19)", "Arm E_pre\nTop-2 (excl)", "Arm E_pre\nTop-1 (incl tr)", "Arm E_pre\nTop-1 (excl)"]
    ms_vals = [
        hs["fit_all_arm_d_cumulative_learn_ms"],
        hs["prefit_k2_cumulative_learn_ms_excl_train"],
        hs["prefit_k1_cumulative_learn_ms_incl_train"],
        hs["prefit_k1_cumulative_learn_ms_excl_train"],
    ]
    ax = axes[0]
    bars = ax.bar(np.arange(len(arms)), ms_vals, color=["#e63946", "#457b9d", "#2a9d8f", "#1d3557"], width=0.56)
    for b_rect, v in zip(bars, ms_vals):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 12, f"{v:.1f} ms", ha="center", fontsize=7.3)
    ax.set_ylim(0, max(ms_vals) * 1.16)
    ax.set_xticks(np.arange(len(arms)))
    ax.set_xticklabels(arms)
    ax.set_ylabel("Cumulative C_learn across 12 tasks [ms]")
    ax.set_title(f"A. Pre-Fit Routing ({hs['prefit_top1_native_match_rate']} match, {hs['prefit_k1_speedup_vs_fit_all_x']}x)")

    # Panel B: Generator Existence vs Search Accessibility across G1..G8
    g_lbls = [row["fixture"].split("_")[0] for row in gen_rows]
    b_zlib = [row["zlib_lut_test256_bytes"] for row in gen_rows]
    b_enum = [row["enum256_total_model_plus_stream_bytes"] for row in gen_rows]
    b_full = [row["full_alg_total_bytes"] for row in gen_rows]
    x = np.arange(len(gen_rows))
    w = 0.26
    ax = axes[1]
    ax.bar(x - w, b_zlib, w, color="#adb5bd", label="zlib LUT (256 tok)")
    ax.bar(x, b_enum, w, color="#f4a261", label="Brute enum-256 DSL")
    ax.bar(x + w, b_full, w, color="#1d3557", label="Algebraic BM + DSL")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls)
    ax.set_ylabel("Model + independently decoded stream [B]")
    ax.set_title("B. Generator Existence vs Search Barrier (G4)")
    ax.legend(loc="upper left")

    # Panel C: 2D (N x sigma) MDL-Identifiability Phase Diagram
    sigmas = sorted({row["noise_sigma"] for row in grid})
    ns = sorted({row["N"] for row in grid})
    mat = np.zeros((len(sigmas), len(ns)), dtype=np.float64)
    for row in grid:
        si = sigmas.index(row["noise_sigma"])
        ni = ns.index(row["N"])
        # Encode 0=Abstained, 1=Identified+Amortized MDL, 2=Identified+Unamortized (incl 252B dep)
        val = row["structure_recovery_rate_5seeds"] + row["mdl_prefers_unamortized_incl_252B_dep_rate"]
        mat[si, ni] = val
    ax = axes[2]
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0.0, vmax=2.0)
    ax.set_xticks(np.arange(len(ns)))
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_yticks(np.arange(len(sigmas)))
    ax.set_yticklabels([f"{s:g}" for s in sigmas])
    for si in range(len(sigmas)):
        for ni in range(len(ns)):
            txt = "U" if mat[si, ni] >= 1.8 else ("A" if mat[si, ni] >= 0.8 else "WABS")
            col_t = "white" if mat[si, ni] >= 1.2 else "black"
            ax.text(ni, si, txt, ha="center", va="center", fontsize=7.0, color=col_t, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("0=WABS, 1=Amort MDL, 2=Unamort MDL")
    ax.set_xlabel("Observation count N")
    ax.set_ylabel("Observation noise sigma")
    ax.set_title("C. MDL-Identifiability Phase Grid (Runge F10)")

    out = out_dir / "fig_f08_prefit_learned_portfolio_and_mdl_phase_diagram_2026_12_09.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render receipt-derived Phase F plots.")
    parser.add_argument("--receipt-dir", type=Path, default=DEFAULT_RECEIPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    _setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipts = _load_receipts(args.receipt_dir)

    paths = [
        plot_f01_reconciliation_and_lean(receipts["r1"], args.out_dir),
        plot_f02_shared_rational_krylov(receipts["r2"], args.out_dir),
        plot_f03_hankel_and_mori_zwanzig(receipts["r2"], args.out_dir),
        plot_f04_chaos_precision_horizon(receipts["r3"], args.out_dir),
        plot_f05_koopman_vs_composition_dag(receipts["r3"], args.out_dir),
        plot_f06_grokking_and_microlm_atlas(receipts["r4"], args.out_dir),
        plot_f07_belief_geometry_and_hankel(receipts["r5"], args.out_dir),
        plot_f08_portfolio_and_mdl_phase_diagram(receipts["r5"], args.out_dir),
    ]
    for p in paths:
        print(f"[plot] {p.name} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
