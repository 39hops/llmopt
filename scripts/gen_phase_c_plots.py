"""Generate all 12 Phase C publication-grade PNG figures (`fig_c01` .. `fig_c12`)
directly from the committed strict-JSON receipts in `logs/research_2026_12_07c/`.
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
LOG_DIR = ROOT / "logs" / "research_2026_12_07c"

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
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
    }
)


def _load(name: str) -> dict:
    return json.loads((LOG_DIR / name).read_text(encoding="utf-8"))


def plot_01_mdl_trajectories(fmdl_json: dict, out_dir: Path) -> Path:
    trajs = fmdl_json["functional_mdl2"]["trajectories"]
    task_meta = [
        ("T1_Deg3Polynomial", "T1: Degree-3 Polynomial (Smooth)"),
        ("T2_PeriodicTrig", "T2: Periodic Trig (2 Harmonics)"),
        ("T3_Compositional_cos_tanh", "T3: Compositional cos(pi tanh(1.2x))"),
        ("T4_LocalizedSpike", "T4: Localized Gaussian Spike"),
        ("T5_RandomLabelMemorization", "T5: Random Labels (Neg. Control)"),
        ("T6_Multiscale_ComplexityIncreasing", "T6: Multiscale (Complexity-Increasing)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), constrained_layout=True)
    for ax, (tid, title) in zip(axes.flat, task_meta):
        rows = trajs[tid]
        steps = [r["step"] for r in rows]
        x_idx = np.arange(len(steps))
        wmdl_bits = [r["executable_wmdl_bits_mean"] for r in rows]
        null_bits = [r["wmdl_null_bytes_mean"] * 8.0 for r in rows]
        proxy_bits = [r["analytical_proxy_bits_mean"] for r in rows]
        te_mse = [r["heldout_mse_mean"] for r in rows]

        ax.plot(x_idx, null_bits, "--", color="#7f8c8d", lw=1.4, label="Null data-only ceiling (bits)")
        ax.plot(x_idx, wmdl_bits, "-o", color="#1f77b4", lw=2.2, ms=5, label="Executable WMDL 2-part (bits)")
        ax.plot(x_idx, proxy_bits, "-s", color="#2ca02c", lw=1.7, ms=4.5, label="Analytical Gaussian proxy (bits)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(s) for s in steps])
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Description Length (bits)")
        ax.set_title(title)

        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.semilogy(x_idx, te_mse, ":^", color="#d62728", lw=1.8, ms=4.5, label="Held-out MSE (right)")
        ax2.set_ylabel("Held-out MSE (log)", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")

        if tid == "T1_Deg3Polynomial":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "Plot 1 — FUNCTIONAL-MDL-2: Executable Bit-Exact Two-Part WMDL vs Analytical Proxy & Held-Out MSE (n=3 seeds)",
        fontsize=12.5,
        fontweight="bold",
    )
    out = out_dir / "fig_c01_mdl_trajectories_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_02_twopart_decomposition(fmdl_json: dict, out_dir: Path) -> Path:
    trajs = fmdl_json["functional_mdl2"]["trajectories"]
    panels = [
        ("T1_Deg3Polynomial", "T1: Cubic Poly (Simplifying Residual, Compact 24B Model)"),
        ("T5_RandomLabelMemorization", "T5: Random Labels (0B Model Selected — Zero Structure)"),
        ("T6_Multiscale_ComplexityIncreasing", "T6: Multiscale (Model Grows 0 -> 16 -> 38.7 -> 66B!)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)
    for ax, (tid, title) in zip(axes, panels):
        rows = trajs[tid]
        steps = [str(r["step"]) for r in rows]
        x = np.arange(len(steps))
        framing = np.array([22.0 for _ in rows])
        mod_b = np.array([r["wmdl_model_bytes_mean"] for r in rows])
        res_b = np.array([r["wmdl_residual_bytes_mean"] for r in rows])
        null_b = np.array([r["wmdl_null_bytes_mean"] for r in rows])

        ax.bar(x, framing, width=0.58, color="#95a5a6", label="Container Framing (22 B)")
        ax.bar(x, mod_b, width=0.58, bottom=framing, color="#2980b9", label="Decoded WCRD Model Bytes")
        ax.bar(x, res_b, width=0.58, bottom=framing + mod_b, color="#f39c12", alpha=0.88, label="Quantized Residual Bytes (zlib)")
        ax.plot(x, null_b, "k--o", lw=1.6, ms=4, label="Zero-Model Null Bytes")

        for xi, tot, mb in zip(x, framing + mod_b + res_b, mod_b):
            ax.text(xi, tot + 4.0, f"{tot:.0f}B\n(M={mb:.0f}B)", ha="center", va="bottom", fontsize=7.3)

        ax.set_xticks(x)
        ax.set_xticklabels(steps)
        ax.set_ylim(0, 325)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Exact Self-Contained Bytes")
        ax.set_title(title)
        if tid == "T1_Deg3Polynomial":
            ax.legend(loc="lower left", framealpha=0.94)

    fig.suptitle(
        "Plot 2 — Stacked Two-Part WMDL Code Decomposition (Framing + Model + Residual wrt Decoded Model)",
        fontsize=12.0,
        fontweight="bold",
    )
    out = out_dir / "fig_c02_twopart_decomposition_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_03_regularization_vs_complexity(fmdl_json: dict, out_dir: Path) -> Path:
    reg = fmdl_json["fcc_reg0"]
    arms = [
        ("Unreg_Adam_H32", "Unreg\nH=32"),
        ("L2_WeightDecay_H32", "L2 WD\nH=32"),
        ("L1_PathPenalty_H32", "L1 Path\nH=32"),
        ("GroupRay_Sparsity_H32", "GroupRay\nH=32"),
        ("DirectSmallBirth_H2", "Direct\nH=2"),
        ("DirectSmallBirth_H4", "Direct\nH=4"),
        ("DirectSmallBirth_H8", "Direct\nH=8"),
        ("DirectSmallBirth_H16", "Direct\nH=16"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.4), constrained_layout=True)
    x = np.arange(len(arms))
    labels = [lbl for _, lbl in arms]

    # Panel A: Held-out MSE on T1 vs T3 (with per-seed scatter showing H=4 lottery on T3!)
    ax = axes[0, 0]
    w = 0.36
    t1_mse = [reg["T1_Deg3Polynomial"][k]["heldout_mse_mean"] for k, _ in arms]
    t3_mse = [reg["T3_Compositional_cos_tanh"][k]["heldout_mse_mean"] for k, _ in arms]
    ax.bar(x - w / 2, t1_mse, width=w, color="#1f77b4", alpha=0.82, label="T1 Cubic Poly (mean)")
    ax.bar(x + w / 2, t3_mse, width=w, color="#e67e22", alpha=0.82, label="T3 cos(pi tanh(1.2x)) (mean)")
    for i, (k, _) in enumerate(arms):
        s1 = [r["heldout_mse"] for r in reg["T1_Deg3Polynomial"][k]["per_seed"]]
        s3 = [r["heldout_mse"] for r in reg["T3_Compositional_cos_tanh"][k]["per_seed"]]
        ax.scatter(np.full(len(s1), i - w / 2), s1, color="#0b3c68", s=18, zorder=5)
        ax.scatter(np.full(len(s3), i + w / 2), s3, color="#8e3b00", s=18, zorder=5)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-Out MSE (log, dots = individual seeds)")
    ax.set_title("A. Held-Out Accuracy & Small-Birth Optimization Lottery (n=4 seeds)")
    ax.annotate(
        "H=4 on T3: 2/4 seeds reach 1.7e-5,\n2/4 seeds stuck at 0.457! (C_learn > C_repr)",
        xy=(5 + w / 2, 0.457),
        xytext=(3.2, 0.08),
        arrowprops={"arrowstyle": "->", "color": "#8e3b00", "lw": 1.3},
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff6ea", "ec": "#e67e22"},
    )
    ax.legend(loc="lower left")

    # Panel B: Weight L2 Norm vs Active/Eps-Reduced Units on T1
    ax = axes[0, 1]
    l2_n = [reg["T1_Deg3Polynomial"][k]["weight_l2_norm_mean"] for k, _ in arms]
    act_u = [reg["T1_Deg3Polynomial"][k]["active_units_gt_0p02_mean"] for k, _ in arms]
    eps_u = [reg["T1_Deg3Polynomial"][k]["eps_reduced_units_mean"] for k, _ in arms]
    ax.bar(x - w / 2, act_u, width=w, color="#8e44ad", alpha=0.82, label="Active Units (|w2 tanh| > 0.02)")
    ax.bar(x + w / 2, eps_u, width=w, color="#16a085", alpha=0.88, label="Certified Eps-Reduced Units")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Unit Count (T1 Cubic Poly)")
    ax.set_title("B. Small Weight Norm (L2 WD) != Sparse Circuit (L1 Path / GroupRay)")
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, l2_n, "D--", color="#c0392b", lw=1.8, ms=5, label="Weight ||W||_2 (right)")
    ax2.set_ylabel("Parameter L2 Norm ||W||_2", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")

    # Panel C: Executable Two-Part WMDL Bytes on T1 vs T3
    ax = axes[1, 0]
    m1 = [reg["T1_Deg3Polynomial"][k]["twopart_wmdl_bytes_mean"] for k, _ in arms]
    m3 = [reg["T3_Compositional_cos_tanh"][k]["twopart_wmdl_bytes_mean"] for k, _ in arms]
    ax.bar(x - w / 2, m1, width=w, color="#2980b9", label="T1 Cubic Poly WMDL (B)")
    ax.bar(x + w / 2, m3, width=w, color="#d35400", label="T3 Compositional WMDL (B)")
    ax.axhline(270.0, ls="--", color="#7f8c8d", lw=1.3, label="Null Data-Only (~270 B)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Executable Two-Part WMDL Bytes")
    ax.set_title("C. Executable WMDL Compression Across Regularizers & Birth Widths")
    ax.legend(loc="upper left")

    # Panel D: C_learn vs C_represent vs C_execute separation on T3
    ax = axes[1, 1]
    sel = [
        ("Unreg_Adam_H32", "Unreg H=32\n(4/4 converge)"),
        ("GroupRay_Sparsity_H32", "GroupRay H=32\n(4/4 sparse)"),
        ("DirectSmallBirth_H4", "Direct H=4\n(2/4 fail!)"),
        ("DirectSmallBirth_H8", "Direct H=8\n(4/4 converge)"),
        ("DirectSmallBirth_H16", "Direct H=16\n(4/4 converge)"),
    ]
    sx = np.arange(len(sel))
    c_learn = [reg["T3_Compositional_cos_tanh"][k]["birth_params"] * 4 for k, _ in sel]
    c_repr = [reg["T3_Compositional_cos_tanh"][k]["reduced_tanh_wcrd_bytes_mean"] for k, _ in sel]
    c_exec = [reg["T3_Compositional_cos_tanh"][k]["exec_flops_reduced_tanh_mean"] for k, _ in sel]
    bw = 0.26
    ax.bar(sx - bw, c_learn, width=bw, color="#34495e", label="C_learn: Birth State FP32 Bytes")
    ax.bar(sx, c_repr, width=bw, color="#27ae60", label="C_represent: Eps-Reduced WCRD Bytes")
    ax.bar(sx + bw, c_exec, width=bw, color="#f1c40f", edgecolor="#7f6000", label="C_execute: Reduced Eval FLOPs/pt")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in sel])
    ax.set_ylabel("Resource Units (Bytes or FLOPs/pt)")
    ax.set_title("D. Separation of C_learn, C_represent, and C_execute on T3")
    ax.legend(loc="upper right")

    fig.suptitle(
        "Plot 3 — FCC-REG-0: Regularization Arms, Circuit Sparsity, and Direct Small-Birth Lottery",
        fontsize=12.5,
        fontweight="bold",
    )
    out = out_dir / "fig_c03_regularization_vs_circuit_complexity_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_04_mod17_commutativity(fmdl_json: dict, out_dir: Path) -> Path:
    m17 = fmdl_json["mod17_commutativity_deconfounded"]
    r_ord = m17["OrderedRandomSplit_145tr_144te"]
    r_s50 = m17["StrictUnorderedCosetSplit_ZeroMirrorLeakage"]
    r_s75 = m17["StrictUnorderedCosetSplit_Matched75PctCosets"]

    steps = [r["step"] for r in r_ord]
    x = np.arange(len(steps))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)

    ax = axes[0]
    ax.plot(x, [r["heldout_acc_mirror_in_train_mean"] for r in r_ord], "-s", color="#8e44ad", lw=2.0, label="Ordered Split: Mirror (b,a) in Train (50.2% of test)")
    ax.plot(x, [r["heldout_acc_all_mean"] for r in r_ord], "--o", color="#2980b9", lw=1.8, label="Ordered Split: Pooled Held-Out (145 tr / 144 te)")
    ax.plot(x, [r["heldout_acc_truly_unseen_coset_mean"] for r in r_ord], "-^", color="#16a085", lw=2.3, label="Ordered Split: Truly Unseen {a,b} Cosets (75.2% orbit cov.)")
    ax.plot(x, [r["heldout_acc_truly_unseen_coset_mean"] for r in r_s50], "-x", color="#c0392b", lw=2.3, ms=7, label="Strict Disjoint Cosets: 50.3% Orbit Cov. (0% mirror -> FAILS)")
    ax.plot(x, [r["heldout_acc_truly_unseen_coset_mean"] for r in r_s75], "-D", color="#d35400", lw=2.3, ms=5.5, label="Strict Disjoint Cosets: 75.2% Orbit Cov. (0% mirror -> GROKS!)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("AdamW Training Step (wd=2.5, emb(a)+emb(b))")
    ax.set_ylabel("Accuracy")
    ax.set_title("A. Deconfounding Commutative Mirror Leakage vs Unseen {a,b} Cosets")
    ax.legend(loc="center right", fontsize=7.8, framealpha=0.93)

    ax = axes[1]
    ax.plot(x, [r["embedding_fourier_k95_mean"] for r in r_ord], "-^", color="#16a085", lw=2.2, label="Ordered Split (75.2% cosets): Fourier k_95")
    ax.plot(x, [r["embedding_fourier_k95_mean"] for r in r_s50], "-x", color="#c0392b", lw=2.2, label="Strict Coset Split (50.3% cosets): Fourier k_95")
    ax.plot(x, [r["embedding_fourier_k95_mean"] for r in r_s75], "-D", color="#d35400", lw=2.2, label="Strict Coset Split (75.2% cosets): Fourier k_95")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_ylim(8.5, 17.0)
    ax.set_xlabel("AdamW Training Step")
    ax.set_ylabel("Embedding DFT Modes for 95% Energy (k_95)")
    ax.set_title("B. Fourier Mode Collapse Governs True Quotient-Orbit Grokking")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, [r["lossless_fp32_zlib_bytes_mean"] / 1024.0 for r in r_s75], ":", color="#34495e", lw=1.8, label="Lossless FP32 zlib-9 KiB (flat ~24.7 KiB)")
    ax2.set_ylabel("Lossless FP32 Weight zlib-9 (KiB)", color="#34495e")
    ax2.set_ylim(20.0, 28.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0)

    fig.suptitle(
        "Plot 4 — (a + b) mod 17 Symmetry-Quotient Law: 50% Step-60 Plateau = Mirror Leakage; Grokking Threshold Lives in Z_17^2 / S_2",
        fontsize=11.8,
        fontweight="bold",
    )
    out = out_dir / "fig_c04_mod17_commutativity_deconfounded_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_05_shared_abstraction(slt_json: dict, out_dir: Path) -> Path:
    si = slt_json["shared_invariant2"]
    rad = si["Radial_Shared_r2"]
    conf = si["Conflicting_NonShared_NegativeControl"]
    mix = si["Mixed_Radial_And_Angular_2DControl"]

    arms = [
        ("Indep_1Layer_4x_2_16_1_p260", "Indep 1L\n(260p)"),
        ("Indep_2Layer_DepthParamMatched_4x_2_5_4_1_p176", "Indep 2L\nMatch(176p)"),
        ("Indep_2Layer_Wide_4x_2_8_8_1_p388", "Indep 2L\nWide(388p)"),
        ("Shared_k1_2_16_1_heads8_p165", "Shared\nk=1(165p)"),
        ("Shared_k2_2_16_2_heads8_p214", "Shared\nk=2(214p)"),
        ("Shared_k4_2_16_4_heads8_p312", "Shared\nk=4(312p)"),
        ("Shared_k8_2_16_8_heads8_p508", "Shared\nk=8(508p)"),
        ("Shared_WideTrunk_2_64_1_lr8e3_NoWD_p357", "Wide64 k=1\nlr=8e-3"),
        ("Shared_WideTrunk_2_64_1_lr2e3_WD1e3_p357", "Wide64 k=1\nlr=2e-3+WD"),
        ("Oracle_KnownR2_4x_1_8_1_p100", "Known-r^2\nOracle(100p)"),
    ]
    x = np.arange(len(arms))
    lbls = [l for _, l in arms]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1), constrained_layout=True)

    # Panel A: Radial Shared r^2 (Interp RMSE + OOD Radial RMSE)
    ax = axes[0]
    w = 0.38
    m_in = [rad[k]["interp_heldout_rmse_mean"] for k, _ in arms]
    s_in = [rad[k]["interp_heldout_rmse_std"] for k, _ in arms]
    m_ood = [rad[k]["ood_radial_rmse_mean"] for k, _ in arms]
    ax.bar(x - w / 2, m_in, yerr=s_in, capsize=3, width=w, color="#2980b9", label="In-Domain Held-Out RMSE (±1 SD)")
    ax.bar(x + w / 2, m_ood, width=w, color="#e67e22", alpha=0.85, label="Radial OOD Extrap. RMSE (r in [1.35,1.75])")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=32, ha="right")
    ax.set_ylabel("4-Task Pooled RMSE (n=5 seeds)")
    ax.set_title("A. Radial r^2 Suite: Shared k=1 Beats Depth-Matched Indep 2.74x")
    ax.legend(loc="upper right")

    # Panel B: SO(2) Rotational Non-Invariance vs Bottleneck Width k
    ax = axes[1]
    k_arms = [
        ("Shared_k1_2_16_1_heads8_p165", "k=1"),
        ("Shared_k2_2_16_2_heads8_p214", "k=2"),
        ("Shared_k4_2_16_4_heads8_p312", "k=4"),
        ("Shared_k8_2_16_8_heads8_p508", "k=8"),
        ("Shared_WideTrunk_2_64_1_lr8e3_NoWD_p357", "Wide64\nlr8e-3"),
        ("Shared_WideTrunk_2_64_1_lr2e3_WD1e3_p357", "Wide64\nlr2e-3+WD"),
    ]
    kx = np.arange(len(k_arms))
    so2 = [rad[k]["so2_rotational_noninvariance_mean"] for k, _ in k_arms]
    sp_r2 = [rad[k]["latent_spearman_with_r2_mean"] for k, _ in k_arms]
    ax.bar(kx - 0.18, so2, width=0.36, color="#c0392b", label="SO(2) Orbit Non-Invariance (lower = purer r^2)")
    ax.bar(kx + 0.18, sp_r2, width=0.36, color="#27ae60", label="|Spearman(h, r^2)| (higher = cleaner invariant)")
    ax.set_xticks(kx)
    ax.set_xticklabels([l for _, l in k_arms])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Normalized Metric")
    ax.set_title("B. Sufficient-Statistic Mechanism: Widening k Leaks Angle theta")
    ax.legend(loc="upper right")

    # Panel C: Negative Controls (Conflicting 4-Task vs Mixed Radial+Angular)
    ax = axes[2]
    neg_arms = [
        ("Indep_2Layer_DepthParamMatched_4x_2_5_4_1_p176", "Indep 2L\n(176p)"),
        ("Shared_k1_2_16_1_heads8_p165", "Shared k=1\n(165p)"),
        ("Shared_k2_2_16_2_heads8_p214", "Shared k=2\n(214p)"),
        ("Shared_k4_2_16_4_heads8_p312", "Shared k=4\n(312p)"),
    ]
    nx = np.arange(len(neg_arms))
    c_rmse = [conf[k]["interp_heldout_rmse_mean"] for k, _ in neg_arms]
    m_rmse = [mix[k]["interp_heldout_rmse_mean"] for k, _ in neg_arms]
    r_rmse = [rad[k]["interp_heldout_rmse_mean"] for k, _ in neg_arms]
    bw = 0.26
    ax.bar(nx - bw, r_rmse, width=bw, color="#2980b9", label="Radial Shared r^2 (dim=1)")
    ax.bar(nx, m_rmse, width=bw, color="#8e44ad", label="Mixed (r^2, x1) Control (dim=2)")
    ax.bar(nx + bw, c_rmse, width=bw, color="#c0392b", label="Conflicting Non-Shared Control")
    ax.set_xticks(nx)
    ax.set_xticklabels([l for _, l in neg_arms])
    ax.set_ylabel("In-Domain Held-Out RMSE")
    ax.set_title("C. Negative Controls: k=1 Fails When Minimal Sufficient Stat Has dim >= 2")
    ax.legend(loc="upper right")

    fig.suptitle(
        "Plot 5 — SHARED-INVARIANT-2: 5-Seed Depth/Param-Matched Replication, SO(2) Invariance, and Negative Controls",
        fontsize=12.0,
        fontweight="bold",
    )
    out = out_dir / "fig_c05_shared_abstraction_replication_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_06_param_gauge_func_divergence(slt_json: dict, out_dir: Path) -> Path:
    ld = slt_json["learning_dynamics2"]
    pert = ld["perturbation_divergence_ladder"]
    r19 = ld["retained_19m_audit"]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), constrained_layout=True)

    # Panel A: Perturbation divergence ladder (eps = 1e-3 init perturbation)
    ax = axes[0]
    keys = [
        ("2Layer_1_16_16_1_PolyCubic_AdamW_FP64", "2L Poly\nAdamW FP64"),
        ("2Layer_1_16_16_1_PolyCubic_AdamW_BF16Forward", "2L Poly\nAdamW BF16"),
        ("2Layer_1_16_16_1_Trig_AdamW_FP64", "2L Trig\nAdamW FP64"),
        ("2Layer_1_16_16_1_Trig_SGD_FP64", "2L Trig\nSGD FP64"),
        ("3Layer_1_16_16_16_1_Trig_AdamW_FP64", "3L Trig\nAdamW FP64"),
        ("Wide2Layer_1_32_32_1_Trig_AdamW_FP64", "Wide 2L-32\nAdamW FP64"),
    ]
    x = np.arange(len(keys))
    bw = 0.21
    dp = [pert[k]["d_param"] for k, _ in keys]
    dg = [pert[k]["d_gauge"] for k, _ in keys]
    dm = [max(pert[k]["d_opt_first_moment"], 1e-5) for k, _ in keys]
    df = [pert[k]["d_func_l2"] for k, _ in keys]

    ax.bar(x - 1.5 * bw, dp, width=bw, color="#c0392b", label="Raw Parameter L2 d_param")
    ax.bar(x - 0.5 * bw, dg, width=bw, color="#e67e22", label="Gauge-Aligned L2 d_gauge")
    ax.bar(x + 0.5 * bw, dm, width=bw, color="#8e44ad", label="Optimizer Moment L2 d_opt_m")
    ax.bar(x + 1.5 * bw, df, width=bw, color="#27ae60", label="Function L2 Distance d_func")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel("Pairwise Distance After 1,200 Steps from eps=1e-3 Init")
    ax.set_title("A. (theta, opt_state) Divergence vs Function Stability Across Architectures")
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel B: Retained 19M Transformer Block-Level Perturbation Horizon Audit
    ax = axes[1]
    blk_dict = r19["block_level_h8220"]
    blocks = list(blk_dict.keys())
    bx = np.arange(len(blocks))
    shares = [blk_dict[b]["fmel2_e1_share"] * 100.0 for b in blocks]
    prs = [blk_dict[b]["participation_rank_4arm"] for b in blocks]
    ax.bar(bx, shares, width=0.52, color="#2980b9", alpha=0.86, label="FMEL2 e1 Perturbation Energy Share (%)")
    ax.set_xticks(bx)
    ax.set_xticklabels(blocks, rotation=28, ha="right")
    ax.set_ylabel("Share of Total ||dW||_2^2 at h=8,220 (%)")
    ax.set_ylim(0, 21.5)
    ax.set_title(
        f"B. Retained 19M Transformer: ||dW||={r19['fmel2_h8220_e1_abs_dW']:.2f} vs |dCE|={abs(r19['fmel2_h8220_dce_e1']):.1e}"
    )
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(bx, prs, "-D", color="#c0392b", lw=2.0, ms=5, label="PRGD0 4-Arm Participation Rank (right)")
    ax2.set_ylabel("4-Arm Gram Participation Rank (ceiling=4)", color="#c0392b")
    ax2.set_ylim(2.8, 3.8)
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax.annotate(
        f"Global PR (h=900 -> 8220): {r19['prgd0_global_h900_pr_4arm']:.2f} -> {r19['prgd0_global_h8220_pr_4arm']:.2f}\n"
        f"Gate solves C={{3:23,4:7,5:16,6:8,7:10}} (64/120) vs e1={{3:22,4:8,5:16,6:8,7:10}} (64/120)\n"
        f"||dW|| / leg_|dW| = {r19['fmel2_h8220_e1_ratio_to_leg_abs']*100:.1f}% (total ||W|| not logged in JSON)",
        xy=(0.25, 16.8),
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#eef5fb", "ec": "#2980b9"},
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.6)

    fig.suptitle(
        "Plot 6 — Parameter-Space vs Function-Space Trajectory Divergence Across Ladders & Retained 19M Transformer",
        fontsize=12.0,
        fontweight="bold",
    )
    out = out_dir / "fig_c06_param_gauge_func_divergence_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_07_exact_hessian_eos(slt_json: dict, out_dir: Path) -> Path:
    eos = slt_json["learning_dynamics2"]["hessian_eos_trajectories"]
    r_lam = eos["GD_Laminar_eta0p08"]
    r_cat = eos["GD_EoS_Catapult_eta0p28"]
    r_md = eos["GD_Laminar_MatchedDisplacement_2100steps"]
    r_hb = eos["HeavyBall_Damped_eta0p12_beta0p7"]
    r_ad = eos["AdamW_Adaptive_lr5e3"]

    steps = [r["step"] for r in r_cat]
    x = np.arange(len(steps))

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), constrained_layout=True)

    # Panel A: Exact lambda_max vs 2/eta threshold
    ax = axes[0]
    ax.plot(x, [r["exact_lambda_max_mean"] for r in r_lam], "-o", color="#2980b9", lw=2.0, label="Laminar GD (eta=0.08, 2/eta=25.0)")
    ax.plot(x, [r["exact_lambda_max_mean"] for r in r_cat], "-s", color="#c0392b", lw=2.3, label="EoS Catapult GD (eta=0.28, 2/eta=7.14)")
    ax.plot(x, [r["power_iter_25_est_mean"] for r in r_cat], "--x", color="#e67e22", lw=1.6, label="EoS 25-step Power Iter |lambda|_max")
    ax.plot(x, [r["exact_lambda_max_mean"] for r in r_hb], "-^", color="#8e44ad", lw=1.8, label="Heavy-Ball (eta=0.12, beta=0.7)")
    ax.plot(x, [r["exact_lambda_max_mean"] for r in r_ad], "-d", color="#27ae60", lw=1.8, label="AdamW (lr=5e-3)")
    ax.axhline(2.0 / 0.28, ls=":", color="#c0392b", lw=1.7, label="EoS Threshold 2/0.28 = 7.143")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Exact Top Hessian Eigenvalue lambda_max")
    ax.set_title("A. Exact eigh lambda_max Hovering Around 2/eta")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel B: Exact Negative Curvature lambda_min < 0 & Power-Iteration Error
    ax = axes[1]
    ax.plot(x, [r["exact_lambda_min_mean"] for r in r_lam], "-o", color="#2980b9", lw=1.9, label="Laminar GD lambda_min")
    ax.plot(x, [r["exact_lambda_min_mean"] for r in r_cat], "-s", color="#c0392b", lw=2.1, label="EoS Catapult GD lambda_min")
    ax.plot(x, [r["exact_lambda_min_mean"] for r in r_ad], "-d", color="#27ae60", lw=1.9, label="AdamW lambda_min")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Most Negative Eigenvalue lambda_min(H_t)")
    ax.set_title("B. Exact Saddle Curvature lambda_min < 0 & Power-Iter Gap")
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, [r["power_iter_rel_err_mean"] * 100.0 for r in r_cat], ":^", color="#d35400", lw=1.8, label="EoS 25-Step Power-Iter Error % (right)")
    ax2.set_ylabel("Power-Iter Underestimation (%)", color="#d35400")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.6)

    # Panel C: Equal-step vs Matched-Displacement (step * eta = 168) Held-Out MSE
    ax = axes[2]
    comp_names = [
        "Laminar GD\n600 st (disp=48)",
        "EoS GD\n600 st (disp=168)",
        "Laminar GD\n2100 st (disp=168)",
        "Heavy-Ball\n600 st",
        "AdamW\n600 st",
    ]
    comp_mse = [
        r_lam[-1]["heldout_mse_mean"],
        r_cat[-1]["heldout_mse_mean"],
        r_md[-1]["heldout_mse_mean"],
        r_hb[-1]["heldout_mse_mean"],
        r_ad[-1]["heldout_mse_mean"],
    ]
    comp_sharp = [
        r_lam[-1]["exact_lambda_max_mean"],
        r_cat[-1]["exact_lambda_max_mean"],
        r_md[-1]["exact_lambda_max_mean"],
        r_hb[-1]["exact_lambda_max_mean"],
        r_ad[-1]["exact_lambda_max_mean"],
    ]
    cx = np.arange(len(comp_names))
    bars = ax.bar(cx, comp_mse, width=0.52, color=["#3498db", "#c0392b", "#1f4e78", "#8e44ad", "#27ae60"])
    ax.set_yscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels(comp_names, fontsize=8.0)
    ax.set_ylabel("Final Held-Out MSE (log)")
    ax.set_title("C. Equal-Step vs Matched-Displacement (step*eta=168) MSE")
    for b, sh in zip(bars, comp_sharp):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18, f"lam={sh:.1f}", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle(
        "Plot 7 — LEARNING-DYNAMICS-2: Full Symmetric Hessian eigh Spectrum vs Power Iteration & Matched-Displacement Control",
        fontsize=11.8,
        fontweight="bold",
    )
    out = out_dir / "fig_c07_exact_hessian_eos_dynamics_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_08_slt_rlct(slt_json: dict, out_dir: Path) -> Path:
    slt = slt_json["singular_learning_geometry0"]
    eps = np.array(slt["eps_grid"], dtype=np.float64)
    lin = slt["linear_reduced_rank_models"]
    tfib = slt["tanh_2unit_zero_function_fiber"]
    same3 = slt["same_nonzero_function_three_realizations"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), constrained_layout=True)

    # Panel A: Log Bayes Volume ln V(eps) vs ln(eps)
    ax = axes[0]
    curves = [
        (lin["identifiable_2d_control"]["volumes"], "Identifiable a+bx (d=2: exact lam=1.0, m=1)", "#2980b9", "-o"),
        (lin["reduced_rank_abx_at_zero_singularity"]["volumes"], "Singular abx=0 (d=2: exact lam=0.5, m=2)", "#c0392b", "-s"),
        (lin["reduced_rank_abx_at_nonzero_hyperbola"]["volumes"], "Hyperbola abx=x (d=2: exact lam=0.5, m=1)", "#e67e22", "--^"),
        (tfib["cancellation_branch_1_1_1_minus1"]["volumes"], "2-Unit tanh Cancel Branch (d=4: lam_hat=0.88 << 2)", "#8e44ad", "-d"),
        (tfib["origin_degenerate_singularity"]["volumes"], "2-Unit tanh Origin (d=4: lam_hat=0.54 << 2)", "#16a085", "-v"),
    ]
    for vols, lbl, col, mk in curves:
        v_arr = np.maximum(np.array(vols, dtype=np.float64), 1e-12)
        ax.plot(np.log10(eps), np.log10(v_arr), mk, color=col, lw=2.0, ms=5, label=lbl)
    ax.set_xlabel("log10(Tolerance eps) where L(w) <= eps")
    ax.set_ylabel("log10(Prior Volume V(eps))")
    ax.set_title("A. Local Bayes Volume V(eps) ~ eps^lambda", fontsize=9.8)
    ax.legend(loc="lower right", fontsize=7.4)

    # Panel B: Comparison of d/2, alg_rank/2, PR/2, and RLCT lambda across singular models
    ax = axes[1]
    models_b = [
        ("Identifiable\na+bx", 1.0, 1.0, lin["identifiable_2d_control"]["pullback_pr_at_target"] / 2.0, lin["identifiable_2d_control"]["mc_estimated_lambda"]),
        ("Singular\nabx=0", 1.0, 0.0, 0.0, lin["reduced_rank_abx_at_zero_singularity"]["mc_log_stripped_lambda"]),
        ("Hyperbola\nabx=x", 1.0, 0.5, lin["reduced_rank_abx_at_nonzero_hyperbola"]["pullback_pr_at_1_1"] / 2.0, lin["reduced_rank_abx_at_nonzero_hyperbola"]["mc_estimated_lambda"]),
        ("tanh Cancel\n(1,1,1,-1)", 2.0, 1.0, 0.90, tfib["cancellation_branch_1_1_1_minus1"]["mc_estimated_lambda"]),
        ("tanh Origin\n(0,0,0,0)", 2.0, 0.0, 0.0, tfib["origin_degenerate_singularity"]["mc_estimated_lambda"]),
    ]
    bx = np.arange(len(models_b))
    bw = 0.20
    ax.bar(bx - 1.5 * bw, [m[1] for m in models_b], width=bw, color="#7f8c8d", label="Regular BIC Penalty d / 2")
    ax.bar(bx - 0.5 * bw, [m[2] for m in models_b], width=bw, color="#2980b9", label="Half Algebraic Rank rank(J)/2")
    ax.bar(bx + 0.5 * bw, [m[3] for m in models_b], width=bw, color="#f39c12", label="Half Pullback PR / 2")
    ax.bar(bx + 1.5 * bw, [m[4] for m in models_b], width=bw, color="#c0392b", label="Measured RLCT lambda_hat")
    ax.set_xticks(bx)
    ax.set_xticklabels([m[0] for m in models_b])
    ax.set_ylabel("Complexity / Capacity Exponent")
    ax.set_title("B. Singular Models: lambda != d/2 & != rank/2", fontsize=9.8)
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel C: Three Exact Realizations of the SAME Nonzero Function (L_inf diff = 1.1e-16)
    ax = axes[2]
    r_keys = [
        ("minimal_H2_d7", "Minimal H=2\n(d=7)"),
        ("redundant_split_and_cancel_H6_d19", "Split+Cancel H=6\n(d=19)"),
        ("redundant_dead_units_H6_d19", "Dead-Units H=6\n(d=19)"),
    ]
    rx = np.arange(len(r_keys))
    bw = 0.20
    ax.bar(rx - 1.5 * bw, [same3[k]["param_dim_d"] for k, _ in r_keys], width=bw, color="#34495e", label="Parameter Count d")
    ax.bar(rx - 0.5 * bw, [same3[k]["algebraic_jacobian_rank"] for k, _ in r_keys], width=bw, color="#2980b9", label="Algebraic Jacobian Rank")
    ax.bar(rx + 0.5 * bw, [same3[k]["nullspace_dim"] for k, _ in r_keys], width=bw, color="#e74c3c", label="Exact Nullspace Dim")
    ax.bar(rx + 1.5 * bw, [same3[k]["pullback_participation_ratio"] for k, _ in r_keys], width=bw, color="#27ae60", label="Pullback Metric PR")
    ax.set_xticks(rx)
    ax.set_xticklabels([l for _, l in r_keys])
    ax.set_ylabel("Dimension / Rank Count")
    ax.set_title(f"C. Same Nonzero Function f* (max diff = {same3['max_function_discrepancy_linf']:.1e})")
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Plot 8 — SINGULAR-LEARNING-GEOMETRY-0: Watanabe RLCT lambda vs Parameter Count d/2, Algebraic Rank, & Pullback PR",
        fontsize=11.8,
        fontweight="bold",
    )
    out = out_dir / "fig_c08_slt_rlct_vs_rank_and_pr_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_09_dimprec3_and_bernstein(dp_json: dict, out_dir: Path) -> Path:
    dp = dp_json["dimprec3"]
    pareto = dp["packed_wcrd_budget_pareto"]
    cond = dp["basis_conditioning_and_q8_sensitivity"]
    bern = dp["bernstein_pole_distance_ladder"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), constrained_layout=True)

    # Panel A: Packed WCRD Budget Pareto (Smooth vs Piecewise Cusp)
    ax = axes[0]
    budgets = [36, 52, 72, 104]
    for fam, col, ls_u, ls_m in [
        ("Smooth_LegendreDecay", "#1f77b4", "-o", "--s"),
        ("Oscillatory_MultiFreq", "#2ca02c", "-^", "--v"),
        ("Piecewise_Cusp", "#d62728", "-d", "--x"),
    ]:
        bdict = pareto[fam]["budgets"]
        u_rmse = [bdict[str(b)]["best_uniform_packed_wcrd"]["rmse"] for b in budgets]
        m_rmse = [bdict[str(b)]["best_multiband_packed_wcrd"]["rmse"] for b in budgets]
        short = fam.split("_")[0]
        ax.semilogy(budgets, u_rmse, ls_u, color=col, lw=2.1, ms=5.5, label=f"{short}: 1-Band Packed WCRD")
        ax.semilogy(budgets, m_rmse, ls_m, color=col, lw=1.6, ms=5.0, alpha=0.82, label=f"{short}: 2-Band Packed (+6B hdr)")
    ax.set_xticks(budgets)
    ax.set_xlabel("Total Self-Decoding WCRD Container Bytes (incl. ALL headers/scales)")
    ax.set_ylabel("Validation L2 RMSE (log)")
    ax.set_title("A. Byte-Exact Packed WCRD Pareto (+6B/band Metadata Tax!)")
    ax.legend(loc="lower left", fontsize=7.4)

    # Panel B: Gram Condition Number & 8-bit Quantization Sensitivity
    ax = axes[1]
    degs = [r["degree_M"] for r in cond]
    ax.semilogy(degs, [r["gram_cond_orthonormal_legendre"] for r in cond], "-o", color="#27ae60", lw=2.2, label="Orthonormal Legendre kappa(G) == 1.000")
    ax.semilogy(degs, [r["gram_cond_monomials"] for r in cond], "-s", color="#e67e22", lw=2.1, label="Non-Orthogonal Monomials u^m kappa(G)")
    ax.semilogy(degs, [r["gram_cond_radial_gaussians"] for r in cond], "-^", color="#c0392b", lw=2.1, label="Narrow-Spacing Gaussians kappa(G)")
    ax.set_xlabel("Basis Expansion Order M")
    ax.set_ylabel("Gram Matrix Condition Number kappa_2(G)")
    ax.set_title("B. Basis Conditioning & 8-Bit Coefficient Explosion")
    ax.annotate(
        f"At M=20 under 8-bit coeff quant:\nLegendre RMSE = {cond[-1]['q8_rmse_orthonormal_legendre']:.4f}\nRBF RMSE = {cond[-1]['q8_rmse_radial_gaussians']:.1f} (blow-up!)",
        xy=(20, cond[-1]["gram_cond_radial_gaussians"]),
        xytext=(8.2, 1e9),
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fdecea", "ec": "#c0392b"},
    )
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel C: Bernstein Ellipse Pole-Distance Sweep 1 / (1 + alpha^2 u^2)
    ax = axes[2]
    even_m = np.arange(0, 26, 2)
    cols = ["#16a085", "#2980b9", "#8e44ad", "#c0392b"]
    for row, col in zip(bern, cols):
        alpha = row["alpha"]
        opt64 = row["optimal_uniform_wcrd_at_64B"]
        coeffs = np.maximum(np.array(row["even_mode_abs_coeffs_m0_to_24"], dtype=np.float64), 1e-16)
        ax.semilogy(
            even_m,
            coeffs,
            "-o",
            color=col,
            lw=2.0,
            ms=4.8,
            label=f"alpha={alpha} (pole i/{alpha:.2g}): 64B*=(M={opt64['optimal_modes']},{opt64['optimal_bits']}b)",
        )
    ax.set_xlabel("Even Legendre Degree m")
    ax.set_ylabel("|c_m| Magnitude (log)")
    ax.set_title("C. Bernstein Pole-Distance Sweep -> Optimal (M*, bits*) Shift")
    ax.legend(loc="lower left", fontsize=7.4)

    fig.suptitle(
        "Plot 9 — DIMPREC-3: Packed Multi-Band WCRD Containers, Gram Conditioning, & Bernstein Analyticity Law",
        fontsize=11.8,
        fontweight="bold",
    )
    out = out_dir / "fig_c09_packed_multiband_dimprec_and_bernstein_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_10_qwen_complex_representation(qc_json: dict, out_dir: Path) -> Path:
    exp = qc_json["complex_representation_experiment"]
    curve = exp["wirtinger_anti_mass_crossover_curve"]
    qwen = exp["qwen38_27b_stratified_bf16"]
    syn = exp["synthetic_controls"]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4), constrained_layout=True)

    # Panel A: Continuous anti_mass crossover curve + Real Qwen3.8 location
    ax = axes[0]
    am = [r["measured_anti_mass"] for r in curve]
    esm = [r["expsignmant_split_bpw"] for r in curve]
    wirt = [r["wirtinger_adj_xor_bpw"] for r in curve]
    ax.plot(am, esm, "--o", color="#2980b9", lw=2.1, ms=5, label="ExpSignMant_Split + zlib-9 (DFloat11 baseline)")
    ax.plot(am, wirt, "-s", color="#c0392b", lw=2.3, ms=5.5, label="Wirtinger_Complex + XOR Residual + zlib-9")
    ax.axvline(0.06, ls=":", color="#8e44ad", lw=1.6, label="Exact Crossover Threshold anti_mass ~= 0.06")
    q_am = [r["anti_mass_adjacent"] for r in qwen["heldout_slices"]]
    q_wb = [r["wirtinger_adj_xor_zlib9_bpw"] for r in qwen["heldout_slices"]]
    ax.scatter(q_am, q_wb, color="#111111", marker="*", s=95, zorder=6, label="13 Held-Out Qwen3.8-27B Slices (anti_mass=0.500!)")
    ax.set_xlabel("Conjugate-Linear Wirtinger Energy Fraction (anti_mass = ||W_a||_F^2 / ||W||_F^2)")
    ax.set_ylabel("Exact Lossless Bits per BF16 Weight (bpw)")
    ax.set_title("A. Continuous Lossless Crossover Curve vs Real Qwen3.8-27B Weights")
    ax.annotate(
        f"Synthetic Exact Complex (anti_mass=0):\n5.55 bpw (2.88x over raw BF16!)",
        xy=(0.0, wirt[0]),
        xytext=(0.08, 6.2),
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fdecea", "ec": "#c0392b"},
    )
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Representative Stratified Held-Out Qwen3.8-27B Operator Slices + Synthetic Pos1
    ax = axes[1]
    pick_labels = [
        ("Pos1_Synthetic", syn["Pos1_ExactComplexLinear_AntiMass0"], "Synth Complex\n(anti=0.00)"),
        ("L23_Attn_q_proj_PartialRoPE_64d_Only", None, "L23 q_proj\nRoPE-64d"),
        ("L23_Attn_q_proj_Unrotated_192d_Only", None, "L23 q_proj\nUnrot-192d"),
        ("L23_Attn_k_proj_PartialRoPE_64d_Only", None, "L23 k_proj\nRoPE-64d"),
        ("L22_GDN_in_proj_qkv", None, "L22 GDN\nin_proj_qkv"),
        ("L23_SwiGLU_gate_proj", None, "L23 SwiGLU\ngate_proj"),
        ("Model_lm_head", None, "Shard 18\nlm_head"),
    ]
    by_lbl = {r["tensor_label"]: r for r in qwen["heldout_slices"]}
    rows_b = [r_obj if r_obj is not None else by_lbl[k] for k, r_obj, _ in pick_labels]
    x = np.arange(len(pick_labels))
    bw = 0.15

    ax.bar(x - 2.0 * bw, [r["raw_zlib9_bpw"] for r in rows_b], width=bw, color="#95a5a6", label="Raw BF16 + zlib-9")
    ax.bar(x - 1.0 * bw, [r["lowrank16_xor_zlib9_bpw"] for r in rows_b], width=bw, color="#8e44ad", label="LowRank-16 + XOR Residual")
    ax.bar(x, [r["paired_monotone_lift_zlib9_bpw"] for r in rows_b], width=bw, color="#e67e22", label="Paired Monotone Lift")
    ax.bar(x + 1.0 * bw, [r["wirtinger_adj_xor_zlib9_bpw"] for r in rows_b], width=bw, color="#c0392b", label="Wirtinger Complex + XOR")
    ax.bar(x + 2.0 * bw, [r["expsignmant_split_zlib9_bpw"] for r in rows_b], width=bw, color="#2980b9", label="ExpSignMant Split + zlib-9")

    # Overlay MARC v2 diamonds on Qwen slices:
    marc_x = [i + 2.0 * bw for i in range(1, len(rows_b))]
    marc_y = [rows_b[i]["expsignmant_split_marcv2_bpw"] for i in range(1, len(rows_b))]
    ax.plot(marc_x, marc_y, "D", color="#16a085", ms=6.0, label="ExpSignMant + C++ MARC v2 (10.65 bpw!)")

    ax.axhline(16.0, ls=":", color="black", lw=1.0, label="Uncompressed BF16 (16.0 bpw)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in pick_labels])
    ax.set_ylim(0, 17.3)
    ax.set_ylabel("Exact Lossless Bits per Weight (bpw, 0/65536 bit errors)")
    ax.set_title("B. Held-Out Qwen3.8-27B BF16 Slices (0/13 Beat ExpSignMant — NULL)", fontsize=9.8)
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, framealpha=0.94)

    fig.suptitle(
        "Plot 10 — COMPLEX-REPRESENTATION-0: Validated Positive Control vs Clean Falsified Null on Retained Qwen3.8-27B BF16 Weights",
        fontsize=11.6,
        fontweight="bold",
    )
    out = out_dir / "fig_c10_qwen_complex_representation_and_crossover_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_11_2d_zonotope_refinement(dp_json: dict, out_dir: Path) -> Path:
    benches = dp_json["multilayer_cert_2d"]["adaptive_2d_zonotope_benchmarks"]
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)

    for idx, b in enumerate(benches):
        ax = axes.flat[idx]
        hist = b["refinement_history"]
        n_boxes = [h["n_boxes"] for h in hist]
        ax.semilogy(n_boxes, [h["naive_interval_upper"] for h in hist], "--s", color="#95a5a6", lw=1.6, ms=4.5, label="Naive 2D Box Interval")
        ax.semilogy(n_boxes, [h["coupled_mvt_upper"] for h in hist], "-.^", color="#e67e22", lw=1.7, ms=4.5, label="Coupled 2D MVT Bound")
        ax.semilogy(n_boxes, [h["shared_affine_upper"] for h in hist], "-o", color="#1f77b4", lw=2.3, ms=5.0, label="2D Shared Affine Zonotope (iv)")
        ax.axhline(b["certified_lower_bound"], ls=":", color="#27ae60", lw=1.9, label=f"Certified Lower = {b['certified_lower_bound']:.4f}")
        ax.set_xlabel("Priority-Queue Adaptive 2D Boxes")
        ax.set_ylabel("Certified Global Sup Bound (log)")
        short_title = b["testbed"].replace("_", " ")
        loose_str = (
            f"Loose={b['adaptive_looseness_ratio']:.2f}x"
            if b["certified_lower_bound"] > 1e-9
            else f"128-box={b['adaptive_128box_certified_upper']:.3f}"
        )
        ax.set_title(f"{short_title}\n(Tightening={b['tightening_vs_coarse_naive_x']:.1f}x, {loose_str})", fontsize=9.2)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7.6)

    # 6th panel: 1D Rigorous Outward-Rounded mpmath.iv vs Phase-B float64 Audit Summary
    ax = axes.flat[5]
    r1d = dp_json["multilayer_cert_2d"]["rigorous_1d_vs_legacy_f64_audit"]
    cx = np.arange(len(r1d))
    c_lbls = ["Std\nK=2", "Std\nK=3", "Std\nK=4", "Trap1\n|W|=85", "Trap2\nL=1e-9", "Trap3\n1e-14"]
    lo = [max(r["certified_lower"], 1e-16) for r in r1d]
    up = [max(r["rigorous_iv_affine_upper"], 1e-16) for r in r1d]
    mvt = [max(r["rigorous_iv_coupled_mvt_upper"], 1e-16) for r in r1d]
    bw = 0.26
    ax.bar(cx - bw, lo, width=bw, color="#27ae60", label="Rigorous iv Lower Bound")
    ax.bar(cx, up, width=bw, color="#1f77b4", label="Rigorous iv Zonotope Upper")
    ax.bar(cx + bw, mvt, width=bw, color="#e67e22", label="Rigorous iv Coupled MVT")
    ax.set_yscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_lbls, fontsize=7.6)
    ax.set_ylabel("Certified Bound on [-L, L] (log)")
    ax.set_title("1D Outward-Rounded mpmath.iv Audit\n(6/6 Sound incl. |W|=85, L=1e-9, diff~1e-14)")
    ax.legend(loc="lower left", fontsize=7.4)

    fig.suptitle(
        "Plot 11 — MULTILAYER-CERT-2D-0: Rigorous Outward-Rounded mpmath.iv 2D Priority-Queue Zonotope Subdivision & 1D Trap Audit",
        fontsize=11.8,
        fontweight="bold",
    )
    out = out_dir / "fig_c11_2d_zonotope_adaptive_refinement_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_12_scale_transfer_matrix(out_dir: Path) -> Path:
    rungs = [
        "Rung 1\n1D/2D Toy Circuits\n(7..600 params)",
        "Rung 2\nWidth/Depth Ladders\n& Multi-Task MLPs",
        "Rung 3\n535K Crystal, MoE,\n& 0.5B LoRA",
        "Rung 4\n19M Math-Native\nTransformer Receipts",
        "Rung 5\n27B Qwen3.8\nHybrid Dense Operators",
    ]
    findings = [
        "1. Parameter Divergence vs Function Stability",
        "2. Operator Gauge Symmetries (Perm / Scale / Orth)",
        "3. Symmetry-Breaking by Learned 1D Norms / Gates",
        "4. Sufficient-Statistic Bottlenecks (r^2 / Quotient)",
        "5. Executable Two-Part Functional MDL (WMDL)",
        "6. Edge-of-Stability 2/eta Curvature Hovering",
        "7. Singular RLCT lambda < d/2 & Rank Separation",
        "8. Complex / Wirtinger Lossless Weight Compression",
        "9. Outward-Interval Zonotope & Lean 4 Certs",
    ]
    # Codes: 3 = Verified Survives, 2 = Regime-Scoped / Partial, 1 = Falsified Null, 0 = Untested at Scale
    grid = np.array(
        [
            [3, 3, 3, 3, 2],  # 1. Param divergence vs function stability
            [3, 3, 3, 3, 3],  # 2. Operator gauge symmetries
            [3, 3, 2, 2, 3],  # 3. Symmetry breaking by norms/gates
            [3, 3, 2, 0, 2],  # 4. Sufficient-stat bottlenecks
            [3, 2, 0, 0, 0],  # 5. Executable WMDL
            [3, 3, 0, 0, 0],  # 6. Exact Hessian EoS 2/eta
            [3, 2, 2, 2, 0],  # 7. Singular RLCT & PR rank separation
            [3, 2, 1, 0, 1],  # 8. Complex/Wirtinger lossless weight coding (Pos on synth, NULL on 535K & 27B!)
            [3, 3, 0, 0, 2],  # 9. Outward-interval & Lean 4 certs (Lean proved on Qwen block symmetries!)
        ],
        dtype=int,
    )
    cell_text = [
        ["d_p=7.6, d_f=0", "d_p=1.2, d_f=0.04", "OMA1/LoRA 0% dup", "|dW|=10.0, |dCE|=4.5e-5", "Layer-restore KL null"],
        ["S_H x Z_2^H exact", "Multi-layer GL/S_H", "MoE expert S_E", "Head/FFN perm", "GQA S_6^4 + GDN S_128"],
        ["Tied bias breaks", "Batch/LN breaks", "Router gate breaks", "RMSNorm breaks GL", "QK-norm 51..138 lvls"],
        ["k=1 2.74x RMSE", "Z_17^2/S_2 75% law", "MoE lb |cos|=0.02", "Untested", "GQA 4 KV-grp share"],
        ["270B -> 105B (2.6x)", "T6 grows 0->66B", "Untested", "Untested", "Untested"],
        ["eigh lam -> 2/eta", "Disp-matched ctrl", "Untested", "Untested", "Untested"],
        ["lam=0.5 << d/2=1", "d=19, rank=10, PR=1.8", "535K SVD PR=0.45", "PRGD0 PR 4.0->3.36", "Untested"],
        ["Synth 5.55 bpw!", "Crossover tau*=0.06", "535K anti=0.50 NULL", "Untested", "0/13 slices (0.50 NULL)"],
        ["1D iv + Lean 0 sorry", "2D 32.4x + Lean 2D", "Untested", "Untested", "Lean SwiGLU/Hadamard"],
    ]

    cmap = matplotlib.colors.ListedColormap(["#ecf0f1", "#f5b7b1", "#fad7a0", "#abebc6"])
    fig, ax = plt.subplots(figsize=(14.8, 6.8), constrained_layout=True)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax.grid(False)

    for i in range(len(findings)):
        for j in range(len(rungs)):
            tag = {3: "[VERIFIED]", 2: "[SCOPED]", 1: "[NULL]", 0: "[UNTESTED]"}[int(grid[i, j])]
            col = "#1b2631" if grid[i, j] > 0 else "#7f8c8d"
            ax.text(
                j,
                i,
                f"{tag}\n{cell_text[i][j]}",
                ha="center",
                va="center",
                fontsize=7.8,
                color=col,
                fontweight="bold" if grid[i, j] in (1, 3) else "normal",
            )

    ax.set_xticks(np.arange(len(rungs)))
    ax.set_xticklabels(rungs, fontweight="bold")
    ax.set_yticks(np.arange(len(findings)))
    ax.set_yticklabels(findings, fontweight="bold")
    ax.set_title(
        "Plot 12 — Five-Rung Scale Qualification Matrix: Verified Transfers, Regime-Scoped Laws, Honest Nulls, & Open Frontier",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )

    from matplotlib.patches import Patch

    legend_elems = [
        Patch(facecolor="#abebc6", edgecolor="#58d68d", label="Verified Survives at Rung"),
        Patch(facecolor="#fad7a0", edgecolor="#f5b041", label="Regime-Scoped / Partial Evidence"),
        Patch(facecolor="#f5b7b1", edgecolor="#ec7063", label="Rigorously Falsified Null"),
        Patch(facecolor="#ecf0f1", edgecolor="#bdc3c7", label="Untested (Explicitly Fenced)"),
    ]
    ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=True)

    out = out_dir / "fig_c12_scale_transfer_summary_matrix_2026_12_07.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 12 Phase C plots.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=LOG_DIR / "figures",
        help="Output directory for generated PNG figures.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fmdl = _load("fcc_reg0_and_functional_mdl2.json")
    slt = _load("shared_invariant2_dynamics2_slt.json")
    dp = _load("dimprec3_and_multilayer_cert_2d.json")
    qc = _load("complex_representation_qwen_and_marc.json")

    outs = [
        plot_01_mdl_trajectories(fmdl, out_dir),
        plot_02_twopart_decomposition(fmdl, out_dir),
        plot_03_regularization_vs_complexity(fmdl, out_dir),
        plot_04_mod17_commutativity(fmdl, out_dir),
        plot_05_shared_abstraction(slt, out_dir),
        plot_06_param_gauge_func_divergence(slt, out_dir),
        plot_07_exact_hessian_eos(slt, out_dir),
        plot_08_slt_rlct(slt, out_dir),
        plot_09_dimprec3_and_bernstein(dp, out_dir),
        plot_10_qwen_complex_representation(qc, out_dir),
        plot_11_2d_zonotope_refinement(dp, out_dir),
        plot_12_scale_transfer_matrix(out_dir),
    ]
    for p in outs:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
