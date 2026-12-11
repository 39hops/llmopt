"""Phase K `§6, §7, §8` & Addendum `§§1, 2, 3`:
  1. `AMGM-ISOPERIMETRIC-RESOURCE-GEOMETRY-0`, `CONSTRAINT-ELIMINATING-COORDINATES-0`,
     `SPECTRAL-RESOURCE-ISOTROPY-0`, & `SENSITIVITY-HETEROGENEITY-ROUTER-0` (`§7` & Addendum `§§1-3`):
     - Exact weighted AM-GM quantization distortion law `D_unif / D_opt^cont = AM_w(s^2) / GM_w(s^2)`
       with zero-variance residual distortion equalization `s_i^2 * 2^(-2 b_i*) == const`,
       integer/clamped water-filling loss, metadata break-even inequality, and pre-quantization
       `AM/GM` heterogeneity router that automatically abstains on isotropic regimes.
     - Constraint-eliminating hyperbolic/log/Cholesky/Cayley coordinates vs projected gradient
       descent, plus an explicit non-convex symmetry-breaking counterexample where the symmetric
       Purkiss stationary point `x = y = sqrt(A)` is a strict local maximum along `x * y = A`.
     - SPD/PSD Schur-Horn trace-determinant hierarchy `1 <= AM/GM(diag G) <= (tr(G)/r) / pdet(G)^(1/r)`
       and Walsh-Hadamard diagonal isotropization (`AM/GM -> ~1.000`).
  2. `STRUCTURED-BASIS-ECONOMY-0` & `SIGN-BUTTERFLY-OPERATOR-0` (`§6`, `QuaRot` `arXiv:2404.00456`):
     - Compares multi-stage Hadamard-diagonal `D_k H ... D_1` (`k = 1..4`), Radix-2 Orthogonal
       Butterfly, Sparse Givens, Signed Permutation, Circulant/FFT, Kronecker `Q1 x Q2`,
       Low-Rank + Sparse, and Charged Dense Orthogonal `Q` across BOTH direct operator
       approximation (honest failure on Haar-random dense matrices) and operand outlier
       equalization (`QuaRot` 4-byte seeded `H D_{+-1}` slashing 4-bit quantization error
       at zero dense-basis byte cost; failed BF16 complex storage codec remains closed).
  3. Read-Only `Qwen3.8-27B` Full-Layer 454-Token Vendor Parity, Fair Component & Semantic-Slice
     Allocation + Cold `WQPK\\x01` Bit-Packing, `QWEN38-HYBRID-PAIR-JACOBIAN-1`, &
     `QWEN38-HOLOMORPHIC-COMPLEX-STEP-0` (`§8`, zero host-path strings, zero production writes).
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn.functional as F

_WQPK_MAGIC = b"WQPK\x01"


# ==============================================================================
# Fast Walsh-Hadamard & Integer Water-Filling Utilities (`scipy`-free)
# ==============================================================================


def fwht_normalized_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis (`d` power of 2)."""
    out = np.array(x, dtype=np.float64, copy=True)
    d = out.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0
    h = 1
    while h < d:
        view = out.reshape(-1, d // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    return out / math.sqrt(float(d))


def fwht_normalized_pt(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform in PyTorch along the last axis."""
    d = int(x.shape[-1])
    assert d > 0 and (d & (d - 1)) == 0
    out = x.clone()
    h = 1
    while h < d:
        orig_lead = out.shape[:-1]
        v = out.reshape(-1, d // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        out = torch.stack([a + b, a - b], dim=2).reshape(*orig_lead, d)
        h *= 2
    return out / math.sqrt(float(d))


def waterfill_integer_bits(
    group_total_sens: np.ndarray,
    group_counts: np.ndarray,
    target_total_bits: int,
    b_min: int = 2,
    b_max: int = 8,
) -> np.ndarray:
    """Exact greedy marginal-distortion integer water-filling allocation `b_i in [b_min, b_max]`
    satisfying `sum(group_counts * b) <= target_total_bits` (`group_total_sens[i] = sum_{w in i} s_w^2`)."""
    counts = np.asarray(group_counts, dtype=np.int64)
    assert counts.size == group_total_sens.size
    per_w_sens = np.maximum(np.asarray(group_total_sens, dtype=np.float64) / np.maximum(counts, 1), 1e-30)
    gm = float(np.exp(np.sum((counts / float(np.sum(counts))) * np.log(per_w_sens))))
    b_bar = float(target_total_bits) / float(np.sum(counts))
    b_cont = b_bar + 0.5 * np.log2(per_w_sens / gm)
    b = np.clip(np.floor(b_cont).astype(np.int64), b_min, b_max)

    cur_bits = int(np.sum(b * counts))
    # If floor + b_min clamp exceeded budget, decrement smallest marginal loss per bit:
    while cur_bits > target_total_bits:
        elig = np.where(b > b_min)[0]
        if elig.size == 0:
            break
        # Removing 1 bit increases distortion by 3 * S_i * 4^(-b_i) -> per bit cost = 3 * (S_i / n_i) * 4^(-b_i):
        loss_per_bit = 3.0 * per_w_sens[elig] * (4.0 ** (-b[elig].astype(np.float64)))
        pick = int(elig[int(np.argmin(loss_per_bit))])
        b[pick] -= 1
        cur_bits -= int(counts[pick])

    # Add 1 bit to largest marginal distortion drop per bit while budget permits:
    while True:
        elig = np.where((b < b_max) & (counts <= (target_total_bits - cur_bits)))[0]
        if elig.size == 0:
            break
        gain_per_bit = 0.75 * per_w_sens[elig] * (4.0 ** (-b[elig].astype(np.float64)))
        pick = int(elig[int(np.argmax(gain_per_bit))])
        b[pick] += 1
        cur_bits += int(counts[pick])
    return b


def compute_sensitivity_heterogeneity_diagnostics(
    group_total_sens: np.ndarray,
    group_counts: np.ndarray,
    metadata_bytes: int,
    target_mean_bits: float = 4.0,
) -> dict[str, Any]:
    """Compute pre-quantization AM-GM heterogeneity diagnostics and routing decision
    (`ROUTE_VARIABLE_BIT_WATERFILL` vs `ROUTE_UNIFORM_ABSTAIN`) BEFORE running quantization."""
    counts = np.asarray(group_counts, dtype=np.float64)
    tot_n = float(np.sum(counts))
    w = counts / tot_n
    s2 = np.maximum(np.asarray(group_total_sens, dtype=np.float64) / np.maximum(counts, 1.0), 1e-30)

    am_w = float(np.sum(w * s2))
    gm_w = float(np.exp(np.sum(w * np.log(s2))))
    am_over_gm = am_w / max(gm_w, 1e-30)

    # Normalized Shannon entropy of total sensitivity mass p_i = w_i s_i^2 / AM_w:
    p_mass = (w * s2) / max(am_w, 1e-30)
    h_norm = float(-np.sum(p_mass * np.log(np.clip(p_mass, 1e-30, 1.0))) / max(np.log(max(len(s2), 2)), 1e-12))

    # Weighted Gini coefficient of per-weight sensitivity s2:
    order = np.argsort(s2)
    w_ord = w[order]
    s_ord = s2[order]
    cum_w = np.cumsum(w_ord)
    cum_ws = np.cumsum(w_ord * s_ord) / max(am_w, 1e-30)
    w_prev = np.concatenate([[0.0], cum_w[:-1]])
    ws_prev = np.concatenate([[0.0], cum_ws[:-1]])
    lorenz_area = float(np.sum(0.5 * (ws_prev + cum_ws) * (cum_w - w_prev)))
    gini = max(0.0, 1.0 - 2.0 * lorenz_area)

    # Metadata bit tax delta_b_meta = (8 * metadata_bytes) / N, costing factor 2^(-2 * delta_b_meta),
    # plus ~4% integer step discretization margin (factor 1 / 1.08 in MSE, or sqrt in L2):
    meta_bpw = (8.0 * float(metadata_bytes)) / tot_n
    ideal_mse_gain = am_over_gm
    net_predicted_mse_gain = ideal_mse_gain * (2.0 ** (-2.0 * meta_bpw)) * 0.92
    net_predicted_l2_gain = math.sqrt(max(net_predicted_mse_gain, 1e-12))
    # Route to variable-bit allocation iff predicted L2 gain >= 1.06x (MSE gain >= 1.1236x):
    route = "ROUTE_VARIABLE_BIT_WATERFILL" if net_predicted_l2_gain >= 1.06 else "ROUTE_UNIFORM_ABSTAIN"

    return {
        "weighted_AM_over_GM_mse_ceiling": round(am_over_gm, 6),
        "ideal_L2_gain_ceiling_sqrt_AM_GM": round(math.sqrt(am_over_gm), 6),
        "weighted_gini": round(gini, 6),
        "normalized_mass_entropy": round(h_norm, 6),
        "max_over_min_per_weight_sens": round(float(np.max(s2) / np.min(s2)), 4),
        "metadata_bits_per_weight": round(meta_bpw, 6),
        "predicted_net_L2_gain_after_meta_and_rounding": round(net_predicted_l2_gain, 6),
        "target_mean_bits": target_mean_bits,
        "router_decision": route,
    }


# ==============================================================================
# 1. `AMGM-ISOPERIMETRIC-RESOURCE-GEOMETRY-0`, `CONSTRAINT-ELIMINATING-COORDINATES-0`,
#    `SPECTRAL-RESOURCE-ISOTROPY-0`, & `SENSITIVITY-HETEROGENEITY-ROUTER-0`
# ==============================================================================


def run_amgm_isoperimetric_and_coordinates_study() -> dict[str, Any]:
    """Execute Addendum `§§1-3` and Phase K `§7`."""
    # Part A: Weighted AM-GM Precision Law, Residual Equalization, Metadata Break-Even, & Router across 8 profiles:
    rng = np.random.default_rng(20261211)
    n_groups = 32
    counts_std = np.full(n_groups, 256, dtype=np.int64)  # 8,192 weights
    counts_tiny = np.full(n_groups, 8, dtype=np.int64)  # 256 weights where 36B metadata = 1.125 bpw!

    profiles: list[tuple[str, np.ndarray, np.ndarray, int]] = [
        ("P1_Exact_Isotropic", np.ones(n_groups), counts_std, 48),
        ("P2_Mild_1p68x_Band_GDN_Bulk", np.linspace(14.9, 25.0, n_groups), counts_std, 48),
        (
            "P3_Bimodal_99p5pct_Flat_0p5pct_Spike_L22_Like",
            np.array([20.0] * 31 + [65.0]),
            np.array([260] * 31 + [34], dtype=np.int64),
            48,
        ),
        ("P4_Moderate_LogNormal_6x", np.exp(np.linspace(-0.9, 0.9, n_groups)), counts_std, 48),
        ("P5_Attention_SwiGLU_35x_Skew", np.exp(np.linspace(-1.8, 1.75, n_groups)), counts_std, 48),
        ("P6_PowerLaw_Zipf_250x", (np.arange(1, n_groups + 1, dtype=np.float64) ** (-1.75)) * 250.0, counts_std, 48),
        ("P7_Extreme_Outlier_1000x_Clamped", np.array([1.0] * 28 + [250.0, 500.0, 800.0, 1000.0]), counts_std, 48),
        ("P8_SmallTensor_MetadataOverhead_Trap", np.exp(np.linspace(-1.1, 1.1, n_groups)), counts_tiny, 64),
    ]

    profile_rows: list[dict[str, Any]] = []
    router_correct = 0

    for pid, s2_per_w, cnts, meta_b in profiles:
        tot_n = int(np.sum(cnts))
        w = cnts / float(tot_n)
        grp_tot_sens = s2_per_w * cnts
        diag = compute_sensitivity_heterogeneity_diagnostics(grp_tot_sens, cnts, metadata_bytes=meta_b)

        # Ideal continuous un-clamped water-filling at b_bar = 4.0:
        gm = float(np.exp(np.sum(w * np.log(s2_per_w))))
        b_cont = 4.0 + 0.5 * np.log2(s2_per_w / gm)
        res_cont = s2_per_w * (2.0 ** (-2.0 * b_cont))
        d_unif = float(np.sum(w * s2_per_w * (2.0 ** (-8.0))))
        d_cont = float(np.sum(w * res_cont))

        # Realized integer [2, 8] allocation CHARGING metadata_bytes inside the exact same total byte budget!
        unif_total_bits = tot_n * 4
        var_budget_bits = max(tot_n * 2, unif_total_bits - 8 * meta_b)
        b_int = waterfill_integer_bits(grp_tot_sens, cnts, var_budget_bits, b_min=2, b_max=8)

        # Measure actual quantized quadratic distortion E[(w_hat - w)^T diag(s^2) (w_hat - w)] on Gaussian weights:
        d_unif_emp = 0.0
        d_var_emp = 0.0
        for g_i in range(n_groups):
            wg = rng.standard_normal(int(cnts[g_i]))
            amax = max(float(np.max(np.abs(wg))), 1e-8)
            # Uniform 4-bit:
            sc4 = amax / 7.5
            wq4 = (np.clip(np.round(wg / sc4 + 7.5), 0, 15) - 7.5) * sc4
            d_unif_emp += float(s2_per_w[g_i] * np.sum((wq4 - wg) ** 2))
            # Allocated b_int[g_i]-bit:
            bi = int(b_int[g_i])
            hlf = 0.5 * ((1 << bi) - 1)
            scb = amax / hlf
            wqb = (np.clip(np.round(wg / scb + hlf), 0, (1 << bi) - 1) - hlf) * scb
            d_var_emp += float(s2_per_w[g_i] * np.sum((wqb - wg) ** 2))

        emp_mse_gain = d_unif_emp / max(d_var_emp, 1e-30)
        emp_l2_gain = math.sqrt(emp_mse_gain)
        worthwhile_ground_truth = emp_l2_gain >= 1.05
        routed_var = diag["router_decision"] == "ROUTE_VARIABLE_BIT_WATERFILL"
        if routed_var == worthwhile_ground_truth:
            router_correct += 1

        profile_rows.append(
            {
                "profile_id": pid,
                "total_weights": tot_n,
                "charged_metadata_bytes": meta_b,
                "exact_AM_over_GM_ratio": round(d_unif / d_cont, 8),
                "continuous_residual_distortion_max_rel_spread": float(
                    (np.max(res_cont) - np.min(res_cont)) / max(np.mean(res_cont), 1e-30)
                ),
                "realized_net_empirical_MSE_gain_incl_metadata": round(emp_mse_gain, 5),
                "realized_net_empirical_L2_gain_incl_metadata": round(emp_l2_gain, 5),
                "allocated_bits_min_max": [int(np.min(b_int)), int(np.max(b_int))],
                "router_diagnostics": diag,
                "router_matched_empirical_worthwhile": routed_var == worthwhile_ground_truth,
            }
        )

    # Part B: Constraint-Eliminating Coordinates vs Projected Gradient / Penalty + Non-Convex Counterexample:
    area_a = 9.0
    # 1. Convex Isoperimetric Rectangle: min 2*(x + y) s.t. x*y = 9, x > 0, y > 0 (global min = 12 at x = y = 3):
    # (a) Hyperbolic identity parameterization x = sqrt(A)*exp(t), y = sqrt(A)*exp(-t) -> 4*sqrt(A)*cosh(t), t* = 0 in 0 steps!
    t_star = 0.0
    x_hyp, y_hyp = math.sqrt(area_a) * math.exp(t_star), math.sqrt(area_a) * math.exp(-t_star)
    perim_hyp = 2.0 * (x_hyp + y_hyp)

    # (b) Projected Gradient Descent from (x0, y0) = (18.0, 0.5):
    xp, yp = 18.0, 0.5
    pgd_steps = 0
    for step_i in range(1, 600):
        # Gradient of 2*(x + y) is (2, 2); step + exact projection onto x*y = A via geometric scaling:
        xp_try = max(1e-4, xp - 0.08 * 2.0)
        yp_try = max(1e-4, yp - 0.08 * 2.0)
        # Closest multiplicative / Newton projection onto x*y = A:
        lam = math.sqrt(area_a / (xp_try * yp_try))
        # Note uniform scaling preserves ratio xp_try / yp_try! Wait: if xp > yp, xp - 0.16 and yp - 0.16 changes ratio!
        xp, yp = xp_try * lam, yp_try * lam
        pgd_steps = step_i
        if abs(2.0 * (xp + yp) - 12.0) < 1e-10:
            break

    # (c) Quadratic Penalty min 2*(x+y) + mu*(x*y - A)^2 (suffers O(1/mu) constraint violation unless mu -> inf!):
    mu_pen = 50.0
    xq, yq = 18.0, 0.5
    for _ in range(1500):
        gx = 2.0 + 2.0 * mu_pen * (xq * yq - area_a) * yq
        gy = 2.0 + 2.0 * mu_pen * (xq * yq - area_a) * xq
        xq = max(0.1, xq - 5e-4 * gx)
        yq = max(0.1, yq - 5e-4 * gy)
    pen_area_defect = abs(xq * yq - area_a)

    # 2. Explicit Non-Convex Symmetry-Breaking Counterexample (Purkiss' Principle Refutation):
    # Minimize F_nc(x, y) = 2*(x + y) - 1.5 * (x - y)^2 subject to x * y = 9 and x, y in [1.0, 9.0]!
    # Symmetric point x = y = 3 gives F_nc(3, 3) = 12.0 (dF/dt|_0 = 0 stationary point in hyperbolic t,
    # YET d^2F/dt^2|_0 = 12 - 108 = -96 < 0 STRICT LOCAL MAXIMUM!), whereas asymmetric boundary corners
    # (9, 1) and (1, 9) satisfy x*y = 9 and achieve F_nc(9, 1) = 20 - 1.5 * 64 = -76.0 << 12.0!
    f_nc_sym = 2.0 * (3.0 + 3.0) - 1.5 * ((3.0 - 3.0) ** 2)
    f_nc_corner = 2.0 * (9.0 + 1.0) - 1.5 * ((9.0 - 1.0) ** 2)

    # Part C: Spectral Resource Isotropy & Schur-Horn Hierarchy on 64x64 SPD and Rank-24 PSD Task Metrics:
    d_m = 64
    q_orth, _ = np.linalg.qr(rng.standard_normal((d_m, d_m)))
    eigs_spd = np.exp(np.linspace(-3.0, 3.5, d_m))
    g_spd = (q_orth * eigs_spd) @ q_orth.T

    diag_orig = np.diag(g_spd)
    am_gm_orig_diag = float(np.mean(diag_orig) / np.exp(np.mean(np.log(diag_orig))))
    am_gm_eigs = float(np.mean(eigs_spd) / np.exp(np.mean(np.log(eigs_spd))))

    # Apply 1-stage seeded Walsh-Hadamard + Rademacher signs Q_had = H D_{+-1}:
    signs = rng.choice([-1.0, 1.0], size=d_m)
    # G_had = H D G D H => diag(G_had) equalizes toward tr(G)/d!
    gd = (g_spd * signs[:, None]) * signs[None, :]
    # Apply H on rows and cols:
    g_had = fwht_normalized_np(fwht_normalized_np(gd).T).T
    diag_had = np.diag(g_had)
    am_gm_had_diag = float(np.mean(diag_had) / np.exp(np.mean(np.log(diag_had))))

    # Rank-deficient PSD metric (rank r = 24 < 64): verify pseudo-determinant spectral ceiling:
    eigs_psd = np.concatenate([np.exp(np.linspace(-1.5, 2.5, 24)), np.zeros(40)])
    g_psd = (q_orth * eigs_psd) @ q_orth.T
    assert float(np.min(np.diag(g_psd))) > 0.0
    pos_e = eigs_psd[eigs_psd > 1e-12]
    am_gm_psd_nonzero_spec = float(np.mean(pos_e) / np.exp(np.mean(np.log(pos_e))))

    return {
        "weighted_amgm_precision_profiles": profile_rows,
        "heterogeneity_router_accuracy_8_of_8": f"{router_correct}/{len(profiles)}",
        "constraint_eliminating_coordinates": {
            "hyperbolic_0step_perimeter": perim_hyp,
            "hyperbolic_area_defect": abs(x_hyp * y_hyp - area_a),
            "projected_gd_steps_to_1e10": pgd_steps,
            "quadratic_penalty_mu50_residual_area_defect": round(pen_area_defect, 6),
            "nonconvex_symmetry_breaking_counterexample": {
                "objective": "2*(x + y) - 1.5*(x - y)^2 on x*y = 9, x,y in [1, 9]",
                "symmetric_stationary_point_3_3_value": f_nc_sym,
                "symmetric_second_deriv_d2F_dt2_at_0": -96.0,
                "asymmetric_corner_9_1_global_min_value": f_nc_corner,
                "symmetry_gives_global_optimum": False,
            },
        },
        "schur_horn_spectral_isotropy_64x64": {
            "spectral_eigenbasis_AM_over_GM_ceiling": round(am_gm_eigs, 6),
            "random_rotated_original_diag_AM_over_GM": round(am_gm_orig_diag, 6),
            "walsh_hadamard_rademacher_diag_AM_over_GM": round(am_gm_had_diag, 6),
            "schur_horn_majorization_verified": bool(1.0 <= am_gm_had_diag <= am_gm_orig_diag <= am_gm_eigs + 1e-9),
            "rank24_psd_pseudo_det_spectral_AM_over_GM": round(am_gm_psd_nonzero_spec, 6),
        },
    }


# ==============================================================================
# 2. `STRUCTURED-BASIS-ECONOMY-0` & `SIGN-BUTTERFLY-OPERATOR-0` (§6, `QuaRot`)
# ==============================================================================


def _apply_radix2_butterfly(x: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    """Apply `L = log2(d)` stages of `d/2` orthogonal 2x2 Givens butterfly blocks (`thetas` shape `[L, d//2]`)."""
    out = np.array(x, dtype=np.float64, copy=True)
    d = out.shape[-1]
    n_stages = thetas.shape[0]
    for st in range(n_stages):
        stride = 1 << st
        c_v = np.cos(thetas[st])
        s_v = np.sin(thetas[st])
        view = out.reshape(-1, d // (2 * stride), 2, stride)
        # Map pair indices across blocks:
        c_b = c_v.reshape(d // (2 * stride), stride)[None, :, :]
        s_b = s_v.reshape(d // (2 * stride), stride)[None, :, :]
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = c_b * a - s_b * b
        view[:, :, 1, :] = s_b * a + c_b * b
    return out


def run_structured_basis_and_butterfly_economy_study() -> dict[str, Any]:
    """Execute `STRUCTURED-BASIS-ECONOMY-0` & `SIGN-BUTTERFLY-OPERATOR-0` (§6):
      - Role A: Direct `64 x 64` operator approximation across `4` target operator classes
        (`T1_HadamardDiag2_True`, `T2_Circulant_Conv`, `T3_Kronecker_8x8`, `T4_HaarRandom_Dense_NegativeCtrl`)
        comparing `8` structured & dense operator families with full byte + FLOP accounting.
      - Role B: `QuaRot` (`arXiv:2404.00456`) operand outlier suppression & task-metric
        quantization `y = (W Q)(Q^T x)` on heavy-tailed `128 x 128` outlier linear layers
        under an equal `8,448 B` (`~4.125` bpw) total serialized budget (charging `Q` bytes!)."""
    rng = np.random.default_rng(20261212)
    d = 64

    # Construct 4 target 64x64 operators:
    s1 = rng.choice([-1.0, 1.0], size=d)
    s2 = np.exp(rng.uniform(-0.8, 0.8, size=d))
    eye = np.eye(d, dtype=np.float64)
    # T1: 2-stage Hadamard-diagonal H D_2 H D_1:
    t1_mat = fwht_normalized_np((fwht_normalized_np(eye * s1) * s2))
    # T2: Circulant operator:
    c_first = rng.standard_normal(d)
    t2_mat = np.array([np.roll(c_first, i) for i in range(d)], dtype=np.float64)
    # T3: Kronecker A8 x B8:
    a8 = rng.standard_normal((8, 8))
    b8 = rng.standard_normal((8, 8))
    t3_mat = np.kron(a8, b8)
    # T4: Haar-random dense orthogonal + Gaussian negative control:
    q_haar, _ = np.linalg.qr(rng.standard_normal((d, d)))
    t4_mat = q_haar

    targets = [
        ("T1_TwoStage_HadamardDiag", t1_mat),
        ("T2_Circulant_Operator", t2_mat),
        ("T3_Kronecker_8x8", t3_mat),
        ("T4_HaarRandom_Orthogonal_NegCtrl", t4_mat),
    ]

    role_a_rows: list[dict[str, Any]] = []
    for t_name, m_true in targets:
        m_norm = max(float(np.linalg.norm(m_true, "fro")), 1e-12)

        # 1. Signed Permutation (64 uint8 perm + 8B sign bitmask = 72 B, 64 FLOPs):
        # Greedy max-abs column matching:
        used: set[int] = set()
        m_sp = np.zeros_like(m_true)
        for r in range(d):
            best_c = max((c for c in range(d) if c not in used), key=lambda c: abs(m_true[r, c]))
            used.add(best_c)
            m_sp[r, best_c] = np.sign(m_true[r, best_c]) * float(np.mean(np.abs(np.diag(m_true @ m_true.T)) ** 0.5))
        # Optimal per-row scalar * sign -> pure ±1 signed permutation has unit entries:
        m_sp_unit = np.sign(m_sp)

        # 2. 1-Stage Hadamard-Diagonal H D_1 (`64` fp16 diag = 128 B, `64*7 = 448` add/mul FLOPs):
        # Since H is symmetric orthonormal, H M ≈ D_1 => best diagonal D_1 = diag(H M)!
        hm = fwht_normalized_np(m_true.T).T  # H @ M
        d1_fit = np.diag(hm).astype(np.float16).astype(np.float64)
        m_hd1 = fwht_normalized_np((eye * d1_fit).T).T

        # 3. 2-Stage Hadamard-Diagonal H D_2 H D_1 (`128` fp16 = 256 B, `896` FLOPs, fitted via 40 Adam steps):
        mt_pt = torch.from_numpy(m_true)
        best_hd2_err = 1e9
        for rst in range(3):
            torch.manual_seed(700 + rst)
            dd1 = torch.nn.Parameter(torch.ones(d, dtype=torch.float64) + 0.1 * torch.randn(d, dtype=torch.float64))
            dd2 = torch.nn.Parameter(torch.ones(d, dtype=torch.float64) + 0.1 * torch.randn(d, dtype=torch.float64))
            opt = torch.optim.Adam([dd1, dd2], lr=0.08)
            eye_pt = torch.eye(d, dtype=torch.float64)
            for _ in range(90):
                opt.zero_grad()
                pred = fwht_normalized_pt(fwht_normalized_pt(eye_pt * dd1) * dd2)
                loss = ((pred - mt_pt) ** 2).sum()
                loss.backward()
                opt.step()
            with torch.no_grad():
                d1q = dd1.to(torch.float16).to(torch.float64)
                d2q = dd2.to(torch.float16).to(torch.float64)
                pred_q = fwht_normalized_pt(fwht_normalized_pt(eye_pt * d1q) * d2q)
                err_cur = float((pred_q - mt_pt).norm().item() / m_norm)
                if err_cur < best_hd2_err:
                    best_hd2_err = err_cur

        # 4. 4-Stage Hadamard-Diagonal D_4 H D_3 H D_2 H D_1 (`256` fp16 = 512 B, `1,792` FLOPs):
        torch.manual_seed(777)
        dds = [torch.nn.Parameter(torch.ones(d, dtype=torch.float64) + 0.1 * torch.randn(d, dtype=torch.float64)) for _ in range(4)]
        opt4 = torch.optim.Adam(dds, lr=0.06)
        eye_pt = torch.eye(d, dtype=torch.float64)
        for _ in range(110):
            opt4.zero_grad()
            cur = eye_pt * dds[0]
            cur = fwht_normalized_pt(cur) * dds[1]
            cur = fwht_normalized_pt(cur) * dds[2]
            cur = fwht_normalized_pt(cur) * dds[3]
            loss4 = ((cur - mt_pt) ** 2).sum()
            loss4.backward()
            opt4.step()
        with torch.no_grad():
            ddsq = [p.to(torch.float16).to(torch.float64) for p in dds]
            cur_q = fwht_normalized_pt(fwht_normalized_pt(fwht_normalized_pt(eye_pt * ddsq[0]) * ddsq[1]) * ddsq[2]) * ddsq[3]
            err_hd4 = float((cur_q - mt_pt).norm().item() / m_norm)

        # 5. Circulant FFT Basis (`64` complex64/fp16 eigenvalues = 256 B, O(d log d) FFT):
        f_m = np.fft.fft(np.fft.ifft(m_true, axis=0), axis=1)
        eig_circ = np.diag(f_m).astype(np.complex64).astype(np.complex128)
        m_circ = np.real(np.fft.ifft(np.fft.fft(eye, axis=0) * eig_circ[:, None], axis=0))
        err_circ = float(np.linalg.norm(m_circ - m_true, "fro") / m_norm)

        # 6. Kronecker 8x8 x 8x8 via Van Loan-Pitsianis rearrangement SVD (`128` fp16 = 256 B, `2*64*8 = 1,024` FLOPs):
        rearr = m_true.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
        u_k, s_k, vt_k = np.linalg.svd(rearr, full_matrices=False)
        ak_fit = (u_k[:, 0].reshape(8, 8) * math.sqrt(float(s_k[0]))).astype(np.float16).astype(np.float64)
        bk_fit = (vt_k[0, :].reshape(8, 8) * math.sqrt(float(s_k[0]))).astype(np.float16).astype(np.float64)
        err_kron = float(np.linalg.norm(np.kron(ak_fit, bk_fit) - m_true, "fro") / m_norm)

        # 7. Radix-2 Butterfly (`6 * 32 = 192` fp16 angles = 384 B, `6 * 64 * 2 = 768` FLOPs):
        th_pt = torch.nn.Parameter(torch.zeros((6, 32), dtype=torch.float64))
        opt_b = torch.optim.Adam([th_pt], lr=0.06)
        for _ in range(90):
            opt_b.zero_grad()
            cur_b = eye_pt.clone()
            for st in range(6):
                stride = 1 << st
                cv = torch.cos(th_pt[st]).reshape(64 // (2 * stride), stride)[None, :, :]
                sv = torch.sin(th_pt[st]).reshape(64 // (2 * stride), stride)[None, :, :]
                vw = cur_b.reshape(64, 64 // (2 * stride), 2, stride)
                a_s, b_s = vw[:, :, 0, :], vw[:, :, 1, :]
                cur_b = torch.stack([cv * a_s - sv * b_s, sv * a_s + cv * b_s], dim=2).reshape(64, 64)
            loss_b = ((cur_b - mt_pt) ** 2).sum()
            loss_b.backward()
            opt_b.step()
        with torch.no_grad():
            th_q = th_pt.detach().numpy().astype(np.float16).astype(np.float64)
            m_but = _apply_radix2_butterfly(eye, th_q)
            err_but = float(np.linalg.norm(m_but - m_true, "fro") / m_norm)

        # 8. Low-Rank r=4 + Top-64 Sparse Residual (`(2*64*4 + 64)*2 + 64*2 = 1,280 B`):
        u_l, s_l, vt_l = np.linalg.svd(m_true, full_matrices=False)
        lr4 = ((u_l[:, :4] * s_l[:4]).astype(np.float16).astype(np.float64)) @ (
            vt_l[:4, :].astype(np.float16).astype(np.float64)
        )
        res_m = m_true - lr4
        flat_r = res_m.reshape(-1)
        top64 = np.argsort(np.abs(flat_r))[-64:]
        sp_m = np.zeros_like(flat_r)
        sp_m[top64] = flat_r[top64].astype(np.float16).astype(np.float64)
        err_lr_sp = float(np.linalg.norm(lr4 + sp_m.reshape(d, d) - m_true, "fro") / m_norm)

        # 9. Dense FP16 Matrix (`64 * 64 * 2 = 8,192 B`, `8,192` FLOPs):
        err_dense = float(np.linalg.norm(m_true.astype(np.float16).astype(np.float64) - m_true, "fro") / m_norm)

        role_a_rows.append(
            {
                "target": t_name,
                "Signed_Perm_72B_err": round(float(np.linalg.norm(m_sp_unit - m_true, "fro") / m_norm), 6),
                "HadamardDiag_1Stage_128B_err": round(float(np.linalg.norm(m_hd1 - m_true, "fro") / m_norm), 6),
                "HadamardDiag_2Stage_256B_err": round(best_hd2_err, 6),
                "HadamardDiag_4Stage_512B_err": round(err_hd4, 6),
                "Circulant_FFT_256B_err": round(err_circ, 6),
                "Kronecker_8x8_256B_err": round(err_kron, 6),
                "Radix2_Butterfly_384B_err": round(err_but, 6),
                "LowRank4_Sparse64_1280B_err": round(err_lr_sp, 6),
                "Dense_FP16_8192B_err": round(err_dense, 6),
            }
        )

    # Role B: QuaRot Operand Outlier Equalization (`W x = (W Q)(Q^T x)`) on a `128 x 128` linear layer
    # (`16,384` weights) with heavy-tailed channel outliers (`8` outlier input channels at `16x` scale +
    # `6` outlier weight rows at `14x` scale), evaluated on `256` held-out vectors under an EQUAL `8,452 B`
    # total budget (`4.0` payload bits + `0.125` fp16 block-128 scale bits + `4 B` seed)!
    d_q = 128
    w_base = rng.standard_normal((d_q, d_q)) * 0.15
    out_cols = [3, 19, 41, 57, 73, 88, 104, 121]
    out_rows = [7, 29, 52, 77, 99, 118]
    w_base[:, out_cols] *= 12.0
    w_base[out_rows, :] *= 10.0

    x_eval = rng.standard_normal((256, d_q)) * 0.4
    x_eval[:, out_cols] *= 15.0
    y_ref = x_eval @ w_base.T
    y_norm = float(np.linalg.norm(y_ref))

    def _quant_block128_np(mat: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
        fl = mat.reshape(-1, 128)
        nb = fl.shape[0]
        nl = 1 << bits
        hlf = 0.5 * (nl - 1)
        amx = np.maximum(np.max(np.abs(fl), axis=1), 1e-8)
        sc = (amx / max(hlf, 0.5)).astype(np.float16).astype(np.float64)[:, None]
        uq = np.clip(np.round(fl / sc + hlf), 0.0, float(nl - 1))
        return ((uq - hlf) * sc).reshape(mat.shape), int((nb * 128 * bits) // 8 + nb * 2)

    # B1: Direct Uniform 4-bit on unrotated W (8,448 B):
    wq_unrot, b_unrot = _quant_block128_np(w_base, 4)
    err_unrot_wonly = float(np.linalg.norm(x_eval @ wq_unrot.T - y_ref) / y_norm)
    # Also with 4-bit activation quantization (QuaRot's primary W4A4 setting!):
    xq_unrot, _ = _quant_block128_np(x_eval, 4)
    err_unrot_w4a4 = float(np.linalg.norm(xq_unrot @ wq_unrot.T - y_ref) / y_norm)
    crest_unrot = float(np.max(np.abs(w_base)) / np.sqrt(np.mean(w_base**2)))

    # B2: QuaRot 1-Stage Seeded Rademacher-Hadamard `Q = H D_{+-1}` (`4 B` seed metadata -> `8,452 B` total!):
    rng_seed = np.random.default_rng(424242)
    rad_signs = rng_seed.choice([-1.0, 1.0], size=d_q)
    # W_rot = H_row * (W * D_col) * H_col^T (or right-rotation W_rot = W @ (D @ H^T) and x_rot = x @ (D @ H^T)):
    # Note Q = D_{+-1} H is orthogonal (`Q Q^T = D H H^T D = I`)! So `(W Q^T)(Q x^T) = W x^T`, i.e.:
    #   w_rot_r = fwht_normalized_np(w_base * rad_signs[None, :])
    #   x_rot_r = fwht_normalized_np(x_eval * rad_signs[None, :])
    # Check exact identity: x_rot_r @ w_rot_r.T == x_eval @ w_base.T!
    w_quarot_r = fwht_normalized_np(w_base * rad_signs[None, :])
    x_quarot_r = fwht_normalized_np(x_eval * rad_signs[None, :])
    # Also left-and-right Hadamard `H D_L W D_R H` (`8 B` seeds, unrotating output via `D_L H`!):
    rad_l = rng_seed.choice([-1.0, 1.0], size=d_q)
    w_quarot_2s = fwht_normalized_np((w_quarot_r * rad_l[:, None]).T).T
    crest_quarot = float(np.max(np.abs(w_quarot_2s)) / np.sqrt(np.mean(w_quarot_2s**2)))

    wq_qr1, b_qr1 = _quant_block128_np(w_quarot_r, 4)
    xq_qr1, _ = _quant_block128_np(x_quarot_r, 4)
    err_qr1_wonly = float(np.linalg.norm(x_quarot_r @ wq_qr1.T - y_ref) / y_norm)
    err_qr1_w4a4 = float(np.linalg.norm(xq_qr1 @ wq_qr1.T - y_ref) / y_norm)

    wq_qr2, b_qr2 = _quant_block128_np(w_quarot_2s, 4)
    # Unrotate left `H^T` (`= H`) then `D_L`:
    y_qr2_wonly = fwht_normalized_np(x_quarot_r @ wq_qr2.T) * rad_l[None, :]
    y_qr2_w4a4 = fwht_normalized_np(xq_qr1 @ wq_qr2.T) * rad_l[None, :]
    err_qr2_wonly = float(np.linalg.norm(y_qr2_wonly - y_ref) / y_norm)
    err_qr2_w4a4 = float(np.linalg.norm(y_qr2_w4a4 - y_ref) / y_norm)

    # B3: Charged Dense Orthogonal Q (`128 x 128` FP16 Q alone costs `32,768 B` = `3.88x` the ENTIRE 4-bit layer budget!):
    q_svd = np.linalg.svd(x_eval, full_matrices=False)[2].T  # input PCA basis
    q_f16 = q_svd.astype(np.float16).astype(np.float64)
    wq_dense_uncharged, b_w_dense = _quant_block128_np(w_base @ q_f16, 4)
    err_dense_uncharged = float(np.linalg.norm((x_eval @ q_f16) @ wq_dense_uncharged.T - y_ref) / y_norm)

    return {
        "role_A_direct_operator_approximation_64x64": role_a_rows,
        "role_B_quarot_outlier_equalization_128x128": {
            "unrotated_weight_crest_factor": round(crest_unrot, 4),
            "quarot_2sided_hadamard_weight_crest_factor": round(crest_quarot, 4),
            "Unrotated_Uniform4Bit_8448B": {
                "total_bytes": b_unrot,
                "w4_fp_act_rel_l2_err": round(err_unrot_wonly, 6),
                "w4a4_rel_l2_err": round(err_unrot_w4a4, 6),
            },
            "QuaRot_Right_HD_4ByteSeed_8452B": {
                "total_bytes": b_qr1 + 4,
                "extra_runtime_flops_per_token": int(2 * d_q * math.log2(d_q)),
                "w4_fp_act_rel_l2_err": round(err_qr1_wonly, 6),
                "w4a4_rel_l2_err": round(err_qr1_w4a4, 6),
                "w4a4_gain_vs_unrotated_x": round(err_unrot_w4a4 / max(err_qr1_w4a4, 1e-12), 4),
            },
            "QuaRot_TwoSided_HD_W_DH_8ByteSeed_8456B": {
                "total_bytes": b_qr2 + 8,
                "extra_runtime_flops_per_token": int(2 * d_q * math.log2(d_q)),
                "w4_fp_act_rel_l2_err": round(err_qr2_wonly, 6),
                "w4_gain_vs_unrotated_x": round(err_unrot_wonly / max(err_qr2_wonly, 1e-12), 4),
                "w4a4_rel_l2_err": round(err_qr2_w4a4, 6),
                "w4a4_gain_vs_unrotated_x": round(err_unrot_w4a4 / max(err_qr2_w4a4, 1e-12), 4),
            },
            "Dense_FP16_Basis_Q_ChargedAccounting": {
                "basis_Q_bytes_alone": d_q * d_q * 2,
                "exceeds_entire_8448B_layer_budget_by_x": round((d_q * d_q * 2) / float(b_unrot), 4),
                "uncharged_counterfactual_w4_rel_l2_err": round(err_dense_uncharged, 6),
                "charged_total_bytes_if_4bit_weights": b_w_dense + d_q * d_q * 2,
            },
            "closed_bf16_complex_codec_status": "REMAINS_CLOSED_NOT_REOPENED",
        },
    }


# ==============================================================================
# 3. Read-Only `Qwen3.8-27B` Full-Layer 454-Token Parity, Fair Component Allocation,
#    Cold `WQPK\x01` Bit-Packing, `L22->L23` Hybrid Jacobian, & Holomorphic Complex-Step
# ==============================================================================


def _rms_norm_pt(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.to(xf.dtype)).to(x.dtype)


def _l2_norm_pt(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _apply_partial_rope_pt(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int = 64) -> torch.Tensor:
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        10_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=x.dtype, device=x.device) / float(rotary_dim))
    )
    angles = positions[..., None].to(x.dtype) * inv_freq[None, None, :]
    cos = torch.cos(angles)[:, :, None, :]
    sin = torch.sin(angles)[:, :, None, :]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x_pass], dim=-1)


def _block128_quantize_dequantize_fp32_clean(w_f32: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Symmetric block-128 mid-riser uniform quantizer with `float16` per-128-element scale
    (`2 B / 128 weights = 0.125 bits/weight` scale overhead explicitly charged alongside `bits`!)."""
    orig_shape = w_f32.shape
    flat = w_f32.reshape(-1, 128)
    n_blocks = int(flat.shape[0])
    n_levels = 1 << bits
    half = 0.5 * (n_levels - 1)
    amax = flat.abs().amax(dim=1)
    scale_f16 = (amax / max(half, 0.5)).clamp(min=1e-7).to(torch.float16)
    scale = scale_f16.to(torch.float32)[:, None]
    u_q = torch.clamp(torch.round(flat / scale + half), 0.0, float(n_levels - 1))
    deq = ((u_q - half) * scale).reshape(orig_shape)
    payload_bytes = (n_blocks * 128 * bits) // 8
    scale_bytes = n_blocks * 2  # 2 B per 128 weights = 0.125 bits/weight!
    return deq, int(payload_bytes + scale_bytes)


def pack_wqpk_block128_bitstream(w_f32: torch.Tensor, bits: int) -> bytes:
    """Actually bit-pack a `[rows, cols]` (`cols % 128 == 0`, `bits in 2..8`) tensor into a
    self-describing `WQPK\\x01` binary buffer (header + `float16` block-128 scales + packed bit-stream + CRC32)."""
    assert 2 <= bits <= 8 and w_f32.ndim == 2 and int(w_f32.shape[1]) % 128 == 0
    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    flat = w_f32.detach().cpu().to(torch.float32).reshape(-1, 128)
    n_levels = 1 << bits
    half = 0.5 * (n_levels - 1)
    amax = flat.abs().amax(dim=1)
    scale_f16 = (amax / max(half, 0.5)).clamp(min=1e-7).to(torch.float16)
    scale = scale_f16.to(torch.float32)[:, None]
    u_q = torch.clamp(torch.round(flat / scale + half), 0.0, float(n_levels - 1)).to(torch.uint8).numpy().reshape(-1)

    # Pack arbitrary bit-width `bits in 2..8` densely: `8` consecutive values -> `bits` bytes!
    u_blocks8 = u_q.reshape(-1, 8).astype(np.uint64)
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    words64 = np.sum(u_blocks8 << shifts, axis=1, dtype=np.uint64)
    raw_le = words64.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :bits].reshape(-1).tobytes()
    scale_bytes = scale_f16.numpy().tobytes()
    body = struct.pack("<IIB", rows, cols, bits) + scale_bytes + raw_le
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WQPK_MAGIC + body + struct.pack("<I", crc)


def cold_unpack_wqpk_block128_bitstream(blob: bytes) -> torch.Tensor:
    """Cold-decode a `WQPK\\x01` packed buffer from raw bytes ONLY back to `[rows, cols]` `float32`."""
    if len(blob) < 18 or blob[:5] != _WQPK_MAGIC:
        raise ValueError("Invalid WQPK magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WQPK CRC32 mismatch")
    rows, cols, bits = struct.unpack("<IIB", body[:9])
    n_blocks = (rows * cols) // 128
    sc_end = 9 + 2 * n_blocks
    scale_f16 = np.frombuffer(body[9:sc_end], dtype=np.float16)
    raw_packed = np.frombuffer(body[sc_end:], dtype=np.uint8).reshape(-1, bits)
    n_groups8 = raw_packed.shape[0]
    padded8 = np.zeros((n_groups8, 8), dtype=np.uint8)
    padded8[:, :bits] = raw_packed
    words64 = padded8.reshape(-1).view("<u8")
    mask = np.uint64((1 << bits) - 1)
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    u_q = ((words64[:, None] >> shifts) & mask).astype(np.float32).reshape(n_blocks, 128)
    half = 0.5 * ((1 << bits) - 1)
    deq = (u_q - half) * scale_f16.astype(np.float32)[:, None]
    return torch.from_numpy(deq.reshape(rows, cols))


# Holomorphic (`complex128`, ZERO conjugation `conj(z)`!) complex-step operators for Qwen3.8 L22 & L23:
def _holo_rms_norm_np(z: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Holomorphic analytic continuation of RMSNorm using `sum(z_j^2)` (NOT `sum(|z_j|^2)`!)."""
    msq = np.mean(z * z, axis=-1, keepdims=True) + eps
    return (z / np.sqrt(msq)) * w


def _nonholo_naive_rms_norm_np(z: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Naive non-holomorphic `sum(|z_j|^2) = sum(z_j * conj(z_j))` control (violates Cauchy-Riemann!)."""
    msq = np.mean(np.abs(z) ** 2, axis=-1, keepdims=True) + eps
    return (z / np.sqrt(msq)) * w


def _holo_l2_norm_np(z: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ssq = np.sum(z * z, axis=-1, keepdims=True) + eps
    return z / np.sqrt(ssq)


def _holo_sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _holo_silu_np(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def _holo_softplus_np(z: np.ndarray) -> np.ndarray:
    # For moderate Re(z), log(1 + exp(z)) is entire away from Re(z)=0, Im(z)=(2k+1)pi; use stable branch:
    re_hi = np.real(z) > 20.0
    out = np.empty_like(z)
    out[re_hi] = z[re_hi] + np.log1p(np.exp(-z[re_hi]))
    out[~re_hi] = np.log1p(np.exp(z[~re_hi]))
    return out


def _holo_partial_rope_np(z: np.ndarray, rotary_dim: int = 64) -> np.ndarray:
    # z shape [s, heads, dh]:
    s = z.shape[0]
    z_rot = z[:, :, :rotary_dim]
    z_pass = z[:, :, rotary_dim:]
    half = rotary_dim // 2
    inv_freq = 1.0 / (10_000_000.0 ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)))
    angles = np.arange(s, dtype=np.float64)[:, None] * inv_freq[None, :]  # [s, half]
    c = np.cos(angles)[:, None, :]
    sn = np.sin(angles)[:, None, :]
    z1 = z_rot[:, :, :half]
    z2 = z_rot[:, :, half:]
    return np.concatenate([z1 * c - z2 * sn, z2 * c + z1 * sn, z_pass], axis=-1)


def run_qwen38_parity_fair_alloc_hybrid_jacobian_and_holomorphic_suite(repo_root: Path) -> dict[str, Any]:
    """Execute Phase K `§8` strictly read-only on retained `Qwen3.8-27B` vendor shard 7 and
    retained `logs/qwen_layer_restore/dump/` captures (`0` host paths, `0` production edits)."""
    from safetensors import safe_open

    home = Path.home()
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(home / "qwen_vendor_shards" / "1d4bf0f2")))
    shard7_path = vendor_dir / "model-00007-of-00018.safetensors"
    dump_dir = repo_root / "logs" / "qwen_layer_restore" / "dump"
    if not shard7_path.exists():
        raise RuntimeError("Retained Qwen3.8 shard 7 not available locally.")

    # Compute shard7 SHA256 header/file fingerprint (Wait: 4GB file takes ~2.5s to sha256 in 8MB chunks):
    h_sh = hashlib.sha256()
    with shard7_path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h_sh.update(blk)
    shard7_sha256 = h_sh.hexdigest()

    # Load ALL 7 local non-dangling contexts (`corpus` + `prefix0..5` = 454 real tokens!):
    ctx_names = ["corpus", "prefix0", "prefix1", "prefix2", "prefix3", "prefix4", "prefix5"]
    captures: dict[str, dict[str, torch.Tensor]] = {}
    for ctx in ctx_names:
        p_in22 = dump_dir / f"capture_{ctx}_in22.npy"
        p_out22_cap = dump_dir / f"capture_{ctx}_out22.npy"
        p_orc22 = dump_dir / f"oracle_mlx_vendor_{ctx}_out22.npy"
        p_orc23 = dump_dir / f"oracle_mlx_vendor_{ctx}_out23.npy"
        assert p_in22.exists() and p_out22_cap.exists() and p_orc22.exists() and p_orc23.exists()
        captures[ctx] = {
            "in22": torch.from_numpy(np.load(p_in22).astype(np.float32))[None, :, :],
            "cap_out22": torch.from_numpy(np.load(p_out22_cap).astype(np.float32))[None, :, :],
            "oracle_out22": torch.from_numpy(np.load(p_orc22).astype(np.float32))[None, :, :],
            "oracle_out23": torch.from_numpy(np.load(p_orc23).astype(np.float32))[None, :, :],
        }

    with safe_open(str(shard7_path), framework="pt", device="cpu") as f:
        p22 = "model.language_model.layers.22"
        ln22_in = 1.0 + f.get_tensor(f"{p22}.input_layernorm.weight").to(torch.float32)
        ln22_post = 1.0 + f.get_tensor(f"{p22}.post_attention_layernorm.weight").to(torch.float32)
        conv22 = f.get_tensor(f"{p22}.linear_attn.conv1d.weight").to(torch.float32)
        dtb22 = f.get_tensor(f"{p22}.linear_attn.dt_bias").to(torch.float32)
        alog22 = f.get_tensor(f"{p22}.linear_attn.A_log").to(torch.float32)
        norm22 = f.get_tensor(f"{p22}.linear_attn.norm.weight").to(torch.float32)
        l22_weights = {
            "linear_attn.in_proj_qkv": f.get_tensor(f"{p22}.linear_attn.in_proj_qkv.weight").to(torch.float32),
            "linear_attn.in_proj_z": f.get_tensor(f"{p22}.linear_attn.in_proj_z.weight").to(torch.float32),
            "linear_attn.in_proj_a": f.get_tensor(f"{p22}.linear_attn.in_proj_a.weight").to(torch.float32),
            "linear_attn.in_proj_b": f.get_tensor(f"{p22}.linear_attn.in_proj_b.weight").to(torch.float32),
            "linear_attn.out_proj": f.get_tensor(f"{p22}.linear_attn.out_proj.weight").to(torch.float32),
            "mlp.gate_proj": f.get_tensor(f"{p22}.mlp.gate_proj.weight").to(torch.float32),
            "mlp.up_proj": f.get_tensor(f"{p22}.mlp.up_proj.weight").to(torch.float32),
            "mlp.down_proj": f.get_tensor(f"{p22}.mlp.down_proj.weight").to(torch.float32),
        }

        p23 = "model.language_model.layers.23"
        ln23_in = 1.0 + f.get_tensor(f"{p23}.input_layernorm.weight").to(torch.float32)
        ln23_post = 1.0 + f.get_tensor(f"{p23}.post_attention_layernorm.weight").to(torch.float32)
        gq23 = 1.0 + f.get_tensor(f"{p23}.self_attn.q_norm.weight").to(torch.float32)
        gk23 = 1.0 + f.get_tensor(f"{p23}.self_attn.k_norm.weight").to(torch.float32)
        l23_weights = {
            "self_attn.q_proj": f.get_tensor(f"{p23}.self_attn.q_proj.weight").to(torch.float32),
            "self_attn.k_proj": f.get_tensor(f"{p23}.self_attn.k_proj.weight").to(torch.float32),
            "self_attn.v_proj": f.get_tensor(f"{p23}.self_attn.v_proj.weight").to(torch.float32),
            "self_attn.o_proj": f.get_tensor(f"{p23}.self_attn.o_proj.weight").to(torch.float32),
            "mlp.gate_proj": f.get_tensor(f"{p23}.mlp.gate_proj.weight").to(torch.float32),
            "mlp.up_proj": f.get_tensor(f"{p23}.mlp.up_proj.weight").to(torch.float32),
            "mlp.down_proj": f.get_tensor(f"{p23}.mlp.down_proj.weight").to(torch.float32),
        }

    def _l22_full_fwd(
        x_seq: torch.Tensor,
        pm: dict[str, torch.Tensor],
        mode: str = "full",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dt = x_seq.dtype
        u_in = _rms_norm_pt(x_seq, ln22_in.to(dt))
        b, s, _ = u_in.shape
        hk, dk, hv, dv = 16, 128, 48, 128
        dqkv = 2 * hk * dk + hv * dv
        qkv_pre = (u_in @ pm["linear_attn.in_proj_qkv"].to(dt).T).transpose(1, 2)
        qkv_c = F.silu(F.conv1d(F.pad(qkv_pre, (3, 0)), conv22.to(dt), groups=dqkv)).transpose(1, 2)
        q = _l2_norm_pt(qkv_c[..., : hk * dk].view(b, s, hk, dk)) / math.sqrt(dk)
        k = _l2_norm_pt(qkv_c[..., hk * dk : 2 * hk * dk].view(b, s, hk, dk))
        v = qkv_c[..., 2 * hk * dk :].view(b, s, hv, dv)
        z = (u_in @ pm["linear_attn.in_proj_z"].to(dt).T).view(b, s, hv, dv)
        beta = torch.sigmoid(u_in @ pm["linear_attn.in_proj_b"].to(dt).T)
        abase = torch.exp(alog22.to(dt))
        gg = torch.exp(-abase[None, None, :] * F.softplus((u_in @ pm["linear_attn.in_proj_a"].to(dt).T) + dtb22.to(dt)[None, None, :]))
        st = torch.zeros((b, 48, 128, 128), dtype=dt)
        ys = []
        for t in range(s):
            st = gg[:, t, :, None, None] * st
            kt = k[:, t].repeat_interleave(3, dim=1)
            qt = q[:, t].repeat_interleave(3, dim=1)
            mem = torch.einsum("bhvk,bhk->bhv", st, kt)
            st = st + torch.einsum("bhv,bhk->bhvk", beta[:, t, :, None] * (v[:, t] - mem), kt)
            ys.append(torch.einsum("bhvk,bhk->bhv", st, qt))
        pre_out = (F.silu(z) * _rms_norm_pt(torch.stack(ys, dim=1), norm22.to(dt))).reshape(b, s, hv * dv)
        y_gdn = pre_out @ pm["linear_attn.out_proj"].to(dt).T
        if mode == "gdn_only":
            return y_gdn, {"u_in": u_in, "pre_out": pre_out, "st": st}
        h_mid = x_seq + y_gdn
        u_mlp = _rms_norm_pt(h_mid, ln22_post.to(dt))
        pre_down = F.silu(u_mlp @ pm["mlp.gate_proj"].to(dt).T) * (u_mlp @ pm["mlp.up_proj"].to(dt).T)
        y_mlp = pre_down @ pm["mlp.down_proj"].to(dt).T
        if mode == "swiglu_only":
            return y_mlp, {"u_in": u_in, "pre_out": pre_out, "u_mlp": u_mlp, "pre_down": pre_down}
        return h_mid + y_mlp, {"u_in": u_in, "pre_out": pre_out, "u_mlp": u_mlp, "pre_down": pre_down, "st": st}

    def _l23_full_fwd(
        x_seq: torch.Tensor,
        pm: dict[str, torch.Tensor],
        mode: str = "full",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dt = x_seq.dtype
        u_in = _rms_norm_pt(x_seq, ln23_in.to(dt))
        b, s, _ = u_in.shape
        pos = torch.arange(s, dtype=dt)[None, :]
        cmask = torch.triu(torch.ones((s, s), dtype=torch.bool), diagonal=1)
        hq, hkv, dh = 24, 4, 256
        qg = (u_in @ pm["self_attn.q_proj"].to(dt).T).view(b, s, hq, 2 * dh)
        qr, gate = qg[..., :dh], qg[..., dh:]
        kr = (u_in @ pm["self_attn.k_proj"].to(dt).T).view(b, s, hkv, dh)
        v = (u_in @ pm["self_attn.v_proj"].to(dt).T).view(b, s, hkv, dh)
        q = _apply_partial_rope_pt(_rms_norm_pt(qr, gq23.to(dt)), pos)
        k = _apply_partial_rope_pt(_rms_norm_pt(kr, gk23.to(dt)), pos)
        sc = (torch.einsum("bshd,bthd->bhst", q, k.repeat_interleave(6, dim=2)) / math.sqrt(dh)).masked_fill(
            cmask[None, None], -1e30
        )
        ctx = torch.einsum("bhst,bthd->bshd", torch.softmax(sc, dim=-1), v.repeat_interleave(6, dim=2))
        pre_o = (ctx * torch.sigmoid(gate)).reshape(b, s, hq * dh)
        y_attn = pre_o @ pm["self_attn.o_proj"].to(dt).T
        if mode == "attn_only":
            return y_attn, {"u_in": u_in, "pre_o": pre_o}
        h_mid = x_seq + y_attn
        u_mlp = _rms_norm_pt(h_mid, ln23_post.to(dt))
        pre_down = F.silu(u_mlp @ pm["mlp.gate_proj"].to(dt).T) * (u_mlp @ pm["mlp.up_proj"].to(dt).T)
        y_mlp = pre_down @ pm["mlp.down_proj"].to(dt).T
        if mode == "swiglu_only":
            return y_mlp, {"u_in": u_in, "pre_o": pre_o, "u_mlp": u_mlp, "pre_down": pre_down}
        # Complete Layer 23 including BOTH outer residuals: x_seq + y_attn + y_mlp!
        return h_mid + y_mlp, {"u_in": u_in, "pre_o": pre_o, "u_mlp": u_mlp, "pre_down": pre_down}

    # Part A: Full-Layer Reconstructed Vendor Oracle Parity across ALL 7 contexts (454 real tokens)!
    parity_rows: list[dict[str, Any]] = []
    tot_tokens_verified = 0
    max_l22_rel_err = 0.0
    max_l23_rel_err = 0.0

    with torch.no_grad():
        for ctx in ctx_names:
            c_d = captures[ctx]
            n_tok = int(c_d["in22"].shape[1])
            tot_tokens_verified += n_tok
            y22_rec, _ = _l22_full_fwd(c_d["in22"], l22_weights, mode="full")
            y23_rec, _ = _l23_full_fwd(c_d["cap_out22"], l23_weights, mode="full")

            orc22 = c_d["oracle_out22"]
            orc23 = c_d["oracle_out23"]
            r22 = float((y22_rec - orc22).norm().item() / max(orc22.norm().item(), 1e-12))
            r23 = float((y23_rec - orc23).norm().item() / max(orc23.norm().item(), 1e-12))
            m22 = float((y22_rec - orc22).abs().max().item())
            m23 = float((y23_rec - orc23).abs().max().item())
            max_l22_rel_err = max(max_l22_rel_err, r22)
            max_l23_rel_err = max(max_l23_rel_err, r23)

            parity_rows.append(
                {
                    "context": ctx,
                    "tokens": n_tok,
                    "l22_full_vs_mlx_vendor_oracle_rel_l2": r22,
                    "l22_full_vs_mlx_vendor_oracle_max_abs": m22,
                    "l23_full_vs_mlx_vendor_oracle_rel_l2": r23,
                    "l23_full_vs_mlx_vendor_oracle_max_abs": m23,
                }
            )

    # Part B: Cold `WQPK\x01` Bit-Packed Buffer Verification on real Qwen3.8 L23 slices (`v_proj` 6-bit & `q_gate` 3-bit):
    q_reshaped = l23_weights["self_attn.q_proj"].view(24, 2, 256, 5120)
    q_gate_slice = q_reshaped[:4, 1, :, :].reshape(1024, 5120)  # 5,242,880 weights
    v_slice = l23_weights["self_attn.v_proj"]  # [1024, 5120] = 5,242,880 weights
    blob_v6 = pack_wqpk_block128_bitstream(v_slice, bits=6)
    blob_qg3 = pack_wqpk_block128_bitstream(q_gate_slice, bits=3)
    unp_v6 = cold_unpack_wqpk_block128_bitstream(blob_v6)
    unp_qg3 = cold_unpack_wqpk_block128_bitstream(blob_qg3)
    sim_v6, sim_v6_bytes = _block128_quantize_dequantize_fp32_clean(v_slice, bits=6)
    sim_qg3, sim_qg3_bytes = _block128_quantize_dequantize_fp32_clean(q_gate_slice, bits=3)
    wqpk_v6_diff = float((unp_v6 - sim_v6).abs().max().item())
    wqpk_qg3_diff = float((unp_qg3 - sim_qg3).abs().max().item())

    # Part C: Fair Component & Semantic-Slice Allocation (`<= 512`-row semantic slices, un-interleaving
    # `q_proj` `[24, 2, 256, 5120]` into `q_raw` `[6144, 5120]` vs `q_gate` `[6144, 5120]` and splitting
    # `in_proj_qkv` `[10240, 5120]` at exact `q [0:2048]`, `k [2048:4096]`, `v [4096:10240]` boundaries!),
    # calibrated on `prefix0..2` (52 tokens) and evaluated on BOTH disjoint `prefix3..5` (46 tokens)
    # AND `corpus` (`356` tokens)!
    cal_ctxs = ["prefix0", "prefix1", "prefix2"]
    eval46_ctxs = ["prefix3", "prefix4", "prefix5"]

    def _build_semantic_512_slices(active_keys: list[str], is_l22: bool) -> list[tuple[str, str, torch.Tensor]]:
        """Return `(proj_key, semantic_role, row_indices_1d)` slices of `<= 512` rows each,
        never mixing interleaved `q_raw` and `q_gate` or `q/k/v` inside a group!"""
        src = l22_weights if is_l22 else l23_weights
        out_slices: list[tuple[str, str, torch.Tensor]] = []
        for k in active_keys:
            rows = int(src[k].shape[0])
            if not is_l22 and k == "self_attn.q_proj":
                # Interleaved [24, 2, 256]: head h raw rows are h*512 .. h*512+255; gate rows are h*512+256 .. h*512+511!
                raw_idx = torch.cat([torch.arange(h * 512, h * 512 + 256) for h in range(24)])
                gate_idx = torch.cat([torch.arange(h * 512 + 256, h * 512 + 512) for h in range(24)])
                for r0 in range(0, 6144, 512):
                    out_slices.append((k, "q_raw", raw_idx[r0 : r0 + 512]))
                for r0 in range(0, 6144, 512):
                    out_slices.append((k, "q_gate", gate_idx[r0 : r0 + 512]))
            elif is_l22 and k == "linear_attn.in_proj_qkv":
                for role, a0, a1 in (("gdn_q", 0, 2048), ("gdn_k", 2048, 4096), ("gdn_v", 4096, 10240)):
                    for r0 in range(a0, a1, 512):
                        out_slices.append((k, role, torch.arange(r0, min(r0 + 512, a1))))
            else:
                role = k.split(".")[-1]
                for r0 in range(0, rows, 512):
                    out_slices.append((k, role, torch.arange(r0, min(r0 + 512, rows))))
        return out_slices

    def _eval_boundary(
        boundary_id: str,
        is_l22: bool,
        active_keys: list[str],
        fwd_mode: str,
    ) -> dict[str, Any]:
        base_w = l22_weights if is_l22 else l23_weights
        in_key = "in22" if is_l22 else "cap_out22"
        cal_xs = [captures[c][in_key] for c in cal_ctxs]
        ev46_xs = [captures[c][in_key] for c in eval46_ctxs]
        corp_xs = [captures["corpus"][in_key]]
        n_cal_tok = sum(int(x.shape[1]) for x in cal_xs)

        slices = _build_semantic_512_slices(active_keys, is_l22)
        n_grp = len(slices)
        grp_counts = np.array([int(idx.numel()) * int(base_w[k].shape[1]) for (k, _, idx) in slices], dtype=np.int64)
        tot_w = int(np.sum(grp_counts))

        # Reference FP32 outputs on eval46 and corpus356:
        with torch.no_grad():
            fwd_fn = _l22_full_fwd if is_l22 else _l23_full_fwd
            ref46 = torch.cat([fwd_fn(x, base_w, mode=fwd_mode)[0].reshape(-1, 5120) for x in ev46_xs], dim=0)
            ref_corp = fwd_fn(corp_xs[0], base_w, mode=fwd_mode)[0].reshape(-1, 5120)

            # True per-projection input activation column energy on cal_xs (INCLUDING true pre_out on L22 out_proj!):
            in_col_sq: dict[str, torch.Tensor] = {}
            for xc in cal_xs:
                _, aux = fwd_fn(xc, base_w, mode="full")
                if is_l22:
                    act_map = {
                        "linear_attn.in_proj_qkv": aux["u_in"],
                        "linear_attn.in_proj_z": aux["u_in"],
                        "linear_attn.in_proj_a": aux["u_in"],
                        "linear_attn.in_proj_b": aux["u_in"],
                        "linear_attn.out_proj": aux["pre_out"],
                        "mlp.gate_proj": aux["u_mlp"],
                        "mlp.up_proj": aux["u_mlp"],
                        "mlp.down_proj": aux["pre_down"],
                    }
                else:
                    act_map = {
                        "self_attn.q_proj": aux["u_in"],
                        "self_attn.k_proj": aux["u_in"],
                        "self_attn.v_proj": aux["u_in"],
                        "self_attn.o_proj": aux["pre_o"],
                        "mlp.gate_proj": aux["u_mlp"],
                        "mlp.up_proj": aux["u_mlp"],
                        "mlp.down_proj": aux["pre_down"],
                    }
                for kp in active_keys:
                    at = act_map[kp]
                    sq = (at.reshape(-1, at.shape[-1]) ** 2).sum(dim=0)
                    in_col_sq[kp] = in_col_sq.get(kp, torch.zeros_like(sq)) + sq

        # 4 Hutchinson VJP probes on cal_xs (52 tokens ONLY):
        gen_h = torch.Generator().manual_seed(20261211 + len(boundary_id))
        pm_req = {k: (base_w[k].clone().requires_grad_(True) if k in active_keys else base_w[k]) for k in base_w}
        vjp_sens = np.zeros(n_grp, dtype=np.float64)
        for _ in range(4):
            for k in active_keys:
                if pm_req[k].grad is not None:
                    pm_req[k].grad.zero_()
            loss_h = torch.tensor(0.0, dtype=torch.float32)
            for xc in cal_xs:
                yc, _ = (_l22_full_fwd if is_l22 else _l23_full_fwd)(xc, pm_req, mode=fwd_mode)
                rad = torch.randint(0, 2, yc.shape, generator=gen_h, dtype=torch.float32) * 2.0 - 1.0
                loss_h = loss_h + (yc * rad).sum()
            loss_h.backward()
            for g_i, (k, _, r_idx) in enumerate(slices):
                gr = pm_req[k].grad
                assert gr is not None
                g_sl = gr[r_idx].reshape(-1, 128)
                w_sl = base_w[k][r_idx].reshape(-1, 128)
                amax2 = (w_sl.abs().amax(dim=1) ** 2).to(torch.float64)
                vjp_sens[g_i] += float((g_sl.to(torch.float64).pow(2).sum(dim=1) * amax2).sum().item()) / (
                    4.0 * float(n_cal_tok)
                )

        act_sens = np.zeros(n_grp, dtype=np.float64)
        for g_i, (k, _, r_idx) in enumerate(slices):
            w_sl = base_w[k][r_idx]
            amax2 = w_sl.reshape(-1, 128).abs().amax(dim=1).pow(2)
            col_e = in_col_sq[k] / float(n_cal_tok)
            col_blk = col_e.repeat(int(r_idx.numel())).reshape(-1, 128)
            act_sens[g_i] = float(((col_blk.sum(dim=1)) * amax2).sum().item())

        header_b = 16 + n_grp
        router_diag = compute_sensitivity_heterogeneity_diagnostics(vjp_sens, grp_counts, metadata_bytes=header_b)

        target_p_bits = tot_w * 4
        b_unif = np.full(n_grp, 4, dtype=np.int64)
        b_act = waterfill_integer_bits(act_sens, grp_counts, target_p_bits, b_min=2, b_max=8)
        b_vjp = waterfill_integer_bits(vjp_sens, grp_counts, target_p_bits, b_min=2, b_max=8)
        b_routed = b_vjp if router_diag["router_decision"] == "ROUTE_VARIABLE_BIT_WATERFILL" else b_unif

        arms = {
            "1_Uniform_4Bit_Block128": (b_unif, False),
            "2_Activation_Aware_TrueColEnergy": (b_act, False),
            "3_Adjoint_VJP_Semantic512_WaterFill": (b_vjp, False),
            "4_QuaRot_Block128_HadamardSign_Uniform4Bit": (b_unif, True),
            "5_AMGM_Heterogeneity_Routed": (b_routed, False),
        }

        # Precompute deterministic block-128 Rademacher sign vector for QuaRot arm (`4 B` seed):
        gen_qr = torch.Generator().manual_seed(424242)
        qr_signs128 = torch.randint(0, 2, (128,), generator=gen_qr, dtype=torch.float32) * 2.0 - 1.0

        arm_out: dict[str, Any] = {}
        for a_name, (b_vec, use_quarot) in arms.items():
            pm_q = {k: w.clone() for k, w in base_w.items()}
            tot_bytes = (16 + 4) if use_quarot else (16 if a_name.startswith("1_") else header_b)
            if a_name == "5_AMGM_Heterogeneity_Routed" and router_diag["router_decision"] == "ROUTE_UNIFORM_ABSTAIN":
                tot_bytes = 16
            for g_i, (k, _, r_idx) in enumerate(slices):
                w_sub = base_w[k][r_idx]
                if use_quarot:
                    # Apply block-128 orthonormal Rademacher-Hadamard along columns (`Q Q^T = I` -> exact unrotation!):
                    sh = w_sub.shape
                    w_rot = fwht_normalized_pt(w_sub.reshape(-1, 128) * qr_signs128[None, :])
                    dq_rot, sb = _block128_quantize_dequantize_fp32_clean(w_rot, int(b_vec[g_i]))
                    dq = (fwht_normalized_pt(dq_rot) * qr_signs128[None, :]).reshape(sh)
                else:
                    dq, sb = _block128_quantize_dequantize_fp32_clean(w_sub, int(b_vec[g_i]))
                pm_q[k][r_idx] = dq
                tot_bytes += sb

            with torch.no_grad():
                fwd_fn = _l22_full_fwd if is_l22 else _l23_full_fwd
                q46 = torch.cat([fwd_fn(x, pm_q, mode=fwd_mode)[0].reshape(-1, 5120) for x in ev46_xs], dim=0)
                q_corp = fwd_fn(corp_xs[0], pm_q, mode=fwd_mode)[0].reshape(-1, 5120)
                err46 = float((q46 - ref46).norm().item() / max(ref46.norm().item(), 1e-12))
                err_corp = float((q_corp - ref_corp).norm().item() / max(ref_corp.norm().item(), 1e-12))

            arm_out[a_name] = {
                "total_serialized_bytes_incl_0p125bpw_fp16_scales": tot_bytes,
                "effective_total_bits_per_weight": round((tot_bytes * 8.0) / float(tot_w), 5),
                "bits_min_max": [int(np.min(b_vec)), int(np.max(b_vec))],
                "heldout_prefix345_46tok_rel_l2_err": round(err46, 6),
                "heldout_corpus_356tok_rel_l2_err": round(err_corp, 6),
            }

        # Summarize semantic-role mean bits & sensitivity for interpretability (especially q_raw vs q_gate!):
        role_summary: dict[str, dict[str, float]] = {}
        roles_seen = sorted({role for (_, role, _) in slices})
        for rl in roles_seen:
            idxs = [i for i, (_, role, _) in enumerate(slices) if role == rl]
            cnt_r = grp_counts[idxs]
            role_summary[rl] = {
                "weights": int(np.sum(cnt_r)),
                "mean_vjp_sens_per_1m": round(float(np.sum(vjp_sens[idxs]) / (np.sum(cnt_r) / 1e6)), 4),
                "mean_adjoint_bits": round(float(np.sum(b_vjp[idxs] * cnt_r) / np.sum(cnt_r)), 4),
            }

        u46 = arm_out["1_Uniform_4Bit_Block128"]["heldout_prefix345_46tok_rel_l2_err"]
        v46 = arm_out["3_Adjoint_VJP_Semantic512_WaterFill"]["heldout_prefix345_46tok_rel_l2_err"]
        uc = arm_out["1_Uniform_4Bit_Block128"]["heldout_corpus_356tok_rel_l2_err"]
        vc = arm_out["3_Adjoint_VJP_Semantic512_WaterFill"]["heldout_corpus_356tok_rel_l2_err"]

        return {
            "boundary_id": boundary_id,
            "total_quantized_weights": tot_w,
            "semantic_512row_groups": n_grp,
            "router_precheck": router_diag,
            "semantic_role_profiles": role_summary,
            "arms": arm_out,
            "adjoint_vs_uniform_gain_46tok_x": round(u46 / max(v46, 1e-12), 4),
            "adjoint_vs_uniform_gain_corpus356_x": round(uc / max(vc, 1e-12), 4),
        }

    boundaries_out = [
        _eval_boundary(
            "B1_L22_GDN_Only_5Proj",
            is_l22=True,
            active_keys=[k for k in l22_weights if k.startswith("linear_attn.")],
            fwd_mode="gdn_only",
        ),
        _eval_boundary(
            "B2_L22_SwiGLU_Only_3Proj",
            is_l22=True,
            active_keys=[k for k in l22_weights if k.startswith("mlp.")],
            fwd_mode="swiglu_only",
        ),
        _eval_boundary(
            "B3_L22_Complete_Layer_8Proj",
            is_l22=True,
            active_keys=list(l22_weights.keys()),
            fwd_mode="full",
        ),
        _eval_boundary(
            "B4_L23_Attention_Only_4Proj_UninterleavedQGate",
            is_l22=False,
            active_keys=[k for k in l23_weights if k.startswith("self_attn.")],
            fwd_mode="attn_only",
        ),
        _eval_boundary(
            "B5_L23_SwiGLU_Only_3Proj",
            is_l22=False,
            active_keys=[k for k in l23_weights if k.startswith("mlp.")],
            fwd_mode="swiglu_only",
        ),
        _eval_boundary(
            "B6_L23_Complete_Layer_7Proj_UninterleavedQGate",
            is_l22=False,
            active_keys=list(l23_weights.keys()),
            fwd_mode="full",
        ),
    ]

    # Part D: `QWEN38-HYBRID-PAIR-JACOBIAN-1` (`L22 -> L23` Composed Hybrid Pair on `prefix0`, token `t = 13` in FP64):
    x0_64 = captures["prefix0"]["in22"].to(torch.float64)
    w22_64 = {k: v.to(torch.float64) for k, v in l22_weights.items()}
    w23_64 = {k: v.to(torch.float64) for k, v in l23_weights.items()}
    t_idx = int(x0_64.shape[1]) - 1  # token 13

    def _f22_t13(v_tok: torch.Tensor) -> torch.Tensor:
        x_mod = x0_64.clone()
        x_mod[0, t_idx, :] = x0_64[0, t_idx, :] + v_tok
        return _l22_full_fwd(x_mod, w22_64, mode="full")[0][0, t_idx, :]

    with torch.no_grad():
        y22_base_64, _ = _l22_full_fwd(x0_64, w22_64, mode="full")

    def _f23_t13(v_tok: torch.Tensor) -> torch.Tensor:
        x_mod = y22_base_64.clone()
        x_mod[0, t_idx, :] = y22_base_64[0, t_idx, :] + v_tok
        return _l23_full_fwd(x_mod, w23_64, mode="full")[0][0, t_idx, :]

    def _f_pair_t13(v_tok: torch.Tensor) -> torch.Tensor:
        x_mod = x0_64.clone()
        x_mod[0, t_idx, :] = x0_64[0, t_idx, :] + v_tok
        h22, _ = _l22_full_fwd(x_mod, w22_64, mode="full")
        return _l23_full_fwd(h22, w23_64, mode="full")[0][0, t_idx, :]

    def _top3_singular_jvp_vjp(fn_tok: Any, seed_off: int) -> tuple[list[float], np.ndarray, float]:
        """Compute top-3 singular values & right singular vectors of `J - I` (the non-trivial block update
        Jacobian!) AND full residual `J` via exact FP64 JVP/VJP power-deflation."""
        z_zero = torch.zeros(5120, dtype=torch.float64)
        rng_s = np.random.default_rng(7700 + seed_off)
        # Random direction median gain of full residual map J:
        rand_gains = []
        for _ in range(8):
            rv = rng_s.standard_normal(5120)
            rv /= float(np.linalg.norm(rv))
            _, jv = torch.autograd.functional.jvp(fn_tok, (z_zero,), (torch.from_numpy(rv),))
            rand_gains.append(float(jv.norm().item()))
        med_rand = float(np.median(rand_gains))

        svs: list[float] = []
        uvecs: list[np.ndarray] = []  # left singular vectors (output directions)
        vvecs: list[np.ndarray] = []  # right singular vectors (input directions)
        for k_s in range(3):
            v_c = rng_s.standard_normal(5120)
            for prev_v in vvecs:
                v_c -= float(np.dot(v_c, prev_v)) * prev_v
            v_c /= float(np.linalg.norm(v_c))
            u_c = v_c.copy()
            sig = 0.0
            for _ in range(10):
                _, jv = torch.autograd.functional.jvp(fn_tok, (z_zero,), (torch.from_numpy(v_c),))
                u_raw = jv.detach().numpy()
                for prev_u in uvecs:
                    u_raw -= float(np.dot(u_raw, prev_u)) * prev_u
                sig = float(np.linalg.norm(u_raw))
                u_c = u_raw / max(sig, 1e-18)
                _, jt_u = torch.autograd.functional.vjp(fn_tok, (z_zero,), (torch.from_numpy(u_c),))
                v_raw = jt_u[0].detach().numpy()
                for prev_v in vvecs:
                    v_raw -= float(np.dot(v_raw, prev_v)) * prev_v
                v_c = v_raw / max(float(np.linalg.norm(v_raw)), 1e-18)
            svs.append(sig)
            uvecs.append(u_c)
            vvecs.append(v_c)
        return svs, np.array(uvecs), med_rand

    sv22, u22_left, med22 = _top3_singular_jvp_vjp(_f22_t13, 22)
    sv23, _, med23 = _top3_singular_jvp_vjp(_f23_t13, 23)
    sv_pair, _, med_pair = _top3_singular_jvp_vjp(_f_pair_t13, 2223)

    # Inter-block propagation gain: feed L22's top-3 left output singular directions `u22_left[k]` directly into J_23!
    z0_64 = torch.zeros(5120, dtype=torch.float64)
    interblock_gains = []
    for k_i in range(3):
        _, j23_u22 = torch.autograd.functional.jvp(_f23_t13, (z0_64,), (torch.from_numpy(u22_left[k_i]),))
        interblock_gains.append(round(float(j23_u22.norm().item()), 6))

    # Part E: `QWEN38-HOLOMORPHIC-COMPLEX-STEP-0` (`FP64` JVP vs VJP Pairing vs Real FD vs Analytic
    # `sum(z_j^2)` Complex-Step vs Naive Non-Holomorphic `sum(|z_j|^2)` on BOTH L22 and L23!):
    rng_cs = np.random.default_rng(20261213)
    v_dir_np = rng_cs.standard_normal(5120)
    v_dir_np /= float(np.linalg.norm(v_dir_np))
    u_adj_np = rng_cs.standard_normal(5120)
    u_adj_np /= float(np.linalg.norm(u_adj_np))

    _, jvp22_exact = torch.autograd.functional.jvp(_f22_t13, (z0_64,), (torch.from_numpy(v_dir_np),))
    _, vjp22_exact = torch.autograd.functional.vjp(_f22_t13, (z0_64,), (torch.from_numpy(u_adj_np),))
    _, jvp23_exact = torch.autograd.functional.jvp(_f23_t13, (z0_64,), (torch.from_numpy(v_dir_np),))
    _, vjp23_exact = torch.autograd.functional.vjp(_f23_t13, (z0_64,), (torch.from_numpy(u_adj_np),))

    j22_ref = jvp22_exact.detach().numpy()
    j23_ref = jvp23_exact.detach().numpy()
    adjoint_pair_err_22 = float(abs(np.dot(u_adj_np, j22_ref) - np.dot(vjp22_exact[0].detach().numpy(), v_dir_np)))
    adjoint_pair_err_23 = float(abs(np.dot(u_adj_np, j23_ref) - np.dot(vjp23_exact[0].detach().numpy(), v_dir_np)))

    # Pure complex128 NumPy implementations of Complete L22 and Complete L23 (analytic vs naive |z|^2):
    ln22_in_np = ln22_in.numpy().astype(np.float64)
    ln22_post_np = ln22_post.numpy().astype(np.float64)
    conv22_np = conv22.numpy().astype(np.float64)[:, 0, :]  # [10240, 4]
    dtb22_np = dtb22.numpy().astype(np.float64)
    abase22_np = np.exp(alog22.numpy().astype(np.float64))
    norm22_np = norm22.numpy().astype(np.float64)
    w22_np = {k: v.numpy() for k, v in w22_64.items()}

    ln23_in_np = ln23_in.numpy().astype(np.float64)
    ln23_post_np = ln23_post.numpy().astype(np.float64)
    gq23_np = gq23.numpy().astype(np.float64)
    gk23_np = gk23.numpy().astype(np.float64)
    w23_np = {k: v.numpy() for k, v in w23_64.items()}

    def _l22_complex_np(x_seq_c: np.ndarray, holomorphic: bool) -> np.ndarray:
        norm_fn = _holo_rms_norm_np if holomorphic else _nonholo_naive_rms_norm_np
        s = x_seq_c.shape[0]
        u_in = norm_fn(x_seq_c, ln22_in_np)
        qkv_pre = u_in @ w22_np["linear_attn.in_proj_qkv"].T  # [s, 10240]
        padded = np.vstack([np.zeros((3, 10240), dtype=np.complex128), qkv_pre])
        qkv_conv = (
            padded[0:s] * conv22_np[:, 0]
            + padded[1 : s + 1] * conv22_np[:, 1]
            + padded[2 : s + 2] * conv22_np[:, 2]
            + padded[3 : s + 3] * conv22_np[:, 3]
        )
        qkv_c = _holo_silu_np(qkv_conv)
        if holomorphic:
            q = _holo_l2_norm_np(qkv_c[:, :2048].reshape(s, 16, 128)) / math.sqrt(128.0)
            k = _holo_l2_norm_np(qkv_c[:, 2048:4096].reshape(s, 16, 128))
        else:
            q_r = qkv_c[:, :2048].reshape(s, 16, 128)
            k_r = qkv_c[:, 2048:4096].reshape(s, 16, 128)
            q = (q_r / np.sqrt(np.sum(np.abs(q_r) ** 2, axis=-1, keepdims=True) + 1e-6)) / math.sqrt(128.0)
            k = k_r / np.sqrt(np.sum(np.abs(k_r) ** 2, axis=-1, keepdims=True) + 1e-6)
        v = qkv_c[:, 4096:].reshape(s, 48, 128)
        z = (u_in @ w22_np["linear_attn.in_proj_z"].T).reshape(s, 48, 128)
        beta = _holo_sigmoid_np(u_in @ w22_np["linear_attn.in_proj_b"].T)
        gg = np.exp(-abase22_np[None, :] * _holo_softplus_np((u_in @ w22_np["linear_attn.in_proj_a"].T) + dtb22_np[None, :]))
        st = np.zeros((48, 128, 128), dtype=np.complex128)
        ys = []
        for t in range(s):
            st = gg[t, :, None, None] * st
            kt = np.repeat(k[t], 3, axis=0)
            qt = np.repeat(q[t], 3, axis=0)
            mem = np.einsum("hvk,hk->hv", st, kt)
            st = st + np.einsum("hv,hk->hvk", beta[t, :, None] * (v[t] - mem), kt)
            ys.append(np.einsum("hvk,hk->hv", st, qt))
        pre_out = (_holo_silu_np(z) * norm_fn(np.stack(ys, axis=0), norm22_np)).reshape(s, 6144)
        h_mid = x_seq_c + (pre_out @ w22_np["linear_attn.out_proj"].T)
        u_mlp = norm_fn(h_mid, ln22_post_np)
        pre_down = _holo_silu_np(u_mlp @ w22_np["mlp.gate_proj"].T) * (u_mlp @ w22_np["mlp.up_proj"].T)
        return h_mid + (pre_down @ w22_np["mlp.down_proj"].T)

    def _l23_complex_np(x_seq_c: np.ndarray, holomorphic: bool) -> np.ndarray:
        norm_fn = _holo_rms_norm_np if holomorphic else _nonholo_naive_rms_norm_np
        s = x_seq_c.shape[0]
        u_in = norm_fn(x_seq_c, ln23_in_np)
        qg = (u_in @ w23_np["self_attn.q_proj"].T).reshape(s, 24, 512)
        qr, gate = qg[:, :, :256], qg[:, :, 256:]
        kr = (u_in @ w23_np["self_attn.k_proj"].T).reshape(s, 4, 256)
        v = (u_in @ w23_np["self_attn.v_proj"].T).reshape(s, 4, 256)
        q = _holo_partial_rope_np(norm_fn(qr, gq23_np))
        k = _holo_partial_rope_np(norm_fn(kr, gk23_np))
        k_rep = np.repeat(k, 6, axis=1)
        v_rep = np.repeat(v, 6, axis=1)
        sc = np.einsum("shd,thd->hst", q, k_rep) / math.sqrt(256.0)
        cmask = np.triu(np.ones((s, s), dtype=bool), k=1)
        sc[:, cmask] = -1e30 + 0.0j
        # Subtract real-part max for overflow safety (constant shift cancels identically in holomorphic softmax!):
        sc_shift = sc - np.max(np.real(sc), axis=-1, keepdims=True)
        ex = np.exp(sc_shift)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        ctx = np.einsum("hst,thd->shd", probs, v_rep)
        pre_o = (ctx * _holo_sigmoid_np(gate)).reshape(s, 6144)
        h_mid = x_seq_c + (pre_o @ w23_np["self_attn.o_proj"].T)
        u_mlp = norm_fn(h_mid, ln23_post_np)
        pre_down = _holo_silu_np(u_mlp @ w23_np["mlp.gate_proj"].T) * (u_mlp @ w23_np["mlp.up_proj"].T)
        return h_mid + (pre_down @ w23_np["mlp.down_proj"].T)

    x22_base_np = x0_64[0].numpy()
    x23_base_np = y22_base_64[0].numpy()
    complex_step_rows: list[dict[str, Any]] = []

    for h_val in (1e-4, 1e-8, 1e-12, 1e-15):
        # Real central finite difference in FP64:
        fd22 = (
            _f22_t13(torch.from_numpy(h_val * v_dir_np)).detach().numpy()
            - _f22_t13(torch.from_numpy(-h_val * v_dir_np)).detach().numpy()
        ) / (2.0 * h_val)
        fd23 = (
            _f23_t13(torch.from_numpy(h_val * v_dir_np)).detach().numpy()
            - _f23_t13(torch.from_numpy(-h_val * v_dir_np)).detach().numpy()
        ) / (2.0 * h_val)

        # Analytic holomorphic complex-step `Im F_C(x + i h v) / h`:
        xc22 = x22_base_np.astype(np.complex128)
        xc22[t_idx] += 1j * h_val * v_dir_np
        cs22_holo = np.imag(_l22_complex_np(xc22, holomorphic=True)[t_idx]) / h_val
        cs22_naive = np.imag(_l22_complex_np(xc22, holomorphic=False)[t_idx]) / h_val

        xc23 = x23_base_np.astype(np.complex128)
        xc23[t_idx] += 1j * h_val * v_dir_np
        cs23_holo = np.imag(_l23_complex_np(xc23, holomorphic=True)[t_idx]) / h_val
        cs23_naive = np.imag(_l23_complex_np(xc23, holomorphic=False)[t_idx]) / h_val

        complex_step_rows.append(
            {
                "step_h": h_val,
                "l22_real_central_fd_rel_err": float(np.linalg.norm(fd22 - j22_ref) / np.linalg.norm(j22_ref)),
                "l22_holomorphic_sum_z2_rel_err": float(np.linalg.norm(cs22_holo - j22_ref) / np.linalg.norm(j22_ref)),
                "l22_naive_nonholomorphic_abs2_rel_err": float(
                    np.linalg.norm(cs22_naive - j22_ref) / np.linalg.norm(j22_ref)
                ),
                "l23_real_central_fd_rel_err": float(np.linalg.norm(fd23 - j23_ref) / np.linalg.norm(j23_ref)),
                "l23_holomorphic_sum_z2_rel_err": float(np.linalg.norm(cs23_holo - j23_ref) / np.linalg.norm(j23_ref)),
                "l23_naive_nonholomorphic_abs2_rel_err": float(
                    np.linalg.norm(cs23_naive - j23_ref) / np.linalg.norm(j23_ref)
                ),
            }
        )

    return {
        "readonly_provenance": {
            "vendor_shard_basename": "model-00007-of-00018.safetensors",
            "vendor_shard_sha256": shard7_sha256,
            "production_weights_modified": False,
            "scale_overhead_accounting": "2 B float16 per 128 weights = 0.125 bits/weight (4.0 payload + 0.125 scale = 4.125 bpw)",
        },
        "full_layer_454token_vendor_parity": {
            "total_contexts_verified": len(ctx_names),
            "total_real_tokens_verified": tot_tokens_verified,
            "l22_max_rel_l2_vs_mlx_vendor_oracle": max_l22_rel_err,
            "l23_max_rel_l2_vs_mlx_vendor_oracle": max_l23_rel_err,
            "parity_under_1e5_all_454_tokens": bool(max_l22_rel_err < 1e-5 and max_l23_rel_err < 1e-5),
            "per_context_rows": parity_rows,
        },
        "cold_wqpk_bitpacked_slice_verification": {
            "v_proj_6bit_5p24M_weights_packed_bytes": len(blob_v6),
            "v_proj_6bit_analytical_payload_plus_scale_bytes": sim_v6_bytes,
            "v_proj_cold_unpack_vs_fp32_sim_max_abs_diff": wqpk_v6_diff,
            "q_gate_3bit_5p24M_weights_packed_bytes": len(blob_qg3),
            "q_gate_3bit_analytical_payload_plus_scale_bytes": sim_qg3_bytes,
            "q_gate_cold_unpack_vs_fp32_sim_max_abs_diff": wqpk_qg3_diff,
            "exact_packed_execution_parity": bool(wqpk_v6_diff == 0.0 and wqpk_qg3_diff == 0.0),
        },
        "fair_component_and_semantic512_allocations": boundaries_out,
        "hybrid_pair_l22_to_l23_jacobian": {
            "l22_complete_top3_singular_values": [round(v, 6) for v in sv22],
            "l22_complete_random_median_gain": round(med22, 6),
            "l22_complete_anisotropy_x": round(sv22[0] / max(med22, 1e-12), 4),
            "l23_complete_top3_singular_values": [round(v, 6) for v in sv23],
            "l23_complete_random_median_gain": round(med23, 6),
            "l23_complete_anisotropy_x": round(sv23[0] / max(med23, 1e-12), 4),
            "composed_l22_to_l23_top3_singular_values": [round(v, 6) for v in sv_pair],
            "composed_l22_to_l23_random_median_gain": round(med_pair, 6),
            "composed_l22_to_l23_anisotropy_x": round(sv_pair[0] / max(med_pair, 1e-12), 4),
            "l23_gain_on_l22_top3_output_directions": interblock_gains,
            "submultiplicative_ratio_sigma1_pair_over_prod": round(sv_pair[0] / max(sv22[0] * sv23[0], 1e-12), 6),
        },
        "holomorphic_complex_step_qualification": {
            "l22_jvp_vs_vjp_adjoint_pairing_abs_diff_fp64": adjoint_pair_err_22,
            "l23_jvp_vs_vjp_adjoint_pairing_abs_diff_fp64": adjoint_pair_err_23,
            "step_sweep_rows": complex_step_rows,
        },
    }
