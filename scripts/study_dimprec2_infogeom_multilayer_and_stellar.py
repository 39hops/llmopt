#!/usr/bin/env python3
"""Dimension-Precision-Computation Smoothness Frontiers (`DIMENSION-PRECISION-INFORMATION-2`, §5 & §9),
Functional Information Geometry & Coarse-Graining (§6),
Certified Multilayer Zonotope & Lean 4 Pathwise Reduction (`EPSILON-REDUCTION-CERT-2`, §8),
Native `axiom` C++23 `RootSum` Qualification Bridge (§11), and
Classical Lane-Emden / Critical Threshold Reference Mathematics (§12).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(REPO.parent / "axiom" / "build-rel")))
if str(AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(AXIOM_BUILD))

from llmopt.weightspace.multilayer_cert import (  # noqa: E402
    MultilayerTanhMLP,
    certify_multilayer_sup_diff_zonotope,
    compute_1d_tanh_pullback_metric,
    emit_lean_2layer_pathwise_certificate,
)
from llmopt.weightspace.reduction import (  # noqa: E402
    decode_self_contained_repr,
    encode_self_contained_repr,
    lean_tanh_lipschitz_prelude,
    propagate_multilayer_tanh_lipschitz_bounds,
)


def _verify_lean4_code(lean_source: str, timeout_s: float = 90.0) -> dict[str, Any]:
    lean_proj = REPO / "scratch" / "leancheck"
    tc = (lean_proj / "lean-toolchain").read_text().strip()
    slug = tc.replace("/", "--").replace(":", "---")
    lake_bin = Path.home() / ".elan" / "toolchains" / slug / "bin" / "lake"
    if not lake_bin.exists():
        lake_bin = Path("lake")
    code_no_comments = "\n".join(line.split("--")[0] for line in lean_source.splitlines())
    assert "sorry" not in code_no_comments.lower(), "Forbidden `sorry` in Lean source!"
    assert "native_decide" not in code_no_comments, "Forbidden `native_decide` in Lean source!"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(lean_proj), delete=False) as tf:
        tf.write(lean_source)
        tmp_path = Path(tf.name)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(lake_bin), "env", "lean", str(tmp_path)],
            cwd=str(lean_proj),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "accepted": proc.returncode == 0 and "sorry" not in lean_source,
            "returncode": proc.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr": (proc.stdout + "\n" + proc.stderr).strip()[:400],
        }
    finally:
        tmp_path.unlink(missing_ok=True)


# ============================================================================
# §5 & §9: Complete `B_total` Multi-Budget Smoothness Frontier & Parseval Decomposition
# ============================================================================


def _orthonormal_legendre_eval(u: np.ndarray, max_m: int) -> np.ndarray:
    """Evaluate orthonormal Legendre basis `phi_m(u) = sqrt(m + 0.5) * P_m(u)` for `m = 0..max_m - 1`
    under `u ~ Unif[-1, 1]` (`E[phi_m * phi_n] = delta_{mn}`). Shape `[max_m, N]`."""
    n = u.shape[0]
    p_raw = np.zeros((max_m, n), dtype=np.float64)
    p_raw[0] = 1.0
    if max_m > 1:
        p_raw[1] = u
    for m in range(1, max_m - 1):
        p_raw[m + 1] = ((2 * m + 1) * u * p_raw[m] - m * p_raw[m - 1]) / (m + 1)
    norms = np.sqrt(2.0 * np.arange(max_m, dtype=np.float64) + 1.0)[:, None]
    return norms * p_raw


def _quantize_uniform_sym(arr: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
    """Quantize `arr` at `bits`-bit precision, returning `(dequantized_arr, payload_plus_scale_bits)`
    WITHOUT the 128-bit container header (`+128` added by caller for `B_total`)."""
    m = int(arr.size)
    if m == 0:
        return arr.copy(), 0
    if bits == 64:
        return arr.astype(np.float64), 64 * m
    if bits == 32:
        return arr.astype(np.float32).astype(np.float64), 32 * m
    if bits == 16:
        return arr.astype(np.float16).astype(np.float64), 16 * m
    # Symmetric integer quantization (`b in {2, 4, 6, 8, 12}`) + explicit 32-bit float scale!
    qmax = (1 << (bits - 1)) - 1  # b=2 -> qmax=1 (ternary {-s, 0, +s}); b=4 -> qmax=7, etc.
    mx = float(np.max(np.abs(arr)))
    if mx <= 1e-30:
        return np.zeros_like(arr), 32 + bits * m
    scale = float(np.float32(mx / qmax))
    q = np.clip(np.round(arr / scale), -qmax, qmax)
    return q * scale, 32 + bits * m


def _quantize_mixed_2band(arr: np.ndarray, m_hi: int, bits_hi: int, bits_lo: int) -> tuple[np.ndarray, int]:
    """Mixed-precision spectral allocation: leading `m_hi` modes at `bits_hi` + remaining
    `M - m_hi` tail modes at `bits_lo` (accounting strictly for BOTH scale headers!)."""
    head_rec, head_bits = _quantize_uniform_sym(arr[:m_hi], bits_hi)
    tail_rec, tail_bits = _quantize_uniform_sym(arr[m_hi:], bits_lo)
    return np.concatenate([head_rec, tail_rec]), head_bits + tail_bits


def _lane_emden_n1_on_u(u: np.ndarray) -> np.ndarray:
    xi = 0.5 * math.pi * (u + 1.0)  # in [0, pi]
    out = np.ones_like(xi, dtype=np.float64)
    nz = np.abs(xi) > 1e-12
    out[nz] = np.sin(xi[nz]) / xi[nz]
    return out


def _run_part1_dimprec2_and_spectral_decay() -> dict[str, Any]:
    L = 2.0
    header_bits = 128  # 16-byte self-decoding WCRD container header (`magic, fmt_id, version, count, L`)
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(256)
    prob_w = 0.5 * gl_weights  # Unif[-1, 1] quadrature weights
    u_eval = np.linspace(-1.0, 1.0, 2049, dtype=np.float64)

    # Dyadic vs Non-Dyadic exactness verification (§2A):
    p0, p1 = np.ones_like(u_eval), u_eval
    p2 = 0.5 * (3.0 * u_eval * u_eval - 1.0)
    p3 = 0.5 * (5.0 * u_eval ** 3 - 3.0 * u_eval)
    y_dyadic = 1.25 * p3 - 0.75 * p2 + 0.5 * p1 + 0.25
    # Reconstruct dyadic coefficients in IEEE binary32 (`M=4, b=32`, `128 + 128 = 256` total bits):
    c_dyadic_f32 = np.array([0.25, 0.5, -0.75, 1.25], dtype=np.float32).astype(np.float64)
    y_dyadic_f32 = c_dyadic_f32[0] * p0 + c_dyadic_f32[1] * p1 + c_dyadic_f32[2] * p2 + c_dyadic_f32[3] * p3
    dyadic_f32_max_err = float(np.max(np.abs(y_dyadic - y_dyadic_f32)))

    # Non-dyadic decimal tenths (`0.2, 0.4, -0.7, 1.2`) in float32 vs exact rational:
    u_rat_probe = Fraction(3, 4)
    p2_q = Fraction(1, 2) * (3 * u_rat_probe * u_rat_probe - 1)
    p3_q = Fraction(1, 2) * (5 * u_rat_probe ** 3 - 3 * u_rat_probe)
    exact_nondyadic_q = Fraction(12, 10) * p3_q - Fraction(7, 10) * p2_q + Fraction(4, 10) * u_rat_probe + Fraction(2, 10)
    f64_nondyadic = 1.2 * float(p3_q) - 0.7 * float(p2_q) + 0.4 * float(u_rat_probe) + 0.2
    nondyadic_f64_repr_err = abs(float(exact_nondyadic_q - Fraction(f64_nondyadic)))

    families = {
        "F1_ExactDyadicPoly_deg3": lambda u: 1.25 * (0.5 * (5.0 * u ** 3 - 3.0 * u)) - 0.75 * (0.5 * (3.0 * u ** 2 - 1.0)) + 0.5 * u + 0.25,
        "F2_AnalyticRunge_exp_rat": lambda u: np.exp(1.4 * u) / (1.0 + 2.0 * u * u),
        "F3_PeriodicTrig_harmonics": lambda u: np.sin(math.pi * u) + 0.5 * np.cos(2.0 * math.pi * u),
        "F4_PiecewiseLinearKinks": lambda u: np.abs(u + 0.35) - 0.85 * np.abs(u - 0.25),
        "F5_LocalizedGaussianSpike": lambda u: np.exp(-36.0 * (u - 0.30) ** 2) - 0.25 * u,
        "F6_StellarLaneEmden_n1": _lane_emden_n1_on_u,
    }

    phi_gl = _orthonormal_legendre_eval(gl_nodes, 64)
    phi_ev = _orthonormal_legendre_eval(u_eval, 64)

    # Verify Parseval orthogonality identity `||f - f_tilde||_2^2 == ||f - Pi_M f||_2^2 + ||Pi_M f - f_tilde||_2^2`
    # vs ill-conditioned monomial Vandermonde Gram matrix `G_jk = E[u^(j+k)]`:
    f2_gl = families["F2_AnalyticRunge_exp_rat"](gl_nodes)
    coeffs_f2 = (phi_gl * prob_w[None, :]) @ f2_gl  # [64]
    c8_q, _ = _quantize_uniform_sym(coeffs_f2[:8], 8)
    f_proj8 = coeffs_f2[:8] @ phi_gl[:8]
    f_quant8 = c8_q @ phi_gl[:8]
    lhs_parseval = float(np.sum(prob_w * (f2_gl - f_quant8) ** 2))
    trunc_term = float(np.sum(prob_w * (f2_gl - f_proj8) ** 2))
    quant_term = float(np.sum((coeffs_f2[:8] - c8_q) ** 2))
    parseval_abs_residual = abs(lhs_parseval - (trunc_term + quant_term))

    v_mono = np.vander(gl_nodes, N=16, increasing=True)  # [256, 16]
    g_mono = (v_mono * prob_w[:, None]).T @ v_mono
    g_leg = (phi_gl[:16] * prob_w[None, :]) @ phi_gl[:16].T
    cond_monomial_deg15 = float(np.linalg.cond(g_mono))
    cond_legendre_deg15 = float(np.linalg.cond(g_leg))

    # Bernstein-ellipse analyticity decay check on `F2`: poles at `1 + 2*u^2 = 0 => u = +- i / sqrt(2)`:
    # Semiaxis sum `rho = 1/sqrt(2) + sqrt(1 + 1/2) = (1 + sqrt(3)) / sqrt(2) = 1.93185165`:
    rho_bernstein = (1.0 + math.sqrt(3.0)) / math.sqrt(2.0)
    # Fit empirical Chebyshev coefficient decay on `m = 4..22`:
    cheb_nodes = np.cos(math.pi * (np.arange(64) + 0.5) / 64.0)
    f2_cheb_vals = families["F2_AnalyticRunge_exp_rat"](cheb_nodes)
    cheb_c = []
    for m in range(28):
        tm = np.cos(m * np.arccos(cheb_nodes))
        fac = 1.0 / 64.0 if m == 0 else 2.0 / 64.0
        cheb_c.append(abs(float(fac * np.sum(f2_cheb_vals * tm))))
    ms_fit = np.arange(4, 22, dtype=np.float64)
    logs_fit = np.log(np.maximum(np.array(cheb_c[4:22]), 1e-30))
    emp_slope = float(-np.polyfit(ms_fit, logs_fit, 1)[0])

    # Multi-budget header-inclusive Pareto frontier (`B_total in {192, 320, 512, 1024}` bits):
    budgets = [192, 320, 512, 1024]
    frontier_by_family: dict[str, Any] = {}

    for fname, f_callable in families.items():
        y_gl = f_callable(gl_nodes)
        y_ev = f_callable(u_eval)
        c_full = (phi_gl * prob_w[None, :]) @ y_gl  # exact orthonormal Legendre coefficients [64]

        # Also compute Fourier coefficients (`1, cos(k*pi*u), sin(k*pi*u)`):
        fourier_basis_gl = [np.ones_like(gl_nodes)]
        fourier_basis_ev = [np.ones_like(u_eval)]
        for k in range(1, 20):
            fourier_basis_gl.append(math.sqrt(2.0) * np.cos(k * math.pi * gl_nodes))
            fourier_basis_gl.append(math.sqrt(2.0) * np.sin(k * math.pi * gl_nodes))
            fourier_basis_ev.append(math.sqrt(2.0) * np.cos(k * math.pi * u_eval))
            fourier_basis_ev.append(math.sqrt(2.0) * np.sin(k * math.pi * u_eval))
        fb_gl = np.stack(fourier_basis_gl, axis=0)
        fb_ev = np.stack(fourier_basis_ev, axis=0)
        c_fourier = (fb_gl * prob_w[None, :]) @ y_gl

        budget_rows: dict[str, Any] = {}
        for b_tot in budgets:
            payload_cap = b_tot - header_bits  # strictly subtract 128-bit container header!
            candidates: list[dict[str, Any]] = []

            # 1. Uniform Legendre `(M, b)` across `b in {2, 4, 6, 8, 12, 16, 32, 64}`:
            for b_prec in (2, 4, 6, 8, 12, 16, 32, 64):
                overhead = 0 if b_prec in (16, 32, 64) else 32
                if payload_cap <= overhead:
                    continue
                m_max = min(64, (payload_cap - overhead) // b_prec)
                if m_max < 1:
                    continue
                cq, used_p = _quantize_uniform_sym(c_full[:m_max], b_prec)
                assert header_bits + used_p <= b_tot
                y_hat = cq @ phi_ev[:m_max]
                rmse = float(np.sqrt(np.mean((y_ev - y_hat) ** 2)))
                candidates.append(
                    {
                        "scheme": f"Legendre_Uniform_M{m_max}_b{b_prec}",
                        "family_kind": "uniform_legendre",
                        "M": m_max,
                        "b": b_prec,
                        "total_bits": header_bits + used_p,
                        "rmse": rmse,
                    }
                )

            # 2. Mixed-Precision 2-Band Legendre (`M_hi` modes in `fp16` + `M_lo` tail modes in `int4` or `int6`):
            for m_hi in (2, 4, 6, 8, 12):
                for b_lo in (4, 6):
                    rem = payload_cap - (16 * m_hi + 32)
                    if rem < b_lo:
                        continue
                    m_lo = min(64 - m_hi, rem // b_lo)
                    if m_lo < 1:
                        continue
                    cq_mix, used_mix = _quantize_mixed_2band(c_full[: m_hi + m_lo], m_hi=m_hi, bits_hi=16, bits_lo=b_lo)
                    assert header_bits + used_mix <= b_tot
                    y_hat = cq_mix @ phi_ev[: m_hi + m_lo]
                    rmse = float(np.sqrt(np.mean((y_ev - y_hat) ** 2)))
                    candidates.append(
                        {
                            "scheme": f"Legendre_Mixed_Mhi{m_hi}x16b_Mlo{m_lo}x{b_lo}b",
                            "family_kind": "mixed_legendre",
                            "M": m_hi + m_lo,
                            "b": -1,
                            "total_bits": header_bits + used_mix,
                            "rmse": rmse,
                        }
                    )

            # 3. Real/Complex Fourier Basis (`fp16` or `int8`):
            for b_f in (8, 16, 32):
                ov_f = 0 if b_f in (16, 32) else 32
                m_f = min(fb_ev.shape[0], (payload_cap - ov_f) // b_f)
                if m_f >= 1:
                    cf_q, used_f = _quantize_uniform_sym(c_fourier[:m_f], b_f)
                    y_hat = cf_q @ fb_ev[:m_f]
                    candidates.append(
                        {
                            "scheme": f"Fourier_M{m_f}_b{b_f}",
                            "family_kind": "fourier",
                            "M": m_f,
                            "b": b_f,
                            "total_bits": header_bits + used_f,
                            "rmse": float(np.sqrt(np.mean((y_ev - y_hat) ** 2))),
                        }
                    )

            # 4. Adaptive Curvature-Knot Piecewise-Linear Spline (`(knot_u_fp16, val_fp16)` = 32 bits/knot, endpoints fixed at -1, +1):
            n_knots = payload_cap // 32
            if n_knots >= 2:
                # Inverse-CDF of `sqrt(|f''(u)|) + 0.05` for adaptive knot placement:
                d2 = np.abs(np.gradient(np.gradient(y_ev, u_eval), u_eval))
                dens = np.sqrt(d2) + 0.05
                cdf = np.cumsum(dens)
                cdf = (cdf - cdf[0]) / max(float(cdf[-1] - cdf[0]), 1e-12)
                q_targets = np.linspace(0.0, 1.0, n_knots)
                knots_u = np.interp(q_targets, cdf, u_eval).astype(np.float16).astype(np.float64)
                knots_u[0], knots_u[-1] = -1.0, 1.0
                knots_u = np.maximum.accumulate(knots_u)
                knots_y = f_callable(knots_u).astype(np.float16).astype(np.float64)
                y_sp = np.interp(u_eval, knots_u, knots_y)
                candidates.append(
                    {
                        "scheme": f"AdaptiveKnotLinearSpline_K{n_knots}_fp16",
                        "family_kind": "adaptive_spline",
                        "M": n_knots,
                        "b": 16,
                        "total_bits": header_bits + 32 * n_knots,
                        "rmse": float(np.sqrt(np.mean((y_ev - y_sp) ** 2))),
                    }
                )

            candidates.sort(key=lambda r: r["rmse"])
            best_uniform = min([c for c in candidates if c["family_kind"] == "uniform_legendre"], key=lambda r: r["rmse"])
            best_mixed = min(
                [c for c in candidates if c["family_kind"] == "mixed_legendre"],
                key=lambda r: r["rmse"],
                default=best_uniform,
            )
            budget_rows[f"B_{b_tot}bits"] = {
                "overall_winner": candidates[0],
                "best_uniform_legendre": best_uniform,
                "best_mixed_legendre": best_mixed,
                "top3_schemes": candidates[:3],
                "all_uniform_legendre_curve": [
                    {"b": c["b"], "M": c["M"], "total_bits": c["total_bits"], "rmse": c["rmse"]}
                    for c in sorted([x for x in candidates if x["family_kind"] == "uniform_legendre"], key=lambda z: z["b"])
                ],
            }

        # Also check symbolic WCRD size if exact formula fits:
        sym_expr_map = {
            "F1_ExactDyadicPoly_deg3": "5/4*(5/2*(x/2)^3-3/2*(x/2))-3/4*(3/2*(x/2)^2-1/2)+1/2*(x/2)+1/4",
            "F2_AnalyticRunge_exp_rat": "exp(0.7*x)/(1+0.5*x^2)",
            "F3_PeriodicTrig_harmonics": "sin(pi*x/2)+0.5*cos(pi*x)",
            "F4_PiecewiseLinearKinks": "abs(x/2+0.35)-0.85*abs(x/2-0.25)",
        }
        sym_info = None
        if fname in sym_expr_map:
            blob_sym = encode_self_contained_repr("sym_utf8", domain_half_width=L, sym_expr=sym_expr_map[fname])
            dec_sym = decode_self_contained_repr(blob_sym)
            assert dec_sym["sym_expr"] == sym_expr_map[fname]
            sym_info = {"wcrd_total_bits": 8 * len(blob_sym), "wcrd_bytes": len(blob_sym)}

        frontier_by_family[fname] = {
            "budgets": budget_rows,
            "symbolic_wcrd": sym_info,
            "legendre_coeff_magnitudes_first16": [round(abs(float(v)), 8) for v in c_full[:16]],
        }

    return {
        "dyadic_vs_nondyadic_verification": {
            "dyadic_deg3_f32_max_abs_err_256bits": dyadic_f32_max_err,
            "nondyadic_tenths_f64_representation_err_at_u_3_4": nondyadic_f64_repr_err,
        },
        "parseval_orthogonality_and_conditioning": {
            "parseval_l2_identity_abs_residual": parseval_abs_residual,
            "orthonormal_legendre_gram_cond_deg15": round(cond_legendre_deg15, 6),
            "monomial_vandermonde_gram_cond_deg15": cond_monomial_deg15,
        },
        "bernstein_ellipse_spectral_decay_F2": {
            "analytic_singularity_u": "+- i / sqrt(2)",
            "theoretical_bernstein_rho": round(rho_bernstein, 6),
            "theoretical_log_decay_rate_ln_rho": round(math.log(rho_bernstein), 6),
            "empirical_chebyshev_log_decay_rate_m4_21": round(emp_slope, 6),
            "relative_rate_agreement_err": round(abs(emp_slope - math.log(rho_bernstein)) / math.log(rho_bernstein), 4),
        },
        "header_inclusive_frontiers_6families_4budgets": frontier_by_family,
    }


# ============================================================================
# §6: Functional Information Geometry, Pullback Metric & Coarse-Graining
# ============================================================================


def _run_part2_information_geometry() -> dict[str, Any]:
    L = 2.0
    xs_dense = np.linspace(-L, L, 2049, dtype=np.float64)

    def _eval_1layer(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float, x: np.ndarray) -> np.ndarray:
        return np.sum(w2[:, None] * np.tanh(w1[:, None] * x[None, :] + b1[:, None]), axis=0) + b2

    # Case 1: Irreducible 2-unit network (`3*2 + 1 = 7` params -> rank 7, nullity 0):
    m_min = compute_1d_tanh_pullback_metric(
        w1=np.array([1.2, -0.75]),
        b1=np.array([0.35, -0.40]),
        w2=np.array([0.90, 0.65]),
        b2=0.15,
        domain_half_width=L,
    )

    # Case 2: Exact Sussmann 4-unit split of the SAME 2-unit function (`3*4 + 1 = 13` params -> rank 7, nullity 6!):
    w1_s = np.array([1.2, 1.2, -0.75, -0.75], dtype=np.float64)
    b1_s = np.array([0.35, 0.35, -0.40, -0.40], dtype=np.float64)
    w2_s = np.array([0.55, 0.35, 0.25, 0.40], dtype=np.float64)
    b2_s = 0.15
    m_split = compute_1d_tanh_pullback_metric(w1_s, b1_s, w2_s, b2_s, domain_half_width=L)

    # Distinguish GLOBALLY EXACT linear-fiber null direction (`dw2 = [+1, -1, 0, 0]`) from
    # FIRST-ORDER-ONLY tangent null direction (`c1*dw1_1 + c2*dw1_2 == 0`, i.e., `dw1 = [0.35, -0.55, 0, 0]`):
    y_base = _eval_1layer(w1_s, b1_s, w2_s, b2_s, xs_dense)
    global_null_errs = {}
    local_only_null_errs = {}
    for step_t in (1e-3, 1e-2, 1e-1, 0.5):
        y_glob = _eval_1layer(w1_s, b1_s, w2_s + step_t * np.array([1.0, -1.0, 0.0, 0.0]), b2_s, xs_dense)
        y_loc = _eval_1layer(w1_s + step_t * np.array([0.35, -0.55, 0.0, 0.0]), b1_s, w2_s, b2_s, xs_dense)
        global_null_errs[str(step_t)] = float(np.sqrt(np.mean((y_glob - y_base) ** 2)))
        local_only_null_errs[str(step_t)] = float(np.sqrt(np.mean((y_loc - y_base) ** 2)))

    # Verify quadratic scaling `O(t^2)` of the local-only tangent null direction:
    quad_scaling_ratio_10x = local_only_null_errs["0.01"] / max(local_only_null_errs["0.001"], 1e-30)  # ~ 100.0!

    # Case 3: Near-collinear 6-unit cluster (`delta = 1e-3` ray jitter): algebraic rank = 19,
    # while effective Shannon / PR rank collapses to the coarse-grained reduced network!
    w1_near = np.array([1.2, 1.201, 1.199, -0.75, -0.751, -0.749], dtype=np.float64)
    b1_near = np.array([0.35, 0.3505, 0.3495, -0.40, -0.4005, -0.3995], dtype=np.float64)
    w2_near = np.array([0.30, 0.30, 0.30, 0.22, 0.22, 0.21], dtype=np.float64)
    m_near = compute_1d_tanh_pullback_metric(w1_near, b1_near, w2_near, 0.15, domain_half_width=L)

    # Coordinate-dependence of `spec(G)` vs coordinate-invariance of pullback differential `dtheta^T G dtheta`:
    g_theta = m_min["G"]
    scales = np.array([10.0, 0.1, 5.0, 0.2, 8.0, 0.125, 2.0], dtype=np.float64)
    d_mat = np.diag(scales)  # `theta = D * psi` => `J_psi = J_theta @ D`, `G_psi = D^T G_theta D`
    g_psi = d_mat.T @ g_theta @ d_mat
    d_psi = np.array([0.01, -0.02, 0.015, -0.005, 0.03, -0.01, 0.02], dtype=np.float64)
    d_theta = d_mat @ d_psi
    quad_theta = float(d_theta.T @ g_theta @ d_theta)
    quad_psi = float(d_psi.T @ g_psi @ d_psi)

    return {
        "irreducible_2unit_7params": {
            "param_dim": m_min["param_dim"],
            "algebraic_rank": m_min["algebraic_rank"],
            "nullspace_dim": m_min["nullspace_dim"],
            "participation_ratio_rank": round(m_min["participation_ratio_rank"], 4),
            "shannon_effective_rank": round(m_min["shannon_effective_rank"], 4),
            "eigvals": [round(float(v), 8) for v in m_min["eigvals"]],
        },
        "sussmann_split_4unit_13params": {
            "param_dim": m_split["param_dim"],
            "algebraic_rank": m_split["algebraic_rank"],
            "nullspace_dim": m_split["nullspace_dim"],
            "participation_ratio_rank": round(m_split["participation_ratio_rank"], 4),
            "shannon_effective_rank": round(m_split["shannon_effective_rank"], 4),
            "global_dw2_null_l2_err_by_t": global_null_errs,
            "local_only_dw1_null_l2_err_by_t": local_only_null_errs,
            "local_null_10x_step_error_ratio_expected_100": round(quad_scaling_ratio_10x, 3),
        },
        "near_collinear_6unit_19params": {
            "param_dim": m_near["param_dim"],
            "algebraic_rank": m_near["algebraic_rank"],
            "nullspace_dim": m_near["nullspace_dim"],
            "participation_ratio_rank": round(m_near["participation_ratio_rank"], 4),
            "shannon_effective_rank": round(m_near["shannon_effective_rank"], 4),
            "sloppy_eigval_dynamic_range_lambda1_over_lambda19": float(
                m_near["eigvals"][0] / max(m_near["eigvals"][-1], 1e-30)
            ),
        },
        "reparameterization_invariance_test": {
            "trace_G_theta": round(float(np.trace(g_theta)), 6),
            "trace_G_psi_rescaled": round(float(np.trace(g_psi)), 6),
            "quad_form_theta": quad_theta,
            "quad_form_psi": quad_psi,
            "abs_invariance_diff": abs(quad_theta - quad_psi),
        },
    }


# ============================================================================
# §8 & §11: `EPSILON-REDUCTION-CERT-2` (K=1..4 Zonotopes + Lean 4 + C++23 RootSum)
# ============================================================================


def _serialize_multilayer_fp32_bytes(net: MultilayerTanhMLP) -> bytes:
    parts = [struct.pack("<4sI", b"MLTP", net.num_hidden_layers)]
    for w, b in zip(net.weights, net.biases):
        parts.append(struct.pack("<II", w.shape[0], w.shape[1]))
        parts.append(np.asarray(w, dtype=np.float32).tobytes())
        parts.append(np.asarray(b, dtype=np.float32).tobytes())
    return b"".join(parts)


def _run_part3_multilayer_cert2_and_rootsum() -> dict[str, Any]:
    # 1. Exact same `gen_d = torch.Generator().manual_seed(20261206)` `K = 1, 2, 3, 4` multilayer ladder
    # from Dec 6 (`WorstCaseOpNormLipschitz` looseness `1.99x, 16.90x, 38.86x, 178.69x`):
    depth_comparison: list[dict[str, Any]] = []
    gen_d = torch.Generator().manual_seed(20261206)
    for n_hid in (1, 2, 3, 4):
        ws_d: list[torch.Tensor] = []
        d_prev = 1
        for _ in range(n_hid):
            w_base = torch.randn((8, d_prev), generator=gen_d, dtype=torch.float64) * (0.8 / math.sqrt(d_prev))
            b_base = torch.randn((8,), generator=gen_d, dtype=torch.float64) * 0.4
            w_dup = w_base + torch.randn((8, d_prev), generator=gen_d, dtype=torch.float64) * 0.006
            b_dup = b_base + torch.randn((8,), generator=gen_d, dtype=torch.float64) * 0.006
            ws_d.append(torch.cat([w_base, w_dup], dim=0))
            ws_d.append(torch.cat([b_base, b_dup], dim=0))
            d_prev = 16
        ws_d.append(torch.randn((1, d_prev), generator=gen_d, dtype=torch.float64) * 0.35)
        ws_d.append(torch.zeros((1,), dtype=torch.float64))

        t_lip0 = time.perf_counter()
        rep_lip = propagate_multilayer_tanh_lipschitz_bounds(
            ws_d, domain_L=2.0, cluster_cos_tol=0.06, prune_tol=0.01
        )
        lip_ms = (time.perf_counter() - t_lip0) * 1000.0

        net_orig = MultilayerTanhMLP.from_torch_list(ws_d)
        net_red = MultilayerTanhMLP.from_torch_list(rep_lip["reduced_weights"])

        sub_results: dict[str, Any] = {}
        for n_sub in (1, 8, 32, 128):
            t_z0 = time.perf_counter()
            z_res = certify_multilayer_sup_diff_zonotope(net_orig, net_red, domain_half_width=2.0, n_subintervals=n_sub)
            z_ms = (time.perf_counter() - t_z0) * 1000.0
            assert z_res["observed_grid_sup_lower"] <= z_res["shared_affine_zonotope_bound"] + 1e-12
            assert z_res["observed_grid_sup_lower"] <= z_res["coupled_mvt_zonotope_bound"] + 1e-12
            # Self-contained subinterval certificate payload: `(a_s, b_s, mid_diff, deriv_hi)` = 4 * 8 = 32 B / subinterval + 16 B header
            cert_bytes = 16 + 32 * n_sub
            sub_results[f"N_{n_sub}"] = {
                "affine_zonotope_bound": round(z_res["shared_affine_zonotope_bound"], 7),
                "affine_looseness_ratio": round(z_res["affine_looseness_ratio"], 3),
                "coupled_mvt_bound": round(z_res["coupled_mvt_zonotope_bound"], 7),
                "coupled_mvt_looseness_ratio": round(z_res["coupled_mvt_looseness_ratio"], 3),
                "verify_ms": round(z_ms, 2),
                "certificate_bytes": cert_bytes,
            }

        orig_bytes = len(_serialize_multilayer_fp32_bytes(net_orig))
        red_bytes = len(_serialize_multilayer_fp32_bytes(net_red))
        depth_comparison.append(
            {
                "K_hidden_layers": n_hid,
                "orig_params": rep_lip["orig_params"],
                "reduced_params": rep_lip["reduced_params"],
                "orig_model_fp32_bytes": orig_bytes,
                "reduced_model_fp32_bytes": red_bytes,
                "observed_grid_sup_error": round(rep_lip["observed_grid_sup_error"], 7),
                "worst_case_lipschitz_bound": round(rep_lip["certified_sup_bound"], 7),
                "worst_case_lipschitz_looseness_ratio": round(rep_lip["bound_to_observed_looseness_ratio"], 2),
                "worst_case_lipschitz_verify_ms": round(lip_ms, 2),
                "zonotope_and_coupled_mvt_by_subintervals": sub_results,
            }
        )

    # 2. Formal Lean 4 (`0` `sorry`) 2-hidden-layer pathwise Lipschitz certificates (3 distinct networks):
    lean_prelude = lean_tanh_lipschitz_prelude()
    lean_thms: list[str] = [lean_prelude]
    lean_cases_meta: list[dict[str, Any]] = []
    two_layer_specs = [
        (
            "twolayer_pathwise_1",
            [Fraction(1), Fraction(101, 100), Fraction(-3, 4), Fraction(-19, 25)],
            [Fraction(1, 5), Fraction(21, 100), Fraction(-1, 3), Fraction(-34, 100)],
            [[Fraction(3, 5), Fraction(-2, 5), Fraction(1, 2), Fraction(1, 4)], [Fraction(-1, 3), Fraction(1, 2), Fraction(4, 5), Fraction(-3, 5)]],
            [Fraction(1, 10), Fraction(-1, 5)],
            [Fraction(7, 10), Fraction(-9, 10)],
            Fraction(1, 8),
            [0, 0, 1, 1],
            [Fraction(1), Fraction(-3, 4)],
            [Fraction(1, 5), Fraction(-1, 3)],
        ),
        (
            "twolayer_pathwise_2_cancelling_w2",
            [Fraction(3, 2), Fraction(151, 100), Fraction(-1, 2), Fraction(-51, 100)],
            [Fraction(0), Fraction(1, 200), Fraction(2, 5), Fraction(41, 100)],
            [[Fraction(2), Fraction(-2), Fraction(1, 3), Fraction(1, 3)], [Fraction(1, 4), Fraction(1, 4), Fraction(-3, 2), Fraction(3, 2)]],
            [Fraction(0), Fraction(1, 4)],
            [Fraction(1), Fraction(1)],
            Fraction(0),
            [0, 0, 1, 1],
            [Fraction(3, 2), Fraction(-1, 2)],
            [Fraction(0), Fraction(2, 5)],
        ),
        (
            "twolayer_pathwise_3_3clusters",
            [Fraction(2), Fraction(201, 100), Fraction(1, 2), Fraction(51, 100), Fraction(-6, 5), Fraction(-121, 100)],
            [Fraction(-1, 2), Fraction(-49, 100), Fraction(1, 4), Fraction(26, 100), Fraction(3, 10), Fraction(31, 100)],
            [
                [Fraction(1, 2), Fraction(1, 3), Fraction(-2, 5), Fraction(-1, 5), Fraction(3, 4), Fraction(-1, 4)],
                [Fraction(-3, 5), Fraction(1, 5), Fraction(4, 5), Fraction(1, 10), Fraction(-1, 2), Fraction(-1, 2)],
            ],
            [Fraction(1, 8), Fraction(-1, 8)],
            [Fraction(4, 5), Fraction(-3, 5)],
            Fraction(1, 20),
            [0, 0, 1, 1, 2, 2],
            [Fraction(2), Fraction(1, 2), Fraction(-6, 5)],
            [Fraction(-1, 2), Fraction(1, 4), Fraction(3, 10)],
        ),
    ]
    for tname, w1o, b1o, w2o, b2o, w3o, b3o, cl1, w1r, b1r in two_layer_specs:
        thm_s, eps_q = emit_lean_2layer_pathwise_certificate(
            w1_orig=w1o,
            b1_orig=b1o,
            w2_orig=w2o,
            b2_orig=b2o,
            w3_orig=w3o,
            b3_orig=b3o,
            cluster_of_layer1=cl1,
            w1_red=w1r,
            b1_red=b1r,
            domain_half_width=Fraction(2),
            theorem_name=tname,
        )
        lean_thms.append(thm_s)
        lean_cases_meta.append(
            {
                "theorem_name": tname,
                "lean_pathwise_bound_str": str(eps_q),
                "lean_pathwise_bound_float": round(float(eps_q), 7),
                "lean_theorem_utf8_bytes": len(thm_s.encode("utf-8")),
            }
        )

    lean_2layer_res = _verify_lean4_code("\n".join(lean_thms))
    assert lean_2layer_res["accepted"], f"Lean 4 2-layer pathwise verification failed: {lean_2layer_res}"

    # 3. Three Adversarial Negative Controls (spike aliasing, opposite-sign W2 cancellation, near-degenerate cluster):
    # Control A: Narrow inter-grid spike (`tanh(45*(x - 0.137)) - tanh(45*(x - 0.149))`) invisible on 8-pt grid!
    net_spike_a = MultilayerTanhMLP(
        weights=(np.array([[45.0], [45.0]]), np.array([[1.0, -1.0]])),
        biases=(np.array([-45.0 * 0.137, -45.0 * 0.149]), np.array([0.0])),
    )
    net_zero = MultilayerTanhMLP(
        weights=(np.array([[0.0]]), np.array([[0.0]])),
        biases=(np.array([0.0]), np.array([0.0])),
    )
    x_coarse8 = np.linspace(-2.0, 2.0, 8)
    coarse8_err = float(np.max(np.abs(net_spike_a.eval_np(x_coarse8))))
    spike_cert_128 = certify_multilayer_sup_diff_zonotope(net_spike_a, net_zero, domain_half_width=2.0, n_subintervals=128)
    assert spike_cert_128["coupled_mvt_zonotope_bound"] >= spike_cert_128["observed_grid_sup_lower"]

    # Control B: Opposite-sign W2 cancellation (`W2 = [[+4.0, -4.0]]` on `[tanh(x + 0.01), tanh(x - 0.01)]` vs reduced `0`):
    net_cancel_orig = MultilayerTanhMLP(
        weights=(np.array([[1.0], [1.0]]), np.array([[4.0, -4.0]]), np.array([[1.0]])),
        biases=(np.array([0.01, -0.01]), np.array([0.0]), np.array([0.0])),
    )
    net_cancel_red = MultilayerTanhMLP(
        weights=(np.array([[1.0]]), np.array([[0.0]]), np.array([[1.0]])),
        biases=(np.array([0.0]), np.array([0.0]), np.array([0.0])),
    )
    cancel_cert_64 = certify_multilayer_sup_diff_zonotope(net_cancel_orig, net_cancel_red, domain_half_width=2.0, n_subintervals=64)

    # 4. Native C++23 `axiom_sym.to_lean_rootsum` bridge check (§11):
    native_rootsum_check: dict[str, Any] = {"available": False}
    try:
        import axiom_sym  # type: ignore

        if hasattr(axiom_sym, "to_lean_rootsum"):
            anti_s5 = str(axiom_sym.integrate_rational_complete(axiom_sym.parse_sstr("x**2/(x**5 - x + 1)"), "x"))
            anti_s6 = str(axiom_sym.integrate_rational_complete(axiom_sym.parse_sstr("1/(x**6 + x + 1)"), "x"))
            c_s5 = axiom_sym.to_lean_rootsum("x**2/(x**5 - x + 1)", anti_s5, "cpp_bridge_s5", "x")
            c_s6 = axiom_sym.to_lean_rootsum("1/(x**6 + x + 1)", anti_s6, "cpp_bridge_s6", "x")
            assert c_s5.eligible and c_s6.eligible
            rs_src = axiom_sym.lean_rootsum_trace_prelude() + "\n" + c_s5.lean_theorem_block + "\n" + c_s6.lean_theorem_block
            rs_lean = _verify_lean4_code(rs_src)
            assert rs_lean["accepted"], f"Native C++ RootSum Lean check failed: {rs_lean}"
            native_rootsum_check = {
                "available": True,
                "axiom_git_sha": getattr(axiom_sym, "GIT_SHA", "unknown"),
                "interface_version": getattr(axiom_sym, "INTERFACE_VERSION", -1),
                "s5_ok": bool(c_s5.eligible),
                "s6_ok": bool(c_s6.eligible),
                "lean4_verified": rs_lean,
            }
    except ImportError:
        pass

    return {
        "multilayer_K1_to_K4_comparison": depth_comparison,
        "lean4_2layer_pathwise_certificates": {
            "verification": lean_2layer_res,
            "theorems": lean_cases_meta,
        },
        "adversarial_negative_controls": {
            "intergrid_spike_control": {
                "naive_8pt_grid_max_err": round(coarse8_err, 6),
                "true_dense_sup_lower": round(spike_cert_128["observed_grid_sup_lower"], 6),
                "coupled_mvt_128_certified_upper": round(spike_cert_128["coupled_mvt_zonotope_bound"], 6),
                "soundness_holds": bool(spike_cert_128["coupled_mvt_zonotope_bound"] >= spike_cert_128["observed_grid_sup_lower"]),
            },
            "opposite_sign_cancellation_control": {
                "true_dense_sup_lower": round(cancel_cert_64["observed_grid_sup_lower"], 6),
                "coupled_mvt_64_certified_upper": round(cancel_cert_64["coupled_mvt_zonotope_bound"], 6),
                "looseness_ratio": round(cancel_cert_64["coupled_mvt_looseness_ratio"], 3),
            },
        },
        "native_cpp23_rootsum_lean_bridge": native_rootsum_check,
    }


# ============================================================================
# §12: Classical Lane-Emden Polytropes, Chandrasekhar Gamma=4/3 & Horizon Entropy
# ============================================================================


def _integrate_lane_emden(n_idx: float, xi_max: float = 12.0, dt: float = 1e-3) -> dict[str, Any]:
    """Integrate `theta'' + (2/xi)*theta' + theta^n = 0` from `xi_0 = 1e-4` using exact
    series start `theta(xi_0) = 1 - xi_0^2/6 + (n/120)*xi_0^4` up to first zero `xi_1` (or `xi_max`)."""
    xi = 1e-4
    th = 1.0 - (xi * xi) / 6.0 + (n_idx / 120.0) * (xi ** 4)
    dth = -xi / 3.0 + (n_idx / 30.0) * (xi ** 3)

    def _rhs(x_v: float, t_v: float, dt_v: float) -> tuple[float, float]:
        tp = max(t_v, 0.0) ** n_idx if n_idx != int(n_idx) else (t_v ** int(n_idx) if int(n_idx) in (0, 1) else max(t_v, 0.0) ** n_idx)
        return dt_v, -tp - (2.0 / x_v) * dt_v

    xi_1 = None
    mass_dimless = None
    th_at_xi2 = None
    max_ode_res = 0.0
    n_steps = int(round((xi_max - xi) / dt))
    for _ in range(n_steps):
        k1_t, k1_d = _rhs(xi, th, dth)
        k2_t, k2_d = _rhs(xi + 0.5 * dt, th + 0.5 * dt * k1_t, dth + 0.5 * dt * k1_d)
        k3_t, k3_d = _rhs(xi + 0.5 * dt, th + 0.5 * dt * k2_t, dth + 0.5 * dt * k2_d)
        k4_t, k4_d = _rhs(xi + dt, th + dt * k3_t, dth + dt * k3_d)
        th_next = th + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        dth_next = dth + (dt / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        xi_next = xi + dt

        if xi < 2.0 <= xi_next:
            frac2 = (2.0 - xi) / dt
            th_at_xi2 = th + frac2 * (th_next - th)

        if th_next <= 0.0 and th > 0.0:
            frac = th / max(th - th_next, 1e-30)
            xi_1 = xi + frac * dt
            dth_1 = dth + frac * (dth_next - dth)
            mass_dimless = -(xi_1 * xi_1) * dth_1
            break
        xi, th, dth = xi_next, th_next, dth_next
        if 0.1 <= xi <= 3.0 and th > 0.05:
            _, ddth = _rhs(xi, th, dth)
            res = abs(ddth + (2.0 / xi) * dth + (th ** n_idx))
            max_ode_res = max(max_ode_res, res)

    return {
        "polytropic_n": n_idx,
        "adiabatic_gamma_1_plus_1_over_n": round(1.0 + 1.0 / n_idx, 6) if n_idx > 0 else "infinity",
        "first_zero_xi1": round(xi_1, 6) if xi_1 is not None else None,
        "dimensionless_mass_neg_xi1_sq_dtheta": round(mass_dimless, 6) if mass_dimless is not None else None,
        "d_ln_M_d_ln_rhoc_exponent": round(0.5 * (3.0 - n_idx), 4),
        "radial_pulsation_stability_sign_3Gamma_minus_4": (
            round(3.0 * (1.0 + 1.0 / n_idx) - 4.0, 6) if n_idx > 0 else "positive_infinite"
        ),
        "theta_at_xi_2": round(th_at_xi2, 10) if th_at_xi2 is not None else None,
        "max_ode_residual": max_ode_res,
    }


def _run_part4_stellar_and_horizon_reference() -> dict[str, Any]:
    le_n0 = _integrate_lane_emden(0.0, xi_max=5.0)
    le_n1 = _integrate_lane_emden(1.0, xi_max=5.0)
    le_n15 = _integrate_lane_emden(1.5, xi_max=6.0)
    le_n3 = _integrate_lane_emden(3.0, xi_max=10.0)
    le_n4 = _integrate_lane_emden(4.0, xi_max=20.0)

    # Analytical exact checks at `xi = 2.0` for `n = 0, 1, 5`:
    # For `n = 5` (Plummer sphere `theta_5(xi) = (1 + xi^2 / 3)^(-1/2)`), integrate across `xi = 2.0`:
    le_n5_at2 = _integrate_lane_emden(5.0, xi_max=2.5)
    exact_th5_at2 = (1.0 + 4.0 / 3.0) ** (-0.5)

    return {
        "lane_emden_polytropes": [le_n0, le_n1, le_n15, le_n3, le_n4],
        "analytical_closed_form_checks": {
            "n0_xi1_abs_err_vs_sqrt6": abs((le_n0["first_zero_xi1"] or 0.0) - math.sqrt(6.0)),
            "n1_xi1_abs_err_vs_pi": abs((le_n1["first_zero_xi1"] or 0.0) - math.pi),
            "n5_theta_at_xi2_abs_err_vs_plummer": abs((le_n5_at2["theta_at_xi_2"] or 0.0) - exact_th5_at2),
            "chandrasekhar_n3_limiting_mass_factor": le_n3["dimensionless_mass_neg_xi1_sq_dtheta"],
        },
        "critical_threshold_summary": {
            "critical_adiabatic_index_gamma_crit": "4/3",
            "critical_polytropic_index_n_crit": 3,
            "homologous_eigenfrequency_factor": "omega_0^2 propto (3 * Gamma_1 - 4)",
            "bekenstein_hawking_entropy_formula": "S_BH / k_B = A / (4 * l_P^2) = (c^3 * A) / (4 * G * hbar)",
            "scientific_boundary_note": (
                "Purely structural mathematical analogy: critical bifurcation thresholds (eta*lam = 2*(1+beta), "
                "rank walls N > d_k, and Gamma_crit = 4/3) each arise from sign change of a stability quadratic "
                "or rank operator in their own governing equations; astrophysical constants do NOT govern neural weights."
            ),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    p1 = _run_part1_dimprec2_and_spectral_decay()
    p2 = _run_part2_information_geometry()
    p3 = _run_part3_multilayer_cert2_and_rootsum()
    p4 = _run_part4_stellar_and_horizon_reference()

    out = {
        "study": "DIMPREC-2-INFOGEOM-AND-MULTILAYER-CERT-2",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "part1_dimprec2_smoothness_and_parseval": p1,
        "part2_functional_information_geometry": p2,
        "part3_multilayer_cert2_and_cpp23_rootsum": p3,
        "part4_lane_emden_and_critical_thresholds": p4,
    }
    out_path = REPO / "logs" / "research_2026_12_06b" / "dimprec2_infogeom_multilayer_and_stellar.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
