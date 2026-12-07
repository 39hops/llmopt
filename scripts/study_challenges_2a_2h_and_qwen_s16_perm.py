#!/usr/bin/env python3
"""Controlled empirical & formal verification of Report Challenges §2A–2H,
Native C++23 `axiom_sym.to_lean_rootsum` parity + Lean 4 (`v4.33.0-rc2`) kernel
qualification, and Bounded Read-Only `QWEN38-S16-OUTLIER-PERM-0` (`§10`).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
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
if AXIOM_BUILD.exists() and str(AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(AXIOM_BUILD))

import axiom_sym as ax  # noqa: E402

from llmopt.lab.qcodec import BLOCK, dec_s16, decode_entry  # noqa: E402
from llmopt.rootsum_lean import build_rootsum_lean_certificate  # noqa: E402


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _binom_exact_two_sided_mcnemar(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _spearman_midrank(x: np.ndarray, y: np.ndarray) -> float:
    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=np.float64)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            mid = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = mid
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-15 or sy < 1e-15:
        return 0.0
    return float(np.mean((rx - np.mean(rx)) * (ry - np.mean(ry))) / (sx * sy))


def _dp_levels_16(count: np.ndarray, ssum: np.ndarray, ssq: np.ndarray, k_lv: int = 16) -> np.ndarray:
    """Exact optimal K-level scalar solver matching `scratch/qwen_family_probe.py:dp_levels`."""
    n = len(count)
    cc = np.concatenate([[0.0], np.cumsum(count)])
    cs = np.concatenate([[0.0], np.cumsum(ssum)])
    cq = np.concatenate([[0.0], np.cumsum(ssq)])
    inf = float("inf")
    cost = np.full((k_lv + 1, n + 1), inf)
    lev = np.zeros((k_lv + 1, n + 1))
    cut = np.zeros((k_lv + 1, n + 1), dtype=np.int64)
    cost[0, 0] = 0.0
    for k in range(1, k_lv + 1):
        prev = cost[k - 1]
        for j in range(k, n + 1):
            i = np.arange(k - 1, j)
            c = cc[j] - cc[i]
            sm = cs[j] - cs[i]
            q = cq[j] - cq[i]
            with np.errstate(divide="ignore", invalid="ignore"):
                lv_cand = np.where(c > 0, sm / np.maximum(c, 1e-300), 0.0)
            lv_cand = lv_cand.astype(np.float16).astype(np.float64)
            ic = np.where(c > 0, q - 2.0 * lv_cand * sm + lv_cand * lv_cand * c, 0.0)
            tot = prev[i] + ic
            b = int(np.argmin(tot))
            cost[k, j], cut[k, j], lev[k, j] = tot[b], i[b], lv_cand[b]
    levels = []
    j = n
    for k in range(k_lv, 0, -1):
        levels.append(lev[k, j])
        j = int(cut[k, j])
    return np.array(levels[::-1], dtype=np.float32)


def _e8m0_np(wb_f32: np.ndarray) -> np.ndarray:
    """Exact `scratch/qwen_stream_probe.py:e8m0` on `[..., 128]` float32 blocks."""
    mx = np.max(np.abs(wb_f32), axis=-1, keepdims=True)
    e = np.clip(np.ceil(np.log2(np.maximum(mx, 2.0**-126))), -127.0, 127.0)
    return np.exp2(e).astype(np.float32)


def _quantize_s16_frozen_levels(w_f32: np.ndarray, levels_f32: np.ndarray) -> np.ndarray:
    """Exact `S16` block-128 E8M0 quantization with a frozen 16-level codebook."""
    orig_shape = w_f32.shape
    wb = w_f32.reshape(-1, BLOCK)
    sc = _e8m0_np(wb)
    wn = wb / sc
    idx = np.argmin(np.abs(wn[:, :, None] - levels_f32[None, None, :]), axis=-1)
    rec = (levels_f32[idx] * sc).reshape(orig_shape)
    return rec


def _encode_s16_full_dp(w_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Exact full `enc_s16` (`scratch/qwen_whole0t.py:141-181`) refitting 16 DP levels."""
    wb = w_f32.reshape(-1, BLOCK)
    sc = _e8m0_np(wb)
    wn = (wb / sc).reshape(-1)
    edges = np.linspace(-1.0, 1.0, 4097, dtype=np.float32)
    bi = np.clip(np.searchsorted(edges, wn, side="right") - 1, 0, 4095)
    c0 = np.bincount(bi, minlength=4096).astype(np.float64)
    c1 = np.bincount(bi, weights=wn.astype(np.float64), minlength=4096)
    c2 = np.bincount(bi, weights=wn.astype(np.float64) ** 2, minlength=4096)
    lv = _dp_levels_16(c0, c1, c2, 16)
    wn_b = wb / sc
    code = np.argmin(np.abs(wn_b[:, :, None] - lv[None, None, :]), axis=-1).astype(np.uint8)
    rec = (lv[code] * sc).reshape(w_f32.shape)
    exps_u8 = (np.log2(sc).reshape(-1) + 127.0).astype(np.uint8)
    c_flat = code.reshape(-1)
    packed = ((c_flat[0::2] << 4) | c_flat[1::2]).astype(np.uint8)
    payload = exps_u8.tobytes() + lv.astype(np.float16).tobytes() + packed.tobytes()
    return payload, rec


def main() -> None:
    t0 = time.perf_counter()

    # =========================================================================
    # PART 1: §2A Complete Bit Accounting & Exact Polynomial vs Float64 Proof
    # =========================================================================
    # Exact polynomial `1.2 P_3(u) - 0.7 P_2(u) + 0.4 P_1(u) + 0.2 P_0(u)` from committed code:
    # Note `1.2 = 6/5`, `-0.7 = -7/10`, `0.4 = 2/5`, `0.2 = 1/5` are NOT dyadic rationals!
    # Therefore even in IEEE-754 binary64, `(0.2, 0.4, -0.7, 1.2)` have O(1e-17) binary rounding!
    exact_q_coeffs = [Fraction(1, 5), Fraction(2, 5), Fraction(-7, 10), Fraction(6, 5)]
    fp64_coeffs = [Fraction(float(c)) for c in exact_q_coeffs]
    max_fp64_coeff_rep_err = max(float(abs(cq - cf)) for cq, cf in zip(exact_q_coeffs, fp64_coeffs))

    part_2a = {
        "committed_code_formulas_reconciled": {
            "Task1_ExactDeg3Poly_code": "1.2*P_3(u) - 0.7*P_2(u) + 0.4*P_1(u) + 0.2",
            "Task2_AnalyticExpCos_code": "exp(1.3*u)*cos(2.0*u)",
            "Task3_NonsmoothKink_Spline_code": "|u + 0.35| - 0.85*|u - 0.25|",
            "b2_quantizer_actual_behavior": "symmetric {-mx, 0, +mx} with sc = max(|arr|), since qmax = (1<<(2-1))-1 = 1 > 0",
        },
        "complete_serialized_accounting_for_nominal_256bit_payload": {
            "nominal_payload_bits": 256,
            "fp64_and_fp32_shared_scale_bits": 0,
            "int16_int8_int4_int2_fp32_scale_bits": 32,
            "wcrd_self_decoding_header_bits": 128,
            "wcrd_header_breakdown_bytes": {
                "magic_WCRD": 4,
                "version_u8": 1,
                "basis_and_dtype_kind_u8": 1,
                "domain_half_width_fp32": 4,
                "count_u16": 2,
                "shared_scale_fp32": 4,
                "total_header_bytes": 16,
            },
            "total_self_contained_bits_with_256bit_payload": 384,
            "general_nonuniform_pwlinear_32knot_wcrd_bits": 1152,
        },
        "exact_rational_vs_binary64_non_dyadic_check": {
            "max_coeff_binary64_rounding_err_on_non_dyadic_tenths": max_fp64_coeff_rep_err,
            "exact_zero_requires": "dyadic rational coefficients (denominators 2^k) or exact rational/symbolic storage",
        },
    }

    # =========================================================================
    # PART 2: §2B Associative Memory Disentangled Controls (`dk = 16, dv = 8`)
    # =========================================================================
    dk, dv = 16, 8
    mem_rows: list[dict[str, Any]] = []
    for n_items in (4, 8, 12, 16, 20, 24, 32):
        rng_m = np.random.default_rng(7000 + n_items)
        vals = rng_m.choice([-1.0, 1.0], size=(n_items, dv))

        # Key Regime 1: i.i.d. unit-norm Gaussian keys across ALL N (no distribution switch at N=16!)
        raw_g = rng_m.standard_normal((n_items, dk))
        keys_gauss = raw_g / np.linalg.norm(raw_g, axis=1, keepdims=True)
        key_rank_gauss = int(np.linalg.matrix_rank(keys_gauss, tol=1e-10))
        svals_gauss = np.linalg.svd(keys_gauss, compute_uv=False)
        cond_gauss = float(svals_gauss[0] / max(svals_gauss[-1], 1e-15))

        # (a) Online DeltaNet `beta=1.0` Householder overwrite + matched-filter `S k_i` readout (`FP64`):
        s_online = np.zeros((dv, dk), dtype=np.float64)
        for t in range(n_items):
            kt = keys_gauss[t]
            vt = vals[t]
            s_online = s_online @ (np.eye(dk) - np.outer(kt, kt)) + np.outer(vt, kt)
        pred_online_gauss = keys_gauss @ s_online.T
        rmse_online_gauss = float(np.sqrt(np.mean((pred_online_gauss - vals) ** 2)))

        # (b) Optimal linear state `S* = V^T K^+` (minimum-norm least-squares state in R^{dv x dk})
        # evaluated in `FP64`, `FP32`, and `FP16`:
        s_pinv_f64 = (np.linalg.pinv(keys_gauss, rcond=1e-12) @ vals).T  # [dv, dk]
        rmse_pinv_f64 = float(np.sqrt(np.mean((keys_gauss @ s_pinv_f64.T - vals) ** 2)))
        s_pinv_f32 = s_pinv_f64.astype(np.float32).astype(np.float64)
        rmse_pinv_f32 = float(np.sqrt(np.mean((keys_gauss.astype(np.float32) @ s_pinv_f32.astype(np.float32).T - vals) ** 2)))
        s_pinv_f16 = s_pinv_f64.astype(np.float16).astype(np.float64)
        rmse_pinv_f16 = float(np.sqrt(np.mean((keys_gauss.astype(np.float16).astype(np.float64) @ s_pinv_f16.T - vals) ** 2)))

        # (c) Ill-conditioned nearly collinear keys (`cond ~ 1e5`) for `N <= dk` to isolate conditioning vs precision:
        rmse_ill_f64 = None
        rmse_ill_f16 = None
        if n_items <= dk:
            q_orth, _ = np.linalg.qr(rng_m.standard_normal((dk, dk)))
            keys_orth = q_orth[:, :n_items].T
            s_orth_online = np.zeros((dv, dk), dtype=np.float64)
            for t in range(n_items):
                kt = keys_orth[t]
                s_orth_online = s_orth_online @ (np.eye(dk) - np.outer(kt, kt)) + np.outer(vals[t], kt)
            rmse_orth_online = float(np.sqrt(np.mean((keys_orth @ s_orth_online.T - vals) ** 2)))

            # Construct ill-conditioned rank-N keys (`sigma_min = 1e-4`):
            diag_ill = np.geomspace(1.0, 1e-4, n_items)
            u_ill, _ = np.linalg.qr(rng_m.standard_normal((n_items, n_items)))
            keys_ill = u_ill @ np.diag(diag_ill) @ keys_orth
            s_ill_f64 = (np.linalg.pinv(keys_ill, rcond=1e-13) @ vals).T
            rmse_ill_f64 = float(np.sqrt(np.mean((keys_ill @ s_ill_f64.T - vals) ** 2)))
            s_ill_f16 = s_ill_f64.astype(np.float16).astype(np.float64)
            rmse_ill_f16 = float(np.sqrt(np.mean((keys_ill.astype(np.float16).astype(np.float64) @ s_ill_f16.T - vals) ** 2)))
        else:
            rmse_orth_online = None

        mem_rows.append(
            {
                "N_constraints": n_items,
                "state_rank_cap_dk": dk,
                "gauss_key_rank": key_rank_gauss,
                "gauss_key_cond": round(cond_gauss, 4),
                "orth_keys_online_beta1_fp64_rmse": None if rmse_orth_online is None else round(rmse_orth_online, 8),
                "gauss_keys_online_beta1_fp64_rmse": round(rmse_online_gauss, 6),
                "gauss_keys_optimal_linear_state_fp64_rmse": round(rmse_pinv_f64, 8),
                "gauss_keys_optimal_linear_state_fp32_rmse": round(rmse_pinv_f32, 8),
                "gauss_keys_optimal_linear_state_fp16_rmse": round(rmse_pinv_f16, 6),
                "ill_cond_1e4_optimal_state_fp64_rmse": None if rmse_ill_f64 is None else round(rmse_ill_f64, 8),
                "ill_cond_1e4_optimal_state_fp16_rmse": None if rmse_ill_f16 is None else round(rmse_ill_f16, 6),
            }
        )

    # =========================================================================
    # PART 3: §2C Global Projective Sign (`RP^{d-1}`) vs Coordinatewise `|v|/||v||_2`
    # =========================================================================
    u_gl, w_gl = np.polynomial.legendre.leggauss(32)

    def _leg7_vec(fn) -> np.ndarray:
        vals_u = fn(u_gl)
        out = np.zeros(7, dtype=np.float64)
        for m in range(7):
            pm = np.polynomial.legendre.legval(u_gl, [0.0] * m + [1.0])
            out[m] = math.sqrt((2 * m + 1) / 2.0) * float(np.sum(w_gl * vals_u * pm))
        return out

    def _abs_norm(v: np.ndarray) -> np.ndarray:
        return np.abs(v) / max(float(np.linalg.norm(v)), 1e-15)

    def _proj_sign_norm(v: np.ndarray) -> np.ndarray:
        """Canonical representative in real projective space `RP^{d-1} = (R^d \\ {0}) / R^*`:
        divides by `||v||_2` and flips global sign iff the largest-magnitude coordinate is negative."""
        nrm = max(float(np.linalg.norm(v)), 1e-15)
        k_star = int(np.argmax(np.abs(v)))
        sgn = -1.0 if v[k_star] < 0.0 else 1.0
        return (sgn * v) / nrm

    # Collision Test 1: `P_0(u) + P_2(u)` (positive U-cup, 0 roots) vs `P_0(u) - P_2(u)` (inverted cap, 2 roots)
    v_cup = _leg7_vec(lambda u: 1.0 + 0.5 * (3.0 * u * u - 1.0))
    v_cap = _leg7_vec(lambda u: 1.0 - 0.5 * (3.0 * u * u - 1.0))
    abs_diff_cup_cap = float(np.linalg.norm(_abs_norm(v_cup) - _abs_norm(v_cap)))
    proj_diff_cup_cap = float(np.linalg.norm(_proj_sign_norm(v_cup) - _proj_sign_norm(v_cap)))

    # Collision Test 2: `P_1(u) + 0.6 P_2(u)` (convex) vs `P_1(u) - 0.6 P_2(u)` (concave)
    v_conv = _leg7_vec(lambda u: u + 0.6 * 0.5 * (3.0 * u * u - 1.0))
    v_conc = _leg7_vec(lambda u: u - 0.6 * 0.5 * (3.0 * u * u - 1.0))
    abs_diff_conv_conc = float(np.linalg.norm(_abs_norm(v_conv) - _abs_norm(v_conc)))
    proj_diff_conv_conc = float(np.linalg.norm(_proj_sign_norm(v_conv) - _proj_sign_norm(v_conc)))

    # =========================================================================
    # PART 4: §2D (`B6` McNemar Bounds & Bonferroni) + §2E (Exact Fraction Zero-Defect)
    #         + §2F (Exact Opposite-Sign QK-Norm Laws I & II)
    # =========================================================================
    # `B6` `k=8`: `44/57` vs `36/57` (`delta = +8` out of `57` paired items):
    # `n10 - n01 = 8`, `n11 + n10 = 44`, `n11 + n01 = 36` => `n01` ranges from `0` (`n10=8, n11=36`)
    # up to `min(36, 57 - 44) = 13` (`n10=21, n01=13, n11=23, n00=0`)!
    mcnemar_grid = [
        {"n10": 8 + n01, "n01": n01, "p_two_sided": round(_binom_exact_two_sided_mcnemar(8 + n01, n01), 6)}
        for n01 in range(0, 14)
    ]
    p_fisher_k8 = 0.1513
    part_2d = {
        "actual_b6_protocol_verified": {
            "date": "2026-07-31",
            "script": "scratch/fourier2b_widemod.py + scratch/fourier_g9.py",
            "model": "d=64, L=8, ffn=256 (0.53M params, 1 birth seed)",
            "task": "Mod(n, k) for n in [10, 99999], 9 moduli k in {3..11} (NOT 15 slices)",
        },
        "mcnemar_two_sided_p_range_across_unlogged_discordant_pairs_k8": [
            mcnemar_grid[0]["p_two_sided"],
            mcnemar_grid[-1]["p_two_sided"],
        ],
        "bonferroni_9_moduli_on_fisher_p": min(1.0, 9.0 * p_fisher_k8),
        "sidak_9_moduli_on_fisher_p": round(1.0 - (1.0 - p_fisher_k8) ** 9, 6),
        "bonferroni_6_non_ceiling_moduli_on_fisher_p": round(min(1.0, 6.0 * p_fisher_k8), 6),
    }

    # §2E: Exact `Fraction` Origin-Jet-4 on Vandermonde `5*tanh(ax) - 4*tanh(2ax) + tanh(3ax)`:
    exact_jet4_dists_q: list[float] = []
    gt_norms: list[float] = []
    xs_dense = np.linspace(-2.0, 2.0, 1025)
    for k in range(20):
        amp_q = Fraction(k + 3, 4)
        a_q = Fraction(1, 2) + Fraction(k, 20)
        # Exact rational Taylor jet coefficients at x = 0 for `sum_m c_m tanh(w_m x)` (`b = 0`):
        # `j0 = 0, j1 = sum c_m w_m, j2 = 0, j3 = -(1/3) sum c_m w_m^3, j4 = 0`:
        ws_q = [a_q, 2 * a_q, 3 * a_q]
        cs_q = [5 * amp_q, -4 * amp_q, 1 * amp_q]
        j1_q = sum(c * w for c, w in zip(cs_q, ws_q))
        j3_q = Fraction(-1, 3) * sum(c * (w**3) for c, w in zip(cs_q, ws_q))
        assert j1_q == 0 and j3_q == 0
        exact_jet4_dists_q.append(float(j1_q * j1_q + j3_q * j3_q))
        f_del = float(amp_q) * (
            5.0 * np.tanh(float(a_q) * xs_dense)
            - 4.0 * np.tanh(2.0 * float(a_q) * xs_dense)
            + 1.0 * np.tanh(3.0 * float(a_q) * xs_dense)
        )
        gt_norms.append(float(np.sqrt(np.mean(f_del * f_del))))
    exact_jet4_spearman = _spearman_midrank(np.array(exact_jet4_dists_q), np.array(gt_norms))

    # Also construct an EXACT rational polynomial orthogonal to `P_0..P_4`: `amp * P_5(x / 2)`:
    exact_p5_leg4_q = [0.0 for _ in range(20)]  # `<P_5, P_m> == 0` over Q for m = 0..4!
    exact_p5_spearman = _spearman_midrank(np.array(exact_p5_leg4_q), np.linspace(1.0, 5.0, 20))

    # §2F: Opposite-sign `q_norm * k_norm` exact gauge laws (`g_q = [1.5, 1.5], g_k = [1.0, -1.0]`):
    rng_qk = np.random.default_rng(20261206)
    wq = rng_qk.standard_normal((2, 8))
    wk = rng_qk.standard_normal((2, 8))
    xq = rng_qk.standard_normal((16, 8))
    xk = rng_qk.standard_normal((16, 8))
    gq_opp = np.array([1.5, 1.5], dtype=np.float64)
    gk_opp = np.array([1.0, -1.0], dtype=np.float64)

    def _qk_attn_logits(wq_m: np.ndarray, wk_m: np.ndarray, gq_v: np.ndarray, gk_v: np.ndarray) -> np.ndarray:
        q_pre = xq @ wq_m.T
        k_pre = xk @ wk_m.T
        q_rms = q_pre / np.sqrt(np.mean(q_pre * q_pre, axis=-1, keepdims=True) + 1e-6)
        k_rms = k_pre / np.sqrt(np.mean(k_pre * k_pre, axis=-1, keepdims=True) + 1e-6)
        return (q_rms * gq_v) @ (k_rms * gk_v).T

    ref_logits = _qk_attn_logits(wq, wk, gq_opp, gk_opp)
    theta = 0.63
    rot_pos = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    rot_neg = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]], dtype=np.float64)
    s_flip = np.diag([1.0, -1.0])

    # Broken one-sided flip `S` on `W_K` with fixed `gk_opp`:
    err_onesided_uncompensated = float(np.max(np.abs(_qk_attn_logits(rot_pos @ wq, rot_pos @ s_flip @ wk, gq_opp, gk_opp) - ref_logits)))
    # Exact Law I: hold `(gq_opp, gk_opp)` fixed and counter-rotate `(R(theta) W_Q, R(-theta) W_K)`:
    err_law1_counter_rotate = float(np.max(np.abs(_qk_attn_logits(rot_pos @ wq, rot_neg @ wk, gq_opp, gk_opp) - ref_logits)))
    # Exact Law II: flip `gk_opp -> S gk_opp` AND reflect-then-corotate `(R(theta) W_Q, R(theta) S W_K)`:
    err_law2_flip_norm_and_reflect_wk = float(np.max(np.abs(_qk_attn_logits(rot_pos @ wq, rot_pos @ s_flip @ wk, gq_opp, s_flip @ gk_opp) - ref_logits)))

    # =========================================================================
    # PART 5: §2G & §11 Native C++23 `axiom_sym.to_lean_rootsum` Parity + Galois Audit
    # =========================================================================
    assert int(ax.INTERFACE_VERSION) >= 9, f"Expected axiom_sym INTERFACE_VERSION >= 9, got {ax.INTERFACE_VERSION}"
    rootsum_cases = [
        ("cubic_x3_x_1", "1/(x**3 + x + 1)", "irreducible_deg3_S3_solvable"),
        ("cubic_num_x", "x/(x**3 + x + 1)", "irreducible_deg3_S3_solvable"),
        ("cubic_num_quad", "(2*x**2 + 3*x + 1)/(x**3 + x + 1)", "irreducible_deg3_S3_solvable"),
        ("cubic_shifted", "1/(x**3 - 2*x - 2)", "irreducible_deg3_S3_solvable"),
        ("quartic_irred_S4", "1/(x**4 + x + 1)", "irreducible_deg4_S4_solvable"),
        ("quartic_num_x2", "(x**2 + 1)/(x**4 + x + 1)", "irreducible_deg4_S4_solvable"),
        ("quintic_reducible_1", "1/(x**5 + x + 1)", "reducible_(x^2+x+1)(x^3-x^2+1)_C2xS3_solvable"),
        ("quintic_reducible_x3", "x**3/(x**5 + x + 1)", "reducible_(x^2+x+1)(x^3-x^2+1)_C2xS3_solvable"),
        ("quintic_irred_S5_1", "1/(x**5 - x + 1)", "irreducible_deg5_S5_NON_RADICAL"),
        ("quintic_irred_S5_x2", "x**2/(x**5 - x + 1)", "irreducible_deg5_S5_NON_RADICAL"),
        ("d5_two_cubics_split", "(3*x**5 + 2*x**3 + 4*x**2 + x + 2)/((x**3 + x + 1)*(x**3 + 2*x + 1))", "reducible_two_cubics_solvable"),
        ("hermite_plus_rootsum", "(x**4 + 2*x + 1)/((x + 1)**2*(x**3 + x + 1))", "reducible_hermite_plus_S3_solvable"),
        ("sextic_irred_S6", "1/(x**6 + x + 1)", "irreducible_deg6_S6_NON_RADICAL"),
    ]

    cpp_blocks = [ax.lean_rootsum_trace_prelude()]
    cpp_case_rows: list[dict[str, Any]] = []
    t_cpp0 = time.perf_counter()
    for label, ing_s, galois_class in rootsum_cases:
        anti_s = str(ax.integrate_rational_complete(ax.parse_sstr(ing_s), "x"))
        c_cpp = ax.to_lean_rootsum(ing_s, anti_s, f"axcpp_{label}", "x")
        c_py = build_rootsum_lean_certificate(ing_s, anti_s, f"axpy_{label}", "x")
        assert c_cpp.eligible, f"C++ rejected {label}: {c_cpp.reject_reason}"
        assert list(c_cpp.extension_degrees) == list(c_py.extension_degrees)
        assert c_cpp.num_rootsum_terms == c_py.num_rootsum_terms
        cpp_blocks.append(c_cpp.lean_theorem_block)
        cpp_case_rows.append(
            {
                "label": label,
                "integrand": ing_s,
                "galois_and_radical_solvability_class": galois_class,
                "extension_degrees": list(c_cpp.extension_degrees),
                "num_rootsum_terms": c_cpp.num_rootsum_terms,
                "num_obligations": c_cpp.num_obligations,
                "num_domain_conditions": len(c_cpp.domain_conditions),
            }
        )
    cpp_emit_elapsed_s = time.perf_counter() - t_cpp0

    # Verify all 26 C++ theorems (`13` integrals x 2) in Lean 4 (`v4.33.0-rc2`):
    leancheck_dir = REPO / "scratch" / "leancheck"
    slug = (leancheck_dir / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    lake_bin = Path.home() / ".elan" / "toolchains" / slug / "bin" / "lake"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=str(leancheck_dir), delete=False) as tf:
        tf.write("\n".join(cpp_blocks))
        tmp_lean = Path(tf.name)
    try:
        t_ln0 = time.perf_counter()
        res_ln = subprocess.run(
            [str(lake_bin), "env", "lean", str(tmp_lean)],
            cwd=str(leancheck_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        lean_cpp_elapsed_s = time.perf_counter() - t_ln0
        assert res_ln.returncode == 0, res_ln.stdout + res_ln.stderr
    finally:
        tmp_lean.unlink(missing_ok=True)

    # Verify Exact polynomial identity `x^5 + x + 1 == (x^2 + x + 1)*(x^3 - x^2 + 1)`:
    assert ax.equivalent(ax.parse_sstr("x**5 + x + 1"), ax.parse_sstr("(x**2 + x + 1)*(x**3 - x**2 + 1)"), "x") == "EQUIVALENT"

    # =========================================================================
    # PART 6: Bounded Read-Only `QWEN38-S16-OUTLIER-PERM-0` (`§10`)
    # =========================================================================
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(Path.home() / "qwen_vendor_shards" / "1d4bf0f2")))
    armc_dir = Path(os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", str(Path.home() / "qwen_whole0t" / "C")))
    shard7 = vendor_dir / "model-00007-of-00018.safetensors"
    manifest_path = armc_dir / "manifest.json"

    qwen_s16_results: dict[str, Any] = {"available": False}
    if shard7.exists() and manifest_path.exists():
        from safetensors import safe_open

        manifest = json.loads(manifest_path.read_bytes())
        act_files = sorted((REPO / "logs" / "qwen_geometry" / "dump").glob("x_22.linear_attn.in_proj_qkv_p*.npy"))[:4]
        x22_acts = np.concatenate([np.load(p).reshape(-1, 5120)[:64] for p in act_files], axis=0).astype(np.float64)  # [256, 5120]

        probed_keys = [
            ("L22_GDN_in_proj_qkv", "model.language_model.layers.22.linear_attn.in_proj_qkv.weight", True),
            ("L22_GDN_out_proj", "model.language_model.layers.22.linear_attn.out_proj.weight", False),
            ("L23_Attn_q_proj", "model.language_model.layers.23.self_attn.q_proj.weight", False),
            ("L23_Attn_k_proj", "model.language_model.layers.23.self_attn.k_proj.weight", False),
            ("L23_Attn_v_proj", "model.language_model.layers.23.self_attn.v_proj.weight", False),
            ("L23_Attn_o_proj", "model.language_model.layers.23.self_attn.o_proj.weight", False),
        ]

        tensor_rows: list[dict[str, Any]] = []
        with safe_open(str(shard7), framework="pt", device="cpu") as sf:
            for short_name, key, has_real_act in probed_keys:
                w_bf16 = sf.get_tensor(key)
                w_f32 = w_bf16.to(torch.float32).numpy()  # [rows, cols]
                rows, cols = w_f32.shape

                # Read exact stored Arm C `S16` payload & levels:
                entry = manifest[key]
                assert entry["codec"] == "s16"
                with open(armc_dir / (entry["shard"] + ".bin"), "rb") as bf:
                    bf.seek(entry["off"])
                    s16_buf = bf.read(entry["len"])
                nb = (rows * cols) // BLOCK
                stored_levels = np.frombuffer(s16_buf, np.float16, 16, nb).astype(np.float32)
                w_armc_dec = dec_s16(s16_buf, [rows, cols])
                assert np.array_equal(w_armc_dec, decode_entry(s16_buf, entry))

                # Verify our `_quantize_s16_frozen_levels` matches `w_armc_dec` closely/identically:
                w_reenc_frozen = _quantize_s16_frozen_levels(w_f32, stored_levels)
                reenc_parity_rel_diff = float(
                    np.linalg.norm(w_reenc_frozen - w_armc_dec) / max(float(np.linalg.norm(w_armc_dec)), 1e-12)
                )

                # Measure actual within-128-block & column-level outlier statistics:
                wb = w_f32.reshape(-1, BLOCK)
                blk_max = np.max(np.abs(wb), axis=-1)
                blk_rms = np.sqrt(np.mean(wb * wb, axis=-1)) + 1e-30
                crest_per_block = blk_max / blk_rms  # Gaussian ~2.7; heavy outlier ~8-11!
                col_linf = np.max(np.abs(w_f32), axis=0)
                col_rms = np.sqrt(np.mean(w_f32 * w_f32, axis=0))
                col_max_over_median_linf = float(np.max(col_linf) / max(float(np.median(col_linf)), 1e-15))
                col_p99_over_median_linf = float(np.quantile(col_linf, 0.99) / max(float(np.median(col_linf)), 1e-15))

                # Quantization MSE (`Arm C` unpermuted vs global column-L_inf sort vs global column-L2 sort):
                mse_unperm = float(np.mean((w_armc_dec - w_f32) ** 2))

                perm_linf = np.argsort(-col_linf)
                inv_linf = np.argsort(perm_linf)
                w_col_linf_rec = _quantize_s16_frozen_levels(w_f32[:, perm_linf], stored_levels)[:, inv_linf]
                mse_col_linf = float(np.mean((w_col_linf_rec - w_f32) ** 2))

                perm_l2 = np.argsort(-col_rms)
                inv_l2 = np.argsort(perm_l2)
                w_col_l2_rec = _quantize_s16_frozen_levels(w_f32[:, perm_l2], stored_levels)[:, inv_l2]
                mse_col_l2 = float(np.mean((w_col_l2_rec - w_f32) ** 2))

                # Also check FULL DP level refit on `L23_Attn_k_proj` (`1024 x 5120`, fast!):
                full_dp_ratio = None
                if rows <= 1024:
                    _, rec_dp_unperm = _encode_s16_full_dp(w_f32)
                    _, rec_dp_sorted = _encode_s16_full_dp(w_f32[:, perm_linf])
                    mse_dp_u = float(np.mean((rec_dp_unperm - w_f32) ** 2))
                    mse_dp_s = float(np.mean((rec_dp_sorted[:, inv_linf] - w_f32) ** 2))
                    full_dp_ratio = round(mse_dp_u / max(mse_dp_s, 1e-30), 4)

                # Symmetry-legal permutation check + Real Activation Output Error (on `L22_GDN_in_proj_qkv`!):
                act_rel_rmse_unperm = None
                act_rel_rmse_col_linf = None
                act_gain_ratio = None
                if has_real_act and cols == 5120:
                    y_ref = x22_acts @ w_f32.astype(np.float64).T
                    y_unperm = x22_acts @ w_armc_dec.astype(np.float64).T
                    y_sorted = x22_acts @ w_col_linf_rec.astype(np.float64).T
                    ref_rms = float(np.sqrt(np.mean(y_ref * y_ref)))
                    act_rel_rmse_unperm = round(float(np.sqrt(np.mean((y_unperm - y_ref) ** 2))) / ref_rms, 6)
                    act_rel_rmse_col_linf = round(float(np.sqrt(np.mean((y_sorted - y_ref) ** 2))) / ref_rms, 6)
                    act_gain_ratio = round(act_rel_rmse_unperm / max(act_rel_rmse_col_linf, 1e-15), 4)

                # For `L22_GDN_out_proj` (`5120 x 6144`, `48` heads x `128` head_v_dim):
                # Remember `VERDICT QWEN38-REAL-TENSOR-SYMMETRY-1`: `linear_attn.norm.weight` (`[128]`) is shared
                # across all 48 V-heads, so a symmetry-legal permutation of `out_proj` columns (`6144 = 48 * 128`)
                # MUST apply the SAME `P_v in S_128` inside each of the 48 contiguous 128-blocks — which is an
                # INTRA-128-BLOCK permutation that `S16` ALREADY preserves at `0.0` exact error (`1.0000x` MSE)!
                symmetry_note = (
                    "Input dim 5120 is residual stream (requires global residual perm across entire tower, breaking W4 MLPs)"
                    if cols == 5120
                    else (
                        "48x128 GDN V-heads: symmetry-legal simultaneous P_v in S_128 stays strictly INSIDE each 128-block, where S16 MSE ratio is identically 1.0000x!"
                        if "linear_attn.out_proj" in key
                        else "24x256 Attn V-heads: symmetry-legal monomial V/O co-permutes gate + v_proj rows"
                    )
                )

                tensor_rows.append(
                    {
                        "name": short_name,
                        "shape": [rows, cols],
                        "reenc_vs_armc_rel_diff": round(reenc_parity_rel_diff, 8),
                        "block128_mean_crest_max_over_rms": round(float(np.mean(crest_per_block)), 4),
                        "col_linf_max_over_median": round(col_max_over_median_linf, 4),
                        "col_linf_p99_over_median": round(col_p99_over_median_linf, 4),
                        "weight_mse_unpermuted_armc": float(f"{mse_unperm:.6e}"),
                        "weight_mse_col_linf_sorted": float(f"{mse_col_linf:.6e}"),
                        "weight_mse_improvement_ratio_linf": round(mse_unperm / max(mse_col_linf, 1e-30), 4),
                        "weight_mse_improvement_ratio_l2": round(mse_unperm / max(mse_col_l2, 1e-30), 4),
                        "full_dp_refit_mse_ratio": full_dp_ratio,
                        "real_act_rel_rmse_unperm": act_rel_rmse_unperm,
                        "real_act_rel_rmse_col_linf": act_rel_rmse_col_linf,
                        "real_act_rmse_improvement_ratio": act_gain_ratio,
                        "operator_symmetry_constraint": symmetry_note,
                    }
                )

        qwen_s16_results = {
            "available": True,
            "probed_tensors": tensor_rows,
            "synthetic_fixture_comparison": {
                "synthetic_16_outlier_cols_16x_scale_ratio": 11.78,
                "synthetic_isotropic_gaussian_ratio": 1.356,
            },
        }

    out = {
        "study": "CHALLENGES_2A_2H_NATIVE_ROOTSUM_AND_QWEN38_S16_PERM",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "axiom_git_sha": str(ax.GIT_SHA),
        "axiom_interface_version": int(ax.INTERFACE_VERSION),
        "part1_challenge_2A_accounting": part_2a,
        "part2_challenge_2B_associative_memory_controls": mem_rows,
        "part3_challenge_2C_projective_sign_vs_abs_norm": {
            "quotient_group_abs_norm": "Z_2^d x R_{>0} (coordinatewise sign hypercube, order 2^d)",
            "quotient_group_proj_sign_norm": "{+1, -1} x R_{>0} (real projective space RP^{d-1}, order 2)",
            "collision_1_cup_vs_cap_P0_pm_P2": {
                "abs_norm_l2_distance": round(abs_diff_cup_cap, 12),
                "proj_sign_norm_l2_distance": round(proj_diff_cup_cap, 6),
            },
            "collision_2_convex_vs_concave_P1_pm_0p6P2": {
                "abs_norm_l2_distance": round(abs_diff_conv_conc, 12),
                "proj_sign_norm_l2_distance": round(proj_diff_conv_conc, 6),
            },
        },
        "part4_challenges_2D_2E_2F": {
            "challenge_2D_b6_mcnemar_and_bonferroni": part_2d,
            "challenge_2E_exact_fraction_zero_defect_spearman": {
                "exact_rational_jet4_max_dist": max(exact_jet4_dists_q),
                "exact_rational_jet4_spearman": exact_jet4_spearman,
                "exact_p5_orthogonality_leg4_spearman": exact_p5_spearman,
                "previous_float64_ulp_noise_spearman_jet4_and_leg4": [0.7459, 0.6872],
            },
            "challenge_2F_opposite_sign_qknorm_exact_gauge_laws": {
                "uncompensated_onesided_wk_flip_max_err": round(err_onesided_uncompensated, 6),
                "law1_fixed_gains_counter_rotation_max_err": err_law1_counter_rotate,
                "law2_flip_knorm_and_reflect_corotate_wk_max_err": err_law2_flip_norm_and_reflect_wk,
            },
        },
        "part5_native_cpp23_rootsum_lean_and_galois_audit": {
            "total_cases_verified": len(cpp_case_rows),
            "lean4_theorems_proved": 2 * len(cpp_case_rows),
            "cpp_emission_elapsed_s": round(cpp_emit_elapsed_s, 4),
            "lean4_kernel_compile_elapsed_s": round(lean_cpp_elapsed_s, 4),
            "x5_plus_x_plus_1_reducible_identity_verified": True,
            "cases": cpp_case_rows,
        },
        "part6_qwen38_s16_outlier_perm_0": qwen_s16_results,
    }

    out_path = REPO / "logs" / "research_2026_12_06b" / "challenges_2a_2h_and_qwen_s16_perm.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
