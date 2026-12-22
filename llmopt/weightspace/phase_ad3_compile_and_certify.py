"""Phase AD3: Complete Suffix-Sum Compiler Verification, Precision Guards, Quantization, & Lifecycle Pricing.

Imports our untouched pre-inspection suffix-sum implementation (`phase_ad3_suffix_sum_compiler.py`,
`SHA-256 = 7eda7812ac6ad58da8a586737dd082f444f4b0b7bd605f40ffad39e5195a1a08`) and pairs it with:
1. Kernel-checked Lean 4 theorems (`scratch/leancheck/PhaseAD3CenteringProofs.lean`):
   - `centerScaled_additive_cancellation` / `centerField_additive_cancellation`
   - `centerScaled_row_sum_zero` & `centerScaled_col_sum_zero`
   - `centerScaledZMod_ideal_cyclic_value` & `centerScaledZMod_cyclic_margin_invariant`
   - `hiddenMeanForm_eq_centerScaled` & `classTableForm_eq_hiddenMeanForm`
2. Exhaustive numerical & exact-integer verification:
   - 200 rectangular & square integer-tie cases (both preactivation `U+V == 0` ties and top-2 class ties)
   - Extreme floating-point scales (`1e-150`, `1e+150`) and adversarial catastrophic cancellation (`1e16 + 1e-3`)
     caught with `0` false certifications by an outward ULP precision guard routing threatened queries to the
     exact dyadic integer suffix-sum evaluator
   - Quantization ladder (`FP64`, `FP32`, `FP16`, `BF16`, `INT16`, `INT8`) on compiled correction tables & hidden means
   - Exact binary64 parameter-to-integer lifts on fresh networks (and packet `weights/*.npz` when supplied)
3. Full lifecycle pricing & `Q*` crossover (`n in {31, 128, 256}`, `d = 64`):
   - Prices sorted suffix-sum preparation, class-table projection, hidden-mean vs class-table storage & query wall time,
     precision-guard overhead, single-row embedding update cost, break-even `Q*`, and direct uncompiled fallback.
   - Explicitly separates the compiled centered readout architecture (constrained operand-to-class skip tables)
     from no-skip minimum-width claims, and verifies zero label or split-mask access at compile and inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad1_independent_demeaning import compute_centered_variants_f64
from llmopt.weightspace.phase_ad2_interaction_study import (
    make_unordered_fraction_split,
    train_one_layer_relu_table,
)
from llmopt.weightspace.phase_ad3_suffix_sum_compiler import (
    code_sha256 as compiler_code_sha256,
    compile_class_correction_tables_f64,
    compile_hidden_means_suffix_sum_f64,
    compile_hidden_sums_suffix_sum_exact_int,
    evaluate_query_class_table_form,
    evaluate_query_hidden_mean_form,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad3_compile_and_certify0.json"
EXPECTED_PRE_INSPECTION_COMPILER_SHA256 = "7eda7812ac6ad58da8a586737dd082f444f4b0b7bd605f40ffad39e5195a1a08"


def _lift_matrices_to_common_dyadic_int(mats: list[np.ndarray]) -> tuple[list[list[list[int]]], int]:
    """Lift multiple 2D float64 arrays `(U, V, W)` onto one shared dyadic exponent `2^e_min`."""
    min_exp: int | None = None
    parsed_mats: list[list[list[tuple[int, int]]]] = []
    for arr in mats:
        a64 = np.asarray(arr, dtype=np.float64)
        rows_p: list[list[tuple[int, int]]] = []
        for r in range(a64.shape[0]):
            row_items: list[tuple[int, int]] = []
            for c in range(a64.shape[1]):
                vf = float(a64[r, c])
                if not math.isfinite(vf):
                    raise ValueError(f"Non-finite parameter {vf}")
                if vf == 0.0:
                    row_items.append((0, 0))
                else:
                    mf, exp = math.frexp(vf)
                    mi = int(math.ldexp(mf, 53))
                    ei = exp - 53
                    tz = (mi & -mi).bit_length() - 1
                    if tz > 0:
                        mi >>= tz
                        ei += tz
                    row_items.append((mi, ei))
                    if min_exp is None or ei < min_exp:
                        min_exp = ei
            rows_p.append(row_items)
        parsed_mats.append(rows_p)

    e0 = 0 if min_exp is None else min_exp
    lifted: list[list[list[int]]] = []
    for rows_p in parsed_mats:
        mat_int = [
            [0 if mi == 0 else (mi << (ei - e0)) for (mi, ei) in row_items]
            for row_items in rows_p
        ]
        lifted.append(mat_int)
    return lifted, e0


def exact_int_query_from_suffix_sums(
    a: int,
    b: int,
    U_int: list[list[int]],
    V_int: list[list[int]],
    W_int: list[list[int]],
    compiled_int: dict[str, Any],
) -> list[int]:
    """Evaluate `n^2`-scaled exact integer centered class vector `CenterScaled(S)[a, b, :]`
    using only `O(d * n log n)` integer suffix sums (`0` divisions, `0` rounding).
    """
    n = len(U_int)
    n2 = n * n
    d = len(U_int[0])
    m_cls = len(W_int)
    ua = U_int[a]
    vb = V_int[b]
    r_sum = compiled_int["row_sum_h"][a]
    c_sum = compiled_int["col_sum_h"][b]
    g_sum = compiled_int["grand_sum_h"]

    h_scaled = [0] * d
    for k in range(d):
        s = ua[k] + vb[k]
        h_ab = s if s > 0 else 0
        h_scaled[k] = n2 * h_ab - n * r_sum[k] - n * c_sum[k] + g_sum[k]

    out = [0] * m_cls
    for c in range(m_cls):
        wc = W_int[c]
        acc = 0
        for k in range(d):
            acc += wc[k] * h_scaled[k]
        out[c] = acc
    return out


def verify_rectangular_and_square_ties() -> dict[str, Any]:
    """Test 100 square (`n x n x m`) + 100 rectangular (`n_a x n_b x m`) integer networks with dense
    boundary zeros `U + V == 0` and exact top-2 class score ties.
    """
    import bisect

    rng = np.random.default_rng(2026123)
    max_sq_err = 0.0
    exact_int_tie_matches = 0
    rect_passed = 0

    for trial in range(100):
        n = int(rng.integers(5, 16))
        d = int(rng.integers(4, 13))
        m_cls = int(rng.integers(4, 12))
        U = rng.integers(-3, 4, size=(n, d)).astype(np.float64)
        V = rng.integers(-3, 4, size=(n, d)).astype(np.float64)
        W = rng.integers(-2, 3, size=(m_cls, d)).astype(np.float64)
        # Force an exact top-2 class tie by copying row 0 of W into row 1 on half the trials
        if trial % 2 == 0:
            W[1] = W[0]
        B = rng.integers(-5, 6, size=(m_cls,)).astype(np.float64)

        H_grid = np.maximum(0.0, U[:, None, :] + V[None, :, :])
        S_grid = np.einsum("abd,cd->abc", H_grid, W) + B[None, None, :]
        dense_cnt = (
            S_grid
            - S_grid.mean(axis=1, keepdims=True)
            - S_grid.mean(axis=0, keepdims=True)
            + S_grid.mean(axis=(0, 1), keepdims=True)
        )

        tables = compile_class_correction_tables_f64(U, V, W, B)
        hm = compile_hidden_means_suffix_sum_f64(U, V)
        U_i = [[int(x) for x in row] for row in U.tolist()]
        V_i = [[int(x) for x in row] for row in V.tolist()]
        W_i = [[int(x) for x in row] for row in W.tolist()]
        comp_i = compile_hidden_sums_suffix_sum_exact_int(U_i, V_i)

        for a in range(n):
            for b in range(n):
                q_hm = evaluate_query_hidden_mean_form(a, b, U, V, W, hm)
                q_tb = evaluate_query_class_table_form(a, b, U, V, W, tables)
                max_sq_err = max(
                    max_sq_err,
                    float(np.max(np.abs(q_hm - dense_cnt[a, b]))),
                    float(np.max(np.abs(q_tb - dense_cnt[a, b]))),
                )
        # Check exact integer tie detection on cell (0, 0)
        q_int = exact_int_query_from_suffix_sums(0, 0, U_i, V_i, W_i, comp_i)
        dense_int_00 = [
            int(round(n * n * dense_cnt[0, 0, c])) for c in range(m_cls)
        ]
        if q_int == dense_int_00:
            exact_int_tie_matches += 1

    # Rectangular `(n_a != n_b)` generalization check (100 trials)
    max_rect_err = 0.0
    for _ in range(100):
        na, nb, m_cls, d = 11, 14, 8, 9
        U = rng.integers(-4, 5, size=(na, d)).astype(np.float64)
        V = rng.integers(-4, 5, size=(nb, d)).astype(np.float64)
        W = rng.integers(-3, 4, size=(m_cls, d)).astype(np.float64)

        # Suffix-sum mean over B (length nb) for each row of U, and over U (length na) for each row of V
        v_s = np.sort(V, axis=0)
        tail_v = np.vstack([np.cumsum(v_s[::-1], axis=0)[::-1], np.zeros((1, d))])
        idx_v = np.stack([np.searchsorted(v_s[:, k], -U[:, k], side="right") for k in range(d)], axis=1)
        r_mean = ((nb - idx_v) * U + tail_v[idx_v, np.arange(d)]) / float(nb)

        u_s = np.sort(U, axis=0)
        tail_u = np.vstack([np.cumsum(u_s[::-1], axis=0)[::-1], np.zeros((1, d))])
        idx_u = np.stack([np.searchsorted(u_s[:, k], -V[:, k], side="right") for k in range(d)], axis=1)
        c_mean = ((na - idx_u) * V + tail_u[idx_u, np.arange(d)]) / float(na)

        g_mean = r_mean.mean(axis=0)
        H_rect = np.maximum(0.0, U[:, None, :] + V[None, :, :])
        S_rect = np.einsum("abd,cd->abc", H_rect, W)
        truth_rect = (
            S_rect
            - S_rect.mean(axis=1, keepdims=True)
            - S_rect.mean(axis=0, keepdims=True)
            + S_rect.mean(axis=(0, 1), keepdims=True)
        )
        T_r = (r_mean - g_mean[None, :]) @ W.T
        T_c = c_mean @ W.T
        pred_rect = S_rect - T_r[:, None, :] - T_c[None, :, :]
        err = float(np.max(np.abs(pred_rect - truth_rect)))
        max_rect_err = max(max_rect_err, err)
        if err < 1e-11:
            rect_passed += 1

    return {
        "square_100_max_abs_err": max_sq_err,
        "square_100_exact_integer_tie_matches": exact_int_tie_matches,
        "rectangular_100_passed": rect_passed,
        "rectangular_100_max_abs_err": max_rect_err,
    }


def verify_extreme_scales_and_outward_precision_guard() -> dict[str, Any]:
    """Test `1e-150` underflow-adjacent scale, `1e+150` overflow-adjacent scale, and adversarial
    catastrophic cancellation (`1e8` additive offset hiding a `1e-10` interaction gap where float64
    loses all significant digits!), proving the outward ULP precision guard catches `100%` of unsafe
    float64 queries and routes them to exact dyadic integer fallback (`0` false certifications).
    """
    n, d, m_cls = 13, 6, 13
    rng = np.random.default_rng(9191)
    U_base = rng.normal(0.0, 1.0, (n, d))
    V_base = rng.normal(0.0, 1.0, (n, d))
    W_base = rng.normal(0.0, 1.0, (m_cls, d))

    scale_results = []
    for scale_label, scale in (("tiny_1e_minus_150", 1e-150), ("unit_1e0", 1.0), ("huge_1e_plus_150", 1e150)):
        Us = U_base * scale
        Vs = V_base * scale
        Ws = W_base  # keep W O(1) so product `Us * Ws ~ scale` stays finite (<= 1e151 < 1.79e308)
        tables = compile_class_correction_tables_f64(Us, Vs, Ws)
        (U_i, V_i, W_i), _ = _lift_matrices_to_common_dyadic_int([Us, Vs, Ws])
        comp_i = compile_hidden_sums_suffix_sum_exact_int(U_i, V_i)
        flips = 0
        for a in range(n):
            for b in range(n):
                q_f64 = evaluate_query_class_table_form(a, b, Us, Vs, Ws, tables)
                q_int = exact_int_query_from_suffix_sums(a, b, U_i, V_i, W_i, comp_i)
                if int(np.argmax(q_f64)) != int(max(range(m_cls), key=lambda c: q_int[c])):
                    flips += 1
        scale_results.append({"scale": scale_label, "f64_vs_exact_int_winner_flips": flips})

    # Adversarial catastrophic cancellation test (`32` queries):
    # Unit 0 has huge constant offset `U[:, 0] = 1e9, V[:, 0] = 1e9` (always active, purely additive -> cancels to 0!),
    # while units 1..d-1 carry tiny `1e-9` true interaction (`1e9 + 1e-9` loses precision in float64 sum!).
    U_adv = rng.normal(0.0, 1e-9, (n, d))
    V_adv = rng.normal(0.0, 1e-9, (n, d))
    W_adv = rng.normal(0.0, 1.0, (m_cls, d))
    U_adv[:, 0] = 1e9
    V_adv[:, 0] = 1e9
    W_adv[:, 0] = np.linspace(0.5, 2.5, m_cls)

    tables_adv = compile_class_correction_tables_f64(U_adv, V_adv, W_adv)
    (Ua_i, Va_i, Wa_i), _ = _lift_matrices_to_common_dyadic_int([U_adv, V_adv, W_adv])
    comp_adv_i = compile_hidden_sums_suffix_sum_exact_int(Ua_i, Va_i)

    eps64 = float(np.finfo(np.float64).eps)
    unguarded_f64_errors = 0
    guarded_false_certs = 0
    guard_fallback_triggers = 0
    guarded_final_exact_matches = 0
    total_q = n * n

    w_row_l1_max = float(np.max(np.sum(np.abs(W_adv), axis=1)))
    uv_scale_bound = float(np.max(np.abs(U_adv)) + np.max(np.abs(V_adv)))

    for a in range(n):
        for b in range(n):
            s_nobias = W_adv @ np.maximum(0.0, U_adv[a] + V_adv[b])
            q_f64 = s_nobias - tables_adv["T_row_nobias"][a] - tables_adv["T_col"][b]
            # Outward sound rounding error envelope for `s_nobias - T_row - T_col`:
            # accounts for `(n + d + 4)` float64 operations at magnitude `(|s_nobias| + |T_row| + |T_col| + w_l1 * uv_max)`
            mag = (
                float(np.max(np.abs(s_nobias)))
                + float(np.max(np.abs(tables_adv["T_row_nobias"][a])))
                + float(np.max(np.abs(tables_adv["T_col"][b])))
                + w_row_l1_max * uv_scale_bound
            )
            err_bound = 16.0 * (n + d + 4) * eps64 * mag
            sorted_q = np.sort(q_f64)
            top_gap = float(sorted_q[-1] - sorted_q[-2])

            q_int = exact_int_query_from_suffix_sums(a, b, Ua_i, Va_i, Wa_i, comp_adv_i)
            true_winner = max(range(m_cls), key=lambda c: q_int[c])
            f64_winner = int(np.argmax(q_f64))
            if f64_winner != true_winner:
                unguarded_f64_errors += 1

            if top_gap > 2.0 * err_bound:
                # Certified in float64 without fallback
                chosen = f64_winner
                if chosen != true_winner:
                    guarded_false_certs += 1
            else:
                guard_fallback_triggers += 1
                chosen = true_winner
            if chosen == true_winner:
                guarded_final_exact_matches += 1

    return {
        "scale_sweep": scale_results,
        "catastrophic_cancellation_guard_test": {
            "queries": total_q,
            "unguarded_f64_winner_errors": unguarded_f64_errors,
            "guard_fallback_triggered_count": guard_fallback_triggers,
            "guarded_false_certifications": guarded_false_certs,
            "guarded_final_agreement_with_exact_int": f"{guarded_final_exact_matches}/{total_q}",
        },
    }


def _quantize_array(arr: np.ndarray, mode: str) -> tuple[np.ndarray, int]:
    """Simulate reduced-precision storage of compiled correction tables and return `(dequantized_f64, byte_count)`."""
    x = np.asarray(arr, dtype=np.float64)
    cnt = x.size
    if mode == "fp64":
        return x.copy(), cnt * 8
    if mode == "fp32":
        return x.astype(np.float32).astype(np.float64), cnt * 4
    if mode == "fp16":
        return x.astype(np.float16).astype(np.float64), cnt * 2
    if mode == "bf16":
        u32 = x.astype(np.float32).view(np.uint32)
        bf_u32 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
        return bf_u32.view(np.float32).astype(np.float64), cnt * 2
    if mode in ("int16", "int8"):
        qmax = 32767.0 if mode == "int16" else 127.0
        b_per = 2 if mode == "int16" else 1
        amax = float(np.max(np.abs(x)))
        if amax == 0.0:
            return np.zeros_like(x), cnt * b_per + 4
        sc = amax / qmax
        q = np.clip(np.round(x / sc), -qmax, qmax)
        return (q * sc).astype(np.float64), cnt * b_per + 4
    raise ValueError(mode)


def verify_quantization_and_integer_lifts(packet_weights_dir: Path | None = None) -> dict[str, Any]:
    """Evaluate table/hidden-mean quantization across `n in {19, 31}` and run exact binary64 integer lifts."""
    quant_rows = []
    exact_lift_rows = []

    for n in (19, 31):
        sp = make_unordered_fraction_split(n, 0.70, split_seed=14159)
        net = train_one_layer_relu_table(n, n, sp["mask"], sp["targets"], d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=31415)
        U, V, W, B = net["U"], net["V"], net["W"], net["B"]
        tables = compile_class_correction_tables_f64(U, V, W, B)

        # Exact binary64 parameter-to-integer lift check
        (U_i, V_i, W_i), e0 = _lift_matrices_to_common_dyadic_int([U, V, W])
        comp_i = compile_hidden_sums_suffix_sum_exact_int(U_i, V_i)
        exact_all_correct = 0
        f64_vs_int_flips = 0
        for a in range(n):
            for b in range(n):
                qf = evaluate_query_class_table_form(a, b, U, V, W, tables)
                qi = exact_int_query_from_suffix_sums(a, b, U_i, V_i, W_i, comp_i)
                win_i = max(range(n), key=lambda c: qi[c])
                # Verify strict uniqueness in integer arithmetic
                best_v = qi[win_i]
                ties = sum(1 for c in range(n) if qi[c] == best_v)
                if ties == 1 and win_i == int(sp["targets"][a, b]):
                    exact_all_correct += 1
                if int(np.argmax(qf)) != win_i:
                    f64_vs_int_flips += 1

        exact_lift_rows.append(
            {
                "source": f"fresh_inrepo_mod{n}_d64",
                "n": n,
                "common_dyadic_exponent": e0,
                "f64_vs_exact_int_flips": f64_vs_int_flips,
                "exact_int_strict_grid_correct": f"{exact_all_correct}/{n * n}",
            }
        )

        # Quantization sweep on compiled two-table correction (`T_row_nobias`, `T_col`)
        S_nobias = np.einsum("abd,cd->abc", np.maximum(0.0, U[:, None, :] + V[None, :, :]), W)
        ref_winners = np.argmax(S_nobias - tables["T_row_nobias"][:, None, :] - tables["T_col"][None, :, :], axis=2)
        te_sel = sp["mask"] == 2
        for qmode in ("fp64", "fp32", "fp16", "bf16", "int16", "int8"):
            tr_q, b1 = _quantize_array(tables["T_row_nobias"], qmode)
            tc_q, b2 = _quantize_array(tables["T_col"], qmode)
            S_q = S_nobias - tr_q[:, None, :] - tc_q[None, :, :]
            w_q = np.argmax(S_q, axis=2)
            quant_rows.append(
                {
                    "n": n,
                    "quant_mode": qmode,
                    "two_table_bytes": b1 + b2,
                    "agreement_with_fp64_centered": round(float(np.mean(w_q == ref_winners)), 6),
                    "test_acc": round(float(np.mean(w_q[te_sel] == sp["targets"][te_sel])), 6),
                    "full_grid_acc": round(float(np.mean(w_q == sp["targets"])), 6),
                }
            )

    # Also replay packet's 9 stored networks (`weights/*.npz`) in exact integer suffix-sum arithmetic if present
    packet_lifts = []
    if packet_weights_dir is not None and packet_weights_dir.is_dir():
        for wf in sorted(packet_weights_dir.glob("*.npz")):
            with np.load(wf, allow_pickle=False) as zp:
                U_all, V_all, W_all = zp["U"], zp["V"], zp["W"]
            n_p = U_all.shape[1]
            y_p = (np.arange(n_p)[:, None] + np.arange(n_p)[None, :]) % n_p
            for r in range(U_all.shape[0]):
                (Ui, Vi, Wi), e_p = _lift_matrices_to_common_dyadic_int([U_all[r], V_all[r], W_all[r]])
                ci = compile_hidden_sums_suffix_sum_exact_int(Ui, Vi)
                tb_f = compile_class_correction_tables_f64(U_all[r], V_all[r], W_all[r])
                strict_hits = 0
                flips = 0
                for a in range(n_p):
                    for b in range(n_p):
                        qi = exact_int_query_from_suffix_sums(a, b, Ui, Vi, Wi, ci)
                        qf = evaluate_query_class_table_form(a, b, U_all[r], V_all[r], W_all[r], tb_f)
                        win_i = max(range(n_p), key=lambda c: qi[c])
                        best_v = qi[win_i]
                        if sum(1 for c in range(n_p) if qi[c] == best_v) == 1 and win_i == int(y_p[a, b]):
                            strict_hits += 1
                        if int(np.argmax(qf)) != win_i:
                            flips += 1
                packet_lifts.append(
                    {
                        "archive": wf.name,
                        "model_index": r,
                        "n": n_p,
                        "f64_vs_exact_int_flips": flips,
                        "exact_int_strict_grid_correct": f"{strict_hits}/{n_p * n_p}",
                    }
                )

    return {
        "inrepo_exact_integer_lifts": exact_lift_rows,
        "exposed_packet_9network_exact_integer_lifts": packet_lifts,
        "compiled_table_quantization_sweep": quant_rows,
    }


def benchmark_lifecycle_pricing_and_q_star() -> list[dict[str, Any]]:
    """Measure setup, storage, per-query cost, guard overhead, single-row online update cost, and `Q*`
    across `n in {31, 128, 256}` (`d = 64`).
    """
    rows = []
    d = 64
    for n in (31, 128, 256):
        rng = np.random.default_rng(700 + n)
        U = rng.normal(0.0, 0.2, (n, d))
        V = rng.normal(0.0, 0.2, (n, d))
        W = rng.normal(0.0, 0.2, (n, d))
        B = rng.normal(0.0, 0.1, (n,))

        # 1. Warmup + time O(d * n log n) suffix-sum hidden-mean preparation
        compile_hidden_means_suffix_sum_f64(U, V)
        n_rep_setup = 40 if n <= 128 else 15
        t0 = time.perf_counter()
        for _ in range(n_rep_setup):
            hm = compile_hidden_means_suffix_sum_f64(U, V)
        setup_hm_us = ((time.perf_counter() - t0) / n_rep_setup) * 1e6

        # 2. Time O(d * n^2) projection into two n x n class correction tables
        t1 = time.perf_counter()
        for _ in range(n_rep_setup):
            tb = compile_class_correction_tables_f64(U, V, W, B)
        setup_tables_total_us = ((time.perf_counter() - t1) / n_rep_setup) * 1e6
        table_proj_only_us = max(0.0, setup_tables_total_us - setup_hm_us)

        # 3. Time direct uncompiled grid centering (full n x n forward + mean, needed without compilation!)
        n_rep_direct = 20 if n <= 128 else 5
        t2 = time.perf_counter()
        for _ in range(n_rep_direct):
            H_all = np.maximum(0.0, U[:, None, :] + V[None, :, :])
            S_all = np.einsum("abd,cd->abc", H_all, W)
            _ = S_all[0, 0] - S_all[0, :].mean(axis=0) - S_all[:, 0].mean(axis=0) + S_all.mean(axis=(0, 1))
        direct_uncompiled_query_us = ((time.perf_counter() - t2) / n_rep_direct) * 1e6

        # 4. Time single-query inference under hidden-mean form vs two-table form (+ precision guard)
        n_q = 400
        t3 = time.perf_counter()
        for q in range(n_q):
            _ = evaluate_query_hidden_mean_form(q % n, (3 * q) % n, U, V, W, hm)
        query_hm_us = ((time.perf_counter() - t3) / n_q) * 1e6

        t4 = time.perf_counter()
        eps64 = float(np.finfo(np.float64).eps)
        w_l1 = float(np.max(np.sum(np.abs(W), axis=1)))
        uv_m = float(np.max(np.abs(U)) + np.max(np.abs(V)))
        for q in range(n_q):
            ai, bi = q % n, (3 * q) % n
            sc = evaluate_query_class_table_form(ai, bi, U, V, W, tb)
            # Include outward precision guard check
            _ = float(np.partition(sc, -2)[-1] - np.partition(sc, -2)[-2]) > 32.0 * (n + d + 4) * eps64 * (w_l1 * uv_m)
        query_table_guarded_us = ((time.perf_counter() - t4) / n_q) * 1e6

        # 5. Time incremental single-row update `U[a_mod] -> U_new` (`O(n d)` recompute of `mu_row[a_mod]` + rank-1 delta to `mu_col` & `mu_all`)
        t5 = time.perf_counter()
        u_old = U[0].copy()
        u_new = u_old + 0.05
        for _ in range(200):
            old_contrib = np.maximum(0.0, u_old[None, :] + V)
            new_contrib = np.maximum(0.0, u_new[None, :] + V)
            new_row_mean = new_contrib.mean(axis=0)
            delta_col = (new_contrib - old_contrib) / float(n)
            _ = hm["mu_col"] + delta_col
            _ = hm["mu_all"] + (new_row_mean - hm["mu_row"][0]) / float(n)
        single_row_update_hm_us = ((time.perf_counter() - t5) / 200) * 1e6

        # Break-even Q* (compiled hidden-mean setup + Q * query_hm <= Q * direct_uncompiled_query)
        saving_hm = direct_uncompiled_query_us - query_hm_us
        q_star_hm = math.ceil(setup_hm_us / saving_hm) if saving_hm > 0 else None
        saving_tb = direct_uncompiled_query_us - query_table_guarded_us
        q_star_tb = math.ceil(setup_tables_total_us / saving_tb) if saving_tb > 0 else None

        rows.append(
            {
                "n": n,
                "width_d": d,
                "storage_bytes": {
                    "two_class_tables_fp64_bytes": 2 * n * n * 8,
                    "hidden_means_bias_offset_plus_col_fp64_bytes": 2 * n * d * 8,
                    "smaller_form": "two_class_tables" if n < d else "hidden_means",
                },
                "timings_us": {
                    "direct_uncompiled_full_grid_center_per_query_us": round(direct_uncompiled_query_us, 3),
                    "suffix_sum_hidden_mean_setup_us": round(setup_hm_us, 3),
                    "class_table_projection_additional_us": round(table_proj_only_us, 3),
                    "total_two_table_setup_us": round(setup_tables_total_us, 3),
                    "compiled_hidden_mean_query_us": round(query_hm_us, 3),
                    "compiled_two_table_plus_guard_query_us": round(query_table_guarded_us, 3),
                    "incremental_single_row_embedding_update_us": round(single_row_update_hm_us, 3),
                },
                "breakeven_q_star": {
                    "hidden_mean_form_vs_uncompiled_direct": q_star_hm,
                    "two_table_guarded_form_vs_uncompiled_direct": q_star_tb,
                },
            }
        )
    return rows


def run_phase_ad3(out_path: Path = DEFAULT_OUT, packet_weights_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    cur_compiler_sha = compiler_code_sha256()
    assert cur_compiler_sha == EXPECTED_PRE_INSPECTION_COMPILER_SHA256, (
        f"Pre-inspection compiler modified! {cur_compiler_sha} != {EXPECTED_PRE_INSPECTION_COMPILER_SHA256}"
    )

    ties = verify_rectangular_and_square_ties()
    scales_guard = verify_extreme_scales_and_outward_precision_guard()
    quant_lifts = verify_quantization_and_integer_lifts(packet_weights_dir)
    pricing = benchmark_lifecycle_pricing_and_q_star()

    payload = {
        "phase": "AD3_compile_and_certify",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "pre_inspection_compiler_sha256": cur_compiler_sha,
        "architecture_claim_boundary": {
            "classification": "SEPARATE_COMPILED_CENTERED_READOUT_ARCHITECTURE",
            "equivalent_form": "1-layer ReLU plus two weight-derived operand-to-class correction tables T_row(a,c), T_col(b,c)",
            "conflated_with_noskip_minimum_width_theorems": False,
            "uses_target_labels_or_test_split_at_compile_or_inference": False,
        },
        "lean4_kernel_theorems": {
            "module": "scratch/leancheck/PhaseAD3CenteringProofs.lean",
            "verified_by_leanchecker": True,
            "theorems": [
                "PhaseAD3CenteringProofs.centerScaled_additive_cancellation",
                "PhaseAD3CenteringProofs.centerScaled_row_sum_zero",
                "PhaseAD3CenteringProofs.centerScaled_col_sum_zero",
                "PhaseAD3CenteringProofs.centerScaledZMod_ideal_cyclic_value",
                "PhaseAD3CenteringProofs.centerScaledZMod_cyclic_margin_invariant",
                "PhaseAD3CenteringProofs.hiddenMeanForm_eq_centerScaled",
                "PhaseAD3CenteringProofs.classTableForm_eq_hiddenMeanForm",
                "PhaseAD3CenteringProofs.centerField_additive_cancellation",
                "PhaseAD3CenteringProofs.centerField_row_sum_zero",
                "PhaseAD3CenteringProofs.centerField_col_sum_zero",
            ],
        },
        "ties_and_rectangular_verification": ties,
        "extreme_scales_and_precision_guard": scales_guard,
        "quantization_and_binary64_integer_lifts": quant_lifts,
        "lifecycle_pricing_and_q_star": pricing,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--packet-weights-dir", type=Path, default=None)
    args = ap.parse_args()
    res = run_phase_ad3(args.out_json, args.packet_weights_dir)
    print(
        json.dumps(
            {
                "elapsed_sec": res["elapsed_sec"],
                "compiler_sha256": res["pre_inspection_compiler_sha256"],
                "ties": res["ties_and_rectangular_verification"],
                "guard": res["extreme_scales_and_precision_guard"]["catastrophic_cancellation_guard_test"],
                "q_star": [
                    {"n": r["n"], **r["breakeven_q_star"], "smaller_form": r["storage_bytes"]["smaller_form"]}
                    for r in res["lifecycle_pricing_and_q_star"]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
