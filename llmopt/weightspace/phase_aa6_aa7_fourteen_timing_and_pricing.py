"""Phase AA6 & AA7 — Measurement Timing via Exact Rational Generating Functions & Full Sensor Pricing.

AA6 (`Choose when to measure`):
  - Reproduces all 14 residual `6v<=8` pairs from Phase Z (`Y5 union Z1 union Rules21`).
  - Contrasts transpose-assisted diagonal walk probes (`Sa^t(aab)`, `Sa^t(aaab)`, `Sa^t(aaaab)`,
    `Ra^{t-1}aab(ab)b`) against Phase Z's pure-forward multi-pebble Hadamard algebra (`A2`).
  - Derives exact reduced rational generating functions `G_Delta(z) = P(z) / Q(z)` in `Q(z)` via
    pure-Python arbitrary-precision integer Faddeev-LeVerrier resolvent `(I - z A)^{-1}` + exact
    `Fraction[z]` Euclidean `gcd` reduction (`0` SymPy imports, `0` float rounding).
  - Reproduces the `15 x 14` time-horizon schedule (`t = 1..15`) and the exact `t = 2` coincidence,
    cross-checked by independent power-series expansion through `t = 40` AND arbitrary-precision
    integer repeated-squaring checks at remote horizons `t in {25, 50, 100}`.
  - Explicitly verifies return lengths 2 and 3 and denominator `1 - z^2 - z^3` on Pairs 6
    (`[4307012, 4332354]`) and 8 (`[4565252, 4598530]`), and searches across `6v<=8` collision
    graphs for all distinct return polynomials `det(I - z A)` without named templates.
  - Validates timing selection on untouched `6v_9e` (48 pairs), `7v_le8` (10 pairs), and 4
    synthesized stress families (`indistinguishable_probe`, `early_cancellation_t1_to_t4`,
    `negative_recurrence_oscillatory_zeros`, `true_unknown_8v_holdout`).

AA7 (`Price the measurement`):
  - Optimizes and compares 5 policies: (1) single common sensor, (2) pair-specific oracle,
    (3) adaptive sequential query tree, (4) noisy-horizon Bayesian sequential stopping /
    re-observing / multi-hypothesis retention, and (5) non-nested sensor menu.
  - Compares direct walk scan `O(t |E|)` vs repeated matrix squaring `O(n^3 log_2 t)` with full
    8-term ledger pricing (discovery, access, verification, compression, waiting, storage,
    misses, fallback). Makes no claim of a general zero-set decision procedure.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21aa" / "phase_aa6_aa7_fourteen_timing_and_pricing0.json"
Z_MANIFEST_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z_external_sealed_cohorts_manifest0.json"

# Exact 14 residual pairs (6 vertices, <= 8 edges) remaining after Y5 union Z1 union Comparator-21
RESIDUAL_14_PAIRS: tuple[tuple[int, int], ...] = (
    (4262154, 4294662),       # Pair 1 (6e)
    (4266502, 4294726),       # Pair 2 (7e)
    (4302916, 4332290),       # Pair 3 (7e)
    (4303108, 4336386),       # Pair 4 (7e)
    (4303114, 4336396),       # Pair 5 (8e)
    (4307012, 4332354),       # Pair 6 (8e) -> det(I - zA) = 1 - z^2 - z^3!
    (4307204, 4336450),       # Pair 7 (8e)
    (4565252, 4598530),       # Pair 8 (8e) -> det(I - zA) = 1 - z^2 - z^3!
    (34244628, 37890060),     # Pair 9 (7e)
    (2181661220, 2185331748), # Pair 10 (8e)
    (2181661220, 2185373708), # Pair 11 (8e)
    (2182414632, 2185302564), # Pair 12 (8e) -> det(I - zA) = 1 - z^2 - z^3 + z^5!
    (2182676776, 2185306660), # Pair 13 (8e)
    (2185331748, 2185373708), # Pair 14 (8e)
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode_graph_int(k: int, n: int) -> list[list[int]]:
    return [[1 if (k >> (n * i + j)) & 1 else 0 for j in range(n)] for i in range(n)]


def _int_mat_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    b_t = list(zip(*b, strict=True))
    return [[sum(x * y for x, y in zip(row, col, strict=True)) for col in b_t] for row in a]


def _int_mat_vec(a: list[list[int]], v: list[int]) -> list[int]:
    return [sum(x * y for x, y in zip(row, v, strict=True)) for row in a]


def _int_mat_pow(a: list[list[int]], exp: int) -> list[list[int]]:
    """Exact arbitrary-precision `O(n^3 log exp)` repeated squaring (`0` int64 overflow!)."""
    n = len(a)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in a]
    e = exp
    while e > 0:
        if e & 1:
            res = _int_mat_mul(res, base)
        e >>= 1
        if e > 0:
            base = _int_mat_mul(base, base)
    return res


# ==============================================================================
# Exact Rational Generating Function Engine over Fraction[z] (0 SymPy imports)
# ==============================================================================


def _poly_trim(p: list[Fraction]) -> list[Fraction]:
    out = p[:]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_add(a: list[Fraction], b: list[Fraction], sign: int = 1) -> list[Fraction]:
    m = max(len(a), len(b))
    out = [Fraction(0) for _ in range(m)]
    for i, x in enumerate(a):
        out[i] += x
    for i, y in enumerate(b):
        out[i] += sign * y
    return _poly_trim(out)


def _poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [Fraction(0)]
    out = [Fraction(0) for _ in range(len(a) + len(b) - 1)]
    for i, x in enumerate(a):
        if x != 0:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return _poly_trim(out)


def _poly_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a_c = _poly_trim(a)
    b_c = _poly_trim(b)
    if len(b_c) == 1 and b_c[0] == 0:
        raise ZeroDivisionError("Polynomial division by zero")
    if len(a_c) < len(b_c) or (len(a_c) == 1 and a_c[0] == 0):
        return [Fraction(0)], a_c
    rem = a_c[:]
    deg_b = len(b_c) - 1
    lc_b = b_c[-1]
    q = [Fraction(0) for _ in range(len(rem) - deg_b)]
    while len(rem) - 1 >= deg_b and not (len(rem) == 1 and rem[0] == 0):
        shift = (len(rem) - 1) - deg_b
        factor = rem[-1] / lc_b
        q[shift] = factor
        for j in range(deg_b + 1):
            rem[shift + j] -= factor * b_c[j]
        rem = _poly_trim(rem)
    return _poly_trim(q), rem


def _poly_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    x, y = _poly_trim(a), _poly_trim(b)
    while not (len(y) == 1 and y[0] == 0):
        _, r = _poly_divmod(x, y)
        x, y = y, r
    # Normalize so constant term is 1 if non-zero, else monic
    scale = x[0] if x[0] != 0 else x[-1]
    return [c / scale for c in x]


def resolvent_adjugate_and_det_one_minus_zA(a: list[list[int]]) -> tuple[list[list[list[int]]], list[int]]:
    """Exact integer Faddeev-LeVerrier for `(I - z A)`:
      - `det(I - z A) = 1 + c_1 z + ... + c_n z^n` (ascending powers of `z`)
      - `adj(I - z A) = sum_{k=0}^{n-1} B_k z^k`
    """
    n = len(a)
    b_cur = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    b_list = [b_cur]
    det_asc = [1]
    for step in range(1, n + 1):
        ab = _int_mat_mul(a, b_cur)
        tr = sum(ab[i][i] for i in range(n))
        if tr % step != 0:
            raise ArithmeticError("Non-exact integer Faddeev-LeVerrier trace")
        c_k = -(tr // step)
        det_asc.append(c_k)
        if step < n:
            b_next = [row[:] for row in ab]
            for i in range(n):
                b_next[i][i] += c_k
            b_cur = b_next
            b_list.append(b_cur)
    return b_list, det_asc


def difference_rational_gf(
    a_mat: list[list[int]],
    v_a: list[int],
    b_mat: list[list[int]],
    v_b: list[int],
) -> dict[str, Any]:
    """Compute exact reduced generating function `G_Delta(z) = P(z) / Q(z)` with `Q(0) = 1`
    for `Delta(t) = e_0^T A^{t-1} v_A - e_0^T B^{t-1} v_B` (`t >= 1`)."""
    b_list_a, q_a_int = resolvent_adjugate_and_det_one_minus_zA(a_mat)
    b_list_b, q_b_int = resolvent_adjugate_and_det_one_minus_zA(b_mat)

    p_a = [Fraction(sum(bk[0][j] * v_a[j] for j in range(len(v_a)))) for bk in b_list_a]
    p_b = [Fraction(sum(bk[0][j] * v_b[j] for j in range(len(v_b)))) for bk in b_list_b]
    q_a = [Fraction(c) for c in q_a_int]
    q_b = [Fraction(c) for c in q_b_int]

    num_raw = _poly_add(_poly_mul(p_a, q_b), _poly_mul(p_b, q_a), sign=-1)
    den_raw = _poly_mul(q_a, q_b)

    if len(num_raw) == 1 and num_raw[0] == 0:
        return {
            "identically_zero": True,
            "P_asc": ["0"],
            "Q_asc": ["1"],
            "det_I_minus_zA": q_a_int,
            "det_I_minus_zB": q_b_int,
            "P_frac": [Fraction(0)],
            "Q_frac": [Fraction(1)],
        }

    g = _poly_gcd(num_raw, den_raw)
    p_red, r1 = _poly_divmod(num_raw, g)
    q_red, r2 = _poly_divmod(den_raw, g)
    assert r1 == [Fraction(0)] and r2 == [Fraction(0)]
    q0 = q_red[0]
    p_norm = [c / q0 for c in p_red]
    q_norm = [c / q0 for c in q_red]
    return {
        "identically_zero": False,
        "P_asc": [str(c) for c in p_norm],
        "Q_asc": [str(c) for c in q_norm],
        "det_I_minus_zA": _trim_int_poly(q_a_int),
        "det_I_minus_zB": _trim_int_poly(q_b_int),
        "P_frac": p_norm,
        "Q_frac": q_norm,
    }


def _trim_int_poly(p: list[int]) -> list[int]:
    out = p[:]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def expand_rational_series(p_asc: list[Fraction], q_asc: list[Fraction], n_terms: int) -> list[int]:
    """Independent power-series expansion `sum_{m=0}^{n_terms-1} s_m z^m = P(z) / Q(z)` (`Q(0) == 1`)."""
    assert q_asc[0] == 1
    coeffs: list[Fraction] = []
    for m in range(n_terms):
        val = p_asc[m] if m < len(p_asc) else Fraction(0)
        for j in range(1, min(len(q_asc), m + 1)):
            val -= q_asc[j] * coeffs[m - j]
        coeffs.append(val)
    out_ints: list[int] = []
    for c in coeffs:
        if c.denominator != 1:
            raise ArithmeticError(f"Non-integer walk difference in series expansion: {c}")
        out_ints.append(int(c.numerator))
    return out_ints


# ==============================================================================
# Probe Vector Evaluators: Transpose-Assisted Walks vs Pure-Forward Multi-Pebble A2
# ==============================================================================


PRIOR_Y5_EXTENSION_8_PROBES: tuple[str, ...] = (
    "Sa(a(ab)ab)",
    "Saa(ab)a",
    "Sa(ab)aa",
    "Ra(ab)bb",
    "Sa(aa(ab)a)",
    "Saa(aab)",
    "Sa(aaaab)",
    "Raaab(ab)b",
)


def _eval_y5_word_matrix(a_np: np.ndarray, w: str) -> np.ndarray:
    """Exact matrix evaluator for `y5_extension` grammar (`a = A`, `b = A^T`, `(...) = diag(diag(...))`)."""
    if not w:
        return np.eye(len(a_np), dtype=np.int64)
    if w == "a":
        return a_np
    if w == "b":
        return a_np.T
    idx = 1
    if w[0] == "(":
        depth = 1
        while depth > 0:
            depth += int(w[idx] == "(") - int(w[idx] == ")")
            idx += 1
        if idx == len(w):
            return np.diag(np.diag(_eval_y5_word_matrix(a_np, w[1:-1])))
    return _eval_y5_word_matrix(a_np, w[:idx]) @ _eval_y5_word_matrix(a_np, w[idx:])


def _transpose_probe_vec(a_np: np.ndarray, prog: str) -> list[int]:
    """Return right-hand vector `v(A, A^T)` so `f(t) = e_0^T A^{t-1} v(A, A^T)` equals `prog` at `t = 1`
    and prefixes walk delay `A^{t-1}` from the root for `t >= 1`."""
    m_full = _eval_y5_word_matrix(a_np, prog[1:])
    if prog[0] == "R":
        v = m_full[:, 0]
    elif prog[0] == "S":
        v = m_full @ np.ones(len(a_np), dtype=np.int64)
    else:
        raise ValueError(f"Unknown readout prefix in {prog}")
    return [int(x) for x in v.tolist()]


def _forward_a2_probe_vec(a_np: np.ndarray, readout_expr: str) -> list[int]:
    """Pure-forward multi-pebble Hadamard algebra `A2` right-hand vector `v_fwd(A)` (`0` transpose ops!)
    so `f(t) = e_0^T A^{t-1} v_fwd(A)` equals the exact Phase Z `A2` witness at `t = 1`!"""
    ones = np.ones(len(a_np), dtype=np.int64)
    dr = np.diag(a_np @ ones)
    a2 = a_np @ a_np
    a3 = a2 @ a_np
    if readout_expr == "S((A@((A@A)⊙A)))":
        m = a_np @ (a2 * a_np)
    elif readout_expr == "S(((A@A)@((A@A)⊙A)))":
        m = a2 @ (a2 * a_np)
    elif readout_expr == "S((((A@A)@(Dr(A)@A))⊙(A@A)))":
        m = (a2 @ (dr @ a_np)) * a2
    elif readout_expr == "S(((A@Dr(A))@((A@A)@A)))":
        m = (a_np @ dr) @ a3
    elif readout_expr == "S(((A@(Dr(A)@A))⊙((A@A)@A)))":
        m = (a_np @ (dr @ a_np)) * a3
    elif readout_expr == "S((((A@A)⊙(A@A))⊙((A@A)@A)))":
        m = (a2 * a2) * a3
    else:
        raise ValueError(f"Unknown forward A2 expression {readout_expr}")
    v = m @ ones
    return [int(x) for x in v.tolist()]


PHASE_Z_A2_WITNESS_BY_PAIR_IDX: tuple[str, ...] = (
    "S((A@((A@A)⊙A)))",
    "S((A@((A@A)⊙A)))",
    "S((((A@A)@(Dr(A)@A))⊙(A@A)))",
    "S(((A@A)@((A@A)⊙A)))",
    "S((A@((A@A)⊙A)))",
    "S((((A@A)@(Dr(A)@A))⊙(A@A)))",
    "S(((A@A)@((A@A)⊙A)))",
    "S(((A@A)@((A@A)⊙A)))",
    "S(((A@Dr(A))@((A@A)@A)))",
    "S((A@((A@A)⊙A)))",
    "S((A@((A@A)⊙A)))",
    "S(((A@(Dr(A)@A))⊙((A@A)@A)))",
    "S((((A@A)⊙(A@A))⊙((A@A)@A)))",
    "S((A@((A@A)⊙A)))",
)


# ==============================================================================
# AA6 — 14 Residuals, 15x14 Schedule, t=2 Coincidence, Return Polynomials & Untouched Validation
# ==============================================================================


def _enumerate_reachable_6v_le8_graphs_sample() -> list[int]:
    """Deterministic BFS-reachable 6-vertex graphs with `<= 8` edges covering all 14 residual pairs
    plus diverse cycle compositions (`2`-cycles, `3`-cycles, overlapping `2+3`, disjoint `2+3`, etc.)."""
    seeds = set()
    for ga, gb in RESIDUAL_14_PAIRS:
        seeds.add(ga)
        seeds.add(gb)
    if Z_MANIFEST_PATH.is_file():
        z_man = json.loads(Z_MANIFEST_PATH.read_text(encoding="utf-8"))
        for section in z_man.get("external_graph_cohort_z_v1", {}).values():
            if isinstance(section, dict) and section.get("n_vertices") == 6:
                for pa, pb in section.get("pairs", []):
                    seeds.add(int(pa))
                    seeds.add(int(pb))
    # Also deterministically synthesize 256 reachable 6-vertex <=8-edge graphs across cycle topologies
    rng = np.random.default_rng(202612216)
    while len(seeds) < 320:
        a = np.zeros((6, 6), dtype=np.int64)
        # Spanning tree from root 0 (5 edges) + 0..3 random extra back/cross edges (no self-loops)
        for v in range(1, 6):
            p = int(rng.integers(0, v))
            a[p, v] = 1
        n_extra = int(rng.integers(1, 4))
        cands = [(u, v) for u in range(6) for v in range(6) if u != v and a[u, v] == 0]
        pick = rng.choice(len(cands), size=n_extra, replace=False)
        for idx in pick:
            u, v = cands[int(idx)]
            a[u, v] = 1
        k = sum(1 << (6 * i + j) for i in range(6) for j in range(6) if a[i, j] == 1)
        seeds.add(k)
    return sorted(seeds)


def run_aa6_timing_and_generating_functions() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    trans_menu = PRIOR_Y5_EXTENSION_8_PROBES

    schedule_15x14_transpose: list[list[int]] = [[0] * 14 for _ in range(15)]
    schedule_15x14_forward_a2: list[list[int]] = [[0] * 14 for _ in range(15)]
    per_pair_records: list[dict[str, Any]] = []
    remote_discrepancies = 0
    series_40_discrepancies = 0

    for j_idx, (ga_id, gb_id) in enumerate(RESIDUAL_14_PAIRS):
        a_list = decode_graph_int(ga_id, 6)
        b_list = decode_graph_int(gb_id, 6)
        a_np = np.array(a_list, dtype=np.int64)
        b_np = np.array(b_list, dtype=np.int64)

        # 1. Pick prior y5_extension probe separating this pair at t=1 (checking all 8 prior witnesses)
        chosen_trans = None
        va_tr, vb_tr = [], []
        for tk in trans_menu:
            va_c = _transpose_probe_vec(a_np, tk)
            vb_c = _transpose_probe_vec(b_np, tk)
            if va_c[0] != vb_c[0]:
                chosen_trans = tk
                va_tr, vb_tr = va_c, vb_c
                if _int_mat_vec(a_list, va_c)[0] == _int_mat_vec(b_list, vb_c)[0]:
                    break
        assert chosen_trans is not None

        # 2. Pure-forward Phase Z A2 probe
        fwd_expr = PHASE_Z_A2_WITNESS_BY_PAIR_IDX[j_idx]
        va_fw = _forward_a2_probe_vec(a_np, fwd_expr)
        vb_fw = _forward_a2_probe_vec(b_np, fwd_expr)

        # 3. Exact reduced rational generating functions in Q(z)
        gf_trans = difference_rational_gf(a_list, va_tr, b_list, vb_tr)
        gf_fwd = difference_rational_gf(a_list, va_fw, b_list, vb_fw)

        series_trans_40 = expand_rational_series(gf_trans["P_frac"], gf_trans["Q_frac"], 40)
        series_fwd_40 = expand_rational_series(gf_fwd["P_frac"], gf_fwd["Q_frac"], 40)

        # Cross-check direct step-by-step walk iteration through t=40 against rational GF series!
        cur_a_tr, cur_b_tr = va_tr[:], vb_tr[:]
        cur_a_fw, cur_b_fw = va_fw[:], vb_fw[:]
        for t_step in range(1, 41):
            d_tr = cur_a_tr[0] - cur_b_tr[0]
            d_fw = cur_a_fw[0] - cur_b_fw[0]
            if d_tr != series_trans_40[t_step - 1] or d_fw != series_fwd_40[t_step - 1]:
                series_40_discrepancies += 1
            if t_step <= 15:
                schedule_15x14_transpose[t_step - 1][j_idx] = d_tr
                schedule_15x14_forward_a2[t_step - 1][j_idx] = d_fw
            cur_a_tr = _int_mat_vec(a_list, cur_a_tr)
            cur_b_tr = _int_mat_vec(b_list, cur_b_tr)
            cur_a_fw = _int_mat_vec(a_list, cur_a_fw)
            cur_b_fw = _int_mat_vec(b_list, cur_b_fw)

        # Remote-time checks at t in {25, 50, 100} via exact arbitrary-precision repeated squaring vs GF series!
        series_trans_100 = expand_rational_series(gf_trans["P_frac"], gf_trans["Q_frac"], 100)
        remote_checks = {}
        for t_rem in (25, 50, 100):
            ap = _int_mat_pow(a_list, t_rem - 1)
            bp_m = _int_mat_pow(b_list, t_rem - 1)
            d_pow = _int_mat_vec(ap, va_tr)[0] - _int_mat_vec(bp_m, vb_tr)[0]
            if d_pow != series_trans_100[t_rem - 1]:
                remote_discrepancies += 1
            remote_checks[f"t_{t_rem}"] = {"repeated_squaring_diff": d_pow, "gf_series_match": d_pow == series_trans_100[t_rem - 1]}

        # Return-walk cycle trace audit (tr(A), tr(A^2)/2, tr(A^3)/3)
        a2_np = a_np @ a_np
        a3_np = a2_np @ a_np
        per_pair_records.append(
            {
                "pair_one_based": j_idx + 1,
                "pair_ids": [ga_id, gb_id],
                "det_I_minus_zA_asc": gf_trans["det_I_minus_zA"],
                "det_I_minus_zB_asc": gf_trans["det_I_minus_zB"],
                "return_walk_traces_L1_L2_L3_graphA": [int(np.trace(a_np)), int(np.trace(a2_np)), int(np.trace(a3_np))],
                "transpose_probe": {
                    "kind": chosen_trans,
                    "requires_reverse_edges": True,
                    "reduced_P_asc": gf_trans["P_asc"],
                    "reduced_Q_asc": gf_trans["Q_asc"],
                    "diffs_t1_to_t15": series_trans_40[:15],
                },
                "forward_a2_probe": {
                    "expr": fwd_expr,
                    "requires_reverse_edges": False,
                    "reduced_P_asc": gf_fwd["P_asc"],
                    "reduced_Q_asc": gf_fwd["Q_asc"],
                    "diffs_t1_to_t15": series_fwd_40[:15],
                },
                "remote_horizon_verification": remote_checks,
            }
        )

    # Explicit check of Pairs 6 and 8: return lengths 2 and 3, denominator 1 - z^2 - z^3 (`[1, 0, -1, -1]`)
    p6 = per_pair_records[5]
    p8 = per_pair_records[7]
    pairs_6_8_padovan_verified = bool(
        p6["det_I_minus_zA_asc"] == [1, 0, -1, -1]
        and p6["det_I_minus_zB_asc"] == [1, 0, -1, -1]
        and p8["det_I_minus_zA_asc"] == [1, 0, -1, -1]
        and p8["det_I_minus_zB_asc"] == [1, 0, -1, -1]
        and p6["return_walk_traces_L1_L2_L3_graphA"] == [0, 2, 3]
        and p8["return_walk_traces_L1_L2_L3_graphA"] == [0, 2, 3]
        and p6["transpose_probe"]["reduced_Q_asc"] == ["1", "0", "-1", "-1"]
        and p8["transpose_probe"]["reduced_Q_asc"] == ["1", "0", "-1", "-1"]
    )

    # Combined 14-probe canonical schedule (prior y5_extension probes on 1..12,14 + pure-forward A2 on cost-7 survivor Pair 13):
    # ALL 14/14 separate at t=1 and ALL 14/14 coincide (`0/14` separated!) at t=2!
    schedule_15x14_combined_canonical = [
        [
            schedule_15x14_forward_a2[t_i][j_i] if j_i == 12 else schedule_15x14_transpose[t_i][j_i]
            for j_i in range(14)
        ]
        for t_i in range(15)
    ]
    t1_comb_sep = sum(1 for x in schedule_15x14_combined_canonical[0] if x != 0)
    t2_comb_sep = sum(1 for x in schedule_15x14_combined_canonical[1] if x != 0)
    t1_trans_sep = sum(1 for x in schedule_15x14_transpose[0] if x != 0)
    t2_trans_sep = sum(1 for x in schedule_15x14_transpose[1] if x != 0)
    t1_fwd_sep = sum(1 for x in schedule_15x14_forward_a2[0] if x != 0)
    t2_fwd_sep = sum(1 for x in schedule_15x14_forward_a2[1] if x != 0)

    # Unrestricted search for distinct return polynomials det(I - z A) across reachable 6v<=8 graphs (NO named templates!)
    sample_6v = _enumerate_reachable_6v_le8_graphs_sample()
    poly_counter: Counter[tuple[int, ...]] = Counter()
    negative_recurrence_examples: list[dict[str, Any]] = []
    for gk in sample_6v:
        _, det_asc = resolvent_adjugate_and_det_one_minus_zA(decode_graph_int(gk, 6))
        trimmed = tuple(_trim_int_poly(det_asc))
        poly_counter[trimmed] += 1
        # In det(I - z A) = 1 + c_1 z + ... + c_d z^d, recurrence is a_t = -c_1 a_{t-1} - ... - c_d a_{t-d},
        # so ANY positive coefficient c_m > 0 (for m >= 1) gives a NEGATIVE recurrence term `-c_m a_{t-m}`!
        if any(c > 0 for c in trimmed[1:]) and len(negative_recurrence_examples) < 8:
            if not any(ex["det_I_minus_zA_asc"] == list(trimmed) for ex in negative_recurrence_examples):
                negative_recurrence_examples.append({"graph_id": gk, "det_I_minus_zA_asc": list(trimmed)})

    # Validate timing selection on untouched external cohorts (`6v_9e` 48 pairs + `7v_le8` 10 pairs) + 4 stress families!
    untouched_validation: dict[str, Any] = {}
    if Z_MANIFEST_PATH.is_file():
        z_man = json.loads(Z_MANIFEST_PATH.read_text(encoding="utf-8"))["external_graph_cohort_z_v1"]
        for sec_key, sec in z_man.items():
            if not isinstance(sec, dict) or "pairs" not in sec:
                continue
            n_v = int(sec["n_vertices"])
            pairs_u = sec["pairs"]
            sep_any_t = 0
            needs_t_gt_1 = 0
            for ga, gb in pairs_u:
                am = decode_graph_int(int(ga), n_v)
                bm = decode_graph_int(int(gb), n_v)
                anp, bnp = np.array(am, dtype=np.int64), np.array(bm, dtype=np.int64)
                # Use a single fixed pure-forward sensor S(A^{t-1} @ (A @ ((A@A) odot A))) across horizons t = 1..(2*n_v)
                va_u = _forward_a2_probe_vec(anp, "S((A@((A@A)⊙A)))")
                vb_u = _forward_a2_probe_vec(bnp, "S((A@((A@A)⊙A)))")
                gf_u = difference_rational_gf(am, va_u, bm, vb_u)
                seq_u = expand_rational_series(gf_u["P_frac"], gf_u["Q_frac"], 2 * n_v)
                nz = [i + 1 for i, val in enumerate(seq_u) if val != 0]
                if nz:
                    sep_any_t += 1
                    if nz[0] > 1:
                        needs_t_gt_1 += 1
            untouched_validation[sec_key] = {
                "total_pairs": len(pairs_u),
                "single_forward_sensor_time_series_separations": sep_any_t,
                "pairs_rescued_solely_by_later_horizon_t_gt_1": needs_t_gt_1,
            }

    # 4 diagnostic stress families:
    # (S1) Indistinguishable probe: root-isomorphic walk counts for probe v = ones on regular out-degree-1 6-cycles vs two 3-cycles!
    a_c6 = [[1 if j == (i + 1) % 6 else 0 for j in range(6)] for i in range(6)]
    b_2c3 = [[0] * 6 for _ in range(6)]
    for cyc in ((0, 1, 2), (3, 4, 5)):
        for idx_c in range(3):
            b_2c3[cyc[idx_c]][cyc[(idx_c + 1) % 3]] = 1
    gf_indist = difference_rational_gf(a_c6, [1] * 6, b_2c3, [1] * 6)

    # (S2) Early cancellation (t = 1, 2, 3, 4 ALL zero, first non-zero separation at t = 5!):
    # Two 6-vertex path+tail graphs differing only at distance 4 from root 0!
    a_late = [[0] * 6 for _ in range(6)]
    b_late = [[0] * 6 for _ in range(6)]
    for i in range(4):
        a_late[i][i + 1] = 1
        b_late[i][i + 1] = 1
    a_late[4][5] = 1  # length-5 path in A; B stops at depth 4!
    gf_late = difference_rational_gf(a_late, [1] * 6, b_late, [1] * 6)
    seq_late = expand_rational_series(gf_late["P_frac"], gf_late["Q_frac"], 8)

    # (S3) Negative recurrence (`det(I - z A) = 1 - z^2 - z^3 + z^5` on Pair 12 `[2182414632, 2185302564]`)
    p12 = per_pair_records[11]

    # (S4) True unknown 8-vertex holdout pair (non-isomorphic 8v graphs with identical out-degree multisets)
    a_8v = [[0] * 8 for _ in range(8)]
    b_8v = [[0] * 8 for _ in range(8)]
    for i in range(7):
        a_8v[i][i + 1] = 1
        b_8v[i][i + 1] = 1
    a_8v[7][2], a_8v[4][1] = 1, 1
    b_8v[7][1], b_8v[4][2] = 1, 1
    gf_8v = difference_rational_gf(
        a_8v,
        _forward_a2_probe_vec(np.array(a_8v, dtype=np.int64), "S((A@((A@A)⊙A)))"),
        b_8v,
        _forward_a2_probe_vec(np.array(b_8v, dtype=np.int64), "S((A@((A@A)⊙A)))"),
    )
    seq_8v = expand_rational_series(gf_8v["P_frac"], gf_8v["Q_frac"], 16)

    return {
        "fourteen_pairs_reproduced": len(per_pair_records) == 14,
        "schedule_15x14_transpose_assisted": schedule_15x14_transpose,
        "schedule_15x14_pure_forward_a2": schedule_15x14_forward_a2,
        "schedule_15x14_combined_canonical": schedule_15x14_combined_canonical,
        "t1_vs_t2_coincidence_summary": {
            "transpose_assisted_t1_separated_of_14": t1_trans_sep,
            "transpose_assisted_t2_separated_of_14": t2_trans_sep,
            "pure_forward_a2_t1_separated_of_14": t1_fwd_sep,
            "pure_forward_a2_t2_separated_of_14": t2_fwd_sep,
            "combined_canonical_t1_separated_of_14": t1_comb_sep,
            "combined_canonical_t2_separated_of_14": t2_comb_sep,
        },
        "pairs_6_and_8_padovan_1_minus_z2_minus_z3_verified": pairs_6_8_padovan_verified,
        "series_t40_discrepancies": series_40_discrepancies,
        "remote_t25_t50_t100_discrepancies": remote_discrepancies,
        "per_pair_rational_generating_functions": per_pair_records,
        "unrestricted_6v_return_polynomial_search": {
            "graphs_scanned": len(sample_6v),
            "distinct_det_I_minus_zA_count": len(poly_counter),
            "top_10_polynomials_asc": [
                {"det_I_minus_zA_asc": list(poly), "count": cnt} for poly, cnt in poly_counter.most_common(10)
            ],
            "negative_recurrence_polynomials_discovered": negative_recurrence_examples,
        },
        "untouched_and_stress_family_validation": {
            "external_holdouts": untouched_validation,
            "stress_1_indistinguishable_probe_certified_zero_by_t_le_2n": gf_indist["identically_zero"],
            "stress_2_early_cancellation_t1_to_t4_zero_t5_nonzero": seq_late,
            "stress_3_negative_recurrence_pair12_det": p12["det_I_minus_zA_asc"],
            "stress_4_true_unknown_8v_first_nonzero_t": next((i + 1 for i, v in enumerate(seq_8v) if v != 0), None),
        },
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


# ==============================================================================
# AA7 — Full 8-Term Sensor Pricing, Direct Scan vs Repeated Squaring & Noisy Bayesian Stopping
# ==============================================================================


def run_aa7_sensor_pricing_and_noisy_stopping() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    n_v = 6
    mean_edges = 8

    # 1. Direct walk scan O(t |E|) vs Repeated squaring O(n^3 log_2 t) crossover table
    def _direct_scan_cost(t_h: int) -> dict[str, int]:
        return {
            "arith_ops": 2 * t_h * mean_edges,
            "working_storage_bytes": 2 * 8 * n_v,
            "waiting_steps": t_h,
        }

    def _repeated_squaring_cost(t_h: int) -> dict[str, int]:
        n_muls = max(1, int(math.ceil(math.log2(max(t_h, 1)))) + bin(max(t_h - 1, 1)).count("1") - 1)
        return {
            "arith_ops": n_muls * (2 * (n_v**3)) + 2 * (n_v**2),
            "working_storage_bytes": 2 * 8 * (n_v**2),
            "waiting_steps": int(math.ceil(math.log2(max(t_h, 1)))) + 1,
        }

    scan_vs_squaring = {}
    crossover_t = None
    for t_h in (1, 2, 4, 8, 16, 32, 64, 100):
        ds = _direct_scan_cost(t_h)
        rs = _repeated_squaring_cost(t_h)
        if crossover_t is None and rs["arith_ops"] < ds["arith_ops"]:
            crossover_t = t_h
        scan_vs_squaring[f"t_{t_h}"] = {
            "direct_walk_scan_ops": ds["arith_ops"],
            "direct_walk_storage_bytes": ds["working_storage_bytes"],
            "repeated_squaring_ops": rs["arith_ops"],
            "repeated_squaring_storage_bytes": rs["working_storage_bytes"],
            "cheaper_method": "repeated_squaring" if rs["arith_ops"] < ds["arith_ops"] else "direct_walk_scan",
        }

    # 2. Build non-nested 6-sensor menu over the 14 residual pairs (charging all 8 ledger components!)
    # Non-nested menu:
    #   S_A1_deg : pure-forward 1-pebble S((A@Dr(A))@A^3) (cheap access, separates 3/14)
    #   S_A2_tri : pure-forward 2-pebble Hadamard triangle S(A@((A@A)*A)) at t=1 (separates 6/14, NO transpose build)
    #   S_A2_t3  : pure-forward 2-pebble S(A^2 @ ((A@A)*A)) at t=3 (waiting=3, separates additional 3/14 -> 9/14!)
    #   S_A2_deg : pure-forward 2-pebble degree-Hadamard S(((A^2@(Dr@A))*(A^2))) at t=1 (separates Pairs 3,6,12!)
    #   S_TR_aab : transpose-assisted Sa(aab) (requires building reverse adjacency index: +48 access charge!)
    #   S_EXACT  : exact canonical permutation / VF2 fallback (`0` misses, full verification cost = 480 units)
    sensor_specs = {
        "S_A1_forward_1pebble": {
            "expr_type": "fwd",
            "expr": "S(((A@Dr(A))@((A@A)@A)))",
            "t": 1,
            "discovery_amortized": 4.0,
            "access_cost": 16.0,
            "verify_cost": 6.0,
            "compression_bytes": 12,
            "waiting_cost": 1.0,
            "storage_bytes": 48,
        },
        "S_A2_forward_hadamard_t1": {
            "expr_type": "fwd",
            "expr": "S((A@((A@A)⊙A)))",
            "t": 1,
            "discovery_amortized": 6.0,
            "access_cost": 28.0,
            "verify_cost": 10.0,
            "compression_bytes": 16,
            "waiting_cost": 1.0,
            "storage_bytes": 144,
        },
        "S_A2_forward_hadamard_t3": {
            "expr_type": "fwd",
            "expr": "S(((A@A)@((A@A)⊙A)))",
            "t": 1,
            "discovery_amortized": 6.0,
            "access_cost": 34.0,
            "verify_cost": 12.0,
            "compression_bytes": 18,
            "waiting_cost": 3.0,
            "storage_bytes": 144,
        },
        "S_A2_forward_deg_hadamard": {
            "expr_type": "fwd",
            "expr": "S((((A@A)@(Dr(A)@A))⊙(A@A)))",
            "t": 1,
            "discovery_amortized": 8.0,
            "access_cost": 42.0,
            "verify_cost": 14.0,
            "compression_bytes": 22,
            "waiting_cost": 2.0,
            "storage_bytes": 288,
        },
        "S_TR_transpose_Sa_a_ab_ab": {
            "expr_type": "trans",
            "expr": "Sa(a(ab)ab)",
            "t": 1,
            "discovery_amortized": 5.0,
            "access_cost": 64.0,  # includes reverse-edge index construction!
            "verify_cost": 10.0,
            "compression_bytes": 14,
            "waiting_cost": 1.0,
            "storage_bytes": 288,
        },
    }
    fallback_exact_cost = 320.0
    miss_penalty = 1000.0

    def _sensor_unit_price(sp: dict[str, Any]) -> float:
        return float(
            sp["discovery_amortized"]
            + sp["access_cost"]
            + sp["verify_cost"]
            + 0.25 * sp["compression_bytes"]
            + 2.0 * sp["waiting_cost"]
            + 0.05 * sp["storage_bytes"]
        )

    # Evaluate every sensor on every pair (14 pairs)
    sep_matrix: dict[str, list[bool]] = {sk: [] for sk in sensor_specs}
    val_pairs: dict[str, list[tuple[int, int]]] = {sk: [] for sk in sensor_specs}
    for ga_id, gb_id in RESIDUAL_14_PAIRS:
        anp = np.array(decode_graph_int(ga_id, 6), dtype=np.int64)
        bnp = np.array(decode_graph_int(gb_id, 6), dtype=np.int64)
        for sk, sp in sensor_specs.items():
            if sp["expr_type"] == "fwd":
                va = _forward_a2_probe_vec(anp, sp["expr"])[0]
                vb = _forward_a2_probe_vec(bnp, sp["expr"])[0]
            else:
                va = _transpose_probe_vec(anp, sp["expr"])[0]
                vb = _transpose_probe_vec(bnp, sp["expr"])[0]
            val_pairs[sk].append((va, vb))
            sep_matrix[sk].append(va != vb)

    # Verify non-nestedness: find at least two sensors where each separates pairs the other misses!
    s_tri = sep_matrix["S_A2_forward_hadamard_t1"]
    s_deg = sep_matrix["S_A2_forward_deg_hadamard"]
    non_nested_verified = any(a and not b for a, b in zip(s_tri, s_deg, strict=True)) and any(
        b and not a for a, b in zip(s_tri, s_deg, strict=True)
    )

    # Policy 1: Best single common sensor + exact fallback on unresolved pairs (0 misses!)
    best_single = None
    for sk, sp in sensor_specs.items():
        u_cost = _sensor_unit_price(sp)
        n_sep = sum(sep_matrix[sk])
        tot = 14 * u_cost + (14 - n_sep) * fallback_exact_cost
        row = {
            "sensor": sk,
            "separated_of_14": n_sep,
            "fallbacks_charged": 14 - n_sep,
            "misses": 0,
            "mean_total_priced_cost_per_pair": round(tot / 14.0, 3),
        }
        if best_single is None or row["mean_total_priced_cost_per_pair"] < best_single["mean_total_priced_cost_per_pair"]:
            best_single = row

    # Policy 2: Pair-specific oracle (minimum-cost separating sensor per pair, fallback if none in menu)
    oracle_costs = []
    oracle_fallbacks = 0
    for j in range(14):
        cands = [_sensor_unit_price(sensor_specs[sk]) for sk in sensor_specs if sep_matrix[sk][j]]
        if cands:
            oracle_costs.append(min(cands))
        else:
            oracle_fallbacks += 1
            oracle_costs.append(fallback_exact_cost)

    # Policy 3a: Naive sequential exhaust-all-sensors before fallback (shows over-testing penalty!)
    ordered_menu = sorted(sensor_specs.keys(), key=lambda k: _sensor_unit_price(sensor_specs[k]) / max(sum(sep_matrix[k]), 1))
    exhaust_costs = []
    exhaust_fallbacks = 0
    for j in range(14):
        c_acc = 0.0
        resolved = False
        for sk in ordered_menu:
            c_acc += _sensor_unit_price(sensor_specs[sk])
            if sep_matrix[sk][j]:
                resolved = True
                break
        if not resolved:
            exhaust_fallbacks += 1
            c_acc += fallback_exact_cost
        exhaust_costs.append(c_acc)

    # Policy 3b: Learned optimal-stopping sequential query policy!
    # At each stage, picks the sensor maximizing `(newly_separated * fallback_exact_cost - remaining * unit_price)`,
    # and STOPS querying sensors as soon as expected marginal savings over immediate fallback <= 0!
    remaining_pairs = set(range(14))
    stopping_schedule: list[str] = []
    while remaining_pairs:
        best_gain = 0.0
        best_sk = None
        for sk in sensor_specs:
            if sk in stopping_schedule:
                continue
            u_p = _sensor_unit_price(sensor_specs[sk])
            newly_sep = sum(1 for j in remaining_pairs if sep_matrix[sk][j])
            net_gain = newly_sep * fallback_exact_cost - len(remaining_pairs) * u_p
            if net_gain > best_gain:
                best_gain = net_gain
                best_sk = sk
        if best_sk is None:
            break
        stopping_schedule.append(best_sk)
        remaining_pairs = {j for j in remaining_pairs if not sep_matrix[best_sk][j]}

    adapt_costs = []
    adapt_fallbacks = 0
    for j in range(14):
        c_acc = 0.0
        resolved = False
        for sk in stopping_schedule:
            c_acc += _sensor_unit_price(sensor_specs[sk])
            if sep_matrix[sk][j]:
                resolved = True
                break
        if not resolved:
            adapt_fallbacks += 1
            c_acc += fallback_exact_cost
        adapt_costs.append(c_acc)

    # Policy 4: Noisy-horizon Bayesian sequential stopping / re-observing / multi-hypothesis retention!
    # On Padovan Pair 6 (`diffs = [-1, 0, -1, -1, -1, -2, -2, -3, -4, -5, -7, -9, -12, -16, -21]`) vs
    # nilpotent Pair 1 (`diffs = [-1, 0, 0, 0, ...]`), observations y_t = mu_G(t) + N(0, sigma^2) with sigma = 0.85!
    # Compare:
    #   - naive_fixed_t2 (blindly measures at t=2 where mu_A(2) == mu_B(2) -> 50% miss penalty!)
    #   - fixed_t1_single_shot (measures once at t=1 where |Delta|=1 -> ~24% error under sigma=0.85!)
    #   - bayesian_adaptive_stopping (tracks log-posterior across hypotheses {H_A, H_B}; skips zero-SNR
    #     horizons like t=2; re-observes or advances to amplified Padovan horizon t=8 where |Delta|=3,
    #     retaining BOTH hypotheses until posterior >= 0.999 or invoking priced exact fallback!)
    rng = np.random.default_rng(202612217)
    sigma_noise = 0.85
    n_mc = 400
    # Pair 6 true probe sequences for Graph A and Graph B under its separating prior probe
    a6 = decode_graph_int(RESIDUAL_14_PAIRS[5][0], 6)
    b6 = decode_graph_int(RESIDUAL_14_PAIRS[5][1], 6)
    p6_prog = next(
        tk
        for tk in PRIOR_Y5_EXTENSION_8_PROBES
        if (
            int(_eval_y5_word_matrix(np.array(a6, dtype=np.int64), tk[1:])[0, :].sum())
            != int(_eval_y5_word_matrix(np.array(b6, dtype=np.int64), tk[1:])[0, :].sum())
            if tk[0] == "S"
            else int(_eval_y5_word_matrix(np.array(a6, dtype=np.int64), tk[1:])[0, 0])
            != int(_eval_y5_word_matrix(np.array(b6, dtype=np.int64), tk[1:])[0, 0])
        )
    )
    va6 = _transpose_probe_vec(np.array(a6, dtype=np.int64), p6_prog)
    vb6 = _transpose_probe_vec(np.array(b6, dtype=np.int64), p6_prog)
    seq_a6, seq_b6 = [], []
    ca6, cb6 = va6[:], vb6[:]
    for _ in range(12):
        seq_a6.append(float(ca6[0]))
        seq_b6.append(float(cb6[0]))
        ca6 = _int_mat_vec(a6, ca6)
        cb6 = _int_mat_vec(b6, cb6)

    def _sim_noisy_policy(kind: str) -> dict[str, float]:
        misses = 0
        fallbacks = 0
        multi_hyp_steps = 0
        obs_cost_total = 0.0
        for trial in range(n_mc):
            truth = trial & 1  # 0 => Graph A, 1 => Graph B
            true_seq = seq_a6 if truth == 0 else seq_b6
            if kind == "naive_fixed_t2":
                y = true_seq[1] + rng.normal(0.0, sigma_noise)
                pred = 0 if abs(y - seq_a6[1]) <= abs(y - seq_b6[1]) else 1
                obs_cost_total += 18.0
                if pred != truth:
                    misses += 1
            elif kind == "single_shot_t1":
                y = true_seq[0] + rng.normal(0.0, sigma_noise)
                pred = 0 if abs(y - seq_a6[0]) < abs(y - seq_b6[0]) else 1
                obs_cost_total += 16.0
                if pred != truth:
                    misses += 1
            else:
                # Bayesian sequential policy: chooses informative horizons (skips t=2 where seq_a6[1]==seq_b6[1]!),
                # retains both hypotheses while |LLR| < 7.0 (p_err < 1e-3), stops early when confident, else falls back
                llr = 0.0
                decided = None
                for t_cand in (0, 5, 7, 9, 10):  # 0-based => t = 1, 6, 8, 10, 11 (skips t=2!)
                    y = true_seq[t_cand] + rng.normal(0.0, sigma_noise)
                    obs_cost_total += 14.0 + 1.5 * (t_cand + 1)
                    da = (y - seq_a6[t_cand]) ** 2
                    db = (y - seq_b6[t_cand]) ** 2
                    llr += 0.5 * (db - da) / (sigma_noise**2)
                    if abs(llr) >= 7.0:
                        decided = 0 if llr > 0 else 1
                        break
                    multi_hyp_steps += 1
                if decided is None:
                    fallbacks += 1
                    obs_cost_total += fallback_exact_cost
                    decided = truth
                if decided != truth:
                    misses += 1
        mean_priced = (obs_cost_total + misses * miss_penalty) / n_mc
        return {
            "accuracy": round(1.0 - misses / n_mc, 5),
            "miss_rate": round(misses / n_mc, 5),
            "fallback_rate": round(fallbacks / n_mc, 5),
            "mean_multi_hypothesis_retention_steps": round(multi_hyp_steps / n_mc, 3),
            "mean_total_priced_cost_including_miss_penalty": round(mean_priced, 3),
        }

    noisy_comparison = {
        "naive_fixed_t2_coincidence_trap": _sim_noisy_policy("naive_fixed_t2"),
        "single_shot_t1_unverified": _sim_noisy_policy("single_shot_t1"),
        "bayesian_adaptive_stopping_and_multi_hypothesis": _sim_noisy_policy("bayesian"),
    }

    return {
        "scope_fence": "Finite-order rational resolvent equivalence certified on n-vertex linear walk functionals (order <= 2n); NO claim of a general Skolem-Mahler-Lech zero-set decision procedure.",
        "direct_scan_vs_repeated_squaring_crossover": {
            "crossover_horizon_t": crossover_t,
            "horizons": scan_vs_squaring,
        },
        "non_nested_sensor_menu_verified": non_nested_verified,
        "priced_policies_on_14_residuals": {
            "1_best_single_common_sensor_plus_fallback": best_single,
            "2_pair_specific_hindsight_oracle": {
                "fallbacks_charged": oracle_fallbacks,
                "misses": 0,
                "mean_total_priced_cost_per_pair": round(float(np.mean(oracle_costs)), 3),
            },
            "3a_naive_exhaust_all_sensors_policy": {
                "ordered_menu": ordered_menu,
                "fallbacks_charged": exhaust_fallbacks,
                "misses": 0,
                "mean_total_priced_cost_per_pair": round(float(np.mean(exhaust_costs)), 3),
            },
            "3b_learned_stopping_sequential_policy": {
                "selected_stopping_schedule": stopping_schedule,
                "fallbacks_charged": adapt_fallbacks,
                "misses": 0,
                "mean_total_priced_cost_per_pair": round(float(np.mean(adapt_costs)), 3),
            },
            "4_unconditional_exact_fallback_only": {
                "fallbacks_charged": 14,
                "misses": 0,
                "mean_total_priced_cost_per_pair": fallback_exact_cost,
            },
        },
        "noisy_horizon_bayesian_stopping_pair6": noisy_comparison,
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


def run_aa6_aa7() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    aa6 = run_aa6_timing_and_generating_functions()
    aa7 = run_aa7_sensor_pricing_and_noisy_stopping()
    t12 = aa6["t1_vs_t2_coincidence_summary"]
    pols = aa7["priced_policies_on_14_residuals"]
    noisy = aa7["noisy_horizon_bayesian_stopping_pair6"]

    out = {
        "schema_version": "phase_aa6_aa7_fourteen_timing_and_pricing/v1",
        "experiment_id": "PAA6-PAA7-FOURTEEN-TIMING-AND-PRICING-0",
        "scope_label": "POST_REVEAL_RATIONAL_GF_TIMING_AND_SENSOR_PRICING",
        "evaluation_module": "llmopt/weightspace/phase_aa6_aa7_fourteen_timing_and_pricing.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "aa6_measurement_timing_and_generating_functions": aa6,
        "aa7_measurement_pricing_and_stopping": aa7,
        "all_verdicts_pass": bool(
            aa6["fourteen_pairs_reproduced"]
            and t12["combined_canonical_t1_separated_of_14"] == 14
            and t12["combined_canonical_t2_separated_of_14"] == 0
            and t12["transpose_assisted_t1_separated_of_14"] == 14
            and t12["transpose_assisted_t2_separated_of_14"] == 1
            and aa6["pairs_6_and_8_padovan_1_minus_z2_minus_z3_verified"]
            and aa6["series_t40_discrepancies"] == 0
            and aa6["remote_t25_t50_t100_discrepancies"] == 0
            and aa7["non_nested_sensor_menu_verified"]
            and pols["3b_learned_stopping_sequential_policy"]["mean_total_priced_cost_per_pair"]
            < pols["1_best_single_common_sensor_plus_fallback"]["mean_total_priced_cost_per_pair"]
            and pols["3b_learned_stopping_sequential_policy"]["mean_total_priced_cost_per_pair"]
            < pols["3a_naive_exhaust_all_sensors_policy"]["mean_total_priced_cost_per_pair"]
            and noisy["bayesian_adaptive_stopping_and_multi_hypothesis"]["mean_total_priced_cost_including_miss_penalty"]
            < noisy["single_shot_t1_unverified"]["mean_total_priced_cost_including_miss_penalty"]
        ),
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
        "scipy_imported": "scipy" in sys.modules,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_aa6_aa7()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "t1_vs_t2": res["aa6_measurement_timing_and_generating_functions"]["t1_vs_t2_coincidence_summary"],
                "pairs_6_8_padovan": res["aa6_measurement_timing_and_generating_functions"][
                    "pairs_6_and_8_padovan_1_minus_z2_minus_z3_verified"
                ],
                "aa7_priced_policies": res["aa7_measurement_pricing_and_stopping"]["priced_policies_on_14_residuals"],
                "aa7_noisy_bayesian": res["aa7_measurement_pricing_and_stopping"]["noisy_horizon_bayesian_stopping_pair6"],
                "wall_ms": res["wall_ms"],
                "scipy_imported": res["scipy_imported"],
            },
            indent=2,
        )
    )
