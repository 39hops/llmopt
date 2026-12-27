"""Standalone Isolated Subprocess Deployment Learner for Synthesis 13.

Launched in `/tmp` via `python -I -S -P -O` (`0` repository imports, `0` filesystem calls,
`0` removable `assert` statements, `0` built-in `hash()`).

Receives ONLY:
  - `budget_cc` (integer centicredits, e.g. `10000` = `100.00` credits),
  - `prices_cc` (`obs`, `fit`, `policy`, `search`, `verify`, `priv`, `tx`, `ret`, optional `veto`),
  - `forecast_weights_8` (forecast frequencies for the 8 anonymous channels before question arrival),
  - `hardware_limits` (`max_priv_per_side=2`, `max_tx_per_side_tick=1`, `max_ret_bits=3`),
  - `declared_promise` (`"RM2_DEGREE_LE_2"`, `"RM1_DEGREE_LE_1"`, or `"UNRESTRICTED_BOOLEAN"`),
  - `policy_mode` (`"learned_linear_value"`, `"fixed_action"`, `"passive_matched"`, `"random_affordable"`),
  - `frozen_policy_weights` (serialized contextual value weights learned ONLY on the 72 dev machines),
  - optional `legacy_record_4096` (ONLY for the separately named `preserve_legacy_2bit_variant`).

Queries calibration histories strictly one-by-one over stdin/stdout JSON-RPC (`probe_history`),
never seeing the generator, seed, latent regime, unseen labels, future question, or test scores.
"""

from __future__ import annotations

from functools import lru_cache
import itertools
import json
import random
import sys
import time
from typing import Any, Sequence


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ==============================================================================
# 1. Exact 79-Monomial RM(2, 12) & 13-Monomial RM(1, 12) GF(2) Basis Tables
# ==============================================================================

PAIR_INDICES_66: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(12) for j in range(i + 1, 12)
)


def _build_phi79_table() -> tuple[int, ...]:
    out: list[int] = []
    for u in range(4096):
        mask = 1  # bit 0: constant 1
        for i in range(12):
            if (u >> i) & 1:
                mask |= 1 << (1 + i)
        idx = 13
        for i, j in PAIR_INDICES_66:
            if ((u >> i) & 1) and ((u >> j) & 1):
                mask |= 1 << idx
            idx += 1
        out.append(mask)
    return tuple(out)


ALL_4096_MASK: int = (1 << 4096) - 1


def _build_input_and_monomial_bitplanes() -> tuple[tuple[int, ...], tuple[int, ...]]:
    in_planes: list[int] = []
    for b in range(12):
        m = 0
        for u in range(4096):
            if (u >> b) & 1:
                m |= 1 << u
        in_planes.append(m)
    mono_planes: list[int] = [ALL_4096_MASK]
    for i in range(12):
        mono_planes.append(in_planes[i])
    for i, j in PAIR_INDICES_66:
        mono_planes.append(in_planes[i] & in_planes[j])
    return tuple(in_planes), tuple(mono_planes)


INPUT_BITPLANE_12, MONOMIAL_BITPLANE_79 = _build_input_and_monomial_bitplanes()


def _eval_poly79_bitplane(poly_mask: int) -> int:
    acc = 0
    pm = poly_mask
    while pm:
        lsb = pm & -pm
        idx = lsb.bit_length() - 1
        acc ^= MONOMIAL_BITPLANE_79[idx]
        pm ^= lsb
    return acc


PHI79_4096: tuple[int, ...] = _build_phi79_table()
WEIGHT_LE_1_HISTORIES_13: tuple[int, ...] = (0,) + tuple(1 << i for i in range(12))
WEIGHT_2_HISTORIES_66: tuple[int, ...] = tuple((1 << i) | (1 << j) for i, j in PAIR_INDICES_66)
FULL_ACTIVE_RM2_79: tuple[int, ...] = WEIGHT_LE_1_HISTORIES_13 + WEIGHT_2_HISTORIES_66
EXPLORATORY_W2_PAIRS_8: tuple[tuple[int, int], ...] = (
    (0, 6),
    (1, 7),
    (2, 8),
    (3, 9),
    (0, 3),
    (6, 9),
    (4, 10),
    (5, 11),
)
EXPLORATORY_STAGE1_21: tuple[int, ...] = WEIGHT_LE_1_HISTORIES_13 + tuple(
    (1 << i) | (1 << j) for i, j in EXPLORATORY_W2_PAIRS_8
)


def affine_subflat_rm2_probes(h_rows: Sequence[int]) -> list[int]:
    """Returns exact RM(2, 12 - R) weight-<=2 probes spanning the linear subspace
    `S_0 = {u in {0,1}^12 : <h, u> == 0 for all h in h_rows}`.
    Dimensions: R=1 -> 67, R=2 -> 56, R=3 -> 46.
    """
    rref_h = _rref_12bit(h_rows)
    piv_cols: list[int] = [r.bit_length() - 1 for r in rref_h]
    piv_set = set(piv_cols)
    # Construct 12 - R basis vectors `d_f` of `ker(H)` (one per free column `f not in piv_set`):
    ker_basis: list[int] = []
    for f in range(12):
        if f in piv_set:
            continue
        vec = 1 << f
        for r, p_col in zip(rref_h, piv_cols):
            if (r >> f) & 1:
                vec |= 1 << p_col
        ker_basis.append(vec)

    probes = [0]
    for d in ker_basis:
        probes.append(d)
    for ia in range(len(ker_basis)):
        da = ker_basis[ia]
        for ib in range(ia + 1, len(ker_basis)):
            probes.append(da ^ ker_basis[ib])
    return probes


def choose_subflat_defining_rows(
    probe_log: Sequence[tuple[int, int]],
    weights_8: Sequence[float],
    r_sub: int,
) -> tuple[list[int], int]:
    """Selects `r_sub in {1, 2, 3}` linearly independent defining rows `(h_1, ...)` from
    Stage-1 weight-<=1 observations so `h_1` is a single-sender (`<= 6` taps, `tx=1, p<=1`)
    linear gradient of the highest-weight sensitive channel (`<= 6` Stage-1 weight-1 probes outside!).
    Returns `(h_rows, side_with_latch)` where `side_with_latch in {0, 1}`.
    """
    obs_map = dict(probe_log)
    y0 = obs_map.get(0, 0)
    # Compute 12-bit linear gradient `g_k` per channel `k`:
    best_single_side = (-1.0, 0, 1)  # (weight, side, mask12)
    for k in range(8):
        gk = 0
        for i in range(12):
            if i in obs_map or (1 << i) in obs_map:
                yi = obs_map.get(1 << i, y0)
                if ((yi ^ y0) >> k) & 1:
                    gk |= 1 << i
        ga = gk & 63
        gb = (gk >> 6) & 63
        if ga != 0 and (weights_8[k], -ga.bit_count()) > (best_single_side[0], -7):
            if weights_8[k] > best_single_side[0]:
                best_single_side = (weights_8[k], 0, ga)
        if gb != 0 and weights_8[k] > best_single_side[0]:
            best_single_side = (weights_8[k], 1, gb << 6)

    _w, latch_side, h1 = best_single_side
    rows: list[int] = [h1]
    # Add `r_sub - 1` single-coordinate rows (preferring bits ALREADY set in `h1` so ZERO additional
    # weight-1 Stage-1 probes fall outside `S_0`!):
    set_bits = [i for i in range(12) if ((h1 >> i) & 1) == 1]
    other_bits = [i for i in range(12) if ((h1 >> i) & 1) == 0]
    for cand_bit in set_bits + other_bits:
        if len(rows) >= r_sub:
            break
        m_c = 1 << cand_bit
        if len(_rref_12bit(rows + [m_c])) > len(rows):
            rows.append(m_c)
    return rows, latch_side


def subflat_rm2_probes(zero_coord_indices: Sequence[int]) -> list[int]:
    """Coordinate specialization of `affine_subflat_rm2_probes`."""
    return affine_subflat_rm2_probes([1 << i for i in zero_coord_indices])


def fit_rm_gf2_8channels(
    observations: Sequence[tuple[int, int]],
    declared_promise: str,
) -> dict[str, Any]:
    """Exact GF(2) solver + nullspace extractor across all 8 anonymous channels.

    Returns per-channel 4096-bit `known_mask`, `val1_mask`, `val0_mask`, `theta0`,
    `nullspace_basis`, and `promise_consistent`.
    """
    if declared_promise == "UNRESTRICTED_BOOLEAN":
        obs_map: dict[int, int] = {}
        consistent = True
        for u, y8 in observations:
            if u in obs_map and obs_map[u] != y8:
                consistent = False
            obs_map[u] = y8
        known_all = 0
        val1_by_k = [0] * 8
        for u, y8 in obs_map.items():
            bit_u = 1 << u
            known_all |= bit_u
            for k in range(8):
                if (y8 >> k) & 1:
                    val1_by_k[k] |= bit_u
        val0_by_k = [known_all & ~val1_by_k[k] for k in range(8)]
        return {
            "promise_consistent": consistent,
            "dim": 4096,
            "rank": len(obs_map),
            "null_dim": 4096 - len(obs_map),
            "theta0_8": [0] * 8,
            "null_basis": [],
            "known_masks_8": [known_all] * 8,
            "val1_masks_8": val1_by_k,
            "val0_masks_8": val0_by_k,
        }

    dim = 13 if declared_promise == "RM1_DEGREE_LE_1" else 79
    dim_mask = (1 << dim) - 1

    # True full-RREF Gaussian elimination over GF(2) (eliminating ALL existing pivots q > p AND q < p!):
    pivots: dict[int, tuple[int, int]] = {}
    consistent = True
    for u, y8 in observations:
        row = PHI79_4096[u] & dim_mask
        rhs = int(y8) & 0xFF
        for q in sorted(pivots.keys(), reverse=True):
            if (row >> q) & 1:
                prow, prhs = pivots[q]
                row ^= prow
                rhs ^= prhs
        if row == 0:
            if rhs != 0:
                consistent = False
            continue
        p = row.bit_length() - 1
        new_pivs: dict[int, tuple[int, int]] = {}
        for q, (qrow, qrhs) in pivots.items():
            if (qrow >> p) & 1:
                qrow ^= row
                qrhs ^= rhs
            new_pivs[q] = (qrow, qrhs)
        new_pivs[p] = (row, rhs)
        pivots = new_pivs

    if not consistent:
        return {
            "promise_consistent": False,
            "dim": dim,
            "rank": len(pivots),
            "null_dim": dim - len(pivots),
            "theta0_8": [0] * 8,
            "null_basis": [],
            "known_masks_8": [0] * 8,
            "val1_masks_8": [0] * 8,
            "val0_masks_8": [0] * 8,
        }

    # Particular solution `theta0_8[k]` (free variables set to 0):
    theta0_8 = [0] * 8
    for p, (_prow, prhs) in pivots.items():
        for k in range(8):
            if (prhs >> k) & 1:
                theta0_8[k] |= 1 << p

    # Explicit nullspace basis: one basis vector per free coordinate `f not in pivots`:
    null_basis: list[int] = []
    for f in range(dim):
        if f in pivots:
            continue
        vec = 1 << f
        for p, (prow, _prhs) in pivots.items():
            if (prow >> f) & 1:
                vec |= 1 << p
        null_basis.append(vec)

    # Compute `known_mask` and `val1_masks` via 4096-bit word-parallel monomial bitplanes:
    known_mask = ALL_4096_MASK
    for v in null_basis:
        known_mask &= ~_eval_poly79_bitplane(v & dim_mask)

    val1_masks = [
        known_mask & _eval_poly79_bitplane(theta0_8[k] & dim_mask)
        for k in range(8)
    ]
    val0_masks = [known_mask & ~val1_masks[k] for k in range(8)]

    return {
        "promise_consistent": True,
        "dim": dim,
        "rank": len(pivots),
        "null_dim": len(null_basis),
        "theta0_8": theta0_8,
        "null_basis": null_basis,
        "known_masks_8": [known_mask] * 8,
        "val1_masks_8": val1_masks,
        "val0_masks_8": val0_masks,
    }


# ==============================================================================
# 2. GF(2) Symplectic Radical Factorization & 6-Tick Streaming Schedule Compiler
# ==============================================================================


def _rref_12bit(rows: Sequence[int]) -> tuple[int, ...]:
    b_list: list[int] = []
    for r0 in rows:
        r = int(r0) & 0xFFF
        for h in b_list:
            r = min(r, r ^ h)
        if r:
            b_list = sorted([min(h, r ^ h) for h in b_list] + [r], reverse=True)
    return tuple(b_list)


def _span_12bit(basis_rows: Sequence[int]) -> list[int]:
    vals = [0]
    for c in basis_rows:
        vals.extend([v ^ c for v in vals])
    return vals


def extract_symplectic_channel_factors(theta79: int) -> dict[str, Any]:
    """Extracts exact linear & quadratic symplectic radical factors from a 79-bit RM(2,12) polynomial!"""
    c0 = theta79 & 1
    lin12 = (theta79 >> 1) & 0xFFF

    # Build 12x12 hollow bilinear derivative matrix S[i] (12-bit row mask):
    s_rows = [0] * 12
    idx = 13
    for i, j in PAIR_INDICES_66:
        if (theta79 >> idx) & 1:
            s_rows[i] |= 1 << j
            s_rows[j] |= 1 << i
        idx += 1

    rad_basis = _rref_12bit(s_rows)
    if len(rad_basis) == 0:
        return {
            "kind": "AFFINE_LINEAR",
            "const": c0,
            "lin_mask": lin12,
            "factor_masks": [lin12] if lin12 else [],
            "conjunction_pair": None,
        }

    if len(rad_basis) == 2:
        g1, g2 = rad_basis
        g3 = g1 ^ g2
        # Test all 3 unordered pairs among {g1, g2, g3} + binary offsets (a1, a2)
        # to recover exact `(l1 ^ a1) & (l2 ^ a2)` + linear residual `l0 ^ a0`!
        for l1, l2 in ((g1, g2), (g1, g3), (g2, g3)):
            # Quadratic part of `l1 & l2` matches `S` iff `l1 != l2` in `span(g1, g2)` (always true!).
            # Evaluate residual `theta(u) ^ (((u & l1).pop & 1) & ((u & l2).pop & 1))` on weight <= 1:
            res_c0 = c0
            res_lin = lin12
            # Wait: `(x1) & (x2)` has linear terms where `l1` and `l2` overlap at single bits `i`!
            overlap = l1 & l2
            res_lin ^= overlap
            # Check if `res_lin` lies inside `span(l1, l2)`:
            for a1 in (0, 1):
                for a2 in (0, 1):
                    # Expansion of `((l1.u) ^ a1) & ((l2.u) ^ a2)` = `(l1.u)&(l2.u) ^ a2*(l1.u) ^ a1*(l2.u) ^ (a1&a2)`
                    cand_lin = (l2 if a1 else 0) ^ (l1 if a2 else 0)
                    cand_c0 = a1 & a2
                    rem_lin = res_lin ^ cand_lin
                    rem_c0 = res_c0 ^ cand_c0
                    if rem_lin == 0 and rem_c0 == 0:
                        return {
                            "kind": "PURE_CONJUNCTION",
                            "const": 0,
                            "lin_mask": 0,
                            "factor_masks": [l1, l2],
                            "conjunction_pair": (l1, a1, l2, a2),
                        }
            # Otherwise shifted `rem_lin ^ rem_c0 ^ (l1.u & l2.u)`:
            facs = [m for m in (rem_lin, l1, l2) if m != 0]
            return {
                "kind": "LINEAR_XOR_PRODUCT",
                "const": res_c0,
                "lin_mask": res_lin,
                "factor_masks": list(dict.fromkeys(facs)),
                "conjunction_pair": (l1, 0, l2, 0),
            }

    return {
        "kind": "HIGHER_RANK_QUADRATIC",
        "const": c0,
        "lin_mask": lin12,
        "factor_masks": list(rad_basis) + ([lin12] if lin12 else []),
        "conjunction_pair": None,
    }


@lru_cache(maxsize=4096)
def _port_spaces(k: int, limit: int) -> tuple[tuple[int, ...], ...]:
    found = {
        _rref_12bit(comb)
        for j in range(min(limit, k) + 1)
        for comb in itertools.combinations(range(1, 1 << k), j)
    }
    return tuple(sorted(found))


@lru_cache(maxsize=8192)
def _port_transitions(
    k: int,
    cap: int,
    old: tuple[int, ...],
    fresh: int,
    last: bool,
) -> tuple[tuple[tuple[int, ...], int, tuple[int, ...]], ...]:
    src = old + (fresh,)
    res: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    next_spaces = ((),) if last else _port_spaces(k, cap)
    for new_sp in next_spaces:
        t_list = _span_12bit(new_sp)
        m = next((h for h in src if h not in t_list), 0)
        if any((h not in t_list) and ((h ^ m) not in t_list) for h in src):
            continue
        codes = [
            t_list.index(h) if h in t_list else (t_list.index(h ^ m) + (1 << len(new_sp)))
            for h in src
        ]
        rows = tuple(
            sum(((r >> j) & 1) << i for i, r in enumerate(codes))
            for j in range(len(new_sp) + 1)
        )
        res.append((new_sp, m, rows))
    return tuple(res)


@lru_cache(maxsize=4096)
def _schedule_linear_port(b_port: tuple[int, ...], cap: int) -> tuple[int, int, tuple[Any, ...]] | None:
    """Finds minimum-message 6-tick schedule for local 6-bit basis `b_port` with `cap in {0, 1, 2}` private bits."""
    if not b_port:
        empty_steps = tuple(((), 0, 0) for _ in range(6))
        return (0, 0, empty_steps)
    k = len(b_port)
    states: dict[tuple[int, ...], tuple[int, int, tuple[Any, ...]]] = {(): (0, 0, ())}
    for t in range(6):
        c = sum(((h >> t) & 1) << i for i, h in enumerate(b_port))
        nxt: dict[tuple[int, ...], tuple[int, int, tuple[Any, ...]]] = {}
        for old_sp, (tx, wk, code) in states.items():
            for new_sp, m, rows in _port_transitions(k, cap, old_sp, c, t == 5):
                cand = (
                    tx + int(bool(m)),
                    wk + sum(r.bit_count() for r in rows) + m.bit_count(),
                    code + ((rows[:-1], rows[-1], m),),
                )
                if new_sp not in nxt or cand < nxt[new_sp]:
                    nxt[new_sp] = cand
        states = nxt
    return states.get(())


def compile_linear_subspace_schedule(
    h_rows: Sequence[int],
    p_a: int,
    p_b: int,
    ret_bits: int,
) -> dict[str, Any] | None:
    """Compiles up to `ret_bits` 12-bit linear forms into an explicit `CS13ScheduleSpec` dict."""
    if len(h_rows) > ret_bits:
        return None
    if not h_rows:
        return {
            "p_a_bits": p_a,
            "p_b_bits": p_b,
            "retained_bits": ret_bits,
            "sched_a_mask6": 0,
            "sched_b_mask6": 0,
            "msg_lut_a": [0] * 6,
            "priv_lut_a": [[0] * 8 for _ in range(6)],
            "msg_lut_b": [0] * 6,
            "priv_lut_b": [[0] * 8 for _ in range(6)],
            "col_next_lut": [[(idx >> 2) & ((1 << ret_bits) - 1) for idx in range(32)] for _ in range(6)],
            "scheduled_tx": 0,
            "family": "ZERO_SCHEDULE",
        }

    b_a = _rref_12bit([(v >> 0) & 63 for v in h_rows])
    b_b = _rref_12bit([(v >> 6) & 63 for v in h_rows])
    sa_res = _schedule_linear_port(b_a, p_a)
    sb_res = _schedule_linear_port(b_b, p_b)
    if sa_res is None or sb_res is None:
        return None

    tx_a, _wka, code_a = sa_res
    tx_b, _wkb, code_b = sb_res
    sp_a = _span_12bit(b_a)
    sp_b = _span_12bit(b_b)
    loc_a = [sp_a.index((r >> 0) & 63) for r in h_rows]
    loc_b = [sp_b.index((r >> 6) & 63) for r in h_rows]

    def _encode_side(code_s: tuple[Any, ...], p_bits: int, loc_s: list[int]) -> tuple[int, list[int], list[list[int]], list[int]]:
        sched_m = 0
        msg_luts = [0] * 6
        priv_luts = [[0] * 8 for _ in range(6)]
        fans = [0] * 6
        lim_p = 1 << p_bits
        for t in range(6):
            save_rows, sent_mask, out_dir = code_s[t]
            fan = sum((((w & out_dir).bit_count() & 1) << i) for i, w in enumerate(loc_s))
            # If `sent_mask != 0` and `fan != 0`, schedule transmission:
            if sent_mask != 0 and fan != 0:
                sched_m |= 1 << t
                fans[t] = fan
            n_cur_latches = len(save_rows)  # Note: `sent_mask` indexes `(old_latches..., fresh_bit)`!
            # Wait: at tick `t`, how many old latches exist?
            prev_latches = 0 if t == 0 else len(code_s[t - 1][0])
            mlut = 0
            for p_state in range(lim_p):
                for b_in in (0, 1):
                    # Pack source vector: bit 0..(prev_latches-1) from p_state, bit prev_latches is b_in:
                    src_vec = (p_state & ((1 << prev_latches) - 1)) | (b_in << prev_latches)
                    idx = (p_state << 1) | b_in
                    if (sched_m >> t) & 1:
                        if (src_vec & sent_mask).bit_count() & 1:
                            mlut |= 1 << idx
                    p_nxt = 0
                    for r_idx, r_mask in enumerate(save_rows):
                        if (src_vec & r_mask).bit_count() & 1:
                            p_nxt |= 1 << r_idx
                    priv_luts[t][idx] = p_nxt if t < 5 else 0
            msg_luts[t] = mlut if ((sched_m >> t) & 1) else 0
            _ = n_cur_latches
        return sched_m, msg_luts, priv_luts, fans

    sched_a, ml_a, pl_a, fan_a = _encode_side(code_a, p_a, loc_a)
    sched_b, ml_b, pl_b, fan_b = _encode_side(code_b, p_b, loc_b)
    lim_c = 1 << ret_bits
    col_luts: list[list[int]] = []
    for t in range(6):
        fa = fan_a[t]
        fb = fan_b[t]
        row32 = [0] * 32
        for c in range(lim_c):
            for ma in (0, 1):
                for mb in (0, 1):
                    row32[(c << 2) | (ma << 1) | mb] = (c ^ (fa if ma else 0) ^ (fb if mb else 0)) & (lim_c - 1)
        col_luts.append(row32)

    tot_tx = sched_a.bit_count() + sched_b.bit_count()
    return {
        "p_a_bits": p_a,
        "p_b_bits": p_b,
        "retained_bits": ret_bits,
        "sched_a_mask6": sched_a,
        "sched_b_mask6": sched_b,
        "msg_lut_a": ml_a,
        "priv_lut_a": pl_a,
        "msg_lut_b": ml_b,
        "priv_lut_b": pl_b,
        "col_next_lut": col_luts,
        "scheduled_tx": tot_tx,
        "family": "LINEAR_PORT_SUBSPACE",
    }


def compile_nonlinear_cross_and_or_schedule(
    conj_specs: Sequence[tuple[int, int, int, int]],
    extra_lin_masks: Sequence[int],
    p_a: int,
    p_b: int,
    ret_bits: int,
    or_accumulate_into_bit0: bool,
) -> dict[str, Any] | None:
    """Compiles cross-sender conjunctions `(lA ^ aA) & (lB ^ aB)` (where `lA` is on A and `lB` is on B!)
    directly into a nonlinear `AND` or `OR-of-ANDs` collector bit, optionally alongside linear collector bits!
    """
    if ret_bits == 0 or not conj_specs:
        return None

    # Filter conjunctions that split cleanly into a pure-A mask and a pure-B mask on the SAME tick
    # or via private latch buffering:
    # Even more general: if `l1` is pure-A (`(l1 >> 6) == 0`) and `l2` is pure-B (`(l2 & 63) == 0`),
    # AND their final active ticks `(tA_last, tB_last)` can both emit at `t_sync = max(tA_last, tB_last)`
    # (or we schedule `lA` on A and `lB` on B to emit at the SAME synchronization tick `t_sync`!).
    # Check direct synchronous tick emission for pure-A x pure-B pairs:
    sync_pairs: list[tuple[int, int, int, int, int]] = []  # (t_sync, maskA6, offA, maskB6, offB)
    used_ticks: set[int] = set()
    for l1, a1, l2, a2 in conj_specs:
        la, oa, lb, ob = 0, 0, 0, 0
        if (l1 >> 6) == 0 and (l2 & 63) == 0 and l1 != 0 and l2 != 0:
            la, oa, lb, ob = l1 & 63, a1, (l2 >> 6) & 63, a2
        elif (l2 >> 6) == 0 and (l1 & 63) == 0 and l2 != 0 and l1 != 0:
            la, oa, lb, ob = l2 & 63, a2, (l1 >> 6) & 63, a1
        else:
            continue
        ta_max = la.bit_length() - 1
        tb_max = lb.bit_length() - 1
        t_sync = max(ta_max, tb_max)
        # Choose earliest free tick >= t_sync:
        chosen_t = -1
        for tc in range(t_sync, 6):
            if tc not in used_ticks:
                # Needs 1 latch on side A if `la` uses bits `< tc`, and 1 latch on side B if `lb` uses bits `< tc`:
                need_pa = 1 if (la & ((1 << tc) - 1)) != 0 else 0
                need_pb = 1 if (lb & ((1 << tc) - 1)) != 0 else 0
                if need_pa <= p_a and need_pb <= p_b:
                    chosen_t = tc
                    break
        if chosen_t >= 0:
            used_ticks.add(chosen_t)
            sync_pairs.append((chosen_t, la, oa, lb, ob))

    if not sync_pairs:
        return None

    # Ensure multiple buffered forms on the same side don't collide on overlapping latch lifetimes:
    def _non_overlapping_latches(side_items: Sequence[tuple[int, int]]) -> bool:
        intervals: list[tuple[int, int]] = []
        for t_emit, mask6 in side_items:
            early = mask6 & ((1 << t_emit) - 1)
            if early != 0:
                t_first = (early & -early).bit_length() - 1
                intervals.append((t_first, t_emit))
        # Check max simultaneous intervals <= p_side:
        return all(
            sum(1 for lo, hi in intervals if lo <= t < hi) <= (p_a if side_items is a_items else p_b)
            for t in range(6)
        )

    max_pairs = min(len(sync_pairs), 3 if or_accumulate_into_bit0 else ret_bits)
    sync_pairs = sync_pairs[:max_pairs]
    a_items = [(tc, la) for tc, la, _oa, _lb, _ob in sync_pairs]
    b_items = [(tc, lb) for tc, _la, _oa, lb, _ob in sync_pairs]
    if not _non_overlapping_latches(a_items) or not _non_overlapping_latches(b_items):
        # Fall back to single top-priority conjunction pair (at most 1 interval per side!):
        sync_pairs = sync_pairs[:1]
        a_items = [(tc, la) for tc, la, _oa, _lb, _ob in sync_pairs]
        b_items = [(tc, lb) for tc, _la, _oa, lb, _ob in sync_pairs]
        if not _non_overlapping_latches(a_items) or not _non_overlapping_latches(b_items):
            return None

    def _build_side_latch_schedule(
        items: Sequence[tuple[int, int, int]],
        p_bits: int,
    ) -> tuple[int, list[int], list[list[int]]]:
        sched_m = 0
        msg_luts = [0] * 6
        priv_luts = [[0] * 8 for _ in range(6)]
        lim_p = 1 << p_bits
        # Assign each active interval `(t_first..t_emit)` to a free latch bit `0..(p_bits-1)`:
        latch_owner: list[list[int]] = [[-1] * 6 for _ in range(p_bits)]
        item_latch: list[int] = [-1] * len(items)
        for idx_it, (t_emit, mask6, _off) in enumerate(items):
            early = mask6 & ((1 << t_emit) - 1)
            if early == 0:
                continue
            t_first = (early & -early).bit_length() - 1
            placed = -1
            for lb_idx in range(p_bits):
                if all(latch_owner[lb_idx][tt] == -1 for tt in range(t_first, t_emit)):
                    for tt in range(t_first, t_emit):
                        latch_owner[lb_idx][tt] = idx_it
                    placed = lb_idx
                    break
            _check(placed >= 0, "Latch interval allocation failed")
            item_latch[idx_it] = placed

        emit_at: dict[int, tuple[int, int, int]] = {
            items[idx_it][0]: (items[idx_it][1], items[idx_it][2], item_latch[idx_it])
            for idx_it in range(len(items))
        }

        for t in range(6):
            if t in emit_at:
                sched_m |= 1 << t
            mlut = 0
            for p_state in range(lim_p):
                for b_in in (0, 1):
                    idx = (p_state << 1) | b_in
                    if t in emit_at:
                        mask6, off, l_idx = emit_at[t]
                        cur_bit = b_in if ((mask6 >> t) & 1) else 0
                        prev_bit = ((p_state >> l_idx) & 1) if l_idx >= 0 else 0
                        m_out = prev_bit ^ cur_bit ^ (off & 1)
                        if m_out & 1:
                            mlut |= 1 << idx
                    p_nxt = 0
                    if t < 5:
                        for lb_idx in range(p_bits):
                            own_after = latch_owner[lb_idx][t]
                            if own_after >= 0:
                                own_before = latch_owner[lb_idx][t - 1] if t > 0 else -1
                                prev_val = ((p_state >> lb_idx) & 1) if own_before == own_after else 0
                                mask6_o = items[own_after][1]
                                add_in = b_in if ((mask6_o >> t) & 1) else 0
                                if (prev_val ^ add_in) & 1:
                                    p_nxt |= 1 << lb_idx
                    priv_luts[t][idx] = p_nxt
            msg_luts[t] = mlut if ((sched_m >> t) & 1) else 0
        return sched_m, msg_luts, priv_luts

    sched_a, ml_a, pl_a = _build_side_latch_schedule(
        [(tc, la, oa) for tc, la, oa, _lb, _ob in sync_pairs], p_a
    )
    sched_b, ml_b, pl_b = _build_side_latch_schedule(
        [(tc, lb, ob) for tc, _la, _oa, lb, ob in sync_pairs], p_b
    )

    lim_c = 1 << ret_bits
    sync_slot: dict[int, int] = {
        sync_pairs[k][0]: (0 if or_accumulate_into_bit0 else k) for k in range(len(sync_pairs))
    }

    # Optionally route 1 extra single-tick linear bit on unused ticks into spare collector bits!
    extra_tick_routes: dict[int, tuple[int, int]] = {}  # tick -> (side 0/1, target_col_bit)
    used_col_bits = 1 if or_accumulate_into_bit0 else len(sync_pairs)
    for lmask in extra_lin_masks:
        if used_col_bits >= ret_bits:
            break
        if lmask != 0 and (lmask & (lmask - 1)) == 0:
            bit_pos = lmask.bit_length() - 1
            side_i = 0 if bit_pos < 6 else 1
            t_pos = bit_pos if side_i == 0 else (bit_pos - 6)
            if t_pos not in sync_slot and t_pos not in extra_tick_routes:
                extra_tick_routes[t_pos] = (side_i, used_col_bits)
                if side_i == 0:
                    sched_a |= 1 << t_pos
                    mlut_lin = 0
                    for ps in range(1 << p_a):
                        mlut_lin |= 1 << ((ps << 1) | 1)
                    ml_a[t_pos] = mlut_lin
                else:
                    sched_b |= 1 << t_pos
                    mlut_lin = 0
                    for ps in range(1 << p_b):
                        mlut_lin |= 1 << ((ps << 1) | 1)
                    ml_b[t_pos] = mlut_lin
                used_col_bits += 1

    col_luts: list[list[int]] = []
    for t in range(6):
        row32 = [0] * 32
        for c in range(lim_c):
            for ma in (0, 1):
                for mb in (0, 1):
                    c_nxt = c
                    if t in sync_slot:
                        b_dst = sync_slot[t]
                        and_bit = ma & mb
                        if or_accumulate_into_bit0:
                            c_nxt = c | (and_bit << b_dst)
                        else:
                            c_nxt = c ^ (and_bit << b_dst)
                    elif t in extra_tick_routes:
                        s_i, b_dst = extra_tick_routes[t]
                        w_bit = ma if s_i == 0 else mb
                        c_nxt = c ^ (w_bit << b_dst)
                    row32[(c << 2) | (ma << 1) | mb] = c_nxt & (lim_c - 1)
        col_luts.append(row32)

    return {
        "p_a_bits": p_a,
        "p_b_bits": p_b,
        "retained_bits": ret_bits,
        "sched_a_mask6": sched_a,
        "sched_b_mask6": sched_b,
        "msg_lut_a": ml_a,
        "priv_lut_a": pl_a,
        "msg_lut_b": ml_b,
        "priv_lut_b": pl_b,
        "col_next_lut": col_luts,
        "scheduled_tx": sched_a.bit_count() + sched_b.bit_count(),
        "family": "NONLINEAR_OR_OF_ANDS" if or_accumulate_into_bit0 else "NONLINEAR_SYNC_AND",
    }


def compile_coupled_tick_fold_conjunction_schedule(
    l1: int,
    a1: int,
    l2: int,
    a2: int,
    lin_after: int,
    a0: int,
    p_a: int,
    p_b: int,
    ret_bits: int,
) -> dict[str, Any] | None:
    """Compiles a general coupled/GL(12)-mixed conjunction `((l1.u)^a1) & ((l2.u)^a2)` (plus optional
    post-fold XOR `(lin_after.u)^a0`) into a SINGLE retained collector bit (`bit 0`, `ret_bits >= 1`)!

    Mechanism (`col & (ma ^ mb)` folding):
      - One factor `fa` (`l2` or `l1`) has zero tap on tick `t_fold` (or ticks `>= t_fold`), so both
        senders linearly accumulate `fa.u ^ off_a` into collector bit 0 during ticks `0..(t_fold - 1)`.
      - At tick `t_fold`, Sender A emits `fb_A.u_A ^ off_b` and Sender B emits `fb_B.u_B`, and the
        collector applies `bit0 <- bit0 & (ma ^ mb)`!
      - If `lin_after != 0` (`SHIFTED` linear XOR product!), `t_fold = 4` and tick `5` XORs `lin_after`!
    """
    if ret_bits < 1:
        return None

    t_fold_candidates = [4] if (lin_after != 0 or a0 != 0) else [5, 4, 3, 2, 1]
    for t_fold in t_fold_candidates:
        early_mask_a = (1 << t_fold) - 1
        early_mask_b = early_mask_a << 6
        early_12 = early_mask_a | early_mask_b

        # Check if `l2` fits entirely in ticks `0..(t_fold - 1)`, or `l1` fits in `0..(t_fold - 1)`:
        pair_orders = []
        if (l2 & ~early_12) == 0 and l2 != 0:
            pair_orders.append((l2, a2, l1, a1))
        if (l1 & ~early_12) == 0 and l1 != 0:
            pair_orders.append((l1, a1, l2, a2))

        for f_pre, off_pre, f_fold, off_fold in pair_orders:
            # If `lin_after` is present (`t_fold == 4`), `f_fold` must fit in `0..4` too?
            # Wait: `f_fold` emits AT `t_fold`, so `f_fold` must have zero taps strictly AFTER `t_fold`!
            valid_upto_fold = ((1 << (t_fold + 1)) - 1) | (((1 << (t_fold + 1)) - 1) << 6)
            if (f_fold & ~valid_upto_fold) != 0:
                continue

            # Check latch requirements on each side:
            # Side s needs 1 latch for `f_pre_s` (from its first tap to `t_fold - 1` or its last tap < t_fold),
            # 1 latch for `f_fold_s` if `f_fold_s` has taps `< t_fold`, and 1 latch for `lin_after_s` if taps `< 5`.
            def _side_plan(shift: int, p_cap: int, include_offsets: tuple[int, int, int]) -> tuple[int, list[int], list[list[int]], int] | None:
                op_pre, op_fold, op_post = include_offsets
                m_pre = (f_pre >> shift) & 63
                m_fold = (f_fold >> shift) & 63
                m_post = (lin_after >> shift) & 63

                # Determine emission tick for `m_pre` in `0..(t_fold - 1)`:
                # Emit `m_pre` at its last active tick `< t_fold` (or tick 0 if `m_pre == 0` and `op_pre == 1`):
                tasks: list[tuple[int, int, int]] = []  # (t_emit, mask6, const_off)
                t_pre_emit = -1
                if m_pre != 0 or op_pre != 0:
                    t_pre_emit = (m_pre.bit_length() - 1) if m_pre != 0 else 0
                    if t_pre_emit >= t_fold:
                        return None
                    tasks.append((t_pre_emit, m_pre, op_pre))

                if m_fold != 0 or op_fold != 0:
                    tasks.append((t_fold, m_fold, op_fold))

                if t_fold == 4 and (m_post != 0 or op_post != 0):
                    tasks.append((5, m_post, op_post))

                # Verify distinct emission ticks:
                emit_ticks = [te for te, _m, _o in tasks]
                if len(emit_ticks) != len(set(emit_ticks)):
                    return None

                # Allocate latch intervals `(t_first .. t_emit)` into `p_cap` private bits:
                latch_owner = [[-1] * 6 for _ in range(p_cap)]
                task_latch = [-1] * len(tasks)
                for idx_t, (te, mk, _of) in enumerate(tasks):
                    early = mk & ((1 << te) - 1)
                    if early == 0:
                        continue
                    tf = (early & -early).bit_length() - 1
                    placed = -1
                    for lb in range(p_cap):
                        if all(latch_owner[lb][tt] == -1 for tt in range(tf, te)):
                            for tt in range(tf, te):
                                latch_owner[lb][tt] = idx_t
                            placed = lb
                            break
                    if placed < 0:
                        return None
                    task_latch[idx_t] = placed

                emit_map = {tasks[i][0]: (tasks[i][1], tasks[i][2], task_latch[i]) for i in range(len(tasks))}
                sched_m = 0
                mluts = [0] * 6
                pluts = [[0] * 8 for _ in range(6)]
                lim_p = 1 << p_cap
                for t in range(6):
                    if t in emit_map:
                        sched_m |= 1 << t
                    ml = 0
                    for ps in range(lim_p):
                        for bi in (0, 1):
                            idx = (ps << 1) | bi
                            if t in emit_map:
                                mk, of, li = emit_map[t]
                                cb = bi if ((mk >> t) & 1) else 0
                                pb_v = ((ps >> li) & 1) if li >= 0 else 0
                                if (pb_v ^ cb ^ of) & 1:
                                    ml |= 1 << idx
                            pn = 0
                            if t < 5:
                                for lb in range(p_cap):
                                    ow = latch_owner[lb][t]
                                    if ow >= 0:
                                        ow_prev = latch_owner[lb][t - 1] if t > 0 else -1
                                        pv = ((ps >> lb) & 1) if ow_prev == ow else 0
                                        ab = bi if ((tasks[ow][1] >> t) & 1) else 0
                                        if (pv ^ ab) & 1:
                                            pn |= 1 << lb
                            pluts[t][idx] = pn
                    mluts[t] = ml if ((sched_m >> t) & 1) else 0
                return sched_m, mluts, pluts, t_pre_emit

            sp_a = _side_plan(0, p_a, (off_pre, off_fold, a0))
            sp_b = _side_plan(6, p_b, (0, 0, 0))
            if sp_a is None or sp_b is None:
                continue

            sa, mla, pla, _ = sp_a
            sb, mlb, plb, _ = sp_b
            lim_c = 1 << ret_bits
            cluts: list[list[int]] = []
            for t in range(6):
                row32 = [0] * 32
                for c in range(lim_c):
                    b0 = c & 1
                    hi = c & ~1
                    for ma in (0, 1):
                        for mb in (0, 1):
                            if t < t_fold:
                                nb0 = b0 ^ ma ^ mb
                            elif t == t_fold:
                                # Note: if neither side was scheduled at `t_fold`, `ma^mb == 0`;
                                # if at least one side scheduled at `t_fold`, `ma ^ mb == (f_fold.u ^ off_fold)`!
                                nb0 = b0 & (ma ^ mb)
                            else:
                                nb0 = b0 ^ ma ^ mb
                            row32[(c << 2) | (ma << 1) | mb] = (hi | nb0) & (lim_c - 1)
                cluts.append(row32)

            return {
                "p_a_bits": p_a,
                "p_b_bits": p_b,
                "retained_bits": ret_bits,
                "sched_a_mask6": sa,
                "sched_b_mask6": sb,
                "msg_lut_a": mla,
                "priv_lut_a": pla,
                "msg_lut_b": mlb,
                "priv_lut_b": plb,
                "col_next_lut": cluts,
                "scheduled_tx": sa.bit_count() + sb.bit_count(),
                "family": "NONLINEAR_COUPLED_TICK_FOLD",
            }
    return None


def eval_schedule_cells_bitplane_4096(spec: dict[str, Any]) -> list[int]:
    """Word-parallel 4096-bit bitplane simulator (~600x faster than per-history Python loop!)."""
    r_bits = int(spec["retained_bits"])
    lim_c = 1 << r_bits
    sa = int(spec["sched_a_mask6"])
    sb = int(spec["sched_b_mask6"])
    mla = spec["msg_lut_a"]
    pla = spec["priv_lut_a"]
    mlb = spec["msg_lut_b"]
    plb = spec["priv_lut_b"]
    clut = spec["col_next_lut"]

    pa0, pa1 = 0, 0
    pb0, pb1 = 0, 0
    col_cells = [ALL_4096_MASK] + [0] * (lim_c - 1)

    for t in range(6):
        ba = INPUT_BITPLANE_12[t]
        bb = INPUT_BITPLANE_12[6 + t]
        nba = ALL_4096_MASK ^ ba
        nbb = ALL_4096_MASK ^ bb

        npa0 = ALL_4096_MASK ^ pa0
        npa1 = ALL_4096_MASK ^ pa1
        ap0 = npa0 & npa1
        ap1 = pa0 & npa1
        ap2 = npa0 & pa1
        ap3 = pa0 & pa1
        ia_m = (
            ap0 & nba,
            ap0 & ba,
            ap1 & nba,
            ap1 & ba,
            ap2 & nba,
            ap2 & ba,
            ap3 & nba,
            ap3 & ba,
        )

        npb0 = ALL_4096_MASK ^ pb0
        npb1 = ALL_4096_MASK ^ pb1
        bp0 = npb0 & npb1
        bp1 = pb0 & npb1
        bp2 = npb0 & pb1
        bp3 = pb0 & pb1
        ib_m = (
            bp0 & nbb,
            bp0 & bb,
            bp1 & nbb,
            bp1 & bb,
            bp2 & nbb,
            bp2 & bb,
            bp3 & nbb,
            bp3 & bb,
        )

        ma = 0
        if (sa >> t) & 1:
            ml_a_t = mla[t]
            for idx in range(8):
                if (ml_a_t >> idx) & 1:
                    ma |= ia_m[idx]
        mb = 0
        if (sb >> t) & 1:
            ml_b_t = mlb[t]
            for idx in range(8):
                if (ml_b_t >> idx) & 1:
                    mb |= ib_m[idx]

        nxt_pa0, nxt_pa1 = 0, 0
        pl_a_t = pla[t]
        for idx in range(8):
            v = pl_a_t[idx]
            if v & 1:
                nxt_pa0 |= ia_m[idx]
            if v & 2:
                nxt_pa1 |= ia_m[idx]
        pa0, pa1 = nxt_pa0, nxt_pa1

        nxt_pb0, nxt_pb1 = 0, 0
        pl_b_t = plb[t]
        for idx in range(8):
            v = pl_b_t[idx]
            if v & 1:
                nxt_pb0 |= ib_m[idx]
            if v & 2:
                nxt_pb1 |= ib_m[idx]
        pb0, pb1 = nxt_pb0, nxt_pb1

        nma = ALL_4096_MASK ^ ma
        nmb = ALL_4096_MASK ^ mb
        m_comb = (nma & nmb, nma & mb, ma & nmb, ma & mb)
        nxt_cols = [0] * lim_c
        cl_t = clut[t]
        for c_cur in range(lim_c):
            cm = col_cells[c_cur]
            if cm == 0:
                continue
            base_idx = c_cur << 2
            for w_pair in range(4):
                w_mask = cm & m_comb[w_pair]
                if w_mask:
                    nxt_cols[cl_t[base_idx | w_pair]] |= w_mask
        col_cells = nxt_cols

    return col_cells


def eval_schedule_bitmasks_4096(spec: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Returns `(records_4096, cell_bitmasks_2powR)` from word-parallel bitplanes."""
    cells = eval_schedule_cells_bitplane_4096(spec)
    records = [0] * 4096
    for r_idx, cm in enumerate(cells):
        if r_idx == 0 or cm == 0:
            continue
        m = cm
        while m:
            lsb = m & -m
            records[lsb.bit_length() - 1] = r_idx
            m ^= lsb
    return records, cells


def score_cells_under_calibrated_model(
    cells: Sequence[int],
    val0_masks_8: Sequence[int],
    val1_masks_8: Sequence[int],
    weights_8: Sequence[float],
) -> tuple[float, float, list[list[int]]]:
    """Returns `(weighted_coverage, raw_coverage, cert_table_Rx8)` using ONLY nullspace-sound masks!"""
    w_sum = sum(weights_8)
    weighted_hits = 0.0
    raw_hits = 0
    cert_table: list[list[int]] = []
    for c_mask in cells:
        if c_mask == 0:
            cert_table.append([-2] * 8)  # -2 = UNREACHABLE_RECORD
            continue
        cnt = c_mask.bit_count()
        row = [-1] * 8
        for k in range(8):
            if (c_mask & ~val0_masks_8[k]) == 0:
                row[k] = 0
                raw_hits += cnt
                weighted_hits += weights_8[k] * cnt
            elif (c_mask & ~val1_masks_8[k]) == 0:
                row[k] = 1
                raw_hits += cnt
                weighted_hits += weights_8[k] * cnt
        cert_table.append(row)
    return (weighted_hits / (4096.0 * w_sum)), (raw_hits / (4096.0 * 8.0)), cert_table


# ==============================================================================
# 3. Action Space & Observable-Only Contextual Feature Vector (Zero Regime Rules!)
# ==============================================================================

# Action tuple: `(action_id, cal_kind, target_obs, search_cap, p_a, p_b, max_tx, ret_bits)`
ACTION_CATALOG: tuple[tuple[str, str, int, int, int, int, int, int], ...] = (
    ("A00_FULL79_P11_TX4_R3_S48", "FULL_79", 79, 48, 1, 1, 4, 3),
    ("A01_FULL79_P22_TX6_R3_S64", "FULL_79", 79, 64, 2, 2, 6, 3),
    ("A02_FULL79_P20_TX4_R3_S48", "FULL_79", 79, 48, 2, 0, 4, 3),
    ("A03_FULL79_P02_TX4_R3_S48", "FULL_79", 79, 48, 0, 2, 4, 3),
    ("A04_FULL79_P00_TX6_R3_S36", "FULL_79", 79, 36, 0, 0, 6, 3),
    ("A05_FULL79_P11_TX4_R2_S36", "FULL_79", 79, 36, 1, 1, 4, 2),
    ("A06_FULL79_P11_TX2_R1_S24", "FULL_79", 79, 24, 1, 1, 2, 1),
    ("A07_FULL79_P00_TX2_R1_S12", "FULL_79", 79, 12, 0, 0, 2, 1),
    ("A08_FULL79_P11_TX5_R3_S20", "FULL_79", 79, 20, 1, 1, 5, 3),
    ("A09_SUB67_P10_TX1_R1_S12", "SUBFLAT_67", 73, 12, 1, 0, 1, 1),
    ("A10_SUB67_P01_TX1_R1_S12", "SUBFLAT_67", 73, 12, 0, 1, 1, 1),
    ("A11_SUB56_P10_TX2_R2_S10", "SUBFLAT_56", 63, 10, 1, 0, 2, 2),
    ("A12_SUB56_P01_TX2_R2_S10", "SUBFLAT_56", 63, 10, 0, 1, 2, 2),
    ("A13_SUB46_P10_TX3_R3_S8", "SUBFLAT_46", 53, 8, 1, 0, 3, 3),
    ("A14_SUB46_P01_TX3_R3_S8", "SUBFLAT_46", 53, 8, 0, 1, 3, 3),
)


def max_action_total_cost_cc(
    act: tuple[str, str, int, int, int, int, int, int],
    prices: dict[str, int],
    already_probed: int,
    already_spent_cc: int,
) -> int:
    """Exact worst-case total centicredit upper bound for executing `act` after `already_probed` probes."""
    _aid, _ck, target_obs, s_cap, pa, pb, max_tx, r_bits = act
    rem_obs = max(0, target_obs - already_probed)
    fit_cost = prices["fit"]
    verify_cells = 1 << r_bits
    verify_cost = verify_cells * 8 * prices["verify"]
    hw_cost = (pa + pb) * prices["priv"] + max_tx * prices["tx"] + r_bits * prices["ret"]
    search_cost = s_cap * prices["search"]
    return already_spent_cc + rem_obs * prices["obs"] + fit_cost + search_cost + verify_cost + hw_cost


def extract_stage1_observable_features(
    stage1_obs: Sequence[tuple[int, int]],
    weights_8: Sequence[float],
    prices: dict[str, int],
    budget_cc: int,
) -> list[float]:
    """Extracts 12 purely observable features from Stage-1 anonymous probes, forecast weights, and prices."""
    w_sum = sum(weights_8)
    wn = [w / w_sum for w in weights_8]
    w_max = max(wn)

    obs_dict = dict(stage1_obs)
    y0 = obs_dict.get(0, 0)

    # First-order sensitivity shares on Sender A (bits 0..5), Sender B (bits 6..11), early ticks (0..2):
    sens_a = 0.0
    sens_b = 0.0
    sens_early_a = 0.0
    sens_early_b = 0.0
    for i in range(12):
        yi = obs_dict.get(1 << i, y0)
        diff = yi ^ y0
        for k in range(8):
            if (diff >> k) & 1:
                if i < 6:
                    sens_a += wn[k]
                    if i < 3:
                        sens_early_a += wn[k]
                else:
                    sens_b += wn[k]
                    if i < 9:
                        sens_early_b += wn[k]

    # Second-order quadratic derivative rate on the 8 exploratory weight-2 pairs:
    quad_rate = 0.0
    n_q_tested = 0
    for i, j in EXPLORATORY_W2_PAIRS_8:
        uij = (1 << i) | (1 << j)
        if uij in obs_dict and (1 << i) in obs_dict and (1 << j) in obs_dict:
            n_q_tested += 1
            d2 = y0 ^ obs_dict[1 << i] ^ obs_dict[1 << j] ^ obs_dict[uij]
            for k in range(8):
                if (d2 >> k) & 1:
                    quad_rate += wn[k]
    if n_q_tested > 0:
        quad_rate /= float(n_q_tested)

    # Empirical minor-class bias across observed traces (conjunctions ~ 0.25 vs parities ~ 0.50):
    minor_bias = 0.0
    if stage1_obs:
        n_s = float(len(stage1_obs))
        for k in range(8):
            ones = sum(((y >> k) & 1) for _u, y in stage1_obs) / n_s
            minor_bias += wn[k] * min(ones, 1.0 - ones)

    b_fl = float(max(1, budget_cc))
    return [
        1.0,
        w_max,
        quad_rate,
        minor_bias,
        sens_a / 6.0,
        sens_b / 6.0,
        sens_early_a / 3.0,
        sens_early_b / 3.0,
        (79.0 * prices["obs"]) / b_fl,
        (2.0 * prices["priv"]) / b_fl,
        (4.0 * prices["tx"]) / b_fl,
        (3.0 * prices["ret"]) / b_fl,
    ]


def action_feature_interaction(
    ctx12: Sequence[float],
    act: tuple[str, str, int, int, int, int, int, int],
    prices: dict[str, int],
    budget_cc: int,
    already_probed: int,
    already_spent_cc: int,
) -> list[float]:
    """20-dimensional linear-ridge feature map `phi(ctx, act)` with ZERO hardcoded regime rules!"""
    _aid, ckind, target_obs, s_cap, pa, pb, max_tx, r_bits = act
    tot_cost = max_action_total_cost_cc(act, prices, already_probed, already_spent_cc) / float(max(1, budget_cc))
    is_full = 1.0 if ckind == "FULL_79" else 0.0
    is_sub = 1.0 if ckind.startswith("SUBFLAT") else 0.0
    w_max = ctx12[1]
    quad_rate = ctx12[2]
    minor_bias = ctx12[3]
    sens_a = ctx12[4]
    sens_b = ctx12[5]
    early_a = ctx12[6]
    early_b = ctx12[7]
    return [
        1.0,
        is_full,
        is_sub,
        float(target_obs) / 79.0,
        float(r_bits) / 3.0,
        float(max_tx) / 6.0,
        float(pa + pb) / 4.0,
        float(s_cap) / 64.0,
        tot_cost,
        is_full * float(r_bits) / 3.0,
        is_sub * w_max,
        quad_rate * (1.0 if r_bits >= 1 and max_tx >= 2 else 0.0),
        (0.5 - minor_bias) * (1.0 if max_tx >= 3 else 0.0),
        w_max * (1.0 if r_bits == 1 else 0.0),
        (1.0 - w_max) * (float(r_bits) / 3.0),
        early_a * (float(pa) / 2.0),
        early_b * (float(pb) / 2.0),
        abs(sens_a - sens_b) * (1.0 if (pa == 2 and pb == 0) or (pa == 0 and pb == 2) else 0.0),
        (1.0 if pa >= pb else -1.0) * (early_a - early_b),
        float(min(max_tx, 2 * max(1, r_bits))) / 6.0,
    ]


# ==============================================================================
# 4. Metered Candidate Protocol Generator & Subprocess Deployment Loop
# ==============================================================================


def synthesize_metered_schedule(
    fit_info: dict[str, Any],
    weights_8: Sequence[float],
    p_a: int,
    p_b: int,
    max_tx: int,
    ret_bits: int,
    search_cap: int,
    prices: dict[str, int],
    remaining_cc_before_search: int,
    subflat_zero_coords: Sequence[int],
    legacy_record_4096: Sequence[int] | None,
) -> dict[str, Any]:
    """Evaluates at most `search_cap` candidate protocols, charging `prices['search']` per candidate!"""
    val0 = fit_info["val0_masks_8"]
    val1 = fit_info["val1_masks_8"]
    theta0_8 = fit_info["theta0_8"]

    # Reserve mandatory post-search verification & minimum hardware cost?
    # Hardware cost varies by actual `scheduled_tx <= max_tx`!
    verify_cc = (1 << ret_bits) * 8 * prices["verify"]
    priv_ret_cc = (p_a + p_b) * prices["priv"] + ret_bits * prices["ret"]

    # Extract ranked linear masks and conjunction specs from the 8 calibrated channel polynomials:
    order_k = sorted(range(8), key=lambda k: (-weights_8[k], k))
    lin_pool: list[int] = []
    conj_pool: list[tuple[int, int, int, int]] = []

    # Always prioritize subflat defining linear masks if subflat-calibrated!
    for h_sub_m in subflat_zero_coords:
        m_zc = int(h_sub_m) & 0xFFF
        if m_zc != 0 and m_zc not in lin_pool:
            lin_pool.append(m_zc)
    # Specifically evaluate the exact subflat defining subspace FIRST when subflat-calibrated!
    exact_subflat_h = [int(m) & 0xFFF for m in subflat_zero_coords if (int(m) & 0xFFF) > 0]

    # If preserving legacy 2-bit distinctions, recover the 2 legacy linear rows first:
    legacy_base: list[int] = []
    if legacy_record_4096 is not None:
        anchors: dict[int, int] = {}
        deltas: set[int] = set()
        for x, z in enumerate(legacy_record_4096):
            deltas.add(x ^ anchors.setdefault(z, x))
        surv = [
            m for m in range(1, 4096)
            if all(((m & d).bit_count() & 1) == 0 for d in deltas)
        ]
        legacy_base = list(_rref_12bit(surv))[:2]
        for lm in legacy_base:
            if lm not in lin_pool:
                lin_pool.append(lm)

    for k in order_k:
        fac = extract_symplectic_channel_factors(theta0_8[k])
        if fac["conjunction_pair"] is not None:
            cp = fac["conjunction_pair"]
            if cp not in conj_pool:
                conj_pool.append(cp)
        for fm in fac["factor_masks"]:
            if fm != 0 and fm not in lin_pool:
                lin_pool.append(fm)

    # Also include unit coordinate masks on high-sensitivity bits if pool is small:
    for i in range(12):
        m_i = 1 << i
        if m_i not in lin_pool and len(lin_pool) < 14:
            lin_pool.append(m_i)
    lin_pool = lin_pool[:14]

    # Build candidate schedule generator stream:
    candidate_specs: list[dict[str, Any]] = []

    # Always include exact subflat schedule FIRST when subflat-calibrated, plus 0-message degenerate fallback:
    if legacy_record_4096 is None and exact_subflat_h and len(exact_subflat_h) <= ret_bits:
        sp_sub = compile_linear_subspace_schedule(_rref_12bit(exact_subflat_h), p_a, p_b, ret_bits)
        if sp_sub is not None and sp_sub["scheduled_tx"] <= max_tx:
            candidate_specs.append(sp_sub)

    z_spec = compile_linear_subspace_schedule([], p_a, p_b, ret_bits)
    if z_spec is not None and legacy_record_4096 is None:
        candidate_specs.append(z_spec)

    # Nonlinear cross-sender AND / OR-of-ANDs AND coupled/shifted tick-fold `col & (ma ^ mb)` candidates:
    if legacy_record_4096 is None and ret_bits >= 1:
        for k in order_k[:4]:
            fac_k = extract_symplectic_channel_factors(theta0_8[k])
            if fac_k["conjunction_pair"] is not None:
                l1_c, a1_c, l2_c, a2_c = fac_k["conjunction_pair"]
                lin_post = fac_k["lin_mask"] if fac_k["kind"] == "LINEAR_XOR_PRODUCT" else 0
                a0_post = fac_k["const"] if fac_k["kind"] == "LINEAR_XOR_PRODUCT" else 0
                sp_fold = compile_coupled_tick_fold_conjunction_schedule(
                    l1_c, a1_c, l2_c, a2_c, lin_post, a0_post, p_a, p_b, ret_bits
                )
                if sp_fold is not None and sp_fold["scheduled_tx"] <= max_tx:
                    candidate_specs.append(sp_fold)
        if conj_pool:
            for or_acc in (False, True):
                for width_c in range(1, min(len(conj_pool), 3) + 1):
                    for comb_c in itertools.combinations(conj_pool[:5], width_c):
                        sp_nl = compile_nonlinear_cross_and_or_schedule(
                            comb_c, lin_pool[:4], p_a, p_b, ret_bits, or_acc
                        )
                        if sp_nl is not None and sp_nl["scheduled_tx"] <= max_tx:
                            candidate_specs.append(sp_nl)

    # Linear subspace candidates (`dim = 1..ret_bits`):
    if legacy_record_4096 is not None:
        if len(legacy_base) == 2 and ret_bits >= 3:
            sp_leg_only = compile_linear_subspace_schedule(legacy_base, p_a, p_b, ret_bits)
            if sp_leg_only is not None and sp_leg_only["scheduled_tx"] <= max_tx:
                candidate_specs.append(sp_leg_only)
            for extra_m in lin_pool:
                h_try = _rref_12bit(legacy_base + [extra_m])
                if len(h_try) == 3:
                    sp_l = compile_linear_subspace_schedule(h_try, p_a, p_b, ret_bits)
                    if sp_l is not None and sp_l["scheduled_tx"] <= max_tx:
                        candidate_specs.append(sp_l)
    else:
        seen_sub: set[tuple[int, ...]] = set()
        for dim_try in range(min(3, ret_bits), 0, -1):
            pool_slice = lin_pool[: (10 if dim_try == 3 else 12)]
            for comb in itertools.combinations(pool_slice, dim_try):
                rref_h = _rref_12bit(comb)
                if len(rref_h) != dim_try or rref_h in seen_sub:
                    continue
                seen_sub.add(rref_h)
                sp_l = compile_linear_subspace_schedule(rref_h, p_a, p_b, ret_bits)
                if sp_l is not None and sp_l["scheduled_tx"] <= max_tx:
                    candidate_specs.append(sp_l)

    best_tuple: tuple[float, float, int, dict[str, Any], list[list[int]], list[int]] | None = None
    candidates_evaluated = 0
    search_spent_cc = 0

    legacy_masks: list[int] = []
    if legacy_record_4096 is not None:
        leg_map: dict[int, int] = {}
        for u_i, z_leg in enumerate(legacy_record_4096):
            leg_map[z_leg] = leg_map.get(z_leg, 0) | (1 << u_i)
        legacy_masks = list(leg_map.values())

    for cand in candidate_specs:
        if candidates_evaluated >= search_cap:
            break
        tx_c = int(cand["scheduled_tx"])
        needed_after_this = (
            search_spent_cc
            + prices["search"]
            + verify_cc
            + priv_ret_cc
            + tx_c * prices["tx"]
        )
        if needed_after_this > remaining_cc_before_search:
            min_possible_after = search_spent_cc + prices["search"] + verify_cc + priv_ret_cc
            if min_possible_after > remaining_cc_before_search:
                break
            continue

        candidates_evaluated += 1
        search_spent_cc += prices["search"]
        cells = eval_schedule_cells_bitplane_4096(cand)

        if legacy_masks:
            ok_leg = True
            for cm in cells:
                if cm == 0:
                    continue
                if sum(1 for lm in legacy_masks if (cm & lm) != 0) > 1:
                    ok_leg = False
                    break
            if not ok_leg:
                continue

        w_cov, r_cov, cert_tab = score_cells_under_calibrated_model(cells, val0, val1, weights_8)
        key = (round(w_cov, 12), round(r_cov, 12), -tx_c)
        if best_tuple is None or key > (best_tuple[0], best_tuple[1], best_tuple[2]):
            best_tuple = (key[0], key[1], key[2], cand, cert_tab, cells)

    if best_tuple is None:
        # Degenerate zero-hardware fallback (`R = 0, p_A = 0, p_B = 0, tx = 0`):
        z0 = compile_linear_subspace_schedule([], 0, 0, 0)
        _check(z0 is not None, "Zero schedule failed")
        recs, cells = eval_schedule_bitmasks_4096(z0)
        w_cov, r_cov, cert_tab = score_cells_under_calibrated_model(cells, val0, val1, weights_8)
        return {
            "schedule": z0,
            "cert_table": cert_tab,
            "records_4096": recs,
            "pred_weighted_cov": w_cov,
            "pred_raw_cov": r_cov,
            "candidates_evaluated": candidates_evaluated,
            "search_spent_cc": search_spent_cc,
        }

    win_cells = best_tuple[5]
    win_recs = [0] * 4096
    for r_idx, cm in enumerate(win_cells):
        if r_idx == 0 or cm == 0:
            continue
        m_bits = cm
        while m_bits:
            lsb = m_bits & -m_bits
            win_recs[lsb.bit_length() - 1] = r_idx
            m_bits ^= lsb

    return {
        "schedule": best_tuple[3],
        "cert_table": best_tuple[4],
        "records_4096": win_recs,
        "pred_weighted_cov": best_tuple[0],
        "pred_raw_cov": best_tuple[1],
        "candidates_evaluated": candidates_evaluated,
        "search_spent_cc": search_spent_cc,
    }


def build_refusal_witnesses(
    records_4096: Sequence[int],
    cert_table: Sequence[Sequence[int]],
    fit_info: dict[str, Any],
) -> dict[str, Any]:
    """Constructs explicit local refusal witnesses for every refused `(record, channel)` cell:
    either a two-history witness `(u0, u1)` in `S_r` where `theta0` differs, OR a nullspace
    alternative-explanation polynomial `theta1 = theta0 ^ v` differing on `u_star in S_r`!
    """
    theta0_8 = fit_info["theta0_8"]
    null_basis = fit_info["null_basis"]
    known_8 = fit_info["known_masks_8"]
    dim_mask = (1 << int(fit_info["dim"])) - 1

    by_r: dict[int, list[int]] = {}
    for u, r in enumerate(records_4096):
        by_r.setdefault(r, []).append(u)

    witnesses: dict[str, dict[str, Any]] = {}
    for r, row in enumerate(cert_table):
        if r not in by_r:
            continue
        us = by_r[r]
        for k, verdict in enumerate(row):
            if verdict != -1:
                continue
            km = known_8[k]
            # Check if calibration uncertainty exists on `S_r`:
            uncertain_u = next((u for u in us if ((km >> u) & 1) == 0), None)
            if uncertain_u is not None:
                if fit_info["dim"] == 4096:
                    witnesses[f"{r}:{k}"] = {
                        "reason": "CALIBRATION_UNOBSERVED_HISTORY",
                        "unobserved_u": uncertain_u,
                    }
                else:
                    phi_u = PHI79_4096[uncertain_u] & dim_mask
                    v_flip = next(v for v in null_basis if ((v & phi_u).bit_count() & 1) == 1)
                    witnesses[f"{r}:{k}"] = {
                        "reason": "CALIBRATION_NULLSPACE_AMBIGUITY",
                        "u_star": uncertain_u,
                        "theta_alt_xor_mask": v_flip,
                    }
            else:
                tk = theta0_8[k]
                u0 = next(u for u in us if ((tk & (PHI79_4096[u] & dim_mask)).bit_count() & 1) == 0)
                u1 = next(u for u in us if ((tk & (PHI79_4096[u] & dim_mask)).bit_count() & 1) == 1)
                witnesses[f"{r}:{k}"] = {
                    "reason": "RECORD_COLLISION_AMBIGUITY",
                    "witness_pair": [u0, u1],
                }
    return witnesses


def _rpc_send(obj: dict[str, Any]) -> dict[str, Any]:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    line = sys.stdin.readline()
    _check(bool(line), "Unexpected EOF from ProbeGateway")
    return json.loads(line)


def execute_interactive_deployment(req: dict[str, Any]) -> dict[str, Any]:
    """Executes one complete single-purse deployment over interactive JSON-RPC probing."""
    t0 = time.perf_counter()
    budget_cc = int(req["budget_cc"])
    prices = {k: int(v) for k, v in req["prices_cc"].items()}
    weights_8 = [float(w) for w in req["forecast_weights_8"]]
    declared_promise = str(req.get("declared_promise", "RM2_DEGREE_LE_2"))
    policy_mode = str(req["policy_mode"])
    legacy_rec = req.get("legacy_record_4096")
    veto_available = bool(req.get("veto_verifier_available", False))
    veto_reserve_cc = int(prices.get("veto", 0)) if veto_available else 0
    eff_budget_cc = budget_cc - veto_reserve_cc
    _check(eff_budget_cc >= 0, "Veto verifier price exceeds deployment budget")
    rng = random.Random(str(req.get("worker_rng_seed", "s13-worker-default")))

    probe_log: list[tuple[int, int]] = []
    spent_obs_cc = 0
    spent_policy_cc = 0
    spent_fit_cc = 0

    def _query_probe(u_hist: int) -> int:
        nonlocal spent_obs_cc
        _check(0 <= u_hist < 4096, f"Invalid history {u_hist}")
        _check(spent_obs_cc + prices["obs"] <= budget_cc, "Observation exceeded budget")
        resp = _rpc_send({"rpc": "probe_history", "u": int(u_hist)})
        y8 = int(resp["y8"])
        spent_obs_cc += prices["obs"]
        probe_log.append((int(u_hist), y8))
        return y8

    # Determine action `(action_id, cal_kind, target_obs, search_cap, p_a, p_b, max_tx, ret_bits)`:
    chosen_action: tuple[str, str, int, int, int, int, int, int]
    subflat_zero_coords: list[int] = []

    if policy_mode == "fixed_action":
        act_id = str(req["fixed_action_id"])
        cand_act = next(a for a in ACTION_CATALOG if a[0] == act_id)
        if spent_policy_cc + prices["policy"] <= eff_budget_cc:
            spent_policy_cc += prices["policy"]
        if max_action_total_cost_cc(cand_act, prices, 0, spent_policy_cc) <= eff_budget_cc:
            chosen_action = cand_act
        else:
            chosen_action = ("FALLBACK_ZERO", "STAGE1_ONLY", 0, 0, 0, 0, 0, 0)

    elif policy_mode == "random_affordable":
        if spent_policy_cc + prices["policy"] <= eff_budget_cc:
            spent_policy_cc += prices["policy"]
        afford = [
            a for a in ACTION_CATALOG
            if max_action_total_cost_cc(a, prices, 0, spent_policy_cc) <= eff_budget_cc
        ]
        chosen_action = rng.choice(afford) if afford else ("FALLBACK_ZERO", "STAGE1_ONLY", 0, 0, 0, 0, 0, 0)

    else:
        # `learned_linear_value` or `passive_matched`:
        # Stage 1: buy 21 exploratory probes when full-79 calibration could fit in the budget;
        # when observation price alone puts 79 probes near/above the purse (`79 * obs + overhead > eff_budget`),
        # buy only the 13 weight-<=1 probes so subflat-targeted calibration (46/56/67) isn't starved!
        min_overhead = prices["policy"] + prices["fit"] + 8 * prices["verify"]
        stage1_seq = (
            EXPLORATORY_STAGE1_21
            if (79 * prices["obs"] + min_overhead + 1400 <= eff_budget_cc)
            else WEIGHT_LE_1_HISTORIES_13
        )
        if len(stage1_seq) * prices["obs"] + min_overhead <= eff_budget_cc:
            if policy_mode == "passive_matched":
                s1_us = rng.sample(range(4096), len(stage1_seq))
            else:
                s1_us = list(stage1_seq)
            for u_q in s1_us:
                _query_probe(u_q)

        spent_policy_cc += prices["policy"]
        ctx12 = extract_stage1_observable_features(probe_log, weights_8, prices, eff_budget_cc)
        theta_w = [float(v) for v in req["frozen_policy_weights"]]

        afford_actions = [
            a for a in ACTION_CATALOG
            if (legacy_rec is None or a[7] == 3)
            and max_action_total_cost_cc(a, prices, len(probe_log), spent_obs_cc + spent_policy_cc) <= eff_budget_cc
        ]
        if not afford_actions:
            chosen_action = ("FALLBACK_ZERO", "STAGE1_ONLY", len(probe_log), 0, 0, 0, 0, 0)
        else:
            best_score = -1e18
            best_act = afford_actions[0]
            for a in afford_actions:
                feats = action_feature_interaction(
                    ctx12, a, prices, eff_budget_cc, len(probe_log), spent_obs_cc + spent_policy_cc
                )
                val = sum(w_i * x_i for w_i, x_i in zip(theta_w, feats))
                if val > best_score:
                    best_score = val
                    best_act = a
            chosen_action = best_act

    act_id, cal_kind, target_obs, s_cap, p_a, p_b, max_tx, ret_bits = chosen_action
    if legacy_rec is not None and ret_bits < 3:
        # Legacy-preserving variant requires 3 collector bits if affordable, else zero-change legacy fallback:
        ret_bits = 3 if max_action_total_cost_cc((act_id, cal_kind, target_obs, s_cap, p_a, p_b, max_tx, 3), prices, len(probe_log), spent_obs_cc + spent_policy_cc) <= eff_budget_cc else 0

    # Stage 2: Acquire remaining calibration observations up to `target_obs`:
    already_set = {u for u, _y in probe_log}
    if policy_mode == "passive_matched":
        rem_need = max(0, target_obs - len(probe_log))
        avail = [u for u in range(4096) if u not in already_set]
        for u_q in rng.sample(avail, min(rem_need, len(avail))):
            _query_probe(u_q)
    else:
        if cal_kind == "FULL_79":
            plan_us = list(FULL_ACTIVE_RM2_79)
        elif cal_kind.startswith("SUBFLAT_"):
            if not probe_log:
                for u_q in WEIGHT_LE_1_HISTORIES_13:
                    if spent_obs_cc + prices["obs"] + spent_policy_cc + prices["fit"] <= eff_budget_cc:
                        _query_probe(u_q)
                        already_set.add(u_q)
            r_sub = 1 if cal_kind == "SUBFLAT_67" else (2 if cal_kind == "SUBFLAT_56" else 3)
            h_sub_rows, _lside = choose_subflat_defining_rows(probe_log, weights_8, min(r_sub, max(1, ret_bits)))
            subflat_zero_coords = list(h_sub_rows)
            plan_us = affine_subflat_rm2_probes(h_sub_rows)
        else:
            plan_us = []

        for u_q in plan_us:
            if len(probe_log) >= target_obs:
                break
            if u_q not in already_set:
                if spent_obs_cc + prices["obs"] + spent_policy_cc + prices["fit"] <= eff_budget_cc:
                    _query_probe(u_q)
                    already_set.add(u_q)

    # Fit calibrated RM model (`1` fit call charged!):
    if spent_obs_cc + spent_policy_cc + prices["fit"] <= eff_budget_cc and probe_log:
        spent_fit_cc += prices["fit"]
        fit_info = fit_rm_gf2_8channels(probe_log, declared_promise)
    else:
        fit_info = {
            "promise_consistent": True,
            "dim": 79,
            "rank": 0,
            "null_dim": 79,
            "theta0_8": [0] * 8,
            "null_basis": [(1 << i) for i in range(79)],
            "known_masks_8": [0] * 8,
            "val1_masks_8": [0] * 8,
            "val0_masks_8": [0] * 8,
        }

    rem_before_search = eff_budget_cc - (spent_obs_cc + spent_policy_cc + spent_fit_cc)
    if not fit_info["promise_consistent"]:
        # Declared promise falsified by observed probe inconsistency -> safe 0-certificate refusal!
        z0 = compile_linear_subspace_schedule([], 0, 0, 0)
        _check(z0 is not None, "Zero schedule failed")
        recs = [0] * 4096
        cert_tab = [[-1] * 8]
        synth = {
            "schedule": z0,
            "cert_table": cert_tab,
            "records_4096": recs,
            "pred_weighted_cov": 0.0,
            "pred_raw_cov": 0.0,
            "candidates_evaluated": 0,
            "search_spent_cc": 0,
        }
    else:
        synth = synthesize_metered_schedule(
            fit_info=fit_info,
            weights_8=weights_8,
            p_a=p_a,
            p_b=p_b,
            max_tx=max_tx,
            ret_bits=ret_bits,
            search_cap=s_cap,
            prices=prices,
            remaining_cc_before_search=rem_before_search,
            subflat_zero_coords=subflat_zero_coords,
            legacy_record_4096=legacy_rec,
        )

    sched = synth["schedule"]
    actual_pa = int(sched["p_a_bits"])
    actual_pb = int(sched["p_b_bits"])
    actual_r = int(sched["retained_bits"])
    actual_tx = int(sched["scheduled_tx"])
    spent_search_cc = int(synth["search_spent_cc"])
    verify_checks = (1 << actual_r) * 8
    spent_verify_cc = verify_checks * prices["verify"]
    spent_priv_cc = (actual_pa + actual_pb) * prices["priv"]
    spent_tx_cc = actual_tx * prices["tx"]
    spent_ret_cc = actual_r * prices["ret"]

    cert_table = synth["cert_table"]
    veto_called = False
    veto_triggered = False
    veto_price = int(prices.get("veto", 0))
    cur_total = (
        spent_obs_cc
        + spent_fit_cc
        + spent_policy_cc
        + spent_search_cc
        + spent_verify_cc
        + spent_priv_cc
        + spent_tx_cc
        + spent_ret_cc
    )
    if veto_available and veto_price > 0 and (cur_total + veto_price) <= budget_cc:
        has_any_cert = any(v in (0, 1) for row in cert_table for v in row)
        if has_any_cert:
            v_resp = _rpc_send(
                {
                    "rpc": "veto_verify_plan",
                    "schedule": sched,
                    "cert_table": cert_table,
                }
            )
            veto_called = True
            spent_verify_cc += veto_price
            verify_checks += 1
            if bool(v_resp["vetoed"]):
                veto_triggered = True
                cert_table = [[(-2 if v == -2 else -1) for v in row] for row in cert_table]

    refusal_witnesses = (
        build_refusal_witnesses(synth["records_4096"], cert_table, fit_info)
        if fit_info["promise_consistent"] and not veto_triggered
        else {
            "0:0": {
                "reason": "VETO_VERIFIER_REJECTED" if veto_triggered else "DECLARED_PROMISE_FALSIFIED"
            }
        }
    )

    total_spent_cc = (
        spent_obs_cc
        + spent_fit_cc
        + spent_policy_cc
        + spent_search_cc
        + spent_verify_cc
        + spent_priv_cc
        + spent_tx_cc
        + spent_ret_cc
    )
    _check(total_spent_cc <= budget_cc, f"Budget exceeded: {total_spent_cc} > {budget_cc}")
    controller_wall_us = round((time.perf_counter() - t0) * 1e6, 2)

    return {
        "chosen_action_id": act_id,
        "declared_promise": declared_promise,
        "promise_consistent": bool(fit_info["promise_consistent"]),
        "calibrated_rank": int(fit_info["rank"]),
        "calibrated_null_dim": int(fit_info["null_dim"]),
        "subflat_zero_coords": subflat_zero_coords,
        "veto_called": veto_called,
        "veto_triggered": veto_triggered,
        "schedule": sched,
        "cert_table": cert_table,
        "refusal_witnesses": refusal_witnesses,
        "probe_log": [[u, y] for u, y in probe_log],
        "ledger_cc": {
            "budget_cc": budget_cc,
            "observations_count": len(probe_log),
            "observations_cc": spent_obs_cc,
            "fit_calls": 1 if spent_fit_cc > 0 else 0,
            "fitting_cc": spent_fit_cc,
            "policy_steps": 1 if spent_policy_cc > 0 else 0,
            "policy_execution_cc": spent_policy_cc,
            "search_candidates_evaluated": int(synth["candidates_evaluated"]),
            "search_cc": spent_search_cc,
            "verification_checks": verify_checks,
            "veto_passes": 1 if veto_called else 0,
            "verification_cc": spent_verify_cc,
            "private_bits": actual_pa + actual_pb,
            "private_bits_cc": spent_priv_cc,
            "scheduled_messages_incl_zeros": actual_tx,
            "messages_cc": spent_tx_cc,
            "retained_bits": actual_r,
            "final_memory_cc": spent_ret_cc,
            "total_spent_cc": total_spent_cc,
            "remaining_cc": budget_cc - total_spent_cc,
        },
        "worker_wall_us": controller_wall_us,
    }


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        cmd = msg.get("cmd")
        if cmd == "ping_isolation":
            can_imp = False
            try:
                __import__("llmopt")
                can_imp = True
            except Exception:
                can_imp = False
            sys.stdout.write(
                json.dumps(
                    {
                        "rpc": "result",
                        "can_import_repo_package": can_imp,
                        "isolated_flags_ok": bool(sys.flags.isolated),
                        "optimize_flag": int(sys.flags.optimize),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            sys.stdout.flush()
        elif cmd == "run_deployment":
            res = execute_interactive_deployment(msg["request"])
            sys.stdout.write(json.dumps({"rpc": "result", "deployment": res}, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif cmd == "shutdown":
            sys.stdout.write(json.dumps({"rpc": "bye"}, separators=(",", ":")) + "\n")
            sys.stdout.flush()
            return
        else:
            raise ValueError(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
