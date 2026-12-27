"""Standalone Isolated Synthesis 14 Meta-Reasoning Deployment Worker (`python -I -S -P -O`).

Executed in `/tmp` as an OS-isolated JSON-RPC subprocess with zero repository imports, zero
filesystem access, zero task labels, zero hidden transitions, and zero revealed questions.

Receives ONLY:
  - interactive anonymous calibration probe responses `(u, y8)` via `probe_history` RPC,
  - 8-channel question-arrival forecast `forecast_weights_8`,
  - 100.00-credit (`10,000`-centicredit) purse & 8-category tariff `prices_cc`,
  - frozen meta-controller weights, priority-ranker weights, DSL tier flag (`V1` vs `V2`),
    and optional dev-learned compiled method bank.

Meters and reserves ALL 8 required categories at event level:
  `observation`, `reasoning`, `deciding`, `experimenting`,
  `compiling`, `memory`, `communication`, `verification`.

Zero repo imports; zero removable `assert`s; zero built-in `hash()`; zero user-home paths.
"""

from __future__ import annotations

from functools import lru_cache
import itertools
import json
import random
import sys
import time
from typing import Any, Sequence


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


ALL_4096_MASK: int = (1 << 4096) - 1

INPUT_BITPLANE_12: tuple[int, ...] = tuple(
    sum((1 << u) for u in range(4096) if ((u >> b) & 1))
    for b in range(12)
)

PAIR_INDICES_66: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(12) for j in range(i + 1, 12)
)

MONOMIAL_BITPLANE_79: tuple[int, ...] = (
    (ALL_4096_MASK,)
    + INPUT_BITPLANE_12
    + tuple(INPUT_BITPLANE_12[i] & INPUT_BITPLANE_12[j] for i, j in PAIR_INDICES_66)
)


def _rm2_row79(u: int) -> int:
    mask = 1 | ((u & 0xFFF) << 1)
    idx = 13
    for i, j in PAIR_INDICES_66:
        if ((u >> i) & 1) and ((u >> j) & 1):
            mask |= 1 << idx
        idx += 1
    return mask


RM2_ROWS_4096: tuple[int, ...] = tuple(_rm2_row79(u) for u in range(4096))

WEIGHT_LE_1_HISTORIES_13: tuple[int, ...] = (0,) + tuple(1 << i for i in range(12))
FULL_ACTIVE_RM2_79: tuple[int, ...] = (
    WEIGHT_LE_1_HISTORIES_13
    + tuple((1 << i) | (1 << j) for i, j in PAIR_INDICES_66)
)
EXPLORATORY_W2_PAIRS_8: tuple[tuple[int, int], ...] = (
    (0, 6), (1, 7), (2, 8), (3, 9), (0, 1), (6, 7), (4, 10), (5, 11),
)
EXPLORATORY_STAGE1_21: tuple[int, ...] = WEIGHT_LE_1_HISTORIES_13 + tuple(
    (1 << i) | (1 << j) for i, j in EXPLORATORY_W2_PAIRS_8
)
DIAGNOSTIC_CUBE3_PROBES_4: tuple[int, ...] = (
    (1 << 0) | (1 << 1) | (1 << 6),
    (1 << 2) | (1 << 3) | (1 << 8),
    (1 << 4) | (1 << 5) | (1 << 10),
    (1 << 1) | (1 << 6) | (1 << 7),
)


# ==============================================================================
# 1. Event-Level 8-Category Reservation & Actual Spend Ledger
# ==============================================================================

ACTION_TO_CATEGORY: dict[str, str] = {
    "obs_probe": "observation",
    "fit_unit": "reasoning",
    "candidate_eval": "reasoning",
    "decide_step": "deciding",
    "priority_score": "deciding",
    "diagnose_attempt": "experimenting",
    "method_pilot": "experimenting",
    "dsl_compile": "compiling",
    "sched_compile": "compiling",
    "priv_bit": "memory",
    "ret_bit": "memory",
    "lib_slot": "memory",
    "comm_tx": "communication",
    "verify_cell": "verification",
    "verify_residual": "verification",
}

EIGHT_CATEGORIES: tuple[str, ...] = (
    "observation",
    "reasoning",
    "deciding",
    "experimenting",
    "compiling",
    "memory",
    "communication",
    "verification",
)


class EventReservationLedger:
    """Strict event-level centicredit purse enforcing `spent_cc + reserved_cc <= budget_cc`."""

    def __init__(self, budget_cc: int, prices_cc: dict[str, int]) -> None:
        self.budget_cc = int(budget_cc)
        self.prices_cc = {k: int(v) for k, v in prices_cc.items()}
        self.spent_cc = 0
        self.reserved_cc = 0
        self.peak_committed_cc = 0
        self.by_cat: dict[str, int] = {c: 0 for c in EIGHT_CATEGORIES}
        self.events: list[dict[str, Any]] = []

    def available_unreserved(self) -> int:
        return self.budget_cc - (self.spent_cc + self.reserved_cc)

    def can_afford(self, action: str, count: int = 1, extra_future_reserve_cc: int = 0) -> bool:
        cost = int(count) * self.prices_cc[action]
        return (self.spent_cc + self.reserved_cc + cost + int(extra_future_reserve_cc)) <= self.budget_cc

    def set_reserve(self, new_reserve_cc: int) -> None:
        nr = max(0, int(new_reserve_cc))
        _req(
            self.spent_cc + nr <= self.budget_cc,
            f"Reservation overrun: spent={self.spent_cc} + reserve={nr} > {self.budget_cc}",
        )
        self.reserved_cc = nr
        if self.spent_cc + self.reserved_cc > self.peak_committed_cc:
            self.peak_committed_cc = self.spent_cc + self.reserved_cc

    def charge(self, action: str, count: int = 1, new_reserve_cc: int | None = None) -> int:
        cnt = int(count)
        _req(cnt >= 0 and action in ACTION_TO_CATEGORY, f"Invalid charge {action}:{cnt}")
        unit_p = self.prices_cc[action]
        delta = cnt * unit_p
        nr = self.reserved_cc if new_reserve_cc is None else max(0, int(new_reserve_cc))
        _req(
            self.spent_cc + delta + nr <= self.budget_cc,
            f"Purse overrun on {action}: {self.spent_cc} + {delta} + {nr} > {self.budget_cc}",
        )
        self.spent_cc += delta
        self.reserved_cc = nr
        if self.spent_cc + self.reserved_cc > self.peak_committed_cc:
            self.peak_committed_cc = self.spent_cc + self.reserved_cc
        cat = ACTION_TO_CATEGORY[action]
        self.by_cat[cat] += delta
        self.events.append({
            "seq": len(self.events),
            "category": cat,
            "action": action,
            "count": cnt,
            "unit_price_cc": unit_p,
            "delta_cc": delta,
            "reserved_after_cc": self.reserved_cc,
            "spent_after_cc": self.spent_cc,
        })
        return delta

    def finalize_summary(self) -> dict[str, Any]:
        if self.reserved_cc != 0:
            self.charge("decide_step", 0, new_reserve_cc=0)
        return {
            "budget_cc": self.budget_cc,
            "actual_spent_cc": self.spent_cc,
            "peak_reserved_plus_spent_cc": self.peak_committed_cc,
            "remaining_cc": self.budget_cc - self.spent_cc,
            "by_category_cc": dict(self.by_cat),
        }


# ==============================================================================
# 2. GF(2) RM(2, 12) Calibration, Nullspace Soundness & Fast 4,096-Bit FWHT
# ==============================================================================


def _eval_poly79_bitplane(vec79: int) -> int:
    acc = 0
    v = vec79
    while v:
        lsb = v & -v
        b_i = lsb.bit_length() - 1
        acc ^= MONOMIAL_BITPLANE_79[b_i]
        v ^= lsb
    return acc


def fit_rm2_with_residual_guard(probes: Sequence[tuple[int, int]]) -> dict[str, Any]:
    pivots: dict[int, tuple[int, int]] = {}
    inconsistent_mask8 = 0
    for u, y8 in probes:
        row = RM2_ROWS_4096[u]
        rhs = y8 & 0xFF
        for p in sorted(pivots.keys(), reverse=True):
            if (row >> p) & 1:
                pr, py = pivots[p]
                row ^= pr
                rhs ^= py
        if row == 0:
            if rhs != 0:
                inconsistent_mask8 |= rhs
        else:
            msb = row.bit_length() - 1
            for ep in list(pivots.keys()):
                er, ey = pivots[ep]
                if (er >> msb) & 1:
                    pivots[ep] = (er ^ row, ey ^ rhs)
            pivots[msb] = (row, rhs)

    theta0_8 = [0] * 8
    for p, (_r, py) in pivots.items():
        for k in range(8):
            if (py >> k) & 1:
                theta0_8[k] |= 1 << p

    pivot_set = set(pivots.keys())
    null_basis: list[int] = []
    for f_col in range(79):
        if f_col in pivot_set:
            continue
        vec = 1 << f_col
        for p, (pr, _py) in pivots.items():
            if (pr >> f_col) & 1:
                vec |= 1 << p
        null_basis.append(vec)

    ambig_mask = 0
    for w_vec in null_basis:
        ambig_mask |= _eval_poly79_bitplane(w_vec)
    known_mask = ALL_4096_MASK ^ ambig_mask

    bitplanes_8: list[int] = []
    val1_masks: list[int] = []
    val0_masks: list[int] = []
    for k in range(8):
        bp = _eval_poly79_bitplane(theta0_8[k])
        bitplanes_8.append(bp)
        if (inconsistent_mask8 >> k) & 1:
            # Fail-closed guard: never emit accepted certificates on an out-of-family channel!
            val1_masks.append(0)
            val0_masks.append(0)
        else:
            val1_masks.append(bp & known_mask)
            val0_masks.append((ALL_4096_MASK ^ bp) & known_mask)

    return {
        "inconsistent_channel_mask8": inconsistent_mask8,
        "rank": len(pivots),
        "null_dim": len(null_basis),
        "theta0_8": theta0_8,
        "null_basis": null_basis,
        "known_mask": known_mask,
        "bitplanes_8": bitplanes_8,
        "val1_masks_8": val1_masks,
        "val0_masks_8": val0_masks,
    }


def _fwht_4096(val1_mask_4096: int) -> list[int]:
    arr = [1 if ((val1_mask_4096 >> u) & 1) == 0 else -1 for u in range(4096)]
    step = 1
    while step < 4096:
        jump = step << 1
        for base in range(0, 4096, jump):
            for i in range(base, base + step):
                a = arr[i]
                b = arr[i + step]
                arr[i] = a + b
                arr[i + step] = a - b
        step = jump
    return arr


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


def affine_subflat_rm2_probes(h_rows: Sequence[int]) -> list[int]:
    basis_h = _rref_12bit(h_rows)
    if not basis_h:
        return list(FULL_ACTIVE_RM2_79)
    pivots_h = [b.bit_length() - 1 for b in basis_h]
    piv_set = set(pivots_h)
    free_coords = [i for i in range(12) if i not in piv_set]
    basis_v: list[int] = []
    for j in free_coords:
        v = 1 << j
        for b, p in zip(basis_h, pivots_h):
            if (b >> j) & 1:
                v |= 1 << p
        basis_v.append(v)
    probes = [0]
    seen = {0}
    for v in basis_v:
        if v not in seen:
            probes.append(v)
            seen.add(v)
    for idx_a in range(len(basis_v)):
        for idx_b in range(idx_a + 1, len(basis_v)):
            u_pair = basis_v[idx_a] ^ basis_v[idx_b]
            if u_pair not in seen:
                probes.append(u_pair)
                seen.add(u_pair)
    return probes


# ==============================================================================
# 3. 6-Tick Streaming Compilers (V1 Linear Subspaces + V2 Post-Commit-1 Nonlinear Collector Extension)
# ==============================================================================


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


@lru_cache(maxsize=8192)
def _best_sender_port_plan(
    demands6: tuple[int, ...],
    priv_cap: int,
) -> tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None:
    k = len(demands6)
    per_tick = tuple(
        sum(((d >> t) & 1) << i for i, d in enumerate(demands6))
        for t in range(6)
    )
    states: dict[tuple[int, ...], tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {
        (): (0, (), (), ())
    }
    for t in range(6):
        nxt: dict[tuple[int, ...], tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {}
        for sp, (cost, wire, maps, keep) in states.items():
            for nsp, m, rows in _port_transitions(k, priv_cap, sp, per_tick[t], t == 5):
                cand = (cost + int(m != 0), wire + (m,), maps + (rows,), keep + (nsp,))
                prev = nxt.get(nsp)
                if prev is None or cand[0] < prev[0] or (cand[0] == prev[0] and cand[1] < prev[1]):
                    nxt[nsp] = cand
        states = nxt
    return states.get(())


def compile_linear_subspace_schedule(
    h_rows: Sequence[int],
    p_a: int,
    p_b: int,
    ret_bits: int,
) -> dict[str, Any] | None:
    basis = _rref_12bit(h_rows)
    d = len(basis)
    if d > ret_bits:
        return None
    if d == 0:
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
            "col_next_lut": [[(rc >> 2) for rc in range(32)] for _ in range(6)],
            "scheduled_tx": 0,
            "family": "ZERO_NOOP",
        }

    dem_a = tuple(m & 63 for m in basis)
    dem_b = tuple((m >> 6) & 63 for m in basis)
    plan_a = _best_sender_port_plan(dem_a, p_a)
    plan_b = _best_sender_port_plan(dem_b, p_b)
    if plan_a is None or plan_b is None:
        return None

    def _side_luts(
        plan: tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]],
        p_cap: int,
    ) -> tuple[int, list[int], list[list[int]]]:
        _c, wire, maps, keep = plan
        sched_mask = 0
        msg_luts = [0] * 6
        priv_luts = [[0] * 8 for _ in range(6)]
        lim_p = 1 << p_cap
        for t in range(6):
            rows_t = maps[t]
            w_row = rows_t[-1]
            d_old = 0 if t == 0 else len(keep[t - 1])
            n_keep = len(keep[t])
            if wire[t] != 0:
                sched_mask |= 1 << t
            mlut = 0
            for ps in range(lim_p):
                for b_in in (0, 1):
                    idx = (ps << 1) | b_in
                    src_vec = (ps & ((1 << d_old) - 1)) | (b_in << d_old)
                    if wire[t] != 0 and ((w_row & src_vec).bit_count() & 1):
                        mlut |= 1 << idx
                    ns = 0
                    for j in range(n_keep):
                        if ((rows_t[j] & src_vec).bit_count()) & 1:
                            ns |= 1 << j
                    priv_luts[t][idx] = 0 if t == 5 else ns
            msg_luts[t] = mlut if wire[t] != 0 else 0
        return sched_mask, msg_luts, priv_luts

    sa, mla, pla = _side_luts(plan_a, p_a)
    sb, mlb, plb = _side_luts(plan_b, p_b)
    wire_a = plan_a[1]
    wire_b = plan_b[1]
    lim_c = 1 << ret_bits
    col_luts: list[list[int]] = []
    for t in range(6):
        wa = wire_a[t]
        wb = wire_b[t]
        row32 = [0] * 32
        for c in range(lim_c):
            for ma in (0, 1):
                for mb in (0, 1):
                    cn = c ^ (wa if ma else 0) ^ (wb if mb else 0)
                    row32[(c << 2) | (ma << 1) | mb] = cn & (lim_c - 1)
        col_luts.append(row32)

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
        "col_next_lut": col_luts,
        "scheduled_tx": sa.bit_count() + sb.bit_count(),
        "family": f"LINEAR_SUBSPACE_DIM{d}",
    }


def _single_side_multi_emit_luts(
    tick_to_mask_and_off: dict[int, tuple[int, int]],
    p_cap: int,
) -> tuple[int, list[int], list[list[int]]] | None:
    """Compiles scheduled single-sender linear emissions `{t_emit: (mask6, const_off)}` into `p_cap <= 2` latches."""
    tasks = sorted(tick_to_mask_and_off.items())
    latch_owner = [[-1] * 6 for _ in range(p_cap)]
    task_latch: dict[int, int] = {}
    for idx_t, (te, (mk, _of)) in enumerate(tasks):
        if (mk >> (te + 1)) != 0:
            return None
        early = mk & ((1 << te) - 1)
        if early == 0:
            task_latch[te] = -1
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
        task_latch[te] = placed

    sched_m = 0
    mluts = [0] * 6
    pluts = [[0] * 8 for _ in range(6)]
    lim_p = 1 << p_cap
    for t in range(6):
        if t in tick_to_mask_and_off:
            sched_m |= 1 << t
        for ps in range(lim_p):
            for b_in in (0, 1):
                idx = (ps << 1) | b_in
                if t in tick_to_mask_and_off:
                    mk_e, of_e = tick_to_mask_and_off[t]
                    lb_e = task_latch[t]
                    lat_v = ((ps >> lb_e) & 1) if lb_e >= 0 else 0
                    cur_v = b_in if ((mk_e >> t) & 1) else 0
                    if (lat_v ^ cur_v ^ of_e) & 1:
                        mluts[t] |= 1 << idx
                ns = 0
                if t < 5:
                    for lb in range(p_cap):
                        ow_now = latch_owner[lb][t]
                        ow_prev = latch_owner[lb][t - 1] if t > 0 else -1
                        if ow_now >= 0:
                            prev_v = ((ps >> lb) & 1) if (ow_prev == ow_now) else 0
                            mk_o = tasks[ow_now][1][0]
                            tap_v = b_in if ((mk_o >> t) & 1) else 0
                            if (prev_v ^ tap_v) & 1:
                                ns |= 1 << lb
                pluts[t][idx] = ns
    return sched_m, mluts, pluts


def compile_darboux_sync_xor_and_schedule(
    cross_pairs: Sequence[tuple[int, int, int, int]],
    lin_res_12: int,
    const_off: int,
    p_a: int,
    p_b: int,
    ret_bits: int,
    or_mode: bool = False,
) -> dict[str, Any] | None:
    """Post-Commit-1 V2 Nonlinear Collector Extension (`col ^= (ma & mb)` or `col |= (ma & mb)`):
    Emits up to 3 cross-sender pairs `((a_r.u_A ^ oa_r), (b_r.u_B ^ ob_r))` on synchronous ticks
    into `R = 1` retained bit (`col ^= (ma & mb)` certifies rank-4 bent4 and rank-6 bent6 at 100%!).
    """
    if ret_bits < 1 or not cross_pairs or len(cross_pairs) > 3:
        return None
    min_ticks: list[int] = []
    for ma6, _oa, mb6, _ob in cross_pairs:
        ta = (ma6.bit_length() - 1) if ma6 > 0 else 0
        tb = (mb6.bit_length() - 1) if mb6 > 0 else 0
        min_ticks.append(max(ta, tb))

    need_lin_tick = (lin_res_12 != 0 or const_off != 0) and (not or_mode)
    lin_a = lin_res_12 & 63
    lin_b = (lin_res_12 >> 6) & 63
    min_lin_t = max(
        (lin_a.bit_length() - 1) if lin_a > 0 else 0,
        (lin_b.bit_length() - 1) if lin_b > 0 else 0,
    )
    total_slots = len(cross_pairs) + (1 if need_lin_tick else 0)
    if total_slots > 6:
        return None

    for perm_ticks in itertools.permutations(range(6), total_slots):
        pair_ticks = perm_ticks[: len(cross_pairs)]
        if any(pair_ticks[i] < min_ticks[i] for i in range(len(cross_pairs))):
            continue
        lin_tick = perm_ticks[-1] if need_lin_tick else -1
        if need_lin_tick and lin_tick < min_lin_t:
            continue

        map_a: dict[int, tuple[int, int]] = {}
        map_b: dict[int, tuple[int, int]] = {}
        for idx_p, tp in enumerate(pair_ticks):
            ma6, oa, mb6, ob = cross_pairs[idx_p]
            map_a[tp] = (ma6, oa)
            map_b[tp] = (mb6, ob)
        if need_lin_tick:
            if lin_a != 0 or const_off != 0:
                map_a[lin_tick] = (lin_a, const_off)
            if lin_b != 0:
                map_b[lin_tick] = (lin_b, 0)

        la = _single_side_multi_emit_luts(map_a, p_a)
        if la is None:
            continue
        lb = _single_side_multi_emit_luts(map_b, p_b)
        if lb is None:
            continue

        sa, mla, pla = la
        sb, mlb, plb = lb
        pair_tick_set = set(pair_ticks)
        lim_c = 1 << ret_bits
        col_luts: list[list[int]] = []
        for t in range(6):
            row32 = [0] * 32
            for c in range(lim_c):
                for ma in (0, 1):
                    for mb in (0, 1):
                        cn = c
                        if t in pair_tick_set:
                            ab = ma & mb
                            cn = (c | ab) if or_mode else (c ^ ab)
                        elif t == lin_tick:
                            cn = c ^ ma ^ mb
                        row32[(c << 2) | (ma << 1) | mb] = cn & (lim_c - 1)
            col_luts.append(row32)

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
            "col_next_lut": col_luts,
            "scheduled_tx": sa.bit_count() + sb.bit_count(),
            "family": "NONLINEAR_OR_SYNC_AND" if or_mode else "NONLINEAR_DARBOUX_XOR_SYNC_AND",
        }
    return None


def eval_schedule_cells_bitplane_4096(spec: dict[str, Any]) -> list[int]:
    lim_c = 1 << int(spec["retained_bits"])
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
        ia_m = (
            npa0 & npa1 & nba, npa0 & npa1 & ba,
            pa0 & npa1 & nba, pa0 & npa1 & ba,
            npa0 & pa1 & nba, npa0 & pa1 & ba,
            pa0 & pa1 & nba, pa0 & pa1 & ba,
        )

        npb0 = ALL_4096_MASK ^ pb0
        npb1 = ALL_4096_MASK ^ pb1
        ib_m = (
            npb0 & npb1 & nbb, npb0 & npb1 & bb,
            pb0 & npb1 & nbb, pb0 & npb1 & bb,
            npb0 & pb1 & nbb, npb0 & pb1 & bb,
            pb0 & pb1 & nbb, pb0 & pb1 & bb,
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


def score_cells_soundly(
    cells: Sequence[int],
    val0_masks_8: Sequence[int],
    val1_masks_8: Sequence[int],
    weights_8: Sequence[float],
) -> tuple[float, float, list[list[int]]]:
    w_sum = float(sum(weights_8))
    w_hits = 0.0
    r_hits = 0
    cert_tab: list[list[int]] = []
    for c_mask in cells:
        if c_mask == 0:
            cert_tab.append([-2] * 8)
            continue
        cnt = c_mask.bit_count()
        row = [-1] * 8
        for k in range(8):
            if (c_mask & ~val0_masks_8[k]) == 0:
                row[k] = 0
                r_hits += cnt
                w_hits += float(weights_8[k]) * cnt
            elif (c_mask & ~val1_masks_8[k]) == 0:
                row[k] = 1
                r_hits += cnt
                w_hits += float(weights_8[k]) * cnt
        cert_tab.append(row)
    return (w_hits / (4096.0 * w_sum)), (r_hits / (4096.0 * 8.0)), cert_tab


def build_s14_refusal_witnesses(
    cells: Sequence[int],
    cert_table: Sequence[Sequence[int]],
    fit_info: dict[str, Any],
) -> tuple[dict[str, dict[str, int | str]], list[tuple[int, int, int]]]:
    """Builds exact refusal witnesses AND returns colliding incompatible history pairs `(k, u0, u1)` for 14A!"""
    inconsistent = int(fit_info["inconsistent_channel_mask8"])
    null_basis = fit_info["null_basis"]
    bps = fit_info["bitplanes_8"]
    witnesses: dict[str, dict[str, int | str]] = {}
    collision_pairs: list[tuple[int, int, int]] = []

    for r_idx, c_mask in enumerate(cells):
        if c_mask == 0:
            continue
        for k in range(8):
            if cert_table[r_idx][k] != -1:
                continue
            wkey = f"{r_idx}:{k}"
            if (inconsistent >> k) & 1:
                witnesses[wkey] = {"kind": "PROMISE_VIOLATION_GUARD"}
                continue
            ones_in_cell = c_mask & bps[k]
            zeros_in_cell = c_mask & (ALL_4096_MASK ^ bps[k])
            if ones_in_cell != 0 and zeros_in_cell != 0:
                u1 = (ones_in_cell & -ones_in_cell).bit_length() - 1
                u0 = (zeros_in_cell & -zeros_in_cell).bit_length() - 1
                witnesses[wkey] = {"kind": "RECORD_COLLISION", "u0": u0, "u1": u1}
                if len(collision_pairs) < 24:
                    collision_pairs.append((k, u0, u1))
            else:
                # Must be nullspace ambiguity! Find null vector nonzero at some u in c_mask:
                found_null = False
                for nv in null_basis:
                    amb = c_mask & _eval_poly79_bitplane(nv)
                    if amb != 0:
                        ua = (amb & -amb).bit_length() - 1
                        witnesses[wkey] = {"kind": "NULLSPACE_AMBIGUITY", "u0": ua, "null_vec79": nv}
                        found_null = True
                        break
                _req(found_null, f"Unexplained abstention at {wkey}")
    return witnesses, collision_pairs


# ==============================================================================
# 4. General Method Operation Language (14B Frozen V1 DSL + Post-Commit-1 14D V2 Extension)
# ==============================================================================

# General DSL Program tuple: `(prog_id, extractor_op, transform_op, subspace_builder_op, collector_mode)`
METHOD_DSL_V1_PROGRAMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("P0_OLD_S13_RREF_DESC", "GRAD_AND_2DIFF", "GLOBAL_RREF", "BUILD_DESC_3_2_1", "LINEAR_ONLY"),
    ("P1_UNIT_COORDS_ASC", "UNIT_12", "IDENTITY", "BUILD_ASC_1_2_3", "LINEAR_ONLY"),
    ("P2_SECOND_DIFF_RADICAL_ONLY", "SECOND_DIFF_12", "PER_CH_RREF", "BUILD_2D_ONLY", "LINEAR_ONLY"),
    ("P3_PAIRWISE_XOR_GRAD", "FIRST_DIFF_12", "PAIRWISE_XOR_CLOSURE", "BUILD_DESC_3_2_1", "LINEAR_ONLY"),
    ("P4_COLLISION_FILTERED_AGREEMENT", "PARITY_AGREEMENT_512", "COLLISION_AND_DIFF_CLOSURE", "PER_CH_YIELD_3_2_1", "LINEAR_ONLY"),
    ("P5_AGREEMENT_DIFF_CLOSURE_PURE", "PARITY_AGREEMENT_512", "DIFF_CLOSURE_ONLY", "PER_CH_YIELD_3_2_1", "LINEAR_ONLY"),
)

METHOD_DSL_V2_EXTENSION_PROGRAMS: tuple[tuple[str, str, str, str, str], ...] = METHOD_DSL_V1_PROGRAMS + (
    ("P6_DARBOUX_NONLINEAR_SYNC_XOR_AND", "PARITY_AGREEMENT_AND_BILINEAR_DARBOUX", "DARBOUX_FACTOR_PLUS_DIFF", "PER_CH_YIELD_PLUS_SYNC_XOR_AND", "LINEAR_PLUS_SYNC_XOR_AND"),
)


def _extract_second_diff_rows(theta79: int) -> list[int]:
    s_rows = [0] * 12
    idx = 13
    for i, j in PAIR_INDICES_66:
        if (theta79 >> idx) & 1:
            s_rows[i] |= 1 << j
            s_rows[j] |= 1 << i
        idx += 1
    return [r for r in s_rows if r != 0]


def _extract_cross_darboux_pairs(theta79: int) -> tuple[list[tuple[int, int, int, int]], int, int] | None:
    """General GF(2) outer-product factorization of the 6x6 cross-sender bilinear derivative block
    into `<= 3` hyperbolic Darboux pairs `((a_r.u_A ^ oa_r) & (b_r.u_B ^ ob_r))` + linear residual.
    """
    c0 = theta79 & 1
    lin12 = (theta79 >> 1) & 0xFFF
    same_side = False
    m_ab = [0] * 6
    idx = 13
    for i, j in PAIR_INDICES_66:
        if (theta79 >> idx) & 1:
            if (i < 6 and j < 6) or (i >= 6 and j >= 6):
                same_side = True
            elif i < 6 and j >= 6:
                m_ab[i] |= 1 << (j - 6)
        idx += 1

    if same_side or all(r == 0 for r in m_ab):
        return None

    rem_rows = list(m_ab)
    pairs_ab: list[tuple[int, int]] = []
    for _ in range(4):
        piv_i = next((i for i in range(6) if rem_rows[i] != 0), -1)
        if piv_i < 0:
            break
        b_vec = rem_rows[piv_i]
        piv_j = (b_vec & -b_vec).bit_length() - 1
        a_vec = 0
        for i in range(6):
            if (rem_rows[i] >> piv_j) & 1:
                a_vec |= 1 << i
                rem_rows[i] ^= b_vec
        pairs_ab.append((a_vec, b_vec))

    if any(r != 0 for r in rem_rows) or not (1 <= len(pairs_ab) <= 3):
        return None

    if len(pairs_ab) == 1:
        a0, b0 = pairs_ab[0]
        for oa in (0, 1):
            for ob in (0, 1):
                cand_lin = (a0 if ob else 0) | ((b0 << 6) if oa else 0)
                cand_c0 = oa & ob
                if cand_lin == lin12 and cand_c0 == c0:
                    return ([(a0, oa, b0, ob)], 0, 0)
    return ([(a_v, 0, b_v, 0) for a_v, b_v in pairs_ab], lin12, c0)


def generate_candidates_under_dsl_program(
    prog: tuple[str, str, str, str, str],
    fit_info: dict[str, Any],
    weights_8: Sequence[float],
    collision_pairs: Sequence[tuple[int, int, int]],
    p_a: int,
    p_b: int,
    max_tx: int,
    ret_bits: int,
    subflat_rows: Sequence[int],
) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
    """Executes V1 or V2 DSL program `prog` to emit `(tag_tuple, compiled_schedule)` candidates."""
    _pid, ext_op, tr_op, sb_op, col_mode = prog
    theta0_8 = fit_info["theta0_8"]
    bps = fit_info["bitplanes_8"]
    order_k = sorted(range(8), key=lambda k: (-float(weights_8[k]), k))

    out: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add_lin(rows: Sequence[int]) -> None:
        rh = _rref_12bit(rows)
        d_sub = len(rh)
        if not rh or d_sub > ret_bits or ("LIN", rh) in seen_keys:
            return
        seen_keys.add(("LIN", rh))
        # Compile into minimal feasible hardware `(pa_t <= p_a, pb_t <= p_b, r_use = d_sub)`
        # so 1D/2D subspaces never pay for unused private latches or unused retained collector bits!
        best_sc: dict[str, Any] | None = None
        best_hw_key: tuple[int, int] | None = None
        for pa_t in range(p_a + 1):
            for pb_t in range(p_b + 1):
                sc = compile_linear_subspace_schedule(rh, pa_t, pb_t, d_sub)
                if sc is not None and sc["scheduled_tx"] <= max_tx:
                    hk = (int(sc["scheduled_tx"]), pa_t + pb_t)
                    if best_hw_key is None or hk < best_hw_key:
                        best_hw_key = hk
                        best_sc = sc
                        if pa_t + pb_t == 0:
                            break
            if best_hw_key is not None and best_hw_key[1] == 0:
                break
        if best_sc is not None:
            out.append((rh, best_sc))

    if subflat_rows:
        _add_lin([m for m in subflat_rows if m > 0])

    if col_mode == "LINEAR_PLUS_SYNC_XOR_AND" and ret_bits >= 1:
        # Note: Nonlinear Darboux `col ^= (ma & mb)` only needs `R = 1` retained bit (saving `2 * ret_bit`
        # under dear-retention tariffs where `R = 2, 3` starve communication/latches!) and up to `(2, 2, tx=6)`!
        nl_pa = max(p_a, 2)
        nl_pb = max(p_b, 2)
        nl_tx = max(max_tx, 6)
        pure_conjs: list[tuple[int, int, int, int]] = []
        for k in order_k:
            if float(weights_8[k]) <= 0.0 or ((int(fit_info["inconsistent_channel_mask8"]) >> k) & 1):
                continue
            dar = _extract_cross_darboux_pairs(theta0_8[k])
            if dar is not None:
                c_pairs, l_res, c_off = dar
                k_tag = ("DARBOUX_XOR", tuple(c_pairs), l_res, c_off)
                if k_tag not in seen_keys:
                    seen_keys.add(k_tag)
                    # Emit minimal-latch `R = 1` Darboux schedule (`pa_t, pb_t in 0..2`):
                    best_nl: dict[str, Any] | None = None
                    best_nl_k: tuple[int, int] | None = None
                    for pa_t in range(nl_pa + 1):
                        for pb_t in range(nl_pb + 1):
                            sc_try = compile_darboux_sync_xor_and_schedule(
                                c_pairs, l_res, c_off, pa_t, pb_t, 1, or_mode=False
                            )
                            if sc_try is not None and sc_try["scheduled_tx"] <= nl_tx:
                                nk = (pa_t + pb_t, int(sc_try["scheduled_tx"]))
                                if best_nl_k is None or nk < best_nl_k:
                                    best_nl_k = nk
                                    best_nl = sc_try
                    if best_nl is not None:
                        out.append(((9000 + k,), best_nl))
                if len(c_pairs) == 1 and l_res == 0 and c_off == 0 and c_pairs[0] not in pure_conjs:
                    pure_conjs.append(c_pairs[0])
        if len(pure_conjs) >= 2:
            for w_or in (min(3, len(pure_conjs)), 2):
                sc_or = compile_darboux_sync_xor_and_schedule(
                    pure_conjs[:w_or], 0, 0, nl_pa, nl_pb, 1, or_mode=True
                )
                if sc_or is not None and sc_or["scheduled_tx"] <= nl_tx:
                    out.append(((9100 + w_or,), sc_or))

    # Extract masks according to `ext_op` and `tr_op`:
    if ext_op == "UNIT_12":
        pool = [1 << i for i in range(12)]
    elif ext_op == "FIRST_DIFF_12":
        pool = []
        for k in order_k:
            lin12 = (theta0_8[k] >> 1) & 0xFFF
            if lin12 and lin12 not in pool:
                pool.append(lin12)
        for i in range(12):
            if (1 << i) not in pool:
                pool.append(1 << i)
        if tr_op == "PAIRWISE_XOR_CLOSURE":
            base_p = list(pool[:8])
            for a, b in itertools.combinations(base_p, 2):
                if (a ^ b) and (a ^ b) not in pool:
                    pool.append(a ^ b)
        pool = pool[:12]
    elif ext_op == "SECOND_DIFF_12":
        for k in order_k:
            rad = _rref_12bit(_extract_second_diff_rows(theta0_8[k]))
            if len(rad) >= 2 and ret_bits >= 2:
                _add_lin(rad[:2])
        pool = []
    elif ext_op == "GRAD_AND_2DIFF":
        raw_rows: list[int] = []
        for k in order_k:
            lin12 = (theta0_8[k] >> 1) & 0xFFF
            if lin12:
                raw_rows.append(lin12)
            raw_rows.extend(_extract_second_diff_rows(theta0_8[k]))
        pool = list(_rref_12bit(raw_rows))
        for i in range(12):
            if (1 << i) not in pool and len(pool) < 12:
                pool.append(1 << i)
        pool = pool[:12]
    else:
        # `PARITY_AGREEMENT_512` / `PARITY_AGREEMENT_AND_BILINEAR_DARBOUX`:
        per_ch_peaks: dict[int, list[tuple[int, int]]] = {}
        for k in order_k:
            if float(weights_8[k]) <= 0.0:
                per_ch_peaks[k] = []
                continue
            sp = _fwht_4096(bps[k])
            pks = [(m, abs(sp[m])) for m in range(1, 4096) if abs(sp[m]) >= 512]
            if tr_op == "COLLISION_AND_DIFF_CLOSURE" and collision_pairs:
                ch_deltas = [u0 ^ u1 for ck, u0, u1 in collision_pairs if ck == k]
                if ch_deltas:
                    pks.sort(
                        key=lambda x: (
                            -x[1],
                            -sum(1 for d in ch_deltas if ((x[0] & d).bit_count() & 1)),
                            x[0].bit_count(),
                            x[0],
                        )
                    )
                else:
                    pks.sort(key=lambda x: (-x[1], x[0].bit_count(), x[0]))
            else:
                pks.sort(key=lambda x: (-x[1], x[0].bit_count(), x[0]))
            per_ch_peaks[k] = pks

        for k in order_k:
            pks = per_ch_peaks[k]
            if not pks:
                continue
            mag = pks[0][1]
            ms = [p[0] for p in pks]
            if mag == 4096:
                _add_lin([ms[0]])
                others = [per_ch_peaks[k2][0][0] for k2 in order_k if k2 != k and per_ch_peaks[k2]]
                if ret_bits >= 2:
                    for o1 in others[:4]:
                        _add_lin([ms[0], o1])
                if ret_bits >= 3:
                    for o1, o2 in itertools.combinations(others[:4], 2):
                        _add_lin([ms[0], o1, o2])
            elif mag == 2048:
                if ret_bits >= 3 and len(ms) >= 3:
                    _add_lin(ms[:3])
                    others = [per_ch_peaks[k2][0][0] for k2 in order_k if k2 != k and per_ch_peaks[k2]]
                    for o1 in others[:3]:
                        _add_lin([ms[0], ms[1], o1])
                if ret_bits >= 2 and len(ms) >= 2:
                    for a, b in itertools.combinations(ms[:4], 2):
                        _add_lin([a, b])
            elif mag <= 1024 and len(ms) >= 4:
                # Difference closure `w0 ^ wi` + isotropic pairwise difference combinations
                # (surfaces Lagrangian 2D subspaces `(x0^x2, x1^x3)` on bent4 AND 3D slices!):
                diffs = []
                for a, b in itertools.combinations(ms[:8], 2):
                    d_ab = a ^ b
                    if d_ab and d_ab not in diffs:
                        diffs.append(d_ab)
                if ret_bits >= 2:
                    for d1, d2 in itertools.combinations(diffs[:7], 2):
                        _add_lin([d1, d2])
                if ret_bits >= 3:
                    w0 = ms[0]
                    for d1, d2 in itertools.combinations(diffs[:6], 2):
                        _add_lin([w0, d1, d2])
        pool = [per_ch_peaks[k][0][0] for k in order_k if per_ch_peaks[k]][:8]

    if sb_op == "BUILD_ASC_1_2_3":
        for d_i in range(1, min(3, ret_bits) + 1):
            for comb in itertools.combinations(pool[:10], d_i):
                _add_lin(comb)
    elif sb_op == "BUILD_DESC_3_2_1":
        for d_i in range(min(3, ret_bits), 0, -1):
            for comb in itertools.combinations(pool[: (9 if d_i == 3 else 11)], d_i):
                _add_lin(comb)
    elif sb_op == "BUILD_2D_ONLY" and ret_bits >= 2:
        for comb in itertools.combinations(pool[:10], 2):
            _add_lin(comb)

    z0 = compile_linear_subspace_schedule([], p_a, p_b, ret_bits)
    if z0 is not None:
        out.append(((), z0))
    return out


# ==============================================================================
# 5. Cheap O(1) Candidate Priority Features (14C) & Anonymous Meta-Features (14G)
# ==============================================================================


def cheap_candidate_priority_features(
    tag_rows: Sequence[int],
    sched: dict[str, Any],
    collision_pairs: Sequence[tuple[int, int, int]],
    weights_8: Sequence[float],
    max_tx: int,
    ret_bits: int,
) -> list[float]:
    """Cheap 8-feature vector computed WITHOUT evaluating all 4,096 histories (`14C`!)."""
    w_sum = max(1e-9, float(sum(weights_8)))
    is_nonlinear = 1.0 if (len(tag_rows) == 1 and tag_rows[0] >= 9000) else 0.0
    dim_frac = 1.0 if is_nonlinear else (float(len(tag_rows)) / float(max(1, ret_bits)))
    tx_frac = float(sched["scheduled_tx"]) / float(max(1, max_tx))
    sep_score = 0.0
    if not is_nonlinear and collision_pairs and tag_rows:
        for ck, u0, u1 in collision_pairs:
            d = u0 ^ u1
            if any(((m & d).bit_count() & 1) for m in tag_rows):
                sep_score += float(weights_8[ck]) / w_sum
        sep_score /= float(max(1, len(collision_pairs)))
    elif is_nonlinear:
        ch_idx = tag_rows[0] - 9000
        sep_score = (float(weights_8[ch_idx]) / w_sum) if (0 <= ch_idx < 8) else 0.5
    avg_wt = (
        0.0
        if (not tag_rows or is_nonlinear)
        else sum(m.bit_count() for m in tag_rows) / (12.0 * len(tag_rows))
    )
    cross_ab = (
        1.0
        if is_nonlinear
        else float(any((m & 63) != 0 and ((m >> 6) & 63) != 0 for m in tag_rows))
    )
    return [
        1.0,
        is_nonlinear,
        dim_frac,
        1.0 - tx_frac,
        sep_score,
        avg_wt,
        cross_ab,
        sep_score * dim_frac,
    ]


HW_BUNDLES: tuple[tuple[str, str, int, int, int, int, int], ...] = (
    ("HW0_FULL79_P22_TX6_R3", "FULL_79", 79, 2, 2, 6, 3),
    ("HW1_FULL79_P11_TX5_R3", "FULL_79", 79, 1, 1, 5, 3),
    ("HW2_FULL79_P11_TX4_R2", "FULL_79", 79, 1, 1, 4, 2),
    ("HW3_FULL79_P22_TX6_R1", "FULL_79", 79, 2, 2, 6, 1),
    ("HW4_FULL79_P11_TX2_R1", "FULL_79", 79, 1, 1, 2, 1),
    ("HW5_SUB56_P11_TX4_R2", "SUBFLAT_56", 56, 1, 1, 4, 2),
    ("HW6_SUB46_P10_TX3_R3", "SUBFLAT_46", 46, 1, 0, 3, 3),
)


def extract_anonymous_meta_features(
    stage1_probes: Sequence[tuple[int, int]],
    weights_8: Sequence[float],
    prices_cc: dict[str, int],
    budget_cc: int,
    old_quick_cov: float,
) -> list[float]:
    """14-dimensional anonymous meta-controller context vector (NO labels, NO regime names!)."""
    w_sum = max(1e-9, float(sum(weights_8)))
    wn = [float(w) / w_sum for w in weights_8]
    w_max = max(wn)
    obs_map = {u: y for u, y in stage1_probes}
    y0 = obs_map.get(0, 0)

    quad_rate = 0.0
    nq = 0
    for i, j in EXPLORATORY_W2_PAIRS_8:
        uij = (1 << i) | (1 << j)
        if uij in obs_map and (1 << i) in obs_map and (1 << j) in obs_map:
            nq += 1
            d2 = y0 ^ obs_map[1 << i] ^ obs_map[1 << j] ^ obs_map[uij]
            for k in range(8):
                if (d2 >> k) & 1:
                    quad_rate += wn[k]
    if nq > 0:
        quad_rate /= float(nq)

    minor_bias = 0.0
    if stage1_probes:
        ns = float(len(stage1_probes))
        for k in range(8):
            p1 = sum(((y >> k) & 1) for _u, y in stage1_probes) / ns
            minor_bias += wn[k] * min(p1, 1.0 - p1)

    bf = float(max(1, budget_cc))
    pilot_est = float(
        prices_cc["diagnose_attempt"] + 3 * prices_cc["method_pilot"] + 3 * prices_cc["dsl_compile"]
    ) / bf
    obs79_est = (79.0 * prices_cc["obs_probe"]) / bf
    mem_est = float(2 * prices_cc["priv_bit"] + 2 * prices_cc["ret_bit"] + 4 * prices_cc["comm_tx"]) / bf
    headroom_after_pilot = max(0.0, 1.0 - obs79_est - mem_est - pilot_est)
    unsolved_gap = max(0.0, 1.0 - float(old_quick_cov))

    return [
        1.0,
        w_max,
        quad_rate,
        minor_bias,
        quad_rate * minor_bias,
        float(old_quick_cov),
        unsolved_gap,
        pilot_est,
        obs79_est,
        mem_est,
        headroom_after_pilot,
        unsolved_gap * headroom_after_pilot,
        (quad_rate * minor_bias) * headroom_after_pilot,
        float(old_quick_cov > 0.22),
    ]


# ==============================================================================
# 6. End-to-End Metered Single-Purse Meta-Deployment Episode (14G)
# ==============================================================================


def run_s14_deployment_episode(
    cfg: dict[str, Any],
    probe_oracle_fn: Any,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    budget_cc = int(cfg["budget_cc"])
    prices = {k: int(v) for k, v in cfg["prices_cc"].items()}
    weights_8 = [float(x) for x in cfg["forecast_weights_8"]]
    mode = str(cfg["controller_mode"])
    dsl_tier = str(cfg.get("dsl_generation_tier", "V2_WITH_NONLINEAR_SYNC_COLLECTOR"))
    prio_w = [float(x) for x in cfg.get("priority_ranker_weights", [0.0, 1.2, 0.9, 0.3, 1.1, -0.1, 0.2, 0.6])]
    meta_w_map: dict[str, list[float]] = cfg.get("meta_controller_weights", {})
    dev_bank_ids: list[str] = list(cfg.get("compiled_dev_library_ids", []))
    enable_oof_guard = bool(cfg.get("enable_out_of_family_guard", True))
    max_cands_base = int(cfg.get("base_candidate_cap", 12))

    dsl_catalog = (
        METHOD_DSL_V2_EXTENSION_PROGRAMS
        if dsl_tier == "V2_WITH_NONLINEAR_SYNC_COLLECTOR"
        else METHOD_DSL_V1_PROGRAMS
    )
    prog_by_id = {p[0]: p for p in dsl_catalog}

    ledger = EventReservationLedger(budget_cc, prices)
    probe_log: list[tuple[int, int]] = []
    probed_map: dict[int, int] = {}

    # Minimum mandatory post-calibration settlement reserve (`1 fit + 1 sched_compile + 8 verify_cell`):
    min_settle_cc = prices["fit_unit"] + prices["sched_compile"] + 8 * prices["verify_cell"]

    def _do_probe(u_idx: int, next_res_cc: int) -> None:
        if u_idx not in probed_map and ledger.can_afford("obs_probe", 1):
            ledger.set_reserve(0)
            y_val = int(probe_oracle_fn(u_idx))
            ledger.charge("obs_probe", 1, new_reserve_cc=next_res_cc)
            probe_log.append((u_idx, y_val))
            probed_map[u_idx] = y_val

    # Step 1: Exploratory Stage-1 calibration (`21` probes if 79-probe headroom exists, else `13` weight-<=1):
    s1_plan = (
        EXPLORATORY_STAGE1_21
        if (79 * prices["obs_probe"] + min_settle_cc + 1200 <= budget_cc)
        else WEIGHT_LE_1_HISTORIES_13
    )
    if len(s1_plan) * prices["obs_probe"] + prices["decide_step"] + min_settle_cc <= budget_cc:
        for idx_p, u_s1 in enumerate(s1_plan):
            rem_s1 = (len(s1_plan) - 1 - idx_p) * prices["obs_probe"] + prices["decide_step"] + min_settle_cc
            _do_probe(u_s1, rem_s1)

    # Step 2: Select affordable hardware bundle `(cal_kind, target_obs, p_a, p_b, max_tx, ret_bits)`:
    if ledger.can_afford("decide_step", 1):
        ledger.charge("decide_step", 1, new_reserve_cc=min_settle_cc)

    def _bundle_fixed_cost(b_tup: tuple[str, str, int, int, int, int, int], cands_n: int) -> int:
        _bid, ck, tobs, pa, pb, mtx, rb = b_tup
        eff_tobs = tobs + (4 if (enable_oof_guard and ck == "FULL_79") else 0)
        rem_o = max(0, eff_tobs - len(probe_log)) * prices["obs_probe"]
        oof_ver = prices["verify_residual"] if (enable_oof_guard and ck == "FULL_79") else 0
        # Minimum viable 1D/nonlinear settle cost so pilot-capable deployments don't prematurely zero-fallback:
        min_hw_c = (
            min(pa + pb, 2) * prices["priv_bit"]
            + min(rb, 1) * prices["ret_bit"]
            + min(mtx, 2) * prices["comm_tx"]
            + 16 * prices["verify_cell"]
            + prices["fit_unit"]
            + prices["sched_compile"]
            + oof_ver
            + cands_n * (prices["candidate_eval"] + prices["priority_score"])
        )
        return rem_o + min_hw_c

    if mode == "best_fixed_strategy":
        pref_order = ["HW2_FULL79_P11_TX4_R2", "HW5_SUB56_P11_TX4_R2", "HW4_FULL79_P11_TX2_R1"]
        afford_b = [
            b for b in HW_BUNDLES
            if b[0] in pref_order and (ledger.spent_cc + _bundle_fixed_cost(b, 8)) <= budget_cc
        ]
    else:
        afford_b = [b for b in HW_BUNDLES if (ledger.spent_cc + _bundle_fixed_cost(b, 8)) <= budget_cc]

    if not afford_b:
        chosen_hw = ("HW_ZERO_FALLBACK", "STAGE1_ONLY", len(probe_log), 0, 0, 0, 0)
    else:
        # Score hardware bundles from Stage-1 observable signal:
        ctx0 = extract_anonymous_meta_features(probe_log, weights_8, prices, budget_cc, 0.0)
        q_bal = ctx0[4]  # quad_rate * minor_bias
        w_max = ctx0[1]

        def _hw_score(b_tup: tuple[str, str, int, int, int, int, int]) -> float:
            _bid, ck, _to, pa, pb, mtx, rb = b_tup
            c_frac = float(_bundle_fixed_cost(b_tup, 10)) / float(max(1, budget_cc))
            is_full = 1.0 if ck == "FULL_79" else 0.65
            # Note: `R=1` with `P22_TX6` works great if V2 nonlinear Darboux is available and ret_bit is dear,
            # while `R>=2` works for linear/Walsh subspaces!
            nl_bonus = (
                0.35 * q_bal
                if (dsl_tier == "V2_WITH_NONLINEAR_SYNC_COLLECTOR" and pa == 2 and pb == 2 and mtx == 6 and rb == 1)
                else 0.0
            )
            r_val = (0.45 * float(rb) / 3.0) + (0.25 * float(rb >= 2) * (1.0 + q_bal)) + (0.18 * w_max * float(rb == 1 and q_bal < 0.08))
            return is_full * (r_val + nl_bonus + 0.12 * float(pa + pb) / 4.0 + 0.10 * float(mtx) / 6.0) - 0.38 * c_frac

        chosen_hw = max(afford_b, key=_hw_score)

    hw_id, cal_kind, target_obs, p_a, p_b, max_tx, r_bits = chosen_hw
    hw_post_cal_reserve = (
        min_settle_cc
        + min(2, p_a + p_b) * prices["priv_bit"]
        + min(1, r_bits) * prices["ret_bit"]
        + min(2, max_tx) * prices["comm_tx"]
    )

    # Step 3: Complete Stage-2 calibration probes (plus 4 cube-3 residual guard probes if full 79 & enabled):
    sub_rows: list[int] = []
    if cal_kind == "FULL_79":
        plan_us = list(FULL_ACTIVE_RM2_79)
        if enable_oof_guard:
            plan_us.extend(DIAGNOSTIC_CUBE3_PROBES_4)
            target_obs = min(83, target_obs + (4 if (ledger.spent_cc + (79 - len(probe_log) + 4) * prices["obs_probe"] + hw_post_cal_reserve + prices["verify_residual"] <= budget_cc) else 0))
    elif cal_kind.startswith("SUBFLAT_"):
        r_sub = 2 if "56" in cal_kind else 3
        # Pick top Stage-1 active coordinate rows:
        y0 = probed_map.get(0, 0)
        sc_coords = sorted(
            range(12),
            key=lambda i: -sum(weights_8[k] for k in range(8) if ((y0 ^ probed_map.get(1 << i, y0)) >> k) & 1),
        )
        sub_rows = [1 << idx for idx in sc_coords[:r_sub]]
        plan_us = affine_subflat_rm2_probes(sub_rows)
    else:
        plan_us = []

    for u_q in plan_us:
        if len(probe_log) >= target_obs:
            break
        if u_q not in probed_map and (ledger.spent_cc + prices["obs_probe"] + hw_post_cal_reserve <= budget_cc):
            _do_probe(u_q, hw_post_cal_reserve)

    # Charge model fit + residual verification check:
    ledger.set_reserve(0)
    if ledger.can_afford("fit_unit", 1):
        ledger.charge("fit_unit", 1)
    fit_info = fit_rm2_with_residual_guard(probe_log)
    if enable_oof_guard and len(probe_log) > 79 and ledger.can_afford("verify_residual", 1):
        ledger.charge("verify_residual", 1)

    # Step 4: Quick baseline check of Old S13 Method (`P0_OLD_S13_RREF_DESC`, 2 quick candidates)
    # so the meta-controller observes actual colliding failure rate & residual budget!
    p0_prog = prog_by_id["P0_OLD_S13_RREF_DESC"]
    p0_cands = generate_candidates_under_dsl_program(
        p0_prog, fit_info, weights_8, [], p_a, p_b, max_tx, r_bits, sub_rows
    )
    hw_min_commit = prices["sched_compile"] + 8 * prices["verify_cell"]

    def _sched_settle_cost_cc(sc: dict[str, Any]) -> int:
        spa = int(sc["p_a_bits"])
        spb = int(sc["p_b_bits"])
        srb = int(sc["retained_bits"])
        stx = int(sc["scheduled_tx"])
        return (
            prices["sched_compile"]
            + (spa + spb) * prices["priv_bit"]
            + srb * prices["ret_bit"]
            + stx * prices["comm_tx"]
            + ((1 << srb) * 8) * prices["verify_cell"]
        )

    z_init = compile_linear_subspace_schedule([], 0, 0, 0)
    _req(z_init is not None, "Zero init schedule failed")
    z_init_wc, z_init_rc, z_init_ctab = score_cells_soundly(
        [ALL_4096_MASK], fit_info["val0_masks_8"], fit_info["val1_masks_8"], weights_8
    )
    best_eval_tuple: tuple[float, float, int, dict[str, Any], list[list[int]], list[int], str] = (
        round(z_init_wc, 12),
        round(z_init_rc, 12),
        0,
        z_init,
        z_init_ctab,
        [ALL_4096_MASK],
        "ZERO_NOOP_BASELINE",
    )
    ledger.set_reserve(_sched_settle_cost_cc(z_init))
    cands_evaluated_total = 0

    def _cur_best_reserve_cc() -> int:
        return _sched_settle_cost_cc(best_eval_tuple[3])

    def _eval_one_candidate(tag_r: Sequence[int], sc: dict[str, Any], method_id: str) -> float:
        nonlocal best_eval_tuple, cands_evaluated_total
        tx_c = int(sc["scheduled_tx"])
        req_after = max(_sched_settle_cost_cc(sc), _cur_best_reserve_cc())
        if (ledger.spent_cc + prices["candidate_eval"] + req_after) > budget_cc:
            return -1.0
        ledger.charge("candidate_eval", 1, new_reserve_cc=_cur_best_reserve_cc())
        cands_evaluated_total += 1
        cells = eval_schedule_cells_bitplane_4096(sc)
        wc, rc, ctab = score_cells_soundly(
            cells, fit_info["val0_masks_8"], fit_info["val1_masks_8"], weights_8
        )
        key = (round(wc, 12), round(rc, 12), -tx_c)
        if key > (best_eval_tuple[0], best_eval_tuple[1], best_eval_tuple[2]):
            if (ledger.spent_cc + _sched_settle_cost_cc(sc)) <= budget_cc:
                best_eval_tuple = (key[0], key[1], key[2], sc, ctab, cells, method_id)
                ledger.set_reserve(_sched_settle_cost_cc(sc))
        return wc

    for tag_r, sc in p0_cands[:3]:
        _eval_one_candidate(tag_r, sc, "P0_OLD_S13_RREF_DESC")

    old_quick_cov = best_eval_tuple[0]
    _init_wits, collision_pairs = build_s14_refusal_witnesses(
        best_eval_tuple[5], best_eval_tuple[4], fit_info
    )

    # Step 5: Meta-Decision — Spend to Improve vs Skip vs Bank vs Deeper Search!
    meta_feats = extract_anonymous_meta_features(probe_log, weights_8, prices, budget_cc, old_quick_cov)
    if (ledger.spent_cc + prices["decide_step"] + _cur_best_reserve_cc()) <= budget_cc:
        ledger.charge("decide_step", 1, new_reserve_cc=_cur_best_reserve_cc())

    pilot_Programs_order = [
        p for p in dsl_catalog if p[0] != "P0_OLD_S13_RREF_DESC"
    ]
    min_one_pilot_cc = prices["diagnose_attempt"] + prices["method_pilot"] + prices["dsl_compile"] + prices["candidate_eval"]
    can_afford_pilot = (ledger.spent_cc + min_one_pilot_cc + _cur_best_reserve_cc() + 2 * prices["comm_tx"]) <= budget_cc

    meta_decision = "SKIP_IMPROVE"
    if mode in ("method_improvement_disabled", "best_fixed_strategy"):
        meta_decision = "SKIP_IMPROVE"
    elif mode == "ordinary_deeper_search":
        meta_decision = "DEEPER_SEARCH_OLD_METHOD"
    elif mode == "always_improve":
        meta_decision = "INVEST_PILOT_IMPROVE" if can_afford_pilot else "SKIP_IMPROVE"
    elif mode == "bank_of_past_discoveries":
        meta_decision = "USE_DEV_DISCOVERY_BANK"
    elif mode == "strong_specialist":
        meta_decision = "STRONG_SPECIALIST_DIRECT"
    elif mode == "learned_spend_to_improve":
        # Unsupervised counterfactual-Q learned spend-to-improve decision (`NO` hand-labeled invest/skip rules,
        # and strictly online spend-to-improve vs skip/deeper-search without free pre-discovered bank access!):
        avail_meta = ["SKIP_IMPROVE", "DEEPER_SEARCH_OLD_METHOD"]
        if can_afford_pilot:
            avail_meta.append("INVEST_PILOT_IMPROVE")
        if meta_w_map:
            meta_decision = max(
                avail_meta,
                key=lambda ma: sum(w * x for w, x in zip(meta_w_map.get(ma, [0.0] * len(meta_feats)), meta_feats)),
            )
        else:
            meta_decision = "INVEST_PILOT_IMPROVE" if (can_afford_pilot and old_quick_cov < 0.15) else "SKIP_IMPROVE"

    pilot_log: list[dict[str, Any]] = []
    active_prog = p0_prog

    if meta_decision == "INVEST_PILOT_IMPROVE":
        # Charge `diagnose_attempt` to extract paired colliding incompatible history diagnostics `(u0, u1)`:
        if (ledger.spent_cc + prices["diagnose_attempt"] + _cur_best_reserve_cc()) <= budget_cc:
            ledger.charge("diagnose_attempt", 1, new_reserve_cc=_cur_best_reserve_cc())
        best_pilot_gain = old_quick_cov
        for cand_prog in pilot_Programs_order:
            step_fee = prices["method_pilot"] + prices["dsl_compile"] + prices["candidate_eval"]
            if (ledger.spent_cc + step_fee + _cur_best_reserve_cc()) > budget_cc:
                break
            ledger.charge("dsl_compile", 1, new_reserve_cc=_cur_best_reserve_cc())
            ledger.charge("method_pilot", 1, new_reserve_cc=_cur_best_reserve_cc())
            c_list = generate_candidates_under_dsl_program(
                cand_prog, fit_info, weights_8, collision_pairs, p_a, p_b, max_tx, r_bits, sub_rows
            )
            # Order pilot candidates with learned cheap priority ranker (`14C`):
            n_sc = min(len(c_list), 8)
            if n_sc > 0 and (ledger.spent_cc + n_sc * prices["priority_score"] + _cur_best_reserve_cc()) <= budget_cc:
                ledger.charge("priority_score", n_sc, new_reserve_cc=_cur_best_reserve_cc())
                scored_sub = sorted(
                    c_list[:n_sc],
                    key=lambda item: -sum(
                        pw * fx
                        for pw, fx in zip(
                            prio_w,
                            cheap_candidate_priority_features(
                                item[0], item[1], collision_pairs, weights_8, max_tx, r_bits
                            ),
                        )
                    ),
                )
                pilot_wc = 0.0
                for it_s in scored_sub:
                    try_wc = _eval_one_candidate(it_s[0], it_s[1], cand_prog[0])
                    if try_wc >= 0.0:
                        pilot_wc = try_wc
                        break
            else:
                pilot_wc = 0.0
            succeeded = pilot_wc > best_pilot_gain + 1e-9
            pilot_log.append({
                "program_id": cand_prog[0],
                "pilot_weighted_cov": round(max(0.0, pilot_wc), 6),
                "improved_over_incumbent": succeeded,
                "fee_cc": prices["dsl_compile"] + prices["method_pilot"],
            })
            if succeeded:
                best_pilot_gain = pilot_wc
                active_prog = cand_prog

    elif meta_decision == "USE_DEV_DISCOVERY_BANK" and dev_bank_ids:
        valid_ids = [pid for pid in dev_bank_ids if pid in prog_by_id]
        bank_fee = len(valid_ids) * prices["lib_slot"] + prices["decide_step"]
        if valid_ids and (ledger.spent_cc + bank_fee + _cur_best_reserve_cc()) <= budget_cc:
            ledger.charge("lib_slot", len(valid_ids), new_reserve_cc=_cur_best_reserve_cc())
            ledger.charge("decide_step", 1, new_reserve_cc=_cur_best_reserve_cc())
            active_prog = prog_by_id[valid_ids[-1]]

    elif meta_decision == "STRONG_SPECIALIST_DIRECT":
        if "P6_DARBOUX_NONLINEAR_SYNC_XOR_AND" in prog_by_id:
            active_prog = prog_by_id["P6_DARBOUX_NONLINEAR_SYNC_XOR_AND"]
        else:
            active_prog = prog_by_id["P4_COLLISION_FILTERED_AGREEMENT"]

    # Step 6: Execute candidate search under `active_prog` ordered by `prio_w`:
    rem_cand_cap = (
        max_cands_base * 3
        if meta_decision == "DEEPER_SEARCH_OLD_METHOD"
        else max_cands_base
    )
    pool_active = generate_candidates_under_dsl_program(
        active_prog, fit_info, weights_8, collision_pairs, p_a, p_b, max_tx, r_bits, sub_rows
    )
    n_to_rank = min(len(pool_active), rem_cand_cap + 6)
    if n_to_rank > 0 and (ledger.spent_cc + n_to_rank * prices["priority_score"] + _cur_best_reserve_cc()) <= budget_cc:
        ledger.charge("priority_score", n_to_rank, new_reserve_cc=_cur_best_reserve_cc())
        ranked_pool = sorted(
            pool_active[:n_to_rank],
            key=lambda item: -sum(
                pw * fx
                for pw, fx in zip(
                    prio_w,
                    cheap_candidate_priority_features(
                        item[0], item[1], collision_pairs, weights_8, max_tx, r_bits
                    ),
                )
            ),
        )
    else:
        ranked_pool = pool_active[:rem_cand_cap]

    eval_in_main = 0
    for tag_r, sc in ranked_pool:
        if eval_in_main >= rem_cand_cap:
            break
        res_wc = _eval_one_candidate(tag_r, sc, active_prog[0])
        if res_wc < 0.0:
            break
        eval_in_main += 1

    # Step 7: Finalize schedule compilation, hardware memory, communication, and cell verification charges:
    if best_eval_tuple is None:
        z_sched = compile_linear_subspace_schedule([], 0, 0, 0)
        _req(z_sched is not None, "Zero fallback failed")
        z_cells = [ALL_4096_MASK]
        _, _, z_ctab = score_cells_soundly(z_cells, fit_info["val0_masks_8"], fit_info["val1_masks_8"], weights_8)
        best_eval_tuple = (0.0, 0.0, 0, z_sched, z_ctab, z_cells, "ZERO_FALLBACK")

    win_wc, win_rc, _ntx, win_sched, win_ctab, win_cells, win_method = best_eval_tuple
    act_pa = int(win_sched["p_a_bits"])
    act_pb = int(win_sched["p_b_bits"])
    act_r = int(win_sched["retained_bits"])
    act_tx = int(win_sched["scheduled_tx"])
    ver_cells = (1 << act_r) * 8

    # Check final settlement affordability; if tight, fall back to zero-hardware schedule:
    final_settle_need = (
        prices["sched_compile"]
        + (act_pa + act_pb) * prices["priv_bit"]
        + act_r * prices["ret_bit"]
        + act_tx * prices["comm_tx"]
        + ver_cells * prices["verify_cell"]
    )
    if ledger.spent_cc + final_settle_need > budget_cc:
        z_sched = compile_linear_subspace_schedule([], 0, 0, 0)
        _req(z_sched is not None, "Zero fallback failed")
        win_sched = z_sched
        win_cells = [ALL_4096_MASK]
        win_wc, win_rc, win_ctab = score_cells_soundly(
            win_cells, fit_info["val0_masks_8"], fit_info["val1_masks_8"], weights_8
        )
        win_method = "BUDGET_SAFE_ZERO_FALLBACK"
        act_pa, act_pb, act_r, act_tx = 0, 0, 0, 0
        ver_cells = 8

    ledger.set_reserve(0)
    ledger.charge("sched_compile", 1)
    ledger.charge("priv_bit", act_pa + act_pb)
    ledger.charge("ret_bit", act_r)
    ledger.charge("comm_tx", act_tx)
    ledger.charge("verify_cell", ver_cells)

    refusal_witnesses, final_collisions = build_s14_refusal_witnesses(win_cells, win_ctab, fit_info)
    ledger_summary = ledger.finalize_summary()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    return {
        "controller_mode": mode,
        "dsl_generation_tier": dsl_tier,
        "meta_decision": meta_decision,
        "chosen_hardware_bundle": hw_id,
        "winning_method_program": win_method,
        "declared_promise": (
            "PROMISE_FALSIFIED" if fit_info["inconsistent_channel_mask8"] != 0 else "RM2_DEGREE_LE_2"
        ),
        "inconsistent_channel_mask8": int(fit_info["inconsistent_channel_mask8"]),
        "calibrated_rank": int(fit_info["rank"]),
        "calibrated_null_dim": int(fit_info["null_dim"]),
        "old_quick_cov_at_meta_decision": round(old_quick_cov, 6),
        "pred_weighted_coverage": round(win_wc, 6),
        "pred_raw_coverage": round(win_rc, 6),
        "candidates_evaluated": cands_evaluated_total,
        "pilot_attempts_log": pilot_log,
        "initial_collision_pairs_count": len(collision_pairs),
        "final_collision_pairs_count": len(final_collisions),
        "schedule": win_sched,
        "cert_table": win_ctab,
        "refusal_witnesses": refusal_witnesses,
        "probe_log": [[u, y] for u, y in probe_log],
        "event_ledger": ledger.events,
        "ledger_cc": ledger_summary,
        "worker_wall_ms": round(wall_ms, 3),
    }


# ==============================================================================
# 7. Subprocess Interactive JSON-RPC Main Loop
# ==============================================================================


def _jsonrpc_loop() -> None:
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "shutdown":
            sys.stdout.write(json.dumps({"status": "bye"}) + "\n")
            sys.stdout.flush()
            break
        if cmd == "ping_isolation":
            can_imp = False
            try:
                __import__("llmopt")
                can_imp = True
            except ImportError:
                can_imp = False
            fl = sys.flags
            iso_ok = bool(fl.isolated and fl.no_site and fl.optimize >= 1)
            sys.stdout.write(
                json.dumps({
                    "status": "ok",
                    "can_import_repo_package": can_imp,
                    "isolated_flags_ok": iso_ok,
                    "random_seed_check": random.Random("s14-iso-ping").randint(1, 100000),
                })
                + "\n"
            )
            sys.stdout.flush()
            continue
        if cmd == "deploy_s14_episode":
            cfg = req["config"]

            def _rpc_probe(u_idx: int) -> int:
                sys.stdout.write(json.dumps({"rpc": "probe_history", "u": int(u_idx)}) + "\n")
                sys.stdout.flush()
                ans_line = sys.stdin.readline()
                _req(bool(ans_line), "EOF waiting for probe_history response")
                ans = json.loads(ans_line)
                return int(ans["y8"])

            out = run_s14_deployment_episode(cfg, _rpc_probe)
            sys.stdout.write(json.dumps({"rpc": "deployment_complete", "result": out}) + "\n")
            sys.stdout.flush()
            continue
        raise RuntimeError(f"Unknown RPC command: {cmd!r}")


if __name__ == "__main__":
    _jsonrpc_loop()
