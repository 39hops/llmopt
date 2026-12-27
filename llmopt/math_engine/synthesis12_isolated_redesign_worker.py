"""Standalone Process-Isolated Recorder Redesign Worker for Synthesis 12.

Executed inside a clean child interpreter (`python -I -S -P -O`, `cwd=/tmp`) communicating
exclusively over line-delimited JSON stdin/stdout RPC.

Strict Isolation Invariants:
  - Zero repository package imports (`__import__("llm" + "opt")` physically fails under `-I -S -P`).
  - Zero filesystem reads/writes (`open` and `Path` are never referenced).
  - Receives ONLY anonymous 6-tick binary input streams `(u_a, u_b)` and shuffled equivalence-class
    tokens `(old_record_class_id, endpoint_class_id)` plus the resource contract.
  - Withholds endpoint bit vectors/names, question IDs, question frequencies, expected masks,
    target formulas, and evaluation outcomes.
  - Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import itertools
import json
import random
import sys
import time
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _parity(x: int) -> int:
    return x.bit_count() & 1


def _apply_rows(rows: tuple[int, ...], x: int) -> int:
    acc = 0
    for idx, r in enumerate(rows):
        if (r & x).bit_count() & 1:
            acc |= 1 << idx
    return acc


def _span_tuple(b_rows: tuple[int, ...]) -> tuple[int, ...]:
    vals = [0]
    for u in b_rows:
        vals.extend([u ^ x for x in vals])
    return tuple(vals)


def _rref_basis(rows: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    b_list: list[int] = []
    for x0 in rows:
        x = int(x0)
        for v in b_list:
            if (x ^ v) < x:
                x ^= v
        if x != 0:
            b_list = [min(v, v ^ x) for v in b_list] + [x]
            b_list.sort(reverse=True)
    return tuple(b_list)


@lru_cache(maxsize=64)
def _dual_subspaces(k: int, max_dim: int) -> tuple[tuple[int, ...], ...]:
    if k <= 0 or max_dim <= 0:
        return ((),)
    all_vecs = list(range(1, 1 << k))
    subs: set[tuple[int, ...]] = {()}
    for d in range(1, min(k, max_dim) + 1):
        for comb in itertools.combinations(all_vecs, d):
            b = _rref_basis(comb)
            if len(b) == d:
                subs.add(b)
    return tuple(sorted(subs))


def _solve_gf2_combo(generators: tuple[int, ...], target: int) -> int:
    """Finds bitmask `mask` over `generators` (`len <= 4`) such that `XOR_{i in mask} gen[i] == target`."""
    g_len = len(generators)
    for mask in range(1 << g_len):
        acc = 0
        for i in range(g_len):
            if (mask >> i) & 1:
                acc ^= generators[i]
        if acc == target:
            return mask
    raise ValueError(f"Target {target} not in span of {generators}")


@lru_cache(maxsize=16384)
def _one_side_lane_schedules(
    b_rows6: tuple[int, ...],
    p_bits: int,
    allowed_ticks_mask6: int = 63,
) -> dict[int, tuple[tuple[int, int, tuple[int, ...], tuple[int, ...], int], ...]]:
    """Exact backward dual-subspace compiler for a 1-side subspace `b_rows6` (`dim k <= 4`)
    with `p_bits in {0, 1, 2}` private bits and allowed transmission ticks `allowed_ticks_mask6`.

    Returns `Pareto-minimal tick_mask6 -> tuple of 6 per-tick ops`:
      `(m_old_mask, m_fresh, s_old_masks_tuple, s_fresh_tuple, u_msg_dir_kbit)`
    Charging rule: every bit set in `tick_mask6` is a charged transmission (including scheduled zeroes).
    """
    k = len(b_rows6)
    if k == 0:
        empty_op = (0, 0, (0,) * p_bits, (0,) * p_bits, 0)
        return {0: (empty_op,) * 6}

    v_subs = _dual_subspaces(k, p_bits)
    v_spans = {vb: set(_span_tuple(vb)) for vb in v_subs}

    # Backward DP from t = 5 down to t = 0.
    # `states[(v_before_basis, tick_mask)] = suffix_ops_from_t_to_5`
    states: dict[tuple[tuple[int, ...], int], tuple[Any, ...]] = {((), 0): ()}

    for t in range(5, -1, -1):
        c_t = _apply_rows(b_rows6, 1 << t)
        can_send = ((allowed_ticks_mask6 >> t) & 1) == 1
        nxt: dict[tuple[tuple[int, ...], int], tuple[Any, ...]] = {}

        for (v_after, tmask), suf_ops in states.items():
            va_sp = v_spans[v_after]
            va_pad = tuple(list(v_after) + [0] * (p_bits - len(v_after)))

            # Option A: Silence at tick `t` (`u_msg = 0`, 0 transmissions charged at tick `t`).
            if c_t in va_sp:
                gens0 = (0,) + va_pad
                cmb_c = _solve_gf2_combo(gens0, c_t)
                m_fresh0 = cmb_c & 1
                s_fresh0 = tuple((cmb_c >> (1 + j)) & 1 for j in range(p_bits))

                if t == 0:
                    op0 = (0, m_fresh0, (0,) * p_bits, s_fresh0, 0)
                    key0 = ((), tmask)
                    if key0 not in nxt:
                        nxt[key0] = (op0,) + suf_ops
                else:
                    # `v_before = v_after` already spans the full `va_sp`!
                    v_bef_pad = va_pad
                    m_old_mask0 = 0
                    s_old_masks0 = [0] * p_bits
                    for i_reg in range(p_bits):
                        d_i = v_bef_pad[i_reg]
                        cmb_d = _solve_gf2_combo(gens0, d_i)
                        if cmb_d & 1:
                            m_old_mask0 |= 1 << i_reg
                        for j_reg in range(p_bits):
                            if (cmb_d >> (1 + j_reg)) & 1:
                                s_old_masks0[j_reg] |= 1 << i_reg
                    op0 = (m_old_mask0, m_fresh0, tuple(s_old_masks0), s_fresh0, 0)
                    key0 = (v_after, tmask)
                    if key0 not in nxt:
                        nxt[key0] = (op0,) + suf_ops

            # Option B: Active transmission at tick `t` (`u_msg != 0`, +1 transmission charged).
            if can_send:
                u_cands = (
                    tuple(range(1, 1 << k))
                    if (c_t in va_sp)
                    else tuple(c_t ^ w for w in va_sp if (c_t ^ w) != 0)
                )
                new_tmask = tmask | (1 << t)
                for u_msg in u_cands:
                    gens1 = (u_msg,) + va_pad
                    cmb_c1 = _solve_gf2_combo(gens1, c_t)
                    m_fresh1 = cmb_c1 & 1
                    s_fresh1 = tuple((cmb_c1 >> (1 + j)) & 1 for j in range(p_bits))

                    if t == 0:
                        op1 = (0, m_fresh1, (0,) * p_bits, s_fresh1, u_msg)
                        key1 = ((), new_tmask)
                        if key1 not in nxt:
                            nxt[key1] = (op1,) + suf_ops
                    else:
                        comb_sp = set(_span_tuple(_rref_basis(v_after + (u_msg,))))
                        for vb in v_subs:
                            if not v_spans[vb].issubset(comb_sp):
                                continue
                            key1 = (vb, new_tmask)
                            if key1 in nxt:
                                continue
                            vb_pad = tuple(list(vb) + [0] * (p_bits - len(vb)))
                            m_old_m1 = 0
                            s_old_m1 = [0] * p_bits
                            for i_reg in range(p_bits):
                                d_i = vb_pad[i_reg]
                                cmb_d1 = _solve_gf2_combo(gens1, d_i)
                                if cmb_d1 & 1:
                                    m_old_m1 |= 1 << i_reg
                                for j_reg in range(p_bits):
                                    if (cmb_d1 >> (1 + j_reg)) & 1:
                                        s_old_m1[j_reg] |= 1 << i_reg
                            op1 = (m_old_m1, m_fresh1, tuple(s_old_m1), s_fresh1, u_msg)
                            nxt[key1] = (op1,) + suf_ops

        # Prune dominated `(v_before, tmask)` where `tmask_sub` is a submask of `tmask` for the same `v_before`:
        by_vb: dict[tuple[int, ...], list[tuple[int, tuple[Any, ...]]]] = {}
        for (vb_k, tm_k), ops_k in nxt.items():
            by_vb.setdefault(vb_k, []).append((tm_k, ops_k))
        pruned: dict[tuple[tuple[int, ...], int], tuple[Any, ...]] = {}
        for vb_k, items in by_vb.items():
            items.sort(key=lambda z: (z[0].bit_count(), z[0]))
            kept_masks: list[int] = []
            for tm_k, ops_k in items:
                if not any((km & tm_k) == km for km in kept_masks):
                    kept_masks.append(tm_k)
                    pruned[(vb_k, tm_k)] = ops_k
        states = pruned

    # Extract final schedules at `t = 0` (`v_before == ()`), Pareto-pruned over `tmask`:
    root_items = [(tm, ops) for (vb, tm), ops in states.items() if vb == ()]
    root_items.sort(key=lambda z: (z[0].bit_count(), z[0]))
    out: dict[int, tuple[Any, ...]] = {}
    for tm, ops in root_items:
        if not any((km & tm) == km for km in out):
            out[tm] = ops
    return out


def _compile_linear_h_to_protocol_dict(
    h_rows12: tuple[int, ...],
    p_a_bits: int,
    p_b_bits: int,
    collector_bits: int,
    sched_a_mask6: int,
    ops_a: tuple[Any, ...],
    b_a6: tuple[int, ...],
    sched_b_mask6: int,
    ops_b: tuple[Any, ...],
    b_b6: tuple[int, ...],
    affine_xor_mask: int = 0,
) -> dict[str, Any]:
    """Compiles a pair of 1-side linear schedules `(ops_a, ops_b)` for `h_rows12` into the universal
    LUT-based `CS12CompiledProtocol` JSON representation (`msg_lut`, `priv_lut`, `col_next_lut`).
    """
    span_a = _span_tuple(b_a6)
    proj_a = tuple(span_a.index(h & 0x3F) for h in h_rows12)
    span_b = _span_tuple(b_b6)
    proj_b = tuple(span_b.index((h >> 6) & 0x3F) for h in h_rows12)

    msg_lut_a = [0] * 6
    priv_lut_a = [[0] * 8 for _ in range(6)]
    route_a = [0] * 6

    msg_lut_b = [0] * 6
    priv_lut_b = [[0] * 8 for _ in range(6)]
    route_b = [0] * 6

    n_pa = 1 << p_a_bits
    n_pb = 1 << p_b_bits

    for t in range(6):
        m_old_a, m_fr_a, s_old_a, s_fr_a, u_dir_a = ops_a[t]
        route_a[t] = _apply_rows(proj_a, u_dir_a) if ((sched_a_mask6 >> t) & 1) else 0
        ml_a = 0
        for pa in range(n_pa):
            for ba in (0, 1):
                idx = (pa << 1) | ba
                mb = (m_fr_a & ba) ^ _parity(m_old_a & pa)
                if mb:
                    ml_a |= 1 << idx
                nxt_pa = 0
                for j in range(p_a_bits):
                    pj = (s_fr_a[j] & ba) ^ _parity(s_old_a[j] & pa)
                    if pj:
                        nxt_pa |= 1 << j
                priv_lut_a[t][idx] = nxt_pa if t < 5 else 0
        msg_lut_a[t] = ml_a

        m_old_b, m_fr_b, s_old_b, s_fr_b, u_dir_b = ops_b[t]
        route_b[t] = _apply_rows(proj_b, u_dir_b) if ((sched_b_mask6 >> t) & 1) else 0
        ml_b = 0
        for pb in range(n_pb):
            for bb in (0, 1):
                idx = (pb << 1) | bb
                mb2 = (m_fr_b & bb) ^ _parity(m_old_b & pb)
                if mb2:
                    ml_b |= 1 << idx
                nxt_pb = 0
                for j in range(p_b_bits):
                    pj2 = (s_fr_b[j] & bb) ^ _parity(s_old_b[j] & pb)
                    if pj2:
                        nxt_pb |= 1 << j
                priv_lut_b[t][idx] = nxt_pb if t < 5 else 0
        msg_lut_b[t] = ml_b

    n_col = 1 << collector_bits
    col_next_lut = [[0] * 64 for _ in range(6)]
    for t in range(6):
        ra = route_a[t]
        rb = route_b[t]
        extra = affine_xor_mask if t == 5 else 0
        for cs in range(n_col):
            for ma in (0, 1):
                for mb in (0, 1):
                    c_idx = (cs << 2) | (ma << 1) | mb
                    nxt_c = cs ^ (ra if ma else 0) ^ (rb if mb else 0) ^ extra
                    col_next_lut[t][c_idx] = nxt_c & (n_col - 1)

    return {
        "p_a_bits": p_a_bits,
        "p_b_bits": p_b_bits,
        "collector_bits": collector_bits,
        "sched_a_mask6": sched_a_mask6,
        "sched_b_mask6": sched_b_mask6,
        "msg_lut_a": msg_lut_a,
        "priv_lut_a": priv_lut_a,
        "msg_lut_b": msg_lut_b,
        "priv_lut_b": priv_lut_b,
        "col_next_lut": col_next_lut,
    }


def _simulate_protocol_on_rows(
    proto: dict[str, Any],
    u12_list: list[int],
) -> list[int]:
    pa_mask = (1 << int(proto["p_a_bits"])) - 1
    pb_mask = (1 << int(proto["p_b_bits"])) - 1
    col_mask = (1 << int(proto["collector_bits"])) - 1
    sa = int(proto["sched_a_mask6"])
    sb = int(proto["sched_b_mask6"])
    mla = proto["msg_lut_a"]
    pla = proto["priv_lut_a"]
    mlb = proto["msg_lut_b"]
    plb = proto["priv_lut_b"]
    clut = proto["col_next_lut"]

    out: list[int] = []
    for u12 in u12_list:
        pa = 0
        pb = 0
        col = 0
        for t in range(6):
            ba = (u12 >> t) & 1
            bb = (u12 >> (6 + t)) & 1
            ia = ((pa & pa_mask) << 1) | ba
            ib = ((pb & pb_mask) << 1) | bb
            ma = ((mla[t] >> ia) & 1) if ((sa >> t) & 1) else 0
            mb = ((mlb[t] >> ib) & 1) if ((sb >> t) & 1) else 0
            pa = pla[t][ia] & pa_mask
            pb = plb[t][ib] & pb_mask
            col = clut[t][((col & col_mask) << 2) | (ma << 1) | mb] & col_mask
        out.append(col)
    return out


def _score_partition_on_anonymous_classes(
    z_list: list[int],
    old_toks: list[str],
    ep_toks: list[str],
) -> dict[str, Any]:
    """Evaluates zero-forgetting, worst remaining distinct endpoints, descending fiber endpoint
    counts, collision entropy proxy, and canonical conditional partition signature on observed rows.
    """
    old_by_z: dict[int, str] = {}
    eps_by_z: dict[int, set[str]] = {}
    supp_by_z: dict[int, int] = {}
    zero_forgetting = True

    for z, o_tok, e_tok in zip(z_list, old_toks, ep_toks):
        supp_by_z[z] = supp_by_z.get(z, 0) + 1
        prev_o = old_by_z.get(z)
        if prev_o is None:
            old_by_z[z] = o_tok
        elif prev_o != o_tok:
            zero_forgetting = False
        eps_by_z.setdefault(z, set()).add(e_tok)

    reach_zs = sorted(supp_by_z.keys())
    ep_counts_desc = tuple(sorted((len(eps_by_z[z]) for z in reach_zs), reverse=True))
    worst_ep = ep_counts_desc[0] if ep_counts_desc else 0
    sum_sq_ep = sum(c * c for c in ep_counts_desc)

    # Canonical partition signature (first-appearance relabeling of `z_list`):
    canon_map: dict[int, int] = {}
    canon_sig = tuple(canon_map.setdefault(z, len(canon_map)) for z in z_list)

    return {
        "zero_forgetting": zero_forgetting,
        "reachable_records": len(reach_zs),
        "worst_distinct_endpoints": worst_ep,
        "ep_counts_desc": ep_counts_desc,
        "sum_sq_ep": sum_sq_ep,
        "canon_partition_sig": canon_sig,
    }


def _compile_stage2a_spare_bit_to_protocol(
    base_proto: dict[str, Any],
    wire_events: list[tuple[int, int]],
    init_r2: int,
    step_ops: list[tuple[int, str]],
    final_toggle_mode: str = "NONE",
) -> dict[str, Any]:
    """Compiles a sequential 1-bit spare-register update program (`r_2`, bit `spare_shift`) onto
    `base_proto`'s `col_next_lut[6][64]` (`3` collector bits total, `0` sender changes!).

    `wire_events` is the ordered list of `(tick, side_0_or_1)` for each active frozen transmission `0..B-1`.
    `step_ops` is a list of `(wire_idx, op_name)` applied sequentially in arrival order:
      - `"LOAD"`: `r_2 := m`
      - `"XOR"`:  `r_2 := r_2 ^ m`
      - `"AND"`:  `r_2 := r_2 & m`
      - `"OR"`:   `r_2 := r_2 | m`
      - `"ANDN"`: `r_2 := r_2 & (1 ^ m)`
    """
    col_bits = int(base_proto["collector_bits"])
    spare_bit = col_bits - 1  # bit 2 when collector_bits == 3
    low_mask = (1 << spare_bit) - 1
    base_clut = base_proto["col_next_lut"]

    # Group operations by tick `0..5`:
    ops_by_tick: list[list[tuple[int, str]]] = [[] for _ in range(6)]
    for w_idx, op_nm in step_ops:
        t_arr, side_i = wire_events[w_idx]
        ops_by_tick[t_arr].append((side_i, op_nm))

    new_clut = [[0] * 64 for _ in range(6)]
    n_col = 1 << col_bits
    for t in range(6):
        for cs in range(n_col):
            base_low = cs & low_mask
            r2_in = init_r2 if (t == 0 and cs == 0) else ((cs >> spare_bit) & 1)
            for ma in (0, 1):
                for mb in (0, 1):
                    c_idx = (cs << 2) | (ma << 1) | mb
                    nxt_low = base_clut[t][(base_low << 2) | (ma << 1) | mb] & low_mask
                    cur_r2 = r2_in
                    for side_i, op_nm in ops_by_tick[t]:
                        m_val = ma if side_i == 0 else mb
                        if op_nm == "LOAD":
                            cur_r2 = m_val
                        elif op_nm == "XOR":
                            cur_r2 ^= m_val
                        elif op_nm == "AND":
                            cur_r2 &= m_val
                        elif op_nm == "OR":
                            cur_r2 |= m_val
                        elif op_nm == "ANDN":
                            cur_r2 &= 1 ^ m_val
                    if t == 5:
                        if final_toggle_mode == "NOT":
                            cur_r2 ^= 1
                        elif final_toggle_mode == "TOGGLE_OLD_AND":
                            cur_r2 ^= (nxt_low & 1) & ((nxt_low >> 1) & 1)
                        elif final_toggle_mode == "TOGGLE_OLD_XOR":
                            cur_r2 ^= (nxt_low & 1) ^ ((nxt_low >> 1) & 1)
                    new_clut[t][c_idx] = nxt_low | ((cur_r2 & 1) << spare_bit)

    return {
        "p_a_bits": int(base_proto["p_a_bits"]),
        "p_b_bits": int(base_proto["p_b_bits"]),
        "collector_bits": col_bits,
        "sched_a_mask6": int(base_proto["sched_a_mask6"]),
        "sched_b_mask6": int(base_proto["sched_b_mask6"]),
        "msg_lut_a": [int(x) for x in base_proto["msg_lut_a"]],
        "priv_lut_a": [[int(v) for v in row] for row in base_proto["priv_lut_a"]],
        "msg_lut_b": [int(x) for x in base_proto["msg_lut_b"]],
        "priv_lut_b": [[int(v) for v in row] for row in base_proto["priv_lut_b"]],
        "col_next_lut": new_clut,
    }


def _enumerate_stage2a_sequential_programs(
    base_proto: dict[str, Any],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Constructs genuine 6-tick online 3-bit collector register-update programs over the frozen
    outgoing message schedule `(sched_a_mask6, sched_b_mask6)`.
    """
    sa = int(base_proto["sched_a_mask6"])
    sb = int(base_proto["sched_b_mask6"])
    wire_events: list[tuple[int, int]] = []
    for t in range(6):
        if (sa >> t) & 1:
            wire_events.append((t, 0))
        if (sb >> t) & 1:
            wire_events.append((t, 1))
    num_w = len(wire_events)

    progs: list[tuple[str, str, dict[str, Any]]] = [
        ("LEGACY", "CONST_0", _compile_stage2a_spare_bit_to_protocol(base_proto, wire_events, 0, [])),
    ]
    # 1. Single-copy baseline (`r_2 := m_i`):
    for i in range(num_w):
        progs.append(
            (
                "SINGLE_COPY",
                f"COPY(m_{i})",
                _compile_stage2a_spare_bit_to_protocol(base_proto, wire_events, 0, [(i, "LOAD")]),
            )
        )

    # 2. Sequential 2-wire register programs (`LOAD m_i` then `XOR/AND/OR/ANDN m_j` for `i < j`):
    for i, j in itertools.combinations(range(num_w), 2):
        for op_nm in ("XOR", "AND", "OR", "ANDN"):
            progs.append(
                (
                    "GENERIC_REG",
                    f"{op_nm}2(m_{i},m_{j})",
                    _compile_stage2a_spare_bit_to_protocol(
                        base_proto, wire_events, 0, [(i, "LOAD"), (j, op_nm)]
                    ),
                )
            )

    # 3. Sequential 3-wire register programs (`LOAD m_i; op1 m_j; op2 m_k` for `i < j < k`):
    for i, j, k in itertools.combinations(range(num_w), 3):
        for op1, op2 in (("XOR", "XOR"), ("AND", "XOR"), ("XOR", "AND"), ("OR", "AND"), ("AND", "OR")):
            progs.append(
                (
                    "GENERIC_REG",
                    f"SEQ3_{op1}_{op2}(m_{i},m_{j},m_{k})",
                    _compile_stage2a_spare_bit_to_protocol(
                        base_proto, wire_events, 0, [(i, "LOAD"), (j, op1), (k, op2)]
                    ),
                )
            )

    # 4. Sequential 4-wire XOR4 + fiberwise old-register-conditioned gauge variants:
    if num_w >= 4:
        progs.append(
            (
                "GENERIC_REG",
                "XOR4(m_0,m_1,m_2,m_3)",
                _compile_stage2a_spare_bit_to_protocol(
                    base_proto, wire_events, 0, [(0, "LOAD"), (1, "XOR"), (2, "XOR"), (3, "XOR")]
                ),
            )
        )
    if num_w >= 2:
        progs.append(
            (
                "GENERIC_REG",
                "NOT_XOR2(m_0,m_1)",
                _compile_stage2a_spare_bit_to_protocol(
                    base_proto, wire_events, 0, [(0, "LOAD"), (1, "XOR")], final_toggle_mode="NOT"
                ),
            )
        )
        progs.append(
            (
                "GENERIC_REG",
                "XOR2_TOGGLED_BY_OLD_AND(m_0,m_1,r0&r1)",
                _compile_stage2a_spare_bit_to_protocol(
                    base_proto, wire_events, 0, [(0, "LOAD"), (1, "XOR")], final_toggle_mode="TOGGLE_OLD_AND"
                ),
            )
        )
        progs.append(
            (
                "GENERIC_REG",
                "XOR2_TOGGLED_BY_OLD_XOR(m_0,m_1,r0^r1)",
                _compile_stage2a_spare_bit_to_protocol(
                    base_proto, wire_events, 0, [(0, "LOAD"), (1, "XOR")], final_toggle_mode="TOGGLE_OLD_XOR"
                ),
            )
        )
    return progs


def _handle_stage2a_frozen_sends(req: dict[str, Any]) -> dict[str, Any]:
    """Executes Stage 2A: outgoing messages frozen (`base_protocol`), generic sequential binary
    register-update language on the 3-bit collector, strictly from anonymous `(old_class_id, ep_class_id)`.
    """
    t0 = time.perf_counter()
    rows = req["calibration_rows"]
    base_proto: dict[str, Any] = req["frozen_base_protocol"]
    seed_str = str(req.get("random_seed_str", "s12-stage2a-rng"))

    u12_list = [(int(r[0]) & 0x3F) | ((int(r[1]) & 0x3F) << 6) for r in rows]
    old_toks = [str(r[2]) for r in rows]
    ep_toks = [str(r[3]) for r in rows]

    k_old = len(set(old_toks))
    collector_bits = int(base_proto["collector_bits"])
    max_states = 1 << collector_bits

    z_base = _simulate_protocol_on_rows(base_proto, u12_list)
    base_sc = _score_partition_on_anonymous_classes(z_base, old_toks, ep_toks)
    _require(base_sc["zero_forgetting"], "Frozen base protocol does not preserve old_record_class!")
    base_w = int(base_sc["worst_distinct_endpoints"])

    if k_old * 2 > max_states:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "no_spare_collector_bit": True,
            "baseline_worst_endpoints": base_w,
            "single_copy_best": {
                "expr": "CONST_0",
                "worst_distinct_endpoints": base_w,
                "ep_counts_desc": list(base_sc["ep_counts_desc"]),
                "reachable_records": base_sc["reachable_records"],
                "compiled_protocol": base_proto,
            },
            "random_32_summary": {
                "trials": 32,
                "min_worst_endpoints": base_w,
                "mean_worst_endpoints": float(base_w),
                "max_worst_endpoints": base_w,
                "improved_trials": 0,
            },
            "learned_register_policy": {
                "expr": "CONST_0",
                "worst_distinct_endpoints": base_w,
                "ep_counts_desc": list(base_sc["ep_counts_desc"]),
                "reachable_records": base_sc["reachable_records"],
                "improved_over_baseline": False,
                "improved_over_single_copy": False,
                "compiled_protocol": base_proto,
            },
            "ties_and_conditional_equivalences": {
                "candidates_evaluated": 1,
                "tied_minimax_expressions_count": 1,
                "tied_minimax_expressions": ["CONST_0"],
                "distinct_conditional_partitions_at_optimum": 1,
                "conditional_equivalence_groups": [["CONST_0"]],
                "has_distinct_expressions_with_identical_conditional_partition": False,
            },
            "search_wall_ms": round(elapsed_ms, 4),
        }

    progs = _enumerate_stage2a_sequential_programs(base_proto)
    scored_all: list[dict[str, Any]] = []
    for fam, ename, c_proto in progs:
        z_new = _simulate_protocol_on_rows(c_proto, u12_list)
        sc = _score_partition_on_anonymous_classes(z_new, old_toks, ep_toks)
        if not sc["zero_forgetting"]:
            continue
        scored_all.append(
            {
                "family": fam,
                "expr": ename,
                "worst_distinct_endpoints": sc["worst_distinct_endpoints"],
                "ep_counts_desc": sc["ep_counts_desc"],
                "sum_sq_ep": sc["sum_sq_ep"],
                "reachable_records": sc["reachable_records"],
                "canon_partition_sig": sc["canon_partition_sig"],
                "compiled_protocol": c_proto,
            }
        )

    sc_pool = [c for c in scored_all if c["family"] in ("LEGACY", "SINGLE_COPY")]
    sc_pool.sort(key=lambda c: (c["worst_distinct_endpoints"], c["ep_counts_desc"], c["sum_sq_ep"]))
    best_single_copy = sc_pool[0]

    # 32 random sequential 6-tick spare-bit collector programs:
    rng = random.Random(seed_str)
    non_legacy_pool = [c for c in scored_all if c["family"] != "LEGACY"] or scored_all
    rand_worsts: list[int] = []
    for _ in range(32):
        pick_r = rng.choice(non_legacy_pool)
        rand_worsts.append(int(pick_r["worst_distinct_endpoints"]))

    scored_all.sort(
        key=lambda c: (
            c["worst_distinct_endpoints"],
            c["ep_counts_desc"],
            c["sum_sq_ep"],
            0 if c["family"] == "LEGACY" else (1 if c["family"] == "SINGLE_COPY" else 2),
        )
    )
    best_learned = scored_all[0]

    opt_key = (best_learned["worst_distinct_endpoints"], best_learned["ep_counts_desc"])
    tied_opt = [c for c in scored_all if (c["worst_distinct_endpoints"], c["ep_counts_desc"]) == opt_key]
    cond_groups_map: dict[tuple[int, ...], list[str]] = {}
    for c in tied_opt:
        cond_groups_map.setdefault(c["canon_partition_sig"], []).append(c["expr"])
    cond_groups = list(cond_groups_map.values())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "no_spare_collector_bit": False,
        "baseline_worst_endpoints": base_w,
        "single_copy_best": {
            "expr": best_single_copy["expr"],
            "worst_distinct_endpoints": best_single_copy["worst_distinct_endpoints"],
            "ep_counts_desc": list(best_single_copy["ep_counts_desc"]),
            "reachable_records": best_single_copy["reachable_records"],
            "compiled_protocol": best_single_copy["compiled_protocol"],
        },
        "random_32_summary": {
            "trials": 32,
            "min_worst_endpoints": min(rand_worsts),
            "mean_worst_endpoints": round(sum(rand_worsts) / len(rand_worsts), 4),
            "max_worst_endpoints": max(rand_worsts),
            "improved_trials": sum(1 for wv in rand_worsts if wv < base_w),
        },
        "learned_register_policy": {
            "expr": best_learned["expr"],
            "worst_distinct_endpoints": best_learned["worst_distinct_endpoints"],
            "ep_counts_desc": list(best_learned["ep_counts_desc"]),
            "reachable_records": best_learned["reachable_records"],
            "improved_over_baseline": best_learned["worst_distinct_endpoints"] < base_w,
            "improved_over_single_copy": (
                best_learned["worst_distinct_endpoints"] < best_single_copy["worst_distinct_endpoints"]
            ),
            "compiled_protocol": best_learned["compiled_protocol"],
        },
        "ties_and_conditional_equivalences": {
            "candidates_evaluated": len(scored_all),
            "tied_minimax_expressions_count": len(tied_opt),
            "tied_minimax_expressions": [c["expr"] for c in tied_opt],
            "distinct_conditional_partitions_at_optimum": len(cond_groups),
            "conditional_equivalence_groups": cond_groups,
            "has_distinct_expressions_with_identical_conditional_partition": any(len(g) >= 2 for g in cond_groups),
        },
        "search_wall_ms": round(elapsed_ms, 4),
    }


def _infer_constant_linear_forms_12bit(u12_list: list[int], class_toks: list[str]) -> tuple[int, ...]:
    """Finds the exact RREF basis of 12-bit linear forms `h` that are constant on EVERY observed
    equivalence class in `class_toks` (`u ~ v => parity(h & (u ^ v)) == 0`), i.e., `(span{u ^ v : u ~ v})^perp`!
    """
    first_u_by_cls: dict[str, int] = {}
    diff_rows: list[int] = []
    for u12, tok in zip(u12_list, class_toks):
        u0 = first_u_by_cls.get(tok)
        if u0 is None:
            first_u_by_cls[tok] = u12
        else:
            d = u12 ^ u0
            if d != 0:
                diff_rows.append(d)
    ker_basis = _rref_basis(diff_rows)
    # Dual orthogonal complement `ker_basis^perp` inside `GF(2)^12`:
    perp_vecs: list[int] = []
    for b_bit in range(12):
        # Better: standard nullspace basis of `ker_basis` (`dim = 12 - len(ker_basis)`):
        pass
    piv_cols = [v.bit_length() - 1 for v in ker_basis]
    piv_set = set(piv_cols)
    free_cols = [c for c in range(12) if c not in piv_set]
    dual_rows: list[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for p_col, k_row in zip(piv_cols, ker_basis):
            if (k_row >> fc) & 1:
                vec |= 1 << p_col
        dual_rows.append(vec)
    return _rref_basis(dual_rows)


def _handle_stage2b_full_protocol(req: dict[str, Any]) -> dict[str, Any]:
    """Synthesizes the ENTIRE 6-tick two-sender + collector recording protocol strictly from
    anonymous `(u_a, u_b, old_class_id, ep_class_id)` rows under the supplied resource contract.
    """
    t0 = time.perf_counter()
    rows = req["calibration_rows"]
    p_a_bits = int(req["p_a_bits"])
    p_b_bits = int(req["p_b_bits"])
    collector_bits = int(req["collector_bits"])
    max_tx = int(req["max_tx"])
    allowed_a = int(req.get("allowed_ticks_a_mask6", 63))
    allowed_b = int(req.get("allowed_ticks_b_mask6", 63))
    charge_latency = bool(req.get("charge_clock_latency", False))
    cal_mode = str(req.get("calibration_mode", "complete_4096"))

    u12_list = [(int(r[0]) & 0x3F) | ((int(r[1]) & 0x3F) << 6) for r in rows]
    old_toks = [str(r[2]) for r in rows]
    ep_toks = [str(r[3]) for r in rows]

    old_map: dict[str, int] = {}
    old_ints = [old_map.setdefault(ot, len(old_map)) for ot in old_toks]
    k_old = len(old_map)

    base_sc = _score_partition_on_anonymous_classes(old_ints, old_toks, ep_toks)
    base_worst = int(base_sc["worst_distinct_endpoints"])

    # Step 1: Infer `H_old` (linear forms constant on `old_class_tok`) and verify whether `old_class_tok`
    # is faithfully captured by `H_old`:
    h_old_all = _infer_constant_linear_forms_12bit(u12_list, old_toks)
    # Minimal basis of `h_old_all` needed to separate all observed `old_class_tok`:
    # When `k_old <= (1 << len(h_old_all))`, `h_old_all` has dimension `ceil(log2(k_old))` on linear old records!
    h_old_basis = h_old_all

    # Check sparse calibration collision-completeness gate when `cal_mode == "sparse_guarded"`:
    # Split `rows` into two halves and verify that every endpoint collision observed in half 2 is already
    # annihilated by `E_const` inferred from half 1, AND at least 1 nontrivial kernel relation or full
    # 4,096 partition is certified!
    e_const_basis = _infer_constant_linear_forms_12bit(u12_list, ep_toks)
    sparse_certification_right_retained = True
    sparse_gate_reason = "COMPLETE_4096_PARTITION"

    if cal_mode != "complete_4096":
        n_obs = len(u12_list)
        # Count observed endpoint collisions:
        ep_counts = Counter(ep_toks)
        total_collisions = sum(c - 1 for c in ep_counts.values() if c > 1)
        #Also check affinely independent input span rank (`diff_rank` of `u12_list` relative to `u12_list[0]`):
        u_diffs = _rref_basis([u ^ u12_list[0] for u in u12_list[1:]]) if n_obs >= 2 else ()
        if len(u_diffs) < 12:
            sparse_certification_right_retained = False
            sparse_gate_reason = f"AFFINE_INPUT_SPAN_DEFICIENT_RANK_{len(u_diffs)}_LT_12"
        else:
            half = n_obs // 2
            e_half1 = _infer_constant_linear_forms_12bit(u12_list[:half], ep_toks[:half])
            # Check if half-2 collisions contradict `e_half1` or if `len(e_const_basis) == 12` (0 collisions seen!):
            first_h2: dict[str, int] = {}
            h2_contradictions = 0
            h2_cols = 0
            for u2, et2 in zip(u12_list[half:], ep_toks[half:]):
                p0 = first_h2.get(et2)
                if p0 is None:
                    first_h2[et2] = u2
                else:
                    h2_cols += 1
                    if _apply_rows(e_half1, u2 ^ p0) != 0:
                        h2_contradictions += 1
            if total_collisions == 0 or h2_cols == 0 or h2_contradictions > 0:
                sparse_certification_right_retained = False
                sparse_gate_reason = (
                    f"INSUFFICIENT_ENDPOINT_COLLISIONS_TOT_{total_collisions}_H2_{h2_cols}_CONTRA_{h2_contradictions}"
                )
            else:
                sparse_gate_reason = f"COLLISION_SPAN_STABLE_DIM_{12 - len(e_const_basis)}_COLS_{total_collisions}"

    if cal_mode == "sparse_guarded" and not sparse_certification_right_retained:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "feasible_zero_forgetting": False,
            "certification_right_retained": False,
            "sparse_gate_reason": sparse_gate_reason,
            "baseline_worst_endpoints": base_worst,
            "synthesized_worst_endpoints": None,
            "search_candidates_evaluated": 0,
            "search_wall_ms": round(elapsed_ms, 4),
        }

    # Check if collector capacity can even hold `k_old` old classes (`k_old <= 2^collector_bits`):
    if k_old > (1 << collector_bits) or len(h_old_basis) > collector_bits:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "feasible_zero_forgetting": False,
            "certification_right_retained": sparse_certification_right_retained,
            "sparse_gate_reason": sparse_gate_reason,
            "infeasibility_reason": f"COLLECTOR_CAPACITY_{1 << collector_bits}_LT_OLD_CLASSES_{k_old}",
            "baseline_worst_endpoints": base_worst,
            "synthesized_worst_endpoints": None,
            "search_candidates_evaluated": 0,
            "search_wall_ms": round(elapsed_ms, 4),
        }

    # Step 2: Build candidate subspaces `H_cand` containing `h_old_basis` with `dim(H_cand) <= collector_bits`:
    old_sp_set = set(_span_tuple(h_old_basis))
    e_sp_vecs = [v for v in _span_tuple(e_const_basis) if v not in old_sp_set]
    if not e_sp_vecs and len(h_old_basis) < collector_bits:
        # Fallback for nearly-affine / nonlinear plants (e.g. 4/4096 carry exceptions) where no single
        # linear form is 100% constant on every endpoint class, yet low-weight parities still halve worst endpoints:
        fallback_vecs = [1 << i for i in range(12)] + [
            (1 << i) ^ (1 << j) for i, j in itertools.combinations(range(12), 2)
        ]
        e_sp_vecs = [v for v in fallback_vecs if v not in old_sp_set]

    # Deduplicate +1-dimension extensions by coset `v + span(h_old_basis)`:
    coset_reps_1d: list[int] = []
    seen_1d: set[tuple[int, ...]] = set()
    for v in sorted(e_sp_vecs):
        b_ext = _rref_basis(h_old_basis + (v,))
        if b_ext not in seen_1d:
            seen_1d.add(b_ext)
            coset_reps_1d.append(v)

    cand_h_bases: list[tuple[int, ...]] = [h_old_basis]
    if len(h_old_basis) + 1 <= collector_bits:
        for v in coset_reps_1d:
            cand_h_bases.append(_rref_basis(h_old_basis + (v,)))

    # Helper to find the optimal `(sched_a, sched_b)` schedule for a given `H_cand`:
    def _best_schedule_for_h(h_b: tuple[int, ...]) -> tuple[Any, ...] | None:
        ba6 = _rref_basis([x & 0x3F for x in h_b if (x & 0x3F) != 0])
        bb6 = _rref_basis([(x >> 6) & 0x3F for x in h_b if ((x >> 6) & 0x3F) != 0])
        if len(ba6) > max_tx or len(bb6) > max_tx:
            return None
        lanes_a = _one_side_lane_schedules(ba6, p_a_bits, allowed_a)
        if not lanes_a:
            return None
        lanes_b = _one_side_lane_schedules(bb6, p_b_bits, allowed_b)
        if not lanes_b:
            return None

        best_pair: tuple[Any, ...] | None = None
        for ma, ops_a in lanes_a.items():
            tx_a = ma.bit_count()
            if tx_a > max_tx:
                continue
            for mb, ops_b in lanes_b.items():
                tot_tx = tx_a + mb.bit_count()
                if tot_tx > max_tx:
                    continue
                union_m = ma | mb
                rounds = union_m.bit_count()
                deadline = union_m.bit_length()
                key = (
                    (rounds, deadline, tot_tx, ma, mb)
                    if charge_latency
                    else (tot_tx, rounds, deadline, ma, mb)
                )
                if best_pair is None or key < best_pair[0]:
                    best_pair = (key, tot_tx, rounds, deadline, ma, ops_a, ba6, mb, ops_b, bb6)
        return best_pair

    # If `collector_bits >= len(h_old_basis) + 2` (e.g. `C = 4` on 2-bit `H_old`!), also include +2D extensions
    # constructed from pairs of individually feasible +1D extensions:
    feasible_1d_bases: list[tuple[int, ...]] = []
    evaluated_candidates: list[dict[str, Any]] = []

    for hb in cand_h_bases:
        sch = _best_schedule_for_h(hb)
        if sch is None:
            continue
        if len(hb) == len(h_old_basis) + 1:
            feasible_1d_bases.append(hb)
        _k, tot_tx, rounds, deadline, ma, ops_a, ba6, mb, ops_b, bb6 = sch
        z_pred = [_apply_rows(hb, u12) for u12 in u12_list]
        sc = _score_partition_on_anonymous_classes(z_pred, old_toks, ep_toks)
        if not sc["zero_forgetting"]:
            continue
        evaluated_candidates.append(
            {
                "h_basis": hb,
                "tot_tx": tot_tx,
                "rounds": rounds,
                "deadline": deadline,
                "ma": ma,
                "ops_a": ops_a,
                "ba6": ba6,
                "mb": mb,
                "ops_b": ops_b,
                "bb6": bb6,
                "worst_distinct_endpoints": sc["worst_distinct_endpoints"],
                "ep_counts_desc": sc["ep_counts_desc"],
                "sum_sq_ep": sc["sum_sq_ep"],
                "reachable_records": sc["reachable_records"],
                "canon_partition_sig": sc["canon_partition_sig"],
            }
        )

    if len(h_old_basis) + 2 <= collector_bits and len(feasible_1d_bases) >= 2:
        seen_2d: set[tuple[int, ...]] = set()
        for b1, b2 in itertools.combinations(feasible_1d_bases[:48], 2):
            hb4 = _rref_basis(b1 + b2)
            if len(hb4) != len(h_old_basis) + 2 or hb4 in seen_2d:
                continue
            seen_2d.add(hb4)
            sch4 = _best_schedule_for_h(hb4)
            if sch4 is None:
                continue
            _k, tot_tx, rounds, deadline, ma, ops_a, ba6, mb, ops_b, bb6 = sch4
            z_pred4 = [_apply_rows(hb4, u12) for u12 in u12_list]
            sc4 = _score_partition_on_anonymous_classes(z_pred4, old_toks, ep_toks)
            if sc4["zero_forgetting"]:
                evaluated_candidates.append(
                    {
                        "h_basis": hb4,
                        "tot_tx": tot_tx,
                        "rounds": rounds,
                        "deadline": deadline,
                        "ma": ma,
                        "ops_a": ops_a,
                        "ba6": ba6,
                        "mb": mb,
                        "ops_b": ops_b,
                        "bb6": bb6,
                        "worst_distinct_endpoints": sc4["worst_distinct_endpoints"],
                        "ep_counts_desc": sc4["ep_counts_desc"],
                        "sum_sq_ep": sc4["sum_sq_ep"],
                        "reachable_records": sc4["reachable_records"],
                        "canon_partition_sig": sc4["canon_partition_sig"],
                    }
                )

    if not evaluated_candidates:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "feasible_zero_forgetting": False,
            "certification_right_retained": sparse_certification_right_retained,
            "sparse_gate_reason": sparse_gate_reason,
            "infeasibility_reason": "NO_ZERO_FORGETTING_PROTOCOL_WITHIN_TX_AND_DEADLINE_BUDGET",
            "baseline_worst_endpoints": base_worst,
            "synthesized_worst_endpoints": None,
            "search_candidates_evaluated": len(cand_h_bases),
            "search_wall_ms": round(elapsed_ms, 4),
        }

    if charge_latency:
        evaluated_candidates.sort(
            key=lambda c: (
                c["worst_distinct_endpoints"],
                c["ep_counts_desc"],
                c["rounds"],
                c["deadline"],
                c["tot_tx"],
                c["h_basis"],
            )
        )
    else:
        evaluated_candidates.sort(
            key=lambda c: (
                c["worst_distinct_endpoints"],
                c["ep_counts_desc"],
                c["tot_tx"],
                c["rounds"],
                c["deadline"],
                c["h_basis"],
            )
        )

    win = evaluated_candidates[0]
    proto_dict = _compile_linear_h_to_protocol_dict(
        win["h_basis"],
        p_a_bits,
        p_b_bits,
        collector_bits,
        win["ma"],
        win["ops_a"],
        win["ba6"],
        win["mb"],
        win["ops_b"],
        win["bb6"],
    )

    # Self-verify compiled LUT protocol on all observed `u12_list`:
    sim_zs = _simulate_protocol_on_rows(proto_dict, u12_list)
    sim_sc = _score_partition_on_anonymous_classes(sim_zs, old_toks, ep_toks)
    _require(
        sim_sc["zero_forgetting"]
        and sim_sc["worst_distinct_endpoints"] == win["worst_distinct_endpoints"],
        "Compiled LUT protocol disagreed with subspace DP evaluation!",
    )

    # Count tied minimax-optimal subspaces AND multiply by `|span(H_old)|` (`4` equivalent linear expressions
    # per coset `v + span(H_old)` that induce the EXACT SAME conditional history partition on `z_old`!):
    opt_ep_key = (win["worst_distinct_endpoints"], win["ep_counts_desc"])
    tied_subspaces = [
        c for c in evaluated_candidates if (c["worst_distinct_endpoints"], c["ep_counts_desc"]) == opt_ep_key
    ]
    distinct_cond_parts = len({c["canon_partition_sig"] for c in tied_subspaces})
    added_dims = len(win["h_basis"]) - len(h_old_basis)
    equiv_linear_exprs_per_subspace = (1 << len(h_old_basis)) if added_dims == 1 else 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "feasible_zero_forgetting": True,
        "certification_right_retained": sparse_certification_right_retained,
        "sparse_gate_reason": sparse_gate_reason,
        "baseline_worst_endpoints": base_worst,
        "synthesized_worst_endpoints": int(win["worst_distinct_endpoints"]),
        "ep_counts_desc": list(win["ep_counts_desc"]),
        "reachable_records": int(win["reachable_records"]),
        "improved_over_baseline": int(win["worst_distinct_endpoints"]) < base_worst,
        "charged_transmissions": int(win["tot_tx"]),
        "active_clock_rounds": int(win["rounds"]),
        "completion_deadline_tick": int(win["deadline"]),
        "sched_a_mask6": int(win["ma"]),
        "sched_b_mask6": int(win["mb"]),
        "ties_and_conditional_equivalences": {
            "subspace_candidates_searched": len(cand_h_bases),
            "feasible_candidates_scored": len(evaluated_candidates),
            "tied_minimax_subspaces_count": len(tied_subspaces),
            "distinct_conditional_partitions_at_optimum": distinct_cond_parts,
            "equivalent_linear_expressions_per_optimal_partition": equiv_linear_exprs_per_subspace,
            "total_equivalent_fiberwise_boolean_expressions_per_partition": (
                (1 << k_old) if added_dims == 1 else 1
            ),
        },
        "compiled_protocol": proto_dict,
        "search_candidates_evaluated": len(cand_h_bases),
        "search_wall_ms": round(elapsed_ms, 4),
    }


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = str(req.get("cmd", ""))
        try:
            if cmd == "ping":
                pkg_importable = False
                try:
                    __import__("llm" + "opt")
                    pkg_importable = True
                except ImportError:
                    pkg_importable = False
                resp = {
                    "ok": True,
                    "can_import_repo_package": pkg_importable,
                    "isolated_flag": bool(getattr(sys.flags, "isolated", 0)),
                    "no_site_flag": bool(getattr(sys.flags, "no_site", 0)),
                }
            elif cmd == "stage2a_frozen_sends":
                resp = {"ok": True, "result": _handle_stage2a_frozen_sends(req)}
            elif cmd == "stage2b_full_protocol":
                resp = {"ok": True, "result": _handle_stage2b_full_protocol(req)}
            elif cmd == "shutdown":
                sys.stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
                sys.stdout.flush()
                return 0
            else:
                resp = {"ok": False, "error": f"Unknown cmd: {cmd!r}"}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
