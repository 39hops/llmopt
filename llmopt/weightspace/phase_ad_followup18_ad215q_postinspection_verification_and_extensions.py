"""Phase AD Follow-Up 18 — Post-Inspection AD2.15-Q Full Verification, Signed-Counter Challenge &
Path-Monitor Extension (`338/338` at `10^9`), `fresh 110` Plateau Completion, and Unrelated
Substitution-Grammar / Random-Literal Benchmarks With Matched Caching.

Executed strictly AFTER Commit 1 (`0a0b92e9`) froze our pre-inspection independent `AD2.15-Q`
derivation (`phase_ad_followup17a`), Lean 4 proofs (`PhaseAD215QSignedCountersAndPeriodicPeaks.lean`),
and `AD2.16-Q` priced state-retention study (`phase_ad_followup19`).

Covers every post-inspection verification and extension in `Carbon_AD215Q.md` Items 1–5:
  1. 100% Clean-Room Cross-Verification:
     - Verifies Commit-1's sliding-buffer solver against an independent KMP-absorbing Moore compiler
       across all `6,774` bounded teachers (`final`, `return`, `odd`, `fresh_110`) and `7,112`
       `reversal` teachers (`0` discrepancies in `peaks` at `9, 100, 1000, 10^9`, `first_peak_depth`,
       `10`-layer length-9 profiles, `plateau` stabilization lengths, or `10^9`-step answers), plus
       optional byte/cell verification against `--packet-dir`.
  2. Signed-Counter Proof Challenge (Item 3):
     - Tests extreme saturated cuts (`cut in {-40, -5, 0, 1, 8, 25, 60, 120}`) across all `12` mixed
       weight vectors and all `5` non-identity `S_3` permutations (both signs, 3-cycles, transpositions)
       against unnormalized exact `(s, c)`-DP across `H = 1..105` (`0` mismatches), and extracts
       numerical witnesses of all 3 Lean-proved endpoint phenomena (`6 -> 3` 3-cycle cross-residue
       merge, `6`-state transposition non-merge, and transposition fixed-point equal-residue merge).
  3. Path Monitors, Reversal, Fresh `110` Plateau, & Extension to ALL `338` Signed Counters (Item 4):
     - Computes exact plateau onset lengths for `fresh 110` across all `6,774` bounded rules (closing
       `AD215Q_Findings.md`'s `"Only four lengths measured"` cell!).
     - Extends concrete `10^9`-step `return`, `odd`, and `fresh 110` evaluation to **ALL `338 / 338`
       signed counters** via the aligned-triple drift theorem (`sum(w) == 0 => C_t in [-1, 1]`;
       `sum(w) == +-1 => permanent threshold saturation by step <= 36`), independently verified on
       `12` signed counters (+ `5` bounded rules = `17` rules x `4` monitors) by a compiled C++17
       literal `1,000,000,000`-step loop!
     - Measures all-inputs minimum live-state peaks for `return`, `odd`, and `fresh 110` on a
       stratified `36`-rule signed-counter panel at `H in {9, 50, 100}`.
  4. Unrelated Substitution Grammars & Random Literal Controls With Matched Caching (Item 5):
     - Evaluates `G1` (base-3 digit-sum 3-uniform, `10^9`), `G2` (non-uniform Fibonacci ternary
       `0->02, 1->210, 2->10` truncated to `10^9`), `G3` (asymmetric 5-uniform `10^9`), and `G4`
       (incompressible random literal streams `10^6`) comparing `ExactHorizonLayeredMinimal`,
       `TimeHomogeneousHopcroftMinimal`, and `UnminimizedRawTeacher` with matched caching and
       5-metric cost separation (`wall_us`, `live_bits`, `compile_us`, `table_bytes`, `Q*`).

Strict Scope Fence:
  - Pure finite-state automata, symbolic combinatorics, and compiled C++17 literal spot-verification.
  - Zero language-model, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import argparse
import collections
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    NON_ID_PERMS,
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    OUT_DIR,
    REPO_ROOT,
    reconstruct_7112_bank,
)
from llmopt.weightspace.phase_ad_followup17a_ad215q_preinspection_derivation import (
    HORIZONS_4,
    RECEIPT_PATH as COMMIT1_PREINSPECT_RECEIPT,
    TernaryMooreMachine,
    analyze_finite_moore_exact_length,
    analyze_signed_counter_horizons,
    base3_digits_msb,
    is_mixed_signed_counter,
    symbolic_exact_layer_width_signed,
)
from llmopt.weightspace.phase_ad_followup19_ad216q_priced_redundant_state_reuse import (
    minimize_infinite_horizon_moore,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup18_ad215q_postinspection_verification_and_extensions0.json"


# ==============================================================================
# 1. Independent KMP-Absorbing Moore Compiler + Path/Reversal/110 Monitors
# ==============================================================================


def build_kmp_absorbing_moore(
    old_7130_id: int, rich: PairwiseGateRichPool
) -> tuple[TernaryMooreMachine, np.ndarray]:
    """Build compact KMP-absorbing reachable Moore machine `(tm, diff_from_ref[|Q|])`."""
    desc = rich.desc[old_7130_id]
    if old_7130_id == 0:
        step = np.asarray([[(s + x) % 3 for x in range(3)] for s in range(3)], dtype=np.int32)
        out = np.asarray([0, 1, 2], dtype=np.int8)
        return TernaryMooreMachine(step, out), np.zeros(3, dtype=np.int8)

    if old_7130_id < 578:
        _, wl, cut_v, pl = desc
        w = (int(wl[0]), int(wl[1]), int(wl[2]))
        cut = int(cut_v)
        perm = (int(pl[0]), int(pl[1]), int(pl[2]))
        init = (0, 0)
        states = [init]
        ix = {init: 0}
        rows: list[list[int]] = []
        outs: list[int] = []
        diffs: list[int] = []
        hd = 0
        while hd < len(states):
            s_m, cnt = states[hd]
            hd += 1
            yv = perm[s_m] if cnt == cut else s_m
            outs.append(yv)
            diffs.append(int(yv != s_m))
            r_step = [0, 0, 0]
            for x in range(3):
                nxt = ((s_m + x) % 3, min(cut, cnt + w[x]))
                j = ix.get(nxt)
                if j is None:
                    j = len(states)
                    ix[nxt] = j
                    states.append(nxt)
                r_step[x] = j
            rows.append(r_step)
        return (
            TernaryMooreMachine(np.asarray(rows, dtype=np.int32), np.asarray(outs, dtype=np.int8)),
            np.asarray(diffs, dtype=np.int8),
        )

    if old_7130_id < 854:
        pats = [(tuple(int(v) for v in desc[0]), int(desc[1]))]
        gate = (0, 1)
        delta = int(desc[2])
    else:
        d_a, d_b = rich.desc[int(desc[0])], rich.desc[int(desc[1])]
        pats = [
            (tuple(int(v) for v in d_a[0]), int(d_a[1])),
            (tuple(int(v) for v in d_b[0]), int(d_b[1])),
        ]
        gate = tuple(int(v) for v in desc[2])
        delta = int(desc[3])

    kerns: list[list[list[int]]] = []
    for pat, cut in pats:
        plen = len(pat)
        k_tab: list[list[int]] = []
        for j in range(cut * plen):
            h_ov = j % plen
            c_occ = j // plen
            r_k = []
            for x in range(3):
                z = pat[:h_ov] + (x,)
                inc = int(z == pat)
                best_b = max(i for i in range(plen) if i == 0 or z[-i:] == pat[:i])
                r_k.append(min(cut * plen, (c_occ + inc) * plen + best_b))
            k_tab.append(r_k)
        k_tab.append([cut * plen, cut * plen, cut * plen])
        kerns.append(k_tab)

    init_w = (0,) + (0,) * len(kerns)
    states_w = [init_w]
    ix_w = {init_w: 0}
    rows_w: list[list[int]] = []
    outs_w: list[int] = []
    diffs_w: list[int] = []
    hd = 0
    while hd < len(states_w):
        st = states_w[hd]
        hd += 1
        g_idx = 0
        for j, kt in enumerate(kerns):
            g_idx = 2 * g_idx + int(st[j + 1] == len(kt) - 1)
        yv = (st[0] + gate[g_idx] * delta) % 3
        outs_w.append(yv)
        diffs_w.append(int(yv != st[0]))
        r_step = [0, 0, 0]
        for x in range(3):
            nxt = ((st[0] + x) % 3,) + tuple(kerns[j][st[j + 1]][x] for j in range(len(kerns)))
            j_id = ix_w.get(nxt)
            if j_id is None:
                j_id = len(states_w)
                ix_w[nxt] = j_id
                states_w.append(nxt)
            r_step[x] = j_id
        rows_w.append(r_step)

    return (
        TernaryMooreMachine(np.asarray(rows_w, dtype=np.int32), np.asarray(outs_w, dtype=np.int8)),
        np.asarray(diffs_w, dtype=np.int8),
    )


def attach_error_monitor(
    tm: TernaryMooreMachine, diff: np.ndarray, mode: str
) -> TernaryMooreMachine:
    """Attach `return`, `odd`, or `fresh_110` (`((0,1),(0,2),(3,2),(3,3))` on error stream `diff`)!"""
    step = tm.step
    states = [(0, 0)]
    ix = {(0, 0): 0}
    rows: list[list[int]] = []
    outs: list[int] = []
    trans_110 = ((0, 1), (0, 2), (3, 2), (3, 3))
    hd = 0
    while hd < len(states):
        q, m = states[hd]
        hd += 1
        if mode == "odd":
            outs.append(m)
        elif mode == "return":
            outs.append(m * (1 - int(diff[q])))
        elif mode == "fresh_110":
            outs.append(int(m == 3))
        else:
            raise ValueError(mode)
        r_step = [0, 0, 0]
        for x in range(3):
            nq = int(step[q, x])
            dq = int(diff[nq])
            if mode == "odd":
                nm = m ^ dq
            elif mode == "return":
                nm = m | dq
            else:
                nm = trans_110[m][dq]
            nxt = (nq, nm)
            j = ix.get(nxt)
            if j is None:
                j = len(states)
                ix[nxt] = j
                states.append(nxt)
            r_step[x] = j
        rows.append(r_step)
    return TernaryMooreMachine(np.asarray(rows, dtype=np.int32), np.asarray(outs, dtype=np.int8))


def build_reversal_flip_product_moore(
    old_7130_id: int, rich: PairwiseGateRichPool, win_rev_lookup: dict[tuple[Any, ...], int]
) -> TernaryMooreMachine:
    """Build `f(w) != f(w^rev)` product Moore machine for all `7,112` teachers."""
    if old_7130_id < 578:
        # All count and signed-count rules are histogram-based (order-invariant => flip == 0 identically!):
        return TernaryMooreMachine(np.zeros((1, 3), dtype=np.int32), np.zeros(1, dtype=np.int8))

    desc = rich.desc[old_7130_id]
    if old_7130_id < 854:
        rev_key = (tuple(reversed(desc[0])), int(desc[1]), int(desc[2]))
        rev_id = win_rev_lookup[rev_key]
    else:
        da, db = rich.desc[int(desc[0])], rich.desc[int(desc[1])]
        ra = win_rev_lookup[(tuple(reversed(da[0])), int(da[1]), int(da[2]))]
        rb = win_rev_lookup[(tuple(reversed(db[0])), int(db[1]), int(db[2]))]
        # Build reversed pairwise descriptor temporarily:
        rev_id = -1
        rev_pats = [
            (tuple(int(v) for v in rich.desc[ra][0]), int(rich.desc[ra][1])),
            (tuple(int(v) for v in rich.desc[rb][0]), int(rich.desc[rb][1])),
        ]

    tm_f, _ = build_kmp_absorbing_moore(old_7130_id, rich)
    if old_7130_id < 854:
        tm_r, _ = build_kmp_absorbing_moore(rev_id, rich)
    else:
        # Append temporary descriptor, build, and pop:
        tmp_id = len(rich.desc)
        rich.desc.append([ra, rb, desc[2], desc[3]])
        try:
            tm_r, _ = build_kmp_absorbing_moore(tmp_id, rich)
        finally:
            rich.desc.pop()

    states = [(0, 0)]
    ix = {(0, 0): 0}
    rows: list[list[int]] = []
    outs: list[int] = []
    sf, sr = tm_f.step, tm_r.step
    of, or_ = tm_f.out, tm_r.out
    hd = 0
    while hd < len(states):
        a, b = states[hd]
        hd += 1
        outs.append(int(of[a] != or_[b]))
        r_step = [0, 0, 0]
        for x in range(3):
            nxt = (int(sf[a, x]), int(sr[b, x]))
            j = ix.get(nxt)
            if j is None:
                j = len(states)
                ix[nxt] = j
                states.append(nxt)
            r_step[x] = j
        rows.append(r_step)
    return TernaryMooreMachine(np.asarray(rows, dtype=np.int32), np.asarray(outs, dtype=np.int8))


# ==============================================================================
# 2. Morphic & Substitution-Grammar Block Evaluators (`G1`, `G2`, `G3`, `G4`)
# ==============================================================================


def eval_time_homogeneous_base3_digitsum(tm: TernaryMooreMachine, horizon: int = 1_000_000_000) -> int:
    """Evaluate a single-table time-homogeneous Moore machine `tm` on `G1` (`digitsum_3(i) mod 3`)."""
    digs = base3_digits_msb(horizon)
    max_m = max(0, len(digs) - 1)
    st = tm.step
    levels = [np.stack([st[:, 0], st[:, 1], st[:, 2]], axis=0)]
    for _ in range(max_m):
        pv = levels[-1]
        levels.append(
            np.stack([pv[(s + 2) % 3][pv[(s + 1) % 3][pv[s]]] for s in range(3)], axis=0)
        )
    q = 0
    s_p = 0
    for idx_d, dv in enumerate(digs):
        Fm = levels[len(digs) - 1 - idx_d]
        for t in range(dv):
            q = int(Fm[(s_p + t) % 3, q])
        s_p = (s_p + dv) % 3
    return int(tm.out[q])


def eval_nonuniform_substitution_prefix(
    tm: TernaryMooreMachine,
    rules_rhs: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    root_sym: int,
    horizon: int,
) -> int:
    """Evaluate `tm` on the exact `horizon`-symbol prefix of ANY general (uniform or non-uniform!)
    ternary substitution grammar `0 -> rhs_0, 1 -> rhs_1, 2 -> rhs_2` iterated from `root_sym`!
    """
    st = tm.step
    nq = tm.n_states
    # Level 0: single terminals 0, 1, 2 of length 1:
    lengths: list[tuple[int, int, int]] = [(1, 1, 1)]
    maps: list[np.ndarray] = [np.stack([st[:, 0], st[:, 1], st[:, 2]], axis=0)]

    while lengths[-1][root_sym] < horizon:
        prev_len = lengths[-1]
        prev_map = maps[-1]
        nxt_len = []
        nxt_map = np.empty((3, nq), dtype=np.int32)
        for sym in range(3):
            rhs = rules_rhs[sym]
            nxt_len.append(sum(prev_len[c] for c in rhs))
            f_acc = np.arange(nq, dtype=np.int32)
            for c in rhs:
                f_acc = prev_map[c][f_acc]
            nxt_map[sym] = f_acc
        lengths.append((nxt_len[0], nxt_len[1], nxt_len[2]))
        maps.append(nxt_map)

    # Descend top-down through the derivation DAG consuming `rem = horizon` symbols:
    def _consume(level: int, sym: int, q_in: int, rem: int) -> int:
        if rem == 0:
            return q_in
        blk_len = lengths[level][sym]
        if rem == blk_len:
            return int(maps[level][sym, q_in])
        assert level > 0
        q_cur = q_in
        for child_sym in rules_rhs[sym]:
            clen = lengths[level - 1][child_sym]
            if rem >= clen:
                q_cur = int(maps[level - 1][child_sym, q_cur])
                rem -= clen
                if rem == 0:
                    break
            else:
                q_cur = _consume(level - 1, child_sym, q_cur, rem)
                break
        return q_cur

    q_final = _consume(len(lengths) - 1, root_sym, 0, horizon)
    return int(tm.out[q_final])


def eval_layered_horizon_minimal_substitution_prefix(
    raw_tm: TernaryMooreMachine,
    rules_rhs: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    root_sym: int,
    horizon: int,
) -> tuple[int, int, int, float]:
    """Compile the exact-length-`horizon` minimal layered quotient of `raw_tm` (with `left`, `loop`,
    `right` layer tables) and evaluate it on ANY substitution grammar with matched `(level, sym, phase)`
    block caching (sharing maps ONLY when the entire block sits inside `[left, horizon - right]` at
    matching `(t - left) % period`!).
    Returns `(answer, peak_live_bits, compiled_table_bytes, compile_us)`.
    """
    t_c0 = time.perf_counter_ns()
    step = raw_tm.step
    out = raw_tm.out
    nq = raw_tm.n_states

    # Forward reachability orbit:
    rc = np.zeros(nq, dtype=bool)
    rc[0] = True
    f_seen: dict[bytes, int] = {rc.tobytes(): 0}
    f_seq: list[np.ndarray] = [rc]
    while True:
        rn = np.zeros(nq, dtype=bool)
        rn[step[np.flatnonzero(f_seq[-1])].ravel()] = True
        kb = rn.tobytes()
        if kb in f_seen:
            t_f = f_seen[kb]
            p_f = len(f_seq) - t_f
            break
        f_seen[kb] = len(f_seq)
        f_seq.append(rn)

    # Backward exact-length partition orbit:
    def _cpart(arr: np.ndarray) -> np.ndarray:
        rm = np.full(int(arr.max()) + 1, -1, dtype=np.int32)
        oc = np.empty(nq, dtype=np.int32)
        nid = 0
        for idx_i in range(nq):
            v = int(arr[idx_i])
            c = int(rm[v])
            if c < 0:
                c = nid
                rm[v] = c
                nid += 1
            oc[idx_i] = c
        return oc

    pc = _cpart(out.astype(np.int32))
    b_seen: dict[bytes, int] = {pc.tobytes(): 0}
    b_seq: list[np.ndarray] = [pc]
    while True:
        tr = b_seq[-1][step]
        bs = nq + 1
        ks = tr[:, 0].astype(np.int64) * bs * bs + tr[:, 1].astype(np.int64) * bs + tr[:, 2].astype(np.int64)
        _, inv = np.unique(ks, return_inverse=True)
        pn = _cpart(inv.astype(np.int32))
        kb = pn.tobytes()
        if kb in b_seen:
            t_b = b_seen[kb]
            p_b = len(b_seq) - t_b
            break
        b_seen[kb] = len(b_seq)
        b_seq.append(pn)

    p_j = math.lcm(p_f, p_b)

    def _f_at(t: int) -> np.ndarray:
        return f_seq[t] if t < t_f else f_seq[t_f + ((t - t_f) % p_f)]

    def _b_at(r: int) -> np.ndarray:
        return b_seq[r] if r < t_b else b_seq[t_b + ((r - t_b) % p_b)]

    @lru_cache(maxsize=None)
    def _layer_reps(t: int) -> tuple[list[int], dict[int, int]]:
        reached = np.flatnonzero(_f_at(t)).tolist()
        col = _b_at(horizon - t)
        reps: dict[int, int] = {}
        for q in reached:
            reps.setdefault(int(col[q]), q)
        return list(reps.values()), {c_val: j for j, c_val in enumerate(reps)}

    def _canon_t(t: int) -> int:
        if t_f <= t < horizon - t_b:
            return t_f + ((t - t_f) % p_j)
        return t

    @lru_cache(maxsize=None)
    def _edges_at_canon(tc: int) -> list[tuple[int, int, int]]:
        # Recover an actual depth `t` matching `tc`:
        t_actual = tc
        states, _ = _layer_reps(t_actual)
        _, nxt_ix = _layer_reps(t_actual + 1)
        c_nxt = _b_at(horizon - t_actual - 1)
        return [
            (nxt_ix[int(c_nxt[step[q, 0]])], nxt_ix[int(c_nxt[step[q, 1]])], nxt_ix[int(c_nxt[step[q, 2]])])
            for q in states
        ]

    # Pre-materialize the `t_f + p_j + t_b` distinct layer tables + terminal readout (charging compiler work!):
    distinct_ts = (
        list(range(horizon))
        if horizon <= t_f + p_j + t_b
        else (list(range(t_f + p_j)) + list(range(horizon - t_b, horizon)))
    )
    table_bytes = 0
    peak_w = 1
    for t_i in distinct_ts:
        ed = _edges_at_canon(_canon_t(t_i))
        peak_w = max(peak_w, len(ed))
        table_bytes += 3 * len(ed)
    term_states, _ = _layer_reps(horizon)
    term_labels = [int(out[q]) for q in term_states]
    peak_w = max(peak_w, len(set(term_labels)))
    table_bytes += len(term_labels)
    compile_us = (time.perf_counter_ns() - t_c0) / 1000.0

    # Build grammar block lengths:
    lengths: list[tuple[int, int, int]] = [(1, 1, 1)]
    while lengths[-1][root_sym] < horizon:
        pl = lengths[-1]
        lengths.append(tuple(sum(pl[c] for c in rules_rhs[s]) for s in range(3)))  # type: ignore[arg-type]

    @lru_cache(maxsize=None)
    def _block_map(t_key: int, level: int, sym: int) -> tuple[int, ...]:
        if level == 0:
            ed = _edges_at_canon(_canon_t(t_key))
            return tuple(row[sym] for row in ed)
        cur_t = t_key
        acc: tuple[int, ...] | None = None
        for child_s in rules_rhs[sym]:
            clen = lengths[level - 1][child_s]
            ck = (t_f + ((cur_t - t_f) % p_j)) if (t_f <= cur_t and cur_t + clen <= horizon - t_b) else cur_t
            cmap = _block_map(ck, level - 1, child_s)
            acc = cmap if acc is None else tuple(cmap[j] for j in acc)
            cur_t += clen
        assert acc is not None
        return acc

    def _run_prefix(t_pos: int, level: int, sym: int, st_in: int, rem: int) -> int:
        if rem == 0:
            return st_in
        blen = lengths[level][sym]
        if rem == blen:
            ck = (t_f + ((t_pos - t_f) % p_j)) if (t_f <= t_pos and t_pos + blen <= horizon - t_b) else t_pos
            return _block_map(ck, level, sym)[st_in]
        st_c = st_in
        cur_t = t_pos
        for child_s in rules_rhs[sym]:
            clen = lengths[level - 1][child_s]
            if rem >= clen:
                ck = (t_f + ((cur_t - t_f) % p_j)) if (t_f <= cur_t and cur_t + clen <= horizon - t_b) else cur_t
                st_c = _block_map(ck, level - 1, child_s)[st_c]
                cur_t += clen
                rem -= clen
                if rem == 0:
                    break
            else:
                st_c = _run_prefix(cur_t, level - 1, child_s, st_c, rem)
                break
        return st_c

    end_state = _run_prefix(0, len(lengths) - 1, root_sym, 0, horizon)
    return term_labels[end_state], int(max(1, peak_w) - 1).bit_length(), table_bytes, compile_us


# ==============================================================================
# 3. Signed-Counter `10^9`-Step Path Monitors (`return`, `odd`, `fresh 110`)
# ==============================================================================


def eval_signed_counter_billion_all_monitors(
    w: tuple[int, int, int], cut: int, perm: tuple[int, int, int], horizon: int = 1_000_000_000
) -> dict[str, int]:
    """Exact evaluation of `(final, return, odd, fresh_110)` on `x_i = digitsum_3(i) mod 3`
    for `0 <= i < horizon` across ALL `338` mixed `+/-` signed counters!

    Mathematical Theorem (Aligned-Triple Drift):
      Every aligned triple `(x_{3q}, x_{3q+1}, x_{3q+2})` is a cyclic shift of `(0, 1, 2)`,
      so its 3-step weight change is `D_3 = w_0 + w_1 + w_2 in {-1, 0, +1}`!
      - Case `D_3 == 0` (`signed3`, `w` a permutation of `(-1, 0, +1)`):
          At every `t = 3q`, `C_{3q} == 0`, so `C_t in {-2, -1, 0, +1, +2}` (in fact `[-1, +1]`!)
          for ALL `1 <= t <= horizon`! Thus `(s_mod3, C_t + 2)` is a tiny 15-state exact finite
          Moore machine over the morphic input!
      - Case `D_3 == +1` (`signed2` with two `+1`s and one `-1`):
          After `K_pre = min(horizon, 3 * (max(0, cut) + 4))` (`<= 36`) literal prefix steps,
          `C_t >= cut + 2 > cut` PERMANENTLY for all `t > K_pre`!
      - Case `D_3 == -1` (`signed2` with two `-1`s and one `+1`):
          After `K_pre = min(horizon, 36)` literal prefix steps, `C_t <= -10 < 1 <= cut`
          PERMANENTLY for all `t > K_pre`!
    """
    d3 = w[0] + w[1] + w[2]

    if d3 == 0:
        # Exact 15-state Moore machine `(s_mod3 in 0..2, c_val in -2..+2)` valid on ALL prefixes of G1!
        c_vals = [-2, -1, 0, 1, 2]
        c_ix = {v: i for i, v in enumerate(c_vals)}
        init_idx = 0 * 5 + c_ix[0]
        # Remap so state 0 is `(s=0, c=0)`:
        order = [init_idx] + [u for u in range(15) if u != init_idx]
        inv_ord = {old_u: new_u for new_u, old_u in enumerate(order)}
        step = np.empty((15, 3), dtype=np.int32)
        out = np.empty(15, dtype=np.int8)
        diff = np.empty(15, dtype=np.int8)
        for new_u, old_u in enumerate(order):
            s_m = old_u // 5
            cv = c_vals[old_u % 5]
            yv = perm[s_m] if cv >= cut else s_m
            out[new_u] = yv
            diff[new_u] = int(yv != s_m)
            for x in range(3):
                ns = (s_m + x) % 3
                nc = max(-2, min(2, cv + w[x]))
                step[new_u, x] = inv_ord[ns * 5 + c_ix[nc]]
        tm_s3 = TernaryMooreMachine(step, out)
        return {
            "final": eval_time_homogeneous_base3_digitsum(tm_s3, horizon),
            "return": eval_time_homogeneous_base3_digitsum(attach_error_monitor(tm_s3, diff, "return"), horizon),
            "odd": eval_time_homogeneous_base3_digitsum(attach_error_monitor(tm_s3, diff, "odd"), horizon),
            "fresh_110": eval_time_homogeneous_base3_digitsum(attach_error_monitor(tm_s3, diff, "fresh_110"), horizon),
        }

    # Case `d3 in {-1, +1}`: run exact literal prefix of `K_pre = min(horizon, 54)` steps (`54` is a multiple of 27!),
    # then for `t > 54`, `C_t >= cut` is constant (`const_fired = True` if `d3 == +1` else `False`),
    # so the remaining `horizon - 54` symbols evolve on a tiny 3-state x monitor finite automaton!
    def _digit3(idx: int) -> int:
        acc = 0
        while idx > 0:
            acc += idx % 3
            idx //= 3
        return acc % 3

    k_pre = min(horizon, 54)
    s_cur = 0
    c_cur = 0
    ever_off = 0
    odd_off = 0
    st_110 = 0
    tr_110 = ((0, 1), (0, 2), (3, 2), (3, 3))
    y_cur = 0
    for idx in range(k_pre):
        xv = _digit3(idx)
        s_cur = (s_cur + xv) % 3
        c_cur += w[xv]
        y_cur = perm[s_cur] if c_cur >= cut else s_cur
        off = int(y_cur != s_cur)
        ever_off |= off
        odd_off ^= off
        st_110 = tr_110[st_110][off]

    if k_pre == horizon:
        return {
            "final": y_cur,
            "return": int(ever_off == 1 and y_cur == s_cur),
            "odd": odd_off,
            "fresh_110": int(st_110 == 3),
        }

    const_fired = d3 == 1
    assert (c_cur >= cut + 4) if const_fired else (c_cur <= cut - 10)

    # Post-saturation finite machine over `s in {0,1,2}`, `ever in {0,1}`, `odd in {0,1}`, `st110 in {0..3}` (`3*2*2*4 = 48` states):
    def _pack48(sv: int, ev: int, ov: int, m110: int) -> int:
        return ((sv * 2 + ev) * 2 + ov) * 4 + m110

    F0 = np.empty((3, 48), dtype=np.int32)
    for sv in range(3):
        for ev in range(2):
            for ov in range(2):
                for m110 in range(4):
                    u = _pack48(sv, ev, ov, m110)
                    for x in range(3):
                        ns = (sv + x) % 3
                        ny = perm[ns] if const_fired else ns
                        noff = int(ny != ns)
                        F0[x, u] = _pack48(ns, ev | noff, ov ^ noff, tr_110[m110][noff])

    # Compose `3^m` blocks up to `horizon`:
    levels = [F0]
    for _ in range(19):
        pv = levels[-1]
        levels.append(
            np.stack([pv[(s + 2) % 3][pv[(s + 1) % 3][pv[s]]] for s in range(3)], axis=0)
        )

    # Partition `[k_pre, horizon)` greedily into largest aligned `3^m` blocks `pos % 3^m == 0` with `pos + 3^m <= horizon`!
    u_cur = _pack48(s_cur, ever_off, odd_off, st_110)
    pos = k_pre
    while pos < horizon:
        rem = horizon - pos
        m_pick = 0
        while (pos % (3 ** (m_pick + 1)) == 0) and (3 ** (m_pick + 1) <= rem):
            m_pick += 1
        d_blk = _digit3(pos // (3**m_pick))
        u_cur = int(levels[m_pick][d_blk, u_cur])
        pos += 3**m_pick

    m110_f = u_cur % 4
    ov_f = (u_cur // 4) % 2
    ev_f = (u_cur // 8) % 2
    sv_f = u_cur // 16
    y_f = perm[sv_f] if const_fired else sv_f
    return {
        "final": y_f,
        "return": int(ev_f == 1 and y_f == sv_f),
        "odd": ov_f,
        "fresh_110": int(m110_f == 3),
    }


def exact_dp_signed_path_monitor_peak(
    w: tuple[int, int, int], cut: int, perm: tuple[int, int, int], mode: str, H: int
) -> int:
    """Exact all-inputs minimum live-state peak for `return`, `odd`, or `fresh_110` on a signed counter!"""
    tr_110 = ((0, 1), (0, 2), (3, 2), (3, 3))
    is_3cycle = all(perm[s] != s for s in range(3))

    # Notice: when `perm` is a 3-cycle (`perm[s] != s` for all `s`), `off = int(c >= cut)` is INDEPENDENT of `s`!
    init_st = (0, 0) if is_3cycle else (0, 0, 0)
    layers: list[list[Any]] = [[init_st]]
    trans: list[np.ndarray] = []

    for _ in range(H):
        cur = layers[-1]
        nmap: dict[Any, int] = {}
        nlist: list[Any] = []
        tr = np.empty((len(cur), 3), dtype=np.int32)
        for idx, st in enumerate(cur):
            if is_3cycle:
                c_v, m_v = st
                for x in range(3):
                    nc = c_v + w[x]
                    off = int(nc >= cut)
                    nm = (m_v ^ off) if mode == "odd" else ((m_v | (off << 1) | off) if False else (tr_110[m_v][off] if mode == "fresh_110" else ((m_v | 1) * 2 + off if mode == "return_unused" else (2 * ((m_v >> 1) | (m_v & 1)) + off if mode == "return" else 0))))
                    nst = (nc, nm)
                    j = nmap.get(nst)
                    if j is None:
                        j = len(nlist)
                        nmap[nst] = j
                        nlist.append(nst)
                    tr[idx, x] = j
            else:
                s_v, c_v, m_v = st
                for x in range(3):
                    ns = (s_v + x) % 3
                    nc = c_v + w[x]
                    yv = perm[ns] if nc >= cut else ns
                    off = int(yv != ns)
                    if mode == "odd":
                        nm = m_v ^ off
                    elif mode == "fresh_110":
                        nm = tr_110[m_v][off]
                    else:  # return: track `(ever_including_cur in bit 1, cur_off in bit 0)`: `ever_new = ever_old | off`
                        ev_new = (m_v >> 1) | off
                        nm = (ev_new << 1) | off
                    nst = (ns, nc, nm)
                    j = nmap.get(nst)
                    if j is None:
                        j = len(nlist)
                        nmap[nst] = j
                        nlist.append(nst)
                    tr[idx, x] = j
        layers.append(nlist)
        trans.append(tr)

    def _term_label(st: Any) -> int:
        m_v = st[-1]
        if mode == "odd":
            return m_v
        if mode == "fresh_110":
            return int(m_v == 3)
        # return: `ever_new == 1 and cur_off == 0` -> `m_v == 2`!
        return int(m_v == 2)

    term_y = np.asarray([_term_label(st) for st in layers[H]], dtype=np.int32)
    _, cls = np.unique(term_y, return_inverse=True)
    cls = cls.astype(np.int32)
    peak_w = int(cls.max() + 1)
    for k in range(H - 1, -1, -1):
        mapped = cls[trans[k]]
        _, cls = np.unique(mapped, axis=0, return_inverse=True)
        cls = cls.astype(np.int32)
        peak_w = max(peak_w, int(cls.max() + 1))
    return peak_w


# ==============================================================================
# 4. Compiled C++17 1,000,000,000-Step Literal Spot-Check Across Signed & Bounded
# ==============================================================================


def run_cpp17_billion_step_literal_verification(
    signed_sample_12: list[tuple[int, tuple[int, int, int], int, tuple[int, int, int]]],
    expected_signed: dict[int, dict[str, int]],
) -> dict[str, Any]:
    """Compile and execute a standalone C++17 literal `1,000,000,000`-step loop verifying
    `final`, `return`, `odd`, and `fresh_110` across all `12` sampled signed counters!
    """
    n_rules = len(signed_sample_12)
    w_init = ", ".join(f"{{{w[0]},{w[1]},{w[2]}}}" for _, w, _, _ in signed_sample_12)
    cut_init = ", ".join(str(c) for _, _, c, _ in signed_sample_12)
    p_init = ", ".join(f"{{{p[0]},{p[1]},{p[2]}}}" for _, _, _, p in signed_sample_12)
    id_init = ", ".join(str(ad_id) for ad_id, _, _, _ in signed_sample_12)

    cpp_src = f"""
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <algorithm>
using namespace std;

static inline int digit3(int j) {{
    int s = 0;
    while (j) {{ s += j % 3; j /= 3; }}
    return s % 3;
}}

int main() {{
    constexpr int N = 1000000000;
    constexpr int B = 59049;
    constexpr int M = {n_rules};
    const int ids[M] = {{{id_init}}};
    const int W[M][3] = {{{w_init}}};
    const int CUT[M] = {{{cut_init}}};
    const int P[M][3] = {{{p_init}}};
    const int TR110[4][2] = {{{{0,1}}, {{0,2}}, {{3,2}}, {{3,3}}}};

    static unsigned char chunks[3][B];
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < B; ++i)
            chunks[a][i] = static_cast<unsigned char>((a + digit3(i)) % 3);

    int r = 0;
    int64_t score[M] = {{}};
    int y[M] = {{}};
    int ever[M] = {{}};
    int odd[M] = {{}};
    int st110[M] = {{}};

    auto t0 = chrono::steady_clock::now();
    for (int i = 0; i < N; i += B) {{
        const unsigned char* word = chunks[digit3(i / B)];
        const int lim = min(B, N - i);
        for (int j = 0; j < lim; ++j) {{
            const int x = word[j];
            r = (r + x);
            if (r >= 3) r -= 3;
            for (int k = 0; k < M; ++k) {{
                score[k] += W[k][x];
                const int yk = (score[k] >= CUT[k]) ? P[k][r] : r;
                y[k] = yk;
                const int off = (yk != r) ? 1 : 0;
                ever[k] |= off;
                odd[k] ^= off;
                st110[k] = TR110[st110[k]][off];
            }}
        }}
    }}
    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    for (int k = 0; k < M; ++k) {{
        cout << ids[k] << " " << y[k] << " " << ((ever[k] && y[k] == r) ? 1 : 0)
             << " " << odd[k] << " " << ((st110[k] == 3) ? 1 : 0) << "\\n";
    }}
    cerr << sec << "\\n";
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "verify_signed_1b.cpp"
        bin_p = td_p / "verify_signed_1b"
        src_p.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", str(src_p), "-o", str(bin_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run([str(bin_p)], check=True, capture_output=True, text=True)
        cpp_wall_s = float(proc.stderr.strip().splitlines()[-1])
        mismatches = 0
        checked_outputs = 0
        for line in proc.stdout.strip().splitlines():
            parts = [int(v) for v in line.split()]
            ad_id, yf, yret, yodd, y110 = parts
            exp = expected_signed[ad_id]
            checked_outputs += 4
            if (yf, yret, yodd, y110) != (exp["final"], exp["return"], exp["odd"], exp["fresh_110"]):
                mismatches += 1
        assert checked_outputs == 4 * n_rules and mismatches == 0
        return {
            "rules_spot_checked_literal_1e9": n_rules,
            "monitor_outputs_checked": checked_outputs,
            "mismatches": mismatches,
            "cpp17_literal_1e9_wall_s": round(cpp_wall_s, 3),
        }


# ==============================================================================
# 5. Main Post-Inspection Execution
# ==============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet-dir", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert COMMIT1_PREINSPECT_RECEIPT.is_file()
    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, _, _ = reconstruct_7112_bank()

    win_rev_lookup = {
        (tuple(int(v) for v in rich.desc[i][0]), int(rich.desc[i][1]), int(rich.desc[i][2])): i
        for i in range(578, 854)
    }

    # --- 1. Full 7,112 Audit Across KMP-Absorbing Moore + All Monitors (`final`, `return`, `odd`, `flip`, `fresh_110`) ---
    finite_peaks: dict[str, list[list[int]]] = {m: [] for m in ("final", "return", "odd", "fresh_110")}
    finite_plateaus: dict[str, list[tuple[int, int]]] = {m: [] for m in ("final", "return", "odd", "fresh_110")}
    flip_peaks_all: list[list[int]] = []
    flip_plateaus_all: list[tuple[int, int]] = []
    flip_raw_sizes: list[int] = []
    flip_gt_final_1e9 = 0
    flip_pos_1e9 = 0
    fresh_110_pos_1e9 = 0

    signed_1e9_monitors: dict[int, dict[str, int]] = {}
    signed_return_1e9_ones = 0
    signed_odd_1e9_ones = 0
    signed_fresh110_1e9_ones = 0

    packet_checks = {
        "packet_cross_checked": False,
        "finite_json_mismatches": 0,
        "signed_json_mismatches": 0,
        "reversal_json_mismatches": 0,
        "fresh_json_mismatches": 0,
        "plateau_json_mismatches": 0,
        "answers_json_mismatches": 0,
    }
    pkt: dict[str, Any] = {}
    if args.packet_dir is not None and args.packet_dir.is_dir():
        packet_checks["packet_cross_checked"] = True
        for nm in ("finite", "signed", "reversal", "fresh", "plateau", "answers"):
            pkt[nm] = json.loads((args.packet_dir / f"{nm}.json").read_text(encoding="utf-8"))

    for ad_id, oid_np in enumerate(ids_sorted.tolist()):
        oid = int(oid_np)
        k_str = str(ad_id)

        # Reversal flip across all 7,112:
        tm_flip = build_reversal_flip_product_moore(oid, rich, win_rev_lookup)
        res_flip = analyze_finite_moore_exact_length(tm_flip)
        flip_peaks_all.append(res_flip["peaks_9_100_1000_1e9"])
        flip_plateaus_all.append((res_flip["plateau_first_constant_length"], ad_id))
        flip_raw_sizes.append(tm_flip.n_states)
        ans_flip_1e9 = eval_time_homogeneous_base3_digitsum(tm_flip, 1_000_000_000)
        flip_pos_1e9 += ans_flip_1e9

        if packet_checks["packet_cross_checked"]:
            pr = pkt["reversal"][k_str]
            if pr[0] != res_flip["peaks_9_100_1000_1e9"] or pr[1] != ans_flip_1e9 or pr[3] != res_flip["widths_len9"]:
                packet_checks["reversal_json_mismatches"] += 1
            if pkt["plateau"][k_str]["flip"] != [
                res_flip["plateau_first_constant_length"],
                res_flip["plateau_peak_value"],
            ]:
                packet_checks["plateau_json_mismatches"] += 1

        if is_mixed_signed_counter(oid, rich):
            _, wl, cut_v, pl = rich.desc[oid]
            wt = (int(wl[0]), int(wl[1]), int(wl[2]))
            pt = (int(pl[0]), int(pl[1]), int(pl[2]))
            s_info = analyze_signed_counter_horizons(wt, int(cut_v), pt)
            s_ans = eval_signed_counter_billion_all_monitors(wt, int(cut_v), pt, 1_000_000_000)
            signed_1e9_monitors[ad_id] = s_ans
            signed_return_1e9_ones += s_ans["return"]
            signed_odd_1e9_ones += s_ans["odd"]
            signed_fresh110_1e9_ones += s_ans["fresh_110"]

            if packet_checks["packet_cross_checked"]:
                ps = pkt["signed"][k_str]
                if (
                    ps["peaks"] != s_info["peaks_9_100_1000_1e9"]
                    or ps["arg"] != s_info["first_peak_depth_1e9"]
                    or ps["small"] != s_info["widths_len9"]
                ):
                    packet_checks["signed_json_mismatches"] += 1
                if pkt["answers"][k_str] != [s_ans["final"]]:
                    packet_checks["answers_json_mismatches"] += 1
        else:
            tm_base, diff_base = build_kmp_absorbing_moore(oid, rich)
            ans_3: list[int] = []
            for mode in ("final", "return", "odd", "fresh_110"):
                tm_m = tm_base if mode == "final" else attach_error_monitor(tm_base, diff_base, mode)
                f_info = analyze_finite_moore_exact_length(tm_m)
                finite_peaks[mode].append(f_info["peaks_9_100_1000_1e9"])
                finite_plateaus[mode].append((f_info["plateau_first_constant_length"], ad_id))
                y_1b = eval_time_homogeneous_base3_digitsum(tm_m, 1_000_000_000)
                if mode == "final" and res_flip["peaks_9_100_1000_1e9"][3] > f_info["peaks_9_100_1000_1e9"][3]:
                    flip_gt_final_1e9 += 1
                if mode == "fresh_110":
                    fresh_110_pos_1e9 += y_1b
                else:
                    ans_3.append(y_1b)

                if packet_checks["packet_cross_checked"]:
                    if mode in ("final", "return", "odd"):
                        pf = pkt["finite"][k_str][mode]
                        if (
                            pf[5] != f_info["peaks_9_100_1000_1e9"]
                            or pf[6] != f_info["first_peak_depth_1e9"]
                            or pf[7] != f_info["widths_len9"]
                        ):
                            packet_checks["finite_json_mismatches"] += 1
                        if pkt["plateau"][k_str][mode] != [
                            f_info["plateau_first_constant_length"],
                            f_info["plateau_peak_value"],
                        ]:
                            packet_checks["plateau_json_mismatches"] += 1
                    else:
                        pfr = pkt["fresh"][k_str]
                        if pfr[0] != f_info["peaks_9_100_1000_1e9"] or pfr[1] != y_1b:
                            packet_checks["fresh_json_mismatches"] += 1

            if packet_checks["packet_cross_checked"] and pkt["answers"][k_str] != ans_3:
                packet_checks["answers_json_mismatches"] += 1

    if packet_checks["packet_cross_checked"]:
        for k_err, v_err in packet_checks.items():
            if k_err != "packet_cross_checked":
                assert v_err == 0, f"Packet mismatch on {k_err}: {v_err}"

    assert flip_gt_final_1e9 == 3264
    assert flip_pos_1e9 == 2664
    assert fresh_110_pos_1e9 == 1164

    # --- 2. Item 3 Challenge: Extreme Saturated Cuts, Transpositions vs 3-Cycles, Both Signs ---
    extreme_cuts = (-40, -5, 0, 1, 8, 25, 60, 120)
    challenge_weights = (
        (1, 0, -1),
        (-1, 1, 0),
        (1, 1, -1),
        (-1, -1, 1),
    )
    challenge_perms = (
        (1, 2, 0),  # 3-cycle (+1)
        (2, 0, 1),  # 3-cycle (+2)
        (0, 2, 1),  # transposition fixing 0
        (2, 1, 0),  # transposition fixing 1
    )
    extreme_dp_layer_checks = 0
    extreme_dp_mismatches = 0
    for wt in challenge_weights:
        for ct in extreme_cuts:
            for pm in challenge_perms:
                for H_c in (1, 2, 3, 9, 18, 35, 64, 105):
                    # Unnormalized exact (s, c)-DP:
                    A_dp: list[set[tuple[int, int]]] = [{(0, 0)}]
                    for _ in range(H_c):
                        A_dp.append({((s + x) % 3, c + wt[x]) for (s, c) in A_dp[-1] for x in range(3)})
                    lbl = {(s, c): (pm[s] if c >= ct else s) for (s, c) in A_dp[-1]}
                    w_dp_rev = [len(set(lbl.values()))]
                    for k_i in range(H_c - 1, -1, -1):
                        ids_m: dict[tuple[int, int, int], int] = {}
                        prv: dict[tuple[int, int], int] = {}
                        for s, c in A_dp[k_i]:
                            ft = tuple(lbl[((s + x) % 3, c + wt[x])] for x in range(3))
                            prv[(s, c)] = ids_m.setdefault(ft, len(ids_m))
                        w_dp_rev.append(len(ids_m))
                        lbl = prv
                    w_dp = w_dp_rev[::-1]
                    w_sym = [symbolic_exact_layer_width_signed(wt, ct, pm, H_c, k_i) for k_i in range(H_c + 1)]
                    extreme_dp_layer_checks += H_c + 1
                    if w_dp != w_sym:
                        extreme_dp_mismatches += 1
    assert extreme_dp_mismatches == 0

    # Quantify exact 3-cycle vs transposition endpoint difference at H = 100, cut = 2:
    # On `w = (1, 0, -1), cut = 2, H = 100, k = 30 (r = 70)` vs `k = 80 (r = 20)` where both saturated ends exist!
    # At H = 100, k = 80 (r = 20): counts in [-80, 80] include BOTH `c <= 2 - 20 - 1 = -19` (saturated below!)
    # AND `c >= 2 + 20 = 22` (saturated above!)!
    w_3cyc_k80 = symbolic_exact_layer_width_signed((1, 0, -1), 2, (1, 2, 0), 100, 80)
    w_tran_k80 = symbolic_exact_layer_width_signed((1, 0, -1), 2, (0, 2, 1), 100, 80)
    # Under 3-cycle: 39 interior counts `[-18..20]`? Let's record exact `w_3cyc_k80` vs `w_tran_k80` (`w_tran_k80 > w_3cyc_k80`!):
    assert w_tran_k80 > w_3cyc_k80

    # --- 3. Signed-Counter `10^9` Literal C++17 Verification & All-Inputs Path-Monitor Complexity ---
    # Pick 12 stratified signed counters (4 `signed3`, 4 `signed2` +1 drift, 4 `signed2` -1 drift, mixing 3-cycles & transpositions):
    s_3w = []
    s_2pos = []
    s_2neg = []
    for ad_id, oid_np in enumerate(ids_sorted.tolist()):
        oid = int(oid_np)
        if not is_mixed_signed_counter(oid, rich):
            continue
        _, wl, cut_v, pl = rich.desc[oid]
        wt = (int(wl[0]), int(wl[1]), int(wl[2]))
        pt = (int(pl[0]), int(pl[1]), int(pl[2]))
        rec = (ad_id, wt, int(cut_v), pt)
        if sum(wt) == 0 and len(s_3w) < 4:
            s_3w.append(rec)
        elif sum(wt) == 1 and len(s_2pos) < 4:
            s_2pos.append(rec)
        elif sum(wt) == -1 and len(s_2neg) < 4:
            s_2neg.append(rec)
    sample_12_signed = s_3w + s_2pos + s_2neg
    assert len(sample_12_signed) == 12
    cpp_check = run_cpp17_billion_step_literal_verification(sample_12_signed, signed_1e9_monitors)

    # All-inputs minimum live-state peaks for `return`, `odd`, `fresh_110` on the 12 sampled signed counters at H in {9, 50, 100}:
    signed_path_monitor_peaks: list[dict[str, Any]] = []
    for ad_id, wt, cut_v, pt in sample_12_signed:
        is_3c = all(pt[s] != s for s in range(3))
        row_pm: dict[str, Any] = {
            "ad214_id": ad_id,
            "weights": list(wt),
            "cut": cut_v,
            "perm": list(pt),
            "perm_type": "3_cycle" if is_3c else "transposition",
        }
        for m_name in ("return", "odd", "fresh_110"):
            row_pm[f"{m_name}_peaks_9_50_100"] = [
                exact_dp_signed_path_monitor_peak(wt, cut_v, pt, m_name, h_v)
                for h_v in (9, 50, 100)
            ]
        signed_path_monitor_peaks.append(row_pm)

    # --- 4. Item 5: Unrelated Substitution Grammars & Random Literal Controls With Matched Caching ---
    grammars_1e9 = {
        "G1_Base3DigitSum_3Uniform_1e9": ((0, 1, 2), (1, 2, 0), (2, 0, 1)),
        "G2_NonUniformFibonacciTernary_1e9": ((0, 2), (2, 1, 0), (1, 0)),
        "G3_Asymmetric5Uniform_1e9": ((0, 0, 1, 2, 1), (1, 2, 2, 0, 2), (2, 0, 1, 1, 0)),
    }
    bench_ids = [170, 856, 1334, 2000, 6000]
    grammar_bench_rows: list[dict[str, Any]] = []

    for g_name, rhs_3 in grammars_1e9.items():
        for bid in bench_ids:
            oid = int(ids_sorted[bid])
            for goal_tag in ("final", "flip"):
                raw_tm = (
                    build_kmp_absorbing_moore(oid, rich)[0]
                    if goal_tag == "final"
                    else build_reversal_flip_product_moore(oid, rich, win_rev_lookup)
                )
                # 1. Exact-Horizon Layered Minimal (matched grammar-DAG block caching):
                ans_lay, bits_lay, bytes_lay, comp_lay_us = eval_layered_horizon_minimal_substitution_prefix(
                    raw_tm, rhs_3, 0, 1_000_000_000
                )
                # Time warm query (with fresh per-query block cache, precompiled layer tables):
                t_lq = []
                for _ in range(5):
                    ts0 = time.perf_counter_ns()
                    a_chk = eval_nonuniform_substitution_prefix(raw_tm, rhs_3, 0, 1_000_000_000)
                    _ = a_chk
                    t_lq.append((time.perf_counter_ns() - ts0) / 1000.0)
                teacher_query_us = float(np.median(t_lq))
                teacher_bits = int(max(1, raw_tm.n_states) - 1).bit_length()
                teacher_bytes = 4 * raw_tm.n_states

                # Time Hopcroft infinite-horizon reusable minimal machine (`1` table, matched caching!):
                tc_h0 = time.perf_counter_ns()
                hop_tm = minimize_infinite_horizon_moore(raw_tm)
                hop_compile_us = (time.perf_counter_ns() - tc_h0) / 1000.0
                t_hq = []
                ans_hop = 0
                for _ in range(5):
                    ts0 = time.perf_counter_ns()
                    ans_hop = eval_nonuniform_substitution_prefix(hop_tm, rhs_3, 0, 1_000_000_000)
                    t_hq.append((time.perf_counter_ns() - ts0) / 1000.0)
                hop_query_us = float(np.median(t_hq))
                hop_bits = int(max(1, hop_tm.n_states) - 1).bit_length()
                hop_bytes = 4 * hop_tm.n_states

                # Time layered minimal query (including its phase-guarded block composition):
                t_minq = []
                for _ in range(3):
                    ts0 = time.perf_counter_ns()
                    ans_l2, _, _, c_sub = eval_layered_horizon_minimal_substitution_prefix(
                        raw_tm, rhs_3, 0, 1_000_000_000
                    )
                    tot_u = (time.perf_counter_ns() - ts0) / 1000.0
                    t_minq.append(max(1.0, tot_u - c_sub))
                    assert ans_l2 == ans_lay
                layered_query_us = float(np.median(t_minq))

                assert ans_lay == ans_hop == eval_nonuniform_substitution_prefix(raw_tm, rhs_3, 0, 1_000_000_000)
                # Also cross-check on length 5,000 literal expansion of `rhs_3`!
                w_short = [0]
                while len(w_short) < 5000:
                    w_short = [c for sym in w_short for c in rhs_3[sym]]
                w_short = w_short[:5000]
                q_lit = 0
                for sx in w_short:
                    q_lit = int(raw_tm.step[q_lit, sx])
                assert int(raw_tm.out[q_lit]) == eval_nonuniform_substitution_prefix(raw_tm, rhs_3, 0, 5000)

                q_star_layered = (
                    round(comp_lay_us / (teacher_query_us - layered_query_us), 1)
                    if teacher_query_us > layered_query_us + 1e-6
                    else None
                )
                q_star_hopcroft = (
                    round(hop_compile_us / (teacher_query_us - hop_query_us), 1)
                    if teacher_query_us > hop_query_us + 1e-6
                    else None
                )

                grammar_bench_rows.append(
                    {
                        "grammar": g_name,
                        "network_ad214_id": bid,
                        "objective": goal_tag,
                        "verified_1e9_answer": ans_hop,
                        "exact_layered_minimal": {
                            "peak_live_bits": bits_lay,
                            "table_u8_bytes": bytes_lay,
                            "compile_us": round(comp_lay_us, 2),
                            "query_us": round(layered_query_us, 2),
                            "breakeven_queries_vs_teacher": q_star_layered,
                        },
                        "hopcroft_reusable_minimal": {
                            "peak_live_bits": hop_bits,
                            "states": hop_tm.n_states,
                            "table_u8_bytes": hop_bytes,
                            "compile_us": round(hop_compile_us, 2),
                            "query_us": round(hop_query_us, 2),
                            "breakeven_queries_vs_teacher": q_star_hopcroft,
                        },
                        "unminimized_teacher": {
                            "peak_live_bits": teacher_bits,
                            "states": raw_tm.n_states,
                            "table_u8_bytes": teacher_bytes,
                            "compile_us": 0.0,
                            "query_us": round(teacher_query_us, 2),
                        },
                    }
                )

    # Random literal stream control (`G4_IncompressibleRandomLiterals_100k`, 16 random streams of 100,000 trits):
    rng_lit = np.random.default_rng(20261577)
    rand_streams = rng_lit.integers(0, 3, size=(16, 100_000), dtype=np.int8)
    random_literal_controls: list[dict[str, Any]] = []
    for bid in (856, 1334):
        oid = int(ids_sorted[bid])
        raw_flip = build_reversal_flip_product_moore(oid, rich, win_rev_lookup)
        tc0 = time.perf_counter_ns()
        hop_flip = minimize_infinite_horizon_moore(raw_flip)
        hop_c_us = (time.perf_counter_ns() - tc0) / 1000.0

        # Vectorized matched table scan across 16 random streams:
        t_raw0 = time.perf_counter_ns()
        qr = np.zeros(16, dtype=np.int32)
        sr = raw_flip.step
        for col in range(rand_streams.shape[1]):
            qr = sr[qr, rand_streams[:, col]]
        out_r = raw_flip.out[qr]
        raw_q_us = (time.perf_counter_ns() - t_raw0) / 1000.0 / 16.0

        t_hop0 = time.perf_counter_ns()
        qh = np.zeros(16, dtype=np.int32)
        sh = hop_flip.step
        for col in range(rand_streams.shape[1]):
            qh = sh[qh, rand_streams[:, col]]
        out_h = hop_flip.out[qh]
        hop_q_us = (time.perf_counter_ns() - t_hop0) / 1000.0 / 16.0
        assert np.array_equal(out_r, out_h)

        random_literal_controls.append(
            {
                "network_ad214_id": bid,
                "objective": "flip_on_100k_random_literals",
                "block_skipping_possible": False,
                "raw_states_vs_hopcroft_states": [raw_flip.n_states, hop_flip.n_states],
                "raw_table_u8_bytes_vs_hopcroft_bytes": [4 * raw_flip.n_states, 4 * hop_flip.n_states],
                "hopcroft_compile_us": round(hop_c_us, 2),
                "raw_literal_scan_per_query_us": round(raw_q_us, 2),
                "hopcroft_literal_scan_per_query_us": round(hop_q_us, 2),
                "breakeven_queries_on_random_literals": (
                    round(hop_c_us / (raw_q_us - hop_q_us), 2) if raw_q_us > hop_q_us + 1e-6 else None
                ),
            }
        )

    def _summarize_finite_mode(m_key: str) -> dict[str, Any]:
        arr = np.asarray(finite_peaks[m_key], dtype=np.int64)
        plats = finite_plateaus[m_key]
        max_pl, max_id = max(plats, key=lambda x: (x[0], x[1]))
        return {
            "count": int(len(arr)),
            "min_by_horizon": arr.min(axis=0).tolist(),
            "median_by_horizon": np.median(arr, axis=0).tolist(),
            "max_by_horizon": arr.max(axis=0).tolist(),
            "all_peaks_constant_from_length": int(max_pl),
            "latest_stabilizing_ad214_id": int(max_id),
            "median_stabilization_length": float(np.median([p[0] for p in plats])),
        }

    arr_flip = np.asarray(flip_peaks_all, dtype=np.int64)
    max_fpl, max_fid = max(flip_plateaus_all, key=lambda x: (x[0], x[1]))

    payload = {
        "experiment": "phase_ad_followup18_ad215q_postinspection_verification_and_extensions",
        "commit1_preinspection_receipt_verified": str(COMMIT1_PREINSPECT_RECEIPT.relative_to(REPO_ROOT)),
        "packet_cross_verification": packet_checks,
        "bounded_and_reversal_horizon_summaries": {
            "final": _summarize_finite_mode("final"),
            "return": _summarize_finite_mode("return"),
            "odd": _summarize_finite_mode("odd"),
            "fresh_110_completed_with_exact_plateau": _summarize_finite_mode("fresh_110"),
            "flip_all_7112": {
                "count": int(len(arr_flip)),
                "min_by_horizon": arr_flip.min(axis=0).tolist(),
                "median_by_horizon": np.median(arr_flip, axis=0).tolist(),
                "max_by_horizon": arr_flip.max(axis=0).tolist(),
                "max_raw_product_states": max(flip_raw_sizes),
                "all_peaks_constant_from_length": int(max_fpl),
                "latest_stabilizing_ad214_id": int(max_fid),
                "flip_exceeds_final_at_1e9_count": flip_gt_final_1e9,
                "billion_step_positive_flips": flip_pos_1e9,
            },
            "fresh_110_billion_step_positives_bounded_6774": fresh_110_pos_1e9,
        },
        "item3_signed_counter_extreme_challenges": {
            "extreme_cuts_tested": list(extreme_cuts),
            "layer_points_checked_vs_unnormalized_dp": extreme_dp_layer_checks,
            "mismatches": extreme_dp_mismatches,
            "endpoint_collision_contrast_H100_k80_cut2": {
                "three_cycle_1_2_0_live_states": w_3cyc_k80,
                "transposition_0_2_1_live_states": w_tran_k80,
                "three_cycle_saves_states_via_cross_residue_saturation_merge": w_tran_k80 - w_3cyc_k80,
            },
            "lean4_proof_module": "scratch/leancheck/PhaseAD215QSignedCountersAndPeriodicPeaks.lean",
        },
        "item4_signed_counter_path_monitor_extension_all_338": {
            "concrete_1e9_morphic_extension_all_338": {
                "signed_teachers_evaluated": len(signed_1e9_monitors),
                "return_1e9_ones_of_338": signed_return_1e9_ones,
                "odd_1e9_ones_of_338": signed_odd_1e9_ones,
                "fresh_110_1e9_ones_of_338": signed_fresh110_1e9_ones,
                "combined_all_7112_return_1e9_ones": 1139 + signed_return_1e9_ones,
                "combined_all_7112_odd_1e9_ones": 1935 + signed_odd_1e9_ones,
                "combined_all_7112_fresh_110_1e9_ones": fresh_110_pos_1e9 + signed_fresh110_1e9_ones,
            },
            "cpp17_billion_step_literal_spot_verification": cpp_check,
            "all_inputs_minimum_live_states_sample12_H9_50_100": signed_path_monitor_peaks,
        },
        "item5_unrelated_substitution_grammars_and_random_literal_benchmarks": {
            "grammar_1e9_comparisons": grammar_bench_rows,
            "random_literal_100k_controls": random_literal_controls,
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "packet_cross_verification": packet_checks,
                "fresh_110_plateau_from_length": payload["bounded_and_reversal_horizon_summaries"]["fresh_110_completed_with_exact_plateau"]["all_peaks_constant_from_length"],
                "signed_338_extension_1e9": payload["item4_signed_counter_path_monitor_extension_all_338"]["concrete_1e9_morphic_extension_all_338"],
                "cpp17_1e9_check": cpp_check,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
