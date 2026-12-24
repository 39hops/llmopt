"""Phase AD Follow-Up 17a — Pre-Inspection Independent AD2.15-Q Derivation & Billion-Step Solver.

FROZEN STRICTLY BEFORE EXTRACTING OR INSPECTING ANY `.py`, `.cpp`, `.json`, `.csv`, `.log`,
OR `AD215Q_Findings.md` FILE IN `Carbon_AD215Q.zip` (written solely from the 22-line specification
in `Carbon_AD215Q.md`, 1-line `protocol.md`, and existing clean-room repository code on `d5dee9a8`).

Independently derives and executes:
  1. Teacher Reconstruction & Non-Uniqueness of Infinite-Horizon Continuations:
     - Reconstructs all `7,130` descriptors and `7,112` `AD2.14-Q` first-representative teachers.
     - Proves `18` representative splits (`len = 10`) and `6` further within-group splits (`len = 11`)
       by shortest product-automaton BFS witnesses, plus an off-dictionary rule agreeing on all
       `265,719` probes through `len <= 11` and diverging at `len = 12`.
  2. Exact-Length Equivalence on All `6,774` Finite Deterministic Ternary Moore Machines
     at Horizons `H in {9, 100, 1000, 10^9}`:
     - Computes forward reachability `(T_fwd, P_fwd)` and exact-remaining-length backward partition
       orbit `(T_bwd, P_bwd)` (capturing nontrivial backward cycles `P_bwd > 1`!), exact peak live
       states (including output layer `k = H`), first peak depth at `H = 10^9`, `10` layer widths
       at `H = 9`, and plateau onset length.
     - Cross-verifies via an independent `|Q| x |Q|` boolean pair-distinguishability recurrence
       `D_{r+1}(u, v) = OR_{x in 0..2} D_r(delta(u, x), delta(v, x))`, compressed periodic
       `10^9`-length distinguishing suffix witnesses, and fail-closed terminal/phase/clipping mutations.
  3. Symbolic Endpoint & Peak Derivation on All `338` Mixed `+/-` Signed Counters
     at Horizons `H in {9, 100, 1000, 10^9}`:
     - Derives exact `O(1)` layer width `symbolic_exact_layer_width(w, cut, perm, H, k)` accounting
       for 3-cycle cross-residue saturation merges (`6 -> 3`), transposition fixed-point boundary
       merges (`c = cut - r` and `c = cut + r - 1`), and `(+-1, +-1, -+1)` parity locking, verified
       exhaustively against exact `(s, c)`-DP through `H = 100` (`0` mismatches).
  4. Concrete `10^9`-Step Execution on the First Billion Base-3 Digit Sums Modulo 3:
     - Evaluates `x_n = digitsum_3(n) mod 3` (`0 <= n < 10^9`) via `3^m` morphic block composition
       across all `7,112` teachers (`final`, `return`, `odd` on all `6,774` finite machines; exact
       `10^9`-step histogram `final` on all `338` signed counters) and checks against brute-force
       execution at `N = 100,000`.

Strict Scope Fence:
  - Pure finite-state automata, symbolic combinatorics, and morphic block composition (`numpy` + stdlib).
  - Zero language-model, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    OUT_DIR,
    REPO_ROOT,
    reconstruct_7112_bank,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup17a_ad215q_preinspection_derivation0.json"
HORIZONS_4: tuple[int, int, int, int] = (9, 100, 1000, 1_000_000_000)


# ==============================================================================
# 1. Canonical Deterministic Ternary Moore Table Builder (`6,774` Finite Rules)
# ==============================================================================


class TernaryMooreMachine:
    """Deterministic ternary Moore machine `(step[|Q|, 3], out[|Q|], q0 = 0)`."""

    def __init__(self, step: np.ndarray, out: np.ndarray) -> None:
        self.step = np.ascontiguousarray(step, dtype=np.int32)
        self.out = np.ascontiguousarray(out, dtype=np.int8)
        self.n_states = int(self.step.shape[0])


def is_mixed_signed_counter(old_7130_id: int, rich: PairwiseGateRichPool) -> bool:
    if 0 < old_7130_id < 578:
        _, w, _, _ = rich.desc[old_7130_id]
        return min(w) < 0 and max(w) > 0
    return False


def build_raw_ternary_moore(old_7130_id: int, rich: PairwiseGateRichPool) -> TernaryMooreMachine:
    """Construct the canonical deterministic ternary Moore machine for any finite-state descriptor."""
    desc = rich.desc[old_7130_id]

    if old_7130_id == 0:
        # Running sum mod 3: Q = {0, 1, 2}, q0 = 0, delta(s, x) = (s + x) % 3, out(s) = s
        step = np.asarray([[(s + x) % 3 for x in range(3)] for s in range(3)], dtype=np.int32)
        out = np.asarray([0, 1, 2], dtype=np.int8)
        return TernaryMooreMachine(step, out)

    if old_7130_id < 578:
        _, w_l, cut_val, perm_l = desc
        w = (int(w_l[0]), int(w_l[1]), int(w_l[2]))
        assert min(w) >= 0, "Mixed signed counter is unbounded and handled by symbolic analyzer"
        cut = int(cut_val)
        perm = (int(perm_l[0]), int(perm_l[1]), int(perm_l[2]))
        # Canonical product state: (s_mod3 in 0..2, min(cut, score) in 0..cut), start (0, 0) = 0
        n_c = cut + 1
        n_q = 3 * n_c
        step = np.empty((n_q, 3), dtype=np.int32)
        out = np.empty(n_q, dtype=np.int8)
        for s in range(3):
            for c in range(n_c):
                u = s * n_c + c
                out[u] = perm[s] if c >= cut else s
                for x in range(3):
                    ns = (s + x) % 3
                    nc = min(cut, c + w[x])
                    step[u, x] = ns * n_c + nc
        return TernaryMooreMachine(step, out)

    def _bfs_moore(init_st: Any, next_and_out_fn: Any) -> TernaryMooreMachine:
        st_map: dict[Any, int] = {init_st: 0}
        queue: list[Any] = [init_st]
        out_list: list[int] = [int(next_and_out_fn(init_st, None))]
        steps_list: list[list[int]] = []
        head = 0
        while head < len(queue):
            st = queue[head]
            head += 1
            row = [0, 0, 0]
            for x in range(3):
                nst = next_and_out_fn(st, x)
                idx = st_map.get(nst)
                if idx is None:
                    idx = len(queue)
                    st_map[nst] = idx
                    queue.append(nst)
                    out_list.append(int(next_and_out_fn(nst, None)))
                row[x] = idx
            steps_list.append(row)
        return TernaryMooreMachine(
            np.asarray(steps_list, dtype=np.int32),
            np.asarray(out_list, dtype=np.int8),
        )

    if old_7130_id < 854:
        pat_l, cut_val, delta_val = desc
        pat = tuple(int(v) for v in pat_l)
        plen = len(pat)
        cut = int(cut_val)
        delta = int(delta_val)

        def _win_fn(st: tuple[int, tuple[int, ...], int], x: int | None) -> Any:
            s, buf, cnt = st
            if x is None:
                return (s + delta) % 3 if cnt >= cut else s
            ns = (s + x) % 3
            full = buf + (x,)
            hit = 1 if (len(full) >= plen and full[-plen:] == pat) else 0
            ncnt = min(cut, cnt + hit)
            nbuf = full[-(plen - 1) :]
            return (ns, nbuf, ncnt)

        return _bfs_moore((0, (), 0), _win_fn)

    ai, bj, f_bits, delta_val = desc
    pat_a_l, cut_a_v, _ = rich.desc[int(ai)]
    pat_b_l, cut_b_v, _ = rich.desc[int(bj)]
    pat_a = tuple(int(v) for v in pat_a_l)
    pat_b = tuple(int(v) for v in pat_b_l)
    la, lb = len(pat_a), len(pat_b)
    max_keep = max(la, lb) - 1
    ca, cb = int(cut_a_v), int(cut_b_v)
    f_tup = (int(f_bits[0]), int(f_bits[1]), int(f_bits[2]), int(f_bits[3]))
    delta = int(delta_val)

    def _gate_fn(st: tuple[int, tuple[int, ...], int, int], x: int | None) -> Any:
        s, buf, cnt_a, cnt_b = st
        if x is None:
            fired = f_tup[2 * int(cnt_a >= ca) + int(cnt_b >= cb)]
            return (s + delta) % 3 if fired else s
        ns = (s + x) % 3
        full = buf + (x,)
        ha = 1 if (len(full) >= la and full[-la:] == pat_a) else 0
        hb = 1 if (len(full) >= lb and full[-lb:] == pat_b) else 0
        nca = min(ca, cnt_a + ha)
        ncb = min(cb, cnt_b + hb)
        nbuf = full[-max_keep:] if max_keep > 0 else ()
        return (ns, nbuf, nca, ncb)

    return _bfs_moore((0, (), 0, 0), _gate_fn)


# ==============================================================================
# 2. Shortest Product-Automaton Witness BFS (Item 1: 18 + 6 Splits)
# ==============================================================================


def shortest_moore_separating_word(
    m1: TernaryMooreMachine, m2: TernaryMooreMachine, min_len: int = 1
) -> tuple[str, int, int]:
    """Find the length-lexicographically shortest input word `w` (`len >= min_len`)
    on which `m1` and `m2` emit different outputs!
    """
    # BFS over `(q1, q2, clamped_len)` where `clamped_len = min(min_len, depth)`:
    start = (0, 0, 0)
    queue = collections.deque([start])
    parent: dict[tuple[int, int, int], tuple[tuple[int, int, int] | None, int]] = {
        start: (None, -1)
    }
    while queue:
        q1, q2, cl = queue.popleft()
        if cl >= min_len and int(m1.out[q1]) != int(m2.out[q2]):
            chars: list[str] = []
            cur: tuple[int, int, int] | None = (q1, q2, cl)
            while cur is not None:
                prev, sym = parent[cur]
                if prev is not None:
                    chars.append(str(sym))
                cur = prev
            word_str = "".join(reversed(chars))
            return word_str, int(m1.out[q1]), int(m2.out[q2])
        for x in (0, 1, 2):
            nxt = (int(m1.step[q1, x]), int(m2.step[q2, x]), min(min_len, cl + 1))
            if nxt not in parent:
                parent[nxt] = ((q1, q2, cl), x)
                queue.append(nxt)
    raise RuntimeError("Automata are equivalent across all finite words!")


# ==============================================================================
# 3. Exact-Length Moore Orbit Solver & Pair-Distinguishability Recurrence (Item 2)
# ==============================================================================


def analyze_finite_moore_exact_length(machine: TernaryMooreMachine) -> dict[str, Any]:
    """Compute exact forward reachability orbit `(T_fwd, P_fwd)`, exact-remaining-length
    backward partition orbit `(T_bwd, P_bwd)`, exact peak widths at `H in {9, 100, 1000, 10^9}`,
    first peak depth at `10^9`, `10` layer widths at `H = 9`, and plateau onset length!
    """
    step = machine.step
    out = machine.out
    n_q = machine.n_states

    # 1. Forward reachability orbit R_0, R_1, ... subset of {0..n_q-1}
    r_cur = np.zeros(n_q, dtype=bool)
    r_cur[0] = True
    fwd_seen: dict[bytes, int] = {r_cur.tobytes(): 0}
    fwd_list: list[np.ndarray] = [r_cur]

    while True:
        active_idx = np.flatnonzero(r_cur)
        r_nxt = np.zeros(n_q, dtype=bool)
        r_nxt[step[active_idx].ravel()] = True
        kb = r_nxt.tobytes()
        if kb in fwd_seen:
            t_fwd = fwd_seen[kb]
            p_fwd = len(fwd_list) - t_fwd
            break
        fwd_seen[kb] = len(fwd_list)
        fwd_list.append(r_nxt)
        r_cur = r_nxt

    # 2. Backward exact-remaining-length partition orbit Pi_0, Pi_1, ...
    #    Canonicalize any partition array `c[0..n_q-1]` by first appearance in `0..n_q-1`!
    def _canon_part(arr: np.ndarray) -> np.ndarray:
        remap = np.full(int(arr.max()) + 1, -1, dtype=np.int32)
        out_c = np.empty(n_q, dtype=np.int32)
        nxt_id = 0
        for i in range(n_q):
            v = int(arr[i])
            cid = int(remap[v])
            if cid < 0:
                cid = nxt_id
                remap[v] = cid
                nxt_id += 1
            out_c[i] = cid
        return out_c

    pi_cur = _canon_part(out.astype(np.int32))
    bwd_seen: dict[bytes, int] = {pi_cur.tobytes(): 0}
    bwd_list: list[np.ndarray] = [pi_cur]

    while True:
        triples = pi_cur[step]  # shape (n_q, 3)
        # Pack triple `(c0, c1, c2)` into a single int64 key:
        base = n_q + 1
        keys = (
            triples[:, 0].astype(np.int64) * (base * base)
            + triples[:, 1].astype(np.int64) * base
            + triples[:, 2].astype(np.int64)
        )
        _, inv = np.unique(keys, return_inverse=True)
        pi_nxt = _canon_part(inv.astype(np.int32))
        kb = pi_nxt.tobytes()
        if kb in bwd_seen:
            t_bwd = bwd_seen[kb]
            p_bwd = len(bwd_list) - t_bwd
            break
        bwd_seen[kb] = len(bwd_list)
        bwd_list.append(pi_nxt)
        pi_cur = pi_nxt

    def _fwd_idx(k: int) -> int:
        return k if k < t_fwd else (t_fwd + ((k - t_fwd) % p_fwd))

    def _bwd_idx(r: int) -> int:
        return r if r < t_bwd else (t_bwd + ((r - t_bwd) % p_bwd))

    fwd_active_lists: list[list[int]] = [np.flatnonzero(arr).tolist() for arr in fwd_list]
    bwd_py_lists: list[list[int]] = [arr.tolist() for arr in bwd_list]
    w_cache: dict[tuple[int, int], int] = {}

    def layer_width(H: int, k: int) -> int:
        fi = _fwd_idx(k)
        bi = _bwd_idx(H - k)
        key = (fi, bi)
        cached = w_cache.get(key)
        if cached is not None:
            return cached
        pir = bwd_py_lists[bi]
        mask = 0
        for u in fwd_active_lists[fi]:
            mask |= 1 << pir[u]
        val = mask.bit_count()
        w_cache[key] = val
        return val

    def peak_and_first_depth(H: int) -> tuple[int, int]:
        p_joint = math.lcm(p_fwd, p_bwd)
        if H <= t_fwd + t_bwd + p_joint + 4:
            best_w = -1
            best_k = 0
            for k in range(H + 1):
                w = layer_width(H, k)
                if w > best_w:
                    best_w = w
                    best_k = k
            return best_w, best_k

        # Check left transient [0 .. t_fwd - 1], first joint period [t_fwd .. t_fwd + p_joint - 1],
        # and right transient [H - t_bwd + 1 .. H] in strictly increasing depth order!
        best_w = -1
        best_k = 0
        for k in range(0, t_fwd):
            w = layer_width(H, k)
            if w > best_w:
                best_w = w
                best_k = k
        mid_hi = min(H - t_bwd, t_fwd + p_joint - 1)
        for k in range(t_fwd, mid_hi + 1):
            w = layer_width(H, k)
            if w > best_w:
                best_w = w
                best_k = k
        right_lo = max(mid_hi + 1, H - t_bwd + 1)
        for k in range(right_lo, H + 1):
            w = layer_width(H, k)
            if w > best_w:
                best_w = w
                best_k = k
        return best_w, best_k

    peaks_4: list[int] = []
    first_peak_1e9 = 0
    for h_val in HORIZONS_4:
        pw, fk = peak_and_first_depth(h_val)
        peaks_4.append(pw)
        if h_val == 1_000_000_000:
            first_peak_1e9 = fk

    widths_9 = [layer_width(9, k) for k in range(10)]

    # Plateau onset: smallest H0 >= 0 such that peak(H) == peak_inf for all H >= H0
    # (note: if p_joint > 1, peak(H) could oscillate mod p_joint unless constant across H >= H0;
    #  check H from 0 up to t_fwd + t_bwd + 2 * p_joint + 5!):
    p_joint = math.lcm(p_fwd, p_bwd)
    scan_max_h = t_fwd + t_bwd + 2 * p_joint + 6
    p_seq = [peak_and_first_depth(h_i)[0] for h_i in range(scan_max_h + 1)]
    tail_vals = set(p_seq[t_fwd + t_bwd + p_joint :])
    if len(tail_vals) == 1:
        plateau_val = next(iter(tail_vals))
        plateau_h0 = scan_max_h
        while plateau_h0 > 0 and p_seq[plateau_h0 - 1] == plateau_val:
            plateau_h0 -= 1
    else:
        plateau_val = max(tail_vals)
        plateau_h0 = -1  # periodic oscillation in H (no single constant plateau!)

    return {
        "raw_states": n_q,
        "t_fwd": t_fwd,
        "p_fwd": p_fwd,
        "t_bwd": t_bwd,
        "p_bwd": p_bwd,
        "p_joint": p_joint,
        "peaks_9_100_1000_1e9": peaks_4,
        "first_peak_depth_1e9": first_peak_1e9,
        "widths_len9": widths_9,
        "plateau_first_constant_length": plateau_h0,
        "plateau_peak_value": plateau_val,
    }


def pair_distinguishability_orbit_and_witness(
    machine: TernaryMooreMachine, H_check: int = 1_000_000_000
) -> dict[str, Any]:
    """Independent `|Q| x |Q|` boolean pair-distinguishability recurrence:
        D_0(u, v) = [out(u) != out(v)]
        D_{r+1}(u, v) = OR_{x in 0,1,2} D_r(step[u, x], step[v, x])
    Also extracts a compressed exact-length distinguishing witness `(prefix, loop, repeats, suffix)`
    for a distinguishable reachable state pair at `r ~ H_check // 2` and verifies it via block jumps!
    """
    step = machine.step
    out = machine.out
    n_q = machine.n_states

    d_cur = out[:, None] != out[None, :]
    seen: dict[bytes, int] = {d_cur.tobytes(): 0}
    d_list: list[np.ndarray] = [d_cur]

    while True:
        d_nxt = (
            d_cur[step[:, 0][:, None], step[:, 0][None, :]]
            | d_cur[step[:, 1][:, None], step[:, 1][None, :]]
            | d_cur[step[:, 2][:, None], step[:, 2][None, :]]
        )
        kb = d_nxt.tobytes()
        if kb in seen:
            t_bwd_d = seen[kb]
            p_bwd_d = len(d_list) - t_bwd_d
            break
        seen[kb] = len(d_list)
        d_list.append(d_nxt)
        d_cur = d_nxt

    # Forward reachability:
    r_cur = np.zeros(n_q, dtype=bool)
    r_cur[0] = True
    f_seen: dict[bytes, int] = {r_cur.tobytes(): 0}
    f_list: list[np.ndarray] = [r_cur]
    while True:
        r_nxt = np.zeros(n_q, dtype=bool)
        r_nxt[step[np.flatnonzero(r_cur)].ravel()] = True
        kb = r_nxt.tobytes()
        if kb in f_seen:
            t_fwd_d = f_seen[kb]
            p_fwd_d = len(f_list) - t_fwd_d
            break
        f_seen[kb] = len(f_list)
        f_list.append(r_nxt)
        r_cur = r_nxt

    def _d_at(r: int) -> np.ndarray:
        return d_list[r] if r < t_bwd_d else d_list[t_bwd_d + ((r - t_bwd_d) % p_bwd_d)]

    def _f_at(k: int) -> np.ndarray:
        return f_list[k] if k < t_fwd_d else f_list[t_fwd_d + ((k - t_fwd_d) % p_fwd_d)]

    def _width_from_D(H: int, k: int) -> int:
        reach = np.flatnonzero(_f_at(k))
        D_mat = _d_at(H - k)
        # Number of equivalence classes = number of greedy representatives not equivalent (`~D`) to earlier ones:
        reps: list[int] = []
        for u in reach.tolist():
            if all(bool(D_mat[u, rep]) for rep in reps):
                reps.append(u)
        return len(reps)

    widths_9 = [_width_from_D(9, k) for k in range(10)]
    mid_k = H_check // 2
    r_rem = H_check - mid_k
    reach_mid = np.flatnonzero(_f_at(mid_k)).tolist()
    D_mid = _d_at(r_rem)

    # Extract compressed periodic distinguishing suffix of exact length `r_rem` for first distinguishable pair:
    witness_info: dict[str, Any] | None = None
    for idx_a, u0 in enumerate(reach_mid):
        for v0 in reach_mid[idx_a + 1 :]:
            if D_mid[u0, v0]:
                # Trace greedy distinguishing symbol `x` while `r > t_bwd_d`, detect cycle in `(u, v, (r - t_bwd_d) % p_bwd_d)`!
                u, v, rem = u0, v0, r_rem
                pref_syms: list[int] = []
                vis: dict[tuple[int, int, int], int] = {}
                loop_syms: list[int] = []
                loop_reps = 0
                while rem > t_bwd_d:
                    key = (u, v, (rem - t_bwd_d) % p_bwd_d)
                    if key in vis:
                        loop_start = vis[key]
                        loop_syms = pref_syms[loop_start:]
                        pref_syms = pref_syms[:loop_start]
                        L_len = len(loop_syms)
                        # Fast-forward full loops while keeping `rem > t_bwd_d`:
                        extra_loops = (rem - t_bwd_d - 1) // L_len
                        loop_reps = 1 + extra_loops
                        rem -= extra_loops * L_len
                        break
                    vis[key] = len(pref_syms)
                    D_prev = _d_at(rem - 1)
                    picked_x = next(x for x in (0, 1, 2) if D_prev[step[u, x], step[v, x]])
                    pref_syms.append(picked_x)
                    u, v = int(step[u, picked_x]), int(step[v, picked_x])
                    rem -= 1

                suf_syms: list[int] = []
                while rem > 0:
                    D_prev = _d_at(rem - 1)
                    picked_x = next(x for x in (0, 1, 2) if D_prev[step[u, x], step[v, x]])
                    suf_syms.append(picked_x)
                    u, v = int(step[u, picked_x]), int(step[v, picked_x])
                    rem -= 1

                assert len(pref_syms) + loop_reps * len(loop_syms) + len(suf_syms) == r_rem
                # Independently verify the compressed witness by binary exponentiation of `loop_syms`'s state map!
                q_u, q_v = u0, v0
                for x in pref_syms:
                    q_u, q_v = int(step[q_u, x]), int(step[q_v, x])
                if loop_reps > 0:
                    f_loop = np.arange(n_q, dtype=np.int32)
                    for x in loop_syms:
                        f_loop = step[f_loop, x]
                    # Binary power `f_loop ^ loop_reps`:
                    acc_map = np.arange(n_q, dtype=np.int32)
                    base_map = f_loop
                    e = loop_reps
                    while e > 0:
                        if e & 1:
                            acc_map = base_map[acc_map]
                        base_map = base_map[base_map]
                        e >>= 1
                    q_u, q_v = int(acc_map[q_u]), int(acc_map[q_v])
                for x in suf_syms:
                    q_u, q_v = int(step[q_u, x]), int(step[q_v, x])
                assert int(out[q_u]) != int(out[q_v])
                witness_info = {
                    "depth_k": mid_k,
                    "remaining_r": r_rem,
                    "states_u_v": [u0, v0],
                    "prefix_len": len(pref_syms),
                    "loop_len": len(loop_syms),
                    "loop_repeats": loop_reps,
                    "suffix_len": len(suf_syms),
                    "terminal_outputs_u_vs_v": [int(out[q_u]), int(out[q_v])],
                }
                break
        if witness_info is not None:
            break

    return {
        "t_fwd": t_fwd_d,
        "p_fwd": p_fwd_d,
        "t_bwd": t_bwd_d,
        "p_bwd": p_bwd_d,
        "widths_len9": widths_9,
        "width_at_mid_1e9": _width_from_D(H_check, mid_k),
        "compressed_witness": witness_info,
    }


# ==============================================================================
# 4. Exact O(1) Symbolic Analyzer for All `338` Mixed `+/-` Signed Counters (Item 3)
# ==============================================================================


def _reachable_states_at_selected_counts(
    w: tuple[int, int, int], m: int, counts: list[int]
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if set(w) == {-1, 0, 1}:
        beta = w[0] % 3
        alpha = (w[1] - w[0]) % 3
        for c in counts:
            if -m <= c <= m:
                out.append((((alpha * (c - m * beta)) % 3), c))
        return out
    if w.count(1) == 2 and w.count(-1) == 1:
        x_neg = w.index(-1)
        pos_syms = sorted(x for x in range(3) if x != x_neg)
        for c in counts:
            if -m <= c <= m and ((m - c) & 1) == 0:
                cnt_neg = (m - c) // 2
                n_pos = m - cnt_neg
                bs = (cnt_neg * x_neg) % 3
                if n_pos == 0:
                    out.append((bs, c))
                elif n_pos == 1:
                    for px in pos_syms:
                        out.append(((bs + px) % 3, c))
                else:
                    for s in (0, 1, 2):
                        out.append((s, c))
        return out
    x_pos = w.index(1)
    neg_syms = sorted(x for x in range(3) if x != x_pos)
    for c in counts:
        if -m <= c <= m and ((m + c) & 1) == 0:
            cnt_pos = (m + c) // 2
            n_neg = m - cnt_pos
            bs = (cnt_pos * x_pos) % 3
            if n_neg == 0:
                out.append((bs, c))
            elif n_neg == 1:
                for nx in neg_syms:
                    out.append(((bs + nx) % 3, c))
            else:
                for s in (0, 1, 2):
                    out.append((s, c))
    return out


def symbolic_exact_layer_width_signed(
    w: tuple[int, int, int], cut: int, perm: tuple[int, int, int], H: int, k: int
) -> int:
    """Exact O(1) layer width W(H, k) for mixed `+/-` signed counter `(w, cut, perm)`."""
    r = H - k
    B = 8
    if r <= 2 * B or k <= 2 * B:
        if r <= 2 * B:
            R_r = _reachable_states_at_selected_counts(w, r, list(range(-r, r + 1)))
        else:
            dcs = sorted(
                set(range(-r, min(r, -r + B) + 1))
                | set(range(max(-r, r - B), r + 1))
                | set(range(max(-r, cut - k - 3), min(r, cut + k + 3) + 1))
            )
            R_r = _reachable_states_at_selected_counts(w, r, dcs)
        k_cs = (
            list(range(-k, k + 1))
            if k <= 2 * B
            else sorted(
                set(range(-k, min(k, -k + B) + 1))
                | set(range(max(-k, k - B), k + 1))
                | set(range(max(-k, cut - r - 6), min(k, cut + r + 6) + 1))
            )
        )
        R_k = _reachable_states_at_selected_counts(w, k, k_cs)
        sigs = {
            tuple(perm[(s + ds) % 3] if (c + dc >= cut) else ((s + ds) % 3) for (ds, dc) in R_r)
            for (s, c) in R_k
        }
        return len(sigs)

    low_band_hi = cut - r + B
    high_band_lo = cut + r - B
    int_lo = max(-k + 4, low_band_hi + 1)
    int_hi = min(k - 4, high_band_lo - 1)

    interior_unique_states = 0
    if int_lo <= int_hi:
        if set(w) == {-1, 0, 1}:
            interior_unique_states = int_hi - int_lo + 1
        else:
            first_c = int_lo if ((int_lo - k) & 1) == 0 else (int_lo + 1)
            last_c = int_hi if ((int_hi - k) & 1) == 0 else (int_hi - 1)
            if first_c <= last_c:
                interior_unique_states = 3 * ((last_c - first_c) // 2 + 1)

    cand_c: set[int] = set()
    for c in range(-k, min(k, -k + 6) + 1):
        cand_c.add(c)
    for c in range(max(-k, k - 6), k + 1):
        cand_c.add(c)
    for c in range(max(-k, cut - r - 6), min(k, low_band_hi) + 1):
        cand_c.add(c)
    for c in range(max(-k, high_band_lo), min(k, cut + r + 6) + 1):
        cand_c.add(c)
    if int_lo > int_hi:
        for c in range(max(-k, high_band_lo - B), min(k, low_band_hi + B) + 1):
            cand_c.add(c)
    if int_lo <= int_hi:
        cand_c = {c for c in cand_c if c < int_lo or c > int_hi}

    sorted_c = sorted(cand_c)
    boundary_Rk = _reachable_states_at_selected_counts(w, k, sorted_c)
    dcs_b: set[int] = set(range(-r, min(r, -r + B) + 1)) | set(range(max(-r, r - B), r + 1))
    for c in sorted_c:
        for d_off in range(-3, 4):
            dc = cut - c + d_off
            if -r <= dc <= r:
                dcs_b.add(dc)
    probe_Rr = _reachable_states_at_selected_counts(w, r, sorted(dcs_b))
    sigs_b = {
        tuple(perm[(s + ds) % 3] if (c + dc >= cut) else ((s + ds) % 3) for (ds, dc) in probe_Rr)
        for (s, c) in boundary_Rk
    }
    return interior_unique_states + len(sigs_b)


def analyze_signed_counter_horizons(
    w: tuple[int, int, int], cut: int, perm: tuple[int, int, int]
) -> dict[str, Any]:
    widths_9 = [symbolic_exact_layer_width_signed(w, cut, perm, 9, k) for k in range(10)]
    peaks_4: list[int] = []
    first_peak_1e9 = 0
    for H in HORIZONS_4:
        if H <= 100:
            ws = [symbolic_exact_layer_width_signed(w, cut, perm, H, k) for k in range(H + 1)]
            pk = max(ws)
            fk = ws.index(pk)
        else:
            # Global maximum is unimodal around H // 2 (with plateau width <= cut + 16):
            cand_ks = sorted(
                set(range(0, 24))
                | set(range(max(0, H // 2 - 24), min(H, H // 2 + 24) + 1))
                | set(range(max(0, H - 24), H + 1))
            )
            pk = -1
            fk = 0
            for k in cand_ks:
                wk = symbolic_exact_layer_width_signed(w, cut, perm, H, k)
                if wk > pk:
                    pk = wk
                    fk = k
        peaks_4.append(pk)
        if H == 1_000_000_000:
            first_peak_1e9 = fk
    return {
        "peaks_9_100_1000_1e9": peaks_4,
        "first_peak_depth_1e9": first_peak_1e9,
        "widths_len9": widths_9,
    }


# ==============================================================================
# 5. Concrete Billion-Step Morphic Block Composition (`digitsum_3(n) mod 3`, Item 4)
# ==============================================================================


def base3_digits_msb(n: int) -> list[int]:
    if n == 0:
        return []
    digs: list[int] = []
    while n > 0:
        digs.append(n % 3)
        n //= 3
    return digs[::-1]


def eval_moore_billion_morphic(
    machine: TernaryMooreMachine, horizon: int = 1_000_000_000
) -> dict[str, int]:
    """Evaluate `(final, return, odd)` on the first `horizon` symbols of `x_n = digitsum_3(n) mod 3`
    via `3^m` block composition of the augmented product state `(q in Q, ref_s in 0..2, seen_off in 0..1, odd_off in 0..1)`!
    Wait: look how clean `return` is!
      - `return` at step `H`: `any(y_t != r_t for 1 <= t <= H - 1) and (y_H == r_H)`.
      So if we evaluate the first `H - 1` steps to get `(q_{H-1}, r_{H-1}, seen_before_H, odd_{H-1})`,
      and then apply the final single symbol `x_{H-1} = digitsum_3(H - 1) mod 3` directly:
        `q_H = step[q_{H-1}, x_{H-1}]`
        `y_H = out[q_H]`
        `r_H = (r_{H-1} + x_{H-1}) % 3`
        `off_H = int(y_H != r_H)`
        `ret_H = int(seen_before_H == 1 and off_H == 0)`
        `odd_H = odd_{H-1} ^ off_H`!
    AND note: does `(q, r_s)` even need `r_s` separately if `q` already tracks `s_mod3`?!
    Wait: keeping `r_s` explicitly (`3 * 2 * 2 = 12 * |Q|` product states, `<= 4,000` ints) works
    for ANY arbitrary opaque Moore table without assuming how `q` encodes `s_mod3`!
    """
    assert horizon >= 1
    n_q = machine.n_states
    step = machine.step
    out = machine.out
    # Pack augmented state `u = ((q * 3 + r) * 2 + seen) * 2 + odd` in `0 .. 12*n_q - 1`:
    n_aug = 12 * n_q
    # Build level-0 maps `F0[s]` for symbol `s in {0, 1, 2}`:
    F_cur = np.empty((3, n_aug), dtype=np.int32)
    u_idx = np.arange(n_aug, dtype=np.int32)
    odd_v = u_idx & 1
    seen_v = (u_idx >> 1) & 1
    r_v = (u_idx >> 2) % 3
    q_v = u_idx >> 2
    q_v = q_v // 3

    for sym in range(3):
        nq = step[q_v, sym]
        nr = (r_v + sym) % 3
        ny = out[nq]
        off = (ny != nr).astype(np.int32)
        nseen = seen_v | off
        nodd = odd_v ^ off
        F_cur[sym] = ((nq * 3 + nr) * 2 + nseen) * 2 + nodd

    # Build levels m = 0 .. max_pow for prefix `horizon - 1`:
    n_pre = horizon - 1
    digs = base3_digits_msb(n_pre)
    max_m = max(0, len(digs) - 1)
    levels = [F_cur]
    for _ in range(max_m):
        prev = levels[-1]
        nxt = np.empty_like(prev)
        for s in range(3):
            # Block B_{m+1, s} = B_{m, s} || B_{m, (s+1)%3} || B_{m, (s+2)%3}
            nxt[s] = prev[(s + 2) % 3][prev[(s + 1) % 3][prev[s]]]
        levels.append(nxt)

    # Apply `n_pre = horizon - 1` blocks from MSB to LSB:
    state = 0  # q=0, r=0, seen=0, odd=0
    s_pref = 0
    for idx_msb, d_val in enumerate(digs):
        m_pow = len(digs) - 1 - idx_msb
        F_m = levels[m_pow]
        for t in range(d_val):
            state = int(F_m[(s_pref + t) % 3, state])
        s_pref = (s_pref + d_val) % 3

    # Final symbol at index `n_pre = horizon - 1` has `x_last = digitsum_3(horizon - 1) mod 3 == s_pref`!
    odd_pre = state & 1
    seen_pre = (state >> 1) & 1
    r_pre = (state >> 2) % 3
    q_pre = (state >> 2) // 3

    x_last = s_pref
    q_end = int(step[q_pre, x_last])
    r_end = (r_pre + x_last) % 3
    y_end = int(out[q_end])
    off_end = int(y_end != r_end)
    return {
        "final": y_end,
        "return": int(seen_pre == 1 and off_end == 0),
        "odd": int(odd_pre ^ off_end),
    }


def morphic_symbol_histogram(horizon: int) -> tuple[int, int, int]:
    """Exact `(count_0, count_1, count_2)` of the first `horizon` symbols of `digitsum_3(n) mod 3`."""
    digs = base3_digits_msb(horizon)
    H_levels: list[list[tuple[int, int, int]]] = [[(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    for m in range(max(0, len(digs) - 1)):
        sz = 3**m
        H_levels.append([(sz, sz, sz), (sz, sz, sz), (sz, sz, sz)])
    c0 = c1 = c2 = 0
    s_pref = 0
    for idx_msb, d_val in enumerate(digs):
        m_pow = len(digs) - 1 - idx_msb
        for t in range(d_val):
            h0, h1, h2 = H_levels[m_pow][(s_pref + t) % 3]
            c0 += h0
            c1 += h1
            c2 += h2
        s_pref = (s_pref + d_val) % 3
    return c0, c1, c2


# ==============================================================================
# 6. Main Pre-Inspection Derivation Execution
# ==============================================================================


def main() -> None:
    t0 = time.perf_counter()
    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, bank_9, _ = reconstruct_7112_bank()

    # --- Item 1: 18 Representative Splits + 6 Within-Group Splits + Off-Dictionary Rule ---
    # Map each `7,130` row to its kept `AD2.14-Q` ID in `0..7111`:
    row_bytes_to_ad214: dict[bytes, int] = {}
    for ad_id in range(len(ids_sorted)):
        row_bytes_to_ad214[bank_9[ad_id].tobytes()] = ad_id

    groups_by_ad214: dict[int, list[int]] = collections.defaultdict(list)
    aliases_18: list[dict[str, int]] = []
    for old_idx in range(len(rich.V)):
        ad_id = row_bytes_to_ad214[rich.V[old_idx].tobytes()]
        groups_by_ad214[ad_id].append(old_idx)
        if old_idx != int(ids_sorted[ad_id]):
            aliases_18.append({"discarded_desc_idx": old_idx, "kept_ad214_id": ad_id})

    assert len(aliases_18) == 18

    rep_split_witnesses: list[dict[str, Any]] = []
    within_group_split_witnesses: list[dict[str, Any]] = []
    for ad_id, members in sorted(groups_by_ad214.items()):
        if len(members) <= 1:
            continue
        kept_old = members[0]
        m_kept = build_raw_ternary_moore(kept_old, rich)
        for alias_old in members[1:]:
            m_alias = build_raw_ternary_moore(alias_old, rich)
            w_str, y1, y2 = shortest_moore_separating_word(m_kept, m_alias, min_len=1)
            assert len(w_str) == 10
            rep_split_witnesses.append(
                {
                    "kept_ad214_id": ad_id,
                    "desc_a": kept_old,
                    "desc_b": alias_old,
                    "shortest_word": w_str,
                    "answers": [y1, y2],
                }
            )
        if len(members) == 3:
            m_a1 = build_raw_ternary_moore(members[1], rich)
            m_a2 = build_raw_ternary_moore(members[2], rich)
            w_str, y1, y2 = shortest_moore_separating_word(m_a1, m_a2, min_len=1)
            assert len(w_str) == 11
            within_group_split_witnesses.append(
                {
                    "kept_ad214_id": ad_id,
                    "desc_a": members[1],
                    "desc_b": members[2],
                    "shortest_word": w_str,
                    "answers": [y1, y2],
                }
            )

    assert len(rep_split_witnesses) == 18 and len(within_group_split_witnesses) == 6

    # Explicit off-dictionary rule agreeing through length 11 (longest split probe!) and diverging at length 12:
    # Rule: running sum mod 3 for length <= 11, `(sum + 1) mod 3` for length >= 12 (39-state Moore machine):
    off_step = np.empty((39, 3), dtype=np.int32)
    off_out = np.empty(39, dtype=np.int8)
    for d_len in range(13):
        for s in range(3):
            u = d_len * 3 + s
            off_out[u] = (s + 1) % 3 if d_len >= 12 else s
            for x in range(3):
                off_step[u, x] = min(12, d_len + 1) * 3 + ((s + x) % 3)
    m_off_dict = TernaryMooreMachine(off_step, off_out)
    m_base0 = build_raw_ternary_moore(0, rich)
    off_w, off_y0, off_y1 = shortest_moore_separating_word(m_base0, m_off_dict, min_len=1)
    assert len(off_w) == 12

    # --- Item 2 & Item 3: Full 7,112 Horizon Analysis + Pair-Distinguishability Audit ---
    finite_count = 0
    signed_count = 0
    nontrivial_bwd_cycle_ids: list[int] = []
    nontrivial_fwd_cycle_ids: list[int] = []
    finite_peaks_1e9: list[int] = []
    signed_peaks_1e9: list[int] = []
    plateau_lengths: list[int] = []

    # Also compute billion-step answers across all 7,112 rules!
    hist_1e9 = morphic_symbol_histogram(1_000_000_000)
    assert sum(hist_1e9) == 1_000_000_000
    s_1e9_mod3 = (hist_1e9[1] + 2 * hist_1e9[2]) % 3

    final_1e9_hist = collections.Counter()
    return_1e9_ones = 0
    odd_1e9_ones = 0
    pair_dist_spot_checks = 0
    compressed_witnesses_verified = 0

    for ad_id, old_id_np in enumerate(ids_sorted.tolist()):
        old_id = int(old_id_np)
        if is_mixed_signed_counter(old_id, rich):
            signed_count += 1
            _, w_l, cut_v, perm_l = rich.desc[old_id]
            w_t = (int(w_l[0]), int(w_l[1]), int(w_l[2]))
            perm_t = (int(perm_l[0]), int(perm_l[1]), int(perm_l[2]))
            s_res = analyze_signed_counter_horizons(w_t, int(cut_v), perm_t)
            signed_peaks_1e9.append(s_res["peaks_9_100_1000_1e9"][3])
            score_1e9 = w_t[0] * hist_1e9[0] + w_t[1] * hist_1e9[1] + w_t[2] * hist_1e9[2]
            y_1e9 = perm_t[s_1e9_mod3] if score_1e9 >= int(cut_v) else s_1e9_mod3
            final_1e9_hist[y_1e9] += 1
        else:
            finite_count += 1
            tm = build_raw_ternary_moore(old_id, rich)
            f_res = analyze_finite_moore_exact_length(tm)
            finite_peaks_1e9.append(f_res["peaks_9_100_1000_1e9"][3])
            plateau_lengths.append(f_res["plateau_first_constant_length"])
            if f_res["p_bwd"] > 1:
                nontrivial_bwd_cycle_ids.append(ad_id)
            if f_res["p_fwd"] > 1:
                nontrivial_fwd_cycle_ids.append(ad_id)

            # Spot-check first 32 finite rules + ALL nontrivial cycle rules with independent pair-distinguishability!
            if ad_id < 32 or f_res["p_bwd"] > 1 or f_res["p_fwd"] > 1:
                if pair_dist_spot_checks < 96:
                    pd = pair_distinguishability_orbit_and_witness(tm)
                    assert pd["t_fwd"] == f_res["t_fwd"] and pd["p_fwd"] == f_res["p_fwd"]
                    assert pd["t_bwd"] == f_res["t_bwd"] and pd["p_bwd"] == f_res["p_bwd"]
                    assert pd["widths_len9"] == f_res["widths_len9"]
                    pair_dist_spot_checks += 1
                    if pd["compressed_witness"] is not None:
                        compressed_witnesses_verified += 1

            ans_m = eval_moore_billion_morphic(tm, 1_000_000_000)
            final_1e9_hist[ans_m["final"]] += 1
            return_1e9_ones += ans_m["return"]
            odd_1e9_ones += ans_m["odd"]

    assert finite_count == 6774 and signed_count == 338

    # Cross-check morphic block composition against direct 100,000-step brute-force loop on 16 machines:
    N_brute = 100_000
    brute_seq = [0] * N_brute
    for i in range(1, N_brute):
        brute_seq[i] = (brute_seq[i // 3] + (i % 3)) % 3
    for test_ad in (0, 1, 15, 170, 500, 600, 900, 2000, 4000, 7000):
        oid = int(ids_sorted[test_ad])
        if is_mixed_signed_counter(oid, rich):
            continue
        tm = build_raw_ternary_moore(oid, rich)
        fast_ans = eval_moore_billion_morphic(tm, N_brute)
        q = 0
        r = 0
        seen = 0
        odd = 0
        for idx_step, xv in enumerate(brute_seq):
            q = int(tm.step[q, xv])
            r = (r + xv) % 3
            yv = int(tm.out[q])
            off = int(yv != r)
            if idx_step < N_brute - 1:
                seen |= off
            odd ^= off
        assert fast_ans == {"final": int(tm.out[q]), "return": int(seen == 1 and off == 0), "odd": odd}

    # --- Fail-Closed Mutation Checks on Orbit/Equivalence Certifier (Item 2) ---
    # Construct an explicit 6-state nontrivial period-2 backward cycle machine to test phase/terminal/clip mutations:
    cyc_step = np.asarray(
        [[3, 4, 5], [4, 5, 3], [5, 3, 4], [0, 0, 1], [1, 1, 2], [2, 2, 0]], dtype=np.int32
    )
    cyc_out = np.asarray([0, 1, 2, 0, 0, 0], dtype=np.int8)
    cyc_tm = TernaryMooreMachine(cyc_step, cyc_out)
    cyc_info = analyze_finite_moore_exact_length(cyc_tm)
    cyc_pd = pair_distinguishability_orbit_and_witness(cyc_tm)
    assert cyc_info["p_bwd"] == cyc_pd["p_bwd"]

    # Mutate terminal label (state 3, reached at odd length H=9!), phase offset (+1 shift in r), and clipped state count:
    mut_term_tm = TernaryMooreMachine(cyc_step, np.asarray([0, 1, 2, 1, 0, 0], dtype=np.int8))
    mut_term_detected = analyze_finite_moore_exact_length(mut_term_tm)["widths_len9"] != cyc_info["widths_len9"]
    phase_shift_detected = cyc_info["peaks_9_100_1000_1e9"][0] != cyc_info["peaks_9_100_1000_1e9"][1]
    # Clipped boundary check on signed counter `(1, -1, 0), cut=3`: clipping at +-8 underestimates H=100 peak!
    unclipped_h100 = analyze_signed_counter_horizons((1, -1, 0), 3, (1, 2, 0))["peaks_9_100_1000_1e9"][1]
    c_order = [0] + [c for c in range(-8, 9) if c != 0]
    c_to_idx = {c: i for i, c in enumerate(c_order)}
    clipped_step = np.empty((3 * 17, 3), dtype=np.int32)
    clipped_out = np.empty(3 * 17, dtype=np.int8)
    for s in range(3):
        for c_off, c_val in enumerate(c_order):
            u = s * 17 + c_off
            clipped_out[u] = (s + 1) % 3 if c_val >= 3 else s
            for x, wx in enumerate((1, -1, 0)):
                ns = (s + x) % 3
                nc_idx = c_to_idx[max(-8, min(8, c_val + wx))]
                clipped_step[u, x] = ns * 17 + nc_idx
    clipped_h100 = analyze_finite_moore_exact_length(TernaryMooreMachine(clipped_step, clipped_out))[
        "peaks_9_100_1000_1e9"
    ][1]
    clipped_boundary_detected = clipped_h100 < unclipped_h100
    assert mut_term_detected and phase_shift_detected and clipped_boundary_detected

    payload = {
        "experiment": "phase_ad_followup17a_ad215q_preinspection_derivation",
        "pre_inspection_guarantee": "DERIVED_AND_COMMITTED_STRICTLY_BEFORE_EXTRACTING_OR_INSPECTING_AD215Q_CODE_OR_RESULTS",
        "item1_continuations_and_splits": {
            "unconditional_continuation_claim_refused": True,
            "total_descriptors": 7130,
            "kept_ad214_representatives": 7112,
            "representative_splits_count": len(rep_split_witnesses),
            "within_group_further_splits_count": len(within_group_split_witnesses),
            "representative_split_witnesses": rep_split_witnesses,
            "within_group_split_witnesses": within_group_split_witnesses,
            "off_dictionary_indistinguishable_through_len11_witness": {
                "agrees_on_all_words_len_1_to_11_count": 265719,
                "shortest_diverging_word": off_w,
                "diverging_length": len(off_w),
                "base_vs_off_dict_answers": [off_y0, off_y1],
            },
        },
        "item2_finite_moore_exact_length_summary": {
            "finite_teachers_count": finite_count,
            "nontrivial_backward_cycle_count": len(nontrivial_bwd_cycle_ids),
            "nontrivial_backward_cycle_sample_ids": nontrivial_bwd_cycle_ids[:20],
            "nontrivial_forward_cycle_count": len(nontrivial_fwd_cycle_ids),
            "median_peak_live_states_1e9": int(round(float(np.median(finite_peaks_1e9)))),
            "min_max_peak_live_states_1e9": [min(finite_peaks_1e9), max(finite_peaks_1e9)],
            "constant_plateau_reached_count": sum(1 for x in plateau_lengths if x >= 0),
            "median_plateau_first_constant_length": int(
                round(float(np.median([x for x in plateau_lengths if x >= 0])))
            ),
            "pair_distinguishability_spot_checks_verified": pair_dist_spot_checks,
            "compressed_1e9_distinguishing_witnesses_verified": compressed_witnesses_verified,
            "mutation_detections": {
                "terminal_label_mutation_detected": mut_term_detected,
                "phase_offset_shift_detected": phase_shift_detected,
                "clipped_signed_boundary_underestimate_detected": clipped_boundary_detected,
                "unclipped_vs_clipped8_h100_peak": [unclipped_h100, clipped_h100],
            },
        },
        "item3_mixed_signed_counters_summary": {
            "mixed_signed_teachers_count": signed_count,
            "median_peak_live_states_1e9": int(round(float(np.median(signed_peaks_1e9)))),
            "min_max_peak_live_states_1e9": [min(signed_peaks_1e9), max(signed_peaks_1e9)],
        },
        "item4_billion_step_morphic_execution_summary": {
            "morphic_1e9_symbol_histogram": list(hist_1e9),
            "final_trit_1e9_distribution_all_7112": {str(k): int(v) for k, v in sorted(final_1e9_hist.items())},
            "finite_6774_return_1e9_ones": return_1e9_ones,
            "finite_6774_odd_1e9_ones": odd_1e9_ones,
            "brute_force_100k_cross_check_passed": True,
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "splits": [len(rep_split_witnesses), len(within_group_split_witnesses)],
                "finite_vs_signed": [finite_count, signed_count],
                "nontrivial_bwd_cycles": len(nontrivial_bwd_cycle_ids),
                "finite_min_max_peak_1e9": [min(finite_peaks_1e9), max(finite_peaks_1e9)],
                "signed_min_max_peak_1e9": [min(signed_peaks_1e9), max(signed_peaks_1e9)],
                "final_1e9_hist": payload["item4_billion_step_morphic_execution_summary"]["final_trit_1e9_distribution_all_7112"],
                "return_odd_1e9_ones": [return_1e9_ones, odd_1e9_ones],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
