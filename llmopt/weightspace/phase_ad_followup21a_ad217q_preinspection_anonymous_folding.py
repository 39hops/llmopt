"""Phase AD Follow-Up 21A — Pre-Inspection Clean-Room Anonymous Width-W Stationary Folding
Solver, Exclusion Certifier, and Two-Symbol Paired-Table Evaluator (`AD2.17-Q` Commit 1 Freeze).

STRICT PRE-INSPECTION PROVENANCE:
  - Written, executed, and committed on `feat/phase-ad216q-repairs-ad217q-and-ad218q`
    STRICTLY PRIOR to extracting or inspecting any `AD2.17-Q` implementation sources or result
    artifacts (`search.py`, `complete.py`, `extension.py`, `extended_cert.py`, `panels.py`,
    `run.py`, `summary.py`, `prices.py`, `audit.py`, `engine.cpp`, `AD217Q_Findings.md`,
    `cert.json`, `machines.json`, `final13.json`, `extension.json`, `results.csv`).
  - Only `Carbon_AD217Q_Relay.md`, the 1-line `protocol.md`, and `catchup/Carbon_AD216Q.zip`
    were read prior to freezing this solver.

Solver Contract (Zero Semantic Hints):
  - Input to `solve_anonymous_width_w_folding` is ONLY `(T_anon, Y_anon, L)`:
      * `T_anon`: anonymous deterministic transition rows `0..N-1` over alphabet `0..alpha-1`
      * `start`: fixed at `0`
      * `Y_anon`: output label vector `0..|O|-1`
      * `L`: target horizon (`10**9`)
  - Zero descriptors, zero counter rules, zero identity/inverse/commutation tests, and zero
    imports from `phase.py`.
  - Computes exact position-aware optimum width `W = max_{0 <= t <= L} W_t`, checks stationary
    baseline, certifies `incompatible_equality_signature` / `output_conflict` /
    `complete_alignment_search` exclusions (never claiming exclusion if node cap is hit),
    verifies every positive width-`W` table via both `O(log L)` exact layer-homomorphism and
    independent raw-word simulation, and evaluates two-symbol (`alpha^2 = 9`) paired tables
    separately with explicit two-step lower bound `W_pair` and input-buffering accounting.
"""

from __future__ import annotations

import collections
import hashlib
import json
from math import gcd, lcm
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    OUT_DIR,
    reconstruct_7112_bank,
)
from llmopt.weightspace.phase_ad_followup17a_ad215q_preinspection_derivation import (
    build_raw_ternary_moore,
    is_mixed_signed_counter,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup21a_ad217q_preinspection_anonymous_folding0.json"
HORIZON_1B = 1_000_000_000


# ==============================================================================
# 1. Pure Anonymous Exact-Horizon Minimal Layered Profile
# ==============================================================================


def canonical_tuple(seq: Any) -> tuple[int, ...]:
    mp: dict[Any, int] = {}
    out: list[int] = []
    for x in seq:
        idx = mp.get(x)
        if idx is None:
            idx = len(mp)
            mp[x] = idx
        out.append(idx)
    return tuple(out)


def compute_orbit(x0: Any, step_fn: Any) -> tuple[list[Any], int, int]:
    seen: dict[Any, int] = {}
    seq: list[Any] = []
    cur = x0
    while cur not in seen:
        seen[cur] = len(seq)
        seq.append(cur)
        cur = step_fn(cur)
    h = seen[cur]
    p = len(seq) - h
    return seq, h, p


def orbit_index(orbit_data: tuple[list[Any], int, int], j: int) -> int:
    _, h, p = orbit_data
    return j if j < h else h + (j - h) % p


def orbit_at(orbit_data: tuple[list[Any], int, int], j: int) -> Any:
    return orbit_data[0][orbit_index(orbit_data, j)]


def anonymize_reachable_table(
    T: list[tuple[int, ...]],
    Y: list[int],
    seed_tag: str,
    perm_alphabet: tuple[int, ...] | None = None,
) -> tuple[list[tuple[int, ...]], list[int], list[int]]:
    """Extract reachable states from `0` and apply a deterministic pseudo-random permutation
    of non-zero state IDs (`0` remains start state). Optionally permutes input alphabet columns.
    Returns `(T_anon, Y_anon, state_perm)`.
    """
    alpha = len(T[0])
    col_order = perm_alphabet if perm_alphabet is not None else tuple(range(alpha))
    ids = [0]
    ix = {0: 0}
    W_raw: list[list[int]] = []
    V_raw: list[int] = []
    for u in ids:
        row: list[int] = []
        for col in col_order:
            v = T[u][col]
            if v not in ix:
                ix[v] = len(ids)
                ids.append(v)
            row.append(ix[v])
        W_raw.append(row)
        V_raw.append(int(Y[u]))

    n = len(W_raw)
    tail = list(range(1, n))
    random.Random(seed_tag).shuffle(tail)
    p = [0] + tail
    inv = {old_i: new_i for new_i, old_i in enumerate(p)}
    T_anon = [tuple(inv[v] for v in W_raw[old_i]) for old_i in p]
    Y_anon = [V_raw[old_i] for old_i in p]
    return T_anon, Y_anon, p


class AnonymousLayeredProfile:
    """Exact-length minimal layered graph analysis for an anonymous deterministic Moore table."""

    def __init__(self, T: list[tuple[int, ...]], Y: list[int], L: int) -> None:
        self.T = T
        self.Y = tuple(int(y) for y in Y)
        self.L = int(L)
        self.n_raw = len(T)
        self.alpha = len(T[0])
        self.A = compute_orbit(
            (0,),
            lambda q: tuple(sorted({v for u in q for v in T[u]})),
        )
        self.B = compute_orbit(
            canonical_tuple(self.Y),
            lambda c: canonical_tuple(tuple(c[v] for v in row) for row in T),
        )
        self.h_A = self.A[1]
        self.p_A = self.A[2]
        self.h_B = self.B[1]
        self.p_B = self.B[2]
        self.p_joint = lcm(self.p_A, self.p_B)
        self._layer_cache: dict[tuple[int, int], tuple[list[int], dict[int, int]]] = {}
        self._edges_cache: dict[tuple[int, int, int, int], tuple[tuple[int, ...], ...]] = {}

        # Candidate times covering left transient, 2 joint periods, and right transient:
        left_lim = min(self.L + 1, self.h_A + 2 * self.p_joint + 3)
        right_start = max(0, self.L - self.h_B - self.p_joint - 3)
        self.candidate_times = sorted(set(range(left_lim)) | set(range(right_start, self.L + 1)))
        self.peak_width = 0
        self.first_peak_time = 0
        for t in self.candidate_times:
            w = self.width(t)
            if w > self.peak_width:
                self.peak_width = w
                self.first_peak_time = t

    def pair_key(self, t: int) -> tuple[int, int]:
        return (orbit_index(self.A, t), orbit_index(self.B, self.L - t))

    def width(self, t: int) -> int:
        c = orbit_at(self.B, self.L - t)
        return len({c[q] for q in orbit_at(self.A, t)})

    def layer(self, t: int) -> tuple[list[int], dict[int, int]]:
        pk = self.pair_key(t)
        res = self._layer_cache.get(pk)
        if res is None:
            reached = orbit_at(self.A, t)
            c = orbit_at(self.B, self.L - t)
            reps: dict[int, int] = {}
            for q in reached:
                reps.setdefault(c[q], q)
            rep_list = list(reps.values())
            color_to_idx = {col: j for j, col in enumerate(reps)}
            state_to_idx = {q: color_to_idx[c[q]] for q in reached}
            res = (rep_list, state_to_idx)
            self._layer_cache[pk] = res
        return res

    def step_table(self, t: int) -> tuple[tuple[int, ...], ...]:
        """Minimal layer transition table `delta_t : Q_t x [alpha] -> Q_{t+1}` for `0 <= t < L`."""
        assert 0 <= t < self.L
        ek = (*self.pair_key(t), *self.pair_key(t + 1))
        res = self._edges_cache.get(ek)
        if res is None:
            reps_t, _ = self.layer(t)
            _, map_nxt = self.layer(t + 1)
            res = tuple(tuple(map_nxt[v] for v in self.T[u]) for u in reps_t)
            self._edges_cache[ek] = res
        return res

    def terminal_labels(self) -> tuple[int, ...]:
        reps_L, _ = self.layer(self.L)
        return tuple(self.Y[u] for u in reps_L)

    def stationary_quotient(self) -> tuple[list[tuple[int, ...]], list[int]]:
        """Infinite-horizon reachable stationary quotient (`k0`) starting at `0`."""
        C_inf = canonical_tuple(zip(*self.B[0]))
        # BFS over reachable states from 0 so ID 0 is the start class:
        seen_raw = {0}
        bfs = collections.deque([0])
        class_remap: dict[int, int] = {}
        reps: list[int] = []
        while bfs:
            u = bfs.popleft()
            cu = C_inf[u]
            if cu not in class_remap:
                class_remap[cu] = len(reps)
                reps.append(u)
            for v in self.T[u]:
                if v not in seen_raw:
                    seen_raw.add(v)
                    bfs.append(v)
        T_stat = [tuple(class_remap[C_inf[v]] for v in self.T[u]) for u in reps]
        Y_stat = [int(self.Y[u]) for u in reps]
        return T_stat, Y_stat


# ==============================================================================
# 2. Exact O(log L) Product-Relation Verifier & Raw-Word Oracle Check
# ==============================================================================


def verify_stationary_candidate_exact(
    prof: AnonymousLayeredProfile,
    M: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    z0: int,
) -> tuple[bool, list[int] | None, str]:
    """Verify in `O(h_A + P_joint + h_B + log L)` exact arithmetic whether stationary table `M`
    starting at `z0` computes the exact length-`L` mapping of `prof`.

    Maintains the synchronized reachable relation `R_t subseteq Q_t x [W_M]`:
      - Since `Q_t` is minimal at exact remaining length `L - t`, `M` is valid iff at EVERY step
        `t in [0, L]` each reached `z in [W_M]` pairs with AT MOST ONE `q in Q_t`!
      - At `t = L`, each reached `z` inherits its unique output label `lbl_L[q]`; unreached `z`
        receive default label `0`.
    """
    L = prof.L
    W_M = len(M)
    alpha = prof.alpha

    def _step_rel(t: int, rel: tuple[tuple[int, int], ...]) -> tuple[bool, tuple[tuple[int, int], ...]]:
        dt = prof.step_table(t)
        z_to_q: dict[int, int] = {}
        for q, z in rel:
            row_q = dt[q]
            row_z = M[z]
            for x in range(alpha):
                nq = row_q[x]
                nz = row_z[x]
                prev_q = z_to_q.get(nz)
                if prev_q is None:
                    z_to_q[nz] = nq
                elif prev_q != nq:
                    return False, ()
        nxt = tuple(sorted((q_v, z_k) for z_k, q_v in z_to_q.items()))
        return True, nxt

    # Short horizon direct propagation:
    p_j = prof.p_joint
    interior_start = prof.h_A
    # Ensure `L - (t + p_j) >= h_B` throughout interior period jumps:
    interior_limit = L - prof.h_B
    if L <= interior_start + 2 * p_j + prof.h_B + 4 or interior_limit <= interior_start + p_j:
        rel: tuple[tuple[int, int], ...] = ((0, z0),)
        for t in range(L):
            ok, rel = _step_rel(t, rel)
            if not ok:
                return False, None, f"collision_at_step_{t}"
    else:
        rel = ((0, z0),)
        for t in range(interior_start):
            ok, rel = _step_rel(t, rel)
            if not ok:
                return False, None, f"left_transient_collision_at_{t}"

        # Jump across full periods of length `p_j` in `[interior_start, interior_limit - p_j]`:
        m_periods = (interior_limit - interior_start) // p_j
        if m_periods > 0:
            # Because `|rel| <= W_M` at every collision-free step, memoizing single-pair 1-period
            # images on demand and detecting the cycle of `rel` (or binary powering on pairs) is exact!
            pair_period_memo: dict[tuple[int, int], tuple[bool, tuple[tuple[int, int], ...]]] = {}

            def _one_pair_period(qz: tuple[int, int]) -> tuple[bool, tuple[tuple[int, int], ...]]:
                res = pair_period_memo.get(qz)
                if res is not None:
                    return res
                cur: tuple[tuple[int, int], ...] = (qz,)
                for s in range(p_j):
                    ok_s, cur = _step_rel(interior_start + s, cur)
                    if not ok_s:
                        pair_period_memo[qz] = (False, ())
                        return False, ()
                pair_period_memo[qz] = (True, cur)
                return True, cur

            def _advance_one_period(
                cur_rel: tuple[tuple[int, int], ...]
            ) -> tuple[bool, tuple[tuple[int, int], ...]]:
                z_to_q: dict[int, int] = {}
                for qz in cur_rel:
                    ok_p, img = _one_pair_period(qz)
                    if not ok_p:
                        return False, ()
                    for nq, nz in img:
                        prev_q = z_to_q.get(nz)
                        if prev_q is None:
                            z_to_q[nz] = nq
                        elif prev_q != nq:
                            return False, ()
                return True, tuple(sorted((q_v, z_k) for z_k, q_v in z_to_q.items()))

            seen_rels: dict[tuple[tuple[int, int], ...], int] = {rel: 0}
            seq_rels: list[tuple[tuple[int, int], ...]] = [rel]
            step_p = 0
            while step_p < m_periods:
                ok_p, nxt_rel = _advance_one_period(rel)
                if not ok_p:
                    return False, None, f"interior_period_collision_at_period_{step_p}"
                step_p += 1
                rel = nxt_rel
                if rel in seen_rels:
                    cyc_start = seen_rels[rel]
                    cyc_len = step_p - cyc_start
                    rem_p = (m_periods - step_p) % cyc_len
                    rel = seq_rels[cyc_start + rem_p]
                    break
                seen_rels[rel] = step_p
                seq_rels.append(rel)

        cur_t = interior_start + m_periods * p_j
        for t in range(cur_t, L):
            ok, rel = _step_rel(t, rel)
            if not ok:
                return False, None, f"right_transient_collision_at_{t}"

    term_lbls = prof.terminal_labels()
    out_vec = [0] * W_M
    for q_L, z_L in rel:
        out_vec[z_L] = int(term_lbls[q_L])
    return True, out_vec, "verified"


def canonicalize_start_zero(
    M: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    z0: int,
    out_vec: list[int],
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Swap `0 <-> z0` so the stationary table always starts at state `0`."""
    W = len(M)
    if z0 == 0:
        return [tuple(int(v) for v in row) for row in M], [int(y) for y in out_vec]
    perm = list(range(W))
    perm[0], perm[z0] = z0, 0
    # `new_id = perm[old_id]` (inv == perm since transposition):
    M_new = [tuple(perm[M[perm[new_i]][x]] for x in range(len(M[0]))) for new_i in range(W)]
    out_new = [int(out_vec[perm[new_i]]) for new_i in range(W)]
    return M_new, out_new


def eval_recursive_grammar_on_table(
    T: list[tuple[int, ...]],
    Y: list[int],
    L: int,
    seed: int,
) -> int:
    """Evaluate a deterministic recursive block-substitution word of exact length `L` (`10^9`)
    in `O(alpha * log_2 L)` map compositions on any stationary table `(T, Y)` starting at `0`.
    Provides an independent raw-vs-compressed execution check at `L = 10^9`!
    """
    n = len(T)
    alpha = len(T[0])
    rng = random.Random(f"ad217q-rec-grammar-{seed}-{alpha}")
    # Build bottom-up binary block maps `B_k[sym]` of length `2^k`:
    # Level 0: single letters `0..alpha-1`
    maps = [tuple(T[s][a] for s in range(n)) for a in range(alpha)]
    # Decompose `L` in binary, evolving deterministic substitution rules per level:
    cur_state = 0
    rem = L
    lvl = 0
    while rem > 0:
        if rem & 1:
            sym = rng.randrange(alpha)
            cur_state = maps[sym][cur_state]
        rem >>= 1
        if rem > 0:
            nxt_maps = []
            for a in range(alpha):
                left_a = (a + rng.randrange(alpha)) % alpha
                right_a = (a * 2 + 1 + rng.randrange(alpha)) % alpha
                m_l = maps[left_a]
                m_r = maps[right_a]
                nxt_maps.append(tuple(m_r[m_l[s]] for s in range(n)))
            maps = nxt_maps
        lvl += 1
    return int(Y[cur_state])


# ==============================================================================
# 3. Exclusion Certificates (Equality Signatures, Output Conflicts, Complete Search)
# ==============================================================================


def _row_eq_pattern(row: tuple[int, ...]) -> tuple[int, ...]:
    return canonical_tuple(row)


def _equality_pairs_mask(row: tuple[int, ...]) -> int:
    """Bitmask of pairs `(a < b)` where `row[a] == row[b]`."""
    alpha = len(row)
    mask = 0
    bit = 0
    for a in range(alpha):
        for b in range(a + 1, alpha):
            if row[a] == row[b]:
                mask |= 1 << bit
            bit += 1
    return mask


def _max_bipartite_matching(adj: list[list[int]], n_right: int) -> int:
    match_r = [-1] * n_right

    def _dfs(u: int, vis: list[bool]) -> bool:
        for v in adj[u]:
            if not vis[v]:
                vis[v] = True
                if match_r[v] < 0 or _dfs(match_r[v], vis):
                    match_r[v] = u
                    return True
        return False

    matched = 0
    for u in range(len(adj)):
        if _dfs(u, [False] * n_right):
            matched += 1
    return matched


def check_signature_and_terminal_exclusions(
    prof: AnonymousLayeredProfile,
) -> tuple[bool, str, dict[str, Any]]:
    """Check sound, relabeling-invariant necessary conditions for ANY width-`W` 1-symbol
    stationary machine `(M : [W] x [alpha] -> [W], z0, out)`:
      1. `incompatible_equality_signature`:
         - Across all full-width `(W -> W)` steps: row letter-equality pattern multiset MUST
           be identical (Lean Theorem `full_width_step_incompatible_signature_excludes`), and
           column in-degree tuple multiset MUST be identical.
         - Dominance of any `(W -> W)` step `t_star` against any `(W -> W')` step `t`:
           rows of `M` (bijective with `Q_{t_star}`) must admit a size-`W` matching into `Q_t`
           where every equality in `M`'s row also holds in `delta_t`'s row.
         - Alternating `(W -> W' -> W)` step `t -> t+1 -> t+2`:
           `Q_{t+1}` (size `W'`) must admit a size-`W'` injective matching into `Q_t` (size `W`)
           where `(delta_{t+1}[c][a] == delta_{t+1}[c][b]) => (delta_t[i][a] == delta_t[i][b])`.
      2. `output_conflict` (direct terminal fiber-capacity conflict):
         - When `width(L - 1) == W`, all `W` states of `M` are bijectively occupied at `L - 1`,
           and distinct terminal states `u in Q_L` occupy nonempty disjoint output fibers
           `S_L(u) subseteq [W]` (`sum_u |S_L(u)| <= W`). For each `u in Q_L`, let `req(u)` be
           the maximum number of distinct entries required on a single row of `M` mapping all
           letters into `u` (lower-bounded by `1`, and when a `(W -> W)` step forces minimum
           row distinctness `d_min`, any constant-into-`u` row at `L - 1` forces `|S_L(u)| >= d_min`!).
           More tightly, if a `(W -> W)` step fixes `M`'s row distinct-target counts sorted as
           `d_sorted[0] <= d_sorted[1] <= ... <= d_sorted[W-1]`, and `k_u` rows of `Q_{L-1}` map
           ALL `alpha` letters to the SAME terminal class `u in Q_L`, those `k_u` rows of `M`
           require `|S_L(u)| >= max(1, min_distinct_for_k_u_rows)`!
    """
    W = prof.peak_width
    L = prof.L
    alpha = prof.alpha
    step_times = [t for t in prof.candidate_times if t < L]

    full_to_full: list[tuple[int, tuple[tuple[int, ...], ...]]] = []
    full_sources: list[tuple[int, int, tuple[tuple[int, ...], ...]]] = []
    for t in step_times:
        wt = prof.width(t)
        if wt == W:
            wt1 = prof.width(t + 1)
            dt = prof.step_table(t)
            full_sources.append((t, wt1, dt))
            if wt1 == W:
                full_to_full.append((t, dt))

    # 1A: Compare row equality multisets across all `(W -> W)` steps:
    if len(full_to_full) >= 2:
        t0, dt0 = full_to_full[0]
        row_sig0 = tuple(sorted(_row_eq_pattern(r) for r in dt0))
        for t1, dt1 in full_to_full[1:]:
            row_sig1 = tuple(sorted(_row_eq_pattern(r) for r in dt1))
            if row_sig1 != row_sig0:
                return (
                    True,
                    "incompatible_equality_signature",
                    {
                        "subkind": "full_to_full_row_equality_mismatch",
                        "step_a": t0,
                        "step_b": t1,
                        "W": W,
                    },
                )

    # 1B: Compare `(W -> W)` row equalities against any `(W -> W')` full-source step via matching:
    if full_to_full:
        t_star, dt_star = full_to_full[0]
        masks_star = [_equality_pairs_mask(r) for r in dt_star]
        for t_cur, wt1, dt_cur in full_sources:
            if wt1 == W:
                continue
            # However, check terminal `t_cur == L - 1` separately if it's an output-fiber conflict!
            masks_cur = [_equality_pairs_mask(r) for r in dt_cur]
            adj = [
                [j for j in range(W) if (masks_star[i] & masks_cur[j]) == masks_star[i]]
                for i in range(W)
            ]
            # Wait: let's double-check direction of implication!
            # At ANY step `t_cur` with `|Q_{t_cur}| = W` and `|Q_{t_cur+1}| = wt1 < W`:
            # If `delta_{t_cur}(j, a) != delta_{t_cur}(j, b)`, then `M(phi(j), a) != M(phi(j), b)`!
            # Contrapositive: `M(phi(j), a) == M(phi(j), b) ==> delta_{t_cur}(j, a) == delta_{t_cur}(j, b)`!
            # That means `masks_star[i]` (equalities of `M`) MUST BE A SUBSET of `masks_cur[j]`
            # (`(masks_star[i] & masks_cur[j]) == masks_star[i]`)! YES — 100% SOUND!
            m_sz = _max_bipartite_matching(adj, W)
            if m_sz < W:
                reason = "output_conflict" if t_cur == L - 1 else "incompatible_equality_signature"
                return (
                    True,
                    reason,
                    {
                        "subkind": "full_source_row_equality_dominance_mismatch",
                        "step_full_to_full": t_star,
                        "step_full_source": t_cur,
                        "target_width": wt1,
                        "max_matching": m_sz,
                        "W": W,
                    },
                )

    # 1C: Alternating `(W -> W' -> W)` equality compatibility matching:
    step_set = set(step_times)
    for t in step_times:
        if t + 1 not in step_set:
            continue
        if prof.width(t) == W and prof.width(t + 2) == W:
            wt1 = prof.width(t + 1)
            dt0 = prof.step_table(t)
            dt1 = prof.step_table(t + 1)
            masks0 = [_equality_pairs_mask(r) for r in dt0]
            masks1 = [_equality_pairs_mask(r) for r in dt1]
            # Every `c in Q_{t+1}` has `i in S_{t+1}(c) subseteq Q_t` satisfying
            # `M(i, a) == M(i, b) <=> delta_{t+1}(c, a) == delta_{t+1}(c, b)`,
            # and `M(i, a) == M(i, b) ==> delta_t(i, a) == delta_t(i, b)`,
            # so `masks1[c]` MUST be a subset of `masks0[i]`!
            adj = [
                [i for i in range(W) if (masks1[c] & masks0[i]) == masks1[c]]
                for c in range(wt1)
            ]
            m_sz = _max_bipartite_matching(adj, W)
            if m_sz < wt1:
                return (
                    True,
                    "incompatible_equality_signature",
                    {
                        "subkind": "alternating_two_step_row_equality_mismatch",
                        "step_t": t,
                        "mid_width": wt1,
                        "max_matching": m_sz,
                        "W": W,
                    },
                )

    # 1D: Column fiber-size multiset check across `(W -> W)` steps:
    if len(full_to_full) >= 2:
        t0, dt0 = full_to_full[0]

        def _col_sig(dt: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
            cnts = [[0] * alpha for _ in range(W)]
            for r in dt:
                for x in range(alpha):
                    cnts[r[x]][x] += 1
            return tuple(sorted(tuple(c) for c in cnts))

        cs0 = _col_sig(dt0)
        for t1, dt1 in full_to_full[1:]:
            if _col_sig(dt1) != cs0:
                return (
                    True,
                    "incompatible_equality_signature",
                    {
                        "subkind": "full_to_full_column_indegree_mismatch",
                        "step_a": t0,
                        "step_b": t1,
                        "W": W,
                    },
                )

    # 2: Direct terminal output-fiber capacity check when `width(L - 1) == W` and `full_to_full` exists:
    if full_to_full and prof.width(L - 1) == W:
        _, dt_star = full_to_full[0]
        row_distinct_sorted = sorted(len(set(r)) for r in dt_star)
        dt_last = prof.step_table(L - 1)
        w_L = prof.width(L)
        const_into_u = [0] * w_L
        for r in dt_last:
            if len(set(r)) == 1:
                const_into_u[r[0]] += 1
        # Suppose `k_u` rows of `Q_{L-1}` map all letters into `u in Q_L`.
        # Any `k` distinct rows of `M` have at least one row with `>= row_distinct_sorted[k - 1]`
        # distinct target states in `[W]`, ALL of which must lie inside `S_L(u)`!
        min_fiber_sum = 0
        for u in range(w_L):
            ku = const_into_u[u]
            req_u = row_distinct_sorted[ku - 1] if ku > 0 else 1
            min_fiber_sum += req_u
        if min_fiber_sum > W:
            return (
                True,
                "output_conflict",
                {
                    "subkind": "terminal_output_fiber_pigeonhole",
                    "terminal_classes": w_L,
                    "min_required_states": min_fiber_sum,
                    "W": W,
                },
            )

    return False, "", {}


# ==============================================================================
# 4. Constructive Periodic Folding + Symmetry-Broken Anchor Alignment Search
# ==============================================================================


def _try_periodic_congruence_fold(
    prof: AnonymousLayeredProfile,
    period: int,
    max_merge_attempts: int = 2_000,
) -> tuple[list[tuple[int, ...]], list[int]] | None:
    """Fold the finite minimal layered template of period `lcm(p_joint, period)` down to width `W`
    using symmetry-broken cross-layer Union-Find congruence closure (capping merge attempts).
    Returns certified `(M, out)` of width `W` starting at `0` if successful, else `None`.
    """
    W = prof.peak_width
    L = prof.L
    alpha = prof.alpha
    p_tpl = lcm(prof.p_joint, period)
    if p_tpl > 60:
        return None

    if L <= prof.h_A + 2 * p_tpl + prof.h_B + 2:
        times = list(range(L + 1))
        next_time_list: dict[int, list[int]] = {t: [t + 1] for t in range(L)}
        anchor_t = prof.first_peak_time
    else:
        rem_start = L - prof.h_B - ((L - prof.h_B - prof.h_A) % p_tpl)
        while rem_start > L - prof.h_B:
            rem_start -= p_tpl
        if rem_start <= prof.h_A + p_tpl:
            return None
        left_and_loop = list(range(prof.h_A + p_tpl))
        right_tail = list(range(rem_start, L + 1))
        times = left_and_loop + right_tail
        next_time_list = {}
        for t in range(prof.h_A + p_tpl - 1):
            next_time_list[t] = [t + 1]
        # Loop back to `h_A` AND branch to `rem_start` (identical `(A, B)` phase mod `p_tpl`):
        next_time_list[prof.h_A + p_tpl - 1] = [prof.h_A, rem_start]
        for t in range(rem_start, L):
            next_time_list[t] = [t + 1]
        anchor_t = next(
            (t for t in range(prof.h_A, prof.h_A + p_tpl) if prof.width(t) == W),
            prof.first_peak_time,
        )

    node_id: dict[tuple[int, int], int] = {}
    node_layer_idx: list[int] = []
    layer_nodes: list[list[int]] = []
    time_to_lidx: dict[int, int] = {}
    total_nodes = 0
    for lidx, t in enumerate(times):
        time_to_lidx[t] = lidx
        wt = prof.width(t)
        ln = []
        for q in range(wt):
            node_id[(t, q)] = total_nodes
            node_layer_idx.append(lidx)
            ln.append(total_nodes)
            total_nodes += 1
        layer_nodes.append(ln)

    # Precompute outgoing transition tuples per node (may have 2 branches at loop->tail splice):
    out_tuples: list[list[tuple[int, ...]]] = [[] for _ in range(total_nodes)]
    for t in times:
        if t == L:
            continue
        dt = prof.step_table(t)
        for nt in next_time_list[t]:
            for q, row in enumerate(dt):
                out_tuples[node_id[(t, q)]].append(tuple(node_id[(nt, row[x])] for x in range(alpha)))

    # Initial Union-Find state: identify `(h_A, q)` with `(rem_start, q)` when segmented:
    init_parent = list(range(total_nodes))
    init_layer_mask = [1 << node_layer_idx[u] for u in range(total_nodes)]

    def _merge_state(
        par: list[int],
        lmask: list[int],
        rep_out: list[tuple[int, ...] | None],
        pairs: list[tuple[int, int]],
    ) -> bool:
        q_m = collections.deque(pairs)
        while q_m:
            a, b = q_m.popleft()
            while par[a] != a:
                a = par[a]
            while par[b] != b:
                b = par[b]
            if a == b:
                continue
            # Reject immediately if `a` and `b` share any layer (prevents same-layer & terminal collisions!):
            if lmask[a] & lmask[b]:
                return False
            if a > b:
                a, b = b, a
            par[b] = a
            lmask[a] |= lmask[b]
            oa = rep_out[a]
            ob = rep_out[b]
            if oa is not None and ob is not None:
                for x in range(alpha):
                    q_m.append((oa[x], ob[x]))
            elif oa is None and ob is not None:
                rep_out[a] = ob
        return True

    init_rep_out: list[tuple[int, ...] | None] = [
        ot[0] if ot else None for ot in out_tuples
    ]
    seed_pairs: list[tuple[int, int]] = []
    for u, ot in enumerate(out_tuples):
        if len(ot) == 2:
            for x in range(alpha):
                seed_pairs.append((ot[0][x], ot[1][x]))
    if L > prof.h_A + 2 * p_tpl + prof.h_B + 2:
        rem_start = times[prof.h_A + p_tpl]
        for q in range(prof.width(prof.h_A)):
            seed_pairs.append((node_id[(prof.h_A, q)], node_id[(rem_start, q)]))

    if not _merge_state(init_parent, init_layer_mask, init_rep_out, seed_pairs):
        return None

    # Fix the `W` nodes of `anchor_t` as the `W` distinct stationary classes (breaks `S_W` symmetry!):
    anchor_lidx = time_to_lidx[anchor_t]
    anchor_roots: list[int] = []
    for u in layer_nodes[anchor_lidx]:
        r = u
        while init_parent[r] != r:
            r = init_parent[r]
        anchor_roots.append(r)
    if len(set(anchor_roots)) != W:
        return None

    # Order layers radially outward from `anchor_lidx` (`anchor+1, anchor+2, ..., anchor-1, ...`)
    # so cross-layer merges cascade immediately along outgoing transitions!
    n_layers = len(times)
    ordered_layers = (
        list(range(anchor_lidx + 1, n_layers)) + list(range(anchor_lidx - 1, -1, -1))
    )
    ordered_nodes = [u for lidx in ordered_layers for u in layer_nodes[lidx]]

    attempts = 0
    solution: tuple[list[tuple[int, ...]], list[int]] | None = None

    def _dfs_fold(
        par: list[int],
        lmask: list[int],
        rep_out: list[tuple[int, ...] | None],
        c_roots: list[int],
        scan_idx: int,
    ) -> bool:
        nonlocal attempts, solution
        if attempts >= max_merge_attempts:
            return True
        cur_roots = []
        for r in c_roots:
            while par[r] != r:
                r = par[r]
            cur_roots.append(r)
        if len(set(cur_roots)) != W:
            return False

        # Find next node not yet merged into one of the `W` anchor classes:
        root_set = set(cur_roots)
        nxt_u = -1
        nxt_scan = scan_idx
        while nxt_scan < len(ordered_nodes):
            u = ordered_nodes[nxt_scan]
            ru = u
            while par[ru] != ru:
                ru = par[ru]
            if ru not in root_set:
                nxt_u = ru
                break
            nxt_scan += 1

        if nxt_u < 0:
            # Every node in the finite periodic template is merged into the `W` classes!
            start_r = node_id[(0, 0)]
            while par[start_r] != start_r:
                start_r = par[start_r]
            # Put `start_r` at index 0:
            ordered_c = [start_r] + [r for r in cur_roots if r != start_r]
            r_to_idx = {r: idx for idx, r in enumerate(ordered_c)}
            M_cand: list[tuple[int, ...]] = []
            for r in ordered_c:
                ro = rep_out[r]
                if ro is None:
                    M_cand.append((0,) * alpha)
                else:
                    row_c = []
                    for x in range(alpha):
                        vx = ro[x]
                        while par[vx] != vx:
                            vx = par[vx]
                        row_c.append(r_to_idx[vx])
                    M_cand.append(tuple(row_c))
            ok, out_v, _ = verify_stationary_candidate_exact(prof, M_cand, 0)
            if ok and out_v is not None:
                solution = (M_cand, out_v)
                return True
            return False

        u_mask = lmask[nxt_u]
        u_out = rep_out[nxt_u]
        u_eq = _equality_pairs_mask(u_out) if u_out is not None else (1 << 10) - 1
        for target_r in cur_roots:
            if lmask[target_r] & u_mask:
                continue
            # Quick necessary check: if both have outgoing tuples, any already-equal pair in one
            # cannot map to same-layer distinct nodes in the other!
            t_out = rep_out[target_r]
            if u_out is not None and t_out is not None:
                conflict = False
                for x in range(alpha):
                    ax = u_out[x]
                    while par[ax] != ax:
                        ax = par[ax]
                    bx = t_out[x]
                    while par[bx] != bx:
                        bx = par[bx]
                    if ax != bx and (lmask[ax] & lmask[bx]):
                        conflict = True
                        break
                if conflict:
                    continue
            attempts += 1
            if attempts > max_merge_attempts:
                return True
            p_copy = par[:]
            m_copy = lmask[:]
            o_copy = rep_out[:]
            if _merge_state(p_copy, m_copy, o_copy, [(target_r, nxt_u)]):
                if _dfs_fold(p_copy, m_copy, o_copy, cur_roots, nxt_scan + 1):
                    return True
            _ = u_eq
        return False

    _dfs_fold(init_parent, init_layer_mask, init_rep_out, anchor_roots, 0)
    return solution


def _complete_anchor_bipartite_search(
    prof: AnonymousLayeredProfile,
    max_nodes: int,
) -> dict[str, Any]:
    """Symmetry-broken anchor-layer alignment search up to state relabeling (`phi_{t0} = id_{[W]}`).
    Handles BOTH:
      - Case A: Adjacent full-width pair `|Q_{t0}| = |Q_{t0+1}| = W` (`pi = phi_{t0+1} in S_W`
        uniquely determines `M(i, x) = pi[delta_{t0}[i][x]]`!).
      - Case B: Alternating full-width pair `|Q_{t0}| = W, |Q_{t0+1}| = W' < W, |Q_{t0+2}| = W`
        for small `W` (`W <= 8`), enumerating all valid subset partitions `{S_{t0+1}(c)}`,
        transitions `M`, and bijections `phi_{t0+2} in S_W`!
    """
    W = prof.peak_width
    L = prof.L
    alpha = prof.alpha
    step_times = [t for t in prof.candidate_times if t < L]
    step_set = set(step_times)

    # Prefer interior `(W -> W -> W -> W)` anchor (`t - 1, t, t + 1, t + 2` all width `W`),
    # else `(W -> W -> W)`, else any `(W -> W)`:
    anchor_ww: int | None = None
    anchor_www = False
    best_rank = -1
    for t in step_times:
        if prof.width(t) == W and prof.width(t + 1) == W:
            has_next = (t + 1 in step_set) and (prof.width(t + 2) == W)
            has_prev = (t - 1 in step_set) and (prof.width(t - 1) == W)
            in_int = int(t >= prof.h_A)
            rk = (int(has_next and has_prev), int(has_next), in_int)
            rank_val = rk[0] * 4 + rk[1] * 2 + rk[2]
            if rank_val > best_rank:
                best_rank = rank_val
                anchor_ww = t
                anchor_www = has_next
                if rank_val == 7:
                    break

    nodes = 0
    interior_tables_tested = 0
    collision_witnesses = 0

    if anchor_ww is not None:
        t0 = anchor_ww
        dt0 = prof.step_table(t0)
        has_t1 = (t0 + 1) < L
        dt1 = prof.step_table(t0 + 1) if has_t1 else None
        w2 = prof.width(t0 + 2) if has_t1 else 0
        has_prev_w = (t0 >= 1) and (prof.width(t0 - 1) == W)
        dt_prev = prof.step_table(t0 - 1) if has_prev_w else None

        # Candidate images `pi[j] in [0..W-1]` for `j in Q_{t0+1}`:
        if dt1 is not None and w2 == W:
            if dt_prev is not None:
                # 2-step digraph isomorphism `(dt_prev, dt0) <-> (dt0, dt1)` via `(phi_{-1}, id, pi, phi_2)`!
                # Refine invariant node colors on `Q_{t0}` and `Q_{t0+1}` synchronously:
                def _indeg(dt_m: tuple[tuple[int, ...], ...]) -> list[tuple[int, ...]]:
                    cnt = [[0] * alpha for _ in range(W)]
                    for r in dt_m:
                        for x in range(alpha):
                            cnt[r[x]][x] += 1
                    return [tuple(c) for c in cnt]

                indeg_prev = _indeg(dt_prev)
                indeg_0 = _indeg(dt0)
                col_i = [(_row_eq_pattern(dt0[i]), indeg_prev[i]) for i in range(W)]
                col_j = [(_row_eq_pattern(dt1[j]), indeg_0[j]) for j in range(W)]

                # Also refine via predecessor row-equality multisets & successor in-degree multisets:
                eq_prev = [_row_eq_pattern(dt_prev[q]) for q in range(W)]
                eq_0 = [_row_eq_pattern(dt0[i]) for i in range(W)]
                indeg_1 = _indeg(dt1)
                for _ in range(4):
                    pred_i: list[list[list[Any]]] = [[[] for _ in range(alpha)] for _ in range(W)]
                    pred_j: list[list[list[Any]]] = [[[] for _ in range(alpha)] for _ in range(W)]
                    for q in range(W):
                        for x in range(alpha):
                            pred_i[dt_prev[q][x]][x].append(eq_prev[q])
                    for i in range(W):
                        for x in range(alpha):
                            pred_j[dt0[i][x]][x].append(eq_0[i])
                    nxt_i = [
                        (
                            col_i[i],
                            tuple(tuple(sorted(pred_i[i][x])) for x in range(alpha)),
                            tuple(indeg_0[dt0[i][x]] for x in range(alpha)),
                        )
                        for i in range(W)
                    ]
                    nxt_j = [
                        (
                            col_j[j],
                            tuple(tuple(sorted(pred_j[j][x])) for x in range(alpha)),
                            tuple(indeg_1[dt1[j][x]] for x in range(alpha)),
                        )
                        for j in range(W)
                    ]
                    # Compress to shared integer IDs across `nxt_i + nxt_j`:
                    vocab = {k: idx for idx, k in enumerate(dict.fromkeys(nxt_i + nxt_j))}
                    new_ci = [vocab[k] for k in nxt_i]
                    new_cj = [vocab[k] for k in nxt_j]
                    if new_ci == col_i and new_cj == col_j:
                        break
                    col_i, col_j = new_ci, new_cj

                if sorted(col_i) != sorted(col_j):
                    return {
                        "found": False,
                        "complete": True,
                        "nodes": 0,
                        "interior_tables_tested": 0,
                        "collision_witnesses": 0,
                        "exclusion_kind": "incompatible_equality_signature",
                    }
                domains = [[i for i in range(W) if col_i[i] == col_j[j]] for j in range(W)]
            else:
                sig0 = [_row_eq_pattern(r) for r in dt0]
                sig1 = [_row_eq_pattern(r) for r in dt1]
                domains = [[i for i in range(W) if sig0[i] == sig1[j]] for j in range(W)]
        elif dt1 is not None:
            m0 = [_equality_pairs_mask(r) for r in dt0]
            m1 = [_equality_pairs_mask(r) for r in dt1]
            domains = [[i for i in range(W) if (m0[i] & m1[j]) == m0[i]] for j in range(W)]
        else:
            domains = [list(range(W)) for _ in range(W)]

        if any(len(d) == 0 for d in domains):
            return {
                "found": False,
                "complete": True,
                "nodes": 0,
                "interior_tables_tested": 0,
                "collision_witnesses": 0,
                "exclusion_kind": "incompatible_equality_signature",
            }

        # Filter candidate `z0` using `t = 0` row distinctness when `L >= 1`:
        dt_zero = prof.step_table(0)
        m_zero = _equality_pairs_mask(dt_zero[0])

        found_solution: tuple[list[tuple[int, ...]], list[int]] | None = None
        capped = False

        # Coupled `pi` + `phi2` propagation + exact pairwise kernel check:
        def _propagate_and_search(
            cur_pi: list[int],
            cur_used_pi: list[bool],
            cur_phi2: list[int],
            cur_used_phi2: list[bool],
            newly_set: list[int],
        ) -> bool:
            nonlocal nodes, interior_tables_tested, collision_witnesses, found_solution, capped
            if nodes >= max_nodes:
                capped = True
                return True

            # Deterministic forward propagation loop (`phi2[dt1[j][x]] == pi[dt0[pi[j]][x]]`):
            if dt1 is not None and w2 == W:
                changed = True
                while changed:
                    changed = False
                    for j_a in range(W):
                        pj = cur_pi[j_a]
                        if pj < 0:
                            continue
                        r_dt1 = dt1[j_a]
                        r_dt0 = dt0[pj]
                        for x in range(alpha):
                            k2 = r_dt1[x]
                            mid = r_dt0[x]
                            pmid = cur_pi[mid]
                            p2k = cur_phi2[k2]
                            if pmid >= 0:
                                if p2k < 0:
                                    if cur_used_phi2[pmid]:
                                        return False
                                    cur_phi2[k2] = pmid
                                    cur_used_phi2[pmid] = True
                                    changed = True
                                elif p2k != pmid:
                                    return False
                            elif p2k >= 0:
                                if cur_used_pi[p2k] or (p2k not in domains[mid]):
                                    return False
                                cur_pi[mid] = p2k
                                cur_used_pi[p2k] = True
                                newly_set.append(mid)
                                changed = True

            # Check exact pairwise kernel consistency for all newly assigned variables against all assigned:
            if dt1 is not None and newly_set:
                assigned_js = [j_a for j_a in range(W) if cur_pi[j_a] >= 0]
                if w2 == W:
                    for j1 in newly_set:
                        r1_1 = dt1[j1]
                        r0_1 = dt0[cur_pi[j1]]
                        for j2 in assigned_js:
                            r1_2 = dt1[j2]
                            r0_2 = dt0[cur_pi[j2]]
                            for x1 in range(alpha):
                                v1 = r1_1[x1]
                                u1 = r0_1[x1]
                                for x2 in range(alpha):
                                    if (v1 == r1_2[x2]) != (u1 == r0_2[x2]):
                                        return False
                else:
                    for j1 in newly_set:
                        r1_1 = dt1[j1]
                        r0_1 = dt0[cur_pi[j1]]
                        for j2 in assigned_js:
                            r1_2 = dt1[j2]
                            r0_2 = dt0[cur_pi[j2]]
                            for x1 in range(alpha):
                                v1 = r1_1[x1]
                                u1 = r0_1[x1]
                                for x2 in range(alpha):
                                    if v1 != r1_2[x2] and u1 == r0_2[x2]:
                                        return False

            unassigned_js = [j_u for j_u in range(W) if cur_pi[j_u] < 0]
            if not unassigned_js:
                M_cand = [tuple(cur_pi[dt0[i][x]] for x in range(alpha)) for i in range(W)]
                interior_tables_tested += 1
                for z0 in range(W):
                    if (_equality_pairs_mask(M_cand[z0]) & m_zero) != _equality_pairs_mask(M_cand[z0]):
                        collision_witnesses += 1
                        continue
                    ok, out_v, _ = verify_stationary_candidate_exact(prof, M_cand, z0)
                    if ok and out_v is not None:
                        found_solution = canonicalize_start_zero(M_cand, z0, out_v)
                        return True
                    collision_witnesses += 1
                return False

            trigger_score = [0] * W
            if dt1 is not None and w2 == W:
                for j_a in range(W):
                    pj = cur_pi[j_a]
                    if pj >= 0:
                        for x in range(alpha):
                            trigger_score[dt0[pj][x]] += 1

            best_j = -1
            best_opts: list[int] = []
            best_key = (W + 1, 1)
            for j_u in unassigned_js:
                opts = [ci for ci in domains[j_u] if not cur_used_pi[ci]]
                if not opts:
                    return False
                ky = (len(opts), -trigger_score[j_u])
                if ky < best_key:
                    best_key = ky
                    best_j = j_u
                    best_opts = opts

            for cand_i in best_opts:
                nodes += 1
                if nodes > max_nodes:
                    capped = True
                    return True
                nxt_pi = cur_pi[:]
                nxt_used_pi = cur_used_pi[:]
                nxt_phi2 = cur_phi2[:]
                nxt_used_phi2 = cur_used_phi2[:]
                nxt_pi[best_j] = cand_i
                nxt_used_pi[cand_i] = True
                if _propagate_and_search(
                    nxt_pi, nxt_used_pi, nxt_phi2, nxt_used_phi2, [best_j]
                ):
                    return True
            return False

        _propagate_and_search([-1] * W, [False] * W, [-1] * W, [False] * W, [])
        if found_solution is not None:
            return {
                "found": True,
                "M": found_solution[0],
                "out": found_solution[1],
                "complete": not capped,
                "nodes": nodes,
                "anchor_step": t0,
                "anchor_www": anchor_www,
            }
        if not capped:
            # Distinguish `output_conflict` (interior-consistent `M` existed, all `(M, z0)`
            # collided on transient/terminal outputs) vs `complete_alignment_search` (`0`
            # alignments survived even the local full-width transitions!):
            exc_kind = (
                "output_conflict"
                if interior_tables_tested > 0
                else "complete_alignment_search"
            )
            return {
                "found": False,
                "complete": True,
                "nodes": nodes,
                "interior_tables_tested": interior_tables_tested,
                "collision_witnesses": collision_witnesses,
                "exclusion_kind": exc_kind,
                "anchor_step": t0,
            }
        return {
            "found": False,
            "complete": False,
            "nodes": nodes,
            "interior_tables_tested": interior_tables_tested,
            "collision_witnesses": collision_witnesses,
            "exclusion_kind": None,
        }

    # Case B: No adjacent `(W -> W)` pair exists! Check for alternating `(W -> W' -> W)` with small W:
    alt_t0: int | None = None
    for t in step_times:
        if (t + 1) in step_set and prof.width(t) == W and prof.width(t + 2) == W:
            alt_t0 = t
            if t >= prof.h_A:
                break

    if alt_t0 is not None and W <= 7:
        # Complete symmetry-broken search fixing `phi_{alt_t0} = id_{[W]}`:
        # Every state `i in [W]` is assigned either `cls_of[i] in [0..W'-1]` (nonempty subsets
        # `S_{t0+1}(c)`) or `cls_of[i] = -1` (unreached at `t0 + 1`).
        # For `i` with `cls_of[i] = c >= 0`, `M[i][x] = phi2[dt1[c][x]]` AND simultaneously
        # `cls_of[M[i][x]] == dt0[i][x]`!
        # Wait — LOOK AT THAT CONSTRAINT:
        # For EVERY `i` with `cls_of[i] = c >= 0` and EVERY `x`:
        # `M[i][x]` is BOTH `phi2[dt1[c][x]]` AND must lie in `S_{t0+1}(dt0[i][x])`, i.e.:
        # `cls_of[phi2[dt1[c][x]]] == dt0[i][x]`!!
        t0 = alt_t0
        w1 = prof.width(t0 + 1)
        dt0 = prof.step_table(t0)
        dt1 = prof.step_table(t0 + 1)
        masks0 = [_equality_pairs_mask(r) for r in dt0]
        masks1 = [_equality_pairs_mask(r) for r in dt1]

        allowed_classes: list[list[int]] = []
        for i in range(W):
            ac = [-1] + [c for c in range(w1) if (masks1[c] & masks0[i]) == masks1[c]]
            allowed_classes.append(ac)

        cls_of = [-2] * W
        phi2 = [-1] * W
        used_phi2 = [False] * W
        found_alt: tuple[list[tuple[int, ...]], list[int]] | None = None
        capped = False

        def _enum_unassigned_rows(
            unassigned_rows: list[int],
            idx_u: int,
            M_rows: list[tuple[int, ...]],
            c_buckets: list[list[int]],
        ) -> bool:
            nonlocal nodes, interior_tables_tested, collision_witnesses, found_alt, capped
            if nodes >= max_nodes:
                capped = True
                return True
            if idx_u == len(unassigned_rows):
                interior_tables_tested += 1
                for z0 in range(W):
                    ok, out_v, _ = verify_stationary_candidate_exact(prof, M_rows, z0)
                    if ok and out_v is not None:
                        found_alt = canonicalize_start_zero(M_rows, z0, out_v)
                        return True
                    collision_witnesses += 1
                return False

            r_i = unassigned_rows[idx_u]
            opts0 = c_buckets[dt0[r_i][0]]
            opts1 = c_buckets[dt0[r_i][1]]
            opts2 = c_buckets[dt0[r_i][2]] if alpha == 3 else [0]
            if alpha == 3:
                for a0 in opts0:
                    for a1 in opts1:
                        for a2 in opts2:
                            nodes += 1
                            if nodes > max_nodes:
                                capped = True
                                return True
                            M_rows[r_i] = (a0, a1, a2)
                            if _enum_unassigned_rows(unassigned_rows, idx_u + 1, M_rows, c_buckets):
                                return True
            return False

        def _enum_phi2(q2: int, c_buckets: list[list[int]]) -> bool:
            nonlocal nodes, capped
            if nodes >= max_nodes:
                capped = True
                return True
            if q2 == W:
                M_rows: list[tuple[int, ...]] = [()] * W
                unassigned: list[int] = []
                for i in range(W):
                    c = cls_of[i]
                    if c >= 0:
                        row = tuple(phi2[dt1[c][x]] for x in range(alpha))
                        # Must also satisfy `t0 -> t0 + 1`: `cls_of[row[x]] == dt0[i][x]`!
                        if any(cls_of[row[x]] != dt0[i][x] for x in range(alpha)):
                            return False
                        M_rows[i] = row
                    else:
                        unassigned.append(i)
                return _enum_unassigned_rows(unassigned, 0, M_rows, c_buckets)

            for img in range(W):
                if used_phi2[img]:
                    continue
                nodes += 1
                if nodes > max_nodes:
                    capped = True
                    return True
                phi2[q2] = img
                used_phi2[img] = True
                if _enum_phi2(q2 + 1, c_buckets):
                    return True
                used_phi2[img] = False
                phi2[q2] = -1
            return False

        def _enum_cls(i: int, remaining_empty: int, cnts: list[int]) -> bool:
            nonlocal nodes, capped
            if nodes >= max_nodes:
                capped = True
                return True
            if W - i < remaining_empty:
                return False
            if i == W:
                c_buckets = [[idx for idx in range(W) if cls_of[idx] == c] for c in range(w1)]
                return _enum_phi2(0, c_buckets)

            for c in allowed_classes[i]:
                nodes += 1
                if nodes > max_nodes:
                    capped = True
                    return True
                cls_of[i] = c
                was_zero = False
                if c >= 0:
                    was_zero = cnts[c] == 0
                    cnts[c] += 1
                if _enum_cls(i + 1, remaining_empty - (1 if was_zero else 0), cnts):
                    return True
                if c >= 0:
                    cnts[c] -= 1
                cls_of[i] = -2
            return False

        _enum_cls(0, w1, [0] * w1)
        if found_alt is not None:
            return {
                "found": True,
                "M": found_alt[0],
                "out": found_alt[1],
                "complete": not capped,
                "nodes": nodes,
                "anchor_step": t0,
                "anchor_www": False,
            }
        if not capped:
            exc_kind = (
                "output_conflict"
                if interior_tables_tested > 0
                else "complete_alignment_search"
            )
            return {
                "found": False,
                "complete": True,
                "nodes": nodes,
                "interior_tables_tested": interior_tables_tested,
                "collision_witnesses": collision_witnesses,
                "exclusion_kind": exc_kind,
                "anchor_step": t0,
            }

    return {
        "found": False,
        "complete": False,
        "nodes": nodes,
        "interior_tables_tested": interior_tables_tested,
        "collision_witnesses": collision_witnesses,
        "exclusion_kind": None,
    }


# ==============================================================================
# 5. Unified Anonymous Width-W Solver + Paired Two-Symbol Evaluator
# ==============================================================================


def solve_anonymous_width_w_folding(
    T_anon: list[tuple[int, ...]],
    Y_anon: list[int],
    L: int = HORIZON_1B,
    max_nodes: int = 25_000,
    try_paired_fallback: bool = True,
) -> dict[str, Any]:
    """Pure anonymous solver: takes ONLY `(T_anon, Y_anon, L)` (`start = 0`)."""
    t0_ns = time.perf_counter_ns()
    prof = AnonymousLayeredProfile(T_anon, Y_anon, L)
    W = prof.peak_width
    T_stat, Y_stat = prof.stationary_quotient()
    W_stat = len(T_stat)
    alpha = prof.alpha

    # Trivial `W == 1` or stationary baseline match `W_stat == W`:
    if W == 1:
        const_y = int(prof.terminal_labels()[0])
        M1 = [(0,) * alpha]
        Y1 = [const_y]
        ok, _, _ = verify_stationary_candidate_exact(prof, M1, 0)
        assert ok
        status = "baseline_match" if W_stat == 1 else "reduced_to_width_W"
        method = "trivial_width_1"
        M_best, Y_best = M1, Y1
        exc_kind = None
        exc_detail: dict[str, Any] = {}
        nodes_used = 0
    elif W_stat == W:
        ok, _, _ = verify_stationary_candidate_exact(prof, T_stat, 0)
        assert ok
        status = "baseline_match"
        method = "stationary_quotient"
        M_best, Y_best = T_stat, Y_stat
        exc_kind = None
        exc_detail = {}
        nodes_used = 0
    else:
        M_best, Y_best = T_stat, Y_stat
        status = "unsolved_budget_or_open"
        method = "stationary_fallback"
        exc_kind = None
        exc_detail = {}
        nodes_used = 0

        # Step 1: Fast signature & terminal pigeonhole exclusion certifier:
        is_exc, reason, detail = check_signature_and_terminal_exclusions(prof)
        if is_exc:
            status = "certified_excluded"
            method = reason
            exc_kind = reason
            exc_detail = detail
        else:
            # Step 2: Constructive periodic layered congruence folding (`P` from profile + `1..10`):
            cand_periods: list[int] = []
            for p_c in [1, prof.p_joint, *range(2, 11)]:
                if p_c >= 1 and p_c <= 16 and p_c not in cand_periods:
                    cand_periods.append(p_c)
            folded: tuple[list[tuple[int, ...]], list[int]] | None = None
            used_p = 0
            for p_c in cand_periods:
                res_f = _try_periodic_congruence_fold(prof, p_c)
                if res_f is not None:
                    folded = res_f
                    used_p = p_c
                    break

            if folded is not None:
                status = "reduced_to_width_W"
                method = f"periodic_congruence_fold_p{used_p}"
                M_best, Y_best = folded
            else:
                # Step 3: Symmetry-broken anchor-layer bipartite-kernel search (complete up to relabeling):
                bt = _complete_anchor_bipartite_search(prof, max_nodes=max_nodes)
                nodes_used = int(bt["nodes"])
                if bt["found"]:
                    status = "reduced_to_width_W"
                    method = "anchor_bipartite_kernel_alignment"
                    M_best, Y_best = bt["M"], bt["out"]
                elif bt["complete"] and bt["exclusion_kind"] is not None:
                    status = "certified_excluded"
                    method = str(bt["exclusion_kind"])
                    exc_kind = str(bt["exclusion_kind"])
                    exc_detail = {
                        "nodes": nodes_used,
                        "interior_tables_tested": bt["interior_tables_tested"],
                        "collision_witnesses": bt["collision_witnesses"],
                        "anchor_step": bt.get("anchor_step"),
                    }

    # Independent raw-vs-compressed verification on 2 recursive length-`L` grammars:
    for g_seed in (17, 29):
        raw_ans = eval_recursive_grammar_on_table(T_anon, Y_anon, L, g_seed)
        cmp_ans = eval_recursive_grammar_on_table(M_best, Y_best, L, g_seed)
        assert raw_ans == cmp_ans, f"Oracle mismatch on seed {g_seed}: {raw_ans} != {cmp_ans}"

    paired_info: dict[str, Any] | None = None
    if (
        try_paired_fallback
        and alpha == 3
        and (L % 2 == 0)
        and status != "baseline_match"
        and status != "reduced_to_width_W"
    ):
        T_pair = [
            tuple(T_anon[T_anon[s][x1]][x2] for x1 in range(3) for x2 in range(3))
            for s in range(len(T_anon))
        ]
        pair_res = solve_anonymous_width_w_folding(
            T_pair,
            Y_anon,
            L=L // 2,
            max_nodes=max(5_000, max_nodes // 2),
            try_paired_fallback=False,
        )
        paired_info = {
            "alphabet_size": 9,
            "horizon_pairs": L // 2,
            "two_step_lower_bound_W_pair": pair_res["exact_peak_W"],
            "paired_stationary_baseline_W": pair_res["stationary_baseline_W"],
            "paired_best_W": pair_res["best_one_table_W"],
            "paired_status": pair_res["status"],
            "paired_achieves_le_1sym_W": int(pair_res["best_one_table_W"]) <= W,
            "paired_achieves_exact_W_pair": int(pair_res["best_one_table_W"])
            == int(pair_res["exact_peak_W"]),
            "paired_table_entries_9x": 9 * int(pair_res["best_one_table_W"]),
            "one_symbol_baseline_entries_3x": 3 * W_stat,
            "requires_2symbol_input_buffer": True,
        }

    elapsed_us = (time.perf_counter_ns() - t0_ns) / 1000.0
    bit_stat = (max(1, W_stat) - 1).bit_length()
    bit_best = (max(1, len(M_best)) - 1).bit_length()
    return {
        "horizon": L,
        "alphabet_size": alpha,
        "raw_reachable_W": len(T_anon),
        "stationary_baseline_W": W_stat,
        "exact_peak_W": W,
        "best_one_table_W": len(M_best),
        "power_of_two_bit_crossing": bit_best < bit_stat,
        "bits_before": bit_stat,
        "bits_after": bit_best,
        "status": status,
        "method": method,
        "exclusion_kind": exc_kind,
        "exclusion_detail": exc_detail,
        "search_nodes": nodes_used,
        "joint_period": prof.p_joint,
        "h_A": prof.h_A,
        "h_B": prof.h_B,
        "paired_two_symbol_fallback": paired_info,
        "solve_us": round(elapsed_us, 2),
        "table": M_best,
        "labels": Y_best,
    }


# ==============================================================================
# 6. Pre-Inspection Benchmark Panels (`6,774` Bounded + `518` Challenges + `400` Novel)
# ==============================================================================


def _build_512_exploratory_counters() -> list[tuple[str, int, list[tuple[int, ...]], list[int]]]:
    """Reconstruct the 512 anonymous threshold counters from `Carbon_AD216Q/counters.py`."""
    cases: list[tuple[str, int, list[tuple[int, ...]], list[int]]] = []
    for i in range(512):
        g = random.Random(399216 + i)
        p = g.randint(2, 10)
        k = g.randint(1, 9)
        x = g.randrange(3)
        pos = g.randrange(2)
        shift = g.sample(range(1, p), 1)[0]
        P = list(range(p))
        g.shuffle(P)
        if P == list(range(p)):
            P = P[1:] + P[:1]
        T: list[tuple[int, ...]] = []
        Y: list[int] = []
        for h in range(k + 1):
            for r in range(p):
                T.append(
                    tuple(
                        min(k, h + int((j == x) == pos)) * p + (r + shift * (j == x)) % p
                        for j in range(3)
                    )
                )
                Y.append(r if h < k else P[r])
        T_a, Y_a, _ = anonymize_reachable_table(T, Y, f"ad217q-pre-counter-{i}")
        cases.append(("counter_512", i, T_a, Y_a))
    return cases


def _build_400_prefrozen_novel_holdout(
    bounded_sample: list[tuple[list[tuple[int, ...]], list[int]]],
) -> list[tuple[str, int, list[tuple[int, ...]], list[int]]]:
    """400 novel anonymous holdout machines across 4 held-out generator families with all
    non-zero state IDs and input alphabet columns permuted.
    """
    out: list[tuple[str, int, list[tuple[int, ...]], list[int]]] = []
    alpha_perms = [
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ]

    # Family 1 (100): Random anonymous ternary graphs (`n in 6..28`):
    for i in range(100):
        g = random.Random(f"ad217q-pre-F1-randgraph-{i}")
        n = g.randint(6, 28)
        T = [tuple(g.randrange(n) for _ in range(3)) for _ in range(n)]
        Y = [g.randrange(3) for _ in range(n)]
        ap = alpha_perms[g.randrange(6)]
        T_a, Y_a, _ = anonymize_reachable_table(T, Y, f"ad217q-pre-F1-anon-{i}", ap)
        out.append(("F1_anon_random_graphs", i, T_a, Y_a))

    # Family 2 (100): Anonymous periodic clocks & alternating bipartite oscillators:
    for i in range(100):
        g = random.Random(f"ad217q-pre-F2-clock-bipartite-{i}")
        if i < 50:
            # Alternating bipartite machine: even phase has `m_e` states, odd phase has `m_o` states!
            m_e = g.randint(3, 7)
            m_o = g.randint(2, m_e)
            T = []
            Y = []
            for e in range(m_e):
                T.append(tuple(m_e + ((e + x * (i % 3 + 1)) % m_o) for x in range(3)))
                Y.append(e % min(3, m_e))
            for o in range(m_o):
                # Non-uniform step back into even states:
                if o == 0 and (i % 2 == 0):
                    T.append((0, 0, 0))
                else:
                    T.append(tuple((o + x + (i % m_e)) % m_e for x in range(3)))
                Y.append(o % min(3, m_o))
        else:
            # Mod-m clock + saturating trigger with constant drift on EVERY letter:
            m = g.randint(3, 8)
            cap = g.randint(1, 3)
            d0 = g.randint(1, m - 1)
            T = []
            Y = []
            for c in range(cap + 1):
                for r in range(m):
                    T.append(
                        tuple(
                            min(cap, c + int(x == 0)) * m + (r + d0 + int(x == 2)) % m
                            for x in range(3)
                        )
                    )
                    Y.append((r + (1 if c == cap else 0)) % min(3, m))
        ap = alpha_perms[g.randrange(6)]
        T_a, Y_a, _ = anonymize_reachable_table(T, Y, f"ad217q-pre-F2-anon-{i}", ap)
        out.append(("F2_anon_clocks_and_bipartite", i, T_a, Y_a))

    # Family 3 (100): Anonymous lagged (`previous`) and 2-step delayed readouts:
    for i in range(100):
        base_T, base_Y = bounded_sample[i % len(bounded_sample)]
        # Previous-step output product `(q, prev_y)`:
        states = [(0, 0)]
        ix = {(0, 0): 0}
        T_lag: list[tuple[int, ...]] = []
        Y_lag: list[int] = []
        for q, py in states:
            row = []
            for v in base_T[q]:
                nxt = (v, base_Y[q])
                if nxt not in ix:
                    ix[nxt] = len(states)
                    states.append(nxt)
                row.append(ix[nxt])
            T_lag.append(tuple(row))
            Y_lag.append(py)
        g = random.Random(f"ad217q-pre-F3-lag-{i}")
        ap = alpha_perms[g.randrange(6)]
        T_a, Y_a, _ = anonymize_reachable_table(T_lag, Y_lag, f"ad217q-pre-F3-anon-{i}", ap)
        out.append(("F3_anon_lagged_readouts", i, T_a, Y_a))

    # Family 4 (100): Permuted-alphabet dihedral / cyclic group walks with threshold swap:
    for i in range(100):
        g = random.Random(f"ad217q-pre-F4-dihedral-{i}")
        m = g.randint(3, 6)  # D_m has 2*m elements `(rot, flip)`
        cap = g.randint(1, 2)
        # Letter 0: rotation by +1; Letter 1: reflection `( (-rot)%m, 1-flip )` + threshold bump;
        # Letter 2: rotation by +1 (or +2):
        rot2 = 1 if (i % 2 == 0) else (2 % m)
        T = []
        Y = []
        for c in range(cap + 1):
            for flip in range(2):
                for rot in range(m):
                    # Build transitions for 3 generators:
                    g0 = (c, flip, (rot + (1 if flip == 0 else -1)) % m)
                    g1 = (min(cap, c + 1), 1 - flip, (-rot) % m)
                    g2 = (c, flip, (rot + (rot2 if flip == 0 else -rot2)) % m)

                    def _enc(st: tuple[int, int, int]) -> int:
                        return (st[0] * 2 + st[1]) * m + st[2]

                    T.append((_enc(g0), _enc(g1), _enc(g2)))
                    lbl = (rot + 2 * flip) % 3
                    if c == cap:
                        lbl = (lbl + 1) % 3
                    Y.append(lbl)
        ap = alpha_perms[g.randrange(6)]
        T_a, Y_a, _ = anonymize_reachable_table(T, Y, f"ad217q-pre-F4-anon-{i}", ap)
        out.append(("F4_anon_permuted_group_walks", i, T_a, Y_a))

    return out


def _summarize_panel(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_status = collections.Counter(r["status"] for r in results)
    by_exc = collections.Counter(
        r["exclusion_kind"] for r in results if r["status"] == "certified_excluded"
    )
    by_method = collections.Counter(r["method"] for r in results)
    pow2 = sum(1 for r in results if r["power_of_two_bit_crossing"])
    paired_tested = [
        r["paired_two_symbol_fallback"]
        for r in results
        if r["paired_two_symbol_fallback"] is not None
    ]
    paired_le_w = sum(1 for p in paired_tested if p["paired_achieves_le_1sym_W"])
    paired_exact_wpair = sum(1 for p in paired_tested if p["paired_achieves_exact_W_pair"])
    return {
        "total_cases": len(results),
        "baseline_match": int(by_status["baseline_match"]),
        "reduced_to_width_W": int(by_status["reduced_to_width_W"]),
        "certified_excluded": int(by_status["certified_excluded"]),
        "unsolved_budget_or_open": int(by_status["unsolved_budget_or_open"]),
        "power_of_two_bit_crossings": int(pow2),
        "exclusion_breakdown": {str(k): int(v) for k, v in sorted(by_exc.items())},
        "method_breakdown": {str(k): int(v) for k, v in sorted(by_method.items())},
        "paired_two_symbol_evaluated": len(paired_tested),
        "paired_achieves_le_one_symbol_W": int(paired_le_w),
        "paired_achieves_exact_two_step_W_pair": int(paired_exact_wpair),
        "mean_solve_us": round(float(np.mean([r["solve_us"] for r in results])), 2),
        "max_search_nodes": max((int(r["search_nodes"]) for r in results), default=0),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, _, _ = reconstruct_7112_bank()
    bounded_indices = [
        (idx, int(oid))
        for idx, oid in enumerate(ids_sorted.tolist())
        if not is_mixed_signed_counter(int(oid), rich)
    ]
    assert len(bounded_indices) == 6774

    # 1. All 6,774 bounded prior final rules (anonymized):
    bounded_results: list[dict[str, Any]] = []
    six_challenge_set = {170, 171, 174, 205, 206, 209}
    six_results: list[dict[str, Any]] = []
    bounded_sample_for_holdout: list[tuple[list[tuple[int, ...]], list[int]]] = []

    for pos, (bank_idx, oid) in enumerate(bounded_indices):
        tm = build_raw_ternary_moore(oid, rich)
        T_raw = [tuple(int(v) for v in row) for row in tm.step.tolist()]
        Y_raw = [int(y) for y in tm.out.tolist()]
        if pos % 67 == 0 and len(bounded_sample_for_holdout) < 100:
            bounded_sample_for_holdout.append((T_raw, Y_raw))
        T_a, Y_a, _ = anonymize_reachable_table(T_raw, Y_raw, f"ad217q-pre-bounded-{bank_idx}")
        res = solve_anonymous_width_w_folding(T_a, Y_a, L=HORIZON_1B)
        # Drop heavy tables from bulk summary array; store spotlight witnesses explicitly:
        slim = {k: v for k, v in res.items() if k not in ("table", "labels")}
        slim["bank_index"] = bank_idx
        bounded_results.append(slim)
        if bank_idx in six_challenge_set:
            full_rec = dict(res)
            full_rec["bank_index"] = bank_idx
            six_results.append(full_rec)

    # 2. All 512 exploratory threshold counters (anonymized):
    counter_cases = _build_512_exploratory_counters()
    counter_results: list[dict[str, Any]] = []
    spotlight_counters: dict[str, Any] = {}
    for _, cid, T_a, Y_a in counter_cases:
        res = solve_anonymous_width_w_folding(T_a, Y_a, L=HORIZON_1B)
        slim = {k: v for k, v in res.items() if k not in ("table", "labels")}
        slim["counter_id"] = cid
        counter_results.append(slim)
        if cid in (226, 420):
            spotlight_counters[f"counter_{cid}"] = res

    # 3. 400 Pre-frozen novel synthetic anonymous holdout cases (4 families x 100):
    holdout_cases = _build_400_prefrozen_novel_holdout(bounded_sample_for_holdout)
    holdout_by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    holdout_all: list[dict[str, Any]] = []
    sample_witnesses: list[dict[str, Any]] = []
    for fam, hid, T_a, Y_a in holdout_cases:
        res = solve_anonymous_width_w_folding(T_a, Y_a, L=HORIZON_1B)
        slim = {k: v for k, v in res.items() if k not in ("table", "labels")}
        slim["family"] = fam
        slim["case_id"] = hid
        holdout_by_family[fam].append(slim)
        holdout_all.append(slim)
        if len(sample_witnesses) < 8 and res["status"] in ("reduced_to_width_W", "certified_excluded"):
            w_rec = dict(res)
            w_rec["family"] = fam
            w_rec["case_id"] = hid
            sample_witnesses.append(w_rec)

    src_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lean_path = (
        Path(__file__).resolve().parents[2]
        / "scratch"
        / "leancheck"
        / "PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean"
    )
    lean_sha = hashlib.sha256(lean_path.read_bytes()).hexdigest()

    payload = {
        "experiment": "phase_ad_followup21a_ad217q_preinspection_anonymous_folding",
        "pre_inspection_provenance": {
            "ad217q_sources_or_results_inspected": False,
            "zero_counter_commutation_inverse_or_phase_hints": True,
            "solver_script_sha256": src_sha,
            "lean4_proof_module": "scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean",
            "lean4_proof_sha256": lean_sha,
            "horizon": HORIZON_1B,
        },
        "bounded_6774_summary": _summarize_panel(bounded_results),
        "six_prior_challenges_summary": _summarize_panel(
            [{k: v for k, v in r.items() if k not in ("table", "labels")} for r in six_results]
        ),
        "six_prior_challenges_witnesses": six_results,
        "exploratory_512_counters_summary": _summarize_panel(counter_results),
        "spotlight_counters_226_and_420": spotlight_counters,
        "novel_400_anonymous_holdout_overall": _summarize_panel(holdout_all),
        "novel_400_by_family": {
            fam: _summarize_panel(rows) for fam, rows in sorted(holdout_by_family.items())
        },
        "sample_holdout_full_witnesses": sample_witnesses,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "bounded_6774": payload["bounded_6774_summary"],
                "six_challenges": payload["six_prior_challenges_summary"],
                "counters_512": payload["exploratory_512_counters_summary"],
                "novel_400": payload["novel_400_anonymous_holdout_overall"],
                "wall_seconds": payload["wall_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
