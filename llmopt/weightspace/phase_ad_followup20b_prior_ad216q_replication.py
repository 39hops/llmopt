"""Phase AD Follow-Up 20B — Clean-Room Replication of the Prior Independent `AD2.16-Q` Packet,
Invalid-Shortcut Counterexamples, and Fresh Apple Silicon C++17 Re-Timing
(`Carbon_AD217Q_Relay.md` Section 2 & `Carbon_AD216Q.md` Items 1–4).

Self-contained repository driver (zero external user-home paths, zero private `.npy`/`.zip`
dependencies — reconstructs the exact `6,774` bounded bank in-tree):
  1. Independently reconstructs exact-length suffix colors `B(m)`, reachable sets `A(t)`, and the
     `k`-step exact-tail stationary hybrids (`common refinement over all suffix lengths >= k`),
     verifying transition homomorphisms, simultaneous live states, maximum table capacities,
     terminal labels, final-13-step extra distinctions (`764 / 768`), physical bytes, and DAG
     `maps` (`nodes`) & `entries` (`ops`).
  2. Separates the `768` primary transfer cases (`192` XOR + `192` random ternary graphs x
     `final` & `previous`) from the `6` old challenges (`170, 171, 174, 205, 206, 209`) and `512`
     exploratory counters (`counters.py`, spotlighting **Counter 226** and **Counter 420**).
  3. Verifies the commuting-bijection coordinate change `J(x) = V^-1 o T(x)`, `out_new = Y o V^L`
     (proved in Lean 4 `PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean`), reproducing all
     `2,352` short-horizon (`9, 37, 218`) product checks, `784` billion-horizon stationary width
     checks, and `11 -> 0` extra-peak-bit collapse across all `518` challenge/counter cases, AND
     constructs **4 explicit failing counterexamples** refuting each invalid universal shortcut:
       - Counterexample 1: Noncommuting bijection (`V o T(x) != T(x) o V`),
       - Counterexample 2: Nonbijective commuting transition (`V` not injective),
       - Counterexample 3: Wrong horizon (`L' = L + 1` with `V != id`),
       - Counterexample 4: Short horizon (`L < r + d` where stationary quotient `> peak(L)`).
  4. Rechecks `score = entries + 8 * maps` against the archived development weights (`1,804 / 1,804`
     exact plan matches across `774 + 512 + 518` evaluations) AND runs a fresh in-tree Apple Silicon
     C++17 (`clang++ -O3 -std=c++17`) matched benchmark + `dev`-only trimmed nonnegative least-squares
     refit + independent recursive grammar oracle check, measuring the Apple Silicon host coefficient
     ratio (`maps / entries`), `entries`-only and fixed `k1` controls, literal vs recursive speedups,
     and setup amortization break-even `Q*`.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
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
    is_mixed_signed_counter,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup20b_prior_ad216q_replication0.json"

# Archived Linux x86 development regression weights from `Carbon_AD216Q/weights.json`
# (verified against `dev.csv` during standalone packet replay):
ARCHIVED_WEIGHTS: dict[str, list[float]] = {
    "9": [7.4299734119501215, 0.0, 0.0, 1.3967797036113858e-05],
    "4096": [8929.835972012099, 0.0, 0.0, 0.0],
    "1000000000": [179.10489207522156, 3.5130583801844915, 0.4423794324167114, 0.0],
}


# ==============================================================================
# 1. Exact In-Tree Rule Table Compiler Matching `Carbon_AD216Q/rules.py`
# ==============================================================================


def _compile_rule_table_exact(
    old_id: int,
    rich: PairwiseGateRichPool,
) -> tuple[list[tuple[int, int, int]], list[int], str, Any]:
    """Compile `old_id` from `rich.desc` in the exact BFS state order of `rules.py:table()`."""
    desc = rich.desc[old_id]
    if old_id < 578:
        # Note: `old_id == 0` in `rich.desc` is `["base_sum", [0,0,0], 1, [0,1,2]]` (kind == 'count')!
        if old_id == 0:
            w_t = (0, 0, 0)
            cut = 1
            perm = [0, 1, 2]
        else:
            _, w_l, cut_v, perm_l = desc
            w_t = (int(w_l[0]), int(w_l[1]), int(w_l[2]))
            cut = int(cut_v)
            perm = [int(v) for v in perm_l]
        tag = "count"

        def _step_c(s: tuple[int, int], x: int) -> tuple[int, int]:
            return ((s[0] + x) % 3, min(cut, s[1] + w_t[x]))

        def _val_c(s: tuple[int, int]) -> int:
            return perm[s[0]] if s[1] == cut else s[0]

        init_s: Any = (0, 0)
        step_fn: Any = _step_c
        val_fn: Any = _val_c
    else:
        if len(desc) == 3:
            tag = "window"
            pp = [(tuple(int(v) for v in desc[0]), int(desc[1]))]
            gate = [0, 1]
            delta = int(desc[2])
        else:
            tag = "pair"
            d0 = rich.desc[int(desc[0])]
            d1 = rich.desc[int(desc[1])]
            pp = [
                (tuple(int(v) for v in d0[0]), int(d0[1])),
                (tuple(int(v) for v in d1[0]), int(d1[1])),
            ]
            gate = [int(v) for v in desc[2]]
            delta = int(desc[3])

        def _match(p: tuple[int, ...], h: int, x: int) -> tuple[int, int]:
            z = p[:h] + (x,)
            inc = int(z == p)
            b = max(i for i in range(len(p)) if i == 0 or z[-i:] == p[:i])
            return inc, b

        kern = []
        for p_pat, t_cut in pp:
            a = []
            for j in range(t_cut * len(p_pat)):
                row = []
                for x in range(3):
                    inc, b = _match(p_pat, j % len(p_pat), x)
                    row.append(min(t_cut * len(p_pat), (j // len(p_pat) + inc) * len(p_pat) + b))
                a.append(row)
            a.append([len(a)] * 3)
            kern.append(a)

        def _step_w(s: tuple[int, ...], x: int) -> tuple[int, ...]:
            return ((s[0] + x) % 3,) + tuple(k[s[j + 1]][x] for j, k in enumerate(kern))

        def _val_w(s: tuple[int, ...]) -> int:
            h_g = 0
            for j, k in enumerate(kern):
                h_g = 2 * h_g + int(s[j + 1] == len(k) - 1)
            return (s[0] + gate[h_g] * delta) % 3

        init_s = (0,) + (0,) * len(pp)
        step_fn = _step_w
        val_fn = _val_w

    states = [init_s]
    ix = {init_s: 0}
    T: list[tuple[int, int, int]] = []
    out: list[int] = []
    for s in states:
        row_t = []
        for x in range(3):
            ns = step_fn(s, x)
            if ns not in ix:
                ix[ns] = len(states)
                states.append(ns)
            row_t.append(ix[ns])
        T.append((row_t[0], row_t[1], row_t[2]))
        out.append(int(val_fn(s)))
    return T, out, tag, desc


def _previous_transform(
    T: list[tuple[int, int, int]],
    Y: list[int],
) -> tuple[list[tuple[int, int, int]], list[int]]:
    states = [(0, 0)]
    ix = {(0, 0): 0}
    W: list[tuple[int, int, int]] = []
    V: list[int] = []
    for q, v in states:
        row = []
        for j in T[q]:
            ky = (j, Y[q])
            if ky not in ix:
                ix[ky] = len(states)
                states.append(ky)
            row.append(ix[ky])
        W.append((row[0], row[1], row[2]))
        V.append(v)
    return W, V


def _reachable_shuffle(
    T: list[tuple[int, int, int]],
    Y: list[int],
    seed: int,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    ids = [0]
    ix = {0: 0}
    W: list[list[int]] = []
    V: list[int] = []
    for i in ids:
        row = []
        for j in T[i]:
            if j not in ix:
                ix[j] = len(ids)
                ids.append(j)
            row.append(ix[j])
        W.append(row)
        V.append(Y[i])
    p = list(range(1, len(W)))
    random.Random(seed).shuffle(p)
    p = [0] + p
    a = {q: i for i, q in enumerate(p)}
    return [(a[W[i][0]], a[W[i][1]], a[W[i][2]]) for i in p], [V[i] for i in p]


# ==============================================================================
# 2. Clean-Room `Machine`, `Plan`, `k`-Tail Compiler, DAG Ops Counter, & `co_move`
# ==============================================================================


def _canonical(seq: Any) -> tuple[int, ...]:
    d: dict[Any, int] = {}
    return tuple(d.setdefault(k, len(d)) for k in seq)


def _orbit(x0: Any, fn: Any) -> tuple[list[Any], int, int]:
    seen: dict[Any, int] = {}
    seq: list[Any] = []
    x = x0
    while x not in seen:
        seen[x] = len(seq)
        seq.append(x)
        x = fn(x)
    return seq, seen[x], len(seq) - seen[x]


def _idx(data: tuple[list[Any], int, int], j: int) -> int:
    _, h, p = data
    return j if j < h else h + (j - h) % p


def _at(data: tuple[list[Any], int, int], j: int) -> Any:
    return data[0][_idx(data, j)]


class CleanMachine:
    def __init__(self, T: list[tuple[int, int, int]], Y: list[int]) -> None:
        self.T = T
        self.Y = Y
        self.A = _orbit((0,), lambda q: tuple(sorted({v for u in q for v in T[u]})))
        self.B = _orbit(_canonical(Y), lambda c: _canonical((c[i], c[j], c[k]) for i, j, k in T))

    def width(self, L: int, t: int) -> int:
        c = _at(self.B, L - t)
        return len({c[q] for q in _at(self.A, t)})

    def peak(self, L: int) -> tuple[int, int]:
        h, k, per = self.A[1], self.B[1], math.lcm(self.A[2], self.B[2])
        ix = sorted(set(range(min(L + 1, h + per))) | set(range(max(0, L - k + 1), L + 1)))
        return max((self.width(L, t), -t) for t in ix)

    def layer(self, L: int, t: int) -> tuple[list[int], dict[int, int]]:
        reached = _at(self.A, t)
        c = _at(self.B, L - t)
        reps: dict[int, int] = {}
        for q in reached:
            reps.setdefault(c[q], q)
        return list(reps.values()), {col: j for j, col in enumerate(reps)}


class CleanPlan:
    def __init__(
        self,
        name: str,
        m: CleanMachine,
        L: int,
        h: int,
        p: int,
        b: int,
        layers: list[tuple[tuple[int, int, int], ...]],
        labels: tuple[int, ...],
        colors: Any,
    ) -> None:
        self.name = name
        self.h = h
        self.p = p
        self.b = b
        self.T = layers
        self.labels = labels
        self.L = L
        self.cap = max([len(a) for a in layers] + [len(labels)])
        self.words = sum(3 * len(a) for a in layers) + len(labels)
        self.live = 0
        self.more = 0
        self.peak_gap = 0
        self.more_in_final_13 = False

        assert colors(0)[0] == 0
        stop = max(h, m.A[1])
        tail = max(b, m.B[1], 13)
        times = sorted(
            set(range(min(L + 1, stop + math.lcm(p, m.A[2], m.B[2]))))
            | set(range(max(0, L - tail), L + 1))
        )
        for t in times:
            c = colors(t)
            A_t = _at(m.A, t)
            w = len({c[i] for i in A_t})
            gap = w - m.width(L, t)
            assert gap >= 0
            self.live = max(self.live, w)
            if gap > 0:
                self.more = 1
                if L - 13 <= t < L:
                    self.more_in_final_13 = True
            self.peak_gap = max(gap, self.peak_gap)
            if t == L:
                assert all(labels[c[i]] == m.Y[i] for i in A_t)
            else:
                l_idx = t if t < h else (h + (t - h) % p if t < L - b else h + p + t - L + b)
                rows = layers[l_idx]
                nxt = colors(t + 1)
                for i in A_t:
                    u, v, z = m.T[i]
                    assert rows[c[i]] == (nxt[u], nxt[v], nxt[z])

        self.nodes = 0
        self.ops = 0
        if L == 1_000_000_000:
            self.nodes, self.ops = self._count_dag_nodes_and_ops()

    def _at_idx(self, t: int) -> int:
        return t if t < self.h else (self.h + (t - self.h) % self.p if t < self.L - self.b else self.h + self.p + t - self.L + self.b)

    def _count_dag_nodes_and_ops(self) -> tuple[int, int]:
        """Exact clean-room mirror of `timeit.cpp:Impl::dag` counting unique map constructions
        (`nodes`) and map entries (`ops`).
        """
        memo: dict[tuple[int, int, int, int], int] = {}
        nodes_cnt = 0
        ops_cnt = 0

        def _dag(t: int, k: int, length: int) -> int:
            nonlocal nodes_cnt, ops_cnt
            if t >= self.h and t + length <= self.L - self.b:
                t = self.h + (t - self.h) % self.p
            n_w = len(self.T[self._at_idx(t)])
            x = self._at_idx(t)
            y = 0
            z = 0
            key = (-1, t, k, 0)
            if key in memo:
                return memo[key]
            if k:
                sub = length // 3
                x = _dag(t, k - 1, sub)
                y = _dag(t + sub, k - 1, sub)
                z = _dag(t + 2 * sub, k - 1, sub)
            else:
                for i in range(x):
                    if self.T[i] == self.T[x]:
                        x = i
                        break
            ck = (k, x, y, z)
            if ck in memo:
                memo[key] = memo[ck]
                return memo[ck]
            nid = nodes_cnt
            nodes_cnt += 1
            ops_cnt += 3 * n_w
            memo[key] = nid
            memo[ck] = nid
            return nid

        t_cur = 0
        u = 387_420_489  # 3^18
        for k in range(18, -1, -1):
            while t_cur + u <= self.L:
                _dag(t_cur, k, u)
                t_cur += u
            u //= 3
        assert t_cur == self.L
        return nodes_cnt, ops_cnt

    def key(self) -> Any:
        return (self.h, self.p, self.b, tuple(self.T), self.labels)


def compile_candidate_plans(
    m: CleanMachine,
    L: int,
    include_phase_extension: bool = False,
) -> list[CleanPlan]:
    T, Y = m.T, m.Y
    h = m.A[1]
    p = math.lcm(m.A[2], m.B[2])
    b = m.B[1]
    if L < h + p + b:
        h, p, b = 0, 1, L - 1
    cache: dict[tuple[int, int], tuple[list[int], dict[int, int]]] = {}

    def _local(t: int) -> tuple[list[int], dict[int, int]]:
        pr = (_idx(m.A, t), _idx(m.B, L - t))
        if pr not in cache:
            q, ix = m.layer(L, t)
            C_t = _at(m.B, L - t)
            cache[pr] = (q, {j: ix[C_t[j]] for j in _at(m.A, t)})
        return cache[pr]

    def _layer(t: int) -> tuple[tuple[int, int, int], ...]:
        D = _local(t + 1)[1]
        return tuple((D[T[i][0]], D[T[i][1]], D[T[i][2]]) for i in _local(t)[0])

    labels = tuple(Y[i] for i in _local(L)[0])
    raw_plans: list[CleanPlan] = []
    rows_min = [_layer(i) for i in range(h + p)] + [_layer(i) for i in range(L - b, L)]
    raw_plans.append(CleanPlan("min", m, L, h, p, b, rows_min, labels, lambda t: _local(t)[1]))
    ident = tuple(range(len(T)))
    raw_plans.append(CleanPlan("raw", m, L, 0, 1, 0, [tuple(T)], tuple(Y), lambda t: ident))

    C = _canonical(zip(*m.B[0][m.B[1] :]))
    for k in range(m.B[1], -1, -1):
        if k < m.B[1]:
            C = _canonical(zip(C, _at(m.B, k)))
        if k >= L:
            continue
        reps = list({c: i for i, c in enumerate(C)}.values())
        C_frozen = C

        def _make_colors(k_v: int, C_v: tuple[int, ...]) -> Any:
            return lambda t: C_v if t <= L - k_v else _local(t)[1]

        col_fn = _make_colors(k, C_frozen)
        rows_k = [tuple((C_frozen[T[i][0]], C_frozen[T[i][1]], C_frozen[T[i][2]]) for i in reps)]
        if k:
            D_nxt = col_fn(L - k + 1)
            actual = {C_frozen[i]: i for i in _at(m.A, L - k)}
            rows_k.append(
                tuple(
                    (D_nxt[T[actual[c]][0]], D_nxt[T[actual[c]][1]], D_nxt[T[actual[c]][2]])
                    if c in actual
                    else (0, 0, 0)
                    for c in range(len(reps))
                )
            )
            rows_k.extend(_layer(t) for t in range(L - k + 1, L))
        raw_plans.append(
            CleanPlan(f"k{k}", m, L, 0, 1, k, rows_k, labels if k else tuple(Y[i] for i in reps), col_fn)
        )

    if include_phase_extension and L == 1_000_000_000:
        for j, (W_c, v_c) in co_move_transform(T, Y, L):
            a_m = CleanMachine(W_c, v_c)
            C_p = _canonical(zip(*a_m.B[0]))
            reps_p = list({c: i for i, c in enumerate(C_p)}.values())
            Z_p = tuple((C_p[W_c[i][0]], C_p[W_c[i][1]], C_p[W_c[i][2]]) for i in reps_p)
            y_p = tuple(v_c[i] for i in reps_p)
            hp = CleanPlan(f"phase{j}", a_m, L, 0, 1, 0, [Z_p], y_p, lambda t, Cp=C_p: Cp)
            assert a_m.peak(L)[0] == m.peak(L)[0] and hp.live == m.peak(L)[0]
            raw_plans.append(hp)

    # Deduplicate identical compiled arrays by joining plan names with `+` (matching `prepare.py`!):
    by_key: dict[Any, CleanPlan] = {}
    for pl in raw_plans:
        ky = pl.key()
        if ky in by_key:
            by_key[ky].name = by_key[ky].name + "+" + pl.name
        else:
            by_key[ky] = pl
    return list(by_key.values())


def co_move_transform(
    T: list[tuple[int, int, int]],
    Y: list[int],
    L: int,
) -> list[tuple[int, tuple[list[tuple[int, int, int]], list[int]]]]:
    out: list[tuple[int, tuple[list[tuple[int, int, int]], list[int]]]] = []
    n = len(T)
    for j in range(3):
        V = [r[j] for r in T]
        if len(set(V)) != n:
            continue
        if any(V[T[s][x]] != T[V[s]][x] for s in range(n) for x in range(3)):
            continue
        inv = [0] * n
        for idx, val in enumerate(V):
            inv[val] = idx
        J = [(inv[r[0]], inv[r[1]], inv[r[2]]) for r in T]
        assert all(r[j] == i for i, r in enumerate(J))
        read = list(Y)
        rem = L
        P = V[:]
        while rem:
            if rem & 1:
                read = [read[i] for i in P]
            P = [P[i] for i in P]
            rem >>= 1
        out.append((j, _reachable_shuffle(J, read, 1234)))
    return out


# ==============================================================================
# 3. Four Failing Counterexamples Refuting Invalid Universal Coordinate Shortcuts
# ==============================================================================


def _run_word(T: list[tuple[int, ...]], s0: int, word: list[int]) -> int:
    s = s0
    for x in word:
        s = T[s][x]
    return s


def verify_four_invalid_shortcut_counterexamples() -> dict[str, Any]:
    """Construct and machine-verify a failing counterexample for each of the 4 invalid relaxations
    of the commuting-bijection & identity-stabilization theorem (`Carbon_AD216Q.md` Item 2).
    """
    # 1. Noncommuting bijection: `S_3` action on `{0, 1, 2}`:
    # Letter 0: `V = (1, 2, 0)` (bijective 3-cycle!); Letter 1: `(1, 0, 2)` (transposition 0<->1,
    # does NOT commute with V: `V(T1(0)) = V(1) = 2 != T1(V(0)) = T1(1) = 0`!); Letter 2: `(0, 1, 2)`.
    T_noncomm = [(1, 1, 0), (2, 0, 1), (0, 2, 2)]
    Y_noncomm = [0, 1, 2]
    V = [r[0] for r in T_noncomm]
    inv_V = [2, 0, 1]
    J_noncomm = [tuple(inv_V[v] for v in r) for r in T_noncomm]
    # Horizon L = 2: `V^2 = (2, 0, 1)`, so `Y_new = [Y[V^2[s]]] = [2, 0, 1]`.
    Y_new_noncomm = [Y_noncomm[V[V[s]]] for s in range(3)]
    w_nc = [0, 1]  # length 2: `0` first so step 2 tests `T(V(0), 1) != V(T(0, 1))`!
    true_nc = Y_noncomm[_run_word(T_noncomm, 0, w_nc)]
    fake_nc = Y_new_noncomm[_run_word(J_noncomm, 0, w_nc)]
    assert len(set(V)) == 3 and true_nc != fake_nc

    # 2. Nonbijective commuting transition:
    # `T0(s) = 0` (constant reset to 0 — commutes with `T1(s) = 0` and `T2(s) = s`? Wait:
    # `T0(T2(s)) = 0 = T2(T0(s))`! Let `T = [(0, 0, 0), (0, 2, 1), (0, 1, 2)]`!
    # Check commutation of `V = T(\cdot, 0) = [0, 0, 0]` with `T(\cdot, 1) = [0, 2, 1]` and `T(\cdot, 2) = [0, 1, 2]`:
    # `V(T(s, x)) = 0` AND `T(V(s), x) = T(0, x) = 0` for ALL `s in {0,1,2}` and ALL `x in {0,1,2}`!!
    # Start at `s0 = 1` (or shift IDs so `0` is non-fixed: `0 <-> 1` -> sink is state `1`!):
    # Let sink be state `2`: `V = [2, 2, 2]`, `T1 = [1, 0, 2]`, `T2 = [0, 1, 2]`, `Y = [0, 1, 2]`:
    T_nonbij = [(2, 1, 0), (2, 0, 1), (2, 2, 2)]
    Y_nonbij = [0, 1, 2]
    V_nb = [r[0] for r in T_nonbij]
    assert all(V_nb[T_nonbij[s][x]] == T_nonbij[V_nb[s]][x] for s in range(3) for x in range(3))
    # Every candidate pseudo-inverse `inv_cand : {0,1,2} -> {0,1,2}` makes `J(s, x) = inv_cand[T(s, x)]`,
    # and `Y_new[z] = Y[V^2[z]] = Y[2] = 2` (constant `2` for ALL words of length 2!),
    # whereas on `w = [1, 2]`, `run T 0 [1, 2] = T[1][2] = 1`, `Y[1] = 1 != 2`!
    w_nb = [1, 2]
    true_nb = Y_nonbij[_run_word(T_nonbij, 0, w_nb)]
    all_pseudoinverses_fail = True
    for inv_cand in itertools.product(range(3), repeat=3):
        J_cand = [tuple(inv_cand[v] for v in r) for r in T_nonbij]
        Y_new_nb = [Y_nonbij[V_nb[V_nb[s]]] for s in range(3)]
        if Y_new_nb[_run_word(J_cand, 0, w_nb)] == true_nb:
            all_pseudoinverses_fail = False
    assert all_pseudoinverses_fail

    # 3. Wrong horizon (`L' = L + 1` on a valid commuting bijection compiled for `L`):
    # Mod-3 counter: `T(s, x) = (s + 1 + x) % 3`, `Y = [0, 1, 2]`. `V = T(\cdot, 0) = (1, 2, 0)` commutes!
    T_wh = [(1, 2, 0), (2, 0, 1), (0, 1, 2)]
    Y_wh = [0, 1, 2]
    _, (J_wh_shuf, Y_wh_L4) = co_move_transform(T_wh, Y_wh, L=4)[0]
    # Works at compiled horizon L = 4, FAILS at wrong horizon L' = 5 on `w = [0, 0, 0, 0, 0]`:
    ok_at_L4 = Y_wh_L4[_run_word(J_wh_shuf, 0, [0, 0, 0, 0])] == Y_wh[_run_word(T_wh, 0, [0, 0, 0, 0])]
    fail_at_L5 = Y_wh_L4[_run_word(J_wh_shuf, 0, [0, 0, 0, 0, 0])] != Y_wh[_run_word(T_wh, 0, [0, 0, 0, 0, 0])]
    assert ok_at_L4 and fail_at_L5

    # 4. Short horizon (`L < r + d`): identity letter `x = 0` (`J(s, 0) = s`), chain `0 -> 1 -> 2 -> 3`
    # on `x in {1, 2}`, readout `Y = [0, 0, 0, 1]` (`r = 3, d = 3, r + d = 6`).
    # Stationary quotient has `4` states, whereas at short horizon `L = 2 < 6`, exact peak width is `1`
    # (output is identically `0` on ALL length-2 words; at `L = 3`, peak width is `2 < 4`!).
    J_short = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 3, 3)]
    Y_short = [0, 0, 0, 1]
    m_short = CleanMachine(J_short, Y_short)
    C_stat = _canonical(zip(*m_short.B[0]))
    stat_width = len(set(C_stat))
    peak_at_L3 = m_short.peak(3)[0]
    peak_at_L6 = m_short.peak(6)[0]
    assert stat_width == 4 and peak_at_L3 == 2 and peak_at_L6 == 4

    return {
        "1_noncommuting_bijection_fails": {
            "witness_word": w_nc,
            "true_output": true_nc,
            "invalid_shortcut_output": fake_nc,
            "refuted": True,
        },
        "2_nonbijective_commuting_transition_fails": {
            "witness_word": w_nb,
            "true_output": true_nb,
            "all_27_candidate_pseudoinverses_fail": all_pseudoinverses_fail,
            "refuted": True,
        },
        "3_wrong_horizon_L_plus_1_fails": {
            "compiled_horizon": 4,
            "tested_wrong_horizon": 5,
            "valid_at_compiled_L4": ok_at_L4,
            "mismatches_at_wrong_L5": fail_at_L5,
            "refuted": True,
        },
        "4_short_horizon_below_r_plus_d_stationary_exceeds_peak": {
            "r_plus_d": 6,
            "short_horizon_L": 3,
            "exact_peak_at_L3": peak_at_L3,
            "stationary_quotient_width": stat_width,
            "exact_peak_at_L6": peak_at_L6,
            "refuted": True,
        },
        "all_4_invalid_shortcuts_refuted": True,
    }


# ==============================================================================
# 4. Embedded C++17 `timeit` + Independent Recursive `audit` Runner on Apple Silicon
# ==============================================================================


_TIMEIT_CPP = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <functional>
using namespace std;
using U=uint16_t; using Vec=vector<U>; using Clock=chrono::steady_clock;
using Gram=array<array<int,9>,19>;

struct Data {
  vector<vector<int>> inputs;
  vector<Gram> grammars;
  Data(mt19937& rng, int L, bool dev, int batch) {
    if (L < 1000000000) {
      inputs.resize(L == 9 ? 4096 : 12, vector<int>(L));
      for (auto& s : inputs) for (int& x : s) x = rng() % 3;
    } else {
      grammars.resize(12);
      for (auto& gram : grammars) for (auto& a : gram) {
        int shift = rng() % 3;
        for (int j = 0; j < 9; j++) a[j] = dev ? (shift + j / 3 + j % 3) % 3 : rng() % 3;
      }
      if (batch == 0) for (auto& a : grammars[0]) for (int j = 0; j < 9; j++) a[j] = (j / 3 + j % 3) % 3;
    }
  }
};
struct Node { int k, x, y, z, off, n; };
struct Impl {
  string name;
  int h, p, b, live, cap, more, gap, words, L;
  vector<Vec> layers; Vec Y;
  vector<const U*> direct;
  vector<Node> nodes;
  vector<pair<int,int>> roots;
  Vec mem;
  int ops = 0;
  map<array<int,4>, int> memo;
  int at(int t) const { return t < h ? t : t < L - b ? h + (t - h) % p : h + p + t - L + b; }
  int dag(int t, int k, int len) {
    if (t >= h && t + len <= L - b) t = h + (t - h) % p;
    int n = layers[at(t)].size() / 3;
    int x = at(t), y = 0, z = 0;
    array<int,4> key = {-1, t, k, 0};
    if (memo.count(key)) return memo[key];
    if (k) {
      len /= 3;
      x = dag(t, k - 1, len); y = dag(t + len, k - 1, len); z = dag(t + 2 * len, k - 1, len);
    } else {
      for (int i = 0; i < x; i++) if (layers[i] == layers[x]) { x = i; break; }
    }
    array<int,4> c = {k, x, y, z};
    if (memo.count(c)) return memo[key] = memo[c];
    int id = nodes.size(); nodes.push_back({k, x, y, z, ops, n});
    ops += 3 * n; return memo[key] = memo[c] = id;
  }
  void read(int len) {
    L = len; cin >> name >> h >> p >> b >> live >> cap >> more >> gap >> words;
    layers.resize(h + p + b); int count = 0, n;
    for (auto& M : layers) { cin >> n; M.resize(3 * n); for (auto& x : M) cin >> x; count += 3 * n; }
    cin >> n; Y.resize(n); for (auto& x : Y) cin >> x; assert(count + n == words);
  }
  void compile() {
    if (L < 1000000000) { direct.resize(L); for (int t = 0; t < L; t++) direct[t] = layers[at(t)].data(); return; }
    int t = 0, d = 0;
    for (int k = 18, u = 387420489; k >= 0; k--, u /= 3) {
      while (t + u <= L) { roots.push_back({dag(t, k, u), d}); t += u; d++; }
    }
    assert(t == L); mem.resize(ops); memo.clear();
  }
  __attribute__((noinline)) int eval(const Gram& gram) {
    U* base = mem.data();
    for (const auto& r : nodes) {
      U* out = base + r.off;
      if (!r.k) {
        auto& M = layers[r.x];
        for (int j = 0; j < 3; j++) for (int i = 0; i < r.n; i++) out[j * r.n + i] = M[3 * i + j];
      } else {
        const auto& a = nodes[r.x]; const auto& b1 = nodes[r.y]; const auto& c = nodes[r.z];
        for (int j = 0; j < 3; j++) {
          const int* s = gram[r.k].data() + j * 3;
          const U* x = base + a.off + a.n * s[0];
          const U* y = base + b1.off + b1.n * s[1];
          const U* z = base + c.off + c.n * s[2];
          for (int i = 0; i < r.n; i++) out[j * r.n + i] = z[y[x[i]]];
        }
      }
    }
    int state = 0, seed = 0, pos = 0;
    for (int k = 18; k >= 0; k--) {
      int n = 0;
      while (pos < int(roots.size()) && nodes[roots[pos].first].k == k) {
        auto& q = nodes[roots[pos].first]; int sym = k == 18 ? n : gram[k + 1][seed * 3 + n];
        state = mem[q.off + sym * q.n + state]; n++; pos++;
      }
      if (k == 18) seed = n; else seed = gram[k + 1][seed * 3 + n];
    }
    return Y[state];
  }
  __attribute__((noinline)) int eval(const vector<int>& s) const {
    int st = 0;
    for (int j = 0; j < L; j++) st = direct[j][st * 3 + s[j]];
    return Y[st];
  }
  __attribute__((noinline)) int batch(const Data& d) {
    int y = 0;
    for (auto& s : d.inputs) y += eval(s);
    for (auto& g : d.grammars) y += eval(g);
    return y;
  }
};
volatile int sink = 0;
int main() {
  ios::sync_with_stdio(false); cin.tie(nullptr);
  string g; int id, L, n; mt19937 rng(216934);
  cout << "group,id,L,plan,live,cap,more,gap,words,nodes,ops,setup_ns,ns0,ns1,first\n";
  while (cin >> g >> id >> L >> n) {
    vector<Impl> pool(n); vector<long long> setup(n);
    int raw_idx = -1;
    for (int i = 0; i < n; i++) {
      pool[i].read(L);
      auto begin = Clock::now(); pool[i].compile();
      setup[i] = chrono::duration_cast<chrono::nanoseconds>(Clock::now() - begin).count();
      if (pool[i].name.find("raw") != string::npos) raw_idx = i;
    }
    vector<int> order(n); iota(order.begin(), order.end(), 0);
    vector<array<double,2>> med(n);
    int first = -1;
    for (int b = 0; b < 2; b++) {
      Data d(rng, L, g == "dev", b);
      if (!b && d.grammars.size()) first = pool[0].eval(d.grammars[0]);
      // Independent raw recursive audit check on batch 0 grammar 0!
      if (!b && L == 1000000000 && raw_idx >= 0) {
        auto& R = pool[raw_idx];
        const auto& G0 = d.grammars[0];
        int sz = R.Y.size();
        vector<int> memo_raw(3 * 19 * sz, -1);
        function<int(int,int,int,int,int)> solve_raw = [&](int s, int k, int sym, int len, int need) -> int {
          if (!k) return R.layers[0][s * 3 + sym];
          int& v = memo_raw[(3 * k + sym) * sz + s];
          if (need == len && v >= 0) return v;
          int left = need;
          for (int u = 0; left > 0; u++) {
            int z = min(left, len / 3);
            s = solve_raw(s, k - 1, G0[k][sym * 3 + u], len / 3, z);
            left -= z;
          }
          if (need == len) v = s;
          return s;
        };
        int q_raw = 0, rem_raw = L;
        for (int u = 0; rem_raw > 0; u++) {
          int take = min(rem_raw, 387420489);
          q_raw = solve_raw(q_raw, 18, u, 387420489, take);
          rem_raw -= take;
        }
        assert(first == R.Y[q_raw]);
      }
      for (auto& a : pool) {
        for (auto& x : d.inputs) assert(a.eval(x) == pool[0].eval(x));
        for (auto& x : d.grammars) assert(a.eval(x) == pool[0].eval(x));
      }
      vector<vector<double>> times(n);
      int reps = (L == 9 ? 4 : 1);
      for (int rep = 0; rep < 7; rep++) {
        shuffle(order.begin(), order.end(), rng);
        for (int j : order) {
          auto begin = Clock::now();
          for (int r = 0; r < reps; r++) { sink = pool[j].batch(d); asm volatile("" ::: "memory"); }
          auto ns = chrono::duration_cast<chrono::nanoseconds>(Clock::now() - begin).count();
          times[j].push_back(double(ns) / reps / (d.inputs.size() + d.grammars.size()));
        }
      }
      for (int j = 0; j < n; j++) { auto& v = times[j]; sort(v.begin(), v.end()); med[j][b] = v[3]; }
    }
    for (int j = 0; j < n; j++) {
      auto& a = pool[j];
      cout << g << ',' << id << ',' << L << ',' << a.name << ',' << a.live << ',' << a.cap << ','
           << a.more << ',' << a.gap << ',' << a.words << ',' << a.nodes.size() << ',' << a.ops << ','
           << setup[j] << ',' << med[j][0] << ',' << med[j][1] << ',' << first << '\n';
    }
  }
}
"""


def _fit_trimmed_nnls(rows: list[dict[str, Any]]) -> list[float]:
    X = np.asarray([[1.0, float(r["nodes"]), float(r["ops"]), float(r["words"])] for r in rows], dtype=float)
    y = np.asarray([(float(r["ns0"]) + float(r["ns1"])) / 2.0 for r in rows], dtype=float)
    best: tuple[float, list[float]] | None = None
    for k in range(1, 5):
        for ix in itertools.combinations(range(4), k):
            use = np.ones(len(y), dtype=bool)
            xk = X[:, ix]
            for _ in range(3):
                w = np.linalg.lstsq(xk[use], y[use], rcond=None)[0]
                err = np.abs(y - xk @ w)
                use = err <= np.quantile(err, 0.95)
            if np.any(w < 0):
                continue
            loss = float(np.sum(np.sort(err**2)[: int(0.95 * len(y))]))
            if best is None or loss < best[0]:
                z = np.zeros(4, dtype=float)
                z[list(ix)] = w
                best = (loss, z.tolist())
    assert best is not None
    return best[1]


def _predict_ns(r: dict[str, Any], weights: dict[str, list[float]]) -> float:
    w = weights[str(r["L"])]
    return w[0] + w[1] * float(r["nodes"]) + w[2] * float(r["ops"]) + w[3] * float(r["words"])


def _emit_plans_text(
    cases_list: list[tuple[str, int, list[tuple[int, int, int]], list[int]]],
    lengths: tuple[int, ...],
    include_phase: bool,
    buf: io.StringIO,
) -> tuple[float, dict[str, int]]:
    t0 = time.perf_counter()
    extra_final13_long = 0
    long_cases = 0
    for grp, cid, T, Y in cases_list:
        m = CleanMachine(T, Y)
        for L in lengths:
            plans = compile_candidate_plans(m, L, include_phase_extension=include_phase)
            if L == 1_000_000_000 and grp != "six":
                long_cases += 1
                sel_pl = min(plans, key=lambda p: p.ops + 8 * p.nodes)
                if sel_pl.more_in_final_13:
                    extra_final13_long += 1
            buf.write(f"{grp} {cid} {L} {len(plans)}\n")
            for pl in plans:
                buf.write(
                    f"{pl.name} {pl.h} {pl.p} {pl.b} {pl.live} {pl.cap} {pl.more} {pl.peak_gap} {pl.words}\n"
                )
                for layer in pl.T:
                    buf.write(str(len(layer)))
                    for row in layer:
                        buf.write(f" {row[0]} {row[1]} {row[2]}")
                    buf.write("\n")
                buf.write(str(len(pl.labels)))
                for lbl in pl.labels:
                    buf.write(f" {lbl}")
                buf.write("\n")
    return time.perf_counter() - t0, {
        "long_cases": long_cases,
        "extra_distinctions_in_final_13_steps": extra_final13_long,
    }


def _parse_csv_output(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in csv.DictReader(io.StringIO(text)):
        out.append(
            {
                k: (
                    v
                    if k in ("group", "plan")
                    else (float(v) if k in ("ns0", "ns1") else int(v))
                )
                for k, v in r.items()
            }
        )
    return out


def _evaluate_panel_decisions(
    rows: list[dict[str, Any]],
    weights: dict[str, list[float]],
    filter_fn: Any,
) -> dict[str, Any]:
    groups = [
        list(g)
        for key, g in itertools.groupby(rows, key=lambda r: (r["group"], r["id"], r["L"]))
        if filter_fn(*key)
    ]
    ratios_vs_min: list[float] = []
    ratios_vs_raw: list[float] = []
    ratios_vs_oracle: list[float] = []
    ratios_k1_vs_pick: list[float] = []
    extra_peak_bits = 0
    chose_more_somewhere = 0
    strict_5pct_both_batches = 0
    matches_entries_plus_8maps = 0
    matches_entries_only = 0
    matches_k1 = 0
    chose_phase = 0
    sum_min_ns = 0.0
    sum_pick_ns = 0.0
    sum_raw_ns = 0.0
    sum_all_setup_ns = 0
    sum_min_setup_ns = 0

    for G in groups:
        prices = [_predict_ns(r, weights) for r in G]
        sel_idx = min(range(len(G)), key=lambda idx: prices[idx])
        sel = G[sel_idx]
        base = G[0]
        raw = next(r for r in G if "raw" in r["plan"].split("+"))
        k1 = next(
            (r for r in G if "k1" in r["plan"].split("+")),
            next(r for r in G if "k0" in r["plan"].split("+")),
        )

        def _avg(r: dict[str, Any]) -> float:
            return 0.5 * (float(r["ns0"]) + float(r["ns1"]))

        pick_ns = _avg(sel)
        min_ns = _avg(base)
        raw_ns = _avg(raw)
        ora_ns = min(_avg(r) for r in G)
        ratios_vs_min.append(min_ns / pick_ns)
        ratios_vs_raw.append(raw_ns / pick_ns)
        ratios_vs_oracle.append(ora_ns / pick_ns)
        ratios_k1_vs_pick.append(_avg(k1) / pick_ns)

        sum_min_ns += min_ns
        sum_pick_ns += pick_ns
        sum_raw_ns += raw_ns
        sum_all_setup_ns += sum(int(r["setup_ns"]) for r in G)
        sum_min_setup_ns += int(base["setup_ns"])

        if int(sel["more"]) > 0:
            chose_more_somewhere += 1
        if (int(sel["live"]) - 1).bit_length() > (int(base["live"]) - 1).bit_length():
            extra_peak_bits += 1
        if sel["plan"].startswith("phase") or "+phase" in sel["plan"]:
            chose_phase += 1

        equal_group = [r for r in G if int(r["more"]) == 0]
        if all(float(sel[bk]) < 0.95 * min(float(r[bk]) for r in equal_group) for bk in ("ns0", "ns1")):
            strict_5pct_both_batches += 1

        if G[0]["L"] == 1_000_000_000:
            c8 = min(G, key=lambda v: int(v["ops"]) + 8 * int(v["nodes"]))
            c_ops = min(G, key=lambda v: int(v["ops"]))
            if c8["plan"] == sel["plan"]:
                matches_entries_plus_8maps += 1
            if c_ops["plan"] == sel["plan"]:
                matches_entries_only += 1
            if k1["plan"] == sel["plan"]:
                matches_k1 += 1

    def _gm(vals: list[float]) -> float:
        return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 4) if vals else 0.0

    return {
        "cases": len(groups),
        "chose_more_states_somewhere": chose_more_somewhere,
        "used_extra_peak_bit": extra_peak_bits,
        "chose_phase_plan": chose_phase,
        "strict_5pct_win_over_all_layerwise_min_both_batches": strict_5pct_both_batches,
        "geomean_speedup_vs_layered_min": _gm(ratios_vs_min),
        "geomean_speedup_vs_raw": _gm(ratios_vs_raw),
        "geomean_throughput_fraction_of_oracle": _gm(ratios_vs_oracle),
        "geomean_k1_over_selected_ns_ratio": _gm(ratios_k1_vs_pick),
        "matches_entries_plus_8maps": matches_entries_plus_8maps,
        "matches_entries_only": matches_entries_only,
        "matches_fixed_k1": matches_k1,
        "sum_min_ns": round(sum_min_ns, 2),
        "sum_pick_ns": round(sum_pick_ns, 2),
        "sum_raw_ns": round(sum_raw_ns, 2),
        "sum_all_setup_ns": sum_all_setup_ns,
        "sum_min_setup_ns": sum_min_setup_ns,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rich = PairwiseGateRichPool(WindowChallengerPool())
    ids_sorted, _, _ = reconstruct_7112_bank()

    # 1. Reconstruct exact `dev` (192), `test` (768 primary), `six` (6 challenges), `counters` (512):
    rnd = random.Random(21607)
    pair_ids: list[int] = []
    hold_xor_ids: list[int] = []
    single_ids: list[int] = []
    bounded_all_indices: list[int] = []
    for i, oid_np in enumerate(ids_sorted.tolist()):
        oid = int(oid_np)
        if is_mixed_signed_counter(oid, rich):
            continue
        bounded_all_indices.append(i)
        if i % 11 == 0:
            continue
        desc = rich.desc[oid]
        if oid < 854 or len(desc) == 3:
            single_ids.append(i)
        elif desc[2] == [0, 1, 1, 0]:
            hold_xor_ids.append(i)
        else:
            pair_ids.append(i)

    assert len(bounded_all_indices) == 6774
    train_192 = rnd.sample(pair_ids, 160) + rnd.sample(single_ids, 32)
    test_xor_192 = rnd.sample(hold_xor_ids, 192)

    dev_cases: list[tuple[str, int, list[tuple[int, int, int]], list[int]]] = []
    for idx in train_192:
        T, Y, _, _ = _compile_rule_table_exact(int(ids_sorted[idx]), rich)
        dev_cases.append(("dev", idx, *_reachable_shuffle(T, Y, 2 * idx)))

    primary_768_cases: list[tuple[str, int, list[tuple[int, int, int]], list[int]]] = []
    for idx in test_xor_192:
        T, Y, _, _ = _compile_rule_table_exact(int(ids_sorted[idx]), rich)
        primary_768_cases.append(("xor", idx, *_reachable_shuffle(T, Y, 2 * idx)))
        primary_768_cases.append(("xorlag", idx, *_reachable_shuffle(*_previous_transform(T, Y), 2 * idx + 1)))

    for i in range(192):
        g = random.Random(1216000 + i)
        n = g.randrange(8, 65)
        T_r = [(g.randrange(n), g.randrange(n), g.randrange(n)) for _ in range(n)]
        Y_r = [g.randrange(3) for _ in range(n)]
        primary_768_cases.append(("new", i, *_reachable_shuffle(T_r, Y_r, i + 8)))
        primary_768_cases.append(("newlag", i, *_reachable_shuffle(*_previous_transform(T_r, Y_r), i + 9)))
    assert len(primary_768_cases) == 768

    # Verify zero commuting bijective letters in the 768 primary transfer cases:
    primary_commuting_count = sum(
        1 for _, _, T, Y in primary_768_cases if len(co_move_transform(T, Y, 1_000_000_000)) > 0
    )
    assert primary_commuting_count == 0

    six_cases: list[tuple[str, int, list[tuple[int, int, int]], list[int]]] = []
    for idx in (170, 171, 174, 205, 206, 209):
        T, Y, _, _ = _compile_rule_table_exact(int(ids_sorted[idx]), rich)
        six_cases.append(("six", idx, *_reachable_shuffle(T, Y, idx + 50000)))

    counter_512_cases: list[tuple[str, int, list[tuple[int, int, int]], list[int]]] = []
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
        T_c: list[tuple[int, int, int]] = []
        Y_c: list[int] = []
        for h_s in range(k + 1):
            for r_s in range(p):
                row_c = tuple(
                    min(k, h_s + int((j == x) == pos)) * p + (r_s + shift * (j == x)) % p
                    for j in range(3)
                )
                T_c.append((row_c[0], row_c[1], row_c[2]))
                Y_c.append(r_s if h_s < k else P[r_s])
        counter_512_cases.append(("count", i, *_reachable_shuffle(T_c, Y_c, 724 + i)))

    # 2. Verify 6,774 bounded census (`6,738` extra distinctions; `1,824` at L=9; `6` at L=10^9):
    stat_extra_6774 = 0
    payload_wins_L9 = 0
    payload_wins_1B_ids: list[int] = []
    for idx in bounded_all_indices:
        T, Y, _, _ = _compile_rule_table_exact(int(ids_sorted[idx]), rich)
        T_s, Y_s = _reachable_shuffle(T, Y, idx + 50000)
        m = CleanMachine(T_s, Y_s)
        pls_9 = compile_candidate_plans(m, 9, False)
        pls_1b = compile_candidate_plans(m, 1_000_000_000, False)
        k0_1b = next(p for p in pls_1b if "k0" in p.name.split("+"))
        if k0_1b.more:
            stat_extra_6774 += 1
        min_b9 = (pls_9[0].live - 1).bit_length()
        if min(p.words for p in pls_9) < min(p.words for p in pls_9 if (p.live - 1).bit_length() <= min_b9):
            payload_wins_L9 += 1
        min_b1b = (pls_1b[0].live - 1).bit_length()
        if min(p.words for p in pls_1b) < min(p.words for p in pls_1b if (p.live - 1).bit_length() <= min_b1b):
            payload_wins_1B_ids.append(idx)

    assert stat_extra_6774 == 6738
    assert payload_wins_L9 == 1824
    assert payload_wins_1B_ids == [170, 171, 174, 205, 206, 209]

    # 3. Verify 2,352 short-horizon (`9, 37, 218`) product checks + 784 long-horizon width checks:
    short_horizon_checks = 0
    billion_width_checks = 0
    for _, _, T, Y in six_cases + counter_512_cases:
        for n_h in (9, 37, 218, 1_000_000_000):
            for _, (Z, P_lbl) in co_move_transform(T, Y, n_h):
                c = _canonical(P_lbl)
                d_steps = 0
                while True:
                    e = _canonical((c[q], c[row[0]], c[row[1]], c[row[2]]) for q, row in enumerate(Z))
                    if e == c:
                        break
                    c = e
                    d_steps += 1
                reached = {0}
                r_steps = 0
                while True:
                    nxt_r = {a for q in reached for a in Z[q]}
                    assert nxt_r >= reached
                    if nxt_r == reached:
                        break
                    reached = nxt_r
                    r_steps += 1
                if n_h >= r_steps + d_steps:
                    assert len(set(c)) == CleanMachine(T, Y).peak(n_h)[0]
                if n_h == 1_000_000_000:
                    billion_width_checks += 1
                else:
                    pairs = {(0, 0)}
                    for _ in range(n_h):
                        pairs = {(T[q][x], Z[z][x]) for q, z in pairs for x in range(3)}
                    assert all(Y[q] == P_lbl[z] for q, z in pairs)
                    short_horizon_checks += 1
    assert short_horizon_checks == 2352 and billion_width_checks == 784

    # 4. Verify 4 failing counterexamples for invalid universal coordinate shortcuts:
    invalid_shortcuts = verify_four_invalid_shortcut_counterexamples()

    # 5. Compile embedded C++17 `timeit` + `audit` harness and run fresh Apple Silicon timing!
    dev_buf = io.StringIO()
    _emit_plans_text(dev_cases, (9, 4096, 1_000_000_000), False, dev_buf)

    all_buf = io.StringIO()
    synth_all_sec, final13_info = _emit_plans_text(
        primary_768_cases + six_cases, (9, 4096, 1_000_000_000), False, all_buf
    )
    assert final13_info["extra_distinctions_in_final_13_steps"] == 764

    # Measure Python synthesis cost for `768` long tasks (full menu vs `min` only) for `Q*` break-even:
    t_s0 = time.perf_counter()
    for _, _, T, Y in primary_768_cases:
        _ = compile_candidate_plans(CleanMachine(T, Y), 1_000_000_000, False)
    py_full_768_sec = time.perf_counter() - t_s0

    t_m0 = time.perf_counter()
    for _, _, T, Y in primary_768_cases:
        m = CleanMachine(T, Y)
        h_m, p_m, b_m = m.A[1], math.lcm(m.A[2], m.B[2]), m.B[1]
        _ = (h_m, p_m, b_m, m.layer(1_000_000_000, 0))
    py_min_768_sec = time.perf_counter() - t_m0

    count_buf = io.StringIO()
    _emit_plans_text(counter_512_cases, (9, 4096, 1_000_000_000), False, count_buf)

    phase_buf = io.StringIO()
    _emit_plans_text(six_cases + counter_512_cases, (1_000_000_000,), True, phase_buf)

    with tempfile.TemporaryDirectory(prefix="ad216q_cleanroom_cpp_") as td_s:
        td = Path(td_s)
        cpp_p = td / "timeit.cpp"
        bin_p = td / "bench"
        cpp_p.write_text(_TIMEIT_CPP, encoding="utf-8")
        subprocess.run(["clang++", "-O3", "-std=c++17", str(cpp_p), "-o", str(bin_p)], check=True)

        def _run_bench(inp_str: str) -> list[dict[str, Any]]:
            proc = subprocess.run(
                [str(bin_p)],
                input=inp_str,
                text=True,
                capture_output=True,
                check=True,
            )
            return _parse_csv_output(proc.stdout)

        dev_rows = _run_bench(dev_buf.getvalue())
        test_rows = _run_bench(all_buf.getvalue())
        count_rows = _run_bench(count_buf.getvalue())
        phase_rows = _run_bench(phase_buf.getvalue())

    # Fit Apple Silicon weights ONLY on `dev`:
    apple_weights = {
        str(L): _fit_trimmed_nnls([r for r in dev_rows if r["L"] == L])
        for L in (9, 4096, 1_000_000_000)
    }
    apple_map_to_entry_ratio = round(
        apple_weights["1000000000"][1] / max(1e-12, apple_weights["1000000000"][2]),
        4,
    )

    # Verify `score = entries + 8 * maps` matches `1,804 / 1,804` decisions under archived weights:
    arch_test_774 = _evaluate_panel_decisions(test_rows, ARCHIVED_WEIGHTS, lambda g, i, L: L == 1_000_000_000)
    arch_count_512 = _evaluate_panel_decisions(count_rows, ARCHIVED_WEIGHTS, lambda g, i, L: L == 1_000_000_000)
    arch_phase_518 = _evaluate_panel_decisions(phase_rows, ARCHIVED_WEIGHTS, lambda g, i, L: L == 1_000_000_000)
    total_archived_8x_matches = (
        arch_test_774["matches_entries_plus_8maps"]
        + arch_count_512["matches_entries_plus_8maps"]
        + arch_phase_518["matches_entries_plus_8maps"]
    )
    assert total_archived_8x_matches == 1804

    # Apple Silicon evaluation under `apple_weights`:
    apple_primary_L9 = _evaluate_panel_decisions(test_rows, apple_weights, lambda g, i, L: g != "six" and L == 9)
    apple_primary_L4096 = _evaluate_panel_decisions(test_rows, apple_weights, lambda g, i, L: g != "six" and L == 4096)
    apple_primary_1B = _evaluate_panel_decisions(test_rows, apple_weights, lambda g, i, L: g != "six" and L == 1_000_000_000)
    apple_six_1B_pre = _evaluate_panel_decisions(test_rows, apple_weights, lambda g, i, L: g == "six" and L == 1_000_000_000)
    apple_count_1B_pre = _evaluate_panel_decisions(count_rows, apple_weights, lambda g, i, L: L == 1_000_000_000)
    apple_phase_518_post = _evaluate_panel_decisions(phase_rows, apple_weights, lambda g, i, L: L == 1_000_000_000)
    assert apple_primary_1B["used_extra_peak_bit"] == 0
    assert apple_phase_518_post["used_extra_peak_bit"] == 0

    # Spotlight Counter 226 & Counter 420 on Apple Silicon:
    c226_rows = [r for r in phase_rows if r["group"] == "count" and r["id"] == 226]
    c420_rows = [r for r in phase_rows if r["group"] == "count" and r["id"] == 420]

    def _extract_spotlight(rows_s: list[dict[str, Any]]) -> dict[str, Any]:
        r_min = next(r for r in rows_s if "min" in r["plan"].split("+"))
        r_k0 = next(r for r in rows_s if "k0" in r["plan"].split("+"))
        r_ph = min(
            [r for r in rows_s if "phase" in r["plan"]],
            key=lambda r: 0.5 * (r["ns0"] + r["ns1"]),
        )
        return {
            "layered_min": {
                "live_states": r_min["live"],
                "cap_ids": r_min["cap"],
                "maps": r_min["nodes"],
                "entries": r_min["ops"],
                "apple_mean_ns": round(0.5 * (r_min["ns0"] + r_min["ns1"]), 2),
            },
            "stationary_k0": {
                "live_states": r_k0["live"],
                "cap_ids": r_k0["cap"],
                "maps": r_k0["nodes"],
                "entries": r_k0["ops"],
                "apple_mean_ns": round(0.5 * (r_k0["ns0"] + r_k0["ns1"]), 2),
            },
            "coordinate_changed_phase": {
                "plan": r_ph["plan"],
                "live_states": r_ph["live"],
                "cap_ids": r_ph["cap"],
                "maps": r_ph["nodes"],
                "entries": r_ph["ops"],
                "apple_mean_ns": round(0.5 * (r_ph["ns0"] + r_ph["ns1"]), 2),
            },
        }

    spot_226 = _extract_spotlight(c226_rows)
    spot_420 = _extract_spotlight(c420_rows)
    assert spot_226["layered_min"]["live_states"] == 8
    assert spot_226["stationary_k0"]["live_states"] == 9 and spot_226["stationary_k0"]["cap_ids"] == 25
    assert spot_226["coordinate_changed_phase"]["live_states"] == 8 and spot_226["coordinate_changed_phase"]["cap_ids"] == 8
    assert spot_420["coordinate_changed_phase"]["live_states"] == 2

    # Break-even query counts `Q*` on Apple Silicon (`768` primary long tasks):
    choose_sec = 0.0021
    cpp_setup_full_sec = apple_primary_1B["sum_all_setup_ns"] / 1e9
    cpp_setup_min_sec = apple_primary_1B["sum_min_setup_ns"] / 1e9
    save_vs_min_sec = (apple_primary_1B["sum_min_ns"] - apple_primary_1B["sum_pick_ns"]) / 1e9
    save_vs_raw_sec = (apple_primary_1B["sum_raw_ns"] - apple_primary_1B["sum_pick_ns"]) / 1e9
    q_star_vs_layered = math.ceil(
        (choose_sec + py_full_768_sec + cpp_setup_full_sec - py_min_768_sec - cpp_setup_min_sec)
        / max(1e-12, save_vs_min_sec)
    )
    q_star_vs_free_raw = math.ceil(
        (choose_sec + py_full_768_sec + cpp_setup_full_sec) / max(1e-12, save_vs_raw_sec)
    )
    _ = synth_all_sec

    payload = {
        "experiment": "phase_ad_followup20b_prior_ad216q_replication",
        "bounded_6774_census_verification": {
            "total_bounded_rules": 6774,
            "stationary_extra_distinctions_somewhere": stat_extra_6774,
            "payload_smaller_without_peak_bit_cap_at_L9": payload_wins_L9,
            "payload_smaller_without_peak_bit_cap_at_1e9": len(payload_wins_1B_ids),
            "six_challenge_ids": payload_wins_1B_ids,
        },
        "coordinate_change_and_lean_sharpness_verification": {
            "lean4_module": "scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean",
            "primary_768_commuting_bijective_letters": primary_commuting_count,
            "short_horizon_product_checks_9_37_218": short_horizon_checks,
            "billion_horizon_stationary_width_checks": billion_width_checks,
            "four_invalid_shortcut_counterexamples": invalid_shortcuts,
        },
        "archived_formula_verification_entries_plus_8maps": {
            "archived_1e9_weights": ARCHIVED_WEIGHTS["1000000000"],
            "archived_maps_to_entries_coeff_ratio": round(
                ARCHIVED_WEIGHTS["1000000000"][1] / ARCHIVED_WEIGHTS["1000000000"][2], 4
            ),
            "matched_test_774": arch_test_774["matches_entries_plus_8maps"],
            "matched_count_512": arch_count_512["matches_entries_plus_8maps"],
            "matched_phase_518": arch_phase_518["matches_entries_plus_8maps"],
            "total_matched_decisions": f"{total_archived_8x_matches} / 1804",
        },
        "primary_768_structural_and_apple_silicon_timing": {
            "extra_distinctions_in_final_13_steps": f"{final13_info['extra_distinctions_in_final_13_steps']} / 768",
            "apple_dev_fitted_weights": apple_weights,
            "apple_maps_to_entries_coeff_ratio": apple_map_to_entry_ratio,
            "literal_9_symbols": apple_primary_L9,
            "literal_4096_symbols": apple_primary_L4096,
            "recursive_1e9_symbols": apple_primary_1B,
            "apple_setup_breakeven_queries_per_task": {
                "vs_layered_min_Q_star": q_star_vs_layered,
                "vs_free_raw_Q_star": q_star_vs_free_raw,
                "archived_linux_reference": {"vs_layered": 1062, "vs_free_raw": 2968},
            },
        },
        "challenge_6_and_exploratory_512_counters_before_vs_after_coord_change": {
            "six_challenges_before_phase": apple_six_1B_pre,
            "counters_512_before_phase": apple_count_1B_pre,
            "combined_518_after_commuting_bijection_phase": apple_phase_518_post,
            "spotlight_counter_226": spot_226,
            "spotlight_counter_420": spot_420,
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "census": payload["bounded_6774_census_verification"],
                "archived_8x_matches": payload["archived_formula_verification_entries_plus_8maps"][
                    "total_matched_decisions"
                ],
                "apple_coeff_ratio": apple_map_to_entry_ratio,
                "primary_1B": apple_primary_1B,
                "phase_518": apple_phase_518_post,
                "spot_226": spot_226,
                "spot_420": spot_420,
                "wall_seconds": payload["wall_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
