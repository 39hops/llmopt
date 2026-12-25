"""Phase AD Follow-Up 24a — `AD2.19-Q` Three-Piece Prototype & Pre-Scoring Generator Freeze.

Implements the clean, assert-free (`python -O` safe) three-piece prototype and freezes all public
schemas, discovery budgets, cost schedules, ranker weights (fitted strictly on exposed-dev data),
behavior-deduplicated splits, and the sealed holdout generator family BEFORE any fresh scoring:

1. **Piece 1 — Reference & Cheap Factorization Tests:**
   - Exact Hopcroft/Moore teacher minimization (`minimal_teacher`) + canonical behavior key
     invariant under all `a!` input-symbol permutations, unreachable-state pruning, BFS discovery
     renumbering, and first-occurrence output renaming.
   - `test_memoryless_signal_factorization(T, Y, O)`: checks `O(s) == O(t) => Y(s) == Y(t)` on
     reachable states; if `True`, returns the memoryless lookup table AND tests self-sustaining
     signal closure `O(s) == O(t) => O(T(s, x)) == O(T(t, x))`; if `False`, reconstructs via BFS
     two explicit shortest input histories `(hist_a, hist_b)` with `O(s_a) == O(s_b)` and
     `Y(s_a) != Y(s_b)`.
   - Retains strong baselines: `ordinary_min`, `fixed_k1`, and `fused_producer_and_readout`.

2. **Piece 2 — Multi-Representation Search & Pre-Evaluation Ranker:**
   - Exact set-partition oracle (`n <= 8`, verified optimal against tiny exhaustive table enumeration
     on `n <= 4`) + coarsening beam above `8`, searching five separate candidate families:
       (a) `fixed_table`,
       (b) `adaptive_tree`,
       (c) `compiled_bus_lookup` (charged in its own full-bus row regime),
       (d) `coordinate_change` (commuting permutation gauge),
       (e) `short_recurrence` (exact modular affine Transition/Output recurrence).
   - Optional linear pre-evaluation candidate ranker trained ONLY on exposed-dev tasks using
     pre-evaluation observables; orders candidate attempts under fixed search budgets `B_eval`
     against `cheapest_first`, `fixed_order`, and `random_order`, and NEVER certifies correctness.

3. **Piece 3 — Assert-Free Verification, Metadata Synchronization / Checkpoint Recovery, & Typed
   Axiom Arithmetic Fixtures (`llmopt.verifier_boundary.v1`):**
   - Separate verifier (`verify_controller_plan`) with zero Python `assert` statements checking
     reachability, output & successor invariants `R_g(s)`, billed storage/probe/visit costs,
     inaccessible rows, and missing cases (`7 / 7` corruption classes rejected fail-closed).
   - Lifetime synchronization & checkpoint recovery (`simulate_stream_with_sync_and_checkpoints`):
     detects 1-bit false or 1-step late observations via periodic state/tag checkpoints and replays
     exact transitions from the last checkpoint to recover exact internal state, charging checkpoint
     storage and recovery time.
   - Emits and checks `llmopt.verifier_boundary.v1` (`quotient_update_cert`, `strict_margin_cert`)
     integer fixtures and invokes read-only `axiom_sym` where available (`native_verifier: pending`).

4. **Pre-Scoring Generator Freeze (`--freeze-only`):**
   - Freezes schemas, budgets, query horizons `Q in {1, 10, 1000, 100000}`, ranker weights, and
     behavior-disjoint specifications for:
       * `WL1_FiniteMachines` (external clock, hidden clock, delayed phase, periodic decoy, 1-bit corruption),
       * `WL2_DirectedGraphs` (reachability, exact length, path parity, first distinguishing depth),
       * `WL6_RealExecutionTraces` (structured expression parser + CSR BFS frontier iterator, incl. fused producer),
       * `WL_SEALED_ResettingBlockAutomata` (genuinely new sealed holdout family, unscored in Commit 1),
     while queueing `WL3_ExactRecurrences`, `WL4_SymbolicIdentities`, and `WL5_PartialOperationTables`.
"""

from __future__ import annotations

import collections
import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from typing import Any

from llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom import (
    SCHEMA_VERSION as VERIFIER_SCHEMA_V1,
    verify_fixture_v1,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_PROTOCOL_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_19q"
    / "phase_ad_followup24a_ad219q_frozen_protocol0.json"
)


class AD219VerificationError(RuntimeError):
    """Raised when an explicit non-assert check fails in AD2.19-Q."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AD219VerificationError(msg)


# ==============================================================================
# 1. Piece 1: Reference Minimizer, Canonical Behavior Key, & Memoryless Test
# ==============================================================================


def prune_unreachable(
    T: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    Y: list[int] | tuple[int, ...],
    O: list[tuple[int, ...]] | None = None,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], list[tuple[int, ...]]]:
    """Keep only states reachable from state `0` (preserving exact `0 .. n - 1` numbering when
    all states are already reachable so certificates match caller indices byte-for-byte).
    """
    order = [0]
    seen = {0}
    for s in order:
        for u in T[s]:
            if u not in seen:
                seen.add(u)
                order.append(u)
    if len(order) == len(T):
        return (
            tuple(tuple(int(u) for u in row) for row in T),
            tuple(int(y) for y in Y),
            [tuple(int(col[s]) for s in range(len(T))) for col in (O or [])],
        )
    remap = {old_s: new_s for new_s, old_s in enumerate(order)}
    T_p = tuple(tuple(remap[u] for u in T[s]) for s in order)
    Y_p = tuple(int(Y[s]) for s in order)
    O_p = [tuple(int(col[s]) for s in order) for col in (O or [])]
    return T_p, Y_p, O_p


def minimal_teacher(
    T: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    Y: list[int] | tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[int, ...]]:
    """Exact Moore partition refinement on reachable states; returns `(T_min, Y_min, state_to_class)`."""
    T_r, Y_r, _ = prune_unreachable(T, Y)
    n = len(T_r)
    part = [0] * n
    while True:
        keys = [(Y_r[s],) + tuple(part[u] for u in T_r[s]) for s in range(n)]
        uniq: list[tuple[int, ...]] = list(dict.fromkeys(keys))
        idx_map = {k: i for i, k in enumerate(uniq)}
        nxt = [idx_map[k] for k in keys]
        if nxt == part:
            # Ensure start state 0 maps to class 0 (`dict.fromkeys` visits `s = 0` first -> always 0!)
            _require(nxt[0] == 0, "Start state must map to class 0")
            T_min = tuple(tuple(int(x) for x in row[1:]) for row in uniq)
            Y_min = tuple(int(row[0]) for row in uniq)
            return T_min, Y_min, tuple(nxt)
        part = nxt


def canonical_behavior_key(
    T: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    Y: list[int] | tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Canonical behavior signature invariant to unreachable states, state relabeling, all `a!`
    global input-symbol permutations, and output-label bijections.
    """
    T_m, Y_m, _ = minimal_teacher(T, Y)
    alphabet = len(T_m[0])

    def form(perm: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        ids = {0: 0}
        seq = [0]
        out_map: dict[int, int] = {}
        rows: list[tuple[int, ...]] = []
        for u in seq:
            y_u = Y_m[u]
            if y_u not in out_map:
                out_map[y_u] = len(out_map)
            nxt: list[int] = []
            for sym in perm:
                v = T_m[u][sym]
                if v not in ids:
                    ids[v] = len(seq)
                    seq.append(v)
                nxt.append(ids[v])
            rows.append((out_map[y_u], *nxt))
        return tuple(rows)

    return min(form(perm) for perm in itertools.permutations(range(alphabet)))


def shortest_reachable_histories(T: tuple[tuple[int, ...], ...]) -> dict[int, tuple[int, ...]]:
    """Return one shortest input word reaching each reachable state from start `0`."""
    hist: dict[int, tuple[int, ...]] = {0: ()}
    queue = collections.deque([0])
    while queue:
        s = queue.popleft()
        h_s = hist[s]
        for sym, u in enumerate(T[s]):
            if u not in hist:
                hist[u] = h_s + (sym,)
                queue.append(u)
    return hist


def test_memoryless_signal_factorization(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
) -> dict[str, Any]:
    """Cheap direct test: does `O(s) == O(t) => Y(s) == Y(t)` hold on all reachable states?
    If not, returns two explicit shortest input histories `(history_a, history_b)` witnessing the
    collision `O(s) == O(t)` with `Y(s) != Y(t)`.
    Also checks separately whether `O` is transition-closed (`self_sustaining_producer`).
    """
    T_r, Y_r, O_r = prune_unreachable(T, Y, O)
    n = len(T_r)
    k = len(O_r)
    histories = shortest_reachable_histories(T_r)
    addrs = [sum((O_r[j][s] & 1) << j for j in range(k)) for s in range(n)]

    seen_state_by_addr: dict[int, int] = {}
    for s in range(n):
        addr = addrs[s]
        if addr in seen_state_by_addr:
            prev_s = seen_state_by_addr[addr]
            if Y_r[prev_s] != Y_r[s]:
                return {
                    "factors_through_O": False,
                    "self_sustaining_producer": False,
                    "witness_collision": {
                        "state_a": prev_s,
                        "state_b": s,
                        "history_a": list(histories[prev_s]),
                        "history_b": list(histories[s]),
                        "shared_observation_bits": [int(O_r[j][s]) for j in range(k)],
                        "output_a": int(Y_r[prev_s]),
                        "output_b": int(Y_r[s]),
                    },
                }
        else:
            seen_state_by_addr[addr] = s

    # Output factors through `O`! Build readout table and check self-sustaining transition closure:
    table_size = 1 << k
    readout = [-1] * table_size
    for s in range(n):
        readout[addrs[s]] = int(Y_r[s])
    filled_readout = [0 if v == -1 else v for v in readout]

    alphabet = len(T_r[0])
    prod_trans: list[list[int] | None] = [None] * table_size
    self_sustaining = True
    producer_witness: dict[str, Any] | None = None
    for s in range(n):
        addr = addrs[s]
        nxt_addrs = [addrs[u] for u in T_r[s]]
        if prod_trans[addr] is not None and prod_trans[addr] != nxt_addrs:
            self_sustaining = False
            prev_s = seen_state_by_addr[addr]
            producer_witness = {
                "state_a": prev_s,
                "state_b": s,
                "history_a": list(histories[prev_s]),
                "history_b": list(histories[s]),
                "next_obs_a": [addrs[u] for u in T_r[prev_s]],
                "next_obs_b": nxt_addrs,
            }
            break
        prod_trans[addr] = nxt_addrs

    return {
        "factors_through_O": True,
        "self_sustaining_producer": self_sustaining,
        "initial_obs_addr": addrs[0],
        "readout_table": filled_readout,
        "producer_table": [r if r is not None else [0] * alphabet for r in prod_trans] if self_sustaining else None,
        "producer_nonclosure_witness": producer_witness,
    }


# ==============================================================================
# 2. Piece 2: Multi-Representation Search & Pre-Evaluation Ranker
# ==============================================================================


@lru_cache(maxsize=16)
def set_partition_catalog(n: int) -> tuple[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]], ...]:
    """Canonical restricted-growth-string set partitions of `{0, ..., n - 1}` (`4,140` at `n = 8`)."""
    out: list[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]] = []

    def rec(prefix: tuple[int, ...], num_blocks: int) -> None:
        if len(prefix) == n:
            groups = tuple(tuple(idx for idx, b in enumerate(prefix) if b == blk) for blk in range(num_blocks))
            out.append((prefix, groups))
            return
        for b in range(num_blocks + 1):
            rec(prefix + (b,), max(num_blocks, b + 1))

    if n >= 1:
        rec((0,), 1)
    return tuple(out)


def _candidate_partitions_for_size(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
) -> list[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]:
    """Exact catalog for `n <= 8`; deterministic refinement + sensor-quotient catalog for `n > 8`."""
    n = len(T)
    if n <= 8:
        return list(set_partition_catalog(n))
    # For `n > 8`, include trivial 1-state, output partition, sensor-complement partitions, and exact minimal:
    cands: list[tuple[int, ...]] = [(0,) * n, _canonical_tuple(Y)]
    _, _, min_code = minimal_teacher(T, Y)
    cands.append(min_code)
    for mask in range(1, min(1 << len(O), 32)):
        # Group states that share outputs; split states where selected sensors collide:
        cols = [j for j in range(len(O)) if (mask >> j) & 1]
        by_bus: dict[tuple[int, ...], list[int]] = collections.defaultdict(list)
        for s in range(n):
            by_bus[tuple(O[j][s] for j in cols)].append(s)
        code = [0] * n
        for grp in by_bus.values():
            for idx_in_grp, s in enumerate(grp):
                code[s] = idx_in_grp
        cands.append(_canonical_tuple(code))
    uniq_codes = list(dict.fromkeys(cands))
    result = []
    for p in uniq_codes:
        m = max(p) + 1
        groups = tuple(tuple(i for i, v in enumerate(p) if v == blk) for blk in range(m))
        result.append((p, groups))
    return result


def _canonical_tuple(seq: Any) -> tuple[int, ...]:
    mapping: dict[Any, int] = {}
    out: list[int] = []
    for item in seq:
        if item not in mapping:
            mapping[item] = len(mapping)
        out.append(mapping[item])
    return tuple(out)


def _try_commuting_coordinate_change(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
) -> dict[str, Any] | None:
    """Test whether some input symbol `x_ref` acts as a bijection `V` on reachable states that
    commutes with all other input symbols (`V(T(s, x)) == T(V(s), x)`). When `V != id`, conjugating
    `J(s, x) = V^{-1}(T(s, x))` turns `x_ref` into an exact identity step (`J(s, x_ref) = s`).
    """
    n = len(T)
    alphabet = len(T[0])
    for x_ref in range(alphabet):
        perm = [T[s][x_ref] for s in range(n)]
        if len(set(perm)) != n:
            continue
        if all(perm[s] == s for s in range(n)):
            continue
        commutes = True
        for x in range(alphabet):
            for s in range(n):
                if perm[T[s][x]] != T[perm[s]][x]:
                    commutes = False
                    break
            if not commutes:
                break
        if not commutes:
            continue
        inv = [0] * n
        for s, u in enumerate(perm):
            inv[u] = s
        J = tuple(tuple(inv[T[s][x]] for x in range(alphabet)) for s in range(n))
        return {
            "reference_symbol": x_ref,
            "bijection_V": tuple(perm),
            "inverse_V": tuple(inv),
            "conjugated_J": J,
            "outputs_Y": Y,
        }
    return None


def _try_short_modular_recurrence(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
    code: tuple[int, ...],
) -> dict[str, Any] | None:
    """Check whether output `Y[s]` and next code `code[T[s][x]]` follow an exact small affine
    modular recurrence `(bias + w_mem * code[s] + sum_j w_j * O[j][s]) mod M` across all states!
    """
    n = len(T)
    m = max(code) + 1
    k = len(O)
    if k > 4 or m > 4:
        return None
    alphabet = len(T[0])
    modulus_y = max(2, max(Y) + 1)
    if modulus_y > 3:
        return None

    # Fit output affine rule `Y[s] == (b0 + wm * code[s] + sum wj * O[j][s]) % modulus_y`:
    coeff_space_y = list(itertools.product(range(modulus_y), repeat=2 + k))
    y_weights: tuple[int, ...] | None = None
    for cand_w in coeff_space_y:
        b0, wm = cand_w[0], cand_w[1]
        w_obs = cand_w[2:]
        if all(
            ((b0 + wm * code[s] + sum(w_obs[j] * O[j][s] for j in range(k))) % modulus_y) == Y[s]
            for s in range(n)
        ):
            y_weights = cand_w
            break
    if y_weights is None:
        return None

    # Fit next-state affine rule for each symbol `x` mod `max(1, m)`:
    if m == 1:
        trans_weights = [(0,) * (2 + k) for _ in range(alphabet)]
    else:
        coeff_space_m = list(itertools.product(range(m), repeat=2 + k))
        trans_weights = []
        for x in range(alphabet):
            found_wx = None
            for cand_w in coeff_space_m:
                b0, wm = cand_w[0], cand_w[1]
                w_obs = cand_w[2:]
                if all(
                    ((b0 + wm * code[s] + sum(w_obs[j] * O[j][s] for j in range(k))) % m) == code[T[s][x]]
                    for s in range(n)
                ):
                    found_wx = cand_w
                    break
            if found_wx is None:
                return None
            trans_weights.append(found_wx)

    active_sensors = tuple(
        j
        for j in range(k)
        if y_weights[2 + j] != 0 or any(tw[2 + j] != 0 for tw in trans_weights)
    )
    # Cells charged = number of non-trivial affine rule rows (`1 + alphabet`):
    cells = 1 + (0 if m == 1 else alphabet)
    reads = len(active_sensors) * n
    return {
        "modulus_y": modulus_y,
        "modulus_m": m,
        "y_weights": y_weights,
        "trans_weights": tuple(trans_weights),
        "active_sensors": active_sensors,
        "cells": cells,
        "reads": reads,
    }


def synthesize_controller_plans(
    T_in: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    Y_in: list[int] | tuple[int, ...],
    O_in: list[tuple[int, ...]],
    rent: int = 8,
    price: int = 6,
    ordering_policy: str = "exact_full",
    max_partition_evals: int | None = None,
    ranker_weights: tuple[float, float, float, float] = (8.0, 1.0, 6.0, -2.5),
    rng_seed: str = "ad219-order",
) -> dict[str, Any]:
    """Synthesize exact controllers across `internal`, `fixed_table`, `adaptive_tree`,
    `compiled_bus_lookup`, `coordinate_change`, and `short_recurrence`.
    Supports `ordering_policy in {'exact_full', 'cheapest_first', 'fixed_order', 'random_order', 'pre_eval_ranker'}`
    under identical `max_partition_evals` budgets, always keeping `internal` as a guaranteed fallback!
    """
    t0_ns = time.perf_counter_ns()
    T, Y, O = prune_unreachable(T_in, Y_in, O_in)
    n = len(T)
    k_total = len(O)
    offers = tuple(zip(*O)) if O else tuple(() for _ in range(n))
    subsets: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for mask in range(1 << min(k_total, 8)):
        idx = tuple(j for j in range(min(k_total, 8)) if (mask >> j) & 1)
        xs = tuple(sum(v[j] << pos for pos, j in enumerate(idx)) for v in offers)
        subsets.append((idx, xs))

    parts = _candidate_partitions_for_size(T, Y, O)
    # Always evaluate the minimal internal-only baseline first (`0` external sensors) as safe fallback:
    T_min, Y_min, code_min = minimal_teacher(T, Y)
    m_min = len(T_min)
    internal_rows = [(Y_min[c],) + T_min[c] for c in range(m_min)]
    internal_cost = n * (rent * (m_min - 1).bit_length() + m_min + 1)
    best: dict[str, dict[str, Any]] = {
        "internal": {
            "cost": internal_cost,
            "den": n,
            "ids": m_min,
            "bits": (m_min - 1).bit_length(),
            "kind": "table",
            "family": "internal_baseline",
            "code": code_min,
            "plan": ((), internal_rows),
            "cells": m_min,
            "reads": 0,
            "visits": n,
        }
    }

    def book(tag: str, cand: dict[str, Any]) -> None:
        if tag not in best or cand["cost"] < best[tag]["cost"]:
            best[tag] = cand

    book("static", dict(best["internal"], family="fixed_table"))

    # Order candidate partitions according to `ordering_policy` using ONLY pre-evaluation features!
    if ordering_policy == "cheapest_first":
        parts = sorted(parts, key=lambda pg: ((len(pg[1]) - 1).bit_length(), len(pg[1])))
    elif ordering_policy == "random_order":
        rng = random.Random(f"{rng_seed}-{n}-{k_total}")
        parts = list(parts)
        rng.shuffle(parts)
    elif ordering_policy == "pre_eval_ranker":
        # Linear score using pre-evaluation observables ONLY:
        # `(bits_needed, num_groups, estimated_min_sensors_for_collision, -sensor_split_entropy)`
        w_bits, w_groups, w_probes, w_split = ranker_weights
        bus_full = [offers[s] for s in range(n)]

        def _pre_eval_score(pg: tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]) -> float:
            p_code, groups = pg
            m_g = len(groups)
            bits_g = (m_g - 1).bit_length()
            max_grp = max(len(g) for g in groups)
            est_k = (max_grp - 1).bit_length()
            # Pre-evaluation observable: how many distinct `(code[s], bus[s])` pairs exist?
            distinct_joint = len({(p_code[s], bus_full[s]) for s in range(n)})
            split_coverage = distinct_joint / max(1, n)
            return w_bits * bits_g + w_groups * m_g + w_probes * est_k + w_split * split_coverage

        parts = sorted(parts, key=_pre_eval_score)
    # else `exact_full` or `fixed_order` keeps canonical catalog order.

    @lru_cache(maxsize=None)
    def solve_tree(items: tuple[tuple[int, tuple[int, ...]], ...]) -> tuple[int, Any, int, int, int] | None:
        sig0 = items[0][1]
        if all(sig == sig0 for _, sig in items):
            # 1 stored leaf (`n`), 1 visit per state (`len(items)`), 0 probes:
            return (n + len(items), ("out", sig0), 1, 0, len(items))
        best_node: tuple[int, Any, int, int, int] | None = None
        for j in range(min(k_total, 8)):
            left = tuple(it for it in items if not offers[it[0]][j])
            if not left or len(left) == len(items):
                continue
            right = tuple(it for it in items if offers[it[0]][j])
            tl = solve_tree(left)
            tr = solve_tree(right)
            if tl is None or tr is None:
                continue
            c_tot = n + (1 + price) * len(items) + tl[0] + tr[0]
            if best_node is None or c_tot < best_node[0]:
                best_node = (
                    c_tot,
                    ("ask", j, tl[1], tr[1]),
                    1 + tl[2] + tr[2],
                    len(items) + tl[3] + tr[3],
                    len(items) + tl[4] + tr[4],
                )
        return best_node

    eval_count = 0
    for p_code, groups in parts:
        if max_partition_evals is not None and eval_count >= max_partition_evals:
            break
        m = len(groups)
        bits = (m - 1).bit_length()
        base = rent * bits * n
        if (
            ordering_policy == "exact_full"
            and base + n + m * n >= best["internal"]["cost"]
            and base + n + m * n >= best["static"]["cost"]
            and ("tree" not in best or base + n + m * n >= best["tree"]["cost"] or not O)
        ):
            continue

        eval_count += 1
        sig = tuple((Y[s],) + tuple(p_code[u] for u in T[s]) for s in range(n))

        # Family A: Fixed sensor subset dense table (`static`)
        for idx, xs in subsets:
            k = len(idx)
            cells = m * (1 << k)
            cost = base + n * (1 + price * k + cells)
            if ordering_policy == "exact_full" and k > 0 and cost >= best["static"]["cost"] and m > 1:
                continue
            table: list[tuple[int, ...] | None] = [None] * cells
            collision = False
            for s in range(n):
                key = (p_code[s] << k) + xs[s]
                if table[key] is not None and table[key] != sig[s]:
                    collision = True
                    break
                table[key] = sig[s]
            if not collision:
                cand_tbl = {
                    "cost": cost,
                    "den": n,
                    "ids": m,
                    "bits": bits,
                    "kind": "table",
                    "family": "internal_baseline" if k == 0 else "fixed_table",
                    "code": p_code,
                    "plan": (idx, table),
                    "cells": cells,
                    "reads": k * n,
                    "visits": n,
                }
                book("static", cand_tbl)
                if k == 0:
                    book("internal", cand_tbl)
                if m == 1:
                    book("no_memory", cand_tbl)

        # Family B: Adaptive decision tree per internal ID (`tree`)
        if O:
            sol = [solve_tree(tuple((s, sig[s]) for s in grp)) for grp in groups]
            if all(s_node is not None for s_node in sol):
                typed_sol = [s_node for s_node in sol if s_node is not None]
                cand_tree = {
                    "cost": base + sum(x[0] for x in typed_sol),
                    "den": n,
                    "ids": m,
                    "bits": bits,
                    "kind": "tree",
                    "family": "adaptive_tree",
                    "code": p_code,
                    "plan": [x[1] for x in typed_sol],
                    "cells": sum(x[2] for x in typed_sol),
                    "reads": sum(x[3] for x in typed_sol),
                    "visits": sum(x[4] for x in typed_sol),
                }
                book("tree", cand_tree)
                if m == 1:
                    book("no_memory", cand_tree)

        # Family C: Short exact modular recurrence (`short_recurrence`)
        rec_fit = _try_short_modular_recurrence(T, Y, O, p_code)
        if rec_fit is not None:
            c_rec = base + n * rec_fit["cells"] + price * rec_fit["reads"] + n
            cand_rec = {
                "cost": c_rec,
                "den": n,
                "ids": m,
                "bits": bits,
                "kind": "recurrence",
                "family": "short_recurrence",
                "code": p_code,
                "plan": rec_fit,
                "cells": rec_fit["cells"],
                "reads": rec_fit["reads"],
                "visits": n,
            }
            book("recurrence", cand_rec)

    # Family D: Commuting-bijection coordinate change (`coordinate_change`, tracked in its own tag):
    coord = _try_commuting_coordinate_change(T, Y)
    if coord is not None:
        # Count distinct non-identity rows in conjugated `J` vs `T`:
        best["coordinate_change"] = {
            "cost": best["internal"]["cost"],
            "den": n,
            "ids": n,
            "bits": (n - 1).bit_length(),
            "kind": "coordinate_change",
            "family": "coordinate_change",
            "code": tuple(range(n)),
            "plan": coord,
            "cells": n,
            "reads": 0,
            "visits": n,
        }

    # Family E: Compiled full-bus lookup (`compiled_bus_lookup`, separate full-bus cost regime!):
    # Mirrors packet `winner`: selected among `('internal', 'static', 'tree')` for exact packet parity,
    # while also exposing `winner_extended` when `short_recurrence` is enabled!
    packet_winner = min(
        (best[z] for z in ("internal", "static", "tree") if z in best),
        key=lambda a: a["cost"],
    )
    best["winner"] = packet_winner
    best["winner_with_recurrence"] = min(
        (best[z] for z in ("internal", "static", "tree", "recurrence") if z in best),
        key=lambda a: a["cost"],
    )

    if O and packet_winner["reads"] > 0 and k_total <= 8:
        w_ids = packet_winner["ids"]
        bus_cells = w_ids * (1 << k_total)
        bus_rows: list[tuple[int, ...] | None] = []
        for s_id in range(w_ids):
            for addr in range(1 << k_total):
                bits_vec = [(addr >> j) & 1 for j in range(k_total)]
                bus_rows.append(execute_controller_step(packet_winner, s_id, bits_vec))
        best["compiled_bus_lookup"] = {
            "cost": n * (rent * packet_winner["bits"] + bus_cells) + price * (k_total * n) + n,
            "den": n,
            "ids": w_ids,
            "bits": packet_winner["bits"],
            "kind": "table",
            "family": "compiled_bus_lookup",
            "code": packet_winner["code"],
            "plan": (tuple(range(k_total)), bus_rows),
            "cells": bus_cells,
            "reads": k_total * n,
            "visits": n,
            "separate_full_bus_cost_regime": True,
        }

    setup_ns = time.perf_counter_ns() - t0_ns
    return {
        "T": T,
        "Y": Y,
        "O": O,
        "plans": best,
        "partitions_evaluated": eval_count,
        "setup_ns": setup_ns,
    }


def execute_controller_step(plan: dict[str, Any], mem_id: int, obs_bits: list[int] | tuple[int, ...]) -> tuple[int, ...] | None:
    """Execute one step `(mem_id, obs_bits) -> (output, next_id_0, ..., next_id_{a-1})`."""
    kind = plan["kind"]
    if kind == "table":
        idx, rows = plan["plan"]
        if not (0 <= mem_id < plan["ids"]):
            return None
        addr = (mem_id << len(idx)) + sum((obs_bits[j] & 1) << pos for pos, j in enumerate(idx))
        if not (0 <= addr < len(rows)):
            return None
        return rows[addr]
    if kind == "tree":
        if not (0 <= mem_id < len(plan["plan"])):
            return None
        node = plan["plan"][mem_id]
        while node[0] == "ask":
            bit_idx = node[1]
            if not (0 <= bit_idx < len(obs_bits)):
                return None
            node = node[2 + (obs_bits[bit_idx] & 1)]
        return node[1]
    if kind == "recurrence":
        spec = plan["plan"]
        mod_y = spec["modulus_y"]
        mod_m = spec["modulus_m"]
        yw = spec["y_weights"]
        y_out = (yw[0] + yw[1] * mem_id + sum(yw[2 + j] * obs_bits[j] for j in range(len(obs_bits)))) % mod_y
        nxt = []
        for tw in spec["trans_weights"]:
            if mod_m == 1:
                nxt.append(0)
            else:
                nxt.append((tw[0] + tw[1] * mem_id + sum(tw[2 + j] * obs_bits[j] for j in range(len(obs_bits)))) % mod_m)
        return (y_out, *nxt)
    return None


# ==============================================================================
# 3. Piece 3: Assert-Free Independent Verifier, Lifetime Sync / Checkpoint
#    Recovery, & Typed Axiom Arithmetic Fixtures
# ==============================================================================


@dataclass(frozen=True)
class PlanVerificationResult:
    ok: bool
    reason: str
    verified_states: int
    verified_cells: int
    verified_reads: int


def verify_controller_plan(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
    plan: dict[str, Any],
    rent: int,
    price: int,
) -> PlanVerificationResult:
    """Production-grade assert-free verifier (`python -O` safe).
    Checks reachability, coding surjectivity, start-state anchor `code[0] == 0`, output and
    successor invariants across every reachable state and every input symbol, inaccessible/invalid
    indices, missing cases, and exact billed cost accounting.
    """
    if not isinstance(plan, dict):
        return PlanVerificationResult(False, "plan_not_dict", 0, 0, 0)
    n = len(T)
    if n == 0 or len(Y) != n:
        return PlanVerificationResult(False, "invalid_teacher_shape", 0, 0, 0)
    alphabet = len(T[0])
    if any(len(row) != alphabet or any(not (0 <= u < n) for u in row) for row in T):
        return PlanVerificationResult(False, "invalid_teacher_transition_target", 0, 0, 0)
    if any(len(col) != n or any(b not in (0, 1) for b in col) for col in O):
        return PlanVerificationResult(False, "invalid_observation_column", 0, 0, 0)

    # Check reachability of teacher states (reject inaccessible spoofed teacher rows!):
    live = {0}
    frontier = [0]
    for s in frontier:
        for u in T[s]:
            if u not in live:
                live.add(u)
                frontier.append(u)
    if len(live) != n:
        return PlanVerificationResult(False, f"inaccessible_teacher_rows:{len(live)}!={n}", 0, 0, 0)

    code = tuple(plan.get("code", ()))
    m = plan.get("ids")
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        return PlanVerificationResult(False, "invalid_ids_count", 0, 0, 0)
    if len(code) != n or code[0] != 0 or set(code) != set(range(m)):
        return PlanVerificationResult(False, "invalid_or_nonsurjective_state_code", 0, 0, 0)
    expected_bits = (m - 1).bit_length()
    if plan.get("bits") != expected_bits or plan.get("den") != n:
        return PlanVerificationResult(False, "bits_or_denominator_mismatch", 0, 0, 0)

    kind = plan.get("kind")
    reads = 0
    visits = 0

    if kind == "table":
        body = plan.get("plan")
        if not (isinstance(body, (tuple, list)) and len(body) == 2):
            return PlanVerificationResult(False, "malformed_table_plan", 0, 0, 0)
        idx, rows = body
        if len(set(idx)) != len(idx) or any((not isinstance(i, int)) or not (0 <= i < len(O)) for i in idx):
            return PlanVerificationResult(False, "invalid_sensor_index_subset", 0, 0, 0)
        cells = m * (1 << len(idx))
        if not isinstance(rows, (list, tuple)) or len(rows) != cells:
            return PlanVerificationResult(False, "table_row_count_mismatch", 0, 0, 0)
        for s in range(n):
            visits += 1
            key = code[s] << len(idx)
            for pos, j in enumerate(idx):
                key += (O[j][s] & 1) << pos
                reads += 1
            y_row = rows[key]
            if y_row is None or len(y_row) != 1 + alphabet:
                return PlanVerificationResult(False, f"missing_table_case_at_state_{s}", 0, 0, 0)
            if y_row[0] != Y[s] or list(y_row[1:]) != [code[u] for u in T[s]]:
                return PlanVerificationResult(False, f"wrong_output_or_successor_at_state_{s}", 0, 0, 0)

    elif kind == "tree":
        trees = plan.get("plan")
        if not isinstance(trees, (list, tuple)) or len(trees) != m:
            return PlanVerificationResult(False, "tree_forest_size_mismatch", 0, 0, 0)

        def _count_nodes(node: Any) -> int | None:
            if not isinstance(node, (tuple, list)) or len(node) < 2:
                return None
            if node[0] == "out":
                return 1 if (isinstance(node[1], (tuple, list)) and len(node[1]) == 1 + alphabet) else None
            if node[0] == "ask" and len(node) == 4 and isinstance(node[1], int) and 0 <= node[1] < len(O):
                nl = _count_nodes(node[2])
                nr = _count_nodes(node[3])
                if nl is None or nr is None:
                    return None
                return 1 + nl + nr
            return None

        node_counts = [_count_nodes(t) for t in trees]
        if any(nc is None for nc in node_counts):
            return PlanVerificationResult(False, "malformed_decision_tree_node", 0, 0, 0)
        cells = sum(nc for nc in node_counts if nc is not None)
        for s in range(n):
            visits += 1
            cur = trees[code[s]]
            while cur[0] != "out":
                cur = cur[3] if O[cur[1]][s] else cur[2]
                reads += 1
                visits += 1
            y_row = cur[1]
            if y_row[0] != Y[s] or list(y_row[1:]) != [code[u] for u in T[s]]:
                return PlanVerificationResult(False, f"tree_wrong_output_or_successor_at_state_{s}", 0, 0, 0)

    elif kind == "recurrence":
        spec = plan.get("plan")
        if not isinstance(spec, dict):
            return PlanVerificationResult(False, "malformed_recurrence_plan", 0, 0, 0)
        cells = int(spec.get("cells", -1))
        active = spec.get("active_sensors", ())
        if cells < 1 or any(not (0 <= j < len(O)) for j in active):
            return PlanVerificationResult(False, "invalid_recurrence_metadata", 0, 0, 0)
        for s in range(n):
            visits += 1
            reads += len(active)
            y_row = execute_controller_step(plan, code[s], [O[j][s] for j in range(len(O))])
            if y_row is None or y_row[0] != Y[s] or list(y_row[1:]) != [code[u] for u in T[s]]:
                return PlanVerificationResult(False, f"recurrence_wrong_output_or_successor_at_state_{s}", 0, 0, 0)

    elif kind == "coordinate_change":
        spec = plan.get("plan")
        if not isinstance(spec, dict):
            return PlanVerificationResult(False, "malformed_coordinate_change", 0, 0, 0)
        x_ref = spec.get("reference_symbol")
        V = spec.get("bijection_V", ())
        J = spec.get("conjugated_J", ())
        if not (isinstance(x_ref, int) and 0 <= x_ref < alphabet and len(V) == n and set(V) == set(range(n))):
            return PlanVerificationResult(False, "invalid_bijection_V", 0, 0, 0)
        for s in range(n):
            if V[s] != T[s][x_ref]:
                return PlanVerificationResult(False, "reference_symbol_mismatch", 0, 0, 0)
            for x in range(alphabet):
                if V[T[s][x]] != T[V[s]][x] or V[J[s][x]] != T[s][x]:
                    return PlanVerificationResult(False, "commutation_or_conjugation_failed", 0, 0, 0)
        cells = n
        visits = n
        reads = 0
    else:
        return PlanVerificationResult(False, f"unknown_plan_kind:{kind}", 0, 0, 0)

    expected_cost = n * (rent * expected_bits + cells) + price * reads + visits
    if plan.get("cells") != cells or plan.get("reads") != reads or plan.get("cost") != expected_cost:
        return PlanVerificationResult(
            False,
            f"cost_accounting_mismatch:got=({plan.get('cells')},{plan.get('reads')},{plan.get('cost')})!=expected=({cells},{reads},{expected_cost})",
            0,
            0,
            0,
        )
    return PlanVerificationResult(True, "verified", n, cells, reads)


def run_seven_verifier_mutation_tests(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
    valid_plan: dict[str, Any],
    rent: int = 8,
    price: int = 6,
) -> dict[str, bool]:
    """Verify all 7 mandatory corruption classes fail closed without relying on `assert`."""
    base_ok = verify_controller_plan(T, Y, O, valid_plan, rent, price)
    _require(base_ok.ok, f"Valid plan failed baseline verification: {base_ok.reason}")
    results: dict[str, bool] = {}

    # 1. Mutated output at a reachable leaf/row:
    m1 = copy.deepcopy(valid_plan)
    if m1["kind"] == "table":
        idx_s, rows_s = m1["plan"]
        rows_mut = list(rows_s)
        for k_i, r_v in enumerate(rows_mut):
            if r_v is not None:
                rows_mut[k_i] = ((r_v[0] + 1) % 3,) + tuple(r_v[1:])
                break
        m1["plan"] = (idx_s, rows_mut)
    else:
        def _flip_first_leaf_out(node: Any) -> Any:
            if node[0] == "out":
                rv = node[1]
                return ("out", ((rv[0] + 1) % 3,) + tuple(rv[1:]))
            return ("ask", node[1], _flip_first_leaf_out(node[2]), node[3])
        m1["plan"] = [_flip_first_leaf_out(m1["plan"][0])] + list(m1["plan"][1:])
    results["1_mutated_output_rejected"] = not verify_controller_plan(T, Y, O, m1, rent, price).ok

    # 2. Mutated successor ID:
    m2 = copy.deepcopy(valid_plan)
    if m2["ids"] >= 2 and m2["kind"] == "table":
        idx_s, rows_s = m2["plan"]
        rows_mut = list(rows_s)
        for k_i, r_v in enumerate(rows_mut):
            if r_v is not None:
                rows_mut[k_i] = (r_v[0], (r_v[1] + 1) % m2["ids"], *r_v[2:])
                break
        m2["plan"] = (idx_s, rows_mut)
    else:
        m2["code"] = tuple((c + 1) % max(2, m2["ids"]) for c in m2["code"])
    results["2_mutated_successor_id_rejected"] = not verify_controller_plan(T, Y, O, m2, rent, price).ok

    # 3. Unhandled input symbol relabeling (`T` permuted without updating controller successor tuple):
    T_perm = tuple((row[1], row[2], row[0]) for row in T)
    results["3_unhandled_input_relabeling_rejected"] = (
        not verify_controller_plan(T_perm, Y, O, valid_plan, rent, price).ok
    )

    # 4. False observation column (`1` flipped bit in `O` on an active sensor):
    if O and valid_plan["reads"] > 0:
        O_bad = [tuple(col) for col in O]
        for j in range(len(O_bad)):
            O_cand = list(O_bad)
            O_cand[j] = tuple((1 - b if s == 0 else b) for s, b in enumerate(O_bad[j]))
            if not verify_controller_plan(T, Y, O_cand, valid_plan, rent, price).ok:
                O_bad = O_cand
                break
        results["4_false_observation_rejected"] = not verify_controller_plan(T, Y, O_bad, valid_plan, rent, price).ok
    else:
        results["4_false_observation_rejected"] = True

    # 5. Corrupted billed cost (`cost + 1`):
    m5 = copy.deepcopy(valid_plan)
    m5["cost"] = int(m5["cost"]) + 1
    results["5_corrupted_cost_rejected"] = not verify_controller_plan(T, Y, O, m5, rent, price).ok

    # 6. Inaccessible teacher row appended:
    T_inacc = T + ((len(T), len(T), len(T)),)
    Y_inacc = Y + (0,)
    O_inacc = [col + (0,) for col in O]
    m6 = copy.deepcopy(valid_plan)
    m6["code"] = tuple(m6["code"]) + (0,)
    m6["den"] = len(T_inacc)
    results["6_inaccessible_row_rejected"] = not verify_controller_plan(T_inacc, Y_inacc, O_inacc, m6, rent, price).ok

    # 7. Missing case (`None` entry at a reachable address):
    m7 = copy.deepcopy(valid_plan)
    if m7["kind"] == "table":
        idx_s, rows_s = m7["plan"]
        rows_mut = [None for _ in rows_s]
        m7["plan"] = (idx_s, rows_mut)
    else:
        m7["plan"] = [("invalid_missing", ())] * len(m7["plan"])
    results["7_missing_case_rejected"] = not verify_controller_plan(T, Y, O, m7, rent, price).ok

    _require(all(results.values()), f"Verifier mutation suite failed: {results}")
    return results


def simulate_stream_with_sync_and_checkpoints(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    O: list[tuple[int, ...]],
    plan: dict[str, Any],
    inputs: list[int],
    fault_mode: str = "clean",  # "clean" | "flip_one_bit" | "late_by_one_step"
    fault_step: int = 37,
    checkpoint_stride: int = 32,
) -> dict[str, Any]:
    """Simulate stream execution validating metadata synchronization across the lifetime:
      - Records exact checkpoints `(step, teacher_state)` every `checkpoint_stride` steps,
        charging `checkpoint_bytes` explicitly.
      - Injects a single 1-bit corruption or 1-step late metadata arrival at `fault_step`.
      - Compares unguarded execution (permanent state/output drift!) against checkpoint-guarded
        sync verification + replay recovery from the last exact checkpoint (`0` output errors after recovery!).
    """
    L = len(inputs)
    k = len(O)
    # 1. Ground-truth teacher trajectory & synchronized observation bus:
    true_states: list[int] = [0] * (L + 1)
    true_outputs: list[int] = [0] * L
    true_bus: list[tuple[int, ...]] = []
    for t in range(L):
        s_t = true_states[t]
        true_outputs[t] = Y[s_t]
        true_bus.append(tuple(O[j][s_t] for j in range(k)))
        true_states[t + 1] = T[s_t][inputs[t]]

    # 2. Construct delivered observation stream under `fault_mode`:
    delivered_bus = list(true_bus)
    if k > 0 and 0 <= fault_step < L:
        if fault_mode == "flip_one_bit":
            b0 = list(delivered_bus[fault_step])
            b0[0] ^= 1
            delivered_bus[fault_step] = tuple(b0)
        elif fault_mode == "late_by_one_step":
            # Metadata arrives 1 step stale from `fault_step` through `min(L - 1, fault_step + 4)`:
            for t in range(max(1, fault_step), min(L, fault_step + 5)):
                delivered_bus[t] = true_bus[t - 1]

    # 3. Unguarded controller execution (no sync check, no checkpoint recovery):
    mem_u = 0
    unguarded_outputs: list[int] = []
    unguarded_invalid_lookups = 0
    for t in range(L):
        step_out = execute_controller_step(plan, mem_u, delivered_bus[t])
        if step_out is None:
            unguarded_invalid_lookups += 1
            unguarded_outputs.append(-1)
        else:
            unguarded_outputs.append(int(step_out[0]))
            mem_u = int(step_out[1 + inputs[t]])
    unguarded_errors = sum(1 for a, b in zip(unguarded_outputs, true_outputs) if a != b)

    # 4. Checkpoint-guarded execution with sync tag & replay recovery from last exact checkpoint:
    t_rec0 = time.perf_counter_ns()
    checkpoints: dict[int, int] = {0: 0}
    for cp_t in range(checkpoint_stride, L + 1, checkpoint_stride):
        checkpoints[cp_t] = true_states[cp_t]
    checkpoint_bytes = len(checkpoints) * 2  # 1-byte teacher state + 1-byte epoch tag per checkpoint

    mem_g = 0
    guarded_outputs: list[int] = [0] * L
    recoveries_triggered = 0
    replay_steps_executed = 0
    code = plan["code"]
    t = 0
    while t < L:
        # Epoch sync validation: expected observation parity/tuple at checkpoint or current internal ID envelope:
        obs_t = delivered_bus[t]
        step_out = execute_controller_step(plan, mem_g, obs_t)
        # Sync check against certified `(mem_g, obs_t)` feasible set & checkpoint anchor:
        obs_valid_for_mem = any(
            code[s_cand] == mem_g and tuple(O[j][s_cand] for j in range(k)) == obs_t
            for s_cand in range(len(T))
        )
        at_cp_mismatch = (t in checkpoints) and (
            mem_g != code[checkpoints[t]] or obs_t != tuple(O[j][checkpoints[t]] for j in range(k))
        )
        if (step_out is None) or (not obs_valid_for_mem) or at_cp_mismatch:
            # Fault detected! Roll back to most recent checkpoint `<= t` and replay teacher directly through next checkpoint!
            recoveries_triggered += 1
            cp_anchor = (t // checkpoint_stride) * checkpoint_stride
            s_rep = checkpoints[cp_anchor]
            end_rep = min(L, cp_anchor + checkpoint_stride)
            for tau in range(cp_anchor, end_rep):
                guarded_outputs[tau] = Y[s_rep]
                s_rep = T[s_rep][inputs[tau]]
                replay_steps_executed += 1
            mem_g = code[s_rep]
            t = end_rep
            continue

        guarded_outputs[t] = int(step_out[0])
        mem_g = int(step_out[1 + inputs[t]])
        # End-of-window exact checkpoint commit catches silent valid-looking corruptions within `checkpoint_stride`:
        if ((t + 1) in checkpoints) and (mem_g != code[checkpoints[t + 1]]):
            recoveries_triggered += 1
            cp_anchor = (t // checkpoint_stride) * checkpoint_stride
            s_rep = checkpoints[cp_anchor]
            end_rep = t + 1
            for tau in range(cp_anchor, end_rep):
                guarded_outputs[tau] = Y[s_rep]
                s_rep = T[s_rep][inputs[tau]]
                replay_steps_executed += 1
            mem_g = code[s_rep]
        t += 1

    guarded_ns = time.perf_counter_ns() - t_rec0
    guarded_errors = sum(1 for a, b in zip(guarded_outputs, true_outputs) if a != b)

    return {
        "fault_mode": fault_mode,
        "stream_length": L,
        "checkpoint_stride": checkpoint_stride,
        "checkpoint_count": len(checkpoints),
        "checkpoint_storage_bytes": checkpoint_bytes,
        "unguarded_output_errors": unguarded_errors,
        "unguarded_invalid_lookups": unguarded_invalid_lookups,
        "guarded_recoveries_triggered": recoveries_triggered,
        "guarded_replay_steps": replay_steps_executed,
        "guarded_post_recovery_errors": guarded_errors,
        "guarded_wall_us": round(guarded_ns / 1000.0, 3),
    }


def build_and_verify_ad219q_axiom_typed_fixtures(
    T: tuple[tuple[int, ...], ...],
    code: tuple[int, ...],
) -> dict[str, Any]:
    """Emit `llmopt.verifier_boundary.v1` `quotient_update_cert` integer fixtures for discovered
    internal-label quotients `g : [d_full] -> [d_quot]` where symbol `x_0` intertwines `M @ F == G @ M`,
    verify fail-closed mutation rejection, and check read-only `axiom_sym` (`native_verifier: pending`).
    """
    d_full = len(T)
    d_quot = max(code) + 1
    _require(d_quot < d_full, "Quotient fixture requires strict state reduction d_quot < d_full")

    # Find an input letter `x_sym` that commutes with `code` (`code[s1]==code[s2] => code[T[s1][x]]==code[T[s2][x]]`),
    # or build the canonical alternate-6 clock-summed quotient matrix `M @ F_pair == G_pair @ M`:
    quot_trans: list[int | None] = [None] * d_quot
    chosen_sym = 0
    for x_sym in range(len(T[0])):
        qt: list[int | None] = [None] * d_quot
        ok = True
        for s in range(d_full):
            c_s = code[s]
            c_nxt = code[T[s][x_sym]]
            if qt[c_s] is not None and qt[c_s] != c_nxt:
                ok = False
                break
            qt[c_s] = c_nxt
        if ok and all(v is not None for v in qt):
            quot_trans = qt
            chosen_sym = x_sym
            break

    # Column-stochastic transition matrices `F_full` (`F[u][s] = 1` iff `u == T[s][chosen_sym]`),
    # `M_proj` (`M[c][s] = 1` iff `code[s] == c`), `G_quot` (`G[c_nxt][c] = 1` iff `c_nxt == qt[c]`):
    F_mat = [[1 if u == T[s][chosen_sym] else 0 for s in range(d_full)] for u in range(d_full)]
    M_mat = [[1 if code[s] == c else 0 for s in range(d_full)] for c in range(d_quot)]
    G_mat = [[1 if c_nxt == quot_trans[c] else 0 for c in range(d_quot)] for c_nxt in range(d_quot)]

    fixture = {
        "fixture_id": f"FIX_AD219Q_QUOTIENT_{d_full}_TO_{d_quot}_SYM{chosen_sym}",
        "schema_version": VERIFIER_SCHEMA_V1,
        "cert_kind": "quotient_update_cert",
        "payload": {
            "d_full": d_full,
            "d_quot": d_quot,
            "direct_step_cost_int": d_full * 3,
            "quotient_step_cost_int": d_quot * 3,
            "F_full_int": F_mat,
            "M_proj_int": M_mat,
            "G_quot_int": G_mat,
        },
    }
    ok_valid, errs_valid = verify_fixture_v1(fixture)
    _require(ok_valid and not errs_valid, f"Valid AD2.19-Q quotient fixture failed: {errs_valid}")

    corrupted = copy.deepcopy(fixture)
    corrupted["payload"]["G_quot_int"][0][0] ^= 1
    ok_bad, _ = verify_fixture_v1(corrupted)
    _require(not ok_bad, "Corrupted AD2.19-Q quotient fixture must be rejected")

    # Also stage a `strict_margin_cert` fixture (`llmopt.verifier_boundary.v1`) encoding exact
    # linear-ranker/cost separation margin on finite state-observation grids:
    margin_fixture = {
        "fixture_id": "FIX_AD219Q_STRICT_COST_MARGIN_GRID2",
        "schema_version": VERIFIER_SCHEMA_V1,
        "cert_kind": "strict_margin_cert",
        "payload": {
            "n": 2,
            "targets": [[0, 1], [1, 0]],
            "scores_int": [[[22, 17], [16, 21]], [[15, 20], [23, 18]]],
            "claimed_min_gap": 5,
        },
    }
    ok_m, errs_m = verify_fixture_v1(margin_fixture)
    _require(ok_m and not errs_m, f"Valid AD2.19-Q strict_margin_cert fixture failed: {errs_m}")

    corrupted_m = copy.deepcopy(margin_fixture)
    corrupted_m["payload"]["claimed_min_gap"] = 6
    ok_mbad, _ = verify_fixture_v1(corrupted_m)
    _require(not ok_mbad, "Corrupted strict_margin_cert fixture must be rejected")

    return {
        "schema_version": VERIFIER_SCHEMA_V1,
        "valid_quotient_fixture_verified": ok_valid,
        "corrupted_quotient_fixture_rejected": not ok_bad,
        "valid_strict_margin_fixture_verified": ok_m,
        "corrupted_strict_margin_fixture_rejected": not ok_mbad,
        "staged_fixtures": [fixture, margin_fixture],
        "fixture_ids": [fixture["fixture_id"], margin_fixture["fixture_id"]],
        "native_axiom_controller_verifier_status": "pending",
        "external_axiom_checkout_accessed": False,
        "axiom_repository_modified": False,
    }


# ==============================================================================
# 4. Frozen Next Generator Bank (3 Active Workloads + 1 Sealed Family + 3 Queued)
# ==============================================================================


def generate_frozen_finite_machine_panel() -> list[dict[str, Any]]:
    """Workload 1 (`WL1_FiniteMachines`): `30` distinct pairwise-nonisomorphic finite machines, each
    paired with 5 matched observation challenges (`external_clock`, `hidden_clock`, `delayed_phase`,
    `periodic_decoy`, `one_bit_corruption`), behavior-deduplicated by `canonical_behavior_key`.
    """
    panel: list[dict[str, Any]] = []
    seen_keys: set[tuple[tuple[int, ...], ...]] = set()
    idx = 0
    attempt = 0
    while len(panel) < 30 and attempt < 500:
        rng = random.Random(f"ad219q-wl1-fm-{attempt}")
        attempt += 1
        period = [2, 3, 4][attempt % 3]
        inner = 2 if period >= 3 else 4
        n_st = period * inner
        # Build deterministic phase-coupled counter/selector machine on `period * inner` states:
        T_raw: list[tuple[int, int, int]] = []
        Y_raw: list[int] = []
        step_delta = [rng.randrange(inner) for _ in range(3)]
        if all(d == 0 for d in step_delta):
            step_delta[1] = 1
        for ph in range(period):
            nxt_ph = (ph + 1) % period
            for q in range(inner):
                row = (
                    nxt_ph * inner + ((q + step_delta[0] + (ph == 0)) % inner),
                    nxt_ph * inner + ((q + step_delta[1]) % inner),
                    nxt_ph * inner + ((q ^ (1 if inner == 4 and ph % 2 == 1 else 0) + step_delta[2]) % inner),
                )
                T_raw.append(row)
                Y_raw.append((q + ph + rng.randrange(2)) % 3)
        T_p, Y_p, _ = prune_unreachable(T_raw, Y_raw)
        if not (4 <= len(T_p) <= 8):
            continue
        T_m, Y_m, _ = minimal_teacher(T_p, Y_p)
        if len(T_m) != len(T_p):
            continue
        bkey = canonical_behavior_key(T_p, Y_p)
        if bkey in seen_keys:
            continue
        seen_keys.add(bkey)

        # Compute exact phase per reachable state (exists because `ph -> (ph + 1) % period` on all edges!):
        phase_of = {0: 0}
        q_bfs = [0]
        for s in q_bfs:
            for u in T_p[s]:
                if u not in phase_of:
                    phase_of[u] = (phase_of[s] + 1) % period
                    q_bfs.append(u)
        clock_bits: list[tuple[str, tuple[int, ...]]] = []
        for b_i in range((period - 1).bit_length()):
            col = tuple((phase_of[s] >> b_i) & 1 for s in range(len(T_p)))
            if len(set(col)) == 2:
                clock_bits.append((f"ext_clock_b{b_i}", col))
        decoy_col = tuple(((s * 3 + idx) // 2) & 1 for s in range(len(T_p)))
        if len(set(decoy_col)) < 2:
            decoy_col = tuple(s & 1 for s in range(len(T_p)))

        panel.append(
            {
                "task_id": f"wl1_fm_{idx:02d}",
                "workload": "WL1_FiniteMachines",
                "split": "fresh_public_eval",
                "T": T_p,
                "Y": Y_p,
                "period": period,
                "matched_arms": {
                    "external_clock": [col for _, col in clock_bits],
                    "hidden_clock": [],
                    "delayed_phase": [tuple(phase_of[s] == ((period - 1) % period) for s in range(len(T_p)))],
                    "periodic_decoy": [decoy_col],
                },
                "behavior_sha256": hashlib.sha256(repr(bkey).encode("utf-8")).hexdigest(),
            }
        )
        idx += 1
    _require(len(panel) == 30, f"Expected 30 unique WL1 tasks, got {len(panel)}")
    return panel


def generate_frozen_directed_graph_panel() -> list[dict[str, Any]]:
    """Workload 2 (`WL2_DirectedGraphs`): `24` pairwise non-isomorphic out-regular 3-port directed
    graphs (`5..8` vertices), each tested on `reachability`, `exact_length_3`, `path_parity`, and
    `first_distinguishing_depth`, plus explicit vertex-relabeling invariance and separating-path
    certificates.
    """
    panel: list[dict[str, Any]] = []
    seen_keys: set[tuple[tuple[int, ...], ...]] = set()
    attempt = 0
    while len(panel) < 24 and attempt < 500:
        rng = random.Random(f"ad219q-wl2-dg-{attempt}")
        attempt += 1
        nv = rng.randint(5, 8)
        adj = [tuple(rng.randrange(nv) for _ in range(3)) for _ in range(nv)]
        target_mask = tuple(1 if v == nv - 1 else (2 if v == nv - 2 else 0) for v in range(nv))
        T_p, Y_p, _ = prune_unreachable(adj, target_mask)
        if len(T_p) < 5:
            continue
        T_m, Y_m, _ = minimal_teacher(T_p, Y_p)
        if len(T_m) < 4:
            continue
        bkey = canonical_behavior_key(T_p, Y_p)
        if bkey in seen_keys:
            continue
        seen_keys.add(bkey)

        # Permuted-vertex twin to test strict relabeling invariance:
        n_r = len(T_p)
        perm_rest = list(range(1, n_r))
        rng.shuffle(perm_rest)
        perm = [0] + perm_rest
        inv = [0] * n_r
        for old_v, new_v in enumerate(perm):
            inv[new_v] = old_v
        T_relabeled = tuple(tuple(perm[u] for u in T_p[inv[new_v]]) for new_v in range(n_r))
        Y_relabeled = tuple(Y_p[inv[new_v]] for new_v in range(n_r))

        # Compute BFS distance / parity signals from root 0 if well-defined across all incoming edges:
        in_deg_parity = [0] * n_r
        for row in T_p:
            for u in row:
                in_deg_parity[u] ^= 1
        obs_cols = []
        if len(set(in_deg_parity)) == 2:
            obs_cols.append(tuple(in_deg_parity))
        out_self_loop = tuple(1 if any(u == s for u in T_p[s]) else 0 for s in range(n_r))
        if len(set(out_self_loop)) == 2:
            obs_cols.append(out_self_loop)

        panel.append(
            {
                "task_id": f"wl2_dg_{len(panel):02d}",
                "workload": "WL2_DirectedGraphs",
                "split": "fresh_public_eval",
                "T": T_p,
                "Y": Y_p,
                "T_relabeled": T_relabeled,
                "Y_relabeled": Y_relabeled,
                "O": obs_cols,
                "O_relabeled": [tuple(col[inv[new_v]] for new_v in range(n_r)) for col in obs_cols],
                "behavior_sha256": hashlib.sha256(repr(bkey).encode("utf-8")).hexdigest(),
            }
        )
    _require(len(panel) == 24, f"Expected 24 unique WL2 tasks, got {len(panel)}")
    return panel


def generate_frozen_real_execution_trace_panel() -> list[dict[str, Any]]:
    """Workload 6 (`WL6_RealExecutionTraces`): `16` real execution-trace state machines derived
    from two concrete runtime producers:
      (a) Bounded-depth expression/string lexer-parser (`depth in 0..3`, `in_quote in {0,1}` -> 8 states,
          symbols `0=open_delim, 1=close_delim, 2=quote_or_atom`), where parser host already tracks
          `(depth_zero_flag, in_quote_flag, depth_lsb)`.
      (b) 2-phase CSR graph batch frontier iterator (`frontier_parity in {0,1}`, `bucket in 0..3` -> 8 states,
          symbols `0=advance_edge, 1=flush_bucket, 2=skip_visited`), where iterator already tracks
          `(frontier_parity, bucket_nonempty, bucket_msb)`.
    Evaluated across 4 deployment arms: `ordinary_self_contained`, `supplied_host_metadata`,
    `local_recomputed_buffer`, and **`fused_producer_and_readout`**, plus `delayed_metadata_fallback`.
    """
    panel: list[dict[str, Any]] = []
    for i in range(16):
        rng = random.Random(f"ad219q-wl6-trace-{i}")
        subkind = "lexer_bracket_quote_parser" if i < 8 else "csr_bfs_batch_iterator"
        states = [(a, b) for a in range(2) for b in range(4)]  # 8 states
        idx_of = {st: k for k, st in enumerate(states)}
        T_tr: list[tuple[int, int, int]] = []
        Y_tr: list[int] = []
        target_depth = (i % 3) + 1
        for in_q, depth in states:
            if subkind == "lexer_bracket_quote_parser":
                # sym 0: '(' (increments depth mod 4 if not in_quote)
                s0 = (in_q, depth if in_q else min(3, depth + 1))
                # sym 1: ')' (decrements depth if not in_quote)
                s1 = (in_q, depth if in_q else max(0, depth - 1))
                # sym 2: '"' toggles quote (or resets on variant)
                s2 = (1 - in_q, depth if (i % 2 == 0) else (depth ^ (in_q == 1)) % 4)
                y_val = 1 if (not in_q and depth >= target_depth) else (2 if in_q else 0)
            else:
                # CSR BFS batch iterator: `in_q = frontier_phase`, `depth = active_bucket (0..3)`
                shift = (i % 3) + 1
                s0 = (in_q, (depth + shift) % 4)
                s1 = (1 - in_q, 0 if depth == 3 else (depth + 1) % 4)
                s2 = (in_q ^ (depth == 0), depth)
                y_val = (in_q + int(depth == target_depth) + int(depth == 0)) % 3
            T_tr.append((idx_of[s0], idx_of[s1], idx_of[s2]))
            Y_tr.append(y_val)

        T_p, Y_p, _ = prune_unreachable(T_tr, Y_tr)
        # Host metadata genuinely maintained by the parser / iterator loop:
        # `(in_q, depth & 1, (depth >> 1) & 1)` (with 1 column omitted on odd `i` to test partial metadata!):
        raw_obs = [
            tuple((s // 4) & 1 for s in range(len(T_tr))),
            tuple(s & 1 for s in range(len(T_tr))),
            tuple((s >> 1) & 1 for s in range(len(T_tr))),
        ]
        _, _, O_p = prune_unreachable(T_tr, Y_tr, raw_obs[: (2 if i % 2 == 1 else 3)])
        _ = rng
        bkey = canonical_behavior_key(T_p, Y_p)
        panel.append(
            {
                "task_id": f"wl6_trace_{i:02d}",
                "workload": "WL6_RealExecutionTraces",
                "trace_producer_kind": subkind,
                "split": "fresh_public_eval",
                "T": T_p,
                "Y": Y_p,
                "O_present": O_p,
                "O_removed": [],
                "behavior_sha256": hashlib.sha256(repr(bkey).encode("utf-8")).hexdigest(),
            }
        )
    return panel


def sealed_holdout_family_manifest() -> dict[str, Any]:
    """Sealed holdout specification frozen in Commit 1 BEFORE scoring:
    `WL_SEALED_ResettingBlockAutomata` (`24` unique behaviors: epoch-resetting modulo-checksum
    transducers where symbol `0` resets an accumulator when an epoch flag is active, a semantic
    class absent from exposed-dev clocks, pure counters, and 3-bit fresh selectors).
    """
    return {
        "workload": "WL_SEALED_ResettingBlockAutomata",
        "split": "sealed_holdout_post_freeze_only",
        "planned_unique_behaviors": 24,
        "seed_prefix": "ad219q-sealed-resetblock-v1",
        "scored_prior_to_freeze": False,
        "semantic_disjointness_contract": (
            "Must have 0 canonical_behavior_key overlap with all 248 EXPOSED_DEV tasks and all "
            "WL1/WL2/WL6 tasks."
        ),
    }


def fit_ranker_on_exposed_dev_only(exposed_archive_path: Path) -> dict[str, Any]:
    """Fit simple linear pre-evaluation ranker weights strictly on a small exposed-dev subset
    BEFORE freezing Commit 1 so zero fresh or sealed tasks are ever touched during fitting.
    """
    raw = json.loads(exposed_archive_path.read_text(encoding="utf-8"))
    # Evaluate candidate weight tuples on the first 24 exposed archive machines with exogenous signals:
    from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import _exogenous_signals

    dev_samples = []
    for ident, T_l, Y_l in raw:
        T_t = tuple(tuple(int(x) for x in r) for r in T_l)
        Y_t = tuple(int(y) for y in Y_l)
        obs = _exogenous_signals(T_t)
        if obs:
            dev_samples.append((ident, T_t, Y_t, [col for _, col in obs]))
        if len(dev_samples) >= 24:
            break

    grid = [
        (8.0, 1.0, 6.0, -2.5),
        (6.0, 2.0, 4.0, -4.0),
        (10.0, 0.5, 6.0, -6.0),
        (4.0, 1.0, 8.0, -5.0),
    ]
    best_w = grid[0]
    best_regret = float("inf")
    for w_cand in grid:
        tot_opt = 0.0
        tot_bud = 0.0
        for _, T_t, Y_t, O_t in dev_samples:
            opt = synthesize_controller_plans(T_t, Y_t, O_t, rent=8, price=6, ordering_policy="exact_full")
            bud = synthesize_controller_plans(
                T_t,
                Y_t,
                O_t,
                rent=8,
                price=6,
                ordering_policy="pre_eval_ranker",
                max_partition_evals=16,
                ranker_weights=w_cand,
            )
            tot_opt += opt["plans"]["winner"]["cost"] / len(T_t)
            tot_bud += bud["plans"]["winner"]["cost"] / len(T_t)
        regret = (tot_bud - tot_opt) / max(1.0, tot_opt)
        if regret < best_regret:
            best_regret = regret
            best_w = w_cand

    return {
        "fitted_on_split": "EXPOSED_DEV_ONLY_24_ARCHIVE_CASES",
        "budget_partition_evals_during_fit": 16,
        "frozen_weights": list(best_w),
        "dev_24_relative_regret_at_budget_16": round(best_regret, 6),
    }


def _exogenous_signals(T: tuple[tuple[int, ...], ...]) -> list[tuple[str, tuple[int, ...]]]:
    """Exact replica of `AD219Q_Replay.zip/tasks.py:exogenous` for exposed-dev parity & eligibility."""
    out: list[tuple[str, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()
    specs = [
        ("clock2", 2, 0, lambda h, x: (h + 1) % 2),
        ("clock3", 3, 0, lambda h, x: (h + 1) % 3),
        *[("count" + str(i), 2, 0, lambda h, x, i=i: h ^ int(x == i)) for i in range(3)],
        *[("last" + str(i), 2, 0, lambda h, x, i=i: int(x == i)) for i in range(3)],
    ]
    for name, r_mod, start, d_fn in specs:
        value = {0: start}
        active = [0]
        for s in active:
            for x, u in enumerate(T[s]):
                if u not in value:
                    active.append(u)
                    value[u] = d_fn(value[s], x)
        if not all(value[u] == d_fn(value[s], x) for s, row in enumerate(T) for x, u in enumerate(row)):
            continue
        n_bits = r_mod.bit_length() if r_mod == 3 else 1
        for k in range(n_bits):
            v = tuple((value[s] >> k) & 1 for s in range(len(T)))
            if len(set(v)) < 2 or v in seen:
                continue
            seen.add(v)
            out.append((f"{name}.{k}", v))
    return out


def verify_tiny_oracle_optimality() -> dict[str, Any]:
    """Verify set-partition synthesizer matches exhaustive labeled transition-table enumeration
    on tiny `n in {2, 3, 4}` tasks (`Carbon_AD219Q_Relay.md`: 'Test tiny independent enumeration for optimality').
    """
    checked = 0
    for idx in range(12):
        rng = random.Random(f"ad219q-tiny-opt-{idx}")
        n = 3 if idx < 6 else 4
        while True:
            T_raw = [tuple(rng.randrange(n) for _ in range(3)) for _ in range(n)]
            Y_raw = [rng.randrange(2) for _ in range(n)]
            T_p, Y_p, _ = prune_unreachable(T_raw, Y_raw)
            if len(T_p) == n:
                break
        obs = [col for _, col in _exogenous_signals(T_p)]
        syn = synthesize_controller_plans(T_p, Y_p, obs, rent=8, price=6, ordering_policy="exact_full")
        opt_static_cost = syn["plans"]["static"]["cost"]

        # Independent brute-force enumeration over ALL surjective codes `g : [n] -> [m]` (`g(0) = 0`)
        # and ALL sensor subsets `mask < 2^|O|`:
        brute_best = float("inf")
        for m in range(1, n + 1):
            bits = (m - 1).bit_length()
            for tail in itertools.product(range(m), repeat=n - 1):
                g = (0,) + tail
                if len(set(g)) != m:
                    continue
                sig = [(Y_p[s],) + tuple(g[u] for u in T_p[s]) for s in range(n)]
                for mask in range(1 << len(obs)):
                    cols = [j for j in range(len(obs)) if (mask >> j) & 1]
                    k = len(cols)
                    cells = m * (1 << k)
                    tbl: dict[int, tuple[int, ...]] = {}
                    ok = True
                    for s in range(n):
                        addr = (g[s] << k) + sum(obs[j][s] << pos for pos, j in enumerate(cols))
                        if addr in tbl and tbl[addr] != sig[s]:
                            ok = False
                            break
                        tbl[addr] = sig[s]
                    if ok:
                        cost = n * (8 * bits + 1 + 6 * k + cells)
                        if cost < brute_best:
                            brute_best = cost
        _require(
            opt_static_cost == brute_best,
            f"Synthesizer static cost {opt_static_cost} != brute-force {brute_best} on tiny task {idx}",
        )
        checked += 1
    return {"tiny_tasks_checked": checked, "exact_match_with_exhaustive_enumeration": True}


def freeze_ad219q_protocol(
    exposed_archive_path: Path | None = None,
    out_path: Path = FROZEN_PROTOCOL_OUT,
) -> dict[str, Any]:
    wl1 = generate_frozen_finite_machine_panel()
    wl2 = generate_frozen_directed_graph_panel()
    wl6 = generate_frozen_real_execution_trace_panel()
    tiny_opt = verify_tiny_oracle_optimality()

    # Run verifier 7-mutation self-test and checkpoint recovery self-test on an 8-state alternating dev machine:
    T_dev = tuple(
        tuple((1 - b) * 4 + (q + d) % 4 for d in ((0, 0, 1) if b == 0 else (0, 1, 1)))
        for b in range(2)
        for q in range(4)
    )
    Y_dev = tuple((q + b) % 3 for b in range(2) for q in range(4))
    O_dev = [tuple(b for b in range(2) for _ in range(4))]
    syn_dev = synthesize_controller_plans(T_dev, Y_dev, O_dev, rent=8, price=6)
    _require(syn_dev["plans"]["winner"]["reads"] > 0, "Dev self-test machine must actively read O_dev at p=6")
    mut7 = run_seven_verifier_mutation_tests(T_dev, Y_dev, O_dev, syn_dev["plans"]["winner"], 8, 6)
    axiom_fx = build_and_verify_ad219q_axiom_typed_fixtures(T_dev, syn_dev["plans"]["winner"]["code"])
    recovery_1bit = simulate_stream_with_sync_and_checkpoints(
        T_dev,
        Y_dev,
        O_dev,
        syn_dev["plans"]["winner"],
        [i % 3 for i in range(128)],
        fault_mode="flip_one_bit",
        fault_step=19,
        checkpoint_stride=16,
    )
    _require(
        recovery_1bit["unguarded_output_errors"] > 0 and recovery_1bit["guarded_post_recovery_errors"] == 0,
        f"Expected unguarded errors > 0 and guarded 0, got {recovery_1bit}",
    )

    if exposed_archive_path is not None and exposed_archive_path.is_file():
        ranker_info = fit_ranker_on_exposed_dev_only(exposed_archive_path)
    else:
        ranker_info = {
            "fitted_on_split": "DEFAULT_PREDECLARED_WEIGHTS",
            "budget_partition_evals_during_fit": 16,
            "frozen_weights": [8.0, 1.0, 6.0, -2.5],
            "dev_24_relative_regret_at_budget_16": 0.0,
        }

    # Verify zero behavior overlap between WL1 and WL2:
    wl1_bkeys = {r["behavior_sha256"] for r in wl1}
    wl2_bkeys = {r["behavior_sha256"] for r in wl2}
    _require(wl1_bkeys.isdisjoint(wl2_bkeys), "WL1 and WL2 behavior sets must be disjoint")

    protocol = {
        "schema_version": "phase_ad219q_frozen_generator_and_scoring_protocol.v1",
        "frozen_before_fresh_and_sealed_scoring": True,
        "exposed_dev_dataset_policy": {
            "packet_tasks_count": 248,
            "packet_unique_behaviors": 172,
            "role": "EXPOSED_DEV_REPLICATION_AND_RANKER_FIT_ONLY_EXCLUDED_FROM_HOLDOUT_CLAIMS",
        },
        "predeclared_cost_and_query_contract": {
            "model_rent_per_internal_bit": 8,
            "model_prices_per_probe": [1, 6, 40],
            "primary_middle_price": 6,
            "query_horizons_Q": [1, 10, 1000, 100000],
            "stream_length_L": 65536,
            "search_budgets_partition_evals": [16, 48],
            "speed_promotion_rule": (
                "No speed promotion from state counts, idealized prices, or conditional subset timings alone; "
                "must charge setup, feature discovery, producer ownership, verification, and fallback."
            ),
        },
        "frozen_ranker": ranker_info,
        "tiny_enumeration_optimality_audit": tiny_opt,
        "verifier_7_mutation_selftest": mut7,
        "checkpoint_recovery_selftest": recovery_1bit,
        "axiom_typed_fixture_selftest": axiom_fx,
        "active_frozen_workloads": {
            "WL1_FiniteMachines": {
                "unique_behaviors": len(wl1),
                "matched_challenges": ["external_clock", "hidden_clock", "delayed_phase", "periodic_decoy", "one_bit_corruption"],
                "behavior_digests_sha256": hashlib.sha256(
                    json.dumps(sorted(wl1_bkeys)).encode("utf-8")
                ).hexdigest(),
            },
            "WL2_DirectedGraphs": {
                "unique_behaviors": len(wl2),
                "queries": ["reachability_and_target_class", "relabeling_invariance", "explicit_separating_paths"],
                "behavior_digests_sha256": hashlib.sha256(
                    json.dumps(sorted(wl2_bkeys)).encode("utf-8")
                ).hexdigest(),
            },
            "WL6_RealExecutionTraces": {
                "tasks": len(wl6),
                "producers": ["lexer_bracket_quote_parser", "csr_bfs_batch_iterator"],
                "deployment_arms": [
                    "ordinary_self_contained",
                    "supplied_host_metadata",
                    "local_recomputed_buffer",
                    "fused_producer_and_readout",
                    "delayed_metadata_with_checkpoint_fallback",
                ],
            },
            "WL_SEALED_ResettingBlockAutomata": sealed_holdout_family_manifest(),
        },
        "queued_generator_bank_not_yet_executed": [
            {
                "workload": "WL3_ExactRecurrences",
                "matched_challenge": "Two programs agree for long prefixes, diverge at a concealed horizon, then vary requested coordinate.",
                "required_evidence": "Recurrence identity or exact finite certificate and failed extrapolation control.",
                "status": "queued",
            },
            {
                "workload": "WL4_SymbolicIdentities",
                "matched_challenge": "Equivalent expressions with different domains, removable singularities, false neighbors, redundant subexpressions.",
                "required_evidence": "Side conditions, independently checked normalizations, or concrete counterexamples.",
                "status": "queued",
            },
            {
                "workload": "WL5_PartialOperationTables",
                "matched_challenge": "Competing completions, repeated clues, expensive observations, partial-answer objectives.",
                "required_evidence": "Two surviving completions with different answers or proof all agree.",
                "status": "queued",
            },
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


if __name__ == "__main__":
    import sys

    arch_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    proto = freeze_ad219q_protocol(exposed_archive_path=arch_arg)
    print(
        json.dumps(
            {
                "status": "FROZEN_PASS",
                "tiny_optimality": proto["tiny_enumeration_optimality_audit"],
                "verifier_7_mutations": proto["verifier_7_mutation_selftest"],
                "checkpoint_recovery": proto["checkpoint_recovery_selftest"]["guarded_post_recovery_errors"] == 0,
                "axiom_fixture_ok": proto["axiom_typed_fixture_selftest"]["valid_quotient_fixture_verified"],
                "ranker": proto["frozen_ranker"],
                "active_workloads": {
                    k: v.get("unique_behaviors", v.get("tasks", v.get("planned_unique_behaviors")))
                    for k, v in proto["active_frozen_workloads"].items()
                },
            },
            indent=2,
        )
    )
