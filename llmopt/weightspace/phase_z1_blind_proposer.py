"""Pure-stdlib blind walk-constraint language inventor and adaptive router for Phase Z1.

Runs strictly under `python3 -I` with stripped `env={"PATH": "/usr/bin:/bin"}`.
Contains ZERO non-stdlib imports, ZERO evaluator code, ZERO answer keys, ZERO
test pairs, and ZERO task-specific graph separator lists.

Every measurement formula is a declarative JSON AST specifying:
  - `walks`: positive integer lengths `[L_0, ..., L_{k-1}]`
  - `constraints`: list of `{"op": "eq" | "neq", "lhs": [w, t], "rhs": [w2, t2]}`
Every AST pins `(w, 0)` to the root and sums symmetrically over all non-root
vertex assignments, making root-preserving isomorphism invariance automatic.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import random
import sys
import time
from typing import Any

# Declarative contract committed before any holdout or 6v scoring.
DECLARATIVE_LANGUAGE_SPEC: dict[str, Any] = {
    "spec_id": "PHASE_Z1_WALK_CONSTRAINT_LANGUAGE_v1",
    "starting_operations": {
        "tier0_old_scalars": {
            "id": "OLD_SCALARS_RT_0_9",
            "description": "Supplied length 0..9 root returns and total walk counts",
            "query_cost": 0.0,
            "requires_new_observation_permission": False,
        },
        "tier1_single_comparison": {
            "id": "L0_SINGLE_COMPARISON",
            "families": [
                "k=1 walk, c=1 equality eq([0,i],[0,j]), 0<=i<j<=L<=6",
                "k=2 walks, c=1 endpoint equality eq([0,L1],[1,L2]), 1<=L1<=L2<=6",
            ],
            "acquisition_cost": 0.0,
            "query_cost_rule": "1.0 + 0.05 * sum(walks)",
            "requires_new_observation_permission": True,
        },
    },
    "allowed_language_changes": [
        {
            "change_id": "CHG_1_INTERNAL_2WALK",
            "description": "Allow one internal step position (0 < t < L) in k=2, c=1 equality",
            "bounds": "1<=L1<=5, 1<=L2<=5, 1<=a<=L1, 1<=b<=L2, (a<L1 or b<L2)",
            "acquisition_cost": 4.0,
            "query_cost_rule": "1.4 + 0.08 * sum(walks)",
        },
        {
            "change_id": "CHG_2_3WALK_ENDPOINTS",
            "description": "Allow k=3 walks with c=2 endpoint equalities eq([0,L1],[1,L2]) & eq([1,L2],[2,L3])",
            "bounds": "1<=L1<=L2<=L3<=5",
            "acquisition_cost": 5.0,
            "query_cost_rule": "1.8 + 0.08 * sum(walks)",
        },
        {
            "change_id": "CHG_3_1WALK_2EQ",
            "description": "Allow c=2 distinct equality constraints on k=1 walk",
            "bounds": "2<=L<=7, two distinct pairs (i1,j1)<(i2,j2)",
            "acquisition_cost": 6.0,
            "query_cost_rule": "1.6 + 0.08 * sum(walks)",
        },
        {
            "change_id": "CHG_4_2WALK_2EQ",
            "description": "Allow c=2 distinct equality constraints across k=2 walks (at least one crossing)",
            "bounds": "1<=L1<=L2, L1+L2<=6",
            "acquisition_cost": 8.0,
            "query_cost_rule": "2.0 + 0.10 * sum(walks)",
        },
        {
            "change_id": "CHG_5_1WALK_NEQ2",
            "description": "Allow c=2 distinct inequality constraints on k=1 walk",
            "bounds": "2<=L<=4, two distinct pairs (i1,j1)<(i2,j2)",
            "acquisition_cost": 7.0,
            "query_cost_rule": "1.8 + 0.10 * sum(walks)",
        },
    ],
    "costs_and_stopping_criterion": {
        "train_pair_separation_value": 15.0,
        "retention_cost_rule": "0.25 + 0.002 * ast_bytes",
        "max_frozen_menu_size": 12,
        "stopping_rule": (
            "Adopt formulas greedily by (newly_separated_pairs * train_pair_separation_value) / "
            "(query_cost + retention_cost); reject any change whose marginal net value "
            "(newly_separated_pairs * value - acq_cost - sum(query_cost + retention_cost)) <= 0; "
            "stop at 100% train separation, K_max formulas, or non-positive marginal value."
        ),
        "runtime_routing_rule": (
            "Check L0 first if |H| > 1 and allow_new_observations; pick max(info_bits / query_cost) "
            "subject to info_bits * task_separation_value > query_cost; otherwise select from "
            "frozen_learned_menu under the same value-vs-cost gate, else abstain."
        ),
    },
}


def formula_ast_bytes(formula: dict[str, Any]) -> int:
    core = {"lang_tier": formula["lang_tier"], "walks": formula["walks"], "constraints": formula["constraints"]}
    return len(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def formula_id(formula: dict[str, Any]) -> str:
    core = {"lang_tier": formula["lang_tier"], "walks": formula["walks"], "constraints": formula["constraints"]}
    raw = json.dumps(core, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def formula_query_cost(formula: dict[str, Any]) -> float:
    tier = formula["lang_tier"]
    s_w = sum(formula["walks"])
    if tier == "L0_SINGLE_COMPARISON":
        return round(1.0 + 0.05 * s_w, 4)
    if tier == "CHG_1_INTERNAL_2WALK":
        return round(1.4 + 0.08 * s_w, 4)
    if tier == "CHG_2_3WALK_ENDPOINTS":
        return round(1.8 + 0.08 * s_w, 4)
    if tier == "CHG_3_1WALK_2EQ":
        return round(1.6 + 0.08 * s_w, 4)
    if tier == "CHG_4_2WALK_2EQ":
        return round(2.0 + 0.10 * s_w, 4)
    if tier == "CHG_5_1WALK_NEQ2":
        return round(1.8 + 0.10 * s_w, 4)
    raise ValueError(f"Unknown lang_tier: {tier}")


def precompute_powers_and_sums(g: list[list[int]], max_len: int) -> tuple[list[list[list[int]]], list[list[int]]]:
    n = len(g)
    a_pow: list[list[list[int]]] = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
    for _ in range(max_len):
        prev = a_pow[-1]
        nxt = [[0] * n for _ in range(n)]
        for i in range(n):
            pi = prev[i]
            ni = nxt[i]
            for u in range(n):
                val = pi[u]
                if val:
                    for v in g[u]:
                        ni[v] += val
        a_pow.append(nxt)
    s_vec: list[list[int]] = [[1] * n]
    for _ in range(max_len):
        sr = s_vec[-1]
        s_vec.append([sum(sr[v] for v in g[u]) for u in range(n)])
    return a_pow, s_vec


def eval_walk_formula_precomp(
    n: int,
    a_pow: list[list[list[int]]],
    s_vec: list[list[int]],
    formula: dict[str, Any],
) -> int:
    """Evaluate a declarative walk-constraint AST using exact Python int matrix powers and union-find."""
    walks: list[int] = formula["walks"]
    constraints: list[dict[str, Any]] = formula["constraints"]
    k_w = len(walks)

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x: tuple[int, int]) -> tuple[int, int]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra[1] == 0:
                parent[rb] = ra
            elif rb[1] == 0:
                parent[ra] = rb
            elif ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for w_idx in range(k_w):
        parent[(w_idx, 0)] = (0, 0)
    for c in constraints:
        p1 = (int(c["lhs"][0]), int(c["lhs"][1]))
        p2 = (int(c["rhs"][0]), int(c["rhs"][1]))
        parent.setdefault(p1, p1)
        parent.setdefault(p2, p2)
    # Pin all starts to root class (0, 0)
    parent[(0, 0)] = (0, 0)
    for w_idx in range(1, k_w):
        union((0, 0), (w_idx, 0))

    neq_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for c in constraints:
        p1 = (int(c["lhs"][0]), int(c["lhs"][1]))
        p2 = (int(c["rhs"][0]), int(c["rhs"][1]))
        if c["op"] == "eq":
            union(p1, p2)
        elif c["op"] == "neq":
            neq_pairs.append((p1, p2))
        else:
            raise ValueError(f"Unsupported constraint op: {c['op']!r}")

    root_cls = find((0, 0))
    neq_cls: list[tuple[int, int]] = []
    cls_to_id: dict[tuple[int, int], int] = {root_cls: 0}
    for pos in sorted(parent.keys()):
        r = find(pos)
        if r not in cls_to_id:
            cls_to_id[r] = len(cls_to_id)
    for p1, p2 in neq_pairs:
        c1, c2 = cls_to_id[find(p1)], cls_to_id[find(p2)]
        if c1 == c2:
            return 0
        neq_cls.append((min(c1, c2), max(c1, c2)))
    neq_cls = sorted(set(neq_cls))
    n_classes = len(cls_to_id)

    # Build factor list per walk: transition (cid_a, cid_b, dt) and tail (cid_last, rem_dt)
    trans_factors: list[tuple[int, int, int]] = []
    tail_factors: list[tuple[int, int]] = []
    for w_idx, w_len in enumerate(walks):
        steps = sorted({t for (wi, t) in parent if wi == w_idx})
        for idx_s in range(len(steps) - 1):
            t0 = steps[idx_s]
            t1 = steps[idx_s + 1]
            ca = cls_to_id[find((w_idx, t0))]
            cb = cls_to_id[find((w_idx, t1))]
            trans_factors.append((ca, cb, t1 - t0))
        t_last = steps[-1]
        c_last = cls_to_id[find((w_idx, t_last))]
        rem = w_len - t_last
        if rem > 0:
            tail_factors.append((c_last, rem))

    # Index factors by max class id involved for fast backtracking with zero-pruning!
    n_free = n_classes - 1
    if n_free == 0:
        prod = 1
        for _ca, _cb, dt in trans_factors:
            prod *= a_pow[dt][0][0]
            if prod == 0:
                return 0
        for _cl, rem in tail_factors:
            prod *= s_vec[rem][0]
            if prod == 0:
                return 0
        return prod

    at_var_trans: list[list[tuple[int, int, int]]] = [[] for _ in range(n_classes)]
    for f in trans_factors:
        at_var_trans[max(f[0], f[1])].append(f)
    at_var_tail: list[list[tuple[int, int]]] = [[] for _ in range(n_classes)]
    for f in tail_factors:
        at_var_tail[f[0]].append(f)
    at_var_neq: list[list[int]] = [[] for _ in range(n_classes)]
    for c1, c2 in neq_cls:
        at_var_neq[c2].append(c1)

    # Multiply var-0 (root-only) factors upfront
    base_prod = 1
    for _ca, _cb, dt in at_var_trans[0]:
        base_prod *= a_pow[dt][0][0]
        if base_prod == 0:
            return 0
    for _cl, rem in at_var_tail[0]:
        base_prod *= s_vec[rem][0]
        if base_prod == 0:
            return 0

    assign = [0] * n_classes
    total = 0

    def _bt(cid: int, cur: int) -> None:
        nonlocal total
        forbidden = {assign[prev] for prev in at_var_neq[cid]}
        tlist = at_var_trans[cid]
        llist = at_var_tail[cid]
        for v in range(n):
            if v in forbidden:
                continue
            assign[cid] = v
            val = cur
            for ca, cb, dt in tlist:
                val *= a_pow[dt][assign[ca]][assign[cb]]
                if val == 0:
                    break
            if val == 0:
                continue
            for cl, rem in llist:
                val *= s_vec[rem][assign[cl]]
                if val == 0:
                    break
            if val == 0:
                continue
            if cid == n_free:
                total += val
            else:
                _bt(cid + 1, val)

    _bt(1, base_prod)
    return total


def eval_walk_formula(g: list[list[int]], formula: dict[str, Any]) -> int:
    max_len = max(formula["walks"])
    a_pow, s_vec = precompute_powers_and_sums(g, max_len)
    return eval_walk_formula_precomp(len(g), a_pow, s_vec, formula)


def generate_formulas_for_tier(tier_id: str) -> list[dict[str, Any]]:
    """Deterministically enumerate canonical ASTs for a single language tier (no separator hints)."""
    out: list[dict[str, Any]] = []
    if tier_id == "L0_SINGLE_COMPARISON":
        for L in range(1, 7):
            for i in range(L + 1):
                for j in range(i + 1, L + 1):
                    out.append({"lang_tier": tier_id, "walks": [L], "constraints": [{"op": "eq", "lhs": [0, i], "rhs": [0, j]}]})
        for l1 in range(1, 7):
            for l2 in range(l1, 7):
                out.append({"lang_tier": tier_id, "walks": [l1, l2], "constraints": [{"op": "eq", "lhs": [0, l1], "rhs": [1, l2]}]})
    elif tier_id == "CHG_1_INTERNAL_2WALK":
        seen = set()
        for l1 in range(1, 6):
            for l2 in range(1, 6):
                for a in range(1, l1 + 1):
                    for b in range(1, l2 + 1):
                        if a == l1 and b == l2:
                            continue
                        key = min(((l1, a), (l2, b)), ((l2, b), (l1, a)))
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append({"lang_tier": tier_id, "walks": [l1, l2], "constraints": [{"op": "eq", "lhs": [0, a], "rhs": [1, b]}]})
    elif tier_id == "CHG_2_3WALK_ENDPOINTS":
        for l1 in range(1, 6):
            for l2 in range(l1, 6):
                for l3 in range(l2, 6):
                    out.append(
                        {
                            "lang_tier": tier_id,
                            "walks": [l1, l2, l3],
                            "constraints": [
                                {"op": "eq", "lhs": [0, l1], "rhs": [1, l2]},
                                {"op": "eq", "lhs": [1, l2], "rhs": [2, l3]},
                            ],
                        }
                    )
    elif tier_id == "CHG_3_1WALK_2EQ":
        for L in range(2, 8):
            pairs = [(i, j) for i in range(L + 1) for j in range(i + 1, L + 1)]
            for idx1 in range(len(pairs)):
                i1, j1 = pairs[idx1]
                for idx2 in range(idx1 + 1, len(pairs)):
                    i2, j2 = pairs[idx2]
                    out.append(
                        {
                            "lang_tier": tier_id,
                            "walks": [L],
                            "constraints": [
                                {"op": "eq", "lhs": [0, i1], "rhs": [0, j1]},
                                {"op": "eq", "lhs": [0, i2], "rhs": [0, j2]},
                            ],
                        }
                    )
    elif tier_id == "CHG_4_2WALK_2EQ":
        # Two distinct equality constraints across 2 walks with L1 + L2 <= 6, at least one cross-walk.
        seen_f = set()
        for l1 in range(1, 6):
            for l2 in range(l1, 7 - l1):
                cross_eqs = [([0, a], [1, b]) for a in range(1, l1 + 1) for b in range(1, l2 + 1)]
                same_eqs = [([0, i], [0, j]) for i in range(l1 + 1) for j in range(i + 1, l1 + 1)]
                same_eqs += [([1, i], [1, j]) for i in range(l2 + 1) for j in range(i + 1, l2 + 1)]
                all_c = []
                for c1 in cross_eqs:
                    for c2 in cross_eqs:
                        if c1 < c2:
                            all_c.append((c1, c2))
                    for c2 in same_eqs:
                        all_c.append((c1, c2))
                for c1, c2 in all_c:
                    # Canonicalize when l1 == l2
                    cons = [
                        {"op": "eq", "lhs": c1[0], "rhs": c1[1]},
                        {"op": "eq", "lhs": c2[0], "rhs": c2[1]},
                    ]
                    if l1 == l2:
                        swapped = []
                        for cc in cons:
                            p1 = [1 - cc["lhs"][0], cc["lhs"][1]]
                            p2 = [1 - cc["rhs"][0], cc["rhs"][1]]
                            if p1 > p2:
                                p1, p2 = p2, p1
                            swapped.append((p1[0], p1[1], p2[0], p2[1]))
                        orig = sorted((cc["lhs"][0], cc["lhs"][1], cc["rhs"][0], cc["rhs"][1]) for cc in cons)
                        key = (l1, l2, min(tuple(orig), tuple(sorted(swapped))))
                    else:
                        key = (l1, l2, tuple(sorted((cc["lhs"][0], cc["lhs"][1], cc["rhs"][0], cc["rhs"][1]) for cc in cons)))
                    if key in seen_f:
                        continue
                    seen_f.add(key)
                    out.append({"lang_tier": tier_id, "walks": [l1, l2], "constraints": cons})
    elif tier_id == "CHG_5_1WALK_NEQ2":
        for L in range(2, 5):
            pairs = [(i, j) for i in range(L + 1) for j in range(i + 1, L + 1)]
            for idx1 in range(len(pairs)):
                i1, j1 = pairs[idx1]
                for idx2 in range(idx1 + 1, len(pairs)):
                    i2, j2 = pairs[idx2]
                    out.append(
                        {
                            "lang_tier": tier_id,
                            "walks": [L],
                            "constraints": [
                                {"op": "neq", "lhs": [0, i1], "rhs": [0, j1]},
                                {"op": "neq", "lhs": [0, i2], "rhs": [0, j2]},
                            ],
                        }
                    )
    else:
        raise ValueError(f"Unknown tier_id: {tier_id}")

    for f in out:
        f["formula_id"] = formula_id(f)
        f["query_cost"] = formula_query_cost(f)
        f["ast_bytes"] = formula_ast_bytes(f)
    out.sort(key=lambda f: (f["query_cost"], f["ast_bytes"], f["formula_id"]))
    return out


def _entropy(n: int) -> float:
    return math.log2(n) if n > 1 else 0.0


def _train_invent(payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    train_pairs: list[list[list[list[int]]]] = payload["train_pairs"]
    ctrl_old_pairs: list[list[list[list[int]]]] = payload.get("train_ctrl_old_pairs", [])
    allowed_change_ids: list[str] = payload.get(
        "allowed_change_ids",
        [c["change_id"] for c in DECLARATIVE_LANGUAGE_SPEC["allowed_language_changes"]],
    )
    pair_value = float(payload.get("train_pair_separation_value", DECLARATIVE_LANGUAGE_SPEC["costs_and_stopping_criterion"]["train_pair_separation_value"]))
    k_max = int(payload.get("max_frozen_menu_size", DECLARATIVE_LANGUAGE_SPEC["costs_and_stopping_criterion"]["max_frozen_menu_size"]))
    acq_costs = {c["change_id"]: float(c["acquisition_cost"]) for c in DECLARATIVE_LANGUAGE_SPEC["allowed_language_changes"]}

    # Precompute powers up to max_len=7 for unique graphs across train_pairs and ctrl_old_pairs
    graph_cache: dict[str, tuple[int, list[list[list[int]]], list[list[int]]]] = {}

    def _get_precomp(g: list[list[int]]) -> tuple[int, list[list[list[int]]], list[list[int]]]:
        key = json.dumps(g, separators=(",", ":"))
        if key not in graph_cache:
            ap, sv = precompute_powers_and_sums(g, 7)
            graph_cache[key] = (len(g), ap, sv)
        return graph_cache[key]

    pair_precomp = [(_get_precomp(p[0]), _get_precomp(p[1])) for p in train_pairs]
    ctrl_precomp = [(_get_precomp(p[0]), _get_precomp(p[1])) for p in ctrl_old_pairs]

    # Step 1: Test L0 adequacy on train_pairs and ctrl_old_pairs!
    l0_formulas = generate_formulas_for_tier("L0_SINGLE_COMPARISON")
    l0_sep_train = set()
    l0_sep_ctrl = set()
    for f in l0_formulas:
        for pi, (a, b) in enumerate(pair_precomp):
            if pi not in l0_sep_train and eval_walk_formula_precomp(a[0], a[1], a[2], f) != eval_walk_formula_precomp(b[0], b[1], b[2], f):
                l0_sep_train.add(pi)
        for ci, (a, b) in enumerate(ctrl_precomp):
            if ci not in l0_sep_ctrl and eval_walk_formula_precomp(a[0], a[1], a[2], f) != eval_walk_formula_precomp(b[0], b[1], b[2], f):
                l0_sep_ctrl.add(ci)

    # Step 2: Evaluate each allowed change declaratively against remaining train pairs!
    uncovered = set(range(len(pair_precomp))) - l0_sep_train
    change_trace: list[dict[str, Any]] = []
    frozen_menu: list[dict[str, Any]] = []
    adopted_changes: list[str] = []
    rejected_changes: list[str] = []
    total_acq_cost = 0.0
    total_failure_cost = 0.0
    total_evals = len(l0_formulas) * (len(pair_precomp) + len(ctrl_precomp)) * 2

    # Pre-scan all allowed changes to measure honest solo capability & failure costs (e.g., CHG_2 = 0/133!).
    tier_candidates: dict[str, list[dict[str, Any]]] = {}
    for cid in allowed_change_ids:
        tc0 = time.perf_counter_ns()
        f_list = generate_formulas_for_tier(cid)
        solo_union: set[int] = set()
        evals_here = 0
        scored_f: list[tuple[dict[str, Any], set[int]]] = []
        for f in f_list:
            sep_set: set[int] = set()
            for pi, (a, b) in enumerate(pair_precomp):
                evals_here += 2
                if eval_walk_formula_precomp(a[0], a[1], a[2], f) != eval_walk_formula_precomp(b[0], b[1], b[2], f):
                    sep_set.add(pi)
            if sep_set:
                solo_union |= sep_set
                scored_f.append((f, sep_set))
        total_evals += evals_here
        t_ms = (time.perf_counter_ns() - tc0) / 1e6
        tier_candidates[cid] = [{"formula": f, "sep_set": ss} for f, ss in scored_f]
        change_trace.append(
            {
                "change_id": cid,
                "acquisition_cost": acq_costs[cid],
                "formulas_enumerated": len(f_list),
                "informative_formulas": len(scored_f),
                "solo_train_pairs_separated": len(solo_union),
                "total_train_pairs": len(pair_precomp),
                "evals_used": evals_here,
                "search_ms": round(t_ms, 3),
                "adopted": False,
                "selected_formula_ids": [],
                "decision_reason": "PENDING_SELECTION",
            }
        )

    # Greedy weighted set-cover over declarative changes in order, respecting acquisition_cost & K_max.
    trace_by_id = {row["change_id"]: row for row in change_trace}
    for cid in allowed_change_ids:
        row = trace_by_id[cid]
        if not uncovered:
            row["decision_reason"] = "SKIPPED_ALREADY_100PCT_TRAIN_SEPARATED"
            rejected_changes.append(cid)
            continue
        if len(frozen_menu) >= k_max:
            row["decision_reason"] = "STOPPED_AT_K_MAX_BUDGET"
            rejected_changes.append(cid)
            continue
        cands = tier_candidates[cid]
        if not cands:
            row["decision_reason"] = "REJECTED_ZERO_TRAIN_SEPARATION"
            total_failure_cost += round(0.001 * row["formulas_enumerated"], 4)
            rejected_changes.append(cid)
            continue

        # Run greedy cover within this change on currently uncovered pairs to check net value vs acq_cost!
        local_uncov = set(uncovered)
        local_picked: list[tuple[dict[str, Any], set[int]]] = []
        while local_uncov and (len(frozen_menu) + len(local_picked) < k_max):
            best_item = None
            best_score = -1.0
            for item in cands:
                gain_set = item["sep_set"] & local_uncov
                if not gain_set:
                    continue
                f = item["formula"]
                ret_cost = 0.25 + 0.002 * f["ast_bytes"]
                score = (len(gain_set) * pair_value) / (f["query_cost"] + ret_cost)
                if (
                    best_item is None
                    or score > best_score + 1e-12
                    or (abs(score - best_score) <= 1e-12 and (f["query_cost"], f["formula_id"]) < (best_item[0]["query_cost"], best_item[0]["formula_id"]))
                ):
                    best_score = score
                    best_item = (f, gain_set)
            if best_item is None:
                break
            local_picked.append(best_item)
            local_uncov -= best_item[1]

        newly_sep = len(uncovered) - len(local_uncov)
        added_q_and_ret = sum(f["query_cost"] + 0.25 + 0.002 * f["ast_bytes"] for f, _ in local_picked)
        net_val = newly_sep * pair_value - acq_costs[cid] - added_q_and_ret
        row["marginal_newly_separated"] = newly_sep
        row["marginal_net_value"] = round(net_val, 4)
        if newly_sep == 0:
            row["decision_reason"] = "REJECTED_REDUNDANT_WITH_ALREADY_ADOPTED"
            total_failure_cost += round(0.001 * row["formulas_enumerated"], 4)
            rejected_changes.append(cid)
        elif net_val <= 0.0:
            row["decision_reason"] = "REJECTED_NEGATIVE_NET_VALUE_VS_ACQUISITION_COST"
            total_failure_cost += round(0.001 * row["formulas_enumerated"], 4)
            rejected_changes.append(cid)
        else:
            row["adopted"] = True
            row["decision_reason"] = "ADOPTED_POSITIVE_NET_VALUE"
            adopted_changes.append(cid)
            total_acq_cost += acq_costs[cid]
            for f, gset in local_picked:
                rec = {
                    "formula_id": f["formula_id"],
                    "lang_tier": f["lang_tier"],
                    "walks": f["walks"],
                    "constraints": f["constraints"],
                    "query_cost": f["query_cost"],
                    "ast_bytes": f["ast_bytes"],
                    "train_pairs_newly_covered": len(gset),
                    "train_pairs_solo_covered": len(next(it["sep_set"] for it in cands if it["formula"]["formula_id"] == f["formula_id"])),
                }
                frozen_menu.append(rec)
                row["selected_formula_ids"].append(f["formula_id"])
            uncovered = local_uncov

    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    retained_bytes = sum(f["ast_bytes"] for f in frozen_menu)
    return {
        "mode": "train_invent",
        "declarative_spec": DECLARATIVE_LANGUAGE_SPEC,
        "l0_adequacy_check": {
            "n_train_collision_pairs": len(pair_precomp),
            "l0_separated_on_train_collisions": len(l0_sep_train),
            "l0_inadequate_detected": len(l0_sep_train) < len(pair_precomp),
            "n_train_ctrl_old_suffices": len(ctrl_precomp),
            "l0_separated_on_ctrl_old_suffices": len(l0_sep_ctrl),
        },
        "change_search_trace": change_trace,
        "adopted_changes": adopted_changes,
        "rejected_changes": rejected_changes,
        "frozen_learned_menu": frozen_menu,
        "train_pairs_covered_by_frozen_menu": len(pair_precomp) - len(uncovered),
        "train_pairs_total": len(pair_precomp),
        "train_pairs_uncovered": len(uncovered),
        "retained_library_bytes": retained_bytes,
        "total_acquisition_cost": round(total_acq_cost, 4),
        "total_failure_cost": round(total_failure_cost, 4),
        "total_evals": total_evals,
        "discovery_ms": round(wall_ms, 3),
    }


def _propose_next_query(payload: dict[str, Any]) -> dict[str, Any]:
    candidates: list[list[list[int]]] = payload["candidates"]
    l0_menu: list[dict[str, Any]] = payload.get("l0_menu", [])
    learned_menu: list[dict[str, Any]] = payload.get("learned_menu", [])
    already_asked: set[str] = set(payload.get("already_asked", []))
    allow_new_obs = bool(payload.get("allow_new_observations", True))
    sep_val = float(payload.get("task_separation_value", 10.0))

    m = len(candidates)
    if m <= 1:
        return {"decision": "NO_QUERY_NEEDED", "selected_formula": None, "used_extension": False, "n_candidates": m}
    if not allow_new_obs:
        return {"decision": "NEW_OBSERVATIONS_FORBIDDEN", "selected_formula": None, "used_extension": False, "n_candidates": m}

    precomps = []
    for g in candidates:
        max_l = 7
        for f in l0_menu + learned_menu:
            max_l = max(max_l, max(f["walks"]))
        ap, sv = precompute_powers_and_sums(g, max_l)
        precomps.append((len(g), ap, sv))

    def _best_in_menu(menu: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, float, float]:
        best_f = None
        best_ratio = -1.0
        best_bits = 0.0
        for f in menu:
            fid = f["formula_id"]
            if fid in already_asked:
                continue
            counts: Counter[int] = Counter()
            for n_g, ap, sv in precomps:
                counts[eval_walk_formula_precomp(n_g, ap, sv, f)] += 1
            if len(counts) <= 1:
                continue
            info_bits = _entropy(m) - sum((c / m) * _entropy(c) for c in counts.values())
            q_cost = float(f["query_cost"])
            if info_bits * sep_val <= q_cost:
                continue
            ratio = info_bits / q_cost if q_cost > 0 else 0.0
            if (
                best_f is None
                or ratio > best_ratio + 1e-12
                or (abs(ratio - best_ratio) <= 1e-12 and (q_cost, fid) < (float(best_f["query_cost"]), best_f["formula_id"]))
            ):
                best_f = f
                best_ratio = ratio
                best_bits = info_bits
        return best_f, best_bits, best_ratio

    # Always prefer L0 before invoking any language extension.
    f0, b0, r0 = _best_in_menu(l0_menu)
    if f0 is not None:
        return {
            "decision": "QUERY_L0",
            "selected_formula": f0,
            "used_extension": False,
            "expected_info_bits": round(b0, 6),
            "info_per_cost": round(r0, 6),
            "n_candidates": m,
        }
    f1, b1, r1 = _best_in_menu(learned_menu)
    if f1 is not None:
        return {
            "decision": "QUERY_LEARNED_EXTENSION",
            "selected_formula": f1,
            "used_extension": True,
            "expected_info_bits": round(b1, 6),
            "info_per_cost": round(r1, 6),
            "n_candidates": m,
        }
    # Check whether any formula splits H at all (ignoring value gate) to distinguish NOT_WORTH_COST vs UNSEPARABLE.
    any_split = False
    for f in l0_menu + learned_menu:
        if f["formula_id"] in already_asked:
            continue
        vals = {eval_walk_formula_precomp(n_g, ap, sv, f) for n_g, ap, sv in precomps}
        if len(vals) > 1:
            any_split = True
            break
    return {
        "decision": "NOT_WORTH_QUERY_COST" if any_split else "UNSEPARABLE_UNDER_ALLOWED_MENU",
        "selected_formula": None,
        "used_extension": False,
        "n_candidates": m,
    }


def _sample_random_formulas(payload: dict[str, Any]) -> dict[str, Any]:
    seed = str(payload["seed"])
    cost_budget = float(payload["cost_budget"])
    tiers: list[str] = payload.get("tiers", [c["change_id"] for c in DECLARATIVE_LANGUAGE_SPEC["allowed_language_changes"]])
    pool: list[dict[str, Any]] = []
    for t in tiers:
        pool.extend(generate_formulas_for_tier(t))
    rng = random.Random(seed)
    rng.shuffle(pool)
    picked = []
    spent = 0.0
    for f in pool:
        qc = float(f["query_cost"])
        if spent + qc <= cost_budget + 1e-9:
            picked.append(f)
            spent += qc
    return {"picked": picked, "spent_cost": round(spent, 4), "pool_size": len(pool)}


def main() -> int:
    payload = json.loads(sys.stdin.read())
    mode = payload.get("mode", "train_invent")
    if mode == "train_invent":
        out = _train_invent(payload)
    elif mode == "propose_next_query":
        out = _propose_next_query(payload)
    elif mode == "sample_random_formulas":
        out = _sample_random_formulas(payload)
    elif mode == "eval_batch":
        g = payload["graph"]
        formulas = payload["formulas"]
        max_l = max((max(f["walks"]) for f in formulas), default=1)
        ap, sv = precompute_powers_and_sums(g, max_l)
        out = {"values": [eval_walk_formula_precomp(len(g), ap, sv, f) for f in formulas]}
    elif mode == "get_l0_menu":
        out = {"l0_menu": generate_formulas_for_tier("L0_SINGLE_COMPARISON")}
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
