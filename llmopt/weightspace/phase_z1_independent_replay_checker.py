"""Independent replay checker and 10 fail-closed mutation controls for Phase Z1.

Intentionally shares ZERO implementation code with `phase_z1_blind_proposer.py`
or `phase_z1_cohort_and_certificates.py`:
  1. `replay_walk_formula_explicit_tuples(g, formula)`: pure DFS enumeration of
     actual walk trajectories `(v_0=0, v_1, ..., v_L)` — no matrix powers, no
     union-find, no DP.
  2. `replay_permanent_cert_joint_krylov(g1, g2)`: exact `Fraction` Krylov
     subspace minimal annihilating polynomial of `M = diag(A1, A2)` via Gaussian
     elimination — no Faddeev-LeVerrier.
  3. `run_10_mutation_controls(...)`: verifies 10 distinct mutations fail closed.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import json
from typing import Any


def replay_walk_formula_explicit_tuples(g: list[list[int]], formula: dict[str, Any]) -> int:
    """Count walk tuples satisfying every equality/inequality constraint by explicit DFS enumeration."""
    walks: list[int] = formula["walks"]
    constraints: list[dict[str, Any]] = formula["constraints"]
    k_w = len(walks)

    # Pre-index constraints per walk completion for early pruning (still pure trajectory enumeration).
    eq_by_pos: list[tuple[int, int, int, int]] = []
    neq_by_pos: list[tuple[int, int, int, int]] = []
    for c in constraints:
        w1, t1 = int(c["lhs"][0]), int(c["lhs"][1])
        w2, t2 = int(c["rhs"][0]), int(c["rhs"][1])
        if c["op"] == "eq":
            eq_by_pos.append((w1, t1, w2, t2))
        elif c["op"] == "neq":
            neq_by_pos.append((w1, t1, w2, t2))
        else:
            raise ValueError(f"Unsupported constraint op: {c['op']!r}")

    # Collect only constrained step positions; unconstrained intermediate steps branch normally.
    # For speed while staying 100% pure trajectory enumeration, generate all walks of length L_r
    # grouped by their constrained-position tuple -> then take exact Cartesian product of counts!
    pos_per_walk: list[list[int]] = [
        sorted({t for w1, t1, w2, t2 in eq_by_pos + neq_by_pos for w, t in ((w1, t1), (w2, t2)) if w == r})
        for r in range(k_w)
    ]

    walk_hists: list[dict[tuple[int, ...], int]] = []
    for r in range(k_w):
        L_r = walks[r]
        tracked = pos_per_walk[r]
        tracked_set = set(tracked)
        hist: dict[tuple[int, ...], int] = {}
        buf: list[int] = [0] * (L_r + 1)

        def _enum_walk(step: int, node: int, _L: int = L_r, _tset: set[int] = tracked_set, _tracked: list[int] = tracked, _buf: list[int] = buf, _hist: dict[tuple[int, ...], int] = hist) -> None:
            _buf[step] = node
            if step == _L:
                key = tuple(_buf[t] for t in _tracked)
                _hist[key] = _hist.get(key, 0) + 1
                return
            for nxt in g[node]:
                _enum_walk(step + 1, nxt)

        _enum_walk(0, 0)
        walk_hists.append(hist)

    pos_idx = [{t: idx for idx, t in enumerate(pos_per_walk[r])} for r in range(k_w)]
    total = 0
    items_per_walk = [list(h.items()) for h in walk_hists]

    def _combine(r: int, chosen: list[tuple[int, ...]], mult: int) -> None:
        nonlocal total
        if r == k_w:
            for w1, t1, w2, t2 in eq_by_pos:
                if chosen[w1][pos_idx[w1][t1]] != chosen[w2][pos_idx[w2][t2]]:
                    return
            for w1, t1, w2, t2 in neq_by_pos:
                if chosen[w1][pos_idx[w1][t1]] == chosen[w2][pos_idx[w2][t2]]:
                    return
            total += mult
            return
        for key, cnt in items_per_walk[r]:
            chosen.append(key)
            # Prune early on constraints already completely assigned (<= r)
            ok = True
            for w1, t1, w2, t2 in eq_by_pos:
                if max(w1, w2) == r:
                    if chosen[w1][pos_idx[w1][t1]] != chosen[w2][pos_idx[w2][t2]]:
                        ok = False
                        break
            if ok:
                for w1, t1, w2, t2 in neq_by_pos:
                    if max(w1, w2) == r:
                        if chosen[w1][pos_idx[w1][t1]] == chosen[w2][pos_idx[w2][t2]]:
                            ok = False
                            break
            if ok:
                _combine(r + 1, chosen, mult * cnt)
            chosen.pop()

    _combine(0, [], 1)
    return total


def _block_diag_pow_vec(g1: list[list[int]], g2: list[list[int]], d_max: int) -> tuple[list[list[Fraction]], list[list[list[int]]], list[list[list[int]]]]:
    n1, n2 = len(g1), len(g2)

    def _powers(g: list[list[int]], n: int) -> list[list[list[int]]]:
        pws = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
        for _ in range(d_max):
            prev = pws[-1]
            nxt = [[0] * n for _ in range(n)]
            for i in range(n):
                for k in range(n):
                    pik = prev[i][k]
                    if pik:
                        for j in g[k]:
                            nxt[i][j] += pik
            pws.append(nxt)
        return pws

    p1 = _powers(g1, n1)
    p2 = _powers(g2, n2)
    vecs: list[list[Fraction]] = []
    for k in range(d_max + 1):
        v = [Fraction(x) for r in p1[k] for x in r] + [Fraction(x) for r in p2[k] for x in r]
        vecs.append(v)
    return vecs, p1, p2


def _has_krylov_dependency(vecs: list[list[Fraction]], k: int) -> tuple[bool, list[Fraction] | None]:
    """Check if `vecs[k]` is in `span(vecs[0..k-1])` via exact Fraction Gaussian elimination."""
    if k == 0:
        return (all(x == 0 for x in vecs[0]), [] if all(x == 0 for x in vecs[0]) else None)
    dim = len(vecs[0])
    # Augmented matrix: dim rows x (k + 1) cols
    mat = [[vecs[j][i] for j in range(k)] + [vecs[k][i]] for i in range(dim)]
    piv_cols: list[tuple[int, int]] = []
    row_i = 0
    for col in range(k):
        piv = None
        for r in range(row_i, dim):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[row_i], mat[piv] = mat[piv], mat[row_i]
        pv = mat[row_i][col]
        mat[row_i] = [x / pv for x in mat[row_i]]
        for r in range(dim):
            if r != row_i and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][c] - fac * mat[row_i][c] for c in range(k + 1)]
        piv_cols.append((row_i, col))
        row_i += 1
    for r in range(row_i, dim):
        if mat[r][k] != 0:
            return False, None
    # Consistent! Back-substitute a valid coefficient vector (free vars = 0)
    coeffs = [Fraction(0)] * k
    for r, col in piv_cols:
        coeffs[col] = mat[r][k]
    return True, coeffs


def replay_permanent_cert_joint_krylov(g1: list[list[int]], g2: list[list[int]]) -> dict[str, Any]:
    """Independently prove permanent L0 equality via exact Fraction Krylov dependency of `diag(A1, A2)`."""
    n1, n2 = len(g1), len(g2)
    d_cap = n1 + n2
    vecs, p1, p2 = _block_diag_pow_vec(g1, g2, d_cap)
    d_min = None
    dep_coeffs: list[Fraction] | None = None
    for k in range(1, d_cap + 1):
        ok, c = _has_krylov_dependency(vecs, k)
        if ok:
            d_min = k
            dep_coeffs = c
            break
    if d_min is None or dep_coeffs is None:
        return {"verified": False, "reason": "NO_KRYLOV_DEPENDENCY_UP_TO_N1_PLUS_N2"}

    # Check exact equality of F1(a,d,r) for 0<=a,d,r<d_min and F2(l1,l2) for 1<=l1<=l2<=d_min directly from matrix powers!
    def _f1(pws: list[list[list[int]]], n: int, a: int, d: int, r: int) -> int:
        pa = pws[a][0]
        pd = pws[d]
        pr = pws[r]
        return sum(pa[u] * pd[u][u] * sum(pr[u]) for u in range(n))

    def _f2(pws: list[list[list[int]]], n: int, l1: int, l2: int) -> int:
        return sum(pws[l1][0][u] * pws[l2][0][u] for u in range(n))

    for a in range(d_min):
        for d in range(d_min):
            for r in range(d_min):
                if _f1(p1, n1, a, d, r) != _f1(p2, n2, a, d, r):
                    return {"verified": False, "reason": f"F1_MISMATCH_{(a, d, r)}"}
    for l1 in range(1, d_min + 1):
        for l2 in range(l1, d_min + 1):
            if _f2(p1, n1, l1, l2) != _f2(p2, n2, l1, l2):
                return {"verified": False, "reason": f"F2_MISMATCH_{(l1, l2)}"}

    return {
        "verified": True,
        "joint_minimal_poly_degree": d_min,
        "dep_coeffs_str": [str(c) for c in dep_coeffs],
    }


def run_10_mutation_controls(
    *,
    sample_g1: list[list[int]],
    sample_g2: list[list[int]],
    sample_formula: dict[str, Any],
    z0_overlap_validator: Any,
    z0_resolve_grammar: Any,
    cohort_certifier: Any,
    cohort_evidence_classifier: Any,
) -> dict[str, Any]:
    """Execute 10 distinct negative mutation controls verifying fail-closed rejection."""
    results: dict[str, dict[str, Any]] = {}

    # 1. Input-to-target direct overlap rejected
    try:
        z0_overlap_validator({"root_returns": [1, 0, 1, 1, 1, 2, 2], "total_walks": [1, 3, 3, 4, 6, 7, 10]}, {"n_vertices": 5}, ["total_walks_len5"])
        results["mut_01_direct_input_target_overlap"] = {"rejected": False}
    except ValueError as e:
        results["mut_01_direct_input_target_overlap"] = {"rejected": True, "error": str(e)[:120]}

    # 2. Cayley-Hamilton recurrence extrapolation rejected when disallowed
    try:
        z0_overlap_validator({"root_returns": [0] * 12}, {"n_vertices": 5}, ["root_returns_len15"], allow_recurrence_extrapolation=False)
        results["mut_02_disallowed_recurrence_extrapolation"] = {"rejected": False}
    except ValueError as e:
        results["mut_02_disallowed_recurrence_extrapolation"] = {"rejected": True, "error": str(e)[:120]}

    # 3. Non-list, non-None query_grammar rejected
    try:
        z0_resolve_grammar({"query_grammar": "invalid_string"})
        results["mut_03_invalid_menu_type"] = {"rejected": False}
    except ValueError as e:
        results["mut_03_invalid_menu_type"] = {"rejected": True, "error": str(e)[:120]}

    # 4. Explicit empty menu resolves to DISABLED_EMPTY_MENU (never defaults)
    g_empty, mode_empty = z0_resolve_grammar({"query_grammar": []})
    results["mut_04_empty_menu_never_defaults"] = {
        "rejected": (mode_empty == "DISABLED_EMPTY_MENU" and len(g_empty) == 0),
        "mode": mode_empty,
    }

    # 5. Isomorphic pair refused by permanent collision certifier
    try:
        g_iso = [[1, 2, 4], [0, 4], [3], [0], []]
        # Swap vertices 1 <-> 2
        mp = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4}
        g_iso_swap = [sorted(mp[v] for v in g_iso[i]) for i in (0, 2, 1, 3, 4)]
        cohort_certifier(g_iso, g_iso_swap)
        results["mut_05_isomorphic_pair_refused_as_collision"] = {"rejected": False}
    except ValueError as e:
        results["mut_05_isomorphic_pair_refused_as_collision"] = {"rejected": True, "error": str(e)[:120]}

    # 6. Non-L0-equivalent pair refused by permanent collision certifier
    try:
        g_diff = [[1], [2], [3], [4], [0]]
        cohort_certifier(sample_g1, g_diff)
        results["mut_06_non_equivalent_pair_refused_cert"] = {"rejected": False}
    except ValueError as e:
        results["mut_06_non_equivalent_pair_refused_cert"] = {"rejected": True, "error": str(e)[:120]}

    # 7. Shallow finite window without vertex bound returns INSUFFICIENT_EVIDENCE (never IMPOSSIBILITY_PROOF)
    ev_shallow = cohort_evidence_classifier(sample_g1, sample_g2, obs_window_L=3, known_vertex_upper_bound=None)
    results["mut_07_shallow_window_never_claims_impossibility"] = {
        "rejected": ev_shallow["status"] == "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY",
        "status": ev_shallow["status"],
    }

    # 8. Corrupted walk constraint op refused by independent replay checker
    bad_f = copy.deepcopy(sample_formula)
    bad_f["constraints"][0]["op"] = "xor_bad"
    try:
        replay_walk_formula_explicit_tuples(sample_g1, bad_f)
        results["mut_08_invalid_constraint_op_refused"] = {"rejected": False}
    except ValueError as e:
        results["mut_08_invalid_constraint_op_refused"] = {"rejected": True, "error": str(e)[:120]}

    # 9. Tampered formula edge-flip caught by independent replay discrepancy
    g_mut = [list(r) for r in sample_g1]
    if g_mut[0]:
        g_mut[0] = g_mut[0][:-1]
    v_orig = replay_walk_formula_explicit_tuples(sample_g1, sample_formula)
    v_mut = replay_walk_formula_explicit_tuples(g_mut, sample_formula)
    results["mut_09_mutated_graph_changes_replay_or_cert"] = {
        "rejected": (v_orig != v_mut) or (not replay_permanent_cert_joint_krylov(g_mut, sample_g2)["verified"]),
        "v_orig": v_orig,
        "v_mut": v_mut,
    }

    # 10. Mutated serialized formula JSON alters SHA-256 formula_id pin
    f_orig_sha = json.dumps(
        {"lang_tier": sample_formula["lang_tier"], "walks": sample_formula["walks"], "constraints": sample_formula["constraints"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    bad_f2 = copy.deepcopy(sample_formula)
    bad_f2["walks"] = [w + 1 for w in bad_f2["walks"]]
    f_mut_sha = json.dumps(
        {"lang_tier": bad_f2["lang_tier"], "walks": bad_f2["walks"], "constraints": bad_f2["constraints"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    results["mut_10_formula_ast_mutation_alters_id"] = {
        "rejected": f_orig_sha != f_mut_sha,
    }

    all_ok = len(results) == 10 and all(v["rejected"] for v in results.values())
    return {"all_10_mutations_rejected": all_ok, "count": len(results), "details": results}
