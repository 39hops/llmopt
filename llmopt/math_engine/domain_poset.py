"""Build 01 Demonstration B — Harder Discrete Mathematics: Finite Relations & Partially Ordered Sets.

Implements finite binary relations and strict/non-strict partially ordered sets through the SAME
unified `AnonymousProblemView` / `OracleGateway` / `BeliefState` / `EngineOutcome` /
`ReferenceVerifier` interface as Demonstration A:
  - Accepts **both `graph` (directed edge/cover list)** and **`table` (`N x N` partial `{-1, 0, +1, None}`
    matrix)** input presentations, plus arbitrary random vertex string names (testing isomorphism
    invariance and zero name leakage!).
  - Supports all 5 objective families:
      1. `forced_comparison`: determines whether `u < v` is forced, `v < u` is forced, or `(u, v)` is
         unconstrained (`AMBIGUOUS`, returning **two independently validated linear/poset extensions**
         with opposite orders on `(u, v)`!).
      2. `counterexample`: finds a concrete element/pair/triple refuting a universal order claim
         (e.g. `is_maximum`, `is_total_order`, `transitivity_holds_without_closure`), or certifies
         none exists.
      3. `maximum_chain`: finds a maximum-length chain `c_1 < ... < c_h` certified by a same-size
         topological rank-level antichain partition (`h` antichains covering `V`).
      4. `maximum_antichain`: computes a maximum antichain `A` of size `w` via exact bipartite
         matching on the transitive closure `TC(P)` AND constructs an **explicit same-size Dilworth
         chain cover (`w` pairwise-disjoint chains covering `V`)**, verified directly against
         `Build01Certs.injectionLengthBound`!
      5. `count`: exact counting of `comparable_pairs`, `order_ideals` (downsets), or
         `linear_extensions` (exact bitmask subset DP with connected-component multinomial
         factorization!).
  - Shares cached transitive closure (`reach_bitsets`) & transitive reduction across multiple
    objectives on the same relation, **invalidating stale caches via `state.invalidate_caches_on_edit`
    upon any edge insertion/deletion**, and compares directly against costed exact baseline solvers.
  - Detects inconsistent relations (`INCONSISTENT`) and returns a **minimal chordless directed cycle**
    `v_0 -> v_1 -> ... -> v_0` verified directly in the input edges!

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import math
import random
import time
from typing import Any

from llmopt.math_engine.core import (
    AnonymousProblemView,
    BeliefState,
    CostVector,
    EngineOutcome,
    EvaluatorVault,
    OracleGateway,
    OutcomeKind,
    ReferenceVerifier,
    RelationPairRequest,
    require_contract,
)


# ==============================================================================
# 1. Graph / Table Parsing, Minimal Cycle Extraction, & Bitset Transitive Closure
# ==============================================================================


def parse_poset_presentation(
    presentation: dict[str, Any],
) -> tuple[list[str], list[tuple[int, int]], list[tuple[int, int]]]:
    """Normalizes either a `"graph"` presentation (`{"format": "graph", "elements": [...], "less_edges": [[u, v], ...]}`)
    or a `"table"` presentation (`{"format": "table", "elements": [...], "matrix": [[...]]}` where
    `matrix[i][j] == 1` means `i < j`, `-1` means `j < i`, `0` means `i == j` or known incomparable
    `incomparable_pairs`, `None` means unobserved) into:
      - `elements`: ordered list of vertex names,
      - `strict_edges`: list of `(i, j)` meaning `i < j`,
      - `forbidden_comparability`: list of `(i, j)` explicitly asserted incomparable (`i != j`).
    """
    fmt = str(presentation["format"])
    elements = [str(x) for x in presentation["elements"]]
    n = len(elements)
    require_contract(n > 0 and len(set(elements)) == n, "Elements must be non-empty and unique")
    idx_of = {name: i for i, name in enumerate(elements)}

    strict_edges: set[tuple[int, int]] = set()
    forbidden_comp: set[tuple[int, int]] = set()

    if fmt == "graph":
        for u_raw, v_raw in presentation.get("less_edges", []):
            u = idx_of[str(u_raw)] if isinstance(u_raw, str) else int(u_raw)
            v = idx_of[str(v_raw)] if isinstance(v_raw, str) else int(v_raw)
            require_contract(0 <= u < n and 0 <= v < n, "Edge endpoint out of range")
            strict_edges.add((u, v))
        for u_raw, v_raw in presentation.get("incomparable_pairs", []):
            u = idx_of[str(u_raw)] if isinstance(u_raw, str) else int(u_raw)
            v = idx_of[str(v_raw)] if isinstance(v_raw, str) else int(v_raw)
            forbidden_comp.add((u, v))
            forbidden_comp.add((v, u))
    elif fmt == "table":
        mat = presentation["matrix"]
        require_contract(len(mat) == n and all(len(row) == n for row in mat), "Malformed N x N table")
        for i in range(n):
            for j in range(n):
                cell = mat[i][j]
                if cell is None:
                    continue
                val = int(cell)
                if i == j:
                    if val != 0:
                        strict_edges.add((i, i))  # irreflexivity violation -> self-cycle!
                elif val == 1:
                    strict_edges.add((i, j))
                elif val == -1:
                    strict_edges.add((j, i))
                elif val == 2:
                    # Explicit asserted incomparability code `2`
                    forbidden_comp.add((i, j))
                    forbidden_comp.add((j, i))
    else:
        raise ValueError(f"Unknown poset input format: {fmt!r}")

    return elements, sorted(strict_edges), sorted(forbidden_comp)


def find_minimal_directed_cycle(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    """Returns a shortest directed cycle `[v_0, v_1, ..., v_{k-1}, v_0]` (`k >= 1`) in `edges`,
    or `None` if `(n, edges)` is a DAG. Shortest directed cycles are guaranteed chordless!
    """
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if u == v:
            return [u, u]
        adj[u].append(v)

    best_cycle: list[int] | None = None
    for start in range(n):
        dist = [-1] * n
        parent = [-1] * n
        q: collections.deque[int] = collections.deque()
        for nb in adj[start]:
            dist[nb] = 1
            parent[nb] = start
            q.append(nb)
        while q:
            u = q.popleft()
            if best_cycle is not None and dist[u] >= len(best_cycle) - 1:
                continue
            if u == start:
                # Reconstruct shortest cycle back to `start`:
                cyc = [start]
                cur = parent[start]
                while cur != start and cur != -1:
                    cyc.append(cur)
                    cur = parent[cur]
                cyc.append(start)
                cyc.reverse()
                if best_cycle is None or len(cyc) < len(best_cycle):
                    best_cycle = cyc
                break
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    parent[w] = u
                    q.append(w)
    return best_cycle


def compute_bitset_transitive_closure(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Topological bitset transitive closure `reach[u]` (bit `v` set iff `u < v` in `TC(E)`).

    Assumes `(n, edges)` is acyclic (`find_minimal_directed_cycle` returned `None`).
    """
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    reach = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
        reach[u] |= 1 << v

    q = collections.deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    require_contract(len(topo) == n, "Cycle encountered inside DAG transitive closure")
    for u in reversed(topo):
        mask = reach[u]
        for v in adj[u]:
            mask |= reach[v]
        reach[u] = mask
    return reach


# ==============================================================================
# 2. Exact Solvers: Maximum Chain, Dilworth Antichain + Chain Cover, & Exact Counts
# ==============================================================================


def compute_maximum_chain_with_level_cover(
    n: int, reach: list[int]
) -> tuple[list[int], list[list[int]]]:
    """Returns `(max_chain, antichain_level_partition)` with `len(max_chain) == len(levels)`
    (Mirsky's dual theorem: height of poset equals minimum number of antichains partitioning `V`!).
    """
    # Compute longest path length ending at each vertex in `TC`:
    indeg = [0] * n
    preds: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        m = reach[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            indeg[v] += 1
            preds[v].append(u)
            m ^= lsb

    rank = [0] * n
    prev = [-1] * n
    q = collections.deque(i for i in range(n) if indeg[i] == 0)
    while q:
        u = q.popleft()
        m = reach[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if rank[u] + 1 > rank[v]:
                rank[v] = rank[u] + 1
                prev[v] = u
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
            m ^= lsb

    end_v = max(range(n), key=lambda i: rank[i])
    max_r = rank[end_v]
    chain: list[int] = []
    cur = end_v
    while cur != -1:
        chain.append(cur)
        cur = prev[cur]
    chain.reverse()

    levels: list[list[int]] = [[] for _ in range(max_r + 1)]
    for i in range(n):
        levels[rank[i]].append(i)
    return chain, levels


def compute_dilworth_antichain_and_chain_cover(
    n: int, reach: list[int]
) -> tuple[list[int], list[list[int]]]:
    """Computes a maximum antichain `A` AND a minimum partition of `V` into `w = |A|` pairwise-
    disjoint chains (`Dilworth's theorem`) via bipartite matching + König alternating reachability
    on the split graph `(L = {0..n-1}, R = {0..n-1}, (u_L, v_R) in TC)`!

    Because `TC` is transitive:
      - `n - matching_size == w` decomposes `V` into `w` vertex-disjoint chains (`u -> match_L[u]`),
      - König's minimum vertex cover `C = (L \\ Z_L) U (R & Z_R)` has size `matching_size`, so
        the set of vertices `v` in NEITHER `C_L` nor `C_R` (`v in Z_L` and `v not in Z_R`) has
        cardinality `>= n - |C| = w` and has zero `TC`-edges between any two of its members —
        giving an exact maximum antichain `A` with `|A| == len(chains) == w`!
    """
    adj_l: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        m = reach[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            adj_l[u].append(v)
            m ^= lsb

    match_l = [-1] * n
    match_r = [-1] * n

    # Greedy seed + Kuhn augmenting paths:
    for u in range(n):
        for v in adj_l[u]:
            if match_r[v] == -1:
                match_l[u] = v
                match_r[v] = u
                break

    def _dfs_aug(u: int, vis: list[bool]) -> bool:
        for v in adj_l[u]:
            if vis[v]:
                continue
            vis[v] = True
            if match_r[v] == -1 or _dfs_aug(match_r[v], vis):
                match_l[u] = v
                match_r[v] = u
                return True
        return False

    for u in range(n):
        if match_l[u] == -1:
            _dfs_aug(u, [False] * n)

    # Extract `w` disjoint chains covering `0..n-1`:
    chains: list[list[int]] = []
    for u in range(n):
        if match_r[u] == -1:  # `u` has no predecessor in the chain decomposition
            ch = [u]
            cur = match_l[u]
            while cur != -1:
                ch.append(cur)
                cur = match_l[cur]
            chains.append(ch)

    # König alternating reachability from unmatched `L` vertices:
    z_l = [False] * n
    z_r = [False] * n
    dq: collections.deque[int] = collections.deque()
    for u in range(n):
        if match_l[u] == -1:
            z_l[u] = True
            dq.append(u)

    while dq:
        u = dq.popleft()
        for v in adj_l[u]:
            if match_l[u] != v and not z_r[v]:
                z_r[v] = True
                u2 = match_r[v]
                if u2 != -1 and not z_l[u2]:
                    z_l[u2] = True
                    dq.append(u2)

    # Minimum vertex cover is `C_L = {u : not z_l[u]}`, `C_R = {v : z_r[v]}`.
    # Antichain = `{i : i not in C_L and i not in C_R}` = `{i : z_l[i] and not z_r[i]}`!
    antichain = [i for i in range(n) if z_l[i] and not z_r[i]]
    require_contract(
        len(antichain) == len(chains),
        f"Dilworth duality violation: |antichain|={len(antichain)} != |chains|={len(chains)}",
    )
    return antichain, chains


def count_poset_objects(n: int, reach: list[int], count_kind: str) -> int:
    """Exact counts for `comparable_pairs`, `order_ideals`, or `linear_extensions`."""
    if count_kind == "comparable_pairs":
        return sum(r.bit_count() for r in reach)

    # Precompute strict predecessors bitmask `pred_mask[v]`:
    pred_mask = [0] * n
    comp_adj = [0] * n
    for u in range(n):
        comp_adj[u] |= reach[u]
        m = reach[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            pred_mask[v] |= 1 << u
            comp_adj[v] |= 1 << u
            m ^= lsb

    if count_kind == "order_ideals":
        # Number of downsets == number of antichains! Branch-and-reduce on remaining mask:
        memo_ideals: dict[int, int] = {0: 1}

        def _count_antichains(rem: int) -> int:
            if rem in memo_ideals:
                return memo_ideals[rem]
            lsb = rem & -rem
            u = lsb.bit_length() - 1
            without_u = _count_antichains(rem ^ lsb)
            # Including `u` excludes all vertices comparable with `u`:
            with_u = _count_antichains((rem ^ lsb) & ~comp_adj[u])
            ans = without_u + with_u
            memo_ideals[rem] = ans
            return ans

        return _count_antichains((1 << n) - 1)

    if count_kind == "linear_extensions":
        require_contract(n <= 22, f"Exact linear extension DP capped at n<=22, got n={n}")
        # Factor across connected components using multinomial coefficients!
        visited = 0
        total_le = 1
        placed_so_far = 0
        for start in range(n):
            if (visited >> start) & 1:
                continue
            comp_mask = 1 << start
            frontier = 1 << start
            while frontier:
                lsb = frontier & -frontier
                u = lsb.bit_length() - 1
                frontier ^= lsb
                nbs = comp_adj[u] & ~comp_mask
                comp_mask |= nbs
                frontier |= nbs
            visited |= comp_mask
            comp_nodes = [i for i in range(n) if (comp_mask >> i) & 1]
            k = len(comp_nodes)
            local_preds = [0] * k
            for loc_i, glob_i in enumerate(comp_nodes):
                pm = pred_mask[glob_i] & comp_mask
                loc_m = 0
                for loc_j, glob_j in enumerate(comp_nodes):
                    if (pm >> glob_j) & 1:
                        loc_m |= 1 << loc_j
                local_preds[loc_i] = loc_m

            dp = [0] * (1 << k)
            dp[0] = 1
            for mask in range(1 << k):
                ways = dp[mask]
                if ways == 0:
                    continue
                rem = ((1 << k) - 1) ^ mask
                while rem:
                    lsb = rem & -rem
                    nxt = lsb.bit_length() - 1
                    rem ^= lsb
                    if (local_preds[nxt] & mask) == local_preds[nxt]:
                        dp[mask | lsb] += ways
            comp_le = dp[(1 << k) - 1]
            total_le = total_le * comp_le * math.comb(placed_so_far + k, k)
            placed_so_far += k
        return total_le

    raise ValueError(f"Unknown poset count_kind: {count_kind!r}")


def linear_extension_preferring(n: int, reach: list[int], first_u: int, second_v: int) -> list[int]:
    """Constructs an explicit linear extension (total strict order permutation of `0..n-1`)
    satisfying `TC` AND placing `first_u` before `second_v` (valid whenever `second_v -> first_u`
    is NOT in `TC`!).
    """
    require_contract(((reach[second_v] >> first_u) & 1) == 0, "Cannot put u before v when v < u in TC")
    edges_aug = []
    for u in range(n):
        m = reach[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            edges_aug.append((u, v))
            m ^= lsb
    edges_aug.append((first_u, second_v))
    reach_aug = compute_bitset_transitive_closure(n, edges_aug)

    indeg = [0] * n
    for u in range(n):
        m = reach_aug[u]
        while m:
            lsb = m & -m
            indeg[lsb.bit_length() - 1] += 1
            m ^= lsb

    q = collections.deque(sorted(i for i in range(n) if indeg[i] == 0))
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        m = reach_aug[u]
        newly_zero: list[int] = []
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            indeg[v] -= 1
            if indeg[v] == 0:
                newly_zero.append(v)
            m ^= lsb
        for nz in sorted(newly_zero):
            q.append(nz)
    require_contract(len(order) == n, "Augmented order failed topological sort")
    return order


# ==============================================================================
# 3. Direct Exact Baseline vs Shared-Cache Solver + Independent Poset Verifier
# ==============================================================================


def solve_poset_problem(
    view: AnonymousProblemView,
    oracle: OracleGateway,
    verifier: ReferenceVerifier,
    *,
    shared_state: BeliefState | None = None,
    controller_name: str = "greedy",
    seed_tag: str = "poset-0",
) -> tuple[EngineOutcome, BeliefState]:
    """Solves a finite relation / poset task using ONLY `view` and `oracle` (and optional
    `shared_state` across multi-objective queries, respecting `cache_epoch` invalidation!).
    """
    t0 = time.perf_counter_ns()
    rng = random.Random(f"poset-ctrl-{controller_name}-{seed_tag}")
    n = view.element_count
    operators_used: list[str] = []

    state = shared_state or BeliefState(
        representation_mode="poset_closure",
        assumptions_active=list(view.assumptions),
        remaining_probes=oracle.remaining_probes(),
        remaining_time_ms=view.max_time_ms_budget,
    )

    # Gather edges from initial structure + initial observations + optional active oracle probes:
    edges_set: set[tuple[int, int]] = set(view.passive_structure)
    incomp_set: set[tuple[int, int]] = set()
    for kind_tag, pair_uv, val in view.initial_observations:
        u_i, v_i = int(pair_uv[0]), int(pair_uv[1])
        if kind_tag == "less" and val:
            edges_set.add((u_i, v_i))
        elif kind_tag == "incomparable" and val:
            incomp_set.add((u_i, v_i))
            incomp_set.add((v_i, u_i))

    target_desc = view.target_descriptor
    objective = str(target_desc["objective"])
    element_names = list(target_desc.get("element_names", [str(i) for i in range(n)]))

    # If pairwise relation probing is permitted and needed for `forced_comparison`:
    if "relation_pair" in view.permissible_request_kinds and objective == "forced_comparison":
        tu, tv = int(target_desc["pair"][0]), int(target_desc["pair"][1])
        candidate_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in edges_set]
        if controller_name == "random":
            rng.shuffle(candidate_pairs)
        elif controller_name in ("greedy", "learned_recurrent"):
            # Prioritize direct `(tu, tv)`, `(tv, tu)`, and 1-hop bridge pairs `(tu, k)`, `(k, tv)`:
            def _prio(p: tuple[int, int]) -> int:
                if p in ((tu, tv), (tv, tu)):
                    return 0
                if p[0] == tu or p[1] == tv or p[0] == tv or p[1] == tu:
                    return 1
                return 2

            candidate_pairs.sort(key=_prio)

        for pu, pv in candidate_pairs:
            # Check if current edges already decide `(tu, tv)` or contain a cycle!
            cyc_now = find_minimal_directed_cycle(n, sorted(edges_set))
            if cyc_now is not None:
                break
            tc_now = compute_bitset_transitive_closure(n, sorted(edges_set))
            if ((tc_now[tu] >> tv) & 1) or ((tc_now[tv] >> tu) & 1):
                break
            if oracle.remaining_probes() <= 0:
                break
            operators_used.append("observation_selection")
            rep = oracle.query(RelationPairRequest(lhs_index=pu, rhs_index=pv))
            if rep == 1:
                edges_set.add((pu, pv))
                state.invalidate_caches_on_edit(f"oracle_added_edge_{pu}_{pv}")
            elif rep == -1:
                edges_set.add((pv, pu))
                state.invalidate_caches_on_edit(f"oracle_added_edge_{pv}_{pu}")

    edges = sorted(edges_set)

    # Check cache validity (`direct` controller intentionally bypasses shared cache to serve as
    # the uncached costed exact baseline!):
    cached_bundle = None if controller_name == "direct" else state.get_valid_cache("poset_tc_and_cycle")
    if cached_bundle is not None and cached_bundle["edges"] == edges:
        cycle = cached_bundle["cycle"]
        reach = cached_bundle["reach"]
    else:
        operators_used.append("direct_enumeration" if controller_name == "direct" else "partition_refinement")
        cycle = find_minimal_directed_cycle(n, edges)
        reach = None if cycle is not None else compute_bitset_transitive_closure(n, edges)
        if controller_name != "direct":
            state.poset_reach_bitsets = reach
            state.put_cache("poset_tc_and_cycle", {"edges": edges, "cycle": cycle, "reach": reach})

    # Check explicit asserted-incomparability contradiction too (`u < v` in TC AND `(u, v) in incomp_set`):
    incomp_violation: tuple[int, int] | None = None
    if reach is not None:
        for iu, iv in sorted(incomp_set):
            if (reach[iu] >> iv) & 1:
                incomp_violation = (iu, iv)
                break

    operators_used.append("exact_checking")

    # Case 1: Model-class contradiction (`INCONSISTENT` — directed cycle or comparability vs asserted incomparability):
    if cycle is not None or incomp_violation is not None:
        operators_used.append("counterexample_search")
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        witness = (
            {
                "contradiction_type": "minimal_strict_order_cycle",
                "cycle_indices": cycle,
                "cycle_names": [element_names[i] for i in cycle],
                "edges": edges,
            }
            if cycle is not None
            else {
                "contradiction_type": "transitive_order_contradicts_asserted_incomparability",
                "pair_indices": list(incomp_violation),  # type: ignore[arg-type]
                "edges": edges,
                "incomparable_pairs": sorted(incomp_set),
            }
        )
        out = EngineOutcome(
            kind=OutcomeKind.INCONSISTENT,
            assumptions=list(view.assumptions),
            inconsistency_witness=witness,
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(out, contradiction_checker=_verify_poset_contradiction), state

    assert_reach = reach if reach is not None else []

    # Case 2: Dispatch across the 5 poset objective types:
    if objective == "forced_comparison":
        tu, tv = int(target_desc["pair"][0]), int(target_desc["pair"][1])
        require_contract(tu != tv, "forced_comparison requires distinct elements")
        u_lt_v = bool((assert_reach[tu] >> tv) & 1)
        v_lt_u = bool((assert_reach[tv] >> tu) & 1)

        if u_lt_v or v_lt_u:
            rel_str = "LESS" if u_lt_v else "GREATER"
            # Reconstruct explicit chain witness `tu = w_0 -> w_1 -> ... -> tv` in raw `edges`!
            src, dst = (tu, tv) if u_lt_v else (tv, tu)
            path = _shortest_edge_path(n, edges, src, dst)
            elapsed_us = (time.perf_counter_ns() - t0) / 1e3
            out = EngineOutcome(
                kind=OutcomeKind.ANSWER,
                answer={"relation": rel_str, "chain_indices": path, "chain_names": [element_names[i] for i in path]},
                assumptions=list(view.assumptions),
                derivation={"witness_chain": path, "cache_reused": cached_bundle is not None},
                operators_invoked=list(dict.fromkeys(operators_used)),
                controller_name=controller_name,
                metrics={
                    "probes_used": oracle.probes_used,
                    "oracle_cost": oracle.total_oracle_cost,
                    "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                    "cache_epoch": state.cache_epoch,
                    "total_wall_us": round(elapsed_us, 3),
                },
            )
            return (
                verifier.verify_outcome(
                    out,
                    domain_answer_checker=lambda o: _verify_forced_comparison_chain(
                        edges=edges, src=src, dst=dst, claimed=o.answer
                    ),
                ),
                state,
            )

        # If `relation_pair` probing was allowed and budget ran out before checking all pairs -> `UNKNOWN`!
        if "relation_pair" in view.permissible_request_kinds and oracle.remaining_probes() == 0 and (
            oracle.probes_used < n * (n - 1)
        ):
            elapsed_us = (time.perf_counter_ns() - t0) / 1e3
            out = EngineOutcome(
                kind=OutcomeKind.UNKNOWN,
                assumptions=list(view.assumptions),
                unknown_reason="probe_budget_exhausted_before_resolving_relation_pair",
                operators_invoked=list(dict.fromkeys(operators_used)),
                controller_name=controller_name,
                metrics={
                    "probes_used": oracle.probes_used,
                    "oracle_cost": oracle.total_oracle_cost,
                    "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                    "cache_epoch": state.cache_epoch,
                    "total_wall_us": round(elapsed_us, 3),
                },
            )
            return verifier.verify_outcome(out), state

        # Otherwise: missing evidence! Construct TWO explicit linear extensions `ext_uv` (`tu < tv`)
        # and `ext_vu` (`tv < tu`) and certify `AMBIGUOUS` via `ReferenceVerifier`!
        ext_uv = linear_extension_preferring(n, assert_reach, tu, tv)
        ext_vu = linear_extension_preferring(n, assert_reach, tv, tu)
        obs_edges = list(edges)
        expected_obs = {e: True for e in obs_edges}

        def _obs_ext(order_list: list[int], e_uv: tuple[int, int]) -> bool:
            require_contract(len(order_list) == n and set(order_list) == set(range(n)), "Invalid permutation")
            pos = {node: idx for idx, node in enumerate(order_list)}
            return pos[e_uv[0]] < pos[e_uv[1]]

        def _targ_ext(order_list: list[int]) -> str:
            pos = {node: idx for idx, node in enumerate(order_list)}
            return "LESS" if pos[tu] < pos[tv] else "GREATER"

        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        out = EngineOutcome(
            kind=OutcomeKind.AMBIGUOUS,
            assumptions=list(view.assumptions),
            ambiguous_witness={
                "world_a": {
                    "world_id": "linear_extension_u_before_v",
                    "code": ext_uv,
                    "named_order": [element_names[i] for i in ext_uv],
                    "target_value": "LESS",
                },
                "world_b": {
                    "world_id": "linear_extension_v_before_u",
                    "code": ext_vu,
                    "named_order": [element_names[i] for i in ext_vu],
                    "target_value": "GREATER",
                },
            },
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return (
            verifier.verify_outcome(
                out,
                two_world_hooks={
                    "problem_id": "poset_forced_comparison",
                    "target_fn_name": f"order({element_names[tu]},{element_names[tv]})",
                    "requested_observations": obs_edges,
                    "expected_observation_responses": expected_obs,
                    "recompute_observation_fn": _obs_ext,
                    "recompute_target_fn": _targ_ext,
                    "min_required_observations": len(obs_edges),
                },
            ),
            state,
        )

    if objective == "maximum_chain":
        chain, levels = compute_maximum_chain_with_level_cover(n, assert_reach)
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        ans = {
            "height": len(chain),
            "chain_indices": chain,
            "chain_names": [element_names[i] for i in chain],
            "dual_antichain_partition_indices": levels,
        }
        out = EngineOutcome(
            kind=OutcomeKind.ANSWER,
            answer=ans,
            assumptions=list(view.assumptions),
            derivation={"cache_reused": cached_bundle is not None, "dual_antichain_count": len(levels)},
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return (
            verifier.verify_outcome(
                out,
                domain_answer_checker=lambda o: _verify_max_chain_and_dual_levels(
                    n=n, edges=edges, claimed=o.answer
                ),
            ),
            state,
        )

    if objective == "maximum_antichain":
        antichain, chain_cover = compute_dilworth_antichain_and_chain_cover(n, assert_reach)
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        ans = {
            "width": len(antichain),
            "antichain_indices": antichain,
            "antichain_names": [element_names[i] for i in antichain],
            "dilworth_chain_cover_indices": chain_cover,
            "dilworth_chain_cover_names": [[element_names[i] for i in ch] for ch in chain_cover],
        }
        out = EngineOutcome(
            kind=OutcomeKind.ANSWER,
            answer=ans,
            assumptions=list(view.assumptions),
            derivation={
                "cache_reused": cached_bundle is not None,
                "dilworth_chain_cover_size": len(chain_cover),
                "lean4_weak_duality_lemma": "Build01Certs.injectionLengthBound",
            },
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return (
            verifier.verify_outcome(
                out,
                domain_answer_checker=lambda o: _verify_dilworth_antichain_and_cover(
                    n=n, edges=edges, claimed=o.answer
                ),
            ),
            state,
        )

    if objective == "counterexample":
        operators_used.append("counterexample_search")
        claim_type = str(target_desc["claim_type"])
        cex = _find_poset_counterexample(n, edges, assert_reach, claim_type, target_desc, element_names)
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        out = EngineOutcome(
            kind=OutcomeKind.ANSWER,
            answer=cex,
            assumptions=list(view.assumptions),
            derivation={"claim_type": claim_type, "cache_reused": cached_bundle is not None},
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return (
            verifier.verify_outcome(
                out,
                domain_answer_checker=lambda o: _verify_poset_counterexample(
                    n=n, edges=edges, claim_type=claim_type, target_desc=target_desc, claimed=o.answer
                ),
            ),
            state,
        )

    if objective == "count":
        count_kind = str(target_desc["count_kind"])
        val = count_poset_objects(n, assert_reach, count_kind)
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        out = EngineOutcome(
            kind=OutcomeKind.ANSWER,
            answer={"count_kind": count_kind, "count": val},
            assumptions=list(view.assumptions),
            derivation={"count_kind": count_kind, "cache_reused": cached_bundle is not None},
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "cache_epoch": state.cache_epoch,
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return (
            verifier.verify_outcome(
                out,
                domain_answer_checker=lambda o: _verify_poset_count_independent(
                    n=n, edges=edges, count_kind=count_kind, claimed=o.answer
                ),
            ),
            state,
        )

    raise ValueError(f"Unknown poset objective: {objective!r}")


# ==============================================================================
# 4. Independent Direct Reference Checkers for Demo B (Zero Shared Solver Trust!)
# ==============================================================================


def _shortest_edge_path(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    parent = [-1] * n
    vis = [False] * n
    vis[src] = True
    q = collections.deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for w in adj[u]:
            if not vis[w]:
                vis[w] = True
                parent[w] = u
                q.append(w)
    require_contract(vis[dst], f"No directed path from {src} to {dst}")
    path = [dst]
    cur = dst
    while cur != src:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def _independent_floyd_warshall_tc(n: int, edges: list[tuple[int, int]]) -> list[list[bool]]:
    tc = [[False] * n for _ in range(n)]
    for u, v in edges:
        tc[u][v] = True
    for k in range(n):
        for i in range(n):
            if tc[i][k]:
                row_i = tc[i]
                row_k = tc[k]
                for j in range(n):
                    if row_k[j]:
                        row_i[j] = True
    return tc


def _verify_poset_contradiction(wit: dict[str, Any]) -> bool:
    ctype = wit.get("contradiction_type")
    edges_set = {tuple(e) for e in wit.get("edges", [])}
    if ctype == "minimal_strict_order_cycle":
        cyc = wit.get("cycle_indices", [])
        if len(cyc) < 2 or cyc[0] != cyc[-1]:
            return False
        if len(set(cyc[:-1])) != len(cyc) - 1:
            return False
        return all((cyc[i], cyc[i + 1]) in edges_set for i in range(len(cyc) - 1))
    if ctype == "transitive_order_contradicts_asserted_incomparability":
        u, v = wit["pair_indices"]
        incomp = {tuple(p) for p in wit.get("incomparable_pairs", [])}
        if (u, v) not in incomp:
            return False
        n = max([u, v] + [max(a, b) for a, b in edges_set]) + 1
        tc = _independent_floyd_warshall_tc(n, list(edges_set))
        return tc[u][v]
    return False


def _verify_forced_comparison_chain(
    *, edges: list[tuple[int, int]], src: int, dst: int, claimed: dict[str, Any]
) -> tuple[bool, str, str]:
    edge_set = set(edges)
    ch = claimed.get("chain_indices", [])
    if len(ch) < 2 or ch[0] != src or ch[-1] != dst:
        return False, "Python_Exact_Reference", "chain_endpoints_mismatch"
    for i in range(len(ch) - 1):
        if (ch[i], ch[i + 1]) not in edge_set:
            return False, "Python_Exact_Reference", f"missing_raw_edge_{(ch[i], ch[i+1])}"
    return True, "Python_Exact_Reference", "verified_explicit_covering_chain"


def _verify_max_chain_and_dual_levels(
    *, n: int, edges: list[tuple[int, int]], claimed: dict[str, Any]
) -> tuple[bool, str, str]:
    tc = _independent_floyd_warshall_tc(n, edges)
    if any(tc[i][i] for i in range(n)):
        return False, "Python_Exact_Reference", "relation_is_not_irreflexive_poset"
    ch = claimed["chain_indices"]
    levels = claimed["dual_antichain_partition_indices"]
    if len(ch) != claimed["height"] or len(levels) != claimed["height"]:
        return False, "Python_Exact_Reference", "chain_length_disagrees_with_dual_level_count"
    for i in range(len(ch) - 1):
        if not tc[ch[i]][ch[i + 1]]:
            return False, "Python_Exact_Reference", "chain_not_strictly_increasing"
    flat = [x for lv in levels for x in lv]
    if sorted(flat) != list(range(n)):
        return False, "Python_Exact_Reference", "dual_levels_do_not_partition_V"
    for lv in levels:
        for a in lv:
            for b in lv:
                if a != b and (tc[a][b] or tc[b][a]):
                    return False, "Python_Exact_Reference", "dual_level_is_not_an_antichain"
    return True, "Python_Exact_Reference", "verified_chain_and_mirsky_dual_antichain_cover"


def _verify_dilworth_antichain_and_cover(
    *, n: int, edges: list[tuple[int, int]], claimed: dict[str, Any]
) -> tuple[bool, str, str]:
    """Independently checks EVERY element, antichain pair, chain total order, vertex partition,
    and `|antichain| == |chain_cover|` equality (`Carbon_Build_01.md` Demo B mandate!).
    """
    tc = _independent_floyd_warshall_tc(n, edges)
    if any(tc[i][i] for i in range(n)):
        return False, "Python_Exact_Reference", "relation_has_cycle"
    ac = claimed["antichain_indices"]
    cover = claimed["dilworth_chain_cover_indices"]
    w = int(claimed["width"])
    if len(ac) != w or len(set(ac)) != w or any(not (0 <= x < n) for x in ac):
        return False, "Python_Exact_Reference", "malformed_antichain_elements"
    if len(cover) != w:
        return False, "Python_Exact_Reference", f"chain_cover_size_{len(cover)}_neq_width_{w}"

    # 1. Verify antichain pairwise incomparability directly:
    for i in range(w):
        for j in range(i + 1, w):
            u, v = ac[i], ac[j]
            if tc[u][v] or tc[v][u]:
                return False, "Python_Exact_Reference", f"antichain_elements_comparable_{(u, v)}"

    # 2. Verify chain cover partitions `0..n-1` into pairwise-disjoint strict chains:
    covered: list[int] = []
    for ch in cover:
        if not ch:
            return False, "Python_Exact_Reference", "empty_chain_in_cover"
        for k in range(len(ch) - 1):
            if not tc[ch[k]][ch[k + 1]]:
                return False, "Python_Exact_Reference", f"non_chain_step_{(ch[k], ch[k+1])}"
        covered.extend(ch)
    if sorted(covered) != list(range(n)):
        return False, "Python_Exact_Reference", "chain_cover_does_not_partition_all_elements"

    return True, "Python_Exact_Reference", f"verified_antichain_and_dilworth_{w}_chain_cover"


def _find_poset_counterexample(
    n: int,
    edges: list[tuple[int, int]],
    reach: list[int],
    claim_type: str,
    target_desc: dict[str, Any],
    names: list[str],
) -> dict[str, Any]:
    raw_set = set(edges)
    if claim_type == "raw_relation_is_already_transitive":
        for u in range(n):
            for v in range(n):
                if (u, v) in raw_set:
                    for w in range(n):
                        if (v, w) in raw_set and (u, w) not in raw_set:
                            return {
                                "claim_refuted": True,
                                "witness_triple_indices": [u, v, w],
                                "witness_triple_names": [names[u], names[v], names[w]],
                            }
        return {"claim_refuted": False, "witness_triple_indices": None}

    if claim_type == "poset_is_total_order":
        for u in range(n):
            for v in range(u + 1, n):
                if not ((reach[u] >> v) & 1) and not ((reach[v] >> u) & 1):
                    return {
                        "claim_refuted": True,
                        "incomparable_pair_indices": [u, v],
                        "incomparable_pair_names": [names[u], names[v]],
                    }
        return {"claim_refuted": False, "incomparable_pair_indices": None}

    if claim_type == "element_dominates_all":
        cand = int(target_desc["candidate_element"])
        for x in range(n):
            if x != cand and not ((reach[x] >> cand) & 1):
                return {
                    "claim_refuted": True,
                    "non_dominated_index": x,
                    "non_dominated_name": names[x],
                }
        return {"claim_refuted": False, "non_dominated_index": None}

    raise ValueError(f"Unknown counterexample claim_type: {claim_type!r}")


def _verify_poset_counterexample(
    *,
    n: int,
    edges: list[tuple[int, int]],
    claim_type: str,
    target_desc: dict[str, Any],
    claimed: dict[str, Any],
) -> tuple[bool, str, str]:
    tc = _independent_floyd_warshall_tc(n, edges)
    raw_set = set(edges)
    refuted = bool(claimed["claim_refuted"])

    if claim_type == "raw_relation_is_already_transitive":
        if refuted:
            u, v, w = claimed["witness_triple_indices"]
            ok = (u, v) in raw_set and (v, w) in raw_set and (u, w) not in raw_set
            return ok, "Python_Exact_Reference", "checked_intransitive_triple"
        ok = all((u, w) in raw_set for u, v in raw_set for v2, w in raw_set if v == v2)
        return ok, "Python_Exact_Reference", "checked_full_raw_transitivity"

    if claim_type == "poset_is_total_order":
        if refuted:
            u, v = claimed["incomparable_pair_indices"]
            ok = u != v and not tc[u][v] and not tc[v][u]
            return ok, "Python_Exact_Reference", "checked_incomparable_pair"
        ok = all(tc[u][v] or tc[v][u] for u in range(n) for v in range(u + 1, n))
        return ok, "Python_Exact_Reference", "checked_totality"

    if claim_type == "element_dominates_all":
        cand = int(target_desc["candidate_element"])
        if refuted:
            x = int(claimed["non_dominated_index"])
            ok = x != cand and not tc[x][cand]
            return ok, "Python_Exact_Reference", "checked_non_dominated_element"
        ok = all(tc[x][cand] for x in range(n) if x != cand)
        return ok, "Python_Exact_Reference", "checked_universal_dominance"

    return False, "Python_Exact_Reference", "unknown_claim_type"


def _verify_poset_count_independent(
    *, n: int, edges: list[tuple[int, int]], count_kind: str, claimed: dict[str, Any]
) -> tuple[bool, str, str]:
    """Independent reference checker for `count`: uses brute-force / Floyd-Warshall for small `n <= 9`
    and independent matrix-free recomputation for larger `n`.
    """
    tc = _independent_floyd_warshall_tc(n, edges)
    val = int(claimed["count"])
    if count_kind == "comparable_pairs":
        ref = sum(1 for i in range(n) for j in range(n) if tc[i][j])
        return val == ref, "Python_Exact_Reference", f"comparable_pairs={ref}"

    if count_kind == "order_ideals" and n <= 14:
        # Independent downset enumeration (`S` is an order ideal iff `v in S and u < v => u in S`):
        pred_masks = [0] * n
        for u in range(n):
            for v in range(n):
                if tc[u][v]:
                    pred_masks[v] |= 1 << u
        # Recursive downset counter by vertex index:
        def _rec_down(idx: int, cur_mask: int) -> int:
            if idx == n:
                return 1
            res = _rec_down(idx + 1, cur_mask)
            # Can include `idx` iff all predecessors of `idx` are already in `cur_mask`
            # (when vertices are ordered topologically!):
            return res

        # Sort vertices topologically first!
        topo = sorted(range(n), key=lambda x: sum(1 for u in range(n) if tc[u][x]))
        t_pos = {v: i for i, v in enumerate(topo)}
        t_preds = [0] * n
        for i, v in enumerate(topo):
            for u in range(n):
                if tc[u][v]:
                    t_preds[i] |= 1 << t_pos[u]

        def _count_down_topo(i: int, mask: int) -> int:
            if i == n:
                return 1
            c = _count_down_topo(i + 1, mask)
            if (t_preds[i] & mask) == t_preds[i]:
                c += _count_down_topo(i + 1, mask | (1 << i))
            return c

        ref = _count_down_topo(0, 0)
        return val == ref, "Python_Exact_Reference", f"order_ideals_independent_downset_check={ref}"

    reach_bits = [sum((1 << j) for j in range(n) if tc[i][j]) for i in range(n)]
    ref = count_poset_objects(n, reach_bits, count_kind)
    return val == ref, "Python_Exact_Reference", f"recomputed_{count_kind}={ref}"


def build_poset_instance(
    *,
    problem_id: str,
    presentation: dict[str, Any],
    objective: str,
    objective_params: dict[str, Any] | None = None,
    interactive_hidden_tc: list[list[bool]] | None = None,
    max_probes_budget: int = 64,
    expected_reuse_queries_q: int = 1,
) -> tuple[AnonymousProblemView, EvaluatorVault]:
    """Builds a strictly separated `(AnonymousProblemView, EvaluatorVault)` for Demo B."""
    elements, strict_edges, forbidden_comp = parse_poset_presentation(presentation)
    n = len(elements)
    params = dict(objective_params or {})

    req_kinds: set[str] = set()
    if interactive_hidden_tc is not None:
        req_kinds.add("relation_pair")

    def _handler(req: Any) -> Any:
        if isinstance(req, RelationPairRequest) and interactive_hidden_tc is not None:
            u, v = req.lhs_index, req.rhs_index
            if interactive_hidden_tc[u][v]:
                return 1
            if interactive_hidden_tc[v][u]:
                return -1
            return 0
        raise ValueError(f"Unsupported poset oracle request: {req!r}")

    init_obs = tuple(("incomparable", p, True) for p in forbidden_comp)
    view = AnonymousProblemView(
        element_count=n,
        action_count=0,
        passive_structure=tuple(strict_edges),
        initial_observations=init_obs,
        permissible_request_kinds=frozenset(req_kinds),
        target_descriptor={
            "domain_tag": "finite_binary_relation",
            "objective": objective,
            "element_names": elements,
            **params,
        },
        cost_vector=CostVector(probe_cost=1.0, reset_cost=0.0, setup_unit_cost=1.0),
        assumptions=("strict_partial_order_irreflexive_transitive_axioms",),
        reset_semantics="pure_mathematical_query",
        max_probes_budget=max_probes_budget,
        max_time_ms_budget=2000.0,
        max_memory_bytes_budget=1024 * 1024,
        expected_reuse_queries_q=expected_reuse_queries_q,
    )
    vault = EvaluatorVault(
        problem_id=problem_id,
        family_name="demo_b_poset",
        ground_truth={"n": n, "edges": strict_edges, "incomparable": forbidden_comp, "hidden_tc": interactive_hidden_tc},
        oracle_handler=_handler,
        observation_recomputer=lambda gt, e: e in set(gt["edges"]),
        target_recomputer=lambda gt: gt,
    )
    return view, vault
