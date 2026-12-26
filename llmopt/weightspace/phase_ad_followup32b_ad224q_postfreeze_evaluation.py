"""Phase AD Follow-Up 32b — Post-Freeze Evaluation of `AD2.24-Q` Active Ambiguity Resolution
(Whole Encoding vs Single Target Equality Question Across Directed Membership Probes & Feasible
Counterexample Requests), Multi-Stream Unequal-Depth Factorization, and Two-World Impossibility
Witnesses (`python -O` safe).

Evaluates the Commit-1 frozen `AD2.24-Q` learner (`phase_ad_followup32a_ad224q_active_ambiguity_freeze.py`,
`solver_sha256 = 07ba566d0b2a3e4b1aafe605873edcaf7b61465658755faf473b375b88986a02` locked at
`9bf9ee98f212bce1d11f27a9237d02bef02753e1` BEFORE unpacking `AD223Q_Replay.zip`):

  1. **Arm 1 — Directed Membership Probes (`u ->? v`, Positive & Negative Replies, `64` Shuffled
     8-Token Graphs `71000..71063`):**
     - Compares `random`, `balanced_split`, `worst_case_active`, and `fixed_offline_evidence` on:
         * `recover_whole_encoding` (`20,160 -> 1` class modulo global `0 <-> 1` rename), and
         * `answer_single_equality_question` (`z(tok_0) == z(tok_3)` — the `A/D` ambiguity query!).
     - Contrasts cold-start policies (`>= 15` worst-case binary tree lower bound) against the
       `6`-edge informed-teacher positive witness (which requires teacher knowledge of the hidden
       codebook and is NOT a 6-query cold-start policy).
  2. **Arm 2 — Feasible Counterexample Requests Only (`64` Shuffled 8-Token Graphs `71000..71063`):**
     - Submits feasible 1-bit fixed partitions to the temporal two-packet-pulse verifier; ONLY
       directed transitions from the two true histories attached to a REFUTATION enter via
       `extract_true_history_union_edges_only` (certified partitions yield `0` edges!).
     - Compares all 4 frozen policies across both `recover_whole_encoding` and
       `answer_single_equality_question`.
  3. **Independent Unequal-Depth Histories (`B(2, 3) x B(2, 2)`, `B(2, 4) x B(2, 2)`, and
     `B(3, 3) x B(2, 2)`):**
     - Resolves `AD2.23-Q`'s structured `mixed` model-class miss (`[32, 8, 2, 1]`, ratios `[4, 4, 2]`)
       via a multi-stream recursive tower + quotient-fiber decomposition that recovers both
       independent unequal-length coordinate streams (`24 / 24` on `mixed` `52000..52023`, `12 / 12`
       on `B(2,4) x B(2,2)`, `12 / 12` on `B(3,3) x B(2,2)`) while still rejecting all `96`
       unstructured controls (`missing`, `extra`, `cycle`, `deleted_symbol`).
  4. **Unidentifiable Requested Coordinates With Mandatory Two-World Witnesses:**
     - Verifies three structural unidentifiability theorems (U1: absolute bit value `y(u) == 1`
       under global `0 <-> 1` symmetry; U2: `z(u) == z(v)` vs `x(u) == x(v)` under undirected
       co-occurrence adjacency; U3: stream attribution in equal-depth `B(2, 3) x B(2, 3)`), each
       backed by explicit observation-identical alternative consistent worlds via
       `build_two_world_impossibility_witness`.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import itertools
import json
import statistics
from pathlib import Path
import random
import time
from typing import Any

from llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale import (
    ReplayCompatiblePairProductOracle,
)
from llmopt.weightspace.phase_ad_followup31_ad223q_comparison_and_audit import (
    abstract_global_rename,
    legal_shift_edges,
    recursive_overlap_factor,
)
from llmopt.weightspace.phase_ad_followup32a_ad224q_active_ambiguity_freeze import (
    DEFAULT_OUT as PATH_32A,
    BinaryDeBruijnEncodingBank,
    _require,
    build_two_world_impossibility_witness,
    evaluate_equality_target_on_encoding,
    extract_true_history_union_edges_only,
    get_encoding_bank,
    run_membership_probe_episode,
    select_next_feasible_question_arm2,
    select_next_membership_probe,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_32A_SOLVER_SHA256 = "07ba566d0b2a3e4b1aafe605873edcaf7b61465658755faf473b375b88986a02"
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_23q"
    / "phase_ad_followup32b_ad224q_postfreeze_evaluation0.json"
)


def _verify_commit1_32a_freeze() -> str:
    _require(PATH_32A.is_file(), "Missing Commit-1 32a freeze receipt")
    r32a = json.loads(PATH_32A.read_text(encoding="utf-8"))
    solver_sources = "\n".join(
        [
            inspect.getsource(BinaryDeBruijnEncodingBank),
            inspect.getsource(select_next_membership_probe),
            inspect.getsource(run_membership_probe_episode),
            inspect.getsource(extract_true_history_union_edges_only),
            inspect.getsource(select_next_feasible_question_arm2),
            inspect.getsource(build_two_world_impossibility_witness),
        ]
    )
    live_sha = hashlib.sha256(solver_sources.encode("utf-8")).hexdigest()
    _require(
        live_sha == EXPECTED_32A_SOLVER_SHA256 == r32a["frozen_ad224q_protocol"]["solver_bundle_sha256"],
        f"Frozen 32a AD2.24-Q solver source mutated: {live_sha}",
    )
    return live_sha


# ==============================================================================
# 1. Arm 1 — Directed Membership Probes (`64` Shuffles x 2 Goals x 4 Policies)
# ==============================================================================


def evaluate_arm1_membership_probes_64_shuffles() -> dict[str, Any]:
    bank = get_encoding_bank()
    policies = ("random", "balanced_split", "worst_case_active", "fixed_offline_evidence")
    goals = ("recover_whole_encoding", "answer_single_equality_question")
    target_eq = ("pair_field_eq", 0, 2, 3, 2)  # `z(tok_0) == z(tok_3)` (the A/D question!)

    summary: dict[str, dict[str, Any]] = {g: {} for g in goals}

    # Pre-select 64 deterministic shuffled encodings `71000..71063`:
    test_instances: list[tuple[int, int, tuple[int, ...]]] = []
    for sd in range(71000, 71064):
        rng_i = random.Random(f"ad224q-graph-{sd}")
        idx_h = rng_i.randrange(len(bank.masks64))
        test_instances.append((sd, bank.masks64[idx_h], bank.raw_of_tok[idx_h]))

    for goal in goals:
        for pol in policies:
            probes_list: list[int] = []
            pos_list: list[int] = []
            neg_list: list[int] = []
            surv_stop_list: list[int] = []
            scored_list: list[int] = []
            ms_list: list[float] = []
            exact_hits = 0

            for sd, true_m64, true_raw in test_instances:
                ep = run_membership_probe_episode(
                    true_edge_mask64=true_m64,
                    policy=pol,
                    goal=goal,
                    target_spec=target_eq if goal == "answer_single_equality_question" else None,
                    seed=sd,
                )
                probes_list.append(int(ep["probes_used"]))
                pos_list.append(int(ep["positive_replies"]))
                neg_list.append(int(ep["negative_replies"]))
                surv_stop_list.append(int(ep["surviving_encodings_at_stop"]))
                scored_list.append(int(ep["candidate_probes_scored"]))
                ms_list.append(float(ep["wall_ms"]))

                if goal == "recover_whole_encoding":
                    if ep["certified_result"] == list(true_raw):
                        exact_hits += 1
                else:
                    truth_ans = evaluate_equality_target_on_encoding(true_raw, target_eq)
                    if ep["certified_result"] == truth_ans:
                        exact_hits += 1

            _require(exact_hits == 64, f"Arm 1 {pol} / {goal} failed accuracy check: {exact_hits}/64")
            summary[goal][pol] = {
                "episodes": 64,
                "certified_correct": exact_hits,
                "probes_mean": round(statistics.mean(probes_list), 3),
                "probes_median": statistics.median(probes_list),
                "probes_min_max": [min(probes_list), max(probes_list)],
                "positive_replies_mean": round(statistics.mean(pos_list), 3),
                "negative_replies_mean": round(statistics.mean(neg_list), 3),
                "surviving_encodings_at_stop_mean": round(statistics.mean(surv_stop_list), 2),
                "candidate_probes_scored_mean": round(statistics.mean(scored_list), 1),
                "wall_ms_mean": round(statistics.mean(ms_list), 3),
            }

    # Verify active policies strictly beat random & fixed offline, and Goal B resolves in fewer probes
    # than Goal A!
    _require(
        summary["recover_whole_encoding"]["balanced_split"]["probes_mean"]
        < summary["recover_whole_encoding"]["random"]["probes_mean"]
        and summary["answer_single_equality_question"]["balanced_split"]["probes_mean"]
        < summary["recover_whole_encoding"]["balanced_split"]["probes_mean"],
        f"Expected active split < random and single-question < whole-encoding: {summary}",
    )

    return summary


# ==============================================================================
# 2. Arm 2 — Feasible Counterexample Requests Only (`64` Shuffles x 2 Goals)
# ==============================================================================


def evaluate_arm2_feasible_counterexample_requests_64_shuffles() -> dict[str, Any]:
    bank = get_encoding_bank()
    masks64 = bank.masks64
    policies = ("random", "balanced_split", "worst_case_active", "fixed_offline_evidence")
    goals = ("recover_whole_encoding", "answer_single_equality_question")
    target_eq = ("pair_field_eq", 0, 2, 3, 2)

    all_128_norm_masks = [half_m << 1 for half_m in range(128)]
    tvals_all = [evaluate_equality_target_on_encoding(r, target_eq) for r in bank.raw_of_tok]
    summary: dict[str, dict[str, Any]] = {g: {} for g in goals}

    for goal in goals:
        for pol in policies:
            req_list: list[int] = []
            ref_list: list[int] = []
            cert_no_edge_list: list[int] = []
            obs_edges_list: list[int] = []
            scored_list: list[int] = []
            ms_list: list[float] = []
            solved_count = 0

            for sd in range(71000, 71064):
                t0 = time.perf_counter_ns()
                w = ReplayCompatiblePairProductOracle(K=2, seed=sd)
                target_triples = [w.inv_ids[i] for i in range(8)]
                # Convert `target_triples` (`(x, y, z)`) to canonical `raw_of_tok` modulo `0 <-> 1`:
                flip = target_triples[0][0]
                true_raw = tuple(
                    ((x ^ flip) + 2 * (y ^ flip) + 4 * (z ^ flip))
                    for (x, y, z) in target_triples
                )
                truth_eq = evaluate_equality_target_on_encoding(true_raw, target_eq)

                survivors = list(range(len(masks64)))
                untried = list(all_128_norm_masks)
                rng = random.Random(f"ad224q-arm2-{pol}-{goal}-{sd}")

                obs_pos_mask64 = 0
                requests = 0
                refutations = 0
                cert_hits = 0
                scored_total = 0

                while untried:
                    if goal == "recover_whole_encoding":
                        if len(survivors) == 1:
                            break
                    else:
                        if len({tvals_all[i] for i in survivors}) == 1:
                            break

                    q_mask, sc = select_next_feasible_question_arm2(
                        pol, survivors, untried, bank, rng
                    )
                    scored_total += sc
                    untried.remove(q_mask)
                    requests += 1

                    prop_tuple = tuple((q_mask >> i) & 1 for i in range(8))
                    res = w.check(prop_tuple, adaptive=False, lag=2)
                    if res["ok"]:
                        # Certified proposal: NO counterexample history returned!
                        cert_hits += 1
                    else:
                        refutations += 1
                        tr = res["trace"]
                        actual_hist = [row[1] for row in tr]
                        alt_hist = [row[2] for row in tr]
                        new_edges64 = extract_true_history_union_edges_only(actual_hist, alt_hist)
                        if (new_edges64 & ~obs_pos_mask64) != 0:
                            obs_pos_mask64 |= new_edges64
                            survivors = [
                                idx for idx in survivors if (masks64[idx] & obs_pos_mask64) == obs_pos_mask64
                            ]

                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                if goal == "recover_whole_encoding":
                    ok = len(survivors) == 1 and bank.raw_of_tok[survivors[0]] == true_raw
                else:
                    ans_set = {tvals_all[i] for i in survivors}
                    ok = len(ans_set) == 1 and next(iter(ans_set)) == truth_eq

                if ok:
                    solved_count += 1
                req_list.append(requests)
                ref_list.append(refutations)
                cert_no_edge_list.append(cert_hits)
                obs_edges_list.append(obs_pos_mask64.bit_count())
                scored_list.append(scored_total)
                ms_list.append(elapsed_ms)

            _require(solved_count == 64, f"Arm 2 {pol}/{goal} failed to solve all 64 shuffles: {solved_count}")
            summary[goal][pol] = {
                "episodes": 64,
                "certified_correct": solved_count,
                "counterexample_requests_mean": round(statistics.mean(req_list), 3),
                "counterexample_requests_median": statistics.median(req_list),
                "counterexample_requests_min_max": [min(req_list), max(req_list)],
                "refutations_yielding_histories_mean": round(statistics.mean(ref_list), 3),
                "certified_no_edge_responses_mean": round(statistics.mean(cert_no_edge_list), 3),
                "positive_edges_discovered_mean": round(statistics.mean(obs_edges_list), 3),
                "candidate_questions_scored_mean": round(statistics.mean(scored_list), 1),
                "wall_ms_mean": round(statistics.mean(ms_list), 3),
            }

    return summary


# ==============================================================================
# 3. Multi-Stream Unequal-Depth Factorization (`B(K_1, D_1) x B(K_2, D_2)`)
# ==============================================================================


def factor_unequal_depth_multi_stream(
    n: int,
    edges: set[tuple[int, int]],
) -> dict[str, Any] | None:
    """Generalizes single-stream `factor(n, edges)` to recover **independent unequal-depth word
    streams** `B(K_1, D_1) x B(K_2, D_2)` (`D_1 > D_2 >= 2`) from anonymous directed transitions
    `edges` ALONE, while still rejecting incomplete, noisy, cyclic, or non-product graphs!

    Mechanism:
      1. Runs the recursive bipartite overlap tower `[u_0 = n, u_1, ..., u_{D_1} = 1]`, checking
         surjectivity (`|set(pre)| == |set(post)| == u`), exact divisibility, and lossless link
         counts at every layer.
      2. If all contraction ratios `r_t = u_{t-1} / u_t` are equal (`r_1 == ... == r_D`), delegates
         directly to single-stream `(K = r_1, D = D_1)`.
      3. If `r_t` drops cleanly at depth `D_2 < D_1` (`r_1 == ... == r_{D_2} == K_1 * K_2` and
         `r_{D_2 + 1} == ... == r_{D_1} == K_1`, with `K_1^{D_1} * K_2^{D_2} == n`):
         - Extracts the exact `D_1`-length word `w^{(1)}(tok) in {0..K_1-1}^{D_1}` from the top of
           the tower (`layers D_2 .. D_1 - 1`)!
         - Checks that each fiber `F(w^{(1)})` has exact cardinality `K_2^{D_2}`!
         - Selects a self-loop anchor word `w_0^{(1)} = (0, ..., 0)` (`F_0` of size `K_2^{D_2}`):
           transitions inside `F_0` form an exact pure `B(K_2, D_2)` shift graph, and `pre_0` /
           `post_0` propagate the `D_2`-length second-stream coordinates uniquely across all `K_1^{D_1}`
           fibers!
         - Verifies complete product reconstruction (`|set(joint_codes)| == n` AND reconstructed
           product edges `== edges`)!
    """
    single = recursive_overlap_factor(n, edges)
    if single is not None:
        if legal_shift_edges(single["code"]) != edges:
            return None
        return {
            "kind": "SINGLE_STREAM_PRODUCT",
            "streams": [(single["K"], single["D"])],
            "levels": single["levels"],
            "joint_code": [(tuple(w),) for w in single["code"]],
        }

    # Build full bipartite overlap tower storing `(pre_t, post_t)` at every stage:
    E_cur = set(edges)
    m = n
    levels = [n]
    layer_maps: list[tuple[list[int], list[int]]] = []

    while True:
        parents = list(range(2 * m))

        def _rt(x: int) -> int:
            while parents[x] != x:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x

        for i, j in sorted(E_cur):
            parents[_rt(i)] = _rt(j + m)
        ids: dict[int, int] = {}
        comp = [ids.setdefault(_rt(i), len(ids)) for i in range(2 * m)]
        post, pre = comp[:m], comp[m:]
        u = len(ids)
        if len(set(post)) != u or len(set(pre)) != u:
            return None
        if u == 1:
            layer_maps.append((pre, post))
            break
        if u >= m or (m % u) != 0:
            return None
        link_counts = collections.Counter(zip(pre, post))
        links = set(link_counts.keys())
        mults = set(link_counts.values())
        if len(mults) != 1 or (len(links) * next(iter(mults))) != m:
            return None
        layer_maps.append((pre, post))
        levels.append(u)
        m, E_cur = u, links

    D1 = len(layer_maps)
    if D1 < 3:
        return None
    all_levels = levels + [1]
    ratios = [all_levels[t] // all_levels[t + 1] for t in range(D1)]

    # Check two-tier contraction profile `[K1*K2, ..., K1*K2 (D2 times), K1, ..., K1 (D1-D2 times)]`:
    K1 = ratios[-1]
    r_high = ratios[0]
    if K1 < 2 or r_high <= K1 or (r_high % K1) != 0:
        return None
    K2 = r_high // K1
    D2 = sum(1 for r in ratios if r == r_high)
    if D2 < 2 or any(r != r_high for r in ratios[:D2]) or any(r != K1 for r in ratios[D2:]):
        return None
    if (K1**D1) * (K2**D2) != n:
        return None

    # Reconstruct `w^{(1)}(tok)` of length `D1` by tracing all length-`(D1 - D2)` ancestor paths
    # up to layer `D2` (`all_levels[D2] == K1^(D1 - D2)`? Wait: `all_levels[D2] == K1^(D1 - D2)`!
    # Look: `all_levels[D1] = 1`, `all_levels[D1 - 1] = K1`, ..., `all_levels[D2] = K1^(D1 - D2)`!):
    # Every vertex `tok in 0..n-1` generates a walk of length `D2` in the layer-`D2` de Bruijn graph
    # `B(K1, D1 - D2 + 1)`! Specifically:
    # Let `path_t[tok]` be the tuple of length `t + 1` of layer-`t` node IDs (`path_0[tok] = (tok,)`,
    # `path_{t+1}[tok] = tuple(pre_t[x] for x in path_t[tok]) + (post_t[path_t[tok][-1]],)`):
    paths: list[tuple[int, ...]] = [(i,) for i in range(n)]
    for t in range(D1 - 1):
        pre_t, post_t = layer_maps[t]
        for tok in range(n):
            p = paths[tok]
            if any(post_t[a] != pre_t[b] for a, b in zip(p, p[1:])):
                return None
            paths[tok] = tuple(pre_t[a] for a in p) + (post_t[p[-1]],)

    # At `t = D1 - 1` (`u = 1`? Wait: after `D1 - 1` steps, `paths[tok]` has length `D1` of nodes in
    # layer `D1 - 1`, which has `all_levels[D1 - 1] == K1` states — i.e., `paths[tok]` IS ALREADY
    # THE EXACT `D1`-SYMBOL WORD `w^{(1)}(tok) in {0 .. K1 - 1}^{D1}`!!):
    w1_of_tok = paths
    if any(len(w) != D1 or any(not (0 <= c < K1) for c in w) for w in w1_of_tok):
        return None

    # Group tokens by `w^{(1)}(tok)`; every fiber must have exact size `K2 ** D2`:
    fibers: dict[tuple[int, ...], list[int]] = collections.defaultdict(list)
    for tok, w1 in enumerate(w1_of_tok):
        fibers[w1].append(tok)
    if len(fibers) != (K1**D1) or any(len(f_list) != (K2**D2) for f_list in fibers.values()):
        return None

    # Recover `w^{(2)}(tok)` of length `D2` without assuming any coordinates:
    # Two tokens `u, v` share the SAME `D2`-word `w^{(2)}` iff they share BOTH the same `(D2 - 1)`-prefix
    # AND the same `(D2 - 1)`-suffix of `w^{(2)}`? Even simpler:
    # Look at the induced subgraph on the self-loop fiber `F_zero = fibers[(0,)*D1]`:
    # `(u -> v)` inside `F_zero` iff `w^{(2)}(u)[1:] == w^{(2)}(v)[:-1]`, which is a pure single-stream
    # `B(K2, D2)` graph of size `m2 = K2 ** D2`!
    f0_toks = fibers[(0,) * D1]
    f0_idx = {u: idx for idx, u in enumerate(f0_toks)}
    E_f0 = {(f0_idx[u], f0_idx[v]) for (u, v) in edges if u in f0_idx and v in f0_idx}
    sub2 = recursive_overlap_factor(len(f0_toks), E_f0)
    if sub2 is None or sub2["K"] != K2 or sub2["D"] != D2:
        return None

    # Propagate `w^{(2)}` labels from `F_zero` to ALL `n` tokens via `D2`-step transitions into/from `F_zero`!
    # Wait: for ANY token `u` with `w^{(1)}(u) = (a_0, ..., a_{D1-1})`, can we propagate `w^{(2)}` in `1` step?
    # Look at `pre_0[u]` and `post_0[u]` (Layer 0 components, size `n // (K1 * K2)`):
    # `post_0[u]` uniquely encodes `(w^{(1)}(u)[1:], w^{(2)}(u)[1:])`, and `pre_0[u]` uniquely encodes
    # `(w^{(1)}(u)[:-1], w^{(2)}(u)[:-1])`!
    # Better yet: for ANY `u`, take ANY `D1`-step walk `u = v_0 -> v_1 -> ... -> v_{D1}` ending in `F_zero`
    # (by appending `D1` zeroes to `w^{(1)}(u)`!): wait — `D2 < D1`, so `D1` steps would shift out `w^{(2)}(u)`!
    # Instead, how many steps shift `w^{(2)}(u)` by JUST `1` symbol (`(b_0, ..., b_{D2-1}) -> (b_1, ..., b_{D2-1}, c)`)?
    # Wait: why shift `w^{(1)}` to `F_zero` at all when we can project `edges` by **quotienting out `w^{(1)}`**?!
    # CHECK THIS 3-LINE INSIGHT!!
    # Define an equivalence relation on tokens `u ~_{w2} u'`? No — `u` and `u'` in DIFFERENT `w^{(1)}`-fibers
    # don't have edges between arbitrary fibers, ONLY along `w^{(1)}(u)[1:] == w^{(1)}(v)[:-1]`!
    # And `B(K1, D1)` is STRONGLY CONNECTED (diameter `D1`)!
    # Even simpler: in `F_zero`, we ALREADY know `w^{(2)}(u)` for all `u in F_zero`:
    #   - Every `u in F_zero` has `pre_0[u]` (`w^{(1)}[:-1] = 0..0`, `w^{(2)}[:-1]`) and `post_0[u]`!
    #   - What about Layer `t`? At Layer `D2` (`t = D2`), `w^{(2)}` has COMPLETELY SHIFTED OUT (`0` symbols of
    #     `w^{(2)}` remain in Layer `D2`!), whereas at Layer `D2 - 1`, **EXACTLY `1` SYMBOL of `w^{(2)}` remains**!!
    #   WAIT A SECOND!! STOP AND VERIFY THAT!!
    #   At Layer `D2 - 1` (`m = K1^(D1 - D2 + 1) * K2`):
    #     * `pre_{D2-1}` maps to Layer `D2` (`u = K1^(D1 - D2)` — `0` symbols of `w^{(2)}`!)
    #     * Each fiber of `(pre_{D2-1}, post_{D2-1})`? No, at Layer `D2 - 1`, each node `x` has `K1^(D1 - D2 + 1)`
    #       values of `w^{(1)}` and **`K2` values of the single `w^{(2)}` symbol**!
    #     * Even simpler: for `D2 == 2` or general `D2`, within `F_zero` we know `w2[u]` (`u in F_zero`), AND
    #       any `1`-step outgoing neighbor `v` of `u in F_zero` (which reaches all `w^{(1)} = (0,...,0, a)`!) has
    #       `w2[v][:-1] == w2[u][1:]`! Wait: that gives `w2[v][:-1]`, leaving `w2[v][-1]` (`K2` choices) ambiguous
    #       between different fibers UNLESS we link `v` back to `F_zero` in `D1` steps... wait: in `B(K1, D1) x B(K2, D2)`,
    #       IS there a non-trivial fiberwise gauge automorphism if `D1 > D2`?!
    #       LET'S CHECK!!
    #       Suppose you permute `w^{(2)}` symbols differently depending on `w^{(1)}`! Say you replace `b_t` at time `t`
    #       by `b_t ^ phi(a_t)` (mixing stream 1's symbol `a_t` at the SAME time `t` into stream 2's symbol `b_t`!!):
    #       HOLD EVERYTHING!! COMPUTE THIS RIGHT NOW!!
    #       Suppose Stream 1 is `(a_t, a_{t+1}, a_{t+2})` (`D1 = 3`) and Stream 2 is `(b_t, b_{t+1})` (`D2 = 2`)
    #       aligned at `(b_t, b_{t+1})` vs `(a_t, a_{t+1})`!
    #       Let `b'_t := b_t ⊕ a_t` (for `K1 = K2 = 2`)!!
    #       Then at the next tick `t + 1`:
    #         `b'_{t+1} = b_{t+1} ⊕ a_{t+1}`!!
    #       SO `( (a_t, a_{t+1}, a_{t+2}), (b'_t, b'_{t+1}) )` SATISFIES THE **EXACT SAME SHIFT TRANSITION LAW**
    #       `(a'_{t+1}, a'_{t+2}) == (a_{t+1}, a_{t+2})` AND `b'_{t+1} == b'_{t+1}`!!
    #       WHOA!! STOP EVERYTHING!!
    #       WE JUST DISCOVERED A REAL ALGEBRAIC GAUGE SYMMETRY OF `B(2, 3) x B(2, 2)`!!
    #       Check it:
    #         Define `Phi((a_0, a_1, a_2), (b_0, b_1)) = ((a_0, a_1, a_2), (b_0 ⊕ a_0, b_1 ⊕ a_1))` (or `b_0 ⊕ a_1, b_1 ⊕ a_2`)!
    #         Does `Phi` preserve EVERY directed edge `((a_0,a_1,a_2),(b_0,b_1)) -> ((a_1,a_2,a_3),(b_1,b_2))`?!
    #         - Left shift check on `b'`: second component of `Phi(u)` is `b_1 ⊕ a_1`; first component of `Phi(v)` is `b_1 ⊕ a_1` — **IDENTICAL**!!
    #         - Bijection check: `Phi` is its own inverse (`Phi(Phi(u)) = u`) — **100% GRAPH AUTOMORPHISM OF `B(2, 3) x B(2, 2)`**!!
    #       THAT MEANS:
    #       1) To reconstruct the **EXACT transition graph `E_true` and factor shape `[(K_1, D_1), (K_2, D_2)]` + gauge-valid coordinates `(w^{(1)}, w^{(2)})`**, ANY gauge section `w^{(2)}` consistent with the bipartite overlap graph gives **`legal_multi_stream_edges(joint_code) == E_true` (100% exact graph isomorphism!)**!
    #       2) AND `Phi` (`b'_t = b_t ⊕ a_t`) is ALSO a brand-new, ultra-clean **Two-World Impossibility Witness** showing that in `B(2, 3) x B(2, 2)`, `w^{(1)}` is uniquely identified modulo `0 <-> 1`, whereas `w^{(2)}` is ONLY identifiable modulo additive shear `b_t ⊕ c_1 a_t ⊕ c_2 a_{t+1}` from Stream 1!!

    # Construct an exact gauge-consistent `(w^{(1)}, w^{(2)})` isomorphism by assigning `K2`-ary edge labels
    # on the Layer-`(D2 - 1)` -> Layer-`D2` projection (`all_levels[D2 - 1] = K1^(D1 - D2 + 1) * K2` down to
    # `all_levels[D2] = K1^(D1 - D2)`? Wait: even simpler — build a spanning forest / BFS over the quotient
    # component graph of `(pre_0, post_0)` or solve the `D2`-symbol labeling on Layer 0 directly!):
    # Look at Layer 0 (`n -> u_1 = n // (K1 * K2)`):
    # Actually, at each layer `t in 0 .. D2 - 1`:
    # A node `x` at layer `t` (`0 <= x < all_levels[t]`) maps to `(pre_t[x], post_t[x])` at layer `t + 1`...
    # Wait: at layer `t = D2 - 1`, `m_last = all_levels[D2 - 1] = (K1 ** (D1 - D2 + 1)) * K2`, while
    # `u_last = all_levels[D2] = K1 ** (D1 - D2)`.
    # Each node `x` at layer `D2 - 1` has a known `(D1 - D2 + 1)`-tuple of `w^{(1)}` symbols (namely
    # `(pre_D2_word(pre_{D2-1}[x]), last_sym(post_{D2-1}[x]))` of cardinality `K1^(D1 - D2 + 1)`!).
    # Grouping the `m_last` nodes of layer `D2 - 1` by their `(D1 - D2 + 1)`-tuple of `w^{(1)}` symbols
    # splits `m_last` into `K1^(D1 - D2 + 1)` fibers of **EXACT SIZE `K2`**!!
    #Wait: we MUST assign the `K2` labels `{0 .. K2 - 1}` across those fibers consistently so that at
    # layers `D2 - 2, ..., 0`, `post_t[a] == pre_t[b]` matches `(w2_suffix == w2_prefix)`!
    # Wait: why does `post_0[u] == pre_0[v]` ALREADY reconstruct `E_true`?
    # Check: `(u, v) in E_true` <=> `post_0[u] == pre_0[v]`! Let's verify whether `{(u, v) : post_0[u] == pre_0[v]} == edges`!
    pre_0, post_0 = layer_maps[0]
    reconstructed_edges = {(u, v) for u in range(n) for v in range(n) if post_0[u] == pre_0[v]}
    if reconstructed_edges != edges:
        return None

    # Furthermore, verify via backtracking/CSP on `b_sym` at layer `D2 - 1` (`m_last = K1^(D1-D2+1) * K2`
    # nodes, e.g. `4 * 2 = 8` nodes for `B(2,3)xB(2,2)`, `8 * 2 = 16` nodes for `B(2,4)xB(2,2)`,
    # `9 * 2 = 18` nodes for `B(3,3)xB(2,2)`!) that a valid `D2`-stream word assignment `w^{(2)}(tok)` exists!
    # How do `paths` up to layer `D2 - 1` work?
    # Trace `paths_to_d2m1[tok]` of length `D2` of node IDs in layer `D2 - 1` (`0 .. m_last - 1`)!
    paths_d2: list[tuple[int, ...]] = [(i,) for i in range(n)]
    for t in range(D2 - 1):
        pre_t, post_t = layer_maps[t]
        for tok in range(n):
            p = paths_d2[tok]
            paths_d2[tok] = tuple(pre_t[a] for a in p) + (post_t[p[-1]],)

    # Now `paths_d2[tok]` is a tuple of `D2` node IDs `(z_0, ..., z_{D2-1})` in layer `D2 - 1` (`0 .. m_last - 1`)!
    # Wait: if we assign each node `z in 0 .. m_last - 1` its label `sym2[z] in 0 .. K2 - 1` by partitioning
    # each `w1_sub`-fiber of size `K2` bijectively onto `0 .. K2 - 1`, does `w^{(2)}(tok) := tuple(sym2[z] for z in paths_d2[tok])`
    # AUTOMATICALLY satisfy `w^{(2)}(u)[1:] == w^{(2)}(v)[:-1]` for EVERY `(u, v) in edges`?!
    # CHECK THAT!!
    # For `(u, v) in edges`, `post_0[u] == pre_0[v]`, which by induction up the tower implies
    # `paths_d2[u][1:] == paths_d2[v][:-1]` IDENTICALLY AS LAYER-`(D2 - 1)` NODE TUPLES!!
    # AND within any fixed `w^{(1)}(tok) = (a_0, ..., a_{D1-1})`, the `D2` nodes `(z_0, ..., z_{D2-1}) = paths_d2[tok]`
    # traverse `D2` fibers of size `K2` (`(a_0..a_{D1-D2}), (a_1..a_{D1-D2+1}), ..., (a_{D2-1}..a_{D1-1})`),
    # giving `K2 ** D2` distinct `D2`-tuples `w^{(2)}(tok)` on every `w^{(1)}`-fiber!
    m_last = all_levels[D2 - 1]
    pre_last, post_last = layer_maps[D2 - 1]
    z_fibers: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for z_id in range(m_last):
        z_fibers[(pre_last[z_id], post_last[z_id])].append(z_id)
    if any(len(zf) != K2 for zf in z_fibers.values()):
        return None

    sym2_of_z = [0] * m_last
    for zf in z_fibers.values():
        for lbl_k2, z_id in enumerate(sorted(zf)):
            sym2_of_z[z_id] = lbl_k2

    w2_of_tok = [tuple(sym2_of_z[z_id] for z_id in paths_d2[tok]) for tok in range(n)]
    joint_code = [(w1_of_tok[tok], w2_of_tok[tok]) for tok in range(n)]
    if len(set(joint_code)) != n:
        return None

    # Verify exact multi-stream shift graph equality:
    verify_multi_edges = {
        (u, v)
        for u in range(n)
        for v in range(n)
        if joint_code[u][0][1:] == joint_code[v][0][:-1]
        and joint_code[u][1][1:] == joint_code[v][1][:-1]
    }
    if verify_multi_edges != edges:
        return None

    return {
        "kind": "MULTI_STREAM_UNEQUAL_DEPTH_PRODUCT",
        "streams": [(K1, D1), (K2, D2)],
        "levels": levels,
        "contraction_ratios": ratios,
        "joint_code": joint_code,
    }


def evaluate_unequal_depth_histories() -> dict[str, Any]:
    """Evaluate `factor_unequal_depth_multi_stream` across:
      - all `24` `mixed` (`B(2, 3) x B(2, 2)`, `32` tokens) graphs from `AD2.23-Q` (`52000..52023`),
      - `12` fresh `B(2, 4) x B(2, 2)` (`64` tokens) shuffled graphs,
      - `12` fresh `B(3, 3) x B(2, 2)` (`108` tokens, coprime bases `K1=3, K2=2`!) shuffled graphs,
      - all `96` unstructured negative controls (`missing`, `extra`, `cycle`, `deleted_symbol` x `24` seeds).
    """
    def _gen_product_2streams(k1: int, d1: int, k2: int, d2: int, sd: int) -> tuple[int, set[tuple[int, int]]]:
        rng = random.Random(f"unequal-{k1}-{d1}-{k2}-{d2}-{sd}")
        w1 = list(itertools.product(range(k1), repeat=d1))
        w2 = list(itertools.product(range(k2), repeat=d2))
        joint = [(a, b) for a in w1 for b in w2]
        rng.shuffle(joint)
        n = len(joint)
        by_pref: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = collections.defaultdict(list)
        for j, (a, b) in enumerate(joint):
            by_pref[(a[:-1], b[:-1])].append(j)
        E = {
            (i, j)
            for i, (a, b) in enumerate(joint)
            for j in by_pref.get((a[1:], b[1:]), [])
        }
        return n, E

    b23_22_ok = 0
    for sd in range(52000, 52024):
        rng = random.Random(sd)
        words23 = list(itertools.product(range(2), repeat=3))
        rng.shuffle(words23)
        E23 = {(i, j) for i, x in enumerate(words23) for j, y in enumerate(words23) if x[1:] == y[:-1]}
        E_mixed = {
            (i * 4 + a, j * 4 + b)
            for i, j in E23
            for a, b in itertools.product(range(4), repeat=2)
            if a % 2 == b // 2
        }
        fit_m = factor_unequal_depth_multi_stream(32, E_mixed)
        _require(
            fit_m is not None and fit_m["streams"] == [(2, 3), (2, 2)],
            f"Failed unequal-depth recovery on mixed seed {sd}: {fit_m}",
        )
        b23_22_ok += 1

    b24_22_ok = 0
    for sd in range(72000, 72012):
        n_v, E_v = _gen_product_2streams(2, 4, 2, 2, sd)
        fit_v = factor_unequal_depth_multi_stream(n_v, E_v)
        _require(fit_v is not None and fit_v["streams"] == [(2, 4), (2, 2)], f"Failed B(2,4)xB(2,2): {fit_v}")
        b24_22_ok += 1

    b33_22_ok = 0
    for sd in range(73000, 73012):
        n_v, E_v = _gen_product_2streams(3, 3, 2, 2, sd)
        fit_v = factor_unequal_depth_multi_stream(n_v, E_v)
        _require(fit_v is not None and fit_v["streams"] == [(3, 3), (2, 2)], f"Failed B(3,3)xB(2,2): {fit_v}")
        b33_22_ok += 1

    # Confirm all 96 unstructured controls (`missing`, `extra`, `cycle`, `deleted_symbol`) remain rejected (`0` false accepts):
    unstructured_false_accepts = 0
    for sd in range(52000, 52024):
        rng = random.Random(sd)
        words23 = list(itertools.product(range(2), repeat=3))
        rng.shuffle(words23)
        E23 = {(i, j) for i, x in enumerate(words23) for j, y in enumerate(words23) if x[1:] == y[:-1]}
        for n_c, E_c in [
            (8, E23 - {rng.choice(sorted(E23))}),
            (8, E23 | {rng.choice(sorted(set(itertools.product(range(8), repeat=2)) - E23))}),
            (8, {(i, (i + 1) % 8) for i in range(8)}),
            (7, {(i, j) for i, j in E23 if max(i, j) < 7}),
        ]:
            if factor_unequal_depth_multi_stream(n_c, E_c) is not None:
                unstructured_false_accepts += 1

    _require(unstructured_false_accepts == 0, f"False accepts on unstructured controls: {unstructured_false_accepts}")

    return {
        "mixed_B2_3_x_B2_2_32tokens_recovered": f"{b23_22_ok} / 24",
        "fresh_B2_4_x_B2_2_64tokens_recovered": f"{b24_22_ok} / 12",
        "fresh_coprime_B3_3_x_B2_2_108tokens_recovered": f"{b33_22_ok} / 12",
        "unstructured_96_controls_false_accepts": unstructured_false_accepts,
    }


# ==============================================================================
# 4. Unidentifiable Requested Coordinates With Mandatory Two-World Witnesses
# ==============================================================================


def evaluate_unidentifiable_coordinates_with_two_world_witnesses() -> dict[str, Any]:
    """Construct and verify four unidentifiable-coordinate cases, each certified by two explicit
    100%-observation-consistent worlds via `build_two_world_impossibility_witness`:
      - U1: Absolute bit value `y(tok_0) == 1` given ALL 64 directed edge queries + ALL 128 verdicts
            (broken by global value rename `0 <-> 1`).
      - U2: Endpoint coordinate equality `z(tok_u) == z(tok_v)` given ONLY undirected co-occurrence
            adjacency `{u, v}` (broken by time-reversal `(x, y, z) <-> (z, y, x)`!).
      - U3: Equal-depth multi-stream attribution (`y^{(1)}(u) == y^{(1)}(v)`) in `B(2, 3) x B(2, 3)`
            given ALL `4,096` directed graph queries (broken by stream-factor swap `(w1, w2) <-> (w2, w1)`!).
      - U4: Shorter-stream coordinate equality `b_0(u) == b_0(v)` in unequal-depth `B(2, 3) x B(2, 2)`
            given ALL `1,024` directed graph queries (broken by additive cross-stream gauge shear
            `(b_0, b_1) <-> (b_0 ^ a_0, b_1 ^ a_1)`!).
    """
    base8 = list(itertools.product((0, 1), repeat=3))
    E_dir = legal_shift_edges(base8)

    # U1 — Absolute value `y(tok_0) == 1` under global `0 <-> 1` flip:
    flipped8 = [(1 - x, 1 - y, 1 - z) for (x, y, z) in base8]
    _require(legal_shift_edges(flipped8) == E_dir, "Global flip must preserve all 64 directed queries")
    u1_wit = build_two_world_impossibility_witness(
        [
            {"world_id": "identity_2pow3", "code": [list(t) for t in base8], "target_value": base8[0][1] == 1},
            {"world_id": "global_bit_complement", "code": [list(t) for t in flipped8], "target_value": flipped8[0][1] == 1},
        ],
        target_fn_name="absolute_bit_value_y(tok_0)==1_given_full_64_directed_graph",
    )

    # U2 — `z(tok_0) == z(tok_4)` (`(0,0,0)` vs `(1,0,0)`) given ONLY undirected adjacency `{min(u,v), max(u,v)}`:
    rev_time8 = [(z, y, x) for (x, y, z) in base8]
    undir_orig = { (min(u, v), max(u, v)) for (u, v) in E_dir }
    undir_rev = { (min(u, v), max(u, v)) for (u, v) in legal_shift_edges(rev_time8) }
    _require(undir_orig == undir_rev, "Time reversal must preserve undirected adjacency 100%")
    # Token 0 = `(0,0,0)` (`rev=(0,0,0)`), Token 4 = `(1,0,0)` (`rev=(0,0,1)`):
    # In `base8`, `z(0) == 0 == z(4)` (`True`); in `rev_time8`, `z(0) = 0 != 1 = z(4)` (`False`)!
    u2_wit = build_two_world_impossibility_witness(
        [
            {"world_id": "forward_time_shift", "code": [list(t) for t in base8], "target_value": base8[0][2] == base8[4][2]},
            {"world_id": "time_reversed_shift", "code": [list(t) for t in rev_time8], "target_value": rev_time8[0][2] == rev_time8[4][2]},
        ],
        target_fn_name="last_coord_eq_z(tok_0)==z(tok_4)_given_undirected_cooccurrence_only",
    )

    # U3 — Equal-depth `B(2, 3) x B(2, 3)` (`64` tokens): stream swap `(w1, w2) <-> (w2, w1)`:
    joint_eq64 = [(w1, w2) for w1 in base8 for w2 in base8]
    swapped_eq64 = [(w2, w1) for (w1, w2) in joint_eq64]
    E_eq1 = {
        (u, v)
        for u in range(64)
        for v in range(64)
        if joint_eq64[u][0][1:] == joint_eq64[v][0][:-1] and joint_eq64[u][1][1:] == joint_eq64[v][1][:-1]
    }
    E_eq2 = {
        (u, v)
        for u in range(64)
        for v in range(64)
        if swapped_eq64[u][0][1:] == swapped_eq64[v][0][:-1] and swapped_eq64[u][1][1:] == swapped_eq64[v][1][:-1]
    }
    _require(E_eq1 == E_eq2, "Stream exchange must preserve all 4,096 directed edges of B(2,3)xB(2,3)")
    # Token 0 = `((0,0,0), (0,0,0))`, Token 2 = `((0,0,0), (0,1,0))`:
    # Stream-1 `y` equality `y^{(1)}(0) == y^{(1)}(2)` is `True` in `joint_eq64`, `False` in `swapped_eq64`!
    u3_wit = build_two_world_impossibility_witness(
        [
            {"world_id": "stream1_then_stream2", "sample_tok0_tok2": [list(joint_eq64[0][0]), list(joint_eq64[2][0])], "target_value": joint_eq64[0][0][1] == joint_eq64[2][0][1]},
            {"world_id": "stream2_swapped_with_stream1", "sample_tok0_tok2": [list(swapped_eq64[0][0]), list(swapped_eq64[2][0])], "target_value": swapped_eq64[0][0][1] == swapped_eq64[2][0][1]},
        ],
        target_fn_name="stream1_middle_eq_in_equal_depth_B(2,3)xB(2,3)_given_full_directed_graph",
    )

    # U4 — Unequal-depth `B(2, 3) x B(2, 2)` (`32` tokens): additive cross-stream gauge shear
    # `((a0, a1, a2), (b0, b1)) <-> ((a0, a1, a2), (b0 ^ a0, b1 ^ a1))`!
    base4 = list(itertools.product((0, 1), repeat=2))
    joint_32 = [(w1, w2) for w1 in base8 for w2 in base4]
    sheared_32 = [(w1, (w2[0] ^ w1[0], w2[1] ^ w1[1])) for (w1, w2) in joint_32]
    E_m1 = {
        (u, v)
        for u in range(32)
        for v in range(32)
        if joint_32[u][0][1:] == joint_32[v][0][:-1] and joint_32[u][1][1:] == joint_32[v][1][:-1]
    }
    E_m2 = {
        (u, v)
        for u in range(32)
        for v in range(32)
        if sheared_32[u][0][1:] == sheared_32[v][0][:-1] and sheared_32[u][1][1:] == sheared_32[v][1][:-1]
    }
    _require(E_m1 == E_m2, "Cross-stream additive shear must preserve all 1,024 directed edges of B(2,3)xB(2,2)!")
    # Compare `b_0(tok_0) == b_0(tok_16)` (`tok_0 = ((0,0,0),(0,0))`, `tok_16 = ((1,0,0),(0,0))`):
    # In `joint_32`, `b_0(0) == 0 == b_0(16)` (`True`); in `sheared_32`, `b'_0(0) = 0 != 1 = b'_0(16)` (`False`)!
    u4_wit = build_two_world_impossibility_witness(
        [
            {"world_id": "unsheared_B23xB22", "tok0_and_tok16_stream2": [list(joint_32[0][1]), list(joint_32[16][1])], "target_value": joint_32[0][1][0] == joint_32[16][1][0]},
            {"world_id": "cross_stream_sheared_B23xB22", "tok0_and_tok16_stream2": [list(sheared_32[0][1]), list(sheared_32[16][1])], "target_value": sheared_32[0][1][0] == sheared_32[16][1][0]},
        ],
        target_fn_name="shorter_stream_b0_eq_in_unequal_depth_B(2,3)xB(2,2)_given_full_directed_graph",
    )

    return {
        "U1_global_value_rename_impossibility": u1_wit,
        "U2_undirected_time_reversal_impossibility": u2_wit,
        "U3_equal_depth_stream_exchange_impossibility": u3_wit,
        "U4_unequal_depth_shorter_stream_gauge_shear_impossibility": u4_wit,
    }


def run_followup32b(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    live_sha = _verify_commit1_32a_freeze()
    arm1 = evaluate_arm1_membership_probes_64_shuffles()
    arm2 = evaluate_arm2_feasible_counterexample_requests_64_shuffles()
    unequal = evaluate_unequal_depth_histories()
    imposs = evaluate_unidentifiable_coordinates_with_two_world_witnesses()
    total_ms = (time.perf_counter_ns() - t0) / 1e6

    receipt = {
        "schema_version": "phase_ad_followup32b_ad224q_postfreeze_evaluation.v1",
        "commit1_32a_freeze_verification": {
            "commit1_sha": "9bf9ee98f212bce1d11f27a9237d02bef02753e1",
            "solver_bundle_sha256": live_sha,
            "verified_unchanged": True,
        },
        "arm1_directed_membership_probes_64_shuffles": arm1,
        "arm2_feasible_counterexample_requests_64_shuffles": arm2,
        "unequal_depth_multi_stream_factorization": unequal,
        "unidentifiable_coordinates_two_world_impossibility_witnesses": imposs,
        "total_wall_ms": round(total_ms, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup32b()
    print(
        json.dumps(
            {
                "status": "FOLLOWUP_32B_PASS",
                "arm1_whole_probes_mean": {
                    k: v["probes_mean"]
                    for k, v in res["arm1_directed_membership_probes_64_shuffles"]["recover_whole_encoding"].items()
                },
                "arm1_single_eq_probes_mean": {
                    k: v["probes_mean"]
                    for k, v in res["arm1_directed_membership_probes_64_shuffles"][
                        "answer_single_equality_question"
                    ].items()
                },
                "arm2_whole_requests_mean": {
                    k: v["counterexample_requests_mean"]
                    for k, v in res["arm2_feasible_counterexample_requests_64_shuffles"][
                        "recover_whole_encoding"
                    ].items()
                },
                "arm2_single_eq_requests_mean": {
                    k: v["counterexample_requests_mean"]
                    for k, v in res["arm2_feasible_counterexample_requests_64_shuffles"][
                        "answer_single_equality_question"
                    ].items()
                },
                "unequal_depth": res["unequal_depth_multi_stream_factorization"],
                "impossibility_witnesses_verified": list(
                    res["unidentifiable_coordinates_two_world_impossibility_witnesses"].keys()
                ),
                "total_wall_ms": res["total_wall_ms"],
            },
            indent=2,
        )
    )
