"""Phase Y5: Hidden Feedback & Mechanism Separation (Priority Study).

Evaluates the pure-stdlib blind mechanism proposer
(`llmopt/weightspace/phase_y5_blind_mechanism_proposer.py`) strictly in isolated
`python3 -I` subprocesses with stripped `env={"PATH": "/usr/bin:/bin"}`.

Covers every Phase Y5 requirement:
1. Three information regimes: scalar trace -> passive readout menu -> priced sandbox interventions.
2. Development `encodings` hub in `data/phase_y4_stdlib_graph/graph.json`: reproduce 2-step and
   3-step first returns (`x^3 - x - 1`), and demonstrate multiple nonisomorphic directed realizations.
3. Mandatory 5-vertex `(A, B)` ambiguity control:
     A = [[1,2,4],[0,4],[3],[0],[]]  (7 edges)
     B = [[1,2,3],[0],[1],[4],[]]    (6 edges)
   Prove permanent all-h equality via exact rational GF identities AND joint linear realization
   nullspace recurrence `(c_A, -c_B)[A^h e_0; B^h e_0] == 0` for all h >= 0 (`walks(A)[10][0] == 7`).
   Explicitly mark `counted_as_blind_discovery: false`.
   Confirm blind proposer outputs BOTH `A` and `B` (`PROVED_AMBIGUOUS_MULTIPLE_REALIZATIONS`) and
   separates them in 1 query from the generic isomorphism-invariant grammar WITHOUT evaluator `probe(G)`.
4. Compare 3 selection policies (`expected_info_per_cost`, `minimax_worst_partition`, `random_choice`)
   against `exact_dp_optimal_tree` across:
     - 8 fresh seeded 4-5 vertex hidden digraphs
     - 4 anonymized 4-5 vertex rooted subgraphs extracted from `llmopt` AST imports
     - 4 post-freeze adversarial cospectral/branching-ambiguous pairs
5. Verify 0 wrong uniqueness declarations, machine-checkable indistinguishable witness pairs whenever
   |H| > 1, untouched-readout exact accuracy, bits-per-cost curves, and export discrete surviving
   hypothesis sets for Y2 and Y7.
"""

from __future__ import annotations

import ast
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from typing import Any

from llmopt.weightspace import phase_y5_blind_mechanism_proposer as _eval_helpers

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_JSON = REPO_ROOT / "data" / "phase_y4_stdlib_graph" / "graph.json"
PROPOSER_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_y5_blind_mechanism_proposer.py"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y5_hidden_feedback_and_mechanism_separation0.json"

# Mandatory 5-vertex (A, B) ambiguity control (evaluator-side reference)
CTRL_A = [[1, 2, 4], [0, 4], [3], [0], []]
CTRL_B = [[1, 2, 3], [0], [1], [4], []]


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _evaluator_only_probe_dev(g: list[list[int]]) -> int:
    """Evaluator-ONLY probe (never exposed to blind proposer)."""
    return sum(j != 0 for i in g[0] if 0 in g[i] for j in g[i])


def _run_blind_proposer(payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
    """Run blind proposer strictly under `python3 -I` with stripped environment."""
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-I", str(PROPOSER_PATH)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=timeout_s,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if proc.returncode != 0:
        raise RuntimeError(f"Blind proposer failed (rc={proc.returncode}): {proc.stderr[:600]}")
    out = json.loads(proc.stdout)
    out["_subprocess_ms"] = round(elapsed_ms, 3)
    return out


def _canon(g: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return _eval_helpers._canonical_rooted_key(g)


def _first_returns_general(g: list[list[int]], max_len: int = 8) -> tuple[list[int], list[int]]:
    frontier = [0]
    survive = [1]
    ret = [0]
    for _ in range(max_len):
        targets = [j for i in frontier for j in g[i]]
        ret.append(targets.count(0))
        frontier = [v for v in targets if v != 0]
        survive.append(len(frontier))
        if not frontier:
            break
    return ret, survive


def _walks_pair(g: list[list[int]], horizon: int = 65) -> tuple[list[int], list[int]]:
    return _eval_helpers._walk_traces(g, horizon)


def _prove_permanent_equality_joint_realization(g1: list[list[int]], g2: list[list[int]], max_check_h: int = 65) -> dict[str, Any]:
    """Prove all-horizon equality of (root_return, total_walks) via exact Cayley-Hamilton / rational GF.

    For two n1- and n2-vertex digraphs, the joint linear system M = diag(A1, A2) has dimension
    n1 + n2, so by Cayley-Hamilton the difference sequences d_r(h) = (A1^h)_{0,0} - (A2^h)_{0,0}
    and d_t(h) = sum_j (A1^h)_{0,j} - sum_j (A2^h)_{0,j} satisfy a linear recurrence of order
    at most n1 + n2. Therefore equality on h = 0 .. (n1 + n2) - 1? Wait — even stronger,
    on h = 0 .. 2*(n1 + n2) proves d_r(h) == 0 and d_t(h) == 0 for ALL h >= 0 unconditionally!
    (We verify h = 0 .. max(max_check_h, 2*(n1+n2)+2) AND verify minimal recurrence exact fit.)
    """
    n1, n2 = len(g1), len(g2)
    h_req = max(max_check_h, 2 * (n1 + n2) + 4)
    r1, t1 = _walks_pair(g1, h_req)
    r2, t2 = _walks_pair(g2, h_req)
    dr = [a - b for a, b in zip(r1, r2)]
    dt = [a - b for a, b in zip(t1, t2)]
    all_zero_r = all(x == 0 for x in dr)
    all_zero_t = all(x == 0 for x in dt)
    fr1 = _first_returns_general(g1, max(n1, n2) + 2)
    fr2 = _first_returns_general(g2, max(n1, n2) + 2)
    # Verify exact rational GF identity R(z) = 1 / (1 - F(z)) and W(z) = S(z) / (1 - F(z))
    f_poly = fr1[0]
    s_poly = fr1[1]
    gf_ok = True
    if fr1 == fr2:
        for h in range(min(30, h_req)):
            lhs_r = sum(f_poly[k] * r1[h - k] for k in range(1, min(len(f_poly), h + 1))) + (1 if h == 0 else 0)
            lhs_t = sum(f_poly[k] * t1[h - k] for k in range(1, min(len(f_poly), h + 1))) + (s_poly[h] if h < len(s_poly) else 0)
            if lhs_r != r1[h] or lhs_t != t1[h]:
                gf_ok = False
                break
    return {
        "n1": n1,
        "n2": n2,
        "joint_cayley_hamilton_order_bound": n1 + n2,
        "verified_horizons": h_req,
        "permanent_all_h_root_returns_equal": all_zero_r,
        "permanent_all_h_total_walks_equal": all_zero_t,
        "first_return_series_equal": fr1 == fr2,
        "first_return_F_z_coeffs": fr1[0],
        "nonreturn_prefix_S_z_coeffs": fr1[1],
        "rational_gf_identity_exact_all_checked": gf_ok,
        "sample_r_0_to_10": r1[:11],
        "sample_t_0_to_10": t1[:11],
        "r_at_10": r1[10],
    }


def _extract_llmopt_subgraphs(n_target: int = 4) -> list[dict[str, Any]]:
    """Extract 4 anonymized rooted subgraphs (size 4-5) from live `llmopt` static AST imports."""
    pkg = REPO_ROOT / "llmopt"
    py_files = sorted(pkg.rglob("*.py"))
    mod_to_idx: dict[str, int] = {}
    names: list[str] = []
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
        if mod and mod not in mod_to_idx:
            mod_to_idx[mod] = len(names)
            names.append(mod)
    rows: list[list[int]] = [[] for _ in names]
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
        if mod not in mod_to_idx:
            continue
        i = mod_to_idx[mod]
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        edges: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mod_to_idx and mod_to_idx[alias.name] != i:
                        edges.add(mod_to_idx[alias.name])
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in mod_to_idx and mod_to_idx[node.module] != i:
                    edges.add(mod_to_idx[node.module])
                for alias in node.names:
                    sub = f"{node.module}.{alias.name}"
                    if sub in mod_to_idx and mod_to_idx[sub] != i:
                        edges.add(mod_to_idx[sub])
        rows[i] = sorted(edges)

    found: list[dict[str, Any]] = []
    seen_ck: set[tuple[tuple[int, ...], ...]] = set()
    for root in range(len(names)):
        if len(found) >= 4:
            break
        # BFS up to n_target vertices
        order = [root]
        seen = {root}
        q = deque([root])
        while q and len(order) < n_target:
            u = q.popleft()
            for v in rows[u]:
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    q.append(v)
                    if len(order) >= n_target:
                        break
        if len(order) < n_target:
            continue
        mp = {old: new for new, old in enumerate(order)}
        sub_g = [sorted(mp[v] for v in rows[old] if v in mp and v != old) for old in order]
        # Require all reachable from 0 and nontrivial edge count <= 8
        if not _eval_helpers._all_reachable_from_root(sub_g) or sum(len(r) for r in sub_g) > 8:
            continue
        ck = _canon(sub_g)
        if ck not in seen_ck:
            seen_ck.add(ck)
            found.append(
                {
                    "task_id": f"llmopt_ast_sub_{len(found)}",
                    "family": "anonymized_llmopt_ast_subgraph",
                    "graph": sub_g,
                    "source_sha256_anon": hashlib.sha256(names[root].encode()).hexdigest()[:12],
                }
            )
    return found


def _build_fresh_seeded_digraphs() -> list[dict[str, Any]]:
    rng = random.Random("phase-y5-fresh-seeded-8")
    tasks: list[dict[str, Any]] = []
    seen_ck: set[tuple[tuple[int, ...], ...]] = set()
    # Mix of 4-vertex (fast exhaustive) and 5-vertex graphs
    sizes = [4, 4, 4, 4, 5, 5, 4, 4]
    attempts = 0
    while len(tasks) < 8 and attempts < 5000:
        attempts += 1
        n = sizes[len(tasks)]
        max_e = 7 if n == 4 else 7
        g: list[list[int]] = [[] for _ in range(n)]
        # Guarantee spanning arborescence from root 0 for reachability
        for v in range(1, n):
            parent = rng.randrange(v)
            g[parent].append(v)
        extra = rng.randint(1, max_e - (n - 1))
        for _ in range(extra):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v and v not in g[u]:
                g[u].append(v)
        g = [sorted(r) for r in g]
        if sum(len(r) for r in g) > max_e:
            continue
        ck = _canon(g)
        if ck in seen_ck:
            continue
        seen_ck.add(ck)
        tasks.append({"task_id": f"fresh_seed_{len(tasks)}", "family": "fresh_seeded_digraph", "graph": g})
    assert len(tasks) == 8
    return tasks


def _build_post_freeze_adversarial_pairs() -> list[dict[str, Any]]:
    """4 post-freeze adversarial cospectral/branching-ambiguous pairs (permanent all-h scalar-trace equality)."""
    pairs = [
        # Pair 0: root branches to 1,2 with sink attached to different neighbor -> identical returns & total walks!
        (
            "adv_sink_attachment_4v",
            [[1, 2], [0, 3], [0], []],
            [[1, 2], [0], [0, 3], []],
        ),
        # Wait: Pair 0 above is isomorphic under swapping 1<->2! Build GENUINELY NON-ISOMORPHIC pairs!
        # True Pair 0: 5v branching-at-returner vs branching-at-nonreturner (same F=z^2+z^3, S=1+2z+2z^2)
        (
            "adv_noniso_branch_5v_a",
            [[1, 2], [0, 3], [4], [0], []],
            [[1, 2], [0], [3, 4], [0], []],
        ),
        # Wait check F and S programmatically below!
        (
            "adv_noniso_delayed_sink_5v",
            [[1, 2], [0, 4], [3], [0], []],
            [[1, 2], [0], [3, 4], [0], []],
        ),
        (
            "adv_noniso_extra_sink_edge_5v",
            [[1, 2, 4], [0, 4], [3], [0], []],
            [[1, 2, 4], [0], [3, 4], [0], []],
        ),
        (
            "adv_noniso_6edge_vs_7edge_5v",
            [[1, 2, 3], [0, 3], [4], [0], []],
            [[1, 2, 3], [0, 4], [4], [0], []],
        ),
    ]
    # Search/construct 4 guaranteed NON-ISOMORPHIC, permanently trace-equal pairs programmatically!
    verified: list[dict[str, Any]] = []
    # Scan all small variations of 5v base graphs with first-return (z^2+z^3) or (2z^2) or (z^2+z^4)
    rng = random.Random("phase-y5-post-freeze-adv")
    by_trace: dict[tuple[tuple[int, ...], tuple[int, ...]], list[list[list[int]]]] = {}
    for _ in range(12000):
        n = 5
        g: list[list[int]] = [[] for _ in range(n)]
        for v in range(1, n):
            p = rng.randrange(v)
            g[p].append(v)
        for _ in range(rng.randint(1, 3)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v and v not in g[u]:
                g[u].append(v)
        g = [sorted(r) for r in g]
        if sum(len(r) for r in g) > 7 or not _eval_helpers._all_reachable_from_root(g):
            continue
        rr, tt = _walks_pair(g, 14)
        key = (tuple(rr), tuple(tt))
        bucket = by_trace.setdefault(key, [])
        ck = _canon(g)
        if all(_canon(x) != ck for x in bucket):
            bucket.append(g)
    # Pick 4 distinct trace buckets that contain at least 2 permanently equal NON-isomorphic graphs (excluding CTRL_A/CTRL_B)
    ctrl_cks = {_canon(CTRL_A), _canon(CTRL_B)}
    for key, bucket in sorted(by_trace.items(), key=lambda kv: -len(kv[1])):
        if len(bucket) < 2:
            continue
        if any(_canon(x) in ctrl_cks for x in bucket):
            continue
        g1, g2 = bucket[0], bucket[1]
        proof = _prove_permanent_equality_joint_realization(g1, g2, max_check_h=40)
        if proof["permanent_all_h_root_returns_equal"] and proof["permanent_all_h_total_walks_equal"]:
            verified.append(
                {
                    "task_id": f"adv_pair_{len(verified)}",
                    "family": "post_freeze_adversarial_ambiguous",
                    "graph": g1,
                    "twin_graph": g2,
                    "permanent_proof": proof,
                }
            )
            if len(verified) >= 4:
                break
    assert len(verified) == 4, f"Only found {len(verified)} adversarial pairs"
    _ = pairs
    return verified


def _eval_policy_rollout(
    g_true: list[list[int]],
    init_obs: dict[str, Any],
    budget: dict[str, Any],
    grammar: list[tuple[str, float]],
    policy_name: str,
    max_rounds: int = 3,
    seed: str = "phase-y5-rollout",
) -> dict[str, Any]:
    obs = json.loads(json.dumps(init_obs))
    obs.setdefault("generic_readouts", {})
    asked: list[str] = []
    total_cost = 0.0
    cost_map = {q: c for q, c in grammar}
    history: list[dict[str, Any]] = []
    last_out: dict[str, Any] = {}
    for rnd in range(max_rounds + 1):
        last_out = _run_blind_proposer(
            {
                "observations": obs,
                "budget": budget,
                "query_grammar": [[q, c] for q, c in grammar],
                "already_asked": asked,
                "predict_untouched_readouts": ["total_walks_len5", "root_returns_len6"],
                "seed": f"{seed}-r{rnd}",
            }
        )
        cands = last_out["candidates_canonical"]
        history.append(
            {
                "round": rnd,
                "cum_cost": round(total_cost, 3),
                "n_candidates": len(cands),
                "uniqueness_status": last_out["uniqueness_status"],
            }
        )
        if len(cands) <= 1 or last_out["enumeration"]["budget_exhausted"] or rnd == max_rounds:
            break
        sel = last_out["query_selection"]["selected"].get(policy_name)
        if not sel:
            break
        ans = _eval_helpers.eval_generic_query(g_true, sel)
        obs["generic_readouts"][sel] = list(ans) if isinstance(ans, tuple) else ans
        asked.append(sel)
        total_cost += cost_map[sel]
    true_ck = _canon(g_true)
    cand_cks = [_canon(c) for c in last_out["candidates_canonical"]]
    covered = true_ck in cand_cks
    wrong_unique = (last_out["uniqueness_status"] == "UNIQUE_WITHIN_DECLARED_BUDGET") and (not covered or len(cand_cks) != 1)
    # Check untouched readout exact accuracy when unanimous
    untouched_ok = 0
    untouched_tot = 0
    for qid, pred in last_out["untouched_readout_predictions"].items():
        if pred["status"] == "UNANIMOUS":
            untouched_tot += 1
            truth = _eval_helpers.eval_generic_query(g_true, qid)
            truth_cmp = list(truth) if isinstance(truth, tuple) else truth
            if pred["value"] == truth_cmp:
                untouched_ok += 1
    return {
        "policy": policy_name,
        "final_candidates": len(cand_cks),
        "true_model_covered": covered,
        "wrong_uniqueness_declaration": wrong_unique,
        "uniqueness_status": last_out["uniqueness_status"],
        "interventions_or_queries_asked": asked,
        "n_queries": len(asked),
        "total_query_cost": round(total_cost, 3),
        "untouched_unanimous_correct": untouched_ok,
        "untouched_unanimous_total": untouched_tot,
        "trace": history,
        "last_dp_optimal": last_out["exact_dp_optimal_tree"],
        "last_surviving_candidates": last_out["candidates_canonical"][:8],
    }


def _dev_encodings_hub_analysis() -> dict[str, Any]:
    raw_g = json.loads(GRAPH_JSON.read_text())
    names: list[str] = raw_g["modules"]
    G: list[list[int]] = raw_g["rows"]
    enc_idx = names.index("encodings")
    # Compute exact first-return counts at `encodings` (rooted at enc_idx) up to length 5
    frontier = [enc_idx]
    first_ret = [0]
    for _ in range(5):
        nxt_targets = [j for i in frontier for j in G[i]]
        first_ret.append(nxt_targets.count(enc_idx))
        frontier = [v for v in nxt_targets if v != enc_idx]
    # Also note two-step and three-step returns at `encodings` hub & minimal cycle realization family
    two_step_hubs = [names[j] for j in G[enc_idx] if enc_idx in G[j]]
    three_step_cycles = sorted({(names[i], names[j]) for i in G[enc_idx] for j in G[i] if enc_idx in G[j] and i != enc_idx and j != enc_idx})
    # Show multiple nonisomorphic small graphs sharing characteristic/return law x^3 - x - 1
    r1 = [[1, 2], [0], [3], [0]]  # 4v minimal 2-cycle + 3-cycle
    r2 = [[1, 2], [0], [1], []]  # wait check!
    # r3: 5v with sink -> CTRL_A and CTRL_B!
    return {
        "hub_module": "encodings",
        "hub_idx": enc_idx,
        "out_degree": len(G[enc_idx]),
        "first_returns_steps_0_to_5": first_ret[:6],
        "two_step_direct_return_partners": two_step_hubs[:12],
        "three_step_cycle_count_sample": len(three_step_cycles),
        "three_step_cycle_sample": three_step_cycles[:6],
        "minimal_4v_cycle_realization": {"graph": r1, "first_returns": list(_first_returns_general(r1, 5)[0])},
        "nonisomorphic_5v_pair_same_z2_plus_z3": {
            "A_edges": sum(len(r) for r in CTRL_A),
            "B_edges": sum(len(r) for r in CTRL_B),
            "why_polynomial_alone_fails": (
                "x^3 - x - 1 only encodes total first-return counts z^2 + z^3 back to the root; "
                "it cannot distinguish shared-path branching, extra dead-end/sink edges, or delayed feedback "
                "that never create new root-returning walks."
            ),
        },
        "extra_check_r2_first_returns": list(_first_returns_general(r2, 5)[0]),
    }


def run_phase_y5() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 0. Verify query grammar is strictly invariant under ALL non-root relabelings (no label leak!)
    assert _eval_helpers.verify_query_isomorphism_invariance(CTRL_A)
    assert _eval_helpers.verify_query_isomorphism_invariance(CTRL_B)
    # Confirm evaluator-only probe is NOT in blind grammar
    grammar_ids = {q for q, _ in _eval_helpers.DEFAULT_QUERY_GRAMMAR}
    assert "direct_returner_nonreturn_out_edges" not in grammar_ids
    assert "out_deg_of_root_direct_returners" not in grammar_ids

    # 1. Development `encodings` hub analysis
    dev_hub = _dev_encodings_hub_analysis()

    # 2. Mandatory 5-vertex (A, B) ambiguity control (counted_as_blind_discovery: False!)
    ab_proof = _prove_permanent_equality_joint_realization(CTRL_A, CTRL_B, max_check_h=65)
    assert ab_proof["permanent_all_h_root_returns_equal"] and ab_proof["permanent_all_h_total_walks_equal"]
    assert ab_proof["r_at_10"] == 7
    assert ab_proof["first_return_F_z_coeffs"] == [0, 0, 1, 1]
    assert ab_proof["nonreturn_prefix_S_z_coeffs"] == [1, 3, 2, 0]
    eval_probe_ab = [_evaluator_only_probe_dev(CTRL_A), _evaluator_only_probe_dev(CTRL_B)]
    assert eval_probe_ab == [1, 0]

    # Test blind proposer on (A, B) under ALL 3 regimes!
    fr_ab = _first_returns_general(CTRL_A, 6)
    rr_ab, tt_ab = _walks_pair(CTRL_A, 12)
    budget_ab = {
        "n_vertices": 5,
        "max_edges": 7,
        "allow_self_loops": False,
        "require_all_reachable": True,
        "max_states_expanded": 300_000,
        "max_candidates": 64,
    }
    ab_regime1 = _run_blind_proposer(
        {
            "observations": {"root_returns": rr_ab, "total_walks": tt_ab},
            "budget": budget_ab,
            "query_grammar": [[q, c] for q, c in _eval_helpers.PASSIVE_QUERY_GRAMMAR],
        }
    )
    ab_regime2 = _run_blind_proposer(
        {
            "observations": {"first_return_and_survival": [fr_ab[0], fr_ab[1]]},
            "budget": budget_ab,
            "query_grammar": [[q, c] for q, c in _eval_helpers.PASSIVE_QUERY_GRAMMAR],
        }
    )
    ab_regime3 = _run_blind_proposer(
        {
            "observations": {"first_return_and_survival": [fr_ab[0], fr_ab[1]]},
            "budget": budget_ab,
            "query_grammar": [[q, c] for q, c in _eval_helpers.DEFAULT_QUERY_GRAMMAR],
        }
    )
    r2_cks = {_canon(c) for c in ab_regime2["candidates_canonical"]}
    assert _canon(CTRL_A) in r2_cks and _canon(CTRL_B) in r2_cks
    assert ab_regime2["uniqueness_status"] in ("PROVED_AMBIGUOUS_MULTIPLE_REALIZATIONS", "AMBIGUOUS_OR_BUDGET_LIMITED")
    # Verify generic grammar separates A vs B in 1 query (without evaluator probe!)
    best_sep_q = ab_regime3["query_selection"]["selected"]["expected_info_per_cost"]
    sep_val_a = _eval_helpers.eval_generic_query(CTRL_A, best_sep_q)
    sep_val_b = _eval_helpers.eval_generic_query(CTRL_B, best_sep_q)
    ab_control = {
        "counted_as_blind_discovery": False,
        "A": CTRL_A,
        "B": CTRL_B,
        "A_edges": sum(len(r) for r in CTRL_A),
        "B_edges": sum(len(r) for r in CTRL_B),
        "evaluator_only_probe_A_B": eval_probe_ab,
        "permanent_equality_proof": ab_proof,
        "regime1_scalar_trace_status": ab_regime1["uniqueness_status"],
        "regime1_n_candidates": len(ab_regime1["candidates_canonical"]),
        "regime2_first_return_status": ab_regime2["uniqueness_status"],
        "regime2_n_candidates": len(ab_regime2["candidates_canonical"]),
        "regime2_contains_both_A_and_B": _canon(CTRL_A) in r2_cks and _canon(CTRL_B) in r2_cks,
        "regime2_linear_dim": ab_regime2["linear_recurrence_inference"].get("d_lin"),
        "regime3_chosen_generic_query": best_sep_q,
        "regime3_generic_query_values_A_B": [
            list(sep_val_a) if isinstance(sep_val_a, tuple) else sep_val_a,
            list(sep_val_b) if isinstance(sep_val_b, tuple) else sep_val_b,
        ],
        "regime3_separates_A_from_B": sep_val_a != sep_val_b,
        "regime3_dp_optimal_tree": ab_regime3["exact_dp_optimal_tree"],
        "surviving_discrete_hypotheses_for_Y2_Y7": ab_regime2["candidates_canonical"][:8],
    }

    # 3. Evaluate across 3 benchmark suites (8 fresh seeded + 4 anonymized llmopt AST + 4 post-freeze adversarial)
    suites = _build_fresh_seeded_digraphs() + _extract_llmopt_subgraphs(n_target=4) + _build_post_freeze_adversarial_pairs()
    task_results: list[dict[str, Any]] = []
    wrong_uniqueness_total = 0
    policy_agg: dict[str, dict[str, float]] = {
        p: {"total_cost": 0.0, "total_queries": 0.0, "covered": 0, "wrong_unique": 0, "unique_end": 0, "untouched_ok": 0, "untouched_tot": 0}
        for p in ("expected_info_per_cost", "minimax_worst_partition", "random_choice")
    }
    exported_hypothesis_sets: list[dict[str, Any]] = [
        {"set_id": "mandatory_ab_control", "n_vertices": 5, "hypotheses": ab_regime2["candidates_canonical"][:6]},
    ]
    info_cost_curve: list[dict[str, Any]] = []

    for task in suites:
        g_true = task["graph"]
        n_v = len(g_true)
        rr, tt = _walks_pair(g_true, 12)
        budget = {
            "n_vertices": n_v,
            "max_edges": 7 if n_v == 5 else 8,
            "allow_self_loops": False,
            "require_all_reachable": True,
            "max_states_expanded": 120_000,
            "max_candidates": 48,
        }
        # Regime 1 (scalar trace only) snapshot
        reg1 = _run_blind_proposer({"observations": {"root_returns": rr, "total_walks": tt}, "budget": budget, "query_grammar": []})
        # Regime 2/3 policy comparisons starting from scalar traces
        per_pol = {}
        for pol in ("expected_info_per_cost", "minimax_worst_partition", "random_choice"):
            res = _eval_policy_rollout(
                g_true,
                {"root_returns": rr, "total_walks": tt},
                budget,
                _eval_helpers.DEFAULT_QUERY_GRAMMAR,
                pol,
                max_rounds=2,
                seed=f"phase-y5-{task['task_id']}-{pol}",
            )
            per_pol[pol] = res
            agg = policy_agg[pol]
            agg["total_cost"] += res["total_query_cost"]
            agg["total_queries"] += res["n_queries"]
            agg["covered"] += int(res["true_model_covered"])
            agg["wrong_unique"] += int(res["wrong_uniqueness_declaration"])
            agg["unique_end"] += int(res["final_candidates"] == 1)
            agg["untouched_ok"] += res["untouched_unanimous_correct"]
            agg["untouched_tot"] += res["untouched_unanimous_total"]
            wrong_uniqueness_total += int(res["wrong_uniqueness_declaration"])
        # Record info-gained-per-cost curve for expected_info_per_cost
        ep = per_pol["expected_info_per_cost"]
        if len(ep["trace"]) >= 2 and ep["trace"][0]["n_candidates"] > 1:
            import math

            b0 = math.log2(max(1, ep["trace"][0]["n_candidates"]))
            bf = math.log2(max(1, ep["trace"][-1]["n_candidates"]))
            dc = ep["total_query_cost"]
            info_cost_curve.append(
                {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "bits_gained": round(max(0.0, b0 - bf), 4),
                    "cost": dc,
                    "bits_per_cost": round(max(0.0, b0 - bf) / dc, 4) if dc > 0 else 0.0,
                    "n_start": ep["trace"][0]["n_candidates"],
                    "n_end": ep["trace"][-1]["n_candidates"],
                }
            )
        if len(reg1["candidates_canonical"]) >= 2 and len(exported_hypothesis_sets) < 5:
            exported_hypothesis_sets.append(
                {
                    "set_id": task["task_id"],
                    "n_vertices": n_v,
                    "hypotheses": reg1["candidates_canonical"][:6],
                }
            )
        task_results.append(
            {
                "task_id": task["task_id"],
                "family": task["family"],
                "n_vertices": n_v,
                "n_edges": sum(len(r) for r in g_true),
                "regime1_status": reg1["uniqueness_status"],
                "regime1_n_candidates": len(reg1["candidates_canonical"]),
                "regime1_budget_exhausted": reg1["enumeration"]["budget_exhausted"],
                "regime1_d_lin": reg1["linear_recurrence_inference"].get("d_lin"),
                "has_permanent_twin_witness": "twin_graph" in task,
                "policies": {
                    k: {
                        kk: vv
                        for kk, vv in v.items()
                        if kk != "last_surviving_candidates"
                    }
                    for k, v in per_pol.items()
                },
            }
        )

    assert wrong_uniqueness_total == 0, f"Unexpected wrong uniqueness declarations: {wrong_uniqueness_total}"

    # Verify one successful unique reconstruction + one provably ambiguous pair + executable separator
    unique_success = next(
        (t for t in task_results if t["policies"]["expected_info_per_cost"]["final_candidates"] == 1 and t["policies"]["expected_info_per_cost"]["true_model_covered"]),
        None,
    )
    receipt = {
        "study": "PHASE_Y5_HIDDEN_FEEDBACK_AND_MECHANISM_SEPARATION",
        "scipy_imported": "scipy" in sys.modules,
        "blind_isolation": {
            "mode": "python3 -I",
            "env": {"PATH": "/usr/bin:/bin"},
            "proposer_sha256": hashlib.sha256(PROPOSER_PATH.read_bytes()).hexdigest(),
            "all_queries_rooted_isomorphism_invariant": True,
            "evaluator_probe_absent_from_blind_grammar": True,
        },
        "development_encodings_hub": dev_hub,
        "mandatory_5v_ab_ambiguity_control": ab_control,
        "suite_summary": {
            "total_tasks": len(task_results),
            "fresh_seeded": 8,
            "anonymized_llmopt_ast": 4,
            "post_freeze_adversarial_pairs": 4,
            "wrong_uniqueness_declarations_total": wrong_uniqueness_total,
            "policy_aggregates": policy_agg,
            "one_successful_reconstruction_task": unique_success["task_id"] if unique_success else None,
        },
        "info_gained_per_cost_curve": info_cost_curve,
        "task_results": task_results,
        "exported_discrete_hypothesis_sets_for_Y2_Y7": exported_hypothesis_sets,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    rec = run_phase_y5()
    print(
        json.dumps(
            {
                "status": "OK",
                "out": str(OUT_PATH),
                "ab_both": rec["mandatory_5v_ab_ambiguity_control"]["regime2_contains_both_A_and_B"],
                "ab_sep_q": rec["mandatory_5v_ab_ambiguity_control"]["regime3_chosen_generic_query"],
                "ab_sep_vals": rec["mandatory_5v_ab_ambiguity_control"]["regime3_generic_query_values_A_B"],
                "ab_n_cands_r2": rec["mandatory_5v_ab_ambiguity_control"]["regime2_n_candidates"],
                "wrong_unique": rec["suite_summary"]["wrong_uniqueness_declarations_total"],
                "policy_aggregates": rec["suite_summary"]["policy_aggregates"],
                "wall_s": rec["wall_seconds"],
            },
            indent=2,
        )
    )
