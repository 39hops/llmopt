"""Pure-stdlib repaired Y5 mechanism proposer for Phase Z0 (`python3 -I`).

Repairs Defect B of `phase_y5_blind_mechanism_proposer.py`:
- Omitted or `None` `query_grammar` resolves to `DEFAULT_QUERY_GRAMMAR` (`DEFAULT_FROM_MISSING`).
- Explicitly empty list `query_grammar: []` DISABLES all queries (`DISABLED_EMPTY_MENU`).
- Non-list, non-None `query_grammar` fails closed with `ValueError`.

Adds sealed pre-reveal prediction / abstention logging with SHA-256 hash so
predictions and abstentions are committed prior to evaluator reveal.
Runs strictly under `python3 -I` with stripped `env={"PATH": "/usr/bin:/bin"}`.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import itertools
import json
import math
import random
import re
import sys
from typing import Any

_RET_LEN_RE = re.compile(r"^root_returns_len(\d+)$")
_TOT_LEN_RE = re.compile(r"^total_walks_len(\d+)$")


def _bm_fp(seq: list[int], p: int = 1_000_003) -> list[int]:
    c = [1]
    b = [1]
    length = 0
    m = 1
    bb = 1
    for n, s_n in enumerate(seq):
        d = s_n % p
        for i in range(1, length + 1):
            d = (d + c[i] * (seq[n - i] % p)) % p
        if d == 0:
            m += 1
        else:
            t = list(c)
            coef = (d * pow(bb, -1, p)) % p
            if len(c) < len(b) + m:
                c.extend([0] * (len(b) + m - len(c)))
            for i, bv in enumerate(b):
                c[i + m] = (c[i + m] - coef * bv) % p
            if 2 * length <= n:
                length = n + 1 - length
                b = t
                bb = d
                m = 1
            else:
                m += 1
    return [c[length - i] % p for i in range(length)] + [1]


def _infer_integer_recurrence(seq: list[int]) -> dict[str, Any]:
    if not seq or all(x == 0 for x in seq):
        return {"order": 0, "coefficients": [], "exact_fit": True, "d_lin": 0}
    primes = [1_000_003, 1_000_033, 1_000_037]
    k = -1
    mod = 1
    res: list[int] = []
    for p in primes:
        monic = _bm_fp(seq, p)
        deg = len(monic) - 1
        if deg > len(seq) // 2:
            return {"order": None, "coefficients": [], "exact_fit": False, "d_lin": None}
        if deg < k:
            continue
        if deg > k:
            k = deg
            mod = 1
            res = [0] * k
        inv = pow(mod, -1, p)
        res = [x + mod * (((-y - x) * inv) % p) for x, y in zip(res, monic[:-1])]
        mod *= p
        coef = [x - mod if x > mod // 2 else x for x in res]
        if all(seq[i + k] == sum(c * j for c, j in zip(coef, seq[i : i + k])) for i in range(len(seq) - k)):
            return {"order": k, "coefficients": coef, "monic_poly": [-c for c in coef] + [1], "exact_fit": True, "d_lin": k}
    return {"order": None, "coefficients": [], "exact_fit": False, "d_lin": None}


def _all_reachable_from_root(g: list[list[int]]) -> bool:
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in g[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == len(g)


def _walk_traces(g: list[list[int]], horizon: int) -> tuple[list[int], list[int]]:
    n = len(g)
    x = [0] * n
    x[0] = 1
    ret = []
    tot = []
    for _ in range(horizon):
        ret.append(x[0])
        tot.append(sum(x))
        nxt = [0] * n
        for i, row in enumerate(g):
            xi = x[i]
            if xi:
                for j in row:
                    nxt[j] += xi
        x = nxt
    return ret, tot


def _first_return_and_survive(g: list[list[int]], max_len: int) -> tuple[list[int], list[int]]:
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


def _canonical_rooted_key(g: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    n = len(g)
    best: tuple[tuple[int, ...], ...] | None = None
    for perm in itertools.permutations(range(1, n)):
        mp = (0,) + perm
        inv = [0] * n
        for new_i, old_i in enumerate(mp):
            inv[old_i] = new_i
        cand = tuple(tuple(sorted(inv[v] for v in g[mp[new_i]])) for new_i in range(n))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def eval_generic_query(g: list[list[int]], qid: str) -> Any:
    n = len(g)
    if qid == "edge_count":
        return sum(len(r) for r in g)
    if qid == "out_degree_sorted":
        return tuple(sorted(len(r) for r in g))
    if qid == "in_degree_sorted":
        ind = [0] * n
        for r in g:
            for v in r:
                ind[v] += 1
        return tuple(sorted(ind))
    if qid == "root_out_degree":
        return len(g[0])
    if qid == "root_in_degree":
        return sum(1 for r in g for v in r if v == 0)
    if qid == "self_loop_count_at_root":
        return int(0 in g[0])
    if qid == "sink_count":
        return sum(1 for r in g if not r)
    if qid == "two_step_distinct_targets_from_root":
        s = set()
        for i in g[0]:
            s.update(g[i])
        return len(s)
    if qid == "max_nonroot_out_degree":
        return max((len(g[i]) for i in range(1, n)), default=0)
    if qid == "triangle_count_at_root":
        return sum(1 for i in g[0] for j in g[i] if 0 in g[j])
    if qid == "self_loop_count":
        return sum(1 for i, r in enumerate(g) if i in r)
    if qid == "two_hop_multiset_excluding_root":
        cnt = Counter(j for i in g[0] for j in g[i] if j != 0)
        return tuple(sorted(cnt.values()))
    if qid == "sink_arrival_counts_h4":
        sinks = {i for i, r in enumerate(g) if not r}
        x = [0] * n
        x[0] = 1
        out = []
        for _ in range(4):
            nxt = [0] * n
            for i, row in enumerate(g):
                xi = x[i]
                if xi:
                    for j in row:
                        nxt[j] += xi
            x = nxt
            out.append(sum(x[i] for i in sinks))
        return tuple(out)
    if qid == "intervene_uniform_start_total_walks_h4":
        x = [1] * n
        out = []
        for _ in range(5):
            out.append(sum(x))
            nxt = [0] * n
            for i, row in enumerate(g):
                xi = x[i]
                if xi:
                    for j in row:
                        nxt[j] += xi
            x = nxt
        return tuple(out)
    if qid == "intervene_delete_each_root_edge_sorted_walks_h4":
        if not g[0]:
            return ()
        vals = []
        for drop_tgt in g[0]:
            g2 = [list(r) for r in g]
            g2[0].remove(drop_tgt)
            _, tot = _walk_traces(g2, 5)
            vals.append(tot[4])
        return tuple(sorted(vals))
    if qid == "intervene_terminal_reward_sinks_only_h4":
        sinks = [int(not r) for r in g]
        v = list(sinks)
        out = [v[0]]
        for _ in range(4):
            v = [sum(v[j] for j in row) for row in g]
            out.append(v[0])
        return tuple(out)
    m_ret = _RET_LEN_RE.match(qid)
    if m_ret:
        h = int(m_ret.group(1))
        ret, _ = _walk_traces(g, h + 1)
        return ret[h]
    m_tot = _TOT_LEN_RE.match(qid)
    if m_tot:
        h = int(m_tot.group(1))
        _, tot = _walk_traces(g, h + 1)
        return tot[h]
    raise ValueError(f"Unknown generic query: {qid}")


PASSIVE_QUERY_GRAMMAR: list[tuple[str, float]] = [
    ("edge_count", 1.0),
    ("out_degree_sorted", 1.0),
    ("in_degree_sorted", 1.0),
    ("sink_count", 0.8),
    ("two_step_distinct_targets_from_root", 1.2),
    ("max_nonroot_out_degree", 1.0),
    ("triangle_count_at_root", 1.5),
    ("two_hop_multiset_excluding_root", 1.6),
    ("sink_arrival_counts_h4", 1.3),
]

INTERVENTION_QUERY_GRAMMAR: list[tuple[str, float]] = [
    ("intervene_uniform_start_total_walks_h4", 2.0),
    ("intervene_delete_each_root_edge_sorted_walks_h4", 2.5),
    ("intervene_terminal_reward_sinks_only_h4", 2.0),
]

DEFAULT_QUERY_GRAMMAR: list[tuple[str, float]] = PASSIVE_QUERY_GRAMMAR + INTERVENTION_QUERY_GRAMMAR


def resolve_query_grammar(payload: dict[str, Any]) -> tuple[list[tuple[str, float]], str]:
    """Distinguish omitted/None (defaults) from explicitly empty [] (disabled)."""
    if "query_grammar" not in payload or payload["query_grammar"] is None:
        return list(DEFAULT_QUERY_GRAMMAR), "DEFAULT_FROM_MISSING"
    raw = payload["query_grammar"]
    if not isinstance(raw, list):
        raise ValueError(f"query_grammar must be omitted, None, or list; got {type(raw).__name__}")
    if len(raw) == 0:
        return [], "DISABLED_EMPTY_MENU"
    parsed: list[tuple[str, float]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"query_grammar[{idx}] must be [qid, cost]")
        qid, cost = item
        if not isinstance(qid, str) or not qid:
            raise ValueError(f"query_grammar[{idx}] qid must be non-empty str")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or float(cost) < 0.0:
            raise ValueError(f"query_grammar[{idx}] cost must be finite non-negative number")
        parsed.append((qid, float(cost)))
    return parsed, "EXPLICIT_MENU"


def _enumerate_candidates(
    *,
    n_vertices: int,
    max_edges: int,
    allow_self_loops: bool,
    require_all_reachable: bool,
    obs: dict[str, Any],
    max_states_expanded: int,
    max_candidates: int,
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    ret_obs = obs.get("root_returns")
    tot_obs = obs.get("total_walks")
    fr_obs = obs.get("first_return_and_survival")
    extra_obs = obs.get("generic_readouts", {})
    exact_root_out = None
    root_self_loop = None
    if fr_obs is not None:
        fr_ret, fr_surv = fr_obs
        if len(fr_ret) >= 2 and len(fr_surv) >= 2:
            root_self_loop = fr_ret[1] == 1
            exact_root_out = fr_ret[1] + fr_surv[1]
    elif tot_obs is not None and len(tot_obs) >= 2:
        exact_root_out = tot_obs[1]
    if ret_obs is not None and len(ret_obs) >= 2:
        root_self_loop = ret_obs[1] == 1

    g: list[list[int]] = [[] for _ in range(n_vertices)]
    seen_canon: set[tuple[tuple[int, ...], ...]] = set()
    candidates: list[list[list[int]]] = []
    expanded = 0
    budget_hit = False

    def _matches_obs(graph: list[list[int]]) -> bool:
        if require_all_reachable and not _all_reachable_from_root(graph):
            return False
        if fr_obs is not None:
            fr = _first_return_and_survive(graph, max(len(fr_obs[0]) - 1, n_vertices + 1))
            max_check = len(fr_obs[0])
            if list(fr[0][:max_check]) != list(fr_obs[0]) or list(fr[1][: len(fr_obs[1])]) != list(fr_obs[1]):
                return False
        if ret_obs is not None or tot_obs is not None:
            h = max(len(ret_obs or []), len(tot_obs or []))
            rr, tt = _walk_traces(graph, h)
            if ret_obs is not None and rr[: len(ret_obs)] != list(ret_obs):
                return False
            if tot_obs is not None and tt[: len(tot_obs)] != list(tot_obs):
                return False
        for qid, val in extra_obs.items():
            got = eval_generic_query(graph, qid)
            got_cmp = list(got) if isinstance(got, tuple) else got
            if got_cmp != val:
                return False
        return True

    root_masks: list[list[int]] = []
    if exact_root_out is not None and root_self_loop is not None:
        k_nonroot = exact_root_out - int(root_self_loop)
        if 0 <= k_nonroot <= n_vertices - 1:
            row = ([0] if root_self_loop else []) + list(range(1, 1 + k_nonroot))
            if len(row) <= max_edges:
                root_masks.append(row)
    else:
        for sl in ([0, 1] if allow_self_loops else [0]):
            for k_nonroot in range(n_vertices):
                row = ([0] if sl else []) + list(range(1, 1 + k_nonroot))
                if len(row) <= max_edges:
                    root_masks.append(row)

    def _possible_rows(u: int, rem_edges: int) -> list[list[int]]:
        opts = [v for v in range(n_vertices) if allow_self_loops or v != u]
        rows: list[list[int]] = []
        max_k = min(len(opts), rem_edges)
        for k in range(max_k + 1):
            for comb in itertools.combinations(opts, k):
                rows.append(list(comb))
        return rows

    def _dfs(u: int, used_edges: int, max_seen: int) -> None:
        nonlocal expanded, budget_hit
        if budget_hit:
            return
        expanded += 1
        if expanded > max_states_expanded:
            budget_hit = True
            return
        if u == n_vertices:
            if _matches_obs(g):
                ck = _canonical_rooted_key(g)
                if ck not in seen_canon:
                    seen_canon.add(ck)
                    candidates.append([list(r) for r in g])
                    if len(candidates) >= max_candidates:
                        budget_hit = True
            return
        if require_all_reachable and u > max_seen:
            return
        rem = max_edges - used_edges
        rows = _possible_rows(u, rem)
        if fr_obs is not None and len(fr_obs[0]) >= 3 and u in g[0]:
            already_back = sum(1 for x in g[0] if x < u and 0 in g[x])
            left_nb = sum(1 for x in g[0] if x > u)
            req_back = fr_obs[0][2]
            rows = [
                row
                for row in rows
                if already_back + int(0 in row) <= req_back
                and already_back + int(0 in row) + left_nb >= req_back
            ]
        if fr_obs is not None and len(fr_obs[1]) >= 3 and u in g[0]:
            nbs = [x for x in g[0] if x != 0]
            already_nr = sum(sum(1 for y in g[x] if y != 0) for x in nbs if x < u)
            is_last_nb = u == max(nbs)
            req_nr = fr_obs[1][2]
            rows = [
                row
                for row in rows
                if already_nr + sum(1 for y in row if y != 0) <= req_nr
                and (not is_last_nb or already_nr + sum(1 for y in row if y != 0) == req_nr)
            ]
        for row in rows:
            if budget_hit:
                return
            g[u] = row
            new_max = max(max_seen, max(row, default=max_seen))
            if require_all_reachable and new_max == u and u < n_vertices - 1:
                continue
            _dfs(u + 1, used_edges + len(row), new_max)
        g[u] = []

    for r0 in root_masks:
        if budget_hit:
            break
        g[0] = r0
        max_s = max(r0, default=0)
        if require_all_reachable and max_s == 0 and n_vertices > 1:
            continue
        _dfs(1, len(r0), max_s)
    g[0] = []

    return candidates, {
        "states_expanded": expanded,
        "budget_exhausted": budget_hit,
        "unique_canonical_candidates": len(candidates),
    }


def _entropy(n: int) -> float:
    return math.log2(n) if n > 1 else 0.0


def _score_queries(
    candidates: list[list[list[int]]],
    grammar: list[tuple[str, float]],
    already_asked: set[str],
    seed: str = "phase-z0-random-policy",
) -> dict[str, Any]:
    m = len(candidates)
    if m <= 1 or not grammar:
        return {"selected": {}, "informative_query_count": 0, "all_scored": []}
    rows = []
    for qid, cost in grammar:
        if qid in already_asked:
            continue
        parts: dict[Any, int] = defaultdict(int)
        for g in candidates:
            parts[eval_generic_query(g, qid)] += 1
        worst = max(parts.values())
        if len(parts) <= 1:
            info_bits = 0.0
        else:
            info_bits = _entropy(m) - sum((cnt / m) * _entropy(cnt) for cnt in parts.values())
        exp_shrink_per_cost = info_bits / cost if cost > 0 else 0.0
        rows.append(
            {
                "query_id": qid,
                "cost": cost,
                "n_partitions": len(parts),
                "worst_partition_size": worst,
                "info_bits": round(info_bits, 6),
                "info_bits_per_cost": round(exp_shrink_per_cost, 6),
                "separates_all": len(parts) == m,
            }
        )
    if not rows:
        return {"selected": {}, "informative_query_count": 0, "all_scored": []}
    best_exp = max(rows, key=lambda r: (r["info_bits_per_cost"], -r["cost"], r["query_id"]))
    best_mm = min(rows, key=lambda r: (r["worst_partition_size"], r["cost"], r["query_id"]))
    informative = [r for r in rows if r["n_partitions"] > 1]
    rng = random.Random(seed)
    rand_pick = rng.choice(rows)
    return {
        "selected": {
            "expected_info_per_cost": best_exp["query_id"],
            "minimax_worst_partition": best_mm["query_id"],
            "random_choice": rand_pick["query_id"],
        },
        "informative_query_count": len(informative),
        "all_scored": rows,
    }


def _exact_dp_optimal_tree_cost(candidates: list[list[list[int]]], grammar: list[tuple[str, float]]) -> dict[str, Any]:
    m = len(candidates)
    if m <= 1:
        return {"computed": True, "expected_cost": 0.0, "first_query": None}
    if not grammar:
        return {"computed": True, "separable_by_grammar": False, "expected_cost": None, "first_query": None, "reason": "empty_menu"}
    if m > 24:
        return {"computed": False, "reason": "candidate_set_gt_24"}
    sigs: dict[str, list[Any]] = {qid: [eval_generic_query(g, qid) for g in candidates] for qid, _ in grammar}
    cost_map = {qid: cost for qid, cost in grammar}
    memo: dict[tuple[int, ...], tuple[float, str | None]] = {}

    def solve(idxs: tuple[int, ...]) -> tuple[float, str | None]:
        if len(idxs) <= 1:
            return (0.0, None)
        if idxs in memo:
            return memo[idxs]
        best_cost = float("inf")
        best_q: str | None = None
        for qid, _ in grammar:
            buckets: dict[Any, list[int]] = defaultdict(list)
            for i in idxs:
                buckets[sigs[qid][i]].append(i)
            if len(buckets) <= 1:
                continue
            exp_c = cost_map[qid]
            for b in buckets.values():
                sub_c, _ = solve(tuple(b))
                exp_c += (len(b) / len(idxs)) * sub_c
            if exp_c < best_cost - 1e-12:
                best_cost = exp_c
                best_q = qid
        memo[idxs] = (best_cost, best_q)
        return memo[idxs]

    ec, fq = solve(tuple(range(m)))
    if not math.isfinite(ec):
        return {"computed": True, "separable_by_grammar": False, "expected_cost": None, "first_query": None}
    return {"computed": True, "separable_by_grammar": True, "expected_cost": round(ec, 6), "first_query": fq}


def main() -> int:
    payload = json.loads(sys.stdin.read())
    obs = payload["observations"]
    budget = payload["budget"]
    grammar, menu_resolution = resolve_query_grammar(payload)
    already_asked = sorted(set(payload.get("already_asked", [])))

    seq_for_lin = obs.get("root_returns") or obs.get("total_walks") or []
    lin_fit = _infer_integer_recurrence(seq_for_lin)

    cands, enum_meta = _enumerate_candidates(
        n_vertices=int(budget["n_vertices"]),
        max_edges=int(budget["max_edges"]),
        allow_self_loops=bool(budget.get("allow_self_loops", False)),
        require_all_reachable=bool(budget.get("require_all_reachable", True)),
        obs=obs,
        max_states_expanded=int(budget.get("max_states_expanded", 200_000)),
        max_candidates=int(budget.get("max_candidates", 64)),
    )

    if enum_meta["budget_exhausted"]:
        uniqueness_status = "AMBIGUOUS_OR_BUDGET_LIMITED"
    elif len(cands) == 0:
        uniqueness_status = "UNSAT_UNDER_BUDGET"
    elif len(cands) == 1:
        uniqueness_status = "UNIQUE_WITHIN_DECLARED_BUDGET"
    else:
        uniqueness_status = "PROVED_AMBIGUOUS_MULTIPLE_REALIZATIONS"

    q_scores = _score_queries(cands, grammar, set(already_asked), seed=str(payload.get("seed", "phase-z0-random-policy")))
    dp_opt = _exact_dp_optimal_tree_cost(cands, grammar) if not enum_meta["budget_exhausted"] else {"computed": False, "reason": "budget_exhausted"}

    # Sealed pre-reveal predictions & abstentions
    predict_targets = payload.get("predict_targets")
    if predict_targets is None:
        predict_targets = payload.get("predict_untouched_readouts", [])
    preds: dict[str, Any] = {}
    for qid in predict_targets:
        counts: Counter[str] = Counter()
        vals_by_key: dict[str, Any] = {}
        for g in cands:
            v = eval_generic_query(g, qid)
            v_json = list(v) if isinstance(v, tuple) else v
            key = json.dumps(v_json, sort_keys=True, separators=(",", ":"))
            counts[key] += 1
            vals_by_key[key] = v_json
        if enum_meta["budget_exhausted"]:
            preds[qid] = {
                "status": "ABSTAINED",
                "reason": "BUDGET_EXHAUSTED",
                "n_distinct_values": len(counts),
                "candidate_value_counts": dict(sorted(counts.items())),
            }
        elif len(cands) == 0:
            preds[qid] = {
                "status": "ABSTAINED",
                "reason": "NO_CANDIDATES",
                "n_distinct_values": 0,
                "candidate_value_counts": {},
            }
        elif len(counts) == 1:
            only_key = next(iter(counts))
            preds[qid] = {
                "status": "PREDICTED",
                "value": vals_by_key[only_key],
                "n_distinct_values": 1,
                "n_candidates": len(cands),
            }
        else:
            preds[qid] = {
                "status": "ABSTAINED",
                "reason": "COMPETING_CANDIDATE_PREDICTIONS",
                "n_distinct_values": len(counts),
                "candidate_value_counts": dict(sorted(counts.items())),
            }

    pre_reveal_body = {
        "uniqueness_status": uniqueness_status,
        "n_candidates": len(cands),
        "menu_resolution": menu_resolution,
        "already_asked": already_asked,
        "predictions": preds,
    }
    pre_reveal_sha = hashlib.sha256(
        json.dumps(pre_reveal_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    out = {
        "menu_resolution": menu_resolution,
        "effective_menu_size": len(grammar),
        "already_asked_echo": already_asked,
        "linear_recurrence_inference": lin_fit,
        "enumeration": enum_meta,
        "uniqueness_status": uniqueness_status,
        "candidates_canonical": cands,
        "query_selection": q_scores,
        "exact_dp_optimal_tree": dp_opt,
        "target_predictions_pre_reveal": preds,
        "pre_reveal_record_sha256": pre_reveal_sha,
    }
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
