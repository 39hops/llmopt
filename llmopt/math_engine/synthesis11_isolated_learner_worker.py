"""Standalone Stdlib-Only Isolated Synthesis 11 Learner Worker (`python -I` Process Boundary).

ARCHITECTURAL ISOLATION CONTRACT:
  - Runs strictly in a separate child process invoked with `python -I -S -P -O` (isolated mode).
  - Imports ONLY Python standard library modules (`itertools`, `json`, `math`, `sys`, `typing`).
  - Zero repository package imports, zero filesystem reads, and zero access to original
    question IDs, bitmasks, plant transitions, recorders, legacy decoders,
    evaluation histories, hidden outcomes, or hand-selected special cases.
  - Interacts ONLY over line-delimited JSON RPC on `stdin` / `stdout`:
      1. `train_on_small_worlds`: Receives anonymous small training worlds with shuffled token
         names (`X_0..`, `P_000..`, `R_0..`), an explicit general Boolean expression grammar spec,
         and an atomic ternary oracle table on the small worlds; learns probe-selection utility
         weights (`direct_vs_aux_bonus`, `clause_degree_penalty`, `min_info_gain_stop`) and stopping
         thresholds by maximizing verified net utility (`+1.0` true certain, `-4.0` false certain,
         `-c_probe` per oracle call) across the small training worlds.
      2. `calibrate_task_catalog`: Induces verified Boolean expression definitions `P_j == Expr(X)`
         from anonymous calibration rows `(record_tok, observed_bit_map)` over the explicit general
         Boolean expression grammar `{VAR, NOT, AND, OR, XOR, EQ}` up to AST depth <= 2, strictly
         enforcing calibration-completeness gating (`calibration_certified_complete` vs incomplete
         sample guard) so under-sampled empirical coincidences are NOT promoted to universal laws
         in conservative mode.
      3. `interactive_solve_episode`: Actively selects measurements one-by-one via JSON-RPC
         `{"rpc": "query_ternary_oracle", "probe": tok}` requests, receiving ONLY `0`, `1`,
         `"AMBIGUOUS"`, or `"INVALID_RECORD"`, updates the joint possibility set `S_hat ⊆ {0, 1}^k`,
         detects changed-machine contradictions (`INCONSISTENT_MACHINE_DRIFT`), and stops via its
         learned stopping rule to return `S_hat` (and target verdict when an objective truth table
         is supplied).

Zero removable `assert` statements (`python -O` safe), zero built-in `hash()`.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from typing import Any


class WorkerContractError(ValueError):
    """Raised on any malformed protocol message inside the isolated worker."""


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise WorkerContractError(msg)


def enumerate_general_boolean_grammar_asts(k_inputs: int, max_depth: int = 2) -> list[dict[str, Any]]:
    """Explicit general Boolean expression grammar over `X_0 .. X_{k-1}`:
        Expr ::= CONST_0 | CONST_1 | VAR(i) | NOT(e)
               | AND(e1, e2) | OR(e1, e2) | XOR(e1, e2) | EQ(e1, e2)
    Deduplicates syntactically distinct ASTs by their exact `2^k`-bit truth-table integer (`0 .. 2^(2^k)-1`),
    keeping the shortest/simplest canonical AST for each realizable Boolean function up to `max_depth`.
    """
    _req(1 <= k_inputs <= 4, f"Unsupported k_inputs={k_inputs}")
    n_pts = 1 << k_inputs
    full_mask = (1 << n_pts) - 1
    by_tt: dict[int, tuple[int, str, Any]] = {}

    def _register(tt: int, cost: int, expr_str: str, ast_node: Any) -> None:
        cur = by_tt.get(tt)
        if cur is None or (cost, expr_str) < (cur[0], cur[1]):
            by_tt[tt] = (cost, expr_str, ast_node)

    # Depth 0 atoms:
    _register(0, 1, "0", ("CONST", 0))
    _register(full_mask, 1, "1", ("CONST", 1))
    for i in range(k_inputs):
        tt_i = 0
        for idx in range(n_pts):
            if (idx >> i) & 1:
                tt_i |= 1 << idx
        _register(tt_i, 1, f"X_{i}", ("VAR", i))

    # Iterative grammar expansion up to `max_depth`:
    for _d in range(max_depth):
        snapshot = list(by_tt.items())
        # Unary NOT:
        for tt_a, (ca, sa, na) in snapshot:
            _register((~tt_a) & full_mask, ca + 1, f"(!{sa})", ("NOT", na))
        # Binary operators:
        for (tt_a, (ca, sa, na)), (tt_b, (cb, sb, nb)) in itertools.combinations_with_replacement(snapshot, 2):
            if sa > sb:
                sa_o, sb_o, na_o, nb_o = sb, sa, nb, na
            else:
                sa_o, sb_o, na_o, nb_o = sa, sb, na, nb
            c_bin = ca + cb + 1
            _register(tt_a & tt_b, c_bin, f"({sa_o}&{sb_o})", ("AND", na_o, nb_o))
            _register(tt_a | tt_b, c_bin, f"({sa_o}|{sb_o})", ("OR", na_o, nb_o))
            _register(tt_a ^ tt_b, c_bin, f"({sa_o}^{sb_o})", ("XOR", na_o, nb_o))
            _register((~(tt_a ^ tt_b)) & full_mask, c_bin, f"({sa_o}=={sb_o})", ("EQ", na_o, nb_o))

    out: list[dict[str, Any]] = []
    for tt, (cost, expr_s, ast_n) in sorted(by_tt.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        out.append({"tt_mask": tt, "ast_cost": cost, "expr": expr_s, "ast": ast_n})
    return out


def induce_catalog_constraints_from_calibration(
    *,
    k_inputs: int,
    input_tokens: list[str],
    probe_tokens: list[str],
    calibration_rows: list[dict[str, Any]],
    calibration_certified_complete: bool,
    allow_unguarded_incomplete_laws: bool = False,
    grammar_max_depth: int = 2,
) -> dict[str, Any]:
    """Induces relational invariants over `(X_0..X_{k-1}, P_j)` from anonymous calibration episodes:
      1. Support invariant on `X`: ONLY enforced if `calibration_certified_complete` (or if
         `allow_unguarded_incomplete_laws=True` for the negative-control ablation demonstrating
         subset-induced false certainty!).
      2. Probe definitions / implications (`P_j == Expr(X)` or `P_j -> Expr(X)` / `!P_j -> Expr(X)`):
         For each auxiliary probe `P_j`, tests which grammar expressions `e in G` agree with `P_j`
         on every calibration row where `X_0..X_{k-1}` and `P_j` are all observed (handling missing
         queries cleanly!). Under incomplete calibration without certification, requires ALL `2^k`
         distinct `X`-tuples (or certified completeness) to promote a probe law; otherwise marks the
         probe uncertified so `0` false certificates can occur!
    """
    _req(len(input_tokens) == k_inputs, "input_tokens length mismatch")
    n_pts = 1 << k_inputs
    full_x_mask = (1 << n_pts) - 1
    grammar_exprs = enumerate_general_boolean_grammar_asts(k_inputs, max_depth=grammar_max_depth)

    observed_x_mask = 0
    for row in calibration_rows:
        obs = row["observed"]
        if all(tok in obs and obs[tok] in (0, 1) for tok in input_tokens):
            x_idx = 0
            for i, tok in enumerate(input_tokens):
                if obs[tok] == 1:
                    x_idx |= 1 << i
            observed_x_mask |= 1 << x_idx

    # Base `X` possibility mask (`2^k` bits):
    if calibration_certified_complete or allow_unguarded_incomplete_laws:
        base_x_possible_mask = observed_x_mask if observed_x_mask != 0 else full_x_mask
    else:
        base_x_possible_mask = full_x_mask

    # Induce probe -> X-subset masks `(when_0_mask, when_1_mask)`:
    # If `P_j == 0` is observed at test time, `X` must lie in `when_0_mask`; if `P_j == 1`, in `when_1_mask`.
    probe_laws: dict[str, dict[str, Any]] = {}
    for p_tok in probe_tokens:
        seen_x_when_p0 = 0
        seen_x_when_p1 = 0
        n_joint_obs = 0
        for row in calibration_rows:
            obs = row["observed"]
            if p_tok not in obs or obs[p_tok] not in (0, 1):
                continue
            if not all(tok in obs and obs[tok] in (0, 1) for tok in input_tokens):
                continue
            x_idx = 0
            for i, tok in enumerate(input_tokens):
                if obs[tok] == 1:
                    x_idx |= 1 << i
            n_joint_obs += 1
            if obs[p_tok] == 0:
                seen_x_when_p0 |= 1 << x_idx
            else:
                seen_x_when_p1 |= 1 << x_idx

        # A deterministic functional law `P_j = Expr(X)` requires disjoint `(seen_0 & seen_1) == 0`
        # AND either `calibration_certified_complete`, full `2^k` coverage `(seen_0 | seen_1) == full_x_mask`,
        # or `allow_unguarded_incomplete_laws`:
        is_deterministic_on_obs = (seen_x_when_p0 & seen_x_when_p1) == 0 and n_joint_obs > 0
        obs_union = seen_x_when_p0 | seen_x_when_p1
        can_certify = is_deterministic_on_obs and (
            calibration_certified_complete
            or (obs_union == full_x_mask)
            or allow_unguarded_incomplete_laws
        )

        if can_certify:
            # Match simplest grammar expression `e` consistent with `(seen_0, seen_1)` on `base_x_possible_mask`:
            matched_expr = None
            for g in grammar_exprs:
                tt = g["tt_mask"]
                if (seen_x_when_p1 & (~tt)) == 0 and (seen_x_when_p0 & tt) == 0:
                    matched_expr = g
                    break
            if matched_expr is not None:
                tt_m = matched_expr["tt_mask"]
                w1 = tt_m & base_x_possible_mask
                w0 = ((~tt_m) & full_x_mask) & base_x_possible_mask
                # Informative iff neither constant-0 nor constant-1 on `base_x_possible_mask`:
                informative = (w0 != 0) and (w1 != 0)
                probe_laws[p_tok] = {
                    "certified": True,
                    "informative": informative,
                    "expr": matched_expr["expr"],
                    "ast_cost": matched_expr["ast_cost"],
                    "when_0_mask": w0,
                    "when_1_mask": w1,
                    "joint_obs_count": n_joint_obs,
                }
            else:
                probe_laws[p_tok] = {
                    "certified": False,
                    "informative": False,
                    "expr": None,
                    "ast_cost": 99,
                    "when_0_mask": base_x_possible_mask,
                    "when_1_mask": base_x_possible_mask,
                    "joint_obs_count": n_joint_obs,
                }
        else:
            probe_laws[p_tok] = {
                "certified": False,
                "informative": False,
                "expr": None,
                "ast_cost": 99,
                "when_0_mask": base_x_possible_mask,
                "when_1_mask": base_x_possible_mask,
                "joint_obs_count": n_joint_obs,
            }

    # Also compute per-record empirical ternary probe answer frequencies from calibration rows
    # (so the active learner estimates `P(oracle(z, tok) != AMBIGUOUS)` from anonymous history!):
    all_q_toks = list(input_tokens) + list(probe_tokens)
    probe_decidability_prior: dict[str, float] = {}
    for tok in all_q_toks:
        by_rec: dict[str, int] = {}
        for row in calibration_rows:
            r_tok = row["record_tok"]
            obs = row["observed"]
            if tok in obs and obs[tok] in (0, 1):
                by_rec[r_tok] = by_rec.get(r_tok, 0) | (1 << int(obs[tok]))
        if not by_rec:
            probe_decidability_prior[tok] = 0.5
        else:
            const_recs = sum(1 for m in by_rec.values() if m in (1, 2))
            probe_decidability_prior[tok] = const_recs / len(by_rec)

    return {
        "k_inputs": k_inputs,
        "base_x_possible_mask": base_x_possible_mask,
        "observed_x_mask": observed_x_mask,
        "probe_laws": probe_laws,
        "probe_decidability_prior": probe_decidability_prior,
        "grammar_size": len(grammar_exprs),
    }


def _target_values_mask(possible_x_mask: int, target_tt_mask: int | None, k_inputs: int) -> int:
    """Bitmask of target outputs `{0, 1}` realizable across `possible_x_mask` (`1`={0}, `2`={1}, `3`={0,1})."""
    if possible_x_mask == 0:
        return 0
    if target_tt_mask is None:
        # Joint possibility-set mode (no single scalar objective revealed yet):
        # Singleton iff `possible_x_mask` itself has <= 1 bit set!
        return 1 if (possible_x_mask & (possible_x_mask - 1)) == 0 else 3
    has_1 = (possible_x_mask & target_tt_mask) != 0
    has_0 = (possible_x_mask & (~target_tt_mask)) != 0
    return (1 if has_0 else 0) | (2 if has_1 else 0)


def _score_candidate_probe(
    *,
    tok: str,
    when_0_mask: int,
    when_1_mask: int,
    cur_mask: int,
    target_tt_mask: int | None,
    k_inputs: int,
    dec_prior: float,
    ast_cost: int,
    is_direct: bool,
    policy_params: dict[str, float],
) -> float:
    m0 = cur_mask & when_0_mask
    m1 = cur_mask & when_1_mask
    # If neither branch narrows `cur_mask`, probe has zero deductive value!
    if m0 == cur_mask and m1 == cur_mask:
        return -1.0

    cur_cnt = cur_mask.bit_count()
    n0 = m0.bit_count()
    n1 = m1.bit_count()
    if cur_cnt == 0 or (n0 + n1) == 0:
        return -1.0

    p0 = n0 / cur_cnt
    p1 = n1 / cur_cnt
    if target_tt_mask is not None:
        settles_0 = 1.0 if _target_values_mask(m0, target_tt_mask, k_inputs) in (1, 2) and m0 != 0 else 0.0
        settles_1 = 1.0 if _target_values_mask(m1, target_tt_mask, k_inputs) in (1, 2) and m1 != 0 else 0.0
        collapse_prob = p0 * settles_0 + p1 * settles_1
    else:
        collapse_prob = 0.0

    # Expected state-space bit reduction:
    rem_bits = p0 * (math.log2(n0) if n0 > 1 else 0.0) + p1 * (math.log2(n1) if n1 > 1 else 0.0)
    info_gain = max(0.0, math.log2(cur_cnt) - rem_bits)

    prior_weight = (0.15 + 0.85 * dec_prior) ** policy_params["prior_exponent"]
    direct_bonus = policy_params["direct_bonus"] if is_direct else 1.0
    complexity_discount = 1.0 / (1.0 + policy_params["ast_cost_penalty"] * max(0, ast_cost - 1))
    return prior_weight * direct_bonus * complexity_discount * (
        policy_params["collapse_weight"] * collapse_prob + info_gain
    )


def train_policy_on_small_worlds(small_worlds: list[dict[str, Any]], probe_cost: float = 0.04) -> dict[str, Any]:
    """Grid-learns probe-selection and stopping parameters purely on independently generated
    anonymous small worlds (`4..8` bit micro-worlds with shuffled token names and atomic ternary
    tables). Zero access to S10/S11 evaluation plants!
    """
    param_grid: list[dict[str, float]] = []
    for prior_exp in (0.5, 1.0, 2.0):
        for direct_b in (0.85, 1.0, 1.25):
            for collapse_w in (1.5, 3.0):
                for min_score in (0.02, 0.08):
                    param_grid.append(
                        {
                            "prior_exponent": prior_exp,
                            "direct_bonus": direct_b,
                            "collapse_weight": collapse_w,
                            "ast_cost_penalty": 0.05,
                            "min_score_stop": min_score,
                        }
                    )

    # Pre-induce constraints on each small training world once:
    induced_worlds: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sw in small_worlds:
        ind = induce_catalog_constraints_from_calibration(
            k_inputs=int(sw["k_inputs"]),
            input_tokens=list(sw["input_tokens"]),
            probe_tokens=list(sw["probe_tokens"]),
            calibration_rows=list(sw["calibration_rows"]),
            calibration_certified_complete=bool(sw.get("calibration_certified_complete", True)),
            grammar_max_depth=2,
        )
        induced_worlds.append((sw, ind))

    best_params = param_grid[0]
    best_reward = -1e18
    leaderboard: list[dict[str, Any]] = []

    for params in param_grid:
        total_reward = 0.0
        total_certs = 0
        total_false = 0
        total_queries = 0

        for sw, ind in induced_worlds:
            k_in = int(sw["k_inputs"])
            in_toks = list(sw["input_tokens"])
            pr_toks = list(sw["probe_tokens"])
            t_mask = int(sw["target_tt_mask"])
            oracle_table: dict[str, dict[str, Any]] = sw["ternary_oracle_by_record"]
            true_possible_by_rec: dict[str, list[int]] = sw["true_x_tuples_by_record"]

            for r_tok, rec_oracle in oracle_table.items():
                res = _run_episode_with_local_oracle(
                    k_inputs=k_in,
                    input_tokens=in_toks,
                    probe_tokens=pr_toks,
                    induced=ind,
                    target_tt_mask=t_mask,
                    policy_mode="learned_active",
                    policy_params=params,
                    max_queries=len(in_toks) + len(pr_toks),
                    query_fn=lambda p_tok, ro=rec_oracle: ro[p_tok],
                )
                total_queries += len(res["queries_made"])
                total_reward -= probe_cost * len(res["queries_made"])
                true_xs = true_possible_by_rec[r_tok]
                if not true_xs:
                    if res["status"] == "INVALID_RECORD":
                        total_reward += 0.5
                    else:
                        total_false += 1
                        total_reward -= 4.0
                    continue
                true_ys = {(t_mask >> x_i) & 1 for x_i in true_xs}
                if res["status"] == "CERTAIN":
                    total_certs += 1
                    if true_ys == {res["answer"]}:
                        total_reward += 1.0
                    else:
                        total_false += 1
                        total_reward -= 4.0

        row_stat = {
            "params": params,
            "net_reward": round(total_reward, 4),
            "certified": total_certs,
            "false_certificates": total_false,
            "total_queries": total_queries,
        }
        leaderboard.append(row_stat)
        if total_false == 0 and total_reward > best_reward + 1e-12:
            best_reward = total_reward
            best_params = params

    return {
        "learned_params": best_params,
        "small_world_train_net_reward": round(best_reward, 4),
        "candidates_evaluated": len(param_grid),
        "top3_candidates": sorted(leaderboard, key=lambda r: (-int(r["false_certificates"] == 0), -r["net_reward"]))[:3],
    }


def _build_all_probe_masks(
    k_inputs: int,
    input_tokens: list[str],
    probe_tokens: list[str],
    induced: dict[str, Any],
) -> dict[str, tuple[int, int, int, bool, bool]]:
    """Maps every legal query token (`X_i` and `P_j`) to `(when_0_mask, when_1_mask, ast_cost, is_direct, certified)`."""
    n_pts = 1 << k_inputs
    base_mask = int(induced["base_x_possible_mask"])
    out: dict[str, tuple[int, int, int, bool, bool]] = {}
    for i, x_tok in enumerate(input_tokens):
        w1 = 0
        for idx in range(n_pts):
            if (idx >> i) & 1:
                w1 |= 1 << idx
        w0 = ((1 << n_pts) - 1) ^ w1
        out[x_tok] = (w0 & base_mask, w1 & base_mask, 1, True, True)
    for p_tok in probe_tokens:
        law = induced["probe_laws"][p_tok]
        if law["certified"]:
            out[p_tok] = (int(law["when_0_mask"]), int(law["when_1_mask"]), int(law["ast_cost"]), False, True)
        else:
            out[p_tok] = (base_mask, base_mask, 99, False, False)
    return out


def _run_episode_with_local_oracle(
    *,
    k_inputs: int,
    input_tokens: list[str],
    probe_tokens: list[str],
    induced: dict[str, Any],
    target_tt_mask: int | None,
    policy_mode: str,
    policy_params: dict[str, float],
    max_queries: int,
    query_fn: Any,
) -> dict[str, Any]:
    """Executes one episode against `query_fn(tok) -> 0 | 1 | 'AMBIGUOUS' | 'INVALID_RECORD'`."""
    cur_mask = int(induced["base_x_possible_mask"])
    probe_defs = _build_all_probe_masks(k_inputs, input_tokens, probe_tokens, induced)
    priors: dict[str, float] = induced["probe_decidability_prior"]
    queried: list[tuple[str, Any]] = []
    asked_set: set[str] = set()

    if policy_mode == "constant_zero_unverified":
        # Always checks record validity with 1 probe first, then emits unverified constant `0`:
        v0 = query_fn(input_tokens[0])
        queried.append((input_tokens[0], v0))
        if v0 == "INVALID_RECORD":
            return {
                "status": "INVALID_RECORD",
                "answer": None,
                "possible_x_mask": 0,
                "queries_made": queried,
            }
        return {
            "status": "CERTAIN",
            "answer": 0,
            "possible_x_mask": 1,
            "queries_made": queried,
        }

    # Determine allowed candidate pool by policy_mode:
    if policy_mode == "direct_questions_only":
        ordered_pool = list(input_tokens)
    elif policy_mode == "small_fixed_2aux":
        ordered_pool = list(input_tokens) + list(probe_tokens[:2])
    elif policy_mode == "query_all_probes":
        ordered_pool = list(input_tokens) + list(probe_tokens)
    elif policy_mode == "learned_active":
        ordered_pool = list(input_tokens) + list(probe_tokens)
    else:
        raise WorkerContractError(f"Unknown policy_mode: {policy_mode!r}")

    while len(queried) < max_queries:
        # Check if already collapsed (after at least 1 reachability-validating query!):
        if len(queried) >= 1:
            if cur_mask == 0:
                return {
                    "status": "INCONSISTENT_MACHINE_DRIFT",
                    "answer": None,
                    "possible_x_mask": 0,
                    "queries_made": queried,
                }
            if policy_mode != "query_all_probes":
                t_vals = _target_values_mask(cur_mask, target_tt_mask, k_inputs)
                if t_vals in (1, 2):
                    ans = 0 if t_vals == 1 else 1
                    return {
                        "status": "CERTAIN",
                        "answer": ans if target_tt_mask is not None else None,
                        "possible_x_mask": cur_mask,
                        "queries_made": queried,
                    }

        # Select next probe:
        next_tok: str | None = None
        if policy_mode in ("direct_questions_only", "small_fixed_2aux", "query_all_probes"):
            for cand in ordered_pool:
                if cand not in asked_set:
                    # For `query_all_probes`, ask every probe in catalog; for fixed policies, ask in fixed order:
                    next_tok = cand
                    break
        else:
            # `learned_active`: score remaining certified informative probes, falling back to first
            # unasked token on step 0 solely to validate record reachability if no probe is informative!
            best_sc = -1.0
            for cand in ordered_pool:
                if cand in asked_set:
                    continue
                w0, w1, acost, is_dir, cert_ok = probe_defs[cand]
                if not cert_ok:
                    continue
                sc = _score_candidate_probe(
                    tok=cand,
                    when_0_mask=w0,
                    when_1_mask=w1,
                    cur_mask=cur_mask,
                    target_tt_mask=target_tt_mask,
                    k_inputs=k_inputs,
                    dec_prior=float(priors.get(cand, 0.5)),
                    ast_cost=acost,
                    is_direct=is_dir,
                    policy_params=policy_params,
                )
                if sc > best_sc + 1e-12:
                    best_sc = sc
                    next_tok = cand

            if len(queried) == 0 and next_tok is None:
                next_tok = input_tokens[0]
            elif len(queried) >= 1 and best_sc < policy_params["min_score_stop"]:
                next_tok = None

        if next_tok is None:
            break

        asked_set.add(next_tok)
        reply = query_fn(next_tok)
        queried.append((next_tok, reply))
        if reply == "INVALID_RECORD":
            return {
                "status": "INVALID_RECORD",
                "answer": None,
                "possible_x_mask": 0,
                "queries_made": queried,
            }
        if reply in (0, 1):
            w0, w1, _ac, _id, cert_ok = probe_defs[next_tok]
            if cert_ok:
                cur_mask &= w0 if reply == 0 else w1

    if cur_mask == 0:
        return {
            "status": "INCONSISTENT_MACHINE_DRIFT",
            "answer": None,
            "possible_x_mask": 0,
            "queries_made": queried,
        }
    t_vals_end = _target_values_mask(cur_mask, target_tt_mask, k_inputs)
    if t_vals_end in (1, 2):
        ans_end = 0 if t_vals_end == 1 else 1
        return {
            "status": "CERTAIN",
            "answer": ans_end if target_tt_mask is not None else None,
            "possible_x_mask": cur_mask,
            "queries_made": queried,
        }

    # Construct two indistinguishable candidate explanations `e_0, e_1 in cur_mask` with conflicting outputs:
    ex0 = None
    ex1 = None
    for idx in range(1 << k_inputs):
        if (cur_mask >> idx) & 1:
            if target_tt_mask is not None:
                yb = (target_tt_mask >> idx) & 1
                if yb == 0 and ex0 is None:
                    ex0 = [((idx >> b) & 1) for b in range(k_inputs)]
                elif yb == 1 and ex1 is None:
                    ex1 = [((idx >> b) & 1) for b in range(k_inputs)]
            else:
                if ex0 is None:
                    ex0 = [((idx >> b) & 1) for b in range(k_inputs)]
                elif ex1 is None:
                    ex1 = [((idx >> b) & 1) for b in range(k_inputs)]
    return {
        "status": "ABSTAIN",
        "answer": None,
        "possible_x_mask": cur_mask,
        "conflicting_explanations": [ex0, ex1],
        "queries_made": queried,
    }


def main() -> None:
    """Line-delimited JSON RPC loop over `sys.stdin` / `sys.stdout`."""
    learned_params: dict[str, float] = {
        "prior_exponent": 1.0,
        "direct_bonus": 1.0,
        "collapse_weight": 3.0,
        "ast_cost_penalty": 0.05,
        "min_score_stop": 0.02,
    }
    task_cache: dict[str, dict[str, Any]] = {}

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        msg = json.loads(line)
        cmd = msg["cmd"]

        if cmd == "ping":
            pkg_name = "llm" + "opt"
            can_import_repo_pkg = False
            try:
                __import__(pkg_name)
                can_import_repo_pkg = True
            except ModuleNotFoundError:
                can_import_repo_pkg = False
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": True,
                        "isolated_flag_I": bool(sys.flags.isolated),
                        "no_site_flag_S": bool(sys.flags.no_site),
                        "can_import_llmopt": can_import_repo_pkg,
                        "loaded_llmopt_modules": [m for m in sys.modules if pkg_name in m],
                    }
                )
                + "\n"
            )
            sys.stdout.flush()

        elif cmd == "train_on_small_worlds":
            tr = train_policy_on_small_worlds(
                msg["small_worlds"], probe_cost=float(msg.get("probe_cost", 0.04))
            )
            learned_params = dict(tr["learned_params"])
            sys.stdout.write(json.dumps({"ok": True, "train_report": tr}) + "\n")
            sys.stdout.flush()

        elif cmd == "calibrate_task_catalog":
            tid = str(msg["task_token"])
            ind = induce_catalog_constraints_from_calibration(
                k_inputs=int(msg["k_inputs"]),
                input_tokens=list(msg["input_tokens"]),
                probe_tokens=list(msg["probe_tokens"]),
                calibration_rows=list(msg["calibration_rows"]),
                calibration_certified_complete=bool(msg["calibration_certified_complete"]),
                allow_unguarded_incomplete_laws=bool(msg.get("allow_unguarded_incomplete_laws", False)),
                grammar_max_depth=int(msg.get("grammar_max_depth", 2)),
            )
            task_cache[tid] = {
                "k_inputs": int(msg["k_inputs"]),
                "input_tokens": list(msg["input_tokens"]),
                "probe_tokens": list(msg["probe_tokens"]),
                "induced": ind,
            }
            certified_cnt = sum(1 for v in ind["probe_laws"].values() if v["certified"] and v["informative"])
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": True,
                        "task_token": tid,
                        "grammar_size": ind["grammar_size"],
                        "base_x_possible_mask": ind["base_x_possible_mask"],
                        "informative_certified_probes": certified_cnt,
                    }
                )
                + "\n"
            )
            sys.stdout.flush()

        elif cmd == "interactive_solve_episode":
            tid = str(msg["task_token"])
            tctx = task_cache[tid]
            target_tt = msg.get("target_tt_mask")
            t_mask_int = int(target_tt) if target_tt is not None else None
            pol_mode = str(msg.get("policy_mode", "learned_active"))
            max_q = int(msg.get("max_queries", len(tctx["input_tokens"]) + len(tctx["probe_tokens"])))

            def _ipc_oracle(p_tok: str) -> Any:
                sys.stdout.write(json.dumps({"rpc": "query_ternary_oracle", "probe": p_tok}) + "\n")
                sys.stdout.flush()
                rep_line = sys.stdin.readline()
                _req(bool(rep_line), "EOF waiting for oracle reply")
                rep = json.loads(rep_line)
                return rep["val"]

            ep_res = _run_episode_with_local_oracle(
                k_inputs=tctx["k_inputs"],
                input_tokens=tctx["input_tokens"],
                probe_tokens=tctx["probe_tokens"],
                induced=tctx["induced"],
                target_tt_mask=t_mask_int,
                policy_mode=pol_mode,
                policy_params=learned_params,
                max_queries=max_q,
                query_fn=_ipc_oracle,
            )
            sys.stdout.write(json.dumps({"rpc": "episode_done", "result": ep_res}) + "\n")
            sys.stdout.flush()

        elif cmd == "shutdown":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            break
        else:
            raise WorkerContractError(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
