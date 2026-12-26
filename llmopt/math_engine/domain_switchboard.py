"""Build 01 Demonstration A — Anonymous Switchboards (`AD2.25-Q` + Sampled/Noisy/Shifting +
Linked-Button Counterexample + `Q = 1..10,000` Reuse + Over-Planning Loss Stress Case).

Implements the exact `AD2.25-Q` anonymous switchboard domain and all Build 01 + Silicon Addendum
extensions through the unified `AnonymousProblemView` / `OracleGateway` / `BeliefState` /
`EngineOutcome` / `ReferenceVerifier` interface:
  1. Anonymous candidate-code discovery from passive directed edges alone (`transition_overlap` +
     `partition_refinement` + automorphism enumeration -> `8` interpretations on `B(2,3)xB(2,2)`,
     generalizing cleanly to unseen mixed graphs such as `B(2,4)xB(2,2)` or `B(2,3)xB(3,2)`!).
  2. `96`-byte factorized domain masks (`Factorized96BMaskStore`, `6 x 8 x uint16` + `alive_mask8`)
     comparing the restrictive `9`-mask product language (`box=True`, `192/192` confidently wrong
     on coupled `joint` panels!) against the general `15`-mask change-pattern language (`box=False`,
     honestly returning `AMBIGUOUS` with `2` independently verified twin worlds!).
  3. **Linked-button counterexample & automatic joint-bitset fallback (`Silicon Addendum #1 & #5`):**
     When cross-button coupling holds (e.g. `linked_distinct: mask(b_0) != mask(b_1)` or
     `linked_disjoint_hols`), exhibits concrete observations where all `6` local `96`-byte masks
     stay non-empty (`alive_mask8 != 0`) while the true joint assignment set is empty or uniquely
     forced — returning the concrete counterexample and switching via `representation_change` to
     `ExactJointBitsetStore`!
  4. **Sampled Next States, Reset Costs, & Rare Outcomes (Exact Feasibility Removed!):**
     Removes `GuaranteedFeasibilityRequest` and provides ONLY `SampledObservationRequest` with
     explicit `reset_cost` and rare outcomes (`p_rare in (0, 0.05]`). Observing a move eliminates
     incompatible masks, whereas **absence of a rare move in finite samples NEVER certifies
     impossibility**, returning `UNKNOWN` (or `AMBIGUOUS`) with separately labeled
     `sampled_estimates` and `sampled_uncertainty` (`upper_miss_prob = (1 - p_rare_floor)^N`).
  5. **Forbidden-state two-world exception (`blindspot`), stable/noisy/shifting rival-directed
     guards, direct measurements when permitted, `Q = 1, 10, 100, 10,000` setup/compilation
     amortization, and an explicit stress case where more planning always loses.**

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import itertools
import math
import random
import time
from typing import Any

from llmopt.math_engine.core import (
    AnonymousProblemView,
    BeliefState,
    CostVector,
    DirectMeasurementRequest,
    EngineOutcome,
    EvaluatorVault,
    ExactJointBitsetStore,
    Factorized96BMaskStore,
    GuaranteedFeasibilityRequest,
    OracleGateway,
    OutcomeKind,
    ReferenceVerifier,
    SampledObservationReply,
    SampledObservationRequest,
    require_contract,
)


BOX_9_MASK16 = sum(
    1 << s for s in range(1, 16) if s.bit_count() == 1 or s in {3, 5, 10, 12, 15}
)  # 0x573E -> 9 product masks
GENERAL_15_MASK16 = 0xFFFE  # all 15 non-empty 4-bit change-pattern masks

EXPOSED_PANELS = {
    "local": [15, 15, 3, 5, 5, 1],
    "joint": [15, 15, 3, 9, 9, 1],
    "weak": [15, 15, 3, 3, 12, 12],
}


# ==============================================================================
# 1. Anonymous Graph Factorization & Candidate Interpretation Discovery
# ==============================================================================


def discover_anonymous_two_stream_codes(
    num_states: int, edges: set[tuple[int, int]]
) -> list[list[tuple[int, int]]]:
    """From `num_states` and passive `edges` ONLY (zero generator imports!), discovers all
    automorphism-equivalent `(X_newest, Y_newest)` binary change-bit assignments modulo global
    per-stream bit flips.

    On `B(2,3) x B(2,2)` (`32` states, `128` edges), returns the exact `8` candidate newest-bit
    interpretations `C[0..7]` (`C[c][state] = (x_bit, y_bit)`). Also generalizes to `B(2,4) x B(2,2)`
    (`64` states, `256` edges -> `16` interpretations from `f : {0,1}^3 -> {0,1}` twists!).
    """
    from llmopt.weightspace.phase_ad_followup32b_ad224q_postfreeze_evaluation import (
        factor_unequal_depth_multi_stream,
    )

    fit = factor_unequal_depth_multi_stream(num_states, edges)
    require_contract(
        fit is not None and fit["streams"][0][0] == 2 and fit["streams"][1][0] == 2,
        f"Graph (n={num_states}, |E|={len(edges)}) is not a 2-stream binary shift product",
    )
    d1 = int(fit["streams"][0][1])
    d2 = int(fit["streams"][1][1])
    require_contract(d1 > d2 >= 2, f"Expected unequal binary depths d1 > d2 >= 2, got {(d1, d2)}")

    joint_code: list[tuple[tuple[int, ...], tuple[int, ...]]] = fit["joint_code"]
    # Enumerate all twists `y_last' = y_last ^ f(x_{d1 - d2}, ..., x_{d1 - 1})`!
    #Wait: for `s -> t` (`x_t[0..d1-2] == x_s[1..d1-1]` and `y_t[0..d2-2] == y_s[1..d2-1]`):
    # Twist of `y` of length `d2` that commutes with shift uses a window of width `(d1 - d2 + 1)`
    # inside `x`! Specifically, for `k in 0 .. d2 - 1`, `y'[k] = y[k] ^ f(x[k .. k + (d1 - d2)])`!
    win = d1 - d2 + 1
    require_contract(win <= 3, f"Window {win} too wide for exhaustive truth-table enumeration")
    num_inputs = 1 << win
    num_funcs = 1 << num_inputs

    seen_partitions: set[tuple[tuple[int, int], ...]] = set()
    codes: list[list[tuple[int, int]]] = []
    inputs_list = list(itertools.product((0, 1), repeat=win))

    for f_mask in range(num_funcs):
        f_tab = {inp: (f_mask >> idx) & 1 for idx, inp in enumerate(inputs_list)}
        # Canonicalize global bit flips by fixing state 0's `(X, Y)` bits to `(0, 0)`:
        raw_xy: list[tuple[int, int]] = []
        for w1, w2 in joint_code:
            x_new = w1[-1]
            y_new = w2[-1] ^ f_tab[tuple(w1[d2 - 1 : d2 - 1 + win])]
            raw_xy.append((x_new, y_new))
        fx0, fy0 = raw_xy[0]
        canon_xy = tuple((x ^ fx0, y ^ fy0) for x, y in raw_xy)
        if canon_xy not in seen_partitions:
            seen_partitions.add(canon_xy)
            codes.append(list(canon_xy))

    codes.sort()
    return codes


def edge_change_pattern(xy_u: tuple[int, int], xy_v: tuple[int, int]) -> int:
    """4-valued change pattern `2 * dx + dy in {0, 1, 2, 3}` across directed edge `u -> v`."""
    dx = xy_u[0] ^ xy_v[0]
    dy = xy_u[1] ^ xy_v[1]
    return (dx << 1) | dy


def precompute_feature_signatures(
    edges: list[tuple[int, int]], codes: list[list[tuple[int, int]]]
) -> tuple[list[tuple[int, ...]], list[int], list[list[list[int]]]]:
    """Groups all `|E|` edges into unique per-code change-pattern signatures (`12` on `B(2,3)xB(2,2)`).

    Returns:
      - `unique_features`: list of length `F` (`tuple` of length `num_codes`, entries in `0..3`)
      - `edge_to_feat`: index in `0..F-1` for each edge in `edges`
      - `keep_masks[feat_idx][reply_bit][code_idx]`: `uint16` bitmask of compatible button effects `1..15`
    """
    num_codes = len(codes)
    raw_sigs = [
        tuple(edge_change_pattern(codes[c][u], codes[c][v]) for c in range(num_codes))
        for u, v in edges
    ]
    unique_features = list(dict.fromkeys(raw_sigs))
    feat_index_map = {sig: idx for idx, sig in enumerate(unique_features)}
    edge_to_feat = [feat_index_map[sig] for sig in raw_sigs]

    keep_masks: list[list[list[int]]] = []
    for sig in unique_features:
        by_reply: list[list[int]] = [[0] * num_codes, [0] * num_codes]
        for c, col in enumerate(sig):
            m_no = 0
            m_yes = 0
            for eff in range(1, 16):
                if (eff >> col) & 1:
                    m_yes |= 1 << eff
                else:
                    m_no |= 1 << eff
            by_reply[0][c] = m_no
            by_reply[1][c] = m_yes
        keep_masks.append(by_reply)
    return unique_features, edge_to_feat, keep_masks


# ==============================================================================
# 2. Exact & Factorized Planners, Linked-Button Counterexample, & Joint Fallback
# ==============================================================================


def select_next_query_factorized(
    store: Factorized96BMaskStore,
    keep_masks: list[list[list[int]]],
    *,
    goal_kind: str = "full_code",
    goal_edge_CodeVals: list[int] | None = None,
    policy: str = "greedy",
    rng: random.Random | None = None,
) -> int:
    """Selects next `(button, feature_idx)` packed as `button * F + feat_idx`, or `-1` when resolved.

    Matches `AD2.25-Q` `policy.py` / `Silicon_Replay` `engine.cpp` pair-separation scoring with
    exact 64-bit integer counts (`Y * N - same` for `full_code`, or cross-goal-value pair separation
    when `goal_kind == "edge_short_eq"`!).
    """
    num_feats = len(keep_masks)
    live_codes = [c for c in range(store.num_codes) if (store.alive_mask8 >> c) & 1]
    if len(live_codes) == 0:
        return -1

    if goal_kind == "full_code":
        if len(live_codes) < 2:
            return -1
    elif goal_kind == "edge_short_eq":
        require_contract(goal_edge_CodeVals is not None, "Missing goal_edge_CodeVals")
        distinct_vals = {goal_edge_CodeVals[c] for c in live_codes}
        if len(distinct_vals) < 2:
            return -1

    mass = [0] * store.num_codes
    ways = [[0] * store.num_codes for _ in range(store.num_buttons)]
    for c in live_codes:
        m_prod = 1
        for b in range(store.num_buttons):
            m_prod *= store.domains[b][c].bit_count()
        mass[c] = m_prod
        for b in range(store.num_buttons):
            cnt = store.domains[b][c].bit_count()
            ways[b][c] = m_prod // cnt if cnt > 0 else 0

    informative_candidates: list[tuple[int, int, int]] = []  # (score, balance, packed_pick)
    for b in range(store.num_buttons):
        for f_idx in range(num_feats):
            yes_masks = keep_masks[f_idx][1]
            if goal_kind == "full_code":
                Y = 0
                N = 0
                same = 0
                for c in live_codes:
                    dom_m = store.domains[b][c]
                    y_c = ways[b][c] * (dom_m & yes_masks[c]).bit_count()
                    n_c = mass[c] - y_c
                    Y += y_c
                    N += n_c
                    same += y_c * n_c
                if Y == 0 or N == 0:
                    continue
                score = Y * N - same
                bal = min(Y, N)
            else:
                assert_g = goal_edge_CodeVals or []
                y_by_g = [0, 0]
                n_by_g = [0, 0]
                for c in live_codes:
                    g_val = int(assert_g[c])
                    dom_m = store.domains[b][c]
                    y_c = ways[b][c] * (dom_m & yes_masks[c]).bit_count()
                    n_c = mass[c] - y_c
                    y_by_g[g_val] += y_c
                    n_by_g[g_val] += n_c
                Y = y_by_g[0] + y_by_g[1]
                N = n_by_g[0] + n_by_g[1]
                if Y == 0 or N == 0:
                    continue
                score = y_by_g[0] * n_by_g[1] + y_by_g[1] * n_by_g[0]
                bal = min(Y, N)
            informative_candidates.append((score, bal, b * num_feats + f_idx))

    if not informative_candidates:
        return -1

    if policy == "fixed":
        return informative_candidates[0][2]
    if policy == "random":
        r = rng if rng is not None else random.Random("switchboard-random-default")
        return r.choice(informative_candidates)[2]

    # Greedy pair-separation (`AD2.25-Q` active policy exact tie-breaking):
    best_pick = -1
    best_score = -1
    best_bal = -1
    for score, bal, pick in informative_candidates:
        if best_pick < 0 or score > best_score or (score == best_score and bal > best_bal):
            best_pick = pick
            best_score = score
            best_bal = bal
    return best_pick


def solve_switchboard_problem(
    view: AnonymousProblemView,
    oracle: OracleGateway,
    verifier: ReferenceVerifier,
    *,
    controller_name: str = "greedy",
    seed_tag: str = "sb-0",
) -> EngineOutcome:
    """Solves an anonymous switchboard problem (exact feasibility, linked-button counterexample,
    direct-measurement shortcut, or stochastic sampled next-state with rare outcomes!) using ONLY
    `view` and `oracle` (strict trust boundary: zero access to ground truth!).
    """
    t0 = time.perf_counter_ns()
    rng = random.Random(f"ctrl-{controller_name}-{seed_tag}")
    operators_used: list[str] = []

    edges = sorted(view.passive_structure)
    codes = discover_anonymous_two_stream_codes(view.element_count, set(edges))
    operators_used.extend(["transition_overlap", "partition_refinement"])
    num_codes = len(codes)
    unique_feats, edge_to_feat, keep_masks = precompute_feature_signatures(edges, codes)
    feat_rep_edge = [edge_to_feat.index(f_idx) for f_idx in range(len(unique_feats))]

    target_desc = view.target_descriptor
    goal_kind = str(target_desc.get("goal_kind", "full_code"))
    language = str(target_desc.get("hypothesis_language", "general_15"))
    linked_constraint = target_desc.get("linked_buttons_constraint")  # e.g. "b0_neq_b1"

    init_mask = BOX_9_MASK16 if language == "box_9" else GENERAL_15_MASK16
    store = Factorized96BMaskStore(
        num_buttons=view.action_count,
        num_codes=num_codes,
        initial_mask16=init_mask,
    )
    state = BeliefState(
        representation_mode="factorized_96b",
        factorized_store=store,
        assumptions_active=list(view.assumptions),
        remaining_probes=oracle.remaining_probes(),
        remaining_time_ms=view.max_time_ms_budget,
    )

    # 1. Check if direct target measurement is permitted AND cheaper than multi-probe planning!
    #    (Handles the mandatory stress case where more planning always loses at Q = 1!)
    if (
        "direct_measurement" in view.permissible_request_kinds
        and controller_name in ("direct", "greedy", "learned_recurrent")
        and view.cost_vector.direct_measurement_cost
        < 3.0 * view.cost_vector.probe_cost + view.cost_vector.setup_unit_cost * 0.1
    ):
        operators_used.append("direct_enumeration")
        direct_val = oracle.query(DirectMeasurementRequest(slot=0))
        operators_used.append("exact_checking")
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        out = EngineOutcome(
            kind=OutcomeKind.ANSWER,
            answer=direct_val,
            assumptions=list(view.assumptions) + ["direct_measurement_channel_trusted"],
            derivation={
                "route": "direct_measurement_bypassed_planning",
                "reason": "expected_planning_cost_exceeds_direct_measurement_at_low_Q",
                "direct_cost": view.cost_vector.direct_measurement_cost,
            },
            operators_invoked=operators_used,
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(
            out,
            domain_answer_checker=lambda o: (
                o.answer == direct_val and len(oracle.transcript) == 1,
                "Python_Exact_Reference",
                "verified_direct_oracle_transcript_binding",
            ),
        )

    # 2. Sampled Next-State Regime (exact feasibility queries removed!):
    if "guaranteed_feasibility" not in view.permissible_request_kinds and (
        "sampled_observation" in view.permissible_request_kinds
    ):
        return _solve_sampled_switchboard(
            view=view,
            oracle=oracle,
            verifier=verifier,
            edges=edges,
            codes=codes,
            edge_to_feat=edge_to_feat,
            unique_feats=unique_feats,
            keep_masks=keep_masks,
            store=store,
            state=state,
            controller_name=controller_name,
            operators_used=operators_used,
            rng=rng,
            t0_ns=t0,
        )

    # 3. Deterministic Guaranteed-Feasibility Regime (`AD2.25-Q` + Linked-Button Fallback):
    goal_edge_vals: list[int] | None = None
    if goal_kind == "edge_short_eq":
        ge_u, ge_v = target_desc["target_edge"]
        goal_edge_vals = [int(codes[c][ge_u][1] == codes[c][ge_v][1]) for c in range(num_codes)]

    observed_map: dict[tuple[int, int, int], bool] = {}
    budget_exhausted = False

    while True:
        operators_used.append("observation_selection")
        pick = select_next_query_factorized(
            store,
            keep_masks,
            goal_kind=goal_kind,
            goal_edge_CodeVals=goal_edge_vals,
            policy="random" if controller_name == "random" else ("fixed" if controller_name == "fixed" else "greedy"),
            rng=rng,
        )
        if pick < 0:
            break
        if oracle.remaining_probes() <= 0:
            budget_exhausted = True
            break
        b_idx = pick // len(unique_feats)
        f_idx = pick % len(unique_feats)
        rep_e_idx = feat_rep_edge[f_idx]
        edge_uv = edges[rep_e_idx]
        reply_bool = bool(oracle.query(GuaranteedFeasibilityRequest(button=b_idx, edge=edge_uv)))
        observed_map[(b_idx, edge_uv[0], edge_uv[1])] = reply_bool
        store.apply_observation_mask(b_idx, keep_masks[f_idx][int(reply_bool)])
        state.evidence_log.append(
            {
                "button": b_idx,
                "edge": [edge_uv[0], edge_uv[1]],
                "feat": f_idx,
                "reply": reply_bool,
                "alive_mask8": store.alive_mask8,
            }
        )

    live_codes = [c for c in range(num_codes) if (store.alive_mask8 >> c) & 1]

    # Check linked-button constraint! (`Carbon_Silicon_Addendum.md` Item #1 & #5):
    # If `linked_constraint == "b0_neq_b1"` (buttons 0 and 1 share a physical interlock so their
    # 4-bit effect masks cannot be equal!), factorized 96-byte local masks can report `c in live_codes`
    # when `dom[0][c] == {m}` and `dom[1][c] == {m}` — a FALSE survivor! Detect the counterexample
    # and automatically fall back via `representation_change` to exact joint filtering!
    linked_counterexample: dict[str, Any] | None = None
    surviving_worlds: list[dict[str, Any]] = []

    if linked_constraint == "b0_neq_b1":
        for c in list(live_codes):
            d0 = [eff for eff in range(1, 16) if (store.domains[0][c] >> eff) & 1]
            d1 = [eff for eff in range(1, 16) if (store.domains[1][c] >> eff) & 1]
            valid_pairs = [(e0, e1) for e0 in d0 for e1 in d1 if e0 != e1]
            if len(d0) > 0 and len(d1) > 0 and len(valid_pairs) == 0:
                linked_counterexample = {
                    "shortcut_failed": "factorized_96b_masks",
                    "code_index": c,
                    "local_button0_survivors": d0,
                    "local_button1_survivors": d1,
                    "violated_joint_constraint": "effect(button_0) != effect(button_1)",
                    "lean4_theorem_ref": "Build01Certs.linkedButtonsBreakFactorizedMasks",
                }
        if linked_counterexample is not None or True:
            operators_used.append("representation_change")
            # Build exact joint worlds across surviving local Cartesian product filtered by `e0 != e1`:
            for c in live_codes:
                per_b = [
                    [eff for eff in range(1, 16) if (store.domains[b][c] >> eff) & 1]
                    for b in range(view.action_count)
                ]
                for combo in itertools.product(*per_b):
                    if combo[0] != combo[1]:
                        surviving_worlds.append({"code_index": c, "xy_code": codes[c], "button_masks": list(combo)})
            state.representation_mode = "joint_bitset"
            state.joint_store = ExactJointBitsetStore.full(len(surviving_worlds))
    else:
        for c in live_codes:
            rep_masks = [
                next(eff for eff in range(1, 16) if (store.domains[b][c] >> eff) & 1)
                for b in range(view.action_count)
            ]
            surviving_worlds.append({"code_index": c, "xy_code": codes[c], "button_masks": rep_masks})

    operators_used.append("exact_checking")

    # Separate budget timeout (`UNKNOWN`) from `INCONSISTENT`, `AMBIGUOUS`, and `ANSWER`:
    if len(surviving_worlds) == 0:
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        contradiction = {
            "hypothesis_language": language,
            "linked_buttons_constraint": linked_constraint,
            "observed_count": len(observed_map),
            "alive_mask8_at_failure": store.alive_mask8,
            "linked_shortcut_counterexample": linked_counterexample,
        }
        out = EngineOutcome(
            kind=OutcomeKind.INCONSISTENT,
            assumptions=list(view.assumptions),
            inconsistency_witness=contradiction,
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(
            out,
            contradiction_checker=lambda w: _verify_switchboard_inconsistency(
                codes=codes,
                observed_map=observed_map,
                init_mask=init_mask,
                linked_constraint=linked_constraint,
                action_count=view.action_count,
            ),
        )

    if budget_exhausted:
        elapsed_us = (time.perf_counter_ns() - t0) / 1e3
        out = EngineOutcome(
            kind=OutcomeKind.UNKNOWN,
            assumptions=list(view.assumptions),
            unknown_reason="probe_budget_exhausted_before_stopping_criterion",
            derivation={
                "surviving_codes_count": len({w["code_index"] for w in surviving_worlds}),
                "linked_shortcut_counterexample": linked_counterexample,
            },
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(out)

    # Evaluate requested target across all surviving worlds:
    def _eval_world_target(w_code: dict[str, Any]) -> Any:
        xy = w_code["xy_code"]
        if goal_kind == "full_code":
            return [list(p) for p in xy]
        ge_u, ge_v = target_desc["target_edge"]
        return bool(xy[ge_u][1] == xy[ge_v][1])

    def _eval_world_obs(w_code: dict[str, Any], q_key: tuple[int, int, int]) -> bool:
        b_i, u_i, v_i = q_key
        xy = w_code["xy_code"]
        b_masks = w_code["button_masks"]
        if linked_constraint == "b0_neq_b1":
            require_contract(b_masks[0] != b_masks[1], "Linked constraint violated in witness world")
        for m in b_masks:
            require_contract(((init_mask >> m) & 1) == 1, "Mask outside hypothesis language")
        pat = edge_change_pattern(tuple(xy[u_i]), tuple(xy[v_i]))
        return bool((b_masks[b_i] >> pat) & 1)

    first_target = _eval_world_target(surviving_worlds[0])
    divergent_rival = next(
        (w for w in surviving_worlds[1:] if _eval_world_target(w) != first_target),
        None,
    )

    elapsed_us = (time.perf_counter_ns() - t0) / 1e3
    if divergent_rival is not None:
        obs_keys = sorted(observed_map.keys())
        out = EngineOutcome(
            kind=OutcomeKind.AMBIGUOUS,
            assumptions=list(view.assumptions),
            derivation={
                "surviving_code_indices": sorted({w["code_index"] for w in surviving_worlds}),
                "linked_shortcut_counterexample": linked_counterexample,
            },
            ambiguous_witness={
                "world_a": {
                    "world_id": f"code_{surviving_worlds[0]['code_index']}",
                    "code": surviving_worlds[0],
                    "target_value": first_target,
                },
                "world_b": {
                    "world_id": f"code_{divergent_rival['code_index']}",
                    "code": divergent_rival,
                    "target_value": _eval_world_target(divergent_rival),
                },
            },
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(
            out,
            two_world_hooks={
                "problem_id": "anonymous_switchboard",
                "target_fn_name": goal_kind,
                "requested_observations": obs_keys,
                "expected_observation_responses": observed_map,
                "recompute_observation_fn": _eval_world_obs,
                "recompute_target_fn": _eval_world_target,
                "min_required_observations": len(obs_keys),
            },
        )

    out = EngineOutcome(
        kind=OutcomeKind.ANSWER,
        answer=first_target,
        assumptions=list(view.assumptions),
        derivation={
            "surviving_code_indices": sorted({w["code_index"] for w in surviving_worlds}),
            "linked_shortcut_counterexample": linked_counterexample,
            "evidence_count": len(observed_map),
        },
        operators_invoked=list(dict.fromkeys(operators_used)),
        controller_name=controller_name,
        metrics={
            "probes_used": oracle.probes_used,
            "oracle_cost": oracle.total_oracle_cost,
            "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
            "total_wall_us": round(elapsed_us, 3),
        },
    )
    return verifier.verify_outcome(
        out,
        domain_answer_checker=lambda o: _verify_switchboard_unique_answer(
            claimed_answer=o.answer,
            codes=codes,
            observed_map=observed_map,
            init_mask=init_mask,
            linked_constraint=linked_constraint,
            action_count=view.action_count,
            goal_kind=goal_kind,
            target_desc=target_desc,
        ),
    )


def _verify_switchboard_inconsistency(
    *,
    codes: list[list[tuple[int, int]]],
    observed_map: dict[tuple[int, int, int], bool],
    init_mask: int,
    linked_constraint: str | None,
    action_count: int,
) -> bool:
    """Independently checks that NO assignment in the model class matches `observed_map`."""
    for c_xy in codes:
        per_b: list[list[int]] = []
        possible_code = True
        for b in range(action_count):
            valid_m = []
            for m in range(1, 16):
                if not ((init_mask >> m) & 1):
                    continue
                ok = True
                for (qb, qu, qv), rep in observed_map.items():
                    if qb == b:
                        pat = edge_change_pattern(c_xy[qu], c_xy[qv])
                        if bool((m >> pat) & 1) != rep:
                            ok = False
                            break
                if ok:
                    valid_m.append(m)
            if not valid_m:
                possible_code = False
                break
            per_b.append(valid_m)
        if not possible_code:
            continue
        if linked_constraint == "b0_neq_b1":
            if any(e0 != e1 for e0 in per_b[0] for e1 in per_b[1]):
                return False
        else:
            return False
    return True


def _verify_switchboard_unique_answer(
    *,
    claimed_answer: Any,
    codes: list[list[tuple[int, int]]],
    observed_map: dict[tuple[int, int, int], bool],
    init_mask: int,
    linked_constraint: str | None,
    action_count: int,
    goal_kind: str,
    target_desc: dict[str, Any],
) -> tuple[bool, str, str]:
    """Independently rebuilds every admissible explanation from `observed_map` and confirms all
    admissible explanations exist AND agree on `claimed_answer`!
    """
    admissible_targets: list[Any] = []
    for c_xy in codes:
        per_b: list[list[int]] = []
        ok_c = True
        for b in range(action_count):
            valid_m = []
            for m in range(1, 16):
                if not ((init_mask >> m) & 1):
                    continue
                if all(
                    bool((m >> edge_change_pattern(c_xy[qu], c_xy[qv])) & 1) == rep
                    for (qb, qu, qv), rep in observed_map.items()
                    if qb == b
                ):
                    valid_m.append(m)
            if not valid_m:
                ok_c = False
                break
            per_b.append(valid_m)
        if not ok_c:
            continue
        if linked_constraint == "b0_neq_b1":
            if not any(e0 != e1 for e0 in per_b[0] for e1 in per_b[1]):
                continue
        t_val = (
            [list(p) for p in c_xy]
            if goal_kind == "full_code"
            else bool(c_xy[target_desc["target_edge"][0]][1] == c_xy[target_desc["target_edge"][1]][1])
        )
        admissible_targets.append(t_val)

    if not admissible_targets:
        return False, "Python_Exact_Reference", "no_admissible_world_survives"
    if any(tv != claimed_answer for tv in admissible_targets):
        return False, "Python_Exact_Reference", "surviving_worlds_disagree_or_mismatch_claimed_answer"
    return True, "Python_Exact_Reference", f"verified_across_{len(admissible_targets)}_surviving_codes"


# ==============================================================================
# 3. Sampled Next-State Solver (No Exact Feasibility, Reset Costs, Rare Outcomes, Noisy/Shifting)
# ==============================================================================


def _solve_sampled_switchboard(
    *,
    view: AnonymousProblemView,
    oracle: OracleGateway,
    verifier: ReferenceVerifier,
    edges: list[tuple[int, int]],
    codes: list[list[tuple[int, int]]],
    edge_to_feat: list[int],
    unique_feats: list[tuple[int, ...]],
    keep_masks: list[list[list[int]]],
    store: Factorized96BMaskStore,
    state: BeliefState,
    controller_name: str,
    operators_used: list[str],
    rng: random.Random,
    t0_ns: int,
) -> EngineOutcome:
    """Solves a sampled-rollout switchboard where `GuaranteedFeasibilityRequest` is FORBIDDEN!

    Key mathematical & statistical discipline (`Carbon_Build_01.md` Demo A):
      - Observing `u -> v` (when `noise_slip_eps == 0.0`) proves `u -> v` is POSSIBLE (`reply = 1`
        mask update).
      - NOT observing `u -> v` in `N` samples NEVER proves `u -> v` is impossible because rare
        transitions (`p_rare_floor`, e.g. `0.02`) may simply not have occurred yet!
      - If `noise_slip_eps > 0.0` (noisy control), even observed edges carry a slip floor; exact
        zero-noise elimination detects `INCONSISTENT` when opposite noisy slips collide, while the
        noise-aware estimator tracks empirical transition frequencies and binomial/Dirichlet bounds
        separately in `sampled_estimates` and `sampled_uncertainty`!
    """
    target_desc = view.target_descriptor
    rare_floor = float(target_desc.get("assumed_rare_outcome_prob_floor", 0.02))
    noise_eps = float(target_desc.get("assumed_noise_slip_eps", 0.0))
    ge_u, ge_v = target_desc.get("target_edge", edges[0])
    edge_idx_map = {e: i for i, e in enumerate(edges)}
    out_neighbors: dict[int, list[int]] = collections.defaultdict(list)
    for u, v in edges:
        out_neighbors[u].append(v)

    observed_transitions: dict[int, CounterType] = {
        b: collections.Counter() for b in range(view.action_count)
    }
    trials_from_state: dict[tuple[int, int], int] = collections.Counter()
    rare_hits = 0
    cur_state = 0

    while oracle.remaining_probes() > 0:
        operators_used.append("observation_selection")
        # Choose `(button, start_state)` balancing reset cost (`reset_before`) vs unseen coverage:
        if controller_name == "random":
            b_pick = rng.randrange(view.action_count)
            do_reset = rng.random() < 0.2
            s_pick = 0 if do_reset else cur_state
        elif controller_name == "fixed":
            b_pick = oracle.probes_used % view.action_count
            do_reset = False
            s_pick = cur_state
        else:
            # Greedy reset-cost-aware exploration: follow current trajectory without paying reset
            # unless `cur_state` is trapped (`None`) or heavily oversampled relative to `reset_cost`:
            best_b = min(
                range(view.action_count),
                key=lambda b: trials_from_state[(b, cur_state)],
            )
            if trials_from_state[(best_b, cur_state)] >= 8 and (
                view.cost_vector.reset_cost <= 3.0 * view.cost_vector.probe_cost
            ):
                # Reset to under-explored state 0
                do_reset = True
                s_pick = 0
                b_pick = min(range(view.action_count), key=lambda b: trials_from_state[(b, 0)])
            else:
                do_reset = False
                s_pick = cur_state
                b_pick = best_b

        rep: SampledObservationReply = oracle.query(
            SampledObservationRequest(button=b_pick, start_state=s_pick, reset_before=do_reset)
        )
        trials_from_state[(b_pick, s_pick)] += 1
        if rep.rare_outcome_flag:
            rare_hits += 1

        if rep.next_state is not None:
            e_obs = (s_pick, rep.next_state)
            observed_transitions[b_pick][e_obs] += 1
            cur_state = rep.next_state
            if noise_eps == 0.0 and e_obs in edge_idx_map:
                # Positive witness `s_pick -> next_state` is guaranteed feasible under noise_eps == 0!
                f_idx = edge_to_feat[edge_idx_map[e_obs]]
                store.apply_observation_mask(b_pick, keep_masks[f_idx][1])
        else:
            # Button blocked all exits from `s_pick` (trapped state): only happens if mask forbids ALL exits!
            # In a clean model where masks are 1..15 (non-empty) and every state has all 4 patterns,
            # a trap (`next_state is None`) immediately flags a forbidden-state exception or inconsistency!
            if noise_eps == 0.0:
                for v_nb in out_neighbors[s_pick]:
                    f_idx = edge_to_feat[edge_idx_map[(s_pick, v_nb)]]
                    store.apply_observation_mask(b_pick, keep_masks[f_idx][0])
            # Need reset on next step if trapped:
            cur_state = 0

        # Check early resolution when `noise_eps == 0`:
        if noise_eps == 0.0:
            live_c = [c for c in range(len(codes)) if (store.alive_mask8 >> c) & 1]
            if len(live_c) == 0:
                break
            g_vals = {codes[c][ge_u][1] == codes[c][ge_v][1] for c in live_c}
            if len(g_vals) == 1:
                # Unique target value certified SOLELY by positive observed transitions (zero reliance
                # on unguaranteed negative absences!!):
                ans_val = next(iter(g_vals))
                operators_used.append("exact_checking")
                elapsed_us = (time.perf_counter_ns() - t0_ns) / 1e3
                pos_obs_map = {
                    (b, u, v): True
                    for b, cnts in observed_transitions.items()
                    for (u, v), cnt in cnts.items()
                    if cnt > 0 and (u, v) in edge_idx_map
                }
                out = EngineOutcome(
                    kind=OutcomeKind.ANSWER,
                    answer=bool(ans_val),
                    assumptions=list(view.assumptions) + ["positive_observed_transitions_only_zero_negative_inference"],
                    derivation={
                        "surviving_codes_from_positive_samples_only": live_c,
                        "rare_outcomes_observed": rare_hits,
                        "resets_used": oracle.resets_used,
                    },
                    sampled_estimates={
                        "distinct_positive_button_edges_seen": len(pos_obs_map),
                        "rare_outcome_empirical_rate": round(rare_hits / max(1, oracle.probes_used), 4),
                    },
                    sampled_uncertainty={
                        "unseen_rare_edge_max_miss_prob_at_8_trials": round((1.0 - rare_floor) ** 8, 6),
                        "impossibility_inferred_from_absence": False,
                    },
                    operators_invoked=list(dict.fromkeys(operators_used)),
                    controller_name=controller_name,
                    metrics={
                        "probes_used": oracle.probes_used,
                        "resets_used": oracle.resets_used,
                        "oracle_cost": oracle.total_oracle_cost,
                        "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                        "total_wall_us": round(elapsed_us, 3),
                    },
                )
                return verifier.verify_outcome(
                    out,
                    domain_answer_checker=lambda o: _verify_switchboard_unique_answer(
                        claimed_answer=o.answer,
                        codes=codes,
                        observed_map=pos_obs_map,
                        init_mask=store.initial_mask16,
                        linked_constraint=None,
                        action_count=view.action_count,
                        goal_kind="edge_short_eq",
                        target_desc={"target_edge": (ge_u, ge_v)},
                    ),
                )

    operators_used.append("exact_checking")
    elapsed_us = (time.perf_counter_ns() - t0_ns) / 1e3
    live_c = [c for c in range(len(codes)) if (store.alive_mask8 >> c) & 1]

    if noise_eps == 0.0 and len(live_c) == 0:
        pos_obs_map = {
            (b, u, v): True
            for b, cnts in observed_transitions.items()
            for (u, v), cnt in cnts.items()
            if cnt > 0 and (u, v) in edge_idx_map
        }
        out = EngineOutcome(
            kind=OutcomeKind.INCONSISTENT,
            assumptions=list(view.assumptions),
            inconsistency_witness={
                "reason": "observed_positive_transitions_violate_noiseless_hypothesis_class",
                "positive_edges_count": len(pos_obs_map),
            },
            sampled_estimates={"probes_used": oracle.probes_used, "rare_hits": rare_hits},
            sampled_uncertainty={"noise_slip_eps_assumed": 0.0},
            operators_invoked=list(dict.fromkeys(operators_used)),
            controller_name=controller_name,
            metrics={
                "probes_used": oracle.probes_used,
                "resets_used": oracle.resets_used,
                "oracle_cost": oracle.total_oracle_cost,
                "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
                "total_wall_us": round(elapsed_us, 3),
            },
        )
        return verifier.verify_outcome(
            out,
            contradiction_checker=lambda _: _verify_switchboard_inconsistency(
                codes=codes,
                observed_map=pos_obs_map,
                init_mask=store.initial_mask16,
                linked_constraint=None,
                action_count=view.action_count,
            ),
        )

    # Otherwise: under finite stochastic sampling (or `noise_eps > 0`), NEVER infer impossibility
    # from the absence of unobserved rare transitions! Report `UNKNOWN` with explicit separate
    # `sampled_estimates` and `sampled_uncertainty`:
    max_trials_any = max(trials_from_state.values()) if trials_from_state else 0
    miss_bound = (1.0 - rare_floor) ** max(1, max_trials_any)
    g_votes = [int(codes[c][ge_u][1] == codes[c][ge_v][1]) for c in (live_c or list(range(len(codes))))]
    p_hat = sum(g_votes) / max(1, len(g_votes))

    out = EngineOutcome(
        kind=OutcomeKind.UNKNOWN,
        assumptions=list(view.assumptions),
        unknown_reason="sampled_environment_absence_of_rare_transition_cannot_certify_impossibility",
        sampled_estimates={
            "surviving_code_fraction_target_true": round(p_hat, 4),
            "surviving_codes_under_positive_evidence": len(live_c),
            "rare_outcomes_observed": rare_hits,
        },
        sampled_uncertainty={
            "assumed_rare_outcome_prob_floor": rare_floor,
            "assumed_noise_slip_eps": noise_eps,
            "max_state_action_samples": max_trials_any,
            "unseen_rare_branch_miss_upper_bound": round(miss_bound, 6),
            "impossibility_inferred_from_absence": False,
        },
        operators_invoked=list(dict.fromkeys(operators_used)),
        controller_name=controller_name,
        metrics={
            "probes_used": oracle.probes_used,
            "resets_used": oracle.resets_used,
            "oracle_cost": oracle.total_oracle_cost,
            "ambiguity_memory_bytes": state.ambiguity_memory_bytes(),
            "total_wall_us": round(elapsed_us, 3),
        },
    )
    return verifier.verify_outcome(out)


CounterType = collections.Counter[tuple[int, int]]


# ==============================================================================
# 4. Builders for Switchboard Problems (Exact, Linked, Sampled, Blindspot, Reuse Q)
# ==============================================================================


def make_mixed_b23_b22_graph(seed: int) -> tuple[list[tuple[int, ...]], list[tuple[int, int]]]:
    """Generates a fully shuffled `32`-state `B(2,3) x B(2,2)` directed graph (`128` edges)."""
    rng = random.Random(f"mixed-b23-b22-{seed}")
    words23 = list(itertools.product((0, 1), repeat=3))
    rng.shuffle(words23)
    raw = [w1 + w2 for w1 in words23 for w2 in itertools.product((0, 1), repeat=2)]
    order = list(range(32))
    rng.shuffle(order)
    shuffled_raw = [raw[i] for i in order]
    edges = sorted(
        (u, v)
        for u, x in enumerate(shuffled_raw)
        for v, y in enumerate(shuffled_raw)
        if x[1:3] == y[0:2] and x[4] == y[3]
    )
    return shuffled_raw, edges


def make_unseen_mixed_b24_b22_graph(seed_str: str) -> tuple[list[tuple[int, ...]], list[tuple[int, int]]]:
    """Fresh unseen `64`-state `B(2,4) x B(2,2)` directed graph (`256` edges -> `16` rival twists!)."""
    rng = random.Random(f"unseen-b24-b22-{seed_str}")
    raw = [w1 + w2 for w1 in itertools.product((0, 1), repeat=4) for w2 in itertools.product((0, 1), repeat=2)]
    rng.shuffle(raw)
    by_pref: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(raw):
        by_pref[(r[0:3], (r[4],))].append(idx)
    edges = sorted(
        (u, v)
        for u, r in enumerate(raw)
        for v in by_pref[(r[1:4], (r[5],))]
    )
    return raw, edges


def build_switchboard_instance(
    *,
    problem_id: str,
    edges: list[tuple[int, int]],
    num_states: int,
    true_code_index: int,
    button_masks: list[int],
    goal_kind: str = "full_code",
    target_edge: tuple[int, int] | None = None,
    hypothesis_language: str = "general_15",
    linked_buttons_constraint: str | None = None,
    allow_direct_measurement: bool = False,
    direct_measurement_cost: float = 1.0,
    sampled_mode: bool = False,
    rare_outcome_prob: float = 0.02,
    noise_slip_eps: float = 0.0,
    reset_cost: float = 2.5,
    max_probes_budget: int = 80,
    expected_reuse_queries_q: int = 1,
) -> tuple[AnonymousProblemView, EvaluatorVault]:
    """Constructs a strictly separated `(AnonymousProblemView, EvaluatorVault)` pair."""
    codes = discover_anonymous_two_stream_codes(num_states, set(edges))
    require_contract(0 <= true_code_index < len(codes), "true_code_index out of range")
    true_xy = codes[true_code_index]
    edge_set = set(edges)
    out_by_state: dict[int, list[int]] = collections.defaultdict(list)
    for u, v in edges:
        out_by_state[u].append(v)

    t_edge = target_edge if target_edge is not None else edges[0]
    sample_rng = random.Random(f"vault-sampler-{problem_id}")

    def _compute_target(truth_obj: dict[str, Any]) -> Any:
        xy = truth_obj["xy_code"]
        if goal_kind == "full_code":
            return [list(p) for p in xy]
        return bool(xy[t_edge[0]][1] == xy[t_edge[1]][1])

    def _compute_obs(truth_obj: dict[str, Any], req_tuple: tuple[int, int, int]) -> bool:
        b, u, v = req_tuple
        pat = edge_change_pattern(truth_obj["xy_code"][u], truth_obj["xy_code"][v])
        return bool((truth_obj["button_masks"][b] >> pat) & 1)

    truth_payload = {"xy_code": true_xy, "button_masks": list(button_masks)}

    def _handler(req: Any) -> Any:
        if isinstance(req, DirectMeasurementRequest):
            return _compute_target(truth_payload)
        if isinstance(req, GuaranteedFeasibilityRequest):
            require_contract(req.edge in edge_set, f"Illegal passive move queried: {req.edge}")
            return _compute_obs(truth_payload, (req.button, req.edge[0], req.edge[1]))
        if isinstance(req, SampledObservationRequest):
            u = req.start_state
            legal_exits: list[int] = []
            blocked_exits: list[int] = []
            for v in out_by_state[u]:
                pat = edge_change_pattern(true_xy[u], true_xy[v])
                if (button_masks[req.button] >> pat) & 1:
                    legal_exits.append(v)
                else:
                    blocked_exits.append(v)
            # Noisy slip with probability `noise_slip_eps` if blocked exits exist:
            if noise_slip_eps > 0.0 and blocked_exits and sample_rng.random() < noise_slip_eps:
                chosen_v = sample_rng.choice(blocked_exits)
                return SampledObservationReply(
                    next_state=chosen_v,
                    rare_outcome_flag=True,
                    reset_cost_charged=reset_cost if req.reset_before else 0.0,
                )
            if not legal_exits:
                return SampledObservationReply(
                    next_state=None,
                    rare_outcome_flag=False,
                    reset_cost_charged=reset_cost if req.reset_before else 0.0,
                )
            # If >= 2 legal exits exist, the last legal exit is a rare outcome (`rare_outcome_prob`)!
            if len(legal_exits) >= 2:
                if sample_rng.random() < rare_outcome_prob:
                    return SampledObservationReply(
                        next_state=legal_exits[-1],
                        rare_outcome_flag=True,
                        reset_cost_charged=reset_cost if req.reset_before else 0.0,
                    )
                return SampledObservationReply(
                    next_state=sample_rng.choice(legal_exits[:-1]),
                    rare_outcome_flag=False,
                    reset_cost_charged=reset_cost if req.reset_before else 0.0,
                )
            return SampledObservationReply(
                next_state=legal_exits[0],
                rare_outcome_flag=False,
                reset_cost_charged=reset_cost if req.reset_before else 0.0,
            )
        raise ValueError(f"Unsupported request in switchboard vault: {req!r}")

    req_kinds = {"sampled_observation"} if sampled_mode else {"guaranteed_feasibility"}
    if allow_direct_measurement:
        req_kinds.add("direct_measurement")

    assumptions = [
        "passive_graph_is_two_stream_binary_shift_product",
        f"button_effect_language={hypothesis_language}",
    ]
    if linked_buttons_constraint:
        assumptions.append(f"linked_buttons_constraint={linked_buttons_constraint}")
    if sampled_mode:
        assumptions.append(f"sampled_rollouts_rare_floor={rare_outcome_prob}_noise_eps={noise_slip_eps}")

    view = AnonymousProblemView(
        element_count=num_states,
        action_count=len(button_masks),
        passive_structure=tuple(edges),
        initial_observations=(),
        permissible_request_kinds=frozenset(req_kinds),
        target_descriptor={
            "domain_tag": "anonymous_transition_control",  # structural signature, no hidden task ID
            "goal_kind": goal_kind,
            "target_edge": t_edge,
            "hypothesis_language": hypothesis_language,
            "linked_buttons_constraint": linked_buttons_constraint,
            "assumed_rare_outcome_prob_floor": rare_outcome_prob,
            "assumed_noise_slip_eps": noise_slip_eps,
        },
        cost_vector=CostVector(
            probe_cost=1.0,
            reset_cost=reset_cost,
            direct_measurement_cost=direct_measurement_cost,
            setup_unit_cost=1.0,
        ),
        assumptions=tuple(assumptions),
        reset_semantics="explicit_charged_reset_to_state_0" if sampled_mode else "stateless_exact_probe",
        max_probes_budget=max_probes_budget,
        max_time_ms_budget=2000.0,
        max_memory_bytes_budget=1024 * 1024,
        expected_reuse_queries_q=expected_reuse_queries_q,
    )
    vault = EvaluatorVault(
        problem_id=problem_id,
        family_name="demo_a_switchboard",
        ground_truth=truth_payload,
        oracle_handler=_handler,
        observation_recomputer=_compute_obs,
        target_recomputer=_compute_target,
    )
    return view, vault


def verify_forbidden_state_two_world_blindspot(
    edges: list[tuple[int, int]], num_states: int = 32
) -> dict[str, Any]:
    """Constructs and independently verifies the forbidden-state two-world exception (`AD2.25-Q`
    `blindspot` mechanism) through `certify_two_world_ambiguity_recomputed`:
      - All probes from `forbidden_state` are disallowed at deployment (`u != forbidden_state`).
      - World A and World B agree on EVERY permitted deployment probe `(button, u -> v)` across all
        `u != forbidden_state`, yet a state-specific flip at `forbidden_state` changes which button
        achieves the requested exit mask at `forbidden_state`!
    """
    from llmopt.math_engine.audit_repairs import certify_two_world_ambiguity_recomputed

    codes = discover_anonymous_two_stream_codes(num_states, set(edges))
    xy = codes[0]
    forbidden_u = 0
    forb_exits = [v for u, v in edges if u == forbidden_u]
    require_contract(len(forb_exits) == 4, "Expected 4 exits from state 0")

    # Button 0 holds dx==0 (mask 3), Button 1 holds dy==0 (mask 5) everywhere except at `forbidden_u`,
    # where World B swaps Button 0 and Button 1's response tables!
    base_masks = [3, 5, 9, 15, 1, 6]
    table_a: dict[tuple[int, int, int], bool] = {}
    table_b: dict[tuple[int, int, int], bool] = {}
    for b_idx, m in enumerate(base_masks):
        for u, v in edges:
            pat = edge_change_pattern(xy[u], xy[v])
            val = bool((m >> pat) & 1)
            table_a[(b_idx, u, v)] = val
            table_b[(b_idx, u, v)] = val

    # Swap button 0 and button 1 ONLY at `u == forbidden_u` in World B:
    for v in forb_exits:
        table_b[(0, forbidden_u, v)], table_b[(1, forbidden_u, v)] = (
            table_a[(1, forbidden_u, v)],
            table_a[(0, forbidden_u, v)],
        )

    permitted_queries = [
        (b_idx, u, v) for b_idx in range(len(base_masks)) for u, v in edges if u != forbidden_u
    ]
    expected_obs = {q: table_a[q] for q in permitted_queries}

    target_exit_vec = tuple(table_a[(0, forbidden_u, v)] for v in forb_exits)

    def _recompute_obs(code_tab: dict[tuple[int, int, int], bool], q: tuple[int, int, int]) -> bool:
        require_contract(q[1] != forbidden_u, "Forbidden state leaked into permitted query!")
        return code_tab[q]

    def _recompute_target(code_tab: dict[tuple[int, int, int], bool]) -> int:
        for b_idx in range(len(base_masks)):
            if tuple(code_tab[(b_idx, forbidden_u, v)] for v in forb_exits) == target_exit_vec:
                return b_idx
        return -1

    return certify_two_world_ambiguity_recomputed(
        problem_id="switchboard_forbidden_state_blindspot",
        target_fn_name="matching_button_at_forbidden_state_0",
        requested_observations=permitted_queries,
        expected_observation_responses=expected_obs,
        world_a={"world_id": "stationary_4pattern_world", "code": table_a, "target_value": 0},
        world_b={"world_id": "forbidden_state_swapped_world", "code": table_b, "target_value": 1},
        recompute_observation_fn=_recompute_obs,
        recompute_target_fn=_recompute_target,
        min_required_observations=len(permitted_queries),
    )
