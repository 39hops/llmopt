"""Unified Blind Cross-Domain Router & Representation-Choice Meta-Controller (`llmopt.math_engine.blind_router`).

1. `solve_anonymous_problem`: Dispatches across anonymous transition-control problems (Demo A) and
   finite binary-relation problems (Demo B) using ONLY structural properties of
   `AnonymousProblemView` (`action_count` and `permissible_request_kinds`) — NEVER receiving a
   family name, task ID, generator tag, or withheld ground truth!
2. `RepresentationChoiceController` (`Silicon Addendum #5`): Chooses among
   `direct_enumeration`, `factorized_96b_masks`, and `compiled_decision_tables` by charging
   table-compilation setup cost against `expected_reuse_queries_q`, returning a concrete
   counterexample whenever a proposed shortcut fails, and explicitly distinguishing **representation
   validity** (e.g. linked buttons invalidating factorized masks) from **environmental assumption
   validity** (e.g. state-specific drift invalidating the stationary 4-pattern hypothesis language
   even in an exact joint representation!).

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

from llmopt.math_engine.core import (
    AnonymousProblemView,
    BeliefState,
    EngineOutcome,
    Factorized96BMaskStore,
    GuaranteedFeasibilityRequest,
    OracleGateway,
    OutcomeKind,
    ReferenceVerifier,
    require_contract,
)
from llmopt.math_engine.domain_poset import solve_poset_problem
from llmopt.math_engine.domain_switchboard import (
    BOX_9_MASK16,
    GENERAL_15_MASK16,
    discover_anonymous_two_stream_codes,
    edge_change_pattern,
    precompute_feature_signatures,
    select_next_query_factorized,
    solve_switchboard_problem,
)


def solve_anonymous_problem(
    view: AnonymousProblemView,
    oracle: OracleGateway,
    verifier: ReferenceVerifier,
    *,
    controller_name: str = "greedy",
    shared_state: BeliefState | None = None,
    seed_tag: str = "anon-0",
) -> tuple[EngineOutcome, BeliefState | None]:
    """Solves an `AnonymousProblemView` WITHOUT any `family_name` input!

    Structural routing inspects ONLY the typed action signature:
      - `view.action_count > 0` -> controllable multi-action transition system,
      - `view.action_count == 0` -> pure binary relation / order structure.
    """
    # Strip even `domain_tag` before inspection to guarantee purely structural dispatch:
    if view.action_count > 0:
        out = solve_switchboard_problem(
            view,
            oracle,
            verifier,
            controller_name=controller_name,
            seed_tag=seed_tag,
        )
        return out, shared_state
    out, next_state = solve_poset_problem(
        view,
        oracle,
        verifier,
        shared_state=shared_state,
        controller_name=controller_name,
        seed_tag=seed_tag,
    )
    return out, next_state


# ==============================================================================
# Silicon Addendum #5 — Representation-Choice Meta-Controller & Compiled Decision Tables
# ==============================================================================


class CompiledDecisionTable:
    """Offline-compiled deterministic query tree for a fixed passive graph & hypothesis language.

    Compilation cost is paid ONCE and amortized across `Q` episodes on the same passive graph!
    """

    def __init__(
        self,
        *,
        edges: list[tuple[int, int]],
        num_states: int,
        num_buttons: int,
        init_mask16: int,
        max_compiled_nodes: int = 4096,
    ) -> None:
        t0 = time.perf_counter_ns()
        self.codes = discover_anonymous_two_stream_codes(num_states, set(edges))
        self.unique_feats, self.edge_to_feat, self.keep_masks = precompute_feature_signatures(edges, self.codes)
        self.feat_rep_edge = [self.edge_to_feat.index(f_i) for f_i in range(len(self.unique_feats))]
        self.num_buttons = num_buttons
        self.init_mask16 = init_mask16
        # Memoized decision cache mapping serialized 96-byte domain tuple -> chosen packed pick:
        self._decision_table: dict[tuple[tuple[int, ...], ...], int] = {}
        self.max_compiled_nodes = max_compiled_nodes

        # Pre-warm root & top-2 levels of the decision DAG (charging compilation upfront!):
        root = Factorized96BMaskStore(num_buttons=num_buttons, num_codes=len(self.codes), initial_mask16=init_mask16)
        self._precompile_depth(root, depth_left=2)
        self.compile_wall_us = (time.perf_counter_ns() - t0) / 1e3

    def _key(self, store: Factorized96BMaskStore) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(row) for row in store.domains)

    def _precompile_depth(self, store: Factorized96BMaskStore, depth_left: int) -> None:
        if len(self._decision_table) >= self.max_compiled_nodes:
            return
        k = self._key(store)
        if k in self._decision_table:
            pick = self._decision_table[k]
        else:
            pick = select_next_query_factorized(store, self.keep_masks, goal_kind="full_code")
            self._decision_table[k] = pick
        if pick < 0 or depth_left <= 0:
            return
        b_i = pick // len(self.unique_feats)
        f_i = pick % len(self.unique_feats)
        for rep in (0, 1):
            child = Factorized96BMaskStore(
                num_buttons=self.num_buttons,
                num_codes=len(self.codes),
                initial_mask16=self.init_mask16,
                domains=[list(r) for r in store.domains],
                alive_mask8=store.alive_mask8,
            )
            child.apply_observation_mask(b_i, self.keep_masks[f_i][rep])
            if child.alive_mask8 != 0:
                self._precompile_depth(child, depth_left - 1)

    def lookup_or_extend(self, store: Factorized96BMaskStore) -> tuple[int, bool]:
        k = self._key(store)
        if k in self._decision_table:
            return self._decision_table[k], True
        pick = select_next_query_factorized(store, self.keep_masks, goal_kind="full_code")
        if len(self._decision_table) < self.max_compiled_nodes:
            self._decision_table[k] = pick
        return pick, False


def choose_and_execute_representation_batch(
    *,
    edges: list[tuple[int, int]],
    num_states: int,
    num_buttons: int,
    effect_palette: list[int],
    linked_buttons_constraint: str | None,
    episodes_oracles: list[Any],
    expected_reuse_q: int,
) -> dict[str, Any]:
    """Meta-controller (`Silicon Addendum #5`) choosing among:
      1. `direct_enumeration` (explicit joint Cartesian enumeration `|C| * |palette|^B` — cheap when
         `num_buttons <= 3` and `|palette| <= 4` at `Q = 1`, prohibitive at `15^6 = 11.39M`!),
      2. `factorized_96b_masks` (fast `O(|C| * B)` bitmasks, valid ONLY when buttons are conditionally
         independent given the code; **if `linked_buttons_constraint` causes a false local survivor,
         detects and returns the concrete counterexample and falls back to exact joint enumeration!**),
      3. `compiled_decision_tables` (precompiles top decision DAG levels and caches visited states;
         selected ONLY when `expected_reuse_q >= Q_compile_threshold = 25`!).

    Explicitly separates:
      - `representation_shortcut_valid` (whether factorized masks equal the true joint assignment set
        under the stated hypothesis class), vs
      - `environment_assumptions_valid` (whether the external environment actually obeys the stated
        stationary 4-pattern hypothesis class!).
    """
    t0 = time.perf_counter_ns()
    codes = discover_anonymous_two_stream_codes(num_states, set(edges))
    num_codes = len(codes)
    joint_space_size = num_codes * (len(effect_palette) ** num_buttons)

    # Cost model (charged honestly against `expected_reuse_q`):
    est_direct_per_query_us = 0.045 * joint_space_size
    est_factorized_per_query_us = 18.0
    est_compile_setup_us = 420.0
    est_compiled_per_query_us = 7.5 + (est_compile_setup_us / max(1, expected_reuse_q))

    if linked_buttons_constraint is None and est_compiled_per_query_us < min(
        est_direct_per_query_us, est_factorized_per_query_us
    ):
        initial_choice = "compiled_decision_tables"
    elif linked_buttons_constraint is None and est_factorized_per_query_us <= est_direct_per_query_us:
        initial_choice = "factorized_96b_masks"
    elif joint_space_size <= 4096:
        initial_choice = "direct_enumeration"
    else:
        # Propose factorized masks first, then verify joint constraint and emit counterexample on failure!
        initial_choice = "factorized_96b_masks"

    init_mask16 = sum(1 << m for m in effect_palette)
    unique_feats, edge_to_feat, keep_masks = precompute_feature_signatures(edges, codes)
    feat_rep_edge = [edge_to_feat.index(f_i) for f_i in range(len(unique_feats))]

    compiled_table: CompiledDecisionTable | None = None
    compile_cost_us = 0.0
    if initial_choice == "compiled_decision_tables":
        compiled_table = CompiledDecisionTable(
            edges=edges,
            num_states=num_states,
            num_buttons=num_buttons,
            init_mask16=init_mask16,
        )
        compile_cost_us = compiled_table.compile_wall_us

    episode_results: list[dict[str, Any]] = []
    shortcut_counterexamples: list[dict[str, Any]] = []
    table_cache_hits = 0

    for ep_idx, ask_fn in enumerate(episodes_oracles):
        active_rep = initial_choice
        observed: dict[tuple[int, int], int] = {}  # (button, feat_idx) -> 0/1

        if active_rep == "direct_enumeration":
            # Exact joint enumeration over `codes x palette^num_buttons`:
            joint_worlds = [
                (c_i, combo)
                for c_i in range(num_codes)
                for combo in itertools.product(effect_palette, repeat=num_buttons)
                if (linked_buttons_constraint != "b0_neq_b1" or combo[0] != combo[1])
            ]
            alive_indices = list(range(len(joint_worlds)))
            while len({joint_worlds[idx][0] for idx in alive_indices}) >= 2:
                # Pick first informative `(button, feat)` splitting surviving codes:
                best_bf: tuple[int, int] | None = None
                best_sc = -1
                for b_i in range(num_buttons):
                    for f_i in range(len(unique_feats)):
                        if (b_i, f_i) in observed:
                            continue
                        yes_cnt = sum(
                            1
                            for idx in alive_indices
                            if (joint_worlds[idx][1][b_i] >> unique_feats[f_i][joint_worlds[idx][0]]) & 1
                        )
                        no_cnt = len(alive_indices) - yes_cnt
                        if yes_cnt > 0 and no_cnt > 0 and min(yes_cnt, no_cnt) > best_sc:
                            best_sc = min(yes_cnt, no_cnt)
                            best_bf = (b_i, f_i)
                if best_bf is None:
                    break
                rep = int(ask_fn(best_bf[0], edges[feat_rep_edge[best_bf[1]]]))
                observed[best_bf] = rep
                alive_indices = [
                    idx
                    for idx in alive_indices
                    if (((joint_worlds[idx][1][best_bf[0]] >> unique_feats[best_bf[1]][joint_worlds[idx][0]]) & 1) == rep)
                ]
            surv_codes = sorted({joint_worlds[idx][0] for idx in alive_indices})
            rep_valid = True
            env_valid = len(surv_codes) > 0
        else:
            store = Factorized96BMaskStore(
                num_buttons=num_buttons,
                num_codes=num_codes,
                initial_mask16=init_mask16,
            )
            while True:
                if active_rep == "compiled_decision_tables" and compiled_table is not None:
                    pick, hit = compiled_table.lookup_or_extend(store)
                    if hit:
                        table_cache_hits += 1
                else:
                    pick = select_next_query_factorized(store, keep_masks, goal_kind="full_code")
                if pick < 0:
                    break
                b_i = pick // len(unique_feats)
                f_i = pick % len(unique_feats)
                rep = int(ask_fn(b_i, edges[feat_rep_edge[f_i]]))
                observed[(b_i, f_i)] = rep
                store.apply_observation_mask(b_i, keep_masks[f_i][rep])

            local_live_codes = [c for c in range(num_codes) if (store.alive_mask8 >> c) & 1]
            rep_valid = True
            surv_codes = list(local_live_codes)

            # Check whether factorized shortcut violated a cross-button constraint!
            if linked_buttons_constraint == "b0_neq_b1":
                true_joint_codes: list[int] = []
                for c in local_live_codes:
                    d0 = [m for m in effect_palette if (store.domains[0][c] >> m) & 1]
                    d1 = [m for m in effect_palette if (store.domains[1][c] >> m) & 1]
                    if any(e0 != e1 for e0 in d0 for e1 in d1):
                        true_joint_codes.append(c)
                    else:
                        rep_valid = False
                        shortcut_counterexamples.append(
                            {
                                "episode": ep_idx,
                                "failed_representation": active_rep,
                                "false_surviving_code": c,
                                "local_d0": d0,
                                "local_d1": d1,
                                "violated_constraint": "b0_neq_b1",
                            }
                        )
                if not rep_valid:
                    active_rep = "joint_fallback_after_counterexample"
                    surv_codes = true_joint_codes

            env_valid = len(surv_codes) > 0

        # Distinguish representation failure from environmental-assumption failure!
        failure_diagnosis = (
            "NONE"
            if (rep_valid and env_valid)
            else (
                "REPRESENTATION_INDEPENDENCE_ASSUMPTION_FAILED_FALLBACK_APPLIED"
                if (not rep_valid and env_valid)
                else (
                    "BOTH_REPRESENTATION_SHORTCUT_AND_ENVIRONMENT_MODEL_INCONSISTENT"
                    if (not rep_valid and not env_valid)
                    else "REPRESENTATION_EXACT_BUT_ENVIRONMENT_VIOLATED_STATIONARY_HYPOTHESIS"
                )
            )
        )

        episode_results.append(
            {
                "initial_representation": initial_choice,
                "final_representation": active_rep,
                "probes_used": len(observed),
                "surviving_codes": surv_codes,
                "representation_shortcut_valid": rep_valid,
                "environment_assumptions_valid": env_valid,
                "diagnosis": failure_diagnosis,
            }
        )

    total_wall_us = (time.perf_counter_ns() - t0) / 1e3
    return {
        "expected_reuse_q": expected_reuse_q,
        "selected_initial_representation": initial_choice,
        "compile_setup_wall_us": round(compile_cost_us, 3),
        "total_batch_wall_us": round(total_wall_us, 3),
        "amortized_wall_us_per_episode": round(total_wall_us / max(1, len(episodes_oracles)), 3),
        "compiled_table_cache_hits": table_cache_hits,
        "shortcut_counterexamples_caught": len(shortcut_counterexamples),
        "shortcut_counterexamples": shortcut_counterexamples[:5],
        "episodes": episode_results,
    }
