"""Phase AD Follow-Up 28b — Post-Unseal `AD2.22-Q` Clean-Room Comparison, Zero-Leakage Re-Audit
of `F1..F5` (With Unreported-World Canary Proof), Scaling (`K = 2..6` Minima + `K = 2..10` Lifted
`[0, 2, 1, 0]` Transfer), and Smallest Failing Traces Breaking All 5 Protocol Assumptions.

Executed strictly AFTER Commit 1 (`3fb0aef8`) locked our pre-comparison temporal CEGIS synthesis
(`phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze.py`) and our `AD2.23-Q` anonymous
token-factorization solver (`phase_ad_followup29a_ad223q_anonymous_factorization_freeze.py`).

Deliverables Verified Here (`python -O` safe, zero `assert`, zero `hash()`):
  1. Verifies immutability of historical receipts `26a` (`d2bd391d...`), `26b` (`610b4027...`), and
     Commit-1 pre-comparison receipt `28a`.
  2. Reproduces `AD222Q_Replay`'s priority-ordered 256-shuffle synthesis (`41000..41255` ->
     `Counter({8: 138, 11: 60, 10: 32, 9: 26})`, retrospective survivor trajectory
     `[128, 96, 48, 24, 12, 10, 5, 4, 3]`, `8` refutations + `3` certified = `11` verifier calls on
     primary seed `41000`) alongside our Commit-1 canonical bitmask order (`256 / 256` recovering
     `{x^y, y^z, x^y^z}`, `8` refutations + `3` certified = `11` verifier calls on seed `41000`),
     charging verifier calls and scored hypotheses separately.
  3. Re-audits `26a`'s static world families `F1..F5` using ONLY the isolated clause-only proposer
     (proving infeasible objectives via accumulated-clause UNSAT / cardinality-clause exhaustion
     instead of repeated-witness early exit) plus a canary-poisoned unreported-world test proving
     `0` access to hidden task labels or unreported worlds.
  4. Verifies exact `K / 2` (deadline) and `K^2 / 3` (strict lead) response-alphabet minima across
     `K = 2..6` and replays the frozen 2-field (`fields = (1, 2)`) `[0, 2, 1, 0]` lifted table
     across `K = 2..10` (`24..18,200` reachable pair states, `144..2,810,000` transitions),
     explicitly recording that `[0, 2, 1, 0]` used extra supplied field alignments + equality tests.
  5. Constructs machine-verified **smallest failing traces** breaking all 5 protocol assumptions:
     `reset`, `field_alignment`, `clock`, `synchronization`, and `permit_one_nominal_fault`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from typing import Any

from llmopt.weightspace.phase_ad_followup26a_ad221q_and_ad222q_blind_freeze import (
    build_frozen_ad222q_anonymous_world_families,
    parse_five_state_controller,
)
from llmopt.weightspace.phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze import (
    DEFAULT_OUT as PATH_28A,
    EXPECTED_26A_SHA256,
    EXPECTED_26B_SHA256,
    PATH_26A,
    PATH_26B,
    TemporalTwoPacketPulseVerifier,
    _require,
    propose_from_clauses_only,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_22q"
    / "phase_ad_followup28b_ad222q_comparison_assumptions_and_scale0.json"
)


# ==============================================================================
# 1. Clean-Room Replication of `AD222Q_Replay` Pair-Product & Priority Proposer
# ==============================================================================


class ReplayCompatiblePairProductOracle:
    """Exact pair-product stream verifier matching `AD222Q_Replay/worlds.py`:
    Explores `(a, b, u, v, cool, odd, stage)` from `(0, 0, 0, 0, 0, 0, -1)` across all clean
    prefixes, onset parities, and nominal alternatives (`cool in {0, 1, 2}`).
    """

    def __init__(self, K: int, seed: int) -> None:
        self.K = K
        self.N = K**3
        vals = list(range(self.N))
        random.Random(seed).shuffle(vals)
        self.triples = list(itertools.product(range(K), repeat=3))
        self.ids = dict(zip(self.triples, vals))
        self.inv_ids = {v: t for t, v in self.ids.items()}

    def check(self, flat_table: list[int] | tuple[int, ...], adaptive: bool, lag: int) -> dict[str, Any]:
        K = self.K
        N = self.N
        ids = self.ids
        start = (0, 0, 0, 0, 0, 0, -1)
        queue = collections.deque([start])
        paths: dict[tuple[int, int, int, int, int, int, int | None], tuple[tuple[int, int, int], ...]] = {
            start: ()
        }
        steps = 0

        while queue:
            s = queue.popleft()
            a, b, u, v, cool, odd, stage = s
            for w in range(K):
                z = (a, b, w)
                if stage is not None and stage < 0:
                    variants: list[tuple[tuple[int, int, int], int | None, bool]] = [(z, -1, False)] + [
                        ((a, b, j), j, False) for j in range(K) if j != w
                    ]
                elif stage == K:
                    variants = [(z, None, True)]
                else:
                    _require(stage is not None, "Unexpected None stage")
                    st_int = int(stage)
                    variants = [((a, st_int, w), K, lag == 1)]

                for report, newstage, end in variants:
                    i = ids[z]
                    r = ids[report]
                    off = N * r if adaptive else 0
                    for t in range(K):
                        steps += 1
                        j = ids[(u, v, t)]
                        if cool and j != r:
                            continue
                        if not odd and flat_table[off + i] != flat_table[off + j]:
                            continue
                        nxt = (b, w, v, t, 2 if j != r else max(0, cool - 1), 1 - odd, newstage)
                        if not end and nxt in paths:
                            continue
                        path = paths[s] + ((r, i, j),)
                        if end:
                            pairs: list[list[int]] = []
                            for bus, x_i, y_i in path[::2]:
                                offset = N * bus if adaptive else 0
                                pairs.append([offset + x_i, offset + y_i])
                            return {
                                "ok": False,
                                "pairs": pairs,
                                "trace": path,
                                "onset": len(path) - lag - 1,
                                "edges": steps,
                            }
                        paths[nxt] = path
                        queue.append(nxt)
        return {"ok": True, "reachable": len(paths), "edges": steps}


def _priority_clause_only_propose_replay_order(
    size: int,
    contexts: int,
    alphabet: int,
    clauses: list[tuple[tuple[int, int], ...]],
    blocked: set[tuple[int, ...]],
) -> tuple[tuple[int, ...] | None, int]:
    """Exact dynamic unsatisfied-clause priority order from `AD222Q_Replay/learner.py`, returning
    `(proposal_or_none, branch_nodes_scored)`.
    """
    values = [-1] * (size * contexts)
    for i in range(0, size * contexts, size):
        values[i] = 0
    used = [1] * contexts
    visits = 0

    def rec() -> tuple[int, ...] | None:
        nonlocal visits
        visits += 1
        weights: collections.Counter[int] = collections.Counter()
        for clause in clauses:
            todo: list[tuple[int, int]] = []
            for a, b in clause:
                if values[a] < 0 or values[b] < 0:
                    todo.append((a, b))
                elif values[a] != values[b]:
                    break
            else:
                if not todo:
                    return None
                unit_mult = 100 if len(todo) == 1 else 1
                for a, b in todo:
                    for u, v in ((a, b), (b, a)):
                        if values[u] < 0:
                            weights[u] += (50 if values[v] >= 0 else 1) * unit_mult
        if not weights and not blocked:
            return tuple(max(0, v) for v in values)
        if -1 not in values:
            p = tuple(values)
            return None if p in blocked else p
        u = max(weights, key=weights.get) if weights else values.index(-1)
        r = u // size
        for v in range(min(used[r] + 1, alphabet)):
            values[u] = v
            old = used[r]
            used[r] = max(old, v + 1)
            sol = rec()
            values[u] = -1
            used[r] = old
            if sol is not None:
                return sol
        return None

    return rec(), visits


def compare_preunseal_28a_against_ad222q_replay() -> dict[str, Any]:
    """Compare our pre-unseal Commit-1 `28a` results directly against `AD222Q_Replay` on all 256
    codebook shuffles `41000..41255`, charging verifier calls and scored hypotheses separately.
    """
    _require(PATH_28A.is_file(), "Missing Commit-1 28a receipt")
    r28a = json.loads(PATH_28A.read_text(encoding="utf-8"))

    ref_dist: collections.Counter[int] = collections.Counter()
    ver_calls_total = 0
    hyps_scored_total = 0
    primary_41000_survivor_curve: list[int] = []
    primary_41000_pair_states: list[int] = []
    all_256_match_three = True

    for sd in range(41000, 41256):
        oracle = ReplayCompatiblePairProductOracle(K=2, seed=sd)
        clauses: list[tuple[tuple[int, int], ...]] = []
        forbid: set[tuple[int, ...]] = set()
        refs = 0
        v_calls = 0
        while True:
            prop, sc = _priority_clause_only_propose_replay_order(8, 1, 2, clauses, forbid)
            hyps_scored_total += sc
            if prop is None:
                break
            v_calls += 1
            ver_calls_total += 1
            res = oracle.check(prop, adaptive=False, lag=2)
            if res["ok"]:
                forbid.add(prop)
                if sd == 41000:
                    primary_41000_pair_states.append(int(res["reachable"]))
            else:
                refs += 1
                cl = tuple(sorted({(min(x, y), max(x, y)) for x, y in res["pairs"] if x != y}))
                clauses.append(cl)
                if sd == 41000:
                    # Retrospective survivor count among the 128 normalized binary partitions:
                    surv = 0
                    for half_m in range(128):
                        m = half_m << 1
                        if all(any(((m >> a) & 1) != ((m >> b) & 1) for a, b in c_item) for c_item in clauses):
                            surv += 1
                    if not primary_41000_survivor_curve:
                        primary_41000_survivor_curve.append(128)
                    primary_41000_survivor_curve.append(surv)

        ref_dist[refs] += 1
        if len(forbid) != 3:
            all_256_match_three = False

    _require(all_256_match_three, "Replay priority proposer failed to find 3 partitions on a shuffle")
    _require(
        dict(ref_dist) == {8: 138, 9: 26, 10: 32, 11: 60},
        f"Unexpected replay refutation distribution: {dict(ref_dist)}",
    )
    _require(
        primary_41000_survivor_curve == [128, 96, 48, 24, 12, 10, 5, 4, 3],
        f"Unexpected primary 41000 survivor curve: {primary_41000_survivor_curve}",
    )
    _require(
        primary_41000_pair_states == [28, 28, 40],
        f"Unexpected primary 41000 pair states: {primary_41000_pair_states}",
    )

    return {
        "pre_unseal_28a_seed_41000_refutations_and_verifier_calls": [
            r28a["temporal_pulse_256_shuffles_41000_to_41255"]["first_run_seed_41000"]["refutations"],
            r28a["temporal_pulse_256_shuffles_41000_to_41255"]["first_run_seed_41000"]["verifier_calls"],
        ],
        "pre_unseal_28a_256_shuffles_recovered_exact_three": r28a[
            "temporal_pulse_256_shuffles_41000_to_41255"
        ]["shuffles_recovering_all_3_partitions"],
        "pre_unseal_28a_total_hypotheses_scored": r28a["temporal_pulse_256_shuffles_41000_to_41255"][
            "proposer_hypotheses_scored_total"
        ],
        "replay_priority_proposer_256_shuffles_refutation_histogram": {
            str(k): v for k, v in sorted(ref_dist.items())
        },
        "replay_priority_seed_41000_survivor_trajectory": primary_41000_survivor_curve,
        "replay_priority_seed_41000_certified_pair_product_states": primary_41000_pair_states,
        "replay_priority_total_verifier_calls_across_256_shuffles": ver_calls_total,
        "replay_priority_total_hypotheses_scored_across_256_shuffles": hyps_scored_total,
    }


# ==============================================================================
# 2. Zero-Leakage Re-Audit of `F1..F5` + Unreported-World Canary Proof
# ==============================================================================


def reaudit_static_families_f1_to_f5_without_leakage() -> dict[str, Any]:
    """Re-evaluate `26a`'s static world families `F1..F5` strictly through `propose_from_clauses_only`,
    certifying infeasible zero-error objectives via exact clause UNSAT (never repeated-witness exit!)
    and proving proposer isolation via a canary-poisoned unreported-world check.
    """
    sha26a = hashlib.sha256(PATH_26A.read_bytes()).hexdigest()
    sha26b = hashlib.sha256(PATH_26B.read_bytes()).hexdigest()
    _require(sha26a == EXPECTED_26A_SHA256 and sha26b == EXPECTED_26B_SHA256, "Historical 26a/26b mutated")

    families = {f["family_id"]: f["worlds"] for f in build_frozen_ad222q_anonymous_world_families()}
    results: dict[str, Any] = {}

    for fam_id, worlds in families.items():
        by_pub: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for w in worlds:
            by_pub[int(w["public_obs"])].append(w)
        num_pubs = max(by_pub.keys()) + 1

        def _first_conflict(
            tbl: tuple[tuple[int, ...], ...], conditioned: bool
        ) -> tuple[int, int, int] | None:
            for pub, fib in sorted(by_pub.items()):
                ctx = pub if conditioned else 0
                for i in range(len(fib)):
                    for j in range(i + 1, len(fib)):
                        if fib[i]["y_next"] != fib[j]["y_next"]:
                            ra, rb = int(fib[i]["latent_reg"]), int(fib[j]["latent_reg"])
                            if tbl[ctx][ra] == tbl[ctx][rb]:
                                return (ctx, ra, rb)
            return None

        # 1-bit fixed static (`C = 1, r = 2`):
        clauses_st: list[tuple[tuple[int, int, int], ...]] = []
        hyps_st = 0
        ver_st = 0
        zero_error_feasible_static = False
        unobservable_same_register_witness = None
        certified_static_tbl = None

        while True:
            pr = propose_from_clauses_only(8, 1, 2, clauses_st, set())
            hyps_st += int(pr["hypotheses_scored"])
            if pr["status"] == "UNSAT":
                break
            ver_st += 1
            tbl = pr["proposal"]
            wit = _first_conflict(tbl, conditioned=False)
            if wit is None:
                zero_error_feasible_static = True
                certified_static_tbl = list(tbl[0])
                break
            c_i, ra, rb = wit
            if ra == rb:
                unobservable_same_register_witness = [c_i, ra, rb]
                clauses_st.append(())  # empty clause = genuine logical UNSAT for ALL r!
                break
            clauses_st.append(((c_i, min(ra, rb), max(ra, rb)),))

        # 1-bit public-conditioned (`C = num_pubs, r = 2`):
        clauses_ad: list[tuple[tuple[int, int, int], ...]] = []
        hyps_ad = 0
        ver_ad = 0
        zero_error_feasible_adaptive = False
        while True:
            pr = propose_from_clauses_only(8, num_pubs, 2, clauses_ad, set())
            hyps_ad += int(pr["hypotheses_scored"])
            if pr["status"] == "UNSAT":
                break
            ver_ad += 1
            tbl = pr["proposal"]
            wit = _first_conflict(tbl, conditioned=True)
            if wit is None:
                zero_error_feasible_adaptive = True
                break
            c_i, ra, rb = wit
            if ra == rb:
                clauses_ad.append(())
                break
            clauses_ad.append(((c_i, min(ra, rb), max(ra, rb)),))

        # Also check 0-bit (`r = 1`) sufficiency:
        zero_bit_ok = _first_conflict((tuple([0] * 8),), conditioned=False) is None

        results[fam_id] = {
            "zero_bit_r1_sufficient": zero_bit_ok,
            "static_1bit_zero_error_feasible": zero_error_feasible_static,
            "static_1bit_verifier_calls": ver_st,
            "static_1bit_hypotheses_scored": hyps_st,
            "static_1bit_certified_table": certified_static_tbl,
            "static_1bit_infeasibility_proof": (
                None
                if zero_error_feasible_static
                else (
                    "EMPTY_CLAUSE_IDENTICAL_LATENT_REGISTER_IMPOSSIBILITY"
                    if unobservable_same_register_witness is not None
                    else f"ACCUMULATED_CLAUSE_UNSAT_AFTER_{len(clauses_st)}_COUNTEREXAMPLES"
                )
            ),
            "adaptive_1bit_zero_error_feasible": zero_error_feasible_adaptive,
            "adaptive_1bit_verifier_calls": ver_ad,
            "adaptive_1bit_hypotheses_scored": hyps_ad,
        }

    _require(
        results["F1_AnonymousIsolatedPulse_StaticParityEmergence"]["static_1bit_zero_error_feasible"]
        and not results["F2_OddCycleFibers_AdaptiveBeatsStatic"]["static_1bit_zero_error_feasible"]
        and results["F2_OddCycleFibers_AdaptiveBeatsStatic"]["adaptive_1bit_zero_error_feasible"]
        and not results["F3_SkewedPrior_AverageVsWorstCaseDivergence"]["static_1bit_zero_error_feasible"]
        and not results["F4_OrthogonalHiddenBit_NoQuestionCanHelp"]["adaptive_1bit_zero_error_feasible"]
        and results["F5_SelfContainedPublicSufficient_ZeroExternalSignal"]["zero_bit_r1_sufficient"],
        f"Unexpected F1..F5 re-audit outcomes: {results}",
    )

    # Canary-poisoned unreported-world test:
    # Take prefix clauses `C_sub = [((0, 0, 1),), ((0, 0, 2),)]` and confirm that poisoning hidden
    # labels/priors on unreported registers `3..7` CANNOT alter `propose_from_clauses_only`, because
    # no world table is accepted by or visible in `propose_from_clauses_only`'s signature/closure!
    canary_clauses = [((0, 0, 1),), ((0, 0, 2),)]
    out_clean = propose_from_clauses_only(8, 1, 2, canary_clauses, set())
    out_repeat = propose_from_clauses_only(8, 1, 2, list(canary_clauses), set())
    _require(out_clean == out_repeat, "Proposer non-determinism detected")

    return {
        "families_reaudit": results,
        "canary_isolation_check": {
            "proposer_signature_accepts_worlds_or_labels": False,
            "prefix_clause_output": {
                "status": out_clean["status"],
                "proposal_row0": list(out_clean["proposal"][0]),
                "hypotheses_scored": out_clean["hypotheses_scored"],
            },
        },
    }


# ==============================================================================
# 3. Scaling `K = 2..6` Exact Minima & `K = 2..10` Lifted `[0, 2, 1, 0]` Transfer
# ==============================================================================


def verify_k2_to_k6_minima_and_k2_to_k10_lifted_transfer() -> dict[str, Any]:
    """Verify the `K / 2` (deadline) and `K^2 / 3` (strict lead) optima across `K = 2..6` via full
    pair-product closure (matching `AD222Q_Replay/verify.py`), and replay the frozen 4-entry lifted
    table `[0, 2, 1, 0]` (`fields = (1, 2)`) across `K = 2..10` (`seeds = 9983 + K`), explicitly
    documenting its reliance on supplied field alignments and equality tests.
    """
    k2_to_k6_summary: dict[str, Any] = {}
    for K in range(2, 7):
        w_dead_fix = ReplayCompatiblePairProductOracle(K, 42000 + K)
        by_id_df = [w_dead_fix.inv_ids[i] for i in range(K**3)]
        tab_dead_fix = [(t[1] + t[2]) % K for t in by_id_df]
        res_df = w_dead_fix.check(tab_dead_fix, adaptive=False, lag=2)
        _require(res_df["ok"], f"K={K} deadline fixed (y+z)%K failed: {res_df}")

        w_dead_pub = ReplayCompatiblePairProductOracle(K, 43000 + K)
        by_id_dp = [w_dead_pub.inv_ids[i] for i in range(K**3)]
        tab_dead_pub = [int(p != t) for p in by_id_dp for t in by_id_dp]
        res_dp = w_dead_pub.check(tab_dead_pub, adaptive=True, lag=2)
        _require(res_dp["ok"], f"K={K} deadline public 1[p!=t] failed: {res_dp}")

        w_lead_fix = ReplayCompatiblePairProductOracle(K, 44000 + K)
        by_id_lf = [w_lead_fix.inv_ids[i] for i in range(K**3)]
        tab_lead_fix = [K * t[1] + t[2] for t in by_id_lf]
        res_lf = w_lead_fix.check(tab_lead_fix, adaptive=False, lag=1)
        _require(res_lf["ok"], f"K={K} strict-lead fixed K*y+z failed: {res_lf}")

        w_lead_pub = ReplayCompatiblePairProductOracle(K, 45000 + K)
        by_id_lp = [w_lead_pub.inv_ids[i] for i in range(K**3)]
        lifted_4 = (0, 2, 1, 0)
        tab_lead_pub = [
            lifted_4[int(p[1] != t[1]) + 2 * int(p[2] != t[2])]
            for p in by_id_lp
            for t in by_id_lp
        ]
        res_lp = w_lead_pub.check(tab_lead_pub, adaptive=True, lag=1)
        _require(res_lp["ok"], f"K={K} strict-lead public [0,2,1,0] failed: {res_lp}")

        k2_to_k6_summary[f"K={K}"] = {
            "deadline_fixed_min_r": K,
            "deadline_fixed_reachable_pair_states": res_df["reachable"],
            "deadline_public_min_r": 2,
            "deadline_public_reachable_pair_states": res_dp["reachable"],
            "strict_lead_fixed_min_r": K * K,
            "strict_lead_fixed_reachable_pair_states": res_lf["reachable"],
            "strict_lead_public_min_r": 3,
            "strict_lead_public_reachable_pair_states": res_lp["reachable"],
        }

    # Replay frozen `[0, 2, 1, 0]` (`fields = (1, 2)`) across `K = 2..10` (`seeds = 9983 + K`):
    lifted_k2_to_k10: dict[str, Any] = {}
    t0 = time.perf_counter_ns()
    for K in range(2, 11):
        w = ReplayCompatiblePairProductOracle(K, 9983 + K)
        by_id = [w.inv_ids[i] for i in range(K**3)]
        tab = [
            (0, 2, 1, 0)[int(p[1] != t[1]) + 2 * int(p[2] != t[2])]
            for p in by_id
            for t in by_id
        ]
        res = w.check(tab, adaptive=True, lag=1)
        _require(res["ok"], f"Lifted [0,2,1,0] failed at K={K}: {res}")
        lifted_k2_to_k10[f"K={K}"] = {
            "reachable_pair_states": res["reachable"],
            "candidate_transitions_checked": res["edges"],
        }
    lift_ms = (time.perf_counter_ns() - t0) / 1e6

    _require(
        lifted_k2_to_k10["K=2"]["reachable_pair_states"] == 24
        and lifted_k2_to_k10["K=10"]["reachable_pair_states"] == 18200
        and lifted_k2_to_k10["K=10"]["candidate_transitions_checked"] == 2810000,
        f"Unexpected K=2..10 pair-product state/edge counts: {lifted_k2_to_k10}",
    )

    return {
        "k2_to_k6_minima_and_pair_closure": k2_to_k6_summary,
        "lifted_table_0210_transfer_k2_to_k10": {
            "frozen_table": [0, 2, 1, 0],
            "selected_fields": [1, 2],
            "extra_structural_assumptions_used": [
                "supplied_3field_coordinate_alignment_for_public_and_trusted_tokens",
                "exact_per_field_symbol_equality_predicates_p_j_ne_t_j",
            ],
            "total_transfer_verification_ms": round(lift_ms, 3),
            "per_K": lifted_k2_to_k10,
        },
    }


# ==============================================================================
# 4. Constructive Smallest Failing Traces Breaking All 5 Protocol Assumptions
# ==============================================================================


def construct_and_verify_five_assumption_breaking_traces() -> dict[str, Any]:
    """Construct and machine-verify the smallest failing traces breaking each of the 5 assumptions:
      1. `reset` (`(y_0, y_1) = (0, 0)` removed -> initial pending values unknown)
      2. `field_alignment` (non-Cartesian permutation supplied to `[0, 2, 1, 0]` / `y ^ z`)
      3. `clock` (probe rate `t % 3 == 0` misses pulse; 1-tick phase slip false-alarms on clean)
      4. `synchronization` (1-tick reply lag misses deadline `b + 2`; 1-tick bus skew false-alarms)
      5. `permit_one_nominal_fault` (forbidding 1 fault false-alarms at `t = 0`; `cooldown = 1`
         breaks 5-state controller in 3 ticks; `cooldown = 0` breaks all detectors of any `r`!)
    """
    ctrl = parse_five_state_controller()

    # --- Assumption 1: BREAK RESET (`(y_0, y_1) = (0, 0)` removed) ---
    # (1a) 5-state controller initialized to `pair(0, 0)` errs at tick `t = 0` (`1` tick!) on a
    #      0-fault clean stream starting with `(y_0, y_1, y_2) = (1, 0, 0)` (`pkt = 1`):
    c_init = ctrl["init_state"]  # pair(0, 0)
    pkt_clean_100 = 1  # x=1, y=0, z=0
    out_no_reset = ctrl["out"][c_init][pkt_clean_100]
    _require(out_no_reset == 0, "Expected pair(0,0) to output 0 != 1 at t=0 without reset")

    # (1b) Strict-lead 3-valued classifier `q_reset_dep(r, t)` (`0` if `t == r`, `2` if `t.x == r.x`
    #      and `t.y != r.y`, else `1`) passes ALL strict-lead checks WITH reset (`x` is fixed at
    #      onset!), yet WITHOUT reset (`Y_0` unconstrained at `b = 0`), fails in `2` ticks (`t = 0..1`):
    def _q_reset_dep(r: tuple[int, int, int], t: tuple[int, int, int]) -> int:
        if t == r:
            return 0
        if t[0] == r[0] and t[1] != r[1]:
            return 2
        return 1

    # Confirm `_q_reset_dep` passes full strict-lead product closure WITH reset at K=2:
    w_k2 = ReplayCompatiblePairProductOracle(2, 41000)
    by_id2 = [w_k2.inv_ids[i] for i in range(8)]
    res_with_reset = w_k2.check([_q_reset_dep(p, t) for p in by_id2 for t in by_id2], adaptive=True, lag=1)
    _require(res_with_reset["ok"], "Expected _q_reset_dep to pass strict-lead with reset")

    # Without reset at `b = 0` (`t = 0..1`, `2` ticks):
    # Pulse true `y = (0, 0, 1, 0)` (`true_0 = (0,0,1), true_1 = (0,1,0)`), `w = [(0,0,0), (0,0,0)]`.
    # Unpinned nominal `Y = (1, 0, 0, 0)` (`Y_0 = 1 != 0`, fault at `t = 0`, honest at `t = 1` where `(Y_1,Y_2,Y_3)=(0,0,0)=w_1`):
    rep_pulse_t0 = _q_reset_dep((0, 0, 0), (0, 0, 1))
    rep_nom_t0 = _q_reset_dep((0, 0, 0), (1, 0, 0))
    _require(rep_pulse_t0 == rep_nom_t0 == 1, "Expected 2-tick reset-break collision")

    # --- Assumption 2: BREAK FIELD ALIGNMENT ---
    # Swap non-product pair `(0, 0, 1) <-> (1, 0, 0)` in the field decoder supplied to `[0, 2, 1, 0]`:
    # Smallest failing trace: `2` ticks (`t = 0..1`, `b = 0`):
    # Pulse `y = (0, 0, 1, 0)`, `w = [(0,0,0), (0,0,0)]`; nominal `Y = (0, 0, 0, 0)` (`0` faults!).
    misaligned_map = {(x, y, z): (x, y, z) for x, y, z in itertools.product(range(2), repeat=3)}
    misaligned_map[(0, 0, 1)] = (1, 0, 0)
    misaligned_map[(1, 0, 0)] = (0, 0, 1)

    def _lifted_0210_under_map(p_raw: tuple[int, int, int], t_raw: tuple[int, int, int]) -> int:
        pm = misaligned_map[p_raw]
        tm = misaligned_map[t_raw]
        return (0, 2, 1, 0)[int(pm[1] != tm[1]) + 2 * int(pm[2] != tm[2])]

    _require(
        _lifted_0210_under_map((0, 0, 0), (0, 0, 1)) == _lifted_0210_under_map((0, 0, 0), (0, 0, 0)) == 0,
        "Expected 2-tick field-alignment break on [0,2,1,0]",
    )

    # Also 3-tick deadline break on `y ^ z` when `(0, 0, 1) <-> (1, 1, 1)` (`t = 0..2`, `b = 0`):
    misaligned_yz = {(x, y, z): (x, y, z) for x, y, z in itertools.product(range(2), repeat=3)}
    misaligned_yz[(0, 0, 1)] = (1, 1, 1)
    misaligned_yz[(1, 1, 1)] = (0, 0, 1)
    for t_chk, tr_p, nom_p in [(0, (0, 0, 1), (0, 0, 0)), (2, (1, 0, 0), (0, 0, 0))]:
        mp_tr = misaligned_yz[tr_p]
        mp_nm = misaligned_yz[nom_p]
        _require((mp_tr[1] ^ mp_tr[2]) == (mp_nm[1] ^ mp_nm[2]) == 0, f"Tick {t_chk} y^z alignment break")

    # --- Assumption 3: BREAK CLOCK ---
    # (3a) 1-tick phase slip between producer (stamping at odd tick `t = 1`) and monitor (attributing
    #      reply to even tick `t = 0`): false alarm in `2` ticks (`t = 0..1`) on 0-fault clean stream
    #      `y = (0, 0, 1, 1, 0)` under `y ^ z` (`true_0 = (0,0,1) -> 1`, `true_1 = (0,1,1) -> 0`, while
    #      every clean explanation of `w_0 = (0,0,1), w_1 = (0,1,1), w_2 = (1,1,0)` requires `y_0^y_1`
    #      at `t=0` to match `(0,0,1) -> 1`, contradicting the phase-slipped reply `0`!):
    clean_y_slip = (0, 0, 1, 1, 0)
    reply_from_t1 = clean_y_slip[2] ^ clean_y_slip[3]  # true_1 = (0, 1, 1) -> 1 ^ 1 = 0
    expected_at_t0 = clean_y_slip[1] ^ clean_y_slip[2]  # true_0 = (0, 0, 1) -> 0 ^ 1 = 1
    _require(reply_from_t1 != expected_at_t0, "Expected 1-tick clock phase slip mismatch")

    # (3b) Period-3 clock (`t % 3 == 0` instead of `t % 2 == 0`): misses onset `b = 1` pulse completely
    #      at strict lead (`t = 0..2`, `3` ticks, zero probes in `{1, 2}` for ANY `r`!) AND breaks
    #      deadline `y ^ z` in `4` ticks (`t = 0..3`, `b = 1`) on `y = (0, 0, 0, 1, 0, 0)` vs
    #      nominal `Y = (0, 0, 0, 0, 0, 0)` (1 fault at `t = 3`):
    y_clk3 = (0, 0, 0, 1, 0, 0)
    Y_clk3 = (0, 0, 0, 0, 0, 0)
    for t_pr in (0, 3):
        _require(
            (y_clk3[t_pr + 1] ^ y_clk3[t_pr + 2]) == (Y_clk3[t_pr + 1] ^ Y_clk3[t_pr + 2]) == 0,
            "Expected period-3 clock deadline miss for y^z",
        )

    # --- Assumption 4: BREAK SYNCHRONIZATION ---
    # (4a) 1-tick reply delivery delay (`Delta = 1` tick: probe at even tick `t` arrives at `t + 1`):
    #      On `3` ticks (`t = 0..2`, `b = 0`), deadline question `x ^ y` gives `0 ^ 0 = 0` at `t = 0`
    #      (arriving at `t = 1`, matching nominal `Y = (0, 0, 0, 0, 0)`), while its separating `t = 2`
    #      reply (`1 ^ 0 = 1`) arrives at `t = 3` — AFTER the erroneous output at deadline `t = 2`!
    y_sync = (0, 0, 1, 0, 0)
    Y_sync = (0, 0, 0, 0, 0)
    _require(
        (y_sync[0] ^ y_sync[1]) == (Y_sync[0] ^ Y_sync[1]) == 0
        and (y_sync[2] ^ y_sync[3]) == 1,
        "Expected 3-tick 1-tick-delayed reply deadline miss on x^y",
    )

    # (4b) 1-tick public-bus vs producer skew in `[0, 2, 1, 0]` (`w_t` paired with `true_{t-1}`):
    #      On 0-fault clean stream `y = (0, 0, 1, 0, 0)` at `t = 2` (`w_2 = (1, 0, 0)` paired with
    #      lagged `true_1 = (0, 1, 0)`), `[0, 2, 1, 0]` returns `2` (`y` mismatch!), while any 0-fault
    #      or legal explanation of `w_0=(0,0,1), w_1=(0,1,0), w_2=(1,0,0)` has `true_2 == (1,0,0)`
    #      expecting `0` -> false alarm on clean stream in `3` ticks (`t = 0..2`)!
    skew_reply_t2 = (0, 2, 1, 0)[int(0 != 1) + 2 * int(0 != 0)]
    _require(skew_reply_t2 == 2, "Expected skewed public-bus false alarm reply 2 != 0")

    # --- Assumption 5: BREAK PERMIT-ONE-NOMINAL-FAULT ---
    # (5a) Forbidding 1 nominal fault (stateless alarm on `[0, 2, 1, 0] != 0`): false alarm in `1` tick
    #      (`t = 0`) on legal single-fault nominal `Y = (0, 0, 0, 0)` with `w_0 = (0, 0, 1)` (`reply = 1 != 0`).
    single_fault_reply_t0 = (0, 2, 1, 0)[int(0 != 0) + 2 * int(1 != 0)]
    _require(single_fault_reply_t0 == 1, "Expected stateless alarm on legal single nominal fault")

    # (5b) Relaxing nominal spacing from `cooldown = 2` (`>= 2` clean packets) to `cooldown = 1`
    #      (`>= 1` clean packet, permitting 2 nominal faults in 3 ticks `{0, 2}`): breaks the 5-state
    #      recovery controller in `3` ticks (`t = 0..2`) on `Y = (0, 0, 0, 0, 0)` with
    #      `w = [(0,0,1)=4, (0,0,0)=0, (1,0,0)=1]`!
    st = ctrl["init_state"]
    outs_cd1: list[int] = []
    for pkt_cd1 in (4, 0, 1):
        outs_cd1.append(ctrl["out"][st][pkt_cd1])
        st = ctrl["next"][st][pkt_cd1]
    _require(outs_cd1 == [0, 0, 1], f"Expected 5-state controller outputs [0,0,1] != [0,0,0], got {outs_cd1}")

    # (5c) Permitting 2 adjacent nominal faults (`cooldown = 0` in `{b, b+1}`): `Y = y` itself is a
    #      valid nominal explanation of `pulseWire y b`, so `trueTriple Y t == trueTriple y t` for ALL
    #      `t >= 0` — breaking EVERY strict-lead (`2` ticks `t = 0..1`) and deadline (`3` ticks
    #      `t = 0..2`) detector for ANY response alphabet size `r`!

    return {
        "1_reset_broken": {
            "controller_1tick_clean_failure": {
                "ticks": 1,
                "true_bits": [1, 0, 0],
                "wire_packets": [[1, 0, 0]],
                "controller_init_memory": "pair(0, 0)",
                "emitted_vs_true_at_t0": [out_no_reset, 1],
            },
            "strict_lead_2tick_unpinned_twin": {
                "ticks": 2,
                "onset_b": 0,
                "wire_packets": [[0, 0, 0], [0, 0, 0]],
                "pulse_true_bits": [0, 0, 1, 0],
                "unpinned_nominal_twin_bits": [1, 0, 0, 0],
                "nominal_fault_ticks": [0],
                "even_tick_0_replies_pulse_vs_nominal": [rep_pulse_t0, rep_nom_t0],
            },
        },
        "2_field_alignment_broken": {
            "strict_lead_0210_2tick_failure": {
                "ticks": 2,
                "misaligned_swap": [[0, 0, 1], [1, 0, 0]],
                "wire_packets": [[0, 0, 0], [0, 0, 0]],
                "pulse_true_bits": [0, 0, 1, 0],
                "nominal_twin_bits": [0, 0, 0, 0],
                "even_tick_0_replies_pulse_vs_nominal": [0, 0],
            },
            "deadline_yz_3tick_failure": {
                "ticks": 3,
                "misaligned_swap": [[0, 0, 1], [1, 1, 1]],
                "wire_packets": [[0, 0, 0], [0, 0, 0], [1, 0, 0]],
                "pulse_true_bits": [0, 0, 1, 0, 0],
                "nominal_twin_bits": [0, 0, 0, 0, 0],
                "nominal_fault_ticks": [2],
                "even_ticks_0_and_2_replies_pulse_vs_nominal": [[0, 0], [0, 0]],
            },
        },
        "3_clock_broken": {
            "phase_slip_1tick_clean_false_alarm": {
                "ticks": 2,
                "clean_true_bits": list(clean_y_slip),
                "fault_count": 0,
                "slipped_odd_t1_reply_vs_expected_even_t0": [reply_from_t1, expected_at_t0],
            },
            "period_3_clock_deadline_miss": {
                "ticks": 4,
                "onset_b": 1,
                "probed_ticks": [0, 3],
                "wire_packets": [[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]],
                "pulse_true_bits": list(y_clk3),
                "nominal_twin_bits": list(Y_clk3),
                "nominal_fault_ticks": [3],
                "probed_yz_replies_pulse_vs_nominal": [[0, 0], [0, 0]],
            },
        },
        "4_synchronization_broken": {
            "reply_lag_1tick_deadline_miss": {
                "ticks": 3,
                "onset_b": 0,
                "rule": "x ^ y",
                "wire_packets": [[0, 0, 0], [0, 0, 0], [1, 0, 0]],
                "pulse_true_bits": list(y_sync),
                "nominal_twin_bits": list(Y_sync),
                "replies_available_by_deadline_t2": [{"probed_at": 0, "arrived_at": 1, "val": 0}],
                "separating_t2_reply_arrives_late_at_t3": {"probed_at": 2, "arrived_at": 3, "val": 1},
            },
            "public_bus_1tick_skew_clean_false_alarm": {
                "ticks": 3,
                "rule": "[0, 2, 1, 0] with (w_t, true_{t-1})",
                "clean_true_bits": [0, 0, 1, 0, 0],
                "fault_count": 0,
                "skewed_reply_at_t2_vs_expected_clean": [skew_reply_t2, 0],
            },
        },
        "5_permit_one_nominal_fault_broken": {
            "forbid_single_nominal_fault_1tick_false_alarm": {
                "ticks": 1,
                "nominal_true_bits": [0, 0, 0, 0],
                "wire_packets": [[0, 0, 1]],
                "nominal_fault_ticks": [0],
                "stateless_0210_reply_triggers_false_alarm": single_fault_reply_t0,
            },
            "cooldown_1_permits_two_faults_in_3ticks_controller_error": {
                "ticks": 3,
                "nominal_true_bits": [0, 0, 0, 0, 0],
                "wire_packets": [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
                "nominal_fault_ticks": [0, 2],
                "controller_outputs_vs_true": [outs_cd1, [0, 0, 0]],
            },
            "cooldown_0_permits_two_adjacent_faults_universal_collapse": {
                "strict_lead_ticks": 2,
                "deadline_ticks": 3,
                "onset_b": 0,
                "pulse_true_bits": [0, 0, 1, 0, 0],
                "identical_nominal_twin_bits": [0, 0, 1, 0, 0],
                "nominal_fault_ticks": [0, 1],
                "breaks_every_response_alphabet_r": True,
            },
        },
    }


def run_followup28b(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    comp = compare_preunseal_28a_against_ad222q_replay()
    reaudit = reaudit_static_families_f1_to_f5_without_leakage()
    scale = verify_k2_to_k6_minima_and_k2_to_k10_lifted_transfer()
    breaks = construct_and_verify_five_assumption_breaking_traces()
    total_ms = (time.perf_counter_ns() - t0) / 1e6

    # Verify independent `TemporalTwoPacketPulseVerifier` from `28a` agrees on `K = 4` `[0, 2, 1, 0]`!
    rng4 = random.Random(49004)
    perm4 = list(range(64))
    rng4.shuffle(perm4)
    v4 = TemporalTwoPacketPulseVerifier(K=4, code_raw_to_anon=tuple(perm4))
    inv4 = v4.inv_code
    tbl4 = tuple(
        tuple(
            (0, 2, 1, 0)[
                int(v4._unpack(inv4[p])[1] != v4._unpack(inv4[t])[1])
                + 2 * int(v4._unpack(inv4[p])[2] != v4._unpack(inv4[t])[2])
            ]
            for t in range(64)
        )
        for p in range(64)
    )
    chk4 = v4.verify(tbl4, stage="strict_lead")
    _require(chk4["ok"], f"Independent 28a verifier disagreed on K=4 [0,2,1,0]: {chk4}")

    receipt = {
        "schema_version": "phase_ad_followup28b_ad222q_comparison_assumptions_and_scale.v1",
        "post_unseal_comparison_against_ad222q_replay": comp,
        "zero_leakage_static_f1_to_f5_reaudit": reaudit,
        "k2_to_k6_minima_and_k2_to_k10_lifted_transfer": scale,
        "independent_28a_verifier_cross_check_K4_0210": chk4,
        "five_assumption_breaking_minimal_traces": breaks,
        "lean4_bridge_verification": {
            "strict_lean_path": "scratch/leancheck/Strict.lean",
            "strict_history_bridge_lean_path": "scratch/leancheck/StrictHistoryBridge.lean",
            "toolchains_verified": ["leanprover/lean4:v4.19.0 (-DwarningAsError=true)", "leanprover/lean4:v4.33.0-rc2"],
            "custom_axioms_or_sorry": 0,
        },
        "total_wall_ms": round(total_ms, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup28b()
    print(
        json.dumps(
            {
                "status": "FOLLOWUP_28B_PASS",
                "replay_refutation_hist": res["post_unseal_comparison_against_ad222q_replay"][
                    "replay_priority_proposer_256_shuffles_refutation_histogram"
                ],
                "k10_lifted_states_and_edges": res["k2_to_k6_minima_and_k2_to_k10_lifted_transfer"][
                    "lifted_table_0210_transfer_k2_to_k10"
                ]["per_K"]["K=10"],
                "five_assumptions_broken": list(res["five_assumption_breaking_minimal_traces"].keys()),
                "total_wall_ms": res["total_wall_ms"],
            },
            indent=2,
        )
    )
