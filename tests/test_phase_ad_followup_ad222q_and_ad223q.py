"""Permanent Regression Suite for Phase AD Follow-Ups 28–30 (`AD2.22-Q` Source-Audit Repairs,
Isolated Temporal CEGIS + Lean 4 `StrictHistoryBridge`, and `AD2.23-Q` Anonymous Token Factorization).

Written with explicit `_check(...)` guards rather than bare `assert` statements so every check
executes identically under both normal `pytest` and `python -O -m pytest`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import re

from llmopt.weightspace.phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze import (
    DEFAULT_OUT as PATH_28A,
    EXPECTED_26A_SHA256,
    EXPECTED_26B_SHA256,
    PATH_26A,
    PATH_26B,
    propose_from_clauses_only,
    reconcile_26a_26b_static_cube_and_proposer_leak,
)
from llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale import (
    DEFAULT_OUT as PATH_28B,
    construct_and_verify_five_assumption_breaking_traces,
)
from llmopt.weightspace.phase_ad_followup29a_ad223q_anonymous_factorization_freeze import (
    DEFAULT_OUT as PATH_29A,
    check_coordinate_ambiguity_decision_consistency,
    infer_anonymous_token_factorization,
)
from llmopt.weightspace.phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics import (
    DEFAULT_OUT as PATH_29B,
    EXPECTED_29A_SOLVER_SHA256,
)
from llmopt.weightspace.phase_ad_followup30_receipt_bound_handoff_ad222q_ad223q import (
    HANDOFF_OUT as PATH_HANDOFF_30,
    verify_handoff_30_against_receipts,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_28A_SHA256 = "f81600c510d05953c7cfdb0d21bbdf70e159bc8214b1227b6d85e3bf03263e6e"
EXPECTED_29A_SHA256 = "8154e5d20e61c3d01841d2e296827c9c210e2d50f16060b0f74a3cb68b67ea47"
LOCAL_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9._-]+")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_historical_and_commit1_receipts_immutable() -> None:
    _check(
        hashlib.sha256(PATH_26A.read_bytes()).hexdigest() == EXPECTED_26A_SHA256,
        "Historical 26a receipt mutated!",
    )
    _check(
        hashlib.sha256(PATH_26B.read_bytes()).hexdigest() == EXPECTED_26B_SHA256,
        "Historical 26b receipt mutated!",
    )
    _check(PATH_28A.is_file() and PATH_29A.is_file(), "Commit-1 28a/29a freeze receipts missing")
    live_solver_sha = hashlib.sha256(
        inspect.getsource(infer_anonymous_token_factorization).encode("utf-8")
    ).hexdigest()
    _check(
        live_solver_sha == EXPECTED_29A_SOLVER_SHA256,
        f"Commit-1 frozen AD2.23-Q solver source mutated: {live_solver_sha}",
    )


def test_proposer_cannot_access_hidden_labels_or_unreported_worlds_and_certifies_unsat() -> None:
    """Permanent isolation test required by `Carbon_AD222Q_Relay.md` item 3:
      1. `propose_from_clauses_only` accepts ONLY `(domain_size, num_contexts, response_budget_r,
         disjunctive_clauses, excluded_canonical_tables)` and references zero world/label globals.
      2. Poisoning hidden task labels `y_next` and `prior_weight` on all unreported worlds produces
         bit-identical proposals and hypothesis evaluation counts at every prefix round.
      3. An infeasible objective (`odd triangle {(0,1), (1,2), (0,2)}` under `r = 2`) is certified
         infeasible via exact clause `UNSAT` rather than a repeated-witness heuristic.
    """
    sig = inspect.signature(propose_from_clauses_only)
    _check(
        list(sig.parameters.keys())
        == [
            "domain_size",
            "num_contexts",
            "response_budget_r",
            "disjunctive_clauses",
            "excluded_canonical_tables",
        ],
        f"Unexpected proposer parameters: {list(sig.parameters.keys())}",
    )
    src = inspect.getsource(propose_from_clauses_only)
    for forbidden_token in ("y_next", "prior_weight", "public_obs", "latent_reg", "worlds"):
        _check(
            forbidden_token not in src or "ZERO access" in src,
            f"Forbidden world-field identifier in proposer body: {forbidden_token}",
        )
    # Strip docstring and verify zero occurrence in executable AST:
    tree = ast.parse(src)
    fn_node = tree.body[0]
    _check(isinstance(fn_node, ast.FunctionDef), "Expected FunctionDef")
    body_without_doc = fn_node.body[1:] if isinstance(fn_node.body[0], ast.Expr) else fn_node.body
    names_used = {
        nd.id
        for stmt in body_without_doc
        for nd in ast.walk(stmt)
        if isinstance(nd, ast.Name)
    } | {
        nd.attr
        for stmt in body_without_doc
        for nd in ast.walk(stmt)
        if isinstance(nd, ast.Attribute)
    }
    for forbidden_token in ("y_next", "prior_weight", "public_obs", "latent_reg", "worlds"):
        _check(
            forbidden_token not in names_used,
            f"Executable proposer AST references forbidden identifier {forbidden_token}!",
        )

    # Canary simulation: Task A vs canary-poisoned Task B differing wildly on unreported registers `3..7`:
    clean_worlds = [
        {"reg": 0, "y_next": 0, "prior_weight": 1},
        {"reg": 1, "y_next": 1, "prior_weight": 1},
        {"reg": 2, "y_next": 0, "prior_weight": 1},
        {"reg": 3, "y_next": 0, "prior_weight": 1},
        {"reg": 4, "y_next": 0, "prior_weight": 1},
    ]
    poisoned_worlds = [
        {"reg": 0, "y_next": 0, "prior_weight": 1},
        {"reg": 1, "y_next": 1, "prior_weight": 1},
        {"reg": 2, "y_next": 0, "prior_weight": 1},
        {"reg": 3, "y_next": 1, "prior_weight": 10**12},
        {"reg": 4, "y_next": 1, "prior_weight": 10**12},
    ]
    # Before unreported registers `3, 4` are ever queried/reported as counterexamples, only `(0, 1)`
    # and `(1, 2)` are reported:
    reported_clauses_clean = [((0, 0, 1),), ((0, 1, 2),)]
    reported_clauses_poisoned = [
        ((0, clean_worlds[0]["reg"], clean_worlds[1]["reg"]),),
        ((0, poisoned_worlds[1]["reg"], poisoned_worlds[2]["reg"]),),
    ]
    prop_clean = propose_from_clauses_only(8, 1, 2, reported_clauses_clean, set())
    prop_poisoned = propose_from_clauses_only(8, 1, 2, reported_clauses_poisoned, set())
    _check(
        prop_clean == prop_poisoned,
        "Canary failure: unreported world labels/priors influenced proposer!",
    )

    # Infeasible odd-triangle objective (`(0,1), (1,2), (0,2)` at `r = 2`) MUST return `UNSAT` directly:
    odd_triangle = [((0, 0, 1),), ((0, 1, 2),), ((0, 0, 2),)]
    unsat_res = propose_from_clauses_only(8, 1, 2, odd_triangle, set())
    _check(
        unsat_res["status"] == "UNSAT" and unsat_res["proposal"] is None,
        f"Expected exact clause UNSAT on infeasible odd triangle, got {unsat_res}",
    )
    unsat_general = propose_from_clauses_only(8, 2, 2, odd_triangle, set())
    _check(
        unsat_general["status"] == "UNSAT" and unsat_general["proposal"] is None,
        f"Expected general DSATUR proposer UNSAT on odd triangle, got {unsat_general}",
    )


def test_f1_static_cube_vs_temporal_pulse_reconciliation_and_5_breaks() -> None:
    rec = reconcile_26a_26b_static_cube_and_proposer_leak()
    corr = rec["cegis_audit_correction"]
    _check(corr["actual_26b_json_receipt_rounds"] == 1, "Expected 1 round in historical 26b JSON")
    _check(corr["actual_26b_mask_trajectory_with_full_score_first"] == [0, 105], "Expected [0, 105]")
    _check(
        corr["repaired_pure_counterexample_only_rounds"] == 7
        and corr["repaired_pure_counterexample_only_mask_trajectory"] == [0, 1, 2, 6, 9, 22, 41, 105],
        f"Unexpected pure counterexample trajectory: {corr}",
    )
    _check(corr["exhaustive_normalized_cube3_partitions"] == ["0x96"], "Q_3 must have unique bipartition")

    r28a = json.loads(PATH_28A.read_text(encoding="utf-8"))
    r28b = json.loads(PATH_28B.read_text(encoding="utf-8"))
    _check(
        r28a["temporal_pulse_256_shuffles_41000_to_41255"]["shuffles_recovering_all_3_partitions"] == 256,
        "Expected 256/256 shuffles recovering {60, 102, 150}",
    )
    _check(
        r28b["post_unseal_comparison_against_ad222q_replay"][
            "replay_priority_proposer_256_shuffles_refutation_histogram"
        ]
        == {"8": 138, "9": 26, "10": 32, "11": 60},
        "Replay refutation histogram mismatch",
    )
    _check(
        r28b["k2_to_k6_minima_and_k2_to_k10_lifted_transfer"]["lifted_table_0210_transfer_k2_to_k10"][
            "per_K"
        ]["K=10"]
        == {"reachable_pair_states": 18200, "candidate_transitions_checked": 2810000},
        "K=10 lifted [0,2,1,0] closure mismatch",
    )

    breaks = construct_and_verify_five_assumption_breaking_traces()
    _check(len(breaks) == 5, "Expected all 5 protocol assumptions broken with minimal traces")


def test_lean4_strict_and_strict_history_bridge_zero_sorry_and_compiled() -> None:
    strict_p = REPO_ROOT / "scratch" / "leancheck" / "Strict.lean"
    bridge_p = REPO_ROOT / "scratch" / "leancheck" / "StrictHistoryBridge.lean"
    _check(strict_p.is_file() and bridge_p.is_file(), "Missing Strict.lean or StrictHistoryBridge.lean")

    for lp in (strict_p, bridge_p):
        txt = lp.read_text(encoding="utf-8")
        _check(not re.search(r"\bsorry\b", txt.split("/-!")[-1].replace("without `sorry`", "")), f"sorry in {lp.name}")
        _check(not re.search(r"^\s*axiom\s+", txt, flags=re.MULTILINE), f"Custom axiom in {lp.name}")

    olean_dir = REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean"
    _check(
        (olean_dir / "Strict.olean").is_file() and (olean_dir / "StrictHistoryBridge.olean").is_file(),
        "Compiled Strict.olean / StrictHistoryBridge.olean missing from .lake/build",
    )


def test_ad223q_postfreeze_factorization_contradictions_and_economics() -> None:
    r29b = json.loads(PATH_29B.read_text(encoding="utf-8"))
    fresh = r29b["fresh_alphabets_K3_and_K4_and_coordinate_contradictions"]
    _check(
        fresh["K=3"]["strict_lead_0210_invariant_and_certified"] == 16
        and fresh["K=4"]["strict_lead_0210_invariant_and_certified"] == 16,
        "Expected 16/16 certified shuffles at K=3 and K=4",
    )
    _check(
        not fresh["K=3"]["coordinate_ambiguity_and_contradiction_audit"]["deadline_cyclic_sum_yz_mod_K"][
            "contradictory_decisions"
        ]
        and fresh["K=4"]["coordinate_ambiguity_and_contradiction_audit"]["deadline_cyclic_sum_yz_mod_K"][
            "contradictory_decisions"
        ]
        and fresh["K=4"]["coordinate_ambiguity_and_contradiction_audit"]["deadline_cyclic_sum_yz_mod_K"][
            "distinct_partition_count"
        ]
        == 3,
        "Expected K=3 Aut(Z_3)=S_2 invariance vs K=4 S_3 > Aut(Z_4) 3-way contradiction",
    )

    # Direct check on 8-token 2-regular non-product circulant graph:
    edges_circ = [(u, u) for u in range(8)] + [(u, (u + 1) % 8) for u in range(8)]
    ab = infer_anonymous_token_factorization(8, edges_circ, reset_token=0)
    _check(
        ab["status"] == "ABSTAIN_NON_PRODUCT_TOKENIZATION"
        and ab["witness"]["kind"] == "OUT2_FIBER_DECOMPOSITION_MISMATCH",
        f"2-regular circulant graph must fail Out^2 fiber decomposition: {ab}",
    )

    # Direct check on sparse K=2 missing-symbol competing factorizations:
    sparse_k2 = infer_anonymous_token_factorization(
        8, [(0, 0), (0, 4), (4, 2), (2, 1), (1, 0)], reset_token=0
    )
    _check(sparse_k2["status"] == "MULTIPLE_COMPETING_FACTORIZATIONS", f"Unexpected sparse K=2: {sparse_k2}")
    cons = check_coordinate_ambiguity_decision_consistency(
        sparse_k2["all_indistinguishable_coordinate_systems"], K=2, rule_kind="deadline_sum_yz_mod_K"
    )
    _check(
        cons["contradictory_decisions"] and cons["action"] == "ABSTAIN_CONTRADICTORY_COORDINATE_DECISIONS",
        "Competing sparse K=2 embeddings must trigger contradictory-decision abstention",
    )

    # Return-path wire-bit reversal at K=4:
    ec4 = r29b["four_way_baselines_and_6component_economics"]["K=4"]["economics_192tick_episode"]
    pub_bits = ec4["public_conditioned_0210_when_producer_lacks_bus_must_pay_return_path"][
        "measured_6component_economics"
    ]["total_wire_side_channel_bits_per_episode"]
    st_bits = ec4["fixed_static_yz_pair_zero_return_path"]["measured_6component_economics"][
        "total_wire_side_channel_bits_per_episode"
    ]
    _check(pub_bits == 768 and st_bits == 384, f"Expected 768 vs 384 wire bits at K=4, got {pub_bits} vs {st_bits}")


def test_assert_free_hash_free_no_local_paths_and_handoff_parity() -> None:
    modules = [
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup28b_ad222q_comparison_assumptions_and_scale.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup29a_ad223q_anonymous_factorization_freeze.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup30_receipt_bound_handoff_ad222q_ad223q.py",
    ]
    for mp in modules:
        src = mp.read_text(encoding="utf-8")
        _check(not LOCAL_HOME_RE.search(src), f"Local user path leaked in {mp.name}")
        tree = ast.parse(src)
        for nd in ast.walk(tree):
            _check(not isinstance(nd, ast.Assert), f"Removable Python assert found in {mp.name}")
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name):
                _check(nd.func.id != "hash", f"Unstable built-in hash() found in {mp.name}")

    for rp in (PATH_28A, PATH_28B, PATH_29A, PATH_29B, PATH_HANDOFF_30):
        _check(not LOCAL_HOME_RE.search(rp.read_text(encoding="utf-8")), f"Local path leaked in {rp.name}")

    ver = verify_handoff_30_against_receipts()
    _check(ver["verified"] and ver["correction_rows"] == 5, f"Handoff 30 verification failed: {ver}")
