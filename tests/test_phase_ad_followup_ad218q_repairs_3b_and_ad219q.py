"""Regression & Integrity Tests for Question 3b Alphabet Repair & Stable-Charging Lean Proofs,
`AD2.18-Q` Five-Item Source-Audit Repairs, and `AD2.19-Q` Prototype & Sealed Holdout Evaluation.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from llmopt.weightspace.phase_ad_followup23b_ad218q_audit_repairs import (
    check_alternating_2w_lower_bound_repaired,
    search_w_plus_k_repaired,
    verify_screening_decision,
    verify_scoped_exclusion_certificate,
)
from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import (
    run_seven_verifier_mutation_tests,
    simulate_stream_with_sync_and_checkpoints,
    synthesize_controller_plans,
    test_memoryless_signal_factorization as check_memoryless_signal_factorization,
    verify_controller_plan,
)
from llmopt.weightspace.phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks import (
    _simulate_epoch_crc_checkpoint_rollback,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_23Q = REPO_ROOT / "logs" / "research_2026_12_23ad_q"
LOG_24Q = REPO_ROOT / "logs" / "research_2026_12_24ad_19q"
LOCAL_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_historical_and_commit1_frozen_receipts_immutable() -> None:
    assert _sha256(LOG_23Q / "phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json") == (
        "45dd46ea0966935511e2de8747d6692e0f14f3767eaa23ebf4394045c8121ac9"
    )
    assert _sha256(LOG_23Q / "phase_ad_followup21b_ad217q_full_audit_and_replay0.json") == (
        "2233469556cbc158237c352b2a79ec2b84b7a5fa003e27f5a8d342720aff0af4"
    )
    assert _sha256(LOG_24Q / "phase_ad_followup24a_ad219q_frozen_protocol0.json") == (
        "43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2"
    )


def test_ast_zero_removable_asserts_no_builtin_hash_and_privacy_hygiene() -> None:
    py_modules = [
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup23a_question3b_alphabet_repair_and_audit.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup23b_ad218q_audit_repairs.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup24a_ad219q_prototype_and_generator_freeze.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks.py",
    ]
    for mod_p in py_modules:
        src = mod_p.read_text(encoding="utf-8")
        assert not LOCAL_PATH_RE.search(src), f"Local path leaked in {mod_p.name}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Removable Python assert forbidden in {mod_p.name}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Unstable built-in hash() forbidden in {mod_p.name}"
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod_name = getattr(node, "module", "") or ""
                assert "qserve" not in mod_name and "qtower" not in mod_name

    json_receipts = [
        LOG_24Q / "phase_ad_followup23a_question3b_alphabet_repair_and_audit0.json",
        LOG_24Q / "phase_ad_followup23b_ad218q_audit_repairs0.json",
        LOG_24Q / "phase_ad_followup24a_ad219q_frozen_protocol0.json",
        LOG_24Q / "phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json",
    ]
    for jp in json_receipts:
        text = jp.read_text(encoding="utf-8")
        assert not LOCAL_PATH_RE.search(text), f"Local path leaked in {jp.name}"


def test_question3b_lean4_proofs_regressions_and_separated_statuses() -> None:
    lean_dir = REPO_ROOT / "scratch" / "leancheck"
    assert _sha256(lean_dir / "ClockWidth.lean") == (
        "420e04b11f9ecce34b0f4b1066078e21b776086c7bcef0dcb329471500e55b70"
    )
    assert _sha256(lean_dir / "AlphabetProjection.lean") == (
        "008d66bae4972a6386176ca5a59bd9a650da96752bba011766ba21448935d059"
    )
    for mod in ("ClockWidth", "AlphabetProjection", "ClockWidthStableCharging"):
        lp = lean_dir / f"{mod}.lean"
        op = lean_dir / ".lake" / "build" / "lib" / "lean" / f"{mod}.olean"
        assert lp.is_file() and op.is_file(), f"Missing Lean source or compiled .olean for {mod}"
        txt = lp.read_text(encoding="utf-8")
        assert "sorry" not in txt and "\naxiom " not in txt

    rec = json.loads(
        (LOG_24Q / "phase_ad_followup23a_question3b_alphabet_repair_and_audit0.json").read_text(encoding="utf-8")
    )
    assert rec["axiom_repository_modified"] is False
    regs = {r["width_w"]: r for r in rec["alphabet_projection_regressions"]}
    for w in (2, 4, 8, 16):
        assert regs[w]["binary_peak"] == w
        assert regs[w]["ternary_alias_peak"] == w
        assert regs[w]["ternary_rejection_peak"] == w + 1

    num = rec["numerical_corrections"]
    assert num["schedule_cutoff_at_b16"] == {"c_eq_3": 51544, "c_eq_1": 41768}
    assert num["refuted_5500_remark_at_c1"]["inequality_2HL_le_P_half_holds"] is False
    n7 = num["binary_jump_N_eq_2_pow_k_plus_k_plus_1_convergence"][1]
    assert n7["N"] == 7 and n7["exact_ratio_numerator"] == 53 and n7["exact_ratio_denominator"] == 32

    st = rec["question_3_separated_statuses"]
    assert st["Q3b_general_joint_asymptotic_sum"]["status"] == "reviewed_hand_argument_not_yet_full_lean"
    assert st["Q3b_general_joint_asymptotic_sum"]["priority_claim"] is False


def test_ad218q_five_source_audit_repairs_and_live_verifiers() -> None:
    rec = json.loads((LOG_24Q / "phase_ad_followup23b_ad218q_audit_repairs0.json").read_text(encoding="utf-8"))
    hist = rec["historical_followup22_reconciliation"]
    assert hist["historical_wins_or_ties_vs_b1_reported"] == 111
    assert hist["reconciled_wins_or_ties_vs_b1_with_80_u1_ties"] == 191
    assert hist["historical_wins_or_ties_vs_b3_reported"] == 109
    assert hist["reconciled_wins_or_ties_vs_b3_with_80_u1_ties"] == 189
    assert abs(hist["historical_u1_fraction_of_b4_gap"] - 0.976453) < 1e-5
    assert abs(hist["historical_u2_to_u4_saving_vs_b4_pct"] - 0.1412) < 1e-3

    # Verify conservation of wins + ties + losses across all subsets and both metrics:
    ev = rec["repaired_equal_execution_320_evaluation"]
    for block in [ev["overall_all_320"], ev["u2_to_u4_excluding_u1_240"], *ev["by_family"].values()]:
        n = block["count"]
        for metric_wtl in (block["win_tie_loss_modeled"], block["win_tie_loss_measured"]):
            for row in metric_wtl.values():
                assert row["strict_wins"] + row["exact_ties"] + row["strict_losses"] == n

    # Live verifier checks on period-17 pulse, nonwitness alternating fallback, and W precondition:
    mask17 = np.arange(2048) % 17 == 0
    assert verify_screening_decision(
        {"decision_type": "bounded_screening_decision", "screen_kind": "period_1_to_16_interior_screen"},
        {"active_step_mask": mask17},
    ).ok
    assert not verify_scoped_exclusion_certificate(
        {"certificate_kind": "nonperiodic_readout_horizon_bound"},
        {"active_step_mask": mask17},
    ).ok

    T_adj = ((1, 2, 1), (1, 1, 2), (1, 2, 2))
    Y_adj = (0, 0, 1)
    alt = check_alternating_2w_lower_bound_repaired(T_adj, Y_adj, 10)
    assert alt["verified"] is False and alt["certified_lower_bound"] is None
    assert search_w_plus_k_repaired(T_adj, Y_adj, 10, width_w_exclusion_subcert=None)["status"] == "unknown"


def test_ad219q_prototype_reversal_sealed_holdout_and_axiom_fixtures() -> None:
    rec = json.loads(
        (LOG_24Q / "phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json").read_text(encoding="utf-8")
    )
    assert rec["frozen_commit1_protocol_sha256"] == (
        "43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2"
    )
    assert rec["post_freeze_retuning_performed"] is False

    exp = rec["exposed_dev_replication_and_4arm_cpp17_reversal"]
    assert exp["certificates_verified"] == 744
    assert exp["mutations_rejected"] == 1488
    assert exp["unique_behaviors"] == {"all_248": 172, "archive_188": 132, "fresh_60": 40}
    assert exp["by_price"]["6"]["tasks_using_less_internal_memory"] == 146
    assert exp["by_price"]["6"]["strict_tree_wins_over_fixed_subset"] == 81
    assert exp["by_price"]["6"]["existential_1bit_corruption_vulnerable"] == 146

    rev = exp["direct_42_producer_ownership_cpp17_reversal"]
    assert rev["cases_count"] == 42 and rev["unique_behaviors_count"] == 22
    assert rev["case_weighted_ratios"]["supplied_speedup_vs_ordinary"] > 1.5
    assert rev["case_weighted_ratios"]["rebuilt_buffer_time_vs_ordinary"] > 1.0

    disj = rec["split_behavior_disjointness_audit"]
    assert disj["wl_sealed_unique_behaviors"] == 24
    assert disj["wl_sealed_overlap_with_any_prior_split"] == 0

    cp = rec["wl1_finite_machines_5arm_challenge"]["corruption_and_late_metadata_checkpoint_recovery"]
    assert cp["unguarded_plans_corrupted"] > 0
    assert cp["checkpoint_guarded_post_recovery_errors"] == 0

    sealed = rec["wl_sealed_resetting_block_automata_holdout"]
    assert sealed["panel_evaluation"]["verification_error_count"] == 0
    assert sealed["typed_verifier_boundary_v1_quotient_fixtures_verified"] > 0
    assert sealed["native_axiom_controller_verifier_status"] == "pending"

    # Live prototype unit test on 2-history counterexample + 7-mutation suite + checkpoint recovery:
    T_live = tuple(
        tuple((1 - b) * 4 + (q + d) % 4 for d in ((0, 0, 1) if b == 0 else (0, 1, 1)))
        for b in range(2)
        for q in range(4)
    )
    Y_live = tuple((q + b) % 3 for b in range(2) for q in range(4))
    O_live = [tuple(b for b in range(2) for _ in range(4))]
    mf = check_memoryless_signal_factorization(T_live, Y_live, O_live)
    assert mf["factors_through_O"] is False and "history_a" in mf["witness_collision"]

    syn = synthesize_controller_plans(T_live, Y_live, O_live, rent=8, price=6)
    w = syn["plans"]["winner"]
    assert verify_controller_plan(T_live, Y_live, O_live, w, 8, 6).ok
    assert all(run_seven_verifier_mutation_tests(T_live, Y_live, O_live, w, 8, 6).values())
    sim19 = simulate_stream_with_sync_and_checkpoints(
        T_live, Y_live, O_live, w, [i % 3 for i in range(128)], fault_mode="flip_one_bit", fault_step=19, checkpoint_stride=16
    )
    assert sim19["unguarded_output_errors"] > 0 and sim19["guarded_post_recovery_errors"] == 0
    sim21_crc = _simulate_epoch_crc_checkpoint_rollback(
        T_live, Y_live, O_live, w, [i % 3 for i in range(96)], fault_mode="flip_one_bit", fault_step=21, checkpoint_stride=16
    )
    assert sim21_crc["committed_output_errors"] == 0
