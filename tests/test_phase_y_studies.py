"""End-to-end invariant and provenance checks for Phase Y (`Y1`–`Y12`) receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "logs" / "research_2026_12_21y"

Y_STUDY_FILES = (
    "phase_y1_measurement_invention_and_library0.json",
    "phase_y2_conditional_option_pricing_service0.json",
    "phase_y3_uncertainty_aware_selector0.json",
    "phase_y4_factorized_graph_answer_dynamics0.json",
    "phase_y5_hidden_feedback_and_mechanism_separation0.json",
    "phase_y6_exception_and_guard_learning0.json",
    "phase_y7_exact_quotient_and_forgetting0.json",
    "phase_y8_structured_operator_search_and_mixing0.json",
    "phase_y9_long_horizon_exported_metal_models0.json",
    "phase_y10_matched_accuracy_fluids_and_precision0.json",
    "phase_y11_executable_binding_and_certificates0.json",
    "phase_y12_live_challenge_runtime0.json",
)


def _load(name: str) -> dict:
    p = REC_DIR / name
    assert p.is_file(), f"Missing Phase Y receipt: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_all_phase_y_receipts_no_scipy() -> None:
    all_jsons = sorted(REC_DIR.glob("*.json"))
    assert len(all_jsons) >= 26, f"Expected >=26 Phase Y receipts, found {len(all_jsons)}"
    for p in all_jsons:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "phase_x6_clean_room_blind_outputs_v1_y0_repaired0.json":
            # Raw python3 -I pure-stdlib blind proposer output carries no scipy_imported field.
            assert doc.get("scipy_imported") is not True
        else:
            assert doc.get("scipy_imported") is False, f"{p.name} violated no-scipy invariant"


def test_y1_to_y3_core_invariants() -> None:
    y1 = _load("phase_y1_measurement_invention_and_library0.json")
    assert y1["transfer_six_arms"]["frozen_learned_library"]["exact_solves"] == 8
    assert y1["transfer_six_arms"]["frozen_learned_library"]["false_transfers"] == 0
    assert y1["transfer_six_arms"]["weak_base"]["exact_solves"] == 1

    y2 = _load("phase_y2_conditional_option_pricing_service0.json")
    assert y2["original_data_sha256_preserved"] is True
    assert y2["physical_archive_io"]["zlib"]["sha256_roundtrip_ok"] is True
    assert y2["physical_archive_io"]["lzma"]["sha256_roundtrip_ok"] is True
    for chk in y2["discrete_y5_hypothesis_sets_never_averaged"]:
        assert chk["edge_count"]["averaged_prediction_forbidden"] is True

    y3 = _load("phase_y3_uncertainty_aware_selector0.json")
    assert y3["calibration_extrapolation_check"]["quadratic_negative_implausible"] is True
    pols = {r["policy"]: r for r in y3["policy_summary"]}
    assert pols["Quadratic_Fit_Extrap"]["faster_median_slower_mean_trap"] is True
    assert pols["Monotone_Constrained"]["mean_ms"] < pols["Direct"]["mean_ms"]
    assert pols["Bounded_Two_Method_Race"]["mean_ms"] < pols["Direct"]["mean_ms"]


def test_y4_factorized_graph_dynamics_and_axiom() -> None:
    y4 = _load("phase_y4_factorized_graph_answer_dynamics0.json")
    assert y4["graph_sha256"] == "c46f4666660828d79a1442df1c5ded60d862801e4b488d618a316748fa43be1a"
    disc = y4["part1_raw_refit"]["cap_256_discovery"]
    assert (disc["all"]["order"], disc["endpoint"]["order"], disc["shuffle"]["order"]) == (148, 140, 241)
    assert y4["part1_raw_refit"]["exact_factorization_P148_eq_P140_x5_cubic"] is True
    assert y4["part1_raw_refit"]["witness_idlelib_grep_to_abc_h140"]["abs_error"] == 278
    assert y4["part1_raw_refit"]["axiom_cpp23_bigint_verification"]["poly_factor_ok"] is True
    assert y4["part1_raw_refit"]["axiom_cpp23_bigint_verification"]["witness_err_ok"] is True
    assert y4["part3_p140_12_choice_menu"]["best_coverage_by_budget_140_to_148"] == [596, 622, 647, 666, 679, 680, 680, 683, 684]
    assert y4["part2_standalone_minimal_polys"]["p_j_fails_to_divide_P148_mod_p1"] == 0
    assert y4["part2_standalone_minimal_polys"]["proj_degree_mismatches"] == 0
    assert y4["part4_runtime_benchmarks"]["lower_degree_and_binary_power_loss_witness"]["long_horizon_h2000_single_query"]["binary_power_loses_to_linear"] is True


def test_y5_hidden_feedback_and_ambiguity_control() -> None:
    y5 = _load("phase_y5_hidden_feedback_and_mechanism_separation0.json")
    assert y5["blind_isolation"]["all_queries_rooted_isomorphism_invariant"] is True
    assert y5["blind_isolation"]["evaluator_probe_absent_from_blind_grammar"] is True
    ab = y5["mandatory_5v_ab_ambiguity_control"]
    assert ab["counted_as_blind_discovery"] is False
    assert ab["regime2_contains_both_A_and_B"] is True
    assert ab["regime3_separates_A_from_B"] is True
    assert ab["permanent_equality_proof"]["r_at_10"] == 7
    assert y5["suite_summary"]["wrong_uniqueness_declarations_total"] == 0
    for pol in ("expected_info_per_cost", "minimax_worst_partition", "random_choice"):
        agg = y5["suite_summary"]["policy_aggregates"][pol]
        assert agg["covered"] == 16
        assert agg["wrong_unique"] == 0
        assert agg["untouched_ok"] == agg["untouched_tot"]

    from llmopt.weightspace.phase_y5_blind_mechanism_proposer import verify_query_isomorphism_invariance

    assert verify_query_isomorphism_invariance(ab["A"]) is True
    assert verify_query_isomorphism_invariance(ab["B"]) is True


def test_y6_and_y7_invariants() -> None:
    y6 = _load("phase_y6_exception_and_guard_learning0.json")
    assert y6["dev_control"]["naive_failures"] == 1
    assert y6["dev_control"]["guarded_failures"] == 0
    assert y6["summary"]["guard_alone_zero_fail_heldout_N"] == 4
    assert y6["summary"]["exception_table_failed_heldout_N"] == 5
    assert y6["summary"]["fallback_zero_fail_all_5"] == 5

    y7 = _load("phase_y7_exact_quotient_and_forgetting0.json")
    a72 = y7["part_a_exact_moore_quotient"]["automaton_72"]
    assert a72["withheld_mod2_check"]["factors_through_quotient"] is True
    assert a72["withheld_flag_check"]["status"] == "COLLISION_WITNESS_FOUND"
    assert a72["withheld_tag_check"]["status"] == "COLLISION_WITNESS_FOUND"
    for m in ("continuous", "discrete", "vq"):
        assert y7["part_b_mlx_withheld_question_forgetting"][m]["intervention_sham_mean_abs_logit_diff"] == 0.0


def test_y8_and_y9_operator_search_and_reloaded_metal_models() -> None:
    y8 = _load("phase_y8_structured_operator_search_and_mixing0.json")
    assert y8["dev_only_split"]["y9_confirm_touched"] is False
    assert y8["part_a_exact_search"]["known_reconstructed"]["W(12,9)"]["nnz"] == 108
    assert y8["part_a_exact_search"]["known_reconstructed"]["W(12,9)"]["verified"] is True
    sig4 = y8["part_b_cpu_exact_mixing_control"]["signed_transpose_64x12_W9"][3]
    assert sig4["min_nnz"] == 639 and sig4["max_nnz"] == 693
    assert abs(sig4["mean_nnz"] - 664.8776) < 0.01

    y9 = _load("phase_y9_long_horizon_exported_metal_models0.json")
    assert y9["metal_kernel_qualification"]["all_passed"] is True
    assert y9["metal_kernel_qualification"]["alias_rejected"] is True
    assert y9["confirm_split_manifest"]["exact_sha256_collisions"] == 0
    assert y9["confirm_split_manifest"]["max_stride1_5word_jaccard_cross"] < 0.25
    assert y9["confirm_split_manifest"]["max_stride1_5word_jaccard_within"] < 0.25
    st640 = y9["stage_640_5seeds_reloaded"]
    assert len(st640) == 8
    for arm, info in st640.items():
        assert info["all_5_reloaded_fresh_subprocess"] is True, arm
        assert info["max_reload_drift_nats"] <= 1e-3, arm
    holm = {r["comparison"]: r for r in y9["paired_t_tests_640_vs_W12_k9_holm"]}
    assert holm["W12_k9_Metal_Fixed - Dense_INT4g64_Fused"]["p_holm"] < 1e-4


def test_y10_y11_y12_invariants() -> None:
    y10 = _load("phase_y10_matched_accuracy_fluids_and_precision0.json")
    assert y10["part_a_fluids"]["finite_time_singularity_conclusion"] is None
    assert len(y10["part_a_fluids"]["fixed_T0p20_grids"]["N16"]["solvers"]) == 9
    assert y10["part_b_precision"]["decimal_vs_binary64"]["separate_tasks_verified"] is True
    assert y10["part_b_precision"]["context_restored_after_exception"] is True
    assert y10["part_b_precision"]["reciprocal_chart_checks"]["straddle_0_status"] == "UNKNOWN"
    mandel = y10["part_b_precision"]["fresh_mandelbrot_recomputation_1200_pts"]
    assert mandel["receipt_replay"] is False
    assert mandel["matches_466_592_652_669_203"] is True

    y11 = _load("phase_y11_executable_binding_and_certificates0.json")
    assert y11["all_verdicts_pass"] is True
    assert len(y11["mutations_21"]) == 21
    assert all(v["passed_fail_closed"] for v in y11["mutations_21"].values())
    assert y11["axiom_cpp23_bridge"]["all_pass"] is True
    assert y11["lean4_certificates"]["cumulative_propositions_verified"] == 284

    y12 = _load("phase_y12_live_challenge_runtime0.json")
    assert y12["all_verdicts_pass"] is True
    assert y12["timer_reconciliation_sample_w2_cold"]["exact_reconciliation_ns_diff"] == 0
    assert y12["workloads"]["W6_out_of_family_unsupported"]["abstained_cleanly"] is True


def test_frozen_invariants_and_claim_ledger() -> None:
    w16_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_w16_blind_structure_proposer.py"
    w16_sha = hashlib.sha256(w16_path.read_bytes()).hexdigest()
    assert w16_sha.startswith("1d40e4f8"), f"Frozen W16 proposer mutated: {w16_sha}"

    gate = _load("phase_y0_mandatory_repair_gate0.json")
    assert gate["mod5_minimum_width_theorem_status"] == "ON_HOLD_PENDING_EXTERNAL_REVIEW"

    from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger

    ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    res = verify_claim_ledger(ledger, REPO_ROOT)
    assert res["all_passed"] is True, f"Claim ledger failures: {res['details']}"
