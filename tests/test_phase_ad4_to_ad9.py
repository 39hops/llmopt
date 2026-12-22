"""Regression & Mutation Tests for Phase AD4–AD9:
  - AD4: Wide-to-three compression replay (`adaptive 16/16`, `fixed 11/16`, `fresh 4/10` distinct;
         `64` deletion obstructions; `0/30` primary AC6.2 transfer; `2x2` factorial exact strict winners).
  - AD5: Parameter-locus isolation, ~71% upward drift mechanism, frozen endangered-gate rescue rule vs
         sensing switcher, and preserved negative transfer of raw evolved rule on 5/5 unrelated tabular tasks.
  - AD6: SHA-256-bound W/Y5/Z/AA/AB historical reconciliation and task-blind counterexample proposer
         across unseen 7v/9v graphs (`18/18` separable + `6/6` UNKNOWN, `0` false claims), 96-state
         instruments (`12/12` connected + `12/12` UNKNOWN, `0` false accepts), and 36-unit RNNs (`0` false locks).
  - AD7: `llmopt.verifier_boundary.v1` live valid + 12 invalid/corrupted proof rejections, read-only
         `axiom_sym` partial-coverage attribution, and open skip `[1,2]` / bias-free `[3,4]` preservation.
  - AD8: Oracle-free hardware-timed runtime (`0` supplied oracle fields, `0` wrong answers across all 8
         streaming workloads, quantified `140/140` archive-discard loss & `4/4` bimodal midpoint loss)
         + equal-quality (`7/7` arms `<= 3.45` nats) full-loaded-byte Apple Metal recheck with withdrawn
         Haar `225.37 us` and losing Qwen Koopman `0.5389x` kept visible.
  - AD9: Permanent coverage inventory CI checks (`scripts/verify_coverage_inventory.py`) + red-to-green
         mutation rejections for missing dependencies, SHA-256 tampering, and misleading promotions.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom import (
    build_canonical_v1_fixtures,
    run_negative_and_corruption_suite,
    verify_fixture_v1,
)
from scripts.verify_coverage_inventory import validate_coverage_inventory


REPO_ROOT = Path(__file__).resolve().parents[1]
AD_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"


def test_ad4_and_ad5_compression_and_optimizer_mechanism() -> None:
    rec = json.loads((AD_LOG_DIR / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json").read_text(encoding="utf-8"))

    ad4_rep = rec["ad4_packet_compression_replay"]
    ac61 = ad4_rep["ac61_deletion"]
    assert ac61["mod11_parents_total"] == 16
    assert ac61["deletion_certificates_total"] == 64
    assert ac61["duplicate_feature_obstructions"] + ac61["convex_hull_obstructions"] == 64
    distinct = ac61["distinct_outcomes_not_pooled"]
    assert distinct["adaptive_development_parents_solved"] == "16/16"
    assert distinct["fixed_schedule_push_pull_parents_solved"] == "11/16"
    assert distinct["fresh_prospective_parents_solved"] == "4/10"

    ac62 = ad4_rep["ac62_opt"]
    assert ac62["primary_800step_1deletion_transfer_wins"] == "0/30"
    assert ac62["primary_800step_cold_start_wins"] == "0/80"

    fac = rec["ad4_factorial_2x2_crossing"]
    assert fac["exact_dyadic_strict_winners_verified"] >= 16

    ad5 = rec["ad5_optimizer_mechanism_and_transfer"]
    assert len(ad5["frozen_rule_and_controller_sha256"]) == 64
    # Preserved negative transfer on all 5 unrelated tabular tasks for raw evolved rule
    tab = ad5["unseen_tabular_5tasks_transfer"]
    assert len(tab) == 5
    for row in tab:
        ev_ce = row["arms"]["evolved_rule"]["mean_test_ce_loss"]
        ad_ce = row["arms"]["adam"]["mean_test_ce_loss"]
        assert ev_ce > ad_ce, f"Expected negative transfer on {row['task']}: {ev_ce} vs {ad_ce}"


def test_ad6_blind_measurement_discovery_and_reconciliation() -> None:
    rec = json.loads((AD_LOG_DIR / "phase_ad6_blind_measurement_discovery0.json").read_text(encoding="utf-8"))

    prop = rec["proposer_design"]
    assert prop["task_identity_blind"] is True
    assert prop["structural_hints_supplied"] is False

    v1 = rec["validation_1_unseen_7v_9v_graphs"]
    assert v1["total_unseen_7v_9v_blind_pairs"] == 24
    assert v1["stage_b_fixed_library_selection_separated"] == 0
    assert v1["stage_a_operator_invention_separated"] == 18
    assert v1["stage_c_honest_unknown_abstentions"] == 6
    assert v1["false_claims"] == 0

    v2 = rec["validation_2_unseen_96state_instruments"]
    assert v2["connected_low_dim_certified"] == "12/12"
    assert v2["disconnected_full_rank_honest_unknown_fallback"] == "12/12"
    assert v2["false_accepts"] == 0
    assert v2["mean_self_update_cost_reduction_x"] > 50.0

    v3 = rec["validation_3_trained_36unit_recurrent_models"]
    assert v3["structured_models_installed"] == "3/4"
    assert v3["chaotic_controls_honest_unknown_fallback"] == "2/2"
    assert v3["false_locks_on_chaotic_controls"] == 0


def test_ad7_verifier_boundary_live_and_mutations() -> None:
    fixtures = build_canonical_v1_fixtures()
    assert len(fixtures) == 5
    for fx in fixtures:
        ok, errs = verify_fixture_v1(fx)
        assert ok is True and errs == [], f"Valid fixture {fx['fixture_id']} failed: {errs}"

    suite = run_negative_and_corruption_suite(fixtures)
    assert suite["valid_fixtures_verified"] == "5/5"
    assert suite["invalid_and_corrupted_mutations_rejected"] == "12/12"

    rec = json.loads((AD_LOG_DIR / "phase_ad7_verifier_boundary_and_axiom0.json").read_text(encoding="utf-8"))
    assert rec["readonly_axiom_interface_bridge"]["sibling_repo_modified"] is False
    audit = rec["formal_evidence_and_open_intervals_audit"]
    assert audit["open_skip_7_9_interval_preserved"] == [1, 2]
    assert audit["open_biasfree_5_6_7_9_15_interval_preserved"] == [3, 4]
    assert audit["smt_vs_lean4_kernel_boundary_intact"] is True
    assert audit["conditional_hypothesis_promotion_blocked"] is True


def test_ad8_oracle_free_runtime_and_equal_quality_metal() -> None:
    rec = json.loads((AD_LOG_DIR / "phase_ad8_oracle_free_runtime_and_metal0.json").read_text(encoding="utf-8"))

    t1 = rec["track1_oracle_free_end_to_end_runtime"]
    assert len(t1["oracle_fields_removed"]) == 5
    wls = {w["workload_id"]: w for w in t1["workloads"]}
    assert len(wls) == 8
    for wid, w in wls.items():
        assert w["oracle_fields_supplied"] is False
        assert w["wrong_answers_vs_direct"] == 0, f"Wrong answers on {wid}"

    assert wls["E2E_2_HIDDEN_INTERACTION_RELU_GRID_N64"]["net_wall_speedup_x"] > 5.0
    assert wls["E2E_4_MIDSTREAM_SHIFT_AT_Q60_ARCHIVE_RECOVERY"]["shift_recoveries"] >= 1
    assert wls["E2E_6_SHORT_BATCH_Q3_DIRECT_WIN"]["probe_and_compile_setup_charged_us"] == 0.0
    assert "STOP_DIRECT" in wls["E2E_7_FULL_RANK_NONLINEAR_MIXER_STOP"]["controller_decision"]
    assert "STOP_DIRECT" in wls["E2E_8_CHEAP_8D_ALU_DOT_MEASURED_STOP"]["controller_decision"]

    abl = t1["explicit_failure_mode_ablations"]
    assert abl["irreversible_discard_without_archive_on_E2E_4_wrong_answers"] == 121
    assert abl["irreversible_discard_without_archive_on_E2E_4_max_abs_error"] > 0.4
    assert abl["single_mean_midpoint_interpolation_on_E2E_5_wrong_answers"] == 2
    assert abl["oracle_free_hybrid_controller_wrong_answers_across_all_8"] == 0

    t2 = rec["track2_equal_quality_full_loaded_bytes_metal"]
    assert t2["nvidia_extrapolation_claimed"] is False
    if t2.get("mlx_available"):
        arms = {r["arm"]: r for r in t2["equal_quality_d768_arms"]}
        assert len(arms) == 7
        for aname, row in arms.items():
            assert row["reached_equal_quality_band"] is True, f"{aname} missed equal-quality NLL band"
            mem = row["memory_bytes_full_accounting"]
            assert mem["full_loaded_model_plus_kv_bytes"] > mem["projection_only_loaded_bytes"]
            assert mem["mlx_metal_measured_peak_inference_bytes"] > 0

        hist = t2["retained_visible_historical_withdrawals_and_losses"]
        assert hist["haar_aliased_withdrawn_figure_us"]["value_us"] == 225.37
        assert "WITHDRAWN" in hist["haar_aliased_withdrawn_figure_us"]["status"]
        assert hist["losing_live_qwen25_05b_token_predictor"]["speedup_x"] == 0.5389


def test_ad9_permanent_coverage_inventory_and_anti_promotion_ci() -> None:
    inv_path = REPO_ROOT / "docs" / "phase_ad_coverage_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))

    # Clean inventory must pass with 0 errors
    assert validate_coverage_inventory(inv, REPO_ROOT) == []

    # Mutation 1: Missing code dependency must fail CI
    m_missing_code = copy.deepcopy(inv)
    m_missing_code["claims"][0]["code_paths"].append("llmopt/weightspace/nonexistent_module_xyz.py")
    errs1 = validate_coverage_inventory(m_missing_code, REPO_ROOT)
    assert any("missing code dependency" in e for e in errs1)

    # Mutation 2: Receipt SHA-256 tampering must fail CI
    m_bad_sha = copy.deepcopy(inv)
    for c in m_bad_sha["claims"]:
        if c["receipt_path"] is not None:
            c["receipt_sha256"] = "0" * 64
            break
    errs2 = validate_coverage_inventory(m_bad_sha, REPO_ROOT)
    assert any("receipt_sha256 mismatch" in e for e in errs2)

    # Mutation 3: Misleading promotion of withdrawn Haar 225.37 us (`failed` -> `implemented`) must fail CI
    m_promote_haar = copy.deepcopy(inv)
    for c in m_promote_haar["claims"]:
        if c["claim_id"] == "CLM_HIST_HAAR_ALIASED_225US":
            c["classification"] = "implemented"
    errs3 = validate_coverage_inventory(m_promote_haar, REPO_ROOT)
    assert any("CLM_HIST_HAAR_ALIASED_225US" in e for e in errs3)

    # Mutation 4: Misleading promotion of blocked PR #33 Mod-5 census (`blocked` -> `implemented`) must fail CI
    m_promote_pr33 = copy.deepcopy(inv)
    for c in m_promote_pr33["claims"]:
        if c["claim_id"] == "CLM_GOV_PR33_MOD5_CENSUS_HOLD":
            c["classification"] = "implemented"
    errs4 = validate_coverage_inventory(m_promote_pr33, REPO_ROOT)
    assert any("CLM_GOV_PR33_MOD5_CENSUS_HOLD" in e for e in errs4)

    # Mutation 5: Misleading promotion of SMT result to LEAN4_KERNEL_UNCONDITIONAL must fail CI
    m_promote_smt = copy.deepcopy(inv)
    for c in m_promote_smt["claims"]:
        if c["claim_id"] == "CLM_AC1_SKIP_MOD5_MOD6_SMT":
            c["evidence_tier"] = "LEAN4_KERNEL_UNCONDITIONAL"
    errs5 = validate_coverage_inventory(m_promote_smt, REPO_ROOT)
    assert any("LEAN4_KERNEL_UNCONDITIONAL" in e for e in errs5)

    # Mutation 6: Erasing omitted early phases A & B from remaining_coverage_gaps must fail CI
    m_erase_gaps = copy.deepcopy(inv)
    m_erase_gaps["remaining_coverage_gaps"]["omitted_or_pre_lettered_early_phases"] = []
    errs6 = validate_coverage_inventory(m_erase_gaps, REPO_ROOT)
    assert any("omitted/pre-lettered early phases A and B" in e for e in errs6)
