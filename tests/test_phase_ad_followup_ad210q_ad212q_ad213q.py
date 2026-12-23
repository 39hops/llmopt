"""Regression & Audit Closure Tests for AD2.10-Q, Clean-Room AD2.12-Q Replay, and AD2.13-Q Joint Coverage & Tighter Covering Bounds.

Verifies:
  1. Immutability of all prior historical receipts (including Commit 1's chronological
     pre-key freeze `phase_ad_followup9_ad210q_prekey_independent_decomposition0.json`
     at `37b524ab...`) and preservation of Carbon's separate `AD2.4–AD2.8` proposal bank.
  2. Strict scope & hygiene fences:
     - Zero LM, transformer, attention, or MLX imports in Follow-Up 9, 9b, 10, and 11;
     - Zero built-in Python `hash(...)` calls;
     - Zero machine-local `/Users/` or `/home/` paths in `logs/research_2026_12_23ad_q/*.json`.
  3. Kernel-compiled Lean 4 artifacts (`0` `sorry`, `0` custom `axiom` declarations):
     - `scratch/leancheck/PhaseAD210QConditionalUniqueness.lean` (ordinary matrix-unit
       uniqueness, unsaturated `64->4096` and saturated `25->729` exit uniqueness with
       `E_i * 0 = E_i != 0` model inhabitation, and all 5 sharpness countermodels including
       the 18-generator `Z_2`-step-parity hidden-generator countermodel);
     - `scratch/leancheck/PhaseAD212QTrigramCoveringBounds.lean` (`342` non-reversal pairs,
       `16 * 21 = 336 < 342` worst-case 16-query AND impossibility, and `Q >= 20`
       Schönheim integer degree-counting lower bound).
  4. `AD2.10-Q` post-key audit & clean-room C++ scale verification (`29,862` small cells,
     `24/24` shuffles, `24/24` misaligned rejections, `192/192` single-cell rejections,
     `0/58` unrelated-join generalization, `100,663,296` raw vs `35,141,602` projected
     `k = 3` transitions, word boundaries up to `512`, and `186,240` + calibrated
     non-degenerate chain checks).
  5. `AD2.12-Q` clean-room replay & challenges (`187` variable-arm singletons, `16`
     matched pairs, `465` classes, `4`-answer exactness vs `5`-answer uniqueness,
     `1,400` `simple` [`1,240` on `155` correct controls] vs `1,232` `balance`,
     `16` width-4 three-way witnesses, `{3: 16, 2: 16}` teaching minima, `5` row
     shuffles, `48` unobserved-label challenges, `34/36` equal-count contradictions,
     `48/67 -> 66/67`, `000` alternating false singleton, and `0/12` fresh AND).
  6. `AD2.13-Q` finite covering bounds (`[21 .. 28]` on `342` pairs, `[21 .. 29]` on
     `351` pairs with direct verification of every covering schedule) and 5-seed
     `600`-task discovery benchmark (`joint_event_coverage_then_split` vs
     `tiered_gate_K8_disagreement` vs `ordinary_disagreement_split`, cost-aware
     stopping `384 -> 240 -> 144` Pareto frontier, `S_3` transposition fixed-point
     masking, and honest `13/16` stop-at-singleton unseen false singletons vs
     `9.0/16` random-budget justified abstentions).
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
from pathlib import Path
import re

from llmopt.weightspace.phase_ad_followup9b_ad210q_audit_uniqueness_and_scale import (
    ControlReject,
    decompose_with_codes_or_reject,
    run_item3_uniqueness_sharpness_checks,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AD22_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_HISTORICAL_AND_PREKEY_RECEIPTS: dict[Path, str] = {
    AD22_LOG_DIR / "phase_ad2_interaction_study0.json": "0ef7613724351e6cf26434106b69cc4ea7a9e02e94dd75748207c59b7652db05",
    AD22_LOG_DIR / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json": "c9e19357db05abe31911123ad15141addd6da3b72a81f6c976a5d00a1abb9ddb",
    AD22_LOG_DIR / "phase_ad_followup1_bias_and_locus_repairs0.json": "fba7b31f2ab5eaf9eb7b7367f68a91c345fb8193a3862cc6ad1f49bf987df707",
    AD22_LOG_DIR / "phase_ad_followup2_frozen_transfer_protocol0.json": "af24244d94466dd3047c2ec8390afcb0af13c6dc8d3d430406f91867f0de7e63",
    AD22_LOG_DIR / "phase_ad_followup2_exposed_repro_and_blind_transfer0.json": "51b7a3dcbb7c48fee3cfec1e2a7bc89f192f8e2403f77381abc5b872fbeff911",
    AD22_LOG_DIR / "phase_ad_followup3_audit_repairs_and_matched_fit0.json": "0e2bd8d66433360854c97d6271ed88e3d552cf4b9a399e520f6ebbe39da2ebe3",
    AD22_LOG_DIR / "phase_ad_followup4_frozen_fresh_generators_protocol0.json": "8563177e678f610bae96a45f2a7b3fb062da47004e5c80a96387920cbaf1d905",
    AD22_LOG_DIR / "phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json": "00e6c241f6a3eb4c416190681ad85d49083a1a937634ccdad57396e55040d192",
    AD23Q_LOG_DIR / "phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json": "c4772bfdc143649b42b91cbb810122f1b4779e4ae9f79906c6606a05c7d00a8c",
    AD23Q_LOG_DIR / "phase_ad_followup6_frozen_layer_discovery_protocol0.json": "022df104931bd0a6401b13e95c69cec6ff82790ab25662e0c50c22ec1794fa8d",
    AD23Q_LOG_DIR / "phase_ad_followup6_layer_computation_discovery0.json": "88cbf1399611288058a476822514c00a882d86e360c23d3c8a10f9f13e04fd9c",
    AD23Q_LOG_DIR / "phase_ad_followup7_ad211q_audit_and_replication0.json": "645c7522598f726ed8dec5c33b9774cc38e02233771892499711a96a2ce74171",
    AD23Q_LOG_DIR / "phase_ad_followup8_ad212q_frozen_protocol0.json": "1ff494926fc307acc88c6073772a86b96a17bab4543c61e6af964ffae723bea6",
    AD23Q_LOG_DIR / "phase_ad_followup8_ad212q_misspecification_and_challenger0.json": "099f34e2c4a4193998ca2b6311b210aa5c58f790f433f92d2782ab82d4944373",
    AD23Q_LOG_DIR / "phase_ad_followup9_ad210q_prekey_independent_decomposition0.json": "37b524abfa50557061f630c7d59952d3acb08e44ce67013bce982789b6fc7d52",
    AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_frozen_protocol0.json": "b2e7e092dc4d18bd4f70a543d117ec205e6a8a33b2cdf885c48f0b9a9cc1b63f",
}


def test_prekey_freeze_and_historical_receipts_immutable() -> None:
    for p, exp_sha in PINNED_HISTORICAL_AND_PREKEY_RECEIPTS.items():
        assert p.is_file(), f"Missing receipt {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == exp_sha, f"Mutated frozen receipt {p}"

    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md").is_file()


def test_ast_scope_fence_and_json_local_path_hygiene() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    target_modules = (
        "llmopt/weightspace/phase_ad_followup9_ad210q_prekey_table_decomposition.py",
        "llmopt/weightspace/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale.py",
        "llmopt/weightspace/phase_ad_followup10_ad212q_cleanroom_replay_and_challenges.py",
        "llmopt/weightspace/phase_ad_followup11_ad213q_joint_coverage_and_bounds.py",
    )
    for rel in target_modules:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Built-in hash() forbidden in {rel}:{node.lineno}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports

    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Local path leaked in {j_path.name}"


def test_lean4_ad210q_and_ad212q_ad213q_modules_compiled_zero_sorry() -> None:
    for mod_name, required_theorems in (
        (
            "PhaseAD210QConditionalUniqueness",
            (
                "ordinary_matrix_unit_conditional_uniqueness",
                "joint_exit_conditional_uniqueness",
                "saturated_exit_conditional_uniqueness",
                "thinOrdMul_sharpness",
                "threePortTopMul_sharpness",
                "topFloorMul_sharpness",
                "satForgetExitMul_sharpness",
                "parityGradedMul_hidden_generator_breaks_uniqueness",
            ),
        ),
        (
            "PhaseAD212QTrigramCoveringBounds",
            (
                "trigram_and_pair_counts",
                "card_coveredNonRevPairs_le_21",
                "ad212q_sixteen_query_and_impossibility",
                "card_incidentNonRevPairs_ge_25",
                "ad213q_tighter_twenty_query_lower_bound",
            ),
        ),
    ):
        lean_p = REPO_ROOT / "scratch" / "leancheck" / f"{mod_name}.lean"
        olean_p = (
            REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean" / f"{mod_name}.olean"
        )
        assert lean_p.is_file(), f"Missing {lean_p}"
        assert olean_p.is_file(), f"Missing compiled .olean {olean_p}"
        raw = lean_p.read_text(encoding="utf-8")
        stripped = re.sub(r"/-.*?-/", "", raw, flags=re.DOTALL)
        code_lines = [ln.split("--")[0] for ln in stripped.splitlines()]
        code_only = "\n".join(code_lines)
        assert not re.search(r"\bsorry\b", code_only), f"sorry found in {mod_name}.lean"
        assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), f"custom axiom in {mod_name}.lean"
        for thm in required_theorems:
            assert thm in code_only, f"Missing theorem {thm} in {mod_name}.lean"


def test_ad210q_prekey_and_postkey_audit_uniqueness_and_scale_receipt() -> None:
    prekey = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup9_ad210q_prekey_independent_decomposition0.json").read_text(
            encoding="utf-8"
        )
    )
    assert prekey["key_or_learned_or_synth_inspected_prior_to_freeze"] is False
    assert prekey["instances_decomposed"] == 9
    assert prekey["total_transition_cells_reconstructed_exact"] == 29862
    assert prekey["fixed_size_memorizers_selected"] == 0

    rec9b = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup9b_ad210q_audit_uniqueness_and_scale0.json").read_text(
            encoding="utf-8"
        )
    )
    it2 = rec9b["item2_transitions_alignment_and_controls"]
    assert it2["prekey_freeze_verification"]["matches_pinned_sha256"] is True
    assert it2["packet_learned_exact_matches"] == 9
    assert it2["small_transitions_verified"] == 29862
    assert "QUOTIENT_CODING_CONVENTION_ONLY" in it2["exit_25_row_saturation_convention"]

    ctrls = it2["controls"]
    assert ctrls["consistent_shuffles_recovered"] == "24/24"
    assert ctrls["misaligned_rejection_rate"] == "24/24"
    assert ctrls["single_cell_rejection_rate"] == "192/192"
    assert ctrls["unrelated_join_products_outcomes"] == {"scalar_memorization_failure": 58}
    assert ctrls["unrelated_join_generalization_rate"].startswith("0/58")

    # Live check of Item 3 sharpness countermodels & ControlReject fail-closed behavior:
    live_it3 = run_item3_uniqueness_sharpness_checks()
    assert live_it3["audit_catch_zero_vs_nonempty_joins"]["E0_mul_zero_equals_E0"] is True
    assert live_it3["audit_catch_zero_vs_nonempty_joins"]["E0_mul_zero_equals_zero"] is False
    assert live_it3["countermodels"]["E_additional_hidden_generators_parityGradedMul"]["breaks_uniqueness"] is True
    assert (
        live_it3["countermodels"]["E_additional_hidden_generators_parityGradedMul"][
            "two_label_subalgebra_transitions_exact"
        ]
        == 768
    )

    bad_tables = [[[0, 0], [0, 1]], [[0, 0], [0, 1]]]  # Two semilattices -> must reject!
    try:
        decompose_with_codes_or_reject(bad_tables)
        raise AssertionError("Expected ControlReject on duplicate semilattices")
    except ControlReject as exc:
        assert str(exc) == "no_unique_semilattice"

    it4 = rec9b["item4_cleanroom_scale_chains_and_costs"]
    assert it4["k3_exhaustive"]["raw_operator_comparisons_verified"] == 100663296
    assert it4["k3_exhaustive"]["distinct_projected_counts_by_family"] == {
        "16": 512,
        "25": 729,
        "64": 4096,
    }
    assert it4["k3_exhaustive"]["distinct_projected_transitions"] == 35141602
    assert {63, 64, 65, 127, 128, 129, 257, 512}.issubset(
        set(it4["word_boundaries_and_adversarial_densities"]["orders_tested"])
    )
    assert it4["word_boundaries_and_adversarial_densities"]["zero_mismatches"] is True
    assert it4["long_chains_without_reencoding"]["standard_total_intermediate_checks"] == 186240
    for row in it4["long_chains_without_reencoding"]["calibrated_nondegenerate_root_schedule"]:
        assert 0 < row["positive_root_0_to_1"] < row["batch"]
        assert 0 < row["positive_root_0_to_exit"] < row["batch"]
    assert it4["separate_cost_accounting"]["cpp_compile_ms"] > 0.0
    assert len(it4["separate_cost_accounting"]["packing_and_memory_footprint"]) == 6


def test_ad212q_cleanroom_replay_and_challenges_receipt() -> None:
    rec10 = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json").read_text(
            encoding="utf-8"
        )
    )
    s12 = rec10["items1_and_2_historical_singletons_and_teaching"]
    assert s12["singleton_count_reconstructed"] == 187
    assert s12["singleton_breakdown"] == {
        "core_singletons": 139,
        "dormant_twin_controls": 16,
        "shifted_errors_total": 32,
        "matched_error_pairs": 16,
    }
    assert s12["expanded_classes_per_error"] == 465
    assert s12["legal_coded_domain_words_1_to_9"] == 29523

    # Separate 4-answer exactness (32/32, 0/32 unique) from 5-answer uniqueness (32/32, 32/32 unique):
    simple_curve = s12["step_progression_0_to_5"]["simple"]
    assert simple_curve[4]["preferred_rule_exact_of_32"] == 32
    assert simple_curve[4]["unique_in_expanded_pool_of_32"] == 0
    assert simple_curve[5]["preferred_rule_exact_of_32"] == 32
    assert simple_curve[5]["unique_in_expanded_pool_of_32"] == 32

    pols = s12["policy_comparison_all_187"]
    assert pols["simple"]["purchases_total_on_187"] == 1400
    assert pols["simple"]["purchases_on_155_correct_controls"] == 1240
    assert pols["balance"]["purchases_total_on_187"] == 1232
    assert pols["balance"]["unique_at_cap_of_187"] == 144
    assert pols["simple"]["unique_at_cap_of_187"] == 32
    assert pols["fixed5"]["exact_at_cap_of_32"] == 0
    assert pols["random5"]["exact_at_cap_of_32"] == 0

    assert s12["shortest_width4_three_way_witness_count"] == 16
    assert s12["pair_0_156_witness"] == {
        "cases": [0, 156],
        "z": [0, 0, 0, 2],
        "x": [4, 4, 4, 0],
        "answers": [0, 1, 2],
    }
    assert s12["oracle_teaching_minima_histogram"] == {"3": 16, "2": 16}
    assert s12["adversarial_challenges"]["row_shuffle_mismatches"] == 0
    assert s12["adversarial_challenges"]["unobserved_label_invariance_violations"] == 0

    s3 = rec10["item3_representation_contradictions_and_gates"]
    assert s3["dictionary_sizes"] == {
        "signed_counts": 578,
        "plus_windows": 854,
        "plus_pairwise_gates": 7130,
    }
    assert s3["single_window_36_comparison"]["pair"]["equal_histogram_contradiction_witnesses_of_36"] == 34
    assert s3["single_window_36_comparison"]["pair"]["exact_total_of_36"] == 29
    assert s3["reversal_and_second_round_diagnostic"]["reversal_instances"] == 18
    assert s3["reversal_and_second_round_diagnostic"]["reversal_unique_functions"] == 9
    assert s3["reversal_and_second_round_diagnostic"]["continued_narrow_base_exact_of_67"] == 48
    assert s3["reversal_and_second_round_diagnostic"]["rich_composition_exact_of_67"] == 66
    assert s3["alternating_odd_length_wrong_singleton_counterexample"] == {
        "word": "000",
        "predicted": 0,
        "truth": 1,
    }
    assert s3["dormant10_observational_impossibility"]["differences_from_stable_sum"] == 0
    assert s3["gated_challenge_k_sweep"]["8"]["fresh_exact_of_60"] == 43
    assert s3["fresh_and_outcome_preserved"]["exact_at_K8_of_12"] == 0
    assert s3["fresh_and_outcome_preserved"]["never_triggered_positive_event_of_12"] == 10


def test_ad213q_covering_bounds_schedules_and_five_seed_benchmark() -> None:
    proto_p = AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_frozen_protocol0.json"
    rec11 = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json").read_text(
            encoding="utf-8"
        )
    )
    tb = rec11["track_b_multi_seed_active_discovery"]
    assert tb["frozen_protocol_sha256"] == hashlib.sha256(proto_p.read_bytes()).hexdigest()

    # Track A: Verify tighter lower bounds (20 Lean, 21 exact integer dual LP) and directly verify
    # the 28-word (342 non-reversal pairs) and 29-word (351 all-distinct pairs) schedules!
    ta = rec11["track_a_finite_covering_bounds_and_schedules"]
    b342 = ta["bounds_summary_342_non_reversal_pairs"]
    b351 = ta["bounds_summary_351_all_distinct_pairs"]
    assert b342["ad212q_naive_pair_count_lower_bound"] == 17
    assert b342["lean4_schonheim_degree_lower_bound"] == 20
    assert b342["exact_integer_dual_lp_lower_bound"] == 21
    assert b342["explicit_attainable_schedule_upper_bound"] == 28
    assert b351["exact_integer_dual_lp_lower_bound"] == 21
    assert b351["explicit_attainable_schedule_upper_bound"] == 29

    # Direct combinatorial check of every exported length-9 covering schedule word:
    words_342 = ta["attainable_schedule_342"]["schedule_words"]
    words_351 = ta["attainable_schedule_351"]["schedule_words"]
    assert len(words_342) == 28 and len(words_351) == 29

    cov342: set[tuple[str, str]] = set()
    for w in words_342:
        assert len(w) == 9 and set(w).issubset({"0", "1", "2"})
        tris = sorted({w[k : k + 3] for k in range(7)})
        for a, b in itertools.combinations(tris, 2):
            if b != a[::-1]:
                cov342.add((a, b))
    assert len(cov342) == 342

    cov351: set[tuple[str, str]] = set()
    for w in words_351:
        assert len(w) == 9 and set(w).issubset({"0", "1", "2"})
        tris = sorted({w[k : k + 3] for k in range(7)})
        for a, b in itertools.combinations(tris, 2):
            cov351.add((a, b))
    assert len(cov351) == 351

    # Track B: Verify 5-seed aggregate findings, planning cost advantage, cost-aware Pareto curve,
    # and honest unseen-family stop-at-singleton false confidence vs random-budget refutations!
    agg = tb["five_seed_aggregate_by_policy"]
    assert len(tb["per_seed_detailed"]) == 5

    cov_pol = agg["joint_event_coverage_then_split"]
    ord_pol = agg["ordinary_disagreement_split"]
    k8_pol = agg["tiered_gate_K8_disagreement"]
    bal_pol = agg["cost_aware_coverage_stop_balanced"]
    fru_pol = agg["cost_aware_coverage_stop_frugal"]
    fix_pol = agg["fixed_covering_schedule_prefix16"]
    rnd_pol = agg["uniform_random_16"]

    assert cov_pol["rare_and_exact_of_24"]["mean"] > k8_pol["rare_and_exact_of_24"]["mean"] * 2.5
    assert cov_pol["rare_and_exact_of_24"]["mean"] >= ord_pol["rare_and_exact_of_24"]["mean"]
    assert ord_pol["isolated_planning_ms"]["mean"] > cov_pol["isolated_planning_ms"]["mean"] * 5.0
    assert fix_pol["rare_and_triggered_of_24"]["mean"] >= 16.0
    assert fix_pol["rare_and_exact_of_24"]["mean"] <= 1.0  # Triggering without adaptive post-split fails!

    assert (
        fru_pol["wasted_purchases_on_24_stable_controls"]["mean"]
        < bal_pol["wasted_purchases_on_24_stable_controls"]["mean"]
        < cov_pol["wasted_purchases_on_24_stable_controls"]["mean"]
    )
    assert (fru_pol["wasted_purchases_on_24_stable_controls"]["mean"], bal_pol["wasted_purchases_on_24_stable_controls"]["mean"], cov_pol["wasted_purchases_on_24_stable_controls"]["mean"]) == (144.0, 240.0, 384.0)

    # Honest out-of-dictionary stop-at-singleton finding:
    assert cov_pol["unseen_false_singletons_of_16"]["mean"] == 13.0
    assert rnd_pol["unseen_justified_abstentions_of_16"]["mean"] >= 8.5
    assert len(tb["sample_unseen_refutation_witnesses"]) >= 1
    assert (
        tb["sample_unseen_refutation_witnesses"][0]["witness_prefix"][-1][
            "remaining_dictionary_survivors"
        ]
        == 0
    )
