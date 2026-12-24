"""Regression & Audit Closure Tests for AD2.13-Q Comparison/Verification and Pre-Comparison AD2.14-Q.

Verifies:
  1. Immutability of all prior historical receipts (including `b710106a` receipts `71dc1d95`
     and `645ef595`, Commit-1 pre-key `37b524ab`, and Commit-1 frozen protocols `6e4f2a5d`
     and `aeaaa185`) plus Carbon's separate `AD2.4–AD2.8` proposal bank.
  2. Strict scope & hygiene fences:
     - Zero LM, transformer, attention, or MLX imports in Follow-Ups 12, 13, and 14;
     - Zero built-in Python `hash(...)` calls;
     - Zero machine-local `/Users/` or `/home/` paths in `logs/research_2026_12_23ad_q/*.json`;
     - Explicit non-promotion fence (`exact_optimality_claimed == False`,
       `minimum_width_promoted == False`).
  3. Kernel-compiled Lean 4 artifact `scratch/leancheck/PhaseAD213QTranspositionMaskingBounds.lean`
     (`0` `sorry`, `0` custom `axiom`):
     - Complete 5-element classification of non-identity `S_3` permutations on `Fin 3`;
     - Two-output necessity (`transposition_single_output_masked_against_stable_ref`) and
       two-output sufficiency (`two_distinct_outputs_detect_all_five_s3_perms` /
       `transposition_two_output_iff`);
     - Adaptive tree reduction requiring `baseSumMod3`
       (`adaptive_detector_requires_two_outputs_along_stable_ref`,
       `stable_ref_exclusion_breaks_two_output_requirement`), detection vs identification
       separation (`detection_strictly_weaker_than_identification`), and analytic `Q >= 35`
       lower bound (`ad213q_transposition_thirtyfive_query_analytic_lower_bound`).
  4. Item 1 & Item 2 (`phase_ad_followup12`):
     - `451 vs 454` first-choice exact, `321 vs 333` sole unique, `57 vs 56` AND first-choice,
       `53 vs 56` AND sole, `120 / 120` stable first-choice vs `0 / 120` stable sole;
     - `2A + B` truth-table attribution (`0010` = `A-only` `9/12`, `0100` = `B-only` `10/12`),
       `[1, 2]` equal-histogram witness, `7,130` syntactic rows -> `7,112` distinct functions
       (`18` duplicates);
     - `80` pairwise-distinct held-out functions (`0` overlap with `9,567` and `7,112`).
  5. Item 3 & Item 4 (`phase_ad_followup13`):
     - Pure-stdlib re-verification of archived `4,617 / 225` integer weights (`21` and `42`
       bounds) and `24`- / `51`-word schedules (`1` and `2` base outputs);
     - Exhaustive `703`-teacher (`max 27`, `mean 14.410`) and `1,756`-teacher (`max 53`,
       `mean 18.936`) identification trees;
     - Three-grid anonymous matrix replay (`balance` `6,139.0`, negative findings retained,
       `0` global and per-column `S_3` label-permutation violations, grid sweep, and lazy
       disagreement `18.47x` and `143.49x` memory reductions with exact equivalence).
  6. Item 5 (`phase_ad_followup14` — pre-comparison independent `AD2.14-Q`):
     - Observable-consensus query savings on fixed teachers across `O1..O5`;
     - Nested representation-tier holdouts (`Rep0`, `Rep1`, `Rep2`);
     - Equal-budget (`Q = 16`) false-singleton audit comparison (`no_audit`, `random_audit`,
       `matched_rep_collision_audit`, `independent_challenger_audit`, `0` false alarms on
       in-representation rules);
     - Exact logical sensor necessity report (`0%` on `O1..O4` vs `9.09%` = `40 / 440` on
       `O5` width-10 deployment for the width-`1..9` sensor, plus histogram-sensor witnesses).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
AD22_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_RECEIPTS_AND_PROTOCOLS: dict[Path, str] = {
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
    AD23Q_LOG_DIR / "phase_ad_followup9b_ad210q_audit_uniqueness_and_scale0.json": "ee91bdc1d083ef013f669530b5950eb6979a9fedf31aad44a32f9140646268c6",
    AD23Q_LOG_DIR / "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json": "71dc1d95b4659c7731247ff500abc1cf31aed5dd5ccb8bee0e16c4f2f21264aa",
    AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_frozen_protocol0.json": "b2e7e092dc4d18bd4f70a543d117ec205e6a8a33b2cdf885c48f0b9a9cc1b63f",
    AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json": "645ef59557029190c87956c0b68cd1c0a44d312d7f14485110f3bc0d03bb2677",
    AD23Q_LOG_DIR / "phase_ad_followup12_distinct_heldout_panel_protocol0.json": "6e4f2a5d29b96927bb71b3b990bdf35a7d44c028f45f3287f69b1a07f321fcbd",
    AD23Q_LOG_DIR / "phase_ad_followup14_ad214q_frozen_protocol0.json": "aeaaa185dbe7ad8667041408c6e1a50f4a0f9e5a6fbe320f0b461b7227513b13",
}


def test_historical_receipts_and_commit1_protocols_immutable() -> None:
    for path, exp_sha in PINNED_RECEIPTS_AND_PROTOCOLS.items():
        assert path.is_file(), f"Missing receipt/protocol {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == exp_sha, f"Mutated {path}"
    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md").is_file()


def test_ast_scope_hygiene_and_matrix_planner_isolation() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    target_modules = (
        "llmopt/weightspace/phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout.py",
        "llmopt/weightspace/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix.py",
        "llmopt/weightspace/phase_ad_followup14_ad214q_observable_stopping_and_audits.py",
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

    # Verify AnonymousMatrixPlanner references zero word/operator/target strings:
    src13 = (REPO_ROOT / target_modules[1]).read_text(encoding="utf-8")
    tree13 = ast.parse(src13)
    planner_cls = next(
        n for n in tree13.body if isinstance(n, ast.ClassDef) and n.name == "AnonymousMatrixPlanner"
    )
    planner_src = ast.get_source_segment(src13, planner_cls) or ""
    for forbidden_token in ("0001", "0111", "0010", "0100", "old", "fresh", "trigram"):
        assert forbidden_token not in planner_src, f"Leak token {forbidden_token} in AnonymousMatrixPlanner"

    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Local path leaked in {j_path.name}"


def test_lean4_transposition_masking_bounds_compiled_zero_sorry() -> None:
    lean_path = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD213QTranspositionMaskingBounds.lean"
    olean_path = (
        REPO_ROOT
        / "scratch"
        / "leancheck"
        / ".lake"
        / "build"
        / "lib"
        / "lean"
        / "PhaseAD213QTranspositionMaskingBounds.olean"
    )
    assert lean_path.is_file() and olean_path.is_file()
    assert olean_path.stat().st_mtime >= lean_path.stat().st_mtime
    txt = lean_path.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"\baxiom\b", stripped)
    for thm in (
        "every_non_id_bijection_is_nonIdS3Perm",
        "cyclic_shift_one_hit_detects",
        "transposition_single_output_masked_against_stable_ref",
        "two_distinct_outputs_detect_all_five_s3_perms",
        "transposition_two_output_iff",
        "adaptive_detector_requires_two_outputs_along_stable_ref",
        "stable_ref_exclusion_breaks_two_output_requirement",
        "detection_strictly_weaker_than_identification",
        "ad213q_transposition_thirtyfive_query_analytic_lower_bound",
        "adaptive_s3_detector_thirtyfive_query_lower_bound",
    ):
        assert thm in stripped, f"Missing Lean theorem {thm}"


def test_item1_and_item2_reconciliation_and_80_distinct_heldout() -> None:
    rec = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout0.json").read_text(
            encoding="utf-8"
        )
    )
    it1 = rec["item1_receipt_reconciliation_and_sole_vs_first_choice"]
    assert it1["historical_unseen_distinct_function_count_across_80_rows"] == 5

    pooled = it1["per_policy_five_seed_pooled_first_choice_vs_sole"]
    joint = pooled["joint_event_coverage_then_split"]
    ordinary = pooled["ordinary_disagreement_split"]
    assert joint["first_choice_exact_of_600"] == 451 and ordinary["first_choice_exact_of_600"] == 454
    assert joint["sole_unique_correct_of_600"] == 321 and ordinary["sole_unique_correct_of_600"] == 333
    assert joint["and_triggered_of_120"] == 78 and ordinary["and_triggered_of_120"] == 71
    assert joint["and_first_choice_exact_of_120"] == 57 and ordinary["and_first_choice_exact_of_120"] == 56
    assert joint["and_sole_unique_of_120"] == 53 and ordinary["and_sole_unique_of_120"] == 56

    for pol_row in pooled.values():
        assert pol_row["stable_first_choice_exact_of_120"] == 120
        assert pol_row["stable_sole_unique_of_120"] == 0
        assert pol_row["stable_reverse_order_choice_exact_of_120"] == 0

    ops = it1["corrected_ad212q_k8_operators_index_2A_plus_B"]
    assert ops == {
        "0111_OR": 12,
        "0110_XOR": 12,
        "0010_A_only_index_2A_plus_B": 9,
        "0100_B_only_index_2A_plus_B": 10,
        "0001_AND": 0,
    }
    assert it1["ad212q_equal_histogram_witness_from_receipt"]["answers"] == [1, 2]

    dedup = it1["ad212q_7130_rows_vs_7112_functions_audit"]
    assert dedup["syntactic_row_count"] == 7130
    assert dedup["distinct_functions_len3_to_9_29511"] == 7112
    assert dedup["duplicate_row_count"] == 18

    it2 = rec["item2_distinct_80_heldout_panel_evaluation"]
    assert it2["distinct_functions_verified_29523"] == 80
    assert it2["distinct_functions_verified_29511"] == 80
    assert it2["overlap_with_9567_s3_dictionary"] == 0
    assert it2["overlap_with_7112_cyclic_dictionary"] == 0


def test_item3_and_item4_certificates_trees_and_anonymous_matrix() -> None:
    from llmopt.weightspace.phase_ad_followup13_ad213q_certificates_and_anonymous_matrix import (
        verify_weights_and_schedules_stdlib,
    )

    arch = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup13_ad213q_schedule_and_weight_archive0.json").read_text(
            encoding="utf-8"
        )
    )
    rec = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup13_ad213q_certificates_and_anonymous_matrix0.json").read_text(
            encoding="utf-8"
        )
    )
    assert arch["optimality_and_promotion_fence"]["exact_optimality_claimed"] is False
    assert arch["optimality_and_promotion_fence"]["minimum_width_promoted"] is False

    # Re-verify archived weights and 24/51/28/29 schedules via pure stdlib integer check:
    recheck = verify_weights_and_schedules_stdlib(
        arch["nonnegative_integer_weights"]["pairs_342_sum4617_max225"]["weights"],
        arch["nonnegative_integer_weights"]["pairs_351_sum4617_max225"]["weights"],
        arch["schedules"]["orbit8_24_words"]["words_24"],
        arch["schedules"]["orbit17_51_words"]["words_51"],
        arch["schedules"]["carbon_28_words_342"]["words_28"],
        arch["schedules"]["carbon_29_words_351"]["words_29"],
    )
    assert recheck["pairs_342_non_reversal"]["total_integer_weight"] == 4617
    assert recheck["pairs_342_non_reversal"]["max_single_word_load_over_29523_legal_words"] == 225
    assert recheck["pairs_351_with_reversals"]["certified_1_output_detection_lower_bound"] == 21
    assert recheck["pairs_351_with_reversals"]["certified_2_output_detection_lower_bound"] == 42

    trees = rec["item3_covering_certificates_schedules_and_trees"]["exhaustive_identification_trees"]
    assert trees["cyclic_703_teachers_351_pairs"]["max_identification_depth"] == 27
    assert trees["cyclic_703_teachers_351_pairs"]["mean_identification_depth"] == 14.41
    assert trees["all_s3_1756_teachers_351_pairs"]["max_identification_depth"] == 53
    assert trees["all_s3_1756_teachers_351_pairs"]["mean_identification_depth"] == 18.936

    it4 = rec["item4_anonymous_three_grid_replay_challenges_and_lazy_cost"]
    assert it4["matrix_only_isolation_enforced"] is True
    assert it4["evaluator_target_selection_used_as_learning_signal"] is False
    assert it4["unsupervised_dictionary_wide_selector_picks"] == {
        "3917": "balance",
        "6191": "balance",
        "8713": "balance",
    }
    assert it4["three_grid_q16_summary"]["balance"]["dictionary_of_7112_by_grid"] == [6122, 6156, 6139]
    assert it4["label_permutation_invariance_challenges"]["global_s3_violations_across_5_deterministic_arms"] == 0
    assert it4["label_permutation_invariance_challenges"]["per_column_s3_violations_across_5_deterministic_arms"] == 0
    lazy = it4["lazy_disagreement_vs_full_matrix_memory_and_cost"]
    assert lazy["exact_decision_equivalence_verified"] is True
    assert lazy["grid1600_submatrix_lazy_disagreement"]["memory_reduction_factor_vs_full"] > 18.0
    assert lazy["zero_full_matrix_parametric_lazy"]["memory_reduction_factor_vs_full"] > 140.0


def test_item5_precomparison_ad214q_observable_and_audit_study() -> None:
    rec = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup14_ad214q_observable_stopping_and_audits0.json").read_text(
            encoding="utf-8"
        )
    )
    assert rec["frozen_protocol_sha256"] == "aeaaa185dbe7ad8667041408c6e1a50f4a0f9e5a6fbe320f0b461b7227513b13"

    ax1 = rec["axis1_observable_variation_on_fixed_teachers_rep2"]
    assert ax1["O1_heldout_single_target_word"]["query_savings_consensus_vs_full_law_pct"] > 70.0
    assert ax1["O2_heldout_packet8_deployment"]["query_savings_consensus_vs_full_law_pct"] > 3.0
    assert ax1["O3_length4_subtable_81"]["query_savings_consensus_vs_full_law_pct"] > 3.0
    assert ax1["O1_heldout_single_target_word"]["target_consensus_stop"]["in_dictionary_accuracy_pct_mean"] == 100.0

    ax23 = rec["axis2_and_3_representation_holdouts_and_equal_budget_audits"]
    for w_name in ("Rep0_CountsOnly", "Rep1_CountsAndSingleWindows", "Rep2_FullPairwiseS3"):
        arms = ax23[w_name]["arms"]
        no_fs = arms["no_audit_stop16"]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
        rand_fs = arms["random_audit_cap16"]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
        coll_fs = arms["matched_rep_collision_audit_cap16"]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
        chal_fs = arms["independent_challenger_audit_cap16"]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
        assert rand_fs < no_fs and coll_fs < no_fs and chal_fs < rand_fs and chal_fs < coll_fs, (
            f"Expected audit hierarchy in {w_name}: no={no_fs}, rand={rand_fs}, coll={coll_fs}, chal={chal_fs}"
        )
        for arm_row in arms.values():
            assert arm_row["in_representation_teachers"]["false_refutation_alarms"] == 0
            assert arm_row["budget_accounting_pooled_400_non_dormant"]["equal_query_cap_per_episode"] == 16

    ax4 = rec["axis4_logical_sensor_necessity_report"]
    assert ax4["total_teacher_evaluations"] == 440
    assert (
        ax4["width_1_to_9_word_sensor_29523_probes"]["for_O1_to_O4_in_domain_observables"][
            "new_sensor_required_rate_pct"
        ]
        == 0.0
    )
    assert (
        ax4["width_1_to_9_word_sensor_29523_probes"]["for_O5_extended_width10_deployment_observable"][
            "new_sensor_required_count"
        ]
        == 40
    )
    assert (
        ax4["histogram_summary_sensor_219_canonical_probes"]["for_O4_full_1_to_9_law"][
            "new_order_sensor_required_count"
        ]
        == 300
    )
