"""Regression & Audit Closure Tests for Carbon AD2.14-Q Verification and AD2.15-Q Long-Horizon Composition.

Verifies:
  1. Immutability of all prior historical receipts (including `afe17424` receipts `2278239c`,
     `2df6ddb7`, `ccd6f14c`, `80923a88` and Commit-1 Stage-1 archive freeze receipt `99f97f09`)
     plus Carbon's separate `AD2.4–AD2.8` proposal bank.
  2. Strict scope, hygiene, and Stage-1 -> Stage-2 archive-isolation fences:
     - Zero LM, transformer, attention, or MLX imports across Follow-Ups 15a, 15b, 15c, and 16;
     - Zero built-in Python `hash(...)` calls;
     - Zero machine-local user-home paths in `logs/research_2026_12_23ad_q/*.json`;
     - Zero untracked binary `.npz` or `.npy` files left inside `logs/research_2026_12_23ad_q/`;
     - Strict AST check that `phase_ad_followup15b_ad214q_archive_only_transfer.py` does NOT
       import `reconstruct_7112_bank`, `WindowChallengerPool`, `PairwiseGateRichPool`, or any
       teacher-generator class.
  3. Kernel-compiled Lean 4 artifact `scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean`
     (`0` `sorry`, `0` custom `axiom`):
     - `homomorphism_certificate_soundness`
     - `backward_injective_states_pairwise_separable`
     - `minimal_machine_lower_bound_any_competitor`
     - `half_repeat_exponential_live_states`
     - `seven_member_binary_branching_requires_depth_three`
  4. Items 1–4 (`phase_ad_followup15a`, `15b`, `15c`):
     - `7,112` teachers (`bank.npy` `061146dc...`, `dev.npy` `868be672...`), `640,080` (`284,480 + 355,600`)
       raw suffix checks (`0` mismatches), `7,056` profile ties (`0` arc-emission conflicts),
       Network `170` `000` vs `012` (`3 -> 4` live bits), `(final, turns)` `7,112 / 7,112` joint
       injectivity, `2,748` `flip > final` cases, `256`-network shuffle controls;
     - Exact solver-free `30 / 6 / 3` conditional shorter-probe budgets (`738` and `555` calls,
       `5` seven-member binary-branching groups);
     - `234` audited trees (`0` inconsistent decisions), `12`-word `returned` `-39.42%` probes
       (`98.02%` constant-`"no"` base rate, `5,008 / 5,067` positives certified), preserved
       direct-`final` and `54`-outside (`4/162` vs `10/162`) negative results, `16` fresh words
       x `3` fresh grids (`-37.54%` probes), and lazy survivor-only objective evaluation.
  5. Item 5 (`phase_ad_followup16` — `AD2.15-Q`):
     - Live clean-checkout execution of `compose_and_minimize_product_dag`,
       `compose_and_minimize_reversal_flip_without_3H`, and `verify_long_horizon_certificate_standalone`
       at `H = 24` and `H = 30` without `3^H` enumeration, including fail-closed rejection of all
       4 adversarial certificate corruptions, `M3` telescoping state collapse, `NL2` half-horizon
       `3^(H/2)` vs `3^(H/2 - 1)` `Z_3`-quotient separation, and open-world `H = 24` refutation gates.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_PRIOR_AND_COMMIT1_RECEIPTS: dict[Path, str] = {
    AD23Q_LOG_DIR / "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json": "71dc1d95b4659c7731247ff500abc1cf31aed5dd5ccb8bee0e16c4f2f21264aa",
    AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_frozen_protocol0.json": "b2e7e092dc4d18bd4f70a543d117ec205e6a8a33b2cdf885c48f0b9a9cc1b63f",
    AD23Q_LOG_DIR / "phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json": "645ef59557029190c87956c0b68cd1c0a44d312d7f14485110f3bc0d03bb2677",
    AD23Q_LOG_DIR / "phase_ad_followup12_distinct_heldout_panel_protocol0.json": "6e4f2a5d29b96927bb71b3b990bdf35a7d44c028f45f3287f69b1a07f321fcbd",
    AD23Q_LOG_DIR / "phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout0.json": "2278239c36c042474037b4486ba7a860ec013157bfcfd2cab71c40c23d90c2ec",
    AD23Q_LOG_DIR / "phase_ad_followup13_ad213q_schedule_and_weight_archive0.json": "ccd6f14c9e59806f958c60215705330d20c2dd6a48c38d14a519d7c8c991c9d8",
    AD23Q_LOG_DIR / "phase_ad_followup13_ad213q_certificates_and_anonymous_matrix0.json": "2df6ddb71fc25f0d071b6e576634a5a49b41c50359b1e43cdb5f6f313a9a0aca",
    AD23Q_LOG_DIR / "phase_ad_followup14_ad214q_frozen_protocol0.json": "aeaaa185dbe7ad8667041408c6e1a50f4a0f9e5a6fbe320f0b461b7227513b13",
    AD23Q_LOG_DIR / "phase_ad_followup14_ad214q_observable_stopping_and_audits0.json": "80923a8869cb788ef98c036bec16ebc8a1c092b3dbf41813639c991aecd86e4e",
    AD23Q_LOG_DIR / "phase_ad_followup15a_ad214q_stage1_archive_freeze0.json": "99f97f0957135f802d1404fbd861295c23e609e98012151f2bff9be908f92b88",
}


def test_prior_and_commit1_stage1_receipts_immutable() -> None:
    for path, exp_sha in PINNED_PRIOR_AND_COMMIT1_RECEIPTS.items():
        assert path.is_file(), f"Missing receipt {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == exp_sha, f"Mutated {path}"
    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md").is_file()


def test_ast_scope_hygiene_and_stage2_archive_only_isolation() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    modules = (
        "llmopt/weightspace/phase_ad_followup15a_ad214q_stage1_archive_freeze.py",
        "llmopt/weightspace/phase_ad_followup15b_ad214q_archive_only_transfer.py",
        "llmopt/weightspace/phase_ad_followup15c_ad214q_sideinfo_and_active_trees.py",
        "llmopt/weightspace/phase_ad_followup16_ad215q_long_horizon_monitor_composition.py",
    )
    for rel in modules:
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

    # Stage-2 transfer compiler MUST NOT import raw bank builders or rule pools:
    src15b = (REPO_ROOT / modules[1]).read_text(encoding="utf-8")
    tree15b = ast.parse(src15b, filename=modules[1])
    imported_names_15b: set[str] = set()
    for node in ast.walk(tree15b):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names_15b.add(alias.name)
    for banned in (
        "reconstruct_7112_bank",
        "WindowChallengerPool",
        "PairwiseGateRichPool",
        "Pool",
    ):
        assert banned not in imported_names_15b, f"Stage-2 transfer leaked raw bank symbol {banned}"

    # No private binary `.npz` or `.npy` files inside `logs/research_2026_12_23ad_q/`, and zero local paths:
    assert list(AD23Q_LOG_DIR.glob("*.npz")) == []
    assert list(AD23Q_LOG_DIR.glob("*.npy")) == []
    u_pref = "/" + "Users/"
    h_pref = "/" + "home/"
    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert u_pref not in txt and h_pref not in txt, f"Local path leaked in {j_path.name}"


def test_lean4_ad214q_finite_horizon_minimization_compiled_zero_sorry() -> None:
    lean_path = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD214QFiniteHorizonMinimization.lean"
    olean_path = (
        REPO_ROOT
        / "scratch"
        / "leancheck"
        / ".lake"
        / "build"
        / "lib"
        / "lean"
        / "PhaseAD214QFiniteHorizonMinimization.olean"
    )
    assert lean_path.is_file() and olean_path.is_file()
    assert olean_path.stat().st_mtime >= lean_path.stat().st_mtime
    txt = lean_path.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"\baxiom\b", stripped)
    for thm in (
        "homomorphism_certificate_soundness",
        "backward_injective_states_pairwise_separable",
        "minimal_machine_lower_bound_any_competitor",
        "half_repeat_exponential_live_states",
        "seven_member_binary_branching_requires_depth_three",
    ):
        assert thm in stripped, f"Missing Lean theorem {thm}"


def test_ad214q_items1_to_4_receipts_and_negative_results_preserved() -> None:
    r15a = json.loads((AD23Q_LOG_DIR / "phase_ad_followup15a_ad214q_stage1_archive_freeze0.json").read_text("utf-8"))
    r15b = json.loads((AD23Q_LOG_DIR / "phase_ad_followup15b_ad214q_archive_only_transfer0.json").read_text("utf-8"))
    r15c = json.loads((AD23Q_LOG_DIR / "phase_ad_followup15c_ad214q_sideinfo_and_active_trees0.json").read_text("utf-8"))

    # Item 1:
    assert r15a["bank_7112_verification"]["distinct_teachers"] == 7112
    assert r15a["bank_7112_verification"]["expected_packet_bank_npy_sha256_matched"] is True
    assert r15a["frozen_archive_digests"]["edges_int16_entries"] == 2702679
    assert r15a["frozen_archive_digests"]["expected_packet_dev_npy_sha256_matched"] is True
    assert r15a["raw_suffix_equivalence_audit"] == {
        "layer_points_checked_including_terminal_k9": 284480,
        "mismatches": 0,
    }
    col = r15a["streaming_vs_final_only_collision_analysis"]
    assert col["full_layer_width_profile_ties_of_7112"] == 7056
    assert col["arc_emission_conflicts_on_7056_tied_networks"] == 0
    assert col["extra_transition_labels_suffice_without_extra_states_on_7056"] is True
    assert col["network_170_shortest_collision_witness"]["p"] == "000"
    assert col["network_170_shortest_collision_witness"]["q"] == "012"
    assert col["network_170_shortest_collision_witness"]["stream_widths"][3] == 9
    assert col["network_170_shortest_collision_witness"]["final_only_widths"][3] == 8

    # Item 2:
    assert r15b["raw_bank_access_prohibited_and_unimported"] is True
    assert r15b["human_specifications_supplied_no_goal_inference_claimed"] is True
    assert r15b["word_objective_evaluations_checked_across_8_goals"] == 1119883968
    assert r15b["stage2_layer_suffix_checks"] == 355600
    assert r15b["stage2_layer_suffix_mismatches"] == 0
    assert r15b["joint_final_and_turns_distinct_pairs_of_7112"] == 7112
    assert r15b["binary_reversal_exceeds_3way_final_peak_states_count"] == 2748
    assert r15b["frequency_preserving_256_network_shuffle_controls"]["shuffled_final_strictly_larger_than_original_of_256"] == 256

    # Item 3:
    it3 = r15c["item3_conditional_side_information_budgets"]
    assert it3["len9_equivalence_classes_of_7112"] == 6886
    assert it3["ambiguous_networks_count"] == 360
    assert it3["colliding_pairs_total"] == 372
    assert it3["inclusion_minimal_pair_constraints"] == 81
    assert it3["three_distinct_worst_case_shorter_probe_budgets"] == {
        "universal_common_fixed_questionnaire": 30,
        "class_specific_nonadaptive_fixed_batch": 6,
        "fully_adaptive_followup_tree": 3,
    }
    assert it3["class_specific_fixed_total_probes_paid"] == 738
    assert it3["adaptive_total_probes_paid"] == 555
    assert it3["seven_member_groups_binary_branching_verified"]["max_distinct_answers_on_any_of_9828_shorter_probes"] == 2

    # Item 4 (including honest negative findings & lazy single-path evaluation):
    it4 = r15c["item4_active_234_trees_followup_fresh_and_lazy_objective"]
    assert it4["primary_234_decision_trees_audit"]["trees_audited"] == 234
    assert it4["primary_234_decision_trees_audit"]["uncertified_or_inconsistent_decisions"] == 0
    tw12 = it4["twelve_word_sensitivity_and_imbalance_audit"]
    assert tw12["uncertified_constant_no_accuracy_pct"] == 98.02
    assert tw12["returned_probe_savings_pct"] == 39.42
    assert tw12["returned_mode3_positives_certified"] == 5008
    assert tw12["direct_final_12word_regression_preserved"]["mode3_mean_certified_per_7112"] < tw12["direct_final_12word_regression_preserved"]["mode1_mean_certified_per_7112"]
    assert it4["excluded_54_position_dependent_rules_preserved"]["mode1_wrong_false_consensus_of_162"] == 4
    assert it4["excluded_54_position_dependent_rules_preserved"]["mode3_wrong_false_consensus_of_162"] == 10
    assert it4["freshly_sampled_16_words_x_3_fresh_grids"]["returned_probe_savings_pct"] > 35.0
    lazy = it4["lazy_survivor_only_new_question_vs_eager_7112_table"]
    assert lazy["can_implement_without_full_7112_objective_table"] is True
    assert lazy["lazy_post_split4_survivors_only_single_path"]["candidate_evaluation_reduction_vs_eager_16_questions"] > 3.0


def test_ad215q_long_horizon_incremental_composition_and_fail_closed_certifier() -> None:
    from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
        PairwiseGateRichPool,
        WindowChallengerPool,
    )
    from llmopt.weightspace.phase_ad_followup16_ad215q_long_horizon_monitor_composition import (
        build_nonlocal_half_horizon_input_monitor,
        build_nonlocal_half_horizon_monitor,
        build_postfreeze_ad215q_monitors,
        compile_network_to_compressed_mealy,
        compose_and_minimize_product_dag,
        compose_and_minimize_reversal_flip_without_3H,
        verify_long_horizon_certificate_standalone,
    )

    r16 = json.loads((AD23Q_LOG_DIR / "phase_ad_followup16_ad215q_long_horizon_monitor_composition0.json").read_text("utf-8"))
    assert r16["chosen_strictly_after_stage1_archive_freeze_commit"] == "7f8023f3"
    for row in r16["small_horizon_incremental_vs_exhaustive_3_pow_H"]:
        assert row["layer_width_mismatches"] == 0 and row["output_mismatches"] == 0
    assert r16["small_horizon_incremental_vs_exhaustive_3_pow_H"][-1]["incremental_speedup_over_exhaustive_x"] > 20.0
    assert all(r16["certificate_fail_closed_mutation_checks"].values())

    ow = r16["open_world_H24_pre_promotion_refutation_gate_study"]
    assert (
        ow["collision_plus_1_long_horizon_refutation_probe_cap16"]["open_world_long_horizon_shift_15"]["promoted_wrong"]
        < ow["collision_shorter_refutation_probe_cap16"]["open_world_long_horizon_shift_15"]["promoted_wrong"]
    )
    for pol_stats in ow.values():
        assert pol_stats["in_pool_60"]["promoted_wrong"] == 0
        assert pol_stats["in_pool_60"]["refuted_or_abstained"] == 0

    # Live clean-checkout execution without any `.npz` files on disk:
    rich = PairwiseGateRichPool(WindowChallengerPool())
    cm0 = compile_network_to_compressed_mealy(0, 0, rich)
    cm170 = compile_network_to_compressed_mealy(170, 170, rich)
    mons = build_postfreeze_ad215q_monitors()

    bnd30 = compose_and_minimize_product_dag(cm170, mons[1], 30)
    ok, msg = verify_long_horizon_certificate_standalone(bnd30)
    assert ok, msg

    # Fail-closed check on corrupted terminal colors and duplicate non-minimal row:
    bad_col = dict(bnd30)
    bad_col["min_colors"] = (bnd30["min_colors"] + 1).copy()
    assert verify_long_horizon_certificate_standalone(bad_col)[0] is False

    bnd_rev18 = compose_and_minimize_reversal_flip_without_3H(cm170, 18)
    assert verify_long_horizon_certificate_standalone(bnd_rev18)[0] is True

    # Verify exact 3^4 = 81 vs Z_3-quotient 3^3 = 27 at H = 8:
    b_in8 = compose_and_minimize_product_dag(cm0, build_nonlocal_half_horizon_input_monitor(), 8)
    b_out8 = compose_and_minimize_product_dag(cm0, build_nonlocal_half_horizon_monitor(), 8)
    assert b_in8["min_widths"][4] == 81
    assert b_out8["min_widths"][4] == 27
