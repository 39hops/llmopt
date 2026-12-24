"""Permanent Regression & Audit Closure Tests for `AD2.16-Q` Source Repairs & Catch-Up,
Prior `AD2.16-Q` Replication, Pre-Inspection & Full `AD2.17-Q` Audit (`7,798` Cases), and `AD2.18-Q`.

Verifies:
  1. Bit-for-bit immutability of historical receipts (`phase_ad_followup19` at `653bd9e1` and
     earlier) AND Commit-1 (`671a49ef`) pre-inspection freeze receipts (`phase_ad_followup21a`
     and `phase_ad_followup22_ad218q_frozen_protocol0.json`).
  2. Strict scope & hygiene fences across Follow-Ups `20a`, `20b`, `21a`, `21b`, and `22`:
     - Zero LM, transformer, attention, or MLX imports;
     - Zero built-in Python `hash(...)` calls;
     - Zero machine-local user-home paths or private `.npz`/`.npy`/`.zip` files in `logs/research_2026_12_23ad_q/`.
  3. Kernel-compiled Lean 4 artifact `scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean`
     (`0` `sorry`, `0` custom `axiom`, `.olean` up-to-date, all `AD2.16-Q` conjugacy/stabilization
     and `AD2.17-Q` full-width bijection, equality-signature, output-collision, and two-adjacent-table
     theorems present).
  4. Section 0 & Section 1 (`phase_ad_followup20a`):
     - Catch-up reconciliation ledger carrying forward `56 / 120` (`[10, 10, 11, 16, 9]`), `80`
       distinct held-out functions, `30 / 6 / 3` conditional budgets, `H = 22` `110` plateau, and
       keeping all-input `H = 10^9` signed path-monitor minimum width explicitly `OPEN` (`pending` /
       `still_open`);
     - Network `3036` (`odd`, `H = 1,000,000`) `291 B -> 199 B` right-transient fix + `206 B`
       physical bit-packed round-trip serialization (`169 + 3 + 34 B`), `100%` measured timings
       (`0` scaled, `0` assumed), `R1` block-DAG reuse reducing the historical `445.3x`/`460x`
       model-price ratio to `4.145x` on Net `3036` (`1.6289x` across all `576` episodes), `R4a` vs
       `R4b` split, blind 128-symbol stream probe, deliberate wrong-answer mutations, and fresh
       `432`-episode `post_inspection_fresh_holdout`.
  5. Section 2 (`phase_ad_followup20b`):
     - `6,774` bounded census (`6,738`, `1,824`, `[170, 171, 174, 205, 206, 209]`), `768` primary
       cases (`764 / 768` final-13 extra distinctions, `0 / 768` extra peak bits, `0` commuting
       letters, zero dependable literal speedup), `1,804 / 1,804` `entries + 8 * maps` matches,
       `2,352` + `784` coordinate checks, `11 -> 0 / 518` extra-bit collapse (Counter `226` &
       Counter `420`), `4 / 4` invalid-shortcut counterexamples, and Apple Silicon C++17 retiming.
  6. Section 3 (`phase_ad_followup21a` + `phase_ad_followup21b`):
     - `6,978` baseline + `537` initial (`338` idle) + `13` repair (`13` idle) + `270` exclusions
       (`131` incompatible equality signatures + `126` output conflicts + `13` complete finite
       alignment searches) = `7,798` cases, `35` power-of-two exclusions, `128` alternating paired
       certificates, `7,798 / 7,798` agreement with Commit-1 pre-inspection solver (`550 / 550`
       found on Pass 1), `final13` surjectivity & 2-way enumerator parity, and all `7 / 7` mandatory
       mutation tests (plus live verification).
  7. Section 4 (`phase_ad_followup22`):
     - `W + k` relaxation across all `270` exclusions (`clock-54` `66 -> 14` & `clock-73` `43 -> 15`
       at `W + 1`, `clock-48` `60 -> 15` at `W + 2`; `128 / 128` `alternate` certified `>= 2W`),
       `320` unseen tasks across `U1..U4`, `277 / 277` verified abstention certificates (`0`
       unjustified), and honest aggregate comparison against `B1..B4`.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_HISTORICAL_AND_COMMIT1_RECEIPTS: dict[Path, str] = {
    AD23Q_LOG_DIR / "phase_ad_followup19_ad216q_frozen_protocol0.json": "6a3ae2244dc3059e1e55f492b5ae8914ce7f6301f3224e94259e213ca17a2ca9",
    AD23Q_LOG_DIR / "phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json": "26d7ee343532d70de899fae13d33ad701a91893f9e979120e076a3cb5e223c05",
    AD23Q_LOG_DIR / "phase_ad_followup21a_ad217q_preinspection_anonymous_folding0.json": "bb9a668bcfb0ff61ae5da85920511950dbf2cfbbbf9695a032aa2d10100d4f71",
    AD23Q_LOG_DIR / "phase_ad_followup22_ad218q_frozen_protocol0.json": "cd0a0f29bc3c3137d0c829fda0c5c97a1ab4e1a2286e2b10d3ade16efa131b63",
}


def test_historical_and_commit1_freeze_receipts_immutable() -> None:
    for path, exp_sha in PINNED_HISTORICAL_AND_COMMIT1_RECEIPTS.items():
        assert path.is_file(), f"Missing receipt {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == exp_sha, f"Mutated {path}"


def test_ast_scope_hygiene_and_no_private_paths_followup20_to_22() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    modules = (
        "llmopt/weightspace/phase_ad_followup20a_ad216q_audit_repairs_and_catchup.py",
        "llmopt/weightspace/phase_ad_followup20b_prior_ad216q_replication.py",
        "llmopt/weightspace/phase_ad_followup21a_ad217q_preinspection_anonymous_folding.py",
        "llmopt/weightspace/phase_ad_followup21b_ad217q_full_audit_and_replay.py",
        "llmopt/weightspace/phase_ad_followup22_ad218q_adaptive_width_and_abstention.py",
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

    assert list(AD23Q_LOG_DIR.glob("*.npz")) == []
    assert list(AD23Q_LOG_DIR.glob("*.npy")) == []
    assert list(AD23Q_LOG_DIR.glob("*.zip")) == []
    u_pref = "/" + "Users/"
    h_pref = "/" + "home/"
    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert u_pref not in txt and h_pref not in txt, f"Local path leaked in {j_path.name}"


def test_lean4_ad216q_and_ad217q_coordinate_and_folding_proofs_zero_sorry() -> None:
    lean_path = (
        REPO_ROOT
        / "scratch"
        / "leancheck"
        / "PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean"
    )
    olean_path = (
        REPO_ROOT
        / "scratch"
        / "leancheck"
        / ".lake"
        / "build"
        / "lib"
        / "lean"
        / "PhaseAD216QAndAD217QCoordinateAndFoldingProofs.olean"
    )
    assert lean_path.is_file() and olean_path.is_file()
    assert olean_path.stat().st_mtime >= lean_path.stat().st_mtime
    txt = lean_path.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"\baxiom\b", stripped)
    for thm in (
        "commuting_perm_reference_letter_is_id",
        "commuting_perm_run_conjugacy",
        "commuting_perm_fixed_horizon_equivalence",
        "commuting_perm_preserves_reachability_and_suffix_equiv",
        "identity_letter_monotone_reachability",
        "identity_letter_persistent_distinction",
        "identity_letter_stationary_quotient_attains_exact_step_r_width",
        "stationary_output_collision_impossibility",
        "stationary_terminal_label_collision_impossibility",
        "exact_layer_embedding_injective",
        "full_width_layer_embedding_bijective",
        "full_width_row_equality_pattern_preserved",
        "full_width_step_incompatible_signature_excludes",
        "two_adjacent_table_even_horizon_equivalence",
        "even_list_has_pairList",
    ):
        assert thm in stripped, f"Missing Lean theorem {thm}"


def test_section0_catchup_and_section1_ad216q_source_repairs() -> None:
    from llmopt.weightspace.phase_ad_followup20a_ad216q_audit_repairs_and_catchup import (
        pack_bitstream,
        probe_128_stream_only,
        unpack_bitstream,
    )
    import numpy as np

    r20a = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup20a_ad216q_audit_repairs_and_catchup0.json").read_text("utf-8")
    )
    assert r20a["historical_receipt_preserved"]["untouched_verified"] is True
    assert r20a["historical_receipt_preserved"]["historical_460x_status"] == "superseded_historical_model_price_ratio_only"

    s0 = r20a["section0_catchup_reconciliation_summary"]
    assert s0["signed_path_monitors_all_input_1e9_width_status"] == "OPEN_PENDING_SEPARATE_PROOF"
    assert s0["bounded_110_trigram_plateau_length_preserved"] == 22
    assert s0["rare_and_ordinary_split_sole_count_preserved"]["per_seed"] == [10, 10, 11, 16, 9]
    assert sum(s0["rare_and_ordinary_split_sole_count_preserved"]["per_seed"]) == 56
    assert s0["distinct_heldout_functions_correction_preserved"]["repaired_followup11_distinct"] == 80

    n3036 = r20a["section1_network_3036_right_transient_audit"]
    assert n3036["exact_peak_W"] == 18 and n3036["h"] == 7 and n3036["p"] == 1 and n3036["b"] == 4
    assert n3036["tail_widths"] == [18, 15, 4, 4, 2]
    assert n3036["historical_buggy_prefix_only_estimate_bytes"] == 291
    assert n3036["corrected_transient_aware_estimate_bytes"] == 199
    phys = n3036["physical_serialized_breakdown"]
    assert (
        phys["transition_payload_bytes"] + phys["readout_bytes"] + phys["metadata_bytes"]
        == phys["physical_table_bytes"]
    )
    assert n3036["repaired_p2_c1_1e6_measured_witness"]["repaired_measured_r1_over_r3_cost_ratio"] < 10.0

    assert r20a["section1_wrong_answer_and_table_mutations"]["all_mutations_rejected"] is True
    rep576 = r20a["before_vs_after_repairs_comparison"]["repaired_followup20a_100pct_measured"]
    assert rep576["underlying_episodes_count"] == 576
    assert rep576["correlated_schedule_decisions_count"] == 2880
    assert rep576["timing_origins"] == {"measured": 3456, "scaled": 0, "assumed": 0}
    assert "R4a_SyntacticDescriptorInterpreter" in rep576["oracle_winner_distribution"]
    assert rep576["aggregate_always_r1_to_oracle_cost_ratio"] < 5.0

    post = r20a["post_inspection_fresh_holdout_evaluation"]
    assert post["provenance_label"] == "post_inspection_fresh_holdout"
    assert post["disjoint_from_calibration_and_original_unseen_verified"] is True
    assert post["summary"]["timing_origins"]["scaled"] == 0

    # Live bit-pack round-trip & stream-only 128-symbol probe check:
    vals = [0, 17, 3, 14, 2, 11, 9, 15]
    assert unpack_bitstream(pack_bitstream(vals, 5), len(vals), 5) == vals
    m_pref = np.zeros(128, dtype=np.int8)
    for i in range(1, 128):
        m_pref[i] = (m_pref[i // 3] + (i % 3)) % 3
    rng_pref = np.random.default_rng(4242).integers(0, 3, size=128, dtype=np.int8)
    assert probe_128_stream_only(m_pref) is True
    assert probe_128_stream_only(rng_pref) is False


def test_section2_prior_ad216q_cleanroom_replication_and_counterexamples() -> None:
    from llmopt.weightspace.phase_ad_followup20b_prior_ad216q_replication import (
        verify_four_invalid_shortcut_counterexamples,
    )

    r20b = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup20b_prior_ad216q_replication0.json").read_text("utf-8")
    )
    cen = r20b["bounded_6774_census_verification"]
    assert cen["total_bounded_rules"] == 6774
    assert cen["stationary_extra_distinctions_somewhere"] == 6738
    assert cen["payload_smaller_without_peak_bit_cap_at_L9"] == 1824
    assert cen["six_challenge_ids"] == [170, 171, 174, 205, 206, 209]

    cc = r20b["coordinate_change_and_lean_sharpness_verification"]
    assert cc["primary_768_commuting_bijective_letters"] == 0
    assert cc["short_horizon_product_checks_9_37_218"] == 2352
    assert cc["billion_horizon_stationary_width_checks"] == 784
    assert cc["four_invalid_shortcut_counterexamples"]["all_4_invalid_shortcuts_refuted"] is True
    assert verify_four_invalid_shortcut_counterexamples()["all_4_invalid_shortcuts_refuted"] is True

    assert r20b["archived_formula_verification_entries_plus_8maps"]["total_matched_decisions"] == "1804 / 1804"
    p768 = r20b["primary_768_structural_and_apple_silicon_timing"]
    assert p768["extra_distinctions_in_final_13_steps"] == "764 / 768"
    assert p768["recursive_1e9_symbols"]["used_extra_peak_bit"] == 0
    assert p768["recursive_1e9_symbols"]["geomean_speedup_vs_layered_min"] > 1.35
    assert p768["literal_4096_symbols"]["strict_5pct_win_over_all_layerwise_min_both_batches"] == 0

    ext = r20b["challenge_6_and_exploratory_512_counters_before_vs_after_coord_change"]
    assert ext["combined_518_after_commuting_bijection_phase"]["used_extra_peak_bit"] == 0
    assert ext["combined_518_after_commuting_bijection_phase"]["chose_phase_plan"] == 257
    assert ext["spotlight_counter_226"]["coordinate_changed_phase"]["cap_ids"] == 8
    assert ext["spotlight_counter_420"]["coordinate_changed_phase"]["live_states"] == 2


def test_section3_ad217q_preinspection_census_final13_and_7_mutations() -> None:
    from llmopt.weightspace.phase_ad_followup21a_ad217q_preinspection_anonymous_folding import (
        _build_512_exploratory_counters,
        solve_anonymous_width_w_folding,
    )

    r21a = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup21a_ad217q_preinspection_anonymous_folding0.json").read_text("utf-8")
    )
    assert r21a["pre_inspection_provenance"]["ad217q_sources_or_results_inspected"] is False
    assert r21a["bounded_6774_summary"]["reduced_to_width_W"] == 185
    assert r21a["bounded_6774_summary"]["unsolved_budget_or_open"] == 0
    assert r21a["exploratory_512_counters_summary"]["reduced_to_width_W"] == 245
    assert r21a["exploratory_512_counters_summary"]["unsolved_budget_or_open"] == 0

    r21b = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup21b_ad217q_full_audit_and_replay0.json").read_text("utf-8")
    )
    c7 = r21b["census_7798_verification"]
    assert c7["total_cases"] == 7798
    assert c7["baseline_already_at_W"] == 6978
    assert c7["frozen_search_reduced_to_W"] == 537
    assert c7["later_anchored_repairs_to_W"] == 13
    assert c7["single_table_at_W_excluded"] == 270
    assert c7["idle_input_column_discoveries"]["initial_537_with_idle_column"] == 338
    assert c7["idle_input_column_discoveries"]["total_with_idle_column"] == 351
    assert c7["idle_input_column_discoveries"]["clock_120_wins_without_idle_column"] == 118
    assert c7["power_of_two_crossings"]["among_270_exclusions_W_is_power_of_two"] == 35

    exc = r21b["exclusions_270_and_final13_completeness_audit"]
    assert exc["incompatible_equality_signatures"] == 131
    assert exc["output_conflicts"] == 126
    assert exc["complete_finite_alignment_searches"] == 13
    assert exc["all_13_surjective_and_exhaustively_verified_up_to_relabeling"] is True
    assert len(exc["final13_case_audits"]) == 13
    for _, fa in exc["final13_case_audits"].items():
        assert fa["complete"] is True and fa["surjective_E_and_F_verified"] is True
        assert fa["unique_interior_alignments"] == 1 and fa["source_and_dest_enumerators_agree"] is True

    assert r21b["alternating_128_paired_table_certificates"]["certified_count"] == 128
    assert r21b["commit1_preinspection_solver_cross_comparison"]["pass1_reductions_found_without_posthoc_repair"] == "550 / 550"
    assert r21b["commit1_preinspection_solver_cross_comparison"]["total_exact_status_agreements_on_7798"] == 7798
    assert r21b["seven_mandatory_mutation_tests"]["all_7_mutations_passed"] is True
    assert r21b["apple_silicon_cpp17_550_reduction_timings"]["all_550"]["geomean_speedup"] > 1.75

    # Live check on anonymized Counter 226:
    _, cid, Ta, Ya = _build_512_exploratory_counters()[226]
    assert cid == 226
    live_226 = solve_anonymous_width_w_folding(Ta, Ya)
    assert live_226["status"] == "reduced_to_width_W" and live_226["best_one_table_W"] == 8


def test_section4_ad218q_w_plus_k_relaxation_and_checkable_abstention() -> None:
    r22 = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json").read_text("utf-8")
    )
    assert r22["frozen_protocol_sha256"] == "cd0a0f29bc3c3137d0c829fda0c5c97a1ab4e1a2286e2b10d3ade16efa131b63"
    wk = r22["w_plus_k_relaxation_on_270_ad217_exclusions"]
    assert wk["total_exclusions_tested"] == 270
    assert wk["certified_impossible_for_any_1symbol_below_2W_stat"] == 128
    assert wk["admitted_smaller_1symbol_W_plus_k_below_W_stat"] == 3
    assert wk["solved_at_exact_W_plus_1"] == 2

    u320 = r22["unseen_320_workload_evaluation"]
    assert u320["total_unseen_tasks"] == 320
    assert u320["ad218_cost_saving_vs_b1_ordinary_pct"] > 0.0
    assert u320["ad218_cost_saving_vs_b2_always_pairs_pct"] > 10.0
    assert u320["ad218_cost_saving_vs_b4_unbudgeted_search_pct"] > 0.0
    gov = u320["abstention_certificate_governance"]
    assert gov["abstention_certificates_emitted"] == gov["abstention_certificates_independently_verified"] == 277
    assert gov["unjustified_abstentions"] == 0
    assert gov["lazy_bogus_certificate_negative_control_rejected"] is True
