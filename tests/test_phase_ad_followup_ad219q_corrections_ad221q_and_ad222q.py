"""Permanent regression tests (`python -O` safe) for Phase AD Follow-Ups 25, 26, and 27:
  - Historical `24a`/`24b` and Commit-1 (`add5b7e9`) `25a`/`26a` blind freeze receipt immutability,
  - Zero removable `assert`s, zero built-in `hash()`, and zero `<user-home>/` paths across new modules/JSONs/handoff,
  - Programmatic receipt-to-handoff field-by-field parity (`phase_ad_followup27`),
  - Lean 4 `Recovery.lean`, `Warning.lean`, and `IsolatedPulseNecessity.lean` compiled `.olean` artifacts
    with `0` `sorry` and byte-identical `Recovery.lean` / `Warning.lean` preservation,
  - `AD2.19-Q` separated measurement vs projection, timed host integration (incl. delayed `WL6` arm),
    `WL_BLIND_SPAN_36` 12/12/12 ranker evaluation, and 5-component + zero-delay + collision-witness recovery,
  - `AD2.21-Q` four separated results + 6 pair-of-worlds boundary/mutation tests, and
  - `AD2.22-Q` anonymous counterexample question discovery (`0x69` emergence, `F2` adaptive win, `F3` failure case,
    `F4` abstention, `F5` self-contained, shortcut scanner, and `12/12` fresh permuted confirmations).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.weightspace.phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study import (
    run_independent_pair_of_worlds_verifier_and_six_mutations,
)
from llmopt.weightspace.phase_ad_followup27_receipt_bound_handoff_generator import (
    HANDOFF_OUT,
    extract_canonical_handoff_fields,
    verify_handoff_against_receipts,
)


REPO_ROOT = Path(__file__).resolve().parents[1]

PINNED_HISTORICAL_AND_COMMIT1_SHAS = {
    "logs/research_2026_12_23ad_q/phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json": (
        "45dd46ea0966935511e2de8747d6692e0f14f3767eaa23ebf4394045c8121ac9"
    ),
    "logs/research_2026_12_24ad_19q/phase_ad_followup24a_ad219q_frozen_protocol0.json": (
        "43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2"
    ),
    "logs/research_2026_12_24ad_19q/phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json": (
        "01d60a42d97bfe2691edc70722d7b303437e31055299edb1793f048bc95ae3a8"
    ),
    "logs/research_2026_12_24ad_21q/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json": (
        "f7f9c7b65104a807ad664066df69e2160d83ba1a00f5f3bbd2a286fc16df04ad"
    ),
    "logs/research_2026_12_24ad_21q/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json": (
        "d2bd391d32460ffe6cb54504b7dde5603d2cea42dd68582bc5cebc3bd1f2f521"
    ),
    "scratch/leancheck/Recovery.lean": (
        "d3b146fc6174cee3b135df22d19c8cc57c0f030a60351cb2b2584671dfb21a85"
    ),
    "scratch/leancheck/Warning.lean": (
        "06005f5fea57c7b1702bbfdd9ca69d19837274c5d970bca194081049b81233ac"
    ),
}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_historical_and_commit1_blind_freeze_receipts_immutable() -> None:
    for rel_path, expected_sha in PINNED_HISTORICAL_AND_COMMIT1_SHAS.items():
        p = REPO_ROOT / rel_path
        _check(p.is_file(), f"Missing pinned file {rel_path}")
        got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        _check(got_sha == expected_sha, f"Pinned file {rel_path} mutated: {got_sha} != {expected_sha}")


def test_ast_zero_asserts_zero_builtin_hash_and_privacy_hygiene() -> None:
    py_modules = [
        "llmopt/weightspace/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze.py",
        "llmopt/weightspace/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery.py",
        "llmopt/weightspace/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze.py",
        "llmopt/weightspace/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study.py",
        "llmopt/weightspace/phase_ad_followup27_receipt_bound_handoff_generator.py",
    ]
    user_pref = "/" + "Users/"
    for rel_p in py_modules:
        src = (REPO_ROOT / rel_p).read_text(encoding="utf-8")
        _check(user_pref not in src, f"Private user path leaked in {rel_p}")
        tree = ast.parse(src, filename=rel_p)
        for node in ast.walk(tree):
            _check(not isinstance(node, ast.Assert), f"Removable Python assert found in {rel_p}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                _check(node.func.id != "hash", f"Non-deterministic built-in hash() found in {rel_p}")

    json_and_doc_files = [
        "logs/research_2026_12_24ad_21q/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json",
        "logs/research_2026_12_24ad_21q/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json",
        "logs/research_2026_12_24ad_21q/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json",
        "logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json",
        "docs/handoffs/2026-12-24-2-phase-ad219q-corrections-ad221q-and-ad222q.md",
    ]
    for rel_f in json_and_doc_files:
        txt = (REPO_ROOT / rel_f).read_text(encoding="utf-8")
        _check(user_pref not in txt, f"Private user path leaked in {rel_f}")


def test_receipt_bound_handoff_field_by_field_parity() -> None:
    ver = verify_handoff_against_receipts(HANDOFF_OUT)
    _check(ver["verified"] is True, "Handoff failed programmatic receipt verification")

    fields = extract_canonical_handoff_fields()
    corr = fields["superseding_24b_corrections"]
    _check(corr["wl6_task_count"] == 16, f"Expected WL6 16 tasks, got {corr['wl6_task_count']}")
    _check(corr["wl6_distinct_behaviors"] == 9, f"Expected WL6 9 behaviors, got {corr['wl6_distinct_behaviors']}")
    _check(corr["wl6_bits_before_after"] == [48, 11], "WL6 bits mismatch")
    _check(corr["wl6_setup_disc_verify_ms"] == 8283.179, "WL6 setup ms mismatch")
    _check(corr["wl1_ext_bits_before_after"] == [90, 40], "WL1 bits mismatch")
    _check(corr["wl1_ext_local_Q100k_s"] == 1122.229, "WL1 Q=100k local s mismatch")
    _check(corr["wl2_bits_before_after"] == [71, 39], "WL2 bits mismatch")
    _check(corr["wl2_local_Q100k_s"] == 1195.678, "WL2 Q=100k local s mismatch")
    _check(corr["exposed_price_sweep_1_6_40_less_mem"] == [148, 146, 0], "Exposed price sweep tasks mismatch")
    _check(corr["exposed_price_sweep_1_6_40_bits_after"] == [461, 482, 702], "Exposed price sweep bits mismatch")
    _check(corr["cpp42_supplied_p95_ns"] == 0.3707, "42-case supplied p95 mismatch")
    _check(corr["cpp42_buffered_p95_ns"] == 3.0429, "42-case buffered p95 mismatch")
    _check(corr["wl6_24b_implied_breakeven_streams"] == 10246, "WL6 break-even mismatch")
    _check(corr["sealed_24b_implied_breakeven_streams"] == 6860, "WL_SEALED break-even mismatch")

    md_text = HANDOFF_OUT.read_text(encoding="utf-8")
    for must_contain in (
        "`16` tasks (`9` unique minimized behaviors)",
        "`48 -> 11` internal bits",
        "`8283.179 ms`",
        "`90 -> 40` bits",
        "`1122.229 s`",
        "`71 -> 39` bits",
        "`1195.678 s`",
        "`0.3707 / 3.0429 ns/step`",
        "`WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY`",
        "`STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE`",
    ):
        _check(must_contain in md_text, f"Generated handoff missing exact receipt token: {must_contain}")


def test_lean4_recovery_warning_and_isolated_pulse_necessity_compiled_zero_sorry() -> None:
    for mod in ("Recovery", "Warning", "IsolatedPulseNecessity"):
        src_p = REPO_ROOT / "scratch" / "leancheck" / f"{mod}.lean"
        olean_p = REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean" / f"{mod}.olean"
        _check(src_p.is_file(), f"Missing {mod}.lean")
        _check(olean_p.is_file(), f"Missing compiled {mod}.olean")
        src = src_p.read_text(encoding="utf-8")
        _check("sorry" not in src, f"Forbidden sorry found in {mod}.lean")
        _check("\naxiom " not in src, f"Custom axiom found in {mod}.lean")

    nec_src = (REPO_ROOT / "scratch" / "leancheck" / "IsolatedPulseNecessity.lean").read_text(encoding="utf-8")
    for thm in (
        "theorem pulseControllerFailsAtDeadline",
        "theorem sensCharacterization",
        "theorem threeQuestionsDeadlineVeto",
        "theorem notAllowed_has_infinite_valid_twin",
        "theorem deadlineGuarantee_iff_isAllowedThree",
        "theorem noQuestionGuaranteesStrictEarlyWarning",
    ):
        _check(thm in nec_src, f"Missing theorem {thm} in IsolatedPulseNecessity.lean")


def test_followup25b_separated_host_blind_span_and_recovery_receipt() -> None:
    r25b = json.loads(
        (
            REPO_ROOT
            / "logs"
            / "research_2026_12_24ad_21q"
            / "phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json"
        ).read_text(encoding="utf-8")
    )
    _check(r25b["post_freeze_retuning_performed"] is False, "25b retuning flag must be False")

    wl6 = r25b["separated_measurement_vs_projection_panels"]["WL6_SyntheticParserFrontierModels"]
    _check(wl6["live_cpp17_memory_bytes"]["sizeof_ metadata"]["sizeof_array_int_4_bytes"] == 16, "Expected 16B int4")
    _check(wl6["live_cpp17_memory_bytes"]["sizeof_ metadata"]["sizeof_array_int_5_bytes"] == 20, "Expected 20B int5")
    _check(
        "direct_teacher_traversal_mean_med_ns" in wl6["directly_measured_single_stream_ns_per_step_N21"],
        "Expected explicit direct_teacher_traversal label",
    )

    lex = r25b["captured_host_events_and_timed_cpp17_integration"]["captured_python_source_lexer_integration"]
    _check(lex["delayed_metadata_committed_output_errors"] == 0, "Delayed WL6 fallback committed errors != 0")
    _check(lex["delayed_metadata_first_detected_fallback_tick"] >= 32768, "Invalid fallback tick")

    span = r25b["blind_spanning_36_ranker_evaluation"]
    _check(
        span["realized_optimal_reduction_strata"]
        == {"irreducible_no_bit_reduction": 12, "memoryless_0_bits": 12, "strict_partial_quotient": 12},
        "WL_BLIND_SPAN_36 did not realize 12/12/12 strata",
    )

    rec = r25b["expanded_recovery_scope_and_zero_delay_arms"]
    _check(rec["digest_accurate_name"] == "rolling_poly_xor_digest8", "Digest name inaccurate")
    _check(rec["universal_guarantee_claimed"] is False, "Must not claim universal 8-bit guarantee")
    wit = rec["adversarial_two_fault_8bit_digest_collision_witness"]
    _check(
        wit["expected_digest8"] == wit["colliding_corrupted_digest8"]
        and wit["undetected_wrong_output_positions"] > 0,
        "Invalid 8-bit rolling digest collision witness",
    )
    zd = rec["zero_delay_0tick_latency_arms_across_900_schedules"]
    _check(
        zd["zero_delay_1bit_bus_parity_with_immediate_fallback"]["single_bit_flip_wrong_output_positions"] == 0
        and zd["zero_delay_inline_teacher_shadow"]["wrong_output_positions"] == 0,
        "Zero-delay recovery invariant failed",
    )


def test_followup26_ad221q_pair_verifier_and_ad222q_counterexample_discovery() -> None:
    r26a = json.loads(
        (
            REPO_ROOT
            / "logs"
            / "research_2026_12_24ad_21q"
            / "phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json"
        ).read_text(encoding="utf-8")
    )
    _check(
        r26a["blind_provenance"]["results_or_replay_or_lean_files_opened_before_commit1"] is False
        and r26a["blind_word_table_learner_fit"]["selected_k"] == 5
        and r26a["controller_and_nominal_product_proof"]["exact_causal_belief_dfa_states"] == 18,
        "Blind 26a provenance or blind k=5 / 18-state recovery broken",
    )

    r26b = json.loads(
        (
            REPO_ROOT
            / "logs"
            / "research_2026_12_24ad_21q"
            / "phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json"
        ).read_text(encoding="utf-8")
    )
    rep = r26b["ad221q_four_separated_post_reveal_results"]
    _check(rep["result_2_offline_selected_even_tick_question"]["selected_mask"] == 240, "Expected mask 240")
    _check(
        rep["result_3_post_test_isolated_pulse_3question_diagnostic"]["deadline_veto_guarantee_masks_of_128"]
        == [60, 86, 154],
        "Expected exact 3 isolated-pulse masks [60, 86, 154]",
    )

    # Re-run live pair-of-worlds 6-test verifier under pytest (including `python -O`):
    live_pv = run_independent_pair_of_worlds_verifier_and_six_mutations()
    _check(all(v["status"] == "PASS" for v in live_pv.values()) and len(live_pv) == 6, "Pair verifier live check failed")

    ad222 = r26b["ad222q_anonymous_counterexample_question_discovery"]
    _check(ad222["all_default_families_free_of_output_shortcuts"] is True, "Output shortcut leaked into default features")
    _check(ad222["injected_shortcut_trap_exposed"]["has_direct_output_shortcut"] is True, "Shortcut trap missed")
    fams = ad222["families_evaluation"]
    _check(
        fams["F1_AnonymousIsolatedPulse_StaticParityEmergence"]["policies"]["static_minimax_1bit"]["selected_mask_hex"]
        == "0x69",
        "Expected anonymous CEGIS emergence of 0x69 3-bit parity on F1",
    )
    _check(
        fams["F2_OddCycleFibers_AdaptiveBeatsStatic"]["lowest_6component_cost_winner"]
        == "adaptive_belief_conditioned_1bit",
        "Expected adaptive belief policy to win odd-cycle F2",
    )
    _check(
        fams["F4_OrthogonalHiddenBit_NoQuestionCanHelp"]["lowest_6component_cost_winner"]
        == "abstaining_certified_zero_error_policy",
        "Expected certified abstention to win unobservable F4",
    )
    _check(
        fams["F5_SelfContainedPublicSufficient_ZeroExternalSignal"]["lowest_6component_cost_winner"]
        == "self_contained_zero_signal",
        "Expected self-contained zero-signal policy to win F5",
    )
    _check(ad222["fresh_postfreeze_permuted_latent_confirmations"] == "12 / 12", "Fresh AD2.22-Q confirmations failed")
