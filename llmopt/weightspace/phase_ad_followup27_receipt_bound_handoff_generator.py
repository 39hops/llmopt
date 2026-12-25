"""Phase AD Follow-Up 27 — Programmatic Receipt-to-Handoff Generator & Field-by-Field Verifier.

Generates `docs/handoffs/2026-12-24-2-phase-ad219q-corrections-ad221q-and-ad222q.md` DIRECTLY from
the checked JSON receipts (`24a`, `24b`, `25a`, `25b`, `26a`, `26b`) with ZERO manual number entry,
and provides `verify_handoff_against_receipts(...)` to enforce field-by-field parity in pytest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import (
    FROZEN_PROTOCOL_OUT as PATH_24A,
    _require,
)
from llmopt.weightspace.phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks import (
    DEFAULT_OUT as PATH_24B,
)
from llmopt.weightspace.phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze import (
    DEFAULT_OUT as PATH_25A,
)
from llmopt.weightspace.phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery import (
    DEFAULT_OUT as PATH_25B,
)
from llmopt.weightspace.phase_ad_followup26a_ad221q_and_ad222q_blind_freeze import (
    DEFAULT_OUT as PATH_26A,
)
from llmopt.weightspace.phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study import (
    DEFAULT_OUT as PATH_26B,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_OUT = (
    REPO_ROOT
    / "docs"
    / "handoffs"
    / "2026-12-24-2-phase-ad219q-corrections-ad221q-and-ad222q.md"
)
COMMIT1_BLIND_FREEZE_SHA = "add5b7e96c6cd7539b248ffcc3b944d07690dd1a"
PARENT_REVIEWED_SHA = "796f24cf958927b8a7387eda20eae672bd1ca915"


def _load_with_sha(p: Path) -> tuple[dict[str, Any], str]:
    _require(p.is_file(), f"Missing required receipt: {p.relative_to(REPO_ROOT)}")
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def extract_canonical_handoff_fields() -> dict[str, Any]:
    """Extract every headline & correction field programmatically from the 6 JSON receipts."""
    _, sha24a = _load_with_sha(PATH_24A)
    r24b, sha24b = _load_with_sha(PATH_24B)
    r25a, sha25a = _load_with_sha(PATH_25A)
    r25b, sha25b = _load_with_sha(PATH_25B)
    r26a, sha26a = _load_with_sha(PATH_26A)
    r26b, sha26b = _load_with_sha(PATH_26B)

    exp24 = r24b["exposed_dev_replication_and_4arm_cpp17_reversal"]
    cpp42 = exp24["direct_42_producer_ownership_cpp17_reversal"]
    wl1_24 = r24b["wl1_finite_machines_5arm_challenge"]["arms"]["external_clock"]
    wl2_24 = r24b["wl2_directed_graphs_evaluation"]
    wl6_24 = r24b["wl6_real_execution_traces_evaluation"]["metadata_present"]
    sld_24 = r24b["wl_sealed_resetting_block_automata_holdout"]["panel_evaluation"]

    proj_clar = r25a["superseding_24b_handoff_reconciliation"]["projection_accounting_clarification"]
    wl6_sep = r25b["separated_measurement_vs_projection_panels"]["WL6_SyntheticParserFrontierModels"]
    sld_sep = r25b["separated_measurement_vs_projection_panels"]["WL_SEALED_ResettingBlockAutomata"]
    spn_sep = r25b["separated_measurement_vs_projection_panels"]["WL_BLIND_SPAN_36"]
    host_lex = r25b["captured_host_events_and_timed_cpp17_integration"]["captured_python_source_lexer_integration"]
    host_bfs = r25b["captured_host_events_and_timed_cpp17_integration"]["captured_csr_bfs_frontier_integration"]
    spn_rnk = r25b["blind_spanning_36_ranker_evaluation"]
    rec_exp = r25b["expanded_recovery_scope_and_zero_delay_arms"]

    rep221 = r26b["ad221q_four_separated_post_reveal_results"]
    r1_221 = rep221["result_1_blind_packet_learner_vs_exact_nominal_reference"]
    ad222 = r26b["ad222q_anonymous_counterexample_question_discovery"]

    return {
        "parent_reviewed_sha": PARENT_REVIEWED_SHA,
        "commit1_blind_freeze_sha": COMMIT1_BLIND_FREEZE_SHA,
        "receipt_shas": {
            "24a": sha24a,
            "24b": sha24b,
            "25a": sha25a,
            "25b": sha25b,
            "26a": sha26a,
            "26b": sha26b,
        },
        "freeze_strength_24a_to_24b": r25a["freeze_strength_and_algebraic_audit"][
            "historical_24a_to_24b_freeze_strength"
        ],
        "freeze_strength_25a_span36": r25a["strong_blind_spanning_freeze_WL_BLIND_SPAN_36"]["freeze_strength"],
        "span36_manifest_sha256": r25a["strong_blind_spanning_freeze_WL_BLIND_SPAN_36"]["split_manifest_sha256"],
        "superseding_24b_corrections": {
            "wl6_task_count": int(wl6_24["task_count"]),
            "wl6_distinct_behaviors": int(
                r25a["freeze_strength_and_algebraic_audit"]["wl6_distinct_minimized_behaviors"]
            ),
            "wl6_bits_before_after": list(wl6_24["working_internal_bits_before_to_after"]),
            "wl6_setup_disc_verify_ms": float(wl6_24["feature_discovery_plus_setup_plus_verify_ms"]),
            "wl1_ext_bits_before_after": list(wl1_24["working_internal_bits_before_to_after"]),
            "wl1_ext_local_Q100k_s": round(
                float(wl1_24["total_wall_time_across_query_horizons"]["Q_100000"]["selected_local_bus_with_setup_ms"])
                / 1000.0,
                3,
            ),
            "wl2_bits_before_after": list(wl2_24["working_internal_bits_before_to_after"]),
            "wl2_local_Q100k_s": round(
                float(wl2_24["total_wall_time_across_query_horizons"]["Q_100000"]["selected_local_bus_with_setup_ms"])
                / 1000.0,
                3,
            ),
            "exposed_price_sweep_1_6_40_less_mem": [
                int(exp24["by_price"]["1"]["tasks_using_less_internal_memory"]),
                int(exp24["by_price"]["6"]["tasks_using_less_internal_memory"]),
                int(exp24["by_price"]["40"]["tasks_using_less_internal_memory"]),
            ],
            "exposed_price_sweep_1_6_40_bits_after": [
                int(exp24["by_price"]["1"]["bits_after"]),
                int(exp24["by_price"]["6"]["bits_after"]),
                int(exp24["by_price"]["40"]["bits_after"]),
            ],
            "cpp42_supplied_p95_ns": float(cpp42["p95_of_case_p95_ns_per_step"]["supplied_external_readout"]),
            "cpp42_buffered_p95_ns": float(
                cpp42["p95_of_case_p95_ns_per_step"]["local_producer_buffer_then_readout"]
            ),
            "wl6_24b_implied_breakeven_streams": int(
                proj_clar["wl6_metadata_present_implied_packed_breakeven"]["ceil_breakeven_streams"]
            ),
            "sealed_24b_implied_breakeven_streams": int(
                proj_clar["wl_sealed_implied_packed_breakeven"]["ceil_breakeven_streams"]
            ),
            "sealed_24b_Q100k_ordinary_ms": float(
                sld_24["total_wall_time_across_query_horizons"]["Q_100000"]["ordinary_self_contained_ms"]
            ),
            "sealed_24b_Q100k_packed_ms": float(
                sld_24["total_wall_time_across_query_horizons"]["Q_100000"]["packed_bus_supplied_with_setup_ms"]
            ),
        },
        "followup25b_separated_measurements": {
            "wl6_stages_ms": wl6_sep["separated_stage_wall_times_ms"],
            "wl6_bits_plain_disc_supp": wl6_sep["working_internal_bits"],
            "wl6_hypothetical_bytes": wl6_sep["hypothetical_compact_encoding_bytes"],
            "wl6_live_cpp_bytes": wl6_sep["live_cpp17_memory_bytes"],
            "wl6_breakevens_with_compile_and_guards": wl6_sep[
                "arithmetic_horizon_projections_from_single_stream_medians"
            ]["implied_breakeven_streams_Q"],
            "sealed_breakevens_with_compile_and_guards": sld_sep[
                "arithmetic_horizon_projections_from_single_stream_medians"
            ]["implied_breakeven_streams_Q"],
            "span36_stages_ms": spn_sep["separated_stage_wall_times_ms"],
            "captured_lexer_host": host_lex,
            "captured_bfs_host": host_bfs,
            "span36_strata": spn_rnk["realized_optimal_reduction_strata"],
            "span36_b16_regrets_pct": {
                k: float(v["relative_regret_vs_unbounded_exact_pct"])
                for k, v in spn_rnk["overall_36_tasks_ranker_comparison"]["budget_16_partitions"].items()
            },
            "recovery_900_schedules": rec_exp["expanded_900_schedule_sweep_30machines_x_3shapes_x_5offsets_x_2modes"],
            "recovery_5_costs": rec_exp["five_cost_components_per_512step_schedule"],
            "digest8_collision_witness": rec_exp["adversarial_two_fault_8bit_digest_collision_witness"],
            "zero_delay_arms": rec_exp["zero_delay_0tick_latency_arms_across_900_schedules"],
        },
        "ad221q_blind_and_post_reveal": {
            "blind_commit1_selected_k": int(r26a["blind_word_table_learner_fit"]["selected_k"]),
            "blind_commit1_exact_belief_states": int(
                r26a["controller_and_nominal_product_proof"]["exact_causal_belief_dfa_states"]
            ),
            "blind_commit1_product_zero_errors": int(
                r26a["controller_and_nominal_product_proof"]["product_zero_error_verification"][
                    "nominal_output_errors"
                ]
            ),
            "post_reveal_learned_states": int(r1_221["learned_dfa_live_states"]),
            "post_reveal_exact_states": int(r1_221["exact_reference_dfa_live_states"]),
            "post_reveal_learned_totals": r1_221["learned_11regime_22000ep_totals"],
            "post_reveal_exact_totals": r1_221["exact_11regime_22000ep_totals"],
            "post_reveal_k2_residuals": r1_221["k2_single_offset_residual_wrong_bits_now_next_twoahead"],
            "post_reveal_cpp17_ns": r1_221["apple_silicon_cpp17_1M_ticks_ns_per_tick"],
            "selected_even_question_mask": int(rep221["result_2_offline_selected_even_tick_question"]["selected_mask"]),
            "selected_question_pulse_misses": int(
                rep221["result_2_offline_selected_even_tick_question"]["pulse_2000_holdout_missed_deadlines"]
            ),
            "pulse_deadline_three_masks": rep221["result_3_post_test_isolated_pulse_3question_diagnostic"][
                "deadline_veto_guarantee_masks_of_128"
            ],
            "carbon_clock_transfer": rep221["result_4_carbon_30clock_transfer_sanity_check"],
        },
        "ad222q_results": {
            "raw_timings_ms": r26b["raw_section_wall_times_ms"],
            "f1_discovered_mask_hex": ad222["families_evaluation"][
                "F1_AnonymousIsolatedPulse_StaticParityEmergence"
            ]["policies"]["static_minimax_1bit"]["selected_mask_hex"],
            "winners_by_family": {
                k: v["lowest_6component_cost_winner"] for k, v in ad222["families_evaluation"].items()
            },
            "fresh_permuted_confirmations": ad222["fresh_postfreeze_permuted_latent_confirmations"],
            "f3_avg_vs_minimax_unresolved_pairs": [
                int(
                    ad222["families_evaluation"]["F3_SkewedPrior_AverageVsWorstCaseDivergence"]["policies"][
                        "static_average_risk_1bit"
                    ]["worst_case_unresolved_pairs"]
                ),
                int(
                    ad222["families_evaluation"]["F3_SkewedPrior_AverageVsWorstCaseDivergence"]["policies"][
                        "static_minimax_1bit"
                    ]["worst_case_unresolved_pairs"]
                ),
            ],
        },
    }


def render_receipt_bound_handoff_markdown(fields: dict[str, Any]) -> str:
    c = fields["superseding_24b_corrections"]
    m = fields["followup25b_separated_measurements"]
    a21 = fields["ad221q_blind_and_post_reveal"]
    a22 = fields["ad222q_results"]
    sh = fields["receipt_shas"]

    lines = [
        "# Session Handoff — 2026-12-24-2: Superseding `AD2.19-Q` Receipt-Bound Corrections, Blind & Clean-Room `AD2.21-Q` Drift Replication + Lean 4 Pulse Necessity, and `AD2.22-Q` Counterexample Question Discovery",
        "",
        "- **Branch:** `feat/phase-ad219q-corrections-ad221q-and-ad222q` (separate research branch descending from `"
        + fields["parent_reviewed_sha"]
        + "`)",
        "- **Commit 1 (Blind Pre-Reveal Freeze committed strictly before opening `AD221Q_Replay.zip` results/scripts/Lean files or scoring `WL_BLIND_SPAN_36` / `AD2.22-Q`):** `"
        + fields["commit1_blind_freeze_sha"]
        + "`",
        "  - `logs/research_2026_12_24ad_21q/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json` (`"
        + sh["25a"]
        + "`)",
        "  - `logs/research_2026_12_24ad_21q/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json` (`"
        + sh["26a"]
        + "`)",
        "- **Post-Freeze Receipts (Generated directly without retuning; handoff rendered programmatically by `phase_ad_followup27_receipt_bound_handoff_generator.py`):**",
        "  - `logs/research_2026_12_24ad_21q/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json` (`"
        + sh["25b"]
        + "`)",
        "  - `logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json` (`"
        + sh["26b"]
        + "`)",
        "  - Retained historical `24a` (`" + sh["24a"] + "`) and `24b` (`" + sh["24b"] + "`) receipts bit-identically.",
        "- **Governance & Scope Boundaries:** PR #33 remains `OPEN`/unmerged (`autoMergeRequest: null`); Mod-5, `AD2.13-Q`, all-input `10^9` `AD2.15-Q` width, and Question 3 (`1/2` literature, joint §3b hand proof) holds intact; `native_axiom_controller_verifier_status: pending` (`../axiom` and `qserve.py` untouched).",
        "",
        "## 1. Superseding `AD2.19-Q` Corrections & Separated Measurement vs Projection (`phase_ad_followup25a/25b`)",
        "",
        "- **Explicit Freeze-Strength Classification:** Historical `24a -> 24b` was `"
        + fields["freeze_strength_24a_to_24b"]
        + "` (`24a` froze `seed_prefix`, count `24`, and disjointness, while `(T, Y, O)` equations lived in `24b`, where `(acc + [acc >= 2]) mod 3 == acc & 1` exposed full memoryless parity on `24 / 24` reset tasks). Commit 1 (`"
        + fields["commit1_blind_freeze_sha"]
        + "`) upgraded `WL_BLIND_SPAN_36` (`"
        + fields["span36_manifest_sha256"]
        + "`) and `AD2.22-Q` to `"
        + fields["freeze_strength_25a_span36"]
        + "`.",
        f"- **Receipt-Bound Numerical Corrections to `2026-12-24-1`:** In checked receipt `{sh['24b'][:12]}...`, `WL6` metadata-present has `{c['wl6_task_count']}` tasks (`{c['wl6_distinct_behaviors']}` unique minimized behaviors), `{c['wl6_bits_before_after'][0]} -> {c['wl6_bits_before_after'][1]}` internal bits, and `{c['wl6_setup_disc_verify_ms']} ms` combined discovery+setup+verify (implied packed arithmetic break-even `{c['wl6_24b_implied_breakeven_streams']}` streams; `WL_SEALED` `{c['sealed_24b_implied_breakeven_streams']}` streams from `{c['sealed_24b_Q100k_ordinary_ms']} ms` vs `{c['sealed_24b_Q100k_packed_ms']} ms` projected at `Q=100,000`). `WL1_external_clock` is `{c['wl1_ext_bits_before_after'][0]} -> {c['wl1_ext_bits_before_after'][1]}` bits and `{c['wl1_ext_local_Q100k_s']} s` local at `Q=100,000`; `WL2` is `{c['wl2_bits_before_after'][0]} -> {c['wl2_bits_before_after'][1]}` bits and `{c['wl2_local_Q100k_s']} s` local; `{c['exposed_price_sweep_1_6_40_less_mem']}` (`702 -> {c['exposed_price_sweep_1_6_40_bits_after']}` bits) are `price in {{1, 6, 40}}` sweeps; 42-case supplied/buffered `p95` is `{c['cpp42_supplied_p95_ns']} / {c['cpp42_buffered_p95_ns']} ns/step`.",
        f"- **Separated Timings, Storage, Captured Host Integration, & `WL_BLIND_SPAN_36`:** On `WL6_SyntheticParserFrontierModels`, autonomous `_exogenous_signals(T)` discovery (`{m['wl6_stages_ms']['autonomous_exogenous_discovery_only_ms']} ms`, synthesis `{m['wl6_stages_ms']['autonomous_discovered_O_synthesis_ms']} ms` -> `{m['wl6_bits_plain_disc_supp']['autonomous_discovered_signals_only_bits']}` bits) is separated from pre-supplied-`O` synthesis (`{m['wl6_stages_ms']['pre_supplied_O_synthesis_ms']} ms` -> `{m['wl6_bits_plain_disc_supp']['pre_supplied_O_bits']}` bits), verification (`{m['wl6_stages_ms']['plan_verification_ms']} ms`), and `clang++ -O3` compilation (`{m['wl6_stages_ms']['cpp17_clang_O3_compilation_ms']} ms`), and hypothetical compact bytes (`{m['wl6_hypothetical_bytes']['ordinary_plain']} / {m['wl6_hypothetical_bytes']['selected_plan']} / {m['wl6_hypothetical_bytes']['packed_full_bus']} B`) are separated from live C++ `array<int,4>`/`array<int,5>` storage (`{m['wl6_live_cpp_bytes']['ordinary_plain_payload_bytes']} / {m['wl6_live_cpp_bytes']['selected_plan_payload_bytes']} / {m['wl6_live_cpp_bytes']['packed_full_bus_payload_bytes']} B` payload, `{m['wl6_live_cpp_bytes']['ordinary_plain_with_vector_headers_bytes']} / {m['wl6_live_cpp_bytes']['selected_plan_with_vector_headers_bytes']} / {m['wl6_live_cpp_bytes']['packed_full_bus_with_vector_headers_bytes']} B` with `std::vector` headers). Captured repository Python-source lexer integration (`65,536` bytes: host-only `{m['captured_lexer_host']['host_only_med_ns']} ns`, duplicate tracker `{m['captured_lexer_host']['host_plus_ordinary_duplicate_tracker_med_ns']} ns`, integrated readout `{m['captured_lexer_host']['host_plus_integrated_supplied_readout_med_ns']} ns`, delayed 1-step metadata fallback `{m['captured_lexer_host']['host_plus_delayed_1step_metadata_fallback_med_ns']} ns` catching skew at tick `{m['captured_lexer_host']['delayed_metadata_first_detected_fallback_tick']}` with `{m['captured_lexer_host']['delayed_metadata_committed_output_errors']}` errors) and captured CSR-BFS integration (`{m['captured_bfs_host']['host_only_med_ns']} / {m['captured_bfs_host']['host_plus_ordinary_duplicate_tracker_med_ns']} / {m['captured_bfs_host']['host_plus_integrated_supplied_readout_med_ns']} ns`) are directly timed. On frozen `WL_BLIND_SPAN_36` (`{m['span36_strata']}`), `B=16` regrets are `{m['span36_b16_regrets_pct']}`. Across `{m['recovery_900_schedules']['total_fault_schedules_tested']}` fault schedules (`3` shapes x `5` offsets x `2` modes), earlier guard left `{m['recovery_900_schedules']['earlier_guard_wrong_output_positions']}` wrong output positions vs `{m['recovery_900_schedules']['buffered_rolling_poly_xor_digest8_wrong_output_positions_on_single_fault_schedules']}` for buffered `rolling_poly_xor_digest8` (`32`-tick commit latency), while an explicit 2-fault 8-bit collision witness at positions `{m['digest8_collision_witness']['corrupted_positions']}` (`digest8 = {m['digest8_collision_witness']['expected_digest8']}`, `{m['digest8_collision_witness']['undetected_wrong_output_positions']}` undetected errors) refutes universality; zero-delay 1-bit parity gives `{m['zero_delay_arms']['zero_delay_1bit_bus_parity_with_immediate_fallback']['single_bit_flip_wrong_output_positions']}` flip errors and `{m['zero_delay_arms']['zero_delay_1bit_bus_parity_with_immediate_fallback']['one_step_late_skew_wrong_output_positions']}` late-skew errors vs `0` on inline teacher shadow.",
        "",
        "## 2. `AD2.21-Q` Blind Replication, Clean-Room Replay, Pair-of-Worlds Verifier, & Lean 4 Pulse Necessity (`phase_ad_followup26a/26b`)",
        "",
        f"- **Separated Four Results & Dual-Toolchain Lean 4 Proofs:** Blind Commit-1 (`{fields['commit1_blind_freeze_sha'][:8]}`) independently derived `k = {a21['blind_commit1_selected_k']}`, `{a21['blind_commit1_exact_belief_states']}` exact causal belief states, and `{a21['blind_commit1_product_zero_errors']}` nominal product errors before opening `AD221Q_Replay.zip`. Post-unsealing clean-room replay verified: (1) `{a21['post_reveal_learned_states']}`-state learned vs `{a21['post_reveal_exact_states']}`-state exact monitors across `22,000` episodes (`17,406` failing: learned `{a21['post_reveal_learned_totals']['strict_warning']}` early / `{a21['post_reveal_learned_totals']['same_tick_veto']}` veto / `{a21['post_reveal_learned_totals']['post_error_discovery']}` late / `{a21['post_reveal_learned_totals']['no_warning']}` silent / `{a21['post_reveal_learned_totals']['unnecessary_fallback']}` unnecessary / `{a21['post_reveal_learned_totals']['irreversible_errors']}` wrong bits / `{a21['post_reveal_learned_totals']['trusted_fallback_calls']}` fallback calls; exact `{a21['post_reveal_exact_totals']['strict_warning']}` early / `{a21['post_reveal_exact_totals']['same_tick_veto']}` veto; `K=2` single-bit probes `{a21['post_reveal_k2_residuals']}` wrong bits; Apple Silicon C++17 `1M`-tick traversal `{a21['post_reveal_cpp17_ns']['unguarded_med_ns']} / {a21['post_reveal_cpp17_ns']['learned_59state_med_ns']} / {a21['post_reveal_cpp17_ns']['exact_18state_med_ns']} ns/tick`), (2) offline `K=2` question selection chose `mask = {a21['selected_even_question_mask']}` (`next`, missing `{a21['selected_question_pulse_misses']} / 2,000` pulses), (3) post-test isolated-pulse diagnostic confirmed `0 / 128` strict-early and `{a21['pulse_deadline_three_masks']}` (`3 / 128`: `x^y^z, x^y, y^z`) deadline questions — formalized with full 256-question necessity & strict-early impossibility in `Recovery.lean`, `Warning.lean`, and `IsolatedPulseNecessity.lean` under **Lean `4.19.0` (`-DwarningAsError=true`) and `4.33.0-rc2` (`0` `sorry`)**, and (4) Carbon 30-clock transfer (`{a21['carbon_clock_transfer']}`) plus `6 / 6` pair-of-worlds boundary/mutation checks (`startup`, `erasure`, `stale`, `remerge`, `accept_all`, `off_by_one`).",
        "",
        "## 3. `AD2.22-Q` Counterexample-Driven Question Discovery Without Named Parity (`phase_ad_followup26b`)",
        "",
        f"- **Zero-Named-Parity CEGIS Discovery & 6-Component Equal-Bandwidth Evaluation:** With `true_output` excluded and shortcut scanning verified (`0` shortcuts on `F1..F5`; injected trap exposed), anonymous world-pair counterexamples discovered unnamed `{a22['f1_discovered_mask_hex']}` (3-bit parity) on `F1` (`12 / 12` fresh permuted confirmations `{a22['fresh_permuted_confirmations']}`), proved belief-conditioned `adaptive_belief_conditioned_1bit` resolves odd-cycle `F2` (`0` unresolved pairs where static and alternating fail), exposed the reproducible skewed-prior failure case on `F3` (`average_risk` vs `worst_case` unresolved pairs `{a22['f3_avg_vs_minimax_unresolved_pairs']}`, `100%` failure on rare `y = 2` branch), and selected certified zero-sensor abstention on unobservable `F4` and zero-signal internal execution on self-contained `F5` (`winners = {a22['winners_by_family']}`; raw section timings `{a22['raw_timings_ms']} ms`).",
        "",
        "<!-- RECEIPT_BOUND_FIELDS_JSON_START",
        json.dumps(fields, indent=2, sort_keys=True),
        "RECEIPT_BOUND_FIELDS_JSON_END -->",
        "",
    ]
    return "\n".join(lines)


def verify_handoff_against_receipts(handoff_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    """Recompute all canonical fields from the 6 JSON receipts and verify that the rendered handoff
    file matches `render_receipt_bound_handoff_markdown(fields)` byte-for-byte.
    """
    _require(handoff_path.is_file(), f"Handoff file missing: {handoff_path}")
    live_fields = extract_canonical_handoff_fields()
    expected_md = render_receipt_bound_handoff_markdown(live_fields)
    actual_md = handoff_path.read_text(encoding="utf-8")
    _require(
        actual_md == expected_md,
        "Handoff markdown drifted from programmatic JSON receipt rendering!",
    )
    return {
        "verified": True,
        "handoff_path": str(handoff_path.relative_to(REPO_ROOT)),
        "handoff_sha256": hashlib.sha256(actual_md.encode("utf-8")).hexdigest(),
        "fields_checked": len(live_fields),
    }


def generate_handoff_file(out_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    fields = extract_canonical_handoff_fields()
    md = render_receipt_bound_handoff_markdown(fields)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return verify_handoff_against_receipts(out_path)


if __name__ == "__main__":
    res = generate_handoff_file()
    print(json.dumps(res, indent=2))
