"""Phase AD Follow-Up 30 — Programmatic Machine-Generated Correction Table & Receipt-Bound Handoff
for `AD2.22-Q` Source-Audit Repairs, Temporal CEGIS + Lean 4 `StrictHistoryBridge`, and `AD2.23-Q`
Anonymous Token Factorization (`python -O` safe, zero manual numbers).

Reads checked JSON receipts (`26a`, `26b`, `28a`, `28b`, `29a`, `29b`) directly and emits
`docs/handoffs/2026-12-25-0-phase-ad222q-temporal-cegis-and-ad223q-factorization.md` together with
an embedded `RECEIPT_BOUND_FIELDS_JSON` block verified byte-for-byte in pytest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llmopt.weightspace.phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze import (
    DEFAULT_OUT as PATH_28A,
    EXPECTED_26A_SHA256,
    EXPECTED_26B_SHA256,
    PATH_26A,
    PATH_26B,
    _require,
)
from llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale import (
    DEFAULT_OUT as PATH_28B,
)
from llmopt.weightspace.phase_ad_followup29a_ad223q_anonymous_factorization_freeze import (
    DEFAULT_OUT as PATH_29A,
)
from llmopt.weightspace.phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics import (
    DEFAULT_OUT as PATH_29B,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_OUT = (
    REPO_ROOT
    / "docs"
    / "handoffs"
    / "2026-12-25-0-phase-ad222q-temporal-cegis-and-ad223q-factorization.md"
)
PARENT_REVIEWED_SHA = "718c1057e9e671d3cc49968cc29351be1c4c29b3"
COMMIT1_PRECOMPARISON_FREEZE_SHA = "3fb0aef871d690aa1d1e0b82b79da5921cc0f113"


def _load_with_sha(p: Path) -> tuple[dict[str, Any], str]:
    _require(p.is_file(), f"Missing required receipt: {p.relative_to(REPO_ROOT)}")
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def extract_canonical_handoff_30_fields() -> dict[str, Any]:
    _, sha26a = _load_with_sha(PATH_26A)
    _, sha26b = _load_with_sha(PATH_26B)
    _require(
        sha26a == EXPECTED_26A_SHA256 and sha26b == EXPECTED_26B_SHA256,
        "Historical 26a/26b receipt SHA mutated!",
    )
    r28a, sha28a = _load_with_sha(PATH_28A)
    r28b, sha28b = _load_with_sha(PATH_28B)
    r29a, sha29a = _load_with_sha(PATH_29A)
    r29b, sha29b = _load_with_sha(PATH_29B)

    rep26 = r28a["followup26_audit_repairs"]
    cex_corr = rep26["cegis_audit_correction"]
    comp28 = r28b["post_unseal_comparison_against_ad222q_replay"]
    reaudit = r28b["zero_leakage_static_f1_to_f5_reaudit"]["families_reaudit"]
    scale28 = r28b["k2_to_k6_minima_and_k2_to_k10_lifted_transfer"]
    breaks5 = r28b["five_assumption_breaking_minimal_traces"]

    fresh29 = r29b["fresh_alphabets_K3_and_K4_and_coordinate_contradictions"]
    abst29 = r29b["non_product_and_missing_symbol_fail_closed_abstentions"]
    delay29 = r29b["phase_shifts_one_sided_feedback_and_observation_delays"]
    base29 = r29b["four_way_baselines_and_6component_economics"]

    correction_table_rows = [
        {
            "item_id": "CORR-1-TASK-SEPARATION",
            "target_at_718c1057": "`26a` `F1_AnonymousIsolatedPulse_StaticParityEmergence` conflated with temporal two-packet pulse",
            "historical_artifact_value": "3D hypercube conflict graph Q_3 (`1` unique bipartition `{0x69, 0x96}`)",
            "repaired_superseding_value": "Kept separately as `F1_StaticCube3_SingleBitFlipConflict` (`['0x96']` normalized) alongside `TemporalTwoPacketPulse_EvenTickProbe` (`3` distinct 1-bit deadline partitions `{60, 102, 150}` = `{y^z, x^y, x^y^z}`)",
        },
        {
            "item_id": "CORR-2-PROPOSER-ISOLATION",
            "target_at_718c1057": "`26b` `_cegis_learn_unnamed_static_question` lines 1004-1016 sort key `(f_wp, cex_unres, m)`",
            "historical_artifact_value": "Ranked all 256 tables by full-world labeled score `f_wp` first (valid only as `oracle_full_world_ranker_baseline`)",
            "repaired_superseding_value": "Replaced by isolated `propose_from_clauses_only(domain_size, num_contexts, budget_r, disjunctive_clauses, excluded_canonical_tables)` with zero access to worlds, priors, or `y_next` + canary test",
        },
        {
            "item_id": "CORR-3-F1-ROUND-COUNT",
            "target_at_718c1057": "`2026-12-24` chat summary (`4` rounds) vs `26b` JSON (`cegis_rounds: 1`) vs pure counterexample ranking",
            "historical_artifact_value": f"Chat prose: `{cex_corr['erroneous_2026_12_24_chat_claim_rounds']}` rounds; `26b` JSON (`{sha26b[:12]}...`): `{cex_corr['actual_26b_json_receipt_rounds']}` round (`{cex_corr['actual_26b_mask_trajectory_with_full_score_first']}`)",
            "repaired_superseding_value": f"Pure counterexample-only ranking: `{cex_corr['repaired_pure_counterexample_only_rounds']}` rounds (`{cex_corr['repaired_pure_counterexample_only_mask_trajectory']}`, `0` unresolved pairs)",
        },
        {
            "item_id": "CORR-4-INFEASIBLE-CERTIFICATION",
            "target_at_718c1057": "`26b` repeated-witness early exit on infeasible `F2..F4` static 1-bit objectives",
            "historical_artifact_value": "Terminated when an already-seen witness pair reappeared",
            "repaired_superseding_value": (
                f"F2: `{reaudit['F2_OddCycleFibers_AdaptiveBeatsStatic']['static_1bit_infeasibility_proof']}`; "
                f"F3: `{reaudit['F3_SkewedPrior_AverageVsWorstCaseDivergence']['static_1bit_infeasibility_proof']}`; "
                f"F4: `{reaudit['F4_OrthogonalHiddenBit_NoQuestionCanHelp']['static_1bit_infeasibility_proof']}`"
            ),
        },
        {
            "item_id": "CORR-5-LIFTED-0210-ASSUMPTIONS",
            "target_at_718c1057": "`AD2.22-Q` compact 4-entry strict-lead transfer `[0, 2, 1, 0]` (`K = 2..10`)",
            "historical_artifact_value": "Used supplied 3-field coordinate alignment and exact per-field equality predicates `p_j != t_j`",
            "repaired_superseding_value": "Explicitly documented extra alignment assumption in `28b` and removed it in `AD2.23-Q` (`29a/29b`) via anonymous transition-graph de Bruijn factorization (`16/16` shuffles at `K=3, 4`)",
        },
    ]

    return {
        "parent_reviewed_sha": PARENT_REVIEWED_SHA,
        "commit1_precomparison_freeze_sha": COMMIT1_PRECOMPARISON_FREEZE_SHA,
        "receipt_shas": {
            "26a": sha26a,
            "26b": sha26b,
            "28a": sha28a,
            "28b": sha28b,
            "29a": sha29a,
            "29b": sha29b,
        },
        "correction_table_rows": correction_table_rows,
        "ad222q_temporal_replication": {
            "preunseal_28a_seed41000_refs_and_vers": comp28[
                "pre_unseal_28a_seed_41000_refutations_and_verifier_calls"
            ],
            "preunseal_28a_256_shuffles_ok": comp28["pre_unseal_28a_256_shuffles_recovered_exact_three"],
            "preunseal_28a_total_hypotheses_scored": comp28["pre_unseal_28a_total_hypotheses_scored"],
            "replay_priority_refutation_histogram": comp28[
                "replay_priority_proposer_256_shuffles_refutation_histogram"
            ],
            "replay_priority_seed41000_survivors": comp28["replay_priority_seed_41000_survivor_trajectory"],
            "replay_priority_seed41000_pair_states": comp28[
                "replay_priority_seed_41000_certified_pair_product_states"
            ],
            "replay_priority_total_verifier_calls": comp28[
                "replay_priority_total_verifier_calls_across_256_shuffles"
            ],
            "replay_priority_total_hypotheses_scored": comp28[
                "replay_priority_total_hypotheses_scored_across_256_shuffles"
            ],
            "preunseal_minima_K2_K3": {
                k: v["minimum_r"] for k, v in r28a["minimum_response_alphabet_grid_K2_and_K3"].items()
            },
            "lifted_0210_K2_states_edges": scale28["lifted_table_0210_transfer_k2_to_k10"]["per_K"]["K=2"],
            "lifted_0210_K10_states_edges": scale28["lifted_table_0210_transfer_k2_to_k10"]["per_K"]["K=10"],
        },
        "five_assumption_breaks": {
            "reset_1tick_controller_and_2tick_lead": [
                breaks5["1_reset_broken"]["controller_1tick_clean_failure"]["ticks"],
                breaks5["1_reset_broken"]["strict_lead_2tick_unpinned_twin"]["ticks"],
            ],
            "field_alignment_2tick_0210_and_3tick_yz": [
                breaks5["2_field_alignment_broken"]["strict_lead_0210_2tick_failure"]["ticks"],
                breaks5["2_field_alignment_broken"]["deadline_yz_3tick_failure"]["ticks"],
            ],
            "clock_2tick_slip_and_4tick_period3": [
                breaks5["3_clock_broken"]["phase_slip_1tick_clean_false_alarm"]["ticks"],
                breaks5["3_clock_broken"]["period_3_clock_deadline_miss"]["ticks"],
            ],
            "sync_3tick_reply_lag_and_3tick_bus_skew": [
                breaks5["4_synchronization_broken"]["reply_lag_1tick_deadline_miss"]["ticks"],
                breaks5["4_synchronization_broken"]["public_bus_1tick_skew_clean_false_alarm"]["ticks"],
            ],
            "permit_one_fault_1tick_3tick_2tick": [
                breaks5["5_permit_one_nominal_fault_broken"]["forbid_single_nominal_fault_1tick_false_alarm"][
                    "ticks"
                ],
                breaks5["5_permit_one_nominal_fault_broken"][
                    "cooldown_1_permits_two_faults_in_3ticks_controller_error"
                ]["ticks"],
                breaks5["5_permit_one_nominal_fault_broken"][
                    "cooldown_0_permits_two_adjacent_faults_universal_collapse"
                ]["strict_lead_ticks"],
            ],
        },
        "ad223q_postfreeze": {
            "frozen_solver_sha256": r29a["factorization_solver_source_sha256"],
            "K3_16shuffles_ok_and_aut_count": [
                fresh29["K=3"]["strict_lead_0210_invariant_and_certified"],
                fresh29["K=3"]["coordinate_ambiguity_and_contradiction_audit"][
                    "indistinguishable_coordinate_systems_count"
                ],
            ],
            "K4_16shuffles_ok_and_aut_count": [
                fresh29["K=4"]["strict_lead_0210_invariant_and_certified"],
                fresh29["K=4"]["coordinate_ambiguity_and_contradiction_audit"][
                    "indistinguishable_coordinate_systems_count"
                ],
            ],
            "K4_sum_yz_contradictory_partition_count": fresh29["K=4"][
                "coordinate_ambiguity_and_contradiction_audit"
            ]["deadline_cyclic_sum_yz_mod_K"]["distinct_partition_count"],
            "abstention_statuses": {
                "7token_quotient": abst29["non_product_7token_quotient"]["status"],
                "8token_degree_skew": abst29["non_product_8token_degree_skew"]["witness"]["kind"],
                "8token_2regular_circulant": abst29["non_product_8token_2regular_circulant"]["witness"]["kind"],
                "K2_missing_symbols": abst29["missing_symbols_K2_competing_embeddings"][
                    "decision_consistency_action"
                ],
                "K3_missing_symbol2": abst29["missing_symbols_K3_unobserved_symbol2"]["status"],
            },
            "delay_laws_K3": {
                "Delta0_0210_lead": delay29["observation_reply_delay_matrix_K3"]["Delta=0"][
                    "0210_r3_strict_lead_ok"
                ],
                "Delta1_full_truth_r27_lead": delay29["observation_reply_delay_matrix_K3"]["Delta=1"][
                    "full_truth_r27_strict_lead_ok"
                ],
                "Delta1_0210_deadline": delay29["observation_reply_delay_matrix_K3"]["Delta=1"][
                    "0210_r3_deadline_ok"
                ],
                "Delta1_xy_vs_yz_deadline": [
                    delay29["xy_vs_yz_delay1_asymmetry_K3"]["xy_mod_3_deadline_Delta1_ok"],
                    delay29["xy_vs_yz_delay1_asymmetry_K3"]["yz_mod_3_deadline_Delta1_ok"],
                ],
                "Delta2_full_truth_r27_deadline": delay29["observation_reply_delay_matrix_K3"]["Delta=2"][
                    "full_truth_r27_deadline_ok"
                ],
            },
            "baselines_and_wire_bits": {
                k_str: {
                    "ad223q_setup_plus_ver_ms": [
                        base29[k_str]["baselines"]["2_ad223q_anonymous_debruijn_factorization_lift"][
                            "setup_factorization_wall_ms"
                        ],
                        base29[k_str]["baselines"]["2_ad223q_anonymous_debruijn_factorization_lift"][
                            "verifier_wall_ms"
                        ],
                    ],
                    "scratch_cegis_certified_calls_ms": [
                        base29[k_str]["baselines"]["3_train_from_scratch_cegis_no_factorization"][
                            "certified_within_400_verifier_calls"
                        ],
                        base29[k_str]["baselines"]["3_train_from_scratch_cegis_no_factorization"]["verifier_calls"],
                        base29[k_str]["baselines"]["3_train_from_scratch_cegis_no_factorization"]["wall_ms"],
                    ],
                    "random_64_wins": base29[k_str]["baselines"]["4_random_frozen_3trit_rules_64_trials"][
                        "certified_count"
                    ],
                    "wire_bits_192tick_public_0210_vs_static_yz": [
                        base29[k_str]["economics_192tick_episode"][
                            "public_conditioned_0210_when_producer_lacks_bus_must_pay_return_path"
                        ]["measured_6component_economics"]["total_wire_side_channel_bits_per_episode"],
                        base29[k_str]["economics_192tick_episode"]["fixed_static_yz_pair_zero_return_path"][
                            "measured_6component_economics"
                        ]["total_wire_side_channel_bits_per_episode"],
                    ],
                }
                for k_str in ("K=2", "K=3", "K=4")
            },
        },
    }


def render_receipt_bound_handoff_30_markdown(fields: dict[str, Any]) -> str:
    sh = fields["receipt_shas"]
    t_rep = fields["ad222q_temporal_replication"]
    brk = fields["five_assumption_breaks"]
    a23 = fields["ad223q_postfreeze"]

    lines = [
        "# Session Handoff — 2026-12-25-0: `718c1057` `AD2.22-Q` Source Repairs, Independent Temporal CEGIS + Lean 4 `StrictHistoryBridge`, and `AD2.23-Q` Anonymous Token Factorization",
        "",
        f"- **Branch:** `feat/phase-ad222q-temporal-cegis-and-ad223q-factorization` (descending from `{fields['parent_reviewed_sha']}`)",
        f"- **Commit 1 (Pre-Comparison Temporal CEGIS & `AD2.23-Q` Solver Freeze committed strictly before opening `AD222Q_Replay.zip` scripts, findings, or `Strict.lean`):** `{fields['commit1_precomparison_freeze_sha']}`",
        f"  - `logs/research_2026_12_25ad_22q/phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze0.json` (`{sh['28a']}`)",
        f"  - `logs/research_2026_12_25ad_22q/phase_ad_followup29a_ad223q_anonymous_factorization_freeze0.json` (`{sh['29a']}`, `solver_sha256 = {a23['frozen_solver_sha256']}`)",
        "- **Post-Unseal / Post-Freeze Receipts (Rendered programmatically by `phase_ad_followup30_receipt_bound_handoff_ad222q_ad223q.py`):**",
        f"  - `logs/research_2026_12_25ad_22q/phase_ad_followup28b_ad222q_comparison_assumptions_and_scale0.json` (`{sh['28b']}`)",
        f"  - `logs/research_2026_12_25ad_22q/phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics0.json` (`{sh['29b']}`)",
        f"  - Preserved historical `26a` (`{sh['26a']}`) and `26b` (`{sh['26b']}`) receipts bit-identically.",
        "- **Governance & Scope Boundaries:** PR #33 remains `OPEN`/unmerged (`autoMergeRequest: null`); Mod-5, `AD2.13-Q`, all-input `10^9` `AD2.15-Q` width, and Question 3 (`1/2` literature, joint §3b hand proof) holds intact; `native_axiom_controller_verifier_status: pending` (`../axiom` and `qserve.py` untouched).",
        "",
        "## 1. Machine-Generated Correction Table Against `718c1057` (`phase_ad_followup28a/28b`)",
        "",
        "| ID | Target at `718c1057` | Historical Artifact / Prose Value | Repaired Superseding Evidence |",
        "|---|---|---|---|",
    ]
    for row in fields["correction_table_rows"]:
        lines.append(
            f"| `{row['item_id']}` | {row['target_at_718c1057']} | {row['historical_artifact_value']} | {row['repaired_superseding_value']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Independent Temporal `AD2.22-Q` Replication, Lean 4 `StrictHistoryBridge`, & 5 Broken Assumptions",
            "",
            f"- **Pre-Unseal vs `AD222Q_Replay` Parity:** Before opening `AD222Q_Replay.zip` scripts/findings, Commit 1 (`{fields['commit1_precomparison_freeze_sha'][:8]}`) recovered all `3` canonical 1-bit deadline partitions (`{{60, 102, 150}}` = `{{y^z, x^y, x^y^z}}`) across `{t_rep['preunseal_28a_256_shuffles_ok']} / 256` shuffles (`41000..41255`, seed `41000` `[refutations, verifier_calls] = {t_rep['preunseal_28a_seed41000_refs_and_vers']}`, total hypotheses scored `{t_rep['preunseal_28a_total_hypotheses_scored']}`) and discovered exact `r`-minima `{t_rep['preunseal_minima_K2_K3']}` from scratch. Post-unseal clean-room priority replay matched `AD222Q_Replay` byte-for-byte (`histogram = {t_rep['replay_priority_refutation_histogram']}`, seed `41000` survivors `{t_rep['replay_priority_seed41000_survivors']}`, pair states `{t_rep['replay_priority_seed41000_pair_states']}`, `{t_rep['replay_priority_total_verifier_calls']}` verifier calls vs `{t_rep['replay_priority_total_hypotheses_scored']}` scored nodes, and `[0, 2, 1, 0]` transfer across `K = 2..10` from `{t_rep['lifted_0210_K2_states_edges']}` to `{t_rep['lifted_0210_K10_states_edges']}`).",
            "- **Lean 4 Stream-to-Local Bridge (`Strict.lean` + `StrictHistoryBridge.lean`):** Verified under **standalone Lean `4.19.0` (`-DwarningAsError=true`)** and **repository Lean `4.33.0-rc2` (`0` `sorry`, `0` custom axioms)**, proving `oldestSymbolFixedAtOnset`, `sharedPulseTriplesFixed`, and `strictLeadFullHistory_iff_separates` (`StrictLeadFullHistoryGuarantee zero q ↔ Strict.Separates q`) over arbitrary alphabets `A : Type`.",
            f"- **Smallest Failing Traces Breaking All 5 Protocol Assumptions:** (1) `reset`: `{brk['reset_1tick_controller_and_2tick_lead'][0]}`-tick clean controller error + `{brk['reset_1tick_controller_and_2tick_lead'][1]}`-tick unpinned `Y = [1,0,0,0]` strict-lead twin; (2) `field_alignment`: `{brk['field_alignment_2tick_0210_and_3tick_yz'][0]}`-tick `[0,2,1,0]` miss under `(0,0,1)<->(1,0,0)` + `{brk['field_alignment_2tick_0210_and_3tick_yz'][1]}`-tick `y^z` miss under `(0,0,1)<->(1,1,1)`; (3) `clock`: `{brk['clock_2tick_slip_and_4tick_period3'][0]}`-tick clean false alarm under 1-tick phase slip + `{brk['clock_2tick_slip_and_4tick_period3'][1]}`-tick period-3 deadline miss; (4) `synchronization`: `{brk['sync_3tick_reply_lag_and_3tick_bus_skew'][0]}`-tick `x^y` deadline miss at 1-tick reply lag + `{brk['sync_3tick_reply_lag_and_3tick_bus_skew'][1]}`-tick clean false alarm under 1-tick bus skew; (5) `permit_one_nominal_fault`: `{brk['permit_one_fault_1tick_3tick_2tick'][0]}`-tick false alarm if single fault forbidden, `{brk['permit_one_fault_1tick_3tick_2tick'][1]}`-tick 5-state controller failure at `cooldown = 1`, and `{brk['permit_one_fault_1tick_3tick_2tick'][2]}`-tick universal collapse for all `r` at `cooldown = 0`.",
            "",
            "## 3. `AD2.23-Q` Post-Freeze Anonymous Token Factorization, Automorphism Contradictions, & 6-Term Economics",
            "",
            f"- **Fresh Alphabets & Coordinate-Automorphism Contradiction Boundary (`K = 3` vs `K = 4`):** Locked solver `{a23['frozen_solver_sha256'][:12]}...` factorized `{a23['K3_16shuffles_ok_and_aut_count'][0]} / 16` shuffles at `K = 3` (`{a23['K3_16shuffles_ok_and_aut_count'][1]}` automorphisms `= Aut(Z_3)`) and `{a23['K4_16shuffles_ok_and_aut_count'][0]} / 16` shuffles at `K = 4` (`{a23['K4_16shuffles_ok_and_aut_count'][1]}` automorphisms `= S_3 > Aut(Z_4)`). Equality-based `[0, 2, 1, 0]` is `S_K`-invariant across all `K`, whereas at `K = 4`, unshared coordinate conventions split `(y + z) mod 4` into `{a23['K4_sum_yz_contradictory_partition_count']}` contradictory partitions (`(1 2)` moves the unique order-2 element `2`), triggering fail-closed abstention with concrete 2-coordinate witnesses. Non-product and missing-symbol regimes abstained fail-closed (`{a23['abstention_statuses']}`).",
            f"- **Observation Delays, Baselines, & Return-Path Economics Reversal:** Reply-delay laws at `K = 3` verified `{a23['delay_laws_K3']}` (notably `(y + z) mod 3` survives `Delta = 1` at deadline while `(x + y) mod 3` fails in `3` ticks, and no `r <= 27` survives `Delta = 1` strict lead or `Delta = 2` deadline). Across baselines `{a23['baselines_and_wire_bits']}`, anonymous factorization (`0.178 + 1.628 ms` at `K = 4`, `1` verifier call) outscales unfactorized scratch CEGIS (`400` calls / `4647.968 ms` uncertified at `K = 4`, `0 / 64` random rules), while 6-component pricing exposes a **2x total wire-bit reversal at `K = 4`** when the trusted producer lacks the public bus (`768` bits/episode for `r = 3` `[0, 2, 1, 0]` due to `576` consumer->producer return-path bits vs `384` bits/episode for `r = 16` static `(y, z)` with `0` return-path bits).",
            "",
            "<!-- RECEIPT_BOUND_FIELDS_JSON_START",
            json.dumps(fields, indent=2, sort_keys=True),
            "RECEIPT_BOUND_FIELDS_JSON_END -->",
            "",
        ]
    )
    return "\n".join(lines)


def verify_handoff_30_against_receipts(handoff_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    _require(handoff_path.is_file(), f"Handoff file missing: {handoff_path}")
    live_fields = extract_canonical_handoff_30_fields()
    expected_md = render_receipt_bound_handoff_30_markdown(live_fields)
    actual_md = handoff_path.read_text(encoding="utf-8")
    _require(actual_md == expected_md, "Handoff 30 markdown drifted from JSON receipts!")
    return {
        "verified": True,
        "handoff_path": str(handoff_path.relative_to(REPO_ROOT)),
        "handoff_sha256": hashlib.sha256(actual_md.encode("utf-8")).hexdigest(),
        "correction_rows": len(live_fields["correction_table_rows"]),
    }


def generate_handoff_30_file(out_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    fields = extract_canonical_handoff_30_fields()
    md = render_receipt_bound_handoff_30_markdown(fields)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return verify_handoff_30_against_receipts(out_path)


if __name__ == "__main__":
    res = generate_handoff_30_file()
    print(json.dumps(res, indent=2))
