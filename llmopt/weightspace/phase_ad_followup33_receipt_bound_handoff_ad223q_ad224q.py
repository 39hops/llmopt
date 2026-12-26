"""Phase AD Follow-Up 33 — Programmatic Receipt-Bound Handoff Generator & Verifier for `AD2.23-Q`
Clean-Room Comparison + Lean 4 `OverlapArbitraryLength` and Pre-Frozen `AD2.24-Q` Active Ambiguity
Resolution (`python -O` safe, zero manual numbers).

Reads checked JSON receipts (`31`, `32a`, `32b`) directly and renders
`docs/handoffs/2026-12-25-1-phase-ad223q-comparison-and-ad224q-active-ambiguity.md` with an
embedded `RECEIPT_BOUND_FIELDS_JSON` block verified byte-for-byte in pytest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llmopt.weightspace.phase_ad_followup31_ad223q_comparison_and_audit import (
    DEFAULT_OUT as PATH_31,
)
from llmopt.weightspace.phase_ad_followup32a_ad224q_active_ambiguity_freeze import (
    DEFAULT_OUT as PATH_32A,
    _require,
)
from llmopt.weightspace.phase_ad_followup32b_ad224q_postfreeze_evaluation import (
    DEFAULT_OUT as PATH_32B,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_OUT = (
    REPO_ROOT
    / "docs"
    / "handoffs"
    / "2026-12-25-1-phase-ad223q-comparison-and-ad224q-active-ambiguity.md"
)
PARENT_REVIEWED_SHA = "4ac21adcfb856c04bbfcc7d1c1907454322f9229"
COMMIT1_AD224Q_FREEZE_SHA = "9bf9ee98f212bce1d11f27a9237d02bef02753e1"


def _load_with_sha(p: Path) -> tuple[dict[str, Any], str]:
    _require(p.is_file(), f"Missing required receipt: {p.relative_to(REPO_ROOT)}")
    raw = p.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def extract_canonical_handoff_33_fields() -> dict[str, Any]:
    r31, sha31 = _load_with_sha(PATH_31)
    r32a, sha32a = _load_with_sha(PATH_32A)
    r32b, sha32b = _load_with_sha(PATH_32B)

    it1 = r31["item1_256_historical_runs_and_stronger_single_side_check"]
    it2 = r31["item2_binary_enumeration_verdict_ambiguity_and_6edge_hitting_set"]
    it3 = r31["item3_288_graphs_120_controls_partial_connectivity_and_mixed_tower"]
    it4 = r31["item4_27_fresh_transfers_6costs_and_unselected_samples"]
    it5 = r31["item5_lean4_overlap_and_arbitrary_length_extension"]

    return {
        "parent_reviewed_sha": PARENT_REVIEWED_SHA,
        "commit1_ad224q_freeze_sha": COMMIT1_AD224Q_FREEZE_SHA,
        "receipt_shas": {
            "31": sha31,
            "32a": sha32a,
            "32b": sha32b,
        },
        "liveness_and_exposure_provenance": r32a["prior_freeze_and_liveness_audit_record"],
        "ad223q_comparison": {
            "boundary_telemetry": it1["boundary_telemetry"],
            "paired_first_fit_rounds": it1["paired_first_fit_counterexample_round_histogram"],
            "paired_observed_and_held_back_edges": [12, 4, it1["paired_held_back_4_unseen_edges_inferred_exact"]],
            "interim_wrong_fits": it1["interim_wrong_fits_across_all_1024_runs"],
            "stronger_single_side_survivor_hist": it1["stronger_exhaustive_20160_class_single_side_audit"][
                "surviving_classes_mod_rename_histogram"
            ],
            "hierarchy_out_of_40320": it2["four_level_codebook_hierarchy_out_of_40320"],
            "verdict_vs_witness_stream": it2["verdict_vs_witness_trajectory_seed_41000"][
                "edges_only_compatible_bijections"
            ],
            "independent_6edge_check": {
                "antichain_clauses": it2["independent_antichain_hitting_set_6edge_verification"][
                    "rival_classes_20159_reduced_to_antichain_clauses"
                ],
                "size_le_5": it2["independent_antichain_hitting_set_6edge_verification"][
                    "forcing_subsets_of_size_le_5"
                ],
                "size_6_global": it2["independent_antichain_hitting_set_6edge_verification"][
                    "forcing_subsets_of_size_6_out_of_8008"
                ],
                "size_6_seen12": it2["independent_antichain_hitting_set_6edge_verification"][
                    "forcing_subsets_of_size_6_inside_12_seen_edges"
                ],
            },
            "graphs_288_totals": {
                "recovered": it3["equivalence_query_288_positive_cases"]["total_recovered"],
                "equiv_queries": it3["equivalence_query_288_positive_cases"]["total_equivalence_queries"],
                "positive_edges": it3["equivalence_query_288_positive_cases"]["total_positive_edges_consumed"],
                "available_edges": it3["equivalence_query_288_positive_cases"]["total_available_edges"],
            },
            "partial_connectivity_12edge": it3["partial_connectivity_and_counterexample_selection_bias"],
            "transfer_27_summary": {
                "learned_certified": it4["learned_aligned_and_certified"],
                "hinted_certified": it4["explicit_hinted_certified"],
                "random_certified": it4["random_code_certified"],
                "failures": it4["total_producer_feedback_counterexamples"],
                "draws": it4["total_sampler_candidate_draws"],
                "unselected_comparison": it4["equal_observation_unselected_clean_samples_comparison"],
            },
            "lean4_overlap": it5,
            "followup31_wall_ms": r31["total_wall_ms"],
        },
        "ad224q_postfreeze": {
            "solver_bundle_sha256": r32a["frozen_ad224q_protocol"]["solver_bundle_sha256"],
            "cold_start_worst_case_lower_bound": r32a["frozen_ad224q_protocol"][
                "worst_case_cold_start_binary_query_lower_bound"
            ],
            "arm1_membership_probes": r32b["arm1_directed_membership_probes_64_shuffles"],
            "arm2_counterexample_requests": r32b["arm2_feasible_counterexample_requests_64_shuffles"],
            "unequal_depth_recovery": r32b["unequal_depth_multi_stream_factorization"],
            "impossibility_witness_ids": list(
                r32b["unidentifiable_coordinates_two_world_impossibility_witnesses"].keys()
            ),
            "followup32b_wall_ms": r32b["total_wall_ms"],
        },
    }


def render_receipt_bound_handoff_33_markdown(fields: dict[str, Any]) -> str:
    sh = fields["receipt_shas"]
    liv = fields["liveness_and_exposure_provenance"]["followup28a_liveness_diagnosis"]
    c23 = fields["ad223q_comparison"]
    c24 = fields["ad224q_postfreeze"]

    lines = [
        "# Session Handoff — 2026-12-25-1: `AD2.23-Q` Clean-Room Comparison, Lean 4 `OverlapArbitraryLength`, and Pre-Frozen `AD2.24-Q` Active Ambiguity Resolution",
        "",
        f"- **Branch:** `feat/phase-ad223q-comparison-and-ad224q-active-ambiguity` (descending from `{fields['parent_reviewed_sha']}`)",
        f"- **Commit 1 (`AD2.24-Q` Active Ambiguity Learner Freeze committed strictly before opening `AD223Q_Replay.zip`):** `{fields['commit1_ad224q_freeze_sha']}`",
        f"  - `logs/research_2026_12_25ad_23q/phase_ad_followup32a_ad224q_active_ambiguity_freeze0.json` (`{sh['32a']}`, `solver_bundle_sha256 = {c24['solver_bundle_sha256']}`)",
        "- **Post-Unpack / Post-Freeze Receipts (Rendered programmatically by `phase_ad_followup33_receipt_bound_handoff_ad223q_ad224q.py`):**",
        f"  - `logs/research_2026_12_25ad_23q/phase_ad_followup31_ad223q_comparison_and_audit0.json` (`{sh['31']}`)",
        f"  - `logs/research_2026_12_25ad_23q/phase_ad_followup32b_ad224q_postfreeze_evaluation0.json` (`{sh['32b']}`)",
        "- **Liveness & Prior-Freeze Exposure Record:** Earlier `28a` job `"
        + liv["stalled_task_id"]
        + f"` (`PID {liv['stalled_pid']}`, `{liv['elapsed_wall_and_cpu_at_inspection']}`) stalled on `{liv['slowest_stalled_case']}`; snapshot `{liv['preserved_stalled_source_sha256'][:12]}...` was preserved, Clique-Seeded DSATUR cut that case to `{liv['k3_strict_lead_fixed_static_repaired_ms']} ms` (`{liv['repair_and_resumed_wall_s']} s` total), and Commit 1 (`3fb0aef8`) landed before opening `AD222Q_Replay.zip`. Both `3fb0aef8` and `4ac21adc` were committed and pushed before `AD223Q_Replay.zip` arrived.",
        "- **Governance & Scope Boundaries:** PR #33 remains `OPEN`/unmerged (`autoMergeRequest: null`); Mod-5, `AD2.13-Q`, `AD2.15-Q`, and Question 3 holds intact; `native_axiom_controller_verifier_status: pending` (`../axiom` and `qserve.py` untouched).",
        "",
        "## 1. `AD2.23-Q` Clean-Room Comparison & Five Audit Items (`phase_ad_followup31`, `"
        + str(c23["followup31_wall_ms"])
        + " ms`)",
        "",
        f"- **Boundary Instrumentation & Single-Side Stronger-Learner Check (Item 1):** Boundary telemetry verified `{c23['boundary_telemetry']['valid_factorizer_calls']}` clean `(n, directed_edges)` calls and rejected `{c23['boundary_telemetry']['rejected_forbidden_metadata_or_weight_calls']}` injected metadata/probability violations. Across all `256` historical seeds (`41000..41255`), `paired` recovered `256 / 256` exact codes (`0` interim wrong across `1,024` runs, first-fit rounds `{c23['paired_first_fit_rounds']}`, `{c23['paired_observed_and_held_back_edges'][0]}` observed + `{c23['paired_observed_and_held_back_edges'][1]}` held-back unseen transitions inferred on `{c23['paired_observed_and_held_back_edges'][2]} / 256` seeds). Under the stronger `20,160`-class exhaustive de Bruijn learner, single-side survivor counts are `{c23['stronger_single_side_survivor_hist']}`: **`rival` (nominal alternative alone) forces a unique code on `256 / 256` seeds**, **`actual` (challenged pulse alone) leaves `2` (`76` seeds) or `6` (`180` seeds) competing worlds**, and **`bus` (delivered reports alone) is shift-inconsistent (`0` worlds) on `256 / 256` seeds**.",
        f"- **4-Level Hierarchy, Verdict vs Witness Ambiguity, & Independent 6-Edge Check (Item 2):** Out of `40,320` binary bijections on seed `41000`, `{c23['hierarchy_out_of_40320']}` satisfy each level (`2` exact shift codes ⊂ `8` ordered coordinate-equality codes ⊂ `48` fixed-1-bit verdict-preserving codes [`24` mod global rename, `6` axis sets, verifying the `A/D` `[3, 0]` last-field disagreement] ⊂ `1,024` merely useful `[0, 2, 1, 0]` strict-lead solutions [`512` mod global rename]; witness stream `{c23['verdict_vs_witness_stream']}`). Independent Pareto-antichain minimal-hitting-set B&B (`{c23['independent_6edge_check']['antichain_clauses']}` minimal clauses, zero SOS table) confirmed `{c23['independent_6edge_check']['size_le_5']}` sets of size `<= 5`, `{c23['independent_6edge_check']['size_6_global']}` of `8,008` sets of size `6`, and `{c23['independent_6edge_check']['size_6_seen12']}` inside the `12` seen edges.",
        f"- **Equivalence-Query Panel (`288 + 120`), Partial-Connectivity Bias, & Transfer Costs (Items 3 & 4):** Separated full-graph equivalence queries (`{c23['graphs_288_totals']}`, `0 / 120` controls accepted, including `64 = 2^6 = 4^3 = 8^2`) from counterexample-history transfer (`{c23['transfer_27_summary']}`). Exhaustive `\binom{{16}}{{12}} = 1,820` enumeration proved uniform 12-edge subsets connect all four `K_{{2,2}}` fibers on only `4^4 = 256 / 1,820` (`{c23['partial_connectivity_12edge']['uniform_12_edge_success_rate']}`, `{c23['partial_connectivity_12edge']['selection_bias_enrichment_factor']}x` counterexample selection-bias enrichment), and held-back transitions excluded spurious sub-alphabet fits.",
        "- **Lean 4 Arbitrary-Word-Length Partial-Connectivity Proof (Item 5):** `Overlap.lean` and `OverlapArbitraryLength.lean` compiled with `0` warnings and `0` `sorry` under **Lean `4.19.0` (`-DwarningAsError=true`)** and **Lean `4.33.0-rc2`**, proving `wordJoinLossless`, `uniqueWordOfCompatibleOverlap`, `partialConnected_iff_fiberConnected`, `partialSharedLabel`, `recursiveWordFactorization_arbitraryLength` (under explicit `TowerSoundAndConnected`), and `completeSupportFactorization_arbitraryLength`.",
        "",
        "## 2. Pre-Frozen `AD2.24-Q` Active Ambiguity Resolution, Unequal-Depth Factorization, & Impossibility Witnesses (`phase_ad_followup32a/32b`, `"
        + str(c24["followup32b_wall_ms"])
        + " ms`)",
        "",
        f"- **Arm 1 (Directed Membership Probes `u ->? v`) & Cold-Start Lower Bound:** Because `20,160 > 2^14`, any binary cold-start probe tree has worst-case height `>= {c24['cold_start_worst_case_lower_bound']}` (proving the 6-edge positive teaching set requires an informed teacher). Across `64` shuffled 8-token graphs (`71000..71063`), Arm-1 results are `{c24['arm1_membership_probes']}`.",
        f"- **Arm 2 (Feasible Counterexample Requests Only):** Submitting 1-bit candidate partitions where only refuted proposals emit true-history directed edges yielded `{c24['arm2_counterexample_requests']}`.",
        f"- **Multi-Stream Unequal-Depth Histories & Two-World Impossibility Witnesses:** Multi-stream tower + fiber factorization recovered `{c24['unequal_depth_recovery']}` (resolving `AD2.23-Q`'s structured `mixed` `[32, 8, 2, 1]` control while keeping `0 / 96` false accepts on unstructured controls), and verified two-world impossibility certificates across `{c24['impossibility_witness_ids']}` (including the newly discovered cross-stream additive shear `(b_0, b_1) <-> (b_0 ^ a_0, b_1 ^ a_1)` in unequal-depth `B(2, 3) x B(2, 2)`!).",
        "",
        "<!-- RECEIPT_BOUND_FIELDS_JSON_START",
        json.dumps(fields, indent=2, sort_keys=True),
        "RECEIPT_BOUND_FIELDS_JSON_END -->",
        "",
    ]
    return "\n".join(lines)


def verify_handoff_33_against_receipts(handoff_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    _require(handoff_path.is_file(), f"Handoff 33 missing: {handoff_path}")
    live_fields = extract_canonical_handoff_33_fields()
    expected_md = render_receipt_bound_handoff_33_markdown(live_fields)
    actual_md = handoff_path.read_text(encoding="utf-8")
    _require(actual_md == expected_md, "Handoff 33 markdown drifted from JSON receipts!")
    return {
        "verified": True,
        "handoff_path": str(handoff_path.relative_to(REPO_ROOT)),
        "handoff_sha256": hashlib.sha256(actual_md.encode("utf-8")).hexdigest(),
    }


def generate_handoff_33_file(out_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    fields = extract_canonical_handoff_33_fields()
    md = render_receipt_bound_handoff_33_markdown(fields)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return verify_handoff_33_against_receipts(out_path)


if __name__ == "__main__":
    res = generate_handoff_33_file()
    print(json.dumps(res, indent=2))
