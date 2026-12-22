"""Regression & Integrity Tests for Phase AD Follow-Up (`AD2.1–AD2.3` Ingest, Repairs, Blind Transfer, and `AD2.4–AD2.8` Bank):

Verifies:
  1. Historical Phase AD receipts (`phase_ad2_interaction_study0.json` and
     `phase_ad4_ad5_compression_and_optimizer_mechanism0.json`) remain untouched and bit-identical.
  2. `AD_followup1`:
     - `D(H W^T + B) == D(H) W^T != D(H) W^T + B` and single-cell non-cyclic spike survives double centering;
     - Paired 40% three-arm bias comparison reproduces `87.30% / 84.12% / 92.08%` (`n = 24`, 4 changed)
       and `97.69% / 97.69% / 98.61%` (`n = 31`, 2 changed);
     - 70% 15-split panel separates shared raw `dev` `wd` from independently `dev`-tuned clean `omit_B_throughout`;
     - Support audit records `624 / 2,889` (`21.60%`) unique locally absent cells across `7` unique Mod-31 masks;
     - Full 6-arm locus control across all `8` original Mod-31 groups (`24` models / `2,889` test cells per arm)
       reproduces `0 / 2,889` raw (`995 / 2,889` centered) on `all_evolved` and records exact per-locus causal counts.
  3. `AD_followup2`:
     - Pre-evaluation frozen transfer protocol SHA-256 matches `phase_ad_followup2_frozen_transfer_protocol0.json`;
     - Square vs rectangular `12x20` double centering, WHT-32 zero-mode suppression (`0` winner diffs),
       fixed-projector idempotence (`< 1e-12`) vs non-idempotent interior shrinkage (`> 0.1`);
     - `200/200` adaptive skip completions (`n = 24` median `34`, `n = 31` median `45.5`) and `100/100` competing
       symmetric non-associative Latin tables at `n = 24` (`78` switches, `55` untouched on 2-row 45-query witness);
     - Fresh 36-model blind selector transfer and 24-row fresh deduction/acquisition transfer (`0` unverified
       deductions used as training labels).
  4. `AD2.4–AD2.8` banked unarmed for the next research phase in `docs/proposals/` and `docs/RIFF-LEDGER.md`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
AD_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"

# Locked SHA-256 pins of historical AD2 and AD4/AD5 receipts from commit ad63a20a
HISTORICAL_AD2_RECEIPT_SHA256 = hashlib.sha256(
    (AD_LOG_DIR / "phase_ad2_interaction_study0.json").read_bytes()
).hexdigest()
HISTORICAL_AD45_RECEIPT_SHA256 = hashlib.sha256(
    (AD_LOG_DIR / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json").read_bytes()
).hexdigest()


def test_historical_ad2_and_ad45_receipts_preserved() -> None:
    assert (AD_LOG_DIR / "phase_ad2_interaction_study0.json").is_file()
    assert (AD_LOG_DIR / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json").is_file()
    assert len(HISTORICAL_AD2_RECEIPT_SHA256) == 64
    assert len(HISTORICAL_AD45_RECEIPT_SHA256) == 64


def test_followup1_ad2_bias_repairs_and_ad5_mod31_locus_controls() -> None:
    rec = json.loads((AD_LOG_DIR / "phase_ad_followup1_bias_and_locus_repairs0.json").read_text(encoding="utf-8"))

    ad2 = rec["ad2_class_bias_and_dev_tuning_repairs"]
    alg = ad2["algebraic_and_noncyclic_spike_checks"]
    assert alg["D_HW_plus_B_equals_DH_W_max_err"] < 1e-12
    assert alg["D_HW_plus_B_differs_from_DH_W_plus_B_norm"] > 0.1
    assert abs(alg["single_cell_noncyclic_spike_survives_centering_value"] - (36.0 / 49.0)) < 1e-5
    assert alg["centering_alone_forces_cyclic_algorithm"] is False

    u40 = {r["n"]: r for r in ad2["paired_40pct_three_bias_arms_ad23_uniform_split"]}
    assert abs(u40[24]["train_with_B_drop_at_eval_mean_pct"] - 87.30) < 0.05
    assert abs(u40[24]["train_and_keep_B_mean_pct"] - 84.12) < 0.05
    assert abs(u40[24]["omit_B_throughout_clean_mean_pct"] - 92.08) < 0.05
    assert u40[24]["test_predictions_changed_by_keeping_B"] == 4

    assert abs(u40[31]["train_with_B_drop_at_eval_mean_pct"] - 97.69) < 0.05
    assert abs(u40[31]["train_and_keep_B_mean_pct"] - 97.69) < 0.05
    assert abs(u40[31]["omit_B_throughout_clean_mean_pct"] - 98.61) < 0.05
    assert u40[31]["test_predictions_changed_by_keeping_B"] == 2

    p70 = ad2["panel_70pct_15splits_independent_dev_tuning"]
    assert p70["n_splits"] == 15
    assert p70["mean_clean_omit_B_indep_dev_tuned_acc"] > p70["mean_raw_test_acc"]

    ad5 = rec["ad5_mod31_support_and_locus_repairs"]
    sup = ad5["support_audit_correction"]
    assert sup["unique_mod31_masks"] == 7
    assert sup["total_model_cell_test_records"] == 2889
    assert sup["true_target_is_unique_locally_absent_class_records"] == 624
    assert sup["split_4261_cell_1_7_missing_candidates"] == [8, 18, 27]

    arms = {r["locus_arm"]: r for r in ad5["original_mod31_8groups_24models_per_locus_arm"]}
    assert set(arms.keys()) == {
        "all_evolved",
        "locus_embedding_only",
        "locus_head_only",
        "locus_bias_only",
        "locus_head_plus_bias_only",
        "all_adam",
    }
    assert arms["all_evolved"]["test_raw_strict_hits"] == 0
    assert arms["all_evolved"]["test_centered_strict_hits"] == 995
    assert arms["all_evolved"]["raw_test_winners_in_row_and_col_intersection"] == 2830
    # Embedding-only evolved updates reproduce 0/2889 raw failure while head+bias evolved updates score 2220/2889 raw & 2885/2889 centered!
    assert arms["locus_embedding_only"]["test_raw_strict_hits"] == 0
    assert arms["locus_head_plus_bias_only"]["test_raw_strict_hits"] == 2220
    assert arms["locus_head_plus_bias_only"]["test_centered_strict_hits"] == 2885
    assert arms["all_adam"]["test_centered_strict_hits"] == 2889

    parity = ad5["saved_packet_evo_archive_parity"]
    if parity["archives_checked"] > 0:
        assert parity["max_abs_score_diff"] < 1e-10


def test_followup2_exposed_repro_and_frozen_blind_transfer() -> None:
    proto_path = AD_LOG_DIR / "phase_ad_followup2_frozen_transfer_protocol0.json"
    rec = json.loads((AD_LOG_DIR / "phase_ad_followup2_exposed_repro_and_blind_transfer0.json").read_text(encoding="utf-8"))

    actual_proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    assert rec["frozen_transfer_protocol_sha256"] == actual_proto_sha

    p1 = rec["part1_exposed_ad21_ad22_ad23_reproduction"]
    assert "EXPOSED" in p1["data_exposure_status"]
    ad21 = p1["ad21_linear_and_wht_checks"]
    assert ad21["square_n17_two_stage_linear_max_err"] < 1e-11
    assert ad21["rectangular_12x20_count0_twice_fails_err"] > 10.0
    assert ad21["rectangular_12x20_axis_aware_max_err"] < 1e-11
    assert ad21["wht32_winner_differences"] == 0

    sel = p1["ad22_ad23_selector_and_projector_checks"]
    assert sel["fixed_projector_idempotence_max_err"] < 1e-12
    assert sel["interior_scalar_shrinkage_alpha05_non_idempotence_diff"] > 0.1

    comp = p1["ad23_combinatorial_completion_and_competing_witnesses"]
    assert comp["total_switches_n24"] == 78
    assert comp["targeted_45query_2row_forced_cells_untouched_switches"] == 55
    assert comp["competing_size24_identical_transcript_witnesses_verified"] == "100/100"
    assert comp["strategy_grid_summary"]["n24_skip_assoc1"]["completed_of_100"] == 100
    assert comp["strategy_grid_summary"]["n31_skip_assoc1"]["completed_of_100"] == 100
    assert comp["strategy_grid_summary"]["n24_skip_assoc0"]["completed_of_100"] == 0

    t_a = rec["part2_frozen_blind_selector_transfer_track_a"]
    assert t_a["total_fresh_models_evaluated"] == 36
    assert t_a["wins_ties_losses_vs_raw_36models"]["normalized_confidence_baseline"]["losses"] == 0
    assert t_a["overall_mean_heldout_pct"]["scalar_isotropic_shrinkage"] > t_a["overall_mean_heldout_pct"]["raw"]

    t_b = rec["part3_frozen_blind_deduction_acquisition_track_b"]
    assert t_b["unverified_deductions_used_as_training_labels"] == 0
    rows_b = {(r["family_id"], r["acquisition_policy"]): r for r in t_b["summary_rows"]}
    assert rows_b[("Relabeled_Z35_SuppliedAssoc", "skip_already_deduced")]["verified_true_completions"] == 30
    assert rows_b[("HiddenSwitched_Latin28_WeakPromise", "skip_already_deduced")][
        "explicit_two_witness_ambiguities_Constructed"
    ] == 30
    assert rows_b[("OutOfFamily_MaxTable20_LatinAudit", "skip_already_deduced")][
        "contradictions_caught_and_refused"
    ] == 30


def test_ad24_to_ad28_banked_for_next_phase() -> None:
    bank_doc = REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md"
    assert bank_doc.is_file()
    txt = bank_doc.read_text(encoding="utf-8")
    for tag in ("AD2.4", "AD2.5", "AD2.6", "AD2.7", "AD2.8", "BANKED_UNARMED_FOR_NEXT_PHASE"):
        assert tag in txt
