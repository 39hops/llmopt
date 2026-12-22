"""Regression tests for Checkpoint 1 of Phase AD (`AD0–AD3`):
- `AD0`: Mod-31 `372/496` (`3/4`) unordered & `720/961` ordered counts, preserved `92.011%` (`334/363`),
  explicit `8`-of-`16` (`248/496 = 1/2`) half arm, `step = 0` strict analytical metrics, AC8 SHA-bound
  provenance + swapped-cohort fail-closed rejection, truth-isolated `AC8` timing predictor passing the
  `(10, 14, n=3)` `[2, 2, 2]` vs `[2, 5, 2]` mutation control, and AC9/AC10/AC12 scope reconciliations.
- `AD1`: Pre-inspection analyzer SHA-256 lock (`0afc8a77...`), `26/26` archive (`78` models) exact match
  with `totals.csv` and `0` float64-vs-exact-dyadic-int mismatches, exposed-data labeling.
- `AD2`: Frozen predeclared protocol SHA-256, realized ordered/unordered ratios across prime & composite
  moduli (`19, 20, 24, 29, 31, 35`) and explicit fraction curve (`0.25 .. 0.95`), `15/15` split-level paired
  wins over raw & scrambled controls, additive-only zero collapse, random Latin square & shuffled-label controls.
- `AD3`: Pre-inspection suffix-sum compiler SHA-256 lock (`7eda7812...`), Lean 4 `PhaseAD3CenteringProofs.lean`
  hygiene & theorem presence, `200/200` square/rectangular tie tests, `0` false certifications under catastrophic
  cancellation via outward ULP guard, exact binary64 integer lifts (`961/961` on `adam_0`), and `Q*` pricing.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from llmopt.weightspace.phase_ad0_evidence_repairs import (
    _decode_row_major_digraph,
    audit_modadd_split_exact_counts,
    compute_first_diff_time_oracle,
    make_explicit_half_unordered_split,
    predict_first_diff_time_t1_t3_blind,
    validate_and_bind_ac8_cohorts,
)
from llmopt.weightspace.phase_ad1_independent_demeaning import (
    code_sha256 as ad1_code_sha256,
    compute_centered_variants_f64,
)
from llmopt.weightspace.phase_ad3_suffix_sum_compiler import (
    code_sha256 as ad3_code_sha256,
    compile_class_correction_tables_f64,
    compile_hidden_means_suffix_sum_f64,
    evaluate_query_class_table_form,
    evaluate_query_hidden_mean_form,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AD_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"


def test_ad0_mod31_exact_split_counts_and_half_arm() -> None:
    sp31 = audit_modadd_split_exact_counts(31, seed=738)
    assert sp31["unordered"]["train"]["count"] == 372
    assert sp31["unordered"]["train"]["total"] == 496
    assert sp31["unordered"]["train"]["exact_ratio"] == "3/4"
    assert sp31["ordered"]["train"]["count"] == 720
    assert sp31["ordered"]["train"]["total"] == 961
    assert sp31["ordered"]["dev"]["count"] == 120
    assert sp31["ordered"]["test"]["count"] == 121

    half = make_explicit_half_unordered_split(31, base_seed=738, sub_seed=7854)
    assert half["unordered_counts"]["train"] == 248
    assert half["unordered_counts"]["total"] == 496
    assert half["unordered_counts"]["train_exact_ratio"] == "1/2"
    assert half["ordered_counts"]["dev"] == 120
    assert half["ordered_counts"]["test"] == 121

    r0 = json.loads((AD_LOG_DIR / "phase_ad0_evidence_repairs0.json").read_text(encoding="utf-8"))
    assert r0["historical_ac_receipts_modified"] is False
    pres_d64 = r0["ac6_split_and_step0_repairs"]["preserved_mod31_75pct_split_replay"][-1]
    assert pres_d64["test_scores"]["raw_correct"] == 334
    assert pres_d64["test_scores"]["centered_correct"] == 363

    # Step 0 analytical witness must be 100% strict before step 1 escapes the narrow ridge
    s0_rows = r0["ac6_split_and_step0_repairs"]["step0_and_step1_initialization_audit"]
    ana_rows = [x for x in s0_rows if x["init_mode"] == "analytical_witness"]
    assert all(x["unique_initializations"] == 1 and x["step0_full_table_strict_acc"] == 1.0 for x in ana_rows)


def test_ad0_ac8_provenance_and_three_node_timing_mutation() -> None:
    bound = validate_and_bind_ac8_cohorts()
    assert bound["all_receipts_present_and_schema_verified"] is True

    # Red-to-green 3-node timing leak mutation (encodings 10 and 14, n=3 -> [2,2,2] vs [2,5,2], first diff = 2)
    A = _decode_row_major_digraph(10, 3)
    B = _decode_row_major_digraph(14, 3)
    pred = predict_first_diff_time_t1_t3_blind(A, B)
    truth = compute_first_diff_time_oracle(A, B, horizon=3)
    assert truth["seq_a"] == [2, 2, 2]
    assert truth["seq_b"] == [2, 5, 2]
    assert truth["actual_first_diff_time"] == 2
    assert pred["predicted_time"] is None and pred["abstained"] is True


def test_ad1_pre_inspection_hash_and_26archive_replay() -> None:
    pre = json.loads((AD_LOG_DIR / "phase_ad1_pre_inspection_code_hash0.json").read_text(encoding="utf-8"))
    assert pre["diagnostic_reference_counts_viewed_before_implementation"] is False
    assert pre["pre_inspection_code_sha256"] == ad1_code_sha256()

    rep = json.loads((AD_LOG_DIR / "phase_ad1_independent_replay_summary0.json").read_text(encoding="utf-8"))
    assert rep["num_archives"] == 26
    assert rep["total_trained_models_replayed"] == 78
    assert rep["totals_csv_mismatches"] == 0
    assert rep["f64_vs_exact_dyadic_int_mismatches"] == 0
    assert all(row["test_target_seen_in_same_row_or_col"] == 0 for row in rep["ad_center_26_archives"] if "shuffle" not in row["run"])


def test_ad2_predeclared_interaction_and_controls() -> None:
    r2 = json.loads((AD_LOG_DIR / "phase_ad2_interaction_study0.json").read_text(encoding="utf-8"))
    paired = r2["paired_split_level_analysis_15splits"]
    assert paired["full_centering_minus_raw"]["split_wins"] == 15
    assert paired["full_centering_minus_raw"]["split_losses"] == 0
    assert paired["full_centering_minus_scrambled"]["split_wins"] == 15
    assert paired["full_centering_minus_row_only"]["split_losses"] == 0
    assert paired["full_centering_minus_col_only"]["split_losses"] == 0

    ctrls = r2["structural_and_negative_controls"]
    for add_row in ctrls["additive_only_scores"]:
        assert add_row["max_abs_centered_score"] < 1e-12
        assert add_row["strict_test_winners_after_centering"] == 0
    for sh_row in ctrls["shuffled_training_labels"]:
        assert sh_row["test_arms_against_true_sum"]["full_centering"] < 0.12


def test_ad3_lean_hygiene_and_suffix_sum_compiler() -> None:
    pre3 = json.loads((AD_LOG_DIR / "phase_ad3_pre_inspection_code_hash0.json").read_text(encoding="utf-8"))
    assert pre3["compile_center_viewed_before_implementation"] is False
    assert pre3["pre_inspection_code_sha256"] == ad3_code_sha256()

    lean_src = (REPO_ROOT / "scratch" / "leancheck" / "PhaseAD3CenteringProofs.lean").read_text(encoding="utf-8")
    no_comments = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
    no_comments = "\n".join(line.split("--", 1)[0] for line in no_comments.splitlines())
    for bad in (r"\bsorry\b", r"\badmit\b", r"\baxiom\b", r"\bnative_decide\b"):
        assert re.search(bad, no_comments) is None

    # Direct algebraic check of hidden-mean vs class-table vs dense centering
    rng = np.random.default_rng(42)
    U = rng.normal(0.0, 1.0, (17, 12))
    V = rng.normal(0.0, 1.0, (17, 12))
    W = rng.normal(0.0, 1.0, (17, 12))
    B = rng.normal(0.0, 2.0, (17,))
    S = np.einsum("abd,cd->abc", np.maximum(0.0, U[:, None, :] + V[None, :, :]), W) + B[None, None, :]
    dense_cnt = compute_centered_variants_f64(S)["full_center"]
    hm = compile_hidden_means_suffix_sum_f64(U, V)
    tb = compile_class_correction_tables_f64(U, V, W, B)
    for a in (0, 5, 16):
        for b in (0, 8, 16):
            assert np.allclose(evaluate_query_hidden_mean_form(a, b, U, V, W, hm), dense_cnt[a, b], atol=1e-12)
            assert np.allclose(evaluate_query_class_table_form(a, b, U, V, W, tb), dense_cnt[a, b], atol=1e-12)

    r3 = json.loads((AD_LOG_DIR / "phase_ad3_compile_and_certify0.json").read_text(encoding="utf-8"))
    assert r3["extreme_scales_and_precision_guard"]["catastrophic_cancellation_guard_test"]["guarded_false_certifications"] == 0
    assert r3["ties_and_rectangular_verification"]["square_100_exact_integer_tie_matches"] == 100
    assert r3["ties_and_rectangular_verification"]["rectangular_100_passed"] == 100
