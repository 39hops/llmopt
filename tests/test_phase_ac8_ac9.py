"""Tests for Phase AC8 & AC9 discovery loop, per-term ablations, and latent coordinates."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac8_ac9_discovery_loop_and_latent_coordinates0.json"


def test_ac8_ac9_receipt_integrity() -> None:
    assert RECEIPT_PATH.exists(), "Run phase_ac8_ac9_discovery_loop_and_latent_coordinates.py first"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    # AC8: 4 distinct cohorts reconstructed with exact denominators
    cohorts = {c["cohort_id"]: c for c in r["ac8_discovery_loop"]["cohorts"]}
    assert cohorts["W_ECA_RING_338"]["failure_count"] == 338
    assert cohorts["W_ECA_RING_338"]["total_denominator"] == 512
    assert cohorts["W_INDEFINITE_FORECAST_80"]["repaired_indefinite_count"] == 80
    assert cohorts["Y5_Z3_GRAPH_5V_197"]["total_denominator"] == 197
    assert cohorts["Z2_Z4_RESIDUAL_6V_14"]["residual_failure_count"] == 14
    assert cohorts["Z2_Z4_RESIDUAL_6V_14"]["verified_weak_l0_collisions"] == 14

    # AC8: Bit-parallel parity + invention vs selection separation + non-equal-division per-term ablation
    assert r["ac8_discovery_loop"]["bitparallel_vs_sparse_2048_steps"]["exact_output_parity"] is True
    inv = r["ac8_discovery_loop"]["invention_vs_selection_on_residual_14"]
    assert inv["invented_operator_family_coverage"] == "14/14"
    assert len(r["ac8_discovery_loop"]["seven_arm_comparison"]) == 7
    assert len(r["ac8_discovery_loop"]["per_term_support_and_overlap_ablation"]) >= 3

    # AC9: Unbiased degree-3 polynomial recovered without x^3 - x - 1 privilege; non-normal warning verified
    poly = r["ac9_coordinates_and_latent_reasoning"]["unbiased_polynomial_discovery"]
    assert poly["recovered_without_template_privilege"]["degree"] == 3
    nn = r["ac9_coordinates_and_latent_reasoning"]["nonnormal_amplification_and_challenges"]
    assert nn["max_transient_operator_norm_power_1_to_25"] > 10.0
    assert nn["small_one_step_residual_guarantees_stability"] is False

    pert = r["ac9_coordinates_and_latent_reasoning"]["in_subspace_vs_out_of_subspace_perturbation"]
    assert pert["in_subspace_output_rmse_h24"] > 100.0 * (pert["out_of_subspace_output_rmse_h24"] + 1e-12)

    lat = r["ac9_coordinates_and_latent_reasoning"]["continuous_latent_reasoning"]
    arms = {a["arm"]: a for a in lat["arms"]}
    assert arms["continuous_latent_learned_stop_plus_verifier"]["verified_exact"] == "64/64"
