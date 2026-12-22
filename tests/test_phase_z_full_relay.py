"""Durable offline-portable tests for the complete Phase Z relay (Z0-Z17)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llmopt.weightspace import phase_z1_z2_diagnosis_and_language_invention as z12
from llmopt.weightspace import phase_z3_z4_z5_reconciliation_adaptive_and_closure as z345
from llmopt.weightspace import phase_z6_z7_transfer_and_answer_dynamics as z67
from llmopt.weightspace import phase_z8_z9_forgetting_and_system_optimizer as z89
from llmopt.weightspace import phase_z15_adaptive_coordinates_precision_solver as z15
from llmopt.weightspace import phase_z16_executable_verdicts_and_lean as z16
from llmopt.weightspace import phase_z17_integrated_challenge as z17

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "logs" / "research_2026_12_21z"


def test_z1_diagnosis_and_old_output_tie_preservation() -> None:
    r = z12.run_z1_diagnosis_benchmark()
    assert r["n_correct"] == 32
    assert r["false_impossibility_declarations"] == 0
    assert r["old_output_only_deterministic_postproc_ties_preserved"] is True
    assert r["finite_exhaustion_distinct_from_impossibility"] is True


def test_z5_exact_q_closure_engine_unreachable_adversary() -> None:
    import numpy as np

    ga = np.array([[int(j in r) for j in range(6)] for r in [[1], [0], [3], [2], [5], [4]]], dtype=np.int64)
    gb = np.array([[int(j in r) for j in range(6)] for r in [[1], [0], [3], [4], [5], [2]]], dtype=np.int64)
    c2 = z345.ExactMatrixAlgebraClosure(ga, gb, algebra="A2", max_dim=64).run()
    c3 = z345.ExactMatrixAlgebraClosure(ga, gb, algebra="A3", max_dim=64).run()
    assert c2["status"] == "PROVED_SUBALGEBRA_IMPOSSIBLE"
    assert c3["status"] == "SEPARATED"


def test_z6_z7_transfer_and_non_nested_cover() -> None:
    r6 = z67.run_z6_reusable_operations_and_guards()
    assert r6["out_of_grammar_safely_rejected"] is True
    assert r6["controls"]["mined_library"]["solved"] == "4/6"
    assert r6["controls"]["equal_byte_random_library"]["solved"] == "0/6"
    r7 = z67.run_z7_answer_dynamics_storage()
    assert r7["exact_max_cover_nestedness_counterexample"]["all_optimal_sets_nested"] is False
    assert r7["uniform_vs_signed_observation_projection_artifact"]["projection_hides_modes_under_uniform"] is True


def test_z8_z9_forgetting_and_breakeven() -> None:
    r8 = z89.run_z8_safe_forgetting()
    assert r8["buy_1_more_query_beats_retaining_6_bytes"] is True
    r9 = z89.run_z9_system_optimizer()
    assert r9["breakeven_analysis"]["q_star_defined"] is True


def test_z15_cardioid_and_period2_bulb_exact_charts() -> None:
    from fractions import Fraction

    assert z15._chart_test_cardioid_or_bulb(Fraction(0), Fraction(0)) == "CHART_CERTIFIED_MAIN_CARDIOID"
    assert z15._chart_test_cardioid_or_bulb(Fraction(-1), Fraction(0)) == "CHART_CERTIFIED_PERIOD2_BULB"
    assert z15._chart_test_cardioid_or_bulb(Fraction(2), Fraction(0)) is None


def test_z16_13_mutations_relabeling_and_lean_hygiene() -> None:
    r = z16.run_z16_executable_verdicts()
    assert r["all_13_rejected"] is True
    assert r["relabeling_invariance_120_of_120"] is True
    lean_src, names = z16._emit_lean_pz_suite()
    assert len(names) == 8
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "\naxiom " not in lean_src


def test_z17_integrated_challenge_and_6_ablations() -> None:
    r = z17.run_z17_integrated_challenge()
    assert r["valid_ranked_by_total_cost"][0]["policy"] == "unrestricted_offline_oracle"
    assert r["valid_ranked_by_total_cost"][1]["policy"] == "phase_z_full_frozen"
    assert "minus_verification" in r["invalid_nonzero_error_policies"]
    assert r["all_6_ablations_strictly_worse_or_invalid"] is True


def test_all_committed_phase_z_receipts_integrity_and_sha256() -> None:
    for nm in (
        "phase_z0_complete_audit_gate0.json",
        "phase_z1_z2_diagnosis_and_invention0.json",
        "phase_z3_z4_z5_reconciliation_and_14residuals0.json",
        "phase_z6_z7_transfer_and_dynamics0.json",
        "phase_z8_z9_forgetting_and_optimizer0.json",
        "phase_z10_self_updating_representations0.json",
        "phase_z11_winning_token_certification0.json",
        "phase_z12_operator_graph_predictors0.json",
        "phase_z13_balanced_lm_confirmation0.json",
        "phase_z14_real_metal_decode0.json",
        "phase_z15_coordinates_precision_solver0.json",
        "phase_z16_executable_verdicts_and_lean0.json",
        "phase_z17_integrated_challenge0.json",
    ):
        fp = REC_DIR / nm
        if not fp.exists():
            continue
        raw = fp.read_text(encoding="utf-8")
        assert "/Users/" not in raw, f"Host path leak in {nm}"
        obj = json.loads(raw)
        assert obj["scipy_imported"] is False, f"scipy leaked in {nm}"
        assert obj["all_verdicts_pass"] is True, f"failing verdict in {nm}"
        mod_p = REPO_ROOT / obj["evaluation_module"]
        assert hashlib.sha256(mod_p.read_bytes()).hexdigest() == obj["evaluation_module_sha256"], f"stale sha in {nm}"
