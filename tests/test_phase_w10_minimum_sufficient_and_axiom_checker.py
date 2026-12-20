"""Unit and receipt-verification tests for Phase W10 (`Minimum Sufficient Representation & Independent Axiom Checker`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_w10_minimum_sufficient_and_axiom_checker import (
    CHECKER_MANIFEST_VERSION,
    TaskManifestW10,
    run_w10a_question_vs_state_lower_bounds,
    run_w10d_mathematical_reasoning_methods,
    verify_manifest_obligation_primary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w10a_pigeonhole_lower_bounds_and_late_revealed_query() -> None:
    res = run_w10a_question_vs_state_lower_bounds()
    assert res["state_space_bits"] == 11
    by_name = {r["query_name"]: r for r in res["per_query_lower_bounds"]}
    assert by_name["1_sign"]["proved_min_code_bits"] == 1
    assert by_name["6_entire_state_t3"]["proved_min_code_bits"] == 11
    assert res["question_revealed_after_5bit_compression"]["aligned_late_query_100pct_recoverable"] is True
    assert res["question_revealed_after_5bit_compression"]["orthogonal_late_query_r_collisions"] > 0


def test_w10b_wrong_task_and_nl_scoping_and_w10d_methods() -> None:
    m1 = TaskManifestW10(
        CHECKER_MANIFEST_VERSION, "T1", "exact_linear_system", {"field": "Q"},
        {"A": [[2, 0], [0, 3]], "b": [4, 9]}, {"require_unique": True},
    )
    w1 = {"bound_task_id": "T1", "bound_manifest_sha256": m1.digest(), "x": [2, 3], "uniqueness_pivot_rows": [0, 1]}
    assert verify_manifest_obligation_primary(m1, w1)["status"] == "VERIFIED"

    m2 = TaskManifestW10(
        CHECKER_MANIFEST_VERSION, "T2", "exact_linear_system", {"field": "Q"},
        {"A": [[2, 0], [0, 3]], "b": [4, 9]}, {"require_unique": True},
    )
    # Valid witness for T1 submitted to T2 MUST fail closed!
    assert verify_manifest_obligation_primary(m2, w1)["status"] == "REJECTED"

    d_res = run_w10d_mathematical_reasoning_methods()
    assert d_res["random_chain_observable_shift"]["primes_hit_sum_equals_exact_1"] is True
    assert d_res["shared_large_term_cancellation"]["precision_gain_orders_of_magnitude"] > 10.0

    w10_receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w10_minimum_sufficient_and_axiom_checker0.json"
    if w10_receipt.exists():
        doc = json.loads(w10_receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
