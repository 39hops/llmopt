"""Tests for Phase AC0-AC5 width, skip, bias-free, unequal depth-2, and related tasks."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac1_to_ac5_width_and_biasfree0.json"


def test_ac0_claim_registry_and_conditional_hypothesis_guard() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_width_claim_registry.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["text_defects"] == []
    assert data["registry_errors"] == []
    assert data["legacy_ede73d58_skip_row_rejected"] is True
    assert data["registry_claim_count"] >= 26


def test_ac1_to_ac5_receipt_and_lean_artifacts() -> None:
    assert RECEIPT_PATH.exists(), "Run phase_ac1_to_ac5_width_and_biasfree.py first"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    # AC0
    assert r["ac0_claim_registry"]["text_defects"] == []
    assert r["ac0_claim_registry"]["registry_errors"] == []
    assert r["ac0_claim_registry"]["conditional_hypothesis_unconditional_promotion_rejected"] is True

    # AC1: n=2,3 SAT; n=4 (3/3), n=5 (12/12), n=6 (60/60) UNSAT
    can = r["ac1_direct_skip"]["canonical_consecutive_gap_qflra"]
    assert can["2"]["sat_orders"] == 1 and can["2"]["unsat_orders"] == 0
    assert can["3"]["sat_orders"] == 1 and can["3"]["unsat_orders"] == 0
    assert can["4"]["sat_orders"] == 0 and can["4"]["unsat_orders"] == 3
    assert can["5"]["sat_orders"] == 0 and can["5"]["unsat_orders"] == 12
    assert can["6"]["sat_orders"] == 0 and can["6"]["unsat_orders"] == 60
    assert r["ac1_direct_skip"]["mod3_perturbed_skip_one_lift_violations"] == 0
    assert r["ac1_direct_skip"]["n5_exact_rational_lifts_verified"] == 12

    # AC2: 17 x 3 = 51 cases, 51/51 Z3 UNSAT, 51/51 lifts, separated coverage & sat mutations
    ac2 = r["ac2_biasfree_audit"]
    assert ac2["num_rank_types"] == 17
    assert ac2["num_canonical_label_orders"] == 3
    assert ac2["total_canonical_cases"] == 51
    assert ac2["unquotiented_24_orders_covered"] == 24
    assert ac2["z3_replay_unsat_count"] == 51
    assert ac2["mod3_positive_control"]["solver_result"] == "sat"
    assert ac2["exact_lifts_matched"] == 51
    assert ac2["coverage_mutations"]["omit_one_branch_detected"] is True
    assert ac2["coverage_mutations"]["invert_column_symmetry_breaks_homomorphism"] is True
    assert ac2["satisfiability_mutations"]["corrupt_advantage_sign_detected_count"] >= 40
    assert ac2["satisfiability_mutations"]["restore_free_output_bias_case0_result"] == "sat"
    assert ac2["satisfiability_mutations"]["drop_ratio_tables_case0_result"] == "sat"

    # AC3: open cells preserved unchanged without extrapolation
    by_n = {row["n"]: row for row in r["ac3_biasfree_table"]}
    assert by_n[3]["verified_min_gap"] == 4
    assert "PROVED_MINIMUM_4_LEAN4" in by_n[4]["shared_status"]
    assert "COMPUTER_ASSISTED_MINIMUM_4" in by_n[4]["independent_status"]
    for open_n in (5, 6, 7, 9, 15):
        if by_n[open_n]["exact_int_witness_found"] is None:
            assert by_n[open_n]["independent_status"] == "OPEN_INTERVAL_3_TO_4"

    # AC4 & AC5: Lean modules compiled and Klein-4 width-2 QF_LRA UNSAT
    for mod in ("BiasFree", "SharedFour", "PhaseAC5RelatedTasks"):
        olean = REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean" / f"{mod}.olean"
        assert olean.exists(), f"Missing compiled olean for {mod}"
    assert r["ac5_related_tasks"]["noncyclic_Klein4_Z2xZ2"]["width2_qflra"]["result"] == "unsat"
    assert r["ac5_related_tasks"]["nonabelian_S3_order6"]["witness_min_gap"] == 1479
    assert r["ac5_related_tasks"]["nongroup_Latin5_with_intercalate"]["witness_min_gap"] == 1360
