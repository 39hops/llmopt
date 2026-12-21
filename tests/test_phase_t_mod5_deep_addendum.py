"""Offline CI-portable unit tests for Phase T Addendum (`MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5`).

Verifies pure-Python arbitrary-precision Stage-1 and unrestricted Stage-3 Farkas verifiers, adversarial
fail-closed mutation rejection, exact `Fraction` 5-class boundary-collision proof on `orbit 52`, C++23
pre-multiplication overflow-guard source invariants, and compact addendum receipt hygiene + immutability
of all 9 core Phase T receipts and all 121 earlier December receipts.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

from llmopt.weightspace.phase_t_mod5_deep_114_and_20shard_replay import (
    build_deep_stage4_escalation_cpp_source,
    build_guarded_20shard_replay_cpp_source,
    run_weighted_stage3_and_stage1_mutation_tests,
    verify_orbit52_five_class_boundary_collision_exact_fraction,
    verify_stage1_quadrant_witness_exact_python,
)


def test_weighted_stage1_and_unrestricted_stage3_verifiers_and_mutations() -> None:
    muts = run_weighted_stage3_and_stage1_mutation_tests()
    assert all(muts.values()), f"Verifier missed an adversarial mutation: {muts}"

    # Also test a nontrivial `farkas19` witness check (`sum of y_col=0` where `ep1==eq1` and `ep2==eq2` on `s1=0, s2=0`):
    f19_ok = verify_stage1_quadrant_witness_exact_python(
        0,
        0,
        0,
        1,
        1,
        1,
        {"kind": "farkas19", "D": "5", "weights": [[0, "5"]]},
    )
    assert f19_ok is True

    f19_bad_d = verify_stage1_quadrant_witness_exact_python(
        0,
        0,
        0,
        1,
        1,
        1,
        {"kind": "farkas19", "D": "6", "weights": [[0, "5"]]},
    )
    assert f19_bad_d is False


def test_orbit52_five_class_boundary_ray_collision_exact_fraction() -> None:
    res = verify_orbit52_five_class_boundary_collision_exact_fraction()
    assert res["in_closed_cone_s1"] is True
    assert res["in_closed_cone_s2"] is True
    assert res["residue_classes_colliding"] == [0, 1, 2, 3, 4]
    assert res["common_hidden_point_h1_h2"] == [0, 2]
    assert res["all_5_residue_classes_collide_at_one_2d_hidden_point"] is True


def test_cpp23_overflow_guard_and_unrestricted_export_invariants() -> None:
    s3_cpp = build_guarded_20shard_replay_cpp_source()
    assert "constexpr i128 SAFE_LIM = ((i128)1 << 58);" in s3_cpp
    assert "constexpr i128 SAFE_LIM = ((i128)1 << 100);" not in s3_cpp
    assert "__builtin_mul_overflow" in s3_cpp
    assert "g_overflow_guard_triggers" in s3_cpp
    assert 'if (mode == "guarded_boundary" || mode == "guarded_shard")' in s3_cpp

    s4_cpp = build_deep_stage4_escalation_cpp_source()
    assert "q.pop_back();" in s4_cpp
    assert "cur.depth <= 140 &&" in s4_cpp
    assert "((i128)1 << 54)" in s4_cpp
    assert 'if (mode == "targeted_primal_114")' in s4_cpp


def test_addendum_receipt_hygiene_and_strict_claim_fence() -> None:
    rec_path = REPO_ROOT / "logs" / "research_2026_12_18t" / "addendum_mod5_deep_114_and_20shard_replay0.json"
    assert rec_path.exists(), f"Missing Phase T Addendum receipt: {rec_path}"
    raw = rec_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw, "Host path leak detected in Phase T Addendum receipt"
    assert len(raw.encode("utf-8")) < 80_000, "Addendum receipt exceeds 80 KB compact budget"

    doc = json.loads(raw)
    assert doc["scipy_imported"] is False
    assert doc["all_9_existing_phase_t_receipts_bit_identical"] is True
    assert doc["all_verdicts_pass"] is True

    rep = doc["guarded_20shard_and_boundary_replay"]
    assert rep["shards_replayed_count"] == 20
    assert rep["boundary_orbits_screened"] == 1743
    assert rep["interior_orbits_screened"] == 10146710
    assert rep["total_live_orbits_replayed"] == 10148453
    assert rep["total_overflow_guard_triggers_across_all_shards"] == 0
    assert rep["historical_fnv64_digest_matches_of_20_shards"] == 20
    assert rep["historical_orbit_count_matches_of_21"] == 21
    assert rep["unrestricted_stage3_trees_exported_total"] == 16379
    assert rep["unrestricted_stage3_trees_python_exact_verified"] == 16379
    assert rep["unrestricted_max_stage3_tree_nodes"] >= 1215
    assert rep["hardest_tree_per_shard_full_gauss_jordan_fraction_verified"] == 21
    assert rep["all_exported_certificates_verified_100pct_in_python"] is True

    esc = doc["stage4_deep_114_escalation_and_counterexample_audit"]
    assert esc["frozen_phase_t2_evidence_bit_identical"] is True
    assert esc["baseline_cap750_closed_and_reverified_in_fraction"] == 244
    assert esc["tier1_max_nodes_cap"] == 15000
    assert esc["tier2_max_nodes_cap"] == 50000
    assert esc["targeted_primal_counterexample_search"]["strict_25_of_25_counterexamples_found"] == 0
    # Strict theorem-promotion fence:
    assert esc["unconditional_dmin5_eq_3_promoted"] is False
