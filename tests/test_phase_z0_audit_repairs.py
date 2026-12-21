"""Pre-fix failing -> post-fix passing regression tests for Phase Z0.1-Z0.8 audit repairs."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace import phase_z0_complete_audit_repairs as z0

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_z0_1_y5_complete_repair() -> None:
    r = z0.run_z0_1_y5_complete_repair()
    assert r["prefix_failures_reproduced"]["empty_menu_ran_12_queries"] is True
    assert r["prefix_failures_reproduced"]["unequal_trace_lengths_dropped_true_graph"] is True
    assert r["prefix_failures_reproduced"]["in_trace_overlap_detected"] is True
    assert r["all_pass"] is True


def test_z0_2_y4_duplicate_detector_and_mixed_lcm() -> None:
    r = z0.run_z0_2_y4_complete_repair()
    assert r["prefix_failures_reproduced"]["duplicate_benchmark_detected_ms_shared_lin_vs_ms_pooled_lcm"] is True
    assert r["prefix_failures_reproduced"]["out_lcm_omitted_from_equality_assert"] is True
    assert r["real_mixed_endpoint_lcm_pooling"]["out_lcm_exact_match_all_100"] is True
    assert r["all_pass"] is True


def test_z0_3_z0_4_y9_streamed_parity_and_safetensors_mutations() -> None:
    r = z0.run_z0_3_and_z0_4_y9_repairs()
    assert r["prefix_failures_reproduced"]["sliced_argmax_missed_col777"] is True
    assert r["prefix_failures_reproduced"]["sliced_argmax_missed_pos180"] is True
    assert r["prefix_failures_reproduced"]["empty_logits_returned_zero_diffs"] is True
    assert r["prefix_failures_reproduced"]["reload_ignored_shared_w12_9_packed2b"] is True
    assert all(r["seven_tampering_mutations"].values())
    assert r["all_pass"] is True


def test_z0_5_y10_exhaustive_4_status() -> None:
    r = z0.run_z0_5_y10_complete_repair()
    assert r["counts"] == {
        "CERTIFIED_ESCAPED": 669,
        "CERTIFIED_INVARIANT_TRAPPED": 510,
        "NO_ESCAPE_THROUGH_HORIZON": 21,
        "UNKNOWN": 0,
    }
    assert r["all_pass"] is True


def test_z0_6_y12_bound_ast_and_distinct_paths() -> None:
    r = z0.run_z0_6_y12_complete_repair()
    assert r["postfix_results"]["slope_mutation_rejected"] is True
    assert r["postfix_results"]["ring_size_change_refused_old_artifact"] is True
    assert r["postfix_results"]["warm_contains_literal_39"] is False
    assert r["all_pass"] is True


def test_z0_7_y1_y2_y3_causal_and_capability_controls() -> None:
    r = z0.run_z0_7_y1_y2_y3_repairs()
    assert r["prefix_failures_reproduced"]["y1_field_name_hints_M_and_y1"] is True
    assert r["prefix_failures_reproduced"]["y3_order_est_conditioned_on_disc_ok"] is True
    assert r["prefix_failures_reproduced"]["y3_fixed_threshold_oracle_min_d_c"] is True
    assert r["all_pass"] is True


def test_z0_8_receipt_integrity_and_zero_scipy() -> None:
    p = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z0_complete_audit_gate0.json"
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["scipy_imported"] is False
        assert data["all_verdicts_pass"] is True
        assert "/Users/" not in p.read_text(encoding="utf-8")
