"""Durable tests for Phase V9: Checkable Proof Map, Standalone Second Checker, Literature Patterns & Self-Discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from llmopt.lab import locator as L
from llmopt.weightspace.phase_v9_checkable_proof_map import (
    _load_or_build_v4_507375_certificate_pair,
    compress_v4_certificate_family_all_five_modes,
    emit_lean_phase_v_suite,
    run_controlled_literature_pattern_tests,
    run_heldout_self_discovery_lemma_benchmark,
    run_second_checker_mutations_and_worked_example,
    verify_core_five_proof_nodes_with_axiom_and_exact_math,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_mod5_root() -> Path:
    rel_manifest = Path("logs/mod5_exhaustive_2026_12_18s/manifest.json")
    if (REPO_ROOT / rel_manifest).exists():
        return REPO_ROOT
    try:
        main_root = L.worktree("main")
    except RuntimeError:
        main_root = REPO_ROOT
    if (main_root / rel_manifest).exists():
        return main_root
    pytest.skip(f"Machine-local prerequisite absent: {rel_manifest}")


def test_phase_v9_core_nodes_compression_second_checker_and_self_discovery() -> None:
    rel_manifest = Path("logs/mod5_exhaustive_2026_12_18s/manifest.json")
    if not (REPO_ROOT / rel_manifest).exists():
        pytest.skip(f"Machine-local prerequisite absent in this checkout: {rel_manifest}")
    data_root = REPO_ROOT
    core = verify_core_five_proof_nodes_with_axiom_and_exact_math(data_root)
    assert core["core_nodes_verified"] == 5
    assert core["v0_partition_358_of_68000_ok"] is True
    assert core["v1_paley12_gram_and_axiom_transpose_ok"] is True
    assert core["v6_inverse_interval_guard_ok"] is True
    assert core["v7_gradient_l2_exponent_minus_quarter_ok"] is True
    assert core["v7_rotating_fake_curl_refutation_ok"] is True

    donor_doc, target_doc = _load_or_build_v4_507375_certificate_pair(data_root)
    comp = compress_v4_certificate_family_all_five_modes(donor_doc, target_doc)
    assert comp["five_mode_comparison"]["2_identical_subtree_reuse"]["multiplicity_preserved"] is True
    assert (
        comp["five_mode_comparison"]["3_canonical_symmetry_transport"]["required_chambers_covered"]
        == comp["total_required_chambers"]
    )
    assert (
        comp["five_mode_comparison"]["3_canonical_symmetry_transport"]["required_leaf_cases_covered"]
        == comp["mode3_transported_total_leaf_cases"]
    )
    assert comp["five_mode_comparison"]["5_hand_written_summary"]["is_lossless_executable_proof"] is False

    sec = run_second_checker_mutations_and_worked_example(target_doc, comp)
    assert sec["clean_bundle_verified"] is True
    assert sec["uncovered_obligations"] == 0
    assert sec["negative_mutations_9_of_9_rejected"] is True
    assert sec["valid_equivalent_rewrites_3_of_3_passed"] is True

    lit = run_controlled_literature_pattern_tests()
    assert lit["external_literature_implies_llmopt_claim"] is False
    assert lit["whitehead_minimal_counterexample_pattern"]["irreducible_minimality_4_of_4_verified"] is True
    assert lit["banks_vs_kerr_presentation_comparison"]["exact_four_region_max_separated_pairs_of_100"] == 90

    sd = run_heldout_self_discovery_lemma_benchmark()
    assert sd["arms_on_sealed_heldout_16"]["2_proposer_induced_lemma_library"]["smuggled_assumptions_count"] == 0
    assert sd["arms_on_sealed_heldout_16"]["2_proposer_induced_lemma_library"]["heldout_equivalent_proved_of_10"] == 10
    assert sd["arms_on_sealed_heldout_16"]["2_proposer_induced_lemma_library"]["heldout_malformed_rejected_of_6"] == 6

    lean_src, specs = emit_lean_phase_v_suite()
    assert len(specs) == 10
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
