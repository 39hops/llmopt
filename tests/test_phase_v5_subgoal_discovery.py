"""Unit tests for Phase V5: Bounded 2-Stage Subgoal Synthesis, Superpermutations & Graph Deck Ambiguity."""

from __future__ import annotations

import numpy as np

from llmopt.weightspace.phase_u4_grammar_induction_and_plateau_routing import (
    SchemaInstanceProgram,
    execute_schema_program_bounded,
)
from llmopt.weightspace.phase_v5_subgoal_discovery import (
    independent_superpermutation_coverage_enumerator,
    invert_single_schema_stage_exact_int,
    run_graph_deck_reconstruction_control,
    synthesize_recursive_superpermutation,
)


def test_exact_integer_backwards_subgoal_inversion() -> None:
    x = np.array([3, -2, 5, 1, -4, 7, 2, -1], dtype=np.int64)
    for st in (
        ("BFLY_2X2", "halves", (1, 2, 1, -1)),
        ("SHARED_LET_3OP", "even_odd", (1, -1, 2, 1)),
        ("DYADIC_CASCADE", "halves", (-1, 2)),
    ):
        y, _ = execute_schema_program_bounded(SchemaInstanceProgram((st,)), x)
        assert y is not None
        x_rec = invert_single_schema_stage_exact_int(y, st)
        assert x_rec is not None and np.array_equal(x_rec, x)

    # Perturb y by +1 on one entry when |det| == 3 (`1*(-1) - 2*1 = -3`) -> backwards divisibility must prune!
    st_det3 = ("BFLY_2X2", "halves", (1, 2, 1, -1))
    y3, _ = execute_schema_program_bounded(SchemaInstanceProgram((st_det3,)), x)
    assert y3 is not None
    y3_bad = y3.copy()
    y3_bad[0] += 1
    assert invert_single_schema_stage_exact_int(y3_bad, st_det3) is None


def test_superpermutation_and_graph_deck_ambiguity_controls() -> None:
    s4 = synthesize_recursive_superpermutation(4)
    assert len(s4) == 33
    chk4 = independent_superpermutation_coverage_enumerator(s4, 4)
    assert chk4["is_valid_superpermutation_cover"] is True
    assert chk4["covered_permutations_count"] == 24
    assert independent_superpermutation_coverage_enumerator(s4[:-1], 4)["is_valid_superpermutation_cover"] is False

    g_res = run_graph_deck_reconstruction_control()
    assert g_res["n2_nonreconstructible_complete_deck_witness"]["status"] == "AMBIGUOUS_MULTIPLE_NONISOMORPHIC_SOLUTIONS"
    assert len(g_res["n2_nonreconstructible_complete_deck_witness"]["witnesses"]) == 2
    assert g_res["exhaustive_full_decks_n3_n4_n5"]["n_5"]["uniquely_reconstructed_from_shuffled_decks"] == 34
    assert g_res["ambiguous_partial_deck_n4_two_P3_cards"]["matching_nonisomorphic_count"] >= 2
    assert g_res["impossible_corrupted_deck_n4_rejected"]["status"] == "INCONSISTENT_NO_GRAPH_EXISTS"
