"""Offline unit tests for Phase U3 (`MOD5-101-ORBIT-BOTTLENECK-AND-HCONE-ACCELERATION-0`)."""

from __future__ import annotations

from fractions import Fraction

from llmopt.weightspace.phase_u3_mod5_bottleneck_and_hcone_acceleration import (
    build_base_cone_matrices_z9,
    verify_hcone_stage4_tree_exact_python,
    verify_strict_mod5_width2_witness_exact_fraction,
)


def test_hcone_z9_base_cone_and_fail_closed_tree_verifier() -> None:
    g_mat, p_mat = build_base_cone_matrices_z9(0b10101)
    assert len(g_mat) == 25 and len(p_mat) == 25
    # Cell 0 active -> g_mat[0][0] == +1, p_mat[0][0] == 1; cell 1 inactive -> g_mat[1][0] == -1, g_mat[1][5] == -1, p_mat[1] == all 0:
    assert g_mat[0][0] == 1 and p_mat[0][0] == 1
    assert g_mat[1][0] == -1 and g_mat[1][5] == -1 and all(v == 0 for v in p_mat[1])

    # Empty or malformed H-cone trees MUST fail closed:
    assert verify_hcone_stage4_tree_exact_python(1, 1, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [])["verified"] is False
    bad_split = [{"kind": "split", "side": 1, "d": [0] * 9, "left": 0, "right": 0}]
    assert verify_hcone_stage4_tree_exact_python(1, 1, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4], bad_split)["verified"] is False


def test_strict_width2_witness_verifier_rejects_ties() -> None:
    z5 = [Fraction(0)] * 5
    rep = verify_strict_mod5_width2_witness_exact_fraction(z5, z5, z5, z5, z5, z5, z5)
    assert rep["valid_25_of_25"] is False
    assert rep["strict_cells_solved"] == 0
