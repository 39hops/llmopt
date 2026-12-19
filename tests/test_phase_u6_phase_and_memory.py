"""Offline unit tests for Phase U6 (`PHASE-COMPOSITION-POWERS-AND-MULTISCALE-MEMORY-0`)."""

from __future__ import annotations

import numpy as np

from llmopt.weightspace.phase_u6_phase_composition_and_multiscale_memory import (
    exact_payne_hanek_mod_2pi,
    run_u6_part1_repeated_rotations_and_controls,
)


def test_payne_hanek_range_reduction_and_commuting_vs_noncommuting_butterflies() -> None:
    th = np.array([0.7, -1.3], dtype=np.float64)
    red = exact_payne_hanek_mod_2pi(th, 10**15)
    assert np.all(np.abs(red) <= np.pi + 1e-12)

    p1 = run_u6_part1_repeated_rotations_and_controls()
    p_vs_n = p1["positives_vs_negatives_at_n17"]
    # Positive commuting families MUST match to < 1e-13:
    assert p_vs_n["positive_shared_eigenbasis_max_err"] < 1e-13
    assert p_vs_n["positive_tied_kronecker_commutator_norm"] < 1e-14
    assert p_vs_n["positive_tied_kronecker_angle_add_max_err"] < 1e-13

    # Negative noncommuting/nonlinear controls MUST fail naive angle addition by O(1):
    assert p_vs_n["negative_indep_butterfly_commutator_norm"] > 0.05
    assert p_vs_n["negative_indep_butterfly_bogus_collapse_err"] > 0.05
    assert p_vs_n["negative_time_varying_noncommuting_bogus_sum_err"] > 0.05
    assert p_vs_n["negative_intervening_nonlinearity_bogus_collapse_err"] > 0.01
