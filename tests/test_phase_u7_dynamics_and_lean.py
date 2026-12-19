"""Offline CI-portable unit tests for Phase U7 & Lean 250 specs (`FRACTAL-DYNAMICS-JOINT-RAP-AND-LEAN-250-0`)."""

from __future__ import annotations

from llmopt.weightspace.phase_u7_fractal_dynamics_rap_and_lean import (
    classify_complex_map_grid,
    emit_lean_phase_u_suite,
    run_u7_joint_rap_adaptive_selector_and_regressions,
)


def test_complex_exp_map_specific_escape_and_lean_u_specs() -> None:
    exp_grid = classify_complex_map_grid("complex_exponential_lambda_exp_z", (0.1, 1.2), (-1.1, 1.1), grid_n=16, max_steps=60)
    assert "inconclusive_fraction" in exp_grid

    rap = run_u7_joint_rap_adaptive_selector_and_regressions()
    reg = rap["locked_regressions"]
    assert reg["misiurewicz_c_minus2_minus_2m100_escape_step"] == 52
    assert reg["misiurewicz_c_minus2_minus_2m1500_escape_step"] == 752
    assert abs(reg["t0_sensitivity_underestimate_factor_x"] - 503.11544221) < 1e-4

    # Uniform binary64-return policies MUST fail the 4 non-dyadic 1e-17 impossible-tolerance cases (solving <= 8/12),
    # whereas Joint (R, A, p) with Exact_Fraction fallback MUST solve 12/12!
    pols = rap["joint_rap_observable_12problem_benchmark"]
    assert pols["2_Fixed_Uniform_Binary64Out_256b"]["certified_solved_of_12"] == 8
    assert pols["5_Joint_RAP_Regional_Plus_ExactFraction_Fallback"]["certified_solved_of_12"] == 12

    lean_src, specs = emit_lean_phase_u_suite()
    assert len(specs) == 10
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
