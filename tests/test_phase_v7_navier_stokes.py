"""Unit tests for Phase V7 Flagship B: Self-Similar Navier-Stokes Recurrence & PDE Controls."""

from __future__ import annotations

import math

import numpy as np

from llmopt.weightspace.phase_v7_navier_stokes_recurrence import (
    DealiasedFourierNavierStokes3D,
    run_v7a_1_and_2_recurrence_and_negative_pde_controls,
    taylor_green_3d_exact,
    verify_rescaled_pde_derivation_and_jacobian_scaling,
)


def test_rescaled_navier_stokes_derivation_o3_covariance_and_delta_minus_quarter() -> None:
    res = verify_rescaled_pde_derivation_and_jacobian_scaling()
    assert res["pde_chain_rule_physical_vs_rescaled_max_err"] < 1e-8
    assert res["o3_operator_covariance_max_err"]["proper_rotation_SO3"] < 1e-9
    assert res["o3_operator_covariance_max_err"]["improper_reflection_O3_det_minus1"] < 1e-9
    assert abs(res["s_log4_cycle_factors"]["3d_gradient_l2_norm_factor_measured"] - math.sqrt(2.0)) < 1e-9


def test_rotating_curl_negative_control_rejected_and_axisymmetric_non_identifiable() -> None:
    res = run_v7a_1_and_2_recurrence_and_negative_pde_controls()
    assert res["calibration_single_pair_q0p13"]["frozen_selected_degrees"] == 90
    adv = res["heldout_and_adversarial_recurrence_suite"]
    assert adv["exact_frozen_90deg_heldout_max"] < 1e-12
    assert adv["axisymmetric_status"] == "NON_IDENTIFIABLE_ROTATION_SYMMETRY"

    neg = res["critical_negative_pde_control"]
    exact = 118.0 + (2.4 * math.pi) / math.log(4.0)
    assert abs(neg["measured_curl_z_by_h"][-1] - exact) < 1e-4
    assert neg["unforced_pipeline_verdict"] == "REJECTED_NOT_UNFORCED_NAVIER_STOKES_SOLUTION"
    assert neg["curl_alone_insufficient_boundary_control"]["rejected_by_periodic_projection_check"] is True


def test_dealiased_fourier_3d_taylor_green_exact_decay() -> None:
    slv = DealiasedFourierNavierStokes3D(N=16, nu=0.1, dealias=True)
    u0, _ = taylor_green_3d_exact(0.0, slv.x_grid, nu=0.1)
    uh = slv.project_div_free_hat(np.fft.fftn(u0, axes=(0, 1, 2)))
    for st in range(10):
        uh = slv.step_ifrk4(uh, st * 0.02, 0.02)
    u_num = np.fft.ifftn(uh, axes=(0, 1, 2)).real
    u_ex, _ = taylor_green_3d_exact(0.20, slv.x_grid, nu=0.1)
    assert float(np.max(np.abs(u_num - u_ex))) < 1e-11
    assert slv.diagnostics(uh)["max_abs_divergence"] < 1e-12
