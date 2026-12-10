"""Unit tests for Phase H (`§§3–14`):
- `llmopt.weightspace.lean_double_pendulum_symmetry`
- `llmopt.weightspace.double_pendulum_regimes`
- `llmopt.weightspace.complex_hamiltonian_and_lie`
- `llmopt.weightspace.fractal_and_regime_router`
and provenance/integrity checks on `logs/research_2026_12_10h/*.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from llmopt.weightspace.complex_hamiltonian_and_lie import (
    barycentric_aaa_fit_and_poles,
    double_pendulum_hamiltonian_complex,
    double_pendulum_lie_taylor_jets,
    double_pendulum_vf_complex,
    evaluate_single_pendulum_analytic_complex_slices,
)
from llmopt.weightspace.double_pendulum_regimes import (
    chebyshev_t,
    double_pendulum_hamiltonian,
    double_pendulum_jacobian,
    double_pendulum_mass_matrix,
    generate_lissajous_chebyshev_2d_nodes,
    integrate_double_pendulum_rk4,
    separatrix_and_stationary_angles,
    zero_gravity_relative_period_quadrature,
)
from llmopt.weightspace.fractal_and_regime_router import (
    poincare_section_solve_p1,
    run_schwarzschild_separatrix_confluence_study,
)
from llmopt.weightspace.lean_double_pendulum_symmetry import (
    emit_lean_double_pendulum_symmetry_suite,
)

ROOT = Path(__file__).resolve().parents[1]


def test_lean_double_pendulum_ast_emission_integrity() -> None:
    src, specs = emit_lean_double_pendulum_symmetry_suite()
    assert len(specs) == 10
    assert "sorry" not in src
    assert "native_decide" not in src
    assert "lean_dp_cert2_h0_frechet_and_zero_gravity_J_conservation" in src
    assert "lean_dp_cert8_complex_mass_singularity_locus" in src
    assert "lean_dp_cert10_complex_step_third_order_exact_remainder" in src


def test_double_pendulum_mechanics_quadrature_and_separatrix_rays() -> None:
    m_mat, m_inv, det_d = double_pendulum_mass_matrix(0.4, -0.3)
    assert 1.0 <= det_d <= 2.0
    assert np.allclose(m_mat @ m_inv, np.eye(2), atol=1e-14)

    # Zero-gravity J = p1 + p2 conservation and quadrature period:
    z0 = np.array([0.0, 0.0, 2.0, 1.0], dtype=np.float64)
    e0 = float(double_pendulum_hamiltonian(z0, g=0.0))
    j0 = float(z0[2] + z0[3])
    q_info = zero_gravity_relative_period_quadrature(e0, j0, n_quad=32)
    z1, _ = integrate_double_pendulum_rk4(z0, t_final=float(q_info["period"]), n_steps=1600, g=0.0)
    assert abs((z1[2] + z1[3]) - j0) < 1e-13
    assert abs((z1[0] - z1[1]) - (z0[0] - z0[1])) < 1e-9

    # Separatrix rays at Delta = 0: p2 = 0 (0, 180 deg) and p2 = 4*p1 (75.96376, 255.96376 deg)
    rays = separatrix_and_stationary_angles(0.0, 0.0)
    assert rays["separatrix_ray_angles_deg"] == [0.0, 75.96376, 180.0, 255.96376]
    assert rays["stationary_arm1_dq1_zero_angles_deg"] == [45.0, 225.0]


def test_spatial_parity_vs_time_reversal_and_lissajous() -> None:
    z = np.array([0.5, -0.7, 1.3, -0.9], dtype=np.float64)
    p_pos, _ = integrate_double_pendulum_rk4(z, t_final=0.8, n_steps=200, g=1.0)
    p_neg, _ = integrate_double_pendulum_rk4(-z, t_final=0.8, n_steps=200, g=1.0)
    assert np.allclose(p_neg, -p_pos, atol=1e-13)

    t = np.linspace(0.0, 2.0, 64)
    assert float(np.max(np.abs(chebyshev_t(2, np.cos(3.0 * t)) - chebyshev_t(3, np.cos(2.0 * t))))) < 1e-13
    nodes = generate_lissajous_chebyshev_2d_nodes(4, 5)
    assert nodes.shape == (35, 2)


def test_complex_conjugation_complex_step_and_analytic_slices() -> None:
    z_c = np.array([0.6 + 0.02j, -0.3 - 0.01j, 1.1 + 0.08j, -0.5 + 0.04j], dtype=np.complex128)
    vf_c, _ = double_pendulum_vf_complex(z_c, g=1.0)
    vf_conj, _ = double_pendulum_vf_complex(np.conj(z_c), g=1.0)
    assert np.allclose(vf_conj, np.conj(vf_c), atol=1e-15)
    assert abs(np.conj(double_pendulum_hamiltonian_complex(z_c)) - double_pendulum_hamiltonian_complex(np.conj(z_c))) < 1e-15

    # Complex-step vs analytical Jacobian JVP:
    x0 = np.array([0.7, -0.4, 1.2, -0.6], dtype=np.float64)
    v = np.array([0.5, -0.5, 0.5, 0.5], dtype=np.float64)
    h = 1e-10
    jvp_cs = np.imag(double_pendulum_vf_complex(x0 + 1.0j * h * v, g=1.0)[0]) / h
    jvp_an = double_pendulum_jacobian(x0, g=1.0) @ v
    assert np.allclose(jvp_cs, jvp_an, atol=1e-13)

    slices = evaluate_single_pendulum_analytic_complex_slices()
    assert slices["control_A_q_eq_iy_globally_bounded"]["y_max_abs_err"] < 1e-7
    assert slices["control_B_q_eq_pi_plus_iy_finite_time_blowup"]["im_q_arrival_err"] < 1e-6


def test_froissart_filter_lie_jets_poincare_and_schwarzschild() -> None:
    xs = np.linspace(-1.0, 1.0, 81)
    aaa = barycentric_aaa_fit_and_poles(xs, 1.0 / (xs * xs + 0.25), max_m=5, tol=1e-12)
    assert aaa["cleaned_pole_count"] == 2
    assert all(abs(abs(p.imag) - 0.5) < 1e-3 for (p, _) in aaa["cleaned_poles"])

    z0 = np.array([0.4, -0.2, 0.8, -0.3], dtype=np.float64)
    jets = double_pendulum_lie_taylor_jets(z0, order_k=20, g=1.0)["z_jets"]
    z_lie = (0.15 ** np.arange(21, dtype=np.float64)) @ jets
    z_rk, _ = integrate_double_pendulum_rk4(z0, t_final=0.15, n_steps=400, g=1.0)
    assert float(np.linalg.norm(z_lie - z_rk)) < 1e-10

    p1_s, val_s = poincare_section_solve_p1(np.array([0.2]), np.array([0.1]), energy_e=-1.5, g=1.0)
    assert bool(val_s[0])
    assert abs(float(double_pendulum_hamiltonian(np.array([0.0, 0.2, p1_s[0], 0.1]), g=1.0)) - (-1.5)) < 1e-13

    sw = run_schwarzschild_separatrix_confluence_study()
    assert abs(sw["schwarzschild_photon_sphere_null_geodesic"]["b_critical_3sqrt3"] - 3.0 * math.sqrt(3.0)) < 1e-9
    assert sw["schwarzschild_photon_sphere_null_geodesic"]["log_linear_r2"] > 0.999


def test_phase_h_committed_receipts_provenance_and_sanitization() -> None:
    receipt_dir = ROOT / "logs" / "research_2026_12_10h"
    expected = [
        "phase_h_foundations_lo_and_lean_double_pendulum0.json",
        "pendulum_momentum0_lissajous0_and_symmetry_koopman0.json",
        "complex_phasespace0_lyapunov0_poles0_and_lie0.json",
        "fractal_return0_regime_router0_and_schwarzschild0.json",
    ]
    for name in expected:
        p = receipt_dir / name
        assert p.is_file(), f"Missing Phase H receipt {name}"
        raw = p.read_text(encoding="utf-8")
        assert ("/" + "Users/") not in raw
        assert ("/" + "Volumes/") not in raw
        data = json.loads(raw)
        assert data["scipy_imported"] is False
        s_path = ROOT / data["script_relpath"]
        assert hashlib.sha256(s_path.read_bytes()).hexdigest() == data["script_sha256"]
        for m_rel, m_sha in data["module_sha256s"].items():
            assert hashlib.sha256((ROOT / m_rel).read_bytes()).hexdigest() == m_sha

    r_lean = json.loads((receipt_dir / expected[0]).read_text(encoding="utf-8"))
    assert r_lean["lean_verification_suites"]["total_lean_theorems_verified_across_suites"] == 35
    assert r_lean["lean_verification_suites"]["lean_double_pendulum_complex_symmetry_0"]["lean_verified"] is True

    r_rout = json.loads((receipt_dir / expected[3]).read_text(encoding="utf-8"))
    pols = r_rout["section_12_hamiltonian_regime_router"]["policies"]
    assert pols["5_Joint_Regime_Precision_Horizon_Router"]["unused_plan_invocations"] == 0
    assert pols["6_Bounded_TwoTry_Verified_Planner"]["unused_plan_invocations"] == 0
    assert pols["6_Bounded_TwoTry_Verified_Planner"]["contracts_satisfied_of_18"] == 18
