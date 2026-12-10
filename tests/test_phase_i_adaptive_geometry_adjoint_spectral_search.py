"""Unit and receipt-integrity tests for Phase I (`§§2–14`):
  - Foundations P–S & 10/10 Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`) theorems
  - `ADAPTIVE-REPRESENTATION-GEOMETRY-0`, `SPARSE-REPRESENTATION-SUPERPOSITION-0`, `MULTIVIEW-MATHEMATICAL-DISCOVERY-0`
  - `BIDIRECTIONAL-MATH-SEARCH-0` & `TANGENT-ADJOINT-DUALITY-0`
  - `COMPLEX-TIME-OPERATOR-0`, `SHARED-SPECTRAL-CALCULUS-0`, `IMAGINARY-TIME-PROJECTION-0`, `GRADIENT-FLOW-SPECTRAL-0`
  - `GROKKING-DISCOVERY-RETENTION-0`, `REPRESENTATION-ENERGY-LANDSCAPE-0`, `LANGUAGE-REPRESENTATION-BRIDGE-1`
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from llmopt.weightspace.adaptive_geometry_and_superposition import (
    compute_9diag_structural_fingerprint,
    verify_coifman_wickerhauser_dp_vs_exhaustive_n16,
)
from llmopt.weightspace.bidirectional_search_and_adjoint import (
    build_12_bidirectional_rewrite_tasks,
    compare_checkpointed_adjoint_vs_naive_backward_inversion,
    run_single_bidirectional_search_arm,
    verify_double_pendulum_pairing_conservation,
)
from llmopt.weightspace.grokking_landscape_and_lang import (
    run_direct_f17_algebraic_discovery,
    run_representation_energy_landscape_study,
    verify_analytic_minimum_expression_mod17,
)
from llmopt.weightspace.lean_adaptive_adjoint_spectral import (
    emit_lean_adaptive_adjoint_spectral_suite,
)
from llmopt.weightspace.spectral_evolution_and_complex_time import (
    run_complex_time_operator_and_singularity_study,
    run_shared_spectral_calculus_study,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_10i"


def test_lean_phase_i_emission_invariants() -> None:
    src, specs = emit_lean_adaptive_adjoint_spectral_suite()
    assert len(specs) == 10
    assert "sorry" not in src
    assert "native_decide" not in src
    for s in specs:
        assert f"theorem {s.theorem_name}" in src
        assert f"#print axioms {s.theorem_name}" in src


def test_coifman_wickerhauser_best_basis_exact_677_cuts_and_9diag() -> None:
    cw = verify_coifman_wickerhauser_dp_vs_exhaustive_n16()
    assert cw["total_admissible_cuts_enumerated"] == 677
    assert cw["exact_global_optimality_verified"] is True
    assert cw["max_dp_vs_exhaustive_abs_gap"] <= 1e-13
    assert cw["max_orthogonality_and_recon_err"] <= 1e-12

    x = np.linspace(-1.0, 1.0, 64)
    fp_poly = compute_9diag_structural_fingerprint(x, 1.5 * (x**3) - 0.5 * x)
    fp_trig = compute_9diag_structural_fingerprint(x, np.cos(6.0 * np.pi * x))
    assert fp_poly["poly_diff_collapse"] < 1e-10
    assert fp_trig["fourier_concentration"] > 0.85


def test_bidirectional_search_soundness_and_meet_in_middle() -> None:
    tasks = {t.task_id: t for t in build_12_bidirectional_rewrite_tasks()}
    # Unsound negative control sqrt(x^2) =?= x on [-2, 2] MUST be rejected across all arms:
    neg_task = tasks["B02_Unsound_SqrtSq_SignedDomain_NegativeControl"]
    for arm in (
        "Forward_BFS",
        "Backward_Goal_Regression",
        "Bidirectional_MeetInMiddle_BFS",
        "Bidirectional_BestFirst_SharedTT",
    ):
        res = run_single_bidirectional_search_arm(neg_task, arm, max_nodes=220)
        assert res["solved"] is False
        assert res["unsound_false_accept"] is False

    # Depth-6 valid task solved with fewer node visits via Meet-in-the-Middle than Forward BFS:
    deep_task = tasks["B12_Deep_Trig_Conjugate_Composition"]
    r_fwd = run_single_bidirectional_search_arm(deep_task, "Forward_BFS", max_nodes=220)
    r_mim = run_single_bidirectional_search_arm(deep_task, "Bidirectional_MeetInMiddle_BFS", max_nodes=220)
    assert r_fwd["solved"] is True and r_mim["solved"] is True
    assert r_mim["found_path_len"] == deep_task.shortest_depth == 6
    assert r_mim["nodes_visited"] < r_fwd["nodes_visited"]


def test_tangent_adjoint_pairing_and_checkpointed_vs_backward_inversion() -> None:
    dp = verify_double_pendulum_pairing_conservation()
    for row in dp["double_pendulum_regimes"]:
        assert row["discrete_pairing_rel_gap"] < 1e-12
        if "Regular" in row["regime"]:
            assert row["continuous_interp_pairing_rel_gap"] < 1e-4
        else:
            assert row["continuous_interp_pairing_rel_gap"] < 0.20
        assert row["discrete_pairing_rel_gap"] < row["continuous_interp_pairing_rel_gap"]

    cmp_res = compare_checkpointed_adjoint_vs_naive_backward_inversion()
    rows_by_id = {r["case_id"]: r for r in cmp_res["checkpointed_vs_backward_inversion"]}
    for row in rows_by_id.values():
        assert row["sqrtK_checkpointed_grad_rel_err"] < 1e-12
        assert row["memory_reduction_x"] >= 16.0
    assert rows_by_id["Chaotic_DoublePendulum_T16"]["naive_backward_grad_rel_err"] > 1e-5


def test_complex_time_contour_and_shared_spectral_laplace_resolvent() -> None:
    ct = run_complex_time_operator_and_singularity_study()
    ric = ct["riccati_blowup_contour_continuation"]
    assert ric["complex_contour_detour_abs_err"] < 1e-8
    assert ric["aaa_pade_pole_localization_err"] < 1e-10
    assert ric["naive_real_rk4_overflow_or_err"] > 1.0

    sh = run_shared_spectral_calculus_study()
    for row in sh["laplace_resolvent_integral_verification"]:
        assert row["rel_l2_err"] < 1e-12
    rat_m24 = sh["arms_by_m"]["m_24"]["Shared_Rational_Krylov_WOBS"]["per_family_rel_err"]
    assert rat_m24["F3_Shifted_Resolvent_Inv"] < 1e-8
    # Honest oscillatory unitary wave negative-control gap vs real-pole rational basis:
    assert rat_m24["F1_Unitary_Wave_ExpMinusItA"] > 1e-3


def test_grokking_expression_cert_and_diagonal_landscape_no_shortcut() -> None:
    expr = verify_analytic_minimum_expression_mod17()
    assert expr["exact_100pct_relu_circuit_min_width_d"] is not None
    assert expr["exact_100pct_relu_circuit_min_width_d"] <= 12

    f17 = run_direct_f17_algebraic_discovery()
    assert f17["full_289_grid_acc"] == 1.0

    land = run_representation_energy_landscape_study()
    for l_row in land["landscapes"]:
        diag_arm = [a for a in l_row["arm_results"] if a["method"] == "Diagonal_Hamiltonian_ImaginaryTime"][0]
        assert diag_arm["candidate_evals_charged"] == 96
        assert diag_arm["provides_shortcut_over_exhaustive"] is False


def test_phase_i_committed_receipts_integrity_and_zero_host_paths() -> None:
    expected_files = [
        "phase_i_foundations_ps_and_lean_adaptive_adjoint0.json",
        "adaptive_geometry0_superposition0_and_multiview0.json",
        "bidirectional_search0_and_tangent_adjoint0.json",
        "shared_spectral0_complex_time0_and_gradflow0.json",
        "grokking_capacity0_landscape0_and_lang_bridge1.json",
    ]
    bad_u = "/" + "Users/"
    bad_v = "/" + "Volumes/"
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, "
                "llmopt.weightspace.lean_adaptive_adjoint_spectral, "
                "llmopt.weightspace.adaptive_geometry_and_superposition, "
                "llmopt.weightspace.bidirectional_search_and_adjoint, "
                "llmopt.weightspace.spectral_evolution_and_complex_time, "
                "llmopt.weightspace.grokking_landscape_and_lang; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        check=True,
    )

    for fname in expected_files:
        fpath = RECEIPT_DIR / fname
        assert fpath.exists(), f"Missing Phase I receipt {fname}"
        raw = fpath.read_text(encoding="utf-8")
        assert bad_u not in raw, f"Host path leaked in {fname}"
        assert bad_v not in raw, f"Volume path leaked in {fname}"
        data = json.loads(raw)
        assert data["scipy_imported"] is False
        assert data["baseline_main_sha"] == "209334d3f4941a49b73706b23a7f093b885892ca"

    lean_rec = json.loads((RECEIPT_DIR / expected_files[0]).read_text(encoding="utf-8"))
    assert lean_rec["lean_verification_suites"]["total_lean_theorems_verified_across_suites"] == 45
    assert lean_rec["lean_verification_suites"]["lean_adaptive_adjoint_spectral_0"]["only_standard_lean_axioms"] is True

    lang_rec = json.loads((RECEIPT_DIR / expected_files[4]).read_text(encoding="utf-8"))
    lb = lang_rec["language_representation_bridge_1"]
    assert lb["exact_independent_causal_roundtrips"] == lb["total_pairs_tested"] == 30
