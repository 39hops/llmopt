"""Unit and receipt-integrity tests for Phase J (`§§4–26`):
  - Priority-Zero reconciliations (`WSEQ`, disjoint 3-way routing, `cosh` aliasing, rank-2 ground-state operator),
    Foundations T–W, Consolidated Research Registry, & `10 / 10` new Lean 4 (`v4.33.0-rc2`, `0` `sorry`,
    `0` `native_decide`) theorems (`55 / 55` total)
  - `MODULAR-MINIMUM-WIDTH-0`, `TASK-INDUCED-COMPRESSION-GEOMETRY-0`, `TASK-METRIC-BASIS-QUANTIZATION-0`,
    `QWEN38-ADJOINT-BIT-ALLOC-0`, `SPECTRAL-RESIDUAL-ACCUMULATION-0`, & `GROUP-ADAPTIVE-REPRESENTATION-0`
  - `OBSERVABILITY-ADAPTIVE-KRYLOV-0`, `SENSITIVITY-GUIDED-SHARED-SUBSPACE-0`, & `WOBS-COMPLEX-CONJUGATE-POLES-1`
  - `JEPA-SHARED-GENERATOR-0`, `PLATONIC-REPRESENTATION-ALIGNMENT-0`, `JACOBIAN-SPACE-ALIGNMENT-0`,
    `PROJECTIVE-DYNAMICAL-LIFT-0`, `SINGULARITY-REGULARIZATION-0`, `COMPLEX-TIME-POLE-QUALIFICATION-1`,
    `MONODROMY-MEMORY-0`, & `GALOIS-REPRESENTABILITY-0`
  - `BIDIRECTIONAL-MATH-SEARCH-1`, `BLIND-NEURAL-GENERATOR-EXTRACTION-1`, `SHARED-DAG-BEST-BASIS-0`,
    & `SPARSE-CONTINUOUS-SHIFT-OMP-1`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from llmopt.weightspace.dynamic_search_dag_dp_and_blind_extract import (
    ExprNode,
    _v_x,
    decode_and_eval_blind_generator,
    generate_dynamic_ast_neighbors,
    run_shared_dag_best_basis_study,
    serialize_blind_generator,
)
from llmopt.weightspace.jepa_alignment_and_monodromy import (
    run_monodromy_memory_and_galois_study,
    run_projective_lifts_and_singularity_regularization_study,
)
from llmopt.weightspace.lean_generators_width_jepa_lifts import (
    decode_wseq_predictor,
    emit_lean_phase_j_suite,
    run_cosh_cauchy_fft_aliasing_forensics,
    run_explicit_ground_state_operator_and_gibbs_reachability,
    serialize_wseq_predictor,
)
from llmopt.weightspace.modular_width_and_task_geometry import (
    run_group_adaptive_representation_suite,
    verify_d2_rank1_impossibility_and_p2_witness,
    verify_d3_biased_relu_and_d2_periodic_across_moduli,
)
from llmopt.weightspace.observability_and_complex_wobs import (
    decode_and_execute_wmob_container,
    execute_wmob_in_fresh_cold_subprocess,
    serialize_multifunction_wmob_container,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR = ROOT / "logs" / "research_2026_12_11j"
BASELINE_SHA = "c1b702c273cda8c797ec5d2b09af0bb915e5dab5"


def test_lean_phase_j_emission_invariants() -> None:
    src, specs = emit_lean_phase_j_suite()
    assert len(specs) == 10
    assert "sorry" not in src
    assert "native_decide" not in src
    for s in specs:
        assert f"theorem {s.theorem_name}" in src
        assert f"#print axioms {s.theorem_name}" in src


def test_priority_zero_wseq_cosh_and_ground_state_operator() -> None:
    cosh_res = run_cosh_cauchy_fft_aliasing_forensics()
    assert cosh_res["cosh_22pi_055_is_finite_in_float64"] is True
    assert cosh_res["dominant_taylor_degree_at_r055"] == 38
    assert cosh_res["cauchy_integral_r120_n256_mp50_max_err"] < 1e-7

    toks = np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1]), 20)
    blob = serialize_wseq_predictor("Executable_Stack_Rule_DSL", toks, vocab_size=2)
    fn, v_sz = decode_wseq_predictor(blob)
    assert v_sz == 2
    pr0 = fn([])
    assert np.isclose(np.sum(pr0), 1.0) and pr0[0] > 0.98

    gs = run_explicit_ground_state_operator_and_gibbs_reachability()
    assert abs(gs["ground_eigenvalue"] - 0.1) < 1e-10
    assert abs(gs["top_eigenvalue"] - 10.0) < 1e-10
    assert gs["ground_state_u_float32_zlib_bytes"] > 10 * gs["highest_state_v_float32_zlib_bytes"]
    assert gs["local_metropolis_500step_mass_on_disconnected_global_min_island"] == 0.0


def test_modular_width_d3_exact_and_d2_rank1_impossibility() -> None:
    res_d3 = verify_d3_biased_relu_and_d2_periodic_across_moduli()
    assert res_d3["all_moduli_d3_100pct"] is True
    assert res_d3["all_moduli_d2_periodic_100pct"] is True
    assert res_d3["mod17_torch_mod_symmetric_mlp_d3"]["exact_correct_of_289"] == 289

    res_r1 = verify_d2_rank1_impossibility_and_p2_witness()
    assert res_r1["p2_xor_d2_exact_witness"]["accuracy"] == 1.0
    assert res_r1["rank1_scalar_sum_d2_impossibility_p_ge_3"]["proved_impossible_for_all_p_ge_3"] is True

    grp = run_group_adaptive_representation_suite()
    assert grp["z17_cyclic_fourier_diagonalization"]["equivariant_off_diagonal_frobenius"] < 1e-12
    assert grp["d4_square_dihedral_multiplicity_blocks"]["cross_isotypic_block_leakage"] < 1e-12
    assert grp["d4_square_dihedral_multiplicity_blocks"]["a1_multiplicity3_off_diagonal_coupling_norm"] > 0.1
    assert grp["su2_to_so3_quaternion_double_cover"]["q_vs_minus_q_rotation_matrix_diff"] == 0.0


def test_wmob_cold_subprocess_codec_parity() -> None:
    cv = np.array([[1.0, -0.5, 0.25], [0.2, 0.8, -0.3]], dtype=np.float64)
    tm = np.diag([0.5, 2.0, 8.0])
    vtb = np.array([0.6, -0.4, 0.2], dtype=np.float64)
    fq = {"F1_Unitary_Wave_ExpMinusItA": np.array([0.2, 0.5]), "F3_Shifted_Resolvent_Inv": np.array([0.1, 1.0])}
    blob = serialize_multifunction_wmob_container(
        cv, tm, vtb, fq, np.array([0.5]), np.array([2.0 + 1.0j]), use_fp64=True, symmetric_t=True
    )
    in_proc = decode_and_execute_wmob_container(blob)
    cold_sub = execute_wmob_in_fresh_cold_subprocess(blob, ROOT)
    assert np.allclose(
        in_proc["outputs"]["F1_Unitary_Wave_ExpMinusItA"]["imag"],
        cold_sub["outputs"]["F1_Unitary_Wave_ExpMinusItA"]["imag"],
        atol=1e-15,
    )
    assert cold_sub["n_complex_conjugate_pairs_charged"] == 1


def test_projective_lifts_monodromy_and_galois_s5() -> None:
    lifts = run_projective_lifts_and_singularity_regularization_study()
    assert lifts["projective_rp1_riccati_lifts"]["autonomous_u2_pole_t08_eval_t125"]["abs_err"] < 1e-14
    assert lifts["projective_rp1_riccati_lifts"]["nonautonomous_airy_riccati_eval_t160"]["abs_err_vs_mpmath70"] < 1e-10
    assert lifts["singularity_regularization_and_diagnostics"]["kepler_e0999_levi_civita"]["levi_civita_rk4_energy_err"] < 1e-11

    mg = run_monodromy_memory_and_galois_study()
    assert mg["monodromy_continuation_memory"]["z_quarter_2bit_max_err"] < 1e-12
    assert mg["monodromy_continuation_memory"]["log_z_3bit_pigeonhole_collision_error"] > 50.0
    by_id = {r["family_id"]: r for r in mg["galois_monodromy_prescreening"]}
    s4_row = by_id["F2_Generic_S4_Quartic_z4_minus_z_minus_t"]
    s5_row = by_id["F4_BringJerrard_Unsolvable_Quintic_z5_minus_z_minus_t"]
    assert s4_row["derived_commutator_series_orders"] == [24, 12, 4, 1]
    assert s4_row["solvable_by_radicals"] is True
    assert s5_row["derived_commutator_series_orders"] == [120, 60, 60]
    assert s5_row["solvable_by_radicals"] is False
    assert s5_row["wimp_equation_max_residual"] < 1e-13


def test_dynamic_search_soundness_wgen_codec_and_shared_dag_dp() -> None:
    x = _v_x()
    unsound_sqrt = ExprNode("sqrt", (ExprNode("pow2", (x,)),))
    nbrs_signed = [nd for _, nd in generate_dynamic_ast_neighbors(unsound_sqrt, (-2.0, 2.0))]
    assert x not in nbrs_signed
    nbrs_pos = [nd for _, nd in generate_dynamic_ast_neighbors(unsound_sqrt, (0.5, 2.0))]
    assert x in nbrs_pos

    bl_mod = serialize_blind_generator({"kind": "WMOD_POLY2", "p": 17, "coeffs6": [2, 3, 5, 0, 0, 0]})
    xy = np.array([[4, 6], [10, 11]], dtype=np.int64)
    k_dec, y_dec = decode_and_eval_blind_generator(bl_mod, xy)
    assert k_dec == "WMOD_POLY2" and y_dec is not None
    assert np.array_equal(y_dec, (2 + 3 * xy[:, 0] + 5 * xy[:, 1]) % 17)

    dag = run_shared_dag_best_basis_study()
    assert dag["all_bitmask_dp_and_bb_match_exhaustive_100pct"] is True
    assert dag["workloads"][0]["naive_tree_suboptimality_ratio_x"] > 1.3


def test_phase_j_committed_receipts_integrity_scipy_free_and_zero_host_paths() -> None:
    expected_files = [
        "phase_j_reconciliation0_foundations_tw_and_lean55.json",
        "modular_width0_task_geometry0_qwen38_alloc0_and_residual0.json",
        "observability_krylov0_sensitivity_subspace0_and_wobs_conj1.json",
        "jepa_jacobian0_projective_lifts0_and_monodromy_galois0.json",
        "dynamic_search1_blind_extract1_dag_dp0_and_cont_omp1.json",
    ]
    # Isolated fresh-interpreter scipy-freeness test across all 5 Phase J package modules:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, "
                "llmopt.weightspace.lean_generators_width_jepa_lifts, "
                "llmopt.weightspace.modular_width_and_task_geometry, "
                "llmopt.weightspace.observability_and_complex_wobs, "
                "llmopt.weightspace.jepa_alignment_and_monodromy, "
                "llmopt.weightspace.dynamic_search_dag_dp_and_blind_extract; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        check=True,
    )

    bad_u = "/" + "Users/"
    bad_v = "/" + "Volumes/"
    for fname in expected_files:
        fpath = RECEIPT_DIR / fname
        assert fpath.exists(), f"Missing Phase J receipt {fname}"
        raw = fpath.read_text(encoding="utf-8")
        assert bad_u not in raw, f"Host path leaked in {fname}"
        assert bad_v not in raw, f"Volume path leaked in {fname}"
        data = json.loads(raw)
        assert data["scipy_imported"] is False
        assert data["baseline_main_sha"] == BASELINE_SHA
        script_p = ROOT / data["script_relpath"]
        assert hashlib.sha256(script_p.read_bytes()).hexdigest() == data["script_sha256"]
        for m_rel, m_sha in data["module_sha256s"].items():
            assert hashlib.sha256((ROOT / m_rel).read_bytes()).hexdigest() == m_sha

    rec1 = json.loads((RECEIPT_DIR / expected_files[0]).read_text(encoding="utf-8"))
    assert rec1["lean_verification_suites"]["total_lean_theorems_verified_across_suites"] == 55
    assert rec1["lean_verification_suites"]["all_suites_only_standard_lean_axioms"] is True
    assert rec1["foundations_tw_and_registry_checks"]["prior_december_receipts_count"] == 62
    assert rec1["foundations_tw_and_registry_checks"]["prior_december_receipts_bit_identical"] is True
