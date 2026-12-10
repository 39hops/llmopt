"""Unit tests for Phase G mathematical foundation and execution modules (`100%` `scipy`-free):
  - `llmopt.weightspace.lean_transcendental_symplectic`
  - `llmopt.weightspace.hilbert_projection`
  - `llmopt.weightspace.adaptive_runtime_and_search`
  - `llmopt.weightspace.nonlinear_memory_and_conjugacy`
"""

from __future__ import annotations

from pathlib import Path
import struct

import mpmath
import numpy as np
import pytest

from llmopt.weightspace.adaptive_runtime_and_search import (
    AdaptiveWorkloadSpec,
    GuardedPlanArtifactCache,
    MathSearchProblem,
    SearchExprNode,
    decode_and_execute_observable_krylov_container,
    deterministic_planner_select_order,
    encode_observable_projected_krylov_container,
    execute_single_candidate_plan,
    run_math_search_strategy,
)
from llmopt.weightspace.belief_and_generators import (
    build_belief_geometry_hmm_fixtures,
)
from llmopt.weightspace.hilbert_projection import (
    exact_hmm_foundation_h_and_rate_distortion,
    exact_linear_gaussian_nested_hilbert_decomposition,
    uncertain_ic_dynamical_hilbert_split,
)
from llmopt.weightspace.lean_transcendental_symplectic import (
    compile_transcendental_math_ir_with_grad_to_lean,
    emit_lean_transcendental_symplectic_suite,
    verify_lean_transcendental_symplectic_suite,
)
from llmopt.weightspace.math_ir import parse_raw_to_math_ir
from llmopt.weightspace.nonlinear_memory_and_conjugacy import (
    run_dynamical_conjugacy_suite,
    run_hippo_memory_projection_suite,
    run_nonlinear_mori_zwanzig_suite,
    run_persistent_excitation_suite,
)
from llmopt.weightspace.rational_krylov import build_rational_krylov_operator_fixtures


def test_transcendental_math_ir_compiler_and_lean_emission() -> None:
    prog = parse_raw_to_math_ir(["(1/2)*p^2 + 1 - cos(q)"], ["q", "p"])
    expr, grad = compile_transcendental_math_ir_with_grad_to_lean(prog, ["q", "p"])
    assert "Real.cos q" in expr
    assert "Real.sin q" in grad[0]
    assert "p" in grad[1]

    lean_src, specs = emit_lean_transcendental_symplectic_suite(prog)
    assert len(specs) == 8
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "20003" in lean_src and "403" in lean_src


def test_lean_transcendental_symplectic_verification_if_elan_present() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = verify_lean_transcendental_symplectic_suite(repo_root)
    assert res["zero_sorry"] is True
    assert res["zero_native_decide"] is True
    assert res["num_theorems_checked"] == 8
    lake_bin = Path.home() / ".elan" / "bin" / "lake"
    if lake_bin.exists() and (repo_root / "scratch" / "leancheck").exists():
        assert res["lean_verified"] is True, f"Lean verification failed: {res['stderr_excerpt']}"
        assert res["only_standard_lean_axioms"] is True


def test_foundation_g_nested_hilbert_pythagorean_identity() -> None:
    a_mat = np.array(
        [
            [0.92, 0.18, 0.0, 0.0],
            [-0.18, 0.92, 0.05, 0.0],
            [0.0, 0.0, 0.78, 0.12],
            [0.0, 0.0, -0.12, 0.78],
        ],
        dtype=np.float64,
    )
    c_obs = np.array([[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, 0.5]], dtype=np.float64)
    h_tgt = np.eye(4, dtype=np.float64)
    q_cov = 0.05 * np.eye(4, dtype=np.float64)
    r_cov = 0.08 * np.eye(2, dtype=np.float64)

    res = exact_linear_gaussian_nested_hilbert_decomposition(
        a_mat, c_obs, h_tgt, q_cov, r_cov, horizon_steps=2, window_len=10
    )
    for iface_metrics in res["interfaces_exact_predictor"].values():
        assert iface_metrics["pythagoras_orthogonality_residual"] < 1e-11
        assert iface_metrics["term3_predictor_approx_mse"] < 1e-11
    for demo_metrics in res["interfaces_imperfect_predictor_demo"].values():
        assert demo_metrics["pythagoras_orthogonality_residual"] < 1e-11
        assert demo_metrics["term3_predictor_approx_mse"] > 1e-4

    # Uncertain-IC dyadic quadrature exact Pythagoras check:
    split = uncertain_ic_dynamical_hilbert_split(
        map_fn=lambda x: 4.0 * x * (1.0 - x),
        approx_fn=lambda x: 3.98 * x * (1.0 - x),
        horizon_k=4,
        obs_quant_bits=5,
        n_quad=1024,
    )
    assert split["pythagoras_residual"] < 1e-13
    assert split["term1_unavailable_sensor_mse"] > 0.0
    assert split["term2_discarded_precision_mse"] > 0.0
    assert split["term3_imperfect_model_mse"] > 0.0


def test_foundation_h_exact_hmm_logloss_and_rate_distortion() -> None:
    hmms = build_belief_geometry_hmm_fixtures()
    mess3 = hmms["HMM3_Mess3_FractalSimplex"]
    res_m3 = exact_hmm_foundation_h_and_rate_distortion(mess3, history_len=5, future_len=1)
    by_name = {s["scheme"]: s for s in res_m3["schemes"]}
    assert by_name["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"] < 1e-11
    assert by_name["Exact_Predictive_Belief"]["expected_KL_bits"] < 1e-11
    assert by_name["Exact_Belief_Tempered_q0p7"]["expected_KL_bits"] > 1e-3
    assert by_name["Support_Mismatch_ZeroedToken_Ctrl"]["support_mismatch_infinite_loss"] is True
    for s in res_m3["schemes"]:
        assert s["identity_residual"] < 1e-11

    even_p = hmms["HMM2_EvenProcess_InfiniteMarkov"]
    res_ev = exact_hmm_foundation_h_and_rate_distortion(even_p, history_len=6, future_len=2)
    by_ev = {s["scheme"]: s for s in res_ev["schemes"]}
    assert by_ev["Exact_Predictive_Belief"]["distinct_states_realized"] <= 4
    assert by_ev["Exact_Predictive_Belief"]["I_Y_H_given_S_bits"] < 1e-11
    assert by_ev["Exact_Predictive_Belief"]["I_H_S_bits"] < res_ev["raw_history_entropy_H_H_bits"]

    # HMM5: 1-step predictive distribution is sufficient at L=1 (`I=0`) yet insufficient at L=2 (`I>0`)!
    hmm5 = hmms["HMM5_OneStepEqual_TwoStepDistinct"]
    r5_1 = exact_hmm_foundation_h_and_rate_distortion(hmm5, history_len=4, future_len=1)
    r5_2 = exact_hmm_foundation_h_and_rate_distortion(hmm5, history_len=4, future_len=2)
    s1_l1 = next(s for s in r5_1["schemes"] if s["scheme"] == "OneStep_Predictive_Dist")
    s1_l2 = next(s for s in r5_2["schemes"] if s["scheme"] == "OneStep_Predictive_Dist")
    sb_l2 = next(s for s in r5_2["schemes"] if s["scheme"] == "Exact_Predictive_Belief")
    assert s1_l1["I_Y_H_given_S_bits"] < 1e-11
    assert s1_l2["I_Y_H_given_S_bits"] > 0.1
    assert sb_l2["I_Y_H_given_S_bits"] < 1e-11


def test_wobs_container_crc_and_selective_dispatch_zero_unused_invocations() -> None:
    cv = np.array([[0.5, -0.2, 0.1], [0.1, 0.4, -0.3]], dtype=np.float64)
    tm = np.diag([0.5, 2.0, 5.0])
    vtb = np.array([0.8, -0.4, 0.2], dtype=np.float64)
    qp = np.array([0.05, 0.2, 0.5], dtype=np.float64)
    blob = encode_observable_projected_krylov_container(cv, tm, vtb, func_code=0, query_params=qp)
    dec = decode_and_execute_observable_krylov_container(blob)
    assert dec["outputs"].shape == (3, 2)
    # Tamper CRC-32 -> fail closed!
    bad_blob = blob[:-4] + struct.pack("<I", 12345678)
    with pytest.raises(ValueError, match="CRC-32"):
        decode_and_execute_observable_krylov_container(bad_blob)

    # Selective dispatch must NEVER invoke unchosen fitters (`unused_fitter_invocations == 0`):
    op = build_rational_krylov_operator_fixtures(36)["F3_Laplacian_1D_Tridiag"]
    b_vec = np.zeros(36, dtype=np.float64)
    b_vec[0] = 1.0
    c_obs = np.zeros((2, 36), dtype=np.float64)
    c_obs[0, 0] = 1.0
    c_obs[1, -1] = 1.0
    q_arr = np.array([0.002, 0.01], dtype=np.float64)
    evals, evecs = np.linalg.eigh(op.dense_mat)
    refs = np.array([(c_obs @ (evecs @ (np.exp(-q * evals) * (evecs.T @ b_vec)))) for q in q_arr])
    wl = AdaptiveWorkloadSpec(
        workload_id="TEST_OP_WOBS",
        description="Unit test operator observable workload",
        kind_probe="operator_task",
        payload={
            "op_fixture": op,
            "op_key": "F3_Laplacian_1D_Tridiag",
            "b_vec": b_vec,
            "c_obs": c_obs,
            "func_kind": "exp_minus_t",
            "query_params": q_arr,
            "ref_outputs": refs,
            "poles_mu": np.geomspace(5.0, 2500.0, 10),
        },
        err_tol=1e-2,
        workspace_cap_bytes=12_000,
        query_count_actual=2,
        query_count_predicted=8,
    )
    order, _ = deterministic_planner_select_order(wl)
    assert order[0] == "Observable_Proj_Krylov_WOBS"
    inv_counts: dict[str, int] = {}
    cache = GuardedPlanArtifactCache()
    out = execute_single_candidate_plan(order[0], wl, inv_counts, cache)
    assert out["feasible_under_contract"] is True
    assert inv_counts == {"Observable_Proj_Krylov_WOBS": 1}


def test_float_aware_search_never_collapses_unstable_and_stable_forms() -> None:
    pts = np.geomspace(1e9, 1e13, 8)
    n_bad = SearchExprNode(
        expr_id="naive_diff",
        formula="sqrt(x + 1) - sqrt(x)",
        real_equiv_class="RADICAL_DIFF_1",
        domain_guard="x >= 0",
        semantics_tag="EXACT_REAL",
        eval_f64=lambda x: np.sqrt(x + 1.0) - np.sqrt(x),
        eval_mp=lambda x: mpmath.sqrt(x + 1) - mpmath.sqrt(x),
        repr_bytes=28,
        op_count=4,
    )
    n_good = SearchExprNode(
        expr_id="rationalized",
        formula="1 / (sqrt(x + 1) + sqrt(x))",
        real_equiv_class="RADICAL_DIFF_1",
        domain_guard="x >= 0",
        semantics_tag="EXACT_REAL",
        eval_f64=lambda x: 1.0 / (np.sqrt(x + 1.0) + np.sqrt(x)),
        eval_mp=lambda x: 1 / (mpmath.sqrt(x + 1) + mpmath.sqrt(x)),
        repr_bytes=30,
        op_count=4,
    )
    prob = MathSearchProblem(
        problem_id="P_CANCEL",
        title="Cancellation test",
        test_points=pts,
        err_tol_f64=1e-12,
        root_node=n_bad,
        transitions={"naive_diff": [("conjugate_rationalize", n_good)]},
    )
    res_eq = run_math_search_strategy(prob, "Bounded_EqSat_FloatAware", max_eval_budget=4)
    assert res_eq["found_feasible"] is True
    assert res_eq["best_expr_id"] == "rationalized"
    assert res_eq["best_forward_rel_err_f64"] < 1e-14


def test_nonlinear_mori_zwanzig_hippo_conjugacy_and_excitation() -> None:
    mz = run_nonlinear_mori_zwanzig_suite()
    r1 = mz["regimes"][0]["arms"]
    r2 = mz["regimes"][1]["arms"]
    # Weak nonlinearity: stationary rational aux succeeds closely
    assert r1["5_Stationary_Rational_Resolvent_Aux"]["ood_rollout_rmse"] < 0.05
    # Strong cubic bath + amplitude shift: nonlinear auxiliary ODE beats stationary linear rational aux!
    assert (
        r2["8_Nonlinear_Auxiliary_Closure_ODE"]["ood_rollout_rmse"]
        < r2["5_Stationary_Rational_Resolvent_Aux"]["ood_rollout_rmse"]
    )

    hip = run_hippo_memory_projection_suite()
    t3 = next(t for t in hip["tasks"] if "Dissociation" in t["task_id"])["arms"]
    # Dissociation check: HiPPO reconstructs broadband past better than Hankel predictive subspace,
    # while Hankel predictive subspace predicts resonant future better than HiPPO!
    assert (
        t3["4_HiPPO_LegS_Legendre_r6"]["past_window_recon_rmse"]
        < t3["7_Hankel_Predictive_Subspace_r6"]["past_window_recon_rmse"]
    )
    assert (
        t3["7_Hankel_Predictive_Subspace_r6"]["future_horizon_pred_rmse"]
        < t3["4_HiPPO_LegS_Legendre_r6"]["future_horizon_pred_rmse"]
    )

    conj = run_dynamical_conjugacy_suite()
    rows = {r["step_k"]: r for r in conj["ulam_von_neumann_mp120_vs_float64"]}
    assert rows[60]["mp120_iter_vs_conjugacy_max_diff"] < 1e-95
    assert rows[56]["f64_normalized_turn_max_output"] == 0.0
    assert rows[60]["f64_normalized_turn_max_output"] == 0.0
    assert all(d["matched_expected"] for d in conj["blind_chart_discovery"])

    exc = run_persistent_excitation_suite()
    s_clean = {r["source"]: r for r in exc["scalar_law_degree5_sources"]["sigma_0.0"]}
    assert s_clean["1_Fixed_Point_Attractor_r2p6"]["gram_numerical_rank"] == 1
    assert s_clean["2_Period4_LimitCycle_r3p5"]["gram_numerical_rank"] == 4
    assert s_clean["3_NonChaotic_PreAttractor_Transients"]["gram_numerical_rank"] == 6
    assert s_clean["6_Chebyshev_Lobatto_Structured"]["sigma_min_Phi"] > s_clean["4_Chaotic_Single_Orbit_r3p99"]["sigma_min_Phi"]
