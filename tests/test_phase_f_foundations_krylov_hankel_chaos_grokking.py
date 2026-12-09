"""Unit tests for Phase F mathematical foundation, realization, operator, belief-state,
discrete-generator, and AST-compiled Lean 4 Hamiltonian verification modules:
  - `llmopt.weightspace.lean_hamiltonian_cert`,
  - `llmopt.weightspace.hankel_realization`,
  - `llmopt.weightspace.belief_and_generators`.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from llmopt.weightspace.belief_and_generators import (
    EXTENDED_PORTFOLIO_DEPENDENCY_BYTES,
    berlekamp_massey_gf2,
    build_belief_geometry_hmm_fixtures,
    discover_discrete_generator_dsl,
    encode_and_independently_decode_causal_stream,
    estimate_multiresolution_box_dimension,
    learn_spectral_wfa_from_sequences,
    simplex3_to_2d,
)
from llmopt.weightspace.hankel_realization import (
    balanced_truncation_discrete,
    build_shared_polynomial_krylov_basis,
    build_shared_rational_krylov_basis,
    decode_and_execute_multiquery_container,
    decode_lti_realization_container,
    encode_lti_realization_container,
    encode_multiquery_shared_krylov_container,
    eval_projected_scalar_func,
    fit_edmd_koopman_and_diagnose,
    ho_kalman_svd_realization,
    make_canonical_initial_vector,
    run_mori_zwanzig_block_linear_comparison,
    verify_exact_rational_hankel_realization_suite,
)
from llmopt.weightspace.lean_hamiltonian_cert import (
    compile_polynomial_math_ir_with_grad_to_lean,
    emit_lean_hamiltonian_and_gronwall_suite,
)
from llmopt.weightspace.math_ir import parse_raw_to_math_ir
from llmopt.weightspace.rational_krylov import build_rational_krylov_operator_fixtures


def test_phase_f_modules_import_zero_scipy_in_clean_subprocess() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, llmopt.weightspace.lean_hamiltonian_cert, "
                "llmopt.weightspace.hankel_realization, "
                "llmopt.weightspace.belief_and_generators; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_lean_hamiltonian_ast_compiler_and_suite_rendering() -> None:
    prog_h4 = parse_raw_to_math_ir(["(1/2)*(1 + q^2)*(p^2) + (1/2)*(q^2)"], ["q", "p"])
    h_expr, grads = compile_polynomial_math_ir_with_grad_to_lean(prog_h4, ["q", "p"])
    assert "q" in h_expr and "p" in h_expr
    assert len(grads) == 2

    src, specs = emit_lean_hamiltonian_and_gronwall_suite({"H4": prog_h4})
    assert len(specs) == 8
    assert "sorry" not in src
    assert "native_decide" not in src
    assert "#print axioms" in src
    for sp in specs:
        assert sp.theorem_name in src


def test_multiquery_shared_poly_vs_rational_krylov_and_cold_decode() -> None:
    fixtures = build_rational_krylov_operator_fixtures(n_dim=64)
    op = fixtures["F1_Diag_IllCond_1e4"]
    b_vec, _ = make_canonical_initial_vector(64, init_vec_id=1)
    q_times = np.geomspace(1e-3, 0.2, 6)
    diag_a = np.diag(op.dense_mat)
    u_true = np.array([np.exp(-float(tq) * diag_a) * b_vec for tq in q_times])

    sp = build_shared_polynomial_krylov_basis(op, b_vec, m_dim=12)
    w_sp = np.array([eval_projected_scalar_func(sp["a_proj"], sp["b_proj"], "exp_minus_t", float(tq)) for tq in q_times])
    u_sp = w_sp @ sp["v_basis"].T

    poles = np.geomspace(op.lam_min, op.lam_max, 12)
    sr = build_shared_rational_krylov_basis(op, b_vec, poles)
    w_sr = np.array([eval_projected_scalar_func(sr["a_proj"], sr["b_proj"], "exp_minus_t", float(tq)) for tq in q_times])
    u_sr = w_sr @ sr["v_basis"].T

    err_sp = float(np.max(np.linalg.norm(u_sp - u_true, axis=1) / np.linalg.norm(u_true, axis=1)))
    err_sr = float(np.max(np.linalg.norm(u_sr - u_true, axis=1) / np.linalg.norm(u_true, axis=1)))
    assert err_sr < 3e-3
    assert err_sr * 50.0 < err_sp

    # Round-trip both WMQK and WMRK containers + CRC-32 corruption rejection:
    blob_rk, st_rk = encode_multiquery_shared_krylov_container(
        is_rational=True,
        op_key="F1_Diag_IllCond_1e4",
        init_vec_id=1,
        n_dim=64,
        func_kind="exp_minus_t",
        query_params=q_times,
        weights_q_by_k=w_sr,
        poles_mu=poles,
        pole_bits=32,
        weight_bits=16,
    )
    assert len(blob_rk) == st_rk["container_bytes_amortized"]
    dec = decode_and_execute_multiquery_container(blob_rk)
    err_dec = float(np.max(np.linalg.norm(dec["outputs"] - u_true, axis=1) / np.linalg.norm(u_true, axis=1)))
    assert err_dec < 3e-3

    bad = bytearray(blob_rk)
    bad[10] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32"):
        decode_and_execute_multiquery_container(bytes(bad))


def test_exact_rational_hankel_ho_kalman_and_mori_zwanzig() -> None:
    exact_q = verify_exact_rational_hankel_realization_suite()
    assert exact_q["distinct_3pole_minimal"]["exact_H_eq_OK"] is True
    assert exact_q["distinct_3pole_minimal"]["rank_H"] == 3
    assert exact_q["jordan_2x2_plus_1_vs_diag_repeated"]["jordan_rank_H"] == 3
    assert exact_q["jordan_2x2_plus_1_vs_diag_repeated"]["diag_repeated_rank_H"] == 2
    assert exact_q["nilpotent_delay4_window_counterexample"]["short_window_2x2_rank_H"] == 0
    assert exact_q["nilpotent_delay4_window_counterexample"]["full_window_4x4_rank_H"] == 4
    assert exact_q["dark_4state_unreachable_and_unobservable"]["rank_H_minimal"] == 2
    assert exact_q["gl3_similarity_gauge_invariance"]["markov_outputs_identical_over_Q"] is True
    assert exact_q["generating_function_resolvent_identity"]["series_40term_abs_err"] < 1e-12

    # Ho-Kalman + WHKL container + Balanced Truncation:
    y_siso = np.array([0.8**k - 0.5 * ((-0.6) ** k) for k in range(20)])
    hk = ho_kalman_svd_realization(y_siso, sv_rel_tol=1e-7)
    assert hk["inferred_order"] == 2
    eigs = np.sort(np.real(np.linalg.eigvals(hk["A_hat"])))
    assert np.allclose(eigs, np.array([-0.6, 0.8]), atol=1e-8)

    whkl = encode_lti_realization_container(hk["A_hat"], hk["B_hat"], hk["C_hat"])
    dec_hk = decode_lti_realization_container(whkl)
    assert dec_hk["order"] == 2

    bt = balanced_truncation_discrete(
        np.diag([0.9, -0.7, 0.05]),
        np.array([[1.0], [0.8], [0.01]]),
        np.array([[1.0, 0.8, 0.01]]),
        r_keep=2,
    )
    assert bt["A_red"].shape == (2, 2)

    # Mori-Zwanzig sufficient zero-memory control (`C = 0, z_0 = 0`):
    a_s = np.array([[-0.2, 1.0], [-1.0, -0.2]])
    d_b = np.diag([-1.0, -3.0])
    b_c = np.array([[0.5, 0.2], [0.1, 0.4]])
    mz = run_mori_zwanzig_block_linear_comparison(
        a_s, b_c, np.zeros((2, 2)), d_b, np.array([1.0, 0.0]), np.zeros(2), dt=0.05, n_steps=40
    )
    assert mz["arms"]["Reduced_NoMemory"]["horizon_rmse"] < 1e-12


def test_koopman_exact_3d_nonlinear_closure() -> None:
    rng = np.random.default_rng(7)
    xc = rng.uniform(-1.0, 1.0, size=(160, 2))
    # Discrete quadratic invariant system: x1' = 0.85 * x1, x2' = 0.6 * x2 + 0.4 * x1^2
    xn = np.column_stack([0.85 * xc[:, 0], 0.60 * xc[:, 1] + 0.40 * (xc[:, 0] ** 2)])
    traj = [np.array([0.9, -0.5])]
    for _ in range(20):
        p = traj[-1]
        traj.append(np.array([0.85 * p[0], 0.60 * p[1] + 0.40 * (p[0] ** 2)]))
    res_exact = fit_edmd_koopman_and_diagnose(xc, xn, "exact_3d_invariant", np.asarray(traj), ridge=1e-13)
    res_lin = fit_edmd_koopman_and_diagnose(xc, xn, "linear_dmd", np.asarray(traj), ridge=1e-9)
    assert res_exact["closure_rel_defect"] < 1e-10
    assert res_exact["multi_step_20_rmse"] < 1e-10
    assert res_lin["multi_step_20_rmse"] > 1e-2


def test_independent_decoder_belief_hmm_and_berlekamp_massey_generators() -> None:
    assert len(EXTENDED_PORTFOLIO_DEPENDENCY_BYTES) >= 16
    hmms = build_belief_geometry_hmm_fixtures()
    assert len(hmms) == 6

    mess3 = hmms["HMM3_Mess3_FractalSimplex"]
    assert mess3.exact_prefix_suffix_hankel(max_word_len=2)["numerical_rank"] == 3
    lump4 = hmms["HMM4_Lumpable_4State_Rank2"]
    assert lump4.n_hidden == 4
    assert lump4.exact_prefix_suffix_hankel(max_word_len=2)["numerical_rank"] == 2

    rng = np.random.default_rng(123)
    seq, _ = mess3.sample_sequence(1200, rng)
    filt = mess3.filter_beliefs(seq)
    dim_m3 = estimate_multiresolution_box_dimension(simplex3_to_2d(filt["beliefs"][100:]))
    assert 0.8 < dim_m3["box_dim_mean"] < 1.9

    wfa = learn_spectral_wfa_from_sequences(seq[:1000].reshape(20, 50), vocab_size=3, rank_r=3)
    rt = encode_and_independently_decode_causal_stream(
        seq[1000:1120], 3, wfa["step_prob_fn"], wfa["step_prob_fn"]
    )
    assert rt["independent_decoder_roundtrip_exact"] is True

    # Berlekamp-Massey GF(2) LFSR vs brute-enumeration search barrier:
    taps10 = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]  # x^10 + x^3 + 1
    seed10 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    bits = list(seed10)
    while len(bits) < 128:
        bits.append(sum(taps10[j] & bits[-1 - j] for j in range(10)) & 1)
    arr_bits = np.asarray(bits, dtype=np.int64)
    deg, rec_taps = berlekamp_massey_gf2(arr_bits[:64])
    assert deg == 10 and rec_taps == taps10

    dsl_bm = discover_discrete_generator_dsl(arr_bits[:64], 2, allow_berlekamp_massey=True, max_enum_candidates=64)
    dsl_no_bm = discover_discrete_generator_dsl(arr_bits[:64], 2, allow_berlekamp_massey=False, max_enum_candidates=64)
    assert "gf2_lfsr_bm" in dsl_bm["found_kind"]
    assert "gf2_lfsr" not in dsl_no_bm["found_kind"]
