"""Offline unit and algebraic regression tests for Phase U1 (`PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-AUTOREGRESSIVE-LM-0`)."""

from __future__ import annotations

import math
import numpy as np

from llmopt.weightspace.phase_u1_butterfly_language_model import (
    MLXBatchedStructuredProj,
    MLXButterflyCausalLM,
    compute_operator_param_and_byte_budget,
    measure_matrix_mixing_stats,
    np_complex_discrete_roots_forward,
    np_complex_phase_butterfly_inverse,
    np_complex_phase_butterfly_paired_real,
    np_complex_phase_butterfly_ref_c128,
    np_real_givens_butterfly_forward,
    np_real_givens_butterfly_inverse,
    quantize_phase_indices,
)
import mlx.core as mx


def test_real_givens_quarter_turn_signed_permutation_and_inverse() -> None:
    rng = np.random.default_rng(123)
    d = 64
    k = 6
    # Quarter-turn rotations MUST stay a signed permutation with participation-ratio support == 1.0:
    th_qt = (0.5 * math.pi) * rng.integers(0, 4, size=(k, d // 2)).astype(np.float64)
    mat_qt = np_real_givens_butterfly_forward(np.eye(d), th_qt)
    stats_qt = measure_matrix_mixing_stats(mat_qt)
    assert stats_qt["orthogonality_max_err"] < 1e-14
    assert stats_qt["mean_nnz_per_impulse"] == 1.0
    assert abs(stats_qt["effective_support_participation_ratio"] - 1.0) < 1e-12

    # Diagonal scales preserve support == 1.0:
    a = rng.uniform(0.5, 2.0, size=(d,))
    b = rng.uniform(0.5, 2.0, size=(d,))
    stats_scaled = measure_matrix_mixing_stats((a[:, None] * mat_qt) * b[None, :])
    assert stats_scaled["mean_nnz_per_impulse"] == 1.0
    assert abs(stats_scaled["effective_support_participation_ratio"] - 1.0) < 1e-12

    # Continuous angles mix and invert cleanly:
    th_cont = rng.uniform(-math.pi, math.pi, size=(k, d // 2))
    x = rng.standard_normal((8, d))
    y = np_real_givens_butterfly_forward(x, th_cont)
    x_rec = np_real_givens_butterfly_inverse(y, th_cont)
    assert float(np.max(np.abs(x_rec - x))) < 1e-13
    assert compute_operator_param_and_byte_budget(d, "real_givens", 0)["phase_angles_count"] == (d * k) // 2


def test_complex_paired_real_vs_c128_and_m2_vs_m4_channel_coupling() -> None:
    rng = np.random.default_rng(456)
    d = 64
    d_c = d // 2
    k_c = 5
    th = rng.uniform(-math.pi, math.pi, size=(k_c, d_c // 2))
    x = rng.standard_normal((7, d))

    y_c128 = np_complex_phase_butterfly_ref_c128(x, th)
    y_pair = np_complex_phase_butterfly_paired_real(x, th)
    assert float(np.max(np.abs(y_c128 - y_pair))) < 1e-14
    x_rec = np_complex_phase_butterfly_inverse(y_pair, th)
    assert float(np.max(np.abs(x_rec - x))) < 1e-13

    # M=2 roots ({+1, -1}) decouple real (even) and imag (odd) subspaces -> support == d/2 == 32:
    q2 = rng.integers(0, 2, size=(k_c, d_c // 2)).astype(np.uint8)
    mat_m2 = np_complex_discrete_roots_forward(np.eye(d, dtype=np.float32), q2, 2)
    stats_m2 = measure_matrix_mixing_stats(mat_m2)
    assert abs(stats_m2["effective_support_participation_ratio"] - 32.0) < 1e-4

    # M=4 roots ({+1, +i, -1, -i}) swap real/imag via +-i with zero trig muls and reach full support > 32:
    q4 = np.ones((k_c, d_c // 2), dtype=np.uint8)  # all +i
    mat_m4 = np_complex_discrete_roots_forward(np.eye(d, dtype=np.float32), q4, 4)
    th_m4 = np.full((k_c, d_c // 2), 0.5 * math.pi, dtype=np.float64)
    mat_m4_ref = np_complex_phase_butterfly_ref_c128(np.eye(d, dtype=np.float64), th_m4)
    assert float(np.max(np.abs(mat_m4 - mat_m4_ref))) < 1e-6


def test_mlx_causal_decoder_materialization_and_kv_cache_parity() -> None:
    model = MLXButterflyCausalLM(
        vocab_size=128, d=32, n_layers=2, n_heads=4, scope="all_linear", op_kind="complex_qat", r=2, n_roots=4, seed=7
    )
    q_check = quantize_phase_indices(np.array(model.blocks[0].qkv_proj.theta), 4)
    assert q_check.shape == (3, 4, 8)

    ids = np.array([[3, 11, 25, 7, 19, 42, 8, 99]], dtype=np.int32)
    tw = model.precompute_all_twiddles()
    logits_full, _ = model(mx.array(ids), twiddles=tw)
    dense_eq = model.materialize_as_dense_lm()
    logits_dense, _ = dense_eq(mx.array(ids))
    mx.eval(logits_full, logits_dense)
    assert float(np.max(np.abs(np.array(logits_full) - np.array(logits_dense)))) < 2e-5

    # Incremental KV-cache step-by-step parity:
    _, caches = model(mx.array(ids[:, :4]), twiddles=tw)
    for pos in range(4, 8):
        lg_s, caches = model(mx.array(ids[:, pos : pos + 1]), kv_caches=caches, twiddles=tw)
        mx.eval(lg_s)
        diff = float(np.max(np.abs(np.array(lg_s[:, 0, :]) - np.array(logits_full[:, pos, :]))))
        assert diff < 2e-5

    # Verify MLXBatchedStructuredProj standalone call:
    proj = MLXBatchedStructuredProj(2, 32, "real_givens", r=0, seed=3)
    w_eff = proj.materialize_dense_weights()
    assert w_eff.shape == (2, 32, 32)
