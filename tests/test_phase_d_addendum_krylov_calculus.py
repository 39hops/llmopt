"""Unit tests for `llmopt.weightspace.krylov_calculus` (`STRUCTURED-OPERATOR-COST-0` and
`KRYLOV-REPRESENTATION-0`, 100% `scipy`-free)."""

from __future__ import annotations

from fractions import Fraction
import numpy as np
import pytest

from llmopt.weightspace.krylov_calculus import (
    GaussianRational,
    _INIT_CANONICAL_E0,
    _OP_SHIFT_FWD,
    arnoldi_reorthogonalized_np,
    build_claude_block_sparse_np,
    dct1d_ortho_matrix,
    decode_krylov_representation_container,
    emit_lean_krylov_operator_calculus_suite,
    encode_krylov_representation_container,
    eval_chebyshev_clenshaw_operator,
    eval_circulant_fft,
    eval_cyclic_shift_fft,
    eval_forward_shift_fft_or_conv,
    eval_plane_rotations_closed_form,
    eval_poly_explicit_matrix_powers,
    eval_poly_horner,
    eval_poly_sequential_matvec,
    idct2_ortho_batch_np,
    verify_exact_claude_block_identities_qi,
)


def test_exact_gaussian_rational_claude_blocks_6x6_12x12_and_30x30() -> None:
    # 1. Exact rational 6x6 block (d=2, D=3, u=[-1, 0, 1])
    res6 = verify_exact_claude_block_identities_qi(d=2, d_copies=3)
    assert res6["lemma31_mod_zd_holds"] is True
    assert res6["xy_commute_exact"] is True
    assert res6["y_nilpotent_D_exact"] is True
    assert res6["g_unit_upper_triangular_exact"] is True
    assert res6["k_nilpotent_d_exact"] is True
    assert res6["g_ginv_identity_exact"] is True
    assert res6["s_to_d_equals_eps_y_exact"] is True
    assert res6["s_to_n_zero_cayley_hamilton_exact"] is True
    assert res6["s_to_n_minus_1_e0_nonzero_minimal_poly_deg_n"] is True
    assert res6["proper_invariant_subspace_kernel_dims_1_to_n_minus_1"] == list(range(1, 6))
    assert res6["slot_triangular_canonical_subspace_equals_coordinate_prefix_all_m"] is True
    assert res6["nontrivial_1d_invariant_eigenvector_in_ker_s"] is True

    # 2. Negative control: d=3 with real u=[-1, 0, 1] MUST fail Lemma 3.1 (`1 - z^2 != 1 mod z^3`)!
    u_real_bad = [
        GaussianRational(Fraction(-1), Fraction(0)),
        GaussianRational(Fraction(0), Fraction(0)),
        GaussianRational(Fraction(1), Fraction(0)),
    ]
    res_bad = verify_exact_claude_block_identities_qi(d=3, d_copies=3, u_multipliers=u_real_bad)
    assert res_bad["lemma31_mod_zd_holds"] is False

    # 3. Exact complex Q[i] 12x12 block (d=3, D=4, u=[-1, i, -i, 1]) & 30x30 block (d=3, D=10):
    res12 = verify_exact_claude_block_identities_qi(d=3, d_copies=4, tau=Fraction(1, 1), eps=Fraction(1, 32))
    assert res12["lemma31_mod_zd_holds"] is True
    assert res12["y_nilpotent_D_exact"] is True
    assert res12["s_to_d_equals_eps_y_exact"] is True
    assert res12["s_to_n_zero_cayley_hamilton_exact"] is True
    assert res12["slot_triangular_canonical_subspace_equals_coordinate_prefix_all_m"] is True

    res30 = verify_exact_claude_block_identities_qi(
        d=3,
        d_copies=10,
        s_shift=Fraction(1, 4),
        tau=Fraction(1, 2),
        eps=Fraction(1, 64),
    )
    assert res30["lemma31_mod_zd_holds"] is True
    assert res30["y_nilpotent_D_exact"] is True
    assert res30["k_nilpotent_d_exact"] is True
    assert res30["s_to_d_equals_eps_y_exact"] is True
    assert res30["s_to_n_zero_cayley_hamilton_exact"] is True
    assert res30["slot_triangular_canonical_subspace_equals_coordinate_prefix_all_m"] is True


def test_pure_numpy_sparse_2304_claude_block_and_ortho_dct() -> None:
    s_csr, meta = build_claude_block_sparse_np(768)
    assert meta["n"] == 2304
    assert meta["nnz_S"] == 6160
    assert meta["k3_frobenius_norm"] == 0.0
    assert meta["g_ginv_minus_eye_frobenius"] < 1e-13
    assert meta["certified_perturbation_bound_eps_R"] <= 0.5
    assert meta["s3_minus_eps_y_rel_frobenius"] < 1e-13

    # Verify Arnoldi on canonical e_0 spans the exact coordinate prefix span{e_0, ..., e_m}:
    e0 = np.zeros(2304, dtype=np.complex128)
    e0[0] = 1.0
    q16 = arnoldi_reorthogonalized_np(s_csr.matvec, e0, 16)
    assert q16.shape == (2304, 16)
    # All energy of Q[:, :16] lies strictly in rows 0..15!
    assert float(np.linalg.norm(q16[16:, :])) < 1e-14
    assert float(np.linalg.norm(q16[:16, :].conj().T @ q16[:16, :] - np.eye(16))) < 1e-13

    # Verify orthonormal 2D DCT-II / IDCT-II Parseval & inversion:
    c1d = dct1d_ortho_matrix(16)
    assert float(np.linalg.norm(c1d @ c1d.T - np.eye(16))) < 1e-14
    rng = np.random.default_rng(7)
    f_test = rng.normal(size=(16, 16, 3))
    x_pix = idct2_ortho_batch_np(f_test, c1d=c1d)
    assert np.allclose(np.linalg.norm(f_test.reshape(-1, 3), axis=0), np.linalg.norm(x_pix, axis=0), atol=1e-13)


def test_structured_operator_evaluators_agreement_and_wkry_container() -> None:
    rng = np.random.default_rng(123)
    n = 32
    m = 11
    x = rng.normal(size=n)
    coeffs = rng.normal(size=m + 1)

    # 1. Forward shift J_n:
    j_dense = np.diag(np.ones(n - 1), -1)
    y_pow = eval_poly_explicit_matrix_powers(j_dense, x, coeffs)
    y_seq = eval_poly_sequential_matvec(lambda v: np.concatenate([[0.0], v[:-1]]), x, coeffs)
    y_hor = eval_poly_horner(lambda v: np.concatenate([[0.0], v[:-1]]), x, coeffs)
    y_fft = eval_forward_shift_fft_or_conv(x, coeffs)
    assert np.allclose(y_pow, y_seq, atol=1e-12)
    assert np.allclose(y_pow, y_hor, atol=1e-12)
    assert np.allclose(y_pow, y_fft, atol=1e-12)

    # 2. Cyclic shift C_n:
    c_dense = np.roll(np.eye(n), 1, axis=0)
    yc_pow = eval_poly_explicit_matrix_powers(c_dense, x, coeffs)
    yc_fft = eval_cyclic_shift_fft(x, coeffs)
    assert np.allclose(yc_pow, yc_fft, atol=1e-12)

    # 3. Circulant Circ(a):
    a_col = rng.normal(size=n)
    circ_dense = np.column_stack([np.roll(a_col, j) for j in range(n)])
    ycirc_hor = eval_poly_horner(lambda v: circ_dense @ v, x, coeffs)
    ycirc_fft = eval_circulant_fft(a_col, x, coeffs)
    assert np.allclose(ycirc_hor, ycirc_fft, atol=1e-11)

    # 4. Block 2x2 plane rotations R(theta)^k == R(k*theta):
    thetas = np.linspace(0.05, 1.3, n // 2)
    rot_dense = np.zeros((n, n), dtype=np.float64)
    for r, th in enumerate(thetas):
        ct, st = np.cos(th), np.sin(th)
        rot_dense[2 * r : 2 * r + 2, 2 * r : 2 * r + 2] = [[ct, -st], [st, ct]]
    yr_pow = eval_poly_explicit_matrix_powers(rot_dense, x, coeffs)
    yr_cf = eval_plane_rotations_closed_form(thetas, x, coeffs)
    assert np.allclose(yr_pow, yr_cf, atol=1e-12)

    # 5. Chebyshev Clenshaw operator recurrence vs explicit T_k(A):
    u_diag = np.linspace(-0.95, 0.95, n)
    ych_clenshaw = eval_chebyshev_clenshaw_operator(lambda v: u_diag * v, x, coeffs)
    ych_direct = np.polynomial.chebyshev.chebval(u_diag, coeffs) * x
    assert np.allclose(ych_clenshaw, ych_direct, atol=1e-12)

    # 6. WKRY container roundtrip & CRC-32 tamper guard:
    for bits in (8, 12, 16):
        blob, bdown = encode_krylov_representation_container(
            n_dim=n,
            op_kind=_OP_SHIFT_FWD,
            init_kind=_INIT_CANONICAL_E0,
            coeffs=coeffs,
            coeff_bits=bits,
        )
        assert bdown["total_bytes"] == len(blob)
        dec = decode_krylov_representation_container(blob)
        assert dec["n_dim"] == n and dec["coeff_bits"] == bits
        assert dec["coeffs"].shape == coeffs.shape
        tampered = bytearray(blob)
        tampered[10] ^= 0xFF
        with pytest.raises(ValueError, match="CRC-32"):
            decode_krylov_representation_container(bytes(tampered))


def test_lean_emitter_structure() -> None:
    lean_src = emit_lean_krylov_operator_calculus_suite()
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "theorem claude_block_6x6_exact_identities" in lean_src
    assert "theorem real_lemma31_multipliers_impossible_d_ge_3" in lean_src
    assert "theorem plane_rotation_power_homomorphism" in lean_src
    assert "theorem chebyshev_three_term_cos_calculus" in lean_src
    assert "theorem eigenvector_krylov_1d_trap" in lean_src


def test_kac_outer_vs_inner_root_deconvolution_and_noncyclic_trap() -> None:
    """Verify causal Kac polynomial root-inversion separation (`C[z]/(z^n)` deconvolution of DC mode `e_0`)
    and early termination on non-cyclic invariant subspaces."""
    n = 60
    e0 = np.zeros(n, dtype=np.float64)
    e0[0] = 1.0

    def _shift(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[1:] = v[:-1]
        return out

    # 1. Outer minimum-phase seed `x_k = 0.4^k` (root outside unit disk) recovers `e_0` exponentially fast:
    x_outer = (0.4 ** np.arange(n, dtype=np.float64)).astype(np.complex128)
    q_outer = arnoldi_reorthogonalized_np(_shift, x_outer, 6).real
    err_outer_m5 = float(np.linalg.norm(e0 - q_outer @ (q_outer.T @ e0)))
    assert err_outer_m5 < 1e-14  # `(1 - 0.4 z) * sum 0.4^k z^k = 1 - 0.4^n z^n`, exact in 2 taps!

    # 2a. Inner-root 2-tap seed `1 - 2z` (root `z = 0.5` inside unit disk) at `n_small = 24 < 53` mantissa bits:
    #     stays trapped above `sqrt(3)/2 = 0.8660` through `m = 22` (`rank = 23/24`) and recovers ONLY at full rank `24/24`!
    n_small = 24
    e0_s = np.zeros(n_small, dtype=np.float64)
    e0_s[0] = 1.0
    x_inner_s = np.zeros(n_small, dtype=np.complex128)
    x_inner_s[0], x_inner_s[1] = 1.0, -2.0
    q_in_23 = arnoldi_reorthogonalized_np(_shift, x_inner_s, n_small - 1).real
    assert float(np.linalg.norm(e0_s - q_in_23 @ (q_in_23.T @ e0_s))) > 0.86
    q_in_24 = arnoldi_reorthogonalized_np(_shift, x_inner_s, n_small).real
    assert float(np.linalg.norm(e0_s - q_in_24 @ (q_in_24.T @ e0_s))) < 1e-8

    # 2b. Precision-horizon collapse (`DIMPREC` connection): at `n = 60 > 53` IEEE `float64` mantissa bits,
    #     `2^{-59} < eps_mach` exhausts `float64` dynamic range, causing numerical loss of cyclicity even at `m = n - 1`!
    x_inner = np.zeros(n, dtype=np.complex128)
    x_inner[0] = 1.0
    x_inner[1] = -2.0
    q_inner_full = arnoldi_reorthogonalized_np(_shift, x_inner, n).real
    err_inner_full = float(np.linalg.norm(e0 - q_inner_full @ (q_inner_full.T @ e0)))
    assert abs(err_inner_full - (np.sqrt(3.0) / 2.0)) < 1e-12

    # 3. Non-cyclic invariant-subspace trap (`x` supported on last `5` coordinates `subset ker(S^7)` across top 2 `d=3` slots):
    s_60, _ = build_claude_block_sparse_np(20)
    x_trap = np.zeros(n, dtype=np.complex128)
    x_trap[-5:] = 1.0 + 0.5j
    q_trap = arnoldi_reorthogonalized_np(s_60.matvec, x_trap, 25)
    assert q_trap.shape[1] <= 7
