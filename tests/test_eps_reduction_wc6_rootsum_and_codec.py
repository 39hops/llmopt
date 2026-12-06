from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch

from llmopt.equivalence_formal import RationalLinearMLP
from llmopt.rootsum_lean import (
    RatFnX,
    build_rootsum_lean_certificate,
    lean_rootsum_trace_prelude,
    parse_antiderivative_structure,
)
from llmopt.weightspace.reduction import (
    TanhMLP1D,
    collapse_and_factor_rational_linear_mlp,
    decode_self_contained_repr,
    dwt1d_orthogonal,
    enclose_tanh_sup_diff_iv,
    encode_self_contained_repr,
    eval_hermite_functions_1d,
    idwt1d_orthogonal,
    lean_tanh_lipschitz_prelude,
    propagate_multilayer_tanh_lipschitz_bounds,
    reduce_tanh_mlp_epsilon_certified,
)


def test_direct_vs_factored_linear_reduction_crossover():
    # Case 1: 4 -> 8 -> 8 -> 3 of rank 2 (`2 > 12/7 = 1.714` => DirectAffine 15 < Factored 17 < Padded3Layer 25)
    w1 = [[Fraction(j + 1, 2) if i == 0 else (Fraction(j - 1, 3) if i == 1 else Fraction(0)) for j in range(4)] for i in range(8)]
    b1 = [Fraction(i, 4) for i in range(8)]
    w2 = [[Fraction(1 if i == j and i < 2 else 0) for j in range(8)] for i in range(8)]
    b2 = [Fraction(0) for _ in range(8)]
    w3 = [[Fraction(i + j + 1, 3) if j < 2 else Fraction(0) for j in range(8)] for i in range(3)]
    b3 = [Fraction(1), Fraction(-2), Fraction(3)]
    res_small = collapse_and_factor_rational_linear_mlp(RationalLinearMLP(w1, b1, w2, b2, w3, b3))
    s1 = res_small["summary"]
    assert s1["exact_end_to_end_rank"] == 2
    assert s1["direct_single_affine_params"] == 15
    assert s1["factored_2layer_dense_params"] == 17
    assert s1["reduced_params"] == 25
    assert s1["min_exact_affine_params"] == 15
    assert s1["factored_beats_direct_dense"] is False

    # Case 2: 10 -> 8 -> 8 -> 8 of rank 2 (`2 < 80/18 = 4.44` => Factored 44 < DirectAffine 88)
    w1_b = [[Fraction(j + 1, 5) if i < 2 else Fraction(0) for j in range(10)] for i in range(8)]
    w1_b[1] = [Fraction((j % 3) + 1, 2) for j in range(10)]
    b1_b = [Fraction(0) for _ in range(8)]
    w3_b = [[Fraction(i + j + 1, 4) if j < 2 else Fraction(0) for j in range(8)] for i in range(8)]
    b3_b = [Fraction(i, 2) for i in range(8)]
    res_wide = collapse_and_factor_rational_linear_mlp(RationalLinearMLP(w1_b, b1_b, w2, b2, w3_b, b3_b))
    s2 = res_wide["summary"]
    assert s2["exact_end_to_end_rank"] == 2
    assert s2["direct_single_affine_params"] == 88
    assert s2["factored_2layer_dense_params"] == 44
    assert s2["factored_beats_direct_dense"] is True


def test_certified_epsilon_tanh_reduction_and_iv_enclosure():
    net = TanhMLP1D.from_numbers(
        w1=[2, Fraction(201, 100), -3, Fraction(3, 2), Fraction(301, 200), 1],
        b1=[1, Fraction(99, 100), -1, Fraction(1, 2), Fraction(1, 2), 0],
        w2=[3, 5, -2, 2, -2, Fraction(1, 200)],
        b2=Fraction(1, 2),
    )
    cert = reduce_tanh_mlp_epsilon_certified(
        net, domain_L=Fraction(2), ray_tol=Fraction(1, 20), prune_tol=Fraction(1, 100)
    )
    # Near-cancelling pair `(3/2, 1/2)` w2=2 and `(301/200, 1/2)` w2=-2 cancels to c_sum=0 (`0` units)!
    assert cert.reduced.hidden_dim == 2
    assert "sorry" not in cert.lean_theorem.lower()
    assert "ax_tanh_lipschitz" in lean_tanh_lipschitz_prelude()

    enc = enclose_tanh_sup_diff_iv(net, cert.reduced, domain_L=Fraction(2), n_subintervals=256)
    xs = np.linspace(-2.0, 2.0, 2049)
    obs = float(np.max(np.abs(net.eval_f64(xs) - cert.reduced.eval_f64(xs))))
    assert enc["sup_lower_bound"] <= obs + 1e-12
    assert obs <= enc["sup_upper_bound"] + 1e-12
    assert enc["sup_upper_bound"] <= float(cert.certified_sup_bound) + 1e-12


def test_multilayer_lipschitz_propagation_soundness():
    gen = torch.Generator().manual_seed(77)
    ws = [
        torch.randn((8, 1), generator=gen, dtype=torch.float64),
        torch.randn((8,), generator=gen, dtype=torch.float64) * 0.3,
        torch.randn((8, 8), generator=gen, dtype=torch.float64) * 0.4,
        torch.randn((8,), generator=gen, dtype=torch.float64) * 0.3,
        torch.randn((1, 8), generator=gen, dtype=torch.float64) * 0.4,
        torch.zeros((1,), dtype=torch.float64),
    ]
    # Duplicate first 2 neurons in layer 1 with tiny jitter:
    ws[0][2:4] = ws[0][0:2] + 0.005
    ws[1][2:4] = ws[1][0:2] - 0.004
    rep = propagate_multilayer_tanh_lipschitz_bounds(ws, domain_L=2.0, cluster_cos_tol=0.05, prune_tol=0.01)
    assert rep["soundness_holds"] is True
    assert rep["reduced_params"] < rep["orig_params"]
    assert rep["observed_grid_sup_error"] <= rep["certified_sup_bound"] + 1e-12


def test_wavelet_and_adaptive_wcrd_containers_roundtrip():
    rng = np.random.default_rng(19)
    sig = rng.standard_normal(64)
    for wv in ("haar", "db4"):
        c = dwt1d_orthogonal(sig, wavelet=wv)
        assert abs(float(np.linalg.norm(c) - np.linalg.norm(sig))) < 1e-12  # Parseval isometry!
        rec = idwt1d_orthogonal(c, wavelet=wv)
        assert float(np.max(np.abs(rec - sig))) < 1e-12

    # Check Hermite orthonormality on [-8, 8]:
    xg = np.linspace(-8.0, 8.0, 2001)
    dx = xg[1] - xg[0]
    psi = eval_hermite_functions_1d(xg, 4, alpha=1.2)
    gram = (psi @ psi.T) * dx
    assert float(np.max(np.abs(gram - np.eye(5)))) < 1e-4

    # Roundtrip all new WCRD container types:
    xq = np.array([-1.5, 0.0, 1.25])
    b_four = encode_self_contained_repr("fourier_int16", domain_half_width=2.0, coeffs=np.array([0.2, 0.5, -0.3, 0.1, 0.4]))
    assert decode_self_contained_repr(b_four)["eval"](xq).shape == (3,)

    b_herm = encode_self_contained_repr("hermite_int16", domain_half_width=2.0, coeffs=np.array([0.8, -0.2, 0.3]), hermite_alpha=1.5)
    assert decode_self_contained_repr(b_herm)["eval"](xq).shape == (3,)

    kx = np.array([-2.0, -0.4, 0.5, 2.0])
    ky = np.array([0.5, -0.2, 0.9, 0.1])
    kdy = np.array([-0.4, 1.0, -0.5, 0.0])
    b_pwl = encode_self_contained_repr("pwlinear_int16", domain_half_width=2.0, knots_x=kx, knots_y=ky)
    assert decode_self_contained_repr(b_pwl)["eval"](xq).shape == (3,)

    b_ch = encode_self_contained_repr("cubic_hermite_int16", domain_half_width=2.0, knots_x=kx, knots_y=ky, knots_dy=kdy)
    assert decode_self_contained_repr(b_ch)["eval"](xq).shape == (3,)

    b_db4 = encode_self_contained_repr("db4_wavelet_int16", domain_half_width=2.0, coeffs=dwt1d_orthogonal(sig, "db4"), wavelet_grid_n=64, wavelet_keep_k=12)
    assert decode_self_contained_repr(b_db4)["eval"](xq).shape == (3,)

    tnet = TanhMLP1D.from_numbers(w1=[Fraction(3, 2), -2], b1=[Fraction(1, 3), -1], w2=[4, Fraction(-5, 2)], b2=Fraction(1, 4))
    b_trat = encode_self_contained_repr("tanh1d_rat", domain_half_width=2.0, tanh_net=tnet)
    assert decode_self_contained_repr(b_trat)["tanh_net"] == tnet
    b_tf16 = encode_self_contained_repr("tanh1d_fp16", domain_half_width=2.0, tanh_net=tnet)
    assert np.allclose(decode_self_contained_repr(b_tf16)["eval"](xq), tnet.eval_f64(xq), atol=1e-2)


def test_rootsum_lean_certificate_generation_pure_python():
    # Exact Lazard-Rioboo-Trager antiderivative of 1/(x^3 + x + 1):
    ing = "1/(x**3 + x + 1)"
    anti = "RootSum((-3/31)*_t + _t**3 - 1/31, _t, _t*log(x - 62/9*_t**2 + 31/9*_t + 4/9))"
    rat_p, rs_terms = parse_antiderivative_structure(anti, "x")
    assert rat_p == RatFnX.zero()
    assert len(rs_terms) == 1
    cert = build_rootsum_lean_certificate(ing, anti, "test_cubic_rs")
    assert cert.extension_degrees == (3,)
    assert "sorry" not in cert.lean_theorem_block.lower()
    assert "native_decide" not in cert.lean_theorem_block
    assert "scaledCompanionTracePolyXZ" in lean_rootsum_trace_prelude()

    # Hermite rational + log + RootSum combined case: `(x^4 + 2*x + 1)/((x + 1)^2*(x^3 + x + 1))`
    # Wait: let's check `1/(x + 1)^2 + 1/(x^3 + x + 1) = (x^3 + x + 1 + (x + 1)^2)/((x + 1)^2*(x^3 + x + 1)) = (x^3 + x^2 + 3*x + 2)/((x + 1)^2*(x^3 + x + 1))`
    ing2 = "(x**3 + x**2 + 3*x + 2)/((x + 1)**2*(x**3 + x + 1))"
    anti2 = "-1/(x + 1) + " + anti
    cert2 = build_rootsum_lean_certificate(ing2, anti2, "test_hermite_rs")
    assert cert2.num_rootsum_terms == 1
    assert "sorry" not in cert2.lean_theorem_block.lower()
