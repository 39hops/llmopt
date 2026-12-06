"""Unit tests for `llmopt/weightspace/reduction.py`, corrected x^5 Legendre expansion,
and non-strict Bessel lower-bound properties.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch

from llmopt.equivalence_formal import RationalLinearMLP, Verdict
from llmopt.weightspace.circuits import (
    _legendre_polys_rational,
    apply_hyperoctahedral_gauge,
    extract_gauge_wiener_legendre_general,
)
from llmopt.weightspace.reduction import (
    TanhMLP1D,
    combine_dual_output_exact,
    combine_linear_combination_exact,
    decode_self_contained_repr,
    encode_self_contained_repr,
    git_rebasin_align_1d_tanh_2layer,
    lean_tanh_prelude,
    reduce_rational_linear_mlp,
    reduce_tanh_mlp_exact,
    verify_tanh_1d_difference_iv,
)


def test_exact_sussmann_tanh_reduction_and_odd_parity():
    # 3*tanh(2x+1) + 5*tanh(2x+1) - 4*tanh(-2x-1) + 0*tanh(7x+2) + 9*tanh(0*x+0)
    #   + (5/2)*tanh(3x-1) - (5/2)*tanh(3x-1) + 1/2
    # == 12*tanh(2x+1) + 1/2
    net = TanhMLP1D.from_numbers(
        w1=[2, 2, -2, 7, 0, 3, 3],
        b1=[1, 1, -1, 2, 0, -1, -1],
        w2=[3, 5, -4, 0, 9, Fraction(5, 2), Fraction(-5, 2)],
        b2=Fraction(1, 2),
    )
    cert = reduce_tanh_mlp_exact(net, theorem_name="thm_check")
    assert cert.reduced.hidden_dim == 1
    assert cert.reduced.w1 == (Fraction(2),)
    assert cert.reduced.b1 == (Fraction(1),)
    assert cert.reduced.w2 == (Fraction(12),)
    assert cert.reduced.b2 == Fraction(1, 2)
    assert cert.pruned_zero_out == 1
    assert cert.folded_constant_units == 1
    assert cert.cancelled_zero_sum_groups == 1

    iv = verify_tanh_1d_difference_iv(net, cert.reduced)
    assert iv.verdict == Verdict.UNSAT
    xg = np.linspace(-2.5, 2.5, 129)
    np.testing.assert_allclose(net.eval_f64(xg), cert.reduced.eval_f64(xg), rtol=0.0, atol=1e-14)
    assert "sorry" not in (lean_tanh_prelude() + cert.lean_theorem).lower()


def test_near_collinear_negative_control_refuted_by_interval_verifier():
    net_orig = TanhMLP1D.from_numbers(w1=[2, 2], b1=[1, Fraction(51, 50)], w2=[3, 5], b2=0)
    cert = reduce_tanh_mlp_exact(net_orig)
    assert cert.reduced.hidden_dim == 2  # must NOT merge 1.0 and 1.02!

    naive_merged = TanhMLP1D.from_numbers(w1=[2], b1=[Fraction(101, 100)], w2=[8], b2=0)
    iv = verify_tanh_1d_difference_iv(net_orig, naive_merged)
    assert iv.verdict == Verdict.SAT
    assert iv.witness is not None


def test_rational_linear_rank_reduction_exact_over_q():
    # Rank-1 3 -> 4 -> 4 -> 2 linear network reduced to 3 -> 1 -> 1 -> 2
    w1 = [[1, 2, -1], [2, 4, -2], [-1, -2, 1], [3, 6, -3]]
    b1 = [1, 0, -1, 2]
    w2 = [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]]
    b2 = [0, 1, -1, 0]
    w3 = [[1, -1, 2, 0], [0, 2, -1, 1]]
    b3 = [Fraction(1, 3), Fraction(-2, 5)]
    orig = RationalLinearMLP(
        [[Fraction(v) for v in r] for r in w1],
        [Fraction(v) for v in b1],
        [[Fraction(v) for v in r] for r in w2],
        [Fraction(v) for v in b2],
        [[Fraction(v) for v in r] for r in w3],
        b3,
    )
    red, meta = reduce_rational_linear_mlp(orig)
    assert meta["exact_end_to_end_rank"] == 1
    assert meta["reduced_hidden_dims"] == (1, 1)
    assert meta["equivalence_verdict"] == "UNSAT"
    assert meta["reduced_params"] < meta["orig_params"]


def test_objectives_a_and_b_exact_shared_trunk_and_sum():
    net_f = TanhMLP1D.from_numbers(w1=[2, 3, 5], b1=[1, -1, 2], w2=[4, -2, 1], b2=1)
    net_g = TanhMLP1D.from_numbers(w1=[-2, 3, 7], b1=[-1, -1, -3], w2=[-5, 2, 3], b2=-1)

    # Objective A: preserve (f, g) independently using 4 unique canonical rays instead of 6!
    dual, meta_a = combine_dual_output_exact(net_f, net_g)
    assert dual.hidden_dim == 4
    assert meta_a["shared_ray_count"] == 2
    assert verify_tanh_1d_difference_iv(net_f, dual.extract_head(0)).verdict == Verdict.UNSAT
    assert verify_tanh_1d_difference_iv(net_g, dual.extract_head(1)).verdict == Verdict.UNSAT

    # Objective B: f + g cancels the 3x-1 ray (-2 + 2 == 0) and merges 2x+1 (4 + 5 == 9)!
    cert_sum = combine_linear_combination_exact(net_f, net_g)
    assert cert_sum.reduced.hidden_dim == 3
    xg = np.linspace(-2.0, 2.0, 65)
    np.testing.assert_allclose(
        net_f.eval_f64(xg) + net_g.eval_f64(xg),
        cert_sum.reduced.eval_f64(xg),
        rtol=0.0,
        atol=1e-14,
    )


def test_git_rebasin_hyperoctahedral_recovers_gauge_twin():
    gen = torch.Generator().manual_seed(42)
    h = 8
    wa = [
        torch.randn((h, 1), generator=gen),
        torch.randn((h,), generator=gen),
        torch.randn((h, h), generator=gen),
        torch.randn((h,), generator=gen),
        torch.randn((1, h), generator=gen),
        torch.zeros((1,)),
    ]
    # Perturb by a signed permutation on Layer 1 only (exact single-step Hungarian test)
    p1 = torch.tensor([3, 0, 7, 2, 5, 1, 6, 4], dtype=torch.long)
    s1 = torch.tensor([-1, 1, -1, 1, 1, -1, 1, -1], dtype=torch.long)
    p2 = torch.arange(h, dtype=torch.long)
    s2 = torch.ones((h,), dtype=torch.long)
    wb = apply_hyperoctahedral_gauge(wa, p1, s1, p2, s2)
    wb_aligned = git_rebasin_align_1d_tanh_2layer(wa, wb, n_iters=6)

    xg = torch.linspace(-2.0, 2.0, 64)[:, None].double()
    w_mid = [0.5 * (a.double() + b.double()) for a, b in zip(wa, wb_aligned)]
    fa = (torch.tanh(torch.tanh(xg @ wa[0].double().T + wa[1].double()) @ wa[2].double().T + wa[3].double()) @ wa[4].double().T)[:, 0]
    fm = (torch.tanh(torch.tanh(xg @ w_mid[0].T + w_mid[1]) @ w_mid[2].T + w_mid[3]) @ w_mid[4].T)[:, 0]
    assert float((fa - fm).abs().max()) < 1e-12


def test_wcrd_self_contained_containers_roundtrip():
    gen = torch.Generator().manual_seed(123)
    ws = [
        torch.randn((6, 1), generator=gen, dtype=torch.float32),
        torch.randn((6,), generator=gen, dtype=torch.float32),
        torch.randn((6, 6), generator=gen, dtype=torch.float32),
        torch.randn((6,), generator=gen, dtype=torch.float32),
        torch.randn((1, 6), generator=gen, dtype=torch.float32),
        torch.randn((1,), generator=gen, dtype=torch.float32),
    ]
    blob_coset = encode_self_contained_repr("canon_fp32_coset", domain_half_width=2.0, weights=ws)
    dec_coset = decode_self_contained_repr(blob_coset)
    assert all(torch.equal(a, b) for a, b in zip(ws, dec_coset["weights"]))

    blob_leg = encode_self_contained_repr(
        "legendre_int16", domain_half_width=2.0, coeffs=np.array([0.5, -0.25, 0.1, 0.0, -0.05])
    )
    dec_leg = decode_self_contained_repr(blob_leg)
    vals = dec_leg["eval"](np.array([-2.0, 0.0, 2.0]))
    assert vals.shape == (3,) and np.all(np.isfinite(vals))


def test_corrected_x5_legendre_identity_and_non_strict_bessel_zero_tail():
    polys = _legendre_polys_rational(5)
    # Verify x^5 == (8*P_5 + 28*P_3 + 27*P_1) / 63 (where 28/63 == 4/9, NOT 28/45)
    acc = [Fraction(0)] * 6
    for deg, coeff in ((1, Fraction(27, 63)), (3, Fraction(4, 9)), (5, Fraction(8, 63))):
        for k, pk in enumerate(polys[deg]):
            acc[k] += coeff * pk
    assert acc == [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]

    # Non-strict Bessel bound: when W2 == 0, U_j(u) is constant => Var(U_j) == 0 == sigma_{j,<=4}^2 (exact equality!)
    ws_const = [
        torch.ones((4, 1)),
        torch.zeros((4,)),
        torch.zeros((4, 4)),
        torch.ones((4,)),
        torch.ones((1, 4)),
        torch.zeros((1,)),
    ]
    det = extract_gauge_wiener_legendre_general(ws_const, max_deg=4, return_details=True)
    assert float(det["sigma2_trunc"].abs().max()) == 0.0


def test_hungarian_matches_exact_brute_force_5x5():
    import itertools
    from llmopt.weightspace.reduction import _linear_sum_assignment_min

    rng = np.random.default_rng(20261205)
    for _ in range(25):
        cost = rng.standard_normal((5, 5))
        rows, cols = _linear_sum_assignment_min(cost)
        assert list(rows) == [0, 1, 2, 3, 4]
        assert sorted(cols.tolist()) == [0, 1, 2, 3, 4]
        got = float(cost[rows, cols].sum())
        best = min(float(sum(cost[i, p[i]] for i in range(5))) for p in itertools.permutations(range(5)))
        assert abs(got - best) < 1e-12
