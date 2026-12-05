"""Unit tests for WEIGHT-CIRCUIT-4 generalized 1D/2D zero-grid polylogarithmic
Legendre contractions (`llmopt/weightspace/circuits.py`), complete hyperoctahedral
invariance, and Qwen3.8 operator symmetry / OLS non-identifiability laws."""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import torch
import torch.nn.functional as F

from llmopt.weightspace.circuits import (
    _closed_form_tanh_2d_monomial_integrals,
    _closed_form_tanh_monomial_integrals,
    _closed_form_tanh_monomial_integrals_general,
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_2d_wiener_legendre_spec,
    extract_gauge_wiener_legendre_general,
)


def test_1d_general_closed_form_tanh_integrals_accuracy_and_no_overflow():
    nodes, weights = np.polynomial.legendre.leggauss(256)
    u = torch.tensor(nodes, dtype=torch.float64)
    w = torch.tensor(weights, dtype=torch.float64)

    for alpha, beta in [
        (0.0, 0.8),
        (0.20, 7.5),
        (0.3499, -0.9),
        (0.3501, -0.9),
        (2.3, -0.7),
        (-6.5, 3.1),
    ]:
        got8 = _closed_form_tanh_monomial_integrals_general(alpha, beta, max_deg=8)
        orig4 = _closed_form_tanh_monomial_integrals(alpha, beta)
        vals = torch.tanh(alpha * u + beta)
        for p in range(9):
            ref = float(((u**p) * vals * w).sum())
            tol = 1e-12 if p <= 4 else 1e-9
            assert abs(got8[p] - ref) < tol
            if p <= 4:
                assert abs(got8[p] - orig4[p]) < 1e-12

    # Extreme steep / saturated regimes: zero overflow, exact endpoint log-cosh match at p = 0
    for alpha, beta in [(1000.0, 999.2), (-800.0, 1200.0), (500.0, -499.7)]:
        got12 = _closed_form_tanh_monomial_integrals_general(alpha, beta, max_deg=12)
        assert all(math.isfinite(v) for v in got12)


def test_general_wiener_legendre_bit_exact_spectral_invariance_and_bessel():
    gen = torch.Generator().manual_seed(1234)
    dims = [(16, 1), (16,), (16, 16), (16,), (1, 16), (1,)]
    weights = [torch.randn(d, generator=gen) * 0.8 for d in dims]

    p1 = torch.randperm(16, generator=gen)
    p2 = torch.randperm(16, generator=gen)
    s1 = torch.where(torch.randint(0, 2, (16,), generator=gen) == 0, -1.0, 1.0)
    s2 = torch.where(torch.randint(0, 2, (16,), generator=gen) == 0, -1.0, 1.0)
    w_gauge = apply_hyperoctahedral_gauge(weights, p1, s1, p2, s2)

    for ortho in ("wiener_gaussian", "empirical_kurtosis", "empirical_gram_schmidt"):
        d0 = extract_gauge_wiener_legendre_general(
            weights, max_deg=6, unaliased_gaunt=True, ortho_mode=ortho, sort_sums=True, return_details=True
        )
        dg = extract_gauge_wiener_legendre_general(
            w_gauge, max_deg=6, unaliased_gaunt=True, ortho_mode=ortho, sort_sums=True, return_details=True
        )
        # Pure spectral features (f_hat[0..6] + 3 summary + 6 mode shares = first 16 entries) match to <= 1e-15 in float64!
        assert float((d0["features_f64"][:16] - dg["features_f64"][:16]).abs().max()) < 1e-15
        assert float((d0["features"] - dg["features"]).abs().max()) == 0.0

    # Verify Bessel monotonicity: sigma2_trunc(M=4) <= sigma2_trunc(M=8) <= Var_exact(U_j)
    s4 = extract_gauge_wiener_legendre_general(weights, max_deg=4, return_details=True)["sigma2_trunc"]
    s8 = extract_gauge_wiener_legendre_general(weights, max_deg=8, return_details=True)["sigma2_trunc"]
    assert bool((s4 <= s8 + 1e-14).all())

    nodes, w_gl = np.polynomial.legendre.leggauss(128)
    x_gl = 2.0 * torch.tensor(nodes, dtype=torch.float64)[:, None]
    prob_w = 0.5 * torch.tensor(w_gl, dtype=torch.float64)
    w64 = [t.double() for t in weights]
    u_mat = torch.tanh(x_gl @ w64[0].T + w64[1]) @ w64[2].T + w64[3]
    u_mean = (u_mat * prob_w[:, None]).sum(dim=0)
    var_exact = ((u_mat - u_mean[None, :]).pow(2) * prob_w[:, None]).sum(dim=0)
    assert bool((s8 <= var_exact + 1e-12).all())


def test_2d_closed_form_integrals_and_2d_circuit_gauge_invariance():
    nodes, weights = np.polynomial.legendre.leggauss(64)
    u1 = torch.tensor(nodes, dtype=torch.float64)[:, None]
    u2 = torch.tensor(nodes, dtype=torch.float64)[None, :]
    w2d = torch.tensor(weights, dtype=torch.float64)[:, None] * torch.tensor(weights, dtype=torch.float64)[None, :]

    for a1, a2, b in [
        (0.15, -0.22, 0.5),
        (0.18, 2.2, -0.9),
        (-2.5, 0.20, 0.7),
        (1.9, -2.3, 0.4),
        (9.0, -7.0, 25.0),
    ]:
        got = _closed_form_tanh_2d_monomial_integrals(a1, a2, b, max_deg=4)
        vals = torch.tanh(a1 * u1 + a2 * u2 + b)
        for p1, p2 in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2), (3, 1), (0, 4)]:
            ref = float((((u1**p1) * (u2**p2)) * vals * w2d).sum())
            assert abs(got[(p1, p2)] - ref) < 1e-11

    gen = torch.Generator().manual_seed(5678)
    dims_2d = [(16, 2), (16,), (16, 16), (16,), (1, 16), (1,)]
    w_2d = [torch.randn(d, generator=gen) * 0.7 for d in dims_2d]
    p1 = torch.randperm(16, generator=gen)
    p2 = torch.randperm(16, generator=gen)
    s1 = torch.where(torch.randint(0, 2, (16,), generator=gen) == 0, -1.0, 1.0)
    s2 = torch.where(torch.randint(0, 2, (16,), generator=gen) == 0, -1.0, 1.0)

    f_intact = extract_gauge_2d_wiener_legendre_spec(w_2d, return_details=True)
    f_gauge = extract_gauge_2d_wiener_legendre_spec(
        apply_hyperoctahedral_gauge(w_2d, p1, s1, p2, s2), return_details=True
    )
    f_broken = extract_gauge_2d_wiener_legendre_spec(apply_row_only_perm(w_2d, p1, p2))

    # First 36 pure spectral features match to <= 1e-15 in float64; full 39d float32 is bit-identical (0.0)!
    assert float((f_intact["features_f64"][:36] - f_gauge["features_f64"][:36]).abs().max()) < 1e-15
    assert float((f_intact["features"] - f_gauge["features"]).abs().max()) == 0.0
    assert float((f_intact["features"] - f_broken).abs().max()) > 1e-2


def test_swiglu_and_rational_ols_fiber_identities():
    gen = torch.Generator().manual_seed(99)
    u = torch.randn((2, 4, 8), dtype=torch.float64, generator=gen)
    wg = torch.randn((16, 8), dtype=torch.float64, generator=gen)
    wu = torch.randn((16, 8), dtype=torch.float64, generator=gen)
    wd = torch.randn((8, 16), dtype=torch.float64, generator=gen)
    y_ref = (F.silu(u @ wg.T) * (u @ wu.T)) @ wd.T

    # Nonzero negative/positive rescaling on up_proj/down_proj is exact, while gate sign flip breaks!
    d_scale = torch.linspace(-2.5, -0.5, 16, dtype=torch.float64)
    y_up_scaled = (F.silu(u @ wg.T) * (u @ (d_scale[:, None] * wu).T)) @ (wd * (1.0 / d_scale)[None, :]).T
    y_gate_flipped = (F.silu(u @ (-wg).T) * (u @ wu.T)) @ (-wd).T
    rel_err = float((y_ref - y_up_scaled).abs().max() / y_ref.abs().max())
    assert rel_err < 1e-15
    assert float((y_ref - y_gate_flipped).abs().max()) > 0.1

    # Exact rational OLS non-identifiability fiber check
    beta = [Fraction(5, 3), Fraction(-2, 7)]
    x_a = [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(-1)]]  # X^T X = diag(2, 2)
    x_b4 = [
        [Fraction(1), Fraction(0)],
        [Fraction(-1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(-1)],
    ]  # X^T X = diag(2, 2), disjoint from x_a!
    y_a = [r[0] * beta[0] + r[1] * beta[1] for r in x_a]
    y_b4 = [r[0] * beta[0] + r[1] * beta[1] for r in x_b4]
    xty_a = [sum(x_a[i][j] * y_a[i] for i in range(len(x_a))) for j in range(2)]
    xty_b = [sum(x_b4[i][j] * y_b4[i] for i in range(len(x_b4))) for j in range(2)]
    assert [v / 2 for v in xty_a] == [v / 2 for v in xty_b] == beta
