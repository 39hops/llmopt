"""Regression tests for computational exactness fixes, formal equivalence
verification (SAT/UNSAT/UNKNOWN), hyperoctahedral gauge canonicalization +
bijective coset serialization, and WEIGHT-CIRCUIT-3 zero-grid invariants."""
from __future__ import annotations

from fractions import Fraction
import math

import mpmath
import numpy as np
import pytest
import torch

from llmopt.backends.intbirth_native import _as_i64, py_rdiv
from llmopt.equivalence_formal import (
    HyperoctahedralCanonResult,
    RationalLinearMLP,
    RationalReLU1DNet,
    Verdict,
    build_carry_lookahead_adder,
    build_ripple_carry_adder,
    canonical_poly_q,
    canonicalize_tanh_mlp_hyperoctahedral,
    check_sussmann_irreducibility,
    construct_grid_vanishing_polynomial,
    eval_poly_q,
    invert_hyperoctahedral_coset,
    schwartz_zippel_error_bound,
    verify_boolean_circuit_equivalence,
    verify_polynomial_equivalence,
    verify_rational_linear_equivalence,
    verify_rational_relu_1d_equivalence,
    verify_tanh_mlp_equivalence,
)
from llmopt.eval.equivalence import assert_logits_close
from llmopt.eval.stats import (
    pass_at_k,
    roc_auc_tie_aware,
    spearman_midrank,
    wilson_interval,
)
from llmopt.intmath import IntAdamW, rdiv
from llmopt.quantize.pack import pack_tensor, unpack_tensor
from llmopt.search.axiom_slots import equivalence as slot_equivalence
from llmopt.weightspace.circuits import (
    _closed_form_tanh_monomial_integrals,
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_algebraic_knot_spec,
    extract_gauge_circuit41_wiener_compact,
    extract_gauge_circuit_v3_fused,
    extract_gauge_polylog_legendre_spec,
    extract_gauge_wiener_legendre_spec,
)


def test_assert_logits_close_inf_nan_and_bfloat16():
    # Previously ref=+inf, opt=0.0 produced err=inf, bound=inf -> (err <= bound) == True!
    r_inf = assert_logits_close(np.array([float("inf"), 1.0]), np.array([0.0, 1.0]))
    assert not r_inf.equal
    assert "non-finite" in r_inf.detail

    r_both_inf = assert_logits_close(np.array([float("-inf")]), np.array([float("-inf")]))
    assert not r_both_inf.equal

    r_nan = assert_logits_close(np.array([float("nan")]), np.array([0.0]))
    assert not r_nan.equal

    r_empty = assert_logits_close(np.zeros((0, 4)), np.zeros((0, 4)))
    assert r_empty.equal

    # torch.bfloat16 support without TypeError on .numpy()
    bf_ref = torch.tensor([1.0, -2.0, 0.5], dtype=torch.bfloat16)
    bf_opt = bf_ref.clone()
    assert assert_logits_close(bf_ref, bf_opt).equal


def test_stats_nan_inf_and_expm1_guards():
    with pytest.raises(ValueError, match="finite"):
        spearman_midrank([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        roc_auc_tie_aware([0.1, float("inf"), 0.9], [0, 1, 1])
    with pytest.raises(ValueError):
        wilson_interval(5, 4)
    with pytest.raises(ValueError):
        wilson_interval(-1, 4)

    # Tiny pass@k precision: n=10^6, c=1, k=1 -> exact 1e-6 without catastrophic cancellation
    val = pass_at_k(1_000_000, 1, 1)
    assert math.isclose(val, 1e-6, rel_tol=1e-11)
    assert pass_at_k(10, 0, 3) == 0.0
    assert pass_at_k(10, 3, 0) == 0.0


def test_axiom_slots_certified_interval_disproof_and_branch_safety():
    # True algebraic/trig identity over C -> EQUIVALENT
    assert slot_equivalence("sin(2*x)", "2*sin(x)*cos(x)") == "EQUIVALENT"

    # Real-domain identity on (-1/2, 1/2) that SymPy leaves unsimplified over unrestricted C:
    # must return conservative UNDECIDED (never a false NOT_EQUIVALENT!)
    assert slot_equivalence("asin(2*x) + acos(2*x)", "pi/2") == "UNDECIDED"
    assert slot_equivalence("sqrt(1 - 4*x**2)", "sqrt(1 - 2*x)*sqrt(1 + 2*x)") == "UNDECIDED"

    # Distinct functions on (-1/5, 1/5): asin(2*x) vs 2*x (differ by (4/3)*x^3 ~ 9e-4 at 0.19)
    assert slot_equivalence("asin(2*x)", "2*x") == "NOT_EQUIVALENT"

    # Tiny nonzero constant 10^-20 (old 1e-7 threshold missed it as UNDECIDED; 35-digit iv catches it!)
    assert slot_equivalence("x + 1/10**20", "x") == "NOT_EQUIVALENT"

    # Out-of-domain real branch log(-1 - x**2) must never emit false NOT_EQUIVALENT
    assert slot_equivalence("log(-1 - x**2)", "I*pi + log(1 + x**2)") == "UNDECIDED"


def test_intmath_and_intbirth_overflow_and_nonfinite_guards():
    with pytest.raises(ValueError, match="non-finite"):
        _as_i64(np.array([float("inf")]))
    with pytest.raises(ValueError, match="non-finite"):
        _as_i64(np.array([float("nan")]))
    with pytest.raises(OverflowError):
        _as_i64(np.array([float(1 << 63)]))
    with pytest.raises(OverflowError):
        _as_i64(np.array([np.uint64(1 << 63)], dtype=np.uint64))

    with pytest.raises(ValueError):
        rdiv(torch.tensor([10], dtype=torch.int64), 0)
    with pytest.raises(OverflowError):
        rdiv(torch.tensor([-(1 << 63)], dtype=torch.int64), 2)
    with pytest.raises(OverflowError):
        py_rdiv(np.array([-(1 << 63)], dtype=np.int64), 2)

    # IntAdamW overflow guard on giant gradient instead of silent negative wrap -> isqrt clamp to 0
    w = torch.zeros((2,), dtype=torch.int64)
    opt = IntAdamW([w])
    with pytest.raises(OverflowError):
        opt.step([torch.tensor([1 << 35, 0], dtype=torch.int64)])


def test_pack_tensor_wide_span_no_uint32_wrap():
    # Span ~ 2^34 requires 35 bits (> 32), which previously wrapped uint32 silently
    w = torch.tensor([[0.0, float(1 << 33)], [-float(1 << 32), 12345.0]], dtype=torch.float32)
    packed, q, minc, bits, shape, _ = pack_tensor(w, k_step=2.0)
    assert 33 <= bits <= 62
    recon = unpack_tensor(packed, q, minc, bits, shape)
    assert torch.allclose(recon, w, rtol=1e-6, atol=1.0)


def test_rational_linear_gl_and_non_gl_equivalence():
    net_a = RationalLinearMLP.from_numbers(
        w1=[[Fraction(2, 3), Fraction(-1, 5)], [Fraction(1, 2), Fraction(3, 4)]],
        b1=[Fraction(1, 3), Fraction(-2, 7)],
        w2=[[Fraction(3, 2), Fraction(-4, 5)], [Fraction(1, 7), Fraction(5, 3)]],
        b2=[Fraction(-1, 2), Fraction(4, 9)],
        w3=[[Fraction(2, 5), Fraction(-3, 4)]],
        b3=[Fraction(7, 11)],
    )
    p1 = _frac_mat_id_like([[2, 1], [5, 3]])
    p2 = _frac_mat_id_like([[3, -2], [-1, 1]])
    net_b = net_a.apply_gl_gauge(p1, p2)
    v_eq = verify_rational_linear_equivalence(net_a, net_b)
    assert v_eq.verdict == Verdict.UNSAT
    assert v_eq.metadata["gl_orbit_compatible"] is True

    # Disjoint GL_2(Q)^2 orbits (different internal ranks!) computing the exact same zero map:
    # Net Z1 has W1=0, W2=0, W3=0 (ranks 0,0,0); Net Z2 has rank-1 W1, W2, W3 with W3 @ W2 == 0!
    z1 = RationalLinearMLP.from_numbers(
        w1=[[0], [0]], b1=[0, 0], w2=[[0, 0], [0, 0]], b2=[0, 0], w3=[[0, 0]], b3=[5]
    )
    z2 = RationalLinearMLP.from_numbers(
        w1=[[1], [0]], b1=[0, 0], w2=[[1, 0], [0, 0]], b2=[0, 0], w3=[[0, 1]], b3=[5]
    )
    v_disj = verify_rational_linear_equivalence(z1, z2)
    assert v_disj.verdict == Verdict.UNSAT
    assert v_disj.certificate_kind == "DISJOINT_GL_ORBIT_EXACT_AFFINE_COLLAPSE"
    assert v_disj.metadata["gl_orbit_compatible"] is False

    # Micro-perturbation -> SAT with exact rational witness
    z3 = RationalLinearMLP.from_numbers(
        w1=[[1], [0]], b1=[0, 0], w2=[[1, 0], [0, 0]], b2=[0, 0],
        w3=[[Fraction(1, 10**12), 1]], b3=[5],
    )
    v_sat = verify_rational_linear_equivalence(z1, z3)
    assert v_sat.verdict == Verdict.SAT
    assert z1.eval_exact(v_sat.witness) != z3.eval_exact(v_sat.witness)


def _frac_mat_id_like(rows):
    return [[Fraction(x) for x in r] for r in rows]


def test_polynomial_equivalence_and_grid_trap():
    # (x + y)^2 == x^2 + 2xy + y^2
    pa = canonical_poly_q({(2, 0): 1, (1, 1): 2, (0, 2): 1}, 2)
    pb = canonical_poly_q({(2, 0): 1, (1, 1): 2, (0, 2): 1}, 2)
    assert verify_polynomial_equivalence(pa, pb, 2).verdict == Verdict.UNSAT

    # Finite-grid trap: P(x) vanishes on ALL 11 integer points {-5, ..., 5} (100% observational match!)
    grid = list(range(-5, 6))
    p_trap = construct_grid_vanishing_polynomial(grid)
    for g in grid:
        assert eval_poly_q(p_trap, [Fraction(g)]) == 0
    v = verify_polynomial_equivalence(p_trap, {}, 1)
    assert v.verdict == Verdict.SAT
    assert eval_poly_q(p_trap, v.witness) != 0
    assert schwartz_zippel_error_bound(11, 11) == Fraction(1, 1)


def test_rational_relu_monomial_and_non_monomial_equivalence():
    # 1. Monomial gauge twin on 1 -> 3 -> 2 -> 1 ReLU network
    net = RationalReLU1DNet.from_numbers(
        weights=[
            [[Fraction(3, 2)], [Fraction(-5, 4)], [Fraction(1, 3)]],
            [[Fraction(2, 5), Fraction(-3, 7), Fraction(4, 3)], [Fraction(-1, 2), Fraction(5, 6), Fraction(1, 4)]],
            [[Fraction(3, 4), Fraction(-2, 3)]],
        ],
        biases=[
            [Fraction(-1, 2), Fraction(2, 3), Fraction(1, 5)],
            [Fraction(1, 4), Fraction(-3, 5)],
            [Fraction(1, 7)],
        ],
    )
    twin = net.apply_monomial_gauge(
        perms=[[2, 0, 1], [1, 0]],
        scales=[[Fraction(7, 3), Fraction(2, 9), Fraction(5, 2)], [Fraction(3, 8), Fraction(11, 4)]],
    )
    assert verify_rational_relu_1d_equivalence(net, twin, -4, 4).verdict == Verdict.UNSAT

    # 2. Non-monomial functional equivalence: ReLU(x - 3/7) - ReLU(-(x - 3/7)) + 3/7 == x
    # vs ReLU(x + 5/11) - ReLU(-(x + 5/11)) - 5/11 == x (disjoint kink locations, same linear identity!)
    id_a = RationalReLU1DNet.from_numbers(
        weights=[[[1], [-1]], [[1, -1]]],
        biases=[[Fraction(-3, 7), Fraction(3, 7)], [Fraction(3, 7)]],
    )
    id_b = RationalReLU1DNet.from_numbers(
        weights=[[[1], [-1]], [[1, -1]]],
        biases=[[Fraction(5, 11), Fraction(-5, 11)], [Fraction(-5, 11)]],
    )
    assert verify_rational_relu_1d_equivalence(id_a, id_b, -10, 10).verdict == Verdict.UNSAT

    # 3. Narrow tent spike supported ONLY on (1/1000, 3/1000) missed by coarse grids -> exact SAT at x*=1/500!
    spike = RationalReLU1DNet.from_numbers(
        weights=[[[1], [1], [1]], [[1, -2, 1]]],
        biases=[[Fraction(-1, 1000), Fraction(-2, 1000), Fraction(-3, 1000)], [0]],
    )
    zero_net = RationalReLU1DNet.from_numbers(weights=[[[0]], [[0]]], biases=[[0], [0]])
    v_spike = verify_rational_relu_1d_equivalence(spike, zero_net, -1, 1)
    assert v_spike.verdict == Verdict.SAT
    assert v_spike.witness == Fraction(1, 500)
    assert v_spike.residual == Fraction(1, 1000)


def test_hyperoctahedral_canon_coset_roundtrip_and_sussmann_reduction():
    g = torch.Generator().manual_seed(20261203)
    w = [
        torch.randn((16, 1), generator=g),
        torch.randn((16,), generator=g),
        torch.randn((16, 16), generator=g),
        torch.randn((16,), generator=g),
        torch.randn((1, 16), generator=g),
        torch.randn((1,), generator=g),
    ]
    c_orig: HyperoctahedralCanonResult = canonicalize_tanh_mlp_hyperoctahedral(w)
    assert c_orig.stabilizer_order == 1
    assert math.isclose(c_orig.coset_bits_capacity, 2 * math.log2(math.factorial(16)) + 32, abs_tol=1e-12)

    # Bit-exact reconstruction from (canonical_weights, coset_index) -> original weights!
    w_rec = invert_hyperoctahedral_coset(c_orig.canonical_weights, c_orig.coset_index)
    for orig_t, rec_t in zip(w, w_rec):
        assert torch.equal(orig_t, rec_t)

    # Apply random hyperoctahedral gauge -> identical canonical representative!
    p1 = torch.randperm(16, generator=g)
    s1 = torch.tensor([1 if i % 2 == 0 else -1 for i in range(16)], dtype=torch.float32)
    p2 = torch.randperm(16, generator=g)
    s2 = torch.tensor([-1 if i % 3 == 0 else 1 for i in range(16)], dtype=torch.float32)
    w_gauged = apply_hyperoctahedral_gauge(w, p1, s1, p2, s2)
    c_gauged = canonicalize_tanh_mlp_hyperoctahedral(w_gauged)
    for ca, cb in zip(c_orig.canonical_weights, c_gauged.canonical_weights):
        assert torch.equal(ca, cb)
    assert verify_tanh_mlp_equivalence(w, w_gauged).verdict == Verdict.UNSAT

    # Sussmann reducible counterexample: split neuron 0 in half across two collinear units!
    # Disjoint hyperoctahedral orbits, yet IDENTICAL real-analytic function on all of R!
    w_red_a = [
        torch.tensor([[1.5], [-0.7]], dtype=torch.float64),
        torch.tensor([0.25, -0.4], dtype=torch.float64),
        torch.tensor([[0.8, -0.5], [0.0, 1.2]], dtype=torch.float64),
        torch.tensor([0.1, -0.3], dtype=torch.float64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),  # unit 1 in L2 has zero outgoing w3!
        torch.tensor([0.05], dtype=torch.float64),
    ]
    w_red_b = [
        torch.tensor([[1.5], [1.5], [-0.7]], dtype=torch.float64),  # split unit 0 into 0.3 + 0.5!
        torch.tensor([0.25, 0.25, -0.4], dtype=torch.float64),
        torch.tensor([[0.3, 0.5, -0.5], [9.9, -4.2, 7.7]], dtype=torch.float64),
        torch.tensor([0.1, 0.88], dtype=torch.float64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([0.05], dtype=torch.float64),
    ]
    irr_a, _ = check_sussmann_irreducibility(w_red_a)
    assert not irr_a
    v_suss = verify_tanh_mlp_equivalence(w_red_a, w_red_b)
    assert v_suss.verdict == Verdict.UNSAT
    assert v_suss.certificate_kind == "SUSSMANN_REDUCTION_IDENTITY"

    # Row-only wiring destruction -> certified interval SAT counterexample!
    w_broken = apply_row_only_perm(w, p1, p2)
    v_brk = verify_tanh_mlp_equivalence(w, w_broken)
    assert v_brk.verdict == Verdict.SAT


def test_boolean_circuit_tseitin_dpll_adders():
    # 8-bit Ripple-Carry == 8-bit Carry-Lookahead over all 2^16 = 65,536 input pairs!
    rca8 = build_ripple_carry_adder(8)
    cla8 = build_carry_lookahead_adder(8)
    v_eq = verify_boolean_circuit_equivalence(rca8, cla8)
    assert v_eq.verdict == Verdict.UNSAT

    # Subtle carry fault at bit 5 -> DPLL finds exact 16-bit counterexample immediately!
    rca8_bug = build_ripple_carry_adder(8, bug_bit=5)
    v_bug = verify_boolean_circuit_equivalence(rca8_bug, cla8)
    assert v_bug.verdict == Verdict.SAT
    assert rca8_bug.eval_bits(v_bug.witness) != cla8.eval_bits(v_bug.witness)


def test_weight_circuit_v3_closed_form_polylog_and_gauge_invariance():
    # 1. Verify _closed_form_tanh_monomial_integrals matches mpmath.quad to < 1e-14 across regimes!
    mpmath.mp.dps = 40
    for alpha, beta in [(0.0, 0.7), (0.08, -0.2), (0.19, 1.8), (1.35, -0.45), (-3.7, 1.2), (6.0, 0.0)]:
        closed = _closed_form_tanh_monomial_integrals(alpha, beta)
        for p in range(5):
            ref = float(mpmath.quad(lambda u: (u ** p) * mpmath.tanh(alpha * u + beta), [-1, 1]))
            assert abs(closed[p] - ref) < 1e-13, f"mismatch at {(alpha, beta, p)}: {closed[p]} vs {ref}"

    # 2. Verify exact hyperoctahedral gauge invariance of Tier A, Tier B, and Fused v3!
    g = torch.Generator().manual_seed(42)
    w = [
        torch.randn((16, 1), generator=g),
        torch.randn((16,), generator=g),
        torch.randn((16, 16), generator=g),
        torch.randn((16,), generator=g),
        torch.randn((1, 16), generator=g),
        torch.randn((1,), generator=g),
    ]
    p1 = torch.randperm(16, generator=g)
    s1 = torch.tensor([-1 if i % 2 else 1 for i in range(16)], dtype=torch.float32)
    p2 = torch.randperm(16, generator=g)
    s2 = torch.tensor([1 if i % 3 else -1 for i in range(16)], dtype=torch.float32)
    wg = apply_hyperoctahedral_gauge(w, p1, s1, p2, s2)
    wr = apply_row_only_perm(w, p1, p2)

    for fn in (
        extract_gauge_algebraic_knot_spec,
        extract_gauge_polylog_legendre_spec,
        extract_gauge_wiener_legendre_spec,
        extract_gauge_circuit41_wiener_compact,
        extract_gauge_circuit_v3_fused,
    ):
        fa = fn(w)
        fg = fn(wg)
        fr = fn(wr)
        assert torch.allclose(fa, fg, atol=1e-6, rtol=1e-6)
        assert not torch.allclose(fa, fr, atol=1e-3, rtol=1e-3)
