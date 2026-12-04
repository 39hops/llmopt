"""Formal equivalence verification, weight-space gauge canonicalization, and
bijective coset serialization across five representation classes.

Separates five distinct notions of equivalence:
  1. Parameter identity (theta_1 == theta_2)
  2. Orbit equivalence (theta_2 = g . theta_1 under a declared symmetry group G)
  3. Functional equivalence (forall x in D: f_1(x) == f_2(x) over Q or R)
  4. Numerical / bitwise equivalence (matching IEEE-754 outputs on a floating-point type)
  5. Observational equivalence (matching outputs on a finite sample S subseteq D;
     NEVER sufficient by itself to prove global functional equivalence unless
     accompanied by an algebraic degree/cell completeness theorem).

Every verifier solves the refutation query:
    exists x in D : f_1(x) != f_2(x)
and returns a strict three-valued Verdict:
  - Verdict.SAT: concrete counterexample x_star in D, independently checked.
  - Verdict.UNSAT: sound formal proof of global equivalence over D.
  - Verdict.UNKNOWN: solver/precision/budget incomplete; never treated as UNSAT.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any


class Verdict(str, Enum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class EquivalenceVerdict:
    verdict: Verdict
    certificate_kind: str
    detail: str
    witness: Any = None
    residual: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# 1. Exact Rational Linear Networks (GL_H(Q)^2 + non-GL rank-deficient twins)
# ============================================================================

def _frac_mat(mat) -> list[list[Fraction]]:
    return [[Fraction(x) for x in row] for row in mat]


def _frac_vec(vec) -> list[Fraction]:
    return [Fraction(x) for x in vec]


def _matmul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(a)
    k = len(a[0]) if m else 0
    n = len(b[0]) if b else 0
    if len(b) != k:
        raise ValueError(f"Incompatible shapes ({m}, {k}) and ({len(b)}, {n})")
    out = [[Fraction(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for p in range(k):
            aip = a[i][p]
            if aip == 0:
                continue
            for j in range(n):
                out[i][j] += aip * b[p][j]
    return out


def _matvec_q(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    if len(a) == 0:
        return []
    if len(a[0]) != len(x):
        raise ValueError(f"Incompatible matrix-vector shapes ({len(a)}, {len(a[0])}) and ({len(x)},)")
    return [sum((row[j] * x[j] for j in range(len(x))), Fraction(0)) for row in a]


def _vecadd_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    return [x + y for x, y in zip(a, b)]


def _mat_inv_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact Gauss-Jordan inverse over Q; raises ValueError if singular."""
    n = len(a)
    aug = [
        [Fraction(a[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            raise ValueError("Matrix is singular over Q")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = Fraction(1, 1) / aug[col][col]
        for k in range(col, 2 * n):
            aug[col][k] *= inv_p
        for r in range(n):
            if r == col or aug[r][col] == 0:
                continue
            f = aug[r][col]
            for k in range(col, 2 * n):
                aug[r][k] -= f * aug[col][k]
    return [row[n:] for row in aug]


def _mat_rank_q(a: list[list[Fraction]]) -> int:
    if not a or not a[0]:
        return 0
    m, n = len(a), len(a[0])
    work = [[Fraction(x) for x in row] for row in a]
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, m) if work[i][col] != 0), None)
        if piv is None:
            continue
        work[r], work[piv] = work[piv], work[r]
        inv_p = Fraction(1, 1) / work[r][col]
        for k in range(col, n):
            work[r][k] *= inv_p
        for i in range(r + 1, m):
            f = work[i][col]
            if f != 0:
                for k in range(col, n):
                    work[i][k] -= f * work[r][k]
        r += 1
        if r == m:
            break
    return r


@dataclass(frozen=True)
class RationalLinearMLP:
    """3-layer affine network f(x) = W3(W2(W1 x + b1) + b2) + b3 over Q."""
    w1: list[list[Fraction]]
    b1: list[Fraction]
    w2: list[list[Fraction]]
    b2: list[Fraction]
    w3: list[list[Fraction]]
    b3: list[Fraction]

    @classmethod
    def from_numbers(cls, w1, b1, w2, b2, w3, b3) -> RationalLinearMLP:
        return cls(
            _frac_mat(w1), _frac_vec(b1),
            _frac_mat(w2), _frac_vec(b2),
            _frac_mat(w3), _frac_vec(b3),
        )

    def eval_exact(self, x: list[Fraction]) -> list[Fraction]:
        h1 = _vecadd_q(_matvec_q(self.w1, x), self.b1)
        h2 = _vecadd_q(_matvec_q(self.w2, h1), self.b2)
        return _vecadd_q(_matvec_q(self.w3, h2), self.b3)

    def end_to_end_affine(self) -> tuple[list[list[Fraction]], list[Fraction]]:
        w21 = _matmul_q(self.w2, self.w1)
        m = _matmul_q(self.w3, w21)
        c = _vecadd_q(_matvec_q(self.w3, _vecadd_q(_matvec_q(self.w2, self.b1), self.b2)), self.b3)
        return m, c

    def apply_gl_gauge(self, p1: list[list[Fraction]], p2: list[list[Fraction]]) -> RationalLinearMLP:
        """Exact GL_{H1}(Q) x GL_{H2}(Q) change of hidden basis."""
        p1_inv = _mat_inv_q(p1)
        p2_inv = _mat_inv_q(p2)
        return RationalLinearMLP(
            w1=_matmul_q(p1, self.w1),
            b1=_matvec_q(p1, self.b1),
            w2=_matmul_q(_matmul_q(p2, self.w2), p1_inv),
            b2=_matvec_q(p2, self.b2),
            w3=_matmul_q(self.w3, p2_inv),
            b3=list(self.b3),
        )

    def layer_ranks(self) -> tuple[int, int, int]:
        return (_mat_rank_q(self.w1), _mat_rank_q(self.w2), _mat_rank_q(self.w3))


def verify_rational_linear_equivalence(
    net_a: RationalLinearMLP, net_b: RationalLinearMLP
) -> EquivalenceVerdict:
    """Decide exists x in Q^d : net_a(x) != net_b(x) with exact completeness."""
    m_a, c_a = net_a.end_to_end_affine()
    m_b, c_b = net_b.end_to_end_affine()
    if len(m_a) != len(m_b) or (m_a and len(m_a[0]) != len(m_b[0])):
        raise ValueError("Output or input dimensions do not match")
    d_in = len(m_a[0]) if m_a else 0
    ranks_a = net_a.layer_ranks()
    ranks_b = net_b.layer_ranks()
    same_gl_ranks = ranks_a == ranks_b

    if m_a == m_b and c_a == c_b:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind=(
                "EXACT_AFFINE_COLLAPSE"
                if same_gl_ranks
                else "DISJOINT_GL_ORBIT_EXACT_AFFINE_COLLAPSE"
            ),
            detail=(
                f"Exact Q contraction (M, c) matches identically; "
                f"layer ranks A={ranks_a} vs B={ranks_b}"
            ),
            metadata={"ranks_a": ranks_a, "ranks_b": ranks_b, "gl_orbit_compatible": same_gl_ranks},
        )

    # Construct an exact rational counterexample x_star in Q^{d_in}
    if c_a != c_b:
        x_star = [Fraction(0) for _ in range(d_in)]
    else:
        diff_col = next(
            j
            for j in range(d_in)
            if any(m_a[i][j] != m_b[i][j] for i in range(len(m_a)))
        )
        x_star = [Fraction(1 if j == diff_col else 0) for j in range(d_in)]

    ya = net_a.eval_exact(x_star)
    yb = net_b.eval_exact(x_star)
    res = [ya[i] - yb[i] for i in range(len(ya))]
    assert any(r != 0 for r in res), "Internal soundness check failed on linear SAT witness"
    return EquivalenceVerdict(
        verdict=Verdict.SAT,
        certificate_kind="EXACT_RATIONAL_COUNTEREXAMPLE",
        detail=f"net_a(x*) != net_b(x*) at x*={x_star}",
        witness=x_star,
        residual=res,
        metadata={"ranks_a": ranks_a, "ranks_b": ranks_b},
    )


# ============================================================================
# 2. Exact Multivariate Polynomials over Q & Schwartz-Zippel / Grid Trap
# ============================================================================

Monomial = tuple[int, ...]
PolyDict = dict[Monomial, Fraction]


def canonical_poly_q(terms: dict[Monomial, int | Fraction], n_vars: int) -> PolyDict:
    out: PolyDict = {}
    for exp, coeff in terms.items():
        if len(exp) != n_vars:
            raise ValueError(f"Expected {n_vars}-tuple exponent, got {exp}")
        if any(e < 0 for e in exp):
            raise ValueError(f"Negative exponent in {exp}")
        fc = Fraction(coeff)
        if fc != 0:
            out[exp] = out.get(exp, Fraction(0)) + fc
            if out[exp] == 0:
                del out[exp]
    return out


def eval_poly_q(poly: PolyDict, point: list[Fraction]) -> Fraction:
    acc = Fraction(0)
    for exp, coeff in poly.items():
        term = coeff
        for xi, ei in zip(point, exp):
            if ei:
                term *= xi ** ei
        acc += term
    return acc


def _find_nonzero_point_q(diff_poly: PolyDict, n_vars: int) -> list[Fraction]:
    """Deterministic constructive root-avoiding witness for a nonzero polynomial over Q.

    Inductively views P(x_1, ..., x_n) as a univariate polynomial in x_1 whose
    coefficients are polynomials in (x_2, ..., x_n). A degree-d univariate nonzero
    polynomial has at most d roots, so at least one integer in {0, 1, ..., d} is
    guaranteed to keep the leading coefficient nonzero!
    """
    if not diff_poly:
        raise ValueError("Zero polynomial has no nonzero witness")
    if n_vars == 0:
        return []
    max_deg0 = max(exp[0] for exp in diff_poly)
    coeff_slice: PolyDict = {}
    for exp, c in diff_poly.items():
        if exp[0] == max_deg0:
            coeff_slice[exp[1:]] = coeff_slice.get(exp[1:], Fraction(0)) + c
    tail_pt = _find_nonzero_point_q(coeff_slice, n_vars - 1)
    # Specialize x_2..x_n = tail_pt; resulting univariate polynomial in x_1 has degree max_deg0
    for cand in range(max_deg0 + 1):
        pt = [Fraction(cand)] + tail_pt
        if eval_poly_q(diff_poly, pt) != 0:
            return pt
    raise RuntimeError("Unreachable: degree-d nonzero univariate vanished at d+1 points")


def verify_polynomial_equivalence(
    poly_a: PolyDict, poly_b: PolyDict, n_vars: int
) -> EquivalenceVerdict:
    diff: PolyDict = {}
    for exp, c in poly_a.items():
        diff[exp] = diff.get(exp, Fraction(0)) + Fraction(c)
    for exp, c in poly_b.items():
        diff[exp] = diff.get(exp, Fraction(0)) - Fraction(c)
    diff = {k: v for k, v in diff.items() if v != 0}
    if not diff:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind="CANONICAL_MONOMIAL_ZERO",
            detail="Canonical monomial difference over Q has 0 nonzero terms",
        )
    witness = _find_nonzero_point_q(diff, n_vars)
    res = eval_poly_q(poly_a, witness) - eval_poly_q(poly_b, witness)
    assert res != 0, "Internal soundness check failed on polynomial SAT witness"
    max_total_deg = max(sum(exp) for exp in diff)
    return EquivalenceVerdict(
        verdict=Verdict.SAT,
        certificate_kind="CONSTRUCTIVE_RATIONAL_WITNESS",
        detail=f"Nonzero degree-{max_total_deg} difference witnessed at {witness}",
        witness=witness,
        residual=res,
        metadata={"degree": max_total_deg, "nonzero_terms": len(diff)},
    )


def schwartz_zippel_error_bound(total_degree: int, grid_size: int) -> Fraction:
    """Upper bound d / |S| on false-equivalence probability for uniform draw from S^n."""
    if total_degree < 0 or grid_size <= 0:
        raise ValueError("Invalid degree or grid_size")
    return min(Fraction(1, 1), Fraction(total_degree, grid_size))


def construct_grid_vanishing_polynomial(grid_points: list[int | Fraction]) -> PolyDict:
    """Construct P(x) = prod_{g in grid_points} (x - g), which vanishes at EVERY point
    of grid_points (100% observational equivalence to 0 on S) while being nonzero of degree |S|."""
    coeffs: list[Fraction] = [Fraction(1)]
    for g in grid_points:
        gf = Fraction(g)
        nxt = [Fraction(0) for _ in range(len(coeffs) + 1)]
        for deg, c in enumerate(coeffs):
            nxt[deg] -= c * gf
            nxt[deg + 1] += c
        coeffs = nxt
    return {(deg,): c for deg, c in enumerate(coeffs) if c != 0}


# ============================================================================
# 3. Exact Piecewise-Linear Rational ReLU Verification on [L, U]
# ============================================================================

@dataclass(frozen=True)
class AffinePiece1D:
    lo: Fraction
    hi: Fraction
    slope: Fraction
    intercept: Fraction

    def eval_at(self, x: Fraction) -> Fraction:
        return self.slope * x + self.intercept


@dataclass(frozen=True)
class RationalReLU1DNet:
    """Arbitrary-depth 1D rational ReLU MLP: hidden layers have ReLU, output is linear."""
    weights: list[list[list[Fraction]]]
    biases: list[list[Fraction]]

    @classmethod
    def from_numbers(cls, weights, biases) -> RationalReLU1DNet:
        if len(weights) != len(biases) or len(weights) < 1:
            raise ValueError("Mismatched weights and biases")
        w_q = [_frac_mat(w) for w in weights]
        b_q = [_frac_vec(b) for b in biases]
        if len(w_q[0][0]) != 1 or len(w_q[-1]) != 1:
            raise ValueError("RationalReLU1DNet expects 1D scalar input and 1D scalar output")
        return cls(w_q, b_q)

    def eval_exact(self, x: Fraction) -> Fraction:
        cur = [Fraction(x)]
        for layer_idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            pre = _vecadd_q(_matvec_q(w, cur), b)
            if layer_idx + 1 < len(self.weights):
                cur = [v if v > 0 else Fraction(0) for v in pre]
            else:
                cur = pre
        return cur[0]

    def apply_monomial_gauge(
        self, perms: list[list[int]], scales: list[list[Fraction]]
    ) -> RationalReLU1DNet:
        """Apply exact positive-rescaling + permutation (Q_+^H x| S_H) on each hidden layer."""
        n_hidden = len(self.weights) - 1
        if len(perms) != n_hidden or len(scales) != n_hidden:
            raise ValueError("Need one (perm, positive_scale) per hidden layer")
        for sc in scales:
            if any(Fraction(s) <= 0 for s in sc):
                raise ValueError("ReLU monomial gauge requires strictly positive scales > 0")

        new_w = [[list(row) for row in w] for w in self.weights]
        new_b = [list(b) for b in self.biases]
        for l_idx in range(n_hidden):
            perm = perms[l_idx]
            sc = [Fraction(s) for s in scales[l_idx]]
            h = len(perm)
            # Transform incoming (W_l, b_l): row i' = sc[i'] * old_row[perm[i']]
            w_in = new_w[l_idx]
            b_in = new_b[l_idx]
            new_w[l_idx] = [[sc[i] * x for x in w_in[perm[i]]] for i in range(h)]
            new_b[l_idx] = [sc[i] * b_in[perm[i]] for i in range(h)]
            # Transform outgoing W_{l+1}: col i' = old_col[perm[i']] / sc[i']
            w_out = new_w[l_idx + 1]
            new_w[l_idx + 1] = [
                [row[perm[i]] / sc[i] for i in range(h)]
                for row in w_out
            ]
        return RationalReLU1DNet(new_w, new_b)

    def exact_affine_decomposition(self, lo: Fraction, hi: Fraction) -> list[AffinePiece1D]:
        """Exact rational cell/breakpoint decomposition of f(x) over [lo, hi]."""
        if lo > hi:
            raise ValueError("Expected lo <= hi")
        # Maintain cells: each cell has [c_lo, c_hi] and a vector of affine functions (a_i, b_i)
        cells: list[tuple[Fraction, Fraction, list[tuple[Fraction, Fraction]]]] = [
            (Fraction(lo), Fraction(hi), [(Fraction(1), Fraction(0))])
        ]
        for layer_idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            is_last = layer_idx + 1 == len(self.weights)
            n_out = len(w)
            next_cells: list[tuple[Fraction, Fraction, list[tuple[Fraction, Fraction]]]] = []
            for c_lo, c_hi, in_affines in cells:
                # Compute pre-activations u_j(x) = alpha_j x + beta_j on [c_lo, c_hi]
                pre_aff: list[tuple[Fraction, Fraction]] = []
                split_pts = {c_lo, c_hi}
                for j in range(n_out):
                    alpha = sum(
                        (w[j][k] * in_affines[k][0] for k in range(len(in_affines))),
                        Fraction(0),
                    )
                    beta = sum(
                        (w[j][k] * in_affines[k][1] for k in range(len(in_affines))),
                        b[j],
                    )
                    pre_aff.append((alpha, beta))
                    if not is_last and alpha != 0:
                        root = -beta / alpha
                        if c_lo < root < c_hi:
                            split_pts.add(root)
                ordered = sorted(split_pts)
                intervals = (
                    [(c_lo, c_hi)]
                    if len(ordered) == 1
                    else [(ordered[idx], ordered[idx + 1]) for idx in range(len(ordered) - 1)]
                )
                for sub_lo, sub_hi in intervals:
                    mid = (sub_lo + sub_hi) * Fraction(1, 2)
                    out_aff: list[tuple[Fraction, Fraction]] = []
                    for alpha, beta in pre_aff:
                        if is_last:
                            out_aff.append((alpha, beta))
                        else:
                            val_mid = alpha * mid + beta
                            if val_mid > 0 or (val_mid == 0 and alpha == 0 and beta > 0):
                                out_aff.append((alpha, beta))
                            else:
                                out_aff.append((Fraction(0), Fraction(0)))
                    next_cells.append((sub_lo, sub_hi, out_aff))
            cells = next_cells

        # Merge adjacent collinear pieces to canonical minimal piecewise-affine form
        merged: list[AffinePiece1D] = []
        for c_lo, c_hi, out_aff in cells:
            piece = AffinePiece1D(c_lo, c_hi, out_aff[0][0], out_aff[0][1])
            if (
                merged
                and merged[-1].hi == piece.lo
                and merged[-1].slope == piece.slope
                and merged[-1].intercept == piece.intercept
            ):
                merged[-1] = AffinePiece1D(
                    merged[-1].lo, piece.hi, piece.slope, piece.intercept
                )
            else:
                merged.append(piece)
        return merged


def verify_rational_relu_1d_equivalence(
    net_a: RationalReLU1DNet,
    net_b: RationalReLU1DNet,
    lo: int | Fraction = Fraction(-4, 1),
    hi: int | Fraction = Fraction(4, 1),
) -> EquivalenceVerdict:
    """Exact cell-LP equivalence check for 1D rational ReLU networks over [lo, hi]."""
    lo_q, hi_q = Fraction(lo), Fraction(hi)
    pieces_a = net_a.exact_affine_decomposition(lo_q, hi_q)
    pieces_b = net_b.exact_affine_decomposition(lo_q, hi_q)

    knots = sorted(
        {p.lo for p in pieces_a}
        | {p.hi for p in pieces_a}
        | {p.lo for p in pieces_b}
        | {p.hi for p in pieces_b}
    )

    best_abs = Fraction(0)
    best_x = lo_q
    best_signed = Fraction(0)
    for x in knots:
        diff = net_a.eval_exact(x) - net_b.eval_exact(x)
        if abs(diff) > best_abs:
            best_abs = abs(diff)
            best_x = x
            best_signed = diff

    if best_abs == 0:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind="EXACT_CPA_CELL_LP_ZERO",
            detail=(
                f"Exact piecewise-linear difference vanishes across all {max(1, len(knots)-1)} "
                f"refined cells and {len(knots)} rational vertices on [{lo_q}, {hi_q}]"
            ),
            metadata={
                "pieces_a": len(pieces_a),
                "pieces_b": len(pieces_b),
                "refined_vertices": len(knots),
            },
        )

    # Independent rational verification at best_x
    chk = net_a.eval_exact(best_x) - net_b.eval_exact(best_x)
    assert chk == best_signed and chk != 0
    return EquivalenceVerdict(
        verdict=Verdict.SAT,
        certificate_kind="EXACT_CPA_VERTEX_MAXIMIZER",
        detail=f"Max |f_a(x) - f_b(x)| = {best_abs} attained at exact vertex x* = {best_x}",
        witness=best_x,
        residual=best_signed,
        metadata={
            "max_abs_diff": best_abs,
            "pieces_a": len(pieces_a),
            "pieces_b": len(pieces_b),
            "refined_vertices": len(knots),
        },
    )


# ============================================================================
# 4. Hyperoctahedral (Z_2^H x| S_H)^2 Canonicalization, Coset Codec & Tanh
# ============================================================================

def _float_lex_key(val: float) -> tuple[int, float]:
    """Signed lexicographic key treating -0.0 and +0.0 consistently as 0.0."""
    if val == 0.0:
        return (0, 0.0)
    return (1 if val > 0.0 else -1, float(val))


def _perm_to_lehmer(perm: list[int]) -> int:
    """Bijective Lehmer factorial-number-system index in [0, H! - 1]."""
    h = len(perm)
    rem = list(range(h))
    idx = 0
    for i, p in enumerate(perm):
        pos = rem.index(p)
        idx = idx * (h - i) + pos
        rem.pop(pos)
    return idx


def _lehmer_to_perm(idx: int, h: int) -> list[int]:
    if idx < 0 or idx >= math.factorial(h):
        raise ValueError(f"Lehmer index {idx} out of range for H={h}")
    rem = list(range(h))
    digits = [0] * h
    cur = idx
    for step in range(1, h + 1):
        digits[h - step] = cur % step
        cur //= step
    out = []
    for d in digits:
        out.append(rem.pop(d))
    return out


def _signs_to_mask(signs: list[int]) -> int:
    mask = 0
    for i, s in enumerate(signs):
        if s < 0:
            mask |= 1 << i
    return mask


def _mask_to_signs(mask: int, h: int) -> list[int]:
    return [-1 if ((mask >> i) & 1) else 1 for i in range(h)]


@dataclass(frozen=True)
class HyperoctahedralCanonResult:
    canonical_weights: list[Any]
    perm1: list[int]
    sign1: list[int]
    perm2: list[int]
    sign2: list[int]
    stabilizer_order: int
    orbit_size: int
    coset_index: int
    coset_bits_capacity: float


def canonicalize_tanh_mlp_hyperoctahedral(
    weights: list[Any], *, max_tie_group_enum: int = 6
) -> HyperoctahedralCanonResult:
    """Compute the exact lexicographic canonical representative of a 1 -> H -> H -> 1
    tanh MLP under the full (Z_2^H x| S_H)^2 hyperoctahedral action, together with
    exact stabilizer cardinality |Stab(theta)| and bijective coset index.

    Convention: theta_canon = g . theta where g = (perm1, sign1, perm2, sign2) acts via
    `llmopt.weightspace.circuits.apply_hyperoctahedral_gauge(theta, perm1, sign1, perm2, sign2)`.
    """
    import torch
    from llmopt.weightspace.circuits import apply_hyperoctahedral_gauge

    w1, b1, w2, b2, w3, b3 = weights
    h1 = int(w1.shape[0])
    h2 = int(w2.shape[0])
    if w1.shape != (h1, 1) or b1.shape != (h1,) or w2.shape != (h2, h1) or b2.shape != (h2,) or w3.shape != (1, h2):
        raise ValueError("Expected 1 -> H1 -> H2 -> 1 MLP tensor shapes")

    w1_f = [float(x) for x in w1[:, 0].detach().cpu().tolist()]
    b1_f = [float(x) for x in b1.detach().cpu().tolist()]
    w2_f = [[float(x) for x in row] for row in w2.detach().cpu().tolist()]
    b2_f = [float(x) for x in b2.detach().cpu().tolist()]
    w3_f = [float(x) for x in w3[0, :].detach().cpu().tolist()]

    # Step 1: Canonicalize intrinsic Layer-1 signs & primary keys (w1_i, b1_i) >= (0, 0)
    base_s1 = [1] * h1
    free_s1: list[int] = []
    key1: list[tuple[float, float]] = []
    for i in range(h1):
        wi, bi = w1_f[i], b1_f[i]
        if wi < 0.0 or (wi == 0.0 and bi < 0.0):
            base_s1[i] = -1
            wi, bi = -wi, -bi
        elif wi == 0.0 and bi == 0.0:
            free_s1.append(i)
        key1.append((0.0 if wi == 0.0 else wi, 0.0 if bi == 0.0 else bi))

    # Step 2: Canonicalize intrinsic Layer-2 signs & primary keys (w3_j, b2_j) >= (0, 0)
    base_s2 = [1] * h2
    free_s2: list[int] = []
    key2: list[tuple[float, float]] = []
    for j in range(h2):
        wj, bj = w3_f[j], b2_f[j]
        if wj < 0.0 or (wj == 0.0 and bj < 0.0):
            base_s2[j] = -1
            wj, bj = -wj, -bj
        elif wj == 0.0 and bj == 0.0:
            free_s2.append(j)
        key2.append((0.0 if wj == 0.0 else wj, 0.0 if bj == 0.0 else bj))

    # Partition indices into tie blocks by primary key (descending so largest magnitudes lead)
    order1_init = sorted(range(h1), key=lambda i: key1[i], reverse=True)
    order2_init = sorted(range(h2), key=lambda j: key2[j], reverse=True)

    def _tie_blocks(order: list[int], keys: list[tuple[float, float]]) -> list[list[int]]:
        blocks: list[list[int]] = []
        for idx in order:
            if blocks and keys[blocks[-1][0]] == keys[idx]:
                blocks[-1].append(idx)
            else:
                blocks.append([idx])
        return blocks

    blocks1 = _tie_blocks(order1_init, key1)
    blocks2 = _tie_blocks(order2_init, key2)

    if any(len(bl) > max_tie_group_enum for bl in blocks1) or any(len(bl) > max_tie_group_enum for bl in blocks2):
        raise ValueError("Tie block exceeds exact enumeration cap; increase max_tie_group_enum")
    if len(free_s1) + len(free_s2) > 12:
        raise ValueError("Zero-key free sign count exceeds exact enumeration cap")

    def _expand_block_perms(blocks: list[list[int]]) -> list[list[int]]:
        per_block = [list(itertools.permutations(bl)) for bl in blocks]
        out: list[list[int]] = []
        for combo in itertools.product(*per_block):
            flat: list[int] = []
            for part in combo:
                flat.extend(part)
            out.append(flat)
        return out

    cand_perms1 = _expand_block_perms(blocks1)
    cand_perms2 = _expand_block_perms(blocks2)
    cand_free1 = list(itertools.product((1, -1), repeat=len(free_s1)))
    cand_free2 = list(itertools.product((1, -1), repeat=len(free_s2)))

    best_tuple: tuple | None = None
    best_choice: tuple[list[int], list[int], list[int], list[int]] | None = None
    stab_count = 0

    for p1 in cand_perms1:
        for fs1 in cand_free1:
            s1_orig = list(base_s1)
            for idx_pos, node_i in enumerate(free_s1):
                s1_orig[node_i] = fs1[idx_pos]
            # Note: apply_hyperoctahedral_gauge applies sign1 AFTER perm1!
            s1_after = [s1_orig[p1[r]] for r in range(h1)]
            c_w1 = tuple(0.0 if (w1_f[p1[r]] * s1_after[r]) == 0.0 else (w1_f[p1[r]] * s1_after[r]) for r in range(h1))
            c_b1 = tuple(0.0 if (b1_f[p1[r]] * s1_after[r]) == 0.0 else (b1_f[p1[r]] * s1_after[r]) for r in range(h1))
            for p2 in cand_perms2:
                for fs2 in cand_free2:
                    s2_orig = list(base_s2)
                    for idx_pos, node_j in enumerate(free_s2):
                        s2_orig[node_j] = fs2[idx_pos]
                    s2_after = [s2_orig[p2[r]] for r in range(h2)]
                    c_w3 = tuple(0.0 if (w3_f[p2[r]] * s2_after[r]) == 0.0 else (w3_f[p2[r]] * s2_after[r]) for r in range(h2))
                    c_b2 = tuple(0.0 if (b2_f[p2[r]] * s2_after[r]) == 0.0 else (b2_f[p2[r]] * s2_after[r]) for r in range(h2))
                    c_w2 = tuple(
                        0.0 if (s2_after[r] * w2_f[p2[r]][p1[c]] * s1_after[c]) == 0.0
                        else (s2_after[r] * w2_f[p2[r]][p1[c]] * s1_after[c])
                        for r in range(h2)
                        for c in range(h1)
                    )
                    cand_rep = (c_w1, c_b1, c_w3, c_b2, c_w2)
                    if best_tuple is None or cand_rep > best_tuple:
                        best_tuple = cand_rep
                        best_choice = (p1, s1_after, p2, s2_after)
                        stab_count = 1
                    elif cand_rep == best_tuple:
                        stab_count += 1

    assert best_choice is not None
    perm1, sign1, perm2, sign2 = best_choice
    canon_weights = apply_hyperoctahedral_gauge(
        weights,
        torch.tensor(perm1, dtype=torch.long, device=w1.device),
        torch.tensor(sign1, dtype=w1.dtype, device=w1.device),
        torch.tensor(perm2, dtype=torch.long, device=w1.device),
        torch.tensor(sign2, dtype=w1.dtype, device=w1.device),
    )

    total_group = (1 << h1) * math.factorial(h1) * (1 << h2) * math.factorial(h2)
    orbit_sz = total_group // stab_count

    # Pack g = (perm1, sign1, perm2, sign2) into a single bijective integer in [0, |G| - 1]
    g1_card = (1 << h1) * math.factorial(h1)
    idx1 = _perm_to_lehmer(perm1) * (1 << h1) + _signs_to_mask(sign1)
    idx2 = _perm_to_lehmer(perm2) * (1 << h2) + _signs_to_mask(sign2)
    coset_idx = idx1 * g1_card * 0 + idx1 * ((1 << h2) * math.factorial(h2)) + idx2

    return HyperoctahedralCanonResult(
        canonical_weights=canon_weights,
        perm1=perm1,
        sign1=sign1,
        perm2=perm2,
        sign2=sign2,
        stabilizer_order=stab_count,
        orbit_size=orbit_sz,
        coset_index=coset_idx,
        coset_bits_capacity=math.log2(total_group),
    )


def invert_hyperoctahedral_coset(
    canonical_weights: list[Any], coset_index: int
) -> list[Any]:
    """Exact inverse of `canonicalize_tanh_mlp_hyperoctahedral`: given `theta_canon` and
    `coset_index` (encoding `g` such that `theta_canon = g . theta`), recovers `theta = g^{-1} . theta_canon`
    bit-identically in IEEE-754 float32/float64/bfloat16 (multiplication by +/-1.0 flips only sign bit)."""
    import torch

    w1, b1, w2, b2, w3, b3 = canonical_weights
    h1 = int(w1.shape[0])
    h2 = int(w2.shape[0])
    g2_card = (1 << h2) * math.factorial(h2)
    g1_card = (1 << h1) * math.factorial(h1)
    if coset_index < 0 or coset_index >= g1_card * g2_card:
        raise ValueError("coset_index out of range")

    idx1, idx2 = divmod(coset_index, g2_card)
    leh1, mask1 = divmod(idx1, 1 << h1)
    leh2, mask2 = divmod(idx2, 1 << h2)
    perm1 = _lehmer_to_perm(leh1, h1)
    sign1 = _mask_to_signs(mask1, h1)
    perm2 = _lehmer_to_perm(leh2, h2)
    sign2 = _mask_to_signs(mask2, h2)

    # Since w1_canon[r] = w1[perm1[r]] * sign1[r], the inverse first multiplies by sign1[r]
    # and then scatters to inv_perm1!
    inv_p1 = [0] * h1
    for r, p in enumerate(perm1):
        inv_p1[p] = r
    inv_p2 = [0] * h2
    for r, p in enumerate(perm2):
        inv_p2[p] = r

    s1 = torch.tensor(sign1, dtype=w1.dtype, device=w1.device)
    s2 = torch.tensor(sign2, dtype=w2.dtype, device=w2.device)
    ip1 = torch.tensor(inv_p1, dtype=torch.long, device=w1.device)
    ip2 = torch.tensor(inv_p2, dtype=torch.long, device=w2.device)

    u_w1 = (w1 * s1[:, None])[ip1]
    u_b1 = (b1 * s1)[ip1]
    u_w2 = (s2[:, None] * w2 * s1[None, :])[ip2][:, ip1]
    u_b2 = (b2 * s2)[ip2]
    u_w3 = (w3 * s2[None, :])[:, ip2]
    return [u_w1, u_b1, u_w2, u_b2, u_w3, b3.clone()]


def check_sussmann_irreducibility(weights: list[Any], tol: float = 1e-12) -> tuple[bool, list[str]]:
    """Check Sussmann (1992) / Fefferman (1994) irreducibility conditions on 1 -> H1 -> H2 -> 1 tanh MLP."""
    w1, b1, w2, b2, w3, _ = weights
    h1 = int(w1.shape[0])
    h2 = int(w2.shape[0])
    w1_f = [float(x) for x in w1[:, 0].detach().cpu().tolist()]
    b1_f = [float(x) for x in b1.detach().cpu().tolist()]
    w2_f = [[float(x) for x in row] for row in w2.detach().cpu().tolist()]
    b2_f = [float(x) for x in b2.detach().cpu().tolist()]
    w3_f = [float(x) for x in w3[0, :].detach().cpu().tolist()]

    reasons: list[str] = []
    for i in range(h1):
        if abs(w1_f[i]) <= tol:
            reasons.append(f"layer1_zero_input_weight[{i}]")
        if all(abs(w2_f[j][i]) <= tol for j in range(h2)):
            reasons.append(f"layer1_zero_outgoing_column[{i}]")
    for i in range(h1):
        for k in range(i + 1, h1):
            if (abs(w1_f[i] - w1_f[k]) <= tol and abs(b1_f[i] - b1_f[k]) <= tol) or (
                abs(w1_f[i] + w1_f[k]) <= tol and abs(b1_f[i] + b1_f[k]) <= tol
            ):
                reasons.append(f"layer1_collinear_pair[{i},{k}]")
    for j in range(h2):
        if abs(w3_f[j]) <= tol:
            reasons.append(f"layer2_zero_outgoing_weight[{j}]")
        if all(abs(w2_f[j][i]) <= tol for i in range(h1)):
            reasons.append(f"layer2_constant_hidden_unit[{j}]")
    for j in range(h2):
        for k in range(j + 1, h2):
            same = all(abs(w2_f[j][i] - w2_f[k][i]) <= tol for i in range(h1)) and abs(b2_f[j] - b2_f[k]) <= tol
            anti = all(abs(w2_f[j][i] + w2_f[k][i]) <= tol for i in range(h1)) and abs(b2_f[j] + b2_f[k]) <= tol
            if same or anti:
                reasons.append(f"layer2_collinear_pair[{j},{k}]")
    return (len(reasons) == 0, reasons)


def reduce_tanh_mlp_exact(weights: list[Any]) -> tuple[float, list[tuple[float, float, list[tuple[float, float]]]]]:
    """Reduce a 1 -> H1 -> H2 -> 1 tanh MLP into a canonical Sussmann-reduced functional signature:
      - Folds constant Layer-1 units (w1_i == 0) into b2 via tanh(b1_i)
      - Merges duplicate/antipodal Layer-1 units (w1_i, b1_i) == +/-(w1_k, b1_k)
      - Prunes Layer-1 units with identically zero outgoing columns
      - Folds constant Layer-2 units into b3 and merges duplicate/antipodal Layer-2 units
      - Prunes Layer-2 units with w3_j == 0.
    Two networks with identical reduced signatures compute the EXACT same real-analytic function
    even when their unreduced widths or hyperoctahedral orbits are disjoint!
    """
    import math as _m

    w1, b1, w2, b2, w3, b3 = weights
    h1 = int(w1.shape[0])
    h2 = int(w2.shape[0])
    w1_f = [float(x) for x in w1[:, 0].detach().cpu().tolist()]
    b1_f = [float(x) for x in b1.detach().cpu().tolist()]
    w2_f = [[float(x) for x in row] for row in w2.detach().cpu().tolist()]
    b2_f = [float(x) for x in b2.detach().cpu().tolist()]
    w3_f = [float(x) for x in w3[0, :].detach().cpu().tolist()]
    b3_val = float(b3.detach().cpu().reshape(-1)[0].item())

    # Canonicalize Layer-1 active units (w1 > 0) and fold constant w1 == 0 units into b2
    b2_adj = list(b2_f)
    l1_groups: dict[tuple[float, float], list[float]] = {}
    for i in range(h1):
        wi, bi = w1_f[i], b1_f[i]
        if wi == 0.0:
            c_val = _m.tanh(bi)
            for j in range(h2):
                b2_adj[j] += w2_f[j][i] * c_val
            continue
        sgn = -1.0 if wi < 0.0 else 1.0
        key = (sgn * wi, 0.0 if bi == 0.0 else sgn * bi)
        if key not in l1_groups:
            l1_groups[key] = [0.0] * h2
        for j in range(h2):
            l1_groups[key][j] += w2_f[j][i] * sgn

    # Keep only Layer-1 keys with at least one active outgoing weight into an active Layer-2 unit
    l2_groups: dict[tuple[float, tuple[tuple[float, float, float], ...]], float] = {}
    b3_adj = b3_val
    sorted_l1_keys = sorted(l1_groups.keys())
    for j in range(h2):
        wj = w3_f[j]
        if wj == 0.0:
            continue
        active_in: list[tuple[float, float, float]] = []
        for k1 in sorted_l1_keys:
            coeff = l1_groups[k1][j]
            if coeff != 0.0:
                active_in.append((k1[0], k1[1], coeff))
        bj = b2_adj[j]
        if not active_in:
            b3_adj += wj * _m.tanh(bj)
            continue
        # Canonicalize Layer-2 sign so first nonzero incoming coeff (or bj) is positive
        lead = active_in[0][2]
        sgn2 = -1.0 if lead < 0.0 else 1.0
        canon_in = tuple((u_w, u_b, 0.0 if (sgn2 * c) == 0.0 else sgn2 * c) for (u_w, u_b, c) in active_in)
        canon_bj = 0.0 if bj == 0.0 else sgn2 * bj
        key2 = (canon_bj, canon_in)
        l2_groups[key2] = l2_groups.get(key2, 0.0) + wj * sgn2

    reduced_units: list[tuple[float, float, list[tuple[float, float]]]] = []
    for (canon_bj, canon_in), out_w in sorted(l2_groups.items()):
        if out_w != 0.0:
            reduced_units.append(
                (out_w, canon_bj, [(uw * 1.0, ub * 1.0) if False else (c, uw * 1e6 + ub) for (uw, ub, c) in canon_in])
            )
    # Use full lossless tuple key instead of packed float!
    full_units = [
        (out_w, canon_bj, list(canon_in))
        for (canon_bj, canon_in), out_w in sorted(l2_groups.items())
        if out_w != 0.0
    ]
    return (0.0 if b3_adj == 0.0 else b3_adj, full_units)


def _iv_tanh(z, iv):
    """Sound single-occurrence outward-rounded interval enclosure for tanh(z):
    tanh(z) = 1 - 2 / (exp(2*z) + 1) (using odd symmetry when z <= 0 to prevent exp overflow)."""
    if float(z.b) < 0.0:
        w = -z
        e2 = iv.exp(iv.mpf(2) * w)
        return -(iv.mpf(1) - iv.mpf(2) / (e2 + iv.mpf(1)))
    if float(z.a) > 50.0:
        # tanh(z) in [1 - 2*exp(-100), 1]
        eps = iv.mpf(2) * iv.exp(iv.mpf(-2) * z)
        return iv.mpf(1) - eps
    e2 = iv.exp(iv.mpf(2) * z)
    return iv.mpf(1) - iv.mpf(2) / (e2 + iv.mpf(1))


def _eval_tanh_mlp_iv(weights: list[Any], x_iv, iv):
    """Certified outward-rounded interval evaluation of 1 -> H1 -> H2 -> 1 tanh MLP."""
    w1, b1, w2, b2, w3, b3 = weights
    w1_f = [float(v) for v in w1[:, 0].detach().cpu().tolist()]
    b1_f = [float(v) for v in b1.detach().cpu().tolist()]
    w2_f = [[float(v) for v in row] for row in w2.detach().cpu().tolist()]
    b2_f = [float(v) for v in b2.detach().cpu().tolist()]
    w3_f = [float(v) for v in w3[0, :].detach().cpu().tolist()]
    b3_f = float(b3.detach().cpu().reshape(-1)[0].item())

    # Note: every IEEE-754 binary64 float is an exact dyadic rational p * 2^e,
    # which mpmath.iv.mpf(float_val) converts exactly before outward-rounded arithmetic!
    h1 = [_iv_tanh(iv.mpf(w1_f[i]) * x_iv + iv.mpf(b1_f[i]), iv) for i in range(len(w1_f))]
    h2 = []
    for j in range(len(b2_f)):
        acc = iv.mpf(b2_f[j])
        for i in range(len(h1)):
            acc = acc + iv.mpf(w2_f[j][i]) * h1[i]
        h2.append(_iv_tanh(acc, iv))
    out = iv.mpf(b3_f)
    for j in range(len(h2)):
        out = out + iv.mpf(w3_f[j]) * h2[j]
    return out


def verify_tanh_mlp_equivalence(
    weights_a: list[Any],
    weights_b: list[Any],
    *,
    domain: tuple[float, float] = (-2.0, 2.0),
    dps: int = 45,
    n_probes: int = 33,
) -> EquivalenceVerdict:
    """Formal three-valued equivalence verifier for 1 -> H1 -> H2 -> 1 tanh MLPs:
      1. Exact hyperoctahedral orbit canonicalization -> UNSAT ("HYPEROCTAHEDRAL_ORBIT_IDENTITY")
      2. Exact Sussmann dead/merged-unit reduction -> UNSAT ("SUSSMANN_REDUCTION_IDENTITY")
      3. Outward-rounded mpmath.iv interval search on `domain` -> SAT if 0 not in [lo, hi]
      4. Otherwise -> UNKNOWN (never conflating observational float closeness with UNSAT!).
    """
    import mpmath
    import torch

    if weights_a[0].shape == weights_b[0].shape and weights_a[2].shape == weights_b[2].shape:
        ca = canonicalize_tanh_mlp_hyperoctahedral(weights_a)
        cb = canonicalize_tanh_mlp_hyperoctahedral(weights_b)
        if all(torch.equal(ta, tb) for ta, tb in zip(ca.canonical_weights, cb.canonical_weights)):
            return EquivalenceVerdict(
                verdict=Verdict.UNSAT,
                certificate_kind="HYPEROCTAHEDRAL_ORBIT_IDENTITY",
                detail="Bit-identical canonical representative under (Z_2^H x| S_H)^2",
                metadata={
                    "stabilizer_a": ca.stabilizer_order,
                    "stabilizer_b": cb.stabilizer_order,
                },
            )

    red_a = reduce_tanh_mlp_exact(weights_a)
    red_b = reduce_tanh_mlp_exact(weights_b)
    if red_a == red_b:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind="SUSSMANN_REDUCTION_IDENTITY",
            detail="Identical Sussmann-reduced functional form (disjoint raw orbits collapsed via dead/collinear units)",
            metadata={"active_l2_units": len(red_a[1])},
        )

    iv = mpmath.iv
    old_dps = iv.dps
    iv.dps = dps
    try:
        lo_d, hi_d = float(domain[0]), float(domain[1])
        for k in range(n_probes):
            # Chebyshev + interior rational nodes across [lo_d, hi_d]
            theta = math.pi * (2 * k + 1) / (2 * n_probes)
            x_cand = 0.5 * (lo_d + hi_d) + 0.5 * (hi_d - lo_d) * math.cos(theta)
            # Snap x_cand to an exact binary64 float inside [lo_d, hi_d]
            x_cand = max(lo_d, min(hi_d, x_cand))
            x_iv = iv.mpf(x_cand)
            diff_iv = _eval_tanh_mlp_iv(weights_a, x_iv, iv) - _eval_tanh_mlp_iv(weights_b, x_iv, iv)
            if 0 not in diff_iv and not mpmath.isnan(diff_iv.a) and not mpmath.isnan(diff_iv.b):
                return EquivalenceVerdict(
                    verdict=Verdict.SAT,
                    certificate_kind="CERTIFIED_INTERVAL_ENCLOSURE",
                    detail=f"Outward-rounded {dps}-digit interval excludes 0 at x*={x_cand!r}",
                    witness=x_cand,
                    residual=(str(diff_iv.a), str(diff_iv.b)),
                )
        irr_a, reasons_a = check_sussmann_irreducibility(weights_a)
        irr_b, reasons_b = check_sussmann_irreducibility(weights_b)
        return EquivalenceVerdict(
            verdict=Verdict.UNKNOWN,
            certificate_kind="INTERVAL_INCONCLUSIVE",
            detail=(
                f"Zero contained in all {n_probes} {dps}-digit intervals on [{lo_d}, {hi_d}]; "
                f"irreducible=({irr_a}, {irr_b})"
            ),
            metadata={"irreducible_a": irr_a, "irreducible_b": irr_b, "reasons_a": reasons_a, "reasons_b": reasons_b},
        )
    finally:
        iv.dps = old_dps


# ============================================================================
# 5. Boolean / Bounded-Integer Circuits: Tseitin CNF + Native Iterative DPLL
# ============================================================================

@dataclass(frozen=True)
class Gate:
    op: str  # "INPUT", "CONST", "NOT", "AND", "OR", "XOR"
    args: tuple[int, ...] = ()
    name: str = ""


class BooleanCircuit:
    """Combinational Boolean DAG for exact hardware / bounded-integer equivalence."""

    def __init__(self) -> None:
        self.gates: list[Gate] = []
        self.inputs: list[int] = []
        self.outputs: list[int] = []

    def add_input(self, name: str) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("INPUT", (), name))
        self.inputs.append(gid)
        return gid

    def add_const(self, val: int) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("CONST", (1 if val else 0,)))
        return gid

    def add_not(self, a: int) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("NOT", (a,)))
        return gid

    def add_and(self, a: int, b: int) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("AND", (a, b)))
        return gid

    def add_or(self, a: int, b: int) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("OR", (a, b)))
        return gid

    def add_xor(self, a: int, b: int) -> int:
        gid = len(self.gates)
        self.gates.append(Gate("XOR", (a, b)))
        return gid

    def eval_bits(self, in_bits: list[int]) -> list[int]:
        if len(in_bits) != len(self.inputs):
            raise ValueError(f"Expected {len(self.inputs)} input bits, got {len(in_bits)}")
        vals = [0] * len(self.gates)
        in_map = dict(zip(self.inputs, in_bits))
        for gid, g in enumerate(self.gates):
            if g.op == "INPUT":
                vals[gid] = 1 if in_map[gid] else 0
            elif g.op == "CONST":
                vals[gid] = g.args[0]
            elif g.op == "NOT":
                vals[gid] = 1 - vals[g.args[0]]
            elif g.op == "AND":
                vals[gid] = vals[g.args[0]] & vals[g.args[1]]
            elif g.op == "OR":
                vals[gid] = vals[g.args[0]] | vals[g.args[1]]
            elif g.op == "XOR":
                vals[gid] = vals[g.args[0]] ^ vals[g.args[1]]
            else:
                raise ValueError(f"Unknown gate op {g.op}")
        return [vals[o] for o in self.outputs]


def build_ripple_carry_adder(n_bits: int, *, bug_bit: int | None = None) -> BooleanCircuit:
    """Build an n-bit unsigned Ripple-Carry Adder producing n+1 sum bits (LSB first)."""
    ckt = BooleanCircuit()
    a_bits = [ckt.add_input(f"a_{i}") for i in range(n_bits)]
    b_bits = [ckt.add_input(f"b_{i}") for i in range(n_bits)]
    carry = ckt.add_const(0)
    sums: list[int] = []
    for i in range(n_bits):
        p = ckt.add_xor(a_bits[i], b_bits[i])
        s = ckt.add_xor(p, carry)
        sums.append(s)
        g = ckt.add_and(a_bits[i], b_bits[i])
        pc = ckt.add_and(p, carry)
        if bug_bit is not None and i == bug_bit:
            # Subtle fault: drop propagate-carry term when both a_i=1, b_i=0, carry=1? No:
            # drop pc ONLY when a_i == 0 (replace pc with AND(a_i, carry)), which agrees on 75%+ inputs!
            carry = ckt.add_or(g, ckt.add_and(a_bits[i], carry))
        else:
            carry = ckt.add_or(g, pc)
    sums.append(carry)
    ckt.outputs = sums
    return ckt


def build_carry_lookahead_adder(n_bits: int) -> BooleanCircuit:
    """Build an n-bit hierarchical Carry-Lookahead Adder (4-bit Kogge/CLA groups)
    with completely distinct internal gate topology from Ripple-Carry."""
    ckt = BooleanCircuit()
    a_bits = [ckt.add_input(f"a_{i}") for i in range(n_bits)]
    b_bits = [ckt.add_input(f"b_{i}") for i in range(n_bits)]
    p_bits = [ckt.add_xor(a_bits[i], b_bits[i]) for i in range(n_bits)]
    g_bits = [ckt.add_and(a_bits[i], b_bits[i]) for i in range(n_bits)]

    carries = [ckt.add_const(0)]
    for base in range(0, n_bits, 4):
        blk_len = min(4, n_bits - base)
        c0 = carries[-1]
        # Explicit expanded lookahead equations C_{k+1} = G_k | (P_k & G_{k-1}) | ... | (P_k..P_0 & C_0)
        for k in range(blk_len):
            terms = [g_bits[base + k]]
            for j in range(k - 1, -1, -1):
                chain = g_bits[base + j]
                for m in range(j + 1, k + 1):
                    chain = ckt.add_and(chain, p_bits[base + m])
                terms.append(chain)
            prop_c0 = c0
            for m in range(0, k + 1):
                prop_c0 = ckt.add_and(prop_c0, p_bits[base + m])
            terms.append(prop_c0)
            c_next = terms[0]
            for t in terms[1:]:
                c_next = ckt.add_or(c_next, t)
            carries.append(c_next)

    sums = [ckt.add_xor(p_bits[i], carries[i]) for i in range(n_bits)]
    sums.append(carries[n_bits])
    ckt.outputs = sums
    return ckt


def encode_miter_tseitin_cnf(
    ckt_a: BooleanCircuit, ckt_b: BooleanCircuit
) -> tuple[int, list[tuple[int, ...]], list[int]]:
    """Encode the combinational miter `exists x : ckt_a(x) != ckt_b(x)` into equisatisfiable CNF.
    Returns `(num_vars, clauses, shared_input_var_ids)` (1-indexed DIMACS literals)."""
    if len(ckt_a.inputs) != len(ckt_b.inputs) or len(ckt_a.outputs) != len(ckt_b.outputs):
        raise ValueError("Mismatched circuit input/output arity")
    n_in = len(ckt_a.inputs)
    next_var = 1

    def alloc() -> int:
        nonlocal next_var
        v = next_var
        next_var += 1
        return v

    shared_in = [alloc() for _ in range(n_in)]
    clauses: list[tuple[int, ...]] = []

    def encode_ckt(ckt: BooleanCircuit) -> list[int]:
        vmap: dict[int, int] = {}
        for idx, gid in enumerate(ckt.inputs):
            vmap[gid] = shared_in[idx]
        for gid, g in enumerate(ckt.gates):
            if g.op == "INPUT":
                continue
            z = alloc()
            vmap[gid] = z
            if g.op == "CONST":
                clauses.append((z if g.args[0] else -z,))
            elif g.op == "NOT":
                x = vmap[g.args[0]]
                clauses.append((-x, -z))
                clauses.append((x, z))
            elif g.op == "AND":
                x, y = vmap[g.args[0]], vmap[g.args[1]]
                clauses.append((-z, x))
                clauses.append((-z, y))
                clauses.append((-x, -y, z))
            elif g.op == "OR":
                x, y = vmap[g.args[0]], vmap[g.args[1]]
                clauses.append((z, -x))
                clauses.append((z, -y))
                clauses.append((x, y, -z))
            elif g.op == "XOR":
                x, y = vmap[g.args[0]], vmap[g.args[1]]
                clauses.append((-x, -y, -z))
                clauses.append((-x, y, z))
                clauses.append((x, -y, z))
                clauses.append((x, y, -z))
            else:
                raise ValueError(f"Unsupported op {g.op}")
        return [vmap[o] for o in ckt.outputs]

    out_a = encode_ckt(ckt_a)
    out_b = encode_ckt(ckt_b)
    diff_vars: list[int] = []
    for va, vb in zip(out_a, out_b):
        d = alloc()
        diff_vars.append(d)
        clauses.append((-va, -vb, -d))
        clauses.append((-va, vb, d))
        clauses.append((va, -vb, d))
        clauses.append((va, vb, -d))
    # Miter assertion: at least one output bit differs!
    clauses.append(tuple(diff_vars))
    return (next_var - 1, clauses, shared_in)


def dpll_solve_cnf(
    num_vars: int,
    clauses: list[tuple[int, ...]],
    *,
    max_decisions: int = 200_000,
) -> tuple[Verdict, dict[int, bool] | None, dict[str, int]]:
    """Deterministic iterative DPLL SAT solver with unit propagation and Jeroslow-Wang branching.
    Returns `(Verdict.SAT | Verdict.UNSAT | Verdict.UNKNOWN, model_or_none, stats)`."""
    # Assign array: 0 = unassigned, 1 = True, -1 = False
    assign = [0] * (num_vars + 1)
    var_clauses: list[list[int]] = [[] for _ in range(num_vars + 1)]
    jw_weight = [0.0] * (num_vars + 1)
    for cid, cl in enumerate(clauses):
        if len(cl) == 0:
            return Verdict.UNSAT, None, {"decisions": 0, "propagations": 0, "conflicts": 1}
        w = 2.0 ** (-len(cl))
        for lit in cl:
            v = abs(lit)
            var_clauses[v].append(cid)
            jw_weight[v] += w

    var_order = sorted(range(1, num_vars + 1), key=lambda v: (-jw_weight[v], v))
    trail: list[int] = []
    # Frames: (trail_len_before_decision, var, tried_both)
    frames: list[tuple[int, int, bool]] = []
    decisions = 0
    propagations = 0
    conflicts = 0

    def propagate(seed_lits: list[int]) -> bool:
        nonlocal propagations
        queue = list(seed_lits)
        q_idx = 0
        # Seed initial unit clauses when trail is empty
        if not seed_lits:
            for cl in clauses:
                if len(cl) == 1:
                    lit = cl[0]
                    v = abs(lit)
                    want = 1 if lit > 0 else -1
                    if assign[v] == -want:
                        return False
                    if assign[v] == 0:
                        assign[v] = want
                        trail.append(v)
                        propagations += 1
                        queue.append(lit)
        while q_idx < len(queue):
            lit = queue[q_idx]
            q_idx += 1
            falsified_v = abs(lit)
            for cid in var_clauses[falsified_v]:
                cl = clauses[cid]
                unassigned_lit = 0
                unassigned_cnt = 0
                satisfied = False
                for l in cl:
                    av = assign[abs(l)]
                    if (l > 0 and av == 1) or (l < 0 and av == -1):
                        satisfied = True
                        break
                    if av == 0:
                        unassigned_lit = l
                        unassigned_cnt += 1
                if satisfied:
                    continue
                if unassigned_cnt == 0:
                    return False
                if unassigned_cnt == 1:
                    uv = abs(unassigned_lit)
                    want = 1 if unassigned_lit > 0 else -1
                    if assign[uv] == 0:
                        assign[uv] = want
                        trail.append(uv)
                        propagations += 1
                        queue.append(unassigned_lit)
        return True

    def backtrack_to(target_len: int) -> None:
        while len(trail) > target_len:
            v = trail.pop()
            assign[v] = 0

    if not propagate([]):
        return Verdict.UNSAT, None, {"decisions": 0, "propagations": propagations, "conflicts": 1}

    while True:
        # Pick highest-priority unassigned variable
        nxt_var = next((v for v in var_order if assign[v] == 0), 0)
        if nxt_var == 0:
            model = {v: (assign[v] == 1) for v in range(1, num_vars + 1)}
            return Verdict.SAT, model, {
                "decisions": decisions,
                "propagations": propagations,
                "conflicts": conflicts,
            }
        if decisions >= max_decisions:
            return Verdict.UNKNOWN, None, {
                "decisions": decisions,
                "propagations": propagations,
                "conflicts": conflicts,
            }
        decisions += 1
        snap = len(trail)
        assign[nxt_var] = 1
        trail.append(nxt_var)
        frames.append((snap, nxt_var, False))
        ok = propagate([nxt_var])
        while not ok:
            conflicts += 1
            while frames and frames[-1][2]:
                frames.pop()
            if not frames:
                return Verdict.UNSAT, None, {
                    "decisions": decisions,
                    "propagations": propagations,
                    "conflicts": conflicts,
                }
            snap, bvar, _ = frames.pop()
            backtrack_to(snap)
            assign[bvar] = -1
            trail.append(bvar)
            frames.append((snap, bvar, True))
            ok = propagate([-bvar])


def verify_boolean_circuit_equivalence(
    ckt_a: BooleanCircuit,
    ckt_b: BooleanCircuit,
    *,
    max_decisions: int = 200_000,
) -> EquivalenceVerdict:
    """Solve `exists x in {0,1}^n : ckt_a(x) != ckt_b(x)` via Tseitin CNF + DPLL."""
    num_vars, clauses, shared_in = encode_miter_tseitin_cnf(ckt_a, ckt_b)
    verdict, model, stats = dpll_solve_cnf(num_vars, clauses, max_decisions=max_decisions)
    meta = {"num_vars": num_vars, "num_clauses": len(clauses), **stats}
    if verdict == Verdict.UNSAT:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind="TSEITIN_DPLL_UNSAT",
            detail=(
                f"Miter CNF ({num_vars} vars, {len(clauses)} clauses) proved UNSAT "
                f"in {stats['decisions']} decisions ({stats['conflicts']} conflicts)"
            ),
            metadata=meta,
        )
    if verdict == Verdict.SAT:
        assert model is not None
        in_bits = [1 if model[v] else 0 for v in shared_in]
        out_a = ckt_a.eval_bits(in_bits)
        out_b = ckt_b.eval_bits(in_bits)
        assert out_a != out_b, "Internal soundness check failed: SAT witness produced equal outputs!"
        return EquivalenceVerdict(
            verdict=Verdict.SAT,
            certificate_kind="TSEITIN_DPLL_COUNTEREXAMPLE",
            detail=f"Counterexample input bits={in_bits} -> out_a={out_a} vs out_b={out_b}",
            witness=in_bits,
            residual=(out_a, out_b),
            metadata=meta,
        )
    return EquivalenceVerdict(
        verdict=Verdict.UNKNOWN,
        certificate_kind="DPLL_DECISION_BUDGET_EXHAUSTED",
        detail=f"Exhausted {max_decisions} DPLL decisions without proof or counterexample",
        metadata=meta,
    )
