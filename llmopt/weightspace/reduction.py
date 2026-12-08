"""Exact mathematical network reduction, multi-network shared representations,
Git Re-Basin hyperoctahedral alignment, and self-contained rate-distortion
wire containers.

Strictly distinguishes:
  1. Exact structural reduction (forall x in R: f_red(x) == f_orig(x), certified
     symbolically via axiom_sym / Lean 4 or over Q).
  2. Multi-output shared-trunk preservation (Objective A: (f(x), g(x)) exact)
     vs specified functional combination (Objective B: f(x) + g(x) exact)
     vs single-capacity approximate merging (Objective C: Git Re-Basin / L2).
  3. Complete self-decoding representation length L(R) (including domain, basis,
     degree, scale, and coset metadata) vs explicit distortion D(f, g_R).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Any

import numpy as np
import torch

from llmopt.equivalence_formal import (
    EquivalenceVerdict,
    RationalLinearMLP,
    Verdict,
    canonicalize_tanh_mlp_hyperoctahedral,
    invert_hyperoctahedral_coset,
    verify_rational_linear_equivalence,
)


@dataclass(frozen=True)
class TanhMLP1D:
    """Single-hidden-layer 1D tanh network:
        f(x) = b2 + sum_{i=0}^{H-1} w2[i] * tanh(w1[i] * x + b1[i]).
    Weights may be exact Fractions (rational parameters) or floats.
    """

    w1: tuple[Fraction, ...]
    b1: tuple[Fraction, ...]
    w2: tuple[Fraction, ...]
    b2: Fraction

    @classmethod
    def from_numbers(cls, w1, b1, w2, b2=0) -> TanhMLP1D:
        return cls(
            tuple(Fraction(v) for v in w1),
            tuple(Fraction(v) for v in b1),
            tuple(Fraction(v) for v in w2),
            Fraction(b2),
        )

    @property
    def hidden_dim(self) -> int:
        return len(self.w1)

    @property
    def param_count(self) -> int:
        return 3 * len(self.w1) + 1

    @property
    def nonlinear_ops(self) -> int:
        return len(self.w1)

    def eval_f64(self, x: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        out = np.full_like(arr, float(self.b2), dtype=np.float64)
        for a, b, c in zip(self.w1, self.b1, self.w2):
            out = out + float(c) * np.tanh(float(a) * arr + float(b))
        return out

    def eval_iv(self, x_val: float | str | Fraction, dps: int = 45):
        import mpmath

        old_dps = mpmath.iv.dps
        mpmath.iv.dps = dps
        try:
            qx = Fraction(x_val)
            xv = mpmath.iv.mpf(qx.numerator) / mpmath.iv.mpf(qx.denominator)
            acc = mpmath.iv.mpf(self.b2.numerator) / mpmath.iv.mpf(self.b2.denominator)
            one = mpmath.iv.mpf(1)
            two = mpmath.iv.mpf(2)
            for a, b, c in zip(self.w1, self.b1, self.w2):
                av = mpmath.iv.mpf(a.numerator) / mpmath.iv.mpf(a.denominator)
                bv = mpmath.iv.mpf(b.numerator) / mpmath.iv.mpf(b.denominator)
                cv = mpmath.iv.mpf(c.numerator) / mpmath.iv.mpf(c.denominator)
                z = av * xv + bv
                # Single-occurrence monotone formula: zero interval dependency widening & zero overflow!
                if float(z.a) >= 0.0:
                    tz = two / (mpmath.iv.exp(-two * z) + one) - one
                else:
                    tz = one - two / (mpmath.iv.exp(two * z) + one)
                acc = acc + cv * tz
            return acc
        finally:
            mpmath.iv.dps = old_dps

    def to_sym_str(self, var: str = "x") -> str:
        terms: list[str] = []
        if self.b2 != 0:
            terms.append(_rat_str(self.b2))
        for a, b, c in zip(self.w1, self.b1, self.w2):
            if c == 0:
                continue
            arg_parts: list[str] = []
            if a != 0:
                if a == 1:
                    arg_parts.append(var)
                elif a == -1:
                    arg_parts.append(f"-{var}")
                else:
                    arg_parts.append(f"({_rat_str(a)})*{var}")
            if b != 0 or not arg_parts:
                arg_parts.append(_rat_str(b))
            arg_s = " + ".join(arg_parts)
            if c == 1:
                terms.append(f"tanh({arg_s})")
            elif c == -1:
                terms.append(f"-tanh({arg_s})")
            else:
                terms.append(f"({_rat_str(c)})*tanh({arg_s})")
        return " + ".join(terms) if terms else "0"

    def to_lean_expr(self, var: str = "x", tanh_ident: str = "ax_tanh") -> str:
        terms: list[str] = []
        if self.b2 != 0:
            terms.append(_rat_lean(self.b2))
        for a, b, c in zip(self.w1, self.b1, self.w2):
            arg = f"({_rat_lean(a)} * {var} + {_rat_lean(b)})"
            terms.append(f"({_rat_lean(c)} * {tanh_ident} {arg})")
        return " + ".join(terms) if terms else "(0 : ℝ)"


def lean_tanh_prelude() -> str:
    """Self-contained Lean 4 Mathlib prelude defining real hyperbolic tangent
    `ax_tanh z := Real.sinh z / Real.cosh z` and proving odd parity + zero identity
    from `Mathlib.Analysis.Complex.Trigonometric` (`0` `sorry`)."""
    return (
        "import Mathlib.Tactic.Ring\n"
        "import Mathlib.Data.Real.Basic\n"
        "import Mathlib.Analysis.Complex.Trigonometric\n\n"
        "set_option linter.unusedVariables false\n\n"
        "noncomputable def ax_tanh (z : ℝ) : ℝ := Real.sinh z / Real.cosh z\n\n"
        "lemma ax_tanh_zero : ax_tanh 0 = 0 := by\n"
        "  unfold ax_tanh\n"
        "  rw [Real.sinh_zero, zero_div]\n\n"
        "lemma ax_tanh_neg (z : ℝ) : ax_tanh (-z) = -ax_tanh z := by\n"
        "  unfold ax_tanh\n"
        "  rw [Real.sinh_neg, Real.cosh_neg, neg_div]\n\n"
    )


def _rat_str(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _rat_lean(q: Fraction) -> str:
    if q.denominator == 1:
        return f"({q.numerator} : ℝ)"
    return f"(({q.numerator} : ℝ) / ({q.denominator} : ℝ))"


@dataclass(frozen=True)
class TanhReductionCertificate:
    original: TanhMLP1D
    reduced: TanhMLP1D
    pruned_zero_out: int
    folded_constant_units: int
    merged_duplicate_or_opposite_units: int
    cancelled_zero_sum_groups: int
    exact_constant_shift: Fraction  # nonzero only if w1 == 0 had non-zero b1 (irrational tanh(b1))
    lean_theorem: str


def reduce_tanh_mlp_exact(net: TanhMLP1D, theorem_name: str = "tanh_reduction_exact") -> TanhReductionCertificate:
    """Exact Sussmann structural reduction for 1D rational-parameter tanh networks:
      1. Eliminates dead units with w2[i] == 0.
      2. Eliminates zero-slope units with w1[i] == 0 and b1[i] == 0 (tanh(0) = 0),
         and groups constant units (w1[i] == 0, b1[i] != 0) by |b1[i]| via odd parity.
      3. Canonicalizes sign of every active ray (w1[i], b1[i]) so that either w1[i] > 0
         or (w1[i] == 0 and b1[i] > 0), flipping w2[i] -> -w2[i] via tanh(-z) = -tanh(z).
      4. Merges all identical canonical rays (w1, b1) by summing outgoing weights over Q,
         and drops any group whose exact rational sum vanishes!
    """
    pruned_zero = 0
    folded_const = 0
    merged_dups = 0
    cancelled_groups = 0

    groups: dict[tuple[Fraction, Fraction], Fraction] = {}
    b2_new = net.b2

    for a, b, c in zip(net.w1, net.b1, net.w2):
        if c == 0:
            pruned_zero += 1
            continue
        if a == 0 and b == 0:
            folded_const += 1
            continue
        # Canonicalize ray sign via oddness tanh(-z) = -tanh(z)
        if a < 0 or (a == 0 and b < 0):
            key = (-a, -b)
            c_eff = -c
        else:
            key = (a, b)
            c_eff = c
        if key in groups:
            merged_dups += 1
            groups[key] = groups[key] + c_eff
        else:
            groups[key] = c_eff

    new_w1: list[Fraction] = []
    new_b1: list[Fraction] = []
    new_w2: list[Fraction] = []
    for key in sorted(groups.keys()):
        total_c = groups[key]
        if total_c == 0:
            cancelled_groups += 1
            continue
        new_w1.append(key[0])
        new_b1.append(key[1])
        new_w2.append(total_c)

    reduced = TanhMLP1D(tuple(new_w1), tuple(new_b1), tuple(new_w2), b2_new)

    # Emit exact Lean 4 theorem (`0` sorry) proving forall x : R, orig(x) = reduced(x):
    # Rewrite negative-ray arguments `(-a * x + -b)` as `-(a * x + b)` via `ax_tanh_neg` and `ax_tanh_zero`.
    lhs_lean = net.to_lean_expr("x", tanh_ident="ax_tanh")
    rhs_lean = reduced.to_lean_expr("x", tanh_ident="ax_tanh")
    neg_rewrites: list[str] = []
    seen_neg: set[tuple[Fraction, Fraction]] = set()
    for a, b, c in zip(net.w1, net.b1, net.w2):
        if (a, b) in seen_neg:
            continue
        if a == 0 and b == 0:
            seen_neg.add((a, b))
            neg_rewrites.append(
                f"  have hz_{len(neg_rewrites)} : ax_tanh ((0 : ℝ) * x + (0 : ℝ)) = 0 := by\n"
                "    have h0 : (0 : ℝ) * x + (0 : ℝ) = 0 := by ring\n"
                "    rw [h0, ax_tanh_zero]"
            )
        elif a < 0 or (a == 0 and b < 0):
            seen_neg.add((a, b))
            pos_a, pos_b = -a, -b
            neg_rewrites.append(
                f"  have hn_{len(neg_rewrites)} : ax_tanh ({_rat_lean(a)} * x + {_rat_lean(b)}) = "
                f"-ax_tanh ({_rat_lean(pos_a)} * x + {_rat_lean(pos_b)}) := by\n"
                f"    have harg : {_rat_lean(a)} * x + {_rat_lean(b)} = -({_rat_lean(pos_a)} * x + {_rat_lean(pos_b)}) := by ring\n"
                "    rw [harg, ax_tanh_neg]"
            )
    rw_names = [line.splitlines()[0].split(":")[0].replace("have", "").strip() for line in neg_rewrites]
    rw_step = f"\n  rw [{', '.join(rw_names)}]" if rw_names else ""
    body_haves = ("\n".join(neg_rewrites) + "\n") if neg_rewrites else ""
    lean_thm = (
        f"theorem {theorem_name} (x : ℝ) :\n"
        f"    {lhs_lean} = {rhs_lean} := by\n"
        f"{body_haves}"
        f"{rw_step}\n"
        f"  ring\n"
    )
    return TanhReductionCertificate(
        original=net,
        reduced=reduced,
        pruned_zero_out=pruned_zero,
        folded_constant_units=folded_const,
        merged_duplicate_or_opposite_units=merged_dups,
        cancelled_zero_sum_groups=cancelled_groups,
        exact_constant_shift=Fraction(0),
        lean_theorem=lean_thm,
    )


def verify_tanh_1d_difference_iv(
    net_a: TanhMLP1D,
    net_b: TanhMLP1D,
    probe_points: list[str] | None = None,
    dps: int = 45,
) -> EquivalenceVerdict:
    """Sound three-valued verifier for 1D rational-parameter tanh networks:
      - First checks exact Sussmann canonical normal form (`reduce_tanh_mlp_exact`):
        if identical, returns UNSAT (global mathematical identity over R).
      - Otherwise searches candidate points with 45-digit outward-rounded interval
        arithmetic (`mpmath.iv`), returning SAT iff `0 not in [net_a(x*) - net_b(x*)]`.
    """
    red_a = reduce_tanh_mlp_exact(net_a).reduced
    red_b = reduce_tanh_mlp_exact(net_b).reduced
    if red_a == red_b:
        return EquivalenceVerdict(
            verdict=Verdict.UNSAT,
            certificate_kind="EXACT_SUSSMANN_CANONICAL_REDUCTION",
            detail=f"Canonical reduced forms match identically (hidden_dim={red_a.hidden_dim})",
            metadata={"reduced_hidden_dim": red_a.hidden_dim},
        )

    pts = probe_points or ["-7/5", "-3/4", "-1/3", "0", "1/5", "1/2", "9/10", "3/2"]
    for xs in pts:
        diff_iv = net_a.eval_iv(xs, dps=dps) - net_b.eval_iv(xs, dps=dps)
        if not (diff_iv.a <= 0 <= diff_iv.b):
            return EquivalenceVerdict(
                verdict=Verdict.SAT,
                certificate_kind="INTERVAL_CERTIFIED_COUNTEREXAMPLE",
                detail=f"Certified nonzero interval enclosure at x*={xs}: [{float(diff_iv.a):.6e}, {float(diff_iv.b):.6e}]",
                witness=xs,
                residual=(str(diff_iv.a), str(diff_iv.b)),
            )
    return EquivalenceVerdict(
        verdict=Verdict.UNKNOWN,
        certificate_kind="INCOMPLETE_INTERVAL_SEARCH",
        detail="Sussmann normal forms differ, but all tested interval enclosures straddled 0",
    )


# ============================================================================
# 2. Exact Rank-Deficient Rational Linear Subgraph Reduction
# ============================================================================


def reduce_rational_linear_mlp(net: RationalLinearMLP) -> tuple[RationalLinearMLP, dict[str, Any]]:
    """Exact rank-minimal factorization of a 3-layer affine network over Q.
    Replaces d_in -> H1 -> H2 -> d_out (with end-to-end affine map M x + c of
    exact rational rank r = rank_Q(M)) by an equivalent minimal-width network
    with hidden widths max(1, r) -> max(1, r) (or 0-rank bias-only when r == 0).
    """
    m_end, c_end = net.end_to_end_affine()
    d_out = len(m_end)
    d_in = len(m_end[0]) if d_out else 0

    # Exact row-echelon rank factorization M = C_left @ R_right over Q (C_left: d_out x r, R_right: r x d_in)
    work = [[Fraction(v) for v in row] for row in m_end]
    piv_cols: list[int] = []
    r = 0
    for col in range(d_in):
        piv = next((i for i in range(r, d_out) if work[i][col] != 0), None)
        if piv is None:
            continue
        work[r], work[piv] = work[piv], work[r]
        inv_p = Fraction(1, 1) / work[r][col]
        for k in range(col, d_in):
            work[r][k] *= inv_p
        for i in range(d_out):
            if i != r and work[i][col] != 0:
                f = work[i][col]
                for k in range(col, d_in):
                    work[i][k] -= f * work[r][k]
        piv_cols.append(col)
        r += 1
        if r == d_out:
            break

    h_min = max(1, r)
    if r == 0:
        w1_r = [[Fraction(0) for _ in range(d_in)]]
        b1_r = [Fraction(0)]
        w2_r = [[Fraction(0)]]
        b2_r = [Fraction(0)]
        w3_r = [[Fraction(0)] for _ in range(d_out)]
        b3_r = list(c_end)
    else:
        r_right = [work[i][:] for i in range(r)]  # r x d_in
        c_left = [[m_end[i][pcol] for pcol in piv_cols] for i in range(d_out)]  # d_out x r
        w1_r = r_right
        b1_r = [Fraction(0) for _ in range(r)]
        w2_r = [[Fraction(1 if i == j else 0) for j in range(r)] for i in range(r)]
        b2_r = [Fraction(0) for _ in range(r)]
        w3_r = c_left
        b3_r = list(c_end)

    reduced = RationalLinearMLP(w1_r, b1_r, w2_r, b2_r, w3_r, b3_r)
    verdict = verify_rational_linear_equivalence(net, reduced)
    assert verdict.verdict == Verdict.UNSAT, "Internal rank-factorization soundness failure"

    orig_params = (
        len(net.w1) * d_in
        + len(net.b1)
        + len(net.w2) * len(net.w1)
        + len(net.b2)
        + d_out * len(net.w2)
        + d_out
    )
    red_params = h_min * d_in + h_min + h_min * h_min + h_min + d_out * h_min + d_out
    direct_affine_params = d_out * d_in + d_out
    factored_2layer_dense_params = (r * (d_in + d_out) + d_out) if r > 0 else d_out
    factored_2layer_manifold_dof = (r * (d_in + d_out - r) + d_out) if r > 0 else d_out
    crossover_rank = Fraction(d_in * d_out, d_in + d_out) if (d_in + d_out) > 0 else Fraction(0)
    return reduced, {
        "exact_end_to_end_rank": r,
        "orig_layer_ranks": net.layer_ranks(),
        "orig_hidden_dims": (len(net.w1), len(net.w2)),
        "reduced_hidden_dims": (h_min, h_min),
        "orig_params": orig_params,
        "reduced_params": red_params,
        "direct_single_affine_params": direct_affine_params,
        "factored_2layer_dense_params": factored_2layer_dense_params,
        "factored_2layer_manifold_dof": factored_2layer_manifold_dof,
        "min_exact_affine_params": min(direct_affine_params, factored_2layer_dense_params),
        "factored_beats_direct_dense_iff_rank_lt": str(crossover_rank),
        "factored_beats_direct_dense": bool(factored_2layer_dense_params < direct_affine_params),
        "equivalence_verdict": verdict.verdict.value,
    }


@dataclass(frozen=True)
class DirectAffineMap:
    """Minimal collapsed 1-layer affine operator y = M x + c over Q (`d_out * d_in + d_out` params,
    or `d_out` bias-only parameters when M == 0)."""

    weight: tuple[tuple[Fraction, ...], ...]
    bias: tuple[Fraction, ...]

    @property
    def d_out(self) -> int:
        return len(self.bias)

    @property
    def d_in(self) -> int:
        return len(self.weight[0]) if self.weight else 0

    @property
    def dense_param_count(self) -> int:
        return self.d_out * self.d_in + self.d_out

    @property
    def nonzero_or_bias_param_count(self) -> int:
        if all(v == 0 for row in self.weight for v in row):
            return self.d_out
        return self.dense_param_count

    def eval_q(self, x: list[Fraction]) -> list[Fraction]:
        return [
            self.bias[i] + sum(self.weight[i][j] * x[j] for j in range(self.d_in))
            for i in range(self.d_out)
        ]


@dataclass(frozen=True)
class Factored2LayerLinearMLP:
    """Bias-free bottleneck rank-r affine factorization y = C_left @ (R_right @ x) + c over Q:
      - Dense stored entries: `r * (d_in + d_out) + d_out` (or `d_out` when r == 0).
      - Intrinsic Grassmann/rank manifold DOF: `r * (d_in + d_out - r) + d_out` (modulo GL_r(Q)).
    Strictly beats `DirectAffineMap` (`d_in * d_out + d_out`) in dense parameter count iff
    `r < (d_in * d_out) / (d_in + d_out)`.
    """

    c_left: tuple[tuple[Fraction, ...], ...]   # d_out x r
    r_right: tuple[tuple[Fraction, ...], ...]  # r x d_in
    bias: tuple[Fraction, ...]                 # d_out

    @property
    def rank(self) -> int:
        return len(self.r_right)

    @property
    def d_out(self) -> int:
        return len(self.bias)

    @property
    def d_in(self) -> int:
        return len(self.r_right[0]) if self.r_right else 0

    @property
    def dense_param_count(self) -> int:
        r = self.rank
        if r == 0:
            return self.d_out
        return r * (self.d_in + self.d_out) + self.d_out

    @property
    def manifold_dof(self) -> int:
        r = self.rank
        if r == 0:
            return self.d_out
        return r * (self.d_in + self.d_out - r) + self.d_out

    def end_to_end_affine(self, d_in_override: int | None = None) -> tuple[list[list[Fraction]], list[Fraction]]:
        r = self.rank
        d_in = self.d_in if r > 0 else (d_in_override or 0)
        m = [
            [sum(self.c_left[i][k] * self.r_right[k][j] for k in range(r)) for j in range(d_in)]
            for i in range(self.d_out)
        ]
        return m, list(self.bias)


def collapse_and_factor_rational_linear_mlp(net: RationalLinearMLP) -> dict[str, Any]:
    """Compare all three exact representations of a deep affine network over Q:
      1. Direct collapsed single affine operator `y = M x + c` (`d_in * d_out + d_out` params).
      2. Minimal 2-factor rank-r operator `y = C (R x) + c` (`r * (d_in + d_out) + d_out` params).
      3. Padded 3-layer `RationalLinearMLP` schema (`h_min * d_in + h_min^2 + d_out * h_min + 2*h_min + d_out`).
    Certifies exact rational matrix-and-bias equality across all three representations.
    """
    m_end, c_end = net.end_to_end_affine()
    d_out = len(m_end)
    d_in = len(m_end[0]) if d_out else 0
    direct = DirectAffineMap(
        weight=tuple(tuple(v for v in row) for row in m_end),
        bias=tuple(c_end),
    )
    red_3layer, info = reduce_rational_linear_mlp(net)
    r = int(info["exact_end_to_end_rank"])
    if r == 0:
        factored = Factored2LayerLinearMLP(c_left=tuple(() for _ in range(d_out)), r_right=(), bias=tuple(c_end))
    else:
        factored = Factored2LayerLinearMLP(
            c_left=tuple(tuple(v for v in row) for row in red_3layer.w3),
            r_right=tuple(tuple(v for v in row) for row in red_3layer.w1),
            bias=tuple(c_end),
        )
    m_fac, c_fac = factored.end_to_end_affine(d_in_override=d_in)
    assert m_fac == m_end and c_fac == c_end, "Exact rank factorization mismatch over Q"
    return {
        "direct_affine": direct,
        "factored_2layer": factored,
        "reduced_3layer": red_3layer,
        "summary": info,
    }


# ============================================================================
# 2B. Certified Epsilon-Approximate Tanh Reduction & Multi-Layer Composition
# ============================================================================


def lean_tanh_lipschitz_prelude() -> str:
    """Self-contained Lean 4 Mathlib prelude (`0` `sorry`) proving from first principles:
      - `ax_abs_tanh_le_one (z : ℝ) : |ax_tanh z| ≤ 1`
      - `ax_tanh_lipschitz (a b : ℝ) : |ax_tanh a - ax_tanh b| ≤ |a - b|`
      - `ax_weighted_tanh_cluster_term` & `ax_pruned_tanh_term`
    Uses only pre-built `.olean` modules (`Mathlib.Analysis.Complex.Trigonometric`, `Ring`, `Linarith`, `NormNum`).
    """
    return (
        "import Mathlib.Tactic.Ring\n"
        "import Mathlib.Tactic.Linarith\n"
        "import Mathlib.Tactic.FieldSimp\n"
        "import Mathlib.Tactic.NormNum\n"
        "import Mathlib.Data.Real.Basic\n"
        "import Mathlib.Analysis.Complex.Trigonometric\n\n"
        "set_option linter.unusedVariables false\n\n"
        "noncomputable def ax_tanh (z : ℝ) : ℝ := Real.sinh z / Real.cosh z\n\n"
        "lemma ax_tanh_zero : ax_tanh 0 = 0 := by\n"
        "  unfold ax_tanh\n"
        "  rw [Real.sinh_zero, zero_div]\n\n"
        "lemma ax_tanh_neg (z : ℝ) : ax_tanh (-z) = -ax_tanh z := by\n"
        "  unfold ax_tanh\n"
        "  rw [Real.sinh_neg, Real.cosh_neg, neg_div]\n\n"
        "lemma ax_tanh_eq_real_tanh (z : ℝ) : ax_tanh z = Real.tanh z := by\n"
        "  unfold ax_tanh\n"
        "  exact (Real.tanh_eq_sinh_div_cosh z).symm\n\n"
        "lemma ax_abs_tanh_le_one (z : ℝ) : |ax_tanh z| ≤ 1 := by\n"
        "  rw [ax_tanh_eq_real_tanh]\n"
        "  exact (Real.abs_tanh_lt_one z).le\n\n"
        "lemma ax_one_le_cosh (x : ℝ) : 1 ≤ Real.cosh x := by\n"
        "  have hpos : 0 < Real.cosh x := Real.cosh_pos x\n"
        "  have hsq : 1 ≤ Real.cosh x ^ 2 := by\n"
        "    rw [Real.cosh_sq']\n"
        "    have hs : 0 ≤ Real.sinh x ^ 2 := sq_nonneg (Real.sinh x)\n"
        "    linarith\n"
        "  nlinarith\n\n"
        "lemma ax_sinh_nonneg_of_nonneg {d : ℝ} (hd : 0 ≤ d) : 0 ≤ Real.sinh d := by\n"
        "  rw [Real.sinh_eq]\n"
        "  have h1 : 1 ≤ Real.exp d := Real.one_le_exp hd\n"
        "  have h2 : Real.exp (-d) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)\n"
        "  linarith\n\n"
        "lemma ax_two_sub_mul_exp_le {d : ℝ} (hd : 0 ≤ d) : (2 - d) * Real.exp d ≤ 2 + d := by\n"
        "  by_cases hlt : d < 2\n"
        "  · have hexp := Real.exp_le_two_add_div_two_sub hd hlt\n"
        "    have hpos : 0 < 2 - d := by linarith\n"
        "    have hm := mul_le_mul_of_nonneg_left hexp hpos.le\n"
        "    have hcancel : (2 - d) * ((2 + d) / (2 - d)) = 2 + d := mul_div_cancel₀ (2 + d) (ne_of_gt hpos)\n"
        "    linarith\n"
        "  · have hge : 2 ≤ d := le_of_not_gt hlt\n"
        "    have hexp_pos : 0 < Real.exp d := Real.exp_pos d\n"
        "    have hnonpos : (2 - d) * Real.exp d ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) hexp_pos.le\n"
        "    linarith\n\n"
        "lemma ax_sinh_le_half_one_add_cosh {d : ℝ} (hd : 0 ≤ d) :\n"
        "    Real.sinh d ≤ d * ((1 + Real.cosh d) / 2) := by\n"
        "  have hbase := ax_two_sub_mul_exp_le hd\n"
        "  have hexp_neg_pos : 0 < Real.exp (-d) := Real.exp_pos (-d)\n"
        "  have hmul := mul_le_mul_of_nonneg_right hbase hexp_neg_pos.le\n"
        "  have hprod : Real.exp d * Real.exp (-d) = 1 := by\n"
        "    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]\n"
        "  rw [Real.sinh_eq, Real.cosh_eq]\n"
        "  nlinarith\n\n"
        "lemma ax_tanh_sub_le_of_le {b a : ℝ} (hba : b ≤ a) :\n"
        "    ax_tanh a - ax_tanh b ≤ a - b := by\n"
        "  unfold ax_tanh\n"
        "  have hca : 0 < Real.cosh a := Real.cosh_pos a\n"
        "  have hcb : 0 < Real.cosh b := Real.cosh_pos b\n"
        "  have hcab : 0 < Real.cosh a * Real.cosh b := mul_pos hca hcb\n"
        "  have hdiff : Real.sinh a / Real.cosh a - Real.sinh b / Real.cosh b =\n"
        "      Real.sinh (a - b) / (Real.cosh a * Real.cosh b) := by\n"
        "    rw [div_sub_div _ _ (ne_of_gt hca) (ne_of_gt hcb), Real.sinh_sub]\n"
        "  rw [hdiff, div_le_iff₀ hcab]\n"
        "  have hd : 0 ≤ a - b := sub_nonneg.mpr hba\n"
        "  have hsinh := ax_sinh_le_half_one_add_cosh hd\n"
        "  have hprod_cosh : (1 + Real.cosh (a - b)) / 2 ≤ Real.cosh a * Real.cosh b := by\n"
        "    have hsum : Real.cosh (a + b) + Real.cosh (a - b) = 2 * (Real.cosh a * Real.cosh b) := by\n"
        "      rw [Real.cosh_add, Real.cosh_sub]\n"
        "      ring\n"
        "    have hc_ab : 1 ≤ Real.cosh (a + b) := ax_one_le_cosh (a + b)\n"
        "    linarith\n"
        "  have hm := mul_le_mul_of_nonneg_left hprod_cosh hd\n"
        "  linarith\n\n"
        "lemma ax_tanh_nonneg_of_le {b a : ℝ} (hba : b ≤ a) :\n"
        "    0 ≤ ax_tanh a - ax_tanh b := by\n"
        "  unfold ax_tanh\n"
        "  have hca : 0 < Real.cosh a := Real.cosh_pos a\n"
        "  have hcb : 0 < Real.cosh b := Real.cosh_pos b\n"
        "  have hdiff : Real.sinh a / Real.cosh a - Real.sinh b / Real.cosh b =\n"
        "      Real.sinh (a - b) / (Real.cosh a * Real.cosh b) := by\n"
        "    rw [div_sub_div _ _ (ne_of_gt hca) (ne_of_gt hcb), Real.sinh_sub]\n"
        "  rw [hdiff]\n"
        "  exact div_nonneg (ax_sinh_nonneg_of_nonneg (sub_nonneg.mpr hba)) (mul_pos hca hcb).le\n\n"
        "theorem ax_tanh_lipschitz (a b : ℝ) : |ax_tanh a - ax_tanh b| ≤ |a - b| := by\n"
        "  rcases le_total b a with hba | hab\n"
        "  · rw [abs_of_nonneg (ax_tanh_nonneg_of_le hba), abs_of_nonneg (sub_nonneg.mpr hba)]\n"
        "    exact ax_tanh_sub_le_of_le hba\n"
        "  · rw [← abs_neg (ax_tanh a - ax_tanh b), neg_sub, ← abs_neg (a - b), neg_sub]\n"
        "    rw [abs_of_nonneg (ax_tanh_nonneg_of_le hab), abs_of_nonneg (sub_nonneg.mpr hab)]\n"
        "    exact ax_tanh_sub_le_of_le hab\n\n"
        "lemma ax_affine_ray_diff_bound (da db L x : ℝ) (hx : |x| ≤ L) :\n"
        "    |da * x + db| ≤ |da| * L + |db| := by\n"
        "  calc |da * x + db| ≤ |da * x| + |db| := abs_add_le (da * x) db\n"
        "    _ = |da| * |x| + |db| := by rw [abs_mul]\n"
        "    _ ≤ |da| * L + |db| := by linarith [mul_le_mul_of_nonneg_left hx (abs_nonneg da)]\n\n"
        "lemma ax_weighted_tanh_cluster_term (c w1 b1 w_star b_star L x : ℝ) (hx : |x| ≤ L) :\n"
        "    |c * (ax_tanh (w1 * x + b1) - ax_tanh (w_star * x + b_star))| ≤\n"
        "      |c| * (|w1 - w_star| * L + |b1 - b_star|) := by\n"
        "  rw [abs_mul]\n"
        "  have hlip : |ax_tanh (w1 * x + b1) - ax_tanh (w_star * x + b_star)| ≤\n"
        "      |(w1 - w_star) * x + (b1 - b_star)| := by\n"
        "    have heq : (w1 * x + b1) - (w_star * x + b_star) = (w1 - w_star) * x + (b1 - b_star) := by ring\n"
        "    simpa [heq] using ax_tanh_lipschitz (w1 * x + b1) (w_star * x + b_star)\n"
        "  have hray := ax_affine_ray_diff_bound (w1 - w_star) (b1 - b_star) L x hx\n"
        "  exact mul_le_mul_of_nonneg_left (le_trans hlip hray) (abs_nonneg c)\n\n"
        "lemma ax_pruned_tanh_term (c w1 b1 x : ℝ) :\n"
        "    |c * ax_tanh (w1 * x + b1)| ≤ |c| := by\n"
        "  rw [abs_mul]\n"
        "  have ht := ax_abs_tanh_le_one (w1 * x + b1)\n"
        "  nlinarith [abs_nonneg c]\n\n"
        "def sumRealList : List ℝ → ℝ\n"
        "  | [] => 0\n"
        "  | v :: vs => v + sumRealList vs\n\n"
        "lemma abs_sumRealList_le : ∀ (ts bs : List ℝ),\n"
        "    List.Forall₂ (fun t b => |t| ≤ b) ts bs → |sumRealList ts| ≤ sumRealList bs\n"
        "  | [], [], _ => by simp [sumRealList]\n"
        "  | t :: ts, b :: bs, List.Forall₂.cons htb hrest => by\n"
        "    simp only [sumRealList]\n"
        "    have ih := abs_sumRealList_le ts bs hrest\n"
        "    have htri := abs_add_le t (sumRealList ts)\n"
        "    linarith\n\n"
    )


def _weighted_median_rational(vals: list[Fraction], weights: list[Fraction]) -> Fraction:
    """Exact minimizer in Q of sum_i weights[i] * |vals[i] - v_star| for positive weights."""
    pairs = sorted(zip(vals, weights), key=lambda vw: vw[0])
    total_w = sum(weights, Fraction(0))
    acc = Fraction(0)
    for v, w in pairs:
        acc += w
        if 2 * acc >= total_w:
            return v
    return pairs[-1][0]


@dataclass(frozen=True)
class EpsilonTanhReductionCertificate:
    original: TanhMLP1D
    reduced: TanhMLP1D
    domain_L: Fraction
    ray_tol: Fraction
    prune_tol: Fraction
    exact_merged_units: int
    approx_merged_units: int
    pruned_small_units: int
    certified_sup_bound: Fraction
    cluster_term_bounds: tuple[Fraction, ...]
    pruned_term_bounds: tuple[Fraction, ...]
    lean_theorem: str


def reduce_tanh_mlp_epsilon_certified(
    net: TanhMLP1D,
    domain_L: Fraction | float | str = Fraction(2),
    ray_tol: Fraction | float | str = Fraction(1, 10),
    prune_tol: Fraction | float | str = Fraction(0),
    theorem_name: str = "tanh_reduction_eps_cert",
) -> EpsilonTanhReductionCertificate:
    """Certified epsilon-approximate structural reduction for 1D rational-parameter tanh MLPs:
      1. Applies exact zero-error Sussmann canonicalization (dead units, odd parity, exact ray merges).
      2. Prunes units with `|w2[i]| <= prune_tol`, adding exact rational `|w2[i]|` via `|tanh(z)| <= 1`.
      3. Clusters nearby canonical rays `(w1, b1)` under domain metric `|da| * L + |db| <= ray_tol`,
         picks the exact weighted-median optimal representative `(w_star, b_star)` in Q minimizing
         `sum_{i in C} |c_i| * (|w1_i - w_star| * L + |b1_i - b_star|)`, and sums outgoing weights.
      4. Emits an exact rational worst-case bound `certified_sup_bound` AND a complete Lean 4 theorem
         (`0` `sorry`) proving `∀ x : ℝ, |x| ≤ L → |f_orig(x) - f_red(x)| ≤ certified_sup_bound`.
    """
    L_q = Fraction(domain_L)
    rtol_q = Fraction(ray_tol)
    ptol_q = Fraction(prune_tol)
    assert L_q >= 0 and rtol_q >= 0 and ptol_q >= 0

    exact_cert = reduce_tanh_mlp_exact(net, theorem_name=f"{theorem_name}_exact_stage")
    can = exact_cert.reduced

    pruned_units: list[tuple[Fraction, Fraction, Fraction]] = []
    active_units: list[tuple[Fraction, Fraction, Fraction]] = []
    for a, b, c in zip(can.w1, can.b1, can.w2):
        if abs(c) <= ptol_q:
            pruned_units.append((a, b, c))
        else:
            active_units.append((a, b, c))

    # Sort active units by |c| descending so dominant units anchor clusters, then complete-linkage cluster:
    order = sorted(range(len(active_units)), key=lambda idx: (-abs(active_units[idx][2]), active_units[idx][0], active_units[idx][1]))
    clusters: list[list[tuple[Fraction, Fraction, Fraction]]] = []
    for idx in order:
        u = active_units[idx]
        placed = False
        for cl in clusters:
            if all(abs(u[0] - v[0]) * L_q + abs(u[1] - v[1]) <= rtol_q for v in cl):
                cl.append(u)
                placed = True
                break
        if not placed:
            clusters.append([u])

    new_w1: list[Fraction] = []
    new_b1: list[Fraction] = []
    new_w2: list[Fraction] = []

    # Track error decomposition terms `(kind, params, bound_q)`:
    # kind == "cluster": c * (ax_tanh (a*x+b) - ax_tanh (a_s*x+b_s))
    # kind == "prune":   c * ax_tanh (a*x+b)
    err_terms: list[tuple[str, tuple[Fraction, ...], Fraction]] = []
    cluster_bounds: list[Fraction] = []
    prune_bounds: list[Fraction] = []
    approx_merged = 0

    # Sort clusters canonically by representative ray
    cluster_reps: list[tuple[Fraction, Fraction, Fraction, list[tuple[Fraction, Fraction, Fraction]]]] = []
    for cl in clusters:
        ws = [abs(item[2]) for item in cl]
        a_star = _weighted_median_rational([item[0] for item in cl], ws)
        b_star = _weighted_median_rational([item[1] for item in cl], ws)
        c_sum = sum((item[2] for item in cl), Fraction(0))
        cluster_reps.append((a_star, b_star, c_sum, cl))

    cluster_reps.sort(key=lambda t: (t[0], t[1]))
    for a_star, b_star, c_sum, cl in cluster_reps:
        if len(cl) > 1:
            approx_merged += len(cl) - 1
        if c_sum != 0:
            new_w1.append(a_star)
            new_b1.append(b_star)
            new_w2.append(c_sum)
        else:
            approx_merged += 1  # Near-cancelling cluster eliminated completely!
        for a, b, c in cl:
            if a == a_star and b == b_star:
                continue
            q_bnd = abs(c) * (abs(a - a_star) * L_q + abs(b - b_star))
            cluster_bounds.append(q_bnd)
            err_terms.append(("cluster", (c, a, b, a_star, b_star), q_bnd))

    for a, b, c in pruned_units:
        q_bnd = abs(c)
        prune_bounds.append(q_bnd)
        err_terms.append(("prune", (c, a, b), q_bnd))

    reduced = TanhMLP1D(tuple(new_w1), tuple(new_b1), tuple(new_w2), can.b2)
    eps_cert = sum((t[2] for t in err_terms), Fraction(0))

    # Build Lean 4 theorem (`0` `sorry`) proving ∀ x : ℝ, |x| ≤ L → |orig(x) - red(x)| ≤ eps_cert:
    lhs_lean = net.to_lean_expr("x", tanh_ident="ax_tanh")
    rhs_lean = reduced.to_lean_expr("x", tanh_ident="ax_tanh")
    neg_rewrites: list[str] = []
    seen_neg: set[tuple[Fraction, Fraction]] = set()
    for a, b, _ in zip(net.w1, net.b1, net.w2):
        if (a, b) in seen_neg:
            continue
        if a == 0 and b == 0:
            seen_neg.add((a, b))
            neg_rewrites.append(
                f"    have hz_{len(neg_rewrites)} : ax_tanh ((0 : ℝ) * x + (0 : ℝ)) = 0 := by\n"
                "      have h0 : (0 : ℝ) * x + (0 : ℝ) = 0 := by ring\n"
                "      rw [h0, ax_tanh_zero]"
            )
        elif a < 0 or (a == 0 and b < 0):
            seen_neg.add((a, b))
            pos_a, pos_b = -a, -b
            neg_rewrites.append(
                f"    have hn_{len(neg_rewrites)} : ax_tanh ({_rat_lean(a)} * x + {_rat_lean(b)}) = "
                f"-ax_tanh ({_rat_lean(pos_a)} * x + {_rat_lean(pos_b)}) := by\n"
                f"      have harg : {_rat_lean(a)} * x + {_rat_lean(b)} = -({_rat_lean(pos_a)} * x + {_rat_lean(pos_b)}) := by ring\n"
                "      rw [harg, ax_tanh_neg]"
            )
    rw_names = [line.splitlines()[0].split(":")[0].replace("have", "").strip() for line in neg_rewrites]
    rw_line = f"\n    rw [{', '.join(rw_names)}]" if rw_names else ""
    neg_block = ("\n".join(neg_rewrites)) if neg_rewrites else ""

    # Collect all distinct positive canonical rays `(pos_a, pos_b)` appearing in `net`, `reduced`, or `err_terms`
    # so `generalize` turns every `ax_tanh (...)` atom into a plain variable `t_k : ℝ` before `ring`!
    can_rays_set: set[tuple[Fraction, Fraction]] = set()
    for a, b in list(zip(net.w1, net.b1)) + list(zip(reduced.w1, reduced.b1)):
        if a == 0 and b == 0:
            continue
        pa, pb = (-a, -b) if (a < 0 or (a == 0 and b < 0)) else (a, b)
        can_rays_set.add((pa, pb))
    for tkind, params, _ in err_terms:
        if tkind == "cluster":
            _, a, b, a_s, b_s = params
            can_rays_set.add((a, b))
            can_rays_set.add((a_s, b_s))
        else:
            _, a, b = params
            can_rays_set.add((a, b))

    gen_lines = [
        f"    generalize ax_tanh ({_rat_lean(pa)} * x + {_rat_lean(pb)}) = tg_{idx_g}"
        for idx_g, (pa, pb) in enumerate(sorted(can_rays_set))
    ]
    gen_block = ("\n" + "\n".join(gen_lines)) if gen_lines else ""

    if not err_terms:
        lean_thm = (
            f"theorem {theorem_name} (x : ℝ) (hx : |x| ≤ {_rat_lean(L_q)}) :\n"
            f"    |{lhs_lean} - ({rhs_lean})| ≤ {_rat_lean(eps_cert)} := by\n"
            f"  have hdecomp : {lhs_lean} - ({rhs_lean}) = 0 := by\n"
            f"{neg_block}{rw_line}{gen_block}\n"
            f"    ring\n"
            f"  rw [hdecomp]\n"
            f"  norm_num\n"
        )
    else:
        term_exprs: list[str] = []
        bound_exprs: list[str] = []
        bound_lines: list[str] = []
        for idx_t, (tkind, params, q_bnd) in enumerate(err_terms):
            q_s = _rat_lean(q_bnd)
            bound_exprs.append(q_s)
            if tkind == "cluster":
                c, a, b, a_s, b_s = params
                texpr = (
                    f"({_rat_lean(c)} * (ax_tanh ({_rat_lean(a)} * x + {_rat_lean(b)}) - "
                    f"ax_tanh ({_rat_lean(a_s)} * x + {_rat_lean(b_s)})))"
                )
                term_exprs.append(texpr)
                bound_lines.append(
                    f"  have hb_{idx_t} : |{texpr}| ≤ {q_s} := by\n"
                    f"    have hstep := ax_weighted_tanh_cluster_term {_rat_lean(c)} {_rat_lean(a)} {_rat_lean(b)} "
                    f"{_rat_lean(a_s)} {_rat_lean(b_s)} {_rat_lean(L_q)} x hx\n"
                    f"    have hnum : |{_rat_lean(c)}| * (|{_rat_lean(a)} - {_rat_lean(a_s)}| * {_rat_lean(L_q)} + "
                    f"|{_rat_lean(b)} - {_rat_lean(b_s)}|) = {q_s} := by norm_num\n"
                    f"    linarith"
                )
            else:
                c, a, b = params
                texpr = f"({_rat_lean(c)} * ax_tanh ({_rat_lean(a)} * x + {_rat_lean(b)}))"
                term_exprs.append(texpr)
                bound_lines.append(
                    f"  have hb_{idx_t} : |{texpr}| ≤ {q_s} := by\n"
                    f"    have hstep := ax_pruned_tanh_term {_rat_lean(c)} {_rat_lean(a)} {_rat_lean(b)} x\n"
                    f"    have hnum : |{_rat_lean(c)}| = {q_s} := by norm_num\n"
                    f"    linarith"
                )

        ts_list_str = "[" + ", ".join(term_exprs) + "]"
        bs_list_str = "[" + ", ".join(bound_exprs) + "]"
        forall2_term = "List.Forall₂.nil"
        for idx_t in range(len(err_terms) - 1, -1, -1):
            forall2_term = f"(List.Forall₂.cons hb_{idx_t} {forall2_term})"

        lean_thm = (
            f"theorem {theorem_name} (x : ℝ) (hx : |x| ≤ {_rat_lean(L_q)}) :\n"
            f"    |{lhs_lean} - ({rhs_lean})| ≤ {_rat_lean(eps_cert)} := by\n"
            f"  have hdecomp : {lhs_lean} - ({rhs_lean}) = sumRealList {ts_list_str} := by\n"
            f"    dsimp only [sumRealList]\n"
            f"{neg_block}{rw_line}{gen_block}\n"
            f"    ring\n"
            + "\n".join(bound_lines)
            + f"\n  have hlist : |sumRealList {ts_list_str}| ≤ sumRealList {bs_list_str} := "
            f"abs_sumRealList_le {ts_list_str} {bs_list_str} {forall2_term}\n"
            f"  have hsum_q : sumRealList {bs_list_str} = {_rat_lean(eps_cert)} := by\n"
            f"    dsimp only [sumRealList]\n"
            f"    norm_num\n"
            f"  rw [hdecomp]\n"
            f"  linarith\n"
        )

    return EpsilonTanhReductionCertificate(
        original=net,
        reduced=reduced,
        domain_L=L_q,
        ray_tol=rtol_q,
        prune_tol=ptol_q,
        exact_merged_units=(
            exact_cert.pruned_zero_out
            + exact_cert.folded_constant_units
            + exact_cert.merged_duplicate_or_opposite_units
            + 2 * exact_cert.cancelled_zero_sum_groups
        ),
        approx_merged_units=approx_merged,
        pruned_small_units=len(pruned_units),
        certified_sup_bound=eps_cert,
        cluster_term_bounds=tuple(cluster_bounds),
        pruned_term_bounds=tuple(prune_bounds),
        lean_theorem=lean_thm,
    )


def enclose_tanh_sup_diff_iv(
    net_a: TanhMLP1D,
    net_b: TanhMLP1D,
    domain_L: Fraction | float | str = Fraction(2),
    n_subintervals: int = 256,
    dps: int = 45,
) -> dict[str, Any]:
    """Rigorous outward-rounded interval branch-and-subdivision enclosure of
    `sup_{x in [-L, L]} |net_a(x) - net_b(x)|` using 45-digit `mpmath.iv`.
    Returns both a certified point lower bound `sup_lower_bound` and a certified
    uniform interval upper bound `sup_upper_bound` over the entire compact interval `[-L, L]`.
    """
    import mpmath

    old_dps = mpmath.iv.dps
    mpmath.iv.dps = dps
    try:
        L_q = Fraction(domain_L)
        one = mpmath.iv.mpf(1)
        two = mpmath.iv.mpf(2)

        def _eval_net_iv(net: TanhMLP1D, x_iv):
            acc = mpmath.iv.mpf(net.b2.numerator) / mpmath.iv.mpf(net.b2.denominator)
            for a, b, c in zip(net.w1, net.b1, net.w2):
                av = mpmath.iv.mpf(a.numerator) / mpmath.iv.mpf(a.denominator)
                bv = mpmath.iv.mpf(b.numerator) / mpmath.iv.mpf(b.denominator)
                cv = mpmath.iv.mpf(c.numerator) / mpmath.iv.mpf(c.denominator)
                z = av * x_iv + bv
                if float(z.a) >= 0.0:
                    tz = two / (mpmath.iv.exp(-two * z) + one) - one
                elif float(z.b) <= 0.0:
                    tz = one - two / (mpmath.iv.exp(two * z) + one)
                else:
                    za = mpmath.iv.mpf([z.a, z.a])
                    zb = mpmath.iv.mpf([z.b, z.b])
                    ta = one - two / (mpmath.iv.exp(two * za) + one)
                    tb = two / (mpmath.iv.exp(-two * zb) + one) - one
                    tz = mpmath.iv.mpf([ta.a, tb.b])
                acc = acc + cv * tz
            return acc

        def _eval_net_deriv_iv(net: TanhMLP1D, x_iv):
            acc = mpmath.iv.mpf(0)
            for a, b, c in zip(net.w1, net.b1, net.w2):
                av = mpmath.iv.mpf(a.numerator) / mpmath.iv.mpf(a.denominator)
                bv = mpmath.iv.mpf(b.numerator) / mpmath.iv.mpf(b.denominator)
                cv = mpmath.iv.mpf(c.numerator) / mpmath.iv.mpf(c.denominator)
                z = av * x_iv + bv
                if float(z.a) >= 0.0:
                    tz = two / (mpmath.iv.exp(-two * z) + one) - one
                elif float(z.b) <= 0.0:
                    tz = one - two / (mpmath.iv.exp(two * z) + one)
                else:
                    za = mpmath.iv.mpf([z.a, z.a])
                    zb = mpmath.iv.mpf([z.b, z.b])
                    ta = one - two / (mpmath.iv.exp(two * za) + one)
                    tb = two / (mpmath.iv.exp(-two * zb) + one) - one
                    tz = mpmath.iv.mpf([ta.a, tb.b])
                sech2 = one - tz * tz
                acc = acc + (cv * av) * sech2
            return acc

        # Algebraically cancel shared rays first (`net_diff = reduce_tanh_mlp_exact(net_a - net_b)`)
        # and apply centered Mean-Value Interval Form `d(x_mid) + d'(x_box) * (x_box - x_mid)` for O(h^2) tightness!
        diff_net = reduce_tanh_mlp_exact(
            TanhMLP1D(
                w1=net_a.w1 + net_b.w1,
                b1=net_a.b1 + net_b.b1,
                w2=net_a.w2 + tuple(-c for c in net_b.w2),
                b2=net_a.b2 - net_b.b2,
            )
        ).reduced

        sup_lo = 0.0
        sup_hi = 0.0
        step = (2 * L_q) / n_subintervals
        for k in range(n_subintervals):
            left_q = -L_q + k * step
            right_q = left_q + step
            mid_q = (left_q + right_q) / 2
            x_box = mpmath.iv.mpf(
                [
                    (mpmath.iv.mpf(left_q.numerator) / mpmath.iv.mpf(left_q.denominator)).a,
                    (mpmath.iv.mpf(right_q.numerator) / mpmath.iv.mpf(right_q.denominator)).b,
                ]
            )
            x_mid = mpmath.iv.mpf(mid_q.numerator) / mpmath.iv.mpf(mid_q.denominator)
            d_mid = _eval_net_iv(diff_net, x_mid)
            dd_box = _eval_net_deriv_iv(diff_net, x_box)
            mv_box = abs(d_mid + dd_box * (x_box - x_mid))
            direct_box = abs(_eval_net_iv(diff_net, x_box))
            sup_hi = max(sup_hi, min(float(mv_box.b), float(direct_box.b)))
            sup_lo = max(sup_lo, float(abs(d_mid).a))

        for end_q in (-L_q, L_q):
            xe = mpmath.iv.mpf(end_q.numerator) / mpmath.iv.mpf(end_q.denominator)
            de = abs(_eval_net_iv(diff_net, xe))
            sup_lo = max(sup_lo, float(de.a))

        return {
            "sup_lower_bound": sup_lo,
            "sup_upper_bound": sup_hi,
            "enclosure_width": max(0.0, sup_hi - sup_lo),
            "n_subintervals": n_subintervals,
            "dps": dps,
        }
    finally:
        mpmath.iv.dps = old_dps


def propagate_multilayer_tanh_lipschitz_bounds(
    weights_orig: list[torch.Tensor],
    domain_L: float = 2.0,
    cluster_cos_tol: float = 0.02,
    prune_tol: float = 0.02,
) -> dict[str, Any]:
    """Certified epsilon-approximate neuron clustering across a K-hidden-layer float64 tanh MLP
    `[W_1, b_1, W_2, b_2, ..., W_{K+1}, b_{K+1}]` on `[-L, L]`.
    Demonstrates both:
      1. Sound layerwise global Lipschitz propagation:
         - Merging neurons i in cluster C at hidden layer k replaces rows `(W_k[i], b_k[i])` by
           centroid `(w_star, b_star)` and sums columns `W_{k+1}[:, i]`.
         - For each downstream unit r in layer k+1, the perturbation introduced at layer k is bounded by:
           `delta_{k+1}[r] = sum_{C} sum_{i in C} |W_{k+1}[r, i]| * (||w_i - w_star||_1 * M_{k-1} + |b_i - b_star|)`
           plus upstream propagated error `sum_j |W_{k+1, red}[r, j]| * eps_k[j]` (since `|tanh(u) - tanh(v)| <= |u - v|`).
      2. How worst-case global Lipschitz bounds loosen exponentially with depth `prod_k ||W_k||_{inf->inf}`
         relative to the observed dense-grid supremum error `||f_orig - f_red||_{L^inf}`.
    """
    assert len(weights_orig) >= 4 and len(weights_orig) % 2 == 0
    n_hidden = (len(weights_orig) // 2) - 1
    ws_cur = [t.detach().double().clone() for t in weights_orig]

    total_cert_bound = 0.0
    layer_reports: list[dict[str, Any]] = []

    # Telescoping intermediate networks f^(0) = f_orig -> f^(1) -> ... -> f^(K) = f_red:
    # At step k, f^(k-1) and f^(k) share IDENTICAL layers 0..k-1 and IDENTICAL layers k+1..K,
    # differing ONLY by clustering/pruning hidden layer k! By triangle inequality:
    #   ||f_orig - f_red||_{L^inf} <= sum_{k=1}^K ||f^(k-1) - f^(k)||_{L^inf}.
    for k in range(n_hidden):
        W_in = ws_cur[2 * k].numpy()       # [H_k, D_prev]
        b_in = ws_cur[2 * k + 1].numpy()   # [H_k]
        W_out = ws_cur[2 * k + 2].numpy()  # [D_next, H_k]
        b_out = ws_cur[2 * k + 3].numpy()  # [D_next]
        in_bound = float(domain_L) if k == 0 else 1.0

        H_k, D_prev = W_in.shape
        D_next = W_out.shape[0]

        W_can = W_in.copy()
        b_can = b_in.copy()
        W_out_can = W_out.copy()
        for i in range(H_k):
            vec = np.concatenate([W_can[i], [b_can[i]]])
            nz = np.flatnonzero(np.abs(vec) > 1e-15)
            if len(nz) > 0 and vec[nz[0]] < 0:
                W_can[i] = -W_can[i]
                b_can[i] = -b_can[i]
                W_out_can[:, i] = -W_out_can[:, i]

        col_l1 = np.sum(np.abs(W_out_can), axis=0)
        keep_idx = [i for i in range(H_k) if col_l1[i] > prune_tol]
        pruned_idx = [i for i in range(H_k) if col_l1[i] <= prune_tol]

        order = sorted(keep_idx, key=lambda idx: -col_l1[idx])
        clusters: list[list[int]] = []
        for idx in order:
            placed = False
            for cl in clusters:
                if all(
                    float(np.sum(np.abs(W_can[idx] - W_can[j])) * in_bound + abs(b_can[idx] - b_can[j])) <= cluster_cos_tol
                    for j in cl
                ):
                    cl.append(idx)
                    placed = True
                    break
            if not placed:
                clusters.append([idx])

        H_red = max(1, len(clusters))
        W_in_red = np.zeros((H_red, D_prev), dtype=np.float64)
        b_in_red = np.zeros((H_red,), dtype=np.float64)
        W_out_red = np.zeros((D_next, H_red), dtype=np.float64)

        delta_pre = np.zeros(D_next, dtype=np.float64)
        for i in pruned_idx:
            delta_pre += np.abs(W_out_can[:, i])

        for c_idx, cl in enumerate(clusters):
            weights_cl = np.array([max(col_l1[i], 1e-15) for i in cl])
            w_star = np.zeros(D_prev, dtype=np.float64)
            for d in range(D_prev):
                w_star[d] = float(
                    _weighted_median_rational(
                        [Fraction(float(W_can[i, d])) for i in cl],
                        [Fraction(float(w)) for w in weights_cl],
                    )
                )
            b_star = float(
                _weighted_median_rational(
                    [Fraction(float(b_can[i])) for i in cl],
                    [Fraction(float(w)) for w in weights_cl],
                )
            )
            w_out_sum = np.sum(W_out_can[:, cl], axis=1)
            W_in_red[c_idx] = w_star
            b_in_red[c_idx] = b_star
            W_out_red[:, c_idx] = w_out_sum

            for i in cl:
                ray_shift = float(np.sum(np.abs(W_can[i] - w_star)) * in_bound + abs(b_can[i] - b_star))
                delta_pre += np.abs(W_out_can[:, i]) * ray_shift

        ws_cur[2 * k] = torch.from_numpy(W_in_red)
        ws_cur[2 * k + 1] = torch.from_numpy(b_in_red)
        ws_cur[2 * k + 2] = torch.from_numpy(W_out_red)
        ws_cur[2 * k + 3] = torch.from_numpy(b_out)

        # Propagate `delta_pre` forward through remaining layers `j = k + 1 .. n_hidden - 1`:
        e_vec = delta_pre.copy()
        for j in range(k + 1, n_hidden):
            e_post_tanh = np.minimum(2.0, e_vec)  # |tanh(u) - tanh(v)| <= min(2, |u - v|)
            W_next_j = ws_cur[2 * (j + 1)].numpy()
            e_vec = np.abs(W_next_j) @ e_post_tanh

        step_cert = float(np.max(e_vec))
        total_cert_bound += step_cert

        layer_reports.append(
            {
                "layer": k + 1,
                "orig_width": H_k,
                "reduced_width": H_red if clusters else 0,
                "pruned_units": len(pruned_idx),
                "merged_units": len(keep_idx) - len(clusters),
                "local_preact_bound": float(np.max(delta_pre)),
                "propagated_output_bound_from_layer": step_cert,
                "operator_inf_norm_W_out": float(np.max(np.sum(np.abs(W_out_red), axis=1))),
            }
        )

    # Evaluate observed dense-grid L^inf and L^2 error on 4,097 points in [-L, L]:
    xg = torch.linspace(-domain_L, domain_L, 4097, dtype=torch.float64)[:, None]

    def _fwd_k(ws: list[torch.Tensor], x_in: torch.Tensor) -> torch.Tensor:
        h = x_in
        n_l = len(ws) // 2
        for li in range(n_l):
            h = h @ ws[2 * li].double().T + ws[2 * li + 1].double()
            if li < n_l - 1:
                h = torch.tanh(h)
        return h[:, 0]

    y_orig = _fwd_k(weights_orig, xg)
    y_red = _fwd_k(ws_cur, xg)
    obs_sup = float((y_orig - y_red).abs().max())
    obs_rmse = float(torch.sqrt(torch.mean((y_orig - y_red) ** 2)))
    cert_sup = float(total_cert_bound)

    orig_p = sum(int(t.numel()) for t in weights_orig)
    red_p = sum(int(t.numel()) for t in ws_cur)
    return {
        "n_hidden_layers": n_hidden,
        "orig_params": orig_p,
        "reduced_params": red_p,
        "reduced_weights": ws_cur,
        "certified_sup_bound": cert_sup,
        "observed_grid_sup_error": obs_sup,
        "observed_grid_rmse": obs_rmse,
        "bound_to_observed_looseness_ratio": (cert_sup / obs_sup) if obs_sup > 1e-15 else 1.0,
        "soundness_holds": bool(obs_sup <= cert_sup + 1e-12),
        "layer_reports": layer_reports,
    }


# ============================================================================
# 3. Combining Small Mathematical Networks (Objectives A, B, C)
# ============================================================================


@dataclass(frozen=True)
class DualOutputTanhMLP1D:
    """Shared-trunk 1 -> H_shared -> 2 tanh network computing (f(x), g(x)):
        y_0(x) = b2_0 + sum_i w2_0[i] * tanh(w1[i] * x + b1[i])
        y_1(x) = b2_1 + sum_i w2_1[i] * tanh(w1[i] * x + b1[i]).
    """

    w1: tuple[Fraction, ...]
    b1: tuple[Fraction, ...]
    w2_f: tuple[Fraction, ...]
    w2_g: tuple[Fraction, ...]
    b2_f: Fraction
    b2_g: Fraction

    @property
    def hidden_dim(self) -> int:
        return len(self.w1)

    @property
    def param_count(self) -> int:
        # w1 (H) + b1 (H) + w2_f (H) + w2_g (H) + b2_f (1) + b2_g (1) = 4H + 2
        return 4 * len(self.w1) + 2

    def extract_head(self, head: int) -> TanhMLP1D:
        if head == 0:
            return TanhMLP1D(self.w1, self.b1, self.w2_f, self.b2_f)
        if head == 1:
            return TanhMLP1D(self.w1, self.b1, self.w2_g, self.b2_g)
        raise ValueError(f"Invalid head index {head}")


def combine_dual_output_exact(net_f: TanhMLP1D, net_g: TanhMLP1D) -> tuple[DualOutputTanhMLP1D, dict[str, Any]]:
    """Objective A: Preserve BOTH f(x) and g(x) independently and EXACTLY in a
    single shared-trunk representation `1 -> H_shared -> 2`.
    Shares any canonicalized ray `(w1, b1)` (including opposite-sign `-w1, -b1`
    rays via odd parity!) across `f` and `g`.
    """
    rf = reduce_tanh_mlp_exact(net_f).reduced
    rg = reduce_tanh_mlp_exact(net_g).reduced

    map_f = {(a, b): c for a, b, c in zip(rf.w1, rf.b1, rf.w2)}
    map_g = {(a, b): c for a, b, c in zip(rg.w1, rg.b1, rg.w2)}
    all_keys = sorted(set(map_f.keys()) | set(map_g.keys()))
    shared_keys = set(map_f.keys()) & set(map_g.keys())

    w1_s = tuple(k[0] for k in all_keys)
    b1_s = tuple(k[1] for k in all_keys)
    w2_fs = tuple(map_f.get(k, Fraction(0)) for k in all_keys)
    w2_gs = tuple(map_g.get(k, Fraction(0)) for k in all_keys)
    dual = DualOutputTanhMLP1D(w1_s, b1_s, w2_fs, w2_gs, rf.b2, rg.b2)

    vf = verify_tanh_1d_difference_iv(net_f, dual.extract_head(0))
    vg = verify_tanh_1d_difference_iv(net_g, dual.extract_head(1))
    assert vf.verdict == Verdict.UNSAT and vg.verdict == Verdict.UNSAT

    separate_params = net_f.param_count + net_g.param_count
    separate_reduced_params = rf.param_count + rg.param_count
    return dual, {
        "orig_separate_params": separate_params,
        "reduced_separate_params": separate_reduced_params,
        "shared_trunk_params": dual.param_count,
        "orig_nonlinear_evals": net_f.nonlinear_ops + net_g.nonlinear_ops,
        "shared_nonlinear_evals": dual.hidden_dim,
        "shared_ray_count": len(shared_keys),
        "head0_verdict": vf.verdict.value,
        "head1_verdict": vg.verdict.value,
    }


def combine_linear_combination_exact(
    net_f: TanhMLP1D,
    net_g: TanhMLP1D,
    alpha: Fraction = Fraction(1),
    beta: Fraction = Fraction(1),
    theorem_name: str = "combined_sum_exact",
) -> TanhReductionCertificate:
    """Objective B: Construct minimal exact single-output representation for the
    specified combined function h(x) = alpha * f(x) + beta * g(x).
    """
    concat = TanhMLP1D(
        w1=net_f.w1 + net_g.w1,
        b1=net_f.b1 + net_g.b1,
        w2=tuple(alpha * c for c in net_f.w2) + tuple(beta * c for c in net_g.w2),
        b2=alpha * net_f.b2 + beta * net_g.b2,
    )
    return reduce_tanh_mlp_exact(concat, theorem_name=theorem_name)


def _linear_sum_assignment_min(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) Kuhn-Munkres Hungarian algorithm minimizing sum_i cost[i, col[i]]
    with zero external (scipy) dependencies."""
    c = np.asarray(cost, dtype=np.float64)
    n = c.shape[0]
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(c[i0 - 1, j - 1] - u[i0] - v[j])
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0 != 0:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
    col_ind = np.zeros(n, dtype=np.int64)
    for j in range(1, n + 1):
        if p[j] > 0:
            col_ind[p[j] - 1] = j - 1
    return np.arange(n, dtype=np.int64), col_ind


def git_rebasin_align_1d_tanh_2layer(
    weights_a: list[torch.Tensor], weights_b: list[torch.Tensor], n_iters: int = 12
) -> list[torch.Tensor]:
    """Objective C (Git Re-Basin, Ainsworth et al. 2022, generalized to hyperoctahedral
    sign + permutation group (Z_2^H1 x| S_H1) x (Z_2^H2 x| S_H2) for tanh MLPs):
    Alternating coordinate-ascent maximization of <theta_A, g . theta_B> via
    signed Hungarian / linear-sum assignment!
    """
    wa = [t.detach().double().clone() for t in weights_a]
    wb = [t.detach().double().clone() for t in weights_b]
    h1 = wa[0].shape[0]
    h2 = wa[2].shape[0]

    p1 = np.arange(h1)
    s1 = np.ones(h1, dtype=np.float64)
    p2 = np.arange(h2)
    s2 = np.ones(h2, dtype=np.float64)

    for _ in range(n_iters):
        # Optimize (p1, s1) on Layer 1 given current (p2, s2):
        # Similarity matrix S1[i, i'] = <wa_w1[i], wb_w1[i']> + wa_b1[i]*wb_b1[i'] + sum_j (wa_w2[j, i] * s2[j] * wb_w2[p2[j], i'])
        w2_b_p2 = (s2[:, None]) * wb[2].numpy()[p2, :]  # [H2, H1]
        sim1 = (
            wa[0].numpy() @ wb[0].numpy().T
            + np.outer(wa[1].numpy(), wb[1].numpy())
            + wa[2].numpy().T @ w2_b_p2
        )  # [H1, H1]
        abs_sim1 = np.abs(sim1)
        row_ind, col_ind = _linear_sum_assignment_min(-abs_sim1)
        p1 = col_ind
        s1 = np.where(sim1[row_ind, col_ind] >= 0.0, 1.0, -1.0)

        # Optimize (p2, s2) on Layer 2 given current (p1, s1):
        w2_b_p1 = wb[2].numpy()[:, p1] * (s1[None, :])  # [H2, H1]
        sim2 = (
            wa[2].numpy() @ w2_b_p1.T
            + np.outer(wa[3].numpy(), wb[3].numpy())
            + wa[4].numpy().T @ wb[4].numpy()
        )  # [H2, H2]
        abs_sim2 = np.abs(sim2)
        row_ind2, col_ind2 = _linear_sum_assignment_min(-abs_sim2)
        p2 = col_ind2
        s2 = np.where(sim2[row_ind2, col_ind2] >= 0.0, 1.0, -1.0)

    p1_t = torch.tensor(p1, dtype=torch.long)
    s1_t = torch.tensor(s1, dtype=weights_b[0].dtype)
    p2_t = torch.tensor(p2, dtype=torch.long)
    s2_t = torch.tensor(s2, dtype=weights_b[0].dtype)

    from llmopt.weightspace.circuits import apply_hyperoctahedral_gauge

    return apply_hyperoctahedral_gauge(weights_b, p1_t, s1_t, p2_t, s2_t)


# ============================================================================
# 4. Self-Contained Rate-Distortion Wire Containers (`WCRD`)
# ============================================================================

_WCRD_MAGIC = b"WCRD"
_KIND_RAW_FP32 = 1
_KIND_RAW_BF16 = 2
_KIND_CANON_FP32 = 3
_KIND_CANON_FP32_COSET = 4
_KIND_LEGENDRE_INT16 = 5
_KIND_CHEBYSHEV_INT16 = 6
_KIND_SYM_UTF8 = 7
_KIND_FOURIER_INT16 = 8
_KIND_HERMITE_INT16 = 9
_KIND_PWLINEAR_INT16 = 10
_KIND_CUBIC_HERMITE_INT16 = 11
_KIND_WAVELET_HAAR_INT16 = 12
_KIND_WAVELET_DB4_INT16 = 13
_KIND_TANH1D_RAT = 14
_KIND_TANH1D_FP16 = 15
_KIND_SPECTRAL_MULTIBAND = 16
_KIND_MATH_IR_DAG = 17

_WMDL_MAGIC = b"WMDL"
_WXDT_MAGIC = b"WXDT"


def _pack_svarint(val: int) -> bytes:
    """Zigzag + LEB128 unsigned varint for arbitrary-precision exact signed integers."""
    zz = (val << 1) ^ (-1 if val < 0 else 0)
    out = bytearray()
    while True:
        b = zz & 0x7F
        zz >>= 7
        if zz:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _unpack_svarint(buf: bytes, pos: int) -> tuple[int, int]:
    zz = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        zz |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    val = (zz >> 1) ^ -(zz & 1)
    return val, pos


# Exact orthonormal Daubechies-D4 scaling/wavelet filters:
_DB4_H = np.array(
    [
        (1.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
        (3.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
        (3.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
        (1.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
    ],
    dtype=np.float64,
)
_DB4_G = np.array([_DB4_H[3], -_DB4_H[2], _DB4_H[1], -_DB4_H[0]], dtype=np.float64)


def dwt1d_orthogonal(sig: np.ndarray, wavelet: str = "haar") -> np.ndarray:
    """Exact multi-level periodic orthogonal 1D DWT on power-of-two array `sig` (`haar` or `db4`)."""
    a = np.asarray(sig, dtype=np.float64).copy()
    n = len(a)
    assert n >= 4 and (n & (n - 1)) == 0
    out = a.copy()
    cur = n
    min_sz = 2 if wavelet == "haar" else 4
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    while cur >= min_sz:
        sub = out[:cur]
        half = cur // 2
        lo = np.zeros(half, dtype=np.float64)
        hi = np.zeros(half, dtype=np.float64)
        if wavelet == "haar":
            lo = (sub[0::2] + sub[1::2]) * inv_sqrt2
            hi = (sub[0::2] - sub[1::2]) * inv_sqrt2
        elif wavelet == "db4":
            for i in range(half):
                idx = (2 * i + np.arange(4)) % cur
                lo[i] = float(np.dot(_DB4_H, sub[idx]))
                hi[i] = float(np.dot(_DB4_G, sub[idx]))
        else:
            raise ValueError(f"Unsupported wavelet: {wavelet!r}")
        out[:half] = lo
        out[half:cur] = hi
        cur = half
    return out


def idwt1d_orthogonal(coeffs: np.ndarray, wavelet: str = "haar") -> np.ndarray:
    """Exact inverse of `dwt1d_orthogonal` (`||idwt(dwt(x)) - x||_inf < 1e-14`)."""
    out = np.asarray(coeffs, dtype=np.float64).copy()
    n = len(out)
    assert n >= 4 and (n & (n - 1)) == 0
    cur = 2 if wavelet == "haar" else 4
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    while cur <= n:
        half = cur // 2
        lo = out[:half].copy()
        hi = out[half:cur].copy()
        rec = np.zeros(cur, dtype=np.float64)
        if wavelet == "haar":
            rec[0::2] = (lo + hi) * inv_sqrt2
            rec[1::2] = (lo - hi) * inv_sqrt2
        elif wavelet == "db4":
            for i in range(half):
                idx = (2 * i + np.arange(4)) % cur
                rec[idx] += lo[i] * _DB4_H + hi[i] * _DB4_G
        else:
            raise ValueError(f"Unsupported wavelet: {wavelet!r}")
        out[:cur] = rec
        cur *= 2
    return out


def eval_hermite_functions_1d(x: np.ndarray, max_deg: int, alpha: float = 1.0) -> np.ndarray:
    """Evaluate orthonormal Hermite functions `psi_m(x; alpha)` (`m = 0..max_deg`) satisfying
    `int_{-inf}^{inf} psi_m(x) psi_n(x) dx = delta_{mn}` via stable three-term recurrence!
    Recurrence for `phi_m(z) = (2^m m! sqrt(pi))^{-1/2} exp(-z^2/2) H_m(z)`:
      `phi_0(z) = pi^{-1/4} exp(-z^2/2)`
      `phi_1(z) = sqrt(2) z phi_0(z)`
      `phi_m(z) = sqrt(2 / m) z phi_{m-1}(z) - sqrt((m - 1) / m) phi_{m-2}(z)`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    z = alpha * x_arr
    basis = np.zeros((max_deg + 1,) + x_arr.shape, dtype=np.float64)
    basis[0] = math.sqrt(alpha) * (math.pi ** -0.25) * np.exp(-0.5 * z * z)
    if max_deg >= 1:
        basis[1] = math.sqrt(2.0) * z * basis[0]
    for m in range(2, max_deg + 1):
        basis[m] = math.sqrt(2.0 / m) * z * basis[m - 1] - math.sqrt((m - 1.0) / m) * basis[m - 2]
    return basis


def encode_self_contained_repr(
    kind: str,
    *,
    domain_half_width: float = 2.0,
    weights: list[torch.Tensor] | None = None,
    coeffs: np.ndarray | None = None,
    sym_expr: str | None = None,
    hermite_alpha: float = 1.5,
    knots_x: np.ndarray | None = None,
    knots_y: np.ndarray | None = None,
    knots_dy: np.ndarray | None = None,
    wavelet_grid_n: int = 256,
    wavelet_keep_k: int = 16,
    tanh_net: TanhMLP1D | None = None,
    math_ir_prog: Any | None = None,
) -> bytes:
    """Pack a 1D function representation into a 100% self-contained byte container
    including magic, kind, domain [-L, L], architecture/degree/scale metadata, and payload.
    Header prefix (10 bytes): `4s` "WCRD" + `B` version(1) + `B` kind + `f` domain_half_width.
    """
    hdr = bytearray(struct.pack("<4sBBf", _WCRD_MAGIC, 1, 0, float(domain_half_width)))
    if kind == "raw_fp32":
        assert weights is not None
        hdr[5] = _KIND_RAW_FP32
        h1, h2 = int(weights[0].shape[0]), int(weights[2].shape[0])
        hdr.extend(struct.pack("<HH", h1, h2))
        for t in weights:
            hdr.extend(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        return bytes(hdr)

    if kind == "raw_bf16":
        assert weights is not None
        hdr[5] = _KIND_RAW_BF16
        h1, h2 = int(weights[0].shape[0]), int(weights[2].shape[0])
        hdr.extend(struct.pack("<HH", h1, h2))
        for t in weights:
            u16 = t.detach().cpu().to(torch.bfloat16).view(torch.uint16).contiguous().numpy()
            hdr.extend(u16.tobytes())
        return bytes(hdr)

    if kind in ("canon_fp32", "canon_fp32_coset"):
        assert weights is not None
        res = canonicalize_tanh_mlp_hyperoctahedral(weights)
        h1, h2 = int(weights[0].shape[0]), int(weights[2].shape[0])
        hdr[5] = _KIND_CANON_FP32 if kind == "canon_fp32" else _KIND_CANON_FP32_COSET
        hdr.extend(struct.pack("<HH", h1, h2))
        if kind == "canon_fp32_coset":
            n_cb = max(1, (int(math.ceil(res.coset_bits_capacity)) + 7) // 8)
            coset_raw = int(res.coset_index).to_bytes(n_cb, "little")
            hdr.extend(struct.pack("<B", len(coset_raw)))
            hdr.extend(coset_raw)
        for t in res.canonical_weights:
            hdr.extend(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        return bytes(hdr)

    if kind in ("legendre_int16", "chebyshev_int16", "fourier_int16"):
        assert coeffs is not None
        c_f64 = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        deg = len(c_f64) - 1
        max_abs = float(np.max(np.abs(c_f64))) if len(c_f64) else 0.0
        scale = max(max_abs / 32767.0, 1e-12)
        q_i16 = np.clip(np.round(c_f64 / scale), -32767, 32767).astype("<i2")
        if kind == "legendre_int16":
            hdr[5] = _KIND_LEGENDRE_INT16
        elif kind == "chebyshev_int16":
            hdr[5] = _KIND_CHEBYSHEV_INT16
        else:
            hdr[5] = _KIND_FOURIER_INT16
        hdr.extend(struct.pack("<Hf", deg, float(scale)))
        hdr.extend(q_i16.tobytes())
        return bytes(hdr)

    if kind == "hermite_int16":
        assert coeffs is not None
        c_f64 = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        deg = len(c_f64) - 1
        max_abs = float(np.max(np.abs(c_f64))) if len(c_f64) else 0.0
        scale = max(max_abs / 32767.0, 1e-12)
        q_i16 = np.clip(np.round(c_f64 / scale), -32767, 32767).astype("<i2")
        hdr[5] = _KIND_HERMITE_INT16
        hdr.extend(struct.pack("<Hff", deg, float(hermite_alpha), float(scale)))
        hdr.extend(q_i16.tobytes())
        return bytes(hdr)

    if kind == "pwlinear_int16":
        assert knots_x is not None and knots_y is not None
        kx = np.asarray(knots_x, dtype=np.float64).reshape(-1)
        ky = np.asarray(knots_y, dtype=np.float64).reshape(-1)
        assert len(kx) == len(ky) and len(kx) >= 2
        hdr[5] = _KIND_PWLINEAR_INT16
        qx = np.clip(np.round((kx / domain_half_width) * 32767.0), -32767, 32767).astype("<i2")
        sy = max(float(np.max(np.abs(ky))) / 32767.0, 1e-12)
        qy = np.clip(np.round(ky / sy), -32767, 32767).astype("<i2")
        hdr.extend(struct.pack("<Hf", len(kx), float(sy)))
        hdr.extend(qx.tobytes())
        hdr.extend(qy.tobytes())
        return bytes(hdr)

    if kind == "cubic_hermite_int16":
        assert knots_x is not None and knots_y is not None and knots_dy is not None
        kx = np.asarray(knots_x, dtype=np.float64).reshape(-1)
        ky = np.asarray(knots_y, dtype=np.float64).reshape(-1)
        kdy = np.asarray(knots_dy, dtype=np.float64).reshape(-1)
        assert len(kx) == len(ky) == len(kdy) and len(kx) >= 2
        hdr[5] = _KIND_CUBIC_HERMITE_INT16
        qx = np.clip(np.round((kx / domain_half_width) * 32767.0), -32767, 32767).astype("<i2")
        sy = max(float(np.max(np.abs(ky))) / 32767.0, 1e-12)
        sdy = max(float(np.max(np.abs(kdy))) / 32767.0, 1e-12)
        qy = np.clip(np.round(ky / sy), -32767, 32767).astype("<i2")
        qdy = np.clip(np.round(kdy / sdy), -32767, 32767).astype("<i2")
        hdr.extend(struct.pack("<Hff", len(kx), float(sy), float(sdy)))
        hdr.extend(qx.tobytes())
        hdr.extend(qy.tobytes())
        hdr.extend(qdy.tobytes())
        return bytes(hdr)

    if kind in ("haar_wavelet_int16", "db4_wavelet_int16"):
        assert coeffs is not None
        c_f64 = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        assert len(c_f64) == wavelet_grid_n
        k_keep = min(int(wavelet_keep_k), len(c_f64))
        top_idx = np.argsort(-np.abs(c_f64))[:k_keep]
        top_idx = np.sort(top_idx).astype("<u2")
        top_vals = c_f64[top_idx]
        scale = max(float(np.max(np.abs(top_vals))) / 32767.0, 1e-12) if k_keep > 0 else 1e-12
        q_vals = np.clip(np.round(top_vals / scale), -32767, 32767).astype("<i2")
        hdr[5] = _KIND_WAVELET_HAAR_INT16 if kind == "haar_wavelet_int16" else _KIND_WAVELET_DB4_INT16
        hdr.extend(struct.pack("<HHf", int(wavelet_grid_n), int(k_keep), float(scale)))
        hdr.extend(top_idx.tobytes())
        hdr.extend(q_vals.tobytes())
        return bytes(hdr)

    if kind == "tanh1d_rat":
        assert tanh_net is not None
        hdr[5] = _KIND_TANH1D_RAT
        hdr.extend(struct.pack("<H", tanh_net.hidden_dim))
        for q in (tanh_net.b2,) + tanh_net.w1 + tanh_net.b1 + tanh_net.w2:
            hdr.extend(_pack_svarint(q.numerator))
            hdr.extend(_pack_svarint(q.denominator))
        return bytes(hdr)

    if kind == "tanh1d_fp16":
        assert tanh_net is not None
        hdr[5] = _KIND_TANH1D_FP16
        h = tanh_net.hidden_dim
        arr = np.array(
            [float(tanh_net.b2)]
            + [float(v) for v in tanh_net.w1]
            + [float(v) for v in tanh_net.b1]
            + [float(v) for v in tanh_net.w2],
            dtype="<f2",
        )
        hdr.extend(struct.pack("<H", h))
        hdr.extend(arr.tobytes())
        return bytes(hdr)

    if kind == "sym_utf8":
        assert sym_expr is not None
        hdr[5] = _KIND_SYM_UTF8
        raw_s = sym_expr.encode("utf-8")
        hdr.extend(struct.pack("<I", len(raw_s)))
        hdr.extend(raw_s)
        return bytes(hdr)

    if kind == "math_ir_dag":
        assert math_ir_prog is not None
        hdr[5] = _KIND_MATH_IR_DAG
        pyir_b = math_ir_prog.serialize_bytecode()
        hdr.extend(struct.pack("<I", len(pyir_b)))
        hdr.extend(pyir_b)
        return bytes(hdr)

    raise ValueError(f"Unknown representation kind: {kind!r}")


def decode_self_contained_repr(blob: bytes):
    """Standalone decoder reconstructing callable `g_R(x)` (plus exact tensors if reversible)
    solely from `blob` bytes with zero external side-channel metadata!
    """
    if len(blob) < 10 or blob[:4] != _WCRD_MAGIC:
        raise ValueError("Invalid WCRD container magic")
    _, ver, kind_id, half_w = struct.unpack("<4sBBf", blob[:10])
    if ver != 1:
        raise ValueError(f"Unsupported WCRD version {ver}")
    pos = 10

    def _eval_mlp(ws: list[torch.Tensor], x_np: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_np, dtype=torch.float64)[:, None]
        w64 = [t.double() for t in ws]
        h1 = torch.tanh(xt @ w64[0].T + w64[1])
        h2 = torch.tanh(h1 @ w64[2].T + w64[3])
        y = (h2 @ w64[4].T + w64[5])[:, 0]
        return y.numpy()

    if kind_id in (_KIND_RAW_FP32, _KIND_RAW_BF16, _KIND_CANON_FP32, _KIND_CANON_FP32_COSET):
        h1, h2 = struct.unpack("<HH", blob[pos : pos + 4])
        pos += 4
        coset_b = None
        if kind_id == _KIND_CANON_FP32_COSET:
            clen = blob[pos]
            pos += 1
            coset_b = blob[pos : pos + clen]
            pos += clen
        shapes = [(h1, 1), (h1,), (h2, h1), (h2,), (1, h2), (1,)]
        ws: list[torch.Tensor] = []
        for sh in shapes:
            nel = 1
            for d in sh:
                nel *= d
            if kind_id == _KIND_RAW_BF16:
                arr = np.frombuffer(blob, dtype="<u2", count=nel, offset=pos).copy()
                pos += 2 * nel
                t = torch.from_numpy(arr).view(torch.bfloat16).to(torch.float32).reshape(sh)
            else:
                arr = np.frombuffer(blob, dtype="<f4", count=nel, offset=pos).copy()
                pos += 4 * nel
                t = torch.from_numpy(arr).reshape(sh)
            ws.append(t)
        assert pos == len(blob), "Unconsumed trailing bytes in WCRD weight container"
        if kind_id == _KIND_CANON_FP32_COSET and coset_b is not None:
            ws = invert_hyperoctahedral_coset(ws, int.from_bytes(coset_b, "little"))
        return {
            "domain_half_width": half_w,
            "weights": ws,
            "eval": lambda x: _eval_mlp(ws, np.asarray(x, dtype=np.float64)),
        }

    if kind_id in (_KIND_LEGENDRE_INT16, _KIND_CHEBYSHEV_INT16, _KIND_FOURIER_INT16):
        deg, scale = struct.unpack("<Hf", blob[pos : pos + 6])
        pos += 6
        q_i16 = np.frombuffer(blob, dtype="<i2", count=deg + 1, offset=pos).astype(np.float64)
        pos += 2 * (deg + 1)
        assert pos == len(blob), "Unconsumed trailing bytes in WCRD spectral container"
        c_hat = q_i16 * float(scale)

        def _eval_spec(x_in):
            x_arr = np.asarray(x_in, dtype=np.float64)
            u = np.clip(x_arr / half_w, -1.0, 1.0)
            if kind_id == _KIND_LEGENDRE_INT16:
                scaled_c = np.array([c_hat[m] * math.sqrt(2 * m + 1) for m in range(deg + 1)])
                return np.polynomial.legendre.legval(u, scaled_c)
            if kind_id == _KIND_CHEBYSHEV_INT16:
                return np.polynomial.chebyshev.chebval(u, c_hat)
            # Fourier on [-L, L]: c_hat = [a_0, a_1, b_1, ..., a_M, b_M]
            out = np.full_like(x_arr, c_hat[0], dtype=np.float64)
            n_harm = len(c_hat) // 2
            for m in range(1, n_harm + 1):
                ang = (m * math.pi / half_w) * x_arr
                out = out + c_hat[2 * m - 1] * np.cos(ang) + c_hat[2 * m] * np.sin(ang)
            return out

        return {"domain_half_width": half_w, "coeffs": c_hat, "eval": _eval_spec}

    if kind_id == _KIND_HERMITE_INT16:
        deg, alpha, scale = struct.unpack("<Hff", blob[pos : pos + 10])
        pos += 10
        q_i16 = np.frombuffer(blob, dtype="<i2", count=deg + 1, offset=pos).astype(np.float64)
        pos += 2 * (deg + 1)
        assert pos == len(blob)
        c_hat = q_i16 * float(scale)

        def _eval_herm(x_in):
            x_arr = np.asarray(x_in, dtype=np.float64)
            psi = eval_hermite_functions_1d(x_arr, deg, alpha=float(alpha))
            return np.tensordot(c_hat, psi, axes=([0], [0]))

        return {"domain_half_width": half_w, "coeffs": c_hat, "alpha": alpha, "eval": _eval_herm}

    if kind_id == _KIND_PWLINEAR_INT16:
        nk, sy = struct.unpack("<Hf", blob[pos : pos + 6])
        pos += 6
        qx = np.frombuffer(blob, dtype="<i2", count=nk, offset=pos).astype(np.float64)
        pos += 2 * nk
        qy = np.frombuffer(blob, dtype="<i2", count=nk, offset=pos).astype(np.float64)
        pos += 2 * nk
        assert pos == len(blob)
        kx = (qx / 32767.0) * half_w
        ky = qy * float(sy)
        # Ensure non-decreasing knots for np.interp
        ord_k = np.argsort(kx)
        kx, ky = kx[ord_k], ky[ord_k]
        return {
            "domain_half_width": half_w,
            "knots_x": kx,
            "knots_y": ky,
            "eval": lambda x_in: np.interp(np.asarray(x_in, dtype=np.float64), kx, ky),
        }

    if kind_id == _KIND_CUBIC_HERMITE_INT16:
        nk, sy, sdy = struct.unpack("<Hff", blob[pos : pos + 10])
        pos += 10
        qx = np.frombuffer(blob, dtype="<i2", count=nk, offset=pos).astype(np.float64)
        pos += 2 * nk
        qy = np.frombuffer(blob, dtype="<i2", count=nk, offset=pos).astype(np.float64)
        pos += 2 * nk
        qdy = np.frombuffer(blob, dtype="<i2", count=nk, offset=pos).astype(np.float64)
        pos += 2 * nk
        assert pos == len(blob)
        kx = (qx / 32767.0) * half_w
        ky = qy * float(sy)
        kdy = qdy * float(sdy)

        def _eval_ch(x_in):
            xa = np.asarray(x_in, dtype=np.float64)
            flat = xa.reshape(-1)
            idx = np.clip(np.searchsorted(kx, flat, side="right") - 1, 0, nk - 2)
            x0, x1 = kx[idx], kx[idx + 1]
            h = np.maximum(x1 - x0, 1e-12)
            t = np.clip((flat - x0) / h, 0.0, 1.0)
            t2, t3 = t * t, t * t * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            out = h00 * ky[idx] + h10 * h * kdy[idx] + h01 * ky[idx + 1] + h11 * h * kdy[idx + 1]
            return out.reshape(xa.shape)

        return {"domain_half_width": half_w, "knots_x": kx, "knots_y": ky, "knots_dy": kdy, "eval": _eval_ch}

    if kind_id in (_KIND_WAVELET_HAAR_INT16, _KIND_WAVELET_DB4_INT16):
        grid_n, k_keep, scale = struct.unpack("<HHf", blob[pos : pos + 8])
        pos += 8
        idx_u16 = np.frombuffer(blob, dtype="<u2", count=k_keep, offset=pos)
        pos += 2 * k_keep
        q_vals = np.frombuffer(blob, dtype="<i2", count=k_keep, offset=pos).astype(np.float64)
        pos += 2 * k_keep
        assert pos == len(blob)
        c_full = np.zeros(grid_n, dtype=np.float64)
        c_full[idx_u16] = q_vals * float(scale)
        wname = "haar" if kind_id == _KIND_WAVELET_HAAR_INT16 else "db4"
        y_grid = idwt1d_orthogonal(c_full, wavelet=wname)
        x_grid = np.linspace(-half_w, half_w, grid_n, dtype=np.float64)
        return {
            "domain_half_width": half_w,
            "coeffs": c_full,
            "eval": lambda x_in: np.interp(np.asarray(x_in, dtype=np.float64), x_grid, y_grid),
        }

    if kind_id == _KIND_TANH1D_RAT:
        (h,) = struct.unpack("<H", blob[pos : pos + 2])
        pos += 2
        qs: list[Fraction] = []
        for _ in range(3 * h + 1):
            num, pos = _unpack_svarint(blob, pos)
            den, pos = _unpack_svarint(blob, pos)
            qs.append(Fraction(num, den))
        assert pos == len(blob)
        net = TanhMLP1D(
            w1=tuple(qs[1 : 1 + h]),
            b1=tuple(qs[1 + h : 1 + 2 * h]),
            w2=tuple(qs[1 + 2 * h : 1 + 3 * h]),
            b2=qs[0],
        )
        return {"domain_half_width": half_w, "tanh_net": net, "eval": net.eval_f64}

    if kind_id == _KIND_TANH1D_FP16:
        (h,) = struct.unpack("<H", blob[pos : pos + 2])
        pos += 2
        arr = np.frombuffer(blob, dtype="<f2", count=3 * h + 1, offset=pos).astype(np.float64)
        pos += 2 * (3 * h + 1)
        assert pos == len(blob)
        net = TanhMLP1D.from_numbers(
            w1=arr[1 : 1 + h].tolist(),
            b1=arr[1 + h : 1 + 2 * h].tolist(),
            w2=arr[1 + 2 * h : 1 + 3 * h].tolist(),
            b2=float(arr[0]),
        )
        return {"domain_half_width": half_w, "tanh_net": net, "eval": net.eval_f64}

    if kind_id == _KIND_SYM_UTF8:
        slen = struct.unpack("<I", blob[pos : pos + 4])[0]
        pos += 4
        s_txt = blob[pos : pos + slen].decode("utf-8")
        pos += slen
        assert pos == len(blob)

        def _eval_sym(x_in):
            u = np.asarray(x_in, dtype=np.float64)
            ns = {"x": u, "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "exp": np.exp, "abs": np.abs}
            return np.broadcast_to(eval(s_txt, {"__builtins__": {}}, ns), u.shape).astype(np.float64)

        return {"domain_half_width": half_w, "sym_expr": s_txt, "eval": _eval_sym}

    if kind_id == _KIND_SPECTRAL_MULTIBAND:
        basis_subkind, n_bands = struct.unpack("<BB", blob[pos : pos + 2])
        pos += 2
        band_specs: list[tuple[int, int, float]] = []
        total_bits = 0
        for _ in range(n_bands):
            cnt, bits = struct.unpack("<BB", blob[pos : pos + 2])
            pos += 2
            if bits > 0:
                (scale_f32,) = struct.unpack("<f", blob[pos : pos + 4])
                pos += 4
            else:
                scale_f32 = 0.0
            band_specs.append((int(cnt), int(bits), float(scale_f32)))
            total_bits += int(cnt) * int(bits)

        packed_bytes_len = (total_bits + 7) // 8
        payload = blob[pos : pos + packed_bytes_len]
        pos += packed_bytes_len
        assert pos == len(blob), "Unconsumed trailing bytes in WCRD multiband container"

        # Unpack LSB-first bit stream across active bands:
        bit_acc = int.from_bytes(payload, "little") if packed_bytes_len > 0 else 0
        bit_cursor = 0
        c_list: list[float] = []
        for cnt, bits, scale_f32 in band_specs:
            if bits == 0:
                c_list.extend([0.0] * cnt)
                continue
            qmax = (1 << (bits - 1)) - 1
            mask = (1 << bits) - 1
            for _ in range(cnt):
                u_val = (bit_acc >> bit_cursor) & mask
                bit_cursor += bits
                q_signed = int(u_val) - qmax
                c_list.append(float(q_signed) * scale_f32)

        c_hat = np.asarray(c_list, dtype=np.float64)
        deg = max(0, len(c_hat) - 1)

        def _eval_mb_spec(x_in):
            x_arr = np.asarray(x_in, dtype=np.float64)
            u = np.clip(x_arr / half_w, -1.0, 1.0)
            if basis_subkind == 0:
                scaled_c = np.array([c_hat[m] * math.sqrt(2 * m + 1) for m in range(len(c_hat))])
                return np.polynomial.legendre.legval(u, scaled_c)
            if basis_subkind == 1:
                return np.polynomial.chebyshev.chebval(u, c_hat)
            out = np.full_like(x_arr, c_hat[0] if len(c_hat) else 0.0, dtype=np.float64)
            n_harm = (len(c_hat) - 1) // 2
            for m in range(1, n_harm + 1):
                ang = (m * math.pi / half_w) * x_arr
                out = out + c_hat[2 * m - 1] * np.cos(ang) + c_hat[2 * m] * np.sin(ang)
            return out

        return {
            "domain_half_width": half_w,
            "basis_subkind": basis_subkind,
            "bands": band_specs,
            "coeffs": c_hat,
            "degree": deg,
            "eval": _eval_mb_spec,
        }

    if kind_id == _KIND_MATH_IR_DAG:
        from llmopt.weightspace.math_ir import MathIRProgram, eval_contract_5_fixed_float

        (plen,) = struct.unpack("<I", blob[pos : pos + 4])
        pos += 4
        pyir_b = blob[pos : pos + plen]
        pos += plen
        assert pos == len(blob), "Unconsumed trailing bytes in WCRD math_ir_dag container"
        prog = MathIRProgram.deserialize_bytecode(pyir_b)

        def _eval_ir(x_in):
            res = eval_contract_5_fixed_float(prog, np.asarray(x_in, dtype=np.float64))
            if res["status"] != "OK" or res["values"] is None:
                raise ValueError(f"MathIR fixed-float evaluation failed: {res['status']}")
            return res["values"]

        return {
            "domain_half_width": half_w,
            "math_ir_prog": prog,
            "eval": _eval_ir,
        }

    raise ValueError(f"Unknown decoded WCRD kind_id {kind_id}")


def encode_multiband_spectral_container(
    coeffs: np.ndarray,
    bands: list[tuple[int, int]],
    *,
    domain_half_width: float = 2.0,
    basis: str = "legendre",
) -> tuple[bytes, dict[str, Any]]:
    """Pack a 1D spectral expansion into a byte-aligned, self-decoding `WCRD` container
    (`_KIND_SPECTRAL_MULTIBAND = 16`) with complete accounting of header, band descriptors,
    per-band `float32` scales, and byte-aligned bit-packed payload (`§2I`, `§8 DIMPREC-3`).

    Args:
      `coeffs`: 1D array of exact orthonormal basis coefficients `c_0, c_1, ...`.
      `bands`: list of `(count_b, bits_b)` pairs (`0 <= bits_b <= 16`). Modes beyond
               `sum(count_b)` are truncated; `bits_b == 0` encodes an explicit skipped
               zero-bit band (`2 B` descriptor, `0 B` scale, `0` payload bits).
      `basis`: `"legendre"` (orthonormal `sqrt(2m+1) P_m(u)`), `"chebyshev"`, or `"fourier"`.
    """
    basis_map = {"legendre": 0, "chebyshev": 1, "fourier": 2}
    if basis not in basis_map:
        raise ValueError(f"Unsupported multiband basis {basis!r}")
    c_f64 = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    assert 1 <= len(bands) <= 32

    hdr = bytearray(struct.pack("<4sBBfBB", _WCRD_MAGIC, 1, _KIND_SPECTRAL_MULTIBAND, float(domain_half_width), basis_map[basis], len(bands)))
    header_bytes = len(hdr)  # 12 B

    bit_acc = 0
    bit_cursor = 0
    mode_cursor = 0
    desc_bytes = 0
    active_modes = 0
    band_audit: list[dict[str, Any]] = []

    for cnt, bits in bands:
        cnt_i = int(cnt)
        bits_i = int(bits)
        assert 1 <= cnt_i <= 255 and 0 <= bits_i <= 16
        seg = np.zeros(cnt_i, dtype=np.float64)
        avail = max(0, min(cnt_i, len(c_f64) - mode_cursor))
        if avail > 0:
            seg[:avail] = c_f64[mode_cursor : mode_cursor + avail]
        mode_cursor += cnt_i

        if bits_i == 0:
            hdr.extend(struct.pack("<BB", cnt_i, 0))
            desc_bytes += 2
            band_audit.append({"count": cnt_i, "bits": 0, "scale_fp32": 0.0, "descriptor_bytes": 2, "payload_bits": 0})
            continue

        assert bits_i >= 2, "Signed symmetric integer band requires bits >= 2 (or 0 to skip)"
        qmax = (1 << (bits_i - 1)) - 1
        max_abs = float(np.max(np.abs(seg))) if cnt_i > 0 else 0.0
        raw_scale = max(max_abs / float(qmax), 1e-12)
        # Pin to exact stored IEEE float32 scale BEFORE quantizing so encoder & decoder agree bit-exactly:
        scale_bytes = struct.pack("<f", float(raw_scale))
        (scale_f32,) = struct.unpack("<f", scale_bytes)

        hdr.extend(struct.pack("<BB", cnt_i, bits_i))
        hdr.extend(scale_bytes)
        desc_bytes += 6
        active_modes += cnt_i

        q_signed = np.clip(np.round(seg / float(scale_f32)), -qmax, qmax).astype(np.int64)
        for qv in q_signed:
            u_val = int(qv) + qmax  # in `[0, 2*qmax] subset [0, 2^bits - 1]`
            bit_acc |= (u_val << bit_cursor)
            bit_cursor += bits_i

        band_audit.append(
            {
                "count": cnt_i,
                "bits": bits_i,
                "scale_fp32": float(scale_f32),
                "descriptor_bytes": 6,
                "payload_bits": cnt_i * bits_i,
            }
        )

    packed_payload_bytes = (bit_cursor + 7) // 8
    padding_bits = 8 * packed_payload_bytes - bit_cursor
    payload = bit_acc.to_bytes(packed_payload_bytes, "little") if packed_payload_bytes > 0 else b""
    blob = bytes(hdr) + payload
    accounting = {
        "header_bytes": header_bytes,
        "band_descriptor_bytes": desc_bytes,
        "total_metadata_bytes": header_bytes + desc_bytes,
        "nominal_payload_bits": bit_cursor,
        "byte_alignment_padding_bits": padding_bits,
        "packed_payload_bytes": packed_payload_bytes,
        "total_container_bytes": len(blob),
        "active_modes": active_modes,
        "total_covered_modes": mode_cursor,
        "bands": band_audit,
    }
    return blob, accounting


def encode_twopart_mdl_dataset_container(
    x_data: np.ndarray,
    y_data: np.ndarray,
    model_wcrd_blob: bytes,
    *,
    delta_y: float = 1e-3,
    cert_blob: bytes = b"",
) -> tuple[bytes, dict[str, Any]]:
    """Implement an actual executable, bit-exact two-part Minimum Description Length (MDL)
    container (`magic = b"WMDL"`, `§2A`, `§4 FUNCTIONAL-MDL-2`):
      1. Quantizes dataset targets `y_i` at explicit precision quantum `delta_y` (`float32`):
           `q_y[i] = round(y_i / delta_y_f32)`.
      2. Decodes `g_tilde = decode_self_contained_repr(model_wcrd_blob)["eval"]` (or zero
         predictor when `model_wcrd_blob == b""` for the null zero-model data-only code!)
         and computes discrete integer residuals RELATIVE TO THE DECODED MODEL:
           `r[i] = q_y[i] - round(g_tilde(x_i) / delta_y_f32)`.
      3. Encodes `r[0..N-1]` as zigzag-LEB128 signed varints and picks the shorter of raw
         varints (`codec_id = 0`) vs `zlib(level=9)` (`codec_id = 1`), recording `codec_id`
         in the 22-byte framing header (`"WMDL"` + `ver` + `codec_id` + `delta_y_f32` +
         `n_pts_u32` + `model_len_u32` + `cert_len_u32`).
    Decoding with `decode_twopart_mdl_dataset_container(container, x_data)` reconstructs
    `q_y * delta_y_f32` with ZERO integer discrepancy!
    """
    import zlib

    x_raw = np.asarray(x_data, dtype=np.float64)
    y_arr = np.asarray(y_data, dtype=np.float64).reshape(-1)
    n_pts = len(y_arr)
    if x_raw.ndim <= 1 or (x_raw.ndim == 2 and x_raw.shape[1] == 1):
        x_arr = x_raw.reshape(-1)
        assert len(x_arr) == n_pts
    else:
        assert x_raw.shape[0] == n_pts
        x_arr = x_raw

    dy_bytes = struct.pack("<f", float(delta_y))
    (dy_f32,) = struct.unpack("<f", dy_bytes)
    assert dy_f32 > 0.0

    q_y = np.round(y_arr / float(dy_f32)).astype(np.int64)
    if len(model_wcrd_blob) == 0:
        q_pred = np.zeros(n_pts, dtype=np.int64)
        y_pred = np.zeros(n_pts, dtype=np.float64)
    else:
        dec = decode_self_contained_repr(model_wcrd_blob)
        y_pred = np.asarray(dec["eval"](x_arr), dtype=np.float64).reshape(-1)
        q_pred = np.round(y_pred / float(dy_f32)).astype(np.int64)

    res_int = q_y - q_pred
    raw_varints = bytearray()
    for rv in res_int:
        raw_varints.extend(_pack_svarint(int(rv)))
    raw_b = bytes(raw_varints)
    z_b = zlib.compress(raw_b, level=9)
    if len(z_b) < len(raw_b):
        codec_id = 1
        res_payload = z_b
    else:
        codec_id = 0
        res_payload = raw_b

    framing = struct.pack(
        "<4sBBfIII",
        _WMDL_MAGIC,
        1,
        codec_id,
        float(dy_f32),
        n_pts,
        len(model_wcrd_blob),
        len(cert_blob),
    )
    full_blob = framing + model_wcrd_blob + cert_blob + res_payload
    recon_mse_vs_raw_y = float(np.mean((q_y.astype(np.float64) * float(dy_f32) - y_arr) ** 2))
    model_only_mse = float(np.mean((y_pred - y_arr) ** 2))
    stats = {
        "framing_metadata_bytes": len(framing),
        "model_wcrd_bytes": len(model_wcrd_blob),
        "certificate_bytes": len(cert_blob),
        "residual_bytes": len(res_payload),
        "raw_varint_residual_bytes": len(raw_b),
        "residual_codec": "zlib9_svarint" if codec_id == 1 else "raw_svarint",
        "total_twopart_bytes": len(full_blob),
        "total_twopart_bits": 8 * len(full_blob),
        "delta_y_fp32": float(dy_f32),
        "n_points": n_pts,
        "decoded_model_mse": model_only_mse,
        "twopart_reconstructed_mse": recon_mse_vs_raw_y,
        "max_abs_int_residual": int(np.max(np.abs(res_int))) if n_pts > 0 else 0,
        "zero_residual_fraction": float(np.mean(res_int == 0)) if n_pts > 0 else 1.0,
    }
    return full_blob, stats


def decode_twopart_mdl_dataset_container(blob: bytes, x_data: np.ndarray) -> dict[str, Any]:
    """Standalone decoder for `WMDL` two-part MDL containers; reconstructs the exact
    quantized targets `q_y` and `y_quant = q_y * delta_y_f32` from `blob` and `x_data`."""
    import zlib

    if len(blob) < 22 or blob[:4] != _WMDL_MAGIC:
        raise ValueError("Invalid WMDL container magic")
    _, ver, codec_id, dy_f32, n_pts, model_len, cert_len = struct.unpack("<4sBBfIII", blob[:22])
    if ver != 1:
        raise ValueError(f"Unsupported WMDL version {ver}")
    x_raw = np.asarray(x_data, dtype=np.float64)
    if x_raw.ndim <= 1 or (x_raw.ndim == 2 and x_raw.shape[1] == 1):
        x_arr = x_raw.reshape(-1)
        assert len(x_arr) == n_pts
    else:
        assert x_raw.shape[0] == n_pts
        x_arr = x_raw

    pos = 22
    model_blob = blob[pos : pos + model_len]
    pos += model_len
    cert_blob = blob[pos : pos + cert_len]
    pos += cert_len
    res_payload = blob[pos:]

    if model_len == 0:
        y_pred = np.zeros(n_pts, dtype=np.float64)
        q_pred = np.zeros(n_pts, dtype=np.int64)
    else:
        dec = decode_self_contained_repr(model_blob)
        y_pred = np.asarray(dec["eval"](x_arr), dtype=np.float64).reshape(-1)
        q_pred = np.round(y_pred / float(dy_f32)).astype(np.int64)

    raw_b = zlib.decompress(res_payload) if codec_id == 1 else res_payload
    r_pos = 0
    res_int = np.zeros(n_pts, dtype=np.int64)
    for i in range(n_pts):
        val, r_pos = _unpack_svarint(raw_b, r_pos)
        res_int[i] = val
    assert r_pos == len(raw_b), "Unconsumed residual bytes in WMDL container"

    q_y = q_pred + res_int
    y_quant = q_y.astype(np.float64) * float(dy_f32)
    return {
        "delta_y_fp32": float(dy_f32),
        "q_y": q_y,
        "y_quant": y_quant,
        "y_model_pred": y_pred,
        "residuals_int": res_int,
        "certificate_bytes": cert_blob,
    }


def encode_quantized_input_container(
    x_data: np.ndarray,
    *,
    delta_x: float = 1e-3,
) -> tuple[bytes, dict[str, Any]]:
    """Self-contained quantized input-grid container (`WXDT` v1) for explicit Joint MDL
    contract `L(X_delta, Y_delta) = L(X_delta) + L(Y_delta | X_delta)` (`§2G`, `§10`)."""
    import zlib

    x_raw = np.asarray(x_data, dtype=np.float64)
    if x_raw.ndim == 1:
        n_pts, d_in = len(x_raw), 1
        x_mat = x_raw[:, None]
    else:
        assert x_raw.ndim == 2
        n_pts, d_in = x_raw.shape
        x_mat = x_raw

    dx_bytes = struct.pack("<f", float(delta_x))
    (dx_f32,) = struct.unpack("<f", dx_bytes)
    assert dx_f32 > 0.0

    q_x = np.round(x_mat / float(dx_f32)).astype(np.int64)
    # First-order delta-code sorted 1D inputs or row-wise varints for general grids:
    raw_varints = bytearray()
    for val in q_x.reshape(-1):
        raw_varints.extend(_pack_svarint(int(val)))
    raw_b = bytes(raw_varints)
    z_b = zlib.compress(raw_b, level=9)
    if len(z_b) < len(raw_b):
        codec_id = 1
        payload = z_b
    else:
        codec_id = 0
        payload = raw_b

    hdr = struct.pack("<4sBBfIH", _WXDT_MAGIC, 1, codec_id, float(dx_f32), n_pts, d_in)
    blob = hdr + payload
    x_quant = q_x.astype(np.float64) * float(dx_f32)
    if x_raw.ndim == 1:
        x_quant = x_quant[:, 0]
    return blob, {
        "header_bytes": len(hdr),
        "payload_bytes": len(payload),
        "total_x_bytes": len(blob),
        "delta_x_fp32": float(dx_f32),
        "n_points": n_pts,
        "d_in": d_in,
        "x_quant": x_quant,
    }


def decode_quantized_input_container(blob: bytes) -> dict[str, Any]:
    """Standalone decoder for `WXDT` quantized input containers."""
    import zlib

    if len(blob) < 16 or blob[:4] != _WXDT_MAGIC:
        raise ValueError("Invalid WXDT container magic")
    _, ver, codec_id, dx_f32, n_pts, d_in = struct.unpack("<4sBBfIH", blob[:16])
    if ver != 1:
        raise ValueError(f"Unsupported WXDT version {ver}")
    payload = blob[16:]
    raw_b = zlib.decompress(payload) if codec_id == 1 else payload
    pos = 0
    total_vals = n_pts * d_in
    q_flat = np.zeros(total_vals, dtype=np.int64)
    for i in range(total_vals):
        q_flat[i], pos = _unpack_svarint(raw_b, pos)
    assert pos == len(raw_b), "Unconsumed bytes in WXDT container"
    q_x = q_flat.reshape(n_pts, d_in)
    x_quant = q_x.astype(np.float64) * float(dx_f32)
    return {
        "delta_x_fp32": float(dx_f32),
        "n_points": n_pts,
        "d_in": d_in,
        "q_x": q_x,
        "x_quant": x_quant[:, 0] if d_in == 1 else x_quant,
    }


def compute_four_contract_mdl_accounting(
    x_data: np.ndarray,
    y_data: np.ndarray,
    model_wcrd_blob: bytes,
    *,
    orig_weights_wcrd_blob: bytes = b"",
    shared_primitives_bytes: int = 0,
    delta_x: float = 1e-3,
    delta_y: float = 1e-3,
    x_eval_dense: np.ndarray | None = None,
    y_eval_dense: np.ndarray | None = None,
) -> dict[str, Any]:
    """Explicit 4-contract description-length separation (`§2G`, `§10 FUNCTIONAL-MDL-3`):
      1. `contract_1_conditional_y_given_x_bytes`: `L(Y_delta | X) = L(f) + L(Y_delta | X, f)` (`WMDL`).
      2. `contract_2_joint_xy_bytes`: `L(X_delta, Y_delta) = L(X_delta) + L(Y_delta | X_delta)`
         (conditioning residuals strictly on the receiver-decoded `X_delta`, zero side-channel!).
      3. `contract_3_standalone_function_bytes`: `L(f)` (`WCRD` bytes alone, dataset discarded),
         plus `L(f) + L(shared_primitives)` unamortized!
      4. `contract_4_exact_parameter_recovery_bytes`: `L(theta_orig)` (raw `WCRD` `FP32` bytes and
         lossless `zlib9` bytes; `exact_param_recoverable` flag explicitly marks whether `model_wcrd_blob`
         itself recovers `theta_orig` bit-identically).
    """
    import zlib

    # Contract 1: Supervised conditional target description L(Y_delta | X)
    c1_blob, c1_stats = encode_twopart_mdl_dataset_container(
        x_data, y_data, model_wcrd_blob, delta_y=delta_y
    )

    # Contract 2: Joint input-output dataset description L(X_delta, Y_delta)
    wx_blob, wx_stats = encode_quantized_input_container(x_data, delta_x=delta_x)
    x_dec = decode_quantized_input_container(wx_blob)["x_quant"]
    c2_y_blob, c2_y_stats = encode_twopart_mdl_dataset_container(
        x_dec, y_data, model_wcrd_blob, delta_y=delta_y
    )
    # Receiver sanity check: decode Y_delta strictly from (c2_y_blob, x_dec)
    dec_y_check = decode_twopart_mdl_dataset_container(c2_y_blob, x_dec)
    dy_f32 = c2_y_stats["delta_y_fp32"]
    expected_qy = np.round(np.asarray(y_data, dtype=np.float64).reshape(-1) / dy_f32).astype(np.int64)
    assert np.array_equal(dec_y_check["q_y"], expected_qy), "Joint MDL round-trip mismatch"

    # Contract 3: Standalone function deployment L(f) + held-out accuracy
    standalone_bytes = len(model_wcrd_blob)
    dense_rmse = 0.0
    dense_sup = 0.0
    if x_eval_dense is not None and y_eval_dense is not None and standalone_bytes > 0:
        fn_eval = decode_self_contained_repr(model_wcrd_blob)["eval"]
        yp = np.asarray(fn_eval(x_eval_dense), dtype=np.float64).reshape(-1)
        yt = np.asarray(y_eval_dense, dtype=np.float64).reshape(-1)
        dense_rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        dense_sup = float(np.max(np.abs(yp - yt)))

    # Contract 4: Exact original parameter recovery L(theta_orig)
    orig_raw_b = len(orig_weights_wcrd_blob)
    orig_zlib_b = len(zlib.compress(orig_weights_wcrd_blob, level=9)) if orig_raw_b > 0 else 0
    exact_param_recoverable = False
    if orig_raw_b > 0 and standalone_bytes > 0:
        dec_orig = decode_self_contained_repr(orig_weights_wcrd_blob)
        dec_cur = decode_self_contained_repr(model_wcrd_blob)
        if "weights" in dec_orig and "weights" in dec_cur and len(dec_orig["weights"]) == len(dec_cur["weights"]):
            exact_param_recoverable = all(
                torch.equal(t1.to(torch.float32), t2.to(torch.float32))
                for t1, t2 in zip(dec_orig["weights"], dec_cur["weights"])
            )

    return {
        "contract_1_conditional_y_given_x_bytes": len(c1_blob),
        "contract_1_with_unamortized_primitives_bytes": len(c1_blob) + int(shared_primitives_bytes),
        "contract_1_residual_only_bytes": c1_stats["residual_bytes"],
        "contract_2_input_x_bytes": len(wx_blob),
        "contract_2_joint_xy_bytes": len(wx_blob) + len(c2_y_blob),
        "contract_2_with_unamortized_primitives_bytes": len(wx_blob) + len(c2_y_blob) + int(shared_primitives_bytes),
        "contract_3_standalone_function_bytes": standalone_bytes,
        "contract_3_with_unamortized_primitives_bytes": standalone_bytes + int(shared_primitives_bytes),
        "contract_3_shared_primitives_bytes": int(shared_primitives_bytes),
        "contract_3_dense_heldout_rmse": dense_rmse,
        "contract_3_dense_heldout_sup": dense_sup,
        "contract_4_orig_fp32_wcrd_bytes": orig_raw_b,
        "contract_4_orig_lossless_zlib9_bytes": orig_zlib_b,
        "contract_4_exact_param_recoverable_from_repr": exact_param_recoverable,
    }
