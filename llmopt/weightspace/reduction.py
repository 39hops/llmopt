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
    return reduced, {
        "exact_end_to_end_rank": r,
        "orig_layer_ranks": net.layer_ranks(),
        "orig_hidden_dims": (len(net.w1), len(net.w2)),
        "reduced_hidden_dims": (h_min, h_min),
        "orig_params": orig_params,
        "reduced_params": red_params,
        "equivalence_verdict": verdict.verdict.value,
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


def encode_self_contained_repr(
    kind: str,
    *,
    domain_half_width: float = 2.0,
    weights: list[torch.Tensor] | None = None,
    coeffs: np.ndarray | None = None,
    sym_expr: str | None = None,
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

    if kind in ("legendre_int16", "chebyshev_int16"):
        assert coeffs is not None
        c_f64 = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        deg = len(c_f64) - 1
        max_abs = float(np.max(np.abs(c_f64))) if len(c_f64) else 0.0
        scale = max(max_abs / 32767.0, 1e-12)
        q_i16 = np.clip(np.round(c_f64 / scale), -32767, 32767).astype("<i2")
        hdr[5] = _KIND_LEGENDRE_INT16 if kind == "legendre_int16" else _KIND_CHEBYSHEV_INT16
        hdr.extend(struct.pack("<Hf", deg, float(scale)))
        hdr.extend(q_i16.tobytes())
        return bytes(hdr)

    if kind == "sym_utf8":
        assert sym_expr is not None
        hdr[5] = _KIND_SYM_UTF8
        raw_s = sym_expr.encode("utf-8")
        hdr.extend(struct.pack("<I", len(raw_s)))
        hdr.extend(raw_s)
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

    if kind_id in (_KIND_LEGENDRE_INT16, _KIND_CHEBYSHEV_INT16):
        deg, scale = struct.unpack("<Hf", blob[pos : pos + 6])
        pos += 6
        q_i16 = np.frombuffer(blob, dtype="<i2", count=deg + 1, offset=pos).astype(np.float64)
        pos += 2 * (deg + 1)
        assert pos == len(blob), "Unconsumed trailing bytes in WCRD spectral container"
        c_hat = q_i16 * float(scale)

        def _eval_spec(x_in):
            u = np.clip(np.asarray(x_in, dtype=np.float64) / half_w, -1.0, 1.0)
            if kind_id == _KIND_LEGENDRE_INT16:
                # Orthonormal Legendre P_tilde_m(u) = sqrt(2m + 1) * P_m(u)
                scaled_c = np.array([c_hat[m] * math.sqrt(2 * m + 1) for m in range(deg + 1)])
                return np.polynomial.legendre.legval(u, scaled_c)
            return np.polynomial.chebyshev.chebval(u, c_hat)

        return {"domain_half_width": half_w, "coeffs": c_hat, "eval": _eval_spec}

    if kind_id == _KIND_SYM_UTF8:
        slen = struct.unpack("<I", blob[pos : pos + 4])[0]
        pos += 4
        s_txt = blob[pos : pos + slen].decode("utf-8")
        pos += slen
        assert pos == len(blob)

        def _eval_sym(x_in):
            u = np.asarray(x_in, dtype=np.float64)
            ns = {"x": u, "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "exp": np.exp}
            return np.broadcast_to(eval(s_txt, {"__builtins__": {}}, ns), u.shape).astype(np.float64)

        return {"domain_half_width": half_w, "sym_expr": s_txt, "eval": _eval_sym}

    raise ValueError(f"Unknown decoded WCRD kind_id {kind_id}")
