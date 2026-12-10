"""Phase H `§14 LEAN-DOUBLE-PENDULUM-COMPLEX-SYMMETRY-0`:
AST-driven and complex-extended Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`,
`#print axioms` audited) formal verification module for the planar double pendulum,
guarded `OP_DIV` quotient-rule Fréchet differentiation, zero-gravity angular-momentum
integrability, relative-coordinate energy reduction, separatrix vs stationary-arm ray
geometry, spatial parity vs time reversal, parity-split Koopman projectors, complex
mass-matrix singularity locus `Delta = k*pi +/- i*log(sqrt(2)+1)`, holomorphic Schwarz
conjugation equivariance, and cancellation-free third-order complex-step differentiation.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from llmopt.weightspace.math_ir import (
    OP_ADD,
    OP_CONST_F64,
    OP_CONST_RAT,
    OP_COS,
    OP_DIV,
    OP_EXP,
    OP_INPUT,
    OP_MUL,
    OP_NEG,
    OP_POW_INT,
    OP_SIN,
    OP_SUB,
    MathIRProgram,
    parse_raw_to_math_ir,
)


def _rat_to_lean(q: Fraction | int) -> str:
    f = Fraction(q)
    if f.denominator == 1:
        return f"({f.numerator} : ℝ)"
    return f"(({f.numerator} : ℝ) / ({f.denominator} : ℝ))"


def compile_guarded_transcendental_math_ir_with_grad_to_lean(
    prog: MathIRProgram,
    lean_vars: list[str],
    allow_variable_div: bool = True,
    max_den: int = 1024,
) -> tuple[str, list[str], list[str]]:
    """Deterministically compile a rational + transcendental (`sin`, `cos`, `exp`, guarded `OP_DIV`)
    `MathIRProgram` AST, its exact formal quotient-rule partial derivatives `∂H/∂z_j`, and
    the list of denominator expressions requiring non-vanishing proofs `denom != 0`."""
    d = prog.input_dim
    if len(lean_vars) != d:
        raise ValueError(f"Expected {d} Lean variables, got {len(lean_vars)}")
    val_regs: list[str] = [""] * len(prog.instrs)
    grad_regs: list[list[str]] = [["(0 : ℝ)"] * d for _ in range(len(prog.instrs))]
    denom_guards: list[str] = []

    def _is_zero(s: str) -> bool:
        return s == "(0 : ℝ)"

    def _add(a: str, b: str) -> str:
        if _is_zero(a):
            return b
        if _is_zero(b):
            return a
        return f"({a} + {b})"

    def _sub(a: str, b: str) -> str:
        if _is_zero(b):
            return a
        if _is_zero(a):
            return f"(-{b})"
        return f"({a} - {b})"

    def _mul(a: str, b: str) -> str:
        if _is_zero(a) or _is_zero(b):
            return "(0 : ℝ)"
        if a == "(1 : ℝ)":
            return b
        if b == "(1 : ℝ)":
            return a
        return f"({a} * {b})"

    for idx, ins in enumerate(prog.instrs):
        op = ins.op
        if op == OP_INPUT:
            val_regs[idx] = lean_vars[ins.a]
            grad_regs[idx][ins.a] = "(1 : ℝ)"
        elif op == OP_CONST_RAT:
            val_regs[idx] = _rat_to_lean(ins.rat_val)
        elif op == OP_CONST_F64:
            val_regs[idx] = _rat_to_lean(Fraction(float(ins.f64_val)).limit_denominator(max_den))
        elif op == OP_ADD:
            val_regs[idx] = f"({val_regs[ins.a]} + {val_regs[ins.b]})"
            for j in range(d):
                grad_regs[idx][j] = _add(grad_regs[ins.a][j], grad_regs[ins.b][j])
        elif op == OP_SUB:
            val_regs[idx] = f"({val_regs[ins.a]} - {val_regs[ins.b]})"
            for j in range(d):
                grad_regs[idx][j] = _sub(grad_regs[ins.a][j], grad_regs[ins.b][j])
        elif op == OP_MUL:
            ua, ub = val_regs[ins.a], val_regs[ins.b]
            val_regs[idx] = f"({ua} * {ub})"
            for j in range(d):
                da, db = grad_regs[ins.a][j], grad_regs[ins.b][j]
                grad_regs[idx][j] = _add(_mul(da, ub), _mul(ua, db))
        elif op == OP_DIV:
            ua, ub = val_regs[ins.a], val_regs[ins.b]
            var_den = any(not _is_zero(grad_regs[ins.b][j]) for j in range(d))
            if var_den and not allow_variable_div:
                raise ValueError("Variable divisor requires explicit domain-nonvanishing guard")
            if var_den:
                denom_guards.append(ub)
            val_regs[idx] = f"({ua} / {ub})"
            for j in range(d):
                da, db = grad_regs[ins.a][j], grad_regs[ins.b][j]
                if not var_den:
                    grad_regs[idx][j] = "(0 : ℝ)" if _is_zero(da) else f"({da} / {ub})"
                else:
                    num_j = _sub(_mul(da, ub), _mul(ua, db))
                    grad_regs[idx][j] = "(0 : ℝ)" if _is_zero(num_j) else f"({num_j} / ({ub} ^ 2))"
        elif op == OP_NEG:
            val_regs[idx] = f"(-{val_regs[ins.a]})"
            for j in range(d):
                da = grad_regs[ins.a][j]
                grad_regs[idx][j] = "(0 : ℝ)" if _is_zero(da) else f"(-{da})"
        elif op == OP_POW_INT:
            p = int(ins.param)
            if p < 0:
                raise ValueError("Negative exponent requires guarded rational compiler")
            ua = val_regs[ins.a]
            val_regs[idx] = "(1 : ℝ)" if p == 0 else f"({ua} ^ {p})"
            if p >= 1:
                coeff = _rat_to_lean(p)
                pow_m1 = "(1 : ℝ)" if p == 1 else (ua if p == 2 else f"({ua} ^ {p - 1})")
                factor = _mul(coeff, pow_m1)
                for j in range(d):
                    grad_regs[idx][j] = _mul(factor, grad_regs[ins.a][j])
        elif op == OP_SIN:
            ua = val_regs[ins.a]
            val_regs[idx] = f"(Real.sin {ua})"
            c_ua = f"(Real.cos {ua})"
            for j in range(d):
                grad_regs[idx][j] = _mul(c_ua, grad_regs[ins.a][j])
        elif op == OP_COS:
            ua = val_regs[ins.a]
            val_regs[idx] = f"(Real.cos {ua})"
            neg_s_ua = f"(-(Real.sin {ua}))"
            for j in range(d):
                grad_regs[idx][j] = _mul(neg_s_ua, grad_regs[ins.a][j])
        elif op == OP_EXP:
            ua = val_regs[ins.a]
            val_regs[idx] = f"(Real.exp {ua})"
            e_ua = f"(Real.exp {ua})"
            for j in range(d):
                grad_regs[idx][j] = _mul(e_ua, grad_regs[ins.a][j])
        else:
            raise ValueError(f"Unsupported opcode {op} in guarded transcendental Lean AST compiler")
    out_r = prog.output_regs[0]
    return val_regs[out_r], grad_regs[out_r], denom_guards


@dataclass(frozen=True)
class LeanDoublePendulumCertSpec:
    cert_id: str
    category: str
    theorem_name: str
    source_expression: str
    claim_summary: str
    expected_status: str
    lean_block: str


def emit_lean_double_pendulum_symmetry_suite(
    prog_h0: MathIRProgram | None = None,
) -> tuple[str, list[LeanDoublePendulumCertSpec]]:
    """Emit 10 machine-checked Lean 4 theorems for the planar double pendulum,
    guarded quotient-rule AST Fréchet derivatives, zero-gravity angular-momentum
    conservation, relative-coordinate energy reduction, separatrix vs stationary-arm
    rays, parity vs time-reversal, parity Koopman sectors, complex poles, Schwarz
    conjugation equivariance, and third-order complex-step differentiation."""
    if prog_h0 is None:
        prog_h0 = parse_raw_to_math_ir(
            ["(p1^2 - 2*cos(q1 - q2)*p1*p2 + 2*p2^2) / (2*(2 - cos(q1 - q2)^2))"],
            ["q1", "q2", "p1", "p2"],
        )

    h0_expr, h0_grad, h0_denoms = compile_guarded_transcendental_math_ir_with_grad_to_lean(
        prog_h0,
        ["q1", "q2", "p1", "p2"],
        allow_variable_div=True,
    )
    assert len(h0_denoms) == 1

    prelude = "\n".join(
        [
            "import Mathlib.Tactic.Ring",
            "import Mathlib.Tactic.Linarith",
            "import Mathlib.Tactic.FieldSimp",
            "import Mathlib.Tactic.NormNum",
            "import Mathlib.Tactic.Positivity.Basic",
            "import Mathlib.Data.Real.Basic",
            "import Mathlib.Analysis.Real.Sqrt",
            "import Mathlib.Analysis.Complex.Exponential",
            "import Mathlib.Analysis.Complex.Trigonometric",
            "",
            "set_option linter.unusedVariables false",
            "",
            "noncomputable section",
            "",
            "-- Exact first-principles ε-δ Fréchet derivative on ℝ:",
            "def HasRealDerivAt (f : ℝ → ℝ) (f' x : ℝ) : Prop :=",
            "  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ h : ℝ, |h| < δ → |f (x + h) - f x - f' * h| ≤ ε * |h|",
            "",
            f"def dp_h0_ast (q1 q2 p1 p2 : ℝ) : ℝ := {h0_expr}",
            f"def dp_h0_dq1_ast (q1 q2 p1 p2 : ℝ) : ℝ := {h0_grad[0]}",
            f"def dp_h0_dq2_ast (q1 q2 p1 p2 : ℝ) : ℝ := {h0_grad[1]}",
            f"def dp_h0_dp1_ast (q1 q2 p1 p2 : ℝ) : ℝ := {h0_grad[2]}",
            f"def dp_h0_dp2_ast (q1 q2 p1 p2 : ℝ) : ℝ := {h0_grad[3]}",
            f"def dp_denom_ast (q1 q2 : ℝ) : ℝ := {h0_denoms[0]}",
            "def dp_V (g q1 q2 : ℝ) : ℝ := -(g * (2 * Real.cos q1 + Real.cos q2))",
            "def dp_H (g q1 q2 p1 p2 : ℝ) : ℝ := dp_h0_ast q1 q2 p1 p2 + dp_V g q1 q2",
            "",
            "-- Compositional HasRealDerivAt lemmas including guarded quotient rule:",
            "lemma hasRealDerivAt_const (c x : ℝ) : HasRealDerivAt (fun _ => c) 0 x := by",
            "  intro ε hε",
            "  refine ⟨1, by norm_num, ?_⟩",
            "  intro h _",
            "  have h0 : |(c - c - 0 * h)| = 0 := by norm_num",
            "  rw [h0]",
            "  exact mul_nonneg (le_of_lt hε) (abs_nonneg h)",
            "",
            "lemma hasRealDerivAt_id (x : ℝ) : HasRealDerivAt (fun t => t) 1 x := by",
            "  intro ε hε",
            "  refine ⟨1, by norm_num, ?_⟩",
            "  intro h _",
            "  have h0 : x + h - x - 1 * h = 0 := by ring",
            "  rw [h0, abs_zero]",
            "  exact mul_nonneg (le_of_lt hε) (abs_nonneg h)",
            "",
            "lemma hasRealDerivAt_add {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hg : HasRealDerivAt g g' x) :",
            "    HasRealDerivAt (fun t => f t + g t) (f' + g') x := by",
            "  intro ε hε",
            "  rcases hf (ε / 2) (by linarith) with ⟨δ1, hδ1, hb1⟩",
            "  rcases hg (ε / 2) (by linarith) with ⟨δ2, hδ2, hb2⟩",
            "  refine ⟨min δ1 δ2, lt_min hδ1 hδ2, ?_⟩",
            "  intro h hh",
            "  have h1 := hb1 h (lt_of_lt_of_le hh (min_le_left _ _))",
            "  have h2 := hb2 h (lt_of_lt_of_le hh (min_le_right _ _))",
            "  have heq : (f (x + h) + g (x + h)) - (f x + g x) - (f' + g') * h =",
            "      (f (x + h) - f x - f' * h) + (g (x + h) - g x - g' * h) := by ring",
            "  rw [heq]",
            "  have htri := abs_add_le (f (x + h) - f x - f' * h) (g (x + h) - g x - g' * h)",
            "  linarith",
            "",
            "lemma hasRealDerivAt_sub {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hg : HasRealDerivAt g g' x) :",
            "    HasRealDerivAt (fun t => f t - g t) (f' - g') x := by",
            "  intro ε hε",
            "  rcases hf (ε / 2) (by linarith) with ⟨δ1, hδ1, hb1⟩",
            "  rcases hg (ε / 2) (by linarith) with ⟨δ2, hδ2, hb2⟩",
            "  refine ⟨min δ1 δ2, lt_min hδ1 hδ2, ?_⟩",
            "  intro h hh",
            "  have h1 := hb1 h (lt_of_lt_of_le hh (min_le_left _ _))",
            "  have h2 := hb2 h (lt_of_lt_of_le hh (min_le_right _ _))",
            "  have heq : (f (x + h) - g (x + h)) - (f x - g x) - (f' - g') * h =",
            "      (f (x + h) - f x - f' * h) + (-(g (x + h) - g x - g' * h)) := by ring",
            "  rw [heq]",
            "  have htri := abs_add_le (f (x + h) - f x - f' * h) (-(g (x + h) - g x - g' * h))",
            "  rw [abs_neg] at htri",
            "  linarith",
            "",
            "lemma hasRealDerivAt_mul {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hg : HasRealDerivAt g g' x) :",
            "    HasRealDerivAt (fun t => f t * g t) (f' * g x + f x * g') x := by",
            "  intro ε hε",
            "  let Mf : ℝ := |f x| + 1",
            "  let Mg : ℝ := |g x| + 1",
            "  let Kf : ℝ := |f'| + 1",
            "  let Kg : ℝ := |g'| + 1",
            "  have hMf : 0 < Mf := by dsimp [Mf]; linarith [abs_nonneg (f x)]",
            "  have hMg : 0 < Mg := by dsimp [Mg]; linarith [abs_nonneg (g x)]",
            "  have hKf : 0 < Kf := by dsimp [Kf]; linarith [abs_nonneg f']",
            "  have hKg : 0 < Kg := by dsimp [Kg]; linarith [abs_nonneg g']",
            "  let ε1 : ℝ := min 1 (ε / (3 * Mg))",
            "  let ε2 : ℝ := min 1 (ε / (3 * Mf))",
            "  have hε1 : 0 < ε1 := lt_min (by norm_num) (div_pos hε (by positivity))",
            "  have hε2 : 0 < ε2 := lt_min (by norm_num) (div_pos hε (by positivity))",
            "  rcases hf ε1 hε1 with ⟨δ1, hδ1, hb1⟩",
            "  rcases hg ε2 hε2 with ⟨δ2, hδ2, hb2⟩",
            "  let δ3 : ℝ := ε / (3 * (Kf * Kg))",
            "  have hδ3 : 0 < δ3 := div_pos hε (by positivity)",
            "  refine ⟨min (min δ1 δ2) δ3, lt_min (lt_min hδ1 hδ2) hδ3, ?_⟩",
            "  intro h hh",
            "  have hh1 : |h| < δ1 := lt_of_lt_of_le hh (le_trans (min_le_left _ _) (min_le_left _ _))",
            "  have hh2 : |h| < δ2 := lt_of_lt_of_le hh (le_trans (min_le_left _ _) (min_le_right _ _))",
            "  have hh3 : |h| < δ3 := lt_of_lt_of_le hh (min_le_right _ _)",
            "  have hr1 := hb1 h hh1",
            "  have hr2 := hb2 h hh2",
            "  have hε1_one : ε1 ≤ 1 := min_le_left _ _",
            "  have hε2_one : ε2 ≤ 1 := min_le_left _ _",
            "  have hε1_b : ε1 ≤ ε / (3 * Mg) := min_le_right _ _",
            "  have hε2_b : ε2 ≤ ε / (3 * Mf) := min_le_right _ _",
            "  have hdf : |f (x + h) - f x| ≤ Kf * |h| := by",
            "    have heq : f (x + h) - f x = (f (x + h) - f x - f' * h) + f' * h := by ring",
            "    rw [heq]",
            "    have ht := abs_add_le (f (x + h) - f x - f' * h) (f' * h)",
            "    rw [abs_mul] at ht",
            "    have hle : ε1 * |h| ≤ 1 * |h| := mul_le_mul_of_nonneg_right hε1_one (abs_nonneg h)",
            "    dsimp [Kf]; linarith",
            "  have hdg : |g (x + h) - g x| ≤ Kg * |h| := by",
            "    have heq : g (x + h) - g x = (g (x + h) - g x - g' * h) + g' * h := by ring",
            "    rw [heq]",
            "    have ht := abs_add_le (g (x + h) - g x - g' * h) (g' * h)",
            "    rw [abs_mul] at ht",
            "    have hle : ε2 * |h| ≤ 1 * |h| := mul_le_mul_of_nonneg_right hε2_one (abs_nonneg h)",
            "    dsimp [Kg]; linarith",
            "  have hmain : f (x + h) * g (x + h) - f x * g x - (f' * g x + f x * g') * h =",
            "      (f (x + h) - f x - f' * h) * g x + f x * (g (x + h) - g x - g' * h) +",
            "      (f (x + h) - f x) * (g (x + h) - g x) := by ring",
            "  rw [hmain]",
            "  have ht1 := abs_add_le ((f (x + h) - f x - f' * h) * g x + f x * (g (x + h) - g x - g' * h))",
            "      ((f (x + h) - f x) * (g (x + h) - g x))",
            "  have ht2 := abs_add_le ((f (x + h) - f x - f' * h) * g x) (f x * (g (x + h) - g x - g' * h))",
            "  rw [abs_mul] at ht1",
            "  rw [abs_mul, abs_mul] at ht2",
            "  have hb_t1 : |f (x + h) - f x - f' * h| * |g x| ≤ (ε / 3) * |h| := by",
            "    have hgx : |g x| ≤ Mg := by dsimp [Mg]; linarith",
            "    have hm1 : |f (x + h) - f x - f' * h| * |g x| ≤ (ε1 * |h|) * Mg := by",
            "      exact mul_le_mul hr1 hgx (abs_nonneg _) (mul_nonneg (le_of_lt hε1) (abs_nonneg h))",
            "    have hm2 : ε1 * Mg ≤ ε / 3 := by",
            "      have hmul := mul_le_mul_of_nonneg_right hε1_b (le_of_lt hMg)",
            "      have hcancel : (ε / (3 * Mg)) * Mg = ε / 3 := by field_simp [ne_of_gt hMg]",
            "      linarith",
            "    have hm3 : (ε1 * |h|) * Mg = (ε1 * Mg) * |h| := by ring",
            "    rw [hm3] at hm1",
            "    exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "  have hb_t2 : |f x| * |g (x + h) - g x - g' * h| ≤ (ε / 3) * |h| := by",
            "    have hfx : |f x| ≤ Mf := by dsimp [Mf]; linarith",
            "    have hm1 : |f x| * |g (x + h) - g x - g' * h| ≤ Mf * (ε2 * |h|) := by",
            "      exact mul_le_mul hfx hr2 (abs_nonneg _) (le_of_lt hMf)",
            "    have hm2 : Mf * ε2 ≤ ε / 3 := by",
            "      have hmul := mul_le_mul_of_nonneg_left hε2_b (le_of_lt hMf)",
            "      have hcancel : Mf * (ε / (3 * Mf)) = ε / 3 := by field_simp [ne_of_gt hMf]",
            "      linarith",
            "    have hm3 : Mf * (ε2 * |h|) = (Mf * ε2) * |h| := by ring",
            "    rw [hm3] at hm1",
            "    exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "  have hb_t3 : |f (x + h) - f x| * |g (x + h) - g x| ≤ (ε / 3) * |h| := by",
            "    have hm1 : |f (x + h) - f x| * |g (x + h) - g x| ≤ (Kf * |h|) * (Kg * |h|) := by",
            "      exact mul_le_mul hdf hdg (abs_nonneg _) (mul_nonneg (le_of_lt hKf) (abs_nonneg h))",
            "    have hm2 : (Kf * Kg) * |h| ≤ ε / 3 := by",
            "      have hle : |h| ≤ δ3 := le_of_lt hh3",
            "      have hmul := mul_le_mul_of_nonneg_left hle (le_of_lt (mul_pos hKf hKg))",
            "      have hcancel : (Kf * Kg) * δ3 = ε / 3 := by",
            "        dsimp [δ3]; field_simp [ne_of_gt hKf, ne_of_gt hKg]",
            "      linarith",
            "    have hm3 : (Kf * |h|) * (Kg * |h|) = ((Kf * Kg) * |h|) * |h| := by ring",
            "    rw [hm3] at hm1",
            "    exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "  linarith",
            "",
            "lemma hasRealDerivAt_div {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hg : HasRealDerivAt g g' x) (hg0 : g x ≠ 0) :",
            "    HasRealDerivAt (fun t => f t / g t) ((f' * g x - f x * g') / (g x ^ 2)) x := by",
            "  have hinv : HasRealDerivAt (fun t => 1 / g t) (-(g' / (g x ^ 2))) x := by",
            "    intro ε hε",
            "    have hgx_pos : 0 < |g x| := abs_pos.mpr hg0",
            "    have hgx3_pos : 0 < |g x| ^ 3 := pow_pos hgx_pos 3",
            "    let Kg : ℝ := |g'| + 1",
            "    have hKg : 0 < Kg := by dsimp [Kg]; linarith [abs_nonneg g']",
            "    let εg : ℝ := min 1 ((ε * (|g x| ^ 3)) / (4 * |g x|))",
            "    have hεg : 0 < εg := lt_min (by norm_num) (div_pos (mul_pos hε hgx3_pos) (by positivity))",
            "    rcases hg εg hεg with ⟨δ1, hδ1, hb1⟩",
            "    let δ2 : ℝ := |g x| / (2 * Kg)",
            "    have hδ2 : 0 < δ2 := div_pos hgx_pos (by positivity)",
            "    let δ3 : ℝ := (ε * (|g x| ^ 3)) / (4 * (Kg * Kg))",
            "    have hδ3 : 0 < δ3 := div_pos (mul_pos hε hgx3_pos) (by positivity)",
            "    refine ⟨min (min δ1 δ2) δ3, lt_min (lt_min hδ1 hδ2) hδ3, ?_⟩",
            "    intro h hh",
            "    have hh1 : |h| < δ1 := lt_of_lt_of_le hh (le_trans (min_le_left _ _) (min_le_left _ _))",
            "    have hh2 : |h| < δ2 := lt_of_lt_of_le hh (le_trans (min_le_left _ _) (min_le_right _ _))",
            "    have hh3 : |h| < δ3 := lt_of_lt_of_le hh (min_le_right _ _)",
            "    have hrg := hb1 h hh1",
            "    have hdg : |g (x + h) - g x| ≤ Kg * |h| := by",
            "      have heq : g (x + h) - g x = (g (x + h) - g x - g' * h) + g' * h := by ring",
            "      rw [heq]",
            "      have ht := abs_add_le (g (x + h) - g x - g' * h) (g' * h)",
            "      rw [abs_mul] at ht",
            "      have hle : εg * |h| ≤ 1 * |h| := mul_le_mul_of_nonneg_right (min_le_left _ _) (abs_nonneg h)",
            "      dsimp [Kg]; linarith",
            "    have hdg_half : |g (x + h) - g x| < |g x| / 2 := by",
            "      have hmul : Kg * |h| < Kg * δ2 := mul_lt_mul_of_pos_left hh2 hKg",
            "      have hc : Kg * δ2 = |g x| / 2 := by dsimp [δ2]; field_simp [ne_of_gt hKg]",
            "      linarith",
            "    have hgx_lb : |g x| / 2 < |g (x + h)| := by",
            "      have htri : |g x| ≤ |g (x + h)| + |g x - g (x + h)| := by",
            "        have heq : g x = g (x + h) + (g x - g (x + h)) := by ring",
            "        conv_lhs => rw [heq]",
            "        exact abs_add_le _ _",
            "      rw [abs_sub_comm] at htri",
            "      linarith",
            "    have hgxh_pos : 0 < |g (x + h)| := lt_trans (div_pos hgx_pos (by norm_num)) hgx_lb",
            "    have hgxh_ne : g (x + h) ≠ 0 := abs_pos.mp hgxh_pos",
            "    have halg : 1 / g (x + h) - 1 / g x - (-(g' / (g x ^ 2))) * h =",
            "        (-(g (x + h) - g x - g' * h) * g x + g' * h * (g (x + h) - g x)) / ((g x ^ 2) * g (x + h)) := by",
            "      field_simp [hg0, hgxh_ne]; ring",
            "    rw [halg, abs_div, abs_mul, abs_pow]",
            "    have hden_lb : (|g x| ^ 3) / 2 ≤ (|g x| ^ 2) * |g (x + h)| := by",
            "      have hsq_nn : 0 ≤ |g x| ^ 2 := sq_nonneg |g x|",
            "      have hm := mul_le_mul_of_nonneg_left (le_of_lt hgx_lb) hsq_nn",
            "      linarith [show (|g x| ^ 2) * (|g x| / 2) = (|g x| ^ 3) / 2 by ring]",
            "    have hnum_tri : |-(g (x + h) - g x - g' * h) * g x + g' * h * (g (x + h) - g x)| ≤",
            "        |g (x + h) - g x - g' * h| * |g x| + |g'| * |h| * |g (x + h) - g x| := by",
            "      have ht := abs_add_le (-(g (x + h) - g x - g' * h) * g x) (g' * h * (g (x + h) - g x))",
            "      rw [abs_mul, abs_neg, abs_mul, abs_mul] at ht",
            "      exact ht",
            "    have hpart1 : |g (x + h) - g x - g' * h| * |g x| ≤ (ε * (|g x| ^ 3) / 4) * |h| := by",
            "      have hm1 := mul_le_mul_of_nonneg_right hrg (le_of_lt hgx_pos)",
            "      have hm2 : εg * |g x| ≤ ε * (|g x| ^ 3) / 4 := by",
            "        have hb : εg ≤ (ε * (|g x| ^ 3)) / (4 * |g x|) := min_le_right _ _",
            "        have hm := mul_le_mul_of_nonneg_right hb (le_of_lt hgx_pos)",
            "        have hc : ((ε * (|g x| ^ 3)) / (4 * |g x|)) * |g x| = ε * (|g x| ^ 3) / 4 := by",
            "          field_simp [ne_of_gt hgx_pos]",
            "        linarith",
            "      have hrw : (εg * |h|) * |g x| = (εg * |g x|) * |h| := by ring",
            "      rw [hrw] at hm1",
            "      exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "    have hpart2 : |g'| * |h| * |g (x + h) - g x| ≤ (ε * (|g x| ^ 3) / 4) * |h| := by",
            "      have hg'_le : |g'| ≤ Kg := by dsimp [Kg]; linarith",
            "      have hm1 : |g'| * |h| * |g (x + h) - g x| ≤ Kg * |h| * (Kg * |h|) := by",
            "        have ha : |g'| * |h| ≤ Kg * |h| := mul_le_mul_of_nonneg_right hg'_le (abs_nonneg h)",
            "        exact mul_le_mul ha hdg (abs_nonneg _) (mul_nonneg (le_of_lt hKg) (abs_nonneg h))",
            "      have hm2 : (Kg * Kg) * |h| ≤ ε * (|g x| ^ 3) / 4 := by",
            "        have hm := mul_le_mul_of_nonneg_left (le_of_lt hh3) (le_of_lt (mul_pos hKg hKg))",
            "        have hc : (Kg * Kg) * δ3 = ε * (|g x| ^ 3) / 4 := by",
            "          dsimp [δ3]; field_simp [ne_of_gt hKg]",
            "        linarith",
            "      have hrw : Kg * |h| * (Kg * |h|) = ((Kg * Kg) * |h|) * |h| := by ring",
            "      rw [hrw] at hm1",
            "      exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "    have hnum_le : |-(g (x + h) - g x - g' * h) * g x + g' * h * (g (x + h) - g x)| ≤",
            "        (ε * |h|) * ((|g x| ^ 3) / 2) := by linarith",
            "    have hden_pos : 0 < (|g x| ^ 2) * |g (x + h)| := mul_pos (sq_pos_of_pos hgx_pos) hgxh_pos",
            "    rw [div_le_iff₀ hden_pos]",
            "    calc |-(g (x + h) - g x - g' * h) * g x + g' * h * (g (x + h) - g x)|",
            "        ≤ (ε * |h|) * ((|g x| ^ 3) / 2) := hnum_le",
            "      _ ≤ (ε * |h|) * ((|g x| ^ 2) * |g (x + h)|) :=",
            "          mul_le_mul_of_nonneg_left hden_lb (mul_nonneg (le_of_lt hε) (abs_nonneg h))",
            "  have hprod := hasRealDerivAt_mul hf hinv",
            "  have hfun : (fun t => f t / g t) = (fun t => f t * (1 / g t)) := by",
            "    funext t; ring",
            "  have hval : (f' * g x - f x * g') / (g x ^ 2) = f' * (1 / g x) + f x * (-(g' / (g x ^ 2))) := by",
            "    field_simp [hg0]; ring",
            "  rw [hfun, hval]",
            "  exact hprod",
            "",
            "-- Exact trig shift quadratic remainder for cos(q + d) (from Real.cos_bound & Real.sin_bound):",
            "lemma phase_h_cos_shift_quad_bound (q d : ℝ) (hd : |d| ≤ 1) :",
            "    |Real.cos (q + d) - Real.cos q + Real.sin q * d| ≤ 2 * (d ^ 2) := by",
            "  have hcos1 : |Real.cos d - 1| ≤ d ^ 2 := by",
            "    have hb := Real.cos_bound hd",
            "    have hsq : |d| ^ 2 = d ^ 2 := sq_abs d",
            "    have h4_eq : |d| ^ 4 = (d ^ 2) ^ 2 := by calc |d| ^ 4 = (|d| ^ 2) ^ 2 := by ring\n      _ = (d ^ 2) ^ 2 := by rw [hsq]",
            "    have h2_le : d ^ 2 ≤ 1 := by nlinarith [abs_nonneg d]",
            "    have h4_le : |d| ^ 4 ≤ d ^ 2 := by rw [h4_eq]; nlinarith [sq_nonneg d]",
            "    have hhalf : |-(d ^ 2 / 2)| = d ^ 2 / 2 := by",
            "      rw [abs_neg, abs_div, abs_of_nonneg (sq_nonneg d), abs_of_pos (by norm_num : (0 : ℝ) < 2)]",
            "    have htri : |Real.cos d - 1| ≤ |Real.cos d - (1 - d ^ 2 / 2)| + |-(d ^ 2 / 2)| := by",
            "      have heq : Real.cos d - 1 = (Real.cos d - (1 - d ^ 2 / 2)) + (-(d ^ 2 / 2)) := by ring",
            "      rw [heq]; exact abs_add_le _ _",
            "    rw [hhalf] at htri; linarith [sq_nonneg d]",
            "  have hsin1 : |Real.sin d - d| ≤ d ^ 2 := by",
            "    have hb := Real.sin_bound hd",
            "    have habs0 : 0 ≤ |d| := abs_nonneg d",
            "    have hsq : |d| ^ 2 = d ^ 2 := sq_abs d",
            "    have h3 : |d| ^ 3 ≤ |d| ^ 2 := by nlinarith",
            "    have h5 : |d| ^ 5 ≤ |d| ^ 2 := by",
            "      have h4 : |d| ^ 4 ≤ |d| ^ 2 := by nlinarith",
            "      nlinarith",
            "    have hcube : |-(d ^ 3 / 6)| = |d| ^ 3 / 6 := by",
            "      rw [abs_neg, abs_div, abs_pow, abs_of_pos (by norm_num : (0 : ℝ) < 6)]",
            "    have htri : |Real.sin d - d| ≤ |Real.sin d - (d - d ^ 3 / 6)| + |-(d ^ 3 / 6)| := by",
            "      have heq : Real.sin d - d = (Real.sin d - (d - d ^ 3 / 6)) + (-(d ^ 3 / 6)) := by ring",
            "      rw [heq]; exact abs_add_le _ _",
            "    rw [hcube] at htri; rw [hsq] at h3 h5; linarith [sq_nonneg d]",
            "  have hexp : Real.cos (q + d) - Real.cos q + Real.sin q * d =",
            "      Real.cos q * (Real.cos d - 1) - Real.sin q * (Real.sin d - d) := by",
            "    rw [Real.cos_add]; ring",
            "  rw [hexp]",
            "  have htri : |Real.cos q * (Real.cos d - 1) - Real.sin q * (Real.sin d - d)| ≤",
            "      |Real.cos q * (Real.cos d - 1)| + |-(Real.sin q * (Real.sin d - d))| := by",
            "    have heq : Real.cos q * (Real.cos d - 1) - Real.sin q * (Real.sin d - d) =",
            "        Real.cos q * (Real.cos d - 1) + (-(Real.sin q * (Real.sin d - d))) := by ring",
            "    rw [heq]; exact abs_add_le _ _",
            "  rw [abs_neg, abs_mul, abs_mul] at htri",
            "  have hc_le : |Real.cos q| ≤ 1 := Real.abs_cos_le_one q",
            "  have hs_le : |Real.sin q| ≤ 1 := Real.abs_sin_le_one q",
            "  have h1 : |Real.cos q| * |Real.cos d - 1| ≤ 1 * (d ^ 2) := by",
            "    nlinarith [abs_nonneg (Real.cos d - 1), abs_nonneg (Real.cos q)]",
            "  have h2 : |Real.sin q| * |Real.sin d - d| ≤ 1 * (d ^ 2) := by",
            "    nlinarith [abs_nonneg (Real.sin d - d), abs_nonneg (Real.sin q)]",
            "  linarith",
            "",
            "lemma hasRealDerivAt_cos_sub_left (q1 q2 : ℝ) :",
            "    HasRealDerivAt (fun x => Real.cos (x - q2)) (-(Real.sin (q1 - q2))) q1 := by",
            "  intro ε hε",
            "  refine ⟨min 1 (ε / 2), lt_min (by norm_num) (by linarith), ?_⟩",
            "  intro h hh",
            "  have hh1 : |h| ≤ 1 := le_of_lt (lt_of_lt_of_le hh (min_le_left _ _))",
            "  have hh2 : |h| ≤ ε / 2 := le_of_lt (lt_of_lt_of_le hh (min_le_right _ _))",
            "  have hb := phase_h_cos_shift_quad_bound (q1 - q2) h hh1",
            "  have hrw : (q1 + h) - q2 = (q1 - q2) + h := by ring",
            "  have heq : Real.cos ((q1 - q2) + h) - Real.cos (q1 - q2) - (-(Real.sin (q1 - q2))) * h =",
            "      Real.cos ((q1 - q2) + h) - Real.cos (q1 - q2) + Real.sin (q1 - q2) * h := by ring",
            "  dsimp only",
            "  rw [hrw, heq]",
            "  have hsq : h ^ 2 = |h| * |h| := by rw [← sq_abs]; ring",
            "  rw [hsq] at hb",
            "  nlinarith [abs_nonneg h]",
            "",
            "lemma hasRealDerivAt_cos_sub_right (q1 q2 : ℝ) :",
            "    HasRealDerivAt (fun y => Real.cos (q1 - y)) (Real.sin (q1 - q2)) q2 := by",
            "  intro ε hε",
            "  refine ⟨min 1 (ε / 2), lt_min (by norm_num) (by linarith), ?_⟩",
            "  intro h hh",
            "  have hnh1 : |-h| ≤ 1 := by rw [abs_neg]; exact le_of_lt (lt_of_lt_of_le hh (min_le_left _ _))",
            "  have hh2 : |h| ≤ ε / 2 := le_of_lt (lt_of_lt_of_le hh (min_le_right _ _))",
            "  have hb := phase_h_cos_shift_quad_bound (q1 - q2) (-h) hnh1",
            "  have hrw : q1 - (q2 + h) = (q1 - q2) + (-h) := by ring",
            "  have heq : Real.cos ((q1 - q2) + (-h)) - Real.cos (q1 - q2) - Real.sin (q1 - q2) * h =",
            "      Real.cos ((q1 - q2) + (-h)) - Real.cos (q1 - q2) + Real.sin (q1 - q2) * (-h) := by ring",
            "  dsimp only",
            "  rw [hrw, heq]",
            "  have hsq : (-h) ^ 2 = |h| * |h| := by rw [neg_sq, ← sq_abs]; ring",
            "  rw [hsq] at hb",
            "  nlinarith [abs_nonneg h]",
            "",
        ]
    )

    specs: list[LeanDoublePendulumCertSpec] = []

    # 1. Mass-matrix determinant positivity & guard: 1 <= 2 - cos(q1 - q2)^2 <= 2
    b1 = "\n".join(
        [
            "theorem lean_dp_cert1_mass_det_bounds (q1 q2 : ℝ) :",
            "    1 ≤ 2 - Real.cos (q1 - q2) ^ 2 ∧ 2 - Real.cos (q1 - q2) ^ 2 ≤ 2 ∧ dp_denom_ast q1 q2 ≠ 0 := by",
            "  have hcos2 : Real.cos (q1 - q2) ^ 2 ≤ 1 := by",
            "    have hc := Real.cos_sq_add_sin_sq (q1 - q2)",
            "    nlinarith [sq_nonneg (Real.sin (q1 - q2))]",
            "  have hnn : 0 ≤ Real.cos (q1 - q2) ^ 2 := sq_nonneg _",
            "  have hden : 2 ≤ dp_denom_ast q1 q2 := by",
            "    unfold dp_denom_ast; linarith",
            "  refine ⟨by linarith, by linarith, by linarith⟩",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_1_Mass_Matrix_Determinant_Bounds_And_Nonvanishing_Guard",
            category="mass_matrix_regularity_guard",
            theorem_name="lean_dp_cert1_mass_det_bounds",
            source_expression="1 <= 2 - cos(q1 - q2)^2 <= 2 and 2*(2 - cos(q1 - q2)^2) != 0",
            claim_summary="Proves universal real non-singularity of the double-pendulum mass matrix determinant D(Delta) in [1, 2]",
            expected_status="CERTIFIED_PROVED",
            lean_block=b1,
        )
    )

    # 2. AST-compiled Fréchet partials of H0 and zero-gravity conservation {H0, J} = 0
    b2 = "\n".join(
        [
            "lemma HasRealDerivAt.congr_eq {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hfg : ∀ t, f t = g t) (hd : f' = g') :",
            "    HasRealDerivAt g g' x := by",
            "  have hfun : f = g := funext hfg",
            "  rw [← hfun, ← hd]; exact hf",
            "",
            "theorem lean_dp_cert2_h0_frechet_and_zero_gravity_J_conservation (q1 q2 p1 p2 : ℝ) :",
            "    HasRealDerivAt (fun x => dp_h0_ast x q2 p1 p2) (dp_h0_dq1_ast q1 q2 p1 p2) q1 ∧",
            "    HasRealDerivAt (fun y => dp_h0_ast q1 y p1 p2) (dp_h0_dq2_ast q1 q2 p1 p2) q2 ∧",
            "    dp_h0_dq1_ast q1 q2 p1 p2 + dp_h0_dq2_ast q1 q2 p1 p2 = 0 ∧",
            "    (dp_h0_dq1_ast q1 q2 p1 p2 * 1 + dp_h0_dq2_ast q1 q2 p1 p2 * 1 -",
            "      dp_h0_dp1_ast q1 q2 p1 p2 * 0 - dp_h0_dp2_ast q1 q2 p1 p2 * 0) = 0 := by",
            "  have hD_pos : 1 ≤ 2 - Real.cos (q1 - q2) ^ 2 := (lean_dp_cert1_mass_det_bounds q1 q2).1",
            "  have hden_raw : (2 : ℝ) * (2 - Real.cos (q1 - q2) ^ 2) ≠ 0 := by linarith",
            "  have hsum : dp_h0_dq1_ast q1 q2 p1 p2 + dp_h0_dq2_ast q1 q2 p1 p2 = 0 := by",
            "    unfold dp_h0_dq1_ast dp_h0_dq2_ast",
            "    field_simp [hden_raw]; try ring",
            "  have hpb : (dp_h0_dq1_ast q1 q2 p1 p2 * 1 + dp_h0_dq2_ast q1 q2 p1 p2 * 1 -",
            "      dp_h0_dp1_ast q1 q2 p1 p2 * 0 - dp_h0_dp2_ast q1 q2 p1 p2 * 0) = 0 := by linarith",
            "  have hd1 : HasRealDerivAt (fun x => dp_h0_ast x q2 p1 p2) (dp_h0_dq1_ast q1 q2 p1 p2) q1 := by",
            "    have hc1 := hasRealDerivAt_cos_sub_left q1 q2",
            "    have hnum1 : HasRealDerivAt (fun x => p1 ^ 2 - 2 * Real.cos (x - q2) * p1 * p2 + 2 * p2 ^ 2)",
            "        (2 * Real.sin (q1 - q2) * p1 * p2) q1 := by",
            "      have h_two_c := hasRealDerivAt_mul (hasRealDerivAt_const 2 q1) hc1",
            "      have h_c_p1 := hasRealDerivAt_mul h_two_c (hasRealDerivAt_const p1 q1)",
            "      have h_c_p1p2 := hasRealDerivAt_mul h_c_p1 (hasRealDerivAt_const p2 q1)",
            "      have h_sub := hasRealDerivAt_sub (hasRealDerivAt_const (p1 ^ 2) q1) h_c_p1p2",
            "      have h_tot := hasRealDerivAt_add h_sub (hasRealDerivAt_const (2 * p2 ^ 2) q1)",
            "      exact HasRealDerivAt.congr_eq h_tot (fun _ => by ring) (by ring)",
            "    have hden1 : HasRealDerivAt (fun x => 2 * (2 - Real.cos (x - q2) ^ 2))",
            "        (4 * Real.cos (q1 - q2) * Real.sin (q1 - q2)) q1 := by",
            "      have h_csq := hasRealDerivAt_mul hc1 hc1",
            "      have h_sub := hasRealDerivAt_sub (hasRealDerivAt_const 2 q1) h_csq",
            "      have h_mul := hasRealDerivAt_mul (hasRealDerivAt_const 2 q1) h_sub",
            "      exact HasRealDerivAt.congr_eq h_mul (fun _ => by ring) (by ring)",
            "    have hquot1 := hasRealDerivAt_div hnum1 hden1 hden_raw",
            "    exact HasRealDerivAt.congr_eq hquot1 (fun x => by unfold dp_h0_ast; ring)",
            "      (by unfold dp_h0_dq1_ast; field_simp [hden_raw]; try ring)",
            "  have hd2 : HasRealDerivAt (fun y => dp_h0_ast q1 y p1 p2) (dp_h0_dq2_ast q1 q2 p1 p2) q2 := by",
            "    have hc2 := hasRealDerivAt_cos_sub_right q1 q2",
            "    have hnum2 : HasRealDerivAt (fun y => p1 ^ 2 - 2 * Real.cos (q1 - y) * p1 * p2 + 2 * p2 ^ 2)",
            "        (-(2 * Real.sin (q1 - q2) * p1 * p2)) q2 := by",
            "      have h_two_c := hasRealDerivAt_mul (hasRealDerivAt_const 2 q2) hc2",
            "      have h_c_p1 := hasRealDerivAt_mul h_two_c (hasRealDerivAt_const p1 q2)",
            "      have h_c_p1p2 := hasRealDerivAt_mul h_c_p1 (hasRealDerivAt_const p2 q2)",
            "      have h_sub := hasRealDerivAt_sub (hasRealDerivAt_const (p1 ^ 2) q2) h_c_p1p2",
            "      have h_tot := hasRealDerivAt_add h_sub (hasRealDerivAt_const (2 * p2 ^ 2) q2)",
            "      exact HasRealDerivAt.congr_eq h_tot (fun _ => by ring) (by ring)",
            "    have hden2 : HasRealDerivAt (fun y => 2 * (2 - Real.cos (q1 - y) ^ 2))",
            "        (-(4 * Real.cos (q1 - q2) * Real.sin (q1 - q2))) q2 := by",
            "      have h_csq := hasRealDerivAt_mul hc2 hc2",
            "      have h_sub := hasRealDerivAt_sub (hasRealDerivAt_const 2 q2) h_csq",
            "      have h_mul := hasRealDerivAt_mul (hasRealDerivAt_const 2 q2) h_sub",
            "      exact HasRealDerivAt.congr_eq h_mul (fun _ => by ring) (by ring)",
            "    have hquot2 := hasRealDerivAt_div hnum2 hden2 hden_raw",
            "    exact HasRealDerivAt.congr_eq hquot2 (fun y => by unfold dp_h0_ast; ring)",
            "      (by unfold dp_h0_dq2_ast; field_simp [hden_raw]; try ring)",
            "  exact ⟨hd1, hd2, hsum, hpb⟩",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_2_AST_Quotient_Frechet_And_ZeroGravity_AngularMomentum_Conservation",
            category="zero_gravity_liouville_integral",
            theorem_name="lean_dp_cert2_h0_frechet_and_zero_gravity_J_conservation",
            source_expression="HasRealDerivAt H0 wrt (q1, q2) via guarded OP_DIV and {H0, p1 + p2} = 0",
            claim_summary="Compiles double-pendulum H0 AST via guarded quotient rule and proves exact Fréchet partials and {H0, J} = 0",
            expected_status="CERTIFIED_PROVED",
            lean_block=b2,
        )
    )

    # 3. High-momentum scaling: H(q, R*P)/R^2 = H0(q, P) + V(q)/R^2
    b3 = "\n".join(
        [
            "theorem lean_dp_cert3_high_momentum_scaling (g q1 q2 P1 P2 R : ℝ) (hR : R ≠ 0) :",
            "    dp_H g q1 q2 (R * P1) (R * P2) / (R ^ 2) =",
            "    dp_h0_ast q1 q2 P1 P2 + dp_V g q1 q2 / (R ^ 2) := by",
            "  have hguard := (lean_dp_cert1_mass_det_bounds q1 q2).2.2",
            "  have hden : 2 - Real.cos (q1 - q2) ^ 2 ≠ 0 := by",
            "    have hb := (lean_dp_cert1_mass_det_bounds q1 q2).1; linarith",
            "  unfold dp_H dp_h0_ast dp_V",
            "  field_simp [hR, hden]; try ring",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_3_High_Momentum_Rescaling_Identity",
            category="asymptotic_momentum_scaling",
            theorem_name="lean_dp_cert3_high_momentum_scaling",
            source_expression="H(q, R*P) / R^2 = H0(q, P) + V(q) / R^2 for R != 0",
            claim_summary="Proves exact high-momentum Hamiltonian scaling H_R(q, P) = H0(q, P) + V(q)/R^2",
            expected_status="CERTIFIED_PROVED",
            lean_block=b3,
        )
    )

    # 4. Exact relative-coordinate energy reduction E = (D / (2*I)) * Delta_dot^2 + J^2 / (2*I)
    b4 = "\n".join(
        [
            "theorem lean_dp_cert4_relative_energy_reduction (q1 q2 p1 p2 : ℝ) :",
            "    let c := Real.cos (q1 - q2)",
            "    let D := 2 - c ^ 2",
            "    let I := 3 + 2 * c",
            "    let J := p1 + p2",
            "    let delta_dot := ((1 + c) * p1 - (2 + c) * p2) / D",
            "    1 ≤ I ∧ (D / (2 * I)) * (delta_dot ^ 2) + (J ^ 2) / (2 * I) = dp_h0_ast q1 q2 p1 p2 := by",
            "  dsimp",
            "  have hc : -1 ≤ Real.cos (q1 - q2) := Real.neg_one_le_cos (q1 - q2)",
            "  have hI : 1 ≤ 3 + 2 * Real.cos (q1 - q2) := by linarith",
            "  have hIne : 3 + 2 * Real.cos (q1 - q2) ≠ 0 := by linarith",
            "  have hDne : 2 - Real.cos (q1 - q2) ^ 2 ≠ 0 := by",
            "    have hb := (lean_dp_cert1_mass_det_bounds q1 q2).1; linarith",
            "  refine ⟨hI, ?_⟩",
            "  unfold dp_h0_ast",
            "  field_simp [hIne, hDne]; try ring",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_4_Relative_Coordinate_Energy_Reduction",
            category="relative_coordinate_quadrature_reduction",
            theorem_name="lean_dp_cert4_relative_energy_reduction",
            source_expression="I(Delta)=3+2*cos(Delta) >= 1 and (D/(2*I))*Delta_dot^2 + J^2/(2*I) = H0",
            claim_summary="Proves exact 1D relative-angle energy reduction E = (D/(2I)) Delta_dot^2 + J^2/(2I) for all (q, p)",
            expected_status="CERTIFIED_PROVED",
            lean_block=b4,
        )
    )

    # 5. Separatrix rays at Delta = 0 (p2 = 0 or p2 = 4*p1) vs stationary-arm lines (p1 = p2, 2*p2 = p1)
    b5 = "\n".join(
        [
            "theorem lean_dp_cert5_separatrix_vs_stationary_arm_rays (q p1 p2 : ℝ) :",
            "    (dp_h0_ast q q p1 p2 = ((p1 + p2) ^ 2) / 2 ↔ (p2 = 0 ∨ p2 = 4 * p1)) ∧",
            "    ((p1 ≠ 0 ∨ p2 ≠ 0) → (p1 = p2 → ¬(p2 = 0 ∨ p2 = 4 * p1))) ∧",
            "    ((p1 ≠ 0 ∨ p2 ≠ 0) → (2 * p2 = p1 → ¬(p2 = 0 ∨ p2 = 4 * p1))) := by",
            "  have hcos0 : Real.cos (q - q) = 1 := by rw [sub_self, Real.cos_zero]",
            "  have hh0 : dp_h0_ast q q p1 p2 = (p1 ^ 2 - 2 * p1 * p2 + 2 * p2 ^ 2) / 2 := by",
            "    unfold dp_h0_ast; rw [hcos0]; ring",
            "  refine ⟨?_, ?_, ?_⟩",
            "  · rw [hh0]",
            "    constructor",
            "    · intro heq",
            "      have hprod : p2 * (p2 - 4 * p1) = 0 := by linarith",
            "      rcases mul_eq_zero.mp hprod with hp2 | h4",
            "      · exact Or.inl hp2",
            "      · exact Or.inr (by linarith)",
            "    · intro hor",
            "      rcases hor with hp2 | h4",
            "      · subst hp2; ring",
            "      · subst h4; ring",
            "  · intro hnz hstat hsep",
            "    rcases hsep with hp2 | h4 <;> rcases hnz with h | h <;> (apply h; linarith)",
            "  · intro hnz hstat hsep",
            "    rcases hsep with hp2 | h4 <;> rcases hnz with h | h <;> (apply h; linarith)",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_5_Separatrix_Directions_Distinct_From_Stationary_Arm_Lines",
            category="separatrix_vs_kinematic_geometry",
            theorem_name="lean_dp_cert5_separatrix_vs_stationary_arm_rays",
            source_expression="At Delta=0: H0 = J^2/2 <-> (p2=0 or p2=4*p1), disjoint from p1=p2 and 2*p2=p1 off origin",
            claim_summary="Proves exact gravity-free separatrix rays p2=0 and p2=4*p1 and strict disjointness from zero-velocity lines",
            expected_status="CERTIFIED_PROVED",
            lean_block=b5,
        )
    )

    # 6. Spatial parity F(-z) = -F(z) vs Time reversal DTheta(F(z)) = -F(Theta z)
    b6 = "\n".join(
        [
            "def dp_vf (g q1 q2 p1 p2 : ℝ) : ℝ × ℝ × ℝ × ℝ :=",
            "  let c := Real.cos (q1 - q2)",
            "  let s := Real.sin (q1 - q2)",
            "  let D := 2 - c ^ 2",
            "  let dq1 := (p1 - c * p2) / D",
            "  let dq2 := (2 * p2 - c * p1) / D",
            "  let h0_ddelta := s * dq1 * dq2",
            "  (dq1, dq2, -h0_ddelta - 2 * g * Real.sin q1, h0_ddelta - g * Real.sin q2)",
            "",
            "theorem lean_dp_cert6_spatial_parity_vs_time_reversal (g q1 q2 p1 p2 : ℝ) :",
            "    dp_H g (-q1) (-q2) (-p1) (-p2) = dp_H g q1 q2 p1 p2 ∧",
            "    dp_H g q1 q2 (-p1) (-p2) = dp_H g q1 q2 p1 p2 ∧",
            "    (let (v1, v2, v3, v4) := dp_vf g q1 q2 p1 p2",
            "     dp_vf g (-q1) (-q2) (-p1) (-p2) = (-v1, -v2, -v3, -v4) ∧",
            "     dp_vf g q1 q2 (-p1) (-p2) = (-v1, -v2, v3, v4)) := by",
            "  have hsub : (-q1) - (-q2) = -(q1 - q2) := by ring",
            "  have hDne : 2 - Real.cos (q1 - q2) ^ 2 ≠ 0 := by",
            "    have hb := (lean_dp_cert1_mass_det_bounds q1 q2).1; linarith",
            "  refine ⟨?_, ?_, ?_⟩",
            "  · unfold dp_H dp_h0_ast dp_V",
            "    rw [hsub, Real.cos_neg, Real.cos_neg, Real.cos_neg]; ring",
            "  · unfold dp_H dp_h0_ast dp_V; ring",
            "  · unfold dp_vf",
            "    rw [hsub, Real.cos_neg, Real.sin_neg, Real.sin_neg, Real.sin_neg]",
            "    dsimp",
            "    refine ⟨?_, ?_⟩",
            "    · refine Prod.ext (by field_simp [hDne]; try ring) (Prod.ext (by field_simp [hDne]; try ring) (Prod.ext (by field_simp [hDne]; try ring) (by field_simp [hDne]; try ring)))",
            "    · refine Prod.ext (by field_simp [hDne]; try ring) (Prod.ext (by field_simp [hDne]; try ring) (Prod.ext (by field_simp [hDne]; try ring) (by field_simp [hDne]; try ring)))",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_6_Spatial_Parity_Equivariance_Vs_Time_Reversal",
            category="symplectic_equivariance_vs_time_reversal",
            theorem_name="lean_dp_cert6_spatial_parity_vs_time_reversal",
            source_expression="H(-q,-p)=H(q,p) with F(-q,-p)=-F(q,p) vs H(q,-p)=H(q,p) with F(q,-p)=(-dq,-dp_rev)",
            claim_summary="Separates forward-time symplectic spatial parity equivariance from anti-symplectic time-reversal",
            expected_status="CERTIFIED_PROVED",
            lean_block=b6,
        )
    )

    # 7. Parity projectors P_+, P_- and Koopman commutation / orthogonality
    b7 = "\n".join(
        [
            "def parity_op {α : Type} [Neg α] (f : α → ℝ) : α → ℝ := fun z => f (-z)",
            "def proj_even {α : Type} [Neg α] (f : α → ℝ) : α → ℝ := fun z => (f z + f (-z)) / 2",
            "def proj_odd {α : Type} [Neg α] (f : α → ℝ) : α → ℝ := fun z => (f z - f (-z)) / 2",
            "",
            "theorem lean_dp_cert7_parity_projectors_and_koopman_commutation",
            "    (Φ : ℝ → ℝ) (hΦ : ∀ z : ℝ, Φ (-z) = -(Φ z)) (f g : ℝ → ℝ) (z : ℝ) :",
            "    proj_even f z + proj_odd f z = f z ∧",
            "    proj_even (proj_even f) z = proj_even f z ∧",
            "    proj_odd (proj_odd f) z = proj_odd f z ∧",
            "    proj_even (proj_odd f) z = 0 ∧",
            "    proj_even (fun w => f (Φ w)) z = (proj_even f) (Φ z) ∧",
            "    proj_odd (fun w => f (Φ w)) z = (proj_odd f) (Φ z) ∧",
            "    ((proj_even f z) * (proj_odd g z) + (proj_even f (-z)) * (proj_odd g (-z))) = 0 := by",
            "  unfold proj_even proj_odd",
            "  dsimp",
            "  rw [neg_neg, hΦ]",
            "  refine ⟨by ring, by ring, by ring, by ring, by ring, by ring, by ring⟩",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_7_Parity_Projectors_Koopman_Commutation_And_Orthogonality",
            category="symmetry_koopman_sectors",
            theorem_name="lean_dp_cert7_parity_projectors_and_koopman_commutation",
            source_expression="P_+ + P_- = I, P_+^2 = P_+, P_-^2 = P_-, P_+ P_- = 0, [K_Phi, P_+-] = 0, <P_+ f, P_- g>_sym = 0",
            claim_summary="Proves parity projector algebra, Koopman sector commutation under odd-equivariant flow, and even/odd orthogonality",
            expected_status="CERTIFIED_PROVED",
            lean_block=b7,
        )
    )

    # 8. Complex mass-matrix singularity locus: sin(alpha) = 0 (covering alpha = 0 and all alpha = k*pi)
    # and exp(beta) = sqrt(2) + 1 => cosh(beta) = sqrt(2) and 2 - cos(alpha +/- i*beta)^2 = 0 over C
    b8 = "\n".join(
        [
            "theorem lean_dp_cert8_complex_mass_singularity_locus",
            "    (α β : ℝ) (hα : Real.sin α = 0) (hβ : Real.exp β = Real.sqrt 2 + 1) :",
            "    let z_plus : ℂ := (α : ℂ) + (β : ℂ) * Complex.I",
            "    let z_minus : ℂ := (α : ℂ) - (β : ℂ) * Complex.I",
            "    Real.cosh β = Real.sqrt 2 ∧",
            "    (2 : ℂ) - (Complex.cos ((0 : ℝ) + (β : ℂ) * Complex.I)) ^ 2 = 0 ∧",
            "    (2 : ℂ) - (Complex.cos z_plus) ^ 2 = 0 ∧",
            "    (2 : ℂ) - (Complex.cos z_minus) ^ 2 = 0 := by",
            "  intro z_plus z_minus",
            "  have hs2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)",
            "  have harg_pos : 0 < Real.sqrt 2 + 1 := by linarith",
            "  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)",
            "  have hexp_nb : Real.exp (-β) = Real.sqrt 2 - 1 := by",
            "    rw [Real.exp_neg, hβ]",
            "    have hne : Real.sqrt 2 + 1 ≠ 0 := ne_of_gt harg_pos",
            "    have hinv : (Real.sqrt 2 + 1)⁻¹ = Real.sqrt 2 - 1 := by",
            "      field_simp [hne]; nlinarith [hsq2]",
            "    exact hinv",
            "  have hcosh_b : Real.cosh β = Real.sqrt 2 := by",
            "    rw [Real.cosh_eq, hβ, hexp_nb]; ring",
            "  have hcos_a_sq : Real.cos α ^ 2 = 1 := by",
            "    have hcs := Real.cos_sq_add_sin_sq α",
            "    rw [hα] at hcs; nlinarith",
            "  have hcos_ib : Complex.cos ((β : ℂ) * Complex.I) = (Real.sqrt 2 : ℂ) := by",
            "    rw [Complex.cos_mul_I, ← Complex.ofReal_cosh, hcosh_b]",
            "  have hz0 : (2 : ℂ) - (Complex.cos ((0 : ℝ) + (β : ℂ) * Complex.I)) ^ 2 = 0 := by",
            "    rw [Complex.ofReal_zero, zero_add, hcos_ib]",
            "    have hr : (Real.sqrt 2 : ℂ) ^ 2 = (2 : ℂ) := by exact_mod_cast hsq2",
            "    rw [hr]; ring",
            "  have hzp : Complex.cos z_plus = ((Real.cos α * Real.sqrt 2 : ℝ) : ℂ) := by",
            "    dsimp [z_plus]",
            "    rw [Complex.cos_add, ← Complex.ofReal_cos, ← Complex.ofReal_sin, hα, hcos_ib]",
            "    push_cast; ring",
            "  have hzm : Complex.cos z_minus = ((Real.cos α * Real.sqrt 2 : ℝ) : ℂ) := by",
            "    dsimp [z_minus]",
            "    rw [Complex.cos_sub, ← Complex.ofReal_cos, ← Complex.ofReal_sin, hα, hcos_ib]",
            "    push_cast; ring",
            "  have hval_sq : ((Real.cos α * Real.sqrt 2 : ℝ) : ℂ) ^ 2 = (2 : ℂ) := by",
            "    have hr : (Real.cos α * Real.sqrt 2) ^ 2 = 2 := by nlinarith [hcos_a_sq, hsq2]",
            "    exact_mod_cast hr",
            "  refine ⟨hcosh_b, hz0, ?_, ?_⟩",
            "  · rw [hzp, hval_sq]; ring",
            "  · rw [hzm, hval_sq]; ring",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_8_Complex_Mass_Matrix_Singularity_Locus",
            category="complex_singularity_locus",
            theorem_name="lean_dp_cert8_complex_mass_singularity_locus",
            source_expression="For all k in Z, z = k*pi +/- i*log(sqrt(2)+1) satisfies 2 - Complex.cos(z)^2 = 0",
            claim_summary="Proves exact complex mass-matrix singularity locations Delta = k*pi +/- i*arcosh(sqrt(2)) over C",
            expected_status="CERTIFIED_PROVED",
            lean_block=b8,
        )
    )

    # 9. Holomorphic Schwarz conjugation equivariance over C^4
    b9 = "\n".join(
        [
            "def dp_vf_complex (g : ℝ) (q1 q2 p1 p2 : ℂ) : ℂ × ℂ × ℂ × ℂ :=",
            "  let c := Complex.cos (q1 - q2)",
            "  let s := Complex.sin (q1 - q2)",
            "  let D := (2 : ℂ) - c ^ 2",
            "  let dq1 := (p1 - c * p2) / D",
            "  let dq2 := ((2 : ℂ) * p2 - c * p1) / D",
            "  let h0_ddelta := s * dq1 * dq2",
            "  (dq1, dq2, -h0_ddelta - (2 : ℂ) * (g : ℂ) * Complex.sin q1, h0_ddelta - (g : ℂ) * Complex.sin q2)",
            "",
            "def conj_prod4 (v : ℂ × ℂ × ℂ × ℂ) : ℂ × ℂ × ℂ × ℂ :=",
            "  (starRingEnd ℂ v.1, starRingEnd ℂ v.2.1, starRingEnd ℂ v.2.2.1, starRingEnd ℂ v.2.2.2)",
            "",
            "theorem lean_dp_cert9_holomorphic_conjugation_equivariance (g : ℝ) (q1 q2 p1 p2 : ℂ) :",
            "    dp_vf_complex g (starRingEnd ℂ q1) (starRingEnd ℂ q2) (starRingEnd ℂ p1) (starRingEnd ℂ p2) =",
            "      conj_prod4 (dp_vf_complex g q1 q2 p1 p2) := by",
            "  unfold dp_vf_complex conj_prod4",
            "  dsimp only",
            "  have hc : Complex.cos (starRingEnd ℂ q1 - starRingEnd ℂ q2) = starRingEnd ℂ (Complex.cos (q1 - q2)) := by",
            "    rw [← map_sub, ← Complex.cos_conj]",
            "  have hs : Complex.sin (starRingEnd ℂ q1 - starRingEnd ℂ q2) = starRingEnd ℂ (Complex.sin (q1 - q2)) := by",
            "    rw [← map_sub, ← Complex.sin_conj]",
            "  have hs1 : Complex.sin (starRingEnd ℂ q1) = starRingEnd ℂ (Complex.sin q1) := by",
            "    rw [← Complex.sin_conj]",
            "  have hs2 : Complex.sin (starRingEnd ℂ q2) = starRingEnd ℂ (Complex.sin q2) := by",
            "    rw [← Complex.sin_conj]",
            "  have h2 : starRingEnd ℂ (2 : ℂ) = (2 : ℂ) := Complex.ext (by simp) (by simp)",
            "  rw [hc, hs, hs1, hs2]",
            "  simp [Complex.conj_ofReal, h2]",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_9_Holomorphic_VectorField_Conjugation_Equivariance",
            category="complex_conjugation_equivariance",
            theorem_name="lean_dp_cert9_holomorphic_conjugation_equivariance",
            source_expression="F_C(conj(z)) = conj(F_C(z)) over C^4 for real g",
            claim_summary="Proves Schwarz reflection / complex conjugation equivariance of the holomorphic double-pendulum vector field",
            expected_status="CERTIFIED_PROVED",
            lean_block=b9,
        )
    )

    # 10. Complex-step third-order derivative expansion (exact zero O(h) error)
    b10 = "\n".join(
        [
            "def cubic_holomorphic (a0 a1 a2 a3 : ℝ) (z : ℂ) : ℂ :=",
            "  (a0 : ℂ) + (a1 : ℂ) * z + (a2 : ℂ) * (z ^ 2) + (a3 : ℂ) * (z ^ 3)",
            "",
            "def cubic_real_deriv (a1 a2 a3 x : ℝ) : ℝ :=",
            "  a1 + 2 * a2 * x + 3 * a3 * (x ^ 2)",
            "",
            "theorem lean_dp_cert10_complex_step_third_order_exact_remainder",
            "    (a0 a1 a2 a3 x v h : ℝ) (hh : h ≠ 0) :",
            "    (cubic_holomorphic a0 a1 a2 a3 ((x : ℂ) + ((h * v : ℝ) : ℂ) * Complex.I)).im / h -",
            "      cubic_real_deriv a1 a2 a3 x * v = -(a3 * (v ^ 3) * (h ^ 2)) := by",
            "  unfold cubic_holomorphic cubic_real_deriv",
            "  have him : (((a0 : ℂ) + (a1 : ℂ) * ((x : ℂ) + ((h * v : ℝ) : ℂ) * Complex.I) +",
            "      (a2 : ℂ) * (((x : ℂ) + ((h * v : ℝ) : ℂ) * Complex.I) ^ 2) +",
            "      (a3 : ℂ) * (((x : ℂ) + ((h * v : ℝ) : ℂ) * Complex.I) ^ 3))).im =",
            "      (a1 + 2 * a2 * x + 3 * a3 * (x ^ 2)) * (h * v) - a3 * ((h * v) ^ 3) := by",
            "    simp [pow_two, pow_three, Complex.add_im, Complex.mul_im, Complex.mul_re, Complex.add_re]",
            "    ring",
            "  rw [him]",
            "  field_simp [hh]; try ring",
            "",
        ]
    )
    specs.append(
        LeanDoublePendulumCertSpec(
            cert_id="DP_CERT_10_Complex_Step_Cancellation_Free_Second_Order_Accuracy",
            category="complex_step_variational_identity",
            theorem_name="lean_dp_cert10_complex_step_third_order_exact_remainder",
            source_expression="Im(f(x + i*h*v)) / h - f'(x)*v = -a3 * v^3 * h^2 (zero O(h) error)",
            claim_summary="Proves exact cancellation-free O(h^2) complex-step derivative expansion on real-analytic cubic models",
            expected_status="CERTIFIED_PROVED",
            lean_block=b10,
        )
    )

    axiom_checks = "\n".join([f"#print axioms {s.theorem_name}" for s in specs] + ["", "end", ""])
    full_src = prelude + "\n" + "\n".join(s.lean_block for s in specs) + "\n" + axiom_checks
    return full_src, specs


def verify_lean_double_pendulum_symmetry_suite(
    repo_root: Path,
    prog_h0: MathIRProgram | None = None,
) -> dict[str, Any]:
    """Compile and audit all 10 Phase H double-pendulum, symmetry, complex-pole,
    and complex-step Lean 4 theorems (`0` `sorry`, `0` `native_decide`, standard Lean axioms only)."""
    lean_src, specs = emit_lean_double_pendulum_symmetry_suite(prog_h0)
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src

    elan_bin = Path.home() / ".elan" / "bin"
    lake_bin = elan_bin / "lake"
    lean_bin = elan_bin / "lean"
    leancheck_dir = repo_root / "scratch" / "leancheck"

    lean_verified = False
    compile_wall_s = 0.0
    stdout_text = ""
    stderr_text = ""
    standard_axioms = {"propext", "Classical.choice", "Quot.sound"}
    observed_axioms: set[str] = set()
    nonstandard_axioms: list[str] = []

    if lake_bin.exists() and leancheck_dir.exists():
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            dir=str(leancheck_dir),
            delete=False,
        ) as tf:
            tf.write(lean_src)
            tmp_lean_path = Path(tf.name)
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(lake_bin), "env", str(lean_bin), str(tmp_lean_path)],
                cwd=str(leancheck_dir),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            compile_wall_s = time.perf_counter() - t0
            stdout_text = proc.stdout
            stderr_text = proc.stderr
            lean_verified = proc.returncode == 0
        finally:
            tmp_lean_path.unlink(missing_ok=True)

        for line in stdout_text.splitlines():
            if "depends on axioms:" in line:
                rhs = line.split("depends on axioms:", 1)[1].strip().strip("[]")
                for tok in rhs.split(","):
                    ax_name = tok.strip()
                    if ax_name and ax_name != "no axioms":
                        observed_axioms.add(ax_name)
        nonstandard_axioms = sorted(observed_axioms - standard_axioms)

    return {
        "lean_toolchain": "leanprover/lean4:v4.33.0-rc2",
        "ast_compiled_from_guarded_div_transcendental_math_ir": True,
        "scope_qualification": (
            "AST-compiled guarded-quotient double-pendulum H0 Fréchet partial derivatives and "
            "explicit real/complex algebraic & analytic identities (DP_CERT_1..DP_CERT_10), "
            "not a reflective Lean verifier for arbitrary programs."
        ),
        "num_certificate_specs": len(specs),
        "num_theorems_checked": len(specs),
        "lean_verified": bool(lean_verified),
        "compile_wall_s": round(float(compile_wall_s), 4),
        "zero_sorry": "sorry" not in lean_src,
        "zero_native_decide": "native_decide" not in lean_src,
        "observed_axioms": sorted(observed_axioms),
        "nonstandard_axioms": nonstandard_axioms,
        "only_standard_lean_axioms": bool(lean_verified and len(nonstandard_axioms) == 0),
        "stderr_excerpt": (
            (stderr_text + "\n" + stdout_text)
            .replace(str(repo_root.resolve()), "<repo>")
            .replace(str(Path.home().resolve()), "<home>")
        )[-1400:].strip(),
        "certificates": [
            {
                "cert_id": s.cert_id,
                "category": s.category,
                "theorem_name": s.theorem_name,
                "source_expression": s.source_expression,
                "claim_summary": s.claim_summary,
                "expected_status": s.expected_status,
            }
            for s in specs
        ],
    }
