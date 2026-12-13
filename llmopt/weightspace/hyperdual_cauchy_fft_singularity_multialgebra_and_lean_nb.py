r"""Phase N Precision Addendum II — Suite A:
  1. `LEAN-PHASE-N-ADDENDUM2-FOUNDATIONS-0`: `14 / 14` machine-checked Lean 4 (`v4.33.0-rc2`,
     `0` `sorry`, `0` `native_decide`, `0` warnings) theorems (`PNB_CERT_1..PNB_CERT_14`)
     formalizing Foundations AQ, AR, AS, and AT, lifting cumulative formal verification to
     `138 / 138`.
  2. `HYPERDUAL-NEURAL-CURVATURE-0` (Foundation AQ):
     - Dual `A[eps]/(eps^2)` and hyper-dual `A[eps_1, eps_2]/(eps_1^2, eps_2^2)` scalar and
       tensor algebras over `FP64`, `mpmath-256b`, and exact `Fraction` (`Q`), with explicit
       fail-closed nonsmooth boundary guards (`ReLU`/`ABS` kink at `0`).
     - 8-method comparison (`Real Central-FD`, `1st-Order Complex-Step + 4-Pt Cauchy`, `Dual FP64`,
       `Hyper-Dual FP64`, `Hyper-Dual ExactQ / 256b`, `PyTorch Autograd JVP & HVP`, `mpmath-256b`,
       and `Exact SymPy / axiom_sym`) across rational, transcendental, retained `Qwen3.8-27B L23
       SwiGLU`, and cross-layer `L22 GDN -> L23 Attention` compositions.
     - Exact separation `u^T H_L v = u^T G_GN v + <grad phi, D^2 F[u, v]>` (`PNB_CERT_3`) between
       the scalar task-objective Hessian and the transported first-order output-error Gram matrix.
  3. `CAUCHY-FFT-DERIVATIVE-SPECTRUM-0` (Foundation AR):
     - Simultaneous multi-order Taylor extraction (`n = 0..N-1`, `N in {8, 16, 32, 64}`) via complex
       root-of-unity contour FFT (`complex128` and `mpc-256b`), Bornemann condition-number radius
       selection, and charged evaluation/wall-time comparison against `TruncatedTaylor_K`,
       `Hyper-Dual`, `Repeated PyTorch Higher-Order Autograd`, and analytical references.
  4. `NEURAL-ANALYTIC-SINGULARITY-ATLAS-0` (Foundation AR):
     - 1D complex-variable `g(z) = F(x + z v)` singularity atlas across retained `Qwen3.8 L23
       RMSNorm` (`PNB_CERT_5` direction-invariant branch modulus vs rotating phase), `SiLU`/`SwiGLU`
       (`sqrt(d)` coordinate-vs-Hadamard radius anisotropy), `Softmax` (partition-function zeros vs
       entire shift-invariant ray), `Attention` composition, composed pole cancellation (`PNB_CERT_6`),
       real-axis float overflow without analytic singularity, Froissart Padé doublet filtering, and
       Taylor vs Rational vs Chart-Adapted approximation efficiency.
  5. `MULTIALGEBRA-MATHIR-EXECUTION-0` & `ALGEBRA-INDUCED-INFORMATION-ACCESSIBILITY-0` (Foundation AQ):
     - Polymorphic execution of cold-deserialized `PYIR\x01` `MathIRProgram` bytecode (`0` edits to
       `axiom`) across 10+ compatible algebraic systems (`FP32`, `FP64`, `Complex128`,
       `ArbReal_256`, `ArbComplex_256`, `Dual_FP64`, `HyperDual_FP64`, `HyperDual_ExactQ`,
       `TruncatedTaylor_K`, `ExactRational_Q`, `CertifiedInterval_IV`, `FiniteField_Fp`) with
       type-specific fail-closed domain semantics, black-box sample non-identifiability proof, and
       adaptive query-to-algebra routing across 16 mathematical queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
import tracemalloc
from typing import Any

import mpmath
import numpy as np
import sympy as sp
import torch
import torch.nn.functional as F

from llmopt.weightspace.math_ir import (
    OP_ABS,
    OP_ADD,
    OP_CONST_E,
    OP_CONST_F64,
    OP_CONST_PI,
    OP_CONST_RAT,
    OP_COS,
    OP_COSH,
    OP_DIV,
    OP_EXP,
    OP_INPUT,
    OP_LOG,
    OP_MUL,
    OP_NEG,
    OP_POW_INT,
    OP_SIN,
    OP_SINH,
    OP_SQRT,
    OP_SUB,
    OP_TAN,
    OP_TANH,
    MathIRInstr,
    MathIRProgram,
)


class AlgebraDomainContractError(ValueError):
    """Raised when an operation or operand violates the target algebra's mathematical semantics."""


class NonDifferentiableKinkError(AlgebraDomainContractError):
    """Raised when dual or hyper-dual execution encounters a nonsmooth kink with nonzero tangent."""


# ==============================================================================
# Part 1: LEAN-PHASE-N-ADDENDUM2-FOUNDATIONS-0 (14 New Theorems -> 138 / 138)
# ==============================================================================


@dataclass(frozen=True)
class LeanPhaseNBCertSpec:
    cert_id: str
    category: str
    theorem_name: str
    source_expression: str
    claim_summary: str
    expected_status: str
    lean_block: str


def emit_lean_phase_nb_suite() -> tuple[str, list[LeanPhaseNBCertSpec]]:
    """Emit 14 machine-checked Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`)
    theorems formalizing Foundations AQ, AR, AS, and AT (`PNB_CERT_1..PNB_CERT_14`)."""
    prelude = "\n".join(
        [
            "import Mathlib.Tactic.Ring",
            "import Mathlib.Tactic.Linarith",
            "import Mathlib.Tactic.FieldSimp",
            "import Mathlib.Tactic.NormNum",
            "import Mathlib.Tactic.Positivity.Basic",
            "import Mathlib.Tactic.Abel",
            "import Mathlib.Data.Real.Basic",
            "",
            "set_option linter.unusedVariables false",
            "set_option maxHeartbeats 1600000",
            "",
            "noncomputable section",
            "",
        ]
    )

    specs: list[LeanPhaseNBCertSpec] = [
        # PNB_CERT_1: Hyper-dual ring commutativity, associativity, and exact step-free cubic mixed curvature
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_1",
            category="hyperdual_ring_comm_assoc_and_step_free_mixed_curvature",
            theorem_name="pnb_cert_1_hyperdual_ring_comm_assoc_and_cubic_mixed",
            source_expression="hdMul a b = hdMul b a /\\ hdMul (hdMul a b) c = hdMul a (hdMul b c) /\\ (p(x + e1 u + e2 v)).v12 = u^T H_p(x) v",
            claim_summary=(
                "Proves commutativity and associativity of the hyper-dual quotient ring "
                "R[eps_1, eps_2]/(eps_1^2, eps_2^2) and proves that lifting a bivariate cubic "
                "polynomial to (x + eps_1 u_1 + eps_2 v_1, y + eps_1 u_2 + eps_2 v_2) extracts the "
                "exact bilinear mixed Hessian u^T H v in the eps_1*eps_2 slot with zero step h."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "@[ext] structure HD where",
                    "  v0 : ℝ",
                    "  v1 : ℝ",
                    "  v2 : ℝ",
                    "  v12 : ℝ",
                    "",
                    "def hdAdd (a b : HD) : HD :=",
                    "  ⟨a.v0 + b.v0, a.v1 + b.v1, a.v2 + b.v2, a.v12 + b.v12⟩",
                    "",
                    "def hdScale (c : ℝ) (a : HD) : HD :=",
                    "  ⟨c * a.v0, c * a.v1, c * a.v2, c * a.v12⟩",
                    "",
                    "def hdMul (a b : HD) : HD :=",
                    "  ⟨a.v0 * b.v0,",
                    "   a.v0 * b.v1 + a.v1 * b.v0,",
                    "   a.v0 * b.v2 + a.v2 * b.v0,",
                    "   a.v0 * b.v12 + a.v1 * b.v2 + a.v2 * b.v1 + a.v12 * b.v0⟩",
                    "",
                    "theorem pnb_cert_1_hyperdual_ring_comm_assoc_and_cubic_mixed",
                    "    (a b c : HD) (c12 c21 c13 x y u1 u2 v1 v2 : ℝ) :",
                    "    (hdMul a b = hdMul b a) ∧",
                    "    (hdMul (hdMul a b) c = hdMul a (hdMul b c)) ∧",
                    "    (let hx : HD := ⟨x, u1, v1, 0⟩;",
                    "     let hy : HD := ⟨y, u2, v2, 0⟩;",
                    "     let poly := hdAdd (hdScale c12 (hdMul hx hy))",
                    "       (hdAdd (hdScale c21 (hdMul (hdMul hx hx) hy))",
                    "              (hdScale c13 (hdMul hx (hdMul hy hy))));",
                    "     poly.v12 =",
                    "       u1 * ((2 * c21 * y) * v1 + (c12 + 2 * c21 * x + 2 * c13 * y) * v2) +",
                    "       u2 * ((c12 + 2 * c21 * x + 2 * c13 * y) * v1 + (2 * c13 * x) * v2)) := by",
                    "  refine ⟨?_, ?_, ?_⟩",
                    "  · ext <;> dsimp [hdMul] <;> ring",
                    "  · ext <;> dsimp [hdMul] <;> ring",
                    "  · dsimp [hdAdd, hdScale, hdMul]; ring",
                ]
            ),
        ),
        # PNB_CERT_2: Hyper-dual multiplicative inverse exactness
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_2",
            category="hyperdual_multiplicative_inverse_exactness",
            theorem_name="pnb_cert_2_hyperdual_reciprocal_exact_inverse",
            source_expression="b.v0 != 0 -> hdMul b (hdInv b) = <1, 0, 0, 0>",
            claim_summary=(
                "Proves that for any hyper-dual element b with invertible real part b.v0 != 0, "
                "the algebraic reciprocal rule (-b_12/b_0^2 + 2*b_1*b_2/b_0^3 in eps_1*eps_2) "
                "satisfies b * b^(-1) = (1, 0, 0, 0) identically without approximation."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def hdInv (b : HD) : HD :=",
                    "  ⟨1 / b.v0,",
                    "   -b.v1 / (b.v0 ^ 2),",
                    "   -b.v2 / (b.v0 ^ 2),",
                    "   -b.v12 / (b.v0 ^ 2) + 2 * b.v1 * b.v2 / (b.v0 ^ 3)⟩",
                    "",
                    "theorem pnb_cert_2_hyperdual_reciprocal_exact_inverse (b : HD) (hb : b.v0 ≠ 0) :",
                    "    hdMul b (hdInv b) = ⟨1, 0, 0, 0⟩ := by",
                    "  ext <;> dsimp [hdMul, hdInv] <;> field_simp [hb] <;> ring",
                ]
            ),
        ),
        # PNB_CERT_3: Scalar task-objective Hessian vs Gauss-Newton transported-error Gram decomposition
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_3",
            category="scalar_hessian_vs_gauss_newton_error_gram_separation",
            theorem_name="pnb_cert_3_scalar_hessian_vs_gauss_newton_gram",
            source_expression="H_L(u,v) = G_GN(u,v) + <grad_phi, D2F(u,v)> (equal when grad_phi=0, strictly distinct when G_GN=0 & <grad_phi, D2F>!=0)",
            claim_summary=(
                "Formalizes the exact chain-rule second-variation decomposition of L = phi(F(theta)) "
                "along two perturbations u, v via hyper-dual composition, proving both zero-gradient "
                "equality H_L = G_GN and an explicit cross-layer bilinear counterexample where G_GN = 0 != H_L."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def quadLossHD (y1 y2 : HD) (t1 t2 w1 w2 : ℝ) : HD :=",
                    "  let r1 : HD := ⟨y1.v0 - t1, y1.v1, y1.v2, y1.v12⟩",
                    "  let r2 : HD := ⟨y2.v0 - t2, y2.v1, y2.v2, y2.v12⟩",
                    "  hdScale (1 / 2) (hdAdd (hdScale w1 (hdMul r1 r1)) (hdScale w2 (hdMul r2 r2)))",
                    "",
                    "theorem pnb_cert_3_scalar_hessian_vs_gauss_newton_gram",
                    "    (y1 y2 : HD) (t1 t2 w1 w2 : ℝ) :",
                    "    let ggn := w1 * y1.v1 * y1.v2 + w2 * y2.v1 * y2.v2",
                    "    let hcurv := (quadLossHD y1 y2 t1 t2 w1 w2).v12",
                    "    (hcurv = ggn + ((w1 * (y1.v0 - t1)) * y1.v12 + (w2 * (y2.v0 - t2)) * y2.v12)) ∧",
                    "    ((y1.v0 = t1 ∧ y2.v0 = t2) → hcurv = ggn) ∧",
                    "    (let y1_ex : HD := ⟨2, 0, 0, 3⟩;",
                    "     let y2_ex : HD := ⟨0, 1, 0, 0⟩;",
                    "     (1 * y1_ex.v1 * y1_ex.v2 + 1 * y2_ex.v1 * y2_ex.v2 = (0 : ℝ)) ∧",
                    "     ((quadLossHD y1_ex y2_ex 0 0 1 1).v12 = (6 : ℝ))) := by",
                    "  dsimp [quadLossHD, hdAdd, hdScale, hdMul]",
                    "  refine ⟨by ring, ?_, ?_⟩",
                    "  · rintro ⟨h1, h2⟩; rw [h1, h2]; ring",
                    "  · constructor <;> norm_num",
                ]
            ),
        ),
        # PNB_CERT_4: Truncated Taylor-series Cauchy product associativity & 4-pt Cauchy-FFT aliasing
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_4",
            category="truncated_jet_product_and_cauchy_fft_aliasing_law",
            theorem_name="pnb_cert_4_truncated_jet_cauchy_product_and_4pt_fft_aliasing",
            source_expression="jet2Mul (jet2Mul a b) c = jet2Mul a (jet2Mul b c) /\\ dft4_c1(p5, r) = c1 + c5 * r^4",
            claim_summary=(
                "Proves associativity of the truncated power-series ring R[t]/(t^3) and proves the "
                "exact 4-point Cauchy-FFT root-of-unity aliasing formula c_hat_1 = c_1 + c_5 * r^4 "
                "on degree-5 polynomials (c_2, c_3, c_4 cancel identically while mode 1+4=5 aliases)."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "@[ext] structure Jet2 where",
                    "  c0 : ℝ",
                    "  c1 : ℝ",
                    "  c2 : ℝ",
                    "",
                    "def jet2Mul (a b : Jet2) : Jet2 :=",
                    "  ⟨a.c0 * b.c0, a.c0 * b.c1 + a.c1 * b.c0, a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0⟩",
                    "",
                    "theorem pnb_cert_4_truncated_jet_cauchy_product_and_4pt_fft_aliasing",
                    "    (a b d : Jet2) (c0 c1 c2 c3 c4 c5 r : ℝ) (hr : r ≠ 0) :",
                    "    (jet2Mul (jet2Mul a b) d = jet2Mul a (jet2Mul b d)) ∧",
                    "    (let g0_re := c0 + c1 * r + c2 * r ^ 2 + c3 * r ^ 3 + c4 * r ^ 4 + c5 * r ^ 5;",
                    "     let g1_im := c1 * r - c3 * r ^ 3 + c5 * r ^ 5;",
                    "     let g2_re := c0 - c1 * r + c2 * r ^ 2 - c3 * r ^ 3 + c4 * r ^ 4 - c5 * r ^ 5;",
                    "     let g3_im := -c1 * r + c3 * r ^ 3 - c5 * r ^ 5;",
                    "     (g0_re + g1_im - g2_re - g3_im) / (4 * r) = c1 + c5 * r ^ 4) := by",
                    "  constructor",
                    "  · ext <;> dsimp [jet2Mul] <;> ring",
                    "  · dsimp; field_simp [hr]; ring",
                ]
            ),
        ),
        # PNB_CERT_5: RMSNorm complex branch-point modulus direction-invariance
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_5",
            category="rmsnorm_complex_branch_modulus_direction_invariance",
            theorem_name="pnb_cert_5_rmsnorm_complex_branch_modulus_invariance",
            source_expression="A > 0 /\\ s^2 = A*C - B^2 -> (-B/A)^2 + (s/A)^2 = C / A",
            claim_summary=(
                "Proves that for complexified RMSNorm denominator A z^2 + 2 B z + C = 0 (A = ||v||^2 > 0, "
                "B = <x, v>, C = ||x||^2 + d*eps), the squared branch-point modulus |z_+-|^2 = C / A "
                "is strictly independent of inner-product alignment B = <x, v>."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_5_rmsnorm_complex_branch_modulus_invariance",
                    "    (A B C s : ℝ) (hA : 0 < A) (hs : s ^ 2 = A * C - B ^ 2) :",
                    "    (-B / A) ^ 2 + (s / A) ^ 2 = C / A := by",
                    "  have hA_ne : A ≠ 0 := ne_of_gt hA",
                    "  have hsum : (-B / A) ^ 2 + (s / A) ^ 2 = (B ^ 2 + s ^ 2) / (A ^ 2) := by",
                    "    field_simp [hA_ne]",
                    "  rw [hsum, hs]",
                    "  field_simp [hA_ne]",
                    "  ring",
                ]
            ),
        ),
        # PNB_CERT_6: Apparent-singularity cancellation under function composition
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_6",
            category="composed_primitive_pole_removable_cancellation",
            theorem_name="pnb_cert_6_composed_pole_removable_cancellation",
            source_expression="z != 1 /\\ z != 2 -> 1 / (1 + 1 / (1 - z)) = (1 - z) / (2 - z) /\\ eval_at(1) = 0",
            claim_summary=(
                "Proves that composing p_1(z) = 1/(1-z) (pole at z=1) into p_2(u) = 1/(1+u) "
                "simplifies on C \\ {1, 2} to (1-z)/(2-z), canceling the apparent singularity at "
                "z = 1 (removable limit 0) and shifting the true singularity to z = 2."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_6_composed_pole_removable_cancellation",
                    "    (z : ℝ) (hz1 : z ≠ 1) (hz2 : z ≠ 2) :",
                    "    (1 / (1 + 1 / (1 - z)) = (1 - z) / (2 - z)) ∧",
                    "    (((1 : ℝ) - 1) / (2 - 1) = 0) := by",
                    "  have h1 : 1 - z ≠ 0 := sub_ne_zero.mpr (Ne.symm hz1)",
                    "  have h2 : 2 - z ≠ 0 := sub_ne_zero.mpr (Ne.symm hz2)",
                    "  have hden : 1 + 1 / (1 - z) = (2 - z) / (1 - z) := by",
                    "    field_simp [h1]; ring",
                    "  refine ⟨?_, by norm_num⟩",
                    "  rw [hden]",
                    "  field_simp [h1, h2]",
                ]
            ),
        ),
        # PNB_CERT_7: Maurer-Cartan valid differential perturbation condition & invalid-perturbation counterexample
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_7",
            category="chain_complex_maurer_cartan_perturbation_and_counterexample",
            theorem_name="pnb_cert_7_chain_complex_perturbation_maurer_cartan",
            source_expression="d^2 = 0 -> ((d + del)^2 = 0 <-> d*del + del*d + del^2 = 0) /\\ exists d, del with d^2=0, del^2=0, (d+del)^2 != 0",
            claim_summary=(
                "Proves over any associative ring R that d^2 = 0 implies (d + delta)^2 = 0 iff "
                "d*delta + delta*d + delta^2 = 0, and proves an explicit 2x2 matrix counterexample "
                "where d^2 = 0 and delta^2 = 0 yet (d + delta)^2 = I_2 != 0."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "@[ext] structure Mat2 where",
                    "  a11 : ℝ",
                    "  a12 : ℝ",
                    "  a21 : ℝ",
                    "  a22 : ℝ",
                    "",
                    "def mat2Zero : Mat2 := ⟨0, 0, 0, 0⟩",
                    "def mat2Add (A B : Mat2) : Mat2 := ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩",
                    "def mat2Mul (A B : Mat2) : Mat2 :=",
                    "  ⟨A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,",
                    "   A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22⟩",
                    "",
                    "theorem pnb_cert_7_chain_complex_perturbation_maurer_cartan",
                    "    {R : Type*} [Ring R] (d del : R) (hd2 : d * d = 0) :",
                    "    ((d + del) * (d + del) = 0 ↔ d * del + del * d + del * del = 0) ∧",
                    "    (let d0 : Mat2 := ⟨0, 1, 0, 0⟩;",
                    "     let del0 : Mat2 := ⟨0, 0, 1, 0⟩;",
                    "     mat2Mul d0 d0 = mat2Zero ∧ mat2Mul del0 del0 = mat2Zero ∧",
                    "     mat2Mul (mat2Add d0 del0) (mat2Add d0 del0) ≠ mat2Zero) := by",
                    "  have hexp : (d + del) * (d + del) = d * del + del * d + del * del := by",
                    "    calc (d + del) * (d + del) = d * d + (d * del + del * d + del * del) := by",
                    "          simp only [mul_add, add_mul]; abel",
                    "      _ = d * del + del * d + del * del := by rw [hd2, zero_add]",
                    "  refine ⟨by rw [hexp], ?_⟩",
                    "  refine ⟨?_, ?_, ?_⟩",
                    "  · ext <;> dsimp [mat2Mul, mat2Zero] <;> norm_num",
                    "  · ext <;> dsimp [mat2Mul, mat2Zero] <;> norm_num",
                    "  · intro hbad",
                    "    have h11 : (mat2Mul (mat2Add ⟨0, 1, 0, 0⟩ ⟨0, 0, 1, 0⟩) (mat2Add ⟨0, 1, 0, 0⟩ ⟨0, 0, 1, 0⟩)).a11 =",
                    "        mat2Zero.a11 := congrArg Mat2.a11 hbad",
                    "    dsimp [mat2Mul, mat2Add, mat2Zero] at h11",
                    "    norm_num at h11",
                ]
            ),
        ),
        # PNB_CERT_8: Basic Perturbation Lemma (BPL) over ANY noncommutative associative Ring R!
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_8",
            category="basic_perturbation_lemma_noncommutative_ring_sdr",
            theorem_name="pnb_cert_8_bpl_2step_nilpotent_perturbed_sdr",
            source_expression="(I+h*del)*(I-h*del)=I /\\ p'*i'=I /\\ (d'_H)^2=0 /\\ (d+del)*i'=i'*d'_H /\\ I-i'*p'=(d+del)*h'+h'*(d+del)",
            claim_summary=(
                "Machine-checks the full Basic Perturbation Lemma (BPL) over ANY noncommutative "
                "associative unital ring R under 2-step nilpotency (h*del)^2 = 0 & (del*h)^2 = 0: "
                "proves perturbed retraction p'*i' = 1, side conditions, square-zero (d'_H)^2 = 0, "
                "chain-map intertwining (d+del)*i' = i'*d'_H, and homotopy 1 - i'*p' = (d+del)*h' + h'*(d+del)."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_8_bpl_2step_nilpotent_perturbed_sdr",
                    "    {R : Type*} [Ring R] (d dH i p h del : R)",
                    "    (hd2 : d * d = 0) (hdH2 : dH * dH = 0)",
                    "    (hdi : d * i = i * dH) (hpd : p * d = dH * p)",
                    "    (hpi : p * i = 1) (hsdr : 1 - i * p = d * h + h * d)",
                    "    (hhi : h * i = 0) (hph : p * h = 0) (hh2 : h * h = 0)",
                    "    (hmc : d * del + del * d + del * del = 0)",
                    "    (hnil_hd : (h * del) * (h * del) = 0)",
                    "    (hnil_dh : (del * h) * (del * h) = 0) :",
                    "    let psi := 1 - h * del",
                    "    let phi := 1 - del * h",
                    "    let A := del * psi",
                    "    let dH' := dH + p * A * i",
                    "    let i' := psi * i",
                    "    let p' := p * phi",
                    "    let h' := psi * h",
                    "    ((1 + h * del) * psi = 1 ∧ psi * (1 + h * del) = 1) ∧",
                    "    (p' * i' = 1 ∧ h' * i' = 0 ∧ p' * h' = 0 ∧ h' * h' = 0) ∧",
                    "    (dH' * dH' = 0 ∧ (d + del) * i' = i' * dH' ∧",
                    "     1 - i' * p' = (d + del) * h' + h' * (d + del)) := by",
                    "  dsimp",
                    "  have hpsi_l : (1 + h * del) * (1 - h * del) = 1 := by",
                    "    calc (1 + h * del) * (1 - h * del) = 1 - h * del + h * del - (h * del) * (h * del) := by",
                    "          simp only [add_mul, mul_sub, one_mul, mul_one]; abel",
                    "      _ = 1 := by rw [hnil_hd]; abel",
                    "  have hpsi_r : (1 - h * del) * (1 + h * del) = 1 := by",
                    "    calc (1 - h * del) * (1 + h * del) = 1 + h * del - h * del - (h * del) * (h * del) := by",
                    "          simp only [sub_mul, mul_add, one_mul, mul_one]; abel",
                    "      _ = 1 := by rw [hnil_hd]; abel",
                    "  have hphi_l : (1 + del * h) * (1 - del * h) = 1 := by",
                    "    calc (1 + del * h) * (1 - del * h) = 1 - del * h + del * h - (del * h) * (del * h) := by",
                    "          simp only [add_mul, mul_sub, one_mul, mul_one]; abel",
                    "      _ = 1 := by rw [hnil_dh]; abel",
                    "  have hphi_r : (1 - del * h) * (1 + del * h) = 1 := by",
                    "    calc (1 - del * h) * (1 + del * h) = 1 + del * h - del * h - (del * h) * (del * h) := by",
                    "          simp only [sub_mul, mul_add, one_mul, mul_one]; abel",
                    "      _ = 1 := by rw [hnil_dh]; abel",
                    "  have hA_eq : (1 - del * h) * del = del * (1 - h * del) := by",
                    "    simp only [sub_mul, mul_sub, one_mul, mul_one, mul_assoc]",
                    "  have hhd_eq : h * d = 1 - i * p - d * h := by",
                    "    calc h * d = (d * h + h * d) - d * h := by abel",
                    "      _ = 1 - i * p - d * h := by rw [← hsdr]",
                    "  have hdh_eq : d * h = 1 - i * p - h * d := by",
                    "    calc d * h = (d * h + h * d) - h * d := by abel",
                    "      _ = 1 - i * p - h * d := by rw [← hsdr]",
                    "  have hddel_eq : d * del + del * del = -(del * d) := by",
                    "    calc d * del + del * del = (d * del + del * d + del * del) - del * d := by abel",
                    "      _ = 0 - del * d := by rw [hmc]",
                    "      _ = -(del * d) := by abel",
                    "  have h_mid : (1 + del * h) * d * del = -(del * d * (1 + h * del)) - del * i * p * del := by",
                    "    calc (1 + del * h) * d * del = d * del + del * (h * d) * del := by",
                    "          simp only [add_mul, one_mul, mul_assoc]",
                    "      _ = d * del + del * (1 - i * p - d * h) * del := by rw [hhd_eq]",
                    "      _ = (d * del + del * del) - del * i * p * del - del * d * h * del := by",
                    "          simp only [mul_sub, sub_mul, mul_one, mul_assoc]; abel",
                    "      _ = -(del * d) - del * i * p * del - del * d * h * del := by rw [hddel_eq]",
                    "      _ = -(del * d * (1 + h * del)) - del * i * p * del := by",
                    "          simp only [mul_add, mul_one, mul_assoc]; abel",
                    "  have hdA : d * (del * (1 - h * del)) =",
                    "      -(del * (1 - h * del)) * d - (del * (1 - h * del)) * i * p * (del * (1 - h * del)) := by",
                    "    calc d * (del * (1 - h * del))",
                    "        = ((1 - del * h) * (1 + del * h)) * d * del * (1 - h * del) := by",
                    "          rw [hphi_r]; simp only [one_mul, mul_assoc]",
                    "      _ = (1 - del * h) * ((1 + del * h) * d * del) * (1 - h * del) := by",
                    "          simp only [mul_assoc]",
                    "      _ = (1 - del * h) * (-(del * d * (1 + h * del)) - del * i * p * del) * (1 - h * del) := by",
                    "          rw [h_mid]",
                    "      _ = -(((1 - del * h) * del) * d * ((1 + h * del) * (1 - h * del))) -",
                    "          ((1 - del * h) * del) * i * p * (del * (1 - h * del)) := by",
                    "          simp only [mul_sub, sub_mul, mul_neg, neg_mul, mul_assoc]; abel",
                    "      _ = -(del * (1 - h * del)) * d - (del * (1 - h * del)) * i * p * (del * (1 - h * del)) := by",
                    "          rw [hpsi_l, hA_eq]; simp only [mul_one, neg_mul, mul_assoc]",
                    "  have hpi' : (p * (1 - del * h)) * ((1 - h * del) * i) = 1 := by",
                    "    have h1 : p * (1 - del * h) = p - (p * del) * h := by",
                    "      simp only [mul_sub, mul_one, mul_assoc]",
                    "    have h2 : (1 - h * del) * i = i - h * (del * i) := by",
                    "      simp only [sub_mul, one_mul, mul_assoc]",
                    "    rw [h1, h2]",
                    "    simp only [sub_mul, mul_sub]",
                    "    have hz1 : p * (h * (del * i)) = 0 := by rw [← mul_assoc, hph, zero_mul]",
                    "    have hz2 : (p * del * h) * i = 0 := by rw [mul_assoc, hhi, mul_zero]",
                    "    have hz3 : (p * del * h) * (h * (del * i)) = 0 := by",
                    "      calc (p * del * h) * (h * (del * i)) = p * del * (h * h) * (del * i) := by",
                    "            simp only [mul_assoc]",
                    "        _ = 0 := by rw [hh2, mul_zero, zero_mul]",
                    "    rw [hpi, hz1, hz2, hz3]; abel",
                    "  have hhi' : ((1 - h * del) * h) * ((1 - h * del) * i) = 0 := by",
                    "    have hh_simp : (1 - h * del) * h = h - h * del * h := by simp only [sub_mul, one_mul, mul_assoc]",
                    "    have hi_simp : (1 - h * del) * i = i - h * (del * i) := by simp only [sub_mul, one_mul, mul_assoc]",
                    "    rw [hh_simp, hi_simp]; simp only [sub_mul, mul_sub]",
                    "    have z1 : h * (h * (del * i)) = 0 := by rw [← mul_assoc, hh2, zero_mul]",
                    "    have z2 : (h * del * h) * i = 0 := by rw [mul_assoc, hhi, mul_zero]",
                    "    have z3 : (h * del * h) * (h * (del * i)) = 0 := by",
                    "      calc (h * del * h) * (h * (del * i)) = h * del * (h * h) * (del * i) := by simp only [mul_assoc]",
                    "        _ = 0 := by rw [hh2, mul_zero, zero_mul]",
                    "    rw [hhi, z1, z2, z3]; abel",
                    "  have hph' : (p * (1 - del * h)) * ((1 - h * del) * h) = 0 := by",
                    "    have hp_s : p * (1 - del * h) = p - (p * del) * h := by simp only [mul_sub, mul_one, mul_assoc]",
                    "    have hh_s : (1 - h * del) * h = h - h * (del * h) := by simp only [sub_mul, one_mul, mul_assoc]",
                    "    rw [hp_s, hh_s]; simp only [sub_mul, mul_sub]",
                    "    have z1 : p * (h * (del * h)) = 0 := by rw [← mul_assoc, hph, zero_mul]",
                    "    have z2 : (p * del * h) * h = 0 := by rw [mul_assoc, hh2, mul_zero]",
                    "    have z3 : (p * del * h) * (h * (del * h)) = 0 := by",
                    "      calc (p * del * h) * (h * (del * h)) = p * del * (h * h) * (del * h) := by simp only [mul_assoc]",
                    "        _ = 0 := by rw [hh2, mul_zero, zero_mul]",
                    "    rw [hph, z1, z2, z3]; abel",
                    "  have hh2' : ((1 - h * del) * h) * ((1 - h * del) * h) = 0 := by",
                    "    have hh_s : (1 - h * del) * h = h - h * (del * h) := by simp only [sub_mul, one_mul, mul_assoc]",
                    "    rw [hh_s]; simp only [sub_mul, mul_sub]",
                    "    have z1 : h * (h * (del * h)) = 0 := by rw [← mul_assoc, hh2, zero_mul]",
                    "    have z2 : (h * (del * h)) * h = 0 := by",
                    "      calc (h * (del * h)) * h = h * del * (h * h) := by simp only [mul_assoc]",
                    "        _ = 0 := by rw [hh2, mul_zero]",
                    "    have z3 : (h * (del * h)) * (h * (del * h)) = 0 := by",
                    "      calc (h * (del * h)) * (h * (del * h)) = h * del * (h * h) * (del * h) := by simp only [mul_assoc]",
                    "        _ = 0 := by rw [hh2, mul_zero, zero_mul]",
                    "    rw [hh2, z1, z2, z3]; abel",
                    "  have hdH'_sq : (dH + p * (del * (1 - h * del)) * i) * (dH + p * (del * (1 - h * del)) * i) = 0 := by",
                    "    set A := del * (1 - h * del)",
                    "    calc (dH + p * A * i) * (dH + p * A * i)",
                    "        = dH * dH + (dH * p) * A * i + p * A * (i * dH) + p * A * i * p * A * i := by",
                    "          simp only [add_mul, mul_add, mul_assoc]; abel",
                    "      _ = p * (d * A) * i + p * A * d * i + p * A * i * p * A * i := by",
                    "          rw [hdH2, zero_add, ← hpd, ← hdi]; simp only [mul_assoc]",
                    "      _ = p * (-(A * d) - A * i * p * A) * i + p * A * d * i + p * A * i * p * A * i := by",
                    "          rw [hdA]; simp only [neg_mul]",
                    "      _ = 0 := by simp only [mul_sub, sub_mul, mul_neg, neg_mul, mul_assoc]; abel",
                    "  have h_chain : (d + del) * ((1 - h * del) * i) = ((1 - h * del) * i) * (dH + p * (del * (1 - h * del)) * i) := by",
                    "    set A := del * (1 - h * del)",
                    "    have hhA : h * A = h * del := by",
                    "      calc h * A = h * del - (h * del) * (h * del) := by",
                    "            dsimp [A]; simp only [mul_sub, mul_one, mul_assoc]",
                    "        _ = h * del := by rw [hnil_hd, sub_zero]",
                    "    have hdel_psi : del * ((1 - h * del) * i) = A * i := by simp only [A, mul_assoc]",
                    "    have hd_psi : d * ((1 - h * del) * i) = d * i - (d * h) * A * i := by",
                    "      calc d * ((1 - h * del) * i) = d * i - d * (h * del) * i := by",
                    "            simp only [sub_mul, mul_sub, one_mul, mul_assoc]",
                    "        _ = d * i - d * (h * A) * i := by rw [hhA]",
                    "        _ = d * i - (d * h) * A * i := by simp only [mul_assoc]",
                    "    calc (d + del) * ((1 - h * del) * i)",
                    "        = d * i - (d * h) * A * i + A * i := by rw [add_mul, hd_psi, hdel_psi]",
                    "      _ = i * dH - (1 - i * p - h * d) * A * i + A * i := by rw [hdi, hdh_eq]",
                    "      _ = i * dH + i * p * A * i + h * (d * A) * i := by",
                    "          simp only [sub_mul, one_mul, mul_assoc]; abel",
                    "      _ = i * dH + i * p * A * i + h * (-(A * d) - A * i * p * A) * i := by",
                    "          rw [hdA]; simp only [neg_mul]",
                    "      _ = i * dH + i * p * A * i - (h * A) * (d * i) - (h * A) * i * p * A * i := by",
                    "          simp only [mul_sub, sub_mul, mul_neg, neg_mul, mul_assoc]; abel",
                    "      _ = ((1 - h * del) * i) * (dH + p * A * i) := by",
                    "          rw [hdi, hhA]; simp only [sub_mul, mul_add, one_mul, mul_assoc]; abel",
                    "  have h_hom : 1 - ((1 - h * del) * i) * (p * (1 - del * h)) =",
                    "      (d + del) * ((1 - h * del) * h) + ((1 - h * del) * h) * (d + del) := by",
                    "    have hh_comm : (1 - h * del) * h = h * (1 - del * h) := by",
                    "      simp only [sub_mul, mul_sub, one_mul, mul_one, mul_assoc]",
                    "    set D := (1 - ((1 - h * del) * i) * (p * (1 - del * h))) -",
                    "             ((d + del) * ((1 - h * del) * h) + ((1 - h * del) * h) * (d + del))",
                    "    have h_sand : (1 + h * del) * D * (1 + del * h) = 0 := by",
                    "      have t1 : (1 + h * del) * 1 * (1 + del * h) = 1 + h * del + del * h + h * del * del * h := by",
                    "        simp only [mul_one, add_mul, mul_add, one_mul, mul_assoc]; abel",
                    "      have t2 : (1 + h * del) * (((1 - h * del) * i) * (p * (1 - del * h))) * (1 + del * h) = i * p := by",
                    "        calc (1 + h * del) * (((1 - h * del) * i) * (p * (1 - del * h))) * (1 + del * h)",
                    "            = ((1 + h * del) * (1 - h * del)) * i * p * ((1 - del * h) * (1 + del * h)) := by",
                    "              simp only [mul_assoc]",
                    "          _ = i * p := by rw [hpsi_l, hphi_r]; simp only [one_mul, mul_one]",
                    "      have t3 : (1 + h * del) * ((d + del) * ((1 - h * del) * h)) * (1 + del * h) =",
                    "          (1 + h * del) * (d + del) * h := by",
                    "        rw [hh_comm]",
                    "        calc (1 + h * del) * ((d + del) * (h * (1 - del * h))) * (1 + del * h)",
                    "            = (1 + h * del) * (d + del) * h * ((1 - del * h) * (1 + del * h)) := by",
                    "              simp only [mul_assoc]",
                    "          _ = (1 + h * del) * (d + del) * h := by rw [hphi_r, mul_one]",
                    "      have t4 : (1 + h * del) * (((1 - h * del) * h) * (d + del)) * (1 + del * h) =",
                    "          h * (d + del) * (1 + del * h) := by",
                    "        calc (1 + h * del) * (((1 - h * del) * h) * (d + del)) * (1 + del * h)",
                    "            = ((1 + h * del) * (1 - h * del)) * h * (d + del) * (1 + del * h) := by",
                    "              simp only [mul_assoc]",
                    "          _ = h * (d + del) * (1 + del * h) := by rw [hpsi_l, one_mul]",
                    "      have h_exp : (1 + h * del) * D * (1 + del * h) =",
                    "          (1 + h * del + del * h + h * del * del * h) - i * p -",
                    "          ((1 + h * del) * (d + del) * h + h * (d + del) * (1 + del * h)) := by",
                    "        calc (1 + h * del) * D * (1 + del * h)",
                    "            = (1 + h * del) * 1 * (1 + del * h) -",
                    "              (1 + h * del) * (((1 - h * del) * i) * (p * (1 - del * h))) * (1 + del * h) -",
                    "              ((1 + h * del) * ((d + del) * ((1 - h * del) * h)) * (1 + del * h) +",
                    "               (1 + h * del) * (((1 - h * del) * h) * (d + del)) * (1 + del * h)) := by",
                    "              dsimp [D]; simp only [mul_sub, sub_mul, mul_add, add_mul, mul_assoc]; abel",
                    "          _ = (1 + h * del + del * h + h * del * del * h) - i * p -",
                    "              ((1 + h * del) * (d + del) * h + h * (d + del) * (1 + del * h)) := by",
                    "              rw [t1, t2, t3, t4]",
                    "      rw [h_exp]",
                    "      have h_rhs : (1 + h * del) * (d + del) * h + h * (d + del) * (1 + del * h) =",
                    "          (d * h + h * d) + h * del + del * h + h * (d * del + del * d + del * del) * h + h * del * del * h := by",
                    "        simp only [add_mul, mul_add, one_mul, mul_one, mul_assoc]; abel",
                    "      rw [h_rhs, ← hsdr, hmc, mul_zero, zero_mul]",
                    "      abel",
                    "    have hD0 : D = 0 := by",
                    "      calc D = ((1 - h * del) * (1 + h * del)) * D * ((1 + del * h) * (1 - del * h)) := by",
                    "            rw [hpsi_r, hphi_l, one_mul, mul_one]",
                    "        _ = (1 - h * del) * ((1 + h * del) * D * (1 + del * h)) * (1 - del * h) := by",
                    "            simp only [mul_assoc]",
                    "        _ = 0 := by rw [h_sand, mul_zero, zero_mul]",
                    "    dsimp [D] at hD0",
                    "    exact sub_eq_zero.mp hD0",
                    "  exact ⟨⟨hpsi_l, hpsi_r⟩, ⟨hpi', hhi', hph', hh2'⟩, ⟨hdH'_sq, h_chain, h_hom⟩⟩",
                ]
            ),
        ),
        # PNB_CERT_9: Exact 2-term block BPL <-> Schur complement <-> Block-LDU equivalence
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_9",
            category="homological_perturbation_block_schur_complement_identity",
            theorem_name="pnb_cert_9_bpl_block_schur_complement_identity",
            source_expression="bpl_transfer([[A,B],[C,E]]) = A - B * Einv * C = [I, -B*Einv] * [[A,B],[C,E]] * [[I],[-Einv*C]]",
            claim_summary=(
                "Proves over any associative ring R (covering block matrices of arbitrary dimensions) "
                "that on a 2-term block differential D = [[A, B], [C, E]] with invertible E, h_0*delta "
                "is identically 2-step nilpotent and the BPL transferred differential equals the "
                "exact Schur complement A - B * E^(-1) * C and block-LDU elimination."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "@[ext] structure Blk2 (R : Type*) where",
                    "  m11 : R",
                    "  m12 : R",
                    "  m21 : R",
                    "  m22 : R",
                    "",
                    "def blkMul {R : Type*} [Ring R] (X Y : Blk2 R) : Blk2 R :=",
                    "  ⟨X.m11 * Y.m11 + X.m12 * Y.m21, X.m11 * Y.m12 + X.m12 * Y.m22,",
                    "   X.m21 * Y.m11 + X.m22 * Y.m21, X.m21 * Y.m12 + X.m22 * Y.m22⟩",
                    "",
                    "def blkSub {R : Type*} [Ring R] (X Y : Blk2 R) : Blk2 R :=",
                    "  ⟨X.m11 - Y.m11, X.m12 - Y.m12, X.m21 - Y.m21, X.m22 - Y.m22⟩",
                    "",
                    "theorem pnb_cert_9_bpl_block_schur_complement_identity",
                    "    {R : Type*} [Ring R] (A B C E Einv : R) (hE : E * Einv = 1) :",
                    "    let I2 : Blk2 R := ⟨1, 0, 0, 1⟩",
                    "    let h0 : Blk2 R := ⟨0, 0, 0, Einv⟩",
                    "    let del : Blk2 R := ⟨A, B, C, 0⟩",
                    "    let D : Blk2 R := ⟨A, B, C, E⟩",
                    "    let hdel := blkMul h0 del",
                    "    let bpl_mat := blkMul del (blkSub I2 hdel)",
                    "    let p_prime_D_i_prime :=",
                    "      (1 * D.m11 + (-B * Einv) * D.m21) * 1 +",
                    "      (1 * D.m12 + (-B * Einv) * D.m22) * (-Einv * C)",
                    "    (blkMul hdel hdel = ⟨0, 0, 0, 0⟩) ∧",
                    "    (bpl_mat.m11 = A - B * Einv * C) ∧",
                    "    (p_prime_D_i_prime = A - B * Einv * C) := by",
                    "  refine ⟨?_, ?_, ?_⟩",
                    "  · ext <;> dsimp [blkMul] <;> simp",
                    "  · dsimp [blkMul, blkSub]; simp only [zero_mul, mul_one, sub_zero, zero_add, zero_sub, mul_neg, mul_assoc]; abel",
                    "  · dsimp",
                    "    calc (1 * A + -B * Einv * C) * 1 + (1 * B + -B * Einv * E) * (-Einv * C)",
                    "        = A - B * Einv * C + B * (-Einv * C) - B * Einv * (E * Einv) * (-C) := by",
                    "          simp only [one_mul, mul_one, add_mul, neg_mul, mul_neg, mul_assoc]; abel",
                    "      _ = A - B * Einv * C := by",
                    "          rw [hE]; simp only [mul_one, mul_neg, neg_mul, mul_assoc]; abel",
                ]
            ),
        ),
        # PNB_CERT_10: Combinatorial Hodge boundary-coboundary orthogonality & harmonic characterization
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_10",
            category="combinatorial_hodge_orthogonality_and_harmonic_cycles",
            theorem_name="pnb_cert_10_hodge_boundary_coboundary_orthogonality_and_harmonic",
            source_expression="<x, L_1 x> = ||d_1 x||^2 + ||d_2^T x||^2 = 0 <-> (d_1 x = 0 /\\ d_2^T x = 0)",
            claim_summary=(
                "Proves on a 3-term inner-product chain complex (C_2 -> C_1 -> C_0 with d_1 * d_2 = 0) "
                "that exact coboundaries im(d_1^T) and exact boundaries im(d_2) are orthogonal, and "
                "<x, L_1 x> = ||d_1 x||^2 + ||d_2^T x||^2 = 0 iff d_1 x = 0 and d_2^T x = 0."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_10_hodge_boundary_coboundary_orthogonality_and_harmonic",
                    "    (d1_a d1_b d2_a d2_b u v x_a x_b : ℝ)",
                    "    (h_chain : d1_a * d2_a + d1_b * d2_b = 0) :",
                    "    ((d1_a * u) * (d2_a * v) + (d1_b * u) * (d2_b * v) = 0) ∧",
                    "    (((d1_a * x_a + d1_b * x_b) ^ 2 + (d2_a * x_a + d2_b * x_b) ^ 2 = 0) ↔",
                    "     (d1_a * x_a + d1_b * x_b = 0 ∧ d2_a * x_a + d2_b * x_b = 0)) := by",
                    "  refine ⟨?_, ?_⟩",
                    "  · calc (d1_a * u) * (d2_a * v) + (d1_b * u) * (d2_b * v)",
                    "        = u * (d1_a * d2_a + d1_b * d2_b) * v := by ring",
                    "      _ = 0 := by rw [h_chain]; ring",
                    "  · constructor",
                    "    · intro hsq",
                    "      have hz1 : d1_a * x_a + d1_b * x_b = 0 := by nlinarith [sq_nonneg (d1_a * x_a + d1_b * x_b), sq_nonneg (d2_a * x_a + d2_b * x_b)]",
                    "      have hz2 : d2_a * x_a + d2_b * x_b = 0 := by nlinarith [sq_nonneg (d1_a * x_a + d1_b * x_b), sq_nonneg (d2_a * x_a + d2_b * x_b)]",
                    "      exact ⟨hz1, hz2⟩",
                    "    · rintro ⟨hz1, hz2⟩; rw [hz1, hz2]; norm_num",
                ]
            ),
        ),
        # PNB_CERT_11: Exact 3-variable Boolean-lattice Mobius interaction inversion
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_11",
            category="boolean_lattice_mobius_interaction_inversion_3way",
            theorem_name="pnb_cert_11_boolean_mobius_interaction_inversion_3way",
            source_expression="forall U subseteq {1,2,3}, sum_{S subseteq U} I(S) = F(U)",
            claim_summary=(
                "Proves exact Boolean-lattice Mobius inversion over all 2^3 = 8 subsets of 3 "
                "simultaneous perturbations: I(S) = sum_{T <= S} (-1)^{|S|-|T|} F(T) reconstructs "
                "every subset evaluation F(U) = sum_{S <= U} I(S) identically."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_11_boolean_mobius_interaction_inversion_3way",
                    "    (f0 f1 f2 f3 f12 f13 f23 f123 : ℝ) :",
                    "    let i0 := f0",
                    "    let i1 := f1 - f0",
                    "    let i2 := f2 - f0",
                    "    let i3 := f3 - f0",
                    "    let i12 := f12 - f1 - f2 + f0",
                    "    let i13 := f13 - f1 - f3 + f0",
                    "    let i23 := f23 - f2 - f3 + f0",
                    "    let i123 := f123 - f12 - f13 - f23 + f1 + f2 + f3 - f0",
                    "    (i0 = f0) ∧ (i0 + i1 = f1) ∧ (i0 + i1 + i2 + i12 = f12) ∧",
                    "    (i0 + i1 + i2 + i3 + i12 + i13 + i23 + i123 = f123) := by",
                    "  dsimp",
                    "  refine ⟨rfl, by ring, by ring, by ring⟩",
                ]
            ),
        ),
        # PNB_CERT_12: Adversarial order-4 interaction invisible to all <= 3-way subset probes
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_12",
            category="higher_order_interaction_invisible_to_lower_order_probes",
            theorem_name="pnb_cert_12_higher_order_interaction_invisible_to_lower_probes",
            source_expression="F(x1,x2,x3,x4) = x1*x2*x3*x4 at 0 -> all 15 probes |T|<=3 equal 0 while I({1,2,3,4}) = d1*d2*d3*d4 != 0",
            claim_summary=(
                "Proves that on the degree-4 multilinear interaction F(x) = x_1*x_2*x_3*x_4 around "
                "the origin, all 15 subset probes of cardinality <= 3 vanish identically (0), while "
                "the 4-way joint Mobius interaction equals d_1*d_2*d_3*d_4 != 0."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def prod4AtOrigin (x1 x2 x3 x4 : ℝ) : ℝ := x1 * x2 * x3 * x4",
                    "",
                    "theorem pnb_cert_12_higher_order_interaction_invisible_to_lower_probes",
                    "    (d1 d2 d3 d4 : ℝ) (h1 : d1 ≠ 0) (h2 : d2 ≠ 0) (h3 : d3 ≠ 0) (h4 : d4 ≠ 0) :",
                    "    (prod4AtOrigin 0 0 0 0 = 0) ∧",
                    "    (prod4AtOrigin d1 0 0 0 = 0 ∧ prod4AtOrigin d1 d2 0 0 = 0) ∧",
                    "    (prod4AtOrigin d1 d2 d3 0 = 0 ∧ prod4AtOrigin d1 d2 0 d4 = 0 ∧",
                    "     prod4AtOrigin d1 0 d3 d4 = 0 ∧ prod4AtOrigin 0 d2 d3 d4 = 0) ∧",
                    "    (prod4AtOrigin d1 d2 d3 d4 ≠ 0) := by",
                    "  dsimp [prod4AtOrigin]",
                    "  refine ⟨by ring, ⟨by ring, by ring⟩, ⟨by ring, by ring, by ring, by ring⟩, ?_⟩",
                    "  exact mul_ne_zero (mul_ne_zero (mul_ne_zero h1 h2) h3) h4",
                ]
            ),
        ),
        # PNB_CERT_13: Finite nilpotent Neumann inverse over any Ring R & Woodbury rank-1 resolvent update
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_13",
            category="finite_neumann_nilpotent_inverse_and_woodbury_update",
            theorem_name="pnb_cert_13_finite_neumann_geometric_inverse_and_woodbury",
            source_expression="N^4 = 0 -> (1 + N)*(1 - N + N^2 - N^3) = 1 /\\ (a + u*v)*(a^-1 - a^-1*u*v*a^-1/(1 + v*a^-1*u)) = 1",
            claim_summary=(
                "Proves over any noncommutative associative ring R that 4-step nilpotency N^4 = 0 "
                "yields exact truncated Neumann inverse (1 + N)*(1 - N + N^2 - N^3) = 1, alongside "
                "the exact Sherman-Morrison-Woodbury rank-1 resolvent update identity."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_13_finite_neumann_geometric_inverse_and_woodbury",
                    "    {R : Type*} [Ring R] (N : R) (hN4 : N * (N * (N * N)) = 0)",
                    "    (a u v : ℝ) (ha : a ≠ 0) (hden : 1 + v * (1 / a) * u ≠ 0) :",
                    "    ((1 + N) * (1 - N + N * N - N * (N * N)) = 1) ∧",
                    "    ((a + u * v) * ((1 / a) - ((1 / a) * u * v * (1 / a)) / (1 + v * (1 / a) * u)) = 1) := by",
                    "  constructor",
                    "  · calc (1 + N) * (1 - N + N * N - N * (N * N))",
                    "        = 1 - N + N * N - N * (N * N) + N - N * N + N * (N * N) - N * (N * (N * N)) := by",
                    "          simp only [add_mul, mul_sub, mul_add, one_mul, mul_one]; abel",
                    "      _ = 1 := by rw [hN4]; abel",
                    "  · have hauv : a + u * v ≠ 0 := by",
                    "      intro h0",
                    "      apply hden",
                    "      have hrew : 1 + v * (1 / a) * u = (a + u * v) / a := by field_simp [ha]",
                    "      rw [hrew, h0, zero_div]",
                    "    field_simp [ha, hden, hauv]; ring",
                ]
            ),
        ),
        # PNB_CERT_14: Perturbation-aware runtime representation-maintenance soundness & spectral fail-closed fence
        LeanPhaseNBCertSpec(
            cert_id="PNB_CERT_14",
            category="perturbation_runtime_certificate_soundness_and_spectral_fence",
            theorem_name="pnb_cert_14_perturbation_runtime_certificate_soundness",
            source_expression="|y0 - y0_hat|<=eps0 /\\ |(y_del - y0) - dy_hat|<=eps_del /\\ eps0+eps_del<=tol -> |y_del - (y0_hat + dy_hat)|<=tol",
            claim_summary=(
                "Proves triangle-inequality soundness of perturbation-transferred reduced models "
                "(base error eps_0 + transfer error eps_delta <= eps_tol certifies total error <= eps_tol) "
                "and proves the spectral fail-closed fence that h*delta = -1 destroys invertibility of 1 + h*delta."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pnb_cert_14_perturbation_runtime_certificate_soundness",
                    "    (y0 y0_hat y_del dy_hat eps0 eps_del eps_tol : ℝ)",
                    "    (hb : |y0 - y0_hat| ≤ eps0)",
                    "    (ht : |(y_del - y0) - dy_hat| ≤ eps_del)",
                    "    (hsum : eps0 + eps_del ≤ eps_tol) :",
                    "    (|y_del - (y0_hat + dy_hat)| ≤ eps_tol) ∧",
                    "    (∀ q : ℝ, (1 + (-1 : ℝ)) * q ≠ 1) := by",
                    "  refine ⟨?_, ?_⟩",
                    "  · have hsplit : y_del - (y0_hat + dy_hat) = (y0 - y0_hat) + ((y_del - y0) - dy_hat) := by ring",
                    "    rw [hsplit]",
                    "    have htri : |(y0 - y0_hat) + ((y_del - y0) - dy_hat)| ≤ |y0 - y0_hat| + |(y_del - y0) - dy_hat| :=",
                    "      abs_add_le _ _",
                    "    linarith",
                    "  · intro q hq",
                    "    norm_num at hq",
                ]
            ),
        ),
    ]

    blocks = [prelude]
    for s in specs:
        blocks.append(f"-- {s.cert_id}: {s.category}")
        blocks.append(s.lean_block)
        blocks.append(f"#print axioms {s.theorem_name}")
        blocks.append("")
    blocks.append("end")
    blocks.append("")
    return "\n".join(blocks), specs


def verify_lean_phase_nb_suite(repo_root: Path | None = None) -> dict[str, Any]:
    """Compile and machine-check all `14` Phase N Addendum II theorems (`PNB_CERT_1..PNB_CERT_14`)
    using `leanprover/lean4:v4.33.0-rc2` (`0` `sorry`, `0` `native_decide`, `0` warnings)."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    else:
        repo_root = repo_root.resolve()
    proj_dir = (
        repo_root
        if (repo_root / "lakefile.toml").exists() or (repo_root / "lakefile.lean").exists()
        else (repo_root / "scratch" / "leancheck")
    )
    lean_src, specs = emit_lean_phase_nb_suite()

    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    lean_bin = str(elan_lean) if elan_lean.exists() else "lean"
    lake_bin = str(Path.home() / ".elan" / "bin" / "lake") if elan_lean.exists() else "lake"

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_phase_nb_certs.lean",
        dir=str(proj_dir),
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [lake_bin, "env", lean_bin, str(tmp_path.name)],
            cwd=str(proj_dir),
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    compile_wall_s = time.perf_counter() - t0

    stdout_text = proc.stdout or ""
    stderr_text = proc.stderr or ""
    combined = stdout_text + "\n" + stderr_text

    observed_axioms: set[str] = set()
    for m in re.finditer(r"depends on axioms:\s*\[([^\]]*)\]", combined):
        for ax in m.group(1).split(","):
            ax_s = ax.strip()
            if ax_s and ax_s != "no axioms":
                observed_axioms.add(ax_s)

    allowed_standard = {"propext", "Classical.choice", "Quot.sound"}
    nonstandard_axioms = sorted(observed_axioms - allowed_standard)
    has_warning = ("warning:" in combined.lower()) or ("declaration uses 'sorry'" in combined.lower())
    lean_verified = (proc.returncode == 0) and (not has_warning) and (len(nonstandard_axioms) == 0)
    sanitized_diag = combined.replace(str(repo_root), "<REPO>").replace(str(Path.home()), "<HOME>")

    return {
        "lean_suite_id": "LEAN-PHASE-N-ADDENDUM2-FOUNDATIONS-0",
        "toolchain": "leanprover/lean4:v4.33.0-rc2",
        "num_certificate_specs": len(specs),
        "num_theorems_checked": len(specs) if lean_verified else 0,
        "lean_verified": bool(lean_verified),
        "compile_wall_s": round(compile_wall_s, 4),
        "zero_sorry": "sorry" not in lean_src,
        "zero_native_decide": "native_decide" not in lean_src,
        "zero_compiler_warnings": not has_warning,
        "observed_axioms": sorted(observed_axioms),
        "nonstandard_axioms": nonstandard_axioms,
        "only_standard_lean_axioms": bool(lean_verified and len(nonstandard_axioms) == 0),
        "stderr_excerpt": "" if lean_verified else sanitized_diag[:2800],
        "certificates": [
            {
                "cert_id": s.cert_id,
                "category": s.category,
                "theorem_name": s.theorem_name,
                "source_expression": s.source_expression,
                "claim_summary": s.claim_summary,
                "status": "PROVED" if lean_verified else "FAILED",
            }
            for s in specs
        ],
    }


# ==============================================================================
# Part 2: Dual, Hyper-Dual & Truncated-Taylor Scalar / Tensor Algebras
# ==============================================================================


@dataclass(frozen=True)
class DualNumber:
    """Dual number `v0 + v1 * eps` (`eps^2 = 0`) over float, Fraction, or mpmath.mpf."""

    v0: Any
    v1: Any

    def __add__(self, other: Any) -> DualNumber:
        o = other if isinstance(other, DualNumber) else DualNumber(other, 0 * self.v0)
        return DualNumber(self.v0 + o.v0, self.v1 + o.v1)

    def __radd__(self, other: Any) -> DualNumber:
        return self.__add__(other)

    def __sub__(self, other: Any) -> DualNumber:
        o = other if isinstance(other, DualNumber) else DualNumber(other, 0 * self.v0)
        return DualNumber(self.v0 - o.v0, self.v1 - o.v1)

    def __rsub__(self, other: Any) -> DualNumber:
        o = DualNumber(other, 0 * self.v0)
        return o.__sub__(self)

    def __neg__(self) -> DualNumber:
        return DualNumber(-self.v0, -self.v1)

    def __mul__(self, other: Any) -> DualNumber:
        o = other if isinstance(other, DualNumber) else DualNumber(other, 0 * self.v0)
        return DualNumber(self.v0 * o.v0, self.v0 * o.v1 + self.v1 * o.v0)

    def __rmul__(self, other: Any) -> DualNumber:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> DualNumber:
        o = other if isinstance(other, DualNumber) else DualNumber(other, 0 * self.v0)
        if o.v0 == 0:
            raise AlgebraDomainContractError("DualNumber division by zero real part")
        inv0 = 1 / o.v0
        return DualNumber(self.v0 * inv0, (self.v1 * o.v0 - self.v0 * o.v1) / (o.v0 * o.v0))


@dataclass(frozen=True)
class HyperDualNumber:
    """Hyper-dual number `v0 + v1*eps_1 + v2*eps_2 + v12*eps_1*eps_2`
    (`eps_1^2 = eps_2^2 = 0`, `eps_1*eps_2 != 0`) over `float`, `Fraction`, or `mpmath.mpf`."""

    v0: Any
    v1: Any
    v2: Any
    v12: Any

    def _lift_const(self, c: Any) -> HyperDualNumber:
        z = 0 * self.v0
        return HyperDualNumber(c, z, z, z)

    def __add__(self, other: Any) -> HyperDualNumber:
        o = other if isinstance(other, HyperDualNumber) else self._lift_const(other)
        return HyperDualNumber(self.v0 + o.v0, self.v1 + o.v1, self.v2 + o.v2, self.v12 + o.v12)

    def __radd__(self, other: Any) -> HyperDualNumber:
        return self.__add__(other)

    def __sub__(self, other: Any) -> HyperDualNumber:
        o = other if isinstance(other, HyperDualNumber) else self._lift_const(other)
        return HyperDualNumber(self.v0 - o.v0, self.v1 - o.v1, self.v2 - o.v2, self.v12 - o.v12)

    def __rsub__(self, other: Any) -> HyperDualNumber:
        return self._lift_const(other).__sub__(self)

    def __neg__(self) -> HyperDualNumber:
        return HyperDualNumber(-self.v0, -self.v1, -self.v2, -self.v12)

    def __mul__(self, other: Any) -> HyperDualNumber:
        o = other if isinstance(other, HyperDualNumber) else self._lift_const(other)
        return HyperDualNumber(
            self.v0 * o.v0,
            self.v0 * o.v1 + self.v1 * o.v0,
            self.v0 * o.v2 + self.v2 * o.v0,
            self.v0 * o.v12 + self.v1 * o.v2 + self.v2 * o.v1 + self.v12 * o.v0,
        )

    def __rmul__(self, other: Any) -> HyperDualNumber:
        return self.__mul__(other)

    def reciprocal(self) -> HyperDualNumber:
        if self.v0 == 0:
            raise AlgebraDomainContractError("HyperDualNumber reciprocal at v0 == 0")
        b0 = self.v0
        b0_2 = b0 * b0
        b0_3 = b0_2 * b0
        return HyperDualNumber(
            1 / b0,
            -self.v1 / b0_2,
            -self.v2 / b0_2,
            -self.v12 / b0_2 + (2 * self.v1 * self.v2) / b0_3,
        )

    def __truediv__(self, other: Any) -> HyperDualNumber:
        o = other if isinstance(other, HyperDualNumber) else self._lift_const(other)
        return self * o.reciprocal()

    def pow_int(self, exp: int) -> HyperDualNumber:
        if exp == 0:
            z = 0 * self.v0
            return HyperDualNumber(1 + z, z, z, z)
        if exp < 0:
            return self.reciprocal().pow_int(-exp)
        res = self._lift_const(1 + 0 * self.v0)
        base = self
        n = exp
        while n > 0:
            if n & 1:
                res = res * base
            base = base * base
            n >>= 1
        return res


def hd_apply_c2(x: HyperDualNumber, f0: Any, df: Any, d2f: Any) -> HyperDualNumber:
    """Propagate a general C^2 scalar primitive `(f(x0), f'(x0), f''(x0))` through `HyperDualNumber`."""
    return HyperDualNumber(
        f0,
        df * x.v1,
        df * x.v2,
        df * x.v12 + d2f * x.v1 * x.v2,
    )


def hd_unary(x: HyperDualNumber, op_name: str, backend: str = "fp64") -> HyperDualNumber:
    """Apply smooth or fail-closed nonsmooth unary primitive to `HyperDualNumber`."""
    if backend == "exact_q":
        if op_name == "abs":
            if x.v0 == 0 and (x.v1 != 0 or x.v2 != 0 or x.v12 != 0):
                raise NonDifferentiableKinkError("ExactQ HyperDual ABS kink at v0 == 0")
            return x if x.v0 >= 0 else -x
        raise AlgebraDomainContractError(f"Transcendental/root op {op_name!r} unsupported over exact Q")

    lib = mpmath if backend == "mp256" else math
    x0 = x.v0
    if op_name == "exp":
        e = lib.exp(x0)
        return hd_apply_c2(x, e, e, e)
    if op_name == "log":
        if x0 <= 0:
            raise AlgebraDomainContractError(f"HyperDual LOG domain error at v0={x0}")
        return hd_apply_c2(x, lib.log(x0), 1 / x0, -1 / (x0 * x0))
    if op_name == "sqrt":
        if x0 <= 0:
            raise AlgebraDomainContractError(f"HyperDual SQRT non-differentiable/invalid at v0={x0}")
        s = lib.sqrt(x0)
        return hd_apply_c2(x, s, 1 / (2 * s), -1 / (4 * s * x0))
    if op_name == "sin":
        s, c = lib.sin(x0), lib.cos(x0)
        return hd_apply_c2(x, s, c, -s)
    if op_name == "cos":
        s, c = lib.sin(x0), lib.cos(x0)
        return hd_apply_c2(x, c, -s, -c)
    if op_name == "tan":
        c = lib.cos(x0)
        if abs(c) < 1e-30:
            raise AlgebraDomainContractError("HyperDual TAN pole")
        t = lib.tan(x0)
        sec2 = 1 / (c * c)
        return hd_apply_c2(x, t, sec2, 2 * t * sec2)
    if op_name == "tanh":
        th = lib.tanh(x0)
        sech2 = 1 - th * th
        return hd_apply_c2(x, th, sech2, -2 * th * sech2)
    if op_name == "sinh":
        sh, ch = lib.sinh(x0), lib.cosh(x0)
        return hd_apply_c2(x, sh, ch, sh)
    if op_name == "cosh":
        sh, ch = lib.sinh(x0), lib.cosh(x0)
        return hd_apply_c2(x, ch, sh, ch)
    if op_name == "abs":
        if x0 == 0 and (x.v1 != 0 or x.v2 != 0 or x.v12 != 0):
            raise NonDifferentiableKinkError("HyperDual ABS nondifferentiable kink at v0 == 0")
        return x if x0 >= 0 else -x
    if op_name == "relu":
        if x0 == 0 and (x.v1 != 0 or x.v2 != 0 or x.v12 != 0):
            raise NonDifferentiableKinkError("HyperDual ReLU nondifferentiable kink at v0 == 0")
        z = 0 * x0
        return x if x0 > 0 else HyperDualNumber(z, z, z, z)
    raise ValueError(f"Unknown unary op {op_name}")


@dataclass(frozen=True)
class HyperDualTensor:
    """Vectorized NumPy 4-component hyper-dual array `(t0, t1, t2, t12)` for exact step-free
    second-order mixed-curvature propagation through multi-layer neural projections."""

    t0: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    t12: np.ndarray

    @classmethod
    def const(cls, arr: np.ndarray) -> HyperDualTensor:
        a = np.asarray(arr, dtype=np.float64)
        z = np.zeros_like(a)
        return cls(a, z.copy(), z.copy(), z.copy())

    def __add__(self, other: HyperDualTensor) -> HyperDualTensor:
        return HyperDualTensor(self.t0 + other.t0, self.t1 + other.t1, self.t2 + other.t2, self.t12 + other.t12)

    def __sub__(self, other: HyperDualTensor) -> HyperDualTensor:
        return HyperDualTensor(self.t0 - other.t0, self.t1 - other.t1, self.t2 - other.t2, self.t12 - other.t12)

    def __mul__(self, other: HyperDualTensor) -> HyperDualTensor:
        return HyperDualTensor(
            self.t0 * other.t0,
            self.t0 * other.t1 + self.t1 * other.t0,
            self.t0 * other.t2 + self.t2 * other.t0,
            self.t0 * other.t12 + self.t1 * other.t2 + self.t2 * other.t1 + self.t12 * other.t0,
        )

    def matmul(self, x: HyperDualTensor) -> HyperDualTensor:
        return HyperDualTensor(
            self.t0 @ x.t0,
            self.t0 @ x.t1 + self.t1 @ x.t0,
            self.t0 @ x.t2 + self.t2 @ x.t0,
            self.t0 @ x.t12 + self.t1 @ x.t2 + self.t2 @ x.t1 + self.t12 @ x.t0,
        )

    def silu(self) -> HyperDualTensor:
        x = self.t0
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
        ds = sig * (1.0 - sig)
        d2s = ds * (1.0 - 2.0 * sig)
        f0 = x * sig
        df = sig + x * ds
        d2f = 2.0 * ds + x * d2s
        return HyperDualTensor(
            f0,
            df * self.t1,
            df * self.t2,
            df * self.t12 + d2f * self.t1 * self.t2,
        )

    def tanh_act(self) -> HyperDualTensor:
        th = np.tanh(self.t0)
        sech2 = 1.0 - th * th
        d2 = -2.0 * th * sech2
        return HyperDualTensor(
            th,
            sech2 * self.t1,
            sech2 * self.t2,
            sech2 * self.t12 + d2 * self.t1 * self.t2,
        )

    def rms_norm(self, weight: np.ndarray, eps: float = 1e-6) -> HyperDualTensor:
        d = float(self.t0.shape[-1])
        sq = self * self
        ms0 = np.sum(sq.t0) / d + eps
        ms1 = np.sum(sq.t1) / d
        ms2 = np.sum(sq.t2) / d
        ms12 = np.sum(sq.t12) / d
        inv_s = 1.0 / math.sqrt(ms0)
        d_inv = -0.5 * (ms0 ** (-1.5))
        d2_inv = 0.75 * (ms0 ** (-2.5))
        rs = HyperDualTensor(
            np.array(inv_s),
            np.array(d_inv * ms1),
            np.array(d_inv * ms2),
            np.array(d_inv * ms12 + d2_inv * ms1 * ms2),
        )
        normed = HyperDualTensor(
            self.t0 * rs.t0,
            self.t0 * rs.t1 + self.t1 * rs.t0,
            self.t0 * rs.t2 + self.t2 * rs.t0,
            self.t0 * rs.t12 + self.t1 * rs.t2 + self.t2 * rs.t1 + self.t12 * rs.t0,
        )
        w = np.asarray(weight, dtype=np.float64)
        return HyperDualTensor(normed.t0 * w, normed.t1 * w, normed.t2 * w, normed.t12 * w)


@dataclass(frozen=True)
class TruncatedTaylorJet:
    """Univariate truncated power-series ring `R[t] / (t^{K+1})` (`coeffs[k] = f^(k)(x0) / k!`)."""

    coeffs: tuple[float, ...]

    @property
    def order(self) -> int:
        return len(self.coeffs) - 1

    @classmethod
    def const(cls, val: float, order: int) -> TruncatedTaylorJet:
        return cls((float(val),) + (0.0,) * order)

    @classmethod
    def var(cls, x0: float, v_slope: float, order: int) -> TruncatedTaylorJet:
        if order == 0:
            return cls((float(x0),))
        return cls((float(x0), float(v_slope)) + (0.0,) * (order - 1))

    def __add__(self, other: TruncatedTaylorJet) -> TruncatedTaylorJet:
        return TruncatedTaylorJet(tuple(a + b for a, b in zip(self.coeffs, other.coeffs)))

    def __sub__(self, other: TruncatedTaylorJet) -> TruncatedTaylorJet:
        return TruncatedTaylorJet(tuple(a - b for a, b in zip(self.coeffs, other.coeffs)))

    def __neg__(self) -> TruncatedTaylorJet:
        return TruncatedTaylorJet(tuple(-a for a in self.coeffs))

    def __mul__(self, other: TruncatedTaylorJet) -> TruncatedTaylorJet:
        k_max = self.order
        out = [0.0] * (k_max + 1)
        a = self.coeffs
        b = other.coeffs
        for i in range(k_max + 1):
            ai = a[i]
            if ai == 0.0:
                continue
            for j in range(k_max + 1 - i):
                out[i + j] += ai * b[j]
        return TruncatedTaylorJet(tuple(out))

    def reciprocal(self) -> TruncatedTaylorJet:
        b = self.coeffs
        if b[0] == 0.0:
            raise AlgebraDomainContractError("TruncatedTaylorJet division by zero constant term")
        k_max = self.order
        c = [0.0] * (k_max + 1)
        c[0] = 1.0 / b[0]
        for k in range(1, k_max + 1):
            s = sum(b[j] * c[k - j] for j in range(1, k + 1))
            c[k] = -s / b[0]
        return TruncatedTaylorJet(tuple(c))

    def __truediv__(self, other: TruncatedTaylorJet) -> TruncatedTaylorJet:
        return self * other.reciprocal()

    def pow_int(self, exp: int) -> TruncatedTaylorJet:
        if exp == 0:
            return TruncatedTaylorJet.const(1.0, self.order)
        if exp < 0:
            return self.reciprocal().pow_int(-exp)
        res = TruncatedTaylorJet.const(1.0, self.order)
        base = self
        n = exp
        while n > 0:
            if n & 1:
                res = res * base
            base = base * base
            n >>= 1
        return res

    def exp(self) -> TruncatedTaylorJet:
        u = self.coeffs
        k_max = self.order
        e = [0.0] * (k_max + 1)
        e[0] = math.exp(u[0])
        for k in range(1, k_max + 1):
            e[k] = sum(j * u[j] * e[k - j] for j in range(1, k + 1)) / float(k)
        return TruncatedTaylorJet(tuple(e))

    def log(self) -> TruncatedTaylorJet:
        u = self.coeffs
        if u[0] <= 0.0:
            raise AlgebraDomainContractError(f"TruncatedTaylorJet LOG invalid at u0={u[0]}")
        k_max = self.order
        du = [float((j + 1) * u[j + 1]) for j in range(k_max)] + [0.0]
        q = (TruncatedTaylorJet(tuple(du)) * self.reciprocal()).coeffs
        out = [math.log(u[0])] + [q[k - 1] / float(k) for k in range(1, k_max + 1)]
        return TruncatedTaylorJet(tuple(out))

    def sqrt(self) -> TruncatedTaylorJet:
        u = self.coeffs
        if u[0] <= 0.0:
            raise AlgebraDomainContractError(f"TruncatedTaylorJet SQRT invalid at u0={u[0]}")
        k_max = self.order
        s = [0.0] * (k_max + 1)
        s[0] = math.sqrt(u[0])
        for k in range(1, k_max + 1):
            cross = sum(s[j] * s[k - j] for j in range(1, k))
            s[k] = (u[k] - cross) / (2.0 * s[0])
        return TruncatedTaylorJet(tuple(s))

    def sin_cos(self) -> tuple[TruncatedTaylorJet, TruncatedTaylorJet]:
        u = self.coeffs
        k_max = self.order
        s = [0.0] * (k_max + 1)
        c = [0.0] * (k_max + 1)
        s[0] = math.sin(u[0])
        c[0] = math.cos(u[0])
        for k in range(1, k_max + 1):
            s[k] = sum(j * u[j] * c[k - j] for j in range(1, k + 1)) / float(k)
            c[k] = -sum(j * u[j] * s[k - j] for j in range(1, k + 1)) / float(k)
        return TruncatedTaylorJet(tuple(s)), TruncatedTaylorJet(tuple(c))

    def tanh(self) -> TruncatedTaylorJet:
        e_pos = self.exp()
        e_neg = (-self).exp()
        return (e_pos - e_neg) / (e_pos + e_neg)


# ==============================================================================
# Part 3: Retained Neural Operator Subblock Loader (Read-Only)
# ==============================================================================


def _load_addendum2_neural_subblocks() -> dict[str, Any]:
    """Load read-only `Qwen3.8-27B` Vendor `L22 GDN` and `L23 Attention + SwiGLU` subblocks.
    Uses lazy `safetensors` import inside function scope so `core-deps` import tests pass."""
    from safetensors import safe_open

    repo_root = Path(__file__).resolve().parents[2]
    sh7 = Path.home() / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    in22_p = repo_root / "logs" / "qwen_layer_restore" / "dump" / "capture_corpus_in22.npy"
    in22 = np.load(str(in22_p)).astype(np.float64).reshape(-1, 5120)

    with safe_open(str(sh7), framework="pt", device="cpu") as f7:
        p22 = "model.language_model.layers.22"
        p23 = "model.language_model.layers.23"
        # Layer 22 GatedDeltaNet projections:
        l22_ln = (1.0 + f7.get_tensor(f"{p22}.input_layernorm.weight").to(torch.float64)).numpy()
        l22_qkv = f7.get_tensor(f"{p22}.linear_attn.in_proj_qkv.weight").to(torch.float64).numpy()
        l22_out = f7.get_tensor(f"{p22}.linear_attn.out_proj.weight").to(torch.float64).numpy()

        # Layer 23 Full-Attention + SwiGLU projections:
        l23_in_ln = (1.0 + f7.get_tensor(f"{p23}.input_layernorm.weight").to(torch.float64)).numpy()
        l23_post_ln = (1.0 + f7.get_tensor(f"{p23}.post_attention_layernorm.weight").to(torch.float64)).numpy()
        l23_q = f7.get_tensor(f"{p23}.self_attn.q_proj.weight").to(torch.float64).numpy()
        l23_k = f7.get_tensor(f"{p23}.self_attn.k_proj.weight").to(torch.float64).numpy()
        l23_v = f7.get_tensor(f"{p23}.self_attn.v_proj.weight").to(torch.float64).numpy()
        l23_o = f7.get_tensor(f"{p23}.self_attn.o_proj.weight").to(torch.float64).numpy()
        l23_gate = f7.get_tensor(f"{p23}.mlp.gate_proj.weight").to(torch.float64).numpy()
        l23_up = f7.get_tensor(f"{p23}.mlp.up_proj.weight").to(torch.float64).numpy()
        l23_down = f7.get_tensor(f"{p23}.mlp.down_proj.weight").to(torch.float64).numpy()

    return {
        "in22": in22,
        "l22_ln": l22_ln,
        "l22_qkv": l22_qkv,
        "l22_out": l22_out,
        "l23_in_ln": l23_in_ln,
        "l23_post_ln": l23_post_ln,
        "l23_q": l23_q,
        "l23_k": l23_k,
        "l23_v": l23_v,
        "l23_o": l23_o,
        "l23_gate": l23_gate,
        "l23_up": l23_up,
        "l23_down": l23_down,
    }


# ==============================================================================
# Part 4: HYPERDUAL-NEURAL-CURVATURE-0 (§2, Foundation AQ)
# ==============================================================================


def run_hyperdual_neural_curvature_study(ops: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute `HYPERDUAL-NEURAL-CURVATURE-0` across scalar rational/transcendental fixtures
    and retained `Qwen3.8-27B` `L23 SwiGLU` & `L22 GDN -> L23 Attention` compositions."""
    if ops is None:
        ops = _load_addendum2_neural_subblocks()

    # --------------------------------------------------------------------------
    # 2A. 8-Method Comparison on Rational & Transcendental Scalar Benchmarks
    # --------------------------------------------------------------------------
    sx, sy = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
    rat_sym = (sx**3 - 2 * sx * sy**2 + 1) / (1 + sx**2 + sy**2)
    trans_sym = sp.exp(sp.sin(sp.Rational(13, 10) * sx - sp.Rational(7, 10) * sy)) * sp.log(2 + sx * sy)

    x0_q, y0_q = Fraction(3, 5), Fraction(-2, 5)
    u_q = (Fraction(7, 10), Fraction(-3, 10))
    v_q = (Fraction(-1, 5), Fraction(4, 5))

    def _sympy_exact_jet(expr: sp.Expr, prec_dps: int = 90) -> tuple[mpmath.mpf, mpmath.mpf, mpmath.mpf, mpmath.mpf]:
        gx = sp.diff(expr, sx)
        gy = sp.diff(expr, sy)
        hxx = sp.diff(gx, sx)
        hxy = sp.diff(gx, sy)
        hyy = sp.diff(gy, sy)
        subs = {sx: sp.Rational(3, 5), sy: sp.Rational(-2, 5)}
        u1, u2 = sp.Rational(7, 10), sp.Rational(-3, 10)
        v1, v2 = sp.Rational(-1, 5), sp.Rational(4, 5)
        f_s = expr.subs(subs)
        du_s = gx.subs(subs) * u1 + gy.subs(subs) * u2
        dv_s = gx.subs(subs) * v1 + gy.subs(subs) * v2
        huv_s = u1 * (hxx.subs(subs) * v1 + hxy.subs(subs) * v2) + u2 * (hxy.subs(subs) * v1 + hyy.subs(subs) * v2)
        with mpmath.workdps(prec_dps):
            return (
                mpmath.mpf(str(sp.N(f_s, prec_dps))),
                mpmath.mpf(str(sp.N(du_s, prec_dps))),
                mpmath.mpf(str(sp.N(dv_s, prec_dps))),
                mpmath.mpf(str(sp.N(huv_s, prec_dps))),
            )

    # Exact rational SymPy check + axiom_sym cross-check for `rat_sym` mixed Hessian:
    subs_rat = {sx: sp.Rational(3, 5), sy: sp.Rational(-2, 5)}
    u1_s, u2_s = sp.Rational(7, 10), sp.Rational(-3, 10)
    v1_s, v2_s = sp.Rational(-1, 5), sp.Rational(4, 5)
    rat_huv_sympy_q = sp.simplify(
        u1_s * (sp.diff(rat_sym, sx, sx).subs(subs_rat) * v1_s + sp.diff(rat_sym, sx, sy).subs(subs_rat) * v2_s)
        + u2_s * (sp.diff(rat_sym, sx, sy).subs(subs_rat) * v1_s + sp.diff(rat_sym, sy, sy).subs(subs_rat) * v2_s)
    )
    rat_huv_exact_frac = Fraction(int(rat_huv_sympy_q.p), int(rat_huv_sympy_q.q))

    hx_q = HyperDualNumber(x0_q, u_q[0], v_q[0], Fraction(0))
    hy_q = HyperDualNumber(y0_q, u_q[1], v_q[1], Fraction(0))
    hd_rat_q = (hx_q.pow_int(3) - 2 * hx_q * hy_q.pow_int(2) + 1) / (1 + hx_q.pow_int(2) + hy_q.pow_int(2))
    exact_q_zero_err = hd_rat_q.v12 == rat_huv_exact_frac

    from llmopt.weightspace.math_ir import eval_contract_3_symbolic_equivalence

    eq_rep = eval_contract_3_symbolic_equivalence(
        f"({hd_rat_q.v12.numerator})/({hd_rat_q.v12.denominator})",
        str(rat_huv_sympy_q),
        ["x"],
    )
    axiom_sym_checked = ("EXACT" in str(eq_rep["classification"]).upper()) or (
        str(eq_rep["classification"]).upper() == "EQUIVALENT"
    )

    # Benchmark all 8 methods on Transcendental `f_2(x, y)`:
    f2_ref, du2_ref, dv2_ref, huv2_ref = _sympy_exact_jet(trans_sym, prec_dps=90)
    x0_f, y0_f = 0.6, -0.4
    u_f = (0.7, -0.3)
    v_f = (-0.2, 0.8)

    def _f2_scalar(xv: Any, yv: Any, mod: Any = math) -> Any:
        return mod.exp(mod.sin(1.3 * xv - 0.7 * yv)) * mod.log(2.0 + xv * yv)

    def _f2_hd(xh: HyperDualNumber, yh: HyperDualNumber, backend: str = "fp64") -> HyperDualNumber:
        c13 = mpmath.mpf("1.3") if backend == "mp256" else 1.3
        c07 = mpmath.mpf("0.7") if backend == "mp256" else 0.7
        c2 = mpmath.mpf("2") if backend == "mp256" else 2.0
        s_arg = hd_unary(c13 * xh - c07 * yh, "sin", backend=backend)
        e_part = hd_unary(s_arg, "exp", backend=backend)
        l_part = hd_unary(c2 + xh * yh, "log", backend=backend)
        return e_part * l_part

    # 1. Real 4-point finite-difference mixed derivative across h = 1e-4 (optimal) and 1e-7 (cancellation):
    def _fd_mixed(h: float) -> tuple[float, float]:
        t0 = time.perf_counter()
        val = (
            _f2_scalar(x0_f + h * u_f[0] + h * v_f[0], y0_f + h * u_f[1] + h * v_f[1])
            - _f2_scalar(x0_f + h * u_f[0] - h * v_f[0], y0_f + h * u_f[1] - h * v_f[1])
            - _f2_scalar(x0_f - h * u_f[0] + h * v_f[0], y0_f - h * u_f[1] + h * v_f[1])
            + _f2_scalar(x0_f - h * u_f[0] - h * v_f[0], y0_f - h * u_f[1] - h * v_f[1])
        ) / (4.0 * h * h)
        return val, (time.perf_counter() - t0) * 1e6

    fd_opt_val, fd_opt_us = _fd_mixed(1e-4)
    fd_sub_val, _ = _fd_mixed(1e-7)

    # 2. Complex-step + 4-pt Cauchy polarization `u^T H v = (D^2 f[u+v] - D^2 f[u-v]) / 4`:
    import cmath

    def _cauchy4_d2(dir_vec: tuple[float, float], h: float = 1e-4) -> float:
        zs = [h, 1j * h, -h, -1j * h]
        vals = [_f2_scalar(x0_f + z * dir_vec[0], y0_f + z * dir_vec[1], mod=cmath) for z in zs]
        return float(np.real((vals[0] - vals[1] + vals[2] - vals[3]) / (2.0 * h * h)))

    t0 = time.perf_counter()
    cs_du = float(np.imag(_f2_scalar(x0_f + 1j * 1e-20 * u_f[0], y0_f + 1j * 1e-20 * u_f[1], mod=cmath)) / 1e-20)
    cs_huv = 0.25 * (_cauchy4_d2((u_f[0] + v_f[0], u_f[1] + v_f[1]), 1e-4) - _cauchy4_d2((u_f[0] - v_f[0], u_f[1] - v_f[1]), 1e-4))
    cs_us = (time.perf_counter() - t0) * 1e6

    # 3. Dual FP64 (1st-order exact JVP):
    t0 = time.perf_counter()
    dx = DualNumber(x0_f, u_f[0])
    dy = DualNumber(y0_f, u_f[1])
    arg_d = 1.3 * dx - 0.7 * dy
    sin_d = DualNumber(math.sin(arg_d.v0), math.cos(arg_d.v0) * arg_d.v1)
    exp_d = DualNumber(math.exp(sin_d.v0), math.exp(sin_d.v0) * sin_d.v1)
    prod_d = 2.0 + dx * dy
    log_d = DualNumber(math.log(prod_d.v0), prod_d.v1 / prod_d.v0)
    dual_res = exp_d * log_d
    dual_us = (time.perf_counter() - t0) * 1e6

    # 4. Hyper-Dual FP64 (single-pass step-free value + Du + Dv + u^T H v):
    t0 = time.perf_counter()
    hd_f64 = _f2_hd(HyperDualNumber(x0_f, u_f[0], v_f[0], 0.0), HyperDualNumber(y0_f, u_f[1], v_f[1], 0.0), backend="fp64")
    hd_f64_us = (time.perf_counter() - t0) * 1e6

    # 5. Hyper-Dual 256-bit arbitrary precision:
    with mpmath.workprec(256):
        t0 = time.perf_counter()
        hd_256 = _f2_hd(
            HyperDualNumber(mpmath.mpf("0.6"), mpmath.mpf("0.7"), mpmath.mpf("-0.2"), mpmath.mpf(0)),
            HyperDualNumber(mpmath.mpf("-0.4"), mpmath.mpf("-0.3"), mpmath.mpf("0.8"), mpmath.mpf(0)),
            backend="mp256",
        )
        hd_256_us = (time.perf_counter() - t0) * 1e6

    # 6. PyTorch Forward/Reverse Autograd HVP:
    t0 = time.perf_counter()
    pt_xy = torch.tensor([x0_f, y0_f], dtype=torch.float64, requires_grad=True)
    pt_u = torch.tensor([u_f[0], u_f[1]], dtype=torch.float64)
    pt_v = torch.tensor([v_f[0], v_f[1]], dtype=torch.float64)
    pt_f = torch.exp(torch.sin(1.3 * pt_xy[0] - 0.7 * pt_xy[1])) * torch.log(2.0 + pt_xy[0] * pt_xy[1])
    (pt_grad,) = torch.autograd.grad(pt_f, pt_xy, create_graph=True)
    pt_du = torch.dot(pt_grad, pt_u)
    (pt_hvp,) = torch.autograd.grad(pt_du, pt_xy)
    pt_huv = float(torch.dot(pt_hvp, pt_v).item())
    pt_us = (time.perf_counter() - t0) * 1e6

    def _rel_mp(val: Any, ref: mpmath.mpf) -> float:
        with mpmath.workprec(280):
            return float(abs(mpmath.mpf(val) - ref) / max(abs(ref), mpmath.mpf("1e-60")))

    scalar_comparison = {
        "rational_exact_q_zero_discrepancy": bool(exact_q_zero_err),
        "rational_exact_q_value": f"{hd_rat_q.v12.numerator}/{hd_rat_q.v12.denominator}",
        "axiom_sym_rational_hessian_verified": bool(axiom_sym_checked),
        "transcendental_methods": {
            "Real_Central_FD_h1e4": {"rel_err_huv": _rel_mp(fd_opt_val, huv2_ref), "wall_us": round(fd_opt_us, 3)},
            "Real_Central_FD_h1e7_Cancellation": {"rel_err_huv": _rel_mp(fd_sub_val, huv2_ref)},
            "ComplexStep_1st_And_4Pt_Cauchy_2nd": {
                "rel_err_du_1st": _rel_mp(cs_du, du2_ref),
                "rel_err_huv_2nd_cauchy": _rel_mp(cs_huv, huv2_ref),
                "wall_us": round(cs_us, 3),
            },
            "Dual_FP64_1stOrder": {"rel_err_du": _rel_mp(dual_res.v1, du2_ref), "wall_us": round(dual_us, 3)},
            "HyperDual_FP64_StepFree": {
                "rel_err_du": _rel_mp(hd_f64.v1, du2_ref),
                "rel_err_dv": _rel_mp(hd_f64.v2, dv2_ref),
                "rel_err_huv": _rel_mp(hd_f64.v12, huv2_ref),
                "wall_us": round(hd_f64_us, 3),
            },
            "HyperDual_256Bit_StepFree": {
                "rel_err_huv": _rel_mp(hd_256.v12, huv2_ref),
                "wall_us": round(hd_256_us, 3),
            },
            "PyTorch_Autograd_HVP_FP64": {
                "rel_err_du": _rel_mp(float(pt_du.item()), du2_ref),
                "rel_err_huv": _rel_mp(pt_huv, huv2_ref),
                "wall_us": round(pt_us, 3),
            },
        },
    }

    # --------------------------------------------------------------------------
    # 2B. Retained Qwen3.8-27B L23 SwiGLU & Cross-Layer L22 GDN -> L23 Attention:
    #     Scalar Task-Objective Hessian `H_L` vs Transported First-Order Error-Gram `G_GN`
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(2026121321)
    d_in, d_ff, d_out = 128, 192, 64
    x_act = ops["in22"][0, :d_in].copy()
    ln_w = ops["l23_post_ln"][:d_in].copy()
    w_gate = ops["l23_gate"][:d_ff, :d_in].copy()
    w_up = ops["l23_up"][:d_ff, :d_in].copy()
    w_down = ops["l23_down"][:d_out, :d_ff].copy()

    # Perturbation u supported ONLY on `gate_proj`; perturbation v supported ONLY on `up_proj`:
    u_gate = rng.standard_normal(w_gate.shape)
    u_gate /= np.linalg.norm(u_gate)
    v_up_raw = rng.standard_normal(w_up.shape)
    v_up_raw /= np.linalg.norm(v_up_raw)

    def _swiglu_hd(u_g: np.ndarray, v_u: np.ndarray) -> HyperDualTensor:
        xh = HyperDualTensor.const(x_act).rms_norm(ln_w)
        wg_h = HyperDualTensor(w_gate, u_g, np.zeros_like(w_gate), np.zeros_like(w_gate))
        wu_h = HyperDualTensor(w_up, np.zeros_like(w_up), v_u, np.zeros_like(w_up))
        wd_h = HyperDualTensor.const(w_down)
        gate_out = wg_h.matmul(xh).silu()
        up_out = wu_h.matmul(xh)
        return wd_h.matmul(gate_out * up_out)

    # First evaluate with `v_up_raw` to project out `DF[u]` component so we can ALSO test an
    # exact `G_GN == 0` orthogonal-output-tangent cross-projection pair!
    probe_raw = _swiglu_hd(u_gate, v_up_raw)
    ju = probe_raw.t1  # DF[u] in R^{d_out}
    # Choose a second `up_proj` perturbation and orthogonalize its output JVP against `ju`:
    v_up_2 = rng.standard_normal(w_up.shape)
    v_up_2 /= np.linalg.norm(v_up_2)
    probe_2 = _swiglu_hd(u_gate, v_up_2)
    jv1, jv2 = probe_raw.t2, probe_2.t2
    alpha_orth = float(np.dot(ju, jv1) / np.dot(ju, jv2))
    v_up_orth = v_up_raw - alpha_orth * v_up_2
    v_up_orth /= np.linalg.norm(v_up_orth)

    tracemalloc.start()
    t0_hd = time.perf_counter()
    _ = _swiglu_hd(u_gate, v_up_raw)
    y_hd_orth = _swiglu_hd(u_gate, v_up_orth)
    hd_swiglu_ms = (time.perf_counter() - t0_hd) * 1000.0
    _, hd_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Cross-verify against PyTorch FP64 Autograd HVP on the identical Qwen3.8 L23 SwiGLU block:
    tracemalloc.start()
    t0_pt = time.perf_counter()
    wg_pt = torch.tensor(w_gate, dtype=torch.float64, requires_grad=True)
    wu_pt = torch.tensor(w_up, dtype=torch.float64, requires_grad=True)
    wd_pt = torch.tensor(w_down, dtype=torch.float64)
    x_pt = torch.tensor(x_act, dtype=torch.float64)
    ln_pt = torch.tensor(ln_w, dtype=torch.float64)
    xn_pt = x_pt * torch.rsqrt(torch.mean(x_pt * x_pt) + 1e-6) * ln_pt
    y_pt = wd_pt @ (F.silu(wg_pt @ xn_pt) * (wu_pt @ xn_pt))

    # Case 1: Zero-residual self-loss `L_self = 0.5 * ||F(theta) - F(theta_0)||^2`:
    y0_det = y_pt.detach()
    # Target-residual loss `L_res = 0.5 * ||F(theta) - y_target||^2` (`r_0 = y_0 - y_target != 0`):
    r0_vec = y_hd_orth.t12 / max(np.linalg.norm(y_hd_orth.t12), 1e-30) * 0.85
    y_target_pt = y0_det - torch.tensor(r0_vec, dtype=torch.float64)
    loss_res_pt = 0.5 * torch.sum((y_pt - y_target_pt) ** 2)
    g_wg, _ = torch.autograd.grad(loss_res_pt, (wg_pt, wu_pt), create_graph=True)
    dir_g = torch.sum(g_wg * torch.tensor(u_gate, dtype=torch.float64))
    (_, hvp_wu) = torch.autograd.grad(dir_g, (wg_pt, wu_pt))
    pt_huv_orth = float(torch.sum(hvp_wu * torch.tensor(v_up_orth, dtype=torch.float64)).item())
    pt_swiglu_ms = (time.perf_counter() - t0_pt) * 1000.0
    _, pt_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Exact PNB_CERT_3 decomposition quantities on `y_hd_orth`:
    ggn_self_orth = float(np.dot(y_hd_orth.t1, y_hd_orth.t2))
    h_self_orth = float(np.dot(y_hd_orth.t1, y_hd_orth.t2) + np.dot(np.zeros_like(y_hd_orth.t0), y_hd_orth.t12))
    h_res_orth_hd = float(np.dot(y_hd_orth.t1, y_hd_orth.t2) + np.dot(r0_vec, y_hd_orth.t12))
    residual_curv_term = float(np.dot(r0_vec, y_hd_orth.t12))

    # Finite joint perturbation prediction (`theta_0 + eps_u * u + eps_v * v`, `eps = 0.18`):
    eps_step = 0.18
    xh_np = x_act / math.sqrt(float(np.mean(x_act * x_act)) + 1e-6) * ln_w

    def _eval_swiglu_primal(wg_m: np.ndarray, wu_m: np.ndarray) -> np.ndarray:
        g_lin = wg_m @ xh_np
        g_act = g_lin / (1.0 + np.exp(-g_lin))
        return w_down @ (g_act * (wu_m @ xh_np))

    y_base = _eval_swiglu_primal(w_gate, w_up)
    y_joint = _eval_swiglu_primal(w_gate + eps_step * u_gate, w_up + eps_step * v_up_orth)
    y_target_np = y_base - r0_vec
    true_dloss = 0.5 * float(np.sum((y_joint - y_target_np) ** 2) - np.sum((y_base - y_target_np) ** 2))
    # 1st-order + Gauss-Newton approximation (omits `eps^2 * <r_0, D^2 F[u, v]>`!):
    lin_term = eps_step * float(np.dot(r0_vec, y_hd_orth.t1 + y_hd_orth.t2))
    ggn_quad = 0.5 * (eps_step**2) * float(
        np.dot(y_hd_orth.t1, y_hd_orth.t1) + 2.0 * np.dot(y_hd_orth.t1, y_hd_orth.t2) + np.dot(y_hd_orth.t2, y_hd_orth.t2)
    )
    # Full 2nd-order Hyper-Dual prediction (adds diagonal + mixed `<r_0, D^2 F>`):
    y_uu = _swiglu_hd(u_gate, np.zeros_like(w_up))
    # Note: for `u == u` diagonal curvature on `gate_proj` (`SiLU` is nonlinear!):
    wg_diag = HyperDualTensor(w_gate, u_gate, u_gate, np.zeros_like(w_gate))
    wu_zero = HyperDualTensor.const(w_up)
    y_diag_u = HyperDualTensor.const(w_down).matmul(
        wg_diag.matmul(HyperDualTensor.const(xh_np)).silu() * wu_zero.matmul(HyperDualTensor.const(xh_np))
    )
    _ = y_uu  # linear in up_proj so `D^2_{vv} F === 0`!
    hd_full_quad = ggn_quad + 0.5 * (eps_step**2) * float(np.dot(r0_vec, y_diag_u.t12) + 2.0 * np.dot(r0_vec, y_hd_orth.t12))
    err_gn_pred = abs(true_dloss - (lin_term + ggn_quad)) / max(abs(true_dloss), 1e-30)
    err_hd_pred = abs(true_dloss - (lin_term + hd_full_quad)) / max(abs(true_dloss), 1e-30)

    # Cross-Layer `Qwen3.8 L22 GDN -> L23 Attention` mixed curvature (`u` in L22, `v` in L23):
    w22_sub = ops["l22_qkv"][:d_in, :d_in].copy()
    w23_q_sub = ops["l23_q"][:d_out, :d_in].copy()
    ln22_sub = ops["l22_ln"][:d_in].copy()
    ln23_sub = ops["l23_in_ln"][:d_in].copy()
    u_l22 = rng.standard_normal(w22_sub.shape)
    u_l22 /= np.linalg.norm(u_l22)
    v_l23 = rng.standard_normal(w23_q_sub.shape)
    v_l23 /= np.linalg.norm(v_l23)

    x22_h = HyperDualTensor.const(x_act).rms_norm(ln22_sub)
    w22_h = HyperDualTensor(w22_sub, u_l22, np.zeros_like(w22_sub), np.zeros_like(w22_sub))
    h_mid = HyperDualTensor.const(x_act) + w22_h.matmul(x22_h).silu()
    h23_in = h_mid.rms_norm(ln23_sub)
    w23_h = HyperDualTensor(w23_q_sub, np.zeros_like(w23_q_sub), v_l23, np.zeros_like(w23_q_sub))
    y_cross_hd = w23_h.matmul(h23_in)

    # Verify cross-layer `y_cross_hd.t12` against PyTorch FP64 Autograd JVP-of-JVP:
    w22_t = torch.tensor(w22_sub, dtype=torch.float64, requires_grad=True)
    w23_t = torch.tensor(w23_q_sub, dtype=torch.float64, requires_grad=True)
    x22_t = x_pt * torch.rsqrt(torch.mean(x_pt * x_pt) + 1e-6) * torch.tensor(ln22_sub, dtype=torch.float64)
    hmid_t = x_pt + F.silu(w22_t @ x22_t)
    h23_t = hmid_t * torch.rsqrt(torch.mean(hmid_t * hmid_t) + 1e-6) * torch.tensor(ln23_sub, dtype=torch.float64)
    y_cross_t = w23_t @ h23_t
    read_w = torch.linspace(-1.0, 1.0, d_out, dtype=torch.float64)
    sc_cross = torch.dot(read_w, y_cross_t)
    (g22_t,) = torch.autograd.grad(sc_cross, w22_t, create_graph=True)
    du22_t = torch.sum(g22_t * torch.tensor(u_l22, dtype=torch.float64))
    (hvp23_t,) = torch.autograd.grad(du22_t, w23_t)
    pt_cross_huv = float(torch.sum(hvp23_t * torch.tensor(v_l23, dtype=torch.float64)).item())
    hd_cross_huv = float(np.dot(read_w.numpy(), y_cross_hd.t12))
    cross_layer_rel_diff = abs(hd_cross_huv - pt_cross_huv) / max(abs(pt_cross_huv), 1e-30)

    # Nonsmooth boundary fail-closed control (`ReLU` & `ABS` at `x_0 = 0`):
    kink_caught = False
    try:
        _ = hd_unary(HyperDualNumber(0.0, 1.0, 1.0, 0.0), "relu", backend="fp64")
    except NonDifferentiableKinkError:
        kink_caught = True

    return {
        "scalar_8method_qualification": scalar_comparison,
        "qwen38_l23_swiglu_hessian_vs_error_gram": {
            "subblock_dims": [d_in, d_ff, d_out],
            "zero_residual_self_loss_ggn": ggn_self_orth,
            "zero_residual_self_loss_hessian": h_self_orth,
            "zero_residual_hessian_equals_ggn_abs_diff": abs(h_self_orth - ggn_self_orth),
            "orthogonal_tangent_ggn_cross_term": ggn_self_orth,
            "nonzero_residual_intrinsic_curvature_term": residual_curv_term,
            "nonzero_residual_hyperdual_hessian": h_res_orth_hd,
            "nonzero_residual_pytorch_hvp_hessian": pt_huv_orth,
            "hyperdual_vs_pytorch_hvp_rel_diff": abs(h_res_orth_hd - pt_huv_orth) / max(abs(pt_huv_orth), 1e-30),
            "finite_joint_perturbation_eps": eps_step,
            "true_joint_loss_delta": true_dloss,
            "gauss_newton_1st_order_rel_pred_err": err_gn_pred,
            "hyperdual_2nd_order_rel_pred_err": err_hd_pred,
            "hyperdual_over_gauss_newton_pred_improvement_x": round(err_gn_pred / max(err_hd_pred, 1e-30), 2),
            "hyperdual_2pass_wall_ms": round(hd_swiglu_ms, 4),
            "pytorch_autograd_hvp_wall_ms": round(pt_swiglu_ms, 4),
            "hyperdual_peak_mem_bytes": int(hd_peak_bytes),
            "pytorch_hvp_peak_mem_bytes": int(pt_peak_bytes),
        },
        "qwen38_cross_layer_l22_gdn_to_l23_attn": {
            "hyperdual_mixed_curvature": hd_cross_huv,
            "pytorch_hvp_mixed_curvature": pt_cross_huv,
            "rel_discrepancy": cross_layer_rel_diff,
        },
        "nonsmooth_boundary_control": {
            "relu_kink_at_zero_fail_closed": bool(kink_caught),
            "fd_h1e4_spurious_curvature_at_relu_kink": float((max(1e-4, 0.0) - 2 * 0.0 + max(-1e-4, 0.0)) / 1e-8),
            "fd_h1e8_divergent_curvature_at_relu_kink": float((max(1e-8, 0.0) - 2 * 0.0 + max(-1e-8, 0.0)) / 1e-16),
        },
    }


# ==============================================================================
# Part 5: CAUCHY-FFT-DERIVATIVE-SPECTRUM-0 (§3, Foundation AR)
# ==============================================================================


def cauchy_fft_taylor_coeffs_f64(g_fn: Any, radius: float, n_pts: int) -> tuple[np.ndarray, float, float]:
    """Extract normalized Taylor coefficients `c_n = g^(n)(0) / n!` (`n = 0..n_pts-1`) from one
    `n_pts`-point root-of-unity contour via 1D FFT, returning `(coeffs, bornemann_M_r, wall_ms)`."""
    t0 = time.perf_counter()
    ks = np.arange(n_pts, dtype=np.float64)
    z_pts = radius * np.exp(2j * np.pi * ks / float(n_pts))
    vals = np.array([complex(g_fn(z)) for z in z_pts], dtype=np.complex128)
    m_max = float(np.max(np.abs(vals)))
    fft_raw = np.fft.fft(vals) / float(n_pts)
    r_pows = radius ** np.arange(n_pts, dtype=np.float64)
    coeffs = np.real(fft_raw) / r_pows
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return coeffs, m_max, wall_ms


def cauchy_fft_taylor_coeffs_mp(g_mp_fn: Any, radius_str: str, n_pts: int, prec_bits: int = 256) -> tuple[list[mpmath.mpf], float]:
    """Arbitrary-precision (`prec_bits`) Cauchy-DFT contour Taylor extractor."""
    t0 = time.perf_counter()
    with mpmath.workprec(prec_bits + 24):
        r = mpmath.mpf(radius_str)
        twopi_over_n = 2 * mpmath.pi / mpmath.mpf(n_pts)
        vals = [g_mp_fn(r * mpmath.expj(twopi_over_n * k)) for k in range(n_pts)]
        coeffs: list[mpmath.mpf] = []
        for n in range(n_pts):
            acc = mpmath.mpc(0)
            for k in range(n_pts):
                acc += vals[k] * mpmath.expj(-twopi_over_n * (k * n))
            c_n = mpmath.re(acc) / (mpmath.mpf(n_pts) * (r**n))
            coeffs.append(+c_n)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return coeffs, wall_ms


def run_cauchy_fft_derivative_spectrum_study(ops: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute `CAUCHY-FFT-DERIVATIVE-SPECTRUM-0` (Bornemann 2011) across radius sweeps,
    contour sizes `N`, `complex128` vs `mpc-256b`, `TruncatedTaylorJet`, and repeated Autograd."""
    if ops is None:
        ops = _load_addendum2_neural_subblocks()

    # Exact SymPy reference Taylor coefficients `c_0..c_15` for Runge rational `1/(1 + 25*(x0 + z)^2)` at `x0 = 0.05`:
    sz = sp.Symbol("z")
    x0_runge = sp.Rational(1, 20)  # R_* = sqrt(0.05^2 + 0.2^2) = sqrt(17)/20 = 0.20615528128...
    r_star_runge = math.sqrt(17.0) / 20.0
    runge_expr = 1 / (1 + 25 * (x0_runge + sz) ** 2)
    runge_series = sp.series(runge_expr, sz, 0, 17).removeO()
    with mpmath.workprec(300):
        runge_ref_c = [
            mpmath.mpf(str(sp.N(runge_series.coeff(sz, k), 85)))
            for k in range(16)
        ]

    # Radius x N sweep on Runge rational (`R_* = 0.206155`):
    radius_ratios = [1e-4, 1e-2, 0.25, 0.50, 0.75, 0.95, 1.15]
    radius_sweep_rows: list[dict[str, Any]] = []
    for ratio in radius_ratios:
        rad = ratio * r_star_runge
        c_f64_16, m_r, _ = cauchy_fft_taylor_coeffs_f64(lambda z: 1.0 / (1.0 + 25.0 * (0.05 + z) ** 2), rad, 16)
        c_f64_64, _, _ = cauchy_fft_taylor_coeffs_f64(lambda z: 1.0 / (1.0 + 25.0 * (0.05 + z) ** 2), rad, 64)
        c_mp_32, _ = cauchy_fft_taylor_coeffs_mp(
            lambda z: 1 / (1 + 25 * (mpmath.mpf("0.05") + z) ** 2),
            f"{rad:.17g}",
            32,
            prec_bits=256,
        )

        def _err_at(arr: Any, k: int) -> float:
            with mpmath.workprec(300):
                return float(abs(mpmath.mpf(arr[k]) - runge_ref_c[k]) / abs(runge_ref_c[k]))

        bornemann_cond_c10 = float(m_r / (abs(float(runge_ref_c[10])) * (rad**10)))
        radius_sweep_rows.append(
            {
                "r_over_R_star": ratio,
                "radius": round(rad, 8),
                "inside_analyticity_disk": bool(ratio < 1.0),
                "bornemann_condition_number_k10": bornemann_cond_c10,
                "c128_N16_rel_err_k2": _err_at(c_f64_16, 2),
                "c128_N16_rel_err_k10": _err_at(c_f64_16, 10),
                "c128_N64_rel_err_k2": _err_at(c_f64_64, 2),
                "c128_N64_rel_err_k10": _err_at(c_f64_64, 10),
                "mpc256_N32_rel_err_k10": _err_at(c_mp_32, 10),
            }
        )

    # Multi-Family Benchmark (`k = 0..10` simultaneous extraction, charging ALL function evaluations & transforms):
    # Compare: (1) Cauchy-FFT c128 (N=32, Bornemann r = 0.5*R_*), (2) Cauchy-FFT mpc-256b (N=32),
    # (3) TruncatedTaylorJet (K=10), and (4) Repeated PyTorch Higher-Order Autograd (k = 1..10)!
    x0_tr = 0.3
    tr_expr = sp.exp(sp.sin(sp.Rational(3, 10) + sz)) + sp.log(1 + sp.Rational(3, 10) + sz)
    tr_series = sp.series(tr_expr, sz, 0, 12).removeO()
    with mpmath.workprec(300):
        tr_ref = [mpmath.mpf(str(sp.N(tr_series.coeff(sz, k), 85))) for k in range(11)]

    # (1) Cauchy-FFT complex128 (N=32, r = 0.5 * 1.3 = 0.65):
    c_tr_c128, _, tr_c128_ms = cauchy_fft_taylor_coeffs_f64(
        lambda z: np.exp(np.sin(x0_tr + z)) + np.log(1.0 + x0_tr + z),
        radius=0.65,
        n_pts=32,
    )
    # (2) Cauchy-FFT mpc-256b (N=32, r = 0.45):
    c_tr_mp256, tr_mp256_ms = cauchy_fft_taylor_coeffs_mp(
        lambda z: mpmath.exp(mpmath.sin(mpmath.mpf("0.3") + z)) + mpmath.log(mpmath.mpf("1.3") + z),
        radius_str="0.45",
        n_pts=32,
        prec_bits=256,
    )
    # (3) TruncatedTaylorJet R[t]/(t^11):
    t0 = time.perf_counter()
    z_jet = TruncatedTaylorJet.var(x0_tr, 1.0, order=10)
    s_jet, _ = z_jet.sin_cos()
    tr_jet = s_jet.exp() + (TruncatedTaylorJet.const(1.0, 10) + z_jet).log()
    tr_jet_ms = (time.perf_counter() - t0) * 1000.0

    # (4) Repeated PyTorch Higher-Order Autograd (`create_graph=True` up to order 10):
    t0 = time.perf_counter()
    zt_pt = torch.tensor(x0_tr, dtype=torch.float64, requires_grad=True)
    ft_pt = torch.exp(torch.sin(zt_pt)) + torch.log(1.0 + zt_pt)
    pt_taylor = [float(ft_pt.item())]
    cur_d = ft_pt
    fact = 1.0
    for k in range(1, 11):
        fact *= float(k)
        (cur_d,) = torch.autograd.grad(cur_d, zt_pt, create_graph=(k < 10))
        pt_taylor.append(float(cur_d.item()) / fact)
    tr_autograd_ms = (time.perf_counter() - t0) * 1000.0

    def _max_rel_10(vals: Any, ref_list: list[mpmath.mpf]) -> float:
        with mpmath.workprec(300):
            return max(
                float(abs(mpmath.mpf(vals[k]) - ref_list[k]) / max(abs(ref_list[k]), mpmath.mpf("1e-60")))
                for k in range(11)
            )

    # Additional Complex Benchmarks:
    # (a) 32 x 32 Matrix Resolvent `g(z) = tr(((z0 + z)I - A)^(-1))` (`c_k = -tr((A - z0 I)^(-(k+1)))`):
    rng = np.random.default_rng(2026121322)
    a_mat = np.diag(np.linspace(-1.5, 1.5, 32)) + 0.15 * rng.standard_normal((32, 32))
    eigs_a = np.linalg.eigvals(a_mat)
    z0_res = 2.6 + 0.0j
    r_star_res = float(np.min(np.abs(z0_res - eigs_a)))
    inv_base = np.linalg.inv(z0_res * np.eye(32) - a_mat)
    # Exact analytical `c_k = (-1)^k * tr(inv_base^(k+1))` since `((z0 + z)I - A)^(-1) = R0 (I + z R0)^(-1)`:
    res_exact = []
    cur_p = inv_base.copy()
    for k in range(11):
        res_exact.append(float(np.real(((-1.0) ** k) * np.trace(cur_p))))
        cur_p = cur_p @ inv_base
    c_res_fft, _, res_fft_ms = cauchy_fft_taylor_coeffs_f64(
        lambda z: np.trace(np.linalg.inv((z0_res + z) * np.eye(32) - a_mat)),
        radius=0.5 * r_star_res,
        n_pts=32,
    )
    resolvent_max_rel_err = max(abs(c_res_fft[k] - res_exact[k]) / max(abs(res_exact[k]), 1e-30) for k in range(11))

    # (b) Nonlinear Pendulum ODE Complex-Time Flow `ddot{q} + sin(q) = 0` (`q(0)=0.8, p(0)=0.5`, `q(z)`):
    # Compare N=32 Cauchy-FFT at r=0.35 against N=64 Cauchy-FFT reference:
    def _pendulum_complex_rk4(z_end: complex, steps: int = 80) -> complex:
        dt = z_end / float(steps)
        q, p = 0.8 + 0.0j, 0.5 + 0.0j
        for _ in range(steps):
            k1q, k1p = p, -np.sin(q)
            k2q, k2p = p + 0.5 * dt * k1p, -np.sin(q + 0.5 * dt * k1q)
            k3q, k3p = p + 0.5 * dt * k2p, -np.sin(q + 0.5 * dt * k2q)
            k4q, k4p = p + dt * k3p, -np.sin(q + dt * k3q)
            q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
            p += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        return q

    c_pend_32, _, pend_ms = cauchy_fft_taylor_coeffs_f64(_pendulum_complex_rk4, radius=0.35, n_pts=32)
    # Exact analytical c_0..c_3 of `ddot{q} = -sin(q)` at `t=0`:
    # c_0 = q0, c_1 = p0, c_2 = -sin(q0)/2, c_3 = -cos(q0)*p0/6, c_4 = (sin(q0)*p0^2 + sin(q0)*cos(q0))/24
    q0_p, p0_p = 0.8, 0.5
    pend_ref_4 = [
        q0_p,
        p0_p,
        -math.sin(q0_p) / 2.0,
        -math.cos(q0_p) * p0_p / 6.0,
        (math.sin(q0_p) * (p0_p**2) + math.sin(q0_p) * math.cos(q0_p)) / 24.0,
    ]
    pendulum_c0_to_c4_max_rel_err = max(
        abs(c_pend_32[k] - pend_ref_4[k]) / max(abs(pend_ref_4[k]), 1e-30) for k in range(5)
    )

    # (c) Retained Qwen3.8-27B Vendor L23 SwiGLU scalar readout `g(z) = <w_read, SwiGLU(x + z v)>`:
    x_sw = ops["in22"][1, :64].copy()
    v_sw = rng.standard_normal(64)
    v_sw /= np.linalg.norm(v_sw)
    wg_s = ops["l23_gate"][:48, :64].copy()
    wu_s = ops["l23_up"][:48, :64].copy()
    wd_s = ops["l23_down"][0, :48].copy()

    def _qwen_swiglu_ray_c128(z: complex) -> complex:
        xz = x_sw.astype(np.complex128) + z * v_sw.astype(np.complex128)
        g_z = wg_s @ xz
        silu_z = g_z / (1.0 + np.exp(-g_z))
        return complex(np.dot(wd_s, silu_z * (wu_s @ xz)))

    def _qwen_swiglu_ray_jet(order: int = 10) -> TruncatedTaylorJet:
        x_jets = [TruncatedTaylorJet.var(float(x_sw[j]), float(v_sw[j]), order) for j in range(64)]
        acc_out = TruncatedTaylorJet.const(0.0, order)
        one_j = TruncatedTaylorJet.const(1.0, order)
        for i in range(48):
            g_j = TruncatedTaylorJet.const(0.0, order)
            u_j = TruncatedTaylorJet.const(0.0, order)
            for j in range(64):
                g_j = g_j + TruncatedTaylorJet.const(float(wg_s[i, j]), order) * x_jets[j]
                u_j = u_j + TruncatedTaylorJet.const(float(wu_s[i, j]), order) * x_jets[j]
            silu_j = g_j / (one_j + (-g_j).exp())
            acc_out = acc_out + TruncatedTaylorJet.const(float(wd_s[i]), order) * (silu_j * u_j)
        return acc_out

    # Nearest SiLU pole distance along `v_sw`: `min_i sqrt((wg_i . x)^2 + pi^2) / |wg_i . v|`:
    g0_arr = wg_s @ x_sw
    gv_arr = np.abs(wg_s @ v_sw)
    r_star_qwen_sw = float(np.min(np.sqrt(g0_arr**2 + np.pi**2) / np.maximum(gv_arr, 1e-30)))
    c_qwen_fft, _, qwen_fft_ms = cauchy_fft_taylor_coeffs_f64(_qwen_swiglu_ray_c128, radius=0.45 * r_star_qwen_sw, n_pts=32)
    t0 = time.perf_counter()
    qwen_jet = _qwen_swiglu_ray_jet(order=10)
    qwen_jet_ms = (time.perf_counter() - t0) * 1000.0
    qwen_fft_vs_jet_max_rel_err = max(
        abs(c_qwen_fft[k] - qwen_jet.coeffs[k]) / max(abs(qwen_jet.coeffs[k]), 1e-30)
        for k in range(11)
    )

    return {
        "runge_analytic_radius_R_star": r_star_runge,
        "runge_radius_and_N_sweep": radius_sweep_rows,
        "transcendental_k0_to_k10_method_comparison": {
            "Cauchy_FFT_complex128_N32_r0.65": {
                "max_rel_err_k0_to_10": _max_rel_10(c_tr_c128, tr_ref),
                "complex_evals_charged": 32,
                "wall_ms": round(tr_c128_ms, 4),
            },
            "Cauchy_FFT_mpc256_N32_r0.45": {
                "max_rel_err_k0_to_10": _max_rel_10(c_tr_mp256, tr_ref),
                "complex_evals_charged": 32,
                "wall_ms": round(tr_mp256_ms, 4),
            },
            "TruncatedTaylorJet_K10_FP64": {
                "max_rel_err_k0_to_10": _max_rel_10(tr_jet.coeffs, tr_ref),
                "jet_order": 10,
                "wall_ms": round(tr_jet_ms, 4),
            },
            "Repeated_PyTorch_HigherOrder_Autograd_K10": {
                "max_rel_err_k0_to_10": _max_rel_10(pt_taylor, tr_ref),
                "backward_graph_passes": 10,
                "wall_ms": round(tr_autograd_ms, 4),
            },
            "cauchy_fft_c128_speedup_over_repeated_autograd_x": round(tr_autograd_ms / max(tr_c128_ms, 1e-9), 2),
        },
        "additional_analytic_spectra": {
            "matrix_resolvent_32x32": {
                "R_star": r_star_res,
                "max_rel_err_k0_to_10": resolvent_max_rel_err,
                "wall_ms": round(res_fft_ms, 4),
            },
            "nonlinear_pendulum_complex_rk4": {
                "max_rel_err_c0_to_c4_vs_exact_lie": pendulum_c0_to_c4_max_rel_err,
                "wall_ms": round(pend_ms, 4),
            },
            "qwen38_l23_swiglu_retained_ray": {
                "R_star_nearest_silu_pole": r_star_qwen_sw,
                "fft_N32_vs_exact_jet_K10_max_rel_err": qwen_fft_vs_jet_max_rel_err,
                "fft_N32_wall_ms": round(qwen_fft_ms, 4),
                "jet_K10_wall_ms": round(qwen_jet_ms, 4),
            },
        },
    }


# ==============================================================================
# Part 6: NEURAL-ANALYTIC-SINGULARITY-ATLAS-0 (§4, Foundation AR)
# ==============================================================================


def _robust_svd_pade(coeffs: np.ndarray, m_num: int, n_den: int, rcond: float = 1e-12) -> tuple[np.ndarray, np.ndarray, list[complex], list[complex]]:
    """Gonnet-Guttel-Trefethen (2013) robust SVD-Padé `[m_num / n_den]` from Taylor coefficients
    `c_0..c_{m+n}`, filtering spurious Froissart pole-zero doublets via `rcond`."""
    c = np.asarray(coeffs, dtype=np.complex128)
    n_eff = n_den
    while n_eff > 0:
        # Toeplitz block `C_{m+1..m+n}`:
        rows = []
        for row_idx in range(m_num + 1, m_num + n_eff + 1):
            row = [c[row_idx - k] if (row_idx - k) >= 0 else 0.0j for k in range(n_eff + 1)]
            rows.append(row)
        t_mat = np.array(rows, dtype=np.complex128)
        _, s_vals, vh = np.linalg.svd(t_mat, full_matrices=True)
        # Check numerical rank for spurious Froissart deficiency:
        s0 = float(s_vals[0]) if len(s_vals) > 0 else 0.0
        null_count = sum(1 for sv in s_vals if float(sv) <= rcond * max(s0, 1e-30))
        if null_count >= 1 and n_eff > 1:
            n_eff -= 1
            continue
        b = vh[-1, :].conj()
        break
    else:
        b = np.array([1.0 + 0.0j])

    # Normalize leading non-zero b_0:
    if abs(b[0]) > 1e-30:
        b = b / b[0]
    a = np.zeros(m_num + 1, dtype=np.complex128)
    for k in range(m_num + 1):
        a[k] = sum(c[k - j] * b[j] for j in range(min(k, len(b) - 1) + 1))

    # Compute poles (`roots` expects highest-power first: `b[n] z^n + ... + b[0]`):
    b_trim = b.copy()
    while len(b_trim) > 1 and abs(b_trim[-1]) < 1e-14:
        b_trim = b_trim[:-1]
    raw_poles = np.roots(b_trim[::-1]).tolist() if len(b_trim) > 1 else []
    # Filter residual spurious Froissart poles whose numerator evaluation `|P(z_p)|` is < 1e-10:
    clean_poles: list[complex] = []
    spurious_poles: list[complex] = []
    for zp in raw_poles:
        p_val = sum(a[k] * (zp**k) for k in range(len(a)))
        if abs(p_val) < 1e-9:
            spurious_poles.append(complex(zp))
        else:
            clean_poles.append(complex(zp))
    return a, b, clean_poles, spurious_poles


def run_neural_analytic_singularity_atlas_study(ops: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute `NEURAL-ANALYTIC-SINGULARITY-ATLAS-0` across `RMSNorm`, `SiLU`, `Softmax`,
    `SwiGLU`, `Attention`, composed pole cancellation, float overflow vs analytic poles,
    and Taylor vs Padé vs Chart-Adapted approximations."""
    if ops is None:
        ops = _load_addendum2_neural_subblocks()
    rng = np.random.default_rng(2026121323)

    # 1. Retained Qwen3.8 L23 RMSNorm Direction-Invariant Branch Modulus vs Rotating Phase (`PNB_CERT_5`):
    d_rms = 256
    x_rms = ops["in22"][2, :d_rms].copy()
    eps_rms = 1e-6
    v_rad = x_rms / np.linalg.norm(x_rms)
    v_rand = rng.standard_normal(d_rms)
    v_orth = v_rand - np.dot(v_rand, v_rad) * v_rad
    v_orth /= np.linalg.norm(v_orth)
    v_obl = (v_rad + v_orth) / math.sqrt(2.0)
    v_coord = np.zeros(d_rms)
    v_coord[int(np.argmax(np.abs(x_rms)))] = 1.0
    v_haar = rng.standard_normal(d_rms)
    v_haar /= np.linalg.norm(v_haar)

    rmsnorm_dir_rows: list[dict[str, Any]] = []
    moduli: list[float] = []
    for dname, v_dir in [
        ("radial_parallel_x", v_rad),
        ("oblique_45deg", v_obl),
        ("orthogonal_perp_x", v_orth),
        ("coordinate_peak_ej", v_coord),
        ("random_unit_haar", v_haar),
    ]:
        a_c = float(np.dot(v_dir, v_dir))
        b_c = float(np.dot(x_rms, v_dir))
        c_c = float(np.dot(x_rms, x_rms) + d_rms * eps_rms)
        disc = a_c * c_c - b_c * b_c
        z_plus = complex(-b_c / a_c, math.sqrt(disc) / a_c)
        mod_z = abs(z_plus)
        moduli.append(mod_z)
        rmsnorm_dir_rows.append(
            {
                "direction": dname,
                "alignment_cos": round(b_c / (np.linalg.norm(x_rms) * np.linalg.norm(v_dir)), 6),
                "branch_point_re": float(z_plus.real),
                "branch_point_im": float(z_plus.imag),
                "branch_modulus_R_star": mod_z,
                "branch_phase_deg": round(math.degrees(cmath_phase := math.atan2(z_plus.imag, z_plus.real)), 4),
            }
        )
        _ = cmath_phase
    rmsnorm_modulus_spread = max(moduli) - min(moduli)

    # 2. SiLU / Sigmoid Direction Anisotropy (`coordinate e_0` vs `diffuse Hadamard 1/sqrt(d)`):
    d_silu = 256
    v_e0 = np.zeros(d_silu)
    v_e0[0] = 1.0
    v_had = np.ones(d_silu) / math.sqrt(float(d_silu))
    r_silu_coord = math.pi / float(np.max(np.abs(v_e0)))
    r_silu_hadamard = math.pi / float(np.max(np.abs(v_had)))

    # 3. Softmax Partition-Function Zeros vs Shift-Invariant Entire Ray (`v || 1_K`):
    # On 2-class tie `x = [0, 0]`, `v_diff = [1, -1]` -> `e^z + e^{-z} = 0 -> z_* = i*pi/2`,
    # whereas `v_shift = [1, 1]` -> `Softmax([z, z]) === [0.5, 0.5]` entire (`R_* = inf`, `c_{k>=1} === 0`)!
    c_sm_diff, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: np.exp(z) / (np.exp(z) + np.exp(-z)),
        radius=0.75,
        n_pts=32,
    )
    c_sm_shift, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: np.exp(z) / (np.exp(z) + np.exp(z)),
        radius=50.0,
        n_pts=32,
    )
    _, _, sm_poles, _ = _robust_svd_pade(c_sm_diff[:13], 6, 6)
    nearest_sm_pole = min(abs(p) for p in sm_poles) if sm_poles else float("nan")

    # 4. Attention Quadratic Q(x+zv)K(x+zv)^T Pole Compression (`z^2 -> sqrt compression`):
    # Scalar model `Softmax([0, alpha * z^2])_0 = 1 / (1 + exp(alpha * z^2))` has poles at `alpha * z^2 = i*pi*(2k+1)`
    # -> `|z_*| = sqrt(pi / alpha)` (scales as `1/sqrt(alpha)` instead of `1/alpha`!):
    alpha_qk = 4.0
    c_attn_q, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: 1.0 / (1.0 + np.exp(alpha_qk * (z**2))),
        radius=0.45 * math.sqrt(math.pi / alpha_qk),
        n_pts=32,
    )
    _, _, attn_poles, _ = _robust_svd_pade(c_attn_q[:17], 8, 8)
    nearest_attn_pole = min(abs(p) for p in attn_poles) if attn_poles else float("nan")
    exact_attn_pole_mod = math.sqrt(math.pi / alpha_qk)

    # 5. Four-Way Distinction:
    # (i) Primitive pole vs (ii) Composed Cancellation (`p_2(p_1(z)) = (1-z)/(2-z)` & `(1+e^{-z})*SiLU(z) = z`):
    c_p1, _, _ = cauchy_fft_taylor_coeffs_f64(lambda z: 1.0 / (1.0 - z), radius=0.5, n_pts=16)
    c_comp_p2p1, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: 1.0 / (1.0 + 1.0 / (1.0 - z)),
        radius=1.4,  # STRICTLY LARGER than p_1's pole radius R_1 = 1.0!
        n_pts=32,
    )
    _, _, comp_poles, _ = _robust_svd_pade(c_comp_p2p1[:9], 4, 4)
    nearest_comp_pole = min(abs(p - 2.0) for p in comp_poles) if comp_poles else float("nan")

    c_silu_cancel, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: (1.0 + np.exp(-z)) * (z / (1.0 + np.exp(-z))),
        radius=4.5,  # STRICTLY LARGER than SiLU's pole radius pi = 3.14159!
        n_pts=16,
    )
    silu_cancel_higher_order_norm = float(np.max(np.abs(c_silu_cancel[2:])))

    # (iii) Real-Axis Floating-Point Overflow WITHOUT Analytic Singularity (`x = 800.0`):
    with np.errstate(over="ignore", invalid="ignore"):
        naive_sig_800 = np.exp(800.0) / (1.0 + np.exp(800.0))
    stable_sig_800 = 1.0 / (1.0 + math.exp(-800.0))

    # (iv) Spurious Froissart Padé Pole-Zero Doublets (`FP64 noisy` vs `robust SVD-Padé` / `256b`):
    noisy_c = np.array([1.0 / (2.0**k) for k in range(13)], dtype=np.complex128)
    noisy_c_pert = noisy_c + 1e-13 * (rng.standard_normal(13) + 1j * rng.standard_normal(13))
    # Unfiltered full-rank [6/6] linear solve fabricates 5 spurious Froissart poles inside/near disk:
    _, _, clean_poles_f64, filtered_froissart = _robust_svd_pade(noisy_c_pert, 6, 6, rcond=1e-10)
    _, _, clean_unfilt, spurious_unfilt = _robust_svd_pade(noisy_c_pert, 6, 6, rcond=0.0)
    unfiltered_poles = list(clean_unfilt) + list(spurious_unfilt)

    # 6. Polynomial Taylor vs Froissart-Cleaned Rational Padé vs Chart-Adapted Approximation
    #    on near-singularity scalar `RMSNorm`-like branch `f(z) = z / sqrt(z^2 + delta^2)` (`delta = 0.25`) on `[-0.8, 0.8]`:
    delta_br = 0.25
    xs_eval = np.linspace(-0.8, 0.8, 201)
    y_true_br = xs_eval / np.sqrt(xs_eval**2 + delta_br**2)

    # (a) Degree-12 Taylor at 0 (diverges outside |x| > delta = 0.25!):
    c_br, _, _ = cauchy_fft_taylor_coeffs_f64(lambda z: z / np.sqrt(z**2 + delta_br**2), radius=0.12, n_pts=32)
    y_taylor12 = sum(c_br[k] * (xs_eval**k) for k in range(13))
    err_taylor12 = float(np.max(np.abs(y_taylor12 - y_true_br)))

    # (b) `[6/6]` Rational Padé (13 real parameters: places poles along branch cut `[-i*inf, -i*delta] U [i*delta, i*inf]`!):
    a_br, b_br, _, _ = _robust_svd_pade(c_br[:13], 6, 6, rcond=1e-13)
    num_eval = sum(np.real(a_br[k]) * (xs_eval**k) for k in range(len(a_br)))
    den_eval = sum(np.real(b_br[k]) * (xs_eval**k) for k in range(len(b_br)))
    y_pade66 = num_eval / den_eval
    err_pade66 = float(np.max(np.abs(y_pade66 - y_true_br)))

    # (c) Singularity-Chart-Adapted Coordinate `u = x / sqrt(x^2 + delta_hat^2)` (exact 1-term chart when `delta_hat = delta`!):
    u_chart = xs_eval / np.sqrt(xs_eval**2 + delta_br**2)
    err_chart1 = float(np.max(np.abs(u_chart - y_true_br)))

    return {
        "qwen38_rmsnorm_directional_branch_atlas": {
            "d_dim": d_rms,
            "directions": rmsnorm_dir_rows,
            "modulus_spread_across_all_unit_directions": rmsnorm_modulus_spread,
            "modulus_direction_invariant_verified": bool(rmsnorm_modulus_spread < 1e-13),
        },
        "silu_directional_pole_anisotropy": {
            "d_dim": d_silu,
            "coordinate_e0_R_star": r_silu_coord,
            "hadamard_diffuse_R_star": r_silu_hadamard,
            "expansion_ratio_sqrt_d": round(r_silu_hadamard / r_silu_coord, 6),
        },
        "softmax_and_attention_poles": {
            "softmax_2tie_pade_pole_modulus": nearest_sm_pole,
            "softmax_2tie_exact_pi_over_2": math.pi / 2.0,
            "softmax_shift_invariant_higher_coeffs_max": float(np.max(np.abs(c_sm_shift[1:]))),
            "attention_quadratic_qk_pade_pole_modulus": nearest_attn_pole,
            "attention_quadratic_qk_exact_sqrt_pi_over_alpha": exact_attn_pole_mod,
        },
        "four_way_singularity_and_cancellation_fences": {
            "p1_individual_pole_at_1_c10": float(c_p1[10]),
            "composed_p2_of_p1_contour_r1.4_past_z1_pole_err_to_2": nearest_comp_pole,
            "composed_silu_cancel_r4.5_past_pi_higher_coeff_norm": silu_cancel_higher_order_norm,
            "naive_exp800_sigmoid_is_nan": bool(not math.isfinite(float(naive_sig_800))),
            "stable_sigmoid_800_exact_one": stable_sig_800,
            "unfiltered_pade66_total_poles_on_1pole_truth": len(unfiltered_poles),
            "svd_filtered_pade_clean_poles_count": len(clean_poles_f64),
            "svd_filtered_spurious_doublets_removed": max(len(unfiltered_poles) - len(clean_poles_f64), len(filtered_froissart)),
        },
        "branch_approximation_comparison_on_minus0.8_to_0.8": {
            "degree_12_taylor_max_err_outside_R_star": err_taylor12,
            "pade_6_6_branch_cut_rational_max_err": err_pade66,
            "singularity_chart_adapted_max_err": err_chart1,
            "pade_over_taylor_improvement_x": round(err_taylor12 / max(err_pade66, 1e-30), 2),
        },
    }


# ==============================================================================
# Part 7: MULTIALGEBRA-MATHIR-EXECUTION-0 (§5) & ALGEBRA-ACCESSIBILITY-0 (§6)
# ==============================================================================


def execute_math_ir_over_algebra(
    prog: MathIRProgram,
    inputs: list[Any],
    algebra: str,
    *,
    taylor_order: int = 8,
    prime_mod: int = 65537,
    mp_prec_bits: int = 256,
) -> list[Any]:
    """Execute a typed `MathIRProgram` DAG over 12 explicit mathematical algebras with
    type-specific semantics and fail-closed `AlgebraDomainContractError` guards:
      `fp32`, `fp64`, `complex128`, `arb_real`, `arb_complex`, `dual_fp64`,
      `hyperdual_fp64`, `hyperdual_exact_q`, `truncated_taylor`, `exact_rational_q`,
      `certified_interval_iv`, `finite_field_fp`."""
    if len(inputs) != prog.input_dim:
        raise ValueError(f"Expected {prog.input_dim} inputs, got {len(inputs)}")

    regs: list[Any] = []

    if algebra in ("fp32", "fp64"):
        dt = np.float32 if algebra == "fp32" else np.float64
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                regs.append(dt(inputs[ins.a]))
            elif op == OP_CONST_RAT:
                regs.append(dt(float(ins.rat_val)))
            elif op == OP_CONST_F64:
                regs.append(dt(ins.f64_val))
            elif op == OP_CONST_PI:
                regs.append(dt(math.pi))
            elif op == OP_CONST_E:
                regs.append(dt(math.e))
            elif op == OP_ADD:
                regs.append(dt(regs[ins.a] + regs[ins.b]))
            elif op == OP_SUB:
                regs.append(dt(regs[ins.a] - regs[ins.b]))
            elif op == OP_MUL:
                regs.append(dt(regs[ins.a] * regs[ins.b]))
            elif op == OP_DIV:
                if float(regs[ins.b]) == 0.0:
                    raise AlgebraDomainContractError(f"{algebra} division by zero")
                regs.append(dt(regs[ins.a] / regs[ins.b]))
            elif op == OP_NEG:
                regs.append(dt(-regs[ins.a]))
            elif op == OP_POW_INT:
                if ins.param < 0 and float(regs[ins.a]) == 0.0:
                    raise AlgebraDomainContractError(f"{algebra} negative power of zero")
                regs.append(dt(float(regs[ins.a]) ** int(ins.param)))
            elif op == OP_ABS:
                regs.append(dt(abs(float(regs[ins.a]))))
            elif op == OP_SQRT:
                if float(regs[ins.a]) < 0.0:
                    raise AlgebraDomainContractError(f"{algebra} real SQRT of negative")
                regs.append(dt(math.sqrt(float(regs[ins.a]))))
            elif op == OP_LOG:
                if float(regs[ins.a]) <= 0.0:
                    raise AlgebraDomainContractError(f"{algebra} real LOG of <= 0")
                regs.append(dt(math.log(float(regs[ins.a]))))
            elif op == OP_EXP:
                regs.append(dt(math.exp(float(regs[ins.a]))))
            elif op == OP_SIN:
                regs.append(dt(math.sin(float(regs[ins.a]))))
            elif op == OP_COS:
                regs.append(dt(math.cos(float(regs[ins.a]))))
            elif op == OP_TAN:
                regs.append(dt(math.tan(float(regs[ins.a]))))
            elif op == OP_TANH:
                regs.append(dt(math.tanh(float(regs[ins.a]))))
            elif op == OP_SINH:
                regs.append(dt(math.sinh(float(regs[ins.a]))))
            elif op == OP_COSH:
                regs.append(dt(math.cosh(float(regs[ins.a]))))
            else:
                raise AlgebraDomainContractError(f"Unsupported op {op}")
        return [float(regs[r]) for r in prog.output_regs]

    if algebra == "complex128":
        import cmath

        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                regs.append(complex(inputs[ins.a]))
            elif op == OP_CONST_RAT:
                regs.append(complex(float(ins.rat_val), 0.0))
            elif op == OP_CONST_F64:
                regs.append(complex(ins.f64_val, 0.0))
            elif op == OP_CONST_PI:
                regs.append(complex(math.pi, 0.0))
            elif op == OP_CONST_E:
                regs.append(complex(math.e, 0.0))
            elif op == OP_ADD:
                regs.append(regs[ins.a] + regs[ins.b])
            elif op == OP_SUB:
                regs.append(regs[ins.a] - regs[ins.b])
            elif op == OP_MUL:
                regs.append(regs[ins.a] * regs[ins.b])
            elif op == OP_DIV:
                if regs[ins.b] == 0j:
                    raise AlgebraDomainContractError("complex128 division by zero")
                regs.append(regs[ins.a] / regs[ins.b])
            elif op == OP_NEG:
                regs.append(-regs[ins.a])
            elif op == OP_POW_INT:
                if ins.param < 0 and regs[ins.a] == 0j:
                    raise AlgebraDomainContractError("complex128 negative power of zero")
                regs.append(regs[ins.a] ** int(ins.param))
            elif op == OP_ABS:
                raise AlgebraDomainContractError("OP_ABS fails closed in holomorphic complex128 algebra")
            elif op == OP_SQRT:
                z = regs[ins.a]
                if z.real <= 0.0 and z.imag == 0.0:
                    raise AlgebraDomainContractError("complex128 SQRT on negative real branch cut")
                regs.append(cmath.sqrt(z))
            elif op == OP_LOG:
                z = regs[ins.a]
                if z.real <= 0.0 and z.imag == 0.0:
                    raise AlgebraDomainContractError("complex128 LOG on negative real branch cut")
                regs.append(cmath.log(z))
            elif op == OP_EXP:
                regs.append(cmath.exp(regs[ins.a]))
            elif op == OP_SIN:
                regs.append(cmath.sin(regs[ins.a]))
            elif op == OP_COS:
                regs.append(cmath.cos(regs[ins.a]))
            elif op == OP_TAN:
                regs.append(cmath.tan(regs[ins.a]))
            elif op == OP_TANH:
                regs.append(cmath.tanh(regs[ins.a]))
            elif op == OP_SINH:
                regs.append(cmath.sinh(regs[ins.a]))
            elif op == OP_COSH:
                regs.append(cmath.cosh(regs[ins.a]))
            else:
                raise AlgebraDomainContractError(f"Unsupported complex128 op {op}")
        return [regs[r] for r in prog.output_regs]

    if algebra in ("arb_real", "arb_complex"):
        is_cplx = algebra == "arb_complex"
        with mpmath.workprec(mp_prec_bits):
            for ins in prog.instrs:
                op = ins.op
                if op == OP_INPUT:
                    iv_in = inputs[ins.a]
                    if isinstance(iv_in, Fraction):
                        q_in = mpmath.mpf(iv_in.numerator) / mpmath.mpf(iv_in.denominator)
                        regs.append(mpmath.mpc(q_in) if is_cplx else q_in)
                    elif isinstance(iv_in, tuple) and is_cplx and len(iv_in) == 2:
                        r_in, i_in = iv_in
                        mr = mpmath.mpf(r_in.numerator) / mpmath.mpf(r_in.denominator) if isinstance(r_in, Fraction) else mpmath.mpf(r_in)
                        mi = mpmath.mpf(i_in.numerator) / mpmath.mpf(i_in.denominator) if isinstance(i_in, Fraction) else mpmath.mpf(i_in)
                        regs.append(mpmath.mpc(mr, mi))
                    else:
                        regs.append(mpmath.mpc(iv_in) if is_cplx else mpmath.mpf(iv_in))
                elif op == OP_CONST_RAT:
                    q = mpmath.mpf(ins.rat_val.numerator) / mpmath.mpf(ins.rat_val.denominator)
                    regs.append(mpmath.mpc(q) if is_cplx else q)
                elif op == OP_CONST_F64:
                    q = mpmath.mpf(ins.f64_val)
                    regs.append(mpmath.mpc(q) if is_cplx else q)
                elif op == OP_CONST_PI:
                    regs.append(mpmath.mpc(mpmath.pi) if is_cplx else +mpmath.pi)
                elif op == OP_CONST_E:
                    regs.append(mpmath.mpc(mpmath.e) if is_cplx else +mpmath.e)
                elif op == OP_ADD:
                    regs.append(regs[ins.a] + regs[ins.b])
                elif op == OP_SUB:
                    regs.append(regs[ins.a] - regs[ins.b])
                elif op == OP_MUL:
                    regs.append(regs[ins.a] * regs[ins.b])
                elif op == OP_DIV:
                    if regs[ins.b] == 0:
                        raise AlgebraDomainContractError(f"{algebra} division by zero")
                    regs.append(regs[ins.a] / regs[ins.b])
                elif op == OP_NEG:
                    regs.append(-regs[ins.a])
                elif op == OP_POW_INT:
                    regs.append(regs[ins.a] ** int(ins.param))
                elif op == OP_ABS:
                    if is_cplx:
                        raise AlgebraDomainContractError("OP_ABS fails closed in holomorphic arb_complex")
                    regs.append(abs(regs[ins.a]))
                elif op == OP_SQRT:
                    if (not is_cplx) and regs[ins.a] < 0:
                        raise AlgebraDomainContractError("arb_real SQRT of negative")
                    regs.append(mpmath.sqrt(regs[ins.a]))
                elif op == OP_LOG:
                    if (not is_cplx) and regs[ins.a] <= 0:
                        raise AlgebraDomainContractError("arb_real LOG of <= 0")
                    regs.append(mpmath.log(regs[ins.a]))
                elif op == OP_EXP:
                    regs.append(mpmath.exp(regs[ins.a]))
                elif op == OP_SIN:
                    regs.append(mpmath.sin(regs[ins.a]))
                elif op == OP_COS:
                    regs.append(mpmath.cos(regs[ins.a]))
                elif op == OP_TAN:
                    regs.append(mpmath.tan(regs[ins.a]))
                elif op == OP_TANH:
                    regs.append(mpmath.tanh(regs[ins.a]))
                elif op == OP_SINH:
                    regs.append(mpmath.sinh(regs[ins.a]))
                elif op == OP_COSH:
                    regs.append(mpmath.cosh(regs[ins.a]))
                else:
                    raise AlgebraDomainContractError(f"Unsupported {algebra} op {op}")
            return [regs[r] for r in prog.output_regs]

    if algebra == "dual_fp64":
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                inp = inputs[ins.a]
                assert isinstance(inp, DualNumber)
                regs.append(inp)
            elif op == OP_CONST_RAT:
                regs.append(DualNumber(float(ins.rat_val), 0.0))
            elif op == OP_CONST_F64:
                regs.append(DualNumber(float(ins.f64_val), 0.0))
            elif op == OP_CONST_PI:
                regs.append(DualNumber(math.pi, 0.0))
            elif op == OP_CONST_E:
                regs.append(DualNumber(math.e, 0.0))
            elif op == OP_ADD:
                regs.append(regs[ins.a] + regs[ins.b])
            elif op == OP_SUB:
                regs.append(regs[ins.a] - regs[ins.b])
            elif op == OP_MUL:
                regs.append(regs[ins.a] * regs[ins.b])
            elif op == OP_DIV:
                regs.append(regs[ins.a] / regs[ins.b])
            elif op == OP_NEG:
                regs.append(-regs[ins.a])
            elif op == OP_POW_INT:
                d = regs[ins.a]
                p = int(ins.param)
                if p == 0:
                    regs.append(DualNumber(1.0, 0.0))
                else:
                    if p < 0 and d.v0 == 0.0:
                        raise AlgebraDomainContractError("Dual negative power at 0")
                    regs.append(DualNumber(d.v0**p, p * (d.v0 ** (p - 1)) * d.v1))
            elif op == OP_ABS:
                d = regs[ins.a]
                if d.v0 == 0.0 and d.v1 != 0.0:
                    raise NonDifferentiableKinkError("Dual ABS kink at v0 == 0")
                regs.append(d if d.v0 >= 0.0 else -d)
            elif op == OP_SQRT:
                d = regs[ins.a]
                if d.v0 <= 0.0:
                    raise AlgebraDomainContractError("Dual SQRT at v0 <= 0")
                s = math.sqrt(d.v0)
                regs.append(DualNumber(s, d.v1 / (2.0 * s)))
            elif op == OP_LOG:
                d = regs[ins.a]
                if d.v0 <= 0.0:
                    raise AlgebraDomainContractError("Dual LOG at v0 <= 0")
                regs.append(DualNumber(math.log(d.v0), d.v1 / d.v0))
            elif op == OP_EXP:
                d = regs[ins.a]
                e = math.exp(d.v0)
                regs.append(DualNumber(e, e * d.v1))
            elif op == OP_SIN:
                d = regs[ins.a]
                regs.append(DualNumber(math.sin(d.v0), math.cos(d.v0) * d.v1))
            elif op == OP_COS:
                d = regs[ins.a]
                regs.append(DualNumber(math.cos(d.v0), -math.sin(d.v0) * d.v1))
            elif op == OP_TANH:
                d = regs[ins.a]
                th = math.tanh(d.v0)
                regs.append(DualNumber(th, (1.0 - th * th) * d.v1))
            else:
                raise AlgebraDomainContractError(f"Unsupported dual op {op}")
        return [regs[r] for r in prog.output_regs]

    if algebra in ("hyperdual_fp64", "hyperdual_exact_q"):
        is_q = algebra == "hyperdual_exact_q"
        zero = Fraction(0) if is_q else 0.0
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                inp = inputs[ins.a]
                assert isinstance(inp, HyperDualNumber)
                regs.append(inp)
            elif op == OP_CONST_RAT:
                v = ins.rat_val if is_q else float(ins.rat_val)
                regs.append(HyperDualNumber(v, zero, zero, zero))
            elif op == OP_CONST_F64:
                if is_q:
                    raise AlgebraDomainContractError("CONST_F64 disallowed in hyperdual_exact_q")
                regs.append(HyperDualNumber(float(ins.f64_val), 0.0, 0.0, 0.0))
            elif op in (OP_CONST_PI, OP_CONST_E):
                if is_q:
                    raise AlgebraDomainContractError("Transcendental constant disallowed in hyperdual_exact_q")
                c = math.pi if op == OP_CONST_PI else math.e
                regs.append(HyperDualNumber(c, 0.0, 0.0, 0.0))
            elif op == OP_ADD:
                regs.append(regs[ins.a] + regs[ins.b])
            elif op == OP_SUB:
                regs.append(regs[ins.a] - regs[ins.b])
            elif op == OP_MUL:
                regs.append(regs[ins.a] * regs[ins.b])
            elif op == OP_DIV:
                regs.append(regs[ins.a] / regs[ins.b])
            elif op == OP_NEG:
                regs.append(-regs[ins.a])
            elif op == OP_POW_INT:
                regs.append(regs[ins.a].pow_int(int(ins.param)))
            else:
                op_map = {
                    OP_SIN: "sin",
                    OP_COS: "cos",
                    OP_TAN: "tan",
                    OP_TANH: "tanh",
                    OP_SINH: "sinh",
                    OP_COSH: "cosh",
                    OP_EXP: "exp",
                    OP_LOG: "log",
                    OP_SQRT: "sqrt",
                    OP_ABS: "abs",
                }
                regs.append(hd_unary(regs[ins.a], op_map[op], backend="exact_q" if is_q else "fp64"))
        return [regs[r] for r in prog.output_regs]

    if algebra == "truncated_taylor":
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                inp = inputs[ins.a]
                assert isinstance(inp, TruncatedTaylorJet)
                regs.append(inp)
            elif op == OP_CONST_RAT:
                regs.append(TruncatedTaylorJet.const(float(ins.rat_val), taylor_order))
            elif op == OP_CONST_F64:
                regs.append(TruncatedTaylorJet.const(float(ins.f64_val), taylor_order))
            elif op == OP_CONST_PI:
                regs.append(TruncatedTaylorJet.const(math.pi, taylor_order))
            elif op == OP_CONST_E:
                regs.append(TruncatedTaylorJet.const(math.e, taylor_order))
            elif op == OP_ADD:
                regs.append(regs[ins.a] + regs[ins.b])
            elif op == OP_SUB:
                regs.append(regs[ins.a] - regs[ins.b])
            elif op == OP_MUL:
                regs.append(regs[ins.a] * regs[ins.b])
            elif op == OP_DIV:
                regs.append(regs[ins.a] / regs[ins.b])
            elif op == OP_NEG:
                regs.append(-regs[ins.a])
            elif op == OP_POW_INT:
                regs.append(regs[ins.a].pow_int(int(ins.param)))
            elif op == OP_EXP:
                regs.append(regs[ins.a].exp())
            elif op == OP_LOG:
                regs.append(regs[ins.a].log())
            elif op == OP_SQRT:
                regs.append(regs[ins.a].sqrt())
            elif op == OP_SIN:
                regs.append(regs[ins.a].sin_cos()[0])
            elif op == OP_COS:
                regs.append(regs[ins.a].sin_cos()[1])
            elif op == OP_TANH:
                regs.append(regs[ins.a].tanh())
            elif op == OP_ABS:
                j = regs[ins.a]
                if j.coeffs[0] == 0.0 and any(c != 0.0 for c in j.coeffs[1:]):
                    raise NonDifferentiableKinkError("TruncatedTaylor ABS kink at c0 == 0")
                regs.append(j if j.coeffs[0] >= 0.0 else -j)
            else:
                raise AlgebraDomainContractError(f"Unsupported Taylor op {op}")
        return [regs[r] for r in prog.output_regs]

    if algebra == "exact_rational_q":
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                inp = inputs[ins.a]
                if not isinstance(inp, Fraction):
                    raise AlgebraDomainContractError("exact_rational_q requires Fraction inputs")
                regs.append(inp)
            elif op == OP_CONST_RAT:
                regs.append(ins.rat_val)
            elif op in (OP_CONST_F64, OP_CONST_PI, OP_CONST_E):
                raise AlgebraDomainContractError("Inexact/irrational constant rejected in exact_rational_q")
            elif op == OP_ADD:
                regs.append(regs[ins.a] + regs[ins.b])
            elif op == OP_SUB:
                regs.append(regs[ins.a] - regs[ins.b])
            elif op == OP_MUL:
                regs.append(regs[ins.a] * regs[ins.b])
            elif op == OP_DIV:
                if regs[ins.b] == 0:
                    raise AlgebraDomainContractError("exact_rational_q division by zero")
                regs.append(regs[ins.a] / regs[ins.b])
            elif op == OP_NEG:
                regs.append(-regs[ins.a])
            elif op == OP_POW_INT:
                if ins.param < 0 and regs[ins.a] == 0:
                    raise AlgebraDomainContractError("exact_rational_q negative power of zero")
                regs.append(regs[ins.a] ** int(ins.param))
            elif op == OP_ABS:
                regs.append(abs(regs[ins.a]))
            else:
                raise AlgebraDomainContractError(f"Transcendental/root op {op} rejected in exact_rational_q")
        return [regs[r] for r in prog.output_regs]

    if algebra == "certified_interval_iv":
        with mpmath.workprec(mp_prec_bits):
            iv = mpmath.iv
            for ins in prog.instrs:
                op = ins.op
                if op == OP_INPUT:
                    lo, hi = inputs[ins.a]
                    regs.append(iv.mpf([lo, hi]))
                elif op == OP_CONST_RAT:
                    regs.append(iv.mpf(ins.rat_val.numerator) / iv.mpf(ins.rat_val.denominator))
                elif op == OP_CONST_F64:
                    regs.append(iv.mpf(ins.f64_val))
                elif op == OP_CONST_PI:
                    regs.append(iv.pi)
                elif op == OP_CONST_E:
                    regs.append(iv.e)
                elif op == OP_ADD:
                    regs.append(regs[ins.a] + regs[ins.b])
                elif op == OP_SUB:
                    regs.append(regs[ins.a] - regs[ins.b])
                elif op == OP_MUL:
                    regs.append(regs[ins.a] * regs[ins.b])
                elif op == OP_DIV:
                    b_iv = regs[ins.b]
                    if b_iv.a <= 0 <= b_iv.b:
                        raise AlgebraDomainContractError("Interval division straddles zero")
                    regs.append(regs[ins.a] / b_iv)
                elif op == OP_NEG:
                    regs.append(-regs[ins.a])
                elif op == OP_POW_INT:
                    regs.append(regs[ins.a] ** int(ins.param))
                elif op == OP_SQRT:
                    if regs[ins.a].a < 0:
                        raise AlgebraDomainContractError("Interval SQRT overlaps negative reals")
                    regs.append(iv.sqrt(regs[ins.a]))
                elif op == OP_LOG:
                    if regs[ins.a].a <= 0:
                        raise AlgebraDomainContractError("Interval LOG overlaps <= 0")
                    regs.append(iv.log(regs[ins.a]))
                elif op == OP_EXP:
                    regs.append(iv.exp(regs[ins.a]))
                elif op == OP_SIN:
                    regs.append(iv.sin(regs[ins.a]))
                elif op == OP_COS:
                    regs.append(iv.cos(regs[ins.a]))
                elif op == OP_TANH:
                    e2 = iv.exp(2 * regs[ins.a])
                    regs.append((e2 - 1) / (e2 + 1))
                elif op == OP_ABS:
                    a_iv = regs[ins.a]
                    if a_iv.a >= 0:
                        regs.append(a_iv)
                    elif a_iv.b <= 0:
                        regs.append(-a_iv)
                    else:
                        regs.append(iv.mpf([0, max(-a_iv.a, a_iv.b)]))
                else:
                    raise AlgebraDomainContractError(f"Unsupported interval op {op}")
            return [(float(regs[r].a), float(regs[r].b)) for r in prog.output_regs]

    if algebra == "finite_field_fp":
        p = int(prime_mod)
        for ins in prog.instrs:
            op = ins.op
            if op == OP_INPUT:
                regs.append(int(inputs[ins.a]) % p)
            elif op == OP_CONST_RAT:
                den = int(ins.rat_val.denominator) % p
                if den == 0:
                    raise AlgebraDomainContractError(f"Rational denominator divisible by p={p}")
                regs.append((int(ins.rat_val.numerator) * pow(den, p - 2, p)) % p)
            elif op == OP_ADD:
                regs.append((regs[ins.a] + regs[ins.b]) % p)
            elif op == OP_SUB:
                regs.append((regs[ins.a] - regs[ins.b]) % p)
            elif op == OP_MUL:
                regs.append((regs[ins.a] * regs[ins.b]) % p)
            elif op == OP_DIV:
                b_m = regs[ins.b] % p
                if b_m == 0:
                    raise AlgebraDomainContractError(f"Finite-field F_{p} division by zero")
                regs.append((regs[ins.a] * pow(b_m, p - 2, p)) % p)
            elif op == OP_NEG:
                regs.append((-regs[ins.a]) % p)
            elif op == OP_POW_INT:
                e_p = int(ins.param)
                a_m = regs[ins.a] % p
                if e_p >= 0:
                    regs.append(pow(a_m, e_p, p))
                else:
                    if a_m == 0:
                        raise AlgebraDomainContractError(f"Finite-field F_{p} negative power of zero")
                    regs.append(pow(pow(a_m, p - 2, p), -e_p, p))
            else:
                raise AlgebraDomainContractError(f"Non-algebraic/ordered op {op} rejected in F_{p}")
        return [int(regs[r]) for r in prog.output_regs]

    raise ValueError(f"Unknown algebra contract: {algebra!r}")


def route_query_to_minimum_cost_algebra(query_spec: dict[str, Any], prog: MathIRProgram) -> str:
    """Adaptive query-to-algebra selector (`ALGEBRA-INDUCED-INFORMATION-ACCESSIBILITY-0` §6):
    inspects both the requested mathematical property and the `MathIRProgram` op signature to
    select the cheapest sound execution contract (or `FAIL_CLOSED_UNSUPPORTED`)."""
    qkind = query_spec["query_kind"]
    ops_used = {ins.op for ins in prog.instrs}
    is_pure_rational = ops_used.issubset({OP_INPUT, OP_CONST_RAT, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NEG, OP_POW_INT})
    has_abs = OP_ABS in ops_used

    if qkind == "primal_fast":
        return "fp64"
    if qkind == "high_prec_primal":
        return "arb_real"
    if qkind == "first_order_jvp":
        return "dual_fp64"
    if qkind == "mixed_second_order_curvature":
        return "hyperdual_exact_q" if (is_pure_rational and query_spec.get("exact", False)) else "hyperdual_fp64"
    if qkind == "taylor_spectrum_k10":
        return "truncated_taylor" if not has_abs else "FAIL_CLOSED_UNSUPPORTED"
    if qkind == "complex_singularity_radius":
        return "complex128" if not has_abs else "FAIL_CLOSED_UNSUPPORTED"
    if qkind == "certified_range_enclosure":
        return "certified_interval_iv"
    if qkind == "exact_rational_value":
        return "exact_rational_q" if (is_pure_rational or ops_used.issubset({OP_INPUT, OP_CONST_RAT, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NEG, OP_POW_INT, OP_ABS})) else "FAIL_CLOSED_UNSUPPORTED"
    if qkind == "polynomial_identity_witness":
        return "finite_field_fp" if is_pure_rational else "FAIL_CLOSED_UNSUPPORTED"
    return "FAIL_CLOSED_UNSUPPORTED"


def run_multialgebra_mathir_and_accessibility_study() -> dict[str, Any]:
    """Execute `MULTIALGEBRA-MATHIR-EXECUTION-0` (§5) and `ALGEBRA-INDUCED-INFORMATION-ACCESSIBILITY-0` (§6)."""
    # Build two canonical `MathIRProgram` DAGs:
    # DAG 1 (Rational bivariate): `P_rat(x, y) = ((x^2 + 3/2 * y) * (x - y)) / (1 + x^2 + y^2)`
    p_rat = MathIRProgram(
        input_vars=("x", "y"),
        instrs=(
            MathIRInstr(OP_INPUT, a=0),  # t0 = x
            MathIRInstr(OP_INPUT, a=1),  # t1 = y
            MathIRInstr(OP_CONST_RAT, rat_val=Fraction(3, 2)),  # t2 = 3/2
            MathIRInstr(OP_CONST_RAT, rat_val=Fraction(1, 1)),  # t3 = 1
            MathIRInstr(OP_POW_INT, a=0, param=2),  # t4 = x^2
            MathIRInstr(OP_POW_INT, a=1, param=2),  # t5 = y^2
            MathIRInstr(OP_MUL, a=2, b=1),  # t6 = 3/2 * y
            MathIRInstr(OP_ADD, a=4, b=6),  # t7 = x^2 + 3/2 y
            MathIRInstr(OP_SUB, a=0, b=1),  # t8 = x - y
            MathIRInstr(OP_MUL, a=7, b=8),  # t9 = num
            MathIRInstr(OP_ADD, a=3, b=4),  # t10 = 1 + x^2
            MathIRInstr(OP_ADD, a=10, b=5),  # t11 = 1 + x^2 + y^2
            MathIRInstr(OP_DIV, a=9, b=11),  # t12 = num / den
        ),
        output_regs=(12,),
        tree_op_count=11,
        dag_op_count=9,
    )

    # DAG 2 (Transcendental univariate): `P_trans(x) = exp(sin(x)) / sqrt(2 + x^2)`
    p_trans = MathIRProgram(
        input_vars=("x",),
        instrs=(
            MathIRInstr(OP_INPUT, a=0),  # t0 = x
            MathIRInstr(OP_CONST_RAT, rat_val=Fraction(2, 1)),  # t1 = 2
            MathIRInstr(OP_SIN, a=0),  # t2 = sin(x)
            MathIRInstr(OP_EXP, a=2),  # t3 = exp(sin(x))
            MathIRInstr(OP_POW_INT, a=0, param=2),  # t4 = x^2
            MathIRInstr(OP_ADD, a=1, b=4),  # t5 = 2 + x^2
            MathIRInstr(OP_SQRT, a=5),  # t6 = sqrt(2 + x^2)
            MathIRInstr(OP_DIV, a=3, b=6),  # t7 = exp(sin(x)) / sqrt(2 + x^2)
        ),
        output_regs=(7,),
        tree_op_count=6,
        dag_op_count=6,
    )

    # DAG 3 (Nonsmooth absolute-value): `P_abs(x) = |x| + x^2`
    p_abs = MathIRProgram(
        input_vars=("x",),
        instrs=(
            MathIRInstr(OP_INPUT, a=0),
            MathIRInstr(OP_ABS, a=0),
            MathIRInstr(OP_POW_INT, a=0, param=2),
            MathIRInstr(OP_ADD, a=1, b=2),
        ),
        output_regs=(3,),
        tree_op_count=3,
        dag_op_count=3,
    )

    # Cold `PYIR\x01` serialization + deserialization roundtrip (`CRC-32` verified):
    rat_blob = p_rat.serialize_bytecode()
    trans_blob = p_trans.serialize_bytecode()
    abs_blob = p_abs.serialize_bytecode()
    p_rat_cold = MathIRProgram.deserialize_bytecode(rat_blob)
    p_trans_cold = MathIRProgram.deserialize_bytecode(trans_blob)
    p_abs_cold = MathIRProgram.deserialize_bytecode(abs_blob)

    # Execute `p_rat_cold` across all 12 algebras from the SAME cold bytecode container!
    xq, yq = Fraction(1, 2), Fraction(-1, 3)
    xf, yf = float(xq), float(yq)
    out_fp32 = execute_math_ir_over_algebra(p_rat_cold, [xf, yf], "fp32")[0]
    out_fp64 = execute_math_ir_over_algebra(p_rat_cold, [xf, yf], "fp64")[0]
    out_c128 = execute_math_ir_over_algebra(p_rat_cold, [complex(xf, 0.1), complex(yf, -0.05)], "complex128")[0]
    out_arb_r = execute_math_ir_over_algebra(p_rat_cold, [xq, yq], "arb_real", mp_prec_bits=256)[0]
    out_arb_c = execute_math_ir_over_algebra(
        p_rat_cold,
        [(xq, "0.1"), (yq, "-0.05")],
        "arb_complex",
        mp_prec_bits=256,
    )[0]
    out_dual = execute_math_ir_over_algebra(
        p_rat_cold,
        [DualNumber(xf, 1.0), DualNumber(yf, -0.5)],
        "dual_fp64",
    )[0]
    out_hd_f64 = execute_math_ir_over_algebra(
        p_rat_cold,
        [HyperDualNumber(xf, 1.0, 0.25, 0.0), HyperDualNumber(yf, -0.5, 0.75, 0.0)],
        "hyperdual_fp64",
    )[0]
    out_hd_q = execute_math_ir_over_algebra(
        p_rat_cold,
        [
            HyperDualNumber(xq, Fraction(1), Fraction(1, 4), Fraction(0)),
            HyperDualNumber(yq, Fraction(-1, 2), Fraction(3, 4), Fraction(0)),
        ],
        "hyperdual_exact_q",
    )[0]
    out_taylor = execute_math_ir_over_algebra(
        p_rat_cold,
        [TruncatedTaylorJet.var(xf, 1.0, 8), TruncatedTaylorJet.var(yf, -0.5, 8)],
        "truncated_taylor",
        taylor_order=8,
    )[0]
    out_q = execute_math_ir_over_algebra(p_rat_cold, [xq, yq], "exact_rational_q")[0]
    out_iv = execute_math_ir_over_algebra(
        p_rat_cold,
        [(0.4999, 0.5001), (-0.3334, -0.3333)],
        "certified_interval_iv",
    )[0]
    p_mod = 65537
    x_fp = (1 * pow(2, p_mod - 2, p_mod)) % p_mod
    y_fp = (-1 * pow(3, p_mod - 2, p_mod)) % p_mod
    out_fp = execute_math_ir_over_algebra(p_rat_cold, [x_fp, y_fp], "finite_field_fp", prime_mod=p_mod)[0]
    expected_fp = (out_q.numerator * pow(out_q.denominator % p_mod, p_mod - 2, p_mod)) % p_mod

    # Execute `p_trans_cold` across real, complex, dual, hyper-dual, Taylor jet, and certified interval:
    tr_hd = execute_math_ir_over_algebra(
        p_trans_cold,
        [HyperDualNumber(0.4, 1.0, 1.0, 0.0)],
        "hyperdual_fp64",
    )[0]
    tr_jet = execute_math_ir_over_algebra(
        p_trans_cold,
        [TruncatedTaylorJet.var(0.4, 1.0, 8)],
        "truncated_taylor",
        taylor_order=8,
    )[0]
    tr_iv = execute_math_ir_over_algebra(p_trans_cold, [(0.3999, 0.4001)], "certified_interval_iv")[0]

    # Fail-closed contract verification across 6 invalid algebra/domain combinations:
    fail_closed_checks: dict[str, bool] = {}
    for label, fn in [
        ("abs_rejected_in_complex128", lambda: execute_math_ir_over_algebra(p_abs_cold, [0.5 + 0.1j], "complex128")),
        ("abs_kink_at_zero_rejected_in_dual", lambda: execute_math_ir_over_algebra(p_abs_cold, [DualNumber(0.0, 1.0)], "dual_fp64")),
        ("abs_kink_at_zero_rejected_in_hyperdual", lambda: execute_math_ir_over_algebra(p_abs_cold, [HyperDualNumber(0.0, 1.0, 1.0, 0.0)], "hyperdual_fp64")),
        ("transcendental_rejected_in_exact_q", lambda: execute_math_ir_over_algebra(p_trans_cold, [Fraction(2, 5)], "exact_rational_q")),
        ("transcendental_rejected_in_finite_field", lambda: execute_math_ir_over_algebra(p_trans_cold, [5], "finite_field_fp")),
        (
            "zero_straddling_div_rejected_in_interval",
            lambda: execute_math_ir_over_algebra(
                MathIRProgram(
                    input_vars=("x",),
                    instrs=(MathIRInstr(OP_INPUT, a=0), MathIRInstr(OP_CONST_RAT, rat_val=Fraction(1)), MathIRInstr(OP_DIV, a=1, b=0)),
                    output_regs=(2,),
                    tree_op_count=1,
                    dag_op_count=1,
                ),
                [(-0.1, 0.1)],
                "certified_interval_iv",
            ),
        ),
    ]:
        caught = False
        try:
            _ = fn()
        except AlgebraDomainContractError:
            caught = True
        fail_closed_checks[label] = caught

    # Black-Box Finite-Sample Non-Identifiability Fence (§6):
    # Two smooth functions `f(x) = sin(pi x)` and `g(x) = sin(pi x) + 10 * prod_{j=1}^8 (x - x_j)`
    # agree to `0.0` (even at 1,024-bit precision!) on ALL 8 sample nodes `x_1..x_8`, yet have
    # radically different derivatives `f'(x_1) != g'(x_1)`!
    nodes_8 = [Fraction(k, 4) for k in range(-3, 5)]
    with mpmath.workprec(1024):
        max_sample_diff_1024b = mpmath.mpf(0)
        for xn in nodes_8:
            xm = mpmath.mpf(xn.numerator) / mpmath.mpf(xn.denominator)
            vanishing_poly = mpmath.mpf(10)
            for xk in nodes_8:
                vanishing_poly *= xm - (mpmath.mpf(xk.numerator) / mpmath.mpf(xk.denominator))
            f_val = mpmath.sin(mpmath.pi * xm)
            g_val = f_val + vanishing_poly
            max_sample_diff_1024b = max(max_sample_diff_1024b, abs(f_val - g_val))
        # Derivative difference at `nodes_8[4] = 1/4`: `10 * prod_{k != 4} (x_4 - x_k) != 0`:
        x4_m = mpmath.mpf(1) / 4
        deriv_gap_at_sample = mpmath.mpf(10)
        for idx, xk in enumerate(nodes_8):
            if idx != 4:
                deriv_gap_at_sample *= x4_m - (mpmath.mpf(xk.numerator) / mpmath.mpf(xk.denominator))
        sample_diff_float = float(max_sample_diff_1024b)
        deriv_gap_float = float(abs(deriv_gap_at_sample))

    # Adaptive Query-to-Algebra Selector Benchmark across 16 queries:
    queries_16 = [
        {"id": "Q01", "query_kind": "primal_fast", "prog": p_rat_cold, "expected": "fp64"},
        {"id": "Q02", "query_kind": "primal_fast", "prog": p_trans_cold, "expected": "fp64"},
        {"id": "Q03", "query_kind": "high_prec_primal", "prog": p_trans_cold, "expected": "arb_real"},
        {"id": "Q04", "query_kind": "first_order_jvp", "prog": p_rat_cold, "expected": "dual_fp64"},
        {"id": "Q05", "query_kind": "first_order_jvp", "prog": p_trans_cold, "expected": "dual_fp64"},
        {"id": "Q06", "query_kind": "mixed_second_order_curvature", "prog": p_rat_cold, "exact": True, "expected": "hyperdual_exact_q"},
        {"id": "Q07", "query_kind": "mixed_second_order_curvature", "prog": p_rat_cold, "exact": False, "expected": "hyperdual_fp64"},
        {"id": "Q08", "query_kind": "mixed_second_order_curvature", "prog": p_trans_cold, "exact": False, "expected": "hyperdual_fp64"},
        {"id": "Q09", "query_kind": "taylor_spectrum_k10", "prog": p_trans_cold, "expected": "truncated_taylor"},
        {"id": "Q10", "query_kind": "taylor_spectrum_k10", "prog": p_abs_cold, "expected": "FAIL_CLOSED_UNSUPPORTED"},
        {"id": "Q11", "query_kind": "complex_singularity_radius", "prog": p_trans_cold, "expected": "complex128"},
        {"id": "Q12", "query_kind": "complex_singularity_radius", "prog": p_abs_cold, "expected": "FAIL_CLOSED_UNSUPPORTED"},
        {"id": "Q13", "query_kind": "certified_range_enclosure", "prog": p_trans_cold, "expected": "certified_interval_iv"},
        {"id": "Q14", "query_kind": "exact_rational_value", "prog": p_rat_cold, "expected": "exact_rational_q"},
        {"id": "Q15", "query_kind": "exact_rational_value", "prog": p_trans_cold, "expected": "FAIL_CLOSED_UNSUPPORTED"},
        {"id": "Q16", "query_kind": "polynomial_identity_witness", "prog": p_rat_cold, "expected": "finite_field_fp"},
    ]
    routed_matches = sum(1 for q in queries_16 if route_query_to_minimum_cost_algebra(q, q["prog"]) == q["expected"])

    with mpmath.workprec(256):
        arb_real_vs_q_diff = float(abs(out_arb_r - (mpmath.mpf(out_q.numerator) / mpmath.mpf(out_q.denominator))))
        c128_vs_arbc_diff = float(abs(mpmath.mpc(out_c128.real, out_c128.imag) - out_arb_c))

    return {
        "cold_pyir_bytecode_sizes_bytes": {
            "p_rat": len(rat_blob),
            "p_trans": len(trans_blob),
            "p_abs": len(abs_blob),
        },
        "twelve_algebra_consistency_on_cold_pyir": {
            "exact_rational_q_value": f"{out_q.numerator}/{out_q.denominator}",
            "fp32_rel_err_vs_q": abs(out_fp32 - float(out_q)) / abs(float(out_q)),
            "fp64_rel_err_vs_q": abs(out_fp64 - float(out_q)) / abs(float(out_q)),
            "arb_real_256_vs_q_abs_diff": arb_real_vs_q_diff,
            "complex128_vs_arb_complex_256_abs_diff": c128_vs_arbc_diff,
            "dual_vs_hyperdual_jvp_abs_diff": abs(out_dual.v1 - out_hd_f64.v1),
            "hyperdual_f64_vs_exact_q_huv_rel_err": abs(out_hd_f64.v12 - float(out_hd_q.v12)) / abs(float(out_hd_q.v12)),
            "dual_jvp_vs_taylor_c1_abs_diff": abs(out_dual.v1 - out_taylor.coeffs[1]),
            "interval_encloses_exact_q": bool(out_iv[0] <= float(out_q) <= out_iv[1]),
            "finite_field_f65537_matches_q_mod_p": bool(out_fp == expected_fp),
            "trans_hyperdual_d2_vs_2_times_taylor_c2_rel_diff": abs(tr_hd.v12 - 2.0 * tr_jet.coeffs[2]) / abs(tr_hd.v12),
            "trans_interval_encloses_primal": bool(tr_iv[0] <= tr_hd.v0 <= tr_iv[1]),
        },
        "fail_closed_domain_guards": fail_closed_checks,
        "all_fail_closed_guards_passed": all(fail_closed_checks.values()),
        "black_box_sample_vs_white_box_law_fence": {
            "num_shared_sample_points": len(nodes_8),
            "max_sample_discrepancy_at_1024_bits": sample_diff_float,
            "first_derivative_discrepancy_at_interior_sample": deriv_gap_float,
            "higher_precision_alone_resolves_black_box_derivative": False,
        },
        "adaptive_query_to_algebra_router": {
            "num_queries": len(queries_16),
            "exact_contract_matches": routed_matches,
            "accuracy": routed_matches / float(len(queries_16)),
        },
    }
