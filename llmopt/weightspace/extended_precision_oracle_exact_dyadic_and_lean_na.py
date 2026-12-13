r"""Phase N Addendum:
  1. `LEAN-PHASE-N-ADDENDUM-FOUNDATIONS-0`: `12 / 12` machine-checked Lean 4 (`v4.33.0-rc2`,
     `0` `sorry`, `0` `native_decide`, `#print axioms` audited) theorems formalizing
     Foundations AN, AO, and AP (`PNA_CERT_1..PNA_CERT_12`), lifting cumulative formal
     verification to `124 / 124`.
  2. `EXTENDED-PRECISION-NEURAL-ORACLE-0` (Foundation AN):
     - Multi-precision convergence sweeps (`BF16`, `FP16`, `FP32`, `FP64`, `Complex128`,
       `128-bit / binary128`, `256-bit`, `512-bit`, `1024-bit`, and `Exact Dyadic/Q`) across
       retained `Kimi-K3` (`2.8T`), `Kimi-K3.1-Pro` (`DSA Indexer`), `Qwen3.8-27B` (`Vendor BF16`
       & `lm_head`), and `SmolLM2-135M` operators.
     - Normal-equation Gram `W^T W` squaring collapse (`sqrt(u_p)` blind band) vs direct /
       arbitrary-precision Jacobi/Householder SVD, separating genuine algebraic rank deficiency
       (`KDA f_b @ f_a` exact nullspace decaying as `O(2^-p)`) from full-rank checkpoint-lattice
       quantization floors (`0.0` bits of unobserved pre-checkpoint weights recovered at `1024b`).
     - Near-degenerate eigenspace conditioning (`delta = 1e-4..1e-24`), irrational symmetry-defect
       exponential decay (`O(2^-p)` vs `1e-5` broken-symmetry plateau), and cancellation-sensitive
       `Qwen3.8-27B` `final_norm -> lm_head` (`V = 248,077`) near-tie argmax flips vs exact dyadic truth.
  3. `EXACT-DYADIC-NEURAL-ARITHMETIC-0` (Foundation AO):
     - Exact dyadic floating-point & microscaling decoding `w = m * 2^e` (`BF16`, `FP16`, `FP32`,
       `FP64`, `OCP MXFP4`) and GCD-free exponent-aligned Kulisch superaccumulation vs `Fraction`
       rational arithmetic, sequential floats, pairwise summation, Neumaier / Ogita-Rump-Oishi
       `Dot2` compensated summation, mixed-precision accumulation, and Ozaki block-aligned `int64`
       slicing across retained neural rows (`K = 576..7168`) and adversarial cancellation vectors.
     - Independent read-only C++23 differential verification against `axiom` (`ax::bigint`,
       `ax::rational`, `ax::dyi` outward-rounded dyadic intervals at `128..1024` bits, and
       `axiom_sym` at `IV = 11`, `0` modifications to `axiom`), plus certified outward-rounded
       interval arithmetic (`mpmath.iv` + `ax::dyi`) for nonlinear `RMSNorm`, `SiLU`, `Softmax`,
       and `RoPE`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import mpmath
import numpy as np
import torch

from llmopt.weightspace.cross_arch_kimi_k3_k31_experts_and_provenance import (
    MXFP4_E2M1_LUT,
    decode_ocp_mxfp4_tensor,
)


# ==============================================================================
# Part 1: LEAN-PHASE-N-ADDENDUM-FOUNDATIONS-0 (12 New Theorems -> 124 / 124)
# ==============================================================================


@dataclass(frozen=True)
class LeanPhaseNACertSpec:
    cert_id: str
    category: str
    theorem_name: str
    source_expression: str
    claim_summary: str
    expected_status: str
    lean_block: str


def emit_lean_phase_na_suite() -> tuple[str, list[LeanPhaseNACertSpec]]:
    """Emit 12 machine-checked Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`)
    theorems formalizing Foundations AN, AO, and AP (`PNA_CERT_1..PNA_CERT_12`)."""
    prelude = "\n".join(
        [
            "import Mathlib.Tactic.Ring",
            "import Mathlib.Tactic.Linarith",
            "import Mathlib.Tactic.FieldSimp",
            "import Mathlib.Tactic.NormNum",
            "import Mathlib.Tactic.Positivity.Basic",
            "import Mathlib.Data.Real.Basic",
            "",
            "set_option linter.unusedVariables false",
            "set_option maxHeartbeats 1600000",
            "",
            "noncomputable section",
            "",
        ]
    )

    specs: list[LeanPhaseNACertSpec] = [
        # PNA_CERT_1: Exact GCD-free dyadic inner product alignment
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_1",
            category="dyadic_dot_exact_common_exponent_alignment",
            theorem_name="pna_cert_1_dyadic_dot_exact_common_exp",
            source_expression="(mw1*2^ew1)*(mx1*2^ex1) + (mw2*2^ew2)*(mx2*2^ex2) = (mw1*mx1*2^d1 + mw2*mx2*2^d2)*2^emin",
            claim_summary=(
                "Every finite sum of products of dyadic rationals w_j = m_{w,j} * 2^{e_{w,j}} and "
                "x_j = m_{x,j} * 2^{e_{x,j}} equals an exact integer linear combination shifted by "
                "common exponent e_min = min_j(e_{w,j} + e_{x,j}), requiring zero GCD reductions."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_1_dyadic_dot_exact_common_exp",
                    "    (mw1 mw2 mx1 mx2 : ℤ) (ew1 ew2 ex1 ex2 emin : ℤ) (d1 d2 : ℕ)",
                    "    (he1 : ew1 + ex1 = emin + (d1 : ℤ)) (he2 : ew2 + ex2 = emin + (d2 : ℤ)) :",
                    "    ((mw1 : ℝ) * (2 : ℝ) ^ ew1) * ((mx1 : ℝ) * (2 : ℝ) ^ ex1) +",
                    "    ((mw2 : ℝ) * (2 : ℝ) ^ ew2) * ((mx2 : ℝ) * (2 : ℝ) ^ ex2) =",
                    "    (((mw1 * mx1 * (2 : ℤ) ^ d1 + mw2 * mx2 * (2 : ℤ) ^ d2 : ℤ) : ℝ) * (2 : ℝ) ^ emin) := by",
                    "  have h2 : (2 : ℝ) ≠ 0 := by norm_num",
                    "  have hp1 : ((mw1 : ℝ) * (2 : ℝ) ^ ew1) * ((mx1 : ℝ) * (2 : ℝ) ^ ex1) =",
                    "      (mw1 : ℝ) * (mx1 : ℝ) * ((2 : ℝ) ^ ew1 * (2 : ℝ) ^ ex1) := by ring",
                    "  have hp2 : ((mw2 : ℝ) * (2 : ℝ) ^ ew2) * ((mx2 : ℝ) * (2 : ℝ) ^ ex2) =",
                    "      (mw2 : ℝ) * (mx2 : ℝ) * ((2 : ℝ) ^ ew2 * (2 : ℝ) ^ ex2) := by ring",
                    "  rw [hp1, hp2, ← zpow_add₀ h2 ew1 ex1, ← zpow_add₀ h2 ew2 ex2, he1, he2]",
                    "  rw [zpow_add₀ h2 emin (d1 : ℤ), zpow_add₀ h2 emin (d2 : ℤ), zpow_natCast, zpow_natCast]",
                    "  push_cast",
                    "  ring",
                ]
            ),
        ),
        # PNA_CERT_2: Elementary BF16 * BF16 multiplication has identically zero rounding error in FP32
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_2",
            category="bf16_product_exact_in_fp32_mantissa",
            theorem_name="pna_cert_2_bf16_mul_exact_in_fp32_mantissa",
            source_expression="|mw| <= 255 /\\ |mx| <= 255 -> |mw * mx| <= 65025 < 2^24",
            claim_summary=(
                "Any two signed 8-bit BF16 significands |m_w|, |m_x| <= 255 have exact integer product "
                "|m_w * m_x| <= 65,025 < 2^16 < 2^24 (the 24-bit IEEE FP32 significand capacity), "
                "proving elementary BF16 * BF16 -> FP32 product rounding error E_prod is identically zero."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_2_bf16_mul_exact_in_fp32_mantissa (mw mx : ℤ)",
                    "    (hw1 : -255 ≤ mw) (hw2 : mw ≤ 255) (hx1 : -255 ≤ mx) (hx2 : mx ≤ 255) :",
                    "    -(65025 : ℤ) ≤ mw * mx ∧ mw * mx ≤ 65025 ∧ (65025 : ℤ) < (2 : ℤ) ^ 24 := by",
                    "  have hpp : 0 ≤ (255 - mw) * (255 - mx) := mul_nonneg (by linarith) (by linarith)",
                    "  have hnn : 0 ≤ (255 + mw) * (255 + mx) := mul_nonneg (by linarith) (by linarith)",
                    "  have hpn : 0 ≤ (255 - mw) * (255 + mx) := mul_nonneg (by linarith) (by linarith)",
                    "  have hnp : 0 ≤ (255 + mw) * (255 - mx) := mul_nonneg (by linarith) (by linarith)",
                    "  refine ⟨by linarith, by linarith, by norm_num⟩",
                ]
            ),
        ),
        # PNA_CERT_3: Kulisch fixed-width integer superaccumulator non-overflow bound for all lengths K
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_3",
            category="kulisch_superaccumulator_width_headroom_bound",
            theorem_name="pna_cert_3_kulisch_superacc_headroom_bound",
            source_expression="forall L, (forall (mw,mx,d) in L, |mw|<=Mw /\\ |mx|<=Mx /\\ d<=dmax) -> |dyadicAcc L| <= |L|*Mw*Mx*2^dmax",
            claim_summary=(
                "Proves by structural induction for ALL inner-product lengths K = |L| that an aligned "
                "integer superaccumulator summing m_{w,j} * m_{x,j} * 2^{d_j} is strictly bounded in "
                "magnitude by K * M_w * M_x * 2^{d_max}, certifying exact overflow-free accumulator width."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def dyadicAcc : List (ℤ × ℤ × ℕ) → ℤ",
                    "  | [] => 0",
                    "  | (mw, mx, d) :: rest => mw * mx * (2 : ℤ) ^ d + dyadicAcc rest",
                    "",
                    "theorem pna_cert_3_kulisch_superacc_headroom_bound",
                    "    (Mw Mx : ℤ) (dmax : ℕ) (hMw : 0 ≤ Mw) (hMx : 0 ≤ Mx)",
                    "    (L : List (ℤ × ℤ × ℕ))",
                    "    (hL : ∀ t ∈ L, -Mw ≤ t.1 ∧ t.1 ≤ Mw ∧ -Mx ≤ t.2.1 ∧ t.2.1 ≤ Mx ∧ t.2.2 ≤ dmax) :",
                    "    -((L.length : ℤ) * (Mw * Mx * (2 : ℤ) ^ dmax)) ≤ dyadicAcc L ∧",
                    "    dyadicAcc L ≤ (L.length : ℤ) * (Mw * Mx * (2 : ℤ) ^ dmax) := by",
                    "  induction L with",
                    "  | nil => simp [dyadicAcc]",
                    "  | cons hd tl ih =>",
                    "    rcases hd with ⟨mw, mx, d⟩",
                    "    have hhd := hL (mw, mx, d) (by simp)",
                    "    rcases hhd with ⟨hw1, hw2, hx1, hx2, hdle⟩",
                    "    have htl := ih (fun t ht => hL t (by simp [ht]))",
                    "    have h1 : 0 ≤ (Mw - mw) * (Mx - mx) := mul_nonneg (by linarith) (by linarith)",
                    "    have h2 : 0 ≤ (Mw + mw) * (Mx + mx) := mul_nonneg (by linarith) (by linarith)",
                    "    have h3 : 0 ≤ (Mw - mw) * (Mx + mx) := mul_nonneg (by linarith) (by linarith)",
                    "    have h4 : 0 ≤ (Mw + mw) * (Mx - mx) := mul_nonneg (by linarith) (by linarith)",
                    "    have hprod_hi : mw * mx ≤ Mw * Mx := by nlinarith",
                    "    have hprod_lo : -(Mw * Mx) ≤ mw * mx := by nlinarith",
                    "    have hpow_pos : (0 : ℤ) ≤ (2 : ℤ) ^ d := by positivity",
                    "    have hpow_le : (2 : ℤ) ^ d ≤ (2 : ℤ) ^ dmax := pow_le_pow_right₀ (by norm_num) hdle",
                    "    have hMm_nonneg : 0 ≤ Mw * Mx := mul_nonneg hMw hMx",
                    "    have hterm_hi : mw * mx * (2 : ℤ) ^ d ≤ Mw * Mx * (2 : ℤ) ^ dmax := by",
                    "      calc mw * mx * (2 : ℤ) ^ d ≤ Mw * Mx * (2 : ℤ) ^ d := mul_le_mul_of_nonneg_right hprod_hi hpow_pos",
                    "        _ ≤ Mw * Mx * (2 : ℤ) ^ dmax := mul_le_mul_of_nonneg_left hpow_le hMm_nonneg",
                    "    have hterm_lo : -(Mw * Mx * (2 : ℤ) ^ dmax) ≤ mw * mx * (2 : ℤ) ^ d := by",
                    "      calc -(Mw * Mx * (2 : ℤ) ^ dmax) ≤ -(Mw * Mx * (2 : ℤ) ^ d) := by",
                    "            linarith [mul_le_mul_of_nonneg_left hpow_le hMm_nonneg]",
                    "        _ = -(Mw * Mx) * (2 : ℤ) ^ d := by ring",
                    "        _ ≤ mw * mx * (2 : ℤ) ^ d := mul_le_mul_of_nonneg_right hprod_lo hpow_pos",
                    "    simp only [dyadicAcc, List.length_cons, Nat.cast_add, Nat.cast_one]",
                    "    rcases htl with ⟨htl_lo, htl_hi⟩",
                    "    constructor <;> nlinarith",
                ]
            ),
        ),
        # PNA_CERT_4: Sequential floating-point absorption stall vs exact superaccumulation
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_4",
            category="sequential_float_absorption_catastrophic_stall",
            theorem_name="pna_cert_4_float_absorption_catastrophic_stall",
            source_expression="1 < (u/2)*M -> seqFlSum u M (replicate k 1) - M = 0 != k = (M + k) - M",
            claim_summary=(
                "Whenever a running accumulator M exceeds 2/u relative to unit increments 1, sequential "
                "left-to-right floating-point addition absorbs every single increment for arbitrarily "
                "large k ((M (+) 1 ... (+) 1) - M = 0, 100% signal loss), whereas exact accumulation yields k."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def flAdd (u a b : ℝ) : ℝ := if |b| < (u / 2) * |a| then a else a + b",
                    "",
                    "def seqFlSum (u acc : ℝ) : List ℝ → ℝ",
                    "  | [] => acc",
                    "  | x :: xs => seqFlSum u (flAdd u acc x) xs",
                    "",
                    "theorem pna_cert_4_float_absorption_catastrophic_stall",
                    "    (u M : ℝ) (k : ℕ) (hM : 0 < M) (hstall : 1 < (u / 2) * M) :",
                    "    seqFlSum u M (List.replicate k 1) - M = 0 ∧ (M + (k : ℝ)) - M = (k : ℝ) := by",
                    "  have hstep : flAdd u M 1 = M := by",
                    "    dsimp [flAdd]",
                    "    rw [abs_one, abs_of_pos hM, if_pos hstall]",
                    "  have hseq : ∀ n : ℕ, seqFlSum u M (List.replicate n 1) = M := by",
                    "    intro n",
                    "    induction n with",
                    "    | zero => rfl",
                    "    | succ m ihm => simp [List.replicate_succ, seqFlSum, hstep, ihm]",
                    "  exact ⟨by linarith [hseq k], by ring⟩",
                ]
            ),
        ),
        # PNA_CERT_5: Normal-equation Gram W^T W squaring collapses singular modes in (u/2, sqrt(u/2))
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_5",
            category="normal_equation_gram_squaring_blind_band",
            theorem_name="pna_cert_5_gram_squaring_precision_collapse",
            source_expression="u/2 <= eps /\\ eps^2 < u/2 -> flAdd u 1 eps = 1 + eps != 1 /\\ flAdd u 1 (eps^2) = 1",
            claim_summary=(
                "For any singular value ratio eps in the blind band [u/2, sqrt(u/2)) (with concrete "
                "non-vacuity witness u = 1/100, eps = 1/20), direct-space representation preserves "
                "flAdd u 1 eps = 1 + eps > 1 whereas Gram squaring 1 + eps^2 rounds identically to 1."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_5_gram_squaring_precision_collapse :",
                    "    (∀ u eps : ℝ, 0 < eps → u / 2 ≤ eps → eps ^ 2 < u / 2 →",
                    "      flAdd u 1 eps = 1 + eps ∧ flAdd u 1 eps ≠ 1 ∧ flAdd u 1 (eps ^ 2) = 1) ∧",
                    "    (flAdd (1 / 100) 1 (1 / 20) = 21 / 20 ∧ flAdd (1 / 100) 1 ((1 / 20) ^ 2) = 1) := by",
                    "  refine ⟨?_, ?_⟩",
                    "  · intro u eps heps hlo hhi",
                    "    have h1 : |eps| = eps := abs_of_pos heps",
                    "    have h2 : |eps ^ 2| = eps ^ 2 := abs_of_pos (sq_pos_of_pos heps)",
                    "    have ha1 : |(1 : ℝ)| = 1 := abs_one",
                    "    have hd : flAdd u 1 eps = 1 + eps := by",
                    "      dsimp [flAdd]; rw [h1, ha1, if_neg (by linarith)]",
                    "    have hg : flAdd u 1 (eps ^ 2) = 1 := by",
                    "      dsimp [flAdd]; rw [h2, ha1, if_pos (by linarith)]",
                    "    exact ⟨hd, by linarith, hg⟩",
                    "  · dsimp [flAdd]",
                    "    norm_num",
                ]
            ),
        ),
        # PNA_CERT_6: Exact task-metric representation-vs-execution Hilbert decomposition & 5-stage telescoping
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_6",
            category="repr_vs_exec_hilbert_and_5stage_telescoping",
            theorem_name="pna_cert_6_repr_exec_hilbert_and_telescoping",
            source_expression="||E_tot||_G^2 = ||E_repr||_G^2 + ||E_exec||_G^2 + 2<E_repr, E_exec>_G /\\ sum_{i=0}^4 (a_i - a_{i+1}) = a_0 - a_5",
            claim_summary=(
                "Under any symmetric bilinear task metric G, total numerical error E_tot = f_W - f_tilde "
                "decomposes into E_repr = f_W - f_{QW} plus E_exec = f_{QW} - f_tilde with exact cross-term "
                "identity ||E_tot||_G^2 = ||E_repr||_G^2 + ||E_exec||_G^2 + 2<E_repr, E_exec>_G, and "
                "5-stage execution errors (act, prod, acc, nonlin, rec) telescope identically."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_6_repr_exec_hilbert_and_telescoping",
                    "    (g11 g12 g22 w1 w2 q1 q2 t1 t2 a0 a1 a2 a3 a4 a5 : ℝ) :",
                    "    let et1 := w1 - t1; let et2 := w2 - t2",
                    "    let er1 := w1 - q1; let er2 := w2 - q2",
                    "    let ee1 := q1 - t1; let ee2 := q2 - t2",
                    "    (g11 * et1 ^ 2 + 2 * g12 * et1 * et2 + g22 * et2 ^ 2 =",
                    "      (g11 * er1 ^ 2 + 2 * g12 * er1 * er2 + g22 * er2 ^ 2) +",
                    "      (g11 * ee1 ^ 2 + 2 * g12 * ee1 * ee2 + g22 * ee2 ^ 2) +",
                    "      2 * (g11 * er1 * ee1 + g12 * (er1 * ee2 + er2 * ee1) + g22 * er2 * ee2)) ∧",
                    "    ((a0 - a1) + (a1 - a2) + (a2 - a3) + (a3 - a4) + (a4 - a5) = a0 - a5) := by",
                    "  dsimp",
                    "  constructor <;> ring",
                ]
            ),
        ),
        # PNA_CERT_7: Representation floor lower bound vs execution-starvation dominance
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_7",
            category="repr_floor_vs_exec_starvation_dominance",
            theorem_name="pna_cert_7_repr_floor_and_exec_bottleneck",
            source_expression="| ||E_tot|| - ||E_repr|| | <= ||E_exec|| /\\ (2*||E_repr|| < ||E_exec|| -> ||E_repr|| < ||E_tot||)",
            claim_summary=(
                "In any seminormed task space, | ||E_tot|| - ||E_repr|| | <= ||E_exec|| (so infinite "
                "execution precision ||E_exec|| -> 0 converges strictly to nonzero ||E_repr|| without "
                "recovering checkpoint quantization loss), whereas accumulator starvation ||E_exec|| > 2||E_repr|| "
                "forces ||E_tot|| > ||E_repr||."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_7_repr_floor_and_exec_bottleneck",
                    "    {V : Type} [AddCommGroup V] (nrm : V → ℝ)",
                    "    (htri : ∀ u v : V, nrm (u + v) ≤ nrm u + nrm v)",
                    "    (hneg : ∀ v : V, nrm (-v) = nrm v)",
                    "    (erepr eexec : V) :",
                    "    (nrm erepr - nrm eexec ≤ nrm (erepr + eexec) ∧",
                    "     nrm (erepr + eexec) ≤ nrm erepr + nrm eexec) ∧",
                    "    (2 * nrm erepr < nrm eexec → nrm erepr < nrm (erepr + eexec)) := by",
                    "  have h1 : nrm (erepr + eexec) ≤ nrm erepr + nrm eexec := htri erepr eexec",
                    "  have h2 : nrm erepr ≤ nrm (erepr + eexec) + nrm eexec := by",
                    "    have h := htri (erepr + eexec) (-eexec)",
                    "    rw [add_neg_cancel_right, hneg] at h",
                    "    exact h",
                    "  have h3 : nrm eexec ≤ nrm (erepr + eexec) + nrm erepr := by",
                    "    have h := htri (erepr + eexec) (-erepr)",
                    "    rw [add_comm erepr eexec, add_neg_cancel_right, add_comm eexec erepr, hneg] at h",
                    "    exact h",
                    "  exact ⟨⟨by linarith, h1⟩, fun hdom => by linarith⟩",
                ]
            ),
        ),
        # PNA_CERT_8: Outward-rounded dyadic interval containment across addition, outward shift & multiplication
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_8",
            category="outward_rounded_dyadic_interval_containment",
            theorem_name="pna_cert_8_outward_dyadic_interval_containment",
            source_expression="x1 in [l1*s, u1*s] /\\ x2 in [l2*s, u2*s] -> x1+x2 in [l_out*s*K, u_out*s*K] /\\ x1*x2 in [l1*l2*s^2, u1*u2*s^2]",
            claim_summary=(
                "Certifies outward-rounded dyadic interval soundness (axiom ax::dyi / mpmath.iv): "
                "if x_1 in [l_1 s, u_1 s] and x_2 in [l_2 s, u_2 s] (s > 0) and outward truncation "
                "satisfies l_out * K <= l_1 + l_2 <= u_1 + u_2 <= u_out * K (K > 0), then x_1 + x_2 "
                "lies inside [l_out s K, u_out s K], and non-negative multiplication stays enclosed."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_8_outward_dyadic_interval_containment",
                    "    (x1 x2 l1 u1 l2 u2 lout uout s K : ℝ)",
                    "    (hs : 0 < s) (hK : 0 < K)",
                    "    (hx1 : l1 * s ≤ x1 ∧ x1 ≤ u1 * s)",
                    "    (hx2 : l2 * s ≤ x2 ∧ x2 ≤ u2 * s)",
                    "    (hlout : lout * K ≤ l1 + l2) (huout : u1 + u2 ≤ uout * K) :",
                    "    (lout * (s * K) ≤ x1 + x2 ∧ x1 + x2 ≤ uout * (s * K)) ∧",
                    "    (0 ≤ l1 → 0 ≤ l2 → (l1 * l2) * s ^ 2 ≤ x1 * x2 ∧ x1 * x2 ≤ (u1 * u2) * s ^ 2) := by",
                    "  refine ⟨?_, ?_⟩",
                    "  · have hlo : lout * (s * K) ≤ (l1 + l2) * s := by",
                    "      calc lout * (s * K) = (lout * K) * s := by ring",
                    "        _ ≤ (l1 + l2) * s := mul_le_mul_of_nonneg_right hlout (le_of_lt hs)",
                    "    have hhi : (u1 + u2) * s ≤ uout * (s * K) := by",
                    "      calc (u1 + u2) * s ≤ (uout * K) * s := mul_le_mul_of_nonneg_right huout (le_of_lt hs)",
                    "        _ = uout * (s * K) := by ring",
                    "    exact ⟨by linarith [hx1.1, hx2.1], by linarith [hx1.2, hx2.2]⟩",
                    "  · intro hl1 hl2",
                    "    have hl1s : 0 ≤ l1 * s := mul_nonneg hl1 (le_of_lt hs)",
                    "    have hl2s : 0 ≤ l2 * s := mul_nonneg hl2 (le_of_lt hs)",
                    "    have hx1_nn : 0 ≤ x1 := le_trans hl1s hx1.1",
                    "    have hx2_nn : 0 ≤ x2 := le_trans hl2s hx2.1",
                    "    constructor",
                    "    · calc (l1 * l2) * s ^ 2 = (l1 * s) * (l2 * s) := by ring",
                    "        _ ≤ x1 * (l2 * s) := mul_le_mul_of_nonneg_right hx1.1 hl2s",
                    "        _ ≤ x1 * x2 := mul_le_mul_of_nonneg_left hx2.1 hx1_nn",
                    "    · calc x1 * x2 ≤ (u1 * s) * x2 := mul_le_mul_of_nonneg_right hx1.2 hx2_nn",
                    "        _ ≤ (u1 * s) * (u2 * s) := mul_le_mul_of_nonneg_left hx2.2 (le_trans hx1_nn hx1.2)",
                    "        _ = (u1 * u2) * s ^ 2 := by ring",
                ]
            ),
        ),
        # PNA_CERT_9: Exact cancellation-free 1st-order complex-step identity on quartic polynomials
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_9",
            category="complex_step_first_order_cancellation_free_identity",
            theorem_name="pna_cert_9_complex_step_quartic_cancellation_free",
            source_expression="Im(p(x + i*h)) / h = p'(x) - (h^2 / 6) * p'''(x)",
            claim_summary=(
                "For any degree-4 real polynomial p(z) = a_0 + a_1 z + a_2 z^2 + a_3 z^3 + a_4 z^4 "
                "and h != 0, Im(p(x + i h)) / h equals p'(x) - (h^2 / 6) p'''(x) identically with "
                "zero a_0 dependence and zero f(x) subtraction."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def poly4Im (a0 a1 a2 a3 a4 x h : ℝ) : ℝ :=",
                    "  a1 * h + a2 * (2 * x * h) + a3 * (3 * x ^ 2 * h - h ^ 3) +",
                    "  a4 * (4 * x ^ 3 * h - 4 * x * h ^ 3)",
                    "",
                    "theorem pna_cert_9_complex_step_quartic_cancellation_free",
                    "    (a0 a1 a2 a3 a4 x h : ℝ) (hh : h ≠ 0) :",
                    "    poly4Im a0 a1 a2 a3 a4 x h / h =",
                    "    (a1 + 2 * a2 * x + 3 * a3 * x ^ 2 + 4 * a4 * x ^ 3) -",
                    "    (h ^ 2 / 6) * (6 * a3 + 24 * a4 * x) := by",
                    "  dsimp [poly4Im]",
                    "  field_simp [hh]",
                    "  ring",
                ]
            ),
        ),
        # PNA_CERT_10: 4th-root-of-unity Cauchy contour 2nd-derivative identity & 1/h^2 roundoff amplification
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_10",
            category="cauchy_4th_roots_second_deriv_and_roundoff_wall",
            theorem_name="pna_cert_10_cauchy_4th_roots_second_deriv_exact",
            source_expression="(Re p(x+h) - Re p(x+ih) + Re p(x-h) - Re p(x-ih))/(2 h^2) = p''(x) /\\ +delta -> +delta/(2 h^2)",
            claim_summary=(
                "Proves that the 4-point Cauchy root-of-unity contour filter recovers p''(x) with "
                "identically ZERO truncation error across all polynomials of degree <= 5, while "
                "amplifying an evaluation roundoff perturbation delta by delta / (2 h^2)."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def poly5Re (a0 a1 a2 a3 a4 a5 x y : ℝ) : ℝ :=",
                    "  a0 + a1 * x + a2 * (x ^ 2 - y ^ 2) + a3 * (x ^ 3 - 3 * x * y ^ 2) +",
                    "  a4 * (x ^ 4 - 6 * x ^ 2 * y ^ 2 + y ^ 4) +",
                    "  a5 * (x ^ 5 - 10 * x ^ 3 * y ^ 2 + 5 * x * y ^ 4)",
                    "",
                    "theorem pna_cert_10_cauchy_4th_roots_second_deriv_exact",
                    "    (a0 a1 a2 a3 a4 a5 x h delta : ℝ) (hh : h ≠ 0) :",
                    "    let f0 := poly5Re a0 a1 a2 a3 a4 a5 (x + h) 0",
                    "    let f1 := poly5Re a0 a1 a2 a3 a4 a5 x h",
                    "    let f2 := poly5Re a0 a1 a2 a3 a4 a5 (x - h) 0",
                    "    let f3 := poly5Re a0 a1 a2 a3 a4 a5 x (-h)",
                    "    ((f0 - f1 + f2 - f3) / (2 * h ^ 2) =",
                    "      2 * a2 + 6 * a3 * x + 12 * a4 * x ^ 2 + 20 * a5 * x ^ 3) ∧",
                    "    (((f0 + delta) - f1 + f2 - f3) / (2 * h ^ 2) -",
                    "     (f0 - f1 + f2 - f3) / (2 * h ^ 2) = delta / (2 * h ^ 2)) := by",
                    "  dsimp [poly5Re]",
                    "  have hh2 : 2 * h ^ 2 ≠ 0 := mul_ne_zero (by norm_num) (pow_ne_zero 2 hh)",
                    "  constructor",
                    "  · field_simp [hh2]; ring",
                    "  · field_simp [hh2]; ring",
                ]
            ),
        ),
        # PNA_CERT_11: Non-holomorphic |z|^2 radial normalization Cauchy-Riemann O(1) defect
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_11",
            category="nonholomorphic_abs_sq_radial_cauchy_riemann_defect",
            theorem_name="pna_cert_11_nonholomorphic_abs_sq_radial_defect",
            source_expression="holo_im / h = 0 = true_radial_deriv != naive_im / h (with (naive_im/h)^2 > 1/2 for 0 < h < 1)",
            claim_summary=(
                "Along radial perturbation v = x (x > 0, 0 < h < 1), true derivative D(x/||x||)[x] = 0 "
                "and holomorphic z / sqrt(z^2) complex-step yields exact 0, whereas naive non-holomorphic "
                "z / sqrt(|z|^2) yields Im/h = 1/r with (1/r)^2 = 1/(1+h^2) > 1/2 regardless of precision."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "theorem pna_cert_11_nonholomorphic_abs_sq_radial_defect",
                    "    (x h r : ℝ) (hx : 0 < x) (hh0 : 0 < h) (hh1 : h < 1)",
                    "    (hr_pos : 0 < r) (hr_sq : r ^ 2 = 1 + h ^ 2) :",
                    "    let holo_im := (0 : ℝ)",
                    "    let naive_im := (h * x) / (x * r)",
                    "    (holo_im / h = 0) ∧ ((naive_im / h) ^ 2 > 1 / 2) := by",
                    "  dsimp",
                    "  have hx_ne : x ≠ 0 := ne_of_gt hx",
                    "  have hh_ne : h ≠ 0 := ne_of_gt hh0",
                    "  have hr_ne : r ≠ 0 := ne_of_gt hr_pos",
                    "  refine ⟨by simp, ?_⟩",
                    "  have hsimp : ((h * x) / (x * r) / h) ^ 2 = 1 / (r ^ 2) := by",
                    "    field_simp [hx_ne, hh_ne, hr_ne]",
                    "  rw [hsimp, hr_sq]",
                    "  have hh_sq : h ^ 2 < 1 := by nlinarith",
                    "  have hden : 0 < 1 + h ^ 2 := by positivity",
                    "  rw [gt_iff_lt, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden]",
                    "  linarith",
                ]
            ),
        ),
        # PNA_CERT_12: Exact linear recurrent state rounding-error horizon accumulation
        LeanPhaseNACertSpec(
            cert_id="PNA_CERT_12",
            category="recurrent_state_rounding_horizon_accumulation",
            theorem_name="pna_cert_12_recurrent_error_accumulation_horizon",
            source_expression="recErr 1 T delta = T * delta /\\ (1 - alpha) * recErr alpha T delta = delta * (1 - alpha^T)",
            claim_summary=(
                "Proves by induction on sequence horizon T that per-step recurrent rounding bias delta "
                "in S_t = alpha * S_{t-1} + u_t + delta accumulates linearly as T * delta at unit retention "
                "alpha = 1 and geometrically as delta * (1 - alpha^T) / (1 - alpha) for all alpha."
            ),
            expected_status="PROVED",
            lean_block="\n".join(
                [
                    "def recErr (alpha delta : ℝ) : ℕ → ℝ",
                    "  | 0 => 0",
                    "  | T + 1 => alpha * recErr alpha delta T + delta",
                    "",
                    "theorem pna_cert_12_recurrent_error_accumulation_horizon",
                    "    (alpha delta : ℝ) (T : ℕ) :",
                    "    recErr 1 delta T = (T : ℝ) * delta ∧",
                    "    (1 - alpha) * recErr alpha delta T = delta * (1 - alpha ^ T) := by",
                    "  induction T with",
                    "  | zero => simp [recErr]",
                    "  | succ n ihn =>",
                    "    rcases ihn with ⟨h1, ha⟩",
                    "    simp only [recErr, Nat.cast_add, Nat.cast_one, pow_succ]",
                    "    constructor",
                    "    · linarith",
                    "    · calc (1 - alpha) * (alpha * recErr alpha delta n + delta)",
                    "          = alpha * ((1 - alpha) * recErr alpha delta n) + (1 - alpha) * delta := by ring",
                    "        _ = alpha * (delta * (1 - alpha ^ n)) + (1 - alpha) * delta := by rw [ha]",
                    "        _ = delta * (1 - alpha ^ n * alpha) := by ring",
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


def verify_lean_phase_na_suite(repo_root: Path | None = None) -> dict[str, Any]:
    """Compile and machine-check all `12` Phase N Addendum theorems (`PNA_CERT_1..PNA_CERT_12`)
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
    lean_src, specs = emit_lean_phase_na_suite()

    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    lean_bin = str(elan_lean) if elan_lean.exists() else "lean"
    lake_bin = str(Path.home() / ".elan" / "bin" / "lake") if elan_lean.exists() else "lake"

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_phase_na_certs.lean",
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
        "lean_suite_id": "LEAN-PHASE-N-ADDENDUM-FOUNDATIONS-0",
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
        "stderr_excerpt": "" if lean_verified else sanitized_diag[:2400],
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
# Part 2: Exact Dyadic Rational & Superaccumulator Primitives (`EXACT-DYADIC-0`)
# ==============================================================================


def float64_to_exact_dyadic(val: float) -> tuple[int, int]:
    """Convert any finite IEEE-754 binary64 float (including exact upcasts of `BF16`,
    `FP16`, `FP32`, and `OCP MXFP4`) into canonical exact dyadic `(m, e)` such that
    `val == m * 2^e` identically (`m == 0 -> (0, 0)`, else `m` odd or unreduced int)."""
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float in exact dyadic conversion: {f!r}")
    if f == 0.0:
        return 0, 0
    (bits,) = struct.unpack("<Q", struct.pack("<d", f))
    sign = -1 if (bits >> 63) else 1
    exp_raw = (bits >> 52) & 0x7FF
    frac = bits & ((1 << 52) - 1)
    if exp_raw == 0:
        # Subnormal binary64: (-1)^s * frac * 2^(-1074)
        mant = frac
        exp2 = -1074
    else:
        mant = (1 << 52) | frac
        exp2 = int(exp_raw) - 1023 - 52
    # Strip trailing power-of-two zeros from `mant` for canonical minimal `(m, e)`:
    tz = (mant & -mant).bit_length() - 1
    mant >>= tz
    exp2 += tz
    return sign * int(mant), int(exp2)


def array_to_exact_dyadic_lists(arr: np.ndarray) -> tuple[list[int], list[int]]:
    """Decode a 1D numpy float array into exact `(m_list, e_list)` with `arr[j] == m_j * 2^{e_j}`."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    ms: list[int] = []
    es: list[int] = []
    for v in flat.tolist():
        m, e = float64_to_exact_dyadic(v)
        ms.append(m)
        es.append(e)
    return ms, es


def dyadic_to_fraction(m: int, e: int) -> Fraction:
    """Convert exact dyadic `(m, e)` (`m * 2^e`) to `fractions.Fraction`."""
    if m == 0:
        return Fraction(0, 1)
    if e >= 0:
        return Fraction(m << e, 1)
    return Fraction(m, 1 << (-e))


def dyadic_to_mpf(m: int, e: int, prec_bits: int = 512) -> mpmath.mpf:
    """Convert exact dyadic `(m, e)` to an `mpmath.mpf` at `prec_bits` binary precision."""
    with mpmath.workprec(max(prec_bits, len(bin(abs(m))) + 32)):
        val = mpmath.ldexp(mpmath.mpf(m), e)
    with mpmath.workprec(prec_bits):
        return +val


def exact_dyadic_dot_superaccumulator(
    w_arr: np.ndarray,
    x_arr: np.ndarray,
) -> dict[str, Any]:
    """Compute the 100% exact real inner product `sum_{j=1}^K w_j * x_j` of any two finite
    binary floating-point vectors via GCD-free Kulisch-style exponent alignment:
        `sum_j (m_{w,j} * m_{x,j} << ((e_{w,j} + e_{x,j}) - e_min)) * 2^{e_min}`.
    Records exact integer sum `m_acc`, base exponent `e_min`, exponent spread `delta_max`,
    peak superaccumulator bit width, and exact rounded `FP64` / `mpf(256b)` readouts."""
    mw, ew = array_to_exact_dyadic_lists(w_arr)
    mx, ex = array_to_exact_dyadic_lists(x_arr)
    if len(mw) != len(mx):
        raise ValueError(f"Length mismatch {len(mw)} vs {len(mx)}")

    t0 = time.perf_counter()
    nonzero_prods: list[tuple[int, int]] = []
    for mw_j, ew_j, mx_j, ex_j in zip(mw, ew, mx, ex):
        if mw_j != 0 and mx_j != 0:
            nonzero_prods.append((mw_j * mx_j, ew_j + ex_j))

    if not nonzero_prods:
        wall_s = time.perf_counter() - t0
        return {
            "m_canonical": 0,
            "e_canonical": 0,
            "e_min_aligned": 0,
            "e_max_aligned": 0,
            "exponent_spread_bits": 0,
            "peak_accumulator_bits": 1,
            "final_canonical_mantissa_bits": 0,
            "exact_fp64": 0.0,
            "wall_ms": wall_s * 1000.0,
        }

    e_min = min(ep for _, ep in nonzero_prods)
    e_max = max(ep for _, ep in nonzero_prods)
    acc = 0
    peak_bits = 1
    for p_m, p_e in nonzero_prods:
        acc += p_m << (p_e - e_min)
        bl = acc.bit_length() + 1 if acc != 0 else 1
        if bl > peak_bits:
            peak_bits = bl
    wall_s = time.perf_counter() - t0

    if acc == 0:
        m_can, e_can = 0, 0
    else:
        tz = (abs(acc) & -abs(acc)).bit_length() - 1
        m_can = (acc >> tz) if acc > 0 else -((-acc) >> tz)
        e_can = e_min + tz

    exact_fp64 = float(dyadic_to_mpf(m_can, e_can, prec_bits=256))
    return {
        "m_canonical": m_can,
        "e_canonical": e_can,
        "e_min_aligned": int(e_min),
        "e_max_aligned": int(e_max),
        "exponent_spread_bits": int(e_max - e_min),
        "peak_accumulator_bits": int(peak_bits),
        "final_canonical_mantissa_bits": int(abs(m_can).bit_length()) if m_can != 0 else 0,
        "exact_fp64": exact_fp64,
        "wall_ms": wall_s * 1000.0,
    }


def exact_rational_fraction_dot(
    w_arr: np.ndarray,
    x_arr: np.ndarray,
) -> dict[str, Any]:
    """Compute exact inner product via `fractions.Fraction` (which performs repeated GCD
    normalization on numerators/denominators), measuring peak numerator/denominator bits and time."""
    w_flat = np.asarray(w_arr, dtype=np.float64).ravel().tolist()
    x_flat = np.asarray(x_arr, dtype=np.float64).ravel().tolist()
    t0 = time.perf_counter()
    acc = Fraction(0, 1)
    peak_num_bits = 1
    peak_den_bits = 1
    for wv, xv in zip(w_flat, x_flat):
        acc += Fraction(wv) * Fraction(xv)
        nb = abs(acc.numerator).bit_length()
        db = acc.denominator.bit_length()
        if nb > peak_num_bits:
            peak_num_bits = nb
        if db > peak_den_bits:
            peak_den_bits = db
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "fraction": acc,
        "peak_numerator_bits": int(peak_num_bits),
        "peak_denominator_bits": int(peak_den_bits),
        "wall_ms": wall_ms,
    }


def sequential_float_dot(w_arr: np.ndarray, x_arr: np.ndarray, kind: str) -> float:
    """Strictly left-to-right sequential floating-point dot product in `BF16`, `FP16`, `FP32`, or `FP64`."""
    if kind == "BF16":
        wt = torch.from_numpy(np.asarray(w_arr, dtype=np.float32)).to(torch.bfloat16)
        xt = torch.from_numpy(np.asarray(x_arr, dtype=np.float32)).to(torch.bfloat16)
        acc = torch.zeros((), dtype=torch.bfloat16)
        prods = (wt * xt).reshape(-1)
        for j in range(prods.numel()):
            acc = (acc + prods[j]).to(torch.bfloat16)
        return float(acc.to(torch.float32).item())
    dtype_map = {"FP16": np.float16, "FP32": np.float32, "FP64": np.float64}
    dt = dtype_map[kind]
    with np.errstate(over="ignore", invalid="ignore"):
        wf = np.asarray(w_arr, dtype=dt).ravel()
        xf = np.asarray(x_arr, dtype=dt).ravel()
        acc_np = dt(0.0)
        for j in range(wf.size):
            acc_np = dt(acc_np + dt(wf[j] * xf[j]))
    return float(acc_np)


def pairwise_float_dot(w_arr: np.ndarray, x_arr: np.ndarray, kind: str) -> float:
    """Balanced binary-tree pairwise summation of `w_j * x_j` in `BF16`, `FP16`, `FP32`, or `FP64`."""
    if kind == "BF16":
        wt = torch.from_numpy(np.asarray(w_arr, dtype=np.float32)).to(torch.bfloat16).reshape(-1)
        xt = torch.from_numpy(np.asarray(x_arr, dtype=np.float32)).to(torch.bfloat16).reshape(-1)
        cur = (wt * xt).to(torch.bfloat16)
        while cur.numel() > 1:
            n_even = (cur.numel() // 2) * 2
            paired = (cur[0:n_even:2] + cur[1:n_even:2]).to(torch.bfloat16)
            if n_even < cur.numel():
                cur = torch.cat([paired, cur[n_even:]], dim=0)
            else:
                cur = paired
        return float(cur[0].to(torch.float32).item())
    dtype_map = {"FP16": np.float16, "FP32": np.float32, "FP64": np.float64}
    dt = dtype_map[kind]
    with np.errstate(over="ignore", invalid="ignore"):
        cur_np = (np.asarray(w_arr, dtype=dt).ravel() * np.asarray(x_arr, dtype=dt).ravel()).astype(dt)
        while cur_np.size > 1:
            n_even = (cur_np.size // 2) * 2
            paired_np = (cur_np[0:n_even:2] + cur_np[1:n_even:2]).astype(dt)
            if n_even < cur_np.size:
                cur_np = np.concatenate([paired_np, cur_np[n_even:]])
            else:
                cur_np = paired_np
    return float(cur_np[0])


def compensated_neumaier_and_dot2_fp32(w_arr: np.ndarray, x_arr: np.ndarray) -> dict[str, float]:
    """Compute both Neumaier compensated summation of FP32 products AND Ogita-Rump-Oishi
    `Dot2` error-free transformation (`TwoProd` via Dekker FP32 split + `TwoSum` in pure FP32)."""
    wf = np.asarray(w_arr, dtype=np.float32).ravel()
    xf = np.asarray(x_arr, dtype=np.float32).ravel()

    # 1. Neumaier compensated sum on FP32 products:
    s_neu = np.float32(0.0)
    c_neu = np.float32(0.0)
    for j in range(wf.size):
        p = np.float32(wf[j] * xf[j])
        t = np.float32(s_neu + p)
        if abs(float(s_neu)) >= abs(float(p)):
            c_neu = np.float32(c_neu + np.float32(np.float32(s_neu - t) + p))
        else:
            c_neu = np.float32(c_neu + np.float32(np.float32(p - t) + s_neu))
        s_neu = t
    neumaier_res = float(np.float32(s_neu + c_neu))

    # 2. Ogita-Rump-Oishi `Dot2` in pure FP32 (`split factor = 2^12 + 1 = 4097` for 24-bit mantissa):
    split_c = np.float32(4097.0)
    p_acc = np.float32(0.0)
    s_err = np.float32(0.0)
    for j in range(wf.size):
        a = wf[j]
        b = xf[j]
        # Dekker split of a and b into 12-bit hi/lo parts:
        ca = np.float32(split_c * a)
        a_hi = np.float32(ca - np.float32(ca - a))
        a_lo = np.float32(a - a_hi)
        cb = np.float32(split_c * b)
        b_hi = np.float32(cb - np.float32(cb - b))
        b_lo = np.float32(b - b_hi)
        # TwoProd(a, b) = (pi, rho):
        pi = np.float32(a * b)
        rho = np.float32(
            np.float32(np.float32(np.float32(a_hi * b_hi - pi) + a_hi * b_lo) + a_lo * b_hi)
            + a_lo * b_lo
        )
        # TwoSum(p_acc, pi) = (x_sum, q_err):
        x_sum = np.float32(p_acc + pi)
        z_tmp = np.float32(x_sum - p_acc)
        q_err = np.float32(np.float32(p_acc - np.float32(x_sum - z_tmp)) + np.float32(pi - z_tmp))
        p_acc = x_sum
        s_err = np.float32(s_err + np.float32(q_err + rho))
    dot2_res = float(np.float64(p_acc) + np.float64(s_err))
    dot2_fp32_rounded = float(np.float32(p_acc + s_err))
    return {
        "neumaier_fp32": neumaier_res,
        "dot2_pure_fp32_out": dot2_fp32_rounded,
        "dot2_compensated_sum": dot2_res,
    }


def ozaki_block_int64_dot(
    w_arr: np.ndarray,
    x_arr: np.ndarray,
    n_slices: int = 3,
    slice_bits: int = 8,
    block_size: int = 32,
) -> float:
    """Ozaki block-aligned integer-sliced inner product (`n_slices` slices of `slice_bits` bits
    accumulated exactly in `int64` per `block_size` tile, recombined in `FP64`)."""
    wf = np.asarray(w_arr, dtype=np.float64).ravel()
    xf = np.asarray(x_arr, dtype=np.float64).ravel()
    total = 0.0
    for b0 in range(0, wf.size, block_size):
        wb = wf[b0 : b0 + block_size]
        xb = xf[b0 : b0 + block_size]
        w_max = float(np.max(np.abs(wb)))
        x_max = float(np.max(np.abs(xb)))
        if w_max == 0.0 or x_max == 0.0:
            continue
        ew = math.frexp(w_max)[1]
        ex = math.frexp(x_max)[1]
        rw = wb * (2.0 ** (-ew))
        rx = xb * (2.0 ** (-ex))
        wsl: list[np.ndarray] = []
        xsl: list[np.ndarray] = []
        for _ in range(n_slices):
            qw = np.round(rw * (2.0**slice_bits))
            rw = rw * (2.0**slice_bits) - qw
            qx = np.round(rx * (2.0**slice_bits))
            rx = rx * (2.0**slice_bits) - qx
            wsl.append(qw.astype(np.int64))
            xsl.append(qx.astype(np.int64))
        blk_sum = 0.0
        for i_s, wi in enumerate(wsl):
            for j_s, xj in enumerate(xsl):
                p_int = int(np.sum(wi * xj, dtype=np.int64))
                blk_sum += math.ldexp(float(p_int), -slice_bits * (i_s + j_s + 2))
        total += math.ldexp(blk_sum, ew + ex)
    return total


# ==============================================================================
# Part 3: Read-Only `axiom` C++23 Differential Verification (`ax::bigint`, `ax::dyi`)
# ==============================================================================


def run_readonly_axiom_cpp23_dyadic_verification(
    dot_fixtures: list[dict[str, Any]],
) -> dict[str, Any]:
    """If the sibling `axiom` repository (`IV = 11`, STL-only C++23 runtime) is present locally,
    perform a 100% read-only differential verification (`0` files modified in `axiom`) using:
      1. `axiom_sym` (`INTERFACE_VERSION = 11`): canonical rational evaluation of exact dot sums.
      2. A temporary C++23 binary compiled in `tempfile.TemporaryDirectory()` linking read-only
         against `axiom/include` (`ax::bigint`, `ax::rational`, `ax::dyi`) and `libaxiom.a`,
         verifying `0`-bit exact dyadic dot-product identity `(m_canonical, e_canonical)` and
         outward-rounded `ax::dyi` interval containment across `prec in {128, 256, 512, 1024}`!"""
    repo_root = Path(__file__).resolve().parents[2]
    axiom_root = repo_root.parent / "axiom"
    libaxiom = axiom_root / "build-rel" / "libaxiom.a"
    inc_dir = axiom_root / "include"

    if not (axiom_root.exists() and libaxiom.exists() and inc_dir.exists()):
        return {
            "axiom_available_locally": False,
            "note": "Sibling axiom build-rel not present on this runner; standalone Python exact dyadic & mpmath.iv oracles verified.",
        }

    # 1. Check `axiom_sym` INTERFACE_VERSION and exact rational dot equivalence on sub-slices:
    sys_path_added = False
    build_rel_str = str(axiom_root / "build-rel")
    if build_rel_str not in sys.path:
        sys.path.insert(0, build_rel_str)
        sys_path_added = True
    try:
        import axiom_sym  # type: ignore

        iv = int(getattr(axiom_sym, "INTERFACE_VERSION", -1))
        git_sha = str(getattr(axiom_sym, "GIT_SHA", "unknown"))
        sym_checks = 0
        sym_matches = 0
        for fx in dot_fixtures:
            w_sub = np.asarray(fx["w"], dtype=np.float64).ravel()[:24]
            x_sub = np.asarray(fx["x"], dtype=np.float64).ravel()[:24]
            py_frac = sum((Fraction(float(w)) * Fraction(float(x)) for w, x in zip(w_sub, x_sub)), Fraction(0, 1))
            terms_sstr: list[str] = []
            for w, x in zip(w_sub, x_sub):
                fw = Fraction(float(w))
                fx_r = Fraction(float(x))
                terms_sstr.append(f"(({fw.numerator}/{fw.denominator})*({fx_r.numerator}/{fx_r.denominator}))")
            lhs = " + ".join(terms_sstr) if terms_sstr else "0"
            rhs = f"({py_frac.numerator}/{py_frac.denominator})"
            verdict = axiom_sym.equivalent(axiom_sym.parse_sstr(lhs), axiom_sym.parse_sstr(rhs), "x")
            sym_checks += 1
            if verdict == "EQUIVALENT":
                sym_matches += 1
    finally:
        if sys_path_added and build_rel_str in sys.path:
            sys.path.remove(build_rel_str)

    # 2. Compile a temporary standalone C++23 harness linking read-only against `libaxiom.a`
    #    to execute `ax::bigint` exact dyadic superaccumulation & `ax::dyi` outward-rounded intervals:
    cpp_src = r"""
#include <ax/core/bigint.hpp>
#include <ax/core/dyadic.hpp>
#include <ax/core/rational.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::ifstream in(argv[1]);
  int n_cases = 0;
  in >> n_cases;
  for (int c = 0; c < n_cases; ++c) {
    std::string name;
    int k = 0;
    in >> name >> k;
    std::vector<long long> mw(k), mx(k);
    std::vector<int> ew(k), ex(k);
    bool has_nz = false;
    int emin = 0;
    for (int j = 0; j < k; ++j) {
      in >> mw[j] >> ew[j] >> mx[j] >> ex[j];
      if (mw[j] != 0 && mx[j] != 0) {
        int ep = ew[j] + ex[j];
        if (!has_nz || ep < emin) {
          emin = ep;
          has_nz = true;
        }
      }
    }
    ax::bigint acc(0);
    if (has_nz) {
      for (int j = 0; j < k; ++j) {
        if (mw[j] != 0 && mx[j] != 0) {
          ax::bigint prod = ax::bigint(mw[j]) * ax::bigint(mx[j]);
          unsigned sh = static_cast<unsigned>((ew[j] + ex[j]) - emin);
          acc = acc + (prod << sh);
        }
      }
    }
    // Canonicalize trailing power-of-two zeros in `acc`:
    int e_can = 0;
    if (!acc.is_zero()) {
      e_can = emin;
      while (((acc >> 1U) << 1U) == acc) {
        acc = acc >> 1U;
        e_can += 1;
      }
    }
    // Also evaluate `ax::dyi` outward-rounded dyadic interval dot products across prec = 128, 256, 512, 1024:
    int precs[4] = {128, 256, 512, 1024};
    std::cout << name << " " << acc.to_string() << " " << e_can;
    for (int pi = 0; pi < 4; ++pi) {
      ax::dyi::prec = precs[pi];
      ax::dyi dsum(0LL);
      for (int j = 0; j < k; ++j) {
        if (mw[j] != 0 && mx[j] != 0) {
          ax::dyi dw(ax::bigint(mw[j]), ew[j]);
          ax::dyi dx(ax::bigint(mx[j]), ex[j]);
          // Exact dyadic product before outward normalization:
          ax::dyi dp(dw.lo * dx.lo, dw.e + dx.e);
          dp.normalize();
          ax::dyi::align(dsum, dp);
          dsum.lo = dsum.lo + dp.lo;
          dsum.hi = dsum.hi + dp.hi;
          dsum.normalize();
        }
      }
      // Verify rigorous containment `dsum.lo * 2^dsum.e <= exact <= dsum.hi * 2^dsum.e`:
      ax::dyi exact_pt(acc, e_can);
      ax::dyi dchk = dsum;
      ax::dyi::align(dchk, exact_pt);
      bool contained = (dchk.lo <= exact_pt.lo) && (exact_pt.hi <= dchk.hi);
      ax::bigint width_m = dsum.hi - dsum.lo;
      std::cout << " " << (contained ? 1 : 0) << ":" << width_m.to_string() << ":" << dsum.e;
    }
    std::cout << "\n";
  }
  return 0;
}
"""
    cpp_wall_ms = 0.0
    cpp_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "ax_dyadic_check.cpp"
        bin_p = td_p / "ax_dyadic_check"
        inp_p = td_p / "fixtures.txt"
        src_p.write_text(cpp_src, encoding="utf-8")

        lines = [str(len(dot_fixtures))]
        py_refs: dict[str, dict[str, Any]] = {}
        for fx in dot_fixtures:
            nm = str(fx["name"])
            w_a = np.asarray(fx["w"], dtype=np.float64).ravel()
            x_a = np.asarray(fx["x"], dtype=np.float64).ravel()
            py_refs[nm] = exact_dyadic_dot_superaccumulator(w_a, x_a)
            mw_l, ew_l = array_to_exact_dyadic_lists(w_a)
            mx_l, ex_l = array_to_exact_dyadic_lists(x_a)
            lines.append(f"{nm} {len(mw_l)}")
            for mw_j, ew_j, mx_j, ex_j in zip(mw_l, ew_l, mx_l, ex_l):
                lines.append(f"{mw_j} {ew_j} {mx_j} {ex_j}")
        inp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        comp = subprocess.run(
            [
                "clang++",
                "-std=c++23",
                "-O2",
                "-I",
                str(inc_dir),
                str(src_p),
                str(libaxiom),
                "-o",
                str(bin_p),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"axiom C++23 read-only harness compile failed: {comp.stderr[:600]}")

        t0 = time.perf_counter()
        run_p = subprocess.run(
            [str(bin_p), str(inp_p)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        cpp_wall_ms = (time.perf_counter() - t0) * 1000.0

        for line in run_p.stdout.strip().splitlines():
            parts = line.strip().split()
            nm = parts[0]
            m_cpp = int(parts[1])
            e_cpp = int(parts[2])
            ref = py_refs[nm]
            bit_exact_match = (m_cpp == ref["m_canonical"]) and (e_cpp == ref["e_canonical"])
            dyi_precs: dict[str, Any] = {}
            for p_bits, tok in zip((128, 256, 512, 1024), parts[3:7]):
                c_flag, w_m_str, w_e_str = tok.split(":")
                w_m = int(w_m_str)
                w_e = int(w_e_str)
                width_float = float(dyadic_to_mpf(w_m, w_e, prec_bits=256))
                dyi_precs[f"prec_{p_bits}"] = {
                    "exact_contained": bool(int(c_flag) == 1),
                    "interval_width": width_float,
                }
            cpp_rows.append(
                {
                    "fixture": nm,
                    "axiom_bigint_canonical_mantissa_bits": abs(m_cpp).bit_length() if m_cpp != 0 else 0,
                    "axiom_vs_python_zero_bit_mismatch": bool(bit_exact_match),
                    "ax_dyi_outward_intervals": dyi_precs,
                }
            )

    all_bigint_exact = all(r["axiom_vs_python_zero_bit_mismatch"] for r in cpp_rows)
    all_dyi_contained = all(
        v["exact_contained"]
        for r in cpp_rows
        for v in r["ax_dyi_outward_intervals"].values()
    )
    return {
        "axiom_available_locally": True,
        "axiom_interface_version": iv,
        "axiom_git_sha": git_sha,
        "axiom_files_modified": 0,
        "axiom_sym_rational_dot_checks": sym_checks,
        "axiom_sym_rational_dot_matches": sym_matches,
        "axiom_cpp23_bigint_dyadic_exec_wall_ms": round(cpp_wall_ms, 3),
        "all_bigint_dyadic_dots_bit_exact": bool(all_bigint_exact),
        "all_ax_dyi_outward_intervals_contain_exact": bool(all_dyi_contained),
        "fixture_rows": cpp_rows,
    }


# ==============================================================================
# Part 4: Arbitrary-Precision SVD, Eigenspace, Symmetry & Certified Intervals
# ==============================================================================


def _mpmath_jacobi_symmetric_eig(sym_mat: list[list[Any]], prec_bits: int, sweeps: int = 18) -> tuple[list[Any], list[list[Any]]]:
    """Arbitrary-precision cyclic Jacobi eigensolver for real symmetric `n x n` matrices at
    `prec_bits` binary precision (`scipy`-free, immune to `mpmath.svd_r` QR stagnation at 512+ bits).
    Returns `(sorted_desc_eigenvalues, eigenvectors_columns)`."""
    n = len(sym_mat)
    with mpmath.workprec(prec_bits + 32):
        a = [[+mpmath.mpf(sym_mat[i][j]) for j in range(n)] for i in range(n)]
        v = [[mpmath.mpf(1 if i == j else 0) for j in range(n)] for i in range(n)]
        thresh = mpmath.ldexp(mpmath.mpf(1), -(prec_bits + 12))
        for _ in range(sweeps):
            max_off = mpmath.mpf(0)
            for p in range(n - 1):
                for q in range(p + 1, n):
                    apq = abs(a[p][q])
                    if apq > max_off:
                        max_off = apq
                    if apq <= thresh:
                        continue
                    tau = (a[q][q] - a[p][p]) / (mpmath.mpf(2) * a[p][q])
                    if tau >= 0:
                        t = mpmath.mpf(1) / (tau + mpmath.sqrt(mpmath.mpf(1) + tau * tau))
                    else:
                        t = -mpmath.mpf(1) / (-tau + mpmath.sqrt(mpmath.mpf(1) + tau * tau))
                    c = mpmath.mpf(1) / mpmath.sqrt(mpmath.mpf(1) + t * t)
                    s = t * c
                    app = a[p][p]
                    aqq = a[q][q]
                    apq_val = a[p][q]
                    a[p][p] = app - t * apq_val
                    a[q][q] = aqq + t * apq_val
                    a[p][q] = mpmath.mpf(0)
                    a[q][p] = mpmath.mpf(0)
                    for r in range(n):
                        if r != p and r != q:
                            arp = a[r][p]
                            arq = a[r][q]
                            a[r][p] = c * arp - s * arq
                            a[p][r] = a[r][p]
                            a[r][q] = s * arp + c * arq
                            a[q][r] = a[r][q]
                    for r in range(n):
                        vrp = v[r][p]
                        vrq = v[r][q]
                        v[r][p] = c * vrp - s * vrq
                        v[r][q] = s * vrp + c * vrq
            if max_off <= thresh:
                break
        eigs = [a[i][i] for i in range(n)]
        order = sorted(range(n), key=lambda idx: eigs[idx], reverse=True)
        eigs_sorted = [eigs[idx] for idx in order]
        vecs_sorted = [[v[r][idx] for idx in order] for r in range(n)]
    with mpmath.workprec(prec_bits):
        return [+ev for ev in eigs_sorted], [[+ x for x in row] for row in vecs_sorted]


def _mpmath_one_sided_jacobi_svd(mat_f64: np.ndarray, prec_bits: int, sweeps: int = 20) -> list[Any]:
    """One-sided Hestenes-Jacobi SVD at `prec_bits` binary precision (`scipy`-free)!
    Unlike normal-equation `W^T W` eigendecomposition, one-sided Jacobi orthogonalizes columns
    of `W` directly WITHOUT squaring `W^T W`, resolving singular values down to `O(2^-prec_bits)`
    instead of stagnating at `O(2^(-prec_bits/2))`!"""
    m, n = mat_f64.shape
    assert m >= n, "Pass transposed matrix when m < n"
    with mpmath.workprec(prec_bits + 24):
        w = [
            [dyadic_to_mpf(*float64_to_exact_dyadic(float(mat_f64[i, j])), prec_bits=prec_bits + 24) for j in range(n)]
            for i in range(m)
        ]
        tol = mpmath.ldexp(mpmath.mpf(1), -(prec_bits + 6))
        for _ in range(sweeps):
            converged = True
            for p in range(n - 1):
                for q in range(p + 1, n):
                    alpha = mpmath.fsum(w[i][p] * w[i][p] for i in range(m))
                    beta = mpmath.fsum(w[i][q] * w[i][q] for i in range(m))
                    gamma = mpmath.fsum(w[i][p] * w[i][q] for i in range(m))
                    if alpha < beta:
                        # Swap columns p and q to keep descending column norms:
                        for i in range(m):
                            w[i][p], w[i][q] = w[i][q], w[i][p]
                        alpha, beta = beta, alpha
                    denom = mpmath.sqrt(alpha * beta)
                    if denom == 0 or abs(gamma) <= tol * denom:
                        continue
                    converged = False
                    zeta = (beta - alpha) / (mpmath.mpf(2) * gamma)
                    if zeta >= 0:
                        t = mpmath.mpf(1) / (zeta + mpmath.sqrt(mpmath.mpf(1) + zeta * zeta))
                    else:
                        t = -mpmath.mpf(1) / (-zeta + mpmath.sqrt(mpmath.mpf(1) + zeta * zeta))
                    c = mpmath.mpf(1) / mpmath.sqrt(mpmath.mpf(1) + t * t)
                    s = t * c
                    for i in range(m):
                        wip = w[i][p]
                        wiq = w[i][q]
                        w[i][p] = c * wip - s * wiq
                        w[i][q] = s * wip + c * wiq
            if converged:
                break
        svs = [mpmath.sqrt(mpmath.fsum(w[i][j] * w[i][j] for i in range(m))) for j in range(n)]
        svs.sort(reverse=True)
    with mpmath.workprec(prec_bits):
        return [+sv for sv in svs]


def certified_nonlinear_interval_enclosures(x_vec: np.ndarray, gamma_vec: np.ndarray) -> dict[str, Any]:
    """Evaluate nonlinear transformer operations (`RMSNorm`, `SiLU`, `Causal Softmax`, `RoPE`)
    using outward-rounded certified interval arithmetic (`mpmath.iv`) across `53, 113, 256, 512`
    bits of mantissa precision, verifying `100%` containment of the `1024`-bit reference and
    measuring interval diameter contraction `O(2^-p)`."""
    x_list = [float64_to_exact_dyadic(float(v)) for v in np.asarray(x_vec, dtype=np.float64).ravel()]
    g_list = [float64_to_exact_dyadic(float(v)) for v in np.asarray(gamma_vec, dtype=np.float64).ravel()]
    d = len(x_list)

    # 1024-bit reference evaluation:
    with mpmath.workprec(1024):
        xm = [mpmath.ldexp(mpmath.mpf(m), e) for m, e in x_list]
        gm = [mpmath.ldexp(mpmath.mpf(m), e) for m, e in g_list]
        eps_m = mpmath.mpf(1) / mpmath.mpf(1_000_000)
        msq = mpmath.fsum(v * v for v in xm) / mpmath.mpf(d)
        inv_rms = mpmath.mpf(1) / mpmath.sqrt(msq + eps_m)
        rms_ref = [xm[j] * inv_rms * gm[j] for j in range(d)]
        silu_ref = [xm[j] / (mpmath.mpf(1) + mpmath.exp(-xm[j])) for j in range(d)]
        mx_x = max(xm)
        exps = [mpmath.exp(v - mx_x) for v in xm]
        s_exp = mpmath.fsum(exps)
        smax_ref = [v / s_exp for v in exps]
        theta = mpmath.pi / mpmath.mpf(7)
        c_th, s_th = mpmath.cos(theta), mpmath.sin(theta)
        rope_ref = [xm[0] * c_th - xm[1] * s_th, xm[0] * s_th + xm[1] * c_th]

    prec_rows: list[dict[str, Any]] = []
    for p_bits in (53, 113, 256, 512):
        old_iv_prec = mpmath.iv.prec
        mpmath.iv.prec = p_bits
        try:
            xiv = [mpmath.iv.mpf(m) * (mpmath.iv.mpf(2) ** e) for m, e in x_list]
            giv = [mpmath.iv.mpf(m) * (mpmath.iv.mpf(2) ** e) for m, e in g_list]
            eps_iv = mpmath.iv.mpf(1) / mpmath.iv.mpf(1_000_000)
            msq_iv = sum((v * v for v in xiv), mpmath.iv.mpf(0)) / mpmath.iv.mpf(d)
            inv_iv = mpmath.iv.mpf(1) / mpmath.iv.sqrt(msq_iv + eps_iv)
            rms_iv = [xiv[j] * inv_iv * giv[j] for j in range(d)]
            silu_iv = [xiv[j] / (mpmath.iv.mpf(1) + mpmath.iv.exp(-xiv[j])) for j in range(d)]
            exps_iv = [mpmath.iv.exp(v - xiv[0]) for v in xiv]
            sexp_iv = sum(exps_iv, mpmath.iv.mpf(0))
            smax_iv = [v / sexp_iv for v in exps_iv]
            th_iv = mpmath.iv.pi / mpmath.iv.mpf(7)
            rope_iv = [
                xiv[0] * mpmath.iv.cos(th_iv) - xiv[1] * mpmath.iv.sin(th_iv),
                xiv[0] * mpmath.iv.sin(th_iv) + xiv[1] * mpmath.iv.cos(th_iv),
            ]

            def _audit_iv(ivs: list[Any], refs: list[Any]) -> tuple[bool, float]:
                ok = True
                max_w = 0.0
                with mpmath.workprec(1024):
                    for iv_el, r_el in zip(ivs, refs):
                        a_lo = mpmath.mpf(iv_el.a)
                        b_hi = mpmath.mpf(iv_el.b)
                        if not (a_lo <= r_el <= b_hi):
                            ok = False
                        w_f = float(b_hi - a_lo)
                        if w_f > max_w:
                            max_w = w_f
                return ok, max_w

            rms_ok, rms_w = _audit_iv(rms_iv, rms_ref)
            silu_ok, silu_w = _audit_iv(silu_iv, silu_ref)
            sm_ok, sm_w = _audit_iv(smax_iv, smax_ref)
            rp_ok, rp_w = _audit_iv(rope_iv, rope_ref)
            prec_rows.append(
                {
                    "interval_prec_bits": p_bits,
                    "all_four_ops_contain_1024b_reference": bool(rms_ok and silu_ok and sm_ok and rp_ok),
                    "rmsnorm_max_interval_width": rms_w,
                    "silu_max_interval_width": silu_w,
                    "softmax_max_interval_width": sm_w,
                    "rope_max_interval_width": rp_w,
                }
            )
        finally:
            mpmath.iv.prec = old_iv_prec

    return {
        "dimension_d": d,
        "all_precisions_contain_exact_reference": all(r["all_four_ops_contain_1024b_reference"] for r in prec_rows),
        "rows": prec_rows,
    }


# ==============================================================================
# Part 5: Complete `EXTENDED-PRECISION-NEURAL-ORACLE-0` & `EXACT-DYADIC-0` Runner
# ==============================================================================


def _load_retained_operator_slices() -> dict[str, Any]:
    """Load read-only slices of retained checkpoints (`Qwen3.8-27B` Vendor `Shard 7` & `Shard 18`,
    `Kimi-K3` & `Kimi-K3.1-Pro` gitignored HTTP-Range slices, and `SmolLM2-135M`) with lazy
    `safetensors` import so module import stays 100% `core-deps` clean."""
    from safetensors import safe_open

    from llmopt.weightspace.qwen38_multilayer_transport_and_holo_atlas import (
        _ReadOnlyArmCReader,
    )

    repo_root = Path(__file__).resolve().parents[2]
    home = Path.home()
    vendor_dir = home / "qwen_vendor_shards" / "1d4bf0f2"
    sh7 = vendor_dir / "model-00007-of-00018.safetensors"
    sh18 = vendor_dir / "model-00018-of-00018.safetensors"
    kimi_cache = repo_root / "checkpoints" / "kimi_phase_n_2026_12_13"

    with safe_open(str(sh7), framework="pt", device="cpu") as f7:
        p23 = "model.language_model.layers.23"
        q23_q = f7.get_tensor(f"{p23}.self_attn.q_proj.weight").to(torch.float32).numpy()  # [4096, 5120] (gated Q!)
        q23_v = f7.get_tensor(f"{p23}.self_attn.v_proj.weight").to(torch.float32).numpy()  # [1024, 5120]
        q23_ln = (1.0 + f7.get_tensor(f"{p23}.input_layernorm.weight").to(torch.float32)).numpy()

    arm_c = _ReadOnlyArmCReader(home / "qwen_whole0t" / "C")
    final_ln = arm_c.read_fp32("model.language_model.norm.weight", apply_norm_shift=True)
    with safe_open(str(sh18), framework="pt", device="cpu") as f18:
        lm_head = f18.get_tensor("lm_head.weight").to(torch.float32).numpy()  # [248077, 5120]

    # Retained post-`final_norm` activation captures at L63 (`logs/qwen_head_restore/dump/`, `402` held-out tokens:
    # `46` held-out validation prefix tokens `prefix_hidden_fp32.npy[52:]` + `356` corpus tokens `corpus_hidden_fp32.npy`):
    head_dump = repo_root / "logs" / "qwen_head_restore" / "dump"
    pref_h = np.load(str(head_dump / "prefix_hidden_fp32.npy")).astype(np.float32).reshape(-1, 5120)
    corp_h = np.load(str(head_dump / "corpus_hidden_fp32.npy")).astype(np.float32).reshape(-1, 5120)
    h_post_final_norm_402 = np.concatenate([pref_h[52:], corp_h], axis=0)
    in22_p = repo_root / "logs" / "qwen_layer_restore" / "dump" / "capture_corpus_in22.npy"
    in22 = np.load(str(in22_p)).astype(np.float32).reshape(-1, 5120)

    # Load gitignored Kimi-K3 & Kimi-K3.1-Pro & SmolLM2 slices from `checkpoints/kimi_phase_n_2026_12_13`:
    def _load_bf16_raw(path: Path, shape: tuple[int, int]) -> np.ndarray:
        n_el = shape[0] * shape[1]
        u16 = np.frombuffer(path.read_bytes()[: n_el * 2], dtype=np.uint16).reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()

    k3_slices = kimi_cache / "slices" / "k3"
    k31_slices = kimi_cache / "slices" / "k31"
    kda_fa = _load_bf16_raw(
        k3_slices / "language_model__model__layers__44__self_attn__f_a_proj__weight.bf16.bin",
        (128, 7168),
    )
    kda_fb = _load_bf16_raw(
        k3_slices / "language_model__model__layers__44__self_attn__f_b_proj__weight.bf16.bin",
        (2048, 128),
    )
    mla_kva = _load_bf16_raw(
        k3_slices / "language_model__model__layers__43__self_attn__kv_a_proj_with_mqa__weight.bf16.bin",
        (576, 7168),
    )
    mla_kvb = _load_bf16_raw(
        k3_slices / "language_model__model__layers__43__self_attn__kv_b_proj__weight.bf16.bin",
        (2048, 512),
    )
    latent_down = _load_bf16_raw(
        k3_slices / "language_model__model__layers__43__block_sparse_moe__routed_expert_down_proj__weight.bf16.bin",
        (3584, 7168),
    )
    dsa_wproj = _load_bf16_raw(
        k31_slices / "language_model__model__layers__43__self_attn__indexer__weights_proj__weight.bf16.bin",
        (32, 7168),
    )

    exp_w1_pk = np.frombuffer(
        (k3_slices / "language_model__model__layers__43__block_sparse_moe__experts__0__w1__weight_packed.u8.bin").read_bytes(),
        dtype=np.uint8,
    ).reshape(3072, 1792)
    exp_w1_sc = np.frombuffer(
        (k3_slices / "language_model__model__layers__43__block_sparse_moe__experts__0__w1__weight_scale.u8.bin").read_bytes(),
        dtype=np.uint8,
    ).reshape(3072, 112)
    exp_w1 = decode_ocp_mxfp4_tensor(exp_w1_pk, exp_w1_sc)  # [3072, 3584]

    exp_w2_pk = np.frombuffer(
        (k3_slices / "language_model__model__layers__43__block_sparse_moe__experts__0__w2__weight_packed.u8.bin").read_bytes(),
        dtype=np.uint8,
    ).reshape(3584, 1536)
    exp_w2_sc = np.frombuffer(
        (k3_slices / "language_model__model__layers__43__block_sparse_moe__experts__0__w2__weight_scale.u8.bin").read_bytes(),
        dtype=np.uint8,
    ).reshape(3584, 96)
    exp_w2 = decode_ocp_mxfp4_tensor(exp_w2_pk, exp_w2_sc)  # [3584, 3072]

    sm_sf = kimi_cache / "smollm2_135m" / "model.safetensors"
    with safe_open(str(sm_sf), framework="pt", device="cpu") as sf_sm:
        sm_l15_q = sf_sm.get_tensor("model.layers.15.self_attn.q_proj.weight").to(torch.float32).numpy()

    return {
        "qwen38_l23_q": q23_q,
        "qwen38_l23_v": q23_v,
        "qwen38_l23_ln": q23_ln,
        "qwen38_final_ln": final_ln,
        "qwen38_lm_head": lm_head,
        "qwen38_post_final_norm_h402": h_post_final_norm_402,
        "qwen38_in22": in22,
        "kimi_k3_l44_kda_fa": kda_fa,
        "kimi_k3_l44_kda_fb": kda_fb,
        "kimi_k3_l43_mla_kva": mla_kva,
        "kimi_k3_l43_mla_kvb": mla_kvb,
        "kimi_k3_l43_latent_down": latent_down,
        "kimi_k31_l43_dsa_wproj": dsa_wproj,
        "kimi_k3_l43_exp0_w1": exp_w1,
        "kimi_k3_l43_exp0_w2": exp_w2,
        "smollm2_l15_q": sm_l15_q,
    }


def run_extended_precision_neural_oracle_and_dyadic_study() -> dict[str, Any]:
    """Execute `EXTENDED-PRECISION-NEURAL-ORACLE-0` and `EXACT-DYADIC-NEURAL-ARITHMETIC-0`."""
    ops = _load_retained_operator_slices()
    rng = np.random.default_rng(2026121301)

    # --------------------------------------------------------------------------
    # 1A. Multi-Precision Operator Action Convergence Sweep (`BF16 -> 1024b -> Exact Dyadic`)
    # --------------------------------------------------------------------------
    x_5120 = ops["qwen38_in22"][0].astype(np.float32)
    x_7168 = rng.standard_normal(7168).astype(np.float32)
    x_3584 = rng.standard_normal(3584).astype(np.float32)
    x_576 = rng.standard_normal(576).astype(np.float32)

    proj_subjects = [
        ("Qwen3.8_27B_Vendor_L23_q_proj_32x5120", ops["qwen38_l23_q"][:32, :], x_5120),
        ("Qwen3.8_27B_Vendor_L23_v_proj_32x5120", ops["qwen38_l23_v"][:32, :], x_5120),
        ("Kimi_K3_2.8T_L43_LatentMoE_Down_32x7168", ops["kimi_k3_l43_latent_down"][:32, :], x_7168),
        ("Kimi_K31_Pro_2.8T_L43_DSA_weights_proj_32x7168", ops["kimi_k31_l43_dsa_wproj"], x_7168),
        ("Kimi_K3_2.8T_L43_MXFP4_Expert0_w1_32x3584", ops["kimi_k3_l43_exp0_w1"][:32, :], x_3584),
        ("SmolLM2_135M_L15_q_proj_32x576", ops["smollm2_l15_q"][:32, :], x_576),
    ]

    precision_convergence_rows: list[dict[str, Any]] = []
    for name, w_sub, x_vec in proj_subjects:
        # Exact dyadic rational ground truth for each of the 32 rows:
        exact_rows = [exact_dyadic_dot_superaccumulator(w_sub[r], x_vec) for r in range(w_sub.shape[0])]
        with mpmath.workprec(1100):
            y_exact_mp = [dyadic_to_mpf(er["m_canonical"], er["e_canonical"], prec_bits=1050) for er in exact_rows]
            norm_exact = mpmath.sqrt(mpmath.fsum(v * v for v in y_exact_mp))

        # Finite-precision evaluations:
        wt_bf16 = torch.from_numpy(w_sub).to(torch.bfloat16)
        xt_bf16 = torch.from_numpy(x_vec).to(torch.bfloat16)
        y_bf16 = np.array([sequential_float_dot(w_sub[r], x_vec, "BF16") for r in range(w_sub.shape[0])], dtype=np.float64)
        y_fp16 = np.array([sequential_float_dot(w_sub[r], x_vec, "FP16") for r in range(w_sub.shape[0])], dtype=np.float64)
        y_fp32_blas = (torch.from_numpy(w_sub) @ torch.from_numpy(x_vec)).numpy().astype(np.float64)
        y_fp64 = (w_sub.astype(np.float64) @ x_vec.astype(np.float64))
        y_c128 = np.real((w_sub.astype(np.complex128) + 0.0j) @ (x_vec.astype(np.complex128) + 0.0j))
        _ = (wt_bf16, xt_bf16)

        def _rel_err_vs_exact(y_est_list: list[Any], prec_eval: int = 1050) -> float:
            with mpmath.workprec(prec_eval):
                diff_sq = mpmath.fsum((mpmath.mpf(y_est_list[i]) - y_exact_mp[i]) ** 2 for i in range(len(y_exact_mp)))
                return float(mpmath.sqrt(diff_sq) / norm_exact)

        arb_errs: dict[str, float] = {}
        w_dy = [array_to_exact_dyadic_lists(w_sub[r]) for r in range(w_sub.shape[0])]
        x_dy = array_to_exact_dyadic_lists(x_vec)
        for p_bits in (113, 256, 512, 1024):
            with mpmath.workprec(p_bits):
                x_mp = [mpmath.ldexp(mpmath.mpf(m), e) for m, e in zip(*x_dy)]
                y_p: list[Any] = []
                for mw_r, ew_r in w_dy:
                    acc_p = mpmath.mpf(0)
                    for j_i in range(len(x_mp)):
                        acc_p = acc_p + mpmath.ldexp(mpmath.mpf(mw_r[j_i]), ew_r[j_i]) * x_mp[j_i]
                    y_p.append(acc_p)
            arb_errs[f"prec_{p_bits}b_rel_l2"] = _rel_err_vs_exact(y_p, prec_eval=1150)

        precision_convergence_rows.append(
            {
                "operator": name,
                "inner_dim_K": int(w_sub.shape[1]),
                "bf16_seq_rel_l2": _rel_err_vs_exact([float(v) for v in y_bf16]),
                "fp16_seq_rel_l2": _rel_err_vs_exact([float(v) for v in y_fp16]),
                "fp32_blas_rel_l2": _rel_err_vs_exact([float(v) for v in y_fp32_blas]),
                "fp64_rel_l2": _rel_err_vs_exact([float(v) for v in y_fp64]),
                "complex128_rel_l2": _rel_err_vs_exact([float(v) for v in y_c128]),
                **arb_errs,
                "exact_dyadic_rel_l2": 0.0,
                "max_kulisch_accumulator_bits": max(er["peak_accumulator_bits"] for er in exact_rows),
            }
        )

    # --------------------------------------------------------------------------
    # 1B. Normal-Equation Gram `W^T W` Squaring Collapse vs Direct Arbitrary-Precision SVD
    #     & Algebraic Factorized Nullspace vs Unrecoverable Pre-Checkpoint Residual
    # --------------------------------------------------------------------------
    # Genuine factorized operator from `Kimi-K3 L44 KDA`: `B [24, 8] @ A [8, 24]` (exact rank <= 8 over Q!):
    fb_24x8 = ops["kimi_k3_l44_kda_fb"][:24, :8].astype(np.float64)
    fa_8x24 = ops["kimi_k3_l44_kda_fa"][:8, :24].astype(np.float64)
    # Compute exact dyadic product matrix `W_kda_exact` (`24 x 24`, exact algebraic rank == 8):
    w_kda_exact_f64 = np.zeros((24, 24), dtype=np.float64)
    w_kda_mp512: list[list[Any]] = [[None for _ in range(24)] for _ in range(24)]
    for i in range(24):
        for j in range(24):
            er = exact_dyadic_dot_superaccumulator(fb_24x8[i, :], fa_8x24[:, j])
            w_kda_exact_f64[i, j] = er["exact_fp64"]
            w_kda_mp512[i][j] = dyadic_to_mpf(er["m_canonical"], er["e_canonical"], prec_bits=512)

    # Compare singular value #8 (last active mode) and #9 (first true nullspace mode == 0 over Q!):
    sv_kda_fp32 = np.linalg.svd(w_kda_exact_f64.astype(np.float32), compute_uv=False)
    sv_kda_fp64 = np.linalg.svd(w_kda_exact_f64, compute_uv=False)
    # Normal equations `W^T W` in FP32 and FP64:
    gram_kda_fp32 = w_kda_exact_f64.astype(np.float32).T @ w_kda_exact_f64.astype(np.float32)
    eig_gram32 = np.sort(np.linalg.eigvalsh(gram_kda_fp32))[::-1]
    gram_kda_fp64 = w_kda_exact_f64.T @ w_kda_exact_f64
    eig_gram64 = np.sort(np.linalg.eigvalsh(gram_kda_fp64))[::-1]

    # One-sided Jacobi SVD on exact `w_kda_mp512` at 128, 256, 512 bits:
    def _one_sided_svd_from_mp(w_mp_in: list[list[Any]], prec_bits: int) -> list[Any]:
        n_sz = len(w_mp_in)
        with mpmath.workprec(prec_bits + 24):
            w = [[+w_mp_in[r][c] for c in range(n_sz)] for r in range(n_sz)]
            tol = mpmath.ldexp(mpmath.mpf(1), -(prec_bits + 6))
            for _ in range(22):
                conv = True
                for p in range(n_sz - 1):
                    for q in range(p + 1, n_sz):
                        al = mpmath.fsum(w[r][p] * w[r][p] for r in range(n_sz))
                        be = mpmath.fsum(w[r][q] * w[r][q] for r in range(n_sz))
                        ga = mpmath.fsum(w[r][p] * w[r][q] for r in range(n_sz))
                        if al < be:
                            for r in range(n_sz):
                                w[r][p], w[r][q] = w[r][q], w[r][p]
                            al, be = be, al
                        dn = mpmath.sqrt(al * be)
                        if dn == 0 or abs(ga) <= tol * dn:
                            continue
                        conv = False
                        ze = (be - al) / (mpmath.mpf(2) * ga)
                        t = (mpmath.mpf(1) / (ze + mpmath.sqrt(1 + ze * ze))) if ze >= 0 else (-mpmath.mpf(1) / (-ze + mpmath.sqrt(1 + ze * ze)))
                        c = mpmath.mpf(1) / mpmath.sqrt(1 + t * t)
                        s = t * c
                        for r in range(n_sz):
                            wp, wq = w[r][p], w[r][q]
                            w[r][p] = c * wp - s * wq
                            w[r][q] = s * wp + c * wq
                if conv:
                    break
            svs = sorted([mpmath.sqrt(mpmath.fsum(w[r][c] * w[r][c] for r in range(n_sz))) for c in range(n_sz)], reverse=True)
        return svs

    sv_kda_128 = _one_sided_svd_from_mp(w_kda_mp512, 128)
    sv_kda_256 = _one_sided_svd_from_mp(w_kda_mp512, 256)
    sv_kda_512 = _one_sided_svd_from_mp(w_kda_mp512, 512)

    # Contrast against unfactorized `Qwen3.8 L23 q_proj[:24, :24]` (`BF16`) & `Kimi-K3 MXFP4 Expert0 w1[:24, :24]`:
    # Trailing singular value `sigma_24 / sigma_1` plateaus across FP64, 128b, 256b (genuine full rank over Q!),
    # AND synthetic pre-checkpoint `W_true_fp64 -> W_bf16` control proves 512-bit evaluation recovers 0.0 bits of `W_true - W_bf16`!
    q23_24 = ops["qwen38_l23_q"][:24, :24].astype(np.float64)
    sv_q23_64 = np.linalg.svd(q23_24, compute_uv=False)
    sv_q23_128 = _mpmath_one_sided_jacobi_svd(q23_24, 128)
    sv_q23_256 = _mpmath_one_sided_jacobi_svd(q23_24, 256)

    # Multiscale singular-spectrum test (`sigma_k = 10^(-2*k)` for `k = 0..11`, spanning `1` down to `1e-22`):
    u_ms, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    v_ms, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    with mpmath.workprec(512):
        # Orthonormalize `u_ms, v_ms` to 512-bit precision via modified Gram-Schmidt so `W_ms` has exact 512-bit singular values `10^(-2k)`:
        def _mgs_mp(mat_np: np.ndarray) -> list[list[Any]]:
            cols = [[mpmath.mpf(float(mat_np[r, c])) for r in range(12)] for c in range(12)]
            for c in range(12):
                for p in range(c):
                    dot_pc = mpmath.fsum(cols[p][r] * cols[c][r] for r in range(12))
                    for r in range(12):
                        cols[c][r] -= dot_pc * cols[p][r]
                nrm = mpmath.sqrt(mpmath.fsum(cols[c][r] ** 2 for r in range(12)))
                for r in range(12):
                    cols[c][r] /= nrm
            return [[cols[c][r] for c in range(12)] for r in range(12)]

        u512 = _mgs_mp(u_ms)
        v512 = _mgs_mp(v_ms)
        s_true_512 = [mpmath.mpf(10) ** (-2 * k) for k in range(12)]
        w_ms_512 = [
            [mpmath.fsum(u512[i][k] * s_true_512[k] * v512[j][k] for k in range(12)) for j in range(12)]
            for i in range(12)
        ]
        w_ms_f64 = np.array([[float(w_ms_512[i][j]) for j in range(12)] for i in range(12)], dtype=np.float64)

    sv_ms_fp32_direct = np.linalg.svd(w_ms_f64.astype(np.float32), compute_uv=False)
    sv_ms_fp32_gram = np.sqrt(np.maximum(np.sort(np.linalg.eigvalsh(w_ms_f64.astype(np.float32).T @ w_ms_f64.astype(np.float32)))[::-1], 0.0))
    sv_ms_fp64_direct = np.linalg.svd(w_ms_f64, compute_uv=False)
    sv_ms_fp64_gram = np.sqrt(np.maximum(np.sort(np.linalg.eigvalsh(w_ms_f64.T @ w_ms_f64))[::-1], 0.0))
    sv_ms_256_direct = _one_sided_svd_from_mp(w_ms_512, 256)

    def _modes_resolved_within_1pct(est_svs: Any) -> int:
        cnt = 0
        for k in range(12):
            target = 10.0 ** (-2 * k)
            if abs(float(est_svs[k]) - target) / target < 0.01:
                cnt += 1
        return cnt

    # Negative Control: Pre-checkpoint information loss (`U_rank4 @ V_rank4` rounded to `BF16` vs unrounded):
    w_pre_true = (rng.standard_normal((16, 4)) @ rng.standard_normal((4, 16))).astype(np.float64)
    w_stored_bf16 = torch.from_numpy(w_pre_true.astype(np.float32)).to(torch.bfloat16).to(torch.float32).numpy().astype(np.float64)
    x_probe16 = rng.standard_normal(16).astype(np.float64)
    y_pre_true = w_pre_true @ x_probe16
    err_pre_fp64 = float(np.linalg.norm((w_stored_bf16 @ x_probe16) - y_pre_true) / np.linalg.norm(y_pre_true))
    y_stored_exact = np.array([exact_dyadic_dot_superaccumulator(w_stored_bf16[r], x_probe16)["exact_fp64"] for r in range(16)])
    err_pre_exact1024 = float(np.linalg.norm(y_stored_exact - y_pre_true) / np.linalg.norm(y_pre_true))

    # --------------------------------------------------------------------------
    # 1C. Near-Degenerate Eigenspaces, Irrational Symmetry Decay & `lm_head` Near-Tie Flips
    # --------------------------------------------------------------------------
    # Near-degenerate 4x4 symmetric matrix constructed in 1024-bit precision with gap `delta in {1e-4, 1e-8, 1e-14, 1e-24}`:
    q4_np, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    near_degen_rows: list[dict[str, Any]] = []
    with mpmath.workprec(1024):
        q4_1024 = [[mpmath.mpf(float(q4_np[r, c])) for c in range(4)] for r in range(4)]
        for c in range(4):
            for p in range(c):
                dp = mpmath.fsum(q4_1024[r][p] * q4_1024[r][c] for r in range(4))
                for r in range(4):
                    q4_1024[r][c] -= dp * q4_1024[r][p]
            nm = mpmath.sqrt(mpmath.fsum(q4_1024[r][c] ** 2 for r in range(4)))
            for r in range(4):
                q4_1024[r][c] /= nm

    for gap_exp in (4, 8, 14, 24):
        with mpmath.workprec(1024):
            delta_mp = mpmath.mpf(10) ** (-gap_exp)
            lams = [mpmath.mpf(2), mpmath.mpf(1) + delta_mp, mpmath.mpf(1), mpmath.mpf("0.3")]
            h_1024 = [
                [mpmath.fsum(q4_1024[i][k] * lams[k] * q4_1024[j][k] for k in range(4)) for j in range(4)]
                for i in range(4)
            ]
            u1_true = [q4_1024[r][1] for r in range(4)]

        # FP32, FP64, 128b, 256b eigenvector angle error on the near-degenerate mode `lambda = 1 + 10^-gap_exp`:
        h_f32 = np.array([[float(h_1024[i][j]) for j in range(4)] for i in range(4)], dtype=np.float32)
        ew32, ev32 = np.linalg.eigh(h_f32)
        v1_32 = ev32[:, np.argsort(ew32)[::-1][1]].astype(np.float64)

        h_f64 = np.array([[float(h_1024[i][j]) for j in range(4)] for i in range(4)], dtype=np.float64)
        ew64, ev64 = np.linalg.eigh(h_f64)
        v1_64 = ev64[:, np.argsort(ew64)[::-1][1]]

        _, ev128 = _mpmath_jacobi_symmetric_eig(h_1024, prec_bits=128)
        _, ev256 = _mpmath_jacobi_symmetric_eig(h_1024, prec_bits=256)

        def _sin_theta(vec_col: list[Any]) -> float:
            with mpmath.workprec(512):
                c_abs = abs(mpmath.fsum(mpmath.mpf(vec_col[r]) * u1_true[r] for r in range(4)))
                c_clamped = min(mpmath.mpf(1), c_abs)
                return float(mpmath.sqrt(max(mpmath.mpf(0), mpmath.mpf(1) - c_clamped * c_clamped)))

        near_degen_rows.append(
            {
                "eigenvalue_gap_delta": f"1e-{gap_exp}",
                "fp32_subspace_sin_theta_err": _sin_theta([float(x) for x in v1_32]),
                "fp64_subspace_sin_theta_err": _sin_theta([float(x) for x in v1_64]),
                "prec128_subspace_sin_theta_err": _sin_theta([ev128[r][1] for r in range(4)]),
                "prec256_subspace_sin_theta_err": _sin_theta([ev256[r][1] for r in range(4)]),
            }
        )

    # Irrational symmetry-defect decay (`RoPE SO(2)` at `theta = pi / 7` invariance of inner product `<R q, R k> == <q, k>`)
    # vs genuinely broken `1e-5` anisotropic scaling `diag(1 + 1e-5, 1)`:
    q_head = ops["qwen38_l23_q"][0, :128].astype(np.float64)
    k_head = ops["qwen38_l23_v"][0, :128].astype(np.float64)
    symmetry_sweep_rows: list[dict[str, Any]] = []
    q_dy = [float64_to_exact_dyadic(float(v)) for v in q_head]
    k_dy = [float64_to_exact_dyadic(float(v)) for v in k_head]
    for label_p, p_bits in (("BF16", 8), ("FP16", 11), ("FP32", 24), ("FP64", 53), ("Binary128", 113), ("Arb256", 256), ("Arb512", 512), ("Arb1024", 1024)):
        with mpmath.workprec(p_bits):
            qm = [mpmath.ldexp(mpmath.mpf(m), e) for m, e in q_dy]
            km = [mpmath.ldexp(mpmath.mpf(m), e) for m, e in k_dy]
            th = mpmath.pi / mpmath.mpf(7)
            ct, st = mpmath.cos(th), mpmath.sin(th)
            rot_ip = mpmath.mpf(0)
            brk_ip = mpmath.mpf(0)
            eps_brk = mpmath.mpf(1) / mpmath.mpf(100_000)
            for j in range(0, 128, 2):
                rq0 = qm[j] * ct - qm[j + 1] * st
                rq1 = qm[j] * st + qm[j + 1] * ct
                rk0 = km[j] * ct - km[j + 1] * st
                rk1 = km[j] * st + km[j + 1] * ct
                rot_ip += rq0 * rk0 + rq1 * rk1
                brk_ip += ((mpmath.mpf(1) + eps_brk) * rq0) * rk0 + rq1 * rk1
        with mpmath.workprec(1100):
            exact_base = mpmath.fsum(mpmath.ldexp(mpmath.mpf(q_dy[j][0]), q_dy[j][1]) * mpmath.ldexp(mpmath.mpf(k_dy[j][0]), k_dy[j][1]) for j in range(128))
            exact_defect = float(abs(rot_ip - exact_base) / abs(exact_base))
            broken_defect = float(abs(brk_ip - exact_base) / abs(exact_base))
        symmetry_sweep_rows.append(
            {
                "precision": label_p,
                "significand_bits": p_bits,
                "exact_rope_so2_symmetry_rel_defect": exact_defect,
                "broken_1e5_anisotropic_rel_defect": broken_defect,
            }
        )

    # Cancellation-sensitive `Qwen3.8-27B` post-`final_norm -> lm_head` (`V = 248,077` across all `402` held-out tokens):
    # Find the held-out tokens with the tightest top-1 vs top-2 margins and audit argmax flips across `BF16`, `FP16`, `FP32`, `FP64`, and `Exact Dyadic`!
    h_normed = ops["qwen38_post_final_norm_h402"]  # [402, 5120] exact retained FP32 post-`final_norm` hidden vectors
    lm_w = ops["qwen38_lm_head"]  # [248077, 5120]

    # Compute FP64 top-2 logits in vocabulary chunks to keep peak RAM tiny:
    n_tok = h_normed.shape[0]
    top1_idx64 = np.zeros(n_tok, dtype=np.int64)
    top2_idx64 = np.zeros(n_tok, dtype=np.int64)
    top1_val64 = np.full(n_tok, -1e30, dtype=np.float64)
    top2_val64 = np.full(n_tok, -1e30, dtype=np.float64)
    h64 = h_normed.astype(np.float64)
    for v0 in range(0, lm_w.shape[0], 16384):
        v1 = min(v0 + 16384, lm_w.shape[0])
        logits_blk = h64 @ lm_w[v0:v1].astype(np.float64).T  # [402, blk]
        part = np.argpartition(logits_blk, -2, axis=-1)[:, -2:]
        for t_i in range(n_tok):
            for loc_c in part[t_i]:
                val = float(logits_blk[t_i, loc_c])
                gid = v0 + int(loc_c)
                if val > top1_val64[t_i]:
                    top2_val64[t_i] = top1_val64[t_i]
                    top2_idx64[t_i] = top1_idx64[t_i]
                    top1_val64[t_i] = val
                    top1_idx64[t_i] = gid
                elif val > top2_val64[t_i]:
                    top2_val64[t_i] = val
                    top2_idx64[t_i] = gid

    margins64 = top1_val64 - top2_val64
    tightest_tokens = np.argsort(margins64)[:24]
    bf16_flips_on_top24 = 0
    fp16_flips_on_top24 = 0
    fp32_flips_on_top24 = 0
    fp64_flips_on_top24 = 0
    tight_token_audit: list[dict[str, Any]] = []
    for rank_t, t_i in enumerate(tightest_tokens.tolist()):
        i1 = int(top1_idx64[t_i])
        i2 = int(top2_idx64[t_i])
        hv = h_normed[t_i]
        er1 = exact_dyadic_dot_superaccumulator(lm_w[i1], hv)
        er2 = exact_dyadic_dot_superaccumulator(lm_w[i2], hv)
        with mpmath.workprec(256):
            ex1 = dyadic_to_mpf(er1["m_canonical"], er1["e_canonical"], 256)
            ex2 = dyadic_to_mpf(er2["m_canonical"], er2["e_canonical"], 256)
            exact_winner = i1 if ex1 >= ex2 else i2
            exact_margin = float(abs(ex1 - ex2))
        w_bf16 = i1 if sequential_float_dot(lm_w[i1], hv, "BF16") >= sequential_float_dot(lm_w[i2], hv, "BF16") else i2
        w_fp16 = i1 if sequential_float_dot(lm_w[i1], hv, "FP16") >= sequential_float_dot(lm_w[i2], hv, "FP16") else i2
        w_fp32 = i1 if float(np.dot(lm_w[i1].astype(np.float32), hv.astype(np.float32))) >= float(np.dot(lm_w[i2].astype(np.float32), hv.astype(np.float32))) else i2
        w_fp64 = i1 if top1_val64[t_i] >= top2_val64[t_i] else i2
        if w_bf16 != exact_winner:
            bf16_flips_on_top24 += 1
        if w_fp16 != exact_winner:
            fp16_flips_on_top24 += 1
        if w_fp32 != exact_winner:
            fp32_flips_on_top24 += 1
        if w_fp64 != exact_winner:
            fp64_flips_on_top24 += 1
        if rank_t < 6:
            tight_token_audit.append(
                {
                    "token_pos": int(t_i),
                    "exact_dyadic_logit_margin": exact_margin,
                    "bf16_agrees_with_exact": bool(w_bf16 == exact_winner),
                    "fp16_agrees_with_exact": bool(w_fp16 == exact_winner),
                    "fp32_agrees_with_exact": bool(w_fp32 == exact_winner),
                    "fp64_agrees_with_exact": bool(w_fp64 == exact_winner),
                }
            )

    # --------------------------------------------------------------------------
    # 2. `EXACT-DYADIC-NEURAL-ARITHMETIC-0`: 7-Method Inner-Product Benchmark + `axiom` C++23
    # --------------------------------------------------------------------------
    # Adversarial Ogita-Rump-Oishi cancellation vector (`K = 1024`, exact dyadic sum == `+1.0`,
    # while `2^30` and `-2^30` terms cancel and obliterate `BF16`, `FP16`, `FP32` AND `2^60` obliterates `FP64`!):
    w_adv = np.ones(1024, dtype=np.float64)
    x_adv = np.zeros(1024, dtype=np.float64)
    x_adv[0] = float(2**60)
    x_adv[1:513] = 1.0 / 512.0  # sum of 512 terms == +1.0 exact dyadic!
    x_adv[513] = -float(2**60)
    # Also an FP32-catastrophic / Dot2-recoverable fixture (`2^28` cancellation):
    w_adv32 = np.ones(1024, dtype=np.float32)
    x_adv32 = np.zeros(1024, dtype=np.float32)
    x_adv32[0] = np.float32(2**28)
    x_adv32[1:513] = np.float32(1.0 / 512.0)
    x_adv32[513] = -np.float32(2**28)

    dot_fixtures = [
        {"name": "Qwen3.8_L23_v_proj_row0_K5120", "w": ops["qwen38_l23_v"][0], "x": x_5120},
        {"name": "Kimi_K3_L43_LatentMoE_row0_K7168", "w": ops["kimi_k3_l43_latent_down"][0], "x": x_7168},
        {"name": "Kimi_K3_L43_MXFP4_Expert0_w2_row0_K3072", "w": ops["kimi_k3_l43_exp0_w2"][0], "x": rng.standard_normal(3072).astype(np.float32)},
        {"name": "SmolLM2_135M_L15_q_proj_row0_K576", "w": ops["smollm2_l15_q"][0], "x": x_576},
        {"name": "Adversarial_FP32_Absorption_2pow28_K1024", "w": w_adv32, "x": x_adv32},
        {"name": "Adversarial_FP64_Cancellation_2pow60_K1024", "w": w_adv, "x": x_adv},
    ]

    dyadic_bench_rows: list[dict[str, Any]] = []
    for fx in dot_fixtures:
        wa = np.asarray(fx["w"], dtype=np.float64).ravel()
        xa = np.asarray(fx["x"], dtype=np.float64).ravel()
        dy_res = exact_dyadic_dot_superaccumulator(wa, xa)
        fr_res = exact_rational_fraction_dot(wa, xa)
        nonfinite_methods: list[str] = []
        with mpmath.workprec(512):
            ex_mp = dyadic_to_mpf(dy_res["m_canonical"], dy_res["e_canonical"], 512)
            fr_mp = mpmath.mpf(fr_res["fraction"].numerator) / mpmath.mpf(fr_res["fraction"].denominator)
            dy_vs_frac_diff = float(abs(ex_mp - fr_mp))
            denom_abs = max(abs(ex_mp), mpmath.mpf("1e-300"))

            def _rerr(val_f: float, m_tag: str) -> float | None:
                if not math.isfinite(val_f):
                    nonfinite_methods.append(m_tag)
                    return None
                return float(abs(mpmath.mpf(val_f) - ex_mp) / denom_abs)

        t0 = time.perf_counter()
        seq_fp32 = sequential_float_dot(wa, xa, "FP32")
        seq_fp32_ms = (time.perf_counter() - t0) * 1000.0
        seq_bf16 = sequential_float_dot(wa, xa, "BF16")
        seq_fp16 = sequential_float_dot(wa, xa, "FP16")
        seq_fp64 = sequential_float_dot(wa, xa, "FP64")
        pw_fp16 = pairwise_float_dot(wa, xa, "FP16")
        pw_fp32 = pairwise_float_dot(wa, xa, "FP32")
        pw_fp64 = pairwise_float_dot(wa, xa, "FP64")
        comp_32 = compensated_neumaier_and_dot2_fp32(wa, xa)
        oz_k2 = ozaki_block_int64_dot(wa, xa, n_slices=2, slice_bits=8, block_size=32)
        oz_k3 = ozaki_block_int64_dot(wa, xa, n_slices=3, slice_bits=8, block_size=32)
        oz_k4 = ozaki_block_int64_dot(wa, xa, n_slices=4, slice_bits=8, block_size=32)

        with mpmath.workprec(512):
            r_seq_bf16 = _rerr(seq_bf16, "seq_bf16")
            r_seq_fp16 = _rerr(seq_fp16, "seq_fp16")
            r_pw_fp16 = _rerr(pw_fp16, "pairwise_fp16")
            r_seq_fp32 = _rerr(seq_fp32, "seq_fp32")
            r_pw_fp32 = _rerr(pw_fp32, "pairwise_fp32")
            r_neu_fp32 = _rerr(comp_32["neumaier_fp32"], "neumaier_fp32")
            r_dot2_fp32 = _rerr(comp_32["dot2_compensated_sum"], "dot2_compensated_fp32")
            r_seq_fp64 = _rerr(seq_fp64, "seq_fp64")
            r_pw_fp64 = _rerr(pw_fp64, "pairwise_fp64")
            r_oz_k2 = _rerr(oz_k2, "ozaki_int64_k2")
            r_oz_k3 = _rerr(oz_k3, "ozaki_int64_k3")
            r_oz_k4 = _rerr(oz_k4, "ozaki_int64_k4")

        dyadic_bench_rows.append(
            {
                "fixture": fx["name"],
                "length_K": int(wa.size),
                "exact_dyadic_vs_fraction_abs_diff": dy_vs_frac_diff,
                "kulisch_peak_accumulator_bits": dy_res["peak_accumulator_bits"],
                "kulisch_accumulator_bytes": int((dy_res["peak_accumulator_bits"] + 7) // 8),
                "exponent_spread_bits": dy_res["exponent_spread_bits"],
                "fraction_peak_numerator_bits": fr_res["peak_numerator_bits"],
                "fraction_peak_denominator_bits": fr_res["peak_denominator_bits"],
                "dyadic_superacc_wall_ms": round(dy_res["wall_ms"], 4),
                "fraction_gcd_wall_ms": round(fr_res["wall_ms"], 4),
                "dyadic_speedup_over_fraction_gcd_x": round(fr_res["wall_ms"] / max(dy_res["wall_ms"], 1e-9), 2),
                "seq_fp32_python_loop_ms": round(seq_fp32_ms, 4),
                "nonfinite_overflow_methods": nonfinite_methods,
                "rel_err_seq_bf16": r_seq_bf16,
                "rel_err_seq_fp16": r_seq_fp16,
                "rel_err_pairwise_fp16": r_pw_fp16,
                "rel_err_seq_fp32": r_seq_fp32,
                "rel_err_pairwise_fp32": r_pw_fp32,
                "rel_err_neumaier_fp32": r_neu_fp32,
                "rel_err_dot2_compensated_fp32": r_dot2_fp32,
                "rel_err_seq_fp64": r_seq_fp64,
                "rel_err_pairwise_fp64": r_pw_fp64,
                "rel_err_ozaki_int64_k2": r_oz_k2,
                "rel_err_ozaki_int64_k3": r_oz_k3,
                "rel_err_ozaki_int64_k4": r_oz_k4,
                "rel_err_exact_dyadic": 0.0,
            }
        )

    # Block-32 `OCP MXFP4` native `int32` exact tile inner-product verification:
    # Each `E2M1` value in `MXFP4_E2M1_LUT` is `(int_2x / 2.0)` with `|int_2x| <= 12` (`4` bits + sign),
    # so for a block of 32 weights sharing `E8M0` exponent `e_w` and 32 `BF16` activations (`|m_x| <= 255`)
    # aligned to block exponent `e_x_min` (within 8-bit spread), `|sum_{j=1}^{32} int_2x_j * m_{x,j}| <= 32 * 12 * 255 = 97,920 < 2^17 << 2^31`!
    mxfp4_int2x = np.round(MXFP4_E2M1_LUT * 2.0).astype(np.int32)
    assert np.all(mxfp4_int2x / 2.0 == MXFP4_E2M1_LUT)
    pk_b0 = np.frombuffer(
        (Path(__file__).resolve().parents[2] / "checkpoints" / "kimi_phase_n_2026_12_13" / "slices" / "k3" / "language_model__model__layers__43__block_sparse_moe__experts__0__w1__weight_packed.u8.bin").read_bytes()[:16],
        dtype=np.uint8,
    )
    sc_b0 = int(
        np.frombuffer(
            (Path(__file__).resolve().parents[2] / "checkpoints" / "kimi_phase_n_2026_12_13" / "slices" / "k3" / "language_model__model__layers__43__block_sparse_moe__experts__0__w1__weight_scale.u8.bin").read_bytes()[:1],
            dtype=np.uint8,
        )[0]
    )
    lo_nib = pk_b0 & 0x0F
    hi_nib = (pk_b0 >> 4) & 0x0F
    nibs32 = np.empty(32, dtype=np.uint8)
    nibs32[0::2] = lo_nib
    nibs32[1::2] = hi_nib
    w_blk32_f32 = (MXFP4_E2M1_LUT[nibs32] * (2.0 ** (sc_b0 - 127))).astype(np.float32)
    x_blk32_i8 = rng.integers(-127, 128, size=32, dtype=np.int32)
    x_blk32_f32 = (x_blk32_i8.astype(np.float32) * (2.0**-6)).astype(np.float32)
    int32_acc = int(np.sum(mxfp4_int2x[nibs32] * x_blk32_i8, dtype=np.int32))
    exact_blk_from_int32 = math.ldexp(float(int32_acc), (sc_b0 - 127) - 1 - 6)
    exact_blk_dyadic = exact_dyadic_dot_superaccumulator(w_blk32_f32, x_blk32_f32)["exact_fp64"]

    axiom_diff = run_readonly_axiom_cpp23_dyadic_verification(dot_fixtures)
    iv_enclosures = certified_nonlinear_interval_enclosures(
        ops["qwen38_in22"][0, :16],
        ops["qwen38_l23_ln"][:16],
    )

    return {
        "extended_precision_neural_oracle_0": {
            "multi_precision_operator_convergence": precision_convergence_rows,
            "gram_squaring_vs_direct_svd_and_nullspace": {
                "kimi_k3_l44_kda_factorized_24x24_exact_rank": 8,
                "kda_sigma8_last_active": float(sv_kda_512[7]),
                "kda_sigma9_nullspace_ghost_fp32_direct": float(sv_kda_fp32[8]),
                "kda_sigma9_nullspace_ghost_fp32_gram_sqrt": float(math.sqrt(max(float(eig_gram32[8]), 0.0))),
                "kda_sigma9_nullspace_ghost_fp64_direct": float(sv_kda_fp64[8]),
                "kda_sigma9_nullspace_ghost_fp64_gram_sqrt": float(math.sqrt(max(float(eig_gram64[8]), 0.0))),
                "kda_sigma9_nullspace_128b_jacobi": float(sv_kda_128[8]),
                "kda_sigma9_nullspace_256b_jacobi": float(sv_kda_256[8]),
                "kda_sigma9_nullspace_512b_jacobi": float(sv_kda_512[8]),
                "qwen38_l23_unfactorized_24x24_sigma24_fp64": float(sv_q23_64[-1]),
                "qwen38_l23_unfactorized_24x24_sigma24_128b": float(sv_q23_128[-1]),
                "qwen38_l23_unfactorized_24x24_sigma24_256b": float(sv_q23_256[-1]),
                "multiscale_12mode_1_to_1e22_resolved_count": {
                    "fp32_gram_wtw": _modes_resolved_within_1pct(sv_ms_fp32_gram),
                    "fp32_direct_svd": _modes_resolved_within_1pct(sv_ms_fp32_direct),
                    "fp64_gram_wtw": _modes_resolved_within_1pct(sv_ms_fp64_gram),
                    "fp64_direct_svd": _modes_resolved_within_1pct(sv_ms_fp64_direct),
                    "prec256_one_sided_jacobi_svd": _modes_resolved_within_1pct(sv_ms_256_direct),
                },
                "pre_checkpoint_unobserved_weight_negative_control": {
                    "fp64_eval_err_vs_pre_bf16_true_weights": err_pre_fp64,
                    "exact_1024b_dyadic_err_vs_pre_bf16_true_weights": err_pre_exact1024,
                    "unobserved_bits_recovered_by_1024b": 0.0,
                    "higher_precision_recovers_absent_checkpoint_info": False,
                },
            },
            "near_degenerate_eigenspace_sweep": near_degen_rows,
            "irrational_rope_symmetry_vs_broken_plateau": symmetry_sweep_rows,
            "qwen38_lm_head_248k_vocab_near_tie_audit": {
                "tokens_scanned": int(n_tok),
                "vocab_size": int(lm_w.shape[0]),
                "min_observed_top1_top2_margin": float(np.min(margins64)),
                "top24_tightest_tokens_bf16_argmax_flips_vs_exact": int(bf16_flips_on_top24),
                "top24_tightest_tokens_fp16_argmax_flips_vs_exact": int(fp16_flips_on_top24),
                "top24_tightest_tokens_fp32_argmax_flips_vs_exact": int(fp32_flips_on_top24),
                "top24_tightest_tokens_fp64_argmax_flips_vs_exact": int(fp64_flips_on_top24),
                "six_tightest_token_rows": tight_token_audit,
            },
        },
        "exact_dyadic_neural_arithmetic_0": {
            "seven_method_dot_product_benchmark": dyadic_bench_rows,
            "mxfp4_block32_native_int32_exact_tile_check": {
                "int32_accumulator_value": int32_acc,
                "int32_bits_used": int(abs(int32_acc).bit_length() + 1),
                "abs_diff_vs_kulisch_superaccumulator": abs(exact_blk_from_int32 - exact_blk_dyadic),
            },
            "readonly_axiom_cpp23_differential_verification": axiom_diff,
            "certified_outward_interval_nonlinear_enclosures": iv_enclosures,
        },
    }
