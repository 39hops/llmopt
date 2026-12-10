"""Phase I `§2..§13 LEAN-ADAPTIVE-ADJOINT-SPECTRAL-0`:
Machine-checked Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`, `#print axioms` audited)
formal verification module for Foundations P–S:
  1. `PI_CERT_1`: Finite-sample nodal non-identifiability (`g(x) = f(x) + c * prod_{i=1}^4 (x - x_i)`).
  2. `PI_CERT_2`: Unsoundness of unguarded principal-branch inversion (`sqrt((-1)^2) != -1`)
     vs domain-guarded relational pre-image soundness (`u^2 = y <-> (u = sqrt(y) or u = -sqrt(y))` for `y >= 0`).
  3. `PI_CERT_3`: Continuous 2D `HasRealDerivAt` tangent-adjoint pairing conservation
     `eta' = J(t) eta /\\ a' = -J(t)^T a -> d/dt <a(t), eta(t)> = 0`.
  4. `PI_CERT_4`: Discrete 3-step reverse-mode chain-rule adjoint duality
     `<a_3, J_2 J_1 J_0 eta_0> = <J_0^T J_1^T J_2^T a_3, eta_0>`.
  5. `PI_CERT_5`: Coifman-Wickerhauser 2-level dyadic additive best-basis DP realizability
     and global optimality over all 5 admissible orthogonal tree partitions.
  6. `PI_CERT_6`: Classical non-orthogonal frame superposition energy & cross-coherence
     interference identity `||c1 d1 + c2 d2||^2 = c1^2 ||d1||^2 + c2^2 ||d2||^2 + 2 c1 c2 <d1, d2>`.
  7. `PI_CERT_7`: Laplace-resolvent exponential antiderivative `HasRealDerivAt` & finite-horizon
     remainder `d/dtau (-exp(-(lam+mu)*tau)/(lam+mu)) = exp(-mu*tau)*exp(-tau*lam)`.
  8. `PI_CERT_8`: Imaginary-time spectral-gap damping `exp(-tau*lam2)/exp(-tau*lam1) = exp(-tau*(lam2-lam1)) < 1`
     vs inverse backward amplification `exp(tau*(lam2-lam1)) > 1` (`lam2 > lam1, tau > 0`).
  9. `PI_CERT_9`: Continuous quadratic gradient-flow ODE `HasRealDerivAt` & Lyapunov energy
     dissipation `d/dt (1/2 * lam * w(t)^2) = -lam^2 * w(t)^2 <= 0` vs discrete GD stability
     `|1 - eta*lam| < 1 <-> 0 < eta < 2/lam`.
  10. `PI_CERT_10`: Unstructured candidate-landscape point-query indistinguishability witness
      (`E1` and `E2` identical on all `k != k_star` yet `E2 k_star < E1 k`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any


@dataclass(frozen=True)
class LeanPhaseICertSpec:
    cert_id: str
    category: str
    theorem_name: str
    source_expression: str
    claim_summary: str
    expected_status: str
    lean_block: str


def emit_lean_adaptive_adjoint_spectral_suite() -> tuple[str, list[LeanPhaseICertSpec]]:
    """Emit 10 machine-checked Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`)
    theorems formalizing Foundations P, Q, R, and S."""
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
            "lemma HasRealDerivAt.congr_eq {f g : ℝ → ℝ} {f' g' x : ℝ}",
            "    (hf : HasRealDerivAt f f' x) (hfg : ∀ t, f t = g t) (hd : f' = g') :",
            "    HasRealDerivAt g g' x := by",
            "  have hfun : f = g := funext hfg",
            "  rw [← hfun, ← hd]; exact hf",
            "",
            "lemma hasRealDerivAt_const (c x : ℝ) : HasRealDerivAt (fun _ => c) 0 x := by",
            "  intro ε hε",
            "  refine ⟨1, by norm_num, ?_⟩",
            "  intro h _",
            "  have h0 : |(c - c - 0 * h)| = 0 := by norm_num",
            "  rw [h0]",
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
            "  dsimp only",
            "  rw [heq]",
            "  have htri := abs_add_le (f (x + h) - f x - f' * h) (g (x + h) - g x - g' * h)",
            "  linarith",
            "",
            "lemma hasRealDerivAt_const_mul {f : ℝ → ℝ} {f' x : ℝ} (c : ℝ)",
            "    (hf : HasRealDerivAt f f' x) :",
            "    HasRealDerivAt (fun t => c * f t) (c * f') x := by",
            "  intro ε hε",
            "  rcases hf (ε / (|c| + 1)) (div_pos hε (by linarith [abs_nonneg c])) with ⟨δ, hδ, hb⟩",
            "  refine ⟨δ, hδ, ?_⟩",
            "  intro h hh",
            "  have h1 := hb h hh",
            "  have heq : c * f (x + h) - c * f x - (c * f') * h = c * (f (x + h) - f x - f' * h) := by ring",
            "  dsimp only",
            "  rw [heq, abs_mul]",
            "  have hpos : 0 < |c| + 1 := by linarith [abs_nonneg c]",
            "  have hmul : |c| * |f (x + h) - f x - f' * h| ≤ |c| * ((ε / (|c| + 1)) * |h|) :=",
            "    mul_le_mul_of_nonneg_left h1 (abs_nonneg c)",
            "  have hfrac : |c| * (ε / (|c| + 1)) ≤ ε := by",
            "    have hrw : |c| * (ε / (|c| + 1)) = (|c| * ε) / (|c| + 1) := by ring",
            "    rw [hrw, div_le_iff₀ hpos]",
            "    nlinarith [abs_nonneg c, hε]",
            "  have hstep : (|c| * (ε / (|c| + 1))) * |h| ≤ ε * |h| :=",
            "    mul_le_mul_of_nonneg_right hfrac (abs_nonneg h)",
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
            "  dsimp only",
            "  rw [hmain]",
            "  have ht1 := abs_add_le ((f (x + h) - f x - f' * h) * g x + f x * (g (x + h) - g x - g' * h))",
            "      ((f (x + h) - f x) * (g (x + h) - g x))",
            "  have ht2 := abs_add_le ((f (x + h) - f x - f' * h) * g x) (f x * (g (x + h) - g x - g' * h))",
            "  rw [abs_mul] at ht1",
            "  rw [abs_mul, abs_mul] at ht2",
            "  have hb_t1 : |f (x + h) - f x - f' * h| * |g x| ≤ (ε / 3) * |h| := by",
            "    have hgx : |g x| ≤ Mg := by dsimp [Mg]; linarith",
            "    have hm1 : |f (x + h) - f x - f' * h| * |g x| ≤ (ε1 * |h|) * Mg :=",
            "      mul_le_mul hr1 hgx (abs_nonneg _) (mul_nonneg (le_of_lt hε1) (abs_nonneg h))",
            "    have hm2 : ε1 * Mg ≤ ε / 3 := by",
            "      have hmul := mul_le_mul_of_nonneg_right hε1_b (le_of_lt hMg)",
            "      have hcancel : (ε / (3 * Mg)) * Mg = ε / 3 := by field_simp [ne_of_gt hMg]",
            "      linarith",
            "    have hm3 : (ε1 * |h|) * Mg = (ε1 * Mg) * |h| := by ring",
            "    rw [hm3] at hm1",
            "    exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "  have hb_t2 : |f x| * |g (x + h) - g x - g' * h| ≤ (ε / 3) * |h| := by",
            "    have hfx : |f x| ≤ Mf := by dsimp [Mf]; linarith",
            "    have hm1 : |f x| * |g (x + h) - g x - g' * h| ≤ Mf * (ε2 * |h|) :=",
            "      mul_le_mul hfx hr2 (abs_nonneg _) (le_of_lt hMf)",
            "    have hm2 : Mf * ε2 ≤ ε / 3 := by",
            "      have hmul := mul_le_mul_of_nonneg_left hε2_b (le_of_lt hMf)",
            "      have hcancel : Mf * (ε / (3 * Mf)) = ε / 3 := by field_simp [ne_of_gt hMf]",
            "      linarith",
            "    have hm3 : Mf * (ε2 * |h|) = (Mf * ε2) * |h| := by ring",
            "    rw [hm3] at hm1",
            "    exact le_trans hm1 (mul_le_mul_of_nonneg_right hm2 (abs_nonneg h))",
            "  have hb_t3 : |f (x + h) - f x| * |g (x + h) - g x| ≤ (ε / 3) * |h| := by",
            "    have hm1 : |f (x + h) - f x| * |g (x + h) - g x| ≤ (Kf * |h|) * (Kg * |h|) :=",
            "      mul_le_mul hdf hdg (abs_nonneg _) (mul_nonneg (le_of_lt hKf) (abs_nonneg h))",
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
            "-- Quadratic remainder bound |exp(z) - 1 - z| <= z^2 for |z| <= 1 via Real.exp_bound:",
            "lemma phase_i_exp_linear_quad_bound {z : ℝ} (hz : |z| ≤ 1) :",
            "    |Real.exp z - 1 - z| ≤ z ^ 2 := by",
            "  have hb := Real.exp_bound hz (by norm_num : 0 < 3)",
            "  have hsum : (∑ m ∈ Finset.range 3, z ^ m / (Nat.factorial m : ℝ)) = 1 + z + z ^ 2 / 2 := by",
            "    simp [Finset.sum_range_succ, Nat.factorial]",
            "    try ring",
            "  rw [hsum] at hb",
            "  norm_num [Nat.factorial] at hb",
            "  have habs0 : 0 ≤ |z| := abs_nonneg z",
            "  have hsq : |z| ^ 2 = z ^ 2 := sq_abs z",
            "  have h3 : |z| ^ 3 ≤ z ^ 2 := by",
            "    have hm : |z| ^ 2 * |z| ≤ |z| ^ 2 * 1 := mul_le_mul_of_nonneg_left hz (sq_nonneg |z|)",
            "    nlinarith [hsq]",
            "  have hhalf : |z ^ 2 / 2| = z ^ 2 / 2 := by",
            "    rw [abs_div, abs_of_nonneg (sq_nonneg z), abs_of_pos (by norm_num : (0 : ℝ) < 2)]",
            "  have htri : |Real.exp z - 1 - z| ≤ |Real.exp z - (1 + z + z ^ 2 / 2)| + |z ^ 2 / 2| := by",
            "    have heq : Real.exp z - 1 - z = (Real.exp z - (1 + z + z ^ 2 / 2)) + (z ^ 2 / 2) := by ring",
            "    rw [heq]; exact abs_add_le _ _",
            "  rw [hhalf] at htri",
            "  linarith [sq_nonneg z]",
            "",
            "lemma hasRealDerivAt_exp_linear (a x : ℝ) :",
            "    HasRealDerivAt (fun t => Real.exp (a * t)) (a * Real.exp (a * x)) x := by",
            "  intro ε hε",
            "  have hexp_pos : 0 < Real.exp (a * x) := Real.exp_pos (a * x)",
            "  have ha1_pos : 0 < |a| + 1 := by linarith [abs_nonneg a]",
            "  have hden_pos : 0 < Real.exp (a * x) * (a ^ 2 + 1) := mul_pos hexp_pos (by positivity)",
            "  let δ1 : ℝ := 1 / (|a| + 1)",
            "  let δ2 : ℝ := ε / (Real.exp (a * x) * (a ^ 2 + 1))",
            "  have hδ1 : 0 < δ1 := div_pos (by norm_num) ha1_pos",
            "  have hδ2 : 0 < δ2 := div_pos hε hden_pos",
            "  refine ⟨min δ1 δ2, lt_min hδ1 hδ2, ?_⟩",
            "  intro h hh",
            "  have hh1 : |h| ≤ δ1 := le_of_lt (lt_of_lt_of_le hh (min_le_left _ _))",
            "  have hh2 : |h| ≤ δ2 := le_of_lt (lt_of_lt_of_le hh (min_le_right _ _))",
            "  have hah_le : |a * h| ≤ 1 := by",
            "    rw [abs_mul]",
            "    have hm : |a| * |h| ≤ |a| * δ1 := mul_le_mul_of_nonneg_left hh1 (abs_nonneg a)",
            "    have hd : |a| * δ1 ≤ 1 := by",
            "      dsimp [δ1]; rw [mul_one_div, div_le_iff₀ ha1_pos]; linarith",
            "    exact le_trans hm hd",
            "  have hquad := phase_i_exp_linear_quad_bound hah_le",
            "  have hsplit : Real.exp (a * (x + h)) - Real.exp (a * x) - (a * Real.exp (a * x)) * h =",
            "      Real.exp (a * x) * (Real.exp (a * h) - 1 - a * h) := by",
            "    have hadd : a * (x + h) = a * x + a * h := by ring",
            "    rw [hadd, Real.exp_add]; ring",
            "  dsimp only",
            "  rw [hsplit, abs_mul, abs_of_pos hexp_pos]",
            "  have hmul1 : Real.exp (a * x) * |Real.exp (a * h) - 1 - a * h| ≤ Real.exp (a * x) * ((a * h) ^ 2) :=",
            "    mul_le_mul_of_nonneg_left hquad (le_of_lt hexp_pos)",
            "  have hsq_h : (a * h) ^ 2 = a ^ 2 * (|h| * |h|) := by",
            "    calc (a * h) ^ 2 = a ^ 2 * (h ^ 2) := by ring",
            "      _ = a ^ 2 * (|h| ^ 2) := by rw [sq_abs]",
            "      _ = a ^ 2 * (|h| * |h|) := by ring",
            "  rw [hsq_h] at hmul1",
            "  have hcoef : (Real.exp (a * x) * a ^ 2) * |h| ≤ ε := by",
            "    have hle1 : Real.exp (a * x) * a ^ 2 ≤ Real.exp (a * x) * (a ^ 2 + 1) := by nlinarith [hexp_pos]",
            "    have hle2 : (Real.exp (a * x) * a ^ 2) * |h| ≤ (Real.exp (a * x) * (a ^ 2 + 1)) * δ2 := by",
            "      have ha_nn : 0 ≤ Real.exp (a * x) * a ^ 2 := mul_nonneg (le_of_lt hexp_pos) (sq_nonneg a)",
            "      exact mul_le_mul hle1 hh2 (abs_nonneg h) (le_of_lt hden_pos)",
            "    have hc : (Real.exp (a * x) * (a ^ 2 + 1)) * δ2 = ε := by",
            "      dsimp [δ2]; field_simp [ne_of_gt hden_pos]",
            "    linarith",
            "  have hassoc : Real.exp (a * x) * (a ^ 2 * (|h| * |h|)) = ((Real.exp (a * x) * a ^ 2) * |h|) * |h| := by ring",
            "  rw [hassoc] at hmul1",
            "  exact le_trans hmul1 (mul_le_mul_of_nonneg_right hcoef (abs_nonneg h))",
            "",
        ]
    )

    specs: list[LeanPhaseICertSpec] = []

    # 1. PI_CERT_1: Finite-sample nodal non-identifiability (Foundation P)
    b1 = "\n".join(
        [
            "theorem lean_pi_cert1_nodal_non_identifiability",
            "    (f : ℝ → ℝ) (x1 x2 x3 x4 c xq : ℝ)",
            "    (hc : c ≠ 0) (h1 : xq ≠ x1) (h2 : xq ≠ x2) (h3 : xq ≠ x3) (h4 : xq ≠ x4) :",
            "    let g : ℝ → ℝ := fun x => f x + c * ((x - x1) * (x - x2) * (x - x3) * (x - x4))",
            "    g x1 = f x1 ∧ g x2 = f x2 ∧ g x3 = f x3 ∧ g x4 = f x4 ∧ g xq ≠ f xq := by",
            "  dsimp",
            "  refine ⟨by ring, by ring, by ring, by ring, ?_⟩",
            "  intro heq",
            "  have hzero : c * ((xq - x1) * (xq - x2) * (xq - x3) * (xq - x4)) = 0 := by linarith",
            "  have h10 : xq - x1 ≠ 0 := sub_ne_zero.mpr h1",
            "  have h20 : xq - x2 ≠ 0 := sub_ne_zero.mpr h2",
            "  have h30 : xq - x3 ≠ 0 := sub_ne_zero.mpr h3",
            "  have h40 : xq - x4 ≠ 0 := sub_ne_zero.mpr h4",
            "  have hprod_ne : c * ((xq - x1) * (xq - x2) * (xq - x3) * (xq - x4)) ≠ 0 :=",
            "    mul_ne_zero hc (mul_ne_zero (mul_ne_zero (mul_ne_zero h10 h20) h30) h40)",
            "  exact hprod_ne hzero",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_1_Finite_Sample_Nodal_Non_Identifiability",
            category="foundation_p_finite_sample_non_identifiability",
            theorem_name="lean_pi_cert1_nodal_non_identifiability",
            source_expression="g(x) = f(x) + c * prod_{i=1}^4 (x - x_i) agrees on all x_i while g(xq) != f(xq)",
            claim_summary="Proves finite-observation non-identifiability via nodal-vanishing perturbation",
            expected_status="CERTIFIED_PROVED",
            lean_block=b1,
        )
    )

    # 2. PI_CERT_2: Domain-guarded backward pre-images vs unsound principal-branch inversion (Foundation R)
    b2 = "\n".join(
        [
            "theorem lean_pi_cert2_domain_guarded_backward_preimage :",
            "    Real.sqrt (((-1 : ℝ)) ^ 2) ≠ (-1 : ℝ) ∧",
            "    (∀ x : ℝ, 0 ≤ x → Real.sqrt (x ^ 2) = x) ∧",
            "    (∀ u y : ℝ, 0 ≤ y → (u ^ 2 = y ↔ (u = Real.sqrt y ∨ u = -Real.sqrt y))) ∧",
            "    (∀ u y : ℝ, y < 0 → u ^ 2 ≠ y) := by",
            "  refine ⟨?_, ?_, ?_, ?_⟩",
            "  · have hnn : 0 ≤ Real.sqrt (((-1 : ℝ)) ^ 2) := Real.sqrt_nonneg _",
            "    linarith",
            "  · intro x hx",
            "    exact Real.sqrt_sq hx",
            "  · intro u y hy",
            "    have hsq : (Real.sqrt y) ^ 2 = y := Real.sq_sqrt hy",
            "    constructor",
            "    · intro hu",
            "      have hdiff : (u - Real.sqrt y) * (u + Real.sqrt y) = 0 := by linarith",
            "      rcases mul_eq_zero.mp hdiff with hpos | hneg",
            "      · exact Or.inl (by linarith)",
            "      · exact Or.inr (by linarith)",
            "    · intro hor",
            "      rcases hor with hp | hn",
            "      · rw [hp, hsq]",
            "      · rw [hn, neg_sq, hsq]",
            "  · intro u y hy",
            "    have hu2 : 0 ≤ u ^ 2 := sq_nonneg u",
            "    linarith",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_2_Domain_Guarded_Relational_Backward_Preimage",
            category="foundation_r_bidirectional_guarded_preimage",
            theorem_name="lean_pi_cert2_domain_guarded_backward_preimage",
            source_expression="sqrt((-1)^2) != -1; for y >= 0: u^2 = y <-> (u = sqrt(y) or u = -sqrt(y))",
            claim_summary="Refutes unguarded sqrt(x^2)=x and proves complete 2-branch guarded backward pre-image equivalence",
            expected_status="CERTIFIED_PROVED",
            lean_block=b2,
        )
    )

    # 3. PI_CERT_3: Continuous HasRealDerivAt tangent-adjoint pairing conservation (Foundation R)
    b3 = "\n".join(
        [
            "theorem lean_pi_cert3_continuous_tangent_adjoint_conservation",
            "    (η1 η2 a1 a2 : ℝ → ℝ) (j11 j12 j21 j22 t : ℝ)",
            "    (hη1 : HasRealDerivAt η1 (j11 * η1 t + j12 * η2 t) t)",
            "    (hη2 : HasRealDerivAt η2 (j21 * η1 t + j22 * η2 t) t)",
            "    (ha1 : HasRealDerivAt a1 (-(j11 * a1 t + j21 * a2 t)) t)",
            "    (ha2 : HasRealDerivAt a2 (-(j12 * a1 t + j22 * a2 t)) t) :",
            "    HasRealDerivAt (fun s => a1 s * η1 s + a2 s * η2 s) 0 t := by",
            "  have hp1 := hasRealDerivAt_mul ha1 hη1",
            "  have hp2 := hasRealDerivAt_mul ha2 hη2",
            "  have hsum := hasRealDerivAt_add hp1 hp2",
            "  exact HasRealDerivAt.congr_eq hsum (fun _ => rfl) (by ring)",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_3_Continuous_Tangent_Adjoint_Pairing_Conservation",
            category="foundation_r_continuous_tangent_adjoint_duality",
            theorem_name="lean_pi_cert3_continuous_tangent_adjoint_conservation",
            source_expression="eta' = J(t) eta /\\ a' = -J(t)^T a -> HasRealDerivAt (<a, eta>) 0 t",
            claim_summary="Proves continuous Fréchet-derivative conservation d/dt <a(t), eta(t)> = 0 along variational flows",
            expected_status="CERTIFIED_PROVED",
            lean_block=b3,
        )
    )

    # 4. PI_CERT_4: Discrete multi-step reverse-mode chain-rule adjoint duality (Foundation R)
    b4 = "\n".join(
        [
            "def mat2_vec (m11 m12 m21 m22 v1 v2 : ℝ) : ℝ × ℝ :=",
            "  (m11 * v1 + m12 * v2, m21 * v1 + m22 * v2)",
            "",
            "def mat2T_vec (m11 m12 m21 m22 w1 w2 : ℝ) : ℝ × ℝ :=",
            "  (m11 * w1 + m21 * w2, m12 * w1 + m22 * w2)",
            "",
            "def dot2 (u v : ℝ × ℝ) : ℝ := u.1 * v.1 + u.2 * v.2",
            "",
            "theorem lean_pi_cert4_discrete_multistep_reverse_adjoint_duality",
            "    (a11 a12 a21 a22 b11 b12 b21 b22 c11 c12 c21 c22 e1 e2 w1 w2 : ℝ) :",
            "    let η1 := mat2_vec a11 a12 a21 a22 e1 e2",
            "    let η2 := mat2_vec b11 b12 b21 b22 η1.1 η1.2",
            "    let η3 := mat2_vec c11 c12 c21 c22 η2.1 η2.2",
            "    let adj2 := mat2T_vec c11 c12 c21 c22 w1 w2",
            "    let adj1 := mat2T_vec b11 b12 b21 b22 adj2.1 adj2.2",
            "    let adj0 := mat2T_vec a11 a12 a21 a22 adj1.1 adj1.2",
            "    dot2 (w1, w2) η3 = dot2 adj0 (e1, e2) := by",
            "  dsimp [mat2_vec, mat2T_vec, dot2]",
            "  ring",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_4_Discrete_Multistep_Reverse_Adjoint_Duality",
            category="foundation_r_discrete_reverse_vjp_duality",
            theorem_name="lean_pi_cert4_discrete_multistep_reverse_adjoint_duality",
            source_expression="<a_3, J_2 J_1 J_0 eta_0> = <J_0^T J_1^T J_2^T a_3, eta_0>",
            claim_summary="Proves exact discrete multi-step reverse-mode VJP vs forward-mode JVP pairing identity",
            expected_status="CERTIFIED_PROVED",
            lean_block=b4,
        )
    )

    # 5. PI_CERT_5: Coifman-Wickerhauser 2-level dyadic additive best-basis DP optimality (Foundation Q)
    b5 = "\n".join(
        [
            "theorem lean_pi_cert5_coifman_wickerhauser_dyadic_dp_optimality",
            "    (c_root c_l c_r c_ll c_lr c_rl c_rr : ℝ) :",
            "    let dp_l := min c_l (c_ll + c_lr)",
            "    let dp_r := min c_r (c_rl + c_rr)",
            "    let dp_best := min c_root (dp_l + dp_r)",
            "    (dp_best = c_root ∨",
            "     dp_best = c_l + c_r ∨",
            "     dp_best = (c_ll + c_lr) + c_r ∨",
            "     dp_best = c_l + (c_rl + c_rr) ∨",
            "     dp_best = (c_ll + c_lr) + (c_rl + c_rr)) ∧",
            "    dp_best ≤ c_root ∧",
            "    dp_best ≤ c_l + c_r ∧",
            "    dp_best ≤ (c_ll + c_lr) + c_r ∧",
            "    dp_best ≤ c_l + (c_rl + c_rr) ∧",
            "    dp_best ≤ (c_ll + c_lr) + (c_rl + c_rr) := by",
            "  intro dp_l dp_r dp_best",
            "  have hl1 : dp_l ≤ c_l := min_le_left _ _",
            "  have hl2 : dp_l ≤ c_ll + c_lr := min_le_right _ _",
            "  have hr1 : dp_r ≤ c_r := min_le_left _ _",
            "  have hr2 : dp_r ≤ c_rl + c_rr := min_le_right _ _",
            "  have hb_root : dp_best ≤ c_root := min_le_left _ _",
            "  have hb_sum : dp_best ≤ dp_l + dp_r := min_le_right _ _",
            "  have hreal : dp_best = c_root ∨ dp_best = c_l + c_r ∨ dp_best = (c_ll + c_lr) + c_r ∨",
            "      dp_best = c_l + (c_rl + c_rr) ∨ dp_best = (c_ll + c_lr) + (c_rl + c_rr) := by",
            "    rcases min_cases c_root (dp_l + dp_r) with ⟨h0, _⟩ | ⟨h0, _⟩",
            "    · exact Or.inl h0",
            "    · rcases min_cases c_l (c_ll + c_lr) with ⟨hl, _⟩ | ⟨hl, _⟩ <;>",
            "        rcases min_cases c_r (c_rl + c_rr) with ⟨hr, _⟩ | ⟨hr, _⟩",
            "      · exact Or.inr (Or.inl (by linarith))",
            "      · exact Or.inr (Or.inr (Or.inr (Or.inl (by linarith))))",
            "      · exact Or.inr (Or.inr (Or.inl (by linarith)))",
            "      · exact Or.inr (Or.inr (Or.inr (Or.inr (by linarith))))",
            "  refine ⟨hreal, hb_root, by linarith, by linarith, by linarith, by linarith⟩",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_5_Coifman_Wickerhauser_Dyadic_Best_Basis_DP_Optimality",
            category="foundation_q_additive_best_basis_dp",
            theorem_name="lean_pi_cert5_coifman_wickerhauser_dyadic_dp_optimality",
            source_expression="dp_best = min(c_root, min(c_l, c_ll+c_lr) + min(c_r, c_rl+c_rr)) is optimal over all 5 cuts",
            claim_summary="Proves Coifman-Wickerhauser bottom-up additive-cost DP realizability and global optimality over dyadic cuts",
            expected_status="CERTIFIED_PROVED",
            lean_block=b5,
        )
    )

    # 6. PI_CERT_6: Classical frame superposition interference energy & crosstalk (Foundation Q)
    b6 = "\n".join(
        [
            "def norm_sq3 (u1 u2 u3 : ℝ) : ℝ := u1 ^ 2 + u2 ^ 2 + u3 ^ 2",
            "def inner3 (u1 u2 u3 v1 v2 v3 : ℝ) : ℝ := u1 * v1 + u2 * v2 + u3 * v3",
            "",
            "theorem lean_pi_cert6_classical_frame_superposition_interference",
            "    (c1 c2 d11 d12 d13 d21 d22 d23 : ℝ) :",
            "    norm_sq3 (c1 * d11 + c2 * d21) (c1 * d12 + c2 * d22) (c1 * d13 + c2 * d23) =",
            "      c1 ^ 2 * norm_sq3 d11 d12 d13 + c2 ^ 2 * norm_sq3 d21 d22 d23 +",
            "      2 * c1 * c2 * inner3 d11 d12 d13 d21 d22 d23 ∧",
            "    (norm_sq3 d11 d12 d13 = 1 →",
            "      inner3 d11 d12 d13 (c1 * d11 + c2 * d21) (c1 * d12 + c2 * d22) (c1 * d13 + c2 * d23) - c1 =",
            "      c2 * inner3 d11 d12 d13 d21 d22 d23) := by",
            "  unfold norm_sq3 inner3",
            "  refine ⟨by ring, ?_⟩",
            "  intro hunit",
            "  calc d11 * (c1 * d11 + c2 * d21) + d12 * (c1 * d12 + c2 * d22) + d13 * (c1 * d13 + c2 * d23) - c1",
            "      = c1 * ((d11 ^ 2 + d12 ^ 2 + d13 ^ 2) - 1) + c2 * (d11 * d21 + d12 * d22 + d13 * d23) := by ring",
            "    _ = c2 * (d11 * d21 + d12 * d22 + d13 * d23) := by rw [hunit]; ring",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_6_Classical_Frame_Superposition_Coherence_Interference",
            category="foundation_q_classical_frame_superposition",
            theorem_name="lean_pi_cert6_classical_frame_superposition_interference",
            source_expression="||c1 d1 + c2 d2||^2 = c1^2||d1||^2 + c2^2||d2||^2 + 2 c1 c2 <d1,d2>; crosstalk = c2 <d1,d2>",
            claim_summary="Proves classical frame superposition energy decomposition and exact linear readout coherence crosstalk",
            expected_status="CERTIFIED_PROVED",
            lean_block=b6,
        )
    )

    # 7. PI_CERT_7: Laplace-resolvent antiderivative & finite-horizon remainder (Foundation S)
    b7 = "\n".join(
        [
            "theorem lean_pi_cert7_laplace_resolvent_antiderivative_and_horizon",
            "    (lam mu tau T : ℝ) (hsum : 0 < lam + mu) :",
            "    let F : ℝ → ℝ := fun s => (-(1 / (lam + mu))) * Real.exp ((-(lam + mu)) * s)",
            "    HasRealDerivAt F (Real.exp (-(mu * tau)) * Real.exp (-(tau * lam))) tau ∧",
            "    F T - F 0 = 1 / (lam + mu) - Real.exp ((-(lam + mu)) * T) / (lam + mu) ∧",
            "    0 < Real.exp ((-(lam + mu)) * T) / (lam + mu) := by",
            "  intro F",
            "  have hne : lam + mu ≠ 0 := ne_of_gt hsum",
            "  have hexp := hasRealDerivAt_exp_linear (-(lam + mu)) tau",
            "  have hscaled := hasRealDerivAt_const_mul (-(1 / (lam + mu))) hexp",
            "  have hder : HasRealDerivAt F (Real.exp (-(mu * tau)) * Real.exp (-(tau * lam))) tau := by",
            "    refine HasRealDerivAt.congr_eq hscaled (fun _ => rfl) ?_",
            "    have hmul_exp : Real.exp ((-(lam + mu)) * tau) = Real.exp (-(mu * tau)) * Real.exp (-(tau * lam)) := by",
            "      rw [← Real.exp_add]",
            "      congr 1; ring",
            "    calc (-(1 / (lam + mu))) * ((-(lam + mu)) * Real.exp ((-(lam + mu)) * tau))",
            "        = Real.exp ((-(lam + mu)) * tau) := by field_simp [hne]; try ring",
            "      _ = Real.exp (-(mu * tau)) * Real.exp (-(tau * lam)) := hmul_exp",
            "  have hftc : F T - F 0 = 1 / (lam + mu) - Real.exp ((-(lam + mu)) * T) / (lam + mu) := by",
            "    dsimp [F]",
            "    have hz : (-(lam + mu)) * (0 : ℝ) = 0 := by ring",
            "    rw [hz, Real.exp_zero]",
            "    field_simp [hne]; try ring",
            "  have htail : 0 < Real.exp ((-(lam + mu)) * T) / (lam + mu) :=",
            "    div_pos (Real.exp_pos _) hsum",
            "  exact ⟨hder, hftc, htail⟩",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_7_Laplace_Resolvent_Antiderivative_And_Finite_Horizon_Remainder",
            category="foundation_s_shared_spectral_laplace_resolvent",
            theorem_name="lean_pi_cert7_laplace_resolvent_antiderivative_and_horizon",
            source_expression="d/dtau (-(1/(lam+mu)) exp(-(lam+mu) tau)) = exp(-mu tau) exp(-tau lam) for lam+mu > 0",
            claim_summary="Proves exact Laplace-resolvent exponential antiderivative and finite-cutoff remainder 1/(lam+mu) - exp(-(lam+mu)T)/(lam+mu)",
            expected_status="CERTIFIED_PROVED",
            lean_block=b7,
        )
    )

    # 8. PI_CERT_8: Imaginary-time spectral-gap damping vs backward inverse amplification (Foundation S)
    b8 = "\n".join(
        [
            "theorem lean_pi_cert8_imaginary_time_damping_vs_inverse_blowup",
            "    (lam1 lam2 tau : ℝ) (hgap : lam1 < lam2) (htau : 0 < tau) :",
            "    Real.exp (-(tau * lam2)) / Real.exp (-(tau * lam1)) = Real.exp (-(tau * (lam2 - lam1))) ∧",
            "    Real.exp (-(tau * (lam2 - lam1))) < 1 ∧",
            "    1 < Real.exp (tau * (lam2 - lam1)) := by",
            "  have hratio : Real.exp (-(tau * lam2)) / Real.exp (-(tau * lam1)) =",
            "      Real.exp (-(tau * (lam2 - lam1))) := by",
            "    rw [← Real.exp_sub]",
            "    congr 1; ring",
            "  have hpos : 0 < tau * (lam2 - lam1) := mul_pos htau (by linarith)",
            "  have hneg : -(tau * (lam2 - lam1)) < 0 := by linarith",
            "  have hdamp : Real.exp (-(tau * (lam2 - lam1))) < 1 := by",
            "    rw [← Real.exp_zero]",
            "    exact Real.exp_lt_exp.mpr hneg",
            "  have hblow : 1 < Real.exp (tau * (lam2 - lam1)) := by",
            "    rw [← Real.exp_zero]",
            "    exact Real.exp_lt_exp.mpr hpos",
            "  exact ⟨hratio, hdamp, hblow⟩",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_8_Imaginary_Time_Spectral_Gap_Damping_Vs_Inverse_Blowup",
            category="foundation_s_imaginary_time_filtering_vs_inversion",
            theorem_name="lean_pi_cert8_imaginary_time_damping_vs_inverse_blowup",
            source_expression="exp(-tau*lam2)/exp(-tau*lam1) = exp(-tau*(lam2-lam1)) < 1 and exp(tau*(lam2-lam1)) > 1",
            claim_summary="Proves forward imaginary-time excited-mode contraction and exponential ill-conditioning of backward inverse filtering",
            expected_status="CERTIFIED_PROVED",
            lean_block=b8,
        )
    )

    # 9. PI_CERT_9: Quadratic gradient-flow ODE, Lyapunov dissipation, & discrete GD stability (Foundation S)
    b9 = "\n".join(
        [
            "theorem lean_pi_cert9_gradient_flow_lyapunov_and_gd_stability",
            "    (lam w0 t eta : ℝ) (hlam : 0 < lam) :",
            "    let w : ℝ → ℝ := fun s => w0 * Real.exp ((-lam) * s)",
            "    HasRealDerivAt w (-(lam * w t)) t ∧",
            "    HasRealDerivAt (fun s => ((1 / 2 : ℝ) * lam) * (w s * w s)) (-(lam ^ 2 * (w t) ^ 2)) t ∧",
            "    -(lam ^ 2 * (w t) ^ 2) ≤ 0 ∧",
            "    (|1 - eta * lam| < 1 ↔ (0 < eta ∧ eta < 2 / lam)) := by",
            "  intro w",
            "  have hexp := hasRealDerivAt_exp_linear (-lam) t",
            "  have hw_raw := hasRealDerivAt_const_mul w0 hexp",
            "  have hw : HasRealDerivAt w (-(lam * w t)) t :=",
            "    HasRealDerivAt.congr_eq hw_raw (fun _ => rfl) (by dsimp [w]; ring)",
            "  have hw_sq := hasRealDerivAt_mul hw hw",
            "  have hlyap_raw := hasRealDerivAt_const_mul ((1 / 2 : ℝ) * lam) hw_sq",
            "  have hlyap : HasRealDerivAt (fun s => ((1 / 2 : ℝ) * lam) * (w s * w s)) (-(lam ^ 2 * (w t) ^ 2)) t :=",
            "    HasRealDerivAt.congr_eq hlyap_raw (fun _ => rfl) (by ring)",
            "  have hdiss : -(lam ^ 2 * (w t) ^ 2) ≤ 0 := by",
            "    have hnn : 0 ≤ (lam * w t) ^ 2 := sq_nonneg (lam * w t)",
            "    nlinarith",
            "  have hstab : |1 - eta * lam| < 1 ↔ (0 < eta ∧ eta < 2 / lam) := by",
            "    rw [abs_lt]",
            "    constructor",
            "    · intro ⟨hl, hr⟩",
            "      have hprod_pos : 0 < eta * lam := by linarith",
            "      have heta_pos : 0 < eta := by",
            "        by_contra hgt",
            "        have hle : eta ≤ 0 := not_lt.mp hgt",
            "        have hnp : eta * lam ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hle (le_of_lt hlam)",
            "        linarith",
            "      have heta_ub : eta < 2 / lam := by",
            "        rw [lt_div_iff₀ hlam]; linarith",
            "      exact ⟨heta_pos, heta_ub⟩",
            "    · intro ⟨heta0, heta2⟩",
            "      have hprod_lt : eta * lam < 2 := (lt_div_iff₀ hlam).mp heta2",
            "      have hprod_gt : 0 < eta * lam := mul_pos heta0 hlam",
            "      exact ⟨by linarith, by linarith⟩",
            "  exact ⟨hw, hlyap, hdiss, hstab⟩",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_9_Quadratic_Gradient_Flow_Lyapunov_And_Discrete_GD_Stability",
            category="foundation_s_gradient_flow_vs_discrete_gd",
            theorem_name="lean_pi_cert9_gradient_flow_lyapunov_and_gd_stability",
            source_expression="w'(t) = -lam w(t), d/dt (1/2 lam w^2) = -lam^2 w^2 <= 0, |1 - eta*lam| < 1 <-> 0 < eta < 2/lam",
            claim_summary="Proves continuous quadratic gradient-flow ODE, monotone Lyapunov dissipation, and discrete GD stability interval",
            expected_status="CERTIFIED_PROVED",
            lean_block=b9,
        )
    )

    # 10. PI_CERT_10: Unstructured candidate-landscape point-query indistinguishability (Foundation Q)
    b10 = "\n".join(
        [
            "theorem lean_pi_cert10_unstructured_landscape_indistinguishability",
            "    (M : Nat) (k_star : Fin M) (e_base delta : ℝ) (hdelta : 0 < delta) :",
            "    let E1 : Fin M → ℝ := fun _ => e_base",
            "    let E2 : Fin M → ℝ := fun k => if k = k_star then e_base - delta else e_base",
            "    (∀ k : Fin M, k ≠ k_star → E1 k = E2 k) ∧",
            "    E2 k_star < E1 k_star ∧",
            "    (∀ k : Fin M, E2 k_star ≤ E1 k) := by",
            "  intro E1 E2",
            "  refine ⟨?_, ?_, ?_⟩",
            "  · intro k hk",
            "    dsimp [E1, E2]",
            "    rw [if_neg hk]",
            "  · dsimp [E1, E2]",
            "    rw [if_pos rfl]",
            "    linarith",
            "  · intro k",
            "    dsimp [E1, E2]",
            "    rw [if_pos rfl]",
            "    linarith",
            "",
        ]
    )
    specs.append(
        LeanPhaseICertSpec(
            cert_id="PI_CERT_10_Unstructured_Candidate_Landscape_Indistinguishability",
            category="foundation_q_diagonal_operator_no_shortcut",
            theorem_name="lean_pi_cert10_unstructured_landscape_indistinguishability",
            source_expression="E1(k)=E2(k) for all k != k_star while E2(k_star) = e_base - delta < E1(k)",
            claim_summary="Proves point-query indistinguishability on unstructured M-candidate landscapes (refuting <M-query diagonal shortcuts)",
            expected_status="CERTIFIED_PROVED",
            lean_block=b10,
        )
    )

    axiom_checks = "\n".join([f"#print axioms {s.theorem_name}" for s in specs] + ["", "end", ""])
    full_src = prelude + "\n" + "\n".join(s.lean_block for s in specs) + "\n" + axiom_checks
    return full_src, specs


def verify_lean_adaptive_adjoint_spectral_suite(repo_root: Path) -> dict[str, Any]:
    """Compile and audit all 10 Phase I adaptive-geometry, bidirectional-search,
    tangent-adjoint, and spectral-evolution Lean 4 theorems (`0` `sorry`, `0` `native_decide`,
    standard Lean axioms only)."""
    lean_src, specs = emit_lean_adaptive_adjoint_spectral_suite()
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
        "scope_qualification": (
            "Explicit machine-checked real-analytic, variational HasRealDerivAt, dyadic DP, "
            "classical frame interference, Laplace-resolvent, imaginary-time, quadratic gradient-flow, "
            "and discrete candidate-landscape theorems (PI_CERT_1..PI_CERT_10), not a general reflective "
            "verifier for arbitrary Python programs."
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
