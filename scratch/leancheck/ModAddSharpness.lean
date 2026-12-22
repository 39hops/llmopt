import ModAddWidthBridge
import SkipOne
import SkipFour

/-!
# Corrected Sharpness Minimums, Scalar-Chain Lower Bounds, Arbitrary Integer Priorities, and Rounding Semantics

Addresses the independent source-review audit findings (P0.1, P0.2 zero-bias obstruction,
P1.1–P1.3, AC1, AC4) over `Mathlib.Data.Real.Basic` only (preserving fast replay on minimal
`Real.Basic` checkouts; the full `Real.cos` / `Real.pi` periodicity theorems live in the
companion module `CosineModAdd.lean`):

1. **Direct Input-to-Score Skips (`SkipModAddNet`):**
   - Re-exports `SkipOne.minimum` (`n = 3`, exact minimum `1` over any linearly ordered
     commutative ring `R`, plus `ℝ` specialization `skip_mod_three_minimum_real`) while keeping
     `ModAddWidthBridge.exists_skip_width_two_mod_three_int` intact as a valid width-`2` upper witness.
   - Proves all five required mutation rejections on `SkipOne.net` (removing `A`, removing `B`,
     removing ReLU `w := 0`, perturbing decisive entry `T[1, 0]` by `-2`, and replacing strict
     comparison by weak membership).
   - Proves `skip_mod_two_minimum` (`n = 2`, exact minimum `1` over any linearly ordered
     commutative ring `R` and `ℝ`).
   - Re-exports `SkipFour.minimum` (`n = 4(k + 1)`, exact minimum `2` over `R` and `ℝ`) and
     `SkipFour.upper` (width-`2` upper bound for every `n = k + 1 ≥ 1`).
2. **Arbitrary Scalar Activation & Zero-Bias Obstruction:**
   - Defines `ActModAddNet σ R p d` (free output bias `β`) and `ZeroBiasActModAddNet σ R p d` (`β = 0`).
   - Proves `not_exists_act_width_zero` (`p ≥ 2`) and `not_exists_zeroBias_width_one_any_activation`
     (`p ≥ 3`, for **any** scalar activation `σ : R → R`, including `Real.cos` and `relu`).
   - Proves the exact folded-angle parity theorem `folded_cos_grid_injective` (`(4c + 1) mod 4n`
     has `n` distinct folded representatives `min k (4n - k)` for every `n ≥ 1`).
3. **Depth-`L` Scalar-Chain Obstruction & Depth-2 Maximum-Width `IsLeast` (`∀ p ≥ 2`):**
   - Proves `not_exists_monotone_scalar_feature` and `not_exists_antitone_scalar_feature` for all
     `p ≥ 2` over any linearly ordered commutative ring `R`.
   - Deduces `not_exists_arbitrary_depth_width_one_relu_chain` (any composition of `L` width-`1`
     ReLU layers fails for every `p ≥ 2`) and `two_layer_max_width_minimum`
     (`IsLeast {max d₁ d₂ | ∃ N : TwoLayerModAddNet F p d₁ d₂, N.IsStrictSolution} 2` for all `p ≥ 2`).
4. **Arbitrary Fixed Integer Priority Strictification (`M = 1 + max r - min r`):**
   - Proves `strictifyIntPriority_isStrictSolution` and `carbon_int_priority_spectrum` for arbitrary
     `r : ZMod p → ℤ`.
5. **Exact Grid Rounding Semantics (Floor vs. Round-to-Nearest vs. Negative Shifts):**
   - Proves `floor_negative_shift_drops_bin`, `nearest_erases_below_half_step`, and
     `floor_vs_nearest_three_quarter_step` (formalizing why `shift = (3/4) q` floors to `m * q`
     while rounding to nearest `(m + 1) * q`).
-/

namespace ModAddSharpness

open scoped BigOperators
open ModAddMinWidth ModAddWidthBridge

/-! ## Section 1: Direct-Skip Minimums (`n = 2`, `n = 3`, `4 ∣ n`) and Mutation Rejections -/

/-- Exact least hidden width `1` over `ℝ` for `ℤ/3ℤ` with direct additive input-to-score skips. -/
theorem skip_mod_three_minimum_real :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet ℝ 3 d, N.IsStrictSolution} 1 :=
  SkipOne.minimum ℝ

/-- Exact least hidden width `2` over `ℝ` for `ℤ/(4(k+1))ℤ` with direct additive skips. -/
theorem skip_multiple_four_minimum_real (k : ℕ) :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet ℝ (4 * (k + 1)) d, N.IsStrictSolution} 2 :=
  SkipFour.minimum ℝ k

private lemma sum_fin_one_sharp {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]

/-- Mutation 1 on `SkipOne.net`: removing first-operand skip `A` breaks strict correctness. -/
theorem skipOne_mut_remove_A_fails :
    ¬ ({ SkipOne.net with A := fun _ _ => 0 } : SkipModAddNet ℤ 3 1).IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one_sharp]
  decide

/-- Mutation 2 on `SkipOne.net`: removing second-operand skip `B` breaks strict correctness. -/
theorem skipOne_mut_remove_B_fails :
    ¬ ({ SkipOne.net with B := fun _ _ => 0 } : SkipModAddNet ℤ 3 1).IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one_sharp]
  decide

/-- Mutation 3 on `SkipOne.net`: removing the single ReLU unit (`w := 0`) breaks strict correctness. -/
theorem skipOne_mut_remove_relu_fails :
    ¬ ({ SkipOne.net with w := fun _ _ => 0 } : SkipModAddNet ℤ 3 1).IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one_sharp]
  decide

/-- Mutation 4 on `SkipOne.net`: altering decisive skip entry `T[1, 0]` by `-2` breaks strictness. -/
theorem skipOne_mut_decisive_entry_fails :
    ¬ ({ SkipOne.net with
          A := fun c a => SkipOne.net.A c a - if c.val = 1 ∧ a.val = 0 then 2 else 0 } :
        SkipModAddNet ℤ 3 1).IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one_sharp]
  decide

/-- Mutation 5 on `SkipModAddNet`: replacing strict comparison `<` by weak membership `≤`
collapses the minimum width from `1` to `0`. -/
theorem skip_weak_membership_collapses_to_zero (p : ℕ) :
    ∃ N : SkipModAddNet ℤ p 0, ∀ a b c : ZMod p, N.score c a b ≤ N.score (a + b) a b := by
  refine ⟨{ U := fun _ _ => 0, V := fun _ _ => 0, w := fun _ _ => 0,
            A := fun _ _ => 0, B := fun _ _ => 0 }, ?_⟩
  intro a b c
  simp [SkipModAddNet.score]

/-- Explicit integer width-`1` skip network at `n = 2`:
`h = [a + b - 1]_+`, `L_0 = 0`, `L_1 = 2(a + b) - 1 - 4[a + b - 1]_+` (margin `1`). -/
def skipModTwoNetInt : SkipModAddNet ℤ 2 1 where
  U a _ := a.val
  V b _ := (b.val : ℤ) - 1
  w c _ := if c.val = 0 then 0 else -4
  A c a := if c.val = 0 then 0 else 2 * (a.val : ℤ) - 1
  B c b := if c.val = 0 then 0 else 2 * (b.val : ℤ)

theorem skipModTwoNetInt_solves : skipModTwoNetInt.IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one_sharp]
  decide

def skipModTwoLifted (R : Type*) [CommRing R] : SkipModAddNet R 2 1 where
  U a i := ↑(skipModTwoNetInt.U a i)
  V b i := ↑(skipModTwoNetInt.V b i)
  w c i := ↑(skipModTwoNetInt.w c i)
  A c a := ↑(skipModTwoNetInt.A c a)
  B c b := ↑(skipModTwoNetInt.B c b)

theorem skip_mod_two_minimum (R : Type*) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R] :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet R 2 d, N.IsStrictSolution} 1 := by
  refine ⟨⟨skipModTwoLifted R, ?_⟩, ?_⟩
  · intro a b c hne
    have hcast : ∀ z : ZMod 2,
        (skipModTwoLifted R).score z a b = ↑(skipModTwoNetInt.score z a b) := by
      intro z
      simp only [SkipModAddNet.score, sum_fin_one_sharp, skipModTwoLifted, ModAddMinWidth.relu,
        Int.cast_add, Int.cast_mul, Int.cast_max, Int.cast_zero]
    rw [hcast, hcast, Int.cast_lt]
    exact skipModTwoNetInt_solves a b c hne
  · intro d hd
    change ∃ N : SkipModAddNet R 2 d, N.IsStrictSolution at hd
    by_cases h0 : d = 0
    · subst d
      exact False.elim (not_exists_skip_width_zero (R := R) 2 (by decide) hd)
    · omega

theorem skip_mod_two_minimum_real :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet ℝ 2 d, N.IsStrictSolution} 1 :=
  skip_mod_two_minimum ℝ

/-! ## Section 2: Arbitrary Scalar Activations, Zero-Bias Width-1 Obstruction, and Folded Angles -/

/-- One-hidden-layer additive network with an arbitrary scalar activation `σ : R → R` and
affine multiclass readout (with free output bias `β`). -/
structure ActModAddNet {R : Type*} (σ : R → R) (p d : ℕ) where
  U : ZMod p → Fin d → R
  V : ZMod p → Fin d → R
  w : ZMod p → Fin d → R
  β : ZMod p → R

def ActModAddNet.score {R : Type*} [Semiring R] {σ : R → R} {p d : ℕ}
    (net : ActModAddNet σ p d) (c a b : ZMod p) : R :=
  (∑ k : Fin d, net.w c k * σ (net.U a k + net.V b k)) + net.β c

def ActModAddNet.IsStrictSolution {R : Type*} [Semiring R] [LT R] {σ : R → R} {p d : ℕ}
    (net : ActModAddNet σ p d) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b → net.score c a b < net.score (a + b) a b

/-- Zero-output-bias (`β ≡ 0`) one-hidden-layer network with activation `σ : R → R`. -/
structure ZeroBiasActModAddNet {R : Type*} (σ : R → R) (p d : ℕ) where
  U : ZMod p → Fin d → R
  V : ZMod p → Fin d → R
  w : ZMod p → Fin d → R

def ZeroBiasActModAddNet.score {R : Type*} [Semiring R] {σ : R → R} {p d : ℕ}
    (net : ZeroBiasActModAddNet σ p d) (c a b : ZMod p) : R :=
  ∑ k : Fin d, net.w c k * σ (net.U a k + net.V b k)

def ZeroBiasActModAddNet.IsStrictSolution {R : Type*} [Semiring R] [LT R] {σ : R → R} {p d : ℕ}
    (net : ZeroBiasActModAddNet σ p d) : Prop :=
  ∀ a b c : ZMod p, c ≠ a + b → net.score c a b < net.score (a + b) a b

/-- Width `0` fails for every activation `σ` and every `p ≥ 2` even with free output bias `β`,
because constant scores `β_c` cannot make both `0` win on `(0, 0)` and `1` win on `(1, 0)`. -/
theorem not_exists_act_width_zero {R : Type*} [Semiring R] [LinearOrder R]
    (σ : R → R) (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ N : ActModAddNet σ p 0, N.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨N, hsol⟩
  let z0 : ZMod (k + 2) := 0
  let z1 : ZMod (k + 2) := ⟨1, by omega⟩
  have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
  have hz0 : z0 + z0 = z0 := add_zero z0
  have hz1 : z1 + z0 = z1 := add_zero z1
  have h0 := hsol z0 z0 z1 (by rw [hz0]; exact hne)
  have h1 := hsol z1 z0 z0 (by rw [hz1]; exact hne.symm)
  rw [hz0] at h0
  rw [hz1] at h1
  simp only [ActModAddNet.score, Finset.univ_eq_empty, Finset.sum_empty, zero_add] at h0 h1
  exact lt_asymm h0 h1

/-- Width `0` fails for zero-bias networks for every `p ≥ 2`. -/
theorem not_exists_zeroBias_width_zero {R : Type*} [Semiring R] [LinearOrder R]
    (σ : R → R) (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ N : ZeroBiasActModAddNet σ p 0, N.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨N, hsol⟩
  let z0 : ZMod (k + 2) := 0
  let z1 : ZMod (k + 2) := ⟨1, by omega⟩
  have hne : z1 ≠ z0 + z0 := by
    rw [add_zero]
    exact fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
  have h0 := hsol z0 z0 z1 hne
  simp only [ZeroBiasActModAddNet.score, Finset.univ_eq_empty, Finset.sum_empty] at h0
  exact lt_irrefl _ h0

/-- **Zero-Bias Width-1 Sign Obstruction (`∀ p ≥ 3`, Arbitrary Activation `σ`):**
With zero output bias (`β = 0`), a single scalar hidden feature `h = σ(U_a + V_b)` produces
homogeneous class scores `w_c * h`. Positive `h > 0` can only select the unique strict maximum
of `w`, negative `h < 0` can only select the unique strict minimum of `w`, and `h = 0` ties all
classes at `0`. Hence at most `2` classes can ever strictly win, ruling out every `p ≥ 3`
(including `σ = Real.cos` and `σ = relu`). -/
theorem not_exists_zeroBias_width_one_any_activation
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (σ : R → R) (p : ℕ) (hp : 3 ≤ p) :
    ¬ ∃ N : ZeroBiasActModAddNet σ p 1, N.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 3 := ⟨p - 3, by omega⟩
  rintro ⟨N, hsol⟩
  let c0 : ZMod (k + 3) := ⟨0, by omega⟩
  let c1 : ZMod (k + 3) := ⟨1, by omega⟩
  let c2 : ZMod (k + 3) := ⟨2, by omega⟩
  have h01 : c0 ≠ c1 := fun h => (by decide : 0 ≠ 1) (congrArg Fin.val h)
  have h02 : c0 ≠ c2 := fun h => (by decide : 0 ≠ 2) (congrArg Fin.val h)
  have h12 : c1 ≠ c2 := fun h => (by decide : 1 ≠ 2) (congrArg Fin.val h)
  -- For each `a ∈ {c0, c1, c2}`, cell `(a, c0)` has winning class `a + c0 = a`.
  have hextreme : ∀ a : ZMod (k + 3),
      (∀ d : ZMod (k + 3), d ≠ a → N.w d 0 < N.w a 0) ∨
      (∀ d : ZMod (k + 3), d ≠ a → N.w a 0 < N.w d 0) := by
    intro a
    have ha0 : a + c0 = a := by
      apply Fin.ext
      change (a.val + 0) % (k + 3) = a.val
      rw [Nat.add_zero, Nat.mod_eq_of_lt a.isLt]
    let hval : R := σ (N.U a 0 + N.V c0 0)
    rcases lt_trichotomy hval 0 with hneg | hzero | hpos
    · right
      intro d hda
      have hwin := hsol a c0 d (by rw [ha0]; exact hda)
      rw [ha0] at hwin
      simp only [ZeroBiasActModAddNet.score, sum_fin_one_sharp] at hwin
      change N.w d 0 * hval < N.w a 0 * hval at hwin
      have hsub : 0 < (N.w d 0 - N.w a 0) * (-hval) := by linarith
      have hneg_pos : 0 < -hval := neg_pos.mpr hneg
      by_contra hge
      have hle : N.w d 0 - N.w a 0 ≤ 0 := sub_nonpos.mpr (not_lt.mp hge)
      linarith [mul_nonpos_of_nonpos_of_nonneg hle hneg_pos.le]
    · exfalso
      -- Pick any rival `d ≠ a` among `c0, c1`
      let d : ZMod (k + 3) := if a = c0 then c1 else c0
      have hda : d ≠ a := by
        by_cases ha : a = c0
        · simp [d, ha, h01.symm]
        · simp [d, ha, Ne.symm ha]
      have hwin := hsol a c0 d (by rw [ha0]; exact hda)
      rw [ha0] at hwin
      simp only [ZeroBiasActModAddNet.score, sum_fin_one_sharp] at hwin
      change N.w d 0 * hval < N.w a 0 * hval at hwin
      rw [hzero, mul_zero, mul_zero] at hwin
      exact lt_irrefl _ hwin
    · left
      intro d hda
      have hwin := hsol a c0 d (by rw [ha0]; exact hda)
      rw [ha0] at hwin
      simp only [ZeroBiasActModAddNet.score, sum_fin_one_sharp] at hwin
      change N.w d 0 * hval < N.w a 0 * hval at hwin
      by_contra hge
      have hle : N.w a 0 ≤ N.w d 0 := not_lt.mp hge
      linarith [mul_le_mul_of_nonneg_right hle hpos.le]
  rcases hextreme c0 with h0max | h0min <;>
    rcases hextreme c1 with h1max | h1min <;>
    rcases hextreme c2 with h2max | h2min
  · exact lt_asymm (h0max c1 h01.symm) (h1max c0 h01)
  · exact lt_asymm (h0max c1 h01.symm) (h1max c0 h01)
  · exact lt_asymm (h0max c2 h02.symm) (h2max c0 h02)
  · exact lt_asymm (h1min c2 h12.symm) (h2min c1 h12)
  · exact lt_asymm (h1max c2 h12.symm) (h2max c1 h12)
  · exact lt_asymm (h0min c2 h02.symm) (h2min c0 h02)
  · exact lt_asymm (h0min c1 h01.symm) (h1min c0 h01)
  · exact lt_asymm (h0min c1 h01.symm) (h1min c0 h01)

/-- Exact folded-angle parity theorem underlying the shifted single-cosine construction
`x_c = cos(2πc/n + π/(2n)) = cos((4c + 1)π / (2n))`:
for every `n ≥ 1`, the folded integer angle representatives `min (4c + 1) (4n - (4c + 1))`
are strictly injective across `c ∈ Fin n` because `4c + 1 = 4n - (4d + 1)` would force
`4(c + d) + 2 = 4n`, impossible modulo `4`. -/
theorem folded_cos_grid_injective (n : ℕ) (c d : Fin n)
    (heq : min (4 * c.val + 1) (4 * n - (4 * c.val + 1)) =
           min (4 * d.val + 1) (4 * n - (4 * d.val + 1))) :
    c = d := by
  have hc : c.val < n := c.isLt
  have hd : d.val < n := d.isLt
  apply Fin.ext
  omega

/-! ## Section 3: Monotone Scalar-Chain Obstruction & Depth-2 `max(d₁, d₂)` Minimum -/

/-- **Monotone Scalar-Feature Obstruction (`∀ p ≥ 2`, Any Ordered Commutative Ring `R`):**
For any nondecreasing function `f : R → R` (`Monotone f`), no one-dimensional feature
`g(a, b) = f(U_a + V_b)` with affine multiclass readout `w_c * g(a, b) + β_c` can strictly
solve modular addition on `ℤ/pℤ` (`p ≥ 2`). -/
theorem not_exists_monotone_scalar_feature
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    {f : R → R} (hf : Monotone f) (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ (U V w β : ZMod p → R),
      ∀ a b c : ZMod p, c ≠ a + b →
        w c * f (U a + V b) + β c < w (a + b) * f (U a + V b) + β (a + b) := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨U, V, w, β, hsol⟩
  obtain ⟨aMin, _, haMin⟩ := Finset.exists_min_image Finset.univ U Finset.univ_nonempty
  obtain ⟨aMax, _, haMax⟩ := Finset.exists_max_image Finset.univ U Finset.univ_nonempty
  by_cases hUeq : U aMin = U aMax
  · -- `U` is constant across all residues!
    have hUconst : ∀ a : ZMod (k + 2), U a = U aMin := fun a =>
      le_antisymm ((haMax a (Finset.mem_univ a)).trans hUeq.symm.le) (haMin a (Finset.mem_univ a))
    let z0 : ZMod (k + 2) := 0
    let z1 : ZMod (k + 2) := ⟨1, by omega⟩
    have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
    have hz0 : z0 + z0 = z0 := add_zero z0
    have hz1 : z1 + z0 = z1 := add_zero z1
    have h0 := hsol z0 z0 z1 (by rw [hz0]; exact hne)
    have h1 := hsol z1 z0 z0 (by rw [hz1]; exact hne.symm)
    rw [hz0] at h0
    rw [hz1] at h1
    have hUz0 : U z0 = U aMin := hUconst z0
    have hUz1 : U z1 = U aMin := hUconst z1
    rw [hUz0] at h0
    rw [hUz1] at h1
    exact lt_asymm h0 h1
  · have hUne : aMax ≠ aMin := fun h => hUeq (congrArg U h.symm)
    let d : ZMod (k + 2) := aMax - aMin
    have hd_ne : d ≠ 0 := sub_ne_zero.mpr hUne
    obtain ⟨cMax, _, hcMax⟩ := Finset.exists_max_image Finset.univ w Finset.univ_nonempty
    let b : ZMod (k + 2) := cMax - aMin
    have habMin : aMin + b = cMax := add_sub_cancel aMin cMax
    have habMax : aMax + b = cMax + d := by dsimp [b, d]; ring
    have hc_ne : cMax + d ≠ cMax := by
      intro heq
      have h0 : d = 0 := by
        have := congrArg (fun z => z - cMax) heq
        simpa [add_sub_cancel_left] using this
      exact hd_ne h0
    have hwin1 := hsol aMin b (cMax + d) (by rw [habMin]; exact hc_ne)
    have hwin2 := hsol aMax b cMax (by rw [habMax]; exact hc_ne.symm)
    rw [habMin] at hwin1
    rw [habMax] at hwin2
    have htle : f (U aMin + V b) ≤ f (U aMax + V b) :=
      hf (by linarith [haMin aMax (Finset.mem_univ aMax)])
    have hwle : w (cMax + d) ≤ w cMax := hcMax (cMax + d) (Finset.mem_univ _)
    have hprod_pos : 0 < (w (cMax + d) - w cMax) * (f (U aMax + V b) - f (U aMin + V b)) := by
      linarith
    have hprod_nonpos : (w (cMax + d) - w cMax) * (f (U aMax + V b) - f (U aMin + V b)) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hwle) (sub_nonneg.mpr htle)
    linarith

/-- **Antitone Scalar-Feature Obstruction (`∀ p ≥ 2`):**
Also holds for any nonincreasing function `f : R → R` (`Antitone f`), by negating `(U, V)`. -/
theorem not_exists_antitone_scalar_feature
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    {f : R → R} (hf : Antitone f) (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ (U V w β : ZMod p → R),
      ∀ a b c : ZMod p, c ≠ a + b →
        w c * f (U a + V b) + β c < w (a + b) * f (U a + V b) + β (a + b) := by
  rintro ⟨U, V, w, β, hsol⟩
  have hmono : Monotone (fun x : R => f (-x)) := fun x y hxy => hf (neg_le_neg hxy)
  apply not_exists_monotone_scalar_feature hmono p hp
  refine ⟨fun a => -U a, fun b => -V b, w, β, ?_⟩
  intro a b c hne
  have hneg : -(-U a + -V b) = U a + V b := by ring
  simpa [hneg] using hsol a b c hne

/-- Arbitrary-depth width-`1` ReLU scalar chain: applies `relu` at layer 1, followed by any finite
list of 1D affine-ReLU layers `x ↦ relu(m * x + b)`. -/
def scalarReluChain {R : Type*} [CommRing R] [LinearOrder R] : List (R × R) → R → R
  | [], x => ModAddMinWidth.relu x
  | (m, b) :: rest, x => scalarReluChain rest (ModAddMinWidth.relu (m * x + b))

lemma scalarReluChain_mono_or_anti {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (layers : List (R × R)) :
    Monotone (scalarReluChain layers) ∨ Antitone (scalarReluChain layers) := by
  induction layers with
  | nil =>
    left
    intro x y hxy
    exact ModAddMinWidth.relu_mono hxy
  | cons mb rest ih =>
    rcases mb with ⟨m, b⟩
    rcases le_total 0 m with hm | hm
    · have hstep : Monotone (fun x : R => ModAddMinWidth.relu (m * x + b)) := by
        intro x y hxy
        exact ModAddMinWidth.relu_mono (by linarith [mul_le_mul_of_nonneg_left hxy hm])
      rcases ih with hmono | hanti
      · exact Or.inl (fun x y hxy => hmono (hstep hxy))
      · exact Or.inr (fun x y hxy => hanti (hstep hxy))
    · have hstep : Antitone (fun x : R => ModAddMinWidth.relu (m * x + b)) := by
        intro x y hxy
        exact ModAddMinWidth.relu_mono (by linarith [mul_le_mul_of_nonpos_left hxy hm])
      rcases ih with hmono | hanti
      · exact Or.inr (fun x y hxy => hmono (hstep hxy))
      · exact Or.inl (fun x y hxy => hanti (hstep hxy))

/-- **Arbitrary-Depth Width-1 ReLU Chain Impossibility (`∀ L, ∀ p ≥ 2`):**
No chain of width-`1` ReLU layers of any depth can strictly compute modular addition on `ℤ/pℤ`. -/
theorem not_exists_arbitrary_depth_width_one_relu_chain
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (layers : List (R × R)) (p : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ (U V w β : ZMod p → R),
      ∀ a b c : ZMod p, c ≠ a + b →
        w c * scalarReluChain layers (U a + V b) + β c <
          w (a + b) * scalarReluChain layers (U a + V b) + β (a + b) := by
  rcases scalarReluChain_mono_or_anti (R := R) layers with hmono | hanti
  · exact not_exists_monotone_scalar_feature hmono p hp
  · exact not_exists_antitone_scalar_feature hanti p hp

/-- Impossibility of `TwoLayerModAddNet` whenever `max d₁ d₂ ≤ 1` (`∀ p ≥ 2`). -/
theorem not_exists_two_layer_max_width_le_one
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d₁ d₂ : ℕ) (hp : 2 ≤ p) (hw : max d₁ d₂ ≤ 1) :
    ¬ ∃ N : TwoLayerModAddNet R p d₁ d₂, N.IsStrictSolution := by
  have hd1 : d₁ = 0 ∨ d₁ = 1 := by omega
  have hd2 : d₂ = 0 ∨ d₂ = 1 := by omega
  rintro ⟨N, hsol⟩
  rcases hd2 with rfl | rfl
  · -- `d₂ = 0`: constant scores `β c`
    obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
    let z0 : ZMod (k + 2) := 0
    let z1 : ZMod (k + 2) := ⟨1, by omega⟩
    have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
    have hz0 : z0 + z0 = z0 := add_zero z0
    have hz1 : z1 + z0 = z1 := add_zero z1
    have h0 := hsol z0 z0 z1 (by rw [hz0]; exact hne)
    have h1 := hsol z1 z0 z0 (by rw [hz1]; exact hne.symm)
    rw [hz0] at h0; rw [hz1] at h1
    simp only [TwoLayerModAddNet.score, Finset.univ_eq_empty, Finset.sum_empty, zero_add] at h0 h1
    exact lt_asymm h0 h1
  · rcases hd1 with rfl | rfl
    · -- `d₁ = 0, d₂ = 1`: `h₂` is constant `relu(b₂ 0)` across all `(a, b)`
      obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
      let z0 : ZMod (k + 2) := 0
      let z1 : ZMod (k + 2) := ⟨1, by omega⟩
      have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
      have hz0 : z0 + z0 = z0 := add_zero z0
      have hz1 : z1 + z0 = z1 := add_zero z1
      have h0 := hsol z0 z0 z1 (by rw [hz0]; exact hne)
      have h1 := hsol z1 z0 z0 (by rw [hz1]; exact hne.symm)
      rw [hz0] at h0; rw [hz1] at h1
      simp only [TwoLayerModAddNet.score, TwoLayerModAddNet.h₂, sum_fin_one_sharp,
        Finset.univ_eq_empty, Finset.sum_empty, zero_add] at h0 h1
      exact lt_asymm h0 h1
    · -- `d₁ = 1, d₂ = 1`: monotone/antitone 2-layer scalar ReLU chain
      let f : R → R := fun x =>
        ModAddMinWidth.relu (N.M 0 0 * ModAddMinWidth.relu x + N.b₂ 0)
      have hf : Monotone f ∨ Antitone f := by
        rcases le_total 0 (N.M 0 0) with hm | hm
        · left
          intro x y hxy
          exact ModAddMinWidth.relu_mono
            (by linarith [mul_le_mul_of_nonneg_left (ModAddMinWidth.relu_mono hxy) hm])
        · right
          intro x y hxy
          exact ModAddMinWidth.relu_mono
            (by linarith [mul_le_mul_of_nonpos_left (ModAddMinWidth.relu_mono hxy) hm])
      have hex : ∃ (U V w β : ZMod p → R),
          ∀ a b c : ZMod p, c ≠ a + b →
            w c * f (U a + V b) + β c < w (a + b) * f (U a + V b) + β (a + b) := by
        refine ⟨fun a => N.U a 0, fun b => N.V b 0, fun c => N.W c 0, N.β, ?_⟩
        intro a b c hne
        have h := hsol a b c hne
        simpa only [TwoLayerModAddNet.score, TwoLayerModAddNet.h₂, TwoLayerModAddNet.h₁,
          sum_fin_one_sharp, f] using h
      rcases hf with hmono | hanti
      · exact not_exists_monotone_scalar_feature hmono p hp hex
      · exact not_exists_antitone_scalar_feature hanti p hp hex

/-- **Exact Maximum-Hidden-Width Theorem for Two-Hidden-Layer ReLU Networks (`∀ p ≥ 2`):**
Under the objective `max d₁ d₂`, the exact minimum hidden-layer width of a two-hidden-layer
ReLU network with no skip connections on `ℤ/pℤ` is `2` for every `p ≥ 2` (dropping from `3` to
`2` for all `p ≥ 3`, and staying at `2` for `p = 2`). -/
theorem two_layer_max_width_minimum
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (p : ℕ) (hp : 2 ≤ p) :
    IsLeast {w : ℕ | ∃ (d₁ d₂ : ℕ) (N : TwoLayerModAddNet F p d₁ d₂),
      max d₁ d₂ = w ∧ N.IsStrictSolution} 2 := by
  refine ⟨⟨2, 2, ?_⟩, ?_⟩
  · obtain ⟨N, hN⟩ := exists_two_hidden_layer_width_two_strict_solution (F := F) p hp
    exact ⟨N, rfl, hN⟩
  · intro w hw
    rcases hw with ⟨d₁, d₂, N, rfl, hN⟩
    by_contra hlt
    exact not_exists_two_layer_max_width_le_one p d₁ d₂ hp (by omega) ⟨N, hN⟩

theorem two_layer_max_width_minimum_real (p : ℕ) (hp : 2 ≤ p) :
    IsLeast {w : ℕ | ∃ (d₁ d₂ : ℕ) (N : TwoLayerModAddNet ℝ p d₁ d₂),
      max d₁ d₂ = w ∧ N.IsStrictSolution} 2 :=
  two_layer_max_width_minimum (F := ℝ) p hp

/-! ## Section 4: Arbitrary Fixed Integer Priority Strictification (`M = 1 + max r - min r`) -/

private lemma list_sum_mul_left_int {d : ℕ} (l : List (Fin d)) (m : ℤ) (f : Fin d → ℤ) :
    (l.map (fun i => m * f i)).sum = m * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

/-- Division-free integer strictification for an **arbitrary** fixed integer priority ranking
`r : ZMod p → ℤ` (`p = k + 1`): scaling `(w, β)` by `M = 1 + max r - min r ≥ 1` and adding `r(c)`
to the readout bias preserves hidden units `(U, V)` and width `d` while converting any
`IsPrioritySolution net r` into `IsStrictSolution`. -/
def strictifyArbitraryPriorityInt {k d : ℕ}
    (net : ModAddNet ℤ (k + 1) d) (r : ZMod (k + 1) → ℤ) : ModAddNet ℤ (k + 1) d :=
  let rImg : Finset ℤ := Finset.univ.image r
  have hne : rImg.Nonempty := Finset.Nonempty.image Finset.univ_nonempty r
  let M : ℤ := 1 + rImg.max' hne - rImg.min' hne
  { U := net.U
    V := net.V
    w := fun c i => M * net.w c i
    β := fun c => M * net.β c + r c }

theorem strictifyArbitraryPriorityInt_isStrictSolution {k d : ℕ}
    (net : ModAddNet ℤ (k + 1) d) (r : ZMod (k + 1) → ℤ)
    (hsol : IsPrioritySolution net r) :
    (strictifyArbitraryPriorityInt net r).IsStrictSolution := by
  let rImg : Finset ℤ := Finset.univ.image r
  have hne_img : rImg.Nonempty := Finset.Nonempty.image Finset.univ_nonempty r
  let rMax : ℤ := rImg.max' hne_img
  let rMin : ℤ := rImg.min' hne_img
  let M : ℤ := 1 + rMax - rMin
  have hr_le : ∀ x : ZMod (k + 1), r x ≤ rMax := fun x =>
    Finset.le_max' rImg (r x) (Finset.mem_image_of_mem r (Finset.mem_univ x))
  have hr_ge : ∀ x : ZMod (k + 1), rMin ≤ r x := fun x =>
    Finset.min'_le rImg (r x) (Finset.mem_image_of_mem r (Finset.mem_univ x))
  have hM_pos : 1 ≤ M := by
    have := hr_ge (0 : ZMod (k + 1))
    have := hr_le (0 : ZMod (k + 1))
    dsimp [M]; omega
  have hscore : ∀ c a b : ZMod (k + 1),
      (strictifyArbitraryPriorityInt net r).score c a b = M * net.score c a b + r c := by
    intro c a b
    unfold ModAddNet.score strictifyArbitraryPriorityInt
    dsimp only
    change (∑ i : Fin d, (M * net.w c i) * ModAddMinWidth.relu (net.U a i + net.V b i)) +
        (M * net.β c + r c) =
      M * ((∑ i : Fin d, net.w c i * ModAddMinWidth.relu (net.U a i + net.V b i)) + net.β c) + r c
    have hmul : (∑ i : Fin d, (M * net.w c i) *
        ModAddMinWidth.relu (net.U a i + net.V b i)) =
        M * (∑ i : Fin d, net.w c i *
          ModAddMinWidth.relu (net.U a i + net.V b i)) := by
      have hassoc : (fun i : Fin d => (M * net.w c i) *
          ModAddMinWidth.relu (net.U a i + net.V b i)) =
          (fun i : Fin d => M * (net.w c i *
            ModAddMinWidth.relu (net.U a i + net.V b i))) := by
        funext i; ring
      rw [hassoc, sum_univ_eq_list_finRange, sum_univ_eq_list_finRange, list_sum_mul_left_int]
    rw [hmul]
    ring
  intro a b c hne
  rw [hscore, hscore]
  have hc_le : r c ≤ rMax := hr_le c
  have hab_ge : rMin ≤ r (a + b) := hr_ge (a + b)
  rcases hsol a b c hne with hlt | ⟨heq, hrlt⟩
  · have hdiff : 1 ≤ net.score (a + b) a b - net.score c a b := by omega
    have hMmul : M * 1 ≤ M * (net.score (a + b) a b - net.score c a b) :=
      mul_le_mul_of_nonneg_left hdiff (by omega)
    dsimp [M] at hMmul
    linarith
  · rw [heq]
    linarith

/-- **Arbitrary Fixed Integer Priority Spectrum (`∀ p ≥ 3`, `∀ r : ZMod p → ℤ`):**
Any fixed integer class priority `r` preserves the exact minimum hidden width `3` over `ℤ`. -/
theorem carbon_int_arbitrary_priority_spectrum (p d : ℕ) (hp : 3 ≤ p) (r : ZMod p → ℤ) :
    (∃ net : ModAddNet ℤ p d, IsPrioritySolution net r) ↔ 3 ≤ d := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 1 := ⟨p - 1, by omega⟩
  rw [← min_width_modular_addition_int_iff (k + 1) d hp]
  constructor
  · rintro ⟨net, hsol⟩
    exact ⟨strictifyArbitraryPriorityInt net r,
      strictifyArbitraryPriorityInt_isStrictSolution net r hsol⟩
  · rintro ⟨net, hstrict⟩
    exact ⟨net, fun a b c hne => Or.inl (hstrict a b c hne)⟩

/-! ## Section 5: Precision & Rounding Semantics (Floor vs. Round-to-Nearest vs. Negative Shift) -/

/-- Unique strict nearest-grid-point predicate on step-`q` uniform grid (`|x - k * q| < q / 2`). -/
def IsStrictNearestGrid {F : Type*} [Field F] [LinearOrder F]
    (q x : F) (k : ℤ) : Prop :=
  -(q / 2) < x - (k : F) * q ∧ x - (k : F) * q < q / 2

/-- 1. Under floor binning `[k * q, (k + 1) * q)`, a small **negative** shift `-q ≤ shift < 0`
at a grid point `m * q` immediately drops down to the lower bin `m - 1`. -/
theorem floor_negative_shift_drops_bin
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (m : ℤ) {q shift : F} (_hq : 0 < q) (hlo : -q ≤ shift) (hneg : shift < 0) :
    (((m - 1 : ℤ) : F) * q ≤ (m : F) * q + shift ∧
      (m : F) * q + shift < (m : F) * q) := by
  constructor
  · push_cast; linarith
  · linarith

/-- 2. Under round-to-nearest, shifts strictly smaller than half a grid step (`|shift| < q / 2`)
round back to the original grid point `m * q`. -/
theorem nearest_erases_below_half_step
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (m k : ℤ) {q shift : F} (hq : 0 < q)
    (hlo : -(q / 2) < shift) (hhi : shift < q / 2) :
    IsStrictNearestGrid q ((m : F) * q + shift) k ↔ k = m := by
  unfold IsStrictNearestGrid
  constructor
  · rintro ⟨hk_lo, hk_hi⟩
    have hdiff_lt : ((k - m : ℤ) : F) * q < q := by
      push_cast; linarith
    have hdiff_gt : -q < ((k - m : ℤ) : F) * q := by
      push_cast; linarith
    have h1 : ((k - m : ℤ) : F) < 1 := by
      by_contra hge
      linarith [mul_le_mul_of_nonneg_right (not_lt.mp hge) hq.le]
    have h2 : (-1 : F) < ((k - m : ℤ) : F) := by
      by_contra hle
      have hmul := mul_le_mul_of_nonneg_right (not_lt.mp hle) hq.le
      linarith
    have hi1 : k - m < 1 := by exact_mod_cast h1
    have hi2 : (-1 : ℤ) < k - m := by exact_mod_cast h2
    omega
  · rintro rfl
    exact ⟨by linarith, by linarith⟩

/-- 3. **Floor vs. Round-to-Nearest Divergence (`shift = (3 / 4) * q`, e.g., IEEE binary64
`1 + 3 * 2⁻⁵⁴` at `q = 2⁻⁵²`):**
At `shift = (3 / 4) * q`, step-`q` floor binning places `m * q + shift` in bin `m` (`m * q`),
whereas round-to-nearest strictly selects bin `m + 1` (`(m + 1) * q`, distance `q / 4 < q / 2`). -/
theorem floor_vs_nearest_three_quarter_step
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (m : ℤ) {q : F} (hq : 0 < q) :
    let x : F := (m : F) * q + (3 / 4 : F) * q
    ((m : F) * q ≤ x ∧ x < ((m + 1 : ℤ) : F) * q) ∧
      IsStrictNearestGrid q x (m + 1) := by
  intro x
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · dsimp [x]; linarith
  · dsimp [x]; push_cast; linarith
  · dsimp [x]; push_cast; linarith
  · dsimp [x]; push_cast; linarith

end ModAddSharpness

#print axioms ModAddSharpness.skip_mod_three_minimum_real
#print axioms ModAddSharpness.skip_multiple_four_minimum_real
#print axioms ModAddSharpness.skip_mod_two_minimum
#print axioms ModAddSharpness.skipOne_mut_remove_A_fails
#print axioms ModAddSharpness.skipOne_mut_remove_B_fails
#print axioms ModAddSharpness.skipOne_mut_remove_relu_fails
#print axioms ModAddSharpness.skipOne_mut_decisive_entry_fails
#print axioms ModAddSharpness.not_exists_act_width_zero
#print axioms ModAddSharpness.not_exists_zeroBias_width_one_any_activation
#print axioms ModAddSharpness.folded_cos_grid_injective
#print axioms ModAddSharpness.not_exists_arbitrary_depth_width_one_relu_chain
#print axioms ModAddSharpness.two_layer_max_width_minimum
#print axioms ModAddSharpness.carbon_int_arbitrary_priority_spectrum
#print axioms ModAddSharpness.nearest_erases_below_half_step
#print axioms ModAddSharpness.floor_vs_nearest_three_quarter_step
