import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import ModAddSharpness

/-!
# Exact Minimum Hidden Width of Cosine Modular Addition (`ℝ`, Affine vs. Zero Output Bias)

Addresses audit item P0.2 and AC4 with full Lean 4 kernel proofs over `ℝ` (`Real.cos`, `Real.pi`):

1. **Affine Readout (`β` free, original readout convention):**
   - `affine_minimum` (`∀ n ≥ 2`): **Exact minimum hidden width is `1`**!
     Shifting the phase by `φ = π / (2n)` (`U_a = 2πa/n + π/(4n)`, `V_b = 2πb/n + π/(4n)`) makes
     `x_c = cos((4c + 1)π / (2n))` strictly distinct across all `n` residue classes (because folded
     numerators `4c + 1 ≡ 1 (mod 4)` and `4n - (4d + 1) ≡ 3 (mod 4)` never collide on `[0, π]`, where
     `Real.injOn_cos` applies), and the quadratic affine readout `2 x_c h - x_c^2` achieves strict
     winning gap `(x_y - x_c)^2 > 0`. Width `0` is excluded by `not_exists_act_width_zero`.
2. **Zero Output Bias (`β ≡ 0`, homogeneous linear readout):**
   - `zeroBias_minimum_ge_three` (`∀ n ≥ 3`): **Exact minimum hidden width is `2`**!
     Two cosine units `cos(2π(a+b)/n)` and `cos(2π(a+b)/n - π/2) = sin(2π(a+b)/n)` with readout
     `(cos(2πc/n), sin(2πc/n))` evaluate to `cos(2π(y - c)/n) < 1 = cos 0` for `c ≠ y`, while
     width `≤ 1` is excluded by `not_exists_zeroBias_width_one_any_activation` and
     `not_exists_zeroBias_width_zero`.
   - `zeroBias_minimum_two` (`n = 2`): **Exact minimum hidden width is `1`**, realized by
     `cos(π(a + b)) ∈ {+1, -1}` with readout `w_0 = +1, w_1 = -1`.
-/

noncomputable section

namespace CosineModAdd

open scoped BigOperators
open Real ModAddSharpness

private lemma sum_fin_one_cos {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]

private lemma sum_fin_two_cos {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    (∑ k : Fin 2, f k) = f 0 + f 1 := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    omega
  rw [huniv, Finset.sum_pair (by decide : (0 : Fin 2) ≠ 1)]

/-! ## Section 1: Affine Readout (`β` Free) — Exact Minimum Width `1` for Every `n ≥ 2` -/

/-- Shifted angle `θ_n(m) = (4m + 1)π / (2n)` for `m : ℕ`. -/
def shiftedAngle (n m : ℕ) : ℝ :=
  ((4 * m + 1 : ℕ) : ℝ) * π / (2 * (n : ℝ))

/-- Class feature `x_c = cos((4c + 1)π / (2n))`. -/
def shiftedCosCode (k : ℕ) (c : ZMod (k + 2)) : ℝ :=
  cos (shiftedAngle (k + 2) c.val)

/-- Shifted width-`1` cosine network for `ℤ/(k+2)ℤ` with affine readout `2 x_c h - x_c^2`. -/
def shiftedCosWidthOneNet (k : ℕ) : ActModAddNet cos (k + 2) 1 :=
  let N : ℝ := ((k + 2 : ℕ) : ℝ)
  { U := fun a _ => 2 * π * (a.val : ℝ) / N + π / (4 * N)
    V := fun b _ => 2 * π * (b.val : ℝ) / N + π / (4 * N)
    w := fun c _ => 2 * shiftedCosCode k c
    β := fun c => -(shiftedCosCode k c ^ 2) }

private lemma shiftedCosCode_injective (k : ℕ) {c d : ZMod (k + 2)}
    (heq : shiftedCosCode k c = shiftedCosCode k d) : c = d := by
  let n : ℕ := k + 2
  have hn_pos : (0 : ℝ) < (n : ℝ) := by dsimp [n]; positivity
  have h2n_pos : (0 : ℝ) < 2 * (n : ℝ) := by positivity
  have hpi : (0 : ℝ) < π := Real.pi_pos
  -- Fold `shiftedAngle n m` (`m < n`) into `[0, π]` preserving `cos` and numerator parity mod 4.
  let foldNum : ℕ → ℕ := fun m =>
    if 2 * m < n then 4 * m + 1 else 4 * n - (4 * m + 1)
  let foldAng : ℕ → ℝ := fun m => ((foldNum m : ℕ) : ℝ) * π / (2 * (n : ℝ))
  have hfold_cos : ∀ m < n, cos (foldAng m) = cos (shiftedAngle n m) := by
    intro m hm
    dsimp [foldAng, foldNum, shiftedAngle]
    by_cases hlt : 2 * m < n
    · simp [hlt]
    · simp only [hlt, ↓reduceIte]
      have hle : 4 * m + 1 ≤ 4 * n := by omega
      rw [Nat.cast_sub hle]
      have hrew : (((4 * n : ℕ) : ℝ) - ((4 * m + 1 : ℕ) : ℝ)) * π / (2 * (n : ℝ)) =
          2 * π - ((4 * m + 1 : ℕ) : ℝ) * π / (2 * (n : ℝ)) := by
        push_cast
        field_simp [ne_of_gt hn_pos]
        ring
      rw [hrew, Real.cos_two_pi_sub]
  have hfold_mem : ∀ m < n, foldAng m ∈ Set.Icc (0 : ℝ) π := by
    intro m hm
    have hnum_le : foldNum m ≤ 2 * n := by
      dsimp [foldNum]
      split_ifs <;> omega
    constructor
    · dsimp [foldAng]; positivity
    · dsimp [foldAng]
      rw [div_le_iff₀ h2n_pos]
      have hcast : ((foldNum m : ℕ) : ℝ) ≤ 2 * (n : ℝ) := by exact_mod_cast hnum_le
      nlinarith
  have hc_lt : c.val < n := c.isLt
  have hd_lt : d.val < n := d.isLt
  have hcos_eq : cos (foldAng c.val) = cos (foldAng d.val) := by
    rw [hfold_cos c.val hc_lt, hfold_cos d.val hd_lt]
    exact heq
  have hang_eq : foldAng c.val = foldAng d.val :=
    Real.injOn_cos (hfold_mem c.val hc_lt) (hfold_mem d.val hd_lt) hcos_eq
  have hnum_cast : ((foldNum c.val : ℕ) : ℝ) = ((foldNum d.val : ℕ) : ℝ) := by
    dsimp [foldAng] at hang_eq
    have hmul := (div_eq_div_iff (ne_of_gt h2n_pos) (ne_of_gt h2n_pos)).mp hang_eq
    have h1 := mul_right_cancel₀ (ne_of_gt h2n_pos) hmul
    exact mul_right_cancel₀ (ne_of_gt hpi) h1
  have hnum_eq : foldNum c.val = foldNum d.val := Nat.cast_injective hnum_cast
  dsimp [foldNum, n] at hnum_eq
  apply Fin.ext
  change c.val = d.val
  split_ifs at hnum_eq <;> omega

private lemma shiftedCos_hidden_eq_code (k : ℕ) (a b : ZMod (k + 2)) :
    cos ((shiftedCosWidthOneNet k).U a 0 + (shiftedCosWidthOneNet k).V b 0) =
      shiftedCosCode k (a + b) := by
  let n : ℕ := k + 2
  have hn_pos : (0 : ℝ) < (n : ℝ) := by dsimp [n]; positivity
  have ha : a.val < n := a.isLt
  have hb : b.val < n := b.isLt
  have hab : (a + b).val = (a.val + b.val) % n := rfl
  have hsum : (shiftedCosWidthOneNet k).U a 0 + (shiftedCosWidthOneNet k).V b 0 =
      shiftedAngle n (a.val + b.val) := by
    dsimp [shiftedCosWidthOneNet, shiftedAngle, n]
    push_cast
    field_simp [ne_of_gt hn_pos]
    ring
  rw [hsum]
  unfold shiftedCosCode
  change cos (shiftedAngle n (a.val + b.val)) = cos (shiftedAngle n ((a + b).val))
  by_cases hlt : a.val + b.val < n
  · rw [hab, Nat.mod_eq_of_lt hlt]
  · have hge : n ≤ a.val + b.val := by omega
    have hsub : (a.val + b.val) % n = a.val + b.val - n := by
      rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt (by omega)]
    rw [hab, hsub]
    have hperiod : shiftedAngle n (a.val + b.val) =
        shiftedAngle n (a.val + b.val - n) + 2 * π := by
      dsimp [shiftedAngle]
      rw [show 4 * (a.val + b.val) + 1 = (4 * (a.val + b.val - n) + 1) + 4 * n by omega]
      push_cast
      field_simp [ne_of_gt hn_pos]
      ring
    rw [hperiod, Real.cos_add_two_pi]

theorem shiftedCosWidthOneNet_solves (k : ℕ) :
    (shiftedCosWidthOneNet k).IsStrictSolution := by
  intro a b c hne
  simp only [ActModAddNet.score, sum_fin_one_cos, shiftedCos_hidden_eq_code]
  dsimp [shiftedCosWidthOneNet]
  have hcode_ne : shiftedCosCode k c ≠ shiftedCosCode k (a + b) :=
    fun heq => hne (shiftedCosCode_injective k heq)
  have hsq : 0 < (shiftedCosCode k (a + b) - shiftedCosCode k c) ^ 2 :=
    sq_pos_of_ne_zero (sub_ne_zero.mpr hcode_ne.symm)
  linarith [show (2 * shiftedCosCode k (a + b) * shiftedCosCode k (a + b) +
      -(shiftedCosCode k (a + b) ^ 2)) -
    (2 * shiftedCosCode k c * shiftedCosCode k (a + b) + -(shiftedCosCode k c ^ 2)) =
    (shiftedCosCode k (a + b) - shiftedCosCode k c) ^ 2 by ring]

/-- **Exact Minimum Width of Affine-Readout Cosine Modular Addition (`∀ n ≥ 2`):**
Under the affine readout convention (`β` free), one cosine hidden unit is necessary and
sufficient for every modulus `n ≥ 2`. -/
theorem affine_minimum (n : ℕ) (hn : 2 ≤ n) :
    IsLeast {d : ℕ | ∃ N : ActModAddNet cos n d, N.IsStrictSolution} 1 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
  refine ⟨⟨shiftedCosWidthOneNet k, shiftedCosWidthOneNet_solves k⟩, ?_⟩
  intro d hd
  change ∃ N : ActModAddNet cos (k + 2) d, N.IsStrictSolution at hd
  by_cases h0 : d = 0
  · subst d
    exact False.elim (not_exists_act_width_zero cos (k + 2) (by omega) hd)
  · omega

/-! ## Section 2: Zero Output Bias (`β ≡ 0`) — Exact Minimum `2` for `n ≥ 3`, `1` for `n = 2` -/

/-- Two-unit circle construction (`β ≡ 0`) for `ℤ/(k+3)ℤ`. -/
def circleCosWidthTwoNet (k : ℕ) : ZeroBiasActModAddNet cos (k + 3) 2 :=
  let N : ℝ := ((k + 3 : ℕ) : ℝ)
  { U := fun a i =>
      if i.val = 0 then 2 * π * (a.val : ℝ) / N else 2 * π * (a.val : ℝ) / N - π / 2
    V := fun b _ => 2 * π * (b.val : ℝ) / N
    w := fun c i =>
      if i.val = 0 then cos (2 * π * (c.val : ℝ) / N) else sin (2 * π * (c.val : ℝ) / N) }

theorem circleCosWidthTwoNet_solves (k : ℕ) :
    (circleCosWidthTwoNet k).IsStrictSolution := by
  let n : ℕ := k + 3
  have hn_pos : (0 : ℝ) < (n : ℝ) := by dsimp [n]; positivity
  have hscore : ∀ c a b : ZMod (k + 3),
      (circleCosWidthTwoNet k).score c a b =
        cos (2 * π * (((a + b).val : ℝ) - (c.val : ℝ)) / (n : ℝ)) := by
    intro c a b
    have ha : a.val < n := a.isLt
    have hb : b.val < n := b.isLt
    have hab : (a + b).val = (a.val + b.val) % n := rfl
    simp only [ZeroBiasActModAddNet.score, sum_fin_two_cos, circleCosWidthTwoNet,
      Fin.val_zero, Fin.val_one, ↓reduceIte, one_ne_zero]
    change cos (2 * π * (c.val : ℝ) / (n : ℝ)) *
        cos (2 * π * (a.val : ℝ) / (n : ℝ) + 2 * π * (b.val : ℝ) / (n : ℝ)) +
      sin (2 * π * (c.val : ℝ) / (n : ℝ)) *
        cos ((2 * π * (a.val : ℝ) / (n : ℝ) - π / 2) + 2 * π * (b.val : ℝ) / (n : ℝ)) =
      cos (2 * π * (((a + b).val : ℝ) - (c.val : ℝ)) / (n : ℝ))
    let α : ℝ := 2 * π * (c.val : ℝ) / (n : ℝ)
    let β : ℝ := 2 * π * ((a.val : ℝ) + (b.val : ℝ)) / (n : ℝ)
    have hb1 : 2 * π * (a.val : ℝ) / (n : ℝ) + 2 * π * (b.val : ℝ) / (n : ℝ) = β := by
      dsimp [β]; ring
    have hb2 : (2 * π * (a.val : ℝ) / (n : ℝ) - π / 2) + 2 * π * (b.val : ℝ) / (n : ℝ) =
        β - π / 2 := by
      dsimp [β]; ring
    rw [hb1, hb2, Real.cos_sub_pi_div_two]
    have htrig : cos α * cos β + sin α * sin β = cos (β - α) := by
      rw [sub_eq_add_neg, Real.cos_add, Real.cos_neg, Real.sin_neg]
      ring
    change cos α * cos β + sin α * sin β = _
    rw [htrig]
    by_cases hlt : a.val + b.val < n
    · have hmod : (a + b).val = a.val + b.val := by rw [hab, Nat.mod_eq_of_lt hlt]
      rw [hmod]
      dsimp [α, β]
      push_cast
      ring_nf
    · have hge : n ≤ a.val + b.val := by omega
      have hmod : (a + b).val = a.val + b.val - n := by
        rw [hab, Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt (by omega)]
      have hper : β - α = 2 * π * (((a + b).val : ℝ) - (c.val : ℝ)) / (n : ℝ) + 2 * π := by
        dsimp [α, β]
        rw [hmod, Nat.cast_sub hge]
        push_cast
        field_simp [ne_of_gt hn_pos]
        ring
      rw [hper, Real.cos_add_two_pi]
  intro a b c hne
  rw [hscore, hscore]
  have hself : 2 * π * (((a + b).val : ℝ) - ((a + b).val : ℝ)) / (n : ℝ) = 0 := by ring
  rw [hself, Real.cos_zero]
  let Δ : ℝ := 2 * π * (((a + b).val : ℝ) - (c.val : ℝ)) / (n : ℝ)
  change cos Δ < 1
  have hab_lt : ((a + b).val : ℝ) < (n : ℝ) := by exact_mod_cast (a + b).isLt
  have hc_lt : (c.val : ℝ) < (n : ℝ) := by exact_mod_cast c.isLt
  have hab_nn : (0 : ℝ) ≤ ((a + b).val : ℝ) := Nat.cast_nonneg _
  have hc_nn : (0 : ℝ) ≤ (c.val : ℝ) := Nat.cast_nonneg _
  have hpi : 0 < 2 * π := Real.two_pi_pos
  have hΔ_hi : Δ < 2 * π := by
    dsimp [Δ]
    rw [div_lt_iff₀ hn_pos]
    nlinarith
  have hΔ_lo : -(2 * π) < Δ := by
    dsimp [Δ]
    rw [lt_div_iff₀ hn_pos]
    nlinarith
  have hΔ_ne : Δ ≠ 0 := by
    dsimp [Δ]
    intro h0
    have hnum : ((a + b).val : ℝ) - (c.val : ℝ) = 0 := by
      have h1 : 2 * π * (((a + b).val : ℝ) - (c.val : ℝ)) = 0 :=
        (div_eq_zero_iff.mp h0).resolve_right (ne_of_gt hn_pos)
      exact (mul_eq_zero.mp h1).resolve_left (ne_of_gt hpi)
    have hval : (a + b).val = c.val := Nat.cast_injective (sub_eq_zero.mp hnum)
    exact hne (Fin.ext hval.symm)
  have hne1 : cos Δ ≠ 1 :=
    fun h1 => hΔ_ne ((Real.cos_eq_one_iff_of_lt_of_lt hΔ_lo hΔ_hi).mp h1)
  exact lt_of_le_of_ne (Real.cos_le_one Δ) hne1

/-- **Exact Minimum Width of Zero-Bias Cosine Modular Addition for `n ≥ 3` (`IsLeast ... 2`):**
When the output bias is fixed to zero (`β ≡ 0`), two cosine hidden units are necessary and
sufficient for every modulus `n ≥ 3`. -/
theorem zeroBias_minimum_ge_three (n : ℕ) (hn : 3 ≤ n) :
    IsLeast {d : ℕ | ∃ N : ZeroBiasActModAddNet cos n d, N.IsStrictSolution} 2 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
  refine ⟨⟨circleCosWidthTwoNet k, circleCosWidthTwoNet_solves k⟩, ?_⟩
  intro d hd
  change ∃ N : ZeroBiasActModAddNet cos (k + 3) d, N.IsStrictSolution at hd
  match d with
  | 0 => exact False.elim (not_exists_zeroBias_width_zero cos (k + 3) (by omega) hd)
  | 1 => exact False.elim (not_exists_zeroBias_width_one_any_activation cos (k + 3) (by omega) hd)
  | _ + 2 => omega

/-- Explicit zero-bias width-`1` cosine network at `n = 2` (`cos(π(a + b))`). -/
def zeroBiasCosModTwoNet : ZeroBiasActModAddNet cos 2 1 where
  U a _ := (a.val : ℝ) * π
  V b _ := (b.val : ℝ) * π
  w c _ := if c.val = 0 then 1 else -1

theorem zeroBias_minimum_two :
    IsLeast {d : ℕ | ∃ N : ZeroBiasActModAddNet cos 2 d, N.IsStrictSolution} 1 := by
  refine ⟨⟨zeroBiasCosModTwoNet, ?_⟩, ?_⟩
  · intro a b c hne
    simp only [ZeroBiasActModAddNet.score, sum_fin_one_cos, zeroBiasCosModTwoNet]
    have ha : a.val = 0 ∨ a.val = 1 := by have : a.val < 2 := a.isLt; omega
    have hb : b.val = 0 ∨ b.val = 1 := by have : b.val < 2 := b.isLt; omega
    have hc : c.val = 0 ∨ c.val = 1 := by have : c.val < 2 := c.isLt; omega
    have hab : (a + b).val = (a.val + b.val) % 2 := rfl
    rcases ha with ha | ha <;> rcases hb with hb | hb <;> rcases hc with hc | hc
    · exfalso; apply hne; apply Fin.ext; change c.val = (a + b).val; omega
    · rw [hab, ha, hb, hc]; norm_num [Real.cos_zero]
    · rw [hab, ha, hb, hc]; norm_num [Real.cos_pi]
    · exfalso; apply hne; apply Fin.ext; change c.val = (a + b).val; omega
    · rw [hab, ha, hb, hc]; norm_num [Real.cos_pi]
    · exfalso; apply hne; apply Fin.ext; change c.val = (a + b).val; omega
    · exfalso; apply hne; apply Fin.ext; change c.val = (a + b).val; omega
    · rw [hab, ha, hb, hc]
      have h2pi : ((1 : ℕ) : ℝ) * π + ((1 : ℕ) : ℝ) * π = 2 * π := by push_cast; ring
      rw [h2pi, Real.cos_two_pi]; norm_num
  · intro d hd
    change ∃ N : ZeroBiasActModAddNet cos 2 d, N.IsStrictSolution at hd
    by_cases h0 : d = 0
    · subst d
      exact False.elim (not_exists_zeroBias_width_zero cos 2 (by decide) hd)
    · omega

end CosineModAdd
end

#print axioms CosineModAdd.affine_minimum
#print axioms CosineModAdd.zeroBias_minimum_ge_three
#print axioms CosineModAdd.zeroBias_minimum_two
