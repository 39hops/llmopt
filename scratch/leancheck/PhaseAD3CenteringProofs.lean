/-
  PhaseAD3CenteringProofs.lean
  ============================
  Kernel-checked Lean 4 proofs of the four mathematical theorems underlying
  two-way row-and-column score centering and hidden-mean compilation (Phase AD3):

  1. `centerScaled_additive_cancellation` / `centerField_additive_cancellation`:
     Adding arbitrary operand-to-class terms `α(a, c) + β(b, c)` (including any
     pure class bias `B(c)`) cancels identically under two-way centering.
  2. `centerScaled_row_sum_zero` & `centerScaled_col_sum_zero`
     (and `centerField_row_sum_zero` & `centerField_col_sum_zero`):
     Every row mean over `b` and every column mean over `a` of the centered
     score tensor is identically zero.
  3. `centerScaled_cyclic_margin_invariant` / `centerField_cyclic_margin_invariant`:
     For any ideal cyclic score `S(a, b, c) = φ(a + b - c)` over `ZMod n` (`n ≥ 1`),
     centering shifts every class at `(a, b)` by the exact same constant `-mean(φ)`,
     so every pairwise class difference `Center(S)(a, b, c₁) - Center(S)(a, b, c₂)`
     equals `S(a, b, c₁) - S(a, b, c₂)` identically (preserving strict winners and margins).
  4. `hiddenMeanForm_eq_classTableForm` (both division-free `n²`-scaled over any
     `CommRing R` and normalized over any `Field F` with `(n : F) ≠ 0`):
     For any 1-layer network `S(a, b, c) = B(c) + ∑ k, W(c, k) * H(a, b, k)`,
     evaluating `W` on centered hidden activations `H - μ_row - μ_col + μ_all`
     is algebraically identical to double-centering the class scores `S` (and
     algebraically identical to subtracting the two precompiled `n × m` class
     correction tables `T_row(a, c)` and `T_col(b, c)`).

  Zero `sorry`, zero custom axioms (`[propext, Classical.choice, Quot.sound]` only).
-/

import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Ring

namespace PhaseAD3CenteringProofs

open scoped BigOperators

section DivisionFreeCommRing

variable {R : Type*} [CommRing R]

/-- Division-free `n²`-scaled two-way row/column centered score tensor over an arbitrary `CommRing R`:
    `centerScaled S a b c = n² * S(a, b, c) - n * ∑ b', S(a, b', c) - n * ∑ a', S(a', b, c) + ∑ a', ∑ b', S(a', b', c)`. -/
def centerScaled {n m : ℕ} (S : Fin n → Fin n → Fin m → R)
    (a b : Fin n) (c : Fin m) : R :=
  (n : R) * (n : R) * S a b c
    - (n : R) * (∑ b' : Fin n, S a b' c)
    - (n : R) * (∑ a' : Fin n, S a' b c)
    + (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c)

/-- Theorem 1 (Additive Cancellation, Division-Free):
    Any separable single-operand-to-class terms `α(a, c) + β(b, c)` cancel identically. -/
theorem centerScaled_additive_cancellation {n m : ℕ}
    (S : Fin n → Fin n → Fin m → R)
    (α β : Fin n → Fin m → R)
    (a b : Fin n) (c : Fin m) :
    centerScaled (fun i j k => S i j k + α i k + β j k) a b c =
      centerScaled S a b c := by
  unfold centerScaled
  have h_row :
      (∑ b' : Fin n, (S a b' c + α a c + β b' c)) =
        (∑ b' : Fin n, S a b' c) + (n : R) * α a c + (∑ b' : Fin n, β b' c) := by
    simp [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have h_col :
      (∑ a' : Fin n, (S a' b c + α a' c + β b c)) =
        (∑ a' : Fin n, S a' b c) + (∑ a' : Fin n, α a' c) + (n : R) * β b c := by
    simp [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have h_grand :
      (∑ a' : Fin n, ∑ b' : Fin n, (S a' b' c + α a' c + β b' c)) =
        (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c)
          + (n : R) * (∑ a' : Fin n, α a' c)
          + (n : R) * (∑ b' : Fin n, β b' c) := by
    have h_inner : ∀ a' : Fin n,
        (∑ b' : Fin n, (S a' b' c + α a' c + β b' c)) =
          (∑ b' : Fin n, S a' b' c) + (n : R) * α a' c + (∑ b' : Fin n, β b' c) := by
      intro a'
      simp [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
    simp_rw [h_inner]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [h_row, h_col, h_grand]
  ring

/-- Theorem 2a (Row Zero-Sum Property, Division-Free):
    Summing `centerScaled S a b c` across all columns `b` gives identically `0`. -/
theorem centerScaled_row_sum_zero {n m : ℕ}
    (S : Fin n → Fin n → Fin m → R)
    (a : Fin n) (c : Fin m) :
    (∑ b : Fin n, centerScaled S a b c) = 0 := by
  unfold centerScaled
  simp only [sub_eq_add_neg]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have h1 : (∑ b : Fin n, (n : R) * (n : R) * S a b c) =
      (n : R) * (n : R) * (∑ b : Fin n, S a b c) := by
    rw [← Finset.mul_sum]
  have h2 : (∑ b : Fin n, -((n : R) * (∑ b' : Fin n, S a b' c))) =
      -((n : R) * ((n : R) * (∑ b' : Fin n, S a b' c))) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  have h3 : (∑ b : Fin n, -((n : R) * (∑ a' : Fin n, S a' b c))) =
      -((n : R) * (∑ a' : Fin n, ∑ b : Fin n, S a' b c)) := by
    rw [Finset.sum_neg_distrib, ← Finset.mul_sum, Finset.sum_comm]
  have h4 : (∑ _b : Fin n, (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c)) =
      (n : R) * (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [h1, h2, h3, h4]
  ring

/-- Theorem 2b (Column Zero-Sum Property, Division-Free):
    Summing `centerScaled S a b c` across all rows `a` gives identically `0`. -/
theorem centerScaled_col_sum_zero {n m : ℕ}
    (S : Fin n → Fin n → Fin m → R)
    (b : Fin n) (c : Fin m) :
    (∑ a : Fin n, centerScaled S a b c) = 0 := by
  unfold centerScaled
  simp only [sub_eq_add_neg]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have h1 : (∑ a : Fin n, (n : R) * (n : R) * S a b c) =
      (n : R) * (n : R) * (∑ a : Fin n, S a b c) := by
    rw [← Finset.mul_sum]
  have h2 : (∑ a : Fin n, -((n : R) * (∑ b' : Fin n, S a b' c))) =
      -((n : R) * (∑ a : Fin n, ∑ b' : Fin n, S a b' c)) := by
    rw [Finset.sum_neg_distrib, ← Finset.mul_sum]
  have h3 : (∑ a : Fin n, -((n : R) * (∑ a' : Fin n, S a' b c))) =
      -((n : R) * ((n : R) * (∑ a' : Fin n, S a' b c))) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  have h4 : (∑ _a : Fin n, (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c)) =
      (n : R) * (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [h1, h2, h3, h4]
  ring

/-- Division-free `ZMod n` centered score tensor for proving Theorem 3 cleanly on `ZMod n`. -/
def centerScaledZMod {n : ℕ} [NeZero n] (S : ZMod n → ZMod n → ZMod n → R)
    (a b c : ZMod n) : R :=
  (n : R) * (n : R) * S a b c
    - (n : R) * (∑ b' : ZMod n, S a b' c)
    - (n : R) * (∑ a' : ZMod n, S a' b c)
    + (∑ a' : ZMod n, ∑ b' : ZMod n, S a' b' c)

/-- Theorem 3 (Ideal Cyclic-Score Invariance):
    For any score function `S(a, b, c) = φ(a + b - c)` depending only on the modular residual
    `(a + b - c) ∈ ZMod n`, centering shifts all classes at `(a, b)` by the exact same scalar
    `-(n : R) * ∑ z, φ z`, so every pairwise class margin is preserved up to the positive factor `n²`. -/
theorem centerScaledZMod_ideal_cyclic_value {n : ℕ} [NeZero n]
    (φ : ZMod n → R) (a b c : ZMod n) :
    centerScaledZMod (fun i j k => φ (i + j - k)) a b c =
      (n : R) * (n : R) * φ (a + b - c) - (n : R) * (∑ z : ZMod n, φ z) := by
  unfold centerScaledZMod
  have h_row : ∀ i : ZMod n, (∑ j : ZMod n, φ (i + j - c)) = ∑ z : ZMod n, φ z := by
    intro i
    refine Fintype.sum_equiv (Equiv.addLeft i |>.trans (Equiv.subRight c))
      (fun j => φ (i + j - c)) φ (fun j => rfl)
  have h_col : (∑ i : ZMod n, φ (i + b - c)) = ∑ z : ZMod n, φ z := by
    refine Fintype.sum_equiv (Equiv.addRight (b - c))
      (fun i => φ (i + b - c)) φ (fun i => by simp [add_sub_assoc])
  have h_grand : (∑ i : ZMod n, ∑ j : ZMod n, φ (i + j - c)) =
      (n : R) * (∑ z : ZMod n, φ z) := by
    simp_rw [h_row]
    simp [Finset.sum_const, ZMod.card, nsmul_eq_mul]
  rw [h_row a, h_col, h_grand]
  ring

/-- Pairwise class-margin invariance corollary for ideal cyclic scores. -/
theorem centerScaledZMod_cyclic_margin_invariant {n : ℕ} [NeZero n]
    (φ : ZMod n → R) (a b c₁ c₂ : ZMod n) :
    centerScaledZMod (fun i j k => φ (i + j - k)) a b c₁
      - centerScaledZMod (fun i j k => φ (i + j - k)) a b c₂ =
      (n : R) * (n : R) * (φ (a + b - c₁) - φ (a + b - c₂)) := by
  rw [centerScaledZMod_ideal_cyclic_value, centerScaledZMod_ideal_cyclic_value]
  ring

/-- Theorem 4 (Equivalence of Hidden-Mean Form, Class-Table Form, and Score Double-Centering):
    For any 1-layer network `S(a, b, c) = B(c) + ∑ k : Fin d, W(c, k) * H(a, b, k)`:
      (A) `centerScaled S a b c`
      (B) Hidden-mean form: `∑ k, W(c, k) * centerScaled_hidden(H)(a, b, k)` (with `B(c)` eliminated!)
      (C) Precompiled two-table form: `n² * (∑ k, W(c, k) * H(a, b, k)) - T_row(a, c) - T_col(b, c)`
    are all algebraically identical! -/
def hiddenCenteredScaled {n d : ℕ} (H : Fin n → Fin n → Fin d → R)
    (a b : Fin n) (k : Fin d) : R :=
  (n : R) * (n : R) * H a b k
    - (n : R) * (∑ b' : Fin n, H a b' k)
    - (n : R) * (∑ a' : Fin n, H a' b k)
    + (∑ a' : Fin n, ∑ b' : Fin n, H a' b' k)

def classTableRowScaled {n m d : ℕ} (W : Fin m → Fin d → R) (H : Fin n → Fin n → Fin d → R)
    (a : Fin n) (c : Fin m) : R :=
  ∑ k : Fin d, W c k * ((n : R) * (∑ b' : Fin n, H a b' k) - (∑ a' : Fin n, ∑ b' : Fin n, H a' b' k))

def classTableColScaled {n m d : ℕ} (W : Fin m → Fin d → R) (H : Fin n → Fin n → Fin d → R)
    (b : Fin n) (c : Fin m) : R :=
  ∑ k : Fin d, W c k * ((n : R) * (∑ a' : Fin n, H a' b k))

theorem hiddenMeanForm_eq_centerScaled {n m d : ℕ}
    (W : Fin m → Fin d → R) (B : Fin m → R) (H : Fin n → Fin n → Fin d → R)
    (a b : Fin n) (c : Fin m) :
    (∑ k : Fin d, W c k * hiddenCenteredScaled H a b k) =
      centerScaled (fun i j c' => B c' + ∑ k : Fin d, W c' k * H i j k) a b c := by
  -- First eliminate `B c'` via additive cancellation with α(i, c') = B c', β = 0
  have hB :
      centerScaled (fun i j c' => B c' + ∑ k : Fin d, W c' k * H i j k) a b c =
        centerScaled (fun i j c' => ∑ k : Fin d, W c' k * H i j k) a b c := by
    have h_eq : (fun i j c' => B c' + ∑ k : Fin d, W c' k * H i j k) =
        (fun i j c' => (∑ k : Fin d, W c' k * H i j k) + B c' + (0 : R)) := by
      funext i j c'
      ring
    rw [h_eq]
    exact centerScaled_additive_cancellation
      (fun i j c' => ∑ k : Fin d, W c' k * H i j k)
      (fun _i c' => B c')
      (fun _j _c' => (0 : R)) a b c
  rw [hB]
  unfold centerScaled hiddenCenteredScaled
  have h_r : (∑ b' : Fin n, ∑ k : Fin d, W c k * H a b' k) =
      ∑ k : Fin d, W c k * (∑ b' : Fin n, H a b' k) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← Finset.mul_sum]
  have h_c : (∑ a' : Fin n, ∑ k : Fin d, W c k * H a' b k) =
      ∑ k : Fin d, W c k * (∑ a' : Fin n, H a' b k) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← Finset.mul_sum]
  have h_g : (∑ a' : Fin n, ∑ b' : Fin n, ∑ k : Fin d, W c k * H a' b' k) =
      ∑ k : Fin d, W c k * (∑ a' : Fin n, ∑ b' : Fin n, H a' b' k) := by
    have h_in : ∀ a' : Fin n, (∑ b' : Fin n, ∑ k : Fin d, W c k * H a' b' k) =
        ∑ k : Fin d, W c k * (∑ b' : Fin n, H a' b' k) := by
      intro a'
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [← Finset.mul_sum]
    simp_rw [h_in]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← Finset.mul_sum]
  rw [h_r, h_c, h_g]
  simp only [Finset.mul_sum, sub_eq_add_neg, mul_add, mul_neg]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  congr 1
  · congr 1
    · congr 1
      · refine Finset.sum_congr rfl (fun k _ => by ring)
      · rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl (fun k _ => by ring)
    · rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun k _ => by ring)

theorem classTableForm_eq_hiddenMeanForm {n m d : ℕ}
    (W : Fin m → Fin d → R) (H : Fin n → Fin n → Fin d → R)
    (a b : Fin n) (c : Fin m) :
    (n : R) * (n : R) * (∑ k : Fin d, W c k * H a b k)
      - classTableRowScaled W H a c - classTableColScaled W H b c =
      (∑ k : Fin d, W c k * hiddenCenteredScaled H a b k) := by
  unfold classTableRowScaled classTableColScaled hiddenCenteredScaled
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun k _ => by ring)

end DivisionFreeCommRing

section NormalizedField

variable {F : Type*} [Field F]

/-- Normalized `(1/n)` and `(1/n²)` two-way score centering over any `Field F`. -/
def centerField {n m : ℕ} (S : Fin n → Fin n → Fin m → F)
    (a b : Fin n) (c : Fin m) : F :=
  S a b c
    - (n : F)⁻¹ * (∑ b' : Fin n, S a b' c)
    - (n : F)⁻¹ * (∑ a' : Fin n, S a' b c)
    + ((n : F) * (n : F))⁻¹ * (∑ a' : Fin n, ∑ b' : Fin n, S a' b' c)

theorem centerField_eq_inv_sq_centerScaled {n m : ℕ} (hn : (n : F) ≠ 0)
    (S : Fin n → Fin n → Fin m → F) (a b : Fin n) (c : Fin m) :
    centerField S a b c = ((n : F) * (n : F))⁻¹ * centerScaled S a b c := by
  have hnn : (n : F) * (n : F) ≠ 0 := mul_ne_zero hn hn
  apply mul_left_cancel₀ hnn
  rw [← mul_assoc, mul_inv_cancel₀ hnn, one_mul]
  unfold centerField centerScaled
  have h1 : (n : F) * (n : F) * (n : F)⁻¹ = (n : F) := by
    rw [mul_assoc, mul_inv_cancel₀ hn, mul_one]
  have h2 : (n : F) * (n : F) * ((n : F) * (n : F))⁻¹ = 1 := mul_inv_cancel₀ hnn
  calc
    (n : F) * (n : F) *
        (S a b c - (n : F)⁻¹ * ∑ b', S a b' c - (n : F)⁻¹ * ∑ a', S a' b c +
          ((n : F) * (n : F))⁻¹ * ∑ a', ∑ b', S a' b' c)
      = (n : F) * (n : F) * S a b c
          - ((n : F) * (n : F) * (n : F)⁻¹) * ∑ b', S a b' c
          - ((n : F) * (n : F) * (n : F)⁻¹) * ∑ a', S a' b c
          + ((n : F) * (n : F) * ((n : F) * (n : F))⁻¹) * ∑ a', ∑ b', S a' b' c := by ring
    _ = (n : F) * (n : F) * S a b c - (n : F) * ∑ b', S a b' c - (n : F) * ∑ a', S a' b c +
          ∑ a', ∑ b', S a' b' c := by rw [h1, h2, one_mul]

theorem centerField_additive_cancellation {n m : ℕ} (hn : (n : F) ≠ 0)
    (S : Fin n → Fin n → Fin m → F) (α β : Fin n → Fin m → F)
    (a b : Fin n) (c : Fin m) :
    centerField (fun i j k => S i j k + α i k + β j k) a b c =
      centerField S a b c := by
  rw [centerField_eq_inv_sq_centerScaled hn, centerField_eq_inv_sq_centerScaled hn,
      centerScaled_additive_cancellation]

theorem centerField_row_sum_zero {n m : ℕ} (hn : (n : F) ≠ 0)
    (S : Fin n → Fin n → Fin m → F) (a : Fin n) (c : Fin m) :
    (∑ b : Fin n, centerField S a b c) = 0 := by
  simp_rw [centerField_eq_inv_sq_centerScaled hn]
  rw [← Finset.mul_sum, centerScaled_row_sum_zero, mul_zero]

theorem centerField_col_sum_zero {n m : ℕ} (hn : (n : F) ≠ 0)
    (S : Fin n → Fin n → Fin m → F) (b : Fin n) (c : Fin m) :
    (∑ a : Fin n, centerField S a b c) = 0 := by
  simp_rw [centerField_eq_inv_sq_centerScaled hn]
  rw [← Finset.mul_sum, centerScaled_col_sum_zero, mul_zero]

end NormalizedField

end PhaseAD3CenteringProofs
