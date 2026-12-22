import Mathlib.Algebra.BigOperators.Ring.Finset
import ModAddSharpness
import RealWidth

/-!
# Phase AC1, AC4, and AC5 Formal Extensions: Direct-Skip Divisor Inheritance & Diagonal Sums, Unequal Depth-2 ReLU Profiles (`(2, 1)` & `(1, 2)` Impossibility + Minimum Total Units `4`), and Related Algebraic/Latin Tasks

Mechanically verified extensions for Phase AC (`AC1`, `AC4`, `AC5`):

1. **`AC1` (Direct-Skip Divisor Restriction & Cyclic-Trade Diagonal-Sum Invariant):**
   - `skip_restrict_divisor`: restricting operands and classes along `a ↦ (k + 1) * a` embeds
     `ZMod (m + 1)` into `ZMod ((m + 1) * (k + 1))`, transferring any `SkipModAddNet` solution
     from `(m + 1) * (k + 1)` down to `m + 1`.
   - `skip_multiple_minimum_if_no_one`: transparent conditional theorem isolating an external
     width-`1` exclusion at modulus `m + 1` (e.g. `5` or `6` from exact `QF_LRA`) to deduce
     `IsLeast {d | ∃ N : SkipModAddNet R ((m + 1) * (k + 1)) d, N.IsStrictSolution} 2`.
   - `skip_width_one_diagonal_sum_aligned`: summing comparisons over all cells of class `c₁`
     and all cells of class `c₂` eliminates `A` and `B` identically and proves
     `0 < (w_{c₁} - w_{c₂}) * (S_{c₁} - S_{c₂})` over any linearly ordered commutative ring `R`.

2. **`AC4` (Unequal Two-Layer ReLU Profiles `(2, 1)` & `(1, 2)` and Minimum Total Units `d₁ + d₂`):**
   - `two_layer_second_width_one_collapses`: **Exact Layer-2 Width-1 Collapse Theorem** — erasing
     the single second-layer ReLU in any strict `(d₁, 1)` solution preserves strict classification
     with the exact same parameters, producing a `1`-layer width-`d₁` `ModAddNet` over `R`.
   - `not_exists_two_layer_two_one`: universal impossibility of `(2, 1)` for all `p ≥ 3` over `R`.
   - `not_exists_two_hinge_four_alternation`, `additive_grid_has_four_alternation`, and
     `not_exists_two_layer_one_two`: universal impossibility of `(1, 2)` for all `p ≥ 3` over any
     linearly ordered field `F`.
   - `twoLayerTwoOneModTwoInt_solves`, `twoLayerOneTwoModTwoInt_solves`, and
     `exists_two_layer_three_one`: sharp boundary witnesses at `p = 2` (`d₁ + d₂ = 3`) and
     universal `(3, 1)` witness for all `p ≥ 1`.
   - `two_layer_sum_width_minimum` (`∀ p ≥ 3, IsLeast {d₁ + d₂} 4`) and
     `two_layer_sum_width_minimum_mod_two` (`IsLeast {d₁ + d₂} 3` at `p = 2`).

3. **`AC5` (Subtraction, Relabeled Cyclic Tables, Latin Matching Invariant, `S₃`, `ℤ₂ × ℤ₂`,
   Non-Group `5 × 5` Latin Square, and `3`-Operand Modular Addition):**
   - Generic `TableReLUNet` for `op : α → β → γ` and `table_isotopy_width_iff`.
   - `modSub_spectrum_ordered_ring` & `relabeled_cyclic_spectrum_ordered_ring`: exact minimum
     width `3` for modular subtraction `(a - b) mod p` and arbitrary bijectively relabeled cyclic
     tables (`p ≥ 3`).
   - `latin_matching_additive_sum_invariant`: preserves the Latin matching sum invariant for any
     Latin square without group structure.
   - `s3_exact_minimum_width_three`: unconditional `IsLeast {d | S3Possible ℝ d} 3` for the
     non-abelian symmetric group `S₃` (order `6`), combining `A₃ ≅ ℤ₃` subgroup restriction with
     an exact integer width-`3` witness (`min margin = 1479`).
   - `klein4WidthThreeInt_solves` & `latin5WidthThreeInt_solves`: exact integer width-`3`
     witnesses for noncyclic `ℤ₂ × ℤ₂` (`min margin = 1818`) and the non-group-isotopic `5 × 5`
     Latin square `L₅` (`min margin = 1360`, proved non-isotopic to `ℤ₅` via its `2 × 2`
     intercalate `{0, 1}²`).
   - `exists_threeOp_width_five` & `threeOp_lower_bound_three`: `3`-operand modular addition
     `(a + b + c) mod p` has universal integer wrap-hinge upper bound `5` (`2m - 1`) and universal
     lower bound `3` (`p ≥ 3`).
-/

namespace PhaseAC5RelatedTasks

open scoped BigOperators
open ModAddMinWidth ModAddWidthBridge ModAddSharpness

private lemma sum_fin_one_ac {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]

private lemma sum_fin_two_ac {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    (∑ k : Fin 2, f k) = f 0 + f 1 := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    omega
  rw [huniv, Finset.sum_pair (by decide : (0 : Fin 2) ≠ 1)]

private lemma sum_fin_three_ac {M : Type*} [AddCommMonoid M] (f : Fin 3 → M) :
    (∑ k : Fin 3, f k) = f 0 + f 1 + f 2 := by
  have huniv : (Finset.univ : Finset (Fin 3)) = {0, 1, 2} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    change k = 0 ∨ k = 1 ∨ k = 2
    omega
  rw [huniv, Finset.sum_insert (by decide), Finset.sum_pair (by decide : (1 : Fin 3) ≠ 2),
    add_assoc]

/-! ## Section 1 (`AC1`): Direct-Skip Divisor Inheritance & Diagonal-Sum Alignment -/

def embedDivisor (m k : ℕ) (a : ZMod (m + 1)) : ZMod ((m + 1) * (k + 1)) :=
  ⟨a.val * (k + 1), Nat.mul_lt_mul_of_pos_right a.isLt (by omega)⟩

lemma embedDivisor_add (m k : ℕ) (a b : ZMod (m + 1)) :
    embedDivisor m k (a + b) = embedDivisor m k a + embedDivisor m k b := by
  apply Fin.ext
  change ((a.val + b.val) % (m + 1)) * (k + 1) =
    (a.val * (k + 1) + b.val * (k + 1)) % ((m + 1) * (k + 1))
  rw [← Nat.add_mul, Nat.mul_mod_mul_right]

lemma embedDivisor_inj (m k : ℕ) : Function.Injective (embedDivisor m k) := by
  intro a b e
  have eq : a.val * (k + 1) = b.val * (k + 1) := congrArg Fin.val e
  exact Fin.ext (Nat.eq_of_mul_eq_mul_right (by omega : 0 < k + 1) eq)

/-- Restricting a `SkipModAddNet` from `(m + 1) * (k + 1)` to `m + 1` preserves strictness. -/
theorem skip_restrict_divisor {R : Type*} [Semiring R] [LinearOrder R]
    (m k d : ℕ) :
    (∃ N : SkipModAddNet R ((m + 1) * (k + 1)) d, N.IsStrictSolution) →
      (∃ M : SkipModAddNet R (m + 1) d, M.IsStrictSolution) := by
  rintro ⟨N, hsol⟩
  refine ⟨{ U := fun a => N.U (embedDivisor m k a)
            V := fun b => N.V (embedDivisor m k b)
            w := fun c => N.w (embedDivisor m k c)
            A := fun c a => N.A (embedDivisor m k c) (embedDivisor m k a)
            B := fun c b => N.B (embedDivisor m k c) (embedDivisor m k b) }, ?_⟩
  intro a b c hne
  change N.score (embedDivisor m k c) (embedDivisor m k a) (embedDivisor m k b) <
    N.score (embedDivisor m k (a + b)) (embedDivisor m k a) (embedDivisor m k b)
  rw [embedDivisor_add m k a b]
  apply hsol
  rw [← embedDivisor_add m k a b]
  exact fun e => hne (embedDivisor_inj m k e)

/-- Conditional minimum-width `2` theorem for all multiples `(m + 1) * (k + 1)` once width `1`
is excluded at base modulus `m + 1` (`m ≥ 1`). Keeps external SMT exclusions transparent. -/
theorem skip_multiple_minimum_if_no_one
    (R : Type*) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (m : ℕ) (hm : 0 < m)
    (hno1 : ¬ ∃ M : SkipModAddNet R (m + 1) 1, M.IsStrictSolution) (k : ℕ) :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet R ((m + 1) * (k + 1)) d, N.IsStrictSolution} 2 := by
  have hpos : 2 ≤ (m + 1) * (k + 1) := by nlinarith
  obtain ⟨q, hq⟩ : ∃ q, (m + 1) * (k + 1) = q + 1 := ⟨(m + 1) * (k + 1) - 1, by omega⟩
  have hmem : 2 ∈ {d : ℕ | ∃ N : SkipModAddNet R ((m + 1) * (k + 1)) d, N.IsStrictSolution} := by
    change ∃ N : SkipModAddNet R ((m + 1) * (k + 1)) 2, N.IsStrictSolution
    rw [hq]
    exact ⟨SkipFour.lifted R q, SkipFour.upper (R := R) q⟩
  refine ⟨hmem, ?_⟩
  intro d hd
  change ∃ N : SkipModAddNet R ((m + 1) * (k + 1)) d, N.IsStrictSolution at hd
  match d with
  | 0 => exact False.elim (not_exists_skip_width_zero ((m + 1) * (k + 1)) hpos hd)
  | 1 => exact False.elim (hno1 (skip_restrict_divisor m k 1 hd))
  | _ + 2 => omega

/-- **Diagonal-Sum Alignment Identity (`AC1` Cyclic Trade Eliminating `A` and `B`):**
In any strict width-`1` skip solution on `ZMod (k + 2)`, summing over the `(k + 2)` cells of
class `c₁` and the `(k + 2)` cells of class `c₂` cancels all skip tables `A` and `B` identically,
forcing `(w_{c₁} - w_{c₂}) * (S_{c₁} - S_{c₂}) > 0` for every `c₁ ≠ c₂`. -/
theorem skip_width_one_diagonal_sum_aligned
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    {k : ℕ} (N : SkipModAddNet R (k + 2) 1) (hsol : N.IsStrictSolution)
    (c₁ c₂ : ZMod (k + 2)) (hne : c₁ ≠ c₂) :
    0 < (N.w c₁ 0 - N.w c₂ 0) *
      ((∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₁ - a) 0)) -
       (∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₂ - a) 0))) := by
  have h1 : ∀ a : ZMod (k + 2),
      0 < (N.w c₁ 0 - N.w c₂ 0) * relu (N.U a 0 + N.V (c₁ - a) 0) +
        (N.A c₁ a - N.A c₂ a) + (N.B c₁ (c₁ - a) - N.B c₂ (c₁ - a)) := by
    intro a
    have hab : a + (c₁ - a) = c₁ := add_sub_cancel a c₁
    have hw := hsol a (c₁ - a) c₂ (by rw [hab]; exact hne.symm)
    rw [hab] at hw
    simp only [SkipModAddNet.score, sum_fin_one_ac] at hw
    linarith
  have h2 : ∀ a : ZMod (k + 2),
      0 < (N.w c₂ 0 - N.w c₁ 0) * relu (N.U a 0 + N.V (c₂ - a) 0) +
        (N.A c₂ a - N.A c₁ a) + (N.B c₂ (c₂ - a) - N.B c₁ (c₂ - a)) := by
    intro a
    have hab : a + (c₂ - a) = c₂ := add_sub_cancel a c₂
    have hw := hsol a (c₂ - a) c₁ (by rw [hab]; exact hne)
    rw [hab] at hw
    simp only [SkipModAddNet.score, sum_fin_one_ac] at hw
    linarith
  have hsum1 : 0 < ∑ a : ZMod (k + 2),
      ((N.w c₁ 0 - N.w c₂ 0) * relu (N.U a 0 + N.V (c₁ - a) 0) +
        (N.A c₁ a - N.A c₂ a) + (N.B c₁ (c₁ - a) - N.B c₂ (c₁ - a))) :=
    Finset.sum_pos (fun a _ => h1 a) Finset.univ_nonempty
  have hsum2 : 0 < ∑ a : ZMod (k + 2),
      ((N.w c₂ 0 - N.w c₁ 0) * relu (N.U a 0 + N.V (c₂ - a) 0) +
        (N.A c₂ a - N.A c₁ a) + (N.B c₂ (c₂ - a) - N.B c₁ (c₂ - a))) :=
    Finset.sum_pos (fun a _ => h2 a) Finset.univ_nonempty
  have hB_shift : ∀ c : ZMod (k + 2),
      (∑ a : ZMod (k + 2), (N.B c₁ (c - a) - N.B c₂ (c - a))) =
      (∑ b : ZMod (k + 2), (N.B c₁ b - N.B c₂ b)) := by
    intro c
    refine Finset.sum_equiv (Equiv.subLeft c) (fun _ => by simp) (fun _ _ => rfl)
  simp only [Finset.sum_add_distrib] at hsum1 hsum2
  rw [hB_shift c₁] at hsum1
  rw [← Finset.mul_sum] at hsum1 hsum2
  have hA_cancel : (∑ a : ZMod (k + 2), (N.A c₂ a - N.A c₁ a)) =
      -(∑ a : ZMod (k + 2), (N.A c₁ a - N.A c₂ a)) := by
    rw [← Finset.sum_neg_distrib]
    congr 1; funext a; ring
  have hB_cancel : (∑ a : ZMod (k + 2), (N.B c₂ (c₂ - a) - N.B c₁ (c₂ - a))) =
      -(∑ b : ZMod (k + 2), (N.B c₁ b - N.B c₂ b)) := by
    have hsub2 : (∑ a : ZMod (k + 2), (N.B c₂ (c₂ - a) - N.B c₁ (c₂ - a))) =
        (∑ b : ZMod (k + 2), (N.B c₂ b - N.B c₁ b)) :=
      Finset.sum_equiv (Equiv.subLeft c₂) (fun _ => by simp) (fun _ _ => rfl)
    rw [hsub2, ← Finset.sum_neg_distrib]
    congr 1; funext b; ring
  rw [hA_cancel, hB_cancel] at hsum2
  have hadd := add_pos hsum1 hsum2
  linarith [show (N.w c₁ 0 - N.w c₂ 0) *
      ((∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₁ - a) 0)) -
       (∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₂ - a) 0))) =
    (N.w c₁ 0 - N.w c₂ 0) * (∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₁ - a) 0)) +
    (N.w c₂ 0 - N.w c₁ 0) * (∑ a : ZMod (k + 2), relu (N.U a 0 + N.V (c₂ - a) 0)) by ring]

/-! ## Section 2 (`AC4`): Unequal Two-Layer ReLU Profiles `(2, 1)` & `(1, 2)` and Sum-of-Widths -/

/-- **Exact Layer-2 Width-1 Collapse Theorem (`∀ p ≥ 2, ∀ d₁`):**
In any strict two-hidden-layer `(d₁, 1)` ReLU solution, erasing the single second-layer ReLU
produces a strict `1`-hidden-layer width-`d₁` `ModAddNet` with the exact same parameters! -/
theorem two_layer_second_width_one_collapses
    {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d₁ : ℕ) (hp : 2 ≤ p) :
    (∃ N : TwoLayerModAddNet R p d₁ 1, N.IsStrictSolution) →
      (∃ M : ModAddNet R p d₁, M.IsStrictSolution) := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨N, hsol⟩
  let Mnet : ModAddNet R (k + 2) d₁ :=
    { U := N.U
      V := N.V
      w := fun c i => N.W c 0 * N.M 0 i
      β := fun c => N.W c 0 * N.b₂ 0 + N.β c }
  refine ⟨Mnet, ?_⟩
  intro a b d hne
  let c : ZMod (k + 2) := a + b
  let g : ZMod (k + 2) → ZMod (k + 2) → R :=
    fun x y => (∑ i : Fin d₁, N.M 0 i * N.h₁ x y i) + N.b₂ 0
  have hM_score : ∀ z x y : ZMod (k + 2),
      Mnet.score z x y = N.W z 0 * g x y + N.β z := by
    intro z x y
    unfold ModAddNet.score Mnet g TwoLayerModAddNet.h₁
    dsimp only
    have hmul : (∑ i : Fin d₁, (N.W z 0 * N.M 0 i) * relu (N.U x i + N.V y i)) =
        N.W z 0 * (∑ i : Fin d₁, N.M 0 i * relu (N.U x i + N.V y i)) := by
      rw [Finset.mul_sum]
      congr 1; funext i; ring
    rw [hmul]; ring
  have hN_score : ∀ z x y : ZMod (k + 2),
      N.score z x y = N.W z 0 * relu (g x y) + N.β z := by
    intro z x y
    unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂ g
    rw [sum_fin_one_ac]
  have h1 := hsol a b d hne
  change N.score d a b < N.score c a b at h1
  rw [hN_score, hN_score] at h1
  have hd0 : d + (0 : ZMod (k + 2)) = d := add_zero d
  have h2 := hsol d 0 c (by rw [hd0]; exact hne.symm)
  rw [hd0, hN_score, hN_score] at h2
  rw [hM_score, hM_score]
  change N.W d 0 * g a b + N.β d < N.W c 0 * g a b + N.β c
  rcases lt_trichotomy (N.W c 0) (N.W d 0) with hlt | heq | hgt
  · have hle : g a b ≤ relu (g a b) := le_relu (g a b)
    have hmul : (N.W d 0 - N.W c 0) * g a b ≤ (N.W d 0 - N.W c 0) * relu (g a b) :=
      mul_le_mul_of_nonneg_left hle (by linarith)
    linarith
  · rw [heq] at h1 h2
    linarith
  · have hpos_diff : 0 < (N.W c 0 - N.W d 0) * (relu (g a b) - relu (g d 0)) := by linarith
    have hz_lt : relu (g d 0) < relu (g a b) := by
      by_contra hge
      have hnonpos : (N.W c 0 - N.W d 0) * (relu (g a b) - relu (g d 0)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
      linarith
    have hz_pos : 0 < relu (g a b) := lt_of_le_of_lt (relu_nonneg (g d 0)) hz_lt
    have hg_pos : 0 < g a b := by
      by_contra hle
      rw [relu_of_nonpos (not_lt.mp hle)] at hz_pos
      exact lt_irrefl 0 hz_pos
    rw [relu_of_nonneg hg_pos.le] at h1
    exact h1

/-- **Universal `(2, 1)` Impossibility (`∀ p ≥ 3`):**
Two-hidden-layer ReLU networks of profile `(2, 1)` (no skips) cannot strictly solve modular
addition for any `p ≥ 3` over any linearly ordered commutative ring `R`. -/
theorem not_exists_two_layer_two_one
    {R : Type} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p : ℕ) (hp : 3 ≤ p) :
    ¬ ∃ N : TwoLayerModAddNet R p 2 1, N.IsStrictSolution := by
  intro hex
  have h1 := two_layer_second_width_one_collapses p 2 (by omega) hex
  have h3 : 3 ≤ 2 := (min_width_modular_addition_ordered_ring (R := R) p 2 hp).mp h1
  omega

/-- Explicit integer `(2, 1)` witness at `p = 2` (`h₁ = ([a+b]_+, [a+b-1]_+)`, `h₂ = [h₁₀ - 2 h₁₁]_+`). -/
def twoLayerTwoOneModTwoInt : TwoLayerModAddNet ℤ 2 2 1 where
  U a _ := a.val
  V b i := if i.val = 0 then b.val else (b.val : ℤ) - 1
  M _ i := if i.val = 0 then 1 else -2
  b₂ _ := 0
  W c _ := if c.val = 0 then 0 else 2
  β c := if c.val = 0 then 1 else 0

theorem twoLayerTwoOneModTwoInt_solves : twoLayerTwoOneModTwoInt.IsStrictSolution := by
  unfold TwoLayerModAddNet.IsStrictSolution TwoLayerModAddNet.score
    TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁
  simp only [sum_fin_one_ac, sum_fin_two_ac]
  decide

/-- Explicit integer `(1, 2)` witness at `p = 2` (`h₁ = [a+b]_+`, `h₂ = ([h₁ - 1]_+, [1 - h₁]_+)`). -/
def twoLayerOneTwoModTwoInt : TwoLayerModAddNet ℤ 2 1 2 where
  U a _ := a.val
  V b _ := b.val
  M j _ := if j.val = 0 then 1 else -1
  b₂ j := if j.val = 0 then -1 else 1
  W c _ := if c.val = 0 then 2 else -2
  β c := if c.val = 0 then 0 else 1

theorem twoLayerOneTwoModTwoInt_solves : twoLayerOneTwoModTwoInt.IsStrictSolution := by
  unfold TwoLayerModAddNet.IsStrictSolution TwoLayerModAddNet.score
    TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁
  simp only [sum_fin_one_ac, sum_fin_two_ac]
  decide

/-- Universal `(3, 1)` integer two-layer ReLU witness for all `p = k + 1 ≥ 1`:
Layer 1 computes `([s]_+, [s - k]_+, [s - (k + 1)]_+)`, Layer 2 passes `[h₁₀ - (k+1) h₁₁ + (k+1) h₁₂]_+ = y`,
and readout `2 c y - c²` strictly solves modular addition with margin `≥ 1`. -/
def twoLayerThreeOneInt (k : ℕ) : TwoLayerModAddNet ℤ (k + 1) 3 1 :=
  let P : ℤ := (k : ℤ) + 1
  { U := fun a _ => a.val
    V := fun b i =>
      if i.val = 0 then b.val
      else if i.val = 1 then (b.val : ℤ) - k
      else (b.val : ℤ) - P
    M := fun _ i =>
      if i.val = 0 then 1
      else if i.val = 1 then -P
      else P
    b₂ := fun _ => 0
    W := fun c _ => 2 * (c.val : ℤ)
    β := fun c => -((c.val : ℤ) ^ 2) }

theorem twoLayerThreeOneInt_solves (k : ℕ) : (twoLayerThreeOneInt k).IsStrictSolution := by
  have hformula : ∀ d a b : ZMod (k + 1),
      (twoLayerThreeOneInt k).score d a b =
        2 * (d.val : ℤ) * ((a + b).val : ℤ) - (d.val : ℤ) ^ 2 := by
    intro d a b
    have ha : a.val < k + 1 := a.isLt
    have hb : b.val < k + 1 := b.isLt
    have hab : (a + b).val = (a.val + b.val) % (k + 1) := rfl
    unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁ twoLayerThreeOneInt
    rw [sum_fin_one_ac, sum_fin_three_ac]
    dsimp only
    change 2 * (d.val : ℤ) *
        relu (1 * relu ((a.val : ℤ) + b.val) +
          (-((k : ℤ) + 1)) * relu ((a.val : ℤ) + ((b.val : ℤ) - k)) +
          ((k : ℤ) + 1) * relu ((a.val : ℤ) + ((b.val : ℤ) - ((k : ℤ) + 1))) + 0) +
      -((d.val : ℤ) ^ 2) = _
    rw [hab]
    unfold relu
    by_cases hlt : a.val + b.val < k + 1
    · rw [Nat.mod_eq_of_lt hlt,
        max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + b.val),
        max_eq_right (by omega : (a.val : ℤ) + ((b.val : ℤ) - k) ≤ 0),
        max_eq_right (by omega : (a.val : ℤ) + ((b.val : ℤ) - ((k : ℤ) + 1)) ≤ 0),
        max_eq_left (by omega)]
      push_cast; ring
    · have hmod : (a.val + b.val) % (k + 1) = a.val + b.val - (k + 1) := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      rw [hmod, Nat.cast_sub (by omega)]
      by_cases heq : a.val + b.val = k + 1
      · have heqz : (a.val : ℤ) + b.val = (k : ℤ) + 1 := by exact_mod_cast heq
        have hb_eq : (b.val : ℤ) = (k : ℤ) + 1 - a.val := by linarith [heqz]
        rw [max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + b.val),
          max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + ((b.val : ℤ) - k)),
          max_eq_right (by omega : (a.val : ℤ) + ((b.val : ℤ) - ((k : ℤ) + 1)) ≤ 0),
          max_eq_left (by nlinarith)]
        push_cast; rw [hb_eq]; ring
      · have hgtz : (k : ℤ) + 2 ≤ (a.val : ℤ) + b.val := by exact_mod_cast (by omega : k + 2 ≤ a.val + b.val)
        rw [max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + b.val),
          max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + ((b.val : ℤ) - k)),
          max_eq_left (by omega : (0 : ℤ) ≤ (a.val : ℤ) + ((b.val : ℤ) - ((k : ℤ) + 1)))]
        have hinner : (0 : ℤ) ≤
            1 * ((a.val : ℤ) + b.val) +
            (-((k : ℤ) + 1)) * ((a.val : ℤ) + ((b.val : ℤ) - k)) +
            ((k : ℤ) + 1) * ((a.val : ℤ) + ((b.val : ℤ) - ((k : ℤ) + 1))) + 0 := by nlinarith
        rw [max_eq_left hinner]
        push_cast; ring
  intro a b c hne
  rw [hformula, hformula]
  have hval_ne : (c.val : ℤ) ≠ ((a + b).val : ℤ) := by
    intro eq; apply hne; exact Fin.ext (Int.ofNat_inj.mp eq)
  linarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hval_ne)]

theorem exists_two_layer_three_one
    (R : Type*) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R] (k : ℕ) :
    ∃ N : TwoLayerModAddNet R (k + 1) 3 1, N.IsStrictSolution := by
  let Nlift : TwoLayerModAddNet R (k + 1) 3 1 :=
    { U := fun a i => ↑((twoLayerThreeOneInt k).U a i)
      V := fun b i => ↑((twoLayerThreeOneInt k).V b i)
      M := fun j i => ↑((twoLayerThreeOneInt k).M j i)
      b₂ := fun j => ↑((twoLayerThreeOneInt k).b₂ j)
      W := fun c j => ↑((twoLayerThreeOneInt k).W c j)
      β := fun c => ↑((twoLayerThreeOneInt k).β c) }
  refine ⟨Nlift, ?_⟩
  intro a b c hne
  have hcast : ∀ z : ZMod (k + 1),
      Nlift.score z a b = ↑((twoLayerThreeOneInt k).score z a b) := by
    intro z
    simp only [TwoLayerModAddNet.score, TwoLayerModAddNet.h₂, TwoLayerModAddNet.h₁,
      sum_fin_one_ac, sum_fin_three_ac, Nlift, relu, Int.cast_add, Int.cast_mul,
      Int.cast_max, Int.cast_zero]
  rw [hcast, hcast, Int.cast_lt]
  exact twoLayerThreeOneInt_solves k a b c hne

/-! ### Universal `(1, 2)` Impossibility (`∀ p ≥ 3`) via Secant Monotonicity & 4-Point Alternation -/

section OneTwoImpossibility

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

private def sec (f : F → F) (x y : F) : F := (f y - f x) / (y - x)

private lemma relu_ray_sec_mono (m b : F) {x y z : F} (hxy : x < y) (hyz : y < z) :
    sec (fun t => relu (m * t + b)) x y ≤ sec (fun t => relu (m * t + b)) y z := by
  unfold sec
  dsimp only
  have h1 : 0 < y - x := sub_pos.mpr hxy
  have h2 : 0 < z - y := sub_pos.mpr hyz
  rw [div_le_div_iff₀ h1 h2]
  have hlin : (z - y) * (m * x + b) + (y - x) * (m * z + b) = (z - x) * (m * y + b) := by ring
  have hconv : (z - x) * relu (m * y + b) ≤
      (z - y) * relu (m * x + b) + (y - x) * relu (m * z + b) := by
    unfold relu
    rcases le_total (m * y + b) 0 with hmy | hmy
    · rw [max_eq_right hmy, mul_zero]
      exact add_nonneg (mul_nonneg h2.le (le_max_right _ _)) (mul_nonneg h1.le (le_max_right _ _))
    · rw [max_eq_left hmy, ← hlin]
      exact add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) h2.le)
        (mul_le_mul_of_nonneg_left (le_max_left _ _) h1.le)
  linarith

private lemma relu_ray_sec_bounds_nonneg {m : F} (hm : 0 ≤ m) (b : F) {x y : F} (hxy : x < y) :
    0 ≤ sec (fun t => relu (m * t + b)) x y ∧ sec (fun t => relu (m * t + b)) x y ≤ m := by
  unfold sec
  dsimp only
  have hd : 0 < y - x := sub_pos.mpr hxy
  constructor
  · exact div_nonneg (sub_nonneg.mpr (relu_mono (by nlinarith))) hd.le
  · rw [div_le_iff₀ hd]
    unfold relu
    rcases le_total (m * x + b) 0 with h1 | h1 <;> rcases le_total (m * y + b) 0 with h2 | h2
    · rw [max_eq_right h1, max_eq_right h2]; nlinarith
    · rw [max_eq_right h1, max_eq_left h2]; nlinarith
    · rw [max_eq_left h1, max_eq_right h2]; nlinarith
    · rw [max_eq_left h1, max_eq_left h2]; nlinarith

private lemma relu_ray_sec_bounds_nonpos {m : F} (hm : m ≤ 0) (b : F) {x y : F} (hxy : x < y) :
    m ≤ sec (fun t => relu (m * t + b)) x y ∧ sec (fun t => relu (m * t + b)) x y ≤ 0 := by
  unfold sec
  dsimp only
  have hd : 0 < y - x := sub_pos.mpr hxy
  constructor
  · rw [le_div_iff₀ hd]
    unfold relu
    rcases le_total (m * x + b) 0 with h1 | h1 <;> rcases le_total (m * y + b) 0 with h2 | h2
    · rw [max_eq_right h1, max_eq_right h2]; nlinarith
    · rw [max_eq_right h1, max_eq_left h2]; nlinarith
    · rw [max_eq_left h1, max_eq_right h2]; nlinarith
    · rw [max_eq_left h1, max_eq_left h2]; nlinarith
  · exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (relu_mono (by nlinarith))) hd.le

private lemma relu_ray_sat_right {m : F} (hm : 0 ≤ m) (b : F) {x y z : F}
    (hxy : x < y) (hyz : y < z)
    (hpos : 0 < sec (fun t => relu (m * t + b)) x y) :
    sec (fun t => relu (m * t + b)) y z = m := by
  unfold sec at hpos ⊢
  dsimp only at hpos ⊢
  have hd1 : 0 < y - x := sub_pos.mpr hxy
  have hd2 : 0 < z - y := sub_pos.mpr hyz
  have hnum : 0 < relu (m * y + b) - relu (m * x + b) := by
    by_contra hle
    have : (relu (m * y + b) - relu (m * x + b)) / (y - x) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (not_lt.mp hle) hd1.le
    linarith
  have hmy_pos : 0 < m * y + b := by
    by_contra hle
    rw [relu_of_nonpos (not_lt.mp hle)] at hnum
    linarith [relu_nonneg (m * x + b)]
  have hmz_pos : 0 < m * z + b := by nlinarith
  rw [relu_of_nonneg hmy_pos.le, relu_of_nonneg hmz_pos.le]
  field_simp [hd2.ne']
  ring

private lemma relu_ray_sat_left {m : F} (hm : m ≤ 0) (b : F) {x y z : F}
    (hxy : x < y) (hyz : y < z)
    (hneg : sec (fun t => relu (m * t + b)) y z < 0) :
    sec (fun t => relu (m * t + b)) x y = m := by
  unfold sec at hneg ⊢
  dsimp only at hneg ⊢
  have hd1 : 0 < y - x := sub_pos.mpr hxy
  have hd2 : 0 < z - y := sub_pos.mpr hyz
  have hnum : relu (m * z + b) - relu (m * y + b) < 0 := by
    by_contra hge
    have : 0 ≤ (relu (m * z + b) - relu (m * y + b)) / (z - y) :=
      div_nonneg (not_lt.mp hge) hd2.le
    linarith
  have hmy_pos : 0 < m * y + b := by
    by_contra hle
    rw [relu_of_nonpos (not_lt.mp hle)] at hnum
    linarith [relu_nonneg (m * z + b)]
  have hmx_pos : 0 < m * x + b := by nlinarith
  rw [relu_of_nonneg hmx_pos.le, relu_of_nonneg hmy_pos.le]
  field_simp [hd1.ne']
  ring

/-- No linear combination of two ReLU hinges of `[x]_+` can alternate `> 0, < 0, > 0, < 0`
at four strictly ordered scalars `x₁ < x₂ < x₃ < x₄`. -/
theorem not_exists_two_hinge_four_alternation
    (w₀ m₀ b₀ w₁ m₁ b₁ β : F) {x₁ x₂ x₃ x₄ : F}
    (h12 : x₁ < x₂) (h23 : x₂ < x₃) (h34 : x₃ < x₄)
    (ha1 : 0 < w₀ * relu (m₀ * relu x₁ + b₀) + w₁ * relu (m₁ * relu x₁ + b₁) + β)
    (ha2 : w₀ * relu (m₀ * relu x₂ + b₀) + w₁ * relu (m₁ * relu x₂ + b₁) + β < 0)
    (ha3 : 0 < w₀ * relu (m₀ * relu x₃ + b₀) + w₁ * relu (m₁ * relu x₃ + b₁) + β)
    (ha4 : w₀ * relu (m₀ * relu x₄ + b₀) + w₁ * relu (m₁ * relu x₄ + b₁) + β < 0) :
    False := by
  let t₁ := relu x₁; let t₂ := relu x₂; let t₃ := relu x₃; let t₄ := relu x₄
  have hx2_pos : 0 < x₂ := by
    by_contra hle
    have hx1_le : x₁ ≤ 0 := by linarith
    have ht1 : t₁ = 0 := relu_of_nonpos hx1_le
    have ht2 : t₂ = 0 := relu_of_nonpos (not_lt.mp hle)
    change 0 < w₀ * relu (m₀ * t₁ + b₀) + w₁ * relu (m₁ * t₁ + b₁) + β at ha1
    change w₀ * relu (m₀ * t₂ + b₀) + w₁ * relu (m₁ * t₂ + b₁) + β < 0 at ha2
    rw [ht1] at ha1; rw [ht2] at ha2; linarith
  have ht12 : t₁ < t₂ := by
    dsimp [t₁, t₂]
    rw [relu_of_nonneg hx2_pos.le]
    unfold relu; exact max_lt h12 hx2_pos
  have ht23 : t₂ < t₃ := by
    dsimp [t₂, t₃]; rw [relu_of_nonneg hx2_pos.le, relu_of_nonneg (by linarith)]; exact h23
  have ht34 : t₃ < t₄ := by
    dsimp [t₃, t₄]; rw [relu_of_nonneg (by linarith), relu_of_nonneg (by linarith)]; exact h34
  let r₀ : F → F := fun t => relu (m₀ * t + b₀)
  let r₁ : F → F := fun t => relu (m₁ * t + b₁)
  let g : F → F := fun t => w₀ * r₀ t + w₁ * r₁ t + β
  have hsec_eq : ∀ x y : F, sec g x y = w₀ * sec r₀ x y + w₁ * sec r₁ x y := by
    intro x y; unfold sec; dsimp [g]; ring
  have hs12 : sec g t₁ t₂ < 0 :=
    div_neg_of_neg_of_pos (by dsimp [g]; linarith) (sub_pos.mpr ht12)
  have hs23 : 0 < sec g t₂ t₃ :=
    div_pos (by dsimp [g]; linarith) (sub_pos.mpr ht23)
  have hs34 : sec g t₃ t₄ < 0 :=
    div_neg_of_neg_of_pos (by dsimp [g]; linarith) (sub_pos.mpr ht34)
  rw [hsec_eq] at hs12 hs23 hs34
  have mr0_123 := relu_ray_sec_mono m₀ b₀ ht12 ht23
  have mr0_234 := relu_ray_sec_mono m₀ b₀ ht23 ht34
  have mr1_123 := relu_ray_sec_mono m₁ b₁ ht12 ht23
  have mr1_234 := relu_ray_sec_mono m₁ b₁ ht23 ht34
  have mixed_case : ∀ (wa ma ba wb mb bb : F), 0 ≤ ma → mb ≤ 0 →
      wa * sec (fun t => relu (ma * t + ba)) t₁ t₂ +
        wb * sec (fun t => relu (mb * t + bb)) t₁ t₂ < 0 →
      0 < wa * sec (fun t => relu (ma * t + ba)) t₂ t₃ +
        wb * sec (fun t => relu (mb * t + bb)) t₂ t₃ →
      wa * sec (fun t => relu (ma * t + ba)) t₃ t₄ +
        wb * sec (fun t => relu (mb * t + bb)) t₃ t₄ < 0 → False := by
    intro wa ma ba wb mb bb hma hmb hs1 hs2 hs3
    let ra := fun t => relu (ma * t + ba)
    let rb := fun t => relu (mb * t + bb)
    change wa * sec ra t₁ t₂ + wb * sec rb t₁ t₂ < 0 at hs1
    change 0 < wa * sec ra t₂ t₃ + wb * sec rb t₂ t₃ at hs2
    change wa * sec ra t₃ t₄ + wb * sec rb t₃ t₄ < 0 at hs3
    have ba12 := (relu_ray_sec_bounds_nonneg hma ba ht12).1
    have ba23 := (relu_ray_sec_bounds_nonneg hma ba ht23).1
    have ba34 := (relu_ray_sec_bounds_nonneg hma ba ht34).1
    have bb12 := (relu_ray_sec_bounds_nonpos hmb bb ht12).2
    have bb23 := (relu_ray_sec_bounds_nonpos hmb bb ht23).2
    have bb34 := (relu_ray_sec_bounds_nonpos hmb bb ht34).2
    have mra123 := relu_ray_sec_mono ma ba ht12 ht23
    have mra234 := relu_ray_sec_mono ma ba ht23 ht34
    have mrb123 := relu_ray_sec_mono mb bb ht12 ht23
    have mrb234 := relu_ray_sec_mono mb bb ht23 ht34
    by_cases hpa : 0 < wa * sec ra t₂ t₃
    · have hwa : 0 < wa := by
        by_contra hle
        have : wa * sec ra t₂ t₃ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hle) ba23
        linarith
      have hwb_neg_term : wb * sec rb t₁ t₂ < 0 := by
        have : 0 ≤ wa * sec ra t₁ t₂ := mul_nonneg hwa.le ba12
        linarith
      have hwb : 0 < wb := by
        by_contra hle
        have : 0 ≤ wb * sec rb t₁ t₂ := mul_nonneg_of_nonpos_of_nonpos (not_lt.mp hle) bb12
        linarith
      have hmon_a : wa * sec ra t₂ t₃ ≤ wa * sec ra t₃ t₄ := mul_le_mul_of_nonneg_left mra234 hwa.le
      have hmon_b : wb * sec rb t₂ t₃ ≤ wb * sec rb t₃ t₄ := mul_le_mul_of_nonneg_left mrb234 hwb.le
      linarith
    · have hpb : 0 < wb * sec rb t₂ t₃ := by linarith [not_lt.mp hpa]
      have hwb : wb < 0 := by
        by_contra hge
        have : wb * sec rb t₂ t₃ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (not_lt.mp hge) bb23
        linarith
      have hwa_neg_term : wa * sec ra t₃ t₄ < 0 := by
        have : 0 ≤ wb * sec rb t₃ t₄ := mul_nonneg_of_nonpos_of_nonpos hwb.le bb34
        linarith
      have hwa : wa < 0 := by
        by_contra hge
        have : 0 ≤ wa * sec ra t₃ t₄ := mul_nonneg (not_lt.mp hge) ba34
        linarith
      have hmon_a : wa * sec ra t₂ t₃ ≤ wa * sec ra t₁ t₂ :=
        mul_le_mul_of_nonpos_left mra123 hwa.le
      have hmon_b : wb * sec rb t₂ t₃ ≤ wb * sec rb t₁ t₂ :=
        mul_le_mul_of_nonpos_left mrb123 hwb.le
      linarith
  rcases le_total 0 m₀ with hm0 | hm0 <;> rcases le_total 0 m₁ with hm1 | hm1
  · have b0_12 := (relu_ray_sec_bounds_nonneg hm0 b₀ ht12).1
    have b0_23 := (relu_ray_sec_bounds_nonneg hm0 b₀ ht23).1
    have b1_12 := (relu_ray_sec_bounds_nonneg hm1 b₁ ht12).1
    have b1_23 := (relu_ray_sec_bounds_nonneg hm1 b₁ ht23).1
    by_cases hn0 : w₀ * sec r₀ t₁ t₂ < 0
    · have hw0 : w₀ < 0 := by
        by_contra hge; linarith [mul_nonneg (not_lt.mp hge) b0_12]
      have hr0_pos : 0 < sec r₀ t₁ t₂ := by
        by_contra hle; linarith [mul_nonneg_of_nonpos_of_nonpos hw0.le (not_lt.mp hle)]
      have hsat1 := relu_ray_sat_right hm0 b₀ ht12 ht23 hr0_pos
      have hsat3 : sec r₀ t₃ t₄ = m₀ :=
        relu_ray_sat_right hm0 b₀ ht23 ht34 (by rw [hsat1]; linarith)
      have heq0 : w₀ * sec r₀ t₂ t₃ = w₀ * sec r₀ t₃ t₄ := by dsimp [r₀]; rw [hsat1, hsat3]
      have hw1 : w₁ < 0 := by
        by_contra hge
        have : w₁ * sec r₁ t₂ t₃ ≤ w₁ * sec r₁ t₃ t₄ :=
          mul_le_mul_of_nonneg_left mr1_234 (not_lt.mp hge)
        linarith
      linarith [mul_nonpos_of_nonpos_of_nonneg hw0.le b0_23,
        mul_nonpos_of_nonpos_of_nonneg hw1.le b1_23]
    · have hn1 : w₁ * sec r₁ t₁ t₂ < 0 := by linarith [not_lt.mp hn0]
      have hw1 : w₁ < 0 := by
        by_contra hge; linarith [mul_nonneg (not_lt.mp hge) b1_12]
      have hr1_pos : 0 < sec r₁ t₁ t₂ := by
        by_contra hle; linarith [mul_nonneg_of_nonpos_of_nonpos hw1.le (not_lt.mp hle)]
      have hsat1 := relu_ray_sat_right hm1 b₁ ht12 ht23 hr1_pos
      have hsat3 : sec r₁ t₃ t₄ = m₁ :=
        relu_ray_sat_right hm1 b₁ ht23 ht34 (by rw [hsat1]; linarith)
      have heq1 : w₁ * sec r₁ t₂ t₃ = w₁ * sec r₁ t₃ t₄ := by dsimp [r₁]; rw [hsat1, hsat3]
      have hw0 : w₀ < 0 := by
        by_contra hge
        have : w₀ * sec r₀ t₂ t₃ ≤ w₀ * sec r₀ t₃ t₄ :=
          mul_le_mul_of_nonneg_left mr0_234 (not_lt.mp hge)
        linarith
      linarith [mul_nonpos_of_nonpos_of_nonneg hw0.le b0_23,
        mul_nonpos_of_nonpos_of_nonneg hw1.le b1_23]
  · exact mixed_case w₀ m₀ b₀ w₁ m₁ b₁ hm0 hm1 hs12 hs23 hs34
  · exact mixed_case w₁ m₁ b₁ w₀ m₀ b₀ hm1 hm0
      (by dsimp [r₀, r₁] at hs12; linarith)
      (by dsimp [r₀, r₁] at hs23; linarith)
      (by dsimp [r₀, r₁] at hs34; linarith)
  · have b0_23 := (relu_ray_sec_bounds_nonpos hm0 b₀ ht23).2
    have b0_34 := (relu_ray_sec_bounds_nonpos hm0 b₀ ht34).2
    have b1_23 := (relu_ray_sec_bounds_nonpos hm1 b₁ ht23).2
    have b1_34 := (relu_ray_sec_bounds_nonpos hm1 b₁ ht34).2
    by_cases hn0 : w₀ * sec r₀ t₃ t₄ < 0
    · have hw0 : 0 < w₀ := by
        by_contra hle; linarith [mul_nonneg_of_nonpos_of_nonpos (not_lt.mp hle) b0_34]
      have hr0_neg : sec r₀ t₃ t₄ < 0 := by
        by_contra hge; linarith [mul_nonneg hw0.le (not_lt.mp hge)]
      have hsat2 := relu_ray_sat_left hm0 b₀ ht23 ht34 hr0_neg
      have hsat1 : sec r₀ t₁ t₂ = m₀ :=
        relu_ray_sat_left hm0 b₀ ht12 ht23 (by rw [hsat2]; linarith)
      have heq0 : w₀ * sec r₀ t₁ t₂ = w₀ * sec r₀ t₂ t₃ := by dsimp [r₀]; rw [hsat1, hsat2]
      have hw1 : 0 < w₁ := by
        by_contra hle
        have : w₁ * sec r₁ t₂ t₃ ≤ w₁ * sec r₁ t₁ t₂ :=
          mul_le_mul_of_nonpos_left mr1_123 (not_lt.mp hle)
        linarith
      linarith [mul_nonpos_of_nonneg_of_nonpos hw0.le b0_23,
        mul_nonpos_of_nonneg_of_nonpos hw1.le b1_23]
    · have hn1 : w₁ * sec r₁ t₃ t₄ < 0 := by linarith [not_lt.mp hn0]
      have hw1 : 0 < w₁ := by
        by_contra hle; linarith [mul_nonneg_of_nonpos_of_nonpos (not_lt.mp hle) b1_34]
      have hr1_neg : sec r₁ t₃ t₄ < 0 := by
        by_contra hge; linarith [mul_nonneg hw1.le (not_lt.mp hge)]
      have hsat2 := relu_ray_sat_left hm1 b₁ ht23 ht34 hr1_neg
      have hsat1 : sec r₁ t₁ t₂ = m₁ :=
        relu_ray_sat_left hm1 b₁ ht12 ht23 (by rw [hsat2]; linarith)
      have heq1 : w₁ * sec r₁ t₁ t₂ = w₁ * sec r₁ t₂ t₃ := by dsimp [r₁]; rw [hsat1, hsat2]
      have hw0 : 0 < w₀ := by
        by_contra hle
        have : w₀ * sec r₀ t₂ t₃ ≤ w₀ * sec r₀ t₁ t₂ :=
          mul_le_mul_of_nonpos_left mr0_123 (not_lt.mp hle)
        linarith
      linarith [mul_nonpos_of_nonneg_of_nonpos hw0.le b0_23,
        mul_nonpos_of_nonneg_of_nonpos hw1.le b1_23]

/-- **Universal 4-Point Additive-Grid Alternation Lemma (`∀ p ≥ 3`):** -/
theorem additive_grid_has_four_alternation
    {p : ℕ} (hp : 3 ≤ p) (U V : ZMod p → F)
    (hsep : ∀ a₁ b₁ a₂ b₂ : ZMod p, a₁ + b₁ ≠ a₂ + b₂ → U a₁ + V b₁ ≠ U a₂ + V b₂) :
    ∃ (c₀ c₁ a₁ b₁ a₂ b₂ a₃ b₃ a₄ b₄ : ZMod p),
      c₀ ≠ c₁ ∧
      a₁ + b₁ = c₀ ∧ a₂ + b₂ = c₁ ∧ a₃ + b₃ = c₀ ∧ a₄ + b₄ = c₁ ∧
      U a₁ + V b₁ < U a₂ + V b₂ ∧ U a₂ + V b₂ < U a₃ + V b₃ ∧ U a₃ + V b₃ < U a₄ + V b₄ := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 3 := ⟨p - 3, by omega⟩
  have hU_inj : Function.Injective U := by
    intro a a' heq
    by_contra hne
    have hsum : a + 0 ≠ a' + 0 := by simpa using hne
    exact hsep a 0 a' 0 hsum (by rw [heq])
  have hV_inj : Function.Injective V := by
    intro b b' heq
    by_contra hne
    have hsum : 0 + b ≠ 0 + b' := by simpa using hne
    exact hsep 0 b 0 b' hsum (by rw [heq])
  have huniv_ne : (Finset.univ : Finset (ZMod (k + 3))).Nonempty := Finset.univ_nonempty
  obtain ⟨a₀, _, ha₀⟩ := Finset.exists_min_image Finset.univ U huniv_ne
  obtain ⟨a₂, _, ha₂⟩ := Finset.exists_max_image Finset.univ U huniv_ne
  obtain ⟨b₀, _, hb₀⟩ := Finset.exists_min_image Finset.univ V huniv_ne
  obtain ⟨b₂, _, hb₂⟩ := Finset.exists_max_image Finset.univ V huniv_ne
  have ha₀_lt : ∀ a : ZMod (k + 3), a ≠ a₀ → U a₀ < U a := fun a h =>
    lt_of_le_of_ne (ha₀ a (Finset.mem_univ a)) (fun e => h (hU_inj e).symm)
  have ha₂_gt : ∀ a : ZMod (k + 3), a ≠ a₂ → U a < U a₂ := fun a h =>
    lt_of_le_of_ne (ha₂ a (Finset.mem_univ a)) (fun e => h (hU_inj e))
  have hb₀_lt : ∀ b : ZMod (k + 3), b ≠ b₀ → V b₀ < V b := fun b h =>
    lt_of_le_of_ne (hb₀ b (Finset.mem_univ b)) (fun e => h (hV_inj e).symm)
  have hb₂_gt : ∀ b : ZMod (k + 3), b ≠ b₂ → V b < V b₂ := fun b h =>
    lt_of_le_of_ne (hb₂ b (Finset.mem_univ b)) (fun e => h (hV_inj e))
  let T : F := (∑ a : ZMod (k + 3), U a) + (∑ b : ZMod (k + 3), V b)
  have hclass_sum : ∀ c : ZMod (k + 3),
      (∑ a : ZMod (k + 3), (U a + V (c - a))) = T := by
    intro c
    rw [Finset.sum_add_distrib]
    have hv : (∑ a : ZMod (k + 3), V (c - a)) = ∑ b : ZMod (k + 3), V b :=
      Finset.sum_equiv (Equiv.subLeft c) (fun _ => by simp) (fun _ _ => rfl)
    rw [hv]
  let cmin := a₀ + b₀
  let cmax := a₂ + b₂
  by_cases hcm : cmin ≠ cmax
  · obtain ⟨aMaxCmin, _, hMaxCmin⟩ :=
      Finset.exists_max_image Finset.univ (fun a => U a + V (cmin - a)) huniv_ne
    obtain ⟨aMinCmax, _, hMinCmax⟩ :=
      Finset.exists_min_image Finset.univ (fun a => U a + V (cmax - a)) huniv_ne
    have hcross : U aMinCmax + V (cmax - aMinCmax) < U aMaxCmin + V (cmin - aMaxCmin) := by
      by_contra hge
      have hne_val : U aMaxCmin + V (cmin - aMaxCmin) ≠ U aMinCmax + V (cmax - aMinCmax) :=
        hsep aMaxCmin (cmin - aMaxCmin) aMinCmax (cmax - aMinCmax) (by
          rw [add_sub_cancel, add_sub_cancel]; exact hcm)
      have hlt_all : U aMaxCmin + V (cmin - aMaxCmin) < U aMinCmax + V (cmax - aMinCmax) :=
        lt_of_le_of_ne (not_lt.mp hge) hne_val
      have hle_sum : T ≤ ∑ _a : ZMod (k + 3), (U aMaxCmin + V (cmin - aMaxCmin)) := by
        rw [← hclass_sum cmin]
        exact Finset.sum_le_sum (fun a _ => hMaxCmin a (Finset.mem_univ a))
      have hlt_sum : (∑ _a : ZMod (k + 3), (U aMaxCmin + V (cmin - aMaxCmin))) < T := by
        rw [← hclass_sum cmax]
        exact Finset.sum_lt_sum_of_nonempty huniv_ne (fun a _ =>
          lt_of_lt_of_le hlt_all (hMinCmax a (Finset.mem_univ a)))
      linarith
    have hmin_strict : U a₀ + V b₀ < U aMinCmax + V (cmax - aMinCmax) := by
      have hle : U a₀ + V b₀ ≤ U aMinCmax + V (cmax - aMinCmax) :=
        add_le_add (ha₀ _ (Finset.mem_univ _)) (hb₀ _ (Finset.mem_univ _))
      exact lt_of_le_of_ne hle (hsep a₀ b₀ aMinCmax (cmax - aMinCmax) (by
        rw [add_sub_cancel]; exact hcm))
    have hmax_strict : U aMaxCmin + V (cmin - aMaxCmin) < U a₂ + V b₂ := by
      have hle : U aMaxCmin + V (cmin - aMaxCmin) ≤ U a₂ + V b₂ :=
        add_le_add (ha₂ _ (Finset.mem_univ _)) (hb₂ _ (Finset.mem_univ _))
      exact lt_of_le_of_ne hle (hsep aMaxCmin (cmin - aMaxCmin) a₂ b₂ (by
        rw [add_sub_cancel]; exact hcm))
    exact ⟨cmin, cmax, a₀, b₀, aMinCmax, cmax - aMinCmax, aMaxCmin, cmin - aMaxCmin, a₂, b₂,
      hcm, rfl, add_sub_cancel _ _, add_sub_cancel _ _, rfl, hmin_strict, hcross, hmax_strict⟩
  · have hcm_eq : cmin = cmax := Classical.not_not.mp hcm
    let c₀ := cmin
    have hcmax_eq : a₂ + b₂ = c₀ := hcm_eq.symm
    have hex_a1 : ∃ a₁ : ZMod (k + 3), a₁ ≠ a₀ ∧ a₁ ≠ a₂ := by
      have hcard_pair : ({a₀, a₂} : Finset (ZMod (k + 3))).card ≤ 2 := Finset.card_le_two
      have hcard_univ : (Finset.univ : Finset (ZMod (k + 3))).card = k + 3 := by
        rw [Finset.card_univ, ZMod.card]
      obtain ⟨a₁, _, ha₁_not⟩ := Finset.exists_mem_notMem_of_card_lt_card
        (s := {a₀, a₂}) (t := Finset.univ) (by omega)
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at ha₁_not
      exact ⟨a₁, ha₁_not.1, ha₁_not.2⟩
    obtain ⟨a₁, ha10, ha12⟩ := hex_a1
    let b₁ : ZMod (k + 3) := c₀ - a₁
    have ha1b1 : a₁ + b₁ = c₀ := add_sub_cancel a₁ c₀
    have hb10 : b₁ ≠ b₀ := by
      intro heq
      apply ha10
      have hsum : a₁ + b₀ = a₀ + b₀ := by
        calc a₁ + b₀ = a₁ + b₁ := by rw [heq]
        _ = a₀ + b₀ := ha1b1
      exact add_right_cancel hsum
    have hb12 : b₁ ≠ b₂ := by
      intro heq
      apply ha12
      have hsum : a₁ + b₂ = a₂ + b₂ := by
        calc a₁ + b₂ = a₁ + b₁ := by rw [heq]
        _ = c₀ := ha1b1
        _ = a₂ + b₂ := hcmax_eq.symm
      exact add_right_cancel hsum
    have hU01 : U a₀ < U a₁ := ha₀_lt a₁ ha10
    have hU12 : U a₁ < U a₂ := ha₂_gt a₁ ha12
    have hV01 : V b₀ < V b₁ := hb₀_lt b₁ hb10
    have hV12 : V b₁ < V b₂ := hb₂_gt b₁ hb12
    let midSum : F := ∑ _a : ZMod (k + 3), (U a₁ + V b₁)
    rcases le_or_gt midSum T with hmid_le | hmid_gt
    · let c₁ := a₁ + b₀
      have hc01 : c₀ ≠ c₁ := by
        intro heq
        apply ha10
        exact add_right_cancel heq.symm
      have h12_lt : U a₀ + V b₀ < U a₁ + V b₀ := by linarith
      have h23_lt : U a₁ + V b₀ < U a₁ + V b₁ := by linarith
      have hex_hi : ∃ aStar : ZMod (k + 3), U a₁ + V b₁ < U aStar + V (c₁ - aStar) := by
        by_contra hall
        simp only [not_exists, not_lt] at hall
        have hstrict_at_a1 : U a₁ + V (c₁ - a₁) < U a₁ + V b₁ := by
          have hcb : c₁ - a₁ = b₀ := add_sub_cancel_left a₁ b₀
          rw [hcb]; exact h23_lt
        have hsum_lt : (∑ a : ZMod (k + 3), (U a + V (c₁ - a))) < midSum :=
          Finset.sum_lt_sum (fun a _ => hall a) ⟨a₁, Finset.mem_univ a₁, hstrict_at_a1⟩
        rw [hclass_sum c₁] at hsum_lt
        linarith
      obtain ⟨aStar, haStar⟩ := hex_hi
      exact ⟨c₀, c₁, a₀, b₀, a₁, b₀, a₁, b₁, aStar, c₁ - aStar,
        hc01, rfl, rfl, ha1b1, add_sub_cancel _ _, h12_lt, h23_lt, haStar⟩
    · let c₁' := a₁ + b₂
      have hc10 : c₁' ≠ c₀ := by
        intro heq
        apply hb12
        have : a₁ + b₁ = a₁ + b₂ := ha1b1.trans heq.symm
        exact add_left_cancel this
      have h23_lt : U a₁ + V b₁ < U a₁ + V b₂ := by linarith
      have h34_lt : U a₁ + V b₂ < U a₂ + V b₂ := by linarith
      have hex_lo : ∃ aStar : ZMod (k + 3), U aStar + V (c₁' - aStar) < U a₁ + V b₁ := by
        by_contra hall
        simp only [not_exists, not_lt] at hall
        have hstrict_at_a1 : U a₁ + V b₁ < U a₁ + V (c₁' - a₁) := by
          have hcb : c₁' - a₁ = b₂ := add_sub_cancel_left a₁ b₂
          rw [hcb]; exact h23_lt
        have hsum_gt : midSum < (∑ a : ZMod (k + 3), (U a + V (c₁' - a))) :=
          Finset.sum_lt_sum (fun a _ => hall a) ⟨a₁, Finset.mem_univ a₁, hstrict_at_a1⟩
        rw [hclass_sum c₁'] at hsum_gt
        linarith
      obtain ⟨aStar, haStar⟩ := hex_lo
      exact ⟨c₁', c₀, aStar, c₁' - aStar, a₁, b₁, a₁, b₂, a₂, b₂,
        hc10, add_sub_cancel _ _, ha1b1, rfl, hcmax_eq, haStar, h23_lt, h34_lt⟩

/-- **Universal `(1, 2)` Impossibility (`∀ p ≥ 3`):** -/
theorem not_exists_two_layer_one_two (p : ℕ) (hp : 3 ≤ p) :
    ¬ ∃ N : TwoLayerModAddNet F p 1 2, N.IsStrictSolution := by
  rintro ⟨N, hsol⟩
  have hsep : ∀ a₁ b₁ a₂ b₂ : ZMod p, a₁ + b₁ ≠ a₂ + b₂ →
      N.U a₁ 0 + N.V b₁ 0 ≠ N.U a₂ 0 + N.V b₂ 0 := by
    intro a₁ b₁ a₂ b₂ hne heq
    have hscore_eq : ∀ c : ZMod p, N.score c a₁ b₁ = N.score c a₂ b₂ := by
      intro c
      unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁
      simp only [sum_fin_one_ac, heq]
    have hw1 := hsol a₁ b₁ (a₂ + b₂) hne.symm
    have hw2 := hsol a₂ b₂ (a₁ + b₁) hne
    rw [hscore_eq, hscore_eq] at hw1
    exact lt_asymm hw1 hw2
  obtain ⟨c₀, c₁, a₁, b₁, a₂, b₂, a₃, b₃, a₄, b₄,
    hc01, h1, h2, h3, h4, hx12, hx23, hx34⟩ :=
    additive_grid_has_four_alternation (F := F) hp (fun a => N.U a 0) (fun b => N.V b 0) hsep
  have hd_eq : ∀ a b : ZMod p,
      N.score c₀ a b - N.score c₁ a b =
        (N.W c₀ 0 - N.W c₁ 0) * relu (N.M 0 0 * relu (N.U a 0 + N.V b 0) + N.b₂ 0) +
        (N.W c₀ 1 - N.W c₁ 1) * relu (N.M 1 0 * relu (N.U a 0 + N.V b 0) + N.b₂ 1) +
        (N.β c₀ - N.β c₁) := by
    intro a b
    unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂ TwoLayerModAddNet.h₁
    simp only [sum_fin_one_ac, sum_fin_two_ac]
    ring
  have hs1 : 0 < N.score c₀ a₁ b₁ - N.score c₁ a₁ b₁ := by
    have := hsol a₁ b₁ c₁ (by rw [h1]; exact hc01.symm)
    rw [h1] at this; linarith
  have hs2 : N.score c₀ a₂ b₂ - N.score c₁ a₂ b₂ < 0 := by
    have := hsol a₂ b₂ c₀ (by rw [h2]; exact hc01)
    rw [h2] at this; linarith
  have hs3 : 0 < N.score c₀ a₃ b₃ - N.score c₁ a₃ b₃ := by
    have := hsol a₃ b₃ c₁ (by rw [h3]; exact hc01.symm)
    rw [h3] at this; linarith
  have hs4 : N.score c₀ a₄ b₄ - N.score c₁ a₄ b₄ < 0 := by
    have := hsol a₄ b₄ c₀ (by rw [h4]; exact hc01)
    rw [h4] at this; linarith
  rw [hd_eq] at hs1 hs2 hs3 hs4
  exact not_exists_two_hinge_four_alternation
    (N.W c₀ 0 - N.W c₁ 0) (N.M 0 0) (N.b₂ 0)
    (N.W c₀ 1 - N.W c₁ 1) (N.M 1 0) (N.b₂ 1)
    (N.β c₀ - N.β c₁) hx12 hx23 hx34 hs1 hs2 hs3 hs4

omit [IsStrictOrderedRing F] in
theorem not_exists_two_layer_zero_right (p d₁ : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ N : TwoLayerModAddNet F p d₁ 0, N.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨N, hsol⟩
  let z0 : ZMod (k + 2) := 0
  let z1 : ZMod (k + 2) := ⟨1, by omega⟩
  have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
  have h0 := hsol z0 z0 z1 (by rw [add_zero]; exact hne)
  have h1 := hsol z1 z0 z0 (by rw [add_zero]; exact hne.symm)
  rw [add_zero] at h0 h1
  simp only [TwoLayerModAddNet.score, Finset.univ_eq_empty, Finset.sum_empty, zero_add] at h0 h1
  exact lt_asymm h0 h1

omit [IsStrictOrderedRing F] in
theorem not_exists_two_layer_zero_left (p d₂ : ℕ) (hp : 2 ≤ p) :
    ¬ ∃ N : TwoLayerModAddNet F p 0 d₂, N.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 2 := ⟨p - 2, by omega⟩
  rintro ⟨N, hsol⟩
  let z0 : ZMod (k + 2) := 0
  let z1 : ZMod (k + 2) := ⟨1, by omega⟩
  have hne : z1 ≠ z0 := fun h => (by decide : 1 ≠ 0) (congrArg Fin.val h)
  have hconst : ∀ c a b : ZMod (k + 2),
      N.score c a b = (∑ j : Fin d₂, N.W c j * relu (N.b₂ j)) + N.β c := by
    intro c a b
    unfold TwoLayerModAddNet.score TwoLayerModAddNet.h₂
    simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_add]
  have h0 := hsol z0 z0 z1 (by rw [add_zero]; exact hne)
  have h1 := hsol z1 z0 z0 (by rw [add_zero]; exact hne.symm)
  rw [add_zero] at h0 h1
  rw [hconst, hconst] at h0 h1
  exact lt_asymm h0 h1

/-- **Exact Minimum Sum-of-Widths (`d₁ + d₂`, Total Nonlinear Evaluations) for Depth-2 ReLU (`∀ p ≥ 3`):** -/
theorem two_layer_sum_width_minimum (p : ℕ) (hp : 3 ≤ p) :
    IsLeast {s : ℕ | ∃ (d₁ d₂ : ℕ) (N : TwoLayerModAddNet F p d₁ d₂),
      d₁ + d₂ = s ∧ N.IsStrictSolution} 4 := by
  refine ⟨⟨2, 2, ?_⟩, ?_⟩
  · obtain ⟨N, hN⟩ := exists_two_hidden_layer_width_two_strict_solution (F := F) p (by omega)
    exact ⟨N, rfl, hN⟩
  · intro s hs
    rcases hs with ⟨d₁, d₂, N, rfl, hN⟩
    by_contra hlt
    have hcases : d₁ = 0 ∨ d₂ = 0 ∨ (d₁ = 1 ∧ d₂ = 1) ∨ (d₁ = 2 ∧ d₂ = 1) ∨ (d₁ = 1 ∧ d₂ = 2) := by
      omega
    rcases hcases with rfl | rfl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact not_exists_two_layer_zero_left (F := F) p d₂ (by omega) ⟨N, hN⟩
    · exact not_exists_two_layer_zero_right (F := F) p d₁ (by omega) ⟨N, hN⟩
    · exact not_exists_two_layer_max_width_le_one (R := F) p 1 1 (by omega) (by omega) ⟨N, hN⟩
    · exact not_exists_two_layer_two_one (R := F) p hp ⟨N, hN⟩
    · exact not_exists_two_layer_one_two (F := F) p hp ⟨N, hN⟩

end OneTwoImpossibility

theorem two_layer_sum_width_minimum_real (p : ℕ) (hp : 3 ≤ p) :
    IsLeast {s : ℕ | ∃ (d₁ d₂ : ℕ) (N : TwoLayerModAddNet ℝ p d₁ d₂),
      d₁ + d₂ = s ∧ N.IsStrictSolution} 4 :=
  two_layer_sum_width_minimum (F := ℝ) p hp

theorem two_layer_sum_width_minimum_mod_two :
    IsLeast {s : ℕ | ∃ (d₁ d₂ : ℕ) (N : TwoLayerModAddNet ℝ 2 d₁ d₂),
      d₁ + d₂ = s ∧ N.IsStrictSolution} 3 := by
  refine ⟨⟨1, 2, ?_⟩, ?_⟩
  · let Nreal : TwoLayerModAddNet ℝ 2 1 2 :=
      { U := fun a i => ↑(twoLayerOneTwoModTwoInt.U a i)
        V := fun b i => ↑(twoLayerOneTwoModTwoInt.V b i)
        M := fun j i => ↑(twoLayerOneTwoModTwoInt.M j i)
        b₂ := fun j => ↑(twoLayerOneTwoModTwoInt.b₂ j)
        W := fun c j => ↑(twoLayerOneTwoModTwoInt.W c j)
        β := fun c => ↑(twoLayerOneTwoModTwoInt.β c) }
    refine ⟨Nreal, rfl, ?_⟩
    intro a b c hne
    have hcast : ∀ z : ZMod 2, Nreal.score z a b = ↑(twoLayerOneTwoModTwoInt.score z a b) := by
      intro z
      simp only [TwoLayerModAddNet.score, TwoLayerModAddNet.h₂, TwoLayerModAddNet.h₁,
        sum_fin_one_ac, sum_fin_two_ac, Nreal, relu, Int.cast_add, Int.cast_mul,
        Int.cast_max, Int.cast_zero]
    rw [hcast, hcast, Int.cast_lt]
    exact twoLayerOneTwoModTwoInt_solves a b c hne
  · intro s hs
    rcases hs with ⟨d₁, d₂, N, rfl, hN⟩
    by_contra hlt
    have hcases : d₁ = 0 ∨ d₂ = 0 ∨ (d₁ = 1 ∧ d₂ = 1) := by omega
    rcases hcases with rfl | rfl | ⟨rfl, rfl⟩
    · exact not_exists_two_layer_zero_left (F := ℝ) 2 d₂ (by omega) ⟨N, hN⟩
    · exact not_exists_two_layer_zero_right (F := ℝ) 2 d₁ (by omega) ⟨N, hN⟩
    · exact not_exists_two_layer_max_width_le_one (R := ℝ) 2 1 1 (by omega) (by omega) ⟨N, hN⟩

/-! ## Section 3 (`AC5`): Generic Binary-Operation Networks, Subtraction, Relabeled Cyclic Tables,
Latin Matching Invariant, `S₃`, `ℤ₂ × ℤ₂`, Non-Group `5 × 5` Latin Square, and `3`-Operand ModAdd -/

structure TableReLUNet (R : Type*) (α β γ : Type*) (d : ℕ) where
  U : α → Fin d → R
  V : β → Fin d → R
  W : γ → Fin d → R
  bias : γ → R

def TableReLUNet.score {R : Type*} [Semiring R] [LinearOrder R] {α β γ : Type*} {d : ℕ}
    (N : TableReLUNet R α β γ d) (c : γ) (a : α) (b : β) : R :=
  (∑ k : Fin d, N.W c k * relu (N.U a k + N.V b k)) + N.bias c

def TableReLUNet.IsStrictSolution {R : Type*} [Semiring R] [LinearOrder R]
    {α β γ : Type*} {d : ℕ} (N : TableReLUNet R α β γ d) (op : α → β → γ) : Prop :=
  ∀ (a : α) (b : β) (c : γ), c ≠ op a b → N.score c a b < N.score (op a b) a b

/-- **Bijective Isotopy Width Invariance (`AC5`):** -/
theorem table_isotopy_width_iff {R : Type*} [Semiring R] [LinearOrder R]
    {α β γ α' β' γ' : Type*} (eA : α' ≃ α) (eB : β' ≃ β) (eC : γ ≃ γ')
    (op : α → β → γ) (d : ℕ) :
    (∃ N : TableReLUNet R α' β' γ' d,
      N.IsStrictSolution (fun a' b' => eC (op (eA a') (eB b')))) ↔
    (∃ M : TableReLUNet R α β γ d, M.IsStrictSolution op) := by
  constructor
  · rintro ⟨N, hN⟩
    refine ⟨{ U := fun a => N.U (eA.symm a)
              V := fun b => N.V (eB.symm b)
              W := fun c => N.W (eC c)
              bias := fun c => N.bias (eC c) }, ?_⟩
    intro a b c hne
    have h := hN (eA.symm a) (eB.symm b) (eC c) (by
      simp only [Equiv.apply_symm_apply]
      exact fun eq => hne (eC.injective eq))
    simpa only [TableReLUNet.score, Equiv.apply_symm_apply] using h
  · rintro ⟨M, hM⟩
    refine ⟨{ U := fun a' => M.U (eA a')
              V := fun b' => M.V (eB b')
              W := fun c' => M.W (eC.symm c')
              bias := fun c' => M.bias (eC.symm c') }, ?_⟩
    intro a' b' c' hne
    have h := hM (eA a') (eB b') (eC.symm c') (by
      intro eq
      apply hne
      dsimp only
      rw [← eq, Equiv.apply_symm_apply])
    simpa only [TableReLUNet.score, Equiv.symm_apply_apply] using h

lemma table_modAdd_iff {R : Type*} [Semiring R] [LinearOrder R] (p d : ℕ) :
    (∃ N : TableReLUNet R (ZMod p) (ZMod p) (ZMod p) d, N.IsStrictSolution (· + ·)) ↔
      (∃ M : ModAddNet R p d, M.IsStrictSolution) := by
  constructor
  · rintro ⟨N, hN⟩
    exact ⟨⟨N.U, N.V, N.W, N.bias⟩, hN⟩
  · rintro ⟨M, hM⟩
    exact ⟨⟨M.U, M.V, M.w, M.β⟩, hM⟩

/-- **Modular Subtraction Exact Spectrum (`∀ p ≥ 3`, `d_min = 3`):** -/
theorem modSub_spectrum_ordered_ring
    {R : Type} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d : ℕ) (hp : 3 ≤ p) :
    (∃ N : TableReLUNet R (ZMod p) (ZMod p) (ZMod p) d, N.IsStrictSolution (· - ·)) ↔ 3 ≤ d := by
  have heq : (fun a b : ZMod p => a - b) =
      (fun a b : ZMod p => (Equiv.refl (ZMod p)) ((Equiv.refl (ZMod p) a) + (Equiv.neg (ZMod p) b))) := by
    funext a b; simp [sub_eq_add_neg]
  rw [heq, table_isotopy_width_iff (Equiv.refl _) (Equiv.neg _) (Equiv.refl _) (· + ·) d,
    table_modAdd_iff, min_width_modular_addition_ordered_ring (R := R) p d hp]

/-- **Relabeled Cyclic Table Exact Spectrum (`∀ p ≥ 3`, `d_min = 3`):** -/
theorem relabeled_cyclic_spectrum_ordered_ring
    {R : Type} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d : ℕ) (hp : 3 ≤ p) (πa πb πout : Equiv.Perm (ZMod p)) :
    (∃ N : TableReLUNet R (ZMod p) (ZMod p) (ZMod p) d,
      N.IsStrictSolution (fun a b => πout (πa a + πb b))) ↔ 3 ≤ d := by
  rw [table_isotopy_width_iff πa πb πout (· + ·) d, table_modAdd_iff,
    min_width_modular_addition_ordered_ring (R := R) p d hp]

/-- **Latin Square Matching Sum Invariant (`AC5`):** -/
theorem latin_matching_additive_sum_invariant
    {R : Type*} [AddCommMonoid R] {n : ℕ}
    (f g : Fin n → R) (b₀ : R) (partnerRow : Fin n ≃ Fin n) :
    (∑ a : Fin n, (f a + g (partnerRow a) + b₀)) =
      (∑ a : Fin n, f a) + (∑ b : Fin n, g b) + n • b₀ := by
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  have hg : (∑ a : Fin n, g (partnerRow a)) = ∑ b : Fin n, g b :=
    Finset.sum_equiv partnerRow (fun _ => by simp) (fun _ _ => rfl)
  rw [hg]

/-! ### Non-Abelian Symmetric Group `S₃` (Order `6`): Unconditional `IsLeast = 3` -/

def s3Table : Fin 6 → Fin 6 → Fin 6
  | 0, b => b
  | 1, 0 => 1 | 1, 1 => 2 | 1, 2 => 0 | 1, 3 => 5 | 1, 4 => 3 | 1, 5 => 4
  | 2, 0 => 2 | 2, 1 => 0 | 2, 2 => 1 | 2, 3 => 4 | 2, 4 => 5 | 2, 5 => 3
  | 3, 0 => 3 | 3, 1 => 4 | 3, 2 => 5 | 3, 3 => 0 | 3, 4 => 1 | 3, 5 => 2
  | 4, 0 => 4 | 4, 1 => 5 | 4, 2 => 3 | 4, 3 => 2 | 4, 4 => 0 | 4, 5 => 1
  | 5, 0 => 5 | 5, 1 => 3 | 5, 2 => 4 | 5, 3 => 1 | 5, 4 => 2 | 5, 5 => 0

theorem s3_is_nonabelian_group :
    (∀ a b c : Fin 6, s3Table (s3Table a b) c = s3Table a (s3Table b c)) ∧
    s3Table 1 3 ≠ s3Table 3 1 := by
  decide

def s3EmbedA3 (a : Fin 3) : Fin 6 := ⟨a.val, by omega⟩

lemma s3EmbedA3_hom (a b : Fin 3) :
    s3Table (s3EmbedA3 a) (s3EmbedA3 b) = s3EmbedA3 (a + b) := by
  revert a b; decide

theorem s3_lower_bound_three {d : ℕ}
    (h : ∃ N : TableReLUNet ℝ (Fin 6) (Fin 6) (Fin 6) d, N.IsStrictSolution s3Table) :
    3 ≤ d := by
  rcases h with ⟨N, hN⟩
  refine (RealWidth.spectrum 3 d (by decide)).mp ?_
  refine ⟨fun a => N.U (s3EmbedA3 a), fun b => N.V (s3EmbedA3 b),
          fun c => N.W (s3EmbedA3 c), fun c => N.bias (s3EmbedA3 c), ?_⟩
  intro a b c hne
  have hne6 : s3EmbedA3 c ≠ s3Table (s3EmbedA3 a) (s3EmbedA3 b) := by
    rw [s3EmbedA3_hom]
    intro heq
    apply hne
    have hval : (s3EmbedA3 c).val = (s3EmbedA3 (a + b)).val := congrArg Fin.val heq
    exact Fin.ext hval
  have hw := hN (s3EmbedA3 a) (s3EmbedA3 b) (s3EmbedA3 c) hne6
  rw [s3EmbedA3_hom] at hw
  have hsc : ∀ z : Fin 3,
      RealWidth.score (fun x => N.U (s3EmbedA3 x)) (fun y => N.V (s3EmbedA3 y))
        (fun w => N.W (s3EmbedA3 w)) (fun w => N.bias (s3EmbedA3 w)) a b z =
      N.score (s3EmbedA3 z) (s3EmbedA3 a) (s3EmbedA3 b) := by
    intro z
    unfold RealWidth.score TableReLUNet.score relu
    rw [add_comm (N.bias _), sum_univ_eq_list_finRange]
    congr 1; apply congrArg List.sum; apply List.map_congr_left
    intro i _; rw [max_comm]
  rw [hsc, hsc]
  exact hw

def vec3Int (x y z : ℤ) (k : Fin 3) : ℤ :=
  if k.val = 0 then x else if k.val = 1 then y else z

def s3WidthThreeInt : TableReLUNet ℤ (Fin 6) (Fin 6) (Fin 6) 3 where
  U
    | 0 => vec3Int (-81) 21 146
    | 1 => vec3Int 37 (-179) (-101)
    | 2 => vec3Int 278 117 (-274)
    | 3 => vec3Int (-218) 137 245
    | 4 => vec3Int (-26) (-163) (-27)
    | 5 => vec3Int 207 19 (-136)
  V
    | 0 => vec3Int (-26) (-118) (-110)
    | 1 => vec3Int 240 179 (-245)
    | 2 => vec3Int (-227) (-54) 136
    | 3 => vec3Int (-278) 163 291
    | 4 => vec3Int 61 (-47) (-168)
    | 5 => vec3Int (-174) (-137) 39
  W
    | 0 => vec3Int 22 68 (-8)
    | 1 => vec3Int (-144) 202 (-165)
    | 2 => vec3Int 173 (-258) 138
    | 3 => vec3Int 84 (-36) 52
    | 4 => vec3Int (-512) 231 (-518)
    | 5 => vec3Int 130 (-124) 97
  bias
    | 0 => 6544 | 1 => 9985 | 2 => -13190 | 3 => 2511 | 4 => 12097 | 5 => -3873

set_option maxHeartbeats 800000 in
theorem s3WidthThreeInt_solves : s3WidthThreeInt.IsStrictSolution s3Table := by
  unfold TableReLUNet.IsStrictSolution TableReLUNet.score
  simp only [sum_fin_three_ac]
  decide

/-- **Unconditional Exact Minimum Width `3` for Non-Abelian `S₃` over `ℝ`:** -/
theorem s3_exact_minimum_width_three :
    IsLeast {d : ℕ | ∃ N : TableReLUNet ℝ (Fin 6) (Fin 6) (Fin 6) d,
      N.IsStrictSolution s3Table} 3 := by
  refine ⟨?_, fun d hd => s3_lower_bound_three hd⟩
  let Nreal : TableReLUNet ℝ (Fin 6) (Fin 6) (Fin 6) 3 :=
    { U := fun a k => ↑(s3WidthThreeInt.U a k)
      V := fun b k => ↑(s3WidthThreeInt.V b k)
      W := fun c k => ↑(s3WidthThreeInt.W c k)
      bias := fun c => ↑(s3WidthThreeInt.bias c) }
  refine ⟨Nreal, ?_⟩
  intro a b c hne
  have hcast : ∀ z : Fin 6, Nreal.score z a b = ↑(s3WidthThreeInt.score z a b) := by
    intro z
    simp only [TableReLUNet.score, sum_fin_three_ac, Nreal, relu, Int.cast_add, Int.cast_mul,
      Int.cast_max, Int.cast_zero]
  rw [hcast, hcast, Int.cast_lt]
  exact s3WidthThreeInt_solves a b c hne

/-! ### Noncyclic Klein Four-Group `ℤ₂ × ℤ₂` (Order `4`) and Non-Group `5 × 5` Latin Square `L₅` -/

def klein4Table : Fin 4 → Fin 4 → Fin 4
  | 0, b => b
  | 1, 0 => 1 | 1, 1 => 0 | 1, 2 => 3 | 1, 3 => 2
  | 2, 0 => 2 | 2, 1 => 3 | 2, 2 => 0 | 2, 3 => 1
  | 3, 0 => 3 | 3, 1 => 2 | 3, 2 => 1 | 3, 3 => 0

theorem klein4_noncyclic_exponent_two : ∀ x : Fin 4, klein4Table x x = 0 := by decide

def klein4WidthThreeInt : TableReLUNet ℤ (Fin 4) (Fin 4) (Fin 4) 3 where
  U
    | 0 => vec3Int (-64) (-120) 9
    | 1 => vec3Int 88 (-87) 48
    | 2 => vec3Int (-50) 95 139
    | 3 => vec3Int 81 136 227
  V
    | 0 => vec3Int (-93) 120 110
    | 1 => vec3Int 40 159 198
    | 2 => vec3Int (-89) (-96) (-18)
    | 3 => vec3Int 50 (-63) 21
  W
    | 0 => vec3Int 37 (-190) 59
    | 1 => vec3Int (-56) (-6) 36
    | 2 => vec3Int 125 229 (-159)
    | 3 => vec3Int (-56) 63 (-19)
  bias
    | 0 => -2612 | 1 => -2184 | 2 => 3785 | 3 => 1967

set_option maxHeartbeats 400000 in
theorem klein4WidthThreeInt_solves : klein4WidthThreeInt.IsStrictSolution klein4Table := by
  unfold TableReLUNet.IsStrictSolution TableReLUNet.score
  simp only [sum_fin_three_ac]
  decide

def latin5Table : Fin 5 → Fin 5 → Fin 5
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 2 | 0, 3 => 3 | 0, 4 => 4
  | 1, 0 => 1 | 1, 1 => 0 | 1, 2 => 3 | 1, 3 => 4 | 1, 4 => 2
  | 2, 0 => 2 | 2, 1 => 3 | 2, 2 => 4 | 2, 3 => 0 | 2, 4 => 1
  | 3, 0 => 3 | 3, 1 => 4 | 3, 2 => 1 | 3, 3 => 2 | 3, 4 => 0
  | 4, 0 => 4 | 4, 1 => 2 | 4, 2 => 0 | 4, 3 => 1 | 4, 4 => 3

theorem latin5_is_latin_and_nonassociative :
    (∀ a b₁ b₂ : Fin 5, latin5Table a b₁ = latin5Table a b₂ → b₁ = b₂) ∧
    (∀ b a₁ a₂ : Fin 5, latin5Table a₁ b = latin5Table a₂ b → a₁ = a₂) ∧
    latin5Table (latin5Table 1 2) 3 ≠ latin5Table 1 (latin5Table 2 3) := by
  decide

theorem latin5_not_isotopic_to_zmod5 :
    ¬ ∃ (eA eB : Fin 5 ≃ ZMod 5) (eC : ZMod 5 ≃ Fin 5),
      ∀ a b : Fin 5, latin5Table a b = eC (eA a + eB b) := by
  rintro ⟨eA, eB, eC, hiso⟩
  have h00_11 : eA 0 + eB 0 = eA 1 + eB 1 := eC.injective (by
    rw [← hiso 0 0, ← hiso 1 1]; decide)
  have h01_10 : eA 0 + eB 1 = eA 1 + eB 0 := eC.injective (by
    rw [← hiso 0 1, ← hiso 1 0]; decide)
  let δ : ZMod 5 := eA 1 - eA 0
  have hδ_ne : δ ≠ 0 := sub_ne_zero.mpr (fun e => (by decide : (1 : Fin 5) ≠ 0) (eA.injective e))
  have h2δ : (2 : ZMod 5) * δ = 0 := by
    dsimp [δ]
    calc (2 : ZMod 5) * (eA 1 - eA 0)
        = ((eA 1 + eB 1) - (eA 0 + eB 0)) + ((eA 1 + eB 0) - (eA 0 + eB 1)) := by ring
      _ = 0 := by rw [h00_11, h01_10]; ring
  have hno2 : ∀ x : ZMod 5, x ≠ 0 → (2 : ZMod 5) * x ≠ 0 := by decide
  exact hno2 δ hδ_ne h2δ

def latin5WidthThreeInt : TableReLUNet ℤ (Fin 5) (Fin 5) (Fin 5) 3 where
  U
    | 0 => vec3Int 203 32 266
    | 1 => vec3Int 35 (-181) (-96)
    | 2 => vec3Int 71 (-166) (-12)
    | 3 => vec3Int (-78) 47 (-228)
    | 4 => vec3Int (-133) 228 124
  V
    | 0 => vec3Int 129 (-95) 64
    | 1 => vec3Int (-18) (-95) (-247)
    | 2 => vec3Int 133 166 228
    | 3 => vec3Int (-203) 181 (-116)
    | 4 => vec3Int 61 (-32) 12
  W
    | 0 => vec3Int (-108) (-77) 139
    | 1 => vec3Int 216 158 (-276)
    | 2 => vec3Int 119 120 (-66)
    | 3 => vec3Int 33 49 3
    | 4 => vec3Int (-329) (-355) 351
  bias
    | 0 => 6463 | 1 => -15249 | 2 => -4271 | 3 => 2429 | 4 => 8292

set_option maxHeartbeats 600000 in
theorem latin5WidthThreeInt_solves : latin5WidthThreeInt.IsStrictSolution latin5Table := by
  unfold TableReLUNet.IsStrictSolution TableReLUNet.score
  simp only [sum_fin_three_ac]
  decide

/-! ### `3`-Operand Modular Addition `(a + b + c) mod p` (`AC5`): Lower Bound `3` & Upper Bound `5` -/

structure ThreeOpModAddNet (R : Type*) (p d : ℕ) where
  U : ZMod p → Fin d → R
  V : ZMod p → Fin d → R
  T : ZMod p → Fin d → R
  W : ZMod p → Fin d → R
  β : ZMod p → R

def ThreeOpModAddNet.score {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (N : ThreeOpModAddNet R p d) (y a b c : ZMod p) : R :=
  (∑ k : Fin d, N.W y k * relu (N.U a k + N.V b k + N.T c k)) + N.β y

def ThreeOpModAddNet.IsStrictSolution {R : Type*} [Semiring R] [LinearOrder R] {p d : ℕ}
    (N : ThreeOpModAddNet R p d) : Prop :=
  ∀ a b c y : ZMod p, y ≠ a + b + c → N.score y a b c < N.score (a + b + c) a b c

theorem threeOp_lower_bound_three
    {R : Type} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]
    (p d : ℕ) (hp : 3 ≤ p)
    (h : ∃ N : ThreeOpModAddNet R p d, N.IsStrictSolution) : 3 ≤ d := by
  rcases h with ⟨N, hN⟩
  refine (min_width_modular_addition_ordered_ring (R := R) p d hp).mp ?_
  refine ⟨{ U := N.U, V := fun b k => N.V b k + N.T 0 k, w := N.W, β := N.β }, ?_⟩
  intro a b y hne
  have h0 : a + b + (0 : ZMod p) = a + b := add_zero (a + b)
  have hw := hN a b 0 y (by rw [h0]; exact hne)
  rw [h0] at hw
  simpa only [ModAddNet.score, ThreeOpModAddNet.score, add_assoc] using hw

private lemma sum_fin_five_ac {M : Type*} [AddCommMonoid M] (f : Fin 5 → M) :
    (∑ k : Fin 5, f k) = f 0 + f 1 + f 2 + f 3 + f 4 := by
  have huniv : (Finset.univ : Finset (Fin 5)) = {0, 1, 2, 3, 4} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    change k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4
    omega
  rw [huniv, Finset.sum_insert (by decide), Finset.sum_insert (by decide),
    Finset.sum_insert (by decide), Finset.sum_pair (by decide : (3 : Fin 5) ≠ 4)]
  simp only [← add_assoc]

def threeOpWidthFiveInt (k : ℕ) : ThreeOpModAddNet ℤ (k + 1) 5 :=
  let P : ℤ := (k : ℤ) + 1
  { U := fun a _ => a.val
    V := fun b _ => b.val
    T := fun c i =>
      if i.val = 0 then c.val
      else if i.val = 1 then (c.val : ℤ) - k
      else if i.val = 2 then (c.val : ℤ) - P
      else if i.val = 3 then (c.val : ℤ) + 1 - 2 * P
      else (c.val : ℤ) - 2 * P
    W := fun y i =>
      let yf : ℤ := y.val
      if i.val = 0 then 2 * yf
      else if i.val = 1 then -2 * yf * P
      else if i.val = 2 then 2 * yf * P
      else if i.val = 3 then -2 * yf * P
      else 2 * yf * P
    β := fun y => -((y.val : ℤ) ^ 2) }

theorem threeOpWidthFiveInt_solves (k : ℕ) : (threeOpWidthFiveInt k).IsStrictSolution := by
  have hformula : ∀ y a b c : ZMod (k + 1),
      (threeOpWidthFiveInt k).score y a b c =
        2 * (y.val : ℤ) * ((a + b + c).val : ℤ) - (y.val : ℤ) ^ 2 := by
    intro y a b c
    have ha : a.val < k + 1 := a.isLt
    have hb : b.val < k + 1 := b.isLt
    have hc : c.val < k + 1 := c.isLt
    have habc : (a + b + c).val = (a.val + b.val + c.val) % (k + 1) := by
      change (((a.val + b.val) % (k + 1)) + c.val) % (k + 1) = _
      rw [Nat.mod_add_mod]
    unfold ThreeOpModAddNet.score threeOpWidthFiveInt
    rw [sum_fin_five_ac]
    dsimp only
    change 2 * (y.val : ℤ) * relu ((a.val : ℤ) + b.val + c.val) +
      (-2 * (y.val : ℤ) * ((k : ℤ) + 1)) * relu ((a.val : ℤ) + b.val + ((c.val : ℤ) - k)) +
      (2 * (y.val : ℤ) * ((k : ℤ) + 1)) * relu ((a.val : ℤ) + b.val + ((c.val : ℤ) - ((k : ℤ) + 1))) +
      (-2 * (y.val : ℤ) * ((k : ℤ) + 1)) *
        relu ((a.val : ℤ) + b.val + ((c.val : ℤ) + 1 - 2 * ((k : ℤ) + 1))) +
      (2 * (y.val : ℤ) * ((k : ℤ) + 1)) *
        relu ((a.val : ℤ) + b.val + ((c.val : ℤ) - 2 * ((k : ℤ) + 1))) +
      -((y.val : ℤ) ^ 2) = _
    rw [habc]
    unfold relu
    by_cases h1 : a.val + b.val + c.val < k + 1
    · rw [Nat.mod_eq_of_lt h1,
        max_eq_left (by omega), max_eq_right (by omega), max_eq_right (by omega),
        max_eq_right (by omega), max_eq_right (by omega)]
      push_cast; ring
    · by_cases h2 : a.val + b.val + c.val < 2 * (k + 1)
      · have hmod : (a.val + b.val + c.val) % (k + 1) = a.val + b.val + c.val - (k + 1) := by
          rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
        rw [hmod, Nat.cast_sub (by omega)]
        by_cases heq1 : a.val + b.val + c.val = k + 1
        · have heq1z : (a.val : ℤ) + b.val + c.val = (k : ℤ) + 1 := by exact_mod_cast heq1
          have hc_eq : (c.val : ℤ) = (k : ℤ) + 1 - a.val - b.val := by linarith [heq1z]
          rw [max_eq_left (by omega), max_eq_left (by omega), max_eq_right (by omega),
            max_eq_right (by omega), max_eq_right (by omega)]
          push_cast; rw [hc_eq]; ring
        · rw [max_eq_left (by omega), max_eq_left (by omega), max_eq_left (by omega),
            max_eq_right (by omega), max_eq_right (by omega)]
          push_cast; ring
      · have hmod : (a.val + b.val + c.val) % (k + 1) = a.val + b.val + c.val - 2 * (k + 1) := by
          have hstep1 : (a.val + b.val + c.val) % (k + 1) =
              (a.val + b.val + c.val - (k + 1)) % (k + 1) := Nat.mod_eq_sub_mod (by omega)
          have hstep2 : (a.val + b.val + c.val - (k + 1)) % (k + 1) =
              (a.val + b.val + c.val - (k + 1) - (k + 1)) % (k + 1) := Nat.mod_eq_sub_mod (by omega)
          rw [hstep1, hstep2, Nat.sub_sub, ← Nat.two_mul, Nat.mod_eq_of_lt (by omega)]
        rw [hmod, Nat.cast_sub (by omega)]
        by_cases heq2 : a.val + b.val + c.val = 2 * (k + 1)
        · have heq2z : (a.val : ℤ) + b.val + c.val = 2 * ((k : ℤ) + 1) := by exact_mod_cast heq2
          have hc_eq : (c.val : ℤ) = 2 * ((k : ℤ) + 1) - a.val - b.val := by linarith [heq2z]
          rw [max_eq_left (by omega), max_eq_left (by omega), max_eq_left (by omega),
            max_eq_left (by omega), max_eq_right (by omega)]
          push_cast; rw [hc_eq]; ring
        · rw [max_eq_left (by omega), max_eq_left (by omega), max_eq_left (by omega),
            max_eq_left (by omega), max_eq_left (by omega)]
          push_cast; ring
  intro a b c y hne
  rw [hformula, hformula]
  have hval_ne : (y.val : ℤ) ≠ ((a + b + c).val : ℤ) := by
    intro eq; apply hne; exact Fin.ext (Int.ofNat_inj.mp eq)
  linarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hval_ne)]

theorem exists_threeOp_width_five
    (R : Type*) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R] (k : ℕ) :
    ∃ N : ThreeOpModAddNet R (k + 1) 5, N.IsStrictSolution := by
  let Nlift : ThreeOpModAddNet R (k + 1) 5 :=
    { U := fun a i => ↑((threeOpWidthFiveInt k).U a i)
      V := fun b i => ↑((threeOpWidthFiveInt k).V b i)
      T := fun c i => ↑((threeOpWidthFiveInt k).T c i)
      W := fun y i => ↑((threeOpWidthFiveInt k).W y i)
      β := fun y => ↑((threeOpWidthFiveInt k).β y) }
  refine ⟨Nlift, ?_⟩
  intro a b c y hne
  have hcast : ∀ z : ZMod (k + 1),
      Nlift.score z a b c = ↑((threeOpWidthFiveInt k).score z a b c) := by
    intro z
    simp only [ThreeOpModAddNet.score, sum_fin_five_ac, Nlift, relu, Int.cast_add, Int.cast_mul,
      Int.cast_max, Int.cast_zero]
  rw [hcast, hcast, Int.cast_lt]
  exact threeOpWidthFiveInt_solves k a b c y hne

end PhaseAC5RelatedTasks

#print axioms PhaseAC5RelatedTasks.skip_restrict_divisor
#print axioms PhaseAC5RelatedTasks.skip_multiple_minimum_if_no_one
#print axioms PhaseAC5RelatedTasks.skip_width_one_diagonal_sum_aligned
#print axioms PhaseAC5RelatedTasks.two_layer_second_width_one_collapses
#print axioms PhaseAC5RelatedTasks.not_exists_two_layer_two_one
#print axioms PhaseAC5RelatedTasks.twoLayerTwoOneModTwoInt_solves
#print axioms PhaseAC5RelatedTasks.twoLayerOneTwoModTwoInt_solves
#print axioms PhaseAC5RelatedTasks.exists_two_layer_three_one
#print axioms PhaseAC5RelatedTasks.not_exists_two_layer_one_two
#print axioms PhaseAC5RelatedTasks.two_layer_sum_width_minimum
#print axioms PhaseAC5RelatedTasks.two_layer_sum_width_minimum_mod_two
#print axioms PhaseAC5RelatedTasks.modSub_spectrum_ordered_ring
#print axioms PhaseAC5RelatedTasks.relabeled_cyclic_spectrum_ordered_ring
#print axioms PhaseAC5RelatedTasks.latin_matching_additive_sum_invariant
#print axioms PhaseAC5RelatedTasks.s3_exact_minimum_width_three
#print axioms PhaseAC5RelatedTasks.klein4WidthThreeInt_solves
#print axioms PhaseAC5RelatedTasks.latin5_not_isotopic_to_zmod5
#print axioms PhaseAC5RelatedTasks.latin5WidthThreeInt_solves
#print axioms PhaseAC5RelatedTasks.threeOp_lower_bound_three
#print axioms PhaseAC5RelatedTasks.exists_threeOp_width_five
