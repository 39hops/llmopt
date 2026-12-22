import Mathlib.Data.Real.Basic
import FiniteWidth

/-!
# Exact ReLU width over Mathlib's real numbers

All vectors are finite. Addition on Fin p is modular addition. The two
tables in the main statement are independent and every win is strict.
-/
noncomputable section
namespace RealWidth

variable {p d : ℕ}

/-- Direct specialization of the generic lower and upper bounds. -/
theorem minimum (p : ℕ) (hp : 3 ≤ p) :
    (∃ M : Universal.Model p ℝ, M.CorrectAt 3) ∧
    ∀ (M : Universal.Model p ℝ) (d : ℕ), M.CorrectAt d → 3 ≤ d :=
  Universal.universal_width p hp ℝ

/-- Direct specialization with finite vectors of exactly d components. -/
theorem finite (p d : ℕ) (hp : 3 ≤ p) :
    (∃ P : FiniteWidth.Params p d ℝ, P.wins) ↔ 3 ≤ d :=
  FiniteWidth.spectrum p d hp ℝ

/-- An affine readout of the coordinatewise ReLU. -/
def score (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) (a b c : Fin p) : ℝ :=
  β c + ((List.finRange d).map fun i =>
    W c i * max 0 (U a i + V b i)).sum

def wins (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) : Prop :=
  ∀ a b c : Fin p, c ≠ a+b →
    score U V W β a b c < score U V W β a b (a+b)

private theorem accumulate (l : List (Fin d)) (f : Fin d → ℝ) (x : ℝ) :
    l.foldl (fun s i => s + f i) x = x + (l.map f).sum := by
  induction l generalizing x with
  | nil => simp
  | cons i l ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, add_assoc]

private theorem hinge (x : ℝ) : (if 0 ≤ x then x else 0) = max 0 x := by
  by_cases h : 0 ≤ x
  · exact (if_pos h).trans (max_eq_right h).symm
  · exact (if_neg h).trans (max_eq_left (le_of_not_ge h)).symm

theorem score_eq (P : FiniteWidth.Params p d ℝ) (a b c : Fin p) :
    P.score a b c = score P.U P.V P.W P.β a b c := by
  unfold FiniteWidth.Params.score score
  simp only [hinge]
  exact accumulate _ (fun i => P.W c i * max 0 (P.U a i + P.V b i)) _

theorem wins_iff (P : FiniteWidth.Params p d ℝ) :
    P.wins ↔ wins P.U P.V P.W P.β := by
  unfold FiniteWidth.Params.wins wins
  simp only [score_eq]

/-- Full result stated without using the generic model in its type. -/
theorem spectrum (p d : ℕ) (hp : 3 ≤ p) :
    (∃ (U V W : Fin p → Fin d → ℝ) (β : Fin p → ℝ), wins U V W β) ↔ 3 ≤ d := by
  constructor
  · rintro ⟨U,V,W,β,h⟩
    exact (finite p d hp).mp ⟨⟨U,V,W,β⟩,(wins_iff ⟨U,V,W,β⟩).mpr h⟩
  · intro h
    obtain ⟨P,ok⟩ := (finite p d hp).mpr h
    exact ⟨P.U,P.V,P.W,P.β,(wins_iff P).mp ok⟩

/-- Even with one common table E, allowing a shared hidden bias h,
the same widths suffice. The bias is folded into the first operand. -/
theorem shared_spectrum (p d : ℕ) (hp : 3 ≤ p) :
    (∃ (E W : Fin p → Fin d → ℝ) (h : Fin d → ℝ) (β : Fin p → ℝ),
      wins (fun a i => E a i + h i) E W β) ↔ 3 ≤ d := by
  constructor
  · rintro ⟨E,W,h,β,ok⟩
    exact (spectrum p d hp).mp ⟨_,E,W,β,ok⟩
  · intro hd
    let M := Universal.solution p ℝ
    let P := FiniteWidth.takeUnits (FiniteWidth.pad M) d
    have good : P.wins := by
      intro a b c ne
      unfold P
      rw [FiniteWidth.score_take, FiniteWidth.score_take,
        FiniteWidth.score_pad M _ _ _ d hd, FiniteWidth.score_pad M _ _ _ d hd]
      exact Universal.upper_bound p a b c (Ne.symm ne)
    exact ⟨P.V,P.W,(fun i => M.h i.val),P.β,(wins_iff P).mp good⟩

end RealWidth

#print RealWidth.score
#print RealWidth.wins
#check RealWidth.spectrum
#check RealWidth.shared_spectrum
#print axioms RealWidth.minimum
#print axioms RealWidth.finite
#print axioms RealWidth.score_eq
#print axioms RealWidth.spectrum
#print axioms RealWidth.shared_spectrum
