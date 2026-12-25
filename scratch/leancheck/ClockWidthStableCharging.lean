import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic

/-!
# Question 3b — Abstract Deterministic Stable-Incidence Charging & Stage-Averaging Lemmas

Machine-checked Lean 4 formalization (`0` unproven holes, `0` custom postulates) of the deterministic
combinatorial core of `Seven_Questions.md` §3b (`Section_3b_Repair.md`, *"Next formalization target:
Prove the stable-incidence charging lemma abstractly for finite sets before attempting schedule
existence. Separate the deterministic combinatorics from the counting argument for good schedules."*):

1. `two_mul_le_two_pow`:
   For every `h ≥ 1`, `2 * h ≤ 2 ^ h` (so `D * 2 ^ h / h ≥ 2 * D`).
2. `monotone_bounded_stable_steps_ge`, `total_stable_incidences_lower_bound`, &
   `exists_transition_more_than_half_stable`:
   If integer multiplicities `mult j i` (`0 ≤ j ≤ 2H - 1`, `i : Fin T`) satisfy `1 ≤ mult 0 i`,
   `mult j i ≤ mult (j + 1) i` for `j < 2H - 1`, and `mult (2H - 1) i ≤ H - 1` (`1 ≤ H`), then
   across the `2H - 1` transitions there are at least `(H + 1) * T` stable incidences, and for
   `1 ≤ T` some transition `j < 2H - 1` has `T < 2 * (stableOffsets mult j).card`.
3. `stable_incidence_charging_bound`:
   Abstract finite-set reciprocal-multiplicity charging lemma: if each stable offset `i ∈ S`
   has `1 ≤ h i` and generates a set `Succ i` of `≥ D * 2 ^ (h i)` successor states `q : Q`,
   each covering `i ∈ I q` with exact multiplicity `(I q).card = h i`, then
   `2 * D * S.card ≤ Fintype.card Q`.
4. `deterministic_multiplicity_width_lower_bound`:
   Combining stage averaging and reciprocal-multiplicity charging yields `D * T ≤ Fintype.card Q`
   for all `T ≥ 0` and `H ≥ 1` (conditional on the schedule hypothesis supplying `Succ` at each
   stable transition). The probabilistic schedule existence lemma and the general joint asymptotic
   formula remain separately tracked as a reviewed hand proof.
-/

open scoped BigOperators

namespace ClockWidthCharging

/-- Key exponential-vs-linear ratio behind `D * 2^h / h ≥ 2 * D` for all `h ≥ 1`. -/
theorem two_mul_le_two_pow (h : Nat) (hh : 1 ≤ h) : 2 * h ≤ 2 ^ h := by
  induction h with
  | zero => omega
  | succ k ih =>
    by_cases hk : k = 0
    · subst hk; decide
    · have hik := ih (by omega)
      calc
        2 * (k + 1) = 2 * k + 2 := by ring
        _ ≤ 2 * k + 2 * k := by omega
        _ = 2 * (2 * k) := by ring
        _ ≤ 2 * 2 ^ k := Nat.mul_le_mul_left 2 hik
        _ = 2 ^ (k + 1) := by rw [Nat.pow_succ, Nat.mul_comm]

/-- Count of stable steps `j ∈ [0, K)` where `f j = f (j + 1)`. -/
def stableStepCount (f : Nat → Nat) (K : Nat) : Nat :=
  ((Finset.range K).filter (fun j => f j = f (j + 1))).card

/-- Count of strict increases `j ∈ [0, K)` where `f j < f (j + 1)`. -/
def strictIncCount (f : Nat → Nat) (K : Nat) : Nat :=
  ((Finset.range K).filter (fun j => f j < f (j + 1))).card

/-- Along `K` monotone steps, every step is either stable or a strict increase, and strict
increases are bounded by `f K - f 0`. -/
theorem monotone_steps_partition_and_bound (f : Nat → Nat) (K : Nat)
    (hmono : ∀ j, j < K → f j ≤ f (j + 1)) :
    stableStepCount f K + strictIncCount f K = K ∧ f 0 + strictIncCount f K ≤ f K := by
  induction K with
  | zero =>
    simp [stableStepCount, strictIncCount]
  | succ k ih =>
    obtain ⟨hsum, hbd⟩ := ih (fun j hj => hmono j (by omega))
    have hk_le : f k ≤ f (k + 1) := hmono k (by omega)
    have h_eq :
        stableStepCount f (k + 1) = stableStepCount f k + (if f k = f (k + 1) then 1 else 0) := by
      unfold stableStepCount
      rw [Finset.range_add_one, Finset.filter_insert]
      split_ifs with he
      · rw [Finset.card_insert_of_notMem (by simp)]
      · rfl
    have h_lt :
        strictIncCount f (k + 1) = strictIncCount f k + (if f k < f (k + 1) then 1 else 0) := by
      unfold strictIncCount
      rw [Finset.range_add_one, Finset.filter_insert]
      split_ifs with hlt
      · rw [Finset.card_insert_of_notMem (by simp)]
      · rfl
    rw [h_eq, h_lt]
    by_cases heq : f k = f (k + 1)
    · have hnotlt : ¬ f k < f (k + 1) := by omega
      rw [if_pos heq, if_neg hnotlt]
      omega
    · have hlt : f k < f (k + 1) := by omega
      rw [if_neg heq, if_pos hlt]
      omega

/-- For a monotone sequence bounded between `1` and `H - 1` across `2H - 1` transitions (`1 ≤ H`),
at least `H + 1` transitions are stable. -/
theorem monotone_bounded_stable_steps_ge (f : Nat → Nat) (H : Nat) (hH : 1 ≤ H)
    (h_pos : 1 ≤ f 0)
    (h_mono : ∀ j, j < 2 * H - 1 → f j ≤ f (j + 1))
    (h_cap : f (2 * H - 1) ≤ H - 1) :
    H + 1 ≤ stableStepCount f (2 * H - 1) := by
  obtain ⟨hsum, hbd⟩ := monotone_steps_partition_and_bound f (2 * H - 1) h_mono
  omega

/-- Set of offsets `i : Fin T` whose multiplicity stays constant across transition `j → j + 1`. -/
def stableOffsets {T : Nat} (mult : Nat → Fin T → Nat) (j : Nat) : Finset (Fin T) :=
  (Finset.univ : Finset (Fin T)).filter (fun i => mult j i = mult (j + 1) i)

/-- Across stages `0 .. 2H - 1`, total stable incidences over `T` offsets is at least `(H + 1) * T`. -/
theorem total_stable_incidences_lower_bound {T : Nat} (mult : Nat → Fin T → Nat) (H : Nat)
    (hH : 1 ≤ H)
    (h_pos : ∀ i : Fin T, 1 ≤ mult 0 i)
    (h_mono : ∀ j, j < 2 * H - 1 → ∀ i : Fin T, mult j i ≤ mult (j + 1) i)
    (h_cap : ∀ i : Fin T, mult (2 * H - 1) i ≤ H - 1) :
    (H + 1) * T ≤ ∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card := by
  have h_double :
      ∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card =
        ∑ i ∈ (Finset.univ : Finset (Fin T)), stableStepCount (fun j => mult j i) (2 * H - 1) := by
    calc
      ∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card
          = ∑ j ∈ Finset.range (2 * H - 1),
              ∑ i ∈ (Finset.univ : Finset (Fin T)),
                (if mult j i = mult (j + 1) i then (1 : Nat) else 0) := by
              refine Finset.sum_congr rfl ?_
              intro j _
              simp [stableOffsets]
      _ = ∑ i ∈ (Finset.univ : Finset (Fin T)),
            ∑ j ∈ Finset.range (2 * H - 1),
              (if mult j i = mult (j + 1) i then (1 : Nat) else 0) := Finset.sum_comm
      _ = ∑ i ∈ (Finset.univ : Finset (Fin T)),
            stableStepCount (fun j => mult j i) (2 * H - 1) := by
              refine Finset.sum_congr rfl ?_
              intro i _
              simp [stableStepCount]
  rw [h_double]
  calc
    (H + 1) * T
        = ∑ _i ∈ (Finset.univ : Finset (Fin T)), (H + 1) := by
            simp [Nat.mul_comm]
    _ ≤ ∑ i ∈ (Finset.univ : Finset (Fin T)),
          stableStepCount (fun j => mult j i) (2 * H - 1) := by
            refine Finset.sum_le_sum ?_
            intro i _
            exact monotone_bounded_stable_steps_ge
              (fun j => mult j i) H hH (h_pos i) (fun j hj => h_mono j hj i) (h_cap i)

/-- Averaging / pigeonhole corollary: for `1 ≤ T` and `1 ≤ H`, some transition `j < 2H - 1`
has strictly more than `T / 2` stable offsets (`T < 2 * (stableOffsets mult j).card`). -/
theorem exists_transition_more_than_half_stable {T : Nat} (mult : Nat → Fin T → Nat) (H : Nat)
    (hT : 1 ≤ T) (hH : 1 ≤ H)
    (h_pos : ∀ i : Fin T, 1 ≤ mult 0 i)
    (h_mono : ∀ j, j < 2 * H - 1 → ∀ i : Fin T, mult j i ≤ mult (j + 1) i)
    (h_cap : ∀ i : Fin T, mult (2 * H - 1) i ≤ H - 1) :
    ∃ j, j < 2 * H - 1 ∧ T < 2 * (stableOffsets mult j).card := by
  by_contra h_none
  have h_ub_pt : ∀ j, j < 2 * H - 1 → 2 * (stableOffsets mult j).card ≤ T :=
    fun j hj => Nat.le_of_not_lt (fun h => h_none ⟨j, hj, h⟩)
  have h_tot := total_stable_incidences_lower_bound mult H hH h_pos h_mono h_cap
  have h_ub :
      2 * (∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card) ≤ (2 * H - 1) * T := by
    calc
      2 * (∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card)
          = ∑ j ∈ Finset.range (2 * H - 1), 2 * (stableOffsets mult j).card := by
              rw [Finset.mul_sum]
      _ ≤ ∑ _j ∈ Finset.range (2 * H - 1), T := by
              refine Finset.sum_le_sum ?_
              intro j hj
              exact h_ub_pt j (Finset.mem_range.mp hj)
      _ = (2 * H - 1) * T := by simp
  have h_lb : 2 * ((H + 1) * T) ≤ 2 * (∑ j ∈ Finset.range (2 * H - 1), (stableOffsets mult j).card) :=
    Nat.mul_le_mul_left 2 h_tot
  have h_comb : 2 * ((H + 1) * T) ≤ (2 * H - 1) * T := le_trans h_lb h_ub
  have h_strict : (2 * H - 1) * T < 2 * ((H + 1) * T) := by
    have h1 : 2 * H - 1 < 2 * (H + 1) := by omega
    calc
      (2 * H - 1) * T < (2 * (H + 1)) * T := Nat.mul_lt_mul_of_pos_right h1 (by omega)
      _ = 2 * ((H + 1) * T) := by ring
  omega

/-- Abstract finite-set reciprocal-multiplicity charging lemma (`Section_3b_Repair.md`):
each stable offset `i ∈ S` sends `1 / h i` to each of its `≥ D * 2^(h i)` successor states `q ∈ Succ i`,
and each successor state `q : Q` receives at most `1` unit total because every offset charging `q`
belongs to `I q` and satisfies `(I q).card = h i`. -/
theorem stable_incidence_charging_bound {Q Off : Type} [Fintype Q] [DecidableEq Q] [DecidableEq Off]
    (D : Nat) (I : Q → Finset Off) (S : Finset Off) (h : Off → Nat) (Succ : Off → Finset Q)
    (h_pos : ∀ i ∈ S, 1 ≤ h i)
    (h_succ_card : ∀ i ∈ S, D * 2 ^ (h i) ≤ (Succ i).card)
    (h_cover : ∀ i ∈ S, ∀ q ∈ Succ i, i ∈ I q)
    (h_exact_mult : ∀ i ∈ S, ∀ q ∈ Succ i, (I q).card = h i) :
    2 * D * S.card ≤ Fintype.card Q := by
  let charge : Off → Q → ℚ := fun i q => if q ∈ Succ i then ((h i : ℚ))⁻¹ else 0
  have h_row_lb : ∀ i ∈ S, (2 * D : ℚ) ≤ ∑ q ∈ (Finset.univ : Finset Q), charge i q := by
    intro i hi
    have h_sum_q :
        ∑ q ∈ (Finset.univ : Finset Q), charge i q = ((Succ i).card : ℚ) * ((h i : ℚ))⁻¹ := by
      simp [charge]
    rw [h_sum_q]
    have h_hi_pos_nat : 1 ≤ h i := h_pos i hi
    have h_hi_ne : (h i : ℚ) ≠ 0 := by exact_mod_cast (show h i ≠ 0 by omega)
    have h_hi_inv_nn : (0 : ℚ) ≤ ((h i : ℚ))⁻¹ := by
      have h_nn : (0 : ℚ) ≤ (h i : ℚ) := by exact_mod_cast (Nat.zero_le (h i))
      exact inv_nonneg.mpr h_nn
    have h_nat_ineq : 2 * D * h i ≤ (Succ i).card := by
      calc
        2 * D * h i = D * (2 * h i) := by ring
        _ ≤ D * 2 ^ (h i) := Nat.mul_le_mul_left D (two_mul_le_two_pow (h i) h_hi_pos_nat)
        _ ≤ (Succ i).card := h_succ_card i hi
    have h_rat_ineq : ((2 * D : ℚ) * (h i : ℚ)) ≤ ((Succ i).card : ℚ) := by
      exact_mod_cast h_nat_ineq
    calc
      (2 * D : ℚ) = ((2 * D : ℚ) * (h i : ℚ)) * ((h i : ℚ))⁻¹ := by
          rw [mul_assoc, mul_inv_cancel₀ h_hi_ne, mul_one]
      _ ≤ ((Succ i).card : ℚ) * ((h i : ℚ))⁻¹ :=
          mul_le_mul_of_nonneg_right h_rat_ineq h_hi_inv_nn
  have h_col_ub : ∀ q : Q, ∑ i ∈ S, charge i q ≤ (1 : ℚ) := by
    intro q
    let Aq : Finset Off := S.filter (fun i => q ∈ Succ i)
    have h_sum_i : ∑ i ∈ S, charge i q = ∑ i ∈ Aq, ((h i : ℚ))⁻¹ := by
      dsimp [charge, Aq]
      rw [← Finset.sum_filter]
    rw [h_sum_i]
    by_cases hAq : Aq.Nonempty
    · obtain ⟨i₀, hi₀⟩ := hAq
      have hi₀S : i₀ ∈ S := (Finset.mem_filter.mp hi₀).1
      have hq₀ : q ∈ Succ i₀ := (Finset.mem_filter.mp hi₀).2
      have h_Iq_pos : 1 ≤ (I q).card := by
        rw [h_exact_mult i₀ hi₀S q hq₀]
        exact h_pos i₀ hi₀S
      have h_Iq_ne : ((I q).card : ℚ) ≠ 0 := by
        exact_mod_cast (show (I q).card ≠ 0 by omega)
      have h_Iq_inv_nn : (0 : ℚ) ≤ (((I q).card : ℚ))⁻¹ := by
        have h_nn : (0 : ℚ) ≤ ((I q).card : ℚ) := by exact_mod_cast (Nat.zero_le (I q).card)
        exact inv_nonneg.mpr h_nn
      have h_sub : Aq ⊆ I q := by
        intro i hi
        exact h_cover i (Finset.mem_filter.mp hi).1 q (Finset.mem_filter.mp hi).2
      have h_card_le : (Aq.card : ℚ) ≤ ((I q).card : ℚ) := by
        exact_mod_cast (Finset.card_le_card h_sub)
      have h_const :
          ∑ i ∈ Aq, ((h i : ℚ))⁻¹ = (Aq.card : ℚ) * (((I q).card : ℚ))⁻¹ := by
        calc
          ∑ i ∈ Aq, ((h i : ℚ))⁻¹
              = ∑ _i ∈ Aq, (((I q).card : ℚ))⁻¹ := by
                  refine Finset.sum_congr rfl ?_
                  intro i hi
                  have hiS := (Finset.mem_filter.mp hi).1
                  have hqi := (Finset.mem_filter.mp hi).2
                  rw [← h_exact_mult i hiS q hqi]
          _ = (Aq.card : ℚ) * (((I q).card : ℚ))⁻¹ := by simp
      rw [h_const]
      calc
        (Aq.card : ℚ) * (((I q).card : ℚ))⁻¹
            ≤ ((I q).card : ℚ) * (((I q).card : ℚ))⁻¹ :=
                mul_le_mul_of_nonneg_right h_card_le h_Iq_inv_nn
        _ = (1 : ℚ) := mul_inv_cancel₀ h_Iq_ne
    · rw [Finset.not_nonempty_iff_eq_empty] at hAq
      rw [hAq]
      simp
  have h_total_rat : ((2 * D * S.card : Nat) : ℚ) ≤ (Fintype.card Q : ℚ) := by
    calc
      ((2 * D * S.card : Nat) : ℚ)
          = ∑ _i ∈ S, (2 * D : ℚ) := by
              simp
              ring
      _ ≤ ∑ i ∈ S, ∑ q ∈ (Finset.univ : Finset Q), charge i q :=
              Finset.sum_le_sum h_row_lb
      _ = ∑ q ∈ (Finset.univ : Finset Q), ∑ i ∈ S, charge i q := Finset.sum_comm
      _ ≤ ∑ _q ∈ (Finset.univ : Finset Q), (1 : ℚ) :=
              Finset.sum_le_sum (fun q _ => h_col_ub q)
      _ = (Fintype.card Q : ℚ) := by simp
  exact_mod_cast h_total_rat

/-- Full deterministic §3b stage-to-state-count implication (`D * T ≤ Fintype.card Q`), cleanly
isolating the deterministic combinatorics from probabilistic schedule existence. -/
theorem deterministic_multiplicity_width_lower_bound {Q : Type} [Fintype Q] [DecidableEq Q]
    (D T H : Nat) (hH : 1 ≤ H)
    (mult : Nat → Fin T → Nat)
    (h_pos : ∀ i : Fin T, 1 ≤ mult 0 i)
    (h_mono : ∀ j, j < 2 * H - 1 → ∀ i : Fin T, mult j i ≤ mult (j + 1) i)
    (h_cap : ∀ i : Fin T, mult (2 * H - 1) i ≤ H - 1)
    (I_stage : Nat → Q → Finset (Fin T))
    (Succ_stage : Nat → Fin T → Finset Q)
    (h_stage_succ : ∀ j, j < 2 * H - 1 →
      (∀ i ∈ stableOffsets mult j, D * 2 ^ (mult j i) ≤ (Succ_stage j i).card) ∧
      (∀ i ∈ stableOffsets mult j, ∀ q ∈ Succ_stage j i, i ∈ I_stage (j + 1) q) ∧
      (∀ i ∈ stableOffsets mult j, ∀ q ∈ Succ_stage j i, (I_stage (j + 1) q).card = mult j i)) :
    D * T ≤ Fintype.card Q := by
  by_cases hT0 : T = 0
  · subst hT0; simp
  · have hT1 : 1 ≤ T := by omega
    obtain ⟨j, hj, h_half⟩ :=
      exists_transition_more_than_half_stable mult H hT1 hH h_pos h_mono h_cap
    obtain ⟨h_sc, h_cov, h_ex⟩ := h_stage_succ j hj
    have h_pos_j : ∀ i ∈ stableOffsets mult j, 1 ≤ mult j i := by
      intro i hi_mem
      have h_le_j : ∀ m, m ≤ j → mult 0 i ≤ mult m i := by
        intro m hm
        induction m with
        | zero => exact le_rfl
        | succ k ih =>
          exact le_trans (ih (by omega)) (h_mono k (by omega) i)
      exact le_trans (h_pos i) (h_le_j j le_rfl)
    have h_charge :=
      stable_incidence_charging_bound D (I_stage (j + 1)) (stableOffsets mult j)
        (fun i => mult j i) (Succ_stage j) h_pos_j h_sc h_cov h_ex
    have h_dt : D * T ≤ 2 * D * (stableOffsets mult j).card := by
      calc
        D * T ≤ D * (2 * (stableOffsets mult j).card) :=
          Nat.mul_le_mul_left D (Nat.le_of_lt h_half)
        _ = 2 * D * (stableOffsets mult j).card := by ring
    exact le_trans h_dt h_charge

#print axioms two_mul_le_two_pow
#print axioms total_stable_incidences_lower_bound
#print axioms exists_transition_more_than_half_stable
#print axioms stable_incidence_charging_bound
#print axioms deterministic_multiplicity_width_lower_bound

end ClockWidthCharging
