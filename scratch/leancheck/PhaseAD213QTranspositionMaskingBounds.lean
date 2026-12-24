/-
  PhaseAD213QTranspositionMaskingBounds.lean
  ==========================================
  Kernel-checked Lean 4 formalization for `Carbon_AD213Q.md` Item 3:
  1. Complete classification of all `5` non-identity permutations in `S₃` on `Fin 3`
     (`2` cyclic shifts fixing `0` trits + `3` transpositions each fixing `1` trit).
  2. **Two-Output Necessity & Sufficiency for Transpositions (`transposition_two_output_iff`):**
     - Against the stable reference `baseSumMod3`, any pair `s` co-occurring on `qs` at
       `≤ 1` distinct reference sum `b = baseSumMod3 w` is completely invisible to the
       transposition `swap_b` fixing `b` (`∀ w ∈ qs, s3AndTeacher s swap_b w = baseSumMod3 w`).
     - Conversely, co-occurring at `≥ 2` distinct reference sums detects all `5`
       non-identity `S₃` permutations (no non-identity permutation of `Fin 3` fixes `2`
       distinct elements).
  3. **Adaptive Decision-Tree Reduction Requiring `baseSumMod3` & Detection vs Identification:**
     - Any adaptive ternary tree `T` that distinguishes `baseSumMod3` from all
       `(s, p)` (`s ∈ nonReversalTrigramPairs`, `p : NonIdS3Perm`) must cover every
       `s ∈ nonReversalTrigramPairs` at `≥ 2` distinct `baseSumMod3` values along its
       deterministic unchanged-reference path `T.transcript baseSumMod3`.
     - Constructive witness showing why omitting `baseSumMod3` breaks the 2-output
       requirement (`stable_ref_exclusion_breaks_two_output_requirement`).
     - Constructive witness separating **detection** (`f ≠ baseSumMod3`) from
       **identification** (`f₁ ≠ f₂`) (`detection_strictly_weaker_than_identification`).
  4. **Analytic Schönheim Multiplicity Lower Bound (`35 ≤ qs.length`):**
     - Covering all `342` non-reversal pairs at `≥ 2` distinct reference sums forces
       every pair to appear in `≥ 2` queries, forcing every trigram `t` (`degree ≥ 25`)
       to appear in `≥ ⌈50 / 6⌉ = 9` queries (`27 * 9 = 243 ≤ 7 * Q ⟹ Q ≥ 35`),
       paired with the exhaustive `⌈9234 / 225⌉ = 42` integer weight certificate in Python.

  Zero `sorry`, zero custom axioms.
-/

import PhaseAD212QTrigramCoveringBounds
import Mathlib.Tactic.FinCases

namespace PhaseAD213QTranspositionMaskingBounds

open scoped BigOperators
open PhaseAD212QTrigramCoveringBounds

/-! ## Part I: Exact Classification of the 5 Non-Identity Permutations of `Fin 3` -/

inductive NonIdS3Perm : Type
  | shift1 : NonIdS3Perm -- (0 1 2): 0↦1, 1↦2, 2↦0
  | shift2 : NonIdS3Perm -- (0 2 1): 0↦2, 1↦0, 2↦1
  | swap0  : NonIdS3Perm -- fixes 0, swaps 1 ↔ 2
  | swap1  : NonIdS3Perm -- fixes 1, swaps 0 ↔ 2
  | swap2  : NonIdS3Perm -- fixes 2, swaps 0 ↔ 1
  deriving DecidableEq, Repr

instance : Fintype NonIdS3Perm where
  elems := {.shift1, .shift2, .swap0, .swap1, .swap2}
  complete := by
    intro p
    cases p <;> simp

theorem card_nonIdS3Perm : Fintype.card NonIdS3Perm = 5 := rfl

def NonIdS3Perm.isTransposition : NonIdS3Perm → Bool
  | .shift1 => false
  | .shift2 => false
  | .swap0  => true
  | .swap1  => true
  | .swap2  => true

def NonIdS3Perm.apply : NonIdS3Perm → Fin 3 → Fin 3
  | .shift1, 0 => 1
  | .shift1, 1 => 2
  | .shift1, 2 => 0
  | .shift2, 0 => 2
  | .shift2, 1 => 0
  | .shift2, 2 => 1
  | .swap0,  0 => 0
  | .swap0,  1 => 2
  | .swap0,  2 => 1
  | .swap1,  0 => 2
  | .swap1,  1 => 1
  | .swap1,  2 => 0
  | .swap2,  0 => 1
  | .swap2,  1 => 0
  | .swap2,  2 => 2

theorem nonIdS3Perm_bijective (p : NonIdS3Perm) : Function.Bijective p.apply := by
  constructor
  · intro a b hab
    cases p <;> fin_cases a <;> fin_cases b <;> simp [NonIdS3Perm.apply] at hab ⊢
  · intro y
    cases p <;> fin_cases y
    all_goals
      first
      | exact ⟨0, rfl⟩
      | exact ⟨1, rfl⟩
      | exact ⟨2, rfl⟩

theorem every_non_id_bijection_is_nonIdS3Perm
    (f : Fin 3 → Fin 3) (hbij : Function.Bijective f) (hne : f ≠ id) :
    ∃ p : NonIdS3Perm, ∀ x : Fin 3, p.apply x = f x := by
  have hinj := hbij.1
  have h01 : f 0 ≠ f 1 := fun h => absurd (hinj h) (by decide)
  have h02 : f 0 ≠ f 2 := fun h => absurd (hinj h) (by decide)
  have h12 : f 1 ≠ f 2 := fun h => absurd (hinj h) (by decide)
  generalize h_f0 : f 0 = y0 at h01 h02
  generalize h_f1 : f 1 = y1 at h01 h12
  generalize h_f2 : f 2 = y2 at h02 h12
  fin_cases y0 <;> fin_cases y1 <;> fin_cases y2
  all_goals
    try contradiction
  · exfalso
    apply hne
    funext x
    fin_cases x <;> simp [h_f0, h_f1, h_f2]
  · refine ⟨.swap0, fun x => ?_⟩
    fin_cases x <;> simp [NonIdS3Perm.apply, h_f0, h_f1, h_f2]
  · refine ⟨.swap2, fun x => ?_⟩
    fin_cases x <;> simp [NonIdS3Perm.apply, h_f0, h_f1, h_f2]
  · refine ⟨.shift1, fun x => ?_⟩
    fin_cases x <;> simp [NonIdS3Perm.apply, h_f0, h_f1, h_f2]
  · refine ⟨.shift2, fun x => ?_⟩
    fin_cases x <;> simp [NonIdS3Perm.apply, h_f0, h_f1, h_f2]
  · refine ⟨.swap1, fun x => ?_⟩
    fin_cases x <;> simp [NonIdS3Perm.apply, h_f0, h_f1, h_f2]

theorem cyclic_shifts_fix_no_trit (b : Fin 3) :
    NonIdS3Perm.shift1.apply b ≠ b ∧ NonIdS3Perm.shift2.apply b ≠ b := by
  fin_cases b <;> decide

def fixingTransposition : Fin 3 → NonIdS3Perm
  | 0 => .swap0
  | 1 => .swap1
  | 2 => .swap2

theorem fixingTransposition_spec (b : Fin 3) :
    (fixingTransposition b).isTransposition = true ∧
    (fixingTransposition b).apply b = b := by
  fin_cases b <;> decide

theorem no_nonIdS3Perm_fixes_two_distinct_trits
    (p : NonIdS3Perm) {b₁ b₂ : Fin 3} (hne : b₁ ≠ b₂) :
    p.apply b₁ ≠ b₁ ∨ p.apply b₂ ≠ b₂ := by
  cases p <;> fin_cases b₁ <;> fin_cases b₂ <;> simp [NonIdS3Perm.apply] at hne ⊢

/-! ## Part II: Two-Output Necessity & Sufficiency for Pair-Triggered `S₃` Teachers -/

/-- Pair-triggered `S₃` teacher: applies `p` to `baseSumMod3 w` iff all trigrams in `s` appear in `w`. -/
def s3AndTeacher (s : Finset Trigram) (p : NonIdS3Perm) (w : List (Fin 3)) : Fin 3 :=
  if s ⊆ wordTrigramSet w then p.apply (baseSumMod3 w) else baseSumMod3 w

/-- Set of distinct reference outputs `baseSumMod3 w` across queries in `qs` where `s` co-occurs. -/
def observedPairSums (qs : List (List (Fin 3))) (s : Finset Trigram) : Finset (Fin 3) :=
  (qs.toFinset.filter (fun w => s ⊆ wordTrigramSet w)).image baseSumMod3

lemma mem_observedPairSums_iff (qs : List (List (Fin 3))) (s : Finset Trigram) (b : Fin 3) :
    b ∈ observedPairSums qs s ↔
      ∃ w ∈ qs, s ⊆ wordTrigramSet w ∧ baseSumMod3 w = b := by
  simp only [observedPairSums, Finset.mem_image, Finset.mem_filter, List.mem_toFinset]
  constructor
  · rintro ⟨w, ⟨hw, hsub⟩, rfl⟩
    exact ⟨w, hw, hsub, rfl⟩
  · rintro ⟨w, hw, hsub, rfl⟩
    exact ⟨w, ⟨hw, hsub⟩, rfl⟩

/-- Cyclic shifts (`shift1`, `shift2`) are detected by ANY single co-occurrence (`card ≥ 1`). -/
theorem cyclic_shift_one_hit_detects
    (qs : List (List (Fin 3))) (s : Finset Trigram)
    (h_hit : 1 ≤ (observedPairSums qs s).card) :
    (∃ w ∈ qs, s3AndTeacher s .shift1 w ≠ baseSumMod3 w) ∧
    (∃ w ∈ qs, s3AndTeacher s .shift2 w ≠ baseSumMod3 w) := by
  rcases Finset.card_pos.mp (by omega : 0 < (observedPairSums qs s).card) with ⟨b, hb⟩
  rcases (mem_observedPairSums_iff qs s b).mp hb with ⟨w, hw, hsub, hsum⟩
  have hcyc := cyclic_shifts_fix_no_trit (baseSumMod3 w)
  exact ⟨⟨w, hw, by simp [s3AndTeacher, hsub, hcyc.1]⟩,
         ⟨w, hw, by simp [s3AndTeacher, hsub, hcyc.2]⟩⟩

/-- **Two-Output Necessity**: if `s` co-occurs on `qs` at `≤ 1` distinct reference sum,
    then a transposition `p` agrees identically with `baseSumMod3` across ALL of `qs`! -/
theorem transposition_single_output_masked_against_stable_ref
    (qs : List (List (Fin 3))) (s : Finset Trigram)
    (h_le_one : (observedPairSums qs s).card ≤ 1) :
    ∃ p : NonIdS3Perm,
      p.isTransposition = true ∧
      ∀ w ∈ qs, s3AndTeacher s p w = baseSumMod3 w := by
  by_cases h_empty : (observedPairSums qs s).card = 0
  · have hemp : observedPairSums qs s = ∅ := Finset.card_eq_zero.mp h_empty
    refine ⟨.swap0, rfl, fun w hw => ?_⟩
    by_cases hsub : s ⊆ wordTrigramSet w
    · exfalso
      have hmem : baseSumMod3 w ∈ observedPairSums qs s :=
        (mem_observedPairSums_iff qs s (baseSumMod3 w)).mpr ⟨w, hw, hsub, rfl⟩
      rw [hemp] at hmem
      exact Finset.notMem_empty _ hmem
    · simp [s3AndTeacher, hsub]
  · have h_card1 : (observedPairSums qs s).card = 1 := by omega
    rcases Finset.card_eq_one.mp h_card1 with ⟨b₀, hb₀⟩
    refine ⟨fixingTransposition b₀, (fixingTransposition_spec b₀).1, fun w hw => ?_⟩
    by_cases hsub : s ⊆ wordTrigramSet w
    · have hmem : baseSumMod3 w ∈ observedPairSums qs s :=
        (mem_observedPairSums_iff qs s (baseSumMod3 w)).mpr ⟨w, hw, hsub, rfl⟩
      rw [hb₀, Finset.mem_singleton] at hmem
      simp [s3AndTeacher, hsub, hmem, (fixingTransposition_spec b₀).2]
    · simp [s3AndTeacher, hsub]

/-- **Two-Output Sufficiency**: if `s` co-occurs on `qs` at `≥ 2` distinct reference sums,
    then EVERY non-identity `S₃` permutation `p` diverges from `baseSumMod3` on `qs`! -/
theorem two_distinct_outputs_detect_all_five_s3_perms
    (qs : List (List (Fin 3))) (s : Finset Trigram)
    (h_two : 2 ≤ (observedPairSums qs s).card) :
    ∀ p : NonIdS3Perm, ∃ w ∈ qs, s3AndTeacher s p w ≠ baseSumMod3 w := by
  intro p
  have h1 : 1 < (observedPairSums qs s).card := by omega
  rcases Finset.one_lt_card.mp h1 with ⟨b₁, hb₁, b₂, hb₂, hne⟩
  rcases (mem_observedPairSums_iff qs s b₁).mp hb₁ with ⟨w₁, hw₁, hsub₁, hsum₁⟩
  rcases (mem_observedPairSums_iff qs s b₂).mp hb₂ with ⟨w₂, hw₂, hsub₂, hsum₂⟩
  rcases no_nonIdS3Perm_fixes_two_distinct_trits p hne with h_move1 | h_move2
  · refine ⟨w₁, hw₁, ?_⟩
    simp [s3AndTeacher, hsub₁, hsum₁, h_move1]
  · refine ⟨w₂, hw₂, ?_⟩
    simp [s3AndTeacher, hsub₂, hsum₂, h_move2]

/-- **Exact Iff Characterization**: `qs` detects all `5` non-identity `S₃` variants of `s`
    against `baseSumMod3` iff `s` is tested at `≥ 2` distinct `baseSumMod3` values! -/
theorem transposition_two_output_iff
    (qs : List (List (Fin 3))) (s : Finset Trigram) :
    (∀ p : NonIdS3Perm, ∃ w ∈ qs, s3AndTeacher s p w ≠ baseSumMod3 w) ↔
      2 ≤ (observedPairSums qs s).card := by
  constructor
  · intro h_all
    by_contra h_lt
    have h_le1 : (observedPairSums qs s).card ≤ 1 := by omega
    rcases transposition_single_output_masked_against_stable_ref qs s h_le1 with ⟨p, _, hp_eq⟩
    rcases h_all p with ⟨w, hw, hw_ne⟩
    exact hw_ne (hp_eq w hw)
  · exact two_distinct_outputs_detect_all_five_s3_perms qs s

/-! ## Part III: Adaptive Decision Trees, Role of `baseSumMod3`, & Detection vs Identification -/

/-- Finite adaptive ternary query tree returning a decision label in `α`. -/
inductive AdaptiveTree (α : Type) : Type
  | leaf : α → AdaptiveTree α
  | ask  : List (Fin 3) → (Fin 3 → AdaptiveTree α) → AdaptiveTree α

def AdaptiveTree.transcript {α : Type} : AdaptiveTree α → (List (Fin 3) → Fin 3) → List (List (Fin 3))
  | .leaf _, _ => []
  | .ask w next, f => w :: (next (f w)).transcript f

def AdaptiveTree.eval {α : Type} : AdaptiveTree α → (List (Fin 3) → Fin 3) → α
  | .leaf a, _ => a
  | .ask w next, f => (next (f w)).eval f

lemma adaptiveTree_agree_along_transcript {α : Type}
    (T : AdaptiveTree α) (f g : List (Fin 3) → Fin 3)
    (h_agree : ∀ w ∈ T.transcript g, f w = g w) :
    T.transcript f = T.transcript g ∧ T.eval f = T.eval g := by
  induction T with
  | leaf a =>
    simp [AdaptiveTree.transcript, AdaptiveTree.eval]
  | ask w next ih =>
    have hw : f w = g w := h_agree w (List.mem_cons_self ..)
    have hrest : ∀ u ∈ (next (g w)).transcript g, f u = g u :=
      fun u hu => h_agree u (List.mem_cons_of_mem w hu)
    rw [AdaptiveTree.transcript, AdaptiveTree.eval, hw]
    rcases ih (g w) hrest with ⟨ht, he⟩
    exact ⟨congrArg (List.cons w) ht, he⟩

/-- Any adaptive detector distinguishing `baseSumMod3` from all `(s, p)` must cover
    every eligible pair `s` at `≥ 2` distinct reference outputs along `T.transcript baseSumMod3`. -/
theorem adaptive_detector_requires_two_outputs_along_stable_ref
    (T : AdaptiveTree Bool)
    (h_ref : T.eval baseSumMod3 = false)
    (h_det : ∀ s ∈ nonReversalTrigramPairs, ∀ p : NonIdS3Perm,
      T.eval (s3AndTeacher s p) = true) :
    ∀ s ∈ nonReversalTrigramPairs,
      2 ≤ (observedPairSums (T.transcript baseSumMod3) s).card := by
  intro s hs
  rw [← transposition_two_output_iff]
  intro p
  by_contra h_none
  have h_all : ∀ w ∈ T.transcript baseSumMod3, s3AndTeacher s p w = baseSumMod3 w := by
    intro w hw
    by_contra hw_ne
    exact h_none ⟨w, hw, hw_ne⟩
  have h_eq := (adaptiveTree_agree_along_transcript T (s3AndTeacher s p) baseSumMod3 h_all).2
  rw [h_det s hs p, h_ref] at h_eq
  exact Bool.noConfusion h_eq

/-- Omitting `baseSumMod3` from the hypothesis set breaks the 2-output requirement:
    two distinct transpositions `(s, swap0)` and `(s, swap1)` on `s = {(0,0,0), (1,1,1)}`
    are separated in `1` query `[0,0,0,1,1,1]` (`observedPairSums` has card `1 < 2`)! -/
theorem stable_ref_exclusion_breaks_two_output_requirement :
    let w : List (Fin 3) := [0, 0, 0, 1, 1, 1]
    let s : Finset Trigram := {(0, 0, 0), (1, 1, 1)}
    w.length ≤ 9 ∧
    s ∈ nonReversalTrigramPairs ∧
    (observedPairSums [w] s).card = 1 ∧
    s3AndTeacher s .swap0 w ≠ s3AndTeacher s .swap1 w := by
  decide

/-- Detection (`f ≠ baseSumMod3`) is strictly weaker than identification (`f₁ ≠ f₂`):
    on `qs = [[0,0,0,1,1,1]]`, two distinct pairs `s₁ ≠ s₂` are BOTH detected against
    `baseSumMod3`, yet produce identical outputs on `qs`! -/
theorem detection_strictly_weaker_than_identification :
    let w : List (Fin 3) := [0, 0, 0, 1, 1, 1]
    let s₁ : Finset Trigram := {(0, 0, 0), (0, 0, 1)}
    let s₂ : Finset Trigram := {(0, 0, 0), (1, 1, 1)}
    w.length ≤ 9 ∧
    s₁ ∈ nonReversalTrigramPairs ∧
    s₂ ∈ nonReversalTrigramPairs ∧
    s₁ ≠ s₂ ∧
    s3AndTeacher s₁ .shift1 w ≠ baseSumMod3 w ∧
    s3AndTeacher s₂ .shift1 w ≠ baseSumMod3 w ∧
    (∀ u ∈ [w], s3AndTeacher s₁ .shift1 u = s3AndTeacher s₂ .shift1 u) := by
  decide

/-! ## Part IV: Analytic Schönheim Multiplicity Lower Bound (`35 ≤ qs.length`) -/

/-- Number of queries in `qs` in which pair `s` is covered. -/
def pairCoverMultiplicity (qs : List (List (Fin 3))) (s : Finset Trigram) : ℕ :=
  (qs.map (fun w => if s ∈ coveredNonRevPairs w then 1 else 0)).sum

lemma mem_coveredNonRevPairs_of_subset
    {w : List (Fin 3)} {s : Finset Trigram}
    (hs : s ∈ nonReversalTrigramPairs) (hsub : s ⊆ wordTrigramSet w) :
    s ∈ coveredNonRevPairs w := by
  have hcard2 : s.card = 2 := by
    have hall : s ∈ allDistinctTrigramPairs := (Finset.mem_sdiff.mp hs).1
    rw [allDistinctTrigramPairs, Finset.mem_powersetCard] at hall
    exact hall.2
  have hnotrev : s ∉ reversalTrigramPairs := (Finset.mem_sdiff.mp hs).2
  unfold coveredNonRevPairs
  rw [Finset.mem_sdiff, Finset.mem_powersetCard]
  exact ⟨⟨hsub, hcard2⟩, hnotrev⟩

@[simp]
lemma pairCoverMultiplicity_cons (w : List (Fin 3)) (rest : List (List (Fin 3))) (s : Finset Trigram) :
    pairCoverMultiplicity (w :: rest) s =
      (if s ∈ coveredNonRevPairs w then 1 else 0) + pairCoverMultiplicity rest s := by
  simp [pairCoverMultiplicity]

@[simp]
lemma trigramAppearanceCount_cons (w : List (Fin 3)) (rest : List (List (Fin 3))) (t : Trigram) :
    trigramAppearanceCount (w :: rest) t =
      (if t ∈ wordTrigramSet w then 1 else 0) + trigramAppearanceCount rest t := by
  simp [trigramAppearanceCount]

lemma card_observedPairSums_le_multiplicity
    (qs : List (List (Fin 3))) {s : Finset Trigram} (hs : s ∈ nonReversalTrigramPairs) :
    (observedPairSums qs s).card ≤ pairCoverMultiplicity qs s := by
  induction qs with
  | nil =>
    simp [observedPairSums, pairCoverMultiplicity]
  | cons w rest ih =>
    rw [pairCoverMultiplicity_cons]
    by_cases hsub : s ⊆ wordTrigramSet w
    · have hcov : s ∈ coveredNonRevPairs w := mem_coveredNonRevPairs_of_subset hs hsub
      have h_obs_sub :
          observedPairSums (w :: rest) s ⊆ insert (baseSumMod3 w) (observedPairSums rest s) := by
        intro b hb
        rcases (mem_observedPairSums_iff (w :: rest) s b).mp hb with ⟨u, hu, husub, rfl⟩
        rcases List.mem_cons.mp hu with rfl | hurest
        · exact Finset.mem_insert_self _ _
        · exact Finset.mem_insert_of_mem ((mem_observedPairSums_iff rest s _).mpr ⟨u, hurest, husub, rfl⟩)
      have h_le : (observedPairSums (w :: rest) s).card ≤ (observedPairSums rest s).card + 1 := by
        calc
          (observedPairSums (w :: rest) s).card
              ≤ (insert (baseSumMod3 w) (observedPairSums rest s)).card := Finset.card_le_card h_obs_sub
          _ ≤ (observedPairSums rest s).card + 1 := Finset.card_insert_le _ _
      simp only [if_pos hcov]
      omega
    · have hnotcov : s ∉ coveredNonRevPairs w := by
        intro hcov
        have hpow := (Finset.mem_sdiff.mp hcov).1
        rw [Finset.mem_powersetCard] at hpow
        exact hsub hpow.1
      have h_obs_eq : observedPairSums (w :: rest) s = observedPairSums rest s := by
        ext b
        simp only [mem_observedPairSums_iff, List.mem_cons]
        constructor
        · rintro ⟨u, rfl | hurest, husub, rfl⟩
          · exact False.elim (hsub husub)
          · exact ⟨u, hurest, husub, rfl⟩
        · rintro ⟨u, hurest, husub, rfl⟩
          exact ⟨u, Or.inr hurest, husub, rfl⟩
      rw [h_obs_eq, if_neg hnotcov]
      omega

lemma sum_indicator_pairset_eq_card (A B : Finset (Finset Trigram)) :
    (∑ s ∈ B, if s ∈ A then (1 : ℕ) else 0) = (A ∩ B).card := by
  induction B using Finset.induction_on with
  | empty =>
    simp
  | @insert x s hx ih =>
    rw [Finset.sum_insert hx]
    by_cases hxA : x ∈ A
    · have h_inter : A ∩ insert x s = insert x (A ∩ s) := by
        ext y
        simp only [Finset.mem_inter, Finset.mem_insert]
        constructor
        · rintro ⟨hyA, rfl | hys⟩
          · exact Or.inl rfl
          · exact Or.inr ⟨hyA, hys⟩
        · rintro (rfl | ⟨hyA, hys⟩)
          · exact ⟨hxA, Or.inl rfl⟩
          · exact ⟨hyA, Or.inr hys⟩
      have h_not : x ∉ A ∩ s := fun h => hx (Finset.mem_inter.mp h).2
      rw [if_pos hxA, ih, h_inter, Finset.card_insert_of_notMem h_not]
      omega
    · have h_inter : A ∩ insert x s = A ∩ s := by
        ext y
        simp only [Finset.mem_inter, Finset.mem_insert]
        constructor
        · rintro ⟨hyA, rfl | hys⟩
          · exact False.elim (hxA hyA)
          · exact ⟨hyA, hys⟩
        · rintro ⟨hyA, hys⟩
          exact ⟨hyA, Or.inr hys⟩
      rw [if_neg hxA, ih, h_inter]
      omega

lemma sum_incident_multiplicity_le_six_mul_appearances
    (qs : List (List (Fin 3))) (h_legal : ∀ w ∈ qs, w.length ≤ 9) (t : Trigram) :
    (∑ s ∈ incidentNonRevPairs t, pairCoverMultiplicity qs s) ≤
      6 * trigramAppearanceCount qs t := by
  induction qs with
  | nil =>
    simp [pairCoverMultiplicity, trigramAppearanceCount]
  | cons w rest ih =>
    have hw : w.length ≤ 9 := h_legal w (List.mem_cons_self ..)
    have hrest : ∀ u ∈ rest, u.length ≤ 9 :=
      fun u hu => h_legal u (List.mem_cons_of_mem w hu)
    simp_rw [pairCoverMultiplicity_cons]
    rw [Finset.sum_add_distrib, trigramAppearanceCount_cons,
        sum_indicator_pairset_eq_card (coveredNonRevPairs w) (incidentNonRevPairs t)]
    have h1 := card_covered_incident_le_six hw t
    have h2 := ih hrest
    omega

/-- **Analytic Two-Output Lower Bound (`35 ≤ qs.length`)**:
    Covering every pair in `nonReversalTrigramPairs` at `≥ 2` distinct `baseSumMod3` values
    on legal words (`length ≤ 9`) forces every trigram to appear `≥ 9` times and `35 ≤ qs.length`! -/
theorem ad213q_transposition_thirtyfive_query_analytic_lower_bound
    (qs : List (List (Fin 3)))
    (h_legal : ∀ w ∈ qs, w.length ≤ 9)
    (h_two_outputs : ∀ s ∈ nonReversalTrigramPairs, 2 ≤ (observedPairSums qs s).card) :
    (∀ t : Trigram, 9 ≤ trigramAppearanceCount qs t) ∧
    35 ≤ qs.length := by
  have h_mult2 : ∀ s ∈ nonReversalTrigramPairs, 2 ≤ pairCoverMultiplicity qs s := by
    intro s hs
    exact le_trans (h_two_outputs s hs) (card_observedPairSums_le_multiplicity qs hs)
  have h_app9 : ∀ t : Trigram, 9 ≤ trigramAppearanceCount qs t := by
    intro t
    have h_sum_ge :
        2 * (incidentNonRevPairs t).card ≤
          ∑ s ∈ incidentNonRevPairs t, pairCoverMultiplicity qs s := by
      have h_each : ∀ s ∈ incidentNonRevPairs t, 2 ≤ pairCoverMultiplicity qs s :=
        fun s hs => h_mult2 s (Finset.mem_filter.mp hs).1
      calc
        2 * (incidentNonRevPairs t).card
            = ∑ _s ∈ incidentNonRevPairs t, (2 : ℕ) := by
                rw [Finset.sum_const]
                simp [Nat.mul_comm]
        _ ≤ ∑ s ∈ incidentNonRevPairs t, pairCoverMultiplicity qs s :=
              Finset.sum_le_sum h_each
    have h25 : 25 ≤ (incidentNonRevPairs t).card := card_incidentNonRevPairs_ge_25 t
    have h6 := sum_incident_multiplicity_le_six_mul_appearances qs h_legal t
    omega
  refine ⟨h_app9, ?_⟩
  have h_243 : 243 ≤ ∑ t : Trigram, trigramAppearanceCount qs t := by
    have h_sum_ge : ∑ _t : Trigram, (9 : ℕ) ≤ ∑ t : Trigram, trigramAppearanceCount qs t :=
      Finset.sum_le_sum (fun t _ => h_app9 t)
    have h_const : ∑ _t : Trigram, (9 : ℕ) = 243 := by
      rw [Finset.sum_const, Finset.card_univ, card_trigrams]
      simp
    omega
  have h_7Q : ∑ t : Trigram, trigramAppearanceCount qs t ≤ 7 * qs.length := by
    rw [sum_trigramAppearanceCount_eq_sum_cards]
    exact sum_cards_le_seven_mul_length qs h_legal
  omega

/-- Corollary for any sound adaptive ternary decision tree `T` over legal queries (`length ≤ 9`)
    that includes `baseSumMod3` and detects all `342 × 5 = 1,710` non-reversal `S₃` variants! -/
theorem adaptive_s3_detector_thirtyfive_query_lower_bound
    (T : AdaptiveTree Bool)
    (h_legal : ∀ w ∈ T.transcript baseSumMod3, w.length ≤ 9)
    (h_ref : T.eval baseSumMod3 = false)
    (h_det : ∀ s ∈ nonReversalTrigramPairs, ∀ p : NonIdS3Perm,
      T.eval (s3AndTeacher s p) = true) :
    35 ≤ (T.transcript baseSumMod3).length := by
  have h_two := adaptive_detector_requires_two_outputs_along_stable_ref T h_ref h_det
  exact (ad213q_transposition_thirtyfive_query_analytic_lower_bound
    (T.transcript baseSumMod3) h_legal h_two).2

end PhaseAD213QTranspositionMaskingBounds
