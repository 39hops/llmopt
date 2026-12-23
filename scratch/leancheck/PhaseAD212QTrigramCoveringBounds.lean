/-
  PhaseAD212QTrigramCoveringBounds.lean
  =====================================
  Kernel-checked Lean 4 formalization of:
  1. `AD2.12-Q` §4 — Exact `342` non-reversal ternary trigram pairs (`351 - 9`),
     at-most-7 distinct trigrams and at-most-21 covered pairs per legal word of
     length `≤ 9`, and the **16-query worst-case AND impossibility theorem**:
     `ad212q_sixteen_query_and_impossibility`
  2. `AD2.13-Q` Item 4 — **Tighter Schönheim Degree-Counting Lower Bound (`Q ≥ 20`)**:
     `ad213q_tighter_twenty_query_lower_bound`

  Unordered pairs are modeled directly as 2-element `Finset Trigram` subsets
  (`powersetCard 2`), eliminating 729-pair `Multiset` enumeration and keeping
  every cardinality proof instant and purely algebraic!

  Zero `sorry`, zero custom axioms.
-/

import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace PhaseAD212QTrigramCoveringBounds

open scoped BigOperators

/-- A ternary trigram `(t₀, t₁, t₂) ∈ (Fin 3)³` (`27` trigrams total). -/
abbrev Trigram := Fin 3 × Fin 3 × Fin 3

/-- Reversal `(t₂, t₁, t₀)` of a ternary trigram `(t₀, t₁, t₂)`. -/
def revTrigram (t : Trigram) : Trigram :=
  (t.2.2, t.2.1, t.1)

@[simp]
lemma revTrigram_involutive (t : Trigram) : revTrigram (revTrigram t) = t := by
  rcases t with ⟨a, b, c⟩
  rfl

theorem card_trigrams : Fintype.card Trigram = 27 := by
  simp [Trigram]

/-- All `351` unordered pairs of distinct trigrams (`2`-element subsets of `Trigram`). -/
def allDistinctTrigramPairs : Finset (Finset Trigram) :=
  (Finset.univ : Finset Trigram).powersetCard 2

theorem card_allDistinctTrigramPairs : allDistinctTrigramPairs.card = 351 := by
  rw [allDistinctTrigramPairs, Finset.card_powersetCard, Finset.card_univ, card_trigrams]
  decide

/-- Canonical half of the `18` non-palindromic trigrams (`t₀ < t₂`, exactly `9` trigrams). -/
def canonicalNonPalindromes : Finset Trigram :=
  (Finset.univ : Finset Trigram).filter (fun t => t.1.val < t.2.2.val)

lemma card_canonicalNonPalindromes : canonicalNonPalindromes.card = 9 := by
  decide

/-- The `9` unordered reversal pairs `{t, revTrigram t}` for `t ≠ revTrigram t`. -/
def reversalTrigramPairs : Finset (Finset Trigram) :=
  canonicalNonPalindromes.image (fun t => ({t, revTrigram t} : Finset Trigram))

lemma reversalTrigramPairs_subset_all :
    reversalTrigramPairs ⊆ allDistinctTrigramPairs := by
  intro s hs
  rcases Finset.mem_image.mp hs with ⟨t, ht, rfl⟩
  have hlt : t.1.val < t.2.2.val := (Finset.mem_filter.mp ht).2
  have hne : t ≠ revTrigram t := by
    intro h
    have h1 := congrArg (fun x : Trigram => x.1.val) h
    dsimp [revTrigram] at h1
    omega
  rw [allDistinctTrigramPairs, Finset.mem_powersetCard]
  exact ⟨Finset.subset_univ _, Finset.card_pair hne⟩

lemma card_reversalTrigramPairs : reversalTrigramPairs.card = 9 := by
  rw [reversalTrigramPairs, Finset.card_image_of_injOn]
  · exact card_canonicalNonPalindromes
  · intro t1 ht1 t2 ht2 hpair
    dsimp only at hpair
    have h1_lt : t1.1.val < t1.2.2.val := (Finset.mem_filter.mp ht1).2
    have h2_lt : t2.1.val < t2.2.2.val := (Finset.mem_filter.mp ht2).2
    have ht1_mem : t1 ∈ ({t2, revTrigram t2} : Finset Trigram) := by
      rw [← hpair]; simp
    simp only [Finset.mem_insert, Finset.mem_singleton] at ht1_mem
    rcases ht1_mem with h_eq | h_rev
    · exact h_eq
    · rw [h_rev] at h1_lt
      dsimp [revTrigram] at h1_lt
      omega

/-- All `342` unordered pairs of distinct trigrams excluding the `9` reversal pairs! -/
def nonReversalTrigramPairs : Finset (Finset Trigram) :=
  allDistinctTrigramPairs \ reversalTrigramPairs

theorem trigram_and_pair_counts :
    Fintype.card Trigram = 27 ∧
    allDistinctTrigramPairs.card = 351 ∧
    reversalTrigramPairs.card = 9 ∧
    nonReversalTrigramPairs.card = 342 := by
  refine ⟨card_trigrams, card_allDistinctTrigramPairs, card_reversalTrigramPairs, ?_⟩
  rw [nonReversalTrigramPairs, Finset.card_sdiff,
      Finset.inter_eq_left.mpr reversalTrigramPairs_subset_all,
      card_allDistinctTrigramPairs, card_reversalTrigramPairs]

/-- Extract contiguous 3-letter windows from a ternary word `w : List (Fin 3)`. -/
def wordTrigramList : List (Fin 3) → List Trigram
  | a :: b :: c :: rest => (a, b, c) :: wordTrigramList (b :: c :: rest)
  | _ => []

lemma length_wordTrigramList (w : List (Fin 3)) :
    (wordTrigramList w).length = w.length - 2 := by
  induction w with
  | nil => rfl
  | cons a tail ih =>
    cases tail with
    | nil => rfl
    | cons b tail2 =>
      cases tail2 with
      | nil => rfl
      | cons c rest =>
        change (wordTrigramList (b :: c :: rest)).length + 1 = rest.length + 3 - 2
        rw [ih]
        simp

def wordTrigramSet (w : List (Fin 3)) : Finset Trigram :=
  (wordTrigramList w).toFinset

lemma card_wordTrigramSet_le_seven {w : List (Fin 3)} (hw : w.length ≤ 9) :
    (wordTrigramSet w).card ≤ 7 := by
  calc
    (wordTrigramSet w).card
        ≤ (wordTrigramList w).length := List.toFinset_card_le (wordTrigramList w)
    _ = w.length - 2 := length_wordTrigramList w
    _ ≤ 7 := by omega

/-- Non-reversal unordered trigram pairs jointly present in word `w`. -/
def coveredNonRevPairs (w : List (Fin 3)) : Finset (Finset Trigram) :=
  ((wordTrigramSet w).powersetCard 2) \ reversalTrigramPairs

lemma coveredNonRevPairs_subset_nonRev (w : List (Fin 3)) :
    coveredNonRevPairs w ⊆ nonReversalTrigramPairs := by
  intro s hs
  rw [coveredNonRevPairs, Finset.mem_sdiff] at hs
  rw [nonReversalTrigramPairs, Finset.mem_sdiff]
  refine ⟨?_, hs.2⟩
  rw [Finset.mem_powersetCard] at hs
  rw [allDistinctTrigramPairs, Finset.mem_powersetCard]
  exact ⟨Finset.subset_univ _, hs.1.2⟩

/-- Any legal ternary word of length `≤ 9` jointly tests **at most `21`** non-reversal trigram pairs! -/
theorem card_coveredNonRevPairs_le_21 {w : List (Fin 3)} (hw : w.length ≤ 9) :
    (coveredNonRevPairs w).card ≤ 21 := by
  have h7 : (wordTrigramSet w).card ≤ 7 := card_wordTrigramSet_le_seven hw
  calc
    (coveredNonRevPairs w).card
        ≤ ((wordTrigramSet w).powersetCard 2).card := Finset.card_le_card Finset.sdiff_subset
    _ = ((wordTrigramSet w).card).choose 2 := Finset.card_powersetCard 2 (wordTrigramSet w)
    _ ≤ (7 : ℕ).choose 2 := Nat.choose_le_choose 2 h7
    _ = 21 := by decide

def transcriptCoveredNonRevPairs (qs : List (List (Fin 3))) : Finset (Finset Trigram) :=
  qs.foldr (fun w acc => coveredNonRevPairs w ∪ acc) ∅

@[simp]
lemma transcriptCoveredNonRevPairs_cons (w : List (Fin 3)) (rest : List (List (Fin 3))) :
    transcriptCoveredNonRevPairs (w :: rest) =
      coveredNonRevPairs w ∪ transcriptCoveredNonRevPairs rest := rfl

lemma transcriptCovered_subset (qs : List (List (Fin 3))) :
    transcriptCoveredNonRevPairs qs ⊆ nonReversalTrigramPairs := by
  induction qs with
  | nil => simp [transcriptCoveredNonRevPairs]
  | cons w rest ih =>
    intro s hs
    rcases Finset.mem_union.mp hs with hw | hr
    · exact coveredNonRevPairs_subset_nonRev w hw
    · exact ih hr

lemma mem_transcriptCovered_of_mem {qs : List (List (Fin 3))} {w : List (Fin 3)}
    {s : Finset Trigram} (hw : w ∈ qs) (hs : s ∈ coveredNonRevPairs w) :
    s ∈ transcriptCoveredNonRevPairs qs := by
  induction qs with
  | nil => cases hw
  | cons u rest ih =>
    rcases List.mem_cons.mp hw with rfl | h_rest
    · exact Finset.mem_union_left _ hs
    · exact Finset.mem_union_right _ (ih h_rest)

lemma card_transcriptCovered_le (qs : List (List (Fin 3)))
    (h_len : ∀ w ∈ qs, w.length ≤ 9) :
    (transcriptCoveredNonRevPairs qs).card ≤ 21 * qs.length := by
  induction qs with
  | nil =>
    simp [transcriptCoveredNonRevPairs]
  | cons w rest ih =>
    have hw : w.length ≤ 9 := h_len w (List.mem_cons_self ..)
    have hrest : ∀ u ∈ rest, u.length ≤ 9 :=
      fun u hu => h_len u (List.mem_cons_of_mem w hu)
    calc
      (transcriptCoveredNonRevPairs (w :: rest)).card
          = (coveredNonRevPairs w ∪ transcriptCoveredNonRevPairs rest).card := rfl
      _ ≤ (coveredNonRevPairs w).card + (transcriptCoveredNonRevPairs rest).card :=
            Finset.card_union_le _ _
      _ ≤ 21 + 21 * rest.length := Nat.add_le_add (card_coveredNonRevPairs_le_21 hw) (ih hrest)
      _ = 21 * (w :: rest).length := by simp [Nat.mul_add]; omega

/-! ## Part I: `AD2.12-Q` §4 — 16-Query Worst-Case AND Impossibility Theorem -/

def baseSumMod3 (w : List (Fin 3)) : Fin 3 :=
  ⟨(w.map Fin.val).sum % 3, Nat.mod_lt _ (by decide)⟩

def andGateTeacher (a b : Trigram) (delta : Fin 3) (w : List (Fin 3)) : Fin 3 :=
  if a ∈ wordTrigramSet w ∧ b ∈ wordTrigramSet w then
    ⟨((baseSumMod3 w).val + delta.val) % 3, Nat.mod_lt _ (by decide)⟩
  else
    baseSumMod3 w

def concatTrigrams (a b : Trigram) : List (Fin 3) :=
  [a.1, a.2.1, a.2.2, b.1, b.2.1, b.2.2]

lemma concatTrigrams_length (a b : Trigram) :
    (concatTrigrams a b).length ≤ 9 := by
  simp [concatTrigrams]

lemma concatTrigrams_contains_both (a b : Trigram) :
    a ∈ wordTrigramSet (concatTrigrams a b) ∧
    b ∈ wordTrigramSet (concatTrigrams a b) := by
  simp [concatTrigrams, wordTrigramSet, wordTrigramList]

theorem ad212q_sixteen_query_and_impossibility
    (qs : List (List (Fin 3)))
    (h_legal : ∀ w ∈ qs, w.length ≤ 9)
    (h_budget : qs.length ≤ 16) :
    (transcriptCoveredNonRevPairs qs).card ≤ 336 ∧
    6 ≤ (nonReversalTrigramPairs \ transcriptCoveredNonRevPairs qs).card ∧
    ∃ a b : Trigram,
      a ≠ b ∧
      b ≠ revTrigram a ∧
      ({a, b} : Finset Trigram) ∈ nonReversalTrigramPairs ∧
      (∀ w : List (Fin 3), w.length ≤ 2 →
        andGateTeacher a b 1 w = baseSumMod3 w ∧
        andGateTeacher a b 2 w = baseSumMod3 w) ∧
      (∀ w ∈ qs,
        andGateTeacher a b 1 w = baseSumMod3 w ∧
        andGateTeacher a b 2 w = baseSumMod3 w) ∧
      (concatTrigrams a b).length ≤ 9 ∧
      andGateTeacher a b 1 (concatTrigrams a b) ≠
        andGateTeacher a b 2 (concatTrigrams a b) := by
  have h_sub : transcriptCoveredNonRevPairs qs ⊆ nonReversalTrigramPairs :=
    transcriptCovered_subset qs
  have h_cov336 : (transcriptCoveredNonRevPairs qs).card ≤ 336 := by
    calc
      (transcriptCoveredNonRevPairs qs).card
          ≤ 21 * qs.length := card_transcriptCovered_le qs h_legal
      _ ≤ 21 * 16 := Nat.mul_le_mul_left 21 h_budget
      _ = 336 := by decide
  have h_card342 : nonReversalTrigramPairs.card = 342 := trigram_and_pair_counts.2.2.2
  have h_rem6 : 6 ≤ (nonReversalTrigramPairs \ transcriptCoveredNonRevPairs qs).card := by
    have h_inter : transcriptCoveredNonRevPairs qs ∩ nonReversalTrigramPairs =
        transcriptCoveredNonRevPairs qs := Finset.inter_eq_left.mpr h_sub
    rw [Finset.card_sdiff, h_inter, h_card342]
    omega
  have h_nonempty : (nonReversalTrigramPairs \ transcriptCoveredNonRevPairs qs).Nonempty :=
    Finset.card_pos.mp (by omega)
  obtain ⟨s, hs⟩ := h_nonempty
  rw [Finset.mem_sdiff] at hs
  rcases hs with ⟨hs_in, hs_uncov⟩
  have hs_in' := hs_in
  rw [nonReversalTrigramPairs, Finset.mem_sdiff, allDistinctTrigramPairs, Finset.mem_powersetCard] at hs_in'
  obtain ⟨a, b, hab, rfl⟩ := Finset.card_eq_two.mp hs_in'.1.2
  have hnot_rev : b ≠ revTrigram a := by
    intro hrev
    apply hs_in'.2
    subst hrev
    have hval_ne : a.1.val ≠ a.2.2.val := by
      intro heq
      apply hab
      rcases a with ⟨a0, a1, a2⟩
      have h02 : a0 = a2 := Fin.ext heq
      subst h02
      rfl
    by_cases hlt : a.1.val < a.2.2.val
    · exact Finset.mem_image.mpr ⟨a, Finset.mem_filter.mpr ⟨Finset.mem_univ a, hlt⟩, rfl⟩
    · have hgt : (revTrigram a).1.val < (revTrigram a).2.2.val := by
        dsimp [revTrigram]; omega
      refine Finset.mem_image.mpr ⟨revTrigram a, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hgt⟩, ?_⟩
      rw [revTrigram_involutive, Finset.pair_comm]
  refine ⟨h_cov336, h_rem6, a, b, hab, hnot_rev, hs_in, ?_, ?_, concatTrigrams_length a b, ?_⟩
  · intro w hw2
    have h_empty : wordTrigramSet w = ∅ := by
      apply Finset.card_eq_zero.mp
      have hle : (wordTrigramSet w).card ≤ w.length - 2 :=
        (List.toFinset_card_le (wordTrigramList w)).trans (le_of_eq (length_wordTrigramList w))
      omega
    simp [andGateTeacher, h_empty]
  · intro w hw_mem
    have h_not_in_w : ({a, b} : Finset Trigram) ∉ coveredNonRevPairs w :=
      fun h_in_w => hs_uncov (mem_transcriptCovered_of_mem hw_mem h_in_w)
    have h_not_both : ¬ (a ∈ wordTrigramSet w ∧ b ∈ wordTrigramSet w) := by
      rintro ⟨ha, hb⟩
      apply h_not_in_w
      rw [coveredNonRevPairs, Finset.mem_sdiff, Finset.mem_powersetCard]
      refine ⟨⟨?_, Finset.card_pair hab⟩, hs_in'.2⟩
      intro x hx
      simp only [Finset.mem_insert, Finset.mem_singleton] at hx
      rcases hx with rfl | rfl <;> assumption
    simp [andGateTeacher, h_not_both]
  · have h_both := concatTrigrams_contains_both a b
    simp only [andGateTeacher, h_both, and_self, ↓reduceIte]
    intro h_eq
    have h_val : ((baseSumMod3 (concatTrigrams a b)).val + 1) % 3 =
                 ((baseSumMod3 (concatTrigrams a b)).val + 2) % 3 :=
      congrArg Fin.val h_eq
    omega

/-! ## Part II: `AD2.13-Q` Item 4 — Tighter Schönheim Degree Lower Bound (`Q ≥ 20`) -/

/-- Set of non-reversal trigram pairs incident to `t : Trigram`. -/
def incidentNonRevPairs (t : Trigram) : Finset (Finset Trigram) :=
  nonReversalTrigramPairs.filter (fun s => t ∈ s)

/-- The `≥ 25` trigrams `u` distinct from both `t` and `revTrigram t`. -/
def nonReversalNeighbors (t : Trigram) : Finset Trigram :=
  ((Finset.univ : Finset Trigram).erase t).erase (revTrigram t)

lemma pair_mem_nonReversal_of_neighbor {t u : Trigram} (hu : u ∈ nonReversalNeighbors t) :
    ({t, u} : Finset Trigram) ∈ nonReversalTrigramPairs := by
  simp only [nonReversalNeighbors, Finset.mem_erase, Finset.mem_univ, and_true] at hu
  rcases hu with ⟨hu_ne_rev, hu_ne_t⟩
  rw [nonReversalTrigramPairs, Finset.mem_sdiff, allDistinctTrigramPairs, Finset.mem_powersetCard]
  refine ⟨⟨Finset.subset_univ _, Finset.card_pair (Ne.symm hu_ne_t)⟩, ?_⟩
  intro hrev
  rcases Finset.mem_image.mp hrev with ⟨c, _, hc_eq⟩
  have ht_in : t ∈ ({c, revTrigram c} : Finset Trigram) := by rw [hc_eq]; simp
  have hu_in : u ∈ ({c, revTrigram c} : Finset Trigram) := by rw [hc_eq]; simp
  simp only [Finset.mem_insert, Finset.mem_singleton] at ht_in hu_in
  rcases ht_in with rfl | rfl <;> rcases hu_in with rfl | rfl
  · exact hu_ne_t rfl
  · exact hu_ne_rev rfl
  · rw [revTrigram_involutive] at hu_ne_rev
    exact hu_ne_rev rfl
  · exact hu_ne_t rfl

/-- **Exact Algebraic Vertex-Degree Bound (Zero Kernel Brute Force):**
    Every one of the `27` trigrams has **at least `25`** incident non-reversal pairs! -/
theorem card_incidentNonRevPairs_ge_25 (t : Trigram) :
    25 ≤ (incidentNonRevPairs t).card := by
  have h_era1 : ((Finset.univ : Finset Trigram).erase t).card = 26 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ t), Finset.card_univ, card_trigrams]
  have h_era2 : 25 ≤ (nonReversalNeighbors t).card := by
    have hle := Finset.card_le_card (Finset.erase_subset (revTrigram t) ((Finset.univ : Finset Trigram).erase t))
    by_cases hmem : revTrigram t ∈ (Finset.univ : Finset Trigram).erase t
    · rw [nonReversalNeighbors, Finset.card_erase_of_mem hmem, h_era1]
    · rw [nonReversalNeighbors, Finset.erase_eq_of_notMem hmem, h_era1]
      omega
  have h_inj : (nonReversalNeighbors t).card ≤ (incidentNonRevPairs t).card := by
    apply Finset.card_le_card_of_injOn (fun u => ({t, u} : Finset Trigram))
    · intro u hu
      have h_mem : u ∈ nonReversalNeighbors t := by simpa using hu
      exact Finset.mem_filter.mpr ⟨pair_mem_nonReversal_of_neighbor h_mem, Finset.mem_insert_self t {u}⟩
    · intro u1 hu1 u2 hu2 hpair
      dsimp only at hpair
      have hu1' : u1 ∈ nonReversalNeighbors t := by simpa using hu1
      simp only [nonReversalNeighbors, Finset.mem_erase] at hu1'
      have h1 : u1 ≠ t := hu1'.2.1
      have hu1_in : u1 ∈ ({t, u2} : Finset Trigram) := by rw [← hpair]; simp
      simp only [Finset.mem_insert, Finset.mem_singleton] at hu1_in
      rcases hu1_in with rfl | rfl
      · exact False.elim (h1 rfl)
      · rfl
  omega

lemma card_covered_incident_le_six {w : List (Fin 3)} (hw : w.length ≤ 9) (t : Trigram) :
    (coveredNonRevPairs w ∩ incidentNonRevPairs t).card ≤
      6 * (if t ∈ wordTrigramSet w then 1 else 0) := by
  by_cases ht : t ∈ wordTrigramSet w
  · simp only [ht, ↓reduceIte, Nat.mul_one]
    have h_sub : coveredNonRevPairs w ∩ incidentNonRevPairs t ⊆
        ((wordTrigramSet w).erase t).image (fun u => ({t, u} : Finset Trigram)) := by
      intro s hs
      rcases Finset.mem_inter.mp hs with ⟨hcov, hinc⟩
      have hpow := (Finset.mem_sdiff.mp hcov).1
      rw [Finset.mem_powersetCard] at hpow
      have ht_in : t ∈ s := (Finset.mem_filter.mp hinc).2
      have h_era_card : (s.erase t).card = 1 := by
        rw [Finset.card_erase_of_mem ht_in, hpow.2]
      obtain ⟨u, hu_eq⟩ := Finset.card_eq_one.mp h_era_card
      have hu_in_erase : u ∈ s.erase t := by rw [hu_eq]; simp
      have hut : u ≠ t := (Finset.mem_erase.mp hu_in_erase).1
      have hu_in_s : u ∈ s := (Finset.mem_erase.mp hu_in_erase).2
      have hu_in_w : u ∈ (wordTrigramSet w).erase t :=
        Finset.mem_erase.mpr ⟨hut, hpow.1 hu_in_s⟩
      refine Finset.mem_image.mpr ⟨u, hu_in_w, ?_⟩
      ext x
      constructor
      · intro hx
        simp only [Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl <;> assumption
      · intro hx
        by_cases hxt : x = t
        · subst hxt; simp
        · have hx_er : x ∈ s.erase t := Finset.mem_erase.mpr ⟨hxt, hx⟩
          rw [hu_eq, Finset.mem_singleton] at hx_er
          subst hx_er; simp
    calc
      (coveredNonRevPairs w ∩ incidentNonRevPairs t).card
          ≤ (((wordTrigramSet w).erase t).image (fun u => ({t, u} : Finset Trigram))).card :=
            Finset.card_le_card h_sub
      _ ≤ ((wordTrigramSet w).erase t).card := Finset.card_image_le
      _ ≤ 6 := by
            have h7 := card_wordTrigramSet_le_seven hw
            have her := Finset.card_erase_of_mem ht
            omega
  · simp only [ht, ↓reduceIte, Nat.mul_zero, Nat.le_zero, Finset.card_eq_zero]
    ext s
    simp only [Finset.notMem_empty, iff_false]
    intro hs
    rcases Finset.mem_inter.mp hs with ⟨hcov, hinc⟩
    have hpow := (Finset.mem_sdiff.mp hcov).1
    rw [Finset.mem_powersetCard] at hpow
    have ht_in : t ∈ s := (Finset.mem_filter.mp hinc).2
    exact ht (hpow.1 ht_in)

def trigramAppearanceCount (qs : List (List (Fin 3))) (t : Trigram) : ℕ :=
  (qs.map (fun w => if t ∈ wordTrigramSet w then 1 else 0)).sum

lemma card_transcript_incident_le_six_mul_appearances
    (qs : List (List (Fin 3))) (h_legal : ∀ w ∈ qs, w.length ≤ 9) (t : Trigram) :
    (transcriptCoveredNonRevPairs qs ∩ incidentNonRevPairs t).card ≤
      6 * trigramAppearanceCount qs t := by
  induction qs with
  | nil =>
    simp [transcriptCoveredNonRevPairs, trigramAppearanceCount]
  | cons w rest ih =>
    have hw : w.length ≤ 9 := h_legal w (List.mem_cons_self ..)
    have hrest : ∀ u ∈ rest, u.length ≤ 9 :=
      fun u hu => h_legal u (List.mem_cons_of_mem w hu)
    calc
      (transcriptCoveredNonRevPairs (w :: rest) ∩ incidentNonRevPairs t).card
          = ((coveredNonRevPairs w ∪ transcriptCoveredNonRevPairs rest) ∩ incidentNonRevPairs t).card := by
              rw [transcriptCoveredNonRevPairs_cons]
      _ = ((coveredNonRevPairs w ∩ incidentNonRevPairs t) ∪
            (transcriptCoveredNonRevPairs rest ∩ incidentNonRevPairs t)).card := by
              rw [Finset.union_inter_distrib_right]
      _ ≤ (coveredNonRevPairs w ∩ incidentNonRevPairs t).card +
            (transcriptCoveredNonRevPairs rest ∩ incidentNonRevPairs t).card :=
            Finset.card_union_le _ _
      _ ≤ 6 * (if t ∈ wordTrigramSet w then 1 else 0) + 6 * trigramAppearanceCount rest t :=
            Nat.add_le_add (card_covered_incident_le_six hw t) (ih hrest)
      _ = 6 * trigramAppearanceCount (w :: rest) t := by
            simp [trigramAppearanceCount, Nat.mul_add]

lemma sum_indicator_eq_card (S : Finset Trigram) :
    (∑ t : Trigram, if t ∈ S then (1 : ℕ) else 0) = S.card := by
  induction S using Finset.induction_on with
  | empty =>
    simp
  | @insert a s ha ih =>
    rw [Finset.card_insert_of_notMem ha, ← ih]
    have h_split :
        (∀ t : Trigram,
          (if t ∈ insert a s then (1 : ℕ) else 0) =
          (if t ∈ s then 1 else 0) + (if t = a then 1 else 0)) := by
      intro t
      by_cases hta : t = a
      · subst hta; simp [ha]
      · simp [Finset.mem_insert, hta]
    simp_rw [h_split]
    rw [Finset.sum_add_distrib]
    have h_single : (∑ t : Trigram, if t = a then (1 : ℕ) else 0) = 1 := by
      rw [Finset.sum_eq_single a
            (fun b _ hba => if_neg hba)
            (fun ha_univ => False.elim (ha_univ (Finset.mem_univ a))),
          if_pos rfl]
    rw [h_single]

lemma sum_trigramAppearanceCount_eq_sum_cards (qs : List (List (Fin 3))) :
    ∑ t : Trigram, trigramAppearanceCount qs t =
      (qs.map (fun w => (wordTrigramSet w).card)).sum := by
  induction qs with
  | nil =>
    simp [trigramAppearanceCount]
  | cons w rest ih =>
    simp only [trigramAppearanceCount, List.map_cons, List.sum_cons, Finset.sum_add_distrib] at ih ⊢
    rw [ih, sum_indicator_eq_card]

lemma sum_cards_le_seven_mul_length (qs : List (List (Fin 3)))
    (h_legal : ∀ w ∈ qs, w.length ≤ 9) :
    (qs.map (fun w => (wordTrigramSet w).card)).sum ≤ 7 * qs.length := by
  induction qs with
  | nil => simp
  | cons w rest ih =>
    have hw : w.length ≤ 9 := h_legal w (List.mem_cons_self ..)
    have hrest : ∀ u ∈ rest, u.length ≤ 9 :=
      fun u hu => h_legal u (List.mem_cons_of_mem w hu)
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have h1 := card_wordTrigramSet_le_seven hw
    have h2 := ih hrest
    omega

theorem ad213q_tighter_twenty_query_lower_bound
    (qs : List (List (Fin 3)))
    (h_legal : ∀ w ∈ qs, w.length ≤ 9)
    (h_covers_all : nonReversalTrigramPairs ⊆ transcriptCoveredNonRevPairs qs) :
    (∀ t : Trigram, 5 ≤ trigramAppearanceCount qs t) ∧
    20 ≤ qs.length := by
  have h_app5 : ∀ t : Trigram, 5 ≤ trigramAppearanceCount qs t := by
    intro t
    have h_inc_sub : incidentNonRevPairs t ⊆
        transcriptCoveredNonRevPairs qs ∩ incidentNonRevPairs t := by
      intro s hs
      exact Finset.mem_inter.mpr ⟨h_covers_all (Finset.mem_filter.mp hs).1, hs⟩
    have h25 : 25 ≤ (incidentNonRevPairs t).card := card_incidentNonRevPairs_ge_25 t
    have h_le : (incidentNonRevPairs t).card ≤
        (transcriptCoveredNonRevPairs qs ∩ incidentNonRevPairs t).card :=
      Finset.card_le_card h_inc_sub
    have h6 := card_transcript_incident_le_six_mul_appearances qs h_legal t
    omega
  refine ⟨h_app5, ?_⟩
  have h_135 : 135 ≤ ∑ t : Trigram, trigramAppearanceCount qs t := by
    have h_sum_ge : ∑ _t : Trigram, (5 : ℕ) ≤ ∑ t : Trigram, trigramAppearanceCount qs t :=
      Finset.sum_le_sum (fun t _ => h_app5 t)
    have h_const : ∑ _t : Trigram, (5 : ℕ) = 135 := by
      rw [Finset.sum_const, Finset.card_univ, card_trigrams]
      simp
    omega
  have h_7Q : ∑ t : Trigram, trigramAppearanceCount qs t ≤ 7 * qs.length := by
    rw [sum_trigramAppearanceCount_eq_sum_cards]
    exact sum_cards_le_seven_mul_length qs h_legal
  omega

end PhaseAD212QTrigramCoveringBounds
