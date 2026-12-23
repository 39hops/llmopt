/-
  PhaseAD29QPortAutomata.lean
  ===========================
  Kernel-checked Lean 4 formalization of the `AD2.9-Q` compositional port-component
  summary theorems (`k` ordinary ports plus one permanent absorbing exit port `E`),
  scoped explicitly to total deterministic bottom-up compositional interfaces with
  series composition (`seriesComp`), parallel union (`parallelComp`), permanent exit
  self-loop, empty component, and singleton ordinary-source edges:

  1. Question 1 — Ordinary Port Reachability (`0 → 1`, for `k ≥ 2`):
     - `ordSummary` restricts a component to its `k × k` ordinary-to-ordinary relation
       (cardinality `2^(k²)`).
     - Sufficiency (`ordSummary_parallelComp`, `ordSummary_seriesComp`, `queryOrdinary_eq_of_ordSummary_eq`):
       Because the exit port is absorbing (zero edges from `E` to any ordinary port `j < k`),
       dropping exit bits is an exact congruence for both parallel union and series composition!
     - Necessity (`exists_ordinary_context_separating`):
       Any two legal components `G, H` with `ordSummary G ≠ ordSummary H` differ at some ordinary
       edge `(i, j)` and are separated at the root readout `(0 → 1)` by the explicit two-sided
       singleton context `(0 → i) ; □ ; (j → 1)`.

  2. Question 2 — Absorbing Exit Reachability (`0 → E`, for `k ≥ 1`):
     - `exitRowSummary` maps each ordinary row `i : Fin k` to `Option (Fin k → Bool)`:
       `none` if row `i` can already reach the absorbing exit `E`, or `some (row_i_ordinary)`
       if row `i` cannot reach `E` (cardinality `(2^k + 1)^k`).
     - Sufficiency (`exitRowSummary_parallelComp`, `exitRowSummary_seriesComp`, `queryExit_eq_of_exitRowSummary_eq`):
       Both parallel union and series composition factor deterministically through `exitRowSummary`!
     - Necessity (`exists_exit_context_separating`):
       Any two legal components `G, H` with `exitRowSummary G ≠ exitRowSummary H` differ at some
       ordinary row `i` and are separated at the root exit readout `(0 → E)` either by the left
       context `(0 → i) ; □` (when one has exited and the other has not) or by the two-sided
       context `(0 → i) ; □ ; (j → E)` (when neither has exited and their ordinary sets differ at `j`).

  3. Joint Questions (`(0 → 1)` and `(0 → E)` together, `k ≥ 2`) & Concrete State Formulas:
     - `component_eq_of_ordSummary_and_exit_eq`: Jointly knowing `ordSummary` and each row's exit
       bit uniquely determines the entire legal `(k + 1)`-port component (`2^(k(k+1))` states).
     - `ad29q_state_counts_k2_and_k3`: Kernel-verified formulas `(16, 25, 64)` at
       `k = 2`, `(512, 729, 4096)` at `k = 3`, and `(65536, 83521, 1048576)` at `k = 4`.

  Zero `sorry`, zero custom axioms.
-/

import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Basic

namespace PhaseAD29QPortAutomata

/-- Port alphabet for `k` ordinary ports (`inl i` for `i : Fin k`) plus one absorbing exit port (`inr ()`). -/
abbrev Port (k : ℕ) := Fin k ⊕ Unit

/-- Boolean existential over `Fin k`. -/
def anyFin (k : ℕ) (P : Fin k → Bool) : Bool :=
  decide (∃ z : Fin k, P z = true)

@[simp]
lemma anyFin_eq_true {k : ℕ} {P : Fin k → Bool} :
    anyFin k P = true ↔ ∃ z : Fin k, P z = true := by
  simp [anyFin]

@[simp]
lemma anyFin_eq_false {k : ℕ} {P : Fin k → Bool} :
    anyFin k P = false ↔ ∀ z : Fin k, P z = false := by
  simp [anyFin]

/-- A legal `(k + 1)`-port directed component:
    - `ordinary i j` records edge `inl i → inl j`,
    - `toExit i` records edge `inl i → inr ()`,
    - the absorbing exit port `inr ()` permanently has its self-loop `inr () → inr ()` and
      zero outgoing edges to any ordinary port `inl j` by construction! -/
@[ext]
structure LegalComponent (k : ℕ) where
  ordinary : Fin k → Fin k → Bool
  toExit : Fin k → Bool

/-- Full `(k + 1) × (k + 1)` Boolean adjacency relation of a `LegalComponent` (encoding permanent `E → E`
    and forbidding `E → ordinary`). -/
def edgeRel {k : ℕ} (G : LegalComponent k) : Port k → Port k → Bool
  | Sum.inl i, Sum.inl j => G.ordinary i j
  | Sum.inl i, Sum.inr () => G.toExit i
  | Sum.inr (), Sum.inl _ => false
  | Sum.inr (), Sum.inr () => true

/-- Parallel composition unions all directed connections (preserving permanent `E → E` and zero `E → ordinary`). -/
def parallelComp {k : ℕ} (G H : LegalComponent k) : LegalComponent k where
  ordinary i j := G.ordinary i j || H.ordinary i j
  toExit i := G.toExit i || H.toExit i

/-- Series composition `G ; H`: connects outputs of `G` to inputs of `H` over all intermediate ports `Fin k ⊕ Unit`. -/
def seriesComp {k : ℕ} (G H : LegalComponent k) : LegalComponent k where
  ordinary i j := anyFin k (fun z => G.ordinary i z && H.ordinary z j)
  toExit i := G.toExit i || anyFin k (fun z => G.ordinary i z && H.toExit z)

/-- Verification that `seriesComp` matches relational composition over all `Port k = Fin k ⊕ Unit` intermediate nodes! -/
theorem edgeRel_seriesComp {k : ℕ} (G H : LegalComponent k) (u v : Port k) :
    edgeRel (seriesComp G H) u v =
      (anyFin k (fun z => edgeRel G u (Sum.inl z) && edgeRel H (Sum.inl z) v) ||
       (edgeRel G u (Sum.inr ()) && edgeRel H (Sum.inr ()) v)) := by
  cases u with
  | inl i =>
    cases v with
    | inl j =>
      simp [edgeRel, seriesComp]
    | inr u0 =>
      cases u0
      simp [edgeRel, seriesComp, Bool.or_comm]
  | inr u0 =>
    cases u0
    cases v with
    | inl j =>
      simp [edgeRel]
    | inr v0 =>
      cases v0
      simp [edgeRel]

/-- Elementary singleton ordinary-to-ordinary generator `src → dst` (plus permanent `E → E`). -/
def singletonOrdinary {k : ℕ} (src dst : Fin k) : LegalComponent k where
  ordinary i j := decide (i = src ∧ j = dst)
  toExit _ := false

/-- Elementary singleton ordinary-to-exit generator `src → E` (plus permanent `E → E`). -/
def singletonToExit {k : ℕ} (src : Fin k) : LegalComponent k where
  ordinary _ _ := false
  toExit i := decide (i = src)

/-- Root readout for Question 1 (`k ≥ 2`): can ordinary port `p0` reach ordinary port `p1`? -/
def queryOrdinary {k : ℕ} (p0 p1 : Fin k) (G : LegalComponent k) : Bool :=
  G.ordinary p0 p1

/-- Root readout for Question 2 (`k ≥ 1`): can ordinary port `p0` reach absorbing exit `E`? -/
def queryExit {k : ℕ} (p0 : Fin k) (G : LegalComponent k) : Bool :=
  G.toExit p0

/-! ### 1. Question 1 (`0 → 1`): Sufficiency and Necessity of `2^(k²)` Ordinary Summaries -/

abbrev OrdSummary (k : ℕ) := Fin k → Fin k → Bool

def ordSummary {k : ℕ} (G : LegalComponent k) : OrdSummary k :=
  G.ordinary

def ordParallel {k : ℕ} (A B : OrdSummary k) : OrdSummary k :=
  fun i j => A i j || B i j

def ordSeries {k : ℕ} (A B : OrdSummary k) : OrdSummary k :=
  fun i j => anyFin k (fun z => A i z && B z j)

theorem ordSummary_parallelComp {k : ℕ} (G H : LegalComponent k) :
    ordSummary (parallelComp G H) = ordParallel (ordSummary G) (ordSummary H) := rfl

theorem ordSummary_seriesComp {k : ℕ} (G H : LegalComponent k) :
    ordSummary (seriesComp G H) = ordSeries (ordSummary G) (ordSummary H) := rfl

theorem queryOrdinary_eq_of_ordSummary_eq {k : ℕ} (p0 p1 : Fin k)
    {G H : LegalComponent k} (h : ordSummary G = ordSummary H) :
    queryOrdinary p0 p1 G = queryOrdinary p0 p1 H :=
  congrFun (congrFun h p0) p1

lemma series_singletonOrdinary_left {k : ℕ} (p0 i j : Fin k) (G : LegalComponent k) :
    (seriesComp (singletonOrdinary p0 i) G).ordinary p0 j = G.ordinary i j := by
  simp only [seriesComp, singletonOrdinary]
  cases h_val : G.ordinary i j
  · rw [anyFin_eq_false]
    intro z
    by_cases hz : z = i
    · subst hz; simp [h_val]
    · simp [hz]
  · rw [anyFin_eq_true]
    exact ⟨i, by simp [h_val]⟩

lemma series_singletonOrdinary_right {k : ℕ} (p0 j p1 : Fin k) (M : LegalComponent k) :
    (seriesComp M (singletonOrdinary j p1)).ordinary p0 p1 = M.ordinary p0 j := by
  simp only [seriesComp, singletonOrdinary]
  cases h_val : M.ordinary p0 j
  · rw [anyFin_eq_false]
    intro z
    by_cases hz : z = j
    · subst hz; simp [h_val]
    · simp [hz]
  · rw [anyFin_eq_true]
    exact ⟨j, by simp [h_val]⟩

/-- Theorem 1 (Necessity of all `2^(k²)` Ordinary Summaries):
    If `ordSummary G ≠ ordSummary H`, there exist `i, j : Fin k` such that the two-sided
    singleton context `(p0 → i) ; □ ; (j → p1)` separates `G` and `H` at `queryOrdinary p0 p1`! -/
theorem exists_ordinary_context_separating {k : ℕ} (p0 p1 : Fin k)
    {G H : LegalComponent k} (hne : ordSummary G ≠ ordSummary H) :
    ∃ i j : Fin k,
      queryOrdinary p0 p1 (seriesComp (seriesComp (singletonOrdinary p0 i) G) (singletonOrdinary j p1)) ≠
        queryOrdinary p0 p1 (seriesComp (seriesComp (singletonOrdinary p0 i) H) (singletonOrdinary j p1)) := by
  have hex : ∃ i j : Fin k, G.ordinary i j ≠ H.ordinary i j := by
    by_contra hall
    apply hne
    funext i j
    exact Classical.not_not.mp fun h_ij => hall ⟨i, j, h_ij⟩
  rcases hex with ⟨i, j, hij⟩
  refine ⟨i, j, ?_⟩
  simp only [queryOrdinary, series_singletonOrdinary_right, series_singletonOrdinary_left]
  exact hij

/-! ### 2. Question 2 (`0 → E`): Sufficiency and Necessity of `(2^k + 1)^k` Row-Exit Summaries -/

abbrev ExitRowSummary (k : ℕ) := Fin k → Option (Fin k → Bool)

def exitRowSummary {k : ℕ} (G : LegalComponent k) : ExitRowSummary k :=
  fun i => if G.toExit i then none else some (G.ordinary i)

def exitParallel {k : ℕ} (A B : ExitRowSummary k) : ExitRowSummary k :=
  fun i =>
    match A i, B i with
    | none, _ => none
    | _, none => none
    | some rA, some rB => some (fun j => rA j || rB j)

def exitSeries {k : ℕ} (A B : ExitRowSummary k) : ExitRowSummary k :=
  fun i =>
    match A i with
    | none => none
    | some rA =>
      if anyFin k (fun z => rA z && (B z).isNone) then
        none
      else
        some (fun j => anyFin k (fun z =>
          rA z && match B z with | none => false | some rB => rB j))

theorem exitRowSummary_parallelComp {k : ℕ} (G H : LegalComponent k) :
    exitRowSummary (parallelComp G H) = exitParallel (exitRowSummary G) (exitRowSummary H) := by
  funext i
  unfold exitRowSummary parallelComp exitParallel
  cases hG : G.toExit i <;> cases hH : H.toExit i <;> simp [hG, hH]

theorem exitRowSummary_seriesComp {k : ℕ} (G H : LegalComponent k) :
    exitRowSummary (seriesComp G H) = exitSeries (exitRowSummary G) (exitRowSummary H) := by
  funext i
  unfold exitRowSummary seriesComp exitSeries
  cases hG : G.toExit i
  · simp only [hG, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have h_any_eq :
        anyFin k (fun z => G.ordinary i z && (if H.toExit z = true then none else some (H.ordinary z)).isNone) =
          anyFin k (fun z => G.ordinary i z && H.toExit z) := by
      congr 1
      funext z
      cases hHz : H.toExit z <;> simp
    simp only [h_any_eq]
    cases h_ex : anyFin k (fun z => G.ordinary i z && H.toExit z)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      congr 1
      funext j
      congr 1
      funext z
      cases hHz : H.toExit z
      · simp
      · have h_all := anyFin_eq_false.mp h_ex z
        rw [hHz, Bool.and_true] at h_all
        simp [h_all]
    · simp
  · simp [hG]

theorem queryExit_eq_of_exitRowSummary_eq {k : ℕ} (p0 : Fin k)
    {G H : LegalComponent k} (h : exitRowSummary G = exitRowSummary H) :
    queryExit p0 G = queryExit p0 H := by
  have hi := congrFun h p0
  unfold exitRowSummary at hi
  unfold queryExit
  cases hG : G.toExit p0 <;> cases hH : H.toExit p0
  · rfl
  · rw [hG, hH] at hi; simp at hi
  · rw [hG, hH] at hi; simp at hi
  · rfl

lemma toExit_series_singletonOrdinary_left {k : ℕ} (p0 i : Fin k) (G : LegalComponent k) :
    (seriesComp (singletonOrdinary p0 i) G).toExit p0 = G.toExit i := by
  simp only [seriesComp, singletonOrdinary, Bool.false_or]
  cases h_val : G.toExit i
  · rw [anyFin_eq_false]
    intro z
    by_cases hz : z = i
    · subst hz; simp [h_val]
    · simp [hz]
  · rw [anyFin_eq_true]
    exact ⟨i, by simp [h_val]⟩

lemma toExit_series_singletonToExit_right {k : ℕ} (p0 j : Fin k) (M : LegalComponent k)
    (h_no_exit : M.toExit p0 = false) :
    (seriesComp M (singletonToExit j)).toExit p0 = M.ordinary p0 j := by
  unfold seriesComp singletonToExit
  simp only [h_no_exit, Bool.false_or]
  cases h_val : M.ordinary p0 j
  · rw [anyFin_eq_false]
    intro z
    by_cases hz : z = j
    · subst hz; simp [h_val]
    · simp [hz]
  · rw [anyFin_eq_true]
    exact ⟨j, by simp [h_val]⟩

/-- Theorem 2 (Necessity of all `(2^k + 1)^k` Row-Exit Summaries):
    If `exitRowSummary G ≠ exitRowSummary H`, either a 1-sided context `(p0 → i) ; □`
    or a 2-sided context `(p0 → i) ; □ ; (j → E)` separates `G` and `H` at `queryExit p0`! -/
theorem exists_exit_context_separating {k : ℕ} (p0 : Fin k)
    {G H : LegalComponent k} (hne : exitRowSummary G ≠ exitRowSummary H) :
    (∃ i : Fin k,
      queryExit p0 (seriesComp (singletonOrdinary p0 i) G) ≠
        queryExit p0 (seriesComp (singletonOrdinary p0 i) H)) ∨
    (∃ i j : Fin k,
      queryExit p0 (seriesComp (seriesComp (singletonOrdinary p0 i) G) (singletonToExit j)) ≠
        queryExit p0 (seriesComp (seriesComp (singletonOrdinary p0 i) H) (singletonToExit j))) := by
  have hex : ∃ i : Fin k, exitRowSummary G i ≠ exitRowSummary H i := by
    by_contra hall
    apply hne
    funext i
    exact Classical.not_not.mp fun h_i => hall ⟨i, h_i⟩
  rcases hex with ⟨i, hi⟩
  by_cases h_ex : G.toExit i = H.toExit i
  · right
    have hG_false : G.toExit i = false := by
      cases hGv : G.toExit i
      · rfl
      · have hHv : H.toExit i = true := h_ex.symm.trans hGv
        simp [exitRowSummary, hGv, hHv] at hi
    have hH_false : H.toExit i = false := h_ex.symm.trans hG_false
    simp only [exitRowSummary, hG_false, hH_false, Bool.false_eq_true, ↓reduceIte, ne_eq,
      Option.some.injEq] at hi
    have hj_ex : ∃ j : Fin k, G.ordinary i j ≠ H.ordinary i j := by
      by_contra hall_j
      apply hi
      funext j
      exact Classical.not_not.mp fun h_j => hall_j ⟨j, h_j⟩
    rcases hj_ex with ⟨j, hij⟩
    refine ⟨i, j, ?_⟩
    have hMG : (seriesComp (singletonOrdinary p0 i) G).toExit p0 = false := by
      rw [toExit_series_singletonOrdinary_left, hG_false]
    have hMH : (seriesComp (singletonOrdinary p0 i) H).toExit p0 = false := by
      rw [toExit_series_singletonOrdinary_left, hH_false]
    simp only [queryExit]
    rw [toExit_series_singletonToExit_right p0 j _ hMG,
        toExit_series_singletonToExit_right p0 j _ hMH,
        series_singletonOrdinary_left, series_singletonOrdinary_left]
    exact hij
  · left
    refine ⟨i, ?_⟩
    simp only [queryExit, toExit_series_singletonOrdinary_left]
    exact h_ex

/-! ### 3. Joint Separation of All `2^(k(k+1))` Components & Concrete State Counts -/

/-- Theorem 3 (Joint Distinguishability of All `2^(k(k+1))` Components):
    Two legal components having the same ordinary summary and the same exit-row summary are identical! -/
theorem component_eq_of_ordSummary_and_exit_eq {k : ℕ}
    {G H : LegalComponent k}
    (h_ord : ordSummary G = ordSummary H)
    (h_exit : exitRowSummary G = exitRowSummary H) :
    G = H := by
  ext i j
  · exact congrFun (congrFun h_ord i) j
  · have hi := congrFun h_exit i
    unfold exitRowSummary at hi
    cases hG : G.toExit i <;> cases hH : H.toExit i
    · rfl
    · rw [hG, hH] at hi; simp at hi
    · rw [hG, hH] at hi; simp at hi
    · rfl

/-- Theorem 4 (Exact `AD2.9-Q` State Count Formulas at `k = 2`, `k = 3`, and `k = 4`): -/
theorem ad29q_state_counts_k2_k3_k4 :
    (2 ^ (2 * 2) = 16 ∧ (2 ^ 2 + 1) ^ 2 = 25 ∧ 2 ^ (2 * (2 + 1)) = 64) ∧
    (2 ^ (3 * 3) = 512 ∧ (2 ^ 3 + 1) ^ 3 = 729 ∧ 2 ^ (3 * (3 + 1)) = 4096) ∧
    (2 ^ (4 * 4) = 65536 ∧ (2 ^ 4 + 1) ^ 4 = 83521 ∧ 2 ^ (4 * (4 + 1)) = 1048576) := by
  decide

end PhaseAD29QPortAutomata
