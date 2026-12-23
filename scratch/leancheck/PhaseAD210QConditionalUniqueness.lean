/-
  PhaseAD210QConditionalUniqueness.lean
  =====================================
  Kernel-checked Lean 4 formalization of the `AD2.10-Q` conditional uniqueness
  theorems and sharpness countermodels (`Carbon_AD210Q.md` Item 3):

  1. Abstract Semilattice Monotonicity & Finite Join Expansion.
  2. Ordinary Matrix-Unit Conditional Uniqueness (`OrdRel k`, formalized first):
     `ordinary_matrix_unit_conditional_uniqueness`.
  3. Surviving Exit Variants (`JointRel k` and `SatExitRel k` for `2 ≤ k`), with
     explicit distinction between `ord_zero_right : R_{i,j} * ⊥ = ⊥` and
     `exit_zero_right : E_i * ⊥ = E_i` (nonempty right-join preservation vs zero)
     and model inhabitation proofs:
     `joint_exit_conditional_uniqueness`, `saturated_exit_conditional_uniqueness`.
  4. Five Constructive Sharpness Countermodels:
     - `thinOrdMul_sharpness` (dropping associativity)
     - `threePortTopMul_sharpness` (dropping binary distributivity while keeping
       monotonicity, zero annihilation, and 2-label subalgebra exactness)
     - `topFloorMul_sharpness` (dropping zero annihilation while keeping associativity
       and nonempty binary join distributivity)
     - `satForgetExitMul_sharpness` (testing full-row support of saturated exit
       generators in `SatExitRel 3`)
     - `parityGradedMul_hidden_generator_breaks_uniqueness` (proving additional hidden
       generators break uniqueness even under associativity + distributivity + zero +
       exact 2-label subalgebras!)

  Zero `sorry`, zero custom axioms.
-/

import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Finset.Lattice.Fold

namespace PhaseAD210QConditionalUniqueness

/-! ## Part I: Derived Monotonicity & Finite Join Lemmas -/

section SemilatticeMonotonicity

variable {α : Type*} [SemilatticeSup α]

lemma mul_mono_left_of_left_distrib (mul : α → α → α)
    (h_left : ∀ x y z : α, mul (x ⊔ y) z = mul x z ⊔ mul y z)
    {x y : α} (hxy : x ≤ y) (z : α) :
    mul x z ≤ mul y z := by
  have hsup : x ⊔ y = y := sup_eq_right.mpr hxy
  have hmul : mul x z ⊔ mul y z = mul y z := by
    rw [← h_left, hsup]
  exact sup_eq_right.mp hmul

lemma mul_mono_right_of_right_distrib (mul : α → α → α)
    (h_right : ∀ x y z : α, mul x (y ⊔ z) = mul x y ⊔ mul x z)
    (x : α) {y z : α} (hyz : y ≤ z) :
    mul x y ≤ mul x z := by
  have hsup : y ⊔ z = z := sup_eq_right.mpr hyz
  have hmul : mul x y ⊔ mul x z = mul x z := by
    rw [← h_right, hsup]
  exact sup_eq_right.mp hmul

lemma finset_sup_mul_of_distrib {ι : Type*} [DecidableEq ι] [OrderBot α]
    (mul : α → α → α)
    (h_zero_left : ∀ z : α, mul ⊥ z = ⊥)
    (h_left : ∀ x y z : α, mul (x ⊔ y) z = mul x z ⊔ mul y z)
    (s : Finset ι) (f : ι → α) (z : α) :
    mul (s.sup f) z = s.sup (fun a => mul (f a) z) := by
  induction s using Finset.induction_on with
  | empty =>
    simp [h_zero_left]
  | @insert a s ha ih =>
    rw [Finset.sup_insert, Finset.sup_insert, h_left, ih]

lemma mul_finset_sup_of_right_zero_on_elem {ι : Type*} [DecidableEq ι] [OrderBot α]
    (mul : α → α → α) (x : α)
    (hx_zero : mul x ⊥ = ⊥)
    (h_right : ∀ y z : α, mul x (y ⊔ z) = mul x y ⊔ mul x z)
    (s : Finset ι) (f : ι → α) :
    mul x (s.sup f) = s.sup (fun b => mul x (f b)) := by
  induction s using Finset.induction_on with
  | empty =>
    simp [hx_zero]
  | @insert b s hb ih =>
    rw [Finset.sup_insert, Finset.sup_insert, h_right, ih]

lemma mul_finset_sup_const_of_absorbing_elem {ι : Type*} [DecidableEq ι] [OrderBot α]
    (mul : α → α → α) (e : α)
    (he_zero : mul e ⊥ = e)
    (h_right : ∀ y z : α, mul e (y ⊔ z) = mul e y ⊔ mul e z)
    (s : Finset ι) (f : ι → α)
    (hf : ∀ b ∈ s, mul e (f b) = e) :
    mul e (s.sup f) = e := by
  induction s using Finset.induction_on with
  | empty =>
    simpa using he_zero
  | @insert b s hb ih =>
    rw [Finset.sup_insert, h_right]
    have hb_eq : mul e (f b) = e := hf b (Finset.mem_insert_self b s)
    have hs_eq : mul e (s.sup f) = e :=
      ih (fun c hc => hf c (Finset.mem_insert_of_mem hc))
    rw [hb_eq, hs_eq, sup_idem]

end SemilatticeMonotonicity

/-! ## Part II: Ordinary Matrix-Unit Conditional Uniqueness (`OrdRel k`, `16 -> 512`) -/

abbrev OrdRel (k : ℕ) := Fin k → Fin k → Bool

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

def ordBoolMatMul {k : ℕ} (A B : OrdRel k) : OrdRel k :=
  fun i l => anyFin k (fun j => A i j && B j l)

def ordUnit {k : ℕ} (i j : Fin k) : OrdRel k :=
  fun u v => decide (u = i ∧ v = j)

@[simp]
lemma ordUnit_apply_self {k : ℕ} (i j : Fin k) :
    ordUnit i j i j = true := by
  simp [ordUnit]

lemma ordUnit_le_iff {k : ℕ} (i j : Fin k) (Y : OrdRel k) :
    ordUnit i j ≤ Y ↔ Y i j = true := by
  constructor
  · intro h
    have hij : ordUnit i j i j ≤ Y i j := h i j
    simp only [ordUnit_apply_self] at hij
    cases hy : Y i j
    · rw [hy] at hij
      exact absurd (hij rfl) Bool.false_ne_true
    · rfl
  · intro h u v
    by_cases huv : u = i ∧ v = j
    · rcases huv with ⟨rfl, rfl⟩
      simp [ordUnit, h]
    · simp [ordUnit, huv]

lemma ordUnit_ne_bot {k : ℕ} (i j : Fin k) :
    ordUnit i j ≠ (⊥ : OrdRel k) := by
  intro h
  have hij := congrFun (congrFun h i) j
  simp [ordUnit] at hij

lemma ordRel_sup_eval {k : ℕ} (A : OrdRel k) (s : Finset (Fin k × Fin k)) (u v : Fin k) :
    s.sup (fun p => if A p.1 p.2 = true then ordUnit p.1 p.2 else (⊥ : OrdRel k)) u v =
      decide ((u, v) ∈ s ∧ A u v = true) := by
  induction s using Finset.induction_on with
  | empty =>
    simp
  | @insert p s hp ih =>
    rw [Finset.sup_insert]
    change ((if A p.1 p.2 = true then ordUnit p.1 p.2 else (⊥ : OrdRel k)) u v ||
            s.sup (fun q => if A q.1 q.2 = true then ordUnit q.1 q.2 else ⊥) u v) = _
    rw [ih]
    by_cases hAp : A p.1 p.2 = true
    · rw [if_pos hAp]
      apply Bool.eq_iff_iff.mpr
      simp only [ordUnit, Bool.or_eq_true, decide_eq_true_eq, Finset.mem_insert]
      constructor
      · rintro (⟨rfl, rfl⟩ | ⟨hmem, hAuv⟩)
        · exact ⟨Or.inl (Prod.eta p).symm, hAp⟩
        · exact ⟨Or.inr hmem, hAuv⟩
      · rintro ⟨heq | hmem, hAuv⟩
        · exact Or.inl ⟨(Prod.mk.inj heq).1, (Prod.mk.inj heq).2⟩
        · exact Or.inr ⟨hmem, hAuv⟩
    · rw [if_neg hAp]
      have hbot_uv : (⊥ : OrdRel k) u v = false := rfl
      rw [hbot_uv, Bool.false_or]
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, Finset.mem_insert]
      constructor
      · rintro ⟨hmem, hAuv⟩
        exact ⟨Or.inr hmem, hAuv⟩
      · rintro ⟨heq | hmem, hAuv⟩
        · exfalso
          have hu : u = p.1 := (Prod.mk.inj heq).1
          have hv : v = p.2 := (Prod.mk.inj heq).2
          rw [hu, hv] at hAuv
          exact hAp hAuv
        · exact ⟨hmem, hAuv⟩

lemma ordRel_eq_sup_units {k : ℕ} (A : OrdRel k) :
    A = (Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => if A p.1 p.2 = true then ordUnit p.1 p.2 else ⊥) := by
  ext u v
  rw [ordRel_sup_eval]
  cases A u v <;> simp

structure OrdinaryMatrixUnitHypotheses (k : ℕ) (mul : OrdRel k → OrdRel k → OrdRel k) : Prop where
  assoc : ∀ x y z : OrdRel k, mul (mul x y) z = mul x (mul y z)
  left_distrib : ∀ x y z : OrdRel k, mul (x ⊔ y) z = mul x z ⊔ mul y z
  right_distrib : ∀ x y z : OrdRel k, mul x (y ⊔ z) = mul x y ⊔ mul x z
  zero_left : ∀ z : OrdRel k, mul ⊥ z = ⊥
  zero_right : ∀ x : OrdRel k, mul x ⊥ = ⊥
  unit_right_diag : ∀ i j : Fin k, mul (ordUnit i j) (ordUnit j j) = ordUnit i j
  unit_left_diag : ∀ j l : Fin k, mul (ordUnit j j) (ordUnit j l) = ordUnit j l
  diag_mismatch : ∀ j k' : Fin k, j ≠ k' → mul (ordUnit j j) (ordUnit k' k') = ⊥
  unit_two_label_return : ∀ j l : Fin k, mul (ordUnit j l) (ordUnit l j) = ordUnit j j

theorem ordUnit_mul_mismatch {k : ℕ} {mul : OrdRel k → OrdRel k → OrdRel k}
    (H : OrdinaryMatrixUnitHypotheses k mul)
    (i j k' l : Fin k) (hjk : j ≠ k') :
    mul (ordUnit i j) (ordUnit k' l) = ⊥ := by
  calc
    mul (ordUnit i j) (ordUnit k' l)
        = mul (mul (ordUnit i j) (ordUnit j j)) (mul (ordUnit k' k') (ordUnit k' l)) := by
            rw [H.unit_right_diag, H.unit_left_diag]
    _ = mul (ordUnit i j) (mul (mul (ordUnit j j) (ordUnit k' k')) (ordUnit k' l)) := by
            rw [H.assoc, ← H.assoc (ordUnit j j) (ordUnit k' k') (ordUnit k' l)]
    _ = mul (ordUnit i j) (mul ⊥ (ordUnit k' l)) := by
            rw [H.diag_mismatch j k' hjk]
    _ = ⊥ := by
            rw [H.zero_left, H.zero_right]

theorem ordUnit_mul_match {k : ℕ} {mul : OrdRel k → OrdRel k → OrdRel k}
    (H : OrdinaryMatrixUnitHypotheses k mul)
    (i j l : Fin k) :
    mul (ordUnit i j) (ordUnit j l) = ordUnit i l := by
  set Y := mul (ordUnit i j) (ordUnit j l)
  have h_row : ∀ u v : Fin k, Y u v = true → u = i := by
    intro u v hYuv
    by_contra hui
    have hle : ordUnit u v ≤ Y := (ordUnit_le_iff u v Y).mpr hYuv
    have hmono := mul_mono_right_of_right_distrib mul H.right_distrib (ordUnit u u) hle
    rw [H.unit_left_diag] at hmono
    have hDuY : mul (ordUnit u u) Y = ⊥ := by
      dsimp [Y]
      rw [← H.assoc, ordUnit_mul_mismatch H u u i j hui, H.zero_left]
    rw [hDuY] at hmono
    have hfalse := (ordUnit_le_iff u v ⊥).mp hmono
    simp at hfalse
  have h_col : ∀ u v : Fin k, Y u v = true → v = l := by
    intro u v hYuv
    by_contra hvl
    have hle : ordUnit u v ≤ Y := (ordUnit_le_iff u v Y).mpr hYuv
    have hmono := mul_mono_left_of_left_distrib mul H.left_distrib hle (ordUnit v v)
    rw [H.unit_right_diag] at hmono
    have hYDv : mul Y (ordUnit v v) = ⊥ := by
      dsimp [Y]
      rw [H.assoc, ordUnit_mul_mismatch H j l v v (Ne.symm hvl), H.zero_right]
    rw [hYDv] at hmono
    have hfalse := (ordUnit_le_iff u v ⊥).mp hmono
    simp at hfalse
  have hY_il : Y i l = true := by
    by_cases h : Y i l = true
    · exact h
    · exfalso
      have hY_bot : Y = ⊥ := by
        ext u v
        by_cases huv : Y u v = true
        · have hu := h_row u v huv
          have hv := h_col u v huv
          subst hu; subst hv
          exact False.elim (h huv)
        · simpa using huv
      have hret : mul Y (ordUnit l j) = ordUnit i j := by
        dsimp [Y]
        rw [H.assoc, H.unit_two_label_return, H.unit_right_diag]
      rw [hY_bot, H.zero_left] at hret
      exact ordUnit_ne_bot i j hret.symm
  ext u v
  by_cases huv : u = i ∧ v = l
  · rcases huv with ⟨rfl, rfl⟩
    simp [ordUnit, hY_il]
  · have hnot : Y u v = false := by
      by_cases htrue : Y u v = true
      · exfalso
        exact huv ⟨h_row u v htrue, h_col u v htrue⟩
      · simpa using htrue
    simp [ordUnit, huv, hnot]

lemma ordBoolMatMul_satisfies_hypotheses (k : ℕ) :
    OrdinaryMatrixUnitHypotheses k (@ordBoolMatMul k) where
  assoc := by
    intro x y z
    ext i m
    apply Bool.eq_iff_iff.mpr
    simp only [ordBoolMatMul, anyFin_eq_true, Bool.and_eq_true]
    constructor
    · rintro ⟨l, ⟨j, hxj, hjl⟩, hlm⟩
      exact ⟨j, hxj, ⟨l, hjl, hlm⟩⟩
    · rintro ⟨j, hxj, ⟨l, hjl, hlm⟩⟩
      exact ⟨l, ⟨j, hxj, hjl⟩, hlm⟩
  left_distrib := by
    intro x y z
    ext i l
    apply Bool.eq_iff_iff.mpr
    change anyFin k (fun j => (x i j || y i j) && z j l) = true ↔
      (anyFin k (fun j => x i j && z j l) || anyFin k (fun j => y i j && z j l)) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true, or_and_right, exists_or]
  right_distrib := by
    intro x y z
    ext i l
    apply Bool.eq_iff_iff.mpr
    change anyFin k (fun j => x i j && (y j l || z j l)) = true ↔
      (anyFin k (fun j => x i j && y j l) || anyFin k (fun j => x i j && z j l)) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true, and_or_left, exists_or]
  zero_left := by
    intro z; ext i l
    change anyFin k (fun j => false && z j l) = false
    simp
  zero_right := by
    intro x; ext i l
    change anyFin k (fun j => x i j && false) = false
    simp
  unit_right_diag := by
    intro i j; ext u v
    apply Bool.eq_iff_iff.mpr
    simp [ordBoolMatMul, ordUnit]
  unit_left_diag := by
    intro j l; ext u v
    apply Bool.eq_iff_iff.mpr
    simp [ordBoolMatMul, ordUnit]
  diag_mismatch := by
    intro j k' hjk; ext u v
    change anyFin k (fun z => ordUnit j j u z && ordUnit k' k' z v) = false
    rw [anyFin_eq_false]
    intro z
    by_cases hzj : z = j
    · subst hzj
      have hne : ¬ (z = k' ∧ v = k') := fun h => hjk h.1
      simp [ordUnit, hne]
    · simp [ordUnit, hzj]
  unit_two_label_return := by
    intro j l; ext u v
    apply Bool.eq_iff_iff.mpr
    simp [ordBoolMatMul, ordUnit]

theorem ordinary_matrix_unit_conditional_uniqueness {k : ℕ}
    (mul : OrdRel k → OrdRel k → OrdRel k)
    (H : OrdinaryMatrixUnitHypotheses k mul) :
    ∀ A B : OrdRel k, mul A B = ordBoolMatMul A B := by
  have Href := ordBoolMatMul_satisfies_hypotheses k
  have h_units : ∀ p q : Fin k × Fin k,
      mul (ordUnit p.1 p.2) (ordUnit q.1 q.2) = ordBoolMatMul (ordUnit p.1 p.2) (ordUnit q.1 q.2) := by
    intro p q
    by_cases hpq : p.2 = q.1
    · rw [hpq, ordUnit_mul_match H, ordUnit_mul_match Href]
    · rw [ordUnit_mul_mismatch H p.1 p.2 q.1 q.2 hpq,
          ordUnit_mul_mismatch Href p.1 p.2 q.1 q.2 hpq]
  intro A B
  conv_lhs => rw [ordRel_eq_sup_units A, ordRel_eq_sup_units B]
  conv_rhs => rw [ordRel_eq_sup_units A, ordRel_eq_sup_units B]
  rw [finset_sup_mul_of_distrib mul H.zero_left H.left_distrib,
      finset_sup_mul_of_distrib ordBoolMatMul Href.zero_left Href.left_distrib]
  apply Finset.sup_congr rfl
  intro p _
  by_cases hA : A p.1 p.2 = true
  · simp only [hA, ↓reduceIte]
    rw [mul_finset_sup_of_right_zero_on_elem mul (ordUnit p.1 p.2) (H.zero_right _) (H.right_distrib _),
        mul_finset_sup_of_right_zero_on_elem ordBoolMatMul (ordUnit p.1 p.2) (Href.zero_right _) (Href.right_distrib _)]
    apply Finset.sup_congr rfl
    intro q _
    by_cases hB : B q.1 q.2 = true
    · simp [hB, h_units p q]
    · simp [hB, H.zero_right, Href.zero_right]
  · simp [hA, H.zero_left, Href.zero_left]

/-! ## Part III: Surviving Exit Variants (`64 -> 4096` Unsaturated & `25 -> 729` Saturated) -/

abbrev JointRel (k : ℕ) := OrdRel k × (Fin k → Bool)

def jointBoolMul {k : ℕ} (A B : JointRel k) : JointRel k :=
  (ordBoolMatMul A.1 B.1,
   fun i => A.2 i || anyFin k (fun j => A.1 i j && B.2 j))

def jointOrdUnit {k : ℕ} (i j : Fin k) : JointRel k :=
  (ordUnit i j, ⊥)

def jointExitUnit {k : ℕ} (i : Fin k) : JointRel k :=
  (⊥, fun u => decide (u = i))

lemma jointOrdUnit_le_iff {k : ℕ} (i j : Fin k) (Y : JointRel k) :
    jointOrdUnit i j ≤ Y ↔ Y.1 i j = true := by
  constructor
  · intro h
    exact (ordUnit_le_iff i j Y.1).mp h.1
  · intro h
    exact ⟨(ordUnit_le_iff i j Y.1).mpr h, bot_le⟩

lemma jointExitUnit_le_iff {k : ℕ} (i : Fin k) (Y : JointRel k) :
    jointExitUnit i ≤ Y ↔ Y.2 i = true := by
  constructor
  · intro h
    have hi : (jointExitUnit i).2 i ≤ Y.2 i := h.2 i
    simp only [jointExitUnit, decide_true] at hi
    cases hy : Y.2 i
    · rw [hy] at hi
      exact absurd (hi rfl) Bool.false_ne_true
    · rfl
  · intro h
    refine ⟨bot_le, ?_⟩
    intro u
    by_cases hui : u = i
    · subst hui; simp [jointExitUnit, h]
    · simp [jointExitUnit, hui]

lemma jointOrdUnit_ne_bot {k : ℕ} (i j : Fin k) :
    jointOrdUnit i j ≠ (⊥ : JointRel k) := by
  intro h
  exact ordUnit_ne_bot i j (congrArg Prod.fst h)

structure JointExitHypotheses (k : ℕ) (mul : JointRel k → JointRel k → JointRel k) : Prop where
  two_le_k : 2 ≤ k
  assoc : ∀ x y z : JointRel k, mul (mul x y) z = mul x (mul y z)
  left_distrib : ∀ x y z : JointRel k, mul (x ⊔ y) z = mul x z ⊔ mul y z
  right_distrib : ∀ x y z : JointRel k, mul x (y ⊔ z) = mul x y ⊔ mul x z
  zero_left : ∀ z : JointRel k, mul ⊥ z = ⊥
  ord_zero_right : ∀ i j : Fin k, mul (jointOrdUnit i j) ⊥ = ⊥
  exit_zero_right : ∀ i : Fin k, mul (jointExitUnit i) ⊥ = jointExitUnit i
  ord_right_diag : ∀ i j : Fin k, mul (jointOrdUnit i j) (jointOrdUnit j j) = jointOrdUnit i j
  ord_left_diag : ∀ j l : Fin k, mul (jointOrdUnit j j) (jointOrdUnit j l) = jointOrdUnit j l
  diag_mismatch : ∀ j k' : Fin k, j ≠ k' → mul (jointOrdUnit j j) (jointOrdUnit k' k') = ⊥
  ord_two_label_return : ∀ j l : Fin k, mul (jointOrdUnit j l) (jointOrdUnit l j) = jointOrdUnit j j
  ord_to_exit_match : ∀ i j : Fin k, mul (jointOrdUnit i j) (jointExitUnit j) = jointExitUnit i
  exit_mul_ord_two_label : ∀ j l : Fin k, mul (jointExitUnit j) (jointOrdUnit j l) = jointExitUnit j
  exit_mul_diag_two_label : ∀ p v : Fin k, mul (jointExitUnit p) (jointOrdUnit v v) = jointExitUnit p
  exit_mul_exit_two_label : ∀ i j : Fin k, mul (jointExitUnit i) (jointExitUnit j) = jointExitUnit i

lemma exists_ne_fin {k : ℕ} (hk : 2 ≤ k) (l : Fin k) : ∃ v : Fin k, v ≠ l := by
  let v0 : Fin k := ⟨0, by omega⟩
  let v1 : Fin k := ⟨1, by omega⟩
  by_cases hl : l = v0
  · refine ⟨v1, ?_⟩
    rw [hl]; intro h; injection h with h'; omega
  · exact ⟨v0, Ne.symm hl⟩

theorem jointOrdUnit_mul_mismatch {k : ℕ} {mul : JointRel k → JointRel k → JointRel k}
    (H : JointExitHypotheses k mul) (i j k' l : Fin k) (hjk : j ≠ k') :
    mul (jointOrdUnit i j) (jointOrdUnit k' l) = ⊥ := by
  calc
    mul (jointOrdUnit i j) (jointOrdUnit k' l)
        = mul (mul (jointOrdUnit i j) (jointOrdUnit j j))
              (mul (jointOrdUnit k' k') (jointOrdUnit k' l)) := by
            rw [H.ord_right_diag, H.ord_left_diag]
    _ = mul (jointOrdUnit i j)
            (mul (mul (jointOrdUnit j j) (jointOrdUnit k' k')) (jointOrdUnit k' l)) := by
            rw [H.assoc, ← H.assoc (jointOrdUnit j j)]
    _ = ⊥ := by
            rw [H.diag_mismatch j k' hjk, H.zero_left, H.ord_zero_right]

theorem jointOrdUnit_mul_match {k : ℕ} {mul : JointRel k → JointRel k → JointRel k}
    (H : JointExitHypotheses k mul) (i j l : Fin k) :
    mul (jointOrdUnit i j) (jointOrdUnit j l) = jointOrdUnit i l := by
  set Y := mul (jointOrdUnit i j) (jointOrdUnit j l)
  have h_no_exit : ∀ p : Fin k, Y.2 p = false := by
    intro p
    by_cases hp : Y.2 p = true
    · exfalso
      obtain ⟨v, hvl⟩ := exists_ne_fin H.two_le_k l
      have hle : jointExitUnit p ≤ Y := (jointExitUnit_le_iff p Y).mpr hp
      have hmono := mul_mono_left_of_left_distrib mul H.left_distrib hle (jointOrdUnit v v)
      rw [H.exit_mul_diag_two_label p v] at hmono
      have hYDv : mul Y (jointOrdUnit v v) = ⊥ := by
        dsimp [Y]
        rw [H.assoc, jointOrdUnit_mul_mismatch H j l v v (Ne.symm hvl), H.ord_zero_right]
      rw [hYDv] at hmono
      have hbot := (jointExitUnit_le_iff p ⊥).mp hmono
      simp at hbot
    · simpa using hp
  have h_row : ∀ u v : Fin k, Y.1 u v = true → u = i := by
    intro u v huv
    by_contra hui
    have hle : jointOrdUnit u v ≤ Y := (jointOrdUnit_le_iff u v Y).mpr huv
    have hmono := mul_mono_right_of_right_distrib mul H.right_distrib (jointOrdUnit u u) hle
    rw [H.ord_left_diag] at hmono
    have hDuY : mul (jointOrdUnit u u) Y = ⊥ := by
      dsimp [Y]
      rw [← H.assoc, jointOrdUnit_mul_mismatch H u u i j hui, H.zero_left]
    rw [hDuY] at hmono
    have hbot := (jointOrdUnit_le_iff u v ⊥).mp hmono
    simp at hbot
  have h_col : ∀ u v : Fin k, Y.1 u v = true → v = l := by
    intro u v huv
    by_contra hvl
    have hle : jointOrdUnit u v ≤ Y := (jointOrdUnit_le_iff u v Y).mpr huv
    have hmono := mul_mono_left_of_left_distrib mul H.left_distrib hle (jointOrdUnit v v)
    rw [H.ord_right_diag] at hmono
    have hYDv : mul Y (jointOrdUnit v v) = ⊥ := by
      dsimp [Y]
      rw [H.assoc, jointOrdUnit_mul_mismatch H j l v v (Ne.symm hvl), H.ord_zero_right]
    rw [hYDv] at hmono
    have hbot := (jointOrdUnit_le_iff u v ⊥).mp hmono
    simp at hbot
  have hY_il : Y.1 i l = true := by
    by_cases h : Y.1 i l = true
    · exact h
    · exfalso
      have hY_bot : Y = ⊥ := by
        ext u v
        · by_cases huv : Y.1 u v = true
          · have hu := h_row u v huv; have hv := h_col u v huv
            subst hu; subst hv; exact False.elim (h huv)
          · simpa using huv
        · exact h_no_exit u
      have hret : mul Y (jointOrdUnit l j) = jointOrdUnit i j := by
        dsimp [Y]
        rw [H.assoc, H.ord_two_label_return, H.ord_right_diag]
      rw [hY_bot, H.zero_left] at hret
      exact jointOrdUnit_ne_bot i j hret.symm
  ext u v
  · by_cases huv : u = i ∧ v = l
    · rcases huv with ⟨rfl, rfl⟩
      simp [jointOrdUnit, ordUnit, hY_il]
    · have hnot : Y.1 u v = false := by
        by_cases htrue : Y.1 u v = true
        · exfalso; exact huv ⟨h_row u v htrue, h_col u v htrue⟩
        · simpa using htrue
      simp [jointOrdUnit, ordUnit, huv, hnot]
  · simp [jointOrdUnit, h_no_exit u]

theorem jointOrd_mul_exit_mismatch {k : ℕ} {mul : JointRel k → JointRel k → JointRel k}
    (H : JointExitHypotheses k mul) (i j k' : Fin k) (hjk : j ≠ k') :
    mul (jointOrdUnit i j) (jointExitUnit k') = ⊥ := by
  calc
    mul (jointOrdUnit i j) (jointExitUnit k')
        = mul (mul (jointOrdUnit i j) (jointOrdUnit j j))
              (mul (jointOrdUnit k' k') (jointExitUnit k')) := by
            rw [H.ord_right_diag, H.ord_to_exit_match k' k']
    _ = mul (jointOrdUnit i j)
            (mul (mul (jointOrdUnit j j) (jointOrdUnit k' k')) (jointExitUnit k')) := by
            rw [H.assoc, ← H.assoc (jointOrdUnit j j)]
    _ = ⊥ := by
            rw [H.diag_mismatch j k' hjk, H.zero_left, H.ord_zero_right]

theorem jointExit_mul_ord_all {k : ℕ} {mul : JointRel k → JointRel k → JointRel k}
    (H : JointExitHypotheses k mul) (i k' l : Fin k) :
    mul (jointExitUnit i) (jointOrdUnit k' l) = jointExitUnit i := by
  calc
    mul (jointExitUnit i) (jointOrdUnit k' l)
        = mul (mul (jointOrdUnit i k') (jointExitUnit k')) (jointOrdUnit k' l) := by
            rw [H.ord_to_exit_match i k']
    _ = mul (jointOrdUnit i k') (mul (jointExitUnit k') (jointOrdUnit k' l)) := by
            rw [H.assoc]
    _ = jointExitUnit i := by
            rw [H.exit_mul_ord_two_label k' l, H.ord_to_exit_match i k']

lemma jointRel_eq_sup_units {k : ℕ} (X : JointRel k) :
    X = (Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else ⊥) ⊔
        (Finset.univ : Finset (Fin k)).sup
          (fun i => if X.2 i = true then jointExitUnit i else ⊥) := by
  let S_ord : JointRel k :=
    (Finset.univ : Finset (Fin k × Fin k)).sup
      (fun p => if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else ⊥)
  let S_ex : JointRel k :=
    (Finset.univ : Finset (Fin k)).sup
      (fun i => if X.2 i = true then jointExitUnit i else ⊥)
  have h1 : S_ord = (X.1, ⊥) := by
    have h_fst : ∀ (s : Finset (Fin k × Fin k)),
        (s.sup (fun p => if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else (⊥ : JointRel k))).1 =
        s.sup (fun p => if X.1 p.1 p.2 = true then ordUnit p.1 p.2 else ⊥) := by
      intro s
      induction s using Finset.induction_on with
      | empty => rfl
      | @insert p s hp ih =>
        rw [Finset.sup_insert, Finset.sup_insert]
        change ((if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else (⊥ : JointRel k)).1 ⊔ _) = _
        rw [ih]
        by_cases hXp : X.1 p.1 p.2 = true <;> simp [hXp, jointOrdUnit]
    have h_snd : ∀ (s : Finset (Fin k × Fin k)),
        (s.sup (fun p => if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else (⊥ : JointRel k))).2 = ⊥ := by
      intro s
      induction s using Finset.induction_on with
      | empty => rfl
      | @insert p s hp ih =>
        rw [Finset.sup_insert]
        change (if X.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else (⊥ : JointRel k)).2 ⊔ _ = ⊥
        rw [ih]
        by_cases hXp : X.1 p.1 p.2 = true <;> simp [hXp, jointOrdUnit]
    exact Prod.ext ((h_fst Finset.univ).trans (ordRel_eq_sup_units X.1).symm) (h_snd Finset.univ)
  have h2 : S_ex = (⊥, X.2) := by
    have h_fst : ∀ (s : Finset (Fin k)),
        (s.sup (fun i => if X.2 i = true then jointExitUnit i else (⊥ : JointRel k))).1 = ⊥ := by
      intro s
      induction s using Finset.induction_on with
      | empty => rfl
      | @insert i s hi ih =>
        rw [Finset.sup_insert]
        change (if X.2 i = true then jointExitUnit i else (⊥ : JointRel k)).1 ⊔ _ = ⊥
        rw [ih]
        by_cases hXi : X.2 i = true <;> simp [hXi, jointExitUnit]
    have h_snd : ∀ (s : Finset (Fin k)) (u : Fin k),
        (s.sup (fun i => if X.2 i = true then jointExitUnit i else (⊥ : JointRel k))).2 u =
          decide (u ∈ s ∧ X.2 u = true) := by
      intro s u
      induction s using Finset.induction_on with
      | empty => simp
      | @insert i s hi ih =>
        rw [Finset.sup_insert]
        change ((if X.2 i = true then jointExitUnit i else (⊥ : JointRel k)).2 u || _) = _
        rw [ih]
        by_cases hXi : X.2 i = true
        · rw [if_pos hXi]
          apply Bool.eq_iff_iff.mpr
          simp only [jointExitUnit, Bool.or_eq_true, decide_eq_true_eq, Finset.mem_insert]
          constructor
          · rintro (rfl | ⟨hmem, hXu⟩)
            · exact ⟨Or.inl rfl, hXi⟩
            · exact ⟨Or.inr hmem, hXu⟩
          · rintro ⟨rfl | hmem, hXu⟩
            · exact Or.inl rfl
            · exact Or.inr ⟨hmem, hXu⟩
        · rw [if_neg hXi]
          have hbot_u : (⊥ : JointRel k).2 u = false := rfl
          rw [hbot_u, Bool.false_or]
          apply Bool.eq_iff_iff.mpr
          simp only [decide_eq_true_eq, Finset.mem_insert]
          constructor
          · rintro ⟨hmem, hXu⟩
            exact ⟨Or.inr hmem, hXu⟩
          · rintro ⟨rfl | hmem, hXu⟩
            · exact False.elim (hXi hXu)
            · exact ⟨hmem, hXu⟩
    refine Prod.ext (h_fst Finset.univ) ?_
    ext u
    rw [h_snd]
    cases X.2 u <;> simp
  change X = S_ord ⊔ S_ex
  rw [h1, h2]
  ext u v <;> simp

lemma jointBoolMul_satisfies_hypotheses {k : ℕ} (hk : 2 ≤ k) :
    JointExitHypotheses k (@jointBoolMul k) where
  two_le_k := hk
  assoc := by
    intro x y z
    have hOrd := (ordBoolMatMul_satisfies_hypotheses k).assoc x.1 y.1 z.1
    ext u v
    · exact congrFun (congrFun hOrd u) v
    · apply Bool.eq_iff_iff.mpr
      simp only [jointBoolMul, ordBoolMatMul, Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      constructor
      · rintro ((hx | ⟨j, hxj, hyj⟩) | ⟨l, ⟨j, hxj, hjl⟩, hzl⟩)
        · exact Or.inl hx
        · exact Or.inr ⟨j, hxj, Or.inl hyj⟩
        · exact Or.inr ⟨j, hxj, Or.inr ⟨l, hjl, hzl⟩⟩
      · rintro (hx | ⟨j, hxj, hyj | ⟨l, hjl, hzl⟩⟩)
        · exact Or.inl (Or.inl hx)
        · exact Or.inl (Or.inr ⟨j, hxj, hyj⟩)
        · exact Or.inr ⟨l, ⟨j, hxj, hjl⟩, hzl⟩
  left_distrib := by
    intro x y z
    have hOrd := (ordBoolMatMul_satisfies_hypotheses k).left_distrib x.1 y.1 z.1
    ext u v
    · exact congrFun (congrFun hOrd u) v
    · apply Bool.eq_iff_iff.mpr
      change ((x.2 u || y.2 u) || anyFin k (fun j => (x.1 u j || y.1 u j) && z.2 j)) = true ↔
        ((x.2 u || anyFin k (fun j => x.1 u j && z.2 j)) ||
         (y.2 u || anyFin k (fun j => y.1 u j && z.2 j))) = true
      simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      constructor
      · rintro ((hx | hy) | ⟨j, hxj | hyj, hzj⟩)
        · exact Or.inl (Or.inl hx)
        · exact Or.inr (Or.inl hy)
        · exact Or.inl (Or.inr ⟨j, hxj, hzj⟩)
        · exact Or.inr (Or.inr ⟨j, hyj, hzj⟩)
      · rintro ((hx | ⟨j, hxj, hzj⟩) | (hy | ⟨j, hyj, hzj⟩))
        · exact Or.inl (Or.inl hx)
        · exact Or.inr ⟨j, Or.inl hxj, hzj⟩
        · exact Or.inl (Or.inr hy)
        · exact Or.inr ⟨j, Or.inr hyj, hzj⟩
  right_distrib := by
    intro x y z
    have hOrd := (ordBoolMatMul_satisfies_hypotheses k).right_distrib x.1 y.1 z.1
    ext u v
    · exact congrFun (congrFun hOrd u) v
    · apply Bool.eq_iff_iff.mpr
      change (x.2 u || anyFin k (fun j => x.1 u j && (y.2 j || z.2 j))) = true ↔
        ((x.2 u || anyFin k (fun j => x.1 u j && y.2 j)) ||
         (x.2 u || anyFin k (fun j => x.1 u j && z.2 j))) = true
      simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      constructor
      · rintro (hx | ⟨j, hxj, hyj | hzj⟩)
        · exact Or.inl (Or.inl hx)
        · exact Or.inl (Or.inr ⟨j, hxj, hyj⟩)
        · exact Or.inr (Or.inr ⟨j, hxj, hzj⟩)
      · rintro ((hx | ⟨j, hxj, hyj⟩) | (hx | ⟨j, hxj, hzj⟩))
        · exact Or.inl hx
        · exact Or.inr ⟨j, hxj, Or.inl hyj⟩
        · exact Or.inl hx
        · exact Or.inr ⟨j, hxj, Or.inr hzj⟩
  zero_left := by
    intro z
    ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_left z.1) u) v
    · change (false || anyFin k (fun j => false && z.2 j)) = false
      simp
  ord_zero_right := by
    intro i j
    ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_right (ordUnit i j)) u) v
    · change (false || anyFin k (fun z => ordUnit i j u z && false)) = false
      simp
  exit_zero_right := by
    intro i
    ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_left ⊥) u) v
    · change (decide (u = i) || anyFin k (fun z => false && false)) = decide (u = i)
      simp
  ord_right_diag := by
    intro i j; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).unit_right_diag i j) u) v
    · change (false || anyFin k (fun z => ordUnit i j u z && false)) = false
      simp
  ord_left_diag := by
    intro j l; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).unit_left_diag j l) u) v
    · change (false || anyFin k (fun z => ordUnit j j u z && false)) = false
      simp
  diag_mismatch := by
    intro j k' hjk; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).diag_mismatch j k' hjk) u) v
    · change (false || anyFin k (fun z => ordUnit j j u z && false)) = false
      simp
  ord_two_label_return := by
    intro j l; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).unit_two_label_return j l) u) v
    · change (false || anyFin k (fun z => ordUnit j l u z && false)) = false
      simp
  ord_to_exit_match := by
    intro i j; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_right (ordUnit i j)) u) v
    · apply Bool.eq_iff_iff.mpr
      change (false || anyFin k (fun z => ordUnit i j u z && decide (z = j))) = true ↔ decide (u = i) = true
      simp [ordUnit]
  exit_mul_ord_two_label := by
    intro j l; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_left (ordUnit j l)) u) v
    · change (decide (u = j) || anyFin k (fun z => false && false)) = decide (u = j)
      simp
  exit_mul_diag_two_label := by
    intro p v; ext u w
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_left (ordUnit v v)) u) w
    · change (decide (u = p) || anyFin k (fun z => false && false)) = decide (u = p)
      simp
  exit_mul_exit_two_label := by
    intro i j; ext u w
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses k).zero_left ⊥) u) w
    · change (decide (u = i) || anyFin k (fun z => false && decide (z = j))) = decide (u = i)
      simp

theorem jointExitUnit_mul_any {k : ℕ} {mul : JointRel k → JointRel k → JointRel k}
    (H : JointExitHypotheses k mul) (i : Fin k) (Y : JointRel k) :
    mul (jointExitUnit i) Y = jointExitUnit i := by
  rw [jointRel_eq_sup_units Y, H.right_distrib]
  have h_ord :
      mul (jointExitUnit i)
        ((Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => if Y.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else ⊥)) =
      jointExitUnit i := by
    apply mul_finset_sup_const_of_absorbing_elem mul (jointExitUnit i)
      (H.exit_zero_right i) (H.right_distrib _)
    intro p _
    by_cases hY : Y.1 p.1 p.2 = true
    · simp [hY, jointExit_mul_ord_all H i p.1 p.2]
    · simp [hY, H.exit_zero_right i]
  have h_ex :
      mul (jointExitUnit i)
        ((Finset.univ : Finset (Fin k)).sup
          (fun j => if Y.2 j = true then jointExitUnit j else ⊥)) =
      jointExitUnit i := by
    apply mul_finset_sup_const_of_absorbing_elem mul (jointExitUnit i)
      (H.exit_zero_right i) (H.right_distrib _)
    intro j _
    by_cases hY : Y.2 j = true
    · simp [hY, H.exit_mul_exit_two_label i j]
    · simp [hY, H.exit_zero_right i]
  rw [h_ord, h_ex, sup_idem]

theorem joint_exit_conditional_uniqueness {k : ℕ}
    (mul : JointRel k → JointRel k → JointRel k)
    (H : JointExitHypotheses k mul) :
    ∀ X Y : JointRel k, mul X Y = jointBoolMul X Y := by
  have Href := jointBoolMul_satisfies_hypotheses H.two_le_k
  have h_ord_Y : ∀ (i j : Fin k) (Y : JointRel k),
      mul (jointOrdUnit i j) Y = jointBoolMul (jointOrdUnit i j) Y := by
    intro i j Y
    conv_lhs => rw [jointRel_eq_sup_units Y]
    conv_rhs => rw [jointRel_eq_sup_units Y]
    rw [H.right_distrib, Href.right_distrib]
    congr 1
    · rw [mul_finset_sup_of_right_zero_on_elem mul (jointOrdUnit i j) (H.ord_zero_right i j) (H.right_distrib _),
          mul_finset_sup_of_right_zero_on_elem jointBoolMul (jointOrdUnit i j) (Href.ord_zero_right i j) (Href.right_distrib _)]
      apply Finset.sup_congr rfl
      intro q _
      by_cases hY : Y.1 q.1 q.2 = true
      · simp only [hY, ↓reduceIte]
        by_cases hjq : j = q.1
        · rw [hjq, jointOrdUnit_mul_match H, jointOrdUnit_mul_match Href]
        · rw [jointOrdUnit_mul_mismatch H i j q.1 q.2 hjq,
              jointOrdUnit_mul_mismatch Href i j q.1 q.2 hjq]
      · simp [hY, H.ord_zero_right, Href.ord_zero_right]
    · rw [mul_finset_sup_of_right_zero_on_elem mul (jointOrdUnit i j) (H.ord_zero_right i j) (H.right_distrib _),
          mul_finset_sup_of_right_zero_on_elem jointBoolMul (jointOrdUnit i j) (Href.ord_zero_right i j) (Href.right_distrib _)]
      apply Finset.sup_congr rfl
      intro k' _
      by_cases hY : Y.2 k' = true
      · simp only [hY, ↓reduceIte]
        by_cases hjk : j = k'
        · rw [hjk, H.ord_to_exit_match, Href.ord_to_exit_match]
        · rw [jointOrd_mul_exit_mismatch H i j k' hjk,
              jointOrd_mul_exit_mismatch Href i j k' hjk]
      · simp [hY, H.ord_zero_right, Href.ord_zero_right]
  intro X Y
  conv_lhs => rw [jointRel_eq_sup_units X]
  conv_rhs => rw [jointRel_eq_sup_units X]
  rw [H.left_distrib, Href.left_distrib]
  congr 1
  · rw [finset_sup_mul_of_distrib mul H.zero_left H.left_distrib,
        finset_sup_mul_of_distrib jointBoolMul Href.zero_left Href.left_distrib]
    apply Finset.sup_congr rfl
    intro p _
    by_cases hX : X.1 p.1 p.2 = true
    · simp [hX, h_ord_Y p.1 p.2 Y]
    · simp [hX, H.zero_left, Href.zero_left]
  · rw [finset_sup_mul_of_distrib mul H.zero_left H.left_distrib,
        finset_sup_mul_of_distrib jointBoolMul Href.zero_left Href.left_distrib]
    apply Finset.sup_congr rfl
    intro i _
    by_cases hX : X.2 i = true
    · simp [hX, jointExitUnit_mul_any H i Y, jointExitUnit_mul_any Href i Y]
    · simp [hX, H.zero_left, Href.zero_left]

/-! ### Saturated Absorbing-Exit Quotient Space (`SatExitRel k`, `25 -> 729` family) -/

def IsRowSaturated {k : ℕ} (X : JointRel k) : Prop :=
  ∀ i w : Fin k, X.2 i = true → X.1 i w = true

@[ext]
structure SatExitRel (k : ℕ) where
  val : JointRel k
  saturated : IsRowSaturated val

def satSup {k : ℕ} (X Y : SatExitRel k) : SatExitRel k where
  val := X.val ⊔ Y.val
  saturated := by
    intro i w h
    change (X.val.2 i || Y.val.2 i) = true at h
    change (X.val.1 i w || Y.val.1 i w) = true
    rcases Bool.or_eq_true_iff.mp h with hx | hy
    · exact Bool.or_eq_true_iff.mpr (Or.inl (X.saturated i w hx))
    · exact Bool.or_eq_true_iff.mpr (Or.inr (Y.saturated i w hy))

def satBot (k : ℕ) : SatExitRel k where
  val := ⊥
  saturated := by intro i w h; cases h

instance (k : ℕ) : SemilatticeSup (SatExitRel k) where
  le X Y := X.val ≤ Y.val
  le_refl X := le_refl X.val
  le_trans _ _ _ h1 h2 := le_trans h1 h2
  le_antisymm _ _ h1 h2 := SatExitRel.ext (le_antisymm h1 h2)
  sup := satSup
  le_sup_left X Y := (le_sup_left : X.val ≤ X.val ⊔ Y.val)
  le_sup_right X Y := (le_sup_right : Y.val ≤ X.val ⊔ Y.val)
  sup_le _ _ _ h1 h2 := (sup_le h1 h2 : _ ≤ _)

instance (k : ℕ) : OrderBot (SatExitRel k) where
  bot := satBot k
  bot_le _ := (bot_le : (⊥ : JointRel k) ≤ _)

@[simp]
lemma satSup_val {k : ℕ} (X Y : SatExitRel k) :
    (X ⊔ Y).val = X.val ⊔ Y.val := rfl

@[simp]
lemma satBot_val (k : ℕ) :
    (⊥ : SatExitRel k).val = ⊥ := rfl

def saturateJoint {k : ℕ} (X : JointRel k) : SatExitRel k where
  val := (fun i w => X.1 i w || X.2 i, X.2)
  saturated := by
    intro i w h
    change X.2 i = true at h
    change (X.1 i w || X.2 i) = true
    rw [h, Bool.or_true]

lemma saturateJoint_sup {k : ℕ} (U V : JointRel k) :
    saturateJoint (U ⊔ V) = saturateJoint U ⊔ saturateJoint V := by
  apply SatExitRel.ext
  ext i w
  · change ((U.1 i w || V.1 i w) || (U.2 i || V.2 i)) =
      ((U.1 i w || U.2 i) || (V.1 i w || V.2 i))
    cases U.1 i w <;> cases V.1 i w <;> cases U.2 i <;> cases V.2 i <;> rfl
  · rfl

lemma saturateJoint_jointBoolMul_congr {k : ℕ} (U V : JointRel k) :
    saturateJoint (jointBoolMul (saturateJoint U).val V) = saturateJoint (jointBoolMul U V) ∧
    saturateJoint (jointBoolMul U (saturateJoint V).val) = saturateJoint (jointBoolMul U V) := by
  constructor
  · apply SatExitRel.ext; ext u w
    · apply Bool.eq_iff_iff.mpr
      change (anyFin k (fun j => (U.1 u j || U.2 u) && V.1 j w) ||
              (U.2 u || anyFin k (fun j => (U.1 u j || U.2 u) && V.2 j))) = true ↔
        (anyFin k (fun j => U.1 u j && V.1 j w) ||
         (U.2 u || anyFin k (fun j => U.1 u j && V.2 j))) = true
      simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      constructor
      · rintro (⟨j, huj | hu2, hvjw⟩ | hu2 | ⟨j, huj | hu2, hvj⟩)
        · exact Or.inl ⟨j, huj, hvjw⟩
        · exact Or.inr (Or.inl hu2)
        · exact Or.inr (Or.inl hu2)
        · exact Or.inr (Or.inr ⟨j, huj, hvj⟩)
        · exact Or.inr (Or.inl hu2)
      · rintro (⟨j, huj, hvjw⟩ | hu2 | ⟨j, huj, hvj⟩)
        · exact Or.inl ⟨j, Or.inl huj, hvjw⟩
        · exact Or.inr (Or.inl hu2)
        · exact Or.inr (Or.inr ⟨j, Or.inl huj, hvj⟩)
    · apply Bool.eq_iff_iff.mpr
      change (U.2 u || anyFin k (fun j => (U.1 u j || U.2 u) && V.2 j)) = true ↔
        (U.2 u || anyFin k (fun j => U.1 u j && V.2 j)) = true
      simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      tauto
  · apply SatExitRel.ext; ext u w
    · apply Bool.eq_iff_iff.mpr
      change (anyFin k (fun j => U.1 u j && (V.1 j w || V.2 j)) ||
              (U.2 u || anyFin k (fun j => U.1 u j && V.2 j))) = true ↔
        (anyFin k (fun j => U.1 u j && V.1 j w) ||
         (U.2 u || anyFin k (fun j => U.1 u j && V.2 j))) = true
      simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
      constructor
      · rintro (⟨j, huj, hvjw | hvj⟩ | hu2 | ⟨j, huj, hvj⟩)
        · exact Or.inl ⟨j, huj, hvjw⟩
        · exact Or.inr (Or.inr ⟨j, huj, hvj⟩)
        · exact Or.inr (Or.inl hu2)
        · exact Or.inr (Or.inr ⟨j, huj, hvj⟩)
      · rintro (⟨j, huj, hvjw⟩ | hu2 | ⟨j, huj, hvj⟩)
        · exact Or.inl ⟨j, huj, Or.inl hvjw⟩
        · exact Or.inr (Or.inl hu2)
        · exact Or.inr (Or.inr ⟨j, huj, hvj⟩)
    · rfl

def satExitBoolMul {k : ℕ} (A B : SatExitRel k) : SatExitRel k :=
  saturateJoint (jointBoolMul A.val B.val)

def satOrdUnit {k : ℕ} (i j : Fin k) : SatExitRel k where
  val := jointOrdUnit i j
  saturated := by intro u w h; cases h

def satExitGen {k : ℕ} (i : Fin k) : SatExitRel k :=
  saturateJoint (jointExitUnit i)

lemma satOrdUnit_le_iff {k : ℕ} (i j : Fin k) (Y : SatExitRel k) :
    satOrdUnit i j ≤ Y ↔ Y.val.1 i j = true :=
  jointOrdUnit_le_iff i j Y.val

lemma satExitGen_le_iff {k : ℕ} (i : Fin k) (Y : SatExitRel k) :
    satExitGen i ≤ Y ↔ Y.val.2 i = true := by
  constructor
  · intro h
    have hi : (satExitGen i).val.2 i ≤ Y.val.2 i := h.2 i
    have hself : (satExitGen i).val.2 i = true := by
      simp [satExitGen, saturateJoint, jointExitUnit]
    rw [hself] at hi
    cases hy : Y.val.2 i
    · rw [hy] at hi
      exact absurd (hi rfl) Bool.false_ne_true
    · rfl
  · intro h
    refine ⟨?_, ?_⟩
    · intro u w
      by_cases hui : u = i
      · subst hui
        have hw := Y.saturated u w h
        simp [satExitGen, saturateJoint, jointExitUnit, hw]
      · simp [satExitGen, saturateJoint, jointExitUnit, hui]
    · intro u
      by_cases hui : u = i
      · subst hui; simp [satExitGen, saturateJoint, jointExitUnit, h]
      · simp [satExitGen, saturateJoint, jointExitUnit, hui]

lemma satOrdUnit_ne_bot {k : ℕ} (i j : Fin k) :
    satOrdUnit i j ≠ (⊥ : SatExitRel k) := by
  intro h
  exact jointOrdUnit_ne_bot i j (congrArg SatExitRel.val h)

structure SatExitHypotheses (k : ℕ) (mul : SatExitRel k → SatExitRel k → SatExitRel k) : Prop where
  two_le_k : 2 ≤ k
  assoc : ∀ x y z : SatExitRel k, mul (mul x y) z = mul x (mul y z)
  left_distrib : ∀ x y z : SatExitRel k, mul (x ⊔ y) z = mul x z ⊔ mul y z
  right_distrib : ∀ x y z : SatExitRel k, mul x (y ⊔ z) = mul x y ⊔ mul x z
  zero_left : ∀ z : SatExitRel k, mul ⊥ z = ⊥
  ord_zero_right : ∀ i j : Fin k, mul (satOrdUnit i j) ⊥ = ⊥
  exit_zero_right : ∀ i : Fin k, mul (satExitGen i) ⊥ = satExitGen i
  ord_right_diag : ∀ i j : Fin k, mul (satOrdUnit i j) (satOrdUnit j j) = satOrdUnit i j
  ord_left_diag : ∀ j l : Fin k, mul (satOrdUnit j j) (satOrdUnit j l) = satOrdUnit j l
  diag_mismatch : ∀ j k' : Fin k, j ≠ k' → mul (satOrdUnit j j) (satOrdUnit k' k') = ⊥
  ord_two_label_return : ∀ j l : Fin k, mul (satOrdUnit j l) (satOrdUnit l j) = satOrdUnit j j
  ord_to_exit_match : ∀ i j : Fin k, mul (satOrdUnit i j) (satExitGen j) = satExitGen i
  exit_mul_ord_two_label : ∀ j l : Fin k, mul (satExitGen j) (satOrdUnit j l) = satExitGen j
  exit_mul_diag_two_label : ∀ p v : Fin k, mul (satExitGen p) (satOrdUnit v v) = satExitGen p
  exit_mul_exit_two_label : ∀ i j : Fin k, mul (satExitGen i) (satExitGen j) = satExitGen i

theorem satOrdUnit_mul_mismatch {k : ℕ} {mul : SatExitRel k → SatExitRel k → SatExitRel k}
    (H : SatExitHypotheses k mul) (i j k' l : Fin k) (hjk : j ≠ k') :
    mul (satOrdUnit i j) (satOrdUnit k' l) = ⊥ := by
  calc
    mul (satOrdUnit i j) (satOrdUnit k' l)
        = mul (mul (satOrdUnit i j) (satOrdUnit j j))
              (mul (satOrdUnit k' k') (satOrdUnit k' l)) := by
            rw [H.ord_right_diag, H.ord_left_diag]
    _ = mul (satOrdUnit i j)
            (mul (mul (satOrdUnit j j) (satOrdUnit k' k')) (satOrdUnit k' l)) := by
            rw [H.assoc, ← H.assoc (satOrdUnit j j)]
    _ = ⊥ := by
            rw [H.diag_mismatch j k' hjk, H.zero_left, H.ord_zero_right]

theorem satOrdUnit_mul_match {k : ℕ} {mul : SatExitRel k → SatExitRel k → SatExitRel k}
    (H : SatExitHypotheses k mul) (i j l : Fin k) :
    mul (satOrdUnit i j) (satOrdUnit j l) = satOrdUnit i l := by
  set Y := mul (satOrdUnit i j) (satOrdUnit j l)
  have h_no_exit : ∀ p : Fin k, Y.val.2 p = false := by
    intro p
    by_cases hp : Y.val.2 p = true
    · exfalso
      obtain ⟨v, hvl⟩ := exists_ne_fin H.two_le_k l
      have hle : satExitGen p ≤ Y := (satExitGen_le_iff p Y).mpr hp
      have hmono := mul_mono_left_of_left_distrib mul H.left_distrib hle (satOrdUnit v v)
      rw [H.exit_mul_diag_two_label p v] at hmono
      have hYDv : mul Y (satOrdUnit v v) = ⊥ := by
        dsimp [Y]
        rw [H.assoc, satOrdUnit_mul_mismatch H j l v v (Ne.symm hvl), H.ord_zero_right]
      rw [hYDv] at hmono
      have hbot := (satExitGen_le_iff p ⊥).mp hmono
      cases hbot
    · simpa using hp
  have h_row : ∀ u v : Fin k, Y.val.1 u v = true → u = i := by
    intro u v huv
    by_contra hui
    have hle : satOrdUnit u v ≤ Y := (satOrdUnit_le_iff u v Y).mpr huv
    have hmono := mul_mono_right_of_right_distrib mul H.right_distrib (satOrdUnit u u) hle
    rw [H.ord_left_diag] at hmono
    have hDuY : mul (satOrdUnit u u) Y = ⊥ := by
      dsimp [Y]
      rw [← H.assoc, satOrdUnit_mul_mismatch H u u i j hui, H.zero_left]
    rw [hDuY] at hmono
    have hbot := (satOrdUnit_le_iff u v ⊥).mp hmono
    cases hbot
  have h_col : ∀ u v : Fin k, Y.val.1 u v = true → v = l := by
    intro u v huv
    by_contra hvl
    have hle : satOrdUnit u v ≤ Y := (satOrdUnit_le_iff u v Y).mpr huv
    have hmono := mul_mono_left_of_left_distrib mul H.left_distrib hle (satOrdUnit v v)
    rw [H.ord_right_diag] at hmono
    have hYDv : mul Y (satOrdUnit v v) = ⊥ := by
      dsimp [Y]
      rw [H.assoc, satOrdUnit_mul_mismatch H j l v v (Ne.symm hvl), H.ord_zero_right]
    rw [hYDv] at hmono
    have hbot := (satOrdUnit_le_iff u v ⊥).mp hmono
    cases hbot
  have hY_il : Y.val.1 i l = true := by
    by_cases h : Y.val.1 i l = true
    · exact h
    · exfalso
      have hY_bot : Y = ⊥ := by
        apply SatExitRel.ext
        ext u v
        · by_cases huv : Y.val.1 u v = true
          · have hu := h_row u v huv; have hv := h_col u v huv
            subst hu; subst hv; exact False.elim (h huv)
          · have hf : Y.val.1 u v = false := by simpa using huv
            exact hf
        · exact h_no_exit u
      have hret : mul Y (satOrdUnit l j) = satOrdUnit i j := by
        dsimp [Y]
        rw [H.assoc, H.ord_two_label_return, H.ord_right_diag]
      rw [hY_bot, H.zero_left] at hret
      exact satOrdUnit_ne_bot i j hret.symm
  apply SatExitRel.ext
  ext u v
  · by_cases huv : u = i ∧ v = l
    · rcases huv with ⟨rfl, rfl⟩
      simp [satOrdUnit, jointOrdUnit, ordUnit, hY_il]
    · have hnot : Y.val.1 u v = false := by
        by_cases htrue : Y.val.1 u v = true
        · exfalso; exact huv ⟨h_row u v htrue, h_col u v htrue⟩
        · simpa using htrue
      simp [satOrdUnit, jointOrdUnit, ordUnit, huv, hnot]
  · simp [satOrdUnit, jointOrdUnit, h_no_exit u]

theorem satOrd_mul_exit_mismatch {k : ℕ} {mul : SatExitRel k → SatExitRel k → SatExitRel k}
    (H : SatExitHypotheses k mul) (i j k' : Fin k) (hjk : j ≠ k') :
    mul (satOrdUnit i j) (satExitGen k') = ⊥ := by
  calc
    mul (satOrdUnit i j) (satExitGen k')
        = mul (mul (satOrdUnit i j) (satOrdUnit j j))
              (mul (satOrdUnit k' k') (satExitGen k')) := by
            rw [H.ord_right_diag, H.ord_to_exit_match k' k']
    _ = mul (satOrdUnit i j)
            (mul (mul (satOrdUnit j j) (satOrdUnit k' k')) (satExitGen k')) := by
            rw [H.assoc, ← H.assoc (satOrdUnit j j)]
    _ = ⊥ := by
            rw [H.diag_mismatch j k' hjk, H.zero_left, H.ord_zero_right]

theorem satExit_mul_ord_all {k : ℕ} {mul : SatExitRel k → SatExitRel k → SatExitRel k}
    (H : SatExitHypotheses k mul) (i k' l : Fin k) :
    mul (satExitGen i) (satOrdUnit k' l) = satExitGen i := by
  calc
    mul (satExitGen i) (satOrdUnit k' l)
        = mul (mul (satOrdUnit i k') (satExitGen k')) (satOrdUnit k' l) := by
            rw [H.ord_to_exit_match i k']
    _ = mul (satOrdUnit i k') (mul (satExitGen k') (satOrdUnit k' l)) := by
            rw [H.assoc]
    _ = satExitGen i := by
            rw [H.exit_mul_ord_two_label k' l, H.ord_to_exit_match i k']

lemma satExitRel_val_sup {k : ℕ} {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (f : ι → SatExitRel k) :
    (s.sup f).val = s.sup (fun a => (f a).val) := by
  induction s using Finset.induction_on with
  | empty => rfl
  | @insert a s ha ih =>
    rw [Finset.sup_insert, Finset.sup_insert, satSup_val, ih]

lemma satExitRel_eq_sup_units {k : ℕ} (X : SatExitRel k) :
    X = (Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => if X.val.1 p.1 p.2 = true then satOrdUnit p.1 p.2 else ⊥) ⊔
        (Finset.univ : Finset (Fin k)).sup
          (fun i => if X.val.2 i = true then satExitGen i else ⊥) := by
  apply SatExitRel.ext
  rw [satSup_val, satExitRel_val_sup, satExitRel_val_sup]
  have h_joint := jointRel_eq_sup_units X.val
  ext u v
  · have h_lhs :
        ((Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => (if X.val.1 p.1 p.2 = true then satOrdUnit p.1 p.2 else (⊥ : SatExitRel k)).val)).1 u v =
        X.val.1 u v := by
      have h_eq :
          (fun p : Fin k × Fin k => (if X.val.1 p.1 p.2 = true then satOrdUnit p.1 p.2 else (⊥ : SatExitRel k)).val) =
          (fun p : Fin k × Fin k => if X.val.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else ⊥) := by
        funext p
        by_cases hp : X.val.1 p.1 p.2 = true <;> simp [hp, satOrdUnit]
      rw [h_eq]
      have hfst := congrFun (congrFun (congrArg Prod.fst h_joint) u) v
      have h_ex_zero :
          ((Finset.univ : Finset (Fin k)).sup
            (fun i => if X.val.2 i = true then jointExitUnit i else (⊥ : JointRel k))).1 u v = false := by
        have : ∀ (s : Finset (Fin k)),
            (s.sup (fun i => if X.val.2 i = true then jointExitUnit i else (⊥ : JointRel k))).1 u v = false := by
          intro s
          induction s using Finset.induction_on with
          | empty => rfl
          | @insert i s hi ih =>
            rw [Finset.sup_insert]
            change ((if X.val.2 i = true then jointExitUnit i else (⊥ : JointRel k)).1 u v || _) = false
            rw [ih]
            by_cases hXi : X.val.2 i = true <;> simp [hXi, jointExitUnit]
        exact this Finset.univ
      change X.val.1 u v = (_ || _) at hfst
      rw [h_ex_zero, Bool.or_false] at hfst
      exact hfst.symm
    have h_ex_le :
        ((Finset.univ : Finset (Fin k)).sup
          (fun i => (if X.val.2 i = true then satExitGen i else (⊥ : SatExitRel k)).val)).1 u v = true →
        X.val.1 u v = true := by
      have : ∀ (s : Finset (Fin k)),
          (s.sup (fun i => (if X.val.2 i = true then satExitGen i else (⊥ : SatExitRel k)).val)).1 u v = true →
          X.val.1 u v = true := by
        intro s
        induction s using Finset.induction_on with
        | empty => intro h; cases h
        | @insert i s hi ih =>
          rw [Finset.sup_insert]
          intro h
          change ((if X.val.2 i = true then satExitGen i else (⊥ : SatExitRel k)).val.1 u v || _) = true at h
          rcases Bool.or_eq_true_iff.mp h with h1 | h2
          · by_cases hXi : X.val.2 i = true
            · simp [hXi, satExitGen, saturateJoint, jointExitUnit] at h1
              subst h1
              exact X.saturated u v hXi
            · simp [hXi] at h1
          · exact ih h2
      exact this Finset.univ
    change X.val.1 u v = (_ || _)
    rw [h_lhs]
    cases h_rhs : ((Finset.univ : Finset (Fin k)).sup
      (fun i => (if X.val.2 i = true then satExitGen i else (⊥ : SatExitRel k)).val)).1 u v
    · simp
    · rw [h_ex_le h_rhs]; simp
  · have h_eq1 :
        (fun p : Fin k × Fin k => (if X.val.1 p.1 p.2 = true then satOrdUnit p.1 p.2 else (⊥ : SatExitRel k)).val) =
        (fun p : Fin k × Fin k => if X.val.1 p.1 p.2 = true then jointOrdUnit p.1 p.2 else ⊥) := by
      funext p
      by_cases hp : X.val.1 p.1 p.2 = true <;> simp [hp, satOrdUnit]
    have h_snd2 : ∀ (s : Finset (Fin k)),
        (s.sup (fun i => (if X.val.2 i = true then satExitGen i else (⊥ : SatExitRel k)).val)).2 u =
        (s.sup (fun i => if X.val.2 i = true then jointExitUnit i else (⊥ : JointRel k))).2 u := by
      intro s
      induction s using Finset.induction_on with
      | empty => rfl
      | @insert i s hi ih =>
        rw [Finset.sup_insert, Finset.sup_insert]
        change (_ || _) = (_ || _)
        rw [ih]
        by_cases hXi : X.val.2 i = true <;> simp [hXi, satExitGen, saturateJoint, jointExitUnit]
    change X.val.2 u = (_ || _)
    rw [h_eq1, h_snd2]
    exact congrFun (congrArg Prod.snd h_joint) u

lemma satExitBoolMul_satisfies_hypotheses {k : ℕ} (hk : 2 ≤ k) :
    SatExitHypotheses k (@satExitBoolMul k) := by
  have HJ := jointBoolMul_satisfies_hypotheses hk
  refine
    { two_le_k := hk
      assoc := ?_
      left_distrib := ?_
      right_distrib := ?_
      zero_left := ?_
      ord_zero_right := ?_
      exit_zero_right := ?_
      ord_right_diag := ?_
      ord_left_diag := ?_
      diag_mismatch := ?_
      ord_two_label_return := ?_
      ord_to_exit_match := ?_
      exit_mul_ord_two_label := ?_
      exit_mul_diag_two_label := ?_
      exit_mul_exit_two_label := ?_ }
  · intro x y z
    dsimp [satExitBoolMul]
    rw [(saturateJoint_jointBoolMul_congr (jointBoolMul x.val y.val) z.val).1,
        (saturateJoint_jointBoolMul_congr x.val (jointBoolMul y.val z.val)).2,
        HJ.assoc]
  · intro x y z
    change saturateJoint (jointBoolMul (x.val ⊔ y.val) z.val) =
      saturateJoint (jointBoolMul x.val z.val) ⊔ saturateJoint (jointBoolMul y.val z.val)
    rw [HJ.left_distrib, saturateJoint_sup]
  · intro x y z
    change saturateJoint (jointBoolMul x.val (y.val ⊔ z.val)) =
      saturateJoint (jointBoolMul x.val y.val) ⊔ saturateJoint (jointBoolMul x.val z.val)
    rw [HJ.right_distrib, saturateJoint_sup]
  · intro z
    change saturateJoint (jointBoolMul ⊥ z.val) = ⊥
    rw [HJ.zero_left]
    rfl
  · intro i j
    change saturateJoint (jointBoolMul (jointOrdUnit i j) ⊥) = ⊥
    rw [HJ.ord_zero_right]
    rfl
  · intro i
    change saturateJoint (jointBoolMul (saturateJoint (jointExitUnit i)).val ⊥) =
      saturateJoint (jointExitUnit i)
    rw [(saturateJoint_jointBoolMul_congr (jointExitUnit i) ⊥).1, HJ.exit_zero_right]
  · intro i j
    dsimp [satExitBoolMul, satOrdUnit]
    rw [HJ.ord_right_diag]
    apply SatExitRel.ext; ext u w <;> simp [saturateJoint, jointOrdUnit]
  · intro j l
    dsimp [satExitBoolMul, satOrdUnit]
    rw [HJ.ord_left_diag]
    apply SatExitRel.ext; ext u w <;> simp [saturateJoint, jointOrdUnit]
  · intro j k' hjk
    dsimp [satExitBoolMul, satOrdUnit]
    rw [HJ.diag_mismatch j k' hjk]
    rfl
  · intro j l
    dsimp [satExitBoolMul, satOrdUnit]
    rw [HJ.ord_two_label_return]
    apply SatExitRel.ext; ext u w <;> simp [saturateJoint, jointOrdUnit]
  · intro i j
    dsimp [satExitBoolMul, satOrdUnit, satExitGen]
    rw [(saturateJoint_jointBoolMul_congr (jointOrdUnit i j) (jointExitUnit j)).2,
        HJ.ord_to_exit_match]
  · intro j l
    dsimp [satExitBoolMul, satOrdUnit, satExitGen]
    rw [(saturateJoint_jointBoolMul_congr (jointExitUnit j) (jointOrdUnit j l)).1,
        HJ.exit_mul_ord_two_label]
  · intro p v
    dsimp [satExitBoolMul, satOrdUnit, satExitGen]
    rw [(saturateJoint_jointBoolMul_congr (jointExitUnit p) (jointOrdUnit v v)).1,
        HJ.exit_mul_diag_two_label]
  · intro i j
    dsimp [satExitBoolMul, satExitGen]
    rw [(saturateJoint_jointBoolMul_congr (jointExitUnit i) (saturateJoint (jointExitUnit j)).val).1,
        (saturateJoint_jointBoolMul_congr (jointExitUnit i) (jointExitUnit j)).2,
        HJ.exit_mul_exit_two_label]

theorem satExitGen_mul_any {k : ℕ} {mul : SatExitRel k → SatExitRel k → SatExitRel k}
    (H : SatExitHypotheses k mul) (i : Fin k) (Y : SatExitRel k) :
    mul (satExitGen i) Y = satExitGen i := by
  rw [satExitRel_eq_sup_units Y, H.right_distrib]
  have h_ord :
      mul (satExitGen i)
        ((Finset.univ : Finset (Fin k × Fin k)).sup
          (fun p => if Y.val.1 p.1 p.2 = true then satOrdUnit p.1 p.2 else ⊥)) =
      satExitGen i := by
    apply mul_finset_sup_const_of_absorbing_elem mul (satExitGen i)
      (H.exit_zero_right i) (H.right_distrib _)
    intro p _
    by_cases hY : Y.val.1 p.1 p.2 = true
    · simp [hY, satExit_mul_ord_all H i p.1 p.2]
    · simp [hY, H.exit_zero_right i]
  have h_ex :
      mul (satExitGen i)
        ((Finset.univ : Finset (Fin k)).sup
          (fun j => if Y.val.2 j = true then satExitGen j else ⊥)) =
      satExitGen i := by
    apply mul_finset_sup_const_of_absorbing_elem mul (satExitGen i)
      (H.exit_zero_right i) (H.right_distrib _)
    intro j _
    by_cases hY : Y.val.2 j = true
    · simp [hY, H.exit_mul_exit_two_label i j]
    · simp [hY, H.exit_zero_right i]
  rw [h_ord, h_ex, sup_idem]

theorem saturated_exit_conditional_uniqueness {k : ℕ}
    (mul : SatExitRel k → SatExitRel k → SatExitRel k)
    (H : SatExitHypotheses k mul) :
    ∀ X Y : SatExitRel k, mul X Y = satExitBoolMul X Y := by
  have Href := satExitBoolMul_satisfies_hypotheses H.two_le_k
  have h_ord_Y : ∀ (i j : Fin k) (Y : SatExitRel k),
      mul (satOrdUnit i j) Y = satExitBoolMul (satOrdUnit i j) Y := by
    intro i j Y
    conv_lhs => rw [satExitRel_eq_sup_units Y]
    conv_rhs => rw [satExitRel_eq_sup_units Y]
    rw [H.right_distrib, Href.right_distrib]
    congr 1
    · rw [mul_finset_sup_of_right_zero_on_elem mul (satOrdUnit i j) (H.ord_zero_right i j) (H.right_distrib _),
          mul_finset_sup_of_right_zero_on_elem satExitBoolMul (satOrdUnit i j) (Href.ord_zero_right i j) (Href.right_distrib _)]
      apply Finset.sup_congr rfl
      intro q _
      by_cases hY : Y.val.1 q.1 q.2 = true
      · simp only [hY, ↓reduceIte]
        by_cases hjq : j = q.1
        · rw [hjq, satOrdUnit_mul_match H, satOrdUnit_mul_match Href]
        · rw [satOrdUnit_mul_mismatch H i j q.1 q.2 hjq,
              satOrdUnit_mul_mismatch Href i j q.1 q.2 hjq]
      · simp [hY, H.ord_zero_right, Href.ord_zero_right]
    · rw [mul_finset_sup_of_right_zero_on_elem mul (satOrdUnit i j) (H.ord_zero_right i j) (H.right_distrib _),
          mul_finset_sup_of_right_zero_on_elem satExitBoolMul (satOrdUnit i j) (Href.ord_zero_right i j) (Href.right_distrib _)]
      apply Finset.sup_congr rfl
      intro k' _
      by_cases hY : Y.val.2 k' = true
      · simp only [hY, ↓reduceIte]
        by_cases hjk : j = k'
        · rw [hjk, H.ord_to_exit_match, Href.ord_to_exit_match]
        · rw [satOrd_mul_exit_mismatch H i j k' hjk,
              satOrd_mul_exit_mismatch Href i j k' hjk]
      · simp [hY, H.ord_zero_right, Href.ord_zero_right]
  intro X Y
  conv_lhs => rw [satExitRel_eq_sup_units X]
  conv_rhs => rw [satExitRel_eq_sup_units X]
  rw [H.left_distrib, Href.left_distrib]
  congr 1
  · rw [finset_sup_mul_of_distrib mul H.zero_left H.left_distrib,
        finset_sup_mul_of_distrib satExitBoolMul Href.zero_left Href.left_distrib]
    apply Finset.sup_congr rfl
    intro p _
    by_cases hX : X.val.1 p.1 p.2 = true
    · simp [hX, h_ord_Y p.1 p.2 Y]
    · simp [hX, H.zero_left, Href.zero_left]
  · rw [finset_sup_mul_of_distrib mul H.zero_left H.left_distrib,
        finset_sup_mul_of_distrib satExitBoolMul Href.zero_left Href.left_distrib]
    apply Finset.sup_congr rfl
    intro i _
    by_cases hX : X.val.2 i = true
    · simp [hX, satExitGen_mul_any H i Y, satExitGen_mul_any Href i Y]
    · simp [hX, H.zero_left, Href.zero_left]

/-! ## Part IV: Constructive Sharpness Countermodels -/

/-! ### Countermodel A — Dropping Associativity (`thinOrdMul`) -/

def thinOrdMul {k : ℕ} (A B : OrdRel k) : OrdRel k :=
  fun i l => anyFin k (fun j => A i j && B j l && decide (i = j ∨ j = l ∨ i = l))

theorem thinOrdMul_sharpness :
    (∀ x y z : OrdRel 3, thinOrdMul (x ⊔ y) z = thinOrdMul x z ⊔ thinOrdMul y z) ∧
    (∀ x y z : OrdRel 3, thinOrdMul x (y ⊔ z) = thinOrdMul x y ⊔ thinOrdMul x z) ∧
    (∀ z : OrdRel 3, thinOrdMul ⊥ z = ⊥) ∧
    (∀ x : OrdRel 3, thinOrdMul x ⊥ = ⊥) ∧
    (∀ (a b : Fin 3) (i j k' l : Fin 3),
      (i = a ∨ i = b) → (j = a ∨ j = b) → (k' = a ∨ k' = b) → (l = a ∨ l = b) →
      thinOrdMul (ordUnit i j) (ordUnit k' l) = ordBoolMatMul (ordUnit i j) (ordUnit k' l)) ∧
    thinOrdMul (ordUnit (0 : Fin 3) 1) (ordUnit (1 : Fin 3) 2) = ⊥ ∧
    thinOrdMul (thinOrdMul (ordUnit (0 : Fin 3) 1) (ordUnit 1 2)) (ordUnit 2 1) ≠
      thinOrdMul (ordUnit (0 : Fin 3) 1) (thinOrdMul (ordUnit 1 2) (ordUnit 2 1)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x y z; ext i l; apply Bool.eq_iff_iff.mpr
    change anyFin 3 (fun j => ((x i j || y i j) && z j l) && _) = true ↔
      (anyFin 3 (fun j => (x i j && z j l) && _) || anyFin 3 (fun j => (y i j && z j l) && _)) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true, or_and_right, exists_or]
  · intro x y z; ext i l; apply Bool.eq_iff_iff.mpr
    change anyFin 3 (fun j => (x i j && (y j l || z j l)) && _) = true ↔
      (anyFin 3 (fun j => (x i j && y j l) && _) || anyFin 3 (fun j => (x i j && z j l) && _)) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true, and_or_left, or_and_right, exists_or]
  · intro z; ext i l; change anyFin 3 (fun j => (false && z j l) && _) = false; simp
  · intro x; ext i l; change anyFin 3 (fun j => (x i j && false) && _) = false; simp
  · intro a b i j k' l hi hj hk hl
    ext u v
    apply Bool.eq_iff_iff.mpr
    simp only [thinOrdMul, ordBoolMatMul, anyFin_eq_true, Bool.and_eq_true, ordUnit, decide_eq_true_eq]
    constructor
    · rintro ⟨z, ⟨⟨rfl, rfl⟩, rfl, rfl⟩, _⟩
      exact ⟨z, ⟨rfl, rfl⟩, rfl, rfl⟩
    · rintro ⟨z, ⟨rfl, rfl⟩, hzk, rfl⟩
      refine ⟨z, ⟨⟨rfl, rfl⟩, hzk, rfl⟩, ?_⟩
      rcases hi with rfl | rfl <;> rcases hj with rfl | rfl <;> rcases hl with rfl | rfl <;> tauto
  · ext u v
    revert u v
    decide
  · intro h
    have h01 := congrFun (congrFun h 0) 1
    revert h01
    decide

/-! ### Countermodel B — Dropping Binary Distributivity While Keeping Monotonicity, Zero, and Exact 2-Label Subalgebras -/

def usesPort3 (A : OrdRel 3) (p : Fin 3) : Bool :=
  anyFin 3 (fun j => A p j || A j p)

def isNonzero3 (A : OrdRel 3) : Bool :=
  anyFin 3 (fun i => anyFin 3 (fun j => A i j))

def threePortTopMul (A B : OrdRel 3) : OrdRel 3 :=
  if isNonzero3 A && isNonzero3 B &&
     (usesPort3 A 0 || usesPort3 B 0) &&
     (usesPort3 A 1 || usesPort3 B 1) &&
     (usesPort3 A 2 || usesPort3 B 2)
  then fun _ _ => true
  else ordBoolMatMul A B

theorem threePortTopMul_sharpness :
    (∀ z : OrdRel 3, threePortTopMul ⊥ z = ⊥) ∧
    (∀ x : OrdRel 3, threePortTopMul x ⊥ = ⊥) ∧
    (∀ A B : OrdRel 3,
      usesPort3 A 2 = false → usesPort3 B 2 = false →
      threePortTopMul A B = ordBoolMatMul A B) ∧
    threePortTopMul (ordUnit 0 0 ⊔ ordUnit 1 1) (ordUnit 2 2) ≠
      threePortTopMul (ordUnit 0 0) (ordUnit 2 2) ⊔ threePortTopMul (ordUnit 1 1) (ordUnit 2 2) := by
  have hbot : isNonzero3 ⊥ = false := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro z
    dsimp [threePortTopMul]
    rw [hbot]
    simp [(ordBoolMatMul_satisfies_hypotheses 3).zero_left]
  · intro x
    dsimp [threePortTopMul]
    rw [hbot]
    simp [(ordBoolMatMul_satisfies_hypotheses 3).zero_right]
  · intro A B hA2 hB2
    dsimp [threePortTopMul]
    rw [hA2, hB2]
    simp
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    revert h00
    decide

/-! ### Countermodel C — Dropping Zero Annihilation While Keeping Associativity & Nonempty Join Distributivity -/

def topFloorMul (_ _ : Bool) : Bool := true

theorem topFloorMul_sharpness :
    (∀ x y z : Bool, topFloorMul (topFloorMul x y) z = topFloorMul x (topFloorMul y z)) ∧
    (∀ x y z : Bool, topFloorMul (x || y) z = (topFloorMul x z || topFloorMul y z)) ∧
    (∀ x y z : Bool, topFloorMul x (y || z) = (topFloorMul x y || topFloorMul x z)) ∧
    topFloorMul false false ≠ false := by
  decide

/-! ### Countermodel D — Testing Saturated Exit Generator Support (`SatExitRel 3`) -/

theorem satExitGen_has_full_three_column_support (p : Fin 3) :
    (satExitGen p).val.1 p 0 = true ∧
    (satExitGen p).val.1 p 1 = true ∧
    (satExitGen p).val.1 p 2 = true := by
  simp [satExitGen, saturateJoint, jointExitUnit]

def satForgetExitMul (A B : SatExitRel 3) : SatExitRel 3 where
  val := (ordBoolMatMul A.val.1 B.val.1, ⊥)
  saturated := by intro i w h; cases h

theorem satForgetExitMul_sharpness :
    (∀ x y z : SatExitRel 3, satForgetExitMul (satForgetExitMul x y) z = satForgetExitMul x (satForgetExitMul y z)) ∧
    (∀ x y z : SatExitRel 3, satForgetExitMul (x ⊔ y) z = satForgetExitMul x z ⊔ satForgetExitMul y z) ∧
    (∀ x y z : SatExitRel 3, satForgetExitMul x (y ⊔ z) = satForgetExitMul x y ⊔ satForgetExitMul x z) ∧
    (∀ X Y : SatExitRel 3, X.val.2 = ⊥ → Y.val.2 = ⊥ → satForgetExitMul X Y = satExitBoolMul X Y) ∧
    satForgetExitMul (satOrdUnit 0 1) (satExitGen 1) ≠ satExitBoolMul (satOrdUnit 0 1) (satExitGen 1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x y z; apply SatExitRel.ext; ext u v
    · exact congrFun (congrFun ((ordBoolMatMul_satisfies_hypotheses 3).assoc x.val.1 y.val.1 z.val.1) u) v
    · rfl
  · intro x y z; apply SatExitRel.ext
    change (ordBoolMatMul (x.val.1 ⊔ y.val.1) z.val.1, (⊥ : Fin 3 → Bool)) =
      (ordBoolMatMul x.val.1 z.val.1 ⊔ ordBoolMatMul y.val.1 z.val.1, (⊥ : Fin 3 → Bool) ⊔ ⊥)
    rw [(ordBoolMatMul_satisfies_hypotheses 3).left_distrib, sup_idem]
  · intro x y z; apply SatExitRel.ext
    change (ordBoolMatMul x.val.1 (y.val.1 ⊔ z.val.1), (⊥ : Fin 3 → Bool)) =
      (ordBoolMatMul x.val.1 y.val.1 ⊔ ordBoolMatMul x.val.1 z.val.1, (⊥ : Fin 3 → Bool) ⊔ ⊥)
    rw [(ordBoolMatMul_satisfies_hypotheses 3).right_distrib, sup_idem]
  · intro X Y hX hY; apply SatExitRel.ext; ext u v
    · change ordBoolMatMul X.val.1 Y.val.1 u v =
        (ordBoolMatMul X.val.1 Y.val.1 u v || (X.val.2 u || anyFin 3 (fun j => X.val.1 u j && Y.val.2 j)))
      have hXu : X.val.2 u = false := congrFun hX u
      have hYj : ∀ j, Y.val.2 j = false := fun j => congrFun hY j
      simp [hXu, hYj]
    · change false = (X.val.2 u || anyFin 3 (fun j => X.val.1 u j && Y.val.2 j))
      have hXu : X.val.2 u = false := congrFun hX u
      have hYj : ∀ j, Y.val.2 j = false := fun j => congrFun hY j
      simp [hXu, hYj]
  · intro h
    have h0 := congrFun (congrArg Prod.snd (congrArg SatExitRel.val h)) 0
    revert h0; decide

/-! ### Countermodel E — Additional Hidden Generators Break Uniqueness (`ParityOrdRel 3`) -/

abbrev ParityOrdRel (k : ℕ) := Fin k → Fin k → Bool → Bool

def parityGradedMul {k : ℕ} (A B : ParityOrdRel k) : ParityOrdRel k :=
  fun i l p =>
    anyFin k (fun j =>
      (A i j false && B j l p) || (A i j true && B j l (!p)))

def parityVisUnit {k : ℕ} (i j : Fin k) : ParityOrdRel k :=
  fun u v p => decide (u = i ∧ v = j ∧ p = decide (i ≠ j))

def parityHidUnit {k : ℕ} (i j : Fin k) : ParityOrdRel k :=
  fun u v p => decide (u = i ∧ v = j ∧ p = decide (i = j))

lemma two_label_neq_xor {k : ℕ} (a b i j l : Fin k)
    (hi : i = a ∨ i = b) (hj : j = a ∨ j = b) (hl : l = a ∨ l = b) :
    xor (decide (i ≠ j)) (decide (j ≠ l)) = decide (i ≠ l) := by
  have hpig : i = j ∨ j = l ∨ i = l := by
    rcases hi with h1 | h1 <;> rcases hj with h2 | h2 <;> rcases hl with h3 | h3
    · exact Or.inl (h1.trans h2.symm)
    · exact Or.inl (h1.trans h2.symm)
    · exact Or.inr (Or.inr (h1.trans h3.symm))
    · exact Or.inr (Or.inl (h2.trans h3.symm))
    · exact Or.inr (Or.inl (h2.trans h3.symm))
    · exact Or.inr (Or.inr (h1.trans h3.symm))
    · exact Or.inl (h1.trans h2.symm)
    · exact Or.inl (h1.trans h2.symm)
  rcases hpig with rfl | rfl | rfl
  · simp
  · simp
  · have hsym : decide (j ≠ i) = decide (i ≠ j) := by
      by_cases h : i = j
      · subst h; rfl
      · simp [h, Ne.symm h]
    rw [hsym]; simp

theorem parityGradedMul_hidden_generator_breaks_uniqueness :
    (∀ x y z : ParityOrdRel 3,
      parityGradedMul (parityGradedMul x y) z = parityGradedMul x (parityGradedMul y z)) ∧
    (∀ x y z : ParityOrdRel 3,
      parityGradedMul (x ⊔ y) z = parityGradedMul x z ⊔ parityGradedMul y z) ∧
    (∀ x y z : ParityOrdRel 3,
      parityGradedMul x (y ⊔ z) = parityGradedMul x y ⊔ parityGradedMul x z) ∧
    (∀ z : ParityOrdRel 3, parityGradedMul ⊥ z = ⊥) ∧
    (∀ x : ParityOrdRel 3, parityGradedMul x ⊥ = ⊥) ∧
    (∀ (a b : Fin 3) (i j k' l : Fin 3),
      (i = a ∨ i = b) → (j = a ∨ j = b) → (k' = a ∨ k' = b) → (l = a ∨ l = b) →
      parityGradedMul (parityVisUnit i j) (parityVisUnit k' l) =
        (if j = k' then parityVisUnit i l else ⊥)) ∧
    parityGradedMul (parityVisUnit (0 : Fin 3) 1) (parityVisUnit 1 2) = parityHidUnit 0 2 ∧
    parityGradedMul (parityVisUnit (0 : Fin 3) 1) (parityVisUnit 1 2) ≠ parityVisUnit 0 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x y z; ext i m p; apply Bool.eq_iff_iff.mpr
    simp only [parityGradedMul, anyFin_eq_true, Bool.or_eq_true, Bool.and_eq_true]
    constructor
    · rintro ⟨l, (⟨⟨j, (⟨hx0, hy0⟩ | ⟨hx1, hy1⟩)⟩, hz⟩ | ⟨⟨j, (⟨hx0, hy1⟩ | ⟨hx1, hy0⟩)⟩, hz⟩)⟩
      · exact ⟨j, Or.inl ⟨hx0, ⟨l, Or.inl ⟨hy0, hz⟩⟩⟩⟩
      · exact ⟨j, Or.inr ⟨hx1, ⟨l, Or.inr ⟨hy1, by simpa using hz⟩⟩⟩⟩
      · exact ⟨j, Or.inl ⟨hx0, ⟨l, Or.inr ⟨hy1, hz⟩⟩⟩⟩
      · exact ⟨j, Or.inr ⟨hx1, ⟨l, Or.inl ⟨hy0, by simpa using hz⟩⟩⟩⟩
    · rintro ⟨j, (⟨hx0, ⟨l, (⟨hy0, hz⟩ | ⟨hy1, hz⟩)⟩⟩ | ⟨hx1, ⟨l, (⟨hy0, hz⟩ | ⟨hy1, hz⟩)⟩⟩)⟩
      · exact ⟨l, Or.inl ⟨⟨j, Or.inl ⟨hx0, hy0⟩⟩, hz⟩⟩
      · exact ⟨l, Or.inr ⟨⟨j, Or.inl ⟨hx0, hy1⟩⟩, hz⟩⟩
      · exact ⟨l, Or.inr ⟨⟨j, Or.inr ⟨hx1, hy0⟩⟩, by simpa using hz⟩⟩
      · exact ⟨l, Or.inl ⟨⟨j, Or.inr ⟨hx1, hy1⟩⟩, by simpa using hz⟩⟩
  · intro x y z; ext i l p; apply Bool.eq_iff_iff.mpr
    change anyFin 3 (fun j => (((x i j false || y i j false) && z j l p) ||
                               ((x i j true || y i j true) && z j l (!p)))) = true ↔
      (anyFin 3 (fun j => ((x i j false && z j l p) || (x i j true && z j l (!p)))) ||
       anyFin 3 (fun j => ((y i j false && z j l p) || (y i j true && z j l (!p))))) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
    constructor
    · rintro ⟨j, (⟨hx | hy, hz⟩ | ⟨hx | hy, hz⟩)⟩
      · exact Or.inl ⟨j, Or.inl ⟨hx, hz⟩⟩
      · exact Or.inr ⟨j, Or.inl ⟨hy, hz⟩⟩
      · exact Or.inl ⟨j, Or.inr ⟨hx, hz⟩⟩
      · exact Or.inr ⟨j, Or.inr ⟨hy, hz⟩⟩
    · rintro (⟨j, ⟨hx, hz⟩ | ⟨hx, hz⟩⟩ | ⟨j, ⟨hy, hz⟩ | ⟨hy, hz⟩⟩)
      · exact ⟨j, Or.inl ⟨Or.inl hx, hz⟩⟩
      · exact ⟨j, Or.inr ⟨Or.inl hx, hz⟩⟩
      · exact ⟨j, Or.inl ⟨Or.inr hy, hz⟩⟩
      · exact ⟨j, Or.inr ⟨Or.inr hy, hz⟩⟩
  · intro x y z; ext i l p; apply Bool.eq_iff_iff.mpr
    change anyFin 3 (fun j => ((x i j false && (y j l p || z j l p)) ||
                               (x i j true && (y j l (!p) || z j l (!p))))) = true ↔
      (anyFin 3 (fun j => ((x i j false && y j l p) || (x i j true && y j l (!p)))) ||
       anyFin 3 (fun j => ((x i j false && z j l p) || (x i j true && z j l (!p))))) = true
    simp only [Bool.or_eq_true, anyFin_eq_true, Bool.and_eq_true]
    constructor
    · rintro ⟨j, (⟨hx, hy | hz⟩ | ⟨hx, hy | hz⟩)⟩
      · exact Or.inl ⟨j, Or.inl ⟨hx, hy⟩⟩
      · exact Or.inr ⟨j, Or.inl ⟨hx, hz⟩⟩
      · exact Or.inl ⟨j, Or.inr ⟨hx, hy⟩⟩
      · exact Or.inr ⟨j, Or.inr ⟨hx, hz⟩⟩
    · rintro (⟨j, ⟨hx, hy⟩ | ⟨hx, hy⟩⟩ | ⟨j, ⟨hx, hz⟩ | ⟨hx, hz⟩⟩)
      · exact ⟨j, Or.inl ⟨hx, Or.inl hy⟩⟩
      · exact ⟨j, Or.inr ⟨hx, Or.inl hy⟩⟩
      · exact ⟨j, Or.inl ⟨hx, Or.inr hz⟩⟩
      · exact ⟨j, Or.inr ⟨hx, Or.inr hz⟩⟩
  · intro z; ext i l p
    change anyFin 3 (fun j => ((false && z j l p) || (false && z j l (!p)))) = false
    simp
  · intro x; ext i l p
    change anyFin 3 (fun j => ((x i j false && false) || (x i j true && false))) = false
    simp
  · intro a b i j k' l hi hj hk hl
    have hxor := two_label_neq_xor a b i j l hi hj hl
    ext u v p
    by_cases hjk : j = k'
    · subst hjk
      rw [if_pos rfl]
      apply Bool.eq_iff_iff.mpr
      simp only [parityGradedMul, parityVisUnit, anyFin_eq_true, Bool.or_eq_true,
                 Bool.and_eq_true, decide_eq_true_eq]
      constructor
      · rintro ⟨z, ⟨⟨hu, hzj, hp1⟩, _, hvl, hp2⟩ | ⟨⟨hu, hzj, hp1⟩, _, hvl, hp2⟩⟩
        · subst hu; subst hzj; subst hvl
          refine ⟨rfl, rfl, ?_⟩
          rw [← hxor, ← hp1, hp2]; simp
        · subst hu; subst hzj; subst hvl
          refine ⟨rfl, rfl, ?_⟩
          have hp2' : p = !decide (z ≠ v) := by
            cases p <;> simp_all
          rw [← hxor, ← hp1, hp2']; cases decide (z ≠ v) <;> rfl
      · rintro ⟨rfl, rfl, rfl⟩
        refine ⟨j, ?_⟩
        rw [← hxor]
        cases decide (u ≠ j) <;> cases decide (j ≠ v) <;> simp
    · rw [if_neg hjk]
      change anyFin 3 _ = false
      rw [anyFin_eq_false]
      intro z
      by_cases hzj : z = j
      · subst hzj
        have hne : ¬ (z = k') := hjk
        simp [parityVisUnit, hne]
      · simp [parityVisUnit, hzj]
  · ext u v p; revert u v p; decide
  · intro h
    have h02 := congrFun (congrFun (congrFun h 0) 2) true
    revert h02; decide

end PhaseAD210QConditionalUniqueness
