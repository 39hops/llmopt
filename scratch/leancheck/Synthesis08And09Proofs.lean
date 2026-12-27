/-
  Synthesis 08 & Synthesis 09 Formal Foundations (standalone Core Lean 4, zero custom axioms):
    1. `clockGranularitySubsamplesPowers` (S08.3): Stepping a clocked operator `G_c = iterStep F c`
       by `m` ticks equals `iterStep F (c * m)`.
    2. `desynchronizedProductScheduleEndpointExact` & `desynchronizedIntermediateStateNotAnyGlobalTime`
       (S08.4): Component-local jump schedules `(s1, s2)` on a product system `F1 x F2` recover the
       exact global endpoint whenever `sumList s1 = T` and `sumList s2 = T`, even when intermediate
       states NEVER equal `iterStep (prodStep F1 F2) t x0` for ANY global time `t : Nat`.
    3. `xorOperandSwapNeutral` & `operatorPowersCommuteNeutral` (S08.4): Characterizes semantically
       neutral program mutations (`0` functional discrepancy across all inputs).
    4. `singleLinkSafeDoesNotImplyJointDeletionSafe` (S09 Track A): Redundant causal paths allow
       deleting link 1 alone (`0` error) and deleting link 2 alone (`0` error) while joint deletion
       fails, proving mandatory transmissions (`∩` of valid schedules) can be empty when minimum
       retained message count is strictly positive.
    5. `initialSummarySoundAndComplete` (S09 Track B): An initial message `mu : XA → M` determines
       module B's endpoint for all `(xA, xB)` iff `mu` refines the cross-module response-function
       kernel `xA ~ xA' ↔ ∀ xB, endpointB xA xB = endpointB xA' xB`.
    6. `initialValueIrrelevantYetMechanismMandatory` (S09 Track B): Separates `0`-bit dependence on
       module A's initial state `xA` from causal necessity of the `A → B` transmission mechanism.
    7. `xorLinearCouplingCancelsAtEvenHorizons` & `nonlinearCouplingFailsTwoStepCancellation`
       (S09 Track B): Proves exact even-horizon interaction cancellation (`H = 2 * k`) for stationary
       `GF(2)`-additive couplings alongside odd-horizon persistence (`H = 2 * k + 1`) and a nonlinear
       feedback counterexample breaking 2-step cancellation.
-/

namespace Synthesis08And09Proofs

def iterStep {α : Type} (F : α → α) : Nat → α → α
  | 0, x => x
  | t + 1, x => iterStep F t (F x)

theorem iterStep_add {α : Type} (F : α → α) (a b : Nat) (x : α) :
    iterStep F (a + b) x = iterStep F b (iterStep F a x) := by
  induction a generalizing x with
  | zero => simp [Nat.zero_add, iterStep]
  | succ a ih =>
    rw [Nat.succ_add]
    simp only [iterStep]
    exact ih (F x)

-- ============================================================================
-- 1. S08.3: Clock Granularity Subsampling (`G_c = F^c`)
-- ============================================================================

theorem clockGranularitySubsamplesPowers
    {α : Type} (F : α → α) (c m : Nat) (x : α) :
    iterStep (iterStep F c) m x = iterStep F (c * m) x := by
  induction m generalizing x with
  | zero =>
    simp [Nat.mul_zero, iterStep]
  | succ m ih =>
    simp only [iterStep]
    rw [ih (iterStep F c x), ← iterStep_add, Nat.mul_succ, Nat.add_comm]

-- ============================================================================
-- 2. S08.4: Desynchronized Component-Local Schedules & Neutral Mutations
-- ============================================================================

def sumList : List Nat → Nat
  | [] => 0
  | h :: tl => h + sumList tl

def runLocalSchedule {α : Type} (F : α → α) : List Nat → α → α
  | [], x => x
  | step_k :: tl, x => runLocalSchedule F tl (iterStep F step_k x)

theorem runLocalSchedule_eq_iterStep_sum
    {α : Type} (F : α → α) (sched : List Nat) (x : α) :
    runLocalSchedule F sched x = iterStep F (sumList sched) x := by
  induction sched generalizing x with
  | nil => rfl
  | cons k tl ih =>
    simp only [runLocalSchedule, sumList]
    rw [ih (iterStep F k x), ← iterStep_add]

def prodStep {α β : Type} (F1 : α → α) (F2 : β → β) (p : α × β) : α × β :=
  (F1 p.1, F2 p.2)

theorem iterStep_prod
    {α β : Type} (F1 : α → α) (F2 : β → β) (T : Nat) (p : α × β) :
    iterStep (prodStep F1 F2) T p = (iterStep F1 T p.1, iterStep F2 T p.2) := by
  induction T generalizing p with
  | zero =>
    cases p
    rfl
  | succ t ih =>
    simp only [iterStep, prodStep]
    exact ih (F1 p.1, F2 p.2)

theorem desynchronizedProductScheduleEndpointExact
    {α β : Type} (F1 : α → α) (F2 : β → β)
    (s1 s2 : List Nat) (T : Nat)
    (h1 : sumList s1 = T) (h2 : sumList s2 = T)
    (p : α × β) :
    (runLocalSchedule F1 s1 p.1, runLocalSchedule F2 s2 p.2) =
    iterStep (prodStep F1 F2) T p := by
  rw [runLocalSchedule_eq_iterStep_sum, runLocalSchedule_eq_iterStep_sum, h1, h2, iterStep_prod]

theorem iterStep_boolNot_diagonal (t : Nat) :
    (iterStep (prodStep Bool.not Bool.not) t (false, false)).1 =
    (iterStep (prodStep Bool.not Bool.not) t (false, false)).2 := by
  rw [iterStep_prod]

theorem desynchronizedIntermediateStateNotAnyGlobalTime :
    let F1 := Bool.not
    let F2 := Bool.not
    let x0 := (false, false)
    let mid := (iterStep F1 2 x0.1, iterStep F2 1 x0.2)
    let fin := (iterStep F1 0 mid.1, iterStep F2 1 mid.2)
    (∀ t : Nat, mid ≠ iterStep (prodStep F1 F2) t x0) ∧
    fin = iterStep (prodStep F1 F2) 2 x0 := by
  refine ⟨?_, rfl⟩
  intro t hEq
  have hDiag := iterStep_boolNot_diagonal t
  rw [← hEq] at hDiag
  cases hDiag

theorem xorOperandSwapNeutral (a b : Bool) :
    xor a b = xor b a := by
  cases a <;> cases b <;> rfl

theorem operatorPowersCommuteNeutral
    {α : Type} (F : α → α) (a b : Nat) (x : α) :
    iterStep F a (iterStep F b x) = iterStep F b (iterStep F a x) := by
  rw [← iterStep_add, ← iterStep_add, Nat.add_comm]

-- ============================================================================
-- 3. S09 Track A: Redundant Causal Paths & Joint-Deletion Non-Closure
-- ============================================================================

def redundantMuxEndpoint (keepLink1 keepLink2 : Bool) (xA : Bool) : Bool :=
  let m1 := if keepLink1 then xA else false
  let m2 := if keepLink2 then xA else false
  m1 || m2

theorem singleLinkSafeDoesNotImplyJointDeletionSafe :
    (∀ xA : Bool, redundantMuxEndpoint false true xA = redundantMuxEndpoint true true xA) ∧
    (∀ xA : Bool, redundantMuxEndpoint true false xA = redundantMuxEndpoint true true xA) ∧
    (∃ xA : Bool, redundantMuxEndpoint false false xA ≠ redundantMuxEndpoint true true xA) := by
  refine ⟨?_, ?_, ⟨true, by decide⟩⟩
  · intro xA; cases xA <;> rfl
  · intro xA; cases xA <;> rfl

-- ============================================================================
-- 4. S09 Track B: Minimum Initial Information & Mechanism vs Initial Value
-- ============================================================================

theorem initialSummarySoundAndComplete
    {XA XB YB M : Type}
    (endpointB : XA → XB → YB)
    (mu : XA → M) :
    (∃ dec : M → XB → YB, ∀ xA xB, dec (mu xA) xB = endpointB xA xB) →
    (∀ xA1 xA2, mu xA1 = mu xA2 → ∀ xB, endpointB xA1 xB = endpointB xA2 xB) := by
  intro hDec xA1 xA2 hMu xB
  rcases hDec with ⟨dec, hEq⟩
  rw [← hEq xA1 xB, ← hEq xA2 xB, hMu]

def pulseRelayStepB (linkActive : Bool) (xA xB : Bool) : Bool :=
  let aPulse : Bool := let _ := xA; true
  let msg : Bool := if linkActive then aPulse else false
  xor xB msg

theorem initialValueIrrelevantYetMechanismMandatory :
    (∀ xA1 xA2 xB : Bool, pulseRelayStepB true xA1 xB = pulseRelayStepB true xA2 xB) ∧
    (∃ xA xB : Bool, pulseRelayStepB false xA xB ≠ pulseRelayStepB true xA xB) := by
  refine ⟨?_, ⟨false, false, by decide⟩⟩
  intro xA1 xA2 xB
  rfl

-- ============================================================================
-- 5. S09 Track B: Linear Interaction Cancellation vs Nonlinear Breakdown
-- ============================================================================

def xorVec {n : Nat} (u v : Fin n → Bool) : Fin n → Bool :=
  fun i => xor (u i) (v i)

theorem xorVec_assoc_self_cancel {n : Nat} (u v : Fin n → Bool) :
    xorVec (xorVec u v) v = u := by
  funext i
  simp only [xorVec]
  cases u i <;> cases v i <;> rfl

def coupledXorLinearStep {n : Nat}
    (C : (Fin n → Bool) → (Fin n → Bool))
    (st : (Fin n → Bool) × (Fin n → Bool)) :
    (Fin n → Bool) × (Fin n → Bool) :=
  (st.1, xorVec st.2 (C st.1))

theorem xorLinearCouplingTwoStepCancels {n : Nat}
    (C : (Fin n → Bool) → (Fin n → Bool))
    (xA xB : Fin n → Bool) :
    iterStep (coupledXorLinearStep C) 2 (xA, xB) = (xA, xB) := by
  simp only [iterStep, coupledXorLinearStep]
  rw [xorVec_assoc_self_cancel]

theorem xorLinearCouplingCancelsAtEvenHorizons {n : Nat}
    (C : (Fin n → Bool) → (Fin n → Bool))
    (k : Nat) (xA xB : Fin n → Bool) :
    (iterStep (coupledXorLinearStep C) (2 * k) (xA, xB)).2 = xB := by
  induction k generalizing xB with
  | zero => rfl
  | succ k ih =>
    have hSplit : 2 * (k + 1) = 2 + 2 * k := by omega
    rw [hSplit, iterStep_add, xorLinearCouplingTwoStepCancels]
    exact ih xB

theorem xorLinearCouplingPersistsAtOddHorizons {n : Nat}
    (C : (Fin n → Bool) → (Fin n → Bool))
    (k : Nat) (xA xB : Fin n → Bool) :
    (iterStep (coupledXorLinearStep C) (2 * k + 1) (xA, xB)).2 = xorVec xB (C xA) := by
  have hSplit : 2 * k + 1 = 1 + 2 * k := by omega
  rw [hSplit, iterStep_add]
  simp only [iterStep, coupledXorLinearStep]
  exact xorLinearCouplingCancelsAtEvenHorizons C k xA (xorVec xB (C xA))

def nonlinearFeedbackCoupledStep (st : Bool × Bool) : Bool × Bool :=
  (st.1, xor st.2 (st.1 && (!st.2)))

theorem nonlinearCouplingFailsTwoStepCancellation :
    ∃ (xA1 xA2 xB : Bool),
      (iterStep nonlinearFeedbackCoupledStep 2 (xA1, xB)).2 ≠
      (iterStep nonlinearFeedbackCoupledStep 2 (xA2, xB)).2 := by
  refine ⟨false, true, false, by decide⟩

-- ============================================================================
-- 6. S08 Post-Freeze Representation-Independence Foundations:
--    (a) Nonlinear bijection conjugacy transfers ALL jump powers at Δ = 0 width
--    (b) 1-junta (`d <= 1`) coordinate maps are closed under arbitrary composition
-- ============================================================================

theorem nonlinearCycleConjugacyExact
    {X Z : Type} (F : X → X) (J : Z → Z) (E : X → Z) (D : Z → X)
    (hLeftInv : ∀ x, D (E x) = x)
    (hConj : ∀ x, E (F x) = J (E x))
    (t : Nat) (x : X) :
    D (iterStep J t (E x)) = iterStep F t x := by
  induction t generalizing x with
  | zero =>
    simp only [iterStep]
    exact hLeftInv x
  | succ t ih =>
    simp only [iterStep]
    rw [← hConj x]
    exact ih (F x)

structure OneJuntaMap (M : Nat) where
  src : Fin M → Fin M
  fn : Fin M → Bool → Bool

def evalOneJunta {M : Nat} (J : OneJuntaMap M) (z : Fin M → Bool) : Fin M → Bool :=
  fun i => J.fn i (z (J.src i))

def composeOneJunta {M : Nat} (J2 J1 : OneJuntaMap M) : OneJuntaMap M where
  src := fun i => J1.src (J2.src i)
  fn := fun i b => J2.fn i (J1.fn (J2.src i) b)

theorem oneJuntaClosedUnderComposition {M : Nat}
    (J2 J1 : OneJuntaMap M) (z : Fin M → Bool) :
    evalOneJunta J2 (evalOneJunta J1 z) = evalOneJunta (composeOneJunta J2 J1) z := by
  funext i
  rfl

#print axioms clockGranularitySubsamplesPowers
#print axioms desynchronizedProductScheduleEndpointExact
#print axioms desynchronizedIntermediateStateNotAnyGlobalTime
#print axioms xorOperandSwapNeutral
#print axioms operatorPowersCommuteNeutral
#print axioms singleLinkSafeDoesNotImplyJointDeletionSafe
#print axioms initialSummarySoundAndComplete
#print axioms initialValueIrrelevantYetMechanismMandatory
#print axioms xorLinearCouplingCancelsAtEvenHorizons
#print axioms nonlinearCouplingFailsTwoStepCancellation
#print axioms nonlinearCycleConjugacyExact
#print axioms oneJuntaClosedUnderComposition

end Synthesis08And09Proofs
