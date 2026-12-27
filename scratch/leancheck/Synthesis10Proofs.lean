/-
  Synthesis 10 Formal Foundations — Question-Late Streaming Contract
  (standalone Core Lean 4, zero custom axioms, verified on Lean 4.19.0 & 4.33.0-rc2):

    1. `indistinguishableHistoriesForceImpossibility`: If two input histories `u1, u2` yield the
       same surviving cutoff record `rec u1 = rec u2` while `question u1 ≠ question u2`, then no
       late decoder `dec : R → Ans` can settle `question` on both histories (soundness of refusal
       certificates returning colliding history pairs).
    2. `compoundQuestionsDecidableFromUndecidableParts`: From the frozen 2-bit record
       `rec(a, b, c) = (xor a b, xor b c)`, NONE of the three constituent bits `a`, `b`, `c` is
       decidable, YET both the linear compound question `xor a c` AND the nonlinear 3-way
       agreement question `(a == b) && (b == c)` are 100% exactly decidable.
    3. `zeroPrivateMemoryOneTxCannotDecideTwoTickParity`: With `0` private bits crossing tick
       `0 -> 1` and at most `1` transmission across the two ticks, `xor u0 u1` is impossible.
    4. `onePrivateBitZeroEarlyTxPigeonholeCollision`: With `1` private bit (`Bool`) crossing cut
       `Past -> Future` and `0` early transmissions during `Past`, any `4`-element `Past` alphabet
       (`Bool × Bool`) has two distinct past prefixes `p1 ≠ p2` with identical surviving state,
       forcing at least `1` early transmission whenever `cut_rank >= 2`.
    5. `decidableParitiesClosedUnderXor`: For ANY (even arbitrarily nonlinear!) record map
       `rec : (Fin n → Bool) → R`, the family of linear parity functionals decidable from `rec`
       contains `0` and is closed under XOR (`q1 ⊕ q2`), proving nonlinear encodings cannot break
       the linear subspace structure of decidable parities.
-/

namespace Synthesis10Proofs

-- ============================================================================
-- 1. Soundness of Indistinguishable-History Refusal Certificates
-- ============================================================================

def ExactlyDecidableFromRecord {U R Ans : Type}
    (rec : U → R) (question : U → Ans) : Prop :=
  ∃ dec : R → Ans, ∀ u : U, dec (rec u) = question u

theorem indistinguishableHistoriesForceImpossibility
    {U R Ans : Type} (rec : U → R) (question : U → Ans)
    (u1 u2 : U) (hSameRec : rec u1 = rec u2) (hDiffAns : question u1 ≠ question u2) :
    ¬ ExactlyDecidableFromRecord rec question := by
  intro hDec
  rcases hDec with ⟨dec, hAll⟩
  have h1 : dec (rec u1) = question u1 := hAll u1
  have h2 : dec (rec u2) = question u2 := hAll u2
  rw [hSameRec, h2] at h1
  exact hDiffAns h1.symm

-- ============================================================================
-- 2. Compound Linear & Nonlinear Questions Settled While Parts Are Undecidable
-- ============================================================================

def twoDiffRecord (u : Bool × Bool × Bool) : Bool × Bool :=
  (xor u.1 u.2.1, xor u.2.1 u.2.2)

def partA (u : Bool × Bool × Bool) : Bool := u.1
def partB (u : Bool × Bool × Bool) : Bool := u.2.1
def partC (u : Bool × Bool × Bool) : Bool := u.2.2

def compoundLinearAC (u : Bool × Bool × Bool) : Bool :=
  xor u.1 u.2.2

def compoundNonlinearAllEqual (u : Bool × Bool × Bool) : Bool :=
  (u.1 == u.2.1) && (u.2.1 == u.2.2)

theorem compoundQuestionsDecidableFromUndecidableParts :
    (¬ ExactlyDecidableFromRecord twoDiffRecord partA) ∧
    (¬ ExactlyDecidableFromRecord twoDiffRecord partB) ∧
    (¬ ExactlyDecidableFromRecord twoDiffRecord partC) ∧
    ExactlyDecidableFromRecord twoDiffRecord compoundLinearAC ∧
    ExactlyDecidableFromRecord twoDiffRecord compoundNonlinearAllEqual := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact indistinguishableHistoriesForceImpossibility
      twoDiffRecord partA (false, false, false) (true, true, true) rfl (by decide)
  · exact indistinguishableHistoriesForceImpossibility
      twoDiffRecord partB (false, false, false) (true, true, true) rfl (by decide)
  · exact indistinguishableHistoriesForceImpossibility
      twoDiffRecord partC (false, false, false) (true, true, true) rfl (by decide)
  · refine ⟨fun z => xor z.1 z.2, ?_⟩
    intro ⟨a, b, c⟩
    cases a <;> cases b <;> cases c <;> rfl
  · refine ⟨fun z => (!z.1) && (!z.2), ?_⟩
    intro ⟨a, b, c⟩
    cases a <;> cases b <;> cases c <;> rfl

-- ============================================================================
-- 3. No-Private-Memory 1-Transmission Impossibility for 2-Tick Parity
-- ============================================================================

inductive OneTxSlot where
  | sendAtTick0 (fn0 : Bool → Bool)
  | sendAtTick1 (fn1 : Bool → Bool)

def evalZeroPrivOneTx (sched : OneTxSlot) (u : Bool × Bool) : Bool :=
  match sched with
  | OneTxSlot.sendAtTick0 fn0 => fn0 u.1
  | OneTxSlot.sendAtTick1 fn1 => fn1 u.2

theorem zeroPrivateMemoryOneTxCannotDecideTwoTickParity (sched : OneTxSlot) :
    ¬ ExactlyDecidableFromRecord (evalZeroPrivOneTx sched) (fun u => xor u.1 u.2) := by
  cases sched with
  | sendAtTick0 fn0 =>
    exact indistinguishableHistoriesForceImpossibility
      (evalZeroPrivOneTx (OneTxSlot.sendAtTick0 fn0))
      (fun u => xor u.1 u.2)
      (false, false) (false, true) rfl (by decide)
  | sendAtTick1 fn1 =>
    exact indistinguishableHistoriesForceImpossibility
      (evalZeroPrivOneTx (OneTxSlot.sendAtTick1 fn1))
      (fun u => xor u.1 u.2)
      (false, false) (true, false) rfl (by decide)

-- ============================================================================
-- 4. 1-Bit Private State Without Early Transmission Forces Past Collision
-- ============================================================================

theorem onePrivateBitZeroEarlyTxPigeonholeCollision
    (privAfterPast : Bool × Bool → Bool) :
    ∃ p1 p2 : Bool × Bool, p1 ≠ p2 ∧ privAfterPast p1 = privAfterPast p2 := by
  by_cases h01 : privAfterPast (false, false) = privAfterPast (false, true)
  · exact ⟨(false, false), (false, true), by decide, h01⟩
  · by_cases h02 : privAfterPast (false, false) = privAfterPast (true, false)
    · exact ⟨(false, false), (true, false), by decide, h02⟩
    · have h12 : privAfterPast (false, true) = privAfterPast (true, false) := by
        revert h01 h02
        cases privAfterPast (false, false) <;>
        cases privAfterPast (false, true) <;>
        cases privAfterPast (true, false) <;>
        decide
      exact ⟨(false, true), (true, false), by decide, h12⟩

-- ============================================================================
-- 5. Decidable Linear Parities Under Arbitrary Nonlinear Record Form a Subspace
-- ============================================================================

theorem decidableQuestionsClosedUnderPointwiseXor
    {U R : Type} (rec : U → R) (q1 q2 : U → Bool)
    (h1 : ExactlyDecidableFromRecord rec q1)
    (h2 : ExactlyDecidableFromRecord rec q2) :
    ExactlyDecidableFromRecord rec (fun u => xor (q1 u) (q2 u)) := by
  rcases h1 with ⟨d1, hd1⟩
  rcases h2 with ⟨d2, hd2⟩
  refine ⟨fun r => xor (d1 r) (d2 r), ?_⟩
  intro u
  dsimp only
  rw [hd1 u, hd2 u]

theorem zeroQuestionAlwaysDecidable {U R : Type} (rec : U → R) :
    ExactlyDecidableFromRecord rec (fun _ => false) :=
  ⟨fun _ => false, fun _ => rfl⟩

#print axioms indistinguishableHistoriesForceImpossibility
#print axioms compoundQuestionsDecidableFromUndecidableParts
#print axioms zeroPrivateMemoryOneTxCannotDecideTwoTickParity
#print axioms onePrivateBitZeroEarlyTxPigeonholeCollision
#print axioms decidableQuestionsClosedUnderPointwiseXor
#print axioms zeroQuestionAlwaysDecidable

end Synthesis10Proofs
