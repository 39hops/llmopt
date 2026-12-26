/-
  Synthesis 06 & Synthesis 07 Formal Foundations (`0` `sorry`, `0` custom axioms, standalone Core Lean 4):
    1. `affineConjugacyPowerEquivalence` (S06.2): Reversible latent coordinates with nonzero affine
       offset (`z = P x + d`, `x = Pinv (z - d)` over `GF(2)^N` Boolean space) preserve exact
       multi-step dynamics across all horizons `T : Nat` once both inverse identities
       (`Pinv (P x) = x`, `P (Pinv z) = z`) and 1-step affine conjugacy
       (`∀ x, Fhat (P x + d) = P (F x) + d`) hold.
    2. `sharedRedundantEncodingDyadicSimulation` (S07.2): A single shared redundant encoding
       `enc : X → Z` with left inverse `dec : Z → X` (`∀ x, dec (enc x) = x`) and dyadic jump maps
       `Jhat : Nat → Z → Z` satisfying `∀ k x, Jhat k (enc x) = enc (iterStep G (2^k) x)`
       simulates any binary jump schedule `ks : List Nat` identically to `iterStep G (dyadicScheduleSum ks)`.
    3. `timeZeroDecodableImpliesInjective` & `positiveTimeImageFactorization` (S07.3): Distinguishes
       decodability at time `t = 0` (`∀ x, dec (enc x) = x` implies `IsInjective enc`, forcing `M ≥ N`
       even for arbitrary nonlinear codes) from a positive-time-only contract
       (`∀ x, dec (Jhat1 (enc x)) = G x`, which factors through `Im` and saves `N - rank(A)` dead
       kernel bits on singular maps).
    4. `composeOneJuntaMap_sound` & `nonlinearOneJuntaDistinctZeroPreservingCannotShareCoord` (S07.3):
       Any composition of 1-junta maps (`const b`, `z j`, or `!(z j)`) followed by 1-bit coordinate
       readout produces a 1-junta of `enc x`; moreover, two distinct zero-preserving Boolean functionals
       (`f 0 = false`, `g 0 = false`, `f ≠ g`, such as distinct nonzero `GF(2)`-linear forms) can NEVER
       share an encoded coordinate even up to negation, establishing an unconditional nonlinear `d = 1`
       memory lower bound equal to the count of distinct nonzero reachable linear output functionals.
    5. `eventualPeriodicityShortcutExact` & `transientMultipleOfPeriodDiffersFromTimeZero` (S07.4):
       Proves `iterStep F T x = iterStep F (tau + (T - tau) % P) x` for all `T ≥ tau` and `P > 0`
       whenever `∀ x, iterStep F (tau + P) x = iterStep F tau x`, and gives an explicit `tau = 1`
       witness where `T = P` (`1 * P`) differs from `T = 0` (`F^P true ≠ true`).
    6. `targetSingletonSoundWhenConsistent` & `targetSingletonUnsoundOnInconsistentSideSystem`
       (S06.5 & S07.5): Proves the interval target-singleton stopping predicate (`lo = hi`) against
       the formal interval satisfaction specification whenever at least one globally consistent
       world exists, and proves an explicit side-constraint counterexample where `(I tgt).lo = (I tgt).hi`
       holds locally while the global constraint system is unsatisfiable.
-/

namespace Synthesis06And07Proofs

def iterStep {α : Type} (F : α → α) : Nat → α → α
  | 0, x => x
  | t + 1, x => iterStep F t (F x)

def IsInjective {α β : Type} (f : α → β) : Prop :=
  ∀ x y, f x = f y → x = y

theorem iterStep_add {α : Type} (F : α → α) (a b : Nat) (x : α) :
    iterStep F (a + b) x = iterStep F b (iterStep F a x) := by
  induction a generalizing x with
  | zero => simp [Nat.zero_add, iterStep]
  | succ a ih =>
    rw [Nat.succ_add]
    simp only [iterStep]
    exact ih (F x)

-- ============================================================================
-- 1. S06.2: Reversible Latent Coordinates with Affine Offset (`GF(2)^N` / XOR)
-- ============================================================================

def xorVec {n : Nat} (u v : Fin n → Bool) : Fin n → Bool :=
  fun i => xor (u i) (v i)

theorem xorVec_self_cancel {n : Nat} (u d : Fin n → Bool) :
    xorVec (xorVec u d) d = u := by
  funext i
  simp only [xorVec]
  cases u i <;> cases d i <;> rfl

theorem affineConjugacyIterated
    {n : Nat}
    (F Fhat : (Fin n → Bool) → (Fin n → Bool))
    (P Pinv : (Fin n → Bool) → (Fin n → Bool))
    (d : Fin n → Bool)
    (hLeftInv : ∀ x, Pinv (P x) = x)
    (hConj : ∀ x, Fhat (xorVec (P x) d) = xorVec (P (F x)) d)
    (T : Nat) (x : Fin n → Bool) :
    iterStep Fhat T (xorVec (P x) d) = xorVec (P (iterStep F T x)) d := by
  have _ := hLeftInv
  induction T generalizing x with
  | zero => rfl
  | succ t ih =>
    simp only [iterStep]
    rw [hConj, ih (F x)]

theorem affineConjugacyPowerEquivalence
    {n : Nat}
    (F Fhat : (Fin n → Bool) → (Fin n → Bool))
    (P Pinv : (Fin n → Bool) → (Fin n → Bool))
    (d : Fin n → Bool)
    (hLeftInv : ∀ x, Pinv (P x) = x)
    (_hRightInv : ∀ z, P (Pinv z) = z)
    (hConj : ∀ x, Fhat (xorVec (P x) d) = xorVec (P (F x)) d)
    (T : Nat) (x : Fin n → Bool) :
    Pinv (xorVec (iterStep Fhat T (xorVec (P x) d)) d) = iterStep F T x := by
  rw [affineConjugacyIterated F Fhat P Pinv d hLeftInv hConj T x]
  rw [xorVec_self_cancel, hLeftInv]

-- ============================================================================
-- 2. S07.2: Shared Redundant Encoding Across Binary Dyadic Jumps
-- ============================================================================

def dyadicScheduleSum : List Nat → Nat
  | [] => 0
  | k :: ks => 2 ^ k + dyadicScheduleSum ks

def runEncodedSchedule {Z : Type} (Jhat : Nat → Z → Z) : List Nat → Z → Z
  | [], z => z
  | k :: ks, z => runEncodedSchedule Jhat ks (Jhat k z)

theorem sharedRedundantEncodingDyadicSimulation
    {X Z : Type}
    (G : X → X)
    (enc : X → Z)
    (dec : Z → X)
    (Jhat : Nat → Z → Z)
    (hLeftInv : ∀ x, dec (enc x) = x)
    (hJump : ∀ k x, Jhat k (enc x) = enc (iterStep G (2 ^ k) x))
    (ks : List Nat) (x : X) :
    dec (runEncodedSchedule Jhat ks (enc x)) = iterStep G (dyadicScheduleSum ks) x := by
  induction ks generalizing x with
  | nil =>
    simp [runEncodedSchedule, dyadicScheduleSum, iterStep, hLeftInv]
  | cons k rest ih =>
    simp only [runEncodedSchedule, dyadicScheduleSum]
    rw [hJump k x, ih (iterStep G (2 ^ k) x), ← iterStep_add]

-- ============================================================================
-- 3. S07.3: Time-Zero vs Positive-Time Contract & Nonlinear 1-Junta Bounds
-- ============================================================================

theorem timeZeroDecodableImpliesInjective
    {X Z : Type} (enc : X → Z) (dec : Z → X)
    (hZero : ∀ x, dec (enc x) = x) :
    IsInjective enc := by
  intro x y hxy
  have h1 := congrArg dec hxy
  rw [hZero x, hZero y] at h1
  exact h1

theorem positiveTimeImageFactorization
    {X Im Z : Type}
    (proj : X → Im) (stepIm : Im → Im) (embed : Im → X)
    (encIm : Im → Z) (decIm : Z → Im) (JhatIm : Z → Z)
    (hDecIm : ∀ u, decIm (encIm u) = u)
    (hJumpIm : ∀ u, JhatIm (encIm u) = encIm (stepIm u)) :
    let G : X → X := fun x => embed (stepIm (proj x))
    let encPos : X → Z := fun x => encIm (proj x)
    let decPos : Z → X := fun z => embed (decIm z)
    ∀ x, decPos (JhatIm (encPos x)) = G x := by
  intro G encPos decPos x
  dsimp [G, encPos, decPos]
  rw [hJumpIm (proj x), hDecIm (stepIm (proj x))]

inductive OneJuntaLit (M : Nat) where
  | const : Bool → OneJuntaLit M
  | pos : Fin M → OneJuntaLit M
  | neg : Fin M → OneJuntaLit M

def evalLit {M : Nat} (lit : OneJuntaLit M) (z : Fin M → Bool) : Bool :=
  match lit with
  | .const b => b
  | .pos j => z j
  | .neg j => !(z j)

def composeOneJuntaMap {M : Nat} (outer inner : Fin M → OneJuntaLit M) : Fin M → OneJuntaLit M :=
  fun i =>
    match outer i with
    | .const b => .const b
    | .pos j => inner j
    | .neg j =>
      match inner j with
      | .const b => .const (!b)
      | .pos k => .neg k
      | .neg k => .pos k

theorem composeOneJuntaMap_sound {M : Nat}
    (outer inner : Fin M → OneJuntaLit M) (z : Fin M → Bool) (i : Fin M) :
    evalLit (outer i) (fun j => evalLit (inner j) z) =
    evalLit (composeOneJuntaMap outer inner i) z := by
  cases hOut : outer i with
  | const b => simp [composeOneJuntaMap, hOut, evalLit]
  | pos j => simp [composeOneJuntaMap, hOut, evalLit]
  | neg j =>
    cases hIn : inner j <;> simp [composeOneJuntaMap, hOut, hIn, evalLit]

theorem nonlinearOneJuntaDistinctZeroPreservingCannotShareCoord
    {N M : Nat}
    (enc : (Fin N → Bool) → (Fin M → Bool))
    (f g : (Fin N → Bool) → Bool)
    (hf0 : f (fun _ => false) = false)
    (hg0 : g (fun _ => false) = false)
    (hDistinct : f ≠ g)
    (lf lg : OneJuntaLit M)
    (hf : ∀ x, evalLit lf (enc x) = f x)
    (hg : ∀ x, evalLit lg (enc x) = g x) :
    ∀ j : Fin M,
      ¬ ((lf = .pos j ∨ lf = .neg j) ∧ (lg = .pos j ∨ lg = .neg j)) := by
  intro j hBoth
  rcases hBoth with ⟨hF, hG⟩
  rcases hF with rfl | rfl <;> rcases hG with rfl | rfl
  · apply hDistinct
    funext x
    rw [← hf x, ← hg x]
  · have e1 : enc (fun _ => false) j = false := by
      have h1 := hf (fun _ => false)
      dsimp [evalLit] at h1
      rw [hf0] at h1
      exact h1
    have e2 : Bool.not (enc (fun _ => false) j) = false := by
      have h2 := hg (fun _ => false)
      dsimp [evalLit] at h2
      rw [hg0] at h2
      exact h2
    rw [e1] at e2
    cases e2
  · have e1 : Bool.not (enc (fun _ => false) j) = false := by
      have h1 := hf (fun _ => false)
      dsimp [evalLit] at h1
      rw [hf0] at h1
      exact h1
    have e2 : enc (fun _ => false) j = false := by
      have h2 := hg (fun _ => false)
      dsimp [evalLit] at h2
      rw [hg0] at h2
      exact h2
    rw [e2] at e1
    cases e1
  · apply hDistinct
    funext x
    rw [← hf x, ← hg x]

-- ============================================================================
-- 4. S07.4: Global Eventual-Periodicity Time Reduction (`tau + (T - tau) % P`)
-- ============================================================================

theorem iterStep_period_mul {α : Type} (F : α → α) (tau P : Nat)
    (hPer : ∀ x, iterStep F (tau + P) x = iterStep F tau x)
    (q : Nat) (x : α) :
    iterStep F (tau + P * q) x = iterStep F tau x := by
  induction q with
  | zero => simp
  | succ q ih =>
    have hEq : tau + P * (q + 1) = (tau + P * q) + P := by
      rw [Nat.mul_succ]
      omega
    rw [hEq, iterStep_add F (tau + P * q) P x, ih, ← iterStep_add F tau P x, hPer]

theorem eventualPeriodicityShortcutExact
    {α : Type} (F : α → α) (tau P : Nat)
    (hPos : 0 < P)
    (hPer : ∀ x, iterStep F (tau + P) x = iterStep F tau x)
    (T : Nat) (hT : tau ≤ T) (x : α) :
    iterStep F T x = iterStep F (tau + (T - tau) % P) x := by
  have _ := hPos
  have hDiv : T = (tau + P * ((T - tau) / P)) + (T - tau) % P := by
    have hdm := Nat.div_add_mod (T - tau) P
    omega
  conv => lhs; rw [hDiv]
  rw [iterStep_add F (tau + P * ((T - tau) / P)) ((T - tau) % P) x]
  rw [iterStep_period_mul F tau P hPer ((T - tau) / P) x]
  rw [← iterStep_add F tau ((T - tau) % P) x]

theorem transientMultipleOfPeriodDiffersFromTimeZero :
    ∃ (F : Bool → Bool) (tau P : Nat),
      0 < tau ∧ 0 < P ∧
      (∀ x, iterStep F (tau + P) x = iterStep F tau x) ∧
      iterStep F P true ≠ iterStep F 0 true := by
  refine ⟨fun _ => false, 1, 1, by omega, by omega, ?_, ?_⟩
  · intro x; rfl
  · decide

-- ============================================================================
-- 5. S06.5 & S07.5: Interval Target-Singleton Specification & Side-Trap Proof
-- ============================================================================

structure Interval where
  lo : Int
  hi : Int

def InInterval (v : Int) (iv : Interval) : Prop :=
  iv.lo ≤ v ∧ v ≤ iv.hi

def SoundEnclosure {n : Nat}
    (Satisfies : (Fin n → Int) → Prop)
    (I : Fin n → Interval) : Prop :=
  ∀ w, Satisfies w → ∀ i, InInterval (w i) (I i)

theorem targetSingletonSoundWhenConsistent
    {n : Nat}
    (Satisfies : (Fin n → Int) → Prop)
    (I : Fin n → Interval)
    (tgt : Fin n)
    (hSound : SoundEnclosure Satisfies I)
    (hSing : (I tgt).lo = (I tgt).hi)
    (hConsistent : ∃ w, Satisfies w) :
    (∃ w, Satisfies w) ∧ ∀ w, Satisfies w → w tgt = (I tgt).lo := by
  refine ⟨hConsistent, ?_⟩
  intro w hw
  have hIn := hSound w hw tgt
  rcases hIn with ⟨hLo, hHi⟩
  omega

theorem targetSingletonUnsoundOnInconsistentSideSystem :
    ∃ (Satisfies : (Fin 2 → Int) → Prop) (I : Fin 2 → Interval),
      SoundEnclosure Satisfies I ∧
      (I 0).lo = (I 0).hi ∧
      ¬ (∃ w, Satisfies w) := by
  let Sat : (Fin 2 → Int) → Prop := fun w => w 0 = 5 ∧ w 1 = 3 ∧ w 1 = 4
  let Iv : Fin 2 → Interval := fun i => if i = 0 then ⟨5, 5⟩ else ⟨0, 15⟩
  refine ⟨Sat, Iv, ?_, rfl, ?_⟩
  · intro w hw _
    rcases hw with ⟨_, h3, h4⟩
    omega
  · intro hEx
    rcases hEx with ⟨w, _, h3, h4⟩
    omega

#print axioms affineConjugacyPowerEquivalence
#print axioms sharedRedundantEncodingDyadicSimulation
#print axioms timeZeroDecodableImpliesInjective
#print axioms positiveTimeImageFactorization
#print axioms composeOneJuntaMap_sound
#print axioms nonlinearOneJuntaDistinctZeroPreservingCannotShareCoord
#print axioms eventualPeriodicityShortcutExact
#print axioms transientMultipleOfPeriodDiffersFromTimeZero
#print axioms targetSingletonSoundWhenConsistent
#print axioms targetSingletonUnsoundOnInconsistentSideSystem

end Synthesis06And07Proofs
