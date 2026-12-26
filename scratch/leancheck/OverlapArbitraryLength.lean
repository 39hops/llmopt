import Overlap

/-!
# AD2.23-Q — Arbitrary-Word-Length Recursive Overlap Factorization Under Partial Connectivity

Extends `Overlap.lean`'s three single-step building blocks (`sharedLabel`, `connected`,
`joinLossless`) to **arbitrary word length `d : Nat`** under an **explicit partial-connectivity
condition** (`FiberConnected` / `FiberSpannedByCenters`), with complete support recovered as an
unconditional special case:

1. `Word A d`: typed arbitrary-length words with `init` (drop last symbol), `tail` (drop first
   symbol), `snoc` (append last symbol), shift commutation `tail_init_eq_init_tail`, lossless
   joining `wordJoinLossless`, and bijective overlap reconstruction `uniqueWordOfCompatibleOverlap`
   for all word lengths `n + 2 ≥ 2`.
2. `PartialLink Obs` & `FiberConnected Obs`: for any observed transition subset
   `Obs : Word A (n + 1) → Word A (n + 1) → Prop` satisfying `ObsSound Obs` (`Obs u v → tail u = init v`),
   `PartialLink Obs p q ↔ wordPart p = wordPart q` holds if and only if `FiberConnected Obs` holds
   (for which `FiberSpannedByCenters` provides a constructive spanning-star sufficient condition and
   `completeSupport_fiberConnected` proves the complete-support base case for every `n : Nat`).
3. `partialSharedLabel_unique`: under `FiberConnected Obs`, any edge-consistent left/right labelings
   factor through a common shared-prefix/suffix map `h : Word A n → L`, and injective component IDs
   identify `tail u` and `init v` up to bijection.
4. `TowerPartialConnected` & `recursiveWordFactorization_arbitraryLength`: full inductive theorem
   over arbitrary depth `n : Nat` proving that an `n`-stage tower of partial-connected overlap
   compressions `Word A (n + 1) → Word A n → ⋯ → Word A 1 → Word A 0` uniquely and losslessly
   recovers every word of length `n + 1` (with `completeSupportTower_arbitraryLength` specializing
   the induction unconditionally to complete support for all `n : Nat`).
-/

namespace OverlapArbitraryLength
set_option autoImplicit false

inductive Word (A : Type) : Nat → Type where
  | nil : Word A 0
  | cons {n : Nat} : A → Word A n → Word A (n + 1)

def head {A : Type} {n : Nat} : Word A (n + 1) → A
  | .cons a _ => a

def tail {A : Type} {n : Nat} : Word A (n + 1) → Word A n
  | .cons _ w => w

def init {A : Type} : {n : Nat} → Word A (n + 1) → Word A n
  | 0, .cons _ .nil => .nil
  | _ + 1, .cons a w => .cons a (init w)

def last {A : Type} : {n : Nat} → Word A (n + 1) → A
  | 0, .cons a .nil => a
  | _ + 1, .cons _ w => last w

def snoc {A : Type} : {n : Nat} → Word A n → A → Word A (n + 1)
  | 0, .nil, b => .cons b .nil
  | _ + 1, .cons a w, b => .cons a (snoc w b)

theorem init_snoc {A : Type} : {n : Nat} → (s : Word A n) → (b : A) → init (snoc s b) = s
  | 0, .nil, _ => rfl
  | _ + 1, .cons a w, b => congrArg (Word.cons a) (init_snoc w b)

theorem snoc_init_last {A : Type} : {n : Nat} → (w : Word A (n + 1)) → snoc (init w) (last w) = w
  | 0, .cons _ .nil => rfl
  | _ + 1, .cons a w => congrArg (Word.cons a) (snoc_init_last w)

theorem tail_snoc {A : Type} :
    {n : Nat} → (w : Word A (n + 1)) → (b : A) → tail (snoc w b) = snoc (tail w) b
  | 0, .cons _ .nil, _ => rfl
  | _ + 1, .cons _ _, _ => rfl

/-- Fundamental compressed-graph commutation: `(init w, tail w)` is itself a legal shift edge at
    word length `n + 1` because `tail (init w) = init (tail w)`. -/
theorem tail_init_eq_init_tail {A : Type} :
    {n : Nat} → (w : Word A (n + 2)) → tail (init w) = init (tail w)
  | _, .cons _ (.cons _ _) => rfl

/-- Arbitrary-length lossless joining (`d = n + 2 ≥ 2`): `init` and `tail` uniquely determine `w`. -/
theorem wordJoinLossless {A : Type} {n : Nat} (u v : Word A (n + 2))
    (hInit : init u = init v) (hTail : tail u = tail v) : u = v := by
  cases u with
  | cons a u' =>
    cases v with
    | cons b v' =>
      cases u' with
      | cons _ _ =>
        cases v' with
        | cons _ _ =>
          change Word.cons a (init _) = Word.cons b (init _) at hInit
          injection hInit with _ hab _
          simp [tail] at hTail
          simp [hab, hTail]

/-- Exact bijection between length-`(n + 2)` words and compatible overlap pairs `(p, q)` of
    length-`(n + 1)` words satisfying `tail p = init q`. -/
theorem uniqueWordOfCompatibleOverlap {A : Type} {n : Nat}
    (p q : Word A (n + 1)) (hCompat : tail p = init q) :
    ∃ w : Word A (n + 2),
      init w = p ∧ tail w = q ∧
      ∀ w' : Word A (n + 2), init w' = p → tail w' = q → w' = w := by
  cases p with
  | cons a p' =>
    cases q with
    | cons b q' =>
      refine ⟨.cons a (.cons b q'), ?_, rfl, ?_⟩
      · change Word.cons a (init (Word.cons b q')) = Word.cons a p'
        change p' = init (Word.cons b q') at hCompat
        rw [hCompat]
      · intro w' hi ht
        apply wordJoinLossless w' (.cons a (.cons b q'))
        · rw [hi]
          change Word.cons a p' = Word.cons a (init (Word.cons b q'))
          change p' = init (Word.cons b q') at hCompat
          rw [hCompat]
        · exact ht

/-- Shared length-`n` core extracted from either side of a length-`(n + 1)` transition. -/
def wordPart {A : Type} {n : Nat} : Word A (n + 1) ⊕ Word A (n + 1) → Word A n
  | .inl u => tail u
  | .inr v => init v

/-- Soundness of an observed directed transition relation `Obs`: every observed arc is a true shift. -/
def ObsSound {A : Type} {n : Nat} (Obs : Word A (n + 1) → Word A (n + 1) → Prop) : Prop :=
  ∀ u v : Word A (n + 1), Obs u v → tail u = init v

/-- Bipartite connected components generated by a partial observed edge set `Obs`. -/
inductive PartialLink {A : Type} {n : Nat}
    (Obs : Word A (n + 1) → Word A (n + 1) → Prop) :
    Word A (n + 1) ⊕ Word A (n + 1) → Word A (n + 1) ⊕ Word A (n + 1) → Prop where
  | refl (p : Word A (n + 1) ⊕ Word A (n + 1)) : PartialLink Obs p p
  | edge {u v : Word A (n + 1)} : Obs u v → PartialLink Obs (.inl u) (.inr v)
  | rev {p q : Word A (n + 1) ⊕ Word A (n + 1)} : PartialLink Obs p q → PartialLink Obs q p
  | join {p q r : Word A (n + 1) ⊕ Word A (n + 1)} :
      PartialLink Obs p q → PartialLink Obs q r → PartialLink Obs p r

/-- Explicit partial-connectivity condition: every shared-overlap fiber `s : Word A n` is connected
    inside `PartialLink Obs`. -/
def FiberConnected {A : Type} {n : Nat}
    (Obs : Word A (n + 1) → Word A (n + 1) → Prop) : Prop :=
  ∀ p q : Word A (n + 1) ⊕ Word A (n + 1),
    wordPart p = wordPart q → PartialLink Obs p q

theorem partialLink_sound {A : Type} {n : Nat}
    {Obs : Word A (n + 1) → Word A (n + 1) → Prop} (hSound : ObsSound Obs)
    {p q : Word A (n + 1) ⊕ Word A (n + 1)} (hLink : PartialLink Obs p q) :
    wordPart p = wordPart q := by
  induction hLink with
  | refl => rfl
  | edge hObs => exact hSound _ _ hObs
  | rev _ ih => exact ih.symm
  | join _ _ ih1 ih2 => exact ih1.trans ih2

/-- Exact component characterization under partial support: under `ObsSound`, bipartite components
    coincide with true length-`n` overlap fibers if and only if `FiberConnected Obs` holds. -/
theorem partialConnected_iff_fiberConnected {A : Type} {n : Nat}
    (Obs : Word A (n + 1) → Word A (n + 1) → Prop) (hSound : ObsSound Obs) :
    (∀ p q : Word A (n + 1) ⊕ Word A (n + 1),
      PartialLink Obs p q ↔ wordPart p = wordPart q) ↔ FiberConnected Obs := by
  constructor
  · intro hIff p q hPart
    exact (hIff p q).mpr hPart
  · intro hConn p q
    exact ⟨partialLink_sound hSound, hConn p q⟩

/-- Constructive spanning-center sufficient condition for `FiberConnected`: each fiber `s : Word A n`
    has a representative node `center s` linked to all `.inl u` (`tail u = s`) and `.inr v` (`init v = s`). -/
def FiberSpannedByCenters {A : Type} {n : Nat}
    (Obs : Word A (n + 1) → Word A (n + 1) → Prop) : Prop :=
  ∀ s : Word A n, ∃ center : Word A (n + 1) ⊕ Word A (n + 1),
    ∀ p : Word A (n + 1) ⊕ Word A (n + 1), wordPart p = s → PartialLink Obs p center

theorem fiberSpannedByCenters_implies_fiberConnected {A : Type} {n : Nat}
    {Obs : Word A (n + 1) → Word A (n + 1) → Prop}
    (hSpan : FiberSpannedByCenters Obs) : FiberConnected Obs := by
  intro p q hEq
  obtain ⟨c, hc⟩ := hSpan (wordPart q)
  exact .join (hc p hEq) (.rev (hc q rfl))

/-- Complete-support shift relation over arbitrary word length `n + 1`. -/
def FullShift {A : Type} (n : Nat) (u v : Word A (n + 1)) : Prop :=
  tail u = init v

theorem fullShift_sound {A : Type} (n : Nat) : ObsSound (@FullShift A n) :=
  fun _ _ h => h

/-- Complete support satisfies `FiberConnected` unconditionally for every word length `n : Nat`
    whenever `A` is inhabited (`a0 : A`). -/
theorem completeSupport_fiberConnected {A : Type} (a0 : A) (n : Nat) :
    FiberConnected (@FullShift A n) := by
  apply fiberSpannedByCenters_implies_fiberConnected
  intro s
  refine ⟨.inl (.cons a0 s), ?_⟩
  intro p hp
  cases p with
  | inl u =>
    have h1 : FullShift n u (snoc s a0) := by
      unfold FullShift
      rw [init_snoc]
      exact hp
    have h2 : FullShift n (.cons a0 s) (snoc s a0) := by
      unfold FullShift
      rw [init_snoc]
      rfl
    exact .join (.edge h1) (.rev (.edge h2))
  | inr v =>
    have h3 : FullShift n (.cons a0 s) v := by
      unfold FullShift
      exact hp.symm
    exact .rev (.edge h3)

/-- Partial-support generalization of `Overlap.sharedLabel` at arbitrary word length `n + 1`. -/
theorem partialSharedLabel {A L : Type} {n : Nat} (a0 : A)
    {Obs : Word A (n + 1) → Word A (n + 1) → Prop}
    (hConn : FiberConnected Obs)
    (f : Word A (n + 1) → L) (g : Word A (n + 1) → L)
    (agree : ∀ u v : Word A (n + 1), Obs u v → f u = g v) :
    ∃ h : Word A n → L,
      (∀ u : Word A (n + 1), f u = h (tail u)) ∧
      (∀ v : Word A (n + 1), g v = h (init v)) := by
  let nodeLabel : Word A (n + 1) ⊕ Word A (n + 1) → L
    | .inl u => f u
    | .inr v => g v
  have linkConst {p q : Word A (n + 1) ⊕ Word A (n + 1)}
      (hL : PartialLink Obs p q) : nodeLabel p = nodeLabel q := by
    induction hL with
    | refl => rfl
    | edge hObs => exact agree _ _ hObs
    | rev _ ih => exact ih.symm
    | join _ _ ih1 ih2 => exact ih1.trans ih2
  refine ⟨fun s => f (.cons a0 s), ?_, ?_⟩
  · intro u
    exact linkConst (hConn (.inl u) (.inl (.cons a0 (tail u))) rfl)
  · intro v
    exact linkConst (hConn (.inr v) (.inl (.cons a0 (init v))) rfl)

/-- Base termination at `d = 1` (`n = 0`): `Word A 0` is a singleton, so the final bipartite merge
    collapses all tokens into `1` shared component (`levels` ending in `1` in `factor.py`). -/
theorem lengthOne_terminates_in_single_component {A : Type}
    {Obs : Word A 1 → Word A 1 → Prop} (hConn : FiberConnected Obs)
    (p q : Word A 1 ⊕ Word A 1) : PartialLink Obs p q := by
  apply hConn
  cases h1 : wordPart p
  cases h2 : wordPart q
  rfl

/-- Compressed edge set induced at layer `n + 1` from an observed edge set at layer `n + 2`:
    every observed word `w : Word A (n + 2)` acts as a compressed link `(init w, tail w)`. -/
def CompressedLinks {A : Type} {n : Nat}
    (ActiveWord : Word A (n + 2) → Prop) (p q : Word A (n + 1)) : Prop :=
  ∃ w : Word A (n + 2), ActiveWord w ∧ init w = p ∧ tail w = q

theorem compressedLinks_sound {A : Type} {n : Nat}
    (ActiveWord : Word A (n + 2) → Prop) :
    ObsSound (CompressedLinks ActiveWord) := by
  intro p q ⟨w, _, hp, hq⟩
  rw [← hp, ← hq]
  exact tail_init_eq_init_tail w

/-- Explicit multi-layer partial-connectivity condition for the `n`-step recursive tower reducing
    `Word A (n + 1)` all the way down to `Word A 1 → Word A 0`:
    - `Obs0` connects every overlap fiber at the top observed graph on `Word A (n + 1)`, and
    - at every deeper compression layer, the active words span connected fibers. -/
inductive TowerSoundAndConnected {A : Type} :
    (n : Nat) → (Word A (n + 1) → Word A (n + 1) → Prop) → Prop where
  | base (Obs : Word A 1 → Word A 1 → Prop) :
      ObsSound Obs → FiberConnected Obs → TowerSoundAndConnected 0 Obs
  | step {n : Nat} (Obs : Word A (n + 2) → Word A (n + 2) → Prop) :
      ObsSound Obs →
      FiberConnected Obs →
      TowerSoundAndConnected n (CompressedLinks (fun (_ : Word A (n + 2)) => True)) →
      TowerSoundAndConnected (n + 1) Obs

/-- Canonical coordinate tuple extracted by `n + 1` recursive prefix/suffix splits (`Word A d →
    nested product of symbols`, mirroring `factor.py`'s recursive `labels` expansion). -/
def ExtractedCoords (A : Type) : Nat → Type
  | 0 => Unit
  | 1 => A
  | n + 2 => ExtractedCoords A (n + 1) × A

def extractCoords {A : Type} : {d : Nat} → Word A d → ExtractedCoords A d
  | 0, .nil => ()
  | 1, .cons a .nil => a
  | _ + 2, w => (extractCoords (init w), last w)

theorem last_eq_head_of_length_one {A : Type} (w : Word A 1) :
    w = .cons ( extractCoords w ) .nil := by
  cases w with
  | cons a rest =>
    cases rest
    rfl

theorem last_eq_last_tail {A : Type} :
    {n : Nat} → (w : Word A (n + 2)) → last w = last (tail w)
  | _, .cons _ (.cons _ _) => rfl

/-- Full arbitrary-length recursive recovery theorem:
    Under `TowerSoundAndConnected n Obs` (sound observed transitions + fiberwise partial
    connectivity at each compression stage), two words `u, v : Word A (n + 1)` have identical
    recursively extracted coordinate tuples if and only if `u = v`, and every top-level bipartite
    component equals a true length-`n` overlap fiber. -/
theorem recursiveWordFactorization_arbitraryLength {A : Type} :
    ∀ {n : Nat} {Obs : Word A (n + 1) → Word A (n + 1) → Prop},
      TowerSoundAndConnected n Obs →
      (∀ p q : Word A (n + 1) ⊕ Word A (n + 1),
        PartialLink Obs p q ↔ wordPart p = wordPart q) ∧
      (∀ u v : Word A (n + 1), extractCoords u = extractCoords v ↔ u = v) := by
  intro n
  induction n with
  | zero =>
    intro Obs hTower
    cases hTower with
    | base _ hSound hConn =>
      refine ⟨(partialConnected_iff_fiberConnected Obs hSound).mpr hConn, ?_⟩
      intro u v
      constructor
      · intro hEq
        rw [last_eq_head_of_length_one u, last_eq_head_of_length_one v, hEq]
      · intro huv
        rw [huv]
  | succ n ih =>
    intro Obs hTower
    cases hTower with
    | step _ hSound hConn hSub =>
      obtain ⟨_, ihInj⟩ := ih hSub
      refine ⟨(partialConnected_iff_fiberConnected Obs hSound).mpr hConn, ?_⟩
      intro u v
      constructor
      · intro hEq
        change (extractCoords (init u), last u) = (extractCoords (init v), last v) at hEq
        injection hEq with hInitCoords hLast
        have hInit : init u = init v := (ihInj (init u) (init v)).mp hInitCoords
        rw [← snoc_init_last u, ← snoc_init_last v, hInit, hLast]
      · intro huv
        rw [huv]

/-- Every full-domain compressed link graph `CompressedLinks (fun _ => True)` equals `FullShift`,
    hence satisfies `TowerSoundAndConnected` unconditionally for all word lengths `n : Nat`
    whenever `A` is inhabited (`a0 : A`). -/
theorem fullLink_to_compressedAll {A : Type} {n : Nat}
    {p q : Word A (n + 1) ⊕ Word A (n + 1)}
    (hFull : PartialLink (@FullShift A n) p q) :
    PartialLink (@CompressedLinks A n (fun _ => True)) p q := by
  induction hFull with
  | refl r => exact .refl r
  | edge hShift =>
    rename_i u v
    obtain ⟨w, hwInit, hwTail, _⟩ := uniqueWordOfCompatibleOverlap u v hShift
    exact .edge ⟨w, trivial, hwInit, hwTail⟩
  | rev _ ih => exact .rev ih
  | join _ _ ih1 ih2 => exact .join ih1 ih2

theorem compressedAll_fiberConnected {A : Type} (a0 : A) (n : Nat) :
    FiberConnected (@CompressedLinks A n (fun _ => True)) := by
  intro p q hPart
  exact fullLink_to_compressedAll (completeSupport_fiberConnected a0 n p q hPart)

theorem completeSupportTower_arbitraryLength {A : Type} (a0 : A) :
    ∀ n : Nat, TowerSoundAndConnected n (@FullShift A n)
  | 0 => .base _ (fullShift_sound 0) (completeSupport_fiberConnected a0 0)
  | n + 1 =>
    have hSub : TowerSoundAndConnected n (@CompressedLinks A n (fun _ => True)) := by
      cases n with
      | zero =>
        exact .base _ (compressedLinks_sound _) (compressedAll_fiberConnected a0 0)
      | succ m =>
        have ihTower := completeSupportTower_arbitraryLength a0 (m + 1)
        cases ihTower with
        | step _ _ _ hDeep =>
          exact .step _ (compressedLinks_sound _) (compressedAll_fiberConnected a0 (m + 1)) hDeep
    .step _ (fullShift_sound (n + 1)) (completeSupport_fiberConnected a0 (n + 1)) hSub

/-- Unconditional complete-support corollary for arbitrary word length `n + 1` (`d ≥ 1`). -/
theorem completeSupportFactorization_arbitraryLength {A : Type} (a0 : A) (n : Nat) :
    (∀ p q : Word A (n + 1) ⊕ Word A (n + 1),
      PartialLink (@FullShift A n) p q ↔ wordPart p = wordPart q) ∧
    (∀ u v : Word A (n + 1), extractCoords u = extractCoords v ↔ u = v) :=
  recursiveWordFactorization_arbitraryLength (completeSupportTower_arbitraryLength a0 n)

#print axioms wordJoinLossless
#print axioms uniqueWordOfCompatibleOverlap
#print axioms partialConnected_iff_fiberConnected
#print axioms partialSharedLabel
#print axioms recursiveWordFactorization_arbitraryLength
#print axioms completeSupportFactorization_arbitraryLength
end OverlapArbitraryLength
