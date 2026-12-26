import Std

/- The two copies of a packet are viewed as (old,shared) and (shared,new).
All adjacent pairs with matching shared data are permitted. The projection
is a maximal common label of the two sides, up to renaming. -/
namespace Overlap
set_option autoImplicit false
variable {A S L : Type}

theorem sharedLabel (a0 : A) (f : A × S → L) (g : S × A → L)
    (agree : ∀ a b s, f (a,s) = g (s,b)) :
    ∃ h : S → L, (∀ a s, f (a,s) = h s) ∧ (∀ s b, g (s,b) = h s) := by
  refine ⟨fun s => f (a0,s), ?_, ?_⟩
  · intro a s
    exact (agree a a0 s).trans (agree a0 a0 s).symm
  · intro s b
    exact (agree a0 b s).symm

-- The overlap graph has exactly one linked component per shared value.
inductive Link (A S : Type) : (A × S) ⊕ (S × A) → (A × S) ⊕ (S × A) → Prop where
  | edge (a b : A) (s : S) : Link A S (.inl (a,s)) (.inr (s,b))
  | rev {p q} : Link A S p q → Link A S q p
  | join {p q r} : Link A S p q → Link A S q r → Link A S p r

def part : (A × S) ⊕ (S × A) → S
  | .inl v => v.2
  | .inr v => v.1

theorem connected (a0 : A) (p q : (A × S) ⊕ (S × A)) :
    Link A S p q ↔ part p = part q := by
  constructor
  · intro h
    induction h with
    | edge => rfl
    | rev _ ih => exact ih.symm
    | join _ _ i j => exact i.trans j
  · intro h
    have center (x : (A × S) ⊕ (S × A)) :
        Link A S x (.inl (a0,part x)) := by
      cases x with
      | inl pair => exact .join (.edge pair.1 a0 pair.2) (.rev (.edge a0 a0 pair.2))
      | inr pair => exact .rev (.edge a0 pair.2 pair.1)
    have hp := center p
    rw [h] at hp
    exact .join hp (.rev (center q))

-- Joining the two recovered labels never loses a symbol of a word of length ≥ 2.
theorem joinLossless (a b a' b' : A) (s t : S)
    (hp : (a,s) = (a',t)) (hs : (s,b) = (t,b')) :
    (a,s,b) = (a',t,b') := by
  cases hp
  cases hs
  rfl

#print axioms sharedLabel
#print axioms connected
#print axioms joinLossless
end Overlap
