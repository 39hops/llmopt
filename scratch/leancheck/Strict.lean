import Std

/- Local isolated-pulse game over any alphabet. At the first two ticks of
   a pulse, the same wrong symbol is transmitted as a last and then middle
   component. At least one report is correct in any nominal explanation.
   Hence both shared components in that explanation are fixed.
   r is the received triple at the one queried tick. -/
namespace Strict
set_option autoImplicit false
variable {A R : Type}

structure P (A : Type) where
  x : A
  y : A
  z : A

-- If probe is first, the last symbol was altered. If second, the middle.
def Separates (q : P A → P A → R) : Prop :=
  (∀ (r : P A) (z : A), z ≠ r.z →
    q r ⟨r.x,r.y,z⟩ ≠ q r r) ∧
  (∀ (r : P A) (y u : A), y ≠ r.y →
    q r ⟨r.x,y,r.z⟩ ≠ q r ⟨r.x,r.y,u⟩)

def classify [DecidableEq A] (r t : P A) : Fin 3 :=
  if t.y ≠ r.y then (if t.z ≠ r.z then 0 else 2) else if t.z ≠ r.z then 1 else 0

theorem threeEnough [DecidableEq A] : Separates (@classify A _) := by
  constructor
  · intro r z h
    simp [classify,h]
  · intro r y u h
    simp [classify,h]
    split <;> decide

theorem triangle (q : P A → P A → R) (h : Separates q)
    (a b : A) (diff : b ≠ a) :
    ∃ i j k : R, i ≠ j ∧ k ≠ i ∧ k ≠ j := by
  let r : P A := ⟨a,a,a⟩
  exact ⟨q r ⟨a,a,b⟩, q r r, q r ⟨a,b,a⟩,
    h.1 r b diff, h.2 r b b diff, h.2 r b a diff⟩

theorem noBinary (a b : A) (diff : b ≠ a) (q : P A → P A → Bool) :
    ¬ Separates q := by
  intro h
  obtain ⟨i,j,k,h1,h2,h3⟩ := triangle q h a b diff
  cases i <;> cases j <;> cases k <;> simp_all

theorem staticInjection (q : P A → R) (h : Separates (fun _ t => q t)) (x : A) :
    ∀ p s : A × A, q ⟨x,p.1,p.2⟩ = q ⟨x,s.1,s.2⟩ → p = s := by
  rintro ⟨a,b⟩ ⟨c,d⟩ eq
  change q ⟨x,a,b⟩ = q ⟨x,c,d⟩ at eq
  by_cases e : a = c
  · subst c
    by_cases f : b = d
    · simp [f]
    · exact False.elim (h.1 ⟨x,a,d⟩ b f eq)
  · exact False.elim (h.2 ⟨x,c,b⟩ a d e eq)

theorem staticPair : Separates (fun (_ : P A) (t : P A) => (t.y,t.z)) := by
  constructor
  · intro r z h
    simp [h]
  · intro r y u h
    simp [h]

#print axioms threeEnough
#print axioms noBinary
#print axioms staticInjection
#print axioms staticPair
end Strict
