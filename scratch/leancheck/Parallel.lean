import Std

namespace Parallel

structure Token where
  a : Bool
  b : Bool
  c : Bool
  d : Bool
  e : Bool

def Arc (s t : Token) : Prop := t.a = s.b ∧ t.b = s.c ∧ t.d = s.e

def flip (m x : Bool) := if m then !x else x

theorem twice (m x : Bool) : flip m (flip m x) = x := by
  cases m <;> simp [flip]

def twist (f : Bool → Bool → Bool) (s : Token) : Token :=
  { s with d := flip (f s.a s.b) s.d, e := flip (f s.b s.c) s.e }

theorem involution (f : Bool → Bool → Bool) (s : Token) :
    twist f (twist f s) = s := by
  simp [twist, twice]

theorem support (f : Bool → Bool → Bool) (s t : Token) :
    Arc (twist f s) (twist f t) ↔ Arc s t := by
  simp only [Arc, twist]
  constructor
  · rintro ⟨ha,hb,hd⟩
    rw [ha,hb] at hd
    have h := congrArg (flip (f s.b s.c)) hd
    simp only [twice] at h
    exact ⟨ha,hb,h⟩
  · rintro ⟨ha,hb,hd⟩
    exact ⟨ha,hb,by rw [ha,hb,hd]⟩

def coupled (x y : Bool) : Nat := if x = y then 9 else 1
def residual (y : Bool) : Nat := if y then 1 else 9

theorem sameMass (x y : Bool) : coupled x y = residual (flip x y) := by
  cases x <;> cases y <;> decide

theorem kernel (t : Token) :
    coupled t.c t.e = residual (twist (fun _ b => b) t).e := sameMass t.c t.e

#print axioms involution
#print axioms support
#print axioms kernel
end Parallel
