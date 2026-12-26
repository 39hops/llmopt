import Std
set_option maxHeartbeats 20000000
set_option maxRecDepth 8000
namespace Synthesis
abbrev Sym := Fin 16
abbrev Pair := Nat × Nat
def pick (d x : Nat) := if d % 2 = 1 then x else 0
def step (x : Pair) (m : Sym) : Pair :=
  (pick m.val x.1 + pick (m.val / 4) x.2, pick (m.val / 2) x.1 + pick (m.val / 8) x.2)

def cut (k : Nat) (x : Pair) : Pair := (min k x.1,min k x.2)
theorem trunc (k x y d e : Nat) :
    min k (pick d x + pick e y) = min k (pick d (min k x) + pick e (min k y)) := by
  unfold pick
  split <;> split <;> omega

theorem compat (k : Nat) (x : Pair) (m : Sym) :
    cut k (step x m) = cut k (step (cut k x) m) := by
  simp only [step,cut]
  exact Prod.ext (trunc _ _ _ _ _) (trunc _ _ _ _ _)

def run (nxt : Nat → Sym → Nat) (q : Nat) (w : List Sym) := w.foldl nxt q
abbrev Ends := Pair × Pair
def both (r : Ends) (a : Sym) : Ends := (step r.1 a, step r.2 a)
def shape (x : Ends) := (cut 1 x.1, cut 1 x.2)
theorem shapeCompat (x : Ends) (a : Sym) : shape (both x a) = shape (both (shape x) a) :=
  Prod.ext (compat 1 x.1 a) (compat 1 x.2 a)
def as3 (x : Nat) : Fin 3 := ⟨min 2 x,by omega⟩
def as2 (x : Nat) : Fin 2 := ⟨min 1 x,by omega⟩
def same (x : Ends) := x.1.1 + x.2.2 > 0
def change (x : Ends) := x.1.1 + x.2.2 = 0 ∧ x.1.2 + x.2.1 > 0

namespace AnyQ
def table : List Nat := [1, 2, 3, 0, 2, 2, 0, 0, 3, 0, 3, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([1, 0, 1, 1] : List Nat)[q]?.getD 0
def bindState (x : Pair) := ([1, 3, 3, 2, 0, 0, 2, 0, 0] : List Nat)[3*x.1+x.2]?.getD 0
def claim (x : Pair) := x.1+x.2 > 0
theorem finiteStep : ∀ a b : Fin 3, ∀ m : Sym,
    transition (bindState (a.val,b.val)) m = bindState (cut 2 (step (a.val,b.val) m)) := by decide +kernel
theorem finiteOut : ∀ a b : Fin 3, output (bindState (a.val,b.val)) = 1 ↔ (a.val,b.val).1+(a.val,b.val).2 > 0 := by decide +kernel
theorem move (x : Pair) (m : Sym) :
    transition (bindState (cut 2 x)) m = bindState (cut 2 (step x m)) := by
  rw [compat 2 x m]
  exact finiteStep (as3 x.1) (as3 x.2) m
theorem result (x : Pair) : output (bindState (cut 2 x)) = 1 ↔ claim x := by
  have h : output (bindState (cut 2 x)) = 1 ↔ claim (cut 2 x) := finiteOut (as3 x.1) (as3 x.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Pair) :
    run transition (bindState (cut 2 x)) w = bindState (cut 2 (w.foldl step x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (cut 2 x)) m) t = _
    rw [move]
    exact ih (step x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl step (1,1)) := by
  have hi : bindState (cut 2 (1,1)) = 0 := by decide
  have h := execute w (1,1)
  rw [hi] at h
  rw [h, result]
#print axioms correct
end AnyQ

namespace ForcedQ
def table : List Nat := [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 14, 15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 1, 2, 3, 4, 2, 2, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 1, 5, 9, 12, 1, 5, 9, 12, 1, 5, 9, 12, 1, 5, 9, 12, 1, 6, 10, 15, 1, 6, 10, 15, 1, 6, 10, 15, 1, 6, 10, 15, 1, 5, 9, 12, 2, 6, 0, 13, 3, 7, 10, 14, 4, 8, 11, 15, 1, 6, 10, 15, 2, 6, 11, 15, 3, 8, 10, 15, 4, 8, 11, 15, 1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 12, 12, 12, 12, 1, 1, 1, 1, 6, 6, 6, 6, 10, 10, 10, 10, 15, 15, 15, 15, 1, 2, 3, 4, 6, 6, 8, 8, 10, 11, 10, 11, 15, 15, 15, 15, 1, 5, 9, 12, 5, 5, 12, 12, 9, 12, 9, 12, 12, 12, 12, 12, 1, 6, 10, 15, 5, 6, 14, 15, 9, 13, 10, 15, 12, 13, 14, 15, 1, 5, 9, 12, 6, 6, 13, 13, 10, 14, 10, 14, 15, 15, 15, 15, 1, 6, 10, 15, 6, 6, 15, 15, 10, 15, 10, 15, 15, 15, 15, 15]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] : List Nat)[q]?.getD 0
def bindState (x : Ends) := ([1, 9, 5, 12, 3, 10, 7, 14, 2, 0, 6, 13, 4, 11, 8, 15] : List Nat)[8*x.1.1+4*x.1.2+2*x.2.1+x.2.2]?.getD 0
def claim (x : Ends) := x.1.1+x.2.2 = 0 ∧ x.1.2+x.2.1 > 0
theorem finiteStep : ∀ a b c d : Fin 2, ∀ m : Sym,
    transition (bindState ((a.val,b.val),(c.val,d.val))) m = bindState (shape (both ((a.val,b.val),(c.val,d.val)) m)) := by decide +kernel
theorem finiteOut : ∀ a b c d : Fin 2, output (bindState ((a.val,b.val),(c.val,d.val))) = 1 ↔ ((a.val,b.val),(c.val,d.val)).1.1+((a.val,b.val),(c.val,d.val)).2.2 = 0 ∧ ((a.val,b.val),(c.val,d.val)).1.2+((a.val,b.val),(c.val,d.val)).2.1 > 0 := by decide +kernel
theorem move (x : Ends) (m : Sym) :
    transition (bindState (shape x)) m = bindState (shape (both x m)) := by
  rw [shapeCompat x m]
  exact finiteStep (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2) m
theorem result (x : Ends) : output (bindState (shape x)) = 1 ↔ claim x := by
  have h : output (bindState (shape x)) = 1 ↔ claim (shape x) := finiteOut (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Ends) :
    run transition (bindState (shape x)) w = bindState (shape (w.foldl both x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (shape x)) m) t = _
    rw [move]
    exact ih (both x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl both ((1,0),(0,1))) := by
  have hi : bindState (shape ((1,0),(0,1))) = 0 := by decide
  have h := execute w ((1,0),(0,1))
  rw [hi] at h
  rw [h, result]
#print axioms correct
end ForcedQ

namespace ManyQ
def table : List Nat := [1, 2, 3, 0, 2, 4, 0, 5, 3, 0, 6, 7, 0, 5, 7, 8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 1, 4, 6, 8, 1, 4, 6, 8, 1, 4, 6, 8, 1, 4, 6, 8, 1, 4, 6, 8, 2, 4, 7, 8, 3, 5, 6, 8, 0, 5, 7, 8, 1, 1, 1, 1, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 1, 2, 3, 0, 4, 4, 5, 5, 6, 7, 6, 7, 8, 8, 8, 8, 1, 4, 6, 8, 4, 4, 8, 8, 6, 8, 6, 8, 8, 8, 8, 8]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([1, 0, 0, 0, 1, 1, 1, 1, 1] : List Nat)[q]?.getD 0
def bindState (x : Pair) := ([1, 3, 6, 2, 0, 7, 4, 5, 8] : List Nat)[3*x.1+x.2]?.getD 0
def claim (x : Pair) := x.1+x.2 > 1
theorem finiteStep : ∀ a b : Fin 3, ∀ m : Sym,
    transition (bindState (a.val,b.val)) m = bindState (cut 2 (step (a.val,b.val) m)) := by decide +kernel
theorem finiteOut : ∀ a b : Fin 3, output (bindState (a.val,b.val)) = 1 ↔ (a.val,b.val).1+(a.val,b.val).2 > 1 := by decide +kernel
theorem move (x : Pair) (m : Sym) :
    transition (bindState (cut 2 x)) m = bindState (cut 2 (step x m)) := by
  rw [compat 2 x m]
  exact finiteStep (as3 x.1) (as3 x.2) m
theorem result (x : Pair) : output (bindState (cut 2 x)) = 1 ↔ claim x := by
  have h : output (bindState (cut 2 x)) = 1 ↔ claim (cut 2 x) := finiteOut (as3 x.1) (as3 x.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Pair) :
    run transition (bindState (cut 2 x)) w = bindState (cut 2 (w.foldl step x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (cut 2 x)) m) t = _
    rw [move]
    exact ih (step x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl step (1,1)) := by
  have hi : bindState (cut 2 (1,1)) = 0 := by decide
  have h := execute w (1,1)
  rw [hi] at h
  rw [h, result]
#print axioms correct
end ManyQ

namespace RingQ
def table : List Nat := [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 14, 15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 1, 2, 3, 4, 2, 2, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 1, 5, 9, 12, 1, 5, 9, 12, 1, 5, 9, 12, 1, 5, 9, 12, 1, 6, 10, 15, 1, 6, 10, 15, 1, 6, 10, 15, 1, 6, 10, 15, 1, 5, 9, 12, 2, 6, 0, 13, 3, 7, 10, 14, 4, 8, 11, 15, 1, 6, 10, 15, 2, 6, 11, 15, 3, 8, 10, 15, 4, 8, 11, 15, 1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 12, 12, 12, 12, 1, 1, 1, 1, 6, 6, 6, 6, 10, 10, 10, 10, 15, 15, 15, 15, 1, 2, 3, 4, 6, 6, 8, 8, 10, 11, 10, 11, 15, 15, 15, 15, 1, 5, 9, 12, 5, 5, 12, 12, 9, 12, 9, 12, 12, 12, 12, 12, 1, 6, 10, 15, 5, 6, 14, 15, 9, 13, 10, 15, 12, 13, 14, 15, 1, 5, 9, 12, 6, 6, 13, 13, 10, 14, 10, 14, 15, 15, 15, 15, 1, 6, 10, 15, 6, 6, 15, 15, 10, 15, 10, 15, 15, 15, 15, 15]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1] : List Nat)[q]?.getD 0
def bindState (x : Ends) := ([1, 9, 5, 12, 3, 10, 7, 14, 2, 0, 6, 13, 4, 11, 8, 15] : List Nat)[8*x.1.1+4*x.1.2+2*x.2.1+x.2.2]?.getD 0
def claim (x : Ends) := x.1.1+x.2.2 > 0
theorem finiteStep : ∀ a b c d : Fin 2, ∀ m : Sym,
    transition (bindState ((a.val,b.val),(c.val,d.val))) m = bindState (shape (both ((a.val,b.val),(c.val,d.val)) m)) := by decide +kernel
theorem finiteOut : ∀ a b c d : Fin 2, output (bindState ((a.val,b.val),(c.val,d.val))) = 1 ↔ ((a.val,b.val),(c.val,d.val)).1.1+((a.val,b.val),(c.val,d.val)).2.2 > 0 := by decide +kernel
theorem move (x : Ends) (m : Sym) :
    transition (bindState (shape x)) m = bindState (shape (both x m)) := by
  rw [shapeCompat x m]
  exact finiteStep (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2) m
theorem result (x : Ends) : output (bindState (shape x)) = 1 ↔ claim x := by
  have h : output (bindState (shape x)) = 1 ↔ claim (shape x) := finiteOut (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Ends) :
    run transition (bindState (shape x)) w = bindState (shape (w.foldl both x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (shape x)) m) t = _
    rw [move]
    exact ih (both x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl both ((1,0),(0,1))) := by
  have hi : bindState (shape ((1,0),(0,1))) = 0 := by decide
  have h := execute w ((1,0),(0,1))
  rw [hi] at h
  rw [h, result]
#print axioms correct
end RingQ

namespace UniqueQ
def table : List Nat := [1, 2, 3, 0, 2, 1, 0, 4, 3, 0, 1, 5, 0, 4, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 2, 1, 5, 1, 3, 4, 1, 1, 0, 4, 5, 1, 1, 2, 3, 0, 1, 1, 4, 4, 1, 5, 1, 5, 1, 1, 1, 1]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([0, 0, 1, 1, 0, 0] : List Nat)[q]?.getD 0
def bindState (x : Pair) := ([1, 3, 1, 2, 0, 5, 1, 4, 1] : List Nat)[3*x.1+x.2]?.getD 0
def claim (x : Pair) := x.1+x.2 = 1
theorem finiteStep : ∀ a b : Fin 3, ∀ m : Sym,
    transition (bindState (a.val,b.val)) m = bindState (cut 2 (step (a.val,b.val) m)) := by decide +kernel
theorem finiteOut : ∀ a b : Fin 3, output (bindState (a.val,b.val)) = 1 ↔ (a.val,b.val).1+(a.val,b.val).2 = 1 := by decide +kernel
theorem move (x : Pair) (m : Sym) :
    transition (bindState (cut 2 x)) m = bindState (cut 2 (step x m)) := by
  rw [compat 2 x m]
  exact finiteStep (as3 x.1) (as3 x.2) m
theorem result (x : Pair) : output (bindState (cut 2 x)) = 1 ↔ claim x := by
  have h : output (bindState (cut 2 x)) = 1 ↔ claim (cut 2 x) := finiteOut (as3 x.1) (as3 x.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Pair) :
    run transition (bindState (cut 2 x)) w = bindState (cut 2 (w.foldl step x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (cut 2 x)) m) t = _
    rw [move]
    exact ih (step x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl step (1,1)) := by
  have hi : bindState (cut 2 (1,1)) = 0 := by decide
  have h := execute w (1,1)
  rw [hi] at h
  rw [h, result]
#print axioms correct
end UniqueQ

namespace SmallQ
def table : List Nat := [1, 2, 3, 4, 5, 1, 6, 7, 8, 0, 1, 9, 10, 11, 12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 1, 2, 3, 4, 2, 2, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 1, 5, 8, 10, 1, 5, 8, 10, 1, 5, 8, 10, 1, 5, 8, 10, 1, 5, 8, 10, 2, 1, 0, 11, 3, 6, 1, 12, 4, 7, 9, 1, 1, 1, 1, 1, 2, 1, 9, 1, 3, 7, 1, 1, 4, 7, 9, 1, 1, 1, 1, 1, 5, 5, 5, 5, 8, 8, 8, 8, 10, 10, 10, 10, 1, 2, 3, 4, 1, 1, 7, 7, 1, 9, 1, 9, 1, 1, 1, 1, 1, 5, 8, 10, 5, 5, 10, 10, 8, 10, 8, 10, 10, 10, 10, 10, 1, 1, 1, 1, 5, 1, 12, 1, 8, 11, 1, 1, 10, 11, 12, 1, 1, 5, 8, 10, 1, 1, 11, 11, 1, 12, 1, 12, 1, 1, 1, 1]
def transition (q : Nat) (a : Sym) := table[q*16+a.val]?.getD 0
def output (q : Nat) := ([0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0] : List Nat)[q]?.getD 0
def bindState (x : Ends) := ([1, 8, 5, 10, 3, 1, 6, 12, 2, 0, 1, 11, 4, 9, 7, 1] : List Nat)[8*x.1.1+4*x.1.2+2*x.2.1+x.2.2]?.getD 0
def claim (x : Ends) := x.1.1+x.2.2 = 0 ∧ x.1.2+x.2.1 > 0
theorem finiteStep : ∀ a b c d : Fin 2, ∀ m : Sym,
    transition (bindState ((a.val,b.val),(c.val,d.val))) m = bindState (shape (both ((a.val,b.val),(c.val,d.val)) m)) := by decide +kernel
theorem finiteOut : ∀ a b c d : Fin 2, output (bindState ((a.val,b.val),(c.val,d.val))) = 1 ↔ ((a.val,b.val),(c.val,d.val)).1.1+((a.val,b.val),(c.val,d.val)).2.2 = 0 ∧ ((a.val,b.val),(c.val,d.val)).1.2+((a.val,b.val),(c.val,d.val)).2.1 > 0 := by decide +kernel
theorem move (x : Ends) (m : Sym) :
    transition (bindState (shape x)) m = bindState (shape (both x m)) := by
  rw [shapeCompat x m]
  exact finiteStep (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2) m
theorem result (x : Ends) : output (bindState (shape x)) = 1 ↔ claim x := by
  have h : output (bindState (shape x)) = 1 ↔ claim (shape x) := finiteOut (as2 x.1.1) (as2 x.1.2) (as2 x.2.1) (as2 x.2.2)
  rw [h]
  simp only [claim,shape,cut]
  omega
theorem execute (w : List Sym) (x : Ends) :
    run transition (bindState (shape x)) w = bindState (shape (w.foldl both x)) := by
  induction w generalizing x with
  | nil => rfl
  | cons m t ih =>
    change run transition (transition (bindState (shape x)) m) t = _
    rw [move]
    exact ih (both x m)
theorem correct (w : List Sym) :
    output (run transition 0 w) = 1 ↔ claim (w.foldl both ((1,0),(0,1))) := by
  have hi : bindState (shape ((1,0),(0,1))) = 0 := by decide
  have h := execute w ((1,0),(0,1))
  rw [hi] at h
  rw [h, result]
#print axioms correct
end SmallQ

end Synthesis
