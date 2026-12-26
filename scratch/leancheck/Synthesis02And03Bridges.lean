import Weighted

namespace BoundModel
open Synthesis Weighted

def rows : List Nat := [1, 0, 1, 0, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
def outs : List Nat := [0, 1, 0]
def decode : List Nat := [1, 0]

theorem lookup : ∀ q : Fin 3, ∀ b : Bool,
    rows[q.val*6+3*b.toNat]?.getD 9 = trans q.val b (some false) ∧
    rows[q.val*6+3*b.toNat+1]?.getD 9 = trans q.val b (some true) ∧
    rows[q.val*6+3*b.toNat+2]?.getD 9 = trans q.val b none ∧
    outs[q.val]?.getD 9 = (decide (q.val = 1)).toNat ∧
    decode[b.toNat]?.getD 9 = (if b then 0 else 1) := by
  decide

theorem prior : AnyQ.table = [1, 2, 3, 0, 2, 2, 0, 0, 3, 0, 3, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0] ∧
    ∀ q : Fin 4, AnyQ.output q.val = ([1, 0, 1, 1] : List Nat)[q.val]?.getD 9 := by
  decide

def andG (a b : Nat) := if a < b then b else if a = b then a else a
theorem andEq (a b : Nat) : andG a b = max a b := by
  unfold andG
  split <;> (try split) <;> omega

def orG (a b : Nat) := if a < b then a else if a = b then a else b
theorem orEq (a b : Nat) : orG a b = min a b := by
  unfold orG
  split <;> (try split) <;> omega

def update (p : Pair) (w : Panel) : Pair :=
  ((orG (andG p.1 w.a) (andG p.2 w.c)), (orG (andG p.1 w.b) (andG p.2 w.d)))
def result (p : Pair) := (orG p.1 p.2)

theorem same : update = relax := by
  funext p w
  simp [update, relax, orEq, andEq]

theorem onePass (ws : List Panel) (d : Nat) (h : bounded ws d) :
    result (ws.foldl update (0,0)) = solve ws d [] := by
  rw [universal ws d h, same]
  simp [best, result, orEq]

#print axioms lookup
#print axioms prior
#print axioms onePass
end BoundModel

namespace Fitted
open Weighted
abbrev State := Nat × Nat

namespace D
def truth (r : State) (w : Panel) : State := (min (max r.1 w.a) (max r.2 w.c), min (max r.1 w.b) (max r.2 w.d))
def update (r : State) (w : Panel) : State := ((min (max w.c r.2) (max w.a r.1)), (min (max w.d r.2) (max w.b r.1)))
def output (r : State) := (min r.2 r.1)
def readout (r : State) := min r.1 r.2
theorem inv (ws : List Panel) (r : State) :
    ws.foldl update (id r) = id (ws.foldl truth r) := by
  induction ws generalizing r with
  | nil => rfl
  | cons w ws ih =>
    have h : update (id r) w = id (truth r w) := by
      simp [update, truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem correct (ws : List Panel) :
    output (ws.foldl update (0,0)) = readout (ws.foldl truth (0,0)) := by
  change output (ws.foldl update (id (0,0))) = _
  rw [inv]
  simp [output, readout, Nat.min_comm]
#print axioms correct
end D

namespace P
def truth (r : State) (w : Panel) : State := (max (min r.1 w.d) (min r.2 w.a), max (min r.1 w.b) (min r.2 w.c))
def update (r : State) (w : Panel) : State := ((max (min w.d r.1) (min w.a r.2)), (max (min w.c r.2) (min w.b r.1)))
def output (r : State) := (max r.2 r.1)
def readout (r : State) := max r.1 r.2
theorem inv (ws : List Panel) (r : State) :
    ws.foldl update (id r) = id (ws.foldl truth r) := by
  induction ws generalizing r with
  | nil => rfl
  | cons w ws ih =>
    have h : update (id r) w = id (truth r w) := by
      simp [update, truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem correct (ws : List Panel) (cap : Nat) :
    output (ws.foldl update (cap,cap)) = readout (ws.foldl truth (cap,cap)) := by
  change output (ws.foldl update (id (cap,cap))) = _
  rw [inv]
  simp [output, readout, Nat.max_comm]
#print axioms correct
end P

namespace Q
def truth (r : State) (w : Panel) : State := (min (r.1+w.c) (r.2+w.b), min (r.1+w.d) (r.2+w.a))
def update (r : State) (w : Panel) : State := ((min (Nat.add w.d r.2) (Nat.add w.a r.1)), (min (Nat.add w.c r.2) (Nat.add w.b r.1)))
def output (r : State) := (min r.2 r.1)
def readout (r : State) := min r.1 r.2
theorem inv (ws : List Panel) (r : State) :
    ws.foldl update (Prod.swap r) = Prod.swap (ws.foldl truth r) := by
  induction ws generalizing r with
  | nil => rfl
  | cons w ws ih =>
    have h : update (Prod.swap r) w = Prod.swap (truth r w) := by
      simp [update, truth, Nat.min_comm, Nat.add_comm]
    simp only [List.foldl_cons, h, ih]
theorem correct (ws : List Panel) :
    output (ws.foldl update (0,0)) = readout (ws.foldl truth (0,0)) := by
  change output (ws.foldl update (Prod.swap (0,0))) = _
  rw [inv]
  simp [output, readout]
#print axioms correct
end Q

namespace Y
def truth (r : State) (w : Panel) : State := (min (max r.1 w.b) (max r.2 w.c), min (max r.1 w.d) (max r.2 w.a))
def update (r : State) (w : Panel) : State := ((min (max w.d r.2) (max w.a r.1)), (min (max w.c r.1) (max w.b r.2)))
def output (r : State) := r.1
def readout (r : State) := r.2
theorem inv (ws : List Panel) (r : State) :
    ws.foldl update (Prod.swap r) = Prod.swap (ws.foldl truth r) := by
  induction ws generalizing r with
  | nil => rfl
  | cons w ws ih =>
    have h : update (Prod.swap r) w = Prod.swap (truth r w) := by
      simp [update, truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem correct (ws : List Panel) (cap : Nat) :
    output (ws.foldl update (cap,0)) = readout (ws.foldl truth (0,cap)) := by
  change output (ws.foldl update (Prod.swap (0,cap))) = _
  rw [inv]
  simp [output, readout]
#print axioms correct
end Y

theorem previous (ws : List Panel) (d : Nat) (hw : bounded ws d) :
    D.output (ws.foldl D.update (0,0)) = solve ws d [] := by
  rw [D.correct, universal ws d hw]
  rfl
#print axioms previous
end Fitted

namespace Anonymous
open Fitted Weighted

namespace ND
def step (r : State) (w : Panel) : State := ((min (max r.2 w.b) (max r.1 w.d)), (min (max r.2 w.a) (max r.1 w.c)))
def out (r : State) := (min r.1 r.2)
theorem track (xs : List Panel) (r : State) :
    xs.foldl step (Prod.swap r) = Prod.swap (xs.foldl D.truth r) := by
  induction xs generalizing r with
  | nil => rfl
  | cons w xs ih =>
    have h : step (Prod.swap r) w = Prod.swap (D.truth r w) := by
      simp [step, D.truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem result (xs : List Panel) :
    out (xs.foldl step (0,0)) = D.readout (xs.foldl D.truth (0,0)) := by
  change out (xs.foldl step (Prod.swap (0,0))) = _
  rw [track]
  simp [out, D.readout, Nat.min_comm]
#print axioms result
end ND

namespace NP
def step (r : State) (w : Panel) : State := ((max (min r.2 w.a) (min r.1 w.d)), (max (min r.2 w.c) (min r.1 w.b)))
def out (r : State) := (max r.1 r.2)
theorem track (xs : List Panel) (r : State) :
    xs.foldl step (id r) = id (xs.foldl P.truth r) := by
  induction xs generalizing r with
  | nil => rfl
  | cons w xs ih =>
    have h : step (id r) w = id (P.truth r w) := by
      simp [step, P.truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem result (xs : List Panel) (cap : Nat) :
    out (xs.foldl step (cap,cap)) = P.readout (xs.foldl P.truth (cap,cap)) := by
  change out (xs.foldl step (id (cap,cap))) = _
  rw [track]
  simp [out, P.readout]
#print axioms result
end NP

namespace NQ
def step (r : State) (w : Panel) : State := ((min (Nat.add r.2 w.b) (Nat.add r.1 w.c)), (min (Nat.add r.2 w.a) (Nat.add r.1 w.d)))
def out (r : State) := (min r.1 r.2)
theorem track (xs : List Panel) (r : State) :
    xs.foldl step (id r) = id (xs.foldl Q.truth r) := by
  induction xs generalizing r with
  | nil => rfl
  | cons w xs ih =>
    have h : step (id r) w = id (Q.truth r w) := by
      simp [step, Q.truth, Nat.min_comm, Nat.add_comm]
    simp only [List.foldl_cons, h, ih]
theorem result (xs : List Panel) :
    out (xs.foldl step (0,0)) = Q.readout (xs.foldl Q.truth (0,0)) := by
  change out (xs.foldl step (id (0,0))) = _
  rw [track]
  simp [out, Q.readout]
#print axioms result
end NQ

namespace NY
def step (r : State) (w : Panel) : State := ((min (max r.2 w.c) (max r.1 w.b)), (min (max r.2 w.a) (max r.1 w.d)))
def out (r : State) := r.2
theorem track (xs : List Panel) (r : State) :
    xs.foldl step (id r) = id (xs.foldl Y.truth r) := by
  induction xs generalizing r with
  | nil => rfl
  | cons w xs ih =>
    have h : step (id r) w = id (Y.truth r w) := by
      simp [step, Y.truth, Nat.min_comm, Nat.max_comm]
    simp only [List.foldl_cons, h, ih]
theorem result (xs : List Panel) (cap : Nat) :
    out (xs.foldl step (0,cap)) = Y.readout (xs.foldl Y.truth (0,cap)) := by
  change out (xs.foldl step (id (0,cap))) = _
  rw [track]
  simp [out, Y.readout]
#print axioms result
end NY

theorem fromAnswers (ws : List Panel) (d : Nat) (hw : bounded ws d) :
    ND.out (ws.foldl ND.step (0,0)) = solve ws d [] := by
  rw [ND.result, universal ws d hw]
  rfl
#print axioms fromAnswers
end Anonymous
