import Std

/- The five-state recovery controller. A forecast reports (now, next, following).
   wait counts the number of forced clean packets still to come. -/
namespace Recovery
set_option autoImplicit false

structure Packet where
  x : Bool
  y : Bool
  z : Bool
deriving DecidableEq

inductive Memory where
  | pair (a b : Bool)
  | recover
deriving DecidableEq
open Memory

def output : Memory → Packet → Bool
  | pair a _, _ => a
  | recover, z => z.x

def step : Memory → Packet → Memory
  | pair a b, p => if a = p.x ∧ b = p.y then pair p.y p.z else if a = p.x then recover else pair b b
  | recover, p => pair p.y p.z

def Inv (d : Nat) (a b : Bool) : Memory → Prop
  | pair u v => u = a ∧ (d = 2 ∨ v = b)
  | recover => 0 < d

def update (d : Nat) (fault : Bool) := if fault then 2 else d-1

theorem oneStep (d : Nat) (a b c : Bool) (m : Memory) (p : Packet)
    (fault : Bool) (bound : d ≤ 2) (valid : Inv d a b m)
    (allowed : fault = true → d = 0) (honest : fault = false → p = ⟨a,b,c⟩) :
    output m p = a ∧ Inv (update d fault) b c (step m p) := by
  cases fault with
  | false =>
    rw [honest rfl]
    cases m with
    | recover => simp [output, step, Inv]
    | pair u v =>
      simp only [Inv] at valid
      rcases valid with ⟨rfl,h⟩
      by_cases e : v = b
      · simp [step, output, Inv, e]
      · have : d = 2 := h.resolve_right e
        simp [step, output, Inv, e, update, this]
  | true =>
    have e := allowed rfl
    subst d
    cases m with
    | recover => simp [Inv] at valid
    | pair u v =>
      simp [Inv] at valid
      rcases valid with ⟨rfl,rfl⟩
      constructor
      · rfl
      · simp only [step]
        split
        · rename_i h
          simp [Inv,update,h.2]
        · split <;> simp [Inv,update]

def trajectory (init : Memory) (wire : Nat → Packet) : Nat → Memory
  | 0 => init
  | n+1 => step (trajectory init wire n) (wire n)

def cooldown (fault : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 => update (cooldown fault n) (fault n)

/-- No time limit, no explicit fault notification and no access to the countdown. -/
theorem forever (y : Nat → Bool) (wire : Nat → Packet) (fault : Nat → Bool)
    (spacing : ∀ n, fault n = true → cooldown fault n = 0)
    (truth : ∀ n, fault n = false → wire n = ⟨y n,y (n+1),y (n+2)⟩)
    (n : Nat) : output (trajectory (pair (y 0) (y 1)) wire n) (wire n) = y n := by
  let init := pair (y 0) (y 1)
  have h (i : Nat) : cooldown fault i ≤ 2 ∧
      Inv (cooldown fault i) (y i) (y (i+1)) (trajectory init wire i) := by
    induction i with
    | zero => simp [init,cooldown,trajectory,Inv]
    | succ i ih =>
      have s := oneStep _ _ _ (y (i+2)) _ _ _ ih.1 ih.2 (spacing i) (truth i)
      constructor
      · rw [cooldown,update]
        have := ih.1
        split <;> omega
      · exact s.2
  exact (oneStep _ _ _ (y (n+2)) _ _ _ (h n).1 (h n).2 (spacing n) (truth n)).1

/- Local lower bound. Fix the raw input to zero starting at the cut.
   All eight triples (a,b,c) are possible after clean histories.
   cleanMem may depend on the whole history. Pick one such state per triple.
   The assumptions only ask for single-fault correctness over three ticks. -/

theorem fourFull : ∀ a b c d x : Fin 4,
    a ≠ b → a ≠ c → a ≠ d → b ≠ c → b ≠ d → c ≠ d →
    x = a ∨ x = b ∨ x = c ∨ x = d := by decide

theorem fourImpossible (enc : Bool → Bool → Bool → Fin 4)
    (out : Fin 4 → Packet → Bool) (next : Fin 4 → Packet → Fin 4)
    (now : ∀ a b c z, out (enc a b c) z = a)
    (early : ∀ a b c z, out (next (enc a b c) z) ⟨b,c,false⟩ = b)
    (late : ∀ a b c z, out (next (enc a b c) ⟨a,b,c⟩) z = b)
    (third : ∀ a b c z,
      out (next (next (enc a b c) z) ⟨b,c,false⟩) ⟨c,false,false⟩ = c) : False := by
  have recoverPair {a b c u v w : Bool} (e : enc a b c = enc u v w) : a = u ∧ b = v := by
    constructor
    · simpa only [e, now] using (now a b c ⟨false,false,false⟩).symm
    · rw [← late a b c ⟨v,w,false⟩, e, early]
  have full (s : Fin 4) : ∃ a b, s = enc a b false := by
    have f := fourFull (enc false false false) (enc false true false)
      (enc true false false) (enc true true false) s
    have g := f (fun e => by have := recoverPair e; simp at this)
      (fun e => by have := recoverPair e; simp at this)
      (fun e => by have := recoverPair e; simp at this)
      (fun e => by have := recoverPair e; simp at this)
      (fun e => by have := recoverPair e; simp at this)
      (fun e => by have := recoverPair e; simp at this)
    rcases g with h|h|h|h
    · exact ⟨_,_,h⟩
    · exact ⟨_,_,h⟩
    · exact ⟨_,_,h⟩
    · exact ⟨_,_,h⟩
  have insensitive (s : Fin 4) (z w : Packet) : out s z = out s w := by
    obtain ⟨a,b,rfl⟩ := full s
    rw [now,now]
  have same (a b c : Bool) : enc a b c = enc a b false := by
    obtain ⟨u,v,e⟩ := full (enc a b c)
    obtain ⟨rfl,rfl⟩ := recoverPair e
    exact e
  let z : Packet := ⟨false,false,false⟩
  obtain ⟨u,v,h⟩ := full (next (enc false false false) z)
  have bad (c : Bool) : v = c := by
    have a := third false false c z
    rw [same false false c,h,insensitive _ _ ⟨v,false,false⟩,early] at a
    exact a
  have := (bad false).symm.trans (bad true)
  contradiction

-- FREEZE START
-- All forty entries from the lifted model in (now, next, following) order.
theorem frozenTable :
    (pair false false) = pair false false ∧
    (output (pair false false) ⟨false,false,false⟩, step (pair false false) ⟨false,false,false⟩) = (false, (pair false false)) ∧
    (output (pair false false) ⟨true,false,false⟩, step (pair false false) ⟨true,false,false⟩) = (false, (pair false false)) ∧
    (output (pair false false) ⟨false,true,false⟩, step (pair false false) ⟨false,true,false⟩) = (false, recover) ∧
    (output (pair false false) ⟨true,true,false⟩, step (pair false false) ⟨true,true,false⟩) = (false, (pair false false)) ∧
    (output (pair false false) ⟨false,false,true⟩, step (pair false false) ⟨false,false,true⟩) = (false, (pair false true)) ∧
    (output (pair false false) ⟨true,false,true⟩, step (pair false false) ⟨true,false,true⟩) = (false, (pair false false)) ∧
    (output (pair false false) ⟨false,true,true⟩, step (pair false false) ⟨false,true,true⟩) = (false, recover) ∧
    (output (pair false false) ⟨true,true,true⟩, step (pair false false) ⟨true,true,true⟩) = (false, (pair false false)) ∧
    (output (pair false true) ⟨false,false,false⟩, step (pair false true) ⟨false,false,false⟩) = (false, recover) ∧
    (output (pair false true) ⟨true,false,false⟩, step (pair false true) ⟨true,false,false⟩) = (false, (pair true true)) ∧
    (output (pair false true) ⟨false,true,false⟩, step (pair false true) ⟨false,true,false⟩) = (false, (pair true false)) ∧
    (output (pair false true) ⟨true,true,false⟩, step (pair false true) ⟨true,true,false⟩) = (false, (pair true true)) ∧
    (output (pair false true) ⟨false,false,true⟩, step (pair false true) ⟨false,false,true⟩) = (false, recover) ∧
    (output (pair false true) ⟨true,false,true⟩, step (pair false true) ⟨true,false,true⟩) = (false, (pair true true)) ∧
    (output (pair false true) ⟨false,true,true⟩, step (pair false true) ⟨false,true,true⟩) = (false, (pair true true)) ∧
    (output (pair false true) ⟨true,true,true⟩, step (pair false true) ⟨true,true,true⟩) = (false, (pair true true)) ∧
    (output (pair true true) ⟨false,false,false⟩, step (pair true true) ⟨false,false,false⟩) = (true, (pair true true)) ∧
    (output (pair true true) ⟨true,false,false⟩, step (pair true true) ⟨true,false,false⟩) = (true, recover) ∧
    (output (pair true true) ⟨false,true,false⟩, step (pair true true) ⟨false,true,false⟩) = (true, (pair true true)) ∧
    (output (pair true true) ⟨true,true,false⟩, step (pair true true) ⟨true,true,false⟩) = (true, (pair true false)) ∧
    (output (pair true true) ⟨false,false,true⟩, step (pair true true) ⟨false,false,true⟩) = (true, (pair true true)) ∧
    (output (pair true true) ⟨true,false,true⟩, step (pair true true) ⟨true,false,true⟩) = (true, recover) ∧
    (output (pair true true) ⟨false,true,true⟩, step (pair true true) ⟨false,true,true⟩) = (true, (pair true true)) ∧
    (output (pair true true) ⟨true,true,true⟩, step (pair true true) ⟨true,true,true⟩) = (true, (pair true true)) ∧
    (output (pair true false) ⟨false,false,false⟩, step (pair true false) ⟨false,false,false⟩) = (true, (pair false false)) ∧
    (output (pair true false) ⟨true,false,false⟩, step (pair true false) ⟨true,false,false⟩) = (true, (pair false false)) ∧
    (output (pair true false) ⟨false,true,false⟩, step (pair true false) ⟨false,true,false⟩) = (true, (pair false false)) ∧
    (output (pair true false) ⟨true,true,false⟩, step (pair true false) ⟨true,true,false⟩) = (true, recover) ∧
    (output (pair true false) ⟨false,false,true⟩, step (pair true false) ⟨false,false,true⟩) = (true, (pair false false)) ∧
    (output (pair true false) ⟨true,false,true⟩, step (pair true false) ⟨true,false,true⟩) = (true, (pair false true)) ∧
    (output (pair true false) ⟨false,true,true⟩, step (pair true false) ⟨false,true,true⟩) = (true, (pair false false)) ∧
    (output (pair true false) ⟨true,true,true⟩, step (pair true false) ⟨true,true,true⟩) = (true, recover) ∧
    (output recover ⟨false,false,false⟩, step recover ⟨false,false,false⟩) = (false, (pair false false)) ∧
    (output recover ⟨true,false,false⟩, step recover ⟨true,false,false⟩) = (true, (pair false false)) ∧
    (output recover ⟨false,true,false⟩, step recover ⟨false,true,false⟩) = (false, (pair true false)) ∧
    (output recover ⟨true,true,false⟩, step recover ⟨true,true,false⟩) = (true, (pair true false)) ∧
    (output recover ⟨false,false,true⟩, step recover ⟨false,false,true⟩) = (false, (pair false true)) ∧
    (output recover ⟨true,false,true⟩, step recover ⟨true,false,true⟩) = (true, (pair false true)) ∧
    (output recover ⟨false,true,true⟩, step recover ⟨false,true,true⟩) = (false, (pair true true)) ∧
    (output recover ⟨true,true,true⟩, step recover ⟨true,true,true⟩) = (true, (pair true true)) ∧
    True := by repeat' first | apply And.intro | rfl | exact True.intro
#print axioms frozenTable
-- FREEZE END
#print axioms forever
#print axioms fourImpossible
end Recovery
