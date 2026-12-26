import Procedures
set_option maxRecDepth 1600
set_option maxHeartbeats 3000000

namespace Weighted
open Synthesis

structure Panel where
  a : Nat
  b : Nat
  c : Nat
  d : Nat

def relax (p : Pair) (w : Panel) : Pair :=
  (min (max p.1 w.a) (max p.2 w.c), min (max p.1 w.b) (max p.2 w.d))
def best (ws : List Panel) : Nat :=
  let p := ws.foldl relax (0,0)
  min p.1 p.2

def pack (a b c d : Bool) : Sym :=
  ⟨a.toNat + b.toNat*2 + c.toNat*4 + d.toNat*8, by
    cases a <;> cases b <;> cases c <;> cases d <;> decide⟩
def paint (f : Nat → Bool) (w : Panel) := pack (f w.a) (f w.b) (f w.c) (f w.d)
def alive (p : Pair) := (decide (0 < p.1), decide (0 < p.2))
theorem bits (a b c d : Bool) (p : Pair) :
    alive (step p (pack a b c d)) =
    ((a && decide (0 < p.1)) || (c && decide (0 < p.2)),
     (b && decide (0 < p.1)) || (d && decide (0 < p.2))) := by
  unfold pack
  apply Prod.ext <;> apply Bool.eq_iff_iff.mpr <;>
    cases a <;> cases b <;> cases c <;> cases d <;>
    simp (config := {decide := true}) [alive,step,pick] <;>
    (constructor <;> intro _ <;> omega)

def Below (k : Nat) (p : Pair) := (decide (p.1 < k),decide (p.2 < k))
theorem square (k : Nat) (f : Nat → Bool) (p q : Pair) (w : Panel)
    (h : alive p = Below k q)
    (e : ∀ x ∈ [w.a,w.b,w.c,w.d], f x = decide (x < k)) :
    alive (step p (paint f w)) = Below k (relax q w) := by
  have l := congrArg Prod.fst h
  have r := congrArg Prod.snd h
  simp only [alive,Below] at l r
  unfold paint
  rw [bits,e w.a (by simp),e w.b (by simp),e w.c (by simp),e w.d (by simp)]
  apply Prod.ext <;> apply Bool.eq_iff_iff.mpr <;>
    simp [l,r,Below] <;> simp [relax] <;>
    (constructor <;> intro _ <;> omega)

def oracle (f : Nat → Bool) (ws : List Panel) : Bool :=
  decide (AnyQ.output (run AnyQ.transition 0 (ws.map (paint f))) = 1)

theorem fold_square (k : Nat) (f : Nat → Bool) (p q : Pair) (ws : List Panel)
    (h : alive p = Below k q)
    (e : ∀ w ∈ ws, ∀ x ∈ [w.a,w.b,w.c,w.d], f x = decide (x < k)) :
    alive ((ws.map (paint f)).foldl step p) = Below k (ws.foldl relax q) := by
  induction ws generalizing p q with
  | nil => exact h
  | cons w t ih =>
    exact ih _ _ (square k f p q w h (e w (by simp))) (fun a ha => e a (by simp [ha]))

theorem oracle_correct (ws : List Panel) (k : Nat) (f : Nat → Bool) (hk : k > 0)
    (e : ∀ w ∈ ws, ∀ x ∈ [w.a,w.b,w.c,w.d], f x = decide (x < k)) :
    oracle f ws = decide (best ws < k) := by
  have h := fold_square k f (1,1) (0,0) ws (by simp [alive,Below,hk]) e
  have l := congrArg Prod.fst h
  have r := congrArg Prod.snd h
  simp only [alive,Below] at l r
  apply Bool.eq_iff_iff.mpr
  simp only [oracle,decide_eq_true_eq,AnyQ.correct,AnyQ.claim]
  simp only [best]
  rw [Bool.eq_iff_iff] at l r
  simp only [decide_eq_true_eq] at l r
  constructor <;> intro _ <;> omega
-- The first row corresponds to reading (cost bit, prior reply) in
-- lexicographic order, with none standing for unfilled positions.
def trans (s : Nat) (b : Bool) (h : Option Bool) : Nat :=
  match s,b,h with
  | 0, false, some false => 1
  | 0, false, some true => 0
  | 0, false, none => 1
  | 0, true, some false => 0
  | 0, true, some true => 2
  | 0, true, none => 2
  | 1, _, _ => 1
  | _, _, _ => 2

def paintBit : Nat → Nat → List Bool → Nat → Bool
  | 0, _, _, s => decide (s = 1)
  | n+1,x,h,s =>
    let b := decide (x ≥ 2^n)
    paintBit n (if b then x - 2^n else x) h.tail (trans s b h.head?)

theorem sinks (n x : Nat) (h : List Bool) :
    paintBit n x h 1 = true ∧ paintBit n x h 2 = false := by
  induction n generalizing x h with
  | zero => simp [paintBit]
  | succ n ih =>
    simp only [paintBit, trans]
    exact ih _ _

def base (k : Nat) : List Bool → Nat
  | [] => 0
  | b::t => base k t + (if b then 0 else 2^(t.length+k))

theorem base_add (k : Nat) (h : List Bool) (r : Bool) :
    base k (h ++ [r]) = base (k+1) h + (if r then 0 else 2^k) := by
  induction h with
  | nil => simp [base]
  | cons a t ih =>
    simp only [List.cons_append,base,ih,List.length_append,List.length_cons,List.length_nil]
    rw [show t.length + (0+1) + k = t.length + (k+1) by omega]
    omega

theorem bound (n : Nat) (h : List Bool) :
    base (n+1) h + 2^n < 2^(h.length+(n+1)) := by
  induction h with
  | nil =>
    simp only [base,List.length_nil,Nat.zero_add,Nat.pow_succ]
    have : 0 < 2^n := Nat.two_pow_pos _
    omega
  | cons b t ih =>
    simp only [base,List.length_cons]
    rw [show t.length+1+(n+1)=t.length+(n+1)+1 by omega,Nat.pow_succ]
    split <;> omega

theorem cutFound (h : List Bool) (n x : Nat) (hx : x < 2^(h.length+(n+1))) :
    paintBit (h.length+(n+1)) x h 0 = decide (x < base (n+1) h + 2^n) := by
  induction h generalizing x with
  | nil =>
    simp only [List.length_nil,Nat.zero_add,base,paintBit,List.head?_nil,List.tail_nil]
    by_cases a : x ≥ 2^n
    · simp [a,trans,(sinks _ _ _).2, Nat.not_lt_of_ge a]
    · have b : x < 2^n := by omega
      simp [a,trans,(sinks _ _ _).1,b]
  | cons r t ih =>
    simp only [List.length_cons] at hx ⊢
    rw [show t.length+1+(n+1)=t.length+(n+1)+1 by omega] at hx ⊢
    rw [Nat.pow_succ] at hx
    have hh := bound n t
    rw [paintBit]
    simp only [List.head?_cons,List.tail_cons,base]
    by_cases a : x ≥ 2^(t.length+(n+1))
    · rw [decide_eq_true a]
      cases r
      · simp only [trans, Bool.false_eq_true, if_false, if_true]
        rw [ih _ (by omega)]
        apply Bool.eq_iff_iff.mpr
        simp only [decide_eq_true_eq]
        omega
      · simp only [trans,if_true,(sinks _ _ _).2]
        simp [show ¬ x < base (n+1) t + 2^n by omega]
    · rw [decide_eq_false a]
      cases r
      · simp only [trans,Bool.false_eq_true,if_false,(sinks _ _ _).1]
        symm; apply decide_eq_true
        exact Nat.lt_of_lt_of_le (Nat.lt_of_not_ge a) (Nat.le_trans (Nat.le_add_left _ _) (Nat.le_add_right _ _))
      · simp only [trans, Bool.false_eq_true, if_false, if_true,Nat.add_zero]
        exact ih x (by omega)

def bounded (ws : List Panel) (d : Nat) := ∀ w ∈ ws, ∀ x ∈ [w.a,w.b,w.c,w.d], x < 2^d
def predict (ws : List Panel) (h : List Bool) (n : Nat) :=
  oracle (fun x => paintBit (h.length+(n+1)) x h 0) ws
theorem report (ws : List Panel) (h : List Bool) (n : Nat)
    (hw : bounded ws (h.length+(n+1))) :
    predict ws h n = decide (best ws < base (n+1) h + 2^n) := by
  have : 0 < 2^n := Nat.two_pow_pos _
  exact oracle_correct ws _ _ (by omega) (fun w mem x hx => cutFound h n x (hw w mem x hx))

def solve (ws : List Panel) : Nat → List Bool → Nat
  | 0,h => base 0 h
  | n+1,h => solve ws n (h ++ [predict ws h n])

theorem solve_correct (ws : List Panel) (d : Nat) (h : List Bool)
    (hw : bounded ws (h.length+d))
    (lo : base d h ≤ best ws) (hi : best ws < base d h + 2^d) :
    solve ws d h = best ws := by
  induction d generalizing h with
  | zero => simp only [solve]; rw [Nat.pow_zero] at hi; omega
  | succ n ih =>
    rw [solve,report ws h n hw]
    rw [Nat.pow_succ] at hi
    apply ih
    · simpa [Nat.add_assoc, Nat.add_comm,Nat.add_left_comm] using hw
    · rw [base_add]; simp only [decide_eq_true_eq];split <;> omega
    · rw [base_add]; simp only [decide_eq_true_eq];split <;> omega

theorem upper (ws : List Panel) (d : Nat) (hw : bounded ws d)
    (p : Pair) (l : p.1 < 2^d) (r : p.2 < 2^d) :
    (ws.foldl relax p).1 < 2^d ∧ (ws.foldl relax p).2 < 2^d := by
  induction ws generalizing p with
  | nil => exact ⟨l,r⟩
  | cons w t ih =>
    have a := hw w (by simp) w.a (by simp)
    have b := hw w (by simp) w.b (by simp)
    have c := hw w (by simp) w.c (by simp)
    have e := hw w (by simp) w.d (by simp)
    exact ih (fun u hu => hw u (by simp [hu])) (relax p w) (by simp only [relax];omega) (by simp only [relax];omega)

theorem universal (ws : List Panel) (d : Nat) (hw : bounded ws d) :
    solve ws d [] = best ws := by
  apply solve_correct
  · simpa using hw
  · simp [base]
  · have a := upper ws d hw (0,0) (Nat.two_pow_pos _) (Nat.two_pow_pos _)
    simp only [best,base]
    omega

#print axioms cutFound
#print axioms report
#print axioms universal
end Weighted
