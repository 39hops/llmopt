import AB12_Universal

/-!
A finite-vector interface to the standalone theorem.
Both lookup tables and every readout vector have exactly d components.
The bias is the initial value of the dot-product accumulator.
-/
namespace FiniteWidth
open Std Lean.Grind Universal
variable {p d : Nat} {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R] [DecidableLE R]

structure Params (p d : Nat) (R : Type) where
  U : Fin p → Fin d → R
  V : Fin p → Fin d → R
  W : Fin p → Fin d → R
  β : Fin p → R

def Params.score (P : Params p d R) (a b c : Fin p) :=
  (List.finRange d).foldl (fun s i =>
    s + P.W c i * (if 0 ≤ P.U a i + P.V b i then P.U a i + P.V b i else 0)) (P.β c)

def Params.wins (P : Params p d R) :=
  ∀ a b c : Fin p, c ≠ a+b → P.score a b (a+b) > P.score a b c

def Params.extend (P : Params p d R) : Model p R where
  u i a := if h : i < d then P.U a ⟨i,h⟩ else 0
  v i b := if h : i < d then P.V b ⟨i,h⟩ else 0
  w c i := if h : i < d then P.W c ⟨i,h⟩ else 0
  h _ := 0
  bias := P.β

def takeUnits (M : Model p R) (d : Nat) : Params p d R where
  U a i := M.u i.val a + M.h i.val
  V b i := M.v i.val b
  W c i := M.w c i.val
  β := M.bias

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem score_take (M : Model p R) (a b c : Fin p) (n : Nat) :
    (takeUnits M n).score a b c = M.logit a b c n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (takeUnits M (n+1)).score a b c = M.logit a b c n + M.contribution a b c n
    rw [← ih]
    unfold Params.score
    rw [List.finRange_succ_last,List.foldl_append,List.foldl_map]
    simp only [List.foldl_cons,List.foldl_nil,takeUnits,Fin.val_castSucc,Fin.val_last,
      Model.contribution,relu]
    simp only [show M.u n a + M.h n + M.v n b = M.u n a + M.v n b + M.h n by grind]
    rfl

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] [DecidableLE R] [LE R] in
theorem roundtrip (P : Params p d R) : takeUnits P.extend d = P := by
  cases P
  simp [takeUnits,Params.extend,Semiring.add_zero]

def pad (M : Model p R) : Model p R :=
  { M with w := fun c i => if i < 3 then M.w c i else 0 }

omit [OrderedRing R] [IsLinearOrder R] [LawfulOrderLT R] [LT R] in
theorem score_pad (M : Model p R) (a b c : Fin p) (n : Nat) (h : 3 ≤ n) :
    (pad M).logit a b c n = M.logit a b c 3 := by
  induction n with
  | zero => omega
  | succ n ih =>
    by_cases l : n = 2
    · subst n; rfl
    rw [Model.logit,ih (by omega)]
    simp [Model.contribution,pad,show ¬ n < 3 by omega,Semiring.zero_mul,Semiring.add_zero]

/-- Exact width spectrum for the finite lookup and affine readout model. -/
theorem spectrum (p d : Nat) (hp : 3 ≤ p) (R : Type) [CommRing R] [LE R] [LT R]
    [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] [DecidableLE R] :
    (∃ P : Params p d R, P.wins) ↔ 3 ≤ d := by
  constructor
  · rintro ⟨P,w⟩
    apply Model.lower_bound P.extend hp
    intro a b c ne
    rw [← score_take,← score_take,roundtrip]
    exact w a b c (Ne.symm ne)
  · intro h
    obtain ⟨⟨M,ok⟩,_⟩ := universal_width p hp R
    refine ⟨takeUnits (pad M) d,?_⟩
    intro a b c ne
    rw [score_take,score_take,score_pad M _ _ _ d h, score_pad M _ _ _ d h]
    exact ok a b c (Ne.symm ne)
end FiniteWidth

#print FiniteWidth.Params.score
#print FiniteWidth.Params.wins
#check @FiniteWidth.spectrum
#print axioms FiniteWidth.spectrum
