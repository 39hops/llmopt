import RealWidth

/-!
Exact bias-free results over Mathlib real numbers. The upper bound is
constructive even for a shared table. The independent width-three exclusion
at modulus four is investigated separately by a finite SMT reduction.
-/
namespace BiasFree
open RealWidth

def Possible (p d : ℕ) : Prop :=
  ∃ U V W : Fin p → Fin d → ℝ, wins U V W (fun _ => 0)

def Shared (p d : ℕ) : Prop :=
  ∃ E W : Fin p → Fin d → ℝ, wins E E W (fun _ => 0)

theorem independent {p d : ℕ} (h : Shared p d) : Possible p d := by
  obtain ⟨E,W,s⟩ := h
  exact ⟨E,E,W,s⟩

theorem lower {p d : ℕ} (hp : 3 ≤ p) (h : Possible p d) : 3 ≤ d := by
  obtain ⟨U,V,W,s⟩ := h
  exact (RealWidth.spectrum p d hp).mp ⟨U,V,W,_,s⟩

noncomputable section
variable {p d : ℕ}
def liftE (E : Fin p → Fin d → ℝ) (h : Fin d → ℝ) (a : Fin p) : Fin (d+1) → ℝ :=
  Fin.cases (1/2) (fun i => E a i + h i / 2)

def liftW (W : Fin p → Fin d → ℝ) (β : Fin p → ℝ) (c : Fin p) : Fin (d+1) → ℝ :=
  Fin.cases (β c) (W c)

theorem convert_score (E W : Fin p → Fin d → ℝ) (h : Fin d → ℝ) (β : Fin p → ℝ)
    (a b c : Fin p) :
    score (liftE E h) (liftE E h) (liftW W β) (fun _ => 0) a b c =
      score (fun x i => E x i + h i) E W β a b c := by
  unfold score
  simp only [List.finRange_succ (n:=d),List.map_cons,List.map_map,
    List.sum_cons, liftE,liftW,Fin.cases_zero,add_halves,
    max_eq_right (zero_le_one : (0:ℝ) ≤ 1),mul_one,zero_add]
  congr 2
  apply List.map_congr_left
  intro i _
  simp only [Function.comp_apply,Fin.cases_succ]
  rw [add_add_add_comm,add_halves,add_right_comm]

theorem four (p : ℕ) (hp : 3 ≤ p) : Shared p 4 := by
  obtain ⟨E,W,h,β,s⟩ := (RealWidth.shared_spectrum p 3 hp).mpr (le_refl _)
  refine ⟨liftE E h,liftW W β,?_⟩
  intro a b c ne
  rw [convert_score,convert_score]
  exact s a b c ne
end

def vec (x y z : ℤ) (i : Fin 3) : ℤ :=
  if i.val = 0 then x else if i.val = 1 then y else z

def embed (a : Fin 3) : Fin 3 → ℤ :=
  if a.val = 0 then vec 2 0 2 else if a.val = 1 then vec (-3) 2 (-1) else vec 3 3 4

def readout (c : Fin 3) : Fin 3 → ℤ :=
  if c.val = 0 then vec (-41) (-17) 42 else if c.val = 1 then vec (-17) (-1) 14 else vec 0 0 0

def logit (a b c : Fin 3) : ℤ :=
  ((List.finRange 3).map fun i => readout c i * max 0 (embed a i + embed b i)).sum

set_option maxHeartbeats 800000 in
theorem margin : ∀ a b c : Fin 3, c ≠ a+b → logit a b c + 4 ≤ logit a b (a+b) := by
  decide

theorem cast_score (a b c : Fin 3) :
    score (fun x i => ↑(embed x i)) (fun x i => ↑(embed x i)) (fun x i => ↑(readout x i))
      (fun _ => 0) a b c = (logit a b c : ℝ) := by
  suffices H : ∀ l : List (Fin 3),
      (l.map fun i => (readout c i : ℝ) * max 0 ((embed a i : ℝ) + embed b i)).sum =
      (((l.map fun i => readout c i * max 0 (embed a i + embed b i)).sum : ℤ) : ℝ) by
    simpa only [score,logit,zero_add] using H (List.finRange 3)
  intro l
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons,List.sum_cons,Int.cast_add,Int.cast_max,Int.cast_zero,Int.cast_mul,ih]

theorem three : Shared 3 3 := by
  refine ⟨(fun a i => ↑(embed a i)),(fun c i => ↑(readout c i)),?_⟩
  intro a b c ne
  rw [cast_score,cast_score,Int.cast_lt]
  have h := margin a b c ne
  omega

theorem exact_three : Possible 3 3 ∧ ∀ d, Possible 3 d → 3 ≤ d :=
  ⟨independent three,fun _ => lower (le_refl _)⟩
end BiasFree

#print BiasFree.Possible
#print BiasFree.Shared
#print axioms BiasFree.lower
#print axioms BiasFree.four
#print axioms BiasFree.margin
#print axioms BiasFree.exact_three
