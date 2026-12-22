import BiasFree

/-! A direct four-point obstruction for one shared table and zero output bias. -/
namespace BiasFree
open RealWidth
noncomputable section

private def q (w x y : ℝ) := w * max 0 (x+y)
private theorem opp (w x : ℝ) (h : w ≤ 0) : q w x x ≤ 0 :=
  mul_nonpos_of_nonpos_of_nonneg h (le_max_left _ _)

private theorem hinge (w x y : ℝ) (h : w ≤ 0) :
    q w x x + q w y y ≤ q w x y + q w x y := by
  have t : max 0 (x+y) + max 0 (x+y) ≤ max 0 (x+x) + max 0 (y+y) := by
    have := le_max_right (0:ℝ) (x+x)
    have := le_max_right (0:ℝ) (y+y)
    have := le_max_left (0:ℝ) (x+x)
    have := le_max_left (0:ℝ) (y+y)
    rcases le_total 0 (x+y) with hi|lo
    · rw [max_eq_right hi]; grind
    · rw [max_eq_left lo]; grind
  unfold q
  rw [← mul_add,← mul_add]
  exact mul_le_mul_of_nonpos_left t h

private theorem linear_part (w x y : ℝ) (a : 0 < q w x x) (b : 0 < q w y y) :
    q w x x + q w y y = q w x y + q w x y := by
  have ax : 0 < x+x := by
    by_contra h
    simp [q,max_eq_left (le_of_not_gt h)] at a
  have by' : 0 < y+y := by
    by_contra h
    simp [q,max_eq_left (le_of_not_gt h)] at b
  have xy : 0 ≤ x+y := by grind
  unfold q
  rw [max_eq_right ax.le,max_eq_right by'.le,max_eq_right xy,← mul_add,← mul_add]
  congr 1
  grind

private theorem mid (u v w a b c x y z : ℝ) (hu : u ≤ 0) (hv : v ≤ 0)
    (ha : 0 < q u a a + q v b b + q w c c)
    (hb : 0 < q u x x + q v y y + q w z z) :
    0 < q u a x + q v b y + q w c z := by
  have A := opp u a hu
  have B := opp v b hv
  have X := opp u x hu
  have Y := opp v y hv
  have t := linear_part w c z (by grind) (by grind)
  have p := hinge u a x hu
  have r := hinge v b y hv
  grind

variable {n : ℕ}
private def gap (E W : Fin n → Fin 3 → ℝ) (i j a b : Fin n) :=
  q (W i 0-W j 0) (E a 0) (E b 0) +
  q (W i 1-W j 1) (E a 1) (E b 1) +
  q (W i 2-W j 2) (E a 2) (E b 2)

private theorem identity_gap (E W : Fin n → Fin 3 → ℝ) (i j a b : Fin n) :
    gap E W i j a b =
    score E E W (fun _ => 0) a b i - score E E W (fun _ => 0) a b j := by
  have r : List.finRange 3 = [0,1,2] := by decide
  simp only [gap,q,score,r,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
    zero_add,add_zero,sub_mul]
  grind

private def twoLE (x y z : ℝ) := (x ≤ 0 ∧ y ≤ 0) ∨ (x ≤ 0 ∧ z ≤ 0) ∨ (y ≤ 0 ∧ z ≤ 0)

private theorem obstruction (E W : Fin n → Fin 3 → ℝ) (ok : wins E E W (fun _ => 0))
    (a b i j : Fin n) (l : a+a=i) (r : b+b=i) (m : a+b=j) (ne : i≠j) :
    ¬ twoLE (W i 0-W j 0) (W i 1-W j 1) (W i 2-W j 2) := by
  have ha : 0 < gap E W i j a a := by
    rw [identity_gap,← l]; exact sub_pos.mpr (ok a a j (by grind))
  have hb : 0 < gap E W i j b b := by
    rw [identity_gap,← r]; exact sub_pos.mpr (ok b b j (by grind))
  have hc : gap E W i j a b < 0 := by
    rw [identity_gap,← m]; exact sub_neg.mpr (ok a b i (by grind))
  unfold gap at *
  rintro (⟨p,q'⟩ | ⟨p,q'⟩ | ⟨p,q'⟩)
  · exact (not_lt_of_ge hc.le) (mid _ _ _ _ _ _ _ _ _ p q' ha hb)
  · have h := mid _ _ (W i 1-W j 1) (E a 0) (E a 2) (E a 1)
      (E b 0) (E b 2) (E b 1) p q' (by grind) (by grind)
    grind
  · have h := mid _ _ (W i 0-W j 0) (E a 1) (E a 2) (E a 0)
      (E b 1) (E b 2) (E b 0) p q' (by grind) (by grind)
    grind

/-- Four equally spaced inputs obstruct three shared units. -/
theorem no_three_shared_multiple_four (k : ℕ) (hk : 0 < k) : ¬ Shared (4*k) 3 := by
  rintro ⟨E,W,ok⟩
  let a : Fin (4*k) := ⟨0,by omega⟩
  let b : Fin (4*k) := ⟨k,by omega⟩
  let c : Fin (4*k) := ⟨2*k,by omega⟩
  let d : Fin (4*k) := ⟨3*k,by omega⟩
  have ac : a≠c := by simp [a,c];omega
  have r : c+c=a := by
    apply Fin.ext
    change (2*k+2*k) % (4*k) = 0
    rw [show 2*k+2*k=4*k by omega,Nat.mod_self]
  have s : d+d=c := by
    apply Fin.ext
    change (3*k+3*k) % (4*k) = 2*k
    rw [show 3*k+3*k=2*k+4*k by omega,Nat.add_mod_right,Nat.mod_eq_of_lt (by omega)]
  have t : b+d=a := by
    apply Fin.ext
    change (k+3*k) % (4*k) = 0
    rw [show k+3*k=4*k by omega,Nat.mod_self]
  have u := obstruction E W ok a c a c (by apply Fin.ext;change (0+0)%(4*k)=0;simp) r
    (by apply Fin.ext;change (0+2*k)%(4*k)=2*k;rw [Nat.zero_add,Nat.mod_eq_of_lt (by omega)]) ac
  have v := obstruction E W ok b d c a
    (by apply Fin.ext;change (k+k)%(4*k)=2*k;rw [Nat.mod_eq_of_lt (by omega)];omega) s t (Ne.symm ac)
  unfold twoLE at *
  grind

end
end BiasFree
#print axioms BiasFree.no_three_shared_multiple_four

namespace BiasFree

theorem exact_shared_multiple_four (k : ℕ) (hk : 0 < k) :
    Shared (4*k) 4 ∧ ∀ d, Shared (4*k) d → 4 ≤ d := by
  refine ⟨four _ (by omega),?_⟩
  intro d h
  have lo := lower (by omega : 3 ≤ 4*k) (independent h)
  by_cases e : d = 3
  · subst d
    exact False.elim (no_three_shared_multiple_four k hk h)
  · omega

theorem restrict_mod {k p d : ℕ} (hk : 0 < k) (h : Possible (k*p) d) : Possible p d := by
  obtain ⟨U,V,W,s⟩ := h
  let f := @Universal.embed p k hk
  refine ⟨U ∘ f,V ∘ f,W ∘ f,?_⟩
  intro a b c ne
  have neq : f c ≠ f a + f b := by
    rw [show f a + f b = f (a+b) from (Universal.embed_add hk a b).symm]
    exact fun e => ne (Universal.embed_inj hk e)
  have z := s (f a) (f b) (f c) neq
  rw [show f a + f b = f (a+b) from (Universal.embed_add hk a b).symm] at z
  exact z

/-- This implication isolates the sole external SMT obligation explicitly. -/
theorem independent_if_mod_four (obstruction4 : ¬ Possible 4 3) (k : ℕ) (hk : 0 < k) :
    Possible (4*k) 4 ∧ ∀ d, Possible (4*k) d → 4 ≤ d := by
  refine ⟨independent (four _ (by omega)),?_⟩
  intro d h
  have lo := lower (by omega : 3 ≤ 4*k) h
  by_cases e : d = 3
  · subst d
    rw [Nat.mul_comm] at h
    exact False.elim (obstruction4 (restrict_mod hk h))
  · omega

end BiasFree
#check BiasFree.exact_shared_multiple_four
#check BiasFree.independent_if_mod_four
#print axioms BiasFree.exact_shared_multiple_four
#print axioms BiasFree.independent_if_mod_four
