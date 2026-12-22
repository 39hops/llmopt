import ModAddWidthBridge

/- Independent correction to the skip minimum in Proposition 3.2. -/
namespace SkipOne
open ModAddWidthBridge
private lemma sum_fin_one {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]
def v (x y z : ℤ) (i : ZMod 3) : ℤ :=
  match i.val with | 0 => x | 1 => y | _ => z

def T (c a : ZMod 3) : ℤ :=
  match c.val with | 0 => v 5 2 1 a | 1 => v 4 4 (-3) a | _ => v 2 5 5 a

def net : SkipModAddNet ℤ 3 1 where
  U a _ := v (-5) (-4) 5 a
  V a _ := v (-5) (-4) 5 a
  w c _ := v 4 5 (-5) c
  A := T
  B := T

theorem solves : net.IsStrictSolution := by
  unfold SkipModAddNet.IsStrictSolution SkipModAddNet.score
  simp only [sum_fin_one]
  decide

variable (R : Type*) [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]

def lifted : SkipModAddNet R 3 1 where
  U a i := ↑(net.U a i)
  V a i := ↑(net.V a i)
  w c i := ↑(net.w c i)
  A c a := ↑(net.A c a)
  B c a := ↑(net.B c a)

theorem score_lift (c a b : ZMod 3) :
    (lifted R).score c a b = ↑(net.score c a b) := by
  simp only [SkipModAddNet.score, sum_fin_one, lifted, ModAddMinWidth.relu,
    Int.cast_add, Int.cast_mul, Int.cast_max, Int.cast_zero]

theorem lifted_solves : (lifted R).IsStrictSolution := by
  intro a b c ne
  rw [score_lift, score_lift, Int.cast_lt]
  exact solves a b c ne

theorem minimum : IsLeast {d : ℕ | ∃ N : SkipModAddNet R 3 d, N.IsStrictSolution} 1 := by
  refine ⟨⟨lifted R, lifted_solves R⟩, ?_⟩
  intro d hd
  change ∃ N : SkipModAddNet R 3 d, N.IsStrictSolution at hd
  by_cases h : d = 0
  · subst d
    exact False.elim (not_exists_skip_width_zero (R := R) 3 (by decide) hd)
  · omega

end SkipOne
#print axioms SkipOne.minimum
#print axioms ModAddMinWidth.min_width_modular_addition_real_eq_three
