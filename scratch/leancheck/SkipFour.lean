import ModAddWidthBridge

namespace SkipFour
open ModAddWidthBridge ModAddMinWidth
private lemma sum_fin_one {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]

variable {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]

private lemma cross {x y z t : R} (hx : x ≤ y) (hz : z ≤ t) :
    relu (x+t) + relu (y+z) ≤ relu (x+z) + relu (y+t) := by
  unfold relu
  simp only [max_def]
  split_ifs <;> linarith

private lemma rect (N : SkipModAddNet R 4 1) (s : N.IsStrictSolution)
    (i j k l c d : ZMod 4) (h1 : i+j=c) (h2 : k+l=c)
    (h3 : i+l=d) (h4 : k+j=d) (ne : c ≠ d) :
    (N.w d 0 < N.w c 0 ↔ (N.U i 0 < N.U k 0 ↔ N.V j 0 < N.V l 0)) ∧
    N.w d 0 ≠ N.w c 0 := by
  have a := s i j d (by rw [h1];exact ne.symm)
  have b := s k l d (by rw [h2];exact ne.symm)
  have f := s i l c (by rw [h3];exact ne)
  have g := s k j c (by rw [h4];exact ne)
  simp only [h1,h2,h3,h4,SkipModAddNet.score,sum_fin_one] at a b f g
  have win : 0 < (N.w c 0 - N.w d 0) *
      ((relu (N.U i 0 + N.V j 0) + relu (N.U k 0 + N.V l 0)) -
      (relu (N.U i 0 + N.V l 0) + relu (N.U k 0 + N.V j 0))) := by
    linarith only [a,b,f,g]
  rcases mul_pos_iff.mp win with ⟨p,q⟩|⟨p,q⟩
  · have h := sub_pos.mp p
    refine ⟨iff_of_true h ⟨fun u => ?_, fun v => ?_⟩, h.ne⟩
    · by_contra v
      linarith only [cross u.le (le_of_not_gt v),q]
    · by_contra u
      linarith only [cross (le_of_not_gt u) v.le,q]
  · have h := sub_neg.mp p
    refine ⟨iff_of_false (not_lt.mpr h.le) (fun e => ?_), h.ne'⟩
    by_cases u : N.U i 0 < N.U k 0
    · linarith only [cross u.le (e.mp u).le,q]
    · linarith only [cross (le_of_not_gt u) (le_of_not_gt (mt e.mpr u)),q]

theorem no_one : ¬ ∃ N : SkipModAddNet R 4 1, N.IsStrictSolution := by
  rintro ⟨N,s⟩
  have r := rect N s
  obtain ⟨p00,n00⟩ := r 0 0 2 2 0 2 (by decide) (by decide) (by decide) (by decide) (by decide)
  obtain ⟨p01,n01⟩ := r 0 1 2 3 1 3 (by decide) (by decide) (by decide) (by decide) (by decide)
  obtain ⟨p10,n10⟩ := r 1 0 3 2 1 3 (by decide) (by decide) (by decide) (by decide) (by decide)
  obtain ⟨p11,n11⟩ := r 1 1 3 3 2 0 (by decide) (by decide) (by decide) (by decide) (by decide)
  have m : (N.w 0 0 < N.w 2 0) ↔ ¬ (N.w 2 0 < N.w 0 0) :=
    ⟨fun h => not_lt.mpr h.le, fun h => lt_of_le_of_ne (le_of_not_gt h) n11⟩
  rw [p11,p00] at m
  have g := p01.symm.trans p10
  clear * - m g
  grind
private lemma sum_fin_two {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    (∑ k : Fin 2, f k) = f 0 + f 1 := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    omega
  rw [huniv, Finset.sum_pair (by decide : (0 : Fin 2) ≠ 1)]

def pair (k : ℕ) : SkipModAddNet ℤ (k+1) 2 where
  U a _ := a.val
  V b i := (b.val : ℤ) - (k : ℤ) - (i.val : ℤ)
  w c i := (if i.val = 0 then -2 else 2) * c.val * ((k : ℤ) + 1)
  A c a := 2 * (c.val : ℤ) * a.val - (c.val : ℤ)^2
  B c b := 2 * (c.val : ℤ) * b.val

lemma formula (k : ℕ) (c a b : ZMod (k+1)) :
    (pair k).score c a b = 2 * (c.val : ℤ) * (a+b).val - (c.val : ℤ)^2 := by
  have ha : a.val < k+1 := a.isLt
  have hb : b.val < k+1 := b.isLt
  have hab : (a+b).val = (a.val+b.val) % (k+1) := rfl
  simp only [SkipModAddNet.score, sum_fin_two, pair, Fin.val_zero, Fin.val_one,
    Nat.cast_zero, Nat.cast_one, if_true, if_neg (by decide : (1:ℕ) ≠ 0), relu, hab]
  by_cases h : a.val+b.val < k+1
  · rw [Nat.mod_eq_of_lt h, Nat.cast_add, max_eq_right (by omega), max_eq_right (by omega)]
    ring
  · have r : (a.val+b.val) % (k+1) = a.val+b.val-(k+1) := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    rw [r,Nat.cast_sub (by omega),Nat.cast_add,Nat.cast_add,Nat.cast_one,
        max_eq_left (by omega),max_eq_left (by omega)]
    ring

theorem works (k : ℕ) : (pair k).IsStrictSolution := by
  intro a b c ne
  rw [formula,formula]
  have h : (c.val : ℤ) ≠ ((a+b).val : ℤ) := by
    intro eq
    apply ne
    exact Fin.ext (Int.ofNat_inj.mp eq)
  linarith only [sq_pos_of_ne_zero (sub_ne_zero.mpr h)]

def lifted (S : Type*) [CommRing S] (k : ℕ) : SkipModAddNet S (k+1) 2 where
  U a i := ↑((pair k).U a i)
  V a i := ↑((pair k).V a i)
  w c i := ↑((pair k).w c i)
  A c a := ↑((pair k).A c a)
  B c a := ↑((pair k).B c a)

theorem upper (k : ℕ) : (lifted R k).IsStrictSolution := by
  intro a b c ne
  have cast (z : ZMod (k+1)) :
      (lifted R k).score z a b = ↑((pair k).score z a b) := by
    simp only [SkipModAddNet.score, sum_fin_two, lifted, relu, Int.cast_add, Int.cast_mul,
      Int.cast_max, Int.cast_zero]
  rw [cast,cast,Int.cast_lt]
  exact works k a b c ne

def embed (k : ℕ) (a : ZMod 4) : ZMod (4*(k+1)) :=
  ⟨a.val * (k+1), Nat.mul_lt_mul_of_pos_right a.isLt (by omega)⟩

theorem embed_add (k : ℕ) (a b : ZMod 4) :
    embed k (a+b) = embed k a + embed k b := by
  apply Fin.ext
  change ((a.val+b.val)%4)*(k+1) =
    (a.val*(k+1)+b.val*(k+1))%(4*(k+1))
  rw [← Nat.add_mul,Nat.mul_mod_mul_right]

theorem embed_inj (k : ℕ) : Function.Injective (embed k) := by
  intro a b e
  have eq : a.val*(k+1) = b.val*(k+1) := congrArg Fin.val e
  exact Fin.ext (Nat.eq_of_mul_eq_mul_right (by omega : 0 < k+1) eq)

theorem no_multiple_one (k : ℕ) :
    ¬ ∃ N : SkipModAddNet R (4*(k+1)) 1, N.IsStrictSolution := by
  rintro ⟨N,s⟩
  let f := embed k
  let M : SkipModAddNet R 4 1 :=
    { U := fun a => N.U (f a)
      V := fun a => N.V (f a)
      w := fun a => N.w (f a)
      A := fun c a => N.A (f c) (f a)
      B := fun c b => N.B (f c) (f b) }
  apply no_one (R:=R)
  refine ⟨M, ?_⟩
  intro a b c ne
  change N.score (embed k c) (embed k a) (embed k b) <
    N.score (embed k (a+b)) (embed k a) (embed k b)
  rw [embed_add]
  apply s
  rw [← embed_add]
  exact fun e => ne (embed_inj k e)

theorem minimum (S : Type*) [CommRing S] [LinearOrder S] [IsStrictOrderedRing S] (k : ℕ) :
    IsLeast {d : ℕ | ∃ N : SkipModAddNet S (4*(k+1)) d, N.IsStrictSolution} 2 := by
  refine ⟨⟨lifted S (4*k+3), upper (4*k+3)⟩, ?_⟩
  intro d hd
  change ∃ N : SkipModAddNet S (4*(k+1)) d, N.IsStrictSolution at hd
  match d with
  | 0 => exact False.elim (not_exists_skip_width_zero (4*(k+1)) (by omega) hd)
  | 1 => exact False.elim (no_multiple_one k hd)
  | _+2 => omega

end SkipFour
#print axioms SkipFour.no_one
#print axioms SkipFour.upper
#print axioms SkipFour.minimum
