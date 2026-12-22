import Mathlib.Data.Real.Basic
import Mathlib.Data.ZMod.Defs
import Mathlib.Data.Nat.Prime.Defs
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Finset.Max
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

set_option linter.unusedVariables false

/-!
# Universal Minimum Width of Exact Modular Addition (`∀ n ≥ 3, d_min(n) = 3`)

Census-independent Lean 4 formalization of the hand proof *"A candidate proof of the
minimum width of modular addition"* (22 December 2026).

* **Zero census dependencies:** imports only standard Mathlib algebra, finite combinatorics,
  and linear/nonlinear arithmetic tactics (`0` imports of `Certs` or repository data).
* **Universal quantification:** proved polymorphically over any linearly ordered field `F`
  (`[Field F] [LinearOrder F] [IsStrictOrderedRing F]`), and specialized to `ℝ` and `ℚ`,
  for every modulus `n ≥ 3`.
* **Sharp boundary witness:** also proves `∃ net : ModAddNet ℝ 2 2, net.IsStrictSolution`,
  confirming inside the kernel that `3 ≤ n` is load-bearing.
-/

namespace ModAddMinWidth

open scoped BigOperators

/-! ## Finite-Sum Helpers for Widths `0, 1, 2, 3` -/

private lemma sum_fin_zero {M : Type*} [AddCommMonoid M] (f : Fin 0 → M) :
    (∑ k : Fin 0, f k) = 0 := by
  simp

private lemma sum_fin_one {M : Type*} [AddCommMonoid M] (f : Fin 1 → M) :
    (∑ k : Fin 1, f k) = f 0 := by
  have huniv : (Finset.univ : Finset (Fin 1)) = {0} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_singleton, Fin.ext_iff, Fin.val_zero, true_iff]
    omega
  rw [huniv, Finset.sum_singleton]

private lemma sum_fin_two {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    (∑ k : Fin 2, f k) = f 0 + f 1 := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    omega
  rw [huniv, Finset.sum_pair (by decide : (0 : Fin 2) ≠ 1)]

private lemma sum_fin_three {M : Type*} [AddCommMonoid M] (f : Fin 3 → M) :
    (∑ k : Fin 3, f k) = f 0 + f 1 + f 2 := by
  have huniv : (Finset.univ : Finset (Fin 3)) = {0, 1, 2} := by
    ext ⟨k, hk⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff,
      Fin.val_zero, Fin.val_one, true_iff]
    change k = 0 ∨ k = 1 ∨ k = 2
    omega
  rw [huniv, Finset.sum_insert (by decide), Finset.sum_pair (by decide : (1 : Fin 3) ≠ 2),
    add_assoc]

/-! ## ReLU and 1-Layer Additive Architecture -/

/-- Coordinatewise ReLU `t_+ = max t 0`. -/
def relu {F : Type*} [Zero F] [LinearOrder F] (x : F) : F :=
  max x 0

@[simp] lemma relu_nonneg {F : Type*} [Zero F] [LinearOrder F] (x : F) :
    0 ≤ relu x := le_max_right x 0

@[simp] lemma le_relu {F : Type*} [Zero F] [LinearOrder F] (x : F) :
    x ≤ relu x := le_max_left x 0

lemma relu_of_nonneg {F : Type*} [Zero F] [LinearOrder F] {x : F} (hx : 0 ≤ x) :
    relu x = x := max_eq_left hx

lemma relu_of_nonpos {F : Type*} [Zero F] [LinearOrder F] {x : F} (hx : x ≤ 0) :
    relu x = 0 := max_eq_right hx

lemma relu_mono {F : Type*} [Zero F] [LinearOrder F] {x y : F} (h : x ≤ y) :
    relu x ≤ relu y := max_le_max_right 0 h

lemma relu_sub_mul_nonneg {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (x y : F) : 0 ≤ (relu y - relu x) * (y - x) := by
  rcases le_total x y with hxy | hyx
  · exact mul_nonneg (sub_nonneg.mpr (relu_mono hxy)) (sub_nonneg.mpr hxy)
  · exact mul_nonneg_of_nonpos_of_nonpos
      (sub_nonpos.mpr (relu_mono hyx)) (sub_nonpos.mpr hyx)

lemma abs_relu_sub_relu_le {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (x y : F) : |relu x - relu y| ≤ |x - y| := by
  unfold relu
  rw [abs_le]
  rcases le_total x 0 with hx | hx <;> rcases le_total y 0 with hy | hy
  · simp [max_eq_right hx, max_eq_right hy]
  · rw [max_eq_right hx, max_eq_left hy]
    constructor <;> linarith [le_abs_self (x - y), neg_le_abs (x - y)]
  · rw [max_eq_left hx, max_eq_right hy]
    constructor <;> linarith [le_abs_self (x - y), neg_le_abs (x - y)]
  · rw [max_eq_left hx, max_eq_left hy]
    constructor <;> linarith [le_abs_self (x - y), neg_le_abs (x - y)]

/-- One-hidden-layer, width-`m`, additive ReLU network on `(ℤ/nℤ)² → ℤ/nℤ` with no skip
connections. -/
structure ModAddNet (F : Type*) (n m : ℕ) where
  U : ZMod n → Fin m → F
  V : ZMod n → Fin m → F
  w : ZMod n → Fin m → F
  β : ZMod n → F

/-- Score `L_c(a, b) = w_c · (U_a + V_b)_+ + β_c`. -/
def ModAddNet.score {F : Type*} [Semiring F] [LinearOrder F] {n m : ℕ}
    (net : ModAddNet F n m) (c a b : ZMod n) : F :=
  (∑ k : Fin m, net.w c k * relu (net.U a k + net.V b k)) + net.β c

/-- Strict modular-addition correctness: in every cell `(a, b)`, class `a + b` strictly
beats every other class `c ≠ a + b`. -/
def ModAddNet.IsStrictSolution {F : Type*} [Semiring F] [LinearOrder F] {n m : ℕ}
    (net : ModAddNet F n m) : Prop :=
  ∀ a b c : ZMod n, c ≠ a + b → net.score c a b < net.score (a + b) a b

/-- Absorbing a shared hidden bias `b_hid` into `V` preserves all scores identically. -/
theorem shared_hidden_bias_absorbable {F : Type*} [Ring F] [LinearOrder F] {n m : ℕ}
    (U V w : ZMod n → Fin m → F) (β : ZMod n → F) (bHid : Fin m → F) :
    let netAbsorbed : ModAddNet F n m :=
      { U := U, V := fun b k => V b k + bHid k, w := w, β := β }
    ∀ c a b : ZMod n,
      (∑ k : Fin m, w c k * relu (U a k + V b k + bHid k)) + β c =
        netAbsorbed.score c a b := by
  intro netAbsorbed c a b
  dsimp [netAbsorbed, ModAddNet.score]
  simp only [add_assoc]

/-! ## Section 0: Explicit Width-3 Upper Bound (`∀ n ≥ 3`), Width-2 Boundary at `n = 2`,
and Padding Reduction (`m ≤ 2 → m = 2`) -/

/-- Exact width-3 ReLU construction for `ZMod (k + 1)`:
`r = s_+ - n (s - n + 1)_+ + n (s - n)_+` and `L_c = 2 c r - c^2`. -/
def widthThreeNet (F : Type*) [Ring F] (k : ℕ) : ModAddNet F (k + 1) 3 :=
  let N : F := ((k + 1 : ℕ) : F)
  { U := fun a _ => (a.val : F)
    V := fun b i =>
      if i.val = 0 then (b.val : F)
      else if i.val = 1 then (b.val : F) - (k : F)
      else (b.val : F) - N
    w := fun c i =>
      let cf : F := (c.val : F)
      if i.val = 0 then 2 * cf
      else if i.val = 1 then -(2 * cf * N)
      else 2 * cf * N
    β := fun c => -((c.val : F) ^ 2) }

private lemma widthThree_r_eq_mod {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (k : ℕ) (a b : ZMod (k + 1)) :
    let N : F := ((k + 1 : ℕ) : F)
    let s : F := (a.val : F) + (b.val : F)
    relu s - N * relu (s - (k : F)) + N * relu (s - N) = (((a + b).val : ℕ) : F) := by
  intro N s
  have ha : a.val < k + 1 := a.isLt
  have hb : b.val < k + 1 := b.isLt
  have hab_val : (a + b).val = (a.val + b.val) % (k + 1) := rfl
  have hs_nonneg : (0 : F) ≤ s := by dsimp [s]; positivity
  by_cases hlt : a.val + b.val < k + 1
  · have hmod : (a.val + b.val) % (k + 1) = a.val + b.val := Nat.mod_eq_of_lt hlt
    have h1 : s - (k : F) ≤ 0 := by
      have : ((a.val + b.val : ℕ) : F) ≤ (k : F) := by exact_mod_cast (by omega : a.val + b.val ≤ k)
      dsimp [s]; push_cast at this; linarith
    have h2 : s - N ≤ 0 := by
      dsimp [s, N]; push_cast; linarith
    rw [relu_of_nonneg hs_nonneg, relu_of_nonpos h1, relu_of_nonpos h2, hab_val, hmod]
    dsimp [s]; push_cast; ring
  · by_cases heq : a.val + b.val = k + 1
    · have hmod : (a.val + b.val) % (k + 1) = 0 := by rw [heq, Nat.mod_self]
      have hsN : s = N := by dsimp [s, N]; exact_mod_cast heq
      have h1 : 0 ≤ s - (k : F) := by rw [hsN]; dsimp [N]; push_cast; linarith
      have h2 : s - N ≤ 0 := by linarith
      rw [relu_of_nonneg hs_nonneg, relu_of_nonneg h1, relu_of_nonpos h2, hab_val, hmod, hsN]
      dsimp [N]; push_cast; ring
    · have hsub : (a.val + b.val) % (k + 1) = a.val + b.val - (k + 1) := by
        have hq : a.val + b.val = (a.val + b.val - (k + 1)) + (k + 1) := by omega
        conv_lhs => rw [hq, Nat.add_mod_right]
        exact Nat.mod_eq_of_lt (by omega)
      have h1 : 0 ≤ s - (k : F) := by
        have : (k : F) ≤ ((a.val + b.val : ℕ) : F) := by exact_mod_cast (by omega : k ≤ a.val + b.val)
        dsimp [s]; push_cast at this; linarith
      have h2 : 0 ≤ s - N := by
        have : ((k + 1 : ℕ) : F) ≤ ((a.val + b.val : ℕ) : F) := by
          exact_mod_cast (by omega : k + 1 ≤ a.val + b.val)
        dsimp [s, N]
        push_cast at this ⊢
        linarith
      rw [relu_of_nonneg hs_nonneg, relu_of_nonneg h1, relu_of_nonneg h2, hab_val, hsub]
      have hcast : (((a.val + b.val - (k + 1) : ℕ) : F)) = s - N := by
        dsimp [s, N]
        rw [Nat.cast_sub (by omega : k + 1 ≤ a.val + b.val)]
        push_cast; ring
      rw [hcast]; dsimp [N]; push_cast; ring

/-- Width 3 strictly solves modular addition for every `n ≥ 1` (and in particular `n ≥ 3`). -/
theorem exists_width_three_strict_solution_field
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (n : ℕ) (hn : 1 ≤ n) : ∃ net : ModAddNet F n 3, net.IsStrictSolution := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  refine ⟨widthThreeNet F k, ?_⟩
  intro a b c hne
  have hscore : ∀ d : ZMod (k + 1),
      (widthThreeNet F k).score d a b =
        2 * (d.val : F) * (((a + b).val : ℕ) : F) - (d.val : F) ^ 2 := by
    intro d
    unfold ModAddNet.score widthThreeNet
    rw [sum_fin_three]
    have hr := widthThree_r_eq_mod (F := F) k a b
    dsimp only at hr ⊢
    have hv0 : ((0 : Fin 3).val) = 0 := rfl
    have hv1 : ((1 : Fin 3).val) = 1 := rfl
    have hv2 : ((2 : Fin 3).val) = 2 := rfl
    rw [hv0, hv1, hv2]
    norm_num
    have harg1 : (a.val : F) + ((b.val : F) - (k : F)) = (a.val : F) + (b.val : F) - (k : F) := by ring
    have harg2' : (a.val : F) + ((b.val : F) - ((k : F) + 1)) =
        (a.val : F) + (b.val : F) - ((k : F) + 1) := by ring
    push_cast at hr ⊢
    try rw [harg1]
    try rw [harg2']
    linarith [congrArg (fun t => 2 * (d.val : F) * t) hr]
  rw [hscore c, hscore (a + b)]
  have hval_ne : (c.val : F) ≠ (((a + b).val : ℕ) : F) := by
    intro heq
    apply hne
    exact Fin.ext (Nat.cast_injective heq)
  have hsub_ne : (((a + b).val : ℕ) : F) - (c.val : F) ≠ 0 := sub_ne_zero.mpr hval_ne.symm
  have hsq_pos : 0 < ((((a + b).val : ℕ) : F) - (c.val : F)) ^ 2 := sq_pos_of_ne_zero hsub_ne
  linarith [show 2 * (((a + b).val : ℕ) : F) * (((a + b).val : ℕ) : F) -
      (((a + b).val : ℕ) : F) ^ 2 -
      (2 * (c.val : F) * (((a + b).val : ℕ) : F) - (c.val : F) ^ 2) =
      ((((a + b).val : ℕ) : F) - (c.val : F)) ^ 2 by ring]

private lemma fin2_cases (k : Fin 2) : k = 0 ∨ k = 1 := by
  rcases k with ⟨v, hv⟩
  have : v = 0 ∨ v = 1 := by omega
  rcases this with rfl | rfl
  · left; rfl
  · right; rfl

private lemma zmod2_cases (x : ZMod 2) : x = 0 ∨ x = 1 := by
  rcases x with ⟨v, hv⟩
  change v < 2 at hv
  have : v = 0 ∨ v = 1 := by omega
  rcases this with rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr rfl

/-- Sharpness of `n ≥ 3`: for `n = 2` (XOR), width `m = 2` ALREADY has a strict ReLU solution! -/
theorem exists_width_two_strict_solution_mod_two
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F] :
    ∃ net : ModAddNet F 2 2, net.IsStrictSolution := by
  let net : ModAddNet F 2 2 :=
    { U := fun a _ => if a = 0 then 0 else 1
      V := fun b k => (if b = 0 then (0 : F) else 1) - (if k = 0 then 0 else 1)
      w := fun c k =>
        if c = 0 then 0 else (if k = 0 then (2 : F) else (-4 : F))
      β := fun c => if c = 0 then 0 else (-1 : F) }
  refine ⟨net, ?_⟩
  intro a b c hne
  rcases zmod2_cases a with rfl | rfl <;> rcases zmod2_cases b with rfl | rfl <;>
    rcases zmod2_cases c with rfl | rfl
  all_goals
    try (exfalso; exact hne (by decide))
  all_goals
    have h11 : ((1 : ZMod 2) + 1) = 0 := by decide
    have h01 : ((0 : ZMod 2) + 1) = 1 := by decide
    have h10 : ((1 : ZMod 2) + 0) = 1 := by decide
    have h00 : ((0 : ZMod 2) + 0) = 0 := by decide
    try rw [h11]
    try rw [h01]
    try rw [h10]
    try rw [h00]
    unfold ModAddNet.score
    rw [sum_fin_two, sum_fin_two]
    dsimp [net, relu]
    simp only [(by decide : (1 : ZMod 2) ≠ 0), ↓reduceIte]
    norm_num

/-- Padding any strict solution of width `m ≤ 2` with zero units produces a strict solution
of width `2`. -/
theorem pad_to_width_two {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n m : ℕ} (hm : m ≤ 2) (net : ModAddNet F n m) (hsol : net.IsStrictSolution) :
    ∃ net2 : ModAddNet F n 2, net2.IsStrictSolution := by
  have hm_cases : m = 0 ∨ m = 1 ∨ m = 2 := by omega
  rcases hm_cases with rfl | rfl | rfl
  · refine ⟨{ U := fun _ _ => 0, V := fun _ _ => 0, w := fun _ _ => 0, β := net.β }, ?_⟩
    intro a b c hne
    have h := hsol a b c hne
    simp only [ModAddNet.score, sum_fin_zero, sum_fin_two, zero_mul, zero_add] at h ⊢
    exact h
  · refine ⟨{
      U := fun a k => if k = 0 then net.U a 0 else 0
      V := fun b k => if k = 0 then net.V b 0 else 0
      w := fun c k => if k = 0 then net.w c 0 else 0
      β := net.β }, ?_⟩
    intro a b c hne
    have h := hsol a b c hne
    simp only [ModAddNet.score, sum_fin_one, sum_fin_two, (by decide : (1 : Fin 2) ≠ 0),
      ↓reduceIte, zero_mul, add_zero] at h ⊢
    exact h
  · exact ⟨net, hsol⟩

/-! ## Section 1.5: Subgroup Divisor Reduction (`q ∣ n`) and Number-Theory Dichotomy -/

/-- Restricting inputs and labels to multiples of `n / q` reduces width-2 feasibility at `n`
to width-2 feasibility at any divisor `q ≥ 3`. -/
theorem restrict_to_divisor {F : Type*} [Semiring F] [LinearOrder F]
    {n q : ℕ} (hq : 3 ≤ q) (hdvd : q ∣ n) (hn : 3 ≤ n)
    (net : ModAddNet F n 2) (hsol : net.IsStrictSolution) :
    ∃ netQ : ModAddNet F q 2, netQ.IsStrictSolution := by
  obtain ⟨k, hk_eq⟩ := hdvd
  have hk_pos : 0 < k := by
    by_contra hk0
    have : k = 0 := by omega
    subst this; omega
  obtain ⟨q', rfl⟩ : ∃ q', q = q' + 1 := ⟨q - 1, by omega⟩
  obtain ⟨n', hn_eq⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
  subst hn_eq
  let emb : ZMod (q' + 1) → ZMod (n' + 1) := fun x =>
    ⟨k * x.val, by
      have hx : x.val < q' + 1 := x.isLt
      have hmul : k * x.val < k * (q' + 1) := Nat.mul_lt_mul_of_pos_left hx hk_pos
      rw [hk_eq, mul_comm (q' + 1) k]
      exact hmul⟩
  have hemb_inj : Function.Injective emb := by
    intro x y hxy
    have hv : k * x.val = k * y.val := congrArg Fin.val hxy
    exact Fin.ext (Nat.eq_of_mul_eq_mul_left hk_pos hv)
  have hemb_add : ∀ x y : ZMod (q' + 1), emb (x + y) = emb x + emb y := by
    intro x y
    apply Fin.ext
    have hx_add : (x + y).val = (x.val + y.val) % (q' + 1) := rfl
    change k * (x + y).val = (k * x.val + k * y.val) % (n' + 1)
    rw [hx_add, hk_eq, mul_comm (q' + 1) k, ← Nat.mul_add, Nat.mul_mod_mul_left]
  let netQ : ModAddNet F (q' + 1) 2 :=
    { U := fun a => net.U (emb a)
      V := fun b => net.V (emb b)
      w := fun c => net.w (emb c)
      β := fun c => net.β (emb c) }
  refine ⟨netQ, ?_⟩
  intro a b c hne
  have hne' : emb c ≠ emb a + emb b := by
    rw [← hemb_add]
    exact fun h => hne (hemb_inj h)
  have hscore_eq : ∀ d x y : ZMod (q' + 1), netQ.score d x y = net.score (emb d) (emb x) (emb y) :=
    fun _ _ _ => rfl
  rw [hscore_eq, hscore_eq, hemb_add]
  exact hsol (emb a) (emb b) (emb c) hne'

/-- Every integer `n ≥ 3` is divisible either by `4` or by an odd prime `p ≥ 3`. -/
theorem four_dvd_or_odd_prime_dvd (n : ℕ) (hn : 3 ≤ n) :
    4 ∣ n ∨ ∃ p : ℕ, Nat.Prime p ∧ 3 ≤ p ∧ p ∣ n := by
  by_cases h2 : 2 ∣ n
  · obtain ⟨m, rfl⟩ := h2
    by_cases hm2 : 2 ∣ m
    · obtain ⟨t, rfl⟩ := hm2
      left
      exact ⟨t, by ring⟩
    · right
      have hm_ne1 : m ≠ 1 := by omega
      refine ⟨m.minFac, Nat.minFac_prime hm_ne1, ?_, dvd_trans (Nat.minFac_dvd m) ⟨2, by ring⟩⟩
      have hmin2 : m.minFac ≠ 2 := fun h => hm2 ((Nat.minFac_eq_two_iff m).mp h)
      have hge2 : 2 ≤ m.minFac := (Nat.minFac_prime hm_ne1).two_le
      omega
  · right
    have hn_ne1 : n ≠ 1 := by omega
    refine ⟨n.minFac, Nat.minFac_prime hn_ne1, ?_, Nat.minFac_dvd n⟩
    have hmin2 : n.minFac ≠ 2 := fun h => h2 ((Nat.minFac_eq_two_iff n).mp h)
    have hge2 : 2 ≤ n.minFac := (Nat.minFac_prime hn_ne1).two_le
    omega

/-! ## Section 1.1: Constructive Generic Perturbation Over Any Linearly Ordered Field -/

/-- Generic width-2 strict solution: no coordinate ties in `U, V, w`, no bias ties in `β`,
and no zero preactivations `U_{a,k} + V_{b,k} = 0`. -/
structure IsGeneric {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) : Prop where
  strict : net.IsStrictSolution
  injU : ∀ k : Fin 2, Function.Injective (fun a => net.U a k)
  injV : ∀ k : Fin 2, Function.Injective (fun b => net.V b k)
  injW : ∀ k : Fin 2, Function.Injective (fun c => net.w c k)
  injB : Function.Injective net.β
  noZero : ∀ a b : ZMod n, ∀ k : Fin 2, net.U a k + net.V b k ≠ 0

private lemma exists_small_pos_avoiding
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (x₀ ε : F) (hε : 0 < ε) (bad : Finset F) :
    ∃ δ : F, 0 < δ ∧ δ < ε ∧ x₀ + δ ∉ bad := by
  let cand : ℕ → F := fun m => x₀ + ε / ((m : F) + 2)
  have hcand_inj : Function.Injective cand := by
    intro m₁ m₂ heq
    dsimp [cand] at heq
    have h1 : ε / ((m₁ : F) + 2) = ε / ((m₂ : F) + 2) := by linarith
    have hm1_pos : (0 : F) < (m₁ : F) + 2 := by positivity
    have hm2_pos : (0 : F) < (m₂ : F) + 2 := by positivity
    have h2 : (m₁ : F) + 2 = (m₂ : F) + 2 := by
      have hmul := (div_eq_div_iff hm1_pos.ne' hm2_pos.ne').mp h1
      exact mul_left_cancel₀ hε.ne' hmul.symm
    have h3 : (m₁ : F) = (m₂ : F) := by linarith
    exact Nat.cast_injective h3
  let S := (Finset.range (bad.card + 1)).image cand
  have hScard : S.card = bad.card + 1 := by
    rw [Finset.card_image_of_injective _ hcand_inj, Finset.card_range]
  have hnot_sub : ¬ S ⊆ bad := by
    intro hsub
    have := Finset.card_le_card hsub
    omega
  rw [Finset.not_subset] at hnot_sub
  obtain ⟨y, hyS, hy_not_bad⟩ := hnot_sub
  obtain ⟨m, _, rfl⟩ := Finset.mem_image.mp hyS
  refine ⟨ε / ((m : F) + 2), by positivity, ?_, hy_not_bad⟩
  have hgt1 : (1 : F) < (m : F) + 2 := by
    have : (0 : F) ≤ (m : F) := Nat.cast_nonneg m
    linarith
  exact div_lt_self hε hgt1

private lemma one_ne_zero_zmod {n : ℕ} (hn : 3 ≤ n) : (1 : ZMod n) ≠ 0 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
  intro h
  have hv : ((1 : ZMod (k + 3)).val) = ((0 : ZMod (k + 3)).val) := congrArg Fin.val h
  change 1 % (k + 3) = 0 at hv
  rw [Nat.mod_eq_of_lt (by omega)] at hv
  omega

private lemma exists_pos_margin
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution) :
    ∃ μ : F, 0 < μ ∧ ∀ a b c : ZMod n, c ≠ a + b →
      μ ≤ net.score (a + b) a b - net.score c a b := by
  let triples : Finset (ZMod n × ZMod n × ZMod n) :=
    Finset.univ.filter (fun t => t.2.2 ≠ t.1 + t.2.1)
  have hnonempty : triples.Nonempty := by
    refine ⟨(0, 0, 1), ?_⟩
    simp only [triples, Finset.mem_filter, Finset.mem_univ, true_and, zero_add]
    exact one_ne_zero_zmod hn
  let margins := triples.image (fun t => net.score (t.1 + t.2.1) t.1 t.2.1 - net.score t.2.2 t.1 t.2.1)
  have hm_ne : margins.Nonempty := hnonempty.image _
  refine ⟨margins.min' hm_ne, ?_, ?_⟩
  · have hy_mem : margins.min' hm_ne ∈ margins := Finset.min'_mem margins hm_ne
    obtain ⟨t, ht_mem, hty⟩ := Finset.mem_image.mp hy_mem
    have hne : t.2.2 ≠ t.1 + t.2.1 := (Finset.mem_filter.mp ht_mem).2
    have hpos := sub_pos.mpr (hsol t.1 t.2.1 t.2.2 hne)
    linarith
  · intro a b c hne
    have ht : (a, b, c) ∈ triples := by simp [triples, hne]
    exact Finset.min'_le margins _ (Finset.mem_image_of_mem _ ht)

private lemma exists_param_bound
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (net : ModAddNet F n 2) :
    ∃ M : F, 1 ≤ M ∧
      (∀ c : ZMod n, ∀ k : Fin 2, |net.w c k| ≤ M) ∧
      (∀ a b : ZMod n, ∀ k : Fin 2, |relu (net.U a k + net.V b k)| ≤ M) := by
  let S1 : Finset F := Finset.univ.image (fun p : ZMod n × Fin 2 => |net.w p.1 p.2|)
  let S2 : Finset F := Finset.univ.image
    (fun p : ZMod n × ZMod n × Fin 2 => |relu (net.U p.1 p.2.2 + net.V p.2.1 p.2.2)|)
  let S : Finset F := insert (1 : F) (S1 ∪ S2)
  have hne : S.Nonempty := ⟨1, Finset.mem_insert_self 1 _⟩
  refine ⟨S.max' hne, Finset.le_max' S 1 (Finset.mem_insert_self 1 _), ?_, ?_⟩
  · intro c k
    apply Finset.le_max' S
    exact Finset.mem_insert_of_mem (Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ (c, k))))
  · intro a b k
    apply Finset.le_max' S
    exact Finset.mem_insert_of_mem (Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ (a, b, k))))

private lemma perturb_one_U
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution)
    (a₀ : ZMod n) (k₀ : Fin 2) :
    ∃ net' : ModAddNet F n 2,
      net'.IsStrictSolution ∧
      net'.V = net.V ∧ net'.w = net.w ∧ net'.β = net.β ∧
      (∀ a k, (a, k) ≠ (a₀, k₀) → net'.U a k = net.U a k) ∧
      (∀ a' ≠ a₀, net'.U a₀ k₀ ≠ net'.U a' k₀) ∧
      (∀ b : ZMod n, net'.U a₀ k₀ + net'.V b k₀ ≠ 0) := by
  obtain ⟨μ, hμ, hmargin⟩ := exists_pos_margin hn net hsol
  obtain ⟨M, hM1, hMw, _⟩ := exists_param_bound net
  have hε : 0 < μ / (3 * M) := div_pos hμ (by linarith)
  let badU : Finset F := (Finset.univ.erase a₀).image (fun a' => net.U a' k₀)
  let badV : Finset F := Finset.univ.image (fun b => -net.V b k₀)
  obtain ⟨δ, hδ_pos, hδ_lt, hδ_avoid⟩ :=
    exists_small_pos_avoiding (net.U a₀ k₀) (μ / (3 * M)) hε (badU ∪ badV)
  let net' : ModAddNet F n 2 :=
    { U := fun a k => if a = a₀ ∧ k = k₀ then net.U a k + δ else net.U a k
      V := net.V, w := net.w, β := net.β }
  have hscore_diff : ∀ c a b : ZMod n, |net'.score c a b - net.score c a b| ≤ M * δ := by
    intro c a b
    unfold ModAddNet.score
    rw [sum_fin_two, sum_fin_two]
    rcases fin2_cases k₀ with rfl | rfl
    · dsimp [net']
      by_cases ha : a = a₀
      · subst ha
        have hne1 : (1 : Fin 2) ≠ 0 := by decide
        simp only [true_and, ↓reduceIte, hne1]
        have hsub :
            (net.w c 0 * relu (net.U a 0 + δ + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) -
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) =
            net.w c 0 * (relu (net.U a 0 + δ + net.V b 0) - relu (net.U a 0 + net.V b 0)) := by ring
        rw [hsub, abs_mul]
        have hr : |relu (net.U a 0 + δ + net.V b 0) - relu (net.U a 0 + net.V b 0)| ≤ δ := by
          have := abs_relu_sub_relu_le (net.U a 0 + δ + net.V b 0) (net.U a 0 + net.V b 0)
          have hring : (net.U a 0 + δ + net.V b 0) - (net.U a 0 + net.V b 0) = δ := by ring
          rw [hring, abs_of_pos hδ_pos] at this; exact this
        exact mul_le_mul (hMw c 0) hr (abs_nonneg _) (by linarith)
      · simp [ha, le_of_lt (mul_pos (by linarith : (0 : F) < M) hδ_pos)]
    · dsimp [net']
      by_cases ha : a = a₀
      · subst ha
        have hne0 : (0 : Fin 2) ≠ 1 := by decide
        simp only [true_and, hne0, ↓reduceIte]
        have hsub :
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + δ + net.V b 1) + net.β c) -
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) =
            net.w c 1 * (relu (net.U a 1 + δ + net.V b 1) - relu (net.U a 1 + net.V b 1)) := by ring
        rw [hsub, abs_mul]
        have hr : |relu (net.U a 1 + δ + net.V b 1) - relu (net.U a 1 + net.V b 1)| ≤ δ := by
          have := abs_relu_sub_relu_le (net.U a 1 + δ + net.V b 1) (net.U a 1 + net.V b 1)
          have hring : (net.U a 1 + δ + net.V b 1) - (net.U a 1 + net.V b 1) = δ := by ring
          rw [hring, abs_of_pos hδ_pos] at this; exact this
        exact mul_le_mul (hMw c 1) hr (abs_nonneg _) (by linarith)
      · simp [ha, le_of_lt (mul_pos (by linarith : (0 : F) < M) hδ_pos)]
  refine ⟨net', ?_, rfl, rfl, rfl, ?_, ?_, ?_⟩
  · intro a b c hne
    have hm := hmargin a b c hne
    have hd1 := (abs_le.mp (hscore_diff (a + b) a b)).1
    have hd2 := (abs_le.mp (hscore_diff c a b)).2
    have h3M_pos : (0 : F) < 3 * M := by linarith
    have h1 : δ * (3 * M) < μ := (lt_div_iff₀ h3M_pos).mp hδ_lt
    linarith
  · intro a k hne
    dsimp [net']
    rw [if_neg]
    rintro ⟨rfl, rfl⟩
    exact hne rfl
  · intro a' ha'
    dsimp [net']
    simp only [true_and, ↓reduceIte, ha', false_and]
    intro heq
    apply hδ_avoid
    apply Finset.mem_union_left
    rw [heq]
    exact Finset.mem_image_of_mem _ (Finset.mem_erase.mpr ⟨ha', Finset.mem_univ a'⟩)
  · intro b
    dsimp [net']
    simp only [true_and, ↓reduceIte]
    intro heq
    apply hδ_avoid
    apply Finset.mem_union_right
    have hneg : net.U a₀ k₀ + δ = -net.V b k₀ := by linarith
    rw [hneg]
    exact Finset.mem_image_of_mem _ (Finset.mem_univ b)

/-- Symmetry: swapping operands `U ↔ V`. -/
def swapOperandsNet {F : Type*} {n m : ℕ} (net : ModAddNet F n m) : ModAddNet F n m :=
  { U := net.V, V := net.U, w := net.w, β := net.β }

lemma swapOperandsNet_score {F : Type*} [Semiring F] [LinearOrder F]
    {n m : ℕ} (net : ModAddNet F n m) (c a b : ZMod n) :
    (swapOperandsNet net).score c a b = net.score c b a := by
  unfold ModAddNet.score swapOperandsNet
  simp [add_comm]

lemma swapOperandsNet_strict {F : Type*} [Semiring F] [LinearOrder F]
    {n m : ℕ} (net : ModAddNet F n m) (h : net.IsStrictSolution) :
    (swapOperandsNet net).IsStrictSolution := by
  intro a b c hne
  rw [swapOperandsNet_score, swapOperandsNet_score, add_comm a b]
  exact h b a c (by rwa [add_comm b a])

private lemma perturb_one_W
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution)
    (c₀ : ZMod n) (k₀ : Fin 2) :
    ∃ net' : ModAddNet F n 2,
      net'.IsStrictSolution ∧
      net'.U = net.U ∧ net'.V = net.V ∧ net'.β = net.β ∧
      (∀ c k, (c, k) ≠ (c₀, k₀) → net'.w c k = net.w c k) ∧
      (∀ c' ≠ c₀, net'.w c₀ k₀ ≠ net'.w c' k₀) := by
  obtain ⟨μ, hμ, hmargin⟩ := exists_pos_margin hn net hsol
  obtain ⟨M, hM1, _, hMh⟩ := exists_param_bound net
  have hε : 0 < μ / (3 * M) := div_pos hμ (by linarith)
  let badW : Finset F := (Finset.univ.erase c₀).image (fun c' => net.w c' k₀)
  obtain ⟨δ, hδ_pos, hδ_lt, hδ_avoid⟩ :=
    exists_small_pos_avoiding (net.w c₀ k₀) (μ / (3 * M)) hε badW
  let net' : ModAddNet F n 2 :=
    { U := net.U, V := net.V
      w := fun c k => if c = c₀ ∧ k = k₀ then net.w c k + δ else net.w c k
      β := net.β }
  have hscore_diff : ∀ c a b : ZMod n, |net'.score c a b - net.score c a b| ≤ M * δ := by
    intro c a b
    unfold ModAddNet.score
    rw [sum_fin_two, sum_fin_two]
    rcases fin2_cases k₀ with rfl | rfl
    · dsimp [net']
      by_cases hc : c = c₀
      · subst hc
        have hne1 : (1 : Fin 2) ≠ 0 := by decide
        simp only [true_and, ↓reduceIte, hne1]
        have hsub :
            ((net.w c 0 + δ) * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) -
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) =
            relu (net.U a 0 + net.V b 0) * δ := by ring
        rw [hsub, abs_mul, abs_of_pos hδ_pos]
        exact mul_le_mul_of_nonneg_right (hMh a b 0) hδ_pos.le
      · simp [hc, le_of_lt (mul_pos (by linarith : (0 : F) < M) hδ_pos)]
    · dsimp [net']
      by_cases hc : c = c₀
      · subst hc
        have hne0 : (0 : Fin 2) ≠ 1 := by decide
        simp only [true_and, hne0, ↓reduceIte]
        have hsub :
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              (net.w c 1 + δ) * relu (net.U a 1 + net.V b 1) + net.β c) -
            (net.w c 0 * relu (net.U a 0 + net.V b 0) +
              net.w c 1 * relu (net.U a 1 + net.V b 1) + net.β c) =
            relu (net.U a 1 + net.V b 1) * δ := by ring
        rw [hsub, abs_mul, abs_of_pos hδ_pos]
        exact mul_le_mul_of_nonneg_right (hMh a b 1) hδ_pos.le
      · simp [hc, le_of_lt (mul_pos (by linarith : (0 : F) < M) hδ_pos)]
  refine ⟨net', ?_, rfl, rfl, rfl, ?_, ?_⟩
  · intro a b c hne
    have hm := hmargin a b c hne
    have hd1 := (abs_le.mp (hscore_diff (a + b) a b)).1
    have hd2 := (abs_le.mp (hscore_diff c a b)).2
    have h3M_pos : (0 : F) < 3 * M := by linarith
    have h1 : δ * (3 * M) < μ := (lt_div_iff₀ h3M_pos).mp hδ_lt
    linarith
  · intro c k hne
    dsimp [net']
    rw [if_neg]
    rintro ⟨rfl, rfl⟩
    exact hne rfl
  · intro c' hc'
    dsimp [net']
    simp only [true_and, ↓reduceIte, hc', false_and]
    intro heq
    apply hδ_avoid
    rw [heq]
    exact Finset.mem_image_of_mem _ (Finset.mem_erase.mpr ⟨hc', Finset.mem_univ c'⟩)

private lemma perturb_one_B
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution)
    (c₀ : ZMod n) :
    ∃ net' : ModAddNet F n 2,
      net'.IsStrictSolution ∧
      net'.U = net.U ∧ net'.V = net.V ∧ net'.w = net.w ∧
      (∀ c ≠ c₀, net'.β c = net.β c) ∧
      (∀ c' ≠ c₀, net'.β c₀ ≠ net'.β c') := by
  obtain ⟨μ, hμ, hmargin⟩ := exists_pos_margin hn net hsol
  have hε : 0 < μ / 3 := by linarith
  let badB : Finset F := (Finset.univ.erase c₀).image net.β
  obtain ⟨δ, hδ_pos, hδ_lt, hδ_avoid⟩ :=
    exists_small_pos_avoiding (net.β c₀) (μ / 3) hε badB
  let net' : ModAddNet F n 2 :=
    { U := net.U, V := net.V, w := net.w
      β := fun c => if c = c₀ then net.β c + δ else net.β c }
  have hscore_diff : ∀ c a b : ZMod n, |net'.score c a b - net.score c a b| ≤ δ := by
    intro c a b
    unfold ModAddNet.score
    dsimp [net']
    by_cases hc : c = c₀
    · subst hc; simp [abs_of_pos hδ_pos]
    · simp [hc, hδ_pos.le]
  refine ⟨net', ?_, rfl, rfl, rfl, ?_, ?_⟩
  · intro a b c hne
    have hm := hmargin a b c hne
    have hd1 := (abs_le.mp (hscore_diff (a + b) a b)).1
    have hd2 := (abs_le.mp (hscore_diff c a b)).2
    linarith
  · intro c hc; dsimp [net']; exact if_neg hc
  · intro c' hc'
    dsimp [net']; simp only [↓reduceIte, hc']
    intro heq; apply hδ_avoid; rw [heq]
    exact Finset.mem_image_of_mem _ (Finset.mem_erase.mpr ⟨hc', Finset.mem_univ c'⟩)

private lemma perturb_all_U
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution) :
    ∃ net' : ModAddNet F n 2,
      net'.IsStrictSolution ∧
      net'.V = net.V ∧ net'.w = net.w ∧ net'.β = net.β ∧
      (∀ k : Fin 2, Function.Injective (fun a => net'.U a k)) ∧
      (∀ a b : ZMod n, ∀ k : Fin 2, net'.U a k + net'.V b k ≠ 0) := by
  have step : ∀ S : Finset (ZMod n × Fin 2),
      ∃ net' : ModAddNet F n 2,
        net'.IsStrictSolution ∧
        net'.V = net.V ∧ net'.w = net.w ∧ net'.β = net.β ∧
        (∀ p ∈ S, ∀ a' ≠ p.1, net'.U p.1 p.2 ≠ net'.U a' p.2) ∧
        (∀ p ∈ S, ∀ b : ZMod n, net'.U p.1 p.2 + net'.V b p.2 ≠ 0) := by
    intro S
    induction S using Finset.induction_on with
    | empty => exact ⟨net, hsol, rfl, rfl, rfl, by simp, by simp⟩
    | @insert p₀ S hp₀ ih =>
      obtain ⟨net1, hsol1, hV1, hw1, hβ1, hinj1, hnz1⟩ := ih
      obtain ⟨net2, hsol2, hV2, hw2, hβ2, heq2, hsep2, hnz2⟩ :=
        perturb_one_U hn net1 hsol1 p₀.1 p₀.2
      refine ⟨net2, hsol2, hV2.trans hV1, hw2.trans hw1, hβ2.trans hβ1, ?_, ?_⟩
      · intro p hp a' ha'
        rcases Finset.mem_insert.mp hp with rfl | hpS
        · exact hsep2 a' ha'
        · have hp_ne : (p.1, p.2) ≠ (p₀.1, p₀.2) := by
            intro h; apply hp₀
            have hp_eq : p = p₀ := Prod.ext (Prod.mk.inj h).1 (Prod.mk.inj h).2
            rwa [← hp_eq]
          rw [heq2 p.1 p.2 hp_ne]
          by_cases ha0 : (a', p.2) = (p₀.1, p₀.2)
          · have ha_eq : a' = p₀.1 := (Prod.mk.inj ha0).1
            have hk_eq : p.2 = p₀.2 := (Prod.mk.inj ha0).2
            subst ha_eq; rw [hk_eq]
            have := hsep2 p.1 (Ne.symm ha')
            rw [heq2 p.1 p₀.2 (by simpa [hk_eq] using hp_ne)] at this
            exact this.symm
          · rw [heq2 a' p.2 ha0]
            exact hinj1 p hpS a' ha'
      · intro p hp b
        rcases Finset.mem_insert.mp hp with rfl | hpS
        · exact hnz2 b
        · have hp_ne : (p.1, p.2) ≠ (p₀.1, p₀.2) := by
            intro h; apply hp₀
            have hp_eq : p = p₀ := Prod.ext (Prod.mk.inj h).1 (Prod.mk.inj h).2
            rwa [← hp_eq]
          rw [heq2 p.1 p.2 hp_ne, hV2]
          exact hnz1 p hpS b
  obtain ⟨net', hsol', hV, hw, hβ, hinj, hnz⟩ := step Finset.univ
  refine ⟨net', hsol', hV, hw, hβ, ?_, ?_⟩
  · intro k a₁ a₂ heq
    by_contra hne
    exact hinj (a₁, k) (Finset.mem_univ _) a₂ (Ne.symm hne) heq
  · intro a b k
    exact hnz (a, k) (Finset.mem_univ _) b

/-- Every strict width-2 solution can be perturbed within the open feasible set into a
generic strict width-2 solution (`Section 1, paragraph 1`). -/
theorem exists_generic_of_strict
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hsol : net.IsStrictSolution) :
    ∃ netG : ModAddNet F n 2, IsGeneric netG := by
  obtain ⟨net1, hsol1, _, _, _, hinjU1, _⟩ := perturb_all_U hn net hsol
  obtain ⟨net2s, hsol2s, hV2s, _, _, hinjV2, hnz2⟩ :=
    perturb_all_U hn (swapOperandsNet net1) (swapOperandsNet_strict net1 hsol1)
  let net2 := swapOperandsNet net2s
  have hsol2 : net2.IsStrictSolution := swapOperandsNet_strict net2s hsol2s
  have hinjU2 : ∀ k : Fin 2, Function.Injective (fun a => net2.U a k) := by
    intro k; have : net2.U = net1.U := hV2s; rw [this]; exact hinjU1 k
  have hnz2' : ∀ a b : ZMod n, ∀ k : Fin 2, net2.U a k + net2.V b k ≠ 0 := by
    intro a b k; have h := hnz2 b a k; dsimp [net2, swapOperandsNet]; rwa [add_comm]
  have stepW : ∀ S : Finset (ZMod n × Fin 2),
      ∃ net3 : ModAddNet F n 2,
        net3.IsStrictSolution ∧ net3.U = net2.U ∧ net3.V = net2.V ∧
        (∀ p ∈ S, ∀ c' ≠ p.1, net3.w p.1 p.2 ≠ net3.w c' p.2) := by
    intro S
    induction S using Finset.induction_on with
    | empty => exact ⟨net2, hsol2, rfl, rfl, by simp⟩
    | @insert p₀ S hp₀ ih =>
      obtain ⟨nA, hsolA, hUA, hVA, hinjA⟩ := ih
      obtain ⟨nB, hsolB, hUB, hVB, _, heqB, hsepB⟩ := perturb_one_W hn nA hsolA p₀.1 p₀.2
      refine ⟨nB, hsolB, hUB.trans hUA, hVB.trans hVA, ?_⟩
      intro p hp c' hc'
      rcases Finset.mem_insert.mp hp with rfl | hpS
      · exact hsepB c' hc'
      · have hp_ne : (p.1, p.2) ≠ (p₀.1, p₀.2) := by
          intro h; apply hp₀
          have hp_eq : p = p₀ := Prod.ext (Prod.mk.inj h).1 (Prod.mk.inj h).2
          rwa [← hp_eq]
        rw [heqB p.1 p.2 hp_ne]
        by_cases hc0 : (c', p.2) = (p₀.1, p₀.2)
        · have hc_eq : c' = p₀.1 := (Prod.mk.inj hc0).1
          have hk_eq : p.2 = p₀.2 := (Prod.mk.inj hc0).2
          subst hc_eq; rw [hk_eq]
          have := hsepB p.1 (Ne.symm hc')
          rw [heqB p.1 p₀.2 (by simpa [hk_eq] using hp_ne)] at this
          exact this.symm
        · rw [heqB c' p.2 hc0]
          exact hinjA p hpS c' hc'
  obtain ⟨net3, hsol3, hU3, hV3, hinjW3⟩ := stepW Finset.univ
  have stepB : ∀ S : Finset (ZMod n),
      ∃ net4 : ModAddNet F n 2,
        net4.IsStrictSolution ∧ net4.U = net3.U ∧ net4.V = net3.V ∧ net4.w = net3.w ∧
        (∀ c ∈ S, ∀ c' ≠ c, net4.β c ≠ net4.β c') := by
    intro S
    induction S using Finset.induction_on with
    | empty => exact ⟨net3, hsol3, rfl, rfl, rfl, by simp⟩
    | @insert c₀ S hc₀ ih =>
      obtain ⟨nA, hsolA, hUA, hVA, hwA, hinjA⟩ := ih
      obtain ⟨nB, hsolB, hUB, hVB, hwB, heqB, hsepB⟩ := perturb_one_B hn nA hsolA c₀
      refine ⟨nB, hsolB, hUB.trans hUA, hVB.trans hVA, hwB.trans hwA, ?_⟩
      intro c hc c' hc'
      rcases Finset.mem_insert.mp hc with rfl | hcS
      · exact hsepB c' hc'
      · have hc_ne : c ≠ c₀ := fun h => hc₀ (h ▸ hcS)
        rw [heqB c hc_ne]
        by_cases hc0' : c' = c₀
        · subst hc0'
          have := hsepB c (Ne.symm hc')
          rw [heqB c hc_ne] at this; exact this.symm
        · rw [heqB c' hc0']; exact hinjA c hcS c' hc'
  obtain ⟨net4, hsol4, hU4, hV4, hw4, hinjB4⟩ := stepB Finset.univ
  refine ⟨net4, {
    strict := hsol4
    injU := by rw [hU4, hU3]; exact hinjU2
    injV := by rw [hV4, hV3]; exact hinjV2
    injW := by
      rw [hw4]; intro k c₁ c₂ heq; by_contra hne
      exact hinjW3 (c₁, k) (Finset.mem_univ _) c₂ (Ne.symm hne) heq
    injB := by
      intro c₁ c₂ heq; by_contra hne
      exact hinjB4 c₁ (Finset.mem_univ _) c₂ (Ne.symm hne) heq
    noZero := by rw [hU4, hU3, hV4, hV3]; exact hnz2' }⟩

/-! ## Section 1.6: Task-Preserving Symmetries on Generic Width-2 Networks -/

lemma swapOperandsNet_generic {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (hg : IsGeneric net) :
    IsGeneric (swapOperandsNet net) where
  strict := swapOperandsNet_strict net hg.strict
  injU := hg.injV
  injV := hg.injU
  injW := hg.injW
  injB := hg.injB
  noZero := fun a b k => by dsimp [swapOperandsNet]; rw [add_comm]; exact hg.noZero b a k

/-- Swap hidden coordinates `0 ↔ 1` together with readout coordinates. -/
def flipFin2 : Fin 2 → Fin 2 := fun k => if k = 0 then 1 else 0

@[simp] lemma flipFin2_zero : flipFin2 0 = 1 := rfl
@[simp] lemma flipFin2_one : flipFin2 1 = 0 := rfl

lemma flipFin2_involutive (k : Fin 2) : flipFin2 (flipFin2 k) = k := by
  rcases fin2_cases k with rfl | rfl <;> rfl

def swapCoordsNet {F : Type*} {n : ℕ} (net : ModAddNet F n 2) : ModAddNet F n 2 :=
  { U := fun a k => net.U a (flipFin2 k)
    V := fun b k => net.V b (flipFin2 k)
    w := fun c k => net.w c (flipFin2 k)
    β := net.β }

lemma swapCoordsNet_score {F : Type*} [CommSemiring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (c a b : ZMod n) :
    (swapCoordsNet net).score c a b = net.score c a b := by
  unfold ModAddNet.score swapCoordsNet
  rw [sum_fin_two, sum_fin_two]
  dsimp [flipFin2]
  ring

lemma swapCoordsNet_generic {F : Type*} [CommRing F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (hg : IsGeneric net) :
    IsGeneric (swapCoordsNet net) where
  strict := fun a b c hne => by rw [swapCoordsNet_score, swapCoordsNet_score]; exact hg.strict a b c hne
  injU := fun k => hg.injU (flipFin2 k)
  injV := fun k => hg.injV (flipFin2 k)
  injW := fun k => hg.injW (flipFin2 k)
  injB := hg.injB
  noZero := fun a b k => hg.noZero a b (flipFin2 k)

/-- Translate inputs by `(a₀, b₀)` and output labels by `a₀ + b₀`. -/
def translateNet {F : Type*} {n m : ℕ} (a₀ b₀ : ZMod n) (net : ModAddNet F n m) :
    ModAddNet F n m :=
  { U := fun a => net.U (a + a₀)
    V := fun b => net.V (b + b₀)
    w := fun c => net.w (c + (a₀ + b₀))
    β := fun c => net.β (c + (a₀ + b₀)) }

lemma translateNet_score {F : Type*} [Semiring F] [LinearOrder F] {n m : ℕ}
    (a₀ b₀ : ZMod n) (net : ModAddNet F n m) (c a b : ZMod n) :
    (translateNet a₀ b₀ net).score c a b = net.score (c + (a₀ + b₀)) (a + a₀) (b + b₀) := rfl

lemma translateNet_generic {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (a₀ b₀ : ZMod n) (net : ModAddNet F n 2) (hg : IsGeneric net) :
    IsGeneric (translateNet a₀ b₀ net) where
  strict := by
    intro a b c hne
    rw [translateNet_score, translateNet_score]
    have hsum : (a + b) + (a₀ + b₀) = (a + a₀) + (b + b₀) := by ring
    rw [hsum]
    apply hg.strict
    rw [← hsum]
    exact fun h => hne (add_right_cancel h)
  injU := fun k x y h => add_right_cancel (hg.injU k h)
  injV := fun k x y h => add_right_cancel (hg.injV k h)
  injW := fun k x y h => add_right_cancel (hg.injW k h)
  injB := fun x y h => add_right_cancel (hg.injB h)
  noZero := fun a b k => hg.noZero (a + a₀) (b + b₀) k

/-- Multiply all three index sets by a unit `u` (`u * uInv = 1`). -/
def scaleNet {F : Type*} {n m : ℕ} (u : ZMod n) (net : ModAddNet F n m) :
    ModAddNet F n m :=
  { U := fun a => net.U (u * a)
    V := fun b => net.V (u * b)
    w := fun c => net.w (u * c)
    β := fun c => net.β (u * c) }

lemma scaleNet_score {F : Type*} [Semiring F] [LinearOrder F] {n m : ℕ}
    (u : ZMod n) (net : ModAddNet F n m) (c a b : ZMod n) :
    (scaleNet u net).score c a b = net.score (u * c) (u * a) (u * b) := rfl

lemma scaleNet_generic {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (u uInv : ZMod n) (hu : uInv * u = 1) (net : ModAddNet F n 2) (hg : IsGeneric net) :
    IsGeneric (scaleNet u net) := by
  have hinj_mul : Function.Injective (fun x : ZMod n => u * x) := by
    intro x y hxy
    dsimp only at hxy
    calc x = (uInv * u) * x := by rw [hu, one_mul]
      _ = uInv * (u * x) := by ring
      _ = uInv * (u * y) := by rw [hxy]
      _ = (uInv * u) * y := by ring
      _ = y := by rw [hu, one_mul]
  refine {
    strict := ?_
    injU := fun k x y h => hinj_mul (hg.injU k h)
    injV := fun k x y h => hinj_mul (hg.injV k h)
    injW := fun k x y h => hinj_mul (hg.injW k h)
    injB := fun x y h => hinj_mul (hg.injB h)
    noZero := fun a b k => hg.noZero (u * a) (u * b) k }
  intro a b c hne
  rw [scaleNet_score, scaleNet_score, mul_add]
  exact hg.strict (u * a) (u * b) (u * c) (fun h => hne (hinj_mul (h.trans (mul_add u a b).symm)))

/-- Every nonzero residue modulo a prime `p` has a multiplicative inverse. -/
lemma zmod_prime_exists_inv {p : ℕ} (hp : Nat.Prime p) (r : ZMod p) (hr : r ≠ 0) :
    ∃ rInv : ZMod p, rInv * r = 1 := by
  have hp2 : 2 ≤ p := hp.two_le
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 1 := ⟨p - 1, by omega⟩
  have hinj : Function.Injective (fun x : ZMod (k + 1) => x * r) := by
    intro x y hxy
    dsimp only at hxy
    by_contra hne
    let d : ZMod (k + 1) := x - y
    have hd_ne : d ≠ 0 := sub_ne_zero.mpr hne
    have hmul0 : d * r = 0 := by dsimp [d]; rw [sub_mul, hxy, sub_self]
    have hval0 : (d.val * r.val) % (k + 1) = 0 := congrArg Fin.val hmul0
    have hdvd : (k + 1) ∣ d.val * r.val := Nat.dvd_of_mod_eq_zero hval0
    rcases hp.dvd_mul.mp hdvd with hdd | hrd
    · have hd_pos : 0 < d.val := Nat.pos_of_ne_zero (fun h => hd_ne (Fin.ext h))
      exact Nat.not_le_of_gt d.isLt (Nat.le_of_dvd hd_pos hdd)
    · have hr_pos : 0 < r.val := Nat.pos_of_ne_zero (fun h => hr (Fin.ext h))
      exact Nat.not_le_of_gt r.isLt (Nat.le_of_dvd hr_pos hrd)
  exact Finite.injective_iff_surjective.mp hinj 1

/-! ## Section 1.2–1.4: Opposite-Quadrant Exclusion, Type A / Type B Dichotomy,
and Erdős–Szekeres Clique Bound (`R * S = n`) -/

/-- Type A shift: operand coordinates have the same strict ordering for shift `d`;
readout coordinates have opposite strict ordering. -/
def ShiftIsTypeA {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (d : ZMod n) : Prop :=
  (∀ a : ZMod n, 0 < (net.U (a + d) 0 - net.U a 0) * (net.U (a + d) 1 - net.U a 1)) ∧
  (∀ b : ZMod n, 0 < (net.V (b + d) 0 - net.V b 0) * (net.V (b + d) 1 - net.V b 1)) ∧
  (∀ c : ZMod n, (net.w (c + d) 0 - net.w c 0) * (net.w (c + d) 1 - net.w c 1) < 0)

/-- Type B shift: operand coordinates have opposite strict ordering for shift `d`;
readout coordinates have the same strict ordering. -/
def ShiftIsTypeB {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (d : ZMod n) : Prop :=
  (∀ a : ZMod n, (net.U (a + d) 0 - net.U a 0) * (net.U (a + d) 1 - net.U a 1) < 0) ∧
  (∀ b : ZMod n, (net.V (b + d) 0 - net.V b 0) * (net.V (b + d) 1 - net.V b 1) < 0) ∧
  (∀ c : ZMod n, 0 < (net.w (c + d) 0 - net.w c 0) * (net.w (c + d) 1 - net.w c 1))

/-- Every pair has Type A (global Type A network). -/
def AllShiftsTypeA {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) : Prop :=
  ∀ d : ZMod n, d ≠ 0 → ShiftIsTypeA net d

/-- Every pair has Type B (global Type B network). -/
def AllShiftsTypeB {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) : Prop :=
  ∀ d : ZMod n, d ≠ 0 → ShiftIsTypeB net d

private lemma add_ne_self_of_ne_zero {G : Type*} [AddCommGroup G] (x : G) {d : G} (hd : d ≠ 0) :
    x + d ≠ x := by
  intro h
  apply hd
  calc d = (x + d) - x := (add_sub_cancel_left x d).symm
    _ = x - x := by rw [h]
    _ = 0 := sub_self x

private lemma self_ne_add_of_ne_zero {G : Type*} [AddCommGroup G] (x : G) {d : G} (hd : d ≠ 0) :
    x ≠ x + d := fun h => add_ne_self_of_ne_zero x hd h.symm

private lemma cross_shift_dot_pos
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hsol : net.IsStrictSolution)
    (a b d : ZMod n) (hd : d ≠ 0) :
    let c := a + b
    0 < (net.w (c + d) 0 - net.w c 0) *
          (relu (net.U (a + d) 0 + net.V b 0) - relu (net.U a 0 + net.V b 0)) +
        (net.w (c + d) 1 - net.w c 1) *
          (relu (net.U (a + d) 1 + net.V b 1) - relu (net.U a 1 + net.V b 1)) := by
  intro c
  have h1 : net.score (c + d) a b < net.score c a b :=
    hsol a b (c + d) (add_ne_self_of_ne_zero c hd)
  have h2 : net.score c (a + d) b < net.score (c + d) (a + d) b := by
    have hsum : (a + d) + b = c + d := by dsimp [c]; ring
    rw [← hsum]
    exact hsol (a + d) b c (by rw [hsum]; exact self_ne_add_of_ne_zero c hd)
  unfold ModAddNet.score at h1 h2
  rw [sum_fin_two, sum_fin_two] at h1 h2
  linarith

/-- Opposite-quadrant exclusion between `Δw(c)` and `ΔU(a)` (holds even when ReLU clips one
or both coordinates of `Δh` to zero). -/
private lemma not_opposite_quadrant_U
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hg : IsGeneric net)
    (a c d : ZMod n) (hd : d ≠ 0) :
    ¬ ((net.w (c + d) 0 - net.w c 0) * (net.U (a + d) 0 - net.U a 0) < 0 ∧
       (net.w (c + d) 1 - net.w c 1) * (net.U (a + d) 1 - net.U a 1) < 0) := by
  rintro ⟨h0, h1⟩
  let b := c - a
  have hcb : a + b = c := by dsimp [b]; ring
  have hdot := cross_shift_dot_pos net hg.strict a b d hd
  dsimp only at hdot
  rw [hcb] at hdot
  let du0 := net.U (a + d) 0 - net.U a 0
  let du1 := net.U (a + d) 1 - net.U a 1
  let dh0 := relu (net.U (a + d) 0 + net.V b 0) - relu (net.U a 0 + net.V b 0)
  let dh1 := relu (net.U (a + d) 1 + net.V b 1) - relu (net.U a 1 + net.V b 1)
  have hdu0_ne : du0 ≠ 0 := sub_ne_zero.mpr fun h => hd (add_left_cancel ((hg.injU 0 h).trans (add_zero a).symm))
  have hdu1_ne : du1 ≠ 0 := sub_ne_zero.mpr fun h => hd (add_left_cancel ((hg.injU 1 h).trans (add_zero a).symm))
  have hm0 : 0 ≤ dh0 * du0 := by
    have := relu_sub_mul_nonneg (net.U a 0 + net.V b 0) (net.U (a + d) 0 + net.V b 0)
    have heq : (net.U (a + d) 0 + net.V b 0) - (net.U a 0 + net.V b 0) = du0 := by dsimp [du0]; ring
    rwa [heq] at this
  have hm1 : 0 ≤ dh1 * du1 := by
    have := relu_sub_mul_nonneg (net.U a 1 + net.V b 1) (net.U (a + d) 1 + net.V b 1)
    have heq : (net.U (a + d) 1 + net.V b 1) - (net.U a 1 + net.V b 1) = du1 := by dsimp [du1]; ring
    rwa [heq] at this
  have hterm0 : (net.w (c + d) 0 - net.w c 0) * dh0 ≤ 0 := by
    have hsq : 0 < du0 ^ 2 := sq_pos_of_ne_zero hdu0_ne
    have hprod : ((net.w (c + d) 0 - net.w c 0) * dh0) * du0 ^ 2 ≤ 0 := by
      have hid : ((net.w (c + d) 0 - net.w c 0) * dh0) * du0 ^ 2 =
          ((net.w (c + d) 0 - net.w c 0) * du0) * (dh0 * du0) := by ring
      rw [hid]
      exact mul_nonpos_of_nonpos_of_nonneg h0.le hm0
    exact nonpos_of_mul_nonpos_left hprod hsq
  have hterm1 : (net.w (c + d) 1 - net.w c 1) * dh1 ≤ 0 := by
    have hsq : 0 < du1 ^ 2 := sq_pos_of_ne_zero hdu1_ne
    have hprod : ((net.w (c + d) 1 - net.w c 1) * dh1) * du1 ^ 2 ≤ 0 := by
      have hid : ((net.w (c + d) 1 - net.w c 1) * dh1) * du1 ^ 2 =
          ((net.w (c + d) 1 - net.w c 1) * du1) * (dh1 * du1) := by ring
      rw [hid]
      exact mul_nonpos_of_nonpos_of_nonneg h1.le hm1
    exact nonpos_of_mul_nonpos_left hprod hsq
  linarith

private lemma not_opposite_quadrant_V
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hg : IsGeneric net)
    (b c d : ZMod n) (hd : d ≠ 0) :
    ¬ ((net.w (c + d) 0 - net.w c 0) * (net.V (b + d) 0 - net.V b 0) < 0 ∧
       (net.w (c + d) 1 - net.w c 1) * (net.V (b + d) 1 - net.V b 1) < 0) :=
  not_opposite_quadrant_U (swapOperandsNet net) (swapOperandsNet_generic net hg) b c d hd

/-- On a nonempty finite set `ZMod n` (`3 ≤ n`), an injective function's nonzero shift
differences hit both strict signs `+` and `-`. -/
private lemma shift_diff_both_signs
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (f : ZMod n → F) (hf : Function.Injective f) (d : ZMod n) (hd : d ≠ 0) :
    (∃ x : ZMod n, 0 < f (x + d) - f x) ∧ (∃ y : ZMod n, f (y + d) - f y < 0) := by
  let S : Finset F := Finset.univ.image f
  have hne : S.Nonempty := ⟨f 0, Finset.mem_image_of_mem f (Finset.mem_univ 0)⟩
  obtain ⟨xmin, _, hmin_eq⟩ := Finset.mem_image.mp (Finset.min'_mem S hne)
  obtain ⟨xmax, _, hmax_eq⟩ := Finset.mem_image.mp (Finset.max'_mem S hne)
  constructor
  · refine ⟨xmin, ?_⟩
    have hle : f xmin ≤ f (xmin + d) := by
      rw [hmin_eq]
      exact Finset.min'_le S _ (Finset.mem_image_of_mem f (Finset.mem_univ _))
    have hne_val : f xmin ≠ f (xmin + d) := fun h =>
      self_ne_add_of_ne_zero xmin hd (hf h)
    linarith [lt_of_le_of_ne hle hne_val]
  · refine ⟨xmax, ?_⟩
    have hge : f (xmax + d) ≤ f xmax := by
      rw [hmax_eq]
      exact Finset.le_max' S _ (Finset.mem_image_of_mem f (Finset.mem_univ _))
    have hne_val : f (xmax + d) ≠ f xmax := fun h =>
      add_ne_self_of_ne_zero xmax hd (hf h)
    linarith [lt_of_le_of_ne hge hne_val]

/-- Pure finite quadrant combinatorics on `{+,-}²`: if three families each hit both signs in
each coordinate, and `PW` is disjoint from the opposite quadrants of `PU ∪ PV`, then either
`PU, PV` lie in `{++, --}` and `PW` in `{+-, -+}` (Type A), or vice versa (Type B). -/
private lemma bool_quadrant_dichotomy
    (PU PV PW : Bool → Bool → Prop)
    (hU0t : ∃ b, PU true b) (hU0f : ∃ b, PU false b)
    (hU1t : ∃ a, PU a true) (hU1f : ∃ a, PU a false)
    (hV0t : ∃ b, PV true b) (hV0f : ∃ b, PV false b)
    (hV1t : ∃ a, PV a true) (hV1f : ∃ a, PV a false)
    (hW0t : ∃ b, PW true b) (hW0f : ∃ b, PW false b)
    (hW1t : ∃ a, PW a true) (hW1f : ∃ a, PW a false)
    (hUW : ∀ a b, PU a b → ¬ PW (!a) (!b))
    (hVW : ∀ a b, PV a b → ¬ PW (!a) (!b)) :
    ((∀ a b, PU a b → a = b) ∧ (∀ a b, PV a b → a = b) ∧ (∀ a b, PW a b → a ≠ b)) ∨
    ((∀ a b, PU a b → a ≠ b) ∧ (∀ a b, PV a b → a ≠ b) ∧ (∀ a b, PW a b → a = b)) := by
  obtain ⟨bu0t, hbu0t⟩ := hU0t; obtain ⟨bu0f, hbu0f⟩ := hU0f
  obtain ⟨au1t, hau1t⟩ := hU1t; obtain ⟨au1f, hau1f⟩ := hU1f
  obtain ⟨bv0t, hbv0t⟩ := hV0t; obtain ⟨bv0f, hbv0f⟩ := hV0f
  obtain ⟨av1t, hav1t⟩ := hV1t; obtain ⟨av1f, hav1f⟩ := hV1f
  obtain ⟨bw0t, hbw0t⟩ := hW0t; obtain ⟨bw0f, hbw0f⟩ := hW0f
  obtain ⟨aw1t, haw1t⟩ := hW1t; obtain ⟨aw1f, haw1f⟩ := hW1f
  cases bu0t <;> cases bu0f <;> cases au1t <;> cases au1f <;>
  cases bv0t <;> cases bv0f <;> cases av1t <;> cases av1f <;>
  cases bw0t <;> cases bw0f <;> cases aw1t <;> cases aw1f
  all_goals
    try (exfalso; exact hUW _ _ hbu0t (by simpa))
    try (exfalso; exact hUW _ _ hbu0f (by simpa))
    try (exfalso; exact hUW _ _ hau1t (by simpa))
    try (exfalso; exact hUW _ _ hau1f (by simpa))
    try (exfalso; exact hVW _ _ hbv0t (by simpa))
    try (exfalso; exact hVW _ _ hbv0f (by simpa))
    try (exfalso; exact hVW _ _ hav1t (by simpa))
    try (exfalso; exact hVW _ _ hav1f (by simpa))
  · -- PW hits (true,true) and (false,false) -> Type B
    right
    refine ⟨?_, ?_, ?_⟩
    · intro a b h; cases a <;> cases b <;> first | decide | (exfalso; exact hUW _ _ h (by simpa))
    · intro a b h; cases a <;> cases b <;> first | decide | (exfalso; exact hVW _ _ h (by simpa))
    · intro a b h
      cases a <;> cases b
      · rfl
      · exfalso; exact hUW _ _ hbu0t (by simpa using h)
      · exfalso; exact hUW _ _ hbu0f (by simpa using h)
      · rfl
  · -- PW hits (true,false) and (false,true) -> Type A
    left
    refine ⟨?_, ?_, ?_⟩
    · intro a b h; cases a <;> cases b <;> first | rfl | (exfalso; exact hUW _ _ h (by simpa))
    · intro a b h; cases a <;> cases b <;> first | rfl | (exfalso; exact hVW _ _ h (by simpa))
    · intro a b h
      cases a <;> cases b
      · exfalso; exact hUW _ _ hbu0t (by simpa using h)
      · decide
      · decide
      · exfalso; exact hUW _ _ hbu0f (by simpa using h)

/-- Every nonzero shift `d` in a generic width-2 strict solution is either Type A or Type B. -/
theorem shift_typeA_or_typeB
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (net : ModAddNet F n 2) (hg : IsGeneric net)
    (d : ZMod n) (hd : d ≠ 0) :
    ShiftIsTypeA net d ∨ ShiftIsTypeB net d := by
  let sgn (x : F) : Bool := decide (0 < x)
  have hsgn_ne : ∀ {x : F}, x ≠ 0 → ((sgn x = true ↔ 0 < x) ∧ (sgn x = false ↔ x < 0)) := by
    intro x hx
    dsimp [sgn]
    constructor
    · simp
    · simp only [decide_eq_false_iff_not, not_lt]
      exact ⟨fun h => lt_of_le_of_ne h hx, le_of_lt⟩
  have hprod_same : ∀ {x y : F}, x ≠ 0 → y ≠ 0 → sgn x = sgn y → 0 < x * y := by
    intro x y hx hy heq
    rcases Bool.eq_false_or_eq_true (sgn y) with hty | hfy
    · have hx' := (hsgn_ne hx).1.mp (heq.trans hty)
      have hy' := (hsgn_ne hy).1.mp hty
      exact mul_pos hx' hy'
    · have hx' := (hsgn_ne hx).2.mp (heq.trans hfy)
      have hy' := (hsgn_ne hy).2.mp hfy
      exact mul_pos_of_neg_of_neg hx' hy'
  have hprod_opp : ∀ {x y : F}, x ≠ 0 → y ≠ 0 → sgn x ≠ sgn y → x * y < 0 := by
    intro x y hx hy hne
    rcases Bool.eq_false_or_eq_true (sgn x) with htx | hfx <;>
    rcases Bool.eq_false_or_eq_true (sgn y) with hty | hfy
    · exfalso; exact hne (htx.trans hty.symm)
    · exact mul_neg_of_pos_of_neg ((hsgn_ne hx).1.mp htx) ((hsgn_ne hy).2.mp hfy)
    · exact mul_neg_of_neg_of_pos ((hsgn_ne hx).2.mp hfx) ((hsgn_ne hy).1.mp hty)
    · exfalso; exact hne (hfx.trans hfy.symm)
  let PU (b0 b1 : Bool) : Prop :=
    ∃ a : ZMod n, sgn (net.U (a + d) 0 - net.U a 0) = b0 ∧ sgn (net.U (a + d) 1 - net.U a 1) = b1
  let PV (b0 b1 : Bool) : Prop :=
    ∃ b : ZMod n, sgn (net.V (b + d) 0 - net.V b 0) = b0 ∧ sgn (net.V (b + d) 1 - net.V b 1) = b1
  let PW (b0 b1 : Bool) : Prop :=
    ∃ c : ZMod n, sgn (net.w (c + d) 0 - net.w c 0) = b0 ∧ sgn (net.w (c + d) 1 - net.w c 1) = b1
  have hne_diff : ∀ (f : ZMod n → F), Function.Injective f → ∀ x : ZMod n, f (x + d) - f x ≠ 0 :=
    fun f hf x => sub_ne_zero.mpr fun h => hd (add_left_cancel ((hf h).trans (add_zero x).symm))
  obtain ⟨⟨au0p, hau0p⟩, ⟨au0n, hau0n⟩⟩ := shift_diff_both_signs (fun a => net.U a 0) (hg.injU 0) d hd
  obtain ⟨⟨au1p, hau1p⟩, ⟨au1n, hau1n⟩⟩ := shift_diff_both_signs (fun a => net.U a 1) (hg.injU 1) d hd
  obtain ⟨⟨bv0p, hbv0p⟩, ⟨bv0n, hbv0n⟩⟩ := shift_diff_both_signs (fun b => net.V b 0) (hg.injV 0) d hd
  obtain ⟨⟨bv1p, hbv1p⟩, ⟨bv1n, hbv1n⟩⟩ := shift_diff_both_signs (fun b => net.V b 1) (hg.injV 1) d hd
  obtain ⟨⟨cw0p, hcw0p⟩, ⟨cw0n, hcw0n⟩⟩ := shift_diff_both_signs (fun c => net.w c 0) (hg.injW 0) d hd
  obtain ⟨⟨cw1p, hcw1p⟩, ⟨cw1n, hcw1n⟩⟩ := shift_diff_both_signs (fun c => net.w c 1) (hg.injW 1) d hd
  have hUW : ∀ b0 b1, PU b0 b1 → ¬ PW (!b0) (!b1) := by
    rintro b0 b1 ⟨a, ha0, ha1⟩ ⟨c, hc0, hc1⟩
    apply not_opposite_quadrant_U net hg a c d hd
    constructor
    · apply hprod_opp (hne_diff _ (hg.injW 0) c) (hne_diff _ (hg.injU 0) a)
      rw [hc0, ha0]; cases b0 <;> decide
    · apply hprod_opp (hne_diff _ (hg.injW 1) c) (hne_diff _ (hg.injU 1) a)
      rw [hc1, ha1]; cases b1 <;> decide
  have hVW : ∀ b0 b1, PV b0 b1 → ¬ PW (!b0) (!b1) := by
    rintro b0 b1 ⟨b, hb0, hb1⟩ ⟨c, hc0, hc1⟩
    apply not_opposite_quadrant_V net hg b c d hd
    constructor
    · apply hprod_opp (hne_diff _ (hg.injW 0) c) (hne_diff _ (hg.injV 0) b)
      rw [hc0, hb0]; cases b0 <;> decide
    · apply hprod_opp (hne_diff _ (hg.injW 1) c) (hne_diff _ (hg.injV 1) b)
      rw [hc1, hb1]; cases b1 <;> decide
  have hdich := bool_quadrant_dichotomy PU PV PW
    ⟨_, au0p, (hsgn_ne (hne_diff _ (hg.injU 0) au0p)).1.mpr hau0p, rfl⟩
    ⟨_, au0n, (hsgn_ne (hne_diff _ (hg.injU 0) au0n)).2.mpr hau0n, rfl⟩
    ⟨_, au1p, rfl, (hsgn_ne (hne_diff _ (hg.injU 1) au1p)).1.mpr hau1p⟩
    ⟨_, au1n, rfl, (hsgn_ne (hne_diff _ (hg.injU 1) au1n)).2.mpr hau1n⟩
    ⟨_, bv0p, (hsgn_ne (hne_diff _ (hg.injV 0) bv0p)).1.mpr hbv0p, rfl⟩
    ⟨_, bv0n, (hsgn_ne (hne_diff _ (hg.injV 0) bv0n)).2.mpr hbv0n, rfl⟩
    ⟨_, bv1p, rfl, (hsgn_ne (hne_diff _ (hg.injV 1) bv1p)).1.mpr hbv1p⟩
    ⟨_, bv1n, rfl, (hsgn_ne (hne_diff _ (hg.injV 1) bv1n)).2.mpr hbv1n⟩
    ⟨_, cw0p, (hsgn_ne (hne_diff _ (hg.injW 0) cw0p)).1.mpr hcw0p, rfl⟩
    ⟨_, cw0n, (hsgn_ne (hne_diff _ (hg.injW 0) cw0n)).2.mpr hcw0n, rfl⟩
    ⟨_, cw1p, rfl, (hsgn_ne (hne_diff _ (hg.injW 1) cw1p)).1.mpr hcw1p⟩
    ⟨_, cw1n, rfl, (hsgn_ne (hne_diff _ (hg.injW 1) cw1n)).2.mpr hcw1n⟩
    hUW hVW
  rcases hdich with ⟨hU, hV, hW⟩ | ⟨hU, hV, hW⟩
  · left
    refine ⟨fun a => hprod_same (hne_diff _ (hg.injU 0) a) (hne_diff _ (hg.injU 1) a) (hU _ _ ⟨a, rfl, rfl⟩),
            fun b => hprod_same (hne_diff _ (hg.injV 0) b) (hne_diff _ (hg.injV 1) b) (hV _ _ ⟨b, rfl, rfl⟩),
            fun c => hprod_opp  (hne_diff _ (hg.injW 0) c) (hne_diff _ (hg.injW 1) c) (hW _ _ ⟨c, rfl, rfl⟩)⟩
  · right
    refine ⟨fun a => hprod_opp  (hne_diff _ (hg.injU 0) a) (hne_diff _ (hg.injU 1) a) (hU _ _ ⟨a, rfl, rfl⟩),
            fun b => hprod_opp  (hne_diff _ (hg.injV 0) b) (hne_diff _ (hg.injV 1) b) (hV _ _ ⟨b, rfl, rfl⟩),
            fun c => hprod_same (hne_diff _ (hg.injW 0) c) (hne_diff _ (hg.injW 1) c) (hW _ _ ⟨c, rfl, rfl⟩)⟩

lemma shiftIsTypeA_neg {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (d : ZMod n) (h : ShiftIsTypeA net d) :
    ShiftIsTypeA net (-d) := by
  rcases h with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · have := hU (a - d)
    have heq : a - d + d = a := sub_add_cancel a d
    have ha : a + -d = a - d := (sub_eq_add_neg a d).symm
    rw [heq] at this; rw [ha]
    linarith [show (net.U (a - d) 0 - net.U a 0) * (net.U (a - d) 1 - net.U a 1) =
      (net.U a 0 - net.U (a - d) 0) * (net.U a 1 - net.U (a - d) 1) by ring]
  · have := hV (b - d)
    have heq : b - d + d = b := sub_add_cancel b d
    have hb : b + -d = b - d := (sub_eq_add_neg b d).symm
    rw [heq] at this; rw [hb]
    linarith [show (net.V (b - d) 0 - net.V b 0) * (net.V (b - d) 1 - net.V b 1) =
      (net.V b 0 - net.V (b - d) 0) * (net.V b 1 - net.V (b - d) 1) by ring]
  · have := hW (c - d)
    have heq : c - d + d = c := sub_add_cancel c d
    have hc : c + -d = c - d := (sub_eq_add_neg c d).symm
    rw [heq] at this; rw [hc]
    linarith [show (net.w (c - d) 0 - net.w c 0) * (net.w (c - d) 1 - net.w c 1) =
      (net.w c 0 - net.w (c - d) 0) * (net.w c 1 - net.w (c - d) 1) by ring]

/-- Erdős–Szekeres + translation clique theorem (`R * S = n`):
for prime `n`, every generic width-2 strict solution is globally Type A or globally Type B. -/
theorem prime_all_typeA_or_all_typeB
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (hn_prime : Nat.Prime n) (hn : 3 ≤ n)
    (net : ModAddNet F n 2) (hg : IsGeneric net) :
    AllShiftsTypeA net ∨ AllShiftsTypeB net := by
  have : NeZero n := ⟨hn_prime.ne_zero⟩
  let isAClique (A : Finset (ZMod n)) : Prop :=
    ∀ x ∈ A, ∀ y ∈ A, x ≠ y → 0 < (net.U y 0 - net.U x 0) * (net.U y 1 - net.U x 1)
  let isBClique (B : Finset (ZMod n)) : Prop :=
    ∀ x ∈ B, ∀ y ∈ B, x ≠ y → (net.U y 0 - net.U x 0) * (net.U y 1 - net.U x 1) < 0
  let allA := (Finset.univ : Finset (Finset (ZMod n))).filter (fun A => @decide (isAClique A) (Classical.propDecidable _))
  let allB := (Finset.univ : Finset (Finset (ZMod n))).filter (fun B => @decide (isBClique B) (Classical.propDecidable _))
  have hmemA : ∀ A, A ∈ allA ↔ isAClique A := by
    intro A; simp [allA]
  have hmemB : ∀ B, B ∈ allB ↔ isBClique B := by
    intro B; simp [allB]
  have hA0 : ({0} : Finset (ZMod n)) ∈ allA := by
    rw [hmemA]; intro x hx y hy hne; rw [Finset.mem_singleton] at hx hy; exfalso; exact hne (hx.trans hy.symm)
  have hB0 : ({0} : Finset (ZMod n)) ∈ allB := by
    rw [hmemB]; intro x hx y hy hne; rw [Finset.mem_singleton] at hx hy; exfalso; exact hne (hx.trans hy.symm)
  let R : ℕ := (allA.image Finset.card).max' ⟨1, Finset.mem_image.mpr ⟨{0}, hA0, rfl⟩⟩
  let S : ℕ := (allB.image Finset.card).max' ⟨1, Finset.mem_image.mpr ⟨{0}, hB0, rfl⟩⟩
  obtain ⟨Amax, hAmax_mem, hAmax_card⟩ :=
    Finset.mem_image.mp (Finset.max'_mem (allA.image Finset.card) _)
  obtain ⟨Bmax, hBmax_mem, hBmax_card⟩ :=
    Finset.mem_image.mp (Finset.max'_mem (allB.image Finset.card) _)
  have hAmax : isAClique Amax := (hmemA Amax).mp hAmax_mem
  have hBmax : isBClique Bmax := (hmemB Bmax).mp hBmax_mem
  -- Upper bound R * S ≤ n via injectivity of (a, b) ↦ a - b on Amax × Bmax
  have hRS_le : R * S ≤ n := by
    let φ : {a // a ∈ Amax} × {b // b ∈ Bmax} → ZMod n := fun p => p.1.1 - p.2.1
    have hφ_inj : Function.Injective φ := by
      rintro ⟨⟨a₁, ha₁⟩, ⟨b₁, hb₁⟩⟩ ⟨⟨a₂, ha₂⟩, ⟨b₂, hb₂⟩⟩ heq
      dsimp [φ] at heq
      by_cases ha_eq : a₁ = a₂
      · subst ha_eq
        have hb_eq : b₁ = b₂ := by
          have : a₁ - b₁ - (a₁ - b₂) = 0 := sub_eq_zero.mpr heq
          have h2 : b₂ - b₁ = 0 := by ring_nf at this ⊢; exact this
          exact (sub_eq_zero.mp h2).symm
        subst hb_eq; rfl
      · exfalso
        let d : ZMod n := a₂ - a₁
        have hd : d ≠ 0 := sub_ne_zero.mpr (Ne.symm ha_eq)
        have ha2_eq : a₂ = a₁ + d := by dsimp [d]; ring
        have hb2_eq : b₂ = b₁ + d := by
          dsimp [d]
          have : a₁ - b₁ = a₂ - b₂ := heq
          calc b₂ = a₂ - (a₁ - b₁) := by
                rw [this]; ring
            _ = b₁ + (a₂ - a₁) := by ring
        have hb_ne : b₁ ≠ b₂ := by
          rw [hb2_eq]
          exact self_ne_add_of_ne_zero b₁ hd
        have hposA : 0 < (net.U (a₁ + d) 0 - net.U a₁ 0) * (net.U (a₁ + d) 1 - net.U a₁ 1) := by
          rw [← ha2_eq]; exact hAmax a₁ ha₁ a₂ ha₂ ha_eq
        have hnegB : (net.U (b₁ + d) 0 - net.U b₁ 0) * (net.U (b₁ + d) 1 - net.U b₁ 1) < 0 := by
          rw [← hb2_eq]; exact hBmax b₁ hb₁ b₂ hb₂ hb_ne
        rcases shift_typeA_or_typeB net hg d hd with hTA | hTB
        · linarith [hTA.1 b₁]
        · linarith [hTB.1 a₁]
    have hcard := Fintype.card_le_of_injective φ hφ_inj
    rw [Fintype.card_prod, Fintype.card_coe, Fintype.card_coe, ZMod.card n,
      hAmax_card, hBmax_card] at hcard
    exact hcard
  -- Lower bound n ≤ R * S via Erdős–Szekeres ending-at-x lengths
  have hRS_ge : n ≤ R * S := by
    let endA (x : ZMod n) :=
      allA.filter (fun A => x ∈ A ∧ ∀ a ∈ A, net.U a 0 ≤ net.U x 0)
    let endB (x : ZMod n) :=
      allB.filter (fun B => x ∈ B ∧ ∀ b ∈ B, net.U b 0 ≤ net.U x 0)
    have hendA_ne : ∀ x : ZMod n, (endA x).Nonempty := by
      intro x
      refine ⟨{x}, Finset.mem_filter.mpr ⟨(hmemA {x}).mpr ?_,
        Finset.mem_singleton_self x, by simp⟩⟩
      intro u hu v hv hne
      rw [Finset.mem_singleton] at hu hv
      exfalso; exact hne (hu.trans hv.symm)
    have hendB_ne : ∀ x : ZMod n, (endB x).Nonempty := by
      intro x
      refine ⟨{x}, Finset.mem_filter.mpr ⟨(hmemB {x}).mpr ?_,
        Finset.mem_singleton_self x, by simp⟩⟩
      intro u hu v hv hne
      rw [Finset.mem_singleton] at hu hv
      exfalso; exact hne (hu.trans hv.symm)
    let lenA (x : ZMod n) : ℕ := ((endA x).image Finset.card).max' ((hendA_ne x).image _)
    let lenB (x : ZMod n) : ℕ := ((endB x).image Finset.card).max' ((hendB_ne x).image _)
    have hlenA_bounds : ∀ x, 1 ≤ lenA x ∧ lenA x ≤ R := by
      intro x
      constructor
      · have h1 : ({x} : Finset (ZMod n)) ∈ endA x := by
          refine Finset.mem_filter.mpr ⟨(hmemA {x}).mpr ?_,
            Finset.mem_singleton_self x, by simp⟩
          intro u hu v hv hne; rw [Finset.mem_singleton] at hu hv; exfalso; exact hne (hu.trans hv.symm)
        exact Finset.le_max' _ 1 (Finset.mem_image.mpr ⟨{x}, h1, Finset.card_singleton x⟩)
      · obtain ⟨A, hAmem, hAcard⟩ :=
          Finset.mem_image.mp (Finset.max'_mem ((endA x).image Finset.card) ((hendA_ne x).image _))
        dsimp [lenA]
        rw [← hAcard]
        exact Finset.le_max' _ _ (Finset.mem_image_of_mem _ (Finset.mem_filter.mp hAmem).1)
    have hlenB_bounds : ∀ x, 1 ≤ lenB x ∧ lenB x ≤ S := by
      intro x
      constructor
      · have h1 : ({x} : Finset (ZMod n)) ∈ endB x := by
          refine Finset.mem_filter.mpr ⟨(hmemB {x}).mpr ?_,
            Finset.mem_singleton_self x, by simp⟩
          intro u hu v hv hne; rw [Finset.mem_singleton] at hu hv; exfalso; exact hne (hu.trans hv.symm)
        exact Finset.le_max' _ 1 (Finset.mem_image.mpr ⟨{x}, h1, Finset.card_singleton x⟩)
      · obtain ⟨B, hBmem, hBcard⟩ :=
          Finset.mem_image.mp (Finset.max'_mem ((endB x).image Finset.card) ((hendB_ne x).image _))
        dsimp [lenB]
        rw [← hBcard]
        exact Finset.le_max' _ _ (Finset.mem_image_of_mem _ (Finset.mem_filter.mp hBmem).1)
    have hstep : ∀ x y : ZMod n, net.U x 0 < net.U y 0 →
        lenA x < lenA y ∨ lenB x < lenB y := by
      intro x y hxy0
      have hxy_ne : x ≠ y := fun h => by rw [h] at hxy0; exact lt_irrefl _ hxy0
      have hxy1_ne : net.U y 1 - net.U x 1 ≠ 0 :=
        sub_ne_zero.mpr fun h => hxy_ne (hg.injU 1 h.symm)
      rcases lt_or_gt_of_ne hxy1_ne with hlt1 | hgt1
      · -- U y 1 < U x 1 -> extend B-clique ending at x by y
        right
        obtain ⟨B, hBmem, hBcard⟩ :=
          Finset.mem_image.mp (Finset.max'_mem ((endB x).image Finset.card) ((hendB_ne x).image _))
        obtain ⟨hBall, hxB, hBle⟩ := Finset.mem_filter.mp hBmem
        have hBcl : isBClique B := (hmemB B).mp hBall
        have hy_not_B : y ∉ B := fun hyB => not_lt_of_ge (hBle y hyB) hxy0
        have hBy_mem : insert y B ∈ endB y := by
          refine Finset.mem_filter.mpr ⟨(hmemB (insert y B)).mpr ?_,
            Finset.mem_insert_self y B, ?_⟩
          · intro u hu v hv hne
            have hB_y : ∀ w ∈ B, net.U w 0 < net.U y 0 ∧ net.U y 1 < net.U w 1 := by
              intro w hw
              refine ⟨lt_of_le_of_lt (hBle w hw) hxy0, ?_⟩
              by_cases hwx : w = x
              · subst hwx; linarith
              · have hwx0 : net.U w 0 < net.U x 0 :=
                  lt_of_le_of_ne (hBle w hw) (fun h => hwx (hg.injU 0 h))
                have hprod := hBcl w hw x hxB hwx
                have : net.U x 1 < net.U w 1 := by
                  by_contra hge
                  have hle1 : net.U w 1 ≤ net.U x 1 := not_lt.mp hge
                  linarith [mul_nonneg (sub_pos.mpr hwx0).le (sub_nonneg.mpr hle1)]
                linarith
            rcases Finset.mem_insert.mp hu with huy | huB <;>
              rcases Finset.mem_insert.mp hv with hvy | hvB
            · exfalso; exact hne (huy.trans hvy.symm)
            · rw [huy]
              exact mul_neg_of_neg_of_pos (sub_neg.mpr (hB_y v hvB).1) (sub_pos.mpr (hB_y v hvB).2)
            · rw [hvy]
              exact mul_neg_of_pos_of_neg (sub_pos.mpr (hB_y u huB).1) (sub_neg.mpr (hB_y u huB).2)
            · exact hBcl u huB v hvB hne
          · intro b hb
            rcases Finset.mem_insert.mp hb with rfl | hbB
            · exact le_rfl
            · exact le_trans (hBle b hbB) hxy0.le
        have hcard_ins : (insert y B).card = lenB x + 1 := by
          dsimp [lenB]; rw [Finset.card_insert_of_notMem hy_not_B, hBcard]
        have hle_max : (insert y B).card ≤ lenB y :=
          Finset.le_max' _ _ (Finset.mem_image_of_mem _ hBy_mem)
        omega
      · -- U x 1 < U y 1 -> extend A-clique ending at x by y
        left
        obtain ⟨A, hAmem, hAcard⟩ :=
          Finset.mem_image.mp (Finset.max'_mem ((endA x).image Finset.card) ((hendA_ne x).image _))
        obtain ⟨hAall, hxA, hAle⟩ := Finset.mem_filter.mp hAmem
        have hAcl : isAClique A := (hmemA A).mp hAall
        have hy_not_A : y ∉ A := fun hyA => not_lt_of_ge (hAle y hyA) hxy0
        have hAy_mem : insert y A ∈ endA y := by
          refine Finset.mem_filter.mpr ⟨(hmemA (insert y A)).mpr ?_,
            Finset.mem_insert_self y A, ?_⟩
          · intro u hu v hv hne
            have hA_y : ∀ w ∈ A, net.U w 0 < net.U y 0 ∧ net.U w 1 < net.U y 1 := by
              intro w hw
              refine ⟨lt_of_le_of_lt (hAle w hw) hxy0, ?_⟩
              by_cases hwx : w = x
              · subst hwx; linarith
              · have hwx0 : net.U w 0 < net.U x 0 :=
                  lt_of_le_of_ne (hAle w hw) (fun h => hwx (hg.injU 0 h))
                have hprod := hAcl w hw x hxA hwx
                have : net.U w 1 < net.U x 1 := by
                  by_contra hge
                  have hge1 : net.U x 1 ≤ net.U w 1 := not_lt.mp hge
                  linarith [mul_nonpos_of_nonneg_of_nonpos (sub_pos.mpr hwx0).le (sub_nonpos.mpr hge1)]
                linarith
            rcases Finset.mem_insert.mp hu with huy | huA <;>
              rcases Finset.mem_insert.mp hv with hvy | hvA
            · exfalso; exact hne (huy.trans hvy.symm)
            · rw [huy]
              exact mul_pos_of_neg_of_neg (sub_neg.mpr (hA_y v hvA).1) (sub_neg.mpr (hA_y v hvA).2)
            · rw [hvy]
              exact mul_pos (sub_pos.mpr (hA_y u huA).1) (sub_pos.mpr (hA_y u huA).2)
            · exact hAcl u huA v hvA hne
          · intro a ha
            rcases Finset.mem_insert.mp ha with rfl | haA
            · exact le_rfl
            · exact le_trans (hAle a haA) hxy0.le
        have hcard_ins : (insert y A).card = lenA x + 1 := by
          dsimp [lenA]; rw [Finset.card_insert_of_notMem hy_not_A, hAcard]
        have hle_max : (insert y A).card ≤ lenA y :=
          Finset.le_max' _ _ (Finset.mem_image_of_mem _ hAy_mem)
        omega
    let ψ : ZMod n → Fin R × Fin S := fun x =>
      (⟨lenA x - 1, by have := hlenA_bounds x; omega⟩,
       ⟨lenB x - 1, by have := hlenB_bounds x; omega⟩)
    have hψ_inj : Function.Injective ψ := by
      intro x y heq
      by_contra hne
      have hAeq : lenA x = lenA y := by
        have hv : lenA x - 1 = lenA y - 1 := congrArg (fun p => p.1.val) heq
        have hx1 := (hlenA_bounds x).1; have hy1 := (hlenA_bounds y).1; omega
      have hBeq : lenB x = lenB y := by
        have hv : lenB x - 1 = lenB y - 1 := congrArg (fun p => p.2.val) heq
        have hx1 := (hlenB_bounds x).1; have hy1 := (hlenB_bounds y).1; omega
      rcases lt_or_gt_of_ne (fun h => hne (hg.injU 0 h)) with hlt | hgt
      · rcases hstep x y hlt with h | h <;> omega
      · rcases hstep y x hgt with h | h <;> omega
    have hcard := Fintype.card_le_of_injective ψ hψ_inj
    rw [ZMod.card n, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin] at hcard
    exact hcard
  have hRS_eq : R * S = n := le_antisymm hRS_le hRS_ge
  rcases hn_prime.eq_one_or_self_of_dvd R ⟨S, hRS_eq.symm⟩ with hR1 | hRn
  · -- R = 1, S = n -> Bmax = Finset.univ -> AllShiftsTypeB
    right
    have hSn : S = n := by rw [hR1, one_mul] at hRS_eq; exact hRS_eq
    have hBuniv : Bmax = Finset.univ :=
      Finset.eq_univ_of_card Bmax (hBmax_card.trans (hSn.trans (ZMod.card n).symm))
    intro d hd
    rcases shift_typeA_or_typeB net hg d hd with hTA | hTB
    · exfalso
      have h0d : (0 : ZMod n) ≠ 0 + d := fun h => hd ((zero_add d).symm.trans h.symm)
      have h1 := hBmax 0 (hBuniv ▸ Finset.mem_univ 0) (0 + d) (hBuniv ▸ Finset.mem_univ _) h0d
      linarith [hTA.1 0]
    · exact hTB
  · -- R = n -> Amax = Finset.univ -> AllShiftsTypeA
    left
    have hAuniv : Amax = Finset.univ :=
      Finset.eq_univ_of_card Amax (hAmax_card.trans (hRn.trans (ZMod.card n).symm))
    intro d hd
    rcases shift_typeA_or_typeB net hg d hd with hTA | hTB
    · exact hTA
    · exfalso
      have h0d : (0 : ZMod n) ≠ 0 + d := fun h => hd ((zero_add d).symm.trans h.symm)
      have h1 := hAmax 0 (hAuniv ▸ Finset.mem_univ 0) (0 + d) (hAuniv ▸ Finset.mem_univ _) h0d
      linarith [hTB.1 0]

/-! ## Section 2: Matching Averages, Projection Equation (1), Order Test, and One-Exception -/

/-- A cell `(a, b)` is **full** when both preactivations `X = U_{a,0} + V_{b,0}` and
`Y = U_{a,1} + V_{b,1}` are strictly positive. -/
def IsFullCell {F : Type*} [Ring F] [LinearOrder F] {n : ℕ}
    (net : ModAddNet F n 2) (a b : ZMod n) : Prop :=
  0 < net.U a 0 + net.V b 0 ∧ 0 < net.U a 1 + net.V b 1

/-- Every additive scalar `f(a) + g(b) + b₀` has the exact same sum across every class
matching `{(a, c - a) | a ∈ ℤ/nℤ}`. -/
theorem additive_matching_sum_eq {F : Type*} [AddCommGroup F] {n : ℕ} [NeZero n]
    (f g : ZMod n → F) (b₀ : F) (c₁ c₂ : ZMod n) :
    (∑ a : ZMod n, (f a + g (c₁ - a) + b₀)) = ∑ a : ZMod n, (f a + g (c₂ - a) + b₀) := by
  simp only [Finset.sum_add_distrib]
  congr 2
  have hbij : ∀ c : ZMod n, (∑ a : ZMod n, g (c - a)) = ∑ b : ZMod n, g b := by
    intro c
    exact Equiv.sum_comp (Equiv.subLeft c) g
  rw [hbij c₁, hbij c₂]

/-- Order Test (`Section 2`): if comparisons of anchor `c` against both `c + d` and `c - d`
satisfy Equation (1) with positive ratios `λPos, λNeg > 0`, then `(λPos - λNeg)` is nonzero
and `η * (λPos - λNeg) * s * (U_{a+d,1} - U_{a,1}) > 0` for every full-row step `a → a + d`
(and identically for `V` on full-column steps `b → b + d`). -/
theorem order_test_diff_pos
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2)
    (η s lamPos lamNeg : F) (d a : ZMod n)
    (hPos : 0 < η * ((net.U a 0 - lamPos * s * net.U a 1) -
                     (net.U (a + d) 0 - lamPos * s * net.U (a + d) 1)))
    (hNeg : 0 < η * ((net.U (a + d) 0 - lamNeg * s * net.U (a + d) 1) -
                     (net.U a 0 - lamNeg * s * net.U a 1))) :
    0 < η * (lamPos - lamNeg) * s * (net.U (a + d) 1 - net.U a 1) := by
  linarith [show η * ((net.U a 0 - lamPos * s * net.U a 1) -
                      (net.U (a + d) 0 - lamPos * s * net.U (a + d) 1)) +
                 η * ((net.U (a + d) 0 - lamNeg * s * net.U (a + d) 1) -
                      (net.U a 0 - lamNeg * s * net.U a 1)) =
                 η * (lamPos - lamNeg) * s * (net.U (a + d) 1 - net.U a 1) by ring]

/-- One-Exception Lemma (`Section 2`): if `n ≥ 4`, anchor `c = 0` has `(0, 0)` as its sole
non-full cell (so every `a ≠ 0` is a full anchor row), and Equation (1) holds for every
nonzero shift `d ≠ 0`, contradiction! -/
theorem one_exception_contradiction
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 4 ≤ n) (net : ModAddNet F n 2)
    (η s : F)
    (hs_align : ∀ x y : ZMod n, x ≠ y →
      0 < (net.U y 0 - net.U x 0) * (s * (net.U y 1 - net.U x 1)))
    (hEq1 : ∀ d : ZMod n, d ≠ 0 → ∃ lamD : F, 0 < lamD ∧
      ∀ a : ZMod n, a ≠ 0 →
        0 < η * ((net.U a 0 - lamD * s * net.U a 1) -
                 (net.U (a + d) 0 - lamD * s * net.U (a + d) 1))) :
    False := by
  by_cases hn4 : n = 4
  · subst hn4
    have hd2 : (2 : ZMod 4) ≠ 0 := by decide
    obtain ⟨lam2, _, h2⟩ := hEq1 2 hd2
    have h13 := h2 1 (by decide)
    have h31 := h2 3 (by decide)
    have h12 : (1 : ZMod 4) + 2 = 3 := by decide
    have h32 : (3 : ZMod 4) + 2 = 1 := by decide
    rw [h12] at h13
    rw [h32] at h31
    linarith
  · have hn5 : 5 ≤ n := by omega
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 5 := ⟨n - 5, by omega⟩
    let mkZ (m : ℕ) (hm : m < k + 5) : ZMod (k + 5) := ⟨m, hm⟩
    have h1_ne : (1 : ZMod (k + 5)) ≠ 0 := one_ne_zero_zmod (by omega)
    have hm1_ne : (-1 : ZMod (k + 5)) ≠ 0 := neg_ne_zero.mpr h1_ne
    obtain ⟨lam1, _, hStep1⟩ := hEq1 1 h1_ne
    obtain ⟨lamm1, _, hStepm1⟩ := hEq1 (-1) hm1_ne
    have h_consec_same_sign : ∀ (i : ℕ) (hi1 : 1 ≤ i) (hi2 : i + 1 < k + 5),
        0 < (η * (lam1 - lamm1)) * (net.U (mkZ (i + 1) hi2) 0 - net.U (mkZ i (by omega)) 0) := by
      intro i hi1 hi2
      let ai : ZMod (k + 5) := mkZ i (by omega)
      have hai_ne : ai ≠ 0 := fun h => by
        have hv : i = 0 := congrArg Fin.val h; omega
      have hai1_eq : ai + 1 = mkZ (i + 1) hi2 := by
        apply Fin.ext
        have h1lt : (1 : ℕ) < k + 5 := by omega
        have h1val : ((1 : ZMod (k + 5)).val) = 1 := Nat.mod_eq_of_lt h1lt
        change (ai.val + (1 : ZMod (k + 5)).val) % (k + 5) = i + 1
        rw [h1val]
        exact Nat.mod_eq_of_lt hi2
      have hai1_ne : ai + 1 ≠ 0 := by
        rw [hai1_eq]; intro h; have hv : i + 1 = 0 := congrArg Fin.val h; omega
      have hp := hStep1 ai hai_ne
      have hn' := hStepm1 (ai + 1) hai1_ne
      have hback : (ai + 1) + (-1 : ZMod (k + 5)) = ai := by ring
      rw [hback] at hn'
      have hot := order_test_diff_pos net η s lam1 lamm1 1 ai hp hn'
      have halign := hs_align ai (ai + 1) (self_ne_add_of_ne_zero ai h1_ne)
      rw [hai1_eq] at hot halign
      have hsq : 0 < (s * (net.U (mkZ (i + 1) hi2) 1 - net.U ai 1)) ^ 2 := by
        apply sq_pos_of_ne_zero
        intro hz; rw [hz, mul_zero] at halign; exact lt_irrefl _ halign
      have hmul : 0 < ((η * (lam1 - lamm1)) * (net.U (mkZ (i + 1) hi2) 0 - net.U ai 0)) *
          (s * (net.U (mkZ (i + 1) hi2) 1 - net.U ai 1)) ^ 2 := by
        have hid : ((η * (lam1 - lamm1)) * (net.U (mkZ (i + 1) hi2) 0 - net.U ai 0)) *
            (s * (net.U (mkZ (i + 1) hi2) 1 - net.U ai 1)) ^ 2 =
            (η * (lam1 - lamm1) * s * (net.U (mkZ (i + 1) hi2) 1 - net.U ai 1)) *
            ((net.U (mkZ (i + 1) hi2) 0 - net.U ai 0) *
              (s * (net.U (mkZ (i + 1) hi2) 1 - net.U ai 1))) := by ring
        rw [hid]
        exact mul_pos hot halign
      exact pos_of_mul_pos_left hmul hsq.le
    have h_mono : ∀ (m : ℕ) (hm2 : 2 ≤ m) (hmlt : m < k + 5),
        0 < (η * (lam1 - lamm1)) * (net.U (mkZ m hmlt) 0 - net.U (mkZ 1 (by omega)) 0) := by
      intro m hm2 hmlt
      induction m with
      | zero => omega
      | succ r ih =>
        by_cases hr1 : r = 1
        · subst hr1; exact h_consec_same_sign 1 le_rfl hmlt
        · have hr2 : 2 ≤ r := by omega
          have h1 := ih hr2 (by omega)
          have h2 := h_consec_same_sign r (by omega) hmlt
          linarith [show (η * (lam1 - lamm1)) * (net.U (mkZ (r + 1) hmlt) 0 - net.U (mkZ 1 (by omega)) 0) =
            (η * (lam1 - lamm1)) * (net.U (mkZ r (by omega)) 0 - net.U (mkZ 1 (by omega)) 0) +
            (η * (lam1 - lamm1)) * (net.U (mkZ (r + 1) hmlt) 0 - net.U (mkZ r (by omega)) 0) by ring]
    have h13_sign := h_mono 3 (by omega) (by omega)
    have h1last_sign := h_mono (k + 4) (by omega) (by omega)
    have hsame_3_last :
        0 < (net.U (mkZ 3 (by omega)) 0 - net.U (mkZ 1 (by omega)) 0) *
            (net.U (mkZ (k + 4) (by omega)) 0 - net.U (mkZ 1 (by omega)) 0) := by
      have hc_ne : η * (lam1 - lamm1) ≠ 0 := fun hz => by rw [hz, zero_mul] at h13_sign; exact lt_irrefl _ h13_sign
      have hsq : 0 < (η * (lam1 - lamm1)) ^ 2 := sq_pos_of_ne_zero hc_ne
      have hprod := mul_pos h13_sign h1last_sign
      have hid : ((η * (lam1 - lamm1)) * (net.U (mkZ 3 (by omega)) 0 - net.U (mkZ 1 (by omega)) 0)) *
          ((η * (lam1 - lamm1)) * (net.U (mkZ (k + 4) (by omega)) 0 - net.U (mkZ 1 (by omega)) 0)) =
          ((net.U (mkZ 3 (by omega)) 0 - net.U (mkZ 1 (by omega)) 0) *
           (net.U (mkZ (k + 4) (by omega)) 0 - net.U (mkZ 1 (by omega)) 0)) *
          (η * (lam1 - lamm1)) ^ 2 := by ring
      rw [hid] at hprod
      exact pos_of_mul_pos_left hprod hsq.le
    let d2 : ZMod (k + 5) := mkZ 2 (by omega)
    have hd2_ne : d2 ≠ 0 := fun h => by have hv : 2 = 0 := congrArg Fin.val h; omega
    have hmd2_ne : -d2 ≠ 0 := neg_ne_zero.mpr hd2_ne
    obtain ⟨lam2, _, hStep2⟩ := hEq1 d2 hd2_ne
    obtain ⟨lamm2, _, hStepm2⟩ := hEq1 (-d2) hmd2_ne
    have h_step2_sign : ∀ (a : ZMod (k + 5)), a ≠ 0 → a + d2 ≠ 0 →
        0 < (η * (lam2 - lamm2)) * (net.U (a + d2) 0 - net.U a 0) := by
      intro a ha had
      have hp := hStep2 a ha
      have hn' := hStepm2 (a + d2) had
      have hback : (a + d2) + (-d2) = a := by ring
      rw [hback] at hn'
      have hot := order_test_diff_pos net η s lam2 lamm2 d2 a hp hn'
      have halign := hs_align a (a + d2) (self_ne_add_of_ne_zero a hd2_ne)
      have hsq : 0 < (s * (net.U (a + d2) 1 - net.U a 1)) ^ 2 := by
        apply sq_pos_of_ne_zero
        intro hz; rw [hz, mul_zero] at halign; exact lt_irrefl _ halign
      have hmul : 0 < ((η * (lam2 - lamm2)) * (net.U (a + d2) 0 - net.U a 0)) *
          (s * (net.U (a + d2) 1 - net.U a 1)) ^ 2 := by
        have hid : ((η * (lam2 - lamm2)) * (net.U (a + d2) 0 - net.U a 0)) *
            (s * (net.U (a + d2) 1 - net.U a 1)) ^ 2 =
            (η * (lam2 - lamm2) * s * (net.U (a + d2) 1 - net.U a 1)) *
            ((net.U (a + d2) 0 - net.U a 0) * (s * (net.U (a + d2) 1 - net.U a 1))) := by ring
        rw [hid]
        exact mul_pos hot halign
      exact pos_of_mul_pos_left hmul hsq.le
    have ha1_eq : mkZ 1 (by omega) + d2 = mkZ 3 (by omega) := by
      apply Fin.ext; change (1 + 2) % (k + 5) = 3; exact Nat.mod_eq_of_lt (by omega)
    have halast_eq : mkZ (k + 4) (by omega) + d2 = mkZ 1 (by omega) := by
      apply Fin.ext; change (k + 4 + 2) % (k + 5) = 1
      have : k + 4 + 2 = 1 + (k + 5) := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have hsA := h_step2_sign (mkZ 1 (by omega))
      (fun h => by have hv : 1 = 0 := congrArg Fin.val h; omega)
      (by rw [ha1_eq]; intro h; have hv : 3 = 0 := congrArg Fin.val h; omega)
    have hsB := h_step2_sign (mkZ (k + 4) (by omega))
      (fun h => by have hv : k + 4 = 0 := congrArg Fin.val h; omega)
      (by rw [halast_eq]; intro h; have hv : 1 = 0 := congrArg Fin.val h; omega)
    rw [ha1_eq] at hsA
    rw [halast_eq] at hsB
    have hprod2 := mul_pos hsA hsB
    have hc2_ne : η * (lam2 - lamm2) ≠ 0 := fun hz => by rw [hz, zero_mul] at hsA; exact lt_irrefl _ hsA
    have hsq2 : 0 < (η * (lam2 - lamm2)) ^ 2 := sq_pos_of_ne_zero hc2_ne
    have hid2 : ((η * (lam2 - lamm2)) * (net.U (mkZ 3 (by omega)) 0 - net.U (mkZ 1 (by omega)) 0)) *
        ((η * (lam2 - lamm2)) * (net.U (mkZ 1 (by omega)) 0 - net.U (mkZ (k + 4) (by omega)) 0)) =
        (- ((net.U (mkZ 3 (by omega)) 0 - net.U (mkZ 1 (by omega)) 0) *
            (net.U (mkZ (k + 4) (by omega)) 0 - net.U (mkZ 1 (by omega)) 0))) *
        (η * (lam2 - lamm2)) ^ 2 := by ring
    rw [hid2] at hprod2
    have hopp := pos_of_mul_pos_left hprod2 hsq2.le
    linarith

/-! ## Shared Helpers for Sections 3, 4, 5, and 6 -/

private lemma zmod3_cases (x : ZMod 3) : x = 0 ∨ x = 1 ∨ x = 2 := by
  rcases x with ⟨v, hv⟩
  change v < 3 at hv
  have : v = 0 ∨ v = 1 ∨ v = 2 := by omega
  rcases this with rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr rfl)

private lemma zmod4_cases (x : ZMod 4) : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 := by
  rcases x with ⟨v, hv⟩
  change v < 4 at hv
  have : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))
  · exact Or.inr (Or.inr (Or.inr rfl))

private lemma zmod5_cases (x : ZMod 5) : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 ∨ x = 4 := by
  rcases x with ⟨v, hv⟩
  change v < 5 at hv
  have : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr (Or.inl rfl))
  · exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr rfl)))

private lemma finset_sum_pos {F α : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    [DecidableEq α] {S : Finset α} (hne : S.Nonempty) {f : α → F} (hf : ∀ x ∈ S, 0 < f x) :
    0 < ∑ x ∈ S, f x := by
  induction S using Finset.induction_on with
  | empty => simp at hne
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha]
    by_cases hs : s.Nonempty
    · exact add_pos (hf a (Finset.mem_insert_self a s))
        (ih hs (fun x hx => hf x (Finset.mem_insert_of_mem hx)))
    · rw [Finset.not_nonempty_iff_eq_empty.mp hs, Finset.sum_empty, add_zero]
      exact hf a (Finset.mem_insert_self a _)

private lemma matching_sum_sign_contradiction
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n]
    (f g : ZMod n → F) (b₀ : F) (cPos cNeg : ZMod n)
    (hPos : ∀ a : ZMod n, 0 < f a + g (cPos - a) + b₀)
    (hNeg : ∀ a : ZMod n, f a + g (cNeg - a) + b₀ < 0) : False := by
  have hne : (Finset.univ : Finset (ZMod n)).Nonempty := ⟨0, Finset.mem_univ 0⟩
  have hs1 : 0 < ∑ a : ZMod n, (f a + g (cPos - a) + b₀) :=
    finset_sum_pos hne (fun a _ => hPos a)
  have hs2 : 0 < ∑ a : ZMod n, -(f a + g (cNeg - a) + b₀) :=
    finset_sum_pos hne (fun a _ => neg_pos.mpr (hNeg a))
  rw [Finset.sum_neg_distrib] at hs2
  have heq := additive_matching_sum_eq f g b₀ cPos cNeg
  linarith

private lemma lt_iff_of_mul_pos {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {a b c d : F} (h : 0 < (b - a) * (d - c)) : a < b ↔ c < d := by
  constructor <;> intro hlt
  · by_contra hge
    have hle : d - c ≤ 0 := sub_nonpos.mpr (not_lt.mp hge)
    linarith [mul_nonpos_of_nonneg_of_nonpos (sub_pos.mpr hlt).le hle]
  · by_contra hge
    have hle : b - a ≤ 0 := sub_nonpos.mpr (not_lt.mp hge)
    linarith [mul_nonpos_of_nonpos_of_nonneg hle (sub_pos.mpr hlt).le]

private lemma lt_iff_of_mul_neg {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {a b c d : F} (h : (b - a) * (d - c) < 0) : a < b ↔ d < c := by
  constructor <;> intro hlt
  · by_contra hge
    have hle : 0 ≤ d - c := sub_nonneg.mpr (not_lt.mp hge)
    linarith [mul_nonneg (sub_pos.mpr hlt).le hle]
  · by_contra hge
    have hle : b - a ≤ 0 := sub_nonpos.mpr (not_lt.mp hge)
    linarith [mul_nonneg_of_nonpos_of_nonpos hle (sub_neg.mpr hlt).le]

private lemma exists_argmin_zmod {F : Type*} [LinearOrder F] {n : ℕ} [NeZero n]
    (f : ZMod n → F) (hf : Function.Injective f) :
    ∃ x₀ : ZMod n, ∀ x : ZMod n, x ≠ x₀ → f x₀ < f x := by
  let S := Finset.univ.image f
  have hne : S.Nonempty := ⟨f 0, Finset.mem_image_of_mem f (Finset.mem_univ 0)⟩
  obtain ⟨x₀, _, hx₀⟩ := Finset.mem_image.mp (Finset.min'_mem S hne)
  refine ⟨x₀, fun x hx => lt_of_le_of_ne ?_ (fun h => hx (hf h.symm))⟩
  rw [hx₀]
  exact Finset.min'_le S (f x) (Finset.mem_image_of_mem f (Finset.mem_univ x))

private lemma exists_argmax_zmod {F : Type*} [LinearOrder F] {n : ℕ} [NeZero n]
    (f : ZMod n → F) (hf : Function.Injective f) :
    ∃ x₀ : ZMod n, ∀ x : ZMod n, x ≠ x₀ → f x < f x₀ := by
  let S := Finset.univ.image f
  have hne : S.Nonempty := ⟨f 0, Finset.mem_image_of_mem f (Finset.mem_univ 0)⟩
  obtain ⟨x₀, _, hx₀⟩ := Finset.mem_image.mp (Finset.max'_mem S hne)
  refine ⟨x₀, fun x hx => lt_of_le_of_ne ?_ (fun h => hx (hf h))⟩
  rw [hx₀]
  exact Finset.le_max' S (f x) (Finset.mem_image_of_mem f (Finset.mem_univ x))

/-! ### Symmetry Invariance of `AllShiftsTypeA` and `AllShiftsTypeB` -/

private lemma swapOperandsNet_typeA {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) :
    AllShiftsTypeA (swapOperandsNet net) :=
  fun d hd => ⟨(hA d hd).2.1, (hA d hd).1, (hA d hd).2.2⟩

private lemma swapOperandsNet_typeB {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) :
    AllShiftsTypeB (swapOperandsNet net) :=
  fun d hd => ⟨(hB d hd).2.1, (hB d hd).1, (hB d hd).2.2⟩

private lemma swapCoordsNet_typeA {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) :
    AllShiftsTypeA (swapCoordsNet net) := by
  intro d hd
  rcases hA d hd with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hU a
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hV b
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hW c

private lemma swapCoordsNet_typeB {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) :
    AllShiftsTypeB (swapCoordsNet net) := by
  intro d hd
  rcases hB d hd with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hU a
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hV b
  · dsimp [swapCoordsNet]; rw [mul_comm]; exact hW c

private lemma translateNet_typeA {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (a₀ b₀ : ZMod n) (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) :
    AllShiftsTypeA (translateNet a₀ b₀ net) := by
  intro d hd
  rcases hA d hd with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [translateNet]
    have : a + d + a₀ = (a + a₀) + d := by ring
    rw [this]; exact hU (a + a₀)
  · dsimp [translateNet]
    have : b + d + b₀ = (b + b₀) + d := by ring
    rw [this]; exact hV (b + b₀)
  · dsimp [translateNet]
    have : c + d + (a₀ + b₀) = (c + (a₀ + b₀)) + d := by ring
    rw [this]; exact hW (c + (a₀ + b₀))

private lemma translateNet_typeB {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (a₀ b₀ : ZMod n) (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) :
    AllShiftsTypeB (translateNet a₀ b₀ net) := by
  intro d hd
  rcases hB d hd with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [translateNet]
    have : a + d + a₀ = (a + a₀) + d := by ring
    rw [this]; exact hU (a + a₀)
  · dsimp [translateNet]
    have : b + d + b₀ = (b + b₀) + d := by ring
    rw [this]; exact hV (b + b₀)
  · dsimp [translateNet]
    have : c + d + (a₀ + b₀) = (c + (a₀ + b₀)) + d := by ring
    rw [this]; exact hW (c + (a₀ + b₀))

private lemma scaleNet_typeA {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (u uInv : ZMod n) (hu : uInv * u = 1) (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) :
    AllShiftsTypeA (scaleNet u net) := by
  intro d hd
  have hud : u * d ≠ 0 := by
    intro h
    apply hd
    calc d = (uInv * u) * d := by rw [hu, one_mul]
      _ = uInv * (u * d) := by ring
      _ = 0 := by rw [h, mul_zero]
  rcases hA (u * d) hud with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [scaleNet]; rw [mul_add]; exact hU (u * a)
  · dsimp [scaleNet]; rw [mul_add]; exact hV (u * b)
  · dsimp [scaleNet]; rw [mul_add]; exact hW (u * c)

private lemma scaleNet_typeB {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (u uInv : ZMod n) (hu : uInv * u = 1) (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) :
    AllShiftsTypeB (scaleNet u net) := by
  intro d hd
  have hud : u * d ≠ 0 := by
    intro h
    apply hd
    calc d = (uInv * u) * d := by rw [hu, one_mul]
      _ = uInv * (u * d) := by ring
      _ = 0 := by rw [h, mul_zero]
  rcases hB (u * d) hud with ⟨hU, hV, hW⟩
  refine ⟨fun a => ?_, fun b => ?_, fun c => ?_⟩
  · dsimp [scaleNet]; rw [mul_add]; exact hU (u * a)
  · dsimp [scaleNet]; rw [mul_add]; exact hV (u * b)
  · dsimp [scaleNet]; rw [mul_add]; exact hW (u * c)

/-! ## Section 3: Exclusion of Global Type A (`∀ n ≥ 3`, including "A at three") -/

private lemma typeA_U_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) {a a' : ZMod n} (hne : a ≠ a') :
    net.U a 0 < net.U a' 0 ↔ net.U a 1 < net.U a' 1 := by
  have hd : a' - a ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have h := (hA (a' - a) hd).1 a
  have heq : a + (a' - a) = a' := add_sub_cancel a a'
  rw [heq] at h
  exact lt_iff_of_mul_pos h

private lemma typeA_V_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) {b b' : ZMod n} (hne : b ≠ b') :
    net.V b 0 < net.V b' 0 ↔ net.V b 1 < net.V b' 1 :=
  typeA_U_lt_iff (swapOperandsNet net) (swapOperandsNet_typeA net hA) hne

private lemma typeA_W_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hA : AllShiftsTypeA net) {i j : ZMod n} (hne : i ≠ j) :
    net.w i 0 < net.w j 0 ↔ net.w j 1 < net.w i 1 := by
  have hd : j - i ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have h := (hA (j - i) hd).2.2 i
  have heq : i + (j - i) = j := add_sub_cancel i j
  rw [heq] at h
  exact lt_iff_of_mul_neg h

/-- Lemma 3.1 (`Section 3`): for `w_{i,0} < w_{j,0}` with `β_j < β_i`, class `j` always has
`X > 0` and class `i` has at least one cell with `Y < 0`. -/
private lemma typeA_pair_decreasing_bias
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (net : ModAddNet F n 2) (hg : IsGeneric net) (hA : AllShiftsTypeA net)
    {i j : ZMod n} (hw : net.w i 0 < net.w j 0) (hβ : net.β j < net.β i) :
    (∀ a b : ZMod n, a + b = j → 0 < net.U a 0 + net.V b 0) ∧
    (∃ a : ZMod n, net.U a 1 + net.V (i - a) 1 < 0) := by
  have hij : i ≠ j := fun h => by rw [h] at hw; exact lt_irrefl _ hw
  have hw1 : net.w j 1 < net.w i 1 := (typeA_W_lt_iff net hA hij).mp hw
  let α := net.w j 0 - net.w i 0
  let γ := net.w i 1 - net.w j 1
  have hα : 0 < α := sub_pos.mpr hw
  have hγ : 0 < γ := sub_pos.mpr hw1
  have hXpos : ∀ a b : ZMod n, a + b = j → 0 < net.U a 0 + net.V b 0 := by
    intro a b hab
    by_contra hle
    have hx0 : relu (net.U a 0 + net.V b 0) = 0 := relu_of_nonpos (not_lt.mp hle)
    have hwin := hg.strict a b i (by rw [hab]; exact hij)
    rw [hab] at hwin
    unfold ModAddNet.score at hwin
    rw [sum_fin_two, sum_fin_two, hx0] at hwin
    have hy_nn : 0 ≤ relu (net.U a 1 + net.V b 1) := relu_nonneg _
    have hγy : 0 ≤ γ * relu (net.U a 1 + net.V b 1) := mul_nonneg hγ.le hy_nn
    dsimp [γ] at hγy
    linarith
  refine ⟨hXpos, ?_⟩
  by_contra hnoY
  have hallY : ∀ a : ZMod n, 0 < net.U a 1 + net.V (i - a) 1 := by
    intro a
    by_contra hle
    have hlt : net.U a 1 + net.V (i - a) 1 < 0 :=
      lt_of_le_of_ne (not_lt.mp hle) (hg.noZero a (i - a) 1)
    exact hnoY ⟨a, hlt⟩
  let f (a : ZMod n) : F := α * net.U a 0 - γ * net.U a 1
  let g (b : ZMod n) : F := α * net.V b 0 - γ * net.V b 1
  let b₀ : F := net.β j - net.β i
  apply matching_sum_sign_contradiction f g b₀ j i
  · intro a
    have hab : a + (j - a) = j := add_sub_cancel a j
    have hx_eq : relu (net.U a 0 + net.V (j - a) 0) = net.U a 0 + net.V (j - a) 0 :=
      relu_of_nonneg (hXpos a (j - a) hab).le
    have hy_le : net.U a 1 + net.V (j - a) 1 ≤ relu (net.U a 1 + net.V (j - a) 1) := le_relu _
    have hwin := hg.strict a (j - a) i (by rw [hab]; exact hij)
    rw [hab] at hwin
    unfold ModAddNet.score at hwin
    rw [sum_fin_two, sum_fin_two, hx_eq] at hwin
    have hγ_le : γ * (net.U a 1 + net.V (j - a) 1) ≤ γ * relu (net.U a 1 + net.V (j - a) 1) :=
      mul_le_mul_of_nonneg_left hy_le hγ.le
    dsimp [f, g, b₀, α, γ] at hγ_le ⊢
    linarith
  · intro a
    have hab : a + (i - a) = i := add_sub_cancel a i
    have hy_eq : relu (net.U a 1 + net.V (i - a) 1) = net.U a 1 + net.V (i - a) 1 :=
      relu_of_nonneg (hallY a).le
    have hx_le : net.U a 0 + net.V (i - a) 0 ≤ relu (net.U a 0 + net.V (i - a) 0) := le_relu _
    have hwin := hg.strict a (i - a) j (by rw [hab]; exact Ne.symm hij)
    rw [hab] at hwin
    unfold ModAddNet.score at hwin
    rw [sum_fin_two, sum_fin_two, hy_eq] at hwin
    have hα_le : α * (net.U a 0 + net.V (i - a) 0) ≤ α * relu (net.U a 0 + net.V (i - a) 0) :=
      mul_le_mul_of_nonneg_left hx_le hα.le
    dsimp [f, g, b₀, α, γ] at hα_le ⊢
    linarith

/-- Dual of Lemma 3.1 via `swapCoordsNet`: for `w_{i,0} < w_{j,0}` with `β_i < β_j`,
class `i` always has `Y > 0` and class `j` has at least one cell with `X < 0`. -/
private lemma typeA_pair_increasing_bias
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (net : ModAddNet F n 2) (hg : IsGeneric net) (hA : AllShiftsTypeA net)
    {i j : ZMod n} (hw : net.w i 0 < net.w j 0) (hβ : net.β i < net.β j) :
    (∀ a b : ZMod n, a + b = i → 0 < net.U a 1 + net.V b 1) ∧
    (∃ a : ZMod n, net.U a 0 + net.V (j - a) 0 < 0) := by
  have hij : i ≠ j := fun h => by rw [h] at hw; exact lt_irrefl _ hw
  have hw_swap : (swapCoordsNet net).w j 0 < (swapCoordsNet net).w i 0 :=
    (typeA_W_lt_iff net hA hij).mp hw
  have h := typeA_pair_decreasing_bias (swapCoordsNet net) (swapCoordsNet_generic net hg)
    (swapCoordsNet_typeA net hA) hw_swap hβ
  exact h

/-- Global Type A impossibility when biases decrease with `w_{·,0}` (`∀ n ≥ 3`). -/
private lemma no_generic_typeA_decreasing_bias
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hg : IsGeneric net)
    (hA : AllShiftsTypeA net)
    (hmono : ∀ i j : ZMod n, net.w i 0 < net.w j 0 → net.β j < net.β i) : False := by
  -- Step 1: Pick first class cMin (smallest w_{·,0})
  obtain ⟨cMin, hcMin⟩ := exists_argmin_zmod (fun c => net.w c 0) (hg.injW 0)
  have hother_Xpos : ∀ j : ZMod n, j ≠ cMin → ∀ a b : ZMod n, a + b = j →
      0 < net.U a 0 + net.V b 0 := by
    intro j hj
    exact (typeA_pair_decreasing_bias net hg hA (hcMin j hj) (hmono cMin j (hcMin j hj))).1
  have hc1_ne : cMin + 1 ≠ cMin := add_ne_self_of_ne_zero cMin (one_ne_zero_zmod hn)
  obtain ⟨aStar, haStarY⟩ :=
    (typeA_pair_decreasing_bias net hg hA (hcMin (cMin + 1) hc1_ne)
      (hmono cMin (cMin + 1) (hcMin (cMin + 1) hc1_ne))).2
  let bStar : ZMod n := cMin - aStar
  have habStar : aStar + bStar = cMin := add_sub_cancel aStar cMin
  -- Step 2: Any Y < 0 cell (a0, b0) of cMin must be the unique minimum corner of U and V
  have hYneg_is_min : ∀ a0 b0 : ZMod n, a0 + b0 = cMin → net.U a0 1 + net.V b0 1 < 0 →
      (∀ a ≠ a0, net.U a0 0 < net.U a 0) ∧ (∀ b ≠ b0, net.V b0 0 < net.V b 0) := by
    intro a0 b0 hab0 hY0
    constructor
    · intro a ha
      by_contra hge
      have hlt0 : net.U a 0 < net.U a0 0 :=
        lt_of_le_of_ne (not_lt.mp hge) (fun h => ha (hg.injU 0 h))
      have hlt1 : net.U a 1 < net.U a0 1 := (typeA_U_lt_iff net hA ha).mp hlt0
      have hy_a : relu (net.U a 1 + net.V b0 1) = 0 := relu_of_nonpos (by linarith)
      have hy_a0 : relu (net.U a0 1 + net.V b0 1) = 0 := relu_of_nonpos hY0.le
      have hx_le : relu (net.U a 0 + net.V b0 0) ≤ relu (net.U a0 0 + net.V b0 0) :=
        relu_mono (by linarith)
      let j := a + b0
      have hj_ne : j ≠ cMin := fun h => ha (add_right_cancel (h.trans hab0.symm))
      have hw_j : net.w cMin 0 < net.w j 0 := hcMin j hj_ne
      have hwin_a0 := hg.strict a0 b0 j (by rw [hab0]; exact hj_ne)
      rw [hab0] at hwin_a0
      have hwin_a := hg.strict a b0 cMin (Ne.symm hj_ne)
      change net.score cMin a b0 < net.score j a b0 at hwin_a
      unfold ModAddNet.score at hwin_a0 hwin_a
      rw [sum_fin_two, sum_fin_two, hy_a0] at hwin_a0
      rw [sum_fin_two, sum_fin_two, hy_a] at hwin_a
      have hmul_le : (net.w j 0 - net.w cMin 0) * relu (net.U a 0 + net.V b0 0) ≤
          (net.w j 0 - net.w cMin 0) * relu (net.U a0 0 + net.V b0 0) :=
        mul_le_mul_of_nonneg_left hx_le (sub_pos.mpr hw_j).le
      linarith
    · intro b hb
      by_contra hge
      have hlt0 : net.V b 0 < net.V b0 0 :=
        lt_of_le_of_ne (not_lt.mp hge) (fun h => hb (hg.injV 0 h))
      have hlt1 : net.V b 1 < net.V b0 1 := (typeA_V_lt_iff net hA hb).mp hlt0
      have hy_b : relu (net.U a0 1 + net.V b 1) = 0 := relu_of_nonpos (by linarith)
      have hy_b0 : relu (net.U a0 1 + net.V b0 1) = 0 := relu_of_nonpos hY0.le
      have hx_le : relu (net.U a0 0 + net.V b 0) ≤ relu (net.U a0 0 + net.V b0 0) :=
        relu_mono (by linarith)
      let j := a0 + b
      have hj_ne : j ≠ cMin := fun h => hb (add_left_cancel (h.trans hab0.symm))
      have hw_j : net.w cMin 0 < net.w j 0 := hcMin j hj_ne
      have hwin_b0 := hg.strict a0 b0 j (by rw [hab0]; exact hj_ne)
      rw [hab0] at hwin_b0
      have hwin_b := hg.strict a0 b cMin (Ne.symm hj_ne)
      change net.score cMin a0 b < net.score j a0 b at hwin_b
      unfold ModAddNet.score at hwin_b0 hwin_b
      rw [sum_fin_two, sum_fin_two, hy_b0] at hwin_b0
      rw [sum_fin_two, sum_fin_two, hy_b] at hwin_b
      have hmul_le : (net.w j 0 - net.w cMin 0) * relu (net.U a0 0 + net.V b 0) ≤
          (net.w j 0 - net.w cMin 0) * relu (net.U a0 0 + net.V b0 0) :=
        mul_le_mul_of_nonneg_left hx_le (sub_pos.mpr hw_j).le
      linarith
  obtain ⟨haStar_min, hbStar_min⟩ := hYneg_is_min aStar bStar habStar haStarY
  -- Every other cell (a, b) of cMin with a ≠ aStar is FULL!
  have hcMin_full : ∀ a b : ZMod n, a + b = cMin → a ≠ aStar → IsFullCell net a b := by
    intro a b hab ha_ne
    have hb_ne : b ≠ bStar := fun hb => ha_ne (add_right_cancel (by rw [hab, ← habStar, hb]))
    constructor
    · by_contra hXle
      have hXlt : net.U a 0 + net.V b 0 ≤ 0 := not_lt.mp hXle
      have hUmin : net.U aStar 0 < net.U a 0 := haStar_min a ha_ne
      have hj_ne : aStar + b ≠ cMin := fun h => hb_ne (add_left_cancel (h.trans habStar.symm))
      have hpos := hother_Xpos (aStar + b) hj_ne aStar b rfl
      linarith
    · by_contra hYle
      have hYlt : net.U a 1 + net.V b 1 < 0 := lt_of_le_of_ne (not_lt.mp hYle) (hg.noZero a b 1)
      have hamin2 := (hYneg_is_min a b hab hYlt).1 aStar (Ne.symm ha_ne)
      linarith [haStar_min a ha_ne]
  -- Step 3: Translate (aStar, bStar) to (0, 0)
  let tnet := translateNet aStar bStar net
  have htg : IsGeneric tnet := translateNet_generic aStar bStar net hg
  have htA : AllShiftsTypeA tnet := translateNet_typeA aStar bStar net hA
  have ht_w0 : ∀ d : ZMod n, d ≠ 0 → tnet.w 0 0 < tnet.w d 0 := by
    intro d hd
    dsimp [tnet, translateNet]
    rw [zero_add, habStar]
    exact hcMin (d + cMin) (fun h => hd (add_right_cancel (h.trans (zero_add cMin).symm)))
  have ht_β : ∀ i j : ZMod n, tnet.w i 0 < tnet.w j 0 → tnet.β j < tnet.β i :=
    fun i j hw => hmono _ _ hw
  have ht_Umin : ∀ a : ZMod n, a ≠ 0 → tnet.U 0 0 < tnet.U a 0 := by
    intro a ha; dsimp [tnet, translateNet]; rw [zero_add]
    exact haStar_min (a + aStar) (fun h => ha (add_right_cancel (h.trans (zero_add aStar).symm)))
  have ht_Vmin : ∀ b : ZMod n, b ≠ 0 → tnet.V 0 0 < tnet.V b 0 := by
    intro b hb; dsimp [tnet, translateNet]; rw [zero_add]
    exact hbStar_min (b + bStar) (fun h => hb (add_right_cancel (h.trans (zero_add bStar).symm)))
  have ht_other_Xpos : ∀ d : ZMod n, d ≠ 0 → ∀ a b : ZMod n, a + b = d →
      0 < tnet.U a 0 + tnet.V b 0 := by
    intro d hd a b hab
    dsimp [tnet, translateNet]
    apply hother_Xpos (d + cMin) (fun h => hd (add_right_cancel (h.trans (zero_add cMin).symm)))
    rw [← hab, ← habStar]; ring
  have ht_full0 : ∀ a : ZMod n, a ≠ 0 → IsFullCell tnet a (-a) := by
    intro a ha
    dsimp [IsFullCell, tnet, translateNet]
    apply hcMin_full (a + aStar) (-a + bStar) (by rw [← habStar]; ring)
    exact fun h => ha (add_right_cancel (h.trans (zero_add aStar).symm))
  -- Equation (1) with η = -1, s = 1 on tnet for every rival d ≠ 0
  let lam0 (net0 : ModAddNet F n 2) (d : ZMod n) : F :=
    (net0.w 0 1 - net0.w d 1) / (net0.w d 0 - net0.w 0 0)
  have ht_Gd_props : ∀ d : ZMod n, d ≠ 0 →
      0 < lam0 tnet d ∧
      (∀ a b : ZMod n, a + b = d →
        0 < (tnet.U a 0 - lam0 tnet d * tnet.U a 1) +
            (tnet.V b 0 - lam0 tnet d * tnet.V b 1) +
            (tnet.β d - tnet.β 0) / (tnet.w d 0 - tnet.w 0 0)) ∧
      (∀ a : ZMod n, a ≠ 0 →
        (tnet.U a 0 - lam0 tnet d * tnet.U a 1) +
        (tnet.V (-a) 0 - lam0 tnet d * tnet.V (-a) 1) +
        (tnet.β d - tnet.β 0) / (tnet.w d 0 - tnet.w 0 0) < 0) := by
    intro d hd
    have hw0d : tnet.w 0 0 < tnet.w d 0 := ht_w0 d hd
    have hw1d : tnet.w d 1 < tnet.w 0 1 := (typeA_W_lt_iff tnet htA hd.symm).mp hw0d
    have hα : 0 < tnet.w d 0 - tnet.w 0 0 := sub_pos.mpr hw0d
    have hγ : 0 < tnet.w 0 1 - tnet.w d 1 := sub_pos.mpr hw1d
    refine ⟨div_pos hγ hα, ?_, ?_⟩
    · intro a b hab
      have hx_eq : relu (tnet.U a 0 + tnet.V b 0) = tnet.U a 0 + tnet.V b 0 :=
        relu_of_nonneg (ht_other_Xpos d hd a b hab).le
      have hy_le : tnet.U a 1 + tnet.V b 1 ≤ relu (tnet.U a 1 + tnet.V b 1) := le_relu _
      have hwin := htg.strict a b 0 (by rw [hab]; exact hd.symm)
      rw [hab] at hwin
      unfold ModAddNet.score at hwin
      rw [sum_fin_two, sum_fin_two, hx_eq] at hwin
      have hγ_le : (tnet.w 0 1 - tnet.w d 1) * (tnet.U a 1 + tnet.V b 1) ≤
          (tnet.w 0 1 - tnet.w d 1) * relu (tnet.U a 1 + tnet.V b 1) :=
        mul_le_mul_of_nonneg_left hy_le hγ.le
      have hnum : 0 < (tnet.w d 0 - tnet.w 0 0) * (tnet.U a 0 + tnet.V b 0) -
          (tnet.w 0 1 - tnet.w d 1) * (tnet.U a 1 + tnet.V b 1) + (tnet.β d - tnet.β 0) := by
        linarith
      have hdiv := div_pos hnum hα
      have hid : ((tnet.w d 0 - tnet.w 0 0) * (tnet.U a 0 + tnet.V b 0) -
          (tnet.w 0 1 - tnet.w d 1) * (tnet.U a 1 + tnet.V b 1) + (tnet.β d - tnet.β 0)) /
          (tnet.w d 0 - tnet.w 0 0) =
          (tnet.U a 0 - lam0 tnet d * tnet.U a 1) +
          (tnet.V b 0 - lam0 tnet d * tnet.V b 1) +
          (tnet.β d - tnet.β 0) / (tnet.w d 0 - tnet.w 0 0) := by
        dsimp [lam0]; field_simp; ring
      rwa [hid] at hdiv
    · intro a ha
      obtain ⟨hX, hY⟩ := ht_full0 a ha
      have hx_eq : relu (tnet.U a 0 + tnet.V (-a) 0) = tnet.U a 0 + tnet.V (-a) 0 :=
        relu_of_nonneg hX.le
      have hy_eq : relu (tnet.U a 1 + tnet.V (-a) 1) = tnet.U a 1 + tnet.V (-a) 1 :=
        relu_of_nonneg hY.le
      have hab0 : a + -a = 0 := add_neg_cancel a
      have hwin := htg.strict a (-a) d (by rw [hab0]; exact hd)
      rw [hab0] at hwin
      unfold ModAddNet.score at hwin
      rw [sum_fin_two, sum_fin_two, hx_eq, hy_eq] at hwin
      have hnum : (tnet.w d 0 - tnet.w 0 0) * (tnet.U a 0 + tnet.V (-a) 0) -
          (tnet.w 0 1 - tnet.w d 1) * (tnet.U a 1 + tnet.V (-a) 1) +
          (tnet.β d - tnet.β 0) < 0 := by linarith
      have hdiv := div_neg_of_neg_of_pos hnum hα
      have hid : ((tnet.w d 0 - tnet.w 0 0) * (tnet.U a 0 + tnet.V (-a) 0) -
          (tnet.w 0 1 - tnet.w d 1) * (tnet.U a 1 + tnet.V (-a) 1) + (tnet.β d - tnet.β 0)) /
          (tnet.w d 0 - tnet.w 0 0) =
          (tnet.U a 0 - lam0 tnet d * tnet.U a 1) +
          (tnet.V (-a) 0 - lam0 tnet d * tnet.V (-a) 1) +
          (tnet.β d - tnet.β 0) / (tnet.w d 0 - tnet.w 0 0) := by
        dsimp [lam0]; field_simp; ring
      rwa [hid] at hdiv
  by_cases hn4 : 4 ≤ n
  · -- Modulus n ≥ 4: One-Exception closes immediately!
    apply one_exception_contradiction hn4 tnet (-1) 1
    · intro x y hxy
      have hd : y - x ≠ 0 := sub_ne_zero.mpr (Ne.symm hxy)
      have h := (htA (y - x) hd).1 x
      have heq : x + (y - x) = y := add_sub_cancel x y
      rw [heq] at h; simpa using h
    · intro d hd
      obtain ⟨hlam, hpos_d, hneg_0⟩ := ht_Gd_props d hd
      refine ⟨lam0 tnet d, hlam, fun a ha => ?_⟩
      have h1 := hpos_d (a + d) (-a) (by ring)
      have h2 := hneg_0 a ha
      linarith
  · -- Modulus n = 3 ("A at three", Section 3.1)
    have hn3 : n = 3 := by omega
    subst hn3
    obtain ⟨hlam1, hG1_pos, hG1_neg⟩ := ht_Gd_props 1 (by decide)
    obtain ⟨hlam2, hG2_pos, hG2_neg⟩ := ht_Gd_props 2 (by decide)
    -- Equation (1) on rows 1, 2 and columns 1, 2:
    have hF1_12 : tnet.U 1 0 - lam0 tnet 1 * tnet.U 1 1 <
                  tnet.U 2 0 - lam0 tnet 1 * tnet.U 2 1 := by
      have hp := hG1_pos 2 2 (by decide)
      have hn' := hG1_neg 1 (by decide)
      have hm1 : (-1 : ZMod 3) = 2 := by decide
      rw [hm1] at hn'; linarith
    have hF2_21 : tnet.U 2 0 - lam0 tnet 2 * tnet.U 2 1 <
                  tnet.U 1 0 - lam0 tnet 2 * tnet.U 1 1 := by
      have hp := hG2_pos 1 1 (by decide)
      have hn' := hG2_neg 2 (by decide)
      have hm2 : (-2 : ZMod 3) = 1 := by decide
      rw [hm2] at hn'; linarith
    have hT1_12 : tnet.V 1 0 - lam0 tnet 1 * tnet.V 1 1 <
                  tnet.V 2 0 - lam0 tnet 1 * tnet.V 2 1 := by
      have hp := hG1_pos 2 2 (by decide)
      have hn' := hG1_neg 2 (by decide)
      have hm2 : (-2 : ZMod 3) = 1 := by decide
      rw [hm2] at hn'; linarith
    have hT2_21 : tnet.V 2 0 - lam0 tnet 2 * tnet.V 2 1 <
                  tnet.V 1 0 - lam0 tnet 2 * tnet.V 1 1 := by
      have hp := hG2_pos 1 1 (by decide)
      have hn' := hG2_neg 1 (by decide)
      have hm1 : (-1 : ZMod 3) = 2 := by decide
      rw [hm1] at hn'; linarith
    -- Order Test at n = 3: (U 2 1 - U 1 1) and (V 2 1 - V 1 1) share sign with (lam2 - lam1)
    have hUdiff : 0 < (lam0 tnet 2 - lam0 tnet 1) * (tnet.U 2 1 - tnet.U 1 1) := by linarith
    have hVdiff : 0 < (lam0 tnet 2 - lam0 tnet 1) * (tnet.V 2 1 - tnet.V 1 1) := by linarith
    -- Helper proving contradiction once U 1 0 < U 2 0 (which forces V 1 0 < V 2 0)
    have finish_ordered : ∀ (net3 : ModAddNet F 3 2),
        IsGeneric net3 → AllShiftsTypeA net3 →
        (∀ d : ZMod 3, d ≠ 0 → net3.w 0 0 < net3.w d 0) →
        (∀ i j : ZMod 3, net3.w i 0 < net3.w j 0 → net3.β j < net3.β i) →
        (∀ d : ZMod 3, d ≠ 0 → ∀ a b : ZMod 3, a + b = d → 0 < net3.U a 0 + net3.V b 0) →
        (∀ a : ZMod 3, a ≠ 0 → IsFullCell net3 a (-a)) →
        net3.U 0 0 < net3.U 1 0 → net3.U 1 0 < net3.U 2 0 →
        net3.V 0 0 < net3.V 1 0 → net3.V 1 0 < net3.V 2 0 → False := by
      intro net3 hg3 hA3 hw03 hβ3 hX3 hfull3 hU01 hU12 hV01 hV12
      -- Step A: Show middle readout class must be 1 (w 0 0 < w 1 0 < w 2 0)
      have hw12 : net3.w 1 0 < net3.w 2 0 := by
        by_contra hge
        have hw21 : net3.w 2 0 < net3.w 1 0 :=
          lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (2 : ZMod 3) ≠ 1) (hg3.injW 0 h))
        obtain ⟨_, ⟨a2, ha2Y⟩⟩ := typeA_pair_decreasing_bias net3 hg3 hA3 hw21 (hβ3 2 1 hw21)
        -- Check all 3 cells (0, 2), (1, 1), (2, 0) of class 2 against axis predecessor of class 1
        have h_axis_clash : ∀ a b a' b' : ZMod 3,
            a + b = 2 → a' + b' = 1 →
            net3.U a' 0 ≤ net3.U a 0 → net3.U a' 1 ≤ net3.U a 1 →
            net3.V b' 0 ≤ net3.V b 0 → net3.V b' 1 ≤ net3.V b 1 →
            net3.U a 1 + net3.V b 1 < 0 → False := by
          intro a b a' b' hab2 hab1 hU0le hU1le hV0le hV1le hYneg
          have hy1 : relu (net3.U a 1 + net3.V b 1) = 0 := relu_of_nonpos hYneg.le
          have hy2 : relu (net3.U a' 1 + net3.V b' 1) = 0 := relu_of_nonpos (by linarith)
          have hx_le : relu (net3.U a' 0 + net3.V b' 0) ≤ relu (net3.U a 0 + net3.V b 0) :=
            relu_mono (by linarith)
          have hw_win2 := hg3.strict a b 1 (by rw [hab2]; decide)
          rw [hab2] at hw_win2
          have hw_win1 := hg3.strict a' b' 2 (by rw [hab1]; decide)
          rw [hab1] at hw_win1
          unfold ModAddNet.score at hw_win2 hw_win1
          rw [sum_fin_two, sum_fin_two, hy1] at hw_win2
          rw [sum_fin_two, sum_fin_two, hy2] at hw_win1
          have hmul : (net3.w 1 0 - net3.w 2 0) * relu (net3.U a' 0 + net3.V b' 0) ≤
              (net3.w 1 0 - net3.w 2 0) * relu (net3.U a 0 + net3.V b 0) :=
            mul_le_mul_of_nonneg_left hx_le (sub_pos.mpr hw21).le
          linarith
        have hU01_1 : net3.U 0 1 < net3.U 1 1 := (typeA_U_lt_iff net3 hA3 (by decide)).mp hU01
        have hU12_1 : net3.U 1 1 < net3.U 2 1 := (typeA_U_lt_iff net3 hA3 (by decide)).mp hU12
        have hV01_1 : net3.V 0 1 < net3.V 1 1 := (typeA_V_lt_iff net3 hA3 (by decide)).mp hV01
        have hV12_1 : net3.V 1 1 < net3.V 2 1 := (typeA_V_lt_iff net3 hA3 (by decide)).mp hV12
        rcases zmod3_cases a2 with rfl | rfl | rfl
        · have h20 : (2 : ZMod 3) - 0 = 2 := by decide
          rw [h20] at ha2Y
          exact h_axis_clash 0 2 0 1 (by decide) (by decide) le_rfl le_rfl hV12.le hV12_1.le ha2Y
        · have h21 : (2 : ZMod 3) - 1 = 1 := by decide
          rw [h21] at ha2Y
          exact h_axis_clash 1 1 1 0 (by decide) (by decide) le_rfl le_rfl hV01.le hV01_1.le ha2Y
        · have h22 : (2 : ZMod 3) - 2 = 0 := by decide
          rw [h22] at ha2Y
          exact h_axis_clash 2 0 1 0 (by decide) (by decide) hU12.le hU12_1.le le_rfl le_rfl ha2Y
      -- Step B: Ratios lam10 < lam20 < lam21 and path (1,0) → (1,1) → (2,1)
      have hw01 : net3.w 0 0 < net3.w 1 0 := hw03 1 (by decide)
      have hw02 : net3.w 0 0 < net3.w 2 0 := hw03 2 (by decide)
      have hw10_1 : net3.w 1 1 < net3.w 0 1 := (typeA_W_lt_iff net3 hA3 (by decide)).mp hw01
      have hw21_1 : net3.w 2 1 < net3.w 1 1 := (typeA_W_lt_iff net3 hA3 (by decide)).mp hw12
      have hw20_1 : net3.w 2 1 < net3.w 0 1 := lt_trans hw21_1 hw10_1
      let α10 := net3.w 1 0 - net3.w 0 0
      let α20 := net3.w 2 0 - net3.w 0 0
      let α21 := net3.w 2 0 - net3.w 1 0
      let γ10 := net3.w 0 1 - net3.w 1 1
      let γ20 := net3.w 0 1 - net3.w 2 1
      let γ21 := net3.w 1 1 - net3.w 2 1
      have hα10 : 0 < α10 := sub_pos.mpr hw01
      have hα20 : 0 < α20 := sub_pos.mpr hw02
      have hα21 : 0 < α21 := sub_pos.mpr hw12
      have hγ10 : 0 < γ10 := sub_pos.mpr hw10_1
      have hγ21 : 0 < γ21 := sub_pos.mpr hw21_1
      let l10 := γ10 / α10
      let l20 := γ20 / α20
      let l21 := γ21 / α21
      -- F_1(2) > F_1(1) from comparing full (1, 2) [class 0] vs (2, 2) [class 1]
      have hF1 : net3.U 1 0 - l10 * net3.U 1 1 < net3.U 2 0 - l10 * net3.U 2 1 := by
        obtain ⟨hX12, hY12⟩ := hfull3 1 (by decide)
        have hm1 : (-1 : ZMod 3) = 2 := by decide
        rw [hm1] at hX12 hY12
        have hw_12 := hg3.strict 1 2 1 (by decide)
        have h12_sum : (1 : ZMod 3) + 2 = 0 := by decide
        rw [h12_sum] at hw_12
        have hw_22 := hg3.strict 2 2 0 (by decide)
        have h22_sum : (2 : ZMod 3) + 2 = 1 := by decide
        rw [h22_sum] at hw_22
        have hx22 : relu (net3.U 2 0 + net3.V 2 0) = net3.U 2 0 + net3.V 2 0 :=
          relu_of_nonneg (hX3 1 (by decide) 2 2 h22_sum).le
        have hy22 : net3.U 2 1 + net3.V 2 1 ≤ relu (net3.U 2 1 + net3.V 2 1) := le_relu _
        unfold ModAddNet.score at hw_12 hw_22
        rw [sum_fin_two, sum_fin_two, relu_of_nonneg hX12.le, relu_of_nonneg hY12.le] at hw_12
        rw [sum_fin_two, sum_fin_two, hx22] at hw_22
        have hγ_le : γ10 * (net3.U 2 1 + net3.V 2 1) ≤ γ10 * relu (net3.U 2 1 + net3.V 2 1) :=
          mul_le_mul_of_nonneg_left hy22 hγ10.le
        have hdiff : 0 < α10 * (net3.U 2 0 - net3.U 1 0) - γ10 * (net3.U 2 1 - net3.U 1 1) := by
          dsimp [α10, γ10] at hγ_le ⊢; linarith
        have hdiv := div_pos hdiff hα10
        have hid : (α10 * (net3.U 2 0 - net3.U 1 0) - γ10 * (net3.U 2 1 - net3.U 1 1)) / α10 =
            (net3.U 2 0 - l10 * net3.U 2 1) - (net3.U 1 0 - l10 * net3.U 1 1) := by
          dsimp [l10]; field_simp; ring
        rw [hid] at hdiv; linarith
      -- F_2(2) < F_2(1) from comparing full (2, 1) [class 0] vs (1, 1) [class 2]
      have hF2 : net3.U 2 0 - l20 * net3.U 2 1 < net3.U 1 0 - l20 * net3.U 1 1 := by
        obtain ⟨hX21, hY21⟩ := hfull3 2 (by decide)
        have hm2 : (-2 : ZMod 3) = 1 := by decide
        rw [hm2] at hX21 hY21
        have hw_21 := hg3.strict 2 1 2 (by decide)
        have h21_sum : (2 : ZMod 3) + 1 = 0 := by decide
        rw [h21_sum] at hw_21
        have hw_11 := hg3.strict 1 1 0 (by decide)
        have h11_sum : (1 : ZMod 3) + 1 = 2 := by decide
        rw [h11_sum] at hw_11
        have hx11 : relu (net3.U 1 0 + net3.V 1 0) = net3.U 1 0 + net3.V 1 0 :=
          relu_of_nonneg (hX3 2 (by decide) 1 1 h11_sum).le
        have hy11 : net3.U 1 1 + net3.V 1 1 ≤ relu (net3.U 1 1 + net3.V 1 1) := le_relu _
        have hγ20 : 0 < γ20 := sub_pos.mpr hw20_1
        unfold ModAddNet.score at hw_21 hw_11
        rw [sum_fin_two, sum_fin_two, relu_of_nonneg hX21.le, relu_of_nonneg hY21.le] at hw_21
        rw [sum_fin_two, sum_fin_two, hx11] at hw_11
        have hγ_le : γ20 * (net3.U 1 1 + net3.V 1 1) ≤ γ20 * relu (net3.U 1 1 + net3.V 1 1) :=
          mul_le_mul_of_nonneg_left hy11 hγ20.le
        have hdiff : 0 < α20 * (net3.U 1 0 - net3.U 2 0) - γ20 * (net3.U 1 1 - net3.U 2 1) := by
          dsimp [α20, γ20] at hγ_le ⊢; linarith
        have hdiv := div_pos hdiff hα20
        have hid : (α20 * (net3.U 1 0 - net3.U 2 0) - γ20 * (net3.U 1 1 - net3.U 2 1)) / α20 =
            (net3.U 1 0 - l20 * net3.U 1 1) - (net3.U 2 0 - l20 * net3.U 2 1) := by
          dsimp [l20]; field_simp; ring
        rw [hid] at hdiv; linarith
      have hU12_1 : net3.U 1 1 < net3.U 2 1 := (typeA_U_lt_iff net3 hA3 (by decide)).mp hU12
      have hl10_20 : l10 < l20 := by
        have hprod : 0 < (l20 - l10) * (net3.U 2 1 - net3.U 1 1) := by linarith
        have := pos_of_mul_pos_left hprod (sub_pos.mpr hU12_1).le
        linarith
      have hl10_21 : l10 < l21 := by
        have havg : α20 * l20 = α10 * l10 + α21 * l21 := by
          dsimp [l20, l10, l21]
          rw [mul_div_cancel₀ _ hα20.ne', mul_div_cancel₀ _ hα10.ne', mul_div_cancel₀ _ hα21.ne']
          dsimp [γ20, γ10, γ21]; ring
        have hsumα : α20 = α10 + α21 := by dsimp [α20, α10, α21]; ring
        have hgt : α10 * l10 + α21 * l10 < α10 * l10 + α21 * l21 := by
          calc α10 * l10 + α21 * l10 = α20 * l10 := by rw [hsumα]; ring
            _ < α20 * l20 := mul_lt_mul_of_pos_left hl10_20 hα20
            _ = α10 * l10 + α21 * l21 := havg
        have hgt2 : α21 * l10 < α21 * l21 := by linarith
        exact lt_of_mul_lt_mul_left hgt2 hα21.le
      -- Follow (1,0) → (1,1) → (2,1)
      let D10 (a b : ZMod 3) : F := (net3.score 1 a b - net3.score 0 a b) / α10
      let D21 (a b : ZMod 3) : F := (net3.score 2 a b - net3.score 1 a b) / α21
      have hD10_10 : 0 < D10 1 0 :=
        div_pos (sub_pos.mpr (by
          have h := hg3.strict 1 0 0 (by decide)
          have hs : (1 : ZMod 3) + 0 = 1 := by decide
          rwa [hs] at h)) hα10
      have hD21_10 : D21 1 0 < 0 :=
        div_neg_of_neg_of_pos (sub_neg.mpr (by
          have h := hg3.strict 1 0 2 (by decide)
          have hs : (1 : ZMod 3) + 0 = 1 := by decide
          rwa [hs] at h)) hα21
      have hD21_11 : 0 < D21 1 1 :=
        div_pos (sub_pos.mpr (by
          have h := hg3.strict 1 1 1 (by decide)
          have hs : (1 : ZMod 3) + 1 = 2 := by decide
          rwa [hs] at h)) hα21
      have hV01_1 : net3.V 0 1 < net3.V 1 1 := (typeA_V_lt_iff net3 hA3 (by decide)).mp hV01
      have hy_inc : relu (net3.U 1 1 + net3.V 0 1) ≤ relu (net3.U 1 1 + net3.V 1 1) :=
        relu_mono (by linarith)
      have hD_rel : ∀ a b : ZMod 3,
          D10 a b - D21 a b = (l21 - l10) * relu (net3.U a 1 + net3.V b 1) +
            ((net3.β 1 - net3.β 0) / α10 - (net3.β 2 - net3.β 1) / α21) := by
        intro a b
        dsimp [D10, D21, ModAddNet.score, l10, l21, α10, α21, γ10, γ21]
        rw [sum_fin_two, sum_fin_two, sum_fin_two]
        field_simp
        ring
      have hD10_11 : 0 < D10 1 1 := by
        have hrel10 := hD_rel 1 0
        have hrel11 := hD_rel 1 1
        have hmul_y : (l21 - l10) * relu (net3.U 1 1 + net3.V 0 1) ≤
            (l21 - l10) * relu (net3.U 1 1 + net3.V 1 1) :=
          mul_le_mul_of_nonneg_left hy_inc (sub_pos.mpr hl10_21).le
        linarith
      -- At (1, 1) [winner 2 ≠ 0], X(1, 1) > 0, so G1(1, 1) ≥ D10(1, 1) > 0
      let G1 (a b : ZMod 3) : F :=
        (net3.U a 0 - l10 * net3.U a 1) + (net3.V b 0 - l10 * net3.V b 1) +
        (net3.β 1 - net3.β 0) / α10
      have hG1_11 : 0 < G1 1 1 := by
        have hx11 : relu (net3.U 1 0 + net3.V 1 0) = net3.U 1 0 + net3.V 1 0 :=
          relu_of_nonneg (hX3 2 (by decide) 1 1 (by decide)).le
        have hy11 : net3.U 1 1 + net3.V 1 1 ≤ relu (net3.U 1 1 + net3.V 1 1) := le_relu _
        have hD_expand : D10 1 1 =
            relu (net3.U 1 0 + net3.V 1 0) - l10 * relu (net3.U 1 1 + net3.V 1 1) +
            (net3.β 1 - net3.β 0) / α10 := by
          dsimp [D10, ModAddNet.score, l10, α10, γ10]
          rw [sum_fin_two, sum_fin_two]; field_simp; ring
        rw [hx11] at hD_expand
        have hl10_pos : 0 < l10 := div_pos hγ10 hα10
        have hly : l10 * (net3.U 1 1 + net3.V 1 1) ≤ l10 * relu (net3.U 1 1 + net3.V 1 1) :=
          mul_le_mul_of_nonneg_left hy11 hl10_pos.le
        dsimp [G1]; linarith
      -- Move to (2, 1): G1(2, 1) = G1(1, 1) + F_1(2) - F_1(1) > 0, yet (2, 1) is full class 0!
      have hG1_21_pos : 0 < G1 2 1 := by dsimp [G1]; linarith
      obtain ⟨hX21, hY21⟩ := hfull3 2 (by decide)
      have hm2 : (-2 : ZMod 3) = 1 := by decide
      rw [hm2] at hX21 hY21
      have hD10_21_neg : D10 2 1 < 0 :=
        div_neg_of_neg_of_pos (sub_neg.mpr (by
          have h := hg3.strict 2 1 1 (by decide)
          have hs : (2 : ZMod 3) + 1 = 0 := by decide
          rwa [hs] at h)) hα10
      have hG1_eq_D10 : G1 2 1 = D10 2 1 := by
        dsimp [G1, D10, ModAddNet.score, l10, α10, γ10]
        rw [sum_fin_two, sum_fin_two, relu_of_nonneg hX21.le, relu_of_nonneg hY21.le]
        field_simp; ring
      linarith
    -- Check sign of U 2 0 - U 1 0; negate indices via scaleNet (-1) if U 2 0 < U 1 0
    have hU12_ne : tnet.U 1 0 ≠ tnet.U 2 0 := fun h => (by decide : (1 : ZMod 3) ≠ 2) (htg.injU 0 h)
    rcases lt_or_gt_of_ne hU12_ne with hU12 | hU21
    · have hU12_1 : tnet.U 1 1 < tnet.U 2 1 := (typeA_U_lt_iff tnet htA (by decide)).mp hU12
      have hlam_pos : 0 < lam0 tnet 2 - lam0 tnet 1 :=
        pos_of_mul_pos_left hUdiff (sub_pos.mpr hU12_1).le
      have hV12_1 : 0 < tnet.V 2 1 - tnet.V 1 1 :=
        pos_of_mul_pos_right hVdiff hlam_pos.le
      have hV12 : tnet.V 1 0 < tnet.V 2 0 :=
        (typeA_V_lt_iff tnet htA (by decide)).mpr (by linarith)
      exact finish_ordered tnet htg htA ht_w0 ht_β ht_other_Xpos ht_full0
        (ht_Umin 1 (by decide)) hU12 (ht_Vmin 1 (by decide)) hV12
    · have hU21_1 : tnet.U 2 1 < tnet.U 1 1 := (typeA_U_lt_iff tnet htA (by decide)).mp hU21
      have hlam_neg : lam0 tnet 2 - lam0 tnet 1 < 0 := by
        by_contra hge
        linarith [mul_nonpos_of_nonneg_of_nonpos (not_lt.mp hge) (sub_neg.mpr hU21_1).le]
      have hV21_1 : tnet.V 2 1 < tnet.V 1 1 := by
        by_contra hge
        linarith [mul_nonpos_of_nonpos_of_nonneg hlam_neg.le (sub_nonneg.mpr (not_lt.mp hge))]
      have hV21 : tnet.V 2 0 < tnet.V 1 0 := (typeA_V_lt_iff tnet htA (by decide)).mpr hV21_1
      let snet := scaleNet (-1 : ZMod 3) tnet
      have hm1_inv : (-1 : ZMod 3) * (-1) = 1 := by decide
      have hsg : IsGeneric snet := scaleNet_generic (-1) (-1) hm1_inv tnet htg
      have hsA : AllShiftsTypeA snet := scaleNet_typeA (-1) (-1) hm1_inv tnet htA
      have hm1_0 : (-1 : ZMod 3) * 0 = 0 := by decide
      have hm1_1 : (-1 : ZMod 3) * 1 = 2 := by decide
      have hm1_2 : (-1 : ZMod 3) * 2 = 1 := by decide
      exact finish_ordered snet hsg hsA
        (fun d hd => by
          dsimp [snet, scaleNet]; rw [hm1_0]
          exact ht_w0 (-1 * d) (fun h => hd (by
            calc d = (-1 * -1) * d := by rw [hm1_inv, one_mul]
              _ = -1 * (-1 * d) := by ring
              _ = 0 := by rw [h, mul_zero])))
        (fun i j hw => ht_β _ _ hw)
        (fun d hd a b hab => by
          dsimp [snet, scaleNet]
          apply ht_other_Xpos (-1 * d) (fun h => hd (by
            calc d = (-1 * -1) * d := by rw [hm1_inv, one_mul]
              _ = -1 * (-1 * d) := by ring
              _ = 0 := by rw [h, mul_zero]))
          rw [← mul_add, hab])
        (fun a ha => by
          dsimp [IsFullCell, snet, scaleNet]
          have hneg : (-1 : ZMod 3) * (-a) = -((-1 : ZMod 3) * a) := by ring
          rw [hneg]
          apply ht_full0 (-1 * a)
          intro h; apply ha
          calc a = (-1 * -1) * a := by rw [hm1_inv, one_mul]
            _ = -1 * (-1 * a) := by ring
            _ = 0 := by rw [h, mul_zero])
        (by dsimp [snet, scaleNet]; rw [hm1_0, hm1_1]; exact ht_Umin 2 (by decide))
        (by dsimp [snet, scaleNet]; rw [hm1_1, hm1_2]; exact hU21)
        (by dsimp [snet, scaleNet]; rw [hm1_0, hm1_1]; exact ht_Vmin 2 (by decide))
        (by dsimp [snet, scaleNet]; rw [hm1_1, hm1_2]; exact hV21)

/-- Theorem (Section 3): No generic width-2 strict solution can be globally Type A for any `n ≥ 3`. -/
theorem no_generic_typeA
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (hn : 3 ≤ n) (net : ModAddNet F n 2) (hg : IsGeneric net)
    (hA : AllShiftsTypeA net) : False := by
  -- Prove strict bias monotonicity (Lemma 3.2):
  obtain ⟨cMin, hcMin⟩ := exists_argmin_zmod (fun c => net.w c 0) (hg.injW 0)
  obtain ⟨cMax, hcMax⟩ := exists_argmax_zmod (fun c => net.w c 0) (hg.injW 0)
  have hMinMax_ne : cMin ≠ cMax := by
    intro heq
    have h1_ne : cMin + 1 ≠ cMin := add_ne_self_of_ne_zero cMin (one_ne_zero_zmod hn)
    have hlt1 := hcMin (cMin + 1) h1_ne
    have hlt2 := hcMax (cMin + 1) (heq ▸ h1_ne)
    rw [← heq] at hlt2
    linarith
  have prove_decreasing_from_ends : ∀ (net0 : ModAddNet F n 2) (hg0 : IsGeneric net0)
      (hA0 : AllShiftsTypeA net0) (lo hi : ZMod n),
      (∀ x ≠ lo, net0.w lo 0 < net0.w x 0) →
      (∀ x ≠ hi, net0.w x 0 < net0.w hi 0) →
      net0.β hi < net0.β lo →
      ∀ i j : ZMod n, net0.w i 0 < net0.w j 0 → net0.β j < net0.β i := by
    intro net0 hg0 hA0 lo hi hlo hhi hβ_ends i j hwij
    have hij : i ≠ j := fun h => by rw [h] at hwij; exact lt_irrefl _ hwij
    have hw_ends : net0.w lo 0 < net0.w hi 0 := hlo hi (fun h => by rw [h] at hβ_ends; exact lt_irrefl _ hβ_ends)
    obtain ⟨hhi_Xpos, ⟨alo, halo_Yneg⟩⟩ :=
      typeA_pair_decreasing_bias net0 hg0 hA0 hw_ends hβ_ends
    -- First show every x ≠ lo has β x < β lo
    have hβ_lt_lo : ∀ x : ZMod n, x ≠ lo → net0.β x < net0.β lo := by
      intro x hx
      by_contra hge
      have hgt : net0.β lo < net0.β x := lt_of_le_of_ne (not_lt.mp hge) (fun h => hx (hg0.injB h.symm))
      have hallY := (typeA_pair_increasing_bias net0 hg0 hA0 (hlo x hx) hgt).1
      linarith [hallY alo (lo - alo) (add_sub_cancel alo lo)]
    by_cases hilo : i = lo
    · subst hilo; exact hβ_lt_lo j hij.symm
    · have hjlo : j ≠ lo := fun h => by
        subst h; linarith [hlo i hilo]
      have hj_Xpos : ∀ a b : ZMod n, a + b = j → 0 < net0.U a 0 + net0.V b 0 :=
        (typeA_pair_decreasing_bias net0 hg0 hA0 (hlo j hjlo) (hβ_lt_lo j hjlo)).1
      by_contra hge
      have hgt : net0.β i < net0.β j := lt_of_le_of_ne (not_lt.mp hge) (fun h => hij (hg0.injB h))
      obtain ⟨_, ⟨aj, haj_Xneg⟩⟩ := typeA_pair_increasing_bias net0 hg0 hA0 hwij hgt
      linarith [hj_Xpos aj (j - aj) (add_sub_cancel aj j)]
  rcases lt_or_gt_of_ne (fun h => hMinMax_ne (hg.injB h.symm)) with hdec | hinc
  · exact no_generic_typeA_decreasing_bias hn net hg hA
      (prove_decreasing_from_ends net hg hA cMin cMax hcMin hcMax hdec)
  · let snet := swapCoordsNet net
    have hsg : IsGeneric snet := swapCoordsNet_generic net hg
    have hsA : AllShiftsTypeA snet := swapCoordsNet_typeA net hA
    have hsMin : ∀ x ≠ cMax, snet.w cMax 0 < snet.w x 0 :=
      fun x hx => (typeA_W_lt_iff net hA hx).mp (hcMax x hx)
    have hsMax : ∀ x ≠ cMin, snet.w x 0 < snet.w cMin 0 :=
      fun x hx => (typeA_W_lt_iff net hA hx.symm).mp (hcMin x hx)
    exact no_generic_typeA_decreasing_bias hn snet hsg hsA
      (prove_decreasing_from_ends snet hsg hsA cMax cMin hsMin hsMax hinc)

/-! ## Sections 4 & 5: Exclusion of Global Type B at All Odd Primes (`n = 3, 5, ≥ 7`) -/

private lemma typeB_U_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) {a a' : ZMod n} (hne : a ≠ a') :
    net.U a 0 < net.U a' 0 ↔ net.U a' 1 < net.U a 1 := by
  have hd : a' - a ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have h := (hB (a' - a) hd).1 a
  have heq : a + (a' - a) = a' := add_sub_cancel a a'
  rw [heq] at h
  exact lt_iff_of_mul_neg h

private lemma typeB_V_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) {b b' : ZMod n} (hne : b ≠ b') :
    net.V b 0 < net.V b' 0 ↔ net.V b' 1 < net.V b 1 :=
  typeB_U_lt_iff (swapOperandsNet net) (swapOperandsNet_typeB net hB) hne

private lemma typeB_W_lt_iff {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hB : AllShiftsTypeB net) {i j : ZMod n} (hne : i ≠ j) :
    net.w i 0 < net.w j 0 ↔ net.w i 1 < net.w j 1 := by
  have hd : j - i ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have h := (hB (j - i) hd).2.2 i
  have heq : i + (j - i) = j := add_sub_cancel i j
  rw [heq] at h
  exact lt_iff_of_mul_pos h

/-- Lemma 4.1 (`Section 4`): in Type B, for any higher class `c` and lower class `j`
(`w_{j,0} < w_{c,0}`), `λ_{cj} > 0`, the additive comparison `G_{cj} = X + λ_{cj} Y + b_{cj}`
is `< 0` on all cells of `j` and `> 0` on all full cells of `c`, and `c` has at least one
non-full cell. -/
private lemma typeB_higher_vs_lower
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} [NeZero n] (net : ModAddNet F n 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    {c j : ZMod n} (hw : net.w j 0 < net.w c 0) :
    let lam := (net.w c 1 - net.w j 1) / (net.w c 0 - net.w j 0)
    let b0 := (net.β c - net.β j) / (net.w c 0 - net.w j 0)
    0 < lam ∧
    (∀ a b : ZMod n, a + b = j →
      (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0 < 0) ∧
    (∀ a b : ZMod n, a + b = c → IsFullCell net a b →
      0 < (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0) ∧
    (∃ a : ZMod n, ¬ IsFullCell net a (c - a)) := by
  intro lam b0
  have hjc : j ≠ c := fun h => by rw [h] at hw; exact lt_irrefl _ hw
  have hw1 : net.w j 1 < net.w c 1 := (typeB_W_lt_iff net hB hjc).mp hw
  have hα : 0 < net.w c 0 - net.w j 0 := sub_pos.mpr hw
  have hγ : 0 < net.w c 1 - net.w j 1 := sub_pos.mpr hw1
  have hlam : 0 < lam := div_pos hγ hα
  have hNeg : ∀ a b : ZMod n, a + b = j →
      (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0 < 0 := by
    intro a b hab
    have hwin := hg.strict a b c (by rw [hab]; exact Ne.symm hjc)
    rw [hab] at hwin
    unfold ModAddNet.score at hwin
    rw [sum_fin_two, sum_fin_two] at hwin
    have hx_le : (net.w c 0 - net.w j 0) * (net.U a 0 + net.V b 0) ≤
        (net.w c 0 - net.w j 0) * relu (net.U a 0 + net.V b 0) :=
      mul_le_mul_of_nonneg_left (le_relu _) hα.le
    have hy_le : (net.w c 1 - net.w j 1) * (net.U a 1 + net.V b 1) ≤
        (net.w c 1 - net.w j 1) * relu (net.U a 1 + net.V b 1) :=
      mul_le_mul_of_nonneg_left (le_relu _) hγ.le
    have hnum : (net.w c 0 - net.w j 0) * (net.U a 0 + net.V b 0) +
        (net.w c 1 - net.w j 1) * (net.U a 1 + net.V b 1) + (net.β c - net.β j) < 0 := by linarith
    have hdiv := div_neg_of_neg_of_pos hnum hα
    have hid : ((net.w c 0 - net.w j 0) * (net.U a 0 + net.V b 0) +
        (net.w c 1 - net.w j 1) * (net.U a 1 + net.V b 1) + (net.β c - net.β j)) /
        (net.w c 0 - net.w j 0) =
        (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0 := by
      dsimp [lam, b0]; field_simp; ring
    rwa [hid] at hdiv
  have hPos : ∀ a b : ZMod n, a + b = c → IsFullCell net a b →
      0 < (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0 := by
    intro a b hab ⟨hX, hY⟩
    have hwin := hg.strict a b j (by rw [hab]; exact hjc)
    rw [hab] at hwin
    unfold ModAddNet.score at hwin
    rw [sum_fin_two, sum_fin_two, relu_of_nonneg hX.le, relu_of_nonneg hY.le] at hwin
    have hnum : 0 < (net.w c 0 - net.w j 0) * (net.U a 0 + net.V b 0) +
        (net.w c 1 - net.w j 1) * (net.U a 1 + net.V b 1) + (net.β c - net.β j) := by linarith
    have hdiv := div_pos hnum hα
    have hid : ((net.w c 0 - net.w j 0) * (net.U a 0 + net.V b 0) +
        (net.w c 1 - net.w j 1) * (net.U a 1 + net.V b 1) + (net.β c - net.β j)) /
        (net.w c 0 - net.w j 0) =
        (net.U a 0 + lam * net.U a 1) + (net.V b 0 + lam * net.V b 1) + b0 := by
      dsimp [lam, b0]; field_simp; ring
    rwa [hid] at hdiv
  refine ⟨hlam, hNeg, hPos, ?_⟩
  by_contra hno
  have hallFull : ∀ a : ZMod n, IsFullCell net a (c - a) :=
    fun a => Classical.byContradiction fun hnf => hno ⟨a, hnf⟩
  exact matching_sum_sign_contradiction
    (fun a => net.U a 0 + lam * net.U a 1)
    (fun b => net.V b 0 + lam * net.V b 1) b0 c j
    (fun a => hPos a (c - a) (add_sub_cancel a c) (hallFull a))
    (fun a => hNeg a (j - a) (add_sub_cancel a j))

/-- Lemma 4.2(3)&(4) (`Section 4`, Rectangle form): for any class `sec` ranked strictly above
every class except possibly `top`:
* if `sec` wins `(a, b)` with `X(a, b) < 0`, every cell `(a', b')` with `U_{a',0} ≤ U_{a,0}`
  and `V_{b',0} ≤ V_{b,0}` has winner `a' + b' ∈ {top, sec}`;
* if `sec` wins `(a, b)` with `Y(a, b) < 0`, every cell `(a', b')` with `U_{a,0} ≤ U_{a',0}`
  and `V_{b,0} ≤ V_{b',0}` has winner `a' + b' ∈ {top, sec}`. -/
private lemma typeB_top_or_sec_rectangles
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    (top sec : ZMod n)
    (hsec_above : ∀ j : ZMod n, j ≠ top → j ≠ sec → net.w j 0 < net.w sec 0) :
    (∀ a b a' b' : ZMod n, a + b = sec → net.U a 0 + net.V b 0 < 0 →
      net.U a' 0 ≤ net.U a 0 → net.V b' 0 ≤ net.V b 0 →
      a' + b' = top ∨ a' + b' = sec) ∧
    (∀ a b a' b' : ZMod n, a + b = sec → net.U a 1 + net.V b 1 < 0 →
      net.U a 0 ≤ net.U a' 0 → net.V b 0 ≤ net.V b' 0 →
      a' + b' = top ∨ a' + b' = sec) := by
  constructor
  · intro a b a' b' hab hXneg hUle hVle
    by_contra hnot
    have hne_top : a' + b' ≠ top := fun h => hnot (Or.inl h)
    have hne_sec : a' + b' ≠ sec := fun h => hnot (Or.inr h)
    let j := a' + b'
    have hw0 : net.w j 0 < net.w sec 0 := hsec_above j hne_top hne_sec
    have hw1 : net.w j 1 < net.w sec 1 := (typeB_W_lt_iff net hB hne_sec).mp hw0
    have hU1ge : net.U a 1 ≤ net.U a' 1 := by
      by_cases ha : a' = a
      · subst ha; exact le_rfl
      · exact ((typeB_U_lt_iff net hB ha).mp (lt_of_le_of_ne hUle (fun h => ha (hg.injU 0 h)))).le
    have hV1ge : net.V b 1 ≤ net.V b' 1 := by
      by_cases hb : b' = b
      · subst hb; exact le_rfl
      · exact ((typeB_V_lt_iff net hB hb).mp (lt_of_le_of_ne hVle (fun h => hb (hg.injV 0 h)))).le
    have hx_ab : relu (net.U a 0 + net.V b 0) = 0 := relu_of_nonpos hXneg.le
    have hx_a'b' : relu (net.U a' 0 + net.V b' 0) = 0 := relu_of_nonpos (by linarith)
    have hy_ge : relu (net.U a 1 + net.V b 1) ≤ relu (net.U a' 1 + net.V b' 1) :=
      relu_mono (by linarith)
    have hwin_ab := hg.strict a b j (by rw [hab]; exact hne_sec)
    rw [hab] at hwin_ab
    have hwin_a'b' := hg.strict a' b' sec (Ne.symm hne_sec)
    change net.score sec a' b' < net.score j a' b' at hwin_a'b'
    unfold ModAddNet.score at hwin_ab hwin_a'b'
    rw [sum_fin_two, sum_fin_two, hx_ab] at hwin_ab
    rw [sum_fin_two, sum_fin_two, hx_a'b'] at hwin_a'b'
    have hmul : (net.w sec 1 - net.w j 1) * relu (net.U a 1 + net.V b 1) ≤
        (net.w sec 1 - net.w j 1) * relu (net.U a' 1 + net.V b' 1) :=
      mul_le_mul_of_nonneg_left hy_ge (sub_pos.mpr hw1).le
    linarith
  · intro a b a' b' hab hYneg hUge hVge
    by_contra hnot
    have hne_top : a' + b' ≠ top := fun h => hnot (Or.inl h)
    have hne_sec : a' + b' ≠ sec := fun h => hnot (Or.inr h)
    let j := a' + b'
    have hw0 : net.w j 0 < net.w sec 0 := hsec_above j hne_top hne_sec
    have hU1le : net.U a' 1 ≤ net.U a 1 := by
      by_cases ha : a = a'
      · subst ha; exact le_rfl
      · exact ((typeB_U_lt_iff net hB ha).mp (lt_of_le_of_ne hUge (fun h => ha (hg.injU 0 h)))).le
    have hV1le : net.V b' 1 ≤ net.V b 1 := by
      by_cases hb : b = b'
      · subst hb; exact le_rfl
      · exact ((typeB_V_lt_iff net hB hb).mp (lt_of_le_of_ne hVge (fun h => hb (hg.injV 0 h)))).le
    have hy_ab : relu (net.U a 1 + net.V b 1) = 0 := relu_of_nonpos hYneg.le
    have hy_a'b' : relu (net.U a' 1 + net.V b' 1) = 0 := relu_of_nonpos (by linarith)
    have hx_ge : relu (net.U a 0 + net.V b 0) ≤ relu (net.U a' 0 + net.V b' 0) :=
      relu_mono (by linarith)
    have hwin_ab := hg.strict a b j (by rw [hab]; exact hne_sec)
    rw [hab] at hwin_ab
    have hwin_a'b' := hg.strict a' b' sec (Ne.symm hne_sec)
    change net.score sec a' b' < net.score j a' b' at hwin_a'b'
    unfold ModAddNet.score at hwin_ab hwin_a'b'
    rw [sum_fin_two, sum_fin_two, hy_ab] at hwin_ab
    rw [sum_fin_two, sum_fin_two, hy_a'b'] at hwin_a'b'
    have hmul : (net.w sec 0 - net.w j 0) * relu (net.U a 0 + net.V b 0) ≤
        (net.w sec 0 - net.w j 0) * relu (net.U a' 0 + net.V b' 0) :=
      mul_le_mul_of_nonneg_left hx_ge (sub_pos.mpr hw0).le
    linarith

/-- Corollary (Lemma 4.2(1)&(2)): taking `sec = top`, `top` can have `X < 0` only at the
minimum corner `(aMin, bMin)` and `Y < 0` only at the maximum corner `(aMax, bMax)`. -/
private lemma typeB_top_corners
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (net : ModAddNet F n 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    (top aMin bMin aMax bMax : ZMod n)
    (htop : ∀ j ≠ top, net.w j 0 < net.w top 0)
    (haMin : ∀ a ≠ aMin, net.U aMin 0 < net.U a 0)
    (hbMin : ∀ b ≠ bMin, net.V bMin 0 < net.V b 0)
    (haMax : ∀ a ≠ aMax, net.U a 0 < net.U aMax 0)
    (hbMax : ∀ b ≠ bMax, net.V b 0 < net.V bMax 0) :
    (∀ a b : ZMod n, a + b = top → net.U a 0 + net.V b 0 < 0 → a = aMin ∧ b = bMin) ∧
    (∀ a b : ZMod n, a + b = top → net.U a 1 + net.V b 1 < 0 → a = aMax ∧ b = bMax) := by
  have hrect := typeB_top_or_sec_rectangles net hg hB top top (fun j hj _ => htop j hj)
  constructor
  · intro a b hab hX
    have hUle : net.U aMin 0 ≤ net.U a 0 := by
      by_cases h : a = aMin; · subst h; exact le_rfl
      · exact (haMin a h).le
    have hVle : net.V bMin 0 ≤ net.V b 0 := by
      by_cases h : b = bMin; · subst h; exact le_rfl
      · exact (hbMin b h).le
    have ha_eq : a = aMin := by
      rcases hrect.1 a b aMin b hab hX hUle le_rfl with h | h <;>
        exact add_right_cancel (hab.trans h.symm)
    have hb_eq : b = bMin := by
      rcases hrect.1 a b a bMin hab hX le_rfl hVle with h | h <;>
        exact add_left_cancel (hab.trans h.symm)
    exact ⟨ha_eq, hb_eq⟩
  · intro a b hab hY
    have hUge : net.U a 0 ≤ net.U aMax 0 := by
      by_cases h : a = aMax; · subst h; exact le_rfl
      · exact (haMax a h).le
    have hVge : net.V b 0 ≤ net.V bMax 0 := by
      by_cases h : b = bMax; · subst h; exact le_rfl
      · exact (hbMax b h).le
    have ha_eq : a = aMax := by
      rcases hrect.2 a b aMax b hab hY hUge le_rfl with h | h <;>
        exact add_right_cancel (hab.trans h.symm)
    have hb_eq : b = bMax := by
      rcases hrect.2 a b a bMax hab hY le_rfl hVge with h | h <;>
        exact add_left_cancel (hab.trans h.symm)
    exact ⟨ha_eq, hb_eq⟩

/-- Section 5.1 ("Type B at three, one exception"): impossibility when `n = 3`, `top = 0`,
`(0, 0)` is the minimum corner, and rows `1, 2` are full in class `0`. -/
private lemma no_generic_typeB_three_one_exception
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (net : ModAddNet F 3 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    (htop : ∀ j : ZMod 3, j ≠ 0 → net.w j 0 < net.w 0 0)
    (haMin : ∀ a : ZMod 3, a ≠ 0 → net.U 0 0 < net.U a 0)
    (hbMin : ∀ b : ZMod 3, b ≠ 0 → net.V 0 0 < net.V b 0)
    (hfull0 : ∀ a : ZMod 3, a ≠ 0 → IsFullCell net a (-a)) : False := by
  -- Helper once U 0 0 < U 1 0 < U 2 0 and V 0 0 < V 1 0 < V 2 0
  have finish_ord : ∀ (net3 : ModAddNet F 3 2),
      IsGeneric net3 → AllShiftsTypeB net3 →
      (∀ j : ZMod 3, j ≠ 0 → net3.w j 0 < net3.w 0 0) →
      (∀ a : ZMod 3, a ≠ 0 → IsFullCell net3 a (-a)) →
      net3.U 0 0 < net3.U 1 0 → net3.U 1 0 < net3.U 2 0 →
      net3.V 0 0 < net3.V 1 0 → net3.V 1 0 < net3.V 2 0 → False := by
    intro net3 hg3 hB3 htop3 hfull3 hU01 hU12 hV01 hV12
    -- Step 1: Second-highest class must be 1 (w 2 0 < w 1 0 < w 0 0)
    have hw21 : net3.w 2 0 < net3.w 1 0 := by
      by_contra hge
      have hw12 : net3.w 1 0 < net3.w 2 0 :=
        lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (1 : ZMod 3) ≠ 2) (hg3.injW 0 h))
      have hsec2 : ∀ j : ZMod 3, j ≠ 0 → j ≠ 2 → net3.w j 0 < net3.w 2 0 := by
        intro j hj0 hj2
        rcases zmod3_cases j with rfl | rfl | rfl
        · exact (hj0 rfl).elim
        · exact hw12
        · exact (hj2 rfl).elim
      have hrect2 := typeB_top_or_sec_rectangles net3 hg3 hB3 0 2 hsec2
      obtain ⟨_, _, _, ⟨a2, ha2_nf⟩⟩ := typeB_higher_vs_lower net3 hg3 hB3 hw12
      have hnotBoth : net3.U a2 0 + net3.V (2 - a2) 0 < 0 ∨ net3.U a2 1 + net3.V (2 - a2) 1 < 0 := by
        by_contra hboth
        apply ha2_nf
        constructor
        · by_contra hx
          exact hboth (Or.inl (lt_of_le_of_ne (not_lt.mp hx) (hg3.noZero a2 (2 - a2) 0)))
        · by_contra hy
          exact hboth (Or.inr (lt_of_le_of_ne (not_lt.mp hy) (hg3.noZero a2 (2 - a2) 1)))
      have ha2_maxU : net3.U a2 0 ≤ net3.U 2 0 := by
        rcases zmod3_cases a2 with rfl | rfl | rfl <;> linarith
      have hb2_maxV : net3.V (2 - a2) 0 ≤ net3.V 2 0 := by
        rcases zmod3_cases (2 - a2) with h | h | h <;> rw [h] <;> linarith
      rcases hnotBoth with hXneg | hYneg
      · -- Check X < 0 on all 3 cells (0, 2), (1, 1), (2, 0) of class 2 against (0, 1) or (1, 0) [label 1 ∉ {0, 2}]!
        rcases zmod3_cases a2 with rfl | rfl | rfl
        · have hs : (2 : ZMod 3) - 0 = 2 := by decide
          rw [hs] at hXneg
          rcases hrect2.1 0 2 0 1 (by decide) hXneg le_rfl hV12.le with h | h <;> revert h <;> decide
        · have hs : (2 : ZMod 3) - 1 = 1 := by decide
          rw [hs] at hXneg
          rcases hrect2.1 1 1 1 0 (by decide) hXneg le_rfl hV01.le with h | h <;> revert h <;> decide
        · have hs : (2 : ZMod 3) - 2 = 0 := by decide
          rw [hs] at hXneg
          rcases hrect2.1 2 0 1 0 (by decide) hXneg hU12.le le_rfl with h | h <;> revert h <;> decide
      · -- Check Y < 0 against maximum corner (2, 2) [label 2 + 2 = 1 ∉ {0, 2}]!
        rcases hrect2.2 a2 (2 - a2) 2 2 (add_sub_cancel a2 2) hYneg ha2_maxU hb2_maxV with h | h <;>
          revert h <;> decide
    -- Step 2: Order from low to high is 2, 1, 0; derive lam01 > lam02 > lam12
    have hw10 : net3.w 1 0 < net3.w 0 0 := htop3 1 (by decide)
    have hw20 : net3.w 2 0 < net3.w 0 0 := htop3 2 (by decide)
    obtain ⟨hlam01, hG01_neg, hG01_pos, _⟩ := typeB_higher_vs_lower net3 hg3 hB3 hw10
    obtain ⟨hlam02, hG02_neg, hG02_pos, _⟩ := typeB_higher_vs_lower net3 hg3 hB3 hw20
    let α01 := net3.w 0 0 - net3.w 1 0
    let α02 := net3.w 0 0 - net3.w 2 0
    let α12 := net3.w 1 0 - net3.w 2 0
    let γ01 := net3.w 0 1 - net3.w 1 1
    let γ02 := net3.w 0 1 - net3.w 2 1
    let γ12 := net3.w 1 1 - net3.w 2 1
    have hα01 : 0 < α01 := sub_pos.mpr hw10
    have hα02 : 0 < α02 := sub_pos.mpr hw20
    have hα12 : 0 < α12 := sub_pos.mpr hw21
    let l01 := γ01 / α01
    let l02 := γ02 / α02
    let l12 := γ12 / α12
    -- F_1(1) > F_1(2) from full (1, 2) [class 0] vs (2, 2) [class 1]
    have hF1 : net3.U 2 0 + l01 * net3.U 2 1 < net3.U 1 0 + l01 * net3.U 1 1 := by
      have hp := hG01_pos 1 2 (by decide) (by
        have h := hfull3 1 (by decide)
        have hm1 : (-1 : ZMod 3) = 2 := by decide
        rwa [hm1] at h)
      have hn' := hG01_neg 2 2 (by decide)
      dsimp [l01, α01, γ01]; linarith
    -- F_2(1) < F_2(2) from full (2, 1) [class 0] vs (1, 1) [class 2]
    have hF2 : net3.U 1 0 + l02 * net3.U 1 1 < net3.U 2 0 + l02 * net3.U 2 1 := by
      have hp := hG02_pos 2 1 (by decide) (by
        have h := hfull3 2 (by decide)
        have hm2 : (-2 : ZMod 3) = 1 := by decide
        rwa [hm2] at h)
      have hn' := hG02_neg 1 1 (by decide)
      dsimp [l02, α02, γ02]; linarith
    have hU21_1 : net3.U 2 1 < net3.U 1 1 := (typeB_U_lt_iff net3 hB3 (by decide)).mp hU12
    have hl02_01 : l02 < l01 := by
      have hprod : 0 < (l01 - l02) * (net3.U 1 1 - net3.U 2 1) := by linarith
      have := pos_of_mul_pos_left hprod (sub_pos.mpr hU21_1).le
      linarith
    have hl12_01 : l12 < l01 := by
      have havg : α02 * l02 = α01 * l01 + α12 * l12 := by
        dsimp [l02, l01, l12]
        rw [mul_div_cancel₀ _ hα02.ne', mul_div_cancel₀ _ hα01.ne', mul_div_cancel₀ _ hα12.ne']
        dsimp [γ02, γ01, γ12]; ring
      have hsumα : α02 = α01 + α12 := by dsimp [α02, α01, α12]; ring
      have hlt : α01 * l01 + α12 * l12 < α01 * l01 + α12 * l01 := by
        calc α01 * l01 + α12 * l12 = α02 * l02 := havg.symm
          _ < α02 * l01 := mul_lt_mul_of_pos_left hl02_01 hα02
          _ = α01 * l01 + α12 * l01 := by rw [hsumα]; ring
      exact lt_of_mul_lt_mul_left (by linarith : α12 * l12 < α12 * l01) hα12.le
    -- Follow (0, 1) → (1, 1) → (2, 1)
    let D01 (a b : ZMod 3) : F := (net3.score 0 a b - net3.score 1 a b) / α01
    let D12 (a b : ZMod 3) : F := (net3.score 1 a b - net3.score 2 a b) / α12
    have hD01_01 : D01 0 1 < 0 :=
      div_neg_of_neg_of_pos (sub_neg.mpr (by
        have h := hg3.strict 0 1 0 (by decide)
        have hs : (0 : ZMod 3) + 1 = 1 := by decide
        rwa [hs] at h)) hα01
    have hD12_01 : 0 < D12 0 1 :=
      div_pos (sub_pos.mpr (by
        have h := hg3.strict 0 1 2 (by decide)
        have hs : (0 : ZMod 3) + 1 = 1 := by decide
        rwa [hs] at h)) hα12
    have hD12_11 : D12 1 1 < 0 :=
      div_neg_of_neg_of_pos (sub_neg.mpr (by
        have h := hg3.strict 1 1 1 (by decide)
        have hs : (1 : ZMod 3) + 1 = 2 := by decide
        rwa [hs] at h)) hα12
    have hU10_1 : net3.U 1 1 < net3.U 0 1 := (typeB_U_lt_iff net3 hB3 (by decide)).mp hU01
    have hy_dec : relu (net3.U 1 1 + net3.V 1 1) ≤ relu (net3.U 0 1 + net3.V 1 1) :=
      relu_mono (by linarith)
    have hD_rel : ∀ a b : ZMod 3,
        D01 a b - D12 a b = (l01 - l12) * relu (net3.U a 1 + net3.V b 1) +
          ((net3.β 0 - net3.β 1) / α01 - (net3.β 1 - net3.β 2) / α12) := by
      intro a b
      dsimp [D01, D12, ModAddNet.score, l01, l12, α01, α12, γ01, γ12]
      rw [sum_fin_two, sum_fin_two, sum_fin_two]
      field_simp; ring
    have hD01_11 : D01 1 1 < 0 := by
      have h1 := hD_rel 0 1
      have h2 := hD_rel 1 1
      have hmul_y : (l01 - l12) * relu (net3.U 1 1 + net3.V 1 1) ≤
          (l01 - l12) * relu (net3.U 0 1 + net3.V 1 1) :=
        mul_le_mul_of_nonneg_left hy_dec (sub_pos.mpr hl12_01).le
      linarith
    -- Additive G01 ≤ D01 everywhere since l01 > 0
    let G01 (a b : ZMod 3) : F :=
      (net3.U a 0 + l01 * net3.U a 1) + (net3.V b 0 + l01 * net3.V b 1) +
      (net3.β 0 - net3.β 1) / α01
    have hl01_pos : 0 < l01 := hlam01
    have hG01_11 : G01 1 1 < 0 := by
      have hD_exp : D01 1 1 =
          relu (net3.U 1 0 + net3.V 1 0) + l01 * relu (net3.U 1 1 + net3.V 1 1) +
          (net3.β 0 - net3.β 1) / α01 := by
        dsimp [D01, ModAddNet.score, l01, α01, γ01]
        rw [sum_fin_two, sum_fin_two]; field_simp; ring
      have hx_le : net3.U 1 0 + net3.V 1 0 ≤ relu (net3.U 1 0 + net3.V 1 0) := le_relu _
      have hy_le : l01 * (net3.U 1 1 + net3.V 1 1) ≤ l01 * relu (net3.U 1 1 + net3.V 1 1) :=
        mul_le_mul_of_nonneg_left (le_relu _) hl01_pos.le
      dsimp [G01]; linarith
    have hG01_21_neg : G01 2 1 < 0 := by dsimp [G01]; linarith
    have hG01_21_pos : 0 < G01 2 1 := by
      have h := hG01_pos 2 1 (by decide) (by
        have hf := hfull3 2 (by decide)
        have hm2 : (-2 : ZMod 3) = 1 := by decide
        rwa [hm2] at hf)
      dsimp [G01, l01, α01, γ01]; exact h
    linarith
  -- Order Test on top = 0 aligns U 2 0 - U 1 0 and V 2 0 - V 1 0
  obtain ⟨_, hG1_neg, hG1_pos, _⟩ := typeB_higher_vs_lower net hg hB (htop 1 (by decide))
  obtain ⟨_, hG2_neg, hG2_pos, _⟩ := typeB_higher_vs_lower net hg hB (htop 2 (by decide))
  let l1 := (net.w 0 1 - net.w 1 1) / (net.w 0 0 - net.w 1 0)
  let l2 := (net.w 0 1 - net.w 2 1) / (net.w 0 0 - net.w 2 0)
  have hf1 : IsFullCell net 1 2 := by
    have h := hfull0 1 (by decide)
    have hm1 : (-1 : ZMod 3) = 2 := by decide
    rwa [hm1] at h
  have hf2 : IsFullCell net 2 1 := by
    have h := hfull0 2 (by decide)
    have hm2 : (-2 : ZMod 3) = 1 := by decide
    rwa [hm2] at h
  have hFU1 := sub_pos.mpr (lt_trans (hG1_neg 2 2 (by decide)) (hG1_pos 1 2 (by decide) hf1))
  have hFU2 := sub_pos.mpr (lt_trans (hG2_neg 1 1 (by decide)) (hG2_pos 2 1 (by decide) hf2))
  have hFV1 := sub_pos.mpr (lt_trans (hG1_neg 2 2 (by decide)) (hG1_pos 2 1 (by decide) hf2))
  have hFV2 := sub_pos.mpr (lt_trans (hG2_neg 1 1 (by decide)) (hG2_pos 1 2 (by decide) hf1))
  have hU_ot : 0 < (l1 - l2) * (net.U 1 1 - net.U 2 1) := by dsimp [l1, l2]; linarith
  have hV_ot : 0 < (l1 - l2) * (net.V 1 1 - net.V 2 1) := by dsimp [l1, l2]; linarith
  rcases lt_or_gt_of_ne (fun h => (by decide : (1 : ZMod 3) ≠ 2) (hg.injU 0 h)) with hU12 | hU21
  · have hU21_1 : net.U 2 1 < net.U 1 1 := (typeB_U_lt_iff net hB (by decide)).mp hU12
    have hl_pos : 0 < l1 - l2 := pos_of_mul_pos_left hU_ot (sub_pos.mpr hU21_1).le
    have hV21_1 : 0 < net.V 1 1 - net.V 2 1 := pos_of_mul_pos_right hV_ot hl_pos.le
    have hV12 : net.V 1 0 < net.V 2 0 := (typeB_V_lt_iff net hB (by decide)).mpr (by linarith)
    exact finish_ord net hg hB htop hfull0 (haMin 1 (by decide)) hU12 (hbMin 1 (by decide)) hV12
  · have hU12_1 : net.U 1 1 < net.U 2 1 := (typeB_U_lt_iff net hB (by decide)).mp hU21
    have hl_neg : l1 - l2 < 0 := by
      by_contra hge
      linarith [mul_nonpos_of_nonneg_of_nonpos (not_lt.mp hge) (sub_neg.mpr hU12_1).le]
    have hV12_1 : net.V 1 1 < net.V 2 1 := by
      by_contra hge
      linarith [mul_nonpos_of_nonpos_of_nonneg hl_neg.le (sub_nonneg.mpr (not_lt.mp hge))]
    have hV21 : net.V 2 0 < net.V 1 0 := (typeB_V_lt_iff net hB (by decide)).mpr hV12_1
    let snet := scaleNet (-1 : ZMod 3) net
    have hm1_inv : (-1 : ZMod 3) * (-1) = 1 := by decide
    have hm1_0 : (-1 : ZMod 3) * 0 = 0 := by decide
    have hm1_1 : (-1 : ZMod 3) * 1 = 2 := by decide
    have hm1_2 : (-1 : ZMod 3) * 2 = 1 := by decide
    exact finish_ord snet (scaleNet_generic (-1) (-1) hm1_inv net hg)
      (scaleNet_typeB (-1) (-1) hm1_inv net hB)
      (fun j hj => by
        dsimp [snet, scaleNet]; rw [hm1_0]
        exact htop (-1 * j) (fun h => hj (by
          calc j = (-1 * -1) * j := by rw [hm1_inv, one_mul]
            _ = -1 * (-1 * j) := by ring
            _ = 0 := by rw [h, mul_zero])))
      (fun a ha => by
        dsimp [IsFullCell, snet, scaleNet]
        have hneg : (-1 : ZMod 3) * (-a) = -((-1 : ZMod 3) * a) := by ring
        rw [hneg]
        apply hfull0 (-1 * a)
        intro h; apply ha
        calc a = (-1 * -1) * a := by rw [hm1_inv, one_mul]
          _ = -1 * (-1 * a) := by ring
          _ = 0 := by rw [h, mul_zero])
      (by dsimp [snet, scaleNet]; rw [hm1_0, hm1_1]; exact haMin 2 (by decide))
      (by dsimp [snet, scaleNet]; rw [hm1_1, hm1_2]; exact hU21)
      (by dsimp [snet, scaleNet]; rw [hm1_0, hm1_1]; exact hbMin 2 (by decide))
      (by dsimp [snet, scaleNet]; rw [hm1_1, hm1_2]; exact hV21)

/-- Section 5.2 ("Type B at three, two exceptions"): impossibility when `n = 3`, `top = 0`,
minimum corner `(0, 0)`, maximum corner `(1, 2)`, and `(2, 1)` is full. -/
private lemma no_generic_typeB_three_two_exceptions
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (net : ModAddNet F 3 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    (htop : ∀ j : ZMod 3, j ≠ 0 → net.w j 0 < net.w 0 0)
    (haMin : ∀ a : ZMod 3, a ≠ 0 → net.U 0 0 < net.U a 0)
    (hbMin : ∀ b : ZMod 3, b ≠ 0 → net.V 0 0 < net.V b 0)
    (haMax : ∀ a : ZMod 3, a ≠ 1 → net.U a 0 < net.U 1 0)
    (hbMax : ∀ b : ZMod 3, b ≠ 2 → net.V b 0 < net.V 2 0)
    (hfull21 : IsFullCell net 2 1) : False := by
  have finish_sec1 : ∀ (net3 : ModAddNet F 3 2),
      IsGeneric net3 → AllShiftsTypeB net3 →
      net3.w 2 0 < net3.w 1 0 → net3.w 1 0 < net3.w 0 0 →
      net3.U 0 0 < net3.U 2 0 → net3.U 2 0 < net3.U 1 0 →
      net3.V 0 0 < net3.V 1 0 → net3.V 1 0 < net3.V 2 0 →
      IsFullCell net3 2 1 → False := by
    intro net3 hg3 hB3 hw21 hw10 hU02 hU21 hV01 hV12 hf21
    have hsec1 : ∀ j : ZMod 3, j ≠ 0 → j ≠ 1 → net3.w j 0 < net3.w 1 0 := by
      intro j hj0 hj1
      rcases zmod3_cases j with rfl | rfl | rfl
      · exact (hj0 rfl).elim
      · exact (hj1 rfl).elim
      · exact hw21
    have hrect1 := typeB_top_or_sec_rectangles net3 hg3 hB3 0 1 hsec1
    -- Cell (1, 0) of class 1 is full: (2, 0) excludes X < 0 and (1, 1) excludes Y < 0!
    have hf10 : IsFullCell net3 1 0 := by
      constructor
      · by_contra hXle
        have hXlt := lt_of_le_of_ne (not_lt.mp hXle) (hg3.noZero 1 0 0)
        rcases hrect1.1 1 0 2 0 (by decide) hXlt hU21.le le_rfl with h | h <;> revert h <;> decide
      · by_contra hYle
        have hYlt := lt_of_le_of_ne (not_lt.mp hYle) (hg3.noZero 1 0 1)
        rcases hrect1.2 1 0 1 1 (by decide) hYlt le_rfl hV01.le with h | h <;> revert h <;> decide
    have hw20 : net3.w 2 0 < net3.w 0 0 := lt_trans hw21 hw10
    obtain ⟨_, hG12_neg, hG12_pos, _⟩ := typeB_higher_vs_lower net3 hg3 hB3 hw21
    obtain ⟨_, hG02_neg, hG02_pos, _⟩ := typeB_higher_vs_lower net3 hg3 hB3 hw20
    let l12 := (net3.w 1 1 - net3.w 2 1) / (net3.w 1 0 - net3.w 2 0)
    let l02 := (net3.w 0 1 - net3.w 2 1) / (net3.w 0 0 - net3.w 2 0)
    -- Compare full (1, 0) [class 1] vs (2, 0) and (1, 1) [both class 2]
    have hU_12 : net3.U 2 0 + l12 * net3.U 2 1 < net3.U 1 0 + l12 * net3.U 1 1 := by
      have hp := hG12_pos 1 0 (by decide) hf10
      have hn' := hG12_neg 2 0 (by decide)
      dsimp [l12]; linarith
    have hV_12 : net3.V 1 0 + l12 * net3.V 1 1 < net3.V 0 0 + l12 * net3.V 0 1 := by
      have hp := hG12_pos 1 0 (by decide) hf10
      have hn' := hG12_neg 1 1 (by decide)
      dsimp [l12]; linarith
    -- Compare full (2, 1) [class 0] vs (1, 1) and (2, 0) [both class 2]
    have hU_02 : net3.U 1 0 + l02 * net3.U 1 1 < net3.U 2 0 + l02 * net3.U 2 1 := by
      have hp := hG02_pos 2 1 (by decide) hf21
      have hn' := hG02_neg 1 1 (by decide)
      dsimp [l02]; linarith
    have hV_02 : net3.V 0 0 + l02 * net3.V 0 1 < net3.V 1 0 + l02 * net3.V 1 1 := by
      have hp := hG02_pos 2 1 (by decide) hf21
      have hn' := hG02_neg 2 0 (by decide)
      dsimp [l02]; linarith
    have hU12_1 : net3.U 1 1 < net3.U 2 1 := (typeB_U_lt_iff net3 hB3 (by decide)).mp hU21
    have hV10_1 : net3.V 1 1 < net3.V 0 1 := (typeB_V_lt_iff net3 hB3 (by decide)).mp hV01
    have hprodU : 0 < (l02 - l12) * (net3.U 2 1 - net3.U 1 1) := by linarith
    have hprodV : 0 < (l12 - l02) * (net3.V 0 1 - net3.V 1 1) := by linarith
    have hl_gt : 0 < l02 - l12 := pos_of_mul_pos_left hprodU (sub_pos.mpr hU12_1).le
    have hl_lt : 0 < l12 - l02 := pos_of_mul_pos_left hprodV (sub_pos.mpr hV10_1).le
    linarith
  have hU02 : net.U 0 0 < net.U 2 0 := haMin 2 (by decide)
  have hU21 : net.U 2 0 < net.U 1 0 := haMax 2 (by decide)
  have hV01 : net.V 0 0 < net.V 1 0 := hbMin 1 (by decide)
  have hV12 : net.V 1 0 < net.V 2 0 := hbMax 1 (by decide)
  rcases lt_or_gt_of_ne (fun h => (by decide : (2 : ZMod 3) ≠ 1) (hg.injW 0 h)) with hw21 | hw12
  · exact finish_sec1 net hg hB hw21 (htop 1 (by decide)) hU02 hU21 hV01 hV12 hfull21
  · -- Exchange 1 and 2 via swapCoordsNet + a' = 1 - a, b' = 2 - b (translateNet (-1) (-2) (scaleNet (-1) (swapCoordsNet net)))!
    let netC := swapCoordsNet net
    have hgC : IsGeneric netC := swapCoordsNet_generic net hg
    have hBC : AllShiftsTypeB netC := swapCoordsNet_typeB net hB
    have hm1_inv : (-1 : ZMod 3) * (-1) = 1 := by decide
    let netS := scaleNet (-1 : ZMod 3) netC
    have hgS : IsGeneric netS := scaleNet_generic (-1) (-1) hm1_inv netC hgC
    have hBS : AllShiftsTypeB netS := scaleNet_typeB (-1) (-1) hm1_inv netC hBC
    let netT := translateNet (1 : ZMod 3) (2 : ZMod 3) netS
    have hgT : IsGeneric netT := translateNet_generic 1 2 netS hgS
    have hBT : AllShiftsTypeB netT := translateNet_typeB 1 2 netS hBS
    -- Note netT.U a 0 = net.U (-1 * (a + 1)) 1 = net.U (2 - a) 1? Wait: -1*(a+1) = -a - 1 = 2 - a;
    -- use translateNet (-1) (-2) = translateNet 2 1 so -1*(a + 2) = 1 - a and -1*(b + 1) = 2 - b!
    let netR := translateNet (2 : ZMod 3) (1 : ZMod 3) netS
    have hgR : IsGeneric netR := translateNet_generic 2 1 netS hgS
    have hBR : AllShiftsTypeB netR := translateNet_typeB 2 1 netS hBS
    have hU1_ord1 : net.U 1 1 < net.U 2 1 := (typeB_U_lt_iff net hB (by decide)).mp hU21
    have hU1_ord2 : net.U 2 1 < net.U 0 1 := (typeB_U_lt_iff net hB (by decide)).mp hU02
    have hV1_ord1 : net.V 2 1 < net.V 1 1 := (typeB_V_lt_iff net hB (by decide)).mp hV12
    have hV1_ord2 : net.V 1 1 < net.V 0 1 := (typeB_V_lt_iff net hB (by decide)).mp hV01
    have hw1_12 : net.w 1 1 < net.w 2 1 := (typeB_W_lt_iff net hB (by decide)).mp hw12
    have hw1_20 : net.w 2 1 < net.w 0 1 := (typeB_W_lt_iff net hB (by decide)).mp (htop 2 (by decide))
    exact finish_sec1 netR hgR hBR
      (by
        have h1 : (-1 : ZMod 3) * (2 + (2 + 1)) = 1 := by decide
        have h2 : (-1 : ZMod 3) * (1 + (2 + 1)) = 2 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h1, h2]; exact hw1_12)
      (by
        have h1 : (-1 : ZMod 3) * (1 + (2 + 1)) = 2 := by decide
        have h0 : (-1 : ZMod 3) * (0 + (2 + 1)) = 0 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h1, h0]; exact hw1_20)
      (by
        have h0 : (-1 : ZMod 3) * (0 + 2) = 1 := by decide
        have h2 : (-1 : ZMod 3) * (2 + 2) = 2 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h0, h2]; exact hU1_ord1)
      (by
        have h2 : (-1 : ZMod 3) * (2 + 2) = 2 := by decide
        have h1 : (-1 : ZMod 3) * (1 + 2) = 0 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h2, h1]; exact hU1_ord2)
      (by
        have h0 : (-1 : ZMod 3) * (0 + 1) = 2 := by decide
        have h1 : (-1 : ZMod 3) * (1 + 1) = 1 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h0, h1]; exact hV1_ord1)
      (by
        have h1 : (-1 : ZMod 3) * (1 + 1) = 1 := by decide
        have h2 : (-1 : ZMod 3) * (2 + 1) = 0 := by decide
        dsimp [netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [h1, h2]; exact hV1_ord2)
      (by
        have hu : (-1 : ZMod 3) * (2 + 2) = 2 := by decide
        have hv : (-1 : ZMod 3) * (1 + 1) = 1 := by decide
        dsimp [IsFullCell, netR, netS, netC, translateNet, scaleNet, swapCoordsNet]
        rw [hu, hv]; exact ⟨hfull21.2, hfull21.1⟩)

/-- Section 4.4 ("Type B at five, two exceptions"): impossibility when `n = 5`, `top = 0`,
minimum corner `(0, 0)`, maximum corner `(1, 4)`, and rows `2, 3, 4` are full in class `0`. -/
private lemma no_generic_typeB_five_two_exceptions
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (net : ModAddNet F 5 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net)
    (htop : ∀ j : ZMod 5, j ≠ 0 → net.w j 0 < net.w 0 0)
    (haMin : ∀ a : ZMod 5, a ≠ 0 → net.U 0 0 < net.U a 0)
    (hbMin : ∀ b : ZMod 5, b ≠ 0 → net.V 0 0 < net.V b 0)
    (haMax : ∀ a : ZMod 5, a ≠ 1 → net.U a 0 < net.U 1 0)
    (hbMax : ∀ b : ZMod 5, b ≠ 4 → net.V b 0 < net.V 4 0)
    (hfull0 : ∀ a : ZMod 5, a ≠ 0 → a ≠ 1 → IsFullCell net a (-a)) : False := by
  -- Helper once U : (0, 2, 3, 4, 1) and V : (0, 1, 2, 3, 4)
  have finish_five_ord : ∀ (net5 : ModAddNet F 5 2),
      IsGeneric net5 → AllShiftsTypeB net5 →
      (∀ j : ZMod 5, j ≠ 0 → net5.w j 0 < net5.w 0 0) →
      net5.U 0 0 < net5.U 2 0 → net5.U 2 0 < net5.U 3 0 →
      net5.U 3 0 < net5.U 4 0 → net5.U 4 0 < net5.U 1 0 →
      net5.V 0 0 < net5.V 1 0 → net5.V 1 0 < net5.V 2 0 →
      net5.V 2 0 < net5.V 3 0 → net5.V 3 0 < net5.V 4 0 → False := by
    intro net5 hg5 hB5 htop5 hU02 hU23 hU34 hU41 hV01 hV12 hV23 hV34
    -- Pick second-highest class k ∈ {1, 2, 3, 4} (argmax of w_{·,0} on univ.erase 0)
    let nonZero : Finset (ZMod 5) := Finset.univ.erase 0
    have hnz_ne : nonZero.Nonempty := ⟨1, Finset.mem_erase.mpr ⟨by decide, Finset.mem_univ 1⟩⟩
    let wMax : F := (nonZero.image (fun c => net5.w c 0)).max' (hnz_ne.image _)
    have hwMax_mem : wMax ∈ nonZero.image (fun c => net5.w c 0) :=
      Finset.max'_mem (nonZero.image (fun c => net5.w c 0)) (hnz_ne.image _)
    obtain ⟨k, hk_mem, hkw_eq⟩ := Finset.mem_image.mp hwMax_mem
    have hk_ne0 : k ≠ 0 := (Finset.mem_erase.mp hk_mem).1
    have hk_above : ∀ j : ZMod 5, j ≠ 0 → j ≠ k → net5.w j 0 < net5.w k 0 := by
      intro j hj0 hjk
      have hj_le : net5.w j 0 ≤ net5.w k 0 := by
        rw [hkw_eq]
        exact Finset.le_max' (nonZero.image (fun c => net5.w c 0)) (net5.w j 0)
          (Finset.mem_image_of_mem (fun c => net5.w c 0) (Finset.mem_erase.mpr ⟨hj0, Finset.mem_univ j⟩))
      exact lt_of_le_of_ne hj_le (fun h => hjk (hg5.injW 0 h))
    have hrectk := typeB_top_or_sec_rectangles net5 hg5 hB5 0 k hk_above
    -- Non-full cell (a, b) of k can ONLY be (2,0) [k=2], (0,1) [k=1], (4,4) [k=3], or (1,3) [k=4]!
    have hk_nonfull_only : ∀ a b : ZMod 5, a + b = k → ¬ IsFullCell net5 a b →
        (a = 2 ∧ b = 0) ∨ (a = 0 ∧ b = 1) ∨ (a = 4 ∧ b = 4) ∨ (a = 1 ∧ b = 3) := by
      intro a b hab hnf
      have hXY : net5.U a 0 + net5.V b 0 < 0 ∨ net5.U a 1 + net5.V b 1 < 0 := by
        by_contra hboth
        apply hnf
        constructor
        · by_contra hx; exact hboth (Or.inl (lt_of_le_of_ne (not_lt.mp hx) (hg5.noZero a b 0)))
        · by_contra hy; exact hboth (Or.inr (lt_of_le_of_ne (not_lt.mp hy) (hg5.noZero a b 1)))
      have hU2_le : ∀ x : ZMod 5, x ≠ 0 → net5.U 2 0 ≤ net5.U x 0 := by
        intro x hx; rcases zmod5_cases x with rfl | rfl | rfl | rfl | rfl
        · exact (hx rfl).elim
        · linarith
        · exact le_rfl
        · linarith
        · linarith
      have hU0_le : ∀ x : ZMod 5, net5.U 0 0 ≤ net5.U x 0 := by
        intro x; rcases zmod5_cases x with rfl | rfl | rfl | rfl | rfl <;> linarith
      have hV0_le : ∀ y : ZMod 5, net5.V 0 0 ≤ net5.V y 0 := by
        intro y; rcases zmod5_cases y with rfl | rfl | rfl | rfl | rfl <;> linarith
      have hV1_le : ∀ y : ZMod 5, y ≠ 0 → net5.V 1 0 ≤ net5.V y 0 := by
        intro y hy; rcases zmod5_cases y with rfl | rfl | rfl | rfl | rfl
        · exact (hy rfl).elim
        · exact le_rfl
        · linarith
        · linarith
        · linarith
      have hU_le4 : ∀ x : ZMod 5, x ≠ 1 → net5.U x 0 ≤ net5.U 4 0 := by
        intro x hx; rcases zmod5_cases x with rfl | rfl | rfl | rfl | rfl
        · linarith
        · exact (hx rfl).elim
        · linarith
        · linarith
        · exact le_rfl
      have hU_le1 : ∀ x : ZMod 5, net5.U x 0 ≤ net5.U 1 0 := by
        intro x; rcases zmod5_cases x with rfl | rfl | rfl | rfl | rfl <;> linarith
      have hV_le4 : ∀ y : ZMod 5, net5.V y 0 ≤ net5.V 4 0 := by
        intro y; rcases zmod5_cases y with rfl | rfl | rfl | rfl | rfl <;> linarith
      have hV_le3 : ∀ y : ZMod 5, y ≠ 4 → net5.V y 0 ≤ net5.V 3 0 := by
        intro y hy; rcases zmod5_cases y with rfl | rfl | rfl | rfl | rfl
        · linarith
        · linarith
        · linarith
        · exact le_rfl
        · exact (hy rfl).elim
      rcases hXY with hX | hY
      · by_cases ha0 : a = 0
        · subst ha0
          have hb0 : b ≠ 0 := fun hb => hk_ne0 (by rw [← hab, hb]; decide)
          have h01 := hrectk.1 0 b 0 1 hab hX le_rfl (hV1_le b hb0)
          rcases h01 with h | h
          · exfalso; exact (by decide : (0 : ZMod 5) + 1 ≠ 0) h
          · have hb1 : b = 1 := by rw [← h, zero_add] at hab; exact hab
            exact Or.inr (Or.inl ⟨rfl, hb1⟩)
        · have h20 := hrectk.1 a b 2 0 hab hX (hU2_le a ha0) (hV0_le b)
          rcases h20 with h | h
          · exfalso; exact (by decide : (2 : ZMod 5) + 0 ≠ 0) h
          · have hk2 : k = 2 := h.symm
            by_cases hb0 : b = 0
            · subst hb0
              have ha2 : a = 2 := by rw [add_zero, hk2] at hab; exact hab
              exact Or.inl ⟨ha2, rfl⟩
            · have h01 := hrectk.1 a b 0 1 hab hX (hU0_le a) (hV1_le b hb0)
              rcases h01 with h' | h'
              · exfalso; exact (by decide : (0 : ZMod 5) + 1 ≠ 0) h'
              · rw [hk2] at h'
                exfalso; exact (by decide : (0 : ZMod 5) + 1 ≠ 2) h'
      · by_cases ha1 : a = 1
        · subst ha1
          have hb4 : b ≠ 4 := fun hb => hk_ne0 (by rw [← hab, hb]; decide)
          have h13 := hrectk.2 1 b 1 3 hab hY le_rfl (hV_le3 b hb4)
          rcases h13 with h | h
          · exfalso; exact (by decide : (1 : ZMod 5) + 3 ≠ 0) h
          · have hk4 : k = 4 := by rw [← h]; decide
            have hb3 : b = 3 := by
              have : (1 : ZMod 5) + b = 1 + 3 := hab.trans (by rw [hk4]; decide)
              exact add_left_cancel this
            exact Or.inr (Or.inr (Or.inr ⟨rfl, hb3⟩))
        · have h44 := hrectk.2 a b 4 4 hab hY (hU_le4 a ha1) (hV_le4 b)
          rcases h44 with h | h
          · exfalso; exact (by decide : (4 : ZMod 5) + 4 ≠ 0) h
          · have hk3 : k = 3 := by rw [← h]; decide
            by_cases hb4 : b = 4
            · subst hb4
              have ha4 : a = 4 := by
                have : a + (4 : ZMod 5) = 4 + 4 := hab.trans (by rw [hk3]; decide)
                exact add_right_cancel this
              exact Or.inr (Or.inr (Or.inl ⟨ha4, rfl⟩))
            · have h13 := hrectk.2 a b 1 3 hab hY (hU_le1 a) (hV_le3 b hb4)
              rcases h13 with h' | h'
              · exfalso; exact (by decide : (1 : ZMod 5) + 3 ≠ 0) h'
              · rw [hk3] at h'
                exfalso; exact (by decide : (1 : ZMod 5) + 3 ≠ 3) h'
    -- Two-step Order Test helper on anchor k with step d when k+d, k-d ≠ 0, k
    have two_step_clash : ∀ (d a1 a2 : ZMod 5),
        k + d ≠ 0 → k + d ≠ k → k - d ≠ 0 → k - d ≠ k →
        IsFullCell net5 a1 (k - a1) → IsFullCell net5 (a1 + d) (k - (a1 + d)) →
        IsFullCell net5 a2 (k - a2) → IsFullCell net5 (a2 + d) (k - (a2 + d)) →
        net5.U a1 0 < net5.U (a1 + d) 0 → net5.U (a2 + d) 0 < net5.U a2 0 → False := by
      intro d a1 a2 hkd0 hkdk hkmd0 hkmdk hf_a1 hf_a1d hf_a2 hf_a2d hinc hdec
      obtain ⟨_, hGp_neg, hGp_pos, _⟩ := typeB_higher_vs_lower net5 hg5 hB5 (hk_above (k + d) hkd0 hkdk)
      obtain ⟨_, hGm_neg, hGm_pos, _⟩ := typeB_higher_vs_lower net5 hg5 hB5 (hk_above (k - d) hkmd0 hkmdk)
      let lp := (net5.w k 1 - net5.w (k + d) 1) / (net5.w k 0 - net5.w (k + d) 0)
      let lm := (net5.w k 1 - net5.w (k - d) 1) / (net5.w k 0 - net5.w (k - d) 0)
      have hp1 : 0 < (net5.U a1 0 + lp * net5.U a1 1) - (net5.U (a1 + d) 0 + lp * net5.U (a1 + d) 1) := by
        have h1 := hGp_pos a1 (k - a1) (add_sub_cancel a1 k) hf_a1
        have h2 := hGp_neg (a1 + d) (k - a1) (by ring)
        dsimp [lp]; linarith
      have hm1 : 0 < (net5.U (a1 + d) 0 + lm * net5.U (a1 + d) 1) - (net5.U a1 0 + lm * net5.U a1 1) := by
        have h1 := hGm_pos (a1 + d) (k - (a1 + d)) (add_sub_cancel (a1 + d) k) hf_a1d
        have h2 := hGm_neg a1 (k - (a1 + d)) (by ring)
        dsimp [lm]; linarith
      have hot1 : 0 < (lp - lm) * (net5.U a1 1 - net5.U (a1 + d) 1) := by linarith
      have hp2 : 0 < (net5.U a2 0 + lp * net5.U a2 1) - (net5.U (a2 + d) 0 + lp * net5.U (a2 + d) 1) := by
        have h1 := hGp_pos a2 (k - a2) (add_sub_cancel a2 k) hf_a2
        have h2 := hGp_neg (a2 + d) (k - a2) (by ring)
        dsimp [lp]; linarith
      have hm2 : 0 < (net5.U (a2 + d) 0 + lm * net5.U (a2 + d) 1) - (net5.U a2 0 + lm * net5.U a2 1) := by
        have h1 := hGm_pos (a2 + d) (k - (a2 + d)) (add_sub_cancel (a2 + d) k) hf_a2d
        have h2 := hGm_neg a2 (k - (a2 + d)) (by ring)
        dsimp [lm]; linarith
      have hot2 : 0 < (lp - lm) * (net5.U a2 1 - net5.U (a2 + d) 1) := by linarith
      have hd_ne : d ≠ 0 := fun hd0 => by rw [hd0, add_zero] at hkdk; exact hkdk rfl
      have hU1_a1 : net5.U (a1 + d) 1 < net5.U a1 1 :=
        (typeB_U_lt_iff net5 hB5 (self_ne_add_of_ne_zero a1 hd_ne)).mp hinc
      have hU1_a2 : net5.U a2 1 < net5.U (a2 + d) 1 :=
        ((typeB_U_lt_iff net5 hB5 (add_ne_self_of_ne_zero a2 hd_ne)).mp hdec)
      have hlp_pos : 0 < lp - lm := pos_of_mul_pos_left hot1 (sub_pos.mpr hU1_a1).le
      have hlp_neg : 0 < net5.U a2 1 - net5.U (a2 + d) 1 := pos_of_mul_pos_right hot2 hlp_pos.le
      linarith
    have full_if_not_exc : ∀ a : ZMod 5,
        ¬ ((a = 2 ∧ k - a = 0) ∨ (a = 0 ∧ k - a = 1) ∨ (a = 4 ∧ k - a = 4) ∨ (a = 1 ∧ k - a = 3)) →
        IsFullCell net5 a (k - a) := by
      intro a hnot
      by_contra hnf
      exact hnot (hk_nonfull_only a (k - a) (add_sub_cancel a k) hnf)
    -- Dispatch the 4 table rows k = 1, 2, 3, 4!
    rcases zmod5_cases k with rfl | rfl | rfl | rfl | rfl
    · exact hk_ne0 rfl
    · -- Row 2 of table: k = 1, e = (0, 1), d = 2, steps 2 → 4 (+) and 1 → 3 (-)
      exact two_step_clash 2 2 1 (by decide) (by decide) (by decide) (by decide)
        (full_if_not_exc 2 (by decide)) (full_if_not_exc (2 + 2) (by decide))
        (full_if_not_exc 1 (by decide)) (full_if_not_exc (1 + 2) (by decide))
        (by
          have h : (2 : ZMod 5) + 2 = 4 := by decide
          rw [h]; linarith)
        (by
          have h : (1 : ZMod 5) + 2 = 3 := by decide
          rw [h]; linarith)
    · -- Row 1 of table: k = 2, e = (2, 0), d = 1, steps 3 → 4 (+) and 4 → 0 (-)
      exact two_step_clash 1 3 4 (by decide) (by decide) (by decide) (by decide)
        (full_if_not_exc 3 (by decide)) (full_if_not_exc (3 + 1) (by decide))
        (full_if_not_exc 4 (by decide)) (full_if_not_exc (4 + 1) (by decide))
        (by
          have h : (3 : ZMod 5) + 1 = 4 := by decide
          rw [h]; linarith)
        (by
          have h : (4 : ZMod 5) + 1 = 0 := by decide
          rw [h]; linarith)
    · -- Row 3 of table: k = 3, e = (4, 4), d = 1, steps 0 → 1 (+) and 1 → 2 (-)
      exact two_step_clash 1 0 1 (by decide) (by decide) (by decide) (by decide)
        (full_if_not_exc 0 (by decide)) (full_if_not_exc (0 + 1) (by decide))
        (full_if_not_exc 1 (by decide)) (full_if_not_exc (1 + 1) (by decide))
        (by
          have h : (0 : ZMod 5) + 1 = 1 := by decide
          rw [h]; linarith)
        (by
          have h : (1 : ZMod 5) + 1 = 2 := by decide
          rw [h]; linarith)
    · -- Row 4 of table: k = 4, e = (1, 3), d = 2, steps 0 → 2 (+) and 3 → 0 (-)
      exact two_step_clash 2 0 3 (by decide) (by decide) (by decide) (by decide)
        (full_if_not_exc 0 (by decide)) (full_if_not_exc (0 + 2) (by decide))
        (full_if_not_exc 3 (by decide)) (full_if_not_exc (3 + 2) (by decide))
        (by
          have h : (0 : ZMod 5) + 2 = 2 := by decide
          rw [h]; linarith)
        (by
          have h : (3 : ZMod 5) + 2 = 0 := by decide
          rw [h]; linarith)
  -- Order Test with d = 1 on top = 0 forces (2, 3, 4) in U and (1, 2, 3) in V to move in same direction!
  obtain ⟨_, hG1_neg, hG1_pos, _⟩ := typeB_higher_vs_lower net hg hB (htop 1 (by decide))
  obtain ⟨_, hG4_neg, hG4_pos, _⟩ := typeB_higher_vs_lower net hg hB (htop 4 (by decide))
  let l1 := (net.w 0 1 - net.w 1 1) / (net.w 0 0 - net.w 1 0)
  let l4 := (net.w 0 1 - net.w 4 1) / (net.w 0 0 - net.w 4 0)
  have hf2 : IsFullCell net 2 3 := by
    have h := hfull0 2 (by decide) (by decide)
    have hm : (-2 : ZMod 5) = 3 := by decide
    rwa [hm] at h
  have hf3 : IsFullCell net 3 2 := by
    have h := hfull0 3 (by decide) (by decide)
    have hm : (-3 : ZMod 5) = 2 := by decide
    rwa [hm] at h
  have hf4 : IsFullCell net 4 1 := by
    have h := hfull0 4 (by decide) (by decide)
    have hm : (-4 : ZMod 5) = 1 := by decide
    rwa [hm] at h
  have hotU23 : 0 < (l1 - l4) * (net.U 2 1 - net.U 3 1) := by
    have h1 := hG1_pos 2 3 (by decide) hf2; have h2 := hG1_neg 3 3 (by decide)
    have h3 := hG4_pos 3 2 (by decide) hf3; have h4 := hG4_neg 2 2 (by decide)
    dsimp [l1, l4]; linarith
  have hotU34 : 0 < (l1 - l4) * (net.U 3 1 - net.U 4 1) := by
    have h1 := hG1_pos 3 2 (by decide) hf3; have h2 := hG1_neg 4 2 (by decide)
    have h3 := hG4_pos 4 1 (by decide) hf4; have h4 := hG4_neg 3 1 (by decide)
    dsimp [l1, l4]; linarith
  have hotV12 : 0 < (l1 - l4) * (net.V 1 1 - net.V 2 1) := by
    have h1 := hG1_pos 4 1 (by decide) hf4; have h2 := hG1_neg 4 2 (by decide)
    have h3 := hG4_pos 3 2 (by decide) hf3; have h4 := hG4_neg 3 1 (by decide)
    dsimp [l1, l4]; linarith
  have hotV23 : 0 < (l1 - l4) * (net.V 2 1 - net.V 3 1) := by
    have h1 := hG1_pos 3 2 (by decide) hf3; have h2 := hG1_neg 3 3 (by decide)
    have h3 := hG4_pos 2 3 (by decide) hf2; have h4 := hG4_neg 2 2 (by decide)
    dsimp [l1, l4]; linarith
  rcases lt_or_gt_of_ne (fun h => (by decide : (2 : ZMod 5) ≠ 3) (hg.injU 0 h)) with hU23 | hU32
  · have hU32_1 : net.U 3 1 < net.U 2 1 := (typeB_U_lt_iff net hB (by decide)).mp hU23
    have hlp : 0 < l1 - l4 := pos_of_mul_pos_left hotU23 (sub_pos.mpr hU32_1).le
    have hU34 : net.U 3 0 < net.U 4 0 :=
      (typeB_U_lt_iff net hB (by decide)).mpr (by linarith [pos_of_mul_pos_right hotU34 hlp.le])
    have hV12 : net.V 1 0 < net.V 2 0 :=
      (typeB_V_lt_iff net hB (by decide)).mpr (by linarith [pos_of_mul_pos_right hotV12 hlp.le])
    have hV23 : net.V 2 0 < net.V 3 0 :=
      (typeB_V_lt_iff net hB (by decide)).mpr (by linarith [pos_of_mul_pos_right hotV23 hlp.le])
    exact finish_five_ord net hg hB htop
      (haMin 2 (by decide)) hU23 hU34 (haMax 4 (by decide))
      (hbMin 1 (by decide)) hV12 hV23 (hbMax 3 (by decide))
  · -- Decreasing lists: swap operands and negate both indices (scaleNet (-1) (swapOperandsNet net))!
    have hU23_1 : net.U 2 1 < net.U 3 1 := (typeB_U_lt_iff net hB (by decide)).mp hU32
    have hln : l1 - l4 < 0 := by
      by_contra hge
      linarith [mul_nonpos_of_nonneg_of_nonpos (not_lt.mp hge) (sub_neg.mpr hU23_1).le]
    have hU43 : net.U 4 0 < net.U 3 0 := by
      apply (typeB_U_lt_iff net hB (by decide)).mpr
      by_contra hge
      linarith [mul_nonpos_of_nonpos_of_nonneg hln.le (sub_nonneg.mpr (not_lt.mp hge))]
    have hV21 : net.V 2 0 < net.V 1 0 := by
      apply (typeB_V_lt_iff net hB (by decide)).mpr
      by_contra hge
      linarith [mul_nonpos_of_nonpos_of_nonneg hln.le (sub_nonneg.mpr (not_lt.mp hge))]
    have hV32 : net.V 3 0 < net.V 2 0 := by
      apply (typeB_V_lt_iff net hB (by decide)).mpr
      by_contra hge
      linarith [mul_nonpos_of_nonpos_of_nonneg hln.le (sub_nonneg.mpr (not_lt.mp hge))]
    let hm1_inv : (-1 : ZMod 5) * (-1) = 1 := by decide
    let rnet := scaleNet (-1 : ZMod 5) (swapOperandsNet net)
    have hrg : IsGeneric rnet :=
      scaleNet_generic (-1) (-1) hm1_inv _ (swapOperandsNet_generic net hg)
    have hrB : AllShiftsTypeB rnet :=
      scaleNet_typeB (-1) (-1) hm1_inv _ (swapOperandsNet_typeB net hB)
    have hm0 : (-1 : ZMod 5) * 0 = 0 := by decide
    have hm1 : (-1 : ZMod 5) * 1 = 4 := by decide
    have hm2 : (-1 : ZMod 5) * 2 = 3 := by decide
    have hm3 : (-1 : ZMod 5) * 3 = 2 := by decide
    have hm4 : (-1 : ZMod 5) * 4 = 1 := by decide
    exact finish_five_ord rnet hrg hrB
      (fun j hj => by
        dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm0]
        exact htop (-1 * j) (fun h => hj (by
          calc j = (-1 * -1) * j := by rw [hm1_inv, one_mul]
            _ = -1 * (-1 * j) := by ring
            _ = 0 := by rw [h, mul_zero])))
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm0, hm2]; exact hbMin 3 (by decide))
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm2, hm3]; exact hV32)
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm3, hm4]; exact hV21)
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm4, hm1]; exact hbMax 1 (by decide))
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm0, hm1]; exact haMin 4 (by decide))
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm1, hm2]; exact hU43)
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm2, hm3]; exact hU32)
      (by dsimp [rnet, scaleNet, swapOperandsNet]; rw [hm3, hm4]; exact haMax 2 (by decide))

/-- Theorem (Sections 4 & 5): No generic width-2 strict solution can be globally Type B
at any odd prime `n ≥ 3`. -/
theorem no_generic_typeB_odd_prime
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    {n : ℕ} (hn_prime : Nat.Prime n) (hn : 3 ≤ n)
    (net : ModAddNet F n 2) (hg : IsGeneric net) (hB : AllShiftsTypeB net) : False := by
  have : NeZero n := ⟨hn_prime.ne_zero⟩
  -- Pick highest class `top` and corner indices `aMin, bMin, aMax, bMax`
  obtain ⟨top, htop⟩ := exists_argmax_zmod (fun c => net.w c 0) (hg.injW 0)
  obtain ⟨aMin, haMin⟩ := exists_argmin_zmod (fun a => net.U a 0) (hg.injU 0)
  obtain ⟨bMin, hbMin⟩ := exists_argmin_zmod (fun b => net.V b 0) (hg.injV 0)
  obtain ⟨aMax, haMax⟩ := exists_argmax_zmod (fun a => net.U a 0) (hg.injU 0)
  obtain ⟨bMax, hbMax⟩ := exists_argmax_zmod (fun b => net.V b 0) (hg.injV 0)
  have hcorners := typeB_top_corners net hg hB top aMin bMin aMax bMax htop haMin hbMin haMax hbMax
  have htop_m1_ne : top - 1 ≠ top := fun h =>
    one_ne_zero_zmod hn (by calc (1 : ZMod n) = top - (top - 1) := by ring
      _ = top - top := by rw [h]
      _ = 0 := sub_self top)
  obtain ⟨_, _, _, ⟨aExc, haExc_nf⟩⟩ :=
    typeB_higher_vs_lower net hg hB (htop (top - 1) htop_m1_ne)
  -- Every non-full cell (a, top - a) of `top` must equal either (aMin, bMin) or (aMax, bMax)
  have hnf_corner : ∀ a : ZMod n, ¬ IsFullCell net a (top - a) →
      (a = aMin ∧ top - a = bMin) ∨ (a = aMax ∧ top - a = bMax) := by
    intro a hnf
    have hXY : net.U a 0 + net.V (top - a) 0 < 0 ∨ net.U a 1 + net.V (top - a) 1 < 0 := by
      by_contra hboth
      apply hnf
      constructor
      · by_contra hx; exact hboth (Or.inl (lt_of_le_of_ne (not_lt.mp hx) (hg.noZero a (top - a) 0)))
      · by_contra hy; exact hboth (Or.inr (lt_of_le_of_ne (not_lt.mp hy) (hg.noZero a (top - a) 1)))
    rcases hXY with hX | hY
    · exact Or.inl (hcorners.1 a (top - a) (add_sub_cancel a top) hX)
    · exact Or.inr (hcorners.2 a (top - a) (add_sub_cancel a top) hY)
  -- Helper for the 1-exception case once the unique non-full cell is the minimum corner
  have run_one_exc_min : ∀ (net1 : ModAddNet F n 2) (hg1 : IsGeneric net1) (hB1 : AllShiftsTypeB net1)
      (top1 aM bM : ZMod n),
      (∀ j ≠ top1, net1.w j 0 < net1.w top1 0) →
      (∀ a ≠ aM, net1.U aM 0 < net1.U a 0) →
      (∀ b ≠ bM, net1.V bM 0 < net1.V b 0) →
      aM + bM = top1 →
      (∀ a : ZMod n, a ≠ aM → IsFullCell net1 a (top1 - a)) → False := by
    intro net1 hg1 hB1 top1 aM bM htop1 haM hbM habM hfullM
    let tnet := translateNet aM bM net1
    have htg : IsGeneric tnet := translateNet_generic aM bM net1 hg1
    have htB : AllShiftsTypeB tnet := translateNet_typeB aM bM net1 hB1
    have ht_top : ∀ j : ZMod n, j ≠ 0 → tnet.w j 0 < tnet.w 0 0 := by
      intro j hj; dsimp [tnet, translateNet]; rw [zero_add, habM]
      exact htop1 (j + top1) (fun h => hj (add_right_cancel (h.trans (zero_add top1).symm)))
    have ht_aMin : ∀ a : ZMod n, a ≠ 0 → tnet.U 0 0 < tnet.U a 0 := by
      intro a ha; dsimp [tnet, translateNet]; rw [zero_add]
      exact haM (a + aM) (fun h => ha (add_right_cancel (h.trans (zero_add aM).symm)))
    have ht_bMin : ∀ b : ZMod n, b ≠ 0 → tnet.V 0 0 < tnet.V b 0 := by
      intro b hb; dsimp [tnet, translateNet]; rw [zero_add]
      exact hbM (b + bM) (fun h => hb (add_right_cancel (h.trans (zero_add bM).symm)))
    have ht_full : ∀ a : ZMod n, a ≠ 0 → IsFullCell tnet a (-a) := by
      intro a ha; dsimp [IsFullCell, tnet, translateNet]
      have heq : -a + bM = top1 - (a + aM) := by rw [← habM]; ring
      rw [heq]
      exact hfullM (a + aM) (fun h => ha (add_right_cancel (h.trans (zero_add aM).symm)))
    by_cases hn4 : 4 ≤ n
    · apply one_exception_contradiction hn4 tnet 1 (-1)
      · intro x y hxy
        have hd : y - x ≠ 0 := sub_ne_zero.mpr (Ne.symm hxy)
        have h := (htB (y - x) hd).1 x
        have heq : x + (y - x) = y := add_sub_cancel x y
        rw [heq] at h
        linarith [show (tnet.U y 0 - tnet.U x 0) * (-1 * (tnet.U y 1 - tnet.U x 1)) =
          -((tnet.U y 0 - tnet.U x 0) * (tnet.U y 1 - tnet.U x 1)) by ring]
      · intro d hd
        obtain ⟨hlam, hneg, hpos, _⟩ := typeB_higher_vs_lower tnet htg htB (ht_top d hd)
        refine ⟨(tnet.w 0 1 - tnet.w d 1) / (tnet.w 0 0 - tnet.w d 0), hlam, fun a ha => ?_⟩
        have h1 := hpos a (-a) (add_neg_cancel a) (ht_full a ha)
        have h2 := hneg (a + d) (-a) (by ring)
        linarith
    · have hn3 : n = 3 := by omega
      subst hn3
      exact no_generic_typeB_three_one_exception tnet htg htB ht_top ht_aMin ht_bMin ht_full
  -- Split on whether min-corner and max-corner are BOTH non-full cells of `top`, or only one is!
  by_cases hMin_top : aMin + bMin = top ∧ ¬ IsFullCell net aMin bMin
  · by_cases hMax_top : aMax + bMax = top ∧ ¬ IsFullCell net aMax bMax
    · -- TWO EXCEPTIONS: both (aMin, bMin) and (aMax, bMax) belong to `top`!
      let tnet := translateNet aMin bMin net
      have htg : IsGeneric tnet := translateNet_generic aMin bMin net hg
      have htB : AllShiftsTypeB tnet := translateNet_typeB aMin bMin net hB
      let r : ZMod n := aMax - aMin
      have hr_ne0 : r ≠ 0 := sub_ne_zero.mpr fun h => by
        have h1_ne : aMin + 1 ≠ aMin := add_ne_self_of_ne_zero aMin (one_ne_zero_zmod hn)
        have hlt1 : net.U aMin 0 < net.U (aMin + 1) 0 := haMin (aMin + 1) h1_ne
        have hlt2 : net.U (aMin + 1) 0 < net.U aMax 0 :=
          haMax (aMin + 1) (by rw [h]; exact h1_ne)
        rw [h] at hlt2
        linarith
      obtain ⟨rInv, hrInv⟩ := zmod_prime_exists_inv hn_prime r hr_ne0
      let snet := scaleNet r tnet
      have hsg : IsGeneric snet := scaleNet_generic r rInv hrInv tnet htg
      have hsB : AllShiftsTypeB snet := scaleNet_typeB r rInv hrInv tnet htB
      have hs_top : ∀ j : ZMod n, j ≠ 0 → snet.w j 0 < snet.w 0 0 := by
        intro j hj; dsimp [snet, tnet, scaleNet, translateNet]
        rw [mul_zero, zero_add, hMin_top.1]
        apply htop
        intro h
        have h0 : r * j = 0 := add_right_cancel (h.trans (zero_add top).symm)
        apply hj
        calc j = (rInv * r) * j := by rw [hrInv, one_mul]
          _ = rInv * (r * j) := by ring
          _ = 0 := by rw [h0, mul_zero]
      have hs_aMin : ∀ a : ZMod n, a ≠ 0 → snet.U 0 0 < snet.U a 0 := by
        intro a ha; dsimp [snet, tnet, scaleNet, translateNet]; rw [mul_zero, zero_add]
        apply haMin
        intro h
        have h0 : r * a = 0 := add_right_cancel (h.trans (zero_add aMin).symm)
        apply ha
        calc a = (rInv * r) * a := by rw [hrInv, one_mul]
          _ = rInv * (r * a) := by ring
          _ = 0 := by rw [h0, mul_zero]
      have hs_bMin : ∀ b : ZMod n, b ≠ 0 → snet.V 0 0 < snet.V b 0 := by
        intro b hb; dsimp [snet, tnet, scaleNet, translateNet]; rw [mul_zero, zero_add]
        apply hbMin
        intro h
        have h0 : r * b = 0 := add_right_cancel (h.trans (zero_add bMin).symm)
        apply hb
        calc b = (rInv * r) * b := by rw [hrInv, one_mul]
          _ = rInv * (r * b) := by ring
          _ = 0 := by rw [h0, mul_zero]
      have hr1_aMax : r * 1 + aMin = aMax := by dsimp [r]; ring
      have hrm1_bMax : r * (-1) + bMin = bMax := by
        dsimp [r]
        have hsum : aMin + bMin = aMax + bMax := hMin_top.1.trans hMax_top.1.symm
        calc (aMax - aMin) * (-1) + bMin = (aMin + bMin) - aMax := by ring
          _ = (aMax + bMax) - aMax := by rw [hsum]
          _ = bMax := by ring
      have hs_aMax : ∀ a : ZMod n, a ≠ 1 → snet.U a 0 < snet.U 1 0 := by
        intro a ha; dsimp [snet, tnet, scaleNet, translateNet]; rw [hr1_aMax]
        apply haMax
        intro h
        have h1 : r * a = r * 1 := add_right_cancel (h.trans hr1_aMax.symm)
        apply ha
        calc a = (rInv * r) * a := by rw [hrInv, one_mul]
          _ = rInv * (r * a) := by ring
          _ = rInv * (r * 1) := by rw [h1]
          _ = 1 := by ring_nf; rw [hrInv]
      have hs_bMax : ∀ b : ZMod n, b ≠ -1 → snet.V b 0 < snet.V (-1) 0 := by
        intro b hb; dsimp [snet, tnet, scaleNet, translateNet]; rw [hrm1_bMax]
        apply hbMax
        intro h
        have h1 : r * b = r * (-1) := add_right_cancel (h.trans hrm1_bMax.symm)
        apply hb
        calc b = (rInv * r) * b := by rw [hrInv, one_mul]
          _ = rInv * (r * b) := by ring
          _ = rInv * (r * (-1)) := by rw [h1]
          _ = -1 := by calc rInv * (r * (-1)) = -(rInv * r) := by ring
            _ = -1 := by rw [hrInv]
      have hs_full : ∀ a : ZMod n, a ≠ 0 → a ≠ 1 → IsFullCell snet a (-a) := by
        intro a ha0 ha1
        by_contra hnf
        dsimp [IsFullCell, snet, tnet, scaleNet, translateNet] at hnf
        have h_top_cell : -(r * a) + bMin = top - (r * a + aMin) := by
          rw [← hMin_top.1]; ring
        have hmul_neg : r * (-a) = -(r * a) := by ring
        rw [hmul_neg, h_top_cell] at hnf
        rcases hnf_corner (r * a + aMin) hnf with ⟨h1, _⟩ | ⟨h2, _⟩
        · have h0 : r * a = 0 := add_right_cancel (h1.trans (zero_add aMin).symm)
          apply ha0
          calc a = (rInv * r) * a := by rw [hrInv, one_mul]
            _ = rInv * (r * a) := by ring
            _ = 0 := by rw [h0, mul_zero]
        · have h1 : r * a = r * 1 := add_right_cancel (h2.trans hr1_aMax.symm)
          apply ha1
          calc a = (rInv * r) * a := by rw [hrInv, one_mul]
            _ = rInv * (r * a) := by ring
            _ = rInv * (r * 1) := by rw [h1]
            _ = 1 := by calc rInv * (r * 1) = rInv * r := by ring
              _ = 1 := hrInv
      -- Dispatch n = 3, n = 5, or n ≥ 7 (since n is an odd prime ≥ 3!)
      by_cases hn3 : n = 3
      · subst hn3
        have hm1_3 : (-1 : ZMod 3) = 2 := by decide
        have hs_bMax3 : ∀ b : ZMod 3, b ≠ 2 → snet.V b 0 < snet.V 2 0 := by
          rw [← hm1_3]; exact hs_bMax
        have hf21 : IsFullCell snet 2 1 := by
          have h := hs_full 2 (by decide) (by decide)
          have hm2 : (-2 : ZMod 3) = 1 := by decide
          rwa [hm2] at h
        exact no_generic_typeB_three_two_exceptions snet hsg hsB hs_top hs_aMin hs_bMin hs_aMax hs_bMax3 hf21
      · by_cases hn5 : n = 5
        · subst hn5
          have hm1_5 : (-1 : ZMod 5) = 4 := by decide
          have hs_bMax5 : ∀ b : ZMod 5, b ≠ 4 → snet.V b 0 < snet.V 4 0 := by
            rw [← hm1_5]; exact hs_bMax
          exact no_generic_typeB_five_two_exceptions snet hsg hsB hs_top hs_aMin hs_bMin hs_aMax hs_bMax5 hs_full
        · -- Odd prime n ≥ 7 (exclude n = 4 and n = 6 by primality!)
          have hn7 : 7 ≤ n := by
            by_contra hlt7
            have hcases : n = 4 ∨ n = 6 := by omega
            rcases hcases with rfl | rfl
            · exact absurd (hn_prime.eq_one_or_self_of_dvd 2 ⟨2, rfl⟩) (by decide)
            · exact absurd (hn_prime.eq_one_or_self_of_dvd 2 ⟨3, rfl⟩) (by decide)
          -- Section 4.3: full rows 2..n-1 monotone by step 1, contradicted by step 3 on 2→5 vs (n-1)→2!
          obtain ⟨k, rfl⟩ : ∃ k, n = k + 7 := ⟨n - 7, by omega⟩
          let mkZ (m : ℕ) (hm : m < k + 7) : ZMod (k + 7) := ⟨m, hm⟩
          have h1_ne : (1 : ZMod (k + 7)) ≠ 0 := one_ne_zero_zmod (by omega)
          have hm1_ne : (-1 : ZMod (k + 7)) ≠ 0 := neg_ne_zero.mpr h1_ne
          obtain ⟨_, hG1_neg, hG1_pos, _⟩ := typeB_higher_vs_lower snet hsg hsB (hs_top 1 h1_ne)
          obtain ⟨_, hGm1_neg, hGm1_pos, _⟩ := typeB_higher_vs_lower snet hsg hsB (hs_top (-1) hm1_ne)
          let l1 := (snet.w 0 1 - snet.w 1 1) / (snet.w 0 0 - snet.w 1 0)
          let lm1 := (snet.w 0 1 - snet.w (-1) 1) / (snet.w 0 0 - snet.w (-1) 0)
          have h1val : ((1 : ZMod (k + 7)).val) = 1 := Nat.mod_eq_of_lt (by omega : 1 < k + 7)
          have h_consec : ∀ (i : ℕ) (hi2 : 2 ≤ i) (hilt : i + 1 < k + 7),
              0 < (l1 - lm1) * (snet.U (mkZ (i + 1) hilt) 0 - snet.U (mkZ i (by omega)) 0) := by
            intro i hi2 hilt
            let ai : ZMod (k + 7) := mkZ i (by omega)
            have hai0 : ai ≠ 0 := fun h => by have hv : i = 0 := congrArg Fin.val h; omega
            have hai1 : ai ≠ 1 := fun h => by
              have hv : i = ((1 : ZMod (k + 7)).val) := congrArg Fin.val h
              rw [h1val] at hv; omega
            have hai_add : ai + 1 = mkZ (i + 1) hilt := by
              apply Fin.ext
              change (ai.val + (1 : ZMod (k + 7)).val) % (k + 7) = i + 1
              rw [h1val]; exact Nat.mod_eq_of_lt hilt
            have hai1_0 : ai + 1 ≠ 0 := by
              rw [hai_add]; intro h; have hv : i + 1 = 0 := congrArg Fin.val h; omega
            have hai1_1 : ai + 1 ≠ 1 := by
              rw [hai_add]; intro h
              have hv : i + 1 = ((1 : ZMod (k + 7)).val) := congrArg Fin.val h
              rw [h1val] at hv; omega
            have hp : 0 < (snet.U ai 0 + l1 * snet.U ai 1) -
                (snet.U (ai + 1) 0 + l1 * snet.U (ai + 1) 1) := by
              have h1 := hG1_pos ai (-ai) (add_neg_cancel ai) (hs_full ai hai0 hai1)
              have h2 := hG1_neg (ai + 1) (-ai) (by ring)
              dsimp [l1]; linarith
            have hn' : 0 < (snet.U (ai + 1) 0 + lm1 * snet.U (ai + 1) 1) -
                (snet.U ai 0 + lm1 * snet.U ai 1) := by
              have h1 := hGm1_pos (ai + 1) (-(ai + 1)) (add_neg_cancel (ai + 1)) (hs_full (ai + 1) hai1_0 hai1_1)
              have h2 := hGm1_neg ai (-(ai + 1)) (by ring)
              dsimp [lm1]; linarith
            have hot : 0 < (l1 - lm1) * (snet.U ai 1 - snet.U (ai + 1) 1) := by linarith
            have hB_ai := (hsB 1 h1_ne).1 ai
            rw [hai_add] at hot hB_ai
            have hsq : 0 < (snet.U (mkZ (i + 1) hilt) 1 - snet.U ai 1) ^ 2 :=
              sq_pos_of_ne_zero (fun hz => by rw [hz, mul_zero] at hB_ai; exact lt_irrefl _ hB_ai)
            have hmul : 0 < ((l1 - lm1) * (snet.U (mkZ (i + 1) hilt) 0 - snet.U ai 0)) *
                (snet.U (mkZ (i + 1) hilt) 1 - snet.U ai 1) ^ 2 := by
              have hid : ((l1 - lm1) * (snet.U (mkZ (i + 1) hilt) 0 - snet.U ai 0)) *
                  (snet.U (mkZ (i + 1) hilt) 1 - snet.U ai 1) ^ 2 =
                  ((l1 - lm1) * (snet.U ai 1 - snet.U (mkZ (i + 1) hilt) 1)) *
                  (-((snet.U (mkZ (i + 1) hilt) 0 - snet.U ai 0) *
                     (snet.U (mkZ (i + 1) hilt) 1 - snet.U ai 1))) := by ring
              rw [hid]
              exact mul_pos hot (neg_pos.mpr hB_ai)
            exact pos_of_mul_pos_left hmul hsq.le
          have h_mono : ∀ (m : ℕ) (hm3 : 3 ≤ m) (hmlt : m < k + 7),
              0 < (l1 - lm1) * (snet.U (mkZ m hmlt) 0 - snet.U (mkZ 2 (by omega)) 0) := by
            intro m hm3 hmlt
            induction m with
            | zero => omega
            | succ q ih =>
              by_cases hq2 : q = 2
              · subst hq2; exact h_consec 2 le_rfl hmlt
              · have h1 := ih (by omega) (by omega)
                have h2 := h_consec q (by omega) hmlt
                linarith [show (l1 - lm1) * (snet.U (mkZ (q + 1) hmlt) 0 - snet.U (mkZ 2 (by omega)) 0) =
                  (l1 - lm1) * (snet.U (mkZ q (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0) +
                  (l1 - lm1) * (snet.U (mkZ (q + 1) hmlt) 0 - snet.U (mkZ q (by omega)) 0) by ring]
          have h25 := h_mono 5 (by omega) (by omega)
          have h2last := h_mono (k + 6) (by omega) (by omega)
          have hsame_5_last :
              0 < (snet.U (mkZ 5 (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0) *
                  (snet.U (mkZ (k + 6) (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0) := by
            have hne_l : l1 - lm1 ≠ 0 := fun hz => by rw [hz, zero_mul] at h25; exact lt_irrefl _ h25
            have hsq : 0 < (l1 - lm1) ^ 2 := sq_pos_of_ne_zero hne_l
            have hprod := mul_pos h25 h2last
            have hid : ((l1 - lm1) * (snet.U (mkZ 5 (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0)) *
                ((l1 - lm1) * (snet.U (mkZ (k + 6) (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0)) =
                ((snet.U (mkZ 5 (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0) *
                 (snet.U (mkZ (k + 6) (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0)) *
                (l1 - lm1) ^ 2 := by ring
            rw [hid] at hprod
            exact pos_of_mul_pos_left hprod hsq.le
          -- Step d = 3 clashes on 2 → 5 vs (k + 6) → 2!
          let d3 : ZMod (k + 7) := mkZ 3 (by omega)
          have hd3_ne : d3 ≠ 0 := fun h => by have hv : 3 = 0 := congrArg Fin.val h; omega
          have hmd3_ne : -d3 ≠ 0 := neg_ne_zero.mpr hd3_ne
          obtain ⟨_, hG3_neg, hG3_pos, _⟩ := typeB_higher_vs_lower snet hsg hsB (hs_top d3 hd3_ne)
          obtain ⟨_, hGm3_neg, hGm3_pos, _⟩ := typeB_higher_vs_lower snet hsg hsB (hs_top (-d3) hmd3_ne)
          let l3 := (snet.w 0 1 - snet.w d3 1) / (snet.w 0 0 - snet.w d3 0)
          let lm3 := (snet.w 0 1 - snet.w (-d3) 1) / (snet.w 0 0 - snet.w (-d3) 0)
          have h_step3 : ∀ a : ZMod (k + 7), a ≠ 0 → a ≠ 1 → a + d3 ≠ 0 → a + d3 ≠ 1 →
              0 < (l3 - lm3) * (snet.U (a + d3) 0 - snet.U a 0) := by
            intro a ha0 ha1 had0 had1
            have hp : 0 < (snet.U a 0 + l3 * snet.U a 1) - (snet.U (a + d3) 0 + l3 * snet.U (a + d3) 1) := by
              have h1 := hG3_pos a (-a) (add_neg_cancel a) (hs_full a ha0 ha1)
              have h2 := hG3_neg (a + d3) (-a) (by ring)
              dsimp [l3]; linarith
            have hn' : 0 < (snet.U (a + d3) 0 + lm3 * snet.U (a + d3) 1) - (snet.U a 0 + lm3 * snet.U a 1) := by
              have h1 := hGm3_pos (a + d3) (-(a + d3)) (add_neg_cancel (a + d3)) (hs_full (a + d3) had0 had1)
              have h2 := hGm3_neg a (-(a + d3)) (by ring)
              dsimp [lm3]; linarith
            have hot : 0 < (l3 - lm3) * (snet.U a 1 - snet.U (a + d3) 1) := by linarith
            have hB_a := (hsB d3 hd3_ne).1 a
            have hsq : 0 < (snet.U (a + d3) 1 - snet.U a 1) ^ 2 :=
              sq_pos_of_ne_zero (fun hz => by rw [hz, mul_zero] at hB_a; exact lt_irrefl _ hB_a)
            have hmul : 0 < ((l3 - lm3) * (snet.U (a + d3) 0 - snet.U a 0)) *
                (snet.U (a + d3) 1 - snet.U a 1) ^ 2 := by
              have hid : ((l3 - lm3) * (snet.U (a + d3) 0 - snet.U a 0)) *
                  (snet.U (a + d3) 1 - snet.U a 1) ^ 2 =
                  ((l3 - lm3) * (snet.U a 1 - snet.U (a + d3) 1)) *
                  (-((snet.U (a + d3) 0 - snet.U a 0) * (snet.U (a + d3) 1 - snet.U a 1))) := by ring
              rw [hid]; exact mul_pos hot (neg_pos.mpr hB_a)
            exact pos_of_mul_pos_left hmul hsq.le
          have h2_add3 : mkZ 2 (by omega) + d3 = mkZ 5 (by omega) := by
            apply Fin.ext; change (2 + 3) % (k + 7) = 5; exact Nat.mod_eq_of_lt (by omega)
          have hlast_add3 : mkZ (k + 6) (by omega) + d3 = mkZ 2 (by omega) := by
            apply Fin.ext; change (k + 6 + 3) % (k + 7) = 2
            have : k + 6 + 3 = 2 + (k + 7) := by omega
            rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
          have hsA := h_step3 (mkZ 2 (by omega))
            (fun h => by have hv : 2 = 0 := congrArg Fin.val h; omega)
            (fun h => by have hv := congrArg Fin.val h; rw [h1val] at hv; change 2 = 1 at hv; omega)
            (by rw [h2_add3]; intro h; have hv : 5 = 0 := congrArg Fin.val h; omega)
            (by rw [h2_add3]; intro h; have hv := congrArg Fin.val h; rw [h1val] at hv; change 5 = 1 at hv; omega)
          have hsC := h_step3 (mkZ (k + 6) (by omega))
            (fun h => by have hv : k + 6 = 0 := congrArg Fin.val h; omega)
            (fun h => by have hv := congrArg Fin.val h; rw [h1val] at hv; change k + 6 = 1 at hv; omega)
            (by rw [hlast_add3]; intro h; have hv : 2 = 0 := congrArg Fin.val h; omega)
            (by rw [hlast_add3]; intro h; have hv := congrArg Fin.val h; rw [h1val] at hv; change 2 = 1 at hv; omega)
          rw [h2_add3] at hsA
          rw [hlast_add3] at hsC
          have hprod3 := mul_pos hsA hsC
          have hl3_ne : l3 - lm3 ≠ 0 := fun hz => by rw [hz, zero_mul] at hsA; exact lt_irrefl _ hsA
          have hsq3 : 0 < (l3 - lm3) ^ 2 := sq_pos_of_ne_zero hl3_ne
          have hid3 : ((l3 - lm3) * (snet.U (mkZ 5 (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0)) *
              ((l3 - lm3) * (snet.U (mkZ 2 (by omega)) 0 - snet.U (mkZ (k + 6) (by omega)) 0)) =
              (-((snet.U (mkZ 5 (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0) *
                 (snet.U (mkZ (k + 6) (by omega)) 0 - snet.U (mkZ 2 (by omega)) 0))) *
              (l3 - lm3) ^ 2 := by ring
          rw [hid3] at hprod3
          have hopp := pos_of_mul_pos_left hprod3 hsq3.le
          linarith
    · -- ONE EXCEPTION at (aMin, bMin)
      exact run_one_exc_min net hg hB top aMin bMin htop haMin hbMin hMin_top.1
        (fun a ha => by
          by_contra hnf
          rcases hnf_corner a hnf with ⟨h1, _⟩ | ⟨h2, hb2⟩
          · exact ha h1
          · exact hMax_top ⟨by rw [← h2, ← hb2]; ring, by rwa [← h2, ← hb2]⟩)
  · -- (aMin, bMin) is NOT a non-full cell of `top`, so `aExc` MUST be `(aMax, bMax)`!
    rcases hnf_corner aExc haExc_nf with ⟨h1, hb1⟩ | ⟨h2, hb2⟩
    · exact hMin_top ⟨by rw [← h1, ← hb1]; ring, by rwa [← h1, ← hb1]⟩
    · -- Swap hidden coordinates `0 ↔ 1`: in `swapCoordsNet net`, `(aMax, bMax)` becomes the minimum corner!
      let cnet := swapCoordsNet net
      have hcg : IsGeneric cnet := swapCoordsNet_generic net hg
      have hcB : AllShiftsTypeB cnet := swapCoordsNet_typeB net hB
      exact run_one_exc_min cnet hcg hcB top aMax bMax
        (fun j hj => (typeB_W_lt_iff net hB hj).mp (htop j hj))
        (fun a ha => (typeB_U_lt_iff net hB ha).mp (haMax a ha))
        (fun b hb => (typeB_V_lt_iff net hB hb).mp (hbMax b hb))
        (by rw [← h2, ← hb2]; ring)
        (fun a ha => by
          by_contra hnf
          have hnf_orig : ¬ IsFullCell net a (top - a) := by
            intro hf; exact hnf ⟨hf.2, hf.1⟩
          rcases hnf_corner a hnf_orig with ⟨h1', hb1'⟩ | ⟨h2', _⟩
          · exact hMin_top ⟨by rw [← h1', ← hb1']; ring, by rwa [← h1', ← hb1']⟩
          · exact ha h2')

/-! ## Section 6: Exclusion at Modulus Four (`n = 4`) -/

/-- Convex hinge supermodularity on a 2×2 rectangle (`Section 6`):
`Δ = relu(u₀ + v₀) + relu(u₁ + v₁) - relu(u₀ + v₁) - relu(u₁ + v₀)` has the same weak
sign as `(u₁ - u₀) * (v₁ - v₀)`. -/
private lemma relu_rect_sign
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (u0 u1 v0 v1 : F) :
    0 ≤ ((relu (u0 + v0) + relu (u1 + v1)) - (relu (u0 + v1) + relu (u1 + v0))) *
        ((u1 - u0) * (v1 - v0)) := by
  have hsame : ∀ a0 a1 b0 b1 : F, a0 ≤ a1 → b0 ≤ b1 →
      0 ≤ (relu (a0 + b0) + relu (a1 + b1)) - (relu (a0 + b1) + relu (a1 + b0)) := by
    intro a0 a1 b0 b1 ha hb
    rcases le_total (a0 + b1) 0 with h1 | h1 <;> rcases le_total (a1 + b0) 0 with h2 | h2
    · rw [relu_of_nonpos h1, relu_of_nonpos h2]
      linarith [relu_nonneg (a0 + b0), relu_nonneg (a1 + b1)]
    · rw [relu_of_nonpos h1, relu_of_nonneg h2]
      linarith [relu_nonneg (a0 + b0), le_relu (a1 + b1)]
    · rw [relu_of_nonneg h1, relu_of_nonpos h2]
      linarith [relu_nonneg (a0 + b0), le_relu (a1 + b1)]
    · rw [relu_of_nonneg h1, relu_of_nonneg h2]
      linarith [le_relu (a0 + b0), le_relu (a1 + b1)]
  rcases le_total u0 u1 with hu | hu <;> rcases le_total v0 v1 with hv | hv
  · exact mul_nonneg (hsame u0 u1 v0 v1 hu hv) (mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr hv))
  · have hrect : (relu (u0 + v0) + relu (u1 + v1)) - (relu (u0 + v1) + relu (u1 + v0)) ≤ 0 := by
      have := hsame u0 u1 v1 v0 hu hv
      linarith
    exact mul_nonneg_of_nonpos_of_nonpos hrect
      (mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hu) (sub_nonpos.mpr hv))
  · have hrect : (relu (u0 + v0) + relu (u1 + v1)) - (relu (u0 + v1) + relu (u1 + v0)) ≤ 0 := by
      have := hsame u1 u0 v0 v1 hu hv
      linarith
    exact mul_nonneg_of_nonpos_of_nonpos hrect
      (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hu) (sub_nonneg.mpr hv))
  · have hrect : 0 ≤ (relu (u0 + v0) + relu (u1 + v1)) - (relu (u0 + v1) + relu (u1 + v0)) := by
      have := hsame u1 u0 v1 v0 hu hv
      linarith
    exact mul_nonneg hrect (mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hu) (sub_nonpos.mpr hv))

/-- Theorem (Section 6): No generic width-2 strict solution exists at modulus `n = 4`. -/
theorem no_generic_mod_four
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (net : ModAddNet F 4 2) (hg : IsGeneric net) : False := by
  rcases shift_typeA_or_typeB net hg 2 (by decide) with h2A | h2B
  · -- Shift 2 has Type A: check shift 1
    rcases shift_typeA_or_typeB net hg 1 (by decide) with h1A | h1B
    · -- Both shift 1 and shift 2 have Type A → shift 3 = -1 also has Type A → Section 3 applies!
      have hAllA : AllShiftsTypeA net := by
        intro d hd
        rcases zmod4_cases d with rfl | rfl | rfl | rfl
        · exact (hd rfl).elim
        · exact h1A
        · exact h2A
        · have hm1 : (3 : ZMod 4) = -1 := by decide
          rw [hm1]; exact shiftIsTypeA_neg net 1 h1A
      exact no_generic_typeA (by omega : 3 ≤ 4) net hg hAllA
    · -- Mixed parity case (Section 6, paragraph 2): Type A within parity blocks, Type B across blocks
      have h3B : ShiftIsTypeB net 3 := by
        rcases shift_typeA_or_typeB net hg 3 (by decide) with h3A | h3B
        · exfalso
          have hm3 : -(3 : ZMod 4) = 1 := by decide
          have h1A := hm3 ▸ shiftIsTypeA_neg net 3 h3A
          linarith [h1A.1 0, h1B.1 0]
        · exact h3B
      -- Odd differences (1 or 3) reverse coordinate order in U and V; difference 2 preserves it
      have hU_odd : ∀ e o : ZMod 4, (e = 0 ∨ e = 2) → (o = 1 ∨ o = 3) →
          (net.U e 0 < net.U o 0 ↔ net.U o 1 < net.U e 1) := by
        intro e o he ho
        have hd : o - e = 1 ∨ o - e = 3 := by
          rcases he with rfl | rfl <;> rcases ho with rfl | rfl <;> decide
        rcases hd with hd1 | hd3
        · have h := h1B.1 e; rw [← hd1, add_sub_cancel] at h; exact lt_iff_of_mul_neg h
        · have h := h3B.1 e; rw [← hd3, add_sub_cancel] at h; exact lt_iff_of_mul_neg h
      have hV_odd : ∀ e o : ZMod 4, (e = 0 ∨ e = 2) → (o = 1 ∨ o = 3) →
          (net.V e 0 < net.V o 0 ↔ net.V o 1 < net.V e 1) := by
        intro e o he ho
        have hd : o - e = 1 ∨ o - e = 3 := by
          rcases he with rfl | rfl <;> rcases ho with rfl | rfl <;> decide
        rcases hd with hd1 | hd3
        · have h := h1B.2.1 e; rw [← hd1, add_sub_cancel] at h; exact lt_iff_of_mul_neg h
        · have h := h3B.2.1 e; rw [← hd3, add_sub_cancel] at h; exact lt_iff_of_mul_neg h
      -- Parity blocks {0, 2} and {1, 3} must be separated in U_{·,0} (no even-odd-even or odd-even-odd)
      have hU_sep :
          ∃ pU : ZMod 4, (pU = 0 ∨ pU = 1) ∧
            ∀ e ∈ ({pU, pU + 2} : Finset (ZMod 4)),
            ∀ o ∈ ({pU + 1, pU + 3} : Finset (ZMod 4)),
              net.U e 0 < net.U o 0 ∧ net.U o 1 < net.U e 1 := by
        have h02_same : ∀ o : ZMod 4, o = 1 ∨ o = 3 →
            (net.U 0 0 < net.U o 0 ↔ net.U 2 0 < net.U o 0) := by
          intro o ho
          have h2same : net.U 0 0 < net.U 2 0 ↔ net.U 0 1 < net.U 2 1 := by
            have h := h2A.1 0
            have hs : (0 : ZMod 4) + 2 = 2 := by decide
            rw [hs] at h
            exact lt_iff_of_mul_pos h
          constructor <;> intro h1
          · by_contra hge
            have h2o : net.U o 0 < net.U 2 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => by
                have := hg.injU 0 h; rcases ho with rfl | rfl <;> revert this <;> decide)
            have h02 : net.U 0 0 < net.U 2 0 := lt_trans h1 h2o
            have h1_0o : net.U o 1 < net.U 0 1 := (hU_odd 0 o (Or.inl rfl) ho).mp h1
            have h1_o2 : net.U 2 1 < net.U o 1 := by
              by_contra hge1
              have h1_le : net.U o 1 < net.U 2 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                  have := hg.injU 1 h; rcases ho with rfl | rfl <;> revert this <;> decide)
              linarith [(hU_odd 2 o (Or.inr rfl) ho).mpr h1_le]
            linarith [h2same.mp h02]
          · by_contra hge
            have h0o : net.U o 0 < net.U 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => by
                have := hg.injU 0 h; rcases ho with rfl | rfl <;> revert this <;> decide)
            have h20 : net.U 2 0 < net.U 0 0 := lt_trans h1 h0o
            have h1_2o : net.U o 1 < net.U 2 1 := (hU_odd 2 o (Or.inr rfl) ho).mp h1
            have h1_o0 : net.U 0 1 < net.U o 1 := by
              by_contra hge1
              have h1_le : net.U o 1 < net.U 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                  have := hg.injU 1 h; rcases ho with rfl | rfl <;> revert this <;> decide)
              linarith [(hU_odd 0 o (Or.inl rfl) ho).mpr h1_le]
            have h20_1 : net.U 2 1 < net.U 0 1 := by
              by_contra hge1
              have h02_1 : net.U 0 1 < net.U 2 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (0 : ZMod 4) ≠ 2) (hg.injU 1 h))
              linarith [h2same.mpr h02_1]
            linarith
        have h13_same : net.U 0 0 < net.U 1 0 ↔ net.U 0 0 < net.U 3 0 := by
          have h2same13 : net.U 1 0 < net.U 3 0 ↔ net.U 1 1 < net.U 3 1 := by
            have h := h2A.1 1
            have hs : (1 : ZMod 4) + 2 = 3 := by decide
            rw [hs] at h
            exact lt_iff_of_mul_pos h
          constructor <;> intro h1
          · by_contra hge
            have h30 : net.U 3 0 < net.U 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (3 : ZMod 4) ≠ 0) (hg.injU 0 h))
            have h31 : net.U 3 0 < net.U 1 0 := lt_trans h30 h1
            have h1_01 : net.U 1 1 < net.U 0 1 := (hU_odd 0 1 (Or.inl rfl) (Or.inl rfl)).mp h1
            have h1_30 : net.U 0 1 < net.U 3 1 := by
              by_contra hge1
              have hle : net.U 3 1 < net.U 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (3 : ZMod 4) ≠ 0) (hg.injU 1 h))
              linarith [(hU_odd 0 3 (Or.inl rfl) (Or.inr rfl)).mpr hle]
            have h31_1 : net.U 3 1 < net.U 1 1 := by
              by_contra hge1
              have hle : net.U 1 1 < net.U 3 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (1 : ZMod 4) ≠ 3) (hg.injU 1 h))
              linarith [h2same13.mpr hle]
            linarith
          · by_contra hge
            have h10 : net.U 1 0 < net.U 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (1 : ZMod 4) ≠ 0) (hg.injU 0 h))
            have h13 : net.U 1 0 < net.U 3 0 := lt_trans h10 h1
            have h1_03 : net.U 3 1 < net.U 0 1 := (hU_odd 0 3 (Or.inl rfl) (Or.inr rfl)).mp h1
            have h1_10 : net.U 0 1 < net.U 1 1 := by
              by_contra hge1
              have hle : net.U 1 1 < net.U 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (1 : ZMod 4) ≠ 0) (hg.injU 1 h))
              linarith [(hU_odd 0 1 (Or.inl rfl) (Or.inl rfl)).mpr hle]
            linarith [h2same13.mp h13]
        rcases lt_or_gt_of_ne (fun h => (by decide : (0 : ZMod 4) ≠ 1) (hg.injU 0 h)) with h01 | h10
        · refine ⟨0, Or.inl rfl, ?_⟩
          intro e he o ho
          have he' : e = 0 ∨ e = 2 := by simpa using he
          have ho' : o = 1 ∨ o = 3 := by simpa using ho
          have h0o : net.U 0 0 < net.U o 0 := by
            rcases ho' with rfl | rfl
            · exact h01
            · exact h13_same.mp h01
          have heo : net.U e 0 < net.U o 0 := by
            rcases he' with rfl | rfl
            · exact h0o
            · exact (h02_same o ho').mp h0o
          exact ⟨heo, (hU_odd e o he' ho').mp heo⟩
        · refine ⟨1, Or.inr rfl, ?_⟩
          intro o ho e he
          have ho' : o = 1 ∨ o = 3 := by
            have h12 : (1 : ZMod 4) + 2 = 3 := by decide
            rw [h12] at ho; simpa using ho
          have he' : e = 0 ∨ e = 2 := by
            have h11 : (1 : ZMod 4) + 1 = 2 := by decide
            have h13' : (1 : ZMod 4) + 3 = 0 := by decide
            rw [h11, h13'] at he
            rcases Finset.mem_insert.mp he with rfl | h0
            · exact Or.inr rfl
            · exact Or.inl (Finset.mem_singleton.mp h0)
          have h_not0o : ¬ net.U 0 0 < net.U o 0 := by
            rcases ho' with rfl | rfl
            · exact not_lt.mpr h10.le
            · exact fun h => not_lt.mpr h10.le (h13_same.mpr h)
          have h_not_eo : ¬ net.U e 0 < net.U o 0 := by
            rcases he' with rfl | rfl
            · exact h_not0o
            · exact fun h => h_not0o ((h02_same o ho').mpr h)
          have hoe : net.U o 0 < net.U e 0 :=
            lt_of_le_of_ne (not_lt.mp h_not_eo) (fun h => by
              have := hg.injU 0 h; rcases ho' with rfl | rfl <;> rcases he' with rfl | rfl <;>
                revert this <;> decide)
          have hoe1 : net.U e 1 < net.U o 1 := by
            by_contra hge1
            have hlt1 : net.U o 1 < net.U e 1 :=
              lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                have := hg.injU 1 h; rcases ho' with rfl | rfl <;> rcases he' with rfl | rfl <;>
                  revert this <;> decide)
            exact h_not_eo ((hU_odd e o he' ho').mpr hlt1)
          exact ⟨hoe, hoe1⟩
      -- Identical parity-block separation for V (via the exact same argument on V)
      have hV_sep :
          ∃ pV : ZMod 4, (pV = 0 ∨ pV = 1) ∧
            ∀ e ∈ ({pV, pV + 2} : Finset (ZMod 4)),
            ∀ o ∈ ({pV + 1, pV + 3} : Finset (ZMod 4)),
              net.V e 0 < net.V o 0 ∧ net.V o 1 < net.V e 1 := by
        -- Apply the U proof to swapOperandsNet net!
        let snet := swapOperandsNet net
        have hsg : IsGeneric snet := swapOperandsNet_generic net hg
        have hs2A : ShiftIsTypeA snet 2 := ⟨h2A.2.1, h2A.1, h2A.2.2⟩
        have hs1B : ShiftIsTypeB snet 1 := ⟨h1B.2.1, h1B.1, h1B.2.2⟩
        have hs3B : ShiftIsTypeB snet 3 := ⟨h3B.2.1, h3B.1, h3B.2.2⟩
        have h02_same : ∀ o : ZMod 4, o = 1 ∨ o = 3 →
            (net.V 0 0 < net.V o 0 ↔ net.V 2 0 < net.V o 0) := by
          intro o ho
          have h2same : net.V 0 0 < net.V 2 0 ↔ net.V 0 1 < net.V 2 1 := by
            have h := h2A.2.1 0
            have hs : (0 : ZMod 4) + 2 = 2 := by decide
            rw [hs] at h
            exact lt_iff_of_mul_pos h
          constructor <;> intro h1
          · by_contra hge
            have h2o : net.V o 0 < net.V 2 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => by
                have := hg.injV 0 h; rcases ho with rfl | rfl <;> revert this <;> decide)
            have h02 : net.V 0 0 < net.V 2 0 := lt_trans h1 h2o
            have h1_0o : net.V o 1 < net.V 0 1 := (hV_odd 0 o (Or.inl rfl) ho).mp h1
            have h1_o2 : net.V 2 1 < net.V o 1 := by
              by_contra hge1
              have h1_le : net.V o 1 < net.V 2 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                  have := hg.injV 1 h; rcases ho with rfl | rfl <;> revert this <;> decide)
              linarith [(hV_odd 2 o (Or.inr rfl) ho).mpr h1_le]
            linarith [h2same.mp h02]
          · by_contra hge
            have h0o : net.V o 0 < net.V 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => by
                have := hg.injV 0 h; rcases ho with rfl | rfl <;> revert this <;> decide)
            have h20 : net.V 2 0 < net.V 0 0 := lt_trans h1 h0o
            have h1_2o : net.V o 1 < net.V 2 1 := (hV_odd 2 o (Or.inr rfl) ho).mp h1
            have h1_o0 : net.V 0 1 < net.V o 1 := by
              by_contra hge1
              have h1_le : net.V o 1 < net.V 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                  have := hg.injV 1 h; rcases ho with rfl | rfl <;> revert this <;> decide)
              linarith [(hV_odd 0 o (Or.inl rfl) ho).mpr h1_le]
            have h20_1 : net.V 2 1 < net.V 0 1 := by
              by_contra hge1
              have h02_1 : net.V 0 1 < net.V 2 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (0 : ZMod 4) ≠ 2) (hg.injV 1 h))
              linarith [h2same.mpr h02_1]
            linarith
        have h13_same : net.V 0 0 < net.V 1 0 ↔ net.V 0 0 < net.V 3 0 := by
          have h2same13 : net.V 1 0 < net.V 3 0 ↔ net.V 1 1 < net.V 3 1 := by
            have h := h2A.2.1 1
            have hs : (1 : ZMod 4) + 2 = 3 := by decide
            rw [hs] at h
            exact lt_iff_of_mul_pos h
          constructor <;> intro h1
          · by_contra hge
            have h30 : net.V 3 0 < net.V 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (3 : ZMod 4) ≠ 0) (hg.injV 0 h))
            have h31 : net.V 3 0 < net.V 1 0 := lt_trans h30 h1
            have h1_01 : net.V 1 1 < net.V 0 1 := (hV_odd 0 1 (Or.inl rfl) (Or.inl rfl)).mp h1
            have h1_30 : net.V 0 1 < net.V 3 1 := by
              by_contra hge1
              have hle : net.V 3 1 < net.V 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (3 : ZMod 4) ≠ 0) (hg.injV 1 h))
              linarith [(hV_odd 0 3 (Or.inl rfl) (Or.inr rfl)).mpr hle]
            have h31_1 : net.V 3 1 < net.V 1 1 := by
              by_contra hge1
              have hle : net.V 1 1 < net.V 3 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (1 : ZMod 4) ≠ 3) (hg.injV 1 h))
              linarith [h2same13.mpr hle]
            linarith
          · by_contra hge
            have h10 : net.V 1 0 < net.V 0 0 :=
              lt_of_le_of_ne (not_lt.mp hge) (fun h => (by decide : (1 : ZMod 4) ≠ 0) (hg.injV 0 h))
            have h13 : net.V 1 0 < net.V 3 0 := lt_trans h10 h1
            have h1_03 : net.V 3 1 < net.V 0 1 := (hV_odd 0 3 (Or.inl rfl) (Or.inr rfl)).mp h1
            have h1_10 : net.V 0 1 < net.V 1 1 := by
              by_contra hge1
              have hle : net.V 1 1 < net.V 0 1 :=
                lt_of_le_of_ne (not_lt.mp hge1) (fun h => (by decide : (1 : ZMod 4) ≠ 0) (hg.injV 1 h))
              linarith [(hV_odd 0 1 (Or.inl rfl) (Or.inl rfl)).mpr hle]
            linarith [h2same13.mp h13]
        rcases lt_or_gt_of_ne (fun h => (by decide : (0 : ZMod 4) ≠ 1) (hg.injV 0 h)) with h01 | h10
        · refine ⟨0, Or.inl rfl, ?_⟩
          intro e he o ho
          have he' : e = 0 ∨ e = 2 := by simpa using he
          have ho' : o = 1 ∨ o = 3 := by simpa using ho
          have h0o : net.V 0 0 < net.V o 0 := by
            rcases ho' with rfl | rfl
            · exact h01
            · exact h13_same.mp h01
          have heo : net.V e 0 < net.V o 0 := by
            rcases he' with rfl | rfl
            · exact h0o
            · exact (h02_same o ho').mp h0o
          exact ⟨heo, (hV_odd e o he' ho').mp heo⟩
        · refine ⟨1, Or.inr rfl, ?_⟩
          intro o ho e he
          have ho' : o = 1 ∨ o = 3 := by
            have h12 : (1 : ZMod 4) + 2 = 3 := by decide
            rw [h12] at ho; simpa using ho
          have he' : e = 0 ∨ e = 2 := by
            have h11 : (1 : ZMod 4) + 1 = 2 := by decide
            have h13' : (1 : ZMod 4) + 3 = 0 := by decide
            rw [h11, h13'] at he
            rcases Finset.mem_insert.mp he with rfl | h0
            · exact Or.inr rfl
            · exact Or.inl (Finset.mem_singleton.mp h0)
          have h_not0o : ¬ net.V 0 0 < net.V o 0 := by
            rcases ho' with rfl | rfl
            · exact not_lt.mpr h10.le
            · exact fun h => not_lt.mpr h10.le (h13_same.mpr h)
          have h_not_eo : ¬ net.V e 0 < net.V o 0 := by
            rcases he' with rfl | rfl
            · exact h_not0o
            · exact fun h => h_not0o ((h02_same o ho').mpr h)
          have hoe : net.V o 0 < net.V e 0 :=
            lt_of_le_of_ne (not_lt.mp h_not_eo) (fun h => by
              have := hg.injV 0 h; rcases ho' with rfl | rfl <;> rcases he' with rfl | rfl <;>
                revert this <;> decide)
          have hoe1 : net.V e 1 < net.V o 1 := by
            by_contra hge1
            have hlt1 : net.V o 1 < net.V e 1 :=
              lt_of_le_of_ne (not_lt.mp hge1) (fun h => by
                have := hg.injV 1 h; rcases ho' with rfl | rfl <;> rcases he' with rfl | rfl <;>
                  revert this <;> decide)
            exact h_not_eo ((hV_odd e o he' ho').mpr hlt1)
          exact ⟨hoe, hoe1⟩
      -- Lower-block rectangle vs upper-block rectangle clash on output parity {c0, c0 + 2}!
      obtain ⟨pU, _, hpU⟩ := hU_sep
      obtain ⟨pV, _, hpV⟩ := hV_sep
      let c0 : ZMod 4 := pU + pV
      let c2 : ZMod 4 := c0 + 2
      have hc02_ne : c0 ≠ c2 := self_ne_add_of_ne_zero c0 (by decide)
      have hw_opp : (net.w c2 0 - net.w c0 0) * (net.w c2 1 - net.w c0 1) < 0 := h2A.2.2 c0
      have hrect_dom : ∀ aL ∈ ({pU, pU + 2} : Finset (ZMod 4)),
          ∀ bL ∈ ({pV, pV + 2} : Finset (ZMod 4)),
          ∀ aH ∈ ({pU + 1, pU + 3} : Finset (ZMod 4)),
          ∀ bH ∈ ({pV + 1, pV + 3} : Finset (ZMod 4)),
          relu (net.U aL 0 + net.V bL 0) ≤ relu (net.U aH 0 + net.V bH 0) ∧
          relu (net.U aH 1 + net.V bH 1) ≤ relu (net.U aL 1 + net.V bL 1) := by
        intro aL haL bL hbL aH haH bH hbH
        obtain ⟨hu0, hu1⟩ := hpU aL haL aH haH
        obtain ⟨hv0, hv1⟩ := hpV bL hbL bH hbH
        exact ⟨relu_mono (by linarith), relu_mono (by linarith)⟩
      rcases lt_or_gt_of_ne (fun h => hc02_ne (hg.injW 0 h)) with hw0_lt | hw0_gt
      · -- w c0 0 < w c2 0 and w c2 1 < w c0 1:
        -- Lower cell (pU + 2, pV) wins c2; Upper cell (pU + 1, pV + 3) wins c0!
        have hw1_gt : net.w c2 1 < net.w c0 1 := (lt_iff_of_mul_neg hw_opp).mp hw0_lt
        obtain ⟨hx_le, hy_ge⟩ := hrect_dom (pU + 2) (by simp) pV (by simp)
          (pU + 1) (by simp) (pV + 3) (by simp)
        have hsumL : (pU + 2) + pV = c2 := by dsimp [c2, c0]; ring
        have hsumH : (pU + 1) + (pV + 3) = c0 := by
          have h4 : (1 : ZMod 4) + 3 = 0 := by decide
          calc (pU + 1) + (pV + 3) = (pU + pV) + (1 + 3) := by ring
            _ = c0 := by rw [h4, add_zero]
        have hwinL := hg.strict (pU + 2) pV c0 (by rw [hsumL]; exact hc02_ne)
        rw [hsumL] at hwinL
        have hwinH := hg.strict (pU + 1) (pV + 3) c2 (by rw [hsumH]; exact hc02_ne.symm)
        rw [hsumH] at hwinH
        unfold ModAddNet.score at hwinL hwinH
        rw [sum_fin_two, sum_fin_two] at hwinL hwinH
        have hm0 : (net.w c2 0 - net.w c0 0) * relu (net.U (pU + 2) 0 + net.V pV 0) ≤
            (net.w c2 0 - net.w c0 0) * relu (net.U (pU + 1) 0 + net.V (pV + 3) 0) :=
          mul_le_mul_of_nonneg_left hx_le (sub_pos.mpr hw0_lt).le
        have hm1 : (net.w c0 1 - net.w c2 1) * relu (net.U (pU + 1) 1 + net.V (pV + 3) 1) ≤
            (net.w c0 1 - net.w c2 1) * relu (net.U (pU + 2) 1 + net.V pV 1) :=
          mul_le_mul_of_nonneg_left hy_ge (sub_pos.mpr hw1_gt).le
        linarith
      · -- w c2 0 < w c0 0 and w c0 1 < w c2 1:
        -- Lower cell (pU, pV) wins c0; Upper cell (pU + 1, pV + 1) wins c2!
        have hw1_lt : net.w c0 1 < net.w c2 1 := by
          by_contra hge
          linarith [mul_nonneg_of_nonpos_of_nonpos (sub_neg.mpr hw0_gt).le (sub_nonpos.mpr (not_lt.mp hge))]
        obtain ⟨hx_le, hy_ge⟩ := hrect_dom pU (by simp) pV (by simp)
          (pU + 1) (by simp) (pV + 1) (by simp)
        have hsumL : pU + pV = c0 := rfl
        have hsumH : (pU + 1) + (pV + 1) = c2 := by
          have h2 : (1 : ZMod 4) + 1 = 2 := by decide
          calc (pU + 1) + (pV + 1) = (pU + pV) + (1 + 1) := by ring
            _ = c2 := by rw [h2]
        have hwinL := hg.strict pU pV c2 (by rw [hsumL]; exact hc02_ne.symm)
        rw [hsumL] at hwinL
        have hwinH := hg.strict (pU + 1) (pV + 1) c0 (by rw [hsumH]; exact hc02_ne)
        rw [hsumH] at hwinH
        unfold ModAddNet.score at hwinL hwinH
        rw [sum_fin_two, sum_fin_two] at hwinL hwinH
        have hm0 : (net.w c0 0 - net.w c2 0) * relu (net.U pU 0 + net.V pV 0) ≤
            (net.w c0 0 - net.w c2 0) * relu (net.U (pU + 1) 0 + net.V (pV + 1) 0) :=
          mul_le_mul_of_nonneg_left hx_le (sub_pos.mpr hw0_gt).le
        have hm1 : (net.w c2 1 - net.w c0 1) * relu (net.U (pU + 1) 1 + net.V (pV + 1) 1) ≤
            (net.w c2 1 - net.w c0 1) * relu (net.U pU 1 + net.V pV 1) :=
          mul_le_mul_of_nonneg_left hy_ge (sub_pos.mpr hw1_lt).le
        linarith
  · -- Shift 2 has Type B (Section 6, paragraph 1): 2×2 rectangle hinge supermodularity!
    let du (a : ZMod 4) : F := net.U (a + 2) 0 - net.U a 0
    let dv (b : ZMod 4) : F := net.V (b + 2) 0 - net.V b 0
    let dw (c : ZMod 4) : F := net.w c 0 - net.w (c + 2) 0
    have hsign_prod : ∀ a b : ZMod 4, 0 < dw (a + b) * (du a * dv b) := by
      intro a b
      let c := a + b
      have h4_0 : (2 : ZMod 4) + 2 = 0 := by decide
      have hc2_ne : c + 2 ≠ c := add_ne_self_of_ne_zero c (by decide)
      have h1 := hg.strict a b (c + 2) hc2_ne
      have h2 := hg.strict (a + 2) (b + 2) (c + 2) (by
        have hs : (a + 2) + (b + 2) = c := by
          calc (a + 2) + (b + 2) = c + (2 + 2) := by dsimp [c]; ring
            _ = c := by rw [h4_0, add_zero]
        rw [hs]; exact hc2_ne)
      have hs_diag : (a + 2) + (b + 2) = c := by
        calc (a + 2) + (b + 2) = c + (2 + 2) := by dsimp [c]; ring
          _ = c := by rw [h4_0, add_zero]
      rw [hs_diag] at h2
      have hs_off1 : (a + 2) + b = c + 2 := by dsimp [c]; ring
      have hs_off2 : a + (b + 2) = c + 2 := by dsimp [c]; ring
      have h3 := hg.strict (a + 2) b c (by rw [hs_off1]; exact hc2_ne.symm)
      rw [hs_off1] at h3
      have h4 := hg.strict a (b + 2) c (by rw [hs_off2]; exact hc2_ne.symm)
      rw [hs_off2] at h4
      unfold ModAddNet.score at h1 h2 h3 h4
      rw [sum_fin_two, sum_fin_two] at h1 h2 h3 h4
      let Δ0 := (relu (net.U a 0 + net.V b 0) + relu (net.U (a + 2) 0 + net.V (b + 2) 0)) -
                (relu (net.U a 0 + net.V (b + 2) 0) + relu (net.U (a + 2) 0 + net.V b 0))
      let Δ1 := (relu (net.U a 1 + net.V b 1) + relu (net.U (a + 2) 1 + net.V (b + 2) 1)) -
                (relu (net.U a 1 + net.V (b + 2) 1) + relu (net.U (a + 2) 1 + net.V b 1))
      have hsum_pos : 0 < dw c * Δ0 + (net.w c 1 - net.w (c + 2) 1) * Δ1 := by
        dsimp [dw, Δ0, Δ1, c] at h1 h2 h3 h4 ⊢; linarith
      have hr0 : 0 ≤ Δ0 * (du a * dv b) :=
        relu_rect_sign (net.U a 0) (net.U (a + 2) 0) (net.V b 0) (net.V (b + 2) 0)
      have hr1_raw : 0 ≤ Δ1 * ((net.U (a + 2) 1 - net.U a 1) * (net.V (b + 2) 1 - net.V b 1)) :=
        relu_rect_sign (net.U a 1) (net.U (a + 2) 1) (net.V b 1) (net.V (b + 2) 1)
      have huB := h2B.1 a
      have hvB := h2B.2.1 b
      have hwB := h2B.2.2 c
      have hu0_ne : du a ≠ 0 :=
        sub_ne_zero.mpr fun h => (by decide : (2 : ZMod 4) ≠ 0)
          (by calc (2 : ZMod 4) = (a + 2) - a := (add_sub_cancel_left a 2).symm
                _ = a - a := by rw [hg.injU 0 h]
                _ = 0 := sub_self a)
      have hv0_ne : dv b ≠ 0 :=
        sub_ne_zero.mpr fun h => (by decide : (2 : ZMod 4) ≠ 0)
          (by calc (2 : ZMod 4) = (b + 2) - b := (add_sub_cancel_left b 2).symm
                _ = b - b := by rw [hg.injV 0 h]
                _ = 0 := sub_self b)
      have hdw_ne : dw c ≠ 0 :=
        sub_ne_zero.mpr fun h => (by decide : (2 : ZMod 4) ≠ 0)
          (by calc (2 : ZMod 4) = (c + 2) - c := (add_sub_cancel_left c 2).symm
                _ = c - c := by rw [(hg.injW 0 h).symm]
                _ = 0 := sub_self c)
      -- By Type B, (U(a+2,1)-U(a,1))*(V(b+2,1)-V(b,1)) has the SAME strict sign as du a * dv b!
      have hsame_uv : 0 < (du a * dv b) *
          ((net.U (a + 2) 1 - net.U a 1) * (net.V (b + 2) 1 - net.V b 1)) := by
        have hprod := mul_pos (neg_pos.mpr huB) (neg_pos.mpr hvB)
        linarith [show (-(du a * (net.U (a + 2) 1 - net.U a 1))) *
                       (-(dv b * (net.V (b + 2) 1 - net.V b 1))) =
            (du a * dv b) * ((net.U (a + 2) 1 - net.U a 1) * (net.V (b + 2) 1 - net.V b 1)) by
              dsimp [du, dv]; ring]
      by_contra hle
      have hneg : dw c * (du a * dv b) < 0 :=
        lt_of_le_of_ne (not_lt.mp hle) (mul_ne_zero hdw_ne (mul_ne_zero hu0_ne hv0_ne))
      have ht0 : dw c * Δ0 ≤ 0 := by
        have hsq : 0 < (du a * dv b) ^ 2 := sq_pos_of_ne_zero (mul_ne_zero hu0_ne hv0_ne)
        have hmul : (dw c * Δ0) * (du a * dv b) ^ 2 ≤ 0 := by
          have hid : (dw c * Δ0) * (du a * dv b) ^ 2 =
              (dw c * (du a * dv b)) * (Δ0 * (du a * dv b)) := by ring
          rw [hid]; exact mul_nonpos_of_nonpos_of_nonneg hneg.le hr0
        exact nonpos_of_mul_nonpos_left hmul hsq
      have ht1 : (net.w c 1 - net.w (c + 2) 1) * Δ1 ≤ 0 := by
        let p1 := (net.U (a + 2) 1 - net.U a 1) * (net.V (b + 2) 1 - net.V b 1)
        have hp1_ne : p1 ≠ 0 := by
          intro hz
          have h0 : (du a * dv b) * p1 = 0 := by rw [hz, mul_zero]
          have hpos' : 0 < (du a * dv b) * p1 := hsame_uv
          linarith
        have hsq1 : 0 < p1 ^ 2 := sq_pos_of_ne_zero hp1_ne
        have hw1_same : 0 < dw c * (net.w c 1 - net.w (c + 2) 1) := by
          dsimp [dw]
          linarith [show (net.w c 0 - net.w (c + 2) 0) * (net.w c 1 - net.w (c + 2) 1) =
            (net.w (c + 2) 0 - net.w c 0) * (net.w (c + 2) 1 - net.w c 1) by ring]
        have hw1_p1_neg : (net.w c 1 - net.w (c + 2) 1) * p1 < 0 := by
          have hsqw : 0 < (dw c) ^ 2 := sq_pos_of_ne_zero hdw_ne
          have hsq0 : 0 < (du a * dv b) ^ 2 := sq_pos_of_ne_zero (mul_ne_zero hu0_ne hv0_ne)
          have hp_pos : 0 < (dw c * (net.w c 1 - net.w (c + 2) 1)) * ((du a * dv b) * p1) :=
            mul_pos hw1_same hsame_uv
          have hp_neg := mul_neg_of_pos_of_neg hp_pos hneg
          have hid : (dw c * (net.w c 1 - net.w (c + 2) 1)) * ((du a * dv b) * p1) *
              (dw c * (du a * dv b)) =
              ((net.w c 1 - net.w (c + 2) 1) * p1) * ((dw c) ^ 2 * (du a * dv b) ^ 2) := by ring
          rw [hid] at hp_neg
          by_contra hge1
          linarith [mul_nonneg (not_lt.mp hge1) (mul_pos hsqw hsq0).le]
        have hmul1 : ((net.w c 1 - net.w (c + 2) 1) * Δ1) * p1 ^ 2 ≤ 0 := by
          have hid : ((net.w c 1 - net.w (c + 2) 1) * Δ1) * p1 ^ 2 =
              ((net.w c 1 - net.w (c + 2) 1) * p1) * (Δ1 * p1) := by ring
          rw [hid]; exact mul_nonpos_of_nonpos_of_nonneg hw1_p1_neg.le hr1_raw
        exact nonpos_of_mul_nonpos_left hmul1 hsq1
      linarith
    -- Multiply the 4 positive products at (0,1), (1,0), (1,1), (2,0)!
    have hp01 := hsign_prod 0 1
    have hp10 := hsign_prod 1 0
    have hp11 := hsign_prod 1 1
    have hp20 := hsign_prod 2 0
    have hs01 : (0 : ZMod 4) + 1 = 1 := by decide
    have hs10 : (1 : ZMod 4) + 0 = 1 := by decide
    have hs11 : (1 : ZMod 4) + 1 = 2 := by decide
    have hs20 : (2 : ZMod 4) + 0 = 2 := by decide
    rw [hs01] at hp01; rw [hs10] at hp10; rw [hs11] at hp11; rw [hs20] at hp20
    have h4pos := mul_pos (mul_pos hp01 hp10) (mul_pos hp11 hp20)
    have hdu2_neg : du 2 = -du 0 := by
      dsimp [du]
      have h22 : (2 : ZMod 4) + 2 = 0 := by decide
      have h02 : (0 : ZMod 4) + 2 = 2 := by decide
      rw [h22, h02]; ring
    rw [hdu2_neg] at h4pos
    have hnonpos : ((dw 1 * (du 0 * dv 1)) * (dw 1 * (du 1 * dv 0))) *
        ((dw 2 * (du 1 * dv 1)) * (dw 2 * (-du 0 * dv 0))) ≤ 0 := by
      have hid : ((dw 1 * (du 0 * dv 1)) * (dw 1 * (du 1 * dv 0))) *
          ((dw 2 * (du 1 * dv 1)) * (dw 2 * (-du 0 * dv 0))) =
          -((du 0 * dw 1 * dw 2 * du 1 * dv 0 * dv 1) ^ 2) := by ring
      rw [hid]
      linarith [sq_nonneg (du 0 * dw 1 * dw 2 * du 1 * dv 0 * dv 1)]
    linarith

/-! ## Master Universal Theorems (`∀ n ≥ 3`, Over Any Linearly Ordered Field, `ℝ`, and `ℚ`) -/

/-- Impossibility of width-2 strict modular addition for every `n ≥ 3` over any linearly
ordered field `F`. -/
theorem not_exists_width_two_strict_solution_field
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (n : ℕ) (hn : 3 ≤ n) : ¬ ∃ net : ModAddNet F n 2, net.IsStrictSolution := by
  rintro ⟨net, hsol⟩
  rcases four_dvd_or_odd_prime_dvd n hn with hdvd4 | ⟨p, hp_prime, hp3, hpdvd⟩
  · obtain ⟨net4, hsol4⟩ := restrict_to_divisor (by omega : 3 ≤ 4) hdvd4 hn net hsol
    have : NeZero (4 : ℕ) := ⟨by omega⟩
    obtain ⟨net4G, hg4⟩ := exists_generic_of_strict (by omega : 3 ≤ 4) net4 hsol4
    exact no_generic_mod_four net4G hg4
  · obtain ⟨netP, hsolP⟩ := restrict_to_divisor hp3 hpdvd hn net hsol
    have : NeZero p := ⟨hp_prime.ne_zero⟩
    obtain ⟨netPG, hgP⟩ := exists_generic_of_strict hp3 netP hsolP
    rcases prime_all_typeA_or_all_typeB hp_prime hp3 netPG hgP with hTA | hTB
    · exact no_generic_typeA hp3 netPG hgP hTA
    · exact no_generic_typeB_odd_prime hp_prime hp3 netPG hgP hTB

/-- Impossibility of strict modular addition at any width `m < 3` (`m ∈ {0, 1, 2}`) for every
`n ≥ 3` over any linearly ordered field `F`. -/
theorem not_exists_width_lt_three_strict_solution_field
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (n : ℕ) (hn : 3 ≤ n) (m : ℕ) (hm : m < 3) :
    ¬ ∃ net : ModAddNet F n m, net.IsStrictSolution := by
  rintro ⟨net, hsol⟩
  obtain ⟨net2, hsol2⟩ := pad_to_width_two (by omega : m ≤ 2) net hsol
  exact not_exists_width_two_strict_solution_field n hn ⟨net2, hsol2⟩

/-- Universal Minimum-Width Theorem over any linearly ordered field `F`:
for every `n ≥ 3`, width `3` strictly solves modular addition on `ℤ/nℤ`, and no width `m < 3`
can do so. -/
theorem min_width_modular_addition_eq_three_field
    {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (n : ℕ) (hn : 3 ≤ n) :
    (∃ net : ModAddNet F n 3, net.IsStrictSolution) ∧
    (∀ m < 3, ¬ ∃ net : ModAddNet F n m, net.IsStrictSolution) :=
  ⟨exists_width_three_strict_solution_field n (by omega),
   not_exists_width_lt_three_strict_solution_field n hn⟩

/-- **Main Universal Theorem over `ℝ` (`∀ n ≥ 3, d_min(n) = 3`):**
For every integer `n ≥ 3`, a one-hidden-layer additive ReLU network over `ℝ` with no direct
input-to-score skip connection achieves strict modular addition on `(ℤ/nℤ)² → ℤ/nℤ` at hidden
width `3`, and never at hidden width `m < 3`. -/
theorem min_width_modular_addition_real_eq_three (n : ℕ) (hn : 3 ≤ n) :
    (∃ net : ModAddNet ℝ n 3, net.IsStrictSolution) ∧
    (∀ m < 3, ¬ ∃ net : ModAddNet ℝ n m, net.IsStrictSolution) :=
  min_width_modular_addition_eq_three_field (F := ℝ) n hn

/-- Order-theoretic `IsLeast` formulation over `ℝ`: `3` is the least hidden width admitting a
strict one-layer additive ReLU solution for modular addition on `ℤ/nℤ` (`∀ n ≥ 3`). -/
theorem isLeast_width_modular_addition_real (n : ℕ) (hn : 3 ≤ n) :
    IsLeast {m : ℕ | ∃ net : ModAddNet ℝ n m, net.IsStrictSolution} 3 := by
  refine ⟨exists_width_three_strict_solution_field (F := ℝ) n (by omega), ?_⟩
  intro m hm
  by_contra hlt
  exact not_exists_width_lt_three_strict_solution_field (F := ℝ) n hn m (not_le.mp hlt) hm

/-- Companion specialization over `ℚ` (`∀ n ≥ 3, d_min(n) = 3` over rational parameters). -/
theorem min_width_modular_addition_rat_eq_three (n : ℕ) (hn : 3 ≤ n) :
    (∃ net : ModAddNet ℚ n 3, net.IsStrictSolution) ∧
    (∀ m < 3, ¬ ∃ net : ModAddNet ℚ n m, net.IsStrictSolution) :=
  min_width_modular_addition_eq_three_field (F := ℚ) n hn

/-- Sharpness witness over `ℝ` at `n = 2`: width `2` strictly solves `ℤ/2ℤ` addition. -/
theorem exists_width_two_strict_solution_mod_two_real :
    ∃ net : ModAddNet ℝ 2 2, net.IsStrictSolution :=
  exists_width_two_strict_solution_mod_two (F := ℝ)

end ModAddMinWidth
