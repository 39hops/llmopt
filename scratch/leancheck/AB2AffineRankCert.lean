import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Max
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Phase AB2 — Formal Nonsingularity, Affine Factorization Rank, and Prefix-Conflict Lower Bounds

Mechanically verifies all three mathematical pillars of Phase AB2 (`Carbon_AB_AC_Relay.md` §AB2)
using zero heavy linear-algebra imports:
1. `mulVec_eq_zero_of_inf_residual_lt_one` & `mulVec_injective_of_inf_residual_lt_one`:
   The dyadic interval certificate step `max_i ∑_j |(I - R M)_{i,j}| < 1` implies `M` has trivial
   kernel and injective matrix-vector multiplication over `ℝ`.
2. `injective_linear_fin_le`, `affine_factorization_width_lower_bound`, &
   `sixty_four_affine_questions_require_63`:
   Elementary Gaussian-elimination induction proving any injective `ℝ`-linear map
   `(Fin N → ℝ) → (Fin M → ℝ)` satisfies `N ≤ M`, and consequently any `N × N` answer matrix `A`
   certified nonsingular via `max_i ∑_j |(I - R A)_{i,j}| < 1` that factors affinely through `m`
   retained real numbers (`A_{p,q} = ∑_{k < m} z_{p,k} w_{k,q} + b_q`) forces `N ≤ m + 1`
   (`m ≥ 63` when `N = 64`).
3. `prefix_conflict_clique_state_lower_bound`:
   A `K`-clique of prefixes with pairwise distinguishing common continuations forces any exact
   deterministic `S`-state predictor to satisfy `Function.Injective enc` and `K ≤ S`.
-/

namespace AB2AffineRankCert

open scoped BigOperators

/-- Explicit matrix-vector product `(M *ᵥ v)_i = ∑_j M_{i,j} v_j`. -/
def matVec {r c : Type*} [Fintype c] (M : r → c → ℝ) (v : c → ℝ) : r → ℝ :=
  fun i => ∑ j : c, M i j * v j

/-- Explicit matrix-matrix product `(A * B)_{i,k} = ∑_j A_{i,j} B_{j,k}`. -/
def matMul {r m c : Type*} [Fintype m] (A : r → m → ℝ) (B : m → c → ℝ) : r → c → ℝ :=
  fun i k => ∑ j : m, A i j * B j k

/-- Residual entry `(I - R M)_{i,j}`. -/
def idSubMul {n : Type*} [DecidableEq n] [Fintype n] (R M : n → n → ℝ) : n → n → ℝ :=
  fun i j => (if i = j then (1 : ℝ) else 0) - matMul R M i j

lemma matVec_sub {r c : Type*} [Fintype c] (M : r → c → ℝ) (x y : c → ℝ) :
    matVec M (fun j => x j - y j) = fun i => matVec M x i - matVec M y i := by
  funext i
  simp only [matVec, mul_sub, Finset.sum_sub_distrib]

lemma matVec_matMul {r m c : Type*} [Fintype m] [Fintype c]
    (A : r → m → ℝ) (B : m → c → ℝ) (v : c → ℝ) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  funext i
  simp only [matVec, matMul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro j _
  refine Finset.sum_congr rfl ?_
  intro k _
  ring

/-- If `max_i ∑_j |(I - R M)_{i,j}| < 1`, then `matVec M v = (fun _ => 0) → v = (fun _ => 0)`. -/
theorem mulVec_eq_zero_of_inf_residual_lt_one
    {n : ℕ} [NeZero n]
    (R M : Fin n → Fin n → ℝ)
    (h_res : ∀ i : Fin n, ∑ j : Fin n, |idSubMul R M i j| < 1)
    (v : Fin n → ℝ)
    (hv : matVec M v = fun _ => 0) :
    v = fun _ => 0 := by
  by_contra h_ne
  obtain ⟨i₀, _, hi₀_max⟩ :=
    Finset.exists_max_image (Finset.univ : Finset (Fin n)) (fun i => |v i|) Finset.univ_nonempty
  have h_pos : 0 < |v i₀| := by
    by_contra h_not_pos
    apply h_ne
    funext j
    have hj_le : |v j| ≤ |v i₀| := hi₀_max j (Finset.mem_univ j)
    have hj_nonneg : 0 ≤ |v j| := abs_nonneg (v j)
    have hj_zero : |v j| = 0 := by linarith
    exact abs_eq_zero.mp hj_zero
  have h_id : matVec (idSubMul R M) v i₀ = v i₀ := by
    have h_rm : matVec (matMul R M) v i₀ = 0 := by
      rw [matVec_matMul, hv]
      simp [matVec]
    have h_expand :
        matVec (idSubMul R M) v i₀ =
          (∑ j : Fin n, (if i₀ = j then (1 : ℝ) else 0) * v j) - matVec (matMul R M) v i₀ := by
      simp only [matVec, idSubMul, sub_mul, Finset.sum_sub_distrib]
    have h_one : (∑ j : Fin n, (if i₀ = j then (1 : ℝ) else 0) * v j) = v i₀ := by
      simp
    rw [h_expand, h_one, h_rm, sub_zero]
  have h_tri : |v i₀| ≤ ∑ j : Fin n, |idSubMul R M i₀ j| * |v j| := by
    rw [← h_id]
    calc
      |∑ j : Fin n, idSubMul R M i₀ j * v j|
          ≤ ∑ j : Fin n, |idSubMul R M i₀ j * v j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin n, |idSubMul R M i₀ j| * |v j| := by
          refine Finset.sum_congr rfl ?_
          intro j _
          exact abs_mul _ _
  have h_bound : ∑ j : Fin n, |idSubMul R M i₀ j| * |v j| ≤ (∑ j : Fin n, |idSubMul R M i₀ j|) * |v i₀| := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum ?_
    intro j _
    exact mul_le_mul_of_nonneg_left (hi₀_max j (Finset.mem_univ j)) (abs_nonneg _)
  have h_strict : (∑ j : Fin n, |idSubMul R M i₀ j|) * |v i₀| < 1 * |v i₀| :=
    mul_lt_mul_of_pos_right (h_res i₀) h_pos
  linarith

/-- Residual infinity-norm bound `< 1` implies `matVec M` is injective. -/
theorem mulVec_injective_of_inf_residual_lt_one
    {n : ℕ} [NeZero n]
    (R M : Fin n → Fin n → ℝ)
    (h_res : ∀ i : Fin n, ∑ j : Fin n, |idSubMul R M i j| < 1) :
    Function.Injective (matVec M) := by
  intro x y hxy
  have hsub : matVec M (fun j => x j - y j) = fun _ => 0 := by
    rw [matVec_sub]
    funext i
    have hi : matVec M x i = matVec M y i := congrFun hxy i
    linarith
  have hzero := mulVec_eq_zero_of_inf_residual_lt_one R M h_res (fun j => x j - y j) hsub
  funext j
  have hj : x j - y j = 0 := congrFun hzero j
  linarith

/-- Elementary Gaussian-elimination dimension lemma: if `f : (Fin N → ℝ) → (Fin M → ℝ)` is
    additive, homogeneous, and injective, then `N ≤ M`. -/
theorem injective_linear_fin_le :
    ∀ (M N : ℕ) (f : (Fin N → ℝ) → (Fin M → ℝ)),
      (∀ u v, f (fun i => u i + v i) = fun j => f u j + f v j) →
      (∀ (c : ℝ) u, f (fun i => c * u i) = fun j => c * f u j) →
      Function.Injective f →
      N ≤ M
  | 0, 0, _, _, _, _ => le_rfl
  | 0, n + 1, f, _, _, h_inj => by
      let e0 : Fin (n + 1) → ℝ := fun i => if i = 0 then 1 else 0
      let z0 : Fin (n + 1) → ℝ := fun _ => 0
      have h_eq : f e0 = f z0 := by
        funext j
        exact Fin.elim0 j
      have h_e0_zero : e0 = z0 := h_inj h_eq
      have h10 : (1 : ℝ) = 0 := by
        have := congrFun h_e0_zero 0
        simp [e0, z0] at this
      norm_num at h10
  | m + 1, 0, _, _, _, _ => Nat.zero_le _
  | m + 1, n + 1, f, h_add, h_smul, h_inj => by
      let z_in : Fin (n + 1) → ℝ := fun _ => 0
      let z_out : Fin (m + 1) → ℝ := fun _ => 0
      have hf0 : f z_in = z_out := by
        have h0 := h_smul 0 z_in
        have hz : (fun i => (0 : ℝ) * z_in i) = z_in := by funext i; simp [z_in]
        rw [hz] at h0
        funext j
        have hj := congrFun h0 j
        simpa [z_out] using hj
      let elast : Fin (n + 1) → ℝ := fun i => if i = Fin.last n then 1 else 0
      have helast_ne : elast ≠ z_in := by
        intro h
        have h1 : elast (Fin.last n) = 0 := congrFun h (Fin.last n)
        simp [elast] at h1
      have hfelast_ne : f elast ≠ z_out := by
        intro h
        apply helast_ne
        apply h_inj
        rw [h, hf0]
      have hk0 : ∃ k₀ : Fin (m + 1), f elast k₀ ≠ 0 := by
        by_contra hall
        apply hfelast_ne
        funext k
        by_contra hkne
        exact hall ⟨k, hkne⟩
      obtain ⟨k₀, hk₀⟩ := hk0
      let extVec : (Fin n → ℝ) → (Fin (n + 1) → ℝ) :=
        fun u i => if h : i.val < n then u ⟨i.val, h⟩ else 0
      have hext_add : ∀ u v, extVec (fun i => u i + v i) = fun i => extVec u i + extVec v i := by
        intro u v; funext i
        by_cases h : i.val < n <;> simp [extVec, h]
      have hext_smul : ∀ (c : ℝ) u, extVec (fun i => c * u i) = fun i => c * extVec u i := by
        intro c u; funext i
        by_cases h : i.val < n <;> simp [extVec, h]
      let coeff : (Fin n → ℝ) → ℝ := fun u => -(f (extVec u) k₀) / (f elast k₀)
      have hcoeff_add : ∀ u v, coeff (fun i => u i + v i) = coeff u + coeff v := by
        intro u v
        simp only [coeff, hext_add, h_add]
        ring
      have hcoeff_smul : ∀ (c : ℝ) u, coeff (fun i => c * u i) = c * coeff u := by
        intro c u
        simp only [coeff, hext_smul, h_smul]
        ring
      let elim : (Fin n → ℝ) → (Fin (n + 1) → ℝ) :=
        fun u i => extVec u i + coeff u * elast i
      let g : (Fin n → ℝ) → (Fin m → ℝ) := fun u j => f (elim u) (k₀.succAbove j)
      have hg_add : ∀ u v, g (fun i => u i + v i) = fun j => g u j + g v j := by
        intro u v; funext j
        have helim : elim (fun i => u i + v i) = fun i => elim u i + elim v i := by
          funext i
          simp only [elim, hext_add, hcoeff_add]
          ring
        have hf_el := h_add (elim u) (elim v)
        simp only [g, helim]
        exact congrFun hf_el (k₀.succAbove j)
      have hg_smul : ∀ (c : ℝ) u, g (fun i => c * u i) = fun j => c * g u j := by
        intro c u; funext j
        have helim : elim (fun i => c * u i) = fun i => c * elim u i := by
          funext i
          simp only [elim, hext_smul, hcoeff_smul]
          ring
        have hf_el := h_smul c (elim u)
        simp only [g, helim]
        exact congrFun hf_el (k₀.succAbove j)
      have hg_inj : Function.Injective g := by
        intro u v huv
        let d : Fin n → ℝ := fun i => u i + (-1 : ℝ) * v i
        have hdiff_g : ∀ j : Fin m, g d j = 0 := by
          intro j
          have h1 := congrFun (hg_add u (fun i => (-1 : ℝ) * v i)) j
          have h2 := congrFun (hg_smul (-1 : ℝ) v) j
          have hj : g u j = g v j := congrFun huv j
          change g d j = 0
          rw [h1, h2, hj]
          ring
        have hfd_zero : f (elim d) = z_out := by
          funext k
          by_cases hk : k = k₀
          · subst hk
            have h1 := congrFun (h_add (extVec d) (fun i => coeff d * elast i)) k
            have h2 := congrFun (h_smul (coeff d) elast) k
            change f (elim d) k = 0
            have hel_eq : elim d = fun i => extVec d i + coeff d * elast i := rfl
            rw [hel_eq, h1, h2]
            simp only [coeff]
            have hcancel : -(f (extVec d) k) / f elast k * f elast k = -(f (extVec d) k) :=
              div_mul_cancel₀ (-(f (extVec d) k)) hk₀
            linarith
          · obtain ⟨j, rfl⟩ := Fin.exists_succAbove_eq hk
            exact hdiff_g j
        have helim_zero : elim d = z_in := by
          apply h_inj
          rw [hfd_zero, hf0]
        funext i
        have hi := congrFun helim_zero ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
        have hlast_ne : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (n + 1)) ≠ Fin.last n := by
          intro heq
          have hv : i.val = n := congrArg Fin.val heq
          omega
        simp only [elim, extVec, i.isLt, ↓reduceDIte, elast, hlast_ne, ↓reduceIte,
          mul_zero, add_zero, z_in] at hi
        change u i + (-1 : ℝ) * v i = 0 at hi
        linarith
      have h_ih := injective_linear_fin_le m n g hg_add hg_smul hg_inj
      omega

/-- Any `N × N` answer matrix `A` certified nonsingular via `max_i ∑_j |(I - R A)_{i,j}| < 1`
    that factors affinely through `m` retained real numbers forces `N ≤ m + 1`. -/
theorem affine_factorization_width_lower_bound
    {N m : ℕ} [NeZero N]
    (R A : Fin N → Fin N → ℝ)
    (h_res : ∀ i : Fin N, ∑ j : Fin N, |idSubMul R A i j| < 1)
    (z : Fin N → Fin m → ℝ)
    (w : Fin m → Fin N → ℝ)
    (b : Fin N → ℝ)
    (h_fac : ∀ p q : Fin N, A p q = (∑ k : Fin m, z p k * w k q) + b q) :
    N ≤ m + 1 := by
  let Z_aug : Fin N → Fin (m + 1) → ℝ :=
    fun p idx => if h : idx.val < m then z p ⟨idx.val, h⟩ else 1
  let W_aug : Fin (m + 1) → Fin N → ℝ :=
    fun idx q => if h : idx.val < m then w ⟨idx.val, h⟩ q else b q
  have h_mat_eq : A = matMul Z_aug W_aug := by
    funext p q
    rw [h_fac p q]
    unfold matMul
    rw [Fin.sum_univ_castSucc]
    have h_init :
        (∑ k : Fin m, Z_aug p k.castSucc * W_aug k.castSucc q) = ∑ k : Fin m, z p k * w k q := by
      refine Finset.sum_congr rfl ?_
      intro k _
      simp [Z_aug, W_aug, k.isLt]
    have h_last : Z_aug p (Fin.last m) * W_aug (Fin.last m) q = b q := by
      simp [Z_aug, W_aug]
    rw [h_init, h_last]
  have h_inj_A : Function.Injective (matVec A) :=
    mulVec_injective_of_inf_residual_lt_one R A h_res
  let f : (Fin N → ℝ) → (Fin (m + 1) → ℝ) := matVec W_aug
  have hf_add : ∀ u v, f (fun q => u q + v q) = fun idx => f u idx + f v idx := by
    intro u v; funext idx
    simp only [f, matVec, mul_add, Finset.sum_add_distrib]
  have hf_smul : ∀ (c : ℝ) u, f (fun q => c * u q) = fun idx => c * f u idx := by
    intro c u; funext idx
    simp only [f, matVec, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro q _; ring
  have hf_inj : Function.Injective f := by
    intro u v huv
    apply h_inj_A
    rw [h_mat_eq, matVec_matMul, matVec_matMul]
    exact congrArg (matVec Z_aug) huv
  exact injective_linear_fin_le (m + 1) N f hf_add hf_smul hf_inj

/-- Specialization to the `64 × 64` prefix-continuation logit-difference witness: `63 ≤ m`. -/
theorem sixty_four_affine_questions_require_63
    {m : ℕ}
    (R A : Fin 64 → Fin 64 → ℝ)
    (h_res : ∀ i : Fin 64, ∑ j : Fin 64, |idSubMul R A i j| < 1)
    (z : Fin 64 → Fin m → ℝ)
    (w : Fin m → Fin 64 → ℝ)
    (b : Fin 64 → ℝ)
    (h_fac : ∀ p q : Fin 64, A p q = (∑ k : Fin m, z p k * w k q) + b q) :
    63 ≤ m := by
  have h := affine_factorization_width_lower_bound R A h_res z w b h_fac
  omega

/-- Prefix-conflict `K`-clique lower bound for any deterministic `S`-state predictor: `K ≤ S`. -/
theorem prefix_conflict_clique_state_lower_bound
    {K S : ℕ} {Cont Out : Type*}
    (truth : Fin K → Cont → Out)
    (h_clique : ∀ i j : Fin K, i ≠ j → ∃ c : Cont, truth i c ≠ truth j c)
    (enc : Fin K → Fin S)
    (dec : Fin S → Cont → Out)
    (h_exact : ∀ i : Fin K, ∀ c : Cont, dec (enc i) c = truth i c) :
    Function.Injective enc ∧ K ≤ S := by
  have h_inj : Function.Injective enc := by
    intro i j hij
    by_contra hne
    obtain ⟨c, hc⟩ := h_clique i j hne
    have h1 := h_exact i c
    have h2 := h_exact j c
    rw [hij] at h1
    exact hc (h1.symm.trans h2)
  exact ⟨h_inj, by simpa [Fintype.card_fin] using Fintype.card_le_of_injective enc h_inj⟩

end AB2AffineRankCert
