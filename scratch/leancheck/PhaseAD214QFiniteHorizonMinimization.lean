/-
  PhaseAD214QFiniteHorizonMinimization.lean
  =========================================
  Kernel-checked Lean 4 formalization for `Carbon_AD214Q.md` (Items 1, 3, and 5 / `AD2.15-Q`):

  1. **General Layered Finite-Horizon Deterministic Machines & Exact Myhill–Nerode Certificates**:
     - `homomorphism_certificate_soundness`: A layerwise simulation map `π` between a
       product machine (`M_net ⊗ M_monitor`) and a minimized machine `M_min` checking only
       local step commutation (`O(∑ |P_k|)` edges) guarantees exact output agreement across
       all `|Σ|^H` (`3^H`) length-`H` words without enumerating inputs!
     - `backward_injective_states_pairwise_separable`: If `M.color` is injective at terminal
       layer `H` and every transition row `a ↦ M.step k s a` is injective at layers `0..H-1`
       (the exact invariant of backward triple-deduplication), then every pair of distinct
       states `s₁ ≠ s₂` at layer `k` has an explicit separating suffix `u` of length `H - k`!
     - `minimal_machine_lower_bound_any_competitor`: If `M` additionally has prefix reachability
       witnesses at layer `k`, then EVERY deterministic machine `M'` computing the same
       horizon-`H` function must satisfy `M.width k ≤ M'.width k` at every layer `k = 0..H`!
  2. **Nonlocal Exponential Live-State Lower Bound (`AD2.15-Q` Nonlocal Bottleneck)**:
     - `half_repeat_exponential_live_states`: Any deterministic left-to-right machine deciding
       whether the first `m` ternary symbols equal the second `m` ternary symbols at horizon
       `2m` requires at least `3^m` states at midpoint layer `m`!
  3. **Seven-Member Group Binary-Branching Depth-3 Lower Bound (`AD2.14-Q` Item 3)**:
     - `binary_branching_tree_isolates_at_most_pow2` &
       `seven_member_binary_branching_requires_depth_three`: When a 7-member equivalence class
       admits at most `2` distinct answers on every legal shorter probe, no adaptive ternary
       decision tree of depth `≤ 2` can identify all `7` members (`4 < 7 ⟹ depth ≥ 3`).

  Zero `sorry`, zero custom axioms.
-/

import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Vector
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Image
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace PhaseAD214QFiniteHorizonMinimization

open scoped BigOperators

/-! ## Part I: Layered Finite-Horizon Deterministic Machines (Inductive by Remaining Horizon) -/

/-- A layered deterministic left-to-right finite-horizon machine with `n` remaining steps
    from current state type `S₀`, alphabet `Σ`, and terminal output `Out`. -/
inductive SuffixMachine (α Out : Type) : ℕ → Type → Type 1
  | terminal {S : Type} (color : S → Out) : SuffixMachine α Out 0 S
  | layer {n : ℕ} {S Next : Type}
      (step : S → α → Next)
      (rest : SuffixMachine α Out n Next) :
      SuffixMachine α Out (n + 1) S

/-- Evaluate `SuffixMachine` from state `s : S` on an exact length-`n` input vector `Fin n → α`. -/
def SuffixMachine.evalVec {α Out : Type} :
    ∀ {n : ℕ} {S : Type}, SuffixMachine α Out n S → S → (Fin n → α) → Out
  | 0, _, .terminal color, s, _ => color s
  | n + 1, _, .layer step rest, s, w =>
      rest.evalVec (step s (w 0)) (fun i : Fin n => w i.succ)

/-- Layerwise simulation / homomorphism certificate from `M₁` to `M₂` (`AD2.15-Q` O(|P|) certificate). -/
inductive SimCert {α Out : Type} :
    ∀ {n : ℕ} {S₁ S₂ : Type},
      SuffixMachine α Out n S₁ → SuffixMachine α Out n S₂ → (S₁ → S₂) → Prop
  | terminal {S₁ S₂ : Type} {c₁ : S₁ → Out} {c₂ : S₂ → Out} (π : S₁ → S₂)
      (h_col : ∀ s : S₁, c₂ (π s) = c₁ s) :
      SimCert (.terminal c₁) (.terminal c₂) π
  | layer {n : ℕ} {S₁ Next₁ S₂ Next₂ : Type}
      {step₁ : S₁ → α → Next₁} {rest₁ : SuffixMachine α Out n Next₁}
      {step₂ : S₂ → α → Next₂} {rest₂ : SuffixMachine α Out n Next₂}
      (π : S₁ → S₂) (π_next : Next₁ → Next₂)
      (h_comm : ∀ (s : S₁) (a : α), step₂ (π s) a = π_next (step₁ s a))
      (h_rest : SimCert rest₁ rest₂ π_next) :
      SimCert (.layer step₁ rest₁) (.layer step₂ rest₂) π

/-- **Theorem 1 (`homomorphism_certificate_soundness`)**:
    A local layerwise homomorphism certificate `SimCert M_prod M_min π` guarantees exact output
    equality across ALL `|α|^n` (`3^H`) length-`n` words without enumerating inputs! -/
theorem homomorphism_certificate_soundness {α Out : Type}
    {n : ℕ} {S₁ S₂ : Type}
    {M₁ : SuffixMachine α Out n S₁} {M₂ : SuffixMachine α Out n S₂}
    {π : S₁ → S₂} (h_cert : SimCert M₁ M₂ π) :
    ∀ (s : S₁) (w : Fin n → α), M₂.evalVec (π s) w = M₁.evalVec s w := by
  induction h_cert with
  | terminal π h_col =>
    intro s _
    exact h_col s
  | layer π π_next h_comm _ ih =>
    intro s w
    simp only [SuffixMachine.evalVec]
    rw [h_comm s (w 0)]
    exact ih ( _ ) (fun i => w i.succ)

/-- Backward transition-row & terminal-color injectivity invariant (satisfied by construction
    whenever each layer deduplicates `a ↦ next_state(s, a)` triples and terminal colors!). -/
inductive BackwardInjective {α Out : Type} :
    ∀ {n : ℕ} {S : Type}, SuffixMachine α Out n S → Prop
  | terminal {S : Type} {color : S → Out}
      (h_inj : Function.Injective color) :
      BackwardInjective (.terminal color)
  | layer {n : ℕ} {S Next : Type}
      {step : S → α → Next} {rest : SuffixMachine α Out n Next}
      (h_row_inj : Function.Injective step)
      (h_rest : BackwardInjective rest) :
      BackwardInjective (.layer step rest)

/-- Build a length-`(n + 1)` word `Fin (n + 1) → α` from head `a : α` and tail `Fin n → α`. -/
def consVec {α : Type} {n : ℕ} (a : α) (tail : Fin n → α) : Fin (n + 1) → α :=
  Fin.cases a tail

@[simp]
lemma consVec_zero {α : Type} {n : ℕ} (a : α) (tail : Fin n → α) :
    consVec a tail 0 = a := rfl

@[simp]
lemma consVec_succ {α : Type} {n : ℕ} (a : α) (tail : Fin n → α) (i : Fin n) :
    consVec a tail i.succ = tail i := rfl

/-- **Theorem 2 (`backward_injective_states_pairwise_separable`)**:
    In any `BackwardInjective` machine, any two distinct states `s₁ ≠ s₂` admit an explicit
    separating suffix `u : Fin n → α` where `M.evalVec s₁ u ≠ M.evalVec s₂ u`! -/
theorem backward_injective_states_pairwise_separable {α Out : Type}
    {n : ℕ} {S : Type} {M : SuffixMachine α Out n S}
    (h_binj : BackwardInjective M) :
    ∀ {s₁ s₂ : S}, s₁ ≠ s₂ → ∃ u : Fin n → α, M.evalVec s₁ u ≠ M.evalVec s₂ u := by
  induction h_binj with
  | @terminal S color h_inj =>
    intro s₁ s₂ hne
    refine ⟨fun i => Fin.elim0 i, ?_⟩
    intro heq
    exact hne (h_inj heq)
  | @layer n S Next step rest h_row_inj _ ih =>
    intro s₁ s₂ hne
    have h_fn_ne : step s₁ ≠ step s₂ := fun h => hne (h_row_inj h)
    have h_ex_a : ∃ a : α, step s₁ a ≠ step s₂ a := by
      by_contra h_all
      apply h_fn_ne
      funext a
      by_contra ha_ne
      exact h_all ⟨a, ha_ne⟩
    rcases h_ex_a with ⟨a, ha_ne⟩
    rcases ih ha_ne with ⟨tail_u, h_tail_ne⟩
    refine ⟨consVec a tail_u, ?_⟩
    dsimp [SuffixMachine.evalVec]
    exact h_tail_ne

/-- Concatenate a length-`k` prefix `Fin k → α` and length-`n` suffix `Fin n → α` into `Fin (k + n) → α`. -/
def appendVec {α : Type} {k n : ℕ} (p : Fin k → α) (u : Fin n → α) : Fin (k + n) → α :=
  fun i =>
    if h : i.val < k then
      p ⟨i.val, h⟩
    else
      u ⟨i.val - k, by omega⟩

/-- **Theorem 3 (`minimal_machine_lower_bound_any_competitor`)**:
    Suppose at depth `k`, a `BackwardInjective` suffix machine `M_min` over finite state type `S_min`
    is reachable via prefix witnesses `pref : S_min → (Fin k → α)` computing horizon-`(k + n)`
    function `F`, while competitor machine `(S_comp, reach_comp, M_comp)` also computes `F`
    via `F (appendVec p u) = M_comp.evalVec (reach_comp p) u`.
    Then `Fintype.card S_min ≤ Fintype.card S_comp` (`M_min` achieves the exact global minimum)! -/
theorem minimal_machine_lower_bound_any_competitor {α Out : Type}
    {k n : ℕ} {S_min S_comp : Type} [Fintype S_min] [Fintype S_comp]
    (F : (Fin (k + n) → α) → Out)
    (M_min : SuffixMachine α Out n S_min)
    (h_binj : BackwardInjective M_min)
    (pref : S_min → (Fin k → α))
    (h_min_sound : ∀ (s : S_min) (u : Fin n → α), M_min.evalVec s u = F (appendVec (pref s) u))
    (reach_comp : (Fin k → α) → S_comp)
    (M_comp : SuffixMachine α Out n S_comp)
    (h_comp_sound : ∀ (p : Fin k → α) (u : Fin n → α), M_comp.evalVec (reach_comp p) u = F (appendVec p u)) :
    Fintype.card S_min ≤ Fintype.card S_comp := by
  refine Fintype.card_le_of_injective (fun s : S_min => reach_comp (pref s)) ?_
  intro s₁ s₂ h_eq_comp
  by_contra h_ne
  rcases backward_injective_states_pairwise_separable h_binj h_ne with ⟨u, hu_ne⟩
  apply hu_ne
  dsimp only at h_eq_comp
  rw [h_min_sound s₁ u, h_min_sound s₂ u, ← h_comp_sound (pref s₁) u, ← h_comp_sound (pref s₂) u, h_eq_comp]

/-! ## Part II: Exponential Live-State Lower Bound for Nonlocal Half-Horizon Equality -/

/-- Nonlocal objective at horizon `m + m`: does the first half equal the second half? -/
def halfHorizonRepeatObj (m : ℕ) (w : Fin (m + m) → Fin 3) : Bool :=
  decide (∀ i : Fin m, w ⟨i.val, by omega⟩ = w ⟨m + i.val, by omega⟩)

lemma appendVec_left {α : Type} {m : ℕ} (p u : Fin m → α) (i : Fin m) :
    appendVec p u ⟨i.val, by omega⟩ = p i := by
  simp [appendVec, i.isLt]

lemma appendVec_right {α : Type} {m : ℕ} (p u : Fin m → α) (i : Fin m) :
    appendVec p u ⟨m + i.val, by omega⟩ = u i := by
  have hnot : ¬ (m + i.val < m) := by omega
  simp only [appendVec, hnot, ↓reduceDIte]
  congr 1
  apply Fin.ext
  dsimp
  omega

/-- **Theorem 4 (`half_repeat_exponential_live_states`)**:
    Any deterministic left-to-right machine computing `halfHorizonRepeatObj m` at midpoint
    layer `m` must have at least `3^m` live states! -/
theorem half_repeat_exponential_live_states
    (m : ℕ) {S_mid : Type} [Fintype S_mid]
    (reach_mid : (Fin m → Fin 3) → S_mid)
    (M_rem : SuffixMachine (Fin 3) Bool m S_mid)
    (h_sound : ∀ (p u : Fin m → Fin 3),
      M_rem.evalVec (reach_mid p) u = halfHorizonRepeatObj m (appendVec p u)) :
    3 ^ m ≤ Fintype.card S_mid := by
  have h_card_pref : Fintype.card (Fin m → Fin 3) = 3 ^ m := by
    rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]
  rw [← h_card_pref]
  refine Fintype.card_le_of_injective reach_mid ?_
  intro p₁ p₂ h_same_state
  have h_ev := h_sound p₁ p₁
  have h_ev2 := h_sound p₂ p₁
  rw [h_same_state] at h_ev
  have h_true : halfHorizonRepeatObj m (appendVec p₁ p₁) = true := by
    simp only [halfHorizonRepeatObj, decide_eq_true_eq]
    intro i
    rw [appendVec_left, appendVec_right]
  rw [h_true] at h_ev
  have h_p2_true : halfHorizonRepeatObj m (appendVec p₂ p₁) = true := by
    rw [← h_ev2, h_ev]
  simp only [halfHorizonRepeatObj, decide_eq_true_eq] at h_p2_true
  funext i
  have hi := h_p2_true i
  rw [appendVec_left, appendVec_right] at hi
  exact hi.symm

/-! ## Part III: Seven-Member Group Binary-Branching Depth-3 Lower Bound (`AD2.14-Q` Item 3) -/

/-- Bounded-depth adaptive query tree over probe type `Q`, ternary responses `Fin 3`, and leaf IDs `L`. -/
inductive BoundedTernaryTree (Q L : Type) : ℕ → Type
  | leaf {d : ℕ} (label : L) : BoundedTernaryTree Q L d
  | ask {d : ℕ} (q : Q) (next : Fin 3 → BoundedTernaryTree Q L d) :
      BoundedTernaryTree Q L (d + 1)

def BoundedTernaryTree.eval {Q L : Type} :
    ∀ {d : ℕ}, BoundedTernaryTree Q L d → (Q → Fin 3) → L
  | _, .leaf label, _ => label
  | _, .ask q next, f => (next (f q)).eval f

/-- **Lemma (`binary_branching_tree_image_card_le_pow2`)**:
    If every probe `q : Q` takes at most `2` distinct values across candidate set `G`,
    then a depth-`d` adaptive tree produces at most `2^d` distinct leaf labels across `G`! -/
lemma binary_branching_tree_image_card_le_pow2
    {Q L M : Type} [DecidableEq L] [DecidableEq M]
    (oracle : M → Q → Fin 3)
    (G : Finset M)
    (h_binary : ∀ q : Q, (G.image (fun m => oracle m q)).card ≤ 2) :
    ∀ {d : ℕ} (T : BoundedTernaryTree Q L d),
      (G.image (fun m => T.eval (oracle m))).card ≤ 2 ^ d := by
  intro d T
  induction T generalizing G with
  | @leaf d label =>
    by_cases hemp : G = ∅
    · subst hemp; simp
    · rcases Finset.nonempty_iff_ne_empty.mpr hemp with ⟨m₀, hm₀⟩
      have h_sub : G.image (fun _ => label) ⊆ {label} := by
        intro x hx
        rcases Finset.mem_image.mp hx with ⟨_, _, rfl⟩
        exact Finset.mem_singleton_self label
      have h_le1 : (G.image (fun _ => label)).card ≤ 1 :=
        le_trans (Finset.card_le_card h_sub) (by simp)
      have h_pos : 1 ≤ 2 ^ d := Nat.one_le_pow d 2 (by decide)
      exact le_trans h_le1 h_pos
  | @ask d q next ih =>
    let vals : Finset (Fin 3) := G.image (fun m => oracle m q)
    have h_vals_le2 : vals.card ≤ 2 := h_binary q
    have h_cover :
        G.image (fun m => (BoundedTernaryTree.ask q next).eval (oracle m)) ⊆
          vals.biUnion (fun v => (G.filter (fun m => oracle m q = v)).image (fun m => (next v).eval (oracle m))) := by
      intro l hl
      rcases Finset.mem_image.mp hl with ⟨m, hm, rfl⟩
      rw [Finset.mem_biUnion]
      refine ⟨oracle m q, Finset.mem_image_of_mem _ hm, ?_⟩
      exact Finset.mem_image.mpr ⟨m, Finset.mem_filter.mpr ⟨hm, rfl⟩, rfl⟩
    have h_each :
        ∀ v ∈ vals,
          ((G.filter (fun m => oracle m q = v)).image (fun m => (next v).eval (oracle m))).card ≤ 2 ^ d := by
      intro v _
      apply ih v (G.filter (fun m => oracle m q = v))
      intro q'
      have h_sub :
          (G.filter (fun m => oracle m q = v)).image (fun m => oracle m q') ⊆
            G.image (fun m => oracle m q') :=
        Finset.image_subset_image (Finset.filter_subset _ G)
      exact le_trans (Finset.card_le_card h_sub) (h_binary q')
    calc
      (G.image (fun m => (BoundedTernaryTree.ask q next).eval (oracle m))).card
          ≤ (vals.biUnion (fun v =>
              (G.filter (fun m => oracle m q = v)).image (fun m => (next v).eval (oracle m)))).card :=
            Finset.card_le_card h_cover
      _ ≤ ∑ v ∈ vals, ((G.filter (fun m => oracle m q = v)).image (fun m => (next v).eval (oracle m))).card :=
            Finset.card_biUnion_le
      _ ≤ ∑ _v ∈ vals, (2 ^ d) := Finset.sum_le_sum h_each
      _ = vals.card * (2 ^ d) := by
            rw [Finset.sum_const]
            simp
      _ ≤ 2 * (2 ^ d) := Nat.mul_le_mul_right (2 ^ d) h_vals_le2
      _ = 2 ^ (d + 1) := by rw [Nat.pow_succ, Nat.mul_comm]

/-- **Theorem 5 (`seven_member_binary_branching_requires_depth_three`)**:
    In any 7-member equivalence class `G` (`G.card = 7`) where every legal shorter probe
    admits at most `2` distinct answers across `G`, NO adaptive ternary decision tree of
    depth `d ≤ 2` can identify all `7` members! -/
theorem seven_member_binary_branching_requires_depth_three
    {Q M : Type} [DecidableEq M]
    (oracle : M → Q → Fin 3)
    (G : Finset M)
    (h_seven : G.card = 7)
    (h_binary : ∀ q : Q, (G.image (fun m => oracle m q)).card ≤ 2)
    {d : ℕ} (hd : d ≤ 2)
    (T : BoundedTernaryTree Q M d) :
    ¬ (∀ m ∈ G, T.eval (oracle m) = m) := by
  intro h_id
  have h_img_eq : G.image (fun m => T.eval (oracle m)) = G := by
    ext x
    simp only [Finset.mem_image]
    constructor
    · rintro ⟨m, hm, rfl⟩
      rw [h_id m hm]
      exact hm
    · intro hx
      exact ⟨x, hx, h_id x hx⟩
  have h_bound := binary_branching_tree_image_card_le_pow2 oracle G h_binary T
  rw [h_img_eq, h_seven] at h_bound
  have h_pow : 2 ^ d ≤ 4 := by
    have : 2 ^ d ≤ 2 ^ 2 := Nat.pow_le_pow_right (by decide) hd
    omega
  omega

end PhaseAD214QFiniteHorizonMinimization
