import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fin.Basic
import Mathlib.Data.List.Basic
import Mathlib.Logic.Equiv.Defs
import Mathlib.Logic.Function.Iterate
import Mathlib.Tactic

/-!
# Phase AD2.16-Q & AD2.17-Q — Commuting-Permutation Coordinate Change, Stabilization, and Stationary Width-W Folding / Exclusion Lemmas

Machine-checked Lean 4 formalization (`0` `sorry`, `0` custom `axiom`) created and frozen
prior to inspecting any `AD2.17-Q` implementation sources or result artifacts:

1. **AD2.16-Q Time-Dependent Commuting-Permutation Conjugacy:**
   - `commuting_perm_reference_letter_is_id`:
     If `V : S ≃ S` commutes with every `T · x` and `T s x₀ = V s`, then in the conjugated
     transition `J z x = V.symm (T z x)`, `x₀` acts as the exact identity (`J z x₀ = z`).
   - `commuting_perm_run_conjugacy` & `commuting_perm_fixed_horizon_equivalence`:
     For every word `w : List α` and start state `s₀`, `V^[w.length] (run J s₀ w) = run T s₀ w`,
     so at fixed horizon `L = w.length`, `(Y ∘ V^[L]) (run J s₀ w) = Y (run T s₀ w)`.
   - `commuting_perm_preserves_reachability_bijection` & `commuting_perm_preserves_suffix_equiv`:
     At every depth `t ≤ L`, `(V.symm)^[t]` maps step-`t` reachable states and exact-length
     `(L - t)` suffix-equivalence classes bijectively between `(T, Y)` and `(J, Y ∘ V^[L])`.

2. **AD2.16-Q Identity-Letter Monotone Stabilization Bound:**
   - `identity_letter_monotone_reachability`:
     An identity letter `e` (`∀ z, J z e = z`) makes exact-depth reachable sets monotonically
     nondecreasing (`ReachAt J s₀ t ⊆ ReachAt J s₀ (t + 1)`).
   - `identity_letter_persistent_distinction`:
     If `u, v` are separated by a suffix of length `m`, padding on the left with `e` separates
     `u, v` at every suffix length `M ≥ m`.
   - `identity_letter_stationary_quotient_attains_exact_step_r_width`:
     Once reachability stabilizes by step `r` and suffix distinguishability stabilizes by length
     `d`, for every horizon `L ≥ r + d` all stationary-quotient classes are simultaneously
     reachable at step `r` and pairwise distinguishable at exact remaining length `L - r`.

3. **AD2.17-Q Generic Full-Width Permutation, Equality-Signature, Output-Collision, and Two-Adjacent-Table Lemmas:**
   - `stationary_output_collision_impossibility` & `stationary_terminal_label_collision_impossibility`:
     Any stationary machine `(M, z₀, out)` computing `(T, s₀, Y)` at horizon `L` cannot merge
     two step-`t` reachable prefixes (`t ≤ L`) whose teacher states disagree on any suffix of
     length `L - t` (nor at `t = L` two reachable states with `Y u ≠ Y v`).
   - `exact_layer_embedding_injective` & `full_width_layer_embedding_bijective`:
     Any map `φ_t : Q_t → Fin W` from an exact-length minimal layer `Q_t` of width
     `Fintype.card Q_t = W` into a valid `W`-state stationary machine is injective, hence
     **bijective** (`Function.Bijective φ_t`).
   - `full_width_row_equality_pattern_preserved` & `full_width_step_incompatible_signature_excludes`:
     Across any full-width transition `δ_t : Q_t → α → Q_{t+1}` with `|Q_t| = |Q_{t+1}| = W`,
     the row letter-equality predicate `(δ_t q x₁ = δ_t q x₂)` and column image cardinalities
     match `(M z x₁ = M z x₂)` via `φ_t : Q_t ≃ Fin W`; hence any mismatch of full-width
     equality-pattern counts across two full-width layers refutes the existence of a `W`-state
     one-symbol stationary machine.
   - `two_adjacent_table_even_horizon_equivalence` & `even_list_has_pairList`:
     On an alternating period-2 system at even horizon `L = 2 * m`, composing adjacent layers
     `M_pair q (x₁, x₂) = δ_odd (δ_even q x₁) x₂` yields a stationary `(α × α)`-table on
     `Q_even` reproducing every even-length word identically.
-/

namespace PhaseAD216QAndAD217QCoordinateAndFoldingProofs

/-- Left-to-right deterministic transition execution over a word `w : List α`. -/
def run {S α : Type*} (T : S → α → S) (s : S) (w : List α) : S :=
  w.foldl T s

@[simp]
theorem run_nil {S α : Type*} (T : S → α → S) (s : S) :
    run T s [] = s := rfl

@[simp]
theorem run_cons {S α : Type*} (T : S → α → S) (s : S) (x : α) (w : List α) :
    run T s (x :: w) = run T (T s x) w := rfl

theorem run_append {S α : Type*} (T : S → α → S) (s : S) (w₁ w₂ : List α) :
    run T s (w₁ ++ w₂) = run T (run T s w₁) w₂ := by
  unfold run
  exact List.foldl_append

/-! ## Section 1: AD2.16-Q Commuting-Permutation Time-Dependent Conjugacy -/

/-- Conjugated transition `J z x = V⁻¹ (T z x)`. -/
def conjTrans {S α : Type*} (T : S → α → S) (V : S ≃ S) : S → α → S :=
  fun z x => V.symm (T z x)

/-- **Theorem 1a:** The commuting bijective reference letter `x₀` (`T s x₀ = V s`) becomes
the exact identity under `conjTrans T V`. -/
theorem commuting_perm_reference_letter_is_id
    {S α : Type*} (T : S → α → S) (V : S ≃ S) (x₀ : α)
    (h_ref : ∀ s, T s x₀ = V s) :
    ∀ z, conjTrans T V z x₀ = z := by
  intro z
  unfold conjTrans
  rw [h_ref z]
  exact V.symm_apply_apply z

/-- Helper: `V` commutes with `V^[n]`. -/
private theorem equiv_iterate_comm_apply {S : Type*} (V : S ≃ S) (n : ℕ) (z : S) :
    V (V^[n] z) = V^[n] (V z) := by
  exact (Function.Commute.iterate_self (⇑V) n z).symm

/-- Helper: `V` commutes with `T · x` implies `V^[n]` commutes with `T · x`. -/
private theorem iterate_comm_trans {S α : Type*} (T : S → α → S) (V : S ≃ S)
    (h_comm : ∀ s x, V (T s x) = T (V s) x) (n : ℕ) :
    ∀ s x, (⇑V)^[n] (T s x) = T ((⇑V)^[n] s) x := by
  induction n with
  | zero =>
    intro s x
    rfl
  | succ k ih =>
    intro s x
    rw [Function.iterate_succ_apply' (⇑V) k (T s x), ih s x, h_comm ((⇑V)^[k] s) x,
        ← Function.iterate_succ_apply' (⇑V) k s]

/-- **Theorem 1b (Time-Dependent Run Conjugacy):**
If `V` commutes with `T · x` for all `x`, then for any word `w` and start `z`,
`V^[w.length] (run (conjTrans T V) z w) = run T (V^[0] z) w = run T z w`, and more generally
`V^[k + w.length] (run (conjTrans T V) z w) = run T (V^[k] z) w`. -/
theorem commuting_perm_run_conjugacy_aux
    {S α : Type*} (T : S → α → S) (V : S ≃ S)
    (h_comm : ∀ s x, V (T s x) = T (V s) x) :
    ∀ (w : List α) (k : ℕ) (z : S),
      (⇑V)^[k + w.length] (run (conjTrans T V) z w) = run T ((⇑V)^[k] z) w := by
  intro w
  induction w with
  | nil =>
    intro k z
    simp
  | cons x xs ih =>
    intro k z
    simp only [List.length_cons, run_cons]
    have hlen : k + (xs.length + 1) = (k + 1) + xs.length := by omega
    rw [hlen, ih (k + 1) (conjTrans T V z x)]
    congr 1
    rw [Function.iterate_succ_apply]
    unfold conjTrans
    rw [V.apply_symm_apply]
    exact iterate_comm_trans T V h_comm k z x

theorem commuting_perm_run_conjugacy
    {S α : Type*} (T : S → α → S) (V : S ≃ S)
    (h_comm : ∀ s x, V (T s x) = T (V s) x)
    (s₀ : S) (w : List α) :
    (⇑V)^[w.length] (run (conjTrans T V) s₀ w) = run T s₀ w := by
  have h := commuting_perm_run_conjugacy_aux T V h_comm w 0 s₀
  simpa using h

/-- **Theorem 1c (Fixed-Horizon Readout Equivalence):**
With fixed horizon `L` and readout `Y_new z = Y (V^[L] z)`, `(conjTrans T V, Y_new)` produces
the exact same answer as `(T, Y)` on every length-`L` input word `w`. -/
theorem commuting_perm_fixed_horizon_equivalence
    {S α O : Type*} (T : S → α → S) (Y : S → O) (V : S ≃ S)
    (h_comm : ∀ s x, V (T s x) = T (V s) x)
    (L : ℕ) (s₀ : S) (w : List α) (hw : w.length = L) :
    Y ((⇑V)^[L] (run (conjTrans T V) s₀ w)) = Y (run T s₀ w) := by
  rw [← hw, commuting_perm_run_conjugacy T V h_comm s₀ w]

/-- Exact-depth reachable set `ReachAt T s₀ t`. -/
def ReachAt {S α : Type*} (T : S → α → S) (s₀ : S) (t : ℕ) : Set S :=
  { s | ∃ w : List α, w.length = t ∧ run T s₀ w = s }

/-- Exact-length suffix equivalence `SuffixEquivLen T Y m u v`. -/
def SuffixEquivLen {S α O : Type*} (T : S → α → S) (Y : S → O) (m : ℕ) (u v : S) : Prop :=
  ∀ w : List α, w.length = m → Y (run T u w) = Y (run T v w)

/-- **Theorem 1d (Layerwise Bijection Preserves Exact Reachability and Suffix Equivalence):** -/
theorem commuting_perm_preserves_reachability_and_suffix_equiv
    {S α O : Type*} (T : S → α → S) (Y : S → O) (V : S ≃ S)
    (h_comm : ∀ s x, V (T s x) = T (V s) x)
    (L t : ℕ) (ht : t ≤ L) (s₀ : S) :
    (∀ z, z ∈ ReachAt (conjTrans T V) s₀ t ↔ (⇑V)^[t] z ∈ ReachAt T s₀ t) ∧
    (∀ z₁ z₂,
      SuffixEquivLen (conjTrans T V) (fun z => Y ((⇑V)^[L] z)) (L - t) z₁ z₂ ↔
      SuffixEquivLen T Y (L - t) ((⇑V)^[t] z₁) ((⇑V)^[t] z₂)) := by
  have h_inj : Function.Injective ((⇑V)^[t]) := V.injective.iterate t
  refine ⟨?_, ?_⟩
  · intro z
    constructor
    · rintro ⟨w, hwlen, hwrun⟩
      refine ⟨w, hwlen, ?_⟩
      rw [← hwrun, ← hwlen]
      exact (commuting_perm_run_conjugacy T V h_comm s₀ w).symm
    · rintro ⟨w, hwlen, hwrun⟩
      refine ⟨w, hwlen, ?_⟩
      apply h_inj
      rw [← hwrun, ← hwlen]
      exact commuting_perm_run_conjugacy T V h_comm s₀ w
  · intro z₁ z₂
    have hsum : t + (L - t) = L := Nat.add_sub_of_le ht
    constructor
    · intro h_eq w hw
      have h1 := commuting_perm_run_conjugacy_aux T V h_comm w t z₁
      have h2 := commuting_perm_run_conjugacy_aux T V h_comm w t z₂
      rw [hw, hsum] at h1 h2
      rw [← h1, ← h2]
      exact h_eq w hw
    · intro h_eq w hw
      have h1 := commuting_perm_run_conjugacy_aux T V h_comm w t z₁
      have h2 := commuting_perm_run_conjugacy_aux T V h_comm w t z₂
      rw [hw, hsum] at h1 h2
      dsimp
      rw [h1, h2]
      exact h_eq w hw

/-! ## Section 2: AD2.16-Q Identity-Letter Monotone Stabilization Bound -/

/-- **Theorem 2a (Monotone Reachability under an Identity Letter):** -/
theorem identity_letter_monotone_reachability
    {S α : Type*} (J : S → α → S) (e : α) (h_id : ∀ z, J z e = z)
    (s₀ : S) (t : ℕ) :
    ReachAt J s₀ t ⊆ ReachAt J s₀ (t + 1) := by
  rintro s ⟨w, hwlen, hwrun⟩
  refine ⟨w ++ [e], ?_, ?_⟩
  · simp [hwlen]
  · rw [run_append, hwrun, run_cons, h_id, run_nil]

theorem identity_letter_reachability_le
    {S α : Type*} (J : S → α → S) (e : α) (h_id : ∀ z, J z e = z)
    (s₀ : S) {t₁ t₂ : ℕ} (hle : t₁ ≤ t₂) :
    ReachAt J s₀ t₁ ⊆ ReachAt J s₀ t₂ := by
  induction hle with
  | refl => exact Set.Subset.rfl
  | @step m _ ih => exact Set.Subset.trans ih (identity_letter_monotone_reachability J e h_id s₀ m)

/-- **Theorem 2b (Persistent Exact-Length Distinguishability under Identity Padding):**
If `u, v` disagree on some suffix of length `m`, then for every `M ≥ m` they disagree on a suffix
of exact length `M` (obtained by prepending `M - m` copies of `e`). -/
theorem identity_letter_persistent_distinction
    {S α O : Type*} (J : S → α → S) (Y : S → O) (e : α) (h_id : ∀ z, J z e = z)
    {m M : ℕ} (hle : m ≤ M) {u v : S}
    (h_sep : ¬ SuffixEquivLen J Y m u v) :
    ¬ SuffixEquivLen J Y M u v := by
  have h_rep : ∀ (k : ℕ) (z : S), run J z (List.replicate k e) = z := by
    intro k
    induction k with
    | zero => intro z; rfl
    | succ k ih =>
      intro z
      simp [List.replicate_succ, h_id z, ih z]
  intro h_eq_M
  apply h_sep
  intro w hw
  have h_pad := h_eq_M (List.replicate (M - m) e ++ w) (by simp [hw, Nat.sub_add_cancel hle])
  rw [run_append, run_append, h_rep, h_rep] at h_pad
  exact h_pad

/-- All-length (stationary) Nerode equivalence: agreement on suffixes of every length. -/
def StationaryEquiv {S α O : Type*} (J : S → α → S) (Y : S → O) (u v : S) : Prop :=
  ∀ m : ℕ, SuffixEquivLen J Y m u v

/-- **Theorem 2c (Identity-Letter Stabilization Bound `L ≥ r + d`):**
If all states reachable at any time are already reachable at step `r`, and any pair of states
distinguishable at *some* suffix length is distinguishable at some suffix length `≤ d`, then for
every horizon `L ≥ r + d`, at step `t = r` (`L - r ≥ d`):
1. `ReachAt J s₀ r` contains every reachable state of the machine; and
2. exact-length `(L - r)` suffix equivalence coincides identically with full stationary equivalence! -/
theorem identity_letter_stationary_quotient_attains_exact_step_r_width
    {S α O : Type*} (J : S → α → S) (Y : S → O) (e : α) (h_id : ∀ z, J z e = z)
    (s₀ : S) (r d L : ℕ)
    (h_reach_stab : ∀ t s, s ∈ ReachAt J s₀ t → s ∈ ReachAt J s₀ r)
    (h_dist_stab : ∀ u v, (¬ StationaryEquiv J Y u v) → ∃ m ≤ d, ¬ SuffixEquivLen J Y m u v)
    (hL : r + d ≤ L) :
    (∀ t, ReachAt J s₀ t ⊆ ReachAt J s₀ r) ∧
    (∀ u v, SuffixEquivLen J Y (L - r) u v ↔ StationaryEquiv J Y u v) := by
  refine ⟨fun t s hs => h_reach_stab t s hs, ?_⟩
  intro u v
  constructor
  · intro h_len
    by_contra h_not_stat
    obtain ⟨m, hmd, h_sep_m⟩ := h_dist_stab u v h_not_stat
    have hm_le : m ≤ L - r := by omega
    exact identity_letter_persistent_distinction J Y e h_id hm_le h_sep_m h_len
  · intro h_stat
    exact h_stat (L - r)

/-! ## Section 3: AD2.17-Q Full-Width Bijection, Equality Signatures, Output Collisions & Two-Adjacent-Table Folding -/

/-- **Theorem 3a (Stationary Output-Collision Impossibility Lemma):**
If `(M, z₀, out)` computes the exact same length-`L` function as `(T, s₀, Y)`, then NO two
depth-`t` prefixes `w₁, w₂` (`t ≤ L`) landing on the same stationary state `run M z₀ w₁ = run M z₀ w₂`
can reach teacher states that disagree on ANY suffix of length `L - t`. -/
theorem stationary_output_collision_impossibility
    {S Z α O : Type*}
    (T : S → α → S) (s₀ : S) (Y : S → O)
    (M : Z → α → Z) (z₀ : Z) (out : Z → O)
    (L t : ℕ) (ht : t ≤ L)
    (h_correct : ∀ w : List α, w.length = L → out (run M z₀ w) = Y (run T s₀ w))
    (w₁ w₂ : List α) (hw₁ : w₁.length = t) (hw₂ : w₂.length = t)
    (h_merge : run M z₀ w₁ = run M z₀ w₂) :
    SuffixEquivLen T Y (L - t) (run T s₀ w₁) (run T s₀ w₂) := by
  intro suf hsuf
  have hlen₁ : (w₁ ++ suf).length = L := by simp [hw₁, hsuf, Nat.add_sub_of_le ht]
  have hlen₂ : (w₂ ++ suf).length = L := by simp [hw₂, hsuf, Nat.add_sub_of_le ht]
  rw [← run_append, ← run_append, ← h_correct (w₁ ++ suf) hlen₁, ← h_correct (w₂ ++ suf) hlen₂]
  rw [run_append, run_append, h_merge]

/-- Special case at terminal horizon `t = L`: merging two length-`L` prefixes with distinct labels
is impossible. -/
theorem stationary_terminal_label_collision_impossibility
    {S Z α O : Type*}
    (T : S → α → S) (s₀ : S) (Y : S → O)
    (M : Z → α → Z) (z₀ : Z) (out : Z → O)
    (L : ℕ)
    (h_correct : ∀ w : List α, w.length = L → out (run M z₀ w) = Y (run T s₀ w))
    (w₁ w₂ : List α) (hw₁ : w₁.length = L) (hw₂ : w₂.length = L)
    (h_diff : Y (run T s₀ w₁) ≠ Y (run T s₀ w₂)) :
    run M z₀ w₁ ≠ run M z₀ w₂ := by
  intro h_eq
  apply h_diff
  rw [← h_correct w₁ hw₁, ← h_correct w₂ hw₂, h_eq]

/-- **Theorem 3b (Exact-Layer Embedding Injectivity & Full-Width Bijection):**
Suppose `Q_t` is the exact minimal layer at step `t ≤ L`: every `q : Q_t` has a representative
prefix `rep q` of length `t`, distinct `q₁ ≠ q₂` are separated by some suffix of length `L - t`,
and `φ_t q = run M z₀ (rep q)` maps `Q_t` into `Fin W`.
1. `φ_t` is always injective (hence `Fintype.card Q_t ≤ W`, establishing the position-aware lower bound).
2. Whenever `Fintype.card Q_t = W`, `φ_t` is **bijective**! -/
theorem exact_layer_embedding_injective
    {S Q α O : Type*}
    (T : S → α → S) (s₀ : S) (Y : S → O)
    {W : ℕ} (M : Fin W → α → Fin W) (z₀ : Fin W) (out : Fin W → O)
    (L t : ℕ) (ht : t ≤ L)
    (h_correct : ∀ w : List α, w.length = L → out (run M z₀ w) = Y (run T s₀ w))
    (rep : Q → List α)
    (h_rep_len : ∀ q, (rep q).length = t)
    (h_min : ∀ q₁ q₂, q₁ ≠ q₂ → ¬ SuffixEquivLen T Y (L - t) (run T s₀ (rep q₁)) (run T s₀ (rep q₂))) :
    Function.Injective (fun q => run M z₀ (rep q)) := by
  intro q₁ q₂ h_eq
  by_contra h_neq
  exact h_min q₁ q₂ h_neq
    (stationary_output_collision_impossibility T s₀ Y M z₀ out L t ht h_correct
      (rep q₁) (rep q₂) (h_rep_len q₁) (h_rep_len q₂) h_eq)

theorem full_width_layer_embedding_bijective
    {Q : Type*} [Fintype Q]
    {W : ℕ} (φ : Q → Fin W)
    (h_inj : Function.Injective φ)
    (h_card : Fintype.card Q = W) :
    Function.Bijective φ := by
  rw [Fintype.bijective_iff_injective_and_card]
  exact ⟨h_inj, by simp [h_card]⟩

/-- **Theorem 3c (Full-Width Step Row-Equality & Fiber-Signature Invariance):**
If `φ_t : Q_t ≃ Fin W` and `φ_{t+1} : Q_{t+1} ≃ Fin W` intertwine `δ_t : Q_t → α → Q_{t+1}` with
`M : Fin W → α → Fin W` (`∀ q x, M (φ_t q) x = φ_{t+1} (δ_t q x)`), then:
1. For every state `q : Q_t` and pair of symbols `x₁, x₂ : α`,
   `δ_t q x₁ = δ_t q x₂ ↔ M (φ_t q) x₁ = M (φ_t q) x₂`.
2. Consequently, the exact count of rows satisfying any boolean predicate `P` on the letter-equality
   relation `(fun x₁ x₂ => row x₁ = row x₂)` is identical between `δ_t` and `M`!
3. Therefore, if two full-width layers `δ_t` and `δ_{t'}` have different counts for some row-equality
   predicate `P`, NO width-`W` stationary machine `M` can intertwine both! -/
theorem full_width_row_equality_pattern_preserved
    {Q₁ Q₂ α : Type*} {W : ℕ}
    (δ : Q₁ → α → Q₂) (M : Fin W → α → Fin W)
    (φ₁ : Q₁ ≃ Fin W) (φ₂ : Q₂ ≃ Fin W)
    (h_comm : ∀ q x, M (φ₁ q) x = φ₂ (δ q x)) :
    ∀ (q : Q₁) (x₁ x₂ : α), δ q x₁ = δ q x₂ ↔ M (φ₁ q) x₁ = M (φ₁ q) x₂ := by
  intro q x₁ x₂
  rw [h_comm q x₁, h_comm q x₂]
  exact (φ₂.injective.eq_iff).symm

theorem full_width_row_signature_count_invariant
    {Q₁ Q₂ α : Type*} [Fintype Q₁] {W : ℕ}
    (δ : Q₁ → α → Q₂) (M : Fin W → α → Fin W)
    (φ₁ : Q₁ ≃ Fin W) (φ₂ : Q₂ ≃ Fin W)
    (h_comm : ∀ q x, M (φ₁ q) x = φ₂ (δ q x))
    (P : (α → α → Prop) → Prop) [DecidablePred P]
    [∀ q, Decidable (P (fun x₁ x₂ => δ q x₁ = δ q x₂))]
    [∀ z, Decidable (P (fun x₁ x₂ => M z x₁ = M z x₂))] :
    Finset.card (Finset.univ.filter (fun q : Q₁ => P (fun x₁ x₂ => δ q x₁ = δ q x₂))) =
    Finset.card (Finset.univ.filter (fun z : Fin W => P (fun x₁ x₂ => M z x₁ = M z x₂))) := by
  apply Finset.card_bij (fun q _ => φ₁ q)
  · intro q hq
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢
    have hrel : (fun x₁ x₂ => M (φ₁ q) x₁ = M (φ₁ q) x₂) = (fun x₁ x₂ => δ q x₁ = δ q x₂) := by
      funext x₁ x₂
      exact propext (full_width_row_equality_pattern_preserved δ M φ₁ φ₂ h_comm q x₁ x₂).symm
    rw [hrel]
    exact hq
  · intro a₁ _ a₂ _ h
    exact φ₁.injective h
  · intro z hz
    refine ⟨φ₁.symm z, ?_, φ₁.apply_symm_apply z⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hz ⊢
    have hrel : (fun x₁ x₂ => δ (φ₁.symm z) x₁ = δ (φ₁.symm z) x₂) = (fun x₁ x₂ => M z x₁ = M z x₂) := by
      funext x₁ x₂
      have hp := full_width_row_equality_pattern_preserved δ M φ₁ φ₂ h_comm (φ₁.symm z) x₁ x₂
      rw [φ₁.apply_symm_apply z] at hp
      exact propext hp
    rw [hrel]
    exact hz

theorem full_width_step_incompatible_signature_excludes
    {Q₁ Q₂ Q₃ Q₄ α : Type*} [Fintype Q₁] [Fintype Q₃] {W : ℕ}
    (δ_a : Q₁ → α → Q₂) (δ_b : Q₃ → α → Q₄)
    (P : (α → α → Prop) → Prop) [DecidablePred P]
    [∀ q, Decidable (P (fun x₁ x₂ => δ_a q x₁ = δ_a q x₂))]
    [∀ q, Decidable (P (fun x₁ x₂ => δ_b q x₁ = δ_b q x₂))]
    (h_mismatch :
      Finset.card (Finset.univ.filter (fun q : Q₁ => P (fun x₁ x₂ => δ_a q x₁ = δ_a q x₂))) ≠
      Finset.card (Finset.univ.filter (fun q : Q₃ => P (fun x₁ x₂ => δ_b q x₁ = δ_b q x₂)))) :
    ¬ ∃ (M : Fin W → α → Fin W) (_ : ∀ z, Decidable (P (fun x₁ x₂ => M z x₁ = M z x₂)))
        (φ₁ : Q₁ ≃ Fin W) (φ₂ : Q₂ ≃ Fin W) (ψ₁ : Q₃ ≃ Fin W) (ψ₂ : Q₄ ≃ Fin W),
        (∀ q x, M (φ₁ q) x = φ₂ (δ_a q x)) ∧
        (∀ q x, M (ψ₁ q) x = ψ₂ (δ_b q x)) := by
  rintro ⟨M, instM, φ₁, φ₂, ψ₁, ψ₂, ha, hb⟩
  have ca := @full_width_row_signature_count_invariant Q₁ Q₂ α _ W δ_a M φ₁ φ₂ ha P _ _ instM
  have cb := @full_width_row_signature_count_invariant Q₃ Q₄ α _ W δ_b M ψ₁ ψ₂ hb P _ _ instM
  exact h_mismatch (ca.trans cb.symm)

/-! ## Section 4: AD2.17-Q Two-Adjacent-Table (`α × α`) Paired Stationary Folding Lemma -/

/-- Expand a list of symbol pairs `(x₁, x₂)` into the flat even-length symbol stream. -/
def pairList {α : Type*} : List (α × α) → List α
  | [] => []
  | (a, b) :: rest => a :: b :: pairList rest

@[simp]
theorem pairList_length {α : Type*} (ps : List (α × α)) :
    (pairList ps).length = 2 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    simp [pairList, ih]
    omega

/-- Alternating period-2 execution over `Sum Qe Qo` (even phase `Sum.inl q`, odd phase `Sum.inr q'`). -/
def runAlt {Qe Qo α O : Type*} (δe : Qe → α → Qo) (δo : Qo → α → Qe)
    (outE : Qe → O) (outO : Qo → O) : Sum Qe Qo → List α → O
  | Sum.inl q, [] => outE q
  | Sum.inr q, [] => outO q
  | Sum.inl q, x :: xs => runAlt δe δo outE outO (Sum.inr (δe q x)) xs
  | Sum.inr q, x :: xs => runAlt δe δo outE outO (Sum.inl (δo q x)) xs

def runAltEven {Qe Qo α O : Type*} (δe : Qe → α → Qo) (δo : Qo → α → Qe)
    (outE : Qe → O) (outO : Qo → O) (q : Qe) (w : List α) : O :=
  runAlt δe δo outE outO (Sum.inl q) w

/-- Composed two-symbol stationary transition `M_pair q (x₁, x₂) = δ_odd (δ_even q x₁) x₂`. -/
def pairedStep {Qe Qo α : Type*} (δe : Qe → α → Qo) (δo : Qo → α → Qe) :
    Qe → (α × α) → Qe :=
  fun q p => δo (δe q p.1) p.2

/-- **Theorem 4a (Two-Adjacent-Table Stationary Equivalence on Every Paired Word):**
Executing the alternating period-2 system `(δe, δo)` on `pairList ps` produces the exact same
output as executing the single stationary `(α × α)`-table `pairedStep δe δo` on `ps`. -/
theorem two_adjacent_table_even_horizon_equivalence
    {Qe Qo α O : Type*} (δe : Qe → α → Qo) (δo : Qo → α → Qe)
    (outE : Qe → O) (outO : Qo → O) :
    ∀ (ps : List (α × α)) (q : Qe),
      runAltEven δe δo outE outO q (pairList ps) = outE (run (pairedStep δe δo) q ps) := by
  intro ps
  induction ps with
  | nil =>
    intro q
    rfl
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    intro q
    unfold runAltEven at ih ⊢
    simp only [pairList, runAlt, run_cons, pairedStep]
    exact ih (δo (δe q a) b)

/-- **Theorem 4b (Every Even-Length Word Decomposes into Adjacent Symbol Pairs):** -/
theorem even_list_has_pairList {α : Type*} :
    ∀ (n : ℕ) (w : List α), w.length = 2 * n → ∃ ps : List (α × α), pairList ps = w := by
  intro n
  induction n with
  | zero =>
    intro w hw
    cases w with
    | nil => exact ⟨[], rfl⟩
    | cons _ _ => simp at hw
  | succ k ih =>
    intro w hw
    cases w with
    | nil => simp at hw
    | cons a w₁ =>
      cases w₁ with
      | nil =>
        simp at hw
        omega
      | cons b rest =>
        have hrest : rest.length = 2 * k := by
          simp at hw
          omega
        obtain ⟨ps, hps⟩ := ih rest hrest
        exact ⟨(a, b) :: ps, by simp [pairList, hps]⟩

end PhaseAD216QAndAD217QCoordinateAndFoldingProofs
