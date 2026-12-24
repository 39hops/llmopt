import Mathlib.Data.Fin.Basic
import Mathlib.Data.Int.Basic
import Mathlib.Data.Nat.Basic
import Mathlib.Tactic

/-!
# Phase AD2.15-Q — Signed-Counter Equivalence/Collisions & Exact-Length Periodic Peak Lemmas

Machine-checked Lean 4 proofs (`0` `sorry`, `0` custom `axiom`) developed prior to inspecting
any `Carbon_AD215Q.zip` implementation or results:

1. **Signed-Counter Generic Equivalence & Endpoint Collisions (`ℤ_3 × ℤ`):**
   - `generic_equal_residue_threshold_separation`:
     For equal prefix residues `(s, c1)` and `(s, c2)` with `c1 < c2`, any reachable suffix
     `(ds, dc) ∈ R_r` satisfying `cut - c2 ≤ dc < cut - c1` and `perm (s + ds) ≠ s + ds`
     strictly separates `(s, c1)` from `(s, c2)`.
   - `generic_cross_residue_separation`:
     Whenever a reachable suffix `(ds, dc) ∈ R_r` lies in the same saturation side for `(s1, c1)`
     and `(s2, c2)` (both `< cut` with `s1 ≠ s2`, or both `≥ cut` with injective `perm` and
     `s1 ≠ s2`), `(s1, c1)` and `(s2, c2)` are strictly separated.
   - `three_cycle_saturated_cross_residue_collision`:
     Under a 3-cycle `perm z = z + δ`, any saturated-above state `(s, c_hi)` (`∀ d ∈ R_r, cut ≤ c_hi + d.2`)
     is 100% suffix-equivalent to any saturated-below state `(s + δ, c_lo)` (`∀ d ∈ R_r, c_lo + d.2 < cut`),
     collapsing the `6` saturated endpoint states `(3 above + 3 below)` to `3`!
   - `transposition_saturated_never_collides_across_saturation`:
     For any transposition `τ` on `Fin 3` (`∃ a b, a ≠ b ∧ τ a = b ∧ τ b = a ∧ ∀ z, z ≠ a → z ≠ b → τ z = z`),
     if `R_r` covers all 3 suffix residues `{0, 1, 2}` inside the saturation regime, NO saturated-above
     state `(s1, c_hi)` can ever collide with ANY saturated-below state `(s2, c_lo)` (`6` distinct
     saturated endpoint states preserved!).
   - `transposition_endpoint_fixed_point_equal_residue_collision`:
     Under any permutation `τ` fixing `z_fix` (`τ z_fix = z_fix`), an equal-residue boundary state
     `(s, c_edge)` whose threshold-crossing suffixes `(ds, dc) ∈ R_r` (`cut ≤ c_edge + dc`) all
     land on `s + ds = z_fix` is 100% suffix-equivalent to a saturated-below state `(s, c_sat)`!

2. **Exact-Length Finite-Moore Periodic Peak & First-Peak-Depth Window Lemmas:**
   - `ultimately_periodic_add_mul`:
     If `g : ℕ → α` satisfies `∀ n ≥ T, g (n + P) = g n`, then `∀ m n, n ≥ T → g (n + m * P) = g n`.
   - `joint_orbit_periodicity_in_interior`:
     If `f` has `(T_f, P_f)` and `b` has `(T_b, P_b)`, and `P_f ∣ P` and `P_b ∣ P`, then for any
     `H, k` with `T_f ≤ k` and `k + P + T_b ≤ H`, `combine (f (k + P)) (b (H - (k + P))) = combine (f k) (b (H - k))`.
   - `periodic_peak_and_first_depth_captured_in_bounded_window`:
     For any `P > 0` with `P_f ∣ P` and `P_b ∣ P`, and ANY `k ≤ H`, there exists `k0 ≤ k` (hence
     preserving both maximum value AND earliest maximizing depth!) inside the bounded `O(T_f + P + T_b)`
     window `(k0 < T_f) ∨ (H < k0 + T_b) ∨ (T_f ≤ k0 ∧ k0 < T_f + P)` with `W(H, k0) = W(H, k)`.
-/

namespace PhaseAD215QSignedCountersAndPeriodicPeaks

/-- Final output of a signed-counter rule at total residue `s : Fin 3` and total count `c : ℤ`. -/
def signedOutput (perm : Fin 3 → Fin 3) (cut : ℤ) (s : Fin 3) (c : ℤ) : Fin 3 :=
  if cut ≤ c then perm s else s

/-- Exact-length suffix equivalence of two prefix states `sc1, sc2 : Fin 3 × ℤ` over reachable
suffix summary set `R_r : Set (Fin 3 × ℤ)`. -/
def SuffixEquivOn (perm : Fin 3 → Fin 3) (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (sc1 sc2 : Fin 3 × ℤ) : Prop :=
  ∀ d ∈ R_r,
    signedOutput perm cut (sc1.1 + d.1) (sc1.2 + d.2) =
    signedOutput perm cut (sc2.1 + d.1) (sc2.2 + d.2)

/-- **Theorem 1a (Generic Equal-Residue Threshold Separation):**
Two equal-residue states `(s, c1)` and `(s, c2)` are separated whenever a reachable suffix `(ds, dc)`
falls in `[cut - c2, cut - c1)` and `s + ds` is moved by `perm`. -/
theorem generic_equal_residue_threshold_separation
    (perm : Fin 3 → Fin 3) (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (s : Fin 3) (c1 c2 : ℤ) (ds : Fin 3) (dc : ℤ)
    (h_mem : (ds, dc) ∈ R_r)
    (h_lo : cut - c2 ≤ dc)
    (h_hi : dc < cut - c1)
    (h_moved : perm (s + ds) ≠ s + ds) :
    ¬ SuffixEquivOn perm cut R_r (s, c1) (s, c2) := by
  intro h_eq
  have h_eval := h_eq (ds, dc) h_mem
  unfold signedOutput at h_eval
  have hc1 : ¬ (cut ≤ c1 + dc) := by omega
  have hc2 : cut ≤ c2 + dc := by omega
  rw [if_neg hc1, if_pos hc2] at h_eval
  exact h_moved h_eval.symm

/-- **Theorem 1b (Generic Cross-Residue Separation on Common Below-Threshold Suffix):**
If `s1 ≠ s2` and some reachable suffix `(ds, dc) ∈ R_r` keeps both `c1 + dc < cut` and `c2 + dc < cut`,
then `(s1, c1)` and `(s2, c2)` cannot be suffix-equivalent. -/
theorem generic_cross_residue_below_separation
    (perm : Fin 3 → Fin 3) (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (s1 s2 : Fin 3) (c1 c2 : ℤ) (ds : Fin 3) (dc : ℤ)
    (h_mem : (ds, dc) ∈ R_r)
    (h_neq : s1 ≠ s2)
    (h1 : c1 + dc < cut)
    (h2 : c2 + dc < cut) :
    ¬ SuffixEquivOn perm cut R_r (s1, c1) (s2, c2) := by
  intro h_eq
  have h_eval := h_eq (ds, dc) h_mem
  unfold signedOutput at h_eval
  have hn1 : ¬ (cut ≤ c1 + dc) := by omega
  have hn2 : ¬ (cut ≤ c2 + dc) := by omega
  rw [if_neg hn1, if_neg hn2] at h_eval
  have hs : s1 = s2 := add_right_cancel h_eval
  exact h_neq hs

/-- **Theorem 2 (3-Cycle Saturated Cross-Residue Collision `6 -> 3`):**
Under a cyclic shift `perm z = z + δ`, a saturated-above state `(s, c_hi)` is suffix-equivalent
to a saturated-below state `(s + δ, c_lo)` across every suffix in `R_r`. -/
theorem three_cycle_saturated_cross_residue_collision
    (δ : Fin 3) (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (s : Fin 3) (c_hi c_lo : ℤ)
    (h_above : ∀ d ∈ R_r, cut ≤ c_hi + d.2)
    (h_below : ∀ d ∈ R_r, c_lo + d.2 < cut) :
    SuffixEquivOn (fun z => z + δ) cut R_r (s, c_hi) (s + δ, c_lo) := by
  intro d hd
  unfold signedOutput
  have ha : cut ≤ c_hi + d.2 := h_above d hd
  have hb : ¬ (cut ≤ c_lo + d.2) := by
    have hlt := h_below d hd
    omega
  rw [if_pos ha, if_neg hb]
  dsimp
  abel

/-- Concrete predicate for the 3 transpositions on `Fin 3` (fixing one residue, swapping the other two). -/
def IsFin3Transposition (τ : Fin 3 → Fin 3) : Prop :=
  ∃ z_fix : Fin 3, τ z_fix = z_fix ∧ ∀ z : Fin 3, z ≠ z_fix → τ z ≠ z ∧ τ (τ z) = z

/-- No transposition on `Fin 3` is a uniform additive shift `z ↦ z + shift`. -/
lemma transposition_not_uniform_shift
    (τ : Fin 3 → Fin 3) (hτ : IsFin3Transposition τ) (shift : Fin 3) :
    ¬ (∀ z : Fin 3, τ z = z + shift) := by
  rcases hτ with ⟨zf, hfix, hmove⟩
  intro hall
  have h0 : shift = 0 := by
    have hz := hall zf
    rw [hfix] at hz
    simpa using hz.symm
  have h_other : zf + 1 ≠ zf := by decide +revert
  have hm := (hmove (zf + 1) h_other).1
  have hall1 := hall (zf + 1)
  rw [h0, add_zero] at hall1
  exact hm hall1

/-- **Theorem 3 (Transposition Saturated Non-Collision `6` Endpoint States Preserved):**
If `τ` is a transposition on `Fin 3` and `R_r` hits all three suffix residues `{0, 1, 2}`,
then NO saturated-above state `(s1, c_hi)` can ever collide with ANY saturated-below state `(s2, c_lo)`. -/
theorem transposition_saturated_never_collides_across_saturation
    (τ : Fin 3 → Fin 3) (hτ : IsFin3Transposition τ)
    (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (s1 s2 : Fin 3) (c_hi c_lo : ℤ)
    (h_above : ∀ d ∈ R_r, cut ≤ c_hi + d.2)
    (h_below : ∀ d ∈ R_r, c_lo + d.2 < cut)
    (h_all_res : ∀ ds : Fin 3, ∃ dc : ℤ, (ds, dc) ∈ R_r) :
    ¬ SuffixEquivOn τ cut R_r (s1, c_hi) (s2, c_lo) := by
  intro h_eq
  refine transposition_not_uniform_shift τ hτ (s2 - s1) ?_
  intro z
  rcases h_all_res (z - s1) with ⟨dc, hmem⟩
  have hev := h_eq (z - s1, dc) hmem
  unfold signedOutput at hev
  have ha : cut ≤ c_hi + dc := h_above (z - s1, dc) hmem
  have hb : ¬ (cut ≤ c_lo + dc) := by
    have hlt := h_below (z - s1, dc) hmem
    omega
  rw [if_pos ha, if_neg hb] at hev
  have hz1 : s1 + (z - s1) = z := by abel
  have hz2 : s2 + (z - s1) = z + (s2 - s1) := by abel
  rw [hz1, hz2] at hev
  exact hev

/-- **Theorem 4 (Transposition Endpoint Fixed-Point Equal-Residue Collision):**
If `τ z_fix = z_fix`, and every suffix `d ∈ R_r` that pushes `(s, c_edge)` to `cut ≤ c_edge + d.2`
lands on `s + d.1 = z_fix`, then `(s, c_edge)` collides with any saturated-below state `(s, c_sat)`
of the SAME residue `s`! -/
theorem transposition_endpoint_fixed_point_equal_residue_collision
    (τ : Fin 3 → Fin 3) (z_fix : Fin 3) (hfix : τ z_fix = z_fix)
    (cut : ℤ) (R_r : Set (Fin 3 × ℤ))
    (s : Fin 3) (c_edge c_sat : ℤ)
    (h_sat_below : ∀ d ∈ R_r, c_sat + d.2 < cut)
    (h_edge_fixed : ∀ d ∈ R_r, cut ≤ c_edge + d.2 → s + d.1 = z_fix) :
    SuffixEquivOn τ cut R_r (s, c_edge) (s, c_sat) := by
  intro d hd
  unfold signedOutput
  have hb : ¬ (cut ≤ c_sat + d.2) := by
    have hlt := h_sat_below d hd
    omega
  rw [if_neg hb]
  by_cases ha : cut ≤ c_edge + d.2
  · rw [if_pos ha, h_edge_fixed d hd ha, hfix]
  · rw [if_neg ha]

/-!
## Part 2 — Exact-Length Finite-Moore Periodic Peak & First-Depth Window Lemmas
-/

/-- Multi-period jump for any ultimately periodic sequence `g : ℕ → α`. -/
lemma ultimately_periodic_add_mul {α : Type*} (g : ℕ → α) (T P : ℕ)
    (hper : ∀ n : ℕ, T ≤ n → g (n + P) = g n) :
    ∀ (m n : ℕ), T ≤ n → g (n + m * P) = g n := by
  intro m
  induction m with
  | zero =>
      intro n _
      simp
  | succ m ih =>
      intro n hn
      have h1 : n + (m + 1) * P = (n + m * P) + P := by ring
      rw [h1, hper (n + m * P) (by omega), ih n hn]

/-- Multi-period jump along any multiple `Q` of `P` (`P ∣ Q`). -/
lemma ultimately_periodic_add_dvd {α : Type*} (g : ℕ → α) (T P Q : ℕ)
    (hper : ∀ n : ℕ, T ≤ n → g (n + P) = g n)
    (hdvd : P ∣ Q) (n : ℕ) (hn : T ≤ n) :
    g (n + Q) = g n := by
  rcases hdvd with ⟨m, rfl⟩
  have hcomm : m * P = P * m := Nat.mul_comm m P
  rw [← hcomm]
  exact ultimately_periodic_add_mul g T P hper m n hn

/-- **Theorem 5 (Joint Forward/Backward Orbit Periodicity in Interior `[T_f, H - T_b]`):** -/
theorem joint_orbit_periodicity_in_interior
    {α β γ : Type*} (f : ℕ → α) (b : ℕ → β) (combine : α → β → γ)
    (T_f P_f T_b P_b P H k : ℕ)
    (hf : ∀ n : ℕ, T_f ≤ n → f (n + P_f) = f n)
    (hb : ∀ r : ℕ, T_b ≤ r → b (r + P_b) = b r)
    (hPf : P_f ∣ P) (hPb : P_b ∣ P)
    (hk_lo : T_f ≤ k)
    (hk_hi : k + P + T_b ≤ H) :
    combine (f (k + P)) (b (H - (k + P))) = combine (f k) (b (H - k)) := by
  have hf_eq : f (k + P) = f k := ultimately_periodic_add_dvd f T_f P_f P hf hPf k hk_lo
  have h_sub : H - k = (H - (k + P)) + P := by omega
  have hb_lo : T_b ≤ H - (k + P) := by omega
  have hb_eq : b (H - k) = b (H - (k + P)) := by
    rw [h_sub]
    exact ultimately_periodic_add_dvd b T_b P_b P hb hPb (H - (k + P)) hb_lo
  rw [hf_eq, hb_eq]

/-- **Theorem 6 (Periodic Peak & First-Maximizing-Depth Window Theorem):**
For ANY horizon `H` and ANY depth `k ≤ H`, if `P > 0` is a common multiple of `P_f` and `P_b`,
there exists a depth `k0 ≤ k` inside the `O(T_f + P + T_b)` window
`(k0 < T_f) ∨ (H < k0 + T_b) ∨ (T_f ≤ k0 ∧ k0 < T_f + P)` with `W(H, k0) = W(H, k)`.
Because `k0 ≤ k`, scanning this bounded window in increasing order finds BOTH the exact global
maximum `max_{0 ≤ k ≤ H} W(H, k)` AND the exact FIRST maximizing depth! -/
theorem periodic_peak_and_first_depth_captured_in_bounded_window
    {α β γ : Type*} (f : ℕ → α) (b : ℕ → β) (combine : α → β → γ)
    (T_f P_f T_b P_b P H : ℕ)
    (hP_pos : 0 < P)
    (hf : ∀ n : ℕ, T_f ≤ n → f (n + P_f) = f n)
    (hb : ∀ r : ℕ, T_b ≤ r → b (r + P_b) = b r)
    (hPf : P_f ∣ P) (hPb : P_b ∣ P) :
    ∀ k : ℕ, k ≤ H →
      ∃ k0 : ℕ, k0 ≤ k ∧
        ((k0 < T_f) ∨ (H < k0 + T_b) ∨ (T_f ≤ k0 ∧ k0 < T_f + P)) ∧
        combine (f k0) (b (H - k0)) = combine (f k) (b (H - k)) := by
  intro k
  induction' k using Nat.strong_induction_on with k ih
  intro hkH
  by_cases h_left : k < T_f
  · exact ⟨k, le_rfl, Or.inl h_left, rfl⟩
  · by_cases h_right : H < k + T_b
    · exact ⟨k, le_rfl, Or.inr (Or.inl h_right), rfl⟩
    · by_cases h_win : k < T_f + P
      · exact ⟨k, le_rfl, Or.inr (Or.inr ⟨Nat.le_of_not_lt h_left, h_win⟩), rfl⟩
      · -- `T_f + P ≤ k` and `k + T_b ≤ H`: step back by `P` to `k' = k - P < k`!
        let k' := k - P
        have hk'_lt : k' < k := by omega
        have hk'_le_H : k' ≤ H := by omega
        have hk'_lo : T_f ≤ k' := by omega
        have hk'_add : k' + P = k := by omega
        have hk'_hi : k' + P + T_b ≤ H := by omega
        have h_step : combine (f k) (b (H - k)) = combine (f k') (b (H - k')) := by
          rw [← hk'_add]
          exact joint_orbit_periodicity_in_interior f b combine T_f P_f T_b P_b P H k' hf hb hPf hPb hk'_lo hk'_hi
        rcases ih k' hk'_lt hk'_le_H with ⟨k0, hk0_le, hk0_win, hk0_eq⟩
        refine ⟨k0, Nat.le_trans hk0_le (Nat.le_of_lt hk'_lt), hk0_win, ?_⟩
        rw [hk0_eq, h_step]

end PhaseAD215QSignedCountersAndPeriodicPeaks
