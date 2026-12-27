-- Synthesis 11 Scoped Formal Proofs: Joint Possibility Sets, Catalog vs Record Restrictions,
-- Pairwise-Catalog Blindness on 3-Input Objectives, and Zero-Degradation Pareto Recorder Upgrades.
-- Core Lean 4 (`0` `sorry`, `0` custom axioms; verified on Lean `4.19.0` & `4.33.0-rc2`).

namespace Synthesis11DiscoveryProofs

variable {X R V Y : Type}

/-- True joint value tuple realized on history `x`. -/
def TrueJointPossible (record : X → R) (vals : X → V) (z : R) (v : V) : Prop :=
  ∃ x : X, record x = z ∧ vals x = v

/-- Theorem 1 (Soundness of Joint Possibility Superset for Arbitrary Late Objectives):
    If `S_hat` is a sound superset of `TrueJointPossible record vals z` and a newly revealed
    objective `G : V → Y` takes a single value `y_star` across `S_hat`, then `G (vals x) = y_star`
    holds for EVERY true history `x` mapping to `z` (`0` false certificates!). -/
theorem jointSetProjectionSound
    (record : X → R) (vals : X → V) (z : R)
    (S_hat : V → Prop)
    (hsound : ∀ v : V, TrueJointPossible record vals z v → S_hat v)
    (G : V → Y) (y_star : Y)
    (hconst : ∀ v : V, S_hat v → G v = y_star)
    (x : X) (hx : record x = z) :
    G (vals x) = y_star := by
  apply hconst (vals x)
  exact hsound (vals x) ⟨x, hx, rfl⟩

/-- Theorem 2 (Three-Tier Restriction Hierarchy: Record ⊆ Catalog ⊆ Policy):
    Whenever `S_rec ⊆ S_cat` and `S_cat ⊆ S_pol`, singleton collapse on `S_pol` implies
    singleton collapse on `S_cat` and `S_rec` with the exact same answer `y_star`. -/
theorem catalogVsRecordRestrictionHierarchy
    (S_rec S_cat S_pol : V → Prop)
    (h_rec_cat : ∀ v, S_rec v → S_cat v)
    (h_cat_pol : ∀ v, S_cat v → S_pol v)
    (v0 : V) (hv0 : S_rec v0)
    (G : V → Y) (y_star : Y)
    (hpol : ∀ v, S_pol v → G v = y_star) :
    (∀ v, S_cat v → G v = y_star) ∧ (∀ v, S_rec v → G v = y_star) ∧ G v0 = y_star := by
  refine ⟨?_, ?_, ?_⟩
  · intro v hv
    exact hpol v (h_cat_pol v hv)
  · intro v hv
    exact hpol v (h_cat_pol v (h_rec_cat v hv))
  · exact hpol v0 (h_cat_pol v0 (h_rec_cat v0 hv0))

/-- 3-bit tuple `(b0, b1, b2)` where `b0 ^^ b1 ^^ b2 = false` (even parity record fiber `z = 0`). -/
def EvenParityTriple (t : Bool × Bool × Bool) : Prop :=
  xor (xor t.1 t.2.1) t.2.2 = false

def And3Objective (t : Bool × Bool × Bool) : Bool :=
  t.1 && t.2.1 && t.2.2

/-- Theorem 3 (Catalog Restriction vs Archived-Record Sufficiency at `k = 3`):
    On the archived record fiber `EvenParityTriple` (`x0 ⊕ x1 ⊕ x2 = 0`):
      (a) `And3Objective` (`x0 ∧ x1 ∧ x2`) is uniquely settled (`false`) across the ENTIRE fiber!
      (b) Yet every single coordinate `x_i` AND every pairwise parity `x_i ⊕ x_j` takes BOTH `false`
          and `true` on `EvenParityTriple` (so an atomic ternary catalog containing only singletons
          and pairwise parities returns `AMBIGUOUS` on every probe, leaving all 8 triples unpruned!). -/
theorem threeWayParityCatalogBlindnessWitness :
    (∀ t : Bool × Bool × Bool, EvenParityTriple t → And3Objective t = false) ∧
    (∃ t0 t1 : Bool × Bool × Bool, EvenParityTriple t0 ∧ EvenParityTriple t1 ∧ t0.1 = false ∧ t1.1 = true) ∧
    (∃ t0 t1 : Bool × Bool × Bool, EvenParityTriple t0 ∧ EvenParityTriple t1 ∧ xor t0.1 t0.2.1 = false ∧ xor t1.1 t1.2.1 = true) ∧
    (∃ t0 t1 : Bool × Bool × Bool, EvenParityTriple t0 ∧ EvenParityTriple t1 ∧ xor t0.2.1 t0.2.2 = false ∧ xor t1.2.1 t1.2.2 = true) ∧
    (∃ t0 t1 : Bool × Bool × Bool, EvenParityTriple t0 ∧ EvenParityTriple t1 ∧ xor t0.1 t0.2.2 = false ∧ xor t1.1 t1.2.2 = true) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro t ht
    rcases t with ⟨a, b, c⟩
    cases a <;> cases b <;> cases c <;> first | rfl | cases ht
  · exact ⟨(false, false, false), (true, true, false), rfl, rfl, rfl, rfl⟩
  · exact ⟨(false, false, false), (true, false, true), rfl, rfl, rfl, rfl⟩
  · exact ⟨(false, false, false), (true, true, false), rfl, rfl, rfl, rfl⟩
  · exact ⟨(false, false, false), (false, true, true), rfl, rfl, rfl, rfl⟩

/-- Theorem 4 (Zero-Degradation Recorder Feedback Refinement):
    If a feedback-upgraded recorder `rec_new : X → R_new` refines `rec_old : X → R_old` via
    `proj : R_new → R_old` (`∀ x, proj (rec_new x) = rec_old x`), then EVERY question `f : X → Y`
    that was fiber-constant on `rec_old x = z_old` remains fiber-constant on `rec_new x = z_new`
    (`0` regressions on the original task!). -/
theorem paretoRecorderRefinementZeroDegradation
    {R_old R_new : Type}
    (rec_old : X → R_old) (rec_new : X → R_new) (proj : R_new → R_old)
    (hrefine : ∀ x : X, proj (rec_new x) = rec_old x)
    (f : X → Y) (z_new : R_new)
    (hold_const : ∀ u v : X, rec_old u = proj z_new → rec_old v = proj z_new → f u = f v) :
    ∀ u v : X, rec_new u = z_new → rec_new v = z_new → f u = f v := by
  intro u v hu hv
  apply hold_const u v
  · rw [← hrefine u, hu]
  · rw [← hrefine v, hv]

end Synthesis11DiscoveryProofs
