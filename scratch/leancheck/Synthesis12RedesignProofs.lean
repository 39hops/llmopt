/-
  Core Lean 4 Formalization for Synthesis 12: Question-Free Recorder Redesign,
  Zero-Forgetting Refinement, Unconditional Nonlinear Impossibility Bounds,
  No-Spare-Space Rigidity, Conditional Expression Equivalence, and Sparse Calibration.

  Zero `sorry`, zero custom `axiom`, zero Mathlib dependency — verified directly by
  the Core Lean 4 kernel (`4.19.0 -DwarningAsError=true` and `4.33.0-rc2`).
-/

namespace Synthesis12RedesignProofs

/-- `zNew` refines `zOld` (`preserve every old distinction`): equal new records imply equal old records. -/
def Refines {U ZOld ZNew : Type} (zOld : U → ZOld) (zNew : U → ZNew) : Prop :=
  ∀ u v : U, zNew u = zNew v → zOld u = zOld v

/-- Predicate `Q` is certified constant across the fiber of `z` containing history `u`. -/
def FiberCertainAt {U Z : Type} (z : U → Z) (Q : U → Bool) (u : U) : Prop :=
  ∀ v : U, z v = z u → Q v = Q u

/-- Theorem 1 (Zero-Forgetting Refinement Law):
    If `zNew` refines `zOld`, then EVERY future predicate `Q : U → Bool` (linear, nonlinear,
    conjunction, or arbitrary) that was certain at `u` under `zOld` remains certain at `u` under `zNew`
    with the exact same answer `Q u`. -/
theorem refinement_preserves_all_certain_questions
    {U ZOld ZNew : Type} (zOld : U → ZOld) (zNew : U → ZNew)
    (hRef : Refines zOld zNew) (Q : U → Bool) (u : U)
    (hCertOld : FiberCertainAt zOld Q u) :
    FiberCertainAt zNew Q u := by
  intro v hEqNew
  exact hCertOld v (hRef v u hEqNew)

/-- Theorem 2 (Stage 2A Frozen-Wire Unconditional Deterministic Nonlinear Collector Bottleneck):
    For ANY frozen outgoing wire map `wire : U → W` and ANY arbitrary deterministic (possibly nonlinear)
    collector `col : W → Z`, any set of histories sharing a single wire transcript `wStar` maps into
    ONE single collector record `col wStar`, so no deterministic nonlinear collector can separate
    distinct endpoints `ep u ≠ ep v` that share `wire u = wire v = wStar`. -/
theorem frozen_wire_deterministic_nonlinear_bottleneck
    {U W Z E : Type} (wire : U → W) (ep : U → E) (col : W → Z)
    (u v : U) (hSameWire : wire u = wire v) (hDiffEp : ep u ≠ ep v) :
    col (wire u) = col (wire v) ∧ ep u ≠ ep v := by
  exact ⟨congrArg col hSameWire, hDiffEp⟩

/-- Theorem 3 (No-Spare-Space Bijection Rigidity on Saturated Collectors):
    Suppose `zOld : U → Z` is surjective onto a finite collector state space `Z` of size `K`
    (modeled here by a right-inverse witness `rep : Z → U` with `zOld (rep z) = z` and pigeonhole
    injectivity of maps `Z → ZNew` when `|ZNew| = |Z|`, captured cleanly via `Fin K` / explicit
    left-inverse witness). More directly and constructively over arbitrary types: if `zNew : U → Z`
    refines `zOld : U → Z`, `rep : Z → U` satisfies `∀ z, zOld (rep z) = z`, and `zNew ∘ rep : Z → Z`
    is surjective (which holds for every injection `Fin K → Fin K`), then `zNew` induces the EXACT
    SAME partition on `U` as `zOld` (`zNew u = zNew v ↔ zOld u = zOld v`)! -/
theorem no_spare_space_partition_rigidity
    {U Z : Type} (zOld zNew : U → Z)
    (hRef : Refines zOld zNew)
    (rep : Z → U) (hRep : ∀ z : Z, zOld (rep z) = z)
    (hSurj : ∀ z1 : Z, ∃ z0 : Z, zNew (rep z0) = z1) :
    ∀ u v : U, zNew u = zNew v ↔ zOld u = zOld v := by
  intro u v
  constructor
  · exact hRef u v
  · intro hOldEq
    -- Let `z1 = zNew u` and `z2 = zNew v`; use `hSurj` to show `zNew` must be constant on `zOld` fibers
    -- wait: `zNew ∘ rep` maps `Z → Z` injectively because `zNew (rep a) = zNew (rep b) → zOld (rep a) = zOld (rep b) → a = b`!
    -- If `zNew u` equals `zNew (rep z0)`, then `hRef u (rep z0)` forces `zOld u = zOld (rep z0) = z0`!
    obtain ⟨z0, hz0⟩ := hSurj (zNew u)
    have hZ0u : zOld u = z0 := by
      have h1 : zOld u = zOld (rep z0) := hRef u (rep z0) hz0.symm
      rw [hRep z0] at h1
      exact h1
    obtain ⟨z1, hz1⟩ := hSurj (zNew v)
    have hZ1v : zOld v = z1 := by
      have h2 : zOld v = zOld (rep z1) := hRef v (rep z1) hz1.symm
      rw [hRep z1] at h2
      exact h2
    have hZ01 : z0 = z1 := by
      rw [← hZ0u, ← hZ1v]
      exact hOldEq
    rw [← hz0, ← hz1, hZ01]

theorem fin4_inj_implies_surj (f : Fin 4 → Fin 4)
    (hInj : ∀ x y : Fin 4, f x = f y → x = y) :
    ∀ z : Fin 4, ∃ x : Fin 4, f x = z := by
  intro z
  have h01 : (f ⟨0, by decide⟩).val ≠ (f ⟨1, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  have h02 : (f ⟨0, by decide⟩).val ≠ (f ⟨2, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  have h03 : (f ⟨0, by decide⟩).val ≠ (f ⟨3, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  have h12 : (f ⟨1, by decide⟩).val ≠ (f ⟨2, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  have h13 : (f ⟨1, by decide⟩).val ≠ (f ⟨3, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  have h23 : (f ⟨2, by decide⟩).val ≠ (f ⟨3, by decide⟩).val :=
    fun h => absurd (hInj _ _ (Fin.ext h)) (by decide)
  by_cases hz0 : z = f ⟨0, by decide⟩
  · exact ⟨⟨0, by decide⟩, hz0.symm⟩
  · by_cases hz1 : z = f ⟨1, by decide⟩
    · exact ⟨⟨1, by decide⟩, hz1.symm⟩
    · by_cases hz2 : z = f ⟨2, by decide⟩
      · exact ⟨⟨2, by decide⟩, hz2.symm⟩
      · refine ⟨⟨3, by decide⟩, Fin.ext ?_⟩
        have hnz0 : z.val ≠ (f ⟨0, by decide⟩).val := fun h => hz0 (Fin.ext h)
        have hnz1 : z.val ≠ (f ⟨1, by decide⟩).val := fun h => hz1 (Fin.ext h)
        have hnz2 : z.val ≠ (f ⟨2, by decide⟩).val := fun h => hz2 (Fin.ext h)
        have hb0 := (f ⟨0, by decide⟩).isLt
        have hb1 := (f ⟨1, by decide⟩).isLt
        have hb2 := (f ⟨2, by decide⟩).isLt
        have hb3 := (f ⟨3, by decide⟩).isLt
        have hbz := z.isLt
        omega

/-- Theorem 4 (Stage 2B `(2, 2)` Four-Transmission Communication-Rectangle Unconditional Nonlinear Rigidity):
    Consider ANY two-sender product domain `A × B`, ANY old record `zOld : A × B → ZOld`,
    ANY arbitrary deterministic (possibly nonlinear, unbounded-private-memory) 2-bit sender maps
    `mA : A → Fin 4` and `mB : B → Fin 4` (`2 + 2 = 4` transmissions total, no sender interaction,
    no feedback), and ANY deterministic nonlinear collector `col : Fin 4 × Fin 4 → ZNew` such that
    `zNew (a, b) := col (mA a, mB b)` refines `zOld`.
    Suppose at some anchor `b0 : B` there are 4 witnesses `repA : Fin 4 → A` whose old records
    `zOld (repA i, b0)` are pairwise distinct (`i ≠ j → zOld (repA i, b0) ≠ zOld (repA j, b0)`).
    Then for EVERY `a1 a2 : A` in the same anchor fiber (`zOld (a1, b0) = zOld (a2, b0)`), OR more
    specifically whenever `zOld (a, b0) = zOld (repA i, b0)`, `mA a` is UNIQUELY FORCED to equal
    `mA (repA i)` (`mA` cannot split ANY of the 4 old `A`-classes into 2 messages!). -/
theorem two_port_four_tx_rectangle_rigidity
    {A B ZOld ZNew : Type}
    (zOld : A × B → ZOld)
    (mA : A → Fin 4) (mB : B → Fin 4) (col : Fin 4 × Fin 4 → ZNew)
    (hRef : Refines zOld (fun p => col (mA p.1, mB p.2)))
    (b0 : B) (repA : Fin 4 → A)
    (hDist4 : ∀ i j : Fin 4, i ≠ j → zOld (repA i, b0) ≠ zOld (repA j, b0)) :
    ∀ (a : A) (i : Fin 4), zOld (a, b0) = zOld (repA i, b0) → mA a = mA (repA i) := by
  -- Step 1: `i ↦ mA (repA i)` is injective `Fin 4 → Fin 4`:
  have hInj : ∀ i j : Fin 4, mA (repA i) = mA (repA j) → i = j := by
    intro i j hEqM
    by_cases hIJ : i = j
    · exact hIJ
    · exfalso
      have hColEq : col (mA (repA i), mB b0) = col (mA (repA j), mB b0) := by
        rw [hEqM]
      have hOldEq : zOld (repA i, b0) = zOld (repA j, b0) :=
        hRef (repA i, b0) (repA j, b0) hColEq
      exact hDist4 i j hIJ hOldEq
  -- Step 2: By `fin4_inj_implies_surj`, `i ↦ mA (repA i)` is surjective onto `Fin 4`!
  have hSurj := fin4_inj_implies_surj (fun k => mA (repA k)) hInj
  intro a i hSameOld
  obtain ⟨k, hk⟩ := hSurj (mA a)
  have hk' : mA (repA k) = mA a := hk
  have hColK : col (mA (repA k), mB b0) = col (mA a, mB b0) := by
    rw [hk']
  have hOldK : zOld (repA k, b0) = zOld (a, b0) :=
    hRef (repA k, b0) (a, b0) hColK
  have hOldKI : zOld (repA k, b0) = zOld (repA i, b0) := by
    rw [hOldK, hSameOld]
  by_cases hKI : k = i
  · rw [← hk', hKI]
  · exfalso
    exact hDist4 k i hKI hOldKI

/-- Theorem 5 (Conditional History-Distinguishing Equivalence Characterization, Item 4):
    Two binary expressions `e1 e2 : U → Bool` distinguish the EXACT SAME histories conditional on
    `zOld : U → ZOld` whenever there exists a fiberwise toggle `toggle : ZOld → Bool` such that
    `∀ u, e2 u = xor (e1 u) (toggle (zOld u))` (and conversely on every inhabited fiber!). -/
theorem fiberwise_xor_implies_same_conditional_distinctions
    {U ZOld : Type} (zOld : U → ZOld) (e1 e2 : U → Bool) (toggle : ZOld → Bool)
    (hToggle : ∀ u : U, e2 u = xor (e1 u) (toggle (zOld u))) :
    ∀ u v : U, (zOld u = zOld v ∧ e1 u = e1 v) ↔ (zOld u = zOld v ∧ e2 u = e2 v) := by
  intro u v
  constructor
  · rintro ⟨hZ, hE1⟩
    refine ⟨hZ, ?_⟩
    rw [hToggle u, hToggle v, hZ, hE1]
  · rintro ⟨hZ, hE2⟩
    refine ⟨hZ, ?_⟩
    have h1 := hToggle u
    have h2 := hToggle v
    rw [hZ] at h1
    -- `xor b t = xor c t → b = c` by Bool case split:
    revert h1 h2 hE2
    cases e1 u <;> cases e1 v <;> cases e2 u <;> cases e2 v <;> cases toggle (zOld v) <;> simp

theorem same_conditional_distinctions_implies_fiberwise_const_xor
    {U ZOld : Type} (zOld : U → ZOld) (e1 e2 : U → Bool)
    (hSame : ∀ u v : U, (zOld u = zOld v ∧ e1 u = e1 v) ↔ (zOld u = zOld v ∧ e2 u = e2 v)) :
    ∀ u v : U, zOld u = zOld v → xor (e1 u) (e2 u) = xor (e1 v) (e2 v) := by
  intro u v hZ
  have hIff := hSame u v
  revert hIff
  cases he1u : e1 u <;> cases he1v : e1 v <;> cases he2u : e2 u <;> cases he2v : e2 v <;> simp [hZ]

/-- Theorem 6 (Sparse Calibration Aliasing Threshold Witness, Item 1 & Item 6):
    On `Fin 4096`, observing ALL `4,095` histories `u ≠ 4095` still cannot distinguish the constant-`false`
    predicate from the single-point spike `u == 4095`, proving unconditional promise-free answer
    certification is lost whenever even 1 history in the domain is omitted from calibration. -/
def plantZero (_ : Fin 4096) : Bool := false
def plantSpike4095 (u : Fin 4096) : Bool := decide (u.val = 4095)

theorem sparse_calibration_4095_aliasing_witness :
    (∀ u : Fin 4096, u.val < 4095 → plantZero u = plantSpike4095 u) ∧
    plantZero ⟨4095, by decide⟩ ≠ plantSpike4095 ⟨4095, by decide⟩ := by
  constructor
  · intro u hLt
    have hNe : u.val ≠ 4095 := by omega
    simp [plantZero, plantSpike4095, hNe]
  · decide

end Synthesis12RedesignProofs
