import Lean
import ModAddWidthBridge

/-!
# Transitive Elaborated Constant-Dependency Audit for `ModAddWidthBridge` (P1.5)

Walks the actual compiled Lean kernel `Environment` (`ConstantInfo.getUsedConstantsAsSet`)
transitively from every specification-equivalence and score-equality theorem in
`ModAddWidthBridge`, failing closed at compile time if **any** minimum-width theorem from either
development (`ModAddMinWidth` or `AB12_Universal` / `FiniteWidth` / `RealWidth` / `PriorityWidth`)
appears anywhere in the transitive closure.

Also includes a positive self-test (`sneakyAlias_detected`) demonstrating that a hidden helper
referencing `@Universal.universal_width` is immediately caught by the transitive walker even when
the public theorem body only mentions the helper's innocuous name.
-/

namespace BridgeDepAudit

open Lean

/-- Every final or intermediate minimum-width / lower-bound / upper-bound theorem across both
developments that is FORBIDDEN inside the specification-equivalence bridge. -/
def forbiddenWidthDecls : List Name :=
  [ `ModAddMinWidth.min_width_modular_addition_real_eq_three,
    `ModAddMinWidth.isLeast_width_modular_addition_real,
    `ModAddMinWidth.min_width_modular_addition_rat_eq_three,
    `ModAddMinWidth.min_width_modular_addition_eq_three_field,
    `ModAddMinWidth.not_exists_width_lt_three_strict_solution_field,
    `ModAddMinWidth.not_exists_width_two_strict_solution_field,
    `ModAddMinWidth.exists_width_three_strict_solution_field,
    `Universal.universal_width,
    `Universal.Model.lower_bound,
    `Universal.upper_bound,
    `Universal.Net.no_two,
    `AB12.Net.no_width_two,
    `FiniteWidth.spectrum,
    `RealWidth.minimum,
    `RealWidth.finite,
    `RealWidth.spectrum,
    `RealWidth.shared_spectrum,
    `PriorityWidth.spectrum,
    `PriorityWidth.first_spectrum,
    `PriorityWidth.no_zero_first ]

/-- All pure translation, score-equality, and specification-equivalence declarations in
`ModAddWidthBridge` that MUST have zero transitive dependency on any theorem in
`forbiddenWidthDecls`. -/
def bridgeEquivalenceRoots : List Name :=
  [ `ModAddWidthBridge.carbonToReal_score_eq,
    `ModAddWidthBridge.realToCarbon_score_eq,
    `ModAddWidthBridge.carbonToReal_wins_iff,
    `ModAddWidthBridge.realToCarbon_isStrictSolution_iff,
    `ModAddWidthBridge.exists_carbon_strict_real_iff_exists_realWidth_wins,
    `ModAddWidthBridge.carbonToFiniteParams_score_eq,
    `ModAddWidthBridge.finiteParamsToCarbon_score_eq,
    `ModAddWidthBridge.carbonToFiniteParams_wins_iff,
    `ModAddWidthBridge.finiteParamsToCarbon_isStrictSolution_iff,
    `ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_finiteParams_wins,
    `ModAddWidthBridge.carbonToUniversalModel_logit_eq,
    `ModAddWidthBridge.universalModelToCarbon_score_eq,
    `ModAddWidthBridge.universalModelToCarbonFoldV_score_eq,
    `ModAddWidthBridge.carbonToUniversalModel_correctAt_iff,
    `ModAddWidthBridge.universalModelToCarbon_isStrictSolution_iff,
    `ModAddWidthBridge.exists_carbon_strict_ring_iff_exists_universalModel_correctAt,
    `ModAddWidthBridge.carbonToReal_priorityWins_iff,
    `ModAddWidthBridge.realToCarbon_isPrioritySolution_iff,
    `ModAddWidthBridge.carbonToReal_firstWins_iff,
    `ModAddWidthBridge.exists_carbon_firstIndex_iff_exists_firstWins ]

/-- Breadth-first transitive constant-dependency walk over the elaborated `Environment`. -/
partial def collectTransitiveHits (env : Environment) (roots : List Name)
    (forbidden : NameSet) : IO (List Name × Nat) := do
  for r in roots do
    if (env.find? r).isNone then
      throw <| IO.userError s!"Bridge audit missing root constant: {r}"
  let rec loop (queue : List Name) (visited : NameSet) (hits : List Name) (count : Nat) :
      List Name × Nat :=
    match queue with
    | [] => (hits.reverse, count)
    | n :: rest =>
      if visited.contains n then
        loop rest visited hits count
      else
        let visited' := visited.insert n
        let hits' := if forbidden.contains n && !hits.contains n then n :: hits else hits
        match env.find? n with
        | none => loop rest visited' hits' (count + 1)
        | some info =>
          let next := info.getUsedConstantsAsSet.toList.filter (fun c => !visited'.contains c)
          loop (next ++ rest) visited' hits' (count + 1)
  pure <| loop roots {} [] 0

/-- Synthetic alias mutation: a benignly named helper outside any lexical window that transitively
references `Universal.universal_width`, plus a wrapper depending only on the helper name. -/
theorem innocuousHelper :
    ∀ (p : Nat), 3 ≤ p → ∀ (R : Type) [Lean.Grind.CommRing R] [LE R] [LT R]
      [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [DecidableLE R],
      (∃ M : Universal.Model p R, M.CorrectAt 3) ∧
        ∀ (M : Universal.Model p R) (n : Nat), M.CorrectAt n → 3 ≤ n :=
  @Universal.universal_width

theorem mutatedShortcutWrapper : True :=
  let _ := @innocuousHelper
  True.intro

#eval show MetaM Unit from do
  let env ← getEnv
  let mut forbiddenSet : NameSet := {}
  for f in forbiddenWidthDecls do
    if (env.find? f).isNone then
      throwError "Forbidden declaration missing from environment (typo guard): {f}"
    forbiddenSet := forbiddenSet.insert f

  -- 1. Audit all 20 actual bridge equivalence declarations: MUST find 0 forbidden hits!
  let (actualHits, visitedCount) ← collectTransitiveHits env bridgeEquivalenceRoots forbiddenSet
  if !actualHits.isEmpty then
    throwError "BRIDGE INTEGRITY FAILURE: bridge equivalence theorems transitively depend on width theorems: {actualHits}"

  -- 2. Positive mutation self-test: `mutatedShortcutWrapper` hides `Universal.universal_width`
  --    behind `innocuousHelper`, and MUST be caught!
  let (mutHits, _) ← collectTransitiveHits env [`BridgeDepAudit.mutatedShortcutWrapper] forbiddenSet
  if !mutHits.contains `Universal.universal_width then
    throwError "AUDIT SELF-TEST FAILURE: transitive walker failed to detect hidden alias mutation!"

  logInfo m!"BRIDGE TRANSITIVE AUDIT PASS: 0/{forbiddenWidthDecls.length} forbidden width theorems reachable from {bridgeEquivalenceRoots.length} bridge roots ({visitedCount} elaborated constants traversed); hidden-alias mutation caught ({mutHits})."

end BridgeDepAudit
