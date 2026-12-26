"""Build 01 Unified Working Math Engine (`llmopt.math_engine`).

Provides one typed, oracle-isolated problem/state/operator/controller/outcome interface across:
  - Demo A: Anonymous switchboards (`AD2.25-Q` exact feasibility, sampled next states/reset costs/rare
    outcomes, linked-button cross-factor counterexamples, and `Q = 1..10,000` reuse pricing).
  - Demo B: Finite relations and partially ordered sets (graph & table inputs, forced comparisons,
    counterexamples, chains, maximum antichains certified by same-size Dilworth chain covers, and
    exact counts of comparable pairs, order ideals, and linear extensions, with shared caches and
    edge-edit invalidation).
  - Demo C: Formal proof checking (Lean 4 `Overlap`, `Parallel`, `Strict`, `Domains`, and
    `Build01LinkedDomainsAndAnalysis`, Axiom `Interface 11` symbolic bridge, broken-proof drift
    rejection, and hostile-proof strongest-unproved-bridge isolation).
  - Low-level Silicon Path: 96-byte factorized masks + ARM64 NEON C++20 planner + Apple Metal
    batched world kernel + cycle-exact `update.sv` `24,596`-vector simulation + from-scratch
    recurrent latent-evidence controller.
"""

from __future__ import annotations
