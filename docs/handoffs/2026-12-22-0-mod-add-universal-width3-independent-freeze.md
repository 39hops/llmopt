# Pre-Comparison Freeze: Independent Universal Modular-Addition Minimum-Width Proof (`feat/mod-add-universal-width3-lean4`)

**Date:** 2026-12-22 (frozen and pushed prior to inspecting `AB12_PriorityWidth_replay.zip`)
**Base Commit:** `59a16593c18d84fd36e9ea5b8573d13c7faca42f`

## 1. Frozen Source Digests (SHA-256)

- `scratch/leancheck/ModAddMinWidth.lean`: `f5edf897505ac49e07f50e0713c9302985ec26142820e245aace03e96e83c875` (`4,396` lines)
- `tests/test_mod_add_universal_width3_proof.py`: `1ec3fcbd7ba289ba12670855ecf5ffaf13de368474ecc2c2c89846a5686901db`
- Receipt manifest: `logs/research_2026_12_22ab/mod_add_universal_width3_independent_freeze0.json`

## 2. Adversarial Audit Summary (Pre-Comparison)

- **Outcome:** Hand proof (22 Dec 2026) survived line-by-line adversarial destruction across Sections 0–6.
- **Five expanded subtleties verified in Lean 4:**
  1. ReLU clipping to zero (`Δh_k = 0`) in Section 1's opposite-quadrant exclusion still forces `Δw(c) · Δh ≤ 0` against `Δw(c) · Δh > 0`.
  2. Sequential single-entry perturbation `δ_m = ε / (m + 2)` inside the finite strict-margin ball eliminates all coordinate ties, bias ties, and zero preactivations constructively over any linearly ordered field `F` (`[Field F] [LinearOrder F] [IsStrictOrderedRing F]`), without Lebesgue measure or Baire category.
  3. Erdős–Szekeres ending-at-`x` injection `ZMod n → Fin R × Fin S` (`n ≤ R * S`) paired with difference injection `(a, b) ↦ a - b` on `A_max × B_max → ZMod n` (`R * S ≤ n`) proves monochromaticity for prime `n`; subgroup embedding `x ↦ (n / q) * x` reduces every `n ≥ 3` to `4` or an odd prime `p ≥ 3`.
  4. Order Test (`2d ≡ 0` handled by `0 > 0`), Type A triple-bias monotonicity and `n = 3` path `(1,0) → (1,1) → (2,1)`, Type B `{top, sec}` lower-left/upper-right rectangle witnesses at `n = 5` (`8/8` `(cell, ±d)` non-monotone sequences) and `n = 3` (involutive symmetry `swapCoords + a' = 1 - a, b' = 2 - b`).
  5. Modulus `4` shift-2 Type B 2×2 hinge supermodularity product `(du 0 * du 2) * (...)^2 > 0` vs `du 2 = -du 0`, and mixed `(Type(1)=B, Type(2)=A)` 3-element subsequence exclusion forcing parity-block separation.
- **Necessary-hypothesis counterexamples verified:** `n = 2` ReLU width `2` (margin `1.0`, also proved in Lean 4), `n = 3` cosine width `2` (margin `1.5`), weak inequality `≥` width `0` (margin `0.0`).
- **Kernel verification:** `lake --dir=scratch/leancheck env lean scratch/leancheck/ModAddMinWidth.lean` exited `0` with `0` warnings; `#print axioms` on all top-level theorems reported only `[propext, Classical.choice, Quot.sound]`; formal mutations weakening `3 ≤ n` to `2` or strengthening `m < 3` to `3` failed closed (`rc = 1`).
