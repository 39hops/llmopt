# Corrective Proof Branch: Sharpness Minimums, Cosine Conventions, Scalar-Chain Lower Bounds, and Precision (`fix/mod-add-sharpness-and-precision`)

**Date:** 2026-12-22  
**Base Commit:** `ede73d5842e295bfc2b1ab8c7d23169b86b3cfc8` (`feat/mod-add-universal-width3-crossval`, descending from frozen `d5bcdfa2d7d8081810f1003ebd6bcad0a7a14ca8`)  
**Frozen Digests Preserved:** `ModAddMinWidth.lean` (`f5edf897505ac49e...`), `AB12_Universal.lean` (`e42f60b2...`), `FiniteWidth.lean` (`90fdd0a3...`), `RealWidth.lean` (`0cedf016...`), `PriorityWidth.lean` (`783d2c71...`), `SkipOne.lean` (`1dbccfaa...`), `SkipFour.lean` (`a6cf20c3...`).

---

## 1. Red-Before / Green-After Audit Closure

1. **Red-before reproduction on unmodified `ede73d58`:** Recorded in `logs/research_2026_12_22ac/mod_add_sharpness_red_before0.json` via `scripts/verify_width_claim_registry.py --audit-pinned-draft` (`6` text/docstring defects reproduced + `LEGACY_EDE73D58_SKIP_MOD3_MIN2_FALSE` nonadjacent-lower-bound row rejected).
2. **P0.1 (Direct skips at `n = 3` and `4 ∣ n`, AC1):**
   - Vendored and kernel-replayed `scratch/leancheck/SkipOne.lean` (`SkipOne.minimum`: exact `IsLeast = 1` at `n = 3` over any linearly ordered commutative ring `R`, even with tied `U = V` and `A = B`) and `scratch/leancheck/SkipFour.lean` (`SkipFour.upper`: width `2` for all `n ≥ 1`; `SkipFour.no_one` & `SkipFour.minimum`: exact `IsLeast = 2` whenever `4 ∣ n`).
   - Added `ModAddSharpness.skip_mod_three_minimum_real`, `skip_multiple_four_minimum_real`, `skip_mod_two_minimum` (`IsLeast = 1` at `n = 2`), and all five mutation rejections (`skipOne_mut_remove_A_fails`, `skipOne_mut_remove_B_fails`, `skipOne_mut_remove_relu_fails`, `skipOne_mut_decisive_entry_fails`, `skip_weak_membership_collapses_to_zero`), while keeping `exists_skip_width_two_mod_three_int` as a valid width-`2` upper witness.
3. **P0.2 (Cosine minimum width: affine readout vs. zero output bias, AC4):**
   - Formalized `scratch/leancheck/CosineModAdd.lean` over `ℝ` (`Real.cos`, `Real.pi`):
     - `CosineModAdd.affine_minimum`: exact `IsLeast = 1` for **every `n ≥ 2`** under the original affine readout (`β` free) via phase shift `φ = π / (2n)`.
     - `CosineModAdd.zeroBias_minimum_ge_three` (`IsLeast = 2` for `n ≥ 3` when `β ≡ 0`, using `ModAddSharpness.not_exists_zeroBias_width_one_any_activation`) and `CosineModAdd.zeroBias_minimum_two` (`IsLeast = 1` at `n = 2` when `β ≡ 0`).
4. **P1.1–P1.3 (Rounding modes, arbitrary integer priorities, depth-`L` scalar chains):**
   - Formalized `floor_negative_shift_drops_bin`, `nearest_erases_below_half_step`, and `floor_vs_nearest_three_quarter_step` (contrasting floor `1` vs. IEEE binary64 round-to-nearest `1 + 2⁻⁵²` at `1 + 3 * 2⁻⁵⁴`).
   - Formalized `strictifyArbitraryPriorityInt_isStrictSolution` and `carbon_int_arbitrary_priority_spectrum` (`M = 1 + max r - min r`) for arbitrary `r : ZMod p → ℤ`.
   - Formalized `not_exists_monotone_scalar_feature`, `not_exists_arbitrary_depth_width_one_relu_chain` (`∀ L, ∀ p ≥ 2`), and `two_layer_max_width_minimum` (`IsLeast {max d₁ d₂ | ...} 2` for all `p ≥ 2`, noting the `3 → 2` drop applies to `p ≥ 3`).
5. **P1.4–P1.5 & AC0 (Typed claim registry & transitive elaborated bridge audit):**
   - Added `docs/mod_add_width_claim_registry.json` (`13` typed claims) and `scripts/verify_width_claim_registry.py`.
   - Added `scratch/leancheck/BridgeDepAudit.lean`, traversing `7,572` elaborated constants from `20` bridge equivalence roots (`0/20` forbidden width theorems reachable) and catching the synthetic hidden-helper alias mutation `mutatedShortcutWrapper`.
