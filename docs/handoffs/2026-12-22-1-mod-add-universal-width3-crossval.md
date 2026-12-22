# Independent Universal Modular-Addition Minimum-Width Cross-Validation (`feat/mod-add-universal-width3-crossval`)

**Date:** 2026-12-22  
**Pre-Comparison Frozen Branch & Commit:** `feat/mod-add-universal-width3-lean4` at `d5bcdfa2d7d8081810f1003ebd6bcad0a7a14ca8` (pushed prior to inspecting `AB12_PriorityWidth_replay.zip`)  
**Toolchain & Mathlib Pin:** `leanprover/lean4:v4.33.0-rc2` (`commit d8b18978322de05a8f3dba51ef03cf5461676c17`), `Mathlib/Data/Real/Basic.lean` SHA-256 `b1dde0e82be30e8a9ca87b23c46d04afc92be61818622ba6d4603daa4d4a9f70`

---

## 1. Frozen Source Digests and Independent Kernel Replay (Item 1 & `CROSS_REVIEW.md` 1–2, 6)

All `12/12` archive digests in `SHA256SUMS` and Carbon's pre-comparison frozen files are preserved byte-for-byte:

| Module / File | Role | Lines | SHA-256 | `-DwarningAsError=true` | `leanchecker -v` |
| :--- | :--- | ---: | :--- | :---: | :---: |
| `scratch/leancheck/ModAddMinWidth.lean` | Carbon frozen proof (`ZMod n`, ordered fields) | `4,396` | `f5edf897505ac49e07f50e0713c9302985ec26142820e245aace03e96e83c875` | PASS (`0` warnings) | PASS (`replaying ModAddMinWidth`) |
| `scratch/leancheck/AB12_Universal.lean` | Astra `Std`-only ordered-ring universal proof | `3,045` | `e42f60b2aa737b3bc1b81863fbe9d3a496359cbe6cb6ecb4727d063b8665068c` | PASS (`0` warnings) | PASS (`replaying AB12_Universal`) |
| `scratch/leancheck/FiniteWidth.lean` | Astra finite-vector `Params p d R` interface | `94` | `90fdd0a3682b0238c10b695f164a0c1edd70b378f4b6a0ef318db9a32bf42ceb` | PASS (`0` warnings) | PASS (`replaying FiniteWidth`) |
| `scratch/leancheck/RealWidth.lean` | Astra Mathlib `ℝ` & shared-table specialization | `97` | `0cedf01693c6d945bb4004dc0f2f0e7268deeb2def03558e0f3eaf0d2996e7eb` | PASS (`0` warnings) | PASS (`replaying RealWidth`) |
| `scratch/leancheck/PriorityWidth.lean` | Astra fixed-priority argmax invariance (`ℝ`) | `129` | `783d2c7100183d9a6b3196c68ef3094bbd4d6b91f2706741bf8734fbaacd17cb` | PASS (`0` warnings) | PASS (`replaying PriorityWidth`) |
| `scratch/leancheck/ModAddWidthBridge.lean` | Bidirectional bridge, ordered-ring & sharpness | `1,118` | `96793cf997ed0692f543e69e84702357167c99bd9a20ed450eb8b423097cfd28` | PASS (`0` warnings) | PASS (`replaying ModAddWidthBridge`) |

### Preserved First-Run Diagnostic (`CROSS_REVIEW.md` Item 6)

When running unmodified `verify.py` directly against the nested Lake dependency directory `scratch/leancheck/.lake/packages/mathlib` (rather than a standalone top-level `mathlib4` clone), `AB12_Universal.lean` and `FiniteWidth.lean` compiled cleanly (`Std`-only), and `RealWidth.lean` failed on attempt 1 with:

```text
RealWidth.lean:1:0: error: unknown module prefix 'Batteries'
No directory 'Batteries' or file 'Batteries.olean' in the search path entries:
.../<mathlib>/.lake/packages/batteries/.lake/build/lib/lean
```

*Cause & Resolution:* `Real/Basic.olean` was already built in `scratch/leancheck/.lake/packages/mathlib/.lake/build/lib/lean` by the parent Lake workspace `scratch/leancheck`, so `verify.py` skipped `lake build +Mathlib.Data.Real.Basic:olean`, while `lake env printenv LEAN_PATH` executed with `cwd=mathlib` pointed at `mathlib/.lake/packages/*` instead of the parent `scratch/leancheck/.lake/packages/*`. Symlinking the 8 pre-built transitive Lake package directories (`Cli`, `batteries`, `Qq`, `aesop`, `proofwidgets`, `importGraph`, `LeanSearchClient`, `plausible`) into the gitignored `mathlib/.lake/packages/` directory allowed unmodified `verify.py` to pass end-to-end (`PASS. All four modules compiled and replayed. Real-number axiom checks passed.`, matching `checked.txt` across all 4 modules and all 13 required `#print axioms` checks).

---

## 2. Bidirectional Specification-Equivalence Bridge (`ModAddWidthBridge.lean`, Items 2–3)

`scratch/leancheck/ModAddWidthBridge.lean` imports both `ModAddMinWidth` and `PriorityWidth` and establishes bidirectional parameter translations and pointwise score identities for **every** `p ≥ 1` (`[NeZero p]`) and **every** width `d : ℕ` **without referencing any minimum-width theorem**:

1. **Additive Index Isomorphism (`Section I`):** `finToZMod : Fin p → ZMod p` and `zmodToFin : ZMod p → Fin p` (`rfl` on `p = k + 1`), proving `zmodToFin_finToZMod`, `finToZMod_zmodToFin`, `finToZMod_add`, `zmodToFin_add`, `finToZMod_zmodVal`, and `zmodToFin_val`.
2. **Bridge III.A (`ModAddNet ℝ p d ↔ RealWidth`):**
   - `carbonToReal_score_eq` & `realToCarbon_score_eq`: exact logit equality across `Finset.univ` (`max x 0`, `(∑ ...) + β`) and `List.finRange` (`max 0 x`, `β + ((List.map ...).sum)`).
   - `carbonToReal_wins_iff`, `realToCarbon_isStrictSolution_iff`, `exists_carbon_strict_real_iff_exists_realWidth_wins`.
3. **Bridge III.B (`ModAddNet R p d ↔ FiniteWidth.Params p d R` over any `[CommRing R] [LinearOrder R]`):**
   - `carbonToFiniteParams_score_eq` & `finiteParamsToCarbon_score_eq`: exact logit equality across `List.foldl` (`if 0 ≤ x then x else 0`) and `ModAddNet.score`.
   - `exists_carbon_strict_ring_iff_exists_finiteParams_wins`.
4. **Bridge III.C (`ModAddNet R p d ↔ Universal.Model p R` with shared hidden bias `M.h : ℕ → R`):**
   - `universalModelToCarbon` (folding `M.h i` into `U`) and `universalModelToCarbonFoldV` (folding `M.h i` into `V`), plus `carbonToUniversalModel` (zero-padding `i ≥ d` with `h ≡ 0`).
   - `carbonToUniversalModel_logit_eq`, `universalModelToCarbon_score_eq`, `universalModelToCarbonFoldV_score_eq`, and `exists_carbon_strict_ring_iff_exists_universalModel_correctAt`.

---

## 3. Mathematical Comparison Across Proof Axes (Item 4)

| Proof Obligation | Carbon (`ModAddMinWidth.lean`) | Astra (`AB12_Universal.lean`) | Assessment |
| :--- | :--- | :--- | :--- |
| **Degeneracy & Boundary Cells (`X=0` / `Y=0` / tied `β`)** | Sequential perturbation `δ_m = ε/(m+2)` inside strict margin ball `μ/(3M)` over `[Field F]` puts network into `IsGeneric` (`U, V, w, β` injective, `U+V ≠ 0`). | **Zero perturbation:** `differences` (`before_relu` + `strict_step` at `argmax`/`argmin` of the complementary readout coordinate) proves `X, Y, w, z` injective directly. `X=0` or `Y=0` falls into `¬full` (`relu_zero`), and `inactive` handles weak `β_p ≤ β_c` by column-argmax comparison rather than matching sums. | Astra's direct-strictness path eliminates field division and perturbation entirely. |
| **Prime Monochromaticity** | Erdős–Szekeres longest-chain-ending-at-`x` injection `ZMod p → Fin R × Fin S` (`p ≤ RS`) + difference map `(a,b) ↦ a - b` on `A_max × B_max` (`RS ≤ p`). | Inclusion-maximal agreement clique `C` $\times$ Pareto-minimal source antichain `S = source f g` tiles `Fin p` bijectively via `(a, b) ↦ b - a` (`prime_rigidity`, `|C|·|S| = p`). | Both are elementary manifestations of $\omega(G)\alpha(G) = p$ on vertex-transitive comparability graphs; maximal-chain tiling is shorter. |
| **Section 2 Order Test & Self-Inverse Shifts (`2d ≡ 0`)** | Normalized projection ratios `λ_d = γ_d / α_d` over `[Field F]`; self-inverse `2d = 0` yields `λ_d - λ_{-d} = 0` so `0 < 0` gives immediate contradiction. | Division-free $2 \times 2$ readout determinant `0 < (c*b - a*d)*(y - v)` over `[OrderedRing R]`; when `c + d = c - d`, `c*b - a*d = 0`, again giving `0 < 0` automatically. | Division-free determinants generalize verbatim to non-field ordered rings (`ℤ`, `ℤ[X]`). |
| **Large-Modulus Exclusion** | Step-1 monotonicity + step-2 clash (`1 → 3` vs `n-1 → 1`, and `1 → 3 → 1` at `n=4`) for 1 exception; step-3 clash (`2 → 5` vs `n-1 → 2`) for 2 exceptions (`n ≥ 7`). | **Anchor reflection bound (`reflection_bound`):** reflect around the max-`Y` full anchor cell `m` (`x ↦ 2m - x`); `x` and `2m - x` cannot both be full by `common_sign`, giving `n ≤ 1 + 2|bad|` (`n ≤ 3` for Type A, `n ≤ 5` for Type B). | `reflection_bound` is a major simplification (`31` lines), unifying `n = 4` Type A, `n ≥ 5` Type A, and all `n ≥ 6` Type B. |
| **Mod-3, Mod-4, Mod-5 Paths** | **Mod 3:** WLOG coordinate normalizations + involutive `swapCoords` symmetry in 2-exception Type B. **Mod 4:** 2×2 hinge supermodularity + parity-block contiguity `{0,2} < {1,3}`. **Mod 5:** 4-row `(e, b_e, k, d)` non-monotone rank table. | **Mod 3:** Latin-square orientation classification (`plus_A`, `plus_B`, `minus_A`, `minus_B`) + `crossed` equal-determinant rectangle. **Mod 4:** Same 2×2 `hinge_super` for shift-2 Type B; alternating `rising 1` (`alt` + `cross`) for mixed `(B, A)`. **Mod 5:** Standalone `AB12` Fin-5 proof (`safe_full` neighbor test + 8 kernel witnesses `witness01..14`). | Same underlying obstructions; Astra avoids WLOG coordinate relabeling in Mod 3/5, while Carbon's 4-row Mod-5 rank table makes the human verification transparent. |

---

## 4. Fixed-Priority Argmax Audit, Ordered-Ring Strengthening, and Sharpness (Items 5–8)

1. **Fixed-Priority Argmax Audit (`PriorityWidth.lean` & `ModAddWidthBridge` Section IV):**
   - Verified `PriorityWidth.strictify`, `bias_only`, `spectrum`, `first_spectrum`, `zero_weak`, and `no_zero_first`, and transported them to `ModAddNet ℝ p d` (`carbon_priority_spectrum`, `carbon_first_index_spectrum`).
   - Proved formal scope-boundary theorems in `ModAddWidthBridge.lean`:
     - `weak_maximizer_ambiguous`: weak maximizer membership (`∀ c, score c ≤ score (a+b)`) succeeds at width `0` while tying distinct classes `0 ≠ 1` on `(0, 0)`.
     - `existsUnique_hasLexWin_of_injective` vs `isPrioritySolution_const_iff_isStrictSolution`: injective priorities `r` define a unique deterministic prediction on every score vector, whereas constant priorities reduce identically to strict argmax.
     - `input_dependent_priority_collapses_to_width_zero`: input-independence of `r` is load-bearing.
     - `strictifyFirstIndexInt_isStrictSolution` & `carbon_int_first_index_spectrum`: division-free integer strictification `w' = p * w`, `β'_c = p * β_c - c` proves `d_min = 3` for deterministic lowest-index argmax over **`ℤ`**.
     - `quantized_floor_erases_small_priority_shift`: step-`q` grid quantization erases `0 ≤ ε r(c) < q` on grid-aligned biases, formalizing the exact-arithmetic vs floating-point boundary.
2. **Ordered-Ring Strengthening (`ModAddWidthBridge` Section V):**
   - `min_width_modular_addition_ordered_ring` & `min_width_modular_addition_int_iff` lift Carbon's `ModAddNet` spectrum to arbitrary linearly ordered commutative rings `[CommRing R] [LinearOrder R] [IsStrictOrderedRing R]` (including `ℤ`) without modifying frozen `ModAddMinWidth.lean`.
3. **Complete Individual Hypothesis Sharpness (`ModAddWidthBridge` Section VI):**
   - `exists_two_hidden_layer_width_two_strict_solution`: proves in closed form that **two ReLU hidden layers of width `(2, 2)`** (no skip connections) strictly solve modular addition for **every `p ≥ 2`** over any linearly ordered field (`ℚ`, `ℝ`).
   - `exists_skip_width_two_mod_three_int` & `not_exists_skip_width_zero`: proves that **direct additive input-to-score skip connections `A_{c,a} + B_{c,b}`** drop the strict width at `p = 3` to **`2`** over `ℤ` (while width `0` remains impossible for all `p ≥ 2`).
4. **Manuscript Draft:** Prepared in `docs/paper/2026-12-22-exact-minimum-width-of-modular-addition.md` with explicit assumptions, tie-breaking taxonomy, prior-art comparison, and a standalone self-contained proof appendix (Appendix A).

---

## 5. Governance Fences Verified

- **PR #33:** Open and unmerged (`autoMergeRequest: null`).
- **Pre-comparison branch:** `feat/mod-add-universal-width3-lean4` untouched at `d5bcdfa2d7d8081810f1003ebd6bcad0a7a14ca8`.
- **Historical certificates:** `scripts/gen_receipt_lock.py --check` current (`1,418` paths); `docs/phase_s_t_claim_ledger.json` retains `ON_HOLD_PENDING_EXTERNAL_REVIEW` (`2 <= d_min(5) <= 3`).
- **External publication:** Held; internal Markdown manuscript only (no PDF).
