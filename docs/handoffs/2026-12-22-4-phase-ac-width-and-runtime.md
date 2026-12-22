# Phase AC Milestone Handoff: Minimum Width, Bias-Free & Depth-2 Algebra, Certified Arithmetic, Structured Metal Runtime, and the Option to Stop (`feat/phase-ac-width-and-runtime`)

**Date:** 2026-12-22  
**AA Merge Base:** `59a16593c18d84fd36e9ea5b8573d13c7faca42f`  
**Milestone 1 Corrective Proof Branch:** `b8c5f9ba3f50a719b61d2b034d96863e3251d08e` (`fix/mod-add-sharpness-and-precision`)  
**Milestone 2 Phase AB Branch:** `450b876acb51454ef17c9d9189bcdfd83a69fb31` (`feat/phase-ab-observation-and-memory`, descending from pre-draw freeze `9618b62ec9f0d748815c941e6542ea469634acce`)

---

## 1. Completed Studies & One-Command Replays

1. **Lean 4 Kernel Verification (`cd scratch/leancheck && lake build && lake env leanchecker -v`):**
   - Verified `SkipOne.lean`, `SkipFour.lean`, `ModAddSharpness.lean`, `CosineModAdd.lean`, `BridgeDepAudit.lean`, `AB2AffineRankCert.lean`, `BiasFree.lean`, `SharedFour.lean`, and `PhaseAC5RelatedTasks.lean` (`-DwarningAsError=true`, `0` `sorryAx`, standard `[propext, Classical.choice, Quot.sound]` axioms only).
   - `PhaseAC5RelatedTasks.lean` proves `20` new kernel-checked theorems:
     - **AC1:** `skip_restrict_divisor`, `skip_multiple_minimum_if_no_one`, `skip_width_one_diagonal_sum_aligned`.
     - **AC4:** `two_layer_second_width_one_collapses`, `not_exists_two_layer_two_one` (`p >= 3`), `not_exists_two_layer_one_two` (`p >= 3`), `two_layer_sum_width_minimum` (`IsLeast {d1 + d2} 4` for `p >= 3`), and `two_layer_sum_width_minimum_mod_two` (`IsLeast {d1 + d2} 3` at `p = 2`).
     - **AC5:** `table_isotopy_width_iff`, `modSub_spectrum_ordered_ring` (`3`), `relabeled_cyclic_spectrum_ordered_ring` (`3`), `s3_exact_minimum_width_three` (`IsLeast = 3` unconditionally for non-abelian `S_3`), `klein4WidthThreeInt_solves` (`gap = 1818`), `latin5_not_isotopic_to_zmod5` + `latin5WidthThreeInt_solves` (`gap = 1360` on the non-group `5 x 5` Latin square with a `2 x 2` intercalate), `threeOp_lower_bound_three` (`p >= 3`), and `exists_threeOp_width_five` (`p >= 1`).

2. **AC0–AC5 (`python -m llmopt.weightspace.phase_ac1_to_ac5_width_and_biasfree` & `python scripts/verify_width_claim_registry.py`):**
   - **AC0:** Typed claim registry (`docs/mod_add_width_claim_registry.json`, `27` claims) rejects conditional-hypothesis promotion under `LEAN4_KERNEL` and rejects the legacy `ede73d58` `n = 3` skip claim (`0` errors, `0` manuscript text defects).
   - **AC1:** Settled direct-skip width `1` impossibility over `R` at `n = 5` (`12/12` canonical consecutive-gap `QF_LRA` orders UNSAT + zero-symmetry order-free `QF_LRA` UNSAT -> minimum `2`), `n = 10` (`5 | 10` via `skip_multiple_minimum_if_no_one` -> minimum `2`), and `n = 6` (`60/60` canonical `QF_LRA` orders UNSAT -> minimum `2`); `n in {7, 9}` kept `OPEN_INTERVAL [1, 2]`.
   - **AC2–AC3:** Rebuilt `17 x 3 = 51` independent `n = 4` zero-bias `QF_LRA` cases (`24/24` permutation coverage, `51/51` Z3 `QF_LRA` UNSAT, `51/51` exact rational lifts, Mod-3 SAT positive control, separated coverage vs satisfiability mutations flipping Case 0 to SAT when free `beta` is restored or ratio table `R` is dropped); kept `n in {5, 6, 7, 9, 15}` `OPEN_INTERVAL [3, 4]`.
   - **AC4–AC5:** Audited rounded grid execution of depth-2 and cosine networks, settled `Z_2 x Z_2` minimum `3` (Lean 4 witness + order-free `QF_LRA` width-2 UNSAT), and found an exact integer width-`3` witness (`27/27` cells, `min_gap = 1891`) for 3-operand `(a + b + c) mod 3`, refuting `2m - 1 = 5` as a lower bound (`d_min(m=3, n=3) = 3`).

3. **AC6–AC7 (`python -m llmopt.weightspace.phase_ac6_ac7_training_margins_and_arithmetic`):**
   - **AC6:** Demonstrated why gradient descent favors wider distributed Fourier representations (`d = 16, 64`) over the razor-thin `O(1/n^2)`-margin `d = 3` 3-hinge sawtooth ridge (`10/10` strict seeds at `d = 16, n = 11` with `16.0` active units and `92.01%` zero-leakage test accuracy at `d = 64, n = 31` vs `2.48%` at `d = 3`), and verified BF16 phase-gap tie concentration (`93.55%` vs `16.97%` at `n = 31`; `94.88%` vs `45.68%` at `n = 61`).
   - **AC7:** Certified exact signed integer word sizes (`int8` at `n = 3`, `int16` at `n = 5, 17`, `int32` at `n = 61, 257, 1021`) and evaluated outward-guarded selective `FP16 -> FP64` widening (`0` false certifications, `100%` `FP64` winner agreement, honest CPU wall-time loss against native BLAS `FP64`).

4. **AC8–AC9 (`python -m llmopt.weightspace.phase_ac8_ac9_discovery_loop_and_latent_coordinates`):**
   - **AC8:** Reconstructed exact cohorts (`338/512`, `80/338`, `197` `5v`, `14/536` `6v`), confirmed `14/14` typed operator-invention coverage vs `0/14` greedy `5v` selection coverage, and verified `2.59x` bit-parallel `uint64` ECA speedup (`100%` parity).
   - **AC9:** Recovered `[-0.35, 0.2, -0.75, 1.0]` unbiased minimal polynomial (`4.99e-16` residual, no `x^3 - x - 1` privilege), falsified 1-step residual stability on non-normal shear (`8,078.5x` transient operator power norm -> `182.70` beyond-horizon RMSE), and verified continuous latent learned-stopping (`3.688` mean steps, `64/64` verified), read-only `axiom_sym` (`16/16` verified, `4/4` mutations rejected in `1.684 ms`), and C++23 ASan/UBSan (`64/64` verified).

5. **AC10 (`python -m llmopt.weightspace.phase_ac10_structured_metal_lms_and_haar`):**
   - Requalified disjoint-workspace Haar synthesis (`all_adversarial_overlaps_rejected = true`, `basis_256_max_orientation_err = 0.0`, `batch64_vs_batch1_max_diff = 0.0`, `.safetensors` round-trip `0.0`, historical `225.37 us` kept `WITHDRAWN`).
   - Serialized 5-process randomized paired Apple Metal decode at `d = 768`: `W12_k9_Metal_Fixed` (`0.4678 +- 0.0083 ms/tok`, `37,296 B`) and `W12_k9_Metal_Transpose` (`0.4762 +- 0.0074 ms/tok`) outperform `Dense_FP16` (`0.5906 +- 0.0117 ms/tok`, `14,155,776 B`, `379.6x` larger) and rival `Dense_INT4g64` (`0.4591 +- 0.0059 ms/tok`, `3,981,312 B`, `106.7x` larger, `1.91x` slower cold prefill), with Amdahl prediction `1.2968x` matching measured `1.2716x`.

6. **AC11–AC12 (`python -m llmopt.weightspace.phase_ac11_ac12_shift_memory_and_stop_decision`):**
   - **AC11:** Under a `64`-byte active memory cap, `discrete_multihypothesis_4worlds` (`109.063` mean cost, `0` invalid midpoint interpolations) and `online_hybrid_discrete_plus_archive` (`158.562`, `0.0` step shift recovery) avoid both linear-summary midpoint errors (`401` errors, `3,270.25`) and irreversible greedy discard (`4,225` missed delayed-demand queries, `4,084.063`).
   - **AC12:** On `8` genuinely new tasks, the autonomous controller installs verified representations on all `5` amortizing tasks (`Q* in {7, 8, 10, 11}`) and stops to compute directly on all `3` direct-optimal tasks (`NEW_T4` `Q = 3 < Q* = 29`, `NEW_T5` full-rank Feistel mixer, `NEW_T6` cheap direct ALU sum); unified ledger written to `docs/phase_ab_ac_claim_ledger.json` (`13` claims).

---

## 2. Preserved Governance Pins

- Frozen branches `feat/mod-add-universal-width3-lean4` (`d5bcdfa2d7d8081810f1003ebd6bcad0a7a14ca8`), `feat/mod-add-universal-width3-crossval` (`ede73d5842e295bfc2b1ab8c7d23169b86b3cfc8`), `fix/mod-add-sharpness-and-precision` (`b8c5f9ba3f50a719b61d2b034d96863e3251d08e`), and `feat/phase-ab-observation-and-memory` (`450b876acb51454ef17c9d9189bcdfd83a69fb31`) preserved untouched.
- PR #33 (`3678f11ea216ef7a39fbd7f371ee83553238cde3`) kept `OPEN`, unmerged, `autoMergeRequest: null`; `llmopt/lab/qserve.py`, `docs/phase_s_t_claim_ledger.json`, and `../axiom` untouched.
