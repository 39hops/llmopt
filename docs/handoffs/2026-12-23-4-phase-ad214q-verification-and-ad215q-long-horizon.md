# Session Handoff — 2026-12-23-4 (`Carbon_AD214Q` Clean-Room Verification & `AD2.15-Q` Long-Horizon Incremental Monitor Composition)

- **Branch:** `feat/phase-ad214q-verification-and-ad215q`
- **Chronological Stage-1 Prefix-Transducer Archive Freeze & Lean 4 Foundation (Commit 1):** `7f8023f3`
  - `logs/research_2026_12_23ad_q/phase_ad_followup15a_ad214q_stage1_archive_freeze0.json` (`SHA-256 = 99f97f0957135f802d1404fbd861295c23e609e98012151f2bff9be908f92b88`)
  - `scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean` (`0` `sorry`, `0` custom `axiom`, `Build completed successfully (787 jobs)`)
- **Preceding Pre-Comparison Branch (Pushed Strictly Before Inspecting `Carbon_AD214Q.zip`):**
  - `feat/phase-ad213q-audit-comparison-and-ad214q` at remote SHA `afe17424b0cb9d7bad9ef2483eabb2ea8264c2a6` (parent Commit 1 `51848fd9`).
- **Governance:** PR #33 remains `OPEN` and unmerged (`autoMergeRequest: null`); Mod-5 promotion hold and `AD2.13-Q` covering-optimality hold active; zero private `.npz`/`.npy`/`.zip` archives tracked in Git; Carbon's `AD2.4–AD2.8` proposal bank, `qserve.py`, and `../axiom` untouched.

---

## 1. Item 1 & Item 2 — Clean-Room `7,112` Finite-Horizon Minimization & Archive-Only Transfer (`phase_ad_followup15a`, `15b`)

1. **Stage-1 `7,112` Prefix-Transducer Freeze (`Commit 1 = 7f8023f3`):**
   - Independently reconstructed all `7,112` distinct `AD2.13-Q` teachers from `7,130` syntactic rows, matching `bank.npy` (`061146dc12942dd95461a4a4f341b60b1ce47c16f4a572078880a6af970122e9`), `dev.npy` (`868be6725623f61a6c84a515ce8691d2de915a7e9bec4629c1b8cfd66bf3b5fb`), and `2,702,679` `int16` packed transducer entries (`5,462,262` array bytes / `5,462,772` `.npz` disk bytes vs `209,882,232` raw matrix bytes = `38.4x` compression; `0.822 s` bank build, `21.292 s` Stage-1 compile, `25.219 s` raw suffix audit).
   - Verified **`284,480 / 284,480` Stage-1 layer points (`0..9`, including terminal `k = 9`)** against independent raw suffix equivalence (`0` mismatches), **`7,056 / 7,112` full-layer width-profile ties** (`0` arc-emission conflicts: extra transition labels suffice for full prefix output on all `7,056` tied networks without extra live states!), and **Network `170`'s shortest collision `p = 000` vs `q = 012`** (step-4 emissions `[0, 2, 1]` vs `[0, 1, 1]`, identical across all `729` length-6 endings -> `[1,3,6,9,9,9,9,9,8,3]` vs `[1,3,6,8,8,8,8,8,8,3]`, `3 -> 4` live register bits).
2. **Stage-2 Archive-Only Transfer (`phase_ad_followup15b`, AST-Verified Zero Raw-Bank Imports):**
   - Verified **`355,600 / 355,600` Stage-2 layer points** (`0` mismatches -> **`640,080` total layer checks** across `1,119,883,968` word-objective evaluations; human specifications explicitly supplied, zero goal inference from labels claimed).
   - Confirmed distinct objective classes (`final: 6,886`, `ever: 3,077`, `last4: 7,097`, `first: 3,083`, `odd: 3,712`, `returned: 2,269`, `flip: 919`, `turns: 4,952`), **`(final, turns)` `7,112 / 7,112` joint injectivity**, **`2,748` networks where binary `flip` exceeds 3-way `final` peak states** (up to `68` vs `59`), and `256`-network frequency-preserving shuffles exploding median peak states **`25.0 -> 2,069.0` (`final`, `256/256` larger), `10.0 -> 644.0` (`odd`), and `21.0 -> 715.5` (`flip`)**.

---

## 2. Item 3 & Item 4 — Solver-Free `30 / 6 / 3` Side-Information Budgets, `234` Trees, Fresh Tasks, & Lazy Single-Path Objective Evaluation (`phase_ad_followup15c`)

1. **Three Conditional Side-Information Budgets (Strictly Conditioned on Known Full Length-9 Table):**
   - `6,886` length-9 equivalence classes (`{1: 6752, 2: 66, 3: 59, 4: 4, 7: 5}`, `360` ambiguous networks, `372` colliding pairs -> `81` inclusion-minimal pair constraints).
   - Proved by exact solver-free integer bitset branch-and-bound + DP: **`30` universal common shorter probes**, **`6` class-specific non-adaptive fixed batch (`738` total probes, `{1:68, 2:57, 3:4, 6:5}`)**, and **`3` fully adaptive follow-up (`555` total probes, `{1:68, 2:61, 3:5}`)** — backed by Lean 4 theorem `seven_member_binary_branching_requires_depth_three` ($2^d \le 4 < 7 \implies d \ge 3$ on all `5` seven-member binary-only groups).
2. **`234` Decision Trees, Fresh Tasks, Preserved Negatives, & Lazy Objective Evaluation:**
   - Audited all **`234 / 234` primary trees (`0` inconsistent/uncertified decisions)**; verified `12`-word `returned` (`92.92% @ 7.294 -> 98.82% @ 4.418`, **`-39.42%` probes**, `5,008 / 5,067` rare positives certified vs `98.02%` uncertified constant-`"no"` base rate, worst word `000000002` `6,109/7,112`, `51/66` positives) and confirmed on **`16` freshly sampled words $\times$ `3` fresh grids (`341,376` episodes: `92.31% @ 7.209 -> 99.12% @ 4.503`, `-37.54%` probes)**.
   - Preserved honest negatives: direct-output regressions (`6,086.89 -> 6,063.14` on 12-word `final`, `6,117.56 -> 6,086.33` on 16 fresh words, `6,097.67 -> 6,057.33` on `one`, `6,055.33 -> 5,972.67` on `flip_one`) and `54` excluded position-dependent rules (`4 / 162` wrong false consensus on `mode 1` vs `10 / 162` on `mode 3`, `0 / 162` outside refutations; `7 / 80` vs `9 / 80` on the `80`-distinct held-out panel).
   - **Lazy Post-Split-4 Survivor-Only Single-Path Evaluation:** Implemented a new post-freeze question (`return_xor_flip` on `16` fresh words, `48` episodes) without building any `7,112`-candidate objective table, evaluating only **`700.19` mean candidates/episode** (`33,609` vs `113,792` eager single-path [`3.39x` fewer] and `139,985,496` full-`19,683` expansion, `800 B` peak table vs `28,448 B` / `290,939 B`, `641.62 ms` vs `1,901.02 ms` = **`2.96x` wall speedup**, `44/48` certified @ `7.833` probes).

---

## 3. Item 5 — `AD2.15-Q`: Incremental Long-Horizon (`H = 18..48`) Monitor & Reversal Composition, Lean-Backed Certificates, & Open-World Refutation (`phase_ad_followup16`)

- **Small-Horizon Parity (`H = 7..11`):** Incremental DAG composition + backward minimization matched exhaustive `3^H` compilation with **`0` layer-width mismatches and `0` output mismatches** across all `H in {7, 8, 9, 10, 11}`, reaching **`31.35x` speedup at `H = 11` (`10.13` vs `317.62 ms`)**.
- **Long-Horizon Compilation & Polynomial-Size Certificates (`H in {18, 24, 30, 48}`, `0` `3^H` Expansion):** Compiled and standalone-certified `128` compressed Mealy machines (`median 33 states, 91 B`) across `M1..M4` up to **`H = 48` (`3^48 ≈ 7.98e22` inputs, `4 / 4` adversarial certificate mutations rejected fail-closed)**:
  - `M1_ConsecutiveExcursionRun3` (`H=48`): median `9` live states (`4` bits, `770 B`, `3.12 ms` compile + `1.26 ms` cert, `Q* = 784.6`).
  - `M3_SignedDerivativeIntegralMod3`: automatic telescoping holds median live states constant at **`33 == 33` across `H = 18, 30, 48`** (`Q* = 890.0..1,529.1`).
  - `NL1_LongHorizonReversalFlip` (`f(w) != f(w^rev)` compiled single-pass left-to-right at **`H = 24`, `3^24 ≈ 2.82e11` inputs**): median **`5` live states** (`240 B`, `15.42 ms` compile + `0.70 ms` cert, `1.88 vs 7.43 us/query` = `3.95x` faster query, `Q* = 2,904.1`).
  - `NL2` Half-Horizon Equality (`H = 6, 8, 10, 12`): confirmed Lean-proved **`3^(H/2) = [27, 81, 243, 729]`** midpoint wall on `NL2a` input repeat, discovered automatic **`Z_3` $x_1$-shift quotient `3^(H/2 - 1) = [9, 27, 81, 243]`** on linear running-sum Network `0` output repeat, and measured broken shift symmetry **`[17, 46, 113, 287]`** on nonlinear Network `170`.
- **Open-World `H = 24` Pre-Promotion Refutation Gate (`Q = 16` Equal Cap, `60` In-Pool + `30` Open-World):** Maintained **`60 / 60` (`0` wrong, `0` false refutations)** on in-pool teachers while cutting open-world wrong promotions **`19 (no probe: 15 positional + 4 horizon>=10 shift) -> 12 (random shorter) -> 9 (collision shorter: 5 + 4) -> 6 (collision + 1 width-12 sentinel probe: 5 + 1, -68.4%)`**.
