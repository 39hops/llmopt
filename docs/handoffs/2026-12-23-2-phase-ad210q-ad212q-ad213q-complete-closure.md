# Session Handoff — 2026-12-23-2 (`AD2.10-Q`, `AD2.12-Q` Independent Replay, & `AD2.13-Q` Joint Coverage / Finite Covering Bounds)

- **Branch:** `feat/phase-ad210q-ad212q-ad213q-complete-q-closure`
- **Chronological Pre-Key Freeze Commit (Commit 1, preserved untouched):** `9f8a7512f656c35765de0d8e743ddf8fbecf3b2d`
  - Isolated table-only decomposition receipt: `logs/research_2026_12_23ad_q/phase_ad_followup9_ad210q_prekey_independent_decomposition0.json` (`SHA-256 = 37b524abfa50557061f630c7d59952d3acb08e44ce67013bce982789b6fc7d52`).
- **Prior Pushed Branches Preserved Untouched:**
  - `feat/phase-ad-hidden-interactions-and-audit` (`650aab5c7fad4fb373c650a234b75c88f29947cb`)
  - `feat/phase-ad26q-ad29q-audit-and-layer-discovery` (`0e612bf80bd77575a3e14bea5c5fbc269a2b7a29`)
  - `feat/phase-ad211q-ad212q-one-trit-and-misspecification` (`72e40cc65a1a2262436bb171b6f7f8d7417d5ede`)
  - PR #33 (`feat/phase-t-discovery-search-controls-and-errata`): `OPEN`, unmerged, `autoMergeRequest: null`; Mod-5 promotion hold active; `qserve.py` and sibling `../axiom` untouched; zero private archives committed.

---

## 1. `AD2.10-Q` — Pre-Key Decomposition, Lean 4 Conditional Uniqueness & Five Sharpness Countermodels, and Clean-Room C++ Scale Checks

1. **Isolated Pre-Key Table Decomposition (`phase_ad_followup9_ad210q_prekey_table_decomposition.py`):**
   - Frozen at Commit 1 (`9f8a7512`) strictly before reading `key.json`, `learned.json`, or `synth.py` (framed honestly as deliberately biased Birkhoff join-irreducible + coordinate-equality synthesis, never blind human discovery).
   - Reconstructed `29,862 / 29,862` cells across all `9` scrambled table pairs (`0` scalar memorizers chosen; syntax scores `14 vs 40` on `16`-state, `36 vs 78` on `25`-state, `30 vs 66` on `64`-state), matching `learned.json` across `9/9` models (`synth.py` separately verified byte-identical).
2. **Post-Key Alignment & Negative Controls (`phase_ad_followup9b_ad210q_audit_uniqueness_and_scale.py`):**
   - Verified unique axis alignment (`[0, 1, 2]` on models `0..7`, `[1, 0, 2]` on model `8`) against the 9 elementary 2-port leaves, treating the `25`-state `D(1,0): C_exit(i) => C(i, j)` saturation strictly as a downward-closed quotient coding convention.
   - Confirmed `24/24` consistent ID shuffles, `24/24` misaligned-operator rejections (`unreconstructed_operation`), `192/192` single-cell edit rejections (`101` `no_unique_semilattice`, `91` `unreconstructed_operation`), and `58/58` (`50` 4-bit + `8` 6-bit) unrelated join-preserving products falling back to `domain == 1` scalar memorization — counted explicitly as **`0/58` generalization (`58/58` failures to generalize)**.
3. **Conditional Uniqueness Audit & Lean 4 Formalization (`scratch/leancheck/PhaseAD210QConditionalUniqueness.lean`, `0` `sorry`):**
   - Formalized ordinary matrix-unit conditional uniqueness (`ordinary_matrix_unit_conditional_uniqueness`) FIRST, followed by the unsaturated `64 -> 4096` (`joint_exit_conditional_uniqueness`) and saturated `25 -> 729` (`saturated_exit_conditional_uniqueness`) exit variants with explicit model inhabitation proofs.
   - **Audit Catch on Zero vs Nonempty Joins:** In `25`-state and `64`-state exit models, `E_i * 0 = E_i != 0` (left-unary rule `L(1,1)` from permanent `E -> E`), so right join preservation holds only over **nonempty** binary joins `y v z` (`R_{i,j} * 0 = 0` vs `E_i * 0 = E_i`); assuming global `x * 0 = 0` makes the exit axioms inconsistent.
   - **Five Constructive Sharpness Countermodels Proved in Lean 4:**
     1. `thinOrdMul` (drops associativity: exact at `k=2`, `6` unit diffs & `12` assoc failures at `k=3`);
     2. `threePortTopMul` (drops binary distributivity while keeping monotonicity, zero annihilation, and 2-label subalgebra exactness);
     3. `topFloorMul` (drops zero annihilation while keeping associativity and nonempty binary join distributivity);
     4. `satForgetExitMul` (proves `satExitGen(p)` has active ordinary bits across all `k` columns at `k >= 3`, so restricting 2-label laws strictly to `<= 2`-column support admits `satForgetExitMul`);
     5. **`parityGradedMul` on `ParityOrdRel 3` (`18` generators / `2^18` states):** proves that **allowing additional hidden generators breaks uniqueness of `R_{01} * R_{12}` even when full associativity, two-sided binary distributivity, two-sided zero annihilation, and 100% exact isomorphism on all three 2-label 16-state subalgebras (`768/768` transitions, `0` hidden outputs) all hold!**
4. **Clean-Room C++ Scale, Word Boundaries, Long Chains, & Separate Cost Accounting:**
   - Without using `AD210Q`'s emitted C++ loops, verified all **`100,663,296` raw comparisons** at `k = 3` (`4096^2 * 2 * 3`) and separated them from **`35,141,602` distinct projected transitions** (`2 * (512^2 + 729^2 + 4096^2)`).
   - Passed `23,760` word-boundary and sparse/dense checks across `k in {2, 3, 4, 8, 16, 32, 63, 64, 65, 127, 128, 129, 257, 512}` and `d in {0.005, 0.02, 0.23, 0.80, 1.0}` (`0` mismatches), `186,240` un-decoded tree-chain intermediate checks, and a calibrated non-degenerate root chain suite at `k in {32, 64, 128, 257}` with nontrivial positive and negative `(0 -> 1)` and `(0 -> E)` roots.
   - Separated discovery (`438.1 ms`), `clang++ -O3` compilation (`171.6 ms`), bit-packing conversion, memory (`32 KiB/state` at `k=512`, `16`-state), and pure kernel medians, showing on Apple Silicon that clause-unfused active-bit loops match single-pass C++ on `16`-state routing (`1` pass over `A`) while paying a `~1.8x–2.8x` 2-pass penalty on `25`- and `64`-state exit models against single-pass and short-circuit conventional C++.

---

## 2. `AD2.12-Q` — Clean-Room Replay, Adversarial Challenges, & Lean-Verified 342-Pair Impossibility

- **`phase_ad_followup10_ad212q_cleanroom_replay_and_challenges.py`** (standalone from `AD2.11-Q` Panel-2 seed `8081511`, plus `6/6` exact JSON structural match against `AD212Q` packet outputs):
  - Reconstructed all `187` variable-arm singletons (`139` core + `16` dormant `twin` + `32` `alarm/delay` = `16` matched pairs sharing `[public, q, y]`), with `465` equivalence classes over the `29,523` coded words (`1..9`).
  - Verified **`0` mismatches across `5` full row shuffles** and **`0` invariance violations across `48` unobserved-label teacher perturbations**.
  - Separated `4`-answer top-choice exactness (`32/32` on `simple`, `0/32` unique) from `5`-answer uniqueness (`32/32` exact & `32/32` unique), traced all `1,400` `simple` purchases (`160` on `32` errors + **`1,240` on `155` already-correct controls**) against full-pool `balance` (`1,232` total purchases, `16/32` at 4 answers, `32/32` at cap, `144/187` unique vs `32/187`), verified all `16` width-4 three-way witnesses (`[0, 156]: [4,4,4,0] -> [0,0,0,2] -> [0,1,2]`), and verified exact set-cover teaching minima (`16` `alarm` at `3` probes; `16` `delay` at `2` probes).
  - Verified `578 -> 854` window extension (`pair`: `34/36` equal-histogram contradictions incl. `101010100` vs `111000001`, `29/36` exact vs `all` `25/36`, `late` `3/36`, `counts` `0/36`), `854 -> 7,130` pairwise Boolean composition (`18` reversals = `9` unique functions: `0/18 -> 18/18`, `48/67` at `513` calls -> `66/67` at `869` calls; `motif3` uniqueness `27 -> 8`), the remaining `alternating` odd-length wrong singleton (`000`: pred `0`, truth `1`), `dormant10` `29,523`-word observational impossibility, and the `K in {0, 1, 2, 4, 8}` 60-case transfer (`0 -> 15 -> 27 -> 36 -> 43 / 60`, preserving **`0/12` on AND** with `10/12` never triggered), formalized in `scratch/leancheck/PhaseAD212QTrigramCoveringBounds.lean` (`ad212q_sixteen_query_and_impossibility`, `0` `sorry`).

---

## 3. `AD2.13-Q` — Tighter Finite Covering Bounds, Explicit Schedules, & 5-Seed (`600`-Task) Active Discovery Study

- **Pre-Frozen Protocol:** `logs/research_2026_12_23ad_q/phase_ad_followup11_ad213q_frozen_protocol0.json` (`SHA-256 = b2e7e092dc4d18bd4f70a543d117ec205e6a8a33b2cdf885c48f0b9a9cc1b63f`).
- **Track A — Tighter Lower Bounds & Explicit Attainable Covering Schedules (`phase_ad_followup11_ad213q_joint_coverage_and_bounds.py`):**
  1. **Lean 4 Analytic Schönheim Degree Lower Bound (`ad213q_tighter_twenty_query_lower_bound`, `0` `sorry`):** Every trigram has degree `>= 25` in the `342`-edge non-reversal graph (`26` on palindromes, `25` on non-palindromes) and co-occurs with `<= 6` other trigrams per length-9 word, forcing `>= 5` appearances per trigram (`27 * 5 = 135 <= 7 * Q => Q >= 20`), eliminating `Q in {17, 18, 19}`.
  2. **Exact Integer Dual LP Packing Certificate:** Positive integer edge weights checked exhaustively across all `3^9 = 19,683` length-9 words certify **`Q_min >= 21`** on both `342` non-reversal pairs (`11,144,050 / 552,519 = 20.1695`) and `351` all-distinct pairs (`11,223,596 / 556,167 = 20.1803`).
  3. **Explicit Attainable Schedules:** Verified **`28`-query** schedule covering `342/342` non-reversal pairs (`272/342` at `Q = 16`) and **`29`-query** schedule covering `351/351` all-distinct pairs (`274/351` at `Q = 16`).
- **Track B — 5-Seed (`600`-Task, `9,567`-Rule All-`S_3` Dictionary) Active Discovery Findings:**
  1. **Coverage + Post-Trigger Split vs Tiered Gate & Whole-Pool Split:** Unsupervised `joint_event_coverage_then_split` lifts rare-AND exactness **`2.59x` over `tiered_gate_K8_disagreement` (`11.4 ± 2.1 / 24 = 47.5%` vs `4.4 ± 2.1 / 24 = 18.3%`)** and matches whole-pool `ordinary_disagreement_split` (`11.2 ± 2.8 / 24 = 46.7%`) at **`6.12x` lower isolated planning CPU time (`5,027.8 ms` vs `30,751.8 ms`, combined cost `1,847.2` vs `3,113.2`)**. Non-adaptive `fixed_covering_schedule_prefix16` triggers `16.4 / 24` rare-AND tasks yet solves only `0.8 / 24` (`3.3%`), proving adaptive post-trigger splitting is essential.
  2. **`S_3` Transposition Fixed-Point Bottleneck:** Generalizing beyond cyclic `+1/+2` shifts to all `5` non-identity `S_3` permutations exposes fixed-point masking: 3-cycles (`0` fixed trits) achieve `~80%` rare-AND exactness once covered, whereas transpositions (`1` fixed trit masking `1/3` of co-occurrences) drop to `~15%–25%` under a 16-query cap.
  3. **Cost-Aware Stopping Pareto Frontier & Honest Stop-at-Singleton Blind Spot:** `cost_aware_coverage_stop_balanced` (`10`-probe unrefuted cap) retains `86%` of rare-AND recall (`9.8 / 24 = 40.8%`) while cutting wasted stable-control purchases by **`-37.5%` (`384 -> 240`, combined cost `1,516.0`)**; `frugal` (`6`-probe cap) cuts stable waste by **`-62.5%` (`384 -> 144`, combined cost `1,222.5`)** while still beating `tiered_gate_K8` (`6.0` vs `4.4 / 24`). Crucially, on the `16` unseen out-of-dictionary tasks (`nonlocal_mirror` & `position_weighted_mod3`), **every policy that halts at `|survivors| == 1` suffers `13.0 / 16` false singletons (`0/16` abstentions)**, whereas continuing to spend budget (`uniform_random_16`: `9.0 ± 1.4 / 16` justified abstentions, `0.8 / 16` false singletons; `fixed_covering_schedule_prefix16`: `3.0 / 16` abstentions, `0.0 / 16` false singletons) exposes explicit `0`-survivor refutation witnesses — confirming that post-singleton sentinel challenges remain mandatory under open-world misspecification.
