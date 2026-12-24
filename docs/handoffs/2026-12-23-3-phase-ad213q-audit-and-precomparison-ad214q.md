# Session Handoff — 2026-12-23-3 (`AD2.13-Q` Independent Audit/Comparison & Pre-Comparison Independent `AD2.14-Q` Freeze)

- **Branch:** `feat/phase-ad213q-audit-comparison-and-ad214q`
- **Chronological Pre-Evaluation Protocol Freeze (Commit 1):** `51848fd9`
  - `logs/research_2026_12_23ad_q/phase_ad_followup12_distinct_heldout_panel_protocol0.json` (`SHA-256 = 6e4f2a5d29b96927bb71b3b990bdf35a7d44c028f45f3287f69b1a07f321fcbd`)
  - `logs/research_2026_12_23ad_q/phase_ad_followup14_ad214q_frozen_protocol0.json` (`SHA-256 = aeaaa185dbe7ad8667041408c6e1a50f4a0f9e5a6fbe320f0b461b7227513b13`)
- **Pre-Inspection Independence Guarantee for `Carbon_AD214Q.zip`:**
  - This branch (`AD2.13-Q` Items 1–4 + pre-comparison `AD2.14-Q` Item 5) was completed, verified, committed, and pushed to `origin` **strictly before opening or inspecting `Carbon_AD214Q.zip`**.
- **Governance:** PR #33 remains `OPEN` and unmerged (`autoMergeRequest: null`); Mod-5 promotion hold active; no `AD2.13-Q` exact optimality or minimum-width claims promoted; all historical branches (`650aab5c`, `0e612bf8`, `72e40cc6`, `9f8a7512`, `b710106a`), receipts, and Carbon's `AD2.4–AD2.8` proposal bank preserved untouched; `qserve.py` and `../axiom` untouched.

---

## 1. Item 1 & Item 2 — Receipt-Backed Reconciliation of `b710106a` & 80-Distinct-Function Held-Out Panel (`phase_ad_followup12`)

1. **Direct JSON Receipt Audit & First-Choice vs Sole Identification (`600` Tasks / Policy across `5` Seeds):**
   - `joint_event_coverage_then_split` vs `ordinary_disagreement_split`:
     - First-choice exact forecast (`active[0] == truth`): **`451 / 600` (`90.2 / 120`) vs `454 / 600` (`90.8 / 120`)** (correcting `b710106a` prose `78.0 vs 78.2`; `fixed_covering_schedule_prefix16` = `264 / 600 = 52.8 / 120`; `uniform_random_16` = `240 / 600 = 48.0 / 120`).
     - Sole/unique correct identification (`len(active) == 1`): **`321 / 600` (`64.2 / 120`) vs `333 / 600` (`66.6 / 120`)**.
     - Rare `AND` visible triggers `/ 120`: **`78` (`15.6 / 24`) vs `71` (`14.2 / 24`)** (correcting prose `18.4 vs 17.2`).
     - Rare `AND` first-choice exact `/ 120`: **`57` (`[9, 11, 13, 14, 10]`) vs `56` (`[10, 10, 11, 16, 9]`)**.
     - Rare `AND` sole/unique `/ 120`: **`53` (`[6, 10, 13, 14, 10]`) vs `56` (`[10, 10, 11, 16, 9]`)** (reconciling `AD213Q_Findings.md`'s hand-summed `55` with `10+10+11+16+9 = 56` and `99+98+80+56 = 333` in `compare.json`).
     - Stable controls (`24` per seed = `120` pooled, correcting prose `/ 20`): **`120 / 120` first-choice exact (`row 0 == base`) vs `0 / 120` sole/unique across all `7` policies** (`0 / 120` under reverse-order tie-break `active[-1]`).
   - **`AD2.12-Q` Reconciliations:** Under truth-table index `2A + B`, **`0010` is `A-only` (`9/12` at `K=8`) and `0100` is `B-only` (`10/12` at `K=8`)**, alongside `0111` (`OR`, `12/12`), `0110` (`XOR`, `12/12`), and `0001` (`AND`, `0/12`); equal-count `000` witness `101010100` vs `111000001` `(5,4,0)` has answers **`[1, 2]`** (`pair` unique `26/36`); and `Rich`'s **`7,130` syntactic rows collapse to `7,112` distinct legal-domain functions** (`18` algebraic duplicates in `0..853`: `12` `[c,c]>=8` / `[c,c,c]>=7` colliding with Tier-0 `count(c)>=9`, plus `6` `[c,c,c]>=6` colliding with `[c,c]>=7`).
2. **80 Pairwise-Distinct Held-Out Out-of-Family Functions (Historical `645ef595` Retained):**
   - Confirmed the historical `b710106a` unseen loop (`gcd(5, 5) = 5`, zero seed dependence) evaluated only `5` distinct functions across `80` rows.
   - Evaluated all `7` policies on the pre-frozen **`80`-distinct-function panel** (`0` overlap with `9,567` and `7,112`): `joint_event_coverage_then_split` produced **`60 / 80` false singletons, `2 / 80` empty-pool abstentions, `18 / 80` open**; `ordinary_disagreement_split` produced **`52 / 80` false singletons, `4 / 80` empty, `24 / 80` open**; `uniform_random_16` produced **`5 / 80` false singletons, `23 / 80` empty abstentions, `52 / 80` open**.

---

## 2. Item 3 & Item 4 — `24` & `51` Covering Schedules, `4,617/225` Certificates, Depth-`27`/`53` Trees, Lean 4 Transposition Necessity, & Anonymous 3-Grid Replay (`phase_ad_followup13`)

1. **Pure-Stdlib Certificates, Archived Schedules/Weights, & Lean 4 Two-Output Proofs:**
   - Archived full integer weight vectors (`sum = 4,617`, `max_load = 225` across all `29,523` legal words `1..9`, certifying `21` and `42` lower bounds) and `24`-, `51`-, `28`-, and `29`-word schedules with SHA-256 digests in `phase_ad_followup13_ad213q_schedule_and_weight_archive0.json` (`exact_optimality_claimed: false`).
   - Independently reconstructed and verified every root-to-leaf path of the family-aware identification trees: `703` cyclic teachers (`max depth 27`, `mean 14.410`, `12` worst-case; `685` non-reversal: `max 27`, `mean 14.502`) and `1,756` all-$S_3$ teachers (`max depth 53`, `mean 18.936`, `4` worst-case; `1,711` non-reversal: `max 53`, `mean 18.803`).
   - Formalized in `scratch/leancheck/PhaseAD213QTranspositionMaskingBounds.lean` (`0` `sorry`, `0` custom `axiom`): `transposition_two_output_iff`, `adaptive_detector_requires_two_outputs_along_stable_ref`, `stable_ref_exclusion_breaks_two_output_requirement`, `detection_strictly_weaker_than_identification`, and `ad213q_transposition_thirtyfive_query_analytic_lower_bound`.
2. **Anonymous Three-Grid Replay, Challenges, Full Cost Accounting, & Lazy Disagreement:**
   - Strictly isolated `AnonymousMatrixPlanner(P, seed)` reproduced all `7` arms across `(3917, 6191, 8713)` (`balance`: `[3,5,5]=4.33` old, `[278,279,264]=273.67` fresh AND, `[2520,2527,2489]=2,512.0` fresh, `[6122,6156,6139]=6,139.0` dictionary, `[736,657,661]` quiet leaf, `[22,15,18]` outside false singletons), retaining all negative findings (`rehearse` `5,593.67`, `rehearse2` `4,796.33`, `sqrt` `6,053.0`, `inverse` `5,457.33`, `blind` $k=16$ `821 -> 818` fresh AND & `18,417 -> 18,231` dictionary).
   - Passed **`0` violations across `5` global $S_3$ and `3` per-column random $S_3$ output-label permutations**; swept grid width $G \in \{400..29511\}$ (`G=29511` lifts dictionary `6,139 -> 6,244` while dropping fresh AND `273.67 -> 252.0` at `14.1x` compile cost); and verified bit-exact lazy disagreement cutting resident memory **`18.47x` (`200.39 MiB -> 10.85 MiB`, break-even `29.35` episodes)** and **`143.49x` (`-> 1.40 MiB` parametric lazy, break-even `14.50` episodes)**.

---

## 3. Item 5 — Pre-Comparison Independent `AD2.14-Q` (`phase_ad_followup14`)

- **Observable-Conditioned Consensus Stopping (`440` Fixed Teachers $\times$ `5` Observables `O1..O5`):** On `O1_heldout_single_target_word`, `target_consensus_stop` cuts paid queries by **`-71.89%` (`3.859` vs `13.727` queries/teacher)** while achieving **`100.0%` in-dictionary accuracy (`97.50%` overall** vs `88.41%` 0-query modal guess and `95.68%` full-law stop); on multi-input `O2`/`O3`/`O4`/`O5`, savings narrow to `3.79%`, `3.21%`, `0.21%`, and `2.74%`.
- **Nested Representation Holdouts & Equal-Budget (`Q = 16`) False-Singleton Audits (`0` False Alarms on In-Rep Rules):**
  - `Rep0_CountsOnly` (`567` rules, `300` held-out): false singletons drop **`288 -> 206 (random) -> 198 (matrix collision) -> 180 (independent challenger)`**.
  - `Rep1_CountsAndSingleWindows` (`792` rules, `260` held-out): **`162 -> 97 (random) / 121 (matrix collision, masked on pairwise trigram gates sharing Rep1's 27-trigram fiber!) -> 54 (independent challenger)`**.
  - `Rep2_FullPairwiseS3` (`9,567` rules, `60` held-out): **`43 (71.7%) -> 23 (38.3%, random) -> 22 (36.7%, matrix collision) -> 5 (8.3%, independent challenger, -88.4%)`**.
- **Logical Sensor Necessity:** Width-`1..9` word sensor requires a new physical sensor on **`0 / 440` (`0.0%`)** of `O1..O4` tasks vs **`40 / 440` (`9.091%`, `100%` of dormant width-10 teachers)** on width-10 `O5`; the `210`-probe histogram-summary sensor logically requires an order/position sensor on **`300 / 440` (`68.182%`)** of `O4` tasks.
