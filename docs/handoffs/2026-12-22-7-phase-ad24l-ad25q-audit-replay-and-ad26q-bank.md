# Handoff 2026-12-22-7 — `AD2.4-L` & `AD2.5-Q` Ingest, `ddab34b7` Source-Audit Closure, Matched-Fit Mod-31 Controls, Fresh Distributions, and `AD2.6-Q` Bank

- **Date:** 2026-12-22
- **Review Branch:** `feat/phase-ad-hidden-interactions-and-audit`
- **Prior Pushed Checkpoints Preserved:** `eef266ac` (`Phase AC`), `296c3cc8` (`AD0–AD3`), `ad63a20a` (`AD0–AD9`), `ddab34b7` (`AD2.1–AD2.3` Ingest & Carbon `AD2.4–AD2.8` Bank)
- **Governance & Privacy Boundaries:** PR #33 (`3678f11e`) remains OPEN, unmerged, `autoMergeRequest: null`; Mod-5 computational census promotion hold remains active; all prior Phase AD and Follow-Up 1/2 receipts, Carbon's `docs/proposals/2026-12-22-ad24-to-ad28-next-phase-research-bank.md`, `docs/receipts.lock.json`, `llmopt/lab/qserve.py`, and sibling `../axiom` remain untouched; all private archives from `AD24_AD25_Carbon.zip` (`SHA-256 = 66147171...`) stay strictly outside Git history.

---

## 1. Priority Source-Audit Repairs on `ddab34b7` (`phase_ad_followup3_audit_repairs_and_matched_fit.py`)

1. **`PYTHONHASHSEED`-Invariant Versioned Seeding:**
   - Replaced `hash(fid) % 997` with explicit versioned numeric `family_code`s (`201..206`; and `101..106` in `phase_ad_followup2` source while leaving its historical JSON receipt immutable). Verified bit-identical Track B digests (`08001bc6...`) across subprocesses with `PYTHONHASHSEED in {0, 1, 987654321}`.
2. **`degree_tension_heuristic` vs True `actual_completion_disagreement` & Zero-Truth Solver-Only Two-Witness Completions:**
   - Kept `degree_tension_heuristic` (`|r_used - c_used| + 0.5*(r_used + c_used)`) as an explicit baseline and implemented `actual_completion_disagreement`, which constructs two distinct valid Latin completions $W_1 \ne W_2$ purely from `(n, current_observations)` (`find_two_completions_from_observations_only`, zero ground-truth/permutation pointers) and queries an open cell where $W_1[i, j] \ne W_2[i, j]$.
   - True `actual_completion_disagreement` beat `degree_tension_heuristic` on both `Relabeled_Z20_SuppliedAssoc` (`30/30` vs `24/30` verified completions) and `HiddenSwitched_Latin20_GuessedAssocAudited` (`30/30` vs `25/30` contradictions caught).
   - Strictly separated `solver_generated_two_witness_ambiguities` (`2..7/30` at $n = 28$ symmetric, `24..27/30` on `IndependentIsotopy_Z20` general Latin under `node_cap = 6000`, remainder `HONEST_UNKNOWN`) from `external_ground_truth_switch_witnesses_diagnostic_only` (`30/30` at $n = 28$, `0/30` on `IndependentIsotopy_Z20`).
3. **Conditional vs Verified Completion States, Contradiction Split, `24–48 / 400` Accounting, Adversarial Fixture, & Standalone Transcript Verifier:**
   - Enforced `verified_unique_completions == 0` identically on all unverified (`GUESSED_*`) promises: spot-check survivors remain `CONDITIONAL_ON_UNVERIFIED_PROMISE` (`3` panel trials + `1` deterministic adversarial 8-cell switched size-20 fixture passing `3/3` spot checks).
   - Separated `closure_contradictions_caught` (`278`) from `post_closure_probe_contradictions_caught` (`13`), documented exact 6-switch size-20 ordered cell changes (`24..48 / 400 = 6.0%..12.0%`, `24` iff all 6 blocks lie on the diagonal; observed `32..48`, median `44.0`), and verified `901/901` transcripts via `verify_track_b_transcripts_standalone` (zero solver/generator imports).
4. **Mod-31 Optimizer Attribution with Matched-`100%`-Training-Fit Controls & Conditional Retention Intersection (`288` Models across `8` Original Groups / `7` Unique Masks):**
   - Corrected `followup1`'s docstring (`< 1.5e-11` float64 parity matching `1.46e-11`), reported raw training fit (`3,352 / 17,301 = 19.375%` on default `locus_embedding_only`), and logged actual conditional train retention `|(raw_ok & centered_ok)| / |raw_ok| = 1,580 / 3,352 = 47.136%` separately from total centered training accuracy (`5,464 / 17,301 = 31.582%`).
   - Across `100.0%`-training-fit (`17,301 / 17,301`) controls:
     * `frozen_UV_from_all_evolved_plus_converged_adam_head`: **`100.0%` raw train | `0 / 2,889` (`0.00%`) raw test | `1,067 / 2,889` (`36.93%`) centered** (`91.99%` ReLU active)
     * `frozen_UV_from_all_adam_plus_converged_evolved_head`: **`100.0%` raw train | `2,456 / 2,889` (`85.01%`) raw test | `2,887 / 2,889` (`99.93%`) centered** (`51.11%` ReLU active)
     * `joint_UVW_evolved_plus_adam_bias`: **`100.0%` raw train | `0 / 2,889` (`0.00%`) raw test | `1,008 / 2,889` (`34.89%`) centered** (`92.18%` ReLU active)
     * `pure_UV_evolved_lr005_plus_adam_WB_polished` (`W, B` pure Adam): **`100.0%` raw train | `4 / 2,889` (`0.14%`) raw test | `1,043 / 2,889` (`36.10%`) centered** (`92.17%` ReLU active)
     * `joint_UV_evolved_lr002_plus_adam_WB` (step-size deconfound): **`100.0%` raw train | `2,477 / 2,889` (`85.74%`) raw test | `2,888 / 2,889` (`99.97%`) centered** (`54.07%` ReLU active)

---

## 2. Independent Replay of `AD2.4-L` & `AD2.5-Q`, Pre-Frozen Fresh Distributions, and Banked `AD2.6-Q` (`phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials.py`)

- **`AD2.4-L` Replay (`EXPOSED_RESEARCH_PACKET`):** Verified `1,428` trees, `36,478` unordered pairs, `1,728` canonical candidates, `11` survivors on `panel0` (`1` symmetry-reduced rule `((a*b)*c)=((a*c)*b)`), `0` on random `panel1`, `2` on output-relabeled `panel2`, `25/30` literal associativity replications (`30/30` commutativity + cyclic variant), `100/100` scalar proof chains, and the post-hoc fixed-point identity diagnostic (`100/100` on biased archive at median `15.0` vs `1,200/7,800 = 15.38%` all single switches and `786/4,855 = 16.19%` compatible switches).
- **`AD2.5-Q` Replay (`15,200` Standalone-Verified Episodes, Byte-Exact Match with `paired.csv`):** Reproduced all `13,300` primary/control episodes (`4,366` detections + `100` move-by-move scalar 14-feature replays) and all `1,900` whole-equation (`triple`) episodes: `290/600` learned (`298` touches, `97.3%` witness|touch) vs `107/600` random (`350` touches, `30.6%`), `219/600` tension, `252/600` most-votes, `165/600` random weights, `309/600` `no_output`, `261/600` `no_votes`, and **`310/600` random whole equations (`-3.33 pp`, `[-8.67, +2.17]`, preserving the negative result)**.
- **Pre-Frozen Fresh Generator Distributions (`protocol_sha256 = 8563177e...`, `6,720` Verified Episodes across `7` Distributions):** Across `600` newly generated identity-preserving switched tables (`n in {22, 24, 26, 30}`, incl. non-cyclic $\mathbb{Z}_2 \times \mathbb{Z}_2 \times \mathbb{Z}_6$ and $3 \times 3$ order-3 coset Latin trades with zero $2 \times 2$ intercalates), `learned_ad25q` scored **`294 / 600` (`49.00%`, `302` touches, `97.4%` witness|touch)** vs `91 / 600` `random_cells`, `277 / 600` `no_output`, and **`303 / 600` (`50.50%`) `random_whole_equations`**, with `0 / 120` clean false alarms and `2.58x–3.64x` fewer early-stop purchases than full-budget shuffled final queries on the odd-prime affine quasigroup $2(a + b) \bmod 19$ (`4.67` vs `12.03`; `3.97` vs `14.47`).
- **Banked `AD2.6-Q` (`docs/proposals/2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md`):** Banked unarmed alongside Carbon's intact `AD2.4–AD2.8` track.
