# Session Handoff — 2026-12-21-1: Phase Y (`Y0–Y12`) Factorized Answer Dynamics, Hidden-Feedback Separation, 5-Seed Metal LMs & Verified Live Runtime

- **Branch:** `feat/phase-y-factorized-answer-dynamics-and-verified-runtime`
- **Base (audited Phase X):** `85045b98fcd6fc6edcbd61952fd1b4e2316251c2`
- **Commit 1 (`Y0` Mandatory Repair Gate):** `c11326bc0085dcbf7fca05802d1a58da33453259` (`12/12` closed, `11/11` pre-fix failing -> `23/23` passing, `142/142` claim ledger)
- **Commit 2 (`PRE-REG` + `Y11`/`Y12` infrastructure):** `95614beec37415d72260e62a7c1c7ee25c73a2e7`
- **Commit 3 (`Y1–Y12` full study + tests + booking):** see `git log -n 1` on this branch.
- **Protected / Frozen:** `main`, PR #33 (`3678f11e`, `OPEN`, unmerged, `autoMergeRequest: null`), `../axiom` (`69c6c0ba...`), `phase_w16_blind_structure_proposer.py` (`1d40e4f8...`), all historical locked receipts, and `2 <= d_min^{1L-add-ReLU}(5) <= 3` (`ON_HOLD_PENDING_EXTERNAL_REVIEW`).

## Key Findings (Executive Summary)

1. **`Y0` (`12/12` closed):** All 12 independent Phase X audit findings reproduced, converted into failing-then-passing pytest regressions, repaired, rerun with superseding receipts (`logs/research_2026_12_21y/*_y0_repaired0.json`), and gated via `phase_y0_mandatory_repair_gate0.json`. Withdrew `X2` unguarded zero-error claim, `X9` `2.60x` live claim, and old `X6/X10/X9` integrated verdict.
2. **`Y4` (Factor sharing & big-int reality):** Raw refit recovered `148/140/241` + `278`-error 100-digit witness + Axiom C++23 `ax::bigint` verification + 12-choice menu `[596,622,647,666,679,680,680,683,684]` + all `684` standalone minimal polys (`579 < 140`, `0 == 148`, `279` sinks). Shared-factor LCM saved `144` degrees (`288 -> 144`), yet **binary powering lost wall time at `h=2000` (`4,805`-bit output: `172.33 ms` vs `72.60 ms` linear shift)** and `factored_P140_endpoint` (`145.56 ms`) lost to `two_sided_pruning` (`35.36 ms`).
3. **`Y5` (Identifiability & ambiguity):** Strict `python3 -I` rooted-isomorphism-invariant proposer recovered `6` surviving realizations for the mandatory 5-vertex `(A, B)` control (both included, permanent all-`h` equality proved, `r[10] = 7`), separating them in 1 generic query (`out_degree_sorted`: `[0,1,1,2,3]` vs `[0,1,1,1,3]`) without evaluator `probe(G)`. Across `16` tasks: `0` wrong uniqueness declarations, `16/16` coverage, `32/32` untouched unanimous exact, `expected_info_per_cost=11.1 < minimax=13.2 < random=26.1`.
4. **`Y8` & `Y9` (Structured Metal LMs, 5 paired seeds, 40/40 fresh reloads):**
   - On `y9_fresh_post_selection_confirm` (`16` unseen code docs, `0` prose docs, `0` SHA/near-dup collisions, `max Jaccard cross=0.01201`), **`640`-step 5-seed reloaded rankings:** `Paley12_64x6` (`5.0174`, `996,793 B`), `Haar_Orth12_Fixed` (`5.0454`, `1,420,954 B`, `1,031.4 tok/s`), `W12_k9_Metal_Transpose` (`5.0900`, `976,774 B`, `419.5 tok/s`), `W12_k9_Metal_Fixed` (`5.1314`, `976,774 B`, `736.7 tok/s`), `W12_11_S12_Fixed` (`5.2122`, `976,686 B`, `1,000.9 tok/s`) >> `Dense_FP16_True` (`6.5237`, `29.2 MB`), `LowRank_r12` (`6.5372`), `Dense_INT4g64_Fused` (`6.5409`, `8.87 MB`, **`1,338.9 tok/s` fastest single-stream decode!**).
   - **Crossover:** `Haar` led at `60` steps (`6.6962`), `W12_k9_Metal_Transpose` led at `160` (`5.9824`), and `Paley12_64x6` led at `640` (`5.0174`). All 5 orthogonal operators beat dense/low-rank by `1.31–1.52 nats` (`p_holm <= 4.9e-6`); pairwise differences among the 5 orthogonal operators were NOT Holm-significant (`p_holm >= 0.099`).
   - Compute-bound `prefill_ctx1024_b8`: `W12_11_S12` (`93.61 ms`) / `W12_k9_T` (`95.30 ms`) beat `INT4g64` (`153.39 ms`). Matched-wall `10 s`: `Haar` (`4.8790`) > `Paley` (`4.9258`) > `S12` (`4.9748`) > `W12_k9_Fixed` (`4.9949`).
5. **`Y12` (Live end-to-end reality):** On unseen irregular digraph (`Q=1..1000`), `two_sided_pruned` beat every arm at every `Q` (`34.28 vs 64.97 ms` direct at `Q=1000`). On unseen reversible ring (`N=13`), cold discovery (`103.41 ms`) lost to `direct` (`31.43 ms`) and `growing_cache` (`1.60 ms`), while warm certified reuse (`0.0101 ms`) beat the 2-entry table (`0.0179 ms`). Unsupported modular mixing (`W6`) abstained cleanly.
6. **`Y11` (Certificates):** `21/21` fail-closed mutations, Axiom C++23 `-O2` & `ASan_UBSan` (caught a real negative-index UB in our negacyclic helper during verification!), and Lean 4 `PY_CERT_1..PY_CERT_8` (`0 sorry`, `0 native_decide`, `0 warnings`, `3/3` negative mutations rejected, **`284/284` cumulative**).

## Honest Next-Phase Ledger
- **Fresh prose confirmation for `Y9`:** `docs/handoffs/*.md` were consumed by `v3`, leaving `16c / 0p` in `y9_fresh_post_selection_confirm`; seal an external non-repo prose corpus before generalizing `640`-step wins to natural language.
- **Single-stream `W(12,9)` decode kernel:** Optimize register/warp layout for `b=1` (`736.7 / 419.5 tok/s` currently trails `INT4g64` `1,338.9` and `Haar`/`S12` `1,000+`).
- **PR #33 / Mod-5 theorem:** Remains `OPEN` / `ON_HOLD_PENDING_EXTERNAL_REVIEW` awaiting independent human/external audit.
- **Repro tip:** `tests/test_locator.py` requires a standalone `git clone --no-hardlinks` (not a secondary `git worktree`).
