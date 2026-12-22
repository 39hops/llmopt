# Handoff 2026-12-21-4 — Phase AA Independent First Pass (Pre-Comparison Blind Freeze)

## Status
- **Branch:** `feat/phase-aa-precomparison-independent-pass` (local, NOT pushed; descending from pushed Phase Z HEAD `978acc27536213255222d761e5c44b49f962d443`).
- **Two-stage freeze commits:**
  - **Commit 1 (pre-test freeze, `test_tokens` unopened):** `2ae0c4f909eeb2bbfc11d1ba92c2e28389980c90` (`feat(phase-aa-pretest): freeze blind 48-unit measurement proposer, bases, coefficients, and predictions before test reveal`).
  - **Commit 2 (post-test evaluation, `0` retuning):** recorded at `HEAD` on `feat/phase-aa-precomparison-independent-pass`.
- **Protected state:**
  - `feat/phase-z-adaptive-measurements-and-runtime` untouched at `978acc27536213255222d761e5c44b49f962d443`.
  - `feat/phase-z-precomparison-independent-pass` untouched at `541c4429c8c6ea2ecfdf042307771c7790f31966`.
  - PR #33 untouched: `OPEN`, `mergedAt: null`, `autoMergeRequest: null`, `headRefOid: 3678f11ea216ef7a39fbd7f371ee83553238cde3`.
  - Serving (`llmopt/lab/`, `qserve.py`) untouched (`0` diff vs `978acc27`).
  - Mod-5 `2 <= d_min(5) <= 3` stays `ON_HOLD_PENDING_EXTERNAL_REVIEW`.

## Provenance & Exposure Declaration
- **Cohort provenance label:** `INDEPENDENT_COHORT_NOT_EXACT_REPLICATION` (read-only regex scan across `scripts/`, `scratch/`, and `llmopt/` confirmed no earlier 48-hidden-unit character RNN training protocol exists in-repo; only an unrelated modular-arithmetic `CompositionalSeqModel("Recurrent_GRU", d_model=48, p_out=p)` line match at `llmopt/weightspace/high_precision_learning_divergence_and_phase_transitions.py:187`).
- `phase_aa_comparison_archive_opened = false`
- `phase_aa_full_relay_opened = false`
- `prior_answers_or_polynomials_read = false`
- `prior_checkpoints_named_by_family_read = false`
- `prior_phase_authorship = PHASE_S_THROUGH_Z_AUTHOR (base commit 978acc27536213255222d761e5c44b49f962d443)`

## Key Results (Zero Retuning After Test Reveal)
- **Exact controls (`3/3 TP, 0 FP, 0 FN, 9/9 TN`):** Track A pure weights-only Krylov-quadratic closure (`0` data tokens, `0` state rollouts) recovered `M_01` (`ctrl_pos_quad_transformed`, `k=3, p=2, input_driven`, `eps_alg=2.11e-15`, `test_state_max_err=1.78e-15`, `flops_ratio=0.0109`), `M_02` (`ctrl_pos_auton_linear_transformed`, `k=2, p=1, autonomous`, `eps_alg=3.98e-16`, `test_state_max_err=3.47e-13`, `flops_ratio=0.0052`), and `M_05` (`ctrl_pos_quad_coord`, `k=3, p=2, input_driven`, `eps_alg=4.13e-16`, `test_state_max_err=1.11e-15`, `flops_ratio=0.0109`). All 3 passed 14-step exact `Fraction` checks (`<= 1.33e-15` float64 residual), maintained `2,048/2,048` horizon at `eps=1e-6`, and showed `INF_EXACT_ZERO_ORTHO` 48D subspace causal specificity.
- **Negative controls (`2/2` abstained):** `M_04` (`ctrl_neg_spectrum_matched_trap`) and `M_11` (`ctrl_neg_chaotic_48d`) both produced `ABSTAIN_NO_SIMPLER_RULE`.
- **Unconstrained trained 48-unit character RNNs (`6` models = `3` grammar + `3` `pydoc_data.topics` prose):** `0/6` exact closures (`eps_alg in [1.10, 1.64]`, `causal_spec_ratio in [0.99, 1.69]`), `5/6` predicted `APPROXIMATE_SIMPLER_RULE_PREDICTED`, `1/6` (`M_00`, `learned_grammar_s101`) abstained. On sealed test (`2,048` chars/model): `4/6` (`M_03, M_06, M_09, M_10`) stayed stable unrefreshed, achieved `test_kl in [0.220, 0.342]` at `2.1%–6.4%` FLOPs, beat bigram, matched random, and scratch small-RNN baselines; `6/6` beat matched random KL; `M_09` was beaten by `pca_linear(k=12)` (`0.0924` vs `0.2201`).
- **Honest misses preserved without retuning:**
  - `M_07` (`ctrl_partial_subalphabet_transformed`): predicted `APPROXIMATE_SIMPLER_RULE_PREDICTED` (`partial_FN = 1`) rather than `PARTIAL_RELATION_PREDICTED`; global ridge absorbed per-token delimiter bias leaving `delim/reg median residual ratio = 1.29`, though it still isolated the exact 2D subspace (`causal_spec_ratio = 787.02`, `test_kl = 0.000416`, `top1_agree = 0.934`).
  - `M_08` (`learned_grammar_s102`): degree-2 fit passed validation (`val_kl = 0.0366`, `val_nll = 1.6936 < bigram 1.9581`) but blew up open-loop on sealed test (`unstable_test = True`, `test_state_max_err = 54.61`, `test_kl = 27.2587`).
- **Single-coefficient surgical interventions:** `828/828` trials verified `modified_coeff_count == (1 if scale != 1.0 else 0)`. On `M_02`, scaling a single rotation entry (`z1 <- z0` or `z0 <- z1`) to `1.1x` triggers instability (`delta_kl = 26.17`), while scaling `const` to `1.1x` yields `delta_kl = 0.00175`.

## Tracked Receipts (All `"scipy_imported": false`, zero `/Users/` paths)
- `docs/preregs/phase-aa-precomparison-first-pass-2026-12-21aa.json`
- `logs/research_2026_12_21aa/phase_aa0_proposer_opaque_manifest0.json`
- `logs/research_2026_12_21aa/phase_aa0_evaluator_commitment0.json`
- `logs/research_2026_12_21aa/phase_aa1_pretest_freeze_manifest0.json`
- `logs/research_2026_12_21aa/phase_aa1_posttest_evaluation0.json`

## Next Step
- Ready to open the full Phase AA relay and comparison archive; keep all post-reveal work strictly separate from this frozen independent pass.
