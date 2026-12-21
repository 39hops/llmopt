# Session Handoff — 2026-12-21-2: Phase Z Pre-Comparison Independent First Pass (`Z0` + `Z1`)

- **Branch:** `feat/phase-z-precomparison-independent-pass` (LOCAL ONLY — **no push** in pre-comparison stage)
- **Base (pushed Phase Y):** `a5db4bf926deabf0898bf831cde15c09d9b1c104`
- **Commit 1 (`pre_score_commit`):** `473d1414a89ad1818aedd3bf693c5bcc4c7bf234` (repairs `Z0`, commits `Z1` modules, freezes train-only `frozen_learned_menu` + SHA-256 manifest before scoring `5v_holdout` or `6v_sealed_le8`)
- **Commit 2 (`post_score_commit`):** `HEAD` of this branch (scores frozen menu, independent replay, tests, docs, locked receipts)
- **Exposure:** `prior_session_exposure = PHASE_S_THROUGH_Y_AUTHOR`; `comparator_phase_z_material_seen = false`; `holdout_5v_passed_to_proposer = false`; `cohort_6v_constructed_or_peeked_before_freeze = false`.
- **Protected / untouched:** `main`, Phase Y (`a5db4bf9`), PR #33 (`3678f11e`, `OPEN`, unmerged, `autoMergeRequest: null`), sibling `axiom` (`69c6c0ba...`), `llmopt/lab/qserve.py`, `phase_w16_blind_structure_proposer.py` (`1d40e4f8...`), historical `Y5` receipt (`c08e1416...`), and `2 <= d_min^{1L-add-ReLU}(5) <= 3` (`ON_HOLD_PENDING_EXTERNAL_REVIEW`).

## Summary

- **`Z0` (`logs/research_2026_12_21z/phase_z0_y5_measurement_repair0.json`):** Reproduced both historical Y5 defects (`INPUT_TARGET_OVERLAP` on `total_walks_len5` & `root_returns_len6` with length-12 inputs; `query_grammar=[]` silently expanding to 12 defaults). Repaired proposer separates omitted/`None` (`DEFAULT_FROM_MISSING`, 12) from explicit `[]` (`DISABLED_EMPTY_MENU`, 0 queries), logs SHA-256-sealed pre-reveal predictions/abstentions on competing independent targets (`edge_count`, `sink_count`, `triangle_count_at_root`, `in_degree_sorted`), separates `recurrence_extrapolation_control` (`len15`), and distinguishes retention / uniqueness / prediction (`empty_menu_disabled`: `18/18` retained, `7/18` unique, `0` queries, `51` exact, `21` abstained, `0` wrong).
- **`Z1` Pre-Score Freeze (`logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json`):** Pure-stdlib `python3 -I` blind proposer (`phase_z1_blind_proposer.py`, zero task-specific graph features) on 92 train families (`133` pairs) + `16` old-suffices controls: `L0` `0/133` / `16/16`; rejected `CHG_2_3WALK_ENDPOINTS` (`0/133`); adopted `CHG_1`, `CHG_3`, `CHG_4` -> `8` serialized ASTs (`992 B`, `133/133` train, `acq=18.0`, `fail=0.035`, `menu_sha=cb7fd188...`).
- **`Z1` Post-Score (`logs/research_2026_12_21z/phase_z1_independent_challenge_postscore0.json`):**
  - `5v_holdout` (`46` fams, `64` pairs, `2` cross-edge): `fixed=64/64`, `adaptive=64/64` (cost `1.9309`, `0` wrong) vs `y5_default_adaptive=50/64` vs `cost_matched_random=5/64`.
  - `6v_sealed_le8_all` (`11,552` graphs, `536` pairs): `fixed=405/536` (`131` misses), `adaptive=405/536` (`1.3424`, `0` wrong) vs `y5_default_adaptive=401/536` vs `cost_matched_random=96/536`.
  - `6v_sealed_le8_cross_edge` (`61` pairs): `adaptive=51/61` (`10` misses, `102/122` exact / `20` abst / `0` wrong) vs `y5_default_adaptive=61/61` (explicit `edge_count`/`out_degree_sorted` in Y5 menu) vs `random=25/61`.
  - Separate `after_reveal_repair` on `131` 6v misses: `70` repaired, `61` still unrepaired.
  - Controls: `ctrl_old_question_suffices` `8/8` (`0` extensions); `ctrl_no_allowed_change_works` `0` adopted; `ctrl_permission_denied_new_obs` `16/16` refused; `ctrl_not_worth_acquisition_cost` `16/16` declined.
  - Independent replay: `600/600` joint-Krylov `Fraction` certs (`0` mismatches), `7,384` explicit DFS walk-tuple evaluations (`0` mismatches), `10/10` mutations rejected fail-closed.

## Honest Caveats Ready for Comparison
1. `target_3step_simple_paths_from_root` proved unanimous (`100%`) even on unresolved pairs (determined by `L0` inclusion-exclusion on loopless digraphs); `edge_count` and `out_degree_sorted` genuinely competed.
2. Simulated walk queries do not imply physical sensors exist.
3. Frozen 5v-trained menu generalized `100%` on 5v holdout (`64/64`) but missed `131/536` (`24.4%`) on 6v `<=8` edges (`10/61` cross-edge), honestly exposing the 5v -> 6v OOD language-extension gap.

## Ready for Second File
Freeze is complete and ready for the Phase Z comparison material once verified by clean-clone reproduction.
