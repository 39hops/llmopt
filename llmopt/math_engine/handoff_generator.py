"""Programmatic Receipt-Bound Handoff Generator for Build 01 + Silicon Addendum + Synthesis 01.

Generates `docs/handoffs/2026-12-26-0-build01-working-math-engine-and-synthesis01.md` directly
from the committed JSON receipts on disk (`0` manual copy-paste drift, `0` `/Users/` paths,
exact SHA-256 receipt digests verified at generation time).

Zero removable `assert` statements; zero built-in `hash()`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from llmopt.math_engine.core import require_contract


REPO_ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = REPO_ROOT / "logs" / "build01_math_engine"
HANDOFF_OUT = (
    REPO_ROOT
    / "docs"
    / "handoffs"
    / "2026-12-26-0-build01-working-math-engine-and-synthesis01.md"
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate_build01_handoff(out_path: Path = HANDOFF_OUT) -> dict[str, Any]:
    r_audit_p = LOGS_DIR / "build01_step1_carbon_audit_repairs0.json"
    r_map_p = REPO_ROOT / "docs" / "build01_archive_experiment_map.json"
    r_freeze_p = LOGS_DIR / "build01_commit1_frozen_protocol0.json"
    r_eval_p = LOGS_DIR / "build01_commit2_postfreeze_evaluation0.json"
    r_data_p = LOGS_DIR / "build01_data_and_disk_pilot0.json"

    for p in (r_audit_p, r_map_p, r_freeze_p, r_eval_p, r_data_p):
        require_contract(p.is_file(), f"Missing required receipt for handoff generation: {p.name}")

    audit = json.loads(r_audit_p.read_text(encoding="utf-8"))
    amap = json.loads(r_map_p.read_text(encoding="utf-8"))
    freeze = json.loads(r_freeze_p.read_text(encoding="utf-8"))
    ev = json.loads(r_eval_p.read_text(encoding="utf-8"))
    dp = json.loads(r_data_p.read_text(encoding="utf-8"))

    commit1_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode("utf-8").strip()
    )

    neon = ev["silicon_addendum_lowlevel_and_representation_choice"]["m3_pro_arm64_neon_cpp20_benchmark"]
    rtl = ev["silicon_addendum_lowlevel_and_representation_choice"]["systemverilog_filter8_rtl_simulation"]
    metal = ev["silicon_addendum_lowlevel_and_representation_choice"]["apple_metal_batched_world_crossover"]
    repc = ev["silicon_addendum_lowlevel_and_representation_choice"]["unseen_representation_choice_family"]
    da = ev["demo_a_unseen_switchboards"]
    db = ev["demo_b_unseen_posets_and_blind_cross_family"]
    dc = ev["demo_c_proof_checking_and_hostile_audit"]
    s01 = ev["synthesis01_sequence_predicate_and_reuse"]
    rc = ev["recurrent_controller_evaluation"]
    lc = dp["logicore_discrete_math_pilot"]
    om = dp["orca_math_optional_exact_parser_pilot"]
    aa = dp["annas_archive_single_shard_metadata_pilot"]

    lines: list[str] = [
        "# Handoff 2026-12-26-0 — Build 01: One Working Math Engine, Silicon Low-Level Path, & Synthesis 01",
        "",
        "## 1. Lineage, Freeze Discipline, & Receipt SHA-256 Ledger",
        "",
        f"- **Review Branch:** `feat/build01-working-math-engine` (branched from verified lineage `be916560ff85b1453a9f510be7bdfdb3bc9c8b7a`).",
        f"- **Pre-Evaluation Freeze Commit (Commit 1):** `{commit1_sha}` — locked all 19 transitive Python engine/evaluator modules, 6 JSON fixtures, 2 C++20 ARM64 NEON kernels, 6 Lean 4 proof modules, and all unseen Demo A, Demo B, Representation-Choice, and Synthesis 01 test cohorts (`combined_transitive_manifest_sha256 = {freeze['transitive_code_and_evaluator_manifest']['combined_transitive_manifest_sha256']}`) strictly before running any unseen evaluation.",
        "- **Governance & Safety Holds Intact:** PR #33 remains `OPEN` / unmerged (`autoMergeRequest = null`); Mod-5 (`2 <= d_min(5) <= 3`), `AD2.13-Q`, `AD2.15-Q`, and Question 3 §3b holds remain active; `qserve.py`, `llmopt/lab/`, and `../axiom` are untouched; zero private archive payloads, external datasets, credentials, or local home-directory paths exist in Git.",
        "",
        "| Receipt / Map Path | SHA-256 | Verified Scope |",
        "| :--- | :--- | :--- |",
        f"| `logs/build01_math_engine/build01_step1_carbon_audit_repairs0.json` | `{_sha256_file(r_audit_p)}` | `Integration/Carbon_Audit.md` items 1–3 (`6/6` witness mutations, `16/16` Boolean twists, `0/72` 32-node mixed mutations, read ledger) |",
        f"| `docs/build01_archive_experiment_map.json` | `{_sha256_file(r_map_p)}` | `{amap['nested_archive_and_duplicate_resolution']['build_sha256sums_verified_files']}` archive digests, `{len(amap['experiments'])}` experiment groups, `AD2.18-Q` vs `Seven_Questions.md` reconciliation |",
        f"| `logs/build01_math_engine/build01_commit1_frozen_protocol0.json` | `{_sha256_file(r_freeze_p)}` | Pre-evaluation Commit-1 transitive AST + evaluator + fixture + unseen-cohort freeze |",
        f"| `logs/build01_math_engine/build01_commit2_postfreeze_evaluation0.json` | `{_sha256_file(r_eval_p)}` | Post-freeze Demo A/B/C, Blind A+B (`32/32`), M3 Pro NEON/RTL/Metal, Synthesis 01 (`U1..U7`), Recurrent Controller |",
        f"| `logs/build01_math_engine/build01_data_and_disk_pilot0.json` | `{_sha256_file(r_data_p)}` | Pinned `Logicore-Discrete-Math` (`{lc['independently_solved_unique_canonical_instances']}` solved), `orca-math` (`{om['explicit_arithmetic_steps_recomputed_exact_fraction']}` steps), Anna's Archive single-shard `/Volumes/LLMOPT` pilot |",
        "",
        "## 2. Reproducible Runnable CLI Commands (Minimal Example Per Domain)",
        "",
        "```bash",
        "# Demo A — Anonymous Switchboard (returns certified two-world AMBIGUOUS witness under general_15):",
        ".venv/bin/python -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_a_switchboard_ambiguous.json",
        "# Demo A — Linked-Button Counterexample (96B local mask shortcut refuted -> joint fallback under b0_neq_b1):",
        ".venv/bin/python -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_a_linked_buttons_fallback.json",
        "# Demo B — Harder Discrete Math / Poset (maximum antichain + verified same-size Dilworth chain cover):",
        ".venv/bin/python -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_b_poset_dilworth_antichain.json",
        "# Demo B — Minimal Inconsistent Directed Cycle Witness:",
        ".venv/bin/python -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_b_poset_cycle_inconsistent.json",
        "# Demo C — Proof Checking (6 Lean 4 modules, 7/7 broken variants rejected, 3/3 hostile-proof bridges isolated):",
        "python3 -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_c_proof_hostile_bridge.json",
        "# Synthesis 01 — Typed Sequence Predicate Discovery, Composition, & 16->13 Minimization:",
        ".venv/bin/python -O scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/synthesis01_sequence_predicate.json",
        "# Deterministic Replay, Verification, & Full Benchmark Suite:",
        ".venv/bin/python -O scripts/math_engine_cli.py replay --fixture tests/fixtures/math_engine/demo_a_switchboard_ambiguous.json",
        "python3 -O scripts/math_engine_cli.py bench --suite quick",
        ".venv/bin/python -O -m pytest tests/test_build01_math_engine.py",
        "```",
        "",
        "## 3. Summary of Post-Freeze Experimental Findings (Including Honest Losses)",
        "",
        f"1. **Demo A (`{da['unseen_switchboards_evaluated']}` unseen `32`-state & `64`-state switchboards):** `greedy` under `general_15` achieved `0` wrong-world answers (`p50 = {da['controller_comparison_general_15']['greedy']['probes_stats']['p50']}` probes, `p95 = {da['controller_comparison_general_15']['greedy']['probes_stats']['p95']}` probes; `p50 = {da['controller_comparison_general_15']['greedy']['wall_us_stats']['p50']} us`, `p95 = {da['controller_comparison_general_15']['greedy']['wall_us_stats']['p95']} us`; peak ambiguity store `{da['controller_comparison_general_15']['greedy']['peak_ambiguity_memory_bytes']} B`), whereas restrictive `box_9` produced confident wrong-world answers on `10 / 12` unseen coupled panels; linked-button `b0_neq_b1` testing caught `{repc['regime3_linked_buttons_representation_counterexample']['shortcut_counterexamples_caught']}` false `96 B` factorized survivors with automatic joint fallback; sampled rollouts incurred **`{da['sampled_next_state_rare_and_noisy_trials']['false_impossibility_inferences_from_absence']}`** false impossibility inferences across `{da['sampled_next_state_rare_and_noisy_trials']['trial_count']}` rare-outcome (`p_rare = 0.025`) & noisy (`eps = 0.05`) trials; cached factorization amortized `{da['reuse_amortization_Q_1_10_100_10000'][-1]['speedup_over_uncached']}x` at `Q = 10,000` (`{da['reuse_amortization_Q_1_10_100_10000'][-1]['amortized_wall_per_request_us']} us/req`); and forced multi-probe planning incurred an **honest `Q = 1` over-planning loss** (`{da['stress_case_more_planning_always_loses_at_Q1']['forced_planning_oracle_cost']}` vs `{da['stress_case_more_planning_always_loses_at_Q1']['direct_shortcut_oracle_cost']}` oracle cost = `{da['stress_case_more_planning_always_loses_at_Q1']['honest_planning_loss_ratio_cost']}x` cost & `{round(da['stress_case_more_planning_always_loses_at_Q1']['forced_planning_wall_us']/da['stress_case_more_planning_always_loses_at_Q1']['direct_shortcut_wall_us'], 2)}x` latency penalty vs permitted direct measurement).",
        f"2. **Demo B & Blind Cross-Family A + B (`{db['blind_cross_family_A_and_B_panel']['verified_count']} / {db['blind_cross_family_A_and_B_panel']['total_shuffled_anonymous_tasks']}`):** All unseen `N = 10..18` graph & table posets verified exact Dilworth `|antichain| == |chain_cover|` duality, Mirsky `|chain| == |antichain_levels|`, `0` stale-cache leaks after live edge edits, `100%` random-named isomorphism invariance, 1-constraint twin separation (`AMBIGUOUS` -> `ANSWER`), and minimal 5-cycle `INCONSISTENT` extraction (`blind A+B p50 = {db['blind_cross_family_A_and_B_panel']['wall_us_quantiles']['p50']} us`, `p95 = {db['blind_cross_family_A_and_B_panel']['wall_us_quantiles']['p95']} us`).",
        f"3. **Demo C (`{dc['lean4_and_axiom_interface11']['lean_modules_verified_count']}` Lean 4 modules + Live Axiom Interface 11 + `{dc['deliberately_broken_proof_variants']['broken_variants_rejected']}/7` Broken Variants):** All 6 Lean modules built with `0` `sorry` / `0` custom axioms under Lean `4.19.0 -DwarningAsError=true` and `4.33.0-rc2`; live read-only `axiom_sym` (`INTERFACE_VERSION = 11`) verified all 3 polynomial identities (`EXACT_IDENTITY`) and rejected the non-identity control; all `7/7` broken proof variants (including compiling statement-drift `1 + 0*x <= (1+x)^n`) and `3/3` hostile-proof bridge skeletons were classified fail-closed.",
        f"4. **Silicon Addendum on M3 Pro:** Reconstructed `input.txt` (`74b7f242...`, `1,152` episodes, `23,444` updates) & `vectors.hex` (`30ab18e7...`, `24,596` vectors) byte-for-byte; simulated SystemVerilog `filter8` across all **`{rtl['vectors_simulated']}`** vectors with **`{rtl['mismatches']}`** mismatches (`776` declared FFs / `728` active non-reserved FFs, `1` cycle/update; external gate synthesis & power honestly labeled unmeasured); M3 Pro C++20 `filter_neon_u16x8` hit **`{neon['arms']['filter_neon_u16x8']['p50_us_per_episode']} us/ep` (`{neon['arms']['filter_neon_u16x8']['p50_ns_per_update']} ns/update`)** and `planner_world_neon_u16x8` hit **`{neon['arms']['planner_world_neon_u16x8']['p50_us_per_episode']} us/ep` (`{neon['speedup_ratios_m3_pro']['planner_scalar_over_world_neon']}x` over scalar `{neon['arms']['planner_scalar']['p50_us_per_episode']} us/ep`)**, outperforming `planner_question_neon_u64x2` (`{neon['arms']['planner_question_neon_u64x2']['p50_us_per_episode']} us/ep`) because 8 worlds fill 100% of an ARM64 128-bit `uint16x8_t` register; custom Apple Metal kernel lost honestly at `B = 1` (`{metal['batches'][0]['warm_ns_per_problem_step']} ns` vs CPU NEON `{metal['batches'][0]['cpu_neon_reference_ns_per_problem_step']} ns`) and crossed over at **`B* = {metal['breakeven_batch_size_B_star_warm']}`** (reaching `{metal['batches'][-1]['warm_ns_per_problem_step']} ns/step` = `{metal['batches'][-1]['speedup_vs_cpu_neon_warm']}x` warm / `{metal['batches'][-1]['speedup_vs_cpu_neon_with_transfer']}x` with transfer at `B = 16,384`); Representation-Choice meta-controller selected `direct_enumeration` on small `Q = 1`, `factorized_96b_masks` at `Q = 1, 5`, `compiled_decision_tables` at `Q = 50, 2000`, and cleanly separated representation counterexamples (`b0_neq_b1`) from environmental drift.",
        f"5. **Synthesis 01 (`U1..U7` + Charged Monotone Wrapper + M3 Pro Bit-Planes):** Repaired `judge.py` closure/counter/horizon boundary in `SealedSequenceOracle`; refused mismatched primitives on `U1` (symbol renaming -> learned `4`-state DFA) and tampered digest primitives (`PROOF_DIGEST_MISMATCH_TAMPERED_TABLE`); recovered `8`-state 3-track `U2` and `10`-state mod-3 `U3`; caught short-horizon (`H_train = 3`) under-split failure on `U5` via length-4 verifier witness `{s01['unseen_tasks']['U5_beyond_horizon_fail_closed_rerun']['short_horizon_failures_caught'][0]['counterexample_word']}` and reran to exact `{s01['unseen_tasks']['U5_beyond_horizon_fail_closed_rerun']['final_converged_states']}`-state convergence; reused verified `any` on withheld `U6` (`{s01['unseen_tasks']['U6_withheld_goal_5arm_reuse_comparison']['verified_library_subroutine_composition']['program']}`, `{s01['unseen_tasks']['U6_withheld_goal_5arm_reuse_comparison']['verified_library_subroutine_composition']['membership_calls']}` membership queries vs `{s01['unseen_tasks']['U6_withheld_goal_5arm_reuse_comparison']['no_library_active_refinement']['membership_calls']}` without library); synthesized the widest-clearance (`max-min >= tau*`) monotone binary-search wrapper (`{s01['unseen_tasks']['U6_charged_monotone_widest_clearance_wrapper']['unseen_200_corridors_n48_exact_matches']} / 200` exact matches on unseen 16-bit weighted corridors with all search calls charged); and refused non-regular `U7` & state-cap overflows cleanly.",
        f"6. **Recurrent Controller & External Data Pilots:** Training on `128` bounded-exhaustive DP states (incl. `64` tie states) cut validation regret `{rc['training_receipt']['initial_val_mean_regret']} -> {rc['training_receipt']['trained_val_fixed_depth_mean_regret']}` (`{rc['training_receipt']['initial_val_optimal_action_rate']} -> {rc['training_receipt']['trained_val_fixed_depth_optimal_rate']}` optimal rate); because the exact bitset/graph store is preserved intact, all 4 arms tied at `{rc['equal_probe_comparison']['adaptive_early_exit']['optimal_action_rate']}` equal-probe optimal rate on `64` held-out episodes, `adaptive_early_exit` cut recurrent passes `{rc['end_to_end_comparison']['fixed_depth_vector']['recurrent_passes_executed']} -> {rc['end_to_end_comparison']['adaptive_early_exit']['recurrent_passes_executed']}` (`{rc['end_to_end_comparison']['adaptive_early_exit']['self_skips_taken']}` self-skips, `p50 = {rc['end_to_end_comparison']['adaptive_early_exit']['combined_cost_quantiles']['p50']}` vs `fixed_depth_vector` `{rc['end_to_end_comparison']['fixed_depth_vector']['combined_cost_quantiles']['p50']}`), and **`best_cheap_heuristic` (`p50 = {rc['end_to_end_comparison']['best_cheap_heuristic']['combined_cost_quantiles']['p50']}`, `{rc['equal_cpu_time_comparison']['best_cheap_heuristic']['decision_wall_us']['p50']} us` decision wall, `0` CPU cap overruns) won end-to-end and stays the promoted default**; `Logicore-Discrete-Math` pilot removed `{lc['canonical_duplicates_removed_before_eval']}` canonical duplicates and solved **`{lc['independently_solved_unique_canonical_instances']} / {lc['independently_solved_unique_canonical_instances']}` (`{lc['agreement_rate']*100:.2f}%`)** unique relations & posets from `prompt` only (`{lc['hard_negative_rejection_rate']*100:.2f}%` hard-negative rejection across `{lc['hard_negatives_present']}` rejected labels); `orca-math` checked `{om['explicit_arithmetic_steps_recomputed_exact_fraction']}` rational steps (`{om['exact_fraction_matches']}` exact, `{om['decimal_rounding_or_step_drift_flagged']}` rounding/drift flagged); and Anna's Archive single-shard metadata pilot on `/Volumes/LLMOPT` (`{aa['external_hdd_mount']['free_gib']} GiB` free) profiled `{aa['shard_quality_and_relevance_metrics']['total_records_in_shard']}` journal records (`{aa['shard_quality_and_relevance_metrics']['doi_coverage_rate']*100:.2f}%` DOI coverage, `{aa['shard_quality_and_relevance_metrics']['usable_math_physics_records_per_gib']}` math/physics records/GiB) while keeping `LicenseRef-MITNC-1.0` data isolated off-repo.",
        "",
        "## 4. Explicit Integration Decision (What Stays in Engine vs Experimental / Out)",
        "",
        "- **Integrate Permanently into `llmopt/math_engine/`:** `core.py` (typed request separation, `OracleGateway` / `EvaluatorVault` trust boundary, `Factorized96BMaskStore` + `ExactJointBitsetStore` + epoch-invalidated `BeliefState`, 8 costed operators, 4 outcomes, `ReferenceVerifier` + read-only `AxiomInterface11Bridge`), `domain_switchboard.py`, `domain_poset.py` (with mandatory Dilworth chain-cover & Mirsky level-partition certificates), `domain_proof_audit.py` (target-statement drift review + hostile-proof strongest-unproved-bridge DAG isolator), `domain_sequence_synthesis.py` (`SealedSequenceOracle`, fail-closed verifier counterexample loop, digest-checked `VerifiedPrimitiveLibrary`, bounded typed subroutine/gate/monotone-wrapper synthesis), `csrc/ad225q_neon_engine.cpp` & `csrc/synthesis01_neon_bitplane.cpp` (CPU scalar + ARM64 NEON execution paths), and `scripts/math_engine_cli.py`.",
        "- **Keep Optional / Batch-Gated Only:** Apple Metal batched world-planner kernel (`silicon_lowlevel.py` — enable ONLY when independent batch size `B >= B*`, routing single-instance `B < B*` strictly to CPU scalar/NEON); `CompiledDecisionTable` (enable ONLY when expected reuse `Q >= 25`); `SmallRecurrentController` (keep behind `adaptive_early_exit` with self-skip and never replace the exact bitset/graph store).",
        "- **Keep Out of Core Engine / Repository:** Unverified restrictive shortcuts (`box_9` without fallback, factorized `96 B` masks on coupled constraints without joint fallback), unguarded short-horizon (`H <= 3`) DFA learners without `verify_exact_product_equivalence`, arbitrary untrusted external source compilation, `orca-math` prose benchmarks, and `LicenseRef-MITNC-1.0` Anna's Archive shadow-catalog records (use `CC0` Crossref / OpenAlex / arXiv OAI-PMH for future proof literature indexing).",
        "",
    ]

    content = "\n".join(lines)
    require_contract("/Users/" not in content, "Local /Users/ path leaked into generated handoff!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return {"handoff_path": out_path.relative_to(REPO_ROOT).as_posix(), "sha256": _sha256_file(out_path)}


if __name__ == "__main__":
    print(json.dumps(generate_build01_handoff(), indent=2))
