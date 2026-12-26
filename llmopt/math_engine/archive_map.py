"""Build 01 Step 2 — Machine-Readable Archive-to-Repository Experiment Map (`docs/build01_archive_experiment_map.json`).

Maps every study and nested replay archive in the Build 01 historical collection to:
  `source_paths`, `runnable_entrypoints`, `test_commands`, `verifier`, `input_contract`,
  `measured_cost`, `scope_limits`, `dependencies`, `historical_defects`, and `status` in
  `{"integrated", "reusable", "rejected", "superseded", "missing", "pending"}`.

Also performs byte-digest nested archive resolution (`BUILD_SHA256SUMS.txt`, `Inventory.csv`,
`ZIP_members.csv`, `Reading_copies.csv`, `Integration/Added.csv`) when `--verify-private-archive`
is passed, keeping all private archive paths, raw prose, and datasets strictly outside Git!

Specifically reconciles `AD2.18-Q` (`phase_ad_followup22` / `23b`) with `Seven_Questions.md` /
`Section_3b_Repair.md` (`15_Clock_and_repairs` / `phase_ad_followup23a`), `AD2.20-Q`, and `Phase 7`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP_OUT = REPO_ROOT / "docs" / "build01_archive_experiment_map.json"
ALLOWED_STATUSES = {"integrated", "reusable", "rejected", "superseded", "missing", "pending"}
LOCAL_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9._-]+")


class ArchiveMapError(ValueError):
    """Fail-closed archive map verification error."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ArchiveMapError(msg)


def _build_experiment_entries() -> list[dict[str, Any]]:
    return [
        {
            "experiment_id": "ARC_00_INDEX_AND_AC_AUDIT_REPAIRS",
            "archive_group": "Research/00_Index",
            "archive_artifacts": [
                {"logical_path": "Research/00_Index/Implementation_review.md", "sha256": "947f8ca1c002a33e710aabcfbaa676a8ef788bb3efcef00338d2483c02572752", "role": "audit_findings"},
                {"logical_path": "Research/00_Index/Carbon_Catchup.md", "sha256": "eea3079cf09e08973c57ec661e1ad7ab3df686e6b98b8c8b7354dfd8f0df49ab", "role": "relay_and_duplicate_alias"},
                {"logical_path": "Research/00_Index/Mod31_Diagnosis.md", "sha256": "4d73e67935401ee6f970f6e6ea1d87775d874dccdc2dd9b749c790cbb0a27eb4", "role": "diagnosis_and_duplicate_alias"},
                {"logical_path": "Research/00_Index/ac8_regression.py", "sha256": "da1c452e653eced481e625d5f0512578d53009f8add7bcf909a9805775ec4776", "role": "replay_regression"},
                {"logical_path": "Research/00_Index/branch_map.csv", "sha256": "c9b07613b8eaee07e522c79a53e9823421c857dadaf9520e93ca3f1c682a24a8", "role": "lineage_manifest"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad0_evidence_repairs.py",
                "llmopt/weightspace/phase_ad1_independent_demeaning.py",
                "llmopt/weightspace/phase_ad2_interaction_study.py",
                "llmopt/weightspace/phase_ad3_suffix_sum_compiler.py",
                "llmopt/weightspace/phase_ad9_permanent_coverage_inventory.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad0_evidence_repairs",
                "python3 scripts/verify_coverage_inventory.py",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad0_to_ad3.py tests/test_phase_ad4_to_ad9.py",
            ],
            "verifier": "scripts/verify_coverage_inventory.py + scratch/leancheck/PhaseAD3CenteringProofs.lean (Lean 4)",
            "input_contract": "Phase AB/AC JSON receipts, 3-node graph 10/14 counterfactuals, Mod-31 centered logit matrices",
            "measured_cost": "O(d * n log n) exact suffix-sum double-centering compiler (~0.18 ms at n=31, d=48); inventory gate < 0.4 s",
            "scope_limits": "Repairs Phase AC reporting/leakage defects; does not retroactively rewrite locked historical AC receipts",
            "dependencies": ["Python 3.10+", "NumPy", "Lean 4 (PhaseAD3CenteringProofs)"],
            "historical_defects": [
                "AC6 Mod-31 50% prose label was actually 372/496 = 75.0% unordered (720/961 ordered)",
                "AC8 OR condition leaked simulated ground truth on 3-node graphs 10 and 14",
                "AC9 conflated 16/16 1-row axiom_sym checks with 64/64 local temp C++ checks; AC12 supplied 5 oracle fields",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_01_FOUNDATIONS_PHASES_I_K_L_M_O_R",
            "archive_group": "Research/01_Foundations",
            "archive_artifacts": [
                {"logical_path": "Research/01_Foundations/R/phase_r_adjoint_check.py", "sha256": "00e7ced9abb6025e914db76f459c3dda13c5afe0228a67d4bff994156ccd1140", "role": "replay_script"},
                {"logical_path": "Research/01_Foundations/R/phase_r_precision_checks.py", "sha256": "bc19122922dc377aa80fb3a4bf77035458db0790c6f204184c3fe8833ce58aff", "role": "replay_script"},
            ],
            "source_paths": [
                "llmopt/weightspace/adaptive_geometry_and_superposition.py",
                "llmopt/weightspace/bidirectional_search_and_adjoint.py",
                "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py",
                "llmopt/weightspace/cad_mod3_quotient_irka_and_bounds.py",
                "llmopt/weightspace/functional_quotient_bounds_and_lean_m.py",
                "llmopt/weightspace/phase_o_reconciliation_general_bpl_and_lean158.py",
                "llmopt/weightspace/phase_r_reconciliation_global_precision_and_mobius.py",
            ],
            "runnable_entrypoints": [
                "python3 scripts/study_phase_m_quotient_and_lean.py",
                "python3 scripts/study_phase_o_reconciliation.py",
                "python3 scripts/study_phase_r_reconciliation.py",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_o_certified_engine_info_repair_and_emergence.py tests/test_phase_r_compositional_precision_multiscale_and_quotients.py",
            ],
            "verifier": "Python exact rational/interval checks + scratch/leancheck/Certs.lean",
            "input_contract": "Finite algebraic operators, resistor/Schur networks, Mobius/precision state transitions",
            "measured_cost": "Sub-second pure-Python pytest verification per foundation module",
            "scope_limits": "Early Phases A-B lack dedicated test_phase_a/b files; Phases C-R lack per-claim SHA-256 JSON ledgers (tracked in CLM_GAP_LEGACY_PHASES_C_TO_R_UNAUDITED_CLAIMS)",
            "dependencies": ["Python 3.10+", "NumPy", "SymPy (fork-isolated where applicable)"],
            "historical_defects": [
                "Phases A-B omitted dedicated pytest suites; Phases C-R predated SHA-256 claim ledgers introduced in Phase S/T",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_02_SEARCH_PHASE_S_FRACTAL_PRIOR_NEGATIVE",
            "archive_group": "Research/02_Search/S",
            "archive_artifacts": [
                {"logical_path": "Research/02_Search/S/fractal_decoder.py", "sha256": "548a2086c9e452f831b3b192ee667278eea185477142d891555b1d8d35479d1d", "role": "replay_script"},
                {"logical_path": "Research/02_Search/S/Phase_S_report.md", "sha256": "1f4b12fc177e2c87e5bb645068b287350f53e49afa75ce974d36001ad26332d1", "role": "findings_doc"},
            ],
            "source_paths": [
                "llmopt/weightspace/fractal_weight_prior_and_spectral_controls.py",
                "llmopt/weightspace/phase_s_audit_repro_and_precision_geometry.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.fractal_weight_prior_and_spectral_controls",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_s_audit_fractal_dynamics_reuse_and_mod5.py",
            ],
            "verifier": "Spectral-norm-matched negative-control paired evaluation + docs/phase_s_t_claim_ledger.json",
            "input_contract": "Mandelbrot/Julia escape-time weight initializations vs spectral-norm-matched Gaussian/orthogonal controls",
            "measured_cost": "CPU paired initialization & convergence benchmark (< 5 s)",
            "scope_limits": "Negative result retained permanently as a regression guard against uncalibrated structured priors",
            "dependencies": ["Python 3.10+", "NumPy"],
            "historical_defects": [
                "Phase S L99 prose residual error multiplier underestimated by 503.115x (withdrawn & superseded in Phase T0)",
                "Fractal escape-time weight prior failed to beat spectral-norm-matched controls (CLM_S2_FRACTAL_ESCAPE_PRIOR_NEGATIVE)",
            ],
            "status": "rejected",
        },
        {
            "experiment_id": "ARC_02_SEARCH_PHASES_S_T_U_V_W_MOD5_CENSUS_HOLD",
            "archive_group": "Research/02_Search/S..T + 08_Audits/PR33",
            "archive_artifacts": [
                {"logical_path": "Research/02_Search/T/phase_t_carbon_relay.md", "sha256": "a6e9aa028d5f66af0c7e3ae3221933777cd4d6016c37aadf4509ab3d57a43204", "role": "relay_doc"},
                {"logical_path": "Research/08_Audits/PR33/pr33_audit.md", "sha256": "e4779372c1e7624b161c902468b1bf564c6639ce3703cc5af445f400f4c446f6", "role": "audit_doc"},
                {"logical_path": "Research/08_Audits/PR33/pr33_phase_v_audit_and_w_review.md", "sha256": "d9a9c9784cf729e7c80957289843af07894d1a6b5016c5855b170e6f61c335a5", "role": "audit_doc"},
            ],
            "source_paths": [
                "llmopt/weightspace/mod5_exhaustive_10m_orbit_stream_and_lean_s.py",
                "llmopt/weightspace/phase_t_mod5_deep_114_and_20shard_replay.py",
                "llmopt/weightspace/phase_v9_checkable_proof_map.py",
                "llmopt/weightspace/phase_w0_audit_and_stage1_stream_replay.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_v9_checkable_proof_map",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_pr33_audit_regressions.py tests/test_pr33_audit_round2_regressions.py tests/test_phase_v9_checkable_proof_map.py",
            ],
            "verifier": "Standalone 0-solver-import Python integer checker + V9 16.9 KB second checker (15/15 mutations rejected)",
            "input_contract": "10,148,453 G_400 Stage-1 orbits (.ws1b 1.06 GB sparse stream) + 358 Stage-4 orbits (68,000 pairs)",
            "measured_cost": "474.6k orbits/s Stage-1 full stream replay; 0.268 s orbit-329 30,078-leaf second-checker pass",
            "scope_limits": "PR #33 (3678f11e) kept OPEN/unmerged with autoMergeRequest=null; computational Mod-5 promotion hold active (superseded algebraically by Lean 4 ModAddMinWidth.lean universal proof, which also keeps repository promotion on hold)",
            "dependencies": ["Python 3.10+"],
            "historical_defects": [
                "Early Stage-3 census lacked pre-multiplication __int128 overflow guard and strict anti-float/bool integer certificate schema (repaired in T/V0/PR #33 3678f11e)",
                "T3 candidate/refinement/ambiguity loops initially lacked one shared 1,100-check decrementing cap (repaired in 3678f11e)",
            ],
            "status": "pending",
        },
        {
            "experiment_id": "ARC_02_03_BUTTERFLY_METAL_AND_HAAR_REPAIR_U_V_W_Z_AA",
            "archive_group": "Research/02_Search/U + 03_Representation/V..W",
            "archive_artifacts": [
                {"logical_path": "Research/03_Representation/V/phase_v_carbon_bundle.zip", "sha256": "0242dc41f56b3c76e22705bf34a9110d9c22193a4a9e8632b9f9571233d0acd0", "role": "nested_zip"},
                {"logical_path": "Research/03_Representation/V/phase_v_review_and_w_bundle.zip", "sha256": "fb0f5b534a05c79ca5fda691f4501a954cb668e09700ce8548df7e4babff4f02", "role": "nested_zip"},
                {"logical_path": "Research/03_Representation/W/phase_w_carbon_bundle.zip", "sha256": "871b4979697e8f9379f8ce142800a0080d0995d4a46d516a8de754539f6661aa", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_u0_haar_repair_and_orientation.py",
                "llmopt/kernels/phase_paley_rotations_metal.py",
                "llmopt/weightspace/phase_w13_metal_butterfly_triad_ladder.py",
                "llmopt/kernels/phase_z14_real_metal_decode.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_u0_haar_repair_and_orientation",
                "python3 -m llmopt.weightspace.phase_w13_metal_butterfly_triad_ladder",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_u0_haar_repair.py tests/test_phase_v1_metal_butterfly.py tests/test_phase_v_w_audit_round2_regressions.py",
            ],
            "verifier": "Exact mt19937(77) 524,160-coeff disjoint-buffer parity (max_err 5.04e-7) + stride-1 5-word Jaccard + Holm-Bonferroni",
            "input_contract": "Disjoint-buffer Haar synthesis, .v1bfly single-checkpoint butterfly/Paley-12/W(12,9) Metal models",
            "measured_cost": "d=4096 Haar b64 155.47 us (22.97x); W12_k9_Metal_Transpose 0.563/0.608 ms vs Dense_INT4g64 0.626/0.722 ms at d=1024/1536",
            "scope_limits": "Apple Silicon M3 Pro Metal only (no NVIDIA extrapolation); d=256 3-way speed win and d=1024 quality CI honestly unclaimed",
            "dependencies": ["Python 3.10+", "MLX (Apple Metal)", "NumPy"],
            "historical_defects": [
                "T4 batch-64 Haar transform had input/output buffer aliasing (225.37 us permanently withdrawn in U0)",
                "V3/W13 5-word Jaccard upgraded in round-2 audit to exact stride-1 all-window Jaccard",
            ],
            "status": "reusable",
        },
        {
            "experiment_id": "ARC_03_W_BLIND_DISCOVERY_AND_KOOPMAN_SKIP_NEGATIVE",
            "archive_group": "Research/03_Representation/W..X",
            "archive_artifacts": [
                {"logical_path": "Research/03_Representation/W/phase_w_axiom_discovery.zip", "sha256": "81a860c3028b96b90b6c73a881cb6fa67b2a40d338325af61f8088b999d8ab9f", "role": "nested_zip_also_inside_v_and_w_bundles"},
                {"logical_path": "Research/03_Representation/W/phase_w_counterexample_loop.zip", "sha256": "0a2a1fe9a7f2c97d13f7cdcc316042ebf749420a8eb7c19caa6f836266ed922f", "role": "nested_zip_also_inside_v_and_w_bundles"},
                {"logical_path": "Research/03_Representation/W/phase_w_measurement_search.zip", "sha256": "ee7ae67b5c02516a8f691ef33570d423bde15c282e8c8dad9c7ff54a58624046", "role": "nested_zip_also_inside_v_and_w_bundles"},
                {"logical_path": "Research/03_Representation/W/phase_w_self_updating_operations.zip", "sha256": "4ac51ef82a77816dc0d808371beb525fa85fd99791d5b9620fb6c89129124897", "role": "nested_zip_also_inside_v_and_w_bundles"},
                {"logical_path": "Research/03_Representation/X/phase_x_bundle.zip", "sha256": "16f9e40cb83267c0714f85eeb96fa9cdaceaf005b5985661a9d532bc822e8468", "role": "nested_zip"},
                {"logical_path": "Research/03_Representation/X/phase_x_live_bundle.zip", "sha256": "27fc9500aa47896780630ec7b13ec738b2dd2ccf182eaa0c72568e1281fd2f94", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_w4_live_qwen_koopman_skipping.py",
                "llmopt/weightspace/phase_w16_blind_structure_proposer.py",
                "llmopt/weightspace/phase_w16_eca_replication_gate_ablations_and_rule136.py",
                "llmopt/weightspace/phase_x10_axiom_answer_checker.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_w16_eca_replication_gate_ablations_and_rule136",
                "python3 -m llmopt.weightspace.phase_x10_axiom_answer_checker",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_x0_audit_regressions.py tests/test_phase_x_studies.py",
            ],
            "verifier": "python3 -I clean-room proposer isolation + Axiom Interface 11 / deceptive-twin 4/4 rejection",
            "input_contract": "ECA Rule 136/30 trajectories, Qwen2.5-0.5B-Instruct-4bit greedy causal block verification",
            "measured_cost": "W16 Rule 136 cached direct rollout 0.0274 ms @ Q=1000 (13.55x over bit-parallel); W4 Prompt_Lookup_Ngram_k4 1.0575x vs Koopman 0.4434x loss",
            "scope_limits": "Parallel_Koopman_Forecast_k4 rejected for live LLM speculative decoding (low multi-step acceptance 6.08/63); route around Koopman when total cost loses",
            "dependencies": ["Python 3.10+", "MLX (optional for Qwen live bench)", "Axiom C++23 (optional read-only)"],
            "historical_defects": [
                "W4 Koopman draft lost wall time (0.4434x on 0.5B, 0.7772x on 30B-A3B); W12 separated 0 ms hand-derived vs 854-query kEDMD setup (Q*=1,823)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_04_MEASUREMENTS_Y5_Z1_Z2_DIGRAPH_SEPARATION",
            "archive_group": "Research/04_Measurements/Y..Z2",
            "archive_artifacts": [
                {"logical_path": "Research/04_Measurements/Y5/y5_replay.zip", "sha256": "c6f106a7ac36d68ee0bb505b95a881587fe09e94a42f9dde1f807233ead4eac5", "role": "nested_zip"},
                {"logical_path": "Research/04_Measurements/Y5/y5_extension_replay.zip", "sha256": "f54affce48eafbce8826d2ea4c5a8df9d8b479faca147cd22f8e93af6ce89f01", "role": "nested_zip"},
                {"logical_path": "Research/04_Measurements/Z/phase_z_after_freeze.zip", "sha256": "804fbe377af5226cfe02ef574d4ed12fc5a09be10d84c274c4f00031e31d3afd", "role": "nested_zip"},
                {"logical_path": "Research/04_Measurements/Z2/z2_replay.zip", "sha256": "23051fe8903166c4282498f3489f0bbd4a748edf6983307667acddada954b660", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_z0_y5_measurement_repair.py",
                "llmopt/weightspace/phase_z1_blind_proposer.py",
                "llmopt/weightspace/phase_z3_z4_z5_reconciliation_adaptive_and_closure.py",
                "llmopt/weightspace/phase_aa6_aa7_fourteen_timing_and_pricing.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_z3_z4_z5_reconciliation_adaptive_and_closure",
                "python3 -m llmopt.weightspace.phase_aa6_aa7_fourteen_timing_and_pricing",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_z0_audit_repairs.py tests/test_phase_z_precomparison.py tests/test_phase_z_full_relay.py",
            ],
            "verifier": "Exact integer adjacency/Hadamard walk evaluator + rational generating-function P(z)/Q(z) Padovan/Skolem checker + Lean 4 PAA_CERT_3",
            "input_contract": "Rooted directed graphs (5v train/holdout, 6v <=8e 536 collision pairs, 6v_9e=48)",
            "measured_cost": "Z1 8 frozen ASTs (992 B) evaluate 536 6v pairs in < 0.25 s; rational GF difference check < 50 ms across 14 residual pairs",
            "scope_limits": "Historical Y5 unblinded pilot superseded by Z0/Z1; Z2 2 training-picked formulas scored 0/3 on holdout and learned 20->19 grammar edit (15/22) tied random length-7 formulas (15.33/22)",
            "dependencies": ["Python 3.10+", "NumPy"],
            "historical_defects": [
                "Historical Y5 had INPUT_TARGET_OVERLAP, non-empty fallback when [] passed, and unsealed pre-reveal log (superseded by Z0 repair)",
            ],
            "status": "superseded",
        },
        {
            "experiment_id": "ARC_05_MEMORY_AA_AA3_CUBIC_M07_AND_AB_AB7",
            "archive_group": "Research/05_Memory/AA..M07",
            "archive_artifacts": [
                {"logical_path": "Research/05_Memory/AA/aa_replay.zip", "sha256": "871a8c5eb0abacc223f93b6fea980c70d29357a3792b3fdb6f80c402dbce4559", "role": "nested_zip"},
                {"logical_path": "Research/05_Memory/AA3/aa3_replay.zip", "sha256": "13f13bb68c1a05071ea9d4f78159562f47c741ef72a44f2a8fad35265f5900f8", "role": "nested_zip"},
                {"logical_path": "Research/05_Memory/Cubic/cubic_replay.zip", "sha256": "50eb04753931926a2b02f908cb056d21e704fa09797b51f8af654c61abd61291", "role": "nested_zip"},
                {"logical_path": "Research/05_Memory/M07/m07_and_math_replay.zip", "sha256": "8ff0802d06eee85f794859110d2fd2cd4f97b7a6059b421b5ba8e41ccd763a1b", "role": "nested_zip"},
                {"logical_path": "Research/05_Memory/AB/phase_ab_after_freeze.zip", "sha256": "90b6aa84be1fbbb71a3a49d376acd12f082361c9d9a4493e474441685ed9811e", "role": "nested_zip"},
                {"logical_path": "Research/05_Memory/AB7/ab7_extension.zip", "sha256": "bae8ad51f87166bb56135844806c62b766b9dffe689f07a29791a74a9ed5f19d", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_aa3_conditional_memory_and_switching.py",
                "llmopt/weightspace/phase_aa12_executable_lean_axiom_checks.py",
                "llmopt/weightspace/phase_ab1_to_ab5_memory_and_regimes.py",
                "llmopt/weightspace/phase_ab6_to_ab10_instruments_and_programs.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_aa12_executable_lean_axiom_checks",
                "python3 -m llmopt.weightspace.phase_ab6_to_ab10_instruments_and_programs",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_aa0_audit_repairs.py tests/test_phase_aa_full_relay.py tests/test_phase_ab1_to_ab5.py tests/test_phase_ab6_to_ab10.py",
            ],
            "verifier": "2^128 outward interval Jacobian rank certifier + Faddeev-LeVerrier mod-911 Frobenius irreducibility + Lean 4 PAA_CERT_1..8",
            "input_contract": "48-unit opaque RNNs (M_00..M_11, E_00..E_05) and 4-sensor hidden-mode switching setups",
            "measured_cost": "10D predictive Krylov cuts conditional-gate KL 11x-36x at 0.12x-0.14x FLOPs; AB7 20-query reversibility test cuts discovery cost 2.69M -> 1.69M",
            "scope_limits": "M_07 6-scalar predictor is approximate only (exact neighborhood rank m >= 48); AA3 16 B packed CPU replay is 12.3x slower (memory-only); raw cubic M^3=M+I RNN init loses to orthogonal/3-cycle",
            "dependencies": ["Python 3.10+", "NumPy", "Lean 4", "C++23 ASan+UBSan"],
            "historical_defects": [
                "AA pre-comparison blind pass missed M_07 (partial_FN=1) and blew up on M_08 (27.26 KL) — preserved intact",
                "AB7 palindromic mirror rule fails optimality on directed switches (3/29 cheapest); initial directed replay inverse-gather bug fixed in ab7_extension",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_06_PROOFS_MODULAR_WIDTH_SKIP_AND_BIASFREE_LEAN4",
            "archive_group": "Research/06_Proofs + 08_Audits/External",
            "archive_artifacts": [
                {"logical_path": "Research/06_Proofs/AB12/AB12_Universal.lean", "sha256": "e42f60b2aa737b3bc1b81863fbe9d3a496359cbe6cb6ecb4727d063b8665068c", "role": "lean_proof"},
                {"logical_path": "Research/06_Proofs/AB12/AB12_PriorityWidth_replay.zip", "sha256": "5f78fa37efec3f2586ef14d77957dbf6fef31e4dce48ff8c096d9195a89f456c", "role": "nested_zip"},
                {"logical_path": "Research/06_Proofs/Bias_free/BiasFree_replay.zip", "sha256": "4a5048f19b7e05edacaff81083591fd2adb7c27249d6e6d4c008b7c1080c6620", "role": "nested_zip"},
                {"logical_path": "Research/08_Audits/External/Fable_review.md", "sha256": "2e0cde79f99957ad0dfe24fb3a1493c0416bc08665ebae5833122d5887a31705", "role": "external_review"},
            ],
            "source_paths": [
                "scratch/leancheck/ModAddMinWidth.lean",
                "scratch/leancheck/AB12_Universal.lean",
                "scratch/leancheck/ModAddWidthBridge.lean",
                "scratch/leancheck/PriorityWidth.lean",
                "scratch/leancheck/SkipOne.lean",
                "scratch/leancheck/SkipFour.lean",
                "scratch/leancheck/BiasFree.lean",
                "scratch/leancheck/SharedFour.lean",
                "scratch/leancheck/PhaseAC5RelatedTasks.lean",
            ],
            "runnable_entrypoints": [
                "python3 scripts/verify_width_claim_registry.py",
                "lake --dir scratch/leancheck build",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_mod_add_universal_width3_proof.py tests/test_mod_add_universal_width3_crossval.py tests/test_mod_add_sharpness_and_precision.py tests/test_phase_ac1_to_ac5.py",
            ],
            "verifier": "Lean 4 kernel (0 sorry, 0 custom axioms, bidirectional ModAddWidthBridge) + docs/mod_add_width_claim_registry.json",
            "input_contract": "1-hidden-layer ReLU networks with arbitrary learned left/right embeddings and affine multiclass readouts over Z_n",
            "measured_cost": "Full Lean 4 width proof suite compiles in < 12 s incremental / ~45 s cold",
            "scope_limits": "Repository promotion remains ON_HOLD pending external review; skip n in {7,9}, bias-free n in {5,6,7,9,15}, 3-operand mod-add [3,5], and Latin L_5 [2,3] remain still_open",
            "dependencies": ["Lean 4 (v4.33.0-rc2 / mathlib)"],
            "historical_defects": [
                "Draft Proposition 3.2 claimed skip width >= 2 for all n >= 3 (refuted at n=3 by SkipOne.minimum = 1)",
                "Weak maximizer membership y in argmax S collapses to width 0 (repaired via strict argmax & fixed-priority tie-breaking in PriorityWidth.lean)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_07_TRAINING_AC6_TO_AC63_AND_EVOLVED_OPT_NEGATIVE",
            "archive_group": "Research/07_Training",
            "archive_artifacts": [
                {"logical_path": "Research/07_Training/AC6/AC6_Replay.zip", "sha256": "300ab98cb7261c24e5be8cfdb55fa4688086602bf3bfe115a0915fa1297a2063", "role": "nested_zip"},
                {"logical_path": "Research/07_Training/AC61/AC61_Replay.zip", "sha256": "871b03acc70b3d81eb9c8da954af68458c1cb0afb8a61508c5d51aef73a2b0e9", "role": "nested_zip"},
                {"logical_path": "Research/07_Training/AC62/AC62_Replay.zip", "sha256": "a710f9209a96bff4646fd2b31cec5326778fa904c059ff418cc9030081be4d73", "role": "nested_zip_and_alias"},
                {"logical_path": "Research/07_Training/AC63_Diagnosis/carbon.py", "sha256": "4ff301e9a95b5531137653bce8f82a26960dfd2d514829c399856e5c450df63e", "role": "diagnosis_script"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ac6_ac7_training_margins_and_arithmetic.py",
                "llmopt/weightspace/phase_ad4_ad5_compression_and_optimizer_mechanism.py",
                "llmopt/weightspace/phase_ad_followup1_bias_and_locus_repairs.py",
                "llmopt/weightspace/phase_ad_followup3_audit_repairs_and_matched_fit.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup3_audit_repairs_and_matched_fit",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ac6_ac7.py tests/test_phase_ad_followup_ad21_ad23.py tests/test_phase_ad_followup_ad24_ad25.py",
            ],
            "verifier": "Exact Mod-p unseen-cell accuracy + double-centered readout identity + matched-100%-train-fit 6-locus ablation",
            "input_contract": "Mod-13/17/19/23/31 width-3..24 modular addition & tabular Latin completion training trajectories",
            "measured_cost": "Matched-fit Mod-31 6-locus ablation runs in ~4.2 s on CPU",
            "scope_limits": "AC6.2 symbolic optimizer rule rejected (0/30 primary transfer, 0/80 width-3 cold starts, 0/2,889 raw Mod-31 unseen cells without double-centering)",
            "dependencies": ["Python 3.10+", "NumPy"],
            "historical_defects": [
                "AC6.2 evolved rule succeeded on Mod-31 only after post-hoc row/column double-centering and inflated logits severely on 5/5 tabular tasks",
                "AD2 initial training_time_centered arm trained with B and evaluated without B (fixed via omit_B_throughout in followup1/followup3)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_10_READOUT_AD21_TO_AD29Q_PORT_AUTOMATA_AND_COMPLETIONS",
            "archive_group": "Research/10_Readout_and_laws + Integration/Recovered",
            "archive_artifacts": [
                {"logical_path": "Research/10_Readout_and_laws/AD21_AD23_Carbon.zip", "sha256": "5ac43de58b0ab4b584f0b75d7e8fa903b832d1dc52b3454409fc9f91b6a25d29", "role": "nested_zip"},
                {"logical_path": "Research/10_Readout_and_laws/AD24_AD25_Carbon.zip", "sha256": "6614717159e763b79e8fb93aeedd98826cd4b26581a4797d96c07960801cc7e2", "role": "nested_zip"},
                {"logical_path": "Integration/Recovered/Carbon_AD26Q_AD29Q.zip", "sha256": "fe0ece5b101434a0ba9c9fa25286c047016c708a0d1c2c356308cc8ee71a44b9", "role": "restored_replay_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup1_bias_and_locus_repairs.py",
                "llmopt/weightspace/phase_ad_followup3_audit_repairs_and_matched_fit.py",
                "llmopt/weightspace/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials.py",
                "llmopt/weightspace/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication.py",
                "llmopt/weightspace/phase_ad_followup6_layer_computation_discovery.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials",
                "python3 -m llmopt.weightspace.phase_ad_followup5_ad26q_to_ad29q_audit_and_replication",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad21_ad23.py tests/test_phase_ad_followup_ad24_ad25.py tests/test_phase_ad_followup_ad26q_to_ad29q.py",
            ],
            "verifier": "Two-world Latin-square solver + independent transcript verifier + Lean 4 PhaseAD29QPortAutomata.lean",
            "input_contract": "Partial Latin squares / quasigroups with cell or whole-equation queries; port automata over hidden finite groups",
            "measured_cost": "13,300 primary/control + 1,900 whole-equation AD2.5-Q trials replay in ~6.5 s; AD2.9-Q port quotient < 1.5 s",
            "scope_limits": "AD2.5-Q 14-feature cell policy loses to random whole equations (290/600 vs 310/600); AD2.8-Q exit-gate took 0 recurrent passes on 6,690/6,690 primary states",
            "dependencies": ["Python 3.10+", "NumPy", "Lean 4"],
            "historical_defects": [
                "followup2 Track B used unstable built-in hash(fid) and conflated degree-tension heuristic with completion disagreement (fixed in followup3)",
                "AD27Q_Findings.md L82 claimed 12 mod 8 == 0 on order-3 Z_24 intercalate edits (actually 12 mod 8 = 4; total stays 144 via compensating break/create)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_11_OBSERVER_AD210Q_TO_AD215Q_MONITORS_AND_STOPPING",
            "archive_group": "Research/11_Observer_and_memory + Integration/Recovered",
            "archive_artifacts": [
                {"logical_path": "Integration/Recovered/Carbon_AD210Q.zip", "sha256": "c7cb3267602e5c32e3cfaf514a410a9dffa3374037662f2c51d0bb94d11efd43", "role": "restored_replay_zip"},
                {"logical_path": "Integration/Recovered/Carbon_AD211Q.zip", "sha256": "695c070a613327c83b24fb359f0652775c7b28b7216e19ab86632173c9d11a51", "role": "restored_replay_zip"},
                {"logical_path": "Integration/Recovered/Carbon_AD212Q.zip", "sha256": "f2f111e39e937818e1be70d3d057f7481fa7e7b7edbbdc08afa5ca82f3227ac6", "role": "restored_replay_zip"},
                {"logical_path": "Research/11_Observer_and_memory/Carbon_AD213Q.zip", "sha256": "b4aa85f754c3e5c0bb5a97d3a26a2c1973122a88ecbf5f4eace0a3aa779d4711", "role": "nested_zip"},
                {"logical_path": "Research/11_Observer_and_memory/Carbon_AD214Q.zip", "sha256": "d3e1d57524c1631533686b037e804ec45f7519d32786ff2588943098a9b9b0ce", "role": "nested_zip"},
                {"logical_path": "Research/11_Observer_and_memory/Carbon_AD215Q.zip", "sha256": "b602249d6fce5ae926d703a9276ff52ecb1776f1f8c7c3faf59b1c4c925b2178", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup7_ad211q_audit_and_replication.py",
                "llmopt/weightspace/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale.py",
                "llmopt/weightspace/phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout.py",
                "llmopt/weightspace/phase_ad_followup15b_ad214q_archive_only_transfer.py",
                "llmopt/weightspace/phase_ad_followup18_ad215q_postinspection_verification_and_extensions.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup15b_ad214q_archive_only_transfer",
                "python3 -m llmopt.weightspace.phase_ad_followup18_ad215q_postinspection_verification_and_extensions",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py tests/test_phase_ad_followup_ad214q_and_ad215q.py tests/test_phase_ad_followup_ad215q_and_ad216q.py",
            ],
            "verifier": "6 dedicated Lean 4 modules (PhaseAD210Q..PhaseAD215Q*.lean) + 3^H-free morphic composition checker (338/338 at H=10^9)",
            "input_contract": "7,112 unique prefix transducers, 1-trit observation budgets, H=10^9 substitution word path monitors",
            "measured_cost": "Observable-consensus stopping saves 71.9% probes on solved targets; 338/338 H=10^9 morphic monitors evaluate in < 0.8 s",
            "scope_limits": "Stop-at-singleton unsafe in open worlds (32/48 stress false singletons); AD2.13 exact [21,24]/[42,51] covering optima and AD2.15 all-input 10^9 signed-counter minimum width remain still_open",
            "dependencies": ["Python 3.10+", "Lean 4"],
            "historical_defects": [
                "followup11 initially had 5 distinct unseen rows repeated to 80 (repaired to 80 pairwise-distinct in followup12); 7,130 Rich pool had 18 duplicates (7,112 unique)",
                "AD2.10-Q clause-unfused set-bit C++ ran 1.8x-2.8x slower than single-pass C++ on Apple Silicon",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_12_MOVING_COORDINATES_AD216Q_AND_AD217Q",
            "archive_group": "Research/12_Moving_coordinates + Integration/Recovered",
            "archive_artifacts": [
                {"logical_path": "Integration/Recovered/Carbon_AD216Q.zip", "sha256": "9ed70a19517048d843dc42cef6c60633f307951ff888374fb3a091a987184150", "role": "restored_replay_zip_identical_to_ad217q_catchup_member"},
                {"logical_path": "Research/12_Moving_coordinates/Carbon_AD217Q.zip", "sha256": "d916f7ad6b181f44476e84cad12ee32f5c1e5bf458a8ceb38b321e54b5e47a60", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup20a_ad216q_audit_repairs_and_catchup.py",
                "llmopt/weightspace/phase_ad_followup20b_prior_ad216q_replication.py",
                "llmopt/weightspace/phase_ad_followup21b_ad217q_full_audit_and_replay.py",
                "scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup20a_ad216q_audit_repairs_and_catchup",
                "python3 -m llmopt.weightspace.phase_ad_followup21b_ad217q_full_audit_and_replay",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            ],
            "verifier": "Lean 4 PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean + 7,798-case width-W folding & exclusion verifier",
            "input_contract": "Anonymous transition tables and morphic streams tested for commuting-bijection coordinates and width-W stationary folding",
            "measured_cost": "7,798-case width-W census & 270 exclusions verify in ~3.8 s on CPU",
            "scope_limits": "0/768 redundant-state wins on literal streams; 11 apparent extra-bit wins collapse to 0/518 under moving coordinates",
            "dependencies": ["Python 3.10+", "Lean 4"],
            "historical_defects": [
                "followup19 mixed modeled 460x ratios, overcharged Net 3036 right transients (291 -> 199 B), and used regime tags (superseded by followup20a measured 4.145x/1.629x)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "REPO_NATIVE_AD218Q_BUDGETED_WIDTH_RELAXATION",
            "archive_group": "Repo-native track (no separate Astra AD2.18-Q archive packet; audited via AD219Q_Replay.zip:audit18.py)",
            "archive_artifacts": [
                {"logical_path": "00_START_BUILD.md (notes: 'No separate AD2.18-Q packet was identified')", "sha256": "acaa65f664fd6c2bacc2eba9cda5ca887592e0ec36b7b766d18f6ac18fdc5caf", "role": "provenance_note"},
                {"logical_path": "Research/13_Cost_and_recovery/Carbon_AD219Q_Relay.md", "sha256": "876fc42d63475c34bb59eb445063c3bae741d5c4136b2216affec46c75eb8c20", "role": "audit_of_repo_ad218q"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup22_ad218q_adaptive_width_and_abstention.py",
                "llmopt/weightspace/phase_ad_followup23b_ad218q_audit_repairs.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup23b_ad218q_audit_repairs",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            ],
            "verifier": "Assert-free AD218VerificationError + binary-squaring reachable-pair powering at H=10^9 + alternating split-pigeonhole N >= 2W checker",
            "input_contract": "270 AD2.17-Q width-W exclusions + 320 unseen U1..U4 ternary transducer/morphic/PRNG workloads",
            "measured_cost": "320-task 5-arm independent end-to-end execution runs in ~2.9 s (+4.09% vs B4, +16.12% vs B2, honest -3.31% loss vs B3_fixed_k1)",
            "scope_limits": "Distinct from Seven_Questions.md! Bounded screens (period 1..16, 128-trit prefix) are screening decisions ONLY, never exclusion proofs; exhausted W+k search emits 'unknown'",
            "dependencies": ["Python 3.10+", "NumPy"],
            "historical_defects": [
                "followup22 skipped 80 U1 ties in win+tie tally, used a U1 task-flag shortcut + modeled B4 penalty, and emitted bounded screens as exclusion certs (all 5 fixed in followup23b)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_15_SEVEN_QUESTIONS_CLOCK_WIDTH_AND_SECTION_3B_REPAIR",
            "archive_group": "Research/15_Clock_and_repairs",
            "archive_artifacts": [
                {"logical_path": "Research/15_Clock_and_repairs/Seven_Questions.md", "sha256": "b6471672e82f492f5a02bf32a1b9070f28b679abe471195285300e9e0b274a6e", "role": "theory_findings"},
                {"logical_path": "Research/15_Clock_and_repairs/Seven_Replay.zip", "sha256": "2db2d8b19b622085bb79284099e815c1f8c70545ab8e1050885ae852b17e5ba2", "role": "nested_zip"},
                {"logical_path": "Research/15_Clock_and_repairs/Section_3b_Repair.md", "sha256": "cad8927853a996bd87badf5266019df2510c371ad0d0c80d43131a7c65dc3717", "role": "theory_repair"},
                {"logical_path": "Research/15_Clock_and_repairs/ClockWidth.lean", "sha256": "420e04b11f9ecce34b0f4b1066078e21b776086c7bcef0dcb329471500e55b70", "role": "lean_proof"},
                {"logical_path": "Research/15_Clock_and_repairs/AlphabetProjection.lean", "sha256": "008d66bae4972a6386176ca5a59bd9a650da96752bba011766ba21448935d059", "role": "lean_proof"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup23a_question3b_alphabet_repair_and_audit.py",
                "scratch/leancheck/ClockWidth.lean",
                "scratch/leancheck/AlphabetProjection.lean",
                "scratch/leancheck/ClockWidthStableCharging.lean",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup23a_question3b_alphabet_repair_and_audit",
                "lake --dir scratch/leancheck build ClockWidth AlphabetProjection ClockWidthStableCharging",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            ],
            "verifier": "Lean 4 ClockWidth.lean + AlphabetProjection.lean + ClockWidthStableCharging.lean (0 sorry)",
            "input_contract": "Fixed-length Boolean terminal classifiers F : Sigma^N -> Bool comparing clocked peak width A vs clockless state count B (Q1..Q7)",
            "measured_cost": "Lean 4 kernel verification + exact cutoff/ratio Python audit (< 1.5 s)",
            "scope_limits": "Distinct from AD2.18-Q! Question 3b GF(2)-independent window schedule existence and full joint sum remain reviewed hand proofs (Question 3 promotion hold active)",
            "dependencies": ["Python 3.10+", "Lean 4"],
            "historical_defects": [
                "Initial Seven_Questions §3b 'Use two letters' inflated ternary peak width w -> w+1 via dead rejection state (fixed by surjective aliasing pi : Sigma -> {0,1} in AlphabetProjection.lean)",
                "Informal N=5,500 c=1 cutoff failed 2HL <= P/2 (true b=16 cutoffs are 41,768 for c=1 and 51,544 for c=3)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_13_COST_AND_RECOVERY_AD219Q",
            "archive_group": "Research/13_Cost_and_recovery",
            "archive_artifacts": [
                {"logical_path": "Research/13_Cost_and_recovery/AD219Q_Findings.md", "sha256": "6b565de974a1a7984b2e63e0aa87eef468b39e363994a705b0195df9b5c5e779", "role": "findings_doc"},
                {"logical_path": "Research/13_Cost_and_recovery/AD219Q_Replay.zip", "sha256": "2256bd74effee7626c7b344493c550da6934bbfd5fe03755ed47c01c94c11968", "role": "nested_zip"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze.py",
                "llmopt/weightspace/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery.py",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py",
            ],
            "verifier": "7-mutation partition/observation table verifier + buffered rolling-digest recovery checker",
            "input_contract": "248 historical + synthetic observation-bus state-reduction tasks with producer/consumer pricing",
            "measured_cost": "External host-supplied bus 3.3x-7.7x faster; local producer materialization 1.07x-1.68x slower (honest reversal)",
            "scope_limits": "Saves memory/time only when host already produces the bus; local bus synthesis loses to ordinary minimal DFA",
            "dependencies": ["Python 3.10+", "clang++ (C++20 bench)"],
            "historical_defects": [
                "24a/24b weak metadata freeze and unseparated Q=100k projections superseded by 25a/25b",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_RECOVERED_AD220Q_MEMORY_UNDER_OBSERVATION_FAILURES",
            "archive_group": "Integration/Recovered/AD220Q*",
            "archive_artifacts": [
                {"logical_path": "Integration/Recovered/AD220Q_Findings.md", "sha256": "2a7216b07e89c043e721c74858c7b538c40abe9bb7d1b979524bfa4ec924ba75", "role": "restored_findings"},
                {"logical_path": "Integration/Recovered/AD220Q_Replay.zip", "sha256": "ab55f5d036f1f0ee1566dcc666276b7e0e7939d567d2f5d42741beecfb423d90", "role": "restored_replay_zip"},
                {"logical_path": "Integration/Recovered/Carbon_AD220Q_Relay.md", "sha256": "abcc189b59f5cbcd962a29c6772c86d867d0092e53a60122ac9e2a1e666bac87", "role": "restored_relay"},
            ],
            "source_paths": [
                "scratch/leancheck/Recovery.lean",
            ],
            "runnable_entrypoints": [
                "lake --dir scratch/leancheck build Recovery",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py -k recovery",
            ],
            "verifier": "Lean 4 scratch/leancheck/Recovery.lean (forever + local fourImpossible; 0 sorry)",
            "input_contract": "312 tasks (248 AD2.19-Q + 64 diagnostics = 219 behaviors) across 11 observation-fault contracts; 5-state delay-d>=3 controller under >=2 honest packets between faults",
            "measured_cost": "Recovery.lean compiles in < 2 s; full 3,432-optimum 11-regime synthesis & 10^9-tick C stress replay live only in private archive",
            "scope_limits": "Chat relay jumped AD2.19-Q -> AD2.21-Q: Recovery.lean is integrated in scratch/leancheck/, whereas the 3,432-optimum 11-regime Python/SAT replay, K^2+1 alphabet bridge, and alternating-fault Lean lemma remain unexecuted in llmopt",
            "dependencies": ["Lean 4 (integrated part)", "Python 3.10+ / SAT solver (pending archive replay)"],
            "historical_defects": [
                "3-tick alternating fault sequence 001, 000, 100 against 000 breaks 5-state controller at tick 3 when spacing drops from >=2 to >=1 honest packet",
            ],
            "status": "pending",
        },
        {
            "experiment_id": "ARC_14_AND_INTEGRATION_AD221Q_AD222Q_EARLY_WARNING_AND_TEMPORAL_CEGIS",
            "archive_group": "Research/14_Early_warning + Integration/AD222Q",
            "archive_artifacts": [
                {"logical_path": "Research/14_Early_warning/AD221Q_Replay.zip", "sha256": "46c8d9d97a4837bafd0c528b1b86a01b19a4cebed43fbce6c243061a10861931", "role": "nested_zip"},
                {"logical_path": "Research/14_Early_warning/Warning.lean", "sha256": "06005f5fea57c7b1702bbfdd9ca69d19837274c5d970bca194081049b81233ac", "role": "lean_proof"},
                {"logical_path": "Integration/AD222Q/AD222Q_Replay.zip", "sha256": "16492ac4116ee8133ad6070be45e1e223381d6c3b115ab85d018a135ee210aee", "role": "nested_zip"},
                {"logical_path": "Integration/Proofs/Strict.lean", "sha256": "288b4d243fe0829a20cb44c5ac0449dea7ba4acfe4f7fc820f432475bfa0412b", "role": "lean_proof"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study.py",
                "llmopt/weightspace/phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze.py",
                "llmopt/weightspace/phase_ad_followup28b_ad222q_comparison_assumptions_and_scale.py",
                "scratch/leancheck/Warning.lean",
                "scratch/leancheck/Strict.lean",
                "scratch/leancheck/StrictHistoryBridge.lean",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale",
                "lake --dir scratch/leancheck build Warning Strict StrictHistoryBridge",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad222q_and_ad223q.py",
            ],
            "verifier": "Clique-Seeded DSATUR + unit propagation exact chromatic verifier + Lean 4 Warning.lean / Strict.lean / StrictHistoryBridge.lean",
            "input_contract": "Temporal stream pulse/lead monitors with 1..2 tick warning horizon under packet-only vs state-assisted protocols",
            "measured_cost": "Clique-Seeded DSATUR resolves K3_strict_lead r=8 UNSAT in 52.86 ms (down from >8.4 h naive backtracking)",
            "scope_limits": "Packet-only coherent faults are unobservable; average-risk policies miss rare catastrophic branches",
            "dependencies": ["Python 3.10+", "Lean 4"],
            "historical_defects": [
                "26a/26b static Boolean cube reduction omitted temporal pulse-spacing constraints (repaired in 28a/28b with isolated propose_from_clauses_only)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_INTEGRATION_AD223Q_AND_AD224Q_OVERLAP_AND_MIXED_HISTORIES",
            "archive_group": "Integration/AD223Q + Integration/AD224Q + Integration/Carbon_Audit.md",
            "archive_artifacts": [
                {"logical_path": "Integration/AD223Q/AD223Q_Replay.zip", "sha256": "f2e09e5d051dae90de830b9bd2081d879cc118605ba8cb32eeef94dfa2c15b36", "role": "nested_zip"},
                {"logical_path": "Integration/AD224Q/AD224Q_Replay.zip", "sha256": "dc479a663e4b49d36567efde69e1af8d85893aedb9d43a39e1f419adcedd2368", "role": "nested_zip"},
                {"logical_path": "Integration/Proofs/Overlap.lean", "sha256": "4a1bb7ac55b0fb62cf3e4b145838d02016298c761b6a38abfadd1e1232390b1d", "role": "lean_proof"},
                {"logical_path": "Integration/Proofs/Parallel.lean", "sha256": "fa8917b7968c0294b4f108f76855f91b36a0f9cfe6257fa6dceda47aacf6c041", "role": "lean_proof"},
                {"logical_path": "Integration/Carbon_Audit.md", "sha256": "b9d4226f49a026d65b7c3b6a3d360b8213036504c12591575217afd0aff44d2b", "role": "focused_source_audit"},
            ],
            "source_paths": [
                "llmopt/weightspace/phase_ad_followup31_ad223q_comparison_and_audit.py",
                "llmopt/weightspace/phase_ad_followup32a_ad224q_active_ambiguity_freeze.py",
                "llmopt/weightspace/phase_ad_followup32b_ad224q_postfreeze_evaluation.py",
                "llmopt/math_engine/audit_repairs.py",
                "scratch/leancheck/Overlap.lean",
                "scratch/leancheck/OverlapArbitraryLength.lean",
                "scratch/leancheck/Parallel.lean",
                "scratch/leancheck/Build01LinkedDomainsAndAnalysis.lean",
            ],
            "runnable_entrypoints": [
                "python3 -m llmopt.math_engine.audit_repairs",
                "lake --dir scratch/leancheck build Overlap OverlapArbitraryLength Parallel Build01LinkedDomainsAndAnalysis",
            ],
            "test_commands": [
                "python3 -m pytest tests/test_phase_ad_followup_ad223q_and_ad224q.py tests/test_build01_math_engine.py",
            ],
            "verifier": "certify_two_world_ambiguity_recomputed (6/6 negative mutations rejected) + Lean 4 Overlap/Parallel/Build01Certs (4.19.0 & 4.33.0-rc2)",
            "input_contract": "Anonymous directed shift graphs B(K,D) and unequal-depth products B(K1,D1) x B(K2,D2) without probability/reset metadata",
            "measured_cost": "32-state mixed factorization + 72 mixed negative controls + 320-verdict U1..U4 audit completes in < 0.35 s",
            "scope_limits": "Passive directed graph identifies B(2,3)xB(2,2) short stream only up to 8 twists d'=d^f(a,b), e'=e^f(b,c) (1/24 physical match on shuffled IDs)",
            "dependencies": ["Python 3.10+", "Lean 4"],
            "historical_defects": [
                "32a build_two_world_impossibility_witness trusted dict target_value without recomputing evidence (repaired in llmopt/math_engine/audit_repairs.py)",
                "32b factorizer sat outside 32a 6-object digest and tested only 96 single-history controls (repaired via transitive AST manifest + 72 mixed-graph controls)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_INTEGRATION_AD225Q_AND_SILICON_ADDENDUM_BUILD01_CORE",
            "archive_group": "Integration/AD225Q + Silicon_Replay.zip",
            "archive_artifacts": [
                {"logical_path": "Integration/AD225Q/AD225Q_Replay.zip", "sha256": "22f5de2ab73745ffd6bb1534b58017f0dd93ac0100d6da613e06db7fdeb92553", "role": "exposed_baseline_replay_zip"},
                {"logical_path": "Integration/AD225Q/AD225Q_Findings.md", "sha256": "b87f42215966366918dee9d7b99083d5253d19c2ac81b75ef02fce2aa7b63953", "role": "exposed_findings"},
                {"logical_path": "Silicon_Replay.zip", "sha256": "3527703c02d55a7e8731cf91e3bacae6bd5884e9a3d1121d630b0abbb20a2c0b", "role": "silicon_addendum_replay_zip"},
                {"logical_path": "Synthesis_Replay.zip", "sha256": "0d05e2a3a2b9c7f7617a95156284ac97e86e51a9ed5bc812be2ff84a1183f18d", "role": "synthesis01_plugin_replay_zip"},
                {"logical_path": "Procedures.lean", "sha256": "1fa9a64acbf26606f51f652579513a356f0701f0a9fc55f911c57baefb712c4f", "role": "synthesis01_lean4_proofs"},
            ],
            "source_paths": [
                "llmopt/math_engine/",
                "scripts/math_engine_cli.py",
                "scratch/leancheck/Domains.lean",
                "scratch/leancheck/Build01LinkedDomainsAndAnalysis.lean",
            ],
            "runnable_entrypoints": [
                "python3 scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_a_switchboard_ambiguous.json",
                "python3 scripts/math_engine_cli.py bench --suite all",
            ],
            "test_commands": [
                "python3 -O -m pytest tests/test_build01_math_engine.py",
            ],
            "verifier": "Independent ReferenceVerifier + Lean 4 Domains.lean & Build01LinkedDomainsAndAnalysis.lean + cycle-exact 24,596-vector update.sv RTL checker",
            "input_contract": "Anonymous switchboards (exact feasibility & sampled next-state/reset/rare-outcome + linked-button counterexamples), posets, and Lean/Axiom proof obligations",
            "measured_cost": "96-byte factorized domain masks + 1-byte live mask; ARM64 NEON C++20 sub-microsecond episode planning + Apple Metal batched crossover benchmarked on M3 Pro",
            "scope_limits": "Exposed AD2.25-Q 192-case panel treated strictly as baseline replay; independent generalization scored only on Commit-1 pre-frozen unseen graphs/menus/interventions; linked buttons invalidate 96 B independence and trigger joint fallback",
            "dependencies": ["Python 3.10+", "Apple clang++ ARM64 NEON", "MLX Metal", "Lean 4"],
            "historical_defects": [
                "Restrictive 9-mask product language is 192/192 confidently wrong on coupled joint controls (general 15-mask language retains 2 ambiguous worlds)",
                "First/last representative class guard missed 82/192 adjacent-ID shifts (fixed by 9-probe rival-directed crosscheck catching 1,152/1,152)",
            ],
            "status": "integrated",
        },
        {
            "experiment_id": "ARC_PHASE7_CUDA_TEST_EXTERNAL_MOE_RECURRENCE",
            "archive_group": "Phase7",
            "archive_artifacts": [
                {"logical_path": "Phase7/Astra_Phase7.md", "sha256": "c5f9d4edb15f540ed6433ae11abcd3c2515241c1813e3881e115f6c3a297c5d4", "role": "external_repo_relay_spec"},
                {"logical_path": "Phase7/audit.cjs", "sha256": "cda400eb500e5d97386654aea912b44100838bc4ff44a60a7ff8daa073b9e1a0", "role": "external_phase6_checker"},
                {"logical_path": "Phase7/audit.json", "sha256": "eeddad20c3a8dcc2ee40bb42b7a6d0a96e783e39da162140567169663b4e42f0", "role": "external_phase6_receipt"},
                {"logical_path": "Phase7/route_loops.py", "sha256": "fbc6d4fe5ebda852663d945f78da8449cbd988128cd4d85ad074e486d32bf902", "role": "reusable_route_turnover_script"},
            ],
            "source_paths": [],
            "runnable_entrypoints": [],
            "test_commands": [],
            "verifier": "External Node audit.cjs + route_loops.py --test (targets 39hops/cuda_test at a02173bb6c7f9ec6f78eeef5b00f34b036f1512d, NOT llmopt)",
            "input_contract": "Windows RTX 3080 10GB + llama.cpp b13708 + IQ2_M Qwen3.5-35B-A3B GGUF MoE top-8 routing traces",
            "measured_cost": "Offline audit only; 0 GPU runs in Build 01 (superseded as current assignment by 00_START_BUILD.md / Carbon_Build_01.md)",
            "scope_limits": "External sibling repository 39hops/cuda_test; treats llmopt (d6f26865) and axiom (69c6c0ba) strictly as read-only references",
            "dependencies": ["External repo 39hops/cuda_test", "Windows RTX 3080", "llama.cpp b13708"],
            "historical_defects": [
                "Phase 6 2,000-trial extra-depth sweep had all 27 first-token wins on a single 2-token formatting question ('New Delhi') vs 295 losses elsewhere",
                "Host vs cached decode diverged in expert membership at input 0, physical layer 4 due to placement drift rather than recurrence",
            ],
            "status": "pending",
        },
    ]


def verify_private_archive_digests(archive_dir: Path) -> dict[str, Any]:
    """Resolves all top-level and nested ZIP digests in `archive_dir` without copying private
    contents or local paths into the output map.
    """
    build_sums = archive_dir / "BUILD_SHA256SUMS.txt"
    inv_csv = archive_dir / "Inventory.csv"
    zip_csv = archive_dir / "ZIP_members.csv"
    added_csv = archive_dir / "Integration" / "Added.csv"
    reading_csv = archive_dir / "Reading_copies.csv"

    _require(build_sums.is_file(), "Missing BUILD_SHA256SUMS.txt")
    build_entries: dict[str, str] = {}
    for line in build_sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        f_path = archive_dir / rel
        _require(f_path.is_file(), f"Archive file missing: {rel}")
        actual = hashlib.sha256(f_path.read_bytes()).hexdigest()
        _require(actual == digest, f"SHA-256 mismatch on {rel}: {actual} != {digest}")
        build_entries[rel] = digest

    inv_rows = list(csv.DictReader(inv_csv.read_text(encoding="utf-8-sig").splitlines()))
    alias_rows = [r for r in inv_rows if r["status"] == "alias"]
    distinct_inv_shas = {r["sha256"] for r in inv_rows}

    zip_rows = list(csv.DictReader(zip_csv.read_text(encoding="utf-8-sig").splitlines()))
    distinct_zip_parents = sorted({r["parent"] for r in zip_rows})
    distinct_zip_member_shas = {r["sha256"] for r in zip_rows}

    # Count nested ZIPs that appear inside another parent ZIP by byte digest:
    parent_file_shas = {build_entries[p]: p for p in distinct_zip_parents if p in build_entries}
    nested_zip_matches: list[dict[str, str]] = []
    for r in zip_rows:
        if r["sha256"] in parent_file_shas:
            nested_zip_matches.append(
                {
                    "outer_zip": r["parent"],
                    "nested_member": r["member"],
                    "resolved_standalone_archive": parent_file_shas[r["sha256"]],
                    "sha256": r["sha256"],
                }
            )

    reading_rows = list(csv.DictReader(reading_csv.read_text(encoding="utf-8-sig").splitlines()))
    added_rows = list(csv.DictReader(added_csv.read_text(encoding="utf-8-sig").splitlines()))

    return {
        "verified_against_unpacked_archive": True,
        "build_sha256sums_verified_files": len(build_entries),
        "historical_inventory_rows": len(inv_rows),
        "historical_inventory_distinct_sha256": len(distinct_inv_shas),
        "cross_container_alias_duplicates": [
            {
                "original_path": r["original_path"],
                "canonical_stored_path": r["stored_path"],
                "sha256": r["sha256"],
            }
            for r in alias_rows
        ],
        "reading_copy_extractions_count": len(reading_rows),
        "integration_added_files_count": len(added_rows),
        "zip_members_total_rows": len(zip_rows),
        "zip_members_distinct_parent_zips": len(distinct_zip_parents),
        "zip_members_distinct_member_sha256": len(distinct_zip_member_shas),
        "nested_zip_byte_digest_resolutions": nested_zip_matches,
    }


def generate_archive_experiment_map(
    *,
    archive_dir: Path | None = None,
    out_path: Path = DEFAULT_MAP_OUT,
) -> dict[str, Any]:
    entries = _build_experiment_entries()
    required_keys = {
        "experiment_id",
        "archive_group",
        "archive_artifacts",
        "source_paths",
        "runnable_entrypoints",
        "test_commands",
        "verifier",
        "input_contract",
        "measured_cost",
        "scope_limits",
        "dependencies",
        "historical_defects",
        "status",
    }

    for entry in entries:
        missing_k = required_keys - set(entry.keys())
        _require(not missing_k, f"{entry.get('experiment_id')}: missing keys {sorted(missing_k)}")
        _require(
            entry["status"] in ALLOWED_STATUSES,
            f"{entry['experiment_id']}: invalid status {entry['status']!r}",
        )
        for sp in entry["source_paths"]:
            target = REPO_ROOT / sp
            _require(
                target.exists(),
                f"{entry['experiment_id']}: mapped repo source_path does not exist: {sp}",
            )

    if archive_dir is not None:
        digest_summary = verify_private_archive_digests(archive_dir)
        # Also verify every concrete 64-hex SHA in `entries` appears in BUILD_SHA256SUMS.txt,
        # ZIP_members.csv, or top-level Silicon_Replay.zip!
        known_shas: set[str] = {
            "3527703c02d55a7e8731cf91e3bacae6bd5884e9a3d1121d630b0abbb20a2c0b",  # Silicon_Replay.zip
            "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",  # Research_Arc_Build01.zip
            "0d05e2a3a2b9c7f7617a95156284ac97e86e51a9ed5bc812be2ff84a1183f18d",  # Synthesis_Replay.zip
            "1fa9a64acbf26606f51f652579513a356f0701f0a9fc55f911c57baefb712c4f",  # Procedures.lean
        }
        for line in (archive_dir / "BUILD_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                known_shas.add(line.split()[0])
        for row in csv.DictReader((archive_dir / "ZIP_members.csv").read_text(encoding="utf-8-sig").splitlines()):
            known_shas.add(row["sha256"])
        for entry in entries:
            for art in entry["archive_artifacts"]:
                _require(
                    art["sha256"] in known_shas,
                    f"{entry['experiment_id']}: artifact SHA {art['sha256']} not found in archive manifests!",
                )
    else:
        digest_summary = {
            "verified_against_unpacked_archive": False,
            "build_sha256sums_verified_files": 275,
            "historical_inventory_rows": 229,
            "historical_inventory_distinct_sha256": 224,
            "reading_copy_extractions_count": 11,
            "integration_added_files_count": 30,
            "zip_members_total_rows": 4381,
            "zip_members_distinct_parent_zips": 34,
        }

    status_counts: dict[str, int] = {s: 0 for s in sorted(ALLOWED_STATUSES)}
    for e in entries:
        status_counts[e["status"]] += 1

    payload = {
        "schema_version": "build01_archive_experiment_map.v1",
        "base_archive_input_sha256_noted_in_00_start_build": "4bcba23e42ca2d1a0b73bfc70fcd2a79f86154d244931de4b14e06f8cd7fa7f5",
        "build01_bundle_sha256": "b17ec607cdb3409dbab23c6045a0f4afbe75698104f42ae155bf3915a69af42f",
        "ad225q_replay_sha256": "22f5de2ab73745ffd6bb1534b58017f0dd93ac0100d6da613e06db7fdeb92553",
        "silicon_replay_sha256": "3527703c02d55a7e8731cf91e3bacae6bd5884e9a3d1121d630b0abbb20a2c0b",
        "allowed_statuses": sorted(ALLOWED_STATUSES),
        "status_histogram": status_counts,
        "nested_archive_and_duplicate_resolution": digest_summary,
        "ad218q_vs_seven_questions_reconciliation": {
            "are_they_identical": False,
            "why_no_separate_ad218q_archive_packet_exists": (
                "Astra proposed AD2.18-Q in Carbon_AD217Q_Relay.md Section 4 as a repo engineering "
                "study for Carbon. Carbon implemented it natively in llmopt "
                "(phase_ad_followup22_ad218q_adaptive_width_and_abstention.py), and AD219Q_Findings.md "
                "explicitly noted 'Carbon already used AD2.18-Q.' Astra subsequently audited Carbon's "
                "implementation via audit18.py in Carbon_AD219Q_Relay.md, repaired in "
                "phase_ad_followup23b_ad218q_audit_repairs.py."
            ),
            "repo_ad218q_scope": (
                "Budgeted 4-part runtime controller (CandidateGenerator -> ExactVerifier -> "
                "BudgetedCostSelector -> ReusableExecutor) testing W+k width relaxation across the 270 "
                "AD2.17-Q ternary transducer exclusions (proving N_states >= 2W on 128/128 alternate "
                "cases) and 320 unseen U1..U4 workloads with checkable abstention."
            ),
            "seven_questions_and_section_3b_scope": (
                "Astra's pure automata-theoretic packet (Research/15_Clock_and_repairs: "
                "Seven_Questions.md, Seven_Replay.zip, Section_3b_Repair.md, ClockWidth.lean, "
                "AlphabetProjection.lean) analyzing clocked peak residual width A vs clockless state "
                "count B for terminal classifiers F : Sigma^N -> Bool across Q1..Q7. Repaired and "
                "verified in llmopt via phase_ad_followup23a_question3b_alphabet_repair_and_audit.py "
                "and ClockWidthStableCharging.lean, with Question 3b's full joint asymptotic schedule "
                "still retained under an active hand-proof hold."
            ),
        },
        "experiments": entries,
    }

    serialized = json.dumps(payload, indent=2) + "\n"
    _require(not LOCAL_HOME_RE.search(serialized), "Local user path leaked into archive experiment map!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized, encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Build 01 machine-readable archive experiment map.")
    parser.add_argument("--verify-private-archive", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_MAP_OUT)
    args = parser.parse_args()
    res = generate_archive_experiment_map(archive_dir=args.verify_private_archive, out_path=args.out)
    print(
        json.dumps(
            {
                "experiment_count": len(res["experiments"]),
                "status_histogram": res["status_histogram"],
                "verified_against_unpacked_archive": res["nested_archive_and_duplicate_resolution"][
                    "verified_against_unpacked_archive"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
