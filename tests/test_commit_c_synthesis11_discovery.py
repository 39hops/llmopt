"""Permanent `-O`-Safe Regression Suite for Commit C (Isolated Synthesis 11 Discovery)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis11_independent_discovery import (
    LEAN_S11_PATH,
    S11_COMMIT_C_MANIFEST_PATH,
    S11_COMMIT_C_RESULTS_PATH,
    S11_FROZEN_PAIR_PREDICTIONS_PATH,
    S11_FROZEN_TRIPLE_SETS_PATH,
    WORKER_SCRIPT_PATH,
    IsolatedS11WorkerProcess,
)
from llmopt.math_engine.synthesis11_postfreeze_comparison import (
    PINNED_COMMIT_C_MANIFEST_SHA256,
    PINNED_COMMIT_C_RESULTS_SHA256,
    S11_POSTFREEZE_COMPARISON_PATH,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WORKER_STDLIB_IMPORTS = frozenset(
    {"__future__", "itertools", "json", "math", "sys", "typing"}
)
FORBIDDEN_WORKER_TOKENS = (
    "llmopt.math_engine",
    "StreamingRecorder",
    "LateDecoder",
    "555008",
    "S10_FB_08",
    "S10_OW_00",
    "open(",
    "Path(",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_commit_c_worker_process_isolation_and_ast_boundary() -> None:
    src = WORKER_SCRIPT_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_WORKER_TOKENS:
        _check(bad not in src, f"Forbidden leak token {bad!r} in isolated S11 worker")

    tree = ast.parse(src, filename=WORKER_SCRIPT_PATH.name)
    for node in ast.walk(tree):
        _check(not isinstance(node, ast.Assert), "Removable assert in isolated worker")
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(
                    alias.name.split(".")[0] in ALLOWED_WORKER_STDLIB_IMPORTS,
                    f"Non-stdlib import {alias.name!r} in isolated worker",
                )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            _check(
                mod in ALLOWED_WORKER_STDLIB_IMPORTS,
                f"Non-stdlib from-import {node.module!r} in isolated worker",
            )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _check(node.func.id not in ("hash", "open", "eval", "exec"), f"Forbidden call {node.func.id}() in worker")

    worker = IsolatedS11WorkerProcess()
    try:
        cal = worker.calibrate_task(
            task_token="UNIT_TEST_AND",
            k_inputs=2,
            input_tokens=["X_0", "X_1"],
            probe_tokens=["P_XOR"],
            calibration_rows=[
                {"record_tok": "R_A", "observed": {"X_0": 0, "X_1": 1, "P_XOR": 1}},
                {"record_tok": "R_A", "observed": {"X_0": 1, "X_1": 0, "P_XOR": 1}},
                {"record_tok": "R_B", "observed": {"X_0": 0, "X_1": 0, "P_XOR": 0}},
                {"record_tok": "R_B", "observed": {"X_0": 1, "X_1": 1, "P_XOR": 0}},
            ],
            calibration_certified_complete=True,
        )
        _check(cal["informative_certified_probes"] == 1, f"Expected 1 certified probe, got {cal}")
        # On R_A: X_0=?, X_1=?, P_XOR=1 -> settles AND_2 (0b1000) == 0!
        ep = worker.solve_episode_interactive(
            task_token="UNIT_TEST_AND",
            target_tt_mask=0b1000,
            policy_mode="learned_active",
            ternary_oracle_fn=lambda tok: 1 if tok == "P_XOR" else "AMBIGUOUS",
        )
        _check(ep["status"] == "CERTAIN" and ep["answer"] == 0, f"Expected CERTAIN 0 via P_XOR=1, got {ep}")
    finally:
        worker.close()


def test_commit_c_frozen_artifacts_zero_false_certs_and_pareto_feedback() -> None:
    for p in (
        S11_COMMIT_C_MANIFEST_PATH,
        S11_COMMIT_C_RESULTS_PATH,
        S11_FROZEN_PAIR_PREDICTIONS_PATH,
        S11_FROZEN_TRIPLE_SETS_PATH,
        LEAN_S11_PATH,
    ):
        _check(p.is_file(), f"Missing Commit C artifact: {p.name}")

    man = json.loads(S11_COMMIT_C_MANIFEST_PATH.read_text(encoding="utf-8"))
    res = json.loads(S11_COMMIT_C_RESULTS_PATH.read_text(encoding="utf-8"))
    _check(
        man["s11_external_replay_or_findings_opened"] is False
        and res["s11_reference_replay_opened_or_available_before_commit_c"] is False
        and res["proof_boundary_execution_status"]["actual_lean4_kernel_executed"] is True,
        "Commit C pre-comparison isolation or Lean 4 check failed",
    )

    # Verify frozen prediction file SHA-256 matches manifest pin:
    pair_sha = hashlib.sha256(S11_FROZEN_PAIR_PREDICTIONS_PATH.read_bytes()).hexdigest()
    triple_sha = hashlib.sha256(S11_FROZEN_TRIPLE_SETS_PATH.read_bytes()).hexdigest()
    _check(
        pair_sha == man["frozen_pair_predictions_sha256"]
        and triple_sha == man["frozen_triple_joint_sets_sha256"],
        "Frozen pair/triple prediction SHA-256 drifted from Commit C manifest",
    )

    own_alt = res["item_c2_frozen_pair_predictions_and_6_policy_comparison"]["slice_tables"][
        "own_s10_alternate_catalog_all"
    ]
    act = own_alt["isolated_s11_active_learner"]
    d_only = own_alt["direct_questions_only"]
    all_p = own_alt["query_all_probes"]
    _check(
        act["false_certificates"] == 0
        and act["group_coverage_rate"] > d_only["group_coverage_rate"]
        and act["mean_ternary_oracle_queries_per_group"] < all_p["mean_ternary_oracle_queries_per_group"]
        and own_alt["constant_zero_unverified"]["false_certificates"] > 0,
        f"Unexpected S11 pair policy ordering: active={act}, direct={d_only}, all={all_p}",
    )

    fresh_prim = res["item_c2_frozen_pair_predictions_and_6_policy_comparison"]["slice_tables"][
        "fresh_s11_primary_catalog_all"
    ]["isolated_s11_active_learner"]
    fresh_alt = res["item_c2_frozen_pair_predictions_and_6_policy_comparison"]["slice_tables"][
        "fresh_s11_alternate_catalog_all"
    ]["isolated_s11_active_learner"]
    _check(
        fresh_prim["missed_certainties_catalog_restricted"] > 0
        and fresh_alt["group_coverage_rate"] > fresh_prim["group_coverage_rate"],
        f"Expected paired alternate catalog to recover primary catalog restrictions: prim={fresh_prim}, alt={fresh_alt}",
    )

    c3 = res["item_c3_three_input_joint_possibility_sets_and_7_stress_regimes"]
    _check(
        c3["catalog_vs_archived_record_restriction_summary"]["false_certificates"] == 0
        and c3["catalog_vs_archived_record_restriction_summary"][
            "missed_due_to_catalog_restriction_pairwise_linear_18probe"
        ]
        > 0
        and c3["seven_stress_regimes"]["1_and_2_complete_vs_incomplete_calibration"][
            "conservative_completeness_gated_false_certificates"
        ]
        == 0
        and c3["seven_stress_regimes"]["1_and_2_complete_vs_incomplete_calibration"][
            "unguarded_empirical_subset_false_certificates"
        ]
        > 0
        and c3["seven_stress_regimes"]["6_changed_machines_post_calibration"][
            "contradictory_changed_machine_rejected_fail_closed"
        ]
        is True,
        f"Commit C.3 3-input / stress regime regression: {c3}",
    )

    c4 = res["item_c4_priced_acquisition_pareto_feedback_and_cpp20_warm_bench"]
    fb = c4["feedback_guided_recorder_upgrade_on_fresh_demand"]
    _check(
        c4["unpriced_target_oracle_used"] is False
        and fb["pareto_zero_degradation_plants"] == "16/16"
        and fb["mean_fresh_unlisted_demand_coverage"]["pareto_zero_degradation_feedback"]
        > fb["mean_fresh_unlisted_demand_coverage"]["baseline_deployed_recorder"],
        f"Commit C.4 Pareto feedback regression: {c4}",
    )

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis11_isolated_learner_worker.py",
        "llmopt/math_engine/synthesis11_independent_discovery.py",
        "tests/test_commit_c_synthesis11_discovery.py",
        "scratch/leancheck/Synthesis11DiscoveryProofs.lean",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel.endswith(".py"):
            tr = ast.parse(txt, filename=rel)
            _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tr)), f"Removable assert in {rel}")
            _check(
                not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tr)),
                f"Built-in hash() in {rel}",
            )
        _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {rel}")

    for jp in (
        S11_COMMIT_C_MANIFEST_PATH,
        S11_COMMIT_C_RESULTS_PATH,
        S11_FROZEN_PAIR_PREDICTIONS_PATH,
        S11_FROZEN_TRIPLE_SETS_PATH,
    ):
        jtxt = jp.read_text(encoding="utf-8")
        _check(u_tok not in jtxt and h_tok not in jtxt, f"Privacy leak in {jp.name}")


def test_commit_d_s11_postfreeze_replay_and_challenges() -> None:
    _check(S11_POSTFREEZE_COMPARISON_PATH.is_file(), "Missing Commit D S11 post-freeze comparison receipt")
    # Confirm Commit C frozen SHA-256s remain byte-for-byte untouched:
    _check(
        hashlib.sha256(S11_COMMIT_C_MANIFEST_PATH.read_bytes()).hexdigest() == PINNED_COMMIT_C_MANIFEST_SHA256
        and hashlib.sha256(S11_COMMIT_C_RESULTS_PATH.read_bytes()).hexdigest() == PINNED_COMMIT_C_RESULTS_SHA256,
        "Commit C artifacts mutated during Commit D!",
    )
    comp = json.loads(S11_POSTFREEZE_COMPARISON_PATH.read_text(encoding="utf-8"))
    ref = comp["reproduced_reference_headline_counts"]
    _check(
        ref["pair_total_groups"] == 80592
        and ref["pair_total_weighted_cases"] == 54263808
        and ref["pair_rescued_mask6_groups_and_weighted"] == [870, 555008]
        and ref["triple_total_groups_and_weighted"] == [591008, 397934592]
        and ref["triple_blind3_nonconstant_groups_and_weighted"] == [2280, 1585152],
        f"S11 reference reproduction mismatch: {ref}",
    )
    chal1 = comp["six_adversarial_challenges_and_findings"][
        "1_findings_line48_record_vs_plant_conservation_misattribution"
    ]
    _check(
        chal1["triple_zero_record_plant_conservation_weighted"] == 90112
        and chal1["triple_genuinely_record_supplied_weighted"] == 1495040
        and chal1["pair_mask9_zero_record_plant_conservation_weighted"] == 4096
        and chal1["pair_mask9_genuinely_record_supplied_weighted"] == 555008,
        f"Unexpected plant-conservation vs record-supplied decomposition: {chal1}",
    )
    aff = comp["six_adversarial_challenges_and_findings"][
        "6_exact_affine_flat_lattice_law_for_11_of_15_and_51_of_255"
    ]
    _check(
        aff["n_eq_2"]["nonempty_gf2_affine_flats_exact_sets"] == 11
        and aff["n_eq_2"]["closed_form_lost_verdicts"] == 8
        and aff["n_eq_3"]["nonempty_gf2_affine_flats_exact_sets"] == 51
        and aff["n_eq_3"]["closed_form_lost_verdicts"] == 4440,
        f"Affine-flat lattice law mismatch: {aff}",
    )

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for p in (
        REPO_ROOT / "llmopt/math_engine/synthesis11_postfreeze_comparison.py",
        S11_POSTFREEZE_COMPARISON_PATH,
    ):
        txt = p.read_text(encoding="utf-8")
        _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {p.name}")
