"""Permanent `-O`-Safe Regression Suite for Synthesis 13 (Single-Budget Pre-Question Resource Discovery)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import (
    DEV_PRICES_4,
    PRIMARY_BUDGET_CC,
    S13_COMMIT1_RECEIPT_PATH,
    S13_CPP_SRC_PATH,
    S13_FROZEN_POLICY_PATH,
    S13_LEAN_PATH,
    S13_WORKER_PATH,
    IsolatedS13DeploymentGateway,
    Synthesis13NativeKernel,
    build_s13_evaluator_machine,
)
from llmopt.math_engine.synthesis13_commit2_heldout_13g_eval import (
    S13_COMMIT2_RECEIPT_PATH,
)
from llmopt.math_engine.synthesis13_after_freeze_followup import (
    S13_COMMIT3_COMPARISON_PATH,
    S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH,
    S13_COMMIT4_FRESH_COHORT_PATH,
)
from llmopt.math_engine.synthesis13_independent_verifier import (
    independent_interpret_schedule_4096,
    run_six_category_mutation_suite,
    verify_deployment_receipt_independently,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WORKER_STDLIB = frozenset(
    {"__future__", "functools", "itertools", "json", "random", "sys", "time", "typing"}
)
FORBIDDEN_WORKER_TOKENS = (
    "S13_DEV_",
    "S13_TEST_",
    "LINEAR_CHANNELS",
    "MIXED_LINEAR_AND_CONJUNCTION",
    "CONJUNCTION_ONLY",
    "SHIFTED_GL12_MIXED",
    "make_coupled_5bit_world",
    "open(",
    "Path(",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_s13_isolated_worker_process_and_ast_hygiene() -> None:
    src = S13_WORKER_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_WORKER_TOKENS:
        _check(bad not in src, f"Forbidden leak token {bad!r} in S13 isolated worker")

    tree = ast.parse(src, filename=S13_WORKER_PATH.name)
    for node in ast.walk(tree):
        _check(not isinstance(node, ast.Assert), "Removable assert in S13 isolated worker")
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(alias.name.split(".")[0] in ALLOWED_WORKER_STDLIB, f"Forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            _check(mod in ALLOWED_WORKER_STDLIB, f"Forbidden from-import {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _check(node.func.id not in ("hash", "open", "eval", "exec"), f"Forbidden call {node.func.id}()")

    gw = IsolatedS13DeploymentGateway()
    try:
        _check(
            gw.isolation_ping["can_import_repo_package"] is False
            and gw.isolation_ping["isolated_flags_ok"] is True,
            f"Worker isolation failed: {gw.isolation_ping}",
        )
    finally:
        gw.close()


def test_s13_commit1_and_commit2_receipts_verifier_and_mutations() -> None:
    for p in (
        S13_FROZEN_POLICY_PATH,
        S13_COMMIT1_RECEIPT_PATH,
        S13_COMMIT2_RECEIPT_PATH,
        S13_WORKER_PATH,
        S13_CPP_SRC_PATH,
        S13_LEAN_PATH,
    ):
        _check(p.is_file(), f"Missing Synthesis 13 artifact: {p.name}")

    pol_sha = hashlib.sha256(S13_FROZEN_POLICY_PATH.read_bytes()).hexdigest()
    c1_sha = hashlib.sha256(S13_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest()
    pol = json.loads(S13_FROZEN_POLICY_PATH.read_text(encoding="utf-8"))
    c1 = json.loads(S13_COMMIT1_RECEIPT_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(S13_COMMIT2_RECEIPT_PATH.read_text(encoding="utf-8"))

    _check(
        c1["frozen_policy_sha256"] == pol_sha
        and c2["commit1_frozen_policy_sha256"] == pol_sha
        and c2["commit1_workpackages_receipt_sha256"] == c1_sha
        and pol["heldout_test_machines_or_heldout_prices_drawn_yet"] is False
        and pol["s13_reference_findings_explorer_or_replay_opened"] is False
        and c2["s13_reference_findings_explorer_or_replay_opened"] is False
        and c2["dev_vs_heldout_truth_table_collisions"] == 0,
        "Pre-test policy freeze or blindness invariant failed",
    )

    _check(
        c1["lean4_dual_toolchain_verification"]["zero_sorry_zero_custom_axioms"] is True
        and c1["lean4_dual_toolchain_verification"]["theorems_count"] >= 7,
        "Lean 4 dual-toolchain proof verification failed",
    )

    audit = c2["independent_verification_and_mutation_audit"]
    _check(
        audit["cpp20_vs_independent_interpreter_discrepancies"] == 0
        and audit["direct_grouping_incorrect_certificates_across_all_arms"] == 0
        and audit["six_category_mutation_suite"]["total_mutations_rejected"] == 18
        and len(audit["six_category_mutation_suite"]["rejected_by_category"]) == 6,
        f"Independent verification or mutation audit failed: {audit}",
    )

    # Live end-to-end interactive subprocess + C++20 + 18-mutation spot check:
    m_spot = build_s13_evaluator_machine(
        "SPOT_TEST", "S13_SPOT_00", "S13-spot-regression-v1", True, "MIXED_LINEAR_AND_CONJUNCTION"
    )
    gw = IsolatedS13DeploymentGateway()
    kernel = Synthesis13NativeKernel()
    try:
        dep = gw.run_deployment_on_truth(
            m_spot.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": DEV_PRICES_4["P_DEV_BALANCED"],
                "forecast_weights_8": list(m_spot.skewed_weights_8),
                "declared_promise": "RM2_DEGREE_LE_2",
                "policy_mode": "learned_linear_value",
                "frozen_policy_weights": pol["frozen_linear_ridge_weights_20"],
                "worker_rng_seed": "spot-seed-0",
            },
        )
    finally:
        gw.close()

    ver = verify_deployment_receipt_independently(
        dep, m_spot.truth_y8_4096, DEV_PRICES_4["P_DEV_BALANCED"], PRIMARY_BUDGET_CC, m_spot.skewed_weights_8
    )
    recs_py = independent_interpret_schedule_4096(dep["schedule"])["records_4096"]
    recs_cpp, _ = kernel.eval_4096(dep["schedule"])
    _check(ver["incorrect_certificates"] == 0 and recs_py == recs_cpp, "Spot interpreter/certificate mismatch")
    mut = run_six_category_mutation_suite(
        dep, m_spot.truth_y8_4096, DEV_PRICES_4["P_DEV_BALANCED"], PRIMARY_BUDGET_CC, m_spot.skewed_weights_8
    )
    _check(mut["total_mutations_rejected"] == 18, "Spot 18-mutation suite failed")

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis13_isolated_deployment_worker.py",
        "llmopt/math_engine/synthesis13_independent_verifier.py",
        "llmopt/math_engine/synthesis13_commit1_dev_and_workpackages.py",
        "llmopt/math_engine/synthesis13_commit2_heldout_13g_eval.py",
        "tests/test_synthesis13_budgeted_discovery.py",
        "scratch/leancheck/Synthesis13BudgetDiscoveryProofs.lean",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel.endswith(".py"):
            tr = ast.parse(txt, filename=rel)
            _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tr)), f"Removable assert in {rel}")
            _check(
                not any(
                    isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"
                    for n in ast.walk(tr)
                ),
                f"Built-in hash() in {rel}",
            )
        _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {rel}")

    for jp in (S13_FROZEN_POLICY_PATH, S13_COMMIT1_RECEIPT_PATH, S13_COMMIT2_RECEIPT_PATH):
        jtxt = jp.read_text(encoding="utf-8")
        _check(u_tok not in jtxt and h_tok not in jtxt, f"Privacy leak in {jp.name}")


def test_s13_commit3_and_commit4_after_freeze_followup() -> None:
    for p in (
        S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH,
        S13_COMMIT3_COMPARISON_PATH,
        S13_COMMIT4_FRESH_COHORT_PATH,
    ):
        _check(p.is_file(), f"Missing Synthesis 13 post-freeze artifact: {p.name}")

    fpol_sha = hashlib.sha256(S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.read_bytes()).hexdigest()
    c3 = json.loads(S13_COMMIT3_COMPARISON_PATH.read_text(encoding="utf-8"))
    c4 = json.loads(S13_COMMIT4_FRESH_COHORT_PATH.read_text(encoding="utf-8"))

    _check(
        c3["frozen_followup_policy_sha256"] == fpol_sha
        and c4["commit3_frozen_followup_policy_sha256"] == fpol_sha
        and c3["archive_files_copied_into_git"] == 0
        and c4["prior_cohort_truth_collisions"] == 0
        and c4["cpp20_vs_independent_discrepancies"] == 0
        and c4["incorrect_certificates"] == 0
        and c4["schedules_independently_verified"] == 1152,
        "Commit 3 -> Commit 4 post-freeze chain or zero-error invariant failed",
    )

    ch = c3["five_adversarial_challenges"]
    _check(
        ch["challenge3_homogeneous_78_monomial_false_certificates_on_affine_offset"][
            "wrong_answers_across_4096_histories"
        ]
        > 1000
        and ch["challenge4_rref_scrambling_and_linear_only_collector_ceiling"][
            "best_2bit_subset_of_rref_or_s_radical_certified_histories"
        ]
        == 0
        and ch["challenge4_rref_scrambling_and_linear_only_collector_ceiling"][
            "walsh_2bit_pair_7_and_30_certified_histories"
        ]
        == 2048,
        "Commit 3 adversarial challenge checks failed",
    )

    _check(
        c4["fresh_shifted_24_seen_prices"]["richer_minus_larger_search_ci95"]["ci95_low"] > 0.0
        and c4["fresh_shifted_24_heldout_prices"]["richer_minus_larger_search_ci95"]["ci95_low"] > 0.0
        and c4["fresh_ordinary_24_heldout_prices"]["richer_minus_larger_search_ci95"]["ci95_low"] > 0.0,
        "Richer Walsh action set did not outperform larger search on fresh post-freeze cohorts",
    )

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    rel = "llmopt/math_engine/synthesis13_after_freeze_followup.py"
    txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
    tr = ast.parse(txt, filename=rel)
    _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tr)), f"Removable assert in {rel}")
    _check(
        not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"
            for n in ast.walk(tr)
        ),
        f"Built-in hash() in {rel}",
    )
    _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {rel}")
    for jp in (
        S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH,
        S13_COMMIT3_COMPARISON_PATH,
        S13_COMMIT4_FRESH_COHORT_PATH,
    ):
        jtxt = jp.read_text(encoding="utf-8")
        _check(u_tok not in jtxt and h_tok not in jtxt, f"Privacy leak in {jp.name}")
