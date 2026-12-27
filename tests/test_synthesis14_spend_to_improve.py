"""Permanent `-O`-Safe Regression Suite for Synthesis 14 (Learning When Spending Budget to Improve Reasoning Pays for Itself)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import PRIMARY_BUDGET_CC
from llmopt.math_engine.synthesis14_commit1_diag_dsl_and_14d_negative import (
    S14_COMMIT1_PRIORITY_FROZEN_PATH,
    S14_COMMIT1_RECEIPT_PATH,
    S14_CPP_SRC_PATH,
    S14_DEV_PRICES_5,
    S14_LEAN_PATH,
    S14_SCORER_PATH,
    S14_WORKER_PATH,
    IsolatedS14MetaGateway,
    Synthesis14NativeKernel,
    build_s14_unfiltered_machine,
)
from llmopt.math_engine.synthesis14_commit2_ext_14e_and_meta_freeze import (
    S14_COMMIT2_FROZEN_META_PATH,
    S14_COMMIT2_RECEIPT_PATH,
)
from llmopt.math_engine.synthesis14_commit3_heldout_14f_14g_eval import (
    S14_COMMIT3_RECEIPT_PATH,
    S14_HELDOUT_PRICES_5,
)
from llmopt.math_engine.synthesis14_independent_scorer import (
    S14_EIGHT_CATEGORIES,
    independent_interpret_s14_schedule_4096,
    run_s14_24_mutation_suite,
    score_s14_deployment_independently,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WORKER_STDLIB = frozenset(
    {"__future__", "functools", "itertools", "json", "random", "sys", "time", "typing"}
)
FORBIDDEN_WORKER_TOKENS = (
    "S14_DEV_",
    "S14_TEST_",
    "ORDINARY_UNFILTERED",
    "SHIFTED_QUADXOR",
    "CROSS_BENT6_DARBOUX",
    "MIXED_WITHIN_MACHINE",
    "OUT_OF_FAMILY_CUBIC_STRESS",
    "make_coupled_5bit_world",
    "open(",
    "Path(",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_s14_isolated_meta_worker_process_and_ast_hygiene() -> None:
    src = S14_WORKER_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_WORKER_TOKENS:
        _check(bad not in src, f"Forbidden leak token {bad!r} in S14 isolated meta-worker")

    tree = ast.parse(src, filename=S14_WORKER_PATH.name)
    for node in ast.walk(tree):
        _check(not isinstance(node, ast.Assert), "Removable assert in S14 isolated meta-worker")
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(alias.name.split(".")[0] in ALLOWED_WORKER_STDLIB, f"Forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            _check(mod in ALLOWED_WORKER_STDLIB, f"Forbidden from-import {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _check(node.func.id not in ("hash", "open", "eval", "exec"), f"Forbidden call {node.func.id}()")

    gw = IsolatedS14MetaGateway()
    try:
        _check(
            gw.isolation_ping["can_import_repo_package"] is False
            and gw.isolation_ping["isolated_flags_ok"] is True,
            f"S14 worker isolation failed: {gw.isolation_ping}",
        )
    finally:
        gw.close()


def test_s14_three_commit_freeze_chain_lean4_cpp20_and_24_mutations() -> None:
    for p in (
        S14_COMMIT1_PRIORITY_FROZEN_PATH,
        S14_COMMIT1_RECEIPT_PATH,
        S14_COMMIT2_FROZEN_META_PATH,
        S14_COMMIT2_RECEIPT_PATH,
        S14_COMMIT3_RECEIPT_PATH,
        S14_WORKER_PATH,
        S14_SCORER_PATH,
        S14_CPP_SRC_PATH,
        S14_LEAN_PATH,
    ):
        _check(p.is_file(), f"Missing Synthesis 14 artifact: {p.name}")

    v1_sha = hashlib.sha256(S14_COMMIT1_PRIORITY_FROZEN_PATH.read_bytes()).hexdigest()
    c1_sha = hashlib.sha256(S14_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest()
    meta_sha = hashlib.sha256(S14_COMMIT2_FROZEN_META_PATH.read_bytes()).hexdigest()
    c2_sha = hashlib.sha256(S14_COMMIT2_RECEIPT_PATH.read_bytes()).hexdigest()

    v1_doc = json.loads(S14_COMMIT1_PRIORITY_FROZEN_PATH.read_text(encoding="utf-8"))
    c1 = json.loads(S14_COMMIT1_RECEIPT_PATH.read_text(encoding="utf-8"))
    meta_doc = json.loads(S14_COMMIT2_FROZEN_META_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(S14_COMMIT2_RECEIPT_PATH.read_text(encoding="utf-8"))
    c3 = json.loads(S14_COMMIT3_RECEIPT_PATH.read_text(encoding="utf-8"))

    _check(
        c1["frozen_dsl_v1_and_priority_sha256"] == v1_sha
        and v1_doc["v2_nonlinear_extension_unlocked_yet"] is False
        and v1_doc["heldout_14f_14g_test_cohorts_drawn_yet"] is False
        and c1["work_package_14d_part1_preextension_negative_result"][
            "break2_v1_linear_language_insufficiency_negative_result_PRE_EXTENSION"
        ]["max_certified_coverage_across_all_v1_programs_at_R_le_2"]
        == 0.0
        and c1["work_package_14a_diagnose_failures"]["search_misses_falsely_claimed_impossible"] == 0,
        "Commit 1 pre-extension negative freeze invariant failed",
    )

    _check(
        meta_doc["commit1_preextension_v1_sha256"] == v1_sha
        and meta_doc["commit1_preextension_receipt_sha256"] == c1_sha
        and meta_doc["hand_labeled_invest_skip_used"] is False
        and meta_doc["heldout_14f_14g_test_cohorts_or_heldout_prices_drawn_yet"] is False
        and c2["frozen_meta_controller_and_library_sha256"] == meta_sha
        and c2["work_package_14d_part2_fresh_cohort_extension_confirmation"][
            "collisions_with_commit1_preextension_cohort"
        ]
        == 0
        and c2["work_package_14d_part2_fresh_cohort_extension_confirmation"][
            "v2_nonlinear_darboux_extension_mean_weighted_coverage"
        ]
        > 0.30
        and c2["work_package_14e_compile_and_reuse"]["standalone_cpp20_executable"][
            "exact_2d_subspace_set_matches_vs_python_dsl"
        ]
        == 16,
        "Commit 2 extension/compile/meta-controller freeze invariant failed",
    )

    audit = c3["independent_verification_and_24_mutation_audit"]
    _check(
        c3["commit1_preextension_v1_sha256"] == v1_sha
        and c3["commit2_frozen_meta_controller_sha256"] == meta_sha
        and c3["commit2_extension_receipt_sha256"] == c2_sha
        and c3["s14_reference_findings_explorer_or_replay_opened"] is False
        and c3["dev_and_prior_cohort_collisions"] == 0
        and audit["wrong_accepted_answers_across_all_cohorts_including_oof_stress"] == 0
        and audit["cpp20_vs_independent_scorer_discrepancies"] == 0
        and audit["mutation_suite_24"]["total_mutations_rejected"] == 24,
        f"Commit 3 verification or mutation audit failed: {audit}",
    )

    # Live end-to-end subprocess + C++20 + standalone binary + 24-mutation + OOF stress spot check:
    m_spot = build_s14_unfiltered_machine(
        "SPOT_S14", "S14_SPOT_MIX", "S14-spot-regression-mix-v1", True, "MIXED_WITHIN_MACHINE"
    )
    m_oof = build_s14_unfiltered_machine(
        "SPOT_OOF", "S14_SPOT_OOF", "S14-spot-regression-oof-v1", False, "OUT_OF_FAMILY_CUBIC_STRESS"
    )
    gw = IsolatedS14MetaGateway()
    kernel = Synthesis14NativeKernel()
    try:
        dep = gw.run_deployment_on_truth(
            m_spot.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": S14_HELDOUT_PRICES_5["P14_HOLD_BALANCED_SHIFT"],
                "forecast_weights_8": list(m_spot.skewed_weights_8),
                "controller_mode": "learned_spend_to_improve",
                "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                "priority_ranker_weights": meta_doc["priority_ranker_weights_8_v2"],
                "meta_controller_weights": meta_doc["meta_controller_weights"],
                "compiled_dev_library_ids": meta_doc["compiled_dev_library_ids"],
            },
        )
        dep_oof = gw.run_deployment_on_truth(
            m_oof.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": S14_DEV_PRICES_5["P14_DEV_BALANCED"],
                "forecast_weights_8": list(m_oof.skewed_weights_8),
                "controller_mode": "learned_spend_to_improve",
                "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                "priority_ranker_weights": meta_doc["priority_ranker_weights_8_v2"],
                "meta_controller_weights": meta_doc["meta_controller_weights"],
                "enable_out_of_family_guard": True,
            },
        )
    finally:
        gw.close()

    ver = score_s14_deployment_independently(
        dep, m_spot.truth_y8_4096, S14_HELDOUT_PRICES_5["P14_HOLD_BALANCED_SHIFT"], PRIMARY_BUDGET_CC, m_spot.skewed_weights_8
    )
    ver_oof = score_s14_deployment_independently(
        dep_oof, m_oof.truth_y8_4096, S14_DEV_PRICES_5["P14_DEV_BALANCED"], PRIMARY_BUDGET_CC, m_oof.skewed_weights_8
    )
    _check(ver["wrong_accepted_answers"] == 0 and ver_oof["wrong_accepted_answers"] == 0, "Wrong accepted answer!")
    _check(set(ver["by_category_cc"].keys()) == set(S14_EIGHT_CATEGORIES), "Missing 8-category ledger keys")
    r_py = independent_interpret_s14_schedule_4096(dep["schedule"])["records_4096"]
    r_cpp, _ = kernel.eval_4096(dep["schedule"])
    _check(r_py == r_cpp, "Spot C++20 vs Python mismatch")

    mut = run_s14_24_mutation_suite(
        dep, m_spot.truth_y8_4096, S14_HELDOUT_PRICES_5["P14_HOLD_BALANCED_SHIFT"], PRIMARY_BUDGET_CC, m_spot.skewed_weights_8
    )
    _check(mut["total_mutations_rejected"] == 24, "Spot 24-mutation suite failed")

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis14_isolated_meta_worker.py",
        "llmopt/math_engine/synthesis14_independent_scorer.py",
        "llmopt/math_engine/synthesis14_commit1_diag_dsl_and_14d_negative.py",
        "llmopt/math_engine/synthesis14_commit2_ext_14e_and_meta_freeze.py",
        "llmopt/math_engine/synthesis14_commit3_heldout_14f_14g_eval.py",
        "tests/test_synthesis14_spend_to_improve.py",
        "scratch/leancheck/Synthesis14SpendToImproveProofs.lean",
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

    for jp in (
        S14_COMMIT1_PRIORITY_FROZEN_PATH,
        S14_COMMIT1_RECEIPT_PATH,
        S14_COMMIT2_FROZEN_META_PATH,
        S14_COMMIT2_RECEIPT_PATH,
        S14_COMMIT3_RECEIPT_PATH,
    ):
        jtxt = jp.read_text(encoding="utf-8")
        _check(u_tok not in jtxt and h_tok not in jtxt, f"Privacy leak in {jp.name}")
