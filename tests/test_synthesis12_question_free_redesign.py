"""Permanent `-O`-Safe Regression Suite for Synthesis 12 (Question-Free Recorder Redesign)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis12_postreveal_evaluation import (
    COMMIT1_PREREVEAL_SHA256,
    S12_POSTREVEAL_EVAL_PATH,
    VerifiedRecordPredicateDecoder,
    independent_python_bit_serial_simulator_4096,
)
from llmopt.math_engine.synthesis12_prereveal_redesign import (
    S12_CPP_SRC_PATH,
    S12_LEAN_PATH,
    S12_PREREVEAL_RECEIPT_PATH,
    S12_WORKER_PATH,
    IsolatedS12RedesignProcess,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WORKER_STDLIB = frozenset(
    {"__future__", "collections", "functools", "itertools", "json", "random", "sys", "time", "typing"}
)
FORBIDDEN_WORKER_STRINGS = (
    "llmopt",
    "StreamingRecorder",
    "LateDecoder",
    "S10-wire",
    "S10_OW",
    "S10_FB",
    "9aba2d7e",
    "open(",
    "Path(",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_s12_isolated_worker_process_and_ast_hygiene() -> None:
    src = S12_WORKER_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_WORKER_STRINGS:
        _check(bad not in src, f"Forbidden leak token {bad!r} in S12 isolated worker")

    tree = ast.parse(src, filename=S12_WORKER_PATH.name)
    for node in ast.walk(tree):
        _check(not isinstance(node, ast.Assert), "Removable assert in S12 isolated worker")
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check(alias.name.split(".")[0] in ALLOWED_WORKER_STDLIB, f"Forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            _check(mod in ALLOWED_WORKER_STDLIB, f"Forbidden from-import {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _check(node.func.id not in ("hash", "open", "eval", "exec"), f"Forbidden call {node.func.id}()")

    worker = IsolatedS12RedesignProcess()
    try:
        _check(worker.isolation_ping["can_import_repo_package"] is False, "Worker could import repo package!")
    finally:
        worker.close()


def test_s12_commit1_and_commit2_receipts_bounds_safety_and_privacy() -> None:
    for p in (
        S12_PREREVEAL_RECEIPT_PATH,
        S12_POSTREVEAL_EVAL_PATH,
        S12_WORKER_PATH,
        S12_CPP_SRC_PATH,
        S12_LEAN_PATH,
    ):
        _check(p.is_file(), f"Missing Synthesis 12 artifact: {p.name}")

    c1_sha = hashlib.sha256(S12_PREREVEAL_RECEIPT_PATH.read_bytes()).hexdigest()
    _check(c1_sha == COMMIT1_PREREVEAL_SHA256, f"Commit 1 pre-reveal receipt mutated: {c1_sha}")

    c1 = json.loads(S12_PREREVEAL_RECEIPT_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(S12_POSTREVEAL_EVAL_PATH.read_text(encoding="utf-8"))

    _check(
        c1["questions_revealed"] is False
        and c1["s12_reference_archive_or_findings_opened"] is False
        and c1["proof_and_native_kernel_status"]["actual_lean4_kernel_executed"] is True,
        "Commit 1 freeze or Lean 4 verification flag failed",
    )

    coh_a = c1["cohorts_complete_partition_4096_calibration"]["cohort_a_s10_23_subrank_systems"]
    _check(
        coh_a["machines_count"] == 23
        and coh_a["stage2a_single_copy_upgraded_machines"] == 8
        and coh_a["stage2a_learned_register_upgraded_machines"] == 9
        and coh_a["stage2b_full_protocol_upgraded_machines"] == 10
        and coh_a["stage2a_unimproved_machines_nonlinear_certified"] == 14
        and coh_a["stage2b_unimproved_linear_machines_nonlinear_certified"] == 13,
        f"Unexpected S10-23 counts: {coh_a}",
    )

    sw = c1["item3_resource_storage_movement_and_deadline_sweep_on_s10_23"]
    _check(
        sw["best_asymmetric_moved_2bit_private_storage_upgraded_out_of_23"] == 11
        and sw["arms"]["add_priv_2_2_c3_tx4"]["strictly_improved_worst_endpoints_out_of_23"] == 14
        and sw["arms"]["tx_budget_5_c3"]["strictly_improved_worst_endpoints_out_of_23"] == 23,
        "Resource sweep progression 10 -> 11 (moved) -> 14 ((2,2)) -> 23 (5-tx) failed",
    )

    it5 = c2["item5_full_histories_demand_streams_safety_and_zeroshot"]
    saf = it5["five_safety_and_invariance_confirmations"]
    _check(
        it5["cpp20_vs_independent_python_simulator"]["discrepancies"] == 0
        and saf["forgetting_violations"] == 0
        and saf["wrong_per_record_certified_answers"] == 0
        and saf["local_refusal_witness_validity_rate"] == 1.0
        and saf["unreachable_record_slots_rejected"] == saf["unreachable_record_slots_tested"]
        and saf["label_permutation_mismatches"] == 0,
        f"Item 5 safety / simulator / permutation failure: {it5}",
    )

    # Spot-check independent simulator + decoder unreachable rejection directly:
    m11 = next(m for m in coh_a["machines"] if m["s10_numeric_id"] == 11)
    recs11 = independent_python_bit_serial_simulator_4096(m11["stage2a_frozen_sends"]["compiled_protocol"])
    _check(len(set(recs11)) == 8, "S10_WIRE_011 Stage 2A XOR2(m_0,m_1) must populate all 8 collector states")
    m01 = next(m for m in coh_a["machines"] if m["s10_numeric_id"] == 1)
    recs01 = independent_python_bit_serial_simulator_4096(m01["stage2b_full_protocol_free_clock"]["compiled_protocol"])
    dec01 = VerifiedRecordPredicateDecoder(recs01, 3)
    t_zero = dec01.compile_predicate_table([0] * 4096)
    _check(dec01.query_record(t_zero, 7)["outcome_kind"] == "UNREACHABLE_PAYLOAD", "Unreachable z=7 must be rejected")

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis12_isolated_redesign_worker.py",
        "llmopt/math_engine/synthesis12_prereveal_redesign.py",
        "llmopt/math_engine/synthesis12_postreveal_evaluation.py",
        "tests/test_synthesis12_question_free_redesign.py",
        "scratch/leancheck/Synthesis12RedesignProofs.lean",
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

    for jp in (S12_PREREVEAL_RECEIPT_PATH, S12_POSTREVEAL_EVAL_PATH):
        jtxt = jp.read_text(encoding="utf-8")
        _check(u_tok not in jtxt and h_tok not in jtxt, f"Privacy leak in {jp.name}")
