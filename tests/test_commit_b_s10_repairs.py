"""Permanent `-O`-Safe Regression Suite for Commit B (Synthesis 10 Audit Repairs)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis10_audit_repairs import (
    COMMIT_B_RECEIPT_PATH,
    LEAN_CERTAINTY_PATH,
    PINNED_S10_POSTREVEAL_SHA256,
    compute_boolean_anf_degree_4096,
)
from llmopt.math_engine.synthesis10_postreveal_comparison import (
    COMMIT1_S10_MANIFEST_SHA256,
    COMMIT2_S10_BLIND_RESULTS_SHA256,
    COMMIT2_S10_COMMITTED_RECORDS_SHA256,
    S10_POSTREVEAL_PATH,
)
from llmopt.math_engine.synthesis10_question_late import (
    S10_BLIND_RESULTS_PATH,
    S10_COMMITTED_RECORDS_PATH,
    S10_MANIFEST_PATH,
    LateDecodeRejectionError,
    LateDecoder,
    build_s10_bounded_plant_deck,
    compile_policy_schedule,
    learn_question_profile_from_historical_ids,
    learn_transfer_matrix_from_historical_streams,
    verify_s10_freeze_intact,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_commit_b_receipt_72904_reproduction_degree2_and_accounting() -> None:
    fchk = verify_s10_freeze_intact()
    _check(fchk["freeze_intact"] is True, "Commit-1 S10 Git-blob freeze verification failed")
    _check(
        hashlib.sha256(S10_MANIFEST_PATH.read_bytes()).hexdigest() == COMMIT1_S10_MANIFEST_SHA256
        and hashlib.sha256(S10_COMMITTED_RECORDS_PATH.read_bytes()).hexdigest() == COMMIT2_S10_COMMITTED_RECORDS_SHA256
        and hashlib.sha256(S10_BLIND_RESULTS_PATH.read_bytes()).hexdigest() == COMMIT2_S10_BLIND_RESULTS_SHA256
        and hashlib.sha256(S10_POSTREVEAL_PATH.read_bytes()).hexdigest() == PINNED_S10_POSTREVEAL_SHA256,
        "Historical S10 JSON receipts must remain untouched",
    )

    _check(COMMIT_B_RECEIPT_PATH.is_file(), "Missing Commit B receipt")
    doc = json.loads(COMMIT_B_RECEIPT_PATH.read_text(encoding="utf-8"))
    _check(doc["lean4_record_certainty_proofs"]["lean4_v4_19_0_executed_and_passed"] is True, "Lean 4 certainty check missing")

    b12 = doc["items_b1_b2_decoder_witnesses_reachability_and_deep_freeze"]
    _check(
        b12["episode_and_ledger_accounting"]["total_committed_3bit_payloads"] == 24576
        and b12["episode_and_ledger_accounting"]["total_registered_model_versions"] == 96
        and b12["local_witness_audit_on_frozen_profile_sweep"]["legacy_global_witness_wrong_record_count"] == 72904
        and b12["local_witness_audit_on_frozen_profile_sweep"]["repaired_local_witness_wrong_record_count"] == 0
        and b12["exhaustive_768_slot_and_349866_cell_verification"]["unreachable_empty_slots_rejected"] == 426
        and b12["exhaustive_768_slot_and_349866_cell_verification"]["verified_reachable_nonzero_question_cells"] == 349866,
        f"Commit B.1/B.2 check mismatch: {b12}",
    )

    b3 = doc["item_b3_s10_fb_08_collapsed_control_and_degree2_repair"]
    _check(
        b3["autonomous_discovery_claimed"] is False
        and b3["retained_collapsed_negative_control_1_18_47"]["anf_over_12bit_inputs"]["anf_degree"] == 1
        and b3["repaired_genuine_degree2_compound_1_18_322"]["anf_over_12bit_inputs"]["anf_degree"] == 2
        and b3["repaired_genuine_degree2_compound_1_18_322"]["exhaustive_4096_positives"] == 1024
        and b3["repaired_genuine_degree2_compound_1_18_322"]["unchanged_256_precommitted_records_positives"] == 58,
        f"Commit B.3 degree-2 repair check mismatch: {b3}",
    )

    b45 = doc["items_b4_b5_accounting_collector_drift_and_exposure"]
    _check(
        b45["all_4095_one_bit_linear_summaries_cpp20"]["settled_worlds_histogram"] == {"0": 4092, "2048": 3}
        and b45["collector_retention_with_same_outgoing_messages"]["original_48_machine_s10_archive"][
            "same_outgoing_messages_collector_xor_upgrades"
        ]["new_total"]
        == 368
        and b45["preserved_s09_tick62_feedback_rank_histogram"] == [4, 1, 17, 10, 43, 69]
        and b45["s10_exposure_record"]["unexposed_blind_investigator_discovery_claimed"] is False,
        f"Commit B.4/B.5 check mismatch: {b45}",
    )


def test_commit_b_live_five_outcome_decoder_and_anf_degree() -> None:
    # Quick live check of ANF degree helper and five-outcome decoder behavior:
    xor_tbl = [((u & 1) ^ ((u >> 1) & 1)) for u in range(4096)]
    and_tbl = [((u & 1) & ((u >> 1) & 1)) for u in range(4096)]
    _check(
        compute_boolean_anf_degree_4096(xor_tbl)["anf_degree"] == 1
        and compute_boolean_anf_degree_4096(and_tbl)["anf_degree"] == 2,
        "Boolean 12-variable ANF degree helper failed",
    )

    pl0 = build_s10_bounded_plant_deck()[0]
    l_cols = learn_transfer_matrix_from_historical_streams(
        [(1 << b, (1 << (b % 10))) for b in range(12)]
    )
    pi = learn_question_profile_from_historical_ids([1, 32])
    # Endpoint coordinates on pl0 uses <= 2 bits -> has unreachable payloads (`z >= 4`)!
    ver = compile_policy_schedule("endpoint_coordinates", pl0, l_cols, pi)
    dec = LateDecoder([ver])

    # Unreachable payload `z = 4` must raise `LateDecodeRejectionError(UNREACHABLE_PAYLOAD)` even on `q = 0`:
    unreach_z = next(z for z in range(8) if ver.payload_support_counts[z] == 0)
    got_unreach = False
    try:
        dec.decode_late_question(ver.model_version_id, unreach_z, 0)
    except LateDecodeRejectionError as exc:
        got_unreach = exc.outcome_kind == "UNREACHABLE_PAYLOAD"
    _check(got_unreach, "Unreachable payload must fail closed even on q=0")

    # Invalid `q = 1024` must raise `LateDecodeRejectionError(INVALID_INPUT)`:
    got_q1024 = False
    try:
        dec.decode_late_question(ver.model_version_id, 0, 1024)
    except LateDecodeRejectionError as exc:
        got_q1024 = exc.outcome_kind == "INVALID_INPUT"
    _check(got_q1024, "q=1024 must fail closed as INVALID_INPUT")

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis10_question_late.py",
        "llmopt/math_engine/synthesis10_postreveal_comparison.py",
        "llmopt/math_engine/synthesis10_audit_repairs.py",
        "tests/test_commit_b_s10_repairs.py",
        "scratch/leancheck/Synthesis10RecordCertaintyProofs.lean",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel.endswith(".py"):
            tree = ast.parse(src, filename=rel)
            _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
            _check(
                not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
                f"Built-in hash() in {rel}",
            )
        _check(u_tok not in src and h_tok not in src, f"Privacy leak in {rel}")

    r_txt = COMMIT_B_RECEIPT_PATH.read_text(encoding="utf-8")
    _check(u_tok not in r_txt and h_tok not in r_txt, "Privacy leak in Commit B receipt")
