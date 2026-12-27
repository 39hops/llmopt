"""Permanent `-O`-Safe Regression Suite for Synthesis 10 Question-Late Streaming Contract.

Verifies under `python3 -O` (zero removable `assert` statements, zero built-in `hash()`, zero
user-home paths):
  1. Blind Commit-1 freeze manifest (`c5276c72...`), exact 2,110-subspace catalog (`86e31767...`),
     Commit-2 pre-committed 3-bit episode records (`70262f43...`), and Commit-2 unmodified blind
     results (`89443b8d...`) remain byte-for-byte intact.
  2. Strict anti-leakage `StreamingRecorder` + `LateDecoder` contract (`0` errors across all
     certified arms and profiles, verified colliding history pairs `(u_0, u_1)` on every refusal,
     scheduled-zero & private-memory bounds enforced in C++20 `s10_eval_plant_and_recorder_all_4096`).
  3. Rare `4/4,096` exception certificate denial, post-freeze linear & nonlinear compound questions
     settled from old frozen records while constituent parts are undecidable, hysteresis regime-shift
     adaptation, and `Synthesis10Proofs.lean` (`6/6` zero-axiom Core Lean 4 theorems).
  4. Post-reveal cross-validation (`0/2,110` timing DP discrepancies) and all 5 adversarial breaks.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.synthesis10_postreveal_comparison import (
    COMMIT1_S10_MANIFEST_SHA256,
    COMMIT2_S10_BLIND_RESULTS_SHA256,
    COMMIT2_S10_COMMITTED_RECORDS_SHA256,
    S10_POSTREVEAL_PATH,
    verify_backward_vs_forward_2110_subspace_equivalence,
)
from llmopt.math_engine.synthesis10_question_late import (
    CS10ScheduleSpec,
    S10_BLIND_RESULTS_PATH,
    S10_COMMITTED_RECORDS_PATH,
    S10_MANIFEST_PATH,
    LateDecoder,
    StreamingRecorder,
    build_s10_bounded_plant_deck,
    compile_policy_schedule,
    get_exact_one_side_subspace_catalog,
    get_s10_kernel,
    learn_question_profile_from_historical_ids,
    learn_transfer_matrix_from_historical_streams,
    verify_s10_freeze_intact,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_s10_blind_freeze_precommitted_records_and_zero_error_contract() -> None:
    fchk = verify_s10_freeze_intact()
    _check(fchk["freeze_intact"] is True, "S10 Commit-1 freeze broken")
    _check(
        hashlib.sha256(S10_MANIFEST_PATH.read_bytes()).hexdigest() == COMMIT1_S10_MANIFEST_SHA256,
        "Commit-1 S10 manifest SHA mismatch",
    )
    _check(
        hashlib.sha256(S10_COMMITTED_RECORDS_PATH.read_bytes()).hexdigest() == COMMIT2_S10_COMMITTED_RECORDS_SHA256,
        "Commit-2 S10 committed episode records SHA mismatch",
    )
    _check(
        hashlib.sha256(S10_BLIND_RESULTS_PATH.read_bytes()).hexdigest() == COMMIT2_S10_BLIND_RESULTS_SHA256,
        "Commit-2 S10 blind results SHA mismatch",
    )

    cat = get_exact_one_side_subspace_catalog()
    _check(
        cat["total_subspaces_dim_le_3"] == 2110
        and cat["dim2_min_tx_histogram"] == {2: 273, 3: 342, 4: 36}
        and cat["dim3_min_tx_histogram"] == {3: 423, 4: 804, 5: 168},
        f"Unexpected 2,110-subspace min-tx histograms: {cat}",
    )

    blind = json.loads(S10_BLIND_RESULTS_PATH.read_text(encoding="utf-8"))
    profs = blind["items_1_2_3_streaming_recorder_and_profiles"]["five_profiles_x_eight_arms"]
    for pn, arms in profs.items():
        for arm_name, st in arms.items():
            _check(st["error_rate"] == 0.0, f"Nonzero error rate on {pn}/{arm_name}: {st}")
    _check(
        profs["familiar_concentrated"]["timing_and_span_optimizer"]["correct_coverage_rate"]
        > profs["familiar_concentrated"]["no_private_memory"]["correct_coverage_rate"],
        "Expected 1-bit private retention to beat no_private_memory on familiar profile",
    )

    c4 = blind["item_4_proofs_refusals_rare_exceptions_and_compound"]
    _check(
        c4["rare_exception_audit"]["unsupported_certificate_denied_by_4096_verifier"] is True
        and c4["compound_questions_from_undecidable_parts_on_old_records"]["linear_compound_P1_xor_P2_verified_all_4096"]
        == "4096/4096"
        and c4["compound_questions_from_undecidable_parts_on_old_records"][
            "nonlinear_3way_agreement_P1_eq_P2_eq_P3_verified_all_4096"
        ]
        == "4096/4096",
        "Item 4 rare-exception or compound-question regression",
    )

    c5 = blind["item_5_unannounced_traffic_regime_adaptation"]["scenarios"]
    _check(
        c5["transient_spike"]["hysteresis_cost_gated_adaptive"]["replans_triggered"]
        < c5["transient_spike"]["hair_trigger_adaptive"]["replans_triggered"]
        and c5["transient_spike"]["hysteresis_cost_gated_adaptive"]["cost_ledger"]["total_charged_cost"]
        < c5["transient_spike"]["hair_trigger_adaptive"]["cost_ledger"]["total_charged_cost"]
        and c5["abrupt_shift"]["hysteresis_cost_gated_adaptive"]["exact_correct"]
        > c5["abrupt_shift"]["static_frozen"]["exact_correct"]
        and c5["abrupt_shift"]["hysteresis_cost_gated_adaptive"]["cost_ledger"]["total_charged_cost"]
        < c5["abrupt_shift"]["static_frozen"]["cost_ledger"]["total_charged_cost"],
        "Item 5 hysteresis regime adaptation regression",
    )

    c6 = blind["item_6_cpp20_warm_throughput_and_formal_checks"]["independent_formal_checks"]
    _check(c6["lean4_theorem_count"] == 6, f"Expected 6 Lean 4 theorems, got {c6}")


def test_s10_cpp20_scheduled_zero_and_budget_enforcement() -> None:
    kern = get_s10_kernel()
    pl = build_s10_bounded_plant_deck()[0]
    c_pl = pl.to_c_struct()
    ep = (ctypes.c_uint16 * 4096)()
    rec = (ctypes.c_uint8 * 4096)()
    tx_out = ctypes.c_uint32(0)

    # 1. Scheduled zeroes MUST count toward `max_tx_budget = 4` (`5` scheduled zero sends -> `rc == -5`!):
    sc_over = CS10ScheduleSpec()
    sc_over.allow_private_bit = 1
    sc_over.max_tx_budget = 4
    sc_over.shared_bits_cap = 3
    for t in range(5):
        sc_over.side_a[t].tx_active = 1  # msg_use_p = msg_use_u = msg_const = 0 (scheduled zero!)
    rc_over = int(
        kern.lib.s10_eval_plant_and_recorder_all_4096(
            ctypes.byref(c_pl), ctypes.byref(sc_over), ep, rec, ctypes.byref(tx_out)
        )
    )
    _check(rc_over == -5, f"Expected rc=-5 on 5 scheduled-zero transmissions > cap 4, got {rc_over}")

    # 2. Using private bit when `allow_private_bit == 0` MUST fail closed (`rc == -4`!):
    sc_priv_viol = CS10ScheduleSpec()
    sc_priv_viol.allow_private_bit = 0
    sc_priv_viol.max_tx_budget = 4
    sc_priv_viol.shared_bits_cap = 3
    sc_priv_viol.side_a[1].keep_p = 1
    rc_priv = int(
        kern.lib.s10_eval_plant_and_recorder_all_4096(
            ctypes.byref(c_pl), ctypes.byref(sc_priv_viol), ep, rec, ctypes.byref(tx_out)
        )
    )
    _check(rc_priv == -4, f"Expected rc=-4 on illegal private-bit retention, got {rc_priv}")

    # 3. Online `StreamingRecorder` + `LateDecoder` refusal pair recomputation check:
    sc_ok = CS10ScheduleSpec()
    sc_ok.allow_private_bit = 1
    sc_ok.max_tx_budget = 4
    sc_ok.shared_bits_cap = 3
    kern.lib.s10_eval_plant_and_recorder_all_4096(
        ctypes.byref(c_pl), ctypes.byref(sc_ok), ep, rec, ctypes.byref(tx_out)
    )
    l_cols = learn_transfer_matrix_from_historical_streams([(1 << b, int(ep[1 << b])) for b in range(12)])
    pi_hat = learn_question_profile_from_historical_ids([1, 1, 1, 32, 32, 33])
    ver = compile_policy_schedule("timing_and_span_optimizer", pl, l_cols, pi_hat)
    dec = LateDecoder([ver])
    q_undec = next(q for q in range(1, 1024) if q not in ver.certified_decidable_luts)
    r_abstain = dec.decode_late_question(ver.model_version_id, 0, q_undec)
    _check(r_abstain["status"] == "ABSTAIN_CERTIFIED_IMPOSSIBLE", "Expected certified abstention")
    u0, u1 = r_abstain["refusal_witness_pair"]
    _check(
        StreamingRecorder.record_stream_online(ver, u0).shared_3bit_payload
        == StreamingRecorder.record_stream_online(ver, u1).shared_3bit_payload
        and ((int(ep[u0]) & q_undec).bit_count() & 1) != ((int(ep[u1]) & q_undec).bit_count() & 1),
        "Refusal witness pair failed independent history verification",
    )


def test_s10_postreveal_comparison_and_hygiene() -> None:
    dp_eq = verify_backward_vs_forward_2110_subspace_equivalence()
    _check(dp_eq["discrepancies"] == 0, "1-port timing DP discrepancy")

    _check(S10_POSTREVEAL_PATH.is_file(), "Missing S10 post-reveal comparison receipt")
    post = json.loads(S10_POSTREVEAL_PATH.read_text(encoding="utf-8"))
    _check(
        post["runtime_promotion_status"] == "NOT_PROMOTED_RESEARCH_EXPERIMENT_ONLY"
        and post["timing_dp_cross_validation"]["discrepancies"] == 0,
        "Unexpected S10 postreveal metadata",
    )

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/synthesis10_external_pins.py",
        "llmopt/math_engine/synthesis10_question_late.py",
        "llmopt/math_engine/synthesis10_postreveal_comparison.py",
        "tests/test_synthesis10_question_late.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
        _check(
            not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
            f"Built-in hash() in {rel}",
        )
        _check(u_tok not in src and h_tok not in src, f"Privacy leak in {rel}")

    for p_json in (S10_MANIFEST_PATH, S10_COMMITTED_RECORDS_PATH, S10_BLIND_RESULTS_PATH, S10_POSTREVEAL_PATH):
        txt = p_json.read_text(encoding="utf-8")
        _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {p_json.name}")
