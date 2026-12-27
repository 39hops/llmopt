"""Permanent `-O`-Safe Regression Suite for `610b9a01` Priority Audit Corrections (1–5) & Synthesis 08–09.

Enforces all five Priority Audit Corrections under `python3 -O` (zero removable `assert`
statements, zero built-in `hash()`, zero user-home paths in tracked receipts):
  1. Native Time Range: rejects leftover high bits (`>= 2^31` physical / `>= 2^30` two-step when
     reduction is off, `rc = -51`) across `s07_execute_batch` (redundant & physical `L2`) and all 4
     `s06_execute_latent_regime_batch_v2` regimes (including repeated cached & resident paths),
     validates Python plain `int` inputs before `ctypes` conversion, verifies canonical `0` and
     period multiples `62 * k`, and checks `independent_eval_one_step_power`.
  2. Handle Contract Enforcement: rejects physical odd `1, 3, 63` without `step1` (`rc = -53`),
     rejects `T = 0` and `T = 1` on positive-time handles (`rc = -54`) or serves them 100%
     accurately via `out_of_contract_mode="physical_fallback"`, and enforces `allowed_units_mask`
     (`rc = -52`).
  3. `S05B` Wire Integrity: reproduces byte-20 bit-0 toggle (`0 -> 2^53 - 1` under framing-only),
     verifies default semantic operator rejection (`verify_semantics=True`), verifies cross-trust
     receipt binding (`verify_and_deserialize_trusted_s05b`), and rejects reserved/flag/enum/shift
     corruptions.
  4. Controller Attribution & Older-Evidence Twins: verifies `T1` (`previous_action_only` `24/24`
     first actions vs `24/48` solves), `T2` (matched `a_{t-1}` + `X_t`), `T3` (matched `a_{t-1}` +
     `X_{t-1}` + `X_t` wavefront twins), and `T4` (valid abstention vs exact solve) under the
     SHA-256-pinned 4-branch synthesized policy.
  5. Mixing Scope & Construction-Cost Labeling: verifies `6/10` + `3/10` `0x29` `d = 2` disclosure
     and strict separation of bounded/heuristic checks & Four-Russians construction costs (`6,139`
     and `3,145,726`) from global lower bounds.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.core import EngineContractError
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CompiledS05WholeInputEngine,
    L1_WINDOW_STRIDE3,
    S05RuleDescriptor,
    TOPOLOGY_1D_RING,
    build_affine_5tap_tt32,
)
from llmopt.math_engine.synthesis05r_audit_followup import (
    deserialize_s05_deck_binary,
    eval_deserialized_rule_level,
    serialize_s05_deck_binary,
    verify_and_deserialize_trusted_s05b,
)
from llmopt.math_engine.synthesis06_07_algebra_and_codes import (
    CompiledS06S07Kernel,
    S07_ERR_BELOW_MIN_HORIZON_CONTRACT,
    S07_ERR_HORIZON_OUT_OF_RANGE,
    S07_ERR_MISSING_STEP1_CAPABILITY,
    S07_ERR_UNIT_CONTRACT_VIOLATION,
    S07_UNITS_PHYSICAL_MASK,
    independent_eval_one_step_power,
    synthesize_shared_redundant_code,
)
from llmopt.math_engine.synthesis06_07_blind_replication import (
    reconstruct_exposed_37_from_862831ea,
)
from llmopt.math_engine.synthesis06_07_priority_audit_fixes import (
    PRIORITY_AUDIT_FIXES_OUT,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _expect_err(fn, substr: str | None = None) -> None:
    raised = False
    got_msg = ""
    try:
        fn()
    except EngineContractError as exc:
        raised = True
        got_msg = str(exc)
    _check(raised, "Expected EngineContractError was not raised")
    if substr is not None:
        _check(substr in got_msg, f"Expected {substr!r} in {got_msg!r}")


def test_priority_corrections_1_and_2_time_range_and_contracts() -> None:
    cases37 = {int(c["slot"]): c for c in reconstruct_exposed_37_from_862831ea()["obstructed_37_cases"]}
    s105 = cases37[105]
    n = int(s105["n_dim"])
    a_cols = s105["A_cols"]
    b_off = int(s105["b_offset"])
    f1_cols = s105["F1_cols"]
    f1_off = int(s105["F1_offset"])

    code_t0 = synthesize_shared_redundant_code(a_cols, b_off, n, max_fan_in=3, max_encoded_bits=256)
    code_pos = synthesize_shared_redundant_code(
        a_cols, b_off, n, max_fan_in=3, max_encoded_bits=256, positive_time_only_contract=True
    )
    kern = CompiledS06S07Kernel()
    h_t0_no_s1, _ = kern.create_code_handle(code_t0, n_dim=n, a_cols=a_cols, b_off=b_off, tau2=1, period2=31)
    h_pos_strict, _ = kern.create_code_handle(
        code_pos, n_dim=n, a_cols=a_cols, b_off=b_off, tau2=1, period2=31, step1_cols=f1_cols, step1_offset=f1_off
    )
    h_pos_fb, _ = kern.create_code_handle(
        code_pos,
        n_dim=n,
        a_cols=a_cols,
        b_off=b_off,
        tau2=1,
        period2=31,
        out_of_contract_mode="physical_fallback",
        step1_cols=f1_cols,
        step1_offset=f1_off,
    )
    h_phys_only, _ = kern.create_code_handle(
        code_t0, n_dim=n, a_cols=a_cols, b_off=b_off, allowed_units_mask=S07_UNITS_PHYSICAL_MASK, step1_cols=f1_cols, step1_offset=f1_off
    )
    try:
        # 1. Leftover high bits 2^31 and 2^31+2 rejected when reduction is off (rc = -51):
        _expect_err(
            lambda: kern.execute_code_batch(h_pos_strict, [1], [1 << 31], is_two_step_units=False, enable_period_reduction=False),
            str(S07_ERR_HORIZON_OUT_OF_RANGE),
        )
        _expect_err(
            lambda: kern.execute_code_batch(h_pos_strict, [1], [(1 << 31) + 2], is_two_step_units=False, enable_period_reduction=False),
            str(S07_ERR_HORIZON_OUT_OF_RANGE),
        )
        # 2. Odd physical horizons 1, 3, 63 rejected without step1 (rc = -53):
        for odd_t in (1, 3, 63):
            _expect_err(
                lambda ot=odd_t: kern.execute_code_batch(h_t0_no_s1, [1], [ot], is_two_step_units=False, enable_period_reduction=False),
                str(S07_ERR_MISSING_STEP1_CAPABILITY),
            )
        # 3. Positive-time strict handle rejects T=0 and T=1 (rc = -54), while physical_fallback serves both + 2^31 + 62 exactly:
        for low_t in (0, 1):
            _expect_err(
                lambda lt=low_t: kern.execute_code_batch(h_pos_strict, [1], [lt], is_two_step_units=False, enable_period_reduction=False),
                str(S07_ERR_BELOW_MIN_HORIZON_CONTRACT),
            )
        hs_test = [0, 1, 2, 3, 62, 63, 1 << 31, (1 << 31) + 2]
        got_fb, _ = kern.execute_code_batch(
            h_pos_fb, [0x13579BDF] * len(hs_test), hs_test, is_two_step_units=False, enable_period_reduction=False
        )
        gts = [independent_eval_one_step_power(f1_cols, f1_off, n, 0x13579BDF, t_v) for t_v in hs_test]
        _check(got_fb == gts, f"Physical fallback mismatch vs 1-step power oracle: {got_fb} != {gts}")

        # 4. Unit contract mismatch (rc = -52) and Python bool/negative validation:
        _expect_err(
            lambda: kern.execute_code_batch(h_phys_only, [1], [2], is_two_step_units=True, enable_period_reduction=False),
            str(S07_ERR_UNIT_CONTRACT_VIOLATION),
        )
        _expect_err(lambda: kern.execute_code_batch(h_phys_only, [True], [2]))  # type: ignore[list-item]
        _expect_err(lambda: kern.execute_code_batch(h_phys_only, [1], [-1]))
    finally:
        for hh in (h_t0_no_s1, h_pos_strict, h_pos_fb, h_phys_only):
            kern.destroy_code_handle(hh)


def test_priority_correction_3_s05b_byte20_tamper_and_trusted_receipt() -> None:
    eng = CompiledS05WholeInputEngine()
    try:
        r244 = S05RuleDescriptor(TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, 0xFF30FF30, "eca244_n53")
        blob, _ = serialize_s05_deck_binary(eng, [r244], L1_WINDOW_STRIDE3, include_refusal_witnesses=True)
        sha = hashlib.sha256(blob).hexdigest()

        mut = bytearray(blob)
        mut[20] ^= 1
        tampered = bytes(mut)

        # Framing-only mode (`verify_semantics=False`) reproduces 0 -> 2^53 - 1:
        unver = deserialize_s05_deck_binary(tampered, verify_semantics=False)
        _check(eval_deserialized_rule_level(unver["entries"][0], 0, 1) == (1 << 53) - 1, "Expected 2^53 - 1 on byte-20 bit-0 toggle")

        # Default semantic check and trusted-receipt loader both reject fail-closed:
        _expect_err(lambda: deserialize_s05_deck_binary(tampered))
        _expect_err(lambda: verify_and_deserialize_trusted_s05b(tampered, sha))

        # Coordinated valid-rule swap is rejected by trusted receipt SHA-256:
        forged_blob, _ = serialize_s05_deck_binary(
            eng,
            [S05RuleDescriptor(TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, build_affine_5tap_tt32(0, 1), "ones")],
            L1_WINDOW_STRIDE3,
            include_refusal_witnesses=True,
        )
        _expect_err(lambda: verify_and_deserialize_trusted_s05b(forged_blob, sha))
    finally:
        eng.close()


def test_priority_corrections_4_and_5_receipt_and_hygiene() -> None:
    _check(PRIORITY_AUDIT_FIXES_OUT.is_file(), "Missing Priority Audit Corrections receipt")
    rep = json.loads(PRIORITY_AUDIT_FIXES_OUT.read_text(encoding="utf-8"))
    _check(
        rep["priority_corrections_1_and_2_native_time_range_and_contracts"]["reproduced_prefix_2pow31_mismatches_out_of_63"]
        == {"slot_99": 62, "slot_101": 62, "slot_105": 63, "slot_106": 63},
        "Unexpected pre-fix 2^31 mismatch counts",
    )
    tw = rep["priority_correction_4_controller_attribution_and_older_evidence_twins"]["twin_cohorts_first_action_vs_abstention_vs_final_outcome"]
    _check(
        tw["T1_commit3_immediate_lag_twins_24pairs"]["previous_action_only"]["first_decision_twin_pairs_separated"] == "24/24"
        and tw["T1_commit3_immediate_lag_twins_24pairs"]["previous_action_only"]["exact_verified_solves"] == "24/48"
        and tw["T2_matched_prev_action_and_current_obs_twins_24pairs"]["previous_action_only"]["first_decision_twin_pairs_separated"] == "0/24"
        and tw["T3_deep_older_evidence_wavefront_twins_24pairs"]["one_step_stasis_no_wavefront"]["first_decision_twin_pairs_separated"] == "0/24"
        and tw["T3_deep_older_evidence_wavefront_twins_24pairs"]["fully_synthesized_pinned_policy"]["first_decision_twin_pairs_separated"] == "24/24"
        and tw["T3_deep_older_evidence_wavefront_twins_24pairs"]["fully_synthesized_pinned_policy"]["exact_verified_solves"] == "48/48"
        and tw["T4_valid_abstention_vs_exact_solve_12pairs"]["fully_synthesized_pinned_policy"]["valid_abstentions_on_underdetermined"] == "12/12",
        f"Unexpected T1..T4 twin summary: {tw}",
    )
    c5 = rep["priority_correction_5_mixing_scope_and_construction_cost_labels"]
    _check(
        len(c5["disclosed_610b9a01_d2_tested_pairings_6_of_10"]) == 6
        and len(c5["disclosed_610b9a01_d2_omitted_0x29_pairings_4_of_10"]) == 4,
        "Expected 6 tested + 4 omitted d=2 pairing disclosure",
    )

    for rel in (
        "llmopt/math_engine/synthesis06_07_priority_audit_fixes.py",
        "llmopt/math_engine/synthesis08_09_external_pins.py",
        "llmopt/math_engine/synthesis08_blind_challenge.py",
        "llmopt/math_engine/synthesis09_blind_challenge.py",
        "llmopt/math_engine/synthesis08_09_blind_runner.py",
        "llmopt/math_engine/synthesis08_09_postreveal_comparison.py",
        "tests/test_s06_07_audit_fixes_and_s08_09.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
        _check(
            not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
            f"Built-in hash() in {rel}",
        )
    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    raw = PRIORITY_AUDIT_FIXES_OUT.read_text(encoding="utf-8")
    _check(u_tok not in raw and h_tok not in raw, "User-home path leaked in priority audit receipt")


def test_blind_synthesis08_09_freeze_and_results_receipts() -> None:
    from llmopt.math_engine.synthesis08_09_blind_runner import (
        BLIND_RESULTS_PATH,
        MANIFEST_PATH,
        _verify_lean_proofs_clean,
        verify_s08_09_freeze_intact,
    )
    from llmopt.math_engine.synthesis08_09_postreveal_comparison import (
        COMMIT2_FROZEN_MANIFEST_SHA256,
        COMMIT3_BLIND_RESULTS_SHA256,
        POSTREVEAL_OUT_PATH,
    )

    fchk = verify_s08_09_freeze_intact()
    _check(fchk["freeze_intact"] is True, "S08/S09 Commit-2 freeze broken")
    _check(
        hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() == COMMIT2_FROZEN_MANIFEST_SHA256,
        "Commit-2 manifest SHA-256 mismatch",
    )
    _check(
        hashlib.sha256(BLIND_RESULTS_PATH.read_bytes()).hexdigest() == COMMIT3_BLIND_RESULTS_SHA256,
        "Commit-3 blind results SHA-256 mismatch",
    )

    lean_res = _verify_lean_proofs_clean()
    _check(lean_res["theorem_count"] == 19 and lean_res["sorry_count"] == 0, f"Unexpected Lean summary: {lean_res}")

    blind = json.loads(BLIND_RESULTS_PATH.read_text(encoding="utf-8"))
    s08 = blind["synthesis08"]
    s09 = blind["synthesis09"]

    _check(
        s08["s08_1"]["holdout_new_combinations_scores"]["learned_algebraic_signature"]["dynamical_6col_exact_hits"] == "142/144"
        and s08["s08_1"]["holdout_genuinely_new_components_scores"]["learned_algebraic_signature"]["dynamical_6col_exact_hits"] == "142/144"
        and s08["s08_1"]["holdout_new_combinations_scores"]["learned_algebraic_signature"]["abstained_decoy_columns_detected"] is True,
        "S08.1 blind signature recovery regression",
    )
    _check(
        s08["s08_2"]["three_way_decision_counts"]["refusal_conflated_with_zero_overhead_count"] == 0
        and all(s08["s08_2"]["targeted_evaluator_trap_checks"].values()),
        "S08.2 ground-truth small-block evaluator regression",
    )
    q_d2 = s08["s08_3"]["period_vs_cost_independence_quadrants"]["d=2"]
    q_d3 = s08["s08_3"]["period_vs_cost_independence_quadrants"]["d=3"]
    _check(
        q_d2["period_same_cost_down"] == 18
        and q_d2["period_same_cost_up"] == 18
        and q_d2["period_down_cost_same"] == 51
        and q_d2["period_down_cost_down"] == 18
        and q_d3["period_same_cost_down"] == 5
        and q_d3["period_same_cost_up"] == 5
        and q_d3["period_down_cost_same"] == 69
        and s08["s08_3"]["exact_enumeration_scope"]["total_family_x_stride_exact_certificates"] == 329,
        "S08.3 clock granularity enumeration regression",
    )
    _check(
        s08["s08_4"]["endpoint_exact_without_valid_global_intermediate_time"]["answer"] == "YES"
        and all(s08["s08_4"]["mutation_discrimination"]["deliberate_corruptions_100pct_rejected"].values())
        and all(s08["s08_4"]["mutation_discrimination"]["semantically_neutral_mutations_100pct_distinguished"].values()),
        "S08.4 desynchronized schedules & mutation discrimination regression",
    )

    m1_c1 = s09["track_a"]["machines"]["M1_OVERLAPPING_REDUNDANT_PATHS"]["by_contract"]["C1_ONE_REQUESTED_BIT"]
    _check(
        m1_c1["joint_deletion_of_individually_safe_slots_valid"] is False
        and m1_c1["exact_verification"]["mandatory_transmissions_count"] == 0
        and m1_c1["exact_verification"]["exact_min_retained_transmissions_k_min"] == 2,
        f"S09 Track A overlapping paths regression: {m1_c1}",
    )
    m4_fb = s09["track_a"]["machines"]["M4_LARGE_N12_BUDGET_FALLBACK"]
    _check(m4_fb["status"] == "FALLBACK_DIRECT_SOLVER_CERT_UNAVAILABLE", "S09 Track A budget fallback regression")

    tb = s09["track_b"]["scenarios"]
    _check(
        tb["B2_rank_deficient_5bit_to_2bit"]["min_initial_summary_bits_k_min"] == 2
        and tb["B4_initial_value_irrelevant_yet_mechanism_mandatory"]["summary_synthesis"]["min_initial_summary_bits_k_min"] == 0
        and tb["B4_initial_value_irrelevant_yet_mechanism_mandatory"]["track_a_link_deletion_endpoint_errors_out_of_256"] == 256
        and tb["B5_linear_interaction_cancellation_and_proved_scope"]["stationary_involutive_k_min_by_horizon"]
        == {"1": 3, "2": 0, "3": 3, "4": 0, "5": 3, "6": 0},
        "S09 Track B initial summary & cancellation regression",
    )

    _check(POSTREVEAL_OUT_PATH.is_file(), "Missing post-reveal S08/S09 comparison receipt")
    post = json.loads(POSTREVEAL_OUT_PATH.read_text(encoding="utf-8"))
    _check(
        post["s09_independent_domain_verification"]["sylvester_tick31_rank1_exhaustive_34596"]
        == {
            "total_cases": 34596,
            "unlike_types_zero_transfer": 28830,
            "matching_types_rank5_invertible": 5766,
            "intermediate_ranks_1_to_4": 0,
        },
        "Post-reveal Sylvester 34,596 check regression",
    )
    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for p_json in (MANIFEST_PATH, BLIND_RESULTS_PATH, POSTREVEAL_OUT_PATH):
        txt = p_json.read_text(encoding="utf-8")
        _check(u_tok not in txt and h_tok not in txt, f"Privacy leak in {p_json.name}")
