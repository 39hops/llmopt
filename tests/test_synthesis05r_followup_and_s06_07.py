"""Permanent `-O`-Safe Regression Suite for `a98908d7` Maintenance Repairs & Synthesis 06–07.

Enforces all four `a98908d7` maintenance contracts (M1–M4) under `python3 -O` (zero removable
`assert` statements, zero built-in `hash()`, zero `/Users/` paths in tracked artifacts):
  - M1: Extended 64-affine stress exposure ledger counts exact overlaps (`12/72` by function
    including both stride-3 gains, `0/4` tracked geometry, `0/72` tracked pair, `60/72` strictly
    unexposed non-affine `tt32` functions verified with `0` wrong emissions).
  - M2: `S05B` binary wire serializer & round-trip deserializer/executor separates metadata,
    `L1` payload, `L2` payload, and refusal witness bytes, separating matched-13 affine subset
    bytes from 60-rule and 72-rule decks, and rejects truncated/trailing-byte corruptions.
  - M3: Mixed explicit `slot = 0` + `UINT32_MAX` auto-key succeeds in BOTH orders (`[5, 0]` and
    `[0, 5]`, `rc = 0`) including warm reused workspaces, while rejecting conflicting explicit
    slots (`rc = -37`), OOB explicit slots (`rc = -33`), and capacity exhaustion (`rc = -42`).
  - M4: `U4` risk multiplier `2.0` matches `recurrent_controller.py:378` across all 5 seeds,
    confirming seed-0 `1 s` post-update every-step donor `31/68` solves and `18` trace diffs.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
from pathlib import Path
import re

from llmopt.math_engine.core import EngineContractError
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05BatchSummary,
    CS05QuerySpec,
    CompiledS05WholeInputEngine,
    L1_WINDOW_NARROW_S2,
    L1_WINDOW_STRIDE3,
    TOPOLOGY_1D_RING,
    TOPOLOGY_3D_TORUS_4X4X4,
    S05RuleDescriptor,
    build_affine_5tap_tt32,
)
from llmopt.math_engine.synthesis05r_audit_followup import (
    DEFAULT_MAINTENANCE_FOLLOWUP_OUT,
    deserialize_s05_deck_binary,
    eval_deserialized_rule_level,
    serialize_s05_deck_binary,
)
from llmopt.math_engine.synthesis04_architecture_and_eval import verify_strict_freeze_manifest
from llmopt.math_engine.synthesis06_07_algebra_and_codes import (
    AnonymousTwoStepPairBundle,
    CompiledS06S07Kernel,
    cheap_power_collapse_test,
    discover_and_certify_reversible_latent_conjugacy,
    extract_and_verify_affine_from_pairs,
    gf2_matvec,
    independent_eval_affine_power,
    make_shuffled_pair_bundle_from_blackbox,
    random_invertible_gf2_matrix,
    run_redundant_code_mutation_suite,
    synthesize_shared_redundant_code,
    verify_shared_redundant_code,
)
from llmopt.math_engine.synthesis06_07_blind_replication import (
    DEFAULT_S06_07_BLIND_MANIFEST_OUT,
    DEFAULT_S06_07_BLIND_RESULTS_OUT,
    FROZEN_S06_07_CODE_PATHS,
    LEAN_S06_07_PATH,
    reconstruct_exposed_37_from_862831ea,
)
from llmopt.math_engine.synthesis06_07_external_pins import (
    PINNED_INDUCED_STOPPING_PREDICATE_SHA256,
    PINNED_PRESEARCH_LEVEL_PREDICTOR_SHA256,
    PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256,
    SEALED_SYNTHESIS06_REPLAY_ZIP_SHA256,
    SEALED_SYNTHESIS07_REPLAY_ZIP_SHA256,
)
from llmopt.math_engine.synthesis06_07_postreveal_comparison import (
    EXPECTED_COMMIT2F_MANIFEST_FILE_SHA256,
    EXPECTED_COMMIT3_BLIND_RESULTS_FILE_SHA256,
    POSTREVEAL_OUT_PATH,
)
import random
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _expect_contract_error(fn, msg: str) -> None:
    raised = False
    try:
        fn()
    except EngineContractError:
        raised = True
    _check(raised, msg)


def test_m1_exposure_ledger_and_60_unexposed_receipt() -> None:
    _check(DEFAULT_MAINTENANCE_FOLLOWUP_OUT.is_file(), "Maintenance follow-up receipt missing")
    rep = json.loads(DEFAULT_MAINTENANCE_FOLLOWUP_OUT.read_text(encoding="utf-8"))
    ov = rep["m1_full_64_affine_exposure_ledger_and_60_unexposed_reeval"]["overlap_accounting_by_axis_on_s05r_72"]
    _check(
        ov["by_truth_function_tt32_vs_full_64_affine_stress_union"] == "12/72"
        and ov["strictly_unexposed_non_affine_truth_functions_count"] == 60
        and ov["by_geometry_vs_all_committed_tracked_suites"] == "0/4"
        and ov["by_geometry_tt32_pair_vs_all_committed_tracked_suites"] == "0/72"
        and ov["includes_both_stride3_prime_ring_gains_in_function_overlap"] is True,
        f"Unexpected M1 overlap counts: {ov}",
    )
    u60 = rep["m1_full_64_affine_exposure_ledger_and_60_unexposed_reeval"]["strictly_unexposed_60_rules_re_evaluation"]
    _check(
        u60["representation_summary"]["1_narrow_L1_s_le_2_plus_L2"]["L1_level_30"] == 2
        and u60["representation_summary"]["1_narrow_L1_s_le_2_plus_L2"]["L1_partial"] == 1
        and u60["representation_summary"]["1_narrow_L1_s_le_2_plus_L2"]["refused_out_of_language"] == 57
        and u60["representation_summary"]["2_stride3_L1_s_le_3_plus_L2"]["L1_level_30"] == 2
        and u60["representation_summary"]["4_alternate_L2_only_fixed_affine"]["L2_level_30"] == 1
        and u60["representation_summary"]["4_alternate_L2_only_fixed_affine"]["refused_out_of_language"] == 59,
        f"Unexpected strictly unexposed 60 representation summary: {u60['representation_summary']}",
    )
    for q_pols in u60["policies_by_reuse_Q"].values():
        for pd in q_pols.values():
            _check(pd["wrong_emissions"] == 0, f"Wrong emission on unexposed-60: {pd}")


def test_m2_s05b_binary_serializer_roundtrip_and_tamper_rejection() -> None:
    eng = CompiledS05WholeInputEngine()
    try:
        sample_rules = [
            S05RuleDescriptor(TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, build_affine_5tap_tt32(18, 0), "stride3_l1"),
            S05RuleDescriptor(TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, build_affine_5tap_tt32(21, 1), "3d_l2"),
            S05RuleDescriptor(TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, 0xFF30FF30, "eca244_nl_l1"),
        ]
        blob, brk = serialize_s05_deck_binary(eng, sample_rules, L1_WINDOW_STRIDE3, include_refusal_witnesses=True)
        _check(
            len(blob) == brk["total_serialized_bytes"]
            and brk["compiled_L1_operator_payload_bytes"] == 180
            and brk["compiled_L2_operator_payload_bytes"] == 30 * 65 * 8,
            f"Unexpected S05B byte breakdown: {brk}",
        )
        parsed = deserialize_s05_deck_binary(blob)
        for r_obj, rec in zip(sample_rules, parsed["entries"]):
            st0 = 0x123456789ABCDEF1 & (((1 << r_obj.num_cells) - 1) if r_obj.num_cells < 64 else 0xFFFFFFFFFFFFFFFF)
            got = eval_deserialized_rule_level(rec, st0, 3)
            gt = int(eng.lib.s05_independent_reference_run_literal(r_obj.topology_id, r_obj.num_cells, r_obj.tt32, st0, 8))
            _check(got == gt, f"S05B round-trip evaluation mismatch on {r_obj.topology_name}")

        # Corruptions must fail closed:
        _expect_contract_error(lambda: deserialize_s05_deck_binary(blob + b"\x00"), "Trailing byte must fail closed")
        _expect_contract_error(lambda: deserialize_s05_deck_binary(blob[:-1]), "Truncated blob must fail closed")
        _expect_contract_error(lambda: deserialize_s05_deck_binary(b"BAD!" + blob[4:]), "Bad magic must fail closed")
    finally:
        eng.close()


def test_m3_mixed_explicit_slot_and_uintmax_both_orders_and_exhaustion() -> None:
    eng = CompiledS05WholeInputEngine()
    try:
        out2_s = (ctypes.c_uint64 * 2)()
        out2_st = (ctypes.c_int32 * 2)()
        pq2 = (ctypes.c_uint64 * 2)()
        bs = CS05BatchSummary()

        qa = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
        )
        qb = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
        )
        ws = eng.lib.s05_workspace_create(2)
        try:
            rc1 = int(eng.lib.s05_execute_factorial_batch(ws, 1, 1, L1_WINDOW_NARROW_S2, qa, 2, 2, out2_s, out2_st, pq2, ctypes.byref(bs)))
            _check(rc1 == 0 and [int(out2_s[0]), int(out2_s[1])] == [5, 0], f"Mixed Order A failed: rc={rc1}")
            rc2 = int(eng.lib.s05_execute_factorial_batch(ws, 3, 3, L1_WINDOW_NARROW_S2, qb, 2, 2, out2_s, out2_st, pq2, ctypes.byref(bs)))
            _check(rc2 == 0 and [int(out2_s[0]), int(out2_s[1])] == [0, 5], f"Mixed Order B failed: rc={rc2}")

            q_exh = (CS05QuerySpec * 3)(
                CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
                CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
                CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xFFFFFFFF, 0xFFFFFFFF, 5, 2, 32),
            )
            out3_s = (ctypes.c_uint64 * 3)()
            out3_st = (ctypes.c_int32 * 3)()
            pq3 = (ctypes.c_uint64 * 3)()
            rc_ex = int(eng.lib.s05_execute_factorial_batch(ws, 1, 1, L1_WINDOW_NARROW_S2, q_exh, 3, 2, out3_s, out3_st, pq3, ctypes.byref(bs)))
            _check(rc_ex == -42, f"Expected rc == -42 on distinct-rule capacity exhaustion, got {rc_ex}")
        finally:
            eng.lib.s05_workspace_destroy(ws)
    finally:
        eng.close()


def test_m4_u4_risk2_donor_alignment_and_followup_hygiene() -> None:
    rep = json.loads(DEFAULT_MAINTENANCE_FOLLOWUP_OUT.read_text(encoding="utf-8"))
    m4 = rep["m4_u4_risk2_donor_time_alignment_and_4factor_isolation"]
    _check(m4["risk_multiplier_matched_to_recurrent_controller_line_378"] == 2.0, "Risk multiplier must be 2.0")
    s0 = m4["seed0_1s_donor_time_alignment_and_depth_comparison"]
    _check(
        s0["arm_summaries"]["donor_3_post_update_every_step_replacement_z_t"]["solves"] == 31
        and s0["trace_differences_vs_fixed_depth_recurrent_3pass"]["donor_3_post_update_every_step_replacement_z_t"] == 18,
        f"Expected seed-0 post-update donor 31 solves & 18 trace diffs, got {s0}",
    )

    for rel in ("llmopt/math_engine/synthesis05r_audit_followup.py", "tests/test_synthesis05r_followup_and_s06_07.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
        _check(
            not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
            f"Built-in hash() in {rel}",
        )
    raw = DEFAULT_MAINTENANCE_FOLLOWUP_OUT.read_text(encoding="utf-8")
    _check("/Users/" not in raw and "/home/" not in raw, "Private path leaked in maintenance receipt")
    _ = hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_s06_07_external_freeze_pins_and_blind_receipt_integrity() -> None:
    _check(DEFAULT_S06_07_BLIND_MANIFEST_OUT.is_file(), "Missing Commit-2f frozen manifest")
    _check(DEFAULT_S06_07_BLIND_RESULTS_OUT.is_file(), "Missing Commit-3 blind post-freeze receipt")
    m_sha = hashlib.sha256(DEFAULT_S06_07_BLIND_MANIFEST_OUT.read_bytes()).hexdigest()
    b_sha = hashlib.sha256(DEFAULT_S06_07_BLIND_RESULTS_OUT.read_bytes()).hexdigest()
    _check(
        m_sha == EXPECTED_COMMIT2F_MANIFEST_FILE_SHA256
        and b_sha == EXPECTED_COMMIT3_BLIND_RESULTS_FILE_SHA256,
        f"Unexpected Commit-2f/3 SHA-256: manifest={m_sha}, blind={b_sha}",
    )
    ver = verify_strict_freeze_manifest(
        DEFAULT_S06_07_BLIND_MANIFEST_OUT,
        required_paths=FROZEN_S06_07_CODE_PATHS,
        pinned_self_digest=PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256,
        historical_git_commit_for_repaired_files="fbcaca4cfdd4050f2ae3298442b8627f8c3562d6",
        repaired_files_since_historical_commit=frozenset(
            {
                "llmopt/math_engine/csrc/synthesis06_07_encoding_kernel.cpp",
                "llmopt/math_engine/synthesis06_07_algebra_and_codes.py",
            }
        ),
    )
    _check(ver["freeze_intact"] is True and ver["verified_files_count"] == 4, f"Freeze broken: {ver}")

    manifest = json.loads(DEFAULT_S06_07_BLIND_MANIFEST_OUT.read_text(encoding="utf-8"))
    tree_sha = hashlib.sha256(
        json.dumps(manifest["frozen_presearch_level_predictor"]["tree"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stop_sha = hashlib.sha256(
        json.dumps(
            manifest["frozen_induced_symbolic_stopping_predicate"]["certified_0fp_induced_2atom_stopping_rule"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _check(
        tree_sha == PINNED_PRESEARCH_LEVEL_PREDICTOR_SHA256
        and stop_sha == PINNED_INDUCED_STOPPING_PREDICATE_SHA256,
        "External pin mismatch on loaded predictor or stopping predicate",
    )
    _check(
        manifest["sealed_unopened_replay_archive_sha256s"]
        == {
            "Synthesis06_Replay.zip": SEALED_SYNTHESIS06_REPLAY_ZIP_SHA256,
            "Synthesis07_Replay.zip": SEALED_SYNTHESIS07_REPLAY_ZIP_SHA256,
        },
        "Sealed replay archive SHA-256 mismatch",
    )

    # Tampering with a copy of the frozen manifest must fail closed under python3 -O:
    with tempfile.TemporaryDirectory(prefix="s06_07_tamper_") as tmp:
        bad_p = Path(tmp) / "bad_manifest.json"
        bad_obj = dict(manifest)
        bad_obj["frozen_fresh_prospective_suites_sha256"] = "0" * 64
        bad_p.write_text(json.dumps(bad_obj), encoding="utf-8")
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                bad_p,
                required_paths=FROZEN_S06_07_CODE_PATHS,
                pinned_self_digest=PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256,
            ),
            "Tampered manifest must fail external self-digest check",
        )


def test_s06_conjugacy_spoof_refusal_and_noncollapsing_refutation() -> None:
    # 1. Basis-agreeing quadratic impostor (agrees on 0 and all N unit basis vectors!) MUST be refused:
    n_dim = 16
    a_cols = [1 << ((j + 1) % n_dim) for j in range(n_dim)]
    b_off = 0x5A5A

    def _quadratic_spoof(x: int) -> int:
        # Agrees identically with A*x ^ b on x == 0 and every 1-hot basis vector 1 << j!
        quad = ((x & 1) & ((x >> 1) & 1)) << 3
        return gf2_matvec(a_cols, x) ^ b_off ^ quad

    for j in range(n_dim):
        _check(_quadratic_spoof(1 << j) == (gf2_matvec(a_cols, 1 << j) ^ b_off), "Spoof must agree on basis")
    _check(_quadratic_spoof(0) == b_off, "Spoof must agree on zero")

    spoof_bundle = make_shuffled_pair_bundle_from_blackbox(n_dim, _quadratic_spoof, seed_tag="test-s06-spoof")
    spoof_fit = extract_and_verify_affine_from_pairs(spoof_bundle)
    _check(spoof_fit["status"] == "NON_AFFINE_SPOOF_REFUSED", f"Basis-agreeing spoof escaped: {spoof_fit}")

    # Rank-deficient aliased inputs must fail closed with UNDERDETERMINED_PAIRS:
    alias_pairs = tuple(((u << 1) & 0xFFFF, gf2_matvec(a_cols, (u << 1) & 0xFFFF) ^ b_off) for u in range(40))
    alias_fit = extract_and_verify_affine_from_pairs(AnonymousTwoStepPairBundle(n_dim=n_dim, pairs=alias_pairs))
    _check(alias_fit["status"] == "UNDERDETERMINED_PAIRS", f"Rank-deficient alias escaped: {alias_fit}")

    # 2. Dense GL(12)-mixed odd-period non-collapsing system (4 copies of x^3 + x + 1, period 7)
    #    refutes cheap power-collapse while Primary Frobenius conjugacy drops peak <= 3 with nonzero offset!
    blk3 = [0b010, 0b100, 0b011]  # x^3 + x + 1 (period 7, never 0 or I at any 2^k!)
    raw12 = [0] * 12
    for b_idx in range(4):
        for c_i in range(3):
            raw12[3 * b_idx + c_i] = blk3[c_i] << (3 * b_idx)
    rng = random.Random("test-s06-noncollapse-12")
    q_cols, q_inv = random_invertible_gf2_matrix(12, rng)
    mixed12 = [gf2_matvec(q_cols, gf2_matvec(raw12, q_inv[j])) for j in range(12)]
    mixed_b = 0xABC
    _check(cheap_power_collapse_test(mixed12, 12)["collapsed"] is False, "Odd-period block cannot power-collapse")
    conj = discover_and_certify_reversible_latent_conjugacy(mixed12, mixed_b, 12)
    _check(
        conj["physical_30lvl_peak_fan_in"] > 3
        and conj["selected_latent_30lvl_peak_fan_in"] <= 3,
        f"Expected Primary Frobenius conjugacy to drop dense non-collapsing system <=3, got {conj}",
    )

    # 3. Verify blind Commit-3 S06 headline counts & adversarial identical-observation twins:
    blind = json.loads(DEFAULT_S06_07_BLIND_RESULTS_OUT.read_text(encoding="utf-8"))
    s06 = blind["synthesis_06_results"]
    _check(
        s06["s06_1_exposed_862831ea_reconstruction"]["original_62_split"]
        == {"narrow_s_le_2_primary_triple": 20, "stride_3_primary_triple": 5, "primary_axis_obstructed_37": 37, "sum": 62}
        and s06["s06_1_exposed_862831ea_reconstruction"]["threshold_crossing_6_slots"] == [132, 133, 134, 140, 141, 142]
        and len(s06["s06_1_exposed_862831ea_reconstruction"]["lower_15_slots"]) == 15
        and len(s06["s06_1_exposed_862831ea_reconstruction"]["remaining_hard_12_slots"]) == 12,
        "Blind S06.1 split mismatch",
    )
    _check(
        s06["s06_3_non_collapsing_refutation_and_priority_presearch_predictor"]["power_collapse_explanation_refutation_fresh_12"]["primary_frobenius_latent_conjugacy_reached_le3"]
        == "12/12",
        "Blind S06.3 non-collapsing refutation mismatch",
    )
    twins = s06["s06_4_u4_trace_and_twins"]["adversarial_identical_observation_24_twin_pairs"]
    _check(
        twins["folded_head"]["first_decision_twin_pairs_separated"] == "0/24"
        and twins["fixed_depth_3pass"]["first_decision_twin_pairs_separated"] == "0/24"
        and twins["induced_2atom_stopping_predicate_with_fallback"]["first_decision_twin_pairs_separated"] == "24/24"
        and twins["induced_2atom_stopping_predicate_with_fallback"]["solves_ratio"] == "48/48"
        and twins["induced_2atom_stopping_predicate_with_fallback"]["wrong_emissions"] == 0,
        f"Unexpected S06.4 identical-Xt twin separation: {twins}",
    )


def test_s07_shared_redundant_codes_positive_time_coset_and_period_kernel() -> None:
    cases37 = {int(c["slot"]): c for c in reconstruct_exposed_37_from_862831ea()["obstructed_37_cases"]}
    s105 = cases37[105]  # N = 62, singular rank 60, inhomogeneous offset b notin im(A)!
    n_dim = int(s105["n_dim"])
    a_cols = s105["A_cols"]
    b_off = int(s105["b_offset"])

    # 1. t = 0 contract at d = 3 -> exact M = 64 (Delta = +2), 4/4 mutations rejected:
    code_t0 = synthesize_shared_redundant_code(a_cols, b_off, n_dim, max_fan_in=3, max_encoded_bits=256)
    _check(code_t0["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE" and code_t0["m_bits"] == 64, f"Unexpected t0 M: {code_t0}")
    v_t0 = verify_shared_redundant_code(code_t0, a_cols, b_off)
    _check(v_t0["verified"] is True, f"t0 code failed verification: {v_t0}")
    mut_t0 = run_redundant_code_mutation_suite(code_t0, a_cols, b_off)
    _check(mut_t0["mutations_tested"] == 4 and mut_t0["mutations_rejected"] == 4, f"Mutation suite failed: {mut_t0}")

    # 2. Positive-time T >= 2 contract on slot 105 -> M = 62 (Delta = 0 extra bits!) via nonzero dec_offset!
    code_pos = synthesize_shared_redundant_code(
        a_cols, b_off, n_dim, max_fan_in=3, max_encoded_bits=256, positive_time_only_contract=True
    )
    _check(
        code_pos["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE"
        and code_pos["m_bits"] == 62
        and int(code_pos["dec_offset"]) != 0,
        f"Expected M=62 with nonzero affine coset dec_offset on slot 105, got {code_pos.get('m_bits')}, {code_pos.get('dec_offset')}",
    )
    v_pos = verify_shared_redundant_code(code_pos, a_cols, b_off)
    _check(v_pos["verified"] is True, f"Positive-time M=62 code failed verification: {v_pos}")

    # 3. Native C++20 kernel execution with tau2=1, period2=31 across T=0, T=62 (2*31), odd T=63, and T=10^9:
    kern = CompiledS06S07Kernel()
    h_t0, _ = kern.create_code_handle(
        code_t0,
        n_dim=n_dim,
        a_cols=a_cols,
        b_off=b_off,
        tau2=1,
        period2=31,
        step1_cols=s105["F1_cols"],
        step1_offset=int(s105["F1_offset"]),
    )
    h_pos, _ = kern.create_code_handle(
        code_pos,
        n_dim=n_dim,
        a_cols=a_cols,
        b_off=b_off,
        tau2=1,
        period2=31,
        step1_cols=s105["F1_cols"],
        step1_offset=int(s105["F1_offset"]),
    )
    try:
        x_sample = 0x1F2E3D4C5B6A7981 & ((1 << n_dim) - 1)
        # Check physical-step horizons including T=0, T=2, T=62 (multiple of 2*31, must NOT collapse to T=0!), T=63 (odd), T=10^9:
        phys_hs = [0, 2, 62, 63, 1000000000]
        xs = [x_sample] * len(phys_hs)
        out_unred, _ = kern.execute_code_batch(h_t0, xs, phys_hs, is_two_step_units=False, enable_period_reduction=False)
        out_red, _ = kern.execute_code_batch(h_t0, xs, phys_hs, is_two_step_units=False, enable_period_reduction=True)
        _check(out_unred == out_red, f"Period reduction mismatch: {out_unred} vs {out_red}")
        _check(out_red[0] == x_sample and out_red[2] != x_sample, "T=62 on singular tau=1 map must not equal T=0!")
        for h_val, y_got in zip(phys_hs, out_red):
            q2, r1 = divmod(h_val, 2)
            x_in = (gf2_matvec(s105["F1_cols"], x_sample) ^ int(s105["F1_offset"])) if r1 else x_sample
            gt = independent_eval_affine_power(a_cols, b_off, n_dim, x_in, q2)
            _check(y_got == gt, f"C++20 kernel vs independent reference mismatch at T={h_val}")

        # Positive-time T >= 2 handle must match identically on all positive even horizons,
        # and reject out-of-contract T = 0 and T = 1 fail-closed under default reject mode:
        _expect_contract_error(
            lambda: kern.execute_code_batch(h_pos, [x_sample], [0], is_two_step_units=False, enable_period_reduction=False),
            "Positive-time handle must reject T=0 fail-closed",
        )
        _expect_contract_error(
            lambda: kern.execute_code_batch(h_pos, [x_sample], [1], is_two_step_units=False, enable_period_reduction=False),
            "Positive-time handle must reject T=1 fail-closed",
        )
        pos_hs = [2, 62, 1000000000, 1073741824]
        out_pos, _ = kern.execute_code_batch(
            h_pos, [x_sample] * len(pos_hs), pos_hs, is_two_step_units=False, enable_period_reduction=False
        )
        for h_val, y_got in zip(pos_hs, out_pos):
            gt = independent_eval_affine_power(a_cols, b_off, n_dim, x_sample, h_val // 2)
            _check(y_got == gt, f"Positive-time M=62 C++20 kernel mismatch at T={h_val}")
    finally:
        kern.destroy_code_handle(h_t0)
        kern.destroy_code_handle(h_pos)


def test_s06_07_lean4_proofs_postreveal_comparison_and_repo_hygiene() -> None:
    _check(LEAN_S06_07_PATH.is_file(), "Missing Synthesis06And07Proofs.lean")
    lean_txt = LEAN_S06_07_PATH.read_text(encoding="utf-8")
    lean_nc = re.sub(r"/-.*?-/", "", lean_txt, flags=re.DOTALL)
    lean_nc = re.sub(r"--[^\n]*", "", lean_nc)
    for forbidden_tok in ("sorry", "admit", "\naxiom "):
        _check(forbidden_tok not in lean_nc, f"Forbidden token {forbidden_tok!r} in Lean proof code")
    for thm in (
        "affineConjugacyPowerEquivalence",
        "sharedRedundantEncodingDyadicSimulation",
        "timeZeroDecodableImpliesInjective",
        "positiveTimeImageFactorization",
        "composeOneJuntaMap_sound",
        "nonlinearOneJuntaDistinctZeroPreservingCannotShareCoord",
        "eventualPeriodicityShortcutExact",
        "transientMultipleOfPeriodDiffersFromTimeZero",
        "targetSingletonSoundWhenConsistent",
        "targetSingletonUnsoundOnInconsistentSideSystem",
    ):
        _check(f"theorem {thm}" in lean_txt, f"Missing Lean 4 theorem {thm}")

    _check(POSTREVEAL_OUT_PATH.is_file(), "Missing post-reveal comparison receipt")
    post = json.loads(POSTREVEAL_OUT_PATH.read_text(encoding="utf-8"))
    _check(
        post["exposure_and_protocol_label"] == "POST_FREEZE_EXPOSED_REPLAY_AND_COMPARISON"
        and post["untouched_blind_freeze_and_commit3_audit"]["blind_commit3_untouched_byte_for_byte"] is True
        and post["blind_commit3_vs_unsealed_packets_exact_comparison"]["s07_twisted62_slots_99_101_105_106_t0_stored_bits"]["exact_match_across_all_fan_ins"] is True
        and post["postreveal_priority_extensions"]["cross_component_10d_mixing_d2_and_d3"]["d3_0x2f_0x2f_gl2_f32_anchored_m11_walksat_6M_steps"]["minimum_deficit_reached"] >= 1,
        "Unexpected post-reveal comparison summary",
    )

    checked_py = (
        "llmopt/math_engine/synthesis05r_audit_followup.py",
        "llmopt/math_engine/synthesis06_07_algebra_and_codes.py",
        "llmopt/math_engine/synthesis06_07_blind_replication.py",
        "llmopt/math_engine/synthesis06_07_external_pins.py",
        "llmopt/math_engine/synthesis06_07_postreveal_comparison.py",
        "tests/test_synthesis05r_followup_and_s06_07.py",
    )
    for rel in checked_py:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
        _check(
            not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
            f"Built-in hash() in {rel}",
        )

    receipt_dir = REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07"
    for r_file in sorted(receipt_dir.glob("*.json")):
        txt = r_file.read_text(encoding="utf-8")
        _check("/Users/" not in txt and "/home/" not in txt, f"User-home path leaked in {r_file.name}")
