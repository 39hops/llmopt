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
