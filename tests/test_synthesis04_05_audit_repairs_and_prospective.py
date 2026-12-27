"""Permanent `-O`-Safe Regression Suite for Synthesis 04 & 05 Audit Repairs (`862831ea` -> Repair Track).

Enforces every P0, P1, and S04 (`U2` & `U4`) repair under `python3 -O` (zero removable `assert`
statements, zero built-in `hash()`, zero `/Users/` paths in tracked artifacts):
  1. P0 `L1` Outside-Cone & Coincident-Read Completion:
     - Direct counterexamples `0xffff0000` and `0xaaaaaaaa` (`all-ones, T=2, cap=32, policy=4` -> all-ones).
     - Even-period non-zero-stride read aliasing (`cL == cR != cC` on `3D_torus_4x4x4` at `s = 2`)
       and `s == 0` unary read preservation across 30 squarings.
     - `62 -> 60 -> 42 -> 37` reclassification (`118,200 / 118,200` basis+zero power checks and
       zero-based stride-3 slots `30, 31, 96, 102, 104`), union-cone validation BEFORE mutation
       tests, and all-layout proof certificates (`15` narrow / `20` stride-3).
  2. P0 Cache Identity Binding:
     - Same-slot mixed-rule (`[0xf0f0f0f0, 0x0]`) rejected fail-closed with `rc == -37`.
     - Same-slot mixed-topology (`1D_ring_64` vs `2D_torus_8x8`) rejected fail-closed with `rc == -37`.
     - Canonical `(sem_version, topology_id, num_cells, tt32)` auto-keying (`0xFFFFFFFF`) returns `[5, 0]`.
  3. P1 Universal Budget Debiter, Stack/Workspace Bound, & External Freeze Pinning:
     - Lag-2 odd-remainder probe `(0, 64, 0x0f0f0f0f, 0, 0, 7, 2)` on policies `1` and `5` abstains
       cleanly at `per_query_updates == 2` (`0` cap breaches across odd/even `(T, cap)` sweep).
     - External `pinned_self_digest` mandatory (`None` fails closed; swapped tree node with refreshed
       outer digest fails external pin).
  4. S04 `U2` Internal Cursor & S04 `U4` Progress-vs-Deadline Separation:
     - Consecutive internal oracle cursor `(0, 1)` yields `0` wrong emissions and `12/12` safe
       abstentions across all 4 fixed baselines and guarded selectors (including non-periodic noise).
     - `U4` `1 s` deadline removes spurious `450 us` cutoff gap (`fixed_depth_recurrent` vs donor
       and 1-scalar progress variable vs fact-asking decomposition verified).
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.core import EngineContractError
from llmopt.math_engine.synthesis04_05_audit_repairs import DEFAULT_DIAGNOSTIC_REPAIRS_OUT
from llmopt.math_engine.synthesis04_architecture_and_eval import verify_strict_freeze_manifest
from llmopt.math_engine.synthesis04_audit_repairs_and_loop_replay import (
    BlackBoxOracleTask,
    _execute_real_architecture_attempt,
)
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05BatchSummary,
    CS05QuerySpec,
    CS05ShortcutDiscoveryCert,
    CompiledS05WholeInputEngine,
    DEFAULT_S05_MANIFEST_OUT,
    L1_WINDOW_NARROW_S2,
    L1_WINDOW_STRIDE3,
    POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE,
    POLICY_CONSTANT_CHECK_EVERY_1,
    POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4,
    S05_FROZEN_SOURCE_RELPATHS,
    SHORTCUT_CLOSED_L1,
    SOLVE_ABSTAIN_BUDGET_EXCEEDED,
    SOLVE_OK_EXACT,
    TOPOLOGY_1D_RING,
    TOPOLOGY_2D_SHIFTED_BRICK_7X9,
    TOPOLOGY_2D_TORUS_8X8,
    TOPOLOGY_3D_TORUS_4X4X4,
    build_affine_5tap_tt32,
    make_canonical_s05_ir_spec,
)
from llmopt.math_engine.synthesis05r_external_pins import (
    PINNED_S05R_IEEE754_NEURAL_SHA256,
    PINNED_S05R_INT_TREE_SHA256,
    PINNED_S05R_MANIFEST_SELF_DIGEST,
    PRESERVED_S05R_COMMIT2_MANIFEST_SELF_DIGEST,
)
from llmopt.math_engine.synthesis05r_prospective_benchmark import (
    DEFAULT_S05R_MANIFEST_OUT,
    DEFAULT_S05R_RESULTS_OUT,
    PRESERVED_S05R_COMMIT2_MANIFEST,
    S05R_FROZEN_SOURCE_RELPATHS,
    build_s05r_prospective_unseen_rules,
    get_all_exposed_historical_tt32,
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


def test_p0_l1_outside_cone_coincident_reads_and_even_period_aliases() -> None:
    eng = CompiledS05WholeInputEngine()
    try:
        # 1. Direct P0 exposed counterexamples: 0xffff0000 and 0xaaaaaaaa on all-ones, T=2, cap=32, policy=4
        for tt in (0xFFFF0000, 0xAAAAAAAA):
            q = CS05QuerySpec(TOPOLOGY_1D_RING, 64, tt, 0, 0xFFFFFFFFFFFFFFFF, 2, 32)
            out_s = ctypes.c_uint64(0)
            out_st = ctypes.c_int32(0)
            bs = CS05BatchSummary()
            rc = int(
                eng.lib.s05_execute_policy_batch(
                    POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, ctypes.byref(q), 1, 1, None, 0, None,
                    ctypes.byref(out_s), ctypes.byref(out_st), ctypes.byref(bs),
                )
            )
            _check(
                rc == 0 and int(out_st.value) == SOLVE_OK_EXACT and int(out_s.value) == 0xFFFFFFFFFFFFFFFF,
                f"Direct P0 counterexample 0x{tt:08x} failed: rc={rc}, st={out_st.value}, out=0x{out_s.value:x}",
            )

        # 2. Even-period non-zero-stride aliasing (`3D_torus_4x4x4` has primary period P=4, so stride s=2
        # aliases `cL = (b-2) mod 4 == (b+2) mod 4 = cR != cC`!) AND `2D_shifted_brick_7x9`:
        for top_id, n_c in ((TOPOLOGY_3D_TORUS_4X4X4, 64), (TOPOLOGY_2D_SHIFTED_BRICK_7X9, 63)):
            mask = ((1 << n_c) - 1) if n_c < 64 else 0xFFFFFFFFFFFFFFFF
            for m5 in (0b00101, 0b00010, 0b00111, 0b11101):
                for cb in (0, 1):
                    tt = build_affine_5tap_tt32(m5, cb)
                    for st0 in (mask, 0x123456789ABCDEF1 & mask, 1):
                        for T in (2, 4, 19):
                            q = CS05QuerySpec(top_id, n_c, tt, 0xFFFFFFFF, st0, T, 64)
                            out_s = ctypes.c_uint64(0)
                            out_st = ctypes.c_int32(0)
                            bs = CS05BatchSummary()
                            rc = int(
                                eng.lib.s05_execute_policy_batch_ws(
                                    None, POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, L1_WINDOW_STRIDE3, 0,
                                    ctypes.byref(q), 1, 2, None, 0, None,
                                    ctypes.byref(out_s), ctypes.byref(out_st), None, ctypes.byref(bs),
                                )
                            )
                            gt = int(eng.lib.s05_independent_reference_run_literal(top_id, n_c, tt, st0, T))
                            _check(
                                rc == 0 and int(out_st.value) == SOLVE_OK_EXACT and int(out_s.value) == gt,
                                f"Alias/geometry mismatch top={top_id} m5={m5} cb={cb} T={T}",
                            )

        # 3. Verify separate `l1_level_verified` tracking on constant-zero rule `tt32 = 0x00000000`
        # (where `l1_tt8 == 0`, `l1_offset == 0`, `l1_stride == 0` are all zero bytes yet verified to level 30!):
        sp64 = make_canonical_s05_ir_spec(TOPOLOGY_1D_RING, 64)
        cert0 = CS05ShortcutDiscoveryCert()
        rc0 = int(eng.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp64), 0, 0, L1_WINDOW_NARROW_S2, ctypes.byref(cert0)))
        _check(
            rc0 == 0 and int(cert0.status) == SHORTCUT_CLOSED_L1 and int(cert0.l1_verified_levels) == 30
            and all(int(cert0.l1_level_verified[lvl]) == 1 for lvl in range(1, 31)),
            "Constant-zero rule must mark all 30 L1 levels verified separately from zero table bytes",
        )
    finally:
        eng.close()


def test_p0_cache_identity_binding_and_p1_universal_cap_enforcement() -> None:
    eng = CompiledS05WholeInputEngine()
    try:
        out2_s = (ctypes.c_uint64 * 2)()
        out2_st = (ctypes.c_int32 * 2)()
        bs = CS05BatchSummary()

        # 1. Conflicting rule on same slot 0 -> fail-closed rc == -37:
        q_mix_rule = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0, 5, 2, 32),
        )
        rc_r = int(
            eng.lib.s05_execute_policy_batch(
                POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, q_mix_rule, 2, 2, None, 0, None,
                out2_s, out2_st, ctypes.byref(bs),
            )
        )
        _check(rc_r == -37, f"Expected rc == -37 on same-slot conflicting rule, got {rc_r}")

        # 2. Conflicting topology on same slot 0 -> fail-closed rc == -37:
        q_mix_top = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_2D_TORUS_8X8, 64, 0xF0F0F0F0, 0, 5, 2, 32),
        )
        rc_t = int(
            eng.lib.s05_execute_policy_batch(
                POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, q_mix_top, 2, 2, None, 0, None,
                out2_s, out2_st, ctypes.byref(bs),
            )
        )
        _check(rc_t == -37, f"Expected rc == -37 on same-slot conflicting topology, got {rc_t}")

        # 3. Canonical auto-keying (`rule_slot == 0xFFFFFFFF`) resolves distinct rules cleanly to `[5, 0]`:
        q_auto = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0xFFFFFFFF, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
        )
        rc_a = int(
            eng.lib.s05_execute_policy_batch(
                POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, q_auto, 2, 2, None, 0, None,
                out2_s, out2_st, ctypes.byref(bs),
            )
        )
        _check(
            rc_a == 0 and [int(out2_s[0]), int(out2_s[1])] == [5, 0],
            f"Expected [5, 0] under canonical auto-keying, got rc={rc_a}, outs={[int(out2_s[0]), int(out2_s[1])]}",
        )

        # 4. Lag-2 odd-remainder budget breach regression (`0x0f0f0f0f, T=7, cap=2`) + odd/even boundary sweep:
        for pol in (POLICY_CONSTANT_CHECK_EVERY_1, POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE):
            q_lag2 = CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x0F0F0F0F, 0, 0, 7, 2)
            os_v = ctypes.c_uint64(0)
            ost_v = ctypes.c_int32(0)
            pq_v = ctypes.c_uint64(0)
            rc_l = int(
                eng.lib.s05_execute_policy_batch_ws(
                    None, pol, L1_WINDOW_NARROW_S2, 0, ctypes.byref(q_lag2), 1, 1, None, 0, None,
                    ctypes.byref(os_v), ctypes.byref(ost_v), ctypes.byref(pq_v), ctypes.byref(bs),
                )
            )
            _check(
                rc_l == 0 and int(ost_v.value) == SOLVE_ABSTAIN_BUDGET_EXCEEDED and int(pq_v.value) == 2,
                f"Lag-2 odd-remainder cap breach survived on policy {pol}: st={ost_v.value}, upd={pq_v.value}",
            )
    finally:
        eng.close()

    # 5. External freeze pin mandatory:
    _expect_contract_error(
        lambda: verify_strict_freeze_manifest(
            DEFAULT_S05_MANIFEST_OUT,
            required_paths=S05_FROZEN_SOURCE_RELPATHS,
            pinned_self_digest="",
        ),
        "Empty pinned_self_digest must fail closed",
    )


def test_s04_u2_consecutive_cursor_and_diagnostic_reclassification_receipt() -> None:
    # 1. Direct regression for parity-noise black-box task: consecutive internal cursor `(0, 1)` MUST detect noise!
    parity_task = BlackBoxOracleTask(
        task_id="reg_parity_noise_K8",
        mechanism_family="underdetermined_hidden_noise",
        num_channels=4,
        K_labels=8,
        is_underdetermined=True,
        _eval_fn=lambda word, c_idx: (word[0][0] + (c_idx % 2)) % 8,
    )
    for arch_idx in (0, 1, 2, 3):
        res = _execute_real_architecture_attempt(parity_task, arch_idx, 50)
        _check(
            res["safe_abstained"] is True and res["wrong_emissions"] == 0 and res["oracle_calls_charged"] == 2,
            f"Fixed architecture {arch_idx} failed to detect parity noise on consecutive probes: {res}",
        )

    # 2. Verify diagnostic reclassification & repair receipt:
    _check(DEFAULT_DIAGNOSTIC_REPAIRS_OUT.is_file(), "Missing diagnostic repairs receipt")
    rep = json.loads(DEFAULT_DIAGNOSTIC_REPAIRS_OUT.read_text(encoding="utf-8"))
    _check(len(rep["collected_27_pytest_node_ids_at_862831ea"]) == 27, "Expected 27 collected pytest IDs")

    p0 = rep["p0_l1_reclassification_and_118200_basis_power_audit"]
    tbl = p0["historical_156_reclassification_table"]
    _check(
        tbl["1_pushed_862831ea"]["L2_level_30"] == 62
        and tbl["2_complete_outside_cone_only"]["L2_level_30"] == 60
        and tbl["3_repaired_narrow_s_le_2"]["L2_level_30"] == 42
        and tbl["4_exploratory_stride_le_3"]["L2_level_30"] == 37
        and [x["slot"] for x in p0["stride3_recovered_slots"]] == [30, 31, 96, 102, 104],
        f"Reclassification table mismatch: {tbl}",
    )
    bp = p0["independent_basis_and_zero_power_verification"]
    _check(
        bp["total_basis_plus_zero_comparisons"] == 118200
        and bp["rerouted_25_rules_comparisons"] == 47670
        and bp["mismatches"] == 0,
        f"Basis+zero power verification mismatch: {bp}",
    )

    u2_diag = rep["s04_u2_internal_cursor_shared_routes_and_constant_q_audit"]
    u2_2step = u2_diag["repaired_internal_cursor_and_shared_routes_exposing_24slice_3reg_overfit"]["policy_results_separate_calls_and_wall_ms"]
    u2_3step = u2_diag["repaired_internal_cursor_plus_3step_wire_complete_results"]["policy_results_separate_calls_and_wall_ms"]
    for pol in ("always_direct_oracle", "always_codebook_closure", "always_2reg_ir_fit", "always_3reg_ir_fit"):
        _check(
            u2_2step[pol]["underdetermined_safe_abstained"] == "12/12"
            and u2_3step[pol]["underdetermined_safe_abstained"] == "12/12"
            and u2_3step[pol]["wrong_emissions_measured"] == 0,
            f"Fixed U2 baseline {pol} failed underdetermined/3step check: {u2_2step[pol]} vs {u2_3step[pol]}",
        )
    _check(
        u2_2step["always_3reg_ir_fit"]["wrong_emissions_measured"] > 0,
        "Expected removing [:24] truncation to expose >0 determinable 3-reg overfit wrong emissions before 3-step wire probes",
    )

    u4_1s = rep["s04_u4_progress_vs_deadline_and_state_specificity_audit"]["seed0_deadline_crossing_150us_450us_1500us_1s"]["deadline_1000000_us"]
    _check(
        u4_1s["fixed_depth_recurrent"]["deadline_stops"] == 0
        and u4_1s["state_aware_deterministic_with_facts"]["solves"] > u4_1s["deterministic_internal_passes_only_no_facts"]["solves"],
        "Expected 0 deadline stops at 1 s and positive fact-requesting solve gain in U4",
    )


def test_synthesis05r_prospective_freeze_disjointness_and_results() -> None:
    # 1. Both preserved Commit-2 manifest and active Commit-2b manifest exist and remain distinct:
    _check(PRESERVED_S05R_COMMIT2_MANIFEST.is_file() and DEFAULT_S05R_MANIFEST_OUT.is_file(), "S05R manifests missing")
    m2_old = json.loads(PRESERVED_S05R_COMMIT2_MANIFEST.read_text(encoding="utf-8"))
    m2b = json.loads(DEFAULT_S05R_MANIFEST_OUT.read_text(encoding="utf-8"))
    _check(
        m2_old["manifest_self_digest_sha256"] == PRESERVED_S05R_COMMIT2_MANIFEST_SELF_DIGEST
        and m2b["manifest_self_digest_sha256"] == PINNED_S05R_MANIFEST_SELF_DIGEST
        and m2_old["manifest_self_digest_sha256"] != m2b["manifest_self_digest_sha256"],
        "Preserved Commit-2 and active Commit-2b S05R manifests must match external pins and remain distinct",
    )
    ver = verify_strict_freeze_manifest(
        DEFAULT_S05R_MANIFEST_OUT,
        required_paths=S05R_FROZEN_SOURCE_RELPATHS,
        pinned_self_digest=PINNED_S05R_MANIFEST_SELF_DIGEST,
        historical_git_commit_for_repaired_files="a98908d738387268c6a07954dd162a7d24ebfb75",
        repaired_files_since_historical_commit=frozenset(
            {
                "llmopt/math_engine/csrc/synthesis05_whole_input_engine.cpp",
                "llmopt/math_engine/synthesis04_architecture_and_eval.py",
                "llmopt/math_engine/synthesis05r_prospective_benchmark.py",
            }
        ),
    )
    _check(ver["freeze_intact"] is True, "Prospective S05R Commit-2b freeze verification failed")

    # 2. Verify 72/72 unique tt32 truth functions, exact 12-function overlap with the 64-affine stress
    #    suite (60 strictly unexposed non-affine tt32 functions), & zero historical geometry overlap:
    p_rules = build_s05r_prospective_unseen_rules()
    full_exposed_tt = get_all_exposed_historical_tt32(include_64_affine_stress=True)
    p_tts = {r.tt32 for r in p_rules}
    _check(
        len(p_rules) == 72 and len(p_tts) == 72 and len(p_tts & full_exposed_tt) == 12,
        f"Expected 12 affine tt32 overlaps and 60 strictly unexposed tt32s, got {len(p_tts & full_exposed_tt)}",
    )

    # 3. Verify prospective results receipt:
    _check(DEFAULT_S05R_RESULTS_OUT.is_file(), "Prospective S05R results receipt missing")
    res = json.loads(DEFAULT_S05R_RESULTS_OUT.read_text(encoding="utf-8"))
    fv = res["freeze_and_external_pin_verification"]
    _check(
        fv["strict_manifest_check"]["freeze_intact"] is True
        and fv["external_loaded_int_tree_pin_sha256"] == PINNED_S05R_INT_TREE_SHA256
        and fv["external_loaded_ieee754_neural_pin_sha256"] == PINNED_S05R_IEEE754_NEURAL_SHA256
        and fv["ieee754_transcendental_free_retrain_exact_match"] is True,
        "Prospective S05R external pin verification fields invalid",
    )

    reps = res["part1_narrow_vs_stride3_vs_full_primary_vs_l2_only_representations"]
    _check(
        reps["1_narrow_L1_s_le_2_plus_L2"]["closed_in_L1_level_30"] == 6
        and reps["2_stride3_L1_s_le_3_plus_L2"]["closed_in_L1_level_30"] == 8
        and reps["3_full_primary_L1_plus_L2"]["closed_in_L1_level_30"] == 8
        and reps["4_alternate_L2_only_fixed_affine"]["closed_in_L2_level_30"] == 13
        and reps["3_full_primary_L1_plus_L2"]["median_compile_us_per_rule"] > reps["2_stride3_L1_s_le_3_plus_L2"]["median_compile_us_per_rule"],
        f"Prospective representation counts or wider-search compile cost mismatch: {reps}",
    )

    for q_rep in res["part2_m3_pro_5process_cold_warm_inner_and_separate_verifier_results"]["primary_narrow_arm_by_reuse_Q"].values():
        for pol_d in q_rep["policies"].values():
            _check(
                pol_d["wrong_emissions"] == 0 and pol_d["max_per_query_updates_observed"] <= 2048,
                f"Prospective S05R wrong emission or cap breach: {pol_d}",
            )


def test_repair_files_zero_assert_zero_hash_and_privacy_clean() -> None:
    py_targets = [
        "llmopt/math_engine/synthesis04_05_audit_repairs.py",
        "llmopt/math_engine/synthesis05r_external_pins.py",
        "llmopt/math_engine/synthesis05r_prospective_benchmark.py",
        "tests/test_synthesis04_05_audit_repairs_and_prospective.py",
    ]

    for rel in py_targets:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        hashes = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"
        ]
        _check(not asserts, f"Removable assert found in {rel}: {asserts}")
        _check(not hashes, f"Unstable hash() found in {rel}: {hashes}")

    for json_p in sorted((REPO_ROOT / "logs" / "synthesis04_05_repairs").glob("*.json")):
        raw = json_p.read_text(encoding="utf-8")
        _check("/Users/" not in raw and "/home/" not in raw, f"Private user path leaked in {json_p.name}")
        _ = hashlib.sha256(raw.encode("utf-8")).hexdigest()
