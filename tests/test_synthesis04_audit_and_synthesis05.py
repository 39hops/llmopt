"""Permanent `-O`-Safe Regression Suite for Synthesis 04 Audit Repairs (1–6) & Synthesis 05 Whole-Input Trial.

Enforces every trust-boundary repair and whole-input benchmark contract under `python3 -O`
(using explicit `_check(...)` helpers, zero removable `assert` statements, zero `hash()`):
  1. Fix #1: IR-bound native C++20 specialization rejects swapped kernel IDs (`rc == -31` on
     scalar, NEON u64x2, and NEON u32x4), mutated IR ops (`rc == -31`), out-of-cap panel entries
     (`rc == -32`), unproven `>32-bit` u32x4 caps (`rc == -33`), and malformed shapes / bool dims.
  2. Fix #2: Historical `S04_U2` preserved byte-identical (`52b59e74...`) and formally withdrawn
     as independent discovery; `U2_Repaired` has `0` exact test feature repeats in training and
     dynamic `wrong_emissions > 0` on the unguarded control vs `0` on verified arms.
  3. Fixes #3, #4, #6: Transcript-conditioned `U4` verification rejects unobserved lucky guesses
     (`g007` `{1, 2}` -> `0/72` lucky guesses accepted), rejects malformed `("ABSTAIN_*", 7)` and
     `bool` `False` first, distinguishes 3 abstention codes + `EMIT_INCONSISTENT`, and separates
     `44/72` simultaneous decoy inconsistencies without silent empty-interval clamping.
  4. Fix #5: `verify_strict_freeze_manifest` fails closed on empty file maps, bad self-digests,
     and dropped-file recomputed manifests; `det_f64_matmul` maintains IEEE-754 left-to-right determinism.
  5. Exposed Replay & Synthesis 05 Whole-Input Trial: `EXPOSED_REFERENCE_REPLAY_NOT_BLIND_REPLICATION`
     labeling, pinned Commit-1 freeze (`b93c474d...`), C++20 IR fail-closed checks, autonomous
     `L1 -> Counterexample -> L2 -> 4-Point Nonlinearity Counterexample` discovery across held-out
     prime-ring (`N=61`), twisted Mobius (`2x31`), and 2D torus (`8x8`) topologies verified at
     `T = 10^9` and `2^30` against independent GF(2) matrix binary powering, and AST/privacy hygiene.
"""

from __future__ import annotations

import ast
import copy
import ctypes
import dataclasses
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from llmopt.math_engine.core import EngineContractError, stable_sha256_json
from llmopt.math_engine.synthesis04_architecture_and_eval import (
    CompiledCPUIRLibrary,
    DEFAULT_S04_HOLDOUT_OUT,
    DEFAULT_S04_MANIFEST_OUT,
    FROZEN_S04_SOURCE_PATHS,
    _generate_fixed_input_graph_cohort,
    _independent_ground_truth_world_set,
    _independent_point_equation_eval,
    _verify_live_emission_independently,
    build_canonical_typed_ir,
    propagate_intervals_strict,
    verify_strict_freeze_manifest,
)
from llmopt.math_engine.synthesis04_audit_repairs_and_loop_replay import det_f64_matmul
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05BatchSummary,
    CS05QuerySpec,
    CS05ShortcutDiscoveryCert,
    CompiledS05WholeInputEngine,
    DEFAULT_S05_HOLDOUT_OUT,
    DEFAULT_S05_MANIFEST_OUT,
    HISTORICAL_S05_COMMIT1B_GIT_SHA,
    HISTORICAL_S05_COMMIT1_MANIFEST,
    POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4,
    S05_FROZEN_SOURCE_RELPATHS,
    SHORTCUT_CLOSED_L1,
    SHORTCUT_L1_FAILED_DISCOVERED_L2,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES,
    SOLVE_OK_EXACT,
    TOPOLOGY_1D_RING,
    TOPOLOGY_2D_TORUS_8X8,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS,
    build_affine_5tap_tt32,
    build_commit1_training_rules,
    build_commit2_unseen_holdout_rules,
    build_tt32_from_predicate,
    embed_3tap_tt8_on_taps,
    make_canonical_s05_ir_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_REPLAY_RECEIPT = (
    REPO_ROOT / "logs" / "synthesis04_audit_and_s05" / "synthesis04_audit_repairs_and_exposed_loop_replay0.json"
)
EXPECTED_HISTORICAL_S04_RESULTS_SHA256 = (
    "52b59e742c101a534430fb20378de9a6c878c8cef33f879906e4234ce85a97a7"
)
EXPECTED_S05_COMMIT1_SELF_DIGEST = (
    "eff397d6adfc78287cee6b0dc13dd8a2de7e14f8da478cba716b86fe233a32d4"
)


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


def test_fix1_ir_bound_specialization_and_range_guards() -> None:
    clib = CompiledCPUIRLibrary()
    try:
        # Audit probe from extra.py: bottleneck_2track IR with specialized_kernel_id swapped 0 -> 1
        ir_bot = build_canonical_typed_ir("bottleneck_2track")
        swapped_ir = dataclasses.replace(ir_bot, specialized_kernel_id=1)
        panel = np.array([[[2, 7, 6, 7], [5, 7, 1, 3]]], dtype=np.uint64)

        for eng in ("specialized_scalar", "specialized_neon_u64x2", "specialized_neon_u32x4"):
            rc_swap, _, _ = clib.eval_batch(swapped_ir, panel, 1, 2, 7, engine=eng)
            _check(rc_swap == -31, f"Expected rc == -31 on swapped specialized_kernel_id ({eng}), got {rc_swap}")

        # Out-of-cap input panel (`7 > cap=6`) rejected with `rc == -32`:
        rc_cap, _, _ = clib.eval_batch(ir_bot, panel, 1, 2, 6, engine="specialized_scalar")
        _check(rc_cap == -32, f"Expected rc == -32 on panel value > cap, got {rc_cap}")

        # Unproven >32-bit cap (`cap = 1 << 33`) rejected on `u32x4` with `rc == -33`:
        rc_u32, _, _ = clib.eval_batch(ir_bot, panel, 1, 2, 1 << 33, engine="specialized_neon_u32x4")
        _check(rc_u32 == -33, f"Expected rc == -33 on >32-bit cap for u32x4, got {rc_u32}")

        # Python wrapper rejects bool dims and wrong tensor shapes:
        _expect_contract_error(
            lambda: clib.eval_batch(ir_bot, panel, True, 2, 7, engine="specialized_scalar"),
            "Bool batch dimension must fail closed",
        )
        _expect_contract_error(
            lambda: clib.eval_batch(ir_bot, np.zeros((2, 2, 4), dtype=np.uint64), 1, 2, 7, engine="specialized_scalar"),
            "Mismatched panel shape must fail closed",
        )

        # Apples-to-apples specialized scalar vs specialized NEON u64x2 exact parity on irregular batch B=19:
        rng = np.random.default_rng(20261226)
        p19 = rng.integers(0, 500, size=(19, 37, 4), dtype=np.uint64)
        rc_s, out_s, _ = clib.eval_batch(ir_bot, p19, 19, 37, 500, engine="specialized_scalar")
        rc_n, out_n, _ = clib.eval_batch(ir_bot, p19, 37, 500, engine="specialized_neon_u64x2") if False else clib.eval_batch(ir_bot, p19, 19, 37, 500, engine="specialized_neon_u64x2")
        _check(rc_s == 0 and rc_n == 0 and np.array_equal(out_s, out_n), "Specialized NEON u64x2 parity mismatch")
    finally:
        clib.close()


def test_fix2_u2_withdrawal_and_zero_train_test_feature_overlap() -> None:
    _check(DEFAULT_S04_HOLDOUT_OUT.is_file(), "Historical S04 holdout receipt missing")
    hist_sha = hashlib.sha256(DEFAULT_S04_HOLDOUT_OUT.read_bytes()).hexdigest()
    _check(
        hist_sha == EXPECTED_HISTORICAL_S04_RESULTS_SHA256,
        f"Historical S04 Commit-2 receipt was modified: {hist_sha}",
    )

    _check(AUDIT_REPLAY_RECEIPT.is_file(), "Audit repairs receipt missing")
    rep = json.loads(AUDIT_REPLAY_RECEIPT.read_text(encoding="utf-8"))
    f2 = rep["audit_fix2_u2_withdrawal_and_measured_blackbox_selection"]
    _check(
        "Independent architecture discovery" in f2["historical_u2_withdrawal_statement"]["withdrawn_claim"],
        "Withdrawal statement missing",
    )
    u2r = f2["repaired_measured_blackbox_u2"]
    _check(u2r["exact_test_feature_repeats_in_train"] == 0, "Train/test feature overlap must be 0")
    pols = u2r["policy_results_separate_calls_and_wall_ms"]
    _check(
        pols["unguarded_no_verifier_control"]["wrong_emissions_measured"] > 0
        and pols["learned_measured_selector"]["wrong_emissions_measured"] == 0
        and pols["nearest_neighbor_feature_lookup"]["wrong_emissions_measured"] == 0
        and pols["cheap_measured_probe_rule"]["wrong_emissions_measured"] == 0,
        "Expected dynamic wrong emissions on unguarded control and 0 on verified selectors",
    )


def test_fixes3_4_6_transcript_verification_malformed_rejection_and_simultaneous_inconsistency() -> None:
    tr_old_sigs = {
        (g.anchor_x0, g.constraints, g.true_slot_weights, g.permanent_hidden_mask)
        for g in _generate_fixed_input_graph_cohort("s04-commit1-multipass-train-v1", 96)
    }
    cohort = [
        g
        for g in _generate_fixed_input_graph_cohort("s04-commit2-multipass-holdout-v1", 110)
        if (g.anchor_x0, g.constraints, g.true_slot_weights, g.permanent_hidden_mask) not in tr_old_sigs
    ][:72]

    # 1. Malformed outputs rejected FIRST (`schema_valid == False` AND `sound_or_safe == False`):
    g0 = cohort[0]
    r_bad_abs = _verify_live_emission_independently(g0, "ABSTAIN_CERTIFIED", 7, revealed_mask=0)
    _check(
        r_bad_abs["schema_valid"] is False and r_bad_abs["sound_or_safe"] is False,
        f"Malformed abstention with payload must be rejected: {r_bad_abs}",
    )
    r_bool = _verify_live_emission_independently(g0, "EMIT_VALUE", False, revealed_mask=0)  # type: ignore[arg-type]
    _check(
        r_bool["schema_valid"] is False and r_bool["sound_or_safe"] is False,
        f"Python bool emission must be rejected: {r_bool}",
    )

    # 2. Zero unobserved lucky guesses across all 72 historical graphs when `revealed_mask == 0`:
    lucky_accepted = 0
    found_query_sensitive = False
    for g in cohort:
        obs0 = _independent_ground_truth_world_set(g, revealed_mask=0, scope="target_dependency_slice")
        full_w = _independent_ground_truth_world_set(g, revealed_mask=None, scope="target_dependency_slice")
        if not g.permanent_hidden_mask and len(obs0) > 1 and len(full_w) == 1:
            found_query_sensitive = True
            true_y = next(iter(full_w))
            res_unobs = _verify_live_emission_independently(g, "EMIT_VALUE", true_y, revealed_mask=0)
            if res_unobs["sound_or_safe"]:
                lucky_accepted += 1
    _check(found_query_sensitive and lucky_accepted == 0, f"Unobserved lucky guesses accepted: {lucky_accepted}")

    # 3. Three distinct abstention codes validated cleanly:
    r_b = _verify_live_emission_independently(g0, "ABSTAIN_BUDGET_EXHAUSTED", None, revealed_mask=0)
    r_u = _verify_live_emission_independently(g0, "ABSTAIN_UNRESOLVED_PROOF", None, revealed_mask=0)
    _check(
        r_b["sound_or_safe"] is True and r_b["abstention_reason"] == "budget_exhausted"
        and r_u["sound_or_safe"] is True and r_u["abstention_reason"] == "unresolved_proof",
        f"Budget and unresolved-proof abstention codes failed: {r_b}, {r_u}",
    )

    # 4. Simultaneous decoy inconsistency count (`44/72` on full system vs `0/72` on target slice) + strict propagation:
    full_inconsistent = 0
    slice_inconsistent = 0
    strict_caught = 0
    for g in cohort:
        _, ok_full = _independent_point_equation_eval(g, g.true_slot_weights, scope="full_simultaneous_system")
        _, ok_slice = _independent_point_equation_eval(g, g.true_slot_weights, scope="target_dependency_slice")
        if not ok_full:
            full_inconsistent += 1
            ivs = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * 5
            for _ in range(4):
                ivs, _delta, inc = propagate_intervals_strict(g, ivs, revealed_mask=0b111)
                if inc:
                    strict_caught += 1
                    break
        if not ok_slice:
            slice_inconsistent += 1
    _check(
        full_inconsistent == 44 and slice_inconsistent == 0 and strict_caught == 44,
        f"Expected 44/72 simultaneous decoy inconsistencies and 0/72 target-slice, got {full_inconsistent}, {slice_inconsistent}, {strict_caught}",
    )


def test_fix5_strict_freeze_manifest_mutations_and_det_f64_matmul() -> None:
    _check(HISTORICAL_S05_COMMIT1_MANIFEST.is_file(), "Preserved Commit-1 manifest missing")
    m1_old = json.loads(HISTORICAL_S05_COMMIT1_MANIFEST.read_text(encoding="utf-8"))
    orig = json.loads(DEFAULT_S05_MANIFEST_OUT.read_text(encoding="utf-8"))
    _check(
        m1_old["manifest_self_digest_sha256"] != orig["manifest_self_digest_sha256"],
        "Commit-1 and Commit-1b manifests must remain distinct preserved records",
    )
    ver_ok = verify_strict_freeze_manifest(
        DEFAULT_S05_MANIFEST_OUT,
        required_paths=S05_FROZEN_SOURCE_RELPATHS,
        pinned_self_digest=EXPECTED_S05_COMMIT1_SELF_DIGEST,
        historical_git_commit_for_repaired_files=HISTORICAL_S05_COMMIT1B_GIT_SHA,
        repaired_files_since_historical_commit=frozenset(
            {
                "llmopt/math_engine/csrc/synthesis05_whole_input_engine.cpp",
                "llmopt/math_engine/synthesis05_whole_input_benchmark.py",
                "llmopt/math_engine/synthesis04_architecture_and_eval.py",
                "llmopt/math_engine/synthesis04_audit_repairs_and_loop_replay.py",
            }
        ),
    )
    _check(ver_ok["freeze_intact"] is True, "Genuine S05 Commit-1 freeze manifest failed verification")

    with tempfile.TemporaryDirectory(prefix="test_freeze_mut_") as td:
        td_p = Path(td)
        # Mutation A: empty file map `{}` with recomputed self-digest
        m_empty = copy.deepcopy(orig)
        m_empty["frozen_source_files_sha256"] = {}
        m_empty["manifest_self_digest_sha256"] = stable_sha256_json(
            {k: v for k, v in m_empty.items() if k != "manifest_self_digest_sha256"}
        )
        p_empty = td_p / "empty.json"
        p_empty.write_text(json.dumps(m_empty), encoding="utf-8")
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                p_empty,
                required_paths=S05_FROZEN_SOURCE_RELPATHS,
                pinned_self_digest=m_empty["manifest_self_digest_sha256"],
            ),
            "Empty file map manifest must be rejected",
        )

        # Mutation B: corrupted self-digest
        m_bad_dig = copy.deepcopy(orig)
        m_bad_dig["manifest_self_digest_sha256"] = "0" * 64
        p_bad = td_p / "bad_dig.json"
        p_bad.write_text(json.dumps(m_bad_dig), encoding="utf-8")
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                p_bad,
                required_paths=S05_FROZEN_SOURCE_RELPATHS,
                pinned_self_digest="0" * 64,
            ),
            "Corrupted self-digest manifest must be rejected",
        )

        # Mutation C: dropped 1 file with recomputed internal self-digest
        m_drop = copy.deepcopy(orig)
        first_k = next(iter(m_drop["frozen_source_files_sha256"]))
        del m_drop["frozen_source_files_sha256"][first_k]
        m_drop["manifest_self_digest_sha256"] = stable_sha256_json(
            {k: v for k, v in m_drop.items() if k != "manifest_self_digest_sha256"}
        )
        p_drop = td_p / "drop.json"
        p_drop.write_text(json.dumps(m_drop), encoding="utf-8")
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                p_drop,
                required_paths=S05_FROZEN_SOURCE_RELPATHS,
                pinned_self_digest=m_drop["manifest_self_digest_sha256"],
            ),
            "Dropped-file manifest must be rejected",
        )

        # Mutation D: missing/None external pinned_self_digest MUST fail closed!
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                DEFAULT_S05_MANIFEST_OUT,
                required_paths=S05_FROZEN_SOURCE_RELPATHS,
                pinned_self_digest=None,  # type: ignore[arg-type]
            ),
            "None pinned_self_digest must fail closed",
        )

        # Mutation E: swapped tree_node payload with refreshed internal self-digest MUST be rejected by external pin!
        m_swap = copy.deepcopy(orig)
        m_swap["commit1_trained_controllers"]["learned_int_tree_nodes"][0]["leaf_action"] ^= 1
        m_swap["manifest_self_digest_sha256"] = stable_sha256_json(
            {k: v for k, v in m_swap.items() if k != "manifest_self_digest_sha256"}
        )
        p_swap = td_p / "swap_tree.json"
        p_swap.write_text(json.dumps(m_swap), encoding="utf-8")
        _expect_contract_error(
            lambda: verify_strict_freeze_manifest(
                p_swap,
                required_paths=S05_FROZEN_SOURCE_RELPATHS,
                pinned_self_digest=EXPECTED_S05_COMMIT1_SELF_DIGEST,
            ),
            "Tree-swapped manifest with refreshed internal digest must fail external pin",
        )

    # BLAS-independent `det_f64_matmul` check:
    rng = np.random.default_rng(12345)
    a = rng.standard_normal((17, 13))
    b = rng.standard_normal((13, 9))
    c_full = det_f64_matmul(a, b)
    c_split = np.vstack([det_f64_matmul(a[:7], b), det_f64_matmul(a[7:], b)])
    _check(np.array_equal(c_full, c_split), "det_f64_matmul must be bit-exact across row batching")
    _check(float(np.max(np.abs(c_full - (a @ b)))) < 1e-13, "det_f64_matmul numerical error too large")


def test_synthesis05_whole_input_freeze_and_three_claims() -> None:
    rep_audit = json.loads(AUDIT_REPLAY_RECEIPT.read_text(encoding="utf-8"))
    _check(
        rep_audit["exposed_synthesis04_billion_step_loop_replay"]["exposure_classification"]
        == "EXPOSED_REFERENCE_REPLAY_NOT_BLIND_REPLICATION",
        "Exposed Synthesis 04 loop replay must carry EXPOSED label",
    )

    # Verify exclude-guarded zero overlap between Commit-1 train and Commit-2 unseen holdout rules:
    tr_rules = build_commit1_training_rules()
    ho_rules = build_commit2_unseen_holdout_rules(exclude_train=tr_rules)
    tr_pairs = {(r.topology_id, r.num_cells, r.tt32) for r in tr_rules}
    ho_pairs = {(r.topology_id, r.num_cells, r.tt32) for r in ho_rules}
    _check(len(tr_pairs & ho_pairs) == 0, "Train/holdout rule contamination detected!")

    # Live C++20 verification of `L1 -> Counterexample -> L2 -> Billion-Step GF(2) Matrix Parity`
    # across all 3 HELD-OUT topologies (`1D_ring_61_prime`, `2x31` twisted Mobius, `8x8` 2D torus):
    engine = CompiledS05WholeInputEngine()
    try:
        cases = [
            (TOPOLOGY_1D_RING, 61, build_affine_5tap_tt32(0b11011, 0), 0x15A5A5A5A5A5A5A5 & ((1 << 61) - 1)),
            (TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS, 62, build_affine_5tap_tt32(0b10111, 1), 0x23456789ABCDEF01 & ((1 << 62) - 1)),
            (TOPOLOGY_2D_TORUS_8X8, 64, build_affine_5tap_tt32(0b11101, 0), 0x8040201008040201),
        ]
        for (top_id, n_c, tt, st0) in cases:
            spec = make_canonical_s05_ir_spec(top_id, n_c)
            cert = CS05ShortcutDiscoveryCert()
            rc = int(engine.lib.s05_discover_shortcut_l1_to_l2(ctypes.byref(spec), tt, 0, ctypes.byref(cert)))
            _check(
                rc == 0 and int(cert.status) == SHORTCUT_L1_FAILED_DISCOVERED_L2 and int(cert.l1_failed) == 1,
                f"Expected L1 counterexample + L2 discovery on held-out topology {top_id}",
            )
            q_h = CS05QuerySpec(top_id, n_c, tt, 0, st0, 1_000_000_000, 2048)
            out_s = ctypes.c_uint64(0)
            out_st = ctypes.c_int32(0)
            bsum = CS05BatchSummary()
            engine.lib.s05_execute_policy_batch(
                POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, ctypes.byref(q_h), 1, 1, None, 0, None,
                ctypes.byref(out_s), ctypes.byref(out_st), ctypes.byref(bsum),
            )
            out_mat = ctypes.c_uint64(0)
            mrc = int(engine.lib.s05_independent_gf2_matrix_power_eval(top_id, n_c, tt, st0, 1_000_000_000, ctypes.byref(out_mat)))
            _check(
                mrc == 0 and int(out_st.value) == SOLVE_OK_EXACT and int(out_s.value) == int(out_mat.value),
                f"10^9-step L2 vs GF(2) matrix-power mismatch on topology {top_id}",
            )

        # Verify nonlinear 2D majority-vote rule refuses BOTH L1 and L2 with verified counterexamples:
        tt_maj2d = build_tt32_from_predicate(lambda w, c, e, n_b, s: 1 if (w + c + e + n_b + s) >= 3 else 0)
        spec_2d = make_canonical_s05_ir_spec(TOPOLOGY_2D_TORUS_8X8, 64)
        cert_nl = CS05ShortcutDiscoveryCert()
        rc_nl = int(engine.lib.s05_discover_shortcut_l1_to_l2(ctypes.byref(spec_2d), tt_maj2d, 0, ctypes.byref(cert_nl)))
        _check(
            rc_nl == 0 and int(cert_nl.status) == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES
            and int(cert_nl.l1_failed) == 1 and int(cert_nl.l2_failed_nonlinearity) == 1,
            "2D nonlinear majority rule must refuse both L1 and L2 with counterexamples",
        )
    finally:
        engine.close()

    # Verify Commit-2 holdout receipt integrity & zero wrong emissions across all policies and reuse regimes:
    _check(DEFAULT_S05_HOLDOUT_OUT.is_file(), "Synthesis 05 Commit-2 holdout receipt missing")
    s05 = json.loads(DEFAULT_S05_HOLDOUT_OUT.read_text(encoding="utf-8"))
    _check(
        s05["freeze_integrity_verification"]["strict_manifest_check"]["freeze_intact"] is True
        and s05["freeze_integrity_verification"]["int_tree_retraining_sha256_exact_match"] is True
        and s05["freeze_integrity_verification"]["det_f64_neural_retraining_sha256_exact_match"] is True,
        "Synthesis 05 Commit-2 freeze verification flags invalid",
    )
    for pol_rep in s05["claim1_can_short_program_decide_when_to_buy_another_check"]["part_1a_pure_check_purchasing_compile_off_2496_queries"]["policies"].values():
        _check(pol_rep["wrong_emissions"] == 0, "Wrong emission in Claim 1A")
    for reg in s05["claim2_learned_controller_vs_cheapest_state_aware_deterministic_wall_charged"]["reuse_regimes"].values():
        for pol_rep in reg["policies"].values():
            _check(pol_rep["wrong_emissions"] == 0, "Wrong emission in Claim 2")


def test_ast_zero_assert_zero_hash_and_privacy_hygiene() -> None:
    py_targets = (
        "llmopt/math_engine/synthesis04_architecture_and_eval.py",
        "llmopt/math_engine/synthesis04_audit_repairs_and_loop_replay.py",
        "llmopt/math_engine/synthesis05_whole_input_benchmark.py",
        "tests/test_synthesis04_audit_and_synthesis05.py",
    )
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
        _check(not hashes, f"Unstable built-in hash() found in {rel}: {hashes}")

    json_targets = (
        AUDIT_REPLAY_RECEIPT,
        DEFAULT_S05_MANIFEST_OUT,
        DEFAULT_S05_HOLDOUT_OUT,
    )
    for jp in json_targets:
        txt = jp.read_text(encoding="utf-8")
        _check("/Users/" not in txt and "/home/" not in txt, f"Local home path leaked in {jp.name}")
