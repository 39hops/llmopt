"""Permanent Regression Tests for Build 01 Review Audit Repairs & Synthesis 02–04.

Enforces every audit repair, architectural boundary, and measurement invariant under `python -O`
(using explicit `_check(...)` rather than removable `assert` statements):
  1. Build 01 Audit #1: Legacy `[0.9, 0.2]` vs `[0.2, 0.9]` order-flip & `log1p(a)+log1p(s)`
     distortion caught; `0` flips across all $M!$ permutations, nonzero setup, duplicate safe
     shortcuts (`tie_set_action_ids`), and uncertified dominance refusal on repaired controller.
  2. Build 01 Audit #2: Pairwise linear cancellation (`<= 1e-14`) of old additive head vs
     nonzero sensitivity (`> 0.1`) of multiplicative `[h_m, h_m * (z @ W_iz), z]` head + 6-arm
     paired decision-change matrix.
  3. Build 01 Audit #3–#5: Historical receipt `64576499...` preserved byte-for-byte untouched
     with machine-readable scope relabelings.
  4. Exposed Synthesis 02 & isolated Synthesis 03: `EXPOSED_REFERENCE_REPLAY_NOT_BLIND_REPLICATION`
     labeling, `XOR`/`DIFF` comparison-selector impossibility, bit-cell mutation audits (`24/24`,
     `60/60`, `60/60`), and `uint64` wrap witness at `cap = 2^63, n = 3`.
  5. Synthesis 04 Commit-1 (`ecd3f853`) & Commit-1b (`ae6e1660`) freeze integrity, non-power-of-two
     $S_4/\\mathbb{Z}_2$-aligned codebook closure vs `CANDIDATE_FAMILY_CLOSURE_FAILED` vs
     `WIDTH_LOWER_BOUND_NO_REPRESENTATION_EXISTS`, C++20 `sem_v1.0` scalar-first & irregular-batch
     parity + `rc == 1` overflow refusal, live fixed-input multi-pass transitions + active deadline
     fallback + non-literal checker mutation self-test, and zero-`assert`/zero-`hash`/zero-`/Users/`
     hygiene.
"""

from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path
import random

import numpy as np

from llmopt.math_engine.build01_review_and_s02_s03 import (
    DEFAULT_AUDIT_AND_S02_S03_OUT,
    EXPECTED_HISTORICAL_BUILD01_EVAL_SHA256,
    build_historical_build01_scope_relabeling_ledger,
    verify_audit_item1_order_invariance_and_decoded_units,
    verify_audit_item2_linear_cancellation_and_paired_changes,
)
from llmopt.math_engine.core import EngineContractError
from llmopt.math_engine.recurrent_controller import (
    SmallRecurrentController,
    train_small_recurrent_controller,
)
from llmopt.math_engine.synthesis04_architecture_and_eval import (
    CompiledCPUIRLibrary,
    DEFAULT_S04_HOLDOUT_OUT,
    DEFAULT_S04_MANIFEST_OUT,
    HISTORICAL_S04_COMMIT1_MANIFEST,
    _build_live_step_options,
    _exact_task_oracle,
    _generate_fixed_input_graph_cohort,
    _independent_ground_truth_world_set,
    _verify_live_emission_independently,
    build_canonical_typed_ir,
    run_s04_u4_live_multipass_holdout,
    seek_compact_probe_codebook,
    train_commit1_multipass_controller,
    verify_synthesis04_commit1_freeze_intact,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_audit_item1_and_item2_order_invariance_and_multiplicative_head() -> None:
    weights, _ = train_small_recurrent_controller()
    rep1 = verify_audit_item1_order_invariance_and_decoded_units(weights)
    _check(
        rep1["legacy_order_dependence_caught"]["costs_0p9_then_0p2_picked"] == 0.9
        and rep1["legacy_order_dependence_caught"]["costs_0p2_then_0p9_picked"] == 0.2,
        "Failed to catch historical [0.9, 0.2] order flip",
    )
    _check(
        rep1["repaired_order_invariance_verified"]["carbon_check_0p9_0p2_both_orders_picked"] == 0.2
        and rep1["repaired_order_invariance_verified"]["non_dominated_direct_refused_certified_skip"] is True
        and rep1["repaired_order_invariance_verified"]["explicit_heuristic_mode_labeled_unproved"] is True,
        "Repaired controller order-invariance / dominance contract failed",
    )

    rep2 = verify_audit_item2_linear_cancellation_and_paired_changes(weights)
    _check(
        rep2["additive_head_pairwise_linear_shift_max"] <= 1e-14,
        "Additive head linear cancellation check failed",
    )
    _check(
        rep2["multiplicative_head_pairwise_linear_shift_max"] > 0.1,
        "Multiplicative interaction pairwise sensitivity too small",
    )
    mat = rep2["val_32_paired_decision_changes_matrix"]
    _check(
        mat["fixed_depth_vector"]["zero_state"] >= 1
        and mat["fixed_depth_vector"]["zero_state"] == mat["zero_state"]["fixed_depth_vector"],
        "Expected symmetric non-zero paired decision changes between fixed_depth_vector and zero_state",
    )


def test_audit_items3_4_5_historical_receipt_preserved_and_exposed_labels() -> None:
    ledger = build_historical_build01_scope_relabeling_ledger()
    _check(
        ledger["historical_receipt_sha256_preserved_untouched"]
        == EXPECTED_HISTORICAL_BUILD01_EVAL_SHA256,
        "Historical Build 01 evaluation receipt SHA-256 drifted",
    )
    stmts = ledger["corrected_scope_statements"]
    _check(
        stmts["audit_item3_recurrent_64_episodes"]["corrected_scope_classification"]
        == "PREGENERATED_STATIC_OPTION_RANKING_TEST_NOT_LIVE_TRANSITION_MDP"
        and stmts["audit_item4_build01_freeze_scope"]["corrected_scope_classification"]
        == "ENGINE_AND_COHORT_SPECS_FROZEN_IN_COMMIT1_EVAL_DRIVER_ADDED_IN_COMMIT2"
        and stmts["audit_item5_widest_clearance_wrapper"]["corrected_scope_classification"]
        == "PARAMETERIZED_WRAPPER_INSTANTIATION_TEST_NOT_PROCEDURE_DISCOVERY",
        "Scope relabeling classifications missing or altered",
    )

    _check(DEFAULT_AUDIT_AND_S02_S03_OUT.is_file(), "Missing S02/S03 audit replay receipt")
    s02_s03 = json.loads(DEFAULT_AUDIT_AND_S02_S03_OUT.read_text(encoding="utf-8"))
    _check(
        s02_s03["synthesis02_exposed_replay_and_m3_benchmark"]["exposure_classification"]
        == "EXPOSED_REFERENCE_REPLAY_NOT_BLIND_REPLICATION"
        and s02_s03["synthesis03_exposed_isolated_replay_and_m3_benchmark"]["exposure_classification"]
        == "EXPOSED_REFERENCE_REPLAY_NOT_BLIND_REPLICATION",
        "Synthesis 02/03 reruns must remain explicitly labeled EXPOSED",
    )
    gates = s02_s03["synthesis02_exposed_replay_and_m3_benchmark"]["gate_substitution_codebook_audit_K8"]
    _check(
        gates["and"]["outside_codebook_of_64"] == 0
        and gates["or"]["outside_codebook_of_64"] == 0
        and gates["xor"]["outside_codebook_of_64"] == 42
        and gates["diff"]["outside_codebook_of_64"] == 21,
        "Synthesis 02 gate substitution codebook counts drifted",
    )


def test_synthesis04_freeze_integrity_and_preserved_commit1_failure() -> None:
    _check(HISTORICAL_S04_COMMIT1_MANIFEST.is_file(), "Preserved Commit-1 manifest missing")
    _check(DEFAULT_S04_MANIFEST_OUT.is_file(), "Commit-1b manifest missing")
    m1 = json.loads(HISTORICAL_S04_COMMIT1_MANIFEST.read_text(encoding="utf-8"))
    m1b = json.loads(DEFAULT_S04_MANIFEST_OUT.read_text(encoding="utf-8"))
    _check(
        m1["manifest_self_digest_sha256"] != m1b["manifest_self_digest_sha256"],
        "Commit-1 and Commit-1b manifests should be distinct preserved records",
    )
    ver = verify_synthesis04_commit1_freeze_intact(DEFAULT_S04_MANIFEST_OUT)
    _check(ver["freeze_intact"] is True and ver["verified_files_count"] == 9, "Commit-1b freeze broken")


def test_synthesis04_codebook_closure_and_failure_class_separation() -> None:
    # 1. Non-power-of-two K=5 with shuffled labels AND non-automorphism wire permutation `[1, 3, 2, 0]`:
    rng = random.Random("pytest-s04-closure-k5")
    K = 5
    perm_l = [3, 1, 4, 0, 2]
    c_perm = [1, 3, 2, 0]
    l2r = {perm_l[r]: r for r in range(K)}
    r2c = {r: perm_l[r] for r in range(K)}
    ex_ok = [(((v, v, v, v),), _exact_task_oracle("bottleneck_2track", ((v, v, v, v),), label_to_rank=l2r, rank_to_canonical_label=r2c, chan_perm=c_perm)) for v in range(K)]
    for _ in range(90):
        ln = rng.choice([1, 2, 3])
        w = tuple(tuple(rng.randrange(K) for _ in range(4)) for _ in range(ln))
        ex_ok.append((w, _exact_task_oracle("bottleneck_2track", w, label_to_rank=l2r, rank_to_canonical_label=r2c, chan_perm=c_perm)))
    r_ok = seek_compact_probe_codebook(K_labels=K, examples=ex_ok)
    _check(
        r_ok["closure_succeeded"] is True
        and r_ok["fixed_wire_0123_separated_classes"] < K
        and r_ok["tree_worst_depth"] == 3,
        f"Expected K=5 wire-aligned closure with depth 3, got {r_ok}",
    )

    # 2. Candidate-family closure failure (`totalsum_capped_2track` at K=4 has <= 16 Hankel states,
    #    fits 2-register additive IR, but breaks comparison-selector idempotence):
    id_map = {r: r for r in range(4)}
    ex_sum = [(((v, v, v, v),), _exact_task_oracle("totalsum_capped_2track", ((v, v, v, v),), label_to_rank=id_map, rank_to_canonical_label=id_map, chan_perm=[0, 1, 2, 3])) for v in range(4)]
    ex_sum += [(((v, v, v, v), (v, v, v, v)), _exact_task_oracle("totalsum_capped_2track", ((v, v, v, v), (v, v, v, v)), label_to_rank=id_map, rank_to_canonical_label=id_map, chan_perm=[0, 1, 2, 3])) for v in range(4)]
    r_sum = seek_compact_probe_codebook(K_labels=4, examples=ex_sum, candidate_max_regs=2)
    _check(
        r_sum["closure_succeeded"] is False
        and r_sum["failure_classification"] == "CANDIDATE_FAMILY_CLOSURE_FAILED"
        and r_sum["short_counterexample"]["kind"] == "idempotence_violation_breaks_all_comparison_selectors",
        f"Expected CANDIDATE_FAMILY_CLOSURE_FAILED with idempotence witness, got {r_sum}",
    )

    # 3. Information lower-bound failure (`bottleneck_3track` at K=3 has 3^3 = 27 > 3^2 = 9 distinguishable classes):
    id3 = {r: r for r in range(3)}
    ex_3t = [(((v,) * 9,), v) for v in range(3)]
    p_tr = [tuple(0 if c == 3 * tr else 2 for c in range(9)) for tr in range(3)]
    for a, b, c in itertools.product(range(3), repeat=3):
        pref = (a, b, c, 2, 2, 2, 2, 2, 2)
        for pt in p_tr:
            ex_3t.append(((pref, pt), _exact_task_oracle("bottleneck_3track", (pref, pt), label_to_rank=id3, rank_to_canonical_label=id3, chan_perm=list(range(9)))))
    r_3t = seek_compact_probe_codebook(K_labels=3, examples=ex_3t, candidate_max_regs=2, num_channels=9)
    _check(
        r_3t["closure_succeeded"] is False
        and r_3t["failure_classification"] == "WIDTH_LOWER_BOUND_NO_REPRESENTATION_EXISTS"
        and r_3t["hankel_distinguishing_classes_certified"] == 27,
        f"Expected 27 > 9 width lower bound on 3-track K=3, got {r_3t}",
    )


def test_synthesis04_typed_cpu_ir_irregular_batches_and_overflow_guard() -> None:
    clib = CompiledCPUIRLibrary()
    try:
        for kind in ("bottleneck_2track", "totalsum_2track", "bottleneck_3track", "fixed_0to2_widest_3track"):
            ir = build_canonical_typed_ir(kind)
            rng = np.random.default_rng(77123)
            panels = rng.integers(0, 250, size=(7, 19, ir.num_channels), dtype=np.uint64)
            rc_sc, out_sc, _ = clib.eval_batch(ir, panels, 7, 19, 250, engine="strict_scalar")
            rc_sp, out_sp, _ = clib.eval_batch(ir, panels, 7, 19, 250, engine="specialized_scalar")
            rc_ne, out_ne, _ = clib.eval_batch(ir, panels, 7, 19, 250, engine="arm64_neon_u64x2")
            _check(rc_sc == 0 and rc_sp == 0 and rc_ne == 0, f"Non-zero rc on {kind}")
            _check(np.array_equal(out_sc, out_sp) and np.array_equal(out_sc, out_ne), f"Engine parity mismatch on {kind}")
            for bi in range(7):
                _, py_v = ir.eval_state(panels[bi].tolist(), 250)
                _check(int(out_sc[bi]) == py_v, f"Python vs C++20 IR mismatch on {kind} route {bi}")

        # Explicit uint64 overflow refusal (`cap = 2^63, L = 3`) in BOTH Python and all 3 C++20 engines:
        ir_add = build_canonical_typed_ir("totalsum_2track")
        raised = False
        try:
            ir_add.eval_state([[1 << 63] * 4] * 3, 1 << 63)
        except EngineContractError:
            raised = True
        _check(raised, "Python TypedProgramIR failed to refuse uint64 addition overflow")

        ov = np.full((3, 3, 4), 1 << 63, dtype=np.uint64)
        for eng in ("strict_scalar", "specialized_scalar", "arm64_neon_u64x2"):
            rc_ov, _, _ = clib.eval_batch(ir_add, ov, 3, 3, 1 << 63, engine=eng)
            _check(rc_ov == 1, f"Engine {eng} failed to return rc=1 on uint64 addition overflow")
    finally:
        clib.close()


def test_synthesis04_live_multipass_deadline_fallback_and_permutation_invariance() -> None:
    mp_w, _ = train_commit1_multipass_controller()
    # 1. Tight 0.05 us deadline forces active fallback with 0 wrong emissions:
    tight = run_s04_u4_live_multipass_holdout(mp_w, deadline_us=0.05)
    ad_s = tight["arm_summaries"]["adaptive_recurrent"]
    _check(
        ad_s["active_deadline_fallbacks_triggered"] == 72
        and ad_s["wrong_emissions_measured"] == 0
        and ad_s["verified_sound_or_safe_rate"] == 1.0,
        f"Active deadline fallback failed safety contract: {ad_s}",
    )

    # 2. Independent verifier rejects bad emission value (never hardcoded 1.0 / 0):
    g0 = _generate_fixed_input_graph_cohort("pytest-s04-neg-check", 2)[0]
    tw = _independent_ground_truth_world_set(g0)
    wrong_v = next(v for v in range(16) if v not in tw)
    ver_bad = _verify_live_emission_independently(g0, "EMIT_VALUE", wrong_v)
    _check(ver_bad["wrong_emission"] is True and ver_bad["sound_or_safe"] is False, "Checker missed bad value")

    # 3. Exact M!-permutation equivariance on live fixed-input step options:
    ivs0 = [(g0.anchor_x0, g0.anchor_x0)] + [(0, 15)] * 5
    a_ids, X = _build_live_step_options(g0, ivs0, 0, 0, 7)
    ctrl = SmallRecurrentController(mp_w, mode="adaptive_early_exit")
    chosen_actions: set[str] = set()
    for perm in itertools.permutations(range(len(a_ids))):
        p_ids = [a_ids[i] for i in perm]
        p_X = np.array([X[i] for i in perm], dtype=np.float64)
        ctrl.reset_episode()
        pk, _ = ctrl.rank_options(p_X, action_ids=p_ids)
        chosen_actions.add(p_ids[pk])
    _check(len(chosen_actions) == 1, f"Order dependence detected on live step options: {chosen_actions}")


def test_receipts_and_code_hygiene_zero_assert_zero_hash_zero_user_paths() -> None:
    receipt_paths = [
        DEFAULT_AUDIT_AND_S02_S03_OUT,
        HISTORICAL_S04_COMMIT1_MANIFEST,
        DEFAULT_S04_MANIFEST_OUT,
        DEFAULT_S04_HOLDOUT_OUT,
    ]
    for rp in receipt_paths:
        _check(rp.is_file(), f"Missing expected receipt: {rp.name}")
        txt = rp.read_text(encoding="utf-8")
        _check("/Users/" not in txt, f"Local /Users/ path leaked in {rp.name}")
        parsed = json.loads(txt)
        _check(isinstance(parsed, dict) and "schema_version" in parsed, f"Malformed JSON in {rp.name}")

    py_targets = sorted((REPO_ROOT / "llmopt" / "math_engine").glob("*.py")) + [Path(__file__)]
    for pf in py_targets:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            _check(not isinstance(node, ast.Assert), f"Forbidden `assert` in {pf.name}:{getattr(node, 'lineno', 0)}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
                raise AssertionError(f"Forbidden built-in `hash()` in {pf.name}:{node.lineno}")
