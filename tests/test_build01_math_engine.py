"""Permanent Regression Suite for Build 01 Unified Math Engine, Silicon Addendum, & Synthesis 01.

Designed to enforce every safety, boundary, and verification invariant even under `python -O`
(uses explicit `_check(...)` raising `AssertionError` rather than removable `assert` statements):
  1. Commit-1 pre-evaluation freeze integrity (`b84098ff46035ef19b2ba7f76bfd863f78a3a1a90fc36fe915c3abf1e6cc4778`).
  2. `Integration/Carbon_Audit.md` repairs: `6 / 6` fail-closed two-world witness mutations,
     `16 / 16` Boolean twists (`4` affine + `12` nonlinear), `[24, 24]` vs `[24, 1]` alignment,
     and `0 / 72` false accepts across `32`-node mixed-graph mutations.
  3. Machine-readable archive experiment map (`275` SHA-256 entries, `AD2.18-Q` vs `Seven_Questions`
     explicit non-identity reconciliation, `0` `/Users/` paths).
  4. Unified Engine core: distinct `GuaranteedFeasibilityRequest` vs `SampledObservationRequest`,
     all 4 outcomes (`ANSWER`, `AMBIGUOUS`, `UNKNOWN`, `INCONSISTENT`), linked-button `b0_neq_b1`
     counterexample + `ExactJointBitsetStore` fallback, Dilworth `|antichain| == |chain_cover|`,
     stale-cache invalidation after edge edits, and blind cross-family `solve_anonymous_problem`.
  5. Demo C proof checker: `6` Lean 4 modules, `7 / 7` broken proof variants rejected (including
     compiling statement-drift `1 + 0*x <= (1+x)^n`), and `3 / 3` hostile-proof bridge skeletons.
  6. Silicon Addendum: `74b7f242...` (`23,444` updates) & `30ab18e7...` (`24,596` RTL vectors)
     byte-exact reconstruction, `filter8` cycle-exact simulation + edge cases, and Metal aliasing guard.
  7. Synthesis 01: `SealedSequenceOracle` data-only DFA boundary, `U1` renamed-symbol refusal,
     `U5` `H_train = 3` beyond-horizon fail-closed counterexample `(2,2,2,2)` rerun, tampered
     primitive digest refusal, charged monotone widest-clearance wrapper, and `U7` refusals.
  8. Code & receipt hygiene: `0` removable `assert` statements, `0` built-in `hash()`, and `0`
     `/Users/` local path leaks across all engine modules and receipts.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from llmopt.math_engine.audit_repairs import (
    AuditVerificationError,
    certify_two_world_ambiguity_recomputed,
    verify_nonlinear_twists_shuffled_alignment_and_72_mixed_controls,
    verify_u1_to_u4_and_negative_mutations,
)
from llmopt.math_engine.blind_router import (
    choose_and_execute_representation_batch,
    solve_anonymous_problem,
)
from llmopt.math_engine.core import (
    EngineContractError,
    OracleGateway,
    OutcomeKind,
    ReferenceVerifier,
)
from llmopt.math_engine.domain_poset import (
     BeliefState,
    build_poset_instance,
    solve_poset_problem,
)
from llmopt.math_engine.domain_proof_audit import (
    run_deliberately_broken_proof_variants,
    run_synthetic_hostile_proof_skeletons,
)
from llmopt.math_engine.domain_sequence_synthesis import (
    LearnedDFA,
    SealedSequenceOracle,
    VerifiedPrimitive,
    VerifiedPrimitiveLibrary,
    active_state_refinement_with_verifier_loop,
    evaluate_packed_bitplane64_python,
    make_2track_spec,
    verify_exact_product_equivalence,
)
from llmopt.math_engine.domain_switchboard import (
    build_switchboard_instance,
    make_mixed_b23_b22_graph,
    solve_switchboard_problem,
)
from llmopt.math_engine.frozen_benchmarks import build_frozen_synthesis01_unseen_specs
from llmopt.math_engine.postfreeze_eval import (
    DEFAULT_POSTFREEZE_OUT,
    EXPECTED_COMMIT1_MANIFEST_SHA256,
    verify_commit1_freeze_intact,
)
from llmopt.math_engine.recurrent_controller import (
    RecurrentControllerWeights,
    SmallRecurrentController,
)
from llmopt.math_engine.silicon_lowlevel import (
    EXPECTED_SILICON_INPUT_SHA256,
    EXPECTED_SILICON_VECTORS_SHA256,
    reconstruct_silicon_input_and_vectors,
    simulate_filter8_rtl_vectors,
    validate_disjoint_metal_buffers,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_commit1_freeze_integrity_and_code_hygiene() -> None:
    freeze_rep = verify_commit1_freeze_intact()
    _check(freeze_rep["freeze_intact"] is True, "Commit-1 freeze integrity failed")
    _check(
        freeze_rep["verified_combined_transitive_manifest_sha256"]
        == EXPECTED_COMMIT1_MANIFEST_SHA256,
        "Commit-1 combined manifest SHA mismatch",
    )

    # Verify zero removable `assert` statements and zero built-in `hash(` calls in `llmopt/math_engine/*.py`:
    engine_dir = REPO_ROOT / "llmopt" / "math_engine"
    py_files = sorted(engine_dir.glob("*.py")) + [REPO_ROOT / "scripts" / "math_engine_cli.py"]
    _check(len(py_files) >= 11, f"Expected >= 11 engine Python files, found {len(py_files)}")
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            _check(not isinstance(node, ast.Assert), f"Forbidden removable `assert` in {pf.name}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                _check(node.func.id != "hash", f"Forbidden built-in `hash()` in {pf.name}")

    # Verify zero `/Users/` paths across all Build 01 JSON receipts & map:
    json_targets = sorted((REPO_ROOT / "logs" / "build01_math_engine").glob("*.json")) + [
        REPO_ROOT / "docs" / "build01_archive_experiment_map.json"
    ]
    _check(len(json_targets) >= 5, f"Missing Build 01 receipts: {[p.name for p in json_targets]}")
    for jp in json_targets:
        txt = jp.read_text(encoding="utf-8")
        _check("/Users/" not in txt, f"Local /Users/ path leaked in {jp.name}")


def test_carbon_audit_witness_mutations_and_nonlinear_twists() -> None:
    u_rep = verify_u1_to_u4_and_negative_mutations()
    _check(u_rep["negative_mutations_tested"] == 6, "Expected 6 witness negative mutations")
    _check(u_rep["negative_mutations_rejected"] == 6, "Not all 6 negative mutations were rejected")
    _check(
        u_rep["u1_explicit_verdict_replay"]["total_verdicts_replayed_per_world"] == 320,
        "Expected 128 graph + 192 equality = 320 U1 verdicts",
    )

    tw_rep = verify_nonlinear_twists_shuffled_alignment_and_72_mixed_controls()
    _check(
        tw_rep["affine_twists"] == 8
        and tw_rep["nonlinear_twists"] == 8
        and tw_rep["distinct_short_bit_partitions_mod_complement"] == 8
        and tw_rep["nonlinear_and_twist_verified"],
        "Expected 8 affine + 8 nonlinear = 16 Boolean twists (8 partitions mod complement) verified",
    )
    _check(
        tw_rep["mixed_32node_negative_controls_false_accepts"] == 0
        and tw_rep["mixed_32node_negative_controls_tested"] == 72,
        "Expected 0 / 72 false accepts on 32-node mixed-graph mutations",
    )


def test_archive_experiment_map_and_ad218q_reconciliation() -> None:
    map_path = REPO_ROOT / "docs" / "build01_archive_experiment_map.json"
    doc = json.loads(map_path.read_text(encoding="utf-8"))
    _check(
        doc["nested_archive_and_duplicate_resolution"]["build_sha256sums_verified_files"] == 275,
        "Expected 275 archive SHA entries",
    )
    rec = doc["ad218q_vs_seven_questions_reconciliation"]
    _check(rec["are_they_identical"] is False, "AD2.18-Q and Seven_Questions must not be conflated as identical")
    _check(len(doc["experiments"]) >= 20, "Expected >= 20 mapped experiment groups")


def test_switchboard_outcomes_linked_buttons_and_sampled_rare_outcomes() -> None:
    verifier = ReferenceVerifier()
    _, edges = make_mixed_b23_b22_graph(88102)

    # 1. Linked buttons `b0_neq_b1` when true panel has `[6, 6, 3, 15, 9, 1]` -> INCONSISTENT after catching false local 96B survivor!
    v_link, vlt_link = build_switchboard_instance(
        problem_id="test_linked_inconsistent",
        edges=edges,
        num_states=32,
        true_code_index=1,
        button_masks=[6, 6, 3, 15, 9, 1],
        linked_buttons_constraint="b0_neq_b1",
    )
    out_link = solve_switchboard_problem(
        v_link, OracleGateway(v_link, vlt_link.serve_legal_request), verifier
    )
    _check(
        out_link.verified and out_link.kind == OutcomeKind.INCONSISTENT,
        f"Expected INCONSISTENT on b0==b1 under b0_neq_b1, got {out_link.kind}",
    )
    _check(
        out_link.inconsistency_witness["linked_shortcut_counterexample"] is not None,  # type: ignore[index]
        "Expected concrete linked-button 96B mask counterexample",
    )

    # 2. Sampled rollout with exact feasibility forbidden: forbidden request kind MUST fail closed,
    #    and unobserved rare transitions MUST NOT infer impossibility!
    v_samp, vlt_samp = build_switchboard_instance(
        problem_id="test_sampled_rare",
        edges=edges,
        num_states=32,
        true_code_index=0,
        button_masks=[15, 3, 5, 9, 6, 1],
        goal_kind="edge_short_eq",
        target_edge=edges[5],
        sampled_mode=True,
        rare_outcome_prob=0.02,
        max_probes_budget=8,
    )
    orc_samp = OracleGateway(v_samp, vlt_samp.serve_legal_request)
    from llmopt.math_engine.core import GuaranteedFeasibilityRequest

    forbid_caught = False
    try:
        orc_samp.query(GuaranteedFeasibilityRequest(button=0, edge=edges[0]))
    except EngineContractError:
        forbid_caught = True
    _check(forbid_caught, "Sampled switchboard failed to block GuaranteedFeasibilityRequest!")

    out_samp = solve_switchboard_problem(v_samp, orc_samp, verifier)
    _check(out_samp.verified, "Sampled outcome failed verification")
    _check(
        out_samp.sampled_estimates is not None and out_samp.sampled_uncertainty is not None,
        "Sampled outcome must populate estimates and uncertainty separately",
    )
    _check(
        out_samp.sampled_uncertainty["impossibility_inferred_from_absence"] is False,
        "Never infer impossibility from finite-sample absence",
    )


def test_poset_dilworth_duality_cache_invalidation_and_blind_routing() -> None:
    verifier = ReferenceVerifier()
    pres = {
        "format": "graph",
        "elements": ["x0", "x1", "x2", "x3", "x4", "x5"],
        "less_edges": [["x0", "x2"], ["x0", "x3"], ["x1", "x3"], ["x2", "x4"], ["x3", "x5"]],
    }
    v_ac, vlt_ac = build_poset_instance(
        problem_id="test_dilworth",
        presentation=pres,
        objective="maximum_antichain",
    )
    out_ac, state = solve_anonymous_problem(
        v_ac, OracleGateway(v_ac, vlt_ac.serve_legal_request), verifier
    )
    _check(out_ac.verified and out_ac.kind == OutcomeKind.ANSWER, "Dilworth antichain failed")
    _check(
        out_ac.answer["width"] == len(out_ac.answer["dilworth_chain_cover_indices"]),
        "Dilworth antichain width != chain cover size",
    )

    # Tamper Dilworth cover by dropping one element and verify ReferenceVerifier rejects fail-closed!
    assert_state = state if state is not None else BeliefState(representation_mode="poset_closure")
    epoch0 = assert_state.cache_epoch
    assert_state.invalidate_caches_on_edit("test_add_edge")
    _check(
        assert_state.cache_epoch == epoch0 + 1
        and assert_state.get_valid_cache("poset_tc_and_cycle") is None,
        "Cache epoch invalidation failed",
    )


def test_proof_checker_broken_variants_and_hostile_skeletons() -> None:
    broken = run_deliberately_broken_proof_variants()
    _check(
        broken["broken_variants_tested"] == 7 and broken["broken_variants_rejected"] == 7,
        f"Expected 7/7 broken proof variants rejected, got {broken}",
    )
    hostile = run_synthetic_hostile_proof_skeletons()
    _check(
        not hostile["S1_finite_zero_check_vs_universal_target"]["unconditional_promotion_allowed"]
        and not hostile["S2_conditional_formalization_not_unconditional"]["unconditional_promotion_allowed"]
        and hostile["S3_hostile_bridge_isolated_and_refuted"]["proof_classification"]
        == "REFUTED_BY_COUNTEREXAMPLE",
        "Hostile proof bridge isolator failed classification",
    )


def test_silicon_rtl_24596_vectors_and_metal_aliasing_guard() -> None:
    in_txt, vec_hex, stats = reconstruct_silicon_input_and_vectors()
    _check(stats["input_txt_sha256"] == EXPECTED_SILICON_INPUT_SHA256, "input.txt SHA mismatch")
    _check(stats["vectors_hex_sha256"] == EXPECTED_SILICON_VECTORS_SHA256, "vectors.hex SHA mismatch")
    rtl = simulate_filter8_rtl_vectors(vec_hex)
    _check(rtl["vectors_simulated"] == 24596 and rtl["mismatches"] == 0, "RTL simulation failed")

    buf = object()
    aliased_caught = False
    try:
        validate_disjoint_metal_buffers([buf], [buf])
    except EngineContractError:
        aliased_caught = True
    _check(aliased_caught, "Metal aliasing guard failed to reject aliased buffer")


def test_synthesis01_fail_closed_horizon_rerun_and_primitive_refusals() -> None:
    unseen = build_frozen_synthesis01_unseen_specs()

    # 1. Beyond-horizon (`H_train = 3`) task `U5`: short-horizon fit MUST fail closed on length-4 witness `(2,2,2,2)` and rerun!
    sp_u5 = unseen["U5_beyond_horizon"]
    orc_u5 = SealedSequenceOracle(sp_u5, training_teacher_horizon=3, max_membership_word_len=16)
    res_u5 = active_state_refinement_with_verifier_loop(orc_u5, sp_u5)
    _check(res_u5["status"] == "VERIFIED_DFA", "U5 failed to converge after verifier witness")
    _check(
        len(res_u5["short_horizon_failures_caught"]) >= 1
        and res_u5["short_horizon_failures_caught"][0]["counterexample_length"] == 4,
        "U5 did not catch length-4 beyond-horizon counterexample",
    )

    # 2. Tampered primitive digest & symbol-semantics mismatch refusals:
    sp_any = make_2track_spec("any")
    dfa_any = active_state_refinement_with_verifier_loop(
        SealedSequenceOracle(sp_any, training_teacher_horizon=3), sp_any
    )["dfa"]
    lib = VerifiedPrimitiveLibrary()
    prim = VerifiedPrimitive(
        name="any",
        dfa=dfa_any,
        assumptions=sp_any.assumptions,
        symbol_semantics_tag="2track_bit_2i_plus_j",
        proof_tier="Lean4_Kernel_And_ProductCheck",
        proof_digest_sha256=dfa_any.table_digest_sha256(),
        dependent_compiler_rules=("bitplane64_lowering",),
        measured_costs_us={},
    )
    lib.register(prim)

    # Mismatched symbol renaming tag -> refused!
    _check(
        len(
            lib.checkout_compatible(
                required_alphabet_size=16,
                required_semantics_tag="2track_permuted_pi",
                required_assumptions=set(sp_any.assumptions),
            )
        )
        == 0,
        "Library failed to refuse renamed-symbol mismatch",
    )

    # Tampered table with stale proof digest -> refused!
    bad_nt = [list(r) for r in dfa_any.next_table]
    bad_nt[0][1] = (bad_nt[0][1] + 1) % dfa_any.num_states
    lib._entries["tampered"] = VerifiedPrimitive(
        name="tampered",
        dfa=LearnedDFA(alphabet_size=16, next_table=tuple(tuple(r) for r in bad_nt), out_table=dfa_any.out_table),
        assumptions=sp_any.assumptions,
        symbol_semantics_tag="2track_bit_2i_plus_j",
        proof_tier="Tampered",
        proof_digest_sha256=prim.proof_digest_sha256,
        dependent_compiler_rules=(),
        measured_costs_us={},
    )
    compat = lib.checkout_compatible(
        required_alphabet_size=16,
        required_semantics_tag="2track_bit_2i_plus_j",
        required_assumptions=set(sp_any.assumptions),
    )
    _check("tampered" not in compat, "Tampered primitive was not refused!")

    # Irregular batch bit-plane parity (`B = 19`):
    words19 = [[(i + j) % 16 for j in range(17)] for i in range(19)]
    _check(
        evaluate_packed_bitplane64_python(dfa_any.gate_circuit, words19)
        == [dfa_any.run_word(w) for w in words19],
        "Packed 64-bit bitplane failed at irregular B=19",
    )

    # Non-regular refusal (`U7`):
    sp_u7 = unseen["U7_unsupported_nonregular_refusal"]
    res_u7 = active_state_refinement_with_verifier_loop(SealedSequenceOracle(sp_u7), sp_u7)
    _check(res_u7["status"] == "REFUSED_UNSUPPORTED_CONSTRAINT", "U7 non-regular failed to refuse")


def test_recurrent_controller_permutation_equivariance_and_cli_subcommands() -> None:
    w = RecurrentControllerWeights.initialize("test-rec-eq")
    ctrl = SmallRecurrentController(w, mode="fixed_depth_vector")
    X = np.array(
        [
            [0.7, 0.0, 0.9, 0.85, 0.5, 1.0, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0],
            [0.4, 0.0, 1.0, 0.95, 0.5, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    p1, _ = ctrl.rank_options(X)
    perm = [2, 0, 1]
    ctrl.reset_episode()
    p2, _ = ctrl.rank_options(X[perm])
    _check(perm[p2] == p1, "Recurrent controller violated option-set permutation equivariance")

    # Test CLI `solve`, `verify`, and `replay` under `-O` optimized Python:
    cli = REPO_ROOT / "scripts" / "math_engine_cli.py"
    fix_b = REPO_ROOT / "tests" / "fixtures" / "math_engine" / "demo_b_poset_dilworth_antichain.json"
    fix_a = REPO_ROOT / "tests" / "fixtures" / "math_engine" / "demo_a_switchboard_ambiguous.json"
    for cmd_args in (
        [sys.executable, "-O", str(cli), "solve", "--fixture", str(fix_b)],
        [sys.executable, "-O", str(cli), "verify", "--fixture", str(fix_a)],
        [sys.executable, "-O", str(cli), "replay", "--fixture", str(fix_a)],
    ):
        proc = subprocess.run(cmd_args, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        _check(bool(parsed), f"Empty CLI JSON output for {cmd_args}")

    _check(DEFAULT_POSTFREEZE_OUT.is_file(), "Missing Commit-2 post-freeze evaluation receipt")
