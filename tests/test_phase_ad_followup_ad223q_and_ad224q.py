"""Permanent Regression Suite for Phase AD Follow-Ups 31–33 (`AD2.23-Q` Clean-Room Comparison,
Boundary Instrumentation, Stronger Single-Side Check, Independent 6-Edge Hitting-Set Proof, Lean 4
`OverlapArbitraryLength`, and Pre-Frozen `AD2.24-Q` Active Ambiguity Resolution).

Uses explicit `_check(...)` guards rather than bare `assert` statements so every check executes
identically under both standard `pytest` and `python -O -m pytest`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import re

from llmopt.weightspace.phase_ad_followup31_ad223q_comparison_and_audit import (
    DEFAULT_OUT as PATH_31,
    FactorizerBoundaryTelemetry,
    recursive_overlap_factor,
)
from llmopt.weightspace.phase_ad_followup32a_ad224q_active_ambiguity_freeze import (
    DEFAULT_OUT as PATH_32A,
    BinaryDeBruijnEncodingBank,
    build_two_world_impossibility_witness,
    extract_true_history_union_edges_only,
    run_membership_probe_episode,
    select_next_feasible_question_arm2,
    select_next_membership_probe,
)
from llmopt.weightspace.phase_ad_followup32b_ad224q_postfreeze_evaluation import (
    DEFAULT_OUT as PATH_32B,
    EXPECTED_32A_SOLVER_SHA256,
    factor_unequal_depth_multi_stream,
)
from llmopt.weightspace.phase_ad_followup33_receipt_bound_handoff_ad223q_ad224q import (
    HANDOFF_OUT as PATH_HANDOFF_33,
    verify_handoff_33_against_receipts,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9._-]+")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_commit1_ad224q_freeze_and_factorizer_boundary_isolation() -> None:
    _check(PATH_32A.is_file(), "Missing Commit-1 32a freeze receipt")
    r32a = json.loads(PATH_32A.read_text(encoding="utf-8"))
    _check(not r32a["ad223q_replay_zip_unpacked_before_commit1"], "Expected pre-unpack freeze")

    solver_sources = "\n".join(
        [
            inspect.getsource(BinaryDeBruijnEncodingBank),
            inspect.getsource(select_next_membership_probe),
            inspect.getsource(run_membership_probe_episode),
            inspect.getsource(extract_true_history_union_edges_only),
            inspect.getsource(select_next_feasible_question_arm2),
            inspect.getsource(build_two_world_impossibility_witness),
        ]
    )
    live_sha = hashlib.sha256(solver_sources.encode("utf-8")).hexdigest()
    _check(
        live_sha == EXPECTED_32A_SOLVER_SHA256 == r32a["frozen_ad224q_protocol"]["solver_bundle_sha256"],
        f"Commit-1 frozen AD2.24-Q solver mutated: {live_sha}",
    )

    # Boundary telemetry must reject edge probability dicts, reset tags, report values, and extra kwargs:
    tel = FactorizerBoundaryTelemetry()
    for bad in (
        lambda: recursive_overlap_factor(8, {(0, 1): 0.25}, telemetry=tel),
        lambda: recursive_overlap_factor(8, [(0, 1)], telemetry=tel, reset_tag=0),
        lambda: recursive_overlap_factor(8, [(0, 1, 2)], telemetry=tel),
    ):
        failed = False
        try:
            bad()
        except ValueError:
            failed = True
        _check(failed, "Factorizer boundary failed to reject forbidden input!")
    _check(tel.rejected_boundary_violations == 3, "Expected 3 recorded boundary rejections")


def test_ad223q_five_comparison_items_receipt() -> None:
    _check(PATH_31.is_file(), "Missing Follow-Up 31 receipt")
    r31 = json.loads(PATH_31.read_text(encoding="utf-8"))

    it1 = r31["item1_256_historical_runs_and_stronger_single_side_check"]
    _check(it1["paired_held_back_4_unseen_edges_inferred_exact"] == 256, "Expected 256/256 held-back 4 edges")
    _check(it1["interim_wrong_fits_across_all_1024_runs"] == 0, "Expected 0 interim wrong fits")
    shist = it1["stronger_exhaustive_20160_class_single_side_audit"]["surviving_classes_mod_rename_histogram"]
    _check(
        shist["paired"] == {"1": 256}
        and shist["rival"] == {"1": 256}
        and shist["actual"] == {"2": 76, "6": 180}
        and shist["bus"] == {"0": 256},
        f"Unexpected stronger single-side survivor histogram: {shist}",
    )

    it2 = r31["item2_binary_enumeration_verdict_ambiguity_and_6edge_hitting_set"]
    hier = it2["four_level_codebook_hierarchy_out_of_40320"]
    _check(
        hier["exact_shift_code_bijections"] == 2
        and hier["ordered_coordinate_equality_partition_bijections"] == 8
        and hier["fixed_1bit_verdict_preserving_bijections"] == 48
        and hier["merely_useful_strict_lead_0210_solution_bijections"] == 1024,
        f"Unexpected 40,320 hierarchy: {hier}",
    )
    hs = it2["independent_antichain_hitting_set_6edge_verification"]
    _check(
        hs["forcing_subsets_of_size_le_5"] == 0
        and hs["forcing_subsets_of_size_6_out_of_8008"] == 26
        and hs["forcing_subsets_of_size_6_inside_12_seen_edges"] == 5,
        f"Unexpected independent hitting-set 6-edge counts: {hs}",
    )

    it3 = r31["item3_288_graphs_120_controls_partial_connectivity_and_mixed_tower"]
    _check(
        it3["equivalence_query_288_positive_cases"]["total_recovered"] == 288
        and it3["equivalence_query_288_positive_cases"]["total_equivalence_queries"] == 41701
        and it3["partial_connectivity_and_counterexample_selection_bias"][
            "uniform_12_edge_subsets_fiber_connected_4_pow_4"
        ]
        == 256,
        "Unexpected Item 3 totals",
    )

    it4 = r31["item4_27_fresh_transfers_6costs_and_unselected_samples"]
    _check(
        it4["learned_aligned_and_certified"] == 27
        and it4["explicit_hinted_certified"] == 27
        and it4["random_code_certified"] == 0
        and it4["total_producer_feedback_counterexamples"] == 7671
        and it4["total_sampler_candidate_draws"] == 8031,
        "Unexpected Item 4 transfer totals",
    )


def test_lean4_overlap_and_arbitrary_length_zero_sorry_and_compiled() -> None:
    ov_p = REPO_ROOT / "scratch" / "leancheck" / "Overlap.lean"
    ov_arb_p = REPO_ROOT / "scratch" / "leancheck" / "OverlapArbitraryLength.lean"
    _check(ov_p.is_file() and ov_arb_p.is_file(), "Missing Overlap.lean or OverlapArbitraryLength.lean")

    for lp in (ov_p, ov_arb_p):
        txt = lp.read_text(encoding="utf-8")
        _check(not re.search(r"\bsorry\b", txt), f"sorry found in {lp.name}")
        _check(not re.search(r"^\s*axiom\s+", txt, flags=re.MULTILINE), f"Custom axiom in {lp.name}")

    olean_dir = REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean"
    _check(
        (olean_dir / "Overlap.olean").is_file() and (olean_dir / "OverlapArbitraryLength.olean").is_file(),
        "Compiled Overlap.olean / OverlapArbitraryLength.olean missing from .lake/build",
    )


def test_ad224q_postfreeze_active_policies_unequal_depth_and_two_world_witnesses() -> None:
    _check(PATH_32B.is_file(), "Missing Follow-Up 32b receipt")
    r32b = json.loads(PATH_32B.read_text(encoding="utf-8"))

    arm1 = r32b["arm1_directed_membership_probes_64_shuffles"]
    _check(
        arm1["recover_whole_encoding"]["balanced_split"]["probes_mean"]
        < arm1["recover_whole_encoding"]["random"]["probes_mean"]
        and arm1["answer_single_equality_question"]["balanced_split"]["probes_mean"]
        < arm1["recover_whole_encoding"]["balanced_split"]["probes_mean"],
        f"Expected active split < random and single-question < whole-encoding: {arm1}",
    )

    uneq = r32b["unequal_depth_multi_stream_factorization"]
    _check(
        uneq["mixed_B2_3_x_B2_2_32tokens_recovered"] == "24 / 24"
        and uneq["fresh_B2_4_x_B2_2_64tokens_recovered"] == "12 / 12"
        and uneq["fresh_coprime_B3_3_x_B2_2_108tokens_recovered"] == "12 / 12"
        and uneq["unstructured_96_controls_false_accepts"] == 0,
        f"Unexpected unequal-depth multi-stream results: {uneq}",
    )

    # Confirm bogus single-world or non-disagreeing impossibility claim is rejected fail-closed:
    rejected = False
    try:
        build_two_world_impossibility_witness(
            [{"world_id": "w0", "target_value": True}, {"world_id": "w1", "target_value": True}],
            target_fn_name="bogus_agreeing_worlds",
        )
    except ValueError:
        rejected = True
    _check(rejected, "build_two_world_impossibility_witness failed to reject agreeing worlds!")

    imposs = r32b["unidentifiable_coordinates_two_world_impossibility_witnesses"]
    _check(len(imposs) == 4, "Expected all 4 two-world impossibility certificates")
    for k_id, wit in imposs.items():
        _check(
            wit["impossibility_certified_by_two_consistent_worlds"]
            and wit["world_a"]["target_value"] != wit["world_b"]["target_value"],
            f"Invalid two-world witness on {k_id}: {wit}",
        )


def test_assert_free_hash_free_no_local_paths_and_handoff33_parity() -> None:
    modules = [
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup31_ad223q_comparison_and_audit.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup32a_ad224q_active_ambiguity_freeze.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup32b_ad224q_postfreeze_evaluation.py",
        REPO_ROOT / "llmopt" / "weightspace" / "phase_ad_followup33_receipt_bound_handoff_ad223q_ad224q.py",
    ]
    for mp in modules:
        src = mp.read_text(encoding="utf-8")
        _check(not LOCAL_HOME_RE.search(src), f"Local user path leaked in {mp.name}")
        tree = ast.parse(src)
        for nd in ast.walk(tree):
            _check(not isinstance(nd, ast.Assert), f"Removable Python assert found in {mp.name}")
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name):
                _check(nd.func.id != "hash", f"Unstable built-in hash() found in {mp.name}")

    for rp in (PATH_31, PATH_32A, PATH_32B, PATH_HANDOFF_33):
        _check(not LOCAL_HOME_RE.search(rp.read_text(encoding="utf-8")), f"Local path leaked in {rp.name}")

    ver = verify_handoff_33_against_receipts()
    _check(ver["verified"], f"Handoff 33 verification failed: {ver}")
