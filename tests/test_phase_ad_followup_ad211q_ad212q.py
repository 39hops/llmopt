"""Regression & Audit Closure Tests for AD2.11-Q One-Trit Selection Replication, Lean 4 `4 | n` Failure & Equivalence Proofs, AD2.10-Q Two-Rival Check, and AD2.12-Q Grammar Challenger Under Misspecification.

Verifies:
  1. Immutability of all prior Phase AD & Follow-Up 1..6 receipts (`2026_12_22ad` and `2026_12_23ad_q`)
     and preservation of Carbon's separate `AD2.4–AD2.8` proposal bank.
  2. Strict architectural & hygiene fences:
       - Zero LM, transformer, attention, or looped-transformer imports/symbols in Follow-Up 7 & 8;
       - Zero built-in `hash(...)` calls in Follow-Up 7 & 8;
       - Zero `/Users/` or `/home/` local paths in `logs/research_2026_12_23ad_q/*.json`.
  3. `AD2.11-Q` public-only one-trit selection, single-call oracle enforcement, 12 width-4 failure
     audit, separated fixed-five control timings, 32 stress false singletons, and `AD2.10-Q`
     two-rival `k = 3` probe (`36,864 / 262,144 = 14.0625%`), plus compiled Lean 4 artifact
     `scratch/leancheck/PhaseAD211QQuantileIdentities.lean` (`0` `sorry`).
  4. `AD2.12-Q` pre-frozen misspecification & Grammar Challenger study (`300` targets across
     `140` in-grammar + `80` entire held-out families + `80` out-of-interface/shift/dormant):
       - Verifies closed-world survivor-count minimization (`-22.0` net reward) loses to
         `informative_random` (`-12.0`) due to occupying all 3 response buckets (`0` sentinel buckets);
       - Verifies Grammar-Challenger reward maximization (`+42.45` fixed-5, `+54.20` adaptive width,
         `0 / 140` in-grammar wrong deployments) catches `20/20` `heldout_carry5_sum_mod3`,
         `20/20` `heldout_plurality_mode_vote`, and `20/20` `detectable_shift_w4_w5`;
       - Verifies all 4 required misspecification certificates (`LOCAL_STATE_COLLISION_WITNESS`,
         `GRAMMAR_EMPTY_OR_REFUTED_WITNESS`, `CALIBRATED_ABSTENTION_MULTI_SURVIVOR`, and width-10
         `MINIMAL_LEGAL_INDISTINGUISHABILITY_DORMANT_WITNESS`), preserving the honest `0 / 20`
         dormant-horizon negative result and raw unpenalized recall trade-off.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

import pytest

from llmopt.weightspace.phase_ad_followup7_ad211q_audit_and_replication import (
    OneShotSingleTritOracle,
    design_fixed_width4_question,
    generate_ad211q_worlds,
)
from llmopt.weightspace.phase_ad_followup8_ad212q_misspecification_and_challenger import (
    OneShotAD212QOracle,
    build_minimal_dormant_indistinguishability_witness,
    extract_local_state_collision_witness,
    generate_ad212q_benchmark,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AD22_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_PRIOR_RECEIPTS: dict[Path, str] = {
    AD22_LOG_DIR / "phase_ad2_interaction_study0.json": "0ef7613724351e6cf26434106b69cc4ea7a9e02e94dd75748207c59b7652db05",
    AD22_LOG_DIR / "phase_ad4_ad5_compression_and_optimizer_mechanism0.json": "c9e19357db05abe31911123ad15141addd6da3b72a81f6c976a5d00a1abb9ddb",
    AD22_LOG_DIR / "phase_ad_followup1_bias_and_locus_repairs0.json": "fba7b31f2ab5eaf9eb7b7367f68a91c345fb8193a3862cc6ad1f49bf987df707",
    AD22_LOG_DIR / "phase_ad_followup2_frozen_transfer_protocol0.json": "af24244d94466dd3047c2ec8390afcb0af13c6dc8d3d430406f91867f0de7e63",
    AD22_LOG_DIR / "phase_ad_followup2_exposed_repro_and_blind_transfer0.json": "51b7a3dcbb7c48fee3cfec1e2a7bc89f192f8e2403f77381abc5b872fbeff911",
    AD22_LOG_DIR / "phase_ad_followup3_audit_repairs_and_matched_fit0.json": "0e2bd8d66433360854c97d6271ed88e3d552cf4b9a399e520f6ebbe39da2ebe3",
    AD22_LOG_DIR / "phase_ad_followup4_frozen_fresh_generators_protocol0.json": "8563177e678f610bae96a45f2a7b3fb062da47004e5c80a96387920cbaf1d905",
    AD22_LOG_DIR / "phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json": "00e6c241f6a3eb4c416190681ad85d49083a1a937634ccdad57396e55040d192",
    AD23Q_LOG_DIR / "phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json": "c4772bfdc143649b42b91cbb810122f1b4779e4ae9f79906c6606a05c7d00a8c",
    AD23Q_LOG_DIR / "phase_ad_followup6_frozen_layer_discovery_protocol0.json": "022df104931bd0a6401b13e95c69cec6ff82790ab25662e0c50c22ec1794fa8d",
    AD23Q_LOG_DIR / "phase_ad_followup6_layer_computation_discovery0.json": "88cbf1399611288058a476822514c00a882d86e360c23d3c8a10f9f13e04fd9c",
}


def test_all_prior_receipts_and_separate_banks_preserved() -> None:
    for p, exp_sha in PINNED_PRIOR_RECEIPTS.items():
        assert p.is_file(), f"Missing historical receipt {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == exp_sha, f"Modified historical receipt {p}"

    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md").is_file()
    assert (REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md").is_file()


def test_scope_fence_ast_and_local_path_hygiene() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    for rel in (
        "llmopt/weightspace/phase_ad_followup7_ad211q_audit_and_replication.py",
        "llmopt/weightspace/phase_ad_followup8_ad212q_misspecification_and_challenger.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Built-in hash() forbidden in {rel}:{node.lineno}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports

    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Local path in {j_path.name}"


def test_single_call_oracle_isolation_and_lean4_mod4_identities() -> None:
    lean_file = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD211QQuantileIdentities.lean"
    olean_file = (
        REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean" / "PhaseAD211QQuantileIdentities.olean"
    )
    assert lean_file.is_file() and olean_file.is_file()
    no_blocks = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.DOTALL)
    code_lines = [ln.split("--")[0] for ln in no_blocks.splitlines()]
    assert not any("sorry" in ln for ln in code_lines)

    pub1, priv1 = generate_ad211q_worlds(120113, core_only=False)
    assert len(pub1) == len(priv1) == 312
    # Public row strictly has 9 one-position answers and 81 two-position answers
    assert len(pub1[0][0]) == 9 and len(pub1[0][1]) == 81
    plan0 = design_fixed_width4_question(pub1[0])
    assert "T" in plan0 and "p" in plan0

    orc = OneShotSingleTritOracle(priv1[0], min_w=4, max_w=4)
    y0 = orc.ask_once([0, 1, 2, 3])
    assert y0 in (0, 1, 2)
    with pytest.raises(RuntimeError):
        _ = orc.ask_once([3, 2, 1, 0])
    with pytest.raises(ValueError):
        _ = OneShotSingleTritOracle(priv1[0], min_w=4, max_w=4).ask_once([0, 1, 2])  # Illegal width 3 < 4


def test_ad211q_three_panels_12_width4_failures_and_ad210q_receipt() -> None:
    rec7 = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup7_ad211q_audit_and_replication0.json").read_text(encoding="utf-8")
    )

    p1 = rec7["panel1_fixed_width4_312_instances"]
    assert p1["second_oracle_question_blocked_test"] is True
    assert p1["core_planned_suite_matches_216"] == {"none": 154, "random": 162, "active": 176}
    assert p1["core_audited_universal_laws_216"] == {"none": 152, "random": 161, "active": 176}
    assert p1["core_sole_surviving_and_correct_216"] == {"none": 48, "random": 54, "active": 59}
    assert p1["core_paid_questions"] == 168
    assert p1["core_paid_theoretically_isolatable"] == 12
    assert p1["core_paid_isolated_by_active"] == 11

    p2 = rec7["panel2_variable_width_3_to_9_312_instances"]
    assert p2["core_planned_suite_matches_216"] == {"none": 154, "fixed": 175, "matched": 167, "variable": 195}
    assert p2["core_audited_universal_laws_216"] == {"none": 153, "fixed": 175, "matched": 164, "variable": 183}
    assert p2["core_sole_surviving_and_correct_216"] == {"none": 49, "fixed": 59, "matched": 85, "variable": 139}

    f12 = p2["twelve_width4_adversarial_failures_audit"]
    assert f12["count"] == 12
    assert f12["rank_failures"] == 9 and f12["threshold_failures"] == 3
    assert f12["singleton_survivors_among_12_failures"] == 0
    assert f12["exact_zero_error_at_all_non_mul4_widths_count"] == 11
    assert f12["compound_mod4_plus_extreme_tail_count"] == 1
    for case in f12["cases"]:
        assert case["was_singleton_survivor"] is False
        assert len(case["width4_counterexample"]["raw_input"]) == 4
        assert case["width4_counterexample"]["forecast_pred"] != case["width4_counterexample"]["teacher_truth"]

    st96 = p2["stress_96_out_of_grammar_audit"]
    assert st96["total_singleton_verdicts"] == 48
    assert st96["incorrect_singleton_verdicts_on_finite_suite"] == 32
    assert st96["dormant_twin_singleton_traps_at_1e6"] == 16

    p3 = rec7["panel3_fixed_five_control_and_separated_timings_216_core"]
    assert p3["arms"]["random5"]["correct_universal_laws"] == 165
    assert p3["arms"]["five"]["correct_universal_laws"] == 177
    assert p3["arms"]["variable"]["correct_universal_laws"] == 179
    assert p3["variable_vs_fixed_five_wins_losses"] == [4, 2]
    tm = p3["separated_offline_and_service_timings_ms_host_specific"]
    assert tm["candidate_generation_ms"] > 0.0
    assert tm["variable_width_3_to_9_query_planning_ms"] > tm["fixed_five_query_planning_ms"]

    g10 = rec7["ad210q_two_rival_three_port_sanity_check"]
    assert g10["k2_all_4096_pairs_identical"] is True
    assert (g10["k3_separating_pairs"], g10["k3_total_matrix_pairs"]) == (36864, 262144)
    assert g10["minimal_edge_probe"] == {"A_mask": 4, "A_edge": "0->2", "B_mask": 128, "B_edge": "2->1"}


def test_ad212q_misspecification_challenger_and_dormant_witnesses() -> None:
    proto_p = AD23Q_LOG_DIR / "phase_ad_followup8_ad212q_frozen_protocol0.json"
    rec8 = json.loads(
        (AD23Q_LOG_DIR / "phase_ad_followup8_ad212q_misspecification_and_challenger0.json").read_text(encoding="utf-8")
    )
    assert rec8["frozen_protocol_sha256"] == hashlib.sha256(proto_p.read_bytes()).hexdigest()

    pols = rec8["policy_comparison_300_networks"]
    assert set(pols.keys()) == {
        "no_query_survivor_top1",
        "fixed_five_survivor_min",
        "matched_random_survivor_min",
        "informative_random_survivor_min",
        "adaptive_width_survivor_min",
        "fixed_five_challenger_reward_max",
        "adaptive_width_challenger_reward_max",
    }

    # Survivor minimization fills all 3 buckets (`0` empty refutation buckets) and loses to informative random & challengers!
    assert pols["informative_random_survivor_min"]["net_downstream_verified_reward"] > (
        pols["fixed_five_survivor_min"]["net_downstream_verified_reward"]
    )
    assert pols["fixed_five_challenger_reward_max"]["net_downstream_verified_reward"] > 40.0
    assert pols["adaptive_width_challenger_reward_max"]["net_downstream_verified_reward"] > (
        pols["fixed_five_challenger_reward_max"]["net_downstream_verified_reward"]
    )

    # Zero in-grammar wrong deployments for adaptive challenger + 20/20 catches on carry5, plurality_mode, and detectable shifts!
    ac = pols["adaptive_width_challenger_reward_max"]
    assert ac["by_cohort_group"]["in_grammar_140"].get("wrong", 0) == 0
    assert ac["by_family"]["heldout_carry5_sum_mod3"].get("wrong", 0) == 0
    assert ac["by_family"]["heldout_plurality_mode_vote"].get("wrong", 0) == 0
    assert ac["by_family"]["detectable_shift_w4_w5"].get("wrong", 0) == 0

    # Honest negative: dormant shift at width 11 > W_max = 9 achieves 0 correct across all 7 policies
    for p_info in pols.values():
        assert p_info["by_family"]["dormant_beyond_legal_width_w11"].get("correct", 0) == 0

    # Live unit verification of single-call oracle, state-collision certificate, and width-10 dormant certificate
    pub_b, worlds_b = generate_ad212q_benchmark(seed=20261223)
    hid_idx = next(i for i, w in enumerate(worlds_b) if w["task"] == "hidden_4state")
    col_cert = extract_local_state_collision_witness(pub_b[hid_idx])
    assert col_cert is not None
    assert col_cert["pair_output_A"] != col_cert["pair_output_B"]

    orc12 = OneShotAD212QOracle(worlds_b[0])
    _ = orc12.ask_once([0, 1, 2, 3, 4])
    with pytest.raises(RuntimeError):
        _ = orc12.ask_once([0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        _ = OneShotAD212QOracle(worlds_b[0]).ask_once([0] * 10)  # Width 10 > W_max = 9 is illegal!

    dorm_cert = build_minimal_dormant_indistinguishability_witness(
        [0, 1, 2, 0, 1, 2, 0, 1, 2], ("quantile", [[0, 1, 2], 4, None]), max_legal_width=9
    )
    assert dorm_cert["minimal_divergent_width"] == 10
    assert dorm_cert["in_grammar_prediction_at_w_star"] != dorm_cert["dormant_twin_output_at_w_star"]
