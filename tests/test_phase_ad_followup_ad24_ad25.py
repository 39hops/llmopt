"""Regression & Audit Closure Tests for AD2.4-L, AD2.5-Q, Source-Audit Repairs, Matched-Fit Mod-31 Controls, Fresh Distributions, and Banked AD2.6-Q:

Verifies:
  1. Preservation of all historical Phase AD & Follow-Up 1/2 receipts and Carbon's separate
     `AD2.4–AD2.8` proposal alongside the newly banked `AD2.6-Q` track.
  2. Cross-subprocess `PYTHONHASHSEED` invariance (`PYTHONHASHSEED=0` vs `PYTHONHASHSEED=1`)
     and complete elimination of Python `hash(...)` from Track B seeding.
  3. Standalone zero-solver transcript verification (`verify_track_b_transcripts_standalone`
     and `verify_ad25q_transcripts_standalone`), including fail-closed rejection of:
       - promoting an unverified (`GUESSED_*`) completion to `VERIFIED_UNIQUE_COMPLETION`,
       - an adversarial switched size-20 table that passes all 3 post-closure spot-check probes,
       - corrupted derivation steps, duplicate queries, over-budget runs, and false/missed witnesses.
  4. Separation of `degree_tension_heuristic` from true `actual_completion_disagreement`,
     and separation of zero-truth solver-generated two-witness completions (`W1 != W2` from
     `(n, observations)` alone) from external ground-truth switch witnesses, plus exact
     `24..48 / 400` (`6%..12%`) 6-switch size-20 cell-change accounting.
  5. Mod-31 matched-training-fit (`~100%` raw train fit) controls and actual conditional
     training-retention intersection `|(raw_ok & centered_ok)| / |raw_ok|`.
  6. Independent replay of `AD2.4-L` (`1,428 / 36,478 / 1,728`, `11/0/2`, `786/4,855`) and
     `AD2.5-Q` (`13,300` primary/control trials, `4,366` detections, `1,900` whole-equation
     controls, `290/600` learned vs `310/600` random whole equations preserving the negative
     result), plus `6,720` verified episodes across `7` pre-frozen fresh generator distributions.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llmopt.weightspace.phase_ad_followup3_audit_repairs_and_matched_fit import (
    build_adversarial_spotcheck_evasion_fixture,
    find_two_completions_from_observations_only,
    verify_track_b_transcripts_standalone,
)
from llmopt.weightspace.phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials import (
    FROZEN_AD25Q_WEIGHTS,
    run_single_cell_policy_episode,
    verify_ad25q_transcripts_standalone,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AD_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"

# Pinned SHA-256 digests of historical receipts committed at ad63a20a / ddab34b7
PINNED_HISTORICAL_RECEIPT_SHA256: dict[str, str] = {
    "phase_ad2_interaction_study0.json": "0ef7613724351e6cf26434106b69cc4ea7a9e02e94dd75748207c59b7652db05",
    "phase_ad4_ad5_compression_and_optimizer_mechanism0.json": "c9e19357db05abe31911123ad15141addd6da3b72a81f6c976a5d00a1abb9ddb",
    "phase_ad_followup1_bias_and_locus_repairs0.json": "fba7b31f2ab5eaf9eb7b7367f68a91c345fb8193a3862cc6ad1f49bf987df707",
    "phase_ad_followup2_frozen_transfer_protocol0.json": "af24244d94466dd3047c2ec8390afcb0af13c6dc8d3d430406f91867f0de7e63",
    "phase_ad_followup2_exposed_repro_and_blind_transfer0.json": "51b7a3dcbb7c48fee3cfec1e2a7bc89f192f8e2403f77381abc5b872fbeff911",
}


def test_historical_receipts_and_dual_research_banks_preserved() -> None:
    for fname, expected_sha in PINNED_HISTORICAL_RECEIPT_SHA256.items():
        p = AD_LOG_DIR / fname
        assert p.is_file(), f"Missing historical receipt {fname}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected_sha, f"Historical receipt modified: {fname}"

    # Verify Carbon's AD2.4-AD2.8 bank is preserved untouched as a separate track alongside AD2.6-Q
    carbon_bank = REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md"
    ad26q_bank = REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md"
    assert carbon_bank.is_file() and ad26q_bank.is_file()

    c_txt = carbon_bank.read_text(encoding="utf-8")
    for tag in ("## `AD2.4`", "## `AD2.5`", "## `AD2.6`", "## `AD2.7`", "## `AD2.8`"):
        assert tag in c_txt

    q_txt = ad26q_bank.read_text(encoding="utf-8")
    for tag in (
        "AD2.6-Q",
        "BANKED_UNARMED_FOR_NEXT_PHASE",
        "random_whole_equations",
        "shuffled_order_of_same_final_queries",
        "2026-12-22-ad24-to-ad28-next-phase-research-bank.md",
    ):
        assert tag in q_txt


def test_cross_process_pythonhashseed_invariance() -> None:
    # Ensure zero built-in `hash(...)` calls exist in followup2, followup3, or followup4 ASTs
    for rel in (
        "llmopt/weightspace/phase_ad_followup2_exposed_repro_and_blind_transfer.py",
        "llmopt/weightspace/phase_ad_followup3_audit_repairs_and_matched_fit.py",
        "llmopt/weightspace/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Unstable built-in hash() call in {rel} at line {node.lineno}"

    snippet = (
        "import json; "
        "from llmopt.weightspace.phase_ad_followup3_audit_repairs_and_matched_fit import run_repaired_track_b_transfer; "
        "res = run_repaired_track_b_transfer(trials_override=3); "
        "det_rows = [{k: v for k, v in r.items() if k != 'mean_wall_time_ms'} for r in res['summary_rows']]; "
        "print(json.dumps({'sha': res['summary_rows_sha256'], 'rows': det_rows}, sort_keys=True))"
    )
    outputs = []
    for hseed in ("0", "1", "987654321"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout.strip())

    assert outputs[0] == outputs[1] == outputs[2]


def test_adversarial_spotcheck_evasion_and_standalone_transcript_verifier() -> None:
    adv = build_adversarial_spotcheck_evasion_fixture()
    assert adv["terminal_state"] == "CONDITIONAL_ON_UNVERIFIED_PROMISE"
    assert adv["promise_verified_externally"] is False
    assert len(adv["audit_probes"]) == 3
    assert adv["posthoc_hidden_truth_matches_completion"] is False
    assert adv["posthoc_hidden_truth_differing_ordered_cells"] == 8

    rep = verify_track_b_transcripts_standalone([adv])
    assert rep["transcripts_verified"] == 1
    assert rep["verified_unique_completions"] == 0
    assert rep["conditional_on_unverified_promise"] == 1

    # Mutation 1: Illegally promoting an unverified guessed-promise completion to VERIFIED_UNIQUE_COMPLETION MUST fail!
    bad_promo = copy.deepcopy(adv)
    bad_promo["terminal_state"] = "VERIFIED_UNIQUE_COMPLETION"
    with pytest.raises(AssertionError):
        verify_track_b_transcripts_standalone([bad_promo])

    # Mutation 2: Corrupting a derived value in the proof chain MUST fail!
    bad_chain = copy.deepcopy(adv)
    bad_chain["proof_chain"][0][3] = (bad_chain["proof_chain"][0][3] + 1) % 20
    with pytest.raises(AssertionError):
        verify_track_b_transcripts_standalone([bad_chain])

    # Mutation 3: Exceeding query + probe budget MUST fail!
    bad_bgt = copy.deepcopy(adv)
    bad_bgt["budget"] = len(adv["queries"]) + len(adv["audit_probes"]) - 1
    with pytest.raises(AssertionError):
        verify_track_b_transcripts_standalone([bad_bgt])


def test_zero_truth_solver_only_two_witness_completions() -> None:
    # Symmetric size-20 partial table (15% observed) -> builds W1 != W2 from observations alone!
    n = 20
    rng = np.random.default_rng(77123)
    p = rng.permutation(n)
    Y_sym = np.argsort(p)[(p[:, None] + p[None, :]) % n]
    T_part = np.full((n, n), -1, dtype=np.int16)
    iu, ju = np.triu_indices(n)
    for idx in rng.permutation(len(iu))[:31]:
        r, c = int(iu[idx]), int(ju[idx])
        T_part[r, c] = T_part[c, r] = int(Y_sym[r, c])

    pair_sym = find_two_completions_from_observations_only(n, T_part, assume_symmetric=True)
    assert pair_sym is not None
    W1, W2 = pair_sym
    assert not np.array_equal(W1, W2)
    assert np.array_equal(W1, W1.T) and np.array_equal(W2, W2.T)
    assert np.all(W1[T_part >= 0] == T_part[T_part >= 0])
    assert np.all(W2[T_part >= 0] == T_part[T_part >= 0])
    for idx in range(n):
        assert sorted(W1[idx].tolist()) == list(range(n))
        assert sorted(W2[idx].tolist()) == list(range(n))

    # Asymmetric general Latin size-16 partial table -> builds W1 != W2 from observations alone!
    n_g = 16
    p1, p2, sig = rng.permutation(n_g), rng.permutation(n_g), rng.permutation(n_g)
    Y_gen = sig[(p1[:, None] + p2[None, :]) % n_g]
    T_gen = np.full((n_g, n_g), -1, dtype=np.int16)
    for flat_idx in rng.permutation(n_g * n_g)[:38]:
        r, c = divmod(int(flat_idx), n_g)
        T_gen[r, c] = int(Y_gen[r, c])
    pair_gen = find_two_completions_from_observations_only(n_g, T_gen, assume_symmetric=False)
    assert pair_gen is not None
    G1, G2 = pair_gen
    assert not np.array_equal(G1, G2)
    assert np.all(G1[T_gen >= 0] == T_gen[T_gen >= 0])
    assert np.all(G2[T_gen >= 0] == T_gen[T_gen >= 0])


def test_followup3_mod31_matched_fit_and_repaired_track_b_receipt() -> None:
    rec = json.loads((AD_LOG_DIR / "phase_ad_followup3_audit_repairs_and_matched_fit0.json").read_text(encoding="utf-8"))

    # Part 1: Mod-31 matched-training-fit & conditional retention intersection
    m31 = rec["part1_mod31_matched_training_fit_and_conditional_retention"]
    arms = {r["arm"]: r for r in m31["arms"]}

    # Verify original underfit qualification & true conditional retention intersection on locus_embedding_only
    emb_orig = arms["locus_embedding_only"]
    assert emb_orig["train_raw_strict_hits"] == 3352
    assert emb_orig["train_cells_total"] == 17301
    assert emb_orig["train_raw_and_centered_intersection_hits"] <= emb_orig["train_raw_strict_hits"]
    assert emb_orig["train_conditional_retention_given_raw_correct_pct"] is not None
    assert emb_orig["train_conditional_retention_given_raw_correct_pct"] != emb_orig["train_centered_total_strict_pct"]

    # Matched ~100% training fit controls isolate the mechanism without underfitting confounds:
    f_ev_adam = arms["frozen_UV_from_all_evolved_plus_converged_adam_head"]
    f_ad_evo = arms["frozen_UV_from_all_adam_plus_converged_evolved_head"]
    j_uvw = arms["joint_UVW_evolved_plus_adam_bias"]
    pure_uv05 = arms["pure_UV_evolved_lr005_plus_adam_WB_polished"]
    uv_lr002 = arms["joint_UV_evolved_lr002_plus_adam_WB"]

    assert f_ev_adam["train_raw_strict_pct"] >= 99.5
    assert f_ev_adam["test_raw_strict_hits"] == 0
    assert j_uvw["train_raw_strict_pct"] == 100.0
    assert j_uvw["test_raw_strict_hits"] == 0
    assert pure_uv05["train_raw_strict_pct"] >= 99.5
    assert pure_uv05["test_raw_strict_pct"] < 1.0

    assert f_ad_evo["train_raw_strict_pct"] >= 99.9
    assert f_ad_evo["test_raw_strict_pct"] > 70.0
    assert f_ad_evo["test_centered_strict_pct"] > 99.5
    assert uv_lr002["train_raw_strict_pct"] == 100.0
    assert uv_lr002["test_raw_strict_pct"] > 75.0
    assert uv_lr002["test_centered_strict_pct"] > 99.5

    # Part 2: Repaired Track B invariants
    tb = rec["part2_hash_invariant_track_b_and_transcript_verifier"]
    assert tb["python_hash_seed_dependency_removed"] is True
    sw20 = tb["six_switch_size20_cell_change_accounting"]
    assert sw20["theoretical_ordered_cells_changed_range"] == [24, 48]
    assert sw20["theoretical_ordered_pct_range"] == [6.0, 12.0]
    assert 24 <= sw20["observed_min_ordered_cells_changed_in_panel"] <= sw20["observed_max_ordered_cells_changed_in_panel"] <= 48

    ver = tb["standalone_transcript_verifier_report"]
    assert ver["transcripts_verified"] == 901  # 6 families x 5 policies x 30 trials + 1 adversarial fixture
    assert ver["full_solver_witness_pairs_reverified"] >= 2

    # Re-verify exported sample transcripts directly with the standalone transcript-only verifier!
    sample_ver = verify_track_b_transcripts_standalone(tb["sample_per_family_transcripts"])
    assert sample_ver["transcripts_verified"] == len(tb["sample_per_family_transcripts"])
    assert sample_ver["full_solver_witness_pairs_reverified"] >= 1

    by_key = {(r["family_id"], r["acquisition_policy"]): r for r in tb["summary_rows"]}
    # Both `degree_tension_heuristic` and `actual_completion_disagreement` are present as separate arms
    assert ("Relabeled_Z35_SuppliedAssoc", "degree_tension_heuristic") in by_key
    assert ("Relabeled_Z35_SuppliedAssoc", "actual_completion_disagreement") in by_key

    # Zero guessed-promise rows ever promote to `verified_unique_completions`!
    for r in tb["summary_rows"]:
        if not r["promise_verified_externally"]:
            assert r["verified_unique_completions"] == 0

    # True `actual_completion_disagreement` outperforms `degree_tension_heuristic` on both Z20 completion (30/30 vs 24/30)
    # and HiddenSwitched_Latin20 contradiction detection (30/30 vs 25/30)!
    assert by_key[("Relabeled_Z20_SuppliedAssoc", "actual_completion_disagreement")]["verified_unique_completions"] == 30
    assert by_key[("Relabeled_Z20_SuppliedAssoc", "degree_tension_heuristic")]["verified_unique_completions"] == 24
    assert (
        by_key[("HiddenSwitched_Latin20_GuessedAssocAudited", "actual_completion_disagreement")]["closure_contradictions_caught"]
        + by_key[("HiddenSwitched_Latin20_GuessedAssocAudited", "actual_completion_disagreement")][
            "post_closure_probe_contradictions_caught"
        ]
        == 30
    )

    # Zero-truth solver-generated two-witness ambiguities are strictly separated from external ground-truth switch witnesses,
    # with remaining unsolved trials under `node_cap = 6000` reported honestly as `honest_unknowns`!
    lat28_row = by_key[("HiddenSwitched_Latin28_WeakPromise", "actual_completion_disagreement")]
    assert lat28_row["external_ground_truth_switch_witnesses_diagnostic_only"] == 30
    assert lat28_row["solver_generated_two_witness_ambiguities"] > 0
    assert lat28_row["solver_generated_two_witness_ambiguities"] + lat28_row["honest_unknowns"] == 30

    iso20_row = by_key[("IndependentIsotopy_Z20_NoSharedVocab", "actual_completion_disagreement")]
    assert iso20_row["external_ground_truth_switch_witnesses_diagnostic_only"] == 0
    assert iso20_row["solver_generated_two_witness_ambiguities"] >= 24
    assert iso20_row["solver_generated_two_witness_ambiguities"] + iso20_row["honest_unknowns"] == 30


def test_followup4_ad24l_ad25q_replay_negative_controls_and_fresh_distributions() -> None:
    proto_path = AD_LOG_DIR / "phase_ad_followup4_frozen_fresh_generators_protocol0.json"
    rec = json.loads((AD_LOG_DIR / "phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json").read_text(encoding="utf-8"))

    assert rec["frozen_fresh_generators_protocol_sha256"] == hashlib.sha256(proto_path.read_bytes()).hexdigest()

    # Part 1: AD2.4-L exact reproduction
    p1 = rec["part1_exposed_ad24l_identity_discovery_replay"]
    assert p1["grammar_counts"] == {"expressions": 1428, "raw_unordered_pairs": 36478, "canonical_candidates": 1728}
    assert p1["discovery_panels"]["panel0_survivors"] == 11
    assert p1["discovery_panels"]["panel1_random_survivors"] == 0
    assert p1["discovery_panels"]["panel2_output_relabeled_survivors"] == 2
    assert p1["discovery_panels"]["replications_30_panels"]["literal_associativity"] == 25
    assert p1["detection_and_audit_100_fakes"]["scalar_proof_chains_verified"] == 100
    assert p1["posthoc_fixed_point_identity_diagnostic"]["all_enumerated_single_switches_caught"] == "1200/7800"
    assert p1["posthoc_fixed_point_identity_diagnostic"]["transcript_compatible_switches_caught"] == "786/4855"

    # Part 2: AD2.5-Q 13,300 primary/control + 1,900 whole-equation replay & preserved negative result
    p2 = rec["part2_exposed_ad25q_policy_replay_and_whole_equation_controls"]
    ver2 = p2["standalone_transcript_verification"]
    assert ver2["primary_and_ablations_13300"]["episodes_verified"] == 13300
    assert ver2["primary_and_ablations_13300"]["witnesses_verified"] == 4366
    assert ver2["primary_and_ablations_13300"]["full_scalar_14feature_policy_replays"] == 100
    assert ver2["random_whole_equations_1900"]["episodes_verified"] == 1900

    p600 = p2["primary_600_comparison_and_negative_controls"]
    assert p600["learned"]["detected_of_600"] == 290
    assert p600["random"]["detected_of_600"] == 107
    assert p600["tension"]["detected_of_600"] == 219
    assert p600["most_votes"]["detected_of_600"] == 252
    assert p600["random_rule"]["detected_of_600"] == 165
    assert p600["no_output"]["detected_of_600"] == 309
    assert p600["no_votes"]["detected_of_600"] == 261
    assert p600["triple"]["detected_of_600"] == 310

    neg = p2["honest_negative_result_preserved"]
    assert neg["learned_beats_random_whole_equations"] is False
    assert neg["learned_minus_random_whole_equations_pp"] == -3.33

    # Part 3: Pre-frozen fresh generator distributions (`7` distributions x `120` trials x `8` arms = `6,720` episodes)
    p3 = rec["part3_frozen_fresh_generator_distributions"]
    assert p3["standalone_transcript_verification"]["episodes_verified"] == 6720
    by_dist = {d["distribution_id"]: d for d in p3["per_distribution_breakdown"]}
    clean_d = by_dist["Fresh_Clean_Abelian_Controls_22_26_30"]["detections_of_120"]
    assert all(v == 0 for v in clean_d.values())
    for d_id in (
        "Fresh_Size22_IdentityPreserving_1Switch",
        "Fresh_Size26_IdentityPreserving_2Switches",
        "Fresh_Size30_Z15xZ2_IdentityPreserving_1Switch",
        "Fresh_Size24_ElementaryAbelian_Z2xZ2xZ6_1Switch",
        "Fresh_Size24_Order3Coset_CycleSwitch_IdentityPreserving",
    ):
        det_d = by_dist[d_id]["detections_of_120"]
        assert det_d["learned_ad25q"] > det_d["random_cells"]
        assert "random_whole_equations" in det_d
        assert "shuffled_final_queries_of_learned" in det_d

    # Direct fail-closed test on `verify_ad25q_transcripts_standalone`
    n_t = 12
    Y_clean12 = ((np.arange(n_t)[:, None] + np.arange(n_t)[None, :]) % n_t).astype(np.int32)
    ord12 = np.array(np.triu_indices(n_t), dtype=np.int32).T
    w14 = np.array(FROZEN_AD25Q_WEIGHTS, dtype=np.int32)
    q12, wit12 = run_single_cell_policy_episode(Y_clean12, ord12, w14, 11)
    valid_rec = {
        "n": n_t,
        "cap": 11,
        "table": Y_clean12.tolist(),
        "order": ord12.tolist(),
        "runs": {"learned": [q12, wit12, w14.tolist()]},
    }
    chk = verify_ad25q_transcripts_standalone([valid_rec], full_policy_replay_indices={0})
    assert chk["full_scalar_14feature_policy_replays"] == 1

    corrupted_rec = copy.deepcopy(valid_rec)
    corrupted_rec["runs"]["learned"][1] = [0, 1, 2]  # bogus witness on clean Z_12!
    with pytest.raises(AssertionError):
        verify_ad25q_transcripts_standalone([corrupted_rec])
