"""Regression, isolation, certificate, replay, and mutation tests for Phase Z (pre-comparison pass)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "logs" / "research_2026_12_21z"


def _load(name: str) -> dict:
    p = REC_DIR / name
    assert p.is_file(), f"Missing Phase Z receipt: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_z0_y5_overlap_rejected_and_historical_receipt_untouched() -> None:
    from llmopt.weightspace import phase_z0_repaired_y5_proposer as z0p
    from llmopt.weightspace import phase_z0_y5_measurement_repair as z0r

    z0 = _load("phase_z0_y5_measurement_repair0.json")
    assert z0["scipy_imported"] is False
    assert z0["all_verdicts_pass"] is True
    assert z0["exposure"]["blind_status_of_y5_replay"] == "NON_BLIND_HISTORICAL_REPLAY"
    assert z0["exposure"]["counted_as_blind"] is False
    assert z0["defect_reproductions"]["defect_a_overlap_rejected_fail_closed"] is True
    assert z0["defect_reproductions"]["defect_b_old_proposer_ignored_empty_menu"] is True
    assert z0["competing_predictions_present_at_round0"] is True
    assert z0["recurrence_extrapolation_control"]["all_exact_despite_multiple_candidates"] is True

    # Historical Y5 receipt bytes must match the pinned SHA-256 unchanged.
    hist_path = REPO_ROOT / z0["historical_y5_preserved_untouched"]["receipt_relpath"]
    assert hashlib.sha256(hist_path.read_bytes()).hexdigest() == z0["historical_y5_preserved_untouched"]["receipt_sha256"]

    # Runtime validator rejects direct overlap & disallowed Cayley-Hamilton extrapolation.
    obs12 = {"root_returns": [0] * 12, "total_walks": [0] * 12}
    with pytest.raises(ValueError, match="INPUT_TARGET_OVERLAP"):
        z0r.validate_no_input_target_overlap(obs12, {"n_vertices": 5}, ["total_walks_len5", "root_returns_len6"])
    with pytest.raises(ValueError, match="INPUT_TARGET_OVERLAP"):
        z0r.validate_no_input_target_overlap(obs12, {"n_vertices": 5}, ["root_returns_len15"], allow_recurrence_extrapolation=False)
    ok_ext = z0r.validate_no_input_target_overlap(obs12, {"n_vertices": 5}, ["root_returns_len15"], allow_recurrence_extrapolation=True)
    assert ok_ext["valid"] is True and len(ok_ext["extrapolation_targets_flagged"]) == 1

    # Menu resolution distinguishes omitted/None from explicit empty [].
    g_def, m_def = z0p.resolve_query_grammar({})
    g_none, m_none = z0p.resolve_query_grammar({"query_grammar": None})
    g_emp, m_emp = z0p.resolve_query_grammar({"query_grammar": []})
    assert m_def == "DEFAULT_FROM_MISSING" and len(g_def) == 12
    assert m_none == "DEFAULT_FROM_MISSING" and len(g_none) == 12
    assert m_emp == "DISABLED_EMPTY_MENU" and len(g_emp) == 0
    with pytest.raises(ValueError):
        z0p.resolve_query_grammar({"query_grammar": "not-a-list"})

    # Empty menu disables all queries and keeps retention/uniqueness/prediction distinct.
    aggs = z0["policy_aggregates_nonblind_replay_18_tasks"]
    assert aggs["empty_menu_disabled"]["total_queries"] == 0
    assert aggs["empty_menu_disabled"]["true_candidate_retained"] == 18
    assert aggs["empty_menu_disabled"]["uniquely_identified"] < 18
    assert aggs["empty_menu_disabled"]["abstained_competing"] > 0
    for arm_stats in aggs.values():
        assert arm_stats["wrong_unique"] == 0
        assert arm_stats["wrong_predicted"] == 0


def test_z1_blind_proposer_pure_stdlib_and_zero_task_features() -> None:
    prop_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_blind_proposer.py"
    src = prop_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in stdlib, f"Non-stdlib import: {node.module}"
    forbidden = (
        "out_degree",
        "in_degree",
        "edge_count",
        "sink_count",
        "triangle_count",
        "degree_sorted",
        "neighbor_count",
        "two_hop",
        "self_loop",
        "CTRL_A",
        "CTRL_B",
        "phase_y5",
    )
    for tok in forbidden:
        assert tok not in src, f"Forbidden task-specific token in blind proposer: {tok}"

    # Verify isolated python3 -I execution works with stripped env.
    proc = subprocess.run(
        [sys.executable, "-I", str(prop_path)],
        input=json.dumps({"mode": "get_l0_menu"}),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=15.0,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert len(out["l0_menu"]) > 0


def test_z1_cohort_counts_and_no_split_straddling() -> None:
    manifest = _load("phase_z1_prescore_freeze_manifest0.json")
    post = _load("phase_z1_independent_challenge_postscore0.json")
    assert manifest["scipy_imported"] is False
    assert post["scipy_imported"] is False

    sp = manifest["cohort_5v_split_spec"]
    assert sp["n_graphs_5v"] == 32404
    assert sp["n_collision_families"] == 138
    assert sp["n_holdout_families"] == 46
    assert sp["n_train_families"] == 92
    assert set(sp["holdout_46_family_sha256"]).isdisjoint(set(sp["train_92_family_sha256"]))
    assert sp["all_138_collision_family_sha256_sorted"][:46] == sp["holdout_46_family_sha256"]
    assert sp["all_138_collision_family_sha256_sorted"][46:] == sp["train_92_family_sha256"]

    cs = post["cohort_summary"]
    assert cs["5v_canonical_graphs"] == 32404
    assert cs["6v_le8_canonical_graphs"] == 11552


def test_z1_permanent_certificates_vs_insufficient_evidence() -> None:
    from llmopt.weightspace import phase_z1_cohort_and_certificates as zc

    post = _load("phase_z1_independent_challenge_postscore0.json")
    # Permanent collision pair must certify exact int AND return INSUFFICIENT_EVIDENCE without vertex bound.
    sample_p = post["pair_level_predictions"]["5v_holdout"][0]
    g1, g2 = sample_p["g1"], sample_p["g2"]
    cert = zc.certify_permanent_l0_indistinguishability(g1, g2)
    assert cert["proof_class"] == "IMPOSSIBILITY_PROOF_PERMANENT_L0_INDISTINGUISHABILITY"
    assert cert["all_checks_exact_int"] is True
    assert cert["P_A1_zero"] is True and cert["P_A2_zero"] is True

    ev_no_bnd = zc.classify_l0_evidence(g1, g2, obs_window_L=6, known_vertex_upper_bound=None)
    assert ev_no_bnd["status"] == "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY"

    ev_shallow = zc.classify_l0_evidence(g1, g2, obs_window_L=6, known_vertex_upper_bound=5)
    assert ev_shallow["status"] == "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY"

    # Shallow-window agreeing pairs that later diverge must NOT claim impossibility.
    sw = post["insufficient_evidence_vs_impossibility"]["examples"]
    assert len(sw) >= 1
    assert sw[0]["at_L3"]["status"] == "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY"
    assert sw[0]["at_L6"]["status"] == "SEPARATED_BY_L0"


def test_z1_prescore_commit_binding_and_independent_replay_zero_mismatch() -> None:
    manifest = _load("phase_z1_prescore_freeze_manifest0.json")
    post = _load("phase_z1_independent_challenge_postscore0.json")
    assert post["all_verdicts_pass"] is True
    assert post["exposure"]["comparator_phase_z_material_seen"] is False
    assert manifest["exposure"]["holdout_5v_passed_to_proposer"] is False
    assert manifest["exposure"]["cohort_6v_constructed_or_peeked_before_freeze"] is False

    # Confirm pre_score_commit is a real git ancestor of HEAD.
    pre_sha = post["pre_score_commit"]
    r = subprocess.run(
        ["git", "merge-base", "--is-ancestor", pre_sha, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert r.returncode == 0, f"pre_score_commit {pre_sha} is not an ancestor of HEAD"

    # Confirm frozen manifest SHA-256 matches and all pinned modules still match disk.
    m_sha = hashlib.sha256((REC_DIR / "phase_z1_prescore_freeze_manifest0.json").read_bytes()).hexdigest()
    assert post["prescore_manifest_sha256"] == m_sha
    for rel, exp_sha in manifest["pinned_module_sha256"].items():
        assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == exp_sha, f"Drifted pinned module: {rel}"

    # Independent replay & 10/10 mutations
    rv = post["independent_replay_verification"]
    assert rv["exact_output_mismatches"] == 0
    assert rv["joint_krylov_certificate_mismatches"] == 0
    assert rv["explicit_tuple_formula_checks"] > 0
    assert post["mutation_controls_10"]["all_10_mutations_rejected"] is True
    assert post["mutation_controls_10"]["count"] == 10

    # Controls
    mc = post["mandatory_controls"]
    assert mc["ctrl_old_question_suffices"]["extensions_invoked"] == 0
    assert mc["ctrl_old_question_suffices"]["resolved_by_l0"] == mc["ctrl_old_question_suffices"]["n_holdout_tasks"]
    assert mc["ctrl_no_allowed_change_works"]["adopted_changes"] == []
    assert mc["ctrl_permission_denied_new_obs"]["refused_cleanly_zero_graph_reads"] == mc["ctrl_permission_denied_new_obs"]["n_pairs_tested"]
    assert mc["ctrl_not_worth_acquisition_cost"]["declined_not_worth_cost"] == mc["ctrl_not_worth_acquisition_cost"]["n_pairs_tested"]

    # Zero wrong uniqueness or wrong target predictions across all arms/splits
    for s_arms in post["splits_arms"].values():
        for arm_data in s_arms.values():
            assert arm_data["wrong_unique"] == 0
            assert all(v == 0 for v in arm_data["target_wrong_predicted"].values())


def test_z1_claim_ledger_and_protected_files() -> None:
    w16_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_w16_blind_structure_proposer.py"
    assert hashlib.sha256(w16_path.read_bytes()).hexdigest().startswith("1d40e4f8")

    # Ensure total tracked Phase Z receipts remain well below 2 MB.
    tot_bytes = sum(p.stat().st_size for p in REC_DIR.glob("*.json"))
    assert tot_bytes < 2 * 1024 * 1024, f"Phase Z receipts exceeded 2 MB: {tot_bytes}"

    from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger

    ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    res = verify_claim_ledger(ledger, REPO_ROOT)
    assert res["all_passed"] is True, f"Claim ledger failures: {res['failed_claims']}"
