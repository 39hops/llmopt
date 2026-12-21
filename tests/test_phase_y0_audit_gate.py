"""Pre-fix failing -> post-fix passing regression tests for Phase Y0 audit gate (`Y0.01`–`Y0.12`).

Each test binds directly to a finding in `phase_x_independent_audit.md` / `phase_y_carbon_relay.md`
and verifies that:
  - the old bug / gap is caught and rejected,
  - the repaired invariant passes, and
  - mutation checks fail closed when evidence, node IDs, hashes, or bounds are corrupted.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mpmath as mp
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_y0_01_x0_collected_node_ids_and_closure_mutations(tmp_path: Path) -> None:
    """Y0.01: X0 must bind real pytest-collected node IDs, reject mutations, and bind W13 deps/config."""
    collected = subprocess.check_output(
        [sys.executable, "-m", "pytest", "tests/test_phase_x0_audit_regressions.py", "--collect-only", "-q"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    real_nodes = {ln.strip() for ln in collected.splitlines() if ln.startswith("tests/test_phase_x0_audit_regressions.py::")}
    assert len(real_nodes) == 6

    x0_repaired = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x0_audit_closure_v1_y0_repaired0.json"
    assert x0_repaired.is_file(), "Y0.01 requires superseding X0 closure receipt under logs/research_2026_12_21y/"
    doc = json.loads(x0_repaired.read_text(encoding="utf-8"))
    assert len(doc["findings"]) == 6
    for row in doc["findings"]:
        assert row["regression_test"] in real_nodes, f"Nonexistent pytest node ID: {row['regression_test']}"
        assert row["pytest_node_verified_collected"] is True
        assert row["underlying_data_checks_passed"] is True

    # Verify mutation checks exist and reject missing evidence, bad node ID, stale SHA, inconsistent flag:
    from llmopt.weightspace import phase_x0_audit_closure as x0_mod

    assert hasattr(x0_mod, "verify_x0_closure_document")
    muts = x0_mod.run_x0_closure_mutation_checks(doc, REPO_ROOT)
    for k in ("missing_evidence", "nonexistent_test_node", "stale_artifact_sha256", "inconsistent_pass_flag"):
        assert muts[k]["rejected"] is True, f"Y0.01 mutation check {k} failed to reject"

    # Verify W13 strict resume binds dependency_versions and training_config_sha256:
    from llmopt.weightspace import phase_w13_metal_butterfly_triad_ladder as w13

    art = tmp_path / "dummy.v1bfly"
    art.write_bytes(b"ok-bytes")
    sha = hashlib.sha256(b"ok-bytes").hexdigest()
    expected = {
        "artifact_sha256": sha,
        "train_corpus_sha256": "aaa",
        "tokenizer_sha256": "bbb",
        "seed": 101,
        "operator_code_sha256": "ccc",
        "training_config": {"n_steps": 160, "batch_size": 12, "ctx_len": 256, "peak_lr": 2.4e-3},
        "training_config_sha256": hashlib.sha256(b'{"batch_size":12,"ctx_len":256,"n_steps":160,"peak_lr":0.0024}').hexdigest(),
        "dependency_versions": {"python": "3.12", "mlx": "0.25", "numpy": "2.0"},
    }
    assert w13.verify_w13_resume_record_strict(dict(expected), art, expected) is True
    bad_cfg = dict(expected, training_config={"n_steps": 60, "batch_size": 12, "ctx_len": 256, "peak_lr": 2.4e-3})
    assert w13.verify_w13_resume_record_strict(bad_cfg, art, expected) is False
    bad_dep = dict(expected, dependency_versions={"python": "3.11", "mlx": "0.25", "numpy": "2.0"})
    assert w13.verify_w13_resume_record_strict(bad_dep, art, expected) is False


def test_y0_02_x2_exact_tie_lowest_vocab_id_all_permutations_and_nonfinite() -> None:
    """Y0.02: Audit logits [4, 4, -10, -5] must pick original ID 0 across ALL shortlist permutations."""
    from llmopt.weightspace import phase_x2_direct_decision_and_rival_sets as x2

    W = np.array([[0.0, 1.0], [4.0, 0.0], [0.0, 0.0], [4.0, 1.0]], dtype=np.float32)
    b = np.array([3.0, 0.0, -10.0, -10.0], dtype=np.float32)
    H = np.array([[1.0, 1.0]], dtype=np.float32)

    res = x2._benchmark_regime("audit_tie", W, b, H, shortlist_k=2, pca_rank=1)
    assert res["methods"]["Dense_Full_GEMV"]["accuracy_exact"] == 1.0
    assert res["methods"]["Spherical_Norm_CauchySchwarz_Cert"]["accuracy_exact"] == 1.0
    assert res["methods"]["LowDim_PCA_Residual_Cert"]["accuracy_exact"] == 1.0

    # Direct helper checks: permuted shortlists, excluded lower-ID tie, near-tie, and NaN/Inf fail-closed:
    assert hasattr(x2, "certify_and_select_lowest_id_tie")
    import itertools

    for perm in itertools.permutations([0, 1, 2, 3]):
        sl = np.array(perm[:2], dtype=np.int64)
        pred_sph = x2.certify_and_select_lowest_id_tie(W, b, H[0], sl, method="spherical")
        pred_pca = x2.certify_and_select_lowest_id_tie(W, b, H[0], sl, method="pca", pca_rank=1)
        assert pred_sph["winner_id"] == 0, f"Spherical wrong ID on shortlist {sl}: {pred_sph}"
        assert pred_pca["winner_id"] == 0, f"PCA wrong ID on shortlist {sl}: {pred_pca}"

    # Excluded lower-ID tie: shortlist is [1, 3], ID 0 is excluded and ties ID 1 at 4.0 -> MUST fallback to ID 0:
    out_excl = x2.certify_and_select_lowest_id_tie(W, b, H[0], np.array([1, 3], dtype=np.int64), method="spherical")
    assert out_excl["fell_back_to_dense"] is True and out_excl["winner_id"] == 0

    # Near tie within FP bound (4.0 vs 4.0 - 1e-7): must fallback safely and match exact dense:
    b_near = np.array([3.0, 1e-7, -10.0, -10.0], dtype=np.float32)
    out_near = x2.certify_and_select_lowest_id_tie(W, b_near, H[0], np.array([1, 0], dtype=np.int64), method="spherical")
    assert out_near["fell_back_to_dense"] is True and out_near["winner_id"] == 1

    # Nonfinite input fails closed:
    H_nan = np.array([np.nan, 1.0], dtype=np.float32)
    out_nan = x2.certify_and_select_lowest_id_tie(W, b, H_nan, np.array([0, 1], dtype=np.int64), method="spherical")
    assert out_nan["status"] == "NONFINITE_INPUT_FAIL_CLOSED"


def test_y0_03_x10_rejects_nonclosed_empty_controls_negative_err_and_ast_mismatch() -> None:
    """Y0.03: Reject all 3 audit probes plus AST-vs-callback divergence in X10 checker."""
    from llmopt.weightspace import phase_x10_axiom_answer_checker as x10

    # 1) Nonclosed singleton {0}, F(x)=x+1, G(z)=1 leaves domain on step 1 and disagrees at t=2:
    r_nc = x10.verify_finite_answer_reduction(
        domain_states=[0],
        expected_full_domain=[0],
        transition_fn=lambda x: x + 1,
        observable_fn=lambda x: x,
        encoder_fn=lambda x: x,
        reduced_step_fn=lambda z: 1,
        readout_fn=lambda z: z,
    )
    assert r_nc["status"] == "REJECTED"

    # 2) Empty controls list [] must NOT skip transition checks:
    r_ec = x10.verify_finite_answer_reduction(
        domain_states=[0, 1],
        expected_full_domain=[0, 1],
        transition_fn=lambda x, u: 1 - x,
        observable_fn=lambda x: x,
        encoder_fn=lambda x: x,
        reduced_step_fn=lambda z, u: z,
        readout_fn=lambda z: z,
        controls=[],
    )
    assert r_ec["status"] == "REJECTED"

    # 3) Negative local error -5 must be rejected:
    r_ne = x10.check_approximate_rollout_margin(
        e0=Fraction(0),
        L_bound=Fraction(1),
        eps_step=Fraction(-5),
        horizon=3,
        observable_margin=Fraction(1),
    )
    assert r_ne["status"] == "REJECTED"

    # 4) AST paired with divergent Python callback must be rejected:
    r_mm = x10.verify_finite_answer_reduction(
        domain_states=[0, 1],
        expected_full_domain=[0, 1],
        transition_fn=lambda x: 1 - x,
        observable_fn=lambda x: x,
        encoder_fn=lambda x: x,
        reduced_step_fn=lambda z: z,  # intentionally wrong vs AST `1 - z`
        readout_fn=lambda z: z,
        reduced_ast={"op": "sub", "args": [{"const": 1}, {"var": "z"}]},
    )
    assert r_mm["status"] == "REJECTED"


def test_y0_04_x6_empty_preds_erosion_16384_and_param_n_ast_transfer() -> None:
    """Y0.04: Empty preds score 0 & fail schema; 16,384-state guarded erosion has 0 fails; param-N AST executes at N=23."""
    from llmopt.weightspace import phase_x6_discovery_evaluation_and_ablations as x6_eval

    truth = {
        "t0": {
            "family": "F1",
            "internal_tag": "t0",
            "expected_kind": "ok",
            "has_deceptive_twin": False,
            "test_truth": [{"query_id": "q0", "q_true": 7, "surprise_true": 1}],
        }
    }
    bad_run = {
        "results": [
            {
                "task_id": "t0",
                "status": "DISCOVERED",
                "discovered_kind": "affine_1d",
                "encode_ast": {"op": "sum"},
                "predictions": [],
                "primitive_cost_bits": 8,
                "hypotheses_tried": 1,
                "rejected_hypotheses_count": 0,
                "search_wall_ms": 0.1,
            }
        ]
    }
    sc = x6_eval._score_proposer_run(bad_run, truth)
    assert sc["exact_correct_tasks"] == 0, f"Empty predictions falsely scored {sc['exact_correct_tasks']}"
    assert sc["schema_valid"] is False

    # Check repaired X6 receipt for exhaustive 16,384 length-14 erosion, ge3 label, collision witnesses, param-N AST:
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x6_blind_answer_dynamics_discovery_v1_y0_repaired0.json"
    assert rec_p.is_file(), "Y0.04 requires superseding X6 receipt"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert "clean_room_32task_evaluation" in rec
    assert rec["erosion_n14_exhaustive"]["states_checked"] == 16384
    assert rec["erosion_n14_exhaustive"]["unguarded_failures"] == 1
    assert rec["erosion_n14_exhaustive"]["guarded_failures"] == 0
    assert rec["threshold_task_corrected_label"] == "f8_threshold_ge3_conserved"
    assert rec["program_transfer_emitted_param_n_ast"]["executed_directly_at_N23"] is True
    assert rec["program_transfer_emitted_param_n_ast"]["matched_true_N23"] is True
    # 100% of tasks that emitted a scalar encoder AST (16 exact + 4 false shortcuts = 20; 9 abstained + 3 periodic-window excluded):
    n_scalar_enc = (
        rec["clean_room_32task_evaluation"]["exact_correct_tasks"]
        + rec["clean_room_32task_evaluation"]["false_shortcut_tasks"]
    )
    assert rec["surprise_collision_witness_audit"]["verified_collision_witness_tasks"] == n_scalar_enc == 20


def test_y0_05_and_y0_06_x9_binding_intercept_mutation_horizon_cache_and_cap() -> None:
    """Y0.05 & Y0.06: Reject intercept mutation 27->25, extend cache h=100->10000, enforce cap, mark unknown None."""
    from llmopt.weightspace import phase_x9_whole_computation_optimizer as x9
    from llmopt.weightspace import phase_x_integrated_discovery_verify_optimize as xint

    # Horizon jump 100 -> 10,000 on surprise_state MUST cost strictly more than repeat h=100:
    ev_100 = {
        "input_id": 0, "task_id": "task_a", "family_id": "fam_a", "input_version": 1,
        "query_kind": "answer", "horizon": 100, "direct_ms": 1.2, "cached_hit_ms": 0.08,
        "cached_step_ms": 0.015, "cached_peak_bytes": 100_000, "shortcut_available": False,
        "shortcut_verified": False, "shortcut_D_ms": 10.0, "shortcut_V_ms": 2.0,
        "shortcut_E_ms": 0.1, "shortcut_C_ms": 0.02, "shortcut_A_ms": 0.01,
        "shortcut_peak_bytes": 10_000, "archive_recover_ms": 0.9,
    }
    ev_s_100 = dict(ev_100, query_kind="surprise_state", horizon=100)
    ev_s_10k = dict(ev_100, query_kind="surprise_state", horizon=10_000)
    r100 = x9.simulate_causal_query_stream_policy("Always_Lazy_Cache", [ev_100, ev_s_100], method_costs={})
    r10k = x9.simulate_causal_query_stream_policy("Always_Lazy_Cache", [ev_100, ev_s_10k], method_costs={})
    assert r10k["total_wall_ms"] > r100["total_wall_ms"] + 100.0, "Cache jump 100->10,000 did not charge extension!"

    # Over-cap arm must be excluded from Pareto frontier and selection:
    r_over = x9.WholeComputationCostRecord("over", "across_inputs", C_ms_total=0.1, peak_bytes=600_000)
    assert "over" not in x9.extract_pareto_frontier([r_over], capacity_cap_bytes=256_000)
    assert x9.select_best_feasible_method([r_over], capacity_cap_bytes=256_000) is None

    # Unmeasured memory_mb_s and p95_latency_ms default to None ("UNKNOWN"), not 0.0:
    r_unk = x9.WholeComputationCostRecord("u", "across_inputs", C_ms_total=1.0)
    assert r_unk.memory_mb_s is None and r_unk.p95_latency_ms is None

    # Integrated superseding receipt rejects intercept mutation 27->25 and runs real live ring timing:
    int_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x_integrated_discovery_verify_optimize_v1_y0_repaired0.json"
    assert int_p.is_file()
    int_doc = json.loads(int_p.read_text(encoding="utf-8"))
    assert int_doc["intercept_mutation_27_to_25_check"]["status"] == "REJECTED"
    assert int_doc["workloads"]["W3_deceptive_twin_rejected_by_X10"]["executed_fallback_answers_checked"] > 0
    assert int_doc["workloads"]["W3_deceptive_twin_rejected_by_X10"]["corrupted_answers_emitted"] == 0
    assert "live_cpu_ring_37989_benchmark" in int_doc
    assert hasattr(xint, "verify_one_step_reflection_intercept_mutation")


def test_y0_07_x1_true_precomputed_replay_zero_forecaster_calls() -> None:
    """Y0.07: X1 repaired receipt must use disjoint fit/dev/test, zero forecaster calls in replay, and recovery probe."""
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x1_future_token_prediction_cost_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["disjoint_fit_dev_test_verified"] is True
    assert rec["router_uses_prompt_category_cheat_init"] is False
    assert rec["router_has_abstention_recovery_probe"] is True
    for m_key in ("Qwen2.5-0.5B-Instruct-4bit", "Qwen3-30B-A3B-4bit"):
        m_doc = rec["models"][m_key]
        assert m_doc["free_replay_forecaster_calls_inside_timer"] == 0
        assert "Minimal_Greedy_1Tok" in m_doc["arms_by_k"]["2"]


def test_y0_08_x3_supervised_relabel_no_history_leak_and_real_latent_intervention() -> None:
    """Y0.08: X3 must relabel parity supervised, deny raw history after encode, and perform real latent intervention."""
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x3_continuous_vs_discrete_scratch_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["parity_head_epistemic_label"] == "supervised_auxiliary_parity_acc"
    assert rec["post_encoding_raw_history_denied"] is True
    assert rec["latent_intervention_verified"]["real_latent_delta_l2"] > 0.0
    assert rec["latent_intervention_verified"]["sham_output_delta_l2"] == 0.0
    assert rec["direct_solver_matched_horizon_batch_and_examples"] is True


def test_y0_09_x4_all_seeds_exported_reloaded_true_fp16_and_fused_int4() -> None:
    """Y0.09: X4 repaired receipt must relabel estimates, pair embeddings, export/reload all 3 seeds, and use fused INT4."""
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["historical_990720_and_8p94x_relabelled_as_estimates"] is True
    assert rec["paley24_shared_phase_count_corrected_to_1_per_proj"] is True
    assert len(rec["internal_holdout_manifest_24docs"]) == 24
    for arm_name, arm_doc in rec["repaired_60step_paired_arms"].items():
        assert len(arm_doc["seeds"]) == 3, f"Missing seeds for {arm_name}"
        for sr in arm_doc["seeds"]:
            assert sr["fresh_process_reloaded"] is True
            assert sr["on_disk_packed_bytes"] > 0
            assert sr["timed_file_sha256"] is not None
            assert np.isfinite(sr["reloaded_loss_nats"]), f"NaN/Inf loss in {arm_name} seed {sr['seed']}"
            assert sr["reloaded_abs_diff_nats"] <= 1e-3, f"Reload drift too large in {arm_name}: {sr['reloaded_abs_diff_nats']}"
    assert rec["fused_int4g64_uses_quantized_matmul"] is True
    assert rec["dense_fp16_uses_float16_matmul"] is True


def test_y0_10_x5_aligned_brier_and_consistent_cost_fixture() -> None:
    """Y0.10: Reproduce aligned Brier 0.209018, 0.61-consistent cost 57.75, and 34.92 per-event hindsight optimum."""
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x5_surprise_option_preservation_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    fix = rec["original_constant_cost_reconciliation"]
    assert fix["aligned_brier"] == pytest.approx(0.209018, abs=1e-5)
    assert fix["policy_cost_using_0p61"] == pytest.approx(57.75, abs=1e-2)
    assert fix["per_event_hindsight_optimum"] == pytest.approx(34.92, abs=1e-2)
    assert rec["physical_storage_benchmark"]["measured_real_io"] is True


def test_y0_11_x7_explicit_midpoint_fixed_t_and_defect() -> None:
    """Y0.11: Relabel FD-RK2 (a=0.02/T), add explicit midpoint (7/7), fix T=0.20 across 16^3/32^3/64^3, score defect."""
    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x7_fluids_matched_accuracy_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["two_call_formula_label"] == "full_state_fd_rk2_stage_a_0p02_over_T"
    assert rec["explicit_midpoint_original_7_gates_passed"] == 7
    for cname in ("in_basis_n16_nu0p02_k111", "refinement_n32_nu0p02_k111", "refinement_n64_nu0p02_k111"):
        assert rec["fixed_T_cases"][cname]["T"] == pytest.approx(0.20)
        assert "trajectory_derivative_defect" in rec["fixed_T_cases"][cname]["methods"]["Explicit_Midpoint_RK2"]


def test_y0_12_x8_interval_prec_restored_retries_and_reciprocal_escape() -> None:
    """Y0.12: mp.iv.prec must match bits & restore on exception; retries > 0; 0 in w is UNKNOWN not escape."""
    from llmopt.weightspace import phase_x8_measurement_and_representation_switching as x8

    assert hasattr(x8, "work_interval_prec")
    orig_mp, orig_iv = mp.mp.prec, mp.iv.prec
    with pytest.raises(RuntimeError):
        with x8.work_interval_prec(256) as precs:
            assert precs == (256, 256)
            assert mp.mp.prec == 256 and mp.iv.prec == 256
            raise RuntimeError("boom")
    assert mp.mp.prec == orig_mp and mp.iv.prec == orig_iv

    # Reciprocal enclosure straddling 0 (`w in [-0.2, 0.8]`) includes finite |w|>=0.5 -> MUST be UNKNOWN, NOT PROVED_ESCAPE!
    assert hasattr(x8, "classify_reciprocal_w_escape")
    assert x8.classify_reciprocal_w_escape(mp.iv.mpf(["-0.2", "0.8"])) == "UNKNOWN"
    assert x8.classify_reciprocal_w_escape(mp.iv.mpf(["-0.4", "0.4"])) == "PROVED_ESCAPE"
    assert x8.classify_reciprocal_w_escape(mp.iv.mpf(["0.6", "0.9"])) == "FINITE_OR_NON_ESCAPING"

    rec_p = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x8_measurement_and_representation_switching_v1_y0_repaired0.json"
    assert rec_p.is_file()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["adaptive_narrow_boundary_fixture"]["retries"] > 0
    assert rec["adaptive_narrow_boundary_fixture"]["narrower_enclosure_verified"] is True
    assert rec["chart_switch_preserves_step_count"] is True
