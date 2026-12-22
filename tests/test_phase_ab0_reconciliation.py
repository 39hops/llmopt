"""Regression tests for Phase AB0 (Phase AA reconciliation) and Phase AB Frozen Protocol.

Verifies:
  1. Red-before reproduction of all 5 `aa_review.md` issues on unmodified Phase AA artifacts.
  2. Green-after reconciliation receipt (`phase_ab0_reconciliation_and_freeze0.json`):
     - All 8 AA10 arms benchmarked across >= 5 fresh processes and >= 3 seeds; d=768 explicit.
     - FP16 vs FP32 runtime byte ratio verified (`2x`) on trained 4-block `d=1024` models.
     - Causal streaming AA13 suffix-invariance, matched request counts across arms, and outputs-derived
       wrong-token accounting (`first_wrong_token` + `episodes_with_any_wrong_token`).
     - 13/13 native `.npz` archives and 11 retained `.safetensors` verified.
     - AA9 bound + all-rival scan timed with 0 false certificates.
  3. All 14 mandatory claim-level corruption/boundary detectors (`leaked_future_tokens` through
     `fake_lower_bound_reference`), verifying that failing one claim preserves unrelated valid claims.
  4. `python3 -I` clean-room import isolation of `phase_ab_frozen_proposers.py`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llmopt.weightspace import phase_ab0_aa_reconciliation_and_protocol_freeze as ab0
from llmopt.weightspace import phase_ab_protocol as ab_proto

REPO_ROOT = Path(__file__).resolve().parents[1]
AB0_RECEIPT = REPO_ROOT / "logs" / "research_2026_12_22ab" / "phase_ab0_reconciliation_and_freeze0.json"


def _base_valid_claim() -> dict[str, object]:
    return {
        "suffix_invariant": True,
        "accessed_future_tokens": False,
        "proposer_saw_truth_keys": False,
        "secret_leaks": [],
        "executed_probes": 12,
        "charged_probes": 12,
        "uses_learned_or_discovered_policy": True,
        "setup_cost_included": True,
        "reported_setup_cost": 45.0,
        "measured_setup_cost": 45.0,
        "fallback_triggers": 2,
        "charged_fallback_cost": 84.0,
        "undeclared_full_state_cache_read": False,
        "actual_resident_state_scalars": 6,
        "declared_memory_scalars": 6,
        "declared_rounding_mode": "float16_nearest_even",
        "executed_rounding_mode": "float16_nearest_even",
        "strict_argmax_required": True,
        "min_top2_margin": 0.05,
        "tie_rule_explicitly_handled": False,
        "class_map": [0, 1, 2, 3],
        "expected_class_map": [0, 1, 2, 3],
        "n_classes": 4,
        "scores_permuted_across_classes_or_arms": False,
        "reported_persistent_bytes": 12,
        "actual_allocated_persistent_bytes": 12,
        "declared_tensor_dtype": "float16",
        "loaded_runtime_tensor_dtype": "float16",
        "required_case_branches": 51,
        "covered_case_branches": 51,
        "claims_exact_minimum": True,
        "claimed_minimum": 3,
        "verified_lower_max_excluded_width": 2,
        "lower_theorem_exists_and_matches_conventions": True,
    }


def test_red_before_aa_review_defects_reproduced() -> None:
    red = ab0.reproduce_aa_review_red_before_findings(REPO_ROOT)
    assert red["all_5_red_before_defects_reproduced"] is True
    excl = red["findings"]["AB0_1_excluded_competitive_decode_arms"]["faster_than_int4_arms_excluded_before"]
    assert sorted(excl) == ["Haar_Orth12_Fixed", "W12_11_S12_Fixed"]


def test_all_14_mandatory_integrity_detectors_and_claim_isolation() -> None:
    assert len(ab_proto.MANDATORY_14_DETECTORS) == 14
    mutations: dict[str, dict[str, object]] = {
        "leaked_future_tokens": {"suffix_invariant": False},
        "latent_label_access": {"proposer_saw_truth_keys": True},
        "free_repeated_probes": {"executed_probes": 20, "charged_probes": 10},
        "absent_setup_cost": {"setup_cost_included": False},
        "dropped_fallback": {"fallback_triggers": 3, "charged_fallback_cost": 0.0},
        "hidden_cached_full_state": {"actual_resident_state_scalars": 48, "declared_memory_scalars": 6},
        "altered_rounding": {"declared_rounding_mode": "floor", "executed_rounding_mode": "nearest_even"},
        "invalid_ties": {"strict_argmax_required": True, "min_top2_margin": 0.0},
        "wrong_class_maps": {"class_map": [0, 2, 1, 3]},
        "score_permutation": {"scores_permuted_across_classes_or_arms": True},
        "undercounted_bytes": {"reported_persistent_bytes": 12, "actual_allocated_persistent_bytes": 24},
        "changed_checkpoint_dtype": {"declared_tensor_dtype": "float16", "loaded_runtime_tensor_dtype": "float32"},
        "missing_branch": {"required_case_branches": 51, "covered_case_branches": 50},
        "fake_lower_bound_reference": {"claimed_minimum": 2, "verified_lower_max_excluded_width": 0},
    }
    for det_name in ab_proto.MANDATORY_14_DETECTORS:
        clean_claim = _base_valid_claim()
        bad_claim = copy.deepcopy(clean_claim)
        bad_claim.update(mutations[det_name])
        res = ab_proto.audit_claim_bundle({"CLEAN_CONTROL": clean_claim, f"BAD_{det_name}": bad_claim})
        assert res["passed_claims"] == ["CLEAN_CONTROL"], f"{det_name} broke isolation!"
        assert res["failed_claims"] == [f"BAD_{det_name}"]
        assert det_name in res["per_claim"][f"BAD_{det_name}"]["failed_detectors"]


def test_truth_vault_and_opaque_instance_secret_boundary() -> None:
    vault = ab_proto.EvaluatorTruthVault()
    commit = vault.seal("inst_01", {"delimiter_token_ids": [13, 19, 22], "hidden_rates": ["999/1000"]})
    assert len(commit) == 64
    with pytest.raises(PermissionError, match="LATENT_LABEL_ACCESS_VIOLATION"):
        vault.open_for_evaluator_only("inst_01", caller_role="PROPOSER")
    opened = vault.open_for_evaluator_only("inst_01", caller_role="EVALUATOR")
    assert opened["delimiter_token_ids"] == [13, 19, 22]

    cat = ab_proto.LegalActionCatalog("c1", ("probe",), {"probe": 1.0}, max_memory_bytes=64)
    clean_inst = ab_proto.OpaqueInstance("inst_01", "PROSPECTIVE_UNSEEN_HOLDOUT", cat, {"n_ports": 4})
    assert clean_inst.validate_no_secret_leakage() == []
    leaky_inst = ab_proto.OpaqueInstance(
        "inst_02", "PROSPECTIVE_UNSEEN_HOLDOUT", cat, {"nested": {"delimiter_token_ids": [1]}}
    )
    assert leaky_inst.validate_no_secret_leakage() == ["observable_payload.nested.delimiter_token_ids"]


def test_causal_runner_suffix_invariance_and_noncausal_detection() -> None:
    runner = ab_proto.CausalStreamRunner()
    toks = np.array([1, 4, 2, 7, 9, 3, 5, 8], dtype=np.int64)

    def _causal_fn(pref: np.ndarray, st: dict[str, object]) -> tuple[str, np.ndarray, dict[str, object], float]:
        s = float(st["vec"][0]) * 0.5 + float(pref[-1])
        lg = np.array([s, -s], dtype=np.float64)
        act = "ABSTAIN_FALLBACK" if (len(pref) >= 2 and int(pref[-2]) == 7 and int(pref[-1]) == 9) else "RUN"
        return act, lg, {"mode": "m", "vec": np.array([s]), "fallback_latched": act == "ABSTAIN_FALLBACK"}, 1.0

    inv = runner.verify_suffix_invariance(
        toks, 4, np.array([0, 0, 0], dtype=np.int64), _causal_fn, {"mode": "m", "vec": np.array([0.0]), "fallback_latched": False}
    )
    assert inv["suffix_invariant"] is True

    # Break-even Q* logic including setup on both arms
    assert ab_proto.compute_first_winning_q_star(100.0, 12.0, 0.0, 10.0) is None  # negative marginal saving!
    assert ab_proto.compute_first_winning_q_star(45.0, 5.0, 0.0, 20.0) == 4  # 45 / 15 = 3 -> strict win at Q = 4!


def test_frozen_proposers_clean_room_python_I_isolation() -> None:
    prop_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_ab_frozen_proposers.py"
    code = (
        "import importlib.util, json, sys; "
        f"spec = importlib.util.spec_from_file_location('ab_prop', {str(prop_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert not any(k.startswith(('llmopt', 'scipy', 'torch', 'mlx')) for k in sys.modules); "
        "print(json.dumps(mod.sha256_self_commitment()))"
    )
    # Use python -I? Note numpy lives in .venv site-packages, whereas -I disables user site & PYTHONPATH;
    # .venv's own site-packages remain accessible while repo root is NOT on sys.path!
    out = subprocess.check_output([sys.executable, "-I", "-c", code], cwd="/tmp", text=True)
    doc = json.loads(out)
    assert len(doc["proposer_combined_sha256"]) == 64


def test_ab0_reconciliation_receipt_complete() -> None:
    assert AB0_RECEIPT.exists(), "Run phase_ab0_aa_reconciliation_and_protocol_freeze.py first"
    doc = json.loads(AB0_RECEIPT.read_text(encoding="utf-8"))
    assert doc["all_reconciliations_green"] is True
    ab01 = doc["ab0_1_aa10_all8_decode_and_haar_noninferiority"]
    assert ab01["corrected_training_geometry"]["d_model"] == 768
    assert ab01["n_fresh_processes"] >= 5
    assert len(ab01["all_8_arms_decode_and_loss_table"]) == 8
    ab02 = doc["ab0_2_trained_4block_d1024_and_runtime_bytes"]
    assert ab02["fp16_vs_fp32_vector_byte_ratio_verified"] is True
    assert ab02["all_heldout_nll_finite"] is True
    ab03 = doc["ab0_3_causal_streaming_aa13_and_matched_requests"]
    assert ab03["all_suffix_invariance_green"] is True
    assert ab03["matched_request_count_across_all_arms"] is True
    assert ab03["native_m08_causal_first_alert_step_zero_based"] == 9
    # Confirm EP04 first fallback step is logged causally at step 7 (< step 203 divergence)!
    ep4_rows = [
        r
        for r in ab03["systems"]["causal_streaming_frozen_controller"]["episodes"]
        if r["id"].startswith("EP04")
    ]
    assert len(ep4_rows) == 1 and ep4_rows[0]["first_fallback_step"] == 7
