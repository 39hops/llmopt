"""Regression tests for Phase AB11 & AB13 (`phase_ab11_ab13_trained_models_and_joint_challenge.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
AB1113_RECEIPT = (
    REPO_ROOT / "logs" / "research_2026_12_22ab" / "phase_ab11_ab13_trained_models_and_joint_challenge0.json"
)


def test_qserve_untouched_on_phase_ab() -> None:
    diff = subprocess.check_output(
        ["git", "diff", "59a16593c18d84fd36e9ea5b8573d13c7faca42f", "--", "llmopt/lab/qserve.py"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    assert diff.strip() == ""


def test_ab11_and_ab13_receipt_verdicts() -> None:
    assert AB1113_RECEIPT.exists(), "Run phase_ab11_ab13_trained_models_and_joint_challenge.py first"
    doc = json.loads(AB1113_RECEIPT.read_text(encoding="utf-8"))
    assert doc["all_ab11_ab13_gates_pass"] is True

    # AB11: shadow restoration + Qwen Koopman wall loss + exact token-identical verified continuations
    sh = doc["ab11_shadow_and_small_decoder_tap"]["shadow_m07_intervention_restoration"]
    assert sh["original_sha256_preserved"] is True
    assert sh["state_restored_bit_exact_after_step32_probe"] is True

    qw = doc["ab11_live_qwen25_05b_verification_and_speed"]
    if qw["available"]:
        assert qw["koopman_wall_time_loss_reproduced"] is True
        assert qw["all_verified_arms_token_identical_to_greedy"] is True
        assert qw["all_post_rollback_kv_caches_consistent"] is True

    # AB13: strictly causal suffix invariance + 0 false accepts on frozen controller + net saving vs direct
    ab13 = doc["ab13_unseen_causal_joint_challenge"]
    assert ab13["all_suffix_invariance_green"] is True
    arms = ab13["arms"]
    assert arms["5_frozen_causal_adaptive_controller"]["false_accepts"] == 0
    assert arms["5_frozen_causal_adaptive_controller"]["abstentions_and_refused_probes"] >= 2
    assert (
        arms["5_frozen_causal_adaptive_controller"]["total_cost_including_all_setup"]
        < arms["1_full_state_direct"]["total_cost_including_all_setup"]
    )
    assert arms["6_FUTURE_AWARE_ORACLE"]["is_future_aware_oracle"] is True
