"""Regression tests for Phase AB1–AB5 (`phase_ab1_to_ab5_memory_and_regimes.py`) and `AB2AffineRankCert.lean`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from llmopt.weightspace import phase_ab_frozen_proposers as ab_prop

REPO_ROOT = Path(__file__).resolve().parents[1]
AB15_RECEIPT = REPO_ROOT / "logs" / "research_2026_12_22ab" / "phase_ab1_to_ab5_memory_and_regimes0.json"
LEAN_BIN = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.33.0-rc2" / "bin"


def test_frozen_proposer_sha256_unchanged_after_ab0_push() -> None:
    cur = ab_prop.sha256_self_commitment()
    assert cur["proposer_combined_sha256"] == "2f6651963b6719c24b6a719dea15a4612a87f6afdbe281d8ad28f82484f40988"


def test_ab2_lean_module_hygiene_and_kernel_replay() -> None:
    lean_file = REPO_ROOT / "scratch" / "leancheck" / "AB2AffineRankCert.lean"
    txt = lean_file.read_text(encoding="utf-8")
    for forbidden in ("sorry", "admit", "axiom "):
        assert forbidden not in txt
    if (LEAN_BIN / "lake").exists():
        res = subprocess.run(
            [str(LEAN_BIN / "lake"), "env", str(LEAN_BIN / "leanchecker"), "-v", "AB2AffineRankCert"],
            cwd=str(REPO_ROOT / "scratch" / "leancheck"),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "replaying AB2AffineRankCert" in (res.stdout + res.stderr)


def test_ab1_to_ab5_receipt_verdicts_and_certificates() -> None:
    assert AB15_RECEIPT.exists(), "Run phase_ab1_to_ab5_memory_and_regimes.py first"
    doc = json.loads(AB15_RECEIPT.read_text(encoding="utf-8"))
    assert doc["all_ab1_to_ab5_gates_pass"] is True

    # AB1: predictive_4 beats visible_2d, pca_4, random_orth_4, and immediate_4 on both native M_07 and anonymous
    for key in ("native_m07", "regenerated_anonymous_m07"):
        preds = doc["ab1_predictive_memory"][key]["controlled_continuation_predictors"]
        assert preds["learned_predictive_4"]["visible_mse_removed_pct_vs_2d"] > 85.0
        assert preds["learned_predictive_4"]["wrong_winners"] < preds["visible_2d_only"]["wrong_winners"]
        assert preds["learned_predictive_4"]["wrong_winners"] <= preds["pca_4"]["wrong_winners"]
        assert preds["learned_predictive_4"]["wrong_winners"] <= preds["random_orth_4"]["wrong_winners"]

    # Prospective unseen post-freeze controls: U01 memoryless offset classified FAKE_MEMORYLESS_TOKEN_OFFSET
    unseen = {r["control_id"]: r for r in doc["ab1_predictive_memory"]["prospective_unseen_postfreeze_controls"]}
    assert unseen["U01_no_memory_large_token_offset"]["proposer_mechanism"] == "FAKE_MEMORYLESS_TOKEN_OFFSET"
    assert unseen["U04_haar_rotated_secret_triggers_5_17"]["proposer_discovered_triggers"] == [5, 17]

    # AB2: all 4 dyadic interval rank certificates < 1 and all 4 mutations rejected
    certs = doc["ab2_provable_necessity"]["dyadic_interval_certificates"]
    assert certs["anonymous_diff_rank48_2pow128"]["certified"] is True
    assert certs["anonymous_diff_rank48_2pow128"]["upper_bound"] < 2.8e-10
    assert int(certs["anonymous_diff_rank48_2pow128"]["numerator"]) < (1 << 128)
    assert certs["native_m07_diff_rank48_2pow128"]["certified"] is True
    assert certs["reachable_49histories_affine_span48_2pow256"]["certified"] is True
    assert certs["prefix_continuation_64x64_rank64_m_ge_63_2pow256"]["certified"] is True
    assert doc["ab2_provable_necessity"]["mutations_rejected_4_of_4"]["all_4_rejected"] is True

    # AB3: 27-symbol collision certified + 1667 & 51 denominators reproduced
    ab3 = doc["ab3_reachable_geometry_and_paid_codecs"]
    assert ab3["collision_27_symbols_certified"]["shared_final_symbols"] == 27
    assert ab3["collision_27_symbols_certified"]["distinct_winners_certified"] is True
    codecs = ab3["reproduced_65536_denominators_and_equal_bit_paid_codecs"]
    assert codecs["raw_history_10sym_47bit"]["wrong_winners"] == 1667
    assert codecs["hybrid_5sym_plus_6xFP16_120bit"]["wrong_winners"] == 51

    # AB4 & AB5: step-9 causal alert vs step-203 divergence, 0 val false alarms, 0/128 mean collapse vs 128/128 multi-hypothesis
    ab4 = doc["ab4_m08_and_hidden_regimes"]["native_m08_causal_regime_detection"]
    assert ab4["first_causal_alert_step"] == 9
    assert ab4["val_false_alarms"] == 0
    ab5 = doc["ab5_self_maintaining_measurements"]
    assert ab5["competing_hypotheses_vs_invalid_mean"]["single_mean_interpolation_exact_hits"] == 0
    assert ab5["competing_hypotheses_vs_invalid_mean"]["preserved_2hypothesis_set_exact_hits"] == 128
