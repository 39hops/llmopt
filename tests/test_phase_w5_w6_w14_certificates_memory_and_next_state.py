"""Unit and receipt-verification tests for Phase W5, W6, and W14."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from llmopt.weightspace.phase_w5_w6_w14_certificates_memory_and_next_state import (
    CertifiedClusterVocabIndex,
    clopper_pearson_upper_risk_95,
    fp32_gamma,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w5_cluster_certificate_soundness_and_mutations() -> None:
    rng = np.random.default_rng(20261220)
    W = rng.standard_normal((256, 32)).astype(np.float32)
    b = (0.1 * rng.standard_normal(256)).astype(np.float32)
    idx = CertifiedClusterVocabIndex(W, b, n_clusters=16, seed=7)
    cov = idx.verify_covering_invariant()
    assert cov["partition_exact_cover"] is True
    assert cov["radii_valid"] is True

    h = rng.standard_normal(32).astype(np.float32)
    true_w = int(np.argmax(W @ h + b))
    r0 = idx.certified_argmax(h, delta=0.0)
    assert r0["certified"] is True
    assert r0["winner_id"] == true_w

    # Repeated row must abstain for positive delta:
    W_rep = W.copy()
    b_rep = b.copy()
    W_rep[5] = W_rep[0].copy()
    b_rep[5] = b_rep[0]
    idx_rep = CertifiedClusterVocabIndex(W_rep, b_rep, n_clusters=16, seed=8)
    h_tie = W_rep[0] * 10.0
    assert idx_rep.certified_argmax(h_tie, delta=0.0)["winner_id"] == 0
    assert idx_rep.certified_argmax(h_tie, delta=1e-3)["certified"] is False


def test_clopper_pearson_and_w5_w6_w14_receipt_if_present() -> None:
    assert fp32_gamma(64) > 0.0
    u0 = clopper_pearson_upper_risk_95(0, 50, alpha=0.05)
    u5 = clopper_pearson_upper_risk_95(5, 50, alpha=0.05)
    assert 0.05 < u0 < 0.065
    assert u5 > u0

    receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w5_w6_w14_certificates_memory_and_next_state0.json"
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
        assert doc["qserve_untouched"] is True
