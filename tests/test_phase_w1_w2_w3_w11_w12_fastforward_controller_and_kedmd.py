"""Unit and receipt-verification tests for Phase W1, W2, W3, W11, and W12."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from llmopt.weightspace.phase_w1_w2_w3_w11_w12_fastforward_controller_and_kedmd import (
    _explicit_inhomogeneous_poly_features_small,
    geometric_error_bound,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w1_error_bound_and_w11_gram_identity() -> None:
    assert abs(geometric_error_bound(0.1, 0.01, 1.0, 10) - 0.2) < 1e-12
    assert geometric_error_bound(0.1, 0.01, 0.5, 5) < 0.1 + 0.02

    rng = np.random.default_rng(11)
    X = rng.normal(size=(8, 3))
    Phi3 = _explicit_inhomogeneous_poly_features_small(X, 3)
    assert np.allclose(Phi3 @ Phi3.T, (X @ X.T + 1.0) ** 3)
    assert math.comb(1000 + 3, 3) == 167_668_501

    receipt = (
        REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w1_w2_w3_w11_w12_fastforward_controller_and_kedmd0.json"
    )
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
