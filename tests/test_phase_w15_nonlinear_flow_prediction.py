"""Unit and receipt-verification tests for Phase W15 (`Nonlinear 3D Flow Prediction`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_w15_nonlinear_flow_prediction import (
    verify_v7_fake_90deg_rotating_control_independent,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w15_v7_fake_control_curl_rejection_and_receipt() -> None:
    ctrl = verify_v7_fake_90deg_rotating_control_independent()
    assert ctrl["recurrence_90deg_max_err"] < 1e-12
    assert ctrl["divergence_fd_at_0p37"] < 1e-9
    assert abs(ctrl["analytic_pressure_free_curl_z"] - 123.43883217) < 1e-6
    assert ctrl["rejected_as_unforced_pde_solution"] is True

    receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w15_nonlinear_flow_prediction0.json"
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
