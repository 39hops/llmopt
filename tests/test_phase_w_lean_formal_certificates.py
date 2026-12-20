"""Unit and receipt-verification tests for Phase W Lean 4 Formal Certificates (`PW_CERT_1..PW_CERT_8`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_w_lean_formal_certificates import emit_lean_phase_w_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase_w_lean_suite_emission_and_receipt() -> None:
    lean_src, specs = emit_lean_phase_w_suite()
    assert len(specs) == 8
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert [sp.cert_id for sp in specs] == [f"PW_CERT_{i}" for i in range(1, 9)]

    receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w_lean_formal_certificates0.json"
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["new_phase_w_theorems_count"] == 8
        assert doc["new_phase_w_zero_sorry"] is True
        assert doc["new_phase_w_zero_native_decide"] is True
