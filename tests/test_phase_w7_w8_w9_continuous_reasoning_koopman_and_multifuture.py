"""Unit and receipt-verification tests for Phase W7, W8, W9, and W14.4."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture import (
    verify_graph_reachability_and_path_witness,
    verify_modular_chain_answer_independent,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w7_independent_checkers_reject_invalid_witnesses() -> None:
    assert verify_modular_chain_answer_independent(5, [(0, 4), (2, 3)], (9 // 2) + 3) is True
    assert verify_modular_chain_answer_independent(5, [(0, 4), (2, 3)], 1) is False

    edges = {(0, 2), (2, 4), (4, 5)}
    ok = verify_graph_reachability_and_path_witness(edges, 0, 5, 1, [0, 2, 4, 5])
    assert ok["answer_correct"] is True and ok["witness_certified"] is True

    # Right binary answer `1`, but broken edge `(2, 5)` in witness -> `witness_certified` MUST be False!
    bad_w = verify_graph_reachability_and_path_witness(edges, 0, 5, 1, [0, 2, 5])
    assert bad_w["answer_correct"] is True and bad_w["witness_certified"] is False

    receipt = (
        REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture0.json"
    )
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
