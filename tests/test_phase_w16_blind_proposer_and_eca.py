"""Unit tests for Phase W16b standalone clean-process blind structure proposer and W16 receipt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmopt.weightspace.phase_w16_blind_structure_proposer import (
    compress_sorted_rle,
    group_cyclic_runs,
    run_blind_proposer_on_anonymous_tasks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w16b_generic_cyclic_grouping_and_strict_allowlist() -> None:
    is_u, runs = group_cyclic_runs((1, 1, 0, 1, 0, 0, 1), target_bit=1)
    assert is_u is False
    assert runs == (1, 3)  # wrap-around `1` at end + `1, 1` at start merges into length-3 segment!
    assert compress_sorted_rle((2, 2, 5, 7, 7, 7)) == ((2, 2), (5, 1), (7, 3))

    # Reject any non-allowlisted hint key (such as `rule_id` or `expected_law`):
    with pytest.raises(ValueError, match="allowlist"):
        run_blind_proposer_on_anonymous_tasks({
            "protocol_version": 1,
            "tasks": [
                {
                    "task_uid": "illegal_hint_test",
                    "rule_id": 999,
                    "neighborhood_arity": 3,
                    "truth_table_bits": [0] * 8,
                    "observable_kind": "popcount_ones",
                    "min_query_horizon_h": 0,
                    "train_max_len": 5,
                }
            ],
        })

    receipt = (
        REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w16_eca_replication_blind_structures_and_rule136_0.json"
    )
    if receipt.exists():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
