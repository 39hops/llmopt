"""Tests for Phase AC6 & AC7 training dynamics, leakage-free splits, and minimum arithmetic."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_ac6_ac7_training_margins_and_arithmetic import (
    make_leakage_free_modadd_splits,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac6_ac7_training_margins_and_arithmetic0.json"


def test_leakage_free_modadd_split_blocks_symmetric_pairs() -> None:
    for n in (17, 31):
        sp = make_leakage_free_modadd_splits(n, seed=123)
        tr_set = set(sp["train"])
        dv_set = set(sp["dev"])
        te_set = set(sp["test"])
        for a, b in dv_set | te_set:
            assert (b, a) not in tr_set, f"Symmetry leakage ({b}, {a}) leaked into train!"
        assert sp["train_operand_a_coverage"] == 1.0
        assert sp["train_operand_b_coverage"] == 1.0
        assert sp["train_residue_coverage"] == 1.0


def test_ac6_ac7_receipt_integrity() -> None:
    assert RECEIPT_PATH.exists(), "Run phase_ac6_ac7_training_margins_and_arithmetic.py first"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    # AC6: width=2 never achieves 100% strict no-skip accuracy for n >= 5
    for row in r["ac6_training_dynamics"]["width_modulus_sweep"]:
        if row["width"] == 2 and not row["skips"]:
            assert row["strict_100pct_seed_count"] == 0
    # AC6: d=16 perturbed_witness & fresh_random achieve 10/10 strict success at n=11 (all 16 units active),
    # whereas narrow d=3 escapes the razor-thin 1/n^2 analytical ridge under standard cross-entropy Adam
    init_rows = r["ac6_training_dynamics"]["initialization_10seed_study"]
    d16_n11_active = [
        x for x in init_rows if x["n"] == 11 and x["width"] == 16 and x["init_mode"] in ("perturbed_witness", "fresh_random")
    ]
    assert len(d16_n11_active) == 2
    assert all(x["strict_100pct_seed_count"] == 10 and x["mean_active_units"] == 16.0 for x in d16_n11_active)
    d3_rows = [x for x in init_rows if x["width"] == 3]
    assert all(x["seed_failure_rate"] > 0.0 for x in d3_rows)

    # AC7: Certified bit-widths & zero false certifications in selective interval widening
    ranges = {row["n"]: row for row in r["ac7_minimum_arithmetic"]["certified_integer_ranges"]}
    assert ranges[3]["relu3_affine"]["smallest_certified_word"] == "int8"
    assert ranges[17]["relu3_affine"]["smallest_certified_word"] == "int16"
    assert ranges[61]["relu3_affine"]["smallest_certified_word"] == "int32"

    for sw in r["ac7_minimum_arithmetic"]["selective_interval_widening"]:
        assert sw["false_certifications"] == 0
        assert sw["selective_widening_agreement_with_fp64"] == 1.0
        assert sw["counted_setup_casts"] > 0
        assert sw["counted_runtime_casts"] > 0
        assert sw["counted_guard_comparisons"] == sw["queries"] * sw["n"]
