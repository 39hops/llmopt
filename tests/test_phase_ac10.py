"""Tests for Phase AC10 Haar requalification and structured Apple Metal LMs."""

from __future__ import annotations

import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac10_structured_metal_lms_and_haar0.json"


def test_ac10_haar_requal_and_metal_receipt() -> None:
    assert RECEIPT_PATH.exists(), "Run phase_ac10_structured_metal_lms_and_haar.py first"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    hq = r["haar_synthesis_requalification"]
    assert hq["historical_withdrawn_aliased_figure_us"]["status"] == "WITHDRAWN_IN_PLACE_BUFFER_ALIASING_DEFECT"
    assert hq["all_adversarial_overlaps_rejected"] is True
    assert hq["basis_256_max_orientation_err"] < 1e-6
    assert hq["synthesis_vs_analysis_asymmetry_max"] > 0.5
    assert hq["batch64_vs_batch1_max_diff"] == 0.0
    assert hq["exported_safetensors_roundtrip_max_diff"] < 1e-5

    assert r["hardware"]["nvidia_extrapolation_claimed"] is False
    for section in (
        "trained_metal_width_ladder_128_256_768",
        "bypass_phase_diagonal_residual_isolation_d256",
        "high_width_scaling_1024_2048",
    ):
        for row in r[section]:
            assert math.isfinite(row["heldout_nll_nats"]), f"Non-finite NLL in {section}: {row}"
    widths = {row["width_d"] for row in r["trained_metal_width_ladder_128_256_768"]}
    assert widths == {128, 256, 768}
    big_widths = {row["width_d"] for row in r["high_width_scaling_1024_2048"]}
    assert big_widths == {1024, 2048}

    fin = r["finalist_5process_d768_paired_timings"]["summary"]
    assert len(fin) == 7
    assert all(item["n_processes"] == 5 and len(item["individual_warm_ms_per_tok"]) == 5 for item in fin)
