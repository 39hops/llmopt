"""Unit and receipt-verification tests for Phase W4 (`Live Qwen Computational Skipping`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_w4_live_qwen_koopman_skipping import (
    W4_PROMPT_SUITES,
    _build_context_features,
)
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w4_prompt_split_disjointness_and_context_features() -> None:
    tr = {p for pl in W4_PROMPT_SUITES["train"].values() for p in pl}
    dv = {p for pl in W4_PROMPT_SUITES["dev"].values() for p in pl}
    te = {p for pl in W4_PROMPT_SUITES["test"].values() for p in pl}
    assert len(tr & dv) == 0 and len(tr & te) == 0 and len(dv & te) == 0

    seq = np.arange(5 * 8, dtype=np.float32).reshape(5, 8)
    f1 = _build_context_features(seq, 3, include_prefix_summary=False)
    f3 = _build_context_features(seq, 3, include_prefix_summary=True)
    assert f1.shape == (8,)
    assert f3.shape == (24,)
    # Verify zero future leakage from position 4 when computing features at position 3:
    seq_mut = seq.copy()
    seq_mut[4, :] = 99999.0
    assert np.allclose(f3, _build_context_features(seq_mut, 3, include_prefix_summary=True))

    w4_receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w4_live_qwen_koopman_skipping0.json"
    if w4_receipt.exists():
        doc = json.loads(w4_receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
        assert doc["qserve_untouched"] is True
