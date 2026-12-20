#!/usr/bin/env python3
"""CLI driver for Phase W7, W8, W9, and W14.4 (`Continuous Latent Reasoning, Koopman Answer Evolution & Multiple Futures`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture import (
    run_phase_w7_w8_w9_study,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture0.json",
    )
    args = ap.parse_args()
    res = run_phase_w7_w8_w9_study(args.out)
    summary = {
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
        "verdicts": res["verdicts"],
        "w7_vq_comparison": res["w7_continuous_latent_reasoning"]["honest_continuity_vs_vector_quantization"],
        "w8_h16_witness": res["w8_and_w14_4_koopman_linear_answer_evolution"][
            "certified_answer_with_high_full_state_error_witness"
        ],
        "w14_4_w2_skip": res["w8_and_w14_4_koopman_linear_answer_evolution"][
            "w14_4_w2_hysteresis_skip_vs_full_rollout"
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
