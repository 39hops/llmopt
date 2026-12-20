#!/usr/bin/env python3
"""CLI driver for Phase W1, W2, W3, W11, and W12 (`Fast-Forwarding, Controller, Discovery, Implicit Kernels & kEDMD`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w1_w2_w3_w11_w12_fastforward_controller_and_kedmd import (
    run_phase_w1_w2_w3_w11_w12_study,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w1_w2_w3_w11_w12_fastforward_controller_and_kedmd0.json",
    )
    args = ap.parse_args()
    res = run_phase_w1_w2_w3_w11_w12_study(args.out)
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
                "verdicts": res["verdicts"],
                "w2_regret_ms": res["w2_learned_representation_switching"]["policies"][
                    "Learned_W2_Hysteresis_Controller"
                ]["regret_vs_hindsight_oracle_ms"],
                "w12_breakeven": res["w12_implicit_koopman_kedmd_and_axiom_distillation"][
                    "finding_vs_using_law_breakeven"
                ],
            },
            indent=2,
        )
    )
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
