#!/usr/bin/env python3
"""CLI driver for Phase W16 (`4-Archive ECA Replication, Gate Ablations, Clean-Room Blind Proposer & Rule 136`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w16_eca_replication_gate_ablations_and_rule136 import (
    run_phase_w16_study,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w16_eca_replication_blind_structures_and_rule136_0.json",
    )
    args = ap.parse_args()
    res = run_phase_w16_study(args.out)
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
                "verdicts": res["verdicts"],
                "w16c_n1024_h16": res["w16c_rule136_information_benchmark"][
                    "n1024_h16_representation_and_query_cost_benchmark"
                ],
            },
            indent=2,
        )
    )
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
