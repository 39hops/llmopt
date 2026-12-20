#!/usr/bin/env python3
"""CLI driver for Phase W15 (`Nonlinear 3D Flow Prediction with Independent Solver Acceptance`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w15_nonlinear_flow_prediction import run_phase_w15_study


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w15_nonlinear_flow_prediction0.json",
    )
    args = ap.parse_args()
    res = run_phase_w15_study(args.out)
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
                "verdicts": res["verdicts"],
                "v7_curl_z": res["v7_fake_90deg_control_verification"]["finite_difference_pressure_free_curl_z"],
                "validated_solver_arms": {
                    k: {
                        "rhs_calls": v["rhs_calls"],
                        "wall_ms": v["wall_ms"],
                        "endpoint_rel_l2_err": round(v["endpoint_rel_l2_err"], 6),
                        "intervening_midpoint_rel_l2_err": round(v["intervening_midpoint_rel_l2_err"], 6),
                        "solver_rejections": v["solver_rejections"],
                    }
                    for k, v in res["predictors_and_validated_solver"][
                        "validated_solver_ablation_on_unseen_flow_T0p40"
                    ].items()
                },
            },
            indent=2,
        )
    )
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
