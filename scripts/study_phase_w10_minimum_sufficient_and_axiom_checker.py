#!/usr/bin/env python3
"""Driver for Phase W10 (`Minimum Sufficient Representation & Independent Axiom Answer Checker`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmopt.weightspace.phase_w10_minimum_sufficient_and_axiom_checker import run_phase_w10_study

DEFAULT_PROBE_CPP = Path("logs/phase_w_bundle_controls/phase_w_axiom_probe.cpp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase W10 minimum sufficient representation and Axiom checker study.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/research_2026_12_20w/phase_w10_minimum_sufficient_and_axiom_checker0.json"),
    )
    parser.add_argument("--probe-cpp", type=Path, default=DEFAULT_PROBE_CPP)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    out_p = (repo_root / args.out) if not args.out.is_absolute() else args.out
    probe_p = (repo_root / args.probe_cpp) if not args.probe_cpp.is_absolute() else args.probe_cpp
    res = run_phase_w10_study(repo_root=repo_root, bundle_probe_cpp=probe_p, out_receipt_path=out_p)
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "five_task_classes": res["w10b_independent_manifest_checker"]["five_task_classes_results"],
                "blind_18_systems": res["w10c_axiom_probe_and_blind_observable_discovery"][
                    "blind_18_system_discovery_vs_verification"
                ],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
