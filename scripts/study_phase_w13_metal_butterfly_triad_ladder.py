#!/usr/bin/env python3
"""Driver for Phase W13 (`W13a` V3 Baseline & Crossed Vocab + `W13b` `METAL-BUTTERFLY-TRIAD-D512-0` Width Ladder)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmopt.weightspace.phase_w13_metal_butterfly_triad_ladder import run_phase_w13_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase W13 Metal butterfly triad width ladder.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/research_2026_12_20w/phase_w13_metal_butterfly_triad_ladder0.json"),
        help="Output JSON receipt path.",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    out_p = (repo_root / args.out) if not args.out.is_absolute() else args.out
    res = run_phase_w13_study(repo_root=repo_root, out_receipt_path=out_p)
    verdicts = res["w13b_width_ladder_and_live_timings"]["locked_artifact_triad_verdicts"]
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
                "d512_triad_vs_dense_fp16": verdicts["d512"]["joint_triad_win_vs_tuned_dense_fp16"],
                "d512_triad_vs_qdense_int4": verdicts["d512"]["separate_quantized_dense_int4g64_comparison"][
                    "joint_triad_win_vs_quantized_dense_int4"
                ],
                "d768_triad_vs_dense_fp16": verdicts["d768"]["joint_triad_win_vs_tuned_dense_fp16"],
                "d1024_triad_vs_dense_fp16": verdicts["d1024"]["joint_triad_win_vs_tuned_dense_fp16"],
                "d1024_triad_vs_qdense_int4": verdicts["d1024"]["separate_quantized_dense_int4g64_comparison"][
                    "joint_triad_win_vs_quantized_dense_int4"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
