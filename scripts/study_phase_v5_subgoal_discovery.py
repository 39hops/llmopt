"""Run Phase V5: Bounded 2-Stage Subgoal Synthesis & Combinatorial Ambiguity Controls (`2026-12-19V`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v5_subgoal_discovery import (
    run_phase_v5_subgoal_discovery_study,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v5_subgoal_discovery_study(repo_root)
    summary = {
        "experiment_id": res["experiment_id"],
        "u4_repro_and_lift": res["v5_1_u4_anchor_reproduction_before_lift"],
        "fresh_36_oracle_arms": {
            k: {
                "transfer": v["exact_sealed_transfer_total"],
                "false_accepts": v["false_accepts_total"],
                "retention_24": v["training_retention_24_count"],
                "mean_calls": v["mean_charged_calls_per_task"],
            }
            for k, v in res["v5_3_nine_arm_oracle_matched_comparisons"]["fresh_36_three_axis_holdouts"]["arms"].items()
        },
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
