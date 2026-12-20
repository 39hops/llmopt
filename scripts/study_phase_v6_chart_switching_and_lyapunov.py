"""Run Phase V6: Certified Coordinate-Chart Switching & Nonnormal Operator Growth (`2026-12-19V`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v6_chart_switching_and_lyapunov import (
    run_phase_v6_chart_switching_study,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v6_chart_switching_study(repo_root)
    summary = {
        "experiment_id": res["experiment_id"],
        "policy_summaries": res["v6_3_heldout_six_policy_comparison"]["policy_summaries"],
        "v7_shear_nonnormal": res["v6_4_lyapunov_vs_nonnormal_operator_growth"][
            "v7_viscous_shear_vortex_tilting_perturbation_16d"
        ],
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
