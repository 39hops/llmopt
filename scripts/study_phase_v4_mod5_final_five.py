"""Run Phase V4: Final Five Mod-5 Survivors (`can_s1 = 507375`), `GL_9(Z)` Orbit Transport & `358 / 358` Stage-4 Closure (`2026-12-19V`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v4_mod5_final_five import (
    run_phase_v4_mod5_final_five_study,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v4_mod5_final_five_study(repo_root)
    summary = {
        "experiment_id": res["experiment_id"],
        "heldback_benchmark_speedup_x": res["v4_2_heldback_split_policy_and_orbit_transport_benchmark"][
            "cost_per_verified_closure_speedup_x"
        ],
        "per_orbit_verified_summary": res["v4_3_final_five_closure_and_bijection_validation"][
            "per_orbit_verified_summary"
        ],
        "complete_stage4_cover": res["v4_5_complete_reduction_manifest_and_theorem_fence"][
            "step_6_complete_stage4_disjoint_cover"
        ],
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
