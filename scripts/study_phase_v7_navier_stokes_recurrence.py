"""Driver for Phase V7 Flagship B: Self-Similar Navier-Stokes Logarithmic-Time Recurrence & PDE Controls."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v7_navier_stokes_recurrence import run_phase_v7_navier_stokes_study


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v7_navier_stokes_study(repo_root)
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "delta_minus_quarter_cycle_factor": res["derivation_and_delta_minus_quarter_scaling"][
                    "s_log4_cycle_factors"
                ],
                "negative_pde_control": res["v7a_1_and_2_recurrence_and_negative_pde_controls"][
                    "critical_negative_pde_control"
                ]["unforced_pipeline_verdict"],
                "curl_z_finest_vs_exact": [
                    res["v7a_1_and_2_recurrence_and_negative_pde_controls"]["critical_negative_pde_control"][
                        "measured_curl_z_by_h"
                    ][-1],
                    res["v7a_1_and_2_recurrence_and_negative_pde_controls"]["critical_negative_pde_control"][
                        "analytic_decomposition_at_s0_y_0p37_0_0"
                    ]["exact_total_118_plus_2p4pi_over_log4"],
                ],
                "blind_discovery": res["v7b_blind_discovery_and_v1_structured_mixer"][
                    "blind_early_window_recurrence_discovery"
                ],
                "v1_mixer_and_stepper": res["v7b_blind_discovery_and_v1_structured_mixer"][
                    "v1_structured_mixer_subspace_predictor_and_solver_gate"
                ],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
