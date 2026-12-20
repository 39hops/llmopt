"""Run Phase V8: Analytic Continuation, Flint Hills Stress, Noncommuting SO(3) Powers & Mandelbrot Horizons (`2026-12-19V`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v8_analytic_continuation_and_flint_hills import (
    run_phase_v8_analytic_continuation_study,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v8_analytic_continuation_study(repo_root)
    summary = {
        "experiment_id": res["experiment_id"],
        "zeta_guards": res["v8_1_riemann_zeta_and_xi_analytic_continuation"]["domain_guards_verified_before_timing"],
        "flint_hills_N2000": res["v8_2_flint_hills_finite_cutoff_stress_test"]["fixed_cutoff_N2000"],
        "later_escapes_T100_to_T2400": res["v8_3_noncommuting_rotations_and_multihorizon_mandelbrot"][
            "multi_horizon_mandelbrot_boundary_controls"
        ]["total_later_escapes_T100_to_T2400"],
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
