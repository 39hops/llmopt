"""Phase L `PRE-REG LAW-INDUCED-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-IDENTIFIABILITY-0-JEPA-2-AND-SCALING-0`:
Executes:
  1. `LAW-INDUCED-OPTIMIZATION-GEOMETRY-0` & `LAW-INDUCED-OPTIMIZER-DISCOVERY-0` (Addendum `§§1-4, 6-9`):
     12-task law-supplied vs blind observation-inferred (with abstention & perpendicular-Hessian
     symmetry-breaking guard) vs L-BFGS/CG vs dense Newton benchmark, `M in {1..4}` multi-use
     `G = J^T W J` amortization (`PL_CERT_12`), and all 6 fundamental limit counterexamples (`L1..L6`).
  2. `CONSERVATIVE-DISSIPATIVE-OPERATOR-DECOMPOSITION-0` (Addendum `§5`, `PL_CERT_11`):
     port-Hamiltonian `(J - R) grad H` splitting across `R = 0` symplectic, `J = 0` gradient flow,
     critically damped `gamma* = 2*sqrt(mu)` Heavy-Ball, and rank-deficient `R` LaSalle limit-cycle fence.
  3. `ACTIVE-MATHEMATICAL-IDENTIFIABILITY-0` (`§11`): shared-noisy-oracle D-optimal / E-optimal /
     hypothesis-splitting active discovery + `mod 17` quotient-orbit-completing active selection.
  4. `JEPA-COMMON-OBSERVABLE-CONTRACT-2` (`§12`): all `6 x 6 = 36` `(Encoder, Head)` cells across
     `5` worlds scored on shared common raw `x_{t+1}` NLL, `z_{t+1}` RMSE, nonlinear functional RMSE,
     and branch Brier score under neutral EM initialization (`0` directional seeding).
  5. `SURFACE-VOLUME-RESOURCE-SCALING-0` (`§18`, pure geometric/Hong-Kung/graph-separator math).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.law_induced_geometry_active_jepa_and_scaling import (  # noqa: E402
    run_active_mathematical_identifiability_study,
    run_conservative_dissipative_port_hamiltonian_study,
    run_jepa_common_observable_contract_2_study,
    run_law_induced_optimization_geometry_study,
    run_surface_volume_resource_scaling_study,
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def _git_branch() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def main() -> None:
    t0 = time.perf_counter()

    t1 = time.perf_counter()
    law_res = run_law_induced_optimization_geometry_study()
    law_wall = time.perf_counter() - t1

    t2 = time.perf_counter()
    ph_res = run_conservative_dissipative_port_hamiltonian_study()
    ph_wall = time.perf_counter() - t2

    t3 = time.perf_counter()
    act_res = run_active_mathematical_identifiability_study()
    act_wall = time.perf_counter() - t3

    t4 = time.perf_counter()
    jepa_res = run_jepa_common_observable_contract_2_study()
    jepa_wall = time.perf_counter() - t4

    t5 = time.perf_counter()
    sv_res = run_surface_volume_resource_scaling_study()
    sv_wall = time.perf_counter() - t5

    total_wall_s = time.perf_counter() - t0
    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    if scipy_imported:
        raise RuntimeError("Hard scipy-free contract violated!")

    out_dir = ROOT / "logs" / "research_2026_12_12l"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "law_geometry0_port_hamiltonian0_active_id0_jepa2_and_scaling0.json"

    receipt = {
        "study_id": "LAW-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-ID-0-JEPA-2-AND-SCALING-0",
        "prereg_id": "PRE-REG LAW-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-ID-0-JEPA-2-AND-SCALING-0",
        "date_utc": "2026-12-12",
        "git_branch": _git_branch(),
        "git_head_at_run": _git_head(),
        "baseline_main_sha": "ffa1194f65a97b128e1836023f97106e868fdde7",
        "provenance_note": (
            "Executed pre-commit on branch research/2026-12-12-phase-l-kl-geometry-structural-recovery-law-opt "
            "at Phase K baseline HEAD; script_sha256 and module_sha256s bind the exact committed sources byte-for-bit."
        ),
        "script_relpath": "scripts/study_law_induced_geometry_port_hamiltonian_active_and_jepa.py",
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "module_sha256s": {
            "llmopt/weightspace/law_induced_geometry_active_jepa_and_scaling.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "law_induced_geometry_active_jepa_and_scaling.py"
            ),
            "llmopt/weightspace/factorial_jepa_certified_search_dag_and_wimp.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "factorial_jepa_certified_search_dag_and_wimp.py"
            ),
            "llmopt/weightspace/kl_puiseux_and_lean_l.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_puiseux_and_lean_l.py"
            ),
        },
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "scipy_imported": scipy_imported,
        },
        "wall_clock_s": {
            "law_induced_geometry_s": round(law_wall, 4),
            "port_hamiltonian_s": round(ph_wall, 4),
            "active_identifiability_s": round(act_wall, 4),
            "jepa_common_observable_s": round(jepa_wall, 4),
            "surface_volume_scaling_s": round(sv_wall, 4),
            "total_wall_s": round(total_wall_s, 4),
        },
        "law_induced_optimization_geometry": law_res,
        "conservative_dissipative_port_hamiltonian": ph_res,
        "active_mathematical_identifiability": act_res,
        "jepa_common_observable_contract_2": jepa_res,
        "surface_volume_resource_scaling": sv_res,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False) + "\n"
    if "/Users/" in serialized or "/Volumes/" in serialized:
        raise RuntimeError("Host-path sanitization check failed in Suite 5 JSON receipt!")
    out_path.write_text(serialized, encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} in {total_wall_s:.2f}s | "
        f"tasks={len(law_res['pipeline_12task_benchmark'])} | "
        f"hb_spd={ph_res['anisotropic_kappa100_gradient_vs_port_hamiltonian']['critical_heavy_ball_speedup_over_gd_x']}x | "
        f"dopt_gain={act_res['shared_noisy_oracle_chebyshev_deg8_14queries']['d_optimal_gain_over_random_x']}x | "
        f"mod17_act_vs_rand=({act_res['mod17_active_orbit_completion_vs_random_153queries']['active_commutative_net_unobserved_136pairs_mean_acc']}, "
        f"{act_res['mod17_active_orbit_completion_vs_random_153queries']['random_commutative_net_unobserved_136pairs_mean_acc']})"
    )


if __name__ == "__main__":
    main()
