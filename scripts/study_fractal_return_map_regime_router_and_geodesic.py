"""Phase H `§§11–13 FRACTAL-RETURN-0-REGIME-ROUTER-0-AND-SCHWARZSCHILD-0`:
1. `FRACTAL-RETURN-MAP-0` (§11): Holomorphic Mandelbrot & Julia positive controls (Misiurewicz
   `c = i` Tan Lei asymptotic similarity + period-3 baby-Mandelbrot polynomial-like witness)
   contrasted against genuine constant-energy symplectic Poincaré return maps `Sigma_E`
   (`|det(DP) - 1|` verified), measuring Grebogi–McDonald–Ott–Yorke uncertainty exponents
   `f(eps) ~ eps^alpha` across 3 energy surfaces (`E = -2.55, 0.50, 200.0`) and testing
   sensitivity to step tolerance `dt` and cutoff horizon `T`.
2. `HAMILTONIAN-REGIME-ROUTER-0` (§12): 18-workload, 6-policy adaptive Hamiltonian execution
   benchmark with hard per-plan invocation counters (`unused_plan_invocations == 0` in selective
   arms), joint `(regime, precision, horizon)` planning, and verified abstention (`WABS`) vs
   distributional ergodic contracts past the `float64` chaotic bit-loss horizon.
3. `SCHWARZSCHILD-SEPARATRIX-CONFLUENCE-0` (§13): Universal 1D quadratic effective-potential
   saddle logarithmic residence/winding divergence `T_res(delta) ~ (1/gamma_u) * ln(1/|delta|)`
   connecting the gravity-free double-pendulum separatrix `E = J^2/2` to Schwarzschild null
   geodesics at the photon sphere `r_ph = 3 M, b_c = 3*sqrt(3)*M`.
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

from llmopt.weightspace.fractal_and_regime_router import (  # noqa: E402
    run_fractal_return_map_study,
    run_hamiltonian_regime_router_benchmark,
    run_schwarzschild_separatrix_confluence_study,
)

BASELINE_MAIN_SHA = "86a45e2ccfd76f17400ce6729d9995c82c864192"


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


def main() -> None:
    t0 = time.perf_counter()
    s11_fractal = run_fractal_return_map_study()
    s12_router = run_hamiltonian_regime_router_benchmark()
    s13_confluence = run_schwarzschild_separatrix_confluence_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "FRACTAL_RETURN_0_REGIME_ROUTER_0_AND_SCHWARZSCHILD_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/fractal_and_regime_router.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "fractal_and_regime_router.py"
            ),
            "llmopt/weightspace/complex_hamiltonian_and_lie.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "complex_hamiltonian_and_lie.py"
            ),
            "llmopt/weightspace/double_pendulum_regimes.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "double_pendulum_regimes.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "section_11_fractal_return_map": s11_fractal,
        "section_12_hamiltonian_regime_router": s12_router,
        "section_13_schwarzschild_separatrix_confluence": s13_confluence,
    }

    out_path = ROOT / "logs" / "research_2026_12_10h" / "fractal_return0_regime_router0_and_schwarzschild0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    pol5 = s12_router["policies"]["5_Joint_Regime_Precision_Horizon_Router"]
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"joint_solved={pol5['contracts_satisfied_of_18']}/18, "
        f"unused={pol5['unused_plan_invocations']}, "
        f"speedup_vs_fitall={s12_router['speedup_joint_vs_fit_all_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
