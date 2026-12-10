"""Phase I `§§9, 10, 11, 12 SHARED-SPECTRAL-0-COMPLEX-TIME-0-IMAGINARY-PROJ-0-AND-GRADFLOW-0`:
Driver script executing:
  1. `COMPLEX-TIME-OPERATOR-0` & `COMPLEX-TIME-SINGULARITY-0` (§9)
  2. `SHARED-SPECTRAL-CALCULUS-0` (§10)
  3. `IMAGINARY-TIME-PROJECTION-0` (§11)
  4. `GRADIENT-FLOW-SPECTRAL-0` (§12)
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

from llmopt.weightspace.spectral_evolution_and_complex_time import (  # noqa: E402
    run_complex_time_operator_and_singularity_study,
    run_gradient_flow_spectral_study,
    run_imaginary_time_projection_study,
    run_shared_spectral_calculus_study,
)

BASELINE_MAIN_SHA = "209334d3f4941a49b73706b23a7f093b885892ca"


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
    ct_res = run_complex_time_operator_and_singularity_study()
    sh_res = run_shared_spectral_calculus_study()
    im_res = run_imaginary_time_projection_study()
    gf_res = run_gradient_flow_spectral_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "spectral_evolution_and_complex_time.py"
    payload = {
        "experiment": "SHARED_SPECTRAL_0_COMPLEX_TIME_0_IMAGINARY_PROJ_0_AND_GRADFLOW_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            str(mod_path.relative_to(ROOT)): _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "complex_time_operator_and_singularity_0": ct_res,
        "shared_spectral_calculus_0": sh_res,
        "imaginary_time_projection_0": im_res,
        "gradient_flow_spectral_0": gf_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_10i" / "shared_spectral0_complex_time0_and_gradflow0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    max_lap = max(r["rel_l2_err"] for r in sh_res["laplace_resolvent_integral_verification"])
    rat_errs = sh_res["arms_summary"]["Shared_Rational_Krylov_WOBS"]["per_family_rel_err"]
    detour_err = ct_res["riccati_blowup_contour_continuation"]["complex_contour_detour_abs_err"]
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"laplace_max_err={max_lap:.2e}, detour_err={detour_err:.2e}, "
        f"rat_resolvent_err={rat_errs['F3_Shifted_Resolvent_Inv']:.2e}, "
        f"rat_wave_err={rat_errs['F1_Unitary_Wave_ExpMinusItA']:.2e}, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
