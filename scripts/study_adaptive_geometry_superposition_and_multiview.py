"""Phase I `§§3, 4, 6 ADAPTIVE-GEOMETRY-0-SPARSE-SUPERPOSITION-0-AND-MULTIVIEW-0`:
Driver script executing:
  1. `ADAPTIVE-REPRESENTATION-GEOMETRY-0` (§3): Coifman-Wickerhauser dyadic Haar-Walsh
     best-basis DP exactness check (`677/677` cuts at `N=16`) + 9-diagnostic pre-fit
     geometry routing across `16` tasks and `6` dispatch arms (`0` unused fitter calls
     in selective arms).
  2. `SPARSE-REPRESENTATION-SUPERPOSITION-0` (§4): `7` multi-family dictionary, residual
     specialist, patch, and neural arms + Elhage et al. (2022) classical frame superposition
     against Welch coherence bounds with dense (`s=20`) and correlated (`rho=0.995`) negative
     controls.
  3. `MULTIVIEW-MATHEMATICAL-DISCOVERY-0` (§6): `V1..V5` comparison separating deterministic
     transform accessibility on fixed `N=32` samples (`0` extra queries) from extra real,
     derivative-jet, and complex-circle oracle queries + nodal-vanishing non-identifiability.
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

from llmopt.weightspace.adaptive_geometry_and_superposition import (  # noqa: E402
    run_adaptive_representation_geometry_study,
    run_multiview_mathematical_discovery_study,
    run_sparse_representation_superposition_study,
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
    geom_res = run_adaptive_representation_geometry_study()
    super_res = run_sparse_representation_superposition_study()
    mview_res = run_multiview_mathematical_discovery_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "adaptive_geometry_and_superposition.py"
    payload = {
        "experiment": "ADAPTIVE_GEOMETRY_0_SPARSE_SUPERPOSITION_0_AND_MULTIVIEW_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            str(mod_path.relative_to(ROOT)): _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "adaptive_representation_geometry_0": geom_res,
        "sparse_representation_superposition_0": super_res,
        "multiview_mathematical_discovery_0": mview_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_10i" / "adaptive_geometry0_superposition0_and_multiview0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    top1 = geom_res["summary_by_arm"]["PreFit_9Diag_Geometry_Top1"]
    twotry = geom_res["summary_by_arm"]["PreFit_9Diag_TwoTry_SelfChecked"]
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"cw_exact={geom_res['coifman_wickerhauser_n16_exhaustive_verification']['exact_global_optimality_verified']}, "
        f"top1_unused={top1['total_unused_fitter_invocations']}, "
        f"top1_speedup={geom_res['prefit_top1_speedup_vs_fit_all_x']}x, "
        f"twotry_pass={twotry['clean_supported_12_pass_rate_le_0p08']}, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
