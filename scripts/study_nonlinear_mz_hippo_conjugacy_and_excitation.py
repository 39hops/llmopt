#!/usr/bin/env python3
"""Phase G Priority 4a, Priority 4c, & Priority 5 (`§10 MORI-ZWANZIG-NONLINEAR-1`,
`§12 HIPPO-MEMORY-PROJECTION-0`, `§13 DYNAMICAL-CONJUGACY-DISCOVERY-0`, &
`§14 PERSISTENT-EXCITATION-LEARNING-0`, `100%` `scipy`-free):

Executes and receipts:
  1. `MORI-ZWANZIG-NONLINEAR-1`: 8 closure/memory arms across 5 nonlinear resolved-bath regimes
     (`weak_near_linear`, `strong_cubic_amp_shift_ood`, `slow_bath_weak_sep`, `unobserved_z0`,
     `noisy_obs`), testing stationary linear rational kernels vs state-dependent Volterra and
     nonlinear cubic-damped auxiliary ODE closures.
  2. `HIPPO-MEMORY-PROJECTION-0`: 7 matched-`r = 6` online memory representations across 4 streaming
     tasks, scoring BOTH past-window (`W = 48`) signal reconstruction RMSE and future (`H = 16`)
     target prediction RMSE.
  3. `DYNAMICAL-CONJUGACY-DISCOVERY-0`: exact `mpmath-120` Ulam-von Neumann conjugacy
     `F^{(k)}(x) = sin^2(2^k arcsin(sqrt(x)))` vs IEEE `float64` argument-reduction mantissa
     exhaustion (`k = 1..60`), plus blind reversible chart discovery across 5 dynamics.
  4. `PERSISTENT-EXCITATION-LEARNING-0`: 9 observation sources under a single shared cached
     noisy oracle (`N = 48` charged queries, `sigma in {0, 1e-3, 1e-2}`), separating chaos from
     regressor Gram rank and `sigma_min(Phi)`.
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

from llmopt.weightspace.nonlinear_memory_and_conjugacy import (  # noqa: E402
    run_dynamical_conjugacy_suite,
    run_hippo_memory_projection_suite,
    run_nonlinear_mori_zwanzig_suite,
    run_persistent_excitation_suite,
)

BASELINE_MAIN_SHA = "4813dc146081c9c6cbf62e5fe2707a66b4e7077e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    t0 = time.perf_counter()
    mz_res = run_nonlinear_mori_zwanzig_suite()
    hippo_res = run_hippo_memory_projection_suite()
    conj_res = run_dynamical_conjugacy_suite()
    exc_res = run_persistent_excitation_suite()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "MORI_ZWANZIG_NONLINEAR_1_HIPPO_0_CONJUGACY_0_AND_EXCITATION_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/nonlinear_memory_and_conjugacy.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "nonlinear_memory_and_conjugacy.py"
            ),
            "llmopt/weightspace/hilbert_projection.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "hilbert_projection.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "mori_zwanzig_nonlinear_1": mz_res,
        "hippo_memory_projection_0": hippo_res,
        "dynamical_conjugacy_discovery_0": conj_res,
        "persistent_excitation_learning_0": exc_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_10" / "nonlinear_mz1_hippo0_conjugacy0_and_excitation0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
