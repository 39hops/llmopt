"""Phase K `PRE-REG EXACT-OPERATOR-QUOTIENT-0-IRKA-TANGENTIAL-1-AND-COMMUTANT-DISCOVERY-1`:
Executes:
  1. `EXACT-OBSERVABLE-OPERATOR-ALGEBRA-0` & `SPECTRAL-RATIONAL-QUOTIENT-0` (`§§9, 10`):
     exact `Fraction`, `Q(sqrt(2))`, symbolic exponential, & outward `mpmath.iv` interval
     operator evaluation + cold-decoded `WQOT\\x01` canonical observable-specific minimal-
     polynomial quotient algebra `F[t]/(m_{A,C,b}(t))` across `n = 64 -> d = 6` and
     confluent Hermite Jordan blocks `J_3(1.2) (+) J_2(2.8)`.
  2. `WOBS-IRKA-TANGENTIAL-1` (`§11`): output-weighted Tangential IRKA across `n = 256`
     and `n = 1024` SPD & banded non-normal PDE operators (`WMOB\\x01` cold subprocess).
  3. `COMMUTANT-DISCOVERY-0` & `GROUP-ADAPTIVE-REPRESENTATION-1` (`§12`): autonomous
     commutant & symmetry-group discovery (`Z_12`, `D_4` 36-param Schur multiplicity blocks,
     asymmetric control, nonlinear `SO(2)` Lie generator, & symmetry-breaking crossover).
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

from llmopt.weightspace.exact_operator_quotient_irka_and_commutant import (  # noqa: E402
    run_commutant_discovery_and_perturbation_study,
    run_exact_operator_and_quotient_algebra_study,
    run_wobs_irka_tangential_study,
)

BASELINE_MAIN_SHA = "711078538bfdd3a3414288c2174aa241bf43c346"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False
    ).stdout.strip()


def _git_branch() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False
    ).stdout.strip()


def main() -> None:
    t0 = time.perf_counter()
    exact_quot = run_exact_operator_and_quotient_algebra_study()
    irka_res = run_wobs_irka_tangential_study(ROOT)
    comm_res = run_commutant_discovery_and_perturbation_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "EXACT_OPERATOR_QUOTIENT_0_IRKA_TANGENTIAL_1_AND_COMMUTANT_DISCOVERY_1",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_branch": _git_branch(),
        "execution_parent_head_sha": _git_head(),
        "provenance_note": (
            "execution_parent_head_sha records the pre-commit parent HEAD at experiment execution time; "
            "script_sha256 and module_sha256s bind the exact executed source files committed in the booking commit."
        ),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/exact_operator_quotient_irka_and_commutant.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "exact_operator_quotient_irka_and_commutant.py"
            ),
            "llmopt/weightspace/observability_and_complex_wobs.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "observability_and_complex_wobs.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "exact_operator_and_quotient_algebra_0": exact_quot,
        "wobs_irka_tangential_1": irka_res,
        "commutant_discovery_and_perturbation_1": comm_res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_11k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exact_operator_quotient0_irka1_and_commutant_discovery1.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"wqot_jordan_exp_err={exact_quot['confluent_hermite_jordan_block_wqot']['wqot_confluent_hermite_exp_max_abs_err']:.2e} | "
        f"cold_irka_diff={irka_res['cold_vs_inproc_max_abs_diff']:.2e} | "
        f"d4_dim={comm_res['linear_commutant_and_group_discovery']['d4_discovered_intertwiner_algebra_dim']}"
    )


if __name__ == "__main__":
    main()
