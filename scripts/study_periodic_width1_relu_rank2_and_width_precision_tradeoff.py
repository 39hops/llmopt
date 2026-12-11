"""Phase K `PRE-REG PERIODIC-WIDTH1-0-RELU-RANK2-1-AND-WIDTH-PRECISION-TRADEOFF-0`:
Executes:
  1. `PERIODIC-MINIMUM-ROBUST-WIDTH-0` (`§3`): exact `mpmath-80` verification of
     `Delta_min(p) = 4 * sin^2(pi/p) * sin^2(pi/(2p)) = Theta(p^-4)` across `7` moduli,
     multi-precision frozen-scale robustness matrix across `FP64, FP32, FP16, BF16, INT16, INT8`,
     and multi-seed gradient discoverability vs expressibility sweep on `p = 17`.
  2. `MODULAR-RANK1-LOWER-BOUND-REPAIR-1` & `MOD17-WIDTH2-RANK2-SMT-PROOF-1` (`§4`):
     1,000-trial constructive continuous rank-1 obstruction extractor (matching Lean
     `PK_CERT_2` + `PK_CERT_3`), exact-`Fraction` convex-hull endpoint Bellman-Ford 2-cycle + 3-cycle
     `S^1 x S^1` branch-and-bound investigation of all 34 remaining bilinearly-coupled 1-layer
     rank-2 orbits on `p = 3`, and multi-depth (`1L, 2L, 3L`) width-2 ReLU sweeps with cold-decoded
     `WRLU\\x01` exact-`Fraction` witness verification.
  3. `WIDTH-PRECISION-OPERATOR-TRADEOFF-0` (`§5` & Addendum `§5`): 6-axis frontiers across
     `(a + b) mod 257`, projective Riccati lifts, and polynomial+jump representation trade-offs.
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

from llmopt.weightspace.periodic_width_relu_rank2_and_tradeoff import (  # noqa: E402
    run_periodic_minimum_robust_width_study,
    run_rank1_repair_and_rank2_exact_cone_study,
    run_width_precision_operator_tradeoff_study,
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
    periodic_width = run_periodic_minimum_robust_width_study()
    rank1_and_rank2 = run_rank1_repair_and_rank2_exact_cone_study()
    tradeoff_6axis = run_width_precision_operator_tradeoff_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PERIODIC_WIDTH1_0_RELU_RANK2_1_AND_WIDTH_PRECISION_TRADEOFF_0",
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
            "llmopt/weightspace/periodic_width_relu_rank2_and_tradeoff.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "periodic_width_relu_rank2_and_tradeoff.py"
            ),
            "llmopt/weightspace/modular_width_and_task_geometry.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "modular_width_and_task_geometry.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "periodic_minimum_robust_width_0": periodic_width,
        "rank1_repair_and_rank2_exact_cone_1": rank1_and_rank2,
        "width_precision_operator_tradeoff_0": tradeoff_6axis,
    }

    out_dir = ROOT / "logs" / "research_2026_12_11k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "periodic_width1_0_relu_rank2_1_and_width_precision_tradeoff0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    p3_info = rank1_and_rank2["p3_1layer_width2_complete_26565_cone_closure"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"p3_certified={p3_info['total_exact_fraction_certified_infeasible_cones']}/"
        f"{p3_info['total_unordered_cones']} | "
        f"stage3_orbits={p3_info['stage3_s1xs1_cycle_farkas_certified_orbits']}/"
        f"{p3_info['remaining_bilinear_orbits_entering_stage3']} | "
        f"wrlu_witnesses={len(rank1_and_rank2['cold_decoded_wrlu_exact_fraction_witnesses'])}"
    )


if __name__ == "__main__":
    main()
