"""Phase Q — Suite 1 Driver:
`PRE-REG PHASE-Q-SUITE-1-ARITHMETIC-TENSOR-GEOMETRY-LOWER-BOUNDS-MULTISPACE-AND-LEAN-192`

Executes:
  1. Preservation audit of all 103/103 prior December JSON receipts + locked receipts,
     plus 100-dps mpmath cross-checks of Foundations BG-BL (§§61-66).
  2. `ARITHMETIC-TENSOR-GEOMETRY-COMPUTATIONAL-COST-0` (§3.1-3.3):
     pinned openai/math & MIT verification map, all 8 required shared-index planar fixtures,
     Theorem 2.1 exact finite-size two-error cut-rank lower bound, and Coppersmith-Winograd
     cut-rank blindness.
  3. `GEOMETRIC-TENSOR-COMPUTATIONAL-LOWER-BOUNDS-0` (§4) &
     `TENSOR-CONTRACTION-PLACEMENT-AND-FUSION-0` (§5).
  4. `TENSOR-GEOMETRY-MINIMUM-ARCHITECTURE-0` (§6).
  5. `ARITHMETIC-MULTISPACE-LIFTING-0` (§7) &
     `TRANSCENDENCE-AWARE-SYMBOLIC-NORMAL-FORMS-0` (§8).
  6. `LEAN-PHASE-Q-FORMAL-VERIFICATION-192` (§30): 18/18 new Lean 4 theorems (`PQ_CERT_1..18`)
     + live re-verification of all 174/174 prior theorems = 192/192 cumulative.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.arithmetic_tensor_geometry_multispace_and_lean_q import (  # noqa: E402
    run_phase_q_suite_1,
)

BASELINE_MAIN_SHA = "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    res = run_phase_q_suite_1(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q1 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    mod_path = ROOT / "llmopt" / "weightspace" / "arithmetic_tensor_geometry_multispace_and_lean_q.py"
    script_path = ROOT / "scripts" / "study_arithmetic_tensor_geometry_multispace_and_lean_q.py"

    receipt = {
        "experiment_id": "ARITHMETIC-TENSOR-GEOMETRY-0-LOWER-BOUNDS-0-MULTISPACE-0-AND-LEAN-192",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_arithmetic_tensor_geometry_multispace_and_lean_q.py",
        "source_script_sha256": _file_sha256(script_path),
        "source_module": "llmopt/weightspace/arithmetic_tensor_geometry_multispace_and_lean_q.py",
        "source_module_sha256": _file_sha256(mod_path),
        **res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_15q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arithmetic_tensor_geometry0_lower_bounds0_multispace0_and_lean192.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lean_info = receipt["lean_formal_verification_192"]
    print(
        f"[OK] Suite Q1 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Lean {lean_info['cumulative_lean_propositions_verified']}/192, "
        f"8/8 planar fixtures={receipt['shared_index_geometry_8_fixtures']['all_8_required_fixtures_verified']}, "
        f"103/103 prior receipts={receipt['historical_integrity_and_foundations_bg_bl']['all_103_bit_identical']})"
    )


if __name__ == "__main__":
    main()
