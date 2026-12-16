"""Phase Q — Suite 4 Driver:
`PRE-REG PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS`

Executes:
  1. §18 `HIGH-PRECISION-COMPOSITIONAL-LEARNING-0` (matched-step & matched-compute BF16..FP64
     compositional GRU learning + 24b..1,024b & exact Fraction multiscale polynomial composition).
  2. §19 `NUMERICAL-PERTURBATION-TRAJECTORY-DIVERGENCE-0` (local stateful Jacobian perturbation
     recursion + macroscopic parameter divergence vs functional quotient convergence).
  3. §20 `LEARNING-REPRESENTATION-PHASE-TRANSITIONS-0` (25-checkpoint lifecycle dissection across
     Shared_Latent_MoE, Joint_Dense, and Random-Label Memorization Control) &
     §21 `LEARNING-REPRESENTATION-EXECUTION-COMPLEXITY-0` ((C_disc, C_repr, C_exec) triad).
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

from llmopt.weightspace.high_precision_learning_divergence_and_phase_transitions import (  # noqa: E402
    run_phase_q_suite_4,
)

BASELINE_MAIN_SHA = "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    res = run_phase_q_suite_4(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q4 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    mod_path = ROOT / "llmopt" / "weightspace" / "high_precision_learning_divergence_and_phase_transitions.py"
    script_path = ROOT / "scripts" / "study_high_precision_learning_divergence_and_phase_transitions.py"

    receipt = {
        "experiment_id": "HIGH-PREC-LEARNING-0-TRAJ-DIVERGENCE-0-PHASE-TRANSITIONS-0-AND-COMPLEXITY-0",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_high_precision_learning_divergence_and_phase_transitions.py",
        "source_script_sha256": _file_sha256(script_path),
        "source_module": "llmopt/weightspace/high_precision_learning_divergence_and_phase_transitions.py",
        "source_module_sha256": _file_sha256(mod_path),
        **res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_15q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "high_prec_learning0_traj_divergence0_phase_transitions0_and_complexity0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lc = receipt["learning_phase_transitions_and_complexity_triad"]["lifecycle_summary"]
    print(
        f"[OK] Suite Q4 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(MoE stable-rank {lc['moe_init_stable_rank']} -> {lc['moe_trough_stable_rank']} @ step {lc['moe_trough_step']} -> {lc['moe_post_generalization_peak_stable_rank']})"
    )


if __name__ == "__main__":
    main()
