"""Phase Q — Suite 3 Driver:
`PRE-REG PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION`

Executes:
  1. §15 `COMPOSITIONAL-MATHEMATICAL-LEARNING-LAB-0` & §16 `SYSTEMATIC-COMPOSITIONAL-GENERALIZATION-0`
     (Partitions A-H across 8 model/baseline families with canonical non-equivalence verification).
  2. §17 `CONCEPT-RECOMBINATION-AND-TRANSFER-0` (all 8 controlled curricula separating intermediate
     representation accessibility from zero-shot compositional invocation + few-shot adaptation).
  3. §24 `COMPOSITIONAL-SYMBOLIC-LAW-EXTRACTION-1` (unsupplied-grammar bottom-up DP + active-probe
     CSE symbolic DAG discovery with 3-way neural/extracted/target evaluation, alias disambiguation,
     and unsupported-law abstention).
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

from llmopt.weightspace.compositional_math_learning_recombination_and_extraction import (  # noqa: E402
    run_phase_q_suite_3,
)

BASELINE_MAIN_SHA = "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    res = run_phase_q_suite_3(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q3 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    mod_path = ROOT / "llmopt" / "weightspace" / "compositional_math_learning_recombination_and_extraction.py"
    script_path = ROOT / "scripts" / "study_compositional_math_learning_recombination_and_extraction.py"

    receipt = {
        "experiment_id": "COMPOSITIONAL-LEARNING-0-SYSTEMATIC-GEN-0-RECOMBINATION-0-AND-EXTRACTION-1",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_compositional_math_learning_recombination_and_extraction.py",
        "source_script_sha256": _file_sha256(script_path),
        "source_module": "llmopt/weightspace/compositional_math_learning_recombination_and_extraction.py",
        "source_module_sha256": _file_sha256(mod_path),
        **res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_15q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compositional_learning0_systematic_gen0_recombination0_and_extraction1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite Q3 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(zero_novel_collisions={receipt['systematic_compositional_generalization_A_to_H']['canonical_non_equivalence_audit']['zero_novel_semantic_collisions']}, "
        f"deg4_CSE_extracted={receipt['unsupplied_compositional_symbolic_extraction']['degree4_g_unsupplied_extraction']['exact_on_500_pts']})"
    )


if __name__ == "__main__":
    main()
