"""Phase K `PRE-REG FACTORIAL-JEPA-1-PREDICTIVE-OP-0-CERTIFIED-SEARCH-1-DAG-1-AND-WIMP-1`:
Executes:
  1. `JEPA-FACTORIAL-PREDICTIVE-HEAD-1` (`§13`) & `PREDICTIVE-STATE-OPERATOR-ALGEBRA-0` (`§14`):
     full `6 Encoders x 6 Prediction Heads = 36-cell` native-training factorial across `5`
     worlds (`n = 3` seeds, two-way ANOVA variance decomposition, unsupplied BIC EM/MDN
     mixture discovery) + 4-level progressive predictive-state operator conjugacy hierarchy.
  2. `MATH-EQSAT-VALUE-SEARCH-1`, `HIERARCHICAL-MATH-SEARCH-0`, & `CERTIFIED-OPTIMALITY-SEARCH-0`
     (`§15` & Addendum `§4`): `10` search strategies across `8` dynamic rewrite/allocation tasks
     (Mechanism A certified lower bounds + instant optimality termination vs Mechanism B
     12-feature priority heuristic + Contraction-Hierarchy highway macros) + 5-way epistemic
     outcome classification across `6` noise/aliasing/buried-signal/OOG cases.
  3. `SHARED-DAG-MEASURED-COST-1` (`§16`): real measured container bytes (`len(blob)`),
     measured build wall times (`ms`), measured execution latencies, and errors across
     `K in {1, 2, 3, 4, 6, 8, 12}` consumers + 6-consumer multi-resource Bitmask DP.
  4. `IMPLICIT-ROOT-BRANCH-CERTIFICATION-0` (`§17`): cold-decoded `WIMP\\x02` sparse rational
     polynomial container with exact `Fraction` Sturm real-root counting, Interval-Newton
     contraction, and certified root-error bounds isolating all 3 coexisting real branches
     of `z^5 - z - 3/20 = 0` and degree-7 general polynomials.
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

from llmopt.weightspace.factorial_jepa_certified_search_dag_and_wimp import (  # noqa: E402
    run_hierarchical_certified_search_and_epistemic_study,
    run_jepa_factorial_and_predictive_operator_conjugacy_study,
    run_shared_dag_measured_cost_study,
    run_wimp2_branch_certification_study,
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
    jepa_pred = run_jepa_factorial_and_predictive_operator_conjugacy_study()
    search_ep = run_hierarchical_certified_search_and_epistemic_study()
    dag_cost = run_shared_dag_measured_cost_study()
    wimp2_res = run_wimp2_branch_certification_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "FACTORIAL_JEPA_1_PREDICTIVE_OP_0_CERTIFIED_SEARCH_1_DAG_1_AND_WIMP_1",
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
            "llmopt/weightspace/factorial_jepa_certified_search_dag_and_wimp.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "factorial_jepa_certified_search_dag_and_wimp.py"
            ),
            "llmopt/weightspace/exact_operator_quotient_irka_and_commutant.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "exact_operator_quotient_irka_and_commutant.py"
            ),
            "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "amgm_butterfly_and_qwen38_parity.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "jepa_factorial_and_predictive_operator_conjugacy_1": jepa_pred,
        "hierarchical_certified_search_and_epistemic_1": search_ep,
        "shared_dag_measured_cost_1": dag_cost,
        "wimp2_branch_certification_1": wimp2_res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_11k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "factorial_jepa1_predictive_op0_certified_search1_dag1_and_wimp1.json"
    txt = json.dumps(payload, indent=2)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"epistemic_6={search_ep['all_6_epistemic_outcomes_exact']} | "
        f"bj3_cert={wimp2_res['bring_jerrard_t0p15_three_coexisting_branches']['all_3_branches_uniquely_certified']} | "
        f"k_be_bytes={dag_cost['measured_break_even_consumers_K_bytes']}"
    )


if __name__ == "__main__":
    main()
