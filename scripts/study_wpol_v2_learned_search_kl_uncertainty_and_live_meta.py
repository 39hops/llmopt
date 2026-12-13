"""Phase N `PRE-REG WPOL-COLD-PARITY-1-LEARNED-SEARCH-0-KL-UNCERT-1-AND-LIVE-META-1`:
Executes:
  1. `WPOL-FINAL-ALLOCATION-COLD-PARITY-1` (`§3.2`) & `WRPR\x02` Screening Soundness Audit (`§3.5`):
     cold-subprocess elementwise verification (`0` `s2`, `0` post-decode edits) of all 30 (`3 x 10`)
     `WPOL\x02` policy containers (`120,960` individual group assignments across `Qwen3.8-27B` and
     `4,096`-block 2D `D_4`/spiky operators) + `100%` unscreened brute-force verification of
     Eckart–Young–Mirsky lower-bound pruning in `WRPR\x02`.
  2. `LEARNED-MATHEMATICAL-SEARCH-EVALUATOR-0` (`§7`) & `EXHAUSTIVE-COVERAGE-VS-ENUMERATION-0` (`§8`):
     AlphaZero-style 2-layer policy + value evaluator trained on disjoint univariate Family A (`0`
     fixture IDs, `100%` of training + inference wall time charged), benchmarked across 10 search
     arms (`BFS`, `Exhaustive`, `Dijkstra`, `Best-First`, `A*`, `Beam-8`, `PUCT/MCTS`, `Shared-DAG`,
     `Learned Policy+Value`, `Learned + Certified B&B` with anytime `[L, U]` gaps) on 12 held-out
     bivariate, rational, and deceptive local-simplification trap tasks, plus exact generating-function
     AST counts up to `cost <= 18` and exact bottom-up Tree-DP coverage of `210,066,388,901` trees.
  3. `UNCERTAINTY-AWARE-KL-TREE-SEARCH-1` (`§9`) & `LIVE-CHARGED-META-SELECTION-1` (`§26 & §3.5`):
     `[LCB, UCB]` confidence-interval dyadic KL tree discovery across `N_cal in {2..64}` with
     concealed bimodal parents, adaptive variance-weighted calibration allocation, and 3-way epistemic
     classification, plus `100%` live-timed (`perf_counter`) and cold-byte-charged meta-selection
     across 6 selectors and 6 representation families on frozen ID + shifted OOD worlds.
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

from llmopt.weightspace.wpol_v2_learned_search_kl_uncert_and_live_meta import (  # noqa: E402
    run_learned_mathematical_search_and_dp_coverage_study,
    run_live_charged_meta_selection_study,
    run_uncertainty_aware_kl_tree_search_study,
    run_wpol_v2_cold_parity_and_wrpr_unscreened_audit,
)

BASELINE_MAIN_SHA = "d67da7c7f27269a32416b447013967107354a94a"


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
    wpol_and_wrpr = run_wpol_v2_cold_parity_and_wrpr_unscreened_audit()
    learned_search_and_dp = run_learned_mathematical_search_and_dp_coverage_study()
    kl_uncertainty = run_uncertainty_aware_kl_tree_search_study()
    live_meta = run_live_charged_meta_selection_study()
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert wpol_and_wrpr["all_30_containers_bit_exact_and_within_budget"]
    assert wpol_and_wrpr["wrpr_v2_eym_screening_soundness_audit"]["eym_lower_bound_pruning_mathematically_exact"]
    assert kl_uncertainty["all_3_epistemic_cases_classified_accurately"]

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "WPOL_COLD_PARITY_1_LEARNED_SEARCH_0_KL_UNCERT_1_AND_LIVE_META_1",
        "prereg_id": "PRE-REG WPOL-COLD-PARITY-1-LEARNED-SEARCH-0-KL-UNCERT-1-AND-LIVE-META-1",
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
            "llmopt/weightspace/wpol_v2_learned_search_kl_uncert_and_live_meta.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "wpol_v2_learned_search_kl_uncert_and_live_meta.py"
            ),
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "wpol_final_allocation_cold_parity_1": wpol_and_wrpr,
        "learned_mathematical_search_evaluator_and_dp_coverage_0": learned_search_and_dp,
        "uncertainty_aware_kl_tree_search_1": kl_uncertainty,
        "live_charged_meta_selection_1": live_meta,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wpol_cold_parity1_learned_search0_kl_uncert1_and_meta1.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"wpol_mismatches={wpol_and_wrpr['total_mismatched_groups_across_all_30_containers']}/"
        f"{wpol_and_wrpr['total_individual_group_assignments_cold_verified']} | "
        f"eym_exact={wpol_and_wrpr['wrpr_v2_eym_screening_soundness_audit']['eym_lower_bound_pruning_mathematically_exact']} | "
        f"epistemic_3of3={kl_uncertainty['all_3_epistemic_cases_classified_accurately']}"
    )


if __name__ == "__main__":
    main()
