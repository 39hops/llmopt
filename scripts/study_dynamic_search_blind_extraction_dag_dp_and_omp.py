"""Phase J `PRE-REG DYNAMIC-BIDIR-SEARCH-1-BLIND-EXTRACTION-1-DAG-DP-0-AND-CONTINUOUS-OMP-1`:
Driver script executing:
  1. `BIDIRECTIONAL-MATH-SEARCH-1` (§17 — dynamic 18-rule domain-guarded AST rewriting,
     `0` preconstructed graphs, Modes A & B)
  2. `BLIND-NEURAL-GENERATOR-EXTRACTION-1` (§18 — strictly blind discovery across `12`
     unseen laws + cold byte decoding of `WGEN\\x01`)
  3. `ADAPTIVE-BASIS-COMPOSITION-0` & `SHARED-DAG-BEST-BASIS-0` (§16 — shared-state
     bitmask DAG-DP & Branch-and-Bound vs naive independent tree-DP)
  4. `SPARSE-CONTINUOUS-SHIFT-OMP-1` (§15 — Golub-Pereyra `VarPro` continuous pursuit +
     cold-decoded `WSPR\\x01` payloads)

Writes `logs/research_2026_12_11j/dynamic_search1_blind_extract1_dag_dp0_and_cont_omp1.json`
(`scipy_imported = false`, `0` host paths).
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

from llmopt.weightspace.dynamic_search_dag_dp_and_blind_extract import (  # noqa: E402
    run_blind_neural_generator_extraction_study,
    run_dynamic_bidirectional_math_search_study,
    run_shared_dag_best_basis_study,
    run_sparse_continuous_shift_omp_study,
)

BASELINE_MAIN_SHA = "c1b702c273cda8c797ec5d2b09af0bb915e5dab5"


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
    bidir_res = run_dynamic_bidirectional_math_search_study()
    blind_ext = run_blind_neural_generator_extraction_study()
    dag_dp = run_shared_dag_best_basis_study()
    cont_omp = run_sparse_continuous_shift_omp_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "dynamic_search_dag_dp_and_blind_extract.py"

    payload = {
        "experiment": "DYNAMIC_BIDIR_SEARCH_1_BLIND_EXTRACTION_1_DAG_DP_0_AND_CONTINUOUS_OMP_1",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/dynamic_search_dag_dp_and_blind_extract.py": _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "bidirectional_math_search_1": bidir_res,
        "blind_neural_generator_extraction_1": blind_ext,
        "shared_dag_best_basis_0": dag_dp,
        "sparse_continuous_shift_omp_1": cont_omp,
    }

    text_out = json.dumps(payload, indent=2) + "\n"
    assert "/Users/" not in text_out and "/Volumes/" not in text_out, "Host path leak detected!"
    assert not payload["scipy_imported"], "scipy must not be imported!"

    out_path = ROOT / "logs" / "research_2026_12_11j" / "dynamic_search1_blind_extract1_dag_dp0_and_cont_omp1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text_out, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"bidir_node_cut={bidir_res['mode_a_dynamic_bidir_vs_forward_node_reduction_x']}x, "
        f"s1_varpro_gain={cont_omp['phase_i_s1_offgrid_step_rmse_reduction_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
