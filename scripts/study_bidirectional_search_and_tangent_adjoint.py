"""Phase I `§§7, 8 BIDIRECTIONAL-SEARCH-0-AND-TANGENT-ADJOINT-DUALITY-0`:
Driver script executing:
  1. `BIDIRECTIONAL-MATH-SEARCH-0` (§7): Domain-guarded relational forward & backward
     rewrite search across `12` tasks (`shortest depth 2..6`, including multi-branch
     non-invertible pre-images and fail-closed rejection of `sqrt(x^2) -> x` on `[-2, 2]`)
     comparing `7` search strategies.
  2. `TANGENT-ADJOINT-DUALITY-0` (§8): Continuous and discrete `<a(T), eta(T)> = <a(0), eta(0)>`
     pairing conservation on double-pendulum regimes; `7` differentiation methods across
     `(n, m)` dimension crossovers against `mpmath-70`; `sqrt(K)`-checkpointed reverse adjoint
     vs catastrophic naive backward state inversion `Phi_{-T}(x(T))`; and adjoint-guided
     precision allocation vs uniform 8-bit quantization.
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

from llmopt.weightspace.bidirectional_search_and_adjoint import (  # noqa: E402
    run_bidirectional_math_search_study,
    run_tangent_adjoint_duality_study,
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
    bsearch = run_bidirectional_math_search_study()
    adj = run_tangent_adjoint_duality_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "bidirectional_search_and_adjoint.py"
    payload = {
        "experiment": "BIDIRECTIONAL_SEARCH_0_AND_TANGENT_ADJOINT_DUALITY_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            str(mod_path.relative_to(ROOT)): _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "bidirectional_math_search_0": bsearch,
        "tangent_adjoint_duality_0": adj,
    }

    out_path = ROOT / "logs" / "research_2026_12_10i" / "bidirectional_search0_and_tangent_adjoint0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    mim = bsearch["summary_by_arm"]["Bidirectional_MeetInMiddle_BFS"]
    fwd = bsearch["summary_by_arm"]["Forward_BFS"]
    alloc = adj["adjoint_guided_precision_allocation"]
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"mim_solved={mim['valid_tasks_solved']}/{mim['valid_tasks_total']}, "
        f"fwd_solved={fwd['valid_tasks_solved']}/{fwd['valid_tasks_total']}, "
        f"node_red={bsearch['meet_in_middle_node_reduction_vs_forward_bfs_x']}x, "
        f"bit_alloc_gain={alloc['distortion_reduction_vs_uniform_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
