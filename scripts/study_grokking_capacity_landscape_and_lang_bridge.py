"""Phase I `§§5, 13, 14 GROKKING-CAPACITY-0-ENERGY-LANDSCAPE-0-AND-LANG-BRIDGE-1`:
Driver script executing:
  1. `GROKKING-DISCOVERY-RETENTION-0` (§5)
  2. `REPRESENTATION-ENERGY-LANDSCAPE-0` (§13)
  3. `LANGUAGE-REPRESENTATION-BRIDGE-1` (§14)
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

from llmopt.weightspace.grokking_landscape_and_lang import (  # noqa: E402
    run_grokking_discovery_retention_study,
    run_language_representation_bridge_study,
    run_representation_energy_landscape_study,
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
    grok_res = run_grokking_discovery_retention_study()
    land_res = run_representation_energy_landscape_study()
    lang_res = run_language_representation_bridge_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "grokking_landscape_and_lang.py"
    payload = {
        "experiment": "GROKKING_CAPACITY_0_ENERGY_LANDSCAPE_0_AND_LANG_BRIDGE_1",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            str(mod_path.relative_to(ROOT)): _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "grokking_discovery_retention_0": grok_res,
        "representation_energy_landscape_0": land_res,
        "language_representation_bridge_1": lang_res,
    }

    out_path = ROOT / "logs" / "research_2026_12_10i" / "grokking_capacity0_landscape0_and_lang_bridge1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    expr_d = grok_res["analytic_minimum_expression_certificate"]["exact_100pct_relu_circuit_min_width_d"]
    rt_ok = lang_res["exact_independent_causal_roundtrips"]
    rt_tot = lang_res["total_pairs_tested"]
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"min_expr_relu_d={expr_d}, lang_roundtrips={rt_ok}/{rt_tot}, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
