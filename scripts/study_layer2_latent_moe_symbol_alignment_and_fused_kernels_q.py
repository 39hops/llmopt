"""Phase Q — Suite 5 Driver:
`PRE-REG PHASE-Q-SUITE-5-LAYER2-LATENT-MOE-SINGLE-SLOT-ALIGNMENT-AND-GEOMETRY-FUSED-KERNELS`

Executes:
  1. §22 `LAYER2-LATENT-MOE-CAUSAL-BOTTLENECK-PATCHING-1` (8-site intervention & restoration sweep).
  2. §23 `SINGLE-SLOT-INTERVENTIONAL-SYMBOL-ALIGNMENT-1` (single-slot + active cross-probe alignment
     across 3-slot quadratic mod-19, non-injective c^2 fiber, and non-abelian dihedral D_8).
  3. §27 `GEOMETRY-AWARE-PRECISION-FUSED-KERNELS-1` (C++23/NEON fused Residual+OrthRMSNorm+dg,
     tail-safe SwiGLU Hyper-Dual 2nd-order curvature, and multi-query shared-index WRPR v4 vs AMX/MLX).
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

from llmopt.weightspace.layer2_latent_moe_symbol_alignment_and_fused_kernels_q import (  # noqa: E402
    run_phase_q_suite_5,
)

BASELINE_MAIN_SHA = "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    res = run_phase_q_suite_5(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q5 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    mod_path = ROOT / "llmopt" / "weightspace" / "layer2_latent_moe_symbol_alignment_and_fused_kernels_q.py"
    script_path = ROOT / "scripts" / "study_layer2_latent_moe_symbol_alignment_and_fused_kernels_q.py"

    receipt = {
        "experiment_id": "LAYER2-LATENT-MOE-1-SINGLE-SLOT-ALIGN-1-AND-GEOM-FUSED-KERNELS-1",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_layer2_latent_moe_symbol_alignment_and_fused_kernels_q.py",
        "source_script_sha256": _file_sha256(script_path),
        "source_module": "llmopt/weightspace/layer2_latent_moe_symbol_alignment_and_fused_kernels_q.py",
        "source_module_sha256": _file_sha256(mod_path),
        **res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_15q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "layer2_latent_moe1_single_slot_align1_and_geom_fused_kernels1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    l2 = receipt["layer2_latent_moe_8site_causal_patching"]
    sa = receipt["single_slot_interventional_symbol_alignment"]["quadratic_3slot_mod19"]
    print(
        f"[OK] Suite Q5 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(L1_hit={l2['layer1_shift_hit_rate']} -> {l2['best_layer2_site']}={l2['best_layer2_shift_hit_rate']}, "
        f"3slot_align={sa['active_crossprobe_exact_6859_acc']} in {sa['active_crossprobe_queries_used']} queries)"
    )


if __name__ == "__main__":
    main()
