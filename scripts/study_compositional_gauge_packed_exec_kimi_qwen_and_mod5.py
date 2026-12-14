"""Phase O — Suite 6 Driver:
`PRE-REG PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5`

Executes Track `O4` & `O5` Gauge Optimization, Compiled Packed-Nibble Execution, Bounded
`Qwen3.8` Late Vendor `BF16` & `Kimi-K3.1-Pro` `DSA Indexer` Qualification, Matched-Window Kimi
Reconciliation, and Compiled C++23 Mod-5 `G_400` Stage-1 Farkas Screener (`§§20, 21, 22, 31` & `§§3.2, 3.3`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.compositional_gauge_packed_exec_kimi_qwen_and_mod5 import (  # noqa: E402
    run_compositional_gauge_orbit_optimization_study,
    run_mod5_stage1_batched_farkas_screen_study,
    run_packed_factorized_repair_execution_study,
    run_qwen_late_kimi_dsa_and_matched_window_study,
)

BASELINE_MAIN_SHA = "a9ca014fdce00e05285d026c84d6cad18ab5ded8"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()

    gauge_opt = run_compositional_gauge_orbit_optimization_study(ROOT)
    packed_exec = run_packed_factorized_repair_execution_study()
    assert (
        packed_exec["heldout_356tok_task_rel_err"]["packed_wrpr_w4_plus_int8_r32"]
        < packed_exec["heldout_356tok_task_rel_err"]["packed_w4"]
    )
    assert packed_exec["batches"][0]["packed_wrpr_vs_dense_blas_parity_rel_err"] < 1e-5

    cross_arch_o = run_qwen_late_kimi_dsa_and_matched_window_study(ROOT)
    assert cross_arch_o["phase_o_selective_acquisition"]["complete_shards_downloaded"] == 0
    assert cross_arch_o["phase_o_selective_acquisition"]["phase_o_acquired_mib"] < 360.0
    assert all(
        r["v_to_o_composed_rel_err"]["wrpr_w4_r32"] < r["v_to_o_composed_rel_err"]["w4"]
        for r in cross_arch_o["qwen38_vendor_bf16_l51_l63_late_layers"]["layers"]
    )

    mod5_screen = run_mod5_stage1_batched_farkas_screen_study()
    assert mod5_screen["all_329462_patterns_pointed_rank9_in_R9"]
    assert mod5_screen["all_exported_witnesses_verified_over_Q"]
    assert mod5_screen["width1_convex_staircase_impossibility_14400_perms_verified"]

    mod_path = ROOT / "llmopt" / "weightspace" / "compositional_gauge_packed_exec_kimi_qwen_and_mod5.py"
    receipt: dict[str, Any] = {
        "experiment_id": "COMPOSITIONAL-GAUGE-0-PACKED-EXEC-2-KIMI-QWEN-LATE-AND-MOD5-SCREEN-1",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_compositional_gauge_packed_exec_kimi_qwen_and_mod5.py",
        "source_module": "llmopt/weightspace/compositional_gauge_packed_exec_kimi_qwen_and_mod5.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "compositional_gauge_orbit_optimization_0": gauge_opt,
        "packed_factorized_repair_execution_2": packed_exec,
        "qwen_late_kimi_dsa_and_matched_window_0": cross_arch_o,
        "mod5_stage1_batched_farkas_screen_1": mod5_screen,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compositional_gauge0_packed_exec2_kimi_qwen_late_and_mod5_screen1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O6 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Phase O fetch {cross_arch_o['phase_o_selective_acquisition']['phase_o_acquired_mib']} MiB, "
        f"Mod-5 Stage-1 {mod5_screen['stage1_4quad_closed_orbits']}/{mod5_screen['non_stage0_g400_orbits_screened']})"
    )


if __name__ == "__main__":
    main()
