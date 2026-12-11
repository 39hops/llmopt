"""Phase J `PRE-REG MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0`:
Driver script executing:
  1. `MODULAR-MINIMUM-WIDTH-0` (§5)
  2. `TASK-INDUCED-COMPRESSION-GEOMETRY-0` & `TASK-METRIC-BASIS-QUANTIZATION-0` (§8, §10)
  3. `QWEN38-ADJOINT-BIT-ALLOC-0` (§9 — strictly read-only on retained `Qwen3.8-27B`
     `L22` GDN & `L23` Full-Attention + SwiGLU with disjoint real captured prefixes)
  4. `SPECTRAL-RESIDUAL-ACCUMULATION-0` (§11) & `GROUP-ADAPTIVE-REPRESENTATION-0` (§23)

Writes `logs/research_2026_12_11j/modular_width0_task_geometry0_qwen38_alloc0_and_residual0.json`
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

from llmopt.weightspace.modular_width_and_task_geometry import (  # noqa: E402
    run_group_adaptive_representation_suite,
    run_p3_d2_26565_cone_and_width2_ceiling_audit,
    run_qwen38_readonly_adjoint_bit_alloc_suite,
    run_spectral_residual_accumulation_suite,
    run_task_induced_compression_and_basis_quantization_suite,
    verify_d2_rank1_impossibility_and_p2_witness,
    verify_d3_biased_relu_and_d2_periodic_across_moduli,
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

    t_m0 = time.perf_counter()
    d3_and_periodic = verify_d3_biased_relu_and_d2_periodic_across_moduli()
    d2_rank1_and_p2 = verify_d2_rank1_impossibility_and_p2_witness()
    p3_cones_and_sweeps = run_p3_d2_26565_cone_and_width2_ceiling_audit()
    mod_wall_s = time.perf_counter() - t_m0

    t_g0 = time.perf_counter()
    task_geom = run_task_induced_compression_and_basis_quantization_suite()
    geom_wall_s = time.perf_counter() - t_g0

    t_q0 = time.perf_counter()
    qwen_alloc = run_qwen38_readonly_adjoint_bit_alloc_suite(ROOT)
    qwen_wall_s = time.perf_counter() - t_q0

    t_r0 = time.perf_counter()
    residual_acc = run_spectral_residual_accumulation_suite()
    group_rep = run_group_adaptive_representation_suite()
    res_wall_s = time.perf_counter() - t_r0

    wall_s = time.perf_counter() - t0
    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "modular_width_and_task_geometry.py"

    payload = {
        "experiment": "MODULAR_MIN_WIDTH_0_TASK_GEOMETRY_0_QWEN38_ALLOC_0_AND_RESIDUAL_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/modular_width_and_task_geometry.py": _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "substudy_wall_s": {
            "modular_minimum_width_0": round(mod_wall_s, 3),
            "task_induced_compression_and_basis_quantization_0": round(geom_wall_s, 3),
            "qwen38_readonly_adjoint_bit_alloc_0": round(qwen_wall_s, 3),
            "spectral_residual_and_group_adaptive_0": round(res_wall_s, 3),
        },
        "modular_minimum_width_0": {
            "d3_biased_relu_and_d2_periodic": d3_and_periodic,
            "d2_rank1_impossibility_and_p2_witness": d2_rank1_and_p2,
            "p3_26565_cone_audit_and_width2_sweeps": p3_cones_and_sweeps,
        },
        "task_induced_compression_and_basis_quantization_0": task_geom,
        "qwen38_readonly_adjoint_bit_alloc_0": qwen_alloc,
        "spectral_residual_accumulation_0": residual_acc,
        "group_adaptive_representation_0": group_rep,
    }

    text_out = json.dumps(payload, indent=2) + "\n"
    assert "/Users/" not in text_out and "/Volumes/" not in text_out, "Host path leak detected!"
    assert not payload["scipy_imported"], "scipy must not be imported!"

    out_path = ROOT / "logs" / "research_2026_12_11j" / "modular_width0_task_geometry0_qwen38_alloc0_and_residual0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text_out, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"l22_gain={qwen_alloc['layer22_gdn']['heldout_rel_l2_gain_adjoint_vs_uniform_x']}x, "
        f"l23_gain={qwen_alloc['layer23_attn_swiglu']['heldout_rel_l2_gain_adjoint_vs_uniform_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
