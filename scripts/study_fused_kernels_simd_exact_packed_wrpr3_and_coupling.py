"""Phase P — Suite 3 Driver:
`PRE-REG PHASE-P-SUITE-3-FUSED-KERNELS-HIERARCHICAL-SIMD-EXACT-PACKED-WRPR3-AND-COUPLING`

Executes:
  1. `HIERARCHICAL-SIMD-EXACT-ACCUMULATION-2` (`§13`): C++23 + ARM64 NEON block-exponent-bucketed
     exact superaccumulation vs. scalar Kulisch & read-only `axiom` `ax::bigint` across retained
     `Qwen3.8-27B` `K = 5120` rows and all 11 adversarial traps.
  2. `SIMD-NEON-AMX-PACKED-WRPR-KERNEL-3` (`§14`): ARM64 NEON register-tiled C++23 + isolated MLX
     `0.31.2` `mx.fast.metal_kernel` (`mx.eval` every timed iteration, cold vs. warm) packed `WRPR`
     across `T in {1, 8, 64, 356}` on `Qwen3.8 L23 v_proj` `[1024, 5120]`.
  3. Flagship C `FUSED-FORWARD-BACKWARD-NUMERICAL-KERNELS-0`, `RMSNORM-CANCELLATION-AWARE-JVP-VJP-0`,
     `SILU-SWIGLU-PRECISION-AND-GRADIENT-FIDELITY-0`, & `HIGHER-ORDER-FUSED-KERNEL-QUALIFICATION-0`
     (`§12, §15–17`, `PP_CERT_11..13`).
  4. `REPRESENTATION-ARITHMETIC-NONLINEAR-COUPLING-0` (`§11`, `PP_CERT_10`).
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

from llmopt.weightspace.fused_kernels_simd_exact_packed_wrpr3_and_coupling import (  # noqa: E402
    run_fused_forward_backward_kernels_and_higher_order_study,
    run_hierarchical_simd_exact_accumulation_study,
    run_representation_arithmetic_physical_coupling_study,
    run_simd_neon_amx_metal_packed_wrpr_v3_study,
)

BASELINE_MAIN_SHA = "183dca441e6a030dd6491d89eeca35a9de0aea80"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()

    hier_simd = run_hierarchical_simd_exact_accumulation_study(ROOT)
    assert hier_simd["qwen_64rows_bit_exact_matches"] == 64
    assert hier_simd["all_11_adversarial_traps_passed"]

    packed_wrpr3 = run_simd_neon_amx_metal_packed_wrpr_v3_study()
    assert packed_wrpr3["all_cpu_and_metal_parities_below_1e_5"]

    fused_kernels = run_fused_forward_backward_kernels_and_higher_order_study()
    assert fused_kernels["rmsnorm_cancellation_aware_jvp_vjp"]["exact_zero_input_finite_and_exact"]
    assert fused_kernels["silu_swiglu_tailsafe_and_higher_order"]["interval_hyperdual_encloses_all_4_jet_components"]
    assert fused_kernels["silu_swiglu_tailsafe_and_higher_order"]["nonsmooth_relu_kink_fail_closed_rejected"]

    phys_coupling = run_representation_arithmetic_physical_coupling_study()
    assert phys_coupling["threshold_jump_coupling_exceeds_marginal_sum"]
    assert phys_coupling["max_pp_cert_10_quadratic_decomposition_residual"] < 1e-13

    mod_path = ROOT / "llmopt" / "weightspace" / "fused_kernels_simd_exact_packed_wrpr3_and_coupling.py"
    receipt: dict[str, Any] = {
        "experiment_id": "FUSED-KERNELS-0-HIER-SIMD-EXACT-2-PACKED-WRPR-3-AND-PHYS-COUPLING-0",
        "phase": "P",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_fused_kernels_simd_exact_packed_wrpr3_and_coupling.py",
        "source_module": "llmopt/weightspace/fused_kernels_simd_exact_packed_wrpr3_and_coupling.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "hierarchical_simd_exact_accumulation_2": hier_simd,
        "simd_neon_amx_metal_packed_wrpr_kernel_3": packed_wrpr3,
        "fused_forward_backward_kernels_and_higher_order_0": fused_kernels,
        "representation_arithmetic_physical_coupling_0": phys_coupling,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_15p"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fused_kernels0_hier_simd_exact2_packed_wrpr3_and_phys_coupling0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite P3 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(hier_simd {hier_simd['hier_prepacked_speedup_over_scalar_kulisch_x']}x vs scalar Kulisch, "
        f"wrpr_v3 neon {packed_wrpr3['t1_neon_v3_speedup_over_phase_o_scalar_x']}x)"
    )


if __name__ == "__main__":
    main()
