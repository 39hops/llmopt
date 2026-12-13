"""Phase N Addendum `PRE-REG NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2`:
Executes:
  1. `NUMERICAL-INFORMATION-LOSS-DECOMPOSITION-0` (Foundation AO):
     - Exact Hilbert-metric decomposition `||E_tot||_G^2 == ||E_repr||_G^2 + ||E_exec||_G^2
       + 2 <E_repr, E_exec>_G` separating checkpoint representation loss from arithmetic
       execution loss on retained `Qwen3.8-27B` Vendor `L23`.
     - Exact 5-stage telescoping execution breakdown `E_exec = E_act + E_prod + E_acc + E_nonlin
       + E_crosslayer` (verifying `E_prod === 0` for `BF16 * BF16 -> FP32`) plus `Qwen3.8 L22`
       `GatedDeltaNet` recurrent horizon state accumulation across `T in {4, 16, 64, 256}`.
     - Independent 2D `(Weight Format x Execution/Accumulator Precision)` frontier intersected
       with `Sensitivity-KL` water-filling and cold `WRPR\x02` task-weighted low-rank repair.
  2. `ARBITRARY-PRECISION-COMPLEX-STEP-ATLAS-2` (Foundation AP):
     - Perturbation-size (`h = 1e-1..1e-400`) x precision (`FP64 Central-FD`, `FP64 Autograd JVP`,
       `complex64`, `complex128`, `mpc-113b/Binary128`, `mpc-256b`, `mpc-512b`, `mpc-1024b`)
       sweep on retained `Qwen3.8-27B L23` holomorphic `RMSNorm + SwiGLU` block.
     - Higher-order derivatives (`k = 1, 2, 3, 4, 6, 8, 10`) via `m`-point Cauchy root-of-unity
       contour filters verified against symbolic `SymPy` + `axiom_sym` analytical derivatives,
       plus Darboux singularity-radius extraction (`R_* = 1.0`).
     - Near-singularity probing (`S06` complex-time double-pendulum `C^{0, 1/3}` Puiseux branch
       exponent as `t -> t_*` and near-zero `RMSNorm` branch disk) + 4 locally non-analytic
       Cauchy-Riemann negative controls tested up to `1,024`-bit precision.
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

from llmopt.weightspace.info_loss_decomp_and_arbprec_complex_step import (  # noqa: E402
    run_arbitrary_precision_complex_step_atlas_2,
    run_numerical_information_loss_decomposition_study,
)

BASELINE_MAIN_SHA = "c74e4c0a7fedf85f9d2f79d5d8a05327e644bff7"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()
    info_loss = run_numerical_information_loss_decomposition_study()
    complex_atlas2 = run_arbitrary_precision_complex_step_atlas_2()
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert info_loss["hilbert_repr_vs_exec_decomposition"]["hilbert_identity_verified"] is True
    assert info_loss["five_stage_telescoping_execution_breakdown"]["bf16_mul_into_fp32_zero_product_error_verified"] is True

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "NUMERICAL_INFO_LOSS_DECOMP_0_AND_ARBPREC_COMPLEX_STEP_ATLAS_2",
        "prereg_id": "PRE-REG NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2",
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
            "llmopt/weightspace/info_loss_decomp_and_arbprec_complex_step.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "info_loss_decomp_and_arbprec_complex_step.py"
            ),
            "llmopt/weightspace/extended_precision_oracle_exact_dyadic_and_lean_na.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "extended_precision_oracle_exact_dyadic_and_lean_na.py"
            ),
            "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "amgm_butterfly_and_qwen38_parity.py"
            ),
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
            "llmopt/weightspace/qwen38_multilayer_transport_and_holo_atlas.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_multilayer_transport_and_holo_atlas.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "numerical_information_loss_decomposition_0": info_loss,
        "arbitrary_precision_complex_step_atlas_2": complex_atlas2,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n_addendum"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "info_loss_decomp0_and_arbprec_complex_step_atlas2.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    ho = complex_atlas2["higher_order_cauchy_contour_derivatives"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"hilbert_ok={info_loss['hilbert_repr_vs_exec_decomposition']['hilbert_identity_verified']} | "
        f"darboux_512b_err={ho['darboux_radius_mpc512b_rel_err']:.2e}"
    )


if __name__ == "__main__":
    main()
