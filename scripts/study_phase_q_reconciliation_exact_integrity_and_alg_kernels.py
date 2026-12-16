"""Phase Q — Suite 2 Driver:
`PRE-REG PHASE-Q-SUITE-2-RECONCILIATION-EXACT-INTEGRITY-PROVENANCE-AND-ALGEBRAIC-KERNELS`

Executes:
  1. §9.1 Repaired `(1 - gamma_K)_down` Global Qwen3.8 248,077-vocab argmax & top-5 certificate
     + standalone BLAS-free C++23 `-ffp-contract=off` explicit 16-lane IEEE tree fallback (`gamma_324`).
  2. §9.2 `PRECISION-LAW-EMERGENCE-FACTORIAL-REQUALIFICATION-1` (11 deconfounded arms x 3 seeds,
     identical forward, frozen schedule, complete nonzero-eps derivative + x=0 + learned gain)
     & §9.3 3-way 13,718-input `Neural vs Interpreted-MathIR vs Target` census.
  3. §§10-12 `EXACT-COMPUTATIONAL-INTEGRITY-LAB-0`, `FULL-PROCESS-NUMERICAL-PROVENANCE-0` (4 traps),
     & `PRECISION-CONVERGENCE-HIDDEN-STRUCTURE-1` (`24b..4,096b` ladder across 5 regimes).
  4. §13 `EXACT-VS-APPROXIMATE-NEURAL-COMPUTATION-0` (exact Fraction denominator explosion vs
     128b certified interval transcendental neural primitives).
  5. §14 `HIGH-PRECISION-ALGEBRAIC-KERNELS-0` (C++23 widening limbs + NEON superaccumulator v3 vs
     Phase P, read-only `axiom` `ax::bigint`, and CPython native C-limb Karatsuba).
  6. §29 `CAME-V3-ECONOMICAL-VERIFICATION-1` (`ENGINE_ACTIONS_18`).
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

from llmopt.weightspace.phase_q_reconciliation_exact_integrity_and_alg_kernels import (  # noqa: E402
    run_phase_q_suite_2,
)

BASELINE_MAIN_SHA = "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    res = run_phase_q_suite_2(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q2 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    mod_path = ROOT / "llmopt" / "weightspace" / "phase_q_reconciliation_exact_integrity_and_alg_kernels.py"
    script_path = ROOT / "scripts" / "study_phase_q_reconciliation_exact_integrity_and_alg_kernels.py"

    receipt = {
        "experiment_id": "PHASE-Q-RECONCILIATION-1-EXACT-INTEGRITY-0-PROVENANCE-0-AND-ALG-KERNELS-0",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_phase_q_reconciliation_exact_integrity_and_alg_kernels.py",
        "source_script_sha256": _file_sha256(script_path),
        "source_module": "llmopt/weightspace/phase_q_reconciliation_exact_integrity_and_alg_kernels.py",
        "source_module_sha256": _file_sha256(mod_path),
        **res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_15q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_q_reconciliation1_exact_integrity0_provenance0_and_alg_kernels0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    qw = receipt["repaired_qwen_248k_and_ieee_fallback"]
    pf = receipt["precision_law_emergence_factorial_and_3way_mathir"]["deconfounded_causal_contrasts"]
    ak = receipt["high_precision_algebraic_kernels"]
    print(
        f"[OK] Suite Q2 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Qwen248k IEEE-parity={qw['accelerate_and_explicit_ieee_fallback_exact_top1_parity_402']}, "
        f"clean_FP32_orth_delta={pf['clean_fp32_orth_minus_std_pp']}pp vs stress_Mant4_orth_delta={pf['matched_radial_stress4x_mant4_orth_minus_std_pp']}pp, "
        f"SuperAccV3={ak['reusable_metadata_neon_superacc_v3_k5120']['phase_q_superacc_v3_reusable_meta_per_row_us']}us)"
    )


if __name__ == "__main__":
    main()
