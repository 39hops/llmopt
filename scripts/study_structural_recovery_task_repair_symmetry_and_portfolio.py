"""Phase L `PRE-REG STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYMMETRY-RESIDUAL-0-AND-PORTFOLIO-0`:
Executes:
  1. `STRUCTURAL-INFORMATION-RECOVERY-0` (`§3`): cold CRC32-checked binary container `WRPR\\x01`,
     separating Contract A (`||E - E_hat||_F`) vs Contract B (`sqrt(E_x[||J (E - E_hat) x||_2^2])`)
     and separating Arm 1 (`Blind_From_Quantized_Only`: Voronoi-cell twin non-identifiability,
     i.i.d. uniform/Gaussian null, misleading-prior degradation, POCS manifold recovery),
     Arm 2 (`Decoder_Side_Info_Conditional_Expectation`: `E[E | Z]` conditional-variance floor),
     and Arm 3 (`Encoder_Assisted_Cold_WRPR` vs matched-byte 5-bit uniform quantization).
  2. `TASK-WEIGHTED-RESIDUAL-REPAIR-0` (`§4`): singular-metric Moore-Penrose Weighted
     Eckart-Young-Mirsky (`||G^{1/2}(E - E_hat)C_x^{1/2}||_F^2`) across 8 matched-byte arms
     + nonlinear `tanh` OOD covariance-shift Tikhonov damping control.
  3. `SYMMETRY-RESIDUAL-OPERATOR-DECOMPOSITION-0` (`§13`) &
     `ADAPTIVE-REPRESENTATION-ERROR-PORTFOLIO-0` (`§5`): Frobenius-orthogonal `D_4` Reynolds
     commutant decomposition `A = A_sym + E_break` and 4-stage progressive error portfolio.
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

from llmopt.weightspace.structural_recovery_and_portfolio import (  # noqa: E402
    run_structural_information_recovery_study,
    run_symmetry_residual_and_progressive_portfolio_study,
    run_task_weighted_residual_repair_study,
)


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


def _git_branch() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def main() -> None:
    t0 = time.perf_counter()

    t_rec0 = time.perf_counter()
    rec_res = run_structural_information_recovery_study()
    rec_wall_s = time.perf_counter() - t_rec0

    t_rep0 = time.perf_counter()
    rep_res = run_task_weighted_residual_repair_study()
    rep_wall_s = time.perf_counter() - t_rep0

    t_sym0 = time.perf_counter()
    sym_port_res = run_symmetry_residual_and_progressive_portfolio_study()
    sym_wall_s = time.perf_counter() - t_sym0

    total_wall_s = time.perf_counter() - t0
    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    if scipy_imported:
        raise RuntimeError("Hard scipy-free contract violated!")

    out_dir = ROOT / "logs" / "research_2026_12_12l"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "structural_recovery0_task_repair0_sym_decomp0_and_portfolio0.json"

    receipt = {
        "study_id": "STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYM-DECOMP-0-AND-PORTFOLIO-0",
        "prereg_id": "PRE-REG STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYM-DECOMP-0-AND-PORTFOLIO-0",
        "date_utc": "2026-12-12",
        "git_branch": _git_branch(),
        "git_head_at_run": _git_head(),
        "baseline_main_sha": "ffa1194f65a97b128e1836023f97106e868fdde7",
        "provenance_note": (
            "Executed pre-commit on branch research/2026-12-12-phase-l-kl-geometry-structural-recovery-law-opt "
            "at Phase K baseline HEAD; script_sha256 and module_sha256s bind the exact committed sources byte-for-bit."
        ),
        "script_relpath": "scripts/study_structural_recovery_task_repair_symmetry_and_portfolio.py",
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "module_sha256s": {
            "llmopt/weightspace/structural_recovery_and_portfolio.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "structural_recovery_and_portfolio.py"
            ),
            "llmopt/weightspace/kl_puiseux_and_lean_l.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_puiseux_and_lean_l.py"
            ),
        },
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "scipy_imported": scipy_imported,
        },
        "wall_clock_s": {
            "structural_information_recovery_s": round(rec_wall_s, 4),
            "task_weighted_residual_repair_s": round(rep_wall_s, 4),
            "symmetry_residual_and_portfolio_s": round(sym_wall_s, 4),
            "total_wall_s": round(total_wall_s, 4),
        },
        "structural_information_recovery": rec_res,
        "task_weighted_residual_repair": rep_res,
        "symmetry_residual_and_progressive_portfolio": sym_port_res,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False) + "\n"
    if "/Users/" in serialized or "/Volumes/" in serialized:
        raise RuntimeError("Host-path sanitization check failed in Suite 2 JSON receipt!")
    out_path.write_text(serialized, encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} in {total_wall_s:.2f}s | "
        f"twosided_gain={rep_res['twosided_eym_gain_over_uniform5b_x']}x | "
        f"hybrid_gain={rep_res['hybrid_kl_plus_svd_gain_over_uniform5b_x']}x | "
        f"prog_byte_red={sym_port_res['adaptive_error_portfolio_progressive_0']['feasible_tasks_byte_reduction_vs_6bit_x']}x | "
        f"prog_wall_spd={sym_port_res['adaptive_error_portfolio_progressive_0']['discovery_wall_speedup_vs_fitall_x']}x"
    )


if __name__ == "__main__":
    main()
