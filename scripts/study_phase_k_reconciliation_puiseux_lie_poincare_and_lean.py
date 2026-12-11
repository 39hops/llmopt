"""Phase K `PRE-REG PHASE-K-RECONCILIATION-0-PUISEUX-MONODROMY-1-LIE-POINCARE-1-AND-LEAN-67`:
Executes:
  1. Priority-Zero reconciliation checks (`§1`): preservation audit of all `67 / 67`
     prior December JSON receipts (`logs/research_2026_12_02` through `logs/research_2026_12_11j`),
     strictly disjoint `WREC_ORD2` recurrence fit/val verification (`0` index overlap),
     and Foundations X–AA (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§26–29) cross-checks.
  2. `PENDULUM-PUISEUX-MONODROMY-1` (`§2`): exact polynomial cancellation proof,
     70-digit `mpmath` complex quadrature (`|tau_*(g=0)| = 1.14766045787703059266`),
     exponent test (`1/2` vs `2/3` vs odd-sheet codimension-1 holomorphic `1`),
     unbiased logarithmic-derivative Cauchy-Padé exponent recovery (`alpha = 2/3`),
     covering-chart `w = (tau - tau_*)^{1/3}` regularization, and explicit 1-, 2-, 3-loop
     complex ODE `Z_3` monodromy of the full 4D state `(q1, q2, p1, p2)` for BOTH
     `g = 0` and nonzero gravity `g > 0` (`R in {1, 2, 3, 8, 16}`).
  3. `ADAPTIVE-LIE-PADE-STEPPER-0` & `POINCARE-MULTI-RETURN-TANGLE-1` (`§18`).
  4. `LEAN-PHASE-K-PUISEUX-WIDTH-AMGM-QUOTIENT-0`: `12 / 12` new machine-checked Lean 4
     theorems (`PK_CERT_1..PK_CERT_12`) + fresh re-verification of all `55 / 55` prior
     Phase E–J Lean 4 theorems = `67 / 67` total (`0` `sorry`, `0` `native_decide`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mpmath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.lean_adaptive_adjoint_spectral import (  # noqa: E402
    verify_lean_adaptive_adjoint_spectral_suite,
)
from llmopt.weightspace.lean_double_pendulum_symmetry import (  # noqa: E402
    verify_lean_double_pendulum_symmetry_suite,
)
from llmopt.weightspace.lean_generators_width_jepa_lifts import (  # noqa: E402
    verify_lean_phase_j_suite,
)
from llmopt.weightspace.lean_hamiltonian_cert import (  # noqa: E402
    verify_lean_hamiltonian_and_gronwall_suite,
)
from llmopt.weightspace.lean_taylor_cert import (  # noqa: E402
    verify_lean_math_ir_taylor_suite,
)
from llmopt.weightspace.lean_transcendental_symplectic import (  # noqa: E402
    verify_lean_transcendental_symplectic_suite,
)
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    run_adaptive_lie_pade_stepper_study,
    run_pendulum_puiseux_monodromy_study,
    run_poincare_multi_return_tangle_study,
    verify_disjoint_wrec_ord2_recurrence_split,
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "711078538bfdd3a3414288c2174aa241bf43c346"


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


def run_foundations_x_to_aa_and_receipt_preservation_audit() -> dict[str, Any]:
    """Audit all `67 / 67` historical December JSON receipts against `BASELINE_MAIN_SHA`
    and independently cross-check Foundations X–AA (`§§26–29`) in `mpmath` (`dps = 80`)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        # 1. Foundation X polynomial cancellation check at rational/algebraic coordinates:
        c = mpmath.sqrt(2)
        j_val = mpmath.mpf("1.4")
        p1 = (2 - c) * j_val
        p2 = (c - 1) * j_val
        lhs = ((1 + c) * p1 - (2 + c) * p2) ** 2 + (2 - c**2) * ((p1 + p2) ** 2)
        rhs = (3 + 2 * c) * (p1**2 - 2 * c * p1 * p2 + 2 * (p2**2))
        fx_res = float(abs(lhs - rhs))

        # 2. Foundation Y exact d=1 phase-shifted cosine margin check at p = 17 and p = 1024:
        p17 = mpmath.mpf("17")
        m17_closed = 4 * (mpmath.sin(mpmath.pi / p17) ** 2) * (mpmath.sin(mpmath.pi / (2 * p17)) ** 2)
        v0_17 = mpmath.cos(mpmath.pi / (2 * p17))
        v16_17 = mpmath.cos(2 * mpmath.pi * 16 / p17 + mpmath.pi / (2 * p17))
        fy_res = float(abs(m17_closed - ((v0_17 - v16_17) ** 2)))

        # 3. Foundation Z weighted AM-GM distortion ratio check:
        s_sq = [mpmath.mpf("1"), mpmath.mpf("16"), mpmath.mpf("256")]
        am_s = sum(s_sq) / 3
        gm_s = (s_sq[0] * s_sq[1] * s_sq[2]) ** (mpmath.mpf("1") / 3)
        b_bar = mpmath.mpf("4")
        # Optimal continuous bits b_i = b_bar + 0.5 * log2(s_i^2 / gm_s):
        d_unif = sum(si * (mpmath.mpf("2") ** (-2 * b_bar)) for si in s_sq) / 3
        d_opt = sum(
            si * (mpmath.mpf("2") ** (-2 * (b_bar + mpmath.log(si / gm_s, 2) / 2))) for si in s_sq
        ) / 3
        fz_res = float(abs((d_unif / d_opt) - (am_s / gm_s)))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 26. Foundation X",
                "## 27. Foundation Y",
                "## 28. Foundation Z",
                "## 29. Foundation AA",
            ]
        )

        prior_dirs = sorted(
            p for p in (ROOT / "logs").glob("research_2026_12_*") if p.is_dir() and p.name != "research_2026_12_11k"
        )
        prior_files = [f for d in prior_dirs for f in sorted(d.glob("*.json"))]
        diff_proc = subprocess.run(
            ["git", "diff", "--name-only", BASELINE_MAIN_SHA, "--"] + [str(f.relative_to(ROOT)) for f in prior_files],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        modified_prior = [ln for ln in diff_proc.stdout.splitlines() if ln.strip()]

        return {
            "foundations_X_to_AA_present_in_ledger": foundations_present,
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 67 and len(modified_prior) == 0,
            "foundation_X_polynomial_cancellation_residual_dps80": fx_res,
            "foundation_Y_phase_cosine_margin_residual_dps80": fy_res,
            "foundation_Z_amgm_distortion_ratio_residual_dps80": fz_res,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_67_lean_theorems() -> dict[str, Any]:
    pk_suite = verify_lean_phase_k_suite(ROOT)
    pj_recheck = verify_lean_phase_j_suite(ROOT)
    pi_recheck = verify_lean_adaptive_adjoint_spectral_suite(ROOT)
    dp_recheck = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    suites = [pk_suite, pj_recheck, pi_recheck, dp_recheck, trans_recheck, poly_ham_recheck, taylor_recheck]
    total_checked = sum(int(s["num_theorems_checked"]) for s in suites if s["lean_verified"])
    all_standard_axioms = all(bool(s["only_standard_lean_axioms"]) for s in suites)
    all_zero_sorry = all(bool(s["zero_sorry"]) for s in suites)
    all_zero_native_decide = all(bool(s["zero_native_decide"]) for s in suites)

    return {
        "lean_phase_k_puiseux_width_amgm_quotient_0": pk_suite,
        "phase_j_generators_width_jepa_lifts_reverification": {
            "lean_verified": pj_recheck["lean_verified"],
            "num_theorems_checked": pj_recheck["num_theorems_checked"],
            "compile_wall_s": pj_recheck["compile_wall_s"],
            "only_standard_lean_axioms": pj_recheck["only_standard_lean_axioms"],
        },
        "phase_i_adaptive_adjoint_spectral_reverification": {
            "lean_verified": pi_recheck["lean_verified"],
            "num_theorems_checked": pi_recheck["num_theorems_checked"],
            "compile_wall_s": pi_recheck["compile_wall_s"],
            "only_standard_lean_axioms": pi_recheck["only_standard_lean_axioms"],
        },
        "phase_h_double_pendulum_reverification": {
            "lean_verified": dp_recheck["lean_verified"],
            "num_theorems_checked": dp_recheck["num_theorems_checked"],
            "compile_wall_s": dp_recheck["compile_wall_s"],
            "only_standard_lean_axioms": dp_recheck["only_standard_lean_axioms"],
        },
        "phase_g_transcendental_pendulum_reverification": {
            "lean_verified": trans_recheck["lean_verified"],
            "num_theorems_checked": trans_recheck["num_theorems_checked"],
            "compile_wall_s": trans_recheck["compile_wall_s"],
            "only_standard_lean_axioms": trans_recheck["only_standard_lean_axioms"],
        },
        "phase_f_polynomial_hamiltonian_reverification": {
            "lean_verified": poly_ham_recheck["lean_verified"],
            "num_theorems_checked": poly_ham_recheck["num_theorems_checked"],
            "compile_wall_s": poly_ham_recheck["compile_wall_s"],
            "only_standard_lean_axioms": poly_ham_recheck["only_standard_lean_axioms"],
        },
        "phase_e_taylor_reverification": {
            "lean_verified": taylor_recheck["lean_verified"],
            "num_theorems_checked": taylor_recheck["num_theorems_checked"],
            "compile_wall_s": taylor_recheck["compile_wall_s"],
            "only_standard_lean_axioms": taylor_recheck["only_standard_lean_axioms"],
        },
        "all_suites_zero_sorry": all_zero_sorry,
        "all_suites_zero_native_decide": all_zero_native_decide,
        "all_suites_only_standard_lean_axioms": all_standard_axioms,
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_and_receipts = run_foundations_x_to_aa_and_receipt_preservation_audit()
    wrec_disjoint = verify_disjoint_wrec_ord2_recurrence_split()
    puiseux_monodromy = run_pendulum_puiseux_monodromy_study()
    lie_pade_stepper = run_adaptive_lie_pade_stepper_study()
    poincare_multi = run_poincare_multi_return_tangle_study()
    lean_results = run_all_67_lean_theorems()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_K_RECONCILIATION_0_PUISEUX_MONODROMY_1_LIE_POINCARE_1_AND_LEAN_67",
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
            "llmopt/weightspace/puiseux_pendulum_and_lean_k.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "puiseux_pendulum_and_lean_k.py"
            ),
            "llmopt/weightspace/lean_generators_width_jepa_lifts.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_generators_width_jepa_lifts.py"
            ),
            "llmopt/weightspace/lean_adaptive_adjoint_spectral.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_adaptive_adjoint_spectral.py"
            ),
            "llmopt/weightspace/lean_double_pendulum_symmetry.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_double_pendulum_symmetry.py"
            ),
            "llmopt/weightspace/lean_transcendental_symplectic.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_transcendental_symplectic.py"
            ),
            "llmopt/weightspace/lean_hamiltonian_cert.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_hamiltonian_cert.py"
            ),
            "llmopt/weightspace/lean_taylor_cert.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "lean_taylor_cert.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "foundations_x_to_aa_and_receipt_preservation": foundations_and_receipts,
        "priority_zero_disjoint_wrec_ord2_split": wrec_disjoint,
        "pendulum_puiseux_monodromy_1": puiseux_monodromy,
        "adaptive_lie_pade_stepper_0": lie_pade_stepper,
        "poincare_multi_return_tangle_1": poincare_multi,
        "lean_67_formal_verification": lean_results,
    }

    out_dir = ROOT / "logs" / "research_2026_12_11k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_k_reconciliation0_puiseux_monodromy1_lie_poincare1_and_lean67.json"
    txt = json.dumps(payload, indent=2)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/67 | "
        f"z3_all6={puiseux_monodromy['all_6_regimes_z3_verified']}"
    )


if __name__ == "__main__":
    main()
