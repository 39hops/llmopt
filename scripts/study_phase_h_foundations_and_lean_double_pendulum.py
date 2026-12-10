"""Phase H `§14 PHASE-H-FOUNDATIONS-LO-AND-LEAN-DOUBLE-PENDULUM-0`:
Verifies Foundations L–O ledger expansion and machine-checks all `10 / 10` Phase H
double-pendulum, guarded quotient-rule Fréchet, zero-gravity `J = p1 + p2` conservation,
relative-coordinate energy reduction, separatrix vs stationary-arm ray distinctness,
spatial parity vs time-reversal, parity-split Koopman sector commutation, complex
mass-matrix singularity locus `Delta = k*pi +/- i*log(sqrt(2)+1)`, holomorphic Schwarz
conjugation equivariance, and third-order complex-step theorems in Lean 4 (`v4.33.0-rc2`,
`0` `sorry`, `0` `native_decide`), alongside fresh re-verification of all `25 / 25`
prior transcendental pendulum, polynomial Hamiltonian/Grönwall, and Taylor-model theorems
(`35 / 35` total).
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

from llmopt.weightspace.lean_double_pendulum_symmetry import (  # noqa: E402
    verify_lean_double_pendulum_symmetry_suite,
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

BASELINE_MAIN_SHA = "86a45e2ccfd76f17400ce6729d9995c82c864192"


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


def run_foundations_lo_numerical_cross_checks() -> dict[str, Any]:
    """Independent high-precision (`mpmath dps = 80`) reference cross-checks
    accompanying Foundations L–O and `DP_CERT_1..DP_CERT_10`."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        sqrt2 = mpmath.sqrt(2)
        beta_star = mpmath.acosh(sqrt2)
        beta_log = mpmath.log(sqrt2 + 1)
        beta_diff = abs(beta_star - beta_log)

        # Verify 2 - cos(k*pi +/- i*beta_star)^2 == 0 across k in {-2, -1, 0, 1, 2}:
        max_complex_pole_res = mpmath.mpf("0")
        for k in (-2, -1, 0, 1, 2):
            for sgn in (-1, 1):
                z = mpmath.mpf(k) * mpmath.pi + mpmath.mpc(0, sgn * beta_star)
                res = abs(2 - mpmath.cos(z) ** 2)
                if res > max_complex_pole_res:
                    max_complex_pole_res = res

        # Verify relative-coordinate energy reduction E = (D/(2*I))*Delta_dot^2 + J^2/(2*I)
        # and general-Delta separatrix ray formula:
        max_rel_energy_res = mpmath.mpf("0")
        max_gen_sep_res = mpmath.mpf("0")
        for q1_f, q2_f, p1_f, p2_f in [
            ("0.37", "-0.81", "2.35", "-1.15"),
            ("1.24", "0.19", "-3.10", "4.40"),
            ("0.0", "0.0", "1.50", "6.00"),
            ("1.57079632679", "0.0", "-4.0", "1.0"),
        ]:
            q1 = mpmath.mpf(q1_f)
            q2 = mpmath.mpf(q2_f)
            p1 = mpmath.mpf(p1_f)
            p2 = mpmath.mpf(p2_f)
            c = mpmath.cos(q1 - q2)
            det_d = 2 - c**2
            inertia = 3 + 2 * c
            j_ang = p1 + p2
            h0 = (p1**2 - 2 * c * p1 * p2 + 2 * p2**2) / (2 * det_d)
            delta_dot = ((1 + c) * p1 - (2 + c) * p2) / det_d
            e_red = (det_d / (2 * inertia)) * (delta_dot**2) + (j_ang**2) / (2 * inertia)
            max_rel_energy_res = max(max_rel_energy_res, abs(h0 - e_red))

            # Construct exact separatrix ray for this c = cos(q1 - q2):
            # (1+c)*p1 - (2+c)*p2 = +/- sqrt(2*(1+c)*(2-c^2)) * (p1 + p2)
            alpha = mpmath.sqrt(2 * (1 + c) * det_d)
            for sgn in (-1, 1):
                # Solve linear relation for p2 given p1 = 1:
                # ((1+c) - sgn*alpha)*1 = ((2+c) + sgn*alpha)*p2_sep
                p1_s = mpmath.mpf("1")
                den_s = (2 + c) + sgn * alpha
                if abs(den_s) > mpmath.mpf("1e-30"):
                    p2_s = ((1 + c) - sgn * alpha) / den_s
                    h0_s = (p1_s**2 - 2 * c * p1_s * p2_s + 2 * p2_s**2) / (2 * det_d)
                    j_s = p1_s + p2_s
                    max_gen_sep_res = max(max_gen_sep_res, abs(h0_s - (j_s**2) / 2))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 14. Foundation L",
                "## 15. Foundation M",
                "## 16. Foundation N",
                "## 17. Foundation O",
            ]
        )
        return {
            "foundations_L_to_O_present_in_ledger": foundations_present,
            "arcosh_sqrt2_value_15dp": round(float(beta_star), 15),
            "arcosh_vs_log_sqrt2_plus_1_abs_diff": float(beta_diff),
            "max_complex_mass_pole_residual_dps80": float(max_complex_pole_res),
            "max_relative_energy_reduction_residual_dps80": float(max_rel_energy_res),
            "max_general_angle_separatrix_ray_residual_dps80": float(max_gen_sep_res),
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_lean_suites() -> dict[str, Any]:
    dp_suite = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    total_checked = int(
        (dp_suite["num_theorems_checked"] if dp_suite["lean_verified"] else 0)
        + (trans_recheck["num_theorems_checked"] if trans_recheck["lean_verified"] else 0)
        + (poly_ham_recheck["num_theorems_checked"] if poly_ham_recheck["lean_verified"] else 0)
        + (taylor_recheck["num_theorems_checked"] if taylor_recheck["lean_verified"] else 0)
    )
    return {
        "lean_double_pendulum_complex_symmetry_0": dp_suite,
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
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_check = run_foundations_lo_numerical_cross_checks()
    lean_results = run_all_lean_suites()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_H_FOUNDATIONS_LO_AND_LEAN_DOUBLE_PENDULUM_COMPLEX_SYMMETRY_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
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
        "wall_clock_s": round(wall_s, 3),
        "foundations_lo_cross_checks": foundations_check,
        "lean_verification_suites": lean_results,
    }

    out_path = ROOT / "logs" / "research_2026_12_10h" / "phase_h_foundations_lo_and_lean_double_pendulum0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/35, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
