"""Phase I `§2..§13 PHASE-I-FOUNDATIONS-PS-AND-LEAN-ADAPTIVE-ADJOINT-SPECTRAL-0`:
Verifies Foundations P–S ledger expansion (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§18–21)
and machine-checks all `10 / 10` Phase I theorems (`PI_CERT_1..PI_CERT_10`: nodal
non-identifiability, domain-guarded relational backward pre-images, continuous `HasRealDerivAt`
tangent-adjoint pairing conservation, discrete 3-step reverse-mode chain-rule duality,
Coifman-Wickerhauser dyadic best-basis DP optimality, classical frame superposition
interference, Laplace-resolvent antiderivative & finite-horizon remainder, imaginary-time
spectral-gap damping vs inverse blowup, quadratic gradient-flow ODE & discrete GD stability,
and unstructured candidate-landscape indistinguishability) in Lean 4 (`v4.33.0-rc2`,
`0` `sorry`, `0` `native_decide`, `#print axioms` audited), alongside fresh re-verification
of all `35 / 35` prior Phase E–H Lean theorems (`45 / 45` total).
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
from llmopt.weightspace.lean_hamiltonian_cert import (  # noqa: E402
    verify_lean_hamiltonian_and_gronwall_suite,
)
from llmopt.weightspace.lean_taylor_cert import (  # noqa: E402
    verify_lean_math_ir_taylor_suite,
)
from llmopt.weightspace.lean_transcendental_symplectic import (  # noqa: E402
    verify_lean_transcendental_symplectic_suite,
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


def run_foundations_ps_numerical_cross_checks() -> dict[str, Any]:
    """Independent high-precision (`mpmath dps = 80`) reference cross-checks
    accompanying Foundations P–S and `PI_CERT_1..PI_CERT_10`."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        # 1. Foundation S Laplace-resolvent scalar identity:
        # int_0^infty exp(-(lam + mu)*tau) dtau == 1 / (lam + mu)
        max_laplace_res = mpmath.mpf("0")
        for lam_s, mu_s in [("0.35", "0.15"), ("2.75", "1.25"), ("12.0", "0.05")]:
            lam = mpmath.mpf(lam_s)
            mu = mpmath.mpf(mu_s)
            quad_val = mpmath.quad(lambda tau: mpmath.exp(-mu * tau) * mpmath.exp(-tau * lam), [0, mpmath.inf])
            exact_val = mpmath.mpf("1") / (lam + mu)
            max_laplace_res = max(max_laplace_res, abs(quad_val - exact_val))

        # 2. Foundation Q dyadic tree cut recurrence C(0)=1, C(L) = 1 + C(L-1)^2:
        c_cuts = [1]
        for _ in range(5):
            c_cuts.append(1 + c_cuts[-1] ** 2)

        # 3. Foundation Q Welch frame coherence lower bound mu >= sqrt((p - m)/(m*(p - 1))):
        p_feat, m_lat = 24, 6
        welch_lb = mpmath.sqrt(mpmath.mpf(p_feat - m_lat) / mpmath.mpf(m_lat * (p_feat - 1)))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 18. Foundation P",
                "## 19. Foundation Q",
                "## 20. Foundation R",
                "## 21. Foundation S",
            ]
        )
        return {
            "foundations_P_to_S_present_in_ledger": foundations_present,
            "max_laplace_resolvent_quad_residual_dps80": float(max_laplace_res),
            "dyadic_tree_cut_counts_L0_to_L5": c_cuts,
            "welch_coherence_lower_bound_p24_m6": round(float(welch_lb), 12),
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_lean_suites() -> dict[str, Any]:
    pi_suite = verify_lean_adaptive_adjoint_spectral_suite(ROOT)
    dp_recheck = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    total_checked = int(
        (pi_suite["num_theorems_checked"] if pi_suite["lean_verified"] else 0)
        + (dp_recheck["num_theorems_checked"] if dp_recheck["lean_verified"] else 0)
        + (trans_recheck["num_theorems_checked"] if trans_recheck["lean_verified"] else 0)
        + (poly_ham_recheck["num_theorems_checked"] if poly_ham_recheck["lean_verified"] else 0)
        + (taylor_recheck["num_theorems_checked"] if taylor_recheck["lean_verified"] else 0)
    )
    return {
        "lean_adaptive_adjoint_spectral_0": pi_suite,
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
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_check = run_foundations_ps_numerical_cross_checks()
    lean_results = run_all_lean_suites()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_I_FOUNDATIONS_PS_AND_LEAN_ADAPTIVE_ADJOINT_SPECTRAL_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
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
        "wall_clock_s": round(wall_s, 3),
        "foundations_ps_cross_checks": foundations_check,
        "lean_verification_suites": lean_results,
    }

    out_path = ROOT / "logs" / "research_2026_12_10i" / "phase_i_foundations_ps_and_lean_adaptive_adjoint0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/45, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
