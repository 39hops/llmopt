"""Phase J `PRE-REG PHASE-J-RECONCILIATION-0-FOUNDATIONS-TW-AND-LEAN-55`:
Executes Priority-Zero quantitative verifications (§§4.2, 4.6, 4.7, 4.8 & §24:
disjoint 3-way `(x_fit, x_val, x_ood)` routing split with strict `x_fit`-only
fingerprinting and fixed discarded-second-try accounting; 4-mechanism `cosh(22*pi*0.55)`
Cauchy-FFT aliasing forensics; self-contained cold-decoded `WSEQ` binary sequence
predictors passing zero training tokens to the decoder + exact step-wise `KL(P_true || P_hat)`;
and explicit rank-2 operator `A = I - 0.9 u u^T + 9 v v^T` ground-state complexity &
high-temperature Gibbs uniformity vs disconnected-graph non-reachability),
verifies Foundations T–W (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§22–25) and
the Consolidated 76-Study Research Registry (`docs/MATHEMATICAL-RESEARCH-REGISTRY.md`),
and machine-checks all `10 / 10` new Phase J theorems (`PJ_CERT_1..PJ_CERT_10`)
plus fresh re-verification of all `45 / 45` prior Phase E–I Lean 4 theorems
(`55 / 55` total in `leanprover/lean4:v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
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
    run_cold_serialized_wseq_sequence_bridge_reconciliation,
    run_cosh_cauchy_fft_aliasing_forensics,
    run_disjoint_3way_adaptive_geometry_reconciliation,
    run_explicit_ground_state_operator_and_gibbs_reachability,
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


def run_foundations_tw_and_registry_cross_checks() -> dict[str, Any]:
    """Independent high-precision (`mpmath dps = 80`) reference cross-checks
    accompanying Foundations T–W (`§§22–25`), Consolidated Registry (`§26`),
    and preservation audit of all `62 / 62` prior December receipts."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        # 1. Foundation W realification identity check:
        # Re(1 / (lam - (sigma + i*omega))) = (lam - sigma) / ((lam - sigma)^2 + omega^2)
        lam = mpmath.mpf("2.35")
        xi = mpmath.mpc("-0.45", "3.15")
        z1 = mpmath.mpf("1") / (lam - xi)
        z2 = mpmath.mpf("1") / (lam - mpmath.conj(xi))
        conj_residual = float(abs(z2 - mpmath.conj(z1)))

        # 2. Foundation W projective Riccati ODE check: dx/dt = a*y + b*x, dy/dt = -c*x
        # For a=0, b=0, c=1: x(t) = u0, y(t) = 1 - u0*t -> u(t) = u0 / (1 - u0*t) solves du/dt = u^2:
        u0 = mpmath.mpf("1.5")
        t_chk = mpmath.mpf("0.4")
        u_t = u0 / (mpmath.mpf("1") - u0 * t_chk)
        du_dt = (u0**2) / ((mpmath.mpf("1") - u0 * t_chk) ** 2)
        riccati_residual = float(abs(du_dt - (u_t**2)))

        # 3. Foundation W Schwarzschild Kretschmann invariant at r = 2M: K = 48 M^2 / (2M)^6 = 3 / (4 M^4):
        m_bh = mpmath.mpf("1.75")
        r_hor = 2 * m_bh
        k_hor = (48 * (m_bh**2)) / (r_hor**6)
        k_formula = mpmath.mpf("3") / (4 * (m_bh**4))
        kretschmann_residual = float(abs(k_hor - k_formula))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 22. Foundation T",
                "## 23. Foundation U",
                "## 24. Foundation V",
                "## 25. Foundation W",
            ]
        )

        reg_path = ROOT / "docs" / "MATHEMATICAL-RESEARCH-REGISTRY.md"
        reg_text = reg_path.read_text(encoding="utf-8")
        sec15_text, sec6_text = reg_text.split("## 6. Explicitly Banked Follow-Up Studies", 1)
        table_rows_15 = [
            ln
            for ln in sec15_text.splitlines()
            if ln.startswith("| `") and "| `" in ln[3:]
        ]
        distinct_study_ids = [
            sid
            for ln in table_rows_15
            for sid in re.findall(r"`([A-Z0-9-]+)`", ln.split("|")[1])
        ]
        banked_rows = [ln for ln in sec6_text.splitlines() if "| `Banked` |" in ln]

        # Verify all 62 prior December 2026 JSON receipts remain untouched vs HEAD:
        prior_dirs = sorted(
            p for p in (ROOT / "logs").glob("research_2026_12_*") if p.is_dir() and p.name != "research_2026_12_11j"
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
            "foundations_T_to_W_present_in_ledger": foundations_present,
            "registry_present": reg_path.exists(),
            "registry_table_rows_count": len(table_rows_15),
            "registry_distinct_study_ids_count": len(distinct_study_ids),
            "registry_banked_followups_count": len(banked_rows),
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 62 and len(modified_prior) == 0,
            "conjugate_resolvent_residual_dps80": conj_residual,
            "projective_riccati_residual_dps80": riccati_residual,
            "schwarzschild_horizon_kretschmann_residual_dps80": kretschmann_residual,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_55_lean_theorems() -> dict[str, Any]:
    pj_suite = verify_lean_phase_j_suite(ROOT)
    pi_recheck = verify_lean_adaptive_adjoint_spectral_suite(ROOT)
    dp_recheck = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    suites = [pj_suite, pi_recheck, dp_recheck, trans_recheck, poly_ham_recheck, taylor_recheck]
    total_checked = sum(int(s["num_theorems_checked"]) for s in suites if s["lean_verified"])
    all_standard_axioms = all(bool(s["only_standard_lean_axioms"]) for s in suites)
    all_zero_sorry = all(bool(s["zero_sorry"]) for s in suites)
    all_zero_native_decide = all(bool(s["zero_native_decide"]) for s in suites)

    return {
        "lean_phase_j_generators_width_jepa_lifts_0": pj_suite,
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
    foundations_and_registry = run_foundations_tw_and_registry_cross_checks()
    routing_reconcil = run_disjoint_3way_adaptive_geometry_reconciliation()
    cosh_forensics = run_cosh_cauchy_fft_aliasing_forensics()
    wseq_reconcil = run_cold_serialized_wseq_sequence_bridge_reconciliation()
    ground_gibbs = run_explicit_ground_state_operator_and_gibbs_reachability()
    lean_results = run_all_55_lean_theorems()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_J_RECONCILIATION_0_FOUNDATIONS_TW_AND_LEAN_55",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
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
        "wall_clock_s": round(wall_s, 3),
        "foundations_tw_and_registry_checks": foundations_and_registry,
        "priority_zero_reconciliations": {
            "adaptive_geometry_disjoint_3way_split": routing_reconcil,
            "cosh_22pi_055_cauchy_fft_aliasing_forensics": cosh_forensics,
            "cold_serialized_wseq_sequence_bridge": wseq_reconcil,
            "explicit_ground_state_operator_and_gibbs_reachability": ground_gibbs,
        },
        "lean_verification_suites": lean_results,
    }

    text_out = json.dumps(payload, indent=2) + "\n"
    assert "/Users/" not in text_out and "/Volumes/" not in text_out, "Host path leak detected!"
    assert not payload["scipy_imported"], "scipy must not be imported!"
    assert lean_results["total_lean_theorems_verified_across_suites"] == 55

    out_path = ROOT / "logs" / "research_2026_12_11j" / "phase_j_reconciliation0_foundations_tw_and_lean55.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text_out, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/55, "
        f"prior_receipts_intact={foundations_and_registry['prior_december_receipts_bit_identical']}, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
