"""Phase O — Suite 1 Driver:
`PRE-REG PHASE-O-SUITE-1-RECONCILIATION-GENERAL-BPL-MOD3-HARDENED-AND-LEAN-158`

Executes:
  1. Preservation check of all `91 / 91` prior December JSON receipts bit-identical against
     `a9ca014fdce00e05285d026c84d6cad18ab5ded8`, plus `dps = 100` (`~332`-bit) `mpmath`
     numerical cross-checks of Foundations AU–AZ (`§§49–54`).
  2. `LEAN-PHASE-O-FOUNDATIONS-0`: `20 / 20` new machine-checked Lean 4 (`v4.33.0-rc2`,
     `0` `sorry`, `0` `native_decide`, `0` warnings, per-theorem `#print axioms` count verified)
     theorems (`PO_CERT_1..PO_CERT_20`) + live re-verification of all `138 / 138` prior Phase E–NB
     theorems = `158 / 158` cumulative theorems.
  3. Hardened Standalone `WCRT\x01` Modulo-3 Certificate Qualification (`§3.1`: explicit `Fraction`
     `G(0,0,0,0) == 0` check, explicit `rank_Q == 5` cone pointedness, direct `R^5` ray-free Stage-1
     Caratheodory Farkas verification across `1,056 / 1,056` quadrant cones, and `12 / 12`
     adversarial certificate mutations rejected).
  4. Quantitative Ambient-vs-Reduced Homological Perturbation Accounting Reconciliation (`§3.5`).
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

from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (  # noqa: E402
    verify_lean_phase_na_suite,
)
from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (  # noqa: E402
    verify_lean_phase_m_suite,
)
from llmopt.weightspace.hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb import (  # noqa: E402
    verify_lean_phase_nb_suite,
)
from llmopt.weightspace.kl_puiseux_and_lean_l import (  # noqa: E402
    verify_lean_phase_l_suite,
)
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
from llmopt.weightspace.mod3_replay_functional_rd_fisher_and_lean_n import (  # noqa: E402
    verify_lean_phase_n_suite,
)
from llmopt.weightspace.phase_o_reconciliation_general_bpl_and_lean158 import (  # noqa: E402
    run_hardened_mod3_qualification_study,
    run_hpt_ambient_vs_reduced_accounting_reconciliation,
    verify_lean_phase_o_suite,
)
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "a9ca014fdce00e05285d026c84d6cad18ab5ded8"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_foundations_au_to_az_and_receipt_preservation_audit() -> dict[str, Any]:
    """Verify all `91 / 91` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
    and cross-check Foundations AU–AZ (`§§49–54`) at `mpmath` `dps = 100` (`~332` bits)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 100
    try:
        # 1. Foundation AU: `(1 + del * h) * (1 - del * (1 + h * del)^(-1) * h) == I` on 2x2 noncommuting matrices:
        h_m = mpmath.matrix([["0.3", "-0.2"], ["0.5", "0.1"]])
        del_m = mpmath.matrix([["0.4", "0.7"], ["-0.3", "0.2"]])
        i2 = mpmath.eye(2)
        psi_m = (i2 + h_m * del_m) ** -1
        phi_m = i2 - del_m * psi_m * h_m
        fau_prod = (i2 + del_m * h_m) * phi_m - i2
        fau_residual = float(max(abs(fau_prod[r, c]) for r in range(2) for c in range(2)))

        # 2. Foundation AV: Global argmax exclusion margin soundness:
        yhat0, eps0 = mpmath.mpf("3.14159"), mpmath.mpf("0.0005")
        yhat1, eps1 = mpmath.mpf("3.13900"), mpmath.mpf("0.0008")
        fav_gap_positive = bool((yhat0 - eps0) > (yhat1 + eps1))

        # 3. Foundation AW: Schur complement terminal preservation `i_T = (L_TT - L_TI L_II^-1 L_IT) v_T`:
        l_tt = mpmath.matrix([["3.0", "-1.0"], ["-1.0", "4.0"]])
        l_ti = mpmath.matrix([["-1.0", "-1.0"], ["0.0", "-2.0"]])
        l_it = l_ti.T
        l_ii = mpmath.matrix([["5.0", "-1.0"], ["-1.0", "6.0"]])
        vt = mpmath.matrix([["1.7"], ["-0.9"]])
        vi = -(l_ii**-1) * l_it * vt
        it_full = l_tt * vt + l_ti * vi
        it_schur = (l_tt - l_ti * (l_ii**-1) * l_it) * vt
        faw_residual = float(max(abs(it_full[r, 0] - it_schur[r, 0]) for r in range(2)))

        # 4. Foundation AX: Hierarchical chain telescoping `(H_Z3 - H_X) == (H_Z1 - H_X) + (H_Z2 - H_Z1) + (H_Z3 - H_Z2)`:
        hx, hz1, hz2, hz3 = mpmath.mpf("0.12"), mpmath.mpf("0.48"), mpmath.mpf("1.19"), mpmath.mpf("2.05")
        fax_residual = float(abs((hz3 - hx) - ((hz1 - hx) + (hz2 - hz1) + (hz3 - hz2))))

        # 5. Foundation AY: Noncommutative matrix hyper-dual associativity `(AB)C == A(BC)` in eps1*eps2:
        a0, a1, a2, a12 = h_m, del_m, mpmath.matrix([["0.2", "0.1"], ["-0.4", "0.3"]]), mpmath.eye(2) * mpmath.mpf("0.1")
        b0, b1, b2, b12 = del_m, mpmath.matrix([["-0.1", "0.6"], ["0.2", "0.4"]]), h_m, mpmath.eye(2) * mpmath.mpf("-0.2")
        c0, c1, c2, c12 = mpmath.matrix([["0.7", "-0.3"], ["0.1", "0.5"]]), h_m, del_m, mpmath.eye(2) * mpmath.mpf("0.3")
        ab0 = a0 * b0
        ab1 = a0 * b1 + a1 * b0
        ab2 = a0 * b2 + a2 * b0
        ab12 = a12 * b0 + a1 * b2 + a2 * b1 + a0 * b12
        lhs12 = ab12 * c0 + ab1 * c2 + ab2 * c1 + ab0 * c12
        bc0 = b0 * c0
        bc1 = b0 * c1 + b1 * c0
        bc2 = b0 * c2 + b2 * c0
        bc12 = b12 * c0 + b1 * c2 + b2 * c1 + b0 * c12
        rhs12 = a12 * bc0 + a1 * bc2 + a2 * bc1 + a0 * bc12
        fay_residual = float(max(abs(lhs12[r, c] - rhs12[r, c]) for r in range(2) for c in range(2)))

        # 6. Foundation AZ: RMSNorm radial vs tangential Jacobian norm ratio `(d*eps / (||x||^2 + d*eps))`:
        nx2, d_dim, eps_n = mpmath.mpf("24.0"), mpmath.mpf("256"), mpmath.mpf("1e-6")
        s_rms = mpmath.sqrt(nx2 / d_dim + eps_n)
        df_par = 1 / s_rms - nx2 / (d_dim * s_rms**3)
        df_perp = 1 / s_rms
        faz_residual = float(abs(df_par - (d_dim * eps_n / (nx2 + d_dim * eps_n)) * df_perp))
    finally:
        mpmath.mp.dps = old_dps

    ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
    foundations_present = all(
        tag in ledger_text
        for tag in (
            "## 49. Foundation AU",
            "## 50. Foundation AV",
            "## 51. Foundation AW",
            "## 52. Foundation AX",
            "## 53. Foundation AY",
            "## 54. Foundation AZ",
        )
    )

    prior_files = sorted(
        p
        for p in (ROOT / "logs").glob("research_2026_12_*/*.json")
        if p.parent.name != "research_2026_12_14o"
    )
    diff_out = subprocess.check_output(
        ["git", "diff", "--name-only", BASELINE_MAIN_SHA, "--", "logs/"],
        cwd=str(ROOT),
        text=True,
    ).strip()
    modified_prior = [
        ln for ln in diff_out.splitlines() if ln and not ln.startswith("logs/research_2026_12_14o/")
    ]
    return {
        "foundations_AU_to_AZ_present_in_ledger": foundations_present,
        "prior_december_receipts_count": len(prior_files),
        "prior_december_receipts_modified_count": len(modified_prior),
        "prior_december_receipts_bit_identical": len(prior_files) == 91 and len(modified_prior) == 0,
        "foundation_AU_noncomm_bpl_phi_residual_dps100": fau_residual,
        "foundation_AV_global_argmax_margin_verified": fav_gap_positive,
        "foundation_AW_resistor_schur_residual_dps100": faw_residual,
        "foundation_AX_hierarchical_chain_residual_dps100": fax_residual,
        "foundation_AY_matrix_hyperdual_assoc_residual_dps100": fay_residual,
        "foundation_AZ_rmsnorm_radial_tangential_residual_dps100": faz_residual,
    }


def run_all_158_lean_suites() -> dict[str, Any]:
    """Compile and verify `LEAN-PHASE-O-FOUNDATIONS-0` (`20` new theorems) plus live
    re-verification of all `138` historical Phase E–NB theorems = `158 / 158` cumulative!"""
    po = verify_lean_phase_o_suite(ROOT)
    historical = [
        verify_lean_phase_nb_suite(ROOT),
        verify_lean_phase_na_suite(ROOT),
        verify_lean_phase_n_suite(ROOT),
        verify_lean_phase_m_suite(ROOT),
        verify_lean_phase_l_suite(ROOT),
        verify_lean_phase_k_suite(ROOT),
        verify_lean_phase_j_suite(ROOT),
        verify_lean_adaptive_adjoint_spectral_suite(ROOT),
        verify_lean_double_pendulum_symmetry_suite(ROOT),
        verify_lean_transcendental_symplectic_suite(ROOT),
        verify_lean_hamiltonian_and_gronwall_suite(ROOT),
        verify_lean_math_ir_taylor_suite(ROOT),
    ]
    all_suites = [po, *historical]
    total_checked = sum(int(s.get("num_theorems_checked", 0)) for s in all_suites)
    all_ok = all(bool(s.get("lean_verified", False)) for s in all_suites)
    all_no_sorry = all(bool(s.get("zero_sorry", False)) for s in all_suites)
    all_no_native = all(bool(s.get("zero_native_decide", False)) for s in all_suites)
    all_std_ax = all(bool(s.get("only_standard_lean_axioms", False)) for s in all_suites)
    return {
        "cumulative_theorems_checked": total_checked,
        "all_suites_verified": all_ok and total_checked == 158,
        "all_zero_sorry": all_no_sorry,
        "all_zero_native_decide": all_no_native,
        "all_only_standard_axioms": all_std_ax,
        "phase_o_new_suite": po,
        "reverified_historical_suite_counts": {
            s.get("lean_suite_id", s.get("suite_id", f"historical_suite_{idx}")): int(
                s.get("num_theorems_checked", 0)
            )
            for idx, s in enumerate(historical, start=1)
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    pres = run_foundations_au_to_az_and_receipt_preservation_audit()
    assert pres["foundations_AU_to_AZ_present_in_ledger"], "Foundations AU-AZ missing in ledger!"
    assert pres["prior_december_receipts_bit_identical"], f"Prior December receipt drift: {pres}"

    lean158 = run_all_158_lean_suites()
    if not lean158["all_suites_verified"]:
        raise RuntimeError(
            f"Lean 158 verification failed: {json.dumps(lean158['phase_o_new_suite'], indent=2)}"
        )

    mod3_hardened = run_hardened_mod3_qualification_study(ROOT)
    assert mod3_hardened["all_12_adversarial_mutations_rejected"], "Adversarial Mod-3 mutation escaped!"
    assert mod3_hardened["direct_R5_ray_free_stage1_farkas"]["all_stage1_ray_free_R5_duals_exact"]

    hpt_reconcil = run_hpt_ambient_vs_reduced_accounting_reconciliation()
    assert hpt_reconcil["dense_ambient_bpl_exact_betti_matches"] == 32

    mod_path = ROOT / "llmopt" / "weightspace" / "phase_o_reconciliation_general_bpl_and_lean158.py"
    receipt: dict[str, Any] = {
        "experiment_id": "PHASE-O-RECONCILIATION-0-GENERAL-BPL-1-MOD3-HARDENED-1-AND-LEAN-158",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_phase_o_reconciliation_general_bpl_and_lean158.py",
        "source_module": "llmopt/weightspace/phase_o_reconciliation_general_bpl_and_lean158.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "preservation_and_foundation_audit": pres,
        "lean_158_verification": lean158,
        "hardened_mod3_qualification_1": mod3_hardened,
        "hpt_ambient_vs_reduced_reconciliation_1": hpt_reconcil,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_o_reconciliation0_general_bpl1_mod3_hardened1_and_lean158.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O1 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Lean {lean158['cumulative_theorems_checked']}/158, Mod3 {mod3_hardened['adversarial_mutations_rejected']}/12 muts)"
    )


if __name__ == "__main__":
    main()
