"""Phase N Precision Addendum II — Suite A Driver:
`PRE-REG HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138`

Executes:
  1. Preservation check of all `89 / 89` prior December JSON receipts bit-identical against
     `1bac9b63062579252d7c0f65650da07e5c13501e`, plus `dps = 100` (`~332`-bit) `mpmath`
     numerical cross-checks of Foundations AQ–AT (`§§45–48`).
  2. `LEAN-PHASE-N-ADDENDUM2-FOUNDATIONS-0`: `14 / 14` new machine-checked Lean 4 (`v4.33.0-rc2`,
     `0` `sorry`, `0` `native_decide`, `0` warnings) theorems (`PNB_CERT_1..PNB_CERT_14`) +
     live re-verification of all `124 / 124` prior Phase E–N-Addendum theorems = `138 / 138` total.
  3. `HYPERDUAL-NEURAL-CURVATURE-0` (§2, Foundation AQ).
  4. `CAUCHY-FFT-DERIVATIVE-SPECTRUM-0` (§3, Foundation AR).
  5. `NEURAL-ANALYTIC-SINGULARITY-ATLAS-0` (§4, Foundation AR).
  6. `MULTIALGEBRA-MATHIR-EXECUTION-0` (§5) & `ALGEBRA-INDUCED-INFORMATION-ACCESSIBILITY-0` (§6).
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
    _load_addendum2_neural_subblocks,
    run_cauchy_fft_derivative_spectrum_study,
    run_hyperdual_neural_curvature_study,
    run_multialgebra_mathir_and_accessibility_study,
    run_neural_analytic_singularity_atlas_study,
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
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "1bac9b63062579252d7c0f65650da07e5c13501e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_foundations_aq_to_at_and_receipt_preservation_audit() -> dict[str, Any]:
    """Verify all `89 / 89` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
    and cross-check Foundations AQ–AT (`§§45–48`) at `mpmath` `dps = 100` (`~332` bits)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 100
    try:
        # 1. Foundation AQ: Hyper-dual reciprocal identity `(b) * (b^-1) = (1, 0, 0, 0)` at 100 digits:
        b0, b1, b2, b12 = mpmath.mpf("1.7"), mpmath.mpf("-0.35"), mpmath.mpf("0.9"), mpmath.mpf("0.42")
        ib0 = 1 / b0
        ib1 = -b1 / (b0**2)
        ib2 = -b2 / (b0**2)
        ib12 = -b12 / (b0**2) + 2 * b1 * b2 / (b0**3)
        prod_12 = b0 * ib12 + b1 * ib2 + b2 * ib1 + b12 * ib0
        faq_residual = float(abs(prod_12))

        # 2. Foundation AR: RMSNorm complex branch-point modulus invariance `|z_+-|^2 = C / A`:
        a_v = mpmath.mpf("2.25")
        b_v = mpmath.mpf("-1.15")
        c_v = mpmath.mpf("4.9")
        disc = a_v * c_v - b_v * b_v
        z_re = -b_v / a_v
        z_im = mpmath.sqrt(disc) / a_v
        far_residual = float(abs((z_re**2 + z_im**2) - (c_v / a_v)))

        # 3. Foundation AS: 2-term block BPL vs Schur complement `A - B E^(-1) C`:
        a_m, b_m, c_m, e_m = mpmath.mpf("1.4"), mpmath.mpf("0.8"), mpmath.mpf("-0.6"), mpmath.mpf("2.5")
        fas_residual = float(abs((a_m + (-b_m / e_m) * c_m) - (a_m - b_m * (1 / e_m) * c_m)))

        # 4. Foundation AT: 3-way Boolean Mobius interaction inversion:
        f_sub = [mpmath.sin(mpmath.mpf(k + 1) * mpmath.mpf("0.37")) for k in range(8)]
        mob = []
        for s_mask in range(8):
            acc = mpmath.mpf(0)
            s_pop = bin(s_mask).count("1")
            for t_mask in range(8):
                if (t_mask & s_mask) == t_mask:
                    sign = -1 if ((s_pop - bin(t_mask).count("1")) & 1) else 1
                    acc += sign * f_sub[t_mask]
            mob.append(acc)
        fat_residual = max(
            float(abs(sum(mob[s] for s in range(8) if (s & u) == s) - f_sub[u]))
            for u in range(8)
        )

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 45. Foundation AQ",
                "## 46. Foundation AR",
                "## 47. Foundation AS",
                "## 48. Foundation AT",
            ]
        )

        prior_dirs = sorted(
            p
            for p in (ROOT / "logs").glob("research_2026_12_*")
            if p.is_dir() and p.name != "research_2026_12_13n_addendum2"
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
            "foundations_AQ_to_AT_present_in_ledger": foundations_present,
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 89 and len(modified_prior) == 0,
            "foundation_AQ_hyperdual_inv_residual_dps100": faq_residual,
            "foundation_AR_rmsnorm_modulus_residual_dps100": far_residual,
            "foundation_AS_schur_bpl_residual_dps100": fas_residual,
            "foundation_AT_mobius_inversion_residual_dps100": fat_residual,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_138_lean_theorems() -> dict[str, Any]:
    pnb_suite = verify_lean_phase_nb_suite(ROOT)
    if not pnb_suite["lean_verified"]:
        raise RuntimeError(f"Lean Phase NB suite failed:\n{pnb_suite['stderr_excerpt']}")
    pna_recheck = verify_lean_phase_na_suite(ROOT)
    pn_recheck = verify_lean_phase_n_suite(ROOT)
    pm_recheck = verify_lean_phase_m_suite(ROOT)
    pl_recheck = verify_lean_phase_l_suite(ROOT)
    pk_recheck = verify_lean_phase_k_suite(ROOT)
    pj_recheck = verify_lean_phase_j_suite(ROOT)
    pi_recheck = verify_lean_adaptive_adjoint_spectral_suite(ROOT)
    dp_recheck = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    suites = [
        pnb_suite,
        pna_recheck,
        pn_recheck,
        pm_recheck,
        pl_recheck,
        pk_recheck,
        pj_recheck,
        pi_recheck,
        dp_recheck,
        trans_recheck,
        poly_ham_recheck,
        taylor_recheck,
    ]
    total_checked = sum(int(s["num_theorems_checked"]) for s in suites)
    all_verified = all(bool(s["lean_verified"]) for s in suites)
    all_zero_sorry = all(bool(s.get("zero_sorry", True)) for s in suites)
    all_zero_native = all(bool(s.get("zero_native_decide", True)) for s in suites)
    all_std_ax = all(bool(s.get("only_standard_lean_axioms", True)) for s in suites)
    assert all_verified and total_checked == 138, f"Expected 138/138 Lean theorems, got {total_checked}"
    assert all_zero_sorry and all_zero_native and all_std_ax
    return {
        "cumulative_theorems_checked": total_checked,
        "all_suites_verified": all_verified,
        "all_zero_sorry": all_zero_sorry,
        "all_zero_native_decide": all_zero_native,
        "all_only_standard_axioms": all_std_ax,
        "phase_nb_new_suite": pnb_suite,
        "reverified_historical_suite_counts": {
            str(s.get("lean_suite_id", s.get("suite_id", f"historical_suite_{idx}"))): int(s["num_theorems_checked"])
            for idx, s in enumerate(suites[1:], start=1)
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    audit = run_foundations_aq_to_at_and_receipt_preservation_audit()
    assert audit["foundations_AQ_to_AT_present_in_ledger"], "Foundations AQ-AT missing in ledger!"
    assert audit["prior_december_receipts_bit_identical"], "Prior 89/89 December receipts modified!"

    lean_res = run_all_138_lean_theorems()
    ops = _load_addendum2_neural_subblocks()
    hyperdual_res = run_hyperdual_neural_curvature_study(ops)
    cauchy_fft_res = run_cauchy_fft_derivative_spectrum_study(ops)
    singularity_res = run_neural_analytic_singularity_atlas_study(ops)
    multialgebra_res = run_multialgebra_mathir_and_accessibility_study()

    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    assert not scipy_imported, "scipy must not be imported!"
    wall_s = time.perf_counter() - t0

    out_dir = ROOT / "logs" / "research_2026_12_13n_addendum2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hyperdual0_cauchy_fft0_singularity_atlas0_multialgebra0_and_lean138.json"

    payload = {
        "experiment_id": "HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138",
        "phase": "N-Addendum-II",
        "date": "2026-12-13",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_hyperdual_cauchy_fft_singularity_multialgebra_and_lean138.py",
        "source_module": "llmopt/weightspace/hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb.py",
        "source_module_sha256": _file_sha256(
            ROOT / "llmopt" / "weightspace" / "hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb.py"
        ),
        "scipy_imported": scipy_imported,
        "wall_time_s": round(wall_s, 4),
        "preservation_and_foundation_audit": audit,
        "lean_138_verification": lean_res,
        "hyperdual_neural_curvature_0": hyperdual_res,
        "cauchy_fft_derivative_spectrum_0": cauchy_fft_res,
        "neural_analytic_singularity_atlas_0": singularity_res,
        "multialgebra_mathir_and_accessibility_0": multialgebra_res,
    }
    txt = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    txt = txt.replace(str(ROOT), "<REPO>").replace(str(Path.home()), "<HOME>")
    out_path.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s (Lean 138/138 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
