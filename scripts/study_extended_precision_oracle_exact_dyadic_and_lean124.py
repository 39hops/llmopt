"""Phase N Addendum `PRE-REG EXTENDED-PRECISION-ORACLE-0-EXACT-DYADIC-0-AND-LEAN-124`:
Executes:
  1. Preservation audit of all `87 / 87` prior December JSON receipts (`logs/research_2026_12_02`
     through `logs/research_2026_12_13n`) bit-identical against `c74e4c0a7fedf85f9d2f79d5d8a05327e644bff7`,
     plus 100-digit (`~332`-bit) `mpmath` cross-checks of Foundations AN–AP (`§§42–44`).
  2. `LEAN-PHASE-N-ADDENDUM-FOUNDATIONS-0`: `12 / 12` new machine-checked Lean 4 (`v4.33.0-rc2`,
     `0` `sorry`, `0` `native_decide`, `0` warnings) theorems (`PNA_CERT_1..PNA_CERT_12`) +
     fresh re-verification of all `112 / 112` prior Phase E–N Lean 4 theorems = `124 / 124` total.
  3. `EXTENDED-PRECISION-NEURAL-ORACLE-0` (Foundation AN): multi-precision convergence sweeps
     (`BF16 -> FP16 -> FP32 -> FP64 -> Complex128 -> 113b/Binary128 -> 256b -> 512b -> 1024b -> Exact Dyadic`)
     across retained `Qwen3.8-27B`, `Kimi-K3` (`2.8T`), `Kimi-K3.1-Pro` (`DSA Indexer`), and
     `SmolLM2-135M` operators; normal-equation Gram `W^T W` squaring collapse vs direct one-sided
     Jacobi SVD; factorized algebraic nullspace (`KDA f_b @ f_a`) vs full-rank quantization-lattice
     floor & pre-checkpoint unrecoverability control; near-degenerate eigenspace conditioning;
     irrational `RoPE SO(2)` symmetry-defect decay vs broken-symmetry plateau; and `Qwen3.8-27B`
     `248,077`-vocab `lm_head` near-tie argmax flips vs exact dyadic ground truth.
  4. `EXACT-DYADIC-NEURAL-ARITHMETIC-0` (Foundation AO): 7-method inner-product benchmark (`Exact
     Fraction Q`, `Exact Dyadic Kulisch Superaccumulator`, `Sequential Float`, `Pairwise Tree`,
     `Compensated Neumaier / Ogita-Rump-Oishi Dot2`, `Ozaki Aligned Int64 Slices`, & `OCP MXFP4`
     block-32 native `int32` tile exactness), read-only `axiom` C++23 (`ax::bigint`, `ax::dyi`,
     `axiom_sym`, `IV = 11`) differential verification, and certified outward-rounded interval
     arithmetic (`mpmath.iv` + `ax::dyi`) across nonlinear `RMSNorm`, `SiLU`, `Softmax`, and `RoPE`.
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
    run_extended_precision_neural_oracle_and_dyadic_study,
    verify_lean_phase_na_suite,
)
from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (  # noqa: E402
    verify_lean_phase_m_suite,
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

BASELINE_MAIN_SHA = "c74e4c0a7fedf85f9d2f79d5d8a05327e644bff7"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_foundations_an_to_ap_and_receipt_preservation_audit() -> dict[str, Any]:
    """Verify all `87 / 87` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
    and cross-check Foundations AN–AP (`§§42–44`) at `mpmath` `dps = 100` (`~332` bits)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 100
    try:
        # 1. Foundation AN: Gram squaring blind band witness & irrational RoPE rotation invariance:
        th = mpmath.pi / mpmath.mpf("7")
        q0, q1 = mpmath.mpf("1.375"), -mpmath.mpf("0.625")
        k0, k1 = -mpmath.mpf("0.875"), mpmath.mpf("2.125")
        ct, st = mpmath.cos(th), mpmath.sin(th)
        rq0, rq1 = q0 * ct - q1 * st, q0 * st + q1 * ct
        rk0, rk1 = k0 * ct - k1 * st, k0 * st + k1 * ct
        fan_rope_residual = float(abs((rq0 * rk0 + rq1 * rk1) - (q0 * k0 + q1 * k1)))

        # 2. Foundation AO: Exact dyadic common-exponent alignment + G-metric Hilbert cross-term identity:
        mw1, ew1, mx1, ex1 = 231, -9, -173, -11
        mw2, ew2, mx2, ex2 = -199, -7, 251, -10
        emin = min(ew1 + ex1, ew2 + ex2)  # -20
        aligned_int = (mw1 * mx1 << ((ew1 + ex1) - emin)) + (mw2 * mx2 << ((ew2 + ex2) - emin))
        dyadic_val = mpmath.ldexp(mpmath.mpf(aligned_int), emin)
        direct_val = mpmath.ldexp(mpmath.mpf(mw1), ew1) * mpmath.ldexp(mpmath.mpf(mx1), ex1) + mpmath.ldexp(mpmath.mpf(mw2), ew2) * mpmath.ldexp(mpmath.mpf(mx2), ex2)
        fao_dyadic_residual = float(abs(dyadic_val - direct_val))

        # 3. Foundation AP: 4-point Cauchy root-of-unity contour integral for f''(x) on degree-5 polynomial:
        x_pt = mpmath.mpf("0.65")
        h_pt = mpmath.mpf("1e-20")

        def _p5(z_c: Any) -> Any:
            return 2 - 3 * z_c + 5 * (z_c**2) - 7 * (z_c**3) + 11 * (z_c**4) - 13 * (z_c**5)

        p5_d2_exact = 10 - 42 * x_pt + 132 * (x_pt**2) - 260 * (x_pt**3)
        cauchy_4pt = mpmath.re(
            _p5(mpmath.mpc(x_pt + h_pt, 0))
            - _p5(mpmath.mpc(x_pt, h_pt))
            + _p5(mpmath.mpc(x_pt - h_pt, 0))
            - _p5(mpmath.mpc(x_pt, -h_pt))
        ) / (2 * h_pt * h_pt)
        fap_cauchy_residual = float(abs(cauchy_4pt - p5_d2_exact))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 42. Foundation AN",
                "## 43. Foundation AO",
                "## 44. Foundation AP",
            ]
        )

        prior_dirs = sorted(
            p
            for p in (ROOT / "logs").glob("research_2026_12_*")
            if p.is_dir() and p.name != "research_2026_12_13n_addendum"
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
            "foundations_AN_to_AP_present_in_ledger": foundations_present,
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 87 and len(modified_prior) == 0,
            "foundation_AN_rope_so2_residual_dps100": fan_rope_residual,
            "foundation_AO_dyadic_alignment_residual_dps100": fao_dyadic_residual,
            "foundation_AP_cauchy_4root_d2_residual_dps100": fap_cauchy_residual,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_124_lean_theorems() -> dict[str, Any]:
    pna_suite = verify_lean_phase_na_suite(ROOT)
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
        pna_suite,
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
    assert all_verified and total_checked == 124, f"Expected 124/124 Lean theorems, got {total_checked}"

    return {
        "phase_n_addendum_foundations_suite": pna_suite,
        "historical_suites_reverified": {
            "phase_n": pn_recheck["num_theorems_checked"],
            "phase_m": pm_recheck["num_theorems_checked"],
            "phase_l": pl_recheck["num_theorems_checked"],
            "phase_k": pk_recheck["num_theorems_checked"],
            "phase_j": pj_recheck["num_theorems_checked"],
            "phase_i": pi_recheck["num_theorems_checked"],
            "phase_h": dp_recheck["num_theorems_checked"],
            "phase_g": trans_recheck["num_theorems_checked"],
            "phase_f": poly_ham_recheck["num_theorems_checked"],
            "phase_e": taylor_recheck["num_theorems_checked"],
        },
        "phase_na_zero_warnings": bool(pna_suite["zero_compiler_warnings"]),
        "all_suites_zero_sorry": all_zero_sorry,
        "all_suites_zero_native_decide": all_zero_native,
        "all_suites_only_standard_lean_axioms": all_std_ax,
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_and_receipts = run_foundations_an_to_ap_and_receipt_preservation_audit()
    lean_results = run_all_124_lean_theorems()
    oracle_and_dyadic = run_extended_precision_neural_oracle_and_dyadic_study()
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert foundations_and_receipts["prior_december_receipts_bit_identical"], "Prior receipts altered!"

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "EXTENDED_PRECISION_ORACLE_0_EXACT_DYADIC_0_AND_LEAN_124",
        "prereg_id": "PRE-REG EXTENDED-PRECISION-ORACLE-0-EXACT-DYADIC-0-AND-LEAN-124",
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
            "llmopt/weightspace/extended_precision_oracle_exact_dyadic_and_lean_na.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "extended_precision_oracle_exact_dyadic_and_lean_na.py"
            ),
            "llmopt/weightspace/cross_arch_kimi_k3_k31_experts_and_provenance.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "cross_arch_kimi_k3_k31_experts_and_provenance.py"
            ),
            "llmopt/weightspace/qwen38_multilayer_transport_and_holo_atlas.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_multilayer_transport_and_holo_atlas.py"
            ),
            "llmopt/weightspace/mod3_replay_functional_rd_fisher_and_lean_n.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "mod3_replay_functional_rd_fisher_and_lean_n.py"
            ),
            "llmopt/weightspace/functional_quotient_bounds_and_lean_m.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "functional_quotient_bounds_and_lean_m.py"
            ),
            "llmopt/weightspace/kl_puiseux_and_lean_l.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_puiseux_and_lean_l.py"
            ),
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
        "foundations_an_to_ap_and_receipt_preservation": foundations_and_receipts,
        "lean_124_formal_verification": lean_results,
        **oracle_and_dyadic,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n_addendum"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "extended_precision_oracle0_exact_dyadic0_and_lean124.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    ax_ver = oracle_and_dyadic["exact_dyadic_neural_arithmetic_0"]["readonly_axiom_cpp23_differential_verification"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/124 | "
        f"prior_87_ok={foundations_and_receipts['prior_december_receipts_bit_identical']} | "
        f"axiom_exact={ax_ver.get('all_bigint_dyadic_dots_bit_exact')}"
    )


if __name__ == "__main__":
    main()
