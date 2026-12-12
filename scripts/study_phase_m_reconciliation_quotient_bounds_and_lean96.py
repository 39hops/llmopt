"""Phase M `PRE-REG PHASE-M-RECONCILIATION-0-FUNC-QUOTIENT-0-BOUNDS-1-AND-LEAN-96`:
Executes:
  1. Priority-Zero verification & repairs (`§§2–3`): preservation audit of all `77 / 77`
     prior December JSON receipts (`logs/research_2026_12_02` through `logs/research_2026_12_12l`),
     Foundations AF–AI (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§34–37) 80-digit `mpmath`
     cross-checks, direct reproduction and repair of the `1 - x` (`cost 4` vs Phase L `LB 7` -> `4`),
     `2 + 1/x` (`cost 11` vs `14` -> `11`), and `x + 1/x` (`cost 11` vs `15` -> `11`) AST lower-bound
     counterexamples, unequal-group `[n=(2,3), s^2=(5,4), B_rem=3]` marginal-greedy suboptimality
     witness (`14.5` vs `13.0` exact DP), and equal-error polynomial-vs-LUT latency/memory frontiers.
  2. `FUNCTIONAL-INFORMATION-QUOTIENT-0` (`§4`, Foundation AF): singular-kernel and strictly
     injective anisotropic parameter-vs-task ranking reversals, pullback nullspace `ker(J^T W J) = ker J`,
     task factorization `T = D o Q <-> ker_eq(Q) <= ker_eq(T)` & `|Z_min| = |Im(T)|` vs
     `epsilon`-similarity non-transitivity, and finite Shannon `I(Theta; Q_1) < I(Theta; Q_2)` with
     `I(T(Theta); Q_1) > I(T(Theta); Q_2) = 0`.
  3. `AUTONOMOUS-BOUND-SOUNDNESS-REPAIR-1` (`§3.2`): exhaustive small-grammar AST enumeration
     (`cost <= 11`, `0` violations), joint 2D bivariate Bernstein/Sturm/resultant domain-safety
     certification over `[x_lo, x_hi] x [a_lo, a_hi]`, and 6-task search benchmark against
     Uninformed BFS, Uniform-Cost Dijkstra, Iterative-Deepening DFS, and Structural Best-First.
  4. `LEAN-PHASE-M-FOUNDATIONS-0`: `16 / 16` new machine-checked Lean 4 theorems (`PM_CERT_1..PM_CERT_16`)
     + fresh re-verification of all `80 / 80` prior Phase E–L Lean 4 theorems = `96 / 96` total
     (`0` `sorry`, `0` `native_decide`, `0` warnings).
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

from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (  # noqa: E402
    run_autonomous_bound_soundness_repair_study,
    run_functional_information_quotient_study,
    run_priority_zero_reconciliation_and_lut_frontier,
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
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "35748d3671815b1592e59c89c8d64c7fbb5e7b0a"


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


def run_foundations_af_to_ai_and_receipt_preservation_audit() -> dict[str, Any]:
    """Audit all `77 / 77` historical December JSON receipts against `BASELINE_MAIN_SHA`
    and independently cross-check Foundations AF–AI (`§§34–37`) in `mpmath` (`dps = 80`)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        # 1. Foundation AF: Strictly injective anisotropic ranking reversal (sigma1 = 5, sigma2 = 1):
        s1, s2 = mpmath.mpf("5"), mpmath.mpf("1")
        b_amp = (s1 + s2) / (2 * s2)  # 3.0
        param_e1_sq = mpmath.mpf("1")
        param_e2_sq = b_amp**2
        task_e1_sq = (s1 * 1) ** 2
        task_e2_sq = (s2 * b_amp) ** 2
        faf_injective_reversal = bool(param_e1_sq < param_e2_sq and task_e1_sq > task_e2_sq > 0)

        # 2. Foundation AG: Weighted KL partition chain rule on 4 unequal groups split {0,1} | {2,3}:
        w = [mpmath.mpf("0.1"), mpmath.mpf("0.2"), mpmath.mpf("0.3"), mpmath.mpf("0.4")]
        q = [mpmath.mpf("0.04"), mpmath.mpf("0.36"), mpmath.mpf("0.15"), mpmath.mpf("0.45")]
        kl_fine = sum(wi * mpmath.log(wi / qi) for wi, qi in zip(w, q))
        w_a, w_b = w[0] + w[1], w[2] + w[3]
        q_a, q_b = q[0] + q[1], q[2] + q[3]
        kl_coarse = w_a * mpmath.log(w_a / q_a) + w_b * mpmath.log(w_b / q_b)
        kl_cond_a = (w[0] / w_a) * mpmath.log((w[0] / w_a) / (q[0] / q_a)) + (w[1] / w_a) * mpmath.log(
            (w[1] / w_a) / (q[1] / q_a)
        )
        kl_cond_b = (w[2] / w_b) * mpmath.log((w[2] / w_b) / (q[2] / q_b)) + (w[3] / w_b) * mpmath.log(
            (w[3] / w_b) / (q[3] / q_b)
        )
        fag_chain_residual = float(abs(kl_fine - (kl_coarse + w_a * kl_cond_a + w_b * kl_cond_b)))

        # 3. Foundation AH: Complete real Fourier simplex on Z_17 (||v_c||^2 = 8, <v_a, v_b> = -1/2):
        p_mod = 17
        half_m = (p_mod - 1) // 2  # 8

        def _fourier_vec(c_idx: int) -> list[Any]:
            coords = []
            for k in range(1, half_m + 1):
                ang = 2 * mpmath.pi * mpmath.mpf(k * c_idx) / mpmath.mpf(p_mod)
                coords.append(mpmath.cos(ang))
                coords.append(mpmath.sin(ang))
            return coords

        v3 = _fourier_vec(3)
        v11 = _fourier_vec(11)
        norm3_sq = sum(x * x for x in v3)
        dot_3_11 = sum(x * y for x, y in zip(v3, v11))
        dist_sq = sum((x - y) ** 2 for x, y in zip(v3, v11))
        fah_simplex_residual = float(
            max(
                abs(norm3_sq - mpmath.mpf(p_mod - 1) / 2),
                abs(dot_3_11 - (-mpmath.mpf("0.5"))),
                abs(dist_sq - mpmath.mpf(p_mod)),
            )
        )

        # 4. Foundation AI: Amortization exact crossover Q_star = C_build / (C_direct - C_reduced):
        c_build = mpmath.mpf("18.5")
        c_direct = mpmath.mpf("4.2")
        c_red = mpmath.mpf("0.5")
        q_star = c_build / (c_direct - c_red)  # 5.0
        fai_crossover_residual = float(abs((c_build + q_star * c_red) - (q_star * c_direct)))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 34. Foundation AF",
                "## 35. Foundation AG",
                "## 36. Foundation AH",
                "## 37. Foundation AI",
            ]
        )

        prior_dirs = sorted(
            p for p in (ROOT / "logs").glob("research_2026_12_*") if p.is_dir() and p.name != "research_2026_12_12m"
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
            "foundations_AF_to_AI_present_in_ledger": foundations_present,
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 77 and len(modified_prior) == 0,
            "foundation_AF_injective_ranking_reversal_verified": faf_injective_reversal,
            "foundation_AG_kl_partition_chain_rule_residual_dps80": fag_chain_residual,
            "foundation_AH_z17_fourier_simplex_residual_dps80": fah_simplex_residual,
            "foundation_AI_amortization_crossover_residual_dps80": fai_crossover_residual,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_96_lean_theorems() -> dict[str, Any]:
    pm_suite = verify_lean_phase_m_suite(ROOT)
    pl_recheck = verify_lean_phase_l_suite(ROOT)
    pk_recheck = verify_lean_phase_k_suite(ROOT)
    pj_recheck = verify_lean_phase_j_suite(ROOT)
    pi_recheck = verify_lean_adaptive_adjoint_spectral_suite(ROOT)
    dp_recheck = verify_lean_double_pendulum_symmetry_suite(ROOT)
    trans_recheck = verify_lean_transcendental_symplectic_suite(ROOT)
    poly_ham_recheck = verify_lean_hamiltonian_and_gronwall_suite(ROOT)
    taylor_recheck = verify_lean_math_ir_taylor_suite(ROOT)

    suites = [
        pm_suite,
        pl_recheck,
        pk_recheck,
        pj_recheck,
        pi_recheck,
        dp_recheck,
        trans_recheck,
        poly_ham_recheck,
        taylor_recheck,
    ]
    total_checked = sum(int(s["num_theorems_checked"]) for s in suites if s["lean_verified"])
    all_standard_axioms = all(bool(s["only_standard_lean_axioms"]) for s in suites)
    all_zero_sorry = all(bool(s["zero_sorry"]) for s in suites)
    all_zero_native_decide = all(bool(s["zero_native_decide"]) for s in suites)
    pm_zero_warnings = bool(pm_suite.get("zero_compiler_warnings", False))
    if not pm_suite["lean_verified"] or not pm_zero_warnings:
        raise RuntimeError(f"Phase M Lean 4 check failed or warned:\n{pm_suite['stderr_excerpt']}")
    assert total_checked == 96, f"Expected 96 Lean theorems verified, got {total_checked}"

    return {
        "lean_phase_m_foundations_0": pm_suite,
        "phase_l_kl_recovery_quotient_lawgeom_reverification": {
            "lean_verified": pl_recheck["lean_verified"],
            "num_theorems_checked": pl_recheck["num_theorems_checked"],
            "compile_wall_s": pl_recheck["compile_wall_s"],
            "only_standard_lean_axioms": pl_recheck["only_standard_lean_axioms"],
        },
        "phase_k_puiseux_width_amgm_quotient_reverification": {
            "lean_verified": pk_recheck["lean_verified"],
            "num_theorems_checked": pk_recheck["num_theorems_checked"],
            "compile_wall_s": pk_recheck["compile_wall_s"],
            "only_standard_lean_axioms": pk_recheck["only_standard_lean_axioms"],
        },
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
        "phase_m_zero_warnings": pm_zero_warnings,
        "all_suites_zero_sorry": all_zero_sorry,
        "all_suites_zero_native_decide": all_zero_native_decide,
        "all_suites_only_standard_lean_axioms": all_standard_axioms,
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_and_receipts = run_foundations_af_to_ai_and_receipt_preservation_audit()
    p0_repairs = run_priority_zero_reconciliation_and_lut_frontier()
    func_quotient = run_functional_information_quotient_study()
    bound_repair = run_autonomous_bound_soundness_repair_study()
    lean_results = run_all_96_lean_theorems()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_M_RECONCILIATION_0_FUNC_QUOTIENT_0_BOUNDS_1_AND_LEAN_96",
        "prereg_id": "PRE-REG PHASE-M-RECONCILIATION-0-FUNC-QUOTIENT-0-BOUNDS-1-AND-LEAN-96",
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
        "foundations_af_to_ai_and_receipt_preservation": foundations_and_receipts,
        "priority_zero_reconciliation_and_lut_frontier": p0_repairs,
        "functional_information_quotient_0": func_quotient,
        "autonomous_bound_soundness_repair_1": bound_repair,
        "lean_96_formal_verification": lean_results,
    }

    out_dir = ROOT / "logs" / "research_2026_12_12m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_m_reconciliation0_func_quotient0_bounds1_and_lean96.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/96 | "
        f"prior_77_ok={foundations_and_receipts['prior_december_receipts_bit_identical']} | "
        f"enum_viol={bound_repair['exhaustive_small_grammar_enumeration']['repaired_v2_admissibility_violations_count']}"
    )


if __name__ == "__main__":
    main()
