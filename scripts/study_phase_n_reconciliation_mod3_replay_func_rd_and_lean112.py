"""Phase N `PRE-REG PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112`:
Executes:
  1. Priority-Zero verification & Foundation AJ–AM 80-digit `mpmath` cross-checks (`§§2–3`):
     preservation audit of all `82 / 82` historical December JSON receipts (`logs/research_2026_12_02`
     through `logs/research_2026_12_12m`) bit-identical against `BASELINE_MAIN_SHA`, plus
     80-digit `mpmath` cross-checks of Foundations AJ–AM (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§38–41).
  2. `INDEPENDENT-MOD3-CERT-REPLAY-1` (`§3.1`, Foundation AM): complete exact-rational witness
     container `WCRT\x01` covering all `26,565` unordered cone pairs (`325` `G_72` orbits + `17,026`
     Stage-0 collisions + `(0,0)` / 1D axis / `16`-face `S^1_inf x S^1_inf` area-`4` dyadic/simplicial
     partitions) replayed in a standalone cold-subprocess pure-`Fraction`/integer verifier
     (`0` `numpy`, `0` `float`, `0` LP calls) + `8 / 8` adversarial mutation/omission fail-closed
     rejection tests, establishing `d_min(3) = 3` for `h(a,b) = ReLU(u_a + v_b) in R^2` + affine readout.
  3. `MOD5-WIDTH2-RANK2-POLAR-CAD-0` (`§19` — Banked Study Executed): exact `5 x 5` monotone additive
     ReLU pattern enumeration, dihedral `G_400` orbit reduction, exact Stage-0/Stage-1/axis Farkas
     elimination, and multi-start width-2 margin ceiling (`k_max / 25`).
  4. `APPROXIMATE-FUNCTIONAL-QUOTIENT-RATE-DISTORTION-0` (`§4`) &
     `FUNCTIONAL-QUOTIENT-EXECUTION-AMORTIZATION-0` (`§5`, Foundation AJ): Chebyshev fiber radius,
     `2*eps` impossibility, punctured non-attainment vs Jung attainment, `L^2` Pythagoras,
     distributional predictive KL `min_q E_X[KL(p||q)] = I(Y; X | Z)`, cold `WFQT\x01` basis-charged vs
     fixed-query precomputed observable output `y = J theta`, and multi-step invariant-subspace quotient
     operator composition.
  5. `GROUP-INDUCED-FISHER-ISOTROPY-0` (`§6`, Foundation AK): 80-digit `mpmath` verification of
     `G_bar = [1 - (alpha - beta)^2]/(p - 1) * I` (`kappa_2 == 1`), finite-group Schur irreducibility
     across real/complex/quaternionic division-algebra types, multiplicity `m >= 2` anisotropy,
     nonuniform class priors, and supported-subspace isotropy vs full-space nullspace `kappa_2 = inf`.
  6. `LEAN-PHASE-N-FOUNDATIONS-0` (`§29`): `16 / 16` new machine-checked Lean 4 theorems (`PN_CERT_1..16`)
     + fresh re-verification of all `96 / 96` prior Phase E–M Lean 4 theorems = `112 / 112` total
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
    build_and_replay_complete_mod3_certificate,
    run_approximate_functional_quotient_and_execution_study,
    run_group_induced_fisher_isotropy_study,
    run_mod5_width2_rank2_polar_cad_study,
    verify_lean_phase_n_suite,
)
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "d67da7c7f27269a32416b447013967107354a94a"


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


def run_foundations_aj_to_am_and_receipt_preservation_audit() -> dict[str, Any]:
    """Audit all `82 / 82` historical December JSON receipts against `BASELINE_MAIN_SHA`
    and independently cross-check Foundations AJ–AM (`§§38–41`) in `mpmath` (`dps = 80`)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        # 1. Foundation AJ: Predictive KL optimal decoder q*(y|z) = P(Y=y|Z=z) -> E_X[KL(p||q*)] = I(Y; X | Z):
        px = [mpmath.mpf("0.25"), mpmath.mpf("0.35"), mpmath.mpf("0.40")]
        # Z(0)=0, Z(1)=0, Z(2)=1
        py_x = [
            [mpmath.mpf("0.80"), mpmath.mpf("0.20")],
            [mpmath.mpf("0.30"), mpmath.mpf("0.70")],
            [mpmath.mpf("0.10"), mpmath.mpf("0.90")],
        ]
        pz0 = px[0] + px[1]
        qz0 = [
            (px[0] * py_x[0][y] + px[1] * py_x[1][y]) / pz0
            for y in range(2)
        ]
        qz1 = list(py_x[2])
        expected_kl_star = (
            px[0] * sum(py_x[0][y] * mpmath.log(py_x[0][y] / qz0[y]) for y in range(2))
            + px[1] * sum(py_x[1][y] * mpmath.log(py_x[1][y] / qz0[y]) for y in range(2))
            + px[2] * sum(py_x[2][y] * mpmath.log(py_x[2][y] / qz1[y]) for y in range(2))
        )
        # Direct conditional mutual information H(Y|Z) - H(Y|X):
        hy_given_z = (
            pz0 * (-sum(qz0[y] * mpmath.log(qz0[y]) for y in range(2)))
            + px[2] * (-sum(qz1[y] * mpmath.log(qz1[y]) for y in range(2)))
        )
        hy_given_x = sum(
            px[i] * (-sum(py_x[i][y] * mpmath.log(py_x[i][y]) for y in range(2)))
            for i in range(3)
        )
        faj_pred_kl_residual = float(abs(expected_kl_star - (hy_given_z - hy_given_x)))

        # 2. Foundation AJ (Part 2): Regular-simplex symmetric Fisher isotropy eigenvalue [1 - (alpha - beta)^2] / (p - 1):
        p_cls = 7
        al = mpmath.mpf("0.73")
        be = (mpmath.mpf("1") - al) / mpmath.mpf(p_cls - 1)
        eig_theory = (mpmath.mpf("1") - (al - be) ** 2) / mpmath.mpf(p_cls - 1)
        # Sum of eigenvalues of G_bar = (1/p) sum_c E^T (diag(p_c) - p_c p_c^T) E where E^T E = (p/(p-1)) I_{p-1}:
        # trace(G_bar) = (p-1) * eig_theory vs direct trace:
        tr_wc = (al * (1 - al)) + (p_cls - 1) * (be * (1 - be))
        # Using E E^T = (p/(p-1))(I_p - (1/p) 1 1^T), trace(E^T W_c E) = (p/(p-1)) trace((I - 11^T/p) W_c) = (p/(p-1)) trace(W_c):
        tr_gbar_direct = (mpmath.mpf(p_cls) / mpmath.mpf(p_cls - 1)) * tr_wc
        faj_fisher_trace_residual = float(abs(tr_gbar_direct - mpmath.mpf(p_cls - 1) * eig_theory))

        # 3. Foundation AK: Transported-error Gram decomposition ||sum v_i||^2 = tr(K) + sum_{i!=j} K_{ij}
        # and aggregate-ratio 1.0 non-orthogonality witness (v1=[1,0], v2=[0,1], v3=[-1/2, 1/2]):
        rt3 = mpmath.sqrt(mpmath.mpf("3"))
        vecs = [
            [mpmath.mpf("1"), mpmath.mpf("0")],
            [mpmath.mpf("0.5"), rt3 / 2],
            [-mpmath.mpf("0.5"), rt3 / 2],
        ]
        k_mat = [[sum(vecs[i][c] * vecs[j][c] for c in range(2)) for j in range(3)] for i in range(3)]
        sum_v = [sum(vecs[i][c] for i in range(3)) for c in range(2)]
        total_sq = sum(x * x for x in sum_v)
        v_counter = [
            [mpmath.mpf("1"), mpmath.mpf("0")],
            [mpmath.mpf("0"), mpmath.mpf("1")],
            [-mpmath.mpf("0.5"), mpmath.mpf("0.5")],
        ]
        k_c = [[sum(v_counter[i][c] * v_counter[j][c] for c in range(2)) for j in range(3)] for i in range(3)]
        tr_kc = sum(k_c[i][i] for i in range(3))
        tot_kc = sum(k_c[i][j] for i in range(3) for j in range(3))
        max_offdiag_kc = max(abs(k_c[i][j]) for i in range(3) for j in range(3) if i != j)
        fak_gram_cancellation_verified = bool(abs(tot_kc - tr_kc) < mpmath.mpf("1e-76") and max_offdiag_kc == mpmath.mpf("0.5"))
        fak_gram_identity_residual = float(abs(total_sq - sum(k_mat[i][j] for i in range(3) for j in range(3))))

        # 4. Foundation AL: Dyadic Tree-DP exact coverage recurrence N(0)=1, N(D)=1+N(D-1)^2 -> N(6) = 210,066,388,901:
        n_dp = 1
        for _ in range(6):
            n_dp = 1 + n_dp * n_dp
        fal_tree_dp_recurrence_residual = int(abs(n_dp - 210066388901))

        # 4. Foundation AM: Area decomposition of 16 S^1_inf x S^1_inf faces (`16 * 4 = 64`) &
        # autonomous ODE chart switch chain rule dw/dt = (sigma/alpha) w^{1-alpha} f(t, sigma w^alpha):
        t_val = mpmath.mpf("0.72")
        al_ode = -mpmath.mpf("3") / mpmath.mpf("5")
        y_true = (1 - t_val) ** al_ode
        dy_true = -al_ode * (1 - t_val) ** (al_ode - 1)  # f(t, y) = (3/5) y^{8/3}
        f_rhs_val = (mpmath.mpf("3") / mpmath.mpf("5")) * (y_true ** (mpmath.mpf("8") / mpmath.mpf("3")))
        w_true = y_true ** (1 / al_ode)  # 1 - t
        dw_chain = (1 / al_ode) * (w_true ** (1 - al_ode)) * f_rhs_val  # must equal -1 exactly!
        fam_chart_chain_residual = float(max(abs(dy_true - f_rhs_val), abs(dw_chain - (-mpmath.mpf("1")))))

        ledger_text = (ROOT / "docs" / "MATHEMATICAL-FOUNDATION-LEDGER.md").read_text(encoding="utf-8")
        foundations_present = all(
            marker in ledger_text
            for marker in [
                "## 38. Foundation AJ",
                "## 39. Foundation AK",
                "## 40. Foundation AL",
                "## 41. Foundation AM",
            ]
        )

        prior_dirs = sorted(
            p for p in (ROOT / "logs").glob("research_2026_12_*") if p.is_dir() and p.name != "research_2026_12_13n"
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
            "foundations_AJ_to_AM_present_in_ledger": foundations_present,
            "prior_december_receipts_count": len(prior_files),
            "prior_december_receipts_modified_count": len(modified_prior),
            "prior_december_receipts_bit_identical": len(prior_files) == 82 and len(modified_prior) == 0,
            "foundation_AJ_predictive_kl_cmi_residual_dps80": faj_pred_kl_residual,
            "foundation_AJ_simplex_fisher_trace_residual_dps80": faj_fisher_trace_residual,
            "foundation_AK_gram_identity_residual_dps80": fak_gram_identity_residual,
            "foundation_AK_unit_ratio_nonorthogonal_cancellation_verified": fak_gram_cancellation_verified,
            "foundation_AL_dyadic_tree_dp_recurrence_residual": fal_tree_dp_recurrence_residual,
            "foundation_AM_chart_switch_chain_rule_residual_dps80": fam_chart_chain_residual,
        }
    finally:
        mpmath.mp.dps = old_dps


def run_all_112_lean_theorems() -> dict[str, Any]:
    pn_suite = verify_lean_phase_n_suite(ROOT)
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
        pn_suite,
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
    total_checked = sum(int(s["num_theorems_checked"]) for s in suites if s["lean_verified"])
    all_standard_axioms = all(bool(s["only_standard_lean_axioms"]) for s in suites)
    all_zero_sorry = all(bool(s["zero_sorry"]) for s in suites)
    all_zero_native_decide = all(bool(s["zero_native_decide"]) for s in suites)
    pn_zero_warnings = bool(pn_suite.get("zero_compiler_warnings", False))
    if not pn_suite["lean_verified"] or not pn_zero_warnings:
        raise RuntimeError(f"Phase N Lean 4 check failed or warned:\n{pn_suite['stderr_excerpt']}")
    assert total_checked == 112, f"Expected 112 Lean theorems verified, got {total_checked}"

    return {
        "lean_phase_n_foundations_0": pn_suite,
        "phase_m_quotient_bounds_fourier_reverification": {
            "lean_verified": pm_recheck["lean_verified"],
            "num_theorems_checked": pm_recheck["num_theorems_checked"],
            "compile_wall_s": pm_recheck["compile_wall_s"],
            "only_standard_lean_axioms": pm_recheck["only_standard_lean_axioms"],
        },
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
        "phase_n_zero_warnings": pn_zero_warnings,
        "all_suites_zero_sorry": all_zero_sorry,
        "all_suites_zero_native_decide": all_zero_native_decide,
        "all_suites_only_standard_lean_axioms": all_standard_axioms,
        "total_lean_theorems_verified_across_suites": total_checked,
    }


def main() -> None:
    t0 = time.perf_counter()
    foundations_and_receipts = run_foundations_aj_to_am_and_receipt_preservation_audit()
    lean_results = run_all_112_lean_theorems()
    mod3_replay = build_and_replay_complete_mod3_certificate()
    mod5_study = run_mod5_width2_rank2_polar_cad_study()
    func_rd_and_exec = run_approximate_functional_quotient_and_execution_study()
    fisher_isotropy = run_group_induced_fisher_isotropy_study()
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert foundations_and_receipts["prior_december_receipts_bit_identical"], "Prior receipts altered!"
    assert mod3_replay["standalone_cold_replay"]["verified"] is True
    assert mod3_replay["standalone_cold_replay"]["numpy_imported_in_verifier"] is False
    assert mod3_replay["standalone_cold_replay"]["total_cones_verified"] == 26565
    assert mod3_replay["all_8_mutations_rejected_fail_closed"] is True

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "PHASE_N_RECONCILIATION_0_MOD3_REPLAY_1_FUNC_RD_0_AND_LEAN_112",
        "prereg_id": "PRE-REG PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112",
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
            "llmopt/weightspace/mod3_replay_functional_rd_fisher_and_lean_n.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "mod3_replay_functional_rd_fisher_and_lean_n.py"
            ),
            "llmopt/weightspace/polar_blowup_singularity_fourier_and_walsh.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "polar_blowup_singularity_fourier_and_walsh.py"
            ),
            "llmopt/weightspace/cad_mod3_quotient_irka_and_bounds.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "cad_mod3_quotient_irka_and_bounds.py"
            ),
            "llmopt/weightspace/periodic_width_relu_rank2_and_tradeoff.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "periodic_width_relu_rank2_and_tradeoff.py"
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
        "foundations_aj_to_am_and_receipt_preservation": foundations_and_receipts,
        "independent_mod3_cert_replay_1": mod3_replay,
        "mod5_width2_rank2_polar_cad_0": mod5_study,
        "approximate_functional_quotient_rate_distortion_and_execution_0": func_rd_and_exec,
        "group_induced_fisher_isotropy_0": fisher_isotropy,
        "lean_112_formal_verification": lean_results,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_n_reconciliation0_mod3_replay1_func_rd0_and_lean112.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"lean_total={lean_results['total_lean_theorems_verified_across_suites']}/112 | "
        f"prior_82_ok={foundations_and_receipts['prior_december_receipts_bit_identical']} | "
        f"mod3_cones={mod3_replay['standalone_cold_replay']['total_cones_verified']}/26565 | "
        f"mod3_mut_rej={sum(1 for m in mod3_replay['adversarial_mutation_tests'] if m['rejected_fail_closed'])}/"
        f"{len(mod3_replay['adversarial_mutation_tests'])}"
    )


if __name__ == "__main__":
    main()
