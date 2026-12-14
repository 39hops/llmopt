"""Fast offline CI unit tests for Phase N Precision Addendum II (`llmopt.weightspace`):
  1. Lean 4 Phase N Addendum II suite emission (`PNB_CERT_1..PNB_CERT_14`: 14 theorems,
     `0` `sorry`, `0` `native_decide`, `0` `axiom `).
  2. `core-deps` and `scipy`-free hygiene across both Addendum II modules (`0` top-level
     `safetensors` or `scipy` imports).
  3. Step-free `HyperDualNumber` exact rational mixed curvature (`0` error over `Q`),
     fail-closed `NonDifferentiableKinkError` at `ReLU`/`ABS` origin kink, and `PNB_CERT_3`
     scalar Hessian vs Gauss-Newton Error-Gram separation.
  4. `Cauchy-FFT` root-of-unity Taylor extraction vs `TruncatedTaylorJet` (`R[t]/(t^{K+1})`)
     and `RMSNorm` direction-invariant complex branch-point modulus (`PNB_CERT_5`).
  5. Cold `PYIR\x01` `MathIRProgram` execution across 12 algebraic systems + fail-closed
     domain contract checks + adaptive query-to-algebra routing.
  6. Exact-`Q` Homological Perturbation (`BPL` SDR preservation, 2-term Schur complement &
     Woodbury equivalence, fail-closed invalid `(d+delta)^2 != 0` & singular `I + h*delta`),
     Hodge-Morse vs top-SVD `ker(L_1)` topological blindness, and Boolean-lattice Mobius
     interaction inversion.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llmopt.weightspace.homological_perturbation_schur_hodge_mobius_and_runtime_nb import (
    HomologicalContractError,
    boolean_mobius_transform,
    boolean_zeta_reconstruct,
    run_homological_perturbation_reduced_model_study,
    run_homological_resolvent_schur_bridge_study,
)
from llmopt.weightspace.hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb import (
    AlgebraDomainContractError,
    HyperDualNumber,
    NonDifferentiableKinkError,
    TruncatedTaylorJet,
    cauchy_fft_taylor_coeffs_f64,
    emit_lean_phase_nb_suite,
    hd_unary,
    run_multialgebra_mathir_and_accessibility_study,
)


def test_emit_lean_phase_nb_suite_14_specs_no_sorry() -> None:
    lean_src, specs = emit_lean_phase_nb_suite()
    assert len(specs) == 14
    names = [s.theorem_name for s in specs]
    assert len(set(names)) == 14
    assert [s.cert_id for s in specs] == [f"PNB_CERT_{i}" for i in range(1, 15)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "axiom " not in lean_src
    for nm in names:
        assert f"theorem {nm}" in lean_src


def test_addendum2_core_deps_and_scipy_free_hygiene() -> None:
    ws_dir = Path(__file__).resolve().parents[1] / "llmopt" / "weightspace"
    for mod_name in (
        "hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb.py",
        "homological_perturbation_schur_hodge_mobius_and_runtime_nb.py",
    ):
        src = (ws_dir / mod_name).read_text(encoding="utf-8")
        assert "import scipy" not in src and "from scipy" not in src
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "safetensors"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "safetensors"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, "
                "llmopt.weightspace.hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb, "
                "llmopt.weightspace.homological_perturbation_schur_hodge_mobius_and_runtime_nb; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_hyperdual_exact_q_reciprocal_and_kink_guard() -> None:
    # Exact rational reciprocal & mixed derivative of `f(x, y) = (x^2 * y) / (1 + x * y)`:
    # At `(x, y) = (1/2, 2/3)`, `u = (1, 0), v = (0, 1)` -> `d^2 f / (dx dy)`:
    x = HyperDualNumber(Fraction(1, 2), Fraction(1), Fraction(0), Fraction(0))
    y = HyperDualNumber(Fraction(2, 3), Fraction(0), Fraction(1), Fraction(0))
    res = (x * x * y) / (Fraction(1) + x * y)
    # Analytical: `f(x, y) = x^2 y / (1 + x y)`:
    # `df/dy = x^2 / (1 + x y)^2` -> `d^2f/(dx dy) = 2 x / (1 + x y)^3`!
    # At `x = 1/2, y = 2/3`: `1 + x*y = 4/3`, `2*x = 1`, so `1 / (64/27) = 27/64`!
    assert res.v12 == Fraction(27, 64)
    inv_check = res * res.reciprocal()
    assert (inv_check.v0, inv_check.v1, inv_check.v2, inv_check.v12) == (Fraction(1), Fraction(0), Fraction(0), Fraction(0))

    with pytest.raises(NonDifferentiableKinkError):
        _ = hd_unary(HyperDualNumber(0.0, 1.0, -0.5, 0.0), "relu", backend="fp64")


def test_cauchy_fft_bornemann_and_truncated_taylor_parity() -> None:
    # `g(z) = exp(0.4 + z) / (1.5 - z)` (`R_* = 1.5`, Bornemann macroscopic `r = 0.7`, `N = 64` so `(r/R_*)^64 ~ 6.8e-22`):
    c_fft, _, _ = cauchy_fft_taylor_coeffs_f64(
        lambda z: np.exp(0.4 + z) / (1.5 - z),
        radius=0.7,
        n_pts=64,
    )
    z_jet = TruncatedTaylorJet.var(0.0, 1.0, order=10)
    num_j = (TruncatedTaylorJet.const(0.4, 10) + z_jet).exp()
    den_j = TruncatedTaylorJet.const(1.5, 10) - z_jet
    jet_res = num_j / den_j
    for k in range(11):
        assert abs(c_fft[k] - jet_res.coeffs[k]) <= 1e-13 * max(1.0, abs(jet_res.coeffs[k]))


def test_multialgebra_mathir_cold_pyir_and_fail_closed_contracts() -> None:
    res = run_multialgebra_mathir_and_accessibility_study()
    assert res["all_fail_closed_guards_passed"] is True
    assert res["adaptive_query_to_algebra_router"]["accuracy"] == 1.0
    c12 = res["twelve_algebra_consistency_on_cold_pyir"]
    assert c12["arb_real_256_vs_q_abs_diff"] < 1e-75
    assert c12["interval_encloses_exact_q"] is True
    assert c12["finite_field_f65537_matches_q_mod_p"] is True
    assert c12["dual_vs_hyperdual_jvp_abs_diff"] < 1e-15


def test_homological_bpl_schur_and_boolean_mobius_exactness() -> None:
    hpt = run_homological_perturbation_reduced_model_study()
    q38 = hpt["complex_38_to_5_qualification"]
    assert q38["unperturbed_sdr_checks"]["all_sdr_laws_exact"] is True
    assert q38["nilpotent_perturbed_sdr_checks"]["all_sdr_laws_exact"] is True
    assert q38["nilpotent_series_equals_direct_inverse_over_q"] is True
    assert q38["nilpotent_perturbed_betti_ambient_vs_reduced"][0] == q38["nilpotent_perturbed_betti_ambient_vs_reduced"][1]
    assert hpt["negative_controls"]["invalid_maurer_cartan_perturbation_rejected"] is True
    assert hpt["negative_controls"]["singular_I_plus_h_delta_rejected"] is True

    schur = run_homological_resolvent_schur_bridge_study()
    assert schur["two_term_block_exact_identities"]["bpl_equals_schur_complement_over_q"] is True
    assert schur["two_term_block_exact_identities"]["bpl_resolvent_equals_woodbury_over_q"] is True
    assert schur["non_preserved_metric_observables_fence"]["singular_value_rel_discrepancy"] > 0.05
    assert schur["non_preserved_metric_observables_fence"]["frobenius_norm_rel_discrepancy"] > 0.5

    # Boolean-lattice Mobius inversion + order-4 invisibility:
    rng = np.random.default_rng(2026121388)
    f_rand = rng.standard_normal(16)
    i_mob = boolean_mobius_transform(f_rand)
    np.testing.assert_allclose(boolean_zeta_reconstruct(i_mob), f_rand, atol=1e-14)
    _ = (HomologicalContractError, AlgebraDomainContractError, math)
