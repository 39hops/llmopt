"""Fast offline CI unit tests for the Phase N Addendum (`llmopt.weightspace`):
  1. Lean 4 Phase N Addendum suite emission (`PNA_CERT_1..PNA_CERT_12`: 12 theorems,
     `0` `sorry`, `0` `native_decide`, `0` `axiom `).
  2. Exact dyadic decoding & Kulisch superaccumulator (`w = m * 2^e`, `0` GCD) vs
     `fractions.Fraction` parity, `BF16 * BF16 -> FP32` exact zero product rounding,
     and `2^60` adversarial cancellation recovery where `FP32` and `FP64` both fail.
  3. Ogita-Rump-Oishi `Dot2` compensated `FP32` recovery on `2^28` sequential `FP32` absorption.
  4. Certified outward-rounded interval enclosures (`mpmath.iv` across `53..512` bits) on
     nonlinear `RMSNorm`, `SiLU`, `Softmax`, and `RoPE`.
  5. Higher-order Cauchy root-of-unity contour differentiation (`mpc-256b` vs `complex128`
     cancellation wall at `k = 8`) and non-holomorphic `|z|^2` radial Cauchy-Riemann fence,
     plus `core-deps` import hygiene (`0` top-level `safetensors` or `scipy` imports).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys

import mpmath
import numpy as np
import torch

from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (
    _holo_rms_norm_np,
    _nonholo_naive_rms_norm_np,
)
from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (
    certified_nonlinear_interval_enclosures,
    compensated_neumaier_and_dot2_fp32,
    dyadic_to_fraction,
    emit_lean_phase_na_suite,
    exact_dyadic_dot_superaccumulator,
    exact_rational_fraction_dot,
    sequential_float_dot,
)


def test_emit_lean_phase_na_suite_12_specs_no_sorry() -> None:
    lean_src, specs = emit_lean_phase_na_suite()
    assert len(specs) == 12
    names = [s.theorem_name for s in specs]
    assert len(set(names)) == 12
    assert [s.cert_id for s in specs] == [f"PNA_CERT_{i}" for i in range(1, 13)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "axiom " not in lean_src
    for nm in names:
        assert f"theorem {nm}" in lean_src


def test_core_deps_and_scipy_free_hygiene() -> None:
    ws_dir = Path(__file__).resolve().parents[1] / "llmopt" / "weightspace"
    for mod_name in (
        "extended_precision_oracle_exact_dyadic_and_lean_na.py",
        "info_loss_decomp_and_arbprec_complex_step.py",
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
                "llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na, "
                "llmopt.weightspace.info_loss_decomp_and_arbprec_complex_step; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_exact_dyadic_superaccumulator_parity_and_2pow60_cancellation() -> None:
    rng = np.random.default_rng(2026121399)
    w_rand = rng.standard_normal(128).astype(np.float32)
    x_rand = rng.standard_normal(128).astype(np.float32)

    dy = exact_dyadic_dot_superaccumulator(w_rand, x_rand)
    fr = exact_rational_fraction_dot(w_rand, x_rand)
    assert dyadic_to_fraction(dy["m_canonical"], dy["e_canonical"]) == fr["fraction"]

    # BF16 * BF16 -> FP32 elementary product exactness (`PNA_CERT_2`):
    wb = torch.from_numpy(w_rand).to(torch.bfloat16).to(torch.float64).numpy()
    xb = torch.from_numpy(x_rand).to(torch.bfloat16).to(torch.float64).numpy()
    prod_f32 = (wb.astype(np.float32) * xb.astype(np.float32)).astype(np.float64)
    prod_f64 = wb * xb
    np.testing.assert_array_equal(prod_f32, prod_f64)

    # Adversarial `2^60` cancellation: exact sum == `+1.0`, while `FP32` and `FP64` return `0.0`:
    w_adv = np.ones(66, dtype=np.float64)
    x_adv = np.zeros(66, dtype=np.float64)
    x_adv[0] = float(2**60)
    x_adv[1:65] = 1.0 / 64.0  # 64 * (1/64) == +1.0
    x_adv[65] = -float(2**60)
    assert sequential_float_dot(w_adv, x_adv, "FP64") == 0.0
    dy_adv = exact_dyadic_dot_superaccumulator(w_adv, x_adv)
    assert dy_adv["exact_fp64"] == 1.0


def test_dot2_recovers_2pow28_fp32_absorption_stall() -> None:
    w_a = np.ones(66, dtype=np.float32)
    x_a = np.zeros(66, dtype=np.float32)
    x_a[0] = np.float32(2**28)
    x_a[1:65] = np.float32(1.0 / 64.0)
    x_a[65] = -np.float32(2**28)

    assert sequential_float_dot(w_a, x_a, "FP32") == 0.0
    comp = compensated_neumaier_and_dot2_fp32(w_a, x_a)
    assert abs(comp["dot2_compensated_sum"] - 1.0) < 1e-6


def test_certified_outward_interval_enclosures_and_monotone_contraction() -> None:
    x_v = np.array([0.45, -1.15, 0.85, -0.35, 1.75, -0.65, 0.25, 0.95], dtype=np.float32)
    g_v = np.linspace(0.9, 1.1, 8, dtype=np.float32)
    res = certified_nonlinear_interval_enclosures(x_v, g_v)
    assert res["all_precisions_contain_exact_reference"] is True
    widths = [r["rmsnorm_max_interval_width"] for r in res["rows"]]
    assert widths[0] > widths[1] > widths[2] > widths[3] > 0.0


def test_cauchy_contour_k8_arbprec_vs_c128_and_nonholomorphic_fence() -> None:
    # For `f(z) = 1 / (1 - z)` at `z = 0`, `f^(8)(0) = 8! = 40320` exactly (`R_* = 1`):
    k_ord = 8
    m_pts = 16
    exact_d8 = float(math.factorial(k_ord))

    h_c128 = 0.5 * ((2.0**-53) ** (1.0 / float(k_ord + m_pts)))
    acc128 = 0.0 + 0.0j
    for ell in range(m_pts):
        ang = 2.0 * math.pi * ell / m_pts
        om = complex(math.cos(ang), math.sin(ang))
        om_ik = complex(math.cos(-ang * k_ord), math.sin(-ang * k_ord))
        acc128 += om_ik * (1.0 / (1.0 - h_c128 * om))
    est128 = (math.factorial(k_ord) / (m_pts * (h_c128**k_ord))) * acc128.real
    err128 = abs(est128 - exact_d8) / exact_d8

    with mpmath.workprec(256):
        hm = mpmath.mpf("0.5") * (mpmath.ldexp(mpmath.mpf(1), -256) ** (mpmath.mpf(1) / mpmath.mpf(k_ord + m_pts)))
        accm = mpmath.mpc(0)
        for ell in range(m_pts):
            ang_m = mpmath.mpf(2) * mpmath.pi * mpmath.mpf(ell) / mpmath.mpf(m_pts)
            om_m = mpmath.mpc(mpmath.cos(ang_m), mpmath.sin(ang_m))
            om_ik_m = mpmath.mpc(mpmath.cos(-ang_m * k_ord), mpmath.sin(-ang_m * k_ord))
            accm += om_ik_m / (mpmath.mpc(1) - hm * om_m)
        est256 = (mpmath.factorial(k_ord) / (mpmath.mpf(m_pts) * (hm**k_ord))) * mpmath.re(accm)
        err256 = float(abs(est256 - mpmath.mpf(exact_d8)) / mpmath.mpf(exact_d8))

    assert err256 < 1e-35
    assert err128 > 1e20 * err256

    # Non-holomorphic `|z|^2` radial RMSNorm Cauchy-Riemann defect (`PNA_CERT_11`):
    x_r = np.array([0.6, -0.8, 1.2, -0.4], dtype=np.float64)
    g_r = np.ones(4, dtype=np.float64)
    v_r = x_r / float(np.linalg.norm(x_r))
    zc = x_r.astype(np.complex128) + 1j * 1e-20 * v_r
    holo_norm = float(np.linalg.norm(np.imag(_holo_rms_norm_np(zc[None, :], g_r, eps=0.0)[0]) / 1e-20))
    naive_norm = float(np.linalg.norm(np.imag(_nonholo_naive_rms_norm_np(zc[None, :], g_r, eps=0.0)[0]) / 1e-20))
    assert holo_norm < 1e-14
    assert naive_norm > 0.5
