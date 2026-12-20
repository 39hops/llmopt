"""Unit tests for Phase V8: Zeta Domain Guards, Flint Hills Outward Enclosures & SO(3) Rodrigues Reduction."""

from __future__ import annotations

import mpmath

from llmopt.weightspace.phase_v8_analytic_continuation_and_flint_hills import (
    eval_flint_hills_term_certified_iv,
    eval_zeta_alternating_eta_guarded,
    eval_zeta_defining_series_guarded,
    eval_zeta_euler_maclaurin_certified,
)


def test_zeta_domain_guards_and_flint_hills_enclosure() -> None:
    # Defining series refused for Re(s) <= 1 before timing:
    r_bad = eval_zeta_defining_series_guarded(complex(0.5, 14.1347))
    assert r_bad["domain_guard_passed"] is False
    assert r_bad["bit_cost"] == 0

    # Eta formula intermediate 0/0 pole refused, while Euler-Maclaurin certifies smooth value:
    with mpmath.workprec(128):
        im_p = float(2 * mpmath.pi / mpmath.log(2))
        true_z = mpmath.zeta(mpmath.mpc("1.0", str(im_p)))
    r_eta = eval_zeta_alternating_eta_guarded(complex(1.0, im_p))
    assert r_eta["status"] == "REFUSED_INTERMEDIATE_ETA_FORMULA_ZERO_OVER_ZERO_POLE"

    r_em = eval_zeta_euler_maclaurin_certified(complex(1.0, im_p), N_cutoff=60, m_bernoulli=10, prec_bits=128)
    assert r_em["domain_guard_passed"] is True
    box = r_em["enclosure"]
    assert box["re_interval"][0] <= float(true_z.real) <= box["re_interval"][1]
    assert box["im_interval"][0] <= float(true_z.imag) <= box["im_interval"][1]

    # Flint Hills near-resonant n = 355 (`355 / 113 ~ pi`):
    fh = eval_flint_hills_term_certified_iv(355, prec_bits=160)
    with mpmath.workprec(256):
        t355 = float(1 / ((mpmath.mpf(355) ** 3) * (mpmath.sin(mpmath.mpf(355)) ** 2)))
    assert fh["interval"][0] <= t355 <= fh["interval"][1]
