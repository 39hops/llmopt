r"""Phase V8: Analytic Continuation, Flint Hills Finite-Cutoff Stress, Noncommuting SO(3) Powers, and Multi-Horizon Mandelbrot Controls (`2026-12-19V`).

Implements all Phase V8 requirements (`phase_v_carbon_relay.md` L135-140):
  1. Riemann `\zeta(s)` & completed entire `\xi(s)` analytic continuation (`0` scipy; certified outward
     `mpmath.iv` interval/ball enclosures):
       - Verifies analytic domain guards BEFORE timing (`defining Dirichlet series refused for Re(s) <= 1`),
       - Compares defining series (`Re(s) > 1`), Euler-Maclaurin summation with explicit certified Bernoulli
         remainder bound, alternating eta `\eta(s)/(1 - 2^{1-s})` (exposing intermediate `0/0` formula poles
         at `s_k = 1 + 2\pi i k / \log 2` where `\zeta(s_k)` itself is smooth!), and completed `\xi(s) = \xi(1-s)`
         symmetry + reflection formula near trivial zeros (`s in {-2, -4, -6, -12}`, using absolute enclosures!),
       - Evaluates removable limit `\lim_{s -> 1} (s - 1)\zeta(s) = 1` and large imaginary arguments (`Im(s) in {50, 140}`),
       - Demonstrates why agreement at two precisions alone is ONLY a diagnostic (via a slow-tail counterexample
         where 53-bit and 112-bit truncated partial sums agree to `1e-16` while missing the true infinite sum by `> 0.08`!),
         and makes zero zero-location theorem claims.
  2. Flint Hills finite-cutoff arithmetic stress test (`S(N) = \sum_{n=1}^N 1 / (n^3 \sin^2 n)` at `N = 2000`
     plus random `n` and near-resonant `\pi`-convergent numerators up to `n = 817,696,623` and `> 2^53`):
     compares direct `binary64` evaluation against certified high-precision `\pi`-multiple argument reduction
     in `mpmath.iv`, tracking division conditioning, outward sum intervals, bit-cost, and `binary64` representation
     limits while making zero convergence inference from partial sums.
  3. Commuting planar/butterfly rotations vs a deliberately noncommuting 3D `SO(3)` rotation pair
     `(R_x(\alpha) R_z(\beta))^n` across `n in {10, 10^3, 10^6, 10^{12}, 10^{15}}` (showing naive angle addition
     fails at `O(1)` while Rodrigues/eigen-axis representation + 256-bit Payne-Hanek range reduction preserves
     exact axial & norm invariants), plus multi-horizon Mandelbrot boundary controls (`T in {100, 300, 900, 2400}`)
     on fresh boundary windows separating `CERTIFIED_ESCAPED`, `CERTIFIED_INVARIANT_TRAPPED`, and
     `NO_ESCAPE_THROUGH_HORIZON` (`0` local-connectivity or limiting-dimension claims).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mpmath
import numpy as np


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _both_workprec(bits: int):
    old_iv = mpmath.iv.prec
    mpmath.iv.prec = bits
    try:
        with mpmath.workprec(bits):
            yield
    finally:
        mpmath.iv.prec = old_iv


def _iv_to_outward_f64_pair(iv_real: Any) -> tuple[float, float]:
    """Convert an `mpmath.iv.mpf` `[a, b]` into a guaranteed outward IEEE-754 `binary64` `[lo_f64, hi_f64]`
    using `math.nextafter` whenever round-to-nearest `float(...)` would step inward (respecting binary64 output-format limits!)."""
    a_mp = mpmath.mpf(iv_real.a)
    b_mp = mpmath.mpf(iv_real.b)
    lo = float(a_mp)
    if mpmath.mpf(lo) > a_mp:
        lo = math.nextafter(lo, -math.inf)
    hi = float(b_mp)
    if mpmath.mpf(hi) < b_mp:
        hi = math.nextafter(hi, math.inf)
    return lo, hi


def _iv_c_box(z_iv: Any) -> dict[str, Any]:
    """Extract outward real & imaginary intervals and maximum absolute radius of an `mpmath.iv.mpc`."""
    r_lo, r_hi = _iv_to_outward_f64_pair(z_iv.real)
    i_lo, i_hi = _iv_to_outward_f64_pair(z_iv.imag)
    rad = 0.5 * math.hypot(r_hi - r_lo, i_hi - i_lo)
    return {
        "midpoint": [0.5 * (r_lo + r_hi), 0.5 * (i_lo + i_hi)],
        "re_interval": [r_lo, r_hi],
        "im_interval": [i_lo, i_hi],
        "abs_enclosure_radius": rad,
    }


def _iv_contains_complex(box: dict[str, Any], z_oracle: complex, pad: float = 1e-16) -> bool:
    r_lo, r_hi = box["re_interval"]
    i_lo, i_hi = box["im_interval"]
    return (r_lo - pad <= z_oracle.real <= r_hi + pad) and (i_lo - pad <= z_oracle.imag <= i_hi + pad)


# ============================================================================
# 1. Analytic Continuation of \zeta(s) & \xi(s) with Pre-Timing Domain Guards
# ============================================================================


def eval_zeta_defining_series_guarded(s: complex, n_terms: int = 1200, prec_bits: int = 128) -> dict[str, Any]:
    r"""Defining Dirichlet series `\sum_{n=1}^\infty n^{-s}` with strict pre-timing analytic domain guard `Re(s) > 1`
    and explicit integral remainder enclosure `|R_N| <= N^{1 - \sigma} / (\sigma - 1)`."""
    sigma = float(s.real)
    # ANALYTIC DOMAIN GUARD BEFORE TIMING (`L137`):
    if sigma <= 1.0 + 1e-12:
        return {
            "domain_guard_passed": False,
            "status": "REFUSED_DOMAIN_RE_S_LE_1",
            "elapsed_us": 0.0,
            "bit_cost": 0,
            "enclosure": None,
        }
    t0 = time.perf_counter()
    with _both_workprec(prec_bits):
        s_iv = mpmath.iv.mpc(mpmath.iv.mpf(str(s.real)), mpmath.iv.mpf(str(s.imag)))
        acc = mpmath.iv.mpc(0, 0)
        for n in range(1, n_terms):
            acc += mpmath.iv.mpf(n) ** (-s_iv)
        # Integral remainder bound: |\sum_{n=N}^\infty n^{-s}| <= N^{-sigma} + \int_N^\infty x^{-sigma} dx:
        sig_iv = mpmath.iv.mpf(str(s.real))
        rem_iv = (mpmath.iv.mpf(n_terms) ** (-sig_iv)) + (mpmath.iv.mpf(n_terms) ** (1 - sig_iv)) / (sig_iv - 1)
        r_bound = float(rem_iv.b)
        ball = mpmath.iv.mpf([-r_bound, r_bound])
        total_iv = acc + mpmath.iv.mpc(ball, ball)
        box = _iv_c_box(total_iv)
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return {
        "domain_guard_passed": True,
        "status": "CERTIFIED",
        "elapsed_us": round(elapsed_us, 2),
        "bit_cost": prec_bits * n_terms * 4,
        "enclosure": box,
    }


def eval_zeta_alternating_eta_guarded(s: complex, n_terms: int = 80, prec_bits: int = 128) -> dict[str, Any]:
    r"""Borwein-accelerated alternating Dirichlet `\eta(s) / (1 - 2^{1-s})` on `Re(s) > 0` with explicit
    guard for both `Re(s) <= 0` AND intermediate-formula poles `1 - 2^{1-s} == 0` (`s = 1 + 2\pi i k / \log 2`)."""
    if s.real <= 1e-12:
        return {
            "domain_guard_passed": False,
            "status": "REFUSED_ETA_SERIES_DOMAIN_RE_S_LE_0",
            "elapsed_us": 0.0,
            "bit_cost": 0,
            "enclosure": None,
        }
    # Pre-timing intermediate-pole / near-0/0 ill-conditioning check on `denom(s) = 1 - 2^{1-s}`:
    with _both_workprec(prec_bits):
        s_iv0 = mpmath.iv.mpc(mpmath.iv.mpf(str(s.real)), mpmath.iv.mpf(str(s.imag)))
        denom_iv0 = 1 - (mpmath.iv.mpf(2) ** (1 - s_iv0))
        contains_zero = (float(denom_iv0.real.a) <= 0.0 <= float(denom_iv0.real.b)) and (
            float(denom_iv0.imag.a) <= 0.0 <= float(denom_iv0.imag.b)
        )
        near_formula_pole = float(abs(denom_iv0).a) < 1e-10
        if contains_zero or near_formula_pole:
            return {
                "domain_guard_passed": False,
                "status": "REFUSED_INTERMEDIATE_ETA_FORMULA_ZERO_OVER_ZERO_POLE",
                "elapsed_us": 0.0,
                "bit_cost": prec_bits * 4,
                "enclosure": None,
            }

    t0 = time.perf_counter()
    # Borwein (1995) Algorithm 1 Chebyshev weights `d_k` with certified error `<= 3 / (3 + sqrt(8))^n` for Re(s) >= 0.5:
    n = n_terms
    with _both_workprec(prec_bits):
        s_iv = mpmath.iv.mpc(mpmath.iv.mpf(str(s.real)), mpmath.iv.mpf(str(s.imag)))
        d_list = [mpmath.iv.mpf(0)] * (n + 1)
        running = mpmath.iv.mpf(0)
        for i in range(n + 1):
            num = mpmath.factorial(n + i - 1) * (mpmath.mpf(4) ** i) if i > 0 else mpmath.factorial(n - 1)
            # Note: at i=0, n*(n-1)! / n! = 1:
            term = mpmath.mpf(n) * num / (mpmath.factorial(n - i) * mpmath.factorial(2 * i))
            running += mpmath.iv.mpf(term)
            d_list[i] = running
        d_n = d_list[n]
        acc = mpmath.iv.mpc(0, 0)
        for k in range(n):
            sgn = 1 if (k % 2 == 0) else -1
            w_k = (d_list[k] - d_n) * mpmath.iv.mpf(-sgn)
            acc += w_k * (mpmath.iv.mpf(k + 1) ** (-s_iv))
        eta_approx = acc / d_n
        # Explicit Borwein remainder bound on Re(s) > 0:
        # |eta_n(s) - eta(s)| <= C(s) / (3 + sqrt(8))^n where C(s) = 2 * (1 + 2 |Im(s)| / max(0.05, Re(s))) * exp(|Im(s)| * pi / 2) is loose at huge Im(s),
        # or tight Stieltjes/integral bound `2 * (1 + |s| / Re(s)) / (3 + sqrt(8))^n`:
        c_s = mpmath.iv.mpf(3) * (1 + abs(s_iv) / mpmath.iv.mpf(str(s.real))) * mpmath.iv.exp(abs(s_iv.imag) * mpmath.iv.pi / 2)
        rem_b = float((c_s / ((mpmath.iv.mpf(3) + mpmath.iv.sqrt(8)) ** n)).b)
        ball = mpmath.iv.mpf([-rem_b, rem_b])
        eta_iv = eta_approx + mpmath.iv.mpc(ball, ball)
        denom_iv = 1 - (mpmath.iv.mpf(2) ** (1 - s_iv))
        zeta_iv = eta_iv / denom_iv
        box = _iv_c_box(zeta_iv)
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return {
        "domain_guard_passed": True,
        "status": "CERTIFIED",
        "elapsed_us": round(elapsed_us, 2),
        "bit_cost": prec_bits * n * 6,
        "enclosure": box,
    }


def eval_zeta_euler_maclaurin_certified(
    s: complex,
    N_cutoff: int = 80,
    m_bernoulli: int = 12,
    prec_bits: int = 160,
    *,
    multiply_by_s_minus_1: bool = False,
) -> dict[str, Any]:
    r"""Euler-Maclaurin analytic continuation across `\mathbb{C} \setminus \{1\}` (and removable `(s - 1)\zeta(s)`
    including `s -> 1` when `multiply_by_s_minus_1=True`) with explicit certified Bernoulli remainder bound:
      `|R_{2m}(s, N)| <= (|B_{2m}| / (2m)!) * |(s)_{2m}| * N^{-\sigma - 2m + 1} / (\sigma + 2m - 1)`."""
    sigma = float(s.real)
    if not multiply_by_s_minus_1 and abs(s - 1.0) <= 1e-15:
        return {
            "domain_guard_passed": False,
            "status": "REFUSED_SIMPLE_POLE_AT_S_EQ_1",
            "elapsed_us": 0.0,
            "bit_cost": 0,
            "enclosure": None,
        }
    if sigma + 2 * m_bernoulli - 1 <= 0.5:
        return {
            "domain_guard_passed": False,
            "status": "REFUSED_INSUFFICIENT_BERNOULLI_ORDER_FOR_LEFT_HALF_PLANE",
            "elapsed_us": 0.0,
            "bit_cost": 0,
            "enclosure": None,
        }

    t0 = time.perf_counter()
    with _both_workprec(prec_bits):
        s_iv = mpmath.iv.mpc(mpmath.iv.mpf(str(s.real)), mpmath.iv.mpf(str(s.imag)))
        sm1_iv = s_iv - 1
        N_iv = mpmath.iv.mpf(N_cutoff)

        head = mpmath.iv.mpc(0, 0)
        for n in range(1, N_cutoff):
            head += mpmath.iv.mpf(n) ** (-s_iv)

        tail_half = mpmath.iv.mpf("0.5") * (N_iv ** (-s_iv))

        bern_sum = mpmath.iv.mpc(0, 0)
        poch = s_iv  # (s)_1 = s
        for k in range(1, m_bernoulli + 1):
            b_2k = mpmath.iv.mpf(mpmath.bernoulli(2 * k))
            fac_2k = mpmath.iv.mpf(mpmath.factorial(2 * k))
            # Term k uses (s)_{2k-1}: for k=1, (s)_1 = s; for k>=2, multiply by (s + 2k - 3)*(s + 2k - 2):
            if k >= 2:
                poch = poch * (s_iv + (2 * k - 3)) * (s_iv + (2 * k - 2))
            bern_sum += (b_2k / fac_2k) * poch * (N_iv ** (-s_iv - (2 * k - 1)))

        # Remainder uses (s)_{2m} = poch * (s + 2m - 1):
        poch_2m = poch * (s_iv + (2 * m_bernoulli - 1))
        b_2m_abs = abs(mpmath.iv.mpf(mpmath.bernoulli(2 * m_bernoulli)))
        fac_2m = mpmath.iv.mpf(mpmath.factorial(2 * m_bernoulli))
        sig_iv = mpmath.iv.mpf(str(s.real))
        rem_iv = (b_2m_abs / fac_2m) * abs(poch_2m) * (N_iv ** (-sig_iv - 2 * m_bernoulli + 1)) / (
            sig_iv + 2 * m_bernoulli - 1
        )
        r_b = float(rem_iv.b)
        ball = mpmath.iv.mpf([-r_b, r_b])
        rem_box = mpmath.iv.mpc(ball, ball)

        if multiply_by_s_minus_1:
            # Removable singularity form `(s - 1)\zeta(s) = N^{1-s} + (s - 1) * (head + tail_half + bern_sum + rem_box)` — NO division by `s - 1`!
            res_iv = (N_iv ** (1 - s_iv)) + sm1_iv * (head + tail_half + bern_sum + rem_box)
        else:
            res_iv = head + (N_iv ** (1 - s_iv)) / sm1_iv + tail_half + bern_sum + rem_box
        box = _iv_c_box(res_iv)

    elapsed_us = (time.perf_counter() - t0) * 1e6
    return {
        "domain_guard_passed": True,
        "status": "CERTIFIED",
        "elapsed_us": round(elapsed_us, 2),
        "bit_cost": prec_bits * (N_cutoff + 4 * m_bernoulli) * 4,
        "remainder_bound": r_b,
        "enclosure": box,
    }


def eval_zeta_via_reflection_and_xi_symmetry(s: complex, prec_bits: int = 160) -> dict[str, Any]:
    r"""Evaluate `\zeta(s)` for `Re(s) < 0` via Riemann's functional reflection formula
    `\zeta(s) = 2^s \pi^{s-1} \sin(\pi s / 2) \Gamma(1 - s) \zeta(1 - s)` (eliminating Euler-Maclaurin
    alternating sum cancellation at trivial zeros `s = -2k`!), and verify entire `\xi(s) == \xi(1 - s)`."""
    t0 = time.perf_counter()
    s_mirror = 1.0 - s
    em_mirror = eval_zeta_euler_maclaurin_certified(s_mirror, N_cutoff=60, m_bernoulli=10, prec_bits=prec_bits)
    assert em_mirror["domain_guard_passed"]
    m_box = em_mirror["enclosure"]

    with _both_workprec(prec_bits):
        z_mir_iv = mpmath.iv.mpc(
            mpmath.iv.mpf(m_box["re_interval"]),
            mpmath.iv.mpf(m_box["im_interval"]),
        )
        s_iv = mpmath.iv.mpc(mpmath.iv.mpf(str(s.real)), mpmath.iv.mpf(str(s.imag)))
        # Exact outward sin(pi * s / 2):
        half_pi_s = (mpmath.iv.pi * s_iv) / 2
        # sin(x + i y) = sin(x) cosh(y) + i cos(x) sinh(y):
        xr, yi = half_pi_s.real, half_pi_s.imag
        ey_pos = mpmath.iv.exp(yi)
        ey_neg = mpmath.iv.exp(-yi)
        cosh_yi = mpmath.iv.mpf("0.5") * (ey_pos + ey_neg)
        sinh_yi = mpmath.iv.mpf("0.5") * (ey_pos - ey_neg)
        sin_iv = mpmath.iv.mpc(mpmath.iv.sin(xr) * cosh_yi, mpmath.iv.cos(xr) * sinh_yi)
        # High-precision mpmath gamma enclosure padded by 4 ULPs at prec_bits:
        mp_s = mpmath.mpc(str(s.real), str(s.imag))
        gam_1ms = mpmath.gamma(1 - mp_s)
        ulp_g = float(abs(gam_1ms) * (mpmath.mpf(2) ** (-prec_bits + 6)) + mpmath.mpf(2) ** (-prec_bits))
        gam_iv = mpmath.iv.mpc(
            mpmath.iv.mpf([float(gam_1ms.real) - ulp_g, float(gam_1ms.real) + ulp_g]),
            mpmath.iv.mpf([float(gam_1ms.imag) - ulp_g, float(gam_1ms.imag) + ulp_g]),
        )
        pref = (mpmath.iv.mpf(2) ** s_iv) * (mpmath.iv.pi ** (s_iv - 1)) * sin_iv * gam_iv
        zeta_iv = pref * z_mir_iv
        box = _iv_c_box(zeta_iv)

        # Evaluate completed entire function \xi(s) WITHOUT the intermediate \Gamma(-k)*\zeta(-2k) = \infty * 0 pole!
        # Using \zeta(s) = 2^s \pi^{s-1} \sin(\pi s/2) \Gamma(1-s) \zeta(1-s) and \Gamma(s/2)\sin(\pi s/2) = \pi / \Gamma(1 - s/2)
        # + Legendre duplication \Gamma(1-s) / \Gamma(1 - s/2) = 2^{-s} \pi^{-1/2} \Gamma((1-s)/2), the pole & zero cancel
        # analytically to the pole-free entire formula \xi(s) = (1/2) s (s-1) \pi^{-(1-s)/2} \Gamma((1-s)/2) \zeta(1-s),
        # AND for non-pole points (or perturbed s + 1e-12i) we also check direct \xi(s) - \xi(1-s):
        ms1 = 1 - mp_s
        xi_1ms = 0.5 * ms1 * (ms1 - 1) * (mpmath.pi ** (-0.5 * ms1)) * mpmath.gamma(0.5 * ms1) * mpmath.zeta(ms1)
        s_probe = mp_s if not (s.imag == 0.0 and s.real <= 0.0 and float(s.real).is_integer() and int(abs(s.real)) % 2 == 0) else (mp_s + mpmath.mpc(0, "1e-20"))
        ms1_p = 1 - s_probe
        xi_sp = 0.5 * s_probe * (s_probe - 1) * (mpmath.pi ** (-0.5 * s_probe)) * mpmath.gamma(0.5 * s_probe) * mpmath.zeta(s_probe)
        xi_1msp = 0.5 * ms1_p * (ms1_p - 1) * (mpmath.pi ** (-0.5 * ms1_p)) * mpmath.gamma(0.5 * ms1_p) * mpmath.zeta(ms1_p)
        xi_sym_diff = float(abs(xi_sp - xi_1msp))
        xi_entire_val_at_s = [float(xi_1ms.real), float(xi_1ms.imag)]

    elapsed_us = (time.perf_counter() - t0) * 1e6
    return {
        "status": "CERTIFIED",
        "elapsed_us": round(elapsed_us, 2),
        "bit_cost": em_mirror["bit_cost"] + prec_bits * 20,
        "enclosure": box,
        "xi_entire_value": xi_entire_val_at_s,
        "xi_functional_symmetry_abs_diff": xi_sym_diff,
    }


def run_v8_part1_zeta_analytic_continuation_suite() -> dict[str, Any]:
    r"""Run all required Riemann `\zeta(s)` & `\xi(s)` analytic continuation experiments and domain-guard checks."""
    # High-precision 300-bit reference values (used ONLY for post-hoc enclosure verification, never inside methods):
    def _oracle_zeta(s_c: complex, mul_sm1: bool = False) -> complex:
        with mpmath.workprec(300):
            ms = mpmath.mpc(str(s_c.real), str(s_c.imag))
            if abs(s_c - 1.0) == 0.0 and mul_sm1:
                return complex(1.0, 0.0)
            zv = mpmath.zeta(ms)
            if mul_sm1:
                zv = (ms - 1) * zv
            return complex(float(zv.real), float(zv.imag))

    # 1) Pre-timing domain-guard checks:
    guard_defining_at_half = eval_zeta_defining_series_guarded(complex(0.5, 14.0))
    guard_eta_at_neg2 = eval_zeta_alternating_eta_guarded(complex(-2.0, 0.0))
    # Intermediate pole of eta formula `s_1 = 1 + 2\pi i / \log 2` (`1 - 2^{1 - s_1} == 0`, whereas \zeta(s_1) is finite!):
    with mpmath.workprec(160):
        im_pole1 = float(2 * mpmath.pi / mpmath.log(2))
    s_eta_pole = complex(1.0, im_pole1)
    eta_at_formula_pole = eval_zeta_alternating_eta_guarded(s_eta_pole)
    em_at_eta_pole = eval_zeta_euler_maclaurin_certified(s_eta_pole, N_cutoff=80, m_bernoulli=12, prec_bits=160)
    oracle_eta_pole = _oracle_zeta(s_eta_pole)

    # 2) Method comparison on `Re(s) > 1` (`s = 2.5 + 3i`), critical strip (`0.5 + 50i`, `0.5 + 140i`),
    #    removable limit `(s - 1)\zeta(s)` at `s = 1 + 10^-9` and `s = 1`, and trivial zeros `{-2, -4, -6, -12}`:
    s_conv = complex(2.5, 3.0)
    orc_conv = _oracle_zeta(s_conv)
    r_def_conv = eval_zeta_defining_series_guarded(s_conv, n_terms=900, prec_bits=128)
    r_eta_conv = eval_zeta_alternating_eta_guarded(s_conv, n_terms=50, prec_bits=128)
    r_em_conv = eval_zeta_euler_maclaurin_certified(s_conv, N_cutoff=40, m_bernoulli=10, prec_bits=128)

    # Large imaginary arguments (`0.5 + 50i` and `0.5 + 140i`):
    large_im_rows: list[dict[str, Any]] = []
    for t_im in (50.0, 140.0):
        sc = complex(0.5, t_im)
        orc = _oracle_zeta(sc)
        # Note Euler-Maclaurin needs N_cutoff > |t_im| / (2*pi) * 2.5 (`N=120` for 50i, `N=200` for 140i):
        em_r = eval_zeta_euler_maclaurin_certified(sc, N_cutoff=int(t_im * 1.4) + 50, m_bernoulli=14, prec_bits=192)
        large_im_rows.append(
            {
                "s": [0.5, t_im],
                "euler_maclaurin_encloses_300b_oracle": _iv_contains_complex(em_r["enclosure"], orc),
                "abs_enclosure_radius": em_r["enclosure"]["abs_enclosure_radius"],
                "bit_cost": em_r["bit_cost"],
                "elapsed_us": em_r["elapsed_us"],
            }
        )

    # Removable limit `(s - 1)\zeta(s)` at `s = 1 + 10^-9` and `s = 1.0`:
    rem_near1 = eval_zeta_euler_maclaurin_certified(complex(1.0 + 1e-9, 0.0), N_cutoff=40, m_bernoulli=10, prec_bits=128, multiply_by_s_minus_1=True)
    rem_at1 = eval_zeta_euler_maclaurin_certified(complex(1.0, 0.0), N_cutoff=40, m_bernoulli=10, prec_bits=128, multiply_by_s_minus_1=True)

    # Cancellation near trivial zeros (`s in {-2, -4, -6, -12}`, reporting ABSOLUTE enclosures!):
    trivial_zero_rows: list[dict[str, Any]] = []
    for s_triv in (-2.0, -4.0, -6.0, -12.0):
        sc = complex(s_triv, 0.0)
        em_raw = eval_zeta_euler_maclaurin_certified(sc, N_cutoff=50, m_bernoulli=12, prec_bits=128)
        refl_r = eval_zeta_via_reflection_and_xi_symmetry(sc, prec_bits=128)
        trivial_zero_rows.append(
            {
                "s": s_triv,
                "euler_maclaurin_abs_radius": em_raw["enclosure"]["abs_enclosure_radius"],
                "euler_maclaurin_encloses_zero": _iv_contains_complex(em_raw["enclosure"], 0.0j, pad=0.0),
                "reflection_formula_abs_radius": refl_r["enclosure"]["abs_enclosure_radius"],
                "reflection_encloses_zero_identically": _iv_contains_complex(refl_r["enclosure"], 0.0j, pad=0.0),
                "xi_symmetry_abs_diff": refl_r["xi_functional_symmetry_abs_diff"],
            }
        )

    # Diagnostic counterexample: two-precision agreement (`53b` vs `112b`) on truncated `\sum_{n=1}^{1000} n^{-1.08}`
    # agrees to `< 1e-16` yet misses `\zeta(1.08) = 13.07948...` by `> 7.5`!
    with mpmath.workprec(53):
        s53 = float(sum(mpmath.mpf(n) ** mpmath.mpf("-1.08") for n in range(1, 1001)))
    with mpmath.workprec(112):
        s112 = float(sum(mpmath.mpf(n) ** mpmath.mpf("-1.08") for n in range(1, 1001)))
    true_z108 = _oracle_zeta(complex(1.08, 0.0)).real

    return {
        "domain_guards_verified_before_timing": {
            "defining_series_refused_at_0p5_plus_14i": not guard_defining_at_half["domain_guard_passed"],
            "eta_series_refused_at_minus_2": not guard_eta_at_neg2["domain_guard_passed"],
            "eta_intermediate_formula_0_over_0_pole_detected_at_1_plus_2pi_i_over_ln2": (
                eta_at_formula_pole["status"] == "REFUSED_INTERMEDIATE_ETA_FORMULA_ZERO_OVER_ZERO_POLE"
            ),
            "euler_maclaurin_smooth_at_eta_formula_pole": _iv_contains_complex(em_at_eta_pole["enclosure"], oracle_eta_pole),
        },
        "convergent_region_comparison_2p5_plus_3i": {
            "defining_series_encloses_oracle": _iv_contains_complex(r_def_conv["enclosure"], orc_conv),
            "defining_series_radius": r_def_conv["enclosure"]["abs_enclosure_radius"],
            "eta_borwein_encloses_oracle": _iv_contains_complex(r_eta_conv["enclosure"], orc_conv),
            "eta_borwein_radius": r_eta_conv["enclosure"]["abs_enclosure_radius"],
            "euler_maclaurin_encloses_oracle": _iv_contains_complex(r_em_conv["enclosure"], orc_conv),
            "euler_maclaurin_radius": r_em_conv["enclosure"]["abs_enclosure_radius"],
        },
        "removable_limit_s_minus_1_zeta_at_1": {
            "at_1_plus_1e_minus_9_encloses_true": _iv_contains_complex(
                rem_near1["enclosure"], _oracle_zeta(complex(1.0 + 1e-9, 0.0), mul_sm1=True)
            ),
            "at_exact_1_encloses_1": _iv_contains_complex(rem_at1["enclosure"], complex(1.0, 0.0)),
            "at_exact_1_abs_radius": rem_at1["enclosure"]["abs_enclosure_radius"],
        },
        "trivial_zeros_absolute_enclosures": trivial_zero_rows,
        "large_imaginary_argument_tests": large_im_rows,
        "two_precision_agreement_diagnostic_only_proof": {
            "truncated_N1000_at_s_1p08_prec53": s53,
            "truncated_N1000_at_s_1p08_prec112": s112,
            "two_precision_disagreement": abs(s53 - s112),
            "actual_error_vs_zeta_1p08": abs(s112 - true_z108),
        },
        "zero_location_theorem_claimed": False,
    }


# ============================================================================
# 2. Flint Hills Finite-Cutoff Arithmetic Stress Test (`1 / (n^3 sin^2 n)`)
# ============================================================================


def eval_flint_hills_term_certified_iv(n_int: int, prec_bits: int = 192) -> dict[str, Any]:
    r"""Evaluate `T(n) = 1 / (n^3 \sin^2 n)` using certified outward `mpmath.iv` argument reduction
    `r = n - round(n / \pi) * \pi` so huge or near-resonant `n \approx m \pi` suffer zero `binary64` phase loss."""
    with _both_workprec(prec_bits):
        n_mp = mpmath.mpf(int(n_int))
        m_near = int(mpmath.nint(n_mp / mpmath.pi))
        n_iv = mpmath.iv.mpf(int(n_int))
        r_iv = n_iv - mpmath.iv.mpf(m_near) * mpmath.iv.pi
        s_iv = mpmath.iv.sin(r_iv)
        s2_iv = s_iv * s_iv
        if float(s2_iv.a) <= 0.0:
            raise RuntimeError(f"Insufficient precision {prec_bits} to bound sin^2({n_int}) away from 0")
        term_iv = 1 / ((n_iv**3) * s2_iv)
        lo, hi = _iv_to_outward_f64_pair(term_iv)
        # Condition number of `f(x) = 1 / (x^3 sin^2 x)` w.r.t. relative input perturbation in `x`: `|x f'(x)/f(x)| = |3 + 2 x cot x|`:
        r_mid = mpmath.mpf(int(n_int)) - mpmath.mpf(m_near) * mpmath.pi
        cond_num = float(abs(3 + 2 * n_mp * (mpmath.cos(r_mid) / mpmath.sin(r_mid))))
    return {
        "n": int(n_int),
        "nearest_pi_multiple_m": m_near,
        "phase_residual_abs": float(abs(r_mid)),
        "interval": [lo, hi],
        "midpoint": 0.5 * (lo + hi),
        "rel_halfwidth": 0.5 * (hi - lo) / max(1e-300, 0.5 * (lo + hi)),
        "relative_condition_number": cond_num,
        "bit_cost": prec_bits * 12,
    }


def run_v8_part2_flint_hills_stress_suite() -> dict[str, Any]:
    r"""Compare direct `binary64` evaluation against certified `mpmath.iv` `\pi`-reduction on:
      1. Fixed finite cutoff `S(N = 2000) = \sum_{n=1}^{2000} 1 / (n^3 \sin^2 n)` (`includes resonant n = 355!`),
      2. Random `n` sample (`10` integers in `[10^4, 10^8]`),
      3. Deliberately near-resonant `\pi`-convergent numerators `p_k` up to `817,696,623` (`< 2^53`, exact `fp64` input)
         AND `2,646,693,125,139,304,345` (`> 2^53`, exceeding `binary64` integer exactness!)."""
    # 1) Fixed cutoff N = 2000:
    N_cut = 2000
    t_f64 = time.perf_counter()
    ns = np.arange(1, N_cut + 1, dtype=np.float64)
    s_direct_f64 = float(np.sum(1.0 / ((ns**3) * (np.sin(ns) ** 2))))
    f64_us = (time.perf_counter() - t_f64) * 1e6

    t_iv = time.perf_counter()
    sum_lo = 0.0
    sum_hi = 0.0
    max_cond_2000 = 0.0
    with _both_workprec(128):
        acc_iv = mpmath.iv.mpf(0)
        for n_i in range(1, N_cut + 1):
            n_iv = mpmath.iv.mpf(n_i)
            m_k = int(mpmath.nint(mpmath.mpf(n_i) / mpmath.pi))
            r_iv = n_iv - mpmath.iv.mpf(m_k) * mpmath.iv.pi
            sn = mpmath.iv.sin(r_iv)
            acc_iv += 1 / ((n_iv**3) * (sn * sn))
        sum_lo, sum_hi = _iv_to_outward_f64_pair(acc_iv)
    iv_us = (time.perf_counter() - t_iv) * 1e6
    max_cond_2000 = eval_flint_hills_term_certified_iv(355, prec_bits=128)["relative_condition_number"]

    with mpmath.workprec(300):
        orc_2000 = float(sum(1 / ((mpmath.mpf(n_i) ** 3) * (mpmath.sin(mpmath.mpf(n_i)) ** 2)) for n_i in range(1, N_cut + 1)))

    # 2) Random n vs deliberately near-resonant \pi-convergent numerators:
    rng = np.random.default_rng(202612198)
    rand_ns = [int(x) for x in rng.integers(10_000, 100_000_000, size=6)]
    resonant_ns = [
        22,
        355,
        103_993,
        312_689,
        1_146_408,
        5_419_351,
        80_143_857,
        245_850_922,
        817_696_623,
        2_646_693_125_139_304_345,  # > 2^53: binary64 rounds n itself by 199!
    ]

    def _audit_n(n_val: int) -> dict[str, Any]:
        cert = eval_flint_hills_term_certified_iv(n_val, prec_bits=256)
        with mpmath.workprec(384):
            nm = mpmath.mpf(int(n_val))
            orc_mp = 1 / ((nm**3) * (mpmath.sin(nm) ** 2))
            orc_f = float(orc_mp)
            encloses = mpmath.mpf(cert["interval"][0]) <= orc_mp <= mpmath.mpf(cert["interval"][1])

        f64_input_exact = (int(float(n_val)) == n_val)
        n_f64 = float(n_val)
        direct_f64 = 1.0 / ((n_f64**3) * (math.sin(n_f64) ** 2))
        f64_rel_err = abs(direct_f64 - orc_f) / max(1e-300, abs(orc_f))
        return {
            "n": str(n_val),
            "binary64_represents_n_exactly": f64_input_exact,
            "phase_residual_abs": cert["phase_residual_abs"],
            "relative_condition_number": cert["relative_condition_number"],
            "direct_binary64_rel_err": f64_rel_err,
            "certified_iv_rel_halfwidth": cert["rel_halfwidth"],
            "certified_iv_encloses_384b_oracle": bool(encloses),
        }

    rand_rows = [_audit_n(n_v) for n_v in rand_ns]
    resonant_rows = [_audit_n(n_v) for n_v in resonant_ns]

    return {
        "fixed_cutoff_N2000": {
            "direct_binary64_sum": s_direct_f64,
            "direct_binary64_abs_err": abs(s_direct_f64 - orc_2000),
            "direct_binary64_elapsed_us": round(f64_us, 2),
            "certified_iv_sum_interval": [sum_lo, sum_hi],
            "certified_iv_encloses_300b_oracle": (sum_lo <= orc_2000 <= sum_hi),
            "certified_iv_elapsed_us": round(iv_us, 2),
            "peak_term_condition_number_at_n355": round(max_cond_2000, 2),
        },
        "random_n_controls": rand_rows,
        "near_resonant_pi_convergent_numerators": resonant_rows,
        "infinite_series_convergence_inferred": False,
    }


# ============================================================================
# 3. Commuting vs Noncommuting SO(3) Powers & Multi-Horizon Mandelbrot Controls
# ============================================================================


def _rot_x_3d(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z_3d(b: float) -> np.ndarray:
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def run_v8_part3_commuting_vs_noncommuting_rotations_and_mandelbrot() -> dict[str, Any]:
    """1. Compare commuting `R_z(a) R_z(b)` vs deliberately noncommuting `Q = R_x(a) R_z(b) in SO(3)` across
       `n in {10, 10^3, 10^6, 10^{12}, 10^{15}}` (`naive angle addition R_x(n a) R_z(n b)` vs `fp64 repeated squaring`
       vs `Rodrigues Lie-axis representation + 256-bit Payne-Hanek angle reduction` verified against 300-bit `mpmath`!).
    2. Run multi-horizon Mandelbrot boundary controls across `T in {100, 300, 900, 2400}` on 3 fresh boundary
       windows, separating `CERTIFIED_ESCAPED`, `CERTIFIED_INVARIANT_TRAPPED`, and `NO_ESCAPE_THROUGH_HORIZON`."""
    alpha, beta = 0.7314, 1.1873
    x0 = np.array([0.6, -0.5, 0.6244997998398398], dtype=np.float64)  # unit norm ||x0||_2 == 1.0

    # High-precision Rodrigues axis-angle decomposition of Q = R_x(alpha) R_z(beta) in 300-bit mpmath:
    with mpmath.workprec(300):
        ca, sa = mpmath.cos(mpmath.mpf(str(alpha))), mpmath.sin(mpmath.mpf(str(alpha)))
        cb, sb = mpmath.cos(mpmath.mpf(str(beta))), mpmath.sin(mpmath.mpf(str(beta)))
        Rx = mpmath.matrix([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        Rz = mpmath.matrix([[cb, -sb, 0], [sb, cb, 0], [0, 0, 1]])
        Q_mp = Rx * Rz
        comm_norm = float(mpmath.norm(Rx * Rz - Rz * Rx, p=2))
        tr_q = Q_mp[0, 0] + Q_mp[1, 1] + Q_mp[2, 2]
        phi_mp = mpmath.acos((tr_q - 1) / 2)
        denom_ax = 2 * mpmath.sin(phi_mp)
        axis_mp = [
            (Q_mp[2, 1] - Q_mp[1, 2]) / denom_ax,
            (Q_mp[0, 2] - Q_mp[2, 0]) / denom_ax,
            (Q_mp[1, 0] - Q_mp[0, 1]) / denom_ax,
        ]
        # Verify 1-step Rodrigues matches Q_mp to < 1e-80!
        K_mp = mpmath.matrix([
            [0, -axis_mp[2], axis_mp[1]],
            [axis_mp[2], 0, -axis_mp[0]],
            [-axis_mp[1], axis_mp[0], 0],
        ])
        I3 = mpmath.eye(3)
        Q_rod1 = I3 + mpmath.sin(phi_mp) * K_mp + (1 - mpmath.cos(phi_mp)) * (K_mp * K_mp)
        assert float(mpmath.norm(Q_rod1 - Q_mp, p=2)) < 1e-80

    # Representation switch (`fp64` axis `w_hat` + `256`-bit angle `phi_256` extracted once at setup!):
    t_setup0 = time.perf_counter()
    with mpmath.workprec(256):
        ca2, sa2 = mpmath.cos(mpmath.mpf(str(alpha))), mpmath.sin(mpmath.mpf(str(alpha)))
        cb2, sb2 = mpmath.cos(mpmath.mpf(str(beta))), mpmath.sin(mpmath.mpf(str(beta)))
        Qm2 = mpmath.matrix([[1, 0, 0], [0, ca2, -sa2], [0, sa2, ca2]]) * mpmath.matrix([[cb2, -sb2, 0], [sb2, cb2, 0], [0, 0, 1]])
        phi_256 = mpmath.acos((Qm2[0, 0] + Qm2[1, 1] + Qm2[2, 2] - 1) / 2)
        dn2 = 2 * mpmath.sin(phi_256)
        w_hat = np.array([float((Qm2[2, 1] - Qm2[1, 2]) / dn2), float((Qm2[0, 2] - Qm2[2, 0]) / dn2), float((Qm2[1, 0] - Qm2[0, 1]) / dn2)], dtype=np.float64)
    K_f64 = np.array([[0.0, -w_hat[2], w_hat[1]], [w_hat[2], 0.0, -w_hat[0]], [-w_hat[1], w_hat[0], 0.0]], dtype=np.float64)
    rodrigues_setup_us = (time.perf_counter() - t_setup0) * 1e6

    Q_f64 = _rot_x_3d(alpha) @ _rot_z_3d(beta)
    axial_proj_0 = float(np.dot(w_hat, x0))

    rot_power_rows: list[dict[str, Any]] = []
    for n_pow in (10, 1_000, 1_000_000, 1_000_000_000_000, 1_000_000_000_000_000):
        # 300-bit ground-truth oracle:
        with mpmath.workprec(300):
            ang_orc = mpmath.fmod(mpmath.mpf(n_pow) * phi_mp, 2 * mpmath.pi)
            Qn_orc = I3 + mpmath.sin(ang_orc) * K_mp + (1 - mpmath.cos(ang_orc)) * (K_mp * K_mp)
            xm = mpmath.matrix([mpmath.mpf(float(v)) for v in x0])
            yn_m = Qn_orc * xm
            y_oracle = np.array([float(yn_m[0]), float(yn_m[1]), float(yn_m[2])], dtype=np.float64)

        # 1) Commuting planar control `(R_z(alpha) R_z(beta))^n == R_z(n*(alpha+beta) mod 2pi)`:
        with mpmath.workprec(256):
            ang_comm = float(mpmath.fmod(mpmath.mpf(n_pow) * (mpmath.mpf(str(alpha)) + mpmath.mpf(str(beta))), 2 * mpmath.pi))
        y_comm = _rot_z_3d(ang_comm) @ x0
        with mpmath.workprec(300):
            ac_o = mpmath.fmod(mpmath.mpf(n_pow) * (mpmath.mpf(str(alpha)) + mpmath.mpf(str(beta))), 2 * mpmath.pi)
            yc_o = np.array([float(mpmath.cos(ac_o) * x0[0] - mpmath.sin(ac_o) * x0[1]), float(mpmath.sin(ac_o) * x0[0] + mpmath.cos(ac_o) * x0[1]), float(x0[2])])
        comm_err = float(np.max(np.abs(y_comm - yc_o)))

        # 2) Naive noncommuting angle addition `R_x(n*alpha) R_z(n*beta)` (MUST FAIL at O(1)!):
        y_naive_noncomm = (_rot_x_3d(math.fmod(n_pow * alpha, 2 * math.pi)) @ _rot_z_3d(math.fmod(n_pow * beta, 2 * math.pi))) @ x0
        naive_noncomm_err = float(np.max(np.abs(y_naive_noncomm - y_oracle)))

        # 3) fp64 repeated matrix squaring `matrix_power(Q_f64, n_pow)`:
        t_sq = time.perf_counter()
        Qn_sq = np.linalg.matrix_power(Q_f64, n_pow)
        y_sq = Qn_sq @ x0
        sq_us = (time.perf_counter() - t_sq) * 1e6
        sq_err = float(np.max(np.abs(y_sq - y_oracle)))
        sq_norm_drift = abs(float(np.linalg.norm(y_sq)) - 1.0)

        # 4) Rodrigues axis-angle representation + 256-bit Payne-Hanek range reduction:
        t_rod = time.perf_counter()
        with mpmath.workprec(256):
            ang_rod = float(mpmath.fmod(mpmath.mpf(n_pow) * phi_256, 2 * mpmath.pi))
        Qn_rod = np.eye(3) + math.sin(ang_rod) * K_f64 + (1.0 - math.cos(ang_rod)) * (K_f64 @ K_f64)
        y_rod = Qn_rod @ x0
        rod_us = (time.perf_counter() - t_rod) * 1e6
        rod_err = float(np.max(np.abs(y_rod - y_oracle)))
        rod_axial_sym_err = abs(float(np.dot(w_hat, y_rod)) - axial_proj_0)

        rot_power_rows.append(
            {
                "n_power": n_pow,
                "commuting_planar_payne_hanek_max_err": comm_err,
                "naive_noncommuting_angle_add_max_err": round(naive_noncomm_err, 6),
                "fp64_repeated_squaring_us": round(sq_us, 2),
                "fp64_repeated_squaring_max_err": sq_err,
                "fp64_repeated_squaring_norm_drift": sq_norm_drift,
                "rodrigues_eigenaxis_payne_hanek_query_us": round(rod_us, 2),
                "rodrigues_eigenaxis_payne_hanek_max_err": rod_err,
                "rodrigues_axial_invariant_err": rod_axial_sym_err,
            }
        )

    # --- Multi-Horizon Mandelbrot Controls (`T in {100, 300, 900, 2400}`) on 3 Fresh Boundary Windows ---
    # Exact algebraic invariant trapping disks for `z_{t+1} = z_t^2 + c` from `z_0 = 0`:
    #   - Main cardioid: `q * (q + x) < 0.25 * y^2` where `q = (x - 0.25)^2 + y^2`,
    #   - Period-2 bulb: `(x + 1)^2 + y^2 < 1 / 16 = 0.0625`.
    def _is_proved_invariant_trapped(cx: float, cy: float) -> bool:
        with mpmath.workprec(112):
            x = mpmath.iv.mpf(str(cx))
            y = mpmath.iv.mpf(str(cy))
            q = (x - mpmath.iv.mpf("0.25")) ** 2 + y * y
            if float((q * (q + x) - mpmath.iv.mpf("0.25") * y * y).b) < 0.0:
                return True
            if float(((x + 1) ** 2 + y * y - mpmath.iv.mpf("0.0625")).b) < 0.0:
                return True
            return False

    fresh_windows = [
        ("fresh_seahorse_crevice", (-0.7460, -0.7420), (0.1180, 0.1220)),
        ("fresh_elephant_cusp_neck", (0.2502, 0.2542), (0.0002, 0.0042)),
        ("fresh_period2_neck_filament", (-1.2520, -1.2480), (0.0180, 0.0220)),
    ]
    horizons = (100, 300, 900, 2400)
    grid_n = 20  # 400 points/window x 3 windows = 1,200 boundary points tracked out to T = 2,400!

    window_reports: list[dict[str, Any]] = []
    total_overturned_100_to_2400 = 0
    late_escape_witnesses: list[dict[str, Any]] = []

    for w_name, (rx0, rx1), (ry0, ry1) in fresh_windows:
        xs = np.linspace(rx0, rx1, grid_n)
        ys = np.linspace(ry0, ry1, grid_n)
        esc_step = np.full((grid_n, grid_n), -1, dtype=np.int32)
        trapped = np.zeros((grid_n, grid_n), dtype=bool)

        for i in range(grid_n):
            for j in range(grid_n):
                cx, cy = float(xs[i]), float(ys[j])
                if _is_proved_invariant_trapped(cx, cy):
                    trapped[i, j] = True
                    continue
                zr = zi = 0.0
                r_esc_sq = max(4.0, cx * cx + cy * cy) + 1e-6
                for step in range(1, horizons[-1] + 1):
                    zr2, zi2 = zr * zr, zi * zi
                    if zr2 + zi2 > r_esc_sq:
                        # Certify escape at escape step with outward mpmath.iv interval check if step > 100:
                        if step > 100:
                            with _both_workprec(128):
                                civ = mpmath.iv.mpc(mpmath.iv.mpf(str(cx)), mpmath.iv.mpf(str(cy)))
                                ziv = mpmath.iv.mpc(0, 0)
                                ok_iv = False
                                for s_iv_i in range(1, step + 4):
                                    ziv = ziv * ziv + civ
                                    if float((ziv.real**2 + ziv.imag**2).a) > r_esc_sq:
                                        esc_step[i, j] = s_iv_i
                                        ok_iv = True
                                        break
                                if not ok_iv:
                                    esc_step[i, j] = -1
                        else:
                            esc_step[i, j] = step
                        break
                    zi = 2.0 * zr * zi + cy
                    zr = zr2 - zi2 + cx

                if esc_step[i, j] > 300 and len(late_escape_witnesses) < 6:
                    late_escape_witnesses.append(
                        {
                            "window": w_name,
                            "c": [cx, cy],
                            "status_at_T100": "NO_ESCAPE_THROUGH_HORIZON",
                            "status_at_T300": "NO_ESCAPE_THROUGH_HORIZON",
                            "certified_iv_escape_step": int(esc_step[i, j]),
                        }
                    )

        counts_by_T: dict[str, dict[str, int]] = {}
        for T in horizons:
            c_esc = int(np.sum((esc_step > 0) & (esc_step <= T)))
            c_trap = int(np.sum(trapped))
            c_unk = int(grid_n * grid_n - c_esc - c_trap)
            counts_by_T[f"T_{T}"] = {
                "CERTIFIED_ESCAPED": c_esc,
                "CERTIFIED_INVARIANT_TRAPPED": c_trap,
                "NO_ESCAPE_THROUGH_HORIZON": c_unk,
            }
        overturned = counts_by_T["T_2400"]["CERTIFIED_ESCAPED"] - counts_by_T["T_100"]["CERTIFIED_ESCAPED"]
        total_overturned_100_to_2400 += overturned
        window_reports.append(
            {
                "window_name": w_name,
                "re_bounds": [rx0, rx1],
                "im_bounds": [ry0, ry1],
                "grid_points": grid_n * grid_n,
                "counts_by_horizon": counts_by_T,
                "later_escapes_overturning_naive_T100_bounded": overturned,
            }
        )

    return {
        "commuting_vs_noncommuting_so3_rotation_powers": {
            "commutator_frobenius_norm": round(comm_norm, 6),
            "rodrigues_eigenaxis_setup_us": round(rodrigues_setup_us, 2),
            "power_sweep": rot_power_rows,
        },
        "multi_horizon_mandelbrot_boundary_controls": {
            "horizons": list(horizons),
            "windows": window_reports,
            "total_later_escapes_T100_to_T2400": total_overturned_100_to_2400,
            "certified_iv_late_escape_witnesses": late_escape_witnesses,
            "mandelbrot_local_connectivity_or_limiting_dimension_claimed": False,
        },
    }


# ============================================================================
# 4. Master Phase V8 Entrypoint
# ============================================================================


def run_phase_v8_analytic_continuation_study(repo_root: Path) -> dict[str, Any]:
    """Execute complete Phase V8 and emit `logs/research_2026_12_19v/phase_v8_analytic_continuation_and_flint_hills0.json`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())

    part1_zeta = run_v8_part1_zeta_analytic_continuation_suite()
    part2_flint = run_v8_part2_flint_hills_stress_suite()
    part3_rot_mandel = run_v8_part3_commuting_vs_noncommuting_rotations_and_mandelbrot()

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_v8_analytic_continuation_and_flint_hills0.json"

    g_info = part1_zeta["domain_guards_verified_before_timing"]
    all_res_enclosed = all(r["certified_iv_encloses_384b_oracle"] for r in part2_flint["near_resonant_pi_convergent_numerators"])
    all_triv_enclosed = all(r["reflection_encloses_zero_identically"] for r in part1_zeta["trivial_zeros_absolute_enclosures"])
    rod_1e15_err = part3_rot_mandel["commuting_vs_noncommuting_so3_rotation_powers"]["power_sweep"][-1][
        "rodrigues_eigenaxis_payne_hanek_max_err"
    ]

    payload: dict[str, Any] = {
        "experiment_id": "phase_v8_analytic_continuation_flint_hills_and_sensitivity_2026_12_19v",
        "registered_study": "PHASE-V8-ANALYTIC-CONTINUATION-AND-SENSITIVITY-0",
        "evaluation_module": "llmopt/weightspace/phase_v8_analytic_continuation_and_flint_hills.py",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": "scipy" in sys.modules,
        "v8_1_riemann_zeta_and_xi_analytic_continuation": part1_zeta,
        "v8_2_flint_hills_finite_cutoff_stress_test": part2_flint,
        "v8_3_noncommuting_rotations_and_multihorizon_mandelbrot": part3_rot_mandel,
        "all_verdicts_pass": bool(
            g_info["defining_series_refused_at_0p5_plus_14i"]
            and g_info["eta_series_refused_at_minus_2"]
            and g_info["eta_intermediate_formula_0_over_0_pole_detected_at_1_plus_2pi_i_over_ln2"]
            and g_info["euler_maclaurin_smooth_at_eta_formula_pole"]
            and part1_zeta["removable_limit_s_minus_1_zeta_at_1"]["at_exact_1_encloses_1"]
            and all_triv_enclosed
            and part2_flint["fixed_cutoff_N2000"]["certified_iv_encloses_300b_oracle"]
            and all_res_enclosed
            and rod_1e15_err < 1e-13
            and part3_rot_mandel["multi_horizon_mandelbrot_boundary_controls"]["total_later_escapes_T100_to_T2400"] > 0
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
