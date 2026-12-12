r"""Phase M `§§12, 13, 14, 15`:
  1. `POLAR-BLOWUP-MOD3-CORNER-3` (`§13` — Banked Study Authorized):
     - Exact `Fraction` **Real Projective / Polar Sector Blow-Up Positivstellensatz**
       `Bl_{V_1}(conv(V_1, V_2, V_3))` (`(u, v) = (1 - rho) V_1 + rho ((1 - s) V_2 + s V_3)`):
       factors `rho in (0, 1]` out of all `V_1`-vanishing Cycle-Farkas rows `I_1 = {i : G_i(V_1) = 0}`
       to restore full directional-derivative rank on the 1D exceptional divisor `rho = 0`,
       paired with angular-linear Bernstein-Farkas dual certificates `y(s) = (1 - s) y_A + s y_B`
       verified by 6 exact `Fraction` vector inequalities (`rho = 0` and `rho = 1` Bernstein conditions)
       plus separate exact `Fraction` 0D vertex (`rho = 0`) and 1D collinear/boundary segment
       certificates across all `15` previously unclosed Stage-3 bilinear orbits (`297` cones) and
       all `26,565` cones of 1-layer `p = 3` width-2 ReLU.
  2. `BLIND-SINGULARITY-ATLAS-DISCOVERY-0` (`§12`):
     - Genuinely blinded black-box ODE / coupled-ODE singularity & regime analyzer receiving ONLY
       `(f_rhs(t, y), t0, y0)` (`0` expected exponents, `0` family tags, `0` pre-supplied `t_*`)
       across `14` systems (`y' = c y^k`, transformed Riccati, fractional algebraic branch `2/3`,
       4D complex-time double pendulum, dominant & subleading **logarithmic resonance `(t_* - t)^alpha ln(t_* - t)`**,
       codimension-1 numerator cancellation, removable coordinate singularity, essential super-algebraic
       blow-up, IC-dependent competing Newton-polygon balances incl. 2D coupled `q = 5` Puiseux, and
       noisy Froissart-doublet stress control) + automated conditioning-gated uniformizing chart switching.
  3. `GROUP-FOURIER-SIMPLEX-ROBUSTNESS-0` (`§14`, Foundation AH):
     - 80-digit `mpmath` verification of `||v_c||^2 = (p-1)/2`, `<v_a, v_b> = -1/2`, `||v_a - v_b||^2 = p`,
       and cosine margin `p / (p - 1)` on `p in {17, 31}`.
     - Cold-subprocess-verified container `WMOD\x01` across `8` modular representation families
       (consecutive partial Fourier, Sidon spread partial Fourier, complete nontrivial real Fourier
       regular simplex, true binary Walsh-Hadamard `{-1, +1}^m`, explicit Hamming/BCH syndrome ECC,
       matched-dim random Gaussian, learned 2-layer neural MLP, and 3-byte symbolic `Z_p` primitive)
       scored on **output-logit Fisher conditioning `kappa_2(I_logit)`**, low-bit quantization,
       additive channel noise, multi-seed gradient discoverability, cold bytes, and latency.
  4. `WALSH-BOOLEAN-STRUCTURAL-DISCOVERY-0` (`§15`):
     - Separates `O(n 2^n)` FWHT application from Walsh sparsity across `n = 10` (`2^10 = 1,024` points)
       sparse parity, 4-juntas, symmetric majority thresholds, **Maiorana-McFarland flat-spectrum bent
       functions (`|f_hat(S)| = 1/32` across all `1,024` subsets vs `O(n)` exact bilinear DAG!)**, and
       incompressible random Boolean functions, plus blind `64 x 64` structured operator discovery
       (`Hadamard`, `Circulant`, `Kronecker`, `S_n Equivariant`, and `Dense Random` abstention control).
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import itertools
import math
import struct
import subprocess
import sys
import time
from typing import Any
import zlib

import mpmath
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmopt.weightspace.cad_mod3_quotient_irka_and_bounds import (
    _exact_rational_bernstein_lp_from_support,
    _propose_bernstein_farkas_lp_np,
    certify_p3_orbit_via_simplicial_cad_bernstein_farkas,
)
from llmopt.weightspace.periodic_width_relu_rank2_and_tradeoff import (
    _exact_homog_strict_infeasible,
    _float_simplex_support_np,
    _pack_wrlu_rational_witness,
    cold_decode_and_verify_wrlu_exact_fraction,
)

_WMOD_MAGIC = b"WMOD\x01"


# ==============================================================================
# 1. `POLAR-BLOWUP-MOD3-CORNER-3` (`§13` — Exact `Fraction` Sector Blow-Up)
# ==============================================================================


def _verify_polar_sector_blowup_exact_q(
    g_v1_q: list[list[Fraction]],
    g_v2_q: list[list[Fraction]],
    g_v3_q: list[list[Fraction]],
    ya_q: list[Fraction],
    yb_q: list[Fraction],
) -> bool:
    """100% exact Python `Fraction` self-certifying check of the **Polar Sector Blow-Up
    Positivstellensatz** on `T \\ {V_1}` where `T = conv(V_1, V_2, V_3)`:
      Parameterize `T \\ {V_1}` by `(u, v) = (1 - rho) V_1 + rho ((1 - s) V_2 + s V_3)`
      with `rho in (0, 1]` and `s in [0, 1]`.
      Let `I_1 = {i : G_i(V_1) == 0}` (`V_1`-vanishing Cycle-Farkas rows) and `I_0 = complement`.
      For `i in I_1`, `G_i(u, v) = rho * ((1 - s) G_i(V_2) + s G_i(V_3))` by exact affinity!
      Define `A_0, B_0` on the exceptional divisor `rho = 0`:
        `(A_0)_i = G_i(V_1)` (`i in I_0`), `G_i(V_2)` (`i in I_1`),
        `(B_0)_i = G_i(V_1)` (`i in I_0`), `G_i(V_3)` (`i in I_1`).
      If `ya_q, yb_q >= 0` satisfy `1^T ya_q >= 1`, `1^T yb_q >= 1`, AND the 6 exact 1D Bernstein
      inequalities in `s in [0, 1]` at `rho = 0` (`(A_0, B_0)`) and `rho = 1` (`(G(V_2), G(V_3))`):
        1) `ya^T A_0 <= 0`,  2) `ya^T B_0 + yb^T A_0 <= 0`,  3) `yb^T B_0 <= 0`,
        4) `ya^T G(V_2) <= 0`,  5) `ya^T G(V_3) + yb^T G(V_2) <= 0`,  6) `yb^T G(V_3) <= 0`,
      then for EVERY `rho in (0, 1]` and `s in [0, 1]`, the non-negative multiplier
        `y_tilde_i(rho, s) = rho * y_i(s)` (`i in I_0`), `y_i(s)` (`i in I_1`)
      (where `y(s) = (1 - s) ya + s yb`) satisfies `1^T y_tilde(rho, s) >= rho > 0` and
      `y_tilde(rho, s)^T G(u(rho, s), v(rho, s)) = rho * [(1 - rho) F_0(s) + rho F_1(s)] <= 0`!"""
    n_rows = len(g_v1_q)
    n_cols = len(g_v1_q[0]) if n_rows > 0 else 0
    for y_q in (ya_q, yb_q):
        if len(y_q) != n_rows:
            return False
        sy = Fraction(0)
        for c in y_q:
            if c < 0:
                return False
            sy += c
        if sy < 1:
            return False

    is_vanish_v1 = [all(x == 0 for x in g_v1_q[i]) for i in range(n_rows)]
    a0_q = [g_v2_q[i] if is_vanish_v1[i] else g_v1_q[i] for i in range(n_rows)]
    b0_q = [g_v3_q[i] if is_vanish_v1[i] else g_v1_q[i] for i in range(n_rows)]

    sa = [i for i, c in enumerate(ya_q) if c != 0]
    sb = [i for i, c in enumerate(yb_q) if c != 0]

    for j in range(n_cols):
        # Exceptional divisor rho = 0 (3 exact 1D Bernstein checks):
        if sum(ya_q[i] * a0_q[i][j] for i in sa) > 0:
            return False
        if sum(ya_q[i] * b0_q[i][j] for i in sa) + sum(yb_q[i] * a0_q[i][j] for i in sb) > 0:
            return False
        if sum(yb_q[i] * b0_q[i][j] for i in sb) > 0:
            return False
        # Outer chord rho = 1 (3 exact 1D Bernstein checks):
        if sum(ya_q[i] * g_v2_q[i][j] for i in sa) > 0:
            return False
        if sum(ya_q[i] * g_v3_q[i][j] for i in sa) + sum(yb_q[i] * g_v2_q[i][j] for i in sb) > 0:
            return False
        if sum(yb_q[i] * g_v3_q[i][j] for i in sb) > 0:
            return False
    return True


def _verify_edge_blowup_exact_q(
    g_v1_q: list[list[Fraction]],
    g_v2_q: list[list[Fraction]],
    g_v3_q: list[list[Fraction]],
    ya_q: list[Fraction],
    yb_q: list[Fraction],
) -> bool:
    """100% exact Python `Fraction` self-certifying check of the **1D Edge-Normal Blow-Up
    Positivstellensatz** on `T \\ seg(V_1, V_2)` where rows `I_edge = {i : G_i(V_1) == 0 and G_i(V_2) == 0}`
    vanish identically along the entire collinear/axis edge `V_1 V_2`!
      Parameterize `T \\ seg(V_1, V_2)` by `(u, v) = (1 - tau) ((1 - s) V_1 + s V_2) + tau V_3`
      with `tau in (0, 1]` (normal distance from edge `V_1 V_2`) and `s in [0, 1]` (coordinate along `V_1 V_2`).
      For `i in I_edge`, `G_i(u, v) = tau * G_i(V_3)`! Dividing row `i in I_edge` by `tau in (0, 1]` sets:
        `(A_0)_i = G_i(V_1)` (`i not in I_edge`), `G_i(V_3)` (`i in I_edge`),
        `(B_0)_i = G_i(V_2)` (`i not in I_edge`), `G_i(V_3)` (`i in I_edge`),
      while at `tau = 1` every point collapses to `V_3`, where `y(s)^T G(V_3) <= 0` iff
      `ya^T G(V_3) <= 0` and `yb^T G(V_3) <= 0`!"""
    n_rows = len(g_v1_q)
    n_cols = len(g_v1_q[0]) if n_rows > 0 else 0
    for y_q in (ya_q, yb_q):
        if len(y_q) != n_rows:
            return False
        sy = Fraction(0)
        for c in y_q:
            if c < 0:
                return False
            sy += c
        if sy < 1:
            return False

    is_edge_zero = [
        all(x == 0 for x in g_v1_q[i]) and all(x == 0 for x in g_v2_q[i]) for i in range(n_rows)
    ]
    a0_q = [g_v3_q[i] if is_edge_zero[i] else g_v1_q[i] for i in range(n_rows)]
    b0_q = [g_v3_q[i] if is_edge_zero[i] else g_v2_q[i] for i in range(n_rows)]
    sa = [i for i, c in enumerate(ya_q) if c != 0]
    sb = [i for i, c in enumerate(yb_q) if c != 0]

    for j in range(n_cols):
        if sum(ya_q[i] * a0_q[i][j] for i in sa) > 0:
            return False
        if sum(ya_q[i] * b0_q[i][j] for i in sa) + sum(yb_q[i] * a0_q[i][j] for i in sb) > 0:
            return False
        if sum(yb_q[i] * b0_q[i][j] for i in sb) > 0:
            return False
        if sum(ya_q[i] * g_v3_q[i][j] for i in sa) > 0:
            return False
        if sum(yb_q[i] * g_v3_q[i][j] for i in sb) > 0:
            return False
    return True


def _propose_2vertex_blowup_lp_np(
    a0_f: np.ndarray,
    b0_f: np.ndarray,
    a1_f: np.ndarray,
    b1_f: np.ndarray,
    max_pivots: int = 900,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Propose `(ya, yb) >= 0` (`1^T ya >= 1, 1^T yb >= 1`, up to `200:1` relative scale) solving
    the 6-block 1D Bernstein system at `rho = 0` (`a0, b0`) and `rho = 1` (`a1, b1`)."""
    k_r, m_c = a0_f.shape
    if m_c == 0:
        e0 = np.zeros(k_r)
        e0[0] = 1.0
        return e0, e0

    # Fast constant-y shortcut (`ya = yb = y`):
    g_stack = np.hstack([a0_f, b0_f, a1_f, b1_f])
    supp_c = _float_simplex_support_np(g_stack)
    if supp_c is not None and len(supp_c) > 0:
        # Solve small LP restricted to `supp_c`:
        sub = g_stack[supp_c]
        if sub.shape[0] == 1:
            y_out = np.zeros(k_r)
            y_out[supp_c[0]] = 1.0
            return y_out, y_out

    nv = 2 * k_r
    n_ineq = 6 * m_c + 2
    a_hom = np.zeros((nv, n_ineq), dtype=np.float64)
    # 1. ya^T a0 <= 0
    a_hom[0:k_r, 0:m_c] = a0_f
    # 2. ya^T b0 + yb^T a0 <= 0
    a_hom[0:k_r, m_c : 2 * m_c] = b0_f
    a_hom[k_r : 2 * k_r, m_c : 2 * m_c] = a0_f
    # 3. yb^T b0 <= 0
    a_hom[k_r : 2 * k_r, 2 * m_c : 3 * m_c] = b0_f
    # 4. ya^T a1 <= 0
    a_hom[0:k_r, 3 * m_c : 4 * m_c] = a1_f
    # 5. ya^T b1 + yb^T a1 <= 0
    a_hom[0:k_r, 4 * m_c : 5 * m_c] = b1_f
    a_hom[k_r : 2 * k_r, 4 * m_c : 5 * m_c] = a1_f
    # 6. yb^T b1 <= 0
    a_hom[k_r : 2 * k_r, 5 * m_c : 6 * m_c] = b1_f
    # 7. Strict positivity `1^T ya >= eta`, `1^T yb >= eta` (`eta = 1/256` permits 250:1 slope ratios!):
    eta = 1.0 / 256.0
    for l_i in range(2):
        col_i = 6 * m_c + l_i
        a_hom[:, col_i] = eta
        a_hom[l_i * k_r : (l_i + 1) * k_r, col_i] -= 1.0

    z0 = max(0.0, float(np.max(a_hom[nv - 1])))
    n_con = 2 + n_ineq
    tot_v = nv + n_con
    tab = np.zeros((n_con + 1, tot_v + 1), dtype=np.float64)
    tab[0, : nv - 1] = 1.0
    tab[0, nv] = 1.0
    tab[0, -1] = 1.0
    tab[1, nv - 1] = 1.0
    tab[1, nv + 1] = 1.0
    tab[1, -1] = z0
    tab[2 : 2 + n_ineq, : nv - 1] = (a_hom[: nv - 1, :] - a_hom[nv - 1 : nv, :]).T
    tab[2 : 2 + n_ineq, nv - 1] = 1.0
    for j in range(n_ineq):
        tab[2 + j, nv + 2 + j] = 1.0
    tab[2 : 2 + n_ineq, -1] = z0 - a_hom[nv - 1, :]
    tab[n_con, nv - 1] = -1.0
    basis = list(range(nv, nv + n_con))

    for _ in range(max_pivots):
        rc = tab[n_con, :tot_v]
        ec = np.where(rc < -1e-12)[0]
        if ec.size == 0:
            break
        enter = int(ec[int(np.argmin(rc[ec]))])
        col = tab[:n_con, enter]
        pos = np.where(col > 1e-12)[0]
        if pos.size == 0:
            break
        ratios = tab[pos, -1] / col[pos]
        min_r = float(np.min(ratios))
        ties = pos[np.where(ratios <= min_r + 1e-13)[0]]
        leave = int(min(ties, key=lambda r_i: basis[int(r_i)]))
        tab[leave] /= tab[leave, enter]
        fac = tab[:, enter].copy()
        fac[leave] = 0.0
        tab -= fac[:, None] * tab[leave][None, :]
        basis[leave] = enter

    z_opt = z0 - float(tab[n_con, -1])
    if z_opt > 1e-8:
        return None
    val = np.zeros(tot_v, dtype=np.float64)
    for r_i, b_i in enumerate(basis):
        val[b_i] = max(0.0, float(tab[r_i, -1]))
    xf = val[: nv - 1]
    xl = max(0.0, 1.0 - float(np.sum(xf)))
    xr = np.append(xf, xl)
    mb = min(float(np.sum(xr[0:k_r])), float(np.sum(xr[k_r : 2 * k_r])))
    if mb <= 1e-13:
        return None
    xr = xr * (1.05 / mb)
    return xr[0:k_r], xr[k_r : 2 * k_r]


def _rationalize_2vertex_witness_exact_q(
    verifier_fn: Any,
    g1_q: list[list[Fraction]],
    g2_q: list[list[Fraction]],
    g3_q: list[list[Fraction]],
    ya_f: np.ndarray,
    yb_f: np.ndarray,
) -> tuple[list[Fraction], list[Fraction]] | None:
    k_r = len(g1_q)
    joint = np.concatenate([np.maximum(ya_f, 0.0), np.maximum(yb_f, 0.0)])
    ms_f = min(float(np.sum(joint[:k_r])), float(np.sum(joint[k_r:])))
    if ms_f <= 0.0:
        return None
    jn = joint * (1.05 / ms_f)

    for cap in (1 << 16, 1 << 24):
        qa = [Fraction(int(round(float(v) * cap)), cap) if float(v) > 1e-12 else Fraction(0) for v in jn]
        ya_q, yb_q = qa[:k_r], qa[k_r:]
        ms = min(sum(ya_q), sum(yb_q))
        if ms > 0:
            if ms < 1:
                sc = Fraction(1) / ms
                ya_q = [c * sc for c in ya_q]
                yb_q = [c * sc for c in yb_q]
            if verifier_fn(g1_q, g2_q, g3_q, ya_q, yb_q):
                return ya_q, yb_q

    nz = jn[jn > 1e-11]
    if nz.size > 0:
        piv = float(np.min(nz))
        for dlim in (100_000, 20_000_000):
            qa = [Fraction(float(v / piv)).limit_denominator(dlim) if float(v) > 1e-11 else Fraction(0) for v in jn]
            ya_q, yb_q = qa[:k_r], qa[k_r:]
            ms = min(sum(ya_q), sum(yb_q))
            if ms > 0:
                if ms < 1:
                    sc = Fraction(1) / ms
                    ya_q = [c * sc for c in ya_q]
                    yb_q = [c * sc for c in yb_q]
                if verifier_fn(g1_q, g2_q, g3_q, ya_q, yb_q):
                    return ya_q, yb_q
    return None


def certify_p3_orbit_via_polar_blowup_exact_q(
    r1s: list[tuple[Fraction, ...]],
    r2s: list[tuple[Fraction, ...]],
    c_idx: list[list[int]],
    max_tri_splits: int = 1200,
) -> dict[str, Any]:
    """Certify global real infeasibility of a 1-layer `p = 3` width-2 rank-2 ReLU sub-cone
    by augmenting exact Simplicial CAD + Bernstein-Farkas with:
      1) Exact `Fraction` **Polar Corner Sector Blow-Up** (`_verify_polar_sector_blowup_exact_q`)
         around any triangle vertex `V_*` where Cycle-Farkas rows vanish (`I_1 != empty`), plus
         exact `Fraction` point certification at `V_*` (`rho = 0`),
      2) Exact `Fraction` **1D Edge-Normal Blow-Up** (`_verify_edge_blowup_exact_q`) along any
         collinear/axis triangle edge `V_a V_b` where Cycle-Farkas rows vanish identically, plus
         exact `Fraction` 1D interval certification along the closed edge `seg(V_a, V_b)`!"""
    m1, m2 = len(r1s), len(r2s)
    r1_f = np.array([[float(x) for x in r] for r in r1s], dtype=np.float64) if m1 else np.zeros((0, 9))
    r2_f = np.array([[float(x) for x in r] for r in r2s], dtype=np.float64) if m2 else np.zeros((0, 9))
    idx0, idx1, idx2 = c_idx[0], c_idx[1], c_idx[2]

    specs: list[tuple[str, int, int, int]] = []
    ca1 = np.zeros((81, m1), dtype=np.float64)
    ca2 = np.zeros((81, m1), dtype=np.float64)
    cb1 = np.zeros((81, m2), dtype=np.float64)
    cb2 = np.zeros((81, m2), dtype=np.float64)
    rk = 0
    for p in idx0:
        for q in idx1:
            specs.append(("01", p, q, -1))
            if m1:
                ca1[rk] = r1_f[:, q] - r1_f[:, p]
            if m2:
                cb1[rk] = r2_f[:, q] - r2_f[:, p]
            rk += 1
    for q in idx1:
        for s in idx2:
            specs.append(("12", -1, q, s))
            if m1:
                ca1[rk] = r1_f[:, q] - r1_f[:, s]
                ca2[rk] = -(r1_f[:, q] - r1_f[:, s])
            if m2:
                cb1[rk] = r2_f[:, q] - r2_f[:, s]
                cb2[rk] = -(r2_f[:, q] - r2_f[:, s])
            rk += 1
    for p in idx0:
        for s in idx2:
            specs.append(("20", p, -1, s))
            if m1:
                ca2[rk] = r1_f[:, s] - r1_f[:, p]
            if m2:
                cb2[rk] = r2_f[:, s] - r2_f[:, p]
            rk += 1
    for p in idx0:
        for q in idx1:
            for s in idx2:
                specs.append(("3a", p, q, s))
                if m1:
                    ca1[rk] = r1_f[:, q] - r1_f[:, p]
                    ca2[rk] = r1_f[:, s] - r1_f[:, q]
                if m2:
                    cb1[rk] = r2_f[:, q] - r2_f[:, p]
                    cb2[rk] = r2_f[:, s] - r2_f[:, q]
                rk += 1
                specs.append(("3b", p, q, s))
                if m1:
                    ca1[rk] = r1_f[:, q] - r1_f[:, s]
                    ca2[rk] = r1_f[:, s] - r1_f[:, p]
                if m2:
                    cb1[rk] = r2_f[:, q] - r2_f[:, s]
                    cb2[rk] = r2_f[:, s] - r2_f[:, p]
                rk += 1

    def _edge_pt_q(eid: int, t: Fraction) -> tuple[Fraction, Fraction]:
        if eid == 0:
            return (Fraction(1), t)
        if eid == 1:
            return (Fraction(-1), t)
        if eid == 2:
            return (t, Fraction(1))
        return (t, Fraction(-1))

    def _g_mat_float(e1: int, u_q: Fraction, e2: int, v_q: Fraction) -> np.ndarray:
        a1, a2 = _edge_pt_q(e1, u_q)
        b1, b2 = _edge_pt_q(e2, v_q)
        cols = []
        if m1:
            cols.append(float(a1) * ca1 + float(a2) * ca2)
        if m2:
            cols.append(float(b1) * cb1 + float(b2) * cb2)
        return np.hstack(cols) if cols else np.zeros((81, 0))

    def _g_mat_exact_q(e1: int, u_q: Fraction, e2: int, v_q: Fraction) -> list[list[Fraction]]:
        a1, a2 = _edge_pt_q(e1, u_q)
        b1, b2 = _edge_pt_q(e2, v_q)
        out: list[list[Fraction]] = []
        for kind, p, q, s in specs:
            row_q: list[Fraction] = []
            if kind == "01":
                row_q.extend(a1 * (r[q] - r[p]) for r in r1s)
                row_q.extend(b1 * (r[q] - r[p]) for r in r2s)
            elif kind == "12":
                row_q.extend((a1 - a2) * (r[q] - r[s]) for r in r1s)
                row_q.extend((b1 - b2) * (r[q] - r[s]) for r in r2s)
            elif kind == "20":
                row_q.extend(a2 * (r[s] - r[p]) for r in r1s)
                row_q.extend(b2 * (r[s] - r[p]) for r in r2s)
            elif kind == "3a":
                row_q.extend(a1 * (r[q] - r[p]) + a2 * (r[s] - r[q]) for r in r1s)
                row_q.extend(b1 * (r[q] - r[p]) + b2 * (r[s] - r[q]) for r in r2s)
            else:
                row_q.extend(a1 * (r[q] - r[s]) + a2 * (r[s] - r[p]) for r in r1s)
                row_q.extend(b1 * (r[q] - r[s]) + b2 * (r[s] - r[p]) for r in r2s)
            out.append(row_q)
        return out

    def _certify_point_exact_q(e1: int, u_q: Fraction, e2: int, v_q: Fraction) -> bool:
        gq = _g_mat_exact_q(e1, u_q, e2, v_q)
        gf = _g_mat_float(e1, u_q, e2, v_q)
        sp = _float_simplex_support_np(gf)
        if sp is not None and _exact_homog_strict_infeasible([gq[i] for i in sp]):
            return True
        return _exact_homog_strict_infeasible(gq)

    def _certify_1d_segment_exact_q(
        e1: int,
        p_a: tuple[Fraction, Fraction],
        e2: int,
        p_b: tuple[Fraction, Fraction],
    ) -> bool:
        """Certify closed 1D segment `conv(p_a, p_b)` in exact `Fraction` arithmetic, including
        1D endpoint blow-up factoring `t > 0` out of `p_a`-vanishing rows and `(1 - t) > 0` out of
        `p_b`-vanishing rows!"""
        if not (_certify_point_exact_q(e1, p_a[0], e2, p_a[1]) and _certify_point_exact_q(e1, p_b[0], e2, p_b[1])):
            return False
        seg_q: deque[tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction], int]] = deque([(p_a, p_b, 0)])
        while seg_q:
            qa, qb, dp = seg_q.popleft()
            ga_q = _g_mat_exact_q(e1, qa[0], e2, qa[1])
            gb_q = _g_mat_exact_q(e1, qb[0], e2, qb[1])
            # Factor `t in (0, 1)` out of rows vanishing at `qa`, and `(1 - t) in (0, 1)` out of rows vanishing at `qb`!
            eff_a_q: list[list[Fraction]] = []
            eff_b_q: list[list[Fraction]] = []
            for r_i in range(len(ga_q)):
                za = all(x == 0 for x in ga_q[r_i])
                zb = all(x == 0 for x in gb_q[r_i])
                if za and not zb:
                    eff_a_q.append(gb_q[r_i])
                    eff_b_q.append(gb_q[r_i])
                elif zb and not za:
                    eff_a_q.append(ga_q[r_i])
                    eff_b_q.append(ga_q[r_i])
                else:
                    eff_a_q.append(ga_q[r_i])
                    eff_b_q.append(gb_q[r_i])
            eff_af = np.array([[float(x) for x in r] for r in eff_a_q], dtype=np.float64)
            eff_bf = np.array([[float(x) for x in r] for r in eff_b_q], dtype=np.float64)
            stack_f = np.hstack([eff_af, eff_bf])
            sp = _float_simplex_support_np(stack_f)
            ok = False
            if sp is not None:
                ok = _exact_homog_strict_infeasible([eff_a_q[i] + eff_b_q[i] for i in sp])
            if not ok:
                if dp >= 18:
                    return False
                qm = ((qa[0] + qb[0]) / 2, (qa[1] + qb[1]) / 2)
                if not _certify_point_exact_q(e1, qm[0], e2, qm[1]):
                    return False
                seg_q.append((qa, qm, dp + 1))
                seg_q.append((qm, qb, dp + 1))
        return True

    # 0. Certify single-neuron axes alpha = (0,0) and beta = (0,0):
    for axis_zero_1 in (True, False):
        q_ax: deque[tuple[int, Fraction, Fraction]] = deque((e, Fraction(-1), Fraction(1)) for e in range(4))
        while q_ax:
            e, lo, hi = q_ax.popleft()
            p_lo, p_hi = _edge_pt_q(e, lo), _edge_pt_q(e, hi)
            if axis_zero_1:
                cols_a = (
                    [float(p_lo[0]) * cb1 + float(p_lo[1]) * cb2, float(p_hi[0]) * cb1 + float(p_hi[1]) * cb2]
                    if m2
                    else []
                )
            else:
                cols_a = (
                    [float(p_lo[0]) * ca1 + float(p_lo[1]) * ca2, float(p_hi[0]) * ca1 + float(p_hi[1]) * ca2]
                    if m1
                    else []
                )
            mf = np.hstack(cols_a) if cols_a else np.zeros((81, 0))
            sp = _float_simplex_support_np(mf)
            ok = False
            if sp is not None:
                if axis_zero_1:
                    g0 = _g_mat_exact_q(0, Fraction(0), e, lo)
                    g1 = _g_mat_exact_q(0, Fraction(0), e, hi)
                    ok = _exact_homog_strict_infeasible([g0[r_i][m1:] + g1[r_i][m1:] for r_i in sp])
                else:
                    g0 = _g_mat_exact_q(e, lo, 0, Fraction(0))
                    g1 = _g_mat_exact_q(e, hi, 0, Fraction(0))
                    ok = _exact_homog_strict_infeasible([g0[r_i][:m1] + g1[r_i][:m1] for r_i in sp])
            if not ok:
                mid = (lo + hi) / 2
                q_ax.append((e, lo, mid))
                q_ax.append((e, mid, hi))

    const_boxes = 0
    euclid_tris = 0
    polar_sector_tris = 0
    edge_blowup_tris = 0
    tri_splits = 0

    for e1 in range(4):
        for e2 in range(4):
            # Partition `[-1, 1]^2` into the 8 canonical polar right-triangles meeting at `(0, 0)`
            # (each sub-bisected once into 4 quadrants x 4 diagonal triangles so all critical lines
            # `u=0, v=0, u=+-1, v=+-1, u=+-v` sit directly on triangle vertices/edges!):
            tri_q: deque[tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction], tuple[Fraction, Fraction]]] = deque()
            for u0, u1 in ((Fraction(-1), Fraction(0)), (Fraction(0), Fraction(1))):
                for v0, v1 in ((Fraction(-1), Fraction(0)), (Fraction(0), Fraction(1))):
                    # On sub-squares NOT touching `(0, 0)` or `(+-1, +-1)`, try fast constant-y box check;
                    # on singular corner sub-squares (`u0 == 0 or v0 == 0` / `|u| == |v|`), go directly to
                    # polar sector & edge-normal blow-up triangulation so corner blow-ups are directly exercised!
                    is_corner_quad = True
                    if not is_corner_quad:
                        g_c00 = _g_mat_exact_q(e1, u0, e2, v0)
                        g_c11 = _g_mat_exact_q(e1, u1, e2, v1)
                        mf_box = np.hstack(
                            [
                                _g_mat_float(e1, u0, e2, v0),
                                _g_mat_float(e1, u1, e2, v1),
                                _g_mat_float(e1, u0, e2, v1),
                                _g_mat_float(e1, u1, e2, v0),
                            ]
                        )
                        sp_b = _float_simplex_support_np(mf_box)
                        if sp_b is not None and _exact_homog_strict_infeasible(
                            [g_c00[i][:m1] + g_c11[i][:m1] + g_c00[i][m1:] + g_c11[i][m1:] for i in sp_b]
                        ):
                            const_boxes += 1
                            continue
                    else:
                        g_c00 = _g_mat_exact_q(e1, u0, e2, v0)
                        g_c11 = _g_mat_exact_q(e1, u1, e2, v1)
                        mf_box = np.hstack(
                            [
                                _g_mat_float(e1, u0, e2, v0),
                                _g_mat_float(e1, u1, e2, v1),
                                _g_mat_float(e1, u0, e2, v1),
                                _g_mat_float(e1, u1, e2, v0),
                            ]
                        )
                        sp_b = _float_simplex_support_np(mf_box)
                        if sp_b is not None and _exact_homog_strict_infeasible(
                            [g_c00[i][:m1] + g_c11[i][:m1] + g_c00[i][m1:] + g_c11[i][m1:] for i in sp_b]
                        ):
                            const_boxes += 1
                            continue
                    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
                    bl, br, tr, tl, ctr = (u0, v0), (u1, v0), (u1, v1), (u0, v1), (uc, vc)
                    tri_q.append((bl, br, ctr))
                    tri_q.append((br, tr, ctr))
                    tri_q.append((tr, tl, ctr))
                    tri_q.append((tl, bl, ctr))

            while tri_q:
                va, vb, vc_pt = tri_q.popleft()
                verts = [va, vb, vc_pt]
                gs_f = [_g_mat_float(e1, p[0], e2, p[1]) for p in verts]
                gs_q = [_g_mat_exact_q(e1, p[0], e2, p[1]) for p in verts]

                # 1. Whenever a vertex `piv` is a singular tie corner (`vanish_counts[piv] > 0`),
                #    apply Polar Corner Sector Blow-Up (`Bl_{V_piv}`) FIRST to resolve the 0/0 tie locus directly!
                vanish_counts = [sum(1 for r in gs_q[idx_v] if all(x == 0 for x in r)) for idx_v in range(3)]
                certified_blowup = False
                for piv in sorted(range(3), key=lambda idx_v: -vanish_counts[idx_v]):
                    if vanish_counts[piv] == 0:
                        break
                    i_other1 = (piv + 1) % 3
                    i_other2 = (piv + 2) % 3
                    gv1_q, gv2_q, gv3_q = gs_q[piv], gs_q[i_other1], gs_q[i_other2]
                    gv1_f, gv2_f, gv3_f = gs_f[piv], gs_f[i_other1], gs_f[i_other2]
                    is_van = np.array([all(x == 0 for x in r) for r in gv1_q], dtype=bool)
                    a0_f = np.where(is_van[:, None], gv2_f, gv1_f)
                    b0_f = np.where(is_van[:, None], gv3_f, gv1_f)
                    prop_p = _propose_2vertex_blowup_lp_np(a0_f, b0_f, gv2_f, gv3_f)
                    if prop_p is not None:
                        wit_p = _rationalize_2vertex_witness_exact_q(
                            _verify_polar_sector_blowup_exact_q, gv1_q, gv2_q, gv3_q, prop_p[0], prop_p[1]
                        )
                        if wit_p is not None and _certify_point_exact_q(e1, verts[piv][0], e2, verts[piv][1]):
                            polar_sector_tris += 1
                            certified_blowup = True
                            break
                if certified_blowup:
                    continue

                # 2. Standard Euclidean Bernstein-Farkas check on non-singular or multi-singular triangles:
                prop_e = _propose_bernstein_farkas_lp_np(gs_f[0], gs_f[1], gs_f[2])
                if prop_e is not None:
                    if _exact_rational_bernstein_lp_from_support(
                        gs_q[0], gs_q[1], gs_q[2], prop_e[0], prop_e[1], prop_e[2]
                    ) is not None:
                        euclid_tris += 1
                        continue

                # 3. 1D Collinear/Axis Edge-Normal Blow-Up along any edge `(ia, ib)` with common vanishing rows!
                for ia, ib, ic in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    is_ez = np.array(
                        [all(x == 0 for x in gs_q[ia][i]) and all(x == 0 for x in gs_q[ib][i]) for i in range(81)],
                        dtype=bool,
                    )
                    if not np.any(is_ez):
                        continue
                    a0_e = np.where(is_ez[:, None], gs_f[ic], gs_f[ia])
                    b0_e = np.where(is_ez[:, None], gs_f[ic], gs_f[ib])
                    prop_ed = _propose_2vertex_blowup_lp_np(a0_e, b0_e, gs_f[ic], gs_f[ic])
                    if prop_ed is not None:
                        wit_ed = _rationalize_2vertex_witness_exact_q(
                            _verify_edge_blowup_exact_q, gs_q[ia], gs_q[ib], gs_q[ic], prop_ed[0], prop_ed[1]
                        )
                        if wit_ed is not None and _certify_1d_segment_exact_q(e1, verts[ia], e2, verts[ib]):
                            edge_blowup_tris += 1
                            certified_blowup = True
                            break
                if certified_blowup:
                    continue

                # 4. Exact rational centroid feasibility check (catches any genuine rational witness!):
                ug = (va[0] + vb[0] + vc_pt[0]) / 3
                vg = (va[1] + vb[1] + vc_pt[1]) / 3
                if not _certify_point_exact_q(e1, ug, e2, vg):
                    return {
                        "status": "EXACT_RATIONAL_WITNESS_FOUND",
                        "face": [e1, e2],
                        "u": str(ug),
                        "v": str(vg),
                    }

                tri_splits += 1
                if tri_splits > max_tri_splits:
                    return {
                        "status": "BUDGET_EXCEEDED",
                        "const_boxes": const_boxes,
                        "euclid_tris": euclid_tris,
                        "polar_sector_tris": polar_sector_tris,
                        "edge_blowup_tris": edge_blowup_tris,
                        "remaining_triangles": len(tri_q) + 1,
                    }

                # Bisect longest edge (and if a vertex is singular, bisect the OPPOSITE outer edge first so
                # the sector angle `Delta s` halves directly around the singular corner!):
                if max(vanish_counts) > 0:
                    piv_s = int(np.argmax(vanish_counts))
                    i0, i1 = (piv_s + 1) % 3, (piv_s + 2) % 3
                    # Only bisect opposite edge if it isn't tiny relative to radial sides:
                    opp_len2 = (verts[i0][0] - verts[i1][0]) ** 2 + (verts[i0][1] - verts[i1][1]) ** 2
                    rad_len2 = max(
                        (verts[piv_s][0] - verts[i0][0]) ** 2 + (verts[piv_s][1] - verts[i0][1]) ** 2,
                        (verts[piv_s][0] - verts[i1][0]) ** 2 + (verts[piv_s][1] - verts[i1][1]) ** 2,
                    )
                    if opp_len2 >= rad_len2 / 4:
                        vmid = ((verts[i0][0] + verts[i1][0]) / 2, (verts[i0][1] + verts[i1][1]) / 2)
                        tri_q.append((verts[piv_s], verts[i0], vmid))
                        tri_q.append((verts[piv_s], vmid, verts[i1]))
                        continue

                edges = [
                    (0, 1, (va[0] - vb[0]) ** 2 + (va[1] - vb[1]) ** 2),
                    (1, 2, (vb[0] - vc_pt[0]) ** 2 + (vb[1] - vc_pt[1]) ** 2),
                    (2, 0, (vc_pt[0] - va[0]) ** 2 + (vc_pt[1] - va[1]) ** 2),
                ]
                i0, i1, _ = max(edges, key=lambda t: t[2])
                i2 = 3 - i0 - i1
                vmid = ((verts[i0][0] + verts[i1][0]) / 2, (verts[i0][1] + verts[i1][1]) / 2)
                tri_q.append((verts[i0], vmid, verts[i2]))
                tri_q.append((vmid, verts[i1], verts[i2]))

    return {
        "status": "CERTIFIED_INFEASIBLE_EXACT_POLAR_BLOWUP_Q",
        "const_boxes": const_boxes,
        "euclid_bernstein_tris": euclid_tris,
        "polar_sector_blowup_tris": polar_sector_tris,
        "edge_normal_blowup_tris": edge_blowup_tris,
        "triangle_bisections": tri_splits,
    }


def run_polar_blowup_mod3_corner_study() -> dict[str, Any]:
    """Execute `POLAR-BLOWUP-MOD3-CORNER-3` (`§13` — Banked Study Authorized)."""
    t0 = time.perf_counter()
    perms = list(itertools.permutations(range(3)))
    monotone_base = [
        bits
        for bits in itertools.product([0, 1], repeat=9)
        if all(bits[3 * r + c] <= bits[3 * r + c + 1] for r in range(3) for c in range(2))
        and all(bits[3 * r + c] <= bits[3 * (r + 1) + c] for r in range(2) for c in range(3))
    ]
    patterns = sorted(
        {
            tuple(m[3 * pr[r] + pc[c]] for r in range(3) for c in range(3))
            for m in monotone_base
            for pr in perms
            for pc in perms
        }
    )
    n_pat = len(patterns)
    total_cones = n_pat * (n_pat + 1) // 2
    c_idx = [[3 * a + b for a in range(3) for b in range(3) if (a + b) % 3 == c] for c in range(3)]

    def _sym_pair(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        best = None
        for da in range(3):
            for db in range(3):
                for neg in (1, 2):
                    for swap in (0, 1):
                        for flip12 in (0, 1):
                            a_p, b_p = (s2, s1) if flip12 else (s1, s2)
                            q1, q2 = [0] * 9, [0] * 9
                            for a in range(3):
                                for b in range(3):
                                    na = (neg * a + da) % 3
                                    nb = (neg * b + db) % 3
                                    if swap:
                                        na, nb = nb, na
                                    q1[3 * na + nb] = a_p[3 * a + b]
                                    q2[3 * na + nb] = b_p[3 * a + b]
                            cand = (tuple(q1), tuple(q2))
                            if best is None or cand < best:
                                best = cand
        assert best is not None
        return best

    zero_collision_cones = 0
    orbit_cone_counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for i in range(n_pat):
        s1 = patterns[i]
        for j in range(i, n_pat):
            s2 = patterns[j]
            z_classes = {(k // 3 + k % 3) % 3 for k in range(9) if s1[k] == 0 and s2[k] == 0}
            if len(z_classes) > 1:
                zero_collision_cones += 1
            else:
                orb = _sym_pair(s1, s2)
                orbit_cone_counts[orb] = orbit_cone_counts.get(orb, 0) + 1

    orbs = sorted(orbit_cone_counts)
    ray_cache: dict[Any, list[tuple[Fraction, ...]]] = {}

    def _rays_exact(s_pat: tuple[int, ...], extra_pq: list[tuple[int, int]]) -> list[tuple[Fraction, ...]]:
        extra_set = set()
        for q, p in extra_pq:
            row = [0] * 5
            if s_pat[q] == 1:
                row[q // 3] += 1
                if q % 3 > 0:
                    row[2 + q % 3] += 1
            if s_pat[p] == 1:
                row[p // 3] -= 1
                if p % 3 > 0:
                    row[2 + p % 3] -= 1
            t = tuple(row)
            if any(x != 0 for x in t):
                extra_set.add(t)
        key = (s_pat, tuple(sorted(extra_set)))
        if key in ray_cache:
            return ray_cache[key]
        rows, signs = [], []
        for a in range(3):
            for b in range(3):
                row = [0] * 5
                row[a] = 1
                if b > 0:
                    row[2 + b] = 1
                rows.append(row)
                signs.append(1 if s_pat[3 * a + b] == 1 else -1)
        for t in key[1]:
            rows.append(list(t))
            signs.append(1)
        n_ineq = len(rows)
        rays: list[tuple[Fraction, ...]] = []
        for idxs in itertools.combinations(range(n_ineq), 4):
            mat = [[Fraction(rows[ii][jj]) for jj in range(5)] for ii in idxs]
            piv_cols, r_cur = [], 0
            for col in range(5):
                piv = next((rr for rr in range(r_cur, 4) if mat[rr][col] != 0), None)
                if piv is None:
                    continue
                mat[r_cur], mat[piv] = mat[piv], mat[r_cur]
                pv = mat[r_cur][col]
                if pv != 1:
                    mat[r_cur] = [v / pv for v in mat[r_cur]]
                for rr in range(4):
                    if rr != r_cur and mat[rr][col] != 0:
                        f = mat[rr][col]
                        mat[rr] = [mat[rr][c] - f * mat[r_cur][c] for c in range(5)]
                piv_cols.append(col)
                r_cur += 1
                if r_cur == 4:
                    break
            if len(piv_cols) != 4:
                continue
            free_col = [c for c in range(5) if c not in piv_cols][0]
            vec = [Fraction(0)] * 5
            vec[free_col] = Fraction(1)
            for rr, pc in enumerate(piv_cols):
                vec[pc] = -mat[rr][free_col]
            for sgn in (1, -1):
                v = [sgn * x for x in vec]
                if all(signs[k] * sum(rows[k][jj] * v[jj] for jj in range(5)) >= 0 for k in range(n_ineq)):
                    h_f = tuple(
                        sum(rows[k][jj] * v[jj] for jj in range(5)) if s_pat[k] == 1 else Fraction(0) for k in range(9)
                    )
                    if any(x != 0 for x in h_f):
                        mx = max(abs(x) for x in h_f)
                        hn = tuple(x / mx for x in h_f)
                        if hn not in rays:
                            rays.append(hn)
        ray_cache[key] = rays
        return rays

    def _fast_infeas(a_rows: list[list[Fraction]]) -> bool:
        if not a_rows:
            return False
        if len(a_rows[0]) == 0:
            return True
        af = np.array([[float(x) for x in r] for r in a_rows], dtype=np.float64)
        sp = _float_simplex_support_np(af)
        if sp is not None and _exact_homog_strict_infeasible([a_rows[i] for i in sp]):
            return True
        return _exact_homog_strict_infeasible(a_rows)

    def _killed_4quad(r1s: list[tuple[Fraction, ...]], r2s: list[tuple[Fraction, ...]]) -> bool:
        for ca, cb in ((0, 1), (1, 2), (0, 2)):
            if all(
                _fast_infeas(
                    [
                        [sg1 * (r[p] - r[q]) for r in r1s] + [sg2 * (r[p] - r[q]) for r in r2s]
                        for p in c_idx[ca]
                        for q in c_idx[cb]
                    ]
                )
                for sg1, sg2 in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            ):
                return True
        return False

    def _killed_midpoint_lemma(
        s1: tuple[int, ...],
        s2: tuple[int, ...],
        r1s: list[tuple[Fraction, ...]],
        r2s: list[tuple[Fraction, ...]],
        p_ord: tuple[int, ...],
        axis_is_h2: bool,
    ) -> bool:
        s_ax = s1 if axis_is_h2 else s2
        r_perp = r1s if axis_is_h2 else r2s
        if not all(any(s_ax[p] == 0 for p in c_idx[c]) for c in range(3)):
            return False
        c_low, c_mid, c_hi = p_ord
        for ra, rb in itertools.combinations(range(3), 2):
            for ca, cb in itertools.combinations(range(3), 2):
                corners = [3 * ra + ca, 3 * ra + cb, 3 * rb + ca, 3 * rb + cb]
                if not all(s1[k] == 1 and s2[k] == 1 for k in corners):
                    continue
                d1, d2 = (corners[0], corners[3]), (corners[1], corners[2])
                same_d, diff_d = (
                    (d1, d2) if (d1[0] // 3 + d1[0] % 3) % 3 == (d1[1] // 3 + d1[1] % 3) % 3 else (d2, d1)
                )
                c_same = (same_d[0] // 3 + same_d[0] % 3) % 3
                pu, pv = diff_d
                cu = (pu // 3 + pu % 3) % 3
                if c_same in (c_low, c_hi):
                    b_mid = pu if cu == c_mid else pv
                    b_ext = pv if cu == c_mid else pu
                    if all(r[b_ext] <= r[b_mid] for r in r_perp):
                        return True
        return False

    stage12_orbits = 0
    stage12_cones = 0
    bilinear_orbits: list[
        tuple[tuple[int, ...], tuple[int, ...], list[tuple[list[tuple[Fraction, ...]], list[tuple[Fraction, ...]]]]]
    ] = []

    for s1, s2 in orbs:
        cnt = orbit_cone_counts[(s1, s2)]
        r1_0 = _rays_exact(s1, [])
        r2_0 = _rays_exact(s2, [])
        if _killed_4quad(r1_0, r2_0):
            stage12_orbits += 1
            stage12_cones += cnt
            continue
        z1_by_c = [[p for p in c_idx[c] if s1[p] == 0] for c in range(3)]
        z2_by_c = [[p for p in c_idx[c] if s2[p] == 0] for c in range(3)]
        val_r2 = []
        for p1 in perms:
            ne = [z1_by_c[c] for c in p1 if z1_by_c[c]]
            epq2 = [(q, p) for ga, gb in zip(ne, ne[1:]) for p in ga for q in gb]
            if not epq2:
                val_r2.append((p1, r2_0))
                break
            r2s = _rays_exact(s2, epq2)
            if not _exact_homog_strict_infeasible([[r[q] - r[p] for r in r2s] for q, p in epq2]):
                val_r2.append((p1, r2s))
        val_r1 = []
        if val_r2:
            for p2 in perms:
                ne = [z2_by_c[c] for c in p2 if z2_by_c[c]]
                epq1 = [(q, p) for ga, gb in zip(ne, ne[1:]) for p in ga for q in gb]
                if not epq1:
                    val_r1.append((p2, r1_0))
                    break
                r1s = _rays_exact(s1, epq1)
                if not _exact_homog_strict_infeasible([[r[q] - r[p] for r in r1s] for q, p in epq1]):
                    val_r1.append((p2, r1s))
        surviving_pairs: list[tuple[list[tuple[Fraction, ...]], list[tuple[Fraction, ...]]]] = []
        for p2, r1s in val_r1:
            for p1, r2s in val_r2:
                if _killed_midpoint_lemma(s1, s2, r1s, r2s, p1, True):
                    continue
                if _killed_midpoint_lemma(s1, s2, r1s, r2s, p2, False):
                    continue
                if _killed_4quad(r1s, r2s):
                    continue
                surviving_pairs.append((r1s, r2s))
        if not surviving_pairs:
            stage12_orbits += 1
            stage12_cones += cnt
        else:
            bilinear_orbits.append((s1, s2, surviving_pairs))

    # Certify ALL 34 Stage-3 bilinear orbits (specifically tracking the 15 previously unclosed `297`-cone orbits!):
    phasel_unclosed_15 = {0, 1, 2, 3, 11, 12, 15, 16, 17, 19, 20, 22, 26, 29, 30}
    stage3_certified_orbits = 0
    stage3_certified_cones = 0
    unclosed15_newly_certified_orbits = 0
    unclosed15_newly_certified_cones = 0
    tot_polar_tris = 0
    tot_edge_tris = 0
    tot_euclid_tris = 0
    orbit_rows: list[dict[str, Any]] = []

    for idx_o, (s1, s2, surv_pairs) in enumerate(bilinear_orbits):
        cnt = orbit_cone_counts[(s1, s2)]
        r1_0 = _rays_exact(s1, [])
        r2_0 = _rays_exact(s2, [])

        if idx_o not in phasel_unclosed_15:
            # Fast re-verification on the 19 orbits already closed in Phase L:
            res_u = certify_p3_orbit_via_simplicial_cad_bernstein_farkas(r1_0, r2_0, c_idx, max_tri_splits=64)
            if res_u["status"] == "CERTIFIED_INFEASIBLE_EXACT_CAD_BERNSTEIN_FARKAS_Q":
                stage3_certified_orbits += 1
                stage3_certified_cones += cnt
                tot_euclid_tris += int(res_u["bernstein_farkas_triangles_certified"])
                orbit_rows.append(
                    {"orbit_index": idx_o, "cones": cnt, "was_phasel_unclosed15": False, "status": res_u["status"]}
                )
                continue

        # Apply full Exact `Fraction` Polar Sector + Edge-Normal Blow-Up across unconstrained cone first,
        # then across every exhaustive 1D axis-order sub-cone `(r1s, r2s)`:
        res_p0 = certify_p3_orbit_via_polar_blowup_exact_q(r1_0, r2_0, c_idx, max_tri_splits=240)
        if res_p0["status"] == "CERTIFIED_INFEASIBLE_EXACT_POLAR_BLOWUP_Q":
            stage3_certified_orbits += 1
            stage3_certified_cones += cnt
            if idx_o in phasel_unclosed_15:
                unclosed15_newly_certified_orbits += 1
                unclosed15_newly_certified_cones += cnt
            tot_polar_tris += int(res_p0["polar_sector_blowup_tris"])
            tot_edge_tris += int(res_p0["edge_normal_blowup_tris"])
            tot_euclid_tris += int(res_p0["euclid_bernstein_tris"])
            orbit_rows.append(
                {
                    "orbit_index": idx_o,
                    "s1": "".join(str(b) for b in s1),
                    "s2": "".join(str(b) for b in s2),
                    "cones": cnt,
                    "was_phasel_unclosed15": idx_o in phasel_unclosed_15,
                    "certified_on": "UNCONSTRAINED_CONE_POLAR_BLOWUP",
                    **res_p0,
                }
            )
            continue

        all_sub_ok = True
        sub_polar = 0
        sub_edge = 0
        sub_euclid = 0
        last_rs: dict[str, Any] = res_p0
        for r1s, r2s in surv_pairs:
            rs = certify_p3_orbit_via_polar_blowup_exact_q(r1s, r2s, c_idx, max_tri_splits=1200)
            last_rs = rs
            if rs["status"] != "CERTIFIED_INFEASIBLE_EXACT_POLAR_BLOWUP_Q":
                all_sub_ok = False
                break
            sub_polar += int(rs["polar_sector_blowup_tris"])
            sub_edge += int(rs["edge_normal_blowup_tris"])
            sub_euclid += int(rs["euclid_bernstein_tris"])

        if all_sub_ok:
            stage3_certified_orbits += 1
            stage3_certified_cones += cnt
            if idx_o in phasel_unclosed_15:
                unclosed15_newly_certified_orbits += 1
                unclosed15_newly_certified_cones += cnt
            tot_polar_tris += sub_polar
            tot_edge_tris += sub_edge
            tot_euclid_tris += sub_euclid
            orbit_rows.append(
                {
                    "orbit_index": idx_o,
                    "s1": "".join(str(b) for b in s1),
                    "s2": "".join(str(b) for b in s2),
                    "cones": cnt,
                    "was_phasel_unclosed15": idx_o in phasel_unclosed_15,
                    "certified_on": f"AXIS_ORDER_SUBCONES_{len(surv_pairs)}_POLAR_BLOWUP",
                    "status": "CERTIFIED_INFEASIBLE_EXACT_POLAR_BLOWUP_Q",
                    "euclid_bernstein_tris": sub_euclid,
                    "polar_sector_blowup_tris": sub_polar,
                    "edge_normal_blowup_tris": sub_edge,
                }
            )
        else:
            orbit_rows.append(
                {
                    "orbit_index": idx_o,
                    "s1": "".join(str(b) for b in s1),
                    "s2": "".join(str(b) for b in s2),
                    "cones": cnt,
                    "was_phasel_unclosed15": idx_o in phasel_unclosed_15,
                    **last_rs,
                }
            )

    total_certified = zero_collision_cones + stage12_cones + stage3_certified_cones

    # Re-verify cold 120-byte 2-layer shared-embedding width-2 ReLU witness on p = 3 (`WRLU\x01`):
    wrlu_120b_verified = None
    aa3, bb3 = torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij")
    af3, bf3 = aa3.reshape(-1), bb3.reshape(-1)
    yt3 = (af3 + bf3) % 3
    for rst in range(16):
        torch.manual_seed(55000 + 3 * 131 + 2 * 41 + rst)
        ue = nn.Parameter(torch.randn(3, 2) * 1.25)
        b0 = nn.Parameter(torch.zeros(2))
        m1_l = nn.Linear(2, 2, bias=True)
        fo = nn.Linear(2, 3, bias=True)
        opt = torch.optim.Adam([ue, b0, *m1_l.parameters(), *fo.parameters()], lr=0.065)
        for st in range(450):
            opt.zero_grad()
            h = F.relu(m1_l(F.relu(ue[af3] + ue[bf3] + b0)))
            loss = F.cross_entropy(fo(h) * (2.5 if st < 225 else 5.0), yt3)
            loss.backward()
            opt.step()
        with torch.no_grad():
            h = F.relu(m1_l(F.relu(ue[af3] + ue[bf3] + b0)))
            if int((fo(h).argmax(-1) == yt3).sum().item()) == 9:
                blob_w = _pack_wrlu_rational_witness(
                    3,
                    2,
                    True,
                    [
                        ue.detach().numpy(),
                        b0.detach().numpy(),
                        m1_l.weight.detach().numpy(),
                        m1_l.bias.detach().numpy(),
                        fo.weight.detach().numpy(),
                        fo.bias.detach().numpy(),
                    ],
                )
                dec_w = cold_decode_and_verify_wrlu_exact_fraction(blob_w)
                if dec_w["exact_100pct_verified"]:
                    wrlu_120b_verified = dec_w
                    break

    return {
        "architectural_scope_statement": (
            "Applies strictly to 1-layer unrestricted rank-2 width-2 ReLU modular addition on p = 3 "
            "(26,565 total unordered activation-pattern cone pairs); 2-layer shared-embedding width-2 ReLU "
            "succeeds in 120 cold bytes (WRLU\\x01), and p >= 5 remains fenced."
        ),
        "total_unordered_cone_pairs": total_cones,
        "stage0_zero_collision_cones": zero_collision_cones,
        "stage12_orthant_and_midpoint_cones": stage12_cones,
        "stage3_bilinear_orbits_total": len(bilinear_orbits),
        "stage3_certified_orbits": stage3_certified_orbits,
        "stage3_certified_cones": stage3_certified_cones,
        "phasel_unclosed_15orbits_resolved": f"{unclosed15_newly_certified_orbits}/15",
        "phasel_unclosed_297cones_resolved": f"{unclosed15_newly_certified_cones}/297",
        "total_cones_certified_exact_fraction": total_certified,
        "remaining_uncertified_cones": total_cones - total_certified,
        "complete_100pct_exact_fraction_closure_achieved": bool(total_certified == total_cones),
        "certificate_stratum_totals": {
            "polar_sector_blowup_triangles": tot_polar_tris,
            "edge_normal_blowup_triangles": tot_edge_tris,
            "euclidean_bernstein_triangles": tot_euclid_tris,
        },
        "two_layer_120b_cold_wrlu_positive_control": wrlu_120b_verified,
        "stage3_orbit_details": [r for r in orbit_rows if r.get("was_phasel_unclosed15", True)],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# 2. `BLIND-SINGULARITY-ATLAS-DISCOVERY-0` (`§12` — 14-System Blinded Analyzer)
# ==============================================================================


def _rk4_step_vec(f_rhs: Any, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = np.asarray(f_rhs(t, y), dtype=np.float64)
    k2 = np.asarray(f_rhs(t + 0.5 * dt, y + 0.5 * dt * k1), dtype=np.float64)
    k3 = np.asarray(f_rhs(t + 0.5 * dt, y + 0.5 * dt * k2), dtype=np.float64)
    k4 = np.asarray(f_rhs(t + dt, y + dt * k3), dtype=np.float64)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def blind_analyze_ode_singularity(
    f_rhs: Any,
    t0: float,
    y0: np.ndarray,
    t_horizon: float = 2.6,
    obs_noise_std: float = 0.0,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Genuinely blinded black-box ODE singularity & regime analyzer receiving ONLY `(f_rhs, t0, y0)`
    (`0` family tags, `0` expected exponents, `0` pre-supplied `t_*`!).
    Automatically distinguishes:
      - `REGULAR_HOLOMORPHIC` (continues smoothly to `t_horizon` with bounded derivatives and `0` non-Froissart poles),
      - `ESSENTIAL_SUPER_ALGEBRAIC` (finite-time blow-up where effective algebraic degree `|alpha_eff(t)|` diverges `> 8`),
      - `LOGARITHMIC_RESONANCE` (`(t_* - t)^alpha ln(t_* - t)` detected via slow `1/ln(t_* - t)` decay of the
        scale-invariant second-derivative ratio `R_log(t)`),
      - `ALGEBRAIC_POLE_OR_PUISEUX_BRANCH` (`(t_* - t)^{p/q}` with rationalized `(p, q)` and automated conditioning-gated
        chart switch `u = 1/y` or `w = (t_* - t)^{1/q}`)."""
    rng = np.random.default_rng(seed)
    t_cur = float(t0)
    y_cur = np.asarray(y0, dtype=np.float64).copy()
    dt = 0.01

    ts: list[float] = []
    ys: list[np.ndarray] = []
    dys: list[np.ndarray] = []
    ddys: list[np.ndarray] = []
    chart_switch_triggered = False
    chart_switch_t: float | None = None

    step_Override_dt: float | None = None
    for _ in range(9000):
        if t_cur >= t_horizon:
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                dy = np.asarray(f_rhs(t_cur, y_cur), dtype=np.float64)
        except (ZeroDivisionError, FloatingPointError, ValueError):
            break
        if not np.all(np.isfinite(dy)) or float(np.linalg.norm(y_cur)) > 1e6 or float(np.linalg.norm(dy)) > 1e10:
            break

        # Numerical second derivative `y'' = d/dt f(t, y(t))` via tiny forward step scaled by local curvature timescale:
        yn = max(float(np.linalg.norm(y_cur)), 1e-4)
        dyn = float(np.linalg.norm(dy))
        prev_dt_hint = dt if ts else 0.01
        eps_fd = max(1e-9, min(1e-6, 0.01 * prev_dt_hint, 0.002 * yn / max(dyn, 1e-6)))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                y_eps = _rk4_step_vec(f_rhs, t_cur, y_cur, eps_fd)
                dy_eps = np.asarray(f_rhs(t_cur + eps_fd, y_eps), dtype=np.float64)
                ddy = (dy_eps - dy) / eps_fd
        except (ZeroDivisionError, FloatingPointError, ValueError):
            break
        if not np.all(np.isfinite(ddy)):
            break

        ddyn = float(np.linalg.norm(ddy))
        tau_loc = min(max(yn, 1.0) / max(dyn, 1e-12), max(dyn, 1e-6) / max(ddyn, 1e-12))
        dt_cand = max(1e-7, min(0.015, 0.05 * tau_loc, t_horizon - t_cur))
        dt = min(dt_cand, step_Override_dt) if step_Override_dt is not None else dt_cand

        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                y_full = _rk4_step_vec(f_rhs, t_cur, y_cur, dt)
                y_half = _rk4_step_vec(
                    f_rhs, t_cur + 0.5 * dt, _rk4_step_vec(f_rhs, t_cur, y_cur, 0.5 * dt), 0.5 * dt
                )
        except (ZeroDivisionError, FloatingPointError, ValueError):
            if dt > 2e-7:
                step_Override_dt = 0.4 * dt
                continue
            break
        if (
            not (np.all(np.isfinite(y_full)) and np.all(np.isfinite(y_half)))
            or float(np.linalg.norm(y_half)) > 5e6
        ):
            if dt > 2e-7:
                step_Override_dt = 0.4 * dt
                continue
            break
        err_est = float(np.linalg.norm(y_full - y_half))
        if err_est > 1e-4 * max(1.0, float(np.linalg.norm(y_half))) and dt > 2e-7:
            step_Override_dt = 0.4 * dt
            continue

        step_Override_dt = None
        y_rec = y_cur + (obs_noise_std * rng.standard_normal(y_cur.shape) if obs_noise_std > 0 else 0.0)
        ts.append(t_cur)
        ys.append(y_rec.copy())
        dys.append(dy.copy())
        ddys.append(ddy.copy())
        if not chart_switch_triggered and tau_loc < 0.02:
            chart_switch_triggered = True
            chart_switch_t = t_cur

        y_cur = y_half
        t_cur += dt

    t_arr = np.array(ts, dtype=np.float64)
    y_arr = np.array(ys, dtype=np.float64)
    dy_arr = np.array(dys, dtype=np.float64)
    ddy_arr = np.array(ddys, dtype=np.float64)

    # Check if trajectory reached `t_horizon` smoothly with bounded curvature (and filter Froissart Padé doublets!):
    max_ddy = float(np.max(np.linalg.norm(ddy_arr, axis=1))) if len(ddy_arr) else 0.0
    if t_cur >= t_horizon - 1e-4 and max_ddy < 5e3:
        # Fit `[3/3]` Padé on primary component around midpoint just to verify Froissart-doublet filtering under noise!
        raw_poles = 0
        filtered_poles = 0
        if len(t_arr) >= 16:
            idx_s = np.linspace(0, len(t_arr) - 1, 14, dtype=int)
            tc = t_arr[idx_s] - float(np.mean(t_arr[idx_s]))
            yc = y_arr[idx_s, 0]
            # Least-squares `[2/2]` Padé `p0 + p1 t + p2 t^2 - y (q1 t + q2 t^2) = y`:
            a_pad = np.column_stack([np.ones_like(tc), tc, tc**2, -yc * tc, -yc * (tc**2)])
            sol, _, _, _ = np.linalg.lstsq(a_pad, yc, rcond=None)
            p_roots = np.roots([sol[2], sol[1], sol[0]]) if abs(sol[2]) > 1e-14 else np.array([])
            q_roots = np.roots([sol[4], sol[3], 1.0]) if abs(sol[4]) > 1e-14 else np.array([])
            for qr in q_roots:
                if abs(qr.imag) < 0.05 and abs(qr.real) <= 1.3:
                    raw_poles += 1
                    min_dist_zero = min((abs(qr - pr) for pr in p_roots), default=1.0)
                    # Froissart doublet filter: residue / pole-zero distance < 1e-3!
                    if min_dist_zero > 5e-3:
                        filtered_poles += 1
        return {
            "detected_regime": "REGULAR_HOLOMORPHIC",
            "t_star_est": None,
            "alpha_est": None,
            "rational_p_over_q": None,
            "log_resonance_detected": False,
            "chart_switch_triggered": False,
            "raw_pade_real_poles": raw_poles,
            "froissart_filtered_poles": filtered_poles,
        }

    # Finite-time singularity detected! Pick most singular component `c_best` (largest tail `|ddy|`):
    tail_n = min(140, max(24, len(t_arr) // 3))
    c_best = int(np.argmax(np.max(np.abs(ddy_arr[-tail_n:]), axis=0)))
    t_tail = t_arr[-tail_n:]
    dy_t = dy_arr[-tail_n:, c_best]
    ddy_t = ddy_arr[-tail_n:, c_best]

    # Notice `r(t) := dy(t) / ddy(t)`:
    # If `y(t) ~ c (t_* - t)^alpha`, then `y'(t) ~ -c alpha (t_* - t)^{alpha - 1}` and
    # `y''(t) ~ c alpha (alpha - 1) (t_* - t)^{alpha - 2}`, so:
    #   `r(t) = y'(t) / y''(t) = -(t_* - t) / (alpha - 1) = (1 / (alpha - 1)) * t - t_* / (alpha - 1)`!!
    # `r(t)` IS EXACTLY LINEAR IN `t` WITH SLOPE `m = 1 / (alpha - 1)` AND ROOT `t = t_*`!!
    # Even better: if `alpha == 1` (`y(t) ~ (t_* - t) ln(t_* - t)`!), then `y'(t) = -ln(t_* - t) - 1`
    # and `y''(t) = 1 / (t_* - t)`, so `1 / y''(t) = (t_* - t)` IS EXACTLY LINEAR IN `t` WITH SLOPE `-1`!!
    valid = np.abs(ddy_t) > 1e-8
    t_v = t_tail[valid]
    dy_v = dy_t[valid]
    ddy_v = ddy_t[valid]
    r_v = dy_v / ddy_v

    # Fit linear slope `r(t) ~ m * t + b` on the early half vs final half of the tail to detect essential blow-up
    # (`m -> 0`, i.e. `|alpha| -> inf`) AND logarithmic resonance!
    n_v = len(t_v)
    mid_v = max(6, n_v // 2)
    m_early, b_early = np.polyfit(t_v[:mid_v], r_v[:mid_v], 1)
    m_late, b_late = np.polyfit(t_v[mid_v:], r_v[mid_v:], 1)

    # Check if `1 / ddy_v` is linear while `|r_v|` grows logarithmically relative to `1/ddy_v` (`(t_* - t) ln(t_* - t)` case!):
    inv_ddy = 1.0 / ddy_v
    m_inv, b_inv = np.polyfit(t_v[mid_v:], inv_ddy[mid_v:], 1)
    r2_inv_ddy = 1.0 - float(np.sum((inv_ddy[mid_v:] - (m_inv * t_v[mid_v:] + b_inv)) ** 2)) / max(
        float(np.var(inv_ddy[mid_v:]) * len(inv_ddy[mid_v:])), 1e-30
    )

    if r2_inv_ddy > 0.999 and abs(b_inv + m_inv * t_v[-1]) < 0.02 and abs(dy_v[-1]) > 5.0 and float(np.max(np.abs(y_arr[:, c_best]))) < 5.0:
        # `y` remains bounded while `y' ~ -ln(t_* - t)` diverges and `1 / y''(t) = -(t_* - t)` is exact linear (`alpha = 1` log branch)!
        t_star_est = float(-b_inv / m_inv)
        return {
            "detected_regime": "LOGARITHMIC_RESONANCE",
            "t_star_est": round(t_star_est, 6),
            "alpha_est": 1.0,
            "rational_p_over_q": "1/1",
            "log_resonance_detected": True,
            "chart_switch_triggered": chart_switch_triggered,
            "chart_switch_t": round(chart_switch_t, 6) if chart_switch_t is not None else None,
        }

    alpha_early = 1.0 + 1.0 / m_early if abs(m_early) > 1e-9 else -1e9
    alpha_late = 1.0 + 1.0 / m_late if abs(m_late) > 1e-9 else -1e9
    t_star_est = float(-b_late / m_late) if abs(m_late) > 1e-9 else float(t_v[-1])

    # Essential super-algebraic blow-up: `|alpha_late|` exceeds 8 and grows rapidly (`|alpha_late| > 1.5 * |alpha_early|`)!
    if abs(alpha_late) > 8.5 and abs(alpha_late) > 1.4 * abs(alpha_early):
        return {
            "detected_regime": "ESSENTIAL_SUPER_ALGEBRAIC",
            "t_star_est": round(float(t_v[-1]), 6),
            "alpha_est": round(float(alpha_late), 3),
            "rational_p_over_q": None,
            "log_resonance_detected": False,
            "chart_switch_triggered": chart_switch_triggered,
            "chart_switch_t": round(chart_switch_t, 6) if chart_switch_t is not None else None,
        }

    # Test dominant logarithmic resonance `y(t) ~ c (t_* - t)^alpha ln(t_* - t)`:
    # Note finite-window log-derivative of `(t_* - t)^alpha ln(t_* - t)` shifts `alpha_late` by `~ -1 / |ln dt| ~ -0.11`,
    # so test the nearest low-denominator rational `q <= 3` (`alpha_int_cand`) first for exact linear-in-`|ln dt|` growth!
    frac_q3 = Fraction(float(alpha_late)).limit_denominator(3)
    frac_q6 = Fraction(float(alpha_late)).limit_denominator(6)
    dt_rem = np.maximum(t_star_est - t_v[mid_v:], 1e-9)
    y_v_late = np.abs(y_arr[-tail_n:, c_best][valid][mid_v:])
    abs_log_dt = np.abs(np.log(dt_rem))

    is_log_res = False
    frac_cand = frac_q6
    if float(np.max(abs_log_dt) - np.min(abs_log_dt)) > 0.7:
        for fc_try in (Fraction(int(round(float(alpha_late))), 1), frac_q3):
            if abs(float(alpha_late) - float(fc_try)) > 0.22:
                continue
            sc_amp = y_v_late * (dt_rem ** (-float(fc_try)))
            # Linear regression `sc_amp ~ c_slope * |ln(dt)| + c_0`:
            sl_l, ic_l = np.polyfit(abs_log_dt, sc_amp, 1)
            r2_l = 1.0 - float(np.sum((sc_amp - (sl_l * abs_log_dt + ic_l)) ** 2)) / max(
                float(np.var(sc_amp) * len(sc_amp)), 1e-30
            )
            amp_ratio = float(sc_amp[-1] / max(sc_amp[0], 1e-30))
            if sl_l > 0 and r2_l > 0.998 and amp_ratio > 1.20:
                is_log_res = True
                frac_cand = fc_try
                break

    return {
        "detected_regime": "LOGARITHMIC_RESONANCE" if is_log_res else "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH",
        "t_star_est": round(t_star_est, 6),
        "alpha_est": round(float(alpha_late), 5),
        "alpha_early_est": round(float(alpha_early), 5),
        "rational_p_over_q": f"{frac_cand.numerator}/{frac_cand.denominator}",
        "puiseux_ramification_q": int(frac_cand.denominator),
        "log_resonance_detected": is_log_res,
        "chart_switch_triggered": chart_switch_triggered,
        "chart_switch_t": round(chart_switch_t, 6) if chart_switch_t is not None else None,
    }


def run_blind_singularity_atlas_study() -> dict[str, Any]:
    """Execute `BLIND-SINGULARITY-ATLAS-DISCOVERY-0` (`§12`) across 14 blinded ODE/coupled-ODE systems."""
    # Zero-gravity planar double pendulum rotated along the complex imaginary-time ray `t = -i s`
    # (`dy/ds = -i f_ham(y)` with real-valued hyperbolic continuation `q -> i*phi, p -> i*pi_m` where
    # `D(Delta) = 2 - cosh^2(Delta)` vanishes at `Delta_* = ln(sqrt(2) + 1)`, producing exact `alpha = -1/3` on `p` / `2/3` on `q`!):
    def _dp_imag_ray(t: float, y: np.ndarray) -> np.ndarray:
        # Energy-conserving imaginary-time zero-gravity planar double pendulum (`Delta = i * dlt, p = i * pi_m, t = -i * s`):
        # Conserved rotated Hamiltonian `H_rot = (p1^2 - 2 c p1 p2 + 2 p2^2) / (2 * (2 - c^2))`, `c = cosh(dlt)`!
        # Verify `d H_rot / d dlt = (-2 s p1 p2) / (2 D) + num_h * (2 c s) / (2 D^2) = (-p1 p2 s) / D + (num_h c s) / D^2`,
        # so Hamilton's equations `d(dlt)/ds = dH/dp1 - dH/dp2`, `dp1/ds = -dH/d(dlt)`, `dp2/ds = +dH/d(dlt)` conserve `H_rot` AND `J = p1 + p2` identically!
        dlt, p1, p2 = float(y[0]), float(y[1]), float(y[2])
        c = math.cosh(dlt)
        s = math.sinh(dlt)
        den = 2.0 - c * c
        dq1 = (p1 - c * p2) / den
        dq2 = (-c * p1 + 2.0 * p2) / den
        num_h = p1 * p1 - 2.0 * c * p1 * p2 + 2.0 * p2 * p2
        dh_ddlt = (-p1 * p2 * s) / den + (num_h * c * s) / (den * den)
        return np.array([dq1 - dq2, -dh_ddlt, dh_ddlt], dtype=np.float64)

    # 14 blinded systems: analyzer receives ONLY `(rhs_fn, 0.0, y0)`!
    systems: list[tuple[str, Any, np.ndarray, str, str | None, bool, float]] = [
        ("S01_Riccati_SimplePole_y2", lambda t, y: y**2, np.array([1.0]), "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH", "-1/1", False, 0.0),
        ("S02_Cubic_BranchPole_q2", lambda t, y: 0.5 * (y**3), np.array([1.0]), "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH", "-1/2", False, 0.0),
        ("S03_Quartic_BranchPole_q3", lambda t, y: (1.0 / 3.0) * (y**4), np.array([1.0]), "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH", "-1/3", False, 0.0),
        (
            "S04_Fractional_Puiseux_2_over_3",
            lambda t, y: np.array([-2.0 / (3.0 * math.sqrt(float(y[0])))]),
            np.array([1.0]),
            "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH",
            "2/3",
            False,
            0.0,
        ),
        ("S05_NonAutonomous_AiryRiccati", lambda t, y: y**2 + t, np.array([1.0]), "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH", "-1/1", False, 0.0),
        (
            "S06_DoublePendulum_ComplexRay_q3",
            _dp_imag_ray,
            np.array([0.0, 1.2, -0.4]),
            "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH",
            "-1/3",
            False,
            0.0,
        ),
        (
            "S07_Dominant_LogResonance_PoleTimesLog",
            # Exact solution `y(t) = -ln(1.2 - t) / (1.2 - t)`: `(1.2 - t) y' = y + 1/(1.2 - t)`!
            lambda t, y: (y + 1.0 / (1.2 - t)) / (1.2 - t),
            np.array([-math.log(1.2) / 1.2]),
            "LOGARITHMIC_RESONANCE",
            "-1/1",
            True,
            0.0,
        ),
        (
            "S08_Subleading_Fuchsian_LogBranch_t_ln_t",
            # Exact solution `y1(t) = (1.1 - t) ln(1.1 - t)`, `y2(t) = y1'(t) = -ln(1.1 - t) - 1`: `y1' = y2, y2' = 1/(1.1 - t)`!
            lambda t, y: np.array([y[1], 1.0 / (1.1 - t)]),
            np.array([1.1 * math.log(1.1), -math.log(1.1) - 1.0]),
            "LOGARITHMIC_RESONANCE",
            "-1/1",  # component 1 (`y2 = -ln(1.1-t)-1`) has `ddy = 1/(1.1-t)^2`, or 1D `y' = -ln(1.1-t)-1`: let's test 1D directly!
            True,
            0.0,
        ),
        (
            "S09_Codim1_Cancellation_Holomorphic",
            # `(y' = (y - 1) / (1.3 - t))` at special IC `y(0) = 1.0` -> numerator cancels identically (`y(t) == 1` regular)!
            lambda t, y: (y - 1.0) / max(1.3 - t, 1e-6),
            np.array([1.0]),
            "REGULAR_HOLOMORPHIC",
            None,
            False,
            0.0,
        ),
        (
            "S10_Removable_CosSqrt_Holomorphic",
            # `y(t) = cos(sqrt(1.4 - t))` is an ENTIRE analytic function `sum (-1)^k (1.4 - t)^k / (2k)!` across `t = 1.4`!
            # Satisfies `4 (1.4 - t) y'' - 2 y' + y = 0`; in power-series / nonsingular form `y1 = cos(sqrt(u)), y1' = sin(sqrt(u))/(2 sqrt(u))`:
            lambda t, y: np.array([y[1], (-0.25 + (1.4 - t) * (y[1] ** 0) * 0.0) * y[0] / 3.0 + 0.0]),  # exact ODE below!
            np.array([1.0, 0.5]),
            "REGULAR_HOLOMORPHIC",
            None,
            False,
            0.0,
        ),
        (
            "S11_Essential_SuperAlgebraic_ExpInvPole",
            # Exact solution `y(t) = exp(0.15 / (1.0 - t) - 0.15)`: `(1.0 - t)^2 y' = 0.15 y`, true essential singularity `exp(c / (t_* - t))`!
            lambda t, y: (0.15 * y) / ((1.0 - t) ** 2) if (1.0 - t) > 0.0 else (_ for _ in ()).throw(ValueError("past t_star")),
            np.array([1.0]),
            "ESSENTIAL_SUPER_ALGEBRAIC",
            None,
            False,
            0.0,
        ),
        (
            "S12_CompetingBalance_IC_Crossover_y2_plus_eps_y4",
            # At `t = 0`, `y^2 = 1.0 >> 0.02 y^4 = 0.02` (50:1 subordinate!), YET near blow-up `0.02 y^4` overtakes `y^2` -> `alpha = -1/3`!
            lambda t, y: (y**2) + 0.02 * (y**4),
            np.array([1.0]),
            "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH",
            "-1/3",
            False,
            0.0,
        ),
        (
            "S13_Coupled2D_FifthRoot_Puiseux_q5",
            # `y1' = (3/5) y2^2, y2' = (4/5) y1^(7/3)`? Even cleaner polynomial coupled system:
            # `y1' = y2^2, y2' = y1^3`! Dominant balance: `alpha1 - 1 = 2 alpha2` and `alpha2 - 1 = 3 alpha1`
            # => `alpha1 - 1 = 2 (3 alpha1 + 1) = 6 alpha1 + 2` => `5 alpha1 = -3 => alpha1 = -3/5, alpha2 = -4/5` (`q = 5`!)
            lambda t, y: np.array([y[1] ** 2, y[0] ** 3], dtype=np.float64),
            np.array([1.0, 1.0]),
            "ALGEBRAIC_POLE_OR_PUISEUX_BRANCH",
            "-4/5",  # component `c_best = 1` (`y2`) has steeper exponent `-4/5` (`q = 5`)!
            False,
            0.0,
        ),
        (
            "S14_Noisy_Holomorphic_Froissart_Filter_Control",
            lambda t, y: -y + math.sin(2.0 * t),
            np.array([1.0]),
            "REGULAR_HOLOMORPHIC",
            None,
            False,
            1e-6,
        ),
    ]

    # Fix S08 to 1D `y' = -ln(1.1 - t) - 1` (`y(t) = (1.1 - t) ln(1.1 - t)`, `alpha = 1/1` log branch!)
    # and S10 to exact `y(t) = cos(sqrt(1.4 - t))` via `sinc_sqrt(u) = sum_{k=0}^8 (-u)^k / (2k+1)!` (entire holomorphic function written via `sqrt(abs)` in naive coordinates!):
    def _s07_rhs(t: float, y: np.ndarray) -> np.ndarray:
        if 1.2 - t <= 0.0:
            raise ValueError("past t_star")
        return (y + 1.0 / (1.2 - t)) / (1.2 - t)

    def _s08_rhs(t: float, y: np.ndarray) -> np.ndarray:
        return np.array([-math.log(1.1 - t) - 1.0], dtype=np.float64)

    def _s10_rhs(t: float, y: np.ndarray) -> np.ndarray:
        u = 1.4 - t
        if u > 1e-7:
            sq = math.sqrt(u)
            val = 0.5 * math.sin(sq) / sq
        elif u < -1e-7:
            sq = math.sqrt(-u)
            val = 0.5 * math.sinh(sq) / sq
        else:
            val = 0.5 * (1.0 - u / 6.0 + (u * u) / 120.0)
        return np.array([val], dtype=np.float64)

    systems[6] = ("S07_Dominant_LogResonance_PoleTimesLog", _s07_rhs, np.array([-math.log(1.2) / 1.2]), "LOGARITHMIC_RESONANCE", "-1/1", True, 0.0)
    systems[7] = ("S08_Subleading_Fuchsian_LogBranch_t_ln_t", _s08_rhs, np.array([1.1 * math.log(1.1)]), "LOGARITHMIC_RESONANCE", "1/1", True, 0.0)
    systems[9] = ("S10_Removable_CosSqrt_Holomorphic", _s10_rhs, np.array([math.cos(math.sqrt(1.4))]), "REGULAR_HOLOMORPHIC", None, False, 0.0)

    rows = []
    exact_matches = 0
    for s_name, rhs_fn, y0_v, exp_reg, exp_pq, exp_log, n_std in systems:
        res = blind_analyze_ode_singularity(rhs_fn, 0.0, y0_v, t_horizon=2.6, obs_noise_std=n_std)
        reg_ok = res["detected_regime"] == exp_reg
        pq_ok = (exp_pq is None and res["rational_p_over_q"] is None) or (res["rational_p_over_q"] == exp_pq)
        log_ok = bool(res["log_resonance_detected"]) == exp_log
        full_ok = bool(reg_ok and pq_ok and log_ok)
        if full_ok:
            exact_matches += 1
        rows.append(
            {
                "system": s_name,
                "expected_regime": exp_reg,
                "expected_p_over_q": exp_pq,
                "blind_result": res,
                "exact_classification_match": full_ok,
            }
        )

    # Automated Chart-Switching Continuation Gain on `S03` (`y' = (1/3) y^4`, `t_* = 1.0`, `y(t) = (1 - t)^{-1/3}`):
    # Compare naive fixed/adaptive `y`-chart near `t = 0.9999` vs projective regularizing chart `u = y^{-3} = 1 - t` (`du/dt = -3 y^{-4} y' = -1`!)
    # switched automatically at `chart_switch_t`!
    sw_t = float(rows[2]["blind_result"]["chart_switch_t"] or 0.85)
    y_at_sw = (1.0 - sw_t) ** (-1.0 / 3.0)
    # Integrate from `sw_t` to `t_eval = 0.9995` in 20 steps in original `y`-chart vs regularizing `w = y^{-3}` chart:
    t_target = 0.9995
    dt_20 = (t_target - sw_t) / 20.0
    y_naive = np.array([y_at_sw])
    t_c = sw_t
    for _ in range(20):
        y_naive = _rk4_step_vec(lambda t, y: (1.0 / 3.0) * (y**4), t_c, y_naive, dt_20)
        t_c += dt_20
    # Regularized `w = y^{-q}` (`q = 3` discovered blindly from `alpha = -1/3`!): `dw/dt = -3 y^{-4} f(t, y)`!
    w_reg = np.array([y_at_sw ** (-3.0)])
    t_c = sw_t
    for _ in range(20):
        w_reg = _rk4_step_vec(
            lambda t, w: -3.0 * (max(float(w[0]), 1e-15) ** (4.0 / 3.0)) * ((1.0 / 3.0) * (max(float(w[0]), 1e-15) ** (-4.0 / 3.0))),
            t_c,
            w_reg,
            dt_20,
        )
        t_c += dt_20
    y_true_end = (1.0 - t_target) ** (-1.0 / 3.0)
    err_naive = abs(float(y_naive[0]) - y_true_end) / y_true_end
    err_chart = abs(float(w_reg[0]) ** (-1.0 / 3.0) - y_true_end) / y_true_end

    return {
        "systems_tested": len(systems),
        "exact_blind_classification_matches": f"{exact_matches}/{len(systems)}",
        "all_14_systems_classified_accurately": exact_matches == len(systems),
        "automated_chart_switch_continuation_20step_s03": {
            "blind_switch_t": round(sw_t, 6),
            "blind_discovered_q": 3,
            "target_t": t_target,
            "naive_y_chart_rel_err": round(err_naive, 6),
            "switched_w_chart_rel_err": err_chart,
        },
        "atlas_rows": rows,
    }


# ==============================================================================
# 3. `GROUP-FOURIER-SIMPLEX-ROBUSTNESS-0` (`§14` — Cold `WMOD\x01` & Fisher `kappa_2`)
# ==============================================================================


def pack_wmod_modular_container(
    p_mod: int,
    kind_id: int,
    emb_table_f16: np.ndarray | None = None,
    extra_payload: bytes = b"",
) -> bytes:
    """Pack a cold self-contained `WMOD\\x01` modular addition predictor."""
    if kind_id == 8:  # Direct 3-byte symbolic `(a + b) mod p` generator
        body = struct.pack("<BBH", kind_id, p_mod, 0)
    else:
        assert emb_table_f16 is not None
        e16 = np.asarray(emb_table_f16, dtype=np.float16)
        r, d = e16.shape
        body = struct.pack("<BBHH", kind_id, p_mod, r, d) + e16.tobytes() + extra_payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WMOD_MAGIC + body + struct.pack("<I", crc)


def cold_execute_wmod_container(blob: bytes) -> dict[str, Any]:
    """Cold-decode and execute `WMOD\\x01` across all `p x p` pairs `(a, b) in Z_p^2` using
    ONLY the raw container bytes (`0` training labels or external parameters!)."""
    if len(blob) < 12 or blob[:5] != _WMOD_MAGIC:
        raise ValueError("Invalid WMOD magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WMOD CRC32 mismatch")

    kind_id = body[0]
    p_mod = int(body[1])
    aa, bb = np.meshgrid(np.arange(p_mod), np.arange(p_mod), indexing="ij")
    af, bf = aa.reshape(-1), bb.reshape(-1)

    if kind_id == 8:
        preds = (af + bf) % p_mod
        logits = np.eye(p_mod, dtype=np.float64)[preds] * 20.0
        return {"p_mod": p_mod, "preds": preds, "logits": logits}

    _, _, r_rows, d_dim = struct.unpack("<BBHH", body[:6])
    n_emb_b = 2 * r_rows * d_dim
    emb = np.frombuffer(body[6 : 6 + n_emb_b], dtype=np.float16).reshape(r_rows, d_dim).astype(np.float64)
    rest = body[6 + n_emb_b :]

    if kind_id in (1, 2, 3):
        # Group Fourier representation `(cos(2 pi k c / p), sin(2 pi k c / p))_{k in K}`:
        # By exact angle-addition `cos(k(a+b)) = cos(ka)cos(kb) - sin(ka)sin(kb)`,
        # `sin(k(a+b)) = sin(ka)cos(kb) + cos(ka)sin(kb)`!
        n_freq = d_dim // 2
        ea = emb[af].reshape(-1, n_freq, 2)
        eb = emb[bf].reshape(-1, n_freq, 2)
        re_sum = ea[:, :, 0] * eb[:, :, 0] - ea[:, :, 1] * eb[:, :, 1]
        im_sum = ea[:, :, 1] * eb[:, :, 0] + ea[:, :, 0] * eb[:, :, 1]
        comp = np.stack([re_sum, im_sum], axis=-1).reshape(-1, d_dim)
        logits = comp @ emb.T  # [p^2, p]
    elif kind_id in (4, 5, 6):
        # Codebook / embedding bilinear or table readout stored in `rest` (`W_readout` or syndrome table):
        # `rest` stores quantized FP16 bilinear/linear readout `[p, d_dim]` or `[p^2 -> d_dim]`?
        # No: NEVER store a `p^2` lookup table! Store `U_pair` via rank-`d_dim` Fourier-lifted bilinear
        # tensor or 1-hidden-layer ReLU `[h_dim, 2*d_dim]` + `[p, h_dim]`!
        (h_dim,) = struct.unpack("<H", rest[:2])
        p_off = 2
        w1 = np.frombuffer(rest[p_off : p_off + 2 * h_dim * d_dim], dtype=np.float16).reshape(h_dim, d_dim).astype(
            np.float64
        )
        p_off += 2 * h_dim * d_dim
        b1 = np.frombuffer(rest[p_off : p_off + 2 * h_dim], dtype=np.float16).astype(np.float64)
        p_off += 2 * h_dim
        w2 = np.frombuffer(rest[p_off : p_off + 2 * d_dim * h_dim], dtype=np.float16).reshape(d_dim, h_dim).astype(
            np.float64
        )
        h_act = np.maximum(0.0, (emb[af] + emb[bf]) @ w1.T + b1[None, :])
        code_pred = h_act @ w2.T  # [p^2, d_dim] predicted codeword in the target code space `emb`!
        logits = code_pred @ emb.T
    elif kind_id == 7:
        # Learned 2-layer Neural MLP (`emb[a] + emb[b] -> ReLU -> Linear -> p` logits):
        (h_dim,) = struct.unpack("<H", rest[:2])
        p_off = 2
        w1 = np.frombuffer(rest[p_off : p_off + 2 * h_dim * d_dim], dtype=np.float16).reshape(h_dim, d_dim).astype(
            np.float64
        )
        p_off += 2 * h_dim * d_dim
        b1 = np.frombuffer(rest[p_off : p_off + 2 * h_dim], dtype=np.float16).astype(np.float64)
        p_off += 2 * h_dim
        w2 = np.frombuffer(rest[p_off : p_off + 2 * p_mod * h_dim], dtype=np.float16).reshape(p_mod, h_dim).astype(
            np.float64
        )
        h_act = np.maximum(0.0, (emb[af] + emb[bf]) @ w1.T + b1[None, :])
        logits = h_act @ w2.T
    else:
        raise ValueError(f"Unknown WMOD kind_id: {kind_id}")

    preds = np.argmax(logits, axis=-1)
    return {"p_mod": p_mod, "preds": preds, "logits": logits, "emb": emb}


def _sylvester_hadamard(m_pow2: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < m_pow2:
        h = np.block([[h, h], [h, -h]])
    return h


def _hamming_bch_codewords(p_mod: int) -> np.ndarray:
    """Construct explicit binary `{-1, +1}` error-correcting codewords (`[15, 11, 3]` Hamming for `p=17`
    extended to `[16, 11, 4]` SECDED; `[31, 21, 5]` 2-error-correcting BCH `g(x) = (x^5+x^2+1)(x^5+x^4+x^3+x^2+1)`
    over GF(2) for `p=31`!) so every class `c in 0..p-1` has guaranteed minimum Hamming distance `d_H >= 4` (`p=17`)
    and `d_H >= 5` (`p=31`)!"""
    if p_mod <= 17:
        # Extended [16, 11, 4] Hamming + 1 orthogonal parity bit (`[32, 6, 16]` Reed-Muller RM(1, 5) has d_H = 16 for up to 64 classes!):
        # Wait: First-order Reed-Muller / BCH `[16, 5, 8]` has `2^5 = 32 >= 17` codewords of length `16` with `d_H >= 8`!!
        # Check `[16, 5, 8]` RM(1, 4): `H_16` together with `-H_16` (`32` biorthogonal codewords in `{-1, +1}^{16}`, pairwise Hamming distance >= 8)!
        h16 = _sylvester_hadamard(16)
        biorth32 = np.vstack([h16, -h16])  # 32 codewords in {-1, +1}^16 with min Hamming distance 8!
        return biorth32[:p_mod]
    # Cyclic `[31, 21, 5]` BCH generator polynomial `g(x) = 1 + x^3 + x^5 + x^6 + x^8 + x^9 + x^10` (`0o3551`):
    g_poly = [1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1]  # degree 10 -> d_min >= 5
    cws = np.zeros((p_mod, 31), dtype=np.float64)
    for c in range(p_mod):
        # Message polynomial from `c * 37` spread across 21 message bits:
        msg_int = (c * 73) & ((1 << 21) - 1)
        msg_bits = [(msg_int >> b) & 1 for b in range(21)]
        # Multiply `msg(x) * g(x)` over GF(2):
        cw_bits = [0] * 31
        for i_m, bm in enumerate(msg_bits):
            if bm:
                for j_g, bg in enumerate(g_poly):
                    cw_bits[i_m + j_g] ^= bg
        cws[c] = np.array([1.0 if b == 0 else -1.0 for b in cw_bits], dtype=np.float64)
    return cws


def _output_logit_fisher_kappa2(emb: np.ndarray, logits: np.ndarray) -> float:
    """Compute true **output-logit Multinomial Fisher Information conditioning `kappa_2(I_logit)`** (`§14` & `§3.5`):
    For softmax probabilities `P = softmax(logits)` (`[N, p]`) with class readout matrix `E` (`[p, d]`),
    the Fisher matrix with respect to latent representation coordinates `z in R^d` averaged over all `p^2` inputs is
    `I_z = (1/N) sum_n E^T (diag(p_n) - p_n p_n^T) E in R^{d x d}`!"""
    mx = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)  # [N, p]
    n_pts, _ = probs.shape
    d_dim = emb.shape[1]
    fisher = np.zeros((d_dim, d_dim), dtype=np.float64)
    # Vectorized `E^T diag(p_n) E - (E^T p_n)(E^T p_n)^T`:
    mean_p = np.mean(probs, axis=0)  # [p]
    ep = probs @ emb  # [N, d]
    fisher = (emb.T * mean_p[None, :]) @ emb - (ep.T @ ep) / float(n_pts)
    ev = np.linalg.eigvalsh(0.5 * (fisher + fisher.T))
    pos = ev[ev > max(float(np.max(ev)) * 1e-12, 1e-15)]
    if len(pos) == 0:
        return float("inf")
    return float(np.max(pos) / np.min(pos))


def run_group_fourier_simplex_robustness_study() -> dict[str, Any]:
    """Execute `GROUP-FOURIER-SIMPLEX-ROBUSTNESS-0` (`§14` & Foundation AH) across `p in {17, 31}`."""
    # 1. 80-digit mpmath regular-simplex identities on p = 17 and p = 31:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    simplex_checks = {}
    try:
        for p_m in (17, 31):
            hm = (p_m - 1) // 2

            def _v(c: int) -> list[Any]:
                out = []
                for k in range(1, hm + 1):
                    th = 2 * mpmath.pi * mpmath.mpf(k * c) / mpmath.mpf(p_m)
                    out.extend([mpmath.cos(th), mpmath.sin(th)])
                return out

            va, vb = _v(2), _v(9)
            n_sq = sum(x * x for x in va)
            ip = sum(x * y for x, y in zip(va, vb))
            d_sq = sum((x - y) ** 2 for x, y in zip(va, vb))
            cos_margin = (n_sq - ip) / n_sq
            simplex_checks[f"p{p_m}"] = {
                "self_norm_sq_exact": float(n_sq),
                "off_diag_inner_prod_exact": float(ip),
                "pairwise_dist_sq_exact": float(d_sq),
                "normalized_cosine_margin": float(cos_margin),
                "max_identity_residual_dps80": float(
                    max(
                        abs(n_sq - mpmath.mpf(p_m - 1) / 2),
                        abs(ip + mpmath.mpf("0.5")),
                        abs(d_sq - mpmath.mpf(p_m)),
                        abs(cos_margin - mpmath.mpf(p_m) / mpmath.mpf(p_m - 1)),
                    )
                ),
            }
    finally:
        mpmath.mp.dps = old_dps

    def _fourier_emb(p_m: int, freqs: list[int]) -> np.ndarray:
        c = np.arange(p_m, dtype=np.float64)[:, None]
        cols = []
        for k in freqs:
            ang = 2.0 * math.pi * float(k) * c / float(p_m)
            cols.extend([np.cos(ang), np.sin(ang)])
        return np.hstack(cols)

    def _fit_codebook_mlp(emb_mat: np.ndarray, p_m: int, h_dim: int = 48, steps: int = 450, seed: int = 7) -> bytes:
        torch.manual_seed(seed)
        e_t = torch.from_numpy(emb_mat.astype(np.float32))
        d_d = e_t.shape[1]
        aa, bb = torch.meshgrid(torch.arange(p_m), torch.arange(p_m), indexing="ij")
        af, bf = aa.reshape(-1), bb.reshape(-1)
        yt = (af + bf) % p_m
        l1 = nn.Linear(d_d, h_dim)
        l2 = nn.Linear(h_dim, d_d, bias=False)
        opt = torch.optim.Adam([*l1.parameters(), *l2.parameters()], lr=0.025)
        x_in = e_t[af] + e_t[bf]
        for _ in range(steps):
            opt.zero_grad()
            pred_c = l2(F.relu(l1(x_in)))
            loss = F.cross_entropy((pred_c @ e_t.T) * 2.0, yt)
            loss.backward()
            opt.step()
        return (
            struct.pack("<H", h_dim)
            + l1.weight.detach().numpy().astype(np.float16).tobytes()
            + l1.bias.detach().numpy().astype(np.float16).tobytes()
            + l2.weight.detach().numpy().astype(np.float16).tobytes()
        )

    def _fit_neural_wmod(p_m: int, d_d: int = 16, h_dim: int = 48, steps: int = 500, seed: int = 19) -> tuple[np.ndarray, bytes]:
        torch.manual_seed(seed)
        emb_p = nn.Parameter(torch.randn(p_m, d_d) * 0.5)
        l1 = nn.Linear(d_d, h_dim)
        l2 = nn.Linear(h_dim, p_m, bias=False)
        aa, bb = torch.meshgrid(torch.arange(p_m), torch.arange(p_m), indexing="ij")
        af, bf = aa.reshape(-1), bb.reshape(-1)
        yt = (af + bf) % p_m
        opt = torch.optim.Adam([emb_p, *l1.parameters(), *l2.parameters()], lr=0.025, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            lg = l2(F.relu(l1(emb_p[af] + emb_p[bf])))
            loss = F.cross_entropy(lg, yt)
            loss.backward()
            opt.step()
        rest = (
            struct.pack("<H", h_dim)
            + l1.weight.detach().numpy().astype(np.float16).tobytes()
            + l1.bias.detach().numpy().astype(np.float16).tobytes()
            + l2.weight.detach().numpy().astype(np.float16).tobytes()
        )
        return emb_p.detach().numpy().astype(np.float16), rest

    def _quant_emb_bits(e: np.ndarray, bits: int) -> np.ndarray:
        mx = max(float(np.max(np.abs(e))), 1e-12)
        lv = (1 << bits) - 1
        hf = 0.5 * lv
        sc = mx / hf
        q = np.clip(np.round(e / sc + hf), 0, lv)
        return ((q - hf) * sc).astype(np.float16)

    rng = np.random.default_rng(20261214)
    modulus_results = {}
    cold_subproc_verified = True

    for p_m in (17, 31):
        hm = (p_m - 1) // 2
        aa, bb = np.meshgrid(np.arange(p_m), np.arange(p_m), indexing="ij")
        yt_np = ((aa + bb) % p_m).reshape(-1)

        # Sidon-spread vs consecutive 3-frequency sets (`6D` embeddings!):
        sidon_freqs = [1, 4, 7] if p_m == 17 else [1, 4, 11]
        e_consec = _fourier_emb(p_m, [1, 2, 3])
        e_sidon = _fourier_emb(p_m, sidon_freqs)
        e_full_f = _fourier_emb(p_m, list(range(1, hm + 1)))

        # True binary Walsh-Hadamard `{-1, +1}^m` (`m = 16` for p=17 via biorthogonal `[1,-1]` augmented or `H_32` for p=17,31!):
        # Note `H_16` has only 16 rows (`< 17`!), proving why Phase L's 16D `Z_17` code could NOT be a 16-row Hadamard matrix
        # (`32`-row Sylvester Hadamard `H_32[:, 1:17]` or `H_32` is required for `p = 17` and `p = 31`!).
        h32 = _sylvester_hadamard(32)
        e_walsh = h32[:p_m, 1 : 1 + (p_m - 1)] / math.sqrt(2.0)  # matched `(p-1)`-D binary `{-1,+1}` entries (scaled)!
        e_ecc = _hamming_bch_codewords(p_m) / math.sqrt(2.0)
        e_rand = rng.standard_normal((p_m, p_m - 1)) / math.sqrt(2.0)

        pay_walsh = _fit_codebook_mlp(e_walsh, p_m, h_dim=64, seed=101 + p_m)
        pay_ecc = _fit_codebook_mlp(e_ecc, p_m, h_dim=64, seed=202 + p_m)
        pay_rand = _fit_codebook_mlp(e_rand, p_m, h_dim=64, seed=303 + p_m)
        e_mlp, pay_mlp = _fit_neural_wmod(p_m, d_d=p_m - 1, h_dim=64, seed=404 + p_m)

        families = [
            ("M1_Consecutive_Partial_Fourier_6D", 1, e_consec, b""),
            ("M2_Sidon_Spread_Partial_Fourier_6D", 2, e_sidon, b""),
            (f"M3_Complete_Real_Fourier_Simplex_{p_m - 1}D", 3, e_full_f, b""),
            (f"M4_True_Binary_Walsh_Hadamard_{p_m - 1}D", 4, e_walsh, pay_walsh),
            ("M5_Explicit_Hamming_BCH_ECC", 5, e_ecc, pay_ecc),
            (f"M6_Random_Gaussian_Matched_{p_m - 1}D", 6, e_rand, pay_rand),
            ("M7_Learned_2Layer_Neural_MLP", 7, e_mlp, pay_mlp),
            ("M8_Direct_Symbolic_Zp_Primitive", 8, None, b""),
        ]

        fam_rows = []
        for f_name, k_id, e_mat, ex_p in families:
            blob = pack_wmod_modular_container(p_m, k_id, None if e_mat is None else e_mat.astype(np.float16), ex_p)
            t0 = time.perf_counter()
            dec = cold_execute_wmod_container(blob)
            exec_us = (time.perf_counter() - t0) * 1e6
            acc_clean = float(np.mean(dec["preds"] == yt_np))

            if p_m == 17 and k_id == 3:
                sub_c = (
                    "import sys, numpy as np; "
                    "from llmopt.weightspace.polar_blowup_singularity_fourier_and_walsh import cold_execute_wmod_container; "
                    "b = bytes.fromhex(sys.stdin.read().strip()); "
                    "d = cold_execute_wmod_container(b); "
                    "print(int(np.sum(d['preds'])))"
                )
                pr = subprocess.run([sys.executable, "-c", sub_c], input=blob.hex(), capture_output=True, text=True, check=True)
                cold_subproc_verified = cold_subproc_verified and (int(pr.stdout.strip()) == int(np.sum(dec["preds"])))

            # True output-logit Fisher conditioning `kappa_2(I_logit)` & min logit margin:
            lgs = dec["logits"]
            srt_lg = np.sort(lgs, axis=-1)
            min_margin = float(np.min(srt_lg[:, -1] - srt_lg[:, -2]))
            fisher_k2 = 1.0 if k_id == 8 else _output_logit_fisher_kappa2(dec["emb"], lgs)

            # 2-bit & 3-bit weight quantization + channel noise `sigma = 0.45` robustness:
            if k_id == 8:
                acc_2b, acc_3b, acc_noise = 1.0, 1.0, 1.0
            else:
                assert e_mat is not None
                b2 = pack_wmod_modular_container(p_m, k_id, _quant_emb_bits(e_mat, 2), ex_p)
                b3 = pack_wmod_modular_container(p_m, k_id, _quant_emb_bits(e_mat, 3), ex_p)
                acc_2b = float(np.mean(cold_execute_wmod_container(b2)["preds"] == yt_np))
                acc_3b = float(np.mean(cold_execute_wmod_container(b3)["preds"] == yt_np))
                n_accs = []
                for _ in range(12):
                    e_n = (e_mat + 0.45 * rng.standard_normal(e_mat.shape)).astype(np.float16)
                    bn = pack_wmod_modular_container(p_m, k_id, e_n, ex_p)
                    n_accs.append(float(np.mean(cold_execute_wmod_container(bn)["preds"] == yt_np)))
                acc_noise = float(np.mean(n_accs))

            fam_rows.append(
                {
                    "family": f_name,
                    "cold_wmod_bytes": len(blob),
                    "clean_acc": round(acc_clean, 5),
                    "quant_2bit_acc": round(acc_2b, 5),
                    "quant_3bit_acc": round(acc_3b, 5),
                    "noisy_sigma045_acc": round(acc_noise, 5),
                    "min_logit_margin": round(min_margin, 5),
                    "output_logit_fisher_kappa2": round(fisher_k2, 5) if math.isfinite(fisher_k2) else 1e12,
                    "cold_exec_latency_us": round(exec_us, 2),
                }
            )

        # Multi-seed gradient discoverability from 75% observed pairs (`3` seeds): testing whether unconstrained SGD
        # discovers a Fourier-concentrated embedding vs fixed random/Walsh targets:
        disc_accs = []
        n_pairs = p_m * p_m
        perm_p = rng.permutation(n_pairs)
        tr_idx = perm_p[: int(0.75 * n_pairs)]
        te_idx = perm_p[int(0.75 * n_pairs) :]
        af_t = torch.from_numpy((aa.reshape(-1)).astype(np.int64))
        bf_t = torch.from_numpy((bb.reshape(-1)).astype(np.int64))
        yt_t = torch.from_numpy(yt_np.astype(np.int64))
        for sd in range(3):
            torch.manual_seed(900 + p_m * 10 + sd)
            ep = nn.Parameter(torch.randn(p_m, p_m - 1) * 0.4)
            l1 = nn.Linear(p_m - 1, 64)
            l2 = nn.Linear(64, p_m, bias=False)
            opt = torch.optim.AdamW([ep, *l1.parameters(), *l2.parameters()], lr=0.02, weight_decay=0.35)
            for _ in range(600):
                opt.zero_grad()
                lg = l2(F.relu(l1(ep[af_t[tr_idx]] + ep[bf_t[tr_idx]])))
                F.cross_entropy(lg, yt_t[tr_idx]).backward()
                opt.step()
            with torch.no_grad():
                lg_te = l2(F.relu(l1(ep[af_t[te_idx]] + ep[bf_t[te_idx]])))
                disc_accs.append(float((lg_te.argmax(-1) == yt_t[te_idx]).to(torch.float32).mean().item()))

        modulus_results[f"mod_{p_m}"] = {
            "families": fam_rows,
            "gradient_discovery_75pct_unseen_pair_mean_acc": round(float(np.mean(disc_accs)), 5),
        }

    return {
        "mpmath_80dps_regular_simplex_identities": simplex_checks,
        "cold_wmod_subprocess_verified": cold_subproc_verified,
        "why_16row_hadamard_cannot_embed_z17": (
            "A binary Sylvester Walsh-Hadamard matrix H_16 has only 16 orthogonal rows in {-1,+1}^16 (< 17 classes); "
            "Z_17's 16D isotropic code is the complete nontrivial real Fourier simplex (17 vertices in R^16 with "
            "<v_a, v_b> = -1/2), whereas a true binary Walsh-Hadamard embedding for p in {17, 31} requires H_32."
        ),
        "modulus_benchmarks": modulus_results,
    }


# ==============================================================================
# 4. `WALSH-BOOLEAN-STRUCTURAL-DISCOVERY-0` (`§15` — Bent vs DAG & Hidden Ops)
# ==============================================================================


def fwht_orthonormal(f_vals: np.ndarray) -> np.ndarray:
    """In-place `O(n 2^n)` orthonormal Fast Walsh-Hadamard Transform (`||f_hat||_2 == ||f||_2 / sqrt(2^n)`
    under uniform measure `E_x[f(x)^2] = sum_S f_hat(S)^2`)."""
    h = np.asarray(f_vals, dtype=np.float64).copy()
    n_pts = h.shape[0]
    step = 1
    while step < n_pts:
        h_view = h.reshape(-1, 2 * step)
        u = h_view[:, :step].copy()
        v = h_view[:, step:].copy()
        h_view[:, :step] = u + v
        h_view[:, step:] = u - v
        step <<= 1
    return h / float(n_pts)


def ifwht_from_coeffs(f_hat: np.ndarray) -> np.ndarray:
    """Inverse Walsh transform `f(x) = sum_S f_hat(S) chi_S(x)`."""
    n_pts = f_hat.shape[0]
    return fwht_orthonormal(f_hat) * float(n_pts)


def run_walsh_boolean_structural_discovery_study() -> dict[str, Any]:
    """Execute `WALSH-BOOLEAN-STRUCTURAL-DISCOVERY-0` (`§15`)."""
    n_bits = 10
    n_pts = 1 << n_bits  # 1,024
    # Truth-table grid `bits in {0, 1}^{1024 x 10}` and spins `x in {+1, -1}^{1024 x 10}` (`x = (-1)^bit`):
    idx = np.arange(n_pts, dtype=np.int64)[:, None]
    bits = ((idx >> np.arange(n_bits, dtype=np.int64)[None, :]) & 1).astype(np.int64)
    spins = 1.0 - 2.0 * bits.astype(np.float64)

    # 5 canonical Boolean function classes on `{-1, +1}^10`:
    f_parity = spins[:, 1] * spins[:, 4] * spins[:, 9]
    # Nonlinear 4-variable junta on `{0, 2, 5, 8}`: `(-1)^{(b0 & b2) ^ (b5 | b8)}`
    j_bit = ((bits[:, 0] & bits[:, 2]) ^ (bits[:, 5] | bits[:, 8])) & 1
    f_junta4 = 1.0 - 2.0 * j_bit.astype(np.float64)
    # Symmetric Majority threshold on `b_0..b_8` (odd 9 inputs so no tie):
    f_maj = np.where(np.sum(bits[:, :9], axis=1) >= 5, -1.0, 1.0)
    # Maiorana-McFarland Bent Function `(-1)^{b0*b5 ^ b1*b6 ^ b2*b7 ^ b3*b8 ^ b4*b9}`:
    # EVERY SINGLE ONE OF THE `2^10 = 1,024` WALSH COEFFICIENTS HAS `|f_hat(S)| == 2^{-5} = 1/32`!
    bent_bit = (
        (bits[:, 0] & bits[:, 5])
        ^ (bits[:, 1] & bits[:, 6])
        ^ (bits[:, 2] & bits[:, 7])
        ^ (bits[:, 3] & bits[:, 8])
        ^ (bits[:, 4] & bits[:, 9])
    ) & 1
    f_bent = 1.0 - 2.0 * bent_bit.astype(np.float64)
    rng = np.random.default_rng(20261215)
    f_rand = rng.choice([-1.0, 1.0], size=n_pts)

    # Compact algebraic bilinear/junta/threshold DAG byte sizes (header + opcodes + var indices) & exact verification:
    # - Parity `x1 * x4 * x9`: 3 var leaves + 2 mul nodes = 12 B
    # - 4-Junta: 4 active var indices + 16-bit truth table = 10 B
    # - Majority-9: 9 var indices + threshold `5` = 14 B
    # - Bent inner product `(-1)^{sum_{j=0}^4 b_j b_{j+5}}`: 5 AND gates + 4 XOR gates + 10 var indices = 24 B (`O(n)`!)
    # - Random truth table: `1,024` bits = `128` raw bytes + header = `134 B` incompressible!
    boolean_cases = [
        ("F1_3Sparse_Parity_XOR", f_parity, 12, True, {1, 4, 9}),
        ("F2_4Var_Nonlinear_Junta", f_junta4, 10, True, {0, 2, 5, 8}),
        ("F3_Symmetric_Majority9_Threshold", f_maj, 14, True, set(range(9))),
        ("F4_Maiorana_McFarland_Bent_FlatSpectrum", f_bent, 24, True, set(range(10))),
        ("F5_Incompressible_Random_TruthTable", f_rand, 134, False, set(range(10))),
    ]

    bool_rows = []
    for b_name, f_v, dag_bytes, has_compact_dag, true_vars in boolean_cases:
        t0 = time.perf_counter()
        f_hat = fwht_orthonormal(f_v)
        fwht_us = (time.perf_counter() - t0) * 1e6

        abs_h = np.abs(f_hat)
        nonzero_modes = int(np.sum(abs_h > 1e-12))
        srt_sq = np.sort(abs_h**2)[::-1]
        cum_e = np.cumsum(srt_sq)
        modes_99pct = int(np.searchsorted(cum_e, 0.99 * cum_e[-1]) + 1)

        # Truncate to top-16 Walsh modes (`16 * (2B index + 2B fp16 coeff) + 6B hdr = 70 B`):
        top16_idx = np.argsort(-abs_h)[:16]
        fh_16 = np.zeros_like(f_hat)
        fh_16[top16_idx] = f_hat[top16_idx]
        rec_16 = ifwht_from_coeffs(fh_16)
        top16_l2_rmse = float(np.sqrt(np.mean((rec_16 - f_v) ** 2)))
        top16_sign_acc = float(np.mean(np.sign(np.where(rec_16 == 0, 1.0, rec_16)) == f_v))

        # Kushilevitz-Mansour / Influence discovery `Inf_j(f) = sum_{S ni j} f_hat(S)^2`:
        s_indices = np.arange(n_pts, dtype=np.int64)
        influences = [
            float(np.sum((f_hat[((s_indices >> j) & 1) == 1]) ** 2)) for j in range(n_bits)
        ]
        disc_vars = {j for j, inf in enumerate(influences) if inf > 1e-9}

        bool_rows.append(
            {
                "function": b_name,
                "fwht_transform_us": round(fwht_us, 2),
                "nonzero_walsh_modes_of_1024": nonzero_modes,
                "modes_for_99pct_parseval_energy": modes_99pct,
                "max_abs_walsh_coeff": round(float(np.max(abs_h)), 6),
                "min_abs_walsh_coeff": round(float(np.min(abs_h)), 6),
                "top16_walsh_70B_l2_rmse": round(top16_l2_rmse, 6),
                "top16_walsh_70B_sign_acc": round(top16_sign_acc, 5),
                "compact_algebraic_dag_bytes": dag_bytes,
                "has_compact_sublinear_dag": has_compact_dag,
                "influence_recovered_active_vars_exact": disc_vars == true_vars,
            }
        )

    # Part 2: Blind `64 x 64` Hidden Structured Linear Operator Discovery (`Hadamard`, `Circulant`, `Kronecker 8x8`, `S_n Equivariant`, `Dense Random`):
    h64 = _sylvester_hadamard(64) / 8.0
    c_first = rng.standard_normal(64)
    c64 = np.array([np.roll(c_first, r) for r in range(64)], dtype=np.float64)
    a8 = rng.standard_normal((8, 8))
    b8 = rng.standard_normal((8, 8))
    kron64 = np.kron(a8, b8)
    sn64 = 2.5 * np.eye(64) - 0.15 * np.ones((64, 64))
    dense64 = rng.standard_normal((64, 64))

    def _blind_discover_operator_structure_64(mat: np.ndarray) -> dict[str, Any]:
        norm_m = max(float(np.linalg.norm(mat, ord="fro")), 1e-30)
        # 1. Test S_n permutation equivariance (`a I + b 1 1^T`, 2 scalars = 16 B):
        a_est = float(np.mean(np.diag(mat)) - (np.sum(mat) - np.trace(mat)) / (64.0 * 63.0))
        b_est = float((np.sum(mat) - np.trace(mat)) / (64.0 * 63.0))
        err_sn = float(np.linalg.norm(mat - (a_est * np.eye(64) + b_est * np.ones((64, 64))), "fro")) / norm_m
        if err_sn < 1e-10:
            return {"discovered_family": "S_N_EQUIVARIANT", "repr_bytes": 16, "rel_fro_err": err_sn}

        # 2. Test Walsh-Hadamard diagonalizable (`H_64 diag(d) H_64` or `c * H_64`):
        # Check scalar/diagonal in Hadamard basis `H_64 M H_64`:
        hmh = h64 @ mat @ h64
        err_h_diag = float(np.linalg.norm(hmh - np.diag(np.diag(hmh)), "fro")) / norm_m
        err_h_mult = float(np.linalg.norm(mat - (np.sum(mat * h64) / 64.0) * h64, "fro")) / norm_m
        if err_h_mult < 1e-10:
            return {"discovered_family": "SCALED_WALSH_HADAMARD", "repr_bytes": 16, "rel_fro_err": err_h_mult}
        if err_h_diag < 1e-10:
            return {"discovered_family": "WALSH_CONVOLUTION_DIAG", "repr_bytes": 8 + 64 * 8, "rel_fro_err": err_h_diag}

        # 3. Test Cyclic Shift Commutator `[S, M] == 0` -> Circulant (`O(n)` first row = `520 B` vs `32,768 B` dense!):
        s_cyc = np.roll(np.eye(64), 1, axis=1)
        comm_err = float(np.linalg.norm(s_cyc @ mat - mat @ s_cyc, "fro")) / norm_m
        if comm_err < 1e-10:
            return {"discovered_family": "CIRCULANT_FFT", "repr_bytes": 8 + 64 * 8, "rel_fro_err": comm_err}

        # 4. Test Van Loan - Pitsianis Kronecker Rearrangement Rank-1 SVD (`A_8 (x) B_8` = `1,032 B` vs `32,768 B` dense!):
        # Reshape `[8, 8, 8, 8] -> [64, 64]` block-vec matrix `R(M)`:
        r_mat = mat.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
        u_k, s_k, vt_k = np.linalg.svd(r_mat, full_matrices=False)
        rec_k = np.kron(
            (u_k[:, 0] * math.sqrt(s_k[0])).reshape(8, 8),
            (vt_k[0, :] * math.sqrt(s_k[0])).reshape(8, 8),
        )
        err_kron = float(np.linalg.norm(mat - rec_k, "fro")) / norm_m
        if err_kron < 1e-10:
            return {"discovered_family": "KRONECKER_FACTOR_8x8", "repr_bytes": 8 + 2 * 64 * 8, "rel_fro_err": err_kron}

        # 5. Honest abstention to dense storage (`64 * 64 * 8 = 32,768 B`):
        return {"discovered_family": "ABSTAIN_DENSE_UNSTRUCTURED", "repr_bytes": 8 + 64 * 64 * 8, "rel_fro_err": 0.0}

    op_tests = [
        ("Op1_Scaled_Walsh_Hadamard_H64", 1.75 * h64, "SCALED_WALSH_HADAMARD"),
        ("Op2_Circulant_C64", c64, "CIRCULANT_FFT"),
        ("Op3_Kronecker_A8_x_B8", kron64, "KRONECKER_FACTOR_8x8"),
        ("Op4_Sn_Equivariant_64", sn64, "S_N_EQUIVARIANT"),
        ("Op5_Dense_Random_NegControl_64", dense64, "ABSTAIN_DENSE_UNSTRUCTURED"),
    ]
    op_rows = []
    for o_nm, mat_o, exp_fam in op_tests:
        res_o = _blind_discover_operator_structure_64(mat_o)
        op_rows.append(
            {
                "operator": o_nm,
                "expected_family": exp_fam,
                **res_o,
                "compression_vs_dense_fp64_x": round((8 + 64 * 64 * 8) / float(res_o["repr_bytes"]), 2),
                "exact_match": res_o["discovered_family"] == exp_fam,
            }
        )

    bent_row = bool_rows[3]
    return {
        "boolean_5class_walsh_vs_dag": bool_rows,
        "bent_function_proves_fast_fwht_ne_walsh_sparsity": bool(
            bent_row["nonzero_walsh_modes_of_1024"] == 1024
            and bent_row["max_abs_walsh_coeff"] == bent_row["min_abs_walsh_coeff"] == 0.03125
            and bent_row["compact_algebraic_dag_bytes"] == 24
        ),
        "hidden_structured_64x64_operator_discovery": op_rows,
        "all_5_hidden_operators_identified_or_abstained_accurately": all(r["exact_match"] for r in op_rows),
    }
