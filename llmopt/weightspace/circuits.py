"""Hyperoctahedral gauge group (Z_2^H x| S_H)^2 and cross-layer circuit invariants
for 1 -> H -> H -> 1 tanh MLPs.

Separates function-preserving symmetries:
  - Hyperoctahedral gauge G(p1, s1, p2, s2): exact function invariance f_G(x) == f(x)
from function-destroying wiring perturbations:
  - Independent row permutation R(p1, p2): preserves all neuron incoming norms and
    WeightReader token sets while breaking cross-layer connectivity.
"""
from __future__ import annotations

import torch


def apply_hyperoctahedral_gauge(
    weights: list[torch.Tensor],
    perm1: torch.Tensor,
    sign1: torch.Tensor,
    perm2: torch.Tensor,
    sign2: torch.Tensor,
) -> list[torch.Tensor]:
    """Apply (Z_2^H x| S_H)^2 hidden-neuron permutation + odd-activation sign gauge."""
    w1, b1, w2, b2, w3, b3 = weights
    s1 = sign1.to(dtype=w1.dtype, device=w1.device)
    s2 = sign2.to(dtype=w2.dtype, device=w2.device)
    return [
        w1[perm1] * s1[:, None],
        b1[perm1] * s1,
        s2[:, None] * w2[perm2][:, perm1] * s1[None, :],
        b2[perm2] * s2,
        w3[:, perm2] * s2[None, :],
        b3.clone(),
    ]


def apply_row_only_perm(
    weights: list[torch.Tensor],
    perm1: torch.Tensor,
    perm2: torch.Tensor,
) -> list[torch.Tensor]:
    """Permute incoming rows without permuting outgoing columns (destroys wiring)."""
    w1, b1, w2, b2, w3, b3 = weights
    return [w1[perm1], b1[perm1], w2[perm2], b2[perm2], w3.clone(), b3.clone()]


def extract_gauge_poly_paths17(weights: list[torch.Tensor]) -> torch.Tensor:
    """17 purely algebraic cross-layer polynomial path contractions on (w1, b1, W2, b2, w3, b3).
    Zero activation evaluations, zero spatial grid points; exact (Z_2^H x| S_H)^2 invariants."""
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    z_w = w2 @ w1
    z_b = w2 @ b1
    w2t_w3 = w2.T @ w3

    feats = [
        float(b3),
        float(w3 @ b2),
        float(w3 @ z_w),
        float(w3 @ z_b),
        float(w3 @ (w2 @ (w1.pow(3)))),
        float(w3 @ (w2 @ (w1.pow(2) * b1))),
        float(w3 @ (w2 @ (w1 * b1.pow(2)))),
        float(w3 @ (w2 @ (b1.pow(3)))),
        float(w3 @ (z_w.pow(3))),
        float(w3 @ (z_w.pow(2) * b2)),
        float(w3 @ (z_w * b2.pow(2))),
        float((w3.pow(3)) @ z_w),
        float(z_w.norm()),
        float(z_b.norm()),
        float(w2t_w3.norm()),
        float(z_w @ z_b),
        float(z_w @ b2),
    ]
    return torch.tensor(feats, dtype=torch.float32)


def extract_gauge_circuit22(weights: list[torch.Tensor]) -> torch.Tensor:
    """17 polynomial path contractions + 5 origin Maclaurin jet contractions (x = 0 only)."""
    poly17 = extract_gauge_poly_paths17(weights)
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    t1 = torch.tanh(b1)
    s1 = 1.0 - t1.pow(2)
    q1 = s1 * w1
    q2 = (-2.0 * t1 * s1) * w1.pow(2)
    q3 = (-2.0 * s1 * (1.0 - 3.0 * t1.pow(2))) * w1.pow(3)

    u2_0 = w2 @ t1 + b2
    t2 = torch.tanh(u2_0)
    s2 = 1.0 - t2.pow(2)
    beta2 = -2.0 * t2 * s2
    gamma2 = -2.0 * s2 * (1.0 - 3.0 * t2.pow(2))

    z1 = w2 @ q1
    z2 = w2 @ q2
    z3 = w2 @ q3

    c0 = float(w3 @ t2 + b3)
    c1 = float(w3 @ (s2 * z1))
    c2 = float(0.5 * (w3 @ (beta2 * z1.pow(2) + s2 * z2)))
    c3 = float((1.0 / 6.0) * (w3 @ (gamma2 * z1.pow(3) + 3.0 * beta2 * z1 * z2 + s2 * z3)))
    c_energy = float((s2.sqrt() * z1).norm())

    jet5 = torch.tensor([c0, c1, c2, c3, c_energy], dtype=torch.float32)
    return torch.cat([poly17, jet5], dim=0)


def extract_origin_jet_higher(weights: list[torch.Tensor]) -> tuple[float, float, float, float]:
    """Exact 4th- and 5th-order Faà di Bruno origin Maclaurin contractions (x = 0 only):
    returns (c4 = f^(4)(0)/24, c5 = f^(5)(0)/120, jet2_norm, jet4_ratio).
    """
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()

    t1 = torch.tanh(b1)
    s1 = 1.0 - t1.pow(2)
    q1 = s1 * w1
    q2 = (-2.0 * t1 * s1) * w1.pow(2)
    q3 = (-2.0 * s1 * (1.0 - 3.0 * t1.pow(2))) * w1.pow(3)
    q4 = (8.0 * t1 * s1 * (2.0 - 3.0 * t1.pow(2))) * w1.pow(4)
    q5 = (8.0 * s1 * (2.0 - 15.0 * t1.pow(2) + 15.0 * t1.pow(4))) * w1.pow(5)

    u2_0 = w2 @ t1 + b2
    t2 = torch.tanh(u2_0)
    s2 = 1.0 - t2.pow(2)
    beta2 = -2.0 * t2 * s2
    gamma2 = -2.0 * s2 * (1.0 - 3.0 * t2.pow(2))
    delta2 = 8.0 * t2 * s2 * (2.0 - 3.0 * t2.pow(2))
    eps2 = 8.0 * s2 * (2.0 - 15.0 * t2.pow(2) + 15.0 * t2.pow(4))

    z1 = w2 @ q1
    z2 = w2 @ q2
    z3 = w2 @ q3
    z4 = w2 @ q4
    z5 = w2 @ q5

    c2 = float(0.5 * (w3 @ (beta2 * z1.pow(2) + s2 * z2)))
    h2_4 = (
        delta2 * z1.pow(4)
        + 6.0 * gamma2 * z1.pow(2) * z2
        + beta2 * (3.0 * z2.pow(2) + 4.0 * z1 * z3)
        + s2 * z4
    )
    h2_5 = (
        eps2 * z1.pow(5)
        + 10.0 * delta2 * z1.pow(3) * z2
        + gamma2 * (15.0 * z1 * z2.pow(2) + 10.0 * z1.pow(2) * z3)
        + beta2 * (10.0 * z2 * z3 + 5.0 * z1 * z4)
        + s2 * z5
    )
    c4 = float((1.0 / 24.0) * (w3 @ h2_4))
    c5 = float((1.0 / 120.0) * (w3 @ h2_5))
    jet2_norm = float((s2.sqrt() * z2).norm())
    jet4_ratio = float(c4 / (abs(c2) + 0.05))
    return (c4, c5, jet2_norm, jet4_ratio)


def extract_gauge_circuit23_jet4(weights: list[torch.Tensor]) -> torch.Tensor:
    """22-feature probe + single 4th-order Maclaurin contraction c4 = f^(4)(0)/24."""
    base22 = extract_gauge_circuit22(weights)
    c4, _, _, _ = extract_origin_jet_higher(weights)
    return torch.cat([base22, torch.tensor([c4], dtype=torch.float32)], dim=0)


def extract_gauge_circuit26(weights: list[torch.Tensor]) -> torch.Tensor:
    """22-feature probe + (c4, c5, jet2_norm, jet4_ratio) evaluated strictly at x = 0."""
    base22 = extract_gauge_circuit22(weights)
    c4, c5, jet2_norm, jet4_ratio = extract_origin_jet_higher(weights)
    extra = torch.tensor([c4, c5, jet2_norm, jet4_ratio], dtype=torch.float32)
    return torch.cat([base22, extra], dim=0)


# ---------------------------------------------------------------------------
# WEIGHT-CIRCUIT-3: Strictly Fenced Global Spectral & Algebraic Invariants
# ---------------------------------------------------------------------------

def extract_gauge_algebraic_knot_spec(weights: list[torch.Tensor]) -> torch.Tensor:
    """Tier A (WEIGHT-CIRCUIT-3): Purely algebraic 3-layer coupled operator SVDs
    and intrinsic inflection-knot moments.

    Anti-grid fence: ZERO activation (`tanh`) evaluations, ZERO integrals, and
    ZERO spatial evaluation points x_q.
    Exact invariance under all (2^H * H!)^2 hyperoctahedral symmetries:
      M_ww[j, i] = w3[j] * W2[j, i] * w1[i] transforms purely as P2 @ M_ww @ P1^T
      because s2[j]^2 == 1 and s1[i]^2 == 1! Same for M_wb, M_bw, M_bb.
    """
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    base17 = extract_gauge_poly_paths17(weights).double()

    # Sign-invariant 3-layer coupled matrices M_ab[j, i] = left_a[j] * W2[j, i] * right_b[i]
    m_ww = w3[:, None] * w2 * w1[None, :]
    m_wb = w3[:, None] * w2 * b1[None, :]
    m_bw = b2[:, None] * w2 * w1[None, :]
    m_bb = b2[:, None] * w2 * b1[None, :]

    def _top_svs(mat: torch.Tensor, k: int = 4) -> list[float]:
        sv = torch.linalg.svdvals(mat)
        out = [float(sv[idx]) if idx < sv.numel() else 0.0 for idx in range(k)]
        out.append(float(sv.sum()))  # nuclear norm
        return out

    sv_feats = (
        _top_svs(m_ww, 4)
        + _top_svs(m_wb, 4)
        + _top_svs(m_bw, 3)
        + _top_svs(m_bb, 3)
        + _top_svs(w2, 4)  # orthogonal-invariant singular spectrum of W2 itself
    )

    # Sign-invariant per-neuron coupled summaries (permute purely under P1 or P2!)
    col_ww = m_ww.sum(dim=0)  # (W2^T w3)_i * w1_i
    col_wb = m_wb.sum(dim=0)  # (W2^T w3)_i * b1_i
    col_bw = m_bw.sum(dim=0)  # (W2^T b2)_i * w1_i
    col_energy = (m_ww.pow(2).sum(dim=0) + 1e-30).sqrt()

    # Regularized inflection knot location kappa_i = -b1_i * w1_i / (w1_i^2 + eps):
    # strictly EVEN in s1_i because (-b1_i)(-w1_i) == b1_i * w1_i!
    kappa1 = -(w1 * b1) / (w1.pow(2) + 0.04)
    in_inside_rat = 1.0 / (1.0 + (kappa1 / 2.0).pow(4))

    row_ww = m_ww.sum(dim=1)  # w3_j * (W2 w1)_j
    row_wb = m_wb.sum(dim=1)  # w3_j * (W2 b1)_j
    row_bw = m_bw.sum(dim=1)  # b2_j * (W2 w1)_j
    row_bb = m_bb.sum(dim=1)  # b2_j * (W2 b1)_j

    # Sort before summing so symmetric moments are bit-independent of neuron order
    def _sym_sum(v: torch.Tensor) -> float:
        vals, _ = torch.sort(v)
        return float(vals.sum())

    knot_and_coupled = [
        _sym_sum(col_ww * kappa1),
        _sym_sum(col_ww * kappa1.pow(2)),
        _sym_sum(col_ww * kappa1.pow(3)),
        _sym_sum(col_wb * kappa1),
        _sym_sum(col_wb * kappa1.pow(2)),
        _sym_sum(col_bw * kappa1),
        _sym_sum(col_energy * in_inside_rat),
        _sym_sum(col_ww * in_inside_rat),
        _sym_sum(col_ww.abs()),
        _sym_sum(col_wb.abs()),
        _sym_sum(row_ww.abs()),
        _sym_sum(row_wb.abs()),
        _sym_sum(row_ww * row_wb),
        _sym_sum(row_ww * row_bb),
        _sym_sum(row_wb * row_bw),
        _sym_sum((w3.pow(2)) * (w2.pow(2) @ w1.pow(2))),
        _sym_sum((w3.pow(2)) * (w2.pow(2) @ b1.pow(2))),
        float(b3.pow(2)),
    ]

    extra = torch.tensor(sv_feats + knot_and_coupled, dtype=torch.float64)
    return torch.cat([base17, extra], dim=0).float()


def _tanh_odd_maclaurin_coeffs(n_terms: int = 18) -> list[float]:
    """Exact rational Maclaurin coefficients t_{2k+1} of tanh(z) = sum_{k>=0} t_{2k+1} z^{2k+1}
    computed via the exact polynomial derivative recurrence d/dz tanh(z) = 1 - tanh(z)^2."""
    from fractions import Fraction

    # Represent d^m/dz^m tanh(z) = P_m(T) where T = tanh(z) and dT/dz = 1 - T^2
    poly = [Fraction(0), Fraction(1)]  # P_0(T) = T
    odd_coeffs: list[float] = []
    fact = Fraction(1)
    max_deg = 2 * n_terms - 1
    for deg in range(0, max_deg + 1):
        if deg > 0:
            fact *= deg
        if deg % 2 == 1:
            val_at_0 = poly[0]
            odd_coeffs.append(float(val_at_0 / fact))
        if deg == max_deg:
            break
        # P_{deg+1}(T) = (1 - T^2) * P_deg'(T)
        deriv = [poly[k] * k for k in range(1, len(poly))]
        nxt = [Fraction(0)] * (len(deriv) + 2)
        for k, c in enumerate(deriv):
            nxt[k] += c
            nxt[k + 2] -= c
        poly = nxt
    return odd_coeffs


_TANH_MACLAURIN_18 = _tanh_odd_maclaurin_coeffs(18)
_BINOM_TABLE = [
    [1],
    [1, 1],
    [1, 2, 1],
    [1, 3, 3, 1],
    [1, 4, 6, 4, 1],
]


def _polylog_neg_exp(two_abs_z: float, max_s: int = 5, n_terms: int = 38) -> list[float]:
    """Closed-form Li_1(-e^{-2|z|}) .. Li_{max_s}(-e^{-2|z|}) for |z| >= 0.5
    (where e^{-2|z|} <= e^{-1} ~= 0.3679, so 38 terms < 1e-17 truncation error)."""
    import math as _m

    t = _m.exp(-two_abs_z)
    out = [0.0] * max_s
    tn = 1.0
    sgn = 1.0
    for n in range(1, n_terms + 1):
        tn *= t
        sgn = -sgn
        term_base = sgn * tn
        inv_n = 1.0 / n
        pw = inv_n
        for s_idx in range(max_s):
            out[s_idx] += term_base * pw
            pw *= inv_n
    return out


def _closed_form_tanh_monomial_integrals(alpha: float, beta: float) -> list[float]:
    """Exact closed-form analytic integrals I_p(alpha, beta) = int_{-1}^{1} u^p tanh(alpha*u + beta) du
    for p = 0, 1, 2, 3, 4 with ZERO spatial quadrature points (error < 1e-15 across all R^2).

    Method:
      - Small |alpha| <= 0.25: exact Taylor expansion of tanh(beta + alpha*u) in powers of alpha*u
        around u = 0 via d^m/dz^m tanh(z)|_{z=beta} (convergence radius >= (pi/2)/0.25 = 6.28 >> 1),
        integrated against u^p via closed-form parity moments 2 / (p + m + 1).
      - General |alpha| > 0.25: partition [-1, 1] at the exact thresholds alpha*u + beta in {-0.5, +0.5}:
          * On |z| <= 0.5: exact Maclaurin series of tanh(z) integrated analytically against u^p.
          * On |z| >= 0.5: exact integration-by-parts antiderivative in terms of alternating
            polylogarithms Li_1..Li_5(-e^{-2|z|}).
    """
    import math as _m

    if abs(alpha) <= 0.25:
        # Exact derivatives d^m/dz^m tanh(z) at z = beta via polynomial recurrence in T = tanh(beta)
        t0 = _m.tanh(beta)
        # Keep polynomial in T in float64? Up to m = 22, direct recurrence of derivatives d_m at beta:
        # Let f(u) = tanh(beta + alpha*u) -> f'(u) = alpha * (1 - f(u)^2)!
        # Wait: Leibniz rule on f'(u) = alpha * (1 - f(u)^2) gives Taylor coefficients c_m = f^(m)(0)/m!
        # directly in O(M^2) with ZERO factorial overflow and ZERO catastrophic cancellation!
        M = 24
        c = [0.0] * (M + 1)
        c[0] = t0
        for m in range(0, M):
            # (f^2)_m = sum_{k=0}^m c[k] * c[m - k]
            sq_m = sum(c[k] * c[m - k] for k in range(m + 1))
            drv = (1.0 - sq_m) if m == 0 else (-sq_m)
            c[m + 1] = alpha * drv / (m + 1)
        out = [0.0] * 5
        for p in range(5):
            acc = 0.0
            for m in range(M + 1):
                if (p + m) % 2 == 0:
                    acc += c[m] * (2.0 / (p + m + 1))
            out[p] = acc
        return out

    # |alpha| > 0.25: determine intersections of z(u) = alpha*u + beta with {-0.5, +0.5}
    u_minus = (-0.5 - beta) / alpha
    u_plus = (0.5 - beta) / alpha
    u_lo, u_hi = (u_minus, u_plus) if u_minus < u_plus else (u_plus, u_minus)

    out = [0.0] * 5

    def _add_central(a: float, b: float) -> None:
        if b - a <= 1e-15:
            return
        za = alpha * a + beta
        zb = alpha * b + beta
        inv_alpha_p1 = 1.0 / alpha
        for p in range(5):
            # u^p = ((z - beta)/alpha)^p = alpha^{-p} sum_{r=0}^p C(p, r) (-beta)^{p-r} z^r
            acc_p = 0.0
            row_binom = _BINOM_TABLE[p]
            for r in range(p + 1):
                binom_w = row_binom[r] * ((-beta) ** (p - r))
                s_k = 0.0
                za_pow = za ** (r + 2)
                zb_pow = zb ** (r + 2)
                za2 = za * za
                zb2 = zb * zb
                for k, tk in enumerate(_TANH_MACLAURIN_18):
                    deg = 2 * k + 2 + r
                    s_k += tk * (zb_pow - za_pow) / deg
                    za_pow *= za2
                    zb_pow *= zb2
                acc_p += binom_w * s_k
            out[p] += acc_p * inv_alpha_p1
            inv_alpha_p1 /= alpha

    def _outer_antideriv(u: float, sgn_z: float) -> list[float]:
        # Antiderivative of u^p * tanh(alpha*u + beta) on region where sgn_z * (alpha*u + beta) >= 0.5
        # Using tanh(z) = sgn_z * (1 + 2 * sum_{n>=1} (-1)^n e^{-2 n |z|})
        # int u^p e^{-2 n sgn_z (alpha*u + beta)} du
        #   = -e^{-2 n |z|} sum_{j=0}^p [p! / ((p-j)! (2 n sgn_z alpha)^{j+1})] u^{p-j}
        abs_z = abs(alpha * u + beta)
        li_vals = _polylog_neg_exp(2.0 * abs_z, max_s=5, n_terms=38)
        two_s_alpha = 2.0 * sgn_z * alpha
        res = [0.0] * 5
        facts = (1.0, 1.0, 2.0, 6.0, 24.0)
        for p in range(5):
            lead = sgn_z * (u ** (p + 1)) / (p + 1)
            series_corr = 0.0
            denom_pow = two_s_alpha
            for j in range(p + 1):
                coeff = facts[p] / (facts[p - j] * denom_pow)
                u_pow = 1.0 if (p == j) else (u ** (p - j))
                series_corr += coeff * u_pow * li_vals[j]
                denom_pow *= two_s_alpha
            res[p] = lead - 2.0 * sgn_z * series_corr
        return res

    def _add_outer(a: float, b: float) -> None:
        if b - a <= 1e-15:
            return
        mid_z = alpha * (0.5 * (a + b)) + beta
        sgn_z = 1.0 if mid_z >= 0.0 else -1.0
        fb = _outer_antideriv(b, sgn_z)
        fa = _outer_antideriv(a, sgn_z)
        for p in range(5):
            out[p] += fb[p] - fa[p]

    # Left outer: [-1, min(1, max(-1, u_lo))]
    c_lo = max(-1.0, min(1.0, u_lo))
    c_hi = max(-1.0, min(1.0, u_hi))
    _add_outer(-1.0, c_lo)
    _add_central(c_lo, c_hi)
    _add_outer(c_hi, 1.0)
    return out


def _build_orthonormal_legendre_gaunt(max_deg: int = 4) -> torch.Tensor:
    """Exact rational Gaunt / Clebsch-Gordan triple-product tensor on L^2([-1, 1], du/2):
        G[m1, m2, m3] = (1/2) int_{-1}^{1} P_tilde_{m1}(u) P_tilde_{m2}(u) P_tilde_{m3}(u) du
    computed once from exact rational polynomial multiplication (zero quadrature points)."""
    from fractions import Fraction
    import math as _m

    # Unnormalized Legendre polynomials P_m(u) as exact rational coefficient lists
    polys: list[list[Fraction]] = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for m in range(1, max_deg):
        # (m+1) P_{m+1}(u) = (2m+1) u P_m(u) - m P_{m-1}(u)
        pm = polys[m]
        pm1 = polys[m - 1]
        nxt = [Fraction(0)] * (m + 2)
        for k, c in enumerate(pm):
            nxt[k + 1] += Fraction(2 * m + 1, m + 1) * c
        for k, c in enumerate(pm1):
            nxt[k] -= Fraction(m, m + 1) * c
        polys.append(nxt)

    def _mul(pa: list[Fraction], pb: list[Fraction]) -> list[Fraction]:
        res = [Fraction(0)] * (len(pa) + len(pb) - 1)
        for i, ca in enumerate(pa):
            for j, cb in enumerate(pb):
                res[i + j] += ca * cb
        return res

    g = torch.zeros((max_deg + 1, max_deg + 1, max_deg + 1), dtype=torch.float64)
    for m1 in range(max_deg + 1):
        for m2 in range(max_deg + 1):
            p12 = _mul(polys[m1], polys[m2])
            for m3 in range(max_deg + 1):
                p123 = _mul(p12, polys[m3])
                # (1/2) int_{-1}^1 sum c_k u^k du = sum_{k even} c_k / (k + 1)
                raw_int = sum(
                    (c / (k + 1) for k, c in enumerate(p123) if k % 2 == 0),
                    Fraction(0),
                )
                norm = _m.sqrt((2 * m1 + 1) * (2 * m2 + 1) * (2 * m3 + 1))
                g[m1, m2, m3] = float(raw_int) * norm
    return g


_GAUNT_5 = _build_orthonormal_legendre_gaunt(4)


def extract_gauge_polylog_legendre_spec(weights: list[torch.Tensor]) -> torch.Tensor:
    """Tier B (WEIGHT-CIRCUIT-3): Closed-form per-neuron polylogarithmic Legendre
    projections on [-2, 2] + Layer-2 Clebsch-Gordan / Gaunt cumulant contraction.

    Anti-grid fence: ZERO spatial quadrature points x_q anywhere in [-2, 2]!
    Every Layer-1 neuron's orthonormal Legendre modes m = 0..4 are evaluated analytically
    from closed-form endpoint polylogarithms Li_1..Li_5(-e^{-2|z|}) + central Maclaurin
    series, pushed exactly into Layer-2 spectral pre-activations U_hat[j, m] = (W2 @ mu)[j, m],
    and contracted through Layer-2's Gaunt algebra around mean pre-activation U_hat[j, 0].
    """
    import math as _m

    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    h1 = int(w1.numel())
    mu = torch.zeros((h1, 5), dtype=torch.float64)
    for i in range(h1):
        # Map x in [-2, 2] to u = x / 2 in [-1, 1]: w1 * x + b1 = (2 * w1) * u + b1
        ip = _closed_form_tanh_monomial_integrals(2.0 * float(w1[i]), float(b1[i]))
        # Orthonormal Legendre modes on L^2([-1, 1], du/2): P_tilde_m = sqrt(2m+1) * P_m,
        # <f, P_tilde_m> = (1/2) sqrt(2m+1) int_{-1}^1 f(u) P_m(u) du
        i0, i1, i2, i3, i4 = ip
        mu[i, 0] = 0.5 * i0
        mu[i, 1] = 0.5 * _m.sqrt(3.0) * i1
        mu[i, 2] = 0.5 * _m.sqrt(5.0) * (1.5 * i2 - 0.5 * i0)
        mu[i, 3] = 0.5 * _m.sqrt(7.0) * (2.5 * i3 - 1.5 * i1)
        mu[i, 4] = 0.5 * 3.0 * ((35.0 * i4 - 30.0 * i2 + 3.0 * i0) / 8.0)

    # Exact orthonormal Legendre coefficients of Layer-2 pre-activation U_j(u):
    u_hat = w2 @ mu  # [H2, 5]
    u_bar = b2 + u_hat[:, 0]  # exact mean pre-activation on [-2, 2]!
    du_hat = u_hat.clone()
    du_hat[:, 0] = 0.0  # zero-mean spectral fluctuation modes m = 1..4

    # Layer-2 derivatives around mean pre-activation u_bar:
    t2 = torch.tanh(u_bar)
    d1 = 1.0 - t2.pow(2)
    d2 = -2.0 * t2 * d1
    d3 = -2.0 * d1 * (1.0 - 3.0 * t2.pow(2))

    # Gaunt spectral products of delta_U_j in truncated Legendre basis m = 0..4:
    # sq_hat[j, m] = sum_{a,b} G[a, b, m] * du_hat[j, a] * du_hat[j, b]
    sq_hat = torch.einsum("ja,jb,abm->jm", du_hat, du_hat, _GAUNT_5)
    cu_hat = torch.einsum("ja,jb,abm->jm", sq_hat, du_hat, _GAUNT_5)

    # Layer-2 output Legendre modes H2_hat[j, m]:
    h2_hat = (
        d1[:, None] * du_hat
        + 0.5 * d2[:, None] * sq_hat
        + (1.0 / 6.0) * d3[:, None] * cu_hat
    )
    h2_hat[:, 0] += t2

    # End-to-end network Legendre spectral projections f_hat[0..4] (EXACT gauge invariants!):
    f_hat = w3 @ h2_hat  # [5]
    f_hat[0] += b3

    spec_var = float(f_hat[1:].pow(2).sum()) + 1e-12
    f_shares = [float(f_hat[m].pow(2)) / spec_var for m in range(1, 5)]
    even_share = f_shares[1] + f_shares[3]
    odd_share = f_shares[0] + f_shares[2]

    # Sign-invariant Layer-2 per-neuron spectral energies (sort before summing for bit-exactness)
    def _sym_sum(v: torch.Tensor) -> float:
        vals, _ = torch.sort(v)
        return float(vals.sum())

    l2_mode_norms = [_sym_sum((w3 * d1 * du_hat[:, m]).abs()) for m in range(1, 5)]
    l2_sq_norms = [_sym_sum((w3 * d2 * sq_hat[:, m]).abs()) for m in range(0, 5)]

    # Sign-invariant coupled operator in Legendre space: M_leg_m[j, i] = w3[j]*d1[j]*W2[j,i]*mu[i,m]
    sv_leg1 = torch.linalg.svdvals((w3 * d1)[:, None] * w2 * mu[:, 1][None, :])
    sv_leg2 = torch.linalg.svdvals((w3 * d1)[:, None] * w2 * mu[:, 2][None, :])
    sv_leg3 = torch.linalg.svdvals((w3 * d1)[:, None] * w2 * mu[:, 3][None, :])

    feats = (
        [float(f_hat[m]) for m in range(5)]
        + [float(_m.sqrt(spec_var)), even_share, odd_share]
        + f_shares
        + l2_mode_norms
        + l2_sq_norms
        + [float(sv_leg1[0]), float(sv_leg1[1]), float(sv_leg2[0]), float(sv_leg2[1]), float(sv_leg3[0]), float(sv_leg3[1])]
        + [
            _sym_sum(mu[:, 1].pow(2)),
            _sym_sum(mu[:, 2].pow(2)),
            _sym_sum(mu[:, 3].pow(2)),
            _sym_sum(mu[:, 4].pow(2)),
        ]
    )
    return torch.tensor(feats, dtype=torch.float32)


def extract_gauge_wiener_legendre_spec(weights: list[torch.Tensor]) -> torch.Tensor:
    """Tier B2 (WEIGHT-CIRCUIT-3): MacKay-damped Wiener-Hermite spectral contraction
    on orthonormal Legendre modes m = 0..4 (strictly ZERO spatial quadrature points).

    Fixes the secular linear bleed of raw 3rd-order Taylor Gaunt expansion when the
    Parseval pre-activation variance sigma_j^2 = sum_{m=1}^4 U_hat[j, m]^2 exceeds
    tanh's convergence radius pi/2:
      - Gaussian-convolved saturation scale s_j = sqrt(1 + (pi / 2) * sigma_j^2)
      - Orthogonalized Hermite chaos H_2 = delta_U^2 - sigma_j^2, H_3 = delta_U^3 - 3 * sigma_j^2 * delta_U.
    """
    import math as _m

    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    h1 = int(w1.numel())
    mu = torch.zeros((h1, 5), dtype=torch.float64)
    for i in range(h1):
        ip = _closed_form_tanh_monomial_integrals(2.0 * float(w1[i]), float(b1[i]))
        i0, i1, i2, i3, i4 = ip
        mu[i, 0] = 0.5 * i0
        mu[i, 1] = 0.5 * _m.sqrt(3.0) * i1
        mu[i, 2] = 0.5 * _m.sqrt(5.0) * (1.5 * i2 - 0.5 * i0)
        mu[i, 3] = 0.5 * _m.sqrt(7.0) * (2.5 * i3 - 1.5 * i1)
        mu[i, 4] = 0.5 * 3.0 * ((35.0 * i4 - 30.0 * i2 + 3.0 * i0) / 8.0)

    u_hat = w2 @ mu
    u_bar = b2 + u_hat[:, 0]
    du_hat = u_hat.clone()
    du_hat[:, 0] = 0.0

    # Exact Parseval variance sigma_j^2 of delta_U_j on [-2, 2] (modes m = 1..4)
    sigma2 = du_hat[:, 1:].pow(2).sum(dim=1)
    scale = (1.0 + 0.5 * _m.pi * sigma2).sqrt()

    t_eff = torch.tanh(u_bar / scale)
    c1_eff = (1.0 - t_eff.pow(2)) / scale
    c2_eff = (-2.0 * t_eff * (1.0 - t_eff.pow(2))) / scale.pow(2)
    c3_eff = (-2.0 * (1.0 - t_eff.pow(2)) * (1.0 - 3.0 * t_eff.pow(2))) / scale.pow(3)

    sq_hat = torch.einsum("ja,jb,abm->jm", du_hat, du_hat, _GAUNT_5)
    cu_hat = torch.einsum("ja,jb,abm->jm", sq_hat, du_hat, _GAUNT_5)

    # Subtract secular projections onto lower Wiener-Hermite orders:
    h2_chaos = sq_hat.clone()
    h2_chaos[:, 0] -= sigma2
    h3_chaos = cu_hat - 3.0 * sigma2[:, None] * du_hat

    h2_modes = (
        c1_eff[:, None] * du_hat
        + 0.5 * c2_eff[:, None] * h2_chaos
        + (1.0 / 6.0) * c3_eff[:, None] * h3_chaos
    )
    h2_modes[:, 0] += t_eff

    f_hat = w3 @ h2_modes
    f_hat[0] += b3

    spec_var = float(f_hat[1:].pow(2).sum()) + 1e-12
    f_shares = [float(f_hat[m].pow(2)) / spec_var for m in range(1, 5)]
    even_share = f_shares[1] + f_shares[3]
    odd_share = f_shares[0] + f_shares[2]

    sv_leg1 = torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, 1][None, :])
    sv_leg2 = torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, 2][None, :])
    sv_leg3 = torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, 3][None, :])

    feats = (
        [float(f_hat[m]) for m in range(5)]
        + [float(_m.sqrt(spec_var)), even_share, odd_share]
        + f_shares
        + [float(sv_leg1[0]), float(sv_leg2[0]), float(sv_leg3[0])]
    )
    return torch.tensor(feats, dtype=torch.float32)


def extract_gauge_circuit41_wiener_compact(weights: list[torch.Tensor]) -> torch.Tensor:
    """Compact 41-feature zero-grid invariant vector (`Circuit-26` + 15-feature
    Wiener-Hermite polylog Legendre modes), avoiding high-dim small-sample overfitting."""
    return torch.cat([extract_gauge_circuit26(weights), extract_gauge_wiener_legendre_spec(weights)], dim=0)


def extract_gauge_circuit_v3_fused(weights: list[torch.Tensor]) -> torch.Tensor:
    """Fused strict zero-grid weight-circuit invariant vector combining:
      - Circuit-26 (17 algebraic paths + origin Maclaurin jet up to order 5 at x = 0 only)
      - Tier A extra algebraic SVDs + inflection-knot rational moments
      - Tier B closed-form polylogarithmic Legendre modes + Gaunt cumulant contractions.
    Total spatial evaluation points outside x = 0: ZERO.
    """
    c26 = extract_gauge_circuit26(weights)
    tier_a_extra = extract_gauge_algebraic_knot_spec(weights)[17:]  # drop duplicate base17 prefix
    tier_b = extract_gauge_polylog_legendre_spec(weights)
    return torch.cat([c26, tier_a_extra, tier_b], dim=0)

