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

    Damps the secular linear bleed of raw 3rd-order Taylor Gaunt expansion when the
    truncated degree-4 Bessel/Parseval spectral energy sigma_{j,<=4}^2 = sum_{m=1}^4 U_hat[j, m]^2
    (a non-strict Bessel lower bound sigma_{j,<=4}^2 <= Var(U_j) = sigma_{j,<=4}^2 + R_{j,>4},
    strict whenever R_{j,>4} > 0) exceeds tanh's convergence radius pi/2:
      - Gaussian-convolved saturation scale s_j = sqrt(1 + (pi / 2) * sigma_{j,<=4}^2)
      - Approximate Wiener-Hermite chaos H_2 = delta_U^2 - sigma_{j,<=4}^2,
        H_3 = delta_U^3 - 3 * sigma_{j,<=4}^2 * delta_U.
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

    # Truncated Bessel/Parseval spectral energy sigma_{j,<=4}^2 (modes m = 1..4; lower bound on Var(U_j))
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


# ---------------------------------------------------------------------------
# Generalized Degree-M Unaliased Legendre Contraction & 2D Zero-Grid Extension
# (WEIGHT-CIRCUIT-4 Mathematical Qualification & 2D Generalization)
# ---------------------------------------------------------------------------


def _build_tanh_maclaurin_coeffs(n_terms: int = 26) -> tuple[float, ...]:
    """Exact rational Maclaurin coefficients t_k = tanh^{(2k+1)}(0) / (2k+1)! for k = 0..n_terms-1."""
    from fractions import Fraction

    max_m = 2 * n_terms
    # Leibniz recurrence on f'(z) = 1 - f(z)^2 with f(0) = 0 in exact Q:
    c = [Fraction(0)] * (max_m + 1)
    c[1] = Fraction(1)
    for m in range(1, max_m):
        sq_m = sum((c[k] * c[m - k] for k in range(m + 1)), Fraction(0))
        c[m + 1] = -sq_m / (m + 1)
    return tuple(float(c[2 * k + 1]) for k in range(n_terms))


_TANH_MACLAURIN_26 = _build_tanh_maclaurin_coeffs(26)


def _closed_form_tanh_monomial_integrals_general(
    alpha: float, beta: float, max_deg: int = 8
) -> list[float]:
    """Exact closed-form analytic integrals I_p(alpha, beta) = int_{-1}^{1} u^p tanh(alpha*u + beta) du
    for p = 0..max_deg with ZERO spatial quadrature points and zero overflow across extreme (alpha, beta).

    Stability improvements over the fixed degree-4 routine:
      1. Small |alpha| <= 0.35: exact Leibniz Taylor recurrence around u = 0 using
         sech^2(beta) = 4 e^{-2|beta|} / (1 + e^{-2|beta|})^2 instead of 1 - tanh(beta)^2.
      2. General |alpha| > 0.35:
         - Central slab |alpha*u + beta| <= 0.35 uses factored u = u_0 + z/alpha where
           u_0 = -beta/alpha satisfies |u_0| <= 2 whenever the slab intersects [-1, 1],
           eliminating (-beta)^p / alpha^{p+1} overflow at large (alpha, beta).
         - Outer slabs |alpha*u + beta| >= 0.35 integrate sign(z)*u^p + polylogarithm series
           Li_1..Li_{max_deg+1}(-e^{-2|z|}) directly in u in [-1, 1], avoiding beta^k cancellation.
    """
    import math as _m

    if abs(alpha) <= 0.35:
        M = max(32, 2 * max_deg + 16)
        c = [0.0] * (M + 1)
        c[0] = _m.tanh(beta)
        ab = abs(beta)
        if ab > 350.0:
            sech2 = 0.0
        else:
            em2 = _m.exp(-2.0 * ab)
            sech2 = 4.0 * em2 / ((1.0 + em2) * (1.0 + em2))
        c[1] = alpha * sech2
        for m in range(1, M):
            sq_m = sum(c[k] * c[m - k] for k in range(m + 1))
            c[m + 1] = -alpha * sq_m / (m + 1)
        out = [0.0] * (max_deg + 1)
        for p in range(max_deg + 1):
            acc = 0.0
            for m in range(M + 1):
                if (p + m) % 2 == 0:
                    acc += c[m] * (2.0 / (p + m + 1))
            out[p] = acc
        return out

    tau_z = 0.35
    u_minus = (-tau_z - beta) / alpha
    u_plus = (tau_z - beta) / alpha
    u_lo, u_hi = (u_minus, u_plus) if u_minus < u_plus else (u_plus, u_minus)

    out = [0.0] * (max_deg + 1)
    facts = [float(_m.factorial(k)) for k in range(max_deg + 2)]

    def _add_central(a: float, b: float) -> None:
        if b - a <= 1e-15:
            return
        za = alpha * a + beta
        zb = alpha * b + beta
        u0 = -beta / alpha  # |u0| <= 1 + 0.35 / 0.35 = 2.0 whenever [a, b] != empty
        # Precompute z-moments J_r = int_{za}^{zb} z^r tanh(z) dz for r = 0..max_deg
        j_mom = [0.0] * (max_deg + 1)
        za2 = za * za
        zb2 = zb * zb
        for r in range(max_deg + 1):
            s_k = 0.0
            za_pow = za ** (r + 2)
            zb_pow = zb ** (r + 2)
            for k, tk in enumerate(_TANH_MACLAURIN_26):
                deg = 2 * k + 2 + r
                s_k += tk * (zb_pow - za_pow) / deg
                za_pow *= za2
                zb_pow *= zb2
            j_mom[r] = s_k

        inv_alpha = 1.0 / alpha
        for p in range(max_deg + 1):
            acc_p = 0.0
            inv_a_r = 1.0
            for r in range(p + 1):
                binom_pr = facts[p] / (facts[r] * facts[p - r])
                u0_pow = 1.0 if (p == r) else (u0 ** (p - r))
                acc_p += binom_pr * u0_pow * inv_a_r * j_mom[r]
                inv_a_r *= inv_alpha
            out[p] += acc_p * inv_alpha

    def _outer_antideriv(u: float, sgn_z: float) -> list[float]:
        abs_z = abs(alpha * u + beta)
        li_vals = _polylog_neg_exp(2.0 * abs_z, max_s=max_deg + 1, n_terms=48)
        two_s_alpha = 2.0 * sgn_z * alpha
        res = [0.0] * (max_deg + 1)
        for p in range(max_deg + 1):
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
        for p in range(max_deg + 1):
            out[p] += fb[p] - fa[p]

    c_lo = max(-1.0, min(1.0, u_lo))
    c_hi = max(-1.0, min(1.0, u_hi))
    _add_outer(-1.0, c_lo)
    _add_central(c_lo, c_hi)
    _add_outer(c_hi, 1.0)
    return out


_LEGENDRE_BASIS_CACHE: dict[int, torch.Tensor] = {}
_RECT_GAUNT_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _legendre_polys_rational(max_deg: int):
    from fractions import Fraction

    polys: list[list[Fraction]] = [[Fraction(1)]]
    if max_deg >= 1:
        polys.append([Fraction(0), Fraction(1)])
    for m in range(1, max_deg):
        pm = polys[m]
        pm1 = polys[m - 1]
        nxt = [Fraction(0)] * (m + 2)
        for k, c in enumerate(pm):
            nxt[k + 1] += Fraction(2 * m + 1, m + 1) * c
        for k, c in enumerate(pm1):
            nxt[k] -= Fraction(m, m + 1) * c
        polys.append(nxt)
    return polys


def _build_orthonormal_legendre_basis_matrix(max_deg: int) -> torch.Tensor:
    """Matrix B of shape [max_deg + 1, max_deg + 1] mapping monomial integrals
    I_p = int_{-1}^1 u^p g(u) du to orthonormal Legendre projections
    <g, P_tilde_m>_{L^2([-1,1], du/2)} = sum_{p=0}^m B[m, p] * I_p."""
    import math as _m

    if max_deg in _LEGENDRE_BASIS_CACHE:
        return _LEGENDRE_BASIS_CACHE[max_deg]
    polys = _legendre_polys_rational(max_deg)
    mat = torch.zeros((max_deg + 1, max_deg + 1), dtype=torch.float64)
    for m in range(max_deg + 1):
        scale = 0.5 * _m.sqrt(2.0 * m + 1.0)
        for p, coeff in enumerate(polys[m]):
            mat[m, p] = scale * float(coeff)
    _LEGENDRE_BASIS_CACHE[max_deg] = mat
    return mat


def _build_rectangular_legendre_gaunt(d1: int, d2: int, d3: int) -> torch.Tensor:
    """Exact rational rectangular Gaunt tensor G[m1, m2, m3] of shape [d1+1, d2+1, d3+1]
    on L^2([-1, 1], du/2)."""
    from fractions import Fraction
    import math as _m

    key = (d1, d2, d3)
    if key in _RECT_GAUNT_CACHE:
        return _RECT_GAUNT_CACHE[key]
    polys = _legendre_polys_rational(max(d1, d2, d3))

    def _mul(pa: list[Fraction], pb: list[Fraction]) -> list[Fraction]:
        res = [Fraction(0)] * (len(pa) + len(pb) - 1)
        for i, ca in enumerate(pa):
            for j, cb in enumerate(pb):
                res[i + j] += ca * cb
        return res

    g = torch.zeros((d1 + 1, d2 + 1, d3 + 1), dtype=torch.float64)
    for m1 in range(d1 + 1):
        for m2 in range(d2 + 1):
            p12 = _mul(polys[m1], polys[m2])
            for m3 in range(d3 + 1):
                if abs(m1 - m2) > m3 or m3 > m1 + m2 or (m1 + m2 + m3) % 2 != 0:
                    continue
                p123 = _mul(p12, polys[m3])
                raw_int = sum(
                    (c / (k + 1) for k, c in enumerate(p123) if k % 2 == 0),
                    Fraction(0),
                )
                norm = _m.sqrt((2 * m1 + 1) * (2 * m2 + 1) * (2 * m3 + 1))
                g[m1, m2, m3] = float(raw_int) * norm
    _RECT_GAUNT_CACHE[key] = g
    return g


def _sorted_matmul_1d(vec: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Sign- and permutation-invariant deterministic floating-point dot product."""
    prods = vec[:, None] * mat  # [H, M]
    idx = torch.argsort(prods.abs(), dim=0, stable=True)
    return torch.gather(prods, dim=0, index=idx).sum(dim=0)


def _sorted_matmul_2d(mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
    """Sign- and permutation-invariant deterministic floating-point contraction."""
    prods = mat_a[:, :, None] * mat_b[None, :, :]  # [H2, H1, M]
    idx = torch.argsort(prods.abs(), dim=1, stable=True)
    return torch.gather(prods, dim=1, index=idx).sum(dim=1)


def extract_gauge_wiener_legendre_general(
    weights: list[torch.Tensor],
    *,
    max_deg: int = 4,
    domain_half_width: float = 2.0,
    unaliased_gaunt: bool = True,
    saturation_mode: str = "mackay",
    ortho_mode: str = "wiener_gaussian",
    sort_sums: bool = True,
    return_details: bool = False,
):
    """Generalized zero-spatial-grid Legendre spectral circuit extractor for `1-H1-H2-1` `tanh` MLPs.

    Parameters
    ----------
    max_deg : int
        Maximum orthonormal Legendre degree M (modes m = 0..M on [-domain_half_width, domain_half_width]).
    unaliased_gaunt : bool
        If True, computes (delta_U_{<=M})^2 in exact degree-2M space via G[M, M, 2M] before
        contracting with delta_U_{<=M} via G[2M, M, M], eliminating intermediate mode-truncation aliasing.
    saturation_mode : {"mackay", "none"}
        "mackay" uses s_j = sqrt(1 + (pi/2) * sigma_{j,<=M}^2); "none" uses s_j = 1 (raw Taylor).
    ortho_mode : {"wiener_gaussian", "empirical_kurtosis", "empirical_gram_schmidt", "none"}
        Controls orthogonalization of (delta^2, delta^3) against (1, delta):
          - "wiener_gaussian": H_2 = delta^2 - sigma^2, H_3 = delta^3 - 3 * sigma^2 * delta
          - "empirical_kurtosis": H_2 = delta^2 - sigma^2, H_3 = delta^3 - (mu_4 / sigma^2) * delta
            using exact Parseval fourth moment mu_4 = ||(delta_U_{<=M})^2||_{L^2}^2
          - "empirical_gram_schmidt": full L^2 Gram-Schmidt subtracting both skewness <delta^2, delta>/sigma^2
            and skewness+kurtosis projections of delta^3 onto (1, delta)
          - "none": raw powers delta^2, delta^3.
    sort_sums : bool
        If True, sorts inner neuron summands before summation so float64 features are bit-identical
        under arbitrary permutations and sign flips in (Z_2^H1 x| S_H1) x (Z_2^H2 x| S_H2).
    """
    import math as _m

    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    h1 = int(w1.numel())
    basis_mat = _build_orthonormal_legendre_basis_matrix(max_deg)
    ip_mat = torch.zeros((h1, max_deg + 1), dtype=torch.float64)
    for i in range(h1):
        ip_vals = _closed_form_tanh_monomial_integrals_general(
            domain_half_width * float(w1[i]), float(b1[i]), max_deg=max_deg
        )
        ip_mat[i] = torch.tensor(ip_vals, dtype=torch.float64)
    mu = ip_mat @ basis_mat.T  # [H1, M+1]

    u_hat = _sorted_matmul_2d(w2, mu) if sort_sums else (w2 @ mu)
    u_bar = b2 + u_hat[:, 0]
    du_hat = u_hat.clone()
    du_hat[:, 0] = 0.0

    # Truncated Bessel spectral energy sigma_{j,<=M}^2 = sum_{m=1}^M U_hat[j, m]^2
    sigma2 = du_hat[:, 1:].pow(2).sum(dim=1)
    if saturation_mode == "mackay":
        scale = (1.0 + 0.5 * _m.pi * sigma2).sqrt()
    elif saturation_mode == "none":
        scale = torch.ones_like(sigma2)
    else:
        raise ValueError(f"Unknown saturation_mode: {saturation_mode!r}")

    t_eff = torch.tanh(u_bar / scale)
    c1_eff = (1.0 - t_eff.pow(2)) / scale
    c2_eff = (-2.0 * t_eff * (1.0 - t_eff.pow(2))) / scale.pow(2)
    c3_eff = (-2.0 * (1.0 - t_eff.pow(2)) * (1.0 - 3.0 * t_eff.pow(2))) / scale.pow(3)

    if unaliased_gaunt:
        g_sq = _build_rectangular_legendre_gaunt(max_deg, max_deg, 2 * max_deg)
        g_cu = _build_rectangular_legendre_gaunt(2 * max_deg, max_deg, max_deg)
        sq_full = torch.einsum("ja,jb,abk->jk", du_hat, du_hat, g_sq)  # [H2, 2M+1]
        sq_hat = sq_full[:, : max_deg + 1]
        cu_hat = torch.einsum("jk,jb,kbm->jm", sq_full, du_hat, g_cu)  # [H2, M+1]
        # Exact Parseval fourth moment of delta_U_{<=M}: E[delta^4] = ||delta^2||_{L^2}^2 = sum_{k=0}^{2M} sq_full[j,k]^2
        mu4 = sq_full.pow(2).sum(dim=1)
        # Exact skewness third moment E[delta^3] = <delta^2, delta> = cu_hat[j, 0]
        mu3 = cu_hat[:, 0]
    else:
        g_m = _build_rectangular_legendre_gaunt(max_deg, max_deg, max_deg)
        sq_hat = torch.einsum("ja,jb,abm->jm", du_hat, du_hat, g_m)
        cu_hat = torch.einsum("ja,jb,abm->jm", sq_hat, du_hat, g_m)
        mu4 = sq_hat.pow(2).sum(dim=1)
        mu3 = cu_hat[:, 0]

    safe_sig2 = sigma2 + 1e-30
    if ortho_mode == "wiener_gaussian":
        h2_chaos = sq_hat.clone()
        h2_chaos[:, 0] -= sigma2
        h3_chaos = cu_hat - 3.0 * sigma2[:, None] * du_hat
    elif ortho_mode == "empirical_kurtosis":
        h2_chaos = sq_hat.clone()
        h2_chaos[:, 0] -= sigma2
        ratio_42 = torch.where(sigma2 > 1e-18, mu4 / safe_sig2, torch.zeros_like(sigma2))
        h3_chaos = cu_hat - ratio_42[:, None] * du_hat
    elif ortho_mode == "empirical_gram_schmidt":
        ratio_32 = torch.where(sigma2 > 1e-18, mu3 / safe_sig2, torch.zeros_like(sigma2))
        ratio_42 = torch.where(sigma2 > 1e-18, mu4 / safe_sig2, torch.zeros_like(sigma2))
        h2_chaos = sq_hat - ratio_32[:, None] * du_hat
        h2_chaos[:, 0] -= sigma2
        h3_chaos = cu_hat - ratio_42[:, None] * du_hat
        h3_chaos[:, 0] -= mu3
    elif ortho_mode == "none":
        h2_chaos = sq_hat
        h3_chaos = cu_hat
    else:
        raise ValueError(f"Unknown ortho_mode: {ortho_mode!r}")

    h2_modes = (
        c1_eff[:, None] * du_hat
        + 0.5 * c2_eff[:, None] * h2_chaos
        + (1.0 / 6.0) * c3_eff[:, None] * h3_chaos
    )
    h2_modes[:, 0] += t_eff

    f_hat = _sorted_matmul_1d(w3, h2_modes) if sort_sums else (w3 @ h2_modes)
    f_hat = f_hat.clone()
    f_hat[0] += b3

    spec_var = float(f_hat[1:].pow(2).sum()) + 1e-12
    f_shares = [float(f_hat[m].pow(2)) / spec_var for m in range(1, max_deg + 1)]
    even_share = sum(f_shares[m - 1] for m in range(2, max_deg + 1, 2))
    odd_share = sum(f_shares[m - 1] for m in range(1, max_deg + 1, 2))

    sv_list = []
    for m in range(1, min(max_deg, 3) + 1):
        op_m = (w3 * c1_eff)[:, None] * w2 * mu[:, m][None, :]
        sv_m = torch.linalg.svdvals(op_m)
        sv_list.append(float(sv_m[0]))

    feats_f64 = torch.tensor(
        [float(f_hat[m]) for m in range(max_deg + 1)]
        + [float(_m.sqrt(spec_var)), even_share, odd_share]
        + f_shares
        + sv_list,
        dtype=torch.float64,
    )
    if return_details:
        kurt_emp = torch.where(
            sigma2 > 1e-15, mu4 / (sigma2.pow(2) + 1e-30), torch.full_like(sigma2, 3.0)
        )
        return {
            "features_f64": feats_f64,
            "features": feats_f64.float(),
            "f_hat": f_hat,
            "mu": mu,
            "u_hat": u_hat,
            "u_bar": u_bar,
            "sigma2_trunc": sigma2,
            "scale": scale,
            "mu3": mu3,
            "mu4": mu4,
            "empirical_kurtosis": kurt_emp,
        }
    return feats_f64.float()


def _build_dirichlet_eta_table(max_s: int = 10) -> tuple[float, ...]:
    """Exact Euler-accelerated Dirichlet eta(s) = -Li_s(-1) = sum_{n>=1} (-1)^{n-1} / n^s
    for s = 1..max_s to full IEEE-754 float64 precision."""
    import math as _m

    etas = []
    for s in range(1, max_s + 1):
        if s == 1:
            etas.append(_m.log(2.0))
            continue
        acc = 0.0
        pow2 = 0.5
        for k in range(62):
            inner = 0.0
            binom = 1.0
            for m in range(k + 1):
                term = binom / ((m + 1) ** s)
                inner += (-term) if (m & 1) else term
                binom = binom * (k - m) / (m + 1)
            acc += pow2 * inner
            pow2 *= 0.5
        etas.append(acc)
    return tuple(etas)


_DIRICHLET_ETA_10 = _build_dirichlet_eta_table(10)


def _tanh_iterated_antiderivs(z: float, max_k: int = 6) -> list[float]:
    """Global C^infinity k-fold antiderivatives G_1(z)..G_{max_k}(z) of G_0(z) = tanh(z)
    satisfying G_k'(z) = G_{k-1}(z), G_k(0) = 0, and G_k(-z) = (-1)^{k+1} G_k(z)."""
    import math as _m

    az = abs(z)
    facts = [float(_m.factorial(j)) for j in range(max_k + 2)]
    out = [0.0] * max_k
    if az <= 0.5:
        z2 = az * az
        for k in range(1, max_k + 1):
            acc = 0.0
            zp = az ** (k + 1)
            for m, tm in enumerate(_TANH_MACLAURIN_26):
                # int_0^az ... tanh: z^{2m+1} integrated k times -> (2m+1)! / (2m+1+k)! * z^{2m+1+k}
                denom = 1.0
                base = 2 * m + 1
                for r in range(1, k + 1):
                    denom *= base + r
                acc += tm * zp / denom
                zp *= z2
            if z < 0.0 and (k % 2 == 0):
                acc = -acc
            out[k - 1] = acc
        return out

    li_vals = _polylog_neg_exp(2.0 * az, max_s=max_k, n_terms=48)
    # gamma_j = -2 * (-1/2)^j * Li_j(-1) = +2 * (-1/2)^j * eta(j) for j = 1..max_k
    gammas = [2.0 * ((-0.5) ** j) * _DIRICHLET_ETA_10[j - 1] for j in range(1, max_k + 1)]
    for k in range(1, max_k + 1):
        val = (az**k) / facts[k] + 2.0 * ((-0.5) ** k) * li_vals[k - 1]
        for j in range(1, k + 1):
            val += gammas[j - 1] * (az ** (k - j)) / facts[k - j]
        if z < 0.0 and (k % 2 == 0):
            val = -val
        out[k - 1] = val
    return out


def _closed_form_tanh_2d_monomial_integrals(
    alpha1: float, alpha2: float, beta: float, max_deg: int = 4
) -> dict[tuple[int, int], float]:
    """Exact closed-form 2D monomial integrals on [-1, 1]^2 with ZERO spatial grid points:
        I_{p1, p2}(alpha1, alpha2, beta) = int_{-1}^1 int_{-1}^1 u1^{p1} u2^{p2} tanh(alpha1*u1 + alpha2*u2 + beta) du1 du2
    for all p1 + p2 <= max_deg.
    """
    import math as _m

    tau = 0.35
    facts = [float(_m.factorial(k)) for k in range(max_deg + 4)]
    pairs = [(p1, p2) for p1 in range(max_deg + 1) for p2 in range(max_deg + 1 - p1)]

    # Branch A: Both |alpha1| <= tau and |alpha2| <= tau (|alpha1*u1 + alpha2*u2| <= 0.70 < pi/2)
    if abs(alpha1) <= tau and abs(alpha2) <= tau:
        M = 40
        c = [0.0] * (M + 1)
        c[0] = _m.tanh(beta)
        ab = abs(beta)
        em2 = 0.0 if ab > 350.0 else _m.exp(-2.0 * ab)
        c[1] = 4.0 * em2 / ((1.0 + em2) * (1.0 + em2))  # sech^2(beta)
        # Standard normalized derivatives d_m = tanh^{(m)}(beta) / m!
        for m in range(1, M):
            sq_m = sum(c[k] * c[m - k] for k in range(m + 1))
            c[m + 1] = -sq_m / (m + 1)
        binoms = [[float(_m.comb(m, r)) for r in range(m + 1)] for m in range(M + 1)]
        a1_pows = [1.0]
        a2_pows = [1.0]
        for _ in range(M):
            a1_pows.append(a1_pows[-1] * alpha1)
            a2_pows.append(a2_pows[-1] * alpha2)

        res: dict[tuple[int, int], float] = {}
        for p1, p2 in pairs:
            acc = 0.0
            for m in range(M + 1):
                if c[m] == 0.0:
                    continue
                inner = 0.0
                for r in range(m + 1):
                    d1 = p1 + r
                    d2 = p2 + (m - r)
                    if (d1 & 1) or (d2 & 1):
                        continue
                    inner += (
                        binoms[m][r]
                        * a1_pows[r]
                        * a2_pows[m - r]
                        * (2.0 / (d1 + 1))
                        * (2.0 / (d2 + 1))
                    )
                acc += c[m] * inner
            res[(p1, p2)] = acc
        return res

    # Symmetry swap if |alpha2| <= tau < |alpha1|: reduce to |alpha1| <= tau < |alpha2|
    if abs(alpha2) <= tau < abs(alpha1):
        swapped = _closed_form_tanh_2d_monomial_integrals(alpha2, alpha1, beta, max_deg=max_deg)
        return {(p1, p2): swapped[(p2, p1)] for (p1, p2) in pairs}

    # Branch B: |alpha1| <= tau < |alpha2| — exact IBP in u2 at u2 in {-1, +1}, Taylor in alpha1*u1!
    if abs(alpha1) <= tau < abs(alpha2):
        # Need int_{-1}^1 u1^{p1} G_s((beta + sigma2*alpha2) + alpha1*u1) du1 for s = 1..max_deg+1
        M = 34
        max_s = max_deg + 1

        def _edge_u1_moments(beta_edge: float) -> list[list[float]]:
            # Returns E[s][p1] = int_{-1}^1 u1^{p1} G_s(beta_edge + alpha1*u1) du1 for s = 1..max_s
            g_at_b = _tanh_iterated_antiderivs(beta_edge, max_k=max_s)
            # Normalized derivatives d_r = tanh^{(r)}(beta_edge) / r! for r = 0..M
            d = [0.0] * (M + 1)
            d[0] = _m.tanh(beta_edge)
            ab = abs(beta_edge)
            em2 = 0.0 if ab > 350.0 else _m.exp(-2.0 * ab)
            d[1] = 4.0 * em2 / ((1.0 + em2) * (1.0 + em2))
            for r in range(1, M):
                sq_r = sum(d[k] * d[r - k] for k in range(r + 1))
                d[r + 1] = -sq_r / (r + 1)

            table = [[0.0] * (max_deg + 1) for _ in range(max_s + 1)]
            for s in range(1, max_s + 1):
                # Taylor of G_s(beta_edge + alpha1*u1) = sum_{m=0}^{s-1} G_{s-m}(b) alpha1^m/m! u1^m
                #   + sum_{r=0}^M d_r * r! / (s + r)! * alpha1^{s+r} u1^{s+r}
                t_coeffs = [0.0] * (s + M + 1)
                a1_pw = 1.0
                for m in range(s):
                    t_coeffs[m] = g_at_b[s - 1 - m] * a1_pw / facts[m] if m <= max_deg + 2 else (
                        g_at_b[s - 1 - m] * a1_pw / _m.factorial(m)
                    )
                    a1_pw *= alpha1
                # Now a1_pw == alpha1^s
                for r in range(M + 1):
                    denom = 1.0
                    for q in range(1, s + 1):
                        denom *= r + q
                    t_coeffs[s + r] = d[r] * a1_pw / denom
                    a1_pw *= alpha1
                for p1 in range(max_deg + 1):
                    acc = 0.0
                    for deg_u, tc in enumerate(t_coeffs):
                        if (p1 + deg_u) % 2 == 0:
                            acc += tc * (2.0 / (p1 + deg_u + 1))
                    table[s][p1] = acc
            return table

        e_plus = _edge_u1_moments(beta + alpha2)
        e_minus = _edge_u1_moments(beta - alpha2)
        res = {}
        for p1, p2 in pairs:
            acc = 0.0
            for j2 in range(p2 + 1):
                s = j2 + 1
                sgn_j = -1.0 if (j2 & 1) else 1.0
                coeff = sgn_j * facts[p2] / (facts[p2 - j2] * (alpha2 ** (j2 + 1)))
                u2_minus_pow = -1.0 if ((p2 - j2) & 1) else 1.0
                acc += coeff * (e_plus[s][p1] - u2_minus_pow * e_minus[s][p1])
            res[(p1, p2)] = acc
        return res

    # Branch C: Both |alpha1| > tau and |alpha2| > tau!
    # C1: Saturated single-sign square |beta| > |alpha1| + |alpha2| + 0.5 -> pure 4-corner polylogarithms (zero beta^k cancellation!)
    if abs(beta) > abs(alpha1) + abs(alpha2) + 0.5:
        s_sign = 1.0 if beta >= 0.0 else -1.0
        max_k = max_deg + 2
        li_corners: dict[tuple[int, int], list[float]] = {}
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                az_c = abs(s1 * alpha1 + s2 * alpha2 + beta)
                li_corners[(s1, s2)] = _polylog_neg_exp(2.0 * az_c, max_s=max_k, n_terms=48)
        res = {}
        for p1, p2 in pairs:
            m1 = (2.0 / (p1 + 1)) if (p1 % 2 == 0) else 0.0
            m2 = (2.0 / (p2 + 1)) if (p2 % 2 == 0) else 0.0
            acc = s_sign * m1 * m2
            corr = 0.0
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    li_c = li_corners[(s1, s2)]
                    c_sum = 0.0
                    for j1 in range(p1 + 1):
                        d1 = (2.0 * s_sign * alpha1) ** (j1 + 1)
                        w1_j = facts[p1] * (s1 ** (p1 - j1)) / (facts[p1 - j1] * d1)
                        for j2 in range(p2 + 1):
                            d2 = (2.0 * s_sign * alpha2) ** (j2 + 1)
                            w2_j = facts[p2] * (s2 ** (p2 - j2)) / (facts[p2 - j2] * d2)
                            c_sum += w1_j * w2_j * li_c[j1 + j2 + 1]
                    corr += (s1 * s2) * c_sum
            res[(p1, p2)] = acc + 2.0 * s_sign * corr
        return res

    # C2: Bounded |beta| <= |alpha1| + |alpha2| + 0.5 -> exact 4-corner iterated antiderivatives G_{2..max_deg+2}!
    max_k = max_deg + 2
    g_corners: dict[tuple[int, int], list[float]] = {}
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            g_corners[(s1, s2)] = _tanh_iterated_antiderivs(
                s1 * alpha1 + s2 * alpha2 + beta, max_k=max_k
            )
    res = {}
    for p1, p2 in pairs:
        acc = 0.0
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                g_c = g_corners[(s1, s2)]
                c_sum = 0.0
                for j1 in range(p1 + 1):
                    sgn1 = -1.0 if (j1 & 1) else 1.0
                    w1_j = sgn1 * facts[p1] * (s1 ** (p1 - j1)) / (
                        facts[p1 - j1] * (alpha1 ** (j1 + 1))
                    )
                    for j2 in range(p2 + 1):
                        sgn2 = -1.0 if (j2 & 1) else 1.0
                        w2_j = sgn2 * facts[p2] * (s2 ** (p2 - j2)) / (
                            facts[p2 - j2] * (alpha2 ** (j2 + 1))
                        )
                        c_sum += w1_j * w2_j * g_c[j1 + j2 + 1]
                acc += (s1 * s2) * c_sum
        res[(p1, p2)] = acc
    return res


_2D_BASIS_MODES_DEG4: list[tuple[int, int]] = [
    (m1, m2) for deg in range(5) for m1 in range(deg, -1, -1) for m2 in (deg - m1,)
]


def _build_2d_legendre_gaunt_deg4() -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D tensor-product orthonormal Legendre Gaunt tensors for total degree <= 4
    (15 modes on L^2([-1, 1]^2, du1 du2 / 4)), using intermediate total degree <= 8 (45 modes)
    for unaliased cubic contraction!"""
    modes_4 = _2D_BASIS_MODES_DEG4
    modes_8 = [(m1, m2) for deg in range(9) for m1 in range(deg, -1, -1) for m2 in (deg - m1,)]
    g1d_448 = _build_rectangular_legendre_gaunt(4, 4, 8)
    g1d_844 = _build_rectangular_legendre_gaunt(8, 4, 4)

    n4 = len(modes_4)  # 15
    n8 = len(modes_8)  # 45
    g2_sq = torch.zeros((n4, n4, n8), dtype=torch.float64)
    for a, (a1, a2) in enumerate(modes_4):
        for b, (b1, b2) in enumerate(modes_4):
            for k, (k1, k2) in enumerate(modes_8):
                v = float(g1d_448[a1, b1, k1] * g1d_448[a2, b2, k2])
                if v != 0.0:
                    g2_sq[a, b, k] = v

    g2_cu = torch.zeros((n8, n4, n4), dtype=torch.float64)
    for k, (k1, k2) in enumerate(modes_8):
        for b, (b1, b2) in enumerate(modes_4):
            for m, (m1, m2) in enumerate(modes_4):
                v = float(g1d_844[k1, b1, m1] * g1d_844[k2, b2, m2])
                if v != 0.0:
                    g2_cu[k, b, m] = v
    return g2_sq, g2_cu


_GAUNT_2D_CACHE: tuple[torch.Tensor, torch.Tensor] | None = None


def extract_gauge_2d_wiener_legendre_spec(
    weights: list[torch.Tensor],
    *,
    domain_half_width: float = 1.0,
    return_details: bool = False,
):
    """Zero-spatial-grid 2D polylogarithmic Wiener-Hermite Legendre circuit invariants
    for `2 -> H1 -> H2 -> 1` `tanh` MLPs on [-L, L]^2!

    Evaluates all 15 2D orthonormal Legendre modes (m1 + m2 <= 4) of each Layer-1 ridge
    neuron analytically via iterated polylogarithms Li_1..Li_6 at the 4 square corners
    (ZERO 2D grid points), contracts through Layer 2 via unaliased 2D Gaunt tensors
    (intermediate degree <= 8, 45 modes), and emits hyperoctahedrally invariant features.
    """
    global _GAUNT_2D_CACHE
    import math as _m

    if _GAUNT_2D_CACHE is None:
        _GAUNT_2D_CACHE = _build_2d_legendre_gaunt_deg4()
    g2_sq, g2_cu = _GAUNT_2D_CACHE

    w1 = weights[0].double()  # [H1, 2]
    b1 = weights[1].double()  # [H1]
    w2 = weights[2].double()  # [H2, H1]
    b2 = weights[3].double()  # [H2]
    w3 = weights[4][0, :].double()  # [H2]
    b3 = weights[5][0].double()

    h1 = int(w1.shape[0])
    modes_4 = _2D_BASIS_MODES_DEG4
    n4 = len(modes_4)  # 15
    bmat_1d = _build_orthonormal_legendre_basis_matrix(4)  # [5, 5] (includes 1/2 per 1D axis -> 1/4 in 2D!)

    mu = torch.zeros((h1, n4), dtype=torch.float64)
    for i in range(h1):
        moms = _closed_form_tanh_2d_monomial_integrals(
            domain_half_width * float(w1[i, 0]),
            domain_half_width * float(w1[i, 1]),
            float(b1[i]),
            max_deg=4,
        )
        for idx_m, (m1, m2) in enumerate(modes_4):
            acc = 0.0
            for p1 in range(m1 + 1):
                c1 = float(bmat_1d[m1, p1])
                if c1 == 0.0:
                    continue
                for p2 in range(m2 + 1):
                    c2 = float(bmat_1d[m2, p2])
                    if c2 != 0.0:
                        acc += c1 * c2 * moms[(p1, p2)]
            mu[i, idx_m] = acc

    u_hat = _sorted_matmul_2d(w2, mu)  # [H2, 15]
    u_bar = b2 + u_hat[:, 0]
    du_hat = u_hat.clone()
    du_hat[:, 0] = 0.0

    sigma2 = du_hat[:, 1:].pow(2).sum(dim=1)
    scale = (1.0 + 0.5 * _m.pi * sigma2).sqrt()
    t_eff = torch.tanh(u_bar / scale)
    c1_eff = (1.0 - t_eff.pow(2)) / scale
    c2_eff = (-2.0 * t_eff * (1.0 - t_eff.pow(2))) / scale.pow(2)
    c3_eff = (-2.0 * (1.0 - t_eff.pow(2)) * (1.0 - 3.0 * t_eff.pow(2))) / scale.pow(3)

    sq_full = torch.einsum("ja,jb,abk->jk", du_hat, du_hat, g2_sq)  # [H2, 45]
    sq_hat = sq_full[:, :n4]
    cu_hat = torch.einsum("jk,jb,kbm->jm", sq_full, du_hat, g2_cu)  # [H2, 15]

    h2_chaos = sq_hat.clone()
    h2_chaos[:, 0] -= sigma2
    h3_chaos = cu_hat - 3.0 * sigma2[:, None] * du_hat

    h2_modes = (
        c1_eff[:, None] * du_hat
        + 0.5 * c2_eff[:, None] * h2_chaos
        + (1.0 / 6.0) * c3_eff[:, None] * h3_chaos
    )
    h2_modes[:, 0] += t_eff

    f_hat = _sorted_matmul_1d(w3, h2_modes)
    f_hat = f_hat.clone()
    f_hat[0] += b3

    spec_var = float(f_hat[1:].pow(2).sum()) + 1e-12
    f_shares = [float(f_hat[k].pow(2)) / spec_var for k in range(1, n4)]
    # Group 2D degree shells d = 1, 2, 3, 4 + pure-axis vs mixed interaction energy!
    deg_shells = [0.0, 0.0, 0.0, 0.0]
    axis_energy = 0.0
    interaction_energy = 0.0
    for k in range(1, n4):
        m1, m2 = modes_4[k]
        sh = f_shares[k - 1]
        deg_shells[m1 + m2 - 1] += sh
        if m1 == 0 or m2 == 0:
            axis_energy += sh
        else:
            interaction_energy += sh

    # Top singular values of coupled operators on key 2D modes: (1,0), (0,1), (1,1), (2,0)-(0,2)
    idx_10 = modes_4.index((1, 0))
    idx_01 = modes_4.index((0, 1))
    idx_11 = modes_4.index((1, 1))
    sv_10 = float(torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, idx_10][None, :])[0])
    sv_01 = float(torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, idx_01][None, :])[0])
    sv_11 = float(torch.linalg.svdvals((w3 * c1_eff)[:, None] * w2 * mu[:, idx_11][None, :])[0])

    feats_f64 = torch.tensor(
        [float(f_hat[k]) for k in range(n4)]
        + [float(_m.sqrt(spec_var)), axis_energy, interaction_energy]
        + deg_shells
        + f_shares
        + [sv_10, sv_01, sv_11],
        dtype=torch.float64,
    )
    if return_details:
        return {
            "features_f64": feats_f64,
            "features": feats_f64.float(),
            "f_hat": f_hat,
            "modes": modes_4,
            "mu": mu,
            "sigma2_trunc": sigma2,
        }
    return feats_f64.float()


