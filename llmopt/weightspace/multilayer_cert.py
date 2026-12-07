"""Certified multilayer epsilon-approximate reduction (Affine/Zonotope, Coupled
Mean-Value Taylor-Zonotope, and Lean 4 pathwise certificates) plus Functional
Information Geometry (`G(theta) = E[J_theta(x)^T J_theta(x)]`) for `llmopt`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.reduction import _rat_lean


@dataclass(frozen=True)
class MultilayerTanhMLP:
    """Exact rational / float64 multilayer `d_in`-input scalar-output `tanh` MLP:
    `h^(1) = tanh(W_1 x + b_1)`, ..., `h^(K) = tanh(W_K h^(K-1) + b_K)`,
    `y = W_{K+1} h^(K) + b_{K+1}`.
    Shapes:
      - `weights[0]`: `(H_1, d_in)` (`d_in >= 1`, e.g. `1` for 1D or `2` for 2D)
      - `weights[l]`: `(H_{l+1}, H_l)` for `1 <= l < K`
      - `weights[K]`: `(1, H_K)`
      - `biases[l]`: `(H_{l+1},)` for `0 <= l < K`, and `(1,)` for `l == K`.
    """

    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]

    @classmethod
    def from_torch_list(cls, ws: list[Any]) -> MultilayerTanhMLP:
        assert len(ws) >= 4 and len(ws) % 2 == 0
        w_tup = tuple(w.detach().cpu().double().numpy().copy() for w in ws[0::2])
        b_tup = tuple(b.detach().cpu().double().numpy().reshape(-1).copy() for b in ws[1::2])
        return cls(weights=w_tup, biases=b_tup)

    @property
    def input_dim(self) -> int:
        return int(self.weights[0].shape[1])

    @property
    def num_hidden_layers(self) -> int:
        return len(self.weights) - 1

    @property
    def num_params(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def eval_np(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        d_in = self.input_dim
        if d_in == 1:
            h = x_arr.reshape(1, -1)  # [1, N]
            out_shape = x_arr.shape
        else:
            assert x_arr.shape[-1] == d_in, f"Expected trailing dim {d_in}, got {x_arr.shape}"
            out_shape = x_arr.shape[:-1]
            h = x_arr.reshape(-1, d_in).T  # [d_in, N]
        k_layers = self.num_hidden_layers
        for ell in range(k_layers):
            w = np.asarray(self.weights[ell], dtype=np.float64)
            b = np.asarray(self.biases[ell], dtype=np.float64)[:, None]
            h = np.tanh(w @ h + b)
        w_out = np.asarray(self.weights[k_layers], dtype=np.float64)
        b_out = np.asarray(self.biases[k_layers], dtype=np.float64)[:, None]
        return (w_out @ h + b_out).reshape(out_shape)


def reduce_multilayer_tanh_mlp(
    net: MultilayerTanhMLP,
    domain_half_width: float = 2.0,
    cluster_tol: float = 0.12,
    prune_tol: float = 0.01,
) -> tuple[MultilayerTanhMLP, dict[str, Any]]:
    """Cluster nearby hidden units in each hidden layer `ell = 0 .. K-1` and absorb
    output weights into `weights[ell + 1]` columns (`sum_{i in cluster} W_{ell+1}[:, i]`).
    Returns `(reduced_net, reduction_info)`."""
    w_list = [np.array(w, dtype=np.float64, copy=True) for w in net.weights]
    b_list = [np.array(b, dtype=np.float64, copy=True) for b in net.biases]
    k_layers = net.num_hidden_layers
    layer_reports: list[dict[str, Any]] = []

    for ell in range(k_layers):
        w_cur = w_list[ell]  # [H_ell, d_in]
        b_cur = b_list[ell]  # [H_ell]
        w_nxt = w_list[ell + 1]  # [H_next, H_ell]
        h_orig = w_cur.shape[0]
        in_bound = float(domain_half_width) if ell == 0 else 1.0

        # Canonicalize neuron signs so first nonzero entry of `(w_cur[i], b_cur[i])` is >= 0:
        for i in range(h_orig):
            row = np.concatenate([w_cur[i], [b_cur[i]]])
            nz = np.flatnonzero(np.abs(row) > 1e-14)
            if nz.size > 0 and row[nz[0]] < 0.0:
                w_cur[i] = -w_cur[i]
                b_cur[i] = -b_cur[i]
                w_nxt[:, i] = -w_nxt[:, i]

        # Prune negligible columns (`max_r |w_nxt[r, i]| <= prune_tol`):
        col_imp = np.sum(np.abs(w_nxt), axis=0)
        keep_idx = [i for i in range(h_orig) if col_imp[i] > prune_tol]
        if not keep_idx:
            keep_idx = [int(np.argmax(col_imp))]

        # Greedy L1-ray clustering among kept units:
        used = [False] * len(keep_idx)
        new_w_rows: list[np.ndarray] = []
        new_b_vals: list[float] = []
        new_nxt_cols: list[np.ndarray] = []

        for a_pos, idx_a in enumerate(keep_idx):
            if used[a_pos]:
                continue
            cluster = [idx_a]
            used[a_pos] = True
            for b_pos in range(a_pos + 1, len(keep_idx)):
                if used[b_pos]:
                    continue
                idx_b = keep_idx[b_pos]
                ray_dist = float(np.sum(np.abs(w_cur[idx_a] - w_cur[idx_b])) * in_bound + abs(b_cur[idx_a] - b_cur[idx_b]))
                if ray_dist <= cluster_tol:
                    cluster.append(idx_b)
                    used[b_pos] = True

            weights_imp = np.array([max(float(col_imp[i]), 1e-12) for i in cluster], dtype=np.float64)
            weights_imp /= np.sum(weights_imp)
            w_rep = np.sum(w_cur[cluster] * weights_imp[:, None], axis=0)
            b_rep = float(np.sum(b_cur[cluster] * weights_imp))
            col_sum = np.sum(w_nxt[:, cluster], axis=1)
            new_w_rows.append(w_rep)
            new_b_vals.append(b_rep)
            new_nxt_cols.append(col_sum)

        w_list[ell] = np.stack(new_w_rows, axis=0)
        b_list[ell] = np.array(new_b_vals, dtype=np.float64)
        w_list[ell + 1] = np.stack(new_nxt_cols, axis=1)
        layer_reports.append({"layer": ell + 1, "orig_units": h_orig, "reduced_units": len(new_b_vals)})

    red_net = MultilayerTanhMLP(weights=tuple(w_list), biases=tuple(b_list))
    return red_net, {
        "orig_params": net.num_params,
        "reduced_params": red_net.num_params,
        "param_reduction_pct": 100.0 * (1.0 - red_net.num_params / max(1, net.num_params)),
        "layers": layer_reports,
    }


def _iv_tanh(z_iv: Any) -> Any:
    """Exact single-occurrence monotone interval `tanh(z)` with zero interval
    dependency inflation and zero overflow for large `|z|`."""
    one = mpmath.iv.mpf(1)
    two = mpmath.iv.mpf(2)
    # Branch on sign of lower/upper endpoint to avoid exp(2*z) overflow for z >> 1:
    za = mpmath.mpf(z_iv.a)
    zb = mpmath.mpf(z_iv.b)
    if za >= 0:
        return two / (mpmath.iv.exp(-two * z_iv) + one) - one
    if zb <= 0:
        return one - two / (mpmath.iv.exp(two * z_iv) + one)
    lo_iv = one - two / (mpmath.iv.exp(two * mpmath.iv.mpf([za, za])) + one)
    hi_iv = two / (mpmath.iv.exp(-two * mpmath.iv.mpf([zb, zb])) + one) - one
    return mpmath.iv.mpf([lo_iv.a, hi_iv.b])


def _exact_val_to_iv(val: float | int | Fraction) -> Any:
    """Convert an exact IEEE-754 binary float, int, or Fraction to an outward-rounded
    `mpmath.iv.mpf` enclosure of its exact mathematical value (zero decimal `repr` error)."""
    q = val if isinstance(val, Fraction) else Fraction(val)
    if q.denominator == 1:
        return mpmath.iv.mpf(q.numerator)
    return mpmath.iv.mpf(q.numerator) / mpmath.iv.mpf(q.denominator)


def _iv_upper_f64(iv_val: Any) -> float:
    """Directed outward conversion of `iv_val.b` to an IEEE-754 `float64` `u`
    guaranteed to satisfy `Fraction(u) >= iv_val.b` with zero heuristic constants."""
    hi = mpmath.mpf(iv_val.b)
    u = float(hi)
    if math.isnan(u) or math.isinf(u):
        return math.inf
    qu = Fraction(u)
    while mpmath.mpf(qu.numerator) < hi * mpmath.mpf(qu.denominator):
        u = math.nextafter(u, math.inf)
        if math.isinf(u):
            return math.inf
        qu = Fraction(u)
    return u


def _iv_lower_f64(iv_val: Any) -> float:
    """Directed downward conversion of `iv_val.a` to an IEEE-754 `float64` `l`
    guaranteed to satisfy `Fraction(l) <= iv_val.a` with zero heuristic constants."""
    lo = mpmath.mpf(iv_val.a)
    l_f = float(lo)
    if math.isnan(l_f):
        return -math.inf
    if math.isinf(l_f):
        return l_f
    ql = Fraction(l_f)
    while mpmath.mpf(ql.numerator) > lo * mpmath.mpf(ql.denominator):
        l_f = math.nextafter(l_f, -math.inf)
        if math.isinf(l_f):
            return -math.inf
        ql = Fraction(l_f)
    return l_f


def _affine_tanh_iv(
    centers_iv: list[Any],
    coeffs_iv: list[list[Any]],
    rems_iv: list[Any],
) -> tuple[list[Any], list[list[Any]], list[Any]]:
    """Rigorous outward-rounded `mpmath.iv` affine-zonotope propagation through `tanh`.
    For each neuron `i`, `z_i(eps) in centers_iv[i] + sum_p coeffs_iv[i][p]*eps_p + [-rems_iv[i].b, +rems_iv[i].b]`.
    Encloses `tanh(z) - alpha*z` on `[a, b]` using exact endpoint intervals `I_a, I_b` and
    outward interval enclosures `+-Z_crit` of the unique stationary points `sech^2(z*) = alpha`
    (`tanh(z*) = +-sqrt(1 - alpha)`), with ZERO uncertified `float64` operations and ZERO
    heuristic `1e-13`/`1e-15` constants.
    """
    one = mpmath.iv.mpf(1)
    half = mpmath.iv.mpf(1) / mpmath.iv.mpf(2)
    sym_unit = mpmath.iv.mpf([-1, 1])
    n_units = len(centers_iv)
    n_noise = len(coeffs_iv[0]) if n_units > 0 else 0

    out_c: list[Any] = []
    out_g: list[list[Any]] = []
    out_r: list[Any] = []

    for i in range(n_units):
        c_iv = centers_iv[i]
        g_row = coeffs_iv[i]
        r_iv = mpmath.iv.mpf([0, rems_iv[i].b])

        span_iv = r_iv
        for p in range(n_noise):
            span_iv = span_iv + abs(g_row[p])
        z_range = c_iv + sym_unit * span_iv
        a_mpf = mpmath.mpf(z_range.a)
        b_mpf = mpmath.mpf(z_range.b)
        ia_iv = mpmath.iv.mpf([a_mpf, a_mpf])
        ib_iv = mpmath.iv.mpf([b_mpf, b_mpf])
        iab_iv = mpmath.iv.mpf([a_mpf, b_mpf])

        ta_iv = _iv_tanh(ia_iv)
        tb_iv = _iv_tanh(ib_iv)
        width_mpf = b_mpf - a_mpf

        if width_mpf <= mpmath.mpf("1e-24"):
            # Rigorous Mean-Value enclosure on degenerate/ultra-narrow interval:
            t_ab = _iv_tanh(iab_iv)
            s_raw = one - t_ab * t_ab
            s_lo = max(mpmath.mpf(0), mpmath.mpf(s_raw.a))
            s_hi = min(mpmath.mpf(1), mpmath.mpf(s_raw.b))
            sech2_ab = mpmath.iv.mpf([s_lo, s_hi])
            alpha_mid = (s_lo + s_hi) / 2
            alpha_iv = mpmath.iv.mpf([alpha_mid, alpha_mid])
            # On `[a, b]`, `(tanh(z) - alpha*z)` has derivative `(sech^2(xi) - alpha) in (sech2_ab - alpha_iv)`:
            dev_iv = (ta_iv - alpha_iv * ia_iv) + (sech2_ab - alpha_iv) * (iab_iv - ia_iv)
        else:
            slope_iv = (tb_iv - ta_iv) / (ib_iv - ia_iv)
            alpha_mid = (mpmath.mpf(slope_iv.a) + mpmath.mpf(slope_iv.b)) / 2
            if alpha_mid < 0:
                alpha_mid = mpmath.mpf(0)
            elif alpha_mid > 1:
                alpha_mid = mpmath.mpf(1)
            alpha_iv = mpmath.iv.mpf([alpha_mid, alpha_mid])

            # Enclose min and max of `g(z) = tanh(z) - alpha*z` over `[a, b]`:
            # By smoothness and strict concavity/convexity on `[0, inf)` and `(-inf, 0]`,
            # extrema occur ONLY at `{a, b}` or at `z* = +-arctanh(sqrt(1 - alpha))` if in `[a, b]`.
            ga_iv = ta_iv - alpha_iv * ia_iv
            gb_iv = tb_iv - alpha_iv * ib_iv
            g_lo = min(mpmath.mpf(ga_iv.a), mpmath.mpf(gb_iv.a))
            g_hi = max(mpmath.mpf(ga_iv.b), mpmath.mpf(gb_iv.b))

            if mpmath.mpf(0) < alpha_mid < mpmath.mpf(1):
                u_iv = mpmath.iv.sqrt(one - alpha_iv)
                # `arctanh(u) = 0.5 * log((1 + u) / (1 - u))` for `u in (0, 1)`:
                z_crit_pos = half * mpmath.iv.log((one + u_iv) / (one - u_iv))
                for z_cand in (z_crit_pos, -z_crit_pos):
                    # Include stationary-point enclosure whenever its interval intersects `[a, b]`:
                    if mpmath.mpf(z_cand.b) >= a_mpf and mpmath.mpf(z_cand.a) <= b_mpf:
                        zc_clamped = mpmath.iv.mpf(
                            [max(a_mpf, mpmath.mpf(z_cand.a)), min(b_mpf, mpmath.mpf(z_cand.b))]
                        )
                        gc_iv = _iv_tanh(zc_clamped) - alpha_iv * zc_clamped
                        g_lo = min(g_lo, mpmath.mpf(gc_iv.a))
                        g_hi = max(g_hi, mpmath.mpf(gc_iv.b))
            elif alpha_mid == mpmath.mpf(1):
                # Stationary point is z* = 0 (`sech^2(0) == 1`):
                if a_mpf <= 0 <= b_mpf:
                    g_lo = min(g_lo, mpmath.mpf(0))
                    g_hi = max(g_hi, mpmath.mpf(0))
            dev_iv = mpmath.iv.mpf([g_lo, g_hi])

        shift_mid = (mpmath.mpf(dev_iv.a) + mpmath.mpf(dev_iv.b)) / 2
        shift_iv = mpmath.iv.mpf([shift_mid, shift_mid])
        err_iv = abs(dev_iv - shift_iv)
        rad_err = mpmath.iv.mpf([0, err_iv.b])

        c_out = alpha_iv * c_iv + shift_iv
        g_out = [alpha_iv * g_row[p] for p in range(n_noise)]
        r_out_hi = (alpha_iv * r_iv + rad_err).b
        out_c.append(c_out)
        out_g.append(g_out)
        out_r.append(mpmath.iv.mpf([0, r_out_hi]))

    return out_c, out_g, out_r


def _net_to_iv_params(net: MultilayerTanhMLP) -> tuple[list[list[list[Any]]], list[list[Any]]]:
    """Pre-convert all stored binary float weights/biases of `net` to exact `mpmath.iv`."""
    w_iv_layers: list[list[list[Any]]] = []
    b_iv_layers: list[list[Any]] = []
    for w, b in zip(net.weights, net.biases):
        w_rows = [[_exact_val_to_iv(float(w[r, c])) for c in range(w.shape[1])] for r in range(w.shape[0])]
        b_rows = [_exact_val_to_iv(float(b[r])) for r in range(b.shape[0])]
        w_iv_layers.append(w_rows)
        b_iv_layers.append(b_rows)
    return w_iv_layers, b_iv_layers


def _eval_net_affine_iv_preconv(
    w_iv_layers: list[list[list[Any]]],
    b_iv_layers: list[list[Any]],
    box_bounds_q: list[tuple[Fraction, Fraction]],
) -> tuple[Any, list[Any], Any]:
    """Propagate an exact dyadic/rational input box `[a_1, b_1] x ... x [a_d, b_d]`
    through `net` using 100% outward-rounded `mpmath.iv` affine zonotope arithmetic."""
    d_in = len(box_bounds_q)
    zero_iv = mpmath.iv.mpf(0)
    c_vec: list[Any] = []
    g_mat: list[list[Any]] = []
    r_vec: list[Any] = [zero_iv for _ in range(d_in)]
    for p, (aq, bq) in enumerate(box_bounds_q):
        mq = (aq + bq) / 2
        rq = (bq - aq) / 2
        c_vec.append(_exact_val_to_iv(mq))
        row_g = [zero_iv for _ in range(d_in)]
        row_g[p] = _exact_val_to_iv(rq)
        g_mat.append(row_g)

    k_hidden = len(w_iv_layers) - 1
    for ell in range(k_hidden):
        w_l = w_iv_layers[ell]
        b_l = b_iv_layers[ell]
        h_out = len(b_l)
        h_in = len(c_vec)
        zc: list[Any] = []
        zg: list[list[Any]] = []
        zr: list[Any] = []
        for r_idx in range(h_out):
            acc_c = b_l[r_idx]
            acc_g = [zero_iv for _ in range(d_in)]
            acc_r = zero_iv
            w_row = w_l[r_idx]
            for c_idx in range(h_in):
                wij = w_row[c_idx]
                acc_c = acc_c + wij * c_vec[c_idx]
                for p in range(d_in):
                    acc_g[p] = acc_g[p] + wij * g_mat[c_idx][p]
                acc_r = acc_r + abs(wij) * r_vec[c_idx]
            zc.append(acc_c)
            zg.append(acc_g)
            zr.append(mpmath.iv.mpf([0, acc_r.b]))
        c_vec, g_mat, r_vec = _affine_tanh_iv(zc, zg, zr)

    w_out = w_iv_layers[k_hidden][0]
    b_out = b_iv_layers[k_hidden][0]
    yc = b_out
    yg = [zero_iv for _ in range(d_in)]
    yr = zero_iv
    for c_idx in range(len(c_vec)):
        wj = w_out[c_idx]
        yc = yc + wj * c_vec[c_idx]
        for p in range(d_in):
            yg[p] = yg[p] + wj * g_mat[c_idx][p]
        yr = yr + abs(wj) * r_vec[c_idx]
    return yc, yg, mpmath.iv.mpf([0, yr.b])


def _eval_net_val_and_grad_iv_preconv(
    w_iv_layers: list[list[list[Any]]],
    b_iv_layers: list[list[Any]],
    x_ivs: list[Any],
) -> tuple[Any, list[Any]]:
    """Evaluate `(f(X), grad f(X))` in outward-rounded `mpmath.iv` for `d_in >= 1`."""
    d_in = len(x_ivs)
    zero_iv = mpmath.iv.mpf(0)
    one_iv = mpmath.iv.mpf(1)
    h = list(x_ivs)
    dh = [[one_iv if p == c else zero_iv for p in range(d_in)] for c in range(d_in)]
    k_hidden = len(w_iv_layers) - 1
    for ell in range(k_hidden):
        w_l = w_iv_layers[ell]
        b_l = b_iv_layers[ell]
        h_next: list[Any] = []
        dh_next: list[list[Any]] = []
        for r_idx in range(len(b_l)):
            zr = b_l[r_idx]
            dzr = [zero_iv for _ in range(d_in)]
            w_row = w_l[r_idx]
            for c_idx in range(len(h)):
                wij = w_row[c_idx]
                zr = zr + wij * h[c_idx]
                for p in range(d_in):
                    dzr[p] = dzr[p] + wij * dh[c_idx][p]
            tr = _iv_tanh(zr)
            s_raw = one_iv - tr * tr
            sech2_r = mpmath.iv.mpf(
                [max(mpmath.mpf(0), mpmath.mpf(s_raw.a)), min(mpmath.mpf(1), mpmath.mpf(s_raw.b))]
            )
            h_next.append(tr)
            dh_next.append([sech2_r * dzr[p] for p in range(d_in)])
        h = h_next
        dh = dh_next
    w_out = w_iv_layers[k_hidden][0]
    b_out = b_iv_layers[k_hidden][0]
    y_val = b_out
    dy_val = [zero_iv for _ in range(d_in)]
    for c_idx in range(len(h)):
        wj = w_out[c_idx]
        y_val = y_val + wj * h[c_idx]
        for p in range(d_in):
            dy_val[p] = dy_val[p] + wj * dh[c_idx][p]
    return y_val, dy_val


def _iv_tanh_range_and_slope(lo: float, hi: float) -> tuple[float, float, float, float]:
    """Legacy Phase-B float64 helper retained SOLELY for `include_legacy_f64_comparison=True`
    audit comparisons (`§2H`)."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 40
    try:
        z_iv = mpmath.iv.mpf([repr(float(lo)), repr(float(hi))])
        t_iv = _iv_tanh(z_iv)
        s_iv = mpmath.iv.mpf("1") - t_iv * t_iv
        t_lo = max(-1.0, float(mpmath.mpf(t_iv.a)) - 1e-15)
        t_hi = min(1.0, float(mpmath.mpf(t_iv.b)) + 1e-15)
        s_lo = max(0.0, float(mpmath.mpf(s_iv.a)) - 1e-15)
        s_hi = min(1.0, float(mpmath.mpf(s_iv.b)) + 1e-15)
        return t_lo, t_hi, s_lo, s_hi
    finally:
        mpmath.mp.dps = old_dps


def _affine_tanh_legacy_f64(
    center: np.ndarray, coeffs: np.ndarray, rad_rem: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legacy Phase-B float64 zonotope step retained SOLELY as diagnostic comparator (`§2H`)."""
    h_dim = center.shape[0]
    span = np.sum(np.abs(coeffs), axis=1) + rad_rem
    lo = center - span
    hi = center + span

    out_c = np.zeros(h_dim, dtype=np.float64)
    out_coeffs = np.zeros_like(coeffs)
    out_rem = np.zeros(h_dim, dtype=np.float64)

    for i in range(h_dim):
        a, b = float(lo[i]), float(hi[i])
        t_a, _, _, _ = _iv_tanh_range_and_slope(a, a)
        _, t_b, _, _ = _iv_tanh_range_and_slope(b, b)
        _, _, s_min, s_max = _iv_tanh_range_and_slope(a, b)
        if b - a <= 1e-13:
            alpha = 0.5 * (s_min + s_max)
            mid_t = 0.5 * (t_a + t_b)
            out_c[i] = mid_t
            out_coeffs[i] = alpha * coeffs[i]
            out_rem[i] = alpha * rad_rem[i] + 0.5 * (b - a) * (s_max - s_min) + 2e-15
        else:
            alpha = (t_b - t_a) / (b - a)
            alpha_clamped = min(max(alpha, 0.0), 1.0)
            z_crit = float(np.arctanh(np.sqrt(max(0.0, 1.0 - alpha_clamped)))) if alpha_clamped > 1e-12 else 0.0
            cand_pts = [a, b, 0.5 * (a + b)]
            for zc in (-z_crit, z_crit):
                if a <= zc <= b:
                    cand_pts.append(zc)
            devs = [float(np.tanh(zp)) - (t_a + alpha * (zp - a)) for zp in cand_pts]
            d_min, d_max = min(devs), max(devs)
            shift = 0.5 * (d_min + d_max)
            half_err = 0.5 * (d_max - d_min) + 1e-13 * (1.0 + abs(b - a))
            out_c[i] = t_a + alpha * (center[i] - a) + shift
            out_coeffs[i] = alpha * coeffs[i]
            out_rem[i] = alpha * rad_rem[i] + half_err
    return out_c, out_coeffs, out_rem


def certify_multilayer_sup_diff_zonotope(
    net_a: MultilayerTanhMLP,
    net_b: MultilayerTanhMLP,
    domain_half_width: float = 2.0,
    n_subintervals: int = 16,
    *,
    dps: int = 40,
    include_legacy_f64_comparison: bool = False,
) -> dict[str, Any]:
    """Certify `sup_{x in [-L, L]} |net_a(x) - net_b(x)|` using 100% outward-rounded
    `mpmath.iv` arithmetic across an exact rational partition of `[-L, L]` (`0` uncertified
    `float64` matrix products, `0` heuristic `1e-13`/`1e-15` padding constants):
      1. `shared_affine_zonotope_bound`: propagates `net_a` and `net_b` simultaneously in
         `mpmath.iv` sharing input symbol `eps_0 in [-1, 1]` and encloses `tanh` chord
         deviations via interval stationary points `+-Z_crit`.
      2. `coupled_mvt_zonotope_bound`: encloses `(f - g)(m_s) + (f' - g')(I_s)*(x - m_s)`
         via exact rational subinterval endpoints and `mpmath.iv` chain rule.
      3. `certified_argmax_lower`: outward-lower-rounded `mpmath.iv` evaluation at the
         4,097-pt grid argmax `x* in [-L, L]` (guaranteed `<=` true supremum).
    """
    assert net_a.input_dim == 1 and net_b.input_dim == 1
    l_q = Fraction(float(domain_half_width))
    n_sub = int(n_subintervals)
    assert n_sub >= 1

    wa_iv, ba_iv = _net_to_iv_params(net_a)
    wb_iv, bb_iv = _net_to_iv_params(net_b)

    max_affine_bound = 0.0
    max_coupled_mvt_bound = 0.0
    max_legacy_f64_bound = 0.0

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = int(dps)
    try:
        for s in range(n_sub):
            # Exact rational partition covering `[-L, L]` with ZERO endpoint rounding gap:
            a_q = -l_q + (2 * l_q * Fraction(s, n_sub))
            b_q = -l_q + (2 * l_q * Fraction(s + 1, n_sub))
            m_q = (a_q + b_q) / 2

            # --- Method 1: Rigorous `mpmath.iv` Shared-Input Affine Zonotope ---
            ya_c, ya_g, ya_r = _eval_net_affine_iv_preconv(wa_iv, ba_iv, [(a_q, b_q)])
            yb_c, yb_g, yb_r = _eval_net_affine_iv_preconv(wb_iv, bb_iv, [(a_q, b_q)])
            sub_aff_iv = abs(ya_c - yb_c) + abs(ya_g[0] - yb_g[0]) + ya_r + yb_r
            max_affine_bound = max(max_affine_bound, _iv_upper_f64(sub_aff_iv))

            # --- Method 2: Rigorous `mpmath.iv` Coupled Mean-Value Enclosure ---
            x_mid_iv = _exact_val_to_iv(m_q)
            a_iv = _exact_val_to_iv(a_q)
            b_iv = _exact_val_to_iv(b_q)
            x_box_iv = mpmath.iv.mpf([a_iv.a, b_iv.b])

            ya_mid, _ = _eval_net_val_and_grad_iv_preconv(wa_iv, ba_iv, [x_mid_iv])
            yb_mid, _ = _eval_net_val_and_grad_iv_preconv(wb_iv, bb_iv, [x_mid_iv])
            _, dya_box = _eval_net_val_and_grad_iv_preconv(wa_iv, ba_iv, [x_box_iv])
            _, dyb_box = _eval_net_val_and_grad_iv_preconv(wb_iv, bb_iv, [x_box_iv])

            encl_iv = (ya_mid - yb_mid) + (dya_box[0] - dyb_box[0]) * (x_box_iv - x_mid_iv)
            max_coupled_mvt_bound = max(max_coupled_mvt_bound, _iv_upper_f64(abs(encl_iv)))

            if include_legacy_f64_comparison:
                a_f = float(a_q)
                b_f = float(b_q)
                m_f = 0.5 * (a_f + b_f)
                r_f = 0.5 * (b_f - a_f)

                def _eval_legacy(net: MultilayerTanhMLP) -> tuple[float, float, float]:
                    c = np.array([m_f], dtype=np.float64)
                    cf = np.array([[r_f]], dtype=np.float64)
                    rem = np.array([0.0], dtype=np.float64)
                    for ell in range(net.num_hidden_layers):
                        w = net.weights[ell]
                        b = net.biases[ell]
                        c, cf, rem = _affine_tanh_legacy_f64(w @ c + b, w @ cf, np.abs(w) @ rem)
                    w_out = net.weights[net.num_hidden_layers]
                    b_out = net.biases[net.num_hidden_layers]
                    return (
                        float((w_out @ c + b_out)[0]),
                        float((w_out @ cf)[0, 0]),
                        float((np.abs(w_out) @ rem)[0]),
                    )

                lac, lacf, lar = _eval_legacy(net_a)
                lbc, lbcf, lbr = _eval_legacy(net_b)
                max_legacy_f64_bound = max(
                    max_legacy_f64_bound, abs(lac - lbc) + abs(lacf - lbcf) + lar + lbr
                )

        # Dense 4,097-pt observed grid + certified `mpmath.iv` lower bound at argmax:
        l_f = float(domain_half_width)
        xs = np.linspace(-l_f, l_f, 4097)
        diff_grid = np.abs(net_a.eval_np(xs) - net_b.eval_np(xs))
        best_idx = int(np.argmax(diff_grid))
        obs_sup = float(diff_grid[best_idx])
        x_star_q = min(max(Fraction(float(xs[best_idx])), -l_q), l_q)
        x_star_iv = _exact_val_to_iv(x_star_q)
        ya_star, _ = _eval_net_val_and_grad_iv_preconv(wa_iv, ba_iv, [x_star_iv])
        yb_star, _ = _eval_net_val_and_grad_iv_preconv(wb_iv, bb_iv, [x_star_iv])
        cert_lower = max(0.0, _iv_lower_f64(abs(ya_star - yb_star)))
    finally:
        mpmath.mp.dps = old_dps

    res: dict[str, Any] = {
        "n_subintervals": n_sub,
        "rigorous_iv": True,
        "observed_grid_sup_lower": obs_sup,
        "certified_argmax_lower": cert_lower,
        "shared_affine_zonotope_bound": max_affine_bound,
        "coupled_mvt_zonotope_bound": max_coupled_mvt_bound,
        "tightest_certified_upper": min(max_affine_bound, max_coupled_mvt_bound),
        "affine_looseness_ratio": max_affine_bound / max(cert_lower, 1e-15),
        "coupled_mvt_looseness_ratio": max_coupled_mvt_bound / max(cert_lower, 1e-15),
    }
    if include_legacy_f64_comparison:
        res["legacy_float64_zonotope_bound"] = max_legacy_f64_bound
        res["rigorous_minus_legacy_f64"] = max_affine_bound - max_legacy_f64_bound
    return res


def certify_2d_sup_diff_adaptive_zonotope(
    net_a: MultilayerTanhMLP,
    net_b: MultilayerTanhMLP,
    domain_half_width: float = 2.0,
    initial_grid_per_axis: int = 4,
    max_boxes: int = 128,
    *,
    dps: int = 35,
    eval_grid_per_axis: int = 129,
) -> dict[str, Any]:
    """Certify `sup_{(x1, x2) in [-L, L]^2} |net_a(x1, x2) - net_b(x1, x2)|` via
    100% outward-rounded `mpmath.iv` 2D branch-and-bound box subdivision (`0` uncertified
    `float64` operations). Compares:
      - `naive_2d_interval_bound` (uncorrelated 2D interval propagation),
      - `coupled_2d_mvt_bound` (2D interval gradient Mean-Value enclosure),
      - `shared_2d_affine_zonotope_bound` (2D shared-input `(eps_1, eps_2)` zonotope),
      - `adaptive_combined_upper` (priority-queue branch-and-bound splitting the highest-bound
        box along its larger directional sensitivity axis `|g_a[p] - g_b[p]|`).
    """
    assert net_a.input_dim == 2 and net_b.input_dim == 2
    l_q = Fraction(float(domain_half_width))
    m0 = int(initial_grid_per_axis)
    assert m0 >= 1 and max_boxes >= m0 * m0

    wa_iv, ba_iv = _net_to_iv_params(net_a)
    wb_iv, bb_iv = _net_to_iv_params(net_b)

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = int(dps)
    try:
        def _bound_2d_box(
            b0: tuple[Fraction, Fraction], b1: tuple[Fraction, Fraction]
        ) -> tuple[float, float, float, float, int, float]:
            # 1. Naive 2D interval box:
            x0_iv = mpmath.iv.mpf([_exact_val_to_iv(b0[0]).a, _exact_val_to_iv(b0[1]).b])
            x1_iv = mpmath.iv.mpf([_exact_val_to_iv(b1[0]).a, _exact_val_to_iv(b1[1]).b])
            ya_box, dya_box = _eval_net_val_and_grad_iv_preconv(wa_iv, ba_iv, [x0_iv, x1_iv])
            yb_box, dyb_box = _eval_net_val_and_grad_iv_preconv(wb_iv, bb_iv, [x0_iv, x1_iv])
            ub_naive = _iv_upper_f64(abs(ya_box - yb_box))

            # 2. Coupled 2D MVT gradient enclosure around exact box center `(m0_q, m1_q)`:
            m0_q = (b0[0] + b0[1]) / 2
            m1_q = (b1[0] + b1[1]) / 2
            xm0_iv = _exact_val_to_iv(m0_q)
            xm1_iv = _exact_val_to_iv(m1_q)
            ya_mid, _ = _eval_net_val_and_grad_iv_preconv(wa_iv, ba_iv, [xm0_iv, xm1_iv])
            yb_mid, _ = _eval_net_val_and_grad_iv_preconv(wb_iv, bb_iv, [xm0_iv, xm1_iv])
            d_mid = ya_mid - yb_mid
            lb_mid = max(0.0, _iv_lower_f64(abs(d_mid)))
            encl_mvt = (
                d_mid
                + (dya_box[0] - dyb_box[0]) * (x0_iv - xm0_iv)
                + (dya_box[1] - dyb_box[1]) * (x1_iv - xm1_iv)
            )
            ub_mvt = _iv_upper_f64(abs(encl_mvt))

            # 3. Shared 2D `(eps_1, eps_2)` Affine Zonotope:
            ya_c, ya_g, ya_r = _eval_net_affine_iv_preconv(wa_iv, ba_iv, [b0, b1])
            yb_c, yb_g, yb_r = _eval_net_affine_iv_preconv(wb_iv, bb_iv, [b0, b1])
            dg0 = abs(ya_g[0] - yb_g[0])
            dg1 = abs(ya_g[1] - yb_g[1])
            ub_aff = _iv_upper_f64(abs(ya_c - yb_c) + dg0 + dg1 + ya_r + yb_r)

            # Axis selection: split along larger directional sensitivity (tie-break by width):
            s0 = _iv_upper_f64(dg0) + 1e-18 * float(b0[1] - b0[0])
            s1 = _iv_upper_f64(dg1) + 1e-18 * float(b1[1] - b1[0])
            split_axis = 0 if s0 >= s1 else 1
            ub_best = min(ub_naive, ub_mvt, ub_aff)
            return ub_best, ub_naive, ub_mvt, ub_aff, split_axis, lb_mid

        # Evaluate initial uniform `m0 x m0` partition:
        pq: list[tuple[float, int, float, float, float, int, tuple[Fraction, Fraction], tuple[Fraction, Fraction]]] = []
        uid = 0
        best_cert_lower = 0.0
        for i in range(m0):
            a0 = -l_q + (2 * l_q * Fraction(i, m0))
            b0 = -l_q + (2 * l_q * Fraction(i + 1, m0))
            for j in range(m0):
                a1 = -l_q + (2 * l_q * Fraction(j, m0))
                b1 = -l_q + (2 * l_q * Fraction(j + 1, m0))
                ub_best, ub_n, ub_m, ub_a, ax_s, lb_m = _bound_2d_box((a0, b0), (a1, b1))
                best_cert_lower = max(best_cert_lower, lb_m)
                heapq.heappush(pq, (-ub_best, uid, ub_n, ub_m, ub_a, ax_s, (a0, b0), (a1, b1)))
                uid += 1

        coarse_naive = max(item[2] for item in pq)
        coarse_mvt = max(item[3] for item in pq)
        coarse_affine = max(item[4] for item in pq)
        coarse_best = -pq[0][0]

        history: list[dict[str, float | int]] = [
            {
                "n_boxes": len(pq),
                "certified_upper": coarse_best,
                "naive_interval_upper": coarse_naive,
                "coupled_mvt_upper": coarse_mvt,
                "shared_affine_upper": coarse_affine,
            }
        ]

        # Adaptive priority-queue refinement:
        while len(pq) + 1 <= max_boxes:
            neg_ub, _, _, _, _, split_ax, bx0, bx1 = heapq.heappop(pq)
            cur_ub = -neg_ub
            if cur_ub <= best_cert_lower * (1.0 + 1e-6) or cur_ub <= 1e-15:
                heapq.heappush(pq, (neg_ub, uid, cur_ub, cur_ub, cur_ub, split_ax, bx0, bx1))
                break
            if split_ax == 0:
                mid = (bx0[0] + bx0[1]) / 2
                children = [((bx0[0], mid), bx1), ((mid, bx0[1]), bx1)]
            else:
                mid = (bx1[0] + bx1[1]) / 2
                children = [(bx0, (bx1[0], mid)), (bx0, (mid, bx1[1]))]
            for c0, c1 in children:
                ub_best, ub_n, ub_m, ub_a, ax_s, lb_m = _bound_2d_box(c0, c1)
                best_cert_lower = max(best_cert_lower, lb_m)
                heapq.heappush(pq, (-ub_best, uid, ub_n, ub_m, ub_a, ax_s, c0, c1))
                uid += 1
            if len(pq) in (32, 64, 96, 128, 256, max_boxes):
                history.append(
                    {
                        "n_boxes": len(pq),
                        "certified_upper": -pq[0][0],
                        "naive_interval_upper": max(it[2] for it in pq),
                        "coupled_mvt_upper": max(it[3] for it in pq),
                        "shared_affine_upper": max(it[4] for it in pq),
                    }
                )

        # Dense 2D evaluation grid + certified lower bound at argmax:
        l_f = float(domain_half_width)
        g1d = np.linspace(-l_f, l_f, int(eval_grid_per_axis))
        gx, gy = np.meshgrid(g1d, g1d, indexing="ij")
        pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
        diffs = np.abs(net_a.eval_np(pts) - net_b.eval_np(pts))
        best_i = int(np.argmax(diffs))
        obs_grid_sup = float(diffs[best_i])
        x0_star = min(max(Fraction(float(pts[best_i, 0])), -l_q), l_q)
        x1_star = min(max(Fraction(float(pts[best_i, 1])), -l_q), l_q)
        ya_s, _ = _eval_net_val_and_grad_iv_preconv(
            wa_iv, ba_iv, [_exact_val_to_iv(x0_star), _exact_val_to_iv(x1_star)]
        )
        yb_s, _ = _eval_net_val_and_grad_iv_preconv(
            wb_iv, bb_iv, [_exact_val_to_iv(x0_star), _exact_val_to_iv(x1_star)]
        )
        best_cert_lower = max(best_cert_lower, max(0.0, _iv_lower_f64(abs(ya_s - yb_s))))

        final_best = -pq[0][0]
        final_naive = max(it[2] for it in pq)
        final_mvt = max(it[3] for it in pq)
        final_aff = max(it[4] for it in pq)
    finally:
        mpmath.mp.dps = old_dps

    return {
        "rigorous_iv": True,
        "initial_boxes": m0 * m0,
        "final_boxes": len(pq),
        "observed_grid_sup_lower": obs_grid_sup,
        "certified_lower_bound": best_cert_lower,
        "coarse_naive_2d_interval_bound": coarse_naive,
        "coarse_coupled_2d_mvt_bound": coarse_mvt,
        "coarse_shared_2d_affine_bound": coarse_affine,
        "coarse_combined_upper": coarse_best,
        "final_naive_2d_interval_bound": final_naive,
        "final_coupled_2d_mvt_bound": final_mvt,
        "final_shared_2d_affine_bound": final_aff,
        "adaptive_certified_upper": final_best,
        "adaptive_looseness_ratio": final_best / max(best_cert_lower, 1e-15),
        "refinement_history": history,
    }


def emit_lean_2layer_pathwise_certificate(
    w1_orig: list[Fraction],
    b1_orig: list[Fraction],
    w2_orig: list[list[Fraction]],
    b2_orig: list[Fraction],
    w3_orig: list[Fraction],
    b3_orig: Fraction,
    cluster_of_layer1: list[int],
    w1_red: list[Fraction],
    b1_red: list[Fraction],
    domain_half_width: Fraction = Fraction(2),
    theorem_name: str = "tanh_2layer_pathwise_cert",
) -> tuple[str, Fraction]:
    """Emit a self-contained, zero-`sorry` Lean 4 theorem proving a pathwise Lipschitz
    supremum bound for a 2-hidden-layer `1 -> H1 -> H2 -> 1` rational `tanh` network
    under Layer-1 clustering (`W_2_red[j, c] = sum_{i: cluster[i] == c} W_2_orig[j, i]`):
      `delta_{2, j} = sum_{i=1}^{H1} |W_2[j, i]| * (|w1[i] - w1_red[c(i)]| * L + |b1[i] - b1_red[c(i)]|)`
      `eps_path = sum_{j=1}^{H2} |w3[j]| * delta_{2, j}`.
    Unlike worst-case operator-norm product (`||w3||_1 * max_j ||W2[j,:]||_1 * delta_1`),
    this preserves exact per-neuron path weights `|w3[j]| * |W_2[j, i]|` and compiles
    directly in Lean 4 (`v4.33.0-rc2`, `0` `sorry`) using `lean_tanh_lipschitz_prelude()`!
    """
    h1 = len(w1_orig)
    h2 = len(b2_orig)
    h1_red = len(w1_red)

    # Reduced W2 columns:
    w2_red: list[list[Fraction]] = []
    for j in range(h2):
        row_c = [Fraction(0) for _ in range(h1_red)]
        for i in range(h1):
            row_c[cluster_of_layer1[i]] += w2_orig[j][i]
        w2_red.append(row_c)

    # Exact rational pathwise bound:
    delta_l1 = [
        abs(w1_orig[i] - w1_red[cluster_of_layer1[i]]) * domain_half_width
        + abs(b1_orig[i] - b1_red[cluster_of_layer1[i]])
        for i in range(h1)
    ]
    delta_l2 = [
        sum((abs(w2_orig[j][i]) * delta_l1[i] for i in range(h1)), Fraction(0))
        for j in range(h2)
    ]
    eps_cert = sum((abs(w3_orig[j]) * delta_l2[j] for j in range(h2)), Fraction(0))

    def _fmt_l1_act(w: Fraction, b: Fraction) -> str:
        return f"ax_tanh ({_rat_lean(w)} * x + {_rat_lean(b)})"

    def _fmt_l2_unit_orig(j: int) -> str:
        parts = [f"{_rat_lean(b2_orig[j])}"]
        for i in range(h1):
            if w2_orig[j][i] != 0:
                parts.append(f"{_rat_lean(w2_orig[j][i])} * {_fmt_l1_act(w1_orig[i], b1_orig[i])}")
        return "ax_tanh (" + " + ".join(parts) + ")"

    def _fmt_l2_unit_red(j: int) -> str:
        parts = [f"{_rat_lean(b2_orig[j])}"]
        for c in range(h1_red):
            if w2_red[j][c] != 0:
                parts.append(f"{_rat_lean(w2_red[j][c])} * {_fmt_l1_act(w1_red[c], b1_red[c])}")
        return "ax_tanh (" + " + ".join(parts) + ")"

    f_orig_terms = [f"{_rat_lean(b3_orig)}"] + [
        f"{_rat_lean(w3_orig[j])} * {_fmt_l2_unit_orig(j)}" for j in range(h2) if w3_orig[j] != 0
    ]
    f_red_terms = [f"{_rat_lean(b3_orig)}"] + [
        f"{_rat_lean(w3_orig[j])} * {_fmt_l2_unit_red(j)}" for j in range(h2) if w3_orig[j] != 0
    ]
    f_orig_s = "(" + " + ".join(f_orig_terms) + ")"
    f_red_s = "(" + " + ".join(f_red_terms) + ")"

    lines: list[str] = [
        f"theorem {theorem_name} (x : ℝ) (hx : |x| ≤ {_rat_lean(domain_half_width)}) :",
        f"    |{f_orig_s} - {f_red_s}| ≤ {_rat_lean(eps_cert)} := by",
    ]
    # Prove each Layer-1 neuron Lipschitz step `hl1_i`:
    for i in range(h1):
        c = cluster_of_layer1[i]
        dw = w1_orig[i] - w1_red[c]
        db = b1_orig[i] - b1_red[c]
        a_s = f"({_rat_lean(w1_orig[i])} * x + {_rat_lean(b1_orig[i])})"
        b_s = f"({_rat_lean(w1_red[c])} * x + {_rat_lean(b1_red[c])})"
        lines.append(
            f"  have hl1_{i} : |ax_tanh {a_s} - ax_tanh {b_s}| ≤ {_rat_lean(delta_l1[i])} := by"
        )
        lines.append(f"    have hlip := ax_tanh_lipschitz {a_s} {b_s}")
        lines.append(
            f"    have hlin : |{a_s} - {b_s}| ≤ {_rat_lean(abs(dw))} * |x| + {_rat_lean(abs(db))} := by"
        )
        lines.append(f"      have hrew : {a_s} - {b_s} = {_rat_lean(dw)} * x + {_rat_lean(db)} := by ring")
        lines.append("      rw [hrew]")
        lines.append(
            f"      calc |{_rat_lean(dw)} * x + {_rat_lean(db)}| ≤ |{_rat_lean(dw)} * x| + |{_rat_lean(db)}| := abs_add_le _ _"
        )
        lines.append(
            f"        _ = |{_rat_lean(dw)}| * |x| + |{_rat_lean(db)}| := by rw [abs_mul]"
        )
        lines.append(
            f"        _ = {_rat_lean(abs(dw))} * |x| + {_rat_lean(abs(db))} := by norm_num"
        )
        lines.append("    linarith")

    # Deduplicate Layer-1 activation strings so identical `(w, b)` rays share one generalized variable:
    act1_vars: dict[str, str] = {}
    u1_names: list[str] = []
    v1_names: list[str] = []
    for i in range(h1):
        es = _fmt_l1_act(w1_orig[i], b1_orig[i])
        if es not in act1_vars:
            vname = f"a1_{len(act1_vars)}"
            act1_vars[es] = vname
            lines.append(f"  generalize {es} = {vname} at *")
        u1_names.append(act1_vars[es])
    for c in range(h1_red):
        es = _fmt_l1_act(w1_red[c], b1_red[c])
        if es not in act1_vars:
            vname = f"a1_{len(act1_vars)}"
            act1_vars[es] = vname
            lines.append(f"  generalize {es} = {vname} at *")
        v1_names.append(act1_vars[es])

    # Prove each Layer-2 neuron Lipschitz step `hl2_j`:
    act2_vars: dict[str, str] = {}
    u2_names: list[str] = []
    v2_names: list[str] = []
    out_terms_lhs: list[str] = []
    out_bounds_rhs: list[str] = []
    for j in range(h2):
        orig_in_parts = [f"{_rat_lean(b2_orig[j])}"] + [
            f"{_rat_lean(w2_orig[j][i])} * {u1_names[i]}" for i in range(h1) if w2_orig[j][i] != 0
        ]
        red_in_parts = [f"{_rat_lean(b2_orig[j])}"] + [
            f"{_rat_lean(w2_red[j][c])} * {v1_names[c]}" for c in range(h1_red) if w2_red[j][c] != 0
        ]
        za_s = "(" + " + ".join(orig_in_parts) + ")"
        zb_s = "(" + " + ".join(red_in_parts) + ")"

        diff_list_j: list[str] = []
        bound_list_j: list[str] = []
        sub_proofs_j: list[str] = []
        for i in range(h1):
            if w2_orig[j][i] == 0:
                continue
            c = cluster_of_layer1[i]
            t_j_i = f"({_rat_lean(w2_orig[j][i])} * ({u1_names[i]} - {v1_names[c]}))"
            b_j_i = _rat_lean(abs(w2_orig[j][i]) * delta_l1[i])
            diff_list_j.append(t_j_i)
            bound_list_j.append(b_j_i)
            sub_proofs_j.append(
                f"    have hs_{j}_{i} : |{t_j_i}| ≤ {b_j_i} := by\n"
                f"      rw [abs_mul]\n"
                f"      have hw : |({_rat_lean(w2_orig[j][i])} : ℝ)| = {_rat_lean(abs(w2_orig[j][i]))} := by norm_num\n"
                f"      rw [hw]\n"
                f"      nlinarith [hl1_{i}]"
            )

        lines.append(f"  have hl2_{j} : |ax_tanh {za_s} - ax_tanh {zb_s}| ≤ {_rat_lean(delta_l2[j])} := by")
        lines.append(f"    have hlip2 := ax_tanh_lipschitz {za_s} {zb_s}")
        if not diff_list_j:
            lines.append(f"    have hz0 : {za_s} = {zb_s} := by ring")
            lines.append("    rw [hz0]; simp; norm_num")
        else:
            lines.extend(sub_proofs_j)
            lines.append(
                f"    have hdec : {za_s} - {zb_s} = sumRealList [{', '.join(diff_list_j)}] := by simp [sumRealList]; ring"
            )
            chain = "List.Forall₂.nil"
            for i_rev in reversed([i for i in range(h1) if w2_orig[j][i] != 0]):
                chain = f"(List.Forall₂.cons hs_{j}_{i_rev} {chain})"
            lines.append(
                f"    have hsum : |sumRealList [{', '.join(diff_list_j)}]| ≤ sumRealList [{', '.join(bound_list_j)}] := abs_sumRealList_le _ _ {chain}"
            )
            lines.append("    rw [← hdec] at hsum")
            lines.append(f"    have hnum : sumRealList [{', '.join(bound_list_j)}] = {_rat_lean(delta_l2[j])} := by simp [sumRealList]; norm_num")
            lines.append("    linarith")

        es2_u = f"ax_tanh {za_s}"
        if es2_u not in act2_vars:
            vn2 = f"a2_{len(act2_vars)}"
            act2_vars[es2_u] = vn2
            lines.append(f"  generalize {es2_u} = {vn2} at *")
        u2_j = act2_vars[es2_u]

        es2_v = f"ax_tanh {zb_s}"
        if es2_v not in act2_vars:
            vn2 = f"a2_{len(act2_vars)}"
            act2_vars[es2_v] = vn2
            lines.append(f"  generalize {es2_v} = {vn2} at *")
        v2_j = act2_vars[es2_v]

        u2_names.append(u2_j)
        v2_names.append(v2_j)

        if w3_orig[j] != 0:
            t_out = f"({_rat_lean(w3_orig[j])} * ({u2_j} - {v2_j}))"
            b_out = _rat_lean(abs(w3_orig[j]) * delta_l2[j])
            out_terms_lhs.append(t_out)
            out_bounds_rhs.append(b_out)
            lines.append(
                f"  have hout_{j} : |{t_out}| ≤ {b_out} := by\n"
                f"    rw [abs_mul]\n"
                f"    have hw3 : |({_rat_lean(w3_orig[j])} : ℝ)| = {_rat_lean(abs(w3_orig[j]))} := by norm_num\n"
                f"    rw [hw3]\n"
                f"    nlinarith [hl2_{j}]"
            )

    # Final output triangle inequality:
    lhs_u2 = "(" + " + ".join([f"{_rat_lean(b3_orig)}"] + [f"{_rat_lean(w3_orig[j])} * {u2_names[j]}" for j in range(h2) if w3_orig[j] != 0]) + ")"
    rhs_v2 = "(" + " + ".join([f"{_rat_lean(b3_orig)}"] + [f"{_rat_lean(w3_orig[j])} * {v2_names[j]}" for j in range(h2) if w3_orig[j] != 0]) + ")"
    if not out_terms_lhs:
        lines.append(f"  have hfin0 : {lhs_u2} - {rhs_v2} = 0 := by ring")
        lines.append("  rw [hfin0]; simp; norm_num")
    else:
        lines.append(
            f"  have hdec_out : {lhs_u2} - {rhs_v2} = sumRealList [{', '.join(out_terms_lhs)}] := by simp [sumRealList]; ring"
        )
        out_chain = "List.Forall₂.nil"
        for j_rev in reversed([j for j in range(h2) if w3_orig[j] != 0]):
            out_chain = f"(List.Forall₂.cons hout_{j_rev} {out_chain})"
        lines.append(
            f"  have hsum_out : |sumRealList [{', '.join(out_terms_lhs)}]| ≤ sumRealList [{', '.join(out_bounds_rhs)}] := abs_sumRealList_le _ _ {out_chain}"
        )
        lines.append("  rw [hdec_out]")
        lines.append(
            f"  have hnum_out : sumRealList [{', '.join(out_bounds_rhs)}] = {_rat_lean(eps_cert)} := by simp [sumRealList]; norm_num"
        )
        lines.append("  linarith")

    return "\n".join(lines) + "\n", eps_cert


def compute_1d_tanh_pullback_metric(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: float,
    domain_half_width: float = 2.0,
    n_quad: int = 64,
) -> dict[str, Any]:
    """Compute the exact Gauss-Legendre functional pullback metric
    `G(theta) = E_{x ~ Unif[-L, L]}[J_theta(x)^T J_theta(x)]`
    for a `1 -> H -> 1` `tanh` network `f_theta(x) = sum_{i=1}^H w2_i tanh(w1_i x + b1_i) + b2`,
    where `theta = [w1_1..w1_H, b1_1..b1_H, w2_1..w2_H, b2]` (`3H + 1` parameters).
    Returns `G`, eigenvalues, algebraic rank, participation-ratio effective rank,
    Shannon spectral rank, and basis of the tangent nullspace `ker G(theta)`.
    """
    w1_a = np.asarray(w1, dtype=np.float64).reshape(-1)
    b1_a = np.asarray(b1, dtype=np.float64).reshape(-1)
    w2_a = np.asarray(w2, dtype=np.float64).reshape(-1)
    h = w1_a.size
    L = float(domain_half_width)

    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    xs = L * nodes  # [-L, L]
    prob_w = 0.5 * weights  # sums to 1.0 on Unif[-L, L]

    z = w1_a[:, None] * xs[None, :] + b1_a[:, None]  # [H, Q]
    act = np.tanh(z)  # [H, Q]
    sech2 = 1.0 - act * act  # [H, Q]

    # Jacobian rows `J(x_q)` of shape `[Q, 3H + 1]`:
    j_w1 = (w2_a[:, None] * sech2 * xs[None, :]).T  # [Q, H]
    j_b1 = (w2_a[:, None] * sech2).T  # [Q, H]
    j_w2 = act.T  # [Q, H]
    j_b2 = np.ones((n_quad, 1), dtype=np.float64)  # [Q, 1]
    jac = np.concatenate([j_w1, j_b1, j_w2, j_b2], axis=1)  # [Q, 3H + 1]

    g_mat = (jac * prob_w[:, None]).T @ jac  # [3H + 1, 3H + 1]
    g_mat = 0.5 * (g_mat + g_mat.T)
    eigvals, eigvecs = np.linalg.eigh(g_mat)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    eigvecs = eigvecs[:, idx]

    tol = 1e-11 * max(float(eigvals[0]), 1.0)
    alg_rank = int(np.sum(eigvals > tol))
    null_dim = int(eigvals.size - alg_rank)
    null_vecs = eigvecs[:, alg_rank:]

    s_sum = float(np.sum(eigvals))
    s_sq = float(np.sum(eigvals * eigvals))
    pr_rank = (s_sum * s_sum / s_sq) if s_sq > 0 else 0.0
    if s_sum > 0:
        p = eigvals[eigvals > 1e-30] / s_sum
        shannon_rank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        shannon_rank = 0.0

    return {
        "G": g_mat,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "param_dim": int(3 * h + 1),
        "algebraic_rank": alg_rank,
        "nullspace_dim": null_dim,
        "null_basis": null_vecs,
        "participation_ratio_rank": pr_rank,
        "shannon_effective_rank": shannon_rank,
    }


def emit_lean_2d_2layer_pathwise_certificate(
    w1_orig: list[tuple[Fraction, Fraction]],
    b1_orig: list[Fraction],
    w2_orig: list[list[Fraction]],
    b2_orig: list[Fraction],
    w3_orig: list[Fraction],
    b3_orig: Fraction,
    cluster_of_layer1: list[int],
    w1_red: list[tuple[Fraction, Fraction]],
    b1_red: list[Fraction],
    domain_half_width: Fraction = Fraction(2),
    theorem_name: str = "tanh_2d_2layer_pathwise_cert",
) -> tuple[str, Fraction]:
    """Emit a self-contained, zero-`sorry` Lean 4 theorem proving a 2D pathwise Lipschitz
    supremum bound for a 2-hidden-layer `2 -> H1 -> H2 -> 1` rational `tanh` network over
    `(x1, x2) in [-L, L]^2` under Layer-1 clustering:
      `delta_{1, i} = (|w1[i,0] - w1_red[c,0]| + |w1[i,1] - w1_red[c,1]|) * L + |b1[i] - b1_red[c]|`
      `delta_{2, j} = sum_{i=1}^{H1} |W_2[j, i]| * delta_{1, i}`
      `eps_path_2d  = sum_{j=1}^{H2} |w3[j]| * delta_{2, j}`.
    Compiles directly in Lean 4 (`v4.33.0-rc2`, `0` `sorry`) under `lean_tanh_lipschitz_prelude()`.
    """
    h1 = len(w1_orig)
    h2 = len(b2_orig)
    h1_red = len(w1_red)

    w2_red: list[list[Fraction]] = []
    for j in range(h2):
        row_c = [Fraction(0) for _ in range(h1_red)]
        for i in range(h1):
            row_c[cluster_of_layer1[i]] += w2_orig[j][i]
        w2_red.append(row_c)

    delta_l1 = [
        (abs(w1_orig[i][0] - w1_red[cluster_of_layer1[i]][0]) + abs(w1_orig[i][1] - w1_red[cluster_of_layer1[i]][1]))
        * domain_half_width
        + abs(b1_orig[i] - b1_red[cluster_of_layer1[i]])
        for i in range(h1)
    ]
    delta_l2 = [
        sum((abs(w2_orig[j][i]) * delta_l1[i] for i in range(h1)), Fraction(0))
        for j in range(h2)
    ]
    eps_cert = sum((abs(w3_orig[j]) * delta_l2[j] for j in range(h2)), Fraction(0))

    def _fmt_l1_act_2d(w: tuple[Fraction, Fraction], b: Fraction) -> str:
        return f"ax_tanh ({_rat_lean(w[0])} * x1 + {_rat_lean(w[1])} * x2 + {_rat_lean(b)})"

    def _fmt_l2_unit_orig(j: int) -> str:
        parts = [f"{_rat_lean(b2_orig[j])}"]
        for i in range(h1):
            if w2_orig[j][i] != 0:
                parts.append(f"{_rat_lean(w2_orig[j][i])} * {_fmt_l1_act_2d(w1_orig[i], b1_orig[i])}")
        return "ax_tanh (" + " + ".join(parts) + ")"

    def _fmt_l2_unit_red(j: int) -> str:
        parts = [f"{_rat_lean(b2_orig[j])}"]
        for c in range(h1_red):
            if w2_red[j][c] != 0:
                parts.append(f"{_rat_lean(w2_red[j][c])} * {_fmt_l1_act_2d(w1_red[c], b1_red[c])}")
        return "ax_tanh (" + " + ".join(parts) + ")"

    f_orig_terms = [f"{_rat_lean(b3_orig)}"] + [
        f"{_rat_lean(w3_orig[j])} * {_fmt_l2_unit_orig(j)}" for j in range(h2) if w3_orig[j] != 0
    ]
    f_red_terms = [f"{_rat_lean(b3_orig)}"] + [
        f"{_rat_lean(w3_orig[j])} * {_fmt_l2_unit_red(j)}" for j in range(h2) if w3_orig[j] != 0
    ]
    f_orig_s = "(" + " + ".join(f_orig_terms) + ")"
    f_red_s = "(" + " + ".join(f_red_terms) + ")"
    l_s = _rat_lean(domain_half_width)

    lines: list[str] = [
        f"theorem {theorem_name} (x1 x2 : ℝ) (hx1 : |x1| ≤ {l_s}) (hx2 : |x2| ≤ {l_s}) :",
        f"    |{f_orig_s} - {f_red_s}| ≤ {_rat_lean(eps_cert)} := by",
    ]
    for i in range(h1):
        c = cluster_of_layer1[i]
        dw0 = w1_orig[i][0] - w1_red[c][0]
        dw1 = w1_orig[i][1] - w1_red[c][1]
        db = b1_orig[i] - b1_red[c]
        a_s = f"({_rat_lean(w1_orig[i][0])} * x1 + {_rat_lean(w1_orig[i][1])} * x2 + {_rat_lean(b1_orig[i])})"
        b_s = f"({_rat_lean(w1_red[c][0])} * x1 + {_rat_lean(w1_red[c][1])} * x2 + {_rat_lean(b1_red[c])})"
        lines.append(
            f"  have hl1_{i} : |ax_tanh {a_s} - ax_tanh {b_s}| ≤ {_rat_lean(delta_l1[i])} := by"
        )
        lines.append(f"    have hlip := ax_tanh_lipschitz {a_s} {b_s}")
        lines.append(
            f"    have hrew : {a_s} - {b_s} = ({_rat_lean(dw0)} * x1 + {_rat_lean(dw1)} * x2) + {_rat_lean(db)} := by ring"
        )
        lines.append(
            f"    have htri1 : |({_rat_lean(dw0)} * x1 + {_rat_lean(dw1)} * x2) + {_rat_lean(db)}| ≤ |{_rat_lean(dw0)} * x1 + {_rat_lean(dw1)} * x2| + |{_rat_lean(db)}| := abs_add_le _ _"
        )
        lines.append(
            f"    have htri2 : |{_rat_lean(dw0)} * x1 + {_rat_lean(dw1)} * x2| ≤ |{_rat_lean(dw0)} * x1| + |{_rat_lean(dw1)} * x2| := abs_add_le _ _"
        )
        lines.append(
            f"    have hm0 : |{_rat_lean(dw0)} * x1| = {_rat_lean(abs(dw0))} * |x1| := by rw [abs_mul]; norm_num"
        )
        lines.append(
            f"    have hm1 : |{_rat_lean(dw1)} * x2| = {_rat_lean(abs(dw1))} * |x2| := by rw [abs_mul]; norm_num"
        )
        lines.append(
            f"    have hmb : |({_rat_lean(db)} : ℝ)| = {_rat_lean(abs(db))} := by norm_num"
        )
        lines.append("    rw [hrew] at hlip")
        lines.append("    linarith")

    act1_vars: dict[str, str] = {}
    u1_names: list[str] = []
    v1_names: list[str] = []
    for i in range(h1):
        es = _fmt_l1_act_2d(w1_orig[i], b1_orig[i])
        if es not in act1_vars:
            vname = f"a1_{len(act1_vars)}"
            act1_vars[es] = vname
            lines.append(f"  generalize {es} = {vname} at *")
        u1_names.append(act1_vars[es])
    for c in range(h1_red):
        es = _fmt_l1_act_2d(w1_red[c], b1_red[c])
        if es not in act1_vars:
            vname = f"a1_{len(act1_vars)}"
            act1_vars[es] = vname
            lines.append(f"  generalize {es} = {vname} at *")
        v1_names.append(act1_vars[es])

    act2_vars: dict[str, str] = {}
    u2_names: list[str] = []
    v2_names: list[str] = []
    out_terms_lhs: list[str] = []
    out_bounds_rhs: list[str] = []
    for j in range(h2):
        orig_in_parts = [f"{_rat_lean(b2_orig[j])}"] + [
            f"{_rat_lean(w2_orig[j][i])} * {u1_names[i]}" for i in range(h1) if w2_orig[j][i] != 0
        ]
        red_in_parts = [f"{_rat_lean(b2_orig[j])}"] + [
            f"{_rat_lean(w2_red[j][c])} * {v1_names[c]}" for c in range(h1_red) if w2_red[j][c] != 0
        ]
        za_s = "(" + " + ".join(orig_in_parts) + ")"
        zb_s = "(" + " + ".join(red_in_parts) + ")"

        diff_list_j: list[str] = []
        bound_list_j: list[str] = []
        sub_proofs_j: list[str] = []
        for i in range(h1):
            if w2_orig[j][i] == 0:
                continue
            c = cluster_of_layer1[i]
            t_j_i = f"({_rat_lean(w2_orig[j][i])} * ({u1_names[i]} - {v1_names[c]}))"
            b_j_i = _rat_lean(abs(w2_orig[j][i]) * delta_l1[i])
            diff_list_j.append(t_j_i)
            bound_list_j.append(b_j_i)
            sub_proofs_j.append(
                f"    have hs_{j}_{i} : |{t_j_i}| ≤ {b_j_i} := by\n"
                f"      rw [abs_mul]\n"
                f"      have hw : |({_rat_lean(w2_orig[j][i])} : ℝ)| = {_rat_lean(abs(w2_orig[j][i]))} := by norm_num\n"
                f"      rw [hw]\n"
                f"      nlinarith [hl1_{i}]"
            )

        lines.append(f"  have hl2_{j} : |ax_tanh {za_s} - ax_tanh {zb_s}| ≤ {_rat_lean(delta_l2[j])} := by")
        lines.append(f"    have hlip2 := ax_tanh_lipschitz {za_s} {zb_s}")
        if not diff_list_j:
            lines.append(f"    have hz0 : {za_s} = {zb_s} := by ring")
            lines.append("    rw [hz0]; simp; norm_num")
        else:
            lines.extend(sub_proofs_j)
            lines.append(
                f"    have hdec : {za_s} - {zb_s} = sumRealList [{', '.join(diff_list_j)}] := by simp [sumRealList]; ring"
            )
            chain = "List.Forall₂.nil"
            for i_rev in reversed([i for i in range(h1) if w2_orig[j][i] != 0]):
                chain = f"(List.Forall₂.cons hs_{j}_{i_rev} {chain})"
            lines.append(
                f"    have hsum : |sumRealList [{', '.join(diff_list_j)}]| ≤ sumRealList [{', '.join(bound_list_j)}] := abs_sumRealList_le _ _ {chain}"
            )
            lines.append("    rw [← hdec] at hsum")
            lines.append(
                f"    have hnum : sumRealList [{', '.join(bound_list_j)}] = {_rat_lean(delta_l2[j])} := by simp [sumRealList]; norm_num"
            )
            lines.append("    linarith")

        es2_u = f"ax_tanh {za_s}"
        if es2_u not in act2_vars:
            vn2 = f"a2_{len(act2_vars)}"
            act2_vars[es2_u] = vn2
            lines.append(f"  generalize {es2_u} = {vn2} at *")
        u2_j = act2_vars[es2_u]

        es2_v = f"ax_tanh {zb_s}"
        if es2_v not in act2_vars:
            vn2 = f"a2_{len(act2_vars)}"
            act2_vars[es2_v] = vn2
            lines.append(f"  generalize {es2_v} = {vn2} at *")
        v2_j = act2_vars[es2_v]

        u2_names.append(u2_j)
        v2_names.append(v2_j)

        if w3_orig[j] != 0:
            t_out = f"({_rat_lean(w3_orig[j])} * ({u2_j} - {v2_j}))"
            b_out = _rat_lean(abs(w3_orig[j]) * delta_l2[j])
            out_terms_lhs.append(t_out)
            out_bounds_rhs.append(b_out)
            lines.append(
                f"  have hout_{j} : |{t_out}| ≤ {b_out} := by\n"
                f"    rw [abs_mul]\n"
                f"    have hw3 : |({_rat_lean(w3_orig[j])} : ℝ)| = {_rat_lean(abs(w3_orig[j]))} := by norm_num\n"
                f"    rw [hw3]\n"
                f"    nlinarith [hl2_{j}]"
            )

    lhs_u2 = "(" + " + ".join([f"{_rat_lean(b3_orig)}"] + [f"{_rat_lean(w3_orig[j])} * {u2_names[j]}" for j in range(h2) if w3_orig[j] != 0]) + ")"
    rhs_v2 = "(" + " + ".join([f"{_rat_lean(b3_orig)}"] + [f"{_rat_lean(w3_orig[j])} * {v2_names[j]}" for j in range(h2) if w3_orig[j] != 0]) + ")"
    if not out_terms_lhs:
        lines.append(f"  have hfin0 : {lhs_u2} - {rhs_v2} = 0 := by ring")
        lines.append("  rw [hfin0]; simp; norm_num")
    else:
        lines.append(
            f"  have hdec_out : {lhs_u2} - {rhs_v2} = sumRealList [{', '.join(out_terms_lhs)}] := by simp [sumRealList]; ring"
        )
        out_chain = "List.Forall₂.nil"
        for j_rev in reversed([j for j in range(h2) if w3_orig[j] != 0]):
            out_chain = f"(List.Forall₂.cons hout_{j_rev} {out_chain})"
        lines.append(
            f"  have hsum_out : |sumRealList [{', '.join(out_terms_lhs)}]| ≤ sumRealList [{', '.join(out_bounds_rhs)}] := abs_sumRealList_le _ _ {out_chain}"
        )
        lines.append("  rw [hdec_out]")
        lines.append(
            f"  have hnum_out : sumRealList [{', '.join(out_bounds_rhs)}] = {_rat_lean(eps_cert)} := by simp [sumRealList]; norm_num"
        )
        lines.append("  linarith")

    return "\n".join(lines) + "\n", eps_cert
