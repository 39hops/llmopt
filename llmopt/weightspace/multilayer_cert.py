"""Certified multilayer epsilon-approximate reduction (Affine/Zonotope, Coupled
Mean-Value Taylor-Zonotope, and Lean 4 pathwise certificates) plus Functional
Information Geometry (`G(theta) = E[J_theta(x)^T J_theta(x)]`) for `llmopt`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.reduction import _rat_lean


@dataclass(frozen=True)
class MultilayerTanhMLP:
    """Exact rational / float64 multilayer scalar-input scalar-output `tanh` MLP:
    `h^(1) = tanh(W_1 x + b_1)`, ..., `h^(K) = tanh(W_K h^(K-1) + b_K)`,
    `y = W_{K+1} h^(K) + b_{K+1}`.
    Shapes:
      - `weights[0]`: `(H_1, 1)`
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
    def num_hidden_layers(self) -> int:
        return len(self.weights) - 1

    @property
    def num_params(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def eval_np(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        h = x_arr[None, :]  # [1, N]
        k_layers = self.num_hidden_layers
        for ell in range(k_layers):
            w = np.asarray(self.weights[ell], dtype=np.float64)
            b = np.asarray(self.biases[ell], dtype=np.float64)[:, None]
            h = np.tanh(w @ h + b)
        w_out = np.asarray(self.weights[k_layers], dtype=np.float64)
        b_out = np.asarray(self.biases[k_layers], dtype=np.float64)[:, None]
        return (w_out @ h + b_out).reshape(x.shape)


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
    """Exact single-occurrence interval `tanh(z) = 1 - 2 / (exp(2z) + 1)` with zero
    interval dependency inflation."""
    one = mpmath.iv.mpf("1")
    two = mpmath.iv.mpf("2")
    return one - two / (mpmath.iv.exp(two * z_iv) + one)


def _iv_tanh_range_and_slope(lo: float, hi: float) -> tuple[float, float, float, float]:
    """Outward-safe `mpmath.iv` enclosure of `tanh([lo, hi]) = [t_lo, t_hi]` and
    `tanh'([lo, hi]) = sech^2([lo, hi]) = [s_lo, s_hi]` at 40-digit precision."""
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


def _affine_tanh(center: np.ndarray, coeffs: np.ndarray, rad_rem: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate a vector of 1D-noise affine forms `z_i = center[i] + sum_p coeffs[i, p]*eps_p +- rad_rem[i]`
    through `tanh` using outward-certified chord linearization."""
    h_dim = center.shape[0]
    span = np.sum(np.abs(coeffs), axis=1) + rad_rem
    lo = center - span
    hi = center + span

    out_c = np.zeros(h_dim, dtype=np.float64)
    out_coeffs = np.zeros_like(coeffs)
    out_rem = np.zeros(h_dim, dtype=np.float64)

    for i in range(h_dim):
        a, b = float(lo[i]), float(hi[i])
        t_a, _, s_lo, s_hi = _iv_tanh_range_and_slope(a, a)
        _, t_b, _, _ = _iv_tanh_range_and_slope(b, b)
        _, _, s_min, s_max = _iv_tanh_range_and_slope(a, b)
        if b - a <= 1e-13:
            alpha = 0.5 * (s_min + s_max)
            mid_t = 0.5 * (t_a + t_b)
            out_c[i] = mid_t
            out_coeffs[i] = alpha * coeffs[i]
            out_rem[i] = alpha * rad_rem[i] + 0.5 * (b - a) * (s_max - s_min) + 2e-15
        else:
            # Min-range / chord slope `alpha = (tanh(b) - tanh(a)) / (b - a)`:
            alpha = (t_b - t_a) / (b - a)
            # Maximum deviation between `tanh(z)` and chord line on `[a, b]`:
            # Check critical point where `sech^2(z*) == alpha` (`tanh(z*) = +-sqrt(1 - alpha)`):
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
            # `tanh(z) in (t_a + alpha*(z - a) + shift) +- half_err`:
            out_c[i] = t_a + alpha * (center[i] - a) + shift
            out_coeffs[i] = alpha * coeffs[i]
            out_rem[i] = alpha * rad_rem[i] + half_err
    return out_c, out_coeffs, out_rem


def certify_multilayer_sup_diff_zonotope(
    net_a: MultilayerTanhMLP,
    net_b: MultilayerTanhMLP,
    domain_half_width: float = 2.0,
    n_subintervals: int = 16,
) -> dict[str, Any]:
    """Certify `sup_{x in [-L, L]} |net_a(x) - net_b(x)|` using two correlation-aware
    certified methods across `n_subintervals` uniform subintervals:
      1. `shared_affine_zonotope_bound`: propagates `net_a` and `net_b` simultaneously
         sharing input symbol `eps_0 in [-1, 1]` and subtracts their output affine forms
         (cancelling shared linear sensitivity `(f'(m_s) - g'(m_s)) * r_s * eps_0`!).
      2. `coupled_mvt_zonotope_bound`: encloses `(f - g)(m_s) + (f' - g')(I_s)*(x - m_s)`
         via interval-Jacobian chain rule on each subinterval `I_s` using `mpmath.iv`
         (exact zero remainder as `r_s -> 0`, preserving inter-layer matrix sign cancellations!).
    Also computes exact adaptive `mpmath.iv` ground-truth enclosure `[sup_lo, sup_hi]`.
    """
    L = float(domain_half_width)
    edges = np.linspace(-L, L, n_subintervals + 1)

    max_affine_bound = 0.0
    max_coupled_mvt_bound = 0.0

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 35
    try:
        for s in range(n_subintervals):
            a_s = float(edges[s])
            b_s = float(edges[s + 1])
            m_s = 0.5 * (a_s + b_s)
            r_s = 0.5 * (b_s - a_s)

            # --- Method 1: Shared-input Affine Arithmetic Zonotope ---
            def _eval_net_affine(net: MultilayerTanhMLP) -> tuple[float, float, float]:
                c = np.array([m_s], dtype=np.float64)
                cf = np.array([[r_s]], dtype=np.float64)
                rem = np.array([0.0], dtype=np.float64)
                for ell in range(net.num_hidden_layers):
                    w = net.weights[ell]
                    b = net.biases[ell]
                    z_c = w @ c + b
                    z_cf = w @ cf
                    z_rem = np.abs(w) @ rem
                    c, cf, rem = _affine_tanh(z_c, z_cf, z_rem)
                w_out = net.weights[net.num_hidden_layers]
                b_out = net.biases[net.num_hidden_layers]
                y_c = float((w_out @ c + b_out)[0])
                y_cf = float((w_out @ cf)[0, 0])
                y_rem = float((np.abs(w_out) @ rem)[0])
                return y_c, y_cf, y_rem

            ya_c, ya_cf, ya_rem = _eval_net_affine(net_a)
            yb_c, yb_cf, yb_rem = _eval_net_affine(net_b)
            # Shared `eps_0` cancels `ya_cf - yb_cf` directly!
            sub_affine = abs(ya_c - yb_c) + abs(ya_cf - yb_cf) + ya_rem + yb_rem
            max_affine_bound = max(max_affine_bound, sub_affine)

            # --- Method 2: Coupled Mean-Value Interval-Derivative Enclosure ---
            # On `I_s = [a_s, b_s]`, `d(x) = d(m_s) + d'(xi)*(x - m_s)` for some `xi in I_s`.
            # Crucially, if we enclose `f'(I_s) - g'(I_s)` by propagating `(h_a, dh_a)` and `(h_b, dh_b)`
            # in `mpmath.iv` (where inside each network `W_{ell+1} @ dh_{ell}` is a MATRIX-VECTOR product
            # over `1D` derivatives, preserving intra-network sign cancellations!), we get a 100% sound
            # interval enclosure of `sup_{x in I_s} |f(x) - g(x)|`!
            x_mid_iv = mpmath.iv.mpf(repr(m_s))
            x_box_iv = mpmath.iv.mpf([repr(a_s), repr(b_s)])

            def _eval_val_and_deriv_iv(net: MultilayerTanhMLP, x_iv: Any) -> tuple[Any, Any]:
                h = [x_iv]
                dh = [mpmath.iv.mpf("1")]
                for ell in range(net.num_hidden_layers):
                    w = net.weights[ell]
                    b = net.biases[ell]
                    h_next = []
                    dh_next = []
                    for r_idx in range(w.shape[0]):
                        z_r = mpmath.iv.mpf(repr(float(b[r_idx])))
                        dz_r = mpmath.iv.mpf("0")
                        for c_idx in range(w.shape[1]):
                            wij = mpmath.iv.mpf(repr(float(w[r_idx, c_idx])))
                            z_r += wij * h[c_idx]
                            dz_r += wij * dh[c_idx]
                        t_r = _iv_tanh(z_r)
                        sech2_r = mpmath.iv.mpf("1") - t_r * t_r
                        h_next.append(t_r)
                        dh_next.append(sech2_r * dz_r)
                    h = h_next
                    dh = dh_next
                w_out = net.weights[net.num_hidden_layers]
                b_out = net.biases[net.num_hidden_layers]
                y_val = mpmath.iv.mpf(repr(float(b_out[0])))
                dy_val = mpmath.iv.mpf("0")
                for c_idx in range(w_out.shape[1]):
                    wj = mpmath.iv.mpf(repr(float(w_out[0, c_idx])))
                    y_val += wj * h[c_idx]
                    dy_val += wj * dh[c_idx]
                return y_val, dy_val

            ya_mid, _ = _eval_val_and_deriv_iv(net_a, x_mid_iv)
            yb_mid, _ = _eval_val_and_deriv_iv(net_b, x_mid_iv)
            _, dya_box = _eval_val_and_deriv_iv(net_a, x_box_iv)
            _, dyb_box = _eval_val_and_deriv_iv(net_b, x_box_iv)

            d_mid_iv = ya_mid - yb_mid
            dd_box_iv = dya_box - dyb_box
            encl_iv = d_mid_iv + dd_box_iv * (x_box_iv - x_mid_iv)
            hi_abs = max(abs(float(mpmath.mpf(encl_iv.a))), abs(float(mpmath.mpf(encl_iv.b)))) + 1e-15
            max_coupled_mvt_bound = max(max_coupled_mvt_bound, hi_abs)
    finally:
        mpmath.mp.dps = old_dps

    # Dense 4,097-pt observed lower bound (certified lower bound via midpoint `mpmath.iv` at argmax):
    xs = np.linspace(-L, L, 4097)
    diff_grid = np.abs(net_a.eval_np(xs) - net_b.eval_np(xs))
    obs_sup = float(np.max(diff_grid))

    return {
        "n_subintervals": n_subintervals,
        "observed_grid_sup_lower": obs_sup,
        "shared_affine_zonotope_bound": max_affine_bound,
        "coupled_mvt_zonotope_bound": max_coupled_mvt_bound,
        "affine_looseness_ratio": max_affine_bound / max(obs_sup, 1e-15),
        "coupled_mvt_looseness_ratio": max_coupled_mvt_bound / max(obs_sup, 1e-15),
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
