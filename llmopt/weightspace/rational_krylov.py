"""Phase E `§7 RATIONAL-KRYLOV-0`: 100% `scipy`-free Rational Krylov & Shifted-Resolvent
Operator Calculus, Fast Banded / 2D-DCT Solvers, Pole-Selection Strategies, Shared-Resolvent
Multi-Query Amortization, Self-Decoding `WRKR` CRC-32 Container, Exact `Q` Verification,
and Identifiable External Poles vs Unidentifiable Internal `O(n)` Operator Gauge.
"""

from __future__ import annotations

from fractions import Fraction
import math
import struct
from typing import Any, Callable
import zlib

import numpy as np

from llmopt.weightspace.krylov_calculus import dct1d_ortho_matrix

_WRKR_MAGIC = b"WRKR"
UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES = 312


# ==============================================================================
# 1. Pure-NumPy Matrix Functions on Small Projected Matrices (`0` scipy)
# ==============================================================================


def expm_small_np(m_mat: np.ndarray) -> np.ndarray:
    """Higham degree-[6/6] Padé scaling-and-squaring matrix exponential (`scipy`-free)."""
    a = np.asarray(m_mat, dtype=np.float64)
    n = a.shape[0]
    eye = np.eye(n, dtype=np.float64)
    norm1 = float(np.linalg.norm(a, ord=1))
    s = max(0, int(math.ceil(math.log2(max(norm1 / 0.5, 1.0)))))
    a_s = a / (2.0**s)
    # Padé [6/6] coefficients:
    c = [
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15840.0,
        1.0 / 665280.0,
    ]
    a2 = a_s @ a_s
    a4 = a2 @ a2
    a6 = a4 @ a2
    u = a_s @ (c[1] * eye + c[3] * a2 + c[5] * a4)
    v = c[0] * eye + c[2] * a2 + c[4] * a4 + c[6] * a6
    r = np.linalg.solve(v - u, v + u)
    for _ in range(s):
        r = r @ r
    return r


def sqrtm_inv_small_np(m_mat: np.ndarray, n_iters: int = 18) -> np.ndarray:
    """Denman-Beavers coupled iteration for `M^{-1/2}` on small nonsingular matrices
    with Re(eig(M)) > 0 (`scipy`-free, quadratic convergence)."""
    a = np.asarray(m_mat, dtype=np.float64)
    n = a.shape[0]
    # Scale by Frobenius norm for immediate quadratic basin entry:
    scale = max(float(np.linalg.norm(a, ord="fro")) / math.sqrt(n), 1e-15)
    y = a / scale
    z = np.eye(n, dtype=np.float64)
    for _ in range(n_iters):
        y_inv = np.linalg.inv(y)
        z_inv = np.linalg.inv(z)
        y_next = 0.5 * (y + z_inv)
        z_next = 0.5 * (z + y_inv)
        if float(np.linalg.norm(z_next - z, ord="fro")) <= 1e-14 * max(float(np.linalg.norm(z_next)), 1.0):
            z = z_next
            break
        y, z = y_next, z_next
    return z / math.sqrt(scale)


def apply_matrix_func_projected(a_proj: np.ndarray, func_kind: str, param: float, is_spd: bool) -> np.ndarray:
    """Evaluate `f(A_m) e_1` on projected `(m_dim x m_dim)` matrix `A_m`."""
    k = a_proj.shape[0]
    e1 = np.zeros(k, dtype=np.float64)
    e1[0] = 1.0
    if func_kind == "resolvent":
        # (A_m + mu * I)^{-1} e_1
        return np.linalg.solve(a_proj + float(param) * np.eye(k), e1)
    if is_spd:
        evals, evecs = np.linalg.eigh(0.5 * (a_proj + a_proj.T))
        evals_pos = np.maximum(evals, 1e-15)
        if func_kind == "exp_minus_t":
            f_ev = np.exp(-float(param) * evals_pos)
        elif func_kind == "inv_sqrt":
            f_ev = 1.0 / np.sqrt(evals_pos)
        else:
            raise ValueError(f"Unknown func_kind {func_kind}")
        return evecs @ (f_ev * (evecs.T @ e1))
    # Nonnormal projected matrix:
    if func_kind == "exp_minus_t":
        return expm_small_np(-float(param) * a_proj) @ e1
    if func_kind == "inv_sqrt":
        return sqrtm_inv_small_np(a_proj) @ e1
    raise ValueError(f"Unknown func_kind {func_kind}")


# ==============================================================================
# 2. Fast O(n) Tridiagonal / Banded & O(n log n) 2D-DCT Shifted Solvers
# ==============================================================================


def solve_tridiag_thomas_np(sub: np.ndarray, diag: np.ndarray, sup: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact O(n) Thomas algorithm for general nonsingular tridiagonal systems (`scipy`-free)."""
    n = len(diag)
    c_p = np.empty(n - 1, dtype=np.float64)
    d_p = np.empty(n, dtype=np.float64)
    b0 = float(diag[0])
    c_p[0] = float(sup[0]) / b0
    d_p[0] = float(rhs[0]) / b0
    for i in range(1, n):
        ai = float(sub[i - 1])
        denom = float(diag[i]) - ai * c_p[i - 1]
        if i < n - 1:
            c_p[i] = float(sup[i]) / denom
        d_p[i] = (float(rhs[i]) - ai * d_p[i - 1]) / denom
    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d_p[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_p[i] - c_p[i] * x[i + 1]
    return x


def solve_pentadiag_spd_np(d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact O(n) LDL^T banded solver for symmetric pentadiagonal SPD systems with main
    diagonal `d0 (n,)`, first off-diagonal `d1 (n-1,)`, second off-diagonal `d2 (n-2,)`."""
    n = len(d0)
    diag_d = np.empty(n, dtype=np.float64)
    l1 = np.zeros(n - 1, dtype=np.float64)
    l2 = np.zeros(max(n - 2, 0), dtype=np.float64)

    for i in range(n):
        val = float(d0[i])
        if i >= 1:
            val -= (l1[i - 1] ** 2) * diag_d[i - 1]
        if i >= 2:
            val -= (l2[i - 2] ** 2) * diag_d[i - 2]
        diag_d[i] = val
        if i + 1 < n:
            s1 = float(d1[i])
            if i >= 1:
                s1 -= l2[i - 1] * l1[i - 1] * diag_d[i - 1]
            l1[i] = s1 / diag_d[i]
        if i + 2 < n:
            l2[i] = float(d2[i]) / diag_d[i]

    # Forward substitution L y = rhs:
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = float(rhs[i])
        if i >= 1:
            v -= l1[i - 1] * y[i - 1]
        if i >= 2:
            v -= l2[i - 2] * y[i - 2]
        y[i] = v
    # Diagonal scaling + backward L^T x = D^{-1} y:
    x = y / diag_d
    for i in range(n - 1, -1, -1):
        v = x[i]
        if i + 1 < n:
            v -= l1[i] * x[i + 1]
        if i + 2 < n:
            v -= l2[i] * x[i + 2]
        x[i] = v
    return x


class StructuredOperatorFixture:
    """Unified structured operator wrapper exposing fast `matvec`, fast `shifted_solve(rhs, mu)`
    for `(A + mu * I) x = rhs` (`mu > -lambda_min`), spectral bounds, and compact byte metadata."""

    def __init__(
        self,
        name: str,
        n_dim: int,
        is_spd: bool,
        matvec_fn: Callable[[np.ndarray], np.ndarray],
        shifted_solve_fn: Callable[[np.ndarray, float], np.ndarray],
        dense_mat: np.ndarray,
        lam_min: float,
        lam_max: float,
        generator_bytes: int,
        solver_desc: str,
    ) -> None:
        self.name = name
        self.n_dim = n_dim
        self.is_spd = is_spd
        self.matvec = matvec_fn
        self.shifted_solve = shifted_solve_fn
        self.dense_mat = dense_mat
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.generator_bytes = generator_bytes
        self.solver_desc = solver_desc


def build_rational_krylov_operator_fixtures(n_dim: int = 256) -> dict[str, StructuredOperatorFixture]:
    """Construct all 6 §7 operator fixtures (5 SPD + 1 nonnormal convection-diffusion control)."""
    fixtures: dict[str, StructuredOperatorFixture] = {}

    # 1. Diagonal ill-conditioned SPD (`kappa = 10^4`, log-spaced in `[1, 10^4]`):
    d_ill = np.geomspace(1.0, 1.0e4, n_dim)
    fixtures["F1_Diag_IllCond_1e4"] = StructuredOperatorFixture(
        name="F1_Diag_IllCond_1e4",
        n_dim=n_dim,
        is_spd=True,
        matvec_fn=lambda v, d=d_ill: d * v,
        shifted_solve_fn=lambda r, mu, d=d_ill: r / (d + mu),
        dense_mat=np.diag(d_ill),
        lam_min=1.0,
        lam_max=1.0e4,
        generator_bytes=52,
        solver_desc="O(n) diagonal vector division",
    )

    # 2. Diagonal clustered + separated outlier spectrum (`3` clusters `[0.5..1.5]`, `[20..30]`, `[800..1000]`):
    n1 = n_dim // 2
    n2 = n_dim // 4
    n3 = n_dim - n1 - n2
    d_clust = np.concatenate([np.linspace(0.5, 1.5, n1), np.linspace(20.0, 30.0, n2), np.linspace(800.0, 1000.0, n3)])
    fixtures["F2_Diag_ClusteredOutliers"] = StructuredOperatorFixture(
        name="F2_Diag_ClusteredOutliers",
        n_dim=n_dim,
        is_spd=True,
        matvec_fn=lambda v, d=d_clust: d * v,
        shifted_solve_fn=lambda r, mu, d=d_clust: r / (d + mu),
        dense_mat=np.diag(d_clust),
        lam_min=0.5,
        lam_max=1000.0,
        generator_bytes=64,
        solver_desc="O(n) diagonal vector division",
    )

    # 3. 1D Discrete Dirichlet Laplacian `L_1D = h^{-2} tridiag(-1, 2, -1)` (`h = 1/(n+1)`):
    h_inv2 = float((n_dim + 1) ** 2)
    d0_1d = np.full(n_dim, 2.0 * h_inv2)
    off_1d = np.full(n_dim - 1, -1.0 * h_inv2)
    dense_1d = np.diag(d0_1d) + np.diag(off_1d, 1) + np.diag(off_1d, -1)
    ev_1d = 2.0 * h_inv2 * (1.0 - np.cos(np.pi * np.arange(1, n_dim + 1) / (n_dim + 1)))

    def _mv_1d(v: np.ndarray) -> np.ndarray:
        out = d0_1d * v
        out[:-1] += off_1d * v[1:]
        out[1:] += off_1d * v[:-1]
        return out

    fixtures["F3_Laplacian_1D_Tridiag"] = StructuredOperatorFixture(
        name="F3_Laplacian_1D_Tridiag",
        n_dim=n_dim,
        is_spd=True,
        matvec_fn=_mv_1d,
        shifted_solve_fn=lambda r, mu: solve_tridiag_thomas_np(off_1d, d0_1d + mu, off_1d, r),
        dense_mat=dense_1d,
        lam_min=float(ev_1d[0]),
        lam_max=float(ev_1d[-1]),
        generator_bytes=48,
        solver_desc="O(n) Thomas tridiagonal solver",
    )

    # 4. 2D Discrete Laplacian on `16 x 16` (`n = 256`) with fast 2D Sine-DST spectral shifted solver:
    g_sz = int(round(math.sqrt(n_dim)))
    assert g_sz * g_sz == n_dim
    h2_inv2 = float((g_sz + 1) ** 2)
    k_idx = np.arange(1, g_sz + 1, dtype=np.float64)
    # Orthonormal 1D Discrete Sine Transform (DST-I) eigenbasis of 1D Dirichlet Laplacian:
    s1d = np.sqrt(2.0 / (g_sz + 1)) * np.sin(np.pi * np.outer(k_idx, k_idx) / (g_sz + 1))
    ev_g = 2.0 * h2_inv2 * (1.0 - np.cos(np.pi * k_idx / (g_sz + 1)))
    ev_2d_grid = ev_g[:, None] + ev_g[None, :]  # [16, 16]
    t1 = np.diag(np.full(g_sz, 2.0 * h2_inv2)) + np.diag(np.full(g_sz - 1, -h2_inv2), 1) + np.diag(np.full(g_sz - 1, -h2_inv2), -1)
    dense_2d = np.kron(np.eye(g_sz), t1) + np.kron(t1, np.eye(g_sz))

    def _mv_2d(v: np.ndarray) -> np.ndarray:
        u = v.reshape(g_sz, g_sz)
        out = 4.0 * h2_inv2 * u.copy()
        out[:-1, :] -= h2_inv2 * u[1:, :]
        out[1:, :] -= h2_inv2 * u[:-1, :]
        out[:, :-1] -= h2_inv2 * u[:, 1:]
        out[:, 1:] -= h2_inv2 * u[:, :-1]
        return out.ravel()

    def _solve_2d(r: np.ndarray, mu: float) -> np.ndarray:
        u = r.reshape(g_sz, g_sz)
        u_hat = s1d @ u @ s1d.T
        u_sol = s1d @ (u_hat / (ev_2d_grid + mu)) @ s1d.T
        return u_sol.ravel()

    fixtures["F4_Laplacian_2D_16x16"] = StructuredOperatorFixture(
        name="F4_Laplacian_2D_16x16",
        n_dim=n_dim,
        is_spd=True,
        matvec_fn=_mv_2d,
        shifted_solve_fn=_solve_2d,
        dense_mat=dense_2d,
        lam_min=float(np.min(ev_2d_grid)),
        lam_max=float(np.max(ev_2d_grid)),
        generator_bytes=56,
        solver_desc="Fast Kronecker 2D DST spectral solver",
    )

    # 5. Banded Pentadiagonal Biharmonic-like SPD (`1 + 6 I - 4 B_1 + B_2` scaled):
    scale_p = 250.0
    d0_p = np.full(n_dim, 1.0 + 6.0 * scale_p)
    d1_p = np.full(n_dim - 1, -4.0 * scale_p)
    d2_p = np.full(n_dim - 2, 1.0 * scale_p)
    dense_p = (
        np.diag(d0_p)
        + np.diag(d1_p, 1)
        + np.diag(d1_p, -1)
        + np.diag(d2_p, 2)
        + np.diag(d2_p, -2)
    )
    ev_p = np.linalg.eigvalsh(dense_p)

    def _mv_p(v: np.ndarray) -> np.ndarray:
        out = d0_p * v
        out[:-1] += d1_p * v[1:]
        out[1:] += d1_p * v[:-1]
        out[:-2] += d2_p * v[2:]
        out[2:] += d2_p * v[:-2]
        return out

    fixtures["F5_Banded_Pentadiag_SPD"] = StructuredOperatorFixture(
        name="F5_Banded_Pentadiag_SPD",
        n_dim=n_dim,
        is_spd=True,
        matvec_fn=_mv_p,
        shifted_solve_fn=lambda r, mu: solve_pentadiag_spd_np(d0_p + mu, d1_p, d2_p, r),
        dense_mat=dense_p,
        lam_min=float(ev_p[0]),
        lam_max=float(ev_p[-1]),
        generator_bytes=54,
        solver_desc="O(n) banded LDL^T pentadiagonal solver",
    )

    # 6. Nonnormal Convection-Diffusion Operator `A_nn = L_1D + Pe * D_1` (`A^T A != A A^T`):
    conv = 0.65 * float(n_dim + 1) * 18.0
    sub_nn = np.full(n_dim - 1, -h_inv2 - conv)
    sup_nn = np.full(n_dim - 1, -h_inv2 + conv)
    dense_nn = np.diag(d0_1d) + np.diag(sup_nn, 1) + np.diag(sub_nn, -1)
    ev_nn = np.linalg.eigvals(dense_nn)

    def _mv_nn(v: np.ndarray) -> np.ndarray:
        out = d0_1d * v
        out[:-1] += sup_nn * v[1:]
        out[1:] += sub_nn * v[:-1]
        return out

    fixtures["F6_Nonnormal_ConvectionDiffusion"] = StructuredOperatorFixture(
        name="F6_Nonnormal_ConvectionDiffusion",
        n_dim=n_dim,
        is_spd=False,
        matvec_fn=_mv_nn,
        shifted_solve_fn=lambda r, mu: solve_tridiag_thomas_np(sub_nn, d0_1d + mu, sup_nn, r),
        dense_mat=dense_nn,
        lam_min=float(np.min(np.real(ev_nn))),
        lam_max=float(np.max(np.abs(ev_nn))),
        generator_bytes=58,
        solver_desc="O(n) nonsymmetric Thomas tridiagonal solver",
    )
    return fixtures


# ==============================================================================
# 3. Polynomial Krylov, CG, Chebyshev, & Rational Krylov Solvers + Pole Selectors
# ==============================================================================


def polynomial_krylov_arnoldi_eval(
    op: StructuredOperatorFixture,
    b: np.ndarray,
    m_deg: int,
    func_kind: str,
    param: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Doubly-reorthogonalized Lanczos/Arnoldi polynomial Krylov approximation `||b|| V_m f(A_m) e_1`."""
    n = len(b)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros_like(b), {"subspace_dim": 0, "op_apps": 0}
    v_mat = np.zeros((n, m_deg + 1), dtype=np.float64)
    v_mat[:, 0] = b / bnorm
    k_eff = m_deg + 1
    for j in range(m_deg):
        w = op.matvec(v_mat[:, j])
        for _ in range(2):
            w = w - v_mat[:, : j + 1] @ (v_mat[:, : j + 1].T @ w)
        nw = float(np.linalg.norm(w))
        if nw < 1e-13:
            k_eff = j + 1
            break
        v_mat[:, j + 1] = w / nw
    v_basis = v_mat[:, :k_eff]
    av = np.column_stack([op.matvec(v_basis[:, i]) for i in range(k_eff)])
    a_proj = v_basis.T @ av
    y_small = apply_matrix_func_projected(a_proj, func_kind, param, op.is_spd)
    u_approx = bnorm * (v_basis @ y_small)
    return u_approx, {
        "subspace_dim": k_eff,
        "op_apps": m_deg + k_eff,
        "peak_workspace_bytes": int(v_basis.nbytes + av.nbytes),
    }


def chebyshev_operator_func_eval(
    op: StructuredOperatorFixture,
    b: np.ndarray,
    m_deg: int,
    func_kind: str,
    param: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """3-term Chebyshev operator recurrence mapping `[lam_min, lam_max] -> [-1, 1]` (`O(1)` vectors!)."""
    a_lo, a_hi = op.lam_min, op.lam_max
    mid = 0.5 * (a_hi + a_lo)
    rad = max(0.5 * (a_hi - a_lo), 1e-12)
    # Fit Chebyshev coefficients on 128 Gauss-Chebyshev nodes:
    k_gc = np.arange(1, 129, dtype=np.float64)
    u_gc = np.cos((2.0 * k_gc - 1.0) * math.pi / 256.0)
    lam_gc = mid + rad * u_gc
    if func_kind == "exp_minus_t":
        f_gc = np.exp(-float(param) * lam_gc)
    elif func_kind == "resolvent":
        f_gc = 1.0 / (lam_gc + float(param))
    elif func_kind == "inv_sqrt":
        f_gc = 1.0 / np.sqrt(lam_gc)
    else:
        raise ValueError(func_kind)
    v_gc = np.polynomial.chebyshev.chebvander(u_gc, m_deg)
    coeffs = np.array(
        [
            float(np.sum(f_gc * v_gc[:, j]) * (1.0 / 128.0 if j == 0 else 2.0 / 128.0))
            for j in range(m_deg + 1)
        ],
        dtype=np.float64,
    )

    # Clenshaw 3-term recurrence on scaled operator `S v = (A v - mid * v) / rad`:
    def _s_mv(v: np.ndarray) -> np.ndarray:
        return (op.matvec(v) - mid * v) / rad

    if m_deg == 0:
        return coeffs[0] * b, {"op_apps": 0, "peak_workspace_bytes": int(3 * b.nbytes)}
    b_kp1 = np.zeros_like(b)
    b_kp2 = np.zeros_like(b)
    for k in range(m_deg, 0, -1):
        b_k = coeffs[k] * b + 2.0 * _s_mv(b_kp1) - b_kp2
        b_kp2, b_kp1 = b_kp1, b_k
    out = coeffs[0] * b + _s_mv(b_kp1) - b_kp2
    return out, {
        "op_apps": m_deg,
        "peak_workspace_bytes": int(4 * b.nbytes),
        "cheb_coeffs": coeffs,
    }


def cg_shifted_solve_np(
    op: StructuredOperatorFixture,
    b: np.ndarray,
    mu: float,
    max_iters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standard O(1)-memory Conjugate Gradient on `(A + mu * I) u = b`."""
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs_old = float(np.dot(r, r))
    steps_run = 0
    for _ in range(max_iters):
        if math.sqrt(rs_old) <= 1e-13 * max(float(np.linalg.norm(b)), 1.0):
            break
        ap = op.matvec(p) + mu * p
        p_ap = float(np.dot(p, ap))
        if abs(p_ap) < 1e-30:
            break
        alpha = rs_old / p_ap
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = float(np.dot(r, r))
        steps_run += 1
        if math.sqrt(rs_new) <= 1e-13 * max(float(np.linalg.norm(b)), 1.0):
            rs_old = rs_new
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x, {"cg_iters": steps_run, "final_residual_l2": math.sqrt(max(rs_old, 0.0)), "peak_workspace_bytes": int(4 * b.nbytes)}


def select_rational_poles_mu(
    strategy: str,
    m_poles: int,
    lam_min: float,
    lam_max: float,
    func_kind: str = "exp_minus_t",
    param: float = 0.05,
) -> np.ndarray:
    """Return `m_poles` positive shifts `mu_j > 0` (corresponding to poles `sigma_j = -mu_j < 0`
    strictly outside `[lam_min, lam_max] subset (0, inf)`)."""
    if m_poles <= 0:
        return np.zeros(0, dtype=np.float64)
    if strategy == "uniform_spectral":
        return np.linspace(lam_min, lam_max, m_poles)
    if strategy == "log_geometric_spectral":
        # Zolotarev-like log-equidistant shifts across [lam_min, lam_max] for Stieltjes / A^{-1/2} / diffusion:
        idx = (np.arange(m_poles, dtype=np.float64) + 0.5) / float(m_poles)
        return lam_min * ((lam_max / max(lam_min, 1e-12)) ** idx)
    if strategy == "repeated_single_pole":
        mu0 = math.sqrt(max(lam_min, 1e-12) * lam_max)
        return np.full(m_poles, mu0, dtype=np.float64)
    if strategy == "perturbed_misplaced_negctrl":
        # Deliberately poorly placed shifts far above the active spectrum:
        return np.linspace(15.0 * lam_max, 60.0 * lam_max, m_poles)
    if strategy == "oracle_target_tuned":
        if func_kind == "resolvent":
            # Exact target shift included!
            base = np.geomspace(max(lam_min, 1e-6), lam_max, max(m_poles, 1))
            base[0] = float(param)
            return base
        if func_kind == "exp_minus_t":
            # Concentrated near the active diffusion cutoff `1 / t`:
            scale_t = 1.0 / max(float(param), 1e-6)
            lo = max(0.15 * lam_min, 0.05 * scale_t)
            hi = min(4.0 * lam_max, 25.0 * scale_t)
            if hi <= lo:
                hi = 10.0 * lo
            return np.geomspace(lo, hi, m_poles)
        return np.geomspace(max(0.5 * lam_min, 1e-6), 1.5 * lam_max, m_poles)
    raise ValueError(f"Unknown pole strategy: {strategy}")


def rational_krylov_arnoldi_eval(
    op: StructuredOperatorFixture,
    b: np.ndarray,
    poles_mu: np.ndarray,
    func_kind: str,
    param: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rational Arnoldi building orthonormal basis `V_m` for `q(A)^{-1} K_m(A, b)`
    using fast shifted solves `(A + mu_j I) w_j = v_{j-1}`."""
    n = len(b)
    m = len(poles_mu)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros_like(b), {"subspace_dim": 0, "shifted_solves": 0}

    v_mat = np.zeros((n, m + 1), dtype=np.float64)
    v_mat[:, 0] = b / bnorm
    k_eff = m + 1
    max_solve_res = 0.0
    max_shifted_cond_est = 1.0

    for j in range(m):
        mu_j = float(poles_mu[j])
        rhs_j = v_mat[:, j]
        w_raw = op.shifted_solve(rhs_j, mu_j)
        # Track linear-system residual `||(A + mu_j I) w_raw - rhs_j||_2`:
        res_j = float(np.linalg.norm((op.matvec(w_raw) + mu_j * w_raw) - rhs_j))
        max_solve_res = max(max_solve_res, res_j)
        cond_j = (op.lam_max + mu_j) / max(op.lam_min + mu_j, 1e-12)
        max_shifted_cond_est = max(max_shifted_cond_est, cond_j)

        w = w_raw.copy()
        for _ in range(2):
            w = w - v_mat[:, : j + 1] @ (v_mat[:, : j + 1].T @ w)
        nw = float(np.linalg.norm(w))
        if nw < 1e-13:
            k_eff = j + 1
            break
        v_mat[:, j + 1] = w / nw

    v_basis = v_mat[:, :k_eff]
    av = np.column_stack([op.matvec(v_basis[:, i]) for i in range(k_eff)])
    a_proj = v_basis.T @ av
    y_small = apply_matrix_func_projected(a_proj, func_kind, param, op.is_spd)
    u_approx = bnorm * (v_basis @ y_small)

    return u_approx, {
        "subspace_dim": k_eff,
        "shifted_solves": k_eff - 1,
        "op_matvecs_for_projection": k_eff,
        "max_shifted_solve_residual_l2": max_solve_res,
        "max_shifted_system_cond": max_shifted_cond_est,
        "peak_workspace_bytes": int(v_basis.nbytes + av.nbytes),
        "projected_weights": bnorm * y_small,
        "v_basis": v_basis,
        "a_proj": a_proj,
    }


def adaptive_greedy_rational_krylov_eval(
    op: StructuredOperatorFixture,
    b: np.ndarray,
    m_poles: int,
    func_kind: str,
    param: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Residual-guided adaptive pole selection (RKFIT/greedy spectral surrogate):
    starts from 1 midpoint shift and iteratively selects `mu_{j+1}` from a 32-point
    candidate grid where the rational interpolant matching previous Ritz values/poles
    has maximum scalar surrogate residual `|f(lam) - r_j(lam)|`, without knowing internal
    eigenvalue clusters."""
    cand_grid = np.geomspace(max(0.25 * op.lam_min, 1e-4), 2.0 * op.lam_max, 36)
    lam_probe = np.geomspace(max(0.5 * op.lam_min, 1e-4), op.lam_max, 96)
    if func_kind == "exp_minus_t":
        f_probe = np.exp(-float(param) * lam_probe)
    elif func_kind == "resolvent":
        f_probe = 1.0 / (lam_probe + float(param))
    else:
        f_probe = 1.0 / np.sqrt(lam_probe)

    chosen_mus: list[float] = [math.sqrt(max(op.lam_min, 1e-4) * op.lam_max)]
    while len(chosen_mus) < m_poles:
        # Fit scalar rational basis `{1, 1/(lam + mu_1), ..., 1/(lam + mu_k)}` on `lam_probe`:
        cols = [np.ones_like(lam_probe)] + [1.0 / (lam_probe + mu) for mu in chosen_mus]
        phi = np.column_stack(cols)
        c_ls, _, _, _ = np.linalg.lstsq(phi, f_probe, rcond=None)
        err = np.abs(f_probe - phi @ c_ls)
        lam_worst = float(lam_probe[int(np.argmax(err))])
        # Pick unused candidate shift nearest to `lam_worst`:
        dists = np.abs(cand_grid - lam_worst)
        for mu_used in chosen_mus:
            dists = np.where(np.abs(cand_grid - mu_used) < 1e-8 * max(mu_used, 1.0), 1e30, dists)
        mu_next = float(cand_grid[int(np.argmin(dists))])
        chosen_mus.append(mu_next)

    poles_arr = np.array(chosen_mus[:m_poles], dtype=np.float64)
    u_approx, stats = rational_krylov_arnoldi_eval(op, b, poles_arr, func_kind, param)
    return u_approx, poles_arr, stats


# ==============================================================================
# 4. Self-Decoding `WRKR` CRC-32 Rational Krylov Container
# ==============================================================================


def encode_rational_krylov_container(
    op_id: int,
    init_id: int,
    n_dim: int,
    poles_mu: np.ndarray,
    weights_proj: np.ndarray,
    *,
    pole_bits: int = 32,
    weight_bits: int = 16,
) -> tuple[bytes, dict[str, int]]:
    """Serialize `(op_id, init_id, n_dim, poles_mu, weights_proj)` into a self-contained
    CRC-32 container `WRKR`:
      Header (`14 B`): `<4sBBBBHHH` = `"WRKR"`, `ver=1`, `op_id`, `init_id`,
      `flags = (pole_bits == 16) | ((weight_bits == 16) << 1)`, `n_dim`, `m_poles`, `k_weights`."""
    poles = np.asarray(poles_mu, dtype=np.float64).ravel()
    weights = np.asarray(weights_proj, dtype=np.float64).ravel()
    use_p16 = pole_bits == 16
    use_w16 = weight_bits == 16
    flags = (1 if use_p16 else 0) | ((1 if use_w16 else 0) << 1)
    hdr = struct.pack("<4sBBBBHHH", _WRKR_MAGIC, 1, op_id, init_id, flags, n_dim, len(poles), len(weights))

    fp16_overflow_cnt = int(np.sum(np.abs(poles) > 65504.0)) if use_p16 else 0
    if use_p16:
        pole_bytes = np.clip(poles, -65504.0, 65504.0).astype(np.float16).tobytes()
    else:
        pole_bytes = poles.astype(np.float32).tobytes()

    if use_w16:
        w_scale = max(float(np.max(np.abs(weights))), 1e-30) if len(weights) else 1.0
        q_w = np.clip(np.round((weights / w_scale) * 32767.0), -32767, 32767).astype(np.int16)
        weight_bytes = struct.pack("<f", w_scale) + q_w.tobytes()
    else:
        weight_bytes = weights.astype(np.float32).tobytes()

    body = hdr + pole_bytes + weight_bytes
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = body + struct.pack("<I", crc)
    return full, {
        "header_and_crc_bytes": len(hdr) + 4,
        "poles_bytes": len(pole_bytes),
        "weights_bytes": len(weight_bytes),
        "total_container_bytes": len(full),
        "fp16_pole_overflow_clamped_count": fp16_overflow_cnt,
        "unamortized_solver_dependency_bytes": UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES,
    }


def decode_rational_krylov_container(blob: bytes) -> dict[str, Any]:
    """Verify IEEE CRC-32 and decode `WRKR` container back to `(poles_mu, weights_proj)`."""
    if len(blob) < 18 or blob[:4] != _WRKR_MAGIC:
        raise ValueError("Invalid WRKR header")
    exp_crc = struct.unpack("<I", blob[-4:])[0]
    act_crc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    if exp_crc != act_crc:
        raise ValueError("WRKR CRC-32 mismatch")
    _, ver, op_id, init_id, flags, n_dim, m_poles, k_weights = struct.unpack("<4sBBBBHHH", blob[:14])
    assert ver == 1
    use_p16 = bool(flags & 1)
    use_w16 = bool(flags & 2)
    pos = 14
    p_len = (2 if use_p16 else 4) * m_poles
    poles = np.frombuffer(blob[pos : pos + p_len], dtype=np.float16 if use_p16 else np.float32).astype(np.float64)
    pos += p_len
    if use_w16:
        (w_scale,) = struct.unpack("<f", blob[pos : pos + 4])
        pos += 4
        q_w = np.frombuffer(blob[pos : pos + 2 * k_weights], dtype=np.int16).astype(np.float64)
        weights = (q_w / 32767.0) * float(w_scale)
        pos += 2 * k_weights
    else:
        weights = np.frombuffer(blob[pos : pos + 4 * k_weights], dtype=np.float32).astype(np.float64)
        pos += 4 * k_weights
    assert pos == len(blob) - 4
    return {
        "op_id": op_id,
        "init_id": init_id,
        "n_dim": n_dim,
        "poles_mu": poles,
        "weights_proj": weights,
    }


# ==============================================================================
# 5. Exact Rational `Q` Resolvent Verification & Blind 2-Mode Pole Identification
# ==============================================================================


def verify_exact_rational_spd_resolvent_and_enclosure() -> dict[str, Any]:
    """Exact `Fraction` verification on a 4x4 tridiagonal SPD matrix `A` over `Q`:
      1. Partial-fraction resolvent identity `(A + mu1 I)^{-1} (A + mu2 I)^{-1} b == ((A + mu1 I)^{-1} - (A + mu2 I)^{-1}) b / (mu2 - mu1)` (`0/1` exact discrepancy).
      2. Certified SPD spectral bound `||(A + mu I)^{-1} b||_2 <= ||b||_2 / (lam_min(A) + mu)`."""
    n = 4
    # A = tridiag(-1, 3, -1), strictly diagonally dominant SPD (`lam_min >= 1` by Gershgorin!):
    a_q = [[Fraction(0, 1) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        a_q[i][i] = Fraction(3, 1)
        if i > 0:
            a_q[i][i - 1] = Fraction(-1, 1)
        if i + 1 < n:
            a_q[i][i + 1] = Fraction(-1, 1)
    b_q = [Fraction(1, 1), Fraction(-1, 2), Fraction(2, 3), Fraction(1, 4)]

    def _solve_q(mu: Fraction, rhs: list[Fraction]) -> list[Fraction]:
        aug = [
            [(a_q[r][c] + (mu if r == c else Fraction(0, 1))) for c in range(n)] + [rhs[r]]
            for r in range(n)
        ]
        for col in range(n):
            piv = next(r for r in range(col, n) if aug[r][col] != 0)
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            aug[col] = [v / pv for v in aug[col]]
            for r in range(n):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(n + 1)]
        return [aug[r][n] for r in range(n)]

    mu1, mu2 = Fraction(1, 2), Fraction(5, 2)
    u1 = _solve_q(mu1, b_q)
    u2 = _solve_q(mu2, b_q)
    u12_prod = _solve_q(mu1, u2)
    u12_pf = [(u1[i] - u2[i]) / (mu2 - mu1) for i in range(n)]
    exact_resolvent_identity = u12_prod == u12_pf

    # Verify spectral norm enclosure against Gershgorin lower bound `lam_min >= 3 - 2 = 1`:
    u1_l2 = math.sqrt(sum(float(v) ** 2 for v in u1))
    b_l2 = math.sqrt(sum(float(v) ** 2 for v in b_q))
    gersh_upper_bound = b_l2 / float(Fraction(1, 1) + mu1)

    return {
        "exact_first_resolvent_identity_over_Q": bool(exact_resolvent_identity),
        "gershgorin_lam_min_lower_bound": 1.0,
        "observed_resolvent_l2_norm": round(u1_l2, 8),
        "certified_spectral_l2_upper_bound": round(gersh_upper_bound, 8),
        "enclosure_sound": bool(u1_l2 <= gersh_upper_bound),
        "dct_helper_ready": dct1d_ortho_matrix(8).shape == (8, 8),
    }


def identify_poles_from_scalar_trajectory_vs_gauge_nonuniqueness() -> dict[str, Any]:
    """Blindly recover poles/decay rates `{lam_1, lam_2}` and spectral weights `{w_1, w_2}`
    from equispaced scalar trajectory observations `y_k = b^T exp(-k * dt * A) b` via
    Prony / Hankel pencil (`scipy`-free), while proving constructively that an arbitrary
    orthogonal similarity `A_tilde = Q A Q^T, b_tilde = Q b` produces `0.0` observation
    difference (`||A_tilde - A||_F >> 0`): input-output poles are identifiable, unique
    internal matrix entries are NOT!"""
    dt = 0.1
    # True 4x4 SPD operator with 2 active excited eigenvalues `{1.5, 6.0}` and 2 dark modes `{2.5, 11.0}`:
    evals_true = np.array([1.5, 6.0, 2.5, 11.0], dtype=np.float64)
    a_diag = np.diag(evals_true)
    b_true = np.array([math.sqrt(0.7), math.sqrt(0.3), 0.0, 0.0], dtype=np.float64)  # dark modes unexcited!

    # Orthogonal similarity twin `Q A Q^T` (`Q != I`):
    rng = np.random.default_rng(20261208)
    q_orth, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    a_conj = q_orth @ a_diag @ q_orth.T
    b_conj = q_orth @ b_true

    k_steps = np.arange(8, dtype=np.float64)
    y_obs_diag = np.array([float(b_true.T @ expm_small_np(-k * dt * a_diag) @ b_true) for k in k_steps])
    y_obs_conj = np.array([float(b_conj.T @ expm_small_np(-k * dt * a_conj) @ b_conj) for k in k_steps])
    traj_diff = float(np.max(np.abs(y_obs_diag - y_obs_conj)))
    internal_matrix_frob_diff = float(np.linalg.norm(a_conj - a_diag, ord="fro"))

    # Prony 2-term exponential identification from `y_0 .. y_3` (`4` observations!):
    # `y_{k+2} + p_1 y_{k+1} + p_0 y_k = 0`
    h_mat = np.array([[y_obs_diag[0], y_obs_diag[1]], [y_obs_diag[1], y_obs_diag[2]]], dtype=np.float64)
    rhs_p = -np.array([y_obs_diag[2], y_obs_diag[3]], dtype=np.float64)
    p0, p1 = np.linalg.solve(h_mat, rhs_p)
    z_roots = np.roots([1.0, p1, p0])
    lam_rec = np.sort(-np.log(np.real(z_roots)) / dt)
    v_prony = np.column_stack([np.exp(-lam_rec[0] * k_steps * dt), np.exp(-lam_rec[1] * k_steps * dt)])
    weights_rec, _, _, _ = np.linalg.lstsq(v_prony, y_obs_diag, rcond=None)

    return {
        "excited_true_poles": [1.5, 6.0],
        "unexcited_dark_eigenvalues": [2.5, 11.0],
        "recovered_poles_from_4_samples": [round(float(v), 10) for v in lam_rec],
        "recovered_weights": [round(float(w), 10) for w in weights_rec],
        "pole_recovery_max_abs_err": float(np.max(np.abs(lam_rec - np.array([1.5, 6.0])))),
        "orthogonal_twin_trajectory_max_diff": traj_diff,
        "orthogonal_twin_internal_matrix_frob_diff": round(internal_matrix_frob_diff, 6),
        "dark_modes_recoverable_from_b_trajectory": False,
    }
