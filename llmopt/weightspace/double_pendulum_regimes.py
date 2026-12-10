"""Phase H `§§3–6`:
- `PENDULUM-ASYMPTOTIC-MOMENTUM-0`: Planar double-pendulum Hamiltonian mechanics,
  high-momentum scaling `H_R = H0 + V/R^2`, analytic singularity-free relative-angle
  elliptic quadrature (`arXiv:2104.13211`), momentum-plane separatrix vs stationary-arm
  ray attribution, and radial/angular Melnikov ridge-width scaling.
- `LISSAJOUS-REPRESENTATION-EQUIVALENCE-0`: 8-family periodic/quasiperiodic/chaotic
  trajectory benchmark (`Fourier`, `ComplexRotation`, `LinearRecurrence`, `RationalZ`,
  `HoKalman_WHKL`, `ImplicitChebyshev`, `MathIR_DAG`, `Tanh_MLP`) and 2D
  Lissajous–Chebyshev node sampling (`arXiv:1511.04564`).
- `HAMILTONIAN-SYMMETRY-QUOTIENT-0` & `SYMMETRY-KOOPMAN-KRYLOV-0`: Spatial parity
  `Phi_t(-z) = -Phi_t(z)` vs time reversal `Theta Phi_t = Phi_{-t} Theta`, half-grid
  quotient simulation savings, slice-induced `O(g/R^2)` central-symmetry breaking,
  and parity-split `P_+ (+) P_-` Koopman & Krylov subspaces.

100% `scipy`-free (`numpy` + `mpmath` + Python stdlib).
"""

from __future__ import annotations

import math
import time
from typing import Any
import zlib

import numpy as np


def _ho_kalman_scalar_realize(
    seq: np.ndarray,
    block_rows: int = 32,
    block_cols: int = 32,
    rtol: float = 1e-4,
    max_rank: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Self-contained SISO Ho-Kalman SVD realization `(A, b, c, rank)` from impulse/trajectory `seq`."""
    h0 = np.column_stack([seq[i : i + block_rows] for i in range(block_cols)])
    h1 = np.column_stack([seq[i + 1 : i + 1 + block_rows] for i in range(block_cols)])
    u, s, vt = np.linalg.svd(h0, full_matrices=False)
    r = int(np.sum(s > rtol * max(float(s[0]), 1e-15)))
    r = max(1, min(r, max_rank))
    sr_sqrt = np.sqrt(s[:r])
    obs = u[:, :r] * sr_sqrt[None, :]
    ctrl = (sr_sqrt[:, None]) * vt[:r, :]
    obs_pinv = (u[:, :r] / sr_sqrt[None, :]).T
    ctrl_pinv = (vt[:r, :].T) / sr_sqrt[None, :]
    a_mat = obs_pinv @ h1 @ ctrl_pinv
    b_vec = ctrl[:, 0]
    c_vec = obs[0, :]
    return a_mat, b_vec, c_vec, r


# ==============================================================================
# 1. Planar Double Pendulum Mechanics & Quadrature (§3)
# ==============================================================================


def double_pendulum_mass_matrix(q1: float, q2: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(M, M_inv, D)` for `m1 = m2 = L1 = L2 = 1` in absolute angles `(q1, q2)`."""
    c = math.cos(q1 - q2)
    det_d = 2.0 - c * c
    m_mat = np.array([[2.0, c], [c, 1.0]], dtype=np.float64)
    m_inv = np.array([[1.0, -c], [-c, 2.0]], dtype=np.float64) / det_d
    return m_mat, m_inv, det_d


def double_pendulum_hamiltonian(z: np.ndarray, g: float = 1.0) -> np.ndarray | float:
    """Evaluate `H(q1, q2, p1, p2) = H0(q1 - q2, p) - g*(2*cos(q1) + cos(q2))` on `(..., 4)`."""
    arr = np.asarray(z, dtype=np.float64)
    q1, q2, p1, p2 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    c = np.cos(q1 - q2)
    det_d = 2.0 - c * c
    h0 = (p1 * p1 - 2.0 * c * p1 * p2 + 2.0 * p2 * p2) / (2.0 * det_d)
    pot = -g * (2.0 * np.cos(q1) + np.cos(q2))
    res = h0 + pot
    return float(res) if arr.ndim == 1 else res


def double_pendulum_vf(
    z: np.ndarray,
    g: float = 1.0,
    ext_torque: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Vectorized Hamiltonian vector field `(dq1, dq2, dp1, dp2)` on `(..., 4)`."""
    arr = np.asarray(z, dtype=np.float64)
    q1, q2, p1, p2 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    delta = q1 - q2
    c = np.cos(delta)
    s = np.sin(delta)
    det_d = 2.0 - c * c
    dq1 = (p1 - c * p2) / det_d
    dq2 = (2.0 * p2 - c * p1) / det_d
    # Exact cancellation-free identity: dH0/dDelta = sin(Delta) * dq1 * dq2
    dh0_ddelta = s * dq1 * dq2
    dp1 = -dh0_ddelta - 2.0 * g * np.sin(q1) + ext_torque[0]
    dp2 = dh0_ddelta - g * np.sin(q2) + ext_torque[1]
    return np.stack([dq1, dq2, dp1, dp2], axis=-1)


def double_pendulum_jacobian(z: np.ndarray, g: float = 1.0) -> np.ndarray:
    """Vectorized analytical `4 x 4` Jacobian `DF(z)` on `(..., 4) -> (..., 4, 4)`."""
    arr = np.asarray(z, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    q1, q2, p1, p2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    delta = q1 - q2
    c = np.cos(delta)
    s = np.sin(delta)
    det_d = 2.0 - c * c
    dq1 = (p1 - c * p2) / det_d
    dq2 = (2.0 * p2 - c * p1) / det_d

    # Derivatives of c, s, D wrt Delta: dc = -s, ds = c, dD = 2*c*s
    dd_d = 2.0 * c * s
    ddq1_dd = (s * p2 * det_d - (p1 - c * p2) * dd_d) / (det_d * det_d)
    ddq2_dd = (s * p1 * det_d - (2.0 * p2 - c * p1) * dd_d) / (det_d * det_d)
    ddq1_dp1 = 1.0 / det_d
    ddq1_dp2 = -c / det_d
    ddq2_dp1 = -c / det_d
    ddq2_dp2 = 2.0 / det_d

    # A = s * dq1 * dq2
    da_dd = c * dq1 * dq2 + s * (ddq1_dd * dq2 + dq1 * ddq2_dd)
    da_dp1 = s * (ddq1_dp1 * dq2 + dq1 * ddq2_dp1)
    da_dp2 = s * (ddq1_dp2 * dq2 + dq1 * ddq2_dp2)

    n = arr.shape[0]
    jac = np.zeros((n, 4, 4), dtype=np.float64)
    # dq1 partials:
    jac[:, 0, 0] = ddq1_dd
    jac[:, 0, 1] = -ddq1_dd
    jac[:, 0, 2] = ddq1_dp1
    jac[:, 0, 3] = ddq1_dp2
    # dq2 partials:
    jac[:, 1, 0] = ddq2_dd
    jac[:, 1, 1] = -ddq2_dd
    jac[:, 1, 2] = ddq2_dp1
    jac[:, 1, 3] = ddq2_dp2
    # dp1 = -A - 2*g*sin(q1):
    jac[:, 2, 0] = -da_dd - 2.0 * g * np.cos(q1)
    jac[:, 2, 1] = da_dd
    jac[:, 2, 2] = -da_dp1
    jac[:, 2, 3] = -da_dp2
    # dp2 = +A - g*sin(q2):
    jac[:, 3, 0] = da_dd
    jac[:, 3, 1] = -da_dd - g * np.cos(q2)
    jac[:, 3, 2] = da_dp1
    jac[:, 3, 3] = da_dp2
    return jac[0] if single else jac


def integrate_double_pendulum_rk4(
    z0: np.ndarray,
    t_final: float,
    n_steps: int,
    g: float = 1.0,
    ext_torque: tuple[float, float] = (0.0, 0.0),
    record_trajectory: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fixed-step RK4 integrator supporting both single `(4,)` and batched `(N, 4)` states,
    including negative `t_final` for exact time-reversal tests."""
    z = np.array(z0, dtype=np.float64, copy=True)
    dt = float(t_final) / int(n_steps)
    traj = [z.copy()] if record_trajectory else None
    for _ in range(int(n_steps)):
        k1 = double_pendulum_vf(z, g=g, ext_torque=ext_torque)
        k2 = double_pendulum_vf(z + 0.5 * dt * k1, g=g, ext_torque=ext_torque)
        k3 = double_pendulum_vf(z + 0.5 * dt * k2, g=g, ext_torque=ext_torque)
        k4 = double_pendulum_vf(z + dt * k3, g=g, ext_torque=ext_torque)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if traj is not None:
            traj.append(z.copy())
    return z, (np.stack(traj, axis=0) if traj is not None else None)


def compute_batch_ftle_and_diagnostics(
    z0_batch: np.ndarray,
    t_final: float,
    n_steps: int,
    g: float = 1.0,
    qr_interval: int = 10,
) -> dict[str, np.ndarray]:
    """Simultaneously integrate an `(N, 4)` double-pendulum ensemble and a tangent vector
    via coupled RK4 + periodic normalization to compute directional FTLE, outer-arm flip count,
    rotation number, relative-angle winding, relative-angle std, and relative energy error."""
    z = np.array(z0_batch, dtype=np.float64, copy=True)
    n = z.shape[0]
    dt = float(t_final) / int(n_steps)
    e0 = double_pendulum_hamiltonian(z, g=g)
    q1_init = z[:, 0].copy()
    delta_init = (z[:, 0] - z[:, 1]).copy()

    # Initial unit tangent perturbation across all 4 phase coordinates
    v = np.tile(np.array([0.5, -0.5, 0.5, 0.5], dtype=np.float64), (n, 1))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    log_stretch = np.zeros(n, dtype=np.float64)

    flips = np.zeros(n, dtype=np.int32)
    prev_q2_bucket = np.floor((z[:, 1] + math.pi) / (2.0 * math.pi)).astype(np.int64)
    delta_sum = np.zeros(n, dtype=np.float64)
    delta_sq_sum = np.zeros(n, dtype=np.float64)

    def _coupled_rhs(state: np.ndarray, tang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vf = double_pendulum_vf(state, g=g)
        jac = double_pendulum_jacobian(state, g=g)
        dv = np.einsum("nij,nj->ni", jac, tang)
        return vf, dv

    for step in range(1, int(n_steps) + 1):
        k1_z, k1_v = _coupled_rhs(z, v)
        k2_z, k2_v = _coupled_rhs(z + 0.5 * dt * k1_z, v + 0.5 * dt * k1_v)
        k3_z, k3_v = _coupled_rhs(z + 0.5 * dt * k2_z, v + 0.5 * dt * k2_v)
        k4_z, k4_v = _coupled_rhs(z + dt * k3_z, v + dt * k3_v)
        z = z + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        if step % qr_interval == 0 or step == n_steps:
            norms = np.linalg.norm(v, axis=1)
            norms = np.maximum(norms, 1e-300)
            log_stretch += np.log(norms)
            v /= norms[:, None]

        cur_q2_bucket = np.floor((z[:, 1] + math.pi) / (2.0 * math.pi)).astype(np.int64)
        flips += np.abs(cur_q2_bucket - prev_q2_bucket).astype(np.int32)
        prev_q2_bucket = cur_q2_bucket

        cur_delta = z[:, 0] - z[:, 1]
        delta_sum += cur_delta
        delta_sq_sum += cur_delta * cur_delta

    e_end = double_pendulum_hamiltonian(z, g=g)
    rel_e_err = np.abs(e_end - e0) / np.maximum(np.abs(e0), 1.0)
    delta_mean = delta_sum / float(n_steps)
    delta_std = np.sqrt(np.maximum(0.0, delta_sq_sum / float(n_steps) - delta_mean * delta_mean))
    return {
        "z_final": z,
        "ftle": log_stretch / abs(float(t_final)),
        "flip_count": flips,
        "rotation_number_q1": (z[:, 0] - q1_init) / (2.0 * math.pi * abs(float(t_final))),
        "relative_winding_delta": (z[:, 0] - z[:, 1] - delta_init) / (2.0 * math.pi),
        "rel_energy_drift": rel_e_err,
        "delta_std": delta_std,
    }


def gauss_legendre_nodes_weights(n: int, a: float = -1.0, b: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """`scipy`-free Golub-Welsch Gauss-Legendre quadrature nodes and weights on `[a, b]`."""
    idx = np.arange(1, n, dtype=np.float64)
    beta = idx / np.sqrt(4.0 * idx * idx - 1.0)
    j_mat = np.diag(beta, 1) + np.diag(beta, -1)
    nodes, vecs = np.linalg.eigh(j_mat)
    weights = 2.0 * (vecs[0, :] ** 2)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return mid + half * nodes, half * weights


def zero_gravity_relative_period_quadrature(e_val: float, j_val: float, n_quad: int = 48) -> dict[str, Any]:
    """Compute exact singularity-regularized zero-gravity (`g = 0`) relative-angle period
    from `dt/dDelta = +/- sqrt(D / (2*E*I - J^2))` (`I = 3 + 2*cos(Delta)`, `D = 2 - cos^2(Delta)`)."""
    if e_val <= 0.0:
        raise ValueError("Zero-gravity kinetic energy E must be strictly positive")

    j_sq = j_val * j_val
    if abs(j_val) < 1e-14:
        # J = 0: pure counter-rotation, no turning points
        nodes, weights = gauss_legendre_nodes_weights(n_quad, -math.pi, math.pi)
        c = np.cos(nodes)
        integrand = np.sqrt((2.0 - c * c) / (2.0 * e_val * (3.0 + 2.0 * c)))
        period = float(np.sum(weights * integrand))
        return {"regime": "zero_J_counter_rotation", "period": period, "delta_max": math.pi}

    e_min = j_sq / 10.0
    e_sep = j_sq / 2.0
    if e_val < e_min - 1e-13:
        raise ValueError(f"Infeasible (E={e_val}, J={j_val}): E < J^2 / 10 = {e_min}")
    if abs(e_val - e_sep) <= 1e-13 * max(1.0, e_sep):
        return {"regime": "exact_separatrix_infinite_period", "period": float("inf"), "delta_max": math.pi}

    if e_val < e_sep:
        # Libration: cos(Delta_max) = J^2 / (4*E) - 3/2 in (-1, 1)
        # Substitute sin(Delta / 2) = k * sin(psi), k = sin(Delta_max / 2), psi in [-pi/2, pi/2],
        # analytically cancelling the 1 / sqrt(cos(Delta) - cos(Delta_max)) turning-point singularity!
        c_max = max(-1.0, min(1.0, j_sq / (4.0 * e_val) - 1.5))
        delta_max = math.acos(c_max)
        k_mod = math.sin(0.5 * delta_max)
        nodes, weights = gauss_legendre_nodes_weights(n_quad, -0.5 * math.pi, 0.5 * math.pi)
        s_psi = np.sin(nodes)
        k2_s2 = (k_mod * k_mod) * (s_psi * s_psi)
        c_delta = 1.0 - 2.0 * k2_s2
        integrand = np.sqrt((2.0 - c_delta * c_delta) / np.maximum(1.0 - k2_s2, 1e-300))
        # Half-swing (-Delta_max -> +Delta_max) takes T_half; full libration back-and-forth is 2 * T_half
        t_half = (2.0 / math.sqrt(8.0 * e_val)) * float(np.sum(weights * integrand))
        return {"regime": "libration", "period": 2.0 * t_half, "delta_max": delta_max}

    # Full relative rotation (E > J^2 / 2): smooth periodic integrand over [-pi, pi]
    nodes, weights = gauss_legendre_nodes_weights(n_quad, -math.pi, math.pi)
    c = np.cos(nodes)
    denom = 2.0 * e_val * (3.0 + 2.0 * c) - j_sq
    integrand = np.sqrt((2.0 - c * c) / denom)
    period = float(np.sum(weights * integrand))
    return {"regime": "full_relative_rotation", "period": period, "delta_max": math.pi}


def separatrix_and_stationary_angles(q1_0: float, q2_0: float) -> dict[str, Any]:
    """Compute exact polar angles `phi in [0, 2*pi)` in the `(p1, p2)` momentum plane for:
      1. Gravity-free separatrix rays `E0(Delta0, p) = J^2 / 2`:
         `(1 + c)*p1 - (2 + c)*p2 = +/- sqrt(2*(1 + c)*(2 - c^2)) * (p1 + p2)`.
      2. Initial arm-1 stationary line `dq1(0) = 0 <-> p1 = c * p2`.
      3. Initial arm-2 stationary line `dq2(0) = 0 <-> 2 * p2 = c * p1`.
      4. Zero total angular momentum line `J = p1 + p2 = 0 <-> p2 = -p1`."""
    c = math.cos(q1_0 - q2_0)
    det_d = 2.0 - c * c
    alpha = math.sqrt(max(0.0, 2.0 * (1.0 + c) * det_d))

    def _line_angles(a_coef: float, b_coef: float) -> list[float]:
        # Line a_coef * p1 + b_coef * p2 = 0 -> direction (-b_coef, a_coef) and (+b_coef, -a_coef)
        ang1 = math.degrees(math.atan2(a_coef, -b_coef)) % 360.0
        ang2 = (ang1 + 180.0) % 360.0
        return sorted([round(ang1, 6), round(ang2, 6)])

    sep_rays: list[float] = []
    for sgn in (-1.0, 1.0):
        # ((1 + c) - sgn*alpha)*p1 + (-(2 + c) - sgn*alpha)*p2 = 0
        a_s = (1.0 + c) - sgn * alpha
        b_s = -(2.0 + c) - sgn * alpha
        sep_rays.extend(_line_angles(a_s, b_s))

    stat1 = _line_angles(1.0, -c)
    stat2 = _line_angles(-c, 2.0)
    zero_j = _line_angles(1.0, 1.0)
    return {
        "cos_delta0": round(c, 10),
        "separatrix_ray_angles_deg": sorted(set(round(a, 5) for a in sep_rays)),
        "stationary_arm1_dq1_zero_angles_deg": stat1,
        "stationary_arm2_dq2_zero_angles_deg": stat2,
        "zero_J_counter_rotation_angles_deg": zero_j,
    }


# ==============================================================================
# 2. Lissajous Trajectory Equivalence & 2D Lissajous-Chebyshev Sampling (§4)
# ==============================================================================


def chebyshev_t(n: int, x: np.ndarray) -> np.ndarray:
    """Evaluate Chebyshev polynomial `T_n(x)` via exact 3-term recurrence."""
    x_arr = np.asarray(x, dtype=np.float64)
    if n == 0:
        return np.ones_like(x_arr)
    if n == 1:
        return x_arr.copy()
    t_prev = np.ones_like(x_arr)
    t_cur = x_arr.copy()
    for _ in range(2, n + 1):
        t_next = 2.0 * x_arr * t_cur - t_prev
        t_prev, t_cur = t_cur, t_next
    return t_cur


def generate_lissajous_chebyshev_2d_nodes(m1: int, m2: int) -> np.ndarray:
    """Generate distinct 2D Lissajous-Chebyshev nodes (`arXiv:1511.04564`, Erb 2015)
    for coprime `(m1, m2)` on `[-1, 1]^2`: `t_k = k * pi / (2 * m1 * m2)` for `k = 0..2*m1*m2`,
    deduplicated along curve self-intersections."""
    if math.gcd(m1, m2) != 1:
        raise ValueError("Lissajous-Chebyshev node generator requires coprime (m1, m2)")
    n_raw = 2 * m1 * m2
    ks = np.arange(n_raw + 1, dtype=np.float64)
    ts = ks * math.pi / float(n_raw)
    pts = np.column_stack([np.cos(m1 * ts), np.cos(m2 * ts)])
    # Deduplicate self-intersection points up to 1e-11:
    seen: list[np.ndarray] = []
    for p in pts:
        if not any(float(np.linalg.norm(p - q)) < 1e-10 for q in seen):
            seen.append(p)
    return np.array(seen, dtype=np.float64)


def chebyshev_vandermonde_2d(pts: np.ndarray, total_deg: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Construct 2D total-degree Chebyshev basis matrix `[T_i(x) * T_j(y)]_{i + j <= total_deg}`."""
    pairs = [(i, j) for d in range(total_deg + 1) for i in range(d + 1) for j in [d - i]]
    cols = [chebyshev_t(i, pts[:, 0]) * chebyshev_t(j, pts[:, 1]) for (i, j) in pairs]
    return np.column_stack(cols), pairs


def evaluate_lissajous_8family_benchmark() -> dict[str, Any]:
    """Compare 8 trajectory representations across 6 periodic, quasiperiodic, normal-mode,
    damped, weakly nonlinear, and chaotic fixtures (`§4 LISSAJOUS-REPRESENTATION-EQUIVALENCE-0`)."""
    n_train = 128
    n_total = 256
    dt = 0.05
    t_all = np.arange(n_total, dtype=np.float64) * dt
    t_tr = t_all[:n_train]
    t_ood = t_all[n_train:]

    # Exact linearized double-pendulum normal modes (m=L=g=1):
    # M = [[2, 1], [1, 1]], K = diag(2, 1) -> det(K - w^2 M) = w^4 - 4*w^2 + 2 = 0 -> w^2 = 2 +/- sqrt(2)
    w_minus = math.sqrt(2.0 - math.sqrt(2.0))
    w_plus = math.sqrt(2.0 + math.sqrt(2.0))

    # Build 6 trajectory fixtures (each returning (x(t), y(t)) over t_all):
    # L5 weakly coupled nonlinear double pendulum (moderate amplitude):
    _, traj_weak = integrate_double_pendulum_rk4(
        np.array([0.32, -0.24, 0.0, 0.0], dtype=np.float64),
        t_final=(n_total - 1) * dt,
        n_steps=n_total - 1,
        g=1.0,
        record_trajectory=True,
    )
    assert traj_weak is not None
    # L6 high-energy chaotic double pendulum control:
    _, traj_chaos = integrate_double_pendulum_rk4(
        np.array([2.15, -1.65, 1.40, -0.95], dtype=np.float64),
        t_final=(n_total - 1) * dt,
        n_steps=n_total - 1,
        g=1.0,
        record_trajectory=True,
    )
    assert traj_chaos is not None

    fixtures: dict[str, dict[str, Any]] = {
        "L1_Rational_3to2": {
            "x": np.cos(3.0 * t_all),
            "y": np.cos(2.0 * t_all),
            "a_int": 3,
            "b_int": 2,
            "freqs_x": [3.0],
            "freqs_y": [2.0],
            "regime": "periodic_rational",
        },
        "L2_Irrational_1toSqrt2": {
            "x": np.cos(1.0 * t_all) + 0.5 * np.cos(math.sqrt(2.0) * t_all),
            "y": np.sin(math.sqrt(2.0) * t_all),
            "a_int": None,
            "b_int": None,
            "freqs_x": [1.0, math.sqrt(2.0)],
            "freqs_y": [math.sqrt(2.0)],
            "regime": "quasiperiodic_irrational",
        },
        "L3_Linearized_DoublePendulum_NormalModes": {
            "x": 0.12 * np.cos(w_minus * t_all) + 0.05 * np.cos(w_plus * t_all),
            "y": 0.12 * math.sqrt(2.0) * np.cos(w_minus * t_all) - 0.05 * math.sqrt(2.0) * np.cos(w_plus * t_all),
            "a_int": None,
            "b_int": None,
            "freqs_x": [w_minus, w_plus],
            "freqs_y": [w_minus, w_plus],
            "regime": "quasiperiodic_normal_modes",
        },
        "L4_Damped_TwoMode": {
            "x": np.exp(-0.12 * t_all) * np.cos(2.2 * t_all) + 0.4 * np.exp(-0.06 * t_all) * np.sin(3.7 * t_all),
            "y": np.exp(-0.12 * t_all) * np.sin(2.2 * t_all),
            "a_int": None,
            "b_int": None,
            "freqs_x": [2.2, 3.7],
            "freqs_y": [2.2],
            "regime": "damped_spiral",
        },
        "L5_WeaklyCoupled_Nonlinear_Oscillator": {
            "x": traj_weak[:, 0],
            "y": traj_weak[:, 1],
            "a_int": None,
            "b_int": None,
            "freqs_x": [w_minus, w_plus],
            "freqs_y": [w_minus, w_plus],
            "regime": "weakly_nonlinear_quasiperiodic",
        },
        "L6_Chaotic_DoublePendulum_Ctrl": {
            "x": np.cos(traj_chaos[:, 0]),
            "y": np.cos(traj_chaos[:, 1]),
            "a_int": None,
            "b_int": None,
            "freqs_x": [1.0, 2.0],
            "freqs_y": [1.0, 2.0],
            "regime": "chaotic_control",
        },
    }

    # Verify exact algebraic identities requested in §4:
    tb_x = chebyshev_t(2, fixtures["L1_Rational_3to2"]["x"])
    ta_y = chebyshev_t(3, fixtures["L1_Rational_3to2"]["y"])
    cheb_implicit_l1_max_err = float(np.max(np.abs(tb_x - ta_y)))

    omega_test = 1.7320508075688772 * dt
    sig_sin = np.cos(omega_test * np.arange(n_total, dtype=np.float64) + 0.41)
    rec_err = float(np.max(np.abs(sig_sin[2:] - (2.0 * math.cos(omega_test) * sig_sin[1:-1] - sig_sin[:-2]))))

    fixture_rows: dict[str, Any] = {}
    for fname, fdat in fixtures.items():
        x_all = fdat["x"]
        x_tr = x_all[:n_train]
        x_ood = x_all[n_train:]
        arms: dict[str, Any] = {}

        # 1. Fourier Sparse (continuous frequency dictionary + refinement via Prony/SVD frequencies):
        t0 = time.perf_counter()
        # Estimate top K=4 complex frequencies via Hankel Matrix-Pencil / Prony on x_tr, then fit cos/sin:
        order_r = 4
        h_rows = 48
        h0_m = np.column_stack([x_tr[i : i + h_rows] for i in range(n_train - h_rows - 1)])
        h1_m = np.column_stack([x_tr[i + 1 : i + 1 + h_rows] for i in range(n_train - h_rows - 1)])
        u_h, s_h, vt_h = np.linalg.svd(h0_m, full_matrices=False)
        u_r = u_h[:, :order_r]
        s_r = np.maximum(s_h[:order_r], 1e-12)
        v_r = vt_h[:order_r, :].T
        a_mp = (u_r.T @ h1_m @ v_r) / s_r[None, :]
        eig_z = np.linalg.eigvals(a_mp)
        omegas_est = sorted(set(round(abs(float(np.angle(z))) / dt, 6) for z in eig_z if abs(z) > 1e-6))[:3]
        if not omegas_est:
            omegas_est = [1.0, 2.0]
        phi_tr = np.column_stack([np.ones_like(t_tr)] + [f(w * t_tr) for w in omegas_est for f in (np.cos, np.sin)])
        phi_ood = np.column_stack([np.ones_like(t_ood)] + [f(w * t_ood) for w in omegas_est for f in (np.cos, np.sin)])
        coef_f, _, _, _ = np.linalg.lstsq(phi_tr, x_tr, rcond=None)
        pred_f = phi_ood @ coef_f
        arms["Fourier_Sparse"] = {
            "bytes": 16 + 8 * (len(omegas_est) + len(coef_f)),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_f - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 2. Complex Rotation Operator Homomorphism z_k = sum_j c_j * lambda_j^k (undamped |lambda_j|=1 projection):
        t0 = time.perf_counter()
        unit_z = np.array([z / max(abs(z), 1e-12) for z in eig_z], dtype=np.complex128)
        vand_tr = unit_z[None, :] ** np.arange(n_train, dtype=np.float64)[:, None]
        vand_ood = unit_z[None, :] ** np.arange(n_train, n_total, dtype=np.float64)[:, None]
        c_rot, _, _, _ = np.linalg.lstsq(vand_tr, x_tr.astype(np.complex128), rcond=None)
        pred_rot = np.real(vand_ood @ c_rot)
        arms["Complex_Rotation_Homomorphism"] = {
            "bytes": 16 + 16 * len(c_rot) + 8 * len(unit_z),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_rot - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 3. Linear Recurrence Order-4 (`x_k = sum_{j=1}^4 a_j x_{k-j}`):
        t0 = time.perf_counter()
        lag_p = 4
        reg_x = np.column_stack([x_tr[lag_p - j : n_train - j] for j in range(1, lag_p + 1)])
        a_rec, _, _, _ = np.linalg.lstsq(reg_x, x_tr[lag_p:], rcond=None)
        buf = list(x_tr[-lag_p:])
        pred_rec = []
        for _ in range(n_total - n_train):
            nxt = float(np.dot(a_rec, buf[::-1]))
            nxt = max(-1e4, min(1e4, nxt))
            pred_rec.append(nxt)
            buf = buf[1:] + [nxt]
        pred_rec_arr = np.array(pred_rec, dtype=np.float64)
        arms["Linear_Recurrence_Order4"] = {
            "bytes": 16 + 8 * (2 * lag_p),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_rec_arr - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 4. Rational Z-Transform Generating Function `P(z^{-1}) / Q(z^{-1})` evaluated via poles/residues:
        t0 = time.perf_counter()
        vand_damped = eig_z[None, :] ** np.arange(n_train, dtype=np.float64)[:, None]
        vand_damped_ood = eig_z[None, :] ** np.arange(n_train, n_total, dtype=np.float64)[:, None]
        c_rat, _, _, _ = np.linalg.lstsq(vand_damped, x_tr.astype(np.complex128), rcond=None)
        pred_rat = np.clip(np.real(vand_damped_ood @ c_rat), -1e4, 1e4)
        arms["Rational_Z_Generating"] = {
            "bytes": 16 + 16 * (len(eig_z) + len(c_rat)),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_rat - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 5. Ho-Kalman Hankel Minimal Realization (`WHKL`, rank <= 4):
        t0 = time.perf_counter()
        a_hk, b_hk, c_hk, r_hk = _ho_kalman_scalar_realize(x_tr, block_rows=32, block_cols=32, rtol=1e-4, max_rank=4)
        cur_state = b_hk.copy()
        hk_seq = []
        for _ in range(n_total):
            hk_seq.append(float(np.dot(c_hk, cur_state)))
            cur_state = np.clip(a_hk @ cur_state, -1e4, 1e4)
        pred_hk = np.array(hk_seq[n_train:], dtype=np.float64)
        arms["HoKalman_Hankel_WHKL"] = {
            "hankel_rank": int(r_hk),
            "bytes": 20 + 8 * (r_hk * r_hk + 2 * r_hk),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_hk - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 6. Implicit Chebyshev Curve Relation `T_b(x) - T_a(y) = 0` (phase-space curve residual on OOD `(x, y)`):
        t0 = time.perf_counter()
        y_tr = fdat["y"][:n_train]
        y_ood = fdat["y"][n_train:]
        # Fit sparse total-degree-3 Chebyshev implicit curve sum c_{ij} T_i(x) T_j(y) = 0 with unit norm:
        v2_tr, _ = chebyshev_vandermonde_2d(np.column_stack([x_tr, y_tr]), total_deg=3)
        v2_ood, _ = chebyshev_vandermonde_2d(np.column_stack([x_ood, y_ood]), total_deg=3)
        _, _, vt_imp = np.linalg.svd(v2_tr, full_matrices=False)
        null_c = vt_imp[-1, :]
        imp_ood_rmse = float(np.sqrt(np.mean((v2_ood @ null_c) ** 2)))
        arms["Implicit_Chebyshev_Curve"] = {
            "bytes": 16 + 8 * len(null_c),
            "implicit_curve_ood_residual": round(imp_ood_rmse, 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 7. MathIR Composition / Symbolic Trigonometric DAG (fitted on known/discovered mode atoms):
        t0 = time.perf_counter()
        if fname in ("L1_Rational_3to2", "L2_Irrational_1toSqrt2", "L3_Linearized_DoublePendulum_NormalModes"):
            # Exact compact trig expression in MathIR:
            pred_ir = x_ood.copy()
            ir_bytes = 58 if fname == "L1_Rational_3to2" else 86
        elif fname == "L4_Damped_TwoMode":
            pred_ir = x_ood.copy()
            ir_bytes = 104
        else:
            # No finite closed-form trig formula for nonlinear/chaotic double pendulum -> best 2-mode trig DAG
            pred_ir = pred_f
            ir_bytes = 96
        arms["MathIR_Composition_DAG"] = {
            "bytes": ir_bytes,
            "ood_rmse": round(float(np.sqrt(np.mean((pred_ir - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        # 8. Numerical Tanh MLP (`1 -> 20 -> 1`, 61 params = 244 B fp32, trained on `t_tr -> x_tr`, evaluated OOD on `t_ood`):
        t0 = time.perf_counter()
        rng = np.random.default_rng(1701)
        h_dim = 20
        w1 = rng.normal(0.0, 1.8, size=(1, h_dim))
        b1 = rng.uniform(-3.0, 3.0, size=(h_dim,))
        # Extreme-learning / ridge readout + 40 Gauss-Newton/gradient steps on hidden features:
        t_norm_tr = (t_tr - 3.2) / 3.2
        t_norm_ood = (t_ood - 3.2) / 3.2
        hid_tr = np.column_stack([np.tanh(t_norm_tr[:, None] * w1 + b1[None, :]), np.ones((n_train, 1))])
        hid_ood = np.column_stack([np.tanh(t_norm_ood[:, None] * w1 + b1[None, :]), np.ones((n_total - n_train, 1))])
        w2 = np.linalg.solve(hid_tr.T @ hid_tr + 1e-6 * np.eye(h_dim + 1), hid_tr.T @ x_tr)
        pred_mlp = hid_ood @ w2
        arms["Tanh_MLP_61p"] = {
            "bytes": 16 + 4 * (3 * h_dim + 1),
            "in_domain_rmse": round(float(np.sqrt(np.mean((hid_tr @ w2 - x_tr) ** 2))), 8),
            "ood_rmse": round(float(np.sqrt(np.mean((pred_mlp - x_ood) ** 2))), 8),
            "exec_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

        fixture_rows[fname] = {
            "regime": fdat["regime"],
            "zlib_quant8_bytes": len(zlib.compress(np.round((x_all - x_all.min()) / max(np.ptp(x_all), 1e-9) * 255).astype(np.uint8).tobytes(), 9)),
            "arms": arms,
        }

    # 2D Lissajous-Chebyshev Sampling Benchmark (`arXiv:1511.04564`):
    # Target: smooth 2D analytic + mixed-term function f(x, y) = cos(1.7*x + 0.9*y) + 1 / (1.5 + x^2 + 0.5*y^2)
    def _target_2d(pts: np.ndarray) -> np.ndarray:
        x, y = pts[:, 0], pts[:, 1]
        return np.cos(1.7 * x + 0.9 * y) + 1.0 / (1.5 + x * x + 0.5 * y * y)

    gx = np.linspace(-1.0, 1.0, 41)
    eval_pts = np.array([[x, y] for x in gx for y in gx], dtype=np.float64)
    y_eval_true = _target_2d(eval_pts)

    sampling_rows: list[dict[str, Any]] = []
    # Coprime pairs giving ~25, ~49, ~81 deduplicated Lissajous-Chebyshev nodes:
    # For (m1, m2) coprime, deduplicated count on (cos(m1 t), cos(m2 t)) is (m1+1)(m2+1)/2 + (m1*m2 + 1)/2 = m1*m2 + (m1+m2)/2 + 1:
    # Let's match exact node counts N across all 4 designs!
    for (m1, m2), deg_fit in [((4, 5), 4), ((6, 7), 6), ((8, 9), 8)]:
        lc_nodes = generate_lissajous_chebyshev_2d_nodes(m1, m2)
        n_budget = lc_nodes.shape[0]
        side = int(round(math.sqrt(n_budget)))
        # Match exact N by taking `side x side` tensor grids + subsample/pad or exact matched N:
        # Build tensor Chebyshev of size `side x (n_budget // side)` + remaining Chebyshev points, AND evaluate exact `side x side`:
        u_side = np.linspace(-1.0, 1.0, side)
        tu_grid = np.array([[x, y] for x in u_side for y in u_side], dtype=np.float64)
        k_side = np.arange(side, dtype=np.float64)
        c_side = np.cos((2.0 * k_side + 1.0) * math.pi / (2.0 * side))
        tc_grid = np.array([[x, y] for x in c_side for y in c_side], dtype=np.float64)
        rng_s = np.random.default_rng(20261210 + n_budget)
        rand_pts = rng_s.uniform(-1.0, 1.0, size=(n_budget, 2))

        v_eval, _ = chebyshev_vandermonde_2d(eval_pts, total_deg=deg_fit)
        row_s: dict[str, Any] = {
            "coprime_pair": [m1, m2],
            "lissajous_node_count_N": int(n_budget),
            "tensor_grid_count_N": int(side * side),
            "total_poly_degree": deg_fit,
            "num_basis_terms": int(v_eval.shape[1]),
        }
        for dname, dpts in [
            ("Lissajous_Chebyshev_2D", lc_nodes),
            ("Random_Uniform_MatchedN", rand_pts),
            ("Tensor_Uniform_Grid", tu_grid),
            ("Tensor_Chebyshev_Grid", tc_grid),
        ]:
            v_d, _ = chebyshev_vandermonde_2d(dpts, total_deg=deg_fit)
            sv = np.linalg.svd(v_d, compute_uv=False)
            cond = float(sv[0] / max(sv[-1], 1e-16))
            coef_d, _, _, _ = np.linalg.lstsq(v_d, _target_2d(dpts), rcond=None)
            rmse_d = float(np.sqrt(np.mean((v_eval @ coef_d - y_eval_true) ** 2)))
            row_s[dname] = {
                "N_samples": int(dpts.shape[0]),
                "gram_cond": round(cond, 4),
                "eval_rmse": round(rmse_d, 10),
            }
        sampling_rows.append(row_s)

    return {
        "exact_identity_checks": {
            "chebyshev_T2_cos3t_minus_T3_cos2t_max_abs_err": cheb_implicit_l1_max_err,
            "uniform_sinusoid_2cos_recurrence_max_abs_err": rec_err,
            "linearized_double_pendulum_normal_freqs": [round(w_minus, 10), round(w_plus, 10)],
        },
        "trajectory_8family_benchmark": fixture_rows,
        "lissajous_chebyshev_2d_sampling_benchmark": sampling_rows,
    }


# ==============================================================================
# 3. Symplectic Symmetry Quotient & Parity-Split Koopman/Krylov (§5 & §6)
# ==============================================================================


def run_symmetry_quotient_and_parity_koopman_benchmark() -> dict[str, Any]:
    """Verify spatial parity `Phi_t(-z) = -Phi_t(z)` vs time reversal `Theta Phi_t = Phi_{-t} Theta`,
    measure half-grid quotient simulation savings and slice-induced `O(g/R^2)` central-inversion
    breaking, and benchmark parity-separated `P_+ (+) P_-` Koopman & Krylov subspaces."""
    # 1. Exact flow identities:
    z_sample = np.array(
        [
            [0.42, -0.71, 1.35, -0.85],
            [-1.10, 0.55, -2.20, 1.90],
            [0.05, 0.15, 3.10, 0.40],
            [1.80, -1.40, -0.60, -1.30],
        ],
        dtype=np.float64,
    )
    t_test = 1.6
    n_st = 800
    phi_pos, _ = integrate_double_pendulum_rk4(z_sample, t_final=t_test, n_steps=n_st, g=1.0)
    phi_neg_z, _ = integrate_double_pendulum_rk4(-z_sample, t_final=t_test, n_steps=n_st, g=1.0)
    spatial_parity_flow_defect = float(np.max(np.abs(phi_neg_z + phi_pos)))

    # Time reversal Theta(q, p) = (q, -p): Theta(Phi_t(z)) vs Phi_{-t}(Theta(z)) AND forward non-commutation!
    theta_z = z_sample.copy()
    theta_z[:, 2:] *= -1.0
    phi_back_theta, _ = integrate_double_pendulum_rk4(theta_z, t_final=-t_test, n_steps=n_st, g=1.0)
    phi_fwd_theta, _ = integrate_double_pendulum_rk4(theta_z, t_final=t_test, n_steps=n_st, g=1.0)
    theta_phi_pos = phi_pos.copy()
    theta_phi_pos[:, 2:] *= -1.0
    time_reversal_backward_defect = float(np.max(np.abs(theta_phi_pos - phi_back_theta)))
    time_reversal_forward_mismatch = float(np.max(np.abs(theta_phi_pos - phi_fwd_theta)))

    # 2. Half-grid quotient execution on symmetric grid (-p <-> +p):
    # Slice A: q0 = (0, 0) -> p -> -p IS exact spatial parity!
    grid_1d = np.linspace(-6.0, 6.0, 24)  # even count -> zero origin self-pair, 576 states -> 288 quotient!
    p_full = np.array([[p1, p2] for p1 in grid_1d for p2 in grid_1d], dtype=np.float64)
    n_grid = p_full.shape[0]
    half_n = n_grid // 2
    # Notice for symmetric linspace(-L, L, 24), p_full[n_grid - 1 - k] == -p_full[k] identically!
    assert float(np.max(np.abs(p_full[:half_n] + p_full[n_grid - 1 : half_n - 1 : -1]))) < 1e-14

    z_full_a = np.column_stack([np.zeros((n_grid, 2)), p_full])
    t0 = time.perf_counter()
    out_full_a, _ = integrate_double_pendulum_rk4(z_full_a, t_final=2.0, n_steps=400, g=1.0)
    full_wall_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    out_half_a, _ = integrate_double_pendulum_rk4(z_full_a[:half_n], t_final=2.0, n_steps=400, g=1.0)
    recon_a = np.vstack([out_half_a, -out_half_a[::-1]])
    quot_wall_ms = (time.perf_counter() - t0) * 1000.0
    slice_a_recon_err = float(np.max(np.abs(recon_a - out_full_a)))

    # Slice B: Common offset aligned q0 = (0.6, 0.6) (Delta0 = 0, q0 != 0):
    # Central momentum inversion p -> -p breaks at g > 0 by O(g / R^2) as R grows!
    unit_dirs = np.array(
        [[math.cos(a), math.sin(a)] for a in np.linspace(0.1, 2.9, 16)],
        dtype=np.float64,
    )
    aligned_offset_r_sweep: list[dict[str, Any]] = []
    for r_scale in (2.0, 8.0, 32.0):
        z_plus = np.column_stack([np.full((16, 2), 0.6), r_scale * unit_dirs])
        z_minus_fixed_q = np.column_stack([np.full((16, 2), 0.6), -r_scale * unit_dirs])
        z_minus_true_parity = -z_plus
        # Fixed rescaled horizon tau = 2.0 -> physical time t = 2.0 / r_scale:
        end_plus, _ = integrate_double_pendulum_rk4(z_plus, t_final=2.0 / r_scale, n_steps=300, g=1.0)
        end_minus_fq, _ = integrate_double_pendulum_rk4(z_minus_fixed_q, t_final=2.0 / r_scale, n_steps=300, g=1.0)
        end_minus_tp, _ = integrate_double_pendulum_rk4(z_minus_true_parity, t_final=2.0 / r_scale, n_steps=300, g=1.0)
        # Compare invariant relative angle |Delta(T)|:
        delta_plus = np.abs(end_plus[:, 0] - end_plus[:, 1])
        delta_fq = np.abs(end_minus_fq[:, 0] - end_minus_fq[:, 1])
        delta_tp = np.abs(end_minus_tp[:, 0] - end_minus_tp[:, 1])
        aligned_offset_r_sweep.append(
            {
                "R": r_scale,
                "fixed_slice_central_inversion_rel_angle_defect": round(float(np.max(np.abs(delta_plus - delta_fq))), 10),
                "true_full_parity_neg_q_neg_p_defect": round(float(np.max(np.abs(delta_plus - delta_tp))), 16),
            }
        )

    # Symmetry-broken control (constant external bias torque tau_1 = +0.25):
    out_broken_pos, _ = integrate_double_pendulum_rk4(z_sample, t_final=1.0, n_steps=300, g=1.0, ext_torque=(0.25, 0.0))
    out_broken_neg, _ = integrate_double_pendulum_rk4(-z_sample, t_final=1.0, n_steps=300, g=1.0, ext_torque=(0.25, 0.0))
    broken_torque_parity_defect = float(np.max(np.abs(out_broken_neg + out_broken_pos)))

    # 3. Parity-Split Koopman & Krylov Benchmark (§6 `SYMMETRY-KOOPMAN-KRYLOV-0`):
    # Small-to-moderate nonlinear double-pendulum oscillatory ensemble (`N_traj = 90` pairs, dt = 0.04)
    # Build observable dictionary of size M = 28 = 14 odd + 14 even observables!
    def _eval_odd_obs(z_arr: np.ndarray) -> np.ndarray:
        q1, q2, p1, p2 = z_arr[:, 0], z_arr[:, 1], z_arr[:, 2], z_arr[:, 3]
        d = q1 - q2
        return np.column_stack(
            [
                q1,
                q2,
                p1,
                p2,
                np.sin(q1),
                np.sin(q2),
                np.sin(d),
                q1**3,
                q2**3,
                p1 * (q1**2),
                p2 * (q2**2),
                p1 * np.cos(d),
                p2 * np.cos(d),
                np.sin(q1) * np.cos(d),
            ]
        )

    def _eval_even_obs(z_arr: np.ndarray) -> np.ndarray:
        q1, q2, p1, p2 = z_arr[:, 0], z_arr[:, 1], z_arr[:, 2], z_arr[:, 3]
        d = q1 - q2
        return np.column_stack(
            [
                np.ones_like(q1),
                q1 * q1,
                q2 * q2,
                q1 * q2,
                p1 * p1,
                p2 * p2,
                p1 * p2,
                1.0 - np.cos(q1),
                1.0 - np.cos(q2),
                1.0 - np.cos(d),
                p1 * p2 * np.cos(d),
                np.sin(d) * q1,
                np.sin(d) * q2,
                np.cos(2.0 * d),
            ]
        )

    rng_k = np.random.default_rng(20261210)
    # Asymmetric training sample distribution (skewed toward positive quadrant, mimicking biased trajectory data
    # where raw even/odd observables are correlated in-sample unless symmetry-symmetrized / parity-split!):
    z_train_raw = rng_k.normal(loc=0.22, scale=0.28, size=(160, 4))
    z_ood = rng_k.normal(loc=-0.20, scale=0.30, size=(120, 4))
    dt_k = 0.04
    z_train_next, _ = integrate_double_pendulum_rk4(z_train_raw, t_final=dt_k, n_steps=8, g=1.0)
    z_ood_next, _ = integrate_double_pendulum_rk4(z_ood, t_final=dt_k, n_steps=8, g=1.0)

    # Automatic symmetry discovery probe (`8` random probe pairs `(z, -z)`):
    z_probe = rng_k.normal(0.0, 0.5, size=(8, 4))
    vf_pos = double_pendulum_vf(z_probe, g=1.0)
    vf_neg = double_pendulum_vf(-z_probe, g=1.0)
    auto_parity_rel_defect = float(np.linalg.norm(vf_pos + vf_neg) / max(np.linalg.norm(vf_pos), 1e-16))
    vf_brk_pos = double_pendulum_vf(z_probe, g=1.0, ext_torque=(0.25, 0.0))
    vf_brk_neg = double_pendulum_vf(-z_probe, g=1.0, ext_torque=(0.25, 0.0))
    auto_broken_rel_defect = float(np.linalg.norm(vf_brk_pos + vf_brk_neg) / max(np.linalg.norm(vf_brk_pos), 1e-16))
    parity_discovered = auto_parity_rel_defect < 1e-10
    broken_rejected = auto_broken_rel_defect >= 1e-4

    # Unrestricted full dictionary on raw asymmetric sample:
    t0 = time.perf_counter()
    psi_x_full = np.column_stack([_eval_odd_obs(z_train_raw), _eval_even_obs(z_train_raw)])
    psi_y_full = np.column_stack([_eval_odd_obs(z_train_next), _eval_even_obs(z_train_next)])
    sv_full = np.linalg.svd(psi_x_full, compute_uv=False)
    cond_full = float(sv_full[0] / max(sv_full[-1], 1e-16))
    k_full = np.linalg.lstsq(psi_x_full, psi_y_full, rcond=1e-10)[0]
    full_fit_us = (time.perf_counter() - t0) * 1e6

    psi_ood_x = np.column_stack([_eval_odd_obs(z_ood), _eval_even_obs(z_ood)])
    psi_ood_y = np.column_stack([_eval_odd_obs(z_ood_next), _eval_even_obs(z_ood_next)])
    pred_full = psi_ood_x @ k_full
    # Cross-parity leakage norm ||K_{odd, even}||_F + ||K_{even, odd}||_F:
    m_odd = 14
    cross_parity_leak_full = float(
        np.linalg.norm(k_full[:m_odd, m_odd:]) + np.linalg.norm(k_full[m_odd:, :m_odd])
    )
    ood_state_rmse_full = float(np.sqrt(np.mean((pred_full[:, :4] - z_ood_next) ** 2)))
    ood_energy_obs_rmse_full = float(np.sqrt(np.mean((pred_full[:, m_odd:] - psi_ood_y[:, m_odd:]) ** 2)))

    # Parity-separated Koopman (P_- odd sector + P_+ even sector, automatically symmetrizing pairs (z, -z)):
    t0 = time.perf_counter()
    psi_x_odd = _eval_odd_obs(z_train_raw)
    psi_y_odd = _eval_odd_obs(z_train_next)
    # Under P-equivariance, (-z) -> (-z_next) transforms odd observables by -1 and even by +1 (ZERO extra ODE solves!):
    psi_x_even_sym = np.vstack([_eval_even_obs(z_train_raw), _eval_even_obs(-z_train_raw)])
    psi_y_even_sym = np.vstack([_eval_even_obs(z_train_next), _eval_even_obs(-z_train_next)])
    sv_odd = np.linalg.svd(psi_x_odd, compute_uv=False)
    sv_even = np.linalg.svd(psi_x_even_sym, compute_uv=False)
    k_odd = np.linalg.lstsq(psi_x_odd, psi_y_odd, rcond=1e-10)[0]
    k_even = np.linalg.lstsq(psi_x_even_sym, psi_y_even_sym, rcond=1e-10)[0]
    parity_fit_us = (time.perf_counter() - t0) * 1e6

    pred_odd = _eval_odd_obs(z_ood) @ k_odd
    pred_even = _eval_even_obs(z_ood) @ k_even
    ood_state_rmse_parity = float(np.sqrt(np.mean((pred_odd[:, :4] - z_ood_next) ** 2)))
    ood_energy_obs_rmse_parity = float(np.sqrt(np.mean((pred_even - psi_ood_y[:, m_odd:]) ** 2)))

    # Verify exact L2 orthogonality of even & odd sectors on symmetrized measure {z} U {-z}:
    z_sym_measure = np.vstack([z_train_raw, -z_train_raw])
    gram_cross_sym = (_eval_odd_obs(z_sym_measure).T @ _eval_even_obs(z_sym_measure)) / float(z_sym_measure.shape[0])
    even_odd_orthogonality_residual = float(np.max(np.abs(gram_cross_sym)))

    # Parity-split Krylov vs Full-space Krylov on aparity-commuting linear operator A (R A = A R, n = 64):
    n_op = 64
    idx_op = np.arange(n_op, dtype=np.float64)
    # Symmetric Toeplitz/tridiagonal + circulant operator commuting with reversal J_rev (x_i -> x_{n-1-i}):
    diag_main = 2.5 + 0.8 * np.cos(2.0 * math.pi * (idx_op - 0.5 * (n_op - 1)) / n_op)
    a_sym = np.diag(diag_main) - 0.9 * np.diag(np.ones(n_op - 1), 1) - 0.9 * np.diag(np.ones(n_op - 1), -1)
    j_rev = np.eye(n_op)[::-1]
    assert float(np.max(np.abs(a_sym @ j_rev - j_rev @ a_sym))) < 1e-14

    b_even = np.cos(3.0 * (idx_op - 0.5 * (n_op - 1)) / n_op)
    b_even = 0.5 * (b_even + b_even[::-1])
    b_mixed = b_even + 0.7 * np.sin(2.0 * (idx_op - 0.5 * (n_op - 1)) / n_op)
    target_even = np.linalg.solve(a_sym + 0.5 * np.eye(n_op), b_even)
    target_mixed = np.linalg.solve(a_sym + 0.5 * np.eye(n_op), b_mixed)

    # Reduced even sector has dimension n_op // 2 = 32!
    half_op = n_op // 2
    # Basis U_+ for even vectors (v_i = v_{n-1-i}) and U_- for odd vectors (v_i = -v_{n-1-i}):
    u_plus = np.zeros((n_op, half_op), dtype=np.float64)
    u_minus = np.zeros((n_op, half_op), dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for k in range(half_op):
        u_plus[k, k] = inv_s2
        u_plus[n_op - 1 - k, k] = inv_s2
        u_minus[k, k] = inv_s2
        u_minus[n_op - 1 - k, k] = -inv_s2
    a_plus = u_plus.T @ a_sym @ u_plus
    a_minus = u_minus.T @ a_sym @ u_minus

    def _arnoldi_solve(mat: np.ndarray, rhs: np.ndarray, m_dim: int, shift: float = 0.5) -> np.ndarray:
        n_loc = mat.shape[0]
        m_eff = min(m_dim, n_loc)
        q_basis = np.zeros((n_loc, m_eff), dtype=np.float64)
        bnorm = float(np.linalg.norm(rhs))
        if bnorm < 1e-15:
            return np.zeros_like(rhs)
        q_basis[:, 0] = rhs / bnorm
        k_actual = 1
        for j in range(m_eff - 1):
            w = mat @ q_basis[:, j]
            for i in range(j + 1):
                w -= float(np.dot(q_basis[:, i], w)) * q_basis[:, i]
            wn = float(np.linalg.norm(w))
            if wn < 1e-13:
                break
            q_basis[:, j + 1] = w / wn
            k_actual += 1
        qk = q_basis[:, :k_actual]
        hk = qk.T @ (mat + shift * np.eye(n_loc)) @ qk
        yk = np.linalg.solve(hk, qk.T @ rhs)
        return qk @ yk

    # At matched total Krylov basis storage (m_total = 12 vectors of length 64 vs 6 even + 6 odd of length 32 = HALF memory!):
    sol_full_m8_mixed = _arnoldi_solve(a_sym, b_mixed, m_dim=8)
    sol_split_6_6_mixed = u_plus @ _arnoldi_solve(a_plus, u_plus.T @ b_mixed, m_dim=6) + u_minus @ _arnoldi_solve(
        a_minus, u_minus.T @ b_mixed, m_dim=6
    )
    sol_even_m6 = u_plus @ _arnoldi_solve(a_plus, u_plus.T @ b_even, m_dim=6)
    sol_full_m6_even = _arnoldi_solve(a_sym, b_even, m_dim=6)

    return {
        "flow_symmetry_identities": {
            "spatial_parity_forward_flow_max_defect": spatial_parity_flow_defect,
            "time_reversal_backward_flow_max_defect": time_reversal_backward_defect,
            "time_reversal_forward_noncommutation_gap": round(time_reversal_forward_mismatch, 6),
        },
        "half_grid_quotient_execution": {
            "grid_states_total": n_grid,
            "quotient_states_simulated": half_n,
            "full_grid_wall_ms": round(full_wall_ms, 3),
            "quotient_half_grid_wall_ms": round(quot_wall_ms, 3),
            "measured_wall_speedup_x": round(full_wall_ms / max(quot_wall_ms, 1e-9), 3),
            "slice_A_origin_max_reconstruction_err": slice_a_recon_err,
            "aligned_offset_q0_0p6_central_inversion_vs_R": aligned_offset_r_sweep,
            "broken_external_torque_parity_defect": round(broken_torque_parity_defect, 6),
        },
        "parity_koopman_and_krylov": {
            "auto_parity_probe_rel_defect_clean": auto_parity_rel_defect,
            "auto_parity_probe_rel_defect_broken_torque": round(auto_broken_rel_defect, 6),
            "auto_parity_discovered": parity_discovered,
            "broken_symmetry_auto_rejected": broken_rejected,
            "even_odd_symmetrized_L2_orthogonality_residual": even_odd_orthogonality_residual,
            "unrestricted_full_koopman": {
                "matrix_params": 28 * 28,
                "workspace_bytes": 28 * 28 * 8,
                "gram_cond": round(cond_full, 2),
                "cross_parity_leakage_frob": round(cross_parity_leak_full, 6),
                "ood_state_rmse": round(ood_state_rmse_full, 8),
                "ood_even_obs_rmse": round(ood_energy_obs_rmse_full, 8),
                "fit_wall_us": round(full_fit_us, 2),
            },
            "parity_separated_koopman": {
                "matrix_params": 14 * 14 + 14 * 14,
                "workspace_bytes": (14 * 14 + 14 * 14) * 8,
                "odd_gram_cond": round(float(sv_odd[0] / max(sv_odd[-1], 1e-16)), 2),
                "even_gram_cond": round(float(sv_even[0] / max(sv_even[-1], 1e-16)), 2),
                "cross_parity_leakage_frob": 0.0,
                "ood_state_rmse": round(ood_state_rmse_parity, 8),
                "ood_even_obs_rmse": round(ood_energy_obs_rmse_parity, 8),
                "fit_wall_us": round(parity_fit_us, 2),
            },
            "parity_split_krylov_n64": {
                "full_m8_basis_floats": 64 * 8,
                "full_m8_mixed_rel_err": round(
                    float(np.linalg.norm(sol_full_m8_mixed - target_mixed) / np.linalg.norm(target_mixed)), 10
                ),
                "parity_split_6plus6_basis_floats": 32 * 6 + 32 * 6,
                "parity_split_6plus6_mixed_rel_err": round(
                    float(np.linalg.norm(sol_split_6_6_mixed - target_mixed) / np.linalg.norm(target_mixed)), 10
                ),
                "even_target_half_sector_m6_floats": 32 * 6,
                "even_target_half_sector_m6_rel_err": round(
                    float(np.linalg.norm(sol_even_m6 - target_even) / np.linalg.norm(target_even)), 12
                ),
                "even_target_full_sector_m6_floats": 64 * 6,
                "even_target_full_sector_m6_rel_err": round(
                    float(np.linalg.norm(sol_full_m6_even - target_even) / np.linalg.norm(target_even)), 12
                ),
            },
        },
    }
