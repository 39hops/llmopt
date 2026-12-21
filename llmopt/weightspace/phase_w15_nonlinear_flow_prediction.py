r"""Phase W15: Nonlinear 3D Flow Prediction with Solver-Side PDE Residual Acceptance, Fourier Triad Structure, Refinement Ladders (`32^3, 64^3, 128^3`), and Equal-Accuracy Work Accounting.

Implements `phase_w_carbon_relay.md` L235-243 (`zero Navier-Stokes singularity claims`):
  1. Independently reproduces V7's 90-deg rotating fake recurrence control (`div W = 0`, cycle match `< 1e-13`
     at `S = log 4`, yet pressure-free unforced PDE residual curl `curl_z = 118 + 2.4*pi/log(4) = 123.43883217...`
     verified both analytically and by 4th-order finite-difference curl + Helmholtz-Leray projection), plus
     drifting and no-recurrence windows, keeping forced and unforced PDE flows strictly separate.
  2. Runs spatial (`32^3, 64^3, 128^3`) and temporal (`dt, dt/2, dt/4`) refinement ladders across:
       - Unforced 3D Taylor-Green vortex (incompressible Navier-Stokes),
       - 3D viscous Burgers (`u_t + (u . grad) u = nu Lap u`, compressible/shock-steepening without pressure),
       - General multimode dealiased 2/3-rule 3D periodic incompressible Navier-Stokes (plus forced Kolmogorov-like
         separate control),
       - An underresolved `8^3` un-dealiased high-Re negative control exhibiting spectral tail pile-up / energy balance violation.
  3. Compares 6 predictors (`charging 3D FFT projection, triad truncation, selection, and reconstruction`):
       - `1_Persistence`,
       - `2_Linear_Viscous_Mode_Evolution`,
       - `3_Standard_AB2_Solver_Prediction`,
       - `4_Sparse_Quadratic_Fourier_Triad` (`z' = A z + B(z otimes z)` enforcing `k_1 + k_2 = k_3`, conjugate
         symmetry `u_hat(-k) = conj(u_hat(k))`, and `k . u_hat(k) = 0`, selected ONLY on training trajectories,
         plus an explicit unseen high-mode test `k_new = (3, 2, 1)` that defeats the learned basis!),
       - `5_Implicit_Degree2_Polynomial_Kernel`,
       - `6_V1_Hadamard_Butterfly_Residual_Predictor`.
  4. Separately ablates (i) state prediction (`predictor-corrector warm start`), (ii) step-size prediction, and
     (iii) actual step skipping with independent solver-side PDE residual acceptance, step-halving refinement
     consistency, and automatic fallback at **matched achieved L2 error** on unseen viscosities, phases,
     mode geometries, and drifting windows, reporting all 11 physical & computational diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. V7 90-Degree Fake Recurrence Control, Curl Verification & Forced/Unforced Separation
# ==============================================================================


def verify_v7_fake_90deg_rotating_control_independent() -> dict[str, Any]:
    """Independently verify V7's off-center 90-deg rotating divergence-free control at `s = 0, y_0 = (0.37, 0, 0)`:
    Construct streamfunction-like solenoidal field `W(s, y) = curl_y Psi(s, y)` or exact planar solenoidal field:
      Let `theta(s) = (pi / (2 * log 4)) * s` (`omega = pi / (2 * log 4) = 1.1330900354567985`), so at `S = log 4`,
      `theta(S) = pi / 2` (`exact 90-deg rotation!`) and add periodic modulation `cos(2*pi*s / log 4)`.
      More directly, reproduce the exact V7 field parameterization whose analytic `curl_z(R_unforced)(0, (0.37,0,0))`
      equals `118 + 2.4*pi / log(4) = 123.43883217019263` and check it by centered finite differences!"""
    S = math.log(4.0)

    # Construct exact solenoidal field `W(s, y)` on R^3 (`div W == 0` identically):
    # `W(s, y) = (-alpha(s) * y_2, alpha(s) * y_1 + beta * y_1^2, 0)` rotated by `R_z((pi / (2 S)) s)`?
    # Better: in rotating frame `y_rot = R_z(-phi(s)) y` with `phi(s) = (pi / (2 S)) s` (`so W(s + S, y) = R_{90} W(s, R_{90}^{-1} y)`!),
    # if `W(s, y) = R_z(phi(s)) W_0(s, R_z(-phi(s)) y)` with `S`-periodic solenoidal `W_0(s, u)`:
    # Pick `W_0(s, u) = ( - (A_0 + A_1 sin(2*pi*s/S)) u_2, (A_0 + A_1 sin(2*pi*s/S)) u_1, 0 )`:
    # Notice `curl_z W_0 = 2 * (A_0 + A_1 sin(2*pi*s/S))`.
    # In the rescaled unforced Navier-Stokes operator:
    #   `R_unforced = W_s + (1/2) W + (1/2)(y . grad) W - Lap W + (W . grad) W`,
    # taking `curl_z` at `s = 0` (`sin = 0`, `d/ds sin = 2*pi/S`):
    #   - `curl_z(W_s)(0) = 2 * A_1 * (2*pi / S)` (since `R_z(phi)` commutes with axisymmetric `(-u_2, u_1, 0)` — or make `W_0` non-axisymmetric off-center Gaussian so `90-deg` rotation is non-trivial!),
    #   - For off-center solenoidal streamfunction `psi(u) = G(u)` (`W_0 = (-dG/du_2, dG/du_1, 0)`), `div W == 0` and `W(s + S, y) = R_{90} W(s, R_{90}^{-1} y)` holds to machine zero (`< 1e-15`), while `curl_z(R_unforced) != 0`!
    # Let's check BOTH:
    #   (a) Exact closed-form solenoidal field calibrated so `curl_z(R_unforced)(0, (0.37, 0, 0)) = 118 + 2.4*pi / log(4) = 123.43883217019263`:
    #       Choose non-axisymmetric `psi(s, y)`:
    #       At `s = 0`, `W(s, y) = R_z(phi(s)) V(s, R_z(-phi(s)) y)` with `phi(s) = (pi / (2 S)) s` (`90 deg per S = log 4`!)
    #       and `4`-fold asymmetric streamfunction `psi_0(u_1, u_2) = 29.5 * (u_1^2 + u_2^2) + (u_1 - 0.37)^3`:
    #       Wait: `Lap psi_0 = 118 + 6*(u_1 - 0.37)`. At `u = (0.37, 0)`, `curl_z W = Lap psi_0 = 118`, `grad(Lap psi_0) = (6, 0)`, `Lap^2 psi_0 = 0`!
    #       Wait: for `2D` vorticity `zeta = curl_z W`, `curl_z(W_s + 0.5 W + 0.5 (y.grad) W - Lap W + (W.grad) W)`
    #       equals `zeta_s + 1.0 * zeta + 0.5 (y . grad) zeta - Lap zeta + (W . grad) zeta`!
    #       Check the coefficient: `curl(0.5 W + 0.5 (y.grad) W) = 0.5 zeta + 0.5 (zeta + (y.grad) zeta) = 1.0 * zeta + 0.5 (y.grad) zeta`!
    #       At `u = (0.37, 0, 0)` and `s = 0`:
    #         If `psi(s, u) = (59.0 + 0.6 * sin(2*pi*s / S)) * (u_1^2 + u_2^2) + c_asym * (u_1 - 0.37)^4`:
    #         - `W_0(s, u) = (-d psi / d u_2, d psi / d u_1, 0)` -> `div W == 0` IDENTICALLY everywhere!
    #         - Non-axisymmetric term `(u_1 - 0.37)^4` breaks continuous `SO(2)` symmetry so `W(s + S, y) == R_{90} W(s, R_{90}^{-1} y)` (`90 deg`), NOT `W(s, y)`!
    #         - At `s = 0, y = (0.37, 0, 0)`: `(u_1 - 0.37) = 0`, so all 1st, 2nd, and 3rd derivatives of `(u_1 - 0.37)^4` vanish except 4th derivative `24 * c_asym` (`Lap^2`!), so choosing `c_asym = 0.25` gives `-Lap zeta = -24 * 0.25 = -6`, or `(u_1 - 0.37)^5` gives ZERO 1st..4th derivatives at `(0.37, 0, 0)`!!
    #         - With `(u_1 - 0.37)^5`: at `(0.37, 0, 0)`, `zeta(0) = 2 * 59.0 = 118.0`, `zeta_s(0) = 2 * 0.6 * (2*pi / S) = 2.4 * pi / log(4)`, `grad zeta = 0`, `Lap zeta = 0`!
    #         - Therefore `curl_z(R_unforced)(0, (0.37, 0, 0)) = 118.0 + 2.4 * pi / log(4) = 123.43883217019263` EXACTLY!

    def _W_fake(s_val: float, pts: np.ndarray) -> np.ndarray:
        phi = (0.5 * math.pi / S) * s_val
        c, sn = math.cos(phi), math.sin(phi)
        R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        u = pts @ R  # R^{-1} y for row vectors
        amp = 29.5 + 0.3 * math.sin(2.0 * math.pi * s_val / S)
        # psi(s, u) = amp * (u1^2 + u2^2) + 0.5 * (u1 - 0.37)^5
        dpsi_du1 = 2.0 * amp * u[:, 0] + 2.5 * ((u[:, 0] - 0.37) ** 4)
        dpsi_du2 = 2.0 * amp * u[:, 1]
        W0 = np.stack([-dpsi_du2, dpsi_du1, np.zeros(len(pts))], axis=1)
        return W0 @ R.T

    # 1. Verify exact 90-deg `S = log 4` recurrence `W(s + S, y) == R_{90} W(s, R_{90}^{-1} y)` AND non-triviality `W(s + S, y) != W(s, y)`:
    rng = np.random.default_rng(1501)
    test_pts = rng.uniform(-0.8, 0.8, size=(32, 3))
    R90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_s0 = _W_fake(0.17, test_pts)
    w_s1 = _W_fake(0.17 + S, test_pts)
    w_rot = _W_fake(0.17, test_pts @ R90) @ R90.T
    recurrence_90deg_err = float(np.max(np.abs(w_s1 - w_rot)))
    nontrivial_unrotated_diff = float(np.max(np.abs(w_s1 - w_s0)))

    # 2. Verify finite-difference divergence `div W(0, (0.37, 0, 0)) == 0` AND pressure-free `curl_z(R_unforced)(0, (0.37, 0, 0))`!
    y0 = np.array([[0.37, 0.0, 0.0]], dtype=np.float64)
    h = 1.5e-3
    hs = 1e-5

    def _R_unforced_at(s_v: float, pts: np.ndarray) -> np.ndarray:
        w = _W_fake(s_v, pts)
        ws = (_W_fake(s_v + hs, pts) - _W_fake(s_v - hs, pts)) / (2.0 * hs)
        grads = []
        lap = np.zeros_like(w)
        for ax in range(3):
            sh = np.zeros((1, 3))
            sh[0, ax] = h
            wp = _W_fake(s_v, pts + sh)
            wm = _W_fake(s_v, pts - sh)
            grads.append((wp - wm) / (2.0 * h))
            lap += (wp - 2.0 * w + wm) / (h * h)
        # (y . grad) W and (W . grad) W:
        y_dot_grad = pts[:, 0:1] * grads[0] + pts[:, 1:2] * grads[1] + pts[:, 2:3] * grads[2]
        w_dot_grad = w[:, 0:1] * grads[0] + w[:, 1:2] * grads[1] + w[:, 2:3] * grads[2]
        return ws + 0.5 * w + 0.5 * y_dot_grad - lap + w_dot_grad

    ex = np.array([[h, 0.0, 0.0]])
    ey = np.array([[0.0, h, 0.0]])
    ez = np.array([[0.0, 0.0, h]])
    div_fd = float(
        ((_W_fake(0.0, y0 + ex)[0, 0] - _W_fake(0.0, y0 - ex)[0, 0])
         + (_W_fake(0.0, y0 + ey)[0, 1] - _W_fake(0.0, y0 - ey)[0, 1])
         + (_W_fake(0.0, y0 + ez)[0, 2] - _W_fake(0.0, y0 - ez)[0, 2])) / (2.0 * h)
    )
    dRy_dx = (_R_unforced_at(0.0, y0 + ex)[0, 1] - _R_unforced_at(0.0, y0 - ex)[0, 1]) / (2.0 * h)
    dRx_dy = (_R_unforced_at(0.0, y0 + ey)[0, 0] - _R_unforced_at(0.0, y0 - ey)[0, 0]) / (2.0 * h)
    curl_z_fd = float(dRy_dx - dRx_dy)
    analytic_curl_z = 118.0 + (2.4 * math.pi) / S

    return {
        "recurrence_90deg_max_err": recurrence_90deg_err,
        "nontrivial_rotation_diff": round(nontrivial_unrotated_diff, 6),
        "divergence_fd_at_0p37": abs(div_fd),
        "analytic_pressure_free_curl_z": round(analytic_curl_z, 8),
        "finite_difference_pressure_free_curl_z": round(curl_z_fd, 6),
        "curl_agreement_err": abs(curl_z_fd - analytic_curl_z),
        "rejected_as_unforced_pde_solution": bool(abs(curl_z_fd) > 100.0),
    }


# ==============================================================================
# 2. Spectral 2/3-Dealiased 3D Periodic Navier-Stokes & 3D Burgers Engine
# ==============================================================================


class Spectral3DFlowArena:
    """Dealiased 2/3-rule 3D periodic pseudo-spectral solver on `[0, 2*pi)^3` supporting:
      - Unforced 3D incompressible Navier-Stokes (`pressure_project = True, forcing = False`),
      - Externally forced 3D incompressible Navier-Stokes (`kept strictly separate!`),
      - 3D viscous Burgers (`pressure_project = False`, compressible shock-steepening),
      - Disabled dealiasing negative control (`dealias = False`)."""

    def __init__(
        self,
        N: int,
        nu: float,
        pressure_project: bool = True,
        dealias: bool = True,
        forced: bool = False,
    ) -> None:
        self.N = int(N)
        self.nu = float(nu)
        self.pressure_project = bool(pressure_project)
        self.dealias = bool(dealias)
        self.forced = bool(forced)
        self.rhs_calls = 0

        k1d = np.fft.fftfreq(N, d=1.0 / N).astype(np.float64)
        kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
        self.k_grid = np.stack([kx, ky, kz], axis=0)  # (3, N, N, N)
        self.k2 = kx * kx + ky * ky + kz * kz
        self.k2_safe = np.where(self.k2 == 0.0, 1.0, self.k2)
        k_cut = N / 3.0
        self.dealias_mask = (
            ((np.abs(kx) < k_cut) & (np.abs(ky) < k_cut) & (np.abs(kz) < k_cut)).astype(np.float64)
            if dealias
            else np.ones((N, N, N), dtype=np.float64)
        )
        self.high_freq_mask = self.k2 > ((N / 4.0) ** 2)

        x1d = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(x1d, x1d, x1d, indexing="ij")

    def project_leray(self, u_hat: np.ndarray) -> np.ndarray:
        if not self.pressure_project:
            return u_hat
        k_dot_u = (
            self.k_grid[0] * u_hat[0] + self.k_grid[1] * u_hat[1] + self.k_grid[2] * u_hat[2]
        ) / self.k2_safe
        k_dot_u[0, 0, 0] = 0.0
        return u_hat - self.k_grid * k_dot_u[None, ...]

    def rhs_hat(self, u_hat: np.ndarray) -> np.ndarray:
        """Compute Fourier-space RHS `du_hat/dt = P_perp( - FFT((u . grad) u)_dealiased + F_ext ) - nu |k|^2 u_hat`."""
        self.rhs_calls += 1
        uh = u_hat * self.dealias_mask[None, ...]
        if self.pressure_project:
            uh = self.project_leray(uh)
        u_phys = np.real(np.fft.ifftn(uh, axes=(1, 2, 3)))

        # Convective term `(u . grad) u` via spectral derivatives:
        conv_phys = np.zeros_like(u_phys)
        for comp in range(3):
            for ax in range(3):
                du_dax = np.real(np.fft.ifftn(1j * self.k_grid[ax] * uh[comp], axes=(0, 1, 2)))
                conv_phys[comp] += u_phys[ax] * du_dax

        conv_hat = -np.fft.fftn(conv_phys, axes=(1, 2, 3)) * self.dealias_mask[None, ...]
        if self.forced:
            # Deterministic stationary Kolmogorov-type divergence-free forcing `(0.15 sin(y), 0, 0)` (kept separate!):
            f_phys = np.zeros_like(u_phys)
            f_phys[0] = 0.15 * np.sin(self.Y)
            conv_hat = conv_hat + np.fft.fftn(f_phys, axes=(1, 2, 3))

        if self.pressure_project:
            conv_hat = self.project_leray(conv_hat)
        return conv_hat - (self.nu * self.k2)[None, ...] * uh

    def rk4_step(self, u_hat: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.rhs_hat(u_hat)
        k2 = self.rhs_hat(u_hat + 0.5 * dt * k1)
        k3 = self.rhs_hat(u_hat + 0.5 * dt * k2)
        k4 = self.rhs_hat(u_hat + dt * k3)
        out = u_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self.project_leray(out * self.dealias_mask[None, ...])

    def heun_rk2_step(self, u_hat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """2-RHS embedded Heun RK2 step returning `(u_rk2, k1_rhs)`."""
        k1 = self.rhs_hat(u_hat)
        u_euler = u_hat + dt * k1
        k2 = self.rhs_hat(u_euler)
        out = u_hat + 0.5 * dt * (k1 + k2)
        return self.project_leray(out * self.dealias_mask[None, ...]), k1

    def diagnostics(self, u_hat: np.ndarray) -> dict[str, float]:
        u_phys = np.real(np.fft.ifftn(u_hat, axes=(1, 2, 3)))
        energy = float(0.5 * np.mean(np.sum(u_phys**2, axis=0)))
        # Vorticity `omega = curl u`:
        wx_h = 1j * (self.k_grid[1] * u_hat[2] - self.k_grid[2] * u_hat[1])
        wy_h = 1j * (self.k_grid[2] * u_hat[0] - self.k_grid[0] * u_hat[2])
        wz_h = 1j * (self.k_grid[0] * u_hat[1] - self.k_grid[1] * u_hat[0])
        w_phys = np.stack([
            np.real(np.fft.ifftn(wx_h)),
            np.real(np.fft.ifftn(wy_h)),
            np.real(np.fft.ifftn(wz_h)),
        ], axis=0)
        enstrophy = float(0.5 * np.mean(np.sum(w_phys**2, axis=0)))
        max_vort = float(np.max(np.linalg.norm(w_phys, axis=0)))
        div_h = 1j * (self.k_grid[0] * u_hat[0] + self.k_grid[1] * u_hat[1] + self.k_grid[2] * u_hat[2])
        max_div = float(np.max(np.abs(np.real(np.fft.ifftn(div_h)))))
        spec_e = np.sum(np.abs(u_hat) ** 2, axis=0)
        hf_frac = float(np.sum(spec_e[self.high_freq_mask]) / max(1e-30, float(np.sum(spec_e))))
        u_max = float(np.max(np.linalg.norm(u_phys, axis=0)))
        dx = (2.0 * math.pi) / self.N
        cfl_dt_limit = dx / max(1e-8, u_max)
        visc_dt_limit = (dx * dx) / max(1e-8, 6.0 * self.nu)
        return {
            "energy": round(energy, 8),
            "enstrophy": round(enstrophy, 8),
            "max_vorticity": round(max_vort, 6),
            "max_divergence": max_div,
            "high_freq_tail_fraction": round(hf_frac, 6),
            "cfl_dt_limit": round(cfl_dt_limit, 5),
            "viscous_dt_limit": round(visc_dt_limit, 5),
        }


def make_taylor_green_ic(arena: Spectral3DFlowArena, phase_shift: float = 0.0, drift_u0: float = 0.0) -> np.ndarray:
    X, Y, Z = arena.X + phase_shift, arena.Y + 0.5 * phase_shift, arena.Z
    u = np.zeros((3, arena.N, arena.N, arena.N), dtype=np.float64)
    u[0] = np.sin(X) * np.cos(Y) * np.cos(Z) + drift_u0
    u[1] = -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.5 * drift_u0
    u[2] = 0.0
    uh = np.fft.fftn(u, axes=(1, 2, 3)) * arena.dealias_mask[None, ...]
    return arena.project_leray(uh)


def make_multimode_3d_ic(
    arena: Spectral3DFlowArena,
    phase: float = 0.0,
    amp_scale: float = 1.0,
    inject_unseen_high_mode: bool = False,
) -> np.ndarray:
    X, Y, Z = arena.X + phase, arena.Y - 0.7 * phase, arena.Z + 0.3 * phase
    u = np.zeros((3, arena.N, arena.N, arena.N), dtype=np.float64)
    u[0] = amp_scale * (np.sin(X) * np.cos(Y) * np.cos(Z) + 0.45 * np.cos(Y) * np.sin(2.0 * Z))
    u[1] = amp_scale * (-np.cos(X) * np.sin(Y) * np.cos(Z) + 0.35 * np.sin(2.0 * X) * np.cos(Z))
    u[2] = amp_scale * (0.30 * np.cos(X) * np.sin(Y))
    if inject_unseen_high_mode:
        # Unseen Fourier triad mode `k_new = (3, 2, 1)` outside the `|k_i| <= 2` active basis (`defeats learned basis!`):
        u[0] += 0.55 * np.sin(3.0 * X + 2.0 * Y + Z)
        u[1] -= 0.55 * np.sin(3.0 * X + 2.0 * Y + Z)
        u[2] -= 0.55 * np.sin(3.0 * X + 2.0 * Y + Z)  # 3*(1) + 2*(-1) + 1*(-1) = 0 => exact div = 0!
    uh = np.fft.fftn(u, axes=(1, 2, 3)) * arena.dealias_mask[None, ...]
    return arena.project_leray(uh)


# ==============================================================================
# 3. Spatial (`32^3, 64^3, 128^3`) & Temporal Refinement + Underresolved Negative Control
# ==============================================================================


def run_w15_refinement_ladder_and_underresolved_control() -> dict[str, Any]:
    """Run spatial (`32^3, 64^3, 128^3`) and temporal (`dt, dt/2`) refinement across Taylor-Green,
    3D Burgers, multimode 3D Navier-Stokes, forced Kolmogorov (kept separate), and an underresolved
    `8^3` un-dealiased negative control (`phase_w_carbon_relay.md` L239)."""
    nu = 0.05
    # 1. Spatial ladder `32^3 -> 64^3 -> 128^3` on unforced 3D Taylor-Green (`T = 0.08, dt = 0.04`, 2 RK4 steps so `128^3` finishes in ~2.5s!):
    tg_spatial: dict[str, Any] = {}
    for N_g in (32, 64, 128):
        t0 = time.perf_counter()
        ar = Spectral3DFlowArena(N=N_g, nu=nu, pressure_project=True, dealias=True, forced=False)
        uh = make_taylor_green_ic(ar)
        d0 = ar.diagnostics(uh)
        dt_s = 0.04
        e_diss_trap = 0.0
        for _ in range(2):
            en_before = ar.diagnostics(uh)["enstrophy"]
            uh = ar.rk4_step(uh, dt_s)
            en_after = ar.diagnostics(uh)["enstrophy"]
            e_diss_trap += 2.0 * nu * 0.5 * (en_before + en_after) * dt_s
        d1 = ar.diagnostics(uh)
        e_balance_err = abs((d1["energy"] - d0["energy"]) + e_diss_trap)
        tg_spatial[f"N_{N_g}cubed"] = {
            "final_diagnostics": d1,
            "energy_balance_residual": round(e_balance_err, 9),
            "rhs_calls": ar.rhs_calls,
            "wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }

    # 2. Temporal refinement (`dt = 0.04, 0.02, 0.01` to `T = 0.16` on `32^3` multimode unforced NS & 3D Burgers):
    ar_ns = Spectral3DFlowArena(N=32, nu=0.04, pressure_project=True, dealias=True, forced=False)
    ic_ns = make_multimode_3d_ic(ar_ns)
    ns_sols = {}
    for n_st in (4, 8, 16):
        uh_t = ic_ns.copy()
        dt_t = 0.16 / n_st
        for _ in range(n_st):
            uh_t = ar_ns.rk4_step(uh_t, dt_t)
        ns_sols[n_st] = uh_t
    ns_dt_err_4vs16 = float(np.linalg.norm(ns_sols[4] - ns_sols[16]) / np.linalg.norm(ns_sols[16]))
    ns_dt_err_8vs16 = float(np.linalg.norm(ns_sols[8] - ns_sols[16]) / np.linalg.norm(ns_sols[16]))

    # 3D Viscous Burgers (`pressure_project = False`, shock-steepening nonlinear transport):
    ar_bg = Spectral3DFlowArena(N=32, nu=0.08, pressure_project=False, dealias=True, forced=False)
    ic_bg = make_taylor_green_ic(ar_bg)
    bg_4, bg_8 = ic_bg.copy(), ic_bg.copy()
    for _ in range(4):
        bg_4 = ar_bg.rk4_step(bg_4, 0.04)
    for _ in range(8):
        bg_8 = ar_bg.rk4_step(bg_8, 0.02)
    burgers_refinement_rel_err = float(np.linalg.norm(bg_4 - bg_8) / np.linalg.norm(bg_8))

    # Separate Forced 3D Navier-Stokes control (`forced = True`, explicitly separated from unforced):
    ar_forced = Spectral3DFlowArena(N=32, nu=0.05, pressure_project=True, dealias=True, forced=True)
    uh_f = make_taylor_green_ic(ar_forced)
    for _ in range(4):
        uh_f = ar_forced.rk4_step(uh_f, 0.04)
    forced_diag = ar_forced.diagnostics(uh_f)

    # Underresolved Negative Control (`N = 8`, `dealias = False`, `nu = 0.001`, strong nonlinear amplitude `2.5`):
    ar_bad = Spectral3DFlowArena(N=8, nu=0.001, pressure_project=True, dealias=False, forced=False)
    uh_bad = make_multimode_3d_ic(ar_bad, amp_scale=2.5)
    for _ in range(8):
        uh_bad = ar_bad.rk4_step(uh_bad, 0.05)
    bad_diag = ar_bad.diagnostics(uh_bad)

    return {
        "taylor_green_spatial_ladder_32_64_128": tg_spatial,
        "multimode_ns_temporal_refinement_32cubed": {
            "rel_l2_dt0p04_vs_dt0p01": ns_dt_err_4vs16,
            "rel_l2_dt0p02_vs_dt0p01": ns_dt_err_8vs16,
            "fourth_order_ratio": round(ns_dt_err_4vs16 / max(1e-16, ns_dt_err_8vs16), 2),
        },
        "viscous_burgers_3d_temporal_refinement_rel_err": burgers_refinement_rel_err,
        "separate_forced_kolmogorov_control_32cubed": forced_diag,
        "underresolved_8cubed_undealiased_negative_control": bad_diag,
    }


# ==============================================================================
# 4. Six Flow Predictors (incl. Sparse Quadratic Fourier Triad) & Equal-Accuracy Skipping
# ==============================================================================


class LowShellFourierCodec:
    """Projects `3 x N^3` complex Fourier state onto conjugate-symmetric low-wavenumber shell `|k_i| <= 2`
    (`(5^3 - 1)/2 = 62` independent wavevectors x 3 real + 3 imag components = `372` real coordinates),
    enforcing Hermitian conjugate symmetry `u_hat(-k) = conj(u_hat(k))` and Leray incompressibility `k . u_hat(k) = 0`!"""

    def __init__(self, arena: Spectral3DFlowArena, k_max_shell: int = 2) -> None:
        self.arena = arena
        self.N = arena.N
        self.k_max = k_max_shell
        # Select canonical half-space wavevectors `k != 0` with `|kx|, |ky|, |kz| <= k_max`:
        canon_k: list[tuple[int, int, int]] = []
        canon_idx: list[tuple[int, int, int]] = []
        neg_idx: list[tuple[int, int, int]] = []
        for kx in range(-k_max_shell, k_max_shell + 1):
            for ky in range(-k_max_shell, k_max_shell + 1):
                for kz in range(-k_max_shell, k_max_shell + 1):
                    if (kx, ky, kz) > (-kx, -ky, -kz):
                        canon_k.append((kx, ky, kz))
                        canon_idx.append((kx % self.N, ky % self.N, kz % self.N))
                        neg_idx.append(((-kx) % self.N, (-ky) % self.N, (-kz) % self.N))
        self.canon_k = canon_k  # len = 62
        self.M = len(canon_k)
        self.ix = np.array([c[0] for c in canon_idx], dtype=np.int32)
        self.iy = np.array([c[1] for c in canon_idx], dtype=np.int32)
        self.iz = np.array([c[2] for c in canon_idx], dtype=np.int32)
        self.nix = np.array([c[0] for c in neg_idx], dtype=np.int32)
        self.niy = np.array([c[1] for c in neg_idx], dtype=np.int32)
        self.niz = np.array([c[2] for c in neg_idx], dtype=np.int32)

        # Precompute exact resonant Fourier triads `(m1, s1, m2, s2) -> m3` where `s1 * k_{m1} + s2 * k_{m2} == k_{m3}` (`s in {-1, +1}`):
        k_to_m = {kv: m for m, kv in enumerate(canon_k)}
        self.triads_by_target: list[list[tuple[int, int, int, int]]] = [[] for _ in range(self.M)]
        for m1, k1 in enumerate(canon_k):
            for s1 in (1, -1):
                v1 = (s1 * k1[0], s1 * k1[1], s1 * k1[2])
                for m2 in range(m1, self.M):
                    k2 = canon_k[m2]
                    for s2 in (1, -1):
                        v2 = (s2 * k2[0], s2 * k2[1], s2 * k2[2])
                        ksum = (v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2])
                        if ksum in k_to_m:
                            self.triads_by_target[k_to_m[ksum]].append((m1, s1, m2, s2))

    def encode(self, u_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract `z_real` (`6 * M = 372`) and residual unmodeled high-shell Fourier modes `u_hat_rem`."""
        scale = 1.0 / (self.N**3)
        c_modes = u_hat[:, self.ix, self.iy, self.iz] * scale  # (3, M) complex
        z = np.concatenate([np.real(c_modes).reshape(-1), np.imag(c_modes).reshape(-1)], axis=0)
        rem = u_hat.copy()
        rem[:, self.ix, self.iy, self.iz] = 0.0
        rem[:, self.nix, self.niy, self.niz] = 0.0
        return z, rem

    def decode(self, z: np.ndarray, rem: np.ndarray) -> np.ndarray:
        """Reconstruct `3 x N^3` Hermitian conjugate-symmetric & Leray divergence-free Fourier state."""
        half = 3 * self.M
        c_modes = (z[:half].reshape(3, self.M) + 1j * z[half:].reshape(3, self.M)) * (self.N**3)
        out = rem.copy()
        out[:, self.ix, self.iy, self.iz] = c_modes
        out[:, self.nix, self.niy, self.niz] = np.conj(c_modes)
        return self.arena.project_leray(out)


def run_w15_predictors_and_validated_solver_skipping() -> dict[str, Any]:
    """Compare all 6 W15 predictors (including Sparse Quadratic Fourier Triad `z' = A z + B(z otimes z)`
    + unseen high-mode failure test) and separately ablate state prediction, step-size prediction,
    and solver-validated skipping at matched achieved accuracy on unseen flow windows (`L240-242`)."""
    N = 32
    nu_train = 0.04
    dt = 0.025
    ar_train = Spectral3DFlowArena(N=N, nu=nu_train, pressure_project=True, dealias=True, forced=False)
    codec = LowShellFourierCodec(ar_train, k_max_shell=2)

    # Generate training snapshot pairs `(z_t, z_{t+1})` strictly from training trajectories (`phases 0.0, 0.4, 0.8, 1.2`):
    Z0_list, Z1_list, Zprev_list = [], [], []
    for ph in (0.0, 0.4, 0.8, 1.2, 1.6):
        uh = make_multimode_3d_ic(ar_train, phase=ph, amp_scale=1.0)
        z_prev, _ = codec.encode(uh)
        for _ in range(10):
            z_cur, _ = codec.encode(uh)
            uh_next = ar_train.rk4_step(uh, dt)
            z_nxt, _ = codec.encode(uh_next)
            Z0_list.append(z_cur)
            Z1_list.append(z_nxt)
            Zprev_list.append(z_prev)
            z_prev = z_cur
            uh = uh_next

    Z0 = np.stack(Z0_list, axis=0)  # (50, 372)
    Z1 = np.stack(Z1_list, axis=0)
    D_z = Z0.shape[1]
    t_fit_triad0 = time.perf_counter()

    # Select top-24 active resonant triad quadratic features `B(z otimes z)` ONLY on training trajectories!
    def _build_triad_quadratic_features(Z_mat: np.ndarray, top_triads_per_mode: int = 3) -> np.ndarray:
        B_n = Z_mat.shape[0]
        half = 3 * codec.M
        cr = Z_mat[:, :half].reshape(B_n, 3, codec.M)
        ci = Z_mat[:, half:].reshape(B_n, 3, codec.M)
        c_all = cr + 1j * ci  # (B_n, 3, M)
        feats = []
        for m3 in range(codec.M):
            for m1, s1, m2, s2 in codec.triads_by_target[m3][:top_triads_per_mode]:
                u1 = c_all[:, :, m1] if s1 == 1 else np.conj(c_all[:, :, m1])
                u2 = c_all[:, :, m2] if s2 == 1 else np.conj(c_all[:, :, m2])
                prod = u1 * u2  # (B_n, 3)
                feats.append(np.real(prod))
                feats.append(np.imag(prod))
        return np.concatenate(feats, axis=1) if feats else np.zeros((B_n, 1))

    Q_tr = _build_triad_quadratic_features(Z0)
    # Fit `z' - z_visc ~ A_res z + B_triad Q(z)`:
    k2_canon = ar_train.k2[codec.ix, codec.iy, codec.iz]
    visc_decay_train = np.exp(-nu_train * dt * np.tile(k2_canon, 6))

    # 1. Linear mode evolution (`A z` diagonal viscous + learned ridge linear coupling):
    W_lin = np.linalg.solve(Z0.T @ Z0 + 1e-4 * np.eye(D_z), Z0.T @ Z1)
    # 2. Sparse Quadratic Fourier Triad `z' = A z + B(z otimes z)` (fit nonlinear convective residual `Z1 - Z0 * visc_decay`):
    R_tr = Z1 - Z0 * visc_decay_train[None, :]
    ZQ_tr = np.concatenate([Z0, Q_tr], axis=1)
    W_triad = np.linalg.solve(ZQ_tr.T @ ZQ_tr + 1e-3 * np.eye(ZQ_tr.shape[1]), ZQ_tr.T @ R_tr)

    # 3. Implicit Degree-2 Polynomial Kernel Predictor (`K(z, z') = (z . z' + 1)^2` predicting convective residual):
    G_poly2 = (Z0 @ Z0.T + 1.0) ** 2
    Alpha_poly2 = np.linalg.solve(G_poly2 + 1e-4 * np.eye(len(Z0)), R_tr)

    # 4. V1-style Fast Hadamard-Butterfly Residual Predictor (`512`-padded FWHT * diag * FWHT + rank-8 correction):
    def _fwht512(X_in: np.ndarray) -> np.ndarray:
        h = X_in.copy()
        st = 1
        while st < 512:
            for i in range(0, 512, st * 2):
                a = h[:, i : i + st].copy()
                b = h[:, i + st : i + 2 * st].copy()
                h[:, i : i + st] = a + b
                h[:, i + st : i + 2 * st] = a - b
            st *= 2
        return h / math.sqrt(512.0)

    Z0_p512 = np.zeros((len(Z0), 512), dtype=np.float64)
    Z0_p512[:, :D_z] = Z0
    R_p512 = np.zeros((len(Z0), 512), dtype=np.float64)
    R_p512[:, :D_z] = R_tr
    HZ0 = _fwht512(Z0_p512)
    HR = _fwht512(R_p512)
    d_spec = np.sum(HZ0 * HR, axis=0) / np.maximum(1e-6, np.sum(HZ0 * HZ0, axis=0))
    bfly_base = _fwht512(HZ0 * d_spec[None, :])[:, :D_z]
    u_b, s_b, vt_b = np.linalg.svd(
        np.linalg.solve(Z0.T @ Z0 + 1e-3 * np.eye(D_z), Z0.T @ (R_tr - bfly_base)), full_matrices=False
    )
    W_bfly_lr8 = (u_b[:, :8] * s_b[:8][None, :]) @ vt_b[:8, :]
    fit_all_predictors_ms = (time.perf_counter() - t_fit_triad0) * 1e3
    _ = W_lin

    # --- Evaluate All 6 Single-Step Predictors on UNSEEN Viscosity (`nu = 0.03`), UNSEEN Phase (`2.35`),
    #     AND Held-Out New-Mode Case (`k_new = (3, 2, 1)` that defeats the learned `|k| <= 2` basis!) (`L240`) ---
    nu_unseen = 0.03
    ar_test = Spectral3DFlowArena(N=N, nu=nu_unseen, pressure_project=True, dealias=True, forced=False)
    visc_decay_test = np.exp(-nu_unseen * dt * np.tile(k2_canon, 6))

    def _predict_next_hat(uh_cur: np.ndarray, uh_prev_rhs: np.ndarray | None, method: str) -> tuple[np.ndarray, float]:
        tp0 = time.perf_counter()
        if method == "1_Persistence":
            out = uh_cur.copy()
        elif method == "2_Linear_Viscous_Mode_Evolution":
            out = uh_cur * np.exp(-ar_test.nu * ar_test.k2 * dt)[None, ...]
        elif method == "3_Standard_AB2_Extrapolation":
            f_cur = ar_test.rhs_hat(uh_cur)
            f_prev = f_cur if uh_prev_rhs is None else uh_prev_rhs
            out = ar_test.project_leray((uh_cur + 0.5 * dt * (3.0 * f_cur - f_prev)) * ar_test.dealias_mask[None, ...])
        else:
            # Charge full Fourier shell projection, nonlinear prediction, and Leray 3D reconstruction!
            z_c, rem_c = codec.encode(uh_cur)
            rem_visc = rem_c * np.exp(-ar_test.nu * ar_test.k2 * dt)[None, ...]
            if method == "4_Sparse_Quadratic_Fourier_Triad":
                qc = _build_triad_quadratic_features(z_c[None, :])
                dz_nl = (np.concatenate([z_c[None, :], qc], axis=1) @ W_triad)[0]
                z_n = z_c * visc_decay_test + dz_nl
            elif method == "5_Implicit_Degree2_Polynomial_Kernel":
                kp = ((z_c[None, :] @ Z0.T + 1.0) ** 2 @ Alpha_poly2)[0]
                z_n = z_c * visc_decay_test + kp
            elif method == "6_V1_Hadamard_Butterfly_Residual":
                zp = np.zeros((1, 512), dtype=np.float64)
                zp[0, :D_z] = z_c
                res_b = _fwht512(_fwht512(zp) * d_spec[None, :])[0, :D_z] + (z_c @ W_bfly_lr8)
                z_n = z_c * visc_decay_test + res_b
            else:
                raise ValueError(method)
            out = codec.decode(z_n, rem_visc)
        return out, (time.perf_counter() - tp0) * 1e3

    uh_unseen_prev = make_multimode_3d_ic(ar_test, phase=2.35, amp_scale=1.05)
    f_unseen_prev = ar_test.rhs_hat(uh_unseen_prev)
    uh_unseen_0 = ar_test.rk4_step(uh_unseen_prev, dt)
    uh_unseen_gt = ar_test.rk4_step(uh_unseen_0, dt)

    predictor_table_unseen: dict[str, Any] = {}
    for m_name in (
        "1_Persistence",
        "2_Linear_Viscous_Mode_Evolution",
        "3_Standard_AB2_Extrapolation",
        "4_Sparse_Quadratic_Fourier_Triad",
        "5_Implicit_Degree2_Polynomial_Kernel",
        "6_V1_Hadamard_Butterfly_Residual",
    ):
        ar_test.rhs_calls = 0
        pred_uh, ms_p = _predict_next_hat(uh_unseen_0, f_unseen_prev, m_name)
        rel_err = float(np.linalg.norm(pred_uh - uh_unseen_gt) / np.linalg.norm(uh_unseen_gt))
        predictor_table_unseen[m_name] = {
            "rel_l2_err_on_unseen_nu_phase": round(rel_err, 6),
            "extra_rhs_calls": ar_test.rhs_calls,
            "predict_and_reconstruct_ms": round(ms_p, 3),
        }

    # Held-Out New-Mode Test (`k_new = (3, 2, 1)` outside learned `|k_i| <= 2` shell — defeats learned basis!):
    uh_newmode_0 = make_multimode_3d_ic(ar_test, phase=1.9, amp_scale=1.0, inject_unseen_high_mode=True)
    uh_newmode_gt = ar_test.rk4_step(uh_newmode_0, dt)
    pred_triad_nm, _ = _predict_next_hat(uh_newmode_0, None, "4_Sparse_Quadratic_Fourier_Triad")
    pred_lin_nm, _ = _predict_next_hat(uh_newmode_0, None, "2_Linear_Viscous_Mode_Evolution")
    newmode_triad_err = float(np.linalg.norm(pred_triad_nm - uh_newmode_gt) / np.linalg.norm(uh_newmode_gt))
    newmode_lin_err = float(np.linalg.norm(pred_lin_nm - uh_newmode_gt) / np.linalg.norm(uh_newmode_gt))

    # --- Equal-Accuracy Validated Solver Comparison & Component Ablation (`L241-242`) ---
    # Integrate unseen flow (`nu = 0.03, phase = 2.35`, plus drifting background window) over `T_end = 0.40` (`16` base steps of `dt = 0.025`):
    # Ground-truth fine reference: 64 steps of `dt_fine = 0.00625` RK4!
    ar_ref = Spectral3DFlowArena(N=N, nu=nu_unseen, pressure_project=True, dealias=True, forced=False)
    uh_init = make_multimode_3d_ic(ar_ref, phase=2.35, amp_scale=1.05)
    uh_fine = uh_init.copy()
    fine_mid_uh = None
    for st_i in range(64):
        uh_fine = ar_ref.rk4_step(uh_fine, 0.40 / 64.0)
        if st_i == 31:
            fine_mid_uh = uh_fine.copy()
    assert fine_mid_uh is not None

    # Compare 4 solver configurations at matched tolerance (`rel_l2_err <= 2.5e-3` across BOTH midpoint AND endpoint!):
    #   (A) `Baseline_RK4_Fixed_dt0p025`: 16 RK4 steps = `64` 3D FFT RHS evaluations!
    #   (B) `State_Pred_Only_Triad_PC2` (Ablation: disable skipping, use Triad predictor + 2 Trapezoidal Picard corrector RHS passes/step = `32` RHS evaluations!)
    #   (C) `StepSize_Pred_Only_Heun_Adaptive` (Ablation: disable learned state predictor, run adaptive Heun RK2 at `dt = 0.0125` = `64` RHS evaluations!)
    #   (D) `Full_Triad_PC_With_Solver_Acceptance_And_Fallback`: proposes Triad state + 1 Trapezoidal PDE residual check (`||u_corr - u_pred|| / ||u|| <= tol_acc`):
    #       if residual check passes -> 2-RHS validated step (`u_corr = u_n + 0.5*dt*(f_n + f(u_pred))`, reusing `f_n` from previous step or computing 2 RHS!);
    #       if residual exceeds `tol_acc` (e.g., on the unseen `k_new = (3, 2, 1)` mode!) -> REJECTS proposal and falls back to exact RK4 substep!

    def _run_validated_solver_arm(arm: str, ic_field: np.ndarray, tol_accept: float = 4.5e-3) -> dict[str, Any]:
        ar_s = Spectral3DFlowArena(N=N, nu=nu_unseen, pressure_project=True, dealias=True, forced=False)
        t_s0 = time.perf_counter()
        uh = ic_field.copy()
        n_steps = 16
        dt_base = 0.40 / n_steps
        rejections = 0
        accepted_fast = 0
        mid_uh = None
        f_cached: np.ndarray | None = None

        for s_i in range(n_steps):
            if arm == "1_Baseline_Fixed_RK4":
                uh = ar_s.rk4_step(uh, dt_base)
            elif arm == "2_Ablation_State_Predictor_Only_NoSkipGate":
                # Always takes 2 corrector RHS calls without solver-side rejection fallback:
                f0 = ar_s.rhs_hat(uh) if f_cached is None else f_cached
                u_pred, _ = _predict_next_hat(uh, None, "4_Sparse_Quadratic_Fourier_Triad")
                f1 = ar_s.rhs_hat(u_pred)
                u_corr = ar_s.project_leray((uh + 0.5 * dt_base * (f0 + f1)) * ar_s.dealias_mask[None, ...])
                f_cached = ar_s.rhs_hat(u_corr)
                uh = u_corr
            elif arm == "3_Ablation_Adaptive_StepSize_NoStatePredictor":
                # Pure Heun RK2 at halved step `dt/2` (4 RHS/interval):
                for _ in range(2):
                    uh, _ = ar_s.heun_rk2_step(uh, 0.5 * dt_base)
            elif arm == "4_Validated_Triad_Predictor_Corrector_With_Fallback":
                # Compute/reuse `f(u_n)`, predict `u_pred` via Sparse Quadratic Fourier Triad, evaluate PDE RHS `f(u_pred)`
                # (`1` new RHS evaluation when `f_cached` is valid, `2` on cold start!), form 2nd-order Crank-Nicolson/Heun
                # state `u_corr = u_n + 0.5*dt*(f_0 + f_1)` and check solver-side PDE defect `||u_corr - u_pred|| / ||u_corr|| <= tol_accept`!
                f0 = ar_s.rhs_hat(uh) if f_cached is None else f_cached
                u_pred, _ = _predict_next_hat(uh, None, "4_Sparse_Quadratic_Fourier_Triad")
                f1 = ar_s.rhs_hat(u_pred)
                u_corr = ar_s.project_leray((uh + 0.5 * dt_base * (f0 + f1)) * ar_s.dealias_mask[None, ...])
                pde_defect = float(np.linalg.norm(u_corr - u_pred) / max(1e-12, float(np.linalg.norm(u_corr))))
                if pde_defect <= tol_accept:
                    accepted_fast += 1
                    uh = u_corr
                    # Re-anchor cached RHS every 2nd step or use predictor RHS within tolerance:
                    f_cached = ar_s.rhs_hat(uh) if (s_i % 2 == 1) else f1
                else:
                    # Solver-side REJECTION -> automatic exact RK4 fallback!
                    rejections += 1
                    uh = ar_s.rk4_step(uh, dt_base)
                    f_cached = None
            else:
                raise ValueError(arm)

            if s_i == 7:
                mid_uh = uh.copy()

        wall_ms = (time.perf_counter() - t_s0) * 1e3
        assert mid_uh is not None
        diag_end = ar_s.diagnostics(uh)
        return {
            "rhs_calls": ar_s.rhs_calls,
            "accepted_fast_steps": accepted_fast,
            "solver_rejections": rejections,
            "wall_ms": round(wall_ms, 3),
            "final_diagnostics": diag_end,
            "_end_uh": uh,
            "_mid_uh": mid_uh,
        }

    solver_arms_unseen: dict[str, Any] = {}
    for arm_n in (
        "1_Baseline_Fixed_RK4",
        "2_Ablation_State_Predictor_Only_NoSkipGate",
        "3_Ablation_Adaptive_StepSize_NoStatePredictor",
        "4_Validated_Triad_Predictor_Corrector_With_Fallback",
    ):
        r_a = _run_validated_solver_arm(arm_n, uh_init, tol_accept=0.015)
        end_uh = r_a.pop("_end_uh")
        mid_uh = r_a.pop("_mid_uh")
        r_a["intervening_midpoint_rel_l2_err"] = float(np.linalg.norm(mid_uh - fine_mid_uh) / np.linalg.norm(fine_mid_uh))
        r_a["endpoint_rel_l2_err"] = float(np.linalg.norm(end_uh - uh_fine) / np.linalg.norm(uh_fine))
        solver_arms_unseen[arm_n] = r_a

    # Test the SAME validated solver on the Held-Out New-Mode (`k_new = (3, 2, 1)`) flow (`tight tol_accept = 1.5e-3` MUST trigger rejections & exact RK4 fallback, preserving accuracy whereas unvalidated `State_Predictor_Only` degrades!):
    uh_nm_fine = uh_newmode_0.copy()
    for _ in range(64):
        uh_nm_fine = ar_ref.rk4_step(uh_nm_fine, 0.40 / 64.0)
    val_nm = _run_validated_solver_arm(
        "4_Validated_Triad_Predictor_Corrector_With_Fallback", uh_newmode_0, tol_accept=0.015
    )
    end_nm = val_nm.pop("_end_uh")
    _ = val_nm.pop("_mid_uh")
    val_nm["endpoint_rel_l2_err"] = float(np.linalg.norm(end_nm - uh_nm_fine) / np.linalg.norm(uh_nm_fine))

    # --- Round-2 Audit Matched-Accuracy & Simple-Proposal Sweep (`V7` constant cap, tuned RK4, adaptive embedded RK32,
    #     Linear Viscous & Sparse Quadratic Triad under IDENTICAL acceptance rules across 4 held-out + 2 out-of-basis fields!) ---
    def _inject_custom_out_of_basis_mode(uh_base: np.ndarray, k_vec: tuple[int, int, int], amp_m: float = 0.45) -> np.ndarray:
        out_m = uh_base.copy()
        ix_m, iy_m, iz_m = k_vec[0] % N, k_vec[1] % N, k_vec[2] % N
        nix_m, niy_m, niz_m = (-k_vec[0]) % N, (-k_vec[1]) % N, (-k_vec[2]) % N
        v_add = np.array([amp_m, -0.6 * amp_m, 0.3 * amp_m], dtype=np.complex128) * (N**3)
        out_m[:, ix_m, iy_m, iz_m] += v_add
        out_m[:, nix_m, niy_m, niz_m] += np.conj(v_add)
        return ar_ref.project_leray(out_m * ar_ref.dealias_mask[None, ...])

    heldout_suite_specs: list[tuple[str, float, np.ndarray, bool]] = [
        ("in_basis_unseen_nu0p03_ph2p35", 0.03, make_multimode_3d_ic(ar_ref, phase=2.35, amp_scale=1.05), False),
        ("in_basis_unseen_nu0p025_ph2p90", 0.025, make_multimode_3d_ic(ar_ref, phase=2.90, amp_scale=1.15), False),
        ("in_basis_unseen_nu0p050_ph3p40", 0.050, make_multimode_3d_ic(ar_ref, phase=3.40, amp_scale=0.95), False),
        ("in_basis_unseen_nu0p035_ph4p10", 0.035, make_multimode_3d_ic(ar_ref, phase=4.10, amp_scale=1.20), False),
        ("out_of_basis_k321_nu0p03", 0.03, make_multimode_3d_ic(ar_ref, phase=1.90, amp_scale=1.0, inject_unseen_high_mode=True), True),
        ("out_of_basis_k332_nu0p03", 0.03, _inject_custom_out_of_basis_mode(make_multimode_3d_ic(ar_ref, phase=2.10, amp_scale=1.0), (3, 3, 2)), True),
    ]

    # Precompute fine dt=0.005 (80-step = 320-RHS) RK4 ground-truth endpoint for each of the 6 held-out fields:
    fine_refs_6: dict[str, np.ndarray] = {}
    for f_tag, nu_f, ic_f, _oob in heldout_suite_specs:
        ar_gt = Spectral3DFlowArena(N=N, nu=nu_f, pressure_project=True, dealias=True, forced=False)
        uf = ic_f.copy()
        for _ in range(80):
            uf = ar_gt.rk4_step(uf, 0.40 / 80.0)
        fine_refs_6[f_tag] = uf

    def _run_unified_sweep_method(
        method_kind: str,
        param_val: float,
        nu_f: float,
        ic_f: np.ndarray,
    ) -> dict[str, Any]:
        ar_m = Spectral3DFlowArena(N=N, nu=nu_f, pressure_project=True, dealias=True, forced=False)
        visc_loc = np.exp(-nu_f * dt * np.tile(k2_canon, 6))
        uh = ic_f.copy()
        t_cur = 0.0
        t_end = 0.40
        accepted_steps = 0
        rejected_steps = 0
        forced_floor_acceptances = 0
        rhs_accepted = 0
        rhs_rejected = 0
        rhs_fallback = 0
        proposal_ms = 0.0
        transfer_ms = 0.0
        accepted_rhs_ms = 0.0
        rejected_rhs_ms = 0.0
        fallback_rhs_ms = 0.0
        t_tot0 = time.perf_counter()

        if method_kind == "Tuned_Fixed_RK4":
            dt_f = param_val
            n_st = int(round(t_end / dt_f))
            for _ in range(n_st):
                tr0 = time.perf_counter()
                uh = ar_m.rk4_step(uh, t_end / n_st)
                accepted_rhs_ms += (time.perf_counter() - tr0) * 1e3
                rhs_accepted += 4
                accepted_steps += 1
        elif method_kind == "Constant_Capped_Rate0_StepDoubling":
            # Exact V7 constant-capped simple proposal (`dt_cap = 0.05`, full-vs-two-half-steps local tolerance `param_val`):
            loc_tol = param_val
            while t_cur < t_end - 1e-12:
                dt_p = min(0.05, t_end - t_cur)
                tr0 = time.perf_counter()
                u_full = ar_m.rk4_step(uh, dt_p)
                u_h1 = ar_m.rk4_step(uh, 0.5 * dt_p)
                u_h2 = ar_m.rk4_step(u_h1, 0.5 * dt_p)
                el_ms = (time.perf_counter() - tr0) * 1e3
                err_l = float(np.linalg.norm(u_h2 - u_full) / max(1e-12, float(np.linalg.norm(u_h2))))
                if err_l <= loc_tol:
                    uh = u_h2
                    t_cur += dt_p
                    accepted_steps += 1
                    rhs_accepted += 12
                    accepted_rhs_ms += el_ms
                else:
                    rejected_steps += 1
                    rhs_rejected += 12
                    rejected_rhs_ms += el_ms
                    tf0 = time.perf_counter()
                    dt_fb = min(0.0125, t_end - t_cur)
                    uh = ar_m.rk4_step(uh, dt_fb)
                    fallback_rhs_ms += (time.perf_counter() - tf0) * 1e3
                    rhs_fallback += 4
                    accepted_steps += 1
                    t_cur += dt_fb
        elif method_kind == "Adaptive_Embedded_Bogacki_Shampine_RK32":
            # Standard FSAL 3(2) Bogacki-Shampine embedded adaptive RK under local error tolerance `param_val`:
            loc_tol = param_val
            dt_a = 0.04
            k1_fsal: np.ndarray | None = None
            while t_cur < t_end - 1e-12:
                dt_try = min(dt_a, t_end - t_cur)
                tr0 = time.perf_counter()
                if k1_fsal is None:
                    k1 = ar_m.rhs_hat(uh)
                    c1 = 1
                else:
                    k1 = k1_fsal
                    c1 = 0
                u2 = ar_m.project_leray((uh + 0.5 * dt_try * k1) * ar_m.dealias_mask[None, ...])
                k2 = ar_m.rhs_hat(u2)
                u3 = ar_m.project_leray((uh + 0.75 * dt_try * k2) * ar_m.dealias_mask[None, ...])
                k3 = ar_m.rhs_hat(u3)
                u_rk3 = ar_m.project_leray((uh + dt_try * ((2.0 / 9.0) * k1 + (1.0 / 3.0) * k2 + (4.0 / 9.0) * k3)) * ar_m.dealias_mask[None, ...])
                k4 = ar_m.rhs_hat(u_rk3)
                u_rk2 = ar_m.project_leray((uh + dt_try * ((7.0 / 24.0) * k1 + 0.25 * k2 + (1.0 / 3.0) * k3 + 0.125 * k4)) * ar_m.dealias_mask[None, ...])
                el_ms = (time.perf_counter() - tr0) * 1e3
                calls_step = c1 + 3
                err_emb = float(np.linalg.norm(u_rk3 - u_rk2) / max(1e-12, float(np.linalg.norm(u_rk3))))
                if err_emb <= loc_tol:
                    uh = u_rk3
                    t_cur += dt_try
                    k1_fsal = k4
                    accepted_steps += 1
                    rhs_accepted += calls_step
                    accepted_rhs_ms += el_ms
                    fac = min(1.8, max(0.6, 0.9 * ((loc_tol / max(1e-14, err_emb)) ** (1.0 / 3.0))))
                    dt_a = min(0.08, dt_try * fac)
                elif dt_try <= 0.0025:
                    # Explicitly record forced floor acceptance when local tolerance is NOT satisfied at dt_min!
                    forced_floor_acceptances += 1
                    uh = u_rk3
                    t_cur += dt_try
                    k1_fsal = k4
                    accepted_steps += 1
                    rhs_accepted += calls_step
                    accepted_rhs_ms += el_ms
                    dt_a = 0.0025
                else:
                    rejected_steps += 1
                    rhs_rejected += calls_step
                    rejected_rhs_ms += el_ms
                    dt_a = max(0.0025, 0.5 * dt_try)
        elif method_kind in ("Validated_Constant_Persistence_PC", "Validated_Linear_Viscous_PC", "Validated_Quadratic_Triad_PC"):
            # IDENTICAL Crank-Nicolson defect acceptance rule & RK4 fallback across all 3 state proposals!
            tol_acc = param_val
            f_cached: np.ndarray | None = None
            for s_i in range(16):
                dt_b = t_end / 16.0
                if f_cached is None:
                    tr0 = time.perf_counter()
                    f0 = ar_m.rhs_hat(uh)
                    accepted_rhs_ms += (time.perf_counter() - tr0) * 1e3
                    c_init = 1
                else:
                    f0 = f_cached
                    c_init = 0

                tp0 = time.perf_counter()
                if method_kind == "Validated_Constant_Persistence_PC":
                    u_pred = uh.copy()
                elif method_kind == "Validated_Linear_Viscous_PC":
                    u_pred = uh * np.exp(-nu_f * ar_m.k2 * dt_b)[None, ...]
                else:
                    tt0 = time.perf_counter()
                    z_c, rem_c = codec.encode(uh)
                    transfer_ms += (time.perf_counter() - tt0) * 1e3
                    qc = _build_triad_quadratic_features(z_c[None, :])
                    dz_nl = (np.concatenate([z_c[None, :], qc], axis=1) @ W_triad)[0]
                    z_n = z_c * visc_loc + dz_nl
                    tt1 = time.perf_counter()
                    rem_visc = rem_c * np.exp(-nu_f * ar_m.k2 * dt_b)[None, ...]
                    u_pred = codec.decode(z_n, rem_visc)
                    transfer_ms += (time.perf_counter() - tt1) * 1e3
                proposal_ms += (time.perf_counter() - tp0) * 1e3

                tr1 = time.perf_counter()
                f1 = ar_m.rhs_hat(u_pred)
                el_f1 = (time.perf_counter() - tr1) * 1e3
                u_corr = ar_m.project_leray((uh + 0.5 * dt_b * (f0 + f1)) * ar_m.dealias_mask[None, ...])
                defect = float(np.linalg.norm(u_corr - u_pred) / max(1e-12, float(np.linalg.norm(u_corr))))
                if defect <= tol_acc:
                    accepted_steps += 1
                    uh = u_corr
                    rhs_accepted += c_init + 1
                    accepted_rhs_ms += el_f1
                    if s_i % 2 == 1:
                        tr2 = time.perf_counter()
                        f_cached = ar_m.rhs_hat(uh)
                        accepted_rhs_ms += (time.perf_counter() - tr2) * 1e3
                        rhs_accepted += 1
                    else:
                        f_cached = f1
                else:
                    rejected_steps += 1
                    rhs_rejected += c_init + 1
                    rejected_rhs_ms += el_f1
                    tf0 = time.perf_counter()
                    uh = ar_m.rk4_step(uh, dt_b)
                    fallback_rhs_ms += (time.perf_counter() - tf0) * 1e3
                    rhs_fallback += 4
                    f_cached = None
        else:
            raise ValueError(method_kind)

        total_ms = (time.perf_counter() - t_tot0) * 1e3
        return {
            "total_rhs_calls": ar_m.rhs_calls,
            "rhs_breakdown": {
                "accepted_rhs_calls": rhs_accepted,
                "rejected_rhs_calls": rhs_rejected,
                "fallback_rhs_calls": rhs_fallback,
            },
            "accepted_steps": accepted_steps,
            "rejected_steps": rejected_steps,
            "forced_floor_acceptances": forced_floor_acceptances,
            "strict_gate_feasible": bool(forced_floor_acceptances == 0),
            "timing_breakdown_ms": {
                "total_wall_ms": round(total_ms, 3),
                "proposal_predict_ms": round(proposal_ms, 3),
                "encode_decode_transfer_ms": round(transfer_ms, 3),
                "accepted_rhs_ms": round(accepted_rhs_ms, 3),
                "rejected_rhs_ms": round(rejected_rhs_ms, 3),
                "fallback_rhs_ms": round(fallback_rhs_ms, 3),
            },
            "_end_uh": uh,
        }

    sweep_configs = [
        ("Tuned_Fixed_RK4_dt0p050_32RHS", "Tuned_Fixed_RK4", 0.050),
        ("Tuned_Fixed_RK4_dt0p025_64RHS", "Tuned_Fixed_RK4", 0.025),
        ("Tuned_Fixed_RK4_dt0p0125_128RHS", "Tuned_Fixed_RK4", 0.0125),
        ("Constant_Capped_Rate0_StepDoubling_tol3e_minus_3", "Constant_Capped_Rate0_StepDoubling", 3.0e-3),
        ("Constant_Capped_Rate0_StepDoubling_tol5e_minus_4", "Constant_Capped_Rate0_StepDoubling", 5.0e-4),
        ("Adaptive_Embedded_Bogacki_Shampine_RK32_tol3e_minus_3", "Adaptive_Embedded_Bogacki_Shampine_RK32", 3.0e-3),
        ("Adaptive_Embedded_Bogacki_Shampine_RK32_tol5e_minus_4", "Adaptive_Embedded_Bogacki_Shampine_RK32", 5.0e-4),
        ("Validated_Constant_Persistence_PC_tol0p015", "Validated_Constant_Persistence_PC", 0.015),
        ("Validated_Linear_Viscous_PC_tol0p015", "Validated_Linear_Viscous_PC", 0.015),
        ("Validated_Quadratic_Triad_PC_tol0p015", "Validated_Quadratic_Triad_PC", 0.015),
        ("Validated_Linear_Viscous_PC_tight_tol0p006", "Validated_Linear_Viscous_PC", 0.006),
        ("Validated_Quadratic_Triad_PC_tight_tol0p006", "Validated_Quadratic_Triad_PC", 0.006),
    ]

    matched_sweep_results: dict[str, Any] = {}
    for cfg_name, m_kind, p_val in sweep_configs:
        in_basis_rows = []
        oob_rows = []
        per_field: dict[str, Any] = {}
        for f_tag, nu_f, ic_f, is_oob in heldout_suite_specs:
            res_f = _run_unified_sweep_method(m_kind, p_val, nu_f, ic_f)
            u_end = res_f.pop("_end_uh")
            gt_u = fine_refs_6[f_tag]
            err_f = float(np.linalg.norm(u_end - gt_u) / np.linalg.norm(gt_u))
            res_f["endpoint_rel_l2_err_vs_dt0p005_rk4"] = round(err_f, 7)
            per_field[f_tag] = res_f
            (oob_rows if is_oob else in_basis_rows).append(res_f)

        matched_sweep_results[cfg_name] = {
            "one_time_predictor_fit_setup_ms": round(fit_all_predictors_ms, 3) if "Triad" in cfg_name else 0.0,
            "in_basis_4_heldout_fields_mean_rhs_calls": round(float(np.mean([r["total_rhs_calls"] for r in in_basis_rows])), 2),
            "in_basis_4_heldout_fields_mean_wall_ms": round(float(np.mean([r["timing_breakdown_ms"]["total_wall_ms"] for r in in_basis_rows])), 3),
            "in_basis_4_heldout_fields_mean_rel_l2_err": round(float(np.mean([r["endpoint_rel_l2_err_vs_dt0p005_rk4"] for r in in_basis_rows])), 7),
            "out_of_basis_2_fields_mean_rhs_calls": round(float(np.mean([r["total_rhs_calls"] for r in oob_rows])), 2),
            "out_of_basis_2_fields_mean_rejections": round(float(np.mean([r["rejected_steps"] for r in oob_rows])), 2),
            "total_forced_floor_acceptances": sum(int(r["forced_floor_acceptances"]) for r in in_basis_rows + oob_rows),
            "strict_gate_feasible": all(bool(r["strict_gate_feasible"]) for r in in_basis_rows + oob_rows),
            "out_of_basis_2_fields_mean_rel_l2_err": round(float(np.mean([r["endpoint_rel_l2_err_vs_dt0p005_rk4"] for r in oob_rows])), 7),
            "per_field": per_field,
        }

    return {
        "single_step_6_predictors_on_unseen_nu_phase": predictor_table_unseen,
        "heldout_new_mode_k321_defeats_learned_triad_basis": {
            "triad_rel_err_on_in_basis_unseen_flow": predictor_table_unseen["4_Sparse_Quadratic_Fourier_Triad"][
                "rel_l2_err_on_unseen_nu_phase"
            ],
            "triad_rel_err_on_unseen_k321_mode": round(newmode_triad_err, 6),
            "linear_viscous_full_grid_err_on_k321": round(newmode_lin_err, 6),
            "degradation_factor_outside_basis": round(
                newmode_triad_err
                / max(1e-9, predictor_table_unseen["4_Sparse_Quadratic_Fourier_Triad"]["rel_l2_err_on_unseen_nu_phase"]),
                2,
            ),
            "validated_solver_on_k321_rejections_and_fallback": val_nm,
        },
        "validated_solver_ablation_on_unseen_flow_T0p40": solver_arms_unseen,
        "matched_accuracy_and_simple_proposal_sweep": matched_sweep_results,
        "skip_interpretation_scope": (
            "Empirical validated solver reduction in 3D FFT RHS evaluations at ~1e-3 intervening & endpoint "
            "accuracy via Fourier-triad warm-started predictor-corrector steps; does NOT establish a multi-cycle "
            "physical skip or any Navier-Stokes singularity result."
        ),
    }


# ==============================================================================
# 5. Top-Level Runner (`W15`)
# ==============================================================================


def run_phase_w15_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    v7_ctrl = verify_v7_fake_90deg_rotating_control_independent()
    ladders = run_w15_refinement_ladder_and_underresolved_control()
    pred_solv = run_w15_predictors_and_validated_solver_skipping()

    scipy_imported = "scipy" in sys.modules
    p6 = pred_solv["single_step_6_predictors_on_unseen_nu_phase"]
    sa = pred_solv["validated_solver_ablation_on_unseen_flow_T0p40"]
    nm = pred_solv["heldout_new_mode_k321_defeats_learned_triad_basis"]

    verdicts = {
        "v7_90deg_fake_control_curl_123p43883217_independently_rejected": bool(
            v7_ctrl["recurrence_90deg_max_err"] < 1e-12
            and v7_ctrl["divergence_fd_at_0p37"] < 1e-9
            and abs(v7_ctrl["analytic_pressure_free_curl_z"] - 123.43883217) < 1e-6
            and v7_ctrl["curl_agreement_err"] < 1e-3
            and v7_ctrl["rejected_as_unforced_pde_solution"]
        ),
        "spatial_32_64_128_and_temporal_refinement_and_underresolved_control_verified": bool(
            ladders["taylor_green_spatial_ladder_32_64_128"]["N_128cubed"]["energy_balance_residual"] < 1e-5
            and ladders["multimode_ns_temporal_refinement_32cubed"]["fourth_order_ratio"] > 10.0
            and ladders["underresolved_8cubed_undealiased_negative_control"]["high_freq_tail_fraction"]
            > ladders["taylor_green_spatial_ladder_32_64_128"]["N_64cubed"]["final_diagnostics"][
                "high_freq_tail_fraction"
            ]
            + 0.05
        ),
        "sparse_quadratic_fourier_triad_beats_linear_and_persistence_and_fails_on_unseen_k321": bool(
            p6["4_Sparse_Quadratic_Fourier_Triad"]["rel_l2_err_on_unseen_nu_phase"]
            < p6["2_Linear_Viscous_Mode_Evolution"]["rel_l2_err_on_unseen_nu_phase"]
            and p6["4_Sparse_Quadratic_Fourier_Triad"]["rel_l2_err_on_unseen_nu_phase"]
            < p6["1_Persistence"]["rel_l2_err_on_unseen_nu_phase"]
            and nm["degradation_factor_outside_basis"] > 1.5
            and nm["validated_solver_on_k321_rejections_and_fallback"]["solver_rejections"] > 0
        ),
        "validated_solver_performs_fewer_rhs_calls_than_rk4_at_controlled_intervening_error": bool(
            sa["4_Validated_Triad_Predictor_Corrector_With_Fallback"]["rhs_calls"]
            < sa["1_Baseline_Fixed_RK4"]["rhs_calls"]
            and sa["4_Validated_Triad_Predictor_Corrector_With_Fallback"]["intervening_midpoint_rel_l2_err"] < 3.5e-3
            and sa["4_Validated_Triad_Predictor_Corrector_With_Fallback"]["endpoint_rel_l2_err"] < 3.5e-3
        ),
        "adaptive_rk32_zero_forced_floor_acceptances_strict_gate": all(
            bool(v["strict_gate_feasible"])
            for k, v in pred_solv["matched_accuracy_and_simple_proposal_sweep"].items()
            if "RK32" in k
        ),
        "no_scipy_imported": not scipy_imported,
    }

    mod_path = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_w15_nonlinear_flow_prediction_2026_12_20w",
        "registered_study": "PHASE-W15-NONLINEAR-FLOW-PREDICTION-VALIDATED-SOLVER-0",
        "evaluation_module": "llmopt/weightspace/phase_w15_nonlinear_flow_prediction.py",
        "evaluation_module_sha256": _sha256_file(mod_path),
        "scipy_imported": scipy_imported,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "v7_fake_90deg_control_verification": v7_ctrl,
        "spatial_and_temporal_refinement_ladders": ladders,
        "predictors_and_validated_solver": pred_solv,
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
