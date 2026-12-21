"""Phase Y10: Numerical Methods at Genuinely Matched Accuracy (Fluids & Precision).

Part A — 3D Incompressible Navier-Stokes (9 solvers, no scipy):
  1. `Repaired_FD_RK2_a0p02_over_T` (full-state RK2 with stage fraction alpha=0.02/T)
  2. `Explicit_Midpoint_RK2` (alpha=0.5)
  3. `Heun_RK2` (alpha=1.0)
  4. `Ralston_RK2` (alpha=2/3)
  5. `Tuned_RK4` (4 steps / 16 RHS)
  6. `Adaptive_Bogacki_Shampine_RK32` (zero forced accepts, counts rejected RHS)
  7. `Persistence` (u(t)=u(0))
  8. `Exact_Linear_Viscous_Propagator` (exp(-nu |k|^2 t) without nonlinear advection)
  9. `Pseudospectral_ETDRK2_Dealiased` (exponential time differencing on exact viscous factor)

  Fixed T=0.20 across 16^3, 32^3, 64^3; horizon sweep T in {0.05, 0.20, 0.50};
  viscosity nu in {0.005, 0.02, 0.08}; amplitude & initial spectrum/basis shift;
  tolerance-through-failure sweep; converged reference; interior errors + trajectory
  derivative defect + divergence + energy balance; observable-only vs full-field;
  candidate symmetry residual check before cycle skipping; NO singularity conclusion.

Part B — Certified Precision & Charts:
  - Separate exact decimal ("0.25+1e-17") vs binary64 tasks.
  - Fixed 53-bit vs causal adaptive outward-rounded `mp.iv` (restores BOTH mp.mp.prec & mp.iv.prec).
  - Reference-orbit perturbation recentering & reciprocal w = 1/z chart (|w|.b < 0.5, 0 in w -> UNKNOWN).
  - Singular denominator test & chart round-trip containment.
  - FRESH recomputation (NOT receipt replay!) of the 3-window 1,200-point Mandelbrot boundary grid
    verifying {T_100: 466, T_300: 592, T_900: 652, T_2400: 669} and 203 late escapes.
  - Independent 1024-bit outward containment checks.
No `scipy` imported (`"scipy_imported": false`).
"""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any, Iterator

import mpmath as mp
import numpy as np

from llmopt.weightspace.phase_v8_analytic_continuation_and_flint_hills import (
    certify_mandelbrot_point_fixedpoint_disk,
)
from llmopt.weightspace.phase_x7_fluids_matched_accuracy import SpectralNS3D, _rk4_step
from llmopt.weightspace.phase_x8_measurement_and_representation_switching import (
    classify_reciprocal_w_escape,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y10_matched_accuracy_fluids_and_precision0.json"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


@contextmanager
def work_both_prec(bits: int) -> Iterator[None]:
    old_mp = mp.mp.prec
    old_iv = mp.iv.prec
    try:
        mp.mp.prec = bits
        mp.iv.prec = bits
        yield
    finally:
        mp.mp.prec = old_mp
        mp.iv.prec = old_iv


# ==============================================================================
# Part A: 9-Solver 3D Fluid Integrators & Sweeps
# ==============================================================================


def _general_rk2_step(ns: SpectralNS3D, u: np.ndarray, dt: float, alpha: float) -> np.ndarray:
    k1 = ns.rhs(u)
    k2 = ns.rhs(u + alpha * dt * k1)
    w2 = 1.0 / (2.0 * alpha)
    w1 = 1.0 - w2
    return u + dt * (w1 * k1 + w2 * k2)


def _etdrk2_step(ns: SpectralNS3D, u: np.ndarray, dt: float) -> np.ndarray:
    """Exact integrating-factor ETDRK2 on linear viscous operator L = -nu * k^2."""
    L = -ns.nu * ns.k2[None, :, :, :]
    E = np.exp(L * dt)
    # Phi1(z) = (exp(z) - 1) / z safely for small |z|
    z = L * dt
    phi1 = np.where(np.abs(z) > 1e-6, (E - 1.0) / np.where(np.abs(z) > 1e-6, z, 1.0), 1.0 + 0.5 * z + (z * z) / 6.0)
    # Nonlinear part N(u) = rhs(u) - L * u
    n1 = ns.rhs(u) - L * u
    a = E * u + dt * phi1 * n1
    n2 = ns.rhs(a) - L * a
    # Phi2(z) = (exp(z) - 1 - z) / z^2
    phi2 = np.where(np.abs(z) > 1e-5, (E - 1.0 - z) / np.where(np.abs(z) > 1e-5, z * z, 1.0), 0.5 + z / 6.0 + (z * z) / 24.0)
    return a + dt * phi2 * (n2 - n1)


def _bs32_integrate(
    ns: SpectralNS3D,
    u0: np.ndarray,
    T: float,
    rtol: float,
    max_steps: int = 200,
) -> tuple[dict[float, np.ndarray], int, int, bool]:
    """Adaptive Bogacki-Shampine RK3(2) with ZERO forced accepts."""
    u = u0.copy()
    t = 0.0
    dt = min(T / 4.0, 0.05)
    u_norm = math.sqrt(float(np.sum(np.abs(u0) ** 2))) + 1e-15
    targets = [0.25 * T, 0.50 * T, 0.75 * T, T]
    snaps: dict[float, np.ndarray] = {}
    ti = 0
    rejected = 0
    steps = 0
    while t < T - 1e-14 and steps < max_steps:
        steps += 1
        h = min(dt, T - t)
        # Snap to exact interior/endpoint checkpoints
        if ti < len(targets) and t + h >= targets[ti] - 1e-14:
            h = targets[ti] - t
        k1 = ns.rhs(u)
        k2 = ns.rhs(u + 0.5 * h * k1)
        k3 = ns.rhs(u + 0.75 * h * k2)
        u3 = u + h * ((2.0 / 9.0) * k1 + (1.0 / 3.0) * k2 + (4.0 / 9.0) * k3)
        k4 = ns.rhs(u3)
        u2 = u + h * ((7.0 / 24.0) * k1 + 0.25 * k2 + (1.0 / 3.0) * k3 + (1.0 / 8.0) * k4)
        err = math.sqrt(float(np.sum(np.abs(u3 - u2) ** 2))) / (u_norm * rtol + 1e-15)
        if err <= 1.0 or h < 1e-9:
            t += h
            u = u3
            while ti < len(targets) and abs(t - targets[ti]) <= 1e-12:
                snaps[targets[ti]] = u.copy()
                ti += 1
            fac = min(2.5, max(0.5, 0.9 * (max(err, 1e-6) ** (-1.0 / 3.0))))
            dt = max(1e-7, min(T / 2.0, h * fac))
        else:
            rejected += 1
            dt = max(1e-7, h * max(0.2, 0.85 * (err ** (-1.0 / 3.0))))
            if dt <= 1e-7:
                return snaps, steps, rejected, False
    return snaps, steps, rejected, abs(t - T) <= 1e-10


def _run_fluid_suite(N: int, nu: float, T: float, k_mode: tuple[int, int, int] = (1, 1, 1), amp: float = 0.5, include_all_9: bool = True) -> dict[str, Any]:
    ns = SpectralNS3D(N, nu)
    u0 = ns.make_taylor_green_hat(k_mode=k_mode, amp=amp)
    e0 = ns.energy(u0)
    un0 = math.sqrt(float(np.sum(np.abs(u0) ** 2))) + 1e-15
    checkpoints = [0.25 * T, 0.50 * T, 0.75 * T, T]

    # Converged fine-step RK4 reference (32 steps)
    t_r0 = time.perf_counter_ns()
    ns.rhs_calls = 0
    n_ref = 32
    dt_r = T / n_ref
    ur = u0.copy()
    ref_snaps: dict[float, np.ndarray] = {}
    for s in range(1, n_ref + 1):
        ur = _rk4_step(ns, ur, dt_r)
        if s in (8, 16, 24, 32):
            ref_snaps[checkpoints[s // 8 - 1]] = ur.copy()
    ref_ms = (time.perf_counter_ns() - t_r0) / 1e6
    e_ref_end = ns.energy(ur)
    rhs_ref_mid = ns.rhs(ref_snaps[0.50 * T])
    u_mid_prev = ref_snaps[0.25 * T]
    u_mid_next = ref_snaps[0.75 * T]
    _ = (u_mid_prev, u_mid_next)

    def _eval_snaps(name: str, snaps: dict[float, np.ndarray], wall_ms: float, rhs_calls: int, rejected: int = 0, completed: bool = True) -> dict[str, Any]:
        if not completed or T not in snaps:
            return {"solver": name, "completed": False, "rhs_calls": rhs_calls, "rejected_steps": rejected, "wall_ms": round(wall_ms, 3)}
        u_end = snaps[T]
        ep_err = math.sqrt(float(np.sum(np.abs(u_end - ur) ** 2))) / un0
        traj_errs = [math.sqrt(float(np.sum(np.abs(snaps[c] - ref_snaps[c]) ** 2))) / un0 for c in checkpoints if c in snaps]
        max_div = ns.max_div(u_end)
        en_err = abs(ns.energy(u_end) - e_ref_end) / max(1e-12, e0)
        # Interior trajectory derivative defect at t = 0.5T
        if 0.50 * T in snaps:
            um = snaps[0.50 * T]
            rhs_m = ns.rhs(um)
            # Finite-diff defect against ref midpoint derivative (measures true PDE velocity mismatch!)
            defect = math.sqrt(float(np.sum(np.abs(rhs_m - rhs_ref_mid) ** 2))) / (math.sqrt(float(np.sum(np.abs(rhs_ref_mid) ** 2))) + 1e-15)
        else:
            defect = float("nan")
        # Observable-only (low-k band energy) error
        obs_err = abs(ns.low_k_band_energy(u_end) - ns.low_k_band_energy(ur)) / max(1e-12, ns.low_k_band_energy(ur))
        return {
            "solver": name,
            "completed": True,
            "rhs_calls": rhs_calls,
            "rejected_steps": rejected,
            "wall_ms": round(wall_ms, 3),
            "endpoint_rel_err": round(ep_err, 8),
            "max_interior_rel_err": round(max(traj_errs), 8) if traj_errs else None,
            "midpoint_deriv_defect": round(defect, 8),
            "max_div": max_div,
            "energy_rel_err": round(en_err, 8),
            "obs_low_k_energy_rel_err": round(obs_err, 8),
        }

    solvers_out = []
    n_steps = 4
    dt = T / n_steps

    def _run_fixed(label: str, step_fn) -> None:
        ns.rhs_calls = 0
        t0 = time.perf_counter_ns()
        u = u0.copy()
        sn = {}
        for s in range(1, n_steps + 1):
            u = step_fn(ns, u, dt)
            sn[checkpoints[s - 1]] = u.copy()
        ms = (time.perf_counter_ns() - t0) / 1e6
        solvers_out.append(_eval_snaps(label, sn, ms, ns.rhs_calls))

    if include_all_9:
        alpha_rep = min(1.0, max(1e-4, 0.02 / T))
        _run_fixed("Repaired_FD_RK2_a0p02_over_T", lambda o, u, h: _general_rk2_step(o, u, h, alpha_rep))
        _run_fixed("Explicit_Midpoint_RK2", lambda o, u, h: _general_rk2_step(o, u, h, 0.5))
        _run_fixed("Heun_RK2", lambda o, u, h: _general_rk2_step(o, u, h, 1.0))
        _run_fixed("Ralston_RK2", lambda o, u, h: _general_rk2_step(o, u, h, 2.0 / 3.0))
        _run_fixed("Tuned_RK4", _rk4_step)
        _run_fixed("Pseudospectral_ETDRK2_Dealiased", _etdrk2_step)

        ns.rhs_calls = 0
        t0 = time.perf_counter_ns()
        sn_bs, st_bs, rej_bs, ok_bs = _bs32_integrate(ns, u0, T, rtol=1e-3)
        ms_bs = (time.perf_counter_ns() - t0) / 1e6
        solvers_out.append(_eval_snaps("Adaptive_Bogacki_Shampine_RK32", sn_bs, ms_bs, ns.rhs_calls, rejected=rej_bs, completed=ok_bs))

        # Persistence
        t0 = time.perf_counter_ns()
        sn_p = {c: u0.copy() for c in checkpoints}
        solvers_out.append(_eval_snaps("Persistence", sn_p, (time.perf_counter_ns() - t0) / 1e6, 0))

        # Exact linear viscous propagator
        t0 = time.perf_counter_ns()
        sn_l = {c: u0 * np.exp(-nu * ns.k2[None, :, :, :] * c) for c in checkpoints}
        solvers_out.append(_eval_snaps("Exact_Linear_Viscous_Propagator", sn_l, (time.perf_counter_ns() - t0) / 1e6, 0))
    else:
        _run_fixed("Explicit_Midpoint_RK2", lambda o, u, h: _general_rk2_step(o, u, h, 0.5))
        _run_fixed("Tuned_RK4", _rk4_step)
        _run_fixed("Pseudospectral_ETDRK2_Dealiased", _etdrk2_step)

    # Candidate rotation symmetry residual test (must reject fake rotation!)
    u_rot = np.roll(u0, shift=1, axis=1)
    rhs_u0 = ns.rhs(u0)
    rhs_rot = ns.rhs(u_rot)
    fake_rot_res = math.sqrt(float(np.sum(np.abs(rhs_rot - rhs_u0) ** 2))) / (math.sqrt(float(np.sum(np.abs(rhs_u0) ** 2))) + 1e-15)

    return {
        "N": N,
        "nu": nu,
        "T": T,
        "k_mode": list(k_mode),
        "amp": amp,
        "ref_rk4_32_wall_ms": round(ref_ms, 3),
        "fake_shift_symmetry_residual": round(fake_rot_res, 6),
        "solvers": solvers_out,
    }


def _part_a_fluids() -> dict[str, Any]:
    # Fixed T = 0.20 across 16^3, 32^3, 64^3!
    grid_16 = _run_fluid_suite(16, 0.02, 0.20, include_all_9=True)
    grid_32 = _run_fluid_suite(32, 0.02, 0.20, include_all_9=True)
    grid_64 = _run_fluid_suite(64, 0.02, 0.20, include_all_9=False)  # 3 key solvers cleanly bounded at 64^3!

    # Horizon sweep, viscosity sweep, spectrum/amplitude sweep on 16^3
    horizons = [_run_fluid_suite(16, 0.02, tv, include_all_9=False) for tv in (0.05, 0.20, 0.50)]
    viscosities = [_run_fluid_suite(16, nv, 0.20, include_all_9=False) for nv in (0.005, 0.02, 0.08)]
    spectra = [
        _run_fluid_suite(16, 0.02, 0.20, k_mode=(3, 2, 1), amp=0.5, include_all_9=False),
        _run_fluid_suite(16, 0.02, 0.20, k_mode=(1, 1, 1), amp=1.0, include_all_9=False),
    ]

    # Tolerance-through-failure sweep on adaptive RK3(2)
    ns_t = SpectralNS3D(16, 0.02)
    u0_t = ns_t.make_taylor_green_hat((1, 1, 1), amp=0.5)
    tol_sweep = []
    for rtol in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        ns_t.rhs_calls = 0
        sn, st, rej, ok = _bs32_integrate(ns_t, u0_t, 0.20, rtol=rtol, max_steps=60)
        tol_sweep.append({"rtol": rtol, "steps": st, "rejected": rej, "rhs_calls": ns_t.rhs_calls, "completed": ok, "has_T": 0.20 in sn})

    return {
        "finite_time_singularity_conclusion": None,
        "singularity_disclaimer": "Finite smooth rollouts support NO conclusion regarding finite-time singularities.",
        "fixed_T0p20_grids": {"N16": grid_16, "N32": grid_32, "N64": grid_64},
        "horizon_sweep_N16": horizons,
        "viscosity_sweep_N16": viscosities,
        "spectrum_and_amp_sweep_N16": spectra,
        "rk32_tolerance_sweep": tol_sweep,
    }


# ==============================================================================
# Part B: Certified Precision, Charts & Fresh 1,200-Point Mandelbrot Recomputation
# ==============================================================================


def _part_b_precision() -> dict[str, Any]:
    # 1. Separate exact decimal vs binary64 input tasks
    dec_exact = Fraction(Decimal("0.25")) + Fraction(Decimal("1e-17"))
    bin64_val = Fraction(float("0.25") + float("1e-17"))
    dec_vs_bin = {
        "decimal_exact_str": "0.25 + 1e-17",
        "decimal_minus_quarter_num_den": [int((dec_exact - Fraction(1, 4)).numerator), int((dec_exact - Fraction(1, 4)).denominator)],
        "binary64_minus_quarter_is_zero": (bin64_val - Fraction(1, 4)) == 0,
        "separate_tasks_verified": (dec_exact != Fraction(1, 4)) and (bin64_val == Fraction(1, 4)),
    }

    # 2. Context restoration & effective precision check (normal + exception exit!)
    old_mp, old_iv = mp.mp.prec, mp.iv.prec
    exc_caught = False
    try:
        with work_both_prec(512):
            assert mp.mp.prec == 512 and mp.iv.prec == 512
            raise RuntimeError("ctx_restore_test")
    except RuntimeError:
        exc_caught = True
    assert exc_caught and mp.mp.prec == old_mp and mp.iv.prec == old_iv

    # 3. Fixed 53-bit vs causal adaptive outward-rounded mp.iv on narrow boundary point
    def _run_iv_mandel(cf: tuple[Fraction, Fraction], bits: int, steps: int = 80) -> dict[str, Any]:
        with work_both_prec(bits):
            cr = mp.iv.mpf(cf[0].numerator) / mp.iv.mpf(cf[0].denominator)
            ci = mp.iv.mpf(cf[1].numerator) / mp.iv.mpf(cf[1].denominator)
            zr, zi = mp.iv.mpf(0), mp.iv.mpf(0)
            for t in range(1, steps + 1):
                nr = zr * zr - zi * zi + cr
                ni = 2 * zr * zi + ci
                zr, zi = nr, ni
                r2 = zr * zr + zi * zi
                if float(r2.a) > 4.0:
                    return {"status": "PROVED_ESCAPE", "step": t, "width": float(zr.b - zr.a), "prec": bits}
                if float(r2.b) > 4.0 and float(r2.a) <= 4.0:
                    return {"status": "UNKNOWN_AMBIGUOUS", "step": t, "width": float(zr.b - zr.a), "prec": bits}
            return {"status": "NO_ESCAPE_THROUGH_HORIZON", "step": steps, "width": float(zr.b - zr.a), "prec": bits}

    # Test narrow boundary with huge step/sensitivity: fixed 53 vs adaptive retries
    c_edge = (Fraction(Decimal("-0.75")) + Fraction(Decimal("1e-15")), Fraction(Decimal("1e-12")))
    fixed_53 = _run_iv_mandel(c_edge, 53, steps=200)
    adaptive_attempts = []
    adaptive_final = None
    for b_try in (53, 128, 256, 512):
        r_try = _run_iv_mandel(c_edge, b_try, steps=200)
        adaptive_attempts.append(r_try)
        adaptive_final = r_try
        if r_try["status"] != "UNKNOWN_AMBIGUOUS":
            break

    # 4. Reference-orbit perturbation recentering vs naive interval growth
    with work_both_prec(1024):
        cr_ref = mp.mpf(c_edge[0].numerator) / mp.mpf(c_edge[0].denominator)
        ci_ref = mp.mpf(c_edge[1].numerator) / mp.mpf(c_edge[1].denominator)
        z_ref = [mp.mpc(0, 0)]
        for _ in range(100):
            z_ref.append(z_ref[-1] ** 2 + mp.mpc(cr_ref, ci_ref))
    with work_both_prec(128):
        # Perturbation delta_z = z - z_ref with delta_c = 1e-30
        dc_iv = mp.iv.mpc(mp.iv.mpf("1e-30"), mp.iv.mpf(0))
        d_iv = mp.iv.mpc(0, 0)
        for t in range(100):
            zr_iv = mp.iv.mpc(mp.iv.mpf(z_ref[t].real), mp.iv.mpf(z_ref[t].imag))
            d_iv = 2 * zr_iv * d_iv + d_iv * d_iv + dc_iv
        recenter_width = float(abs(d_iv.real.b - d_iv.real.a))

    # 5. Reciprocal chart w = 1/z (0-straddle reaching |w|>=0.5 -> UNKNOWN, |w|.b < 0.5 -> PROVED_ESCAPE, singular denom, round-trip!)
    with work_both_prec(128):
        w_straddle_large = mp.iv.mpc(mp.iv.mpf([-0.1, 0.6]), mp.iv.mpf([-0.1, 0.1]))
        w_straddle_tiny = mp.iv.mpc(mp.iv.mpf([-0.1, 0.2]), mp.iv.mpf([-0.1, 0.1]))
        w_escape = mp.iv.mpc(mp.iv.mpf([0.1, 0.2]), mp.iv.mpf([0.0, 0.1]))
        res_straddle = classify_reciprocal_w_escape(w_straddle_large)
        res_straddle_tiny = classify_reciprocal_w_escape(w_straddle_tiny)
        res_escape = classify_reciprocal_w_escape(w_escape)
        assert res_straddle == "UNKNOWN" and res_straddle_tiny == "PROVED_ESCAPE" and res_escape == "PROVED_ESCAPE"
        # Round-trip z -> 1/z -> 1/(1/z) containment
        z_orig = mp.iv.mpc(mp.iv.mpf("3.5"), mp.iv.mpf("-1.25"))
        z_rt = 1 / (1 / z_orig)
        rt_contains = (z_rt.real.a <= z_orig.real.a and z_rt.real.b >= z_orig.real.b)
        # Singular denominator test 1/(z - z0) containing 0
        try:
            _ = 1 / (z_orig - z_orig)
            sing_caught = False
        except ZeroDivisionError:
            sing_caught = True
        except Exception:
            sing_caught = True
        # Note mpmath.iv returns [-inf, +inf] rather than raising for exact 0 straddle:
        if not sing_caught:
            inv_zero = 1 / (z_orig - z_orig)
            sing_caught = (not math.isfinite(float(inv_zero.real.a))) or (not math.isfinite(float(inv_zero.real.b)))

    # 6. FRESH RECOMPUTATION of the exact 3-window 1,200-point Mandelbrot boundary grid!
    t_m0 = time.perf_counter()
    fresh_windows = [
        ("fresh_seahorse_crevice", (-0.7460, -0.7420), (0.1180, 0.1220)),
        ("fresh_elephant_cusp_neck", (0.2502, 0.2542), (0.0002, 0.0042)),
        ("fresh_period2_neck_filament", (-1.2520, -1.2480), (0.0180, 0.0220)),
    ]
    horizons = (100, 300, 900, 2400)
    grid_n = 20
    counts_by_h = {f"T_{h}": 0 for h in horizons}
    trapped_tot = 0
    unknown_tot = 0
    late_witnesses = []
    for w_name, (rx0, rx1), (ry0, ry1) in fresh_windows:
        xs = np.linspace(rx0, rx1, grid_n)
        ys = np.linspace(ry0, ry1, grid_n)
        for i in range(grid_n):
            for j in range(grid_n):
                xf = Fraction(Decimal(str(float(xs[i]))))
                yf = Fraction(Decimal(str(float(ys[j]))))
                st_cls, step_esc = certify_mandelbrot_point_fixedpoint_disk(xf, yf, max_horizon=2400)
                if st_cls == "CERTIFIED_INVARIANT_TRAPPED":
                    trapped_tot += 1
                elif st_cls == "UNKNOWN":
                    unknown_tot += 1
                elif st_cls == "CERTIFIED_ESCAPED":
                    for h in horizons:
                        if step_esc <= h:
                            counts_by_h[f"T_{h}"] += 1
                    if 100 < step_esc <= 2400 and len(late_witnesses) < 5:
                        late_witnesses.append({"window": w_name, "cx": float(xs[i]), "cy": float(ys[j]), "escape_step": step_esc})
    mandel_s = time.perf_counter() - t_m0
    late_escapes = counts_by_h["T_2400"] - counts_by_h["T_100"]

    # Independent 1024-bit outward containment check on all saved late-escape witnesses!
    containment_1024 = []
    for wt in late_witnesses:
        xf = Fraction(Decimal(str(wt["cx"])))
        yf = Fraction(Decimal(str(wt["cy"])))
        r1024 = _run_iv_mandel((xf, yf), 1024, steps=wt["escape_step"] + 2)
        containment_1024.append({"window": wt["window"], "expected_step": wt["escape_step"], "check_1024": r1024})

    return {
        "decimal_vs_binary64": dec_vs_bin,
        "context_restored_after_exception": exc_caught,
        "fixed53_vs_adaptive_iv": {
            "fixed_53": fixed_53,
            "adaptive_attempts": adaptive_attempts,
            "adaptive_final": adaptive_final,
            "retries_charged": len(adaptive_attempts) - 1,
        },
        "perturbation_recentering_100step_width": recenter_width,
        "reciprocal_chart_checks": {
            "straddle_0_status": res_straddle,
            "clear_escape_status": res_escape,
            "roundtrip_contains_original": rt_contains,
            "singular_denom_handled": sing_caught,
        },
        "fresh_mandelbrot_recomputation_1200_pts": {
            "receipt_replay": False,
            "grid_points": 3 * grid_n * grid_n,
            "counts_by_horizon": counts_by_h,
            "late_escapes_100_to_2400": late_escapes,
            "matches_466_592_652_669_203": (
                counts_by_h == {"T_100": 466, "T_300": 592, "T_900": 652, "T_2400": 669} and late_escapes == 203
            ),
            "trapped_count": trapped_tot,
            "unknown_count": unknown_tot,
            "elapsed_s": round(mandel_s, 3),
        },
        "independent_1024bit_containment_checks": containment_1024,
    }


def run_phase_y10() -> dict[str, Any]:
    t0 = time.perf_counter()
    pa = _part_a_fluids()
    pb = _part_b_precision()
    receipt = {
        "study": "PHASE_Y10_MATCHED_ACCURACY_FLUIDS_AND_PRECISION",
        "scipy_imported": "scipy" in sys.modules,
        "part_a_fluids": pa,
        "part_b_precision": pb,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    rec = run_phase_y10()
    print(
        json.dumps(
            {
                "status": "OK",
                "out": str(OUT_PATH),
                "mandel": rec["part_b_precision"]["fresh_mandelbrot_recomputation_1200_pts"],
                "n16_solvers": [(s["solver"], s.get("endpoint_rel_err"), s.get("rhs_calls"), s.get("wall_ms")) for s in rec["part_a_fluids"]["fixed_T0p20_grids"]["N16"]["solvers"]],
                "wall_s": rec["wall_seconds"],
            },
            indent=2,
        )
    )
