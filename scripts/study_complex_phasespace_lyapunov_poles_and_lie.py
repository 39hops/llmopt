"""Phase H `§§7–10 COMPLEX-PHASESPACE-0-LYAPUNOV-0-POLES-0-AND-LIE-0`:
1. `COMPLEXIFIED-HAMILTONIAN-PHASESPACE-0` (§7): Evaluates holomorphic `complex128` + `mpmath`
   double-pendulum and analytic single-pendulum slices across 5 initial-condition families
   and 6 explicit outcome categories (`THRESHOLD_CROSSING`, `BOUNDED_TO_CUTOFF`,
   `UNRESOLVED_RIGHT_CENSORED`, `NEAR_SINGULAR_MASS_MATRIX`, `INTEGRATION_TOL_FAILURE`,
   `ESTABLISHED_FINITE_TIME_DIVERGENCE`), verifying Schwarz reflection `Phi_t(conj(z)) = conj(Phi_t(z))`,
   complex energy conservation coexisting with unbounded escape, global boundedness of `q = i*y`,
   and certified finite-time elliptic blowup of `q = pi + i*y`.
2. `COMPLEX-LYAPUNOV-BRIDGE-0` (§8): Cancellation-free `O(h^2)` complex-step tangent derivatives
   vs finite-difference V-curve floor + 5-regime imaginary escape-time scaling `T_leave(h)` vs FTLE.
3. `COMPLEX-POLE-REPRESENTATION-0` (§9): Complex mass-matrix singularities `k*pi +/- i*arcosh(sqrt(2))`,
   5-class singularity taxonomy, Bernstein-ellipse Chebyshev decay, and 6-representation comparison
   with Froissart spurious-doublet filtering.
4. `LIE-SERIES-OPERATOR-REPRESENTATION-0` (§10): `L_F g = {g, H}`, exact 4D linear harmonic-oscillator
   closure, automatic Taylor-Lie jet recursion, Padé resummation, and multi-query amortization.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mpmath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.complex_hamiltonian_and_lie import (  # noqa: E402
    double_pendulum_vf_complex,
    evaluate_single_pendulum_analytic_complex_slices,
    integrate_complex_dp_classified,
    run_complex_lyapunov_bridge_study,
    run_complex_pole_representation_study,
    run_lie_series_operator_study,
)

BASELINE_MAIN_SHA = "86a45e2ccfd76f17400ce6729d9995c82c864192"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def run_complexified_phasespace_study() -> dict[str, Any]:
    # 1. Schwarz reflection / conjugation equivariance Phi_t(conj(z)) = conj(Phi_t(z))
    # across 6 complex initial states (and mpmath dps=60 cross-check on a complex trajectory):
    conj_test_ics = [
        np.array([0.5 + 0.0j, -0.3 + 0.0j, 1.2 + 0.04j, -0.7 + 0.0j]),
        np.array([1.1 + 0.0j, -0.8 + 0.0j, 0.9 + 0.08j, 0.4 - 0.05j]),
        np.array([0.2 + 0.03j, -0.1 - 0.02j, 0.6 + 0.10j, -0.4 + 0.06j]),
        np.array([1.7 + 0.0j, -1.2 + 0.0j, 0.8 + 0.15j, -0.6 + 0.0j]),
    ]
    max_conj_state_err = 0.0
    max_conj_leave_diff = 0.0
    for z0_c in conj_test_ics:
        r_pos = integrate_complex_dp_classified(z0_c, t_cutoff=4.0, dt_base=0.005, im_threshold=0.60)
        r_bar = integrate_complex_dp_classified(np.conj(z0_c), t_cutoff=4.0, dt_base=0.005, im_threshold=0.60)
        max_conj_state_err = max(max_conj_state_err, float(np.max(np.abs(np.conj(r_pos["z_end"]) - r_bar["z_end"]))))
        if r_pos["t_leave"] is not None and r_bar["t_leave"] is not None:
            max_conj_leave_diff = max(max_conj_leave_diff, abs(r_pos["t_leave"] - r_bar["t_leave"]))

    # mpmath dps=60 cross-check of complex128 RK4 trajectory at t = 1.0:
    z0_mp_test = np.array([0.6 + 0.0j, -0.4 + 0.0j, 1.1 + 0.05j, -0.5 + 0.02j], dtype=np.complex128)
    z_c128 = z0_mp_test.copy()
    dt_m = 0.0025
    for _ in range(400):
        k1, _ = double_pendulum_vf_complex(z_c128)
        k2, _ = double_pendulum_vf_complex(z_c128 + 0.5 * dt_m * k1)
        k3, _ = double_pendulum_vf_complex(z_c128 + 0.5 * dt_m * k2)
        k4, _ = double_pendulum_vf_complex(z_c128 + dt_m * k3)
        z_c128 = z_c128 + (dt_m / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 60
    try:
        zm = [mpmath.mpc(float(v.real), float(v.imag)) for v in z0_mp_test]
        dtm = mpmath.mpf("0.0025")

        def _vfm(zv: list[Any]) -> list[Any]:
            cc = mpmath.cos(zv[0] - zv[1])
            ss = mpmath.sin(zv[0] - zv[1])
            dd = 2 - cc * cc
            dq1 = (zv[2] - cc * zv[3]) / dd
            dq2 = (2 * zv[3] - cc * zv[2]) / dd
            dh0 = ss * dq1 * dq2
            return [dq1, dq2, -dh0 - 2 * mpmath.sin(zv[0]), dh0 - mpmath.sin(zv[1])]

        for _ in range(400):
            k1 = _vfm(zm)
            k2 = _vfm([zm[j] + (dtm / 2) * k1[j] for j in range(4)])
            k3 = _vfm([zm[j] + (dtm / 2) * k2[j] for j in range(4)])
            k4 = _vfm([zm[j] + dtm * k3[j] for j in range(4)])
            zm = [zm[j] + (dtm / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(4)]
        z_mp_ref = np.array([complex(float(mpmath.re(v)), float(mpmath.im(v))) for v in zm], dtype=np.complex128)
        c128_vs_mp60_err = float(np.linalg.norm(z_c128 - z_mp_ref))
    finally:
        mpmath.mp.dps = old_dps

    # 2. Evaluate all 5 initial-condition families & record 6-category outcome counts:
    # IC1: Fixed real angles (q1=1.35, q2=-0.85), complex p1 = p1_re + i * p1_im, real p2 = 0.40
    # Over a 25 x 16 grid (p1_re in [-2.5, 2.5], p1_im in log/signed levels near real axis!)
    re_grid = np.linspace(-2.4, 2.4, 25)
    im_levels = [0.002, 0.006, 0.018, 0.054, 0.16, 0.40]
    ic1_counts: dict[str, int] = {}
    ic1_strip_leave_times: list[list[float]] = []
    near_axis_sign_changes_by_im: dict[str, int] = {}

    for im_v in im_levels:
        row_t: list[float] = []
        outcomes_line: list[str] = []
        for re_v in re_grid:
            z0 = np.array([1.35 + 0.0j, -0.85 + 0.0j, re_v + 1.0j * im_v, 0.40 + 0.0j], dtype=np.complex128)
            rc = integrate_complex_dp_classified(z0, t_cutoff=7.0, dt_base=0.008, im_threshold=0.65)
            oc = rc["outcome"]
            ic1_counts[oc] = ic1_counts.get(oc, 0) + 1
            t_val = rc["t_leave"] if rc["t_leave"] is not None else 7.0
            row_t.append(round(float(t_val), 3))
            outcomes_line.append(oc)
        ic1_strip_leave_times.append(row_t)
        # Count local variations / non-monotone reversals in leave time along Re(p1) as intricacy metric:
        diffs = np.diff(row_t)
        reversals = int(np.sum(diffs[:-1] * diffs[1:] < -1e-4))
        near_axis_sign_changes_by_im[f"im_{im_v}"] = reversals

    # IC2: Common complex-phase rotated momenta p = exp(i * theta) * p_real:
    ic2_rows: list[dict[str, Any]] = []
    for theta_deg in (0.0, 2.0, 10.0, 30.0, 60.0, 90.0):
        ph = np.exp(1.0j * math.radians(theta_deg))
        z0 = np.array([0.8 + 0.0j, -0.4 + 0.0j, 1.5 * ph, -0.9 * ph], dtype=np.complex128)
        rc = integrate_complex_dp_classified(z0, t_cutoff=6.0, dt_base=0.006, im_threshold=0.80)
        ic2_rows.append(
            {
                "phase_deg": theta_deg,
                "outcome": rc["outcome"],
                "t_leave": rc["t_leave"],
                "min_abs_det_D": rc["min_abs_det_D"],
                "rel_complex_energy_drift": rc["rel_complex_energy_drift"],
            }
        )

    # IC3: Purely imaginary momentum controls (small vs large imaginary kick at hanging equilibrium q=(0,0) vs inverted q=(pi,pi)):
    ic3_hanging_small = integrate_complex_dp_classified(
        np.array([0.0j, 0.0j, 0.18j, -0.10j]), t_cutoff=8.0, dt_base=0.005, im_threshold=0.60
    )
    ic3_inverted_kick = integrate_complex_dp_classified(
        np.array([math.pi + 0.0j, math.pi + 0.0j, 0.25j, 0.15j]), t_cutoff=6.0, dt_base=0.005, im_threshold=1.20
    )

    # IC4: Real-plane control (Im(z0) == 0 -> Im(z(t)) == 0 identically!):
    ic4_real = integrate_complex_dp_classified(
        np.array([1.2 + 0.0j, -0.9 + 0.0j, 1.4 + 0.0j, -0.6 + 0.0j]),
        t_cutoff=6.0,
        dt_base=0.006,
        im_threshold=0.50,
    )

    # IC5: Single-pendulum analytic slices (q = i*y globally bounded vs q = pi + i*y finite-time blowup):
    ic5_analytic = evaluate_single_pendulum_analytic_complex_slices(g=1.0, length=1.0)

    return {
        "schwarz_conjugation_equivariance": {
            "max_conjugate_state_err": max_conj_state_err,
            "max_conjugate_escape_time_diff": max_conj_leave_diff,
            "complex128_vs_mpmath60_t1_err": c128_vs_mp60_err,
        },
        "ic1_complex_p1_real_p2_grid": {
            "grid_shape": [len(im_levels), len(re_grid)],
            "re_p1_axis": [round(float(v), 3) for v in re_grid],
            "im_p1_levels": im_levels,
            "outcome_counts": ic1_counts,
            "leave_time_reversals_along_re_p1_by_im_level": near_axis_sign_changes_by_im,
            "leave_time_grid_s": ic1_strip_leave_times,
        },
        "ic2_common_phase_rotated_momenta": ic2_rows,
        "ic3_pure_imaginary_momentum_controls": {
            "hanging_equilibrium_small_imag_kick": {
                "outcome": ic3_hanging_small["outcome"],
                "max_im_norm": ic3_hanging_small["max_im_norm"],
                "min_abs_det_D": ic3_hanging_small["min_abs_det_D"],
            },
            "inverted_equilibrium_imag_kick": {
                "outcome": ic3_inverted_kick["outcome"],
                "t_leave": ic3_inverted_kick["t_leave"],
                "min_abs_det_D": ic3_inverted_kick["min_abs_det_D"],
            },
        },
        "ic4_real_plane_zero_imaginary_control": {
            "outcome": ic4_real["outcome"],
            "max_im_norm": ic4_real["max_im_norm"],
            "rel_complex_energy_drift": ic4_real["rel_complex_energy_drift"],
        },
        "ic5_single_pendulum_analytic_controls": ic5_analytic,
    }


def main() -> None:
    t0 = time.perf_counter()
    s7_complex = run_complexified_phasespace_study()
    s8_bridge = run_complex_lyapunov_bridge_study()
    s9_poles = run_complex_pole_representation_study()
    s10_lie = run_lie_series_operator_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "COMPLEX_PHASESPACE_0_LYAPUNOV_0_POLES_0_AND_LIE_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/complex_hamiltonian_and_lie.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "complex_hamiltonian_and_lie.py"
            ),
            "llmopt/weightspace/double_pendulum_regimes.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "double_pendulum_regimes.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "section_7_complexified_hamiltonian_phasespace": s7_complex,
        "section_8_complex_lyapunov_bridge": s8_bridge,
        "section_9_complex_pole_representation": s9_poles,
        "section_10_lie_series_operator_representation": s10_lie,
    }

    out_path = ROOT / "logs" / "research_2026_12_10h" / "complex_phasespace0_lyapunov0_poles0_and_lie0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"conj_err={s7_complex['schwarz_conjugation_equivariance']['max_conjugate_state_err']:.2e}, "
        f"lie_amort={s10_lie['multi_query_32times_x_6obs_amortization']['amortized_speedup_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
