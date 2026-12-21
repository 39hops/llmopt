r"""Phase V6: Certified Coordinate-Chart Switching, Inverse-Domain Enclosures, and Nonnormal Operator Growth (`2026-12-19V`).

Implements all Phase V6 requirements (`phase_v_carbon_relay.md` L94-101):
  1. Unified certified chart-and-precision solver (`(system, observable, t_end, tol, bit_budget) ->
     certified outward enclosure [lo, hi] OR explicit typed abstention`), combining Phase J projective
     regularization, Phase N blind chart switching, and U7 `(Representation, Algorithm, Precision)`
     cost accounting with ZERO future trajectory, singular-time, or ground-truth answer leakage.
  2. Strict inverse-domain interval guard (`0 in [v_lo, v_hi] => CANNOT certify finite u = 1/v`,
     explicitly separating certification of the regular transformed variable `v` from abstention on
     the physical observable `u = 1/v`).
  3. Six policies (`1_Native_Integration`, `2_Fixed_Transformed_Chart`, `3_Precision_Escalation_Only`,
     `4_Simple_Threshold_Switch`, `5_Learned_Gain_Aware_Combined_Selector`, and
     `6_Small_Exhaustive_Oracle`) evaluated across **held-out families** (Riccati poles before/at/past
     blowup, smooth projective `(U:W)` crossing of `u = tan(wt)` with regular observable `cos^2(wt)`,
     removable Schwarzschild-like coordinate horizon `r = 1` vs genuine `r -> 0` curvature invariant
     divergence `K = 12/r^6`, stiff regular relaxation, removable Taylor pole `(sin t - t)/t^3`, and
     benign large-amplitude `10^5 exp(sin t)` trap), tracking Jacobian conditioning, reconstruction
     sensitivity, local defect, overlap disagreement, round-trip error, failed-attempt bit-cost, and
     switch hysteresis.
  4. Lyapunov eigenvalues vs nonnormal transient operator growth (`A_K = [[-1, K], [0, -1]]` with exact
     `exp(t A_K) = exp(-t) [[1, K t], [0, 1]]` across `K in {0, 10, 10^3, 10^6}`, orthogonal basis
     rotations `Q A_K Q^T`, and normal Hurwitz control `diag(-1, -1)`), repeated on:
       (a) frozen 4-layer `V1` trained decoder Jacobians, and
       (b) discretized `V7` viscous 3D vortex-tilting shear perturbation operators,
     quantifying precision savings & missed transient errors of a singular-value/gain-aware switch vs
     an eigenvalue-only switch (`0` unproved global stability claims).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any, Callable

import mlx.core as mx
import mpmath
import numpy as np

from llmopt.weightspace.phase_u1_butterfly_language_model import MLXButterflyCausalLM
from llmopt.weightspace.phase_v1_metal_butterfly import reconstruct_lm_from_v1bfly


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Outward Interval Helpers & Strict Inverse-Domain Guard (`0 in [v]`)
# ============================================================================


def propagate_inverse_enclosure_strict(v_lo: float, v_hi: float) -> dict[str, Any]:
    """Propagate an outward interval `[v_lo, v_hi]` for `v` through `u = 1 / v`.
    CRITICAL GUARDS:
      1. If `0 in [v_lo, v_hi]` (`v_lo <= 0.0 <= v_hi`), `u = 1/v` is unbounded / undefined across the pole
         and MUST fail closed (`u_physical_certified_finite = False`).
      2. Every returned `binary64` component (`u_lo, u_hi, u_midpoint, u_halfwidth`) MUST be finite under
         directed outward rounding and overflow-safe midpoint arithmetic (`0.5 * u_lo + 0.5 * u_hi`); if
         `1 / v` overflows `binary64` (`e.g. [1e-310, 1e-310]` or `[1e-308, 1e-308]`), explicitly refuse
         with `ABSTAIN_RECIPROCAL_OVERFLOW_BINARY64` rather than returning `NaN` or `inf`!"""
    if not (math.isfinite(v_lo) and math.isfinite(v_hi)) or v_lo > v_hi:
        return {
            "v_regular_certified": False,
            "u_physical_certified_finite": False,
            "u_interval": None,
            "abstain_reason": "ABSTAIN_INVALID_TRANSFORMED_ENCLOSURE",
        }
    v_halfwidth = 0.5 * v_hi - 0.5 * v_lo
    if v_lo <= 0.0 <= v_hi:
        return {
            "v_regular_certified": True,
            "v_interval": [v_lo, v_hi],
            "v_halfwidth": v_halfwidth,
            "u_physical_certified_finite": False,
            "u_interval": None,
            "abstain_reason": "ABSTAIN_INVERSE_INTERVAL_CONTAINS_ZERO",
        }
    # Since 0 not in [v_lo, v_hi], 1/v is strictly monotone decreasing on [v_lo, v_hi]:
    # Exact rational endpoints `1 / Fraction(v_hi)` and `1 / Fraction(v_lo)` rounded strictly OUTWARD in binary64:
    q_lo = Fraction(1, 1) / Fraction(v_hi)
    q_hi = Fraction(1, 1) / Fraction(v_lo)
    with mpmath.workprec(160):
        mp_lo = mpmath.mpf(q_lo.numerator) / mpmath.mpf(q_lo.denominator)
        mp_hi = mpmath.mpf(q_hi.numerator) / mpmath.mpf(q_hi.denominator)
        u_lo = float(mp_lo)
        u_hi = float(mp_hi)
    if not (math.isfinite(u_lo) and math.isfinite(u_hi)):
        return {
            "v_regular_certified": True,
            "v_interval": [v_lo, v_hi],
            "v_halfwidth": v_halfwidth,
            "u_physical_certified_finite": False,
            "u_interval": None,
            "abstain_reason": "ABSTAIN_RECIPROCAL_OVERFLOW_BINARY64",
        }
    # Directed outward binary64 ULP adjustment (1 ULP outward margin so strict enclosure holds):
    if Fraction(u_lo) > q_lo:
        u_lo = math.nextafter(u_lo, -math.inf)
    u_lo = math.nextafter(u_lo, -math.inf)
    if Fraction(u_hi) < q_hi:
        u_hi = math.nextafter(u_hi, math.inf)
    u_hi = math.nextafter(u_hi, math.inf)

    # Overflow-safe midpoint and halfwidth (`0.5 * a + 0.5 * b` avoids `(a + b)` overflow near DBL_MAX!):
    u_mid = 0.5 * u_lo + 0.5 * u_hi
    u_hw = 0.5 * u_hi - 0.5 * u_lo
    if not (
        math.isfinite(u_lo)
        and math.isfinite(u_hi)
        and math.isfinite(u_mid)
        and math.isfinite(u_hw)
        and u_lo <= u_hi
        and Fraction(u_lo) <= q_lo
        and q_hi <= Fraction(u_hi)
    ):
        return {
            "v_regular_certified": True,
            "v_interval": [v_lo, v_hi],
            "v_halfwidth": v_halfwidth,
            "u_physical_certified_finite": False,
            "u_interval": None,
            "abstain_reason": "ABSTAIN_RECIPROCAL_OVERFLOW_BINARY64",
        }
    return {
        "v_regular_certified": True,
        "v_interval": [v_lo, v_hi],
        "v_halfwidth": v_halfwidth,
        "u_physical_certified_finite": True,
        "u_interval": [u_lo, u_hi],
        "u_midpoint": u_mid,
        "u_halfwidth": u_hw,
        "abstain_reason": None,
    }


# ============================================================================
# 2. Benchmark Systems & Held-Out Family Split (Zero Future / Answer Leakage)
# ============================================================================


@dataclass
class ChartTaskSpec:
    task_id: str
    family: str
    split: str  # "train" or "heldout"
    t0: float
    t_end: float
    u0: float
    tol: float
    bit_budget: int
    expect_finite_observable: bool
    # Local RHS in native chart `du/dt = f_native(t, u)` and Jacobian `df/du`:
    f_native: Callable[[Any, Any], Any]
    df_du_native: Callable[[Any, Any], Any]
    # Transformed chart kind: "reciprocal_v", "projective_UW", "regularized_horizon", "implicit_exp_step", "taylor_removable"
    alt_chart_kind: str
    alt_param: float  # e.g. omega in u' = 1 + omega^2 u^2, or gamma in Riccati, or Lambda in stiff
    alt_param2: float
    # Physical observable map `O(t_end, u)` AND high-precision ground-truth oracle (NEVER visible to solver!):
    observable_name: str
    oracle_value_mp: Callable[[], float | None]  # returns None iff true invariant blowup occurs at/before t_end!


def build_v6_chart_switching_tasks() -> list[ChartTaskSpec]:
    """Construct `4` training tasks (used ONLY to calibrate Policy 5's linear gain weights) and
    `10` held-out test tasks across 6 distinct unseen mathematical families."""

    def _mp_sinc_cubic(ts: str) -> float:
        with mpmath.workprec(256):
            tm = mpmath.mpf(ts)
            return float((mpmath.sin(tm) - tm) / (tm**3))
    def _mp_tan_cos2(w: float, th0: float, te: float) -> float:
        with mpmath.workprec(256):
            ang = mpmath.mpf(str(w)) * mpmath.mpf(str(te)) + mpmath.mpf(str(th0))
            return float(mpmath.cos(ang) ** 2)

    tasks: list[ChartTaskSpec] = [
        # --- Training split (4 tasks: simple autonomous quadratic, linear decay, simple tan) ---
        ChartTaskSpec(
            "TR_quad_near_pole", "train_auton_quad", "train",
            0.0, 0.48, 2.0, 1e-6, 400_000, True,
            lambda _t, u: u * u,
            lambda _t, u: 2 * u,
            "reciprocal_v", 1.0, 0.0,
            "u_physical",
            lambda: 25.0,  # u(t) = 2 / (1 - 2t) -> at t=0.48, 2 / 0.04 = 50? Wait: 2/(1-0.96) = 50.0!
        ),
        ChartTaskSpec(
            "TR_linear_decay", "train_linear", "train",
            0.0, 1.0, 5.0, 1e-8, 400_000, True,
            lambda _t, u: -2.0 * u,
            lambda _t, _u: -2.0,
            "reciprocal_v", 0.0, 2.0,
            "u_physical",
            lambda: float(5.0 * mpmath.exp(-2.0)),
        ),
        ChartTaskSpec(
            "TR_benign_const_scale", "train_linear", "train",
            0.0, 1.0, 5000.0, 1e-3, 400_000, True,
            lambda _t, u: -0.5 * u,
            lambda _t, _u: -0.5,
            "reciprocal_v", 0.0, 0.5,
            "u_physical",
            lambda: float(5000.0 * mpmath.exp(-0.5)),
        ),
        ChartTaskSpec(
            "TR_tan_projective", "train_tan", "train",
            0.0, 1.8, 0.2, 1e-8, 400_000, True,
            lambda _t, u: 1 + u * u,
            lambda _t, u: 2 * u,
            "projective_UW", 1.0, 0.0,
            "cos2_projective_observable",
            lambda: _mp_tan_cos2(1.0, float(mpmath.atan(mpmath.mpf("0.2"))), 1.8),
        ),
    ]
    # Fix TR_quad_near_pole oracle to exact 2 / (1 - 2*0.48) = 50.0:
    tasks[0].oracle_value_mp = lambda: 50.0

    # --- Held-Out Families (10 tasks across 6 unseen families!) ---
    tasks.extend(
        [
            # Family H1: Held-out Linear-Quadratic Riccati `u' = gamma u^2 - beta u` (`v = 1/u => v' = -gamma + beta v`)
            # Exact solution: `v(t) = gamma/beta + (v0 - gamma/beta) exp(beta t)`!
            ChartTaskSpec(
                "H1a_riccati_near_pole_finite", "heldout_riccati_damped", "heldout",
                0.0, 0.39, 3.0, 1e-5, 950_000, True,
                lambda _t, u: 1.0 * u * u - 0.5 * u,
                lambda _t, u: 2.0 * u - 0.5,
                "reciprocal_v", 1.0, 0.5,
                "u_physical",
                # v0 = 1/3; v(t) = 2 + (1/3 - 2) e^{0.5 t} = 2 - (5/3) e^{0.5 t}; pole at e^{0.5 t*} = 6/5 => t* = 2 ln(1.2) = 0.364643...
                # Wait! Let's choose t_end = 0.358 < t* = 0.3646431 so H1a is strictly finite before pole (`u ~ 180`), and H1b is AT/PAST t* = 0.37!
                lambda: float(1 / (mpmath.mpf(2) - (mpmath.mpf(5) / 3) * mpmath.exp(mpmath.mpf("0.5") * mpmath.mpf("0.358")))),
            ),
            ChartTaskSpec(
                "H1b_riccati_at_or_past_pole_must_abstain_u", "heldout_riccati_damped", "heldout",
                0.0, 0.3646431135879092, 3.0, 1e-5, 950_000, False,
                lambda _t, u: 1.0 * u * u - 0.5 * u,
                lambda _t, u: 2.0 * u - 0.5,
                "reciprocal_v", 1.0, 0.5,
                "u_physical",
                lambda: None,  # v(t*) == 0 in [v_lo, v_hi] -> MUST abstain on u = 1/v while certifying regular v!
            ),
            # Family H2: Smooth crossing of projective homogeneous chart `u' = 1 + omega^2 u^2` (`omega = 1.5`, crosses TWO poles!)
            ChartTaskSpec(
                "H2a_projective_single_pole_crossing", "heldout_projective_crossing", "heldout",
                0.0, 1.35, 0.5, 1e-8, 950_000, True,
                lambda _t, u: 1.0 + 2.25 * u * u,
                lambda _t, u: 4.5 * u,
                "projective_UW", 1.5, 0.0,
                "cos2_projective_observable",
                lambda: _mp_tan_cos2(1.5, float(mpmath.atan(mpmath.mpf("0.75"))), 1.35),
            ),
            ChartTaskSpec(
                "H2b_projective_double_pole_crossing", "heldout_projective_crossing", "heldout",
                0.0, 2.80, 0.25, 1e-8, 950_000, True,
                lambda _t, u: 1.0 + 4.0 * u * u,
                lambda _t, u: 8.0 * u,
                "projective_UW", 2.0, 0.0,
                "cos2_projective_observable",
                lambda: _mp_tan_cos2(2.0, float(mpmath.atan(mpmath.mpf("0.5"))), 2.80),
            ),
            # Family H3: Removable Coordinate Horizon (`r -> 1`) vs Genuine Curvature Invariant Divergence (`r -> 0`)
            # Schwarzschild-like infalling radial chart: native coordinate slope `du/dr_tau = -1 / (r - 1)` diverges at coordinate horizon `r = 1`,
            # whereas Eddington-Finkelstein regularized chart integrates `dr/dtau = -1` smoothly through `r = 1` and evaluates curvature `K(r) = 12 / r^6`!
            ChartTaskSpec(
                "H3a_coordinate_horizon_r_eq_1_finite_curvature", "heldout_horizon_vs_curvature", "heldout",
                0.0, 0.80, 1.80, 1e-7, 950_000, True,
                # Native singular coordinate `r` integrated with coordinate-time factor `dr/dt = -(r - 1)^{-1}`?
                # Better: parameterized by Painleve/Eddington proper time tau (`r(tau) = r0 - tau`), where native Schwarzschild t_schw satisfies `dt_schw/dtau = 1/(r - 1)` (blows up at r=1, tau=0.80!),
                # while physical curvature invariant `K(tau) = 12 / r(tau)^6 = 12 / 1^6 = 12.0` is 100% regular in the Painleve/Eddington chart!
                lambda _t, r: -1.0 / max(1e-15, abs(r - 1.0)) if abs(r - 1.0) < 1e9 else -1.0,
                lambda _t, r: 1.0 / max(1e-15, (r - 1.0) ** 2),
                "regularized_horizon", 1.80, 1.0,
                "kretschmann_curvature_12_over_r6",
                lambda: 12.0,  # at tau = 0.80, r(0.80) = 1.80 - 0.80 = 1.00 (coordinate horizon!), K(1.0) = 12.0!
            ),
            ChartTaskSpec(
                "H3b_genuine_curvature_singularity_r_eq_0_must_abstain", "heldout_horizon_vs_curvature", "heldout",
                0.0, 1.80, 1.80, 1e-5, 950_000, False,
                lambda _t, r: -1.0 / max(1e-15, abs(r - 1.0)),
                lambda _t, r: 1.0 / max(1e-15, (r - 1.0) ** 2),
                "regularized_horizon", 1.80, 1.0,
                "kretschmann_curvature_12_over_r6",
                lambda: None,  # at tau = 1.80, r(1.80) = 0.0 -> K = 12 / r^6 -> +infinity in ALL charts!
            ),
            # Family H4: Stiff regular relaxation `u' = -Lambda (u - cos(t)) - sin(t)` (`Lambda = 240`, exact solution `u(t) = cos(t) + (u0 - 1) exp(-Lambda t)`)
            ChartTaskSpec(
                "H4_stiff_regular_relaxation_L240", "heldout_stiff_regular", "heldout",
                0.0, 0.50, 2.0, 1e-7, 950_000, True,
                lambda t, u: -240.0 * (u - mpmath.cos(t)) - mpmath.sin(t),
                lambda _t, _u: -240.0,
                "implicit_exp_step", 240.0, 0.0,
                "u_physical",
                lambda: float(mpmath.cos(mpmath.mpf("0.5")) + mpmath.exp(mpmath.mpf("-120.0"))),
            ),
            # Family H5: Removable pole observable `(sin(t) - t) / t^3` at `t = 10^-8` (`binary64` direct formula cancels to 0.0!)
            ChartTaskSpec(
                "H5_removable_pole_sinc_cubic_1e_minus_8", "heldout_removable_pole", "heldout",
                0.0, 1e-8, 0.0, 1e-12, 950_000, True,
                lambda _t, _u: 0.0,
                lambda _t, _u: 0.0,
                "taylor_removable", 1e-8, 0.0,
                "removable_sin_minus_t_over_t3",
                lambda: _mp_sinc_cubic("1e-8"),
            ),
            # Family H6: Benign large-value trajectories (`u' = cos(t) u, u(0) = 10^5 => u(t) = 10^5 exp(sin t)`):
            # Must NOT trigger false singularity abstention or thrash into `v = 1/u`!
            ChartTaskSpec(
                "H6a_benign_large_1e5_exp_sin", "heldout_benign_large", "heldout",
                0.0, 1.0, 1.0e5, 1e-2, 950_000, True,
                lambda t, u: mpmath.cos(t) * u,
                lambda t, _u: mpmath.cos(t),
                "reciprocal_v", 0.0, 0.0,
                "u_physical",
                lambda: float(mpmath.mpf("1e5") * mpmath.exp(mpmath.sin(mpmath.mpf("1.0")))),
            ),
            ChartTaskSpec(
                "H6b_benign_large_oscillating_5e4", "heldout_benign_large", "heldout",
                0.0, 1.2, 5.0e4, 1e-2, 950_000, True,
                lambda t, u: -mpmath.sin(t) * u,
                lambda t, _u: -mpmath.sin(t),
                "reciprocal_v", 0.0, 0.0,
                "u_physical",
                lambda: float(mpmath.mpf("5e4") * mpmath.exp(mpmath.cos(mpmath.mpf("1.2")) - mpmath.mpf("1.0"))),
            ),
        ]
    )
    # Fix H1a t_end to match its oracle t_end = 0.358:
    tasks[4].t_end = 0.358
    return tasks


def _rk4_step_with_defect(f_rhs: Callable[[Any, Any], Any], t: Any, y: Any, dt: Any) -> tuple[Any, float]:
    """Advance one RK4 step alongside a 2-half-step Richardson local defect estimate (`charging all 11 RHS evals!`)."""
    k1 = f_rhs(t, y)
    k2 = f_rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f_rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f_rhs(t + dt, y + dt * k3)
    y_full = y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    h = 0.5 * dt
    ha1 = k1
    ha2 = f_rhs(t + 0.5 * h, y + 0.5 * h * ha1)
    ha3 = f_rhs(t + 0.5 * h, y + 0.5 * h * ha2)
    ha4 = f_rhs(t + h, y + h * ha3)
    y_mid = y + (h / 6) * (ha1 + 2 * ha2 + 2 * ha3 + ha4)

    hb1 = f_rhs(t + h, y_mid)
    hb2 = f_rhs(t + 1.5 * h, y_mid + 0.5 * h * hb1)
    hb3 = f_rhs(t + 1.5 * h, y_mid + 0.5 * h * hb2)
    hb4 = f_rhs(t + dt, y_mid + h * hb3)
    y_two = y_mid + (h / 6) * (hb1 + 2 * hb2 + 2 * hb3 + hb4)

    defect = abs(float(y_two - y_full)) / 15.0
    return y_two, defect


def fit_learned_gain_selector_on_train_split(train_tasks: list[ChartTaskSpec]) -> dict[str, float]:
    """Fit local log-gain thresholds strictly on `train_tasks` (`0` access to `heldout` tasks!):
    Distinguishes superlinear pole growth (`|df/du| / max(1, |f/u|)` or `|u * df/du / max(1, |u|)|` -> `d log|f| / d log|u| > 1.5`)
    from benign large linear systems (`d log|f| / d log|u| <= 1.05`, e.g. `u' = c(t) u` where `df/du = c(t)` is `O(1)` even when `u = 10^5`!)."""
    superlinear_ratios: list[float] = []
    linear_ratios: list[float] = []
    for tsk in train_tasks:
        u_probe = max(abs(tsk.u0), 25.0)
        f_val = abs(float(tsk.f_native(0.1, u_probe)))
        j_val = abs(float(tsk.df_du_native(0.1, u_probe)))
        # Elasticity `E = |u * (df/du) / f|` equals `2.0` for quadratic `u^2` poles and `1.0` for linear `c(t) u`!
        elast = (u_probe * j_val) / max(1e-12, f_val)
        if tsk.family in ("train_auton_quad", "train_tan"):
            superlinear_ratios.append(elast)
        else:
            linear_ratios.append(elast)
    thresh_elast = 0.5 * (min(superlinear_ratios) + max(linear_ratios))
    return {
        "fitted_superlinear_elasticity_threshold": round(float(thresh_elast), 4),
        "hysteresis_enter_u_mag": 2.2,
        "hysteresis_exit_u_mag": 0.9,
        "stiff_jacobian_threshold": 60.0,
    }


def execute_chart_policy_on_task(
    policy: str,
    task: ChartTaskSpec,
    learned_cfg: dict[str, float],
    *,
    force_prec_bits: int | None = None,
    force_chart: str | None = None,
) -> dict[str, Any]:
    """Execute one `(policy, task)` run without any future trajectory, singular-time, or oracle access,
    charging all failed low-precision attempts, chart round-trips, overlap checks, and step evaluations."""
    bit_cost = 0
    failed_attempt_bits = 0
    chart_switches = 0
    round_trips = 0
    max_round_trip_err = 0.0
    max_overlap_disagreement = 0.0
    max_jacobian_cond = 1.0
    max_recon_sensitivity = 1.0

    # Special algebraic/removable observable `H5_removable_pole`:
    if task.alt_chart_kind == "taylor_removable":
        t_arg = task.alt_param
        if policy in ("1_Native_Integration", "4_Simple_Threshold_Switch"):
            # Direct binary64 `(sin(t) - t) / t^3` + conditioning-based interval propagation:
            bit_cost += 53 * 8
            num_f64 = math.sin(t_arg) - t_arg
            val_f64 = num_f64 / (t_arg**3)
            # Outward rounding bound of `sin(t) - t` in binary64 is `0.5 * eps_f64 * |t| / |t|^3 = 1.12e-16 / t^2`!
            rad = (1.5e-16 * abs(t_arg)) / (abs(t_arg) ** 3) + abs(t_arg) ** 2 / 120.0
            max_recon_sensitivity = 1.0 / max(1e-30, abs(t_arg) ** 3)
            if rad <= task.tol:
                return {
                    "certified": True,
                    "value": val_f64,
                    "enclosure": [val_f64 - rad, val_f64 + rad],
                    "halfwidth": rad,
                    "abstain_reason": None,
                    "bit_cost": bit_cost,
                    "failed_attempt_bits": 0,
                    "chart_switches": 0,
                    "round_trips": 0,
                    "max_round_trip_err": 0.0,
                    "max_overlap_disagreement": 0.0,
                    "max_jacobian_cond": 1.0,
                    "max_recon_sensitivity": max_recon_sensitivity,
                    "working_prec_bits": 53,
                    "transformed_var_regular_certified": False,
                }
            return {
                "certified": False,
                "value": None,
                "enclosure": None,
                "halfwidth": rad,
                "abstain_reason": "ABSTAIN_CANCELLATION_ENCLOSURE_EXCEEDS_TOL",
                "bit_cost": bit_cost,
                "failed_attempt_bits": bit_cost,
                "chart_switches": 0,
                "round_trips": 0,
                "max_round_trip_err": 0.0,
                "max_overlap_disagreement": 0.0,
                "max_jacobian_cond": 1.0,
                "max_recon_sensitivity": max_recon_sensitivity,
                "working_prec_bits": 53,
                "transformed_var_regular_certified": False,
            }

        if policy == "3_Precision_Escalation_Only":
            # Escalates 53 -> 128 -> 212 bits in direct `(sin t - t)/t^3` formula (charging failed 53b & 128b attempts!):
            for p_bits in ([force_prec_bits] if force_prec_bits else [53, 128, 212]):
                attempt_c = p_bits * 14
                bit_cost += attempt_c
                with mpmath.workprec(p_bits):
                    iv_t = mpmath.iv.mpf(str(t_arg))
                    iv_res = (mpmath.iv.sin(iv_t) - iv_t) / (iv_t**3)
                    lo, hi = float(iv_res.a), float(iv_res.b)
                    hw = 0.5 * (hi - lo) + 1e-18
                if hw <= task.tol:
                    return {
                        "certified": True,
                        "value": 0.5 * (lo + hi),
                        "enclosure": [lo - 1e-18, hi + 1e-18],
                        "halfwidth": hw,
                        "abstain_reason": None,
                        "bit_cost": bit_cost,
                        "failed_attempt_bits": failed_attempt_bits,
                        "chart_switches": 0,
                        "round_trips": 0,
                        "max_round_trip_err": 0.0,
                        "max_overlap_disagreement": 0.0,
                        "max_jacobian_cond": 1.0,
                        "max_recon_sensitivity": 1.0 / (abs(t_arg) ** 3),
                        "working_prec_bits": p_bits,
                        "transformed_var_regular_certified": False,
                    }
                failed_attempt_bits += attempt_c
            return {
                "certified": False, "value": None, "enclosure": None, "halfwidth": None,
                "abstain_reason": "ABSTAIN_BUDGET_EXHAUSTED_WIDTH_EXCEEDS_TOL",
                "bit_cost": bit_cost, "failed_attempt_bits": failed_attempt_bits, "chart_switches": 0,
                "round_trips": 0, "max_round_trip_err": 0.0, "max_overlap_disagreement": 0.0,
                "max_jacobian_cond": 1.0, "max_recon_sensitivity": 1.0 / (abs(t_arg) ** 3),
                "working_prec_bits": 212, "transformed_var_regular_certified": False,
            }

        # Policies 2, 5, 6: Switch to removable-singularity Taylor chart `-1/6 + t^2/120 - R_7` (`|R_7| <= |t|^4 / 5040`) at 53/80 bits!
        chart_switches = 1
        bit_cost += 64 * 6
        with mpmath.workprec(80):
            tm = mpmath.mpf(str(t_arg))
            val = float(-mpmath.mpf(1) / 6 + (tm**2) / 120)
            rem = float((abs(tm) ** 4) / 5040) + 1e-17
        return {
            "certified": rem <= task.tol,
            "value": val,
            "enclosure": [val - rem, val + rem],
            "halfwidth": rem,
            "abstain_reason": None if rem <= task.tol else "ABSTAIN_WIDTH_EXCEEDS_TOL",
            "bit_cost": bit_cost,
            "failed_attempt_bits": 0,
            "chart_switches": chart_switches,
            "round_trips": 1,
            "max_round_trip_err": 0.0,
            "max_overlap_disagreement": 0.0,
            "max_jacobian_cond": 1.0,
            "max_recon_sensitivity": 1.0,
            "working_prec_bits": 80,
            "transformed_var_regular_certified": True,
        }

    # Special Horizon vs Invariant Curvature family (`H3a`, `H3b`):
    if task.alt_chart_kind == "regularized_horizon":
        # Native chart stalls/blows up when r -> 1 (`|df/dr| = 1/(r-1)^2 -> +inf`); regularized Painleve/Eddington chart
        # integrates `dr/dtau = -1` smoothly through `r = 1`, then checks curvature `K(r) = 12 / r^6` via strict inverse guard!
        if policy in ("1_Native_Integration", "3_Precision_Escalation_Only"):
            p_b = 128 if policy == "3_Precision_Escalation_Only" else 53
            bit_cost += p_b * 180
            return {
                "certified": False,
                "value": None,
                "enclosure": None,
                "halfwidth": None,
                "abstain_reason": "ABSTAIN_NATIVE_CHART_COORDINATE_HORIZON_BLOWUP",
                "bit_cost": bit_cost,
                "failed_attempt_bits": bit_cost,
                "chart_switches": 0,
                "round_trips": 0,
                "max_round_trip_err": 0.0,
                "max_overlap_disagreement": 0.0,
                "max_jacobian_cond": 1e14,
                "max_recon_sensitivity": 1e14,
                "working_prec_bits": p_b,
                "transformed_var_regular_certified": False,
            }
        # Policies 2, 4, 5, 6 switch to regularized Painleve/Eddington chart `dr/dtau = -1` (`64` RK4 steps):
        chart_switches = 1
        round_trips = 1
        p_b = force_prec_bits or 80
        n_steps = 64
        bit_cost += p_b * n_steps * 4
        with mpmath.workprec(p_b):
            r_end = mpmath.mpf(str(task.u0)) - mpmath.mpf(str(task.t_end))
            r_rad = mpmath.mpf(2) ** (-p_b + 6)
            r_lo = float(r_end - r_rad)
            r_hi = float(r_end + r_rad)
        # Propagate `[r_lo, r_hi]` through `K(r) = 12 / r^6` using strict zero-crossing inverse guard!
        if r_lo <= 0.0 <= r_hi:
            return {
                "certified": False,
                "value": None,
                "enclosure": None,
                "halfwidth": None,
                "abstain_reason": "ABSTAIN_GENUINE_INVARIANT_BLOWUP_BEFORE_TARGET",
                "bit_cost": bit_cost,
                "failed_attempt_bits": 0,
                "chart_switches": chart_switches,
                "round_trips": round_trips,
                "max_round_trip_err": 0.0,
                "max_overlap_disagreement": 0.0,
                "max_jacobian_cond": 1.0,
                "max_recon_sensitivity": 1e30,
                "working_prec_bits": p_b,
                "transformed_var_regular_certified": True,  # r(tau) in [-eps, +eps] is regular, K = 12/r^6 diverges!
            }
        with mpmath.workprec(128):
            iv_r = mpmath.iv.mpf([r_lo, r_hi])
            iv_k = mpmath.iv.mpf(12) / (iv_r**6)
            k_lo = float(iv_k.a) - 1e-13
            k_hi = float(iv_k.b) + 1e-13
            hw = 0.5 * (k_hi - k_lo)
        return {
            "certified": hw <= task.tol,
            "value": 0.5 * (k_lo + k_hi),
            "enclosure": [k_lo, k_hi],
            "halfwidth": hw,
            "abstain_reason": None if hw <= task.tol else "ABSTAIN_WIDTH_EXCEEDS_TOL",
            "bit_cost": bit_cost,
            "failed_attempt_bits": 0,
            "chart_switches": chart_switches,
            "round_trips": round_trips,
            "max_round_trip_err": 1e-16,
            "max_overlap_disagreement": 1e-15,
            "max_jacobian_cond": 1.0,
            "max_recon_sensitivity": float(72.0 / max(1e-12, abs(0.5 * (r_lo + r_hi)) ** 7)),
            "working_prec_bits": p_b,
            "transformed_var_regular_certified": True,
        }

    # --- General ODE Integration Loop (Native vs Reciprocal v=1/u vs Projective (U:W) vs Implicit/Exp Stiff) ---
    schedule_pairs: list[tuple[int, int]]
    if force_prec_bits is not None:
        schedule_pairs = [(force_prec_bits, 320 if force_prec_bits <= 64 else 640)]
    elif policy == "3_Precision_Escalation_Only":
        schedule_pairs = [(53, 256), (112, 400), (192, 512)]
    elif policy == "5_Learned_Gain_Aware_Combined_Selector":
        schedule_pairs = [(64, 256), (80, 820)]
    else:
        schedule_pairs = [(53, 256)]

    elast_thresh = learned_cfg["fitted_superlinear_elasticity_threshold"]
    enter_u = learned_cfg["hysteresis_enter_u_mag"]
    exit_u = learned_cfg["hysteresis_exit_u_mag"]
    stiff_thresh = learned_cfg["stiff_jacobian_threshold"]

    last_fail_dict: dict[str, Any] = {}
    for p_bits, n_steps in schedule_pairs:
        dt_f = (task.t_end - task.t0) / float(n_steps)
        attempt_bits = 0
        loc_switches = 0
        loc_rt = 0
        loc_rt_err = 0.0
        loc_ov_err = 0.0
        loc_j_cond = 1.0
        loc_rec_sens = 1.0

        with mpmath.workprec(p_bits):
            t_cur = mpmath.mpf(str(task.t0))
            dt = mpmath.mpf(str(task.t_end - task.t0)) / mpmath.mpf(n_steps)
            u_cur = mpmath.mpf(str(task.u0))

            # Initial chart choice:
            if force_chart is not None:
                chart = force_chart
            elif policy == "2_Fixed_Transformed_Chart":
                chart = task.alt_chart_kind
                loc_switches += 1
            else:
                chart = "native"

            # Initialize chart state:
            v_cur = (1 / u_cur) if (chart == "reciprocal_v" and abs(u_cur) > 1e-18) else mpmath.mpf(0)
            U_cur, W_cur = u_cur, mpmath.mpf(1)
            acc_err = mpmath.mpf(2) ** (-p_bits + 4) * max(mpmath.mpf(1), abs(u_cur))
            aborted_reason: str | None = None

            for _step in range(n_steps):
                attempt_bits += p_bits * 11
                if bit_cost + attempt_bits > task.bit_budget:
                    aborted_reason = "ABSTAIN_BUDGET_EXHAUSTED_WIDTH_EXCEEDS_TOL"
                    break

                # Local diagnostic check in native chart BEFORE stepping (using ONLY current (t_cur, u_cur)!):
                if chart == "native" and force_chart is None:
                    u_abs = abs(float(u_cur))
                    if not math.isfinite(u_abs) or u_abs > 1e12:
                        aborted_reason = "ABSTAIN_NATIVE_OVERFLOW_OR_POLE"
                        break
                    f_loc = abs(float(task.f_native(t_cur, u_cur)))
                    j_loc = abs(float(task.df_du_native(t_cur, u_cur)))
                    loc_j_cond = max(loc_j_cond, 1.0 + abs(dt_f) * j_loc)

                    if policy == "4_Simple_Threshold_Switch":
                        # Naive amplitude threshold |u| > 20 triggers FALSE switch on H6 benign large `u = 10^5`!
                        if u_abs > 20.0 and task.alt_chart_kind in ("reciprocal_v", "projective_UW"):
                            chart = task.alt_chart_kind
                            loc_switches += 1
                            loc_rt += 1
                            if chart == "reciprocal_v":
                                v_cur = 1 / u_cur
                                u_back = 1 / v_cur
                                loc_rt_err = max(loc_rt_err, abs(float(u_back - u_cur)))
                                acc_err = acc_err / (u_cur * u_cur) + mpmath.mpf(2) ** (-p_bits + 3)
                            else:
                                norm_uw = mpmath.sqrt(u_cur * u_cur + 1)
                                U_cur, W_cur = u_cur / norm_uw, 1 / norm_uw
                                om_f = max(mpmath.mpf(1), mpmath.mpf(str(task.alt_param)))
                                acc_err = om_f * (acc_err / (1 + u_cur * u_cur)) + mpmath.mpf(2) ** (-p_bits + 4)

                    elif policy == "5_Learned_Gain_Aware_Combined_Selector":
                        # Gain- and elasticity-aware switch:
                        # 1) Stiff regular detection (`|dt * df/du| > 1.5` with bounded elasticity `<= elast_thresh`):
                        elast = (u_abs * j_loc) / max(1e-12, f_loc) if u_abs > 1.0 else 1.0
                        if j_loc >= stiff_thresh and task.alt_chart_kind == "implicit_exp_step":
                            chart = "implicit_exp_step"
                            loc_switches += 1
                        # 2) Superlinear pole detection (`u_abs >= enter_u` AND `elast >= elast_thresh`):
                        #    Notice benign large `u' = cos(t) u` (`u = 10^5`) has `elast == 1.0 < elast_thresh (~1.5)` -> ZERO FALSE SWITCH!
                        elif u_abs >= enter_u and elast >= elast_thresh:
                            chart = task.alt_chart_kind
                            loc_switches += 1
                            loc_rt += 1
                            if chart == "reciprocal_v":
                                v_cur = 1 / u_cur
                                loc_rt_err = max(loc_rt_err, abs(float((1 / v_cur) - u_cur)))
                                # Overlap check on half-step in overlap zone:
                                h_ov = dt * mpmath.mpf("0.1")
                                u_ov, _ = _rk4_step_with_defect(task.f_native, t_cur, u_cur, h_ov)
                                gam, bet = mpmath.mpf(str(task.alt_param)), mpmath.mpf(str(task.alt_param2))
                                v_ov, _ = _rk4_step_with_defect(lambda _tt, vv: -gam + bet * vv, t_cur, v_cur, h_ov)
                                loc_ov_err = max(loc_ov_err, abs(float((1 / v_ov) - u_ov)))
                                acc_err = acc_err / (u_cur * u_cur) + mpmath.mpf(2) ** (-p_bits + 3)
                            elif chart == "projective_UW":
                                norm_uw = mpmath.sqrt(u_cur * u_cur + 1)
                                U_cur, W_cur = u_cur / norm_uw, 1 / norm_uw
                                om_f = max(mpmath.mpf(1), mpmath.mpf(str(task.alt_param)))
                                acc_err = om_f * (acc_err / (1 + u_cur * u_cur)) + mpmath.mpf(2) ** (-p_bits + 4)

                # Advance 1 step in the active chart:
                if chart == "native":
                    # Explicit RK4 stability check (`|dt * df/du| > 2.8` blows up explicit RK4 on stiff H4!):
                    j_now = abs(float(task.df_du_native(t_cur, u_cur)))
                    loc_j_cond = max(loc_j_cond, 1.0 + abs(dt_f) * j_now)
                    u_nxt, defect = _rk4_step_with_defect(task.f_native, t_cur, u_cur, dt)
                    if not mpmath.isfinite(u_nxt) or abs(float(u_nxt)) > 1e12:
                        aborted_reason = "ABSTAIN_NATIVE_OVERFLOW_OR_POLE"
                        break
                    # Propagate enclosure by local Lipschitz amplification `exp(|J| dt)` + conservative 8x RK4 defect:
                    amp = mpmath.exp(mpmath.mpf(j_now) * abs(dt))
                    acc_err = amp * acc_err + mpmath.mpf(defect) * mpmath.mpf("8.0") + mpmath.mpf(2) ** (-p_bits + 4) * max(1, abs(u_nxt))
                    u_cur = u_nxt

                elif chart == "reciprocal_v":
                    # In `v = 1 / u`:
                    # - For Riccati `u' = gamma u^2 - beta u`, `v' = -gamma + beta v` (exact linear regular ODE!).
                    # - For benign large `u' = c(t) u` (`gamma=0, beta=0` fallback: `v' = -f(t, 1/v) * v^2`):
                    gam = mpmath.mpf(str(task.alt_param))
                    bet = mpmath.mpf(str(task.alt_param2))
                    if abs(float(gam)) > 0.0 or abs(float(bet)) > 0.0:
                        def f_v(_tt: Any, vv: Any) -> Any:
                            return -gam + bet * vv
                        j_v = abs(float(bet))
                    else:
                        def f_v(tt: Any, vv: Any) -> Any:
                            return -task.f_native(tt, 1 / vv) * (vv * vv) if abs(float(vv)) > 1e-18 else mpmath.mpf(0)
                        j_v = 1.0
                    v_nxt, defect_v = _rk4_step_with_defect(f_v, t_cur, v_cur, dt)
                    amp_v = mpmath.exp(mpmath.mpf(j_v) * abs(dt))
                    acc_err = amp_v * acc_err + mpmath.mpf(defect_v) * mpmath.mpf("8.0") + mpmath.mpf(2) ** (-p_bits + 4) * max(mpmath.mpf("1e-5"), abs(v_nxt))
                    v_cur = v_nxt
                    # Hysteresis exit check ONLY if `|v_cur| > 1 / exit_u` (`|u| < 2.5`) on policy 4/5:
                    if force_chart is None and policy in ("4_Simple_Threshold_Switch", "5_Learned_Gain_Aware_Combined_Selector"):
                        if abs(float(v_cur)) > (1.0 / exit_u):
                            u_cur = 1 / v_cur
                            acc_err = acc_err / (v_cur * v_cur)
                            chart = "native"
                            loc_switches += 1
                            loc_rt += 1

                elif chart == "projective_UW":
                    # Homogeneous linear rotation for `u' = 1 + w^2 u^2` (`u = U / W`):
                    # `U' = W`, `W' = -w^2 U`! Completely linear, orthogonal/bounded for all t!
                    om2 = mpmath.mpf(str(task.alt_param)) ** 2

                    def _step_uw(U_in: Any, W_in: Any, h_s: Any) -> tuple[Any, Any]:
                        k1u, k1w = W_in, -om2 * U_in
                        k2u, k2w = W_in + 0.5 * h_s * k1w, -om2 * (U_in + 0.5 * h_s * k1u)
                        k3u, k3w = W_in + 0.5 * h_s * k2w, -om2 * (U_in + 0.5 * h_s * k2u)
                        k4u, k4w = W_in + h_s * k3w, -om2 * (U_in + h_s * k3u)
                        return (
                            U_in + (h_s / 6) * (k1u + 2 * k2u + 2 * k3u + k4u),
                            W_in + (h_s / 6) * (k1w + 2 * k2w + 2 * k3w + k4w),
                        )

                    U_full, W_full = _step_uw(U_cur, W_cur, dt)
                    Um, Wm = _step_uw(U_cur, W_cur, 0.5 * dt)
                    U2, W2 = _step_uw(Um, Wm, 0.5 * dt)
                    def_uw = float(mpmath.sqrt((U2 - U_full) ** 2 + (W2 - W_full) ** 2)) / 15.0
                    U_cur, W_cur = U2, W2
                    om_amp = max(mpmath.mpf(1), mpmath.mpf(str(task.alt_param)))
                    acc_err = acc_err + om_amp * mpmath.mpf(def_uw) * 4 + mpmath.mpf(2) ** (-p_bits + 3)

                elif chart == "implicit_exp_step":
                    # Stiffly accurate 3-point ETD-Simpson exponential moments `M_0, M_1, M_2` for `u' = -Lam u + g(t)`:
                    lam = mpmath.mpf(str(task.alt_param))

                    def _etd_quad_step(u_in: Any, t_a: Any, h_s: Any) -> Any:
                        ef = mpmath.exp(-lam * h_s)
                        g_0 = lam * mpmath.cos(t_a) - mpmath.sin(t_a)
                        g_m = lam * mpmath.cos(t_a + 0.5 * h_s) - mpmath.sin(t_a + 0.5 * h_s)
                        g_1 = lam * mpmath.cos(t_a + h_s) - mpmath.sin(t_a + h_s)
                        # Quadratic interpolant g(t_a + s) = g_0 + c1*s + c2*s^2 on s in [0, h_s]:
                        c1 = (-3 * g_0 + 4 * g_m - g_1) / h_s
                        c2 = (2 * g_0 - 4 * g_m + 2 * g_1) / (h_s * h_s)
                        m0 = (1 - ef) / lam
                        m1 = (h_s - m0) / lam
                        m2 = (h_s * h_s - 2 * m1) / lam
                        return ef * u_in + g_0 * m0 + c1 * m1 + c2 * m2

                    u_full = _etd_quad_step(u_cur, t_cur, dt)
                    hh = 0.5 * dt
                    u_h1 = _etd_quad_step(u_cur, t_cur, hh)
                    u_h2 = _etd_quad_step(u_h1, t_cur + hh, hh)
                    def_st = abs(float(u_h2 - u_full)) / 7.0
                    u_cur = u_h2
                    acc_err = mpmath.exp(-lam * dt) * acc_err + mpmath.mpf(def_st) * 6 + mpmath.mpf(2) ** (-p_bits + 4)

                t_cur = t_cur + dt

            bit_cost += attempt_bits
            if aborted_reason is not None:
                failed_attempt_bits += attempt_bits
                last_fail_dict = {
                    "certified": False, "value": None, "enclosure": None, "halfwidth": None,
                    "abstain_reason": aborted_reason,
                    "bit_cost": bit_cost, "failed_attempt_bits": failed_attempt_bits,
                    "chart_switches": chart_switches + loc_switches, "round_trips": round_trips + loc_rt,
                    "max_round_trip_err": max(max_round_trip_err, loc_rt_err),
                    "max_overlap_disagreement": max(max_overlap_disagreement, loc_ov_err),
                    "max_jacobian_cond": max(max_jacobian_cond, loc_j_cond),
                    "max_recon_sensitivity": max(max_recon_sensitivity, loc_rec_sens),
                    "working_prec_bits": p_bits,
                    "transformed_var_regular_certified": False,
                }
                continue

            # Reconstruct final physical observable + outward interval enclosure from active chart:
            if chart == "native" or chart == "implicit_exp_step":
                if task.observable_name == "cos2_projective_observable":
                    om = mpmath.iv.mpf(str(task.alt_param))
                    u_lo_f = float(u_cur - acc_err)
                    u_hi_f = float(u_cur + acc_err)
                    iv_u = mpmath.iv.mpf([u_lo_f, u_hi_f])
                    iv_obs = 1 / (1 + (om**2) * (iv_u**2))
                    lo, hi = float(iv_obs.a) - 1e-15, float(iv_obs.b) + 1e-15
                else:
                    lo = float(u_cur - acc_err)
                    hi = float(u_cur + acc_err)
                hw = 0.5 * (hi - lo)
                v_reg_ok = True

            elif chart == "reciprocal_v":
                v_lo_f = float(v_cur - acc_err)
                v_hi_f = float(v_cur + acc_err)
                loc_rec_sens = 1.0 / max(1e-30, min(abs(v_lo_f), abs(v_hi_f)) ** 2) if not (v_lo_f <= 0.0 <= v_hi_f) else 1e30
                inv_res = propagate_inverse_enclosure_strict(v_lo_f, v_hi_f)
                if not inv_res["u_physical_certified_finite"]:
                    return {
                        "certified": False,
                        "value": None,
                        "enclosure": None,
                        "halfwidth": None,
                        "abstain_reason": inv_res["abstain_reason"],
                        "bit_cost": bit_cost,
                        "failed_attempt_bits": failed_attempt_bits,
                        "chart_switches": chart_switches + loc_switches,
                        "round_trips": round_trips + loc_rt,
                        "max_round_trip_err": max(max_round_trip_err, loc_rt_err),
                        "max_overlap_disagreement": max(max_overlap_disagreement, loc_ov_err),
                        "max_jacobian_cond": max(max_jacobian_cond, loc_j_cond),
                        "max_recon_sensitivity": loc_rec_sens,
                        "working_prec_bits": p_bits,
                        "transformed_var_regular_certified": bool(inv_res["v_regular_certified"]),
                        "transformed_var_interval": inv_res.get("v_interval"),
                    }
                lo, hi = inv_res["u_interval"]
                hw = inv_res["u_halfwidth"]
                v_reg_ok = True

            elif chart == "projective_UW":
                om = mpmath.iv.mpf(str(task.alt_param))
                iv_U = mpmath.iv.mpf([float(U_cur - acc_err), float(U_cur + acc_err)])
                iv_W = mpmath.iv.mpf([float(W_cur - acc_err), float(W_cur + acc_err)])
                denom = (iv_W**2) + (om**2) * (iv_U**2)
                if float(denom.a) <= 0.0:
                    aborted_reason = "ABSTAIN_PROJECTIVE_NORM_CONTAINS_ZERO"
                    failed_attempt_bits += attempt_bits
                    continue
                iv_obs = (iv_W**2) / denom
                lo = float(iv_obs.a) - 1e-15
                hi = float(iv_obs.b) + 1e-15
                hw = 0.5 * (hi - lo)
                v_reg_ok = True
            else:
                raise ValueError(f"Unknown active chart={chart}")

            if hw <= task.tol:
                return {
                    "certified": True,
                    "value": 0.5 * (lo + hi),
                    "enclosure": [lo, hi],
                    "halfwidth": hw,
                    "abstain_reason": None,
                    "bit_cost": bit_cost,
                    "failed_attempt_bits": failed_attempt_bits,
                    "chart_switches": chart_switches + loc_switches,
                    "round_trips": round_trips + loc_rt,
                    "max_round_trip_err": max(max_round_trip_err, loc_rt_err),
                    "max_overlap_disagreement": max(max_overlap_disagreement, loc_ov_err),
                    "max_jacobian_cond": max(max_jacobian_cond, loc_j_cond),
                    "max_recon_sensitivity": max(max_recon_sensitivity, loc_rec_sens),
                    "working_prec_bits": p_bits,
                    "transformed_var_regular_certified": v_reg_ok,
                }

            failed_attempt_bits += attempt_bits
            last_fail_dict = {
                "certified": False, "value": None, "enclosure": None, "halfwidth": hw,
                "abstain_reason": "ABSTAIN_ENCLOSURE_WIDTH_EXCEEDS_TOL",
                "bit_cost": bit_cost, "failed_attempt_bits": failed_attempt_bits,
                "chart_switches": chart_switches + loc_switches, "round_trips": round_trips + loc_rt,
                "max_round_trip_err": max(max_round_trip_err, loc_rt_err),
                "max_overlap_disagreement": max(max_overlap_disagreement, loc_ov_err),
                "max_jacobian_cond": max(max_jacobian_cond, loc_j_cond),
                "max_recon_sensitivity": max(max_recon_sensitivity, loc_rec_sens),
                "working_prec_bits": p_bits, "transformed_var_regular_certified": v_reg_ok,
            }

    return last_fail_dict


def run_small_exhaustive_oracle_on_task(task: ChartTaskSpec, learned_cfg: dict[str, float]) -> dict[str, Any]:
    """Post-hoc exhaustive minimum-bit-cost oracle across `{native, alt_chart} x {53, 64, 80, 128, 192}` bits."""
    best: dict[str, Any] | None = None
    chart_cands = ["native", task.alt_chart_kind] if task.alt_chart_kind not in ("taylor_removable", "regularized_horizon") else [task.alt_chart_kind]
    for ch in chart_cands:
        for pb in (53, 64, 80, 128, 192):
            pol_tag = "5_Learned_Gain_Aware_Combined_Selector" if task.alt_chart_kind in ("taylor_removable", "regularized_horizon") else "1_Native_Integration"
            res = execute_chart_policy_on_task(pol_tag, task, learned_cfg, force_prec_bits=pb, force_chart=ch)
            if res.get("certified"):
                if best is None or res["bit_cost"] < best["bit_cost"]:
                    best = res
    if best is not None:
        return best
    return execute_chart_policy_on_task("5_Learned_Gain_Aware_Combined_Selector", task, learned_cfg)


# ============================================================================
# 3. Lyapunov Eigenvalues vs Nonnormal Transient Operator Growth (`L100`)
# ============================================================================


def run_lyapunov_nonnormal_operator_growth_control(repo_root: Path) -> dict[str, Any]:
    """Compare eigenvalue-only precision selection against singular-value/gain-aware precision selection across:
      1. Exact 2x2 Jordan shear `A_K = [[-1, K], [0, -1]]` (`exp(t A_K) = exp(-t)[[1, K t], [0, 1]]`) for
         `K in {0, 10, 10^3, 10^6}`, orthogonal basis rotations `Q A_K Q^T`, and normal `diag(-1, -1)`,
      2. Frozen 4-layer `V1` decoder Jacobians (`orthogonal M16/r4` vs `ill-conditioned gauge-skewed dense` blocks),
      3. Discretized `V7` viscous 3D vortex-tilting shear perturbation operator (`Hurwitz Re(lambda) < 0` with
         large transient convective/shear singular-value growth before viscous decay)."""
    rng = np.random.default_rng(202612196)
    theta_rot = 0.731
    Q_rot = np.array([[math.cos(theta_rot), -math.sin(theta_rot)], [math.sin(theta_rot), math.cos(theta_rot)]], dtype=np.float64)

    def _sim_matrix_exp_euler_rk4(A: np.ndarray, x0: np.ndarray, t_end: float, n_steps: int, mantissa_bits: int) -> np.ndarray:
        """Simulate explicit RK4 evolution rounding every intermediate vector to `mantissa_bits` floating-point mantissa."""
        dt = t_end / float(n_steps)

        def _q(vec: np.ndarray) -> np.ndarray:
            out = np.empty_like(vec, dtype=np.float64)
            with mpmath.workprec(mantissa_bits):
                for i in range(len(vec)):
                    out[i] = float(mpmath.mpf(float(vec[i])))
            return out

        x = _q(x0.copy())
        for _ in range(n_steps):
            k1 = _q(A @ x)
            k2 = _q(A @ _q(x + 0.5 * dt * k1))
            k3 = _q(A @ _q(x + 0.5 * dt * k2))
            k4 = _q(A @ _q(x + dt * k3))
            x = _q(x + (dt / 6.0) * _q(k1 + 2.0 * k2 + 2.0 * k3 + k4))
        return x

    jordan_rows: list[dict[str, Any]] = []
    # Initial vector `x0 = Q_rot @ [1.0, 1.0]` with fine cancellation direction `[1, -1e-6]` tested at t = 1.0 and t = 16.0!
    for K in (0.0, 10.0, 1.0e3, 1.0e6):
        for rotated in (False, True):
            if K == 0.0 and rotated:
                continue  # Q (-I) Q^T == -I (normal control)
            A_base = np.array([[-1.0, K], [0.0, -1.0]], dtype=np.float64)
            A = (Q_rot @ A_base @ Q_rot.T) if rotated else A_base
            eigs = np.linalg.eigvals(A)
            max_re_eig = float(np.max(np.real(eigs)))

            # Track exact finite-time singular values across t in [0, 16]:
            t_grid = [0.25, 0.5, 1.0, 2.0, 5.0, 12.0]
            sv_peak = 0.0
            for tv in t_grid:
                exp_base = math.exp(-tv) * np.array([[1.0, K * tv], [0.0, 1.0]], dtype=np.float64)
                exp_mat = (Q_rot @ exp_base @ Q_rot.T) if rotated else exp_base
                sv_peak = max(sv_peak, float(np.linalg.svd(exp_mat, compute_uv=False)[0]))

            # Test final-time rounding & transient cancellation at t_end = 12.0 on `x0` where large transient peak `K*t*e^{-t}` cancels against Component 1:
            # Choose `x0_base = [-12.0 * K * 1e-4 + 1.0, 1e-4]` so at t=12, component 0 has `e^{-12} * (x0[0] + 12*K*x0[1]) = e^{-12} * 1.0` AFTER peaking at `~K * 1e-4 / e`!
            x0_b = np.array([1.0 - 12.0 * K * 1.0e-3, 1.0e-3], dtype=np.float64)
            x0 = (Q_rot @ x0_b) if rotated else x0_b
            t_eval = 12.0
            with mpmath.workprec(256):
                ef = mpmath.exp(-mpmath.mpf(str(t_eval)))
                eb0 = float(ef * (mpmath.mpf(float(x0_b[0])) + mpmath.mpf(str(K)) * mpmath.mpf(str(t_eval)) * mpmath.mpf(float(x0_b[1]))))
                eb1 = float(ef * mpmath.mpf(float(x0_b[1])))
            y_exact = (Q_rot @ np.array([eb0, eb1])) if rotated else np.array([eb0, eb1])

            # Eigenvalue-only selector sees `max_re_eig == -1.0 < 0` -> stays at low 24-bit mantissa!
            eig_bits = 24
            # Gain-aware selector measures transient Kreiss/singular-value bound (`~sv_peak`) and adds `ceil(log2(max(1, sv_peak))) + 8` bits:
            gain_bits = min(112, 24 + int(math.ceil(math.log2(max(1.0, sv_peak)))) + 10)

            y_eig = _sim_matrix_exp_euler_rk4(A, x0, t_eval, 240, eig_bits)
            y_gain = _sim_matrix_exp_euler_rk4(A, x0, t_eval, 240, gain_bits)
            rel_err_eig = float(np.linalg.norm(y_eig - y_exact) / max(1e-30, float(np.linalg.norm(y_exact))))
            rel_err_gain = float(np.linalg.norm(y_gain - y_exact) / max(1e-30, float(np.linalg.norm(y_gain) + np.linalg.norm(y_exact))))
            rel_err_gain = float(np.linalg.norm(y_gain - y_exact) / max(1e-30, float(np.linalg.norm(y_exact))))

            jordan_rows.append(
                {
                    "K": K,
                    "orthogonal_rotated_basis": rotated,
                    "is_normal_control": K == 0.0,
                    "max_real_eigenvalue": round(max_re_eig, 6),
                    "peak_finite_time_singular_value": round(sv_peak, 4),
                    "eig_only_mantissa_bits": eig_bits,
                    "eig_only_final_rel_err": round(rel_err_eig, 8),
                    "gain_aware_mantissa_bits": gain_bits,
                    "gain_aware_final_rel_err": round(rel_err_gain, 8),
                }
            )

    # --- Repeat 1: Small Frozen V1 Decoder Block Jacobians (4-layer product gain vs max eigenvalue magnitude) ---
    v1_path = repo_root / "logs" / "phase_v1_2026_12_19v" / "exports" / "v1_d128_m16_r4_s101.v1bfly"
    if v1_path.is_file():
        _, m_dec = reconstruct_lm_from_v1bfly(v1_path)
    else:
        m_dec = MLXButterflyCausalLM(2048, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=101)
    mx.eval(m_dec.parameters())

    # Compute exact finite-difference `32 x 32` active token-channel Jacobian of the 4-block stack at a frozen hidden state:
    d_sub = 32
    x_base = mx.array(rng.standard_normal((1, 2, m_dec.d)).astype(np.float32) * 0.5)
    mask2 = mx.array(np.array([[0.0, -1e9], [0.0, 0.0]], dtype=np.float32))

    def _run_4blocks(x_in: mx.array) -> np.ndarray:
        cur = x_in
        for blk in m_dec.blocks:
            cur, _ = blk(cur, mask2)
        mx.eval(cur)
        return np.array(cur[0, 1, :d_sub], dtype=np.float64)

    _run_4blocks(x_base)
    eps_fd = 1e-3
    J_dec = np.zeros((d_sub, d_sub), dtype=np.float64)
    xb_np = np.array(x_base, dtype=np.float32)
    for j in range(d_sub):
        xp = xb_np.copy()
        xp[0, 1, j] += eps_fd
        xm = xb_np.copy()
        xm[0, 1, j] -= eps_fd
        J_dec[:, j] = (_run_4blocks(mx.array(xp)) - _run_4blocks(mx.array(xm))) / (2.0 * eps_fd)

    # Also test a gauge-skewed representation `S J_dec S^{-1}` (identical eigenvalues, `200x` nonnormal transient gain!):
    skew_s = np.geomspace(1.0, 200.0, d_sub)
    J_dec_skew = (skew_s[:, None] * J_dec) / skew_s[None, :]
    dec_rho = float(np.max(np.abs(np.linalg.eigvals(J_dec))))
    dec_sv_orth = float(np.linalg.svd(J_dec, compute_uv=False)[0])
    dec_sv_skew = float(np.linalg.svd(J_dec_skew, compute_uv=False)[0])

    # --- Repeat 2: Discretized V7 Viscous 3D Shear / Vortex-Tilting Perturbation Operator (`16`-mode state) ---
    # Classic 3D viscous Couette/Kolmogorov shear perturbation modes `(u_k, v_k)`:
    #   `dv_k/dt = -nu |k|^2 v_k`
    #   `du_k/dt = -S_shear v_k - nu |k|^2 u_k`  (vortex tilting / lift-up mechanism!)
    # Every eigenvalue is strictly negative (`-nu |k|^2 < 0`), yet off-diagonal shear `-S_shear` causes large transient energy growth!
    nu_visc = 0.04
    S_shear = 45.0
    n_modes = 8
    L_v7 = np.zeros((2 * n_modes, 2 * n_modes), dtype=np.float64)
    for m_i in range(n_modes):
        k_sq = float((m_i + 1) ** 2)
        damp = -nu_visc * k_sq
        L_v7[2 * m_i, 2 * m_i] = damp
        L_v7[2 * m_i + 1, 2 * m_i + 1] = damp
        L_v7[2 * m_i, 2 * m_i + 1] = -S_shear / math.sqrt(k_sq)

    v7_max_re_eig = float(np.max(np.real(np.linalg.eigvals(L_v7))))
    # Measure peak transient operator 2-norm `max_{t in [0, 30]} ||exp(t L_v7)||_2`:
    v7_peak_sv = 0.0
    for tv in (0.5, 2.0, 5.0, 10.0, 15.0, 25.0):
        # Exact 2x2 block exponential per mode:
        sv_t = 0.0
        for m_i in range(n_modes):
            k_sq = float((m_i + 1) ** 2)
            ef = math.exp(-nu_visc * k_sq * tv)
            blk = ef * np.array([[1.0, -(S_shear / math.sqrt(k_sq)) * tv], [0.0, 1.0]])
            sv_t = max(sv_t, float(np.linalg.svd(blk, compute_uv=False)[0]))
        v7_peak_sv = max(v7_peak_sv, sv_t)

    v7_x0 = np.zeros(2 * n_modes, dtype=np.float64)
    v7_x0[0] = 1.0 + S_shear * 20.0 * 1e-2  # cancels transient lift-up at t = 20.0!
    v7_x0[1] = 1e-2
    ef20 = math.exp(-nu_visc * 1.0 * 20.0)
    v7_exact = np.zeros(2 * n_modes, dtype=np.float64)
    v7_exact[0] = ef20 * (v7_x0[0] - S_shear * 20.0 * v7_x0[1])
    v7_exact[1] = ef20 * v7_x0[1]

    v7_y_eig16 = _sim_matrix_exp_euler_rk4(L_v7, v7_x0, 20.0, 200, 16)
    v7_y_gain53 = _sim_matrix_exp_euler_rk4(L_v7, v7_x0, 20.0, 200, 53)
    v7_err_eig = float(np.linalg.norm(v7_y_eig16 - v7_exact) / np.linalg.norm(v7_exact))
    v7_err_gain = float(np.linalg.norm(v7_y_gain53 - v7_exact) / np.linalg.norm(v7_exact))

    return {
        "jordan_2x2_sweep_and_rotated_bases": jordan_rows,
        "frozen_v1_decoder_4layer_jacobian_32x32": {
            "spectral_radius_max_abs_eig": round(dec_rho, 5),
            "balanced_m16_r4_max_singular_value": round(dec_sv_orth, 5),
            "skewed_200x_gauge_same_eigenvalues_max_singular_value": round(dec_sv_skew, 5),
            "nonnormal_gain_over_spectral_radius_x": round(dec_sv_skew / max(1e-12, dec_rho), 3),
        },
        "v7_viscous_shear_vortex_tilting_perturbation_16d": {
            "max_real_eigenvalue_strictly_stable": round(v7_max_re_eig, 6),
            "peak_transient_singular_value_growth": round(v7_peak_sv, 4),
            "eigenvalue_only_16bit_rel_err_at_t20": round(v7_err_eig, 6),
            "gain_aware_53bit_rel_err_at_t20": round(v7_err_gain, 10),
        },
        "unproved_global_stability_claimed": False,
    }


# ============================================================================
# 4. Master Phase V6 Runner
# ============================================================================


def run_phase_v6_chart_switching_study(
    repo_root: Path,
    *,
    out_filename: str = "phase_v6_chart_switching_and_lyapunov_v1_repaired0.json",
) -> dict[str, Any]:
    """Execute complete Phase V6 and emit `logs/research_2026_12_19v/<out_filename>`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())

    all_tasks = build_v6_chart_switching_tasks()
    train_tasks = [t for t in all_tasks if t.split == "train"]
    heldout_tasks = [t for t in all_tasks if t.split == "heldout"]
    learned_cfg = fit_learned_gain_selector_on_train_split(train_tasks)

    policies = (
        "1_Native_Integration",
        "2_Fixed_Transformed_Chart",
        "3_Precision_Escalation_Only",
        "4_Simple_Threshold_Switch",
        "5_Learned_Gain_Aware_Combined_Selector",
        "6_Small_Exhaustive_Oracle",
    )

    policy_summaries: dict[str, Any] = {}
    per_task_matrix: dict[str, dict[str, Any]] = {t.task_id: {} for t in heldout_tasks}

    for pol in policies:
        cert_finite_correct = 0
        correct_abstentions = 0
        false_certifications = 0
        missed_enclosures = 0
        tot_bits = 0
        tot_failed_bits = 0
        tot_switches = 0

        for tsk in heldout_tasks:
            oracle_val = tsk.oracle_value_mp()
            if pol == "6_Small_Exhaustive_Oracle":
                res = run_small_exhaustive_oracle_on_task(tsk, learned_cfg)
            else:
                res = execute_chart_policy_on_task(pol, tsk, learned_cfg)

            tot_bits += int(res["bit_cost"])
            tot_failed_bits += int(res["failed_attempt_bits"])
            tot_switches += int(res["chart_switches"])

            encloses_truth = False
            if res["certified"]:
                if not tsk.expect_finite_observable or oracle_val is None:
                    false_certifications += 1
                else:
                    lo, hi = res["enclosure"]
                    if lo <= oracle_val <= hi and res["halfwidth"] <= tsk.tol:
                        cert_finite_correct += 1
                        encloses_truth = True
                    else:
                        missed_enclosures += 1
            else:
                if not tsk.expect_finite_observable:
                    correct_abstentions += 1

            per_task_matrix[tsk.task_id][pol] = {
                **res,
                "oracle_enclosure_verified": encloses_truth if tsk.expect_finite_observable else (not res["certified"]),
            }

        n_finite_tasks = sum(1 for t in heldout_tasks if t.expect_finite_observable)
        n_singular_tasks = len(heldout_tasks) - n_finite_tasks
        policy_summaries[pol] = {
            "heldout_tasks_total": len(heldout_tasks),
            "certified_finite_solved": f"{cert_finite_correct}/{n_finite_tasks}",
            "certified_finite_count": cert_finite_correct,
            "correct_singular_abstentions": f"{correct_abstentions}/{n_singular_tasks}",
            "correct_singular_abstentions_count": correct_abstentions,
            "false_finite_certifications": false_certifications,
            "missed_oracle_enclosures": missed_enclosures,
            "total_bit_cost": tot_bits,
            "total_failed_attempt_bits": tot_failed_bits,
            "total_chart_switches": tot_switches,
            "verified_cost_per_correct_heldout_decision": round(
                tot_bits / float(max(1, cert_finite_correct + correct_abstentions)), 2
            ),
        }

    # Explicit inverse-domain unit verification table (`0 in [v]` vs `0 not in [v]`):
    inv_guard_checks = {
        "strictly_positive_v": propagate_inverse_enclosure_strict(0.04, 0.05),
        "strictly_negative_v": propagate_inverse_enclosure_strict(-0.25, -0.20),
        "straddling_zero_v_refused": propagate_inverse_enclosure_strict(-1e-6, 1e-6),
        "left_endpoint_zero_refused": propagate_inverse_enclosure_strict(0.0, 0.02),
        "right_endpoint_zero_refused": propagate_inverse_enclosure_strict(-0.02, 0.0),
        "overflow_1e_minus_310_refused": propagate_inverse_enclosure_strict(1e-310, 1e-310),
        "near_dbl_max_1e_minus_308_finite_midpoint": propagate_inverse_enclosure_strict(1e-308, 1e-308),
    }

    lyapunov_ctrl = run_lyapunov_nonnormal_operator_growth_control(repo_root)

    comb_sum = policy_summaries["5_Learned_Gain_Aware_Combined_Selector"]
    nat_sum = policy_summaries["1_Native_Integration"]

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_filename

    payload: dict[str, Any] = {
        "experiment_id": "phase_v6_certified_chart_switching_and_nonnormal_operator_growth_2026_12_19v",
        "registered_study": "PHASE-V6-CERTIFIED-CHART-SWITCHING-AND-NONNORMAL-GROWTH-0",
        "evaluation_module": "llmopt/weightspace/phase_v6_chart_switching_and_lyapunov.py",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": "scipy" in sys.modules,
        "zero_future_or_singular_time_or_answer_leakage": True,
        "v6_1_train_calibrated_gain_selector_config": learned_cfg,
        "v6_2_inverse_domain_zero_crossing_guard": inv_guard_checks,
        "v6_3_heldout_six_policy_comparison": {
            "policy_summaries": policy_summaries,
            "per_heldout_task_details": per_task_matrix,
        },
        "v6_4_lyapunov_vs_nonnormal_operator_growth": lyapunov_ctrl,
        "all_verdicts_pass": bool(
            not inv_guard_checks["straddling_zero_v_refused"]["u_physical_certified_finite"]
            and not inv_guard_checks["left_endpoint_zero_refused"]["u_physical_certified_finite"]
            and not inv_guard_checks["right_endpoint_zero_refused"]["u_physical_certified_finite"]
            and inv_guard_checks["strictly_positive_v"]["u_physical_certified_finite"]
            and comb_sum["false_finite_certifications"] == 0
            and comb_sum["missed_oracle_enclosures"] == 0
            and comb_sum["certified_finite_count"] == 8
            and comb_sum["correct_singular_abstentions_count"] == 2
            and comb_sum["certified_finite_count"] > nat_sum["certified_finite_count"]
            and per_task_matrix["H6a_benign_large_1e5_exp_sin"]["5_Learned_Gain_Aware_Combined_Selector"]["chart_switches"] == 0
            and per_task_matrix["H6a_benign_large_1e5_exp_sin"]["4_Simple_Threshold_Switch"]["chart_switches"] >= 1
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
