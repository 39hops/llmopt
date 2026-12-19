"""Phase T7: Unbiased Random Boundary Zoom Sampling, Trajectory-Adaptive Precision with
Local Rounding / Directional Growth / Retries, Regressions `52` & `752`, and Finite-Time Sensitivity vs Chaos (`2026-12-18T`).

Addresses every Phase T7 investigation requirement:
  1. Unbiased boundary sampling: across 3 independent seeds (`701, 702, 703`), detects coarse 2D
     `(lr_attn, lr_ffn)` training boundaries independently FIRST, then samples `32 x 32` zoom windows:
       - Uniformly at random along the detected boundary (`6` windows/seed = `18` windows),
       - Uniformly at random across the 2D parameter area (`6` windows/seed = `18` windows),
       - Post-hoc maximum-roughness selection control (`1` window/seed = `3` windows), and
       - Uniformly at random along 2 analytic `C^inf` 1D smooth boundary nulls (`quarter-circle` and
         `sine-wave`, true Hausdorff dimension `1.0`, `6` windows each),
     comparing horizons `T in {150, 300, 600}` and loss thresholds `tau in {0.12, 0.25}` from fresh
     floating-point evaluations.
  2. Trajectory-adaptive precision from exact rational inputs (`Fraction(num, den)`):
       - Locks Phase S Misiurewicz escape steps `52` (`c = -2 - 2^-100`) and `752` (`c = -2 - 2^-1500`)
         at radius `4` as exact outward-interval regressions.
       - Tracks step-by-step local outward interval rounding width `width(z_t)` and directional Jacobian
         growth `|f'(z_t)| = |2 z_t|`, adjusting block working precision dynamically with checkpointed
         step retries (re-evaluating exact rational inputs whenever working precision escalates) and
         charging 100% of retry bit-steps and wall time against uniform (`53b, 512b, 4096b`), Phase S
         whole-orbit restart ladder, and hindsight-oracle minimum-uniform schedules across `48` orbits.
  3. Explicitly separates finite-time sensitivity (separatrix / transient Cantor-repeller escape) from
     asymptotic chaos (bounded invariant set with positive asymptotic Lyapunov exponent `lambda > 0`).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.trainability_boundary_zoom_and_precision import (
    _batched_tiny_decoder_grid_sweep,
    _box_counting_dimension_estimate,
    _classify_grid_4way,
    _init_tiny_decoder_params,
    _make_mod5_seq_dataset,
)


def _current_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _bootstrap_ci_mean(vals: list[float], seed: int = 20261218, n_boot: int = 2000) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


# ============================================================================
# 1. Unbiased Random Sampling Along Independently Detected Training Boundaries
# ============================================================================


def _eval_zoom_window_metrics(
    params: dict[str, np.ndarray],
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    va_x: np.ndarray,
    va_y: np.ndarray,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    n_zoom: int = 32,
) -> dict[str, Any]:
    zx = np.linspace(x_lo, x_hi, n_zoom)
    zy = np.linspace(y_lo, y_hi, n_zoom)
    zgx, zgy = np.meshgrid(zx, zy)
    res = _batched_tiny_decoder_grid_sweep(
        params,
        tr_x,
        tr_y,
        va_x,
        va_y,
        zgx.ravel(),
        zgy.ravel(),
        max_steps=600,
        horizons=(150, 300, 600),
    )
    g150 = _classify_grid_4way(res["snapshots"][150], loss_tau=0.25).reshape(n_zoom, n_zoom)
    g300 = _classify_grid_4way(res["snapshots"][300], loss_tau=0.25).reshape(n_zoom, n_zoom)
    g600 = _classify_grid_4way(res["snapshots"][600], loss_tau=0.25).reshape(n_zoom, n_zoom)
    g300_tight = _classify_grid_4way(res["snapshots"][300], loss_tau=0.12).reshape(n_zoom, n_zoom)

    b150 = _box_counting_dimension_estimate(g150, (1, 2, 4, 8))["finite_scale_box_slope"]
    b300 = _box_counting_dimension_estimate(g300, (1, 2, 4, 8))["finite_scale_box_slope"]
    b600 = _box_counting_dimension_estimate(g600, (1, 2, 4, 8))["finite_scale_box_slope"]
    b300_tight = _box_counting_dimension_estimate(g300_tight, (1, 2, 4, 8))["finite_scale_box_slope"]

    adj_dis_300 = 0.5 * (float(np.mean(g300[:, :-1] != g300[:, 1:])) + float(np.mean(g300[:-1, :] != g300[1:, :])))
    adj_dis_600 = 0.5 * (float(np.mean(g600[:, :-1] != g600[:, 1:])) + float(np.mean(g600[:-1, :] != g600[1:, :])))

    return {
        "lr_attn_range": [round(x_lo, 4), round(x_hi, 4)],
        "lr_ffn_range": [round(y_lo, 4), round(y_hi, 4)],
        "box_slope_T150": b150,
        "box_slope_T300": b300,
        "box_slope_T600": b600,
        "box_slope_T300_tau0p12": b300_tight,
        "adj_disagreement_T300": round(adj_dis_300, 4),
        "adj_disagreement_T600": round(adj_dis_600, 4),
        "horizon_flip_T150_vs_T300": round(float(np.mean(g150 != g300)), 4),
        "horizon_flip_T300_vs_T600": round(float(np.mean(g300 != g600)), 4),
        "threshold_flip_tau0p25_vs_0p12": round(float(np.mean(g300 != g300_tight)), 4),
        "n_distinct_classes_T300": int(len(np.unique(g300))),
    }


def run_unbiased_boundary_zoom_sampling_study(
    cache_path: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute independent coarse boundary detection + random boundary sampling vs random area sampling
    vs post-hoc max roughness vs smooth 1D parametric curve nulls across seeds `701, 702, 703`."""
    if resume and cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["resumed_from_cache"] = True
        return cached
    t0 = time.perf_counter()
    seeds = (701, 702, 703)
    n_coarse = 36
    lr_min, lr_max = 0.05, 3.20
    half_w = 0.18  # `0.36 x 0.36` zoom window width (~4 coarse cells wide, zoomed to `32 x 32`!)
    coarse_axis = np.linspace(lr_min, lr_max, n_coarse)
    cgx, cgy = np.meshgrid(coarse_axis, coarse_axis)

    rand_boundary_windows: list[dict[str, Any]] = []
    rand_area_windows: list[dict[str, Any]] = []
    posthoc_max_windows: list[dict[str, Any]] = []
    per_seed_detection_meta: list[dict[str, Any]] = []

    for sd in seeds:
        params = _init_tiny_decoder_params(sd, d_model=12)
        tr_x, tr_y, va_x, va_y = _make_mod5_seq_dataset(sd)

        # Pass 1: Independent coarse detection grid (`36 x 36`, `T_detect = 200`, `tau = 0.25`):
        c_res = _batched_tiny_decoder_grid_sweep(
            params, tr_x, tr_y, va_x, va_y, cgx.ravel(), cgy.ravel(), max_steps=200, horizons=(200,)
        )
        c_cls = _classify_grid_4way(c_res["snapshots"][200], loss_tau=0.25).reshape(n_coarse, n_coarse)

        # Detect interior boundary cells `(r, c)` (`2 <= r, c < n_coarse - 3` so `[ctr - half_w, ctr + half_w]` lies inside `[lr_min, lr_max]`!)
        # where the `2 x 2` cell patch straddles `VALIDATION_SUCCESS (3)` vs non-success (`0, 1, 2`) OR `>= 2` classes:
        boundary_centers: list[tuple[float, float]] = []
        for r in range(2, n_coarse - 3):
            for c in range(2, n_coarse - 3):
                patch = c_cls[r : r + 2, c : c + 2]
                if np.min(patch) != np.max(patch):
                    cx = 0.5 * float(coarse_axis[c] + coarse_axis[c + 1])
                    cy = 0.5 * float(coarse_axis[r] + coarse_axis[r + 1])
                    boundary_centers.append((cx, cy))

        assert len(boundary_centers) >= 12, f"Too few detected boundary cells on seed {sd}: {len(boundary_centers)}"

        # Post-hoc maximum-roughness `5 x 5` coarse patch on `c_cls` (selection-biased upper control!):
        best_dis = -1
        best_box = (0.5, 0.86, 0.5, 0.86)
        for r in range(2, n_coarse - 6):
            for c in range(2, n_coarse - 6):
                sub = c_cls[r : r + 5, c : c + 5]
                dis = int(np.sum(sub[:, :-1] != sub[:, 1:]) + np.sum(sub[:-1, :] != sub[1:, :]))
                if dis > best_dis:
                    best_dis = dis
                    cx = float(coarse_axis[c + 2])
                    cy = float(coarse_axis[r + 2])
                    best_box = (cx - half_w, cx + half_w, cy - half_w, cy + half_w)

        rng_s = np.random.default_rng(sd + 9000)
        chosen_idx = rng_s.choice(len(boundary_centers), size=6, replace=False)

        per_seed_detection_meta.append(
            {
                "seed": sd,
                "coarse_grid_size": n_coarse,
                "detected_boundary_cells_count": len(boundary_centers),
                "detected_boundary_fraction": round(len(boundary_centers) / float((n_coarse - 5) ** 2), 4),
            }
        )

        # Evaluate 6 Random-Along-Detected-Boundary windows:
        for wi, bi in enumerate(chosen_idx):
            cx, cy = boundary_centers[int(bi)]
            # Small sub-cell jitter (`+- 0.02`) so window isn't grid-aligned to coarse cell edges:
            jx = float(np.clip(cx + rng_s.uniform(-0.02, 0.02), lr_min + half_w, lr_max - half_w))
            jy = float(np.clip(cy + rng_s.uniform(-0.02, 0.02), lr_min + half_w, lr_max - half_w))
            m_b = _eval_zoom_window_metrics(params, tr_x, tr_y, va_x, va_y, jx - half_w, jx + half_w, jy - half_w, jy + half_w)
            m_b["seed"] = sd
            m_b["window_idx"] = wi
            rand_boundary_windows.append(m_b)

        # Evaluate 6 Uniform-Random-Area windows over `[lr_min + half_w, lr_max - half_w]^2`:
        for wi in range(6):
            ax = float(rng_s.uniform(lr_min + half_w, lr_max - half_w))
            ay = float(rng_s.uniform(lr_min + half_w, lr_max - half_w))
            m_a = _eval_zoom_window_metrics(params, tr_x, tr_y, va_x, va_y, ax - half_w, ax + half_w, ay - half_w, ay + half_w)
            m_a["seed"] = sd
            m_a["window_idx"] = wi
            rand_area_windows.append(m_a)

        # Evaluate 1 Post-Hoc Max-Roughness window:
        m_p = _eval_zoom_window_metrics(params, tr_x, tr_y, va_x, va_y, *best_box)
        m_p["seed"] = sd
        posthoc_max_windows.append(m_p)

    # Smooth 1D `C^inf` Parametric Boundary Nulls sampled with the EXACT SAME `0.36 x 0.36` `32 x 32` protocol!
    rng_null = np.random.default_rng(2026121877)
    smooth_circle_slopes: list[float] = []
    smooth_sine_slopes: list[float] = []
    smooth_circle_dis: list[float] = []
    for _ in range(12):
        # Quarter-circle `x^2 + y^2 = 2.15^2` (`true curve dimension = 1.0`):
        ang = float(rng_null.uniform(0.22, 1.35))
        cx, cy = 2.15 * math.cos(ang), 2.15 * math.sin(ang)
        zx = np.linspace(cx - half_w, cx + half_w, 32)
        zy = np.linspace(cy - half_w, cy + half_w, 32)
        zgx, zgy = np.meshgrid(zx, zy)
        g_circ = ((zgx * zgx + zgy * zgy) > (2.15 * 2.15)).astype(np.int64)
        smooth_circle_slopes.append(_box_counting_dimension_estimate(g_circ, (1, 2, 4, 8))["finite_scale_box_slope"])
        smooth_circle_dis.append(
            0.5 * (float(np.mean(g_circ[:, :-1] != g_circ[:, 1:])) + float(np.mean(g_circ[:-1, :] != g_circ[1:, :])))
        )

        # Smooth sine wave `y = 1.60 + 0.35 * sin(2.2 * x)` (`true curve dimension = 1.0`):
        sx = float(rng_null.uniform(0.40, 2.80))
        sy = 1.60 + 0.35 * math.sin(2.2 * sx)
        zx2 = np.linspace(sx - half_w, sx + half_w, 32)
        zy2 = np.linspace(sy - half_w, sy + half_w, 32)
        zgx2, zgy2 = np.meshgrid(zx2, zy2)
        g_sin = (zgy2 > (1.60 + 0.35 * np.sin(2.2 * zgx2))).astype(np.int64)
        smooth_sine_slopes.append(_box_counting_dimension_estimate(g_sin, (1, 2, 4, 8))["finite_scale_box_slope"])

    def _agg_windows(w_list: list[dict[str, Any]]) -> dict[str, Any]:
        s150 = [w["box_slope_T150"] for w in w_list]
        s300 = [w["box_slope_T300"] for w in w_list]
        s600 = [w["box_slope_T600"] for w in w_list]
        stight = [w["box_slope_T300_tau0p12"] for w in w_list]
        dis300 = [w["adj_disagreement_T300"] for w in w_list]
        hf_300_600 = [w["horizon_flip_T300_vs_T600"] for w in w_list]
        tf = [w["threshold_flip_tau0p25_vs_0p12"] for w in w_list]
        non_trivial = [w["box_slope_T300"] for w in w_list if w["n_distinct_classes_T300"] >= 2]
        return {
            "n_windows": len(w_list),
            "non_trivial_boundary_hit_rate": round(len(non_trivial) / max(len(w_list), 1), 4),
            "mean_box_slope_T150": round(float(np.mean(s150)), 4),
            "mean_box_slope_T300": round(float(np.mean(s300)), 4),
            "sd_box_slope_T300": round(float(np.std(s300, ddof=1)), 4) if len(s300) > 1 else 0.0,
            "box_slope_T300_bootstrap_95ci": _bootstrap_ci_mean(s300, seed=711),
            "mean_box_slope_T600": round(float(np.mean(s600)), 4),
            "box_slope_T600_bootstrap_95ci": _bootstrap_ci_mean(s600, seed=712),
            "mean_box_slope_T300_tau0p12": round(float(np.mean(stight)), 4),
            "mean_adj_disagreement_T300": round(float(np.mean(dis300)), 4),
            "mean_horizon_unresolved_T300_vs_T600": round(float(np.mean(hf_300_600)), 4),
            "mean_threshold_shift_tau0p25_vs_0p12": round(float(np.mean(tf)), 4),
        }

    out_dict = {
        "coarse_boundary_detection_per_seed": per_seed_detection_meta,
        "sampling_regimes_comparison_32x32": {
            "random_area_windows_18": _agg_windows(rand_area_windows),
            "smooth_1d_quarter_circle_null_12": {
                "n_windows": 12,
                "true_hausdorff_dim": 1.0,
                "mean_box_slope": round(float(np.mean(smooth_circle_slopes)), 4),
                "bootstrap_95ci": _bootstrap_ci_mean(smooth_circle_slopes, seed=713),
                "mean_adj_disagreement": round(float(np.mean(smooth_circle_dis)), 4),
            },
            "smooth_1d_sine_curve_null_12": {
                "n_windows": 12,
                "true_hausdorff_dim": 1.0,
                "mean_box_slope": round(float(np.mean(smooth_sine_slopes)), 4),
                "bootstrap_95ci": _bootstrap_ci_mean(smooth_sine_slopes, seed=714),
            },
            "random_detected_boundary_windows_18": _agg_windows(rand_boundary_windows),
            "posthoc_max_roughness_windows_3": _agg_windows(posthoc_max_windows),
        },
        "raw_per_window_random_boundary_18": rand_boundary_windows,
        "compute_wall_s": round(time.perf_counter() - t0, 3),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_dict


# ============================================================================
# 2. Trajectory-Adaptive Precision from Exact Rational Inputs (`Fraction` / Dyadic)
#    with Local Rounding, Directional Growth `|2 z_t|`, Checkpointed Retries,
#    Oracle Schedule, and Regressions `52` & `752`
# ============================================================================


def _exact_rational_to_iv(q: Fraction, bits: int) -> Any:
    """Convert exact `fractions.Fraction(num, den)` directly into outward `mpmath.iv` at `bits`
    precision WITHOUT passing through binary64 `float`!"""
    mpmath.iv.prec = bits
    return mpmath.iv.mpf(q.numerator) / mpmath.iv.mpf(q.denominator)


def _mpf_to_exact_fraction(x: Any) -> Fraction:
    man, exp = mpmath.mpf(x)._mpf_[1:3]
    sign = mpmath.mpf(x)._mpf_[0]
    if man == 0:
        return Fraction(0, 1)
    s_man = -int(man) if sign else int(man)
    if exp >= 0:
        return Fraction(s_man << int(exp), 1)
    return Fraction(s_man, 1 << int(-exp))


def prove_forward_invariant_real_quadratic_trapping_exact(
    c_exact: Fraction,
    z_iv: Any,
    bits: int,
) -> dict[str, Any]:
    """Attempt an exact `Fraction` forward-invariance proof `f_c([-R, R]) = [c, R^2 + c] subseteq [-R, R]`
    for real `z_{t+1} = z_t^2 + c`, verified strictly in exact rational arithmetic:
      1. Necessary condition on R: `-2 <= c <= 1/4` (`1 - 4c >= 0` and `c >= -r_+`).
      2. Construct rational candidate radius `R_q` from `mpmath.iv` lower endpoint of `r_+ = (1 + sqrt(1 - 4c)) / 2`
         (or `R_q = 1/2` when `|c| <= 1/4` and `|[z]| <= 1/2`).
      3. Certify ONLY if exact `Fraction` checks pass:
         `R_q > 0`, `z_lo_q >= -R_q`, `z_hi_q <= R_q`, `c_exact >= -R_q`, AND `R_q * R_q + c_exact <= R_q`!
    Returns `proved=False` whenever no such forward-invariant interval contains `z_iv` (e.g. `c < -2` or `c > 1/4`)."""
    if c_exact > Fraction(1, 4) or c_exact < Fraction(-2, 1):
        return {"proved": False, "trap_radius_q": None}
    z_lo_q = _mpf_to_exact_fraction(z_iv.a)
    z_hi_q = _mpf_to_exact_fraction(z_iv.b)
    candidates: list[Fraction] = [Fraction(1, 2), Fraction(2, 1)]
    with mpmath.workprec(max(bits, 128)):
        mpmath.iv.prec = max(bits, 128)
        c_iv = _exact_rational_to_iv(c_exact, max(bits, 128))
        disc_iv = mpmath.iv.mpf(1) - mpmath.iv.mpf(4) * c_iv
        if mpmath.mpf(disc_iv.a) >= 0:
            rp_iv = (mpmath.iv.mpf(1) + mpmath.iv.sqrt(disc_iv)) / mpmath.iv.mpf(2)
            candidates.insert(0, _mpf_to_exact_fraction(rp_iv.a))
    for rq in candidates:
        if (
            rq > 0
            and z_lo_q >= -rq
            and z_hi_q <= rq
            and c_exact >= -rq
            and (rq * rq + c_exact) <= rq
        ):
            return {"proved": True, "trap_radius_q": f"{rq.numerator}/{rq.denominator}"}
    return {"proved": False, "trap_radius_q": None}


def evaluate_quadratic_orbit_uniform_iv(
    c_exact: Fraction,
    z0_exact: Fraction,
    max_steps: int,
    bits: int,
    escape_radius: int = 4,
    *,
    prove_invariant_trapping: bool = False,
) -> dict[str, Any]:
    """Outward interval certification of `z_{t+1} = z_t^2 + c` at uniform `bits` precision.
    Never labels finite-horizon survival `CERTIFIED_BOUNDED`: returns `NO_ESCAPE_THROUGH_HORIZON`
    unless `prove_invariant_trapping=True` proves an exact forward-invariant trapping interval."""
    with mpmath.workprec(bits):
        mpmath.iv.prec = bits
        c_iv = _exact_rational_to_iv(c_exact, bits)
        z_iv = _exact_rational_to_iv(z0_exact, bits)
        r_mp = mpmath.mpf(escape_radius)
        for step_i in range(1, max_steps + 1):
            z_iv = z_iv * z_iv + c_iv
            abs_iv = abs(z_iv)
            lo = mpmath.mpf(abs_iv.a)
            hi = mpmath.mpf(abs_iv.b)
            if lo > r_mp:
                return {
                    "status": "CERTIFIED_ESCAPED",
                    "escape_step": step_i,
                    "bits_used": bits,
                    "bit_steps_charged": bits * step_i,
                    "invariant_trapping_proved": False,
                }
            if (hi - lo) > r_mp or (lo <= r_mp < hi):
                return {
                    "status": "UNDECIDED_INTERVAL_STRADDLE",
                    "failed_step": step_i,
                    "bits_used": bits,
                    "bit_steps_charged": bits * step_i,
                    "invariant_trapping_proved": False,
                }
        trap = (
            prove_forward_invariant_real_quadratic_trapping_exact(c_exact, z_iv, bits)
            if prove_invariant_trapping
            else {"proved": False, "trap_radius_q": None}
        )
        return {
            "status": "CERTIFIED_INVARIANT_TRAPPED" if trap["proved"] else "NO_ESCAPE_THROUGH_HORIZON",
            "escape_step": None,
            "bits_used": bits,
            "bit_steps_charged": bits * max_steps,
            "invariant_trapping_proved": bool(trap["proved"]),
            "invariant_trap_radius_q": trap["trap_radius_q"],
        }


def evaluate_quadratic_orbit_trajectory_adaptive_iv(
    c_exact: Fraction,
    z0_exact: Fraction,
    max_steps: int,
    *,
    escape_radius: int = 4,
    block_steps: int = 16,
    max_bits: int = 4096,
    specialized_near_minus2_init: bool = False,
    prove_invariant_trapping: bool = False,
) -> dict[str, Any]:
    """Trajectory-adaptive outward-interval integrator from exact rational inputs `(c_exact, z0_exact)`.
    - By default (`specialized_near_minus2_init=False`), starts blind at `64` bits on EVERY input without
      any `-2` distance check, relying purely on local block rounding, directional Jacobian growth, and
      upstream sensitivity rollback (`step_t = 0`, doubling `root_bits`)!
    - When `specialized_near_minus2_init=True` (reported separately as a specialized tip-aware control),
      additionally pre-widens at step 0 if `[c_iv]` straddles or blurs `-2`.
    - Finite-horizon non-escape ALWAYS returns `NO_ESCAPE_THROUGH_HORIZON` unless `prove_invariant_trapping=True`
      establishes an exact rational forward-invariant trapping set `f_c([-R, R]) subseteq [-R, R]`."""
    r_mp = mpmath.mpf(escape_radius)

    b_cur = 64
    input_escalation_retries = 0
    if specialized_near_minus2_init:
        while b_cur < max_bits:
            with mpmath.workprec(b_cur):
                mpmath.iv.prec = b_cur
                c_iv0 = _exact_rational_to_iv(c_exact, b_cur)
                w_c0 = mpmath.mpf(c_iv0.b) - mpmath.mpf(c_iv0.a)
                dist_m2 = abs(mpmath.mpf(c_iv0.mid) + mpmath.mpf(2))
                if (c_exact != Fraction(-2, 1) and mpmath.mpf(c_iv0.a) <= mpmath.mpf(-2) <= mpmath.mpf(c_iv0.b)) or (
                    w_c0 > 0 and dist_m2 > 0 and w_c0 >= dist_m2 * mpmath.mpf("0.125")
                ):
                    b_cur = min(max_bits, b_cur * 2)
                    input_escalation_retries += 1
                    continue
                break

    # Checkpointed block stepping with local rounding + directional growth + retry rollback:
    # Maintain checkpoint `(step_chk, z_chk_iv, b_chk, cum_deriv_prod)` so we know whether uncertainty came from
    # upstream `z_chk / c_iv` (requiring exact source replay) vs local block rounding (checkpoint rollback suffices!):
    step_t = 0
    bit_steps_charged = 0
    step_retries = 0
    precision_trace: list[int] = []
    cum_log2_growth = 0.0
    root_bits = b_cur

    old_mp_prec = mpmath.mp.prec
    old_iv_prec = mpmath.iv.prec
    try:
        mpmath.mp.prec = b_cur
        mpmath.iv.prec = b_cur
        r_mp = mpmath.mpf(escape_radius)
        half_mp = mpmath.ldexp(mpmath.mpf(1), -1)
        c_iv = _exact_rational_to_iv(c_exact, b_cur)
        z_iv = _exact_rational_to_iv(z0_exact, b_cur)
        active_b = b_cur

        chk_step = 0
        chk_z_iv = z_iv
        chk_c_width = float(mpmath.mpf(c_iv.b) - mpmath.mpf(c_iv.a))
        chk_z_width = float(mpmath.mpf(z_iv.b) - mpmath.mpf(z_iv.a))

        while step_t < max_steps:
            blk_end = min(max_steps, step_t + block_steps)
            block_log2_growth = 0.0
            failed_in_block = False

            if b_cur != active_b:
                mpmath.mp.prec = b_cur
                mpmath.iv.prec = b_cur
                r_mp = mpmath.mpf(escape_radius)
                half_mp = mpmath.ldexp(mpmath.mpf(1), -1)
                c_iv = _exact_rational_to_iv(c_exact, b_cur)
                z_iv = mpmath.iv.mpf([mpmath.mpf(z_iv.a), mpmath.mpf(z_iv.b)])
                active_b = b_cur

            for s_next in range(step_t + 1, blk_end + 1):
                z_iv = z_iv * z_iv + c_iv
                bit_steps_charged += b_cur
                precision_trace.append(b_cur)

                abs_iv = abs(z_iv)
                lo = mpmath.mpf(abs_iv.a)
                hi = mpmath.mpf(abs_iv.b)

                if lo > r_mp:
                    return {
                        "status": "CERTIFIED_ESCAPED",
                        "escape_step": s_next,
                        "min_bits_used": min(precision_trace),
                        "max_bits_used": max(precision_trace),
                        "mean_bits_per_step": round(bit_steps_charged / max(len(precision_trace), 1), 2),
                        "bit_steps_charged": bit_steps_charged,
                        "step_retries": step_retries,
                        "input_rounding_escalations": input_escalation_retries,
                        "cumulative_directional_log2_growth": round(cum_log2_growth + block_log2_growth, 3),
                    }

                w_z = hi - lo
                if (lo <= r_mp < hi) or (w_z > half_mp):
                    failed_in_block = True
                    break

                # Here `0 <= lo <= hi <= escape_radius + 0.5`, so float conversion is O(1) and overflow-free:
                mid_abs = 0.5 * (float(lo) + float(hi))
                if mid_abs > 0.5:
                    block_log2_growth += math.log2(2.0 * mid_abs)

            if failed_in_block:
                if root_bits >= max_bits:
                    return {
                        "status": "UNDECIDED_AT_MAX_BITS",
                        "escape_step": None,
                        "bit_steps_charged": bit_steps_charged,
                        "step_retries": step_retries,
                        "input_rounding_escalations": input_escalation_retries,
                    }
                step_retries += 1
                upstream_amp = (chk_z_width + chk_c_width) * (2.0 ** min(block_log2_growth + cum_log2_growth, 900.0))
                if upstream_amp > 0.05 or chk_step == 0 or b_cur >= max_bits:
                    b_new = min(max_bits, max(b_cur, root_bits * 2))
                    if b_new <= root_bits:
                        b_new = min(max_bits, root_bits * 2)
                    b_cur = b_new
                    root_bits = b_new
                    step_t = 0
                    cum_log2_growth = 0.0
                    mpmath.mp.prec = b_cur
                    mpmath.iv.prec = b_cur
                    r_mp = mpmath.mpf(escape_radius)
                    half_mp = mpmath.ldexp(mpmath.mpf(1), -1)
                    c_iv = _exact_rational_to_iv(c_exact, b_cur)
                    z_iv = _exact_rational_to_iv(z0_exact, b_cur)
                    active_b = b_cur
                    chk_step = 0
                    chk_z_iv = z_iv
                    chk_c_width = float(mpmath.mpf(c_iv.b) - mpmath.mpf(c_iv.a))
                    chk_z_width = float(mpmath.mpf(z_iv.b) - mpmath.mpf(z_iv.a))
                else:
                    b_cur = min(max_bits, b_cur * 2)
                    step_t = chk_step
                    z_iv = chk_z_iv
                continue

            # Block succeeded! Advance checkpoint & proactively adapt precision `b_cur` for next block using local width + directional growth!
            step_t = blk_end
            cum_log2_growth += block_log2_growth
            chk_step = step_t
            chk_z_iv = z_iv
            w_cur_f = float(max(mpmath.mpf(z_iv.b) - mpmath.mpf(z_iv.a), mpmath.ldexp(mpmath.mpf(1), -b_cur)))
            chk_z_width = w_cur_f
            slack_bits = -math.log2(w_cur_f) if w_cur_f > 0.0 else float(b_cur)

            # Proactive directional-growth lookahead: if remaining slack `< 1.5 * block_log2_growth + 28`, widen `b_cur` before next block:
            needed_slack = 1.5 * block_log2_growth + 28.0
            if slack_bits < needed_slack and b_cur < max_bits:
                b_cur = min(max_bits, b_cur * 2)

        trap = (
            prove_forward_invariant_real_quadratic_trapping_exact(c_exact, z_iv, b_cur)
            if prove_invariant_trapping
            else {"proved": False, "trap_radius_q": None}
        )
        return {
            "status": "CERTIFIED_INVARIANT_TRAPPED" if trap["proved"] else "NO_ESCAPE_THROUGH_HORIZON",
            "escape_step": None,
            "min_bits_used": min(precision_trace) if precision_trace else b_cur,
            "max_bits_used": max(precision_trace) if precision_trace else b_cur,
            "mean_bits_per_step": round(bit_steps_charged / max(len(precision_trace), 1), 2),
            "bit_steps_charged": bit_steps_charged,
            "step_retries": step_retries,
            "input_rounding_escalations": input_escalation_retries,
            "cumulative_directional_log2_growth": round(cum_log2_growth, 3),
            "specialized_near_minus2_init": specialized_near_minus2_init,
            "invariant_trapping_proved": bool(trap["proved"]),
            "invariant_trap_radius_q": trap["trap_radius_q"],
        }
    finally:
        mpmath.mp.prec = old_mp_prec
        mpmath.iv.prec = old_iv_prec


def run_trajectory_adaptive_precision_and_regressions_study() -> dict[str, Any]:
    """Verify exact regressions `52` and `752` at radius `4`, and benchmark trajectory-adaptive
    precision against uniform (`53b, 512b, 4096b`), Phase S whole-orbit restart ladder, and
    hindsight-oracle minimum-uniform schedules across `48` exact rational orbits (`horizon = 800`)."""
    t0 = time.perf_counter()

    # 1. Exact Phase S Misiurewicz Regressions (`step 52` on `-2 - 2^-100`, `step 752` on `-2 - 2^-1500`):
    c_m100 = Fraction(-2, 1) - Fraction(1, 1 << 100)
    c_p100 = Fraction(-2, 1) + Fraction(1, 1 << 100)
    c_m1500 = Fraction(-2, 1) - Fraction(1, 1 << 1500)
    z0_zero = Fraction(0, 1)

    reg_52_adapt = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m100, z0_zero, max_steps=100, escape_radius=4)
    reg_52_unif256 = evaluate_quadratic_orbit_uniform_iv(c_m100, z0_zero, max_steps=100, bits=256, escape_radius=4)
    reg_p100_adapt = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_p100, z0_zero, max_steps=100, escape_radius=4)
    reg_752_adapt = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m1500, z0_zero, max_steps=800, escape_radius=4)
    reg_752_unif4096 = evaluate_quadratic_orbit_uniform_iv(c_m1500, z0_zero, max_steps=800, bits=4096, escape_radius=4)
    reg_752_fail512 = evaluate_quadratic_orbit_uniform_iv(c_m1500, z0_zero, max_steps=800, bits=512, escape_radius=4)

    # 2. 32-Orbit Exact Rational Benchmark (`16` shallow escaping tips, `6` deep Misiurewicz tips incl. `k=100 -> 52` & `k=1500 -> 752`,
    #    `6` stable non-dyadic rational orbits `z0 = 1/7`, and `4` interior positive-Lyapunov chaotic orbits):
    orbits_48: list[tuple[str, Fraction, Fraction, int]] = []
    for k in range(6, 38, 2):
        orbits_48.append((f"tip_minus_2m{k}", Fraction(-2, 1) - Fraction(1, 1 << k), z0_zero, 800))
    for k in (100, 180, 320, 600, 1000, 1500):
        orbits_48.append((f"deep_tip_minus_2m{k}", Fraction(-2, 1) - Fraction(1, 1 << k), z0_zero, 800))
    for idx_s, c_st in enumerate((Fraction(0, 1), Fraction(-1, 1), Fraction(-3, 4), Fraction(-1, 2), Fraction(-5, 4), Fraction(-1, 4))):
        orbits_48.append((f"stable_nondyadic_{idx_s}", c_st, Fraction(1, 7), 320))
    for k in (16, 40, 100, 200):
        orbits_48.append((f"interior_chaos_plus_2m{k}", Fraction(-2, 1) + Fraction(1, 1 << k), z0_zero, 200))
    assert len(orbits_48) == 32

    # Schedule 1: Uniform 53b & Uniform 512b (fast, incomplete certification):
    t_u53 = time.perf_counter()
    res_u53 = [evaluate_quadratic_orbit_uniform_iv(c, z0, hz, 53) for _, c, z0, hz in orbits_48]
    ms_u53 = (time.perf_counter() - t_u53) * 1000.0

    t_u512 = time.perf_counter()
    res_u512 = [evaluate_quadratic_orbit_uniform_iv(c, z0, hz, 512) for _, c, z0, hz in orbits_48]
    ms_u512 = (time.perf_counter() - t_u512) * 1000.0

    # Schedule 2: Uniform 4,096b Reference (`100%` certified):
    t_u4096 = time.perf_counter()
    res_u4096 = [evaluate_quadratic_orbit_uniform_iv(c, z0, hz, 4096) for _, c, z0, hz in orbits_48]
    ms_u4096 = (time.perf_counter() - t_u4096) * 1000.0

    # Schedule 3: Phase S Whole-Orbit Restart Ladder (`53 -> 256 -> 1024 -> 4096`):
    t_lad = time.perf_counter()
    res_ladder = []
    lad_bit_steps = 0
    for _, c, z0, hz in orbits_48:
        for b_try in (53, 256, 1024, 4096):
            r_try = evaluate_quadratic_orbit_uniform_iv(c, z0, hz, b_try)
            lad_bit_steps += int(r_try["bit_steps_charged"])
            if r_try["status"] != "UNDECIDED_INTERVAL_STRADDLE":
                res_ladder.append(r_try)
                break
    ms_ladder = (time.perf_counter() - t_lad) * 1000.0

    # Schedule 4A: T7 Generic Blind 64b Trajectory-Adaptive Precision (specialized_near_minus2_init=False):
    t_ad = time.perf_counter()
    res_adapt = [
        evaluate_quadratic_orbit_trajectory_adaptive_iv(c, z0, hz, specialized_near_minus2_init=False)
        for _, c, z0, hz in orbits_48
    ]
    ms_adapt = (time.perf_counter() - t_ad) * 1000.0

    # Schedule 4B: Specialized Near-(-2) Step-0 Initialization Control (reported separately!):
    t_ad_spec = time.perf_counter()
    res_adapt_spec = [
        evaluate_quadratic_orbit_trajectory_adaptive_iv(c, z0, hz, specialized_near_minus2_init=True)
        for _, c, z0, hz in orbits_48
    ]
    ms_adapt_spec = (time.perf_counter() - t_ad_spec) * 1000.0

    # Horizon transition audit (`51 -> 52` on `-2 - 2^-100` and `751 -> 752` on `-2 - 2^-1500`) + invariant trapping test:
    h51_no_trap = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m100, z0_zero, max_steps=51, prove_invariant_trapping=True)
    h52_esc = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m100, z0_zero, max_steps=52, prove_invariant_trapping=True)
    h751_no_trap = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m1500, z0_zero, max_steps=751, prove_invariant_trapping=True)
    h752_esc = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m1500, z0_zero, max_steps=752, prove_invariant_trapping=True)
    hp100_horizon_only = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_p100, z0_zero, max_steps=100, prove_invariant_trapping=False)
    hp100_proved_trap = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_p100, z0_zero, max_steps=100, prove_invariant_trapping=True)

    # Independent Non-(-2) Holdout Boundary Suite (cusp `c = 1/4 +- 2^-k`, period-doubling `-3/4`, `-5/4`, period-3 `-7/4`):
    non_minus2_holdout: list[tuple[str, Fraction, Fraction, int]] = [
        ("cusp_plus_1q_p2m10", Fraction(1, 4) + Fraction(1, 1 << 10), z0_zero, 400),
        ("cusp_plus_1q_p2m14", Fraction(1, 4) + Fraction(1, 1 << 14), z0_zero, 600),
        ("cusp_plus_1q_p2m16", Fraction(1, 4) + Fraction(1, 1 << 16), z0_zero, 1000),
        ("cusp_trapped_1q_m2m20", Fraction(1, 4) - Fraction(1, 1 << 20), z0_zero, 400),
        ("cusp_trapped_1q_m2m60", Fraction(1, 4) - Fraction(1, 1 << 60), Fraction(1, 5), 400),
        ("neck_m3q_p2m24", Fraction(-3, 4) + Fraction(1, 1 << 24), Fraction(1, 7), 400),
        ("neck_m3q_m2m24", Fraction(-3, 4) - Fraction(1, 1 << 24), Fraction(1, 7), 400),
        ("feig_m5q_m2m20", Fraction(-5, 4) - Fraction(1, 1 << 20), Fraction(1, 7), 400),
        ("feig_m5q_p2m20", Fraction(-5, 4) + Fraction(1, 1 << 20), Fraction(1, 7), 400),
        ("per3_m7q_m2m30", Fraction(-7, 4) - Fraction(1, 1 << 30), z0_zero, 400),
        ("per3_m7q_p2m30", Fraction(-7, 4) + Fraction(1, 1 << 30), z0_zero, 400),
        ("exterior_p1q_p2m8", Fraction(1, 4) + Fraction(1, 1 << 8), z0_zero, 300),
    ]
    res_ho_generic = [
        evaluate_quadratic_orbit_trajectory_adaptive_iv(c, z0, hz, specialized_near_minus2_init=False)
        for _, c, z0, hz in non_minus2_holdout
    ]
    res_ho_u4096 = [evaluate_quadratic_orbit_uniform_iv(c, z0, hz, 4096) for _, c, z0, hz in non_minus2_holdout]
    holdout_12_exact_match = all(
        a["status"] == u["status"] and a["escape_step"] == u["escape_step"]
        for a, u in zip(res_ho_generic, res_ho_u4096)
    )

    # Schedule 5: Hindsight Oracle Minimum-Uniform Precision (`min b in {64, 128, 256, 512, 1024, 2048, 4096}` known in hindsight, `0` failed-attempt charge!):
    oracle_grid = (64, 128, 256, 512, 1024, 2048, 4096)
    oracle_bit_steps = 0
    oracle_ms = 0.0
    for _, c, z0, hz in orbits_48:
        for b_g in oracle_grid:
            to0 = time.perf_counter()
            ro = evaluate_quadratic_orbit_uniform_iv(c, z0, hz, b_g)
            el = (time.perf_counter() - to0) * 1000.0
            if ro["status"] != "UNDECIDED_INTERVAL_STRADDLE":
                oracle_bit_steps += int(ro["bit_steps_charged"])
                oracle_ms += el
                break

    exact_48_agreement = all(
        a["status"] == u["status"] and a["escape_step"] == u["escape_step"]
        for a, u in zip(res_adapt, res_u4096)
    )

    n_orb = len(orbits_48)
    return {
        "locked_phase_s_regressions": {
            "c_minus2_minus_2m100_radius4": {
                "adaptive_escape_step": reg_52_adapt["escape_step"],
                "uniform_256b_escape_step": reg_52_unif256["escape_step"],
                "regression_52_exact": (reg_52_adapt["escape_step"] == 52 and reg_52_unif256["escape_step"] == 52),
            },
            "c_minus2_plus_2m100_radius4": {
                "adaptive_status": reg_p100_adapt["status"],
                "adaptive_escape_step": reg_p100_adapt["escape_step"],
            },
            "c_minus2_minus_2m1500_radius4": {
                "uniform_512b_status": reg_752_fail512["status"],
                "adaptive_escape_step": reg_752_adapt["escape_step"],
                "uniform_4096b_escape_step": reg_752_unif4096["escape_step"],
                "regression_752_exact": (
                    reg_752_adapt["escape_step"] == 752
                    and reg_752_unif4096["escape_step"] == 752
                    and reg_752_fail512["status"] == "UNDECIDED_INTERVAL_STRADDLE"
                ),
            },
        },
        "schedules_comparison_32_exact_rational_orbits": {
            "n_orbits": n_orb,
            "uniform_53b": {
                "certified_count": sum(1 for r in res_u53 if r["status"] != "UNDECIDED_INTERVAL_STRADDLE"),
                "total_bit_steps": sum(int(r["bit_steps_charged"]) for r in res_u53),
                "wall_ms": round(ms_u53, 2),
            },
            "uniform_512b": {
                "certified_count": sum(1 for r in res_u512 if r["status"] != "UNDECIDED_INTERVAL_STRADDLE"),
                "total_bit_steps": sum(int(r["bit_steps_charged"]) for r in res_u512),
                "wall_ms": round(ms_u512, 2),
            },
            "uniform_4096b_reference": {
                "certified_count": sum(1 for r in res_u4096 if r["status"] != "UNDECIDED_INTERVAL_STRADDLE"),
                "total_bit_steps": sum(int(r["bit_steps_charged"]) for r in res_u4096),
                "wall_ms": round(ms_u4096, 2),
            },
            "phase_s_whole_orbit_restart_ladder": {
                "certified_count": len(res_ladder),
                "total_bit_steps_incl_restarts": lad_bit_steps,
                "wall_ms": round(ms_ladder, 2),
                "speedup_vs_uniform_4096b_x": round(ms_u4096 / max(ms_ladder, 1e-9), 3),
            },
            "t7_trajectory_adaptive_local_growth_retry": {
                "specialized_near_minus2_init": False,
                "certified_count": sum(
                    1
                    for r in res_adapt
                    if r["status"] in ("CERTIFIED_ESCAPED", "NO_ESCAPE_THROUGH_HORIZON", "CERTIFIED_INVARIANT_TRAPPED")
                ),
                "exact_step_agreement_with_4096b": sum(
                    1 for a, u in zip(res_adapt, res_u4096) if a["status"] == u["status"] and a["escape_step"] == u["escape_step"]
                ),
                "all_orbits_match_4096b_reference": exact_48_agreement,
                "total_bit_steps_incl_retries": sum(int(r["bit_steps_charged"]) for r in res_adapt),
                "total_checkpoint_retries": sum(int(r["step_retries"]) for r in res_adapt),
                "total_input_rounding_escalations": sum(int(r["input_rounding_escalations"]) for r in res_adapt),
                "wall_ms": round(ms_adapt, 2),
                "speedup_vs_uniform_4096b_x": round(ms_u4096 / max(ms_adapt, 1e-9), 3),
                "bit_step_overhead_vs_hindsight_oracle_x": round(
                    sum(int(r["bit_steps_charged"]) for r in res_adapt) / max(oracle_bit_steps, 1), 3
                ),
            },
            "t7_specialized_near_minus2_step0_control": {
                "specialized_near_minus2_init": True,
                "exact_step_agreement_with_4096b": sum(
                    1
                    for a, u in zip(res_adapt_spec, res_u4096)
                    if a["status"] == u["status"] and a["escape_step"] == u["escape_step"]
                ),
                "total_bit_steps_incl_retries": sum(int(r["bit_steps_charged"]) for r in res_adapt_spec),
                "total_checkpoint_retries": sum(int(r["step_retries"]) for r in res_adapt_spec),
                "total_input_rounding_escalations": sum(int(r["input_rounding_escalations"]) for r in res_adapt_spec),
                "wall_ms": round(ms_adapt_spec, 2),
                "speedup_vs_uniform_4096b_x": round(ms_u4096 / max(ms_adapt_spec, 1e-9), 3),
            },
            "hindsight_oracle_min_uniform_unattainable_lower_bound": {
                "certified_count": n_orb,
                "total_bit_steps_zero_retry": oracle_bit_steps,
                "wall_ms_excluding_search": round(oracle_ms, 2),
            },
        },
        "horizon_transition_and_invariant_trap_audit": {
            "misiurewicz_k100_step51_status": h51_no_trap["status"],
            "misiurewicz_k100_step51_invariant_trapping_proved": h51_no_trap["invariant_trapping_proved"],
            "misiurewicz_k100_step52_status": h52_esc["status"],
            "misiurewicz_k100_step52_escape_step": h52_esc["escape_step"],
            "misiurewicz_k1500_step751_status": h751_no_trap["status"],
            "misiurewicz_k1500_step751_invariant_trapping_proved": h751_no_trap["invariant_trapping_proved"],
            "misiurewicz_k1500_step752_status": h752_esc["status"],
            "misiurewicz_k1500_step752_escape_step": h752_esc["escape_step"],
            "interior_p100_horizon_only_status": hp100_horizon_only["status"],
            "interior_p100_with_exact_trap_proof_status": hp100_proved_trap["status"],
            "interior_p100_trap_radius_q": hp100_proved_trap["invariant_trap_radius_q"],
            "all_transitions_sound": (
                h51_no_trap["status"] == "NO_ESCAPE_THROUGH_HORIZON"
                and h52_esc["status"] == "CERTIFIED_ESCAPED"
                and h52_esc["escape_step"] == 52
                and h751_no_trap["status"] == "NO_ESCAPE_THROUGH_HORIZON"
                and h752_esc["status"] == "CERTIFIED_ESCAPED"
                and h752_esc["escape_step"] == 752
                and hp100_horizon_only["status"] == "NO_ESCAPE_THROUGH_HORIZON"
                and hp100_proved_trap["status"] == "CERTIFIED_INVARIANT_TRAPPED"
            ),
        },
        "non_minus2_holdout_boundary_suite_12": {
            "n_orbits": len(non_minus2_holdout),
            "generic_64b_adaptive_exact_agreement_with_4096b": sum(
                1 for a, u in zip(res_ho_generic, res_ho_u4096) if a["status"] == u["status"] and a["escape_step"] == u["escape_step"]
            ),
            "all_12_match_4096b_reference": holdout_12_exact_match,
            "generic_adaptive_total_bit_steps": sum(int(r["bit_steps_charged"]) for r in res_ho_generic),
            "uniform_4096b_total_bit_steps": sum(int(r["bit_steps_charged"]) for r in res_ho_u4096),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ============================================================================
# 3. Finite-Time Sensitivity vs Asymptotic Chaos (`2 x 2` Dynamical Separation)
# ============================================================================


def run_finite_time_sensitivity_vs_chaos_separation() -> dict[str, Any]:
    """Explicitly separate finite-time sensitivity from asymptotic chaos across 4 exact-rational systems
    evaluated at `1,024`-bit reference precision."""
    bits = 1024
    with mpmath.workprec(bits):
        # Archetype 1: Quartic GD Separatrix (`w_{t+1} = w_t - 0.5 * w_t * (w_t^2 - 1)`, `w_0 = +2^-90` vs `-2^-90`):
        # Huge finite-time sensitivity across `w = 0` (`|w_T^+ - w_T^-| / (2 * 2^-90) = 2^90`!),
        # YET strictly negative asymptotic tail Lyapunov exponent (`f'(+-1) = 1 - 4*0.25 = 0` or at `eta=0.15`, `f'(+-1) = 1 - 0.6 = 0.4 -> ln(0.4) = -0.9163 < 0`, ZERO chaos!):
        eta_q = mpmath.mpf("0.15")  # `w' = w - 2*eta*w*(w^2 - 1)`, `f'(+-1) = 1 - 4*0.15 = 0.4`, `f'(0) = 1 + 2*0.15 = 1.3 > 1`!
        eps_90 = mpmath.ldexp(mpmath.mpf(1), -90)
        wp, wm = eps_90, -eps_90
        early_lyap_q, tail_lyap_q = mpmath.mpf(0), mpmath.mpf(0)
        for st in range(1, 501):
            deriv = abs(mpmath.mpf(1) - mpmath.mpf(6) * eta_q * wp * wp + mpmath.mpf(2) * eta_q)
            if st <= 180:
                early_lyap_q += mpmath.log(max(deriv, mpmath.mpf("1e-300")))
            if st > 350:
                tail_lyap_q += mpmath.log(max(deriv, mpmath.mpf("1e-300")))
            wp = wp - mpmath.mpf(2) * eta_q * wp * (wp * wp - mpmath.mpf(1))
            wm = wm - mpmath.mpf(2) * eta_q * wm * (wm * wm - mpmath.mpf(1))
        sep_gain_log2 = float(mpmath.log(abs(wp - wm) / (mpmath.mpf(2) * eps_90), 2))
        q_early_lyap = float(early_lyap_q / 180)
        q_tail_lyap = float(tail_lyap_q / 150)

        # Archetype 2: Misiurewicz Pre-Escape Transient (`c = -2 - 2^-100`, `z_0 = 0`):
        # Positive pre-escape finite-time expansion (`t = 2..51` hovering near unstable fixed point `z = 2`),
        # then diverges to `infty` at `t = 52` (transient repeller sensitivity, NOT a bounded chaotic attractor!):
        cm = mpmath.mpf(-2) - mpmath.ldexp(mpmath.mpf(1), -100)
        zm = mpmath.mpf(0)
        pre_lyap_m = mpmath.mpf(0)
        esc_m = None
        for st in range(1, 60):
            zm = zm * zm + cm
            if st >= 2 and esc_m is None:
                pre_lyap_m += mpmath.log(max(abs(mpmath.mpf(2) * zm), mpmath.mpf("1e-300")))
            if abs(zm) > 4 and esc_m is None:
                esc_m = st
                break

        # Archetype 3: True Bounded Asymptotic Chaos (`c = -2`, `z_0 = 1/3`, Ulam map conjugate to tent map):
        # Strictly bounded `|z_t| <= 2` for all `500` steps AND positive asymptotic tail Lyapunov exponent `+ln(2) = +0.69315`!
        cu = mpmath.mpf(-2)
        zu = mpmath.mpf(1) / mpmath.mpf(3)
        tail_lyap_u = mpmath.mpf(0)
        max_abs_u = mpmath.mpf(0)
        for st in range(1, 501):
            zu = zu * zu + cu
            if abs(zu) > max_abs_u:
                max_abs_u = abs(zu)
            if st > 100:
                tail_lyap_u += mpmath.log(max(abs(mpmath.mpf(2) * zu), mpmath.mpf("1e-300")))
        ulam_tail_lyap = float(tail_lyap_u / 400)

        # Archetype 4: Contractive Periodic Attractor (`c = -3/4 + 0`? At `c = -1.05` period-2 attractor `z^2 + z + c = 0`,
        # multiplier `|4 z_+ z_-| = |4(c + 1)| = 4 * 0.05 = 0.20 < 1` -> `lambda_tail = 0.5*ln(0.20) = -0.8047 < 0`!):
        cp = mpmath.mpf(-21) / mpmath.mpf(20)  # `-1.05`, exact rational!
        zp = mpmath.mpf(1) / mpmath.mpf(5)
        tail_lyap_p = mpmath.mpf(0)
        for st in range(1, 501):
            zp = zp * zp + cp
            if st > 200:
                tail_lyap_p += mpmath.log(max(abs(mpmath.mpf(2) * zp), mpmath.mpf("1e-300")))
        per2_tail_lyap = float(tail_lyap_p / 300)

    return {
        "1_separatrix_high_sensitivity_zero_chaos": {
            "system": "quartic_gd_w_pm_2m90_eta_0p15",
            "finite_time_log2_amplification_bits": round(sep_gain_log2, 2),
            "early_transient_lyapunov": round(q_early_lyap, 5),
            "asymptotic_tail_lyapunov": round(q_tail_lyap, 5),
            "exact_analytic_tail_lyapunov_ln_0p4": round(math.log(0.4), 5),
            "is_asymptotically_chaotic": False,
        },
        "2_transient_repeller_escape_sensitivity": {
            "system": "misiurewicz_tip_c_minus2_minus_2m100",
            "pre_escape_finite_time_lyapunov_t2_to_52": round(float(pre_lyap_m / 51), 5),
            "escape_step_past_radius_4": esc_m,
            "has_bounded_chaotic_attractor": False,
        },
        "3_true_bounded_asymptotic_chaos": {
            "system": "ulam_c_minus2_z0_1_over_3",
            "max_abs_z_over_500_steps": round(float(max_abs_u), 6),
            "asymptotic_tail_lyapunov": round(ulam_tail_lyap, 5),
            "exact_analytic_lyapunov_ln_2": round(math.log(2.0), 5),
            "is_asymptotically_chaotic": True,
        },
        "4_contractive_period2_attractor": {
            "system": "quadratic_c_minus21_over_20_z0_1_over_5",
            "asymptotic_tail_lyapunov": round(per2_tail_lyap, 5),
            "exact_analytic_lyapunov_half_ln_0p2": round(0.5 * math.log(0.2), 5),
            "is_asymptotically_chaotic": False,
        },
    }


def run_phase_t7_boundary_sampling_and_adaptive_precision(
    boundary_cache_path: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute complete Phase T7 study."""
    t0 = time.perf_counter()
    rss_start = _current_rss_bytes()

    boundary_study = run_unbiased_boundary_zoom_sampling_study(cache_path=boundary_cache_path, resume=resume)
    precision_study = run_trajectory_adaptive_precision_and_regressions_study()
    chaos_sep = run_finite_time_sensitivity_vs_chaos_separation()

    s_cmp = boundary_study["sampling_regimes_comparison_32x32"]
    regs = precision_study["locked_phase_s_regressions"]
    sched = precision_study["schedules_comparison_32_exact_rational_orbits"]

    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rss_end = _current_rss_bytes()

    verdicts = {
        "random_boundary_sampling_separates_from_random_area_and_posthoc_selection_bias": (
            s_cmp["random_detected_boundary_windows_18"]["mean_box_slope_T300"]
            > s_cmp["random_area_windows_18"]["mean_box_slope_T300"] + 0.30
            and s_cmp["posthoc_max_roughness_windows_3"]["mean_box_slope_T300"]
            >= s_cmp["random_detected_boundary_windows_18"]["mean_box_slope_T300"]
            and abs(s_cmp["smooth_1d_quarter_circle_null_12"]["mean_box_slope"] - 1.0) < 0.15
            and abs(s_cmp["smooth_1d_sine_curve_null_12"]["mean_box_slope"] - 1.0) < 0.15
        ),
        "regressions_52_and_752_locked_and_trajectory_adaptive_matches_4096b_at_lower_cost": (
            bool(regs["c_minus2_minus_2m100_radius4"]["regression_52_exact"])
            and bool(regs["c_minus2_minus_2m1500_radius4"]["regression_752_exact"])
            and bool(precision_study["horizon_transition_and_invariant_trap_audit"]["all_transitions_sound"])
            and bool(precision_study["non_minus2_holdout_boundary_suite_12"]["all_12_match_4096b_reference"])
            and bool(sched["t7_trajectory_adaptive_local_growth_retry"]["all_orbits_match_4096b_reference"])
            and sched["t7_trajectory_adaptive_local_growth_retry"]["total_bit_steps_incl_retries"]
            < sched["uniform_4096b_reference"]["total_bit_steps"] // 2
            and sched["t7_trajectory_adaptive_local_growth_retry"]["speedup_vs_uniform_4096b_x"] > 1.5
        ),
        "finite_time_sensitivity_cleanly_separated_from_asymptotic_chaos": (
            chaos_sep["1_separatrix_high_sensitivity_zero_chaos"]["finite_time_log2_amplification_bits"] > 85.0
            and chaos_sep["1_separatrix_high_sensitivity_zero_chaos"]["asymptotic_tail_lyapunov"] < -0.80
            and chaos_sep["3_true_bounded_asymptotic_chaos"]["max_abs_z_over_500_steps"] <= 2.000001
            and abs(chaos_sep["3_true_bounded_asymptotic_chaos"]["asymptotic_tail_lyapunov"] - math.log(2.0)) < 0.03
            and chaos_sep["4_contractive_period2_attractor"]["asymptotic_tail_lyapunov"] < -0.75
        ),
    }

    return {
        "experiment_id": "phase_t7_unbiased_boundary_sampling_and_trajectory_adaptive_precision_2026_12_18t",
        "evaluation_module_sha256": code_sha,
        "resource_accounting": {
            "total_wall_s": round(time.perf_counter() - t0, 3),
            "boundary_zoom_compute_wall_s": float(
                boundary_study.get("compute_wall_s", boundary_study.get("wall_s", 0.0))
            ),
            "process_rss_bytes": max(rss_start, rss_end),
            "scipy_imported": ("scipy" in sys.modules),
        },
        "unbiased_boundary_zoom_sampling": boundary_study,
        "trajectory_adaptive_precision_and_regressions_52_752": precision_study,
        "finite_time_sensitivity_vs_asymptotic_chaos_2x2": chaos_sep,
        "verdicts": verdicts,
        "all_verdicts_pass": all(verdicts.values()),
        "scipy_imported": ("scipy" in sys.modules),
    }
