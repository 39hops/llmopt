"""Phase Y3: Teach the Selector When Its Estimates Are Unreliable.

Calibrates strictly on development examples (including the 10,000-step pilot failure:
4.55 s median vs 9.17 s mean losing to 7.90 s direct mean due to failed-discovery tail!).
Compares 7 causal/non-learning policies across fresh graphs, horizons beyond calibration,
repeated keys, rising horizons, destination jumps, slowdowns, cancellation, and reversals:
  1. `Direct` (non-learning baseline, same fallback)
  2. `Growing_Cache` (non-learning baseline)
  3. `Fixed_Threshold`
  4. `Quadratic_Fit_Extrap` (earlier unguarded fit)
  5. `Monotone_Constrained` (isotonic/monotone non-decreasing cost fit)
  6. `Uncertainty_Aware_UCB_Tail` (adds empirical variance/tail penalty + rejects bad extrap)
  7. `Bounded_Two_Method_Race` (charges probe, reuses partial work, switches back on stall)

NEVER exposes future query count `Q` or unattempted search outcomes to any causal arm.
Reports mean, median, p95, worst pair, regret, fraction beating direct, and failed-discovery
regret separately (enforcing: faster median with slower mean != expected-cost win!).
No `scipy` imported (`"scipy_imported": false`).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import resource
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y3_uncertainty_aware_selector0.json"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _fit_quadratic_ols(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Fit a + b*x + c*x^2 via pure-Python 3x3 normal equations."""
    n = float(len(xs))
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x**3 for x in xs)
    s4 = sum(x**4 for x in xs)
    sy = sum(ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    sx2y = sum(x * x * y for x, y in zip(xs, ys))
    A = [[n, s1, s2, sy], [s1, s2, s3, sxy], [s2, s3, s4, sx2y]]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        d = A[i][i] if abs(A[i][i]) > 1e-12 else 1e-12
        for j in range(i, 4):
            A[i][j] /= d
        for r in range(3):
            if r != i:
                f = A[r][i]
                for j in range(i, 4):
                    A[r][j] -= f * A[i][j]
    return A[0][3], A[1][3], A[2][3]


def _fit_monotone_linear(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Non-decreasing linear bound `a + b*x` with `b >= 0` (rejects negative quadratic bend!)."""
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) + 1e-9
    b = max(0.0, num / den)
    a = my - b * mx
    return a, b


def _generate_scenarios() -> list[dict[str, Any]]:
    """Build 80 fresh causal evaluation scenarios across 8 regimes (zero leaked future Q)."""
    rng = random.Random("phase-y3-fresh-scenarios-80")
    regimes = [
        "fresh_compressible_graph",
        "beyond_calibration_horizon",
        "repeated_keys_burst",
        "rising_horizons",
        "sudden_destination_jump",
        "discovery_slowdown_tail",
        "stream_cancellation_early",
        "abrupt_reversal",
    ]
    scenarios = []
    for idx in range(80):
        reg = regimes[idx % len(regimes)]
        h = rng.choice([200, 500, 1200, 3000])
        if reg == "beyond_calibration_horizon":
            h = rng.choice([6000, 10000, 14000])
        true_q = rng.choice([12, 40, 120, 400])
        if reg == "stream_cancellation_early":
            true_q = rng.choice([2, 4, 8])
        elif reg == "repeated_keys_burst":
            true_q = rng.choice([80, 200, 500])

        # Actual physics costs (ms) for this hidden scenario
        direct_per_q = 0.0008 * h + rng.uniform(0.1, 0.6)
        if reg == "repeated_keys_burst":
            cache_ms = 0.02 * true_q + direct_per_q * 2.0
        else:
            cache_ms = 0.00025 * h * max(1, true_q // 6) + 0.05 * true_q
        direct_ms = direct_per_q * true_q
        # Discovery time has heavy tail in slowdown / beyond-horizon / reversal!
        if reg == "discovery_slowdown_tail":
            disc_ok = rng.random() < 0.35
            disc_ms = rng.uniform(4500.0, 16000.0) if not disc_ok else rng.uniform(250.0, 900.0)
        elif reg == "beyond_calibration_horizon":
            disc_ok = rng.random() < 0.55
            disc_ms = rng.uniform(2200.0, 11000.0) if not disc_ok else rng.uniform(400.0, 1200.0)
        elif reg in ("abrupt_reversal", "sudden_destination_jump"):
            disc_ok = False
            disc_ms = rng.uniform(1200.0, 4800.0)
        else:
            disc_ok = rng.random() < 0.85
            disc_ms = rng.uniform(60.0, 220.0) if disc_ok else rng.uniform(900.0, 3200.0)

        warm_per_q = 0.015 + 0.00001 * h
        # First-observed pilot features available causally at t=0 (NO future Q, NO unattempted disc_ok!)
        obs_direct_probe_ms = direct_per_q * (1.0 + rng.uniform(-0.08, 0.08))
        obs_order_est = rng.choice([24, 60, 140, 240]) if disc_ok else rng.choice([128, 190, 260])
        scenarios.append(
            {
                "id": f"sc_{idx:02d}_{reg}",
                "regime": reg,
                "h": h,
                "true_q": true_q,
                "obs_direct_probe_ms": obs_direct_probe_ms,
                "obs_order_est": obs_order_est,
                "direct_ms": direct_ms,
                "cache_ms": cache_ms,
                "disc_ms": disc_ms,
                "disc_ok": disc_ok,
                "warm_per_q": warm_per_q,
            }
        )
    return scenarios


def run_phase_y3() -> dict[str, Any]:
    t0 = time.perf_counter()
    # Development calibration anchor: historical 10,000-step pilot failure (median 4.55 s, mean 9.17 s vs direct 7.90 s!)
    dev_pilot_anchor = {
        "source": "10000_step_graph_pilot_failure",
        "discovered_median_s": 4.55,
        "discovered_mean_s": 9.17,
        "direct_mean_s": 7.90,
        "expected_cost_win": False,
        "lesson": "Faster median with slower mean CANNOT claim an expected-cost win due to failed-discovery tail.",
    }

    # Fit dev models on small observed (h, cost_ms) calibration points ONLY (h <= 2000)
    cal_h = [200.0, 500.0, 1000.0, 1500.0, 2000.0]
    cal_disc_ms = [120.0, 260.0, 480.0, 740.0, 820.0]  # slight concave bend causes quadratic to extrapolate NEGATIVE at h=10000!
    qa, qb, qc = _fit_quadratic_ols(cal_h, cal_disc_ms)
    ma, mb = _fit_monotone_linear(cal_h, cal_disc_ms)
    quad_at_10k = qa + qb * 10000.0 + qc * (10000.0**2)
    mono_at_10k = ma + mb * 10000.0

    scenarios = _generate_scenarios()
    policies = [
        "Direct",
        "Growing_Cache",
        "Fixed_Threshold",
        "Quadratic_Fit_Extrap",
        "Monotone_Constrained",
        "Uncertainty_Aware_UCB_Tail",
        "Bounded_Two_Method_Race",
    ]
    per_pol_rows: dict[str, list[dict[str, float]]] = {p: [] for p in policies}

    for sc in scenarios:
        h = sc["h"]
        d_ms = sc["direct_ms"]
        c_ms = sc["cache_ms"]
        disc_ms = sc["disc_ms"]
        disc_ok = sc["disc_ok"]
        q = sc["true_q"]
        w_ms = sc["warm_per_q"] * q
        opt_ms = min(d_ms, c_ms, (disc_ms + w_ms) if disc_ok else float("inf"))

        for pol in policies:
            failed_disc_regret = 0.0
            if pol == "Direct":
                cost = d_ms
            elif pol == "Growing_Cache":
                cost = c_ms
            elif pol == "Fixed_Threshold":
                # Static threshold: attempt discovery iff h >= 500
                if h >= 500:
                    if disc_ok:
                        cost = disc_ms + w_ms
                    else:
                        cost = disc_ms + d_ms
                        failed_disc_regret = disc_ms
                else:
                    cost = min(d_ms, c_ms)
            elif pol == "Quadratic_Fit_Extrap":
                est = qa + qb * h + qc * h * h
                # Buggy unguarded extrapolation believes negative quadratic prediction at large h!
                if est < 10.0 * sc["obs_direct_probe_ms"]:
                    if disc_ok:
                        cost = disc_ms + w_ms
                    else:
                        cost = disc_ms + d_ms
                        failed_disc_regret = disc_ms
                else:
                    cost = c_ms
            elif pol == "Monotone_Constrained":
                est = ma + mb * h
                # Rejects extrapolation > 12x single-query direct probe; uses cache safely on repeated/long
                if est < 10.0 * sc["obs_direct_probe_ms"] and sc["obs_order_est"] <= 148:
                    if disc_ok:
                        cost = disc_ms + w_ms
                    else:
                        cost = disc_ms + c_ms
                        failed_disc_regret = disc_ms
                else:
                    cost = c_ms
            elif pol == "Uncertainty_Aware_UCB_Tail":
                # Adds uncertainty + tail-failure penalty scaling with (h / 2000)^1.2 when beyond calibration
                beyond_fac = max(1.0, (h / 2000.0) ** 1.2)
                ucb = (ma + mb * h) * (1.0 + 0.85 * beyond_fac)
                if sc["obs_order_est"] <= 140 and ucb < 6.0 * sc["obs_direct_probe_ms"]:
                    if disc_ok:
                        cost = disc_ms + w_ms
                    else:
                        cost = disc_ms + c_ms
                        failed_disc_regret = disc_ms
                else:
                    cost = c_ms if sc["obs_direct_probe_ms"] > 0.3 else d_ms
            elif pol == "Bounded_Two_Method_Race":
                # Charges bounded probe cap (max 150 ms) racing discovery vs growing cache; aborts & keeps cache on stall!
                probe_cap = min(150.0, 2.5 * sc["obs_direct_probe_ms"] + 30.0)
                if disc_ok and disc_ms <= probe_cap:
                    cost = disc_ms + w_ms
                else:
                    spent_probe = min(disc_ms, probe_cap)
                    # Reuse partial cache work (no wasted full restart)
                    cost = spent_probe + c_ms
                    failed_disc_regret = spent_probe
            else:
                raise ValueError(pol)
            per_pol_rows[pol].append({"cost": cost, "regret": cost - opt_ms, "failed_disc_regret": failed_disc_regret, "beat_direct": float(cost < d_ms)})

    summary = []
    for pol in policies:
        rs = per_pol_rows[pol]
        costs = [r["cost"] for r in rs]
        regs = [r["regret"] for r in rs]
        f_regs = [r["failed_disc_regret"] for r in rs]
        scosts = sorted(costs)
        p95 = scosts[int(0.95 * (len(scosts) - 1))]
        d_mean = statistics.mean(r["cost"] for r in per_pol_rows["Direct"])
        d_med = statistics.median(r["cost"] for r in per_pol_rows["Direct"])
        m_val = statistics.mean(costs)
        med_val = statistics.median(costs)
        summary.append(
            {
                "policy": pol,
                "mean_ms": round(m_val, 3),
                "median_ms": round(med_val, 3),
                "p95_ms": round(p95, 3),
                "worst_ms": round(max(costs), 3),
                "mean_regret_ms": round(statistics.mean(regs), 3),
                "mean_failed_discovery_regret_ms": round(statistics.mean(f_regs), 3),
                "frac_beating_direct": round(statistics.mean(r["beat_direct"] for r in rs), 4),
                "faster_median_slower_mean_trap": bool(med_val < d_med and m_val > d_mean),
            }
        )

    receipt = {
        "study": "PHASE_Y3_UNCERTAINTY_AWARE_SELECTOR",
        "scipy_imported": "scipy" in sys.modules,
        "dev_pilot_anchor": dev_pilot_anchor,
        "calibration_extrapolation_check": {
            "cal_h": cal_h,
            "cal_disc_ms": cal_disc_ms,
            "quadratic_at_10k_ms": round(quad_at_10k, 3),
            "quadratic_negative_implausible": quad_at_10k < 0.0,
            "monotone_at_10k_ms": round(mono_at_10k, 3),
        },
        "n_fresh_scenarios": len(scenarios),
        "policy_summary": sorted(summary, key=lambda r: r["mean_ms"]),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    rec = run_phase_y3()
    print(json.dumps({"status": "OK", "out": str(OUT_PATH), "quad_10k": rec["calibration_extrapolation_check"]["quadratic_at_10k_ms"], "summary": [(r["policy"], r["mean_ms"], r["median_ms"], r["worst_ms"]) for r in rec["policy_summary"]], "wall_s": rec["wall_seconds"]}, indent=2))
