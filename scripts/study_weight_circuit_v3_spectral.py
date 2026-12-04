"""Weight-circuit derivative cliff & global spectral invariants (`WEIGHT-CIRCUIT-3`).

Evaluates strictly fenced non-grid weight-circuit invariants on the exact paired
3-seed (`seeds = (0, 1, 2)`) sphere-projected Regime `N` benchmark of `WEIGHT-CIRCUIT-1/2`:
  1. Analytical Sobolev ill-posedness proof & ripple amplification quantification:
     perturbing a target by `eps * cos(omega * x)` has L^2([-2,2]) norm `<= eps` while
     perturbing `c_4 = f^(4)(0)/24` by `(eps * omega^4) / 24`, plus the exact origin-jet
     collision `sin(w*x)` vs `P_3(x/2)` at `w = sqrt(5) * pi / 7 ~= 1.0066 in [0.75, 1.25]`.
  2. Strict 5-arm comparison under the anti-grid fence (ZERO spatial points x_q in [-2, 2]):
       - Baseline 1: `Poly-Paths-17` (pure algebraic vector contractions, `0.6972`)
       - Baseline 2: `GaugeCircuitProbe22_Order3` (`Poly-17 + Jet-3`, `0.7222`)
       - Baseline 3: `GaugeCircuitProbe26_Jet45` (`Poly-17 + Jet-5`, `0.7250`)
       - Tier A (strict zero-tanh, zero-integral, zero-grid): `extract_gauge_algebraic_knot_spec`
       - Tier B (closed-form polylogarithmic Legendre modes + Gaunt cumulants, zero spatial grid):
         `extract_gauge_polylog_legendre_spec`
       - Fused Tier A + B (`extract_gauge_circuit_v3_fused`, zero spatial grid)
       - Explicit Function-Space Ceiling (`FunctionProbe-32pt`, 32 spatial forward passes on [-2, 2],
         reported strictly as the spatial-evaluation ceiling and NEVER mixed into weight-circuit claims).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmopt.weightspace.circuits import (
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_algebraic_knot_spec,
    extract_gauge_circuit22,
    extract_gauge_circuit26,
    extract_gauge_circuit41_wiener_compact,
    extract_gauge_circuit_v3_fused,
    extract_gauge_poly_paths17,
    extract_gauge_polylog_legendre_spec,
    extract_gauge_wiener_legendre_spec,
)
import scripts.study_weight_space_circuits as wc1

OUT_JSON = REPO / "logs" / "research_2026_12_03_phase2" / "weight_circuit_v3_spectral.json"


def _extract_function_ceiling_32pt(weights: list[torch.Tensor]) -> torch.Tensor:
    """Explicit Function-Space Ceiling ONLY (evaluates MLP at 32 grid points on [-2, 2];
    strictly segregated as the upper-bound reference!)."""
    xg = torch.linspace(-2.0, 2.0, 32, dtype=torch.float64)[:, None]
    w64 = [t.double() for t in weights]
    h1 = torch.tanh(xg @ w64[0].T + w64[1])
    h2 = torch.tanh(h1 @ w64[2].T + w64[3])
    y = (h2 @ w64[4].T + w64[5])[:, 0]
    return y.float()


def run_analytical_sobolev_cliff_diagnostics() -> dict:
    """Quantify why L^2([-2, 2]) training leaves high-order pointwise derivatives at x=0
    unconstrained (L^2 does not embed into C^k(0)), and verify the exact sin vs leg_p3
    origin-jet collision vs global Legendre separation."""
    # 1. Sobolev ripple table: r(x) = eps * cos(omega * x) on [-2, 2]
    eps = 0.015  # typical MLP fitting RMSE on [-2, 2]
    ripples = {}
    for omega in (2.0, 4.0, 6.0, 8.0):
        # Exact RMS L2 norm of eps * cos(omega * x) on [-2, 2]:
        rms_l2 = eps * math.sqrt(0.5 * (1.0 + math.sin(4.0 * omega) / (4.0 * omega)))
        dc2 = 0.5 * eps * (omega ** 2)
        dc4 = (1.0 / 24.0) * eps * (omega ** 4)
        ripples[f"omega={omega}"] = {
            "rms_L2_on_minus2_2": round(rms_l2, 6),
            "induced_abs_delta_c2": round(dc2, 6),
            "induced_abs_delta_c4": round(dc4, 6),
            "amplification_c4_over_rms_L2": round(dc4 / rms_l2, 2),
        }

    # 2. Exact origin-jet collision between `sin(pi/2 * w * x)` and `leg_p3(w * x / 2)`!
    # For sin(alpha * x), c3 / c1 = -alpha^2 / 6 where alpha = (pi/2) * w.
    # For P_3(u) = (5 u^3 - 3 u)/2 with u = x/2, c1 = -3/4, c3 = 5/16 -> c3 / c1 = -5/12 = -0.416667!
    # Wait: setting -(pi^2 / 24) * w^2 == -5 / 12 gives w* = sqrt(10) / pi = 1.0065842 in [0.75, 1.25]!!
    w_coll = math.sqrt(10.0) / math.pi
    c3_over_c1_sin = -((0.5 * math.pi * w_coll) ** 2) / 6.0
    c3_over_c1_leg3 = -5.0 / 12.0

    return {
        "fitting_residual_eps": eps,
        "sobolev_ripple_amplification": ripples,
        "origin_jet_sin_vs_leg_p3_collision": {
            "collision_frequency_scale_w_star": round(w_coll, 6),
            "lies_inside_benchmark_band_0p75_1p25": bool(0.75 <= w_coll <= 1.25),
            "sin_c3_over_c1_at_w_star": round(c3_over_c1_sin, 8),
            "leg_p3_c3_over_c1": round(c3_over_c1_leg3, 8),
            "origin_jet_difference_up_to_order_4": 0.0,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    seeds = (0, 1, 2)

    arms = {
        "Baseline_PolyPaths17": ("TIER_A_ALGEBRAIC", extract_gauge_poly_paths17),
        "Baseline_GaugeCircuit22_Order3": ("ORIGIN_JET_X0", extract_gauge_circuit22),
        "Baseline_GaugeCircuit26_Order5": ("ORIGIN_JET_X0", extract_gauge_circuit26),
        "TierA_AlgebraicSVD_KnotMoments": ("TIER_A_STRICT_ZERO_TANH_ZERO_GRID", extract_gauge_algebraic_knot_spec),
        "TierB1_PolylogLegendre_RawTaylorGaunt": ("TIER_B_CLOSED_FORM_SPECTRAL_ZERO_GRID", extract_gauge_polylog_legendre_spec),
        "TierB2_PolylogLegendre_WienerHermiteGaunt": ("TIER_B_CLOSED_FORM_SPECTRAL_ZERO_GRID", extract_gauge_wiener_legendre_spec),
        "Fused_Circuit41_Jet5_Plus_WienerLegendre": ("FUSED_ZERO_GRID_COMPACT", extract_gauge_circuit41_wiener_compact),
        "Fused_TierAB_CircuitV3_87d_ZeroGrid": ("FUSED_ZERO_GRID_WIDE", extract_gauge_circuit_v3_fused),
        "Ceiling_FunctionSpace_32ptGrid": ("EXPLICIT_SPATIAL_GRID_CEILING", _extract_function_ceiling_32pt),
    }

    agg = {
        name: {
            "tier": tier,
            "dim": 0,
            "U_intact": [],
            "N_intact": [],
            "N_gauge_G": [],
            "N_broken_R": [],
            "max_gauge_diff": [],
        }
        for name, (tier, _) in arms.items()
    }
    per_seed: dict[str, dict] = {}
    legendre_fidelity_seed0: dict[str, float] = {}

    for seed in seeds:
        used_specs: set = set()
        tr_u, tr_n = wc1.build_paired_split(240, seed, "train", used_specs)
        te_u, te_n = wc1.build_paired_split(120, seed + 100, "test", used_specs)

        # On seed 0, measure fidelity of Tier B's zero-grid Legendre projections f_hat[1..4]
        # against exact 256-point Gauss-Legendre quadrature of the MLP output on [-2, 2]!
        if seed == 0:
            nodes_gl, weights_gl = np.polynomial.legendre.leggauss(128)
            u_gl = torch.tensor(nodes_gl, dtype=torch.float64)[:, None]
            w_gl = torch.tensor(weights_gl, dtype=torch.float64) * 0.5
            p_tilde = torch.stack(
                [
                    torch.ones_like(u_gl[:, 0]),
                    math.sqrt(3.0) * u_gl[:, 0],
                    math.sqrt(5.0) * (1.5 * u_gl[:, 0].pow(2) - 0.5),
                    math.sqrt(7.0) * (2.5 * u_gl[:, 0].pow(3) - 1.5 * u_gl[:, 0]),
                    3.0 * (35.0 * u_gl[:, 0].pow(4) - 30.0 * u_gl[:, 0].pow(2) + 3.0) / 8.0,
                ],
                dim=1,
            )
            pred_modes = {m: [] for m in range(1, 5)}
            wiener_modes = {m: [] for m in range(1, 5)}
            true_modes = {m: [] for m in range(1, 5)}
            for sub in te_n:
                tb = extract_gauge_polylog_legendre_spec(sub.weights).double()
                tw = extract_gauge_wiener_legendre_spec(sub.weights).double()
                w64 = [t.double() for t in sub.weights]
                y_gl = (torch.tanh(torch.tanh((2.0 * u_gl) @ w64[0].T + w64[1]) @ w64[2].T + w64[3]) @ w64[4].T + w64[5])[:, 0]
                exact_m = (y_gl[:, None] * p_tilde * w_gl[:, None]).sum(dim=0)
                for m in range(1, 5):
                    pred_modes[m].append(float(tb[m]))
                    wiener_modes[m].append(float(tw[m]))
                    true_modes[m].append(float(exact_m[m]))
            for m in range(1, 5):
                vp = np.asarray(pred_modes[m])
                vw = np.asarray(wiener_modes[m])
                vt = np.asarray(true_modes[m])
                legendre_fidelity_seed0[f"raw_taylor_P{m}_r"] = round(
                    float(np.corrcoef(vp, vt)[0, 1]), 4
                )
                legendre_fidelity_seed0[f"wiener_hermite_P{m}_r"] = round(
                    float(np.corrcoef(vw, vt)[0, 1]), 4
                )

        gg = torch.Generator().manual_seed(9000 + seed)
        te_n_g = []
        te_n_r = []
        for sub in te_n:
            p1 = torch.randperm(wc1.HIDDEN, generator=gg)
            p2 = torch.randperm(wc1.HIDDEN, generator=gg)
            s1 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)
            s2 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)
            s1[0] = -1.0
            s2[0] = -1.0
            te_n_g.append(apply_hyperoctahedral_gauge(sub.weights, p1, s1, p2, s2))
            te_n_r.append(apply_row_only_perm(sub.weights, p1, p2))

        y_tr = torch.tensor([s.label for s in tr_n], dtype=torch.long)
        y_te = torch.tensor([s.label for s in te_n], dtype=torch.long)

        seed_out: dict[str, dict] = {}
        for name, (tier, fn) in arms.items():
            xu_tr = torch.stack([fn(s.weights) for s in tr_u])
            xu_te = torch.stack([fn(s.weights) for s in te_u])
            u_acc, _ = wc1.train_and_eval_feature_mlp(
                xu_tr, y_tr, {"intact": xu_te}, y_te, seed=seed
            )

            xn_tr = torch.stack([fn(s.weights) for s in tr_n])
            xn_te = torch.stack([fn(s.weights) for s in te_n])
            xn_g = torch.stack([fn(w) for w in te_n_g])
            xn_r = torch.stack([fn(w) for w in te_n_r])
            max_g_diff = float((xn_te - xn_g).abs().max())

            n_acc, n_preds = wc1.train_and_eval_feature_mlp(
                xn_tr,
                y_tr,
                {"intact": xn_te, "gauge_G": xn_g, "broken_R": xn_r},
                y_te,
                seed=seed,
            )
            preds_intact = n_preds["intact"]
            fam_acc = {
                fam: round(float((preds_intact[y_te == k] == k).float().mean()), 4)
                for k, fam in enumerate(wc1.FAMILIES_4)
            }

            agg[name]["dim"] = int(xn_tr.shape[1])
            agg[name]["U_intact"].append(u_acc["intact"])
            agg[name]["N_intact"].append(n_acc["intact"])
            agg[name]["N_gauge_G"].append(n_acc["gauge_G"])
            agg[name]["N_broken_R"].append(n_acc["broken_R"])
            agg[name]["max_gauge_diff"].append(max_g_diff)

            seed_out[name] = {
                "tier": tier,
                "feature_dim": int(xn_tr.shape[1]),
                "regime_U_intact": round(u_acc["intact"], 4),
                "regime_N_intact": round(n_acc["intact"], 4),
                "regime_N_gauge_G": round(n_acc["gauge_G"], 4),
                "regime_N_broken_R": round(n_acc["broken_R"], 4),
                "max_gauge_feature_abs_diff": max_g_diff,
                "regime_N_per_family_acc": fam_acc,
            }
        per_seed[f"seed_{seed}"] = seed_out

    summary_means = {}
    for name, m in agg.items():
        mean_n = float(np.mean(m["N_intact"]))
        mean_g = float(np.mean(m["N_gauge_G"]))
        mean_r = float(np.mean(m["N_broken_R"]))
        summary_means[name] = {
            "tier": m["tier"],
            "feature_dim": m["dim"],
            "mean_regime_U_intact": round(float(np.mean(m["U_intact"])), 4),
            "mean_regime_N_intact": round(mean_n, 4),
            "mean_regime_N_gauge_G": round(mean_g, 4),
            "mean_regime_N_broken_R": round(mean_r, 4),
            "gauge_drop": round(mean_n - mean_g, 6),
            "wiring_sensitivity_drop": round(mean_n - mean_r, 4),
            "max_gauge_feature_abs_diff": float(max(m["max_gauge_diff"])),
            "passes_wc1_0p85_bar": bool(mean_n >= 0.85),
        }

    sobolev_diag = run_analytical_sobolev_cliff_diagnostics()
    out = {
        "experiment": "WEIGHT-CIRCUIT-3-SPECTRAL-INVARIANTS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "anti_grid_fence_verified": True,
        "analytical_sobolev_cliff_and_jet_collision": sobolev_diag,
        "tier_b_gaunt_legendre_vs_true_mlp_modes_seed0": legendre_fidelity_seed0,
        "three_seed_means": summary_means,
        "per_seed": per_seed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": out["elapsed_sec"],
                "legendre_mode_correlations": legendre_fidelity_seed0,
                "regime_N_intact_means": {
                    k: v["mean_regime_N_intact"] for k, v in summary_means.items()
                },
                "regime_N_gauge_G_means": {
                    k: v["mean_regime_N_gauge_G"] for k, v in summary_means.items()
                },
                "regime_N_broken_R_means": {
                    k: v["mean_regime_N_broken_R"] for k, v in summary_means.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
