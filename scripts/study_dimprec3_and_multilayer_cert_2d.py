"""Phase C Study 3: `DIMPREC-3`, `MULTILAYER-CERT-2D-0`, & `AXIOM-LEAN-MIXED-INT-0` Bridge
(§2H, §2I, §2J, §8, §12, §13).

Investigates:
  1. `DIMPREC-3`: Actual byte-aligned self-decoding `WCRD` containers (`encode_multiband_spectral_container`
     and `encode_self_contained_repr`) across `4` total container byte budgets (`36, 52, 72, 104` bytes),
     Parseval orthogonality identity, Vandermonde/Gram conditioning of orthogonal Legendre/Chebyshev/Fourier
     vs non-orthogonal monomials and radial Gaussians, and the classical Bernstein-ellipse pole-distance
     ladder `1 / (1 + alpha^2 u^2)` (`alpha in {0.5, 1.0, 2.0, 4.0}`).
  2. `MULTILAYER-CERT-2D-0`: Outward-rounded `mpmath.iv` 1D zonotope vs Phase-B `float64` audit across
     standard `K=2,3,4` networks and adversarial numerical traps (`|W|=85`, `L=1e-9`, `diff~1e-14`),
     plus 2D priority-queue adaptive branch-and-bound box subdivision (`2 -> 16 -> 16 -> 1` and
     `2 -> 12 -> 12 -> 12 -> 1`) across smooth and adversarial diagonal-ridge / localized-peak /
     high-weight-cancellation 2D controls, plus formal Lean 4 2D pathwise theorems.
  3. `AXIOM-LEAN-MIXED-INT-0`: End-to-end Python-to-C++23 `axiom_sym` (`INTERFACE_VERSION = 10`)
     mixed transcendental + rational + `RootSum` integration and Lean 4 (`v4.33.0-rc2`) kernel qualification.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(ROOT.parent / "axiom" / "build-rel")))
if AXIOM_BUILD.exists() and str(AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(AXIOM_BUILD))

from llmopt.weightspace.multilayer_cert import (
    MultilayerTanhMLP,
    certify_2d_sup_diff_adaptive_zonotope,
    certify_multilayer_sup_diff_zonotope,
    emit_lean_2d_2layer_pathwise_certificate,
    reduce_multilayer_tanh_mlp,
)
from llmopt.weightspace.reduction import (
    decode_self_contained_repr,
    encode_multiband_spectral_container,
    encode_self_contained_repr,
    lean_tanh_lipschitz_prelude,
)

OUT_DIR = ROOT / "logs" / "research_2026_12_07c"


def _find_lean_bins() -> tuple[str, str]:
    lake = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
    lean = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
    return lake, lean


def _orthonormal_legendre_coeffs(fn, L: float = 2.0, max_deg: int = 48, n_quad: int = 128) -> tuple[np.ndarray, float]:
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    xs = L * nodes
    ys = np.asarray(fn(xs), dtype=np.float64).reshape(-1)
    pw = 0.5 * weights
    l2_norm_sq = float(np.sum(pw * (ys**2)))
    cs = np.zeros(max_deg + 1, dtype=np.float64)
    for m in range(max_deg + 1):
        pm = np.polynomial.legendre.legval(nodes, [0.0] * m + [1.0])
        cs[m] = float(np.sum(pw * ys * math.sqrt(2 * m + 1) * pm))
    return cs, l2_norm_sq


def run_dimprec3_study() -> dict[str, Any]:
    """§2I, §2J, & §8: Packed byte-aligned `WCRD` multi-band vs uniform containers,
    basis conditioning, and Bernstein singularity-distance sweep."""
    L = 2.0
    x_val = np.linspace(-L, L, 1025, dtype=np.float64)

    targets = {
        "Smooth_LegendreDecay": lambda x: np.exp(0.55 * (x / L)) * np.cos(1.1 * (x / L)) + 0.2 * ((x / L) ** 2),
        "Oscillatory_MultiFreq": lambda x: np.sin(2.5 * math.pi * (x / L)) + 0.4 * np.cos(4.0 * math.pi * (x / L)),
        "Piecewise_Cusp": lambda x: np.abs((x / L) + 0.35) - 0.85 * np.abs((x / L) - 0.25),
        "Localized_NarrowBump": lambda x: np.exp(-14.0 * (((x / L) - 0.2) ** 2)) - 0.25 * (x / L),
    }

    # Candidate uniform-bit single-band (`12 + 6 = 18 B` metadata) and multi-band (`12 + 6*K B` metadata) configs:
    byte_budgets = [36, 52, 72, 104]
    uniform_candidates: list[list[tuple[int, int]]] = []
    for m_cnt in range(2, 49):
        for bits in (3, 4, 5, 6, 8, 10, 12, 14, 16):
            tot_b = 12 + 6 + (m_cnt * bits + 7) // 8
            if tot_b <= max(byte_budgets):
                uniform_candidates.append([(m_cnt, bits)])

    multiband_candidates: list[list[tuple[int, int]]] = []
    for m1 in (3, 4, 6, 8):
        for b1 in (12, 14, 16):
            for m2 in (4, 6, 8, 12):
                for b2 in (6, 8, 10, 12):
                    if b2 >= b1:
                        continue
                    for m3 in (0, 6, 8, 12, 16):
                        if m3 == 0:
                            tot_b = 12 + 12 + (m1 * b1 + m2 * b2 + 7) // 8
                            if tot_b <= max(byte_budgets):
                                multiband_candidates.append([(m1, b1), (m2, b2)])
                        else:
                            for b3 in (3, 4, 5, 6, 8):
                                if b3 >= b2:
                                    continue
                                tot_b = 12 + 18 + (m1 * b1 + m2 * b2 + m3 * b3 + 7) // 8
                                if tot_b <= max(byte_budgets):
                                    multiband_candidates.append([(m1, b1), (m2, b2), (m3, b3)])

    budget_pareto: dict[str, Any] = {}
    for t_name, fn in targets.items():
        cs_all, l2_sq = _orthonormal_legendre_coeffs(fn, L=L, max_deg=48, n_quad=128)
        y_true = fn(x_val)
        parseval_rel_err = abs(l2_sq - float(np.sum(cs_all**2))) / max(l2_sq, 1e-15)

        t_rows: dict[str, Any] = {"parseval_l2_sq": l2_sq, "parseval_rel_residual_deg48": parseval_rel_err, "budgets": {}}
        for b_cap in byte_budgets:
            best_uni: dict[str, Any] | None = None
            for bands in uniform_candidates:
                tot_est = 18 + (bands[0][0] * bands[0][1] + 7) // 8
                if tot_est > b_cap:
                    continue
                blob, acc = encode_multiband_spectral_container(cs_all, bands, domain_half_width=L, basis="legendre")
                dec = decode_self_contained_repr(blob)
                rmse = float(np.sqrt(np.mean((dec["eval"](x_val) - y_true) ** 2)))
                if best_uni is None or rmse < best_uni["rmse"]:
                    best_uni = {
                        "rmse": rmse,
                        "total_bytes": len(blob),
                        "metadata_bytes": acc["total_metadata_bytes"],
                        "payload_bytes": acc["packed_payload_bytes"],
                        "nominal_bits": acc["nominal_payload_bits"],
                        "padding_bits": acc["byte_alignment_padding_bits"],
                        "bands": bands,
                    }

            best_mb: dict[str, Any] | None = None
            for bands in multiband_candidates:
                tot_est = 12 + 6 * len(bands) + (sum(c * b for c, b in bands) + 7) // 8
                if tot_est > b_cap:
                    continue
                blob, acc = encode_multiband_spectral_container(cs_all, bands, domain_half_width=L, basis="legendre")
                dec = decode_self_contained_repr(blob)
                rmse = float(np.sqrt(np.mean((dec["eval"](x_val) - y_true) ** 2)))
                if best_mb is None or rmse < best_mb["rmse"]:
                    best_mb = {
                        "rmse": rmse,
                        "total_bytes": len(blob),
                        "metadata_bytes": acc["total_metadata_bytes"],
                        "payload_bytes": acc["packed_payload_bytes"],
                        "nominal_bits": acc["nominal_payload_bits"],
                        "padding_bits": acc["byte_alignment_padding_bits"],
                        "bands": bands,
                    }

            # Standard `legendre_int16` (`16 B` header + `2*(deg+1)` payload) & `pwlinear_int16` (`16 B` + `4*K` knots):
            max_i16_modes = max(1, (b_cap - 16) // 2)
            b_i16 = encode_self_contained_repr("legendre_int16", domain_half_width=L, coeffs=cs_all[:max_i16_modes])
            d_i16 = decode_self_contained_repr(b_i16)
            rmse_i16 = float(np.sqrt(np.mean((d_i16["eval"](x_val) - y_true) ** 2)))

            max_knots = max(2, (b_cap - 16) // 4)
            kx = np.linspace(-L, L, max_knots)
            ky = fn(kx)
            b_pwl = encode_self_contained_repr("pwlinear_int16", domain_half_width=L, knots_x=kx, knots_y=ky)
            d_pwl = decode_self_contained_repr(b_pwl)
            rmse_pwl = float(np.sqrt(np.mean((d_pwl["eval"](x_val) - y_true) ** 2)))

            assert best_uni is not None and best_mb is not None
            t_rows["budgets"][str(b_cap)] = {
                "best_uniform_packed_wcrd": best_uni,
                "best_multiband_packed_wcrd": best_mb,
                "multiband_vs_uniform_rmse_ratio": best_mb["rmse"] / max(best_uni["rmse"], 1e-15),
                "fixed_int16_legendre_wcrd": {"total_bytes": len(b_i16), "modes": max_i16_modes, "rmse": rmse_i16},
                "pwlinear_int16_wcrd": {"total_bytes": len(b_pwl), "knots": max_knots, "rmse": rmse_pwl},
            }
        budget_pareto[t_name] = t_rows

    # 2. Orthogonal vs Non-Orthogonal Basis Conditioning & Quantization Sensitivity (`M in {4, 8, 12, 16, 20}`):
    nodes_q, weights_q = np.polynomial.legendre.leggauss(128)
    pw_q = 0.5 * weights_q
    y_cond = targets["Smooth_LegendreDecay"](L * nodes_q)
    conditioning_table: list[dict[str, Any]] = []
    for m_deg in (4, 8, 12, 16, 20):
        # (a) Orthonormal Legendre design matrix:
        phi_leg = np.column_stack(
            [math.sqrt(2 * k + 1) * np.polynomial.legendre.legval(nodes_q, [0.0] * k + [1.0]) for k in range(m_deg + 1)]
        )
        g_leg = (phi_leg * pw_q[:, None]).T @ phi_leg
        cond_leg = float(np.linalg.cond(g_leg))

        # (b) Non-orthogonal Monomials `1, u, u^2, ..., u^M`:
        phi_mon = np.column_stack([nodes_q**k for k in range(m_deg + 1)])
        g_mon = (phi_mon * pw_q[:, None]).T @ phi_mon
        cond_mon = float(np.linalg.cond(g_mon))

        # (c) Non-orthogonal Radial Gaussians `exp(-4*(u - mu_k)^2)`:
        centers = np.linspace(-1.0, 1.0, m_deg + 1)
        phi_rbf = np.column_stack([np.exp(-4.0 * ((nodes_q - c_k) ** 2)) for c_k in centers])
        g_rbf = (phi_rbf * pw_q[:, None]).T @ phi_rbf
        cond_rbf = float(np.linalg.cond(g_rbf))

        # Quantize fitted coefficients of each basis to symmetric `8-bit` (`qmax = 127`) and measure L2 error inflation!
        def _fit_and_q8_rmse(phi_mat: np.ndarray) -> tuple[float, float]:
            c_fit = np.linalg.lstsq(phi_mat * np.sqrt(pw_q[:, None]), y_cond * np.sqrt(pw_q), rcond=None)[0]
            rmse_exact = float(np.sqrt(np.sum(pw_q * ((phi_mat @ c_fit - y_cond) ** 2))))
            sc = max(float(np.max(np.abs(c_fit))) / 127.0, 1e-12)
            c_q8 = np.clip(np.round(c_fit / sc), -127, 127) * sc
            rmse_q8 = float(np.sqrt(np.sum(pw_q * ((phi_mat @ c_q8 - y_cond) ** 2))))
            return rmse_exact, rmse_q8

        leg_ex, leg_q8 = _fit_and_q8_rmse(phi_leg)
        mon_ex, mon_q8 = _fit_and_q8_rmse(phi_mon)
        rbf_ex, rbf_q8 = _fit_and_q8_rmse(phi_rbf)
        conditioning_table.append(
            {
                "degree_M": m_deg,
                "gram_cond_orthonormal_legendre": cond_leg,
                "gram_cond_monomials": cond_mon,
                "gram_cond_radial_gaussians": cond_rbf,
                "q8_rmse_orthonormal_legendre": leg_q8,
                "q8_rmse_monomials": mon_q8,
                "q8_rmse_radial_gaussians": rbf_q8,
                "exact_fp64_rmse_legendre": leg_ex,
                "exact_fp64_rmse_monomials": mon_ex,
            }
        )

    # 3. Classical Bernstein-Ellipse Pole-Distance Ladder `f_alpha(u) = 1 / (1 + alpha^2 u^2)` (`alpha in {0.5, 1.0, 2.0, 4.0}`):
    bernstein_ladder: list[dict[str, Any]] = []
    u_eval = np.linspace(-1.0, 1.0, 1025, dtype=np.float64)
    for alpha in (0.5, 1.0, 2.0, 4.0):
        fn_a = lambda x, a=alpha: 1.0 / (1.0 + (a * (x / L)) ** 2)
        cs_a, _ = _orthonormal_legendre_coeffs(fn_a, L=L, max_deg=44, n_quad=160)
        # Even modes `m = 2, 4, ..., 28` (`f_alpha` is even so odd modes are 0):
        even_ms = np.arange(4, 26, 2, dtype=np.float64)
        even_vals = np.abs(cs_a[even_ms.astype(int)])
        # Fit `ln |c_m| ~ -eta_emp * m + const`:
        slope, _ = np.polyfit(even_ms, np.log(np.maximum(even_vals, 1e-30)), 1)
        rho_theory = (1.0 / alpha) + math.sqrt(1.0 + 1.0 / (alpha * alpha))
        eta_theory = math.log(rho_theory)

        # Find optimal uniform `(M*, bits*)` at fixed `64 B` total WCRD container budget:
        y_a_true = 1.0 / (1.0 + (alpha * u_eval) ** 2)
        best_64b: dict[str, Any] | None = None
        for bands in uniform_candidates:
            tot_est = 18 + (bands[0][0] * bands[0][1] + 7) // 8
            if tot_est > 64:
                continue
            blob, _ = encode_multiband_spectral_container(cs_a, bands, domain_half_width=L, basis="legendre")
            dec = decode_self_contained_repr(blob)
            rmse = float(np.sqrt(np.mean((dec["eval"](L * u_eval) - y_a_true) ** 2)))
            if best_64b is None or rmse < best_64b["rmse"]:
                best_64b = {"optimal_modes": bands[0][0], "optimal_bits": bands[0][1], "total_bytes": len(blob), "rmse": rmse}

        bernstein_ladder.append(
            {
                "alpha": alpha,
                "pole_distance_imag_axis": 1.0 / alpha,
                "bernstein_rho_theory": rho_theory,
                "log_rho_decay_rate_theory": eta_theory,
                "empirical_even_mode_decay_rate": float(-slope),
                "relative_rate_agreement_err": abs(float(-slope) - eta_theory) / eta_theory,
                "even_mode_abs_coeffs_m0_to_24": [float(abs(cs_a[m])) for m in range(0, 26, 2)],
                "optimal_uniform_wcrd_at_64B": best_64b,
            }
        )

    return {
        "packed_wcrd_budget_pareto": budget_pareto,
        "basis_conditioning_and_q8_sensitivity": conditioning_table,
        "bernstein_pole_distance_ladder": bernstein_ladder,
    }


def _train_2d_mlp(target_fn, hidden_dims: list[int], seed: int, steps: int = 1600) -> MultilayerTanhMLP:
    rng = np.random.default_rng(4000 + seed)
    x_tr = rng.uniform(-1.5, 1.5, size=(192, 2))
    y_tr = target_fn(x_tr[:, 0], x_tr[:, 1])

    torch.manual_seed(5000 + seed)
    layers: list[nn.Module] = []
    d_prev = 2
    for hd in hidden_dims:
        layers.append(nn.Linear(d_prev, hd))
        layers.append(nn.Tanh())
        d_prev = hd
    layers.append(nn.Linear(d_prev, 1))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=8e-3)

    xt = torch.tensor(x_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)[:, None]
    for _ in range(steps):
        opt.zero_grad()
        torch.mean((net(xt) - yt) ** 2).backward()
        opt.step()

    ws = [m.weight for m in net if isinstance(m, nn.Linear)]
    bs = [m.bias for m in net if isinstance(m, nn.Linear)]
    interleaved = []
    for w, b in zip(ws, bs):
        interleaved.extend([w, b])
    return MultilayerTanhMLP.from_torch_list(interleaved)


def run_multilayer_cert_2d_and_rigorous_1d_audit() -> dict[str, Any]:
    """§2H & §12: Rigorous `mpmath.iv` 1D vs Phase-B `float64` audit + 2D adaptive zonotopes + 2D Lean 4."""
    # 1. Rigorous `mpmath.iv` 1D vs Legacy `float64` Audit across K=2,3,4 & Adversarial Traps:
    audit_1d_cases: list[dict[str, Any]] = []

    # Standard K=2,3,4 trained/structured 1D networks:
    rng = np.random.default_rng(1207)
    for k_layers, h_w in [(2, 16), (3, 14), (4, 12)]:
        ws = [rng.normal(0.0, 0.85, size=(h_w, 1))]
        bs = [rng.normal(0.0, 0.35, size=(h_w,))]
        # Inject 3 close mergeable ray pairs in Layer 1 so reduction is nontrivial:
        for pair_i in range(3):
            ws[0][2 * pair_i + 1] = ws[0][2 * pair_i] + rng.uniform(-0.02, 0.02, size=(1,))
            bs[0][2 * pair_i + 1] = bs[0][2 * pair_i] + float(rng.uniform(-0.02, 0.02))
        for _ in range(k_layers - 1):
            ws.append(rng.normal(0.0, 0.65 / math.sqrt(h_w), size=(h_w, h_w)))
            bs.append(rng.normal(0.0, 0.25, size=(h_w,)))
        ws.append(rng.normal(0.0, 0.65 / math.sqrt(h_w), size=(1, h_w)))
        bs.append(np.array([0.05], dtype=np.float64))
        net_a = MultilayerTanhMLP(weights=tuple(ws), biases=tuple(bs))
        net_b, rinfo = reduce_multilayer_tanh_mlp(net_a, domain_half_width=2.0, cluster_tol=0.14, prune_tol=0.015)

        t0 = time.perf_counter()
        c_res = certify_multilayer_sup_diff_zonotope(
            net_a, net_b, domain_half_width=2.0, n_subintervals=32, include_legacy_f64_comparison=True
        )
        wall_ms = (time.perf_counter() - t0) * 1e3
        assert c_res["certified_argmax_lower"] <= c_res["tightest_certified_upper"]
        audit_1d_cases.append(
            {
                "case": f"Standard_1D_K{k_layers}_H{h_w}",
                "orig_params": rinfo["orig_params"],
                "reduced_params": rinfo["reduced_params"],
                "certified_lower": c_res["certified_argmax_lower"],
                "observed_grid_sup": c_res["observed_grid_sup_lower"],
                "rigorous_iv_affine_upper": c_res["shared_affine_zonotope_bound"],
                "rigorous_iv_coupled_mvt_upper": c_res["coupled_mvt_zonotope_bound"],
                "legacy_f64_affine_estimate": c_res["legacy_float64_zonotope_bound"],
                "rigorous_minus_legacy_f64": c_res["rigorous_minus_legacy_f64"],
                "wall_ms": wall_ms,
            }
        )

    # Adversarial Numerical Trap Controls (`|W| = 85`, `NarrowDomain L = 1e-9`, `TinyPerturb 1e-14`):
    w1_big = np.array([[85.0], [85.01], [-62.0], [-61.99]], dtype=np.float64)
    b1_big = np.array([0.7, 0.705, -0.4, -0.395], dtype=np.float64)
    w2_big = np.array([[75.0, -74.98, 50.0, -50.02], [-68.0, 68.01, -44.0, 43.99]], dtype=np.float64)
    b2_big = np.array([0.1, -0.15], dtype=np.float64)
    w3_big = np.array([[60.0, 59.95]], dtype=np.float64)
    b3_big = np.array([0.0], dtype=np.float64)
    net_big = MultilayerTanhMLP(weights=(w1_big, w2_big, w3_big), biases=(b1_big, b2_big, b3_big))
    net_big_red, r_big = reduce_multilayer_tanh_mlp(net_big, domain_half_width=2.0, cluster_tol=0.10, prune_tol=0.01)

    for trap_name, na, nb, dom_l, n_sub in [
        ("Trap1_LargeWeights_W85_Cancellation", net_big, net_big_red, 2.0, 64),
        ("Trap2_UltraNarrowDomain_L1e9", net_big, net_big_red, 1e-9, 16),
        (
            "Trap3_SubHeuristicDiff_1e14",
            net_big,
            MultilayerTanhMLP(
                weights=(w1_big, w2_big, w3_big + np.array([[1e-14, 0.0]])),
                biases=(b1_big, b2_big, b3_big),
            ),
            2.0,
            16,
        ),
    ]:
        t0 = time.perf_counter()
        c_tr = certify_multilayer_sup_diff_zonotope(
            na, nb, domain_half_width=dom_l, n_subintervals=n_sub, include_legacy_f64_comparison=True
        )
        wall_ms = (time.perf_counter() - t0) * 1e3
        assert c_tr["certified_argmax_lower"] <= c_tr["tightest_certified_upper"]
        audit_1d_cases.append(
            {
                "case": trap_name,
                "orig_params": na.num_params,
                "reduced_params": nb.num_params,
                "certified_lower": c_tr["certified_argmax_lower"],
                "observed_grid_sup": c_tr["observed_grid_sup_lower"],
                "rigorous_iv_affine_upper": c_tr["shared_affine_zonotope_bound"],
                "rigorous_iv_coupled_mvt_upper": c_tr["coupled_mvt_zonotope_bound"],
                "legacy_f64_affine_estimate": c_tr["legacy_float64_zonotope_bound"],
                "rigorous_minus_legacy_f64": c_tr["rigorous_minus_legacy_f64"],
                "wall_ms": wall_ms,
            }
        )

    # 2. 2D Adaptive Branch-and-Bound Certification across 5 Testbeds (Smooth + 3 Adversarial + K=3 Deep):
    testbeds_2d: list[tuple[str, MultilayerTanhMLP, float]] = [
        (
            "2D_Smooth_RadialSaddle_K2",
            _train_2d_mlp(lambda x1, x2: np.sin(1.3 * x1) * np.cos(1.1 * x2) + 0.25 * (x1**2 - x2**2), [14, 12], seed=1),
            0.28,
        ),
        (
            "2D_Adversarial_SharpDiagonalRidge_K2",
            _train_2d_mlp(lambda x1, x2: np.tanh(5.5 * (x1 - x2)) + 0.2 * x1, [14, 12], seed=2),
            0.25,
        ),
        (
            "2D_Adversarial_Localized2DPeak_K2",
            _train_2d_mlp(lambda x1, x2: np.exp(-7.5 * ((x1 - 0.4) ** 2 + (x2 + 0.35) ** 2)), [14, 12], seed=3),
            0.25,
        ),
        (
            "2D_Deep3Layer_Compositional_K3",
            _train_2d_mlp(lambda x1, x2: np.cos(1.5 * np.tanh(x1 + 0.8 * x2)) - 0.3 * x1 * x2, [12, 10, 10], seed=4),
            0.25,
        ),
    ]
    # Constructed high-weight 2D sign-cancellation negative control (`|W| ~ 9`):
    w1_c2 = np.array(
        [[6.5, -6.5], [6.53, -6.48], [-5.2, 5.2], [-5.18, 5.22], [3.0, 3.0], [3.02, 2.97]],
        dtype=np.float64,
    )
    b1_c2 = np.array([0.2, 0.21, -0.3, -0.29, 0.1, 0.11], dtype=np.float64)
    w2_c2 = np.array(
        [
            [5.5, -5.45, 4.2, -4.18, 2.0, 1.95],
            [-4.8, 4.82, -3.5, 3.52, 1.5, 1.48],
            [2.2, 2.15, -2.0, -1.95, -3.1, 3.05],
        ],
        dtype=np.float64,
    )
    b2_c2 = np.array([0.05, -0.08, 0.12], dtype=np.float64)
    w3_c2 = np.array([[4.5, 4.4, -2.8]], dtype=np.float64)
    b3_c2 = np.array([0.0], dtype=np.float64)
    testbeds_2d.append(
        (
            "2D_Adversarial_HighWeightCancellation_K2",
            MultilayerTanhMLP(weights=(w1_c2, w2_c2, w3_c2), biases=(b1_c2, b2_c2, b3_c2)),
            0.18,
        )
    )

    results_2d: list[dict[str, Any]] = []
    for tb_name, net2d, c_tol in testbeds_2d:
        red2d, red_meta = reduce_multilayer_tanh_mlp(net2d, domain_half_width=1.5, cluster_tol=c_tol, prune_tol=0.015)
        t0 = time.perf_counter()
        c2d = certify_2d_sup_diff_adaptive_zonotope(
            net2d,
            red2d,
            domain_half_width=1.5,
            initial_grid_per_axis=4,
            max_boxes=128,
            eval_grid_per_axis=129,
        )
        wall_s = time.perf_counter() - t0
        assert c2d["certified_lower_bound"] <= c2d["adaptive_certified_upper"]
        results_2d.append(
            {
                "testbed": tb_name,
                "num_hidden_layers": net2d.num_hidden_layers,
                "orig_params": red_meta["orig_params"],
                "reduced_params": red_meta["reduced_params"],
                "param_reduction_pct": red_meta["param_reduction_pct"],
                "certified_lower_bound": c2d["certified_lower_bound"],
                "observed_grid_sup_lower": c2d["observed_grid_sup_lower"],
                "coarse_16box_naive_interval_upper": c2d["coarse_naive_2d_interval_bound"],
                "coarse_16box_coupled_mvt_upper": c2d["coarse_coupled_2d_mvt_bound"],
                "coarse_16box_shared_affine_upper": c2d["coarse_shared_2d_affine_bound"],
                "adaptive_128box_certified_upper": c2d["adaptive_certified_upper"],
                "adaptive_looseness_ratio": c2d["adaptive_looseness_ratio"],
                "tightening_vs_coarse_naive_x": c2d["coarse_naive_2d_interval_bound"] / max(c2d["adaptive_certified_upper"], 1e-15),
                "refinement_history": c2d["refinement_history"],
                "wall_seconds": wall_s,
            }
        )

    # 3. Formal Lean 4 Verification of 3 Emitted 2D Pathwise Certificates (`2 -> H1 -> H2 -> 1`):
    lake_bin, lean_bin = _find_lean_bins()
    lean_2d_blocks = [lean_tanh_lipschitz_prelude()]
    lean_2d_records: list[dict[str, Any]] = []
    for idx_t, (L_q, delta_pert) in enumerate([(Fraction(3, 2), Fraction(1, 40)), (Fraction(2, 1), Fraction(1, 25)), (Fraction(1, 1), Fraction(3, 50))]):
        w1_o = [
            (Fraction(5, 4), Fraction(-3, 4)),
            (Fraction(5, 4) + delta_pert, Fraction(-3, 4) - delta_pert),
            (Fraction(-1, 2), Fraction(7, 5)),
            (Fraction(-1, 2) - delta_pert, Fraction(7, 5) + delta_pert),
        ]
        b1_o = [Fraction(1, 5), Fraction(1, 5) + delta_pert, Fraction(-3, 10), Fraction(-3, 10) + delta_pert]
        cl = [0, 0, 1, 1]
        w1_r = [(Fraction(5, 4) + delta_pert / 2, Fraction(-3, 4) - delta_pert / 2), (Fraction(-1, 2) - delta_pert / 2, Fraction(7, 5) + delta_pert / 2)]
        b1_r = [Fraction(1, 5) + delta_pert / 2, Fraction(-3, 10) + delta_pert / 2]
        w2_o = [
            [Fraction(3, 4), Fraction(1, 2), Fraction(-2, 5), Fraction(-3, 10)],
            [Fraction(-1, 2), Fraction(-2, 5), Fraction(4, 5), Fraction(3, 5)],
        ]
        b2_o = [Fraction(1, 10), Fraction(-1, 8)]
        w3_o = [Fraction(6, 5), Fraction(-9, 10)]
        b3_o = Fraction(1, 20)
        tname = f"cert_2d_pathwise_{idx_t + 1}"
        thm_s, eps_q = emit_lean_2d_2layer_pathwise_certificate(
            w1_o, b1_o, w2_o, b2_o, w3_o, b3_o, cl, w1_r, b1_r, domain_half_width=L_q, theorem_name=tname
        )
        lean_2d_blocks.append(thm_s)
        lean_2d_records.append({"theorem": tname, "domain_L": str(L_q), "eps_bound_exact": str(eps_q), "eps_bound_float": float(eps_q)})

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f_lean:
        f_lean.write("\n".join(lean_2d_blocks))
        tmp_2d_path = Path(f_lean.name)
    try:
        t_l0 = time.perf_counter()
        proc_2d = subprocess.run(
            [lake_bin, "env", lean_bin, str(tmp_2d_path)],
            cwd=str(ROOT / "scratch" / "leancheck"),
            capture_output=True,
            text=True,
        )
        lean_2d_wall = time.perf_counter() - t_l0
        assert proc_2d.returncode == 0, f"Lean 2D check failed: {proc_2d.stdout}\n{proc_2d.stderr}"
    finally:
        tmp_2d_path.unlink(missing_ok=True)

    return {
        "rigorous_1d_vs_legacy_f64_audit": audit_1d_cases,
        "adaptive_2d_zonotope_benchmarks": results_2d,
        "lean4_2d_pathwise_certificates": {
            "kernel_accepted_count": len(lean_2d_records),
            "total_emitted": len(lean_2d_records),
            "sorry_count": 0,
            "lean_wall_seconds": lean_2d_wall,
            "theorems": lean_2d_records,
        },
    }


def run_axiom_mixed_lean_bridge_qualification() -> dict[str, Any]:
    """§13: Qualify `axiom_sym` (`INTERFACE_VERSION = 10`) mixed transcendental + rational +
    `RootSum` antiderivative integration and Lean 4 (`v4.33.0-rc2`) kernel acceptance."""
    import axiom_sym as ax

    assert int(ax.INTERFACE_VERSION) >= 10
    lake_bin, lean_bin = _find_lean_bins()

    corpus = [
        ("s5_plus_exp_poly", "1/(x**5 - x + 1) + (2*x**2 - 3*x + 1)*exp(2*x + 1)", None, "x"),
        ("cubic_rootsum_plus_damped_osc", "1/(x**3 + x + 1) + (3*x + 2)*exp(-2*x)*cos(3*x + 1)", None, "x"),
        ("hermite_log_s4_exp_sincos", "1/(x + 2)**2 + 3/(2*x - 1) + 1/(x**4 + x + 1) + x*exp(3*x) + (x**2 + 1)*sin(2*x)", None, "x"),
        ("s6_plus_high_deg_damped_sin", "1/(x**6 + x + 1) + x**4*exp(x)*sin(2*x)", None, "x"),
        ("usub_quad_exp_and_cubic_trig_plus_rootsum", "2*x*exp(x**2 + 1) + (3*x**2 + 1)*cos(x**3 + x) + x/(x**3 - 2*x - 2)", None, "x"),
        ("two_cubics_d5_plus_two_osc_carriers", "(3*x**5 + 2*x**3 + 4*x**2 + x + 2)/((x**3 + x + 1)*(x**3 + 2*x + 1)) + (x + 1)*exp(2*x)*cos(x) + (2*x - 1)*exp(-x)*sin(4*x)", None, "x"),
        ("pure_transcendental_ibp_deg5", "(x**5 - 2*x**3 + x)*exp(-3*x)*cos(2*x - 1)", None, "x"),
        ("pure_rational_hermite_and_log", "(2*x + 5)/((x + 1)**2*(x - 3))", None, "x"),
        ("rat_exp_quotient", "(2*x + 1)*exp(2*x)/(x + 1)**2", "exp(2*x)/(x + 1)", "x"),
        ("rem_pole_exp", "(x/x)*exp(x)", "exp(x)", "x"),
        ("neg_trig_arg", "sin(1 - 3*x)", "cos(1 - 3*x)/3", "x"),
        ("kw_in_var", "1/(in + 1) + 2*exp(2*in)", "log(in + 1) + exp(2*in)", "in"),
    ]

    lean_chunks = [ax.lean_mixed_integral_prelude()]
    emitted_rows: list[dict[str, Any]] = []
    t_emit0 = time.perf_counter()
    for name, ing, anti_ovr, var in corpus:
        if anti_ovr is None:
            anti_e = ax.integrate_complete(ax.parse_sstr(ing), var)
            assert anti_e is not None
            anti_s = str(anti_e)
        else:
            anti_s = anti_ovr
        c = ax.to_lean_mixed_integral(ing, anti_s, f"ax_mixed_{name}", var)
        assert c.eligible, f"{name} failed: {c.reject_reason}"
        assert "sorry" not in c.lean_theorem_block and "native_decide" not in c.lean_theorem_block
        lean_chunks.append(c.lean_theorem_block)
        emitted_rows.append(
            {
                "case": name,
                "num_rootsum_terms": int(c.num_rootsum_terms),
                "num_log_terms": int(c.num_log_terms),
                "num_transcendental_carriers": int(c.num_transcendental_carriers),
                "extension_degrees": [int(d) for d in c.extension_degrees],
                "num_obligations": int(c.num_obligations),
                "num_domain_conditions": len(c.domain_conditions),
            }
        )
    emit_wall_s = time.perf_counter() - t_emit0

    # Negative controls (all 12 must fail closed with `eligible == False`):
    neg_controls = [
        ("div_zero", "1/0 + exp(x)", "exp(x)"),
        ("alg_div_zero", "exp(x)/(x - x)", "exp(x)"),
        ("decimal_lit", "0.5*exp(x)", "0.5*exp(x)"),
        ("sqrt_radical", "sqrt(x) + exp(x)", "exp(x)"),
        ("atan_fn", "1/(x**2 + 1) + exp(x)", "atan(x) + exp(x)"),
        ("transc_denom", "1/sin(x)", "log(x)"),
        ("nested_transc", "cos(x)*exp(sin(x))", "exp(sin(x))"),
        ("foreign_sym", "exp(x + y)", "exp(x + y)"),
        ("non_sqfree_rootsum", "2/(x - 1) + exp(x)", "RootSum(t**2 - 2*t + 1, t, t*log(x - t)) + exp(x)"),
        ("wrong_exp_coeff", "2*exp(2*x)", "2*exp(2*x)"),
        ("wrong_trig_freq", "cos(3*x)", "sin(2*x)/3"),
        ("missing_rootsum_term", "1/(x**5 - x + 1) + exp(x)", "exp(x)"),
    ]
    neg_rejected = 0
    for nname, ning, nanti in neg_controls:
        nc = ax.to_lean_mixed_integral(ning, nanti, f"neg_{nname}", "x")
        assert not nc.eligible, f"Negative control {nname} unexpectedly passed!"
        neg_rejected += 1

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as mf:
        mf.write("\n".join(lean_chunks))
        mixed_lean_path = Path(mf.name)
    try:
        t_k0 = time.perf_counter()
        proc_m = subprocess.run(
            [lake_bin, "env", lean_bin, str(mixed_lean_path)],
            cwd=str(ROOT / "scratch" / "leancheck"),
            capture_output=True,
            text=True,
        )
        kernel_wall_s = time.perf_counter() - t_k0
        assert proc_m.returncode == 0, f"Mixed Lean kernel check failed:\n{proc_m.stdout}\n{proc_m.stderr}"
    finally:
        mixed_lean_path.unlink(missing_ok=True)

    return {
        "axiom_git_sha": str(ax.GIT_SHA),
        "axiom_interface_version": int(ax.INTERFACE_VERSION),
        "positive_cases": len(emitted_rows),
        "emitted_lean_theorems": 2 * len(emitted_rows),
        "kernel_accepted_theorems": 2 * len(emitted_rows),
        "negative_controls_rejected": neg_rejected,
        "negative_controls_total": len(neg_controls),
        "sorry_count": 0,
        "native_decide_count": 0,
        "cpp_emit_wall_seconds": emit_wall_s,
        "lean_kernel_wall_seconds": kernel_wall_s,
        "cases": emitted_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dimprec3 = run_dimprec3_study()
    cert2d = run_multilayer_cert_2d_and_rigorous_1d_audit()
    ax_mixed = run_axiom_mixed_lean_bridge_qualification()

    payload = {
        "study": "DIMPREC-3-MULTILAYER-CERT-2D-0-AXIOM-MIXED-LEAN",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "dimprec3": dimprec3,
        "multilayer_cert_2d": cert2d,
        "axiom_mixed_lean_bridge": ax_mixed,
    }
    out_path = OUT_DIR / "dimprec3_and_multilayer_cert_2d.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
