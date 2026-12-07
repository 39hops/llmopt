"""Phase C Study 1: `FCC-REG-0` & `FUNCTIONAL-MDL-2` (§2A–2D, §3, §4).

Investigates:
  1. `FCC-REG-0`: Unregularized Adam vs L2 weight decay vs L1-path penalty vs
     group-ray sparsity/merging vs direct small-network births `H in {2, 4, 8, 16, 32}`
     across `n = 4` seeds and `3` tasks (`T1` cubic polynomial, `T2` periodic trig,
     `T3` compositional `cos(pi*tanh(1.2*x))`).
  2. `FUNCTIONAL-MDL-2`: Executable, bit-exact `WMDL` two-part containers
     (`framing + WCRD_model + svarint_zlib_residuals` relative to DECODED `g_tilde`)
     vs analytical Gaussian proxy across `6` task families (`T1..T5` + `T6`
     multiscale complexity-increasing target), with strict `satisfied: bool`
     tolerance selection and disjoint selection vs validation grids (incl. endpoints).
  3. Modular addition `(a + b) mod 17` commutativity deconfounding: separating
     commutative-mirror leakage (`emb(a) + emb(b)`) from true out-of-orbit unordered
     coset `{a, b}` generalization under both ordered random splits and strict
     disjoint symmetric-coset splits (`0%` mirror leakage).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.reduction import (
    TanhMLP1D,
    decode_self_contained_repr,
    decode_twopart_mdl_dataset_container,
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
    reduce_tanh_mlp_epsilon_certified,
)


OUT_DIR = ROOT / "logs" / "research_2026_12_07c"


class OneLayerTanhNet(nn.Module):
    def __init__(self, hidden: int = 32, init_scale: float = 0.35) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.fc1.weight.mul_(init_scale)
            self.fc1.bias.mul_(init_scale)
            self.fc2.weight.mul_(init_scale)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def _eval_target(task_id: str, x: np.ndarray, rng_noise: np.random.Generator | None = None) -> np.ndarray:
    u = x / 2.0
    if task_id == "T1_Deg3Polynomial":
        return 0.5 * (5.0 * (u**3) - 3.0 * u) - 0.4 * u + 0.2
    if task_id == "T2_PeriodicTrig":
        return np.sin(0.5 * math.pi * x) + 0.35 * np.cos(math.pi * x)
    if task_id == "T3_Compositional_cos_tanh":
        return np.cos(math.pi * np.tanh(1.2 * x))
    if task_id == "T4_LocalizedSpike":
        return np.exp(-9.0 * ((x - 0.5) ** 2)) - 0.3 * x
    if task_id == "T5_RandomLabelMemorization":
        assert rng_noise is not None
        return rng_noise.normal(0.0, 0.75, size=x.shape)
    if task_id == "T6_Multiscale_ComplexityIncreasing":
        return 0.80 * np.sin(0.5 * math.pi * x) + 0.32 * np.sin(1.5 * math.pi * x) + 0.16 * np.cos(3.0 * math.pi * x)
    raise ValueError(f"Unknown task_id: {task_id}")


def _extract_orthonormal_legendre_coeffs(
    fn, domain_half_width: float = 2.0, max_deg: int = 48, n_quad: int = 96
) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    xs = domain_half_width * nodes
    ys = np.asarray(fn(xs), dtype=np.float64).reshape(-1)
    prob_w = 0.5 * weights
    coeffs = np.zeros(max_deg + 1, dtype=np.float64)
    for m in range(max_deg + 1):
        pm = np.polynomial.legendre.legval(nodes, [0.0] * m + [1.0])
        coeffs[m] = float(np.sum(prob_w * ys * math.sqrt(2 * m + 1) * pm))
    return coeffs


def _spectral_min_bytes_strict_tol(
    net_eval_fn,
    x_sel: np.ndarray,
    x_val: np.ndarray,
    *,
    domain_half_width: float = 2.0,
    tol_l2: float = 0.03,
) -> dict[str, Any]:
    """Select minimum-byte `legendre_int16` WCRD container meeting `D_L2 <= tol_l2` on
    `x_sel` with explicit `satisfied: bool` status (NEVER silently capping unsatisfied
    approximations at degree 32!), and evaluate actual achieved L2 and Linf errors on
    the disjoint validation grid `x_val` (which includes endpoints `+-L`).
    """
    coeffs_all = _extract_orthonormal_legendre_coeffs(net_eval_fn, domain_half_width, max_deg=48, n_quad=96)
    y_sel = np.asarray(net_eval_fn(x_sel), dtype=np.float64)
    y_val = np.asarray(net_eval_fn(x_val), dtype=np.float64)

    cand_degrees = (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48)
    last_record: dict[str, Any] = {}
    for deg in cand_degrees:
        blob = encode_self_contained_repr(
            "legendre_int16",
            domain_half_width=domain_half_width,
            coeffs=coeffs_all[: deg + 1],
        )
        dec = decode_self_contained_repr(blob)
        pred_sel = dec["eval"](x_sel)
        sel_l2 = float(np.sqrt(np.mean((pred_sel - y_sel) ** 2)))
        pred_val = dec["eval"](x_val)
        val_l2 = float(np.sqrt(np.mean((pred_val - y_val) ** 2)))
        val_linf = float(np.max(np.abs(pred_val - y_val)))
        last_record = {
            "satisfied": sel_l2 <= tol_l2,
            "selected_degree": int(deg),
            "wcrd_bytes": len(blob),
            "selection_l2": sel_l2,
            "validation_l2": val_l2,
            "validation_linf": val_linf,
        }
        if sel_l2 <= tol_l2:
            return last_record

    last_record["satisfied"] = False
    return last_record


def _torch_net_to_rational_tanh1d(model: OneLayerTanhNet, denom_cap: int = 2000) -> TanhMLP1D:
    with torch.no_grad():
        w1 = [Fraction(float(v)).limit_denominator(denom_cap) for v in model.fc1.weight.detach().cpu().view(-1)]
        b1 = [Fraction(float(v)).limit_denominator(denom_cap) for v in model.fc1.bias.detach().cpu().view(-1)]
        w2 = [Fraction(float(v)).limit_denominator(denom_cap) for v in model.fc2.weight.detach().cpu().view(-1)]
        b2 = Fraction(float(model.fc2.bias.detach().cpu().view(-1)[0])).limit_denominator(denom_cap)
    return TanhMLP1D(w1=tuple(w1), b1=tuple(b1), w2=tuple(w2), b2=b2)


def _best_executable_twopart_wmdl(
    model: OneLayerTanhNet,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    domain_half_width: float = 2.0,
    delta_y: float = 1e-3,
) -> dict[str, Any]:
    """Construct the minimum-byte executable two-part `WMDL` container over candidate
    decoded `WCRD` representations of `model` (null zero-predictor, orthonormal Legendre
    degrees `0..32`, and certified epsilon-reduced `tanh1d_fp16`), verifying bit-exact
    round-trip reconstruction of `round(y_tr / delta_y_f32)`!
    """
    with torch.no_grad():
        net_fn = lambda arr: model(torch.tensor(arr, dtype=torch.float32)[:, None]).detach().squeeze(-1).numpy().astype(np.float64)

    coeffs_all = _extract_orthonormal_legendre_coeffs(net_fn, domain_half_width, max_deg=32, n_quad=96)
    candidates: list[tuple[str, bytes]] = [("null_zero_model", b"")]
    for deg in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        b_leg = encode_self_contained_repr("legendre_int16", domain_half_width=domain_half_width, coeffs=coeffs_all[: deg + 1])
        candidates.append((f"legendre_deg{deg}", b_leg))

    rat_net = _torch_net_to_rational_tanh1d(model)
    eps_cert = reduce_tanh_mlp_epsilon_certified(
        rat_net,
        domain_L=Fraction(int(domain_half_width)),
        ray_tol=Fraction(3, 20),
        prune_tol=Fraction(1, 50),
    )
    b_tanh = encode_self_contained_repr("tanh1d_fp16", domain_half_width=domain_half_width, tanh_net=eps_cert.reduced)
    candidates.append((f"tanh1d_fp16_H{eps_cert.reduced.hidden_dim}", b_tanh))

    best_blob = b""
    best_stats: dict[str, Any] = {}
    best_name = ""
    null_bytes = 0
    for cname, m_blob in candidates:
        c_blob, st = encode_twopart_mdl_dataset_container(x_tr, y_tr, m_blob, delta_y=delta_y)
        if cname == "null_zero_model":
            null_bytes = st["total_twopart_bytes"]
        if not best_stats or st["total_twopart_bytes"] < best_stats["total_twopart_bytes"]:
            best_blob = c_blob
            best_stats = st
            best_name = cname

    # Verify bit-exact round-trip decode on the selected WMDL container:
    dec = decode_twopart_mdl_dataset_container(best_blob, x_tr)
    expected_qy = np.round(y_tr / dec["delta_y_fp32"]).astype(np.int64)
    assert np.array_equal(dec["q_y"], expected_qy), "WMDL integer target mismatch!"

    # Also compute analytical Phase-B proxy for transparent comparison (`§2A`):
    train_mse = float(np.mean((net_fn(x_tr) - y_tr) ** 2))
    leg3_or_tol = _spectral_min_bytes_strict_tol(
        net_fn,
        np.linspace(-domain_half_width, domain_half_width, 257),
        np.linspace(-domain_half_width, domain_half_width, 513),
        domain_half_width=domain_half_width,
        tol_l2=0.03,
    )
    n_pts = len(y_tr)
    eff_var = max(train_mse, 1e-8)
    raw_diff_term = 0.5 * n_pts * math.log2(2.0 * math.pi * math.e * eff_var)
    analytical_proxy_bits = 8.0 * leg3_or_tol["wcrd_bytes"] + 16.0 + max(0.0, raw_diff_term)

    return {
        "best_hypothesis_kind": best_name,
        "total_twopart_bytes": best_stats["total_twopart_bytes"],
        "total_twopart_bits": best_stats["total_twopart_bits"],
        "framing_metadata_bytes": best_stats["framing_metadata_bytes"],
        "model_wcrd_bytes": best_stats["model_wcrd_bytes"],
        "residual_bytes": best_stats["residual_bytes"],
        "null_data_only_bytes": null_bytes,
        "compression_gain_vs_null_bytes": null_bytes - best_stats["total_twopart_bytes"],
        "eps_reduced_units": int(eps_cert.reduced.hidden_dim),
        "tanh1d_fp16_wcrd_bytes": len(b_tanh),
        "analytical_proxy_bits": analytical_proxy_bits,
        "analytical_raw_unclipped_diff_bits": raw_diff_term,
    }


def run_fcc_reg0_study() -> dict[str, Any]:
    """§3 `FCC-REG-0`: Regularization arms + direct small-network births across `n = 4` seeds."""
    tasks = ["T1_Deg3Polynomial", "T2_PeriodicTrig", "T3_Compositional_cos_tanh"]
    seeds = [0, 1, 2, 3]
    L = 2.0
    x_tr = np.linspace(-L, L, 128, dtype=np.float64)
    # Disjoint validation grid including endpoints + irrational/off-grid interior points:
    rng_val = np.random.default_rng(20261207)
    x_te = np.sort(np.concatenate([[-L, L], rng_val.uniform(-L, L, size=254)]))

    reg_arms = [
        ("Unreg_Adam_H32", 32, 0.0, 0.0, 0.0),
        ("L2_WeightDecay_H32", 32, 2e-2, 0.0, 0.0),
        ("L1_PathPenalty_H32", 32, 0.0, 3.5e-3, 0.0),
        ("GroupRay_Sparsity_H32", 32, 0.0, 2.0e-3, 4.0e-3),
        ("DirectSmallBirth_H2", 2, 0.0, 0.0, 0.0),
        ("DirectSmallBirth_H4", 4, 0.0, 0.0, 0.0),
        ("DirectSmallBirth_H8", 8, 0.0, 0.0, 0.0),
        ("DirectSmallBirth_H16", 16, 0.0, 0.0, 0.0),
    ]

    results: dict[str, Any] = {}
    x_tr_t = torch.tensor(x_tr, dtype=torch.float32)[:, None]
    x_te_t = torch.tensor(x_te, dtype=torch.float32)[:, None]

    for task_id in tasks:
        y_tr = _eval_target(task_id, x_tr)
        y_te = _eval_target(task_id, x_te)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32)[:, None]
        task_out: dict[str, Any] = {}

        for arm_name, h_dim, wd, lam_path, lam_group in reg_arms:
            per_seed: list[dict[str, Any]] = []
            for sd in seeds:
                torch.manual_seed(1000 + 37 * sd)
                model = OneLayerTanhNet(hidden=h_dim, init_scale=0.45)
                opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=wd)

                for _ in range(2200):
                    opt.zero_grad()
                    pred = model(x_tr_t)
                    mse = torch.mean((pred - y_tr_t) ** 2)
                    loss = mse
                    w1 = model.fc1.weight.view(-1)
                    b1 = model.fc1.bias.view(-1)
                    w2 = model.fc2.weight.view(-1)
                    if lam_path > 0.0:
                        path_norm = torch.sum(torch.abs(w2) * (torch.abs(w1) * L + torch.abs(b1) + 0.25))
                        loss = loss + lam_path * path_norm
                    if lam_group > 0.0:
                        grp = torch.sum(torch.sqrt(w2 * w2 + 0.08 * (w1 * w1 + b1 * b1) + 1e-8))
                        loss = loss + lam_group * grp
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    tr_mse = float(torch.mean((model(x_tr_t) - y_tr_t) ** 2).item())
                    te_pred = model(x_te_t).squeeze(-1).numpy().astype(np.float64)
                    te_mse = float(np.mean((te_pred - y_te) ** 2))
                    w_l2 = float(
                        math.sqrt(sum(float(torch.sum(p.detach() ** 2).item()) for p in model.parameters()))
                    )
                    w2_np = model.fc2.weight.detach().cpu().view(-1).numpy()
                    w1_np = model.fc1.weight.detach().cpu().view(-1).numpy()
                    b1_np = model.fc1.bias.detach().cpu().view(-1).numpy()
                    unit_contrib = np.abs(w2_np) * np.tanh(np.abs(w1_np) * L + np.abs(b1_np))
                    active_pre = int(np.sum(unit_contrib > 0.02))

                mdl_info = _best_executable_twopart_wmdl(model, x_tr, y_tr, domain_half_width=L, delta_y=1e-3)
                net_fn = lambda arr: model(torch.tensor(arr, dtype=torch.float32)[:, None]).detach().squeeze(-1).numpy().astype(np.float64)
                spec_info = _spectral_min_bytes_strict_tol(
                    net_fn,
                    np.linspace(-L, L, 257),
                    x_te,
                    domain_half_width=L,
                    tol_l2=0.03,
                )

                per_seed.append(
                    {
                        "seed": sd,
                        "birth_hidden": h_dim,
                        "birth_params": 3 * h_dim + 1,
                        "train_mse": tr_mse,
                        "heldout_mse": te_mse,
                        "weight_l2_norm": w_l2,
                        "active_units_gt_0p02": active_pre,
                        "eps_reduced_units": mdl_info["eps_reduced_units"],
                        "reduced_tanh_wcrd_bytes": mdl_info["tanh1d_fp16_wcrd_bytes"],
                        "spectral_wcrd_bytes_at_0p03": spec_info["wcrd_bytes"],
                        "spectral_tol_satisfied": spec_info["satisfied"],
                        "twopart_wmdl_bytes": mdl_info["total_twopart_bytes"],
                        "exec_flops_reduced_tanh": 4 * mdl_info["eps_reduced_units"],
                    }
                )

            def _avg(k: str) -> float:
                return float(np.mean([r[k] for r in per_seed]))

            def _std(k: str) -> float:
                return float(np.std([r[k] for r in per_seed]))

            task_out[arm_name] = {
                "birth_hidden": h_dim,
                "birth_params": 3 * h_dim + 1,
                "train_mse_mean": _avg("train_mse"),
                "heldout_mse_mean": _avg("heldout_mse"),
                "heldout_mse_std": _std("heldout_mse"),
                "weight_l2_norm_mean": _avg("weight_l2_norm"),
                "active_units_gt_0p02_mean": _avg("active_units_gt_0p02"),
                "eps_reduced_units_mean": _avg("eps_reduced_units"),
                "reduced_tanh_wcrd_bytes_mean": _avg("reduced_tanh_wcrd_bytes"),
                "spectral_wcrd_bytes_mean": _avg("spectral_wcrd_bytes_at_0p03"),
                "spectral_tol_satisfied_rate": _avg("spectral_tol_satisfied"),
                "twopart_wmdl_bytes_mean": _avg("twopart_wmdl_bytes"),
                "exec_flops_reduced_tanh_mean": _avg("exec_flops_reduced_tanh"),
                "per_seed": per_seed,
            }
        results[task_id] = task_out
    return results


def run_functional_mdl2_trajectories() -> dict[str, Any]:
    """§2A–2C & §4 `FUNCTIONAL-MDL-2`: Executable `WMDL` two-part trajectories across 6 task families."""
    tasks = [
        "T1_Deg3Polynomial",
        "T2_PeriodicTrig",
        "T3_Compositional_cos_tanh",
        "T4_LocalizedSpike",
        "T5_RandomLabelMemorization",
        "T6_Multiscale_ComplexityIncreasing",
    ]
    checkpoints = [0, 25, 75, 200, 600, 1500, 3000]
    seeds = [0, 1, 2]
    L = 2.0

    x_tr = np.linspace(-L, L, 128, dtype=np.float64)
    # Selection grid vs disjoint validation grid (including exact endpoints +-L and localized spike neighborhood):
    x_sel = np.linspace(-L + 0.007, L - 0.007, 256, dtype=np.float64)
    x_val = np.unique(
        np.concatenate(
            [
                np.array([-L, L], dtype=np.float64),
                np.linspace(-L, L, 513, dtype=np.float64),
                np.linspace(0.35, 0.65, 65, dtype=np.float64),
            ]
        )
    )
    x_tr_t = torch.tensor(x_tr, dtype=torch.float32)[:, None]
    x_val_t = torch.tensor(x_val, dtype=torch.float32)[:, None]

    out_trajs: dict[str, Any] = {}
    for task_id in tasks:
        step_buckets: dict[int, list[dict[str, Any]]] = {st: [] for st in checkpoints}
        for sd in seeds:
            rng_noise = np.random.default_rng(9000 + sd)
            y_tr = _eval_target(task_id, x_tr, rng_noise=rng_noise)
            y_val = (
                np.zeros_like(x_val)
                if task_id == "T5_RandomLabelMemorization"
                else _eval_target(task_id, x_val)
            )
            if task_id == "T5_RandomLabelMemorization":
                y_val = np.random.default_rng(9500 + sd).normal(0.0, 0.75, size=x_val.shape)
            y_tr_t = torch.tensor(y_tr, dtype=torch.float32)[:, None]

            torch.manual_seed(500 + 19 * sd)
            model = OneLayerTanhNet(hidden=32, init_scale=0.35)
            opt = torch.optim.Adam(model.parameters(), lr=8e-3)

            max_step = checkpoints[-1]
            for step in range(max_step + 1):
                if step in step_buckets:
                    with torch.no_grad():
                        tr_mse = float(torch.mean((model(x_tr_t) - y_tr_t) ** 2).item())
                        val_pred = model(x_val_t).squeeze(-1).numpy().astype(np.float64)
                        val_mse = float(np.mean((val_pred - y_val) ** 2))
                        raw_bytes = sum(p.numel() * 4 for p in model.parameters())
                        raw_concat = b"".join(
                            p.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
                            for p in model.parameters()
                        )
                        zlib_w_bytes = len(zlib.compress(raw_concat, level=9))

                    net_fn = lambda arr: model(torch.tensor(arr, dtype=torch.float32)[:, None]).detach().squeeze(-1).numpy().astype(np.float64)
                    spec = _spectral_min_bytes_strict_tol(net_fn, x_sel, x_val, domain_half_width=L, tol_l2=0.03)
                    wmdl = _best_executable_twopart_wmdl(model, x_tr, y_tr, domain_half_width=L, delta_y=1e-3)

                    step_buckets[step].append(
                        {
                            "seed": sd,
                            "train_mse": tr_mse,
                            "heldout_mse": val_mse,
                            "raw_fp32_weight_bytes": raw_bytes,
                            "lossless_zlib_fp32_weight_bytes": zlib_w_bytes,
                            "spectral_tol_satisfied": spec["satisfied"],
                            "spectral_degree": spec["selected_degree"],
                            "spectral_wcrd_bytes": spec["wcrd_bytes"],
                            "spectral_selection_l2": spec["selection_l2"],
                            "spectral_validation_l2": spec["validation_l2"],
                            "spectral_validation_linf": spec["validation_linf"],
                            "executable_wmdl_bytes": wmdl["total_twopart_bytes"],
                            "executable_wmdl_bits": wmdl["total_twopart_bits"],
                            "wmdl_model_bytes": wmdl["model_wcrd_bytes"],
                            "wmdl_residual_bytes": wmdl["residual_bytes"],
                            "wmdl_framing_bytes": wmdl["framing_metadata_bytes"],
                            "wmdl_null_bytes": wmdl["null_data_only_bytes"],
                            "wmdl_best_kind": wmdl["best_hypothesis_kind"],
                            "analytical_proxy_bits": wmdl["analytical_proxy_bits"],
                            "eps_reduced_units": wmdl["eps_reduced_units"],
                        }
                    )
                if step < max_step:
                    opt.zero_grad()
                    loss = torch.mean((model(x_tr_t) - y_tr_t) ** 2)
                    loss.backward()
                    opt.step()

        traj_summary: list[dict[str, Any]] = []
        for st in checkpoints:
            rows = step_buckets[st]
            sat_rows = [r for r in rows if r["spectral_tol_satisfied"]]
            traj_summary.append(
                {
                    "step": st,
                    "train_mse_mean": float(np.mean([r["train_mse"] for r in rows])),
                    "heldout_mse_mean": float(np.mean([r["heldout_mse"] for r in rows])),
                    "lossless_zlib_fp32_weight_bytes_mean": float(
                        np.mean([r["lossless_zlib_fp32_weight_bytes"] for r in rows])
                    ),
                    "spectral_tol_satisfied_count": len(sat_rows),
                    "spectral_tol_total_seeds": len(rows),
                    "spectral_wcrd_bytes_if_satisfied_mean": (
                        float(np.mean([r["spectral_wcrd_bytes"] for r in sat_rows])) if sat_rows else None
                    ),
                    "spectral_degree_if_satisfied_mean": (
                        float(np.mean([r["spectral_degree"] for r in sat_rows])) if sat_rows else None
                    ),
                    "spectral_validation_l2_mean": float(np.mean([r["spectral_validation_l2"] for r in rows])),
                    "spectral_validation_linf_mean": float(np.mean([r["spectral_validation_linf"] for r in rows])),
                    "executable_wmdl_bytes_mean": float(np.mean([r["executable_wmdl_bytes"] for r in rows])),
                    "executable_wmdl_bits_mean": float(np.mean([r["executable_wmdl_bits"] for r in rows])),
                    "wmdl_model_bytes_mean": float(np.mean([r["wmdl_model_bytes"] for r in rows])),
                    "wmdl_residual_bytes_mean": float(np.mean([r["wmdl_residual_bytes"] for r in rows])),
                    "wmdl_null_bytes_mean": float(np.mean([r["wmdl_null_bytes"] for r in rows])),
                    "analytical_proxy_bits_mean": float(np.mean([r["analytical_proxy_bits"] for r in rows])),
                    "eps_reduced_units_mean": float(np.mean([r["eps_reduced_units"] for r in rows])),
                }
            )
        out_trajs[task_id] = traj_summary

    # Time-bounded representation trade-off microbenchmark on converged T3 compositional net:
    torch.manual_seed(777)
    bench_net = OneLayerTanhNet(hidden=32, init_scale=0.35)
    opt_b = torch.optim.Adam(bench_net.parameters(), lr=8e-3)
    y_t3 = torch.tensor(_eval_target("T3_Compositional_cos_tanh", x_tr), dtype=torch.float32)[:, None]
    for _ in range(2500):
        opt_b.zero_grad()
        torch.mean((bench_net(x_tr_t) - y_t3) ** 2).backward()
        opt_b.step()
    net_b_fn = lambda arr: bench_net(torch.tensor(arr, dtype=torch.float32)[:, None]).detach().squeeze(-1).numpy().astype(np.float64)
    c_b = _extract_orthonormal_legendre_coeffs(net_b_fn, L, max_deg=24, n_quad=96)
    rat_b = _torch_net_to_rational_tanh1d(bench_net)
    eps_b = reduce_tanh_mlp_epsilon_certified(rat_b, domain_L=Fraction(2), ray_tol=Fraction(3, 20), prune_tol=Fraction(1, 50))

    x_1k = np.linspace(-L, L, 1000, dtype=np.float64)
    y_1k_ref = net_b_fn(x_1k)
    time_bounded_table: list[dict[str, Any]] = []
    for label, enc_fn in [
        ("Raw_Tanh1D_FP16_H32", lambda: encode_self_contained_repr("tanh1d_fp16", domain_half_width=L, tanh_net=rat_b)),
        ("EpsReduced_Tanh1D_FP16", lambda: encode_self_contained_repr("tanh1d_fp16", domain_half_width=L, tanh_net=eps_b.reduced)),
        ("Legendre_Int16_Deg12", lambda: encode_self_contained_repr("legendre_int16", domain_half_width=L, coeffs=c_b[:13])),
        ("Legendre_Int16_Deg16", lambda: encode_self_contained_repr("legendre_int16", domain_half_width=L, coeffs=c_b[:17])),
    ]:
        t0 = time.perf_counter()
        blob = enc_fn()
        enc_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        dec = decode_self_contained_repr(blob)
        dec_ms = (time.perf_counter() - t1) * 1e3
        # Warmup + 20-iter eval timing:
        _ = dec["eval"](x_1k)
        t2 = time.perf_counter()
        for _ in range(20):
            y_hat = dec["eval"](x_1k)
        eval_us = ((time.perf_counter() - t2) / 20.0) * 1e6
        rmse = float(np.sqrt(np.mean((y_hat - y_1k_ref) ** 2)))
        time_bounded_table.append(
            {
                "representation": label,
                "wcrd_bytes": len(blob),
                "encode_ms": enc_ms,
                "decode_ms": dec_ms,
                "eval_us_per_1k_pts": eval_us,
                "rmse_vs_network": rmse,
            }
        )

    return {"trajectories": out_trajs, "time_bounded_tradeoffs": time_bounded_table}


def run_mod17_commutativity_deconfounded() -> dict[str, Any]:
    """§2D: Deconfound `(a + b) mod 17` commutative mirror leakage from true out-of-orbit
    generalization across (1) ordered random split (`145` train / `144` held-out) and
    (2) strict disjoint unordered-coset `{a, b}` split (`0%` mirror leakage)."""
    p = 17
    pairs = np.array([(a, b) for a in range(p) for b in range(p)], dtype=np.int64)
    labels = np.array([(a + b) % p for a, b in pairs], dtype=np.int64)

    # All 153 unordered cosets `{min(a,b), max(a,b)}`:
    unordered_cosets: list[tuple[int, int]] = [(a, b) for a in range(p) for b in range(a, p)]
    assert len(unordered_cosets) == p * (p + 1) // 2 == 153

    class ModAddSymmetricMLP(nn.Module):
        def __init__(self, d_emb: int = 32, d_hid: int = 128) -> None:
            super().__init__()
            self.emb = nn.Embedding(p, d_emb)
            self.fc1 = nn.Linear(d_emb, d_hid, bias=False)
            self.fc2 = nn.Linear(d_hid, p, bias=False)
            with torch.no_grad():
                self.emb.weight.mul_(1.5)
                self.fc1.weight.mul_(1.5)
                self.fc2.weight.mul_(1.5)

        def forward(self, ab: torch.Tensor) -> torch.Tensor:
            h = self.emb(ab[:, 0]) + self.emb(ab[:, 1])
            z = self.fc1(h)
            return self.fc2(torch.relu(z))

    steps_track = [0, 60, 200, 600, 1500, 3500, 7500]
    protocols: dict[str, Any] = {}

    for proto_name in (
        "OrderedRandomSplit_145tr_144te",
        "StrictUnorderedCosetSplit_ZeroMirrorLeakage",
        "StrictUnorderedCosetSplit_Matched75PctCosets",
    ):
        step_rows: dict[int, list[dict[str, Any]]] = {s: [] for s in steps_track}
        for sd in (0, 1, 2):
            rng = np.random.default_rng(300 + sd)
            if proto_name == "OrderedRandomSplit_145tr_144te":
                perm = rng.permutation(len(pairs))
                tr_idx = perm[:145]
                te_idx = perm[145:]
            elif proto_name == "StrictUnorderedCosetSplit_ZeroMirrorLeakage":
                # Partition unordered cosets `{a, b}` cleanly at 145 ordered train pairs (`~50.3%` of 153 cosets):
                c_perm = rng.permutation(len(unordered_cosets))
                tr_list: list[int] = []
                te_list: list[int] = []
                pair_to_idx = {(int(pairs[i, 0]), int(pairs[i, 1])): i for i in range(len(pairs))}
                for ci in c_perm:
                    a, b = unordered_cosets[int(ci)]
                    idxs = [pair_to_idx[(a, b)]] if a == b else [pair_to_idx[(a, b)], pair_to_idx[(b, a)]]
                    if len(tr_list) + len(idxs) <= 145:
                        tr_list.extend(idxs)
                    else:
                        te_list.extend(idxs)
                tr_idx = np.array(tr_list, dtype=np.int64)
                te_idx = np.array(te_list, dtype=np.int64)
            else:
                # Partition unordered cosets `{a, b}` cleanly at 115/153 (`75.2%`) unordered cosets, STILL 0% mirror leakage!
                c_perm = rng.permutation(len(unordered_cosets))
                tr_list = []
                te_list = []
                pair_to_idx = {(int(pairs[i, 0]), int(pairs[i, 1])): i for i in range(len(pairs))}
                for rank_i, ci in enumerate(c_perm):
                    a, b = unordered_cosets[int(ci)]
                    idxs = [pair_to_idx[(a, b)]] if a == b else [pair_to_idx[(a, b)], pair_to_idx[(b, a)]]
                    if rank_i < 115:
                        tr_list.extend(idxs)
                    else:
                        te_list.extend(idxs)
                tr_idx = np.array(tr_list, dtype=np.int64)
                te_idx = np.array(te_list, dtype=np.int64)

            tr_set = {(int(pairs[i, 0]), int(pairs[i, 1])) for i in tr_idx}
            mirror_mask = np.array(
                [(int(pairs[i, 1]), int(pairs[i, 0])) in tr_set for i in te_idx],
                dtype=bool,
            )
            unseen_coset_mask = ~mirror_mask

            torch.manual_seed(400 + sd)
            net = ModAddSymmetricMLP()
            opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=2.5)
            loss_fn = nn.CrossEntropyLoss()

            x_tr_t = torch.tensor(pairs[tr_idx], dtype=torch.long)
            y_tr_t = torch.tensor(labels[tr_idx], dtype=torch.long)
            x_te_t = torch.tensor(pairs[te_idx], dtype=torch.long)
            y_te_np = labels[te_idx]

            for st in range(steps_track[-1] + 1):
                if st in step_rows:
                    with torch.no_grad():
                        tr_acc = float((net(x_tr_t).argmax(dim=-1) == y_tr_t).float().mean().item())
                        te_preds = net(x_te_t).argmax(dim=-1).numpy()
                        te_correct = (te_preds == y_te_np).astype(np.float64)
                        te_acc_all = float(np.mean(te_correct))
                        acc_mirror = float(np.mean(te_correct[mirror_mask])) if np.any(mirror_mask) else None
                        acc_unseen = float(np.mean(te_correct[unseen_coset_mask]))

                        # Embedding DFT k_95 along Z_17:
                        emb_np = net.emb.weight.detach().cpu().numpy().astype(np.float64)
                        dft = np.fft.fft(emb_np, axis=0)
                        mode_energy = np.sum(np.abs(dft) ** 2, axis=1)
                        sorted_e = np.sort(mode_energy)[::-1]
                        cum_e = np.cumsum(sorted_e) / max(float(np.sum(sorted_e)), 1e-12)
                        k95 = int(np.searchsorted(cum_e, 0.95) + 1)

                        all_w = np.concatenate(
                            [p_t.detach().cpu().numpy().astype(np.float32).reshape(-1) for p_t in net.parameters()]
                        )
                        w_l2 = float(np.linalg.norm(all_w.astype(np.float64)))
                        lossless_fp32_zlib = len(zlib.compress(all_w.tobytes(), level=9))
                        mx_w = max(float(np.max(np.abs(all_w))), 1e-12)
                        q_i8 = np.clip(np.round(all_w / (mx_w / 127.0)), -127, 127).astype(np.int8)
                        lossy_int8_zlib = len(zlib.compress(q_i8.tobytes(), level=9))

                    step_rows[st].append(
                        {
                            "n_train": int(len(tr_idx)),
                            "n_heldout": int(len(te_idx)),
                            "n_heldout_mirror_in_train": int(np.sum(mirror_mask)),
                            "n_heldout_truly_unseen_coset": int(np.sum(unseen_coset_mask)),
                            "train_acc": tr_acc,
                            "heldout_acc_all": te_acc_all,
                            "heldout_acc_mirror_in_train": acc_mirror,
                            "heldout_acc_truly_unseen_coset": acc_unseen,
                            "embedding_fourier_k95": k95,
                            "weight_l2_norm": w_l2,
                            "lossless_fp32_zlib_bytes": lossless_fp32_zlib,
                            "lossy_int8_zlib_bytes": lossy_int8_zlib,
                        }
                    )
                if st < steps_track[-1]:
                    opt.zero_grad()
                    loss_fn(net(x_tr_t), y_tr_t).backward()
                    opt.step()

        summary_list: list[dict[str, Any]] = []
        for st in steps_track:
            rs = step_rows[st]
            mirrors = [r["heldout_acc_mirror_in_train"] for r in rs if r["heldout_acc_mirror_in_train"] is not None]
            summary_list.append(
                {
                    "step": st,
                    "n_train_mean": float(np.mean([r["n_train"] for r in rs])),
                    "n_heldout_mean": float(np.mean([r["n_heldout"] for r in rs])),
                    "n_heldout_mirror_in_train_mean": float(np.mean([r["n_heldout_mirror_in_train"] for r in rs])),
                    "n_heldout_truly_unseen_coset_mean": float(
                        np.mean([r["n_heldout_truly_unseen_coset"] for r in rs])
                    ),
                    "train_acc_mean": float(np.mean([r["train_acc"] for r in rs])),
                    "heldout_acc_all_mean": float(np.mean([r["heldout_acc_all"] for r in rs])),
                    "heldout_acc_mirror_in_train_mean": float(np.mean(mirrors)) if mirrors else None,
                    "heldout_acc_truly_unseen_coset_mean": float(
                        np.mean([r["heldout_acc_truly_unseen_coset"] for r in rs])
                    ),
                    "embedding_fourier_k95_mean": float(np.mean([r["embedding_fourier_k95"] for r in rs])),
                    "weight_l2_norm_mean": float(np.mean([r["weight_l2_norm"] for r in rs])),
                    "lossless_fp32_zlib_bytes_mean": float(np.mean([r["lossless_fp32_zlib_bytes"] for r in rs])),
                    "lossy_int8_zlib_bytes_mean": float(np.mean([r["lossy_int8_zlib_bytes"] for r in rs])),
                }
            )
        protocols[proto_name] = summary_list

    return protocols


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fcc_reg0 = run_fcc_reg0_study()
    fmdl2 = run_functional_mdl2_trajectories()
    mod17 = run_mod17_commutativity_deconfounded()

    payload = {
        "study": "FCC-REG-0-AND-FUNCTIONAL-MDL-2",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "fcc_reg0": fcc_reg0,
        "functional_mdl2": fmdl2,
        "mod17_commutativity_deconfounded": mod17,
    }
    out_path = OUT_DIR / "fcc_reg0_and_functional_mdl2.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
