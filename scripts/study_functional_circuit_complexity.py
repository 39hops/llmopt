#!/usr/bin/env python3
"""Primary Research Direction: `FUNCTIONAL-CIRCUIT-COMPLEXITY` (`FCC-1..3`, §3),
Shared Mathematical Representations & J-Space Conceptual Analogy (§7), and
Resource-Bounded `MARC v2` / `MARB v2.4` Minimum Description Length (§13).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(REPO.parent / "axiom" / "build-rel")))

from llmopt.weightspace.reduction import (  # noqa: E402
    TanhMLP1D,
    decode_self_contained_repr,
    encode_self_contained_repr,
    reduce_tanh_mlp_epsilon_certified,
    reduce_tanh_mlp_exact,
)


def _chebyshev_min_bytes_at_tol(y_eval: np.ndarray, x_eval: np.ndarray, L: float, tol_l2: float = 0.025) -> tuple[int, int, float]:
    """Find the smallest Chebyshev degree `M in {1..32}` whose standalone self-decoding
    `WCRD` `chebyshev_int16` container achieves `D_L2 <= tol_l2` against `f_t`."""
    n_cheb = 64
    k_idx = np.arange(n_cheb, dtype=np.float64)
    u_nodes = np.cos(math.pi * (k_idx + 0.5) / n_cheb)
    y_nodes = np.interp(L * u_nodes, x_eval, y_eval)
    theta_nodes = np.arccos(u_nodes)
    c_all = np.zeros(33, dtype=np.float64)
    for m in range(33):
        fac = (1.0 / n_cheb) if m == 0 else (2.0 / n_cheb)
        c_all[m] = float(fac * np.sum(y_nodes * np.cos(m * theta_nodes)))
    for m_deg in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        blob = encode_self_contained_repr("chebyshev_int16", domain_half_width=L, coeffs=c_all[: m_deg + 1])
        y_rec = decode_self_contained_repr(blob)["eval"](x_eval)
        d_l2 = float(np.sqrt(np.mean((y_rec - y_eval) ** 2)))
        if d_l2 <= tol_l2 or m_deg == 32:
            return len(blob), m_deg, d_l2
    return 82, 32, 0.0


def _two_part_gaussian_mdl_bits(repr_bytes: int, train_mse: float, n_train: int, sigma_floor: float = 1e-4) -> float:
    """Restricted two-part Gaussian MDL upper bound (in bits):
      `L_total = 8 * repr_bytes + (n_train / 2) * log2(2 * pi * e * max(train_mse, sigma_floor^2))`
      plus `16` bits to encode the empirical variance parameter."""
    var_eff = max(float(train_mse), sigma_floor * sigma_floor)
    data_bits = 0.5 * n_train * math.log2(2.0 * math.pi * math.e * var_eff)
    return float(8 * repr_bytes + 16.0 + max(0.0, data_bits))


def _run_1d_fcc_tasks() -> dict[str, Any]:
    L = 2.0
    n_train = 64
    x_tr = np.linspace(-L, L, n_train)
    x_te = np.linspace(-L + 0.013, L - 0.013, 256)  # strictly disjoint held-out points
    x_tr_t = torch.tensor(x_tr[:, None], dtype=torch.float32)
    x_te_t = torch.tensor(x_te[:, None], dtype=torch.float32)

    tasks = {
        "T1_Deg3Polynomial": lambda x: 0.5 * (5.0 * (x / L) ** 3 - 3.0 * (x / L)) - 0.4 * (x / L) + 0.2,
        "T2_PeriodicTrig": lambda x: np.sin(math.pi * (x / L)) + 0.35 * np.cos(2.0 * math.pi * (x / L)),
        "T3_Compositional_cos_tanh": lambda x: np.cos(math.pi * np.tanh(1.2 * x)),
        "T4_LocalizedSpike": lambda x: np.exp(-9.0 * (x - 0.5) ** 2) - 0.3 * x,
        "T5_RandomLabelMemorization_Control": None,
    }

    steps_grid = (0, 25, 75, 200, 600, 1500, 3000)
    results_by_task: dict[str, Any] = {}

    for tname, fn in tasks.items():
        seed_trajs: list[list[dict[str, Any]]] = []
        for seed in (11, 22, 33):
            rng = np.random.default_rng(1000 + seed)
            if fn is None:
                # Pure i.i.d. noise labels (zero underlying smooth law):
                y_tr = rng.normal(0.0, 0.75, size=n_train)
                y_te = rng.normal(0.0, 0.75, size=x_te.shape[0])
            else:
                y_tr = fn(x_tr)
                y_te = fn(x_te)

            y_tr_t = torch.tensor(y_tr[:, None], dtype=torch.float32)
            torch.manual_seed(5000 + seed)
            # `1 -> 32 -> 1` tanh network so EVERY checkpoint admits exact & certified Sussmann reduction!
            fc1 = nn.Linear(1, 32)
            fc2 = nn.Linear(32, 1)
            nn.init.normal_(fc1.weight, 0.0, 1.8)
            nn.init.uniform_(fc1.bias, -2.0, 2.0)
            nn.init.normal_(fc2.weight, 0.0, 0.25)
            nn.init.zeros_(fc2.bias)

            opt = torch.optim.Adam(list(fc1.parameters()) + list(fc2.parameters()), lr=1.2e-2)
            traj_rows: list[dict[str, Any]] = []

            for step in range(max(steps_grid) + 1):
                if step in steps_grid:
                    with torch.no_grad():
                        pred_tr = (fc2(torch.tanh(fc1(x_tr_t)))).squeeze(-1).numpy()
                        pred_te = (fc2(torch.tanh(fc1(x_te_t)))).squeeze(-1).numpy()
                        tr_mse = float(np.mean((pred_tr - y_tr) ** 2))
                        te_mse = float(np.mean((pred_te - y_te) ** 2))

                        w1 = fc1.weight.detach().numpy().reshape(-1)
                        b1 = fc1.bias.detach().numpy().reshape(-1)
                        w2 = fc2.weight.detach().numpy().reshape(-1)
                        b2 = float(fc2.bias.detach().numpy().reshape(-1)[0])

                        raw_bytes_buf = np.concatenate([w1, b1, w2, np.array([b2], dtype=np.float32)]).astype(np.float32).tobytes()
                        zlib_bytes = len(zlib.compress(raw_bytes_buf, level=9))

                        # Certified epsilon-reduction (`ray_tol = 0.15, prune_tol = 0.02`):
                        net_q = TanhMLP1D(
                            w1=tuple(Fraction(round(float(v), 4)).limit_denominator(10000) for v in w1),
                            b1=tuple(Fraction(round(float(v), 4)).limit_denominator(10000) for v in b1),
                            w2=tuple(Fraction(round(float(v), 4)).limit_denominator(10000) for v in w2),
                            b2=Fraction(round(float(b2), 4)).limit_denominator(10000),
                        )
                        eps_cert = reduce_tanh_mlp_epsilon_certified(
                            net_q,
                            domain_L=Fraction(2),
                            ray_tol=Fraction(3, 20),
                            prune_tol=Fraction(1, 50),
                        )
                        eps_fp16_blob = encode_self_contained_repr("tanh1d_fp16", domain_half_width=L, tanh_net=eps_cert.reduced)
                        cheb_bytes, cheb_deg, cheb_err = _chebyshev_min_bytes_at_tol(pred_te, x_te, L, tol_l2=0.03)
                        mdl_cheb = _two_part_gaussian_mdl_bits(cheb_bytes, tr_mse, n_train)

                        traj_rows.append(
                            {
                                "step": step,
                                "train_mse": round(tr_mse, 6),
                                "heldout_mse": round(te_mse, 6),
                                "raw_fp32_bytes": len(raw_bytes_buf),
                                "lossless_zlib_weight_bytes": zlib_bytes,
                                "eps_reduced_units": eps_cert.reduced.hidden_dim,
                                "eps_reduced_fp16_wcrd_bytes": len(eps_fp16_blob),
                                "spectral_cheb_bytes_at_0p03": cheb_bytes,
                                "spectral_cheb_degree_at_0p03": cheb_deg,
                                "spectral_cheb_fit_l2": round(cheb_err, 6),
                                "two_part_mdl_bits": round(mdl_cheb, 2),
                                "C_learn_cum_flops": int(step * n_train * 32 * 6),
                                "C_exec_orig_flops_per_pt": 32 * 4,
                                "C_exec_cheb_clenshaw_flops_per_pt": int(2 * cheb_deg + 2),
                            }
                        )

                if step < max(steps_grid):
                    opt.zero_grad()
                    out_tr = fc2(torch.tanh(fc1(x_tr_t)))
                    loss = torch.mean((out_tr - y_tr_t) ** 2)
                    loss.backward()
                    opt.step()

            seed_trajs.append(traj_rows)

        # Aggregate mean across 3 seeds at each step:
        agg_steps: list[dict[str, Any]] = []
        for s_idx, st in enumerate(steps_grid):
            rows_s = [seed_trajs[sd][s_idx] for sd in range(3)]
            agg_steps.append(
                {
                    "step": st,
                    "train_mse_mean": round(float(np.mean([r["train_mse"] for r in rows_s])), 6),
                    "heldout_mse_mean": round(float(np.mean([r["heldout_mse"] for r in rows_s])), 6),
                    "raw_fp32_bytes": rows_s[0]["raw_fp32_bytes"],
                    "lossless_zlib_weight_bytes_mean": round(float(np.mean([r["lossless_zlib_weight_bytes"] for r in rows_s])), 2),
                    "eps_reduced_units_mean": round(float(np.mean([r["eps_reduced_units"] for r in rows_s])), 2),
                    "eps_reduced_fp16_wcrd_bytes_mean": round(float(np.mean([r["eps_reduced_fp16_wcrd_bytes"] for r in rows_s])), 2),
                    "spectral_cheb_bytes_at_0p03_mean": round(float(np.mean([r["spectral_cheb_bytes_at_0p03"] for r in rows_s])), 2),
                    "spectral_cheb_degree_at_0p03_mean": round(float(np.mean([r["spectral_cheb_degree_at_0p03"] for r in rows_s])), 2),
                    "two_part_mdl_bits_mean": round(float(np.mean([r["two_part_mdl_bits"] for r in rows_s])), 2),
                    "C_learn_cum_flops": rows_s[0]["C_learn_cum_flops"],
                    "C_exec_cheb_clenshaw_flops_mean": round(float(np.mean([r["C_exec_cheb_clenshaw_flops_per_pt"] for r in rows_s])), 2),
                }
            )
        results_by_task[tname] = {"mean_trajectory_3seeds": agg_steps}
    return results_by_task


def _run_modular_addition_grokking_fcc() -> dict[str, Any]:
    """Modular addition `(a + b) mod 17` (`289` total pairs: `130` train / `159` held-out)
    with weight decay `wd = 1.0` (`n = 3` seeds). Measures the memorization -> generalization
    (grokking) transition alongside Discrete Fourier Transform spectral sparsity (`k_95` modes
    accounting for 95% of embedding Fourier energy) and lossless weight bytes!"""
    p = 17
    pairs = np.array([(a, b) for a in range(p) for b in range(p)], dtype=np.int64)
    labels = (pairs[:, 0] + pairs[:, 1]) % p

    steps_mod = (0, 60, 200, 600, 1500, 3500, 7500)
    seed_runs: list[list[dict[str, Any]]] = []

    # DFT matrix `F` of size `[p, p]`:
    grid_k = np.arange(p)
    dft_mat = np.exp(-2j * math.pi * np.outer(grid_k, grid_k) / p) / math.sqrt(p)

    for seed in (101, 102, 103):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(p * p)
        tr_idx = perm[:145]
        te_idx = perm[145:]

        torch.manual_seed(seed)
        emb = nn.Embedding(p, 64)
        fc1 = nn.Linear(64, 128, bias=False)
        fc2 = nn.Linear(128, p, bias=False)
        with torch.no_grad():
            emb.weight.mul_(1.5)
            fc1.weight.mul_(1.5)
            fc2.weight.mul_(1.5)
        opt = torch.optim.AdamW(list(emb.parameters()) + list(fc1.parameters()) + list(fc2.parameters()), lr=8e-3, weight_decay=2.5)
        loss_fn = nn.CrossEntropyLoss()

        x_tr = torch.tensor(pairs[tr_idx], dtype=torch.long)
        y_tr = torch.tensor(labels[tr_idx], dtype=torch.long)
        x_te = torch.tensor(pairs[te_idx], dtype=torch.long)
        y_te = torch.tensor(labels[te_idx], dtype=torch.long)

        rows: list[dict[str, Any]] = []
        for step in range(max(steps_mod) + 1):
            if step in steps_mod:
                with torch.no_grad():
                    def _fwd(xp: torch.Tensor) -> torch.Tensor:
                        h = torch.relu(fc1(emb(xp[:, 0]) + emb(xp[:, 1])))
                        return fc2(h)

                    lg_tr = _fwd(x_tr)
                    lg_te = _fwd(x_te)
                    acc_tr = float((lg_tr.argmax(dim=-1) == y_tr).float().mean())
                    acc_te = float((lg_te.argmax(dim=-1) == y_te).float().mean())

                    e_np = emb.weight.detach().numpy()  # [p, 64]
                    # Fourier frequency energy across `k = 0..p-1`:
                    f_spec = np.abs(dft_mat @ e_np) ** 2  # [p, 64]
                    freq_energy = np.sum(f_spec, axis=1)
                    freq_sorted = np.sort(freq_energy)[::-1]
                    cum_e = np.cumsum(freq_sorted) / max(float(np.sum(freq_sorted)), 1e-15)
                    k95_modes = int(np.searchsorted(cum_e, 0.95) + 1)

                    all_w = np.concatenate(
                        [p_t.detach().numpy().reshape(-1) for p_t in (emb.weight, fc1.weight, fc2.weight)]
                    ).astype(np.float32)
                    # Quantize weights to int8 + zlib for effective circuit description bytes alongside raw L2 norm:
                    mx_w = max(float(np.max(np.abs(all_w))), 1e-12)
                    q_w = np.clip(np.round(all_w / (mx_w / 127.0)), -127, 127).astype(np.int8)
                    zlib_b = len(zlib.compress(q_w.tobytes(), level=9))
                    w_l2 = float(np.linalg.norm(all_w))
                    rows.append(
                        {
                            "step": step,
                            "train_acc": round(acc_tr, 4),
                            "heldout_acc": round(acc_te, 4),
                            "fourier_modes_for_95pct_energy": k95_modes,
                            "weight_l2_norm": round(w_l2, 4),
                            "int8_zlib_bytes": zlib_b,
                        }
                    )
            if step < max(steps_mod):
                opt.zero_grad()
                logits = fc2(torch.relu(fc1(emb(x_tr[:, 0]) + emb(x_tr[:, 1]))))
                loss = loss_fn(logits, y_tr)
                loss.backward()
                opt.step()
        seed_runs.append(rows)

    agg: list[dict[str, Any]] = []
    for idx, st in enumerate(steps_mod):
        rs = [seed_runs[s][idx] for s in range(3)]
        agg.append(
            {
                "step": st,
                "train_acc_mean": round(float(np.mean([r["train_acc"] for r in rs])), 4),
                "heldout_acc_mean": round(float(np.mean([r["heldout_acc"] for r in rs])), 4),
                "fourier_k95_modes_mean": round(float(np.mean([r["fourier_modes_for_95pct_energy"] for r in rs])), 2),
                "weight_l2_norm_mean": round(float(np.mean([r["weight_l2_norm"] for r in rs])), 3),
                "int8_zlib_bytes_mean": round(float(np.mean([r["int8_zlib_bytes"] for r in rs])), 1),
            }
        )
    return {"modulus_p": p, "mean_trajectory_3seeds": agg}


def _run_shared_abstraction_and_retained_ssd_analysis() -> dict[str, Any]:
    """§7 Shared intermediate representation `h(x) = x_1^2 + x_2^2` supporting 4 tasks
    (conceptual J-space / workspace abstraction analogy) + retained SSD LoRA & MoE inspection."""
    rng = np.random.default_rng(20261206)
    x_tr = rng.uniform(-1.5, 1.5, size=(160, 2))
    x_te = rng.uniform(-1.5, 1.5, size=(400, 2))
    r2_tr = np.sum(x_tr * x_tr, axis=1)
    r2_te = np.sum(x_te * x_te, axis=1)

    def _targets(r2: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                np.sin(2.0 * r2),
                np.cos(2.0 * r2),
                np.exp(-0.8 * r2),
                (r2 - 1.2) / (1.0 + r2),
            ],
            axis=1,
        )

    y_tr_t = torch.tensor(_targets(r2_tr), dtype=torch.float32)
    y_te = _targets(r2_te)
    x_tr_t = torch.tensor(x_tr, dtype=torch.float32)
    x_te_t = torch.tensor(x_te, dtype=torch.float32)

    # Arm 1: 4 independent `2 -> 16 -> 1` tanh MLPs (`4 * (32 + 16 + 16 + 1) = 260` params):
    torch.manual_seed(71)
    indep_nets = [nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1)) for _ in range(4)]
    opt_ind = torch.optim.Adam([p for m in indep_nets for p in m.parameters()], lr=1e-2)
    for _ in range(1200):
        opt_ind.zero_grad()
        preds = torch.cat([m(x_tr_t) for m in indep_nets], dim=1)
        loss = torch.mean((preds - y_tr_t) ** 2)
        loss.backward()
        opt_ind.step()
    with torch.no_grad():
        pred_ind_te = torch.cat([m(x_te_t) for m in indep_nets], dim=1).numpy()
    rmse_ind = float(np.sqrt(np.mean((pred_ind_te - y_te) ** 2)))
    params_ind = sum(p.numel() for m in indep_nets for p in m.parameters())

    # Arm 2: Shared scalar bottleneck trunk `2 -> 16 -> 1 (h_hat)` + `4` lightweight `1 -> 8 -> 1` heads
    # (`(32+16+16+1) + 4*(8+8+8+1) = 65 + 100 = 165` params, AND `h_hat(x)` is 1D!):
    torch.manual_seed(71)
    trunk = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
    heads = nn.ModuleList([nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1)) for _ in range(4)])
    opt_sh = torch.optim.Adam(list(trunk.parameters()) + list(heads.parameters()), lr=1e-2)
    for _ in range(1200):
        opt_sh.zero_grad()
        h_lat = trunk(x_tr_t)
        preds = torch.cat([hd(h_lat) for hd in heads], dim=1)
        loss = torch.mean((preds - y_tr_t) ** 2)
        loss.backward()
        opt_sh.step()
    with torch.no_grad():
        h_lat_te = trunk(x_te_t)
        pred_sh_te = torch.cat([hd(h_lat_te) for hd in heads], dim=1).numpy()
        h_lat_np = h_lat_te.squeeze(-1).numpy()
    rmse_sh = float(np.sqrt(np.mean((pred_sh_te - y_te) ** 2)))
    params_sh = sum(p.numel() for p in trunk.parameters()) + sum(p.numel() for p in heads.parameters())
    # Correlation of learned 1D bottleneck `h_lat(x)` with true sufficient statistic `r^2 = x_1^2 + x_2^2`:
    r2_corr = abs(float(np.corrcoef(h_lat_np, r2_te)[0, 1]))
    # Arm 3: Bloated trunk (`2 -> 64 -> 1`, `257` trunk params + `100` head params = `357` total!) learning the SAME 1D `h(x)`:
    # directly separates `K(intermediate representation h(x)) = 1 scalar` from `K(circuit producing h(x))`!
    torch.manual_seed(71)
    bloat_trunk = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 1))
    bloat_heads = nn.ModuleList([nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1)) for _ in range(4)])
    opt_bl = torch.optim.Adam(list(bloat_trunk.parameters()) + list(bloat_heads.parameters()), lr=1e-2)
    for _ in range(1200):
        opt_bl.zero_grad()
        hb_lat = bloat_trunk(x_tr_t)
        loss_bl = torch.mean((torch.cat([hd(hb_lat) for hd in bloat_heads], dim=1) - y_tr_t) ** 2)
        loss_bl.backward()
        opt_bl.step()
    with torch.no_grad():
        hb_te = bloat_trunk(x_te_t)
        rmse_bloat = float(np.sqrt(np.mean((torch.cat([hd(hb_te) for hd in bloat_heads], dim=1).numpy() - y_te) ** 2)))
        r2_corr_bloat = abs(float(np.corrcoef(hb_te.squeeze(-1).numpy(), r2_te)[0, 1]))
    params_bloat = sum(p.numel() for p in bloat_trunk.parameters()) + sum(p.numel() for p in bloat_heads.parameters())

    # Inspect retained SSD LoRA checkpoints (`diff_only_lora.pt`, `int_only_lora.pt`, `calculus_lora.pt`):
    retained_lora_info: dict[str, Any] = {"available": False}
    p_diff = REPO / "checkpoints" / "diff_only_lora.pt"
    p_int = REPO / "checkpoints" / "int_only_lora.pt"
    p_calc = REPO / "checkpoints" / "calculus_lora.pt"
    if p_diff.exists() and p_int.exists() and p_calc.exists():
        sd_diff = torch.load(p_diff, map_location="cpu", weights_only=False)
        sd_int = torch.load(p_int, map_location="cpu", weights_only=False)
        sd_calc = torch.load(p_calc, map_location="cpu", weights_only=False)
        d_dict = sd_diff.get("lora", sd_diff.get("model", sd_diff))
        i_dict = sd_int.get("lora", sd_int.get("model", sd_int))
        c_dict = sd_calc.get("lora", sd_calc.get("model", sd_calc))
        a_keys = [k for k in d_dict if isinstance(d_dict[k], torch.Tensor) and d_dict[k].ndim == 2 and min(d_dict[k].shape) == 16]
        cos_overlaps: list[float] = []
        union_eff_ranks: list[float] = []
        for k in a_keys[:12]:
            md = d_dict[k].double().numpy()
            mi = i_dict[k].double().numpy()
            mc = c_dict[k].double().numpy()
            # Row-space principal angle overlap `(1/r) ||Q_d^T Q_c||_F^2`:
            if md.shape[0] < md.shape[1]:
                md, mi, mc = md.T, mi.T, mc.T
            qd, _ = np.linalg.qr(md)
            qi, _ = np.linalg.qr(mi)
            qc, _ = np.linalg.qr(mc)
            cos_overlaps.append(float(np.linalg.norm(qd.T @ qi, ord="fro") ** 2 / qd.shape[1]))
            s_union = np.linalg.svd(np.concatenate([qd, qi, qc], axis=1), compute_uv=False)
            lam = s_union * s_union
            union_eff_ranks.append(float((np.sum(lam) ** 2) / np.sum(lam * lam)))
        retained_lora_info = {
            "available": True,
            "num_lora_factors_probed": min(12, len(a_keys)),
            "rank_per_adapter": 16,
            "mean_diff_vs_int_subspace_overlap": round(float(np.mean(cos_overlaps)), 4),
            "random_16_in_896_baseline_overlap": round(16.0 / 896.0, 4),
            "mean_3adapter_union_participation_rank_out_of_48": round(float(np.mean(union_eff_ranks)), 2),
        }

    # Inspect retained SSD `gravmoe` vs `lb` MoE expert specialization (`checkpoints/confirmed/scaffold-moe/`):
    retained_moe_info: dict[str, Any] = {"available": False}
    p_gmoe = REPO / "checkpoints" / "confirmed" / "scaffold-moe" / "umoe_gravmoe_s1.pt"
    p_lbmoe = REPO / "checkpoints" / "confirmed" / "scaffold-moe" / "umoe_lb_s1.pt"
    if p_gmoe.exists() and p_lbmoe.exists():
        sd_g = torch.load(p_gmoe, map_location="cpu", weights_only=False)
        sd_l = torch.load(p_lbmoe, map_location="cpu", weights_only=False)
        mg = sd_g.get("sd", sd_g.get("model", sd_g))
        ml = sd_l.get("sd", sd_l.get("model", sd_l))

        def _expert_pairwise_cos(state: dict[str, Any]) -> float:
            vals = []
            for li in range(8):
                exps = [
                    state[k].double().numpy().reshape(-1)
                    for k in sorted(state)
                    if f"blocks.{li}.moe.exp." in k and k.endswith(".g.weight")
                ]
                if len(exps) >= 2:
                    nrms = [v / max(float(np.linalg.norm(v)), 1e-12) for v in exps]
                    for a in range(len(nrms)):
                        for b in range(a + 1, len(nrms)):
                            vals.append(abs(float(np.dot(nrms[a], nrms[b]))))
            return float(np.mean(vals)) if vals else 0.0

        retained_moe_info = {
            "available": True,
            "gravmoe_s1_mean_inter_expert_abs_cos": round(_expert_pairwise_cos(mg), 5),
            "lb_control_s1_mean_inter_expert_abs_cos": round(_expert_pairwise_cos(ml), 5),
        }

    return {
        "shared_bottleneck_4task_experiment": {
            "independent_4nets_params": params_ind,
            "independent_4nets_heldout_rmse": round(rmse_ind, 6),
            "shared_1d_bottleneck_params": params_sh,
            "shared_1d_bottleneck_heldout_rmse": round(rmse_sh, 6),
            "learned_latent_abs_corr_with_true_r2_invariant": round(r2_corr, 5),
            "bloated_trunk_1d_bottleneck_params": params_bloat,
            "bloated_trunk_1d_bottleneck_heldout_rmse": round(rmse_bloat, 6),
            "bloated_trunk_latent_abs_corr_with_r2": round(r2_corr_bloat, 5),
        },
        "retained_ssd_calculus_lora_subspace": retained_lora_info,
        "retained_ssd_micro_moe_expert_cosine": retained_moe_info,
    }


def _run_resource_bounded_marc_marb_mdl() -> dict[str, Any]:
    """§13 Resource-bounded description accounting (`bytes`, `decode_ms`, `eval_us`, `verify_ms`)
    across reversible raw JSONL, Sussmann canonical, `@D` ray-CSE + `MARC v2` / `MARB v2.4` / `zlib`,
    and an incompressible CSPRNG control."""
    marc_bin = AXIOM_BUILD / "axiom-marc"
    rng = np.random.default_rng(20261206)

    # 128 networks built from 10 shared rational hidden rays + 2-term Sussmann splits:
    ray_pool = [(Fraction(k + 1, 2), Fraction((k % 5) - 2, 3)) for k in range(10)]
    raw_lines: list[str] = []
    canon_lines: list[str] = []
    cse_lines: list[str] = [f"@D{idx}=tanh({w}*x+({b}))" for idx, (w, b) in enumerate(ray_pool)]

    for _ in range(128):
        chosen = rng.choice(len(ray_pool), size=4, replace=False)
        w1_l, b1_l, w2_l = [], [], []
        cse_terms = []
        for r_idx in chosen:
            w, b = ray_pool[int(r_idx)]
            c_tot = Fraction(int(rng.integers(1, 6)), 2)
            # Split first ray into 2 Sussmann pieces in raw representation:
            w1_l.extend([w, -w])
            b1_l.extend([b, -b])
            c_a = Fraction(1, 3) * c_tot
            c_b = -(c_tot - c_a)
            w2_l.extend([c_a, c_b])
            cse_terms.append(f"{c_tot}*@D{int(r_idx)}")
        net_raw = TanhMLP1D(w1=tuple(w1_l), b1=tuple(b1_l), w2=tuple(w2_l), b2=Fraction(1, 4))
        cert_ex = reduce_tanh_mlp_exact(net_raw)
        raw_lines.append(json.dumps({"expr": "+".join(f"({c})*tanh(({w})*x+({b}))" for w, b, c in zip(net_raw.w1, net_raw.b1, net_raw.w2)) + "+1/4"}))
        canon_lines.append(json.dumps({"expr": "+".join(f"({c})*tanh(({w})*x+({b}))" for w, b, c in zip(cert_ex.reduced.w1, cert_ex.reduced.b1, cert_ex.reduced.w2)) + "+1/4"}))
        cse_lines.append("+".join(cse_terms) + "+1/4")

    raw_bytes = ("\n".join(raw_lines) + "\n").encode("utf-8")
    canon_bytes = ("\n".join(canon_lines) + "\n").encode("utf-8")
    cse_bytes = ("\n".join(cse_lines) + "\n").encode("utf-8")
    csprng_control = os.urandom(len(raw_bytes))

    def _bench_codec(data: bytes, label: str) -> dict[str, Any]:
        z_comp = zlib.compress(data, level=9)
        t1 = time.perf_counter()
        z_dec = zlib.decompress(z_comp)
        zlib_dec_ms = (time.perf_counter() - t1) * 1000.0
        assert z_dec == data

        row: dict[str, Any] = {
            "label": label,
            "raw_bytes": len(data),
            "zlib9_bytes": len(z_comp),
            "zlib9_decode_ms": round(zlib_dec_ms, 3),
        }
        if marc_bin.exists():
            with tempfile.TemporaryDirectory() as td:
                in_p = Path(td) / "in.bin"
                in_p.write_bytes(data)

                m_json = json.loads(
                    subprocess.run(
                        [str(marc_bin), "bench", str(in_p), "--mode", "5", "--iters", "3"],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                )
                mb_json = json.loads(
                    subprocess.run(
                        [str(marc_bin), "bench", str(in_p), "--stream", "--cdc", "--dict-mode", "auto", "--iters", "3"],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                )
                assert bool(m_json.get("roundtrip_ok", True)) and bool(mb_json.get("roundtrip_ok", True))
                row["marc_v2_bytes"] = int(m_json["archive_bytes"])
                row["marc_v2_decode_ms"] = round(float(m_json.get("decompress_ms", m_json.get("decode_ms", 0.0))), 3)
                row["marb_v24_bytes"] = int(mb_json["archive_bytes"])
                row["marb_v24_decode_ms"] = round(float(mb_json.get("decompress_ms", mb_json.get("decode_ms", 0.0))), 3)
        return row

    return {
        "corpora": [
            _bench_codec(raw_bytes, "Raw_Unreduced_JSONL_128nets"),
            _bench_codec(canon_bytes, "Sussmann_Canonical_JSONL_128nets"),
            _bench_codec(cse_bytes, "Reversible_RayDict_CSE_128nets"),
            _bench_codec(csprng_control, "Incompressible_CSPRNG_NegativeControl"),
        ]
    }


def main() -> None:
    t0 = time.perf_counter()
    p1 = _run_1d_fcc_tasks()
    p2 = _run_modular_addition_grokking_fcc()
    p3 = _run_shared_abstraction_and_retained_ssd_analysis()
    p4 = _run_resource_bounded_marc_marb_mdl()

    out = {
        "study": "FUNCTIONAL-CIRCUIT-COMPLEXITY-1",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "part1_1d_fcc_5tasks_3seeds": p1,
        "part2_modular_addition_grokking_fourier_sparsity": p2,
        "part3_shared_abstraction_and_retained_checkpoints": p3,
        "part4_resource_bounded_marc_marb_mdl": p4,
    }
    out_path = REPO / "logs" / "research_2026_12_06b" / "functional_circuit_complexity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
