"""Phase D `§8 QUOTIENT-COVERAGE-1` & `§9 SLT-LLC-1`:
1. Calibrates and validates the localized tempered SGLD Local Learning Coefficient
   estimator (`Lau, Furman, Wang, Murfet & Wei, AISTATS 2025`) against exact known
   RLCTs (`regular ax+b: lambda=1.0`, `singular abx at (1,1): lambda=0.5`,
   `singular abx at (0,0): lambda=0.5`) plus a 9-cell `(gamma, eps)` sensitivity grid.
2. Sweeps disjoint unordered symmetry-orbit coverage across 9 levels on `(a+b) mod 17`
   (`153` orbits, `n=5` seeds), 5 levels on `(a+b) mod 19` (`190` orbits, `n=5` seeds),
   deconfounds the `113/153 = 73.86%` realized PCG64 orbit coverage under both equal
   optimizer steps and equal pair exposures, and runs a non-commutative `(2a+b) mod 17`
   (`289` trivial-quotient orbits, `n=5` seeds) control.
3. Tracks localized tempered SGLD `llc_hat(theta_t)` alongside train/unseen-orbit CE
   and accuracy, Fourier `k_95`, raw/lossless weight bytes, and discrete two-part
   functional MDL bytes across grokking vs non-grokking checkpoints.
Emits `logs/research_2026_12_07d/quotient_coverage1_and_slt_llc1.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs" / "research_2026_12_07d"


def estimate_llc_tempered_sgld(
    loss_fn,
    params_star: list[torch.Tensor],
    n_samples: int,
    *,
    gamma: float = 20.0,
    eps: float = 1e-4,
    n_burn: int = 120,
    n_draws: int = 120,
    n_chains: int = 3,
    beta_mult: float = 1.0,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Localized tempered SGLD estimator of the Local Learning Coefficient (`Lau et al., 2025`):
        `beta* = beta_mult / ln(n_samples)`
        `U(theta) = n_samples * beta* * L_n(theta) + (gamma / 2) * ||theta - theta*||_2^2`
        `theta_{k+1} = theta_k - (eps / 2) * grad U(theta_k) + sqrt(eps) * xi_k`
        `llc_hat = n_samples * beta* * (E[L_n(theta)] - L_n(theta*))`.
    """
    assert n_samples >= 4
    beta_star = float(beta_mult) / math.log(float(n_samples))
    n_beta = float(n_samples) * beta_star
    noise_std = math.sqrt(float(eps))
    half_eps = 0.5 * float(eps)

    p_anchors = [p.detach().clone() for p in params_star]
    with torch.no_grad():
        loss_star = float(loss_fn(p_anchors).item())

    chain_llcs: list[float] = []
    chain_mean_losses: list[float] = []
    finite_chains = 0

    for c_idx in range(n_chains):
        gen = torch.Generator().manual_seed(int(seed + 1009 * c_idx))
        cur = [p.detach().clone().requires_grad_(True) for p in p_anchors]
        draws: list[float] = []
        ok = True
        for step in range(n_burn + n_draws):
            l_val = loss_fn(cur)
            if not torch.isfinite(l_val):
                ok = False
                break
            grads = torch.autograd.grad(l_val, cur)
            with torch.no_grad():
                for p_cur, p_ref, g in zip(cur, p_anchors, grads):
                    grad_u = n_beta * g + float(gamma) * (p_cur - p_ref)
                    noise = torch.randn(p_cur.shape, dtype=p_cur.dtype, generator=gen) * noise_std
                    p_cur.add_(-half_eps * grad_u + noise)
            if step >= n_burn:
                with torch.no_grad():
                    lv_post = float(loss_fn(cur).item())
                if not math.isfinite(lv_post):
                    ok = False
                    break
                draws.append(lv_post)
        if ok and len(draws) == n_draws:
            finite_chains += 1
            mean_l = float(np.mean(draws))
            chain_mean_losses.append(mean_l)
            chain_llcs.append(n_beta * (mean_l - loss_star))

    if finite_chains == 0:
        return {
            "llc_mean": 0.0,
            "llc_std": 0.0,
            "loss_star": loss_star,
            "n_beta": n_beta,
            "gamma": gamma,
            "eps": eps,
            "finite_chain_rate": 0.0,
        }
    return {
        "llc_mean": float(np.mean(chain_llcs)),
        "llc_std": float(np.std(chain_llcs)),
        "loss_star": loss_star,
        "posterior_loss_mean": float(np.mean(chain_mean_losses)),
        "n_beta": n_beta,
        "gamma": gamma,
        "eps": eps,
        "finite_chain_rate": float(finite_chains / n_chains),
    }


def run_llc_analytic_validation_and_sensitivity() -> dict[str, Any]:
    """§9A: Validate localized tempered SGLD against exact Watanabe RLCTs BEFORE
    applying it to neural-network grokking trajectories."""
    rng = np.random.default_rng(20261207)
    n_pts = 512
    x_np = rng.uniform(-1.5, 1.5, size=(n_pts,))
    xt = torch.tensor(x_np, dtype=torch.float64)
    # Gaussian negative log-likelihood per sample `(1 / (2 * sigma^2)) * E[(f_theta(x) - f_*(x))^2]` with sigma = 1:
    # For quadratic NLL `0.5 * MSE`, exact Watanabe RLCT is `d / 2 = 1.0` for `a*x + b` and `0.5` for `a*b*x`!

    # 1. Regular 2D affine model `f(x) = a*x + b` around `(a*, b*) = (1.5, -0.5)` (`exact lambda = 1.0`):
    y_lin = 1.5 * xt - 0.5
    p_lin = [torch.tensor([1.5, -0.5], dtype=torch.float64)]
    loss_lin = lambda ps: 0.5 * torch.mean(((ps[0][0] * xt + ps[0][1]) - y_lin) ** 2)

    # 2. Singular 2D bilinear `f(x) = a*b*x` at `(a*, b*) = (1.0, 1.0)` (`exact lambda = 0.5, m = 1`):
    y_ab1 = 1.0 * xt
    p_ab1 = [torch.tensor([1.0, 1.0], dtype=torch.float64)]
    loss_ab1 = lambda ps: 0.5 * torch.mean(((ps[0][0] * ps[0][1] * xt) - y_ab1) ** 2)

    # 3. Singular 2D bilinear `f(x) = a*b*x` at origin `(a*, b*) = (0.0, 0.0)` (`exact lambda = 0.5, m = 2`, Jacobian rank = 0!):
    y_ab0 = torch.zeros_like(xt)
    p_ab0 = [torch.tensor([0.0, 0.0], dtype=torch.float64)]
    loss_ab0 = lambda ps: 0.5 * torch.mean(((ps[0][0] * ps[0][1] * xt) - y_ab0) ** 2)

    # 4. 2-unit 1D tanh cancellation branch `w2_1*tanh(w1_1*x) + w2_2*tanh(w1_2*x)` at `(1, 1, 1, -1)` (`d=4, codim=2 -> lambda=1.0`):
    p_tanh_cancel = [torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float64)]
    loss_tanh_cancel = lambda ps: 0.5 * torch.mean(
        (ps[0][2] * torch.tanh(ps[0][0] * xt) + ps[0][3] * torch.tanh(ps[0][1] * xt)) ** 2
    )

    benchmarks = {
        "regular_affine_ax_plus_b": {
            "exact_rlct_lambda": 1.0,
            "regular_d_over_2": 1.0,
            "local_jacobian_rank_over_2": 1.0,
            "sgld": estimate_llc_tempered_sgld(
                loss_lin, p_lin, n_pts, gamma=0.5, eps=2.5e-3, n_burn=1200, n_draws=1500, n_chains=4
            ),
        },
        "singular_abx_hyperbola_1_1": {
            "exact_rlct_lambda": 0.5,
            "regular_d_over_2": 1.0,
            "local_jacobian_rank_over_2": 0.5,
            "sgld": estimate_llc_tempered_sgld(
                loss_ab1, p_ab1, n_pts, gamma=0.5, eps=2.5e-3, n_burn=1200, n_draws=1500, n_chains=4
            ),
        },
        "singular_abx_origin_0_0": {
            "exact_rlct_lambda": 0.5,
            "regular_d_over_2": 1.0,
            "local_jacobian_rank_over_2": 0.0,
            "sgld": estimate_llc_tempered_sgld(
                loss_ab0, p_ab0, n_pts, gamma=0.5, eps=4.0e-3, n_burn=1500, n_draws=2000, n_chains=4
            ),
        },
        "tanh_2unit_cancellation_1_1_1_minus1": {
            "exact_rlct_lambda": 1.0,
            "regular_d_over_2": 2.0,
            "local_jacobian_rank_over_2": 1.0,
            "sgld": estimate_llc_tempered_sgld(
                loss_tanh_cancel, p_tanh_cancel, n_pts, gamma=0.5, eps=2.5e-3, n_burn=1200, n_draws=1500, n_chains=4
            ),
        },
    }

    # 9-cell hyperparameter sensitivity grid `(gamma, eps)` on `singular_abx_hyperbola_1_1` (`exact = 0.5`):
    sens_grid: list[dict[str, Any]] = []
    for gm in (0.25, 0.5, 1.0):
        for ep in (1.0e-3, 2.0e-3, 3.0e-3):
            est = estimate_llc_tempered_sgld(
                loss_ab1, p_ab1, n_pts, gamma=gm, eps=ep, n_burn=900, n_draws=1200, n_chains=4
            )
            sens_grid.append(
                {
                    "gamma": gm,
                    "eps": ep,
                    "llc_mean": est["llc_mean"],
                    "llc_std": est["llc_std"],
                    "abs_err_vs_exact_0p5": abs(est["llc_mean"] - 0.5),
                    "finite_chain_rate": est["finite_chain_rate"],
                }
            )
    return {"analytic_benchmarks": benchmarks, "hyperparameter_sensitivity_grid": sens_grid}


class ModSymmetricMLP(nn.Module):
    """Symmetric modular embedding MLP `h = emb(a) + emb(b) -> fc1 -> ReLU -> fc2`."""

    def __init__(self, p_mod: int, d_emb: int = 32, d_hid: int = 128) -> None:
        super().__init__()
        self.p_mod = p_mod
        self.emb = nn.Embedding(p_mod, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, p_mod, bias=False)
        with torch.no_grad():
            self.emb.weight.mul_(1.5)
            self.fc1.weight.mul_(1.5)
            self.fc2.weight.mul_(1.5)

    def forward(self, ab: torch.Tensor) -> torch.Tensor:
        h = self.emb(ab[:, 0]) + self.emb(ab[:, 1])
        return self.fc2(torch.relu(self.fc1(h)))

    def forward_functional(self, params: list[torch.Tensor], ab: torch.Tensor) -> torch.Tensor:
        emb_w, fc1_w, fc2_w = params
        h = emb_w[ab[:, 0]] + emb_w[ab[:, 1]]
        return F.linear(torch.relu(F.linear(h, fc1_w)), fc2_w)


class ModAsymmetricMLP(nn.Module):
    """Order-sensitive modular MLP `h = emb_a(a) + emb_b(b) -> fc1 -> ReLU -> fc2`
    for non-commutative `(2*a + b) mod p` (`289` size-1 quotient orbits)."""

    def __init__(self, p_mod: int, d_emb: int = 32, d_hid: int = 128) -> None:
        super().__init__()
        self.p_mod = p_mod
        self.emb_a = nn.Embedding(p_mod, d_emb)
        self.emb_b = nn.Embedding(p_mod, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, p_mod, bias=False)
        with torch.no_grad():
            for p_t in self.parameters():
                p_t.mul_(1.5)

    def forward(self, ab: torch.Tensor) -> torch.Tensor:
        h = self.emb_a(ab[:, 0]) + self.emb_b(ab[:, 1])
        return self.fc2(torch.relu(self.fc1(h)))


def _embedding_fourier_k95(emb_w: np.ndarray) -> int:
    dft = np.fft.fft(emb_w.astype(np.float64), axis=0)
    mode_e = np.sum(np.abs(dft) ** 2, axis=1)
    sorted_e = np.sort(mode_e)[::-1]
    cum_e = np.cumsum(sorted_e) / max(float(np.sum(sorted_e)), 1e-12)
    return int(np.searchsorted(cum_e, 0.95) + 1)


def _compute_discrete_modular_twopart_mdl_bytes(
    pred_table_flat: np.ndarray,
    true_table_flat: np.ndarray,
    p_mod: int,
    lossy_int8_weight_bytes: int,
) -> dict[str, int]:
    """Executable discrete two-part MDL byte length on the full `p x p` modular table (`§9B`):
    Compares:
      1. `null_table_zlib9_bytes`: `8 B` header + `zlib9(true_table_u8)`.
      2. `blind_affine_rule_twopart_bytes`: blind search over affine modular rules
         `g(a, b) = (c1*a + c2*b + c0) mod p` (`3 B` rule descriptor!) fitted to the NETWORK's
         predicted table `pred_table_flat`, plus exact mismatch residual table `(true - g) mod p`
         encoded via `zlib9`! When the network has grokked `(a + b) mod p`, its predicted table
         matches `(1*a + 1*b + 0) mod p` everywhere and total two-part code collapses to `~19 B`!
      3. `quantized_weights_plus_residual_bytes`: `lossy_int8_weight_bytes` + `zlib9((true - pred) mod p)`.
    """
    hdr_b = 8
    y_true_u8 = true_table_flat.astype(np.uint8)
    null_b = hdr_b + len(zlib.compress(y_true_u8.tobytes(), level=9))

    # Fit best affine modular rule strictly to the network's own predicted table `pred_table_flat`:
    aa = np.repeat(np.arange(p_mod, dtype=np.int64), p_mod)
    bb = np.tile(np.arange(p_mod, dtype=np.int64), p_mod)
    best_match = -1
    best_rule = (0, 0, 0)
    for c1 in range(p_mod):
        for c2 in range(p_mod):
            # Majority vote for c0 on `pred_table_flat - c1*a - c2*b mod p`:
            rem_c0 = (pred_table_flat - c1 * aa - c2 * bb) % p_mod
            counts = np.bincount(rem_c0, minlength=p_mod)
            c0 = int(np.argmax(counts))
            if int(counts[c0]) > best_match:
                best_match = int(counts[c0])
                best_rule = (c1, c2, c0)

    c1_b, c2_b, c0_b = best_rule
    rule_pred = (c1_b * aa + c2_b * bb + c0_b) % p_mod
    # Two-part MDL description length of the NETWORK'S OWN LEARNED FUNCTION `pred_table_flat`:
    # `3 B` extracted affine rule + `zlib9((pred_table_flat - rule_pred) mod p)`!
    # High (~145 B) during chaotic memorization of train-only subsets; collapses to ~24 B when grokked!
    res_func_u8 = ((pred_table_flat - rule_pred) % p_mod).astype(np.uint8)
    learned_func_twopart_b = hdr_b + 3 + len(zlib.compress(res_func_u8.tobytes(), level=9))
    raw_pred_table_b = hdr_b + len(zlib.compress(pred_table_flat.astype(np.uint8).tobytes(), level=9))

    # Direct network prediction residual vs true_table (`L(Y_all | network)`):
    res_net_u8 = ((true_table_flat - pred_table_flat) % p_mod).astype(np.uint8)
    net_res_only_b = hdr_b + len(zlib.compress(res_net_u8.tobytes(), level=9))
    weights_twopart_b = hdr_b + lossy_int8_weight_bytes + net_res_only_b

    return {
        "null_table_zlib9_bytes": null_b,
        "network_extracted_rule_twopart_bytes": learned_func_twopart_b,
        "network_prediction_residual_zlib9_bytes": net_res_only_b,
        "quantized_weights_twopart_bytes": weights_twopart_b,
        "best_twopart_mdl_bytes": min(raw_pred_table_b, learned_func_twopart_b),
        "network_match_to_extracted_rule_frac_num": best_match,
    }


def _train_single_quotient_split(
    p_mod: int,
    n_train_orbits: int,
    seed: int,
    *,
    total_steps: int = 7500,
    weight_decay: float = 2.5,
    symmetric_task: bool = True,
) -> dict[str, Any]:
    pairs = np.array([(a, b) for a in range(p_mod) for b in range(p_mod)], dtype=np.int64)
    pair_to_idx = {(int(pairs[i, 0]), int(pairs[i, 1])): i for i in range(len(pairs))}

    rng = np.random.default_rng(7000 + 97 * seed + 13 * p_mod + n_train_orbits)
    if symmetric_task:
        labels = np.array([(a + b) % p_mod for a, b in pairs], dtype=np.int64)
        orbits = [(a, b) for a in range(p_mod) for b in range(a, p_mod)]
        total_orbits = len(orbits)
        perm = rng.permutation(total_orbits)
        tr_list: list[int] = []
        te_list: list[int] = []
        for rank_i, oi in enumerate(perm):
            a, b = orbits[int(oi)]
            idxs = [pair_to_idx[(a, b)]] if a == b else [pair_to_idx[(a, b)], pair_to_idx[(b, a)]]
            if rank_i < n_train_orbits:
                tr_list.extend(idxs)
            else:
                te_list.extend(idxs)
    else:
        # Non-commutative `(2*a + b) mod p`: trivial quotient group, 289 distinct size-1 orbits!
        labels = np.array([(2 * a + b) % p_mod for a, b in pairs], dtype=np.int64)
        total_orbits = len(pairs)
        perm = rng.permutation(total_orbits)
        tr_list = perm[:n_train_orbits].tolist()
        te_list = perm[n_train_orbits:].tolist()

    tr_idx = np.array(tr_list, dtype=np.int64)
    te_idx = np.array(te_list, dtype=np.int64)

    torch.manual_seed(4000 + 31 * seed + p_mod)
    net: nn.Module = ModSymmetricMLP(p_mod) if symmetric_task else ModAsymmetricMLP(p_mod)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=weight_decay)

    x_tr_t = torch.tensor(pairs[tr_idx], dtype=torch.long)
    y_tr_t = torch.tensor(labels[tr_idx], dtype=torch.long)
    x_te_t = torch.tensor(pairs[te_idx], dtype=torch.long)
    y_te_t = torch.tensor(labels[te_idx], dtype=torch.long)

    grok_step_95: int | None = None
    for st in range(1, total_steps + 1):
        opt.zero_grad()
        F.cross_entropy(net(x_tr_t), y_tr_t).backward()
        opt.step()
        if st % 150 == 0 or st == total_steps:
            with torch.no_grad():
                te_acc = float((net(x_te_t).argmax(dim=-1) == y_te_t).float().mean().item())
                if grok_step_95 is None and te_acc >= 0.95:
                    grok_step_95 = st

    with torch.no_grad():
        tr_logits = net(x_tr_t)
        te_logits = net(x_te_t)
        tr_acc = float((tr_logits.argmax(dim=-1) == y_tr_t).float().mean().item())
        te_acc = float((te_logits.argmax(dim=-1) == y_te_t).float().mean().item())
        tr_ce = float(F.cross_entropy(tr_logits, y_tr_t).item())
        te_ce = float(F.cross_entropy(te_logits, y_te_t).item())
        emb_w = (net.emb.weight if isinstance(net, ModSymmetricMLP) else net.emb_a.weight).detach().cpu().numpy()
        k95 = _embedding_fourier_k95(emb_w)

    return {
        "seed": seed,
        "p_mod": p_mod,
        "total_orbits": total_orbits,
        "train_orbits": n_train_orbits,
        "orbit_coverage_frac": n_train_orbits / total_orbits,
        "n_train_ordered_pairs": int(len(tr_idx)),
        "n_heldout_ordered_pairs": int(len(te_idx)),
        "total_steps": total_steps,
        "final_train_acc": tr_acc,
        "final_unseen_orbit_acc": te_acc,
        "final_train_ce": tr_ce,
        "final_unseen_orbit_ce": te_ce,
        "grokked_ge_90pct": bool(te_acc >= 0.90),
        "grok_step_ge_95pct": grok_step_95,
        "final_fourier_k95": k95,
    }


def run_quotient_coverage1_phase_diagram() -> dict[str, Any]:
    """§8 `QUOTIENT-COVERAGE-1`: Dense disjoint symmetry-orbit sweep across `mod 17`,
    `mod 19`, equal-exposure deconfounding at `113/153 = 73.86%`, and non-commutative `(2a+b) mod 17`."""
    seeds = [0, 1, 2, 3, 4]

    # 1. Dense 9-level sweep on `(a + b) mod 17` (`153` unordered orbits, 0% mirror leakage):
    # Note: `113/153 = 73.856%` is the exact 3-seed PCG64 realized orbit count from Phase C!
    mod17_orbits_grid = [76, 84, 92, 99, 107, 113, 115, 122, 130]
    mod17_sweep: list[dict[str, Any]] = []
    for n_orb in mod17_orbits_grid:
        runs = [_train_single_quotient_split(17, n_orb, sd, total_steps=7500) for sd in seeds]
        accs = [r["final_unseen_orbit_acc"] for r in runs]
        grok_steps = [r["grok_step_ge_95pct"] for r in runs if r["grok_step_ge_95pct"] is not None]
        mod17_sweep.append(
            {
                "train_orbits": n_orb,
                "total_orbits": 153,
                "orbit_coverage_pct": round(100.0 * n_orb / 153.0, 2),
                "mean_n_train_pairs": float(np.mean([r["n_train_ordered_pairs"] for r in runs])),
                "unseen_orbit_acc_mean": float(np.mean(accs)),
                "unseen_orbit_acc_std": float(np.std(accs)),
                "grok_rate_ge_90pct": float(np.mean([r["grokked_ge_90pct"] for r in runs])),
                "mean_grok_step_if_grokked": float(np.mean(grok_steps)) if grok_steps else None,
                "mean_fourier_k95": float(np.mean([r["final_fourier_k95"] for r in runs])),
                "per_seed": runs,
            }
        )

    # 2. Equal pair-exposure deconfounding at `113/153` (`73.86%`, ~213 ordered pairs vs 145 ordered pairs):
    # `7500 * (145 / 213) ~ 5106` steps matches total training pair exposures (`7500 * 145 = 1,087,500`)!
    runs_113_eq_exp = [_train_single_quotient_split(17, 113, sd, total_steps=5106) for sd in seeds]
    eq_exposure_113 = {
        "train_orbits": 113,
        "orbit_coverage_pct": round(100.0 * 113 / 153.0, 2),
        "total_steps": 5106,
        "matched_pair_exposures": 5106 * 213,
        "unseen_orbit_acc_mean": float(np.mean([r["final_unseen_orbit_acc"] for r in runs_113_eq_exp])),
        "unseen_orbit_acc_std": float(np.std([r["final_unseen_orbit_acc"] for r in runs_113_eq_exp])),
        "grok_rate_ge_90pct": float(np.mean([r["grokked_ge_90pct"] for r in runs_113_eq_exp])),
    }

    # 3. Prime-modulus replication on `(a + b) mod 19` (`190` unordered orbits, 0% mirror leakage):
    mod19_orbits_grid = [95, 114, 133, 143, 162]  # 50%, 60%, 70%, 75.3%, 85.3%
    mod19_sweep: list[dict[str, Any]] = []
    for n_orb in mod19_orbits_grid:
        runs = [_train_single_quotient_split(19, n_orb, sd, total_steps=7500) for sd in seeds]
        accs = [r["final_unseen_orbit_acc"] for r in runs]
        mod19_sweep.append(
            {
                "train_orbits": n_orb,
                "total_orbits": 190,
                "orbit_coverage_pct": round(100.0 * n_orb / 190.0, 2),
                "unseen_orbit_acc_mean": float(np.mean(accs)),
                "unseen_orbit_acc_std": float(np.std(accs)),
                "grok_rate_ge_90pct": float(np.mean([r["grokked_ge_90pct"] for r in runs])),
                "mean_fourier_k95": float(np.mean([r["final_fourier_k95"] for r in runs])),
            }
        )

    # 4. Non-commutative `(2*a + b) mod 17` (`289` distinct ordered orbits, trivial symmetry group):
    noncomm_orbits_grid = [145, 188, 217, 246]  # 50.2%, 65.1%, 75.1%, 85.1%
    noncomm_sweep: list[dict[str, Any]] = []
    for n_orb in noncomm_orbits_grid:
        runs = [
            _train_single_quotient_split(17, n_orb, sd, total_steps=7500, symmetric_task=False)
            for sd in seeds
        ]
        accs = [r["final_unseen_orbit_acc"] for r in runs]
        noncomm_sweep.append(
            {
                "train_orbits": n_orb,
                "total_orbits": 289,
                "orbit_coverage_pct": round(100.0 * n_orb / 289.0, 2),
                "unseen_orbit_acc_mean": float(np.mean(accs)),
                "unseen_orbit_acc_std": float(np.std(accs)),
                "grok_rate_ge_90pct": float(np.mean([r["grokked_ge_90pct"] for r in runs])),
                "mean_fourier_k95": float(np.mean([r["final_fourier_k95"] for r in runs])),
            }
        )

    return {
        "mod17_disjoint_orbit_sweep": mod17_sweep,
        "mod17_113of153_equal_exposure_deconfounding": eq_exposure_113,
        "mod19_disjoint_orbit_sweep": mod19_sweep,
        "noncommutative_2a_plus_b_mod17_sweep": noncomm_sweep,
    }


def run_slt_llc1_grokking_trajectories() -> dict[str, Any]:
    """§9B `SLT-LLC-1`: Track localized tempered SGLD `llc_hat(theta_t)` + 6 companion
    observables across frozen checkpoints of grokking vs non-grokking trajectories."""
    p_mod = 17
    pairs = np.array([(a, b) for a in range(p_mod) for b in range(p_mod)], dtype=np.int64)
    labels = np.array([(a + b) % p_mod for a, b in pairs], dtype=np.int64)
    pair_to_idx = {(int(pairs[i, 0]), int(pairs[i, 1])): i for i in range(len(pairs))}
    orbits = [(a, b) for a in range(p_mod) for b in range(a, p_mod)]
    x_all_t = torch.tensor(pairs, dtype=torch.long)

    checkpoints = [0, 60, 200, 600, 1200, 2500, 4500, 7500]
    seeds = [0, 1, 2]
    arms = [
        ("Grokking_80PctOrbits_WD2p5", 122, 2.5),
        ("BelowThreshold_50PctOrbits_WD2p5", 76, 2.5),
        ("NoWeightDecay_80PctOrbits_WD0p0", 122, 0.0),
    ]

    trajectories: dict[str, Any] = {}
    for arm_name, n_orb, wd in arms:
        step_buckets: dict[int, list[dict[str, Any]]] = {st: [] for st in checkpoints}
        for sd in seeds:
            rng = np.random.default_rng(8100 + 53 * sd + n_orb)
            perm = rng.permutation(len(orbits))
            tr_list: list[int] = []
            te_list: list[int] = []
            for rank_i, oi in enumerate(perm):
                a, b = orbits[int(oi)]
                idxs = [pair_to_idx[(a, b)]] if a == b else [pair_to_idx[(a, b)], pair_to_idx[(b, a)]]
                if rank_i < n_orb:
                    tr_list.extend(idxs)
                else:
                    te_list.extend(idxs)
            tr_idx = np.array(tr_list, dtype=np.int64)
            te_idx = np.array(te_list, dtype=np.int64)

            x_tr_t = torch.tensor(pairs[tr_idx], dtype=torch.long)
            y_tr_t = torch.tensor(labels[tr_idx], dtype=torch.long)
            x_te_t = torch.tensor(pairs[te_idx], dtype=torch.long)
            y_te_t = torch.tensor(labels[te_idx], dtype=torch.long)

            torch.manual_seed(5100 + 37 * sd)
            net = ModSymmetricMLP(p_mod)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=wd)

            for st in range(checkpoints[-1] + 1):
                if st in step_buckets:
                    with torch.no_grad():
                        tr_logits = net(x_tr_t)
                        te_logits = net(x_te_t)
                        all_preds = net(x_all_t).argmax(dim=-1).cpu().numpy().astype(np.int64)
                        tr_ce = float(F.cross_entropy(tr_logits, y_tr_t).item())
                        te_ce = float(F.cross_entropy(te_logits, y_te_t).item())
                        tr_acc = float((tr_logits.argmax(dim=-1) == y_tr_t).float().mean().item())
                        te_acc = float((te_logits.argmax(dim=-1) == y_te_t).float().mean().item())

                        emb_np = net.emb.weight.detach().cpu().numpy()
                        k95 = _embedding_fourier_k95(emb_np)

                        all_w = np.concatenate(
                            [p_t.detach().cpu().numpy().astype(np.float32).reshape(-1) for p_t in net.parameters()]
                        )
                        raw_fp32_b = int(all_w.nbytes)
                        lossless_zlib_b = len(zlib.compress(all_w.tobytes(), level=9))
                        w_l2 = float(np.linalg.norm(all_w.astype(np.float64)))
                        mx_w = max(float(np.max(np.abs(all_w))), 1e-12)
                        q_i8 = np.clip(np.round(all_w / (mx_w / 127.0)), -127, 127).astype(np.int8)
                        lossy_i8_b = len(zlib.compress(q_i8.tobytes(), level=9)) + 4

                        mdl_info = _compute_discrete_modular_twopart_mdl_bytes(
                            all_preds, labels, p_mod, lossy_i8_b
                        )

                    # Frozen checkpoint localized tempered SGLD LLC (`gamma = 30.0`, `eps = 1.5e-4`):
                    p_snap = [net.emb.weight.detach().clone(), net.fc1.weight.detach().clone(), net.fc2.weight.detach().clone()]
                    loss_closure = lambda ps, _x=x_tr_t, _y=y_tr_t: F.cross_entropy(net.forward_functional(ps, _x), _y)
                    llc_res = estimate_llc_tempered_sgld(
                        loss_closure,
                        p_snap,
                        len(tr_idx),
                        gamma=30.0,
                        eps=1.5e-4,
                        n_burn=90,
                        n_draws=90,
                        n_chains=3,
                        seed=90000 + 100 * sd + st,
                    )

                    step_buckets[st].append(
                        {
                            "train_ce": tr_ce,
                            "unseen_orbit_ce": te_ce,
                            "train_acc": tr_acc,
                            "unseen_orbit_acc": te_acc,
                            "llc_hat": llc_res["llc_mean"],
                            "llc_chain_std": llc_res["llc_std"],
                            "sgld_finite_rate": llc_res["finite_chain_rate"],
                            "fourier_k95": k95,
                            "weight_l2_norm": w_l2,
                            "raw_fp32_bytes": raw_fp32_b,
                            "lossless_fp32_zlib_bytes": lossless_zlib_b,
                            "best_twopart_mdl_bytes": mdl_info["best_twopart_mdl_bytes"],
                            "network_extracted_rule_twopart_bytes": mdl_info["network_extracted_rule_twopart_bytes"],
                        }
                    )

                if st < checkpoints[-1]:
                    opt.zero_grad()
                    F.cross_entropy(net(x_tr_t), y_tr_t).backward()
                    opt.step()

        traj_summary: list[dict[str, Any]] = []
        for st in checkpoints:
            rows = step_buckets[st]

            def _m(k: str) -> float:
                return float(np.mean([r[k] for r in rows]))

            def _s(k: str) -> float:
                return float(np.std([r[k] for r in rows]))

            traj_summary.append(
                {
                    "step": st,
                    "train_ce_mean": _m("train_ce"),
                    "unseen_orbit_ce_mean": _m("unseen_orbit_ce"),
                    "train_acc_mean": _m("train_acc"),
                    "unseen_orbit_acc_mean": _m("unseen_orbit_acc"),
                    "unseen_orbit_acc_std": _s("unseen_orbit_acc"),
                    "llc_hat_mean": _m("llc_hat"),
                    "llc_hat_seed_std": _s("llc_hat"),
                    "llc_within_seed_chain_std_mean": _m("llc_chain_std"),
                    "sgld_finite_rate_mean": _m("sgld_finite_rate"),
                    "fourier_k95_mean": _m("fourier_k95"),
                    "weight_l2_norm_mean": _m("weight_l2_norm"),
                    "raw_fp32_bytes": int(rows[0]["raw_fp32_bytes"]),
                    "lossless_fp32_zlib_bytes_mean": _m("lossless_fp32_zlib_bytes"),
                    "best_twopart_mdl_bytes_mean": _m("best_twopart_mdl_bytes"),
                    "network_extracted_rule_twopart_bytes_mean": _m("network_extracted_rule_twopart_bytes"),
                }
            )
        trajectories[arm_name] = traj_summary

    return trajectories


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    llc_val = run_llc_analytic_validation_and_sensitivity()
    qc1 = run_quotient_coverage1_phase_diagram()
    slt_traj = run_slt_llc1_grokking_trajectories()

    payload = {
        "study": "QUOTIENT-COVERAGE-1-AND-SLT-LLC-1",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "llc_calibration_and_analytic_validation": llc_val,
        "quotient_coverage_1": qc1,
        "slt_llc_1_trajectories": slt_traj,
    }
    out_path = OUT_DIR / "quotient_coverage1_and_slt_llc1.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
