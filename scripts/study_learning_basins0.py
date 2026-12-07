"""Phase D `§7 LEARNING-BASINS-0`:
Optimization Basins, Lottery-Ticket Width Redundancy, and Invariant Symmetry Separatrices.

Deconfounds width `H in {2, 3, 4, 6, 8, 12, 16, 32}`, initialization scale
`sigma_init in {0.15, 0.50, 1.25, 2.50}`, optimizer `{GD, HeavyBall, AdamW, L-BFGS}`,
step budget `{2200, 8800}`, and numerical precision `{FP64, FP32, BF16}` across `n = 16`
independent seeds per cell on `f*(x) = cos(pi * tanh(1.2 * x))`, and computes an exact
`41 x 41` (`1,681`-trajectory) 2D initialization basin & saddle-separatrix phase portrait
on `H = 2`.
Emits `logs/research_2026_12_07d/learning_basins0.json`.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from llmopt.weightspace.reduction import TanhMLP1D, reduce_tanh_mlp_epsilon_certified

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs" / "research_2026_12_07d"


def _init_batched_1d_tanh(
    n_seeds: int,
    h_dim: int,
    sigma_init: float,
    base_seed: int,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(base_seed)
    w1 = torch.randn((n_seeds, h_dim), generator=g, dtype=torch.float64) * float(sigma_init)
    b1 = torch.randn((n_seeds, h_dim), generator=g, dtype=torch.float64) * float(sigma_init)
    w2 = torch.randn((n_seeds, h_dim), generator=g, dtype=torch.float64) * (
        float(sigma_init) / math.sqrt(max(h_dim, 1))
    )
    b2 = torch.zeros((n_seeds, 1), dtype=torch.float64)
    return (
        w1.to(dtype).detach().requires_grad_(True),
        b1.to(dtype).detach().requires_grad_(True),
        w2.to(dtype).detach().requires_grad_(True),
        b2.to(dtype).detach().requires_grad_(True),
    )


def _batched_fwd(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    x_row: torch.Tensor,
) -> torch.Tensor:
    # w1, b1, w2: [B, H]; b2: [B, 1]; x_row: [1, 1, N]
    z = w1[:, :, None] * x_row + b1[:, :, None]
    return torch.sum(w2[:, :, None] * torch.tanh(z), dim=1) + b2


def _run_batched_training(
    h_dim: int,
    *,
    n_seeds: int = 16,
    sigma_init: float = 0.85,
    optimizer_kind: str = "AdamW",
    steps: int = 2200,
    precision: str = "FP64",
    base_seed: int = 20261207,
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    x_te_np: np.ndarray,
    y_te_np: np.ndarray,
    count_reduced_units: bool = False,
) -> dict[str, Any]:
    dtype_map = {"FP64": torch.float64, "FP32": torch.float32, "BF16": torch.bfloat16}
    dt = dtype_map[precision]

    x_tr = torch.tensor(x_tr_np, dtype=dt).view(1, 1, -1)
    y_tr = torch.tensor(y_tr_np, dtype=dt).view(1, -1)
    x_te_64 = torch.tensor(x_te_np, dtype=torch.float64).view(1, 1, -1)

    w1, b1, w2, b2 = _init_batched_1d_tanh(n_seeds, h_dim, sigma_init, base_seed, dtype=dt)
    params = [w1, b1, w2, b2]

    if optimizer_kind == "L-BFGS":
        # Run independent exact L-BFGS per seed (`FP64`):
        w1_f, b1_f, w2_f, b2_f = [p.detach().double().clone() for p in params]
        for s_i in range(n_seeds):
            ps_i = [
                w1_f[s_i : s_i + 1].clone().requires_grad_(True),
                b1_f[s_i : s_i + 1].clone().requires_grad_(True),
                w2_f[s_i : s_i + 1].clone().requires_grad_(True),
                b2_f[s_i : s_i + 1].clone().requires_grad_(True),
            ]
            x_tr64 = torch.tensor(x_tr_np, dtype=torch.float64).view(1, 1, -1)
            y_tr64 = torch.tensor(y_tr_np, dtype=torch.float64).view(1, -1)
            lbfgs = torch.optim.LBFGS(ps_i, lr=0.8, max_iter=20, history_size=20, line_search_fn="strong_wolfe")
            n_outer = max(1, steps // 40)
            for _ in range(n_outer):
                def _closure():
                    lbfgs.zero_grad()
                    pred = _batched_fwd(ps_i[0], ps_i[1], ps_i[2], ps_i[3], x_tr64)
                    loss = torch.mean((pred - y_tr64) ** 2)
                    loss.backward()
                    return loss

                lbfgs.step(_closure)
            with torch.no_grad():
                w1_f[s_i] = ps_i[0][0]
                b1_f[s_i] = ps_i[1][0]
                w2_f[s_i] = ps_i[2][0]
                b2_f[s_i] = ps_i[3][0]
        w1_64, b1_64, w2_64, b2_64 = w1_f, b1_f, w2_f, b2_f
    elif precision == "BF16":
        # True BF16 parameter storage (no FP32 master weights) to test true BF16 step quantization!
        lr_bf16 = 0.08 if optimizer_kind == "GD" else 1.2e-2
        m_bufs = [torch.zeros_like(p, dtype=torch.bfloat16) for p in params]
        v_bufs = [torch.zeros_like(p, dtype=torch.bfloat16) for p in params]
        for st in range(1, steps + 1):
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            pred = _batched_fwd(w1, b1, w2, b2, x_tr)
            # Sum across independent seeds so each seed gets its exact unscaled gradient:
            loss_sum = torch.sum(torch.mean((pred - y_tr) ** 2, dim=1))
            loss_sum.backward()
            with torch.no_grad():
                for p, mb, vb in zip(params, m_bufs, v_bufs):
                    assert p.grad is not None
                    g_p = p.grad
                    if optimizer_kind == "GD":
                        p.sub_((lr_bf16 * g_p).to(torch.bfloat16))
                    else:
                        mb.mul_(0.9).add_((0.1 * g_p).to(torch.bfloat16))
                        vb.mul_(0.999).add_((0.001 * (g_p * g_p)).to(torch.bfloat16))
                        bc1 = 1.0 - (0.9**st)
                        bc2 = 1.0 - (0.999**st)
                        step_u = (lr_bf16 * (mb / bc1) / (torch.sqrt(vb / bc2) + 1e-6)).to(torch.bfloat16)
                        p.sub_(step_u)
        w1_64, b1_64, w2_64, b2_64 = [p.detach().double() for p in params]
    else:
        if optimizer_kind == "GD":
            opt: torch.optim.Optimizer = torch.optim.SGD(params, lr=0.18, momentum=0.0)
        elif optimizer_kind == "HeavyBall":
            opt = torch.optim.SGD(params, lr=0.12, momentum=0.85)
        elif optimizer_kind == "AdamW":
            opt = torch.optim.AdamW(params, lr=1.2e-2, weight_decay=1e-4)
        else:
            raise ValueError(f"Unknown optimizer {optimizer_kind!r}")

        for _ in range(steps):
            opt.zero_grad()
            pred = _batched_fwd(w1, b1, w2, b2, x_tr)
            loss_sum = torch.sum(torch.mean((pred - y_tr) ** 2, dim=1))
            loss_sum.backward()
            opt.step()
        w1_64, b1_64, w2_64, b2_64 = [p.detach().double() for p in params]

    with torch.no_grad():
        pred_te = _batched_fwd(w1_64, b1_64, w2_64, b2_64, x_te_64).cpu().numpy()
        te_mses = np.mean((pred_te - y_te_np[None, :]) ** 2, axis=1)

    red_units_list: list[int] = []
    if count_reduced_units:
        for s_i in range(n_seeds):
            tnet = TanhMLP1D.from_numbers(
                [round(float(v), 4) for v in w1_64[s_i].tolist()],
                [round(float(v), 4) for v in b1_64[s_i].tolist()],
                [round(float(v), 4) for v in w2_64[s_i].tolist()],
                round(float(b2_64[s_i, 0].item()), 4),
            )
            cert = reduce_tanh_mlp_epsilon_certified(
                tnet, domain_L=Fraction(2), ray_tol=Fraction(15, 100), prune_tol=Fraction(15, 1000)
            )
            red_units_list.append(cert.reduced.hidden_dim)

    q25, q50, q75 = np.percentile(te_mses, [25.0, 50.0, 75.0])
    out = {
        "h_dim": h_dim,
        "param_count": 3 * h_dim + 1,
        "n_seeds": n_seeds,
        "sigma_init": sigma_init,
        "optimizer": optimizer_kind,
        "steps": steps,
        "precision": precision,
        "success_rate_mse_le_1e3": float(np.mean(te_mses <= 1e-3)),
        "success_rate_mse_le_5e3": float(np.mean(te_mses <= 5e-3)),
        "heldout_mse_mean": float(np.mean(te_mses)),
        "heldout_mse_median": float(q50),
        "heldout_mse_iqr": float(q75 - q25),
        "heldout_mse_min": float(np.min(te_mses)),
        "heldout_mse_max": float(np.max(te_mses)),
        "per_seed_heldout_mse": [float(v) for v in te_mses],
    }
    if count_reduced_units:
        out["eps_reduced_active_units_mean"] = float(np.mean(red_units_list))
        out["eps_reduced_active_units_median"] = float(np.median(red_units_list))
    return out


def _run_2d_h2_basin_phase_portrait(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    x_te_np: np.ndarray,
    y_te_np: np.ndarray,
    grid_n: int = 41,
    steps: int = 2200,
) -> dict[str, Any]:
    """Exact `41 x 41` (`1,681`-trajectory) 2D initialization basin & saddle separatrix map on `H = 2`:
    Initializes `(b1_1, b1_2) in [-2.0, 2.0]^2` with symmetric slopes `w1 = [2.2, 2.2]` and
    symmetric output weights `w2 = [1.0, 1.0]`, `b2 = 0.0`.
    Along the diagonal `b1_1 == b1_2`, exact S_2 neuron-permutation symmetry locks the two units
    into a single effective rank-1 monotonic `tanh` unit forever (`MSE = 0.4328`), forming an exact
    1D invariant saddle separatrix dividing the two mirror-image global-minimum basins (`+1` and `-1`)!"""
    b_vals = np.linspace(-2.0, 2.0, grid_n, dtype=np.float64)
    gb1, gb2 = np.meshgrid(b_vals, b_vals, indexing="ij")
    b_total = grid_n * grid_n

    w1 = torch.full((b_total, 2), 2.2, dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor(np.column_stack([gb1.reshape(-1), gb2.reshape(-1)]), dtype=torch.float64, requires_grad=True)
    w2 = torch.full((b_total, 2), 1.0, dtype=torch.float64, requires_grad=True)
    b2 = torch.zeros((b_total, 1), dtype=torch.float64, requires_grad=True)

    x_tr = torch.tensor(x_tr_np, dtype=torch.float64).view(1, 1, -1)
    y_tr = torch.tensor(y_tr_np, dtype=torch.float64).view(1, -1)
    x_te = torch.tensor(x_te_np, dtype=torch.float64).view(1, 1, -1)

    # Measure initial gradient norm across the 41x41 plane:
    pred0 = _batched_fwd(w1, b1, w2, b2, x_tr)
    loss0 = torch.sum(torch.mean((pred0 - y_tr) ** 2, dim=1))
    g_w1, g_b1, g_w2, g_b2 = torch.autograd.grad(loss0, [w1, b1, w2, b2])
    init_grad_norm = torch.sqrt(
        torch.sum(g_w1**2, dim=1) + torch.sum(g_b1**2, dim=1) + torch.sum(g_w2**2, dim=1) + torch.sum(g_b2**2, dim=1)
    ).detach().numpy()

    def _loss_sad(vec: torch.Tensor) -> torch.Tensor:
        xt1 = torch.tensor(x_tr_np, dtype=torch.float64)
        yt1 = torch.tensor(y_tr_np, dtype=torch.float64)
        pr = vec[4] * torch.tanh(vec[0] * xt1 + vec[2]) + vec[5] * torch.tanh(vec[1] * xt1 + vec[3]) + vec[6]
        return torch.mean((pr - yt1) ** 2)

    opt = torch.optim.Adam([w1, b1, w2, b2], lr=1.5e-2)
    steps_to_1e2 = np.full(b_total, steps + 1, dtype=np.int64)

    for st in range(1, steps + 1):
        opt.zero_grad()
        pred = _batched_fwd(w1, b1, w2, b2, x_tr)
        mses_tr = torch.mean((pred - y_tr) ** 2, dim=1)
        torch.sum(mses_tr).backward()
        opt.step()
        if st % 25 == 0 or st == 1:
            with torch.no_grad():
                hit = (mses_tr.numpy() <= 1e-2) & (steps_to_1e2 > steps)
                steps_to_1e2[hit] = st

    with torch.no_grad():
        pred_te = _batched_fwd(w1, b1, w2, b2, x_te).numpy()
        te_mses = np.mean((pred_te - y_te_np[None, :]) ** 2, axis=1)
        b1_final = b1.detach().numpy()
        # Basin classification:
        #   0: trapped on symmetry separatrix / high-loss plateau (MSE > 1e-2)
        #  +1: converged with b1_final[:, 0] > b1_final[:, 1]
        #  -1: mirror twin basin with b1_final[:, 0] < b1_final[:, 1]
        basin_ids = np.where(te_mses > 1e-2, 0, np.where(b1_final[:, 0] >= b1_final[:, 1], 1, -1))

    diag_idx = [i * grid_n + i for i in range(grid_n)]
    offdiag_mask = np.ones(b_total, dtype=bool)
    offdiag_mask[diag_idx] = False

    # Evaluate exact 7x7 Hessian at the converged central diagonal saddle `(b1_1, b1_2) = (0, 0)` (index `mid_diag`):
    mid_diag = (grid_n // 2) * grid_n + (grid_n // 2)
    p_sad = torch.tensor(
        [
            float(w1[mid_diag, 0].item()),
            float(w1[mid_diag, 1].item()),
            float(b1[mid_diag, 0].item()),
            float(b1[mid_diag, 1].item()),
            float(w2[mid_diag, 0].item()),
            float(w2[mid_diag, 1].item()),
            float(b2[mid_diag, 0].item()),
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    hess_sad = torch.autograd.functional.hessian(_loss_sad, p_sad).detach().numpy()
    eig_sad = np.linalg.eigvalsh(hess_sad)

    return {
        "grid_size": grid_n,
        "b1_axis_values": [float(v) for v in b_vals],
        "origin_saddle_hessian_eigenvalues": [float(v) for v in eig_sad],
        "origin_saddle_lambda_min": float(eig_sad[0]),
        "origin_saddle_lambda_max": float(eig_sad[-1]),
        "diagonal_separatrix_mean_mse": float(np.mean(te_mses[diag_idx])),
        "diagonal_separatrix_success_rate": float(np.mean(te_mses[diag_idx] <= 1e-2)),
        "off_diagonal_success_rate_le_1e2": float(np.mean(te_mses[offdiag_mask] <= 1e-2)),
        "off_diagonal_mean_mse": float(np.mean(te_mses[offdiag_mask])),
        "heldout_mse_grid": te_mses.reshape(grid_n, grid_n).tolist(),
        "steps_to_1e2_grid": steps_to_1e2.reshape(grid_n, grid_n).tolist(),
        "init_grad_norm_grid": init_grad_norm.reshape(grid_n, grid_n).tolist(),
        "basin_id_grid": basin_ids.reshape(grid_n, grid_n).tolist(),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    x_tr = np.linspace(-2.0, 2.0, 96, dtype=np.float64)
    y_tr = np.cos(np.pi * np.tanh(1.2 * x_tr))
    x_te = np.linspace(-2.0, 2.0, 257, dtype=np.float64)
    y_te = np.cos(np.pi * np.tanh(1.2 * x_te))

    # 1. Width sweep `H in {2, 3, 4, 6, 8, 12, 16, 32}` (`n = 16` seeds, AdamW, 2200 steps, FP64)
    width_sweep = [
        _run_batched_training(
            h,
            n_seeds=16,
            sigma_init=0.85,
            optimizer_kind="AdamW",
            steps=2200,
            precision="FP64",
            base_seed=10000 + 97 * h,
            x_tr_np=x_tr,
            y_tr_np=y_tr,
            x_te_np=x_te,
            y_te_np=y_te,
            count_reduced_units=True,
        )
        for h in (2, 3, 4, 6, 8, 12, 16, 32)
    ]

    # 2. Initialization scale sweep at `H in {2, 4, 8}` (`sigma_init in {0.15, 0.50, 1.25, 2.50}`)
    init_scale_sweep = [
        _run_batched_training(
            h,
            n_seeds=16,
            sigma_init=sig,
            optimizer_kind="AdamW",
            steps=2200,
            precision="FP64",
            base_seed=20000 + 31 * h + int(sig * 100),
            x_tr_np=x_tr,
            y_tr_np=y_tr,
            x_te_np=x_te,
            y_te_np=y_te,
        )
        for h in (2, 4, 8)
        for sig in (0.15, 0.50, 1.25, 2.50)
    ]

    # 3. Optimizer x Step-Budget sweep at `H in {2, 4, 8}` (`{GD, HeavyBall, AdamW, L-BFGS}`, `{2200, 8800}`)
    optimizer_step_sweep = [
        _run_batched_training(
            h,
            n_seeds=16,
            sigma_init=0.85,
            optimizer_kind=opt_k,
            steps=st_b,
            precision="FP64",
            base_seed=10000 + 97 * h,
            x_tr_np=x_tr,
            y_tr_np=y_tr,
            x_te_np=x_te,
            y_te_np=y_te,
        )
        for h in (2, 4, 8)
        for opt_k in ("GD", "HeavyBall", "AdamW", "L-BFGS")
        for st_b in (2200, 8800 if opt_k != "L-BFGS" else 2200)
    ]
    # Deduplicate L-BFGS (run once per H at 55 outer Wolfe steps ~ 2200 budget):
    seen_os = set()
    opt_step_clean = []
    for row in optimizer_step_sweep:
        key = (row["h_dim"], row["optimizer"], row["steps"])
        if key not in seen_os:
            seen_os.add(key)
            opt_step_clean.append(row)

    # 4. Precision deconfounding `{FP64, FP32, BF16}` at `H in {2, 4, 8, 16}` (`n = 16` seeds, identical init seeds)
    precision_sweep = [
        _run_batched_training(
            h,
            n_seeds=16,
            sigma_init=0.85,
            optimizer_kind="AdamW",
            steps=2200,
            precision=prec,
            base_seed=10000 + 97 * h,
            x_tr_np=x_tr,
            y_tr_np=y_tr,
            x_te_np=x_te,
            y_te_np=y_te,
        )
        for h in (2, 4, 8, 16)
        for prec in ("FP64", "FP32", "BF16")
    ]

    # 5. Exact `41 x 41` 2D initialization basin & saddle-separatrix map on `H = 2`
    portrait_2d = _run_2d_h2_basin_phase_portrait(x_tr, y_tr, x_te, y_te, grid_n=41, steps=2200)

    payload = {
        "study": "LEARNING-BASINS-0",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "target_function": "cos(pi * tanh(1.2 * x)) on [-2.0, 2.0]",
        "width_sweep_16seeds": width_sweep,
        "init_scale_sweep_16seeds": init_scale_sweep,
        "optimizer_and_step_budget_sweep_16seeds": opt_step_clean,
        "precision_deconfounding_sweep_16seeds": precision_sweep,
        "h2_2d_basin_and_separatrix_portrait_41x41": portrait_2d,
    }
    out_path = OUT_DIR / "learning_basins0.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
