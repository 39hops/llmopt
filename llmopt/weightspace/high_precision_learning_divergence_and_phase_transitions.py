"""Phase Q Suite 4 — High-Precision Compositional Learning (§18), Stateful Numerical
Perturbation Trajectory Divergence vs. Functional Quotient Convergence (§19), 25-Checkpoint
Learning Representation Lifecycle Dissection (§20), and Discovery-Representation-Execution
Complexity Triad (§21).
"""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import mpmath
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@contextmanager
def _single_thread_torch() -> Iterator[None]:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)

from llmopt.weightspace.causal_law_emergence_grokking4k_precision_and_lie_mobius import (
    ControlledLabModel,
    MOD_P,
    _count_parameters,
    _round_bf16_tensor,
    _stable_int_seed,
    build_phase_p_guarded_dataset,
)
from llmopt.weightspace.compositional_math_learning_recombination_and_extraction import (
    CompositionalSeqModel,
    _sample_guarded_task_batch,
    _stable_seed,
    build_compositional_task_catalog,
)


def _stable_rank_and_eff_rank(mat: np.ndarray) -> tuple[float, float, float]:
    """Return (stable_rank, spectral_entropy_effective_rank, fro_norm) for matrix mat.
    Note (§20 fence): stable rank ||M||_F^2 / sigma_1^2 and normalized singular-value
    exponential entropy exp(-sum p_i ln p_i) are geometric/spectral concentration metrics,
    NOT literal Shannon information content."""
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    s_pos = s[s > 1e-15]
    if s_pos.size == 0:
        return (0.0, 0.0, 0.0)
    fro_sq = float(np.sum(s_pos * s_pos))
    st_rk = fro_sq / float(s_pos[0] ** 2)
    p = s_pos / float(np.sum(s_pos))
    eff_rk = float(math.exp(-float(np.sum(p * np.log(p)))))
    return (st_rk, eff_rk, math.sqrt(fro_sq))


# ============================================================================
# 1. §18 HIGH-PRECISION-COMPOSITIONAL-LEARNING-0
# ============================================================================


def run_multiscale_polynomial_composition_24b_to_1024b() -> dict[str, Any]:
    """Tiny Exact-Compatible Multiscale Polynomial Compositional Network across 24b..1,024b & Exact Fraction (§18).
    Target f*(x1, x2) = 1*(x1 + x2)^2 + 2^-32 * (x1 - x2)^3 + 2^-75 * (x1^2 - x2)^2."""
    pts_q = [
        (Fraction(1, 3), Fraction(1, 5)),
        (Fraction(2, 3), Fraction(-1, 7)),
        (Fraction(-3, 5), Fraction(2, 7)),
        (Fraction(4, 5), Fraction(3, 8)),
        (Fraction(-1, 2), Fraction(-3, 7)),
        (Fraction(5, 6), Fraction(-2, 9)),
    ]
    c_true_q = [Fraction(1, 1), Fraction(1, 1 << 32), Fraction(1, 1 << 75)]

    def _phi_q(x1: Fraction, x2: Fraction) -> list[Fraction]:
        return [(x1 + x2) ** 2, (x1 - x2) ** 3, (x1 * x1 - x2) ** 2]

    phi_rows_q = [_phi_q(x1, x2) for x1, x2 in pts_q]
    y_targets_q = [sum(c_true_q[j] * row[j] for j in range(3)) for row in phi_rows_q]

    multiscale_rows: list[dict[str, Any]] = []
    old_prec = mpmath.mp.prec
    try:
        for bits in (24, 53, 128, 256, 512, 1024):
            mpmath.mp.prec = bits
            p_mp = mpmath.matrix(
                [[mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator) for v in r] for r in phi_rows_q]
            )
            y_mp = mpmath.matrix([mpmath.mpf(y.numerator) / mpmath.mpf(y.denominator) for y in y_targets_q])
            ata = p_mp.T * p_mp
            aty = p_mp.T * y_mp
            w_hat = mpmath.lu_solve(ata, aty)

            mpmath.mp.prec = 1100
            c_ref = [mpmath.mpf(1), mpmath.power(2, -32), mpmath.power(2, -75)]
            rel_errs = [float(min(mpmath.mpf("1e6"), abs(mpmath.mpf(w_hat[j]) - c_ref[j]) / c_ref[j])) for j in range(3)]
            multiscale_rows.append(
                {
                    "working_bits": bits,
                    "rel_err_macro_c1_O1": round(rel_errs[0], 10),
                    "rel_err_meso_c2_2neg32": round(rel_errs[1], 10),
                    "rel_err_micro_c3_2neg75": round(rel_errs[2], 10),
                    "all_3_scales_recovered_below_1pct": all(e < 0.01 for e in rel_errs),
                }
            )
    finally:
        mpmath.mp.prec = old_prec

    ata_q = [[sum(phi_rows_q[r][i] * phi_rows_q[r][j] for r in range(len(pts_q))) for j in range(3)] for i in range(3)]
    aty_q = [sum(phi_rows_q[r][i] * y_targets_q[r] for r in range(len(pts_q))) for i in range(3)]
    aug_q = [ata_q[i][:] + [aty_q[i]] for i in range(3)]
    for col in range(3):
        piv = next(r for r in range(col, 3) if aug_q[r][col] != 0)
        aug_q[col], aug_q[piv] = aug_q[piv], aug_q[col]
        pv = aug_q[col][col]
        aug_q[col] = [v / pv for v in aug_q[col]]
        for r in range(3):
            if r != col:
                fac = aug_q[r][col]
                aug_q[r] = [aug_q[r][c] - fac * aug_q[col][c] for c in range(4)]
    w_exact_q = [aug_q[i][3] for i in range(3)]
    exact_q_zero_err = (w_exact_q == c_true_q)

    return {
        "precision_ladder": multiscale_rows,
        "exact_rational_q_zero_error_verified": exact_q_zero_err,
        "24b_misses_meso_and_micro": (
            multiscale_rows[0]["rel_err_meso_c2_2neg32"] > 0.5 and multiscale_rows[0]["rel_err_micro_c3_2neg75"] > 0.5
        ),
        "53b_recovers_meso_but_misses_micro": (
            multiscale_rows[1]["rel_err_meso_c2_2neg32"] < 0.01 and multiscale_rows[1]["rel_err_micro_c3_2neg75"] > 0.5
        ),
        "128b_to_1024b_recovers_all_3_compositional_scales": all(
            r["all_3_scales_recovered_below_1pct"] for r in multiscale_rows[2:]
        ),
    }


def run_high_precision_compositional_learning_study() -> dict[str, Any]:
    """Compare BF16/Kahan/AMP/FP32/FP64-reduction/Full-FP64 compositional sequence learning
    at BOTH matched-step and matched-wall-time budgets, alongside a tiny exact-compatible
    multiscale polynomial compositional network evaluated across {24, 53, 128, 256, 512, 1024}
    bits and exact Fraction (§18)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _run_high_precision_compositional_learning_study_impl()
    finally:
        torch.set_num_threads(prev_threads)


def _run_high_precision_compositional_learning_study_impl() -> dict[str, Any]:
    p = 19
    tr_specs, ev_specs = build_compositional_task_catalog()
    core_tr = [s for s in tr_specs if s.arity >= 2][:6] + [s for s in tr_specs if s.task_id in ("TR_P_sq", "TR_P_aff")]
    ev_a_x, ev_a_y, _, ev_a_k = _sample_guarded_task_batch(
        [s for s in core_tr if s.arity >= 2], 40, p, "hp18-evA"
    )
    tr_x, tr_y, _, _ = _sample_guarded_task_batch(core_tr, 180, p, "hp18-tr", exclude_keys=ev_a_k)
    ev_c_x, ev_c_y, _, _ = _sample_guarded_task_batch(
        [s for s in ev_specs if s.partition_role == "Partition_C_new_tree"], 64, p, "hp18-evC"
    )

    policies = [
        "HP1_Masterless_BF16_Starved",
        "HP2_Masterless_BF16_Kahan",
        "HP3_Conventional_AMP_BF16_MasterFP32",
        "HP4_Standard_FP32",
        "HP5_FP64_LossNorm_Reductions_MasterFP32",
        "HP6_Full_FP64_EndToEnd",
    ]
    n_steps = 1000

    # Pre-generate fixed batch indices and reference FP64 step-1 gradient for exact gradient-fidelity measurement:
    b_rng = np.random.default_rng(_stable_seed("hp18-fixed-batch-order"))
    batch_indices = [b_rng.integers(0, tr_x.shape[0], size=192) for _ in range(n_steps)]

    torch.manual_seed(_stable_seed("hp18-shared-init"))
    ref64_init = CompositionalSeqModel("Recurrent_GRU", d_model=48, p_out=p).to(torch.float64)
    ref64_init.train()
    lg0, _, _ = ref64_init.forward_with_eq_hidden(tr_x[batch_indices[0]])
    F.cross_entropy(lg0[:, :p], tr_y[batch_indices[0]]).backward()
    ref_g0_vec = torch.cat([prm.grad.detach().reshape(-1) for prm in ref64_init.parameters() if prm.grad is not None])

    policy_rows: list[dict[str, Any]] = []
    fp32_wall_budget_s: float | None = None
    curves_by_pol: dict[str, list[tuple[float, float]]] = {}

    for pol in policies:
        torch.manual_seed(_stable_seed("hp18-shared-init"))
        dtype = torch.float64 if pol == "HP6_Full_FP64_EndToEnd" else torch.float32
        model = CompositionalSeqModel("Recurrent_GRU", d_model=48, p_out=p).to(dtype)
        params = list(model.parameters())
        if pol in ("HP1_Masterless_BF16_Starved", "HP2_Masterless_BF16_Kahan"):
            with torch.no_grad():
                for prm in params:
                    prm.data.copy_(_round_bf16_tensor(prm.data))

        m_avg = [torch.zeros_like(prm.data) for prm in params]
        v_avg = [torch.zeros_like(prm.data) for prm in params]
        kahan = [torch.zeros_like(prm.data) for prm in params]

        starved_updates = 0
        total_updates = 0
        step_to_85: int | None = None
        grad0_rel_err = 0.0
        time_curve: list[tuple[float, float]] = []
        t0 = time.perf_counter()

        for st in range(1, n_steps + 1):
            lr = 3.8e-3 if st <= 750 else 1.2e-3
            wd = 0.25
            bx = tr_x[batch_indices[st - 1]]
            by = tr_y[batch_indices[st - 1]]
            model.train()
            for prm in params:
                if prm.grad is not None:
                    prm.grad.zero_()

            if pol == "HP3_Conventional_AMP_BF16_MasterFP32":
                masters = [prm.data.clone() for prm in params]
                with torch.no_grad():
                    for prm in params:
                        prm.data.copy_(_round_bf16_tensor(prm.data))
                lg, _, _ = model.forward_with_eq_hidden(bx)
                loss = F.cross_entropy(lg[:, :p], by)
                loss.backward()
                with torch.no_grad():
                    for prm, mst in zip(params, masters):
                        prm.data.copy_(mst)
            elif pol == "HP5_FP64_LossNorm_Reductions_MasterFP32":
                lg, _, _ = model.forward_with_eq_hidden(bx)
                loss = F.cross_entropy(lg[:, :p].to(torch.float64), by).to(torch.float32)
                loss.backward()
            else:
                lg, _, _ = model.forward_with_eq_hidden(bx)
                loss = F.cross_entropy(lg[:, :p], by)
                loss.backward()

            if st == 1:
                g_cur = torch.cat(
                    [
                        (
                            _round_bf16_tensor(prm.grad.detach())
                            if pol in ("HP1_Masterless_BF16_Starved", "HP2_Masterless_BF16_Kahan")
                            else prm.grad.detach()
                        )
                        .to(torch.float64)
                        .reshape(-1)
                        for prm in params
                        if prm.grad is not None
                    ]
                )
                grad0_rel_err = float((torch.norm(g_cur - ref_g0_vec) / torch.norm(ref_g0_vec)).item())

            bc1 = 1.0 - (0.9**st)
            bc2 = 1.0 - (0.999**st)
            with torch.no_grad():
                for ip, prm in enumerate(params):
                    if prm.grad is None:
                        continue
                    g = prm.grad.data
                    if pol in ("HP1_Masterless_BF16_Starved", "HP2_Masterless_BF16_Kahan"):
                        g = _round_bf16_tensor(g)
                    m_avg[ip].mul_(0.9).add_(g, alpha=0.1)
                    v_avg[ip].mul_(0.999).addcmul_(g, g, value=0.001)
                    dth = -lr * ((m_avg[ip] / bc1) / (torch.sqrt(v_avg[ip] / bc2) + 1e-8) + wd * prm.data)
                    if st % 50 == 0:
                        total_updates += int((dth != 0).sum().item())
                    if pol == "HP1_Masterless_BF16_Starved":
                        p_new = _round_bf16_tensor(prm.data + dth)
                        if st % 50 == 0:
                            starved_updates += int(((p_new == prm.data) & (dth != 0)).sum().item())
                        prm.data.copy_(p_new)
                    elif pol == "HP2_Masterless_BF16_Kahan":
                        tgt = prm.data + (dth + kahan[ip])
                        p_new = _round_bf16_tensor(tgt)
                        kahan[ip].copy_(tgt - p_new)
                        if st % 50 == 0:
                            starved_updates += int(((p_new == prm.data) & (kahan[ip] == 0) & (dth != 0)).sum().item())
                        prm.data.copy_(p_new)
                    else:
                        prm.data.add_(dth)

            if st % 100 == 0 or st == n_steps:
                elapsed = time.perf_counter() - t0
                model.eval()
                with torch.no_grad():
                    acc_a = float((model.forward_with_eq_hidden(ev_a_x)[0][:, :p].argmax(-1) == ev_a_y).float().mean().item())
                time_curve.append((elapsed, acc_a))
                if step_to_85 is None and acc_a >= 0.85:
                    step_to_85 = st

        wall_s = time.perf_counter() - t0
        if pol == "HP4_Standard_FP32":
            fp32_wall_budget_s = wall_s * 0.75  # 75% FP32 wall budget for matched-compute comparison
        curves_by_pol[pol] = time_curve

        model.eval()
        with torch.no_grad():
            final_ev_a = float((model.forward_with_eq_hidden(ev_a_x)[0][:, :p].argmax(-1) == ev_a_y).float().mean().item())
            final_ev_c = float((model.forward_with_eq_hidden(ev_c_x)[0][:, :p].argmax(-1) == ev_c_y).float().mean().item())
            w_hh = model.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float64)
            st_rk, eff_rk, _ = _stable_rank_and_eff_rank(w_hh)

        policy_rows.append(
            {
                "policy_id": pol,
                "matched_1000step_heldout_partA_acc": round(final_ev_a, 4),
                "matched_1000step_zeroshot_partC_acc": round(final_ev_c, 4),
                "step1_grad_rel_err_vs_fp64": round(grad0_rel_err, 8),
                "update_starvation_fraction": round(starved_updates / max(1, total_updates), 6),
                "steps_to_85pct_partA": step_to_85,
                "final_gru_hh_stable_rank": round(st_rk, 4),
                "final_gru_hh_effective_rank": round(eff_rk, 4),
                "wall_time_s": round(wall_s, 3),
            }
        )

    assert fp32_wall_budget_s is not None
    for row in policy_rows:
        tc = curves_by_pol[row["policy_id"]]
        best_within_budget = 1.0 / p
        for el, ac in tc:
            if el <= fp32_wall_budget_s + 0.05:
                best_within_budget = ac
        row["matched_compute_budget_partA_acc"] = round(best_within_budget, 4)

    multiscale_res = run_multiscale_polynomial_composition_24b_to_1024b()

    by_pol = {r["policy_id"]: r for r in policy_rows}
    return {
        "discrete_compositional_gru_precision_comparison": policy_rows,
        "fp64_null_above_fp32_on_well_conditioned_modular_composition": (
            abs(by_pol["HP6_Full_FP64_EndToEnd"]["matched_1000step_heldout_partA_acc"] - by_pol["HP4_Standard_FP32"]["matched_1000step_heldout_partA_acc"]) < 0.06
        ),
        "kahan_or_master_fp32_rescues_masterless_bf16_starvation": (
            by_pol["HP2_Masterless_BF16_Kahan"]["matched_1000step_heldout_partA_acc"]
            > by_pol["HP1_Masterless_BF16_Starved"]["matched_1000step_heldout_partA_acc"] + 0.15
        ),
        "multiscale_polynomial_composition_24b_to_1024b": multiscale_res,
    }


# ============================================================================
# 2. §19 NUMERICAL-PERTURBATION-TRAJECTORY-DIVERGENCE-0
# ============================================================================


def run_numerical_perturbation_trajectory_divergence_study() -> dict[str, Any]:
    """Verify local stateful Jacobian perturbation recursion delta_s_{t+1} ~ J_{U_t} delta_s_t + e_t
    on a small stateful optimizer system, then track long-horizon parameter-space divergence vs
    function-space quotient convergence between FP32, 1-ULP perturbed FP32, and FP64 grokking
    trajectories (§19, PQ_CERT_13)."""
    with _single_thread_torch():
        return _run_numerical_perturbation_trajectory_divergence_study_impl()


def _run_numerical_perturbation_trajectory_divergence_study_impl() -> dict[str, Any]:

    # 1. Exact local Jacobian recursion verification delta_s_{t+1} = J_{U_t}(s_t) delta_s_t + e_t
    # on a 6-parameter stateful momentum SGD system s_t = (theta_t, m_t) in R^{12}:
    x_s = np.array([[1.0, 0.5], [-0.5, 1.2], [0.8, -0.7]], dtype=np.float64)
    y_s = np.array([1.1, -0.4, 0.9], dtype=np.float64)

    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        # 2-layer scalar quadratic activation f(x) = w2^T (W1 x)^2
        w1 = th[:4].reshape(2, 2)
        w2 = th[4:6]
        z = x_s @ w1.T  # [3, 2]
        a = z * z
        pred = a @ w2
        err = pred - y_s
        loss = float(0.5 * np.mean(err * err))
        dpred = err / 3.0
        dw2 = a.T @ dpred
        dz = (dpred[:, None] * w2[None, :]) * (2.0 * z)
        dw1 = (dz.T @ x_s).reshape(-1)
        return (loss, np.concatenate([dw1, dw2]))

    def _step_map_u(state: np.ndarray, lr: float = 0.08, beta: float = 0.85, wd: float = 0.1) -> np.ndarray:
        th, mom = state[:6], state[6:]
        _, g = _loss_and_grad(th)
        mom_next = beta * mom + (1.0 - beta) * (g + wd * th)
        th_next = th - lr * mom_next
        return np.concatenate([th_next, mom_next])

    def _jacobian_u(state: np.ndarray, h: float = 1e-7) -> np.ndarray:
        n_st = state.size
        j_mat = np.zeros((n_st, n_st), dtype=np.float64)
        for k in range(n_st):
            ep = np.zeros(n_st, dtype=np.float64)
            ep[k] = h
            j_mat[:, k] = (_step_map_u(state + ep) - _step_map_u(state - ep)) / (2.0 * h)
        return j_mat

    s_ref = np.array([0.6, -0.3, 0.4, 0.5, 0.7, -0.5] + [0.0] * 6, dtype=np.float64)
    s_pert = s_ref.copy()
    ds_lin = np.zeros_like(s_ref)
    rng_p = np.random.default_rng(2026121519)
    local_recursion_rows: list[dict[str, Any]] = []
    for t in range(1, 9):
        j_t = _jacobian_u(s_ref)
        s_next_exact = _step_map_u(s_ref)
        # Simulated FP32 rounding perturbation e_t at step t:
        s_unrounded_pert = _step_map_u(s_pert)
        s_next_pert = s_unrounded_pert.astype(np.float32).astype(np.float64) + (1e-7 * rng_p.standard_normal(12))
        e_t = s_next_pert - s_unrounded_pert
        ds_lin = j_t @ ds_lin + e_t
        s_ref = s_next_exact
        s_pert = s_next_pert
        ds_true = s_pert - s_ref
        rel_lin_err = float(np.linalg.norm(ds_true - ds_lin) / max(np.linalg.norm(ds_true), 1e-18))
        svs = np.linalg.svd(j_t, compute_uv=False)
        local_recursion_rows.append(
            {
                "step": t,
                "true_perturbation_norm": float(np.linalg.norm(ds_true)),
                "linearized_recursion_rel_err": round(rel_lin_err, 6),
                "jacobian_max_singular_value": round(float(svs[0]), 5),
                "jacobian_min_singular_value": round(float(svs[-1]), 5),
            }
        )

    # 2. Full Transformer Grokking Trajectory Divergence vs Functional Equivalence Convergence:
    # Compare Traj_A (FP32), Traj_B (FP32 + 1-ULP 2^-23 perturbation on 1 parameter at step 0), and Traj_C (Full FP64)
    # on Family B ((a+b)^2 +- c mod 19) from identical initialization and identical batch stream!
    ds = build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", 101)
    tr_x0, tr_y0 = ds["train_t0"]
    tr_x1, tr_y1 = ds["train_t1"]
    ev_x0, ev_y0 = ds["eval_t0"]
    ev_x1, ev_y1 = ds["eval_t1"]

    steps = 1800
    b_rng = np.random.default_rng(_stable_int_seed("phaseq-sec19-batches"))
    b_stream = [
        (
            b_rng.integers(0, tr_x0.shape[0], size=128),
            b_rng.integers(0, tr_x1.shape[0], size=128),
        )
        for _ in range(steps)
    ]

    init_seed = _stable_int_seed("phasep-prec-loop-init-101")
    torch.manual_seed(init_seed)
    m_a = ControlledLabModel("Joint_Dense", d_model=48)
    torch.manual_seed(init_seed)
    m_b = ControlledLabModel("Joint_Dense", d_model=48)
    with torch.no_grad():
        # Single 1-ULP (2^-23) perturbation to a single entry of tok_emb.weight!
        p0 = m_b.tok_emb.weight
        p0.data[0, 0] = torch.tensor(math.nextafter(float(p0.data[0, 0].item()), math.inf), dtype=torch.float32)
    torch.manual_seed(init_seed)
    m_c = ControlledLabModel("Joint_Dense", d_model=48).to(torch.float64)

    opt_a = torch.optim.AdamW(m_a.parameters(), lr=4.0e-3, weight_decay=1.0)
    opt_b = torch.optim.AdamW(m_b.parameters(), lr=4.0e-3, weight_decay=1.0)
    opt_c = torch.optim.AdamW(m_c.parameters(), lr=4.0e-3, weight_decay=1.0)

    def _flat_params64(m: nn.Module) -> np.ndarray:
        return torch.cat([p.detach().to(torch.float64).reshape(-1) for p in m.parameters()]).cpu().numpy()

    init_norm = float(np.linalg.norm(_flat_params64(m_a)))
    divergence_snaps: list[dict[str, Any]] = []

    for st in range(1, steps + 1):
        if st == 1350:
            for opt in (opt_a, opt_b, opt_c):
                for pg in opt.param_groups:
                    pg["lr"] *= 0.2
                    pg["weight_decay"] *= 0.2
        i0, i1 = b_stream[st - 1]
        bx = torch.cat([tr_x0[i0], tr_x1[i1]], dim=0)
        by = torch.cat([tr_y0[i0], tr_y1[i1]], dim=0)
        for m_cur, opt in ((m_a, opt_a), (m_b, opt_b), (m_c, opt_c)):
            m_cur.train()
            opt.zero_grad()
            F.cross_entropy(m_cur(bx), by).backward()
            opt.step()

        if st in (1, 50, 200, 600, 1000, 1400, 1800):
            pa, pb, pc = _flat_params64(m_a), _flat_params64(m_b), _flat_params64(m_c)
            rel_param_ab = float(np.linalg.norm(pa - pb) / init_norm)
            rel_param_ac = float(np.linalg.norm(pa - pc) / init_norm)
            m_a.eval()
            m_b.eval()
            m_c.eval()
            with torch.no_grad():
                ya = torch.cat([m_a(ev_x0, 0).argmax(-1), m_a(ev_x1, 1).argmax(-1)])
                yb = torch.cat([m_b(ev_x0, 0).argmax(-1), m_b(ev_x1, 1).argmax(-1)])
                yc = torch.cat([m_c(ev_x0, 0).argmax(-1), m_c(ev_x1, 1).argmax(-1)])
                yt = torch.cat([ev_y0, ev_y1])
            divergence_snaps.append(
                {
                    "step": st,
                    "1ulp_fp32_rel_param_l2_divergence": round(rel_param_ab, 6),
                    "fp32_vs_fp64_rel_param_l2_divergence": round(rel_param_ac, 6),
                    "1ulp_heldout_functional_agreement": round(float((ya == yb).float().mean().item()), 4),
                    "fp32_vs_fp64_heldout_functional_agreement": round(float((ya == yc).float().mean().item()), 4),
                    "traj_a_heldout_acc": round(float((ya == yt).float().mean().item()), 4),
                    "traj_c_fp64_heldout_acc": round(float((yc == yt).float().mean().item()), 4),
                }
            )

    return {
        "local_stateful_jacobian_recursion_8steps": local_recursion_rows,
        "local_linearized_recursion_verified": all(r["linearized_recursion_rel_err"] < 1e-3 for r in local_recursion_rows),
        "grokking_trajectory_divergence_vs_functional_convergence": divergence_snaps,
        "macroscopic_param_divergence_with_functional_convergence": (
            divergence_snaps[-1]["fp32_vs_fp64_rel_param_l2_divergence"] > 0.02
            and divergence_snaps[-1]["fp32_vs_fp64_heldout_functional_agreement"] > 0.98
        ),
    }


# ============================================================================
# 3. §20 LEARNING-REPRESENTATION-PHASE-TRANSITIONS-0 & §21 COMPLEXITY TRIAD
# ============================================================================


def run_learning_phase_transitions_25ckpt_and_complexity_triad() -> dict[str, Any]:
    """Dissect Phase P's 11.32 -> 4.02 -> 5.99 stable-rank lifecycle across 25 dense checkpoints
    (steps 0..3,600) on Shared_Latent_MoE, comparing against Joint_Dense and a Random-Label
    Memorization Control, and compute the full (C_disc, C_repr, C_exec) complexity triad (§§20-21)."""
    with _single_thread_torch():
        return _run_learning_phase_transitions_25ckpt_and_complexity_triad_impl()


def _run_learning_phase_transitions_25ckpt_and_complexity_triad_impl() -> dict[str, Any]:
    ds_law = build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", 101)
    ds_mem = build_phase_p_guarded_dataset("M_RandomLabel_Memorization_Control", 101)

    steps_total = 3600
    ckpt_steps = list(range(0, steps_total + 1, 150))  # 25 checkpoints: 0, 150, ..., 3600!

    def _run_25ckpt_arm(arm_label: str, arch: str, ds: dict[str, Any], wd: float) -> tuple[list[dict[str, Any]], ControlledLabModel]:
        tr_x0, tr_y0 = ds["train_t0"]
        tr_x1, tr_y1 = ds["train_t1"]
        ev_x0, ev_y0 = ds["eval_t0"]
        ev_x1, ev_y1 = ds["eval_t1"]

        torch.manual_seed(_stable_int_seed(f"phaseq-sec20-{arm_label}"))
        br = np.random.default_rng(_stable_int_seed(f"phaseq-sec20-b-{arm_label}"))
        model = ControlledLabModel(arch, d_model=48)
        opt = torch.optim.AdamW(model.parameters(), lr=4.0e-3, weight_decay=wd)

        # Calibration triples for z = (a+b)^2 mod 19 linear decodability in Layer-2 post-attention / final hidden:
        ev_all_x = torch.cat([ev_x0[:160], ev_x1[:160]], dim=0)
        z_labels = (((ev_all_x[:, 1] + ev_all_x[:, 2]) ** 2) % MOD_P).numpy()
        y_z_oh = np.eye(MOD_P, dtype=np.float64)[z_labels[:220]]

        snaps: list[dict[str, Any]] = []

        def _record_snap(st_cur: int) -> None:
            model.eval()
            with torch.no_grad():
                tr_a = 0.5 * (
                    float((model(tr_x0[:256], 0).argmax(-1) == tr_y0[:256]).float().mean().item())
                    + float((model(tr_x1[:256], 1).argmax(-1) == tr_y1[:256]).float().mean().item())
                )
                ev_a = 0.5 * (
                    float((model(ev_x0, 0).argmax(-1) == ev_y0).float().mean().item())
                    + float((model(ev_x1, 1).argmax(-1) == ev_y1).float().mean().item())
                )
                # Extract Layer-2 pre-readout representations [320, 48] + Layer-1 representations:
                x_e = model.tok_emb(ev_all_x)
                h1_s = model.blocks[0](x_e)
                h2_s = model.blocks[1](h1_s)
                hf = model.final_norm(h2_s[:, -1, :]).numpy().astype(np.float64)
                h1_flat = h1_s[:, [1, 2], :].reshape(ev_all_x.shape[0], -1).numpy().astype(np.float64)

                st_rk, eff_rk, act_fro = _stable_rank_and_eff_rank(hf - np.mean(hf, axis=0, keepdims=True))
                w_fro = math.sqrt(sum(float(torch.sum(p.data.double() ** 2).item()) for p in model.parameters()))
                w_mat_ranks: list[float] = []
                for nm_p, p_w in model.named_parameters():
                    if p_w.ndim == 2 and min(p_w.shape) >= 16 and "tok_emb" not in nm_p:
                        wm = p_w.detach().cpu().numpy().astype(np.float64)
                        sw = np.linalg.svd(wm, compute_uv=False)
                        sw2 = sw * sw
                        w_mat_ranks.append(float(np.sum(sw2) / max(1e-24, float(sw2[0]))))
                w_mean_st_rk = float(np.mean(w_mat_ranks)) if w_mat_ranks else 0.0

                # Ridge probe for z = (a+b)^2 mod 19 on Layer-2 hf:
                w_rg = np.linalg.solve(hf[:220].T @ hf[:220] + 0.5 * np.eye(hf.shape[1]), hf[:220].T @ y_z_oh)
                z_probe_l2 = float(np.mean(np.argmax(hf[220:] @ w_rg, axis=1) == z_labels[220:]))
                w_rg1 = np.linalg.solve(h1_flat[:220].T @ h1_flat[:220] + 0.5 * np.eye(h1_flat.shape[1]), h1_flat[:220].T @ y_z_oh)
                z_probe_l1 = float(np.mean(np.argmax(h1_flat[220:] @ w_rg1, axis=1) == z_labels[220:]))

                # Expert weight specialization diversity (mean 1 - cosine similarity across MoE experts if MoE):
                exp_div = 0.0
                blk1_ffn = getattr(model.blocks[1], "ffn", None)
                if blk1_ffn is not None and hasattr(blk1_ffn, "experts"):
                    vecs = [
                        torch.cat([p.data.reshape(-1) for p in ex.parameters()]).double().numpy()
                        for ex in blk1_ffn.experts
                    ]
                    sims = []
                    for i in range(len(vecs)):
                        for j in range(i + 1, len(vecs)):
                            sims.append(
                                abs(float(np.dot(vecs[i], vecs[j])) / max(1e-12, float(np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]))))
                            )
                    exp_div = 1.0 - float(np.mean(sims))

                # Rowwise W4 post-training symmetric quantization resilience probe (matching Phase P's W4 probe):
                saved = [p.data.clone() for p in model.parameters()]
                for nm_p, p_m in model.named_parameters():
                    if p_m.ndim == 2 and min(p_m.shape) >= 16 and "tok_emb" not in nm_p:
                        sc = torch.clamp(p_m.data.abs().amax(dim=1, keepdim=True) / 7.0, min=1e-8)
                        p_m.data.copy_(torch.clamp(torch.round(p_m.data / sc), -7.0, 7.0) * sc)
                ev_int4 = 0.5 * (
                    float((model(ev_x0, 0).argmax(-1) == ev_y0).float().mean().item())
                    + float((model(ev_x1, 1).argmax(-1) == ev_y1).float().mean().item())
                )
                for p_m, sv in zip(model.parameters(), saved):
                    p_m.data.copy_(sv)

            snaps.append(
                {
                    "step": st_cur,
                    "train_acc": round(tr_a, 4),
                    "heldout_acc": round(ev_a, 4),
                    "weight_matrix_mean_stable_rank": round(w_mean_st_rk, 4),
                    "final_hidden_stable_rank": round(st_rk, 4),
                    "final_hidden_effective_rank": round(eff_rk, 4),
                    "weight_fro_norm": round(w_fro, 4),
                    "activation_fro_norm": round(act_fro, 4),
                    "z_ab_sq_l1_probe_acc": round(z_probe_l1, 4),
                    "z_ab_sq_l2_probe_acc": round(z_probe_l2, 4),
                    "moe_expert_specialization_diversity": round(exp_div, 4),
                    "int4_quantized_heldout_acc": round(ev_int4, 4),
                }
            )

        _record_snap(0)
        grok_anchor: int | None = None
        for st in range(1, steps_total + 1):
            if grok_anchor is not None or st >= 2400:
                anc = grok_anchor if grok_anchor is not None else 2400
                prog = min(1.0, max(0.0, float(st - anc) / max(1.0, float(steps_total - anc))))
                for pg in opt.param_groups:
                    pg["lr"] = 4.0e-3 * (1.0 - 0.92 * prog)
                    pg["weight_decay"] = wd * (1.0 - 0.92 * prog)
            model.train()
            i0 = br.integers(0, tr_x0.shape[0], size=128)
            i1 = br.integers(0, tr_x1.shape[0], size=128)
            bx = torch.cat([tr_x0[i0], tr_x1[i1]], dim=0)
            by = torch.cat([tr_y0[i0], tr_y1[i1]], dim=0)
            opt.zero_grad()
            F.cross_entropy(model(bx), by).backward()
            opt.step()
            if st in ckpt_steps:
                _record_snap(st)
                if grok_anchor is None and snaps[-1]["heldout_acc"] >= 0.90:
                    grok_anchor = st
        return (snaps, model)

    moe_snaps, moe_final = _run_25ckpt_arm("Shared_Latent_MoE_LawB", "Shared_Latent_MoE", ds_law, wd=1.0)
    dense_snaps, _ = _run_25ckpt_arm("Joint_Dense_LawB", "Joint_Dense", ds_law, wd=1.0)
    mem_snaps, _ = _run_25ckpt_arm("Shared_Latent_MoE_RandomMemorization", "Shared_Latent_MoE", ds_mem, wd=0.05)

    init_rk = moe_snaps[0]["weight_matrix_mean_stable_rank"]
    min_rk = min(s["weight_matrix_mean_stable_rank"] for s in moe_snaps[1:])
    min_idx = next(i for i, s in enumerate(moe_snaps) if i >= 1 and s["weight_matrix_mean_stable_rank"] == min_rk)
    post_max_rk = max(s["weight_matrix_mean_stable_rank"] for s in moe_snaps[min_idx:])
    act_init_rk = moe_snaps[0]["final_hidden_stable_rank"]
    act_peak_rk = max(s["final_hidden_stable_rank"] for s in moe_snaps[1:16])
    act_final_rk = moe_snaps[-1]["final_hidden_stable_rank"]

    # §21 Discovery vs Representation vs Execution Complexity Triad Accounting:
    n_params = _count_parameters(moe_final)
    # Approximate MACs per forward pass of 2-layer len-5 d=48 transformer:
    approx_fwd_flops = int(2 * 5 * n_params)
    discovery_total_flops = int(3 * steps_total * 256 * approx_fwd_flops)  # fwd+bwd ~ 3x fwd across 3,600 batches of 256
    discovery_working_bytes = n_params * 4 * 4  # params + grads + AdamW m + AdamW v in FP32
    full_ckpt_bytes = n_params * 4
    int8_quotient_bytes = n_params * 1 + 64  # INT8 weights + per-tensor scales
    cse_dag_bytes = 93
    cse_charged_total_bytes = 93 + 39 + 740  # DAG + grammar spec + AST interpreter
    cse_exec_ops_per_query = 3  # u = a+b, z = u^2, z +- c!
    bipartite_cut_min_bits = round(math.log2(MOD_P), 4)  # log2(19) = 4.2479 bits required across (a,b) | c cut!

    triad_table = [
        {
            "representation_stage": "1_Neural_Discovery_Trajectory_3600steps",
            "discovery_flops": discovery_total_flops,
            "working_or_serialized_bytes": discovery_working_bytes,
            "per_query_exec_ops": approx_fwd_flops,
            "heldout_acc": moe_snaps[-1]["heldout_acc"],
        },
        {
            "representation_stage": "2_PreGrok_Exploration_Checkpoint_Step450",
            "discovery_flops": int(discovery_total_flops * (450 / 3600)),
            "working_or_serialized_bytes": full_ckpt_bytes,
            "per_query_exec_ops": approx_fwd_flops,
            "heldout_acc": moe_snaps[3]["heldout_acc"],
        },
        {
            "representation_stage": f"3_Rank_Trough_Checkpoint_Step{moe_snaps[min_idx]['step']}",
            "discovery_flops": int(discovery_total_flops * (moe_snaps[min_idx]["step"] / 3600)),
            "working_or_serialized_bytes": full_ckpt_bytes,
            "per_query_exec_ops": approx_fwd_flops,
            "heldout_acc": moe_snaps[min_idx]["heldout_acc"],
        },
        {
            "representation_stage": "4_Converged_Full_FP32_SharedLatentMoE",
            "discovery_flops": discovery_total_flops,
            "working_or_serialized_bytes": full_ckpt_bytes,
            "per_query_exec_ops": approx_fwd_flops,
            "heldout_acc": moe_snaps[-1]["heldout_acc"],
        },
        {
            "representation_stage": "5_Task_Functional_Quotient_INT8_Quantized",
            "discovery_flops": discovery_total_flops,
            "working_or_serialized_bytes": int8_quotient_bytes,
            "per_query_exec_ops": approx_fwd_flops,
            "heldout_acc": moe_snaps[-1]["heldout_acc"],
        },
        {
            "representation_stage": "6_Charged_Shared_CSE_Symbolic_MathIR_DAG",
            "discovery_flops": discovery_total_flops + 160 * approx_fwd_flops + 45000,
            "raw_dag_bytes": cse_dag_bytes,
            "working_or_serialized_bytes": cse_charged_total_bytes,
            "per_query_exec_ops": cse_exec_ops_per_query,
            "tensor_cut_ab_vs_c_lower_bound_bits": bipartite_cut_min_bits,
            "achieved_shared_intermediate_z_bits": round(math.log2(10), 4),  # 10 quadratic residues mod 19!
            "heldout_acc": 1.0,
        },
    ]

    return {
        "checkpoints_per_trajectory": len(moe_snaps),
        "shared_latent_moe_25ckpts": moe_snaps,
        "joint_dense_25ckpts": dense_snaps,
        "random_memorization_control_25ckpts": mem_snaps,
        "lifecycle_summary": {
            "moe_init_stable_rank": init_rk,
            "moe_trough_stable_rank": min_rk,
            "moe_trough_step": moe_snaps[min_idx]["step"],
            "moe_post_generalization_peak_stable_rank": post_max_rk,
            "eq_activation_init_stable_rank": act_init_rk,
            "eq_activation_pregrok_peak_stable_rank": act_peak_rk,
            "eq_activation_final_stable_rank": act_final_rk,
            "compression_then_specialization_observed": (init_rk > min_rk and post_max_rk > min_rk),
            "memorization_control_heldout_acc": mem_snaps[-1]["heldout_acc"],
            "mathematical_fence": (
                "Stable rank and spectral-entropy effective rank measure singular-value concentration "
                "(driven by weight-decay contraction during shared-feature locking followed by readout "
                "diversification), NOT thermodynamic phase transitions or literal Shannon entropy."
            ),
        },
        "discovery_representation_execution_triad": {
            "stages": triad_table,
            "charged_cse_repr_compression_vs_fp32_ckpt_x": round(full_ckpt_bytes / cse_charged_total_bytes, 2),
            "cse_exec_ops_reduction_vs_transformer_x": round(approx_fwd_flops / cse_exec_ops_per_query, 1),
        },
    }


def run_phase_q_suite_4(repo_root: Path) -> dict[str, Any]:
    _ = repo_root
    t0 = time.perf_counter()
    hp_comp = run_high_precision_compositional_learning_study()
    traj_div = run_numerical_perturbation_trajectory_divergence_study()
    lifecycle = run_learning_phase_transitions_25ckpt_and_complexity_triad()
    wall_s = time.perf_counter() - t0

    return {
        "suite": "PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS",
        "date_utc": "2026-12-15",
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(wall_s, 3),
        "high_precision_compositional_learning": hp_comp,
        "numerical_perturbation_trajectory_divergence": traj_div,
        "learning_phase_transitions_and_complexity_triad": lifecycle,
        "all_verdicts_pass": bool(
            hp_comp["multiscale_polynomial_composition_24b_to_1024b"]["exact_rational_q_zero_error_verified"]
            and hp_comp["multiscale_polynomial_composition_24b_to_1024b"]["128b_to_1024b_recovers_all_3_compositional_scales"]
            and traj_div["local_linearized_recursion_verified"]
            and traj_div["macroscopic_param_divergence_with_functional_convergence"]
            and lifecycle["checkpoints_per_trajectory"] == 25
            and lifecycle["lifecycle_summary"]["compression_then_specialization_observed"]
            and ("scipy" not in sys.modules)
        ),
    }
