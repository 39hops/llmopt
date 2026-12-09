#!/usr/bin/env python3
"""Phase E Priorities 7 & 8 (`§9 MATH-IR-PHYSICS-DISTILL-1`, `§11 LANGUAGE-COMPRESSION-BRIDGE-0`,
and `§12 QWEN38-BILINEAR-ATLAS-1`).

Strictly read-only on retained checkpoints and Qwen3.8 artifacts, 100% `scipy`-free,
zero local machine paths in emitted JSON receipt (`logs/research_2026_12_08/physics_distill1_lang_bridge0_and_qwen_atlas1.json`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.archive import IntArithDecoder, IntArithEncoder
from llmopt.lab.qcodec import decode_entry
from llmopt.train.mathnative import build_model
from llmopt.weightspace.math_ir import (
    discover_math_ir_blind,
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.reduction import (
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
)

OUT_DIR = ROOT / "logs" / "research_2026_12_08"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


# ==============================================================================
# PART 1: `§9 MATH-IR-PHYSICS-DISTILL-1` (Classical Dynamical & Hamiltonian Discovery)
# ==============================================================================


def _rk4_integrate(f_vec, z0: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    traj = np.zeros((n_steps + 1, len(z0)), dtype=np.float64)
    z = np.asarray(z0, dtype=np.float64).copy()
    traj[0] = z
    for k in range(1, n_steps + 1):
        k1 = f_vec(z)
        k2 = f_vec(z + 0.5 * dt * k1)
        k3 = f_vec(z + 0.5 * dt * k2)
        k4 = f_vec(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(z)) or float(np.max(np.abs(z))) > 1e6:
            traj[k:] = np.nan
            break
        traj[k] = z
    return traj


def _symplectic_midpoint_integrate(f_ham_vec, z0: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    """2nd-order implicit midpoint integrator (`z_{k+1} = z_k + dt * J nabla H((z_k + z_{k+1})/2)`),
    symplectic for ALL (separable AND nonseparable!) canonical Hamiltonians `H(q, p)`."""
    traj = np.zeros((n_steps + 1, len(z0)), dtype=np.float64)
    z = np.asarray(z0, dtype=np.float64).copy()
    traj[0] = z
    for k in range(1, n_steps + 1):
        z_next = z + dt * f_ham_vec(z)
        for _ in range(5):
            mid = 0.5 * (z + z_next)
            z_cand = z + dt * f_ham_vec(mid)
            if float(np.max(np.abs(z_cand - z_next))) < 1e-13:
                z_next = z_cand
                break
            z_next = z_cand
        z = z_next
        traj[k] = z
    return traj


def _empirical_symplectic_divergence_screen(z_obs: np.ndarray, dz_obs: np.ndarray) -> dict[str, float | bool]:
    """Fit a degree-3 polynomial vector-field surrogate on `(z_obs, dz_obs)` solely to measure
    empirical phase-space divergence `div F = tr(DF)` and canonical symplectic curl defect
    `||Omega * DF + (Omega * DF)^T||_F` (for canonical Hamiltonian systems, `Omega * DF = D^2 H` is symmetric
    and `tr(DF) == 0` identically!)."""
    n, dim2 = z_obs.shape
    dof = dim2 // 2
    # Build degree-3 monomials (+ trig basis for pendulum) for smooth local Jacobian estimation:
    cols = [np.ones(n, dtype=np.float64)]
    d_cols_list = [[np.zeros(n, dtype=np.float64)] for _ in range(dim2)]

    # Linear terms:
    for i in range(dim2):
        cols.append(z_obs[:, i])
        for m in range(dim2):
            d_cols_list[m].append(np.ones(n) if m == i else np.zeros(n))
    # Quadratic terms:
    for i in range(dim2):
        for j in range(i, dim2):
            cols.append(z_obs[:, i] * z_obs[:, j])
            for m in range(dim2):
                dm = np.zeros(n, dtype=np.float64)
                if m == i:
                    dm = dm + z_obs[:, j]
                if m == j:
                    dm = dm + z_obs[:, i]
                d_cols_list[m].append(dm)
    # Cubic terms:
    for i in range(dim2):
        for j in range(i, dim2):
            for k in range(j, dim2):
                cols.append(z_obs[:, i] * z_obs[:, j] * z_obs[:, k])
                for m in range(dim2):
                    dm = np.zeros(n, dtype=np.float64)
                    if m == i:
                        dm = dm + z_obs[:, j] * z_obs[:, k]
                    if m == j:
                        dm = dm + z_obs[:, i] * z_obs[:, k]
                    if m == k:
                        dm = dm + z_obs[:, i] * z_obs[:, j]
                    d_cols_list[m].append(dm)

    phi = np.column_stack(cols)
    w_fit, _, _, _ = np.linalg.lstsq(phi, dz_obs, rcond=None)  # [P, 2*dof]
    dphi_by_var = [np.column_stack(d_cols_list[m]) for m in range(dim2)]

    # Evaluate Jacobian DF(z_n) across interior points:
    omega = np.zeros((dim2, dim2), dtype=np.float64)
    omega[:dof, dof:] = -np.eye(dof)
    omega[dof:, :dof] = np.eye(dof)

    divs = np.zeros(n, dtype=np.float64)
    sym_defects = np.zeros(n, dtype=np.float64)
    frob_norms = np.zeros(n, dtype=np.float64)
    # df_dvar[m] has shape [N, 2*dof] = dF / dz_m
    df_cols = [dphi_by_var[m] @ w_fit for m in range(dim2)]
    for idx in range(n):
        # J[a, b] = d F_a / d z_b
        jac = np.column_stack([df_cols[b][idx] for b in range(dim2)])
        divs[idx] = float(np.trace(jac))
        om_j = omega @ jac  # equals Hessian D^2 H if F = J_symp nabla H!
        sym_defects[idx] = float(np.linalg.norm(om_j - om_j.T, ord="fro"))
        frob_norms[idx] = max(float(np.linalg.norm(jac, ord="fro")), 1e-9)

    rms_div_rel = float(np.sqrt(np.mean((divs / frob_norms) ** 2)))
    rms_symp_rel = float(np.sqrt(np.mean((sym_defects / frob_norms) ** 2)))
    passes = (rms_div_rel < 0.035) and (rms_symp_rel < 0.045)
    return {
        "rms_rel_divergence": round(rms_div_rel, 6),
        "rms_rel_symplectic_curl_defect": round(rms_symp_rel, 6),
        "passes_hamiltonian_screen": bool(passes),
    }


def _discover_blind_hamiltonian_math_ir(
    z_obs: np.ndarray,
    dz_obs: np.ndarray,
    var_names: list[str],
    delta_f: float = 2e-3,
) -> dict[str, Any]:
    """Blindly screen `(z_obs, dz_obs)` for canonical symplectic structure; if conservative,
    search over a sparse basis of scalar Hamiltonian atoms `H_k(q, p)` (`H_k(0) = 0`) via
    exact analytic Hamiltonian vector fields `(dH_k/dp, -dH_k/dq)` and two-part `WMDL`
    compression against `null_wmdl_bytes`."""
    screen = _empirical_symplectic_divergence_screen(z_obs, dz_obs)
    if not screen["passes_hamiltonian_screen"]:
        return {
            "status": "REJECTED_NON_HAMILTONIAN_DISSIPATIVE",
            "screen": screen,
            "h_expr": None,
            "h_prog": None,
            "wcrd_bytes": 0,
        }

    n, dim2 = z_obs.shape
    dof = dim2 // 2
    # Candidate scalar generating-function atoms `(expr_H, [dq_dt_exprs..., dp_dt_exprs...], vec_eval_N_x_2dof)`:
    atoms: list[tuple[str, list[str], np.ndarray]] = []
    if dof == 1:
        q, p = z_obs[:, 0], z_obs[:, 1]
        z0 = np.zeros_like(q)
        atoms = [
            ("0.5*p**2", ["p", "0"], np.column_stack([p, z0])),
            ("0.5*q**2", ["0", "-q"], np.column_stack([z0, -q])),
            ("0.25*q**4", ["0", "-q**3"], np.column_stack([z0, -(q**3)])),
            ("(1 - cos(q))", ["0", "-sin(q)"], np.column_stack([z0, -np.sin(q)])),
            ("0.5*(q**2)*(p**2)", ["(q**2)*p", "-q*(p**2)"], np.column_stack([(q**2) * p, -q * (p**2)])),
            ("q*p", ["q", "-p"], np.column_stack([q, -p])),
        ]
    elif dof == 2:
        q1, q2, p1, p2 = z_obs[:, 0], z_obs[:, 1], z_obs[:, 2], z_obs[:, 3]
        z0 = np.zeros_like(q1)
        atoms = [
            ("0.5*p1**2", ["p1", "0", "0", "0"], np.column_stack([p1, z0, z0, z0])),
            ("0.5*p2**2", ["0", "p2", "0", "0"], np.column_stack([z0, p2, z0, z0])),
            ("0.5*q1**2", ["0", "0", "-q1", "0"], np.column_stack([z0, z0, -q1, z0])),
            ("0.5*q2**2", ["0", "0", "0", "-q2"], np.column_stack([z0, z0, z0, -q2])),
            ("q1*q2", ["0", "0", "-q2", "-q1"], np.column_stack([z0, z0, -q2, -q1])),
            ("0.5*(q1 - q2)**2", ["0", "0", "-(q1 - q2)", "(q1 - q2)"], np.column_stack([z0, z0, -(q1 - q2), q1 - q2])),
        ]

    # Orthogonal sparse regression over Hamiltonian atom vector fields `[N * 2*dof, M]`:
    y_flat = dz_obs.ravel()
    phi_mat = np.column_stack([a[2].ravel() for a in atoms])
    c_ls, _, _, _ = np.linalg.lstsq(phi_mat, y_flat, rcond=None)
    # Threshold tiny noise atoms (`|c_k| < 0.05`) and re-solve on active support:
    active = [i for i, c in enumerate(c_ls) if abs(float(c)) >= 0.05]
    if not active:
        return {
            "status": "ABSTAINED_NO_SPARSE_HAMILTONIAN",
            "screen": screen,
            "h_expr": None,
            "h_prog": None,
            "wcrd_bytes": 0,
        }
    c_act, _, _, _ = np.linalg.lstsq(phi_mat[:, active], y_flat, rcond=None)

    from fractions import Fraction

    h_terms: list[str] = []
    f_comp_terms: list[list[str]] = [[] for _ in range(dim2)]
    pred_dz = np.zeros_like(dz_obs)
    for idx_a, coef in zip(active, c_act):
        q_c = Fraction(float(coef)).limit_denominator(16)
        c_val = float(q_c)
        a_h, a_f, a_vec = atoms[idx_a]
        c_str = f"({q_c.numerator}/{q_c.denominator})" if q_c.denominator != 1 else str(q_c.numerator)
        h_terms.append(f"{c_str}*({a_h})" if q_c != 1 else a_h)
        for d_i in range(dim2):
            if a_f[d_i] != "0":
                f_comp_terms[d_i].append(f"{c_str}*({a_f[d_i]})" if q_c != 1 else a_f[d_i])
        pred_dz = pred_dz + c_val * a_vec

    h_expr = " + ".join(h_terms)
    f_exprs = [" + ".join(ts) if ts else "0" for ts in f_comp_terms]
    h_prog = parse_raw_to_math_ir([h_expr], var_names)
    f_prog = parse_raw_to_math_ir(f_exprs, var_names)
    wcrd_h = encode_self_contained_repr("math_ir_dag", domain_half_width=2.5, math_ir_prog=h_prog)

    # Gate strictly by two-part WMDL on vector-field residuals vs null zero-model:
    _, null_st = encode_twopart_mdl_dataset_container(np.arange(len(y_flat), dtype=np.float64), y_flat, b"", delta_y=delta_f)
    res_q = np.round((y_flat - pred_dz.ravel()) / delta_f).astype(np.int64)
    import zlib

    raw_b = bytearray()
    for rv in res_q:
        zz = (int(-rv) << 1) - 1 if rv < 0 else (int(rv) << 1)
        while zz >= 0x80:
            raw_b.append((zz & 0x7F) | 0x80)
            zz >>= 7
        raw_b.append(zz & 0x7F)
    cand_wmdl = 22 + len(wcrd_h) + min(len(raw_b), len(zlib.compress(bytes(raw_b), level=9)))
    if cand_wmdl + 6 >= int(null_st["total_twopart_bytes"]):
        return {
            "status": "ABSTAINED_WMDL_NO_GAIN",
            "screen": screen,
            "h_expr": None,
            "h_prog": None,
            "wcrd_bytes": 0,
        }

    return {
        "status": "DISCOVERED_HAMILTONIAN_MATH_IR",
        "screen": screen,
        "h_expr": h_expr,
        "f_exprs": f_exprs,
        "h_prog": h_prog,
        "f_prog": f_prog,
        "wcrd_bytes": len(wcrd_h),
        "twopart_wmdl_bytes": int(cand_wmdl),
        "null_wmdl_bytes": int(null_st["total_twopart_bytes"]),
    }


def run_physics_distillation_study() -> dict[str, Any]:
    rng = np.random.default_rng(20261208)
    dt = 0.02
    n_steps = 5000  # T = 100.0 long-horizon integration!

    systems = [
        {
            "id": "H1_HarmonicOsc_1DOF",
            "is_hamiltonian": True,
            "dof": 1,
            "vars": ["q", "p"],
            "gt_h_sym": "0.5*p**2 + 2*q**2",
            "gt_f_syms": ["p", "-4*q"],
            "h_fn": lambda z: 0.5 * (z[..., 1] ** 2) + 2.0 * (z[..., 0] ** 2),
            "f_fn": lambda z: np.stack([z[..., 1], -4.0 * z[..., 0]], axis=-1),
            "ic_ood": np.array([1.35, -0.90], dtype=np.float64),
        },
        {
            "id": "H2_CoupledOsc_2DOF",
            "is_hamiltonian": True,
            "dof": 2,
            "vars": ["q1", "q2", "p1", "p2"],
            "gt_h_sym": "0.5*p1**2 + 0.5*p2**2 + 0.5*q1**2 + 0.5*q2**2 + 0.5*(q1 - q2)**2",
            "gt_f_syms": ["p1", "p2", "-2*q1 + q2", "q1 - 2*q2"],
            "h_fn": lambda z: (
                0.5 * (z[..., 2] ** 2 + z[..., 3] ** 2)
                + 0.5 * (z[..., 0] ** 2 + z[..., 1] ** 2)
                + 0.5 * ((z[..., 0] - z[..., 1]) ** 2)
            ),
            "f_fn": lambda z: np.stack(
                [z[..., 2], z[..., 3], -2.0 * z[..., 0] + z[..., 1], z[..., 0] - 2.0 * z[..., 1]],
                axis=-1,
            ),
            "ic_ood": np.array([1.15, -0.85, 0.40, -0.60], dtype=np.float64),
        },
        {
            "id": "H3_NonlinearPendulum_1DOF",
            "is_hamiltonian": True,
            "dof": 1,
            "vars": ["q", "p"],
            "gt_h_sym": "0.5*p**2 + (1 - cos(q))",
            "gt_f_syms": ["p", "-sin(q)"],
            "h_fn": lambda z: 0.5 * (z[..., 1] ** 2) + (1.0 - np.cos(z[..., 0])),
            "f_fn": lambda z: np.stack([z[..., 1], -np.sin(z[..., 0])], axis=-1),
            "ic_ood": np.array([1.75, 0.55], dtype=np.float64),
        },
        {
            "id": "H4_Nonseparable_1DOF",
            "is_hamiltonian": True,
            "dof": 1,
            "vars": ["q", "p"],
            "gt_h_sym": "0.5*(1 + q**2)*p**2 + 0.5*q**2",
            "gt_f_syms": ["(1 + q**2)*p", "-q*(1 + p**2)"],
            "h_fn": lambda z: 0.5 * (1.0 + z[..., 0] ** 2) * (z[..., 1] ** 2) + 0.5 * (z[..., 0] ** 2),
            "f_fn": lambda z: np.stack(
                [(1.0 + z[..., 0] ** 2) * z[..., 1], -z[..., 0] * (1.0 + z[..., 1] ** 2)],
                axis=-1,
            ),
            "ic_ood": np.array([1.10, -0.80], dtype=np.float64),
        },
        {
            "id": "D5_DampedOsc_NegCtrl",
            "is_hamiltonian": False,
            "dof": 1,
            "vars": ["q", "p"],
            "gt_h_sym": None,
            "gt_f_syms": ["p", "-4*q - 0.35*p"],
            "h_fn": lambda z: 0.5 * (z[..., 1] ** 2) + 2.0 * (z[..., 0] ** 2),
            "f_fn": lambda z: np.stack([z[..., 1], -4.0 * z[..., 0] - 0.35 * z[..., 1]], axis=-1),
            "ic_ood": np.array([1.20, 0.50], dtype=np.float64),
        },
        {
            "id": "D6_VanDerPol_NegCtrl",
            "is_hamiltonian": False,
            "dof": 1,
            "vars": ["q", "p"],
            "gt_h_sym": None,
            "gt_f_syms": ["p", "0.6*(1 - q**2)*p - q"],
            "h_fn": lambda z: 0.5 * (z[..., 1] ** 2 + z[..., 0] ** 2),
            "f_fn": lambda z: np.stack([z[..., 1], 0.6 * (1.0 - z[..., 0] ** 2) * z[..., 1] - z[..., 0]], axis=-1),
            "ic_ood": np.array([1.30, -0.40], dtype=np.float64),
        },
    ]

    rows: list[dict[str, Any]] = []
    for sys_cfg in systems:
        dim2 = 2 * sys_cfg["dof"]
        dof = sys_cfg["dof"]
        z_tr = rng.uniform(-1.1, 1.1, size=(180, dim2))
        dz_tr = sys_cfg["f_fn"](z_tr)
        z_te_ood = rng.uniform(-1.7, 1.7, size=(200, dim2))
        dz_te_ood = sys_cfg["f_fn"](z_te_ood)

        # Ground-truth T=100 reference trajectory (`symplectic midpoint` for Hamiltonians, `dt/4 RK4` for dissipative):
        if sys_cfg["is_hamiltonian"]:
            gt_traj = _symplectic_midpoint_integrate(sys_cfg["f_fn"], sys_cfg["ic_ood"], dt, n_steps)
        else:
            gt_sub = _rk4_integrate(sys_cfg["f_fn"], sys_cfg["ic_ood"], dt / 4.0, n_steps * 4)
            gt_traj = gt_sub[::4]
        e0_gt = float(sys_cfg["h_fn"](sys_cfg["ic_ood"]))

        # Arm 1: Black-box Vector-Field Tanh MLP (H=32, 2 layers, FP64) + RK4:
        torch.manual_seed(4100 + dim2)
        vf_mlp = nn.Sequential(nn.Linear(dim2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, dim2)).double()
        opt_vf = torch.optim.AdamW(vf_mlp.parameters(), lr=1e-2, weight_decay=1e-4)
        zt_t = torch.tensor(z_tr, dtype=torch.float64)
        dzt_t = torch.tensor(dz_tr, dtype=torch.float64)
        for _ in range(450):
            opt_vf.zero_grad()
            torch.mean((vf_mlp(zt_t) - dzt_t) ** 2).backward()
            opt_vf.step()

        def _f_vf_mlp(zv: np.ndarray, m: nn.Module = vf_mlp) -> np.ndarray:
            with torch.no_grad():
                return m(torch.tensor(zv, dtype=torch.float64)).numpy()

        vf_ood_rmse = float(np.sqrt(np.mean((_f_vf_mlp(z_te_ood) - dz_te_ood) ** 2)))
        t0 = time.perf_counter()
        traj_vf = _rk4_integrate(_f_vf_mlp, sys_cfg["ic_ood"], dt, n_steps)
        vf_int_ms = (time.perf_counter() - t0) * 1000.0
        vf_traj_rmse = float(np.sqrt(np.mean((traj_vf - gt_traj) ** 2))) if np.all(np.isfinite(traj_vf)) else float("inf")
        vf_edrift = (
            float(np.max(np.abs(sys_cfg["h_fn"](traj_vf) - e0_gt)))
            if (sys_cfg["is_hamiltonian"] and np.all(np.isfinite(traj_vf)))
            else None
        )
        vf_bytes = sum(p.numel() * 2 for p in vf_mlp.parameters()) + 24

        # Arm 2: Known-Architecture Hamiltonian Neural Network (`HNN`, supplied J_symp in advance!):
        torch.manual_seed(4200 + dim2)
        hnn = nn.Sequential(nn.Linear(dim2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)).double()
        opt_hnn = torch.optim.AdamW(hnn.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(450):
            opt_hnn.zero_grad()
            z_req = zt_t.clone().requires_grad_(True)
            h_pred = hnn(z_req).sum()
            grad_z = torch.autograd.grad(h_pred, z_req, create_graph=True)[0]
            f_hnn_pred = torch.cat([grad_z[:, dof:], -grad_z[:, :dof]], dim=-1)
            torch.mean((f_hnn_pred - dzt_t) ** 2).backward()
            opt_hnn.step()

        def _f_hnn(zv: np.ndarray, m: nn.Module = hnn, d: int = dof) -> np.ndarray:
            zt = torch.tensor(zv, dtype=torch.float64, requires_grad=True)
            hp = m(zt).sum()
            gz = torch.autograd.grad(hp, zt)[0].detach().numpy()
            if gz.ndim == 1:
                return np.concatenate([gz[d:], -gz[:d]])
            return np.concatenate([gz[:, d:], -gz[:, :d]], axis=-1)

        hnn_ood_rmse = float(np.sqrt(np.mean((_f_hnn(z_te_ood) - dz_te_ood) ** 2)))
        traj_hnn = _rk4_integrate(_f_hnn, sys_cfg["ic_ood"], dt, n_steps)
        hnn_traj_rmse = float(np.sqrt(np.mean((traj_hnn - gt_traj) ** 2))) if np.all(np.isfinite(traj_hnn)) else float("inf")
        hnn_edrift = (
            float(np.max(np.abs(sys_cfg["h_fn"](traj_hnn) - e0_gt)))
            if (sys_cfg["is_hamiltonian"] and np.all(np.isfinite(traj_hnn)))
            else None
        )
        hnn_bytes = sum(p.numel() * 2 for p in hnn.parameters()) + 24

        # Arm 3: Blind Symplectic-Screened Scalar Hamiltonian `MathIR` Discovery + Symplectic Midpoint vs RK4:
        disc_h = _discover_blind_hamiltonian_math_ir(z_tr, dz_tr, sys_cfg["vars"])
        if disc_h["status"] == "DISCOVERED_HAMILTONIAN_MATH_IR":
            f_prog = disc_h["f_prog"]
            h_prog = disc_h["h_prog"]

            def _f_ir(zv: np.ndarray, fp=f_prog) -> np.ndarray:
                arr = np.atleast_2d(zv)
                vals = eval_contract_5_fixed_float(fp, arr)["values"]
                out = np.column_stack(vals) if isinstance(vals, list) else np.asarray(vals, dtype=np.float64)
                if out.ndim == 1 and arr.shape[0] == 1:
                    return out.ravel()
                return out[0] if zv.ndim == 1 else out

            ir_ood_rmse = float(np.sqrt(np.mean((_f_ir(z_te_ood) - dz_te_ood) ** 2)))
            t0 = time.perf_counter()
            traj_ir_symp = _symplectic_midpoint_integrate(_f_ir, sys_cfg["ic_ood"], dt, n_steps)
            ir_symp_ms = (time.perf_counter() - t0) * 1000.0
            traj_ir_rk4 = _rk4_integrate(_f_ir, sys_cfg["ic_ood"], dt, n_steps)

            ir_traj_rmse = float(np.sqrt(np.mean((traj_ir_symp - gt_traj) ** 2)))
            ir_edrift_symp = float(np.max(np.abs(sys_cfg["h_fn"](traj_ir_symp) - e0_gt))) if sys_cfg["is_hamiltonian"] else None
            ir_edrift_rk4 = float(np.max(np.abs(sys_cfg["h_fn"](traj_ir_rk4) - e0_gt))) if sys_cfg["is_hamiltonian"] else None

            if sys_cfg["gt_h_sym"] is not None:
                gt_h_prog = parse_raw_to_math_ir([sys_cfg["gt_h_sym"]], sys_cfg["vars"])
                eq_h = eval_contract_3_symbolic_equivalence(h_prog, gt_h_prog, sys_cfg["vars"])["classification"]
            else:
                eq_h = "FALSE_POSITIVE_ON_DISSIPATIVE"
        else:
            ir_ood_rmse = None
            ir_traj_rmse = None
            ir_edrift_symp = None
            ir_edrift_rk4 = None
            ir_symp_ms = 0.0
            eq_h = "CORRECT_NON_HAMILTONIAN_REJECTION" if not sys_cfg["is_hamiltonian"] else "MISSED_HAMILTONIAN"

        # Arm 4: Independent Component MathIR (1D/2D without shared generating H; tested on 1-DOF systems):
        ind_comp_bytes = 0
        ind_comp_ood_rmse = None
        if dof == 1:
            d_q = discover_math_ir_blind(z_tr, dz_tr[:, 0], max_candidates=160, var_names=sys_cfg["vars"])
            d_p = discover_math_ir_blind(z_tr, dz_tr[:, 1], max_candidates=160, var_names=sys_cfg["vars"])
            pq_i, pp_i = d_q["selected_program"], d_p["selected_program"]
            if pq_i is not None and pp_i is not None:
                ind_comp_bytes = int(d_q["selected_wcrd_bytes"]) + int(d_p["selected_wcrd_bytes"])
                vq = np.asarray(eval_contract_5_fixed_float(pq_i, z_te_ood)["values"], dtype=np.float64)
                vp = np.asarray(eval_contract_5_fixed_float(pp_i, z_te_ood)["values"], dtype=np.float64)
                ind_comp_ood_rmse = round(float(np.sqrt(np.mean((np.column_stack([vq, vp]) - dz_te_ood) ** 2))), 6)

        rows.append(
            {
                "system_id": sys_cfg["id"],
                "is_true_hamiltonian": sys_cfg["is_hamiltonian"],
                "dof": dof,
                "symplectic_screen": disc_h["screen"],
                "blind_hamiltonian_status": disc_h["status"],
                "discovered_H_expr": disc_h["h_expr"],
                "axiom_sym_H_verification": eq_h,
                "blind_H_wcrd_bytes": disc_h["wcrd_bytes"],
                "independent_component_ir_bytes": ind_comp_bytes,
                "independent_component_ood_vf_rmse": ind_comp_ood_rmse,
                "blackbox_mlp_bytes": vf_bytes,
                "blackbox_mlp_ood_vf_rmse": round(vf_ood_rmse, 6),
                "blackbox_mlp_T100_traj_rmse": round(vf_traj_rmse, 6) if math.isfinite(vf_traj_rmse) else "diverged",
                "blackbox_mlp_T100_max_energy_drift": round(vf_edrift, 6) if vf_edrift is not None else None,
                "blackbox_mlp_T100_int_ms": round(vf_int_ms, 2),
                "known_arch_hnn_bytes": hnn_bytes,
                "known_arch_hnn_ood_vf_rmse": round(hnn_ood_rmse, 6),
                "known_arch_hnn_T100_traj_rmse": round(hnn_traj_rmse, 6) if math.isfinite(hnn_traj_rmse) else "diverged",
                "known_arch_hnn_T100_max_energy_drift": round(hnn_edrift, 6) if hnn_edrift is not None else None,
                "blind_H_math_ir_ood_vf_rmse": round(ir_ood_rmse, 8) if ir_ood_rmse is not None else None,
                "blind_H_math_ir_T100_traj_rmse_symplectic": round(ir_traj_rmse, 8) if ir_traj_rmse is not None else None,
                "blind_H_math_ir_T100_energy_drift_symplectic": round(ir_edrift_symp, 10) if ir_edrift_symp is not None else None,
                "blind_H_math_ir_T100_energy_drift_rk4": round(ir_edrift_rk4, 10) if ir_edrift_rk4 is not None else None,
                "blind_H_math_ir_T100_symp_int_ms": round(ir_symp_ms, 2),
            }
        )

    return {"systems": rows}


# ==============================================================================
# PART 2: `§11 LANGUAGE-COMPRESSION-BRIDGE-0` (Controlled Sequence Sources x 4 Coders)
# ==============================================================================


def _roundtrip_arith_code_tokens(probs_tv: np.ndarray, tokens_t: np.ndarray) -> dict[str, Any]:
    """Lossless round-trip arithmetic coding via `IntArithEncoder` / `IntArithDecoder`."""
    t_len, vocab = probs_tv.shape
    scale = 16384
    enc = IntArithEncoder()
    cdfs: list[np.ndarray] = []
    nll_bits = 0.0
    for t in range(t_len):
        p = np.maximum(probs_tv[t], 1e-9)
        p = p / float(np.sum(p))
        sym = int(tokens_t[t])
        nll_bits -= math.log2(float(p[sym]))
        freqs = np.maximum(1, np.round(p * (scale - vocab)).astype(np.int64))
        diff = scale - int(np.sum(freqs))
        freqs[int(np.argmax(freqs))] += diff
        cdf = np.zeros(vocab + 1, dtype=np.int64)
        cdf[1:] = np.cumsum(freqs)
        cdfs.append(cdf)
        enc.encode_symbol(int(cdf[sym]), int(cdf[sym + 1]), scale)
    blob = enc.finish()
    dec = IntArithDecoder(blob)
    rec: list[int] = []
    for t in range(t_len):
        cdf = cdfs[t]
        tgt_cnt = dec.decode_target(scale)
        sym_rec = int(np.searchsorted(cdf[1:], tgt_cnt, side="right"))
        dec.consume_interval(int(cdf[sym_rec]), int(cdf[sym_rec + 1]), scale)
        rec.append(sym_rec)
    assert rec == tokens_t.tolist(), "Arithmetic round-trip token mismatch!"
    return {
        "roundtrip_bytes": len(blob),
        "bits_per_token_coded": round((8.0 * len(blob)) / max(t_len, 1), 4),
        "cross_entropy_bits_per_token": round(nll_bits / max(t_len, 1), 4),
        "roundtrip_verified": True,
    }


def _generate_controlled_sources(total_len: int, seed: int = 20261208) -> list[dict[str, Any]]:
    """8 controlled symbolic sequence sources over alphabet `V = 12` (`0..11`) with exact
    analytically known asymptotic entropy rates `H(P)` (bits/token)."""
    rng = np.random.default_rng(seed)
    v_sz = 12

    # S1: Deterministic arithmetic sequence mod 12 (`x_t = (3 + 5*t) mod 12`), H(P) = 0:
    s1 = np.array([(3 + 5 * t) % v_sz for t in range(total_len)], dtype=np.int64)

    # S2: Periodic symbolic motif of prime period 7, H(P) = 0:
    motif7 = [1, 4, 9, 2, 11, 5, 8]
    s2 = np.array([motif7[t % 7] for t in range(total_len)], dtype=np.int64)

    # S3: Deterministic 4-state Mealy finite-state grammar, H(P) = 0:
    # State q_{t+1} = (q_t * 3 + 1) mod 4 -> cycle 0->1->0? Wait: use full 4-cycle q_{t+1} = (q_t + 1) mod 4
    # modulated by counter parity `(t // 4) mod 3` -> period-12 deterministic FSM!
    fsm_out = [0, 3, 7, 10, 1, 4, 8, 11, 2, 5, 6, 9]
    s3 = np.array([fsm_out[t % 12] for t in range(total_len)], dtype=np.int64)

    # S4: Deterministic recursive mathematical expression expansion (`Thue-Morse-like` algebraic tree stream), H(P) = 0:
    # Tokens: 0='(', 1='x', 2='+', 3='y', 4=')', 5='*'
    expr_blocks: list[int] = []
    lvl_a = [0, 1, 2, 3, 4]  # (x+y)
    lvl_b = [0, 1, 5, 3, 4]  # (x*y)
    idx_b = 0
    while len(expr_blocks) < total_len + 64:
        # Deterministic substitution rule: bitcount(idx_b) parity selects production
        if bin(idx_b).count("1") % 2 == 0:
            expr_blocks.extend([0] + lvl_a + [2] + lvl_b + [4])
        else:
            expr_blocks.extend([0] + lvl_b + [5] + lvl_a + [4])
        idx_b += 1
    s4 = np.array(expr_blocks[:total_len], dtype=np.int64)

    # S5: Stochastic Dyck-2 balanced stack grammar (`0='(', 1=')', 2='[', 3=']'`, max_depth=4):
    # At depth 0: MUST open (choose `(` or `[` uniformly -> 1.0 bit).
    # At depth d in {1, 2, 3}: open with p_open=0.5 (1 bit open/close + 1 bit bracket type if open = 1.5 bits;
    #   if close, matching top-of-stack bracket is 100% deterministic = 0 bits -> H(d) = 0.5*2 + 0.5*1 = 1.5 bits!).
    # At depth 4: MUST close matching top-of-stack bracket -> 0.0 bits!
    # Stationary distribution of reflected symmetric random walk on {0,1,2,3,4} ( transitions 0->1 w.p.1, 4->3 w.p.1, d->d+-1 w.p. 0.5 ):
    # pi = [1/8, 1/4, 1/4, 1/4, 1/8]!
    # Exact analytic entropy rate: H(P) = pi_0 * 1.0 + (pi_1 + pi_2 + pi_3) * 1.5 + pi_4 * 0.0 = 0.125 + 0.75 * 1.5 = 1.2500 bits/token!
    s5_list: list[int] = []
    stack: list[int] = []
    for _ in range(total_len):
        d = len(stack)
        if d == 0:
            br = int(rng.integers(0, 2))  # 0 -> '(', 1 -> '['
            stack.append(br)
            s5_list.append(0 if br == 0 else 2)
        elif d == 4:
            top = stack.pop()
            s5_list.append(1 if top == 0 else 3)
        else:
            if float(rng.random()) < 0.5:
                br = int(rng.integers(0, 2))
                stack.append(br)
                s5_list.append(0 if br == 0 else 2)
            else:
                top = stack.pop()
                s5_list.append(1 if top == 0 else 3)
    s5 = np.array(s5_list, dtype=np.int64)
    h_s5 = 0.125 * 1.0 + 0.75 * 1.5 + 0.125 * 0.0  # Exact 1.2500 bits/tok!

    # S6: 1st-order Markov chain on V=12 with circular sparse transitions (`0.70` next, `0.20` +2, `0.10` +5):
    # Doubly stochastic -> uniform stationary pi_i = 1/12!
    # Exact H(P) = -0.7*log2(0.7) - 0.2*log2(0.2) - 0.1*log2(0.1) = 1.1567796 bits/tok!
    h_s6 = -0.7 * math.log2(0.7) - 0.2 * math.log2(0.2) - 0.1 * math.log2(0.1)
    s6 = np.zeros(total_len, dtype=np.int64)
    cur = 0
    for t in range(total_len):
        s6[t] = cur
        u = float(rng.random())
        if u < 0.70:
            cur = (cur + 1) % v_sz
        elif u < 0.90:
            cur = (cur + 2) % v_sz
        else:
            cur = (cur + 5) % v_sz

    # S7: Mixed rigid 4-slot grammatical frame `[0='(', TERM in {4..11}, 2='+', 1=')']`
    # Slots 0, 2, 3 are 100% deterministic (0 bits); Slot 1 is uniform over 8 terminals (3.0 bits) -> exact H(P) = 3.0 / 4 = 0.7500 bits/tok!
    s7 = np.zeros(total_len, dtype=np.int64)
    for t in range(total_len):
        r = t % 4
        if r == 0:
            s7[t] = 0
        elif r == 1:
            s7[t] = int(rng.integers(4, 12))
        elif r == 2:
            s7[t] = 2
        else:
            s7[t] = 1
    h_s7 = 3.0 / 4.0

    # S8: IID uniform random over V=12 -> exact H(P) = log2(12) = 3.5849625 bits/tok!
    s8 = rng.integers(0, v_sz, size=total_len, dtype=np.int64)
    h_s8 = math.log2(float(v_sz))

    return [
        {"id": "S1_Arithmetic_Mod12", "seq": s1, "exact_entropy_rate_bits": 0.0, "is_deterministic": True},
        {"id": "S2_Periodic_Cycle7", "seq": s2, "exact_entropy_rate_bits": 0.0, "is_deterministic": True},
        {"id": "S3_FiniteState_Cycle12", "seq": s3, "exact_entropy_rate_bits": 0.0, "is_deterministic": True},
        {"id": "S4_Recursive_Expr_ThueMorse", "seq": s4, "exact_entropy_rate_bits": 0.0, "is_deterministic": True},
        {"id": "S5_Stochastic_Dyck2_Stack", "seq": s5, "exact_entropy_rate_bits": round(h_s5, 6), "is_deterministic": False},
        {"id": "S6_MarkovOrder1_Sparse", "seq": s6, "exact_entropy_rate_bits": round(h_s6, 6), "is_deterministic": False},
        {"id": "S7_Mixed_Grammar_RandTerminals", "seq": s7, "exact_entropy_rate_bits": round(h_s7, 6), "is_deterministic": False},
        {"id": "S8_IID_Uniform12_Noise", "seq": s8, "exact_entropy_rate_bits": round(h_s8, 6), "is_deterministic": False},
    ]


def _predict_ppm_ngram(
    train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int = 12, max_order: int = 3
) -> tuple[np.ndarray, int]:
    """Smoothed variable-order n-gram (`order <= 3` backoff) trained on `train_seq`, predicting unseen `eval_seq`."""
    counts: dict[tuple[int, ...], np.ndarray] = {}
    for order in range(max_order + 1):
        for i in range(order, len(train_seq)):
            ctx = tuple(int(x) for x in train_seq[i - order : i])
            arr = counts.get(ctx)
            if arr is None:
                arr = np.zeros(v_sz, dtype=np.float64)
                counts[ctx] = arr
            arr[int(train_seq[i])] += 1.0

    probs = np.zeros((len(eval_seq), v_sz), dtype=np.float64)
    full = np.concatenate([eval_ctx[-max_order:], eval_seq])
    for t in range(len(eval_seq)):
        chosen_p = None
        for order in range(max_order, -1, -1):
            ctx = tuple(int(x) for x in full[t + max_order - order : t + max_order])
            c_arr = counts.get(ctx)
            if c_arr is not None and float(np.sum(c_arr)) >= 2.0:
                chosen_p = (c_arr + 0.08) / (float(np.sum(c_arr)) + 0.08 * v_sz)
                break
        if chosen_p is None:
            chosen_p = np.full(v_sz, 1.0 / v_sz, dtype=np.float64)
        probs[t] = chosen_p

    # Model bytes: active non-empty contexts * (order + 1 + nnz * 2) compressed with zlib9:
    import zlib

    buf = bytearray()
    for ctx, arr in counts.items():
        if float(np.sum(arr)) >= 2.0:
            buf.append(len(ctx))
            buf.extend(ctx)
            for sym, cnt in enumerate(arr):
                if cnt > 0:
                    buf.extend([sym, min(255, int(cnt))])
    model_b = 12 + len(zlib.compress(bytes(buf), level=9))
    return probs, model_b


def _predict_structural_grammar_bridge(
    train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int = 12
) -> tuple[np.ndarray, int, str]:
    """Compact executable structural grammar learner testing:
      1. Exact modular linear recurrence `x_t = (a * x_{t-1} + b) mod 12` (`14 B`),
      2. Exact periodic cycle `p in 1..16` (`12 + p B`),
      3. Periodic slot template with per-slot terminal empirical distribution (`16 + 4*p B`),
      4. Dyck-2 bracket stack parser (`28 B` executable stack automaton) when alphabet subset `{0,1,2,3}` balances!"""
    n_tr = len(train_seq)
    ctx_off = len(eval_ctx)
    eps = 1e-4

    # 1. Test exact 1-step modular affine recurrence `x_t = (a*x_{t-1} + b) mod 12`:
    if n_tr >= 12:
        for a in range(v_sz):
            b = int((train_seq[1] - a * train_seq[0]) % v_sz)
            if all(int((a * train_seq[i - 1] + b) % v_sz) == int(train_seq[i]) for i in range(1, n_tr)):
                probs = np.full((len(eval_seq), v_sz), eps / (v_sz - 1), dtype=np.float64)
                prev = int(eval_ctx[-1])
                for t in range(len(eval_seq)):
                    pred = (a * prev + b) % v_sz
                    probs[t, pred] = 1.0 - eps
                    prev = int(eval_seq[t])
                return probs, 14, f"mod12_affine_rule:a={a},b={b}"

    # 2. Test exact deterministic period `p in 1..16` (locking phase causally on `eval_ctx`):
    for p in range(1, min(17, n_tr // 3)):
        if all(int(train_seq[i]) == int(train_seq[i % p]) for i in range(n_tr)):
            motif = [int(train_seq[r]) for r in range(p)]
            best_sh = max(
                range(p),
                key=lambda sh: sum(1 for idx_c, tok_c in enumerate(eval_ctx) if int(tok_c) == motif[(idx_c + sh) % p]),
            )
            probs = np.full((len(eval_seq), v_sz), eps / (v_sz - 1), dtype=np.float64)
            for t in range(len(eval_seq)):
                pred = motif[(ctx_off + t + best_sh) % p]
                probs[t, pred] = 1.0 - eps
            return probs, 12 + p, f"exact_period_{p}"

    # 3. Test Dyck-2 balanced stack automaton on `{0='(', 1=')', 2='[', 3=']'}`:
    if set(int(x) for x in np.unique(train_seq)).issubset({0, 1, 2, 3}):
        st: list[int] = []
        valid_dyck = True
        max_d_seen = 0
        for tok in train_seq:
            tk = int(tok)
            if tk in (0, 2):
                st.append(0 if tk == 0 else 1)
                max_d_seen = max(max_d_seen, len(st))
            else:
                if not st or (tk == 1 and st[-1] != 0) or (tk == 3 and st[-1] != 1):
                    valid_dyck = False
                    break
                st.pop()
        if valid_dyck and max_d_seen >= 2:
            # Estimate open probability by depth from training prefix:
            open_cnt = np.ones(max_d_seen + 2, dtype=np.float64) * 0.5
            tot_cnt = np.ones(max_d_seen + 2, dtype=np.float64) * 1.0
            st_tr: list[int] = []
            for tok in train_seq:
                d = len(st_tr)
                tk = int(tok)
                tot_cnt[d] += 1.0
                if tk in (0, 2):
                    open_cnt[d] += 1.0
                    st_tr.append(0 if tk == 0 else 1)
                else:
                    st_tr.pop()
            # Initialize stack causally from token 0 of the unseen sequence (`eval_ctx`):
            st_eval: list[int] = []
            for tok in eval_ctx:
                tk = int(tok)
                if tk in (0, 2):
                    st_eval.append(0 if tk == 0 else 1)
                elif st_eval:
                    st_eval.pop()
            probs = np.full((len(eval_seq), v_sz), 1e-6, dtype=np.float64)
            for t in range(len(eval_seq)):
                d = len(st_eval)
                if d == 0:
                    probs[t, 0] = 0.5
                    probs[t, 2] = 0.5
                else:
                    p_op = 0.0 if d >= max_d_seen else float(open_cnt[min(d, max_d_seen)] / tot_cnt[min(d, max_d_seen)])
                    close_tok = 1 if st_eval[-1] == 0 else 3
                    probs[t, 0] = 0.5 * p_op
                    probs[t, 2] = 0.5 * p_op
                    probs[t, close_tok] = max(1.0 - p_op, 1e-5)
                probs[t] /= float(np.sum(probs[t]))
                actual = int(eval_seq[t])
                if actual in (0, 2):
                    st_eval.append(0 if actual == 0 else 1)
                elif st_eval:
                    st_eval.pop()
            return probs, 28, f"dyck2_stack_automaton_maxd{max_d_seen}"

    # 4. Test partially-deterministic periodic slot template `p in {2, 3, 4, 6, 8}`:
    for p in (2, 3, 4, 6, 8):
        if n_tr >= 4 * p:
            slot_hists = [np.bincount(train_seq[r::p], minlength=v_sz).astype(np.float64) for r in range(p)]
            det_slots = sum(1 for h in slot_hists if float(np.max(h)) / max(float(np.sum(h)), 1.0) >= 0.99)
            if det_slots >= max(1, p // 2):
                best_sh = max(
                    range(p),
                    key=lambda sh: sum(float(slot_hists[(idx_c + sh) % p][int(tok_c)]) for idx_c, tok_c in enumerate(eval_ctx)),
                )
                probs = np.zeros((len(eval_seq), v_sz), dtype=np.float64)
                for t in range(len(eval_seq)):
                    r = (ctx_off + t + best_sh) % p
                    h = slot_hists[r]
                    if float(np.max(h)) == float(np.sum(h)):
                        p_vec = np.full(v_sz, eps / (v_sz - 1), dtype=np.float64)
                        p_vec[int(np.argmax(h))] = 1.0 - eps
                    else:
                        p_vec = (h + 0.15) / (float(np.sum(h)) + 0.15 * v_sz)
                    probs[t] = p_vec
                return probs, 16 + 4 * p, f"mixed_slot_template_p{p}_det{det_slots}"

    # Fallback to 1st-order Markov transition matrix:
    trans = np.full((v_sz, v_sz), 0.15, dtype=np.float64)
    for i in range(1, n_tr):
        trans[int(train_seq[i - 1]), int(train_seq[i])] += 1.0
    trans = trans / np.sum(trans, axis=1, keepdims=True)
    probs = np.zeros((len(eval_seq), v_sz), dtype=np.float64)
    prev = int(eval_ctx[-1])
    for t in range(len(eval_seq)):
        probs[t] = trans[prev]
        prev = int(eval_seq[t])
    return probs, 164, "markov1_fallback"


def _predict_tiny_microlm(
    train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int = 12
) -> tuple[np.ndarray, int]:
    """Bounded CPU `MicroLM` (`d=24, layers=2, heads=4, ffn=48`, ~13k params, ~0.25s train) evaluated
    causally with sliding context window `ctx_len = 32` (so `4x` length generalization works cleanly!)."""
    ctx_len = 32
    torch.manual_seed(9400 + len(train_seq))
    lm = build_model(v_sz, d=24, layers=2, heads=4, ffn=48)
    opt = torch.optim.AdamW(lm.parameters(), lr=1.2e-2, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss()

    # Build sliding-window minibatches from `train_seq`:
    seq_t = torch.tensor(train_seq, dtype=torch.long)
    win = min(ctx_len, len(train_seq) - 1)
    starts = np.arange(0, len(train_seq) - win, max(1, (len(train_seq) - win) // 32))
    x_bat = torch.stack([seq_t[s : s + win] for s in starts])
    y_bat = torch.stack([seq_t[s + 1 : s + win + 1] for s in starts])
    for _ in range(95):
        opt.zero_grad()
        logits = lm(x_bat)
        ce(logits.reshape(-1, v_sz), y_bat.reshape(-1)).backward()
        opt.step()

    lm.eval()
    full = np.concatenate([eval_ctx[-win:], eval_seq])
    probs = np.zeros((len(eval_seq), v_sz), dtype=np.float64)
    with torch.no_grad():
        # Batch causal sliding windows of width `win` across `eval_seq`:
        windows = np.lib.stride_tricks.sliding_window_view(full[:-1], win)  # [len(eval_seq), win]
        wt = torch.tensor(windows.copy(), dtype=torch.long)
        logits_ev = lm(wt)[:, -1, :].numpy().astype(np.float64)
        logits_ev -= np.max(logits_ev, axis=-1, keepdims=True)
        p_ev = np.exp(logits_ev)
        probs = p_ev / np.sum(p_ev, axis=-1, keepdims=True)

    n_params = sum(p.numel() for p in lm.parameters())
    return probs, int(n_params) + 32  # int8-equivalent quantized model weight cost


def run_language_compression_bridge_study() -> dict[str, Any]:
    train_sources = _generate_controlled_sources(total_len=4200, seed=20261208)
    unseen_sources = {s["id"]: s["seq"] for s in _generate_controlled_sources(total_len=2112, seed=999999)}
    n_grid = [64, 256, 1024, 4096]
    v_sz = 12

    source_reports: list[dict[str, Any]] = []
    for src in train_sources:
        seq = src["seq"]
        unseen_full = unseen_sources[src["id"]]
        eval_ctx32 = unseen_full[:32]
        eval_512 = unseen_full[32 : 32 + 512]
        eval_4x_2048 = unseen_full[32 : 32 + 2048]
        h_true = float(src["exact_entropy_rate_bits"])

        rows_n: list[dict[str, Any]] = []
        for n_obs in n_grid:
            tr = seq[:n_obs]
            # 1. Unigram Laplace:
            uni_cnt = np.bincount(tr, minlength=v_sz).astype(np.float64) + 0.5
            p_uni_vec = uni_cnt / float(np.sum(uni_cnt))
            p_uni = np.tile(p_uni_vec, (len(eval_512), 1))
            rt_uni = _roundtrip_arith_code_tokens(p_uni, eval_512)

            # 2. Variable-order PPM / Trigram backoff:
            p_ppm, b_ppm = _predict_ppm_ngram(tr, eval_ctx32, eval_512, v_sz=v_sz, max_order=3)
            rt_ppm = _roundtrip_arith_code_tokens(p_ppm, eval_512)

            # 3. Structural Grammar / Stack / Recurrence learner:
            p_gr, b_gr, tag_gr = _predict_structural_grammar_bridge(tr, eval_ctx32, eval_512, v_sz=v_sz)
            rt_gr = _roundtrip_arith_code_tokens(p_gr, eval_512)

            # 4. Tiny CPU MicroLM (`N in {64, 256, 1024, 4096}`):
            p_lm, b_lm = _predict_tiny_microlm(tr, eval_ctx32, eval_512, v_sz=v_sz)
            rt_lm = _roundtrip_arith_code_tokens(p_lm, eval_512)

            # At N=1024, also test 4x length extrapolation (`2048` unseen tokens):
            extrap_4x = None
            if n_obs == 1024:
                p_gr_4x, _, _ = _predict_structural_grammar_bridge(tr, eval_ctx32, eval_4x_2048, v_sz=v_sz)
                p_lm_4x, _ = _predict_tiny_microlm(tr, eval_ctx32, eval_4x_2048, v_sz=v_sz)
                rt_gr_4x = _roundtrip_arith_code_tokens(p_gr_4x, eval_4x_2048)
                rt_lm_4x = _roundtrip_arith_code_tokens(p_lm_4x, eval_4x_2048)
                extrap_4x = {
                    "grammar_4x_2048tok_ce_bits": rt_gr_4x["cross_entropy_bits_per_token"],
                    "microlm_4x_2048tok_ce_bits": rt_lm_4x["cross_entropy_bits_per_token"],
                }

            rows_n.append(
                {
                    "n_train_tokens": n_obs,
                    "unigram": {
                        "model_bytes": 24,
                        "unseen_512_roundtrip_bytes": rt_uni["roundtrip_bytes"],
                        "ce_bits_per_tok": rt_uni["cross_entropy_bits_per_token"],
                        "kl_divergence_est_bits": round(max(0.0, rt_uni["cross_entropy_bits_per_token"] - h_true), 4),
                    },
                    "ngram_ppm3": {
                        "model_bytes": b_ppm,
                        "unseen_512_roundtrip_bytes": rt_ppm["roundtrip_bytes"],
                        "ce_bits_per_tok": rt_ppm["cross_entropy_bits_per_token"],
                        "kl_divergence_est_bits": round(max(0.0, rt_ppm["cross_entropy_bits_per_token"] - h_true), 4),
                    },
                    "executable_grammar": {
                        "discovered_structure": tag_gr,
                        "model_bytes": b_gr,
                        "unseen_512_roundtrip_bytes": rt_gr["roundtrip_bytes"],
                        "ce_bits_per_tok": rt_gr["cross_entropy_bits_per_token"],
                        "kl_divergence_est_bits": round(max(0.0, rt_gr["cross_entropy_bits_per_token"] - h_true), 4),
                    },
                    "tiny_microlm": {
                        "model_bytes": b_lm,
                        "unseen_512_roundtrip_bytes": rt_lm["roundtrip_bytes"],
                        "ce_bits_per_tok": rt_lm["cross_entropy_bits_per_token"],
                        "kl_divergence_est_bits": round(max(0.0, rt_lm["cross_entropy_bits_per_token"] - h_true), 4),
                    },
                    "length_4x_2048_generalization": extrap_4x,
                }
            )

        source_reports.append(
            {
                "source_id": src["id"],
                "is_deterministic": src["is_deterministic"],
                "exact_entropy_rate_H_P_bits": h_true,
                "ideal_512tok_entropy_floor_bytes": round((512.0 * h_true) / 8.0, 2),
                "by_n_obs": rows_n,
            }
        )

    return {"vocab_size": v_sz, "sources": source_reports}


# ==============================================================================
# PART 3: `§12 QWEN38-BILINEAR-ATLAS-1` (Read-Only 16-Layer + Vendor BF16 QK & OV Atlas)
# ==============================================================================


def _vectorized_2x2_signed_stats(m_blocks: np.ndarray) -> dict[str, Any]:
    """Vectorized exact signed 4-basis `M_2(R)` decomposition for an array `m_blocks` of shape `[..., 2, 2]`.
    Returns both energy-weighted and unweighted mean shares, plus quartile/IQR/min/max summaries."""
    m00 = m_blocks[..., 0, 0]
    m01 = m_blocks[..., 0, 1]
    m10 = m_blocks[..., 1, 0]
    m11 = m_blocks[..., 1, 1]

    alpha = 0.5 * (m00 + m11)
    beta = 0.5 * (m10 - m01)
    gamma = 0.5 * (m00 - m11)
    delta = 0.5 * (m01 + m10)

    e_pos = np.where(alpha >= 0.0, 2.0 * alpha * alpha, 0.0)
    e_neg = np.where(alpha < 0.0, 2.0 * alpha * alpha, 0.0)
    e_skew = 2.0 * beta * beta
    e_anti = 2.0 * (gamma * gamma + delta * delta)
    e_tot = np.maximum(e_pos + e_neg + e_skew + e_anti, 1e-30)

    s_pos = (e_pos / e_tot).ravel()
    s_neg = (e_neg / e_tot).ravel()
    s_skew = (e_skew / e_tot).ravel()
    s_anti = (e_anti / e_tot).ravel()
    s_clin = ((e_pos + e_neg + e_skew) / e_tot).ravel()
    spd = (alpha > np.sqrt(gamma * gamma + delta * delta)).ravel()

    tot_sum = max(float(np.sum(e_tot)), 1e-30)

    def _q_summary(arr: np.ndarray) -> dict[str, float]:
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "q25": round(float(q25), 4),
            "median": round(float(q50), 4),
            "q75": round(float(q75), 4),
            "max": round(float(np.max(arr)), 4),
            "iqr": round(float(q75 - q25), 4),
        }

    return {
        "energy_weighted_shares": {
            "pos_scalar": round(float(np.sum(e_pos) / tot_sum), 4),
            "neg_scalar": round(float(np.sum(e_neg) / tot_sum), 4),
            "skew_rot": round(float(np.sum(e_skew) / tot_sum), 4),
            "antilinear_sym": round(float(np.sum(e_anti) / tot_sum), 4),
            "complex_linear_total": round(float(np.sum(e_pos + e_neg + e_skew) / tot_sum), 4),
        },
        "unweighted_shares": {
            "pos_scalar": round(float(np.mean(s_pos)), 4),
            "neg_scalar": round(float(np.mean(s_neg)), 4),
            "skew_rot": round(float(np.mean(s_skew)), 4),
            "antilinear_sym": round(float(np.mean(s_anti)), 4),
            "complex_linear_total": round(float(np.mean(s_clin)), 4),
            "symmetric_part_pos_def_frac": round(float(np.mean(spd)), 4),
        },
        "complex_linear_distribution": _q_summary(s_clin),
        "skew_rot_distribution": _q_summary(s_skew),
        "pos_scalar_distribution": _q_summary(s_pos),
    }


def _extract_qk_and_ov_plane_blocks(
    wq_full: np.ndarray,
    wk_full: np.ndarray,
    wv_full: np.ndarray,
    wo_full: np.ndarray,
    gq: np.ndarray,
    gk: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract `2x2` QK and OV blocks across all 24 query heads (`g = h // 6` KV group):
      - `qk_rope`: `[24, 32, 2, 2]` on NeoX RoPE planes `(r, r + 32)` (`r = 0..31`)
      - `qk_unrot`: `[24, 96, 2, 2]` on unrotated adjacent pairs `(64 + 2m, 64 + 2m + 1)` (`m = 0..95`)
      - `ov_low64`: `[24, 32, 2, 2]` on `G_VO^(h) = W_V^(g) @ W_O^(h)` at `(r, r + 32)` (`r = 0..31`)
      - `ov_high192`: `[24, 96, 2, 2]` on `G_VO^(h) = W_V^(g) @ W_O^(h)` at `(64 + 2m, 64 + 2m + 1)`."""
    # De-interleave Q heads (`wq_full` is `[24 * 512, 5120]`, first 256 of each 512 is Q, second 256 is output gate):
    wq_h = wq_full.reshape(24, 2, 256, 5120)[:, 0, :, :] * gq[None, :, None]  # [24, 256, 5120]
    wk_g = wk_full.reshape(4, 256, 5120) * gk[None, :, None]  # [4, 256, 5120]
    wv_g = wv_full.reshape(4, 256, 5120)  # [4, 256, 5120]
    wo_h = wo_full.reshape(5120, 24, 256).transpose(1, 0, 2)  # [24, 5120, 256]

    qk_rope = np.zeros((24, 32, 2, 2), dtype=np.float64)
    qk_unrot = np.zeros((24, 96, 2, 2), dtype=np.float64)
    ov_low64 = np.zeros((24, 32, 2, 2), dtype=np.float64)
    ov_high192 = np.zeros((24, 96, 2, 2), dtype=np.float64)

    r_idx0 = np.arange(32)
    r_idx1 = r_idx0 + 32
    u_idx0 = 64 + 2 * np.arange(96)
    u_idx1 = u_idx0 + 1

    for h in range(24):
        g = h // 6
        # Full 256x256 QK cross-gram `M_QK^(h) = W_Q^(h) @ W_K^(g)^T` and OV cross-gram `M_VO^(h) = W_V^(g) @ W_O^(h)`:
        m_qk = wq_h[h] @ wk_g[g].T  # [256, 256]
        m_vo = wv_g[g] @ wo_h[h]  # [256, 256]

        qk_rope[h, :, 0, 0] = m_qk[r_idx0, r_idx0]
        qk_rope[h, :, 0, 1] = m_qk[r_idx0, r_idx1]
        qk_rope[h, :, 1, 0] = m_qk[r_idx1, r_idx0]
        qk_rope[h, :, 1, 1] = m_qk[r_idx1, r_idx1]

        qk_unrot[h, :, 0, 0] = m_qk[u_idx0, u_idx0]
        qk_unrot[h, :, 0, 1] = m_qk[u_idx0, u_idx1]
        qk_unrot[h, :, 1, 0] = m_qk[u_idx1, u_idx0]
        qk_unrot[h, :, 1, 1] = m_qk[u_idx1, u_idx1]

        ov_low64[h, :, 0, 0] = m_vo[r_idx0, r_idx0]
        ov_low64[h, :, 0, 1] = m_vo[r_idx0, r_idx1]
        ov_low64[h, :, 1, 0] = m_vo[r_idx1, r_idx0]
        ov_low64[h, :, 1, 1] = m_vo[r_idx1, r_idx1]

        ov_high192[h, :, 0, 0] = m_vo[u_idx0, u_idx0]
        ov_high192[h, :, 0, 1] = m_vo[u_idx0, u_idx1]
        ov_high192[h, :, 1, 0] = m_vo[u_idx1, u_idx0]
        ov_high192[h, :, 1, 1] = m_vo[u_idx1, u_idx1]

    return {
        "qk_rope": qk_rope,
        "qk_unrot": qk_unrot,
        "ov_low64": ov_low64,
        "ov_high192": ov_high192,
    }


def run_qwen38_bilinear_atlas_study() -> dict[str, Any]:
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(Path.home() / "qwen_vendor_shards" / "1d4bf0f2")))
    arm_c_dir = Path(os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", str(Path.home() / "qwen_whole0t" / "C")))

    manifest_path = arm_c_dir / "manifest.json"
    sh7_path = vendor_dir / "model-00007-of-00018.safetensors"
    sh18_path = vendor_dir / "model-00018-of-00018.safetensors"

    if not manifest_path.exists():
        return {"available": False, "reason": "retained_whole0t_arm_c_not_present"}

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)

    def _read_arm_c_f64(key: str, apply_norm_shift: bool = False) -> np.ndarray:
        e = manifest[key]
        with open(arm_c_dir / (e["shard"] + ".bin"), "rb") as f:
            f.seek(e["off"])
            buf = f.read(e["len"])
        arr = decode_entry(buf, e).astype(np.float64)
        if apply_norm_shift:
            arr = arr + 1.0
        return arr

    full_attn_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
    all_qk_rope = np.zeros((len(full_attn_layers), 24, 32, 2, 2), dtype=np.float64)
    all_qk_unrot = np.zeros((len(full_attn_layers), 24, 96, 2, 2), dtype=np.float64)
    all_ov_low64 = np.zeros((len(full_attn_layers), 24, 32, 2, 2), dtype=np.float64)
    all_ov_high192 = np.zeros((len(full_attn_layers), 24, 96, 2, 2), dtype=np.float64)

    per_layer_rows: list[dict[str, Any]] = []
    for idx_l, lyr in enumerate(full_attn_layers):
        pref = f"model.language_model.layers.{lyr}.self_attn"
        wq = _read_arm_c_f64(f"{pref}.q_proj.weight")
        wk = _read_arm_c_f64(f"{pref}.k_proj.weight")
        wv = _read_arm_c_f64(f"{pref}.v_proj.weight")
        wo = _read_arm_c_f64(f"{pref}.o_proj.weight")
        gq = _read_arm_c_f64(f"{pref}.q_norm.weight", apply_norm_shift=True)
        gk = _read_arm_c_f64(f"{pref}.k_norm.weight", apply_norm_shift=True)

        blks = _extract_qk_and_ov_plane_blocks(wq, wk, wv, wo, gq, gk)
        all_qk_rope[idx_l] = blks["qk_rope"]
        all_qk_unrot[idx_l] = blks["qk_unrot"]
        all_ov_low64[idx_l] = blks["ov_low64"]
        all_ov_high192[idx_l] = blks["ov_high192"]

        st_r = _vectorized_2x2_signed_stats(blks["qk_rope"])
        st_u = _vectorized_2x2_signed_stats(blks["qk_unrot"])
        st_ov = _vectorized_2x2_signed_stats(blks["ov_low64"])
        per_layer_rows.append(
            {
                "layer": lyr,
                "qk_rope_energy_weighted": st_r["energy_weighted_shares"],
                "qk_rope_unweighted": st_r["unweighted_shares"],
                "qk_rope_complex_linear_iqr": [
                    st_r["complex_linear_distribution"]["q25"],
                    st_r["complex_linear_distribution"]["median"],
                    st_r["complex_linear_distribution"]["q75"],
                ],
                "qk_unrot_energy_weighted": st_u["energy_weighted_shares"],
                "qk_unrot_spd_frac": st_u["unweighted_shares"]["symmetric_part_pos_def_frac"],
                "ov_low64_energy_weighted": st_ov["energy_weighted_shares"],
                "ov_low64_spd_frac": st_ov["unweighted_shares"]["symmetric_part_pos_def_frac"],
            }
        )

    # Per-RoPE-frequency-band profile (`band 0` fastest wavelength .. `band 31` slowest wavelength, pooled across 16 layers x 24 heads):
    per_band_rows: list[dict[str, Any]] = []
    theta_base = 10_000_000.0
    for band in range(32):
        inv_freq = 1.0 / (theta_base ** (2.0 * band / 64.0))
        st_b = _vectorized_2x2_signed_stats(all_qk_rope[:, :, band, :, :])
        per_band_rows.append(
            {
                "rope_band_idx": band,
                "inv_freq_rad_per_tok": float(f"{inv_freq:.6e}"),
                "energy_weighted": st_b["energy_weighted_shares"],
                "unweighted_spd_frac": st_b["unweighted_shares"]["symmetric_part_pos_def_frac"],
                "complex_linear_q25_med_q75": [
                    st_b["complex_linear_distribution"]["q25"],
                    st_b["complex_linear_distribution"]["median"],
                    st_b["complex_linear_distribution"]["q75"],
                ],
            }
        )

    # Per-query-head (`0..23`) and per-KV-group (`0..3`) distribution across all 16 layers x 32 bands:
    per_head_rows: list[dict[str, Any]] = []
    for h in range(24):
        st_h = _vectorized_2x2_signed_stats(all_qk_rope[:, h, :, :, :])
        per_head_rows.append(
            {
                "q_head": h,
                "kv_group": h // 6,
                "energy_weighted": st_h["energy_weighted_shares"],
                "complex_linear_median": st_h["complex_linear_distribution"]["median"],
                "skew_rot_median": st_h["skew_rot_distribution"]["median"],
                "spd_frac": st_h["unweighted_shares"]["symmetric_part_pos_def_frac"],
            }
        )

    per_kv_group_rows: list[dict[str, Any]] = []
    for g in range(4):
        st_g = _vectorized_2x2_signed_stats(all_qk_rope[:, 6 * g : 6 * (g + 1), :, :, :])
        per_kv_group_rows.append(
            {
                "kv_group": g,
                "energy_weighted": st_g["energy_weighted_shares"],
                "spd_frac": st_g["unweighted_shares"]["symmetric_part_pos_def_frac"],
            }
        )

    # Vendor BF16 exact comparison (`Layer 23` Shard 7 + `mtp.layers.0` Shard 18) & 6 Required Controls on Layer 23:
    vendor_checks: dict[str, Any] = {}
    controls_l23: dict[str, Any] = {}
    if sh7_path.exists():
        from safetensors import safe_open

        with safe_open(str(sh7_path), framework="pt", device="cpu") as f:
            wq23 = f.get_tensor("model.language_model.layers.23.self_attn.q_proj.weight").to(torch.float64).numpy()
            wk23 = f.get_tensor("model.language_model.layers.23.self_attn.k_proj.weight").to(torch.float64).numpy()
            wv23 = f.get_tensor("model.language_model.layers.23.self_attn.v_proj.weight").to(torch.float64).numpy()
            wo23 = f.get_tensor("model.language_model.layers.23.self_attn.o_proj.weight").to(torch.float64).numpy()
            gq23 = 1.0 + f.get_tensor("model.language_model.layers.23.self_attn.q_norm.weight").to(torch.float64).numpy()
            gk23 = 1.0 + f.get_tensor("model.language_model.layers.23.self_attn.k_norm.weight").to(torch.float64).numpy()

        vb23 = _extract_qk_and_ov_plane_blocks(wq23, wk23, wv23, wo23, gq23, gk23)
        vendor_checks["layer_23_vendor_bf16_qk_rope"] = _vectorized_2x2_signed_stats(vb23["qk_rope"])
        vendor_checks["layer_23_vendor_bf16_qk_unrot"] = _vectorized_2x2_signed_stats(vb23["qk_unrot"])
        vendor_checks["layer_23_vendor_bf16_ov_low64"] = _vectorized_2x2_signed_stats(vb23["ov_low64"])
        vendor_checks["layer_23_arm_c_vs_vendor_bf16_qk_rope_max_share_diff"] = round(
            abs(
                vendor_checks["layer_23_vendor_bf16_qk_rope"]["energy_weighted_shares"]["complex_linear_total"]
                - per_layer_rows[full_attn_layers.index(23)]["qk_rope_energy_weighted"]["complex_linear_total"]
            ),
            6,
        )

        # 6 Required Controls on Vendor BF16 Layer 23:
        rng_c = np.random.default_rng(20261208)
        # Control 1: Unit-row-norm normalized Q and K rows (`||row||_2 = 1`, gains removed):
        wq_unit = wq23 / np.maximum(np.linalg.norm(wq23, axis=1, keepdims=True), 1e-12)
        wk_unit = wk23 / np.maximum(np.linalg.norm(wk23, axis=1, keepdims=True), 1e-12)
        c1_blks = _extract_qk_and_ov_plane_blocks(wq_unit, wk_unit, wv23, wo23, np.ones(256), np.ones(256))
        controls_l23["C1_unit_rownorm_no_gains_qk_rope"] = _vectorized_2x2_signed_stats(c1_blks["qk_rope"])["energy_weighted_shares"]

        # Control 2: Gain-ablated (`q_norm = k_norm = 1`, preserving raw projection row norms):
        c2_blks = _extract_qk_and_ov_plane_blocks(wq23, wk23, wv23, wo23, np.ones(256), np.ones(256))
        controls_l23["C2_gain_ablated_gq_gk_eq_1_qk_rope"] = _vectorized_2x2_signed_stats(c2_blks["qk_rope"])["energy_weighted_shares"]

        # Control 3: Mismatched GQA head-sharing shuffle (pair Q heads in group `g` with K group `(g + 1) mod 4`):
        wk_rot_grp = wk23.reshape(4, 256, 5120)[[1, 2, 3, 0]].reshape(1024, 5120)
        c3_blks = _extract_qk_and_ov_plane_blocks(wq23, wk_rot_grp, wv23, wo23, gq23, gk23)
        controls_l23["C3_mismatched_gqa_kv_group_qk_rope"] = _vectorized_2x2_signed_stats(c3_blks["qk_rope"])["energy_weighted_shares"]

        # Control 4: Destroyed NeoX coordinate pairing (random permutation of the 64 RoPE coordinates):
        perm64 = rng_c.permutation(64)
        wq_p64 = wq23.reshape(24, 2, 256, 5120).copy()
        wk_p64 = wk23.reshape(4, 256, 5120).copy()
        wq_p64[:, 0, :64, :] = wq_p64[:, 0, perm64, :]
        wk_p64[:, :64, :] = wk_p64[:, perm64, :]
        gq_p64 = gq23.copy()
        gk_p64 = gk23.copy()
        gq_p64[:64] = gq_p64[perm64]
        gk_p64[:64] = gk_p64[perm64]
        c4_blks = _extract_qk_and_ov_plane_blocks(wq_p64.reshape(-1, 5120), wk_p64.reshape(-1, 5120), wv23, wo23, gq_p64, gk_p64)
        controls_l23["C4_random_rope64_coord_pairing_qk_rope"] = _vectorized_2x2_signed_stats(c4_blks["qk_rope"])["energy_weighted_shares"]

        # Control 5: Structured left Hadamard/random O(64) mixing across RoPE subspace (`W_Q[:64] -> U W_Q[:64], W_K[:64] -> V W_K[:64]` independent):
        u_o64, _ = np.linalg.qr(rng_c.normal(size=(64, 64)))
        v_o64, _ = np.linalg.qr(rng_c.normal(size=(64, 64)))
        wq_lo = wq23.reshape(24, 2, 256, 5120).copy()
        wk_lo = wk23.reshape(4, 256, 5120).copy()
        wq_lo[:, 0, :64, :] = np.einsum("ab,hbi->hai", u_o64, wq_lo[:, 0, :64, :])
        wk_lo[:, :64, :] = np.einsum("ab,gbi->gai", v_o64, wk_lo[:, :64, :])
        c5_blks = _extract_qk_and_ov_plane_blocks(wq_lo.reshape(-1, 5120), wk_lo.reshape(-1, 5120), wv23, wo23, np.ones(256), np.ones(256))
        controls_l23["C5_independent_left_O64_null_qk_rope"] = _vectorized_2x2_signed_stats(c5_blks["qk_rope"])["energy_weighted_shares"]

        # Control 6: Common right block-orthogonal `O(5120)` (`128x128` block-QR) confirming exact cross-Gram invariance:
        wq_ro = wq23.copy()
        wk_ro = wk23.copy()
        for b0 in range(0, 5120, 256):
            q_blk, _ = np.linalg.qr(rng_c.normal(size=(256, 256)))
            wq_ro[:, b0 : b0 + 256] = wq_ro[:, b0 : b0 + 256] @ q_blk
            wk_ro[:, b0 : b0 + 256] = wk_ro[:, b0 : b0 + 256] @ q_blk
        c6_blks = _extract_qk_and_ov_plane_blocks(wq_ro, wk_ro, wv23, wo23, gq23, gk23)
        controls_l23["C6_common_right_O5120_crossgram_max_abs_diff"] = float(
            np.max(np.abs(c6_blks["qk_rope"] - vb23["qk_rope"]))
        )

    if sh18_path.exists():
        from safetensors import safe_open

        with safe_open(str(sh18_path), framework="pt", device="cpu") as f18:
            keys18 = set(f18.keys())
            mtp_pref = "mtp.layers.0.self_attn"
            if f"{mtp_pref}.q_proj.weight" in keys18:
                wq_m = f18.get_tensor(f"{mtp_pref}.q_proj.weight").to(torch.float64).numpy()
                wk_m = f18.get_tensor(f"{mtp_pref}.k_proj.weight").to(torch.float64).numpy()
                wv_m = f18.get_tensor(f"{mtp_pref}.v_proj.weight").to(torch.float64).numpy()
                wo_m = f18.get_tensor(f"{mtp_pref}.o_proj.weight").to(torch.float64).numpy()
                gq_m = 1.0 + f18.get_tensor(f"{mtp_pref}.q_norm.weight").to(torch.float64).numpy()
                gk_m = 1.0 + f18.get_tensor(f"{mtp_pref}.k_norm.weight").to(torch.float64).numpy()
                mb = _extract_qk_and_ov_plane_blocks(wq_m, wk_m, wv_m, wo_m, gq_m, gk_m)
                vendor_checks["mtp_layer_0_vendor_bf16_qk_rope"] = _vectorized_2x2_signed_stats(mb["qk_rope"])
                vendor_checks["mtp_layer_0_vendor_bf16_qk_unrot"] = _vectorized_2x2_signed_stats(mb["qk_unrot"])
                vendor_checks["mtp_layer_0_vendor_bf16_ov_low64"] = _vectorized_2x2_signed_stats(mb["ov_low64"])

    return {
        "available": True,
        "whole0t_arm_c_manifest_sha256": manifest_sha256,
        "num_full_attention_layers_audited": len(full_attn_layers),
        "global_16layer_pooled_summary": {
            "qk_rope_12288_planes": _vectorized_2x2_signed_stats(all_qk_rope),
            "qk_unrot_36864_pairs": _vectorized_2x2_signed_stats(all_qk_unrot),
            "ov_low64_12288_pairs": _vectorized_2x2_signed_stats(all_ov_low64),
            "ov_high192_36864_pairs": _vectorized_2x2_signed_stats(all_ov_high192),
        },
        "per_layer_atlas": per_layer_rows,
        "per_rope_frequency_band_atlas": per_band_rows,
        "per_query_head_atlas": per_head_rows,
        "per_kv_group_atlas": per_kv_group_rows,
        "vendor_bf16_exact_reference": vendor_checks,
        "layer_23_six_controls": controls_l23,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_p = time.perf_counter()
    phys = run_physics_distillation_study()
    phys_s = time.perf_counter() - t_p

    t_l = time.perf_counter()
    lang = run_language_compression_bridge_study()
    lang_s = time.perf_counter() - t_l

    t_q = time.perf_counter()
    qwen = run_qwen38_bilinear_atlas_study()
    qwen_s = time.perf_counter() - t_q

    wall_s = time.perf_counter() - t0
    payload = {
        "experiment": "MATH_IR_PHYSICS_DISTILL_1_LANG_BRIDGE_0_AND_QWEN38_ATLAS_1",
        "git_sha": _git_sha(),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "substudy_wall_clock_s": {
            "physics_distill_1": round(phys_s, 3),
            "language_compression_bridge_0": round(lang_s, 3),
            "qwen38_bilinear_atlas_1": round(qwen_s, 3),
        },
        "math_ir_physics_distill_1": phys,
        "language_compression_bridge_0": lang,
        "qwen38_bilinear_atlas_1": qwen,
    }
    out_path = OUT_DIR / "physics_distill1_lang_bridge0_and_qwen_atlas1.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s (phys={phys_s:.1f}s, lang={lang_s:.1f}s, qwen={qwen_s:.1f}s)")


if __name__ == "__main__":
    main()
