"""Phase D `§11 QWEN38-BILINEAR-QK-0` & `§12 MULTILAYER-CERT-TAYLOR-0`:

1. `QWEN38-BILINEAR-QK-0`: Strictly read-only functional bilinear attention geometry
   analysis on actual retained `Qwen3.8-27B` Layer-23 full-attention weights (`H_Q = 24`,
   `H_KV = 4`, `6:1` GQA, interleaved `[256 Q, 256 gate]` `q_proj`, zero-centered
   `1.0 + q_norm`/`k_norm`, `rotary_dim = 64` NeoX half-split `32` planes, `theta = 1e7`).
   Measures exact SVD spectrum of the `5120 x 5120` joint bilinear operator
   `(1/16) * W_Q^T D_q R_Delta D_k W_K` via lossless QR reduction, residual-basis-invariant
   `2x2` plane cross-gram Wirtinger structure `U_{Q,r} U_{K,r}^T` vs unrotated & Gaussian
   random controls, GQA intra-group subspace overlap, and RMSNorm-coupled normalized score
   vs bilinear numerator rank/softmax approximation.
2. `MULTILAYER-CERT-TAYLOR-0`: Evaluates Stage-1 Exact Hash-Consed Shared-Subexpression
   DAG Cancellation + Stage-2 Outward-Rounded `mpmath.iv` 2nd-Order Quadratic Taylor Models
   against Lipschitz, Naive 2D Interval, 1st-Order Zonotope (No-DAG), and 1st-Order Zonotope
   (Exact-DAG) across 6 2D benchmarks including cross-family `MathIRProgram` vs `MultilayerTanhMLP`.
Emits `logs/research_2026_12_07d/qwen38_bilinear_qk0_and_cert_taylor0.json`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from llmopt.weightspace.math_ir import discover_math_ir_blind
from llmopt.weightspace.multilayer_cert import (
    MultilayerTanhMLP,
    certify_2d_sup_diff_taylor_dag,
    reduce_multilayer_tanh_mlp,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs" / "research_2026_12_07d"


def _neox_partial_rope_matrix_64(delta_pos: float, rope_theta: float = 1e7) -> np.ndarray:
    """Exact 64x64 NeoX half-split rotary matrix pairing `(r, r + 32)` for `r in 0..31`."""
    r_mat = np.zeros((64, 64), dtype=np.float64)
    for r in range(32):
        omega = rope_theta ** (-float(r) / 32.0)
        ang = float(delta_pos) * omega
        c_a, s_a = math.cos(ang), math.sin(ang)
        r_mat[r, r] = c_a
        r_mat[r, r + 32] = -s_a
        r_mat[r + 32, r] = s_a
        r_mat[r + 32, r + 32] = c_a
    return r_mat


def _exact_bilinear_sv_via_qr(u_left: np.ndarray, m_core: np.ndarray, v_right: np.ndarray) -> np.ndarray:
    """Exact nonzero singular values of `u_left.T @ m_core @ v_right` (`5120 x 5120`)
    where `u_left, v_right` have shape `(d_h, 5120)` (`d_h <= 256`) and `m_core` is `(d_h, d_h)`:
    If `u_left.T = Q_L R_L` and `v_right.T = Q_R R_R` (`Q_L, Q_R` orthonormal columns), then
    `u_left.T @ m_core @ v_right = Q_L @ (R_L @ m_core @ R_R.T) @ Q_R.T`, which has the EXACT
    same nonzero singular values as the `d_h x d_h` matrix `R_L @ m_core @ R_R.T`!"""
    r_l = np.linalg.qr(u_left.T, mode="r")  # [d_h, d_h]
    r_r = np.linalg.qr(v_right.T, mode="r")  # [d_h, d_h]
    core_small = r_l @ m_core @ r_r.T
    return np.linalg.svd(core_small, compute_uv=False)


def _sv_metrics(sv: np.ndarray) -> dict[str, float | int]:
    sv_pos = np.maximum(sv, 0.0)
    e = sv_pos * sv_pos
    tot_e = max(float(np.sum(e)), 1e-30)
    cum = np.cumsum(e) / tot_e
    # Participation ratio on singular-value energy (squared singular values = eigenvalues of B^T B)
    # AND on singular values directly (nuclear/Frobenius effective rank):
    pr_sv = float((np.sum(sv_pos) ** 2) / max(float(np.sum(e)), 1e-30))
    pr_e = float((tot_e**2) / max(float(np.sum(e * e)), 1e-30))
    return {
        "max_sv": float(sv_pos[0]) if len(sv_pos) else 0.0,
        "nuclear_frob_effective_rank": pr_sv,
        "energy_participation_ratio": pr_e,
        "k90_energy_rank": int(np.searchsorted(cum, 0.90) + 1),
        "k95_energy_rank": int(np.searchsorted(cum, 0.95) + 1),
        "k99_energy_rank": int(np.searchsorted(cum, 0.99) + 1),
    }


def _plane_2x2_wirtinger_anti_mass(u_q_2xd: np.ndarray, u_k_2xd: np.ndarray) -> tuple[float, float]:
    """Compute O(5120)-basis-invariant `2x2` plane cross-gram `M = U_Q @ U_K.T`
    and return `(wirtinger_anti_mass, frob_norm_sq)`:
      `M = M_c + M_a`, where `||M_c||_F^2 = 0.5*((m00 + m11)^2 + (m01 - m10)^2)`
      and `||M_a||_F^2 = 0.5*((m00 - m11)^2 + (m01 + m10)^2)`."""
    m = u_q_2xd @ u_k_2xd.T  # [2, 2]
    m00, m01, m10, m11 = float(m[0, 0]), float(m[0, 1]), float(m[1, 0]), float(m[1, 1])
    mc_sq = 0.5 * ((m00 + m11) ** 2 + (m01 - m10) ** 2)
    ma_sq = 0.5 * ((m00 - m11) ** 2 + (m01 + m10) ** 2)
    tot = mc_sq + ma_sq
    return (ma_sq / max(tot, 1e-30)), tot


def run_section11_qwen38_bilinear_qk() -> dict[str, Any]:
    """§11 `QWEN38-BILINEAR-QK-0`: Read-only Layer-23 joint QK bilinear geometry."""
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(Path.home() / "qwen_vendor_shards" / "1d4bf0f2")))
    if not vendor_dir.exists():
        return {"available": False, "reason": "Vendor shards directory not present locally"}

    from safetensors import safe_open

    wanted = {
        "q_proj": "model.language_model.layers.23.self_attn.q_proj.weight",
        "k_proj": "model.language_model.layers.23.self_attn.k_proj.weight",
        "q_norm": "model.language_model.layers.23.self_attn.q_norm.weight",
        "k_norm": "model.language_model.layers.23.self_attn.k_norm.weight",
    }
    loaded: dict[str, np.ndarray] = {}
    for sf_path in sorted(vendor_dir.glob("*.safetensors")):
        if len(loaded) == len(wanted):
            break
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            skeys = set(sf.keys())
            for short_k, full_k in wanted.items():
                if short_k not in loaded and full_k in skeys:
                    loaded[short_k] = sf.get_tensor(full_k).to(torch.float32).numpy().astype(np.float64)

    if "q_proj" not in loaded or "k_proj" not in loaded:
        return {"available": False, "reason": "Layer-23 q_proj/k_proj not found in shards"}

    q_proj_full = loaded["q_proj"]  # [12288, 5120] = 24 * [256 Q, 256 gate]
    k_proj_full = loaded["k_proj"]  # [1024, 5120]  = 4 * [256 K]
    assert q_proj_full.shape == (12288, 5120) and k_proj_full.shape == (1024, 5120)

    # Zero-centered Qwen3NextRMSNorm gains `gamma = 1.0 + weight` (`[256]`):
    gamma_q = 1.0 + loaded["q_norm"].reshape(256) if "q_norm" in loaded else np.ones(256, dtype=np.float64)
    gamma_k = 1.0 + loaded["k_norm"].reshape(256) if "k_norm" in loaded else np.ones(256, dtype=np.float64)

    # Split interleaved q_proj into pure Query heads `[24, 256, 5120]` and Output-Gate heads `[24, 256, 5120]`:
    q_reshaped = q_proj_full.reshape(24, 512, 5120)
    wq_heads = q_reshaped[:, :256, :]  # [24, 256, 5120]
    wgate_heads = q_reshaped[:, 256:, :]  # [24, 256, 5120]
    wk_groups = k_proj_full.reshape(4, 256, 5120)  # [4, 256, 5120]

    # Matched-norm Gaussian random-matrix negative control (`24` Q heads, `4` KV groups, same gamma_q/gamma_k):
    rng = np.random.default_rng(20261207)
    q_std = float(np.std(wq_heads))
    k_std = float(np.std(wk_groups))
    wq_rand = rng.normal(0.0, q_std, size=wq_heads.shape)
    wk_rand = rng.normal(0.0, k_std, size=wk_groups.shape)

    eye_256 = np.eye(256, dtype=np.float64)
    eye_192 = np.eye(192, dtype=np.float64)
    r64_d16 = _neox_partial_rope_matrix_64(16.0)
    r64_d128 = _neox_partial_rope_matrix_64(128.0)

    full_core_d0 = eye_256.copy()
    full_core_d16 = eye_256.copy()
    full_core_d16[:64, :64] = r64_d16
    full_core_d128 = eye_256.copy()
    full_core_d128[:64, :64] = r64_d128

    per_head_rows: list[dict[str, Any]] = []
    rand_full_k95: list[int] = []
    rand_full_pr: list[float] = []
    rand_rope_k95: list[int] = []
    rand_unrot_k95: list[int] = []

    rope_plane_antimasses: list[float] = []
    rope_plane_weights: list[float] = []
    unrot_plane_antimasses: list[float] = []
    rand_plane_antimasses: list[float] = []

    for h in range(24):
        g = h // 6
        uq = gamma_q[:, None] * wq_heads[h]  # [256, 5120]
        uk = gamma_k[:, None] * wk_groups[g]  # [256, 5120]

        sv_full_d0 = _exact_bilinear_sv_via_qr(uq, full_core_d0 / 16.0, uk)
        sv_full_d16 = _exact_bilinear_sv_via_qr(uq, full_core_d16 / 16.0, uk)
        sv_full_d128 = _exact_bilinear_sv_via_qr(uq, full_core_d128 / 16.0, uk)
        sv_rope_d16 = _exact_bilinear_sv_via_qr(uq[:64], r64_d16 / 16.0, uk[:64])
        sv_unrot = _exact_bilinear_sv_via_qr(uq[64:], eye_192 / 16.0, uk[64:])

        m_d0 = _sv_metrics(sv_full_d0)
        m_d16 = _sv_metrics(sv_full_d16)
        m_d128 = _sv_metrics(sv_full_d128)
        m_rope = _sv_metrics(sv_rope_d16)
        m_unrot = _sv_metrics(sv_unrot)

        # Matched Gaussian control for head h:
        uqr = gamma_q[:, None] * wq_rand[h]
        ukr = gamma_k[:, None] * wk_rand[g]
        mr_full = _sv_metrics(_exact_bilinear_sv_via_qr(uqr, full_core_d16 / 16.0, ukr))
        mr_rope = _sv_metrics(_exact_bilinear_sv_via_qr(uqr[:64], r64_d16 / 16.0, ukr[:64]))
        mr_unrot = _sv_metrics(_exact_bilinear_sv_via_qr(uqr[64:], eye_192 / 16.0, ukr[64:]))
        rand_full_k95.append(int(mr_full["k95_energy_rank"]))
        rand_full_pr.append(float(mr_full["nuclear_frob_effective_rank"]))
        rand_rope_k95.append(int(mr_rope["k95_energy_rank"]))
        rand_unrot_k95.append(int(mr_unrot["k95_energy_rank"]))

        # O(5120)-invariant 2x2 plane cross-gram Wirtinger anti-mass on the 32 NeoX RoPE planes `(r, r+32)`:
        head_rope_am: list[float] = []
        for r in range(32):
            idx_pair = [r, r + 32]
            am, w_sq = _plane_2x2_wirtinger_anti_mass(uq[idx_pair], uk[idx_pair])
            head_rope_am.append(am)
            rope_plane_antimasses.append(am)
            rope_plane_weights.append(w_sq)

            am_r, _ = _plane_2x2_wirtinger_anti_mass(uqr[idx_pair], ukr[idx_pair])
            rand_plane_antimasses.append(am_r)

        # Compare against 32 half-split pairs `[64 + r, 64 + 32 + r]` in the unrotated `[64..256)` block:
        for r in range(32):
            idx_un = [64 + r, 96 + r]
            am_u, _ = _plane_2x2_wirtinger_anti_mass(uq[idx_un], uk[idx_un])
            unrot_plane_antimasses.append(am_u)

        per_head_rows.append(
            {
                "head": h,
                "kv_group": g,
                "full_256d_delta0": m_d0,
                "full_256d_delta16": m_d16,
                "full_256d_delta128": m_d128,
                "partial_rope_64d_delta16": m_rope,
                "unrotated_192d": m_unrot,
                "mean_2x2_crossgram_wirtinger_antimass_rope32": float(np.mean(head_rope_am)),
            }
        )

    # GQA 6:1 Shared-Key Query Subspace Overlap:
    # For each head h, extract top-32 right singular vectors in R^5120 (`V_h` shape `32 x 5120`) of `D_q W_{Q,h}`:
    top_vs: list[np.ndarray] = []
    for h in range(24):
        uq = gamma_q[:, None] * wq_heads[h]
        # Economy SVD of 256 x 5120 takes ~15 ms:
        _, _, vt = np.linalg.svd(uq, full_matrices=False)
        top_vs.append(vt[:32, :])  # [32, 5120]

    intra_overlaps: list[float] = []
    inter_overlaps: list[float] = []
    for h1 in range(24):
        for h2 in range(h1 + 1, 24):
            # Grassmann chordal overlap `||V_1 @ V_2.T||_F^2 / 32` in `[0, 1]` (random expectation = 32 / 5120 = 0.00625):
            ov = float(np.sum((top_vs[h1] @ top_vs[h2].T) ** 2) / 32.0)
            if (h1 // 6) == (h2 // 6):
                intra_overlaps.append(ov)
            else:
                inter_overlaps.append(ov)

    # RMSNorm-Coupled Normalized Attention Score Matrix vs Unnormalized Bilinear Numerator (`N = 256` tokens, Delta = 16):
    x_probe = rng.normal(0.0, 1.0, size=(256, 5120))
    y_probe = rng.normal(0.0, 1.0, size=(256, 5120))
    eps_rms = 1e-6

    score_vs_num_heads: list[dict[str, Any]] = []
    rank_r_kl_curve: dict[int, list[float]] = {16: [], 32: [], 64: [], 128: [], 192: []}

    for h in (0, 6, 12, 18):  # 1 representative head per KV group
        g = h // 6
        q_raw = x_probe @ wq_heads[h].T  # [256, 256]
        k_raw = y_probe @ wk_groups[g].T  # [256, 256]
        rms_q = np.sqrt(np.mean(q_raw * q_raw, axis=1, keepdims=True) + eps_rms)
        rms_k = np.sqrt(np.mean(k_raw * k_raw, axis=1, keepdims=True) + eps_rms)

        q_unnorm = q_raw * gamma_q[None, :]
        k_unnorm = k_raw * gamma_k[None, :]
        q_normed = q_unnorm / rms_q
        k_normed = k_unnorm / rms_k

        # Apply Partial-RoPE at Delta = 16 on `[0..64)`:
        k_unnorm_rot = k_unnorm.copy()
        k_unnorm_rot[:, :64] = k_unnorm[:, :64] @ r64_d16.T
        k_normed_rot = k_normed.copy()
        k_normed_rot[:, :64] = k_normed[:, :64] @ r64_d16.T

        num_mat = (q_unnorm @ k_unnorm_rot.T) / 16.0  # [256, 256]
        score_mat = (q_normed @ k_normed_rot.T) / 16.0  # == num_mat / (rms_q @ rms_k.T)

        sv_num = np.linalg.svd(num_mat, compute_uv=False)
        sv_scr = np.linalg.svd(score_mat, compute_uv=False)
        alg_rank_num = int(np.sum(sv_num > 1e-10 * sv_num[0]))
        alg_rank_scr = int(np.sum(sv_scr > 1e-10 * sv_scr[0]))

        # Exact softmax distribution of true normalized attention score matrix:
        s_shift = score_mat - np.max(score_mat, axis=1, keepdims=True)
        p_true = np.exp(s_shift)
        p_true /= np.sum(p_true, axis=1, keepdims=True)

        # Truncate the exact `5120 x 5120` bilinear numerator operator `B_h(16)` to rank `r`
        # (via exact QR-core rank-r SVD!) and divide by exact `rms_q * rms_k.T` to measure true functional fidelity!
        uq = gamma_q[:, None] * wq_heads[h]
        uk = gamma_k[:, None] * wk_groups[g]
        ql_mat, rl_mat = np.linalg.qr(uq.T, mode="reduced")  # [5120, 256], [256, 256]
        qr_mat, rr_mat = np.linalg.qr(uk.T, mode="reduced")
        core_256 = rl_mat @ (full_core_d16 / 16.0) @ rr_mat.T
        uc, sc, vtc = np.linalg.svd(core_256, full_matrices=False)
        x_ql = x_probe @ ql_mat  # [256, 256]
        y_qr = y_probe @ qr_mat  # [256, 256]

        for r_keep in (16, 32, 64, 128, 192):
            core_r = (uc[:, :r_keep] * sc[None, :r_keep]) @ vtc[:r_keep, :]
            num_r = x_ql @ core_r @ y_qr.T
            scr_r = num_r / (rms_q @ rms_k.T)
            sr_shift = scr_r - np.max(scr_r, axis=1, keepdims=True)
            p_r = np.exp(sr_shift)
            p_r /= np.sum(p_r, axis=1, keepdims=True)
            kl_mean = float(np.mean(np.sum(p_true * (np.log(p_true + 1e-15) - np.log(p_r + 1e-15)), axis=1)))
            rank_r_kl_curve[r_keep].append(kl_mean)

        score_vs_num_heads.append(
            {
                "head": h,
                "algebraic_rank_numerator": alg_rank_num,
                "algebraic_rank_normalized_score": alg_rank_scr,
                "numerator_metrics": _sv_metrics(sv_num),
                "normalized_score_metrics": _sv_metrics(sv_scr),
            }
        )

    weighted_rope_am = float(np.sum(np.array(rope_plane_antimasses) * np.array(rope_plane_weights)) / np.sum(rope_plane_weights))

    return {
        "available": True,
        "layer": 23,
        "architecture_spec": {
            "hidden_size": 5120,
            "num_query_heads": 24,
            "num_kv_heads": 4,
            "gqa_ratio": 6,
            "head_dim": 256,
            "interleaved_q_proj_head_stride": 512,
            "partial_rope_dim": 64,
            "unrotated_dim": 192,
            "neox_half_split_planes": 32,
            "rope_theta": 1e7,
            "q_norm_effective_mean": float(np.mean(gamma_q)),
            "k_norm_effective_mean": float(np.mean(gamma_k)),
            "q_gate_vs_query_frob_ratio": float(np.linalg.norm(wgate_heads) / np.linalg.norm(wq_heads)),
        },
        "summary_24heads_vs_gaussian_control": {
            "qwen_full_256d_delta16_pr_mean": float(
                np.mean([r["full_256d_delta16"]["nuclear_frob_effective_rank"] for r in per_head_rows])
            ),
            "random_full_256d_delta16_pr_mean": float(np.mean(rand_full_pr)),
            "qwen_full_256d_delta16_k95_mean": float(
                np.mean([r["full_256d_delta16"]["k95_energy_rank"] for r in per_head_rows])
            ),
            "random_full_256d_delta16_k95_mean": float(np.mean(rand_full_k95)),
            "qwen_rope_64d_delta16_k95_mean": float(
                np.mean([r["partial_rope_64d_delta16"]["k95_energy_rank"] for r in per_head_rows])
            ),
            "random_rope_64d_delta16_k95_mean": float(np.mean(rand_rope_k95)),
            "qwen_unrotated_192d_k95_mean": float(
                np.mean([r["unrotated_192d"]["k95_energy_rank"] for r in per_head_rows])
            ),
            "random_unrotated_192d_k95_mean": float(np.mean(rand_unrot_k95)),
            "delta_invariance_max_k95_shift_d0_vs_d128": int(
                max(
                    abs(r["full_256d_delta0"]["k95_energy_rank"] - r["full_256d_delta128"]["k95_energy_rank"])
                    for r in per_head_rows
                )
            ),
        },
        "plane_2x2_crossgram_wirtinger_audit": {
            "rope_32planes_unweighted_antimass_mean": float(np.mean(rope_plane_antimasses)),
            "rope_32planes_energy_weighted_antimass": weighted_rope_am,
            "unrotated_32planes_antimass_mean": float(np.mean(unrot_plane_antimasses)),
            "gaussian_random_32planes_antimass_mean": float(np.mean(rand_plane_antimasses)),
        },
        "gqa_subspace_sharing_top32_grassmann_overlap": {
            "intra_kv_group_overlap_mean": float(np.mean(intra_overlaps)),
            "inter_kv_group_overlap_mean": float(np.mean(inter_overlaps)),
            "random_baseline_overlap_32_over_5120": 32.0 / 5120.0,
            "intra_over_inter_ratio": float(np.mean(intra_overlaps) / max(float(np.mean(inter_overlaps)), 1e-12)),
        },
        "rmsnorm_coupled_score_vs_bilinear_numerator": {
            "representative_heads": score_vs_num_heads,
            "low_rank_bilinear_truncation_softmax_kl_nats": {
                str(rk): float(np.mean(v)) for rk, v in rank_r_kl_curve.items()
            },
        },
        "closed_codec_gate_status": "CLOSED_NOT_REOPENED_PER_PHASE_C_AND_SEC11_GUARDRAIL",
        "per_head_24": per_head_rows,
    }


def _train_2d_mlp(target_fn, h1: int, h2: int, seed: int, domain_l: float = 1.5, steps: int = 2000) -> MultilayerTanhMLP:
    rng = np.random.default_rng(seed)
    x_tr = rng.uniform(-domain_l, domain_l, size=(196, 2))
    y_tr = target_fn(x_tr)

    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(2, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh(), nn.Linear(h2, 1))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    xt = torch.tensor(x_tr, dtype=torch.float64)
    yt = torch.tensor(y_tr, dtype=torch.float64)[:, None]
    m.double()
    for _ in range(steps):
        opt.zero_grad()
        torch.mean((m(xt) - yt) ** 2).backward()
        opt.step()
    ws = [
        m[0].weight,
        m[0].bias,
        m[2].weight,
        m[2].bias,
        m[4].weight,
        m[4].bias,
    ]
    return MultilayerTanhMLP.from_torch_list(ws)


def run_section12_multilayer_cert_taylor0() -> dict[str, Any]:
    """§12 `MULTILAYER-CERT-TAYLOR-0`: Two-stage Exact-DAG + 2nd-Order Quadratic Taylor Model
    vs 1st-order Zonotope (with & without DAG), Naive Interval, and Lipschitz across 6 2D cases."""
    rng = np.random.default_rng(20261207)

    # Case 1: Identical high-weight 3-layer `2 -> 10 -> 10 -> 1` self-difference (`f - f == 0` identically)
    w0 = rng.normal(0.0, 1.45, size=(10, 2))
    b0 = rng.normal(0.0, 0.4, size=(10,))
    w1 = rng.normal(0.0, 1.15, size=(10, 10))
    b1 = rng.normal(0.0, 0.3, size=(10,))
    w2 = rng.normal(0.0, 1.35, size=(1, 10))
    b2 = np.array([0.2], dtype=np.float64)
    net_high = MultilayerTanhMLP(weights=(w0, w1, w2), biases=(b0, b1, b2))

    # Measure what legacy No-DAG 1st-order zonotope gave on `net_high - net_high` (positive spurious bound!)
    from llmopt.weightspace.multilayer_cert import certify_2d_sup_diff_adaptive_zonotope

    c1_legacy = certify_2d_sup_diff_adaptive_zonotope(net_high, net_high, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=128)
    c1_new = certify_2d_sup_diff_taylor_dag(net_high, net_high, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=128)
    c1_new["legacy_nodag_zonotope_final_upper_on_identical"] = c1_legacy["final_shared_2d_affine_bound"]

    # Case 2: Non-trivial hyperoctahedral permutation + sign-flip gauge twin (`f_gauge == f` identically)
    p0 = np.array([7, 2, 9, 0, 5, 1, 8, 3, 6, 4])
    s0 = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0])
    p1 = np.array([4, 8, 1, 6, 0, 9, 2, 7, 3, 5])
    s1 = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    net_gauge = MultilayerTanhMLP(
        weights=(s0[:, None] * w0[p0], s1[:, None] * (w1[p1][:, p0] * s0[None, :]), w2[:, p1] * s1[None, :]),
        biases=(s0 * b0[p0], s1 * b1[p1], b2.copy()),
    )
    c2_legacy = certify_2d_sup_diff_adaptive_zonotope(net_high, net_gauge, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=128)
    c2_new = certify_2d_sup_diff_taylor_dag(net_high, net_gauge, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=128)
    c2_new["legacy_nodag_zonotope_final_upper_on_gauge_twin"] = c2_legacy["final_shared_2d_affine_bound"]

    # Case 3: Partial shared-subgraph high-weight cancellation (8/10 neurons identical, 2/10 perturbed by 0.08)
    w1_pert = w1.copy()
    w1_pert[0, :] += 0.06
    w2_pert = w2.copy()
    w2_pert[0, 1] -= 0.08
    net_partial = MultilayerTanhMLP(weights=(w0.copy(), w1_pert, w2_pert), biases=(b0.copy(), b1.copy(), b2.copy()))
    c3 = certify_2d_sup_diff_taylor_dag(net_high, net_partial, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=128)

    # Case 4: Trained Radial Gaussian Peak `exp(-1.1*(x0^2 + x1^2))` (`2 -> 10 -> 8 -> 1`) vs Reduced Network
    net_rad = _train_2d_mlp(lambda x: np.exp(-1.1 * (x[:, 0] ** 2 + x[:, 1] ** 2)), 10, 8, seed=410, domain_l=1.4)
    net_rad_red, info_rad = reduce_multilayer_tanh_mlp(net_rad, domain_half_width=1.4, cluster_tol=0.35, prune_tol=0.03)
    c4 = certify_2d_sup_diff_taylor_dag(net_rad, net_rad_red, domain_half_width=1.4, initial_grid_per_axis=4, max_boxes=128)
    c4["reduction_info"] = info_rad

    # Case 5: Trained Curved Diagonal Ridge `tanh(1.6*(x0 + x1)) + 0.5*cos(1.4*(x0 - x1))` vs Reduced Network
    net_ridge = _train_2d_mlp(
        lambda x: np.tanh(1.6 * (x[:, 0] + x[:, 1])) + 0.5 * np.cos(1.4 * (x[:, 0] - x[:, 1])),
        10,
        8,
        seed=520,
        domain_l=1.3,
    )
    net_ridge_red, info_ridge = reduce_multilayer_tanh_mlp(net_ridge, domain_half_width=1.3, cluster_tol=0.75, prune_tol=0.08)
    c5 = certify_2d_sup_diff_taylor_dag(net_ridge, net_ridge_red, domain_half_width=1.3, initial_grid_per_axis=4, max_boxes=128)
    c5["reduction_info"] = info_ridge

    # Case 6: Cross-Family Certification — Trained 2D `MultilayerTanhMLP` vs Blindly Discovered `MathIRProgram`!
    x_disc = rng.uniform(-1.2, 1.2, size=(144, 2))
    y_disc = net_rad.eval_np(x_disc)
    disc_rad = discover_math_ir_blind(x_disc, y_disc, max_candidates=256, delta_y=1e-3, var_names=["x0", "x1"])
    prog_rad = disc_rad["selected_program"]
    assert prog_rad is not None
    c6 = certify_2d_sup_diff_taylor_dag(net_rad, prog_rad, domain_half_width=1.2, initial_grid_per_axis=4, max_boxes=128)
    c6["discovered_math_ir_sym"] = prog_rad.to_sym_strings()[0]
    c6["discovered_math_ir_wcrd_bytes"] = disc_rad["selected_wcrd_bytes"]
    c6["mlp_fp32_param_bytes"] = 4 * net_rad.num_params

    return {
        "C1_Identical_3Layer_SelfCancel": c1_new,
        "C2_Hyperoctahedral_GaugeTwin_3Layer": c2_new,
        "C3_PartialShared_HighWeight_Cancellation": c3,
        "C4_Radial_Gaussian_Peak_Reduction": c4,
        "C5_Curved_Diagonal_Ridge_Reduction": c5,
        "C6_CrossFamily_TrainedMLP_vs_DiscoveredMathIR": c6,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s11 = run_section11_qwen38_bilinear_qk()
    s12 = run_section12_multilayer_cert_taylor0()

    payload = {
        "study": "QWEN38-BILINEAR-QK-0-AND-MULTILAYER-CERT-TAYLOR-0",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "qwen38_bilinear_qk_0": s11,
        "multilayer_cert_taylor_0": s12,
    }
    out_path = OUT_DIR / "qwen38_bilinear_qk0_and_cert_taylor0.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
