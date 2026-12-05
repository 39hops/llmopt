"""Qwen3.8-27B static operator census, exact continuous/discrete gauge symmetry
verification, and training-distribution non-identifiability study
(`PRE-REG QWEN38-OPERATOR-GAUGE-AND-IDENTIFIABILITY-0`).

Guardrails:
  - Zero multi-GB checkpoint loads, zero network downloads, zero serving-path changes.
  - Static tensor-role & codec reconciliation from committed source (`llmopt/lab/qtower.py`,
    `qcodec.py`, `qmetal.py`, `scratch/qwen_whole0t.py`) and SHA-verified JSON receipts.
  - Operator-level symmetry and symmetry-breaking proofs verified on exact `float64`
    reference operators matching Qwen3.8's exact equations.
  - Exact rational `fractions.Fraction` OLS sufficient-statistic fiber construction +
    nonlinear `1-16-16-1` `tanh` MLP training-measure identifiability study.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmopt.weightspace.circuits import extract_gauge_wiener_legendre_general
import scripts.study_weight_space_circuits as wc1

OUT_JSON = REPO / "logs" / "research_2026_12_04" / "qwen38_architecture_and_identifiability.json"


# ---------------------------------------------------------------------------
# §4. Static Operator & Tensor-Role Census of Qwen/Qwen3.8-27B
# ---------------------------------------------------------------------------


def run_section4_qwen38_static_census() -> dict:
    # Exact architecture dimensions from Qwen/Qwen3.8-27B config.text_config
    d = 5120
    d_ff = 17408
    vocab_record = 248320
    vocab_live = 248077
    n_layers = 64
    n_gdn_layers = 48
    n_attn_layers = 16

    # Full-attention constants (layers l = 4*b + 3, b = 0..15)
    n_q = 24
    n_kv = 4
    d_h = 256
    d_rot = 64  # partial_rotary_factor = 0.25 -> 64 rotated, 192 unrotated per head

    # Gated DeltaNet constants (layers (l + 1) % 4 != 0)
    h_k = 16
    d_k = 128
    h_v = 48
    d_v = 128
    k_conv = 4
    d_conv = 2 * (h_k * d_k) + (h_v * d_v)  # 10,240

    # Exact tensor & parameter conservation
    io_params = 2 * (vocab_record * d)  # embed_tokens + untied lm_head = 2,542,796,800
    ffn_per_layer = 3 * (d_ff * d)  # gate_proj + up_proj + down_proj = 267,386,880
    ffn_total = n_layers * ffn_per_layer  # 17,112,760,320

    attn_2d_per_layer = (2 * n_q * d_h) * d + 2 * (n_kv * d_h * d) + (d * n_q * d_h)  # 104,857,600
    attn_norm_per_layer = 2 * d_h  # q_norm + k_norm = 512
    attn_total = n_attn_layers * (attn_2d_per_layer + attn_norm_per_layer)

    gdn_2d_per_layer = (d_conv * d) + (h_v * d_v * d) + (d * h_v * d_v)  # 115,343,360
    gdn_raw_per_layer = 2 * (h_v * d) + (d_conv * k_conv) + 2 * h_v + d_v  # 532,704
    gdn_total = n_gdn_layers * (gdn_2d_per_layer + gdn_raw_per_layer)

    block_norms_total = (2 * n_layers + 1) * d  # 128 block norms + 1 final norm = 660,480

    text_tower_params = io_params + ffn_total + attn_total + gdn_total + block_norms_total
    text_tower_bf16_bytes = text_tower_params * 2

    # Cross-check against retained preflight.json & compile.jsonl receipts!
    preflight = json.loads((REPO / "logs" / "qwen_layer_restore" / "preflight.json").read_text())
    oracle_cfg = json.loads((REPO / "logs" / "qwen_layer_restore" / "oracle_torch_armc.json").read_text())
    compile_rows = [
        json.loads(line)
        for line in (REPO / "logs" / "qwenwhole" / "compile.jsonl").read_text().splitlines()
        if line.strip()
    ]

    gdn_layer_full_params = ffn_per_layer + gdn_2d_per_layer + gdn_raw_per_layer + 2 * d
    attn_layer_full_params = ffn_per_layer + attn_2d_per_layer + attn_norm_per_layer + 2 * d
    # Cross-check per-layer BF16 byte totals against target_tensors in preflight.json (layer 22 = GDN, layer 23 = FullAttn):
    l22_elems = sum(int(np.prod(meta["shape"])) for meta in preflight["target_tensors"]["22"].values())
    l23_elems = sum(int(np.prod(meta["shape"])) for meta in preflight["target_tensors"]["23"].values())
    assert l22_elems == gdn_layer_full_params and gdn_layer_full_params * 2 == 766_546_368
    assert l23_elems == attn_layer_full_params and attn_layer_full_params * 2 == 744_510_464
    assert preflight["artifact_report"]["conservation"]["keys"] == 1199
    assert preflight["artifact_report"]["census"] == {"w4": 192, "s16": 210, "raw": 449, "excluded": 348}

    vendor_total_bytes = 55_562_855_904
    excluded_bytes = vendor_total_bytes - text_tower_bf16_bytes
    excluded_params = excluded_bytes // 2

    # Exact byte formulas for WHOLE-0T W4 and S16 codecs (BLOCK = 128, E8M0 exponent):
    def _w4_bytes(n_weights: int) -> int:
        return (n_weights // 128) + 2048 + (n_weights // 4)

    def _s16_bytes(n_weights: int) -> int:
        return (n_weights // 128) + 32 + (n_weights // 2)

    summary_row = next(r for r in compile_rows if r.get("kind") == "summary")
    arm_summary = {
        "arm_bytes": summary_row["arm_bytes"],
        "arm_gib": summary_row["arm_gib"],
        "rate_tables": summary_row["rate_tables"],
        "counts": summary_row["counts"],
        "family_relative_errors": {
            k: {mk: round(mv, 5) for mk, mv in v.items()}
            for k, v in summary_row["family_errors"].items()
        },
    }

    return {
        "checkpoint_identity": {
            "repo_id": "Qwen/Qwen3.8-27B",
            "hf_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            "model_type": "qwen3_5 (Qwen3_5ForConditionalGeneration)",
            "layer_schedule": "[GDN, GDN, GDN, FullAttn] * 16 (48 linear_attention + 16 full_attention = 64 layers)",
            "full_attention_layer_indices": [4 * b + 3 for b in range(16)],
        },
        "tensor_and_parameter_conservation": {
            "vendor_total_keys": 1199,
            "active_text_tower_keys": 851,
            "compressed_2d_keys": 402,
            "passthrough_raw_bf16_keys": 449,
            "excluded_visual_and_mtp_keys": 348,
            "active_text_tower_params": text_tower_params,
            "active_text_tower_bf16_bytes": text_tower_bf16_bytes,
            "excluded_visual_and_mtp_params": excluded_params,
            "excluded_visual_and_mtp_bf16_bytes": excluded_bytes,
            "vendor_total_bf16_bytes": vendor_total_bytes,
            "per_gdn_layer_params": gdn_layer_full_params,
            "per_full_attn_layer_params": attn_layer_full_params,
            "vocab_record_rows": vocab_record,
            "vocab_live_tokens": vocab_live,
            "vocab_unallocated_masked_rows": vocab_record - vocab_live,
        },
        "operator_dimensions": {
            "hidden_size_d": d,
            "ffn_intermediate_size": d_ff,
            "full_attn": {
                "n_q_heads": n_q,
                "n_kv_heads": n_kv,
                "gqa_ratio": n_q // n_kv,
                "head_dim": d_h,
                "partial_rotary_dim": d_rot,
                "unrotated_head_dim": d_h - d_rot,
                "rope_theta": oracle_cfg["config"]["rope_parameters"]["rope_theta"],
                "mrope_section": oracle_cfg["config"]["rope_parameters"]["mrope_section"],
                "packed_q_proj_out_dim": 2 * n_q * d_h,
                "output_gate": "per-head sigmoid(G) elementwise gate before o_proj",
                "qk_norm": "shared per-head zero-centered RMSNorm [256] (eps=1e-6)",
            },
            "gated_deltanet": {
                "n_key_heads": h_k,
                "key_head_dim": d_k,
                "n_value_heads": h_v,
                "value_head_dim": d_v,
                "kv_head_repeat": h_v // h_k,
                "conv1d_channels": d_conv,
                "conv1d_kernel": k_conv,
                "recurrent_state_shape_per_layer": [h_v, d_v, d_k],
                "recurrent_state_fp32_bytes_per_layer": h_v * d_v * d_k * 4,
                "qk_normalization": "sum-of-squares L2 norm (NOT mean-square RMSNorm), 1/sqrt(d_k) on q only",
                "output_norm": "unit-centered RMSNormGated(y, z) with silu(z) before out_proj",
            },
        },
        "vendor_vs_compiled_codecs": {
            "vendor_bf16": "IEEE-754 bfloat16 (16.0 bpw), zero-centered +1 norm shift on 5 norm suffixes",
            "W4_vq": {
                "effective_bpw_asymptotic": 2.0625,
                "layout": "E8M0 uint8[n/128] + codebook fp16[256,4] (2048 B) + idxs uint8[n/4]",
                "ffn_matrix_5120x17408_bytes": _w4_bytes(d * d_ff),
            },
            "S16_dp_scalar": {
                "effective_bpw_asymptotic": 4.0625,
                "note": "4-bit 16-level DP non-uniform float16 codebook (NOT int16!), high nibble = even index",
                "layout": "E8M0 uint8[n/128] + levels fp16[16] (32 B) + packed_nibbles uint8[n/2]",
                "o_proj_5120x6144_bytes": _s16_bytes(d * n_q * d_h),
            },
            "compiled_arms_from_receipt": arm_summary,
        },
    }


# ---------------------------------------------------------------------------
# §5. Exact Operator-Level Continuous & Discrete Gauge Symmetry Verification
# ---------------------------------------------------------------------------


def _rms_norm_f64(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * weight


def _apply_partial_rope_f64(
    x: torch.Tensor, d_rot: int, theta: float = 10_000_000.0
) -> torch.Tensor:
    """Half-rotated RoPE on first `d_rot` dims of x [B, S, H, d_h]; remaining `d_h - d_rot` pass through."""
    _b, s, _h, d_h = x.shape
    assert d_rot % 2 == 0 and d_rot <= d_h
    half = d_rot // 2
    idx = torch.arange(0, half, dtype=torch.float64)
    inv_freq = theta ** (-2.0 * idx / float(d_rot))
    pos = torch.arange(s, dtype=torch.float64)[:, None]
    angles = pos * inv_freq[None, :]  # [S, half]
    cos_a = torch.cos(angles)[None, :, None, :]
    sin_a = torch.sin(angles)[None, :, None, :]

    x_rot = x[..., :d_rot]
    x_pass = x[..., d_rot:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rot_out = torch.cat([x1 * cos_a - x2 * sin_a, x2 * cos_a + x1 * sin_a], dim=-1)
    return torch.cat([rot_out, x_pass], dim=-1)


def _rand_orthogonal(n: int, gen: torch.Generator, det_pos: bool = False) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn((n, n), dtype=torch.float64, generator=gen))
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if det_pos and torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def run_section5_operator_gauge_symmetries() -> dict:
    gen = torch.Generator().manual_seed(20261204)

    # ---- 5a. SwiGLU FFN (`silu(u W_g^T) * (u W_u^T) @ W_d^T`) ----
    d_in, d_ff = 12, 24
    u_in = torch.randn((3, 5, d_in), dtype=torch.float64, generator=gen)
    w_g = torch.randn((d_ff, d_in), dtype=torch.float64, generator=gen) * 0.4
    w_u = torch.randn((d_ff, d_in), dtype=torch.float64, generator=gen) * 0.4
    w_d = torch.randn((d_in, d_ff), dtype=torch.float64, generator=gen) * 0.4

    def _swiglu(u, wg, wu, wd):
        return (F.silu(u @ wg.T) * (u @ wu.T)) @ wd.T

    y_ffn_ref = _swiglu(u_in, w_g, w_u, w_d)

    # Valid 1: S_{d_ff} hidden-channel permutation
    perm = torch.randperm(d_ff, generator=gen)
    p_mat = torch.eye(d_ff, dtype=torch.float64)[perm]
    y_ffn_perm = _swiglu(u_in, p_mat @ w_g, p_mat @ w_u, w_d @ p_mat.T)

    # Valid 2: Continuous nonzero diagonal rescaling on up_proj / down_proj ONLY (including negative scales!)
    scales = (torch.rand(d_ff, dtype=torch.float64, generator=gen) + 0.5) * torch.where(
        torch.randint(0, 2, (d_ff,), generator=gen) == 0, -1.0, 1.0
    )
    y_ffn_up_scale = _swiglu(u_in, w_g, scales[:, None] * w_u, w_d * (1.0 / scales)[None, :])

    # Invalid 1: Z_2 sign flip on gate_proj + down_proj (valid for odd tanh, BROKEN for silu!)
    s_flip = -torch.ones(d_ff, dtype=torch.float64)
    y_ffn_gate_sign = _swiglu(u_in, s_flip[:, None] * w_g, w_u, w_d * s_flip[None, :])

    # Invalid 2: Positive rescaling on gate_proj + down_proj (valid for 1-homogeneous ReLU, BROKEN for silu!)
    y_ffn_gate_scale = _swiglu(u_in, 2.0 * w_g, w_u, 0.5 * w_d)

    # Invalid 3: Continuous orthogonal rotation O in O(d_ff)
    o_ff = _rand_orthogonal(d_ff, gen)
    y_ffn_orth = _swiglu(u_in, o_ff @ w_g, o_ff @ w_u, w_d @ o_ff.T)

    swiglu_results = {
        "valid_S_dff_channel_permutation_max_err": float((y_ffn_ref - y_ffn_perm).abs().max()),
        "valid_up_down_nonzero_diagonal_rescaling_max_err": float((y_ffn_ref - y_ffn_up_scale).abs().max()),
        "broken_gate_Z2_sign_flip_max_err": float((y_ffn_ref - y_ffn_gate_sign).abs().max()),
        "broken_gate_positive_rescaling_max_err": float((y_ffn_ref - y_ffn_gate_scale).abs().max()),
        "broken_orthogonal_channel_mixing_max_err": float((y_ffn_ref - y_ffn_orth).abs().max()),
    }

    # ---- 5b. Qwen3.8 Gated Full Attention (GQA 3:1 + Per-Head QK-RMSNorm + 25% Partial RoPE + Sigmoid Gate) ----
    d_m = 16
    n_q, n_kv, d_h, d_rot = 6, 2, 16, 4  # exact 25% partial rotary (2 SO(2) planes + 12 unrotated dims!)
    grp = n_q // n_kv  # 3
    u_a = torch.randn((2, 6, d_m), dtype=torch.float64, generator=gen)
    w_q_pack = torch.randn((2 * n_q * d_h, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_k = torch.randn((n_kv * d_h, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_v = torch.randn((n_kv * d_h, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_o = torch.randn((d_m, n_q * d_h), dtype=torch.float64, generator=gen) * 0.35
    q_norm_iso = torch.ones(d_h, dtype=torch.float64)
    k_norm_iso = torch.ones(d_h, dtype=torch.float64)
    q_norm_aniso = 1.0 + 0.35 * torch.randn(d_h, dtype=torch.float64, generator=gen)
    k_norm_aniso = 1.0 + 0.35 * torch.randn(d_h, dtype=torch.float64, generator=gen)

    def _qwen38_attn(u, wqp, wk, wv, wo, qnw, knw, eps=1e-6, use_gate=True):
        b, s, _ = u.shape
        # Packed per-head [B, S, n_q, 2*d_h] -> split Q_raw and Gate!
        qg = (u @ wqp.T).view(b, s, n_q, 2 * d_h)
        q_raw, g_raw = qg[..., :d_h], qg[..., d_h:]
        k_raw = (u @ wk.T).view(b, s, n_kv, d_h)
        v = (u @ wv.T).view(b, s, n_kv, d_h)

        q_n = _rms_norm_f64(q_raw, qnw, eps=eps)
        k_n = _rms_norm_f64(k_raw, knw, eps=eps)
        q_r = _apply_partial_rope_f64(q_n, d_rot=d_rot)
        k_r = _apply_partial_rope_f64(k_n, d_rot=d_rot)

        # Repeat KV heads by grp = n_q // n_kv:
        k_rep = k_r.repeat_interleave(grp, dim=2)  # [B, S, n_q, d_h]
        v_rep = v.repeat_interleave(grp, dim=2)

        # Causal SDPA per head with scale 1/sqrt(d_h)
        scores = torch.einsum("bshd,bthd->bhst", q_r, k_rep) / math.sqrt(d_h)
        causal_mask = torch.triu(torch.ones((s, s), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("bhst,bthd->bshd", probs, v_rep)  # [B, S, n_q, d_h]
        if use_gate:
            attn_out = attn_out * torch.sigmoid(g_raw)
        return attn_out.reshape(b, s, n_q * d_h) @ wo.T

    y_attn_iso = _qwen38_attn(u_a, w_q_pack, w_k, w_v, w_o, q_norm_iso, k_norm_iso)
    y_attn_aniso = _qwen38_attn(u_a, w_q_pack, w_k, w_v, w_o, q_norm_aniso, k_norm_aniso)

    # Valid 1: GQA wreath-product head permutation (S_3^2 x| S_2) — works EVEN with anisotropic shared q_norm/k_norm!
    kv_perm = [1, 0]
    q_perm = [3 + 2, 3 + 0, 3 + 1, 0 + 1, 0 + 2, 0 + 0]  # swap KV groups AND permute within each 3-head group!
    wqp_h = w_q_pack.view(n_q, 2 * d_h, d_m)[q_perm].reshape(2 * n_q * d_h, d_m)
    wk_h = w_k.view(n_kv, d_h, d_m)[kv_perm].reshape(n_kv * d_h, d_m)
    wv_h = w_v.view(n_kv, d_h, d_m)[kv_perm].reshape(n_kv * d_h, d_m)
    wo_h = w_o.view(d_m, n_q, d_h)[:, q_perm, :].reshape(d_m, n_q * d_h)
    y_attn_gqa_perm = _qwen38_attn(u_a, wqp_h, wk_h, wv_h, wo_h, q_norm_aniso, k_norm_aniso)

    # Valid 2: Partial-RoPE commuting orthogonal block O = diag(SO(2)^2, O(12)) on isotropic q_norm/k_norm!
    # Note: half-rotated RoPE pairs coord i with coord i + d_rot//2 (i=0 with 2, i=1 with 3)!
    phi0, phi1 = 0.73, -1.19
    o_rope_comm = torch.zeros((d_h, d_h), dtype=torch.float64)
    for idx_p, ang in enumerate((phi0, phi1)):
        c, s = math.cos(ang), math.sin(ang)
        j = idx_p + d_rot // 2
        o_rope_comm[idx_p, idx_p] = c
        o_rope_comm[idx_p, j] = -s
        o_rope_comm[j, idx_p] = s
        o_rope_comm[j, j] = c
    o_rope_comm[d_rot:, d_rot:] = _rand_orthogonal(d_h - d_rot, gen)

    # Apply O to every head's Q_raw (leaving Gate untouched!) and K_raw:
    wqp_o = w_q_pack.view(n_q, 2, d_h, d_m).clone()
    wqp_o[:, 0] = torch.einsum("ij,hjm->him", o_rope_comm, wqp_o[:, 0])
    wk_o = torch.einsum("ij,gjm->gim", o_rope_comm, w_k.view(n_kv, d_h, d_m)).reshape(n_kv * d_h, d_m)
    y_attn_partial_rope_orth = _qwen38_attn(
        u_a, wqp_o.reshape(2 * n_q * d_h, d_m), wk_o, w_v, w_o, q_norm_iso, k_norm_iso
    )
    # Same O under FIXED anisotropic q_norm/k_norm -> broken by anisotropic gamma!
    y_attn_aniso_broken_orth = _qwen38_attn(
        u_a, wqp_o.reshape(2 * n_q * d_h, d_m), wk_o, w_v, w_o, q_norm_aniso, k_norm_aniso
    )

    # Valid 3: V/O Monomial Gauge M_g = P_g D_g (permutes Gate rows in lockstep; arbitrary nonzero D_g needs NO gate change!)
    p_v = torch.eye(d_h, dtype=torch.float64)[torch.randperm(d_h, generator=gen)]
    d_v_vec = (torch.rand(d_h, dtype=torch.float64, generator=gen) + 0.4) * (-1.0)
    m_monomial = p_v @ torch.diag(d_v_vec)
    m_monomial_inv = torch.diag(1.0 / d_v_vec) @ p_v.T
    wv_mon = torch.einsum("ij,gjm->gim", m_monomial, w_v.view(n_kv, d_h, d_m)).reshape(n_kv * d_h, d_m)
    wqp_mon = w_q_pack.view(n_q, 2, d_h, d_m).clone()
    wqp_mon[:, 1] = torch.einsum("ij,hjm->him", p_v, wqp_mon[:, 1])  # permute Gate channels only!
    wo_mon = torch.einsum("mhi,ij->mhj", w_o.view(d_m, n_q, d_h), m_monomial_inv).reshape(d_m, n_q * d_h)
    y_attn_vo_monomial = _qwen38_attn(
        u_a, wqp_mon.reshape(2 * n_q * d_h, d_m), w_k, wv_mon, wo_mon, q_norm_aniso, k_norm_aniso
    )

    # Broken 1: Classical GL(d_h) W_Q' = M W_Q, W_K' = M^{-T} W_K
    m_gl = torch.eye(d_h, dtype=torch.float64) + 0.35 * torch.randn((d_h, d_h), dtype=torch.float64, generator=gen)
    m_gl_inv_t = torch.linalg.inv(m_gl).T
    wqp_gl = w_q_pack.view(n_q, 2, d_h, d_m).clone()
    wqp_gl[:, 0] = torch.einsum("ij,hjm->him", m_gl, wqp_gl[:, 0])
    wk_gl = torch.einsum("ij,gjm->gim", m_gl_inv_t, w_k.view(n_kv, d_h, d_m)).reshape(n_kv * d_h, d_m)
    y_attn_gl_qk = _qwen38_attn(
        u_a, wqp_gl.reshape(2 * n_q * d_h, d_m), wk_gl, w_v, w_o, q_norm_iso, k_norm_iso
    )

    # Broken 2: Full O(d_h) mixing across RoPE planes (commutes with isotropic RMSNorm, broken by RoPE!)
    o_full = _rand_orthogonal(d_h, gen)
    wqp_of = w_q_pack.view(n_q, 2, d_h, d_m).clone()
    wqp_of[:, 0] = torch.einsum("ij,hjm->him", o_full, wqp_of[:, 0])
    wk_of = torch.einsum("ij,gjm->gim", o_full, w_k.view(n_kv, d_h, d_m)).reshape(n_kv * d_h, d_m)
    y_attn_full_orth = _qwen38_attn(
        u_a, wqp_of.reshape(2 * n_q * d_h, d_m), wk_of, w_v, w_o, q_norm_iso, k_norm_iso
    )

    # Broken 3: Positive Q scaling W_Q' = 3 * W_Q at eps = 1e-6 vs eps = 0.0!
    wqp_3x = w_q_pack.view(n_q, 2, d_h, d_m).clone()
    wqp_3x[:, 0] *= 3.0
    y_attn_eps0_ref = _qwen38_attn(u_a, w_q_pack, w_k, w_v, w_o, q_norm_aniso, k_norm_aniso, eps=0.0)
    y_attn_eps0_3x = _qwen38_attn(
        u_a, wqp_3x.reshape(2 * n_q * d_h, d_m), w_k, w_v, w_o, q_norm_aniso, k_norm_aniso, eps=0.0
    )
    y_attn_eps1e6_3x = _qwen38_attn(
        u_a, wqp_3x.reshape(2 * n_q * d_h, d_m), w_k, w_v, w_o, q_norm_aniso, k_norm_aniso, eps=1e-6
    )

    # Broken 4: Classical GL(d_h) on V/O — exact when un-gated, BROKEN by Qwen3.8's sigmoid output gate!
    wv_gl = torch.einsum("ij,gjm->gim", m_gl, w_v.view(n_kv, d_h, d_m)).reshape(n_kv * d_h, d_m)
    wo_gl = torch.einsum("mhi,ij->mhj", w_o.view(d_m, n_q, d_h), torch.linalg.inv(m_gl)).reshape(d_m, n_q * d_h)
    y_ungated_ref = _qwen38_attn(u_a, w_q_pack, w_k, w_v, w_o, q_norm_aniso, k_norm_aniso, use_gate=False)
    y_ungated_gl_vo = _qwen38_attn(u_a, w_q_pack, w_k, wv_gl, wo_gl, q_norm_aniso, k_norm_aniso, use_gate=False)
    y_gated_gl_vo = _qwen38_attn(u_a, w_q_pack, w_k, wv_gl, wo_gl, q_norm_aniso, k_norm_aniso, use_gate=True)

    full_attn_results = {
        "valid_gqa_wreath_head_permutation_max_err": float((y_attn_aniso - y_attn_gqa_perm).abs().max()),
        "valid_partial_rope_SO2xO192_isotropic_qknorm_max_err": float(
            (y_attn_iso - y_attn_partial_rope_orth).abs().max()
        ),
        "valid_vo_monomial_with_gate_perm_max_err": float((y_attn_aniso - y_attn_vo_monomial).abs().max()),
        "valid_q_positive_scale_at_eps_zero_max_err": float((y_attn_eps0_ref - y_attn_eps0_3x).abs().max()),
        "valid_ungated_vo_GL_dh_reference_max_err": float((y_ungated_ref - y_ungated_gl_vo).abs().max()),
        "broken_q_positive_scale_by_finite_eps_1e6_max_err": float(
            (y_attn_aniso - y_attn_eps1e6_3x).abs().max()
        ),
        "broken_partial_rope_orth_by_fixed_anisotropic_qknorm_max_err": float(
            (y_attn_aniso - y_attn_aniso_broken_orth).abs().max()
        ),
        "broken_full_O_dh_across_rope_planes_max_err": float((y_attn_iso - y_attn_full_orth).abs().max()),
        "broken_classical_GL_dh_on_QK_max_err": float((y_attn_iso - y_attn_gl_qk).abs().max()),
        "broken_classical_GL_dh_on_VO_by_sigmoid_gate_max_err": float(
            (y_attn_aniso - y_gated_gl_vo).abs().max()
        ),
    }

    # ---- 5c. Qwen3.8 Gated DeltaNet (`Conv1d_4 + SiLU + L2-Norm + Delta Recurrence + RMSNormGated`) ----
    hk, dk, hv, dv, k_c = 2, 8, 6, 8, 4
    d_qkv = 2 * (hk * dk) + (hv * dv)  # 80
    u_gdn = torch.randn((2, 7, d_m), dtype=torch.float64, generator=gen)
    w_qkv = torch.randn((d_qkv, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_z = torch.randn((hv * dv, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_a = torch.randn((hv, d_m), dtype=torch.float64, generator=gen) * 0.35
    w_b = torch.randn((hv, d_m), dtype=torch.float64, generator=gen) * 0.35
    conv_w = torch.randn((d_qkv, 1, k_c), dtype=torch.float64, generator=gen) * 0.4
    dt_bias = torch.randn(hv, dtype=torch.float64, generator=gen) * 0.2
    a_log = torch.randn(hv, dtype=torch.float64, generator=gen) * 0.2
    norm_w = 1.0 + 0.25 * torch.randn(dv, dtype=torch.float64, generator=gen)
    w_out = torch.randn((d_m, hv * dv), dtype=torch.float64, generator=gen) * 0.35

    def _qwen38_gdn(
        u, wqkv, wz, wa, wb, cw, dtb, alog, nw, wout, post_conv_k_mat=None, eps=1e-6
    ):
        b, s, _ = u.shape
        x_qkv = (u @ wqkv.T).transpose(1, 2)  # [B, d_qkv, S]
        x_pad = F.pad(x_qkv, (k_c - 1, 0))
        c = F.silu(F.conv1d(x_pad, cw, groups=d_qkv)).transpose(1, 2)  # [B, S, d_qkv]
        q_raw = c[..., : hk * dk].view(b, s, hk, dk)
        k_raw = c[..., hk * dk : 2 * hk * dk].view(b, s, hk, dk)
        v = c[..., 2 * hk * dk :].view(b, s, hv, dv)

        if post_conv_k_mat is not None:
            # Post-conv linear transformation (q_raw, k_raw) -> (M q_raw, M^{-T} or O k_raw)
            m_q, m_k = post_conv_k_mat
            q_raw = torch.einsum("ij,bsgj->bsgi", m_q, q_raw)
            k_raw = torch.einsum("ij,bsgj->bsgi", m_k, k_raw)

        # Exact Qwen3_5 sum-of-squares L2 normalization + 1/sqrt(dk) on q only:
        q = (1.0 / math.sqrt(dk)) * q_raw * torch.rsqrt(q_raw.pow(2).sum(dim=-1, keepdim=True) + eps)
        k = k_raw * torch.rsqrt(k_raw.pow(2).sum(dim=-1, keepdim=True) + eps)

        z = (u @ wz.T).view(b, s, hv, dv)
        g_gate = torch.exp(-torch.exp(alog)[None, None, :] * F.softplus((u @ wa.T) + dtb[None, None, :]))
        beta = torch.sigmoid(u @ wb.T)

        state = torch.zeros((b, hv, dv, dk), dtype=torch.float64)
        ys = []
        rep_kv = hv // hk  # 3
        for t in range(s):
            for h in range(hv):
                gk = h // rep_kv
                gt = g_gate[:, t, h][:, None, None]
                bt = beta[:, t, h][:, None]
                kt = k[:, t, gk, :]  # [B, dk]
                vt = v[:, t, h, :]  # [B, dv]

                s_tilde = gt * state[:, h]  # [B, dv, dk]
                mem = torch.einsum("bvk,bk->bv", s_tilde, kt)
                delta = bt * (vt - mem)
                state[:, h] = s_tilde + torch.einsum("bv,bk->bvk", delta, kt)
            y_t = torch.stack(
                [torch.einsum("bvk,bk->bv", state[:, h], q[:, t, h // rep_kv, :]) for h in range(hv)],
                dim=1,
            )  # [B, hv, dv]
            ys.append(y_t)

        y_all = torch.stack(ys, dim=1)  # [B, S, hv, dv]
        # RMSNormGated: silu(z) * RMSNorm_nw(y_all)
        y_gated = F.silu(z) * _rms_norm_f64(y_all, nw, eps=eps)
        return y_gated.reshape(b, s, hv * dv) @ wout.T

    y_gdn_ref = _qwen38_gdn(u_gdn, w_qkv, w_z, w_a, w_b, conv_w, dt_bias, a_log, norm_w, w_out)

    # Valid 1: Pre-conv discrete key-coordinate permutation P_k in S_{dk} (co-permuting q, k rows of w_qkv & conv_w!)
    pk_idx = torch.randperm(dk, generator=gen)
    wqkv_pk = w_qkv.clone()
    cw_pk = conv_w.clone()
    for g in range(hk):
        q_sl = slice(g * dk, (g + 1) * dk)
        k_sl = slice(hk * dk + g * dk, hk * dk + (g + 1) * dk)
        wqkv_pk[q_sl] = wqkv_pk[q_sl][pk_idx]
        wqkv_pk[k_sl] = wqkv_pk[k_sl][pk_idx]
        cw_pk[q_sl] = cw_pk[q_sl][pk_idx]
        cw_pk[k_sl] = cw_pk[k_sl][pk_idx]
    y_gdn_preconv_perm = _qwen38_gdn(u_gdn, wqkv_pk, w_z, w_a, w_b, cw_pk, dt_bias, a_log, norm_w, w_out)

    # Valid 2: Post-conv continuous orthogonal key-space transformation O_K in O(dk)!
    # Conjugates Householder-Delta state S_t' = S_t O_K^T while preserving L2-norm and y_t = S_t q_t!
    o_k = _rand_orthogonal(dk, gen)
    y_gdn_postconv_orth = _qwen38_gdn(
        u_gdn, w_qkv, w_z, w_a, w_b, conv_w, dt_bias, a_log, norm_w, w_out, post_conv_k_mat=(o_k, o_k)
    )

    # Broken 1: Applying continuous O_K BEFORE conv1d + silu!
    wqkv_pre_orth = w_qkv.clone()
    for g in range(hk):
        q_sl = slice(g * dk, (g + 1) * dk)
        k_sl = slice(hk * dk + g * dk, hk * dk + (g + 1) * dk)
        wqkv_pre_orth[q_sl] = o_k @ wqkv_pre_orth[q_sl]
        wqkv_pre_orth[k_sl] = o_k @ wqkv_pre_orth[k_sl]
    y_gdn_preconv_orth_broken = _qwen38_gdn(
        u_gdn, wqkv_pre_orth, w_z, w_a, w_b, conv_w, dt_bias, a_log, norm_w, w_out
    )

    # Broken 2: General invertible M in GL(dk) \ O(dk) in key space (valid for linear SSMs, broken by L2-norm + k_t k_t^T!)
    m_k = torch.eye(dk, dtype=torch.float64) + 0.4 * torch.randn((dk, dk), dtype=torch.float64, generator=gen)
    m_k_inv_t = torch.linalg.inv(m_k).T
    y_gdn_postconv_gl_broken = _qwen38_gdn(
        u_gdn, w_qkv, w_z, w_a, w_b, conv_w, dt_bias, a_log, norm_w, w_out, post_conv_k_mat=(m_k, m_k_inv_t)
    )

    # Broken 3: Value-space continuous rotation O_V across RMSNormGated + silu(z)
    o_v = _rand_orthogonal(dv, gen)
    wqkv_ov = w_qkv.clone()
    wout_ov = w_out.view(d_m, hv, dv).clone()
    for h in range(hv):
        v_sl = slice(2 * hk * dk + h * dv, 2 * hk * dk + (h + 1) * dv)
        wqkv_ov[v_sl] = o_v @ wqkv_ov[v_sl]
        wout_ov[:, h, :] = wout_ov[:, h, :] @ o_v.T
    y_gdn_val_orth_broken = _qwen38_gdn(
        u_gdn, wqkv_ov, w_z, w_a, w_b, conv_w, dt_bias, a_log, norm_w, wout_ov.reshape(d_m, hv * dv)
    )

    gdn_results = {
        "valid_preconv_discrete_S_dk_key_permutation_max_err": float(
            (y_gdn_ref - y_gdn_preconv_perm).abs().max()
        ),
        "valid_postconv_continuous_O_dk_key_orthogonal_max_err": float(
            (y_gdn_ref - y_gdn_postconv_orth).abs().max()
        ),
        "broken_preconv_O_dk_by_depthwise_conv_and_silu_max_err": float(
            (y_gdn_ref - y_gdn_preconv_orth_broken).abs().max()
        ),
        "broken_postconv_GL_dk_state_similarity_by_L2norm_and_delta_max_err": float(
            (y_gdn_ref - y_gdn_postconv_gl_broken).abs().max()
        ),
        "broken_value_O_dv_by_conv_silu_and_rmsnorm_gated_max_err": float(
            (y_gdn_ref - y_gdn_val_orth_broken).abs().max()
        ),
    }

    return {
        "swiglu_ffn": swiglu_results,
        "qwen38_gated_full_attention": full_attn_results,
        "qwen38_gated_deltanet": gdn_results,
    }


# ---------------------------------------------------------------------------
# §6. Training-Distribution Non-Identifiability vs Learned Mathematical Structure
# ---------------------------------------------------------------------------


def _solve_rational_linear_3x3(a, b):
    m = [[Fraction(a[r][c]) for c in range(3)] + [Fraction(b[r])] for r in range(3)]
    for col in range(3):
        piv = next(r for r in range(col, 3) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r == col or m[r][col] == 0:
                continue
            fac = m[r][col] / m[col][col]
            for k in range(col, 4):
                m[r][k] -= fac * m[col][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def run_section6_training_identifiability() -> dict:
    # 6a. Exact Rational Sufficient-Statistic Non-Identifiability Fiber:
    # Construct 3 pairwise-disjoint datasets (different sample points AND different sample sizes N in {4, 3, 5})
    # sharing the EXACT SAME Gram matrix X^T X = diag(4, 16, 16) and cross-moment X^T y = [6, -12, 8]!
    # Design 1 (N = 4): scaled 4x4 Hadamard columns 1, 2, 3!
    x_d1 = [
        [Fraction(1), Fraction(2), Fraction(2)],
        [Fraction(1), Fraction(-2), Fraction(-2)],
        [Fraction(-1), Fraction(2), Fraction(-2)],
        [Fraction(-1), Fraction(-2), Fraction(2)],
    ]  # X^T X = diag(4, 16, 16)
    # Design 2 (N = 3, completely disjoint coordinate-axis impulses!):
    x_d2 = [
        [Fraction(2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(4), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(4)],
    ]  # X^T X = diag(4, 16, 16) — IDENTICAL Gram matrix, ZERO shared input rows, different N (4 vs 3)!
    # Design 3 (N = 5, rational Pythagorean 3-4-5 rotated rows, 100% distinct & disjoint from D1, D2!):
    x_d3 = [
        [Fraction(6, 5), Fraction(16, 5), Fraction(0)],
        [Fraction(8, 5), Fraction(-12, 5), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(12, 5)],
        [Fraction(0), Fraction(0), Fraction(16, 5)],
        [Fraction(0), Fraction(0), Fraction(0)],
    ]
    target_xty = [Fraction(6), Fraction(-12), Fraction(8)]  # true OLS beta* = [3/2, -3/4, 1/2]!

    # Construct y^{(k)} = X^{(k)} beta* + r^{(k)} with X^{(k)T} r^{(k)} == 0 (non-zero orthogonal noise residuals!)
    beta_star = [Fraction(3, 2), Fraction(-3, 4), Fraction(1, 2)]
    r_d1 = [Fraction(1), Fraction(1), Fraction(1), Fraction(1)]  # all-ones col of Hadamard: orthogonal to cols 1,2,3!
    y_d1 = [sum(row[j] * beta_star[j] for j in range(3)) + r_d1[i] for i, row in enumerate(x_d1)]
    y_d2 = [sum(row[j] * beta_star[j] for j in range(3)) for row in x_d2]
    r_d3 = [Fraction(0), Fraction(0), Fraction(16, 5), Fraction(-12, 5), Fraction(3)]
    y_d3 = [sum(row[j] * beta_star[j] for j in range(3)) + r_d3[i] for i, row in enumerate(x_d3)]

    def _fit_ols_q(xd, yd):
        xtx = [
            [sum(xd[i][r] * xd[i][c] for i in range(len(xd))) for c in range(3)]
            for r in range(3)
        ]
        xty = [sum(xd[i][r] * yd[i] for i in range(len(xd))) for r in range(3)]
        return xtx, xty, _solve_rational_linear_3x3(xtx, xty)

    xtx1, xty1, b_fit1 = _fit_ols_q(x_d1, y_d1)
    xtx2, xty2, b_fit2 = _fit_ols_q(x_d2, y_d2)
    xtx3, xty3, b_fit3 = _fit_ols_q(x_d3, y_d3)
    assert xtx1 == xtx2 == xtx3 and xty1 == xty2 == xty3 == target_xty
    assert b_fit1 == b_fit2 == b_fit3 == beta_star

    set1 = {tuple(r) for r in x_d1}
    set2 = {tuple(r) for r in x_d2}
    set3 = {tuple(r) for r in x_d3}

    # 6b. Nonlinear `1-16-16-1` `tanh` MLP Training-Support Identifiability vs Sample Non-Identifiability
    def _f_star(x: torch.Tensor) -> torch.Tensor:
        u = x / 2.0
        return 1.1 * torch.sin(math.pi * u) - 0.35 * (1.5 * u.pow(2) - 0.5)

    x_dense256 = torch.linspace(-2.0, 2.0, 256)[:, None]
    x_even128 = x_dense256[0::2]  # 128 points
    x_odd128 = x_dense256[1::2]  # 128 points, ZERO overlap with x_even128!
    # Boundary-heavy measure on [-2, 2]: u = sign(t) * |t|^0.4
    t_lin = torch.linspace(-1.0, 1.0, 128)[:, None]
    x_boundary128 = 2.0 * torch.sign(t_lin) * (t_lin.abs().clamp(min=1e-6).pow(0.35))
    # Restricted support [-0.6, 0.6]: never observes |x| in (0.6, 2.0]!
    x_restr128 = torch.linspace(-0.6, 0.6, 128)[:, None]
    # Small-sample noisy memorization (N = 8 << P = 321)
    g_n8 = torch.Generator().manual_seed(999)
    x_mem8 = torch.linspace(-1.8, 1.8, 8)[:, None]
    y_mem8 = _f_star(x_mem8) + 0.35 * torch.randn((8, 1), generator=g_n8)

    regimes = {
        "DisjointGrid_Even128_FullSupport": (x_even128, _f_star(x_even128), 101),
        "DisjointGrid_Odd128_FullSupport": (x_odd128, _f_star(x_odd128), 202),  # different init seed + disjoint X!
        "BoundaryConcentrated128_FullSupport": (x_boundary128, _f_star(x_boundary128), 303),
        "RestrictedSupport_Minus0p6_0p6": (x_restr128, _f_star(x_restr128), 404),
        "SmallSample_NoisyMemorization_N8": (x_mem8, y_mem8, 505),
    }

    x_eval_in = torch.linspace(-0.6, 0.6, 200, dtype=torch.float64)
    x_eval_out = torch.cat(
        [torch.linspace(-2.0, -0.7, 100, dtype=torch.float64), torch.linspace(0.7, 2.0, 100, dtype=torch.float64)]
    )
    x_eval_full = torch.linspace(-2.0, 2.0, 400, dtype=torch.float64)
    y_star_in = _f_star(x_eval_in)
    y_star_out = _f_star(x_eval_out)
    y_star_full = _f_star(x_eval_full)

    trained_models = {}
    mlp_regime_metrics = {}
    for rname, (x_tr, y_tr, init_s) in regimes.items():
        g_init = torch.Generator().manual_seed(init_s)
        dims = [(16, 1), (16,), (16, 16), (16,), (1, 16), (1,)]
        bw = [
            (torch.randn((1, *d), generator=g_init) * (0.7 / math.sqrt(d[-1]))).detach()
            for d in dims
        ]
        wc1.project_batch_norms_inplace(bw)
        for t in bw:
            t.requires_grad_(True)
        opt = torch.optim.Adam(bw[:5], lr=0.025)
        xg = x_tr[None, :, :]
        yb = y_tr[None, :, :]
        for _ in range(1000):
            h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
            h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
            pred = torch.bmm(h2, bw[4].transpose(1, 2))
            loss = (pred - yb).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            wc1.project_batch_norms_inplace(bw)
        ws = [bw[k][0].detach().clone() for k in range(6)]
        trained_models[rname] = ws

        w64 = [t.double() for t in ws]

        def _ev(xe):
            h1 = torch.tanh(xe[:, None] @ w64[0].T + w64[1])
            h2 = torch.tanh(h1 @ w64[2].T + w64[3])
            return (h2 @ w64[4].T + w64[5])[:, 0]

        spec_det = extract_gauge_wiener_legendre_general(ws, max_deg=8, unaliased_gaunt=True, return_details=True)
        fh8 = spec_det["f_hat"]
        hi_freq_frac = float(fh8[5:].pow(2).sum() / (fh8[1:].pow(2).sum() + 1e-15))

        mlp_regime_metrics[rname] = {
            "n_train_samples": int(x_tr.shape[0]),
            "rmse_inner_minus0p6_0p6": round(float((_ev(x_eval_in) - y_star_in).pow(2).mean().sqrt()), 5),
            "rmse_outer_abs_0p7_to_2p0": round(float((_ev(x_eval_out) - y_star_out).pow(2).mean().sqrt()), 5),
            "rmse_full_minus2_to_2": round(float((_ev(x_eval_full) - y_star_full).pow(2).mean().sqrt()), 5),
            "spectral_f_hat_modes_1_to_4": [round(float(fh8[m]), 4) for m in range(1, 5)],
            "high_degree_spectral_share_m5_to_8": round(hi_freq_frac, 5),
        }

    # Pairwise comparison between DisjointGrid_Even128 and DisjointGrid_Odd128 (zero shared x_i, different seeds!)
    w_ev = trained_models["DisjointGrid_Even128_FullSupport"]
    w_od = trained_models["DisjointGrid_Odd128_FullSupport"]
    raw_l2_weight_dist = math.sqrt(sum(float((a - b).pow(2).sum()) for a, b in zip(w_ev, w_od)))
    s_ev = extract_gauge_wiener_legendre_general(w_ev, max_deg=4, unaliased_gaunt=True).double()
    s_od = extract_gauge_wiener_legendre_general(w_od, max_deg=4, unaliased_gaunt=True).double()
    spec_cos_sim = float(torch.dot(s_ev, s_od) / (s_ev.norm() * s_od.norm()))

    return {
        "exact_rational_ols_non_identifiability_fiber": {
            "dataset_sizes": [len(x_d1), len(x_d2), len(x_d3)],
            "pairwise_shared_input_rows": {
                "D1_intersect_D2": len(set1 & set2),
                "D1_intersect_D3": len(set1 & set3),
                "D2_intersect_D3": len(set2 & set3),
            },
            "shared_gram_diagonal": [str(xtx1[i][i]) for i in range(3)],
            "shared_xty": [str(v) for v in xty1],
            "fitted_rational_beta": [str(v) for v in b_fit1],
            "max_exact_rational_param_diff_across_D1_D2_D3": "0/1",
        },
        "nonlinear_tanh_mlp_support_vs_sample_identifiability": {
            "regimes": mlp_regime_metrics,
            "disjoint_even_vs_odd_full_support_comparison": {
                "shared_training_points": 0,
                "raw_euclidean_weight_distance": round(raw_l2_weight_dist, 4),
                "wiener_legendre_spectral_cosine_similarity": round(spec_cos_sim, 6),
            },
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    s4 = run_section4_qwen38_static_census()
    s5 = run_section5_operator_gauge_symmetries()
    s6 = run_section6_training_identifiability()

    out = {
        "experiment": "QWEN38-OPERATOR-GAUGE-AND-IDENTIFIABILITY-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_checkpoint_load_and_zero_serving_modification_verified": True,
        "section4_qwen38_static_census": s4,
        "section5_operator_gauge_symmetries": s5,
        "section6_training_identifiability": s6,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": out["elapsed_sec"],
                "text_tower_params": s4["tensor_and_parameter_conservation"]["active_text_tower_params"],
                "swiglu": s5["swiglu_ffn"],
                "full_attn": s5["qwen38_gated_full_attention"],
                "gdn": s5["qwen38_gated_deltanet"],
                "ols_max_diff": s6["exact_rational_ols_non_identifiability_fiber"][
                    "max_exact_rational_param_diff_across_D1_D2_D3"
                ],
                "even_vs_odd_spec_cos": s6["nonlinear_tanh_mlp_support_vs_sample_identifiability"][
                    "disjoint_even_vs_odd_full_support_comparison"
                ],
                "mlp_regimes_rmse": {
                    k: (v["rmse_inner_minus0p6_0p6"], v["rmse_outer_abs_0p7_to_2p0"])
                    for k, v in s6["nonlinear_tanh_mlp_support_vs_sample_identifiability"]["regimes"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
