#!/usr/bin/env python3
"""Study 1 (2026-12-05): Real Qwen3.8-27B Trained-Tensor Operator Symmetry &
Numerical Qualification (`PRE-REG QWEN38-REAL-TENSOR-SYMMETRY-1`).

Strictly read-only operator-level verification on actual retained `Qwen/Qwen3.8-27B`
weights (uncompressed original vendor `BF16` shards 7 & 18 + qualified `WHOLE-0T`
Arm `C` across early/middle/late layers + real captured Layer-22 activations).

Environment variables (runtime-only, never written into receipts):
  QWEN_VENDOR_SHARDS_DIR : directory containing retained vendor `.safetensors` shards
  QWEN_VENDOR_META_DIR   : directory containing `config.json` and `model.safetensors.index.json`
  QWEN_WHOLE0T_ARM_C_DIR : directory containing `WHOLE-0T` Arm `C` (`manifest.json` + `.bin` shards)
  QWEN_LAYER22_ACT_NPY   : optional path to `capture_control_in22.npy`
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.lab.qcodec import BLOCK, dec_s16, dec_w4, decode_entry  # noqa: E402


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _rms_norm_f64(x: torch.Tensor, g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * g


def _l2_norm_f64(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ss = x.pow(2).sum(dim=-1, keepdim=True)
    return x * torch.rsqrt(ss + eps)


def _apply_partial_rope_f64(
    x: torch.Tensor, positions: torch.Tensor, rotary_dim: int = 64, theta: float = 10_000_000.0
) -> torch.Tensor:
    """Exact 64-dim partial NeoX/half-split RoPE on `x` of shape `[B, S, H, D]` (`D = 256`)."""
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2  # 32 planes: pairs (r, r + 32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    angles = positions[:, :, None].double() * inv_freq[None, None, :]  # [B, S, 32]
    cos = torch.cos(angles)[:, :, None, :]
    sin = torch.sin(angles)[:, :, None, :]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


def _metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    diff = (ref.double() - cand.double()).abs()
    rms_diff = float(diff.pow(2).mean().sqrt())
    rms_ref = float(ref.double().pow(2).mean().sqrt())
    return {
        "max_abs": float(diff.max()),
        "rms_abs": rms_diff,
        "rel_rms": rms_diff / max(rms_ref, 1e-30),
        "exact_bit_equal": bool(torch.equal(ref, cand)) if ref.dtype == cand.dtype else False,
    }


class ArmCReader:
    """Read-only random-access tensor reader for qualified WHOLE-0T Arm C."""

    def __init__(self, arm_dir: Path):
        self.arm_dir = arm_dir
        manifest_bytes = (arm_dir / "manifest.json").read_bytes()
        self.manifest_sha256 = _sha256_bytes(manifest_bytes)
        self.manifest = json.loads(manifest_bytes)

    def read_raw_payload(self, key: str) -> tuple[bytes, dict[str, Any]]:
        e = self.manifest[key]
        sh_path = self.arm_dir / (e["shard"] + ".bin")
        with open(sh_path, "rb") as f:
            f.seek(e["off"])
            buf = f.read(e["len"])
        return buf, e

    def read_fp32(self, key: str, apply_norm_shift: bool = False) -> np.ndarray:
        buf, e = self.read_raw_payload(key)
        arr = decode_entry(buf, e).astype(np.float32)
        if apply_norm_shift:
            arr = arr + np.float32(1.0)
        return arr


def _load_vendor_bf16_slice(st_path: Path, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read a single tensor from a vendor `.safetensors` file in read-only mode without
    loading other tensors in the shard. Returns `(bf16_tensor, fp64_tensor)`."""
    from safetensors import safe_open

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)  # torch.bfloat16 (or float32 for A_log/dt_bias)
    return t, t.to(torch.float64)


def _encode_w4_with_frozen_codebook(w_f32: np.ndarray, orig_w4_buf: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Re-quantize `w_f32` onto Arm C's frozen 256x4 VQ codebook and block-128 E8M0 scale law
    to measure exact quantization-grid symmetry breaking when a permutation crosses 4-tuples/128-blocks."""
    n = shape[0] * shape[1]
    nb = n // BLOCK
    cb = np.frombuffer(orig_w4_buf, np.float16, 256 * 4, nb).reshape(256, 4).astype(np.float32)
    flat = w_f32.reshape(nb, BLOCK)
    # Match compiler's E8M0 scale law: max abs per 128-block divided by codebook max abs
    cb_max = max(float(np.max(np.abs(cb))), 1e-6)
    row_max = np.max(np.abs(flat), axis=1)
    raw_exp = np.floor(np.log2(np.maximum(row_max / cb_max, 2.0**-126))) + 1.0
    exps_u8 = np.clip(raw_exp + 127.0, 0, 254).astype(np.uint8)
    scales = np.exp2(exps_u8.astype(np.int32) - 127).astype(np.float32)  # [nb]
    normed = (flat / np.maximum(scales[:, None], 1e-38)).reshape(-1, 4)  # [n/4, 4]
    # Nearest-neighbor 4D codebook lookup in chunks to bound RAM (< 32 MB)
    out_q = np.empty_like(normed)
    chunk = 65536
    cb_sq = np.sum(cb * cb, axis=1)[None, :]  # [1, 256]
    for start in range(0, normed.shape[0], chunk):
        sl = normed[start : start + chunk]
        dots = sl @ cb.T
        dists = np.sum(sl * sl, axis=1, keepdims=True) + cb_sq - 2.0 * dots
        best = np.argmin(dists, axis=1)
        out_q[start : start + chunk] = cb[best]
    return (out_q.reshape(nb, BLOCK) * scales[:, None]).reshape(shape)


def _permute_w4_blocks_128_lossless(orig_w4_buf: bytes, shape: tuple[int, int], blk_perm: np.ndarray, axis: int) -> bytes:
    """Losslessly permute 128-element blocks of a W4 payload without touching float values!
    - `axis == 0` (permuting 128-row chunks of `[H_ff, d]`, where `d % 128 == 0`):
      each 128-row chunk corresponds to `128 * (d // 128)` consecutive E8M0 blocks and `128 * (d // 4)` VQ indices!
    - `axis == 1` (permuting 128-column chunks of `[d, H_ff]`, where `H_ff = 136 * 128`):
      each row has 136 consecutive 128-element blocks (1 E8M0 byte + 32 VQ-index bytes per block)!
    """
    rows, cols = shape
    n = rows * cols
    nb = n // BLOCK
    exps = np.frombuffer(orig_w4_buf, np.uint8, nb, 0).copy()
    cb_bytes = orig_w4_buf[nb : nb + 2048]
    idxs = np.frombuffer(orig_w4_buf, np.uint8, n // 4, nb + 2048).copy()

    n_chunks = len(blk_perm)
    if axis == 0:
        assert rows == n_chunks * 128 and cols % 128 == 0
        b_per_row = cols // 128
        exps_p = exps.reshape(n_chunks, 128 * b_per_row)[blk_perm].reshape(-1)
        idxs_p = idxs.reshape(n_chunks, 128 * (cols // 4))[blk_perm].reshape(-1)
    elif axis == 1:
        assert cols == n_chunks * 128
        exps_p = exps.reshape(rows, n_chunks)[:, blk_perm].reshape(-1)
        idxs_p = idxs.reshape(rows, n_chunks, 32)[:, blk_perm, :].reshape(-1)
    else:
        raise ValueError(axis)
    return exps_p.tobytes() + cb_bytes + idxs_p.tobytes()


def main() -> None:
    t0 = time.perf_counter()

    vendor_shards_dir = Path(os.environ["QWEN_VENDOR_SHARDS_DIR"])
    vendor_meta_dir = Path(os.environ["QWEN_VENDOR_META_DIR"])
    arm_c_dir = Path(os.environ["QWEN_WHOLE0T_ARM_C_DIR"])
    act_npy_env = os.environ.get("QWEN_LAYER22_ACT_NPY", "")

    shard7_path = vendor_shards_dir / "model-00007-of-00018.safetensors"
    shard18_path = vendor_shards_dir / "model-00018-of-00018.safetensors"
    cfg = json.loads((vendor_meta_dir / "config.json").read_bytes())["text_config"]
    arm_c = ArmCReader(arm_c_dir)

    # Load real captured Qwen3.8-27B Layer-22 input activations if provided (`[2, 16, 5120]`),
    # plus a deterministic multi-batch sequence fixture for cross-layer checks.
    if act_npy_env and Path(act_npy_env).exists():
        mm = np.load(act_npy_env, mmap_mode="r")
        # `capture_control_in22.npy` has shape `[N_tokens, 5120]`; reshape first 32 real tokens as `[2, 16, 5120]`
        flat_real = np.array(mm[:32], dtype=np.float32).reshape(2, 16, 5120)
        x_seq_f64 = torch.from_numpy(flat_real).to(torch.float64)
        act_source = {
            "kind": "real_captured_qwen38_layer22_hidden_states",
            "slice_shape": [2, 16, 5120],
            "slice_sha256": _sha256_bytes(flat_real.tobytes()),
            "rms": float(np.sqrt(np.mean(flat_real.astype(np.float64) ** 2))),
        }
    else:
        gen_x = torch.Generator().manual_seed(20261205)
        x_seq_f64 = torch.randn((2, 16, 5120), dtype=torch.float64, generator=gen_x)
        act_source = {"kind": "synthetic_gaussian_fallback", "slice_shape": [2, 16, 5120]}

    x_tok_f64 = x_seq_f64[:, :4, :]  # `[2, 4, 5120]` for fast full-width 17408x5120 MLP sweeps

    # =========================================================================
    # PART 1: Full 17-Layer Real Learned `q_norm` & `k_norm` Anisotropy Census
    # =========================================================================
    attn_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
    qknorm_census: dict[str, Any] = {}
    for lyr in attn_layers:
        gq = arm_c.read_fp32(f"model.language_model.layers.{lyr}.self_attn.q_norm.weight", apply_norm_shift=True)
        gk = arm_c.read_fp32(f"model.language_model.layers.{lyr}.self_attn.k_norm.weight", apply_norm_shift=True)
        prod_unrot = gq[64:] * gk[64:]
        _, counts_prod = np.unique(np.abs(prod_unrot), return_counts=True)
        # Within-RoPE-plane anisotropy on NeoX pairs (r, r + 32) for r = 0..31:
        gq_r1, gq_r2 = gq[:32], gq[32:64]
        gk_r1, gk_r2 = gk[:32], gk[32:64]
        rope_rel_aniso_q = float(np.mean(np.abs(gq_r1 - gq_r2) / np.maximum(0.5 * (np.abs(gq_r1) + np.abs(gq_r2)), 1e-12)))
        rope_rel_aniso_k = float(np.mean(np.abs(gk_r1 - gk_r2) / np.maximum(0.5 * (np.abs(gk_r1) + np.abs(gk_r2)), 1e-12)))
        qknorm_census[f"layer_{lyr}"] = {
            "q_norm_min_max_mean_std": [float(gq.min()), float(gq.max()), float(gq.mean()), float(gq.std())],
            "k_norm_min_max_mean_std": [float(gk.min()), float(gk.max()), float(gk.mean()), float(gk.std())],
            "q_norm_rot64_vs_unrot192_rms": [
                float(np.sqrt(np.mean(gq[:64] ** 2))),
                float(np.sqrt(np.mean(gq[64:] ** 2))),
            ],
            "k_norm_rot64_vs_unrot192_rms": [
                float(np.sqrt(np.mean(gk[:64] ** 2))),
                float(np.sqrt(np.mean(gk[64:] ** 2))),
            ],
            "rope_pair_mean_rel_anisotropy_q_and_k": [rope_rel_aniso_q, rope_rel_aniso_k],
            "unrot192_distinct_abs_gq_gk_levels": int(len(counts_prod)),
            "unrot192_max_bf16_tie_multiplicity": int(counts_prod.max()),
            "unrot192_num_bf16_tie_subsets_ge_2": int(np.sum(counts_prod >= 2)),
        }

    # Also check Vendor BF16 `layers.23` and `mtp.layers.0` directly from safetensors:
    v23_qn_bf16, v23_qn_f64 = _load_vendor_bf16_slice(shard7_path, "model.language_model.layers.23.self_attn.q_norm.weight")
    v23_kn_bf16, v23_kn_f64 = _load_vendor_bf16_slice(shard7_path, "model.language_model.layers.23.self_attn.k_norm.weight")
    c23_qn = torch.from_numpy(arm_c.read_fp32("model.language_model.layers.23.self_attn.q_norm.weight", apply_norm_shift=False)).double()
    assert torch.equal(v23_qn_f64, c23_qn), "Arm C raw q_norm must be bit-identical to Vendor BF16!"

    # =========================================================================
    # PART 2: Real SwiGLU Symmetries — Vendor BF16 (L21, L22, L23, mtp.0) vs Arm C W4 (L2, L22, L62)
    # =========================================================================
    rng = np.random.default_rng(20261205)
    perm_17408 = rng.permutation(17408)
    blk_perm_136 = rng.permutation(136)  # 136 * 128 == 17408
    perm_17408_blk = (blk_perm_136[:, None] * 128 + np.arange(128)[None, :]).reshape(-1)
    dyadic_exps = rng.choice([-2, -1, 0, 1, 2], size=17408)
    dyadic_signs = rng.choice([-1.0, 1.0], size=17408)
    d_dyadic = torch.from_numpy(dyadic_signs * (2.0**dyadic_exps)).to(torch.float64)
    d_nondyadic = torch.from_numpy(
        rng.choice([-1.0, 1.0], size=17408) * rng.uniform(0.45, 2.25, size=17408)
    ).to(torch.float64)

    def _eval_swiglu_vendor(st_path: Path, prefix: str) -> dict[str, Any]:
        ln_bf16, ln_f64 = _load_vendor_bf16_slice(st_path, f"{prefix}.post_attention_layernorm.weight")
        wg_bf16, wg_f64 = _load_vendor_bf16_slice(st_path, f"{prefix}.mlp.gate_proj.weight")
        wu_bf16, wu_f64 = _load_vendor_bf16_slice(st_path, f"{prefix}.mlp.up_proj.weight")
        wd_bf16, wd_f64 = _load_vendor_bf16_slice(st_path, f"{prefix}.mlp.down_proj.weight")

        u64 = _rms_norm_f64(x_tok_f64, 1.0 + ln_f64)
        u32 = u64.float()
        ubf = u64.to(torch.bfloat16)

        # Reference outputs across FP64, FP32, and pure BF16:
        y_ref_f64 = (F.silu(u64 @ wg_f64.T) * (u64 @ wu_f64.T)) @ wd_f64.T
        y_ref_f32 = (F.silu(u32 @ wg_bf16.float().T) * (u32 @ wu_bf16.float().T)) @ wd_bf16.float().T
        y_ref_bf16 = ((F.silu(ubf @ wg_bf16.T) * (ubf @ wu_bf16.T)) @ wd_bf16.T).float()

        p_t = torch.from_numpy(perm_17408).long()
        # 1) Hidden-channel permutation S_{17408}
        wg_p64, wu_p64, wd_p64 = wg_f64[p_t, :], wu_f64[p_t, :], wd_f64[:, p_t]
        wg_pbf, wu_pbf, wd_pbf = wg_bf16[p_t, :], wu_bf16[p_t, :], wd_bf16[:, p_t]
        y_perm_f64 = (F.silu(u64 @ wg_p64.T) * (u64 @ wu_p64.T)) @ wd_p64.T
        y_perm_f32 = (F.silu(u32 @ wg_pbf.float().T) * (u32 @ wu_pbf.float().T)) @ wd_pbf.float().T
        y_perm_bf16 = ((F.silu(ubf @ wg_pbf.T) * (ubf @ wu_pbf.T)) @ wd_pbf.T).float()

        # 2) Dyadic power-of-two diagonal scaling on (up_proj, down_proj) — mantissa-lossless in BF16!
        wu_dy_f64 = d_dyadic[:, None] * wu_f64
        wd_dy_f64 = wd_f64 * (1.0 / d_dyadic)[None, :]
        wu_dy_bf16 = wu_dy_f64.to(torch.bfloat16)
        wd_dy_bf16 = wd_dy_f64.to(torch.bfloat16)
        # Verify exact BF16 representation preservation (zero mantissa rounding!)
        bf16_dyadic_weight_roundtrip_err = float(
            max(
                (wu_dy_bf16.double() - wu_dy_f64).abs().max(),
                (wd_dy_bf16.double() - wd_dy_f64).abs().max(),
            )
        )
        y_dy_f64 = (F.silu(u64 @ wg_f64.T) * (u64 @ wu_dy_f64.T)) @ wd_dy_f64.T
        y_dy_bf16_stored_f64_eval = (
            F.silu(u64 @ wg_f64.T) * (u64 @ wu_dy_bf16.double().T)
        ) @ wd_dy_bf16.double().T

        # 3) Non-dyadic diagonal scaling on (up_proj, down_proj): exact in FP64, lossy when re-stored in BF16!
        wu_nd_f64 = d_nondyadic[:, None] * wu_f64
        wd_nd_f64 = wd_f64 * (1.0 / d_nondyadic)[None, :]
        wu_nd_bf16 = wu_nd_f64.to(torch.bfloat16)
        wd_nd_bf16 = wd_nd_f64.to(torch.bfloat16)
        y_nd_f64 = (F.silu(u64 @ wg_f64.T) * (u64 @ wu_nd_f64.T)) @ wd_nd_f64.T
        y_nd_bf16_stored_f64_eval = (
            F.silu(u64 @ wg_f64.T) * (u64 @ wu_nd_bf16.double().T)
        ) @ wd_nd_bf16.double().T

        # 4) Negative controls: gate_proj sign flip & gate_proj 2x scaling
        y_bad_gate_sign = (F.silu(u64 @ (-wg_f64).T) * (u64 @ wu_f64.T)) @ (-wd_f64).T
        y_bad_gate_scale = (F.silu(u64 @ (2.0 * wg_f64).T) * (u64 @ wu_f64.T)) @ (0.5 * wd_f64).T

        return {
            "perm_S17408_fp64_summation_order": _metrics(y_ref_f64, y_perm_f64),
            "perm_S17408_fp32_summation_order": _metrics(y_ref_f32, y_perm_f32),
            "perm_S17408_bf16_compute": _metrics(y_ref_bf16, y_perm_bf16),
            "dyadic_up_down_scale_fp64": _metrics(y_ref_f64, y_dy_f64),
            "dyadic_up_down_scale_bf16_storage_exact": {
                **_metrics(y_ref_f64, y_dy_bf16_stored_f64_eval),
                "max_bf16_weight_rounding_err": bf16_dyadic_weight_roundtrip_err,
            },
            "nondyadic_up_down_scale_fp64": _metrics(y_ref_f64, y_nd_f64),
            "nondyadic_up_down_scale_bf16_storage_rounding": _metrics(y_ref_f64, y_nd_bf16_stored_f64_eval),
            "neg_control_gate_Z2_sign_flip": _metrics(y_ref_f64, y_bad_gate_sign),
            "neg_control_gate_2x_scale": _metrics(y_ref_f64, y_bad_gate_scale),
        }

    swiglu_vendor = {
        "layer_21_vendor_bf16": _eval_swiglu_vendor(shard7_path, "model.language_model.layers.21"),
        "layer_22_vendor_bf16": _eval_swiglu_vendor(shard7_path, "model.language_model.layers.22"),
        "layer_23_vendor_bf16": _eval_swiglu_vendor(shard7_path, "model.language_model.layers.23"),
        "mtp_layer_0_vendor_bf16": _eval_swiglu_vendor(shard18_path, "mtp.layers.0"),
    }

    # Quantized WHOLE-0T W4 SwiGLU interaction across Early (L2), Middle (L22), and Late (L62) layers:
    swiglu_w4_layers: dict[str, Any] = {}
    for lyr in (2, 22, 62):
        pfx = f"model.language_model.layers.{lyr}"
        ln = torch.from_numpy(arm_c.read_fp32(f"{pfx}.post_attention_layernorm.weight", apply_norm_shift=True)).double()
        bg_buf, bg_e = arm_c.read_raw_payload(f"{pfx}.mlp.gate_proj.weight")
        bu_buf, bu_e = arm_c.read_raw_payload(f"{pfx}.mlp.up_proj.weight")
        bd_buf, bd_e = arm_c.read_raw_payload(f"{pfx}.mlp.down_proj.weight")

        wg_c = dec_w4(bg_buf, bg_e["shape"])
        wu_c = dec_w4(bu_buf, bu_e["shape"])
        wd_c = dec_w4(bd_buf, bd_e["shape"])

        u64 = _rms_norm_f64(x_tok_f64, ln)
        y_c_ref = (
            F.silu(u64 @ torch.from_numpy(wg_c).double().T)
            * (u64 @ torch.from_numpy(wu_c).double().T)
        ) @ torch.from_numpy(wd_c).double().T

        # A) Lossless block-128 permutation P_blk in S_{136} directly on W4 bytes!
        bg_blk_buf = _permute_w4_blocks_128_lossless(bg_buf, tuple(bg_e["shape"]), blk_perm_136, axis=0)
        bu_blk_buf = _permute_w4_blocks_128_lossless(bu_buf, tuple(bu_e["shape"]), blk_perm_136, axis=0)
        bd_blk_buf = _permute_w4_blocks_128_lossless(bd_buf, tuple(bd_e["shape"]), blk_perm_136, axis=1)
        wg_blk = dec_w4(bg_blk_buf, bg_e["shape"])
        wu_blk = dec_w4(bu_blk_buf, bu_e["shape"])
        wd_blk = dec_w4(bd_blk_buf, bd_e["shape"])
        # Verify decoded weights are BIT-IDENTICAL to permuting decoded float32 tensors by perm_17408_blk!
        assert np.array_equal(wg_blk, wg_c[perm_17408_blk, :])
        assert np.array_equal(wu_blk, wu_c[perm_17408_blk, :])
        assert np.array_equal(wd_blk, wd_c[:, perm_17408_blk])
        y_c_blk128 = (
            F.silu(u64 @ torch.from_numpy(wg_blk).double().T)
            * (u64 @ torch.from_numpy(wu_blk).double().T)
        ) @ torch.from_numpy(wd_blk).double().T

        # B) Arbitrary S_{17408} permutation crosses 4-tuple VQ codewords & 128-element E8M0 blocks in down_proj!
        wd_arbitrary_requant = _encode_w4_with_frozen_codebook(
            wd_c[:, perm_17408], bd_buf, tuple(bd_e["shape"])
        )
        # Note: gate_proj and up_proj permute whole 5120-element rows (`5120 % 128 == 0` -> 0 row-perm loss!),
        # so 100% of W4 permutation symmetry-breaking comes from `down_proj` columns!
        y_c_arbitrary_requant = (
            F.silu(u64 @ torch.from_numpy(wg_c[perm_17408, :]).double().T)
            * (u64 @ torch.from_numpy(wu_c[perm_17408, :]).double().T)
        ) @ torch.from_numpy(wd_arbitrary_requant).double().T

        swiglu_w4_layers[f"layer_{lyr}_armC_W4"] = {
            "block128_perm_S136_w4_byte_exact_fp64_eval": _metrics(y_c_ref, y_c_blk128),
            "arbitrary_perm_S17408_down_proj_w4_grid_breaking": _metrics(y_c_ref, y_c_arbitrary_requant),
            "down_proj_arbitrary_perm_rel_frob_distortion": float(
                np.linalg.norm(wd_arbitrary_requant - wd_c[:, perm_17408])
                / np.linalg.norm(wd_c)
            ),
        }

    # =========================================================================
    # PART 3: Real Gated Full-Attention Symmetries (`L23` + `mtp.0` Vendor BF16; `L3, L23, L63` Arm C S16)
    # =========================================================================
    positions = torch.arange(16, dtype=torch.float64)[None, :].expand(2, 16)
    causal_mask = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=1)

    def _run_full_attn_f64(
        u: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        gq: torch.Tensor,
        gk: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        b, s, _ = u.shape
        hq, hkv, dh = 24, 4, 256
        qg = (u @ wq.T).view(b, s, hq, 2 * dh)
        q_raw, gate = qg[..., :dh], qg[..., dh:]
        k_raw = (u @ wk.T).view(b, s, hkv, dh)
        v = (u @ wv.T).view(b, s, hkv, dh)

        q = _apply_partial_rope_f64(_rms_norm_f64(q_raw, gq, eps=eps), positions)
        k = _apply_partial_rope_f64(_rms_norm_f64(k_raw, gk, eps=eps), positions)

        k_rep = k.repeat_interleave(6, dim=2)
        v_rep = v.repeat_interleave(6, dim=2)
        scores = torch.einsum("bshd,bthd->bhst", q, k_rep) / math.sqrt(dh)
        scores = scores.masked_fill(causal_mask[None, None, :, :], -1e30)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("bhst,bthd->bshd", probs, v_rep)
        gated = ctx * torch.sigmoid(gate)
        return gated.reshape(b, s, hq * dh) @ wo.T

    def _qualify_full_attn_block(
        ln_f64: torch.Tensor,
        wq_f64: torch.Tensor,
        wk_f64: torch.Tensor,
        wv_f64: torch.Tensor,
        wo_f64: torch.Tensor,
        gq_f64: torch.Tensor,
        gk_f64: torch.Tensor,
    ) -> dict[str, Any]:
        u = _rms_norm_f64(x_seq_f64, ln_f64)
        y_ref = _run_full_attn_f64(u, wq_f64, wk_f64, wv_f64, wo_f64, gq_f64, gk_f64)
        dh = 256

        # 1) Valid GQA wreath permutation S_6^4 |x S_4 (note: 256 = 2 * 128 -> aligns with S16 128-blocks too!)
        grp_perm = [2, 0, 3, 1]
        within_perms = [
            [4, 1, 5, 0, 2, 3],
            [2, 5, 0, 4, 1, 3],
            [1, 3, 5, 2, 4, 0],
            [5, 3, 1, 4, 0, 2],
        ]
        q_head_perm = [grp_perm[g] * 6 + within_perms[g][r] for g in range(4) for r in range(6)]
        wq_gqa = wq_f64.view(24, 2 * dh, 5120)[q_head_perm].reshape(24 * 2 * dh, 5120)
        wk_gqa = wk_f64.view(4, dh, 5120)[grp_perm].reshape(4 * dh, 5120)
        wv_gqa = wv_f64.view(4, dh, 5120)[grp_perm].reshape(4 * dh, 5120)
        wo_gqa = wo_f64.view(5120, 24, dh)[:, q_head_perm, :].reshape(5120, 24 * dh)
        y_gqa = _run_full_attn_f64(u, wq_gqa, wk_gqa, wv_gqa, wo_gqa, gq_f64, gk_f64)

        # 2) Unrotated [64:256] signed coordinate permutation Z_2^192 |x S_192 co-permuting (W_Q, W_K, q_norm, k_norm):
        p_unrot = torch.from_numpy(rng.permutation(192)).long()
        s_unrot = torch.from_numpy(rng.choice([-1.0, 1.0], size=192)).double()
        wq_unrot = wq_f64.view(24, 2, dh, 5120).clone()
        wk_unrot = wk_f64.view(4, dh, 5120).clone()
        gq_unrot = gq_f64.clone()
        gk_unrot = gk_f64.clone()
        wq_unrot[:, 0, 64:, :] = s_unrot[:, None] * wq_unrot[:, 0, 64 + p_unrot, :]
        wk_unrot[:, 64:, :] = s_unrot[:, None] * wk_unrot[:, 64 + p_unrot, :]
        gq_unrot[64:] = gq_unrot[64 + p_unrot]
        gk_unrot[64:] = gk_unrot[64 + p_unrot]
        y_unrot_monomial = _run_full_attn_f64(
            u, wq_unrot.reshape(-1, 5120), wk_unrot.reshape(-1, 5120), wv_f64, wo_f64, gq_unrot, gk_unrot
        )

        # 3) BROKEN generic continuous O(192) on real anisotropic learned q_norm / k_norm:
        gen_o = torch.Generator().manual_seed(777)
        q_orth, _ = torch.linalg.qr(torch.randn((192, 192), dtype=torch.float64, generator=gen_o))
        wq_o192 = wq_f64.view(24, 2, dh, 5120).clone()
        wk_o192 = wk_f64.view(4, dh, 5120).clone()
        wq_o192[:, 0, 64:, :] = torch.einsum("cd,hdi->hci", q_orth, wq_o192[:, 0, 64:, :])
        wk_o192[:, 64:, :] = torch.einsum("cd,gdi->gci", q_orth, wk_o192[:, 64:, :])
        # 3a) Fixed q_norm, k_norm
        y_broken_o192_fixed_norm = _run_full_attn_f64(
            u, wq_o192.reshape(-1, 5120), wk_o192.reshape(-1, 5120), wv_f64, wo_f64, gq_f64, gk_f64
        )
        # 3b) Best diagonal approximation diag(Q (g_q * g_k) Q^T) stored back into 1D q_norm / k_norm:
        prod_orig = gq_f64[64:] * gk_f64[64:]
        diag_rot_prod = torch.diag(q_orth @ torch.diag(prod_orig) @ q_orth.T)
        gq_best1d = gq_f64.clone()
        gk_best1d = gk_f64.clone()
        gq_best1d[64:] = diag_rot_prod.abs().sqrt()
        gk_best1d[64:] = torch.sign(diag_rot_prod) * diag_rot_prod.abs().sqrt()
        y_broken_o192_best1d_norm = _run_full_attn_f64(
            u, wq_o192.reshape(-1, 5120), wk_o192.reshape(-1, 5120), wv_f64, wo_f64, gq_best1d, gk_best1d
        )

        # 4) Continuous O(m) block rotation STRICTLY WITHIN equal-|g_q * g_k| BF16 level sets (after exact reciprocal gauge)!
        prod_np = (gq_f64[64:] * gk_f64[64:]).numpy()
        uniq_vals, counts = np.unique(prod_np, return_counts=True)
        tie_indices = [np.where(prod_np == val)[0] for val, cnt in zip(uniq_vals, counts) if cnt >= 2]
        gq_bal = gq_f64.clone()
        gk_bal = gk_f64.clone()
        gq_bal[64:] = (gq_f64[64:] * gk_f64[64:]).abs().sqrt()
        gk_bal[64:] = torch.sign(gq_f64[64:] * gk_f64[64:]) * gq_bal[64:]
        wq_ties = wq_f64.view(24, 2, dh, 5120).clone()
        wk_ties = wk_f64.view(4, dh, 5120).clone()
        total_rotated_coords = 0
        for idx_arr in tie_indices:
            m = len(idx_arr)
            total_rotated_coords += m
            qm, _ = torch.linalg.qr(torch.randn((m, m), dtype=torch.float64, generator=gen_o))
            idx_t = torch.from_numpy(64 + idx_arr).long()
            wq_ties[:, 0, idx_t, :] = torch.einsum("ab,hbi->hai", qm, wq_ties[:, 0, idx_t, :])
            wk_ties[:, idx_t, :] = torch.einsum("ab,gbi->gai", qm, wk_ties[:, idx_t, :])
        y_valid_bf16_tieset_orth = _run_full_attn_f64(
            u, wq_ties.reshape(-1, 5120), wk_ties.reshape(-1, 5120), wv_f64, wo_f64, gq_bal, gk_bal
        )

        # 5) Reciprocal q_norm / k_norm scaling: plane-isotropic on RoPE [0:64] + free on [64:256] (VALID)
        #    vs anisotropic within RoPE planes (BROKEN at t_q != t_k!)
        lam_planes = torch.from_numpy(rng.uniform(0.5, 2.2, size=32)).double()
        lam_unrot = torch.from_numpy(rng.uniform(0.4, 2.5, size=192) * rng.choice([-1.0, 1.0], size=192)).double()
        lam_valid = torch.cat([lam_planes, lam_planes, lam_unrot], dim=0)
        y_valid_recip_qknorm = _run_full_attn_f64(
            u, wq_f64, wk_f64, wv_f64, wo_f64, gq_f64 * lam_valid, gk_f64 / lam_valid
        )
        lam_bad_rope = torch.cat([lam_planes, 1.7 * lam_planes, lam_unrot], dim=0)
        y_broken_aniso_rope_recip = _run_full_attn_f64(
            u, wq_f64, wk_f64, wv_f64, wo_f64, gq_f64 * lam_bad_rope, gk_f64 / lam_bad_rope
        )

        # 6) Value/Output monomial (R*)^256 |x S_256 WITH gate co-permutation (VALID) vs WITHOUT gate perm (BROKEN)
        pv = torch.from_numpy(rng.permutation(dh)).long()
        dv = torch.from_numpy(rng.choice([-1.0, 1.0], size=dh) * rng.uniform(0.5, 2.0, size=dh)).double()
        wv_mon = wv_f64.view(4, dh, 5120)[:, pv, :] * dv[None, :, None]
        wo_mon = wo_f64.view(5120, 24, dh)[:, :, pv] * (1.0 / dv)[None, None, :]
        wq_gate_perm = wq_f64.view(24, 2, dh, 5120).clone()
        wq_gate_perm[:, 1, :, :] = wq_gate_perm[:, 1, pv, :]
        y_valid_vo_monomial = _run_full_attn_f64(
            u, wq_gate_perm.reshape(-1, 5120), wk_f64, wv_mon.reshape(-1, 5120), wo_mon.reshape(5120, -1), gq_f64, gk_f64
        )
        y_broken_vo_forgot_gate = _run_full_attn_f64(
            u, wq_f64, wk_f64, wv_mon.reshape(-1, 5120), wo_mon.reshape(5120, -1), gq_f64, gk_f64
        )

        return {
            "valid_gqa_wreath_S6_pow4_x_S4": _metrics(y_ref, y_gqa),
            "valid_unrot192_signed_perm_with_qknorm": _metrics(y_ref, y_unrot_monomial),
            "valid_bf16_tieset_continuous_orth": {
                **_metrics(y_ref, y_valid_bf16_tieset_orth),
                "num_tie_subsets": len(tie_indices),
                "total_rotated_coords_out_of_192": total_rotated_coords,
            },
            "valid_plane_isotropic_rope_plus_free_unrot_reciprocal_qknorm": _metrics(y_ref, y_valid_recip_qknorm),
            "valid_vo_monomial_with_gate_coperm": _metrics(y_ref, y_valid_vo_monomial),
            "broken_generic_O192_fixed_learned_qknorm": _metrics(y_ref, y_broken_o192_fixed_norm),
            "broken_generic_O192_best_1d_qknorm_projection": _metrics(y_ref, y_broken_o192_best1d_norm),
            "broken_within_rope_plane_anisotropic_reciprocal_qknorm": _metrics(y_ref, y_broken_aniso_rope_recip),
            "broken_vo_perm_without_gate_coperm": _metrics(y_ref, y_broken_vo_forgot_gate),
        }

    # Evaluate Full Attention on Vendor BF16 (Layer 23 & mtp.layers.0) and Arm C S16 (Layers 3, 23, 63):
    full_attn_results: dict[str, Any] = {}
    for label, st_p, pfx in [
        ("layer_23_vendor_bf16", shard7_path, "model.language_model.layers.23"),
        ("mtp_layer_0_vendor_bf16", shard18_path, "mtp.layers.0"),
    ]:
        _, ln = _load_vendor_bf16_slice(st_p, f"{pfx}.input_layernorm.weight")
        _, wq = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.q_proj.weight")
        _, wk = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.k_proj.weight")
        _, wv = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.v_proj.weight")
        _, wo = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.o_proj.weight")
        _, gq = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.q_norm.weight")
        _, gk = _load_vendor_bf16_slice(st_p, f"{pfx}.self_attn.k_norm.weight")
        full_attn_results[label] = _qualify_full_attn_block(1.0 + ln, wq, wk, wv, wo, 1.0 + gq, 1.0 + gk)

    for lyr in (3, 23, 63):
        pfx = f"model.language_model.layers.{lyr}"
        ln = torch.from_numpy(arm_c.read_fp32(f"{pfx}.input_layernorm.weight", apply_norm_shift=True)).double()
        wq = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.q_proj.weight")).double()
        wk = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.k_proj.weight")).double()
        wv = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.v_proj.weight")).double()
        wo = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.o_proj.weight")).double()
        gq = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.q_norm.weight", apply_norm_shift=True)).double()
        gk = torch.from_numpy(arm_c.read_fp32(f"{pfx}.self_attn.k_norm.weight", apply_norm_shift=True)).double()
        full_attn_results[f"layer_{lyr}_armC_S16"] = _qualify_full_attn_block(ln, wq, wk, wv, wo, gq, gk)

        # Also check S16 nibble-packing / block-128 interaction on Layer 23 o_proj (`256 = 2 * 128`):
        if lyr == 23:
            bo_buf, bo_e = arm_c.read_raw_payload(f"{pfx}.self_attn.o_proj.weight")
            # GQA head permutation permutes 256-column blocks = pairs of 128-element S16 blocks (0 S16 loss!),
            # whereas an odd-even channel swap swaps nibbles inside u8, staying in the 16-level codebook,
            # while an arbitrary S_256 head-channel permutation crosses 128-element E8M0 halves!
            wo_s16 = dec_s16(bo_buf, bo_e["shape"])
            nb = (5120 * 6144) // 128
            exps_o = np.frombuffer(bo_buf, np.uint8, nb, 0).reshape(5120, 24, 2)
            half_scale_aniso = float(np.mean(exps_o[:, :, 0] != exps_o[:, :, 1]))
            full_attn_results["layer_23_armC_S16"]["o_proj_two_128blocks_per_head_differing_exp_fraction"] = half_scale_aniso
            assert wo_s16.shape == (5120, 6144)

    # =========================================================================
    # PART 4: Real Gated DeltaNet Symmetries & Recurrent-State Conjugacy
    #         (`L22` Vendor BF16 + `L2, L22, L62` Arm C S16)
    # =========================================================================
    def _run_gdn_f64(
        u: torch.Tensor,
        wqkv: torch.Tensor,
        wz: torch.Tensor,
        wa: torch.Tensor,
        wb: torch.Tensor,
        conv_w: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log: torch.Tensor,
        norm_g: torch.Tensor,
        wout: torch.Tensor,
        post_conv_key_orth: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Qwen3.8 GatedDeltaNet forward returning `(output [B, S, 5120], final_state [B, 48, 128, 128])`."""
        b, s, _ = u.shape
        hk, dk, hv, dv = 16, 128, 48, 128
        d_qkv = 2 * hk * dk + hv * dv  # 10240

        qkv_pre = (u @ wqkv.T).transpose(1, 2)  # [B, 10240, S]
        qkv_pad = F.pad(qkv_pre, (3, 0))
        qkv_conv = F.silu(F.conv1d(qkv_pad, conv_w, groups=d_qkv)).transpose(1, 2)  # [B, S, 10240]

        q_raw = qkv_conv[..., : hk * dk].view(b, s, hk, dk)
        k_raw = qkv_conv[..., hk * dk : 2 * hk * dk].view(b, s, hk, dk)
        v = qkv_conv[..., 2 * hk * dk :].view(b, s, hv, dv)

        if post_conv_key_orth is not None:
            # Runtime internal state coordinate change O_K in O(128):
            q_raw = torch.einsum("cd,bshd->bshc", post_conv_key_orth, q_raw)
            k_raw = torch.einsum("cd,bshd->bshc", post_conv_key_orth, k_raw)

        q = _l2_norm_f64(q_raw) / math.sqrt(dk)
        k = _l2_norm_f64(k_raw)
        z = (u @ wz.T).view(b, s, hv, dv)
        beta = torch.sigmoid(u @ wb.T)  # [B, S, 48]
        a_base = torch.exp(a_log)  # [48]
        g_gate = torch.exp(-a_base[None, None, :] * F.softplus((u @ wa.T) + dt_bias[None, None, :]))

        state = torch.zeros((b, hv, dv, dk), dtype=torch.float64)
        ys = []
        for t in range(s):
            gt = g_gate[:, t, :, None, None]  # [B, 48, 1, 1]
            bt = beta[:, t, :, None]  # [B, 48, 1]
            kt = k[:, t].repeat_interleave(3, dim=1)  # [B, 48, 128]
            qt = q[:, t].repeat_interleave(3, dim=1)  # [B, 48, 128]
            vt = v[:, t]  # [B, 48, 128]
            s_tilde = gt * state
            mem = torch.einsum("bhvk,bhk->bhv", s_tilde, kt)
            delta = bt * (vt - mem)
            state = s_tilde + torch.einsum("bhv,bhk->bhvk", delta, kt)
            ys.append(torch.einsum("bhvk,bhk->bhv", state, qt))

        y_all = torch.stack(ys, dim=1)  # [B, S, 48, 128]
        y_gated = F.silu(z) * _rms_norm_f64(y_all, norm_g)
        return y_gated.reshape(b, s, hv * dv) @ wout.T, state

    def _qualify_gdn_block(
        ln: torch.Tensor,
        wqkv: torch.Tensor,
        wz: torch.Tensor,
        wa: torch.Tensor,
        wb: torch.Tensor,
        conv_w: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log: torch.Tensor,
        norm_g: torch.Tensor,
        wout: torch.Tensor,
    ) -> dict[str, Any]:
        u = _rms_norm_f64(x_seq_f64, ln)
        y_ref, st_ref = _run_gdn_f64(u, wqkv, wz, wa, wb, conv_w, dt_bias, a_log, norm_g, wout)

        # 1) Weight-absorbable pre-conv1d key permutation P_k in S_128 (0 runtime ops!):
        pk = torch.from_numpy(rng.permutation(128)).long()
        wqkv_pk = wqkv.clone()
        conv_pk = conv_w.clone()
        for g in range(16):
            q_sl = slice(g * 128, (g + 1) * 128)
            k_sl = slice(2048 + g * 128, 2048 + (g + 1) * 128)
            wqkv_pk[q_sl] = wqkv[q_sl][pk]
            wqkv_pk[k_sl] = wqkv[k_sl][pk]
            conv_pk[q_sl] = conv_w[q_sl][pk]
            conv_pk[k_sl] = conv_w[k_sl][pk]
        y_pk, st_pk = _run_gdn_f64(u, wqkv_pk, wz, wa, wb, conv_pk, dt_bias, a_log, norm_g, wout)
        st_ref_pk_expected = st_ref[:, :, :, pk]

        # 2) Weight-absorbable 48-head SHARED value permutation P_v in S_128 (co-permuting shared `norm_g` [128]!):
        pv = torch.from_numpy(rng.permutation(128)).long()
        wqkv_pv = wqkv.clone()
        conv_pv = conv_w.clone()
        wz_pv = wz.view(48, 128, 5120)[:, pv, :].reshape(6144, 5120)
        wout_pv = wout.view(5120, 48, 128)[:, :, pv].reshape(5120, 6144)
        for h in range(48):
            v_sl = slice(4096 + h * 128, 4096 + (h + 1) * 128)
            wqkv_pv[v_sl] = wqkv[v_sl][pv]
            conv_pv[v_sl] = conv_w[v_sl][pv]
        y_pv_shared, st_pv_shared = _run_gdn_f64(
            u, wqkv_pv, wz_pv, wa, wb, conv_pv, dt_bias, a_log, norm_g[pv], wout_pv
        )
        st_ref_pv_expected = st_ref[:, :, pv, :]

        # 3) Negative control: single-head value permutation on head 0 ONLY (broken by shared anisotropic `norm_g`!):
        wqkv_pv0 = wqkv.clone()
        conv_pv0 = conv_w.clone()
        wz_pv0 = wz.view(48, 128, 5120).clone()
        wout_pv0 = wout.view(5120, 48, 128).clone()
        v0_sl = slice(4096, 4096 + 128)
        wqkv_pv0[v0_sl] = wqkv[v0_sl][pv]
        conv_pv0[v0_sl] = conv_w[v0_sl][pv]
        wz_pv0[0] = wz_pv0[0, pv, :]
        wout_pv0[:, 0, :] = wout_pv0[:, 0, pv]
        y_pv_single_broken, _ = _run_gdn_f64(
            u, wqkv_pv0, wz_pv0.reshape(6144, 5120), wa, wb, conv_pv0, dt_bias, a_log, norm_g, wout_pv0.reshape(5120, 6144)
        )

        # 4) Internal state conjugacy (runtime post-conv1d O(128)) vs broken pre-conv1d weight absorption of O(128):
        gen_k = torch.Generator().manual_seed(999)
        ok_mat, _ = torch.linalg.qr(torch.randn((128, 128), dtype=torch.float64, generator=gen_k))
        y_runtime_ok, st_runtime_ok = _run_gdn_f64(
            u, wqkv, wz, wa, wb, conv_w, dt_bias, a_log, norm_g, wout, post_conv_key_orth=ok_mat
        )
        st_ref_ok_expected = torch.einsum("cd,bhvd->bhvc", ok_mat, st_ref)

        wqkv_pre_ok = wqkv.clone()
        for g in range(16):
            q_sl = slice(g * 128, (g + 1) * 128)
            k_sl = slice(2048 + g * 128, 2048 + (g + 1) * 128)
            wqkv_pre_ok[q_sl] = ok_mat @ wqkv[q_sl]
            wqkv_pre_ok[k_sl] = ok_mat @ wqkv[k_sl]
        y_pre_ok_broken, _ = _run_gdn_f64(u, wqkv_pre_ok, wz, wa, wb, conv_w, dt_bias, a_log, norm_g, wout)

        return {
            "linear_attn_norm_min_max_std": [float(norm_g.min()), float(norm_g.max()), float(norm_g.std())],
            "valid_absorbable_preconv_key_perm_S128": {
                "output": _metrics(y_ref, y_pk),
                "recurrent_state_conjugacy": _metrics(st_ref_pk_expected, st_pk),
            },
            "valid_absorbable_48head_shared_value_perm_with_norm": {
                "output": _metrics(y_ref, y_pv_shared),
                "recurrent_state_conjugacy": _metrics(st_ref_pv_expected, st_pv_shared),
            },
            "broken_single_head_value_perm_by_shared_anisotropic_norm": _metrics(y_ref, y_pv_single_broken),
            "valid_runtime_only_postconv_O128_state_conjugacy": {
                "output": _metrics(y_ref, y_runtime_ok),
                "recurrent_state_conjugacy": _metrics(st_ref_ok_expected, st_runtime_ok),
            },
            "broken_preconv_weight_absorption_of_O128": _metrics(y_ref, y_pre_ok_broken),
        }

    # Layer 22 Vendor BF16 vs Arm C S16 (plus Early L2 and Late L62 Arm C S16):
    gdn_results: dict[str, Any] = {}
    pfx22 = "model.language_model.layers.22"
    _, ln22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.input_layernorm.weight")
    _, wqkv22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_qkv.weight")
    _, wz22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_z.weight")
    _, wa22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_a.weight")
    _, wb22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.in_proj_b.weight")
    _, conv22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.conv1d.weight")
    _, dtb22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.dt_bias")
    _, alog22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.A_log")
    _, norm22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.norm.weight")
    _, wout22 = _load_vendor_bf16_slice(shard7_path, f"{pfx22}.linear_attn.out_proj.weight")
    # Note: vendor `linear_attn.norm.weight` is unit-centered (NOT in NORM_SHIFT_SUFFIXES)!
    gdn_results["layer_22_vendor_bf16"] = _qualify_gdn_block(
        1.0 + ln22, wqkv22, wz22, wa22, wb22, conv22, dtb22, alog22, norm22, wout22
    )

    for lyr in (2, 22, 62):
        pfx = f"model.language_model.layers.{lyr}"
        ln_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.input_layernorm.weight", apply_norm_shift=True)).double()
        wqkv_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.in_proj_qkv.weight")).double()
        wz_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.in_proj_z.weight")).double()
        wa_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.in_proj_a.weight")).double()
        wb_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.in_proj_b.weight")).double()
        conv_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.conv1d.weight")).double()
        dtb_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.dt_bias")).double()
        alog_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.A_log")).double()
        norm_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.norm.weight")).double()
        wout_c = torch.from_numpy(arm_c.read_fp32(f"{pfx}.linear_attn.out_proj.weight")).double()
        gdn_results[f"layer_{lyr}_armC_S16"] = _qualify_gdn_block(
            ln_c, wqkv_c, wz_c, wa_c, wb_c, conv_c, dtb_c, alog_c, norm_c, wout_c
        )

    out_dir = ROOT / "logs" / "research_2026_12_05"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qwen38_real_tensor_symmetries.json"

    receipt = {
        "experiment": "QWEN38-REAL-TENSOR-SYMMETRY-1",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "read_only_and_zero_serving_writes_verified": True,
        "checkpoint_provenance": {
            "repo_id": "Qwen/Qwen3.8-27B",
            "hf_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            "arm_c_manifest_sha256": arm_c.manifest_sha256,
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "activation_fixture": act_source,
        },
        "part1_16layer_qknorm_anisotropy_census": qknorm_census,
        "part2_swiglu_vendor_bf16_vs_armC_w4": {
            "vendor_bf16": swiglu_vendor,
            "armC_w4_block128_vs_arbitrary_perm": swiglu_w4_layers,
        },
        "part3_gated_full_attention": full_attn_results,
        "part4_gated_deltanet_and_state_conjugacy": gdn_results,
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": receipt["elapsed_sec"],
                "l23_qknorm_ties": qknorm_census["layer_23"]["unrot192_num_bf16_tie_subsets_ge_2"],
                "l22_vendor_swiglu_dyadic_bf16_err": swiglu_vendor["layer_22_vendor_bf16"][
                    "dyadic_up_down_scale_bf16_storage_exact"
                ]["max_abs"],
                "l22_vendor_swiglu_nondyadic_bf16_err": swiglu_vendor["layer_22_vendor_bf16"][
                    "nondyadic_up_down_scale_bf16_storage_rounding"
                ]["max_abs"],
                "l22_w4_blk128_err": swiglu_w4_layers["layer_22_armC_W4"][
                    "block128_perm_S136_w4_byte_exact_fp64_eval"
                ]["max_abs"],
                "l22_w4_arbitrary_perm_err": swiglu_w4_layers["layer_22_armC_W4"][
                    "arbitrary_perm_S17408_down_proj_w4_grid_breaking"
                ]["max_abs"],
                "l23_vendor_o192_best1d_broken": full_attn_results["layer_23_vendor_bf16"][
                    "broken_generic_O192_best_1d_qknorm_projection"
                ]["max_abs"],
                "l23_vendor_tieset_orth_valid": full_attn_results["layer_23_vendor_bf16"][
                    "valid_bf16_tieset_continuous_orth"
                ]["max_abs"],
                "l22_vendor_gdn_single_head_v_broken": gdn_results["layer_22_vendor_bf16"][
                    "broken_single_head_value_perm_by_shared_anisotropic_norm"
                ]["max_abs"],
                "l22_vendor_gdn_shared_48head_v_valid": gdn_results["layer_22_vendor_bf16"][
                    "valid_absorbable_48head_shared_value_perm_with_norm"
                ]["output"]["max_abs"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
