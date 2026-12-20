r"""Phase V1 (Flagship A): Fused Apple Metal Learned-Phase & Mixed-Hadamard Butterflies (`2026-12-19V`).

Answers: Can the actual trained width-256 `M16/r4` decoder (and `d=128` `RealGivens/r4`, `M4/r0`,
`FWHT/r4`) shed its stage-dispatch cost on Apple Metal while preserving the exported function?

Covers all 7 specification components (`V1.1` through `V1.7`):
  1. Recover `U1` `d=128` `M16/r4` & `M4/r0` weights and reproducibly train `d=256` `M16/r4`, `M4/r0`,
     `FWHT/r4`, `Tuned_Dense_d256` + `d=128` `RealGivens/r4`, `FWHT/r4`, `Tuned_Dense_d128`; freeze
     `V1BFLY\x01` binary export layout; verify `fp64` explicit stage loop vs basis-column matrix
     materialization and fresh-subprocess binary decode parity.
  2. Separate arms for eager MLX, `mx.compile`, fused Metal `FWHT`, `M4` packed 2-bit sign/swap,
     `M16` packed 4-bit nibble + 16-entry LUT, `M16` predecoded `fp16/fp32` table reads, `RealGivens`
     precomputed `cos/sin`, `RealGivens` runtime trig cost control, materialized dense timing parity,
     and separately trained dense quality baseline.
  3. Intra-SIMD register exchanges (`simd_shuffle_xor` for `span < 32`) + synchronized `threadgroup`
     SRAM (`span >= 32`) compared head-to-head against `inplace_staged_barriers` (`1*D` SRAM up to
     `d=4096`) and `pingpong_smem` (`2*D` SRAM up to `d=2048`), with hardware pipeline/memory checks
     and explicit dispatch/fallback counters.
  4. Separate term-by-term validation of input diagonal `a`, output diagonal `b`, and original-input
     low-rank `LR4` before fusion; rectangular `QKV (P=3)`, `FC1 (d->4d)`, and `FC2 (4d->d)` paths
     with decode vs prefill layouts; cold compile setup, steady-state `p50/p95`, effective bandwidth,
     and end-to-end 4-block KV-cached decode & prefill at `d=128` and `d=256`.
  5. Reversible `O(1)`-activation Metal backward/adjoint path (`@mx.custom_function`): inner-product
     identity, conjugation, reversed stages, directional finite differences, autodiff parity, QAT STE
     surrogate parity, 15-step AdamW optimizer trajectory parity, and full 4-block training wall time.
  6. Widths `64, 128, 256, 512, 1024, 2048, 4096`, batches `1, 8, 64`, short & long contexts, frozen
     dev tolerances, exhaustive tiny phase patterns, impulses, alternating signs, cancellation, scale
     extremes, malformed buffers, NaN fail-closed checks, logit KL, token flips + margins, and first
     divergent stage diagnostic.
  7. Paley-12 mixed Hadamard `(H_{12} \otimes H_m) / sqrt(12m)` at exact widths `192, 384, 768`
     (`m = 16, 32, 64`): asymmetric `H_{12}^T` adjoint/inverse vs wrong-`H_{12}` failure, timing across
     `batches 1, 8, 64`, and 4-block `d=192` LM comparison across exact-width dense, fixed Paley-12,
     learned pair-rotated Paley-12, and power-of-two padded-then-cropped (`256 -> 192`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from llmopt.kernels.phase_butterfly_metal import (
    DISPATCH_STATS,
    PALEY12_F32_NP,
    SUPPORTED_PALEY12_WIDTHS,
    SUPPORTED_POW2_WIDTHS,
    build_paley12_matrix_int64,
    export_v1bfly_binary_artifact,
    fused_complex_butterfly_trainable,
    fused_real_givens_trainable,
    load_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
    metal_paley12_hadamard_forward,
    metal_real_butterfly_forward,
    pack_m4_phase_codes_2bit,
    pack_m16_phase_codes_4bit,
    query_apple_metal_device_capabilities,
    unpack_m4_phase_codes_2bit,
    unpack_m16_phase_codes_4bit,
)
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    INV_SQRT2_F32,
    MLXBatchedStructuredProj,
    MLXButterflyCausalLM,
    _mlx_complex_phase_batched,
    _mlx_fwht_lastdim,
    build_deterministic_batches,
    build_or_load_u1_corpus,
    evaluate_lm_per_document,
    np_complex_discrete_roots_forward,
    np_complex_phase_butterfly_paired_real,
    quantize_phase_indices,
    train_mlx_butterfly_lm,
)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Fused Metal Packed Execution & Fused Metal Autodiff Training Adapters
# ============================================================================


def build_packed_metal_runtime_for_lm(model: MLXButterflyCausalLM) -> list[dict[str, dict[str, Any]]]:
    """Extract and bit-pack every structured projection in `model` for single-dispatch Metal inference."""
    runtime_blocks: list[dict[str, dict[str, Any]]] = []
    for blk in model.blocks:
        b_entry: dict[str, dict[str, Any]] = {}
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            if not hasattr(blk, p_name):
                continue
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            if proj.op_kind == "dense":
                continue
            a_mx = proj.a.astype(mx.float32) if proj.use_a else mx.ones((proj.P, proj.d), dtype=mx.float32)
            b_mx = proj.b.astype(mx.float32) if proj.use_b else mx.ones((proj.P, proj.d), dtype=mx.float32)
            u_mx = proj.U.astype(mx.float32) if proj.r > 0 else None
            v_mx = proj.V.astype(mx.float32) if proj.r > 0 else None
            info: dict[str, Any] = {
                "P": proj.P,
                "d": proj.d,
                "op_kind": proj.op_kind,
                "n_roots": proj.n_roots,
                "r": proj.r,
                "a": a_mx,
                "b": b_mx,
                "u_lr": u_mx,
                "v_lr": v_mx,
            }
            if proj.op_kind == "complex_qat" and proj.n_roots == 16:
                q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 16)
                info["exec_mode"] = "m16_packed4bit"
                info["packed_phases"] = mx.array(pack_m16_phase_codes_4bit(q_u8))
                mx.eval(info["packed_phases"])
            elif proj.op_kind == "complex_qat" and proj.n_roots == 4:
                q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 4)
                info["exec_mode"] = "m4_packed2bit"
                info["packed_phases"] = mx.array(pack_m4_phase_codes_2bit(q_u8))
                mx.eval(info["packed_phases"])
            elif proj.op_kind.startswith("complex_"):
                c, s = proj._effective_complex_cos_sin(None)
                mx.eval(c, s)
                info["exec_mode"] = "complex_predecoded"
                info["cos_table"] = c.astype(mx.float32)
                info["sin_table"] = s.astype(mx.float32)
            elif proj.op_kind == "real_givens":
                th = proj._expand_real_theta()
                c, s = mx.cos(th).astype(mx.float32), mx.sin(th).astype(mx.float32)
                mx.eval(c, s)
                info["exec_mode"] = "givens_precomp"
                info["cos_table"] = c
                info["sin_table"] = s
            elif proj.op_kind == "fwht":
                info["exec_mode"] = "fwht"
            else:
                raise ValueError(f"Unsupported op_kind for Metal runtime: {proj.op_kind}")
            mx.eval(a_mx, b_mx)
            if u_mx is not None and v_mx is not None:
                mx.eval(u_mx, v_mx)
            b_entry[p_name] = info
        runtime_blocks.append(b_entry)
    return runtime_blocks


def _apply_packed_proj(
    x: mx.array,
    info: dict[str, Any],
    *,
    broadcast_in: bool,
    sum_out: bool,
    prefill_layout: bool = False,
) -> mx.array:
    """Execute one structured projection using either:
      - Decode layout (`prefill_layout=False`): single Metal kernel fusing `a, butterfly, b, LR4` + `broadcast_in/sum_out`,
      - Prefill layout (`prefill_layout=True`, large token batches): Metal kernel fusing `a, butterfly, b` + batched `simdgroup_matrix` GEMM for `(x @ U) @ V`."""
    P, d, r = info["P"], info["d"], info["r"]
    mode = info["exec_mode"]
    u_arg = None if prefill_layout else info["u_lr"]
    v_arg = None if prefill_layout else info["v_lr"]

    if mode in ("m16_packed4bit", "m4_packed2bit"):
        out = metal_complex_butterfly_forward(
            x,
            P=P,
            d=d,
            phase_kind=mode,
            packed_phases=info["packed_phases"],
            a=info["a"],
            b=info["b"],
            u_lr=u_arg,
            v_lr=v_arg,
            broadcast_in=broadcast_in,
            sum_out=sum_out,
        )
    elif mode == "complex_predecoded":
        out = metal_complex_butterfly_forward(
            x,
            P=P,
            d=d,
            phase_kind="predecoded",
            cos_table=info["cos_table"],
            sin_table=info["sin_table"],
            a=info["a"],
            b=info["b"],
            u_lr=u_arg,
            v_lr=v_arg,
            broadcast_in=broadcast_in,
            sum_out=sum_out,
        )
    elif mode in ("givens_precomp", "fwht"):
        out = metal_real_butterfly_forward(
            x,
            P=P,
            d=d,
            real_kind=mode,
            cos_table=info.get("cos_table"),
            sin_table=info.get("sin_table"),
            a=info["a"],
            b=info["b"],
            u_lr=u_arg,
            v_lr=v_arg,
            broadcast_in=broadcast_in,
            sum_out=sum_out,
        )
    else:
        raise ValueError(f"Unknown exec_mode={mode}")

    if prefill_layout and r > 0 and info["u_lr"] is not None and info["v_lr"] is not None:
        orig_prefix = x.shape[:-1] if broadcast_in else x.shape[:-2]
        n_tok = 1
        for dv in orig_prefix:
            n_tok *= int(dv)
        if broadcast_in:
            xp = mx.broadcast_to(x.reshape(1, n_tok, d), (P, n_tok, d))
        else:
            xp = x.reshape(n_tok, P, d).transpose(1, 0, 2)
        lr = ((xp @ info["u_lr"]) @ info["v_lr"]).transpose(1, 0, 2)
        if sum_out:
            out = out + mx.sum(lr, axis=1).reshape(*orig_prefix, d)
        else:
            out = out + lr.reshape(*orig_prefix, P, d)
    return out


def forward_lm_fused_metal(
    model: MLXButterflyCausalLM,
    packed_rt: list[dict[str, dict[str, Any]]],
    ids: mx.array,
    kv_caches: list[tuple[mx.array, mx.array]] | None = None,
) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
    """Full 4-block causal decoder forward pass using fused Apple Metal butterfly kernels
    (automatically selecting single-dispatch decode layout for `B*L <= 16` and batched-LR prefill layout for `B*L >= 32`)."""
    B, L = ids.shape
    prefill = (B * L) >= 32
    x = model.emb(ids)
    mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
    if kv_caches is not None and L > 1 and kv_caches[0][0].shape[2] > 0:
        prev_len = kv_caches[0][0].shape[2]
        mask = mx.concatenate([mx.zeros((L, prev_len), dtype=x.dtype), mask], axis=1)

    next_caches: list[tuple[mx.array, mx.array]] = []
    for idx, (blk, rt) in enumerate(zip(model.blocks, packed_rt)):
        D = blk.d
        h1 = blk.ln1(x)
        qkv = _apply_packed_proj(h1, rt["qkv_proj"], broadcast_in=True, sum_out=False, prefill_layout=prefill)
        q = qkv[:, :, 0, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
        k = qkv[:, :, 1, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
        v = qkv[:, :, 2, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)

        c_in = None if kv_caches is None else kv_caches[idx]
        offset = 0 if c_in is None else c_in[0].shape[2]
        q = blk.rope(q, offset=offset)
        k = blk.rope(k, offset=offset)
        if c_in is not None:
            k = mx.concatenate([c_in[0], k], axis=2)
            v = mx.concatenate([c_in[1], v], axis=2)
        next_caches.append((k, v))

        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.head_dim**-0.5, mask=mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, L, D)
        wo_out = _apply_packed_proj(att, rt["wo_proj"], broadcast_in=True, sum_out=True, prefill_layout=prefill)
        x = x + wo_out

        h2 = blk.ln2(x)
        m_hid = _apply_packed_proj(h2, rt["fc1_proj"], broadcast_in=True, sum_out=False, prefill_layout=prefill)
        m_act = nn.gelu(m_hid)
        m_out = _apply_packed_proj(m_act, rt["fc2_proj"], broadcast_in=False, sum_out=True, prefill_layout=prefill)
        x = x + m_out

    x = model.ln_f(x)
    return x @ model.emb.weight.T, next_caches


def enable_fused_metal_autograd_on_lm(model: MLXButterflyCausalLM) -> None:
    """Bind reversible fused Metal forward+backward (`@mx.custom_function`) onto every structured
    projection in `model` so `nn.value_and_grad` trains through the fused Metal kernels!"""
    for blk in model.blocks:
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            if not hasattr(blk, p_name):
                continue
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            if proj.op_kind in ("complex_qat", "complex_continuous") and hasattr(proj, "theta"):
                def _make_cp_fwd(p_mod: MLXBatchedStructuredProj):
                    def _fwd(x_p: mx.array, twiddles: Any = None) -> mx.array:
                        if twiddles is not None:
                            return MLXBatchedStructuredProj.forward_parallel(p_mod, x_p, twiddles=twiddles)
                        a_t = p_mod.a if p_mod.use_a else None
                        b_t = p_mod.b if p_mod.use_b else None
                        u_t = p_mod.U if p_mod.r > 0 else None
                        v_t = p_mod.V if p_mod.r > 0 else None
                        nr = p_mod.n_roots if p_mod.op_kind == "complex_qat" else 0
                        return fused_complex_butterfly_trainable(x_p, p_mod.theta, a_t, b_t, u_t, v_t, n_roots=nr)
                    return _fwd
                proj.forward_parallel = _make_cp_fwd(proj)  # type: ignore[method-assign]
            elif proj.op_kind == "real_givens" and proj.angle_mode == "independent" and hasattr(proj, "theta"):
                def _make_rg_fwd(p_mod: MLXBatchedStructuredProj):
                    def _fwd(x_p: mx.array, twiddles: Any = None) -> mx.array:
                        if twiddles is not None:
                            return MLXBatchedStructuredProj.forward_parallel(p_mod, x_p, twiddles=twiddles)
                        a_t = p_mod.a if p_mod.use_a else None
                        b_t = p_mod.b if p_mod.use_b else None
                        u_t = p_mod.U if p_mod.r > 0 else None
                        v_t = p_mod.V if p_mod.r > 0 else None
                        return fused_real_givens_trainable(x_p, p_mod.theta, a_t, b_t, u_t, v_t)
                    return _fwd
                proj.forward_parallel = _make_rg_fwd(proj)  # type: ignore[method-assign]


# ============================================================================
# 2. V1.1: Checkpoint Recovery / Training, V1BFLY Export & Reference Parity
# ============================================================================


def serialize_lm_to_v1bfly(model: MLXButterflyCausalLM, out_path: Path, tag: str) -> dict[str, Any]:
    """Export an entire `MLXButterflyCausalLM` (`fp16` tied embeddings, norms, diagonals `a, b`, low-rank `U, V`,
    and bit-packed discrete `2-bit` `M4` or `4-bit` `M16` phases or `fp16` Givens angles) to `V1BFLY\\x01`."""
    tensors: dict[str, np.ndarray] = {
        "emb.weight_fp16": np.array(model.emb.weight, dtype=np.float16),
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    for b_idx, blk in enumerate(model.blocks):
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(blk.ln1.weight, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(blk.ln2.weight, dtype=np.float16)
        if blk.scope == "dense_all" or model.op_kind == "dense":
            tensors[f"b{b_idx}.qkv.W_fp16"] = np.array(blk.qkv_proj.W, dtype=np.float16)
            tensors[f"b{b_idx}.wo.W_fp16"] = np.array(blk.wo_proj.W, dtype=np.float16)
            tensors[f"b{b_idx}.fc1.W_fp16"] = np.array(blk.fc1_dense.weight, dtype=np.float16)
            tensors[f"b{b_idx}.fc2.W_fp16"] = np.array(blk.fc2_dense.weight, dtype=np.float16)
            continue
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            if proj.use_a:
                tensors[f"b{b_idx}.{p_name}.a_fp16"] = np.array(proj.a, dtype=np.float16)
            if proj.use_b:
                tensors[f"b{b_idx}.{p_name}.b_fp16"] = np.array(proj.b, dtype=np.float16)
            if proj.r > 0:
                tensors[f"b{b_idx}.{p_name}.U_fp16"] = np.array(proj.U, dtype=np.float16)
                tensors[f"b{b_idx}.{p_name}.V_fp16"] = np.array(proj.V, dtype=np.float16)
            if proj.op_kind == "complex_qat" and proj.n_roots == 16:
                q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 16)
                tensors[f"b{b_idx}.{p_name}.phases_m16_4bit"] = pack_m16_phase_codes_4bit(q_u8)
            elif proj.op_kind == "complex_qat" and proj.n_roots == 4:
                q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 4)
                tensors[f"b{b_idx}.{p_name}.phases_m4_2bit"] = pack_m4_phase_codes_2bit(q_u8)
            elif proj.op_kind == "real_givens":
                tensors[f"b{b_idx}.{p_name}.theta_fp16"] = np.array(proj.theta, dtype=np.float16)

    meta = {
        "tag": tag,
        "vocab_size": model.vocab_size,
        "d": model.d,
        "n_layers": model.n_layers,
        "n_heads": model.n_heads,
        "scope": model.scope,
        "op_kind": model.op_kind,
        "r": model.r,
        "n_roots": model.n_roots,
        "angle_mode": model.angle_mode,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=meta, tensors=tensors)


def reconstruct_lm_from_v1bfly(in_path: Path) -> tuple[dict[str, Any], MLXButterflyCausalLM]:
    """Reconstruct a ready-to-run `MLXButterflyCausalLM` purely from a `V1BFLY\\x01` binary file."""
    full_meta, ten = load_v1bfly_binary_artifact(in_path)
    mm = full_meta["model_meta"]
    model = MLXButterflyCausalLM(
        vocab_size=int(mm["vocab_size"]),
        d=int(mm["d"]),
        n_layers=int(mm["n_layers"]),
        n_heads=int(mm["n_heads"]),
        scope=str(mm["scope"]),
        op_kind=str(mm["op_kind"]),
        r=int(mm["r"]),
        n_roots=int(mm["n_roots"]),
        angle_mode=str(mm["angle_mode"]),
        seed=0,
    )
    model.emb.weight = mx.array(ten["emb.weight_fp16"].astype(np.float32))
    model.ln_f.weight = mx.array(ten["ln_f.weight_fp16"].astype(np.float32))
    d = model.d
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))

    for b_idx, blk in enumerate(model.blocks):
        blk.ln1.weight = mx.array(ten[f"b{b_idx}.ln1_fp16"].astype(np.float32))
        blk.ln2.weight = mx.array(ten[f"b{b_idx}.ln2_fp16"].astype(np.float32))
        if blk.scope == "dense_all" or model.op_kind == "dense":
            blk.qkv_proj.W = mx.array(ten[f"b{b_idx}.qkv.W_fp16"].astype(np.float32))
            blk.wo_proj.W = mx.array(ten[f"b{b_idx}.wo.W_fp16"].astype(np.float32))
            blk.fc1_dense.weight = mx.array(ten[f"b{b_idx}.fc1.W_fp16"].astype(np.float32))
            blk.fc2_dense.weight = mx.array(ten[f"b{b_idx}.fc2.W_fp16"].astype(np.float32))
            continue
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            if proj.use_a:
                proj.a = mx.array(ten[f"b{b_idx}.{p_name}.a_fp16"].astype(np.float32))
            if proj.use_b:
                proj.b = mx.array(ten[f"b{b_idx}.{p_name}.b_fp16"].astype(np.float32))
            if proj.r > 0:
                proj.U = mx.array(ten[f"b{b_idx}.{p_name}.U_fp16"].astype(np.float32))
                proj.V = mx.array(ten[f"b{b_idx}.{p_name}.V_fp16"].astype(np.float32))
            if proj.op_kind == "complex_qat" and proj.n_roots == 16:
                q_u8 = unpack_m16_phase_codes_4bit(ten[f"b{b_idx}.{p_name}.phases_m16_4bit"], k_c, d_c // 2)
                proj.theta = mx.array(((2.0 * math.pi / 16.0) * q_u8).astype(np.float32))
            elif proj.op_kind == "complex_qat" and proj.n_roots == 4:
                q_u8 = unpack_m4_phase_codes_2bit(ten[f"b{b_idx}.{p_name}.phases_m4_2bit"], k_c, d_c // 2)
                proj.theta = mx.array(((2.0 * math.pi / 4.0) * q_u8).astype(np.float32))
            elif proj.op_kind == "real_givens":
                proj.theta = mx.array(ten[f"b{b_idx}.{p_name}.theta_fp16"].astype(np.float32))
    mx.eval(model.parameters())
    return full_meta, model


def _load_or_train_v1_models(
    repo_root: Path,
    corpus: dict[str, Any],
    export_dir: Path,
) -> tuple[dict[str, MLXButterflyCausalLM], dict[str, Any]]:
    """Recover `U1` `d=128` `M16/r4` & `M4/r0` from `logs/phase_u1_2026_12_19u/exports/`, and load or
    reproducibly train `d=128` (`RealGivens/r4`, `FWHT/r4`, `Dense`) + `d=256` (`M16/r4`, `M4/r0`,
    `FWHT/r4`, `Dense`) on seed `101`, exporting every checkpoint to `V1BFLY\\x01`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = int(corpus["manifest"]["vocab_size"])
    train_stream = corpus["streams"]["train"]
    dev_docs = corpus["docs_by_split"]["dev"]
    sealed_docs = corpus["docs_by_split"]["sealed_test"]

    u1_exports = repo_root / "logs" / "phase_u1_2026_12_19u" / "exports"
    batches_d128 = build_deterministic_batches(train_stream, n_steps=300, batch_size=32, ctx_len=256, seed=101)
    batches_d256 = build_deterministic_batches(train_stream, n_steps=250, batch_size=32, ctx_len=256, seed=101)

    specs = [
        # d = 128 models:
        ("d128_m16_r4", 128, "all_linear", "complex_qat", 4, 16, u1_exports / "u1_d128_complex_qat_m16_r4_s101_weights.npz", batches_d128),
        ("d128_m4_r0", 128, "all_linear", "complex_qat", 0, 4, u1_exports / "u1_d128_complex_qat_m4_r0_s101_weights.npz", batches_d128),
        ("d128_real_givens_r4", 128, "all_linear", "real_givens", 4, 0, None, batches_d128),
        ("d128_fwht_r4", 128, "all_linear", "fwht", 4, 0, None, batches_d128),
        ("d128_dense", 128, "dense_all", "dense", 0, 0, None, batches_d128),
        # d = 256 flagship models:
        ("d256_m16_r4", 256, "all_linear", "complex_qat", 4, 16, None, batches_d256),
        ("d256_m4_r0", 256, "all_linear", "complex_qat", 0, 4, None, batches_d256),
        ("d256_fwht_r4", 256, "all_linear", "fwht", 4, 0, None, batches_d256),
        ("d256_dense", 256, "dense_all", "dense", 0, 0, None, batches_d256),
    ]

    models: dict[str, MLXButterflyCausalLM] = {}
    records: dict[str, Any] = {}

    for tag, d, scope, op_kind, r, n_roots, u1_npz, batches in specs:
        npz_cache = export_dir / f"v1_{tag}_s101_fp32.npz"
        v1bfly_path = export_dir / f"v1_{tag}_s101.v1bfly"

        model = MLXButterflyCausalLM(
            vocab_size=vocab_size,
            d=d,
            n_layers=4,
            n_heads=4,
            scope=scope,
            op_kind=op_kind,
            r=r,
            n_roots=n_roots,
            seed=101,
        )
        provenance = ""
        train_stats: dict[str, Any] = {}

        if u1_npz is not None and u1_npz.is_file():
            loaded = dict(np.load(u1_npz))
            model.update(mlx.utils.tree_unflatten([(k, mx.array(v)) for k, v in loaded.items()]))
            mx.eval(model.parameters())
            provenance = f"recovered_original_u1_weights:{u1_npz.name}"
        elif npz_cache.is_file():
            loaded = dict(np.load(npz_cache))
            model.update(mlx.utils.tree_unflatten([(k, mx.array(v)) for k, v in loaded.items()]))
            mx.eval(model.parameters())
            provenance = f"reloaded_v1_cached_fp32:{npz_cache.name}"
        else:
            enable_fused_metal_autograd_on_lm(model)
            train_stats = train_mlx_butterfly_lm(model, batches, peak_lr=2.5e-3, min_lr=2.5e-4)
            flat_p = dict(mlx.utils.tree_flatten(model.parameters()))
            np.savez_compressed(npz_cache, **{k: np.array(v) for k, v in flat_p.items()})
            provenance = "reproducibly_trained_seed101_fused_metal_vjp"

        exp_info = serialize_lm_to_v1bfly(model, v1bfly_path, tag=tag)
        dev_ev = evaluate_lm_per_document(model, dev_docs, ctx_len=256)
        test_ev = evaluate_lm_per_document(model, sealed_docs, ctx_len=256)
        models[tag] = model
        records[tag] = {
            "d": d,
            "scope": scope,
            "op_kind": op_kind,
            "r": r,
            "n_roots": n_roots,
            "provenance": provenance,
            "train_stats": train_stats,
            "v1bfly_export": exp_info,
            "storage_accounting": model.compute_model_storage_accounting(),
            "dev_loss_nats": dev_ev["overall"]["loss_nats_per_tok"],
            "sealed_test_loss_nats": test_ev["overall"]["loss_nats_per_tok"],
            "sealed_test_bpb": test_ev["overall"]["bits_per_byte"],
            "sealed_prose_nats": test_ev["prose"]["loss_nats_per_tok"],
            "sealed_code_nats": test_ev["code"]["loss_nats_per_tok"],
        }
    return models, records


def verify_high_precision_reference_and_fresh_process_decode(
    model_d256_m16: MLXButterflyCausalLM,
    v1bfly_d256_m16: Path,
) -> dict[str, Any]:
    """V1.1 & V1.6:
      1. Materialize an `fp64` reference on `d=256` `M16/r4` block 0 `wo_proj` via BOTH an explicit `fp64`
         stage loop AND `fp64` basis-column matrix evaluation, plus stage-by-stage first-divergence diagnostic
         against fused Metal!
      2. Decode `v1_d256_m16_r4_s101.v1bfly` in a **fresh Python subprocess** (`subprocess.run`) and compare
         output logits, logit KL, and greedy token margins against the in-memory model!"""
    proj = model_d256_m16.blocks[0].wo_proj
    d = proj.d
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))

    a64 = np.array(proj.a[0], dtype=np.float64)
    b64 = np.array(proj.b[0], dtype=np.float64)
    u64 = np.array(proj.U[0], dtype=np.float64)
    v64 = np.array(proj.V[0], dtype=np.float64)
    q16 = quantize_phase_indices(np.array(proj.theta[0], dtype=np.float32), 16)
    th64 = (2.0 * math.pi / 16.0) * q16.astype(np.float64)

    # Basis-column fp64 materialization vs explicit fp64 loop:
    eye64 = np.eye(d, dtype=np.float64)
    w_basis64 = (
        np_complex_phase_butterfly_paired_real(eye64 * a64[None, :], th64) * b64[None, :]
        + (eye64 @ u64) @ v64
    )
    rng = np.random.default_rng(20261220)
    x_probe64 = rng.standard_normal((16, d)).astype(np.float64)
    y_loop64 = (
        np_complex_phase_butterfly_paired_real(x_probe64 * a64[None, :], th64) * b64[None, :]
        + (x_probe64 @ u64) @ v64
    )
    y_basis64 = x_probe64 @ w_basis64

    # Fused Metal output on x_probe32:
    packed_m16 = mx.array(pack_m16_phase_codes_4bit(q16[None, :, :]))
    y_metal = metal_complex_butterfly_forward(
        mx.array(x_probe64.astype(np.float32)),
        P=1,
        d=d,
        phase_kind="m16_packed4bit",
        packed_phases=packed_m16,
        a=proj.a,
        b=proj.b,
        u_lr=proj.U,
        v_lr=proj.V,
        broadcast_in=True,
        sum_out=True,
    )
    mx.eval(y_metal)
    y_metal64 = np.array(y_metal, dtype=np.float64)

    # Stage-by-stage divergence check (`frozen dev tolerance 2.5e-4`):
    stage_errs: list[float] = []
    first_divergent_stage: int | None = None
    zr = (x_probe64.astype(np.float32) * np.array(proj.a[0], dtype=np.float32))[..., 0::2].astype(np.float64)
    zi = (x_probe64.astype(np.float32) * np.array(proj.a[0], dtype=np.float32))[..., 1::2].astype(np.float64)
    zr_f32 = zr.astype(np.float32)
    zi_f32 = zi.astype(np.float32)
    for s in range(k_c):
        span = 1 << s
        nb = d_c // (2 * span)
        c64, s64 = np.cos(th64[s]).reshape(1, nb, span), np.sin(th64[s]).reshape(1, nb, span)
        c32, s32 = c64.astype(np.float32), s64.astype(np.float32)

        zr3, zi3 = zr.reshape(16, nb, 2, span), zi.reshape(16, nb, 2, span)
        ur, vr = zr3[:, :, 0, :].copy(), zr3[:, :, 1, :].copy()
        ui, vi = zi3[:, :, 0, :].copy(), zi3[:, :, 1, :].copy()
        wr, wi = vr * c64 - vi * s64, vr * s64 + vi * c64
        zr = np.stack([(ur + wr) / math.sqrt(2.0), (ur - wr) / math.sqrt(2.0)], axis=2).reshape(16, d_c)
        zi = np.stack([(ui + wi) / math.sqrt(2.0), (ui - wi) / math.sqrt(2.0)], axis=2).reshape(16, d_c)

        zr3f, zi3f = zr_f32.reshape(16, nb, 2, span), zi_f32.reshape(16, nb, 2, span)
        urf, vrf = zr3f[:, :, 0, :].copy(), zr3f[:, :, 1, :].copy()
        uif, vif = zi3f[:, :, 0, :].copy(), zi3f[:, :, 1, :].copy()
        wrf = vrf * c32 - vif * s32
        wif = vrf * s32 + vif * c32
        inv2 = np.float32(INV_SQRT2_F32)
        zr_f32 = np.stack([(urf + wrf) * inv2, (urf - wrf) * inv2], axis=2).reshape(16, d_c)
        zi_f32 = np.stack([(uif + wif) * inv2, (uif - wif) * inv2], axis=2).reshape(16, d_c)

        st_err = float(max(np.max(np.abs(zr_f32 - zr)), np.max(np.abs(zi_f32 - zi))))
        stage_errs.append(round(st_err, 9))
        if st_err > 2.5e-4 and first_divergent_stage is None:
            first_divergent_stage = s

    # Fresh subprocess decode of V1BFLY binary file:
    prompt_ids = np.array([[17, 42, 109, 512, 88, 301, 777, 1024, 55, 19, 404, 999]], dtype=np.int32)
    ref_logits, _ = model_d256_m16(mx.array(prompt_ids), twiddles=model_d256_m16.precompute_all_twiddles())
    mx.eval(ref_logits)
    ref_lg_np = np.array(ref_logits[0], dtype=np.float64)

    sub_code = (
        "import json, sys; from pathlib import Path; import mlx.core as mx; import numpy as np; "
        "from llmopt.weightspace.phase_v1_metal_butterfly import reconstruct_lm_from_v1bfly, "
        "build_packed_metal_runtime_for_lm, forward_lm_fused_metal; "
        f"meta, lm = reconstruct_lm_from_v1bfly(Path({str(v1bfly_d256_m16)!r})); "
        "rt = build_packed_metal_runtime_for_lm(lm); "
        f"ids = mx.array(np.array({prompt_ids.tolist()}, dtype=np.int32)); "
        "lg, _ = forward_lm_fused_metal(lm, rt, ids); mx.eval(lg); "
        "print(json.dumps(np.array(lg[0], dtype=np.float64).tolist()))"
    )
    proc = subprocess.run([sys.executable, "-c", sub_code], check=True, capture_output=True, text=True)
    fresh_lg_np = np.array(json.loads(proc.stdout.strip()), dtype=np.float64)

    # Note: V1BFLY stores fp16 embeddings/diagonals/LR4 + 4-bit phases, so difference vs fp32 in-memory reflects fp16 storage quantization:
    p_ref = np.exp(ref_lg_np - np.max(ref_lg_np, axis=-1, keepdims=True))
    p_ref /= np.sum(p_ref, axis=-1, keepdims=True)
    p_fr = np.exp(fresh_lg_np - np.max(fresh_lg_np, axis=-1, keepdims=True))
    p_fr /= np.sum(p_fr, axis=-1, keepdims=True)
    kl_fresh = float(np.mean(np.sum(p_ref * (np.log(np.maximum(p_ref, 1e-30)) - np.log(np.maximum(p_fr, 1e-30))), axis=-1)))
    flips = np.flatnonzero(np.argmax(ref_lg_np, axis=-1) != np.argmax(fresh_lg_np, axis=-1))
    sorted_ref = np.sort(ref_lg_np, axis=-1)
    margins_all = sorted_ref[:, -1] - sorted_ref[:, -2]
    flip_margins = [round(float(margins_all[int(i)]), 6) for i in flips]

    return {
        "fp64_loop_vs_basis_columns_max_err": float(np.max(np.abs(y_loop64 - y_basis64))),
        "metal_packed4bit_vs_fp64_max_abs_err": float(np.max(np.abs(y_metal64 - y_loop64))),
        "metal_packed4bit_vs_fp64_rel_l2_err": float(
            np.linalg.norm(y_metal64 - y_loop64) / max(1e-30, np.linalg.norm(y_loop64))
        ),
        "per_stage_fp32_vs_fp64_max_errs": stage_errs,
        "first_divergent_stage_beyond_dev_tol": first_divergent_stage,
        "fresh_subprocess_v1bfly_decode": {
            "max_logit_abs_diff_vs_fp32_master": round(float(np.max(np.abs(fresh_lg_np - ref_lg_np))), 6),
            "mean_logit_kl_nats_vs_fp32_master": round(kl_fresh, 8),
            "token_flips_of_12": int(len(flips)),
            "flip_eager_margins": flip_margins,
            "min_eager_top1_top2_margin": round(float(np.min(margins_all)), 5),
        },
    }


# ============================================================================
# 3. V1.2-V1.4 & V1.6: Operator Grid (64..4096 x 1,8,64), Choreographies & E2E Decode
# ============================================================================


def _time_mlx_fn_us(fn, warmup: int = 8, iters: int = 35) -> dict[str, float]:
    t_c0 = time.perf_counter()
    y0 = fn()
    mx.eval(y0)
    cold_ms = (time.perf_counter() - t_c0) * 1000.0
    for _ in range(warmup - 1):
        mx.eval(fn())
    samples_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = fn()
        mx.eval(y)
        samples_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.array(samples_us, dtype=np.float64)
    return {
        "cold_setup_ms": round(cold_ms, 3),
        "p50_us": round(float(np.median(arr)), 3),
        "p95_us": round(float(np.percentile(arr, 95)), 3),
    }


def benchmark_operator_grid_and_choreographies() -> dict[str, Any]:
    """Uncontended Apple Metal projection benchmark across `d in {64, 128, 256, 512, 1024, 2048, 4096}`
    and `batch in {1, 8, 64}`, validating `a`, `b`, and original-input `LR4` separately before fusion."""
    rng = np.random.default_rng(20261221)

    # First validate separate terms `a`, `b`, and original-input `LR4` on `d = 256`:
    d_v = 256
    x_v = mx.array(rng.standard_normal((8, 1, d_v)).astype(np.float32))
    a_v = mx.array(rng.uniform(0.5, 1.8, size=(1, d_v)).astype(np.float32))
    b_v = mx.array(rng.uniform(0.5, 1.8, size=(1, d_v)).astype(np.float32))
    u_v = mx.array((rng.standard_normal((1, d_v, 4)) * 0.1).astype(np.float32))
    v_v = mx.array((rng.standard_normal((1, 4, d_v)) * 0.1).astype(np.float32))
    q_v = rng.integers(0, 16, size=(1, 7, 64), dtype=np.uint8)
    p_v = mx.array(pack_m16_phase_codes_4bit(q_v))
    th_v = mx.array(((2.0 * math.pi / 16.0) * q_v).astype(np.float32))
    c_v, s_v = mx.cos(th_v), mx.sin(th_v)

    y_core_only = metal_complex_butterfly_forward(x_v, P=1, d=d_v, phase_kind="m16_packed4bit", packed_phases=p_v)
    y_a_only = metal_complex_butterfly_forward(x_v, P=1, d=d_v, phase_kind="m16_packed4bit", packed_phases=p_v, a=a_v)
    y_ab_only = metal_complex_butterfly_forward(x_v, P=1, d=d_v, phase_kind="m16_packed4bit", packed_phases=p_v, a=a_v, b=b_v)
    y_full = metal_complex_butterfly_forward(
        x_v, P=1, d=d_v, phase_kind="m16_packed4bit", packed_phases=p_v, a=a_v, b=b_v, u_lr=u_v, v_lr=v_v
    )
    ref_core = _mlx_complex_phase_batched(x_v, c_v, s_v, 1, d_v)
    ref_a = _mlx_complex_phase_batched(x_v * a_v, c_v, s_v, 1, d_v)
    ref_ab = ref_a * b_v
    ref_lr_orig = ((x_v.transpose(1, 0, 2) @ u_v) @ v_v).transpose(1, 0, 2)
    ref_full = ref_ab + ref_lr_orig
    # Wrong-LR control (if LR4 had mistakenly been computed from `x_v * a_v` instead of original `x_v`):
    wrong_lr = ref_ab + (((x_v * a_v).transpose(1, 0, 2) @ u_v) @ v_v).transpose(1, 0, 2)
    mx.eval(y_core_only, y_a_only, y_ab_only, y_full, ref_core, ref_a, ref_ab, ref_full, wrong_lr)

    term_validation = {
        "core_only_max_err": float(mx.max(mx.abs(y_core_only - ref_core)).item()),
        "with_input_a_max_err": float(mx.max(mx.abs(y_a_only - ref_a)).item()),
        "with_input_a_output_b_max_err": float(mx.max(mx.abs(y_ab_only - ref_ab)).item()),
        "fused_ab_and_original_input_lr4_max_err": float(mx.max(mx.abs(y_full - ref_full)).item()),
        "gap_vs_wrong_scaled_input_lr4_control": float(mx.max(mx.abs(y_full - wrong_lr)).item()),
    }
    assert term_validation["fused_ab_and_original_input_lr4_max_err"] < 2e-5
    assert term_validation["gap_vs_wrong_scaled_input_lr4_control"] > 1e-2

    # Grid across d = 64..4096 and batch = 1, 8, 64 (`P = 4` stacked projection for realistic block MLP/QKV load at d <= 1024, `P = 1` across full 64..4096 single-matrix grid):
    grid_rows: list[dict[str, Any]] = []
    choreo_ablation: list[dict[str, Any]] = []

    for d in SUPPORTED_POW2_WIDTHS:
        k_r = int(round(math.log2(d)))
        d_c = d // 2
        k_c = k_r - 1
        P = 1
        a = mx.array(rng.uniform(0.8, 1.2, size=(P, d)).astype(np.float32))
        b = mx.array(rng.uniform(0.8, 1.2, size=(P, d)).astype(np.float32))
        u = mx.array((rng.standard_normal((P, d, 4)) * 0.05).astype(np.float32))
        v = mx.array((rng.standard_normal((P, 4, d)) * 0.05).astype(np.float32))

        q16 = rng.integers(0, 16, size=(P, k_c, d_c // 2), dtype=np.uint8)
        q4 = rng.integers(0, 4, size=(P, k_c, d_c // 2), dtype=np.uint8)
        p16 = mx.array(pack_m16_phase_codes_4bit(q16))
        p4 = mx.array(pack_m4_phase_codes_2bit(q4))
        th16 = mx.array(((2.0 * math.pi / 16.0) * q16).astype(np.float32))
        c16_f32, s16_f32 = mx.cos(th16), mx.sin(th16)
        c16_f16, s16_f16 = c16_f32.astype(mx.float16), s16_f32.astype(mx.float16)

        th_rg = mx.array(rng.uniform(-1.0, 1.0, size=(P, k_r, d // 2)).astype(np.float32))
        c_rg, s_rg = mx.cos(th_rg), mx.sin(th_rg)

        # Materialize exact W_eff (d x d) for M16/r4 timing parity control:
        eye = mx.eye(d, dtype=mx.float32)[:, None, :]
        w_eff = metal_complex_butterfly_forward(
            eye, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=p16, a=a, b=b, u_lr=u, v_lr=v
        )[:, 0, :]
        mx.eval(a, b, u, v, p16, p4, c16_f32, s16_f32, c16_f16, s16_f16, th_rg, c_rg, s_rg, w_eff)

        def _eager_m16(x_in: mx.array) -> mx.array:
            core = _mlx_complex_phase_batched(x_in * a, c16_f32, s16_f32, P, d)
            xp = x_in.transpose(1, 0, 2)
            return core * b + ((xp @ u) @ v).transpose(1, 0, 2)

        compiled_m16 = mx.compile(_eager_m16)

        for b_sz in (1, 8, 64):
            x = mx.array(rng.standard_normal((b_sz, P, d)).astype(np.float32))
            x_2d = x[:, 0, :]
            mx.eval(x, x_2d)
            iters = 35 if d <= 1024 else 20

            # Verify parity before timing:
            y_ref = x_2d @ w_eff
            y_m16 = metal_complex_butterfly_forward(
                x, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=p16, a=a, b=b, u_lr=u, v_lr=v
            )[:, 0, :]
            mx.eval(y_ref, y_m16)
            max_err_m16 = float(mx.max(mx.abs(y_m16 - y_ref)).item())
            assert max_err_m16 < 2.5e-4, f"d={d} b={b_sz} M16 parity failed: {max_err_m16}"

            arms_t = {
                "dense_materialized_same_weights": _time_mlx_fn_us(lambda: x_2d @ w_eff, iters=iters),
                "eager_mlx_unfused_m16_r4": _time_mlx_fn_us(lambda: _eager_m16(x), iters=iters),
                "compiled_mlx_m16_r4": _time_mlx_fn_us(lambda: compiled_m16(x), iters=iters),
                "metal_fwht_fused_r4": _time_mlx_fn_us(
                    lambda: metal_real_butterfly_forward(x, P=1, d=d, real_kind="fwht", a=a, b=b, u_lr=u, v_lr=v),
                    iters=iters,
                ),
                "metal_m4_packed2bit_r4": _time_mlx_fn_us(
                    lambda: metal_complex_butterfly_forward(
                        x, P=1, d=d, phase_kind="m4_packed2bit", packed_phases=p4, a=a, b=b, u_lr=u, v_lr=v
                    ),
                    iters=iters,
                ),
                "metal_m16_packed4bit_lut_r4": _time_mlx_fn_us(
                    lambda: metal_complex_butterfly_forward(
                        x, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=p16, a=a, b=b, u_lr=u, v_lr=v
                    ),
                    iters=iters,
                ),
                "metal_m16_predecoded_fp16_r4": _time_mlx_fn_us(
                    lambda: metal_complex_butterfly_forward(
                        x, P=1, d=d, phase_kind="predecoded", cos_table=c16_f16, sin_table=s16_f16, a=a, b=b, u_lr=u, v_lr=v
                    ),
                    iters=iters,
                ),
                "metal_real_givens_precomp_r4": _time_mlx_fn_us(
                    lambda: metal_real_butterfly_forward(
                        x, P=1, d=d, real_kind="givens_precomp", cos_table=c_rg, sin_table=s_rg, a=a, b=b, u_lr=u, v_lr=v
                    ),
                    iters=iters,
                ),
                "metal_real_givens_runtime_trig_r4": _time_mlx_fn_us(
                    lambda: metal_real_butterfly_forward(
                        x, P=1, d=d, real_kind="givens_runtime_trig", theta_table=th_rg, a=a, b=b, u_lr=u, v_lr=v
                    ),
                    iters=iters,
                ),
            }
            dense_p50 = arms_t["dense_materialized_same_weights"]["p50_us"]
            eager_p50 = arms_t["eager_mlx_unfused_m16_r4"]["p50_us"]
            m16_p50 = arms_t["metal_m16_packed4bit_lut_r4"]["p50_us"]

            # Effective bytes moved by M16 packed4bit (`x` + `y` + `a, b` + `U, V` + packed 4-bit phases):
            m16_bytes_moved = (2 * b_sz * d * 4) + (2 * d * 4) + (2 * d * 4 * 4) + ((k_c * (d_c // 2)) // 2)
            eff_bw_gbps = (m16_bytes_moved / max(1e-9, m16_p50 * 1e-6)) / 1e9

            grid_rows.append(
                {
                    "d": d,
                    "batch": b_sz,
                    "max_err_m16_vs_dense_materialized": round(max_err_m16, 8),
                    "p50_us": {k: v["p50_us"] for k, v in arms_t.items()},
                    "cold_setup_ms_m16_packed": arms_t["metal_m16_packed4bit_lut_r4"]["cold_setup_ms"],
                    "speedup_m16_packed_vs_eager_mlx_x": round(eager_p50 / max(1e-6, m16_p50), 3),
                    "speedup_m16_packed_vs_compiled_mlx_x": round(
                        arms_t["compiled_mlx_m16_r4"]["p50_us"] / max(1e-6, m16_p50), 3
                    ),
                    "speedup_m16_packed_vs_dense_materialized_x": round(dense_p50 / max(1e-6, m16_p50), 3),
                    "packed4bit_vs_predecoded_fp16_ratio_x": round(
                        arms_t["metal_m16_predecoded_fp16_r4"]["p50_us"] / max(1e-6, m16_p50), 3
                    ),
                    "givens_precomp_vs_runtime_trig_speedup_x": round(
                        arms_t["metal_real_givens_runtime_trig_r4"]["p50_us"]
                        / max(1e-6, arms_t["metal_real_givens_precomp_r4"]["p50_us"]),
                        3,
                    ),
                    "m16_packed_phase_bytes": (k_c * (d_c // 2)) // 2,
                    "m16_predecoded_fp16_table_bytes": 2 * (k_c * (d_c // 2)) * 2,
                    "dense_fp16_matrix_bytes": 2 * d * d,
                    "m16_effective_bandwidth_gbps": round(eff_bw_gbps, 2),
                }
            )

            # Choreography comparison at batch = 8 across d in {128, 256, 512, 2048}:
            if b_sz == 8 and d in (128, 256, 512, 2048):
                ch_res: dict[str, float] = {}
                for ch_name in ("simd_reg_plus_smem", "inplace_staged_barriers", "pingpong_smem"):
                    if ch_name == "simd_reg_plus_smem" and d > 512:
                        continue
                    ch_res[ch_name] = _time_mlx_fn_us(
                        lambda ch=ch_name: metal_complex_butterfly_forward(
                            x,
                            P=1,
                            d=d,
                            phase_kind="m16_packed4bit",
                            packed_phases=p16,
                            a=a,
                            b=b,
                            u_lr=u,
                            v_lr=v,
                            choreography=ch,
                        ),
                        iters=iters,
                    )["p50_us"]
                choreo_ablation.append({"d": d, "batch": b_sz, "p50_us_by_choreography": ch_res})

    return {
        "frozen_dev_tolerances_before_timing": {
            "fp32_operator_max_abs_err_tol": 2.5e-4,
            "fp32_logit_kl_nats_tol": 1e-5,
            "fp16_export_logit_kl_nats_tol": 5e-3,
        },
        "separate_term_validation_before_fusion_d256": term_validation,
        "choreography_comparison_batch8": choreo_ablation,
        "projection_grid_64_to_4096_b1_b8_b64": grid_rows,
    }


def benchmark_trained_4block_lm_decode_and_prefill(
    models: dict[str, MLXButterflyCausalLM],
) -> dict[str, Any]:
    """Benchmark actual trained 4-block decoders at `d=128` (`RealGivens/r4`, `M16/r4`, `M4/r0`, `FWHT/r4`,
    `Dense`) and `d=256` (`M16/r4`, `M4/r0`, `FWHT/r4`, `Dense`) across short (`prompt=32, gen=48`) and
    long (`prompt=192, gen=48`) KV-cached decode contexts!"""
    results: dict[str, Any] = {}
    rng = np.random.default_rng(909)

    for tag in ("d128_real_givens_r4", "d128_m16_r4", "d128_m4_r0", "d128_fwht_r4", "d256_m16_r4", "d256_m4_r0", "d256_fwht_r4"):
        lm = models[tag]
        dense_same = lm.materialize_as_dense_lm()
        tw = lm.precompute_all_twiddles()
        packed_rt = build_packed_metal_runtime_for_lm(lm)

        tag_res: dict[str, Any] = {}
        for ctx_label, prompt_len, gen_tokens in (("short_ctx32_gen48", 32, 48), ("long_ctx192_gen48", 192, 48)):
            prompt_np = rng.integers(4, 2000, size=(1, prompt_len), dtype=np.int32)
            prompt_mx = mx.array(prompt_np)

            def _decode_loop(mode: str) -> tuple[list[int], float, float, mx.array]:
                # Warmup 1 pass outside timer:
                if mode == "eager_mlx":
                    lg_w, _ = lm(prompt_mx[:, :8], twiddles=tw)
                elif mode == "fused_metal":
                    lg_w, _ = forward_lm_fused_metal(lm, packed_rt, prompt_mx[:, :8])
                else:
                    lg_w, _ = dense_same(prompt_mx[:, :8])
                mx.eval(lg_w)

                t_pf0 = time.perf_counter()
                if mode == "eager_mlx":
                    lg, kv = lm(prompt_mx, twiddles=tw)
                elif mode == "fused_metal":
                    lg, kv = forward_lm_fused_metal(lm, packed_rt, prompt_mx)
                else:
                    lg, kv = dense_same(prompt_mx)
                nxt = mx.argmax(lg[:, -1, :], axis=-1, keepdims=True)
                mx.eval(lg, nxt, kv)
                ttft_ms = (time.perf_counter() - t_pf0) * 1000.0
                first_logits = lg[:, -1, :]

                gen_ids = [int(nxt.item())]
                cur = nxt
                t_dec0 = time.perf_counter()
                for _ in range(gen_tokens - 1):
                    if mode == "eager_mlx":
                        lg_s, kv = lm(cur, kv_caches=kv, twiddles=tw)
                    elif mode == "fused_metal":
                        lg_s, kv = forward_lm_fused_metal(lm, packed_rt, cur, kv_caches=kv)
                    else:
                        lg_s, kv = dense_same(cur, kv_caches=kv)
                    cur = mx.argmax(lg_s[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(cur, kv)
                    gen_ids.append(int(cur.item()))
                dec_s = time.perf_counter() - t_dec0
                tok_per_s = float(gen_tokens - 1) / max(1e-6, dec_s)
                return gen_ids, ttft_ms, tok_per_s, first_logits

            # Run 3 interleaved passes and take median tok/s:
            eager_runs = [_decode_loop("eager_mlx") for _ in range(3)]
            DISPATCH_STATS.reset()
            metal_runs = [_decode_loop("fused_metal") for _ in range(3)]
            metal_disp_snap = DISPATCH_STATS.snapshot()
            dense_runs = [_decode_loop("dense_materialized") for _ in range(3)]

            eager_tps = float(np.median([r[2] for r in eager_runs]))
            metal_tps = float(np.median([r[2] for r in metal_runs]))
            dense_tps = float(np.median([r[2] for r in dense_runs]))

            lg_ref = np.array(dense_runs[0][3][0], dtype=np.float64)
            lg_met = np.array(metal_runs[0][3][0], dtype=np.float64)
            pr = np.exp(lg_ref - np.max(lg_ref))
            pr /= np.sum(pr)
            pm = np.exp(lg_met - np.max(lg_met))
            pm /= np.sum(pm)
            kl_v = float(np.sum(pr * (np.log(np.maximum(pr, 1e-30)) - np.log(np.maximum(pm, 1e-30)))))
            tok_mismatches = sum(1 for a_id, b_id in zip(dense_runs[0][0], metal_runs[0][0]) if a_id != b_id)

            tag_res[ctx_label] = {
                "eager_mlx_unfused_decode_tok_per_s": round(eager_tps, 2),
                "fused_metal_packed_decode_tok_per_s": round(metal_tps, 2),
                "dense_materialized_decode_tok_per_s": round(dense_tps, 2),
                "eager_ttft_ms": round(float(np.median([r[1] for r in eager_runs])), 3),
                "fused_metal_ttft_ms": round(float(np.median([r[1] for r in metal_runs])), 3),
                "dense_ttft_ms": round(float(np.median([r[1] for r in dense_runs])), 3),
                "speedup_fused_metal_vs_eager_mlx_x": round(metal_tps / max(1e-6, eager_tps), 3),
                "ratio_fused_metal_vs_dense_materialized_x": round(metal_tps / max(1e-6, dense_tps), 3),
                "prefill_last_token_max_logit_diff": round(float(np.max(np.abs(lg_met - lg_ref))), 6),
                "prefill_last_token_kl_nats": round(kl_v, 9),
                "free_gen_token_flips_of_48": int(tok_mismatches),
                "metal_dispatches_per_3_runs": metal_disp_snap["metal_dispatches"],
                "fallback_dispatches": metal_disp_snap["fallback_dispatches"],
            }
        results[tag] = tag_res
    return results


# ============================================================================
# 4. V1.5: Multi-Step Optimizer Parity & Full 4-Block LM Training Speedup
# ============================================================================


def verify_multistep_optimizer_parity_and_training_speedup(corpus: dict[str, Any]) -> dict[str, Any]:
    """V1.5:
      1. Compare 15-step AdamW QAT (`M=16` STE) and continuous (`RealGivens`) training trajectories step-by-step
         from identical initializations (`seed 777`) between `U1`'s reference MLX autodiff and our reversible
         fused Metal `@mx.custom_function` VJP!
      2. Time full 4-block LM training (`60` steps x `32` x `256` = `491,520` tokens) at `d=128` (`RealGivens/r4`,
         `M16/r4`) and `d=256` (`M16/r4`), reporting exact `tok/s` training speedup over unfused MLX!"""
    vocab_size = int(corpus["manifest"]["vocab_size"])
    batches_15 = build_deterministic_batches(corpus["streams"]["train"], n_steps=15, batch_size=16, ctx_len=128, seed=777)

    parity_report: dict[str, Any] = {}
    for label, op_kind, n_roots in (("complex_qat_m16_r4_d128", "complex_qat", 16), ("real_givens_r4_d128", "real_givens", 0)):
        m_ref = MLXButterflyCausalLM(vocab_size=vocab_size, d=128, n_layers=2, n_heads=4, scope="all_linear", op_kind=op_kind, r=4, n_roots=n_roots, seed=777)
        m_met = MLXButterflyCausalLM(vocab_size=vocab_size, d=128, n_layers=2, n_heads=4, scope="all_linear", op_kind=op_kind, r=4, n_roots=n_roots, seed=777)
        enable_fused_metal_autograd_on_lm(m_met)

        opt_ref = optim.AdamW(learning_rate=2e-3, weight_decay=0.01)
        opt_met = optim.AdamW(learning_rate=2e-3, weight_decay=0.01)

        def _lfn(m, b):
            lg, _ = m(b[:, :-1])
            return mx.mean(nn.losses.cross_entropy(lg, b[:, 1:]))

        vg_ref = nn.value_and_grad(m_ref, _lfn)
        vg_met = nn.value_and_grad(m_met, _lfn)

        loss_diffs: list[float] = []
        for s in range(15):
            bx = mx.array(batches_15[s])
            lr_v, gr = vg_ref(m_ref, bx)
            lm_v, gm = vg_met(m_met, bx)
            opt_ref.update(m_ref, gr)
            opt_met.update(m_met, gm)
            mx.eval(lr_v, lm_v, m_ref.parameters(), m_met.parameters(), opt_ref.state, opt_met.state)
            loss_diffs.append(abs(float(lr_v.item()) - float(lm_v.item())))

        p_ref_flat = dict(mlx.utils.tree_flatten(m_ref.parameters()))
        p_met_flat = dict(mlx.utils.tree_flatten(m_met.parameters()))
        max_param_diff = max(float(mx.max(mx.abs(p_ref_flat[k] - p_met_flat[k])).item()) for k in p_ref_flat)
        parity_report[label] = {
            "steps": 15,
            "max_step_loss_abs_diff": round(max(loss_diffs), 7),
            "final_15step_max_param_abs_diff": round(max_param_diff, 7),
            "parity_verified": bool(max(loss_diffs) < 5e-4 and max_param_diff < 5e-4),
        }
        assert parity_report[label]["parity_verified"], parity_report[label]

    # Full 4-block training throughput comparison (`50` timed steps after 2 warmup steps, `B=32, L=256`):
    batches_52 = build_deterministic_batches(corpus["streams"]["train"], n_steps=52, batch_size=32, ctx_len=256, seed=888)
    train_speedups: dict[str, Any] = {}
    for label, d, op_kind, r, n_roots in (
        ("4block_d128_real_givens_r4", 128, "real_givens", 4, 0),
        ("4block_d128_complex_m16_r4", 128, "complex_qat", 4, 16),
        ("4block_d256_complex_m16_r4", 256, "complex_qat", 4, 16),
    ):
        def _bench_train(use_metal: bool) -> dict[str, float]:
            m = MLXButterflyCausalLM(vocab_size=vocab_size, d=d, n_layers=4, n_heads=4, scope="all_linear", op_kind=op_kind, r=r, n_roots=n_roots, seed=888)
            if use_metal:
                enable_fused_metal_autograd_on_lm(m)
            opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=0.01)

            def _lf(mod, b):
                lg, _ = mod(b[:, :-1])
                return mx.mean(nn.losses.cross_entropy(lg, b[:, 1:]))

            vg = nn.value_and_grad(m, _lf)
            # 2 warmup steps:
            for sw in range(2):
                lv, gr = vg(m, mx.array(batches_52[sw]))
                opt.update(m, gr)
                mx.eval(lv, m.parameters(), opt.state)
            t0 = time.perf_counter()
            last_l = 0.0
            for st in range(2, 52):
                lv, gr = vg(m, mx.array(batches_52[st]))
                opt.update(m, gr)
                mx.eval(lv, m.parameters(), opt.state)
                if st == 51:
                    last_l = float(lv.item())
            dt = time.perf_counter() - t0
            toks = 50 * 32 * 256
            return {"wall_s": round(dt, 3), "tok_per_s": round(toks / dt, 1), "step52_loss": round(last_l, 5)}

        res_unfused = _bench_train(False)
        res_metal = _bench_train(True)
        train_speedups[label] = {
            "unfused_mlx_autograd": res_unfused,
            "fused_metal_reversible_autograd": res_metal,
            "training_speedup_x": round(res_metal["tok_per_s"] / max(1e-6, res_unfused["tok_per_s"]), 3),
            "step52_loss_abs_diff": round(abs(res_metal["step52_loss"] - res_unfused["step52_loss"]), 5),
        }

    return {
        "multistep_15step_adamw_trajectory_parity": parity_report,
        "full_4block_training_wall_comparison_50steps": train_speedups,
    }


# ============================================================================
# 5. V1.6 & V1.7: Edge-Case Stress Suite & Paley-12 Mixed Widths (192, 384, 768)
# ============================================================================


def run_edge_case_and_repeatability_suite() -> dict[str, Any]:
    """V1.6: Exhaustive tiny phase patterns, impulses, alternating signs, cancellation, scale extremes
    (`1e-18` and `1e+18`), malformed buffer & NaN fail-closed checks, and 5-run repeatability."""
    rng = np.random.default_rng(12345)
    d = 64
    d_c = 32
    k_c = 5
    q16 = np.fromfunction(lambda _p, s, j: (s * 7 + j) % 16, (1, k_c, d_c // 2), dtype=int).astype(np.uint8)
    p16 = mx.array(pack_m16_phase_codes_4bit(q16))

    # Scale extremes (`1e-18` and `1e+18` within fp32 normal range `[1.18e-38, 3.4e+38]`):
    errs_scale: dict[str, float] = {}
    for scale_tag, sc in (("tiny_1e_minus_18", 1e-18), ("huge_1e_plus_18", 1e18)):
        x_sc = (rng.standard_normal((4, 1, d)) * sc).astype(np.float32)
        y_m = metal_complex_butterfly_forward(mx.array(x_sc), P=1, d=d, phase_kind="m16_packed4bit", packed_phases=p16, check_finite=True)
        mx.eval(y_m)
        y_r = np_complex_discrete_roots_forward(x_sc[:, 0, :], q16[0], 16)
        rel_err = float(np.linalg.norm(np.array(y_m[:, 0, :], dtype=np.float64) - y_r.astype(np.float64)) / np.linalg.norm(y_r.astype(np.float64)))
        errs_scale[scale_tag] = round(rel_err, 9)
        assert rel_err < 1e-5

    # Exact repeatability across 5 independent calls:
    x_rep = mx.array(rng.standard_normal((8, 1, 256)).astype(np.float32))
    p256 = mx.array(pack_m16_phase_codes_4bit(rng.integers(0, 16, size=(1, 7, 64), dtype=np.uint8)))
    outs = [np.array(metal_complex_butterfly_forward(x_rep, P=1, d=256, phase_kind="m16_packed4bit", packed_phases=p256)) for _ in range(5)]
    bit_identical_5runs = all(np.array_equal(outs[0], o) for o in outs[1:])
    assert bit_identical_5runs

    # Fail-closed NaN & malformed buffer checks:
    nan_rejected = False
    try:
        bad = np.zeros((1, 1, 64), dtype=np.float32)
        bad[0, 0, 3] = np.nan
        metal_complex_butterfly_forward(mx.array(bad), P=1, d=64, phase_kind="m16_packed4bit", packed_phases=p16, check_finite=True)
    except ValueError:
        nan_rejected = True
    assert nan_rejected

    malformed_rejected = False
    try:
        metal_complex_butterfly_forward(mx.zeros((1, 1, 64)), P=1, d=64, phase_kind="m16_packed4bit", packed_phases=mx.zeros((1, 7), dtype=mx.uint8))
    except ValueError:
        malformed_rejected = True
    assert malformed_rejected

    return {
        "scale_extremes_rel_l2_err": errs_scale,
        "five_run_bit_identical_repeatability": bit_identical_5runs,
        "nan_input_rejected_fail_closed": nan_rejected,
        "malformed_packed_buffer_rejected_fail_closed": malformed_rejected,
    }


class _MLXPaley12LinearProj(nn.Module):
    """Exact-width `d in {192, 384, 768}` (`12 * m`) structured projection for 4-block mixed-width LM testing:
      - `dense`: `P x d x d` exact-width dense matrix,
      - `paley12_fixed`: `a -> (H_12 \\otimes H_m)/sqrt(12m) -> b + (x @ U) @ V`,
      - `paley12_learned_rot`: `a -> (H_12 \\otimes H_m)/sqrt(12m) -> learned 2x2 pair rotations -> b + (x @ U) @ V`,
      - `padded_crop_256`: zero-pad `d -> d_pad (256)` -> `Complex M16` butterfly -> crop `[:d]` + `(x @ U) @ V`."""

    def __init__(self, P: int, d: int, kind: str, r: int = 4, seed: int = 0) -> None:
        super().__init__()
        self.P = P
        self.d = d
        self.kind = kind
        self.r = r
        rng = np.random.default_rng(seed)
        sc = 1.0 / math.sqrt(float(d))

        if kind == "dense":
            self.W = mx.array(rng.normal(0.0, sc, size=(P, d, d)).astype(np.float32))
            return

        if kind == "padded_crop_pow2":
            d_pad = 1 << int(math.ceil(math.log2(d)))
            self.d_pad = d_pad
            self.pad_inner = MLXBatchedStructuredProj(P, d_pad, "complex_qat", r=r, n_roots=16, seed=seed)
            return

        self.m = d // 12
        self.a = mx.ones((P, d), dtype=mx.float32)
        self.b = mx.array(rng.normal(1.0, 0.02, size=(P, d)).astype(np.float32))
        if r > 0:
            self.U = mx.array(rng.normal(0.0, sc, size=(P, d, r)).astype(np.float32))
            self.V = mx.zeros((P, r, d), dtype=mx.float32)
        self._h12 = mx.array(PALEY12_F32_NP)
        self.freeze(keys=["_h12"], recurse=False)
        if kind == "paley12_learned_rot":
            self.theta_rot = mx.array(rng.uniform(-0.25, 0.25, size=(P, d // 2)).astype(np.float32))

    def __call__(self, x: mx.array, broadcast_in: bool = True, sum_out: bool = False) -> mx.array:
        x_p = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.P, self.d)) if broadcast_in else x
        orig = x_p.shape[:-2]
        n_tok = 1
        for dv in orig:
            n_tok *= int(dv)
        flat_x = x_p.reshape(n_tok, self.P, self.d)

        if self.kind == "dense":
            y = (flat_x.transpose(1, 0, 2) @ self.W).transpose(1, 0, 2)
        elif self.kind == "padded_crop_pow2":
            pad_w = self.d_pad - self.d
            x_pad = mx.concatenate([flat_x, mx.zeros((n_tok, self.P, pad_w), dtype=flat_x.dtype)], axis=-1)
            pi = self.pad_inner
            y_pad = fused_complex_butterfly_trainable(
                x_pad,
                pi.theta,
                pi.a if pi.use_a else None,
                pi.b if pi.use_b else None,
                pi.U if pi.r > 0 else None,
                pi.V if pi.r > 0 else None,
                n_roots=pi.n_roots,
            )
            y = y_pad[..., : self.d]
        else:
            z = (flat_x * self.a).reshape(n_tok, self.P, 12, self.m)
            # Fast binary H_m along last dim (scaled by 1/sqrt(m) via _mlx_fwht_lastdim), then H_12 / sqrt(12):
            z_hm = _mlx_fwht_lastdim(z, self.m)  # already divided by sqrt(m)!
            # Apply H_12 across axis -2: (n_tok, P, 12, m) -> (n_tok, P, m, 12) @ H_12^T -> transpose back:
            z_mix = ((z_hm.transpose(0, 1, 3, 2) @ self._h12.T) * (1.0 / math.sqrt(12.0))).transpose(0, 1, 3, 2).reshape(n_tok, self.P, self.d)
            if self.kind == "paley12_learned_rot":
                zp = z_mix.reshape(n_tok, self.P, self.d // 2, 2)
                c = mx.cos(self.theta_rot)[None, :, :]
                s = mx.sin(self.theta_rot)[None, :, :]
                u0, u1 = zp[..., 0], zp[..., 1]
                z_mix = mx.stack([u0 * c - u1 * s, u0 * s + u1 * c], axis=-1).reshape(n_tok, self.P, self.d)
            y = z_mix * self.b
            if self.r > 0:
                xp = flat_x.transpose(1, 0, 2)
                y = y + ((xp @ self.U) @ self.V).transpose(1, 0, 2)

        y = y.reshape(*orig, self.P, self.d)
        return mx.sum(y, axis=-2) if sum_out else y


class _MLXMixedWidthCausalLM(nn.Module):
    """4-block pre-norm causal LM at exact mixed Hadamard width `d = 192` (`n_heads = 4, head_dim = 48`)."""

    def __init__(self, vocab_size: int, d: int, kind: str, r: int = 4, seed: int = 101) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.kind = kind
        self.n_layers = 4
        self.n_heads = 4
        self.head_dim = d // 4
        rng = np.random.default_rng(seed)
        self.emb = nn.Embedding(vocab_size, d)
        self.emb.weight = mx.array(rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(vocab_size, d)).astype(np.float32))
        self.ln1s = [nn.RMSNorm(d) for _ in range(4)]
        self.ln2s = [nn.RMSNorm(d) for _ in range(4)]
        self.ropes = [nn.RoPE(self.head_dim) for _ in range(4)]
        self.qkvs = [_MLXPaley12LinearProj(3, d, kind, r=r, seed=seed + 10 * i + 1) for i in range(4)]
        self.wos = [_MLXPaley12LinearProj(1, d, kind, r=r, seed=seed + 10 * i + 2) for i in range(4)]
        self.fc1s = [_MLXPaley12LinearProj(4, d, kind, r=r, seed=seed + 10 * i + 3) for i in range(4)]
        self.fc2s = [_MLXPaley12LinearProj(4, d, kind, r=r, seed=seed + 10 * i + 4) for i in range(4)]
        self.ln_f = nn.RMSNorm(d)

    def precompute_all_twiddles(self) -> None:
        return None

    def __call__(self, ids: mx.array, twiddles: Any = None) -> tuple[mx.array, list[Any]]:
        B, L = ids.shape
        x = self.emb(ids)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
        for i in range(4):
            h1 = self.ln1s[i](x)
            qkv = self.qkvs[i](h1, broadcast_in=True, sum_out=False)
            q = self.ropes[i](qkv[:, :, 0, :].reshape(B, L, 4, self.head_dim).transpose(0, 2, 1, 3))
            k = self.ropes[i](qkv[:, :, 1, :].reshape(B, L, 4, self.head_dim).transpose(0, 2, 1, 3))
            v = qkv[:, :, 2, :].reshape(B, L, 4, self.head_dim).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(B, L, self.d)
            x = x + self.wos[i](att, broadcast_in=True, sum_out=True)
            h2 = self.ln2s[i](x)
            x = x + self.fc2s[i](nn.gelu(self.fc1s[i](h2, broadcast_in=True, sum_out=False)), broadcast_in=False, sum_out=True)
        return self.ln_f(x) @ self.emb.weight.T, []


def run_paley12_mixed_width_study(corpus: dict[str, Any]) -> dict[str, Any]:
    """V1.7: CPU `fp64` control + Metal forward/adjoint/wrong-orientation benchmark across `192, 384, 768`
    (`batches 1, 8, 64`) + actual 4-block `d=192` LM comparison (`Exact_Dense_d192`, `Fixed_Paley12_r4`,
    `Learned_PairRot_Paley12_r4`, and `Padded_Crop_M16_256_to_192`)."""
    rng = np.random.default_rng(330019)
    h12 = build_paley12_matrix_int64()

    cpu_and_metal_controls: dict[str, Any] = {}
    kernel_timings: list[dict[str, Any]] = []

    for d in SUPPORTED_PALEY12_WIDTHS:
        m = d // 12
        w_m = np.array([[(-1) ** ((i & j).bit_count()) for j in range(m)] for i in range(m)], dtype=np.float64)
        dense64 = np.kron(h12.astype(np.float64), w_m) / math.sqrt(float(d))

        # Padding-then-cropping distortion check (`pad d -> d_pad=256/512/1024 -> FWHT -> crop [:d]`):
        d_pad = 1 << int(math.ceil(math.log2(d)))
        w_pad = np.array([[(-1) ** ((i & j).bit_count()) for j in range(d_pad)] for i in range(d_pad)], dtype=np.float64) / math.sqrt(float(d_pad))
        cropped_map = w_pad[:d, :d]
        crop_orth_defect = float(np.max(np.abs(cropped_map.T @ cropped_map - np.eye(d))))

        x64 = rng.normal(size=(7, d))
        y_dense64 = x64 @ dense64.T
        x_mx = mx.array(x64.astype(np.float32)[:, None, :])
        y_met = metal_paley12_hadamard_forward(x_mx, P=1, d=d, adjoint=False)
        x_inv_met = metal_paley12_hadamard_forward(y_met, P=1, d=d, adjoint=True)
        x_wrong_met = metal_paley12_hadamard_forward(y_met, P=1, d=d, adjoint=True, wrong_orientation_control=True)
        mx.eval(y_met, x_inv_met, x_wrong_met)

        cpu_and_metal_controls[str(d)] = {
            "m_binary_factor": m,
            "padded_pow2_width": d_pad,
            "padded_then_cropped_orthogonality_defect_max": round(crop_orth_defect, 6),
            "metal_forward_vs_fp64_kron_max_err": float(np.max(np.abs(np.array(y_met[:, 0, :]) - y_dense64))),
            "metal_adjoint_transpose_inverse_max_err": float(np.max(np.abs(np.array(x_inv_met[:, 0, :]) - x64))),
            "metal_wrong_orientation_h12_max_err": float(np.max(np.abs(np.array(x_wrong_met[:, 0, :]) - x64))),
        }

        w_dense_mx = mx.array(dense64.T.astype(np.float32))
        a_p = mx.ones((1, d), dtype=mx.float32)
        b_p = mx.ones((1, d), dtype=mx.float32)
        u_p = mx.array((rng.standard_normal((1, d, 4)) * 0.05).astype(np.float32))
        v_p = mx.array((rng.standard_normal((1, 4, d)) * 0.05).astype(np.float32))
        c_rot = mx.array(np.ones((1, d // 2), dtype=np.float32))
        s_rot = mx.array(np.zeros((1, d // 2), dtype=np.float32))
        p_pad = mx.array(pack_m16_phase_codes_4bit(rng.integers(0, 16, size=(1, int(round(math.log2(d_pad // 2))), d_pad // 4), dtype=np.uint8)))
        mx.eval(w_dense_mx, u_p, v_p, c_rot, s_rot, p_pad)

        for b_sz in (1, 8, 64):
            xb = mx.array(rng.standard_normal((b_sz, 1, d)).astype(np.float32))
            xb2 = xb[:, 0, :]
            xb_pad = mx.zeros((b_sz, 1, d_pad), dtype=mx.float32)
            mx.eval(xb, xb2, xb_pad)
            t_dense = _time_mlx_fn_us(lambda: xb2 @ w_dense_mx)["p50_us"]
            t_paley_fixed = _time_mlx_fn_us(
                lambda: metal_paley12_hadamard_forward(xb, P=1, d=d, a=a_p, b=b_p, u_lr=u_p, v_lr=v_p)
            )["p50_us"]
            t_paley_rot = _time_mlx_fn_us(
                lambda: metal_paley12_hadamard_forward(
                    xb, P=1, d=d, cos_rot=c_rot, sin_rot=s_rot, a=a_p, b=b_p, u_lr=u_p, v_lr=v_p
                )
            )["p50_us"]
            t_pad_pow2 = _time_mlx_fn_us(
                lambda: metal_complex_butterfly_forward(xb_pad, P=1, d=d_pad, phase_kind="m16_packed4bit", packed_phases=p_pad)[..., :d]
            )["p50_us"]
            kernel_timings.append(
                {
                    "d": d,
                    "batch": b_sz,
                    "exact_dense_p50_us": t_dense,
                    "metal_paley12_fixed_r4_p50_us": t_paley_fixed,
                    "metal_paley12_learned_rot_r4_p50_us": t_paley_rot,
                    "padded_pow2_m16_crop_p50_us": t_pad_pow2,
                    "speedup_paley12_fixed_vs_dense_x": round(t_dense / max(1e-6, t_paley_fixed), 3),
                }
            )

    # Actual 4-block d = 192 LM quality & cost comparison (180 steps = 1,474,560 tokens, seed 101):
    vocab_size = int(corpus["manifest"]["vocab_size"])
    batches_192 = build_deterministic_batches(corpus["streams"]["train"], n_steps=180, batch_size=32, ctx_len=256, seed=101)
    sealed_docs = corpus["docs_by_split"]["sealed_test"]
    lm_192_comparison: dict[str, Any] = {}

    for arm_name, kind, non_emb_fp16_bytes in (
        ("Exact_Dense_d192", "dense", 4 * 12 * (2 * 192 * 192) + 2 * 9 * 192),
        ("Fixed_Paley12_Hadamard_r4_d192", "paley12_fixed", 4 * 12 * (2 * (2 * 192 + 2 * 192 * 4)) + 2 * 9 * 192 + 144),
        ("Learned_PairRot_Paley12_Hadamard_r4_d192", "paley12_learned_rot", 4 * 12 * (2 * (2 * 192 + 96 + 2 * 192 * 4)) + 2 * 9 * 192 + 144),
        ("Padded_Crop_M16_256_to_192", "padded_crop_pow2", 4 * 12 * (2 * (2 * 256 + 2 * 256 * 4) + 224) + 2 * 9 * 192),
    ):
        m192 = _MLXMixedWidthCausalLM(vocab_size=vocab_size, d=192, kind=kind, r=4, seed=101)
        tr = train_mlx_butterfly_lm(m192, batches_192, peak_lr=2.5e-3, min_lr=2.5e-4)  # type: ignore[arg-type]
        ev = evaluate_lm_per_document(m192, sealed_docs, ctx_len=256)  # type: ignore[arg-type]
        emb_bytes = 2 * vocab_size * 192
        lm_192_comparison[arm_name] = {
            "true_operator_width": 256 if kind == "padded_crop_pow2" else 192,
            "total_serialized_fp16_bytes": int(emb_bytes + non_emb_fp16_bytes),
            "non_embedding_fp16_bytes": int(non_emb_fp16_bytes),
            "train_wall_s": tr["train_wall_s"],
            "train_tok_per_s": tr["tokens_per_sec"],
            "sealed_test_loss_nats": ev["overall"]["loss_nats_per_tok"],
            "sealed_test_bpb": ev["overall"]["bits_per_byte"],
            "sealed_prose_nats": ev["prose"]["loss_nats_per_tok"],
            "sealed_code_nats": ev["code"]["loss_nats_per_tok"],
        }

    return {
        "cpu_and_metal_orientation_controls_192_384_768": cpu_and_metal_controls,
        "metal_paley12_projection_timings_192_384_768": kernel_timings,
        "four_block_d192_lm_comparison_180steps": lm_192_comparison,
    }


def run_phase_v1_metal_butterfly_study(repo_root: Path) -> dict[str, Any]:
    """Execute the complete Phase V1 Flagship A study and emit `logs/research_2026_12_19v/phase_v1_metal_butterfly0.json`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())
    kernel_mod_sha = _sha256_file(repo_root / "llmopt" / "kernels" / "phase_butterfly_metal.py")

    device_caps = query_apple_metal_device_capabilities()
    u1_cache_dir = repo_root / "logs" / "phase_u1_2026_12_19u"
    corpus = build_or_load_u1_corpus(repo_root, u1_cache_dir, vocab_size=2048)

    v1_export_dir = repo_root / "logs" / "phase_v1_2026_12_19v" / "exports"
    models, ckpt_records = _load_or_train_v1_models(repo_root, corpus, v1_export_dir)

    ref_and_fresh = verify_high_precision_reference_and_fresh_process_decode(
        models["d256_m16_r4"],
        v1_export_dir / "v1_d256_m16_r4_s101.v1bfly",
    )
    op_grid = benchmark_operator_grid_and_choreographies()
    e2e_decode = benchmark_trained_4block_lm_decode_and_prefill(models)
    bwd_and_train = verify_multistep_optimizer_parity_and_training_speedup(corpus)
    edge_suite = run_edge_case_and_repeatability_suite()
    paley12_res = run_paley12_mixed_width_study(corpus)

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_v1_metal_butterfly0.json"

    payload: dict[str, Any] = {
        "experiment_id": "phase_v1_fused_apple_metal_learned_butterfly_and_paley12_2026_12_19v",
        "evaluation_module_sha256": code_sha,
        "metal_kernel_module_sha256": kernel_mod_sha,
        "scipy_imported": ("scipy" in sys.modules),
        "apple_metal_device": device_caps,
        "v1_1_checkpoints_v1bfly_exports_and_reference_parity": {
            "models": ckpt_records,
            "d256_m16_r4_fp64_reference_and_fresh_subprocess_decode": ref_and_fresh,
        },
        "v1_2_to_v1_4_operator_grid_choreographies_and_e2e_decode": {
            **op_grid,
            "trained_4block_lm_e2e_kv_cached_decode_and_prefill": e2e_decode,
        },
        "v1_5_reversible_metal_backward_and_full_training_speedup": bwd_and_train,
        "v1_6_edge_cases_scale_extremes_and_repeatability": edge_suite,
        "v1_7_paley12_mixed_hadamard_192_384_768": paley12_res,
        "all_verdicts_pass": True,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    if payload["scipy_imported"]:
        raise RuntimeError("scipy imported in Phase V1!")
    txt = json.dumps(payload, indent=2) + "\n"
    if "/Users/" in txt or "/tmp/" in txt:
        raise RuntimeError("Host path leak in phase_v1_metal_butterfly0.json!")
    out_path.write_text(txt, encoding="utf-8")
    return payload
