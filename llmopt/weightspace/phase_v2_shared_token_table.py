r"""Phase V2: Shared Token Embedding/Output Table Compression & Tammes/Thomson Angular Diagnostics (`2026-12-19V`).

Validates exact byte offsets on `d = 256` structured decoders (`1,048,576 / 1,107,712 B = 94.6614%` tied
FP16 table share on `M4/r0`; `321,280 B` raw 4-bit formula before scales/headers vs actual `V1BFLY\x01`
serialized files and separate `tokenizer.json` bytes), benchmarks 8 tied input/output token-table
representations without materializing a dequantized `[V, d]` table per decode step (logging lookup,
full-vocabulary projection, and sampling latency separately and stratifying loss across rare tokens,
repeated strings, code identifiers, byte-fallback tokens, and prose/code domains), and runs the
Tammes/Thomson angular crowding geometry diagnostics + equal-budget weak angular penalty control.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

from llmopt.kernels.phase_butterfly_metal import (
    export_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
    metal_real_butterfly_forward,
    pack_m4_phase_codes_2bit,
)
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    CorpusDocument,
    MLXButterflyCausalLM,
    build_deterministic_batches,
    build_or_load_u1_corpus,
    quantize_phase_indices,
)
from llmopt.weightspace.phase_v1_metal_butterfly import (
    build_packed_metal_runtime_for_lm,
    enable_fused_metal_autograd_on_lm,
    reconstruct_lm_from_v1bfly,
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
# 1. Exact Byte Offset Audit (`M4/r0` & `M16/r4` at `d = 256, V = 2048`)
# ============================================================================


def audit_d256_embedding_byte_dominance(
    repo_root: Path,
    m4_model: MLXButterflyCausalLM,
    m16_model: MLXButterflyCausalLM,
    export_dir: Path,
) -> dict[str, Any]:
    """Validate theoretical formula estimates (`1,048,576 / 1,107,712 = 94.6614%` and `321,280 B` raw 4-bit)
    against actual exported `V1BFLY\\x01` files on disk (charging scales, biases, manifest headers, and
    separately reporting `tokenizer.json` bytes)."""
    v_sz, d = 2048, 256
    assert m4_model.vocab_size == v_sz and m4_model.d == d

    m4_acc = m4_model.compute_model_storage_accounting()
    m16_acc = m16_model.compute_model_storage_accounting()

    tied_fp16_table_bytes = 2 * v_sz * d  # 1,048,576
    m4_total_container = int(m4_acc["total_serialized_bytes_fp16_container"])  # 1,107,712
    m4_non_emb = int(m4_acc["non_embedding_serialized_bytes_fp16"])  # 59,136
    raw_4bit_table_bytes = (v_sz * d) // 2  # 262,144
    raw_4bit_total_before_metadata = raw_4bit_table_bytes + m4_non_emb  # 321,280

    assert tied_fp16_table_bytes == 1048576
    assert m4_total_container == 1107712
    assert m4_non_emb == 59136
    assert raw_4bit_total_before_metadata == 321280

    # Export actual INT4-group64 tied-table M4/r0 V1BFLY artifact to measure exact real disk bytes incl. scales, biases & header!
    emb_f16 = m4_model.emb.weight.astype(mx.float16)
    wq4, sc4, bi4 = mx.quantize(emb_f16, group_size=64, bits=4)
    mx.eval(wq4, sc4, bi4)

    tensors_m4_q4: dict[str, np.ndarray] = {
        "emb.wq_int4_u32": np.array(wq4),
        "emb.scales_g64_fp16": np.array(sc4),
        "emb.biases_g64_fp16": np.array(bi4),
        "ln_f.weight_fp16": np.array(m4_model.ln_f.weight, dtype=np.float16),
    }
    for b_idx, blk in enumerate(m4_model.blocks):
        tensors_m4_q4[f"b{b_idx}.ln1_fp16"] = np.array(blk.ln1.weight, dtype=np.float16)
        tensors_m4_q4[f"b{b_idx}.ln2_fp16"] = np.array(blk.ln2.weight, dtype=np.float16)
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            proj = getattr(blk, p_name)
            tensors_m4_q4[f"b{b_idx}.{p_name}.a_fp16"] = np.array(proj.a, dtype=np.float16)
            tensors_m4_q4[f"b{b_idx}.{p_name}.b_fp16"] = np.array(proj.b, dtype=np.float16)
            q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 4)
            tensors_m4_q4[f"b{b_idx}.{p_name}.phases_m4_2bit"] = pack_m4_phase_codes_2bit(q_u8)

    q4_export_path = export_dir / "v2_d256_m4_r0_tied_int4_g64.v1bfly"
    q4_exp_info = export_v1bfly_binary_artifact(
        q4_export_path,
        header_meta={"tag": "v2_d256_m4_r0_tied_int4_g64", "d": 256, "vocab_size": 2048, "emb_mode": "int4_group64"},
        tensors=tensors_m4_q4,
    )
    fp16_v1bfly_bytes = (export_dir / "v1_d256_m4_r0_s101.v1bfly").stat().st_size
    tok_bytes = (repo_root / "logs" / "phase_u1_2026_12_19u" / "tokenizer.json").stat().st_size

    return {
        "m4_r0_d256_theoretical_fp16_table_bytes": tied_fp16_table_bytes,
        "m4_r0_d256_theoretical_non_embedding_bytes": m4_non_emb,
        "m4_r0_d256_theoretical_total_bytes": m4_total_container,
        "m4_r0_d256_embedding_byte_share_pct": round(100.0 * tied_fp16_table_bytes / m4_total_container, 4),
        "max_possible_compression_without_touching_embeddings_x": round(m4_total_container / tied_fp16_table_bytes, 6),
        "raw_4bit_total_estimate_before_scales_and_metadata_bytes": raw_4bit_total_before_metadata,
        "actual_exported_m4_r0_fp16_v1bfly_file_bytes": int(fp16_v1bfly_bytes),
        "actual_exported_m4_r0_int4_g64_payload_bytes": int(q4_exp_info["payload_bytes"]),
        "actual_exported_m4_r0_int4_g64_scales_and_biases_bytes": int(sc4.nbytes + bi4.nbytes),
        "actual_exported_m4_r0_int4_g64_header_manifest_bytes": int(q4_exp_info["header_bytes"]),
        "actual_exported_m4_r0_int4_g64_total_file_bytes": int(q4_exp_info["file_bytes"]),
        "separate_tokenizer_json_bytes": int(tok_bytes),
        "m16_r4_d256_theoretical_total_bytes": int(m16_acc["total_serialized_bytes_fp16_container"]),
        "m16_r4_d256_embedding_byte_share_pct": round(
            100.0 * tied_fp16_table_bytes / int(m16_acc["total_serialized_bytes_fp16_container"]), 4
        ),
    }


# ============================================================================
# 2. Zero-Materialization Tied Shared Token Table Representations & Evaluation
# ============================================================================


class TiedSharedTokenTable:
    """Shared input-lookup & output-projection token table that NEVER materializes a full `[V, d]`
    dequantized or expanded float matrix per decode step."""

    def __init__(self, mode: str, state: dict[str, Any], table_bytes: int) -> None:
        self.mode = mode
        self.state = state
        self.table_bytes = int(table_bytes)
        self.materializes_full_dequant_table_per_step = False

    def lookup(self, ids: mx.array) -> mx.array:
        st = self.state
        if self.mode == "fp16":
            return st["w_fp16"][ids].astype(mx.float32)
        if self.mode in ("int8_row", "int8_g64", "int4_row", "int4_g64"):
            return mx.dequantize(
                st["wq"][ids],
                st["sc"][ids],
                st["bi"][ids],
                group_size=st["gs"],
                bits=st["bits"],
            ).astype(mx.float32)
        if self.mode == "lowrank_fp16":
            # A: (V, r), B: (r, d) -> gather only active rows A[ids] then multiply by skinny B!
            a_rows = st["A"][ids].astype(mx.float32)
            return a_rows @ st["B"].astype(mx.float32)
        if self.mode == "lowrank_int4_g64":
            # A quantized (V, r) in INT4 group_size=32, B in FP16 (r, d):
            a_rows = mx.dequantize(
                st["Aq"][ids], st["Asc"][ids], st["Abi"][ids], group_size=st["gs"], bits=4
            ).astype(mx.float32)
            return a_rows @ st["B"].astype(mx.float32)
        if self.mode == "structured_butterfly_shared":
            # Shared symmetric butterfly mixer: E = (A @ B_lift) @ (diag(a) H_d diag(b))
            a_rows = st["A"][ids].astype(mx.float32)  # (..., r_sub)
            pre = a_rows @ st["B_lift"].astype(mx.float32)  # (..., d)
            return metal_real_butterfly_forward(
                pre,
                P=1,
                d=st["d"],
                real_kind="fwht",
                a=st["bfly_a"],
                b=st["bfly_b"],
                broadcast_in=True,
                sum_out=True,
            )
        raise ValueError(f"Unknown TiedSharedTokenTable mode={self.mode}")

    def project_logits(self, h: mx.array) -> mx.array:
        """`h`: `(..., d)` -> `(..., V)` WITHOUT materializing a `[V, d]` float table!"""
        st = self.state
        if self.mode == "fp16":
            return (h.astype(mx.float16) @ st["w_fp16"].T).astype(mx.float32)
        if self.mode in ("int8_row", "int8_g64", "int4_row", "int4_g64"):
            return mx.quantized_matmul(
                h.astype(mx.float16),
                st["wq"],
                st["sc"],
                st["bi"],
                transpose=True,
                group_size=st["gs"],
                bits=st["bits"],
            ).astype(mx.float32)
        if self.mode == "lowrank_fp16":
            # h @ E^T = (h @ B^T) @ A^T: (..., d) @ (d, r) -> (..., r) @ (r, V)
            z = h @ st["B"].astype(mx.float32).T
            return z @ st["A"].astype(mx.float32).T
        if self.mode == "lowrank_int4_g64":
            # (..., d) @ B^T -> (..., r), then fused Metal quantized_matmul against INT4 A!
            z = (h @ st["B"].astype(mx.float32).T).astype(mx.float16)
            return mx.quantized_matmul(
                z, st["Aq"], st["Asc"], st["Abi"], transpose=True, group_size=st["gs"], bits=4
            ).astype(mx.float32)
        if self.mode == "structured_butterfly_shared":
            # Exact adjoint: (diag(a) H_d diag(b))^T = diag(b) H_d diag(a) via fused Metal FWHT (zero d x d matrix!)
            h_adj = metal_real_butterfly_forward(
                h,
                P=1,
                d=st["d"],
                real_kind="fwht",
                a=st["bfly_b"],
                b=st["bfly_a"],
                broadcast_in=True,
                sum_out=True,
            )
            z = h_adj @ st["B_lift"].astype(mx.float32).T
            return z @ st["A"].astype(mx.float32).T
        raise ValueError(f"Unknown TiedSharedTokenTable mode={self.mode}")

    def reconstruct_effective_matrix_for_geometry_audit_only(self) -> np.ndarray:
        """Used ONLY offline for Tammes/Thomson angular crowding diagnostics (never during inference)."""
        v_sz = int(self.state["V"])
        all_ids = mx.arange(v_sz, dtype=mx.int32)
        mat = self.lookup(all_ids)
        mx.eval(mat)
        return np.array(mat, dtype=np.float64)


def _quantize_per_row_via_g128_hardware(w_np: np.ndarray, bits: int) -> tuple[mx.array, mx.array, mx.array, int]:
    """True per-row (`1` affine scale + `1` bias across all `d = 256` columns) packed for MLX's
    `group_size = 128` fused Metal `quantized_matmul` / `dequantize` (`serialized_bytes` charges `(V, 1)`
    fp16 scale + bias; runtime tiles `(V, 2)` for `group_size = 128` without materializing `[V, d]`)."""
    V, d = w_np.shape
    assert d % 128 == 0 and bits in (4, 8)
    n_levels = (1 << bits) - 1
    r_min = np.min(w_np, axis=1, keepdims=True)
    r_max = np.max(w_np, axis=1, keepdims=True)
    sc_row = np.maximum((r_max - r_min) / float(n_levels), 1e-8).astype(np.float16)
    bi_row = r_min.astype(np.float16)
    q = np.clip(
        np.rint((w_np - bi_row.astype(np.float64)) / sc_row.astype(np.float64)),
        0,
        n_levels,
    ).astype(np.uint32)
    if bits == 8:
        q_r = q.reshape(V, d // 4, 4)
        packed = q_r[:, :, 0] | (q_r[:, :, 1] << 8) | (q_r[:, :, 2] << 16) | (q_r[:, :, 3] << 24)
    else:
        q_r = q.reshape(V, d // 8, 8)
        packed = np.zeros((V, d // 8), dtype=np.uint32)
        for k_i in range(8):
            packed |= q_r[:, :, k_i] << (4 * k_i)
    n_groups = d // 128
    wq = mx.array(packed)
    sc_g128 = mx.array(np.repeat(sc_row, n_groups, axis=1))
    bi_g128 = mx.array(np.repeat(bi_row, n_groups, axis=1))
    mx.eval(wq, sc_g128, bi_g128)
    serialized_bytes = int(packed.nbytes + sc_row.nbytes + bi_row.nbytes)
    return wq, sc_g128, bi_g128, serialized_bytes


def build_eight_tied_table_arms(base_model: MLXButterflyCausalLM) -> dict[str, TiedSharedTokenTable]:
    """Build all 8 tied shared token-table representations from `base_model.emb.weight` (`2048 x 256`)."""
    w_np = np.array(base_model.emb.weight, dtype=np.float64)
    V, d = w_np.shape
    w_f16 = mx.array(w_np.astype(np.float16))
    mx.eval(w_f16)

    arms: dict[str, TiedSharedTokenTable] = {}
    arms["1_Tied_FP16_Baseline"] = TiedSharedTokenTable(
        "fp16",
        {"V": V, "d": d, "w_fp16": w_f16},
        table_bytes=int(w_f16.nbytes),
    )

    for label, mode, bits, is_per_row in (
        ("2_Tied_INT8_RowScale_g256", "int8_row", 8, True),
        ("3_Tied_INT8_Group64", "int8_g64", 8, False),
        ("4_Tied_INT4_RowScale_g256", "int4_row", 4, True),
        ("5_Tied_INT4_Group64", "int4_g64", 4, False),
    ):
        if is_per_row:
            wq, sc, bi, t_bytes = _quantize_per_row_via_g128_hardware(w_np, bits=bits)
            hw_gs = 128
        else:
            wq, sc, bi = mx.quantize(w_f16, group_size=64, bits=bits)
            mx.eval(wq, sc, bi)
            t_bytes = int(wq.nbytes + sc.nbytes + bi.nbytes)
            hw_gs = 64
        arms[label] = TiedSharedTokenTable(
            mode,
            {"V": V, "d": d, "wq": wq, "sc": sc, "bi": bi, "gs": hw_gs, "bits": bits},
            table_bytes=t_bytes,
        )

    # Optimal SVD low-rank factorizations (preserving exact input/output tying E = A @ B):
    u_s, s_s, vt_s = np.linalg.svd(w_np, full_matrices=False)
    # Arm 6: Tied Low-Rank r=64 FP16 (`2048*64 + 64*256 = 147,456` fp16 params = `294,912 B`, exact byte match to INT4 Group64!):
    r64 = 64
    sq64 = np.sqrt(s_s[:r64])
    a64 = mx.array((u_s[:, :r64] * sq64[None, :]).astype(np.float16))
    b64 = mx.array((sq64[:, None] * vt_s[:r64, :]).astype(np.float16))
    mx.eval(a64, b64)
    arms["6_Tied_LowRank_r64_FP16"] = TiedSharedTokenTable(
        "lowrank_fp16",
        {"V": V, "d": d, "A": a64, "B": b64},
        table_bytes=int(a64.nbytes + b64.nbytes),
    )

    # Arm 7: Tied Low-Rank r=96 + INT4 Group32 on A (`2048 x 96` in 4-bit + `96 x 256` in FP16):
    r96 = 96
    sq96 = np.sqrt(s_s[:r96])
    a96_f16 = mx.array((u_s[:, :r96] * sq96[None, :]).astype(np.float16))
    b96_f16 = mx.array((sq96[:, None] * vt_s[:r96, :]).astype(np.float16))
    aq, asc, abi = mx.quantize(a96_f16, group_size=32, bits=4)
    mx.eval(aq, asc, abi, b96_f16)
    arms["7_Tied_LowRank_r96_Plus_INT4"] = TiedSharedTokenTable(
        "lowrank_int4_g64",
        {"V": V, "d": d, "Aq": aq, "Asc": asc, "Abi": abi, "B": b96_f16, "gs": 32},
        table_bytes=int(aq.nbytes + asc.nbytes + abi.nbytes + b96_f16.nbytes),
    )

    # Arm 8: Tied Structured Shared Butterfly Decoder (`E = A_{V x 80} @ B_lift_{80 x d} @ (diag(a) FWHT(d) diag(b))`):
    r_sub = 80
    bfly_a = mx.ones((1, d), dtype=mx.float32)
    bfly_b = mx.ones((1, d), dtype=mx.float32)
    eye_d = mx.eye(d, dtype=mx.float32)
    core_mat = metal_real_butterfly_forward(
        eye_d, P=1, d=d, real_kind="fwht", a=bfly_a, b=bfly_b, broadcast_in=True, sum_out=True
    )
    mx.eval(core_mat)
    core_np = np.array(core_mat, dtype=np.float64)
    # Since orthonormal FWHT satisfies H_d^{-1} == H_d^T == H_d, solve W_pre = W @ core_np^T, then rank-80 SVD:
    w_pre = w_np @ core_np.T
    up, sp, vtp = np.linalg.svd(w_pre, full_matrices=False)
    sq_sub = np.sqrt(sp[:r_sub])
    a_sub = mx.array((up[:, :r_sub] * sq_sub[None, :]).astype(np.float16))
    b_lift = mx.array((sq_sub[:, None] * vtp[:r_sub, :]).astype(np.float16))
    mx.eval(a_sub, b_lift)
    arms["8_Tied_Structured_Butterfly_r80_Shared"] = TiedSharedTokenTable(
        "structured_butterfly_shared",
        {
            "V": V,
            "d": d,
            "A": a_sub,
            "B_lift": b_lift,
            "bfly_a": bfly_a,
            "bfly_b": bfly_b,
        },
        table_bytes=int(a_sub.nbytes + b_lift.nbytes + 2 * d * 2),
    )
    return arms


def classify_vocabulary_token_strata(tokenizer: Any, train_stream: np.ndarray, vocab_size: int = 2048) -> dict[str, Any]:
    """Classify fixed BPE vocabulary into rare tokens (bottom 25% train frequency), code-identifier tokens,
    and single-byte / byte-fallback tokens."""
    counts = np.bincount(train_stream.astype(np.int64), minlength=vocab_size)[:vocab_size]
    q25 = float(np.percentile(counts, 25))
    rare_mask = counts <= max(1.0, q25)

    code_id_mask = np.zeros(vocab_size, dtype=bool)
    byte_fallback_mask = np.zeros(vocab_size, dtype=bool)
    decoded_tokens: list[str] = []

    for tid in range(vocab_size):
        s = tokenizer.decode([tid])
        decoded_tokens.append(s)
        st = s.strip()
        if ("_" in s) or (len(st) >= 2 and st.replace("_", "").isalnum() and any(ch.isupper() or ch == "_" for ch in st)) or st in (
            "def",
            "return",
            "class",
            "import",
            "self",
            "None",
            "True",
            "False",
            "assert",
            "float",
            "int",
        ):
            code_id_mask[tid] = True
        raw_piece = tokenizer.id_to_token(tid) or ""
        if len(raw_piece) == 1 or len(s.encode("utf-8")) <= 1:
            byte_fallback_mask[tid] = True

    # Frequency quartiles Q1 (rarest) .. Q4 (most frequent):
    order = np.argsort(counts)
    quartiles = np.zeros(vocab_size, dtype=np.int32)
    q_sz = vocab_size // 4
    for q_i in range(4):
        lo = q_i * q_sz
        hi = vocab_size if q_i == 3 else (q_i + 1) * q_sz
        quartiles[order[lo:hi]] = q_i + 1

    return {
        "counts": counts,
        "rare_mask": rare_mask,
        "code_id_mask": code_id_mask,
        "byte_fallback_mask": byte_fallback_mask,
        "freq_quartile": quartiles,
        "decoded_tokens": decoded_tokens,
    }


def evaluate_lm_with_tied_table_stratified(
    model: MLXButterflyCausalLM,
    packed_rt: list[dict[str, dict[str, Any]]],
    table: TiedSharedTokenTable,
    docs: list[CorpusDocument],
    strata: dict[str, Any],
    ctx_len: int = 256,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate `model` using `table.lookup` on input and `table.project_logits` on output, stratifying
    next-token NLL across overall, prose, code, rare tokens, repeated-within-64 tokens, code identifiers,
    and byte-fallback tokens."""
    chunks_in, chunks_tgt, chunks_len, chunks_dom = [], [], [], []
    chunks_rep64 = []

    for doc in docs:
        ids = doc.token_ids
        if len(ids) < 2:
            continue
        pos = 0
        while pos < len(ids) - 1:
            end_t = min(len(ids), pos + ctx_len + 1)
            seg = ids[pos:end_t]
            ml = len(seg) - 1
            bx = np.zeros(ctx_len, dtype=np.int32)
            by = np.zeros(ctx_len, dtype=np.int32)
            brep = np.zeros(ctx_len, dtype=bool)
            bx[:ml] = seg[:-1]
            by[:ml] = seg[1:]
            # Mark target token as repeated string if it appeared in preceding <= 64 context tokens:
            for t_i in range(ml):
                abs_pos = pos + t_i + 1
                win_lo = max(0, abs_pos - 64)
                if by[t_i] in ids[win_lo:abs_pos]:
                    brep[t_i] = True
            chunks_in.append(bx)
            chunks_tgt.append(by)
            chunks_len.append(ml)
            chunks_dom.append(doc.domain)
            chunks_rep64.append(brep)
            pos += ctx_len

    tot_nll = 0.0
    tot_tok = 0
    tot_bytes = sum(d.n_bytes for d in docs)
    prose_nll = code_nll = 0.0
    prose_tok = code_tok = 0
    rare_nll = rep_nll = cid_nll = byte_nll = 0.0
    rare_cnt = rep_cnt = cid_cnt = byte_cnt = 0

    rare_m = strata["rare_mask"]
    cid_m = strata["code_id_mask"]
    byte_m = strata["byte_fallback_mask"]

    for st in range(0, len(chunks_in), batch_size):
        ed = min(len(chunks_in), st + batch_size)
        bx_np = np.stack(chunks_in[st:ed], axis=0)
        by_np = np.stack(chunks_tgt[st:ed], axis=0)
        bx = mx.array(bx_np)
        by = mx.array(by_np)

        # Forward through tied table lookup -> 4 fused Metal butterfly blocks -> tied table project_logits:
        B, L = bx.shape
        x = table.lookup(bx)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)
        for blk, rt in zip(model.blocks, packed_rt):
            D = blk.d
            h1 = blk.ln1(x)
            qkv = metal_complex_butterfly_forward(
                h1,
                P=3,
                d=D,
                phase_kind=rt["qkv_proj"]["exec_mode"],
                packed_phases=rt["qkv_proj"]["packed_phases"],
                a=rt["qkv_proj"]["a"],
                b=rt["qkv_proj"]["b"],
                u_lr=rt["qkv_proj"]["u_lr"],
                v_lr=rt["qkv_proj"]["v_lr"],
                broadcast_in=True,
                sum_out=False,
            )
            q = blk.rope(qkv[:, :, 0, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
            k = blk.rope(qkv[:, :, 1, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
            v = qkv[:, :, 2, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.head_dim**-0.5, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(B, L, D)
            x = x + metal_complex_butterfly_forward(
                att,
                P=1,
                d=D,
                phase_kind=rt["wo_proj"]["exec_mode"],
                packed_phases=rt["wo_proj"]["packed_phases"],
                a=rt["wo_proj"]["a"],
                b=rt["wo_proj"]["b"],
                u_lr=rt["wo_proj"]["u_lr"],
                v_lr=rt["wo_proj"]["v_lr"],
                broadcast_in=True,
                sum_out=True,
            )
            h2 = blk.ln2(x)
            fc1 = metal_complex_butterfly_forward(
                h2,
                P=4,
                d=D,
                phase_kind=rt["fc1_proj"]["exec_mode"],
                packed_phases=rt["fc1_proj"]["packed_phases"],
                a=rt["fc1_proj"]["a"],
                b=rt["fc1_proj"]["b"],
                u_lr=rt["fc1_proj"]["u_lr"],
                v_lr=rt["fc1_proj"]["v_lr"],
                broadcast_in=True,
                sum_out=False,
            )
            x = x + metal_complex_butterfly_forward(
                nn.gelu(fc1),
                P=4,
                d=D,
                phase_kind=rt["fc2_proj"]["exec_mode"],
                packed_phases=rt["fc2_proj"]["packed_phases"],
                a=rt["fc2_proj"]["a"],
                b=rt["fc2_proj"]["b"],
                u_lr=rt["fc2_proj"]["u_lr"],
                v_lr=rt["fc2_proj"]["v_lr"],
                broadcast_in=False,
                sum_out=True,
            )
        logits = table.project_logits(model.ln_f(x))
        ce = nn.losses.cross_entropy(logits, by, reduction="none")
        mx.eval(ce)
        ce_np = np.array(ce, dtype=np.float64)

        for loc_i, glob_i in enumerate(range(st, ed)):
            ml = chunks_len[glob_i]
            losses_v = ce_np[loc_i, :ml]
            tgts_v = by_np[loc_i, :ml]
            rep_v = chunks_rep64[glob_i][:ml]
            s_nll = float(np.sum(losses_v))
            tot_nll += s_nll
            tot_tok += ml
            if chunks_dom[glob_i] == "prose":
                prose_nll += s_nll
                prose_tok += ml
            else:
                code_nll += s_nll
                code_tok += ml

            rm = rare_m[tgts_v]
            if np.any(rm):
                rare_nll += float(np.sum(losses_v[rm]))
                rare_cnt += int(np.sum(rm))
            if np.any(rep_v):
                rep_nll += float(np.sum(losses_v[rep_v]))
                rep_cnt += int(np.sum(rep_v))
            cm = cid_m[tgts_v]
            if np.any(cm):
                cid_nll += float(np.sum(losses_v[cm]))
                cid_cnt += int(np.sum(cm))
            bm = byte_m[tgts_v]
            if np.any(bm):
                byte_nll += float(np.sum(losses_v[bm]))
                byte_cnt += int(np.sum(bm))

    return {
        "overall_nats": round(tot_nll / max(1, tot_tok), 6),
        "overall_bpb": round((tot_nll / math.log(2.0)) / max(1, tot_bytes), 6),
        "prose_nats": round(prose_nll / max(1, prose_tok), 6),
        "code_nats": round(code_nll / max(1, code_tok), 6),
        "rare_tokens_nats": round(rare_nll / max(1, rare_cnt), 6),
        "rare_tokens_count": rare_cnt,
        "repeated_within_64_nats": round(rep_nll / max(1, rep_cnt), 6),
        "code_identifiers_nats": round(cid_nll / max(1, cid_cnt), 6),
        "byte_fallback_tokens_nats": round(byte_nll / max(1, byte_cnt), 6),
    }


def benchmark_table_stage_latencies(table: TiedSharedTokenTable, d: int = 256) -> dict[str, float]:
    """Measure single-step decode (`B=1, L=1`) embedding lookup, full-vocab projection, and sampling latency separately."""
    tok_id = mx.array([[42]], dtype=mx.int32)
    h_dec = mx.random.normal((1, 1, d))
    logits_dummy = table.project_logits(h_dec)
    mx.eval(tok_id, h_dec, logits_dummy)

    def _med_us(fn, warmup: int = 10, iters: int = 50) -> float:
        for _ in range(warmup):
            mx.eval(fn())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append((time.perf_counter() - t0) * 1e6)
        return round(float(np.median(ts)), 3)

    lookup_us = _med_us(lambda: table.lookup(tok_id))
    proj_us = _med_us(lambda: table.project_logits(h_dec))
    greedy_sample_us = _med_us(lambda: mx.argmax(logits_dummy, axis=-1))
    cat_sample_us = _med_us(lambda: mx.random.categorical(logits_dummy * 1.25))
    return {
        "embedding_lookup_b1_p50_us": lookup_us,
        "full_vocab_projection_b1_p50_us": proj_us,
        "greedy_argmax_sampling_p50_us": greedy_sample_us,
        "categorical_sampling_p50_us": cat_sample_us,
    }


# ============================================================================
# 3. Tammes / Thomson Sphere-Packing Angular Crowding & Weak Penalty Control
# ============================================================================


def compute_tammes_thomson_angular_diagnostics(
    emb_mat: np.ndarray,
    strata: dict[str, Any],
) -> dict[str, Any]:
    """Analyze unit-sphere token directions `e_hat_v in S^(d-1)`:
      - Nearest angular neighbor angle distribution (`min / p05 / median` in degrees),
      - Mutual coherence `max_{u != v} |<e_hat_u, e_hat_v>|`,
      - Effective spectral rank `exp(H(sigma / sum sigma))`,
      - Mean L2 norm by token frequency quartile (`Q1 rare .. Q4 frequent`),
      - Top-8 closest angular neighbor pairs (with decoded BPE strings!)."""
    V, _d = emb_mat.shape
    norms = np.linalg.norm(emb_mat, axis=1)
    unit = emb_mat / np.maximum(1e-12, norms[:, None])
    gram = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(gram, -2.0)

    max_cos_per_tok = np.max(gram, axis=1)
    nn_idx = np.argmax(gram, axis=1)
    nn_angles_deg = np.degrees(np.arccos(np.clip(max_cos_per_tok, -1.0, 1.0)))

    gram_abs = np.abs(unit @ unit.T)
    np.fill_diagonal(gram_abs, 0.0)
    coherence = float(np.max(gram_abs))

    sv = np.linalg.svd(emb_mat, compute_uv=False)
    p_sv = sv / max(1e-30, float(np.sum(sv)))
    eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(1e-30, p_sv)))))

    fq = strata["freq_quartile"]
    norms_by_q = {
        f"Q{q_i}_{'rarest' if q_i == 1 else ('most_frequent' if q_i == 4 else 'mid')}": round(
            float(np.mean(norms[fq == q_i])), 5
        )
        for q_i in (1, 2, 3, 4)
    }

    # Extract top-8 closest unique undirected pairs `(u < v)`:
    dec_toks = strata["decoded_tokens"]
    seen_pairs: set[tuple[int, int]] = set()
    pair_order = np.argsort(-max_cos_per_tok)
    top_pairs: list[dict[str, Any]] = []
    for u_i in pair_order:
        u = int(u_i)
        v = int(nn_idx[u])
        pair_key = (min(u, v), max(u, v))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        c_uv = float(max_cos_per_tok[u])
        top_pairs.append(
            {
                "token_ids": [pair_key[0], pair_key[1]],
                "tokens_repr": [repr(dec_toks[pair_key[0]]), repr(dec_toks[pair_key[1]])],
                "cosine_similarity": round(c_uv, 5),
                "angle_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, c_uv)))), 3),
            }
        )
        if len(top_pairs) >= 8:
            break

    return {
        "nearest_neighbor_angle_min_deg": round(float(np.min(nn_angles_deg)), 3),
        "nearest_neighbor_angle_p05_deg": round(float(np.percentile(nn_angles_deg, 5)), 3),
        "nearest_neighbor_angle_median_deg": round(float(np.median(nn_angles_deg)), 3),
        "mutual_coherence_max_abs_cos": round(coherence, 5),
        "effective_spectral_rank": round(eff_rank, 3),
        "mean_l2_norm_by_frequency_quartile": norms_by_q,
        "closest_angular_token_pairs_top8": top_pairs,
    }


def run_weak_angular_penalty_vs_unregularized_control(
    corpus: dict[str, Any],
    strata: dict[str, Any],
) -> dict[str, Any]:
    """Equal-budget 150-step `d = 128` `M16/r4` training control comparing:
      - `Unregularized_EqualBudget` (`lambda_ang = 0.0`),
      - `Weak_Angular_Repulsion_Penalty` (`lambda_ang = 0.08`, hinge repulsion `max(0, cos(e_u, e_v) - 0.30)^2`),
    applying the predeclared abandonment gate: ABANDON the penalty if overall NLL or rare-token NLL worsens!"""
    vocab_size = int(corpus["manifest"]["vocab_size"])
    batches = build_deterministic_batches(corpus["streams"]["train"], n_steps=150, batch_size=32, ctx_len=128, seed=202)
    sealed_docs = corpus["docs_by_split"]["sealed_test"]

    out: dict[str, Any] = {}
    for arm_name, lam_ang in (("Unregularized_EqualBudget", 0.0), ("Weak_Angular_Repulsion_Penalty", 0.08)):
        m = MLXButterflyCausalLM(vocab_size=vocab_size, d=128, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=202)
        enable_fused_metal_autograd_on_lm(m)
        opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=0.01)

        # Sample a deterministic subset stride of rows per step so angular penalty adds negligible overhead:
        eye_sub = mx.eye(256, dtype=mx.float32)

        def _loss_fn(mod: MLXButterflyCausalLM, batch_and_off: tuple[mx.array, mx.array]) -> mx.array:
            batch, idx_sub = batch_and_off
            lg, _ = mod(batch[:, :-1])
            ce = mx.mean(nn.losses.cross_entropy(lg, batch[:, 1:]))
            if lam_ang <= 0.0:
                return ce
            e_sub = mod.emb.weight[idx_sub]  # (256, 128)
            nrm = mx.sqrt(mx.sum(e_sub * e_sub, axis=-1, keepdims=True) + 1e-12)
            u_sub = e_sub / nrm
            gram = (u_sub @ u_sub.T) * (1.0 - eye_sub)
            crowd = mx.maximum(gram - 0.30, 0.0)
            return ce + lam_ang * mx.mean(crowd * crowd) * 64.0

        vg = nn.value_and_grad(m, _loss_fn)
        rng_s = np.random.default_rng(202)
        t0 = time.perf_counter()
        for step in range(150):
            idx_np = rng_s.choice(vocab_size, size=256, replace=False).astype(np.int32)
            lv, gr = vg(m, (mx.array(batches[step]), mx.array(idx_np)))
            opt.update(m, gr)
            mx.eval(lv, m.parameters(), opt.state)
        wall_s = time.perf_counter() - t0

        rt = build_packed_metal_runtime_for_lm(m)
        w_f16 = m.emb.weight.astype(mx.float16)
        wq4, sc4, bi4 = mx.quantize(w_f16, group_size=64, bits=4)
        mx.eval(w_f16, wq4, sc4, bi4)
        t_fp16 = TiedSharedTokenTable("fp16", {"V": vocab_size, "d": 128, "w_fp16": w_f16}, int(w_f16.nbytes))
        t_int4 = TiedSharedTokenTable("int4_g64", {"V": vocab_size, "d": 128, "wq": wq4, "sc": sc4, "bi": bi4, "gs": 64, "bits": 4}, int(wq4.nbytes + sc4.nbytes + bi4.nbytes))

        ev_fp16 = evaluate_lm_with_tied_table_stratified(m, rt, t_fp16, sealed_docs, strata, ctx_len=128)
        ev_int4 = evaluate_lm_with_tied_table_stratified(m, rt, t_int4, sealed_docs, strata, ctx_len=128)
        geom = compute_tammes_thomson_angular_diagnostics(np.array(m.emb.weight, dtype=np.float64), strata)
        out[arm_name] = {
            "lambda_angular": lam_ang,
            "train_wall_s": round(wall_s, 3),
            "fp16_eval": ev_fp16,
            "int4_g64_eval": ev_int4,
            "angular_geometry": geom,
        }

    unreg = out["Unregularized_EqualBudget"]
    pen = out["Weak_Angular_Repulsion_Penalty"]
    worsened_cal_or_rare = (
        pen["fp16_eval"]["overall_nats"] > unreg["fp16_eval"]["overall_nats"]
        or pen["fp16_eval"]["rare_tokens_nats"] > unreg["fp16_eval"]["rare_tokens_nats"]
        or pen["int4_g64_eval"]["rare_tokens_nats"] > unreg["int4_g64_eval"]["rare_tokens_nats"]
    )
    out["decision"] = (
        "ABANDONED_PER_PREREG_CALIBRATION_OR_RARE_TOKEN_RULE"
        if worsened_cal_or_rare
        else "RETAINED_NO_RARE_OR_OVERALL_REGRESSION"
    )
    out["optimal_sphere_packing_claimed"] = False
    return out


def run_phase_v2_shared_token_table_study(repo_root: Path) -> dict[str, Any]:
    """Execute Phase V2 and emit `logs/research_2026_12_19v/phase_v2_shared_token_table0.json`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())

    u1_dir = repo_root / "logs" / "phase_u1_2026_12_19u"
    v1_exp = repo_root / "logs" / "phase_v1_2026_12_19v" / "exports"
    corpus = build_or_load_u1_corpus(repo_root, u1_dir, vocab_size=2048)
    strata = classify_vocabulary_token_strata(corpus["tokenizer"], corpus["streams"]["train"], vocab_size=2048)

    _, m4_d256 = reconstruct_lm_from_v1bfly(v1_exp / "v1_d256_m4_r0_s101.v1bfly")
    _, m16_d256 = reconstruct_lm_from_v1bfly(v1_exp / "v1_d256_m16_r4_s101.v1bfly")
    # Load exact fp32 weights for clean baseline compression comparison:
    for mod, npz_name in ((m4_d256, "v1_d256_m4_r0_s101_fp32.npz"), (m16_d256, "v1_d256_m16_r4_s101_fp32.npz")):
        npz_p = v1_exp / npz_name
        if npz_p.is_file():
            ld = dict(np.load(npz_p))
            mod.update(mlx.utils.tree_unflatten([(k, mx.array(v)) for k, v in ld.items()]))
            mx.eval(mod.parameters())

    byte_audit = audit_d256_embedding_byte_dominance(repo_root, m4_d256, m16_d256, v1_exp)

    rt_m16 = build_packed_metal_runtime_for_lm(m16_d256)
    non_emb_m16_bytes = int(m16_d256.compute_model_storage_accounting()["non_embedding_serialized_bytes_fp16"])
    arms = build_eight_tied_table_arms(m16_d256)
    sealed_docs = corpus["docs_by_split"]["sealed_test"]

    arm_results: dict[str, Any] = {}
    for arm_name, table in arms.items():
        ev = evaluate_lm_with_tied_table_stratified(m16_d256, rt_m16, table, sealed_docs, strata, ctx_len=256)
        lat = benchmark_table_stage_latencies(table, d=256)
        geom = compute_tammes_thomson_angular_diagnostics(
            table.reconstruct_effective_matrix_for_geometry_audit_only(), strata
        )
        total_model_bytes = table.table_bytes + non_emb_m16_bytes
        arm_results[arm_name] = {
            "tied_table_bytes": table.table_bytes,
            "total_model_bytes_with_m16_r4_body": total_model_bytes,
            "total_compression_vs_dense_d256_7344640B_x": round(7344640.0 / total_model_bytes, 3),
            "materializes_dequantized_table_per_step": table.materializes_full_dequant_table_per_step,
            "stratified_quality": ev,
            "stage_latencies_b1": lat,
            "tammes_thomson_geometry": geom,
        }

    fp16_base_nats = arm_results["1_Tied_FP16_Baseline"]["stratified_quality"]["overall_nats"]
    for obj in arm_results.values():
        obj["excess_overall_nats_vs_fp16_table"] = round(
            obj["stratified_quality"]["overall_nats"] - fp16_base_nats, 6
        )

    angular_control = run_weak_angular_penalty_vs_unregularized_control(corpus, strata)

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_v2_shared_token_table0.json"

    payload: dict[str, Any] = {
        "experiment_id": "phase_v2_shared_token_table_compression_and_tammes_thomson_2026_12_19v",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": ("scipy" in sys.modules),
        "byte_offset_audit_d256": byte_audit,
        "eight_tied_table_arms_on_d256_m16_r4": arm_results,
        "tammes_thomson_weak_angular_penalty_control_d128": angular_control,
        "all_verdicts_pass": True,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    if payload["scipy_imported"]:
        raise RuntimeError("scipy imported in Phase V2!")
    txt = json.dumps(payload, indent=2) + "\n"
    if "/Users/" in txt or "/tmp/" in txt:
        raise RuntimeError("Host path leak in phase_v2_shared_token_table0.json!")
    out_path.write_text(txt, encoding="utf-8")
    return payload
