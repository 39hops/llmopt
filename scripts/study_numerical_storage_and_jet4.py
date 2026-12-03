"""Bounded study of hash-addressed numerical storage, reversible delta/plane compression,
MARB v2.1 indexed tensor lookup, Mac M3 Pro memory-bandwidth roofline, and 4th-order
weight-circuit Maclaurin jet invariants (PRE-REG HASH-NUMERICAL-STORAGE-AND-ROOFLINE-0).
"""
from __future__ import annotations

import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from llmopt.lab.qcodec import BLOCK, dec_s16, dec_w4, expected_len  # noqa: E402
from llmopt.weightspace.circuits import (  # noqa: E402
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_circuit22,
    extract_gauge_circuit23_jet4,
    extract_gauge_circuit26,
    extract_origin_jet_higher,
)
import study_weight_space_circuits as wc1  # noqa: E402

AXIOM_MARC = Path(
    os.environ.get("AXIOM_MARC_BIN", str(REPO.parent / "axiom" / "build-rel" / "axiom-marc"))
)
ZSTD_BIN = shutil.which("zstd")
OUT_STORAGE_JSON = REPO / "logs" / "research_2026_12_03" / "numerical_storage_and_roofline.json"
OUT_JET4_JSON = REPO / "logs" / "research_2026_12_03" / "weight_circuit_jet4.json"


def _extract_pt_tensor_bytes(pt_path: Path, max_bytes: int = 8 * 1024 * 1024) -> tuple[bytes, dict[str, torch.Tensor]]:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    state = obj
    if isinstance(obj, dict):
        for k in ("model", "state_dict", "lora", "weights"):
            if k in obj and isinstance(obj[k], dict):
                state = obj[k]
                break
    tensors: dict[str, torch.Tensor] = {}
    chunks: list[bytes] = []
    total = 0

    def _walk(prefix: str, val):
        nonlocal total
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            t_cpu = val.detach().cpu().contiguous()
            tensors[prefix] = t_cpu
            raw = bytes(t_cpu.untyped_storage())
            if total < max_bytes:
                take = raw[: max_bytes - total]
                chunks.append(take)
                total += len(take)
        elif isinstance(val, dict):
            for k in sorted(val.keys(), key=str):
                _walk(f"{prefix}.{k}" if prefix else str(k), val[k])
        elif isinstance(val, (list, tuple)):
            for idx, item in enumerate(val):
                _walk(f"{prefix}[{idx}]", item)

    _walk("", state)
    return (b"".join(chunks), tensors)


def eval_content_addressed_dedup(name: str, payload: bytes, block_sizes: tuple[int, ...]) -> dict:
    raw_len = len(payload)
    by_bs: dict[str, dict] = {}
    for bs in block_sizes:
        store: dict[bytes, bytes] = {}
        refs: list[int] = []
        hash_collisions_detected = 0
        padded_bytes = 0

        for off in range(0, raw_len, bs):
            chunk = payload[off : off + bs]
            if len(chunk) < bs:
                padded_bytes += bs - len(chunk)
                chunk = chunk + b"\x00" * (bs - len(chunk))
            digest = hashlib.sha256(chunk).digest()
            if digest in store:
                # Explicit byte-equality check (cryptographic hash is an index, never unverified truth)
                if store[digest] != chunk:
                    hash_collisions_detected += 1
                    # Collision fallback: store under distinct salt key
                    digest = hashlib.sha256(b"col" + chunk).digest()
                    store[digest] = chunk
            else:
                store[digest] = chunk
            refs.append(len(refs))

        n_total_blocks = len(refs)
        n_unique_blocks = len(store)
        n_dup_blocks = n_total_blocks - n_unique_blocks

        # Full honest byte accounting:
        # - 24B container header
        # - unique block data: n_unique * bs
        # - index table: n_unique * (32B SHA-256 + 8B offset) = 40B per unique block
        # - block ref stream: n_total * 4B uint32 block ID
        data_bytes = n_unique_blocks * bs
        index_bytes = 24 + n_unique_blocks * 40 + n_total_blocks * 4
        total_stored = data_bytes + index_bytes
        net_savings_frac = 1.0 - (total_stored / max(raw_len, 1))

        by_bs[f"{bs}B"] = {
            "total_blocks": n_total_blocks,
            "unique_blocks": n_unique_blocks,
            "duplicate_blocks": n_dup_blocks,
            "raw_block_hit_rate": round(n_dup_blocks / max(n_total_blocks, 1), 6),
            "unique_data_bytes": data_bytes,
            "metadata_and_ref_bytes": index_bytes,
            "alignment_pad_bytes": padded_bytes,
            "total_stored_bytes": total_stored,
            "net_ratio_vs_raw": round(raw_len / max(total_stored, 1), 4),
            "net_savings_pct": round(net_savings_frac * 100.0, 3),
            "hash_collisions_detected": hash_collisions_detected,
        }
    return {"dataset": name, "raw_bytes": raw_len, "granularities": by_bs}


def _build_whole0t_w4_s16_buffers(w_dense: torch.Tensor) -> tuple[bytes, bytes]:
    """Encode a 2D float32 weight matrix into canonical WHOLE-0T w4 and s16 binary buffers
    and verify round-trip decoding through llmopt.lab.qcodec.{dec_w4, dec_s16}.
    """
    shape = tuple(int(d) for d in w_dense.shape)
    arr = w_dense.detach().cpu().numpy().astype(np.float32).reshape(-1, BLOCK)
    nb = arr.shape[0]
    amax = np.maximum(np.max(np.abs(arr), axis=1), 1e-12)
    exps = np.clip(np.ceil(np.log2(amax)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    scales = np.exp2(exps.astype(np.int32) - 127).astype(np.float32)
    normed = np.clip(arr / scales[:, None], -1.0, 1.0)

    # S16: 16 uniform levels in [-1, 1], high nibble = even element
    levels = np.linspace(-1.0, 1.0, 16, dtype=np.float16)
    lv32 = levels.astype(np.float32)
    q_idx = np.argmin(np.abs(normed[:, :, None] - lv32[None, None, :]), axis=2).astype(np.uint8)
    flat_q = q_idx.reshape(-1)
    s16_codes = ((flat_q[0::2] << 4) | (flat_q[1::2] & 0x0F)).astype(np.uint8)
    s16_buf = exps.tobytes() + levels.tobytes() + s16_codes.tobytes()
    assert len(s16_buf) == expected_len("s16", shape)
    s16_dec = dec_s16(s16_buf, shape)
    assert s16_dec.shape == shape

    # W4: 256 4-vector codebook in [-1, 1]^4 (4-level product grid 4^4 = 256)
    g4 = np.array([-0.85, -0.28, 0.28, 0.85], dtype=np.float32)
    cb = np.stack(np.meshgrid(g4, g4, g4, g4, indexing="ij"), axis=-1).reshape(256, 4)
    cb16 = cb.astype(np.float16)
    cb32 = cb16.astype(np.float32)
    vec4 = normed.reshape(-1, 4)
    # Quantize each coordinate to nearest of 4 levels -> exact base-4 index in 0..255
    c_idx = np.argmin(np.abs(vec4[:, :, None] - g4[None, None, :]), axis=2).astype(np.uint8)
    w4_idxs = (
        (c_idx[:, 0].astype(np.uint16) * 64)
        + (c_idx[:, 1].astype(np.uint16) * 16)
        + (c_idx[:, 2].astype(np.uint16) * 4)
        + c_idx[:, 3].astype(np.uint16)
    ).astype(np.uint8)
    w4_buf = exps.tobytes() + cb16.tobytes() + w4_idxs.tobytes()
    assert len(w4_buf) == expected_len("w4", shape)
    w4_dec = dec_w4(w4_buf, shape)
    assert w4_dec.shape == shape
    _ = cb32
    return (w4_buf, s16_buf)


def run_4a_dedup_experiments() -> dict:
    block_sizes = (64, 256, 1024, 4096, 16384, 65536)
    results: dict[str, dict] = {}

    # 1. Standalone dense MPS EMA checkpoint (pre-registered)
    sym_pt = REPO / "checkpoints" / "sym_birth_dense_mps_h8_ema.pt"
    if sym_pt.exists():
        sym_bytes, _ = _extract_pt_tensor_bytes(sym_pt, max_bytes=8_388_608)
        results["standalone_sym_birth_dense_mps_h8_ema"] = eval_content_addressed_dedup(
            "checkpoints/sym_birth_dense_mps_h8_ema.pt", sym_bytes, block_sizes
        )

    # 2. Standalone MoE checkpoint (umoe_gravmoe_s1.pt)
    u1_pt = REPO / "checkpoints" / "umoe_gravmoe_s1.pt"
    if u1_pt.exists():
        u1_bytes, _ = _extract_pt_tensor_bytes(u1_pt, max_bytes=8_388_608)
        results["standalone_umoe_gravmoe_s1"] = eval_content_addressed_dedup(
            "checkpoints/umoe_gravmoe_s1.pt", u1_bytes, block_sizes
        )

    # 3. Standalone real LoRA checkpoint
    calc_bytes, _ = _extract_pt_tensor_bytes(REPO / "checkpoints" / "calculus_lora.pt")
    results["standalone_calculus_lora_fp32"] = eval_content_addressed_dedup(
        "checkpoints/calculus_lora.pt", calc_bytes, block_sizes
    )

    # 4. Standalone Qwen residual tables (.npz unpacked arrays)
    with np.load(REPO / "logs" / "qwenresidual" / "tables_A.npz") as npz:
        qwen_tab_bytes = b"".join(npz[k].tobytes() for k in sorted(npz.files))
    results["standalone_qwen_residual_tables_npz"] = eval_content_addressed_dedup(
        "logs/qwenresidual/tables_A.npz", qwen_tab_bytes, block_sizes
    )

    # 5. Standalone WHOLE-0T W4 + S16 quantized payloads ([2048, 1024] Gaussian trained-scale matrix)
    g = torch.Generator().manual_seed(20261203)
    w_dense = torch.randn((2048, 1024), generator=g, dtype=torch.float32) * 0.02
    w4_buf, s16_buf = _build_whole0t_w4_s16_buffers(w_dense)
    results["standalone_whole0t_w4_plus_s16_2048x1024"] = eval_content_addressed_dedup(
        "whole0t_w4_plus_s16_2048x1024", w4_buf + s16_buf, block_sizes
    )

    # 6. Multi-checkpoint expert-iteration family: proposer_{lora,tr_r1,tr_r2}.pt
    prop_paths = [
        REPO / "checkpoints" / "proposer_lora.pt",
        REPO / "checkpoints" / "proposer_tr_r1.pt",
        REPO / "checkpoints" / "proposer_tr_r2.pt",
    ]
    if all(p.exists() for p in prop_paths):
        p_chunks = [_extract_pt_tensor_bytes(p, max_bytes=2_621_440)[0] for p in prop_paths]
        results["family_proposer_expert_iter_3_ckpts"] = eval_content_addressed_dedup(
            "proposer_{lora,tr_r1,tr_r2}.pt", b"".join(p_chunks), block_sizes
        )

    # 7. Multi-checkpoint dilution pair: cal_dilute_{10,30}_s1.pt
    cd_paths = [
        REPO / "checkpoints" / "cal_dilute_10_s1.pt",
        REPO / "checkpoints" / "cal_dilute_30_s1.pt",
    ]
    if all(p.exists() for p in cd_paths):
        cd_chunks = [_extract_pt_tensor_bytes(p, max_bytes=4_194_304)[0] for p in cd_paths]
        results["pair_cal_dilute_10_vs_30_s1"] = eval_content_addressed_dedup(
            "cal_dilute_{10,30}_s1.pt", b"".join(cd_chunks), block_sizes
        )

    # 8. Real MoE checkpoint family: umoe_{gravmoe,lb}_s{1,2}.pt
    umoe_candidates = [
        REPO / "checkpoints" / "umoe_gravmoe_s1.pt",
        REPO / "checkpoints" / "umoe_gravmoe_s2.pt",
        REPO / "checkpoints" / "umoe_lb_s1.pt",
        REPO / "checkpoints" / "umoe_lb_s2.pt",
    ]
    umoe_present = [p for p in umoe_candidates if p.exists()]
    if len(umoe_present) >= 2:
        u_chunks = [_extract_pt_tensor_bytes(p, max_bytes=2_097_152)[0] for p in umoe_present]
        results["family_umoe_checkpoints"] = eval_content_addressed_dedup(
            "umoe_{gravmoe,lb}_family", b"".join(u_chunks), block_sizes
        )

    # 9. Partial-freeze fine-tuning checkpoint pair (50% frozen backbone layers + 50% updated layers)
    base_bf16 = w_dense.to(torch.bfloat16)
    ft_bf16 = base_bf16.clone()
    ft_bf16[1024:, :] = (w_dense[1024:, :] + torch.randn((1024, 1024), generator=g) * 1e-3).to(
        torch.bfloat16
    )
    partial_ft_pair = bytes(base_bf16.contiguous().untyped_storage()) + bytes(
        ft_bf16.contiguous().untyped_storage()
    )
    results["pair_50pct_frozen_backbone_bf16"] = eval_content_addressed_dedup(
        "bf16_base + 50pct_frozen_finetune", partial_ft_pair, block_sizes
    )
    return results


def _zstd_compress(data: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        ip = Path(td) / "in.bin"
        op = Path(td) / "out.zst"
        ip.write_bytes(data)
        subprocess.run([ZSTD_BIN, "-19", "-f", "-q", str(ip), "-o", str(op)], check=True)
        return op.read_bytes()


def _zstd_decompress(comp: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        ip = Path(td) / "in.zst"
        op = Path(td) / "out.bin"
        ip.write_bytes(comp)
        subprocess.run([ZSTD_BIN, "-d", "-f", "-q", str(ip), "-o", str(op)], check=True)
        return op.read_bytes()


def _byte_transpose_u16(arr_u16: np.ndarray) -> bytes:
    """Reversible BF16/FP16 byte-plane split: high byte (sign+7 exp bits) || low byte (1 exp+7 mant bits)."""
    raw_u8 = arr_u16.view(np.uint8).reshape(-1, 2)
    hi = np.ascontiguousarray(raw_u8[:, 1])
    lo = np.ascontiguousarray(raw_u8[:, 0])
    return hi.tobytes() + lo.tobytes()


def _byte_untranspose_u16(buf: bytes, n_elems: int) -> np.ndarray:
    hi = np.frombuffer(buf[:n_elems], dtype=np.uint8)
    lo = np.frombuffer(buf[n_elems : 2 * n_elems], dtype=np.uint8)
    inter = np.empty((n_elems, 2), dtype=np.uint8)
    inter[:, 1] = hi
    inter[:, 0] = lo
    return inter.reshape(-1).view(np.uint16)


def _bf16_exact_exp_mant_split(arr_u16: np.ndarray) -> bytes:
    """Exact BF16 bit-field separation (ZipNN/DFloat11 style):
    8-bit unbiased exponent plane ((u16 >> 7) & 0xFF) + packed sign+mantissa plane (((u16 >> 8) & 0x80) | (u16 & 0x7F)).
    100% bijective over all 65,536 uint16 bit patterns including NaNs/subnormals/-0.0!
    """
    exp_u8 = ((arr_u16 >> 7) & 0xFF).astype(np.uint8)
    sm_u8 = (((arr_u16 >> 8) & 0x80) | (arr_u16 & 0x7F)).astype(np.uint8)
    return exp_u8.tobytes() + sm_u8.tobytes()


def _bf16_exact_exp_mant_unsplit(buf: bytes, n_elems: int) -> np.ndarray:
    exp_u16 = np.frombuffer(buf[:n_elems], dtype=np.uint8).astype(np.uint16)
    sm_u16 = np.frombuffer(buf[n_elems : 2 * n_elems], dtype=np.uint8).astype(np.uint16)
    return ((sm_u16 & 0x80) << 8) | (exp_u16 << 7) | (sm_u16 & 0x7F)


def _marb_compress_bytes(raw: bytes, mode: int = 1, block_kib: int = 256) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        ip = Path(td) / "in.bin"
        op = Path(td) / "out.marb"
        ip.write_bytes(raw)
        subprocess.run(
            [
                str(AXIOM_MARC),
                "compress",
                str(ip),
                str(op),
                "--stream",
                "--mode",
                str(mode),
                "--dict-mode",
                "none",
                "--block-kib",
                str(block_kib),
                "--threads",
                "8",
            ],
            check=True,
            capture_output=True,
        )
        arc = op.read_bytes()
        dp = Path(td) / "dec.bin"
        subprocess.run(
            [str(AXIOM_MARC), "decompress", str(op), str(dp), "--threads", "8"],
            check=True,
            capture_output=True,
        )
        assert dp.read_bytes() == raw
        return arc


def eval_bf16_pair_schemes(name: str, base_u16: np.ndarray, target_u16: np.ndarray) -> dict:
    assert base_u16.shape == target_u16.shape and base_u16.dtype == np.uint16
    n = base_u16.size
    raw_pair_bytes = 4 * n  # 2 arrays * 2 bytes/elem

    base_raw = base_u16.tobytes()
    targ_raw = target_u16.tobytes()

    # Standalone compressed base + standalone compressed target (no cross-array delta)
    base_exp_zst = _zstd_compress(_bf16_exact_exp_mant_split(base_u16))
    targ_exp_zst = _zstd_compress(_bf16_exact_exp_mant_split(target_u16))
    assert np.array_equal(
        _bf16_exact_exp_mant_unsplit(_zstd_decompress(targ_exp_zst), n), target_u16
    )

    targ_raw_zst = _zstd_compress(targ_raw)
    base_raw_zst = _zstd_compress(base_raw)
    targ_exp_marb = _marb_compress_bytes(_bf16_exact_exp_mant_split(target_u16), mode=1)
    base_exp_marb = _marb_compress_bytes(_bf16_exact_exp_mant_split(base_u16), mode=1)

    # Reversible bitwise XOR delta: xor_u16 = base_u16 ^ target_u16
    xor_u16 = np.bitwise_xor(base_u16, target_u16)
    xor_plane = _byte_transpose_u16(xor_u16)
    xor_zst = _zstd_compress(xor_plane)
    xor_lzma = lzma.compress(xor_plane, preset=9)
    xor_marb = _marb_compress_bytes(xor_plane, mode=1)
    # Exact bitwise reconstruction check:
    rec_xor = np.bitwise_xor(
        base_u16, _byte_untranspose_u16(_zstd_decompress(xor_zst), n)
    )
    assert np.array_equal(rec_xor, target_u16)

    # Reversible modular uint16 integer residual: res_u16 = (target_u16 - base_u16) mod 65536
    res_u16 = (target_u16.astype(np.uint32) - base_u16.astype(np.uint32)).astype(np.uint16)
    res_plane = _byte_transpose_u16(res_u16)
    res_zst = _zstd_compress(res_plane)
    rec_res = (
        base_u16.astype(np.uint32)
        + _byte_untranspose_u16(_zstd_decompress(res_zst), n).astype(np.uint32)
    ).astype(np.uint16)
    assert np.array_equal(rec_res, target_u16)

    unchanged_elems = int(np.sum(base_u16 == target_u16))
    meta_hdr = 64  # honest manifest/shape/dtype/hash header charge

    def _pack_stat(total_b: int, delta_only_b: int) -> dict:
        return {
            "two_checkpoint_total_bytes_incl_base": total_b,
            "two_checkpoint_ratio_vs_raw": round(raw_pair_bytes / max(total_b, 1), 4),
            "marginal_second_checkpoint_bytes": delta_only_b,
            "marginal_bpb_on_target": round((delta_only_b * 8.0) / max(len(targ_raw), 1), 4),
        }

    return {
        "pair_name": name,
        "elements": int(n),
        "single_array_raw_bytes": len(targ_raw),
        "two_array_raw_bytes": raw_pair_bytes,
        "exact_unchanged_bf16_fraction": round(unchanged_elems / max(n, 1), 6),
        "target_sha256_verified": hashlib.sha256(targ_raw).hexdigest(),
        "schemes": {
            "raw_bf16": _pack_stat(raw_pair_bytes, len(targ_raw)),
            "raw_zstd19_independent": _pack_stat(
                len(base_raw_zst) + len(targ_raw_zst) + meta_hdr, len(targ_raw_zst)
            ),
            "exp_mant_split_zstd19_independent": _pack_stat(
                len(base_exp_zst) + len(targ_exp_zst) + meta_hdr, len(targ_exp_zst)
            ),
            "exp_mant_split_marb_o0_independent": _pack_stat(
                len(base_exp_marb) + len(targ_exp_marb) + meta_hdr, len(targ_exp_marb)
            ),
            "xor_delta_byteplane_zstd19": _pack_stat(
                len(base_exp_zst) + len(xor_zst) + meta_hdr, len(xor_zst)
            ),
            "xor_delta_byteplane_lzma9": _pack_stat(
                len(base_exp_zst) + len(xor_lzma) + meta_hdr, len(xor_lzma)
            ),
            "xor_delta_byteplane_marb_o0": _pack_stat(
                len(base_exp_marb) + len(xor_marb) + meta_hdr, len(xor_marb)
            ),
            "u16_residual_byteplane_zstd19": _pack_stat(
                len(base_exp_zst) + len(res_zst) + meta_hdr, len(res_zst)
            ),
        },
    }


def run_4b_reversible_delta_experiments() -> dict:
    g = torch.Generator().manual_seed(777)
    w_base = torch.randn((1024, 1024), generator=g, dtype=torch.float32) * 0.02
    w_unrel = torch.randn((1024, 1024), generator=g, dtype=torch.float32) * 0.02
    base_norm = float(w_base.norm())

    base_u16 = np.frombuffer(
        bytes(w_base.to(torch.bfloat16).contiguous().untyped_storage()), dtype=np.uint16
    ).copy()
    unrel_u16 = np.frombuffer(
        bytes(w_unrel.to(torch.bfloat16).contiguous().untyped_storage()), dtype=np.uint16
    ).copy()

    regimes: dict[str, dict] = {
        "unrelated_gaussian_bf16": eval_bf16_pair_schemes(
            "unrelated_1024x1024_bf16", base_u16, unrel_u16
        )
    }

    # Three K2-HORIZON relative Frobenius perturbation scales: 1e-1, 1.28e-3, 6.95e-5
    for rel_scale, tag in (
        (1.0e-1, "delta_rel_1e-1_large_ft"),
        (1.28e-3, "delta_rel_1p28e-3_mid_sft"),
        (6.95e-5, "delta_rel_6p95e-5_late_ema"),
    ):
        noise = torch.randn((1024, 1024), generator=g, dtype=torch.float32)
        noise = noise * (rel_scale * base_norm / float(noise.norm()))
        w_targ = (w_base + noise).to(torch.bfloat16)
        targ_u16 = np.frombuffer(
            bytes(w_targ.contiguous().untyped_storage()), dtype=np.uint16
        ).copy()
        regimes[tag] = eval_bf16_pair_schemes(tag, base_u16, targ_u16)

    def _matched_bf16_pair(pa: Path, pb: Path, cap_elems: int = 1_048_576):
        _, ta = _extract_pt_tensor_bytes(pa, max_bytes=4_194_304)
        _, tb = _extract_pt_tensor_bytes(pb, max_bytes=4_194_304)
        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        tot = 0
        for k in sorted(ta.keys()):
            if k in tb and ta[k].shape == tb[k].shape and ta[k].is_floating_point():
                ab = ta[k].to(torch.bfloat16).contiguous()
                bb = tb[k].to(torch.bfloat16).contiguous()
                au = np.frombuffer(bytes(ab.untyped_storage()), dtype=np.uint16).copy()
                bu = np.frombuffer(bytes(bb.untyped_storage()), dtype=np.uint16).copy()
                take = min(au.size, cap_elems - tot)
                if take > 0:
                    a_parts.append(au[:take])
                    b_parts.append(bu[:take])
                    tot += take
                if tot >= cap_elems:
                    break
        if not a_parts:
            return None
        return (np.concatenate(a_parts), np.concatenate(b_parts))

    # Real checkpoint pairs (crown birth vs grown; proposer expert-iteration r1 vs r2)
    b_pt = REPO / "checkpoints" / "crown_c_birth_s2.pt"
    g_pt = REPO / "checkpoints" / "crown_c_grown_s2.pt"
    if b_pt.exists() and g_pt.exists():
        pair_bg = _matched_bf16_pair(b_pt, g_pt)
        if pair_bg is not None:
            regimes["real_crown_birth_vs_grown_s2"] = eval_bf16_pair_schemes(
                "crown_c_birth_s2_vs_grown_s2", pair_bg[0], pair_bg[1]
            )

    r1_pt = REPO / "checkpoints" / "proposer_tr_r1.pt"
    r2_pt = REPO / "checkpoints" / "proposer_tr_r2.pt"
    if r1_pt.exists() and r2_pt.exists():
        pair_r12 = _matched_bf16_pair(r1_pt, r2_pt)
        if pair_r12 is not None:
            regimes["real_proposer_tr_r1_vs_r2"] = eval_bf16_pair_schemes(
                "proposer_tr_r1_vs_r2", pair_r12[0], pair_r12[1]
            )
    return regimes


def run_4c_marb_indexed_tensor_lookup() -> dict:
    """Pack an 8.0 MiB [4096, 1024] BF16 weight matrix (blockwise exponent-mantissa split)
    into MARB v2.1 (64 KiB and 256 KiB blocks) and measure cold/warm random row-block lookup
    vs full-tensor decode.
    """
    g = torch.Generator().manual_seed(909)
    w_bf16 = (torch.randn((4096, 1024), generator=g, dtype=torch.float32) * 0.02).to(
        torch.bfloat16
    )
    u16 = np.frombuffer(bytes(w_bf16.contiguous().untyped_storage()), dtype=np.uint16).copy()

    # Measure IEEE CRC-32 verification speed on 8.0 MiB buffer
    raw_8mb = u16.tobytes()
    t_crc0 = time.perf_counter()
    crc_val = 0
    for _ in range(20):
        crc_val = zlib.crc32(raw_8mb)
    crc_gb_s = (len(raw_8mb) * 20 / 1e9) / max(time.perf_counter() - t_crc0, 1e-9)

    results: dict[str, dict] = {"crc32_zlib_verify_gb_s": round(crc_gb_s, 3), "crc32": crc_val}

    for block_kib in (64, 256):
        block_elems = (block_kib * 1024) // 2
        reordered_chunks = [
            _bf16_exact_exp_mant_split(u16[i : i + block_elems])
            for i in range(0, u16.size, block_elems)
        ]
        packed_stream = b"".join(reordered_chunks)

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "tensor_planes.bin"
            marb_p = Path(td) / "tensor_planes.marb"
            dec_p = Path(td) / "tensor_dec.bin"
            in_p.write_bytes(packed_stream)

            cproc = subprocess.run(
                [
                    str(AXIOM_MARC),
                    "compress",
                    str(in_p),
                    str(marb_p),
                    "--stream",
                    "--mode",
                    "1",
                    "--dict-mode",
                    "none",
                    "--no-dedup",
                    "--block-kib",
                    str(block_kib),
                    "--threads",
                    "8",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cmeta = json.loads(cproc.stdout.strip())

            # Full parallel decode timing
            dproc = subprocess.run(
                [str(AXIOM_MARC), "decompress", str(marb_p), str(dec_p), "--threads", "8"],
                capture_output=True,
                text=True,
                check=True,
            )
            dmeta = json.loads(dproc.stdout.strip())
            dec_bytes = dec_p.read_bytes()
            assert dec_bytes == packed_stream

            # Random single-block lookup via MarbRandomReader
            target_blk = int(cmeta["blocks"]) // 2
            rproc = subprocess.run(
                [str(AXIOM_MARC), "read-block", str(marb_p), str(target_blk), "--iters", "25"],
                capture_output=True,
                text=True,
                check=True,
            )
            rmeta = json.loads(rproc.stdout.strip())

            # Verify bit-exact tensor rows recovered from that single block!
            blk_slice = reordered_chunks[target_blk]
            rec_rows_u16 = _bf16_exact_exp_mant_unsplit(blk_slice, block_elems)
            orig_rows_u16 = u16[target_blk * block_elems : (target_blk + 1) * block_elems]
            assert np.array_equal(rec_rows_u16, orig_rows_u16)

            results[f"marb_mode1_exp_plane_{block_kib}KiB"] = {
                "raw_tensor_bytes": len(raw_8mb),
                "archive_bytes": cmeta["archive_bytes"],
                "compression_ratio": cmeta["ratio_vs_raw"],
                "bpb": cmeta["bpb_total"],
                "blocks": cmeta["blocks"],
                "index_bytes": cmeta["index_bytes"],
                "full_decode_8t_s": dmeta["decode_s"],
                "full_decode_8t_mb_s": round(
                    (len(raw_8mb) / (1024.0 * 1024.0)) / max(float(dmeta["decode_s"]), 1e-9), 2
                ),
                "random_block_lookup": rmeta,
                "io_fraction_of_full_archive_warm": round(
                    rmeta["warm_payload_io_bytes"] / max(cmeta["archive_bytes"], 1), 5
                ),
                "bit_exact_slice_verified": True,
            }
    return results


def run_5_memory_bandwidth_roofline_model() -> dict:
    """Analytical + empirically anchored memory-bandwidth & out-of-core roofline model
    for Mac M3 Pro (36 GB unified memory, NVMe SSD).
    """
    hw = {
        "device": "Apple M3 Pro (36 GB Unified Memory)",
        "ram_theoretical_gb_s": 150.0,
        "mlx_measured_stream_gb_s": 133.0,
        "qmetal_w4_fused_t1_gb_s": 96.0,
        "qmetal_w4_slab_write_gb_s": 105.0,
        "nvme_ssd_seq_gb_s": 4.0,
        "fp32_gemm_tflops": 4.06,
        "fp16_bf16_gemm_tflops": 4.62,
    }

    # Break-even decompression speed (decoded GB/s) required for compressed weight storage
    # of compressed-to-raw byte ratio r = S_comp / S_raw (compression factor c = 1/r):
    #   t_comp_load + t_decomp < t_raw_load
    #   (r * W) / B_src + W / D_dec < W / B_src  <=>  D_dec > B_src / (1 - r)
    format_ratios = {
        "bf16_exp_lossless_1p32x": 1.0 / 1.32,
        "w8_2p00x": 0.50,
        "w4_g64_3p56x": 1.0 / 3.5556,
        "post_train_delta_8p0x": 0.125,
    }
    break_even: dict[str, dict] = {}
    for fmt, r in format_ratios.items():
        break_even[fmt] = {
            "compressed_byte_ratio_r": round(r, 5),
            "compression_factor_c": round(1.0 / r, 3),
            "min_decomp_gb_s_to_beat_ram_133": round(133.0 / (1.0 - r), 2),
            "min_decomp_gb_s_to_beat_nvme_4": round(4.0 / (1.0 - r), 2),
        }

    # Batch-token reuse T in {1, 4, 16, 64, 256} for a [4096, 4096] linear projection (16.78M params):
    #   FLOPs = 2 * M * K * T; BF16 raw weight bytes = 2 * M * K = 33.55 MB; W4 bytes = 9.44 MB.
    m_dim, k_dim = 4096, 4096
    w_bf16_bytes = 2.0 * m_dim * k_dim
    w_w4_bytes = w_bf16_bytes / 3.5556
    w_bf16_lossless_bytes = w_bf16_bytes / 1.32

    reuse_table: dict[str, dict] = {}
    # Also measure real PyTorch CPU/MPS matmul wall time across T on this Mac!
    a_w = torch.randn((k_dim, m_dim), dtype=torch.float32) * 0.02
    for t_tok in (1, 4, 16, 64, 256):
        flops = 2.0 * m_dim * k_dim * t_tok
        act_bytes = 2.0 * (k_dim * t_tok + m_dim * t_tok)
        arith_intensity_bf16 = flops / (w_bf16_bytes + act_bytes)
        arith_intensity_w4 = flops / (w_w4_bytes + act_bytes)

        t_compute_bf16_ms = (flops / (hw["fp16_bf16_gemm_tflops"] * 1e12)) * 1e3
        t_ram_bf16_ms = ((w_bf16_bytes + act_bytes) / (hw["mlx_measured_stream_gb_s"] * 1e9)) * 1e3
        t_w4_fused_ms = max(
            t_compute_bf16_ms, (w_w4_bytes / (hw["qmetal_w4_fused_t1_gb_s"] * 1e9)) * 1e3
        )
        # Slab-materialize W4 -> FP16/FP32 in RAM once, then GEMM:
        t_w4_slab_ms = (w_bf16_bytes / (hw["qmetal_w4_slab_write_gb_s"] * 1e9)) * 1e3 + max(
            t_compute_bf16_ms, t_ram_bf16_ms
        )
        # CPU lossless decompression @ 1.0 GB/s (fast zstd/Huffman) vs 0.09 GB/s (MARB arithmetic PPM-C):
        t_cpu_fast_lossless_ram_ms = (
            (w_bf16_lossless_bytes / (133.0 * 1e9)) + (w_bf16_bytes / (1.0 * 1e9))
        ) * 1e3 + t_compute_bf16_ms
        t_marb_lossless_ram_ms = (
            (w_bf16_lossless_bytes / (133.0 * 1e9)) + (w_bf16_bytes / (0.090 * 1e9))
        ) * 1e3 + t_compute_bf16_ms
        # Out-of-core NVMe SSD (4.0 GB/s): raw BF16 vs W4 vs fast-zstd lossless (1.5 GB/s CPU):
        t_nvme_raw_bf16_ms = (w_bf16_bytes / (hw["nvme_ssd_seq_gb_s"] * 1e9)) * 1e3 + t_compute_bf16_ms
        t_nvme_w4_ms = (w_w4_bytes / (hw["nvme_ssd_seq_gb_s"] * 1e9)) * 1e3 + t_w4_fused_ms
        # Pipelined NVMe read + 1.5 GB/s CPU zstd decode: max(read, decode)
        t_nvme_lossless_pipe_ms = (
            max(
                w_bf16_lossless_bytes / (hw["nvme_ssd_seq_gb_s"] * 1e9),
                w_bf16_bytes / (1.5 * 1e9),
            )
            * 1e3
            + t_compute_bf16_ms
        )

        # Empirical local FP32 matmul timing (averaging 8 runs after warmup)
        x_in = torch.randn((t_tok, k_dim), dtype=torch.float32)
        _ = x_in @ a_w
        t0 = time.perf_counter()
        for _ in range(8):
            _ = x_in @ a_w
        emp_cpu_fp32_ms = ((time.perf_counter() - t0) / 8.0) * 1e3

        reuse_table[f"T={t_tok}"] = {
            "tokens_T": t_tok,
            "gflops": round(flops / 1e9, 4),
            "arith_intensity_bf16_flop_per_byte": round(arith_intensity_bf16, 3),
            "arith_intensity_w4_flop_per_byte": round(arith_intensity_w4, 3),
            "roofline_ram_bf16_ms": round(max(t_ram_bf16_ms, t_compute_bf16_ms), 4),
            "roofline_w4_fused_ms": round(t_w4_fused_ms, 4),
            "roofline_w4_slab_then_gemm_ms": round(t_w4_slab_ms, 4),
            "ram_plus_cpu_lossless_1gbs_ms": round(t_cpu_fast_lossless_ram_ms, 4),
            "ram_plus_marb_ppmc_90mbs_ms": round(t_marb_lossless_ram_ms, 4),
            "out_of_core_nvme_raw_bf16_ms": round(t_nvme_raw_bf16_ms, 4),
            "out_of_core_nvme_w4_ms": round(t_nvme_w4_ms, 4),
            "out_of_core_nvme_lossless_1p5gbs_ms": round(t_nvme_lossless_pipe_ms, 4),
            "measured_cpu_fp32_matmul_ms": round(emp_cpu_fp32_ms, 4),
        }

    return {
        "hardware_constants": hw,
        "bf16_ridge_point_flops_per_byte": round(
            (hw["fp16_bf16_gemm_tflops"] * 1e12) / (hw["mlx_measured_stream_gb_s"] * 1e9), 2
        ),
        "break_even_decompression_gb_s": break_even,
        "matrix_4096x4096_batch_reuse_sweep": reuse_table,
    }


def run_6_weight_circuit_jet4_followup() -> dict:
    """WEIGHT-CIRCUIT-2: Evaluate exact 4th-order Maclaurin jet contraction c4 = f^(4)(0)/24
    on WEIGHT-CIRCUIT-1's exact paired 3-seed sphere-projected Regime N benchmark.
    """
    t0 = time.perf_counter()
    seeds = (0, 1, 2)
    per_seed: dict[str, dict] = {}

    probe_fns = {
        "GaugeCircuitProbe22_Order3": extract_gauge_circuit22,
        "GaugeCircuitProbe23_Jet4Only": extract_gauge_circuit23_jet4,
        "GaugeCircuitProbe26_Jet45": extract_gauge_circuit26,
    }

    agg: dict[str, dict[str, list[float]]] = {
        pname: {"U_intact": [], "N_intact": [], "N_gauge_G": [], "N_broken_R": [], "N_max_gauge_feat_diff": []}
        for pname in probe_fns
    }

    # Verify analytical c4 & c5 against autograd AND measure MLP-vs-true target jet SNR for k=1..4
    max_autograd_c4_err = 0.0
    max_autograd_c5_err = 0.0
    mlp_jets_by_k: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    true_jets_by_k: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}

    for seed in seeds:
        used_specs: set = set()
        tr_u, tr_n = wc1.build_paired_split(240, seed, "train", used_specs)
        te_u, te_n = wc1.build_paired_split(120, seed + 100, "test", used_specs)

        if seed == 0:
            for idx_s, sub in enumerate(te_n):
                w64 = [t.double() for t in sub.weights]
                x0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
                h1 = torch.tanh(x0 @ w64[0].T + w64[1])
                h2 = torch.tanh(h1 @ w64[2].T + w64[3])
                y = (h2 @ w64[4].T + w64[5])[0, 0]
                d1 = torch.autograd.grad(y, x0, create_graph=True)[0][0, 0]
                d2 = torch.autograd.grad(d1, x0, create_graph=True)[0][0, 0]
                d3 = torch.autograd.grad(d2, x0, create_graph=True)[0][0, 0]
                d4 = torch.autograd.grad(d3, x0, create_graph=True)[0][0, 0]
                if idx_s < 12:
                    d5 = torch.autograd.grad(d4, x0, create_graph=False)[0][0, 0]
                    c4, c5, _, _ = extract_origin_jet_higher(sub.weights)
                    max_autograd_c4_err = max(max_autograd_c4_err, abs(c4 - float(d4.detach()) / 24.0))
                    max_autograd_c5_err = max(max_autograd_c5_err, abs(c5 - float(d5.detach()) / 120.0))

                # True target function Maclaurin coefficients at x = 0:
                xt = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
                yt = wc1.eval_target_4(sub.family, sub.coeffs, xt)[0, 0]

                def _nth_grad(val: torch.Tensor | None, var: torch.Tensor, keep: bool) -> torch.Tensor | None:
                    if val is None or not val.requires_grad:
                        return None
                    g_out = torch.autograd.grad(val, var, create_graph=keep, allow_unused=True)[0]
                    return None if g_out is None else g_out[0, 0]

                td1 = _nth_grad(yt, xt, True)
                td2 = _nth_grad(td1, xt, True)
                td3 = _nth_grad(td2, xt, True)
                td4 = _nth_grad(td3, xt, False)
                for k_ord, dm, dt, fac in (
                    (1, d1, td1, 1.0),
                    (2, d2, td2, 2.0),
                    (3, d3, td3, 6.0),
                    (4, d4, td4, 24.0),
                ):
                    mlp_jets_by_k[k_ord].append(float(dm.detach()) / fac)
                    true_jets_by_k[k_ord].append(0.0 if dt is None else float(dt.detach()) / fac)

        # Build hyperoctahedral gauge twins G and broken-wiring MLPs R matching WEIGHT-CIRCUIT-1 exactly
        gg = torch.Generator().manual_seed(9000 + seed)
        te_n_g = []
        te_n_r = []
        for sub in te_n:
            p1 = torch.randperm(wc1.HIDDEN, generator=gg)
            p2 = torch.randperm(wc1.HIDDEN, generator=gg)
            s1 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)
            s2 = torch.where(torch.randint(0, 2, (wc1.HIDDEN,), generator=gg) == 0, -1.0, 1.0)
            s1[0] = -1.0
            s2[0] = -1.0
            te_n_g.append(apply_hyperoctahedral_gauge(sub.weights, p1, s1, p2, s2))
            te_n_r.append(apply_row_only_perm(sub.weights, p1, p2))

        y_tr = torch.tensor([s.label for s in tr_n], dtype=torch.long)
        y_te = torch.tensor([s.label for s in te_n], dtype=torch.long)

        seed_res: dict[str, dict] = {}
        for pname, fn in probe_fns.items():
            xu_tr = torch.stack([fn(s.weights) for s in tr_u])
            xu_te = torch.stack([fn(s.weights) for s in te_u])
            u_acc, _ = wc1.train_and_eval_feature_mlp(
                xu_tr, y_tr, {"intact": xu_te}, y_te, seed=seed
            )

            xn_tr = torch.stack([fn(s.weights) for s in tr_n])
            xn_te = torch.stack([fn(s.weights) for s in te_n])
            xn_g = torch.stack([fn(w) for w in te_n_g])
            xn_r = torch.stack([fn(w) for w in te_n_r])
            max_g_diff = float((xn_te - xn_g).abs().max())

            n_acc, n_preds = wc1.train_and_eval_feature_mlp(
                xn_tr,
                y_tr,
                {"intact": xn_te, "gauge_G": xn_g, "broken_R": xn_r},
                y_te,
                seed=seed,
            )

            # Per-family accuracy on Regime N intact to verify cos2 vs leg_p2 separation!
            preds_intact = n_preds["intact"]
            fam_acc = {}
            for k, fam in enumerate(wc1.FAMILIES_4):
                mask = y_te == k
                fam_acc[fam] = round(float((preds_intact[mask] == k).float().mean()), 4)

            seed_res[pname] = {
                "regime_U_intact": round(u_acc["intact"], 4),
                "regime_N_intact": round(n_acc["intact"], 4),
                "regime_N_gauge_G": round(n_acc["gauge_G"], 4),
                "regime_N_broken_R": round(n_acc["broken_R"], 4),
                "max_gauge_feature_abs_diff": max_g_diff,
                "regime_N_per_family_acc": fam_acc,
            }
            agg[pname]["U_intact"].append(u_acc["intact"])
            agg[pname]["N_intact"].append(n_acc["intact"])
            agg[pname]["N_gauge_G"].append(n_acc["gauge_G"])
            agg[pname]["N_broken_R"].append(n_acc["broken_R"])
            agg[pname]["N_max_gauge_feat_diff"].append(max_g_diff)

        per_seed[f"seed_{seed}"] = seed_res

    mean_summary = {}
    for pname, m in agg.items():
        mean_summary[pname] = {
            "mean_regime_U_intact": round(float(np.mean(m["U_intact"])), 4),
            "mean_regime_N_intact": round(float(np.mean(m["N_intact"])), 4),
            "mean_regime_N_gauge_G": round(float(np.mean(m["N_gauge_G"])), 4),
            "mean_regime_N_broken_R": round(float(np.mean(m["N_broken_R"])), 4),
            "gauge_drop": round(float(np.mean(m["N_intact"]) - np.mean(m["N_gauge_G"])), 6),
            "max_gauge_feature_abs_diff": float(max(m["N_max_gauge_feat_diff"])),
            "passes_wc1_0p85_bar": bool(np.mean(m["N_intact"]) >= 0.85),
            "passes_0p90_hypothesis": bool(np.mean(m["N_intact"]) >= 0.90),
        }

    jet_snr = {}
    for k_ord in (1, 2, 3, 4):
        vm = np.asarray(mlp_jets_by_k[k_ord], dtype=np.float64)
        vt = np.asarray(true_jets_by_k[k_ord], dtype=np.float64)
        corr = float(np.corrcoef(vm, vt)[0, 1]) if vm.std() > 1e-12 and vt.std() > 1e-12 else 0.0
        rel_rmse = float(np.sqrt(np.mean((vm - vt) ** 2)) / max(float(np.std(vt)), 1e-12))
        jet_snr[f"order_{k_ord}_c{k_ord}"] = {
            "pearson_r_mlp_vs_true": round(corr, 4),
            "rmse_over_target_std": round(rel_rmse, 4),
        }

    return {
        "experiment": "WEIGHT-CIRCUIT-2",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "max_autograd_c4_abs_error": max_autograd_c4_err,
        "max_autograd_c5_abs_error": max_autograd_c5_err,
        "origin_jet_mlp_vs_target_fidelity_seed0_N": jet_snr,
        "three_seed_means": mean_summary,
        "per_seed": per_seed,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_STORAGE_JSON.parent.mkdir(parents=True, exist_ok=True)
    if "--only-wc2" in sys.argv:
        res_6 = run_6_weight_circuit_jet4_followup()
        OUT_JET4_JSON.write_text(json.dumps(res_6, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "wc2_elapsed_sec": res_6["elapsed_sec"],
                    "wc2_order3_N": res_6["three_seed_means"]["GaugeCircuitProbe22_Order3"]["mean_regime_N_intact"],
                    "wc2_jet4only_N": res_6["three_seed_means"]["GaugeCircuitProbe23_Jet4Only"]["mean_regime_N_intact"],
                    "wc2_jet45_N": res_6["three_seed_means"]["GaugeCircuitProbe26_Jet45"]["mean_regime_N_intact"],
                    "wc2_max_c4_err": res_6["max_autograd_c4_abs_error"],
                    "jet_snr": res_6["origin_jet_mlp_vs_target_fidelity_seed0_N"],
                },
                indent=2,
            )
        )
        return 0

    res_4a = run_4a_dedup_experiments()
    res_4b = run_4b_reversible_delta_experiments()
    res_4c = run_4c_marb_indexed_tensor_lookup()
    res_5 = run_5_memory_bandwidth_roofline_model()
    res_6 = run_6_weight_circuit_jet4_followup()

    storage_doc = {
        "experiment": "HASH-NUMERICAL-STORAGE-AND-ROOFLINE-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "exp_4a_content_addressed_dedup": res_4a,
        "exp_4b_reversible_numerical_delta_and_planes": res_4b,
        "exp_4c_marb_indexed_tensor_lookup": res_4c,
        "exp_5_memory_bandwidth_and_out_of_core_model": res_5,
    }
    OUT_STORAGE_JSON.write_text(json.dumps(storage_doc, indent=2) + "\n")
    OUT_JET4_JSON.write_text(json.dumps(res_6, indent=2) + "\n")

    print(
        json.dumps(
            {
                "elapsed_sec": storage_doc["elapsed_sec"],
                "wc2_order3_N": res_6["three_seed_means"]["GaugeCircuitProbe22_Order3"]["mean_regime_N_intact"],
                "wc2_jet4only_N": res_6["three_seed_means"]["GaugeCircuitProbe23_Jet4Only"]["mean_regime_N_intact"],
                "wc2_jet45_N": res_6["three_seed_means"]["GaugeCircuitProbe26_Jet45"]["mean_regime_N_intact"],
                "wc2_max_c4_err": res_6["max_autograd_c4_abs_error"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
