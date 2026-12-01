"""Magic-bitboard / perfect-hash analogy + bounded lossless BF16 plane codec.

Completely independent of production model serving.
Part A: Stockfish-style magic multiply-shift perfect hashing on a sparse
        16-bit occupancy domain (comparing dense direct table vs Python dict
        vs magic-hashed compact table, accounting for table + metadata +
        exactness + lookup time).
Part B: Bounded experimental lossless BF16 weight-plane codec (ZipNN-inspired:
        bit-exact uint16 split into sign+exp plane coded by our pure-integer
        arithmetic coder + raw mantissa plane), compared against raw uint16
        and zlib on BOTH realistic neural weights (win) and uniform random
        uint16 bits (honest loss).
"""
from __future__ import annotations

import json
import random
import struct
import time
import zlib
from pathlib import Path

import numpy as np

from scratch.arithcode_poc import decode_static_o0, encode_static_o0


# --------------------------------------------------------- Part A: Magic bitboard

def find_magic_hash(keys: list[int], table_bits: int, seed: int = 0) -> tuple[int, int] | None:
    """Find a 64-bit multiplier M such that ((k * M) & 0xFFFFFFFFFFFFFFFF) >> shift
    is collision-free on `keys` into a 2**table_bits dense table."""
    rng = random.Random(f"magic-{table_bits}-{seed}")
    shift = 64 - table_bits
    mask64 = (1 << 64) - 1
    for _ in range(200_000):
        # Sparse random 64-bit candidate (Stockfish trick: AND of 3 randoms)
        m = rng.getrandbits(64) & rng.getrandbits(64) & rng.getrandbits(64)
        if m == 0:
            continue
        seen = set()
        ok = True
        for k in keys:
            idx = ((k * m) & mask64) >> shift
            if idx in seen:
                ok = False
                break
            seen.add(idx)
        if ok:
            return m, shift
    return None


def bench_magic_bitboard() -> dict:
    # Sparse domain: all 16-bit masks with bits restricted to 8 fixed positions
    # (256 valid sparse keys scattered across 2^16 = 65,536 address space).
    positions = [0, 2, 5, 7, 9, 11, 13, 15]
    keys = []
    values = {}
    for i in range(1 << len(positions)):
        k = 0
        for b, pos in enumerate(positions):
            if (i >> b) & 1:
                k |= (1 << pos)
        keys.append(k)
        # Arbitrary exact 32-bit mathematical value per key
        values[k] = ((k * 2654435761) ^ (i * 0x9E3779B9)) & 0xFFFFFFFF

    # Direct full table: 65,536 * 4 B = 262,144 B
    direct_tbl = [0] * (1 << 16)
    for k, v in values.items():
        direct_tbl[k] = v

    # Magic-hashed compact table (try 9-bit = 512 entries, 2,048 B)
    t_find = time.perf_counter()
    res = find_magic_hash(keys, table_bits=9, seed=42)
    find_s = time.perf_counter() - t_find
    assert res is not None, "failed to find 9-bit magic hash for 256 sparse keys"
    magic, shift = res
    mask64 = (1 << 64) - 1
    compact_tbl = [0] * (1 << 9)
    for k, v in values.items():
        compact_tbl[((k * magic) & mask64) >> shift] = v

    # Verify 100% exactness on all 256 keys
    for k, v in values.items():
        assert compact_tbl[((k * magic) & mask64) >> shift] == v

    # Sorted compact key/value table: 256 * (2B key + 4B val) = 1,536 B
    import bisect
    sorted_keys = sorted(keys)
    sorted_vals = [values[k] for k in sorted_keys]

    # Non-member contract check: magic mapping is collision-free ONLY over the
    # known 256-key domain; non-member keys can map to occupied slots.
    occupied = {((k * magic) & mask64) >> shift for k in keys}
    nonmember_collisions = sum(
        1 for k in range(1 << 16)
        if k not in values and (((k * magic) & mask64) >> shift) in occupied
    )

    # Benchmark 100,000 lookups
    probe = keys * 400
    t0 = time.perf_counter()
    s_direct = sum(direct_tbl[k] for k in probe)
    t_direct = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_dict = sum(values[k] for k in probe)
    t_dict = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_sorted = sum(sorted_vals[bisect.bisect_left(sorted_keys, k)] for k in probe)
    t_sorted = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_magic = sum(compact_tbl[((k * magic) & mask64) >> shift] for k in probe)
    t_magic = time.perf_counter() - t0
    assert s_direct == s_dict == s_sorted == s_magic

    return {
        "n_keys": len(keys),
        "address_space": 1 << 16,
        "magic_hex": hex(magic),
        "shift": shift,
        "find_s": round(find_s, 4),
        "direct_table_bytes": (1 << 16) * 4,
        "sorted_kv_table_bytes": len(keys) * (2 + 4),
        "magic_table_bytes": (1 << 9) * 4,
        "magic_metadata_bytes": 12,  # 8B magic + 4B shift
        "compression_vs_direct_sparse": round(((1 << 16) * 4) / ((1 << 9) * 4 + 12), 2),
        "ratio_vs_sorted_kv": round((len(keys) * 6) / ((1 << 9) * 4 + 12), 3),
        "nonmember_slot_collisions": nonmember_collisions,
        "exact_all_keys": True,
        "lookup_100k_direct_ms": round(t_direct * 1000, 2),
        "lookup_100k_dict_ms": round(t_dict * 1000, 2),
        "lookup_100k_sorted_ms": round(t_sorted * 1000, 2),
        "lookup_100k_magic_ms": round(t_magic * 1000, 2),
    }


# --------------------------------------------------------- Part B: Lossless BF16 plane codec

def encode_bf16_lossless(u16: np.ndarray) -> bytes:
    """Bit-exact lossless BF16 encoder (ZipNN-inspired plane split).

    Splits each uint16 BF16 word into:
      - high_byte = (w >> 7) & 0xFF  (the 8-bit exponent, heavily skewed)
      - low_byte  = ((w >> 8) & 0x80) | (w & 0x7F)  (sign bit + 7-bit mantissa)
    Compresses the exponent byte plane with our pure-integer static order-0
    arithmetic coder; stores the sign+mantissa byte plane raw.
    Preserves ALL 65,536 possible uint16 bit patterns (-0.0, subnormals,
    Inf, NaN payloads) bit-for-bit identically.
    """
    arr = np.ascontiguousarray(u16, dtype=np.uint16).reshape(-1)
    n = arr.size
    exp_plane = ((arr >> 7) & 0xFF).astype(np.uint8).tolist()
    sm_plane = (((arr >> 8) & 0x80) | (arr & 0x7F)).astype(np.uint8).tobytes()
    exp_arc, _ = encode_static_o0(exp_plane, 256)
    hdr = struct.pack(">4sII", b"BF16", n, len(exp_arc))
    return hdr + exp_arc + sm_plane


def decode_bf16_lossless(blob: bytes) -> np.ndarray:
    magic, n, exp_len = struct.unpack(">4sII", blob[:12])
    if magic != b"BF16":
        raise ValueError("bad BF16 magic")
    exp_arc = blob[12:12 + exp_len]
    sm_bytes = blob[12 + exp_len:]
    if len(sm_bytes) != n:
        raise ValueError("truncated mantissa plane")
    exp_u16 = np.array(decode_static_o0(exp_arc), dtype=np.uint16)
    sm_u16 = np.frombuffer(sm_bytes, dtype=np.uint8).astype(np.uint16)
    sign_bit = (sm_u16 & 0x80) << 8
    mant = sm_u16 & 0x7F
    return (sign_bit | (exp_u16 << 7) | mant).astype(np.uint16)


def float32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def bench_bf16_codec() -> list[dict]:
    import lzma
    import torch

    rng = np.random.default_rng(20261130)
    n = 16384  # 32,768 raw bytes

    # Case 1 (Real retained checkpoint weights converted to BF16)
    ckpt_path = Path("checkpoints/confirmed/crystal-math/sym_birth_dense_mps_h8_ema.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    first_2d = next(v for v in sd.values() if isinstance(v, torch.Tensor) and v.ndim == 2 and v.numel() >= n)
    w_real = float32_to_bf16_u16(first_2d.detach().float().numpy().reshape(-1)[:n])

    # Case 2 (Synthetic normal BF16 + explicit special edge bit patterns)
    w_norm = float32_to_bf16_u16(rng.normal(0.0, 0.02, size=n).astype(np.float32))
    edge_bits = np.array([0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF], dtype=np.uint16)
    w_norm[:len(edge_bits)] = edge_bits

    # Case 3 (Loss: Uniform random uint16 bit patterns — max-entropy exponents)
    w_rand = rng.integers(0, 65536, size=n, dtype=np.uint16)

    rows = []
    for name, arr in [
        ("real_crystal_ckpt_bf16", w_real),
        ("synthetic_normal_bf16_plus_edges", w_norm),
        ("uniform_random_u16_loss", w_rand),
    ]:
        raw_bytes = arr.tobytes()
        t0 = time.perf_counter()
        blob = encode_bf16_lossless(arr)
        t_enc = time.perf_counter() - t0

        t0 = time.perf_counter()
        rec = decode_bf16_lossless(blob)
        t_dec = time.perf_counter() - t0
        bit_exact = bool(np.array_equal(arr, rec))
        assert bit_exact, f"bit-exact mismatch on {name}"

        t0 = time.perf_counter()
        z_blob = zlib.compress(raw_bytes, level=6)
        t_zenc = time.perf_counter() - t0

        lz_blob = lzma.compress(raw_bytes)

        rows.append({
            "case": name,
            "n_elems": n,
            "raw_bytes": len(raw_bytes),
            "bf16_plane_bytes": len(blob),
            "bf16_plane_ratio": round(len(raw_bytes) / len(blob), 3),
            "zlib_bytes": len(z_blob),
            "zlib_ratio": round(len(raw_bytes) / len(z_blob), 3),
            "lzma_bytes": len(lz_blob),
            "lzma_ratio": round(len(raw_bytes) / len(lz_blob), 3),
            "bit_exact_uint16": bit_exact,
            "enc_ms": round(t_enc * 1000, 2),
            "dec_ms": round(t_dec * 1000, 2),
            "zlib_enc_ms": round(t_zenc * 1000, 2),
        })
    return rows


def main() -> None:
    out = {
        "magic_bitboard": bench_magic_bitboard(),
        "bf16_lossless_codec": bench_bf16_codec(),
    }
    p = Path("logs/audit_2026_11_30/magic_and_bf16_poc.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("MAGIC:", out["magic_bitboard"])
    for r in out["bf16_lossless_codec"]:
        print("BF16: ", r)


if __name__ == "__main__":
    main()
