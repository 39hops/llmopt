"""Independent unit tests for the deterministic integer arithmetic coder,
magic-bitboard perfect hash, and lossless BF16 exponent-plane codec PoCs.

Separate from production model serving.
"""
import numpy as np

from scratch.arithcode_poc import (
    decode_prequential,
    decode_static_o0,
    encode_prequential,
    encode_static_o0,
)
from scratch.magic_bitboard_poc import (
    decode_bf16_lossless,
    encode_bf16_lossless,
    find_magic_hash,
    float32_to_bf16_u16,
)


def test_static_and_prequential_arith_exact_roundtrip():
    rng = np.random.default_rng(123)
    # Skewed 40-symbol sequence mimicking MathTokenizer distribution
    probs = np.exp(-0.25 * np.arange(40))
    probs /= probs.sum()
    syms = rng.choice(40, size=1000, p=probs).tolist()

    arc0, meta0 = encode_static_o0(syms, 40)
    assert decode_static_o0(arc0) == syms
    assert meta0["total_archive_bytes"] < 1000

    for order in (0, 1, 2):
        arc, meta = encode_prequential(syms, 40, order=order)
        assert decode_prequential(arc) == syms
        assert meta["predictor_bytes"] == 0


def test_arith_edge_cases_single_and_constant_symbol():
    for syms in ([7], [3] * 100, [0, 39, 0, 39, 1]):
        arc0, _ = encode_static_o0(syms, 40)
        assert decode_static_o0(arc0) == syms
        arc1, _ = encode_prequential(syms, 40, order=1)
        assert decode_prequential(arc1) == syms


def test_magic_hash_is_collision_free_and_exact():
    positions = [0, 3, 6, 9, 12, 15]
    keys = []
    for i in range(1 << len(positions)):
        k = 0
        for b, pos in enumerate(positions):
            if (i >> b) & 1:
                k |= (1 << pos)
        keys.append(k)
    res = find_magic_hash(keys, table_bits=7, seed=1)
    assert res is not None
    magic, shift = res
    mask64 = (1 << 64) - 1
    idxs = [((k * magic) & mask64) >> shift for k in keys]
    assert len(set(idxs)) == len(keys)


def test_bf16_lossless_codec_preserves_all_edge_bit_patterns():
    rng = np.random.default_rng(99)
    w = float32_to_bf16_u16(rng.normal(0.0, 0.02, size=4096).astype(np.float32))
    edges = np.array(
        [0x0000, 0x8000, 0x0001, 0x007F, 0x8001, 0x807F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF],
        dtype=np.uint16,
    )
    w[:len(edges)] = edges
    blob = encode_bf16_lossless(w)
    rec = decode_bf16_lossless(blob)
    assert np.array_equal(w, rec)
    # Realistic neural BF16 weights compress substantially below raw 8192 bytes
    assert len(blob) < w.nbytes * 0.80


def test_malformed_and_truncated_archives_are_rejected():
    import pytest
    with pytest.raises((ValueError, Exception)):
        decode_static_o0(b"BAD!" + b"\x00" * 16)
    with pytest.raises((ValueError, Exception)):
        decode_prequential(b"BAD!" + b"\x00" * 16)
    with pytest.raises(ValueError):
        decode_bf16_lossless(b"XXXX" + b"\x00" * 16)
    w = float32_to_bf16_u16(np.zeros(64, dtype=np.float32))
    blob = encode_bf16_lossless(w)
    with pytest.raises(ValueError):
        decode_bf16_lossless(blob[:-4])


def test_real_retained_checkpoint_bf16_lossless_roundtrip():
    from pathlib import Path
    import torch
    ckpt = torch.load(
        Path("checkpoints/confirmed/crystal-math/sym_birth_dense_mps_h8_ema.pt"),
        map_location="cpu", weights_only=True,
    )
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    first_2d = next(v for v in sd.values() if isinstance(v, torch.Tensor) and v.ndim == 2 and v.numel() >= 4096)
    w_real = float32_to_bf16_u16(first_2d.detach().float().numpy().reshape(-1)[:4096])
    blob = encode_bf16_lossless(w_real)
    rec = decode_bf16_lossless(blob)
    assert np.array_equal(w_real, rec)
    assert len(blob) < w_real.nbytes * 0.85
