"""Canonical WHOLE-0T payload decoders (the one shared decode path).

Frozen layouts, produced by scratch/qwen_whole0t.py (results-cited,
never edited) and consumed by the runtime reference, the cache
sidecar, and the MODEL-1 scorer THROUGH THIS MODULE ONLY. The
compiler's encoders stay where they are; this module is the single
decode implementation those independent encoders are tested
against on golden fixtures (tests/test_qwen_codec.py) before any
model-scale execution.

Layouts (n elements, block 128, nb = n // 128):
  w4 : exps u8[nb] ++ codebook fp16[256,4] ++ idxs u8[n/4]
       value = codebook[idx] * 2^(exp - 127), groups of 4
       consecutive along the flattened row order.
  s16: exps u8[nb] ++ levels fp16[16] ++ codes u8[n/2]
       HIGH nibble = EVEN element (opposite of the GPTQ
       convention), value = levels[code] * 2^(exp - 127).
  raw: vendor bytes; BF16 -> fp32 via u16 << 16.

Expected payload lengths (exact, asserted by the qualifier):
  w4 : nb + 2048 + n // 4
  s16: nb + 32 + n // 2
  raw: n * 2 (BF16)
"""
from __future__ import annotations

import numpy as np

BLOCK = 128


def expected_len(codec: str, shape) -> int:
    if codec == "excluded":
        return 0
    if codec not in ("w4", "s16", "raw"):
        raise ValueError(f"unknown codec {codec!r}")
    n = 1
    for d in shape:
        if int(d) < 0:
            raise ValueError(f"negative dimension in shape {shape}")
        n *= int(d)
    if codec in ("w4", "s16"):
        _shape_contract(codec, shape)
        if codec == "w4":
            return n // BLOCK + 2048 + n // 4
        return n // BLOCK + 32 + n // 2
    return n * 2


def dec_raw(buf: bytes, shape, dtype: str) -> np.ndarray:
    u16 = np.frombuffer(buf, np.uint16)
    if dtype == "BF16":
        return ((u16.astype(np.uint32) << 16).view(np.float32)
                .reshape(shape))
    if dtype == "F16":
        return u16.view(np.float16).astype(np.float32).reshape(shape)
    raise ValueError(f"unknown raw dtype {dtype!r} — refusing to guess")


def _scales(buf: bytes, nb: int) -> np.ndarray:
    exps = np.frombuffer(buf, np.uint8, nb, 0).astype(np.int32)
    return np.exp2(exps - 127).astype(np.float32)


def _shape_contract(codec, shape):
    n = 1
    for d in shape:
        n *= d
    if len(shape) != 2 or n % BLOCK or (codec == "w4" and n % 4) \
            or (codec == "s16" and n % 2):
        raise ValueError(f"invalid WHOLE-0T record shape {shape} "
                         f"for {codec}")
    return n


def dec_w4(buf: bytes, shape) -> np.ndarray:
    n = _shape_contract("w4", shape)
    nb = n // BLOCK
    assert len(buf) == expected_len("w4", shape), \
        f"w4 payload {len(buf)} != {expected_len('w4', shape)}"
    scale = _scales(buf, nb)
    cb = np.frombuffer(buf, np.float16, 256 * 4, nb).reshape(256, 4)
    idx = np.frombuffer(buf, np.uint8, n // 4, nb + 2048)
    Wn = cb.astype(np.float32)[idx].reshape(nb, BLOCK)
    return (Wn * scale[:, None]).reshape(shape)


def dec_s16(buf: bytes, shape) -> np.ndarray:
    n = _shape_contract("s16", shape)
    nb = n // BLOCK
    assert len(buf) == expected_len("s16", shape), \
        f"s16 payload {len(buf)} != {expected_len('s16', shape)}"
    scale = _scales(buf, nb)
    lv = np.frombuffer(buf, np.float16, 16, nb).astype(np.float32)
    codes = np.frombuffer(buf, np.uint8, n // 2, nb + 32)
    c = np.empty(n, np.uint8)
    c[0::2] = codes >> 4          # HIGH nibble = even element
    c[1::2] = codes & 0xF
    Wn = lv[c].reshape(nb, BLOCK)
    return (Wn * scale[:, None]).reshape(shape)


def decode_entry(buf: bytes, entry: dict) -> np.ndarray:
    """Decode one manifest entry {codec, shape, dtype?}."""
    codec = entry["codec"]
    if codec == "excluded":
        raise ValueError("excluded tensor has no payload")
    if codec == "raw":
        if "dtype" not in entry:
            raise ValueError("raw entry missing dtype — refusing default")
        return dec_raw(buf, entry["shape"], entry["dtype"])
    if codec == "w4":
        return dec_w4(buf, entry["shape"])
    if codec == "s16":
        return dec_s16(buf, entry["shape"])
    raise ValueError(f"unknown codec {codec!r}")
