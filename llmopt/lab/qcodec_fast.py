"""Optimized WHOLE-0T decoders, parity-fixtured against qcodec.

Rule (2026-08-17 review): ONE canonical reference decoder
(llmopt.lab.qcodec); optimized decoders are permitted only with
mandatory parity fixtures against it — first/middle/last rows,
single-row and multi-row slices, several column widths, random
slices (tests/test_qwen_qualify.py). The CUDA W4 kernel gets the
same oracle. Codec semantics never hide inside a runtime.

W4Rows: row-sliced decode of a w4 payload without materializing
the tensor — blocks align to rows (C/128 blocks and C/4 index
bytes per row), so any [lo, hi) row range decodes independently.
S16Rows: the same contract for s16 payloads (C/128 blocks and C/2
code bytes per row; HIGH nibble = EVEN element, the qcodec
convention) — the io path for artifacts whose embed/lm_head are
S16 (B/C).
"""
from __future__ import annotations

import numpy as np

BLOCK = 128


class W4Rows:
    def __init__(self, buf: bytes, shape):
        self.R, self.C = shape
        if self.R <= 0 or self.C <= 0 or self.C % BLOCK or self.C % 4:
            raise ValueError(f"invalid w4 shape {shape}")
        nb = (self.R * self.C) // BLOCK
        exp_len = nb + 2048 + (self.R * self.C) // 4
        if len(buf) != exp_len:
            raise ValueError(f"w4 payload length {len(buf)} != expected {exp_len}")
        self.exps = np.frombuffer(buf, np.uint8, nb, 0)
        self.cb = np.frombuffer(buf, np.float16, 1024, nb) \
            .reshape(256, 4).astype(np.float32)
        self.idx = np.frombuffer(buf, np.uint8,
                                 (self.R * self.C) // 4, nb + 2048)

    def rows(self, lo: int, hi: int) -> np.ndarray:
        if not (0 <= lo < hi <= self.R):
            raise ValueError(f"row range [{lo},{hi}) outside "
                             f"[0,{self.R})")
        bpr = self.C // BLOCK
        sc = np.exp2(self.exps[lo * bpr:hi * bpr]
                     .astype(np.int32) - 127).astype(np.float32)
        ix = self.idx[lo * self.C // 4:hi * self.C // 4]
        Wn = self.cb[ix].reshape(-1, BLOCK)
        return (Wn * sc[:, None]).reshape(hi - lo, self.C)


class S16Rows:
    def __init__(self, buf: bytes, shape):
        self.R, self.C = shape
        if self.R <= 0 or self.C <= 0 or self.C % BLOCK or self.C % 2:
            raise ValueError(f"invalid s16 shape {shape}")
        nb = (self.R * self.C) // BLOCK
        exp_len = nb + 32 + (self.R * self.C) // 2
        if len(buf) != exp_len:
            raise ValueError(f"s16 payload length {len(buf)} != expected {exp_len}")
        self.exps = np.frombuffer(buf, np.uint8, nb, 0)
        self.lv = np.frombuffer(buf, np.float16, 16, nb) \
            .astype(np.float32)
        self.codes = np.frombuffer(buf, np.uint8,
                                   (self.R * self.C) // 2, nb + 32)

    def rows(self, lo: int, hi: int) -> np.ndarray:
        if not (0 <= lo < hi <= self.R):
            raise ValueError(f"row range [{lo},{hi}) outside "
                             f"[0,{self.R})")
        bpr = self.C // BLOCK
        sc = np.exp2(self.exps[lo * bpr:hi * bpr]
                     .astype(np.int32) - 127).astype(np.float32)
        cd = self.codes[lo * self.C // 2:hi * self.C // 2]
        c = np.empty(cd.shape[0] * 2, np.uint8)
        c[0::2] = cd >> 4            # HIGH nibble = even element
        c[1::2] = cd & 0xF
        Wn = self.lv[c].reshape(-1, BLOCK)
        return (Wn * sc[:, None]).reshape(hi - lo, self.C)
