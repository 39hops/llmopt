"""Phase U1 (Flagship): Phase-Controlled Recursive Butterfly Autoregressive Language Model (`2026-12-19U`).

Implements and verifies:
  1. Family A — Real Givens Recursive Butterfly:
       `Y = ((X * a) B(theta)) * b + (X U) V`,  `B(theta) = B_0 B_1 ... B_{k-1}`, `k = log2(d)`,
     pairing `(j, j XOR 2^s)` with bit `s` clear via `(u cos t - v sin t, u sin t + v cos t)`.
     Supports `tied` (`k`), `tiled_16` (`k * min(16, d/2)`), and `independent` (`d log2(d) / 2`) angles,
     quarter-turn `theta in (pi/2) Z` signed-permutation negative control, executable inverse/transpose,
     and dense materialization.
  2. Family B — Complex Roots-of-Unity Paired-Channel Butterfly:
     Packs adjacent real channels `(x_{2m}, x_{2m+1}) <-> z_m in C^{d/2}` (`k_C = log2(d/2)` stages),
       `(u, v) -> ((u + exp(i theta) v) / sqrt(2), (u - exp(i theta) v) / sqrt(2))`,
     implemented in paired real arithmetic and verified against native `np.complex128`, sweeping
     `M in {2, 4, 8, 16}` roots of unity (`frozen random`, `PTQ`, and `QAT` with Straight-Through Estimator)
     plus continuous angles, constant `theta in {0, pi/4, pi/2}` controls, and real fixed Hadamard
     interleaved with learned signs.
  3. Genuine from-scratch 4-block pre-norm causal decoder (`RMSNorm`, `RoPE`, causal `SDPA`, `GELU` MLP,
     tied embeddings) trained on a SHA-256-deduplicated, strictly document-split local corpus of prose + code
     (`1,015` train / `116` dev / `129` sealed test documents; reversible ByteLevel BPE `V = 2048` trained
     strictly on `train`), with 3-seed confirmation at `d = 128` and `d = 256`, width scaling `d = 64..512`,
     byte-matched smaller dense & pure low-rank controls, causal/KV-cache parity, materialized-vs-fast
     C++23 & MLX inference benchmarks, discrete phase export, and greedy held-out continuations.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llmopt.weightspace.phase_t_structured_transformers_and_kernels import (
    build_dct2_orthonormal,
    build_haar_wavelet_orthonormal,
)


INV_SQRT2_F64: float = 1.0 / math.sqrt(2.0)
INV_SQRT2_F32: float = float(np.float32(INV_SQRT2_F64))

CORPUS_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".venv",
    "target",
    "logs/",
    "results-index",
    "receipts.lock",
    "RESULTS.md",
    "CODEMAP.md",
    "INDEX.md",
    "SCOREBOARD.md",
    "__pycache__",
    "node_modules",
)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux in KiB.
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


# ============================================================================
# 1. Exact NumPy Reference Operators (Real Givens & Complex Roots-of-Unity)
# ============================================================================


def expand_real_givens_angles_np(theta_param: np.ndarray, d: int, angle_mode: str) -> np.ndarray:
    """Expand `(k, ...)` parameter tensor to `(k, d // 2)` full per-pair stage angles."""
    k = int(round(math.log2(d)))
    half = d // 2
    if angle_mode == "tied":
        assert theta_param.shape == (k, 1)
        return np.broadcast_to(theta_param, (k, half)).copy()
    if angle_mode == "tiled_16":
        tile = min(16, half)
        assert theta_param.shape == (k, tile)
        reps = half // tile
        return np.tile(theta_param, (1, reps))
    if angle_mode in ("independent", "fixed_independent"):
        assert theta_param.shape == (k, half)
        return theta_param.copy()
    raise ValueError(f"Unknown angle_mode={angle_mode!r}")


def np_real_givens_butterfly_forward(x: np.ndarray, theta_full: np.ndarray) -> np.ndarray:
    """Row-vector map `X @ B(theta)` where `B(theta) = B_0 B_1 ... B_{k-1}`, `k = log2(d)`.
    At stage `s`, pairs `j` and `j XOR 2^s` (with bit `s` clear):
      `(u, v) -> (u cos t - v sin t, u sin t + v cos t)`."""
    d = x.shape[-1]
    k = int(round(math.log2(d)))
    assert (1 << k) == d and theta_full.shape == (k, d // 2)
    orig_shape = x.shape
    y = x.reshape(-1, d).copy()
    cos_t = np.cos(theta_full)
    sin_t = np.sin(theta_full)
    for s in range(k):
        span = 1 << s
        nb = d // (2 * span)
        y4 = y.reshape(-1, nb, 2, span)
        u = y4[:, :, 0, :].copy()
        v = y4[:, :, 1, :].copy()
        c = cos_t[s].reshape(1, nb, span)
        sn = sin_t[s].reshape(1, nb, span)
        y4[:, :, 0, :] = u * c - v * sn
        y4[:, :, 1, :] = u * sn + v * c
        y = y4.reshape(-1, d)
    return y.reshape(orig_shape)


def np_real_givens_butterfly_inverse(y: np.ndarray, theta_full: np.ndarray) -> np.ndarray:
    """Exact inverse / transpose `Y @ B(theta)^T = Y @ B_{k-1}(-theta) ... B_0(-theta)`."""
    d = y.shape[-1]
    k = int(round(math.log2(d)))
    assert (1 << k) == d and theta_full.shape == (k, d // 2)
    orig_shape = y.shape
    x = y.reshape(-1, d).copy()
    cos_t = np.cos(theta_full)
    sin_t = np.sin(theta_full)
    for s in range(k - 1, -1, -1):
        span = 1 << s
        nb = d // (2 * span)
        x4 = x.reshape(-1, nb, 2, span)
        u = x4[:, :, 0, :].copy()
        v = x4[:, :, 1, :].copy()
        c = cos_t[s].reshape(1, nb, span)
        sn = sin_t[s].reshape(1, nb, span)
        x4[:, :, 0, :] = u * c + v * sn
        x4[:, :, 1, :] = -u * sn + v * c
        x = x4.reshape(-1, d)
    return x.reshape(orig_shape)


def np_complex_phase_butterfly_ref_c128(x: np.ndarray, theta_c: np.ndarray) -> np.ndarray:
    """Exact native `np.complex128` reference for Family B Complex Paired-Channel Butterfly:
    Packs `(x_{2m}, x_{2m+1}) -> z_m = x_{2m} + i x_{2m+1} in C^{d/2}`, `k_C = log2(d/2)` stages,
      `(u, v) -> ((u + exp(i theta) v) / sqrt(2), (u - exp(i theta) v) / sqrt(2))`."""
    d = x.shape[-1]
    assert d >= 4 and (d & (d - 1)) == 0
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    assert theta_c.shape == (k_c, d_c // 2)
    orig_shape = x.shape
    xf = x.reshape(-1, d).astype(np.float64)
    zc = (xf[:, 0::2] + 1j * xf[:, 1::2]).astype(np.complex128)
    for s in range(k_c):
        span = 1 << s
        out = zc.copy()
        p_idx = 0
        for m in range(d_c):
            if (m & span) == 0:
                omega = np.exp(1j * float(theta_c[s, p_idx]))
                u = zc[:, m]
                v = zc[:, m ^ span]
                out[:, m] = (u + omega * v) * INV_SQRT2_F64
                out[:, m ^ span] = (u - omega * v) * INV_SQRT2_F64
                p_idx += 1
        zc = out
    y = np.empty_like(xf)
    y[:, 0::2] = zc.real
    y[:, 1::2] = zc.imag
    return y.astype(x.dtype).reshape(orig_shape)


def np_complex_phase_butterfly_paired_real(x: np.ndarray, theta_c: np.ndarray) -> np.ndarray:
    """Paired-real arithmetic implementation of Family B Complex Phase Butterfly."""
    d = x.shape[-1]
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    assert theta_c.shape == (k_c, d_c // 2)
    orig_shape = x.shape
    xf = x.reshape(-1, d).copy()
    zr = xf[:, 0::2].copy()
    zi = xf[:, 1::2].copy()
    cos_t = np.cos(theta_c)
    sin_t = np.sin(theta_c)
    inv_s2 = x.dtype.type(INV_SQRT2_F64) if x.dtype in (np.float32, np.float64) else INV_SQRT2_F64
    for s in range(k_c):
        span = 1 << s
        nb = d_c // (2 * span)
        zr3 = zr.reshape(-1, nb, 2, span)
        zi3 = zi.reshape(-1, nb, 2, span)
        ur, vr = zr3[:, :, 0, :].copy(), zr3[:, :, 1, :].copy()
        ui, vi = zi3[:, :, 0, :].copy(), zi3[:, :, 1, :].copy()
        c = cos_t[s].reshape(1, nb, span)
        sn = sin_t[s].reshape(1, nb, span)
        wr = vr * c - vi * sn
        wi = vr * sn + vi * c
        zr3[:, :, 0, :] = (ur + wr) * inv_s2
        zr3[:, :, 1, :] = (ur - wr) * inv_s2
        zi3[:, :, 0, :] = (ui + wi) * inv_s2
        zi3[:, :, 1, :] = (ui - wi) * inv_s2
        zr = zr3.reshape(-1, d_c)
        zi = zi3.reshape(-1, d_c)
    out = np.empty_like(xf)
    out[:, 0::2] = zr
    out[:, 1::2] = zi
    return out.reshape(orig_shape)


def np_complex_phase_butterfly_inverse(y: np.ndarray, theta_c: np.ndarray) -> np.ndarray:
    """Exact inverse / unitary adjoint (in real coordinates `B^T = B^{-1}`) of Family B:
    Reverses stages `s = k_C - 1 ... 0` with `(u', v') -> ((u'+v')/sqrt(2), exp(-i theta)(u'-v')/sqrt(2))`."""
    d = y.shape[-1]
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    orig_shape = y.shape
    yf = y.reshape(-1, d).copy()
    zr = yf[:, 0::2].copy()
    zi = yf[:, 1::2].copy()
    cos_t = np.cos(theta_c)
    sin_t = np.sin(theta_c)
    for s in range(k_c - 1, -1, -1):
        span = 1 << s
        nb = d_c // (2 * span)
        zr3 = zr.reshape(-1, nb, 2, span)
        zi3 = zi.reshape(-1, nb, 2, span)
        up_r, vp_r = zr3[:, :, 0, :].copy(), zr3[:, :, 1, :].copy()
        up_i, vp_i = zi3[:, :, 0, :].copy(), zi3[:, :, 1, :].copy()
        c = cos_t[s].reshape(1, nb, span)
        sn = sin_t[s].reshape(1, nb, span)
        dr = (up_r - vp_r) * INV_SQRT2_F64
        di = (up_i - vp_i) * INV_SQRT2_F64
        zr3[:, :, 0, :] = (up_r + vp_r) * INV_SQRT2_F64
        zi3[:, :, 0, :] = (up_i + vp_i) * INV_SQRT2_F64
        # exp(-i theta) * (dr + i di) = (c - i sn)(dr + i di)
        zr3[:, :, 1, :] = dr * c + di * sn
        zi3[:, :, 1, :] = -dr * sn + di * c
        zr = zr3.reshape(-1, d_c)
        zi = zi3.reshape(-1, d_c)
    out = np.empty_like(yf)
    out[:, 0::2] = zr
    out[:, 1::2] = zi
    return out.reshape(orig_shape)


def quantize_phase_indices(theta: np.ndarray, n_roots: int) -> np.ndarray:
    """Quantize continuous radians `theta` to discrete root indices `q in {0, ..., M-1}`."""
    delta = (2.0 * math.pi) / float(n_roots)
    q = np.rint(theta / delta).astype(np.int64) % n_roots
    return q.astype(np.uint8)


def np_complex_discrete_roots_forward(x: np.ndarray, root_indices: np.ndarray, n_roots: int) -> np.ndarray:
    """Actual discrete exported root-of-unity inference from integer indices `q in {0..M-1}`!
    For `M = 2` (`q in {0, 1}` -> `+1, -1`) and `M = 4` (`q in {0, 1, 2, 3}` -> `+1, +i, -1, -i`),
    uses ZERO trigonometric multiplications (pure sign flips and real/imag swaps)!"""
    d = x.shape[-1]
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    assert root_indices.shape == (k_c, d_c // 2)
    orig_shape = x.shape
    xf = x.reshape(-1, d).astype(np.float32, copy=True)
    zr = xf[:, 0::2].copy()
    zi = xf[:, 1::2].copy()
    inv_s2 = np.float32(INV_SQRT2_F32)

    if n_roots not in (2, 4):
        angles = np.array([(2.0 * math.pi * q) / float(n_roots) for q in range(n_roots)], dtype=np.float32)
        lut_cos = np.cos(angles)
        lut_sin = np.sin(angles)
    else:
        lut_cos = lut_sin = None

    for s in range(k_c):
        span = 1 << s
        nb = d_c // (2 * span)
        zr3 = zr.reshape(-1, nb, 2, span)
        zi3 = zi.reshape(-1, nb, 2, span)
        ur, vr = zr3[:, :, 0, :].copy(), zr3[:, :, 1, :].copy()
        ui, vi = zi3[:, :, 0, :].copy(), zi3[:, :, 1, :].copy()
        q = root_indices[s].reshape(1, nb, span)
        if n_roots == 2:
            # q=0 -> +v; q=1 -> -v
            sgn = np.where(q == 0, np.float32(1.0), np.float32(-1.0))
            wr = vr * sgn
            wi = vi * sgn
        elif n_roots == 4:
            # q=0: (vr, vi); q=1 (+i): (-vi, vr); q=2 (-1): (-vr, -vi); q=3 (-i): (vi, -vr)
            wr = np.select([q == 0, q == 1, q == 2, q == 3], [vr, -vi, -vr, vi], default=vr)
            wi = np.select([q == 0, q == 1, q == 2, q == 3], [vi, vr, -vi, -vr], default=vi)
        else:
            assert lut_cos is not None and lut_sin is not None
            c = lut_cos[q]
            sn = lut_sin[q]
            wr = vr * c - vi * sn
            wi = vr * sn + vi * c
        zr3[:, :, 0, :] = (ur + wr) * inv_s2
        zr3[:, :, 1, :] = (ur - wr) * inv_s2
        zi3[:, :, 0, :] = (ui + wi) * inv_s2
        zi3[:, :, 1, :] = (ui - wi) * inv_s2
        zr = zr3.reshape(-1, d_c)
        zi = zi3.reshape(-1, d_c)

    out = np.empty_like(xf)
    out[:, 0::2] = zr
    out[:, 1::2] = zi
    return out.reshape(orig_shape)


def measure_matrix_mixing_stats(mat: np.ndarray, tol: float = 1e-6) -> dict[str, float]:
    """Compute basis-vector spread, participation ratio (`1 / sum_j W_{ij}^4`), real-row nnz support,
    undirected channel connected components, even/odd cross-parity energy fraction,
    orthogonality error `||W^T W - I||_max`, and max impulse magnitude."""
    d = mat.shape[0]
    assert mat.shape == (d, d)
    w64 = mat.astype(np.float64)
    orth_err = float(np.max(np.abs(w64.T @ w64 - np.eye(d, dtype=np.float64))))
    nnz_rows = np.sum(np.abs(w64) > tol, axis=1).astype(np.float64)
    row_norms_sq = np.maximum(1e-30, np.sum(w64 * w64, axis=1))
    # Participation ratio per basis impulse `e_i @ W`: `(sum_j W_{ij}^2)^2 / sum_j W_{ij}^4` in `[1, d]`
    ipr = (row_norms_sq * row_norms_sq) / np.maximum(1e-30, np.sum(w64**4, axis=1))
    l1_spread_sq = (np.sum(np.abs(w64), axis=1) ** 2) / row_norms_sq

    # Undirected bipartite/channel coupling graph on `{0..d-1}` (`i ~ j` iff `|W_{ij}| > tol` or `|W_{ji}| > tol` or `∃k: |W_{ki}|>tol & |W_{kj}|>tol`):
    adj = (np.abs(w64) > tol) | (np.abs(w64.T) > tol)
    visited = [False] * d
    n_components = 0
    for start in range(d):
        if not visited[start]:
            n_components += 1
            stack = [start]
            visited[start] = True
            while stack:
                u = stack.pop()
                nbrs = np.flatnonzero(adj[u])
                for v in nbrs:
                    vi = int(v)
                    if not visited[vi]:
                        visited[vi] = True
                        stack.append(vi)

    total_energy = max(1e-30, float(np.sum(w64 * w64)))
    cross_energy = float(np.sum(w64[0::2, 1::2] ** 2) + np.sum(w64[1::2, 0::2] ** 2))
    cross_parity_frac = cross_energy / total_energy
    mean_nnz = round(float(np.mean(nnz_rows)), 4)
    return {
        "orthogonality_max_err": round(orth_err, 16),
        "mean_nnz_per_impulse": mean_nnz,
        "real_row_nnz_support": mean_nnz,
        "connected_components": int(n_components),
        "cross_parity_energy_fraction": round(cross_parity_frac, 6),
        "effective_support_participation_ratio": round(float(np.mean(ipr)), 4),
        "l1_spread_sq_mean": round(float(np.mean(l1_spread_sq)), 4),
        "impulse_max_abs_mean": round(float(np.mean(np.max(np.abs(w64), axis=1))), 6),
    }


def audit_u1_m2_m4_real_support_vs_connectivity(d: int = 128, seed: int = 20261219) -> dict[str, Any]:
    """V0.4 Phase U integration audit: separate real-row nonzero support from parity-component
    connectivity on the actual `U1` complex-root butterfly before (`r = 0`) and after `LR4` (`r = 4`).

    For a single distinct-stride pass (`k_c = log2(d/2)` stages, `span = 1 << s`, adjacent real channels
    `(2j, 2j+1)` paired as complex inputs, `(u, v) -> ((u + e^{i theta} v)/sqrt(2), (u - e^{i theta} v)/sqrt(2))`),
    each complex output has exactly ONE root-valued path from each of the `d/2` complex inputs. When all
    roots lie in `{+-1, +-i}` (`M = 2` or `M = 4`), multiplying `(vr, vi)` by `{+-1, +-i}` selects either
    `+-vr` or `+-vi` (never a nonzero linear combination of both!), so EVERY real output row receives
    exactly ONE real component per complex input pair (`d/2` nonzeros = `64` at `d = 128`) for BOTH `M = 2`
    and `M = 4` before `LR4`! What changes from `M = 2` to `M = 4` is graph parity connectivity
    (`connected_components`: `2 -> 1`; `cross_parity_energy_fraction`: `0.0 -> ~0.5`), whereas `M >= 8`
    non-axis roots (`cos theta != 0` and `sin theta != 0`) or adding `LR4` raises real-row `nnz` to `d` (`128`).
    """
    rng = np.random.default_rng(seed)
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    eye = np.eye(d, dtype=np.float32)
    u_lr = (rng.standard_normal((d, 4)) * (0.15 / math.sqrt(d))).astype(np.float32)
    v_lr = (rng.standard_normal((4, d)) * 0.15).astype(np.float32)
    lr4 = u_lr @ v_lr

    arms: dict[str, Any] = {}
    for m_roots in (2, 4, 8, 16):
        if m_roots == 2:
            # Mix +1 and -1 deterministically
            q_idx = rng.integers(0, 2, size=(k_c, d_c // 2), dtype=np.uint8)
        elif m_roots == 4:
            # Balanced {0, 1, 2, 3} -> {+1, +i, -1, -i} across stages so parity mixing is active
            q_idx = np.fromfunction(
                lambda s, j: ((s * 3 + j * 5 + 1) % 4), (k_c, d_c // 2), dtype=int
            ).astype(np.uint8)
        else:
            # Include non-axis roots (odd multiples of 2*pi/M) + general draws
            q_idx = rng.integers(0, m_roots, size=(k_c, d_c // 2), dtype=np.uint8)
            q_idx[0, :] = np.where((q_idx[0, :] % (m_roots // 4)) == 0, 1, q_idx[0, :])
        mat_r0 = np_complex_discrete_roots_forward(eye, q_idx, m_roots)
        mat_r4 = mat_r0 + lr4
        arms[f"Complex_Roots_M{m_roots}"] = {
            "n_roots": m_roots,
            "stages_k_c": k_c,
            "complex_pairs_d_c": d_c,
            "before_lr4_r0": measure_matrix_mixing_stats(mat_r0),
            "after_lr4_r4": measure_matrix_mixing_stats(mat_r4),
        }

    return {
        "width_d": d,
        "complex_pairs_d_c": d_c,
        "distinct_stride_stages_k_c": k_c,
        "complex_channel_pairing": "adjacent_(2j,2j+1)",
        "stage_stride_schedule": [1 << s for s in range(k_c)],
        "root_placement": "twiddle_on_second_branch_(u+-exp(i*theta)*v)/sqrt(2)",
        "arms": arms,
        "m2_before_lr4_real_row_nnz": arms["Complex_Roots_M2"]["before_lr4_r0"]["real_row_nnz_support"],
        "m4_before_lr4_real_row_nnz": arms["Complex_Roots_M4"]["before_lr4_r0"]["real_row_nnz_support"],
        "m2_before_lr4_components": arms["Complex_Roots_M2"]["before_lr4_r0"]["connected_components"],
        "m4_before_lr4_components": arms["Complex_Roots_M4"]["before_lr4_r0"]["connected_components"],
        "m4_after_lr4_real_row_nnz": arms["Complex_Roots_M4"]["after_lr4_r4"]["real_row_nnz_support"],
        "audit_finding_confirmed_both_m2_and_m4_have_d_over_2_real_nnz_before_lr4": (
            arms["Complex_Roots_M2"]["before_lr4_r0"]["real_row_nnz_support"] == float(d_c)
            and arms["Complex_Roots_M4"]["before_lr4_r0"]["real_row_nnz_support"] == float(d_c)
            and arms["Complex_Roots_M2"]["before_lr4_r0"]["connected_components"] == 2
            and arms["Complex_Roots_M4"]["before_lr4_r0"]["connected_components"] == 1
        ),
    }


def compute_operator_param_and_byte_budget(
    d: int,
    op_kind: str,
    r: int,
    use_a: bool = True,
    use_b: bool = True,
    n_roots: int = 0,
    angle_mode: str = "independent",
) -> dict[str, Any]:
    """Exact trainable parameter count, packed inference byte count, and arithmetic FLOP count
    for a single `d x d` structured or dense projection, charging permutations/fixed matrices
    and discrete phase bit-packing honestly."""
    k_r = int(round(math.log2(d)))
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))

    if op_kind == "dense":
        return {
            "trainable_params": d * d,
            "packed_bytes_fp16_base": 2 * d * d,
            "packed_bytes_fp32_base": 4 * d * d,
            "core_flops_per_token": 2 * d * d,
            "total_flops_per_token": 2 * d * d,
            "phase_angles_count": 0,
            "stages_count": 0,
        }

    diag_params = (d if use_a else 0) + (d if use_b else 0)
    lr_params = 2 * d * r if r > 0 else 0
    phase_params = 0
    phase_bits_total = 0
    fixed_extra_bytes = 0
    stages = 0
    core_flops = 0

    if op_kind == "diagonal_only":
        # Merge a*b into 1 vector at inference if r==0, else keep configured scales
        core_flops = 0
    elif op_kind == "lowrank_only":
        diag_params = 0
        core_flops = 0
    elif op_kind == "fwht":
        stages = k_r
        core_flops = d * k_r  # butterfly add/sub; global 2^{-k/2} folded into b
    elif op_kind == "hadamard_interleaved_signs":
        stages = 2 * k_r
        diag_params += d  # learned middle sign/scale vector s_mid
        core_flops = 2 * d * k_r + d
    elif op_kind in ("haar_synthesis", "dct_synthesis"):
        stages = k_r
        core_flops = 2 * (d - 1) if op_kind == "haar_synthesis" else int(2.5 * d * k_r)
    elif op_kind == "random_orthogonal":
        # Charge deterministic PRNG seed (8 B) separately from materialized matrix; report seed-regenerated bytes
        fixed_extra_bytes = 8
        core_flops = 2 * d * d
    elif op_kind == "signed_perm_piover2":
        # Charge full signed-permutation description: d * ceil(log2(d)) index bits + d sign bits!
        idx_bits = d * k_r + d
        fixed_extra_bytes = (idx_bits + 7) // 8
        stages = k_r
        core_flops = d
    elif op_kind == "real_givens":
        stages = k_r
        if angle_mode == "tied":
            phase_params = k_r
        elif angle_mode == "tiled_16":
            phase_params = k_r * min(16, d // 2)
        else:
            phase_params = (d * k_r) // 2
        phase_bits_total = 16 * phase_params  # fp16 stored angles (or precomputed cos/sin in RAM)
        core_flops = 3 * d * k_r  # 4 muls + 2 adds per pair = 6 * (d/2) * k_r
    elif op_kind.startswith("complex_"):
        stages = k_c
        n_angles = (d_c * k_c) // 2  # = d * log2(d/2) / 4
        if op_kind in ("complex_const_0", "complex_const_piover4", "complex_const_piover2"):
            phase_params = 0
            phase_bits_total = 0
        elif op_kind == "complex_frozen_rand":
            phase_params = 0
            bits_per_angle = int(round(math.log2(max(2, n_roots)))) if n_roots > 0 else 16
            phase_bits_total = n_angles * bits_per_angle
        elif op_kind == "complex_qat" or op_kind == "complex_ptq":
            phase_params = n_angles
            bits_per_angle = int(round(math.log2(n_roots)))
            phase_bits_total = n_angles * bits_per_angle
        elif op_kind == "complex_continuous":
            phase_params = n_angles
            phase_bits_total = 16 * n_angles
        else:
            raise ValueError(f"Unknown complex op_kind={op_kind!r}")
        # For M=2 or M=4, complex multiplication by {+-1, +-i} costs 0 muls (only swaps/signs + 4 adds/pair)!
        if n_roots in (2, 4) and op_kind in ("complex_qat", "complex_ptq", "complex_const_0", "complex_const_piover2"):
            core_flops = d * k_c  # 4 real add/subs per 4-real-channel complex butterfly pair = d * k_C!
        else:
            core_flops = (5 * d * k_c) // 2  # 4 muls + 6 adds per 4-real-channel complex butterfly pair
    else:
        raise ValueError(f"Unknown op_kind={op_kind!r}")

    phase_bytes = (phase_bits_total + 7) // 8
    trainable = diag_params + lr_params + phase_params
    packed_fp16 = 2 * (diag_params + lr_params) + phase_bytes + fixed_extra_bytes
    packed_fp32 = 4 * (diag_params + lr_params) + phase_bytes + fixed_extra_bytes
    total_flops = core_flops + (d if use_a else 0) + (d if use_b else 0) + (4 * d * r if r > 0 else 0)
    return {
        "trainable_params": int(trainable),
        "packed_bytes_fp16_base": int(packed_fp16),
        "packed_bytes_fp32_base": int(packed_fp32),
        "phase_bytes_packed": int(phase_bytes),
        "fixed_extra_bytes": int(fixed_extra_bytes),
        "core_flops_per_token": int(core_flops),
        "total_flops_per_token": int(total_flops),
        "phase_angles_count": int(phase_params),
        "stages_count": int(stages),
    }


# ============================================================================
# 2. Corpus Construction & Strict Whole-Document Split + Reversible BPE
# ============================================================================


@dataclass
class CorpusDocument:
    domain: str  # "prose" or "code"
    relpath: str
    sha256: str
    n_bytes: int
    token_ids: np.ndarray  # int32


def build_or_load_u1_corpus(repo_root: Path, cache_dir: Path, vocab_size: int = 2048) -> dict[str, Any]:
    """Collect, SHA-256-deduplicate, whole-document-split (`80/10/10`), and ByteLevel-BPE tokenize
    local prose (`.md`) and code (`.py`, `.rs`, `.lean`) documents across `llmopt` and read-only `../axiom`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    manifest_path = cache_dir / "corpus_manifest.json"

    prose_raw: list[tuple[str, str, str]] = []
    code_raw: list[tuple[str, str, str]] = []
    seen_sha: set[str] = set()
    dup_skipped = 0
    size_skipped = 0

    roots: list[tuple[Path, str]] = [(repo_root, "llmopt")]
    axiom_root = repo_root.parent / "axiom"
    if axiom_root.exists():
        roots.append((axiom_root, "axiom"))

    for r_path, tag in roots:
        for p in sorted(r_path.rglob("*")):
            if not p.is_file():
                continue
            rel = f"{tag}/{p.relative_to(r_path).as_posix()}"
            if any(ex in rel for ex in CORPUS_EXCLUDES):
                continue
            if p.suffix not in {".md", ".py", ".rs", ".lean"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 600 or len(txt) > 250_000:
                size_skipped += 1
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_sha:
                dup_skipped += 1
                continue
            seen_sha.add(h)
            if p.suffix == ".md":
                prose_raw.append((rel, h, txt))
            else:
                code_raw.append((rel, h, txt))

    # Deterministic hash subsample of code files to balance prose (~4.7 MB) and code (~6.9 MB):
    code_sel = [d for d in code_raw if (int(d[1][:8], 16) % 18) == 0]

    def _assign_split(sha_hex: str) -> str:
        bucket = int(hashlib.sha256(("u1-split:" + sha_hex).encode("utf-8")).hexdigest()[:8], 16) % 100
        return "train" if bucket < 80 else ("dev" if bucket < 90 else "sealed_test")

    raw_splits: dict[str, list[tuple[str, str, str, str]]] = {"train": [], "dev": [], "sealed_test": []}
    for dom, items in (("prose", prose_raw), ("code", code_sel)):
        for rel, h, txt in items:
            raw_splits[_assign_split(h)].append((dom, rel, h, txt))

    # Strictly enforce zero SHA-256 or path overlap across train / dev / sealed_test:
    h_tr = {x[2] for x in raw_splits["train"]}
    h_dv = {x[2] for x in raw_splits["dev"]}
    h_te = {x[2] for x in raw_splits["sealed_test"]}
    assert len(h_tr & h_dv) == 0 and len(h_tr & h_te) == 0 and len(h_dv & h_te) == 0

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|eos|>", "<|doc|>"],
            show_progress=False,
        )
        tok.train_from_iterator((x[3] for x in raw_splits["train"]), trainer=trainer)
        tok.save(str(tok_path))

    eos_id = int(tok.token_to_id("<|eos|>"))
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    docs_by_split: dict[str, list[CorpusDocument]] = {"train": [], "dev": [], "sealed_test": []}
    split_streams: dict[str, np.ndarray] = {}
    summary_stats: dict[str, Any] = {}

    # Deterministically shuffle training document order with fixed string seed before concatenating stream:
    rng_order = np.random.default_rng(20261219)
    for sp in ("train", "dev", "sealed_test"):
        entries = list(raw_splits[sp])
        if sp == "train":
            perm = rng_order.permutation(len(entries))
            entries = [entries[int(i)] for i in perm]
        stream_chunks: list[np.ndarray] = []
        for dom, rel, h, txt in entries:
            ids = np.array(tok.encode(txt).ids + [eos_id], dtype=np.int32)
            nb = len(txt.encode("utf-8"))
            docs_by_split[sp].append(CorpusDocument(dom, rel, h, nb, ids))
            stream_chunks.append(ids)
        split_streams[sp] = np.concatenate(stream_chunks, axis=0)

        prose_sub = [d for d in docs_by_split[sp] if d.domain == "prose"]
        code_sub = [d for d in docs_by_split[sp] if d.domain == "code"]
        summary_stats[sp] = {
            "total_docs": len(docs_by_split[sp]),
            "prose_docs": len(prose_sub),
            "code_docs": len(code_sub),
            "total_bytes": int(sum(d.n_bytes for d in docs_by_split[sp])),
            "prose_bytes": int(sum(d.n_bytes for d in prose_sub)),
            "code_bytes": int(sum(d.n_bytes for d in code_sub)),
            "total_tokens": int(len(split_streams[sp])),
            "prose_tokens": int(sum(len(d.token_ids) for d in prose_sub)),
            "code_tokens": int(sum(len(d.token_ids) for d in code_sub)),
        }

    manifest = {
        "vocab_size": int(tok.get_vocab_size()),
        "eos_token_id": eos_id,
        "tokenizer_type": "ByteLevel_BPE_trained_strictly_on_train_split",
        "tokenizer_sha256": tok_sha,
        "duplicates_excluded_pre_split": dup_skipped,
        "size_out_of_range_excluded": size_skipped,
        "zero_cross_split_hash_overlap": True,
        "splits": summary_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "tokenizer": tok,
        "manifest": manifest,
        "docs_by_split": docs_by_split,
        "streams": split_streams,
    }


# ============================================================================
# 3. MLX Batched Structured Projections & 4-Block Pre-Norm Causal Decoder
# ============================================================================


def _mlx_fwht_lastdim(z: mx.array, d: int) -> mx.array:
    k = int(round(math.log2(d)))
    orig = z.shape[:-1]
    y = z
    for s in range(k):
        span = 1 << s
        nb = d // (2 * span)
        y4 = y.reshape(*orig, nb, 2, span)
        u, v = y4[..., 0, :], y4[..., 1, :]
        y = mx.stack([(u + v) * INV_SQRT2_F32, (u - v) * INV_SQRT2_F32], axis=-2).reshape(*orig, d)
    return y


def _mlx_real_givens_batched(z: mx.array, cos_t: mx.array, sin_t: mx.array, P: int, d: int) -> mx.array:
    """`z`: `(..., P, d)`, `cos_t, sin_t`: `(P, k, d//2)`."""
    k = int(round(math.log2(d)))
    orig = z.shape[:-2]
    y = z
    for s in range(k):
        span = 1 << s
        nb = d // (2 * span)
        y5 = y.reshape(*orig, P, nb, 2, span)
        u, v = y5[..., 0, :], y5[..., 1, :]
        c = cos_t[:, s, :].reshape(P, nb, span)
        sn = sin_t[:, s, :].reshape(P, nb, span)
        u_new = u * c - v * sn
        v_new = u * sn + v * c
        y = mx.stack([u_new, v_new], axis=-2).reshape(*orig, P, d)
    return y


def _mlx_complex_phase_batched(z: mx.array, cos_t: mx.array, sin_t: mx.array, P: int, d: int) -> mx.array:
    """De-interleaved paired-real complex butterfly on `z` of shape `(..., P, d)`,
    `cos_t, sin_t` of shape `(P, k_C, d_C // 2)` where `d_C = d // 2`, `k_C = log2(d_C)`."""
    orig = z.shape[:-2]
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    z_pair = z.reshape(*orig, P, d_c, 2)
    zr = z_pair[..., 0]
    zi = z_pair[..., 1]
    for s in range(k_c):
        span = 1 << s
        nb = d_c // (2 * span)
        zr5 = zr.reshape(*orig, P, nb, 2, span)
        zi5 = zi.reshape(*orig, P, nb, 2, span)
        ur, vr = zr5[..., 0, :], zr5[..., 1, :]
        ui, vi = zi5[..., 0, :], zi5[..., 1, :]
        c = cos_t[:, s, :].reshape(P, nb, span)
        sn = sin_t[:, s, :].reshape(P, nb, span)
        wr = vr * c - vi * sn
        wi = vr * sn + vi * c
        zr = mx.stack([(ur + wr) * INV_SQRT2_F32, (ur - wr) * INV_SQRT2_F32], axis=-2).reshape(*orig, P, d_c)
        zi = mx.stack([(ui + wi) * INV_SQRT2_F32, (ui - wi) * INV_SQRT2_F32], axis=-2).reshape(*orig, P, d_c)
    return mx.stack([zr, zi], axis=-1).reshape(*orig, P, d)


class MLXBatchedStructuredProj(nn.Module):
    """Vectorized `P`-parallel `d x d` structured projections in MLX:
      `Y_p = ((X_p * a_p) B_p(theta_p)) * b_p + (X_p U_p) V_p`."""

    def __init__(
        self,
        P: int,
        d: int,
        op_kind: str,
        r: int = 0,
        use_a: bool = True,
        use_b: bool = True,
        n_roots: int = 0,
        angle_mode: str = "independent",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.P = P
        self.d = d
        self.op_kind = op_kind
        self.r = r
        self.use_a = use_a
        self.use_b = use_b
        self.n_roots = n_roots
        self.angle_mode = angle_mode
        self.k_r = int(round(math.log2(d)))
        self.d_c = d // 2
        self.k_c = int(round(math.log2(self.d_c)))

        rng = np.random.default_rng(seed)
        init_scale = 1.0 / math.sqrt(float(d))

        if op_kind == "dense":
            w_np = rng.normal(0.0, init_scale, size=(P, d, d)).astype(np.float32)
            self.W = mx.array(w_np)
            return

        if op_kind != "lowrank_only":
            if use_a:
                self.a = mx.ones((P, d), dtype=mx.float32)
            if use_b:
                # Output scale initialized near `1.0` (since orthonormal B already preserves 1/sqrt(d)-scaled activations or unit variance; we scale output by `1/sqrt(2*n_layers)` on residual projections or `1.0` standard)
                self.b = mx.array(rng.normal(1.0, 0.02, size=(P, d)).astype(np.float32))

        if r > 0:
            if op_kind == "lowrank_only":
                u_std = 1.0 / math.sqrt(float(d))
                v_std = 1.0 / math.sqrt(float(r))
                self.U = mx.array(rng.normal(0.0, u_std, size=(P, d, r)).astype(np.float32))
                self.V = mx.array(rng.normal(0.0, v_std, size=(P, r, d)).astype(np.float32))
            else:
                self.U = mx.array(rng.normal(0.0, init_scale, size=(P, d, r)).astype(np.float32))
                self.V = mx.zeros((P, r, d), dtype=mx.float32)

        if op_kind == "hadamard_interleaved_signs":
            s_init = rng.choice([-1.0, 1.0], size=(P, d)).astype(np.float32)
            self.s_mid = mx.array(s_init)
        elif op_kind in ("haar_synthesis", "dct_synthesis", "random_orthogonal"):
            mats = []
            for p_i in range(P):
                if op_kind == "haar_synthesis":
                    m = build_haar_wavelet_orthonormal(d).astype(np.float32)
                elif op_kind == "dct_synthesis":
                    m = build_dct2_orthonormal(d).astype(np.float32)
                else:
                    g = rng.standard_normal((d, d))
                    q_orth, r_mat = np.linalg.qr(g)
                    diag_sgn = np.sign(np.diag(r_mat))
                    diag_sgn[diag_sgn == 0] = 1.0
                    m = (q_orth * diag_sgn).astype(np.float32)
                mats.append(m)
            self._fixed_B = mx.array(np.stack(mats, axis=0))
            self.freeze(keys=["_fixed_B"], recurse=False)
        elif op_kind == "signed_perm_piover2":
            q_turns = (0.5 * math.pi) * rng.integers(0, 4, size=(P, self.k_r, d // 2)).astype(np.float32)
            self._fixed_cos = mx.array(np.cos(q_turns))
            self._fixed_sin = mx.array(np.sin(q_turns))
            self.freeze(keys=["_fixed_cos", "_fixed_sin"], recurse=False)
        elif op_kind == "real_givens":
            if angle_mode == "tied":
                th_shape = (P, self.k_r, 1)
            elif angle_mode == "tiled_16":
                th_shape = (P, self.k_r, min(16, d // 2))
            else:
                th_shape = (P, self.k_r, d // 2)
            self.theta = mx.array(rng.uniform(-0.25, 0.25, size=th_shape).astype(np.float32))
        elif op_kind.startswith("complex_"):
            th_shape = (P, self.k_c, self.d_c // 2)
            if op_kind == "complex_const_0":
                th_f = np.zeros(th_shape, dtype=np.float32)
                self._fixed_cos = mx.array(np.cos(th_f))
                self._fixed_sin = mx.array(np.sin(th_f))
                self.freeze(keys=["_fixed_cos", "_fixed_sin"], recurse=False)
            elif op_kind == "complex_const_piover4":
                th_f = np.full(th_shape, 0.25 * math.pi, dtype=np.float32)
                self._fixed_cos = mx.array(np.cos(th_f))
                self._fixed_sin = mx.array(np.sin(th_f))
                self.freeze(keys=["_fixed_cos", "_fixed_sin"], recurse=False)
            elif op_kind == "complex_const_piover2":
                th_f = np.full(th_shape, 0.5 * math.pi, dtype=np.float32)
                self._fixed_cos = mx.array(np.cos(th_f))
                self._fixed_sin = mx.array(np.sin(th_f))
                self.freeze(keys=["_fixed_cos", "_fixed_sin"], recurse=False)
            elif op_kind == "complex_frozen_rand":
                m_r = max(2, n_roots)
                q_idx = rng.integers(0, m_r, size=th_shape)
                th_f = ((2.0 * math.pi / float(m_r)) * q_idx).astype(np.float32)
                self._fixed_cos = mx.array(np.cos(th_f))
                self._fixed_sin = mx.array(np.sin(th_f))
                self.freeze(keys=["_fixed_cos", "_fixed_sin"], recurse=False)
            elif op_kind in ("complex_qat", "complex_continuous", "complex_ptq"):
                self.theta = mx.array(rng.uniform(-math.pi, math.pi, size=th_shape).astype(np.float32))
            else:
                raise ValueError(f"Unsupported complex op_kind={op_kind!r}")

    def _expand_real_theta(self) -> mx.array:
        half = self.d // 2
        if self.angle_mode == "tied":
            return mx.broadcast_to(self.theta, (self.P, self.k_r, half))
        if self.angle_mode == "tiled_16":
            tile = min(16, half)
            reps = half // tile
            return mx.tile(self.theta, (1, 1, reps))
        return self.theta

    def _effective_complex_cos_sin(self, precomputed: tuple[mx.array, mx.array] | None = None) -> tuple[mx.array, mx.array]:
        if precomputed is not None:
            return precomputed
        if hasattr(self, "_fixed_cos"):
            return self._fixed_cos, self._fixed_sin
        th = self.theta
        if self.op_kind in ("complex_qat", "complex_ptq") and self.n_roots >= 2:
            delta = float((2.0 * math.pi) / float(self.n_roots))
            # Straight-Through Estimator (STE): exact quantized forward, identity backward `dtheta_q/dtheta = 1`
            th_q = mx.round(th / delta) * delta
            th = mx.stop_gradient(th_q - th) + th
        return mx.cos(th), mx.sin(th)

    def precompute_twiddles(self) -> Any:
        """Precompute `(cos, sin)` or materialized dense matrix `W_eff` outside token decode loops."""
        if self.op_kind == "dense":
            return None
        if self.op_kind == "real_givens":
            th = self._expand_real_theta()
            c, s = mx.cos(th), mx.sin(th)
            mx.eval(c, s)
            return (c, s)
        if self.op_kind.startswith("complex_"):
            c, s = self._effective_complex_cos_sin(None)
            mx.eval(c, s)
            return (c, s)
        return None

    def materialize_dense_weights(self) -> mx.array:
        """Materialize the exact `P x d x d` effective weight matrix `W_eff` so `x @ W_eff == self(x)`."""
        if self.op_kind == "dense":
            return self.W
        eye = mx.broadcast_to(mx.eye(self.d, dtype=mx.float32)[:, None, :], (self.d, self.P, self.d))
        # Feeding rows of I_d through `self(eye)` produces `W_eff` with shape `(d, P, d)` -> transpose to `(P, d, d)`:
        out = self.forward_parallel(eye)
        w_eff = out.transpose(1, 0, 2)
        mx.eval(w_eff)
        return w_eff

    def forward_parallel(self, x_p: mx.array, twiddles: Any = None) -> mx.array:
        """`x_p`: `(..., P, d)` -> returns `(..., P, d)`."""
        orig = x_p.shape[:-2]
        n_tok = 1
        for dim_s in orig:
            n_tok *= dim_s
        flat_x = x_p.reshape(n_tok, self.P, self.d)

        if self.op_kind == "dense":
            # (P, n_tok, d) @ (P, d, d) -> (n_tok, P, d)
            y = (flat_x.transpose(1, 0, 2) @ self.W).transpose(1, 0, 2)
            return y.reshape(*orig, self.P, self.d)

        if self.op_kind == "lowrank_only":
            xp = flat_x.transpose(1, 0, 2)
            lr = ((xp @ self.U) @ self.V).transpose(1, 0, 2)
            return lr.reshape(*orig, self.P, self.d)

        z = flat_x * self.a if self.use_a else flat_x
        if self.op_kind == "diagonal_only":
            core = z
        elif self.op_kind == "fwht":
            core = _mlx_fwht_lastdim(z, self.d)
        elif self.op_kind == "hadamard_interleaved_signs":
            core = _mlx_fwht_lastdim(_mlx_fwht_lastdim(z, self.d) * self.s_mid, self.d)
        elif self.op_kind in ("haar_synthesis", "dct_synthesis", "random_orthogonal"):
            core = (z.transpose(1, 0, 2) @ self._fixed_B).transpose(1, 0, 2)
        elif self.op_kind == "signed_perm_piover2":
            core = _mlx_real_givens_batched(z, self._fixed_cos, self._fixed_sin, self.P, self.d)
        elif self.op_kind == "real_givens":
            if twiddles is not None:
                c, s = twiddles
            else:
                th = self._expand_real_theta()
                c, s = mx.cos(th), mx.sin(th)
            core = _mlx_real_givens_batched(z, c, s, self.P, self.d)
        elif self.op_kind.startswith("complex_"):
            c, s = self._effective_complex_cos_sin(twiddles)
            core = _mlx_complex_phase_batched(z, c, s, self.P, self.d)
        else:
            raise ValueError(f"Unsupported op_kind={self.op_kind!r}")

        y = core * self.b if self.use_b else core
        if self.r > 0:
            xp = flat_x.transpose(1, 0, 2)
            y = y + ((xp @ self.U) @ self.V).transpose(1, 0, 2)
        return y.reshape(*orig, self.P, self.d)

    def __call__(self, x: mx.array, broadcast_in: bool = True, sum_out: bool = False, twiddles: Any = None) -> mx.array:
        if broadcast_in:
            x_p = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.P, self.d))
        else:
            x_p = x
        y_p = self.forward_parallel(x_p, twiddles=twiddles)
        if sum_out:
            return mx.sum(y_p, axis=-2)
        return y_p


class MLXButterflyBlock(nn.Module):
    """Single pre-norm causal decoder block supporting `wo_only`, `qkvo`, `all_linear` (stacked 4xdxd MLP),
    and `all_linear_padded4d` (4dx4d padded MLP) scopes."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        scope: str,
        op_kind: str,
        r: int = 0,
        use_a: bool = True,
        use_b: bool = True,
        n_roots: int = 0,
        angle_mode: str = "independent",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.scope = scope
        self.ln1 = nn.RMSNorm(d)
        self.ln2 = nn.RMSNorm(d)
        self.rope = nn.RoPE(self.head_dim)

        qkv_op = op_kind if scope in ("qkvo", "all_linear", "all_linear_padded4d") else "dense"
        wo_op = op_kind if scope in ("wo_only", "qkvo", "all_linear", "all_linear_padded4d") else "dense"

        self.qkv_proj = MLXBatchedStructuredProj(
            3, d, qkv_op, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 11
        )
        self.wo_proj = MLXBatchedStructuredProj(
            1, d, wo_op, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 23
        )

        if scope == "all_linear":
            # Rectangular MLP via explicit 4-block d x d stacks (`fc1: d -> 4d`, `fc2: 4d -> d`):
            self.fc1_proj = MLXBatchedStructuredProj(
                4, d, op_kind, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 37
            )
            self.fc2_proj = MLXBatchedStructuredProj(
                4, d, op_kind, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 53
            )
        elif scope == "all_linear_padded4d":
            # Rectangular MLP via zero-padded 4d x 4d butterfly (charging all 4d parameters/ops!):
            self.fc1_pad_proj = MLXBatchedStructuredProj(
                1, 4 * d, op_kind, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 37
            )
            self.fc2_pad_proj = MLXBatchedStructuredProj(
                1, 4 * d, op_kind, r=r, use_a=use_a, use_b=use_b, n_roots=n_roots, angle_mode=angle_mode, seed=seed + 53
            )
        else:
            self.fc1_dense = nn.Linear(d, 4 * d, bias=False)
            self.fc2_dense = nn.Linear(4 * d, d, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None,
        kv_cache: tuple[mx.array, mx.array] | None = None,
        twiddles: dict[str, Any] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        B, L, D = x.shape
        h1 = self.ln1(x)
        qkv = self.qkv_proj(h1, broadcast_in=True, sum_out=False, twiddles=None if twiddles is None else twiddles.get("qkv"))
        q = qkv[:, :, 0, :].reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = qkv[:, :, 1, :].reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = qkv[:, :, 2, :].reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = 0 if kv_cache is None else kv_cache[0].shape[2]
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, L, D)
        wo_out = self.wo_proj(att, broadcast_in=True, sum_out=True, twiddles=None if twiddles is None else twiddles.get("wo"))
        x = x + wo_out

        h2 = self.ln2(x)
        if self.scope == "all_linear":
            m_hid = self.fc1_proj(
                h2, broadcast_in=True, sum_out=False, twiddles=None if twiddles is None else twiddles.get("fc1")
            )
            m_act = nn.gelu(m_hid)
            m_out = self.fc2_proj(
                m_act, broadcast_in=False, sum_out=True, twiddles=None if twiddles is None else twiddles.get("fc2")
            )
        elif self.scope == "all_linear_padded4d":
            pad_zeros = mx.zeros((B, L, 3 * D), dtype=h2.dtype)
            h2_pad = mx.concatenate([h2, pad_zeros], axis=-1)
            m_hid = self.fc1_pad_proj(
                h2_pad, broadcast_in=True, sum_out=True, twiddles=None if twiddles is None else twiddles.get("fc1")
            )
            m_act = nn.gelu(m_hid)
            m_out_full = self.fc2_pad_proj(
                m_act, broadcast_in=True, sum_out=True, twiddles=None if twiddles is None else twiddles.get("fc2")
            )
            m_out = m_out_full[:, :, :D]
        else:
            m_out = self.fc2_dense(nn.gelu(self.fc1_dense(h2)))
        x = x + m_out
        return x, new_cache


class MLXButterflyCausalLM(nn.Module):
    """Pre-norm causal decoder language model with tied input/output embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        scope: str = "all_linear",
        op_kind: str = "dense",
        r: int = 0,
        use_a: bool = True,
        use_b: bool = True,
        n_roots: int = 0,
        angle_mode: str = "independent",
        seed: int = 101,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.scope = scope
        self.op_kind = op_kind
        self.r = r
        self.use_a = use_a
        self.use_b = use_b
        self.n_roots = n_roots
        self.angle_mode = angle_mode

        rng = np.random.default_rng(seed)
        emb_w = rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(vocab_size, d)).astype(np.float32)
        self.emb = nn.Embedding(vocab_size, d)
        self.emb.weight = mx.array(emb_w)

        self.blocks = [
            MLXButterflyBlock(
                d=d,
                n_heads=n_heads,
                scope=scope,
                op_kind=op_kind,
                r=r,
                use_a=use_a,
                use_b=use_b,
                n_roots=n_roots,
                angle_mode=angle_mode,
                seed=seed + 1000 * (i + 1),
            )
            for i in range(n_layers)
        ]
        self.ln_f = nn.RMSNorm(d)

    def precompute_all_twiddles(self) -> list[dict[str, Any]]:
        out = []
        for blk in self.blocks:
            d_tw: dict[str, Any] = {
                "qkv": blk.qkv_proj.precompute_twiddles(),
                "wo": blk.wo_proj.precompute_twiddles(),
            }
            if self.scope == "all_linear":
                d_tw["fc1"] = blk.fc1_proj.precompute_twiddles()
                d_tw["fc2"] = blk.fc2_proj.precompute_twiddles()
            elif self.scope == "all_linear_padded4d":
                d_tw["fc1"] = blk.fc1_pad_proj.precompute_twiddles()
                d_tw["fc2"] = blk.fc2_pad_proj.precompute_twiddles()
            out.append(d_tw)
        return out

    def materialize_as_dense_lm(self) -> "MLXButterflyCausalLM":
        """Construct an exact materialized dense `MLXButterflyCausalLM` (`op_kind='dense'`) whose weights
        equal the exact effective matrices `W_eff` of every block in `self` (for implementation parity & speed testing)."""
        dense_lm = MLXButterflyCausalLM(
            vocab_size=self.vocab_size,
            d=self.d,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            scope="dense_all",
            op_kind="dense",
            seed=0,
        )
        dense_lm.emb.weight = self.emb.weight
        dense_lm.ln_f.weight = self.ln_f.weight
        for src_b, dst_b in zip(self.blocks, dense_lm.blocks):
            dst_b.ln1.weight = src_b.ln1.weight
            dst_b.ln2.weight = src_b.ln2.weight
            dst_b.qkv_proj.W = src_b.qkv_proj.materialize_dense_weights()
            dst_b.wo_proj.W = src_b.wo_proj.materialize_dense_weights()
            if self.scope == "all_linear":
                # fc1: (4, d, d) -> nn.Linear weight has shape (out_dims=4d, in_dims=d), where x @ weight.T == x @ W_concat
                w1 = src_b.fc1_proj.materialize_dense_weights()  # (4, d, d): x @ w1[p]
                # Concatenate along output axis -> (d, 4d) -> transpose to (4d, d) for nn.Linear:
                w1_cat = w1.transpose(1, 0, 2).reshape(self.d, 4 * self.d).T
                w2 = src_b.fc2_proj.materialize_dense_weights()  # (4, d, d): sum_p x_p @ w2[p]
                w2_cat = w2.reshape(4 * self.d, self.d).T
                dst_b.fc1_dense.weight = w1_cat
                dst_b.fc2_dense.weight = w2_cat
            elif self.scope == "all_linear_padded4d":
                w1_full = src_b.fc1_pad_proj.materialize_dense_weights()[0]  # (4d, 4d)
                w2_full = src_b.fc2_pad_proj.materialize_dense_weights()[0]  # (4d, 4d)
                dst_b.fc1_dense.weight = w1_full[: self.d, :].T
                dst_b.fc2_dense.weight = w2_full[:, : self.d].T
            else:
                dst_b.fc1_dense.weight = src_b.fc1_dense.weight
                dst_b.fc2_dense.weight = src_b.fc2_dense.weight
        mx.eval(dense_lm.parameters())
        return dense_lm

    def compute_model_storage_accounting(self) -> dict[str, Any]:
        """Compute exact total model trainable parameters and total serialized bytes (including tied embeddings,
        RMSNorms, untouched dense layers, and bit-packed structured projections)."""
        emb_params = self.vocab_size * self.d
        norm_params = (2 * self.n_layers + 1) * self.d

        dense_op = compute_operator_param_and_byte_budget(self.d, "dense", 0)
        str_op = compute_operator_param_and_byte_budget(
            self.d,
            self.op_kind,
            r=self.r,
            use_a=self.use_a,
            use_b=self.use_b,
            n_roots=self.n_roots,
            angle_mode=self.angle_mode,
        )

        if self.op_kind == "dense" or self.scope == "dense_all":
            proj_trainable_per_layer = 12 * dense_op["trainable_params"]
            proj_bytes_fp16_per_layer = 12 * dense_op["packed_bytes_fp16_base"]
            proj_bytes_fp32_per_layer = 12 * dense_op["packed_bytes_fp32_base"]
            proj_flops_per_layer = 12 * dense_op["total_flops_per_token"]
            phase_angles_total = 0
        elif self.scope == "wo_only":
            proj_trainable_per_layer = 11 * dense_op["trainable_params"] + str_op["trainable_params"]
            proj_bytes_fp16_per_layer = 11 * dense_op["packed_bytes_fp16_base"] + str_op["packed_bytes_fp16_base"]
            proj_bytes_fp32_per_layer = 11 * dense_op["packed_bytes_fp32_base"] + str_op["packed_bytes_fp32_base"]
            proj_flops_per_layer = 11 * dense_op["total_flops_per_token"] + str_op["total_flops_per_token"]
            phase_angles_total = self.n_layers * str_op["phase_angles_count"]
        elif self.scope == "qkvo":
            proj_trainable_per_layer = 8 * dense_op["trainable_params"] + 4 * str_op["trainable_params"]
            proj_bytes_fp16_per_layer = 8 * dense_op["packed_bytes_fp16_base"] + 4 * str_op["packed_bytes_fp16_base"]
            proj_bytes_fp32_per_layer = 8 * dense_op["packed_bytes_fp32_base"] + 4 * str_op["packed_bytes_fp32_base"]
            proj_flops_per_layer = 8 * dense_op["total_flops_per_token"] + 4 * str_op["total_flops_per_token"]
            phase_angles_total = self.n_layers * 4 * str_op["phase_angles_count"]
        elif self.scope == "all_linear":
            proj_trainable_per_layer = 12 * str_op["trainable_params"]
            proj_bytes_fp16_per_layer = 12 * str_op["packed_bytes_fp16_base"]
            proj_bytes_fp32_per_layer = 12 * str_op["packed_bytes_fp32_base"]
            proj_flops_per_layer = 12 * str_op["total_flops_per_token"]
            phase_angles_total = self.n_layers * 12 * str_op["phase_angles_count"]
        elif self.scope == "all_linear_padded4d":
            pad_op = compute_operator_param_and_byte_budget(
                4 * self.d,
                self.op_kind,
                r=self.r,
                use_a=self.use_a,
                use_b=self.use_b,
                n_roots=self.n_roots,
                angle_mode=self.angle_mode,
            )
            proj_trainable_per_layer = 4 * str_op["trainable_params"] + 2 * pad_op["trainable_params"]
            proj_bytes_fp16_per_layer = 4 * str_op["packed_bytes_fp16_base"] + 2 * pad_op["packed_bytes_fp16_base"]
            proj_bytes_fp32_per_layer = 4 * str_op["packed_bytes_fp32_base"] + 2 * pad_op["packed_bytes_fp32_base"]
            proj_flops_per_layer = 4 * str_op["total_flops_per_token"] + 2 * pad_op["total_flops_per_token"]
            phase_angles_total = self.n_layers * (4 * str_op["phase_angles_count"] + 2 * pad_op["phase_angles_count"])
        else:
            raise ValueError(f"Unknown scope={self.scope!r}")

        total_trainable = emb_params + norm_params + self.n_layers * proj_trainable_per_layer
        # Total model serialized bytes (charging tied embeddings + RMSNorms in every total, per relay L68!):
        total_bytes_fp16 = 2 * (emb_params + norm_params) + self.n_layers * proj_bytes_fp16_per_layer
        total_bytes_fp32 = 4 * (emb_params + norm_params) + self.n_layers * proj_bytes_fp32_per_layer
        non_emb_bytes_fp16 = 2 * norm_params + self.n_layers * proj_bytes_fp16_per_layer
        # AdamW optimizer state in fp32: master weights + m + v = 12 bytes per trainable parameter
        optimizer_state_bytes_fp32 = 8 * total_trainable

        return {
            "d": self.d,
            "n_layers": self.n_layers,
            "vocab_size": self.vocab_size,
            "tied_embedding_params": int(emb_params),
            "norm_params": int(norm_params),
            "total_trainable_params": int(total_trainable),
            "phase_angles_total": int(phase_angles_total),
            "total_serialized_bytes_fp16_container": int(total_bytes_fp16),
            "total_serialized_bytes_fp32_container": int(total_bytes_fp32),
            "non_embedding_serialized_bytes_fp16": int(non_emb_bytes_fp16),
            "optimizer_state_m_v_bytes_fp32": int(optimizer_state_bytes_fp32),
            "proj_flops_per_token": int(self.n_layers * proj_flops_per_layer),
        }

    def __call__(
        self,
        ids: mx.array,
        kv_caches: list[tuple[mx.array, mx.array]] | None = None,
        twiddles: list[dict[str, Any]] | None = None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        B, L = ids.shape
        x = self.emb(ids)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
        if kv_caches is not None and L > 1 and kv_caches[0][0].shape[2] > 0:
            prev_len = kv_caches[0][0].shape[2]
            zeros_pre = mx.zeros((L, prev_len), dtype=x.dtype)
            mask = mx.concatenate([zeros_pre, mask], axis=1)

        next_caches: list[tuple[mx.array, mx.array]] = []
        for idx, blk in enumerate(self.blocks):
            c_in = None if kv_caches is None else kv_caches[idx]
            tw_in = None if twiddles is None else twiddles[idx]
            x, c_out = blk(x, mask, kv_cache=c_in, twiddles=tw_in)
            next_caches.append(c_out)
        x = self.ln_f(x)
        logits = x @ self.emb.weight.T
        return logits, next_caches


# ============================================================================
# 4. Training, Exact Document-Level Evaluation & Paired Bootstrap Uncertainty
# ============================================================================


def build_deterministic_batches(
    train_stream: np.ndarray,
    n_steps: int,
    batch_size: int = 32,
    ctx_len: int = 256,
    seed: int = 101,
) -> np.ndarray:
    """Pre-slice `n_steps` batches of shape `(batch_size, ctx_len + 1)` from `train_stream`
    so every paired comparison arm sees the EXACT identical token stream in identical order."""
    rng = np.random.default_rng(seed)
    max_start = len(train_stream) - (ctx_len + 1)
    assert max_start > batch_size * 4
    starts = rng.integers(0, max_start, size=(n_steps, batch_size))
    offsets = np.arange(ctx_len + 1, dtype=np.int64)[None, None, :]
    return train_stream[starts[:, :, None] + offsets]


def train_mlx_butterfly_lm(
    model: MLXButterflyCausalLM,
    batches_np: np.ndarray,
    peak_lr: float = 2.5e-3,
    min_lr: float = 2.5e-4,
    weight_decay: float = 0.01,
    freeze_phases: bool = False,
) -> dict[str, Any]:
    """Train `model` on pre-built `batches_np` `(n_steps, B, L + 1)` with cosine warmup LR schedule."""
    if freeze_phases:
        for blk in model.blocks:
            for attr in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj", "fc1_pad_proj", "fc2_pad_proj"):
                if hasattr(blk, attr):
                    proj = getattr(blk, attr)
                    if hasattr(proj, "theta"):
                        proj.freeze(keys=["theta"], recurse=False)

    mx.eval(model.parameters())
    n_steps, B, Lp1 = batches_np.shape
    ctx_len = Lp1 - 1
    warmup = max(5, n_steps // 12)

    opt = optim.AdamW(learning_rate=peak_lr, weight_decay=weight_decay)

    def loss_fn(m: MLXButterflyCausalLM, batch: mx.array) -> mx.array:
        logits, _ = m(batch[:, :-1])
        return mx.mean(nn.losses.cross_entropy(logits, batch[:, 1:]))

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    losses: list[float] = []
    compile_first_step_ms = 0.0

    for step in range(n_steps):
        if step < warmup:
            lr = peak_lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, n_steps - warmup))
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        opt.learning_rate = lr

        ts0 = time.perf_counter()
        batch_mx = mx.array(batches_np[step])
        loss_val, grads = loss_and_grad(model, batch_mx)
        opt.update(model, grads)
        mx.eval(loss_val, model.parameters(), opt.state)
        if step == 0:
            compile_first_step_ms = (time.perf_counter() - ts0) * 1000.0
        if step == 0 or (step + 1) % 25 == 0 or step == n_steps - 1:
            losses.append(float(loss_val.item()))

    wall_s = time.perf_counter() - t0
    total_tokens = int(n_steps * B * ctx_len)
    peak_metal_bytes = int(mx.get_peak_memory())
    return {
        "n_steps": int(n_steps),
        "tokens_trained": total_tokens,
        "train_wall_s": round(wall_s, 3),
        "compile_first_step_ms": round(compile_first_step_ms, 2),
        "tokens_per_sec": round(total_tokens / max(1e-6, wall_s), 1),
        "final_batch_loss_nats": round(losses[-1], 5),
        "loss_curve_sampled": [round(v, 5) for v in losses],
        "peak_metal_memory_bytes": peak_metal_bytes,
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def evaluate_lm_per_document(
    model: MLXButterflyCausalLM,
    docs: list[CorpusDocument],
    ctx_len: int = 256,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate exact next-token cross-entropy on EVERY target token of EVERY whole document in `docs`
    without cross-document contamination, returning overall & per-domain `nats/token`, `bits/byte` (`BPB`),
    and per-document `(n_targets, n_bytes, sum_nll_nats)` arrays for paired document bootstrap CIs."""
    twiddles = model.precompute_all_twiddles()

    # Pack non-overlapping target windows of length <= ctx_len per document:
    chunks_in: list[np.ndarray] = []
    chunks_tgt: list[np.ndarray] = []
    chunks_len: list[int] = []
    chunks_doc_idx: list[int] = []

    for d_idx, doc in enumerate(docs):
        ids = doc.token_ids
        if len(ids) < 2:
            continue
        pos = 0
        # First window predicts ids[1 : min(len, ctx_len+1)] from ids[0 : min(len-1, ctx_len)]
        while pos < len(ids) - 1:
            end_tgt = min(len(ids), pos + ctx_len + 1)
            seg = ids[pos:end_tgt]
            m_len = len(seg) - 1
            buf_x = np.zeros(ctx_len, dtype=np.int32)
            buf_y = np.zeros(ctx_len, dtype=np.int32)
            buf_x[:m_len] = seg[:-1]
            buf_y[:m_len] = seg[1:]
            chunks_in.append(buf_x)
            chunks_tgt.append(buf_y)
            chunks_len.append(m_len)
            chunks_doc_idx.append(d_idx)
            pos += ctx_len

    doc_nll = np.zeros(len(docs), dtype=np.float64)
    doc_toks = np.zeros(len(docs), dtype=np.int64)
    doc_bytes = np.array([d.n_bytes for d in docs], dtype=np.int64)

    n_chunks = len(chunks_in)
    for start in range(0, n_chunks, eval_batch_size):
        end = min(n_chunks, start + eval_batch_size)
        bx = mx.array(np.stack(chunks_in[start:end], axis=0))
        by = mx.array(np.stack(chunks_tgt[start:end], axis=0))
        logits, _ = model(bx, twiddles=twiddles)
        ce = nn.losses.cross_entropy(logits, by, reduction="none")
        mx.eval(ce)
        ce_np = np.array(ce, dtype=np.float64)
        for local_i, global_i in enumerate(range(start, end)):
            valid_l = chunks_len[global_i]
            d_i = chunks_doc_idx[global_i]
            doc_nll[d_i] += float(np.sum(ce_np[local_i, :valid_l]))
            doc_toks[d_i] += valid_l

    def _agg(indices: list[int]) -> dict[str, float]:
        tot_nll = float(np.sum(doc_nll[indices]))
        tot_tok = int(np.sum(doc_toks[indices]))
        tot_b = int(np.sum(doc_bytes[indices]))
        nats_per_tok = tot_nll / max(1, tot_tok)
        bpb = (tot_nll / math.log(2.0)) / max(1, tot_b)
        return {
            "n_docs": len(indices),
            "target_tokens": tot_tok,
            "total_bytes": tot_b,
            "loss_nats_per_tok": round(nats_per_tok, 6),
            "perplexity": round(math.exp(min(20.0, nats_per_tok)), 4),
            "bits_per_byte": round(bpb, 6),
        }

    all_idx = list(range(len(docs)))
    prose_idx = [i for i, d in enumerate(docs) if d.domain == "prose"]
    code_idx = [i for i, d in enumerate(docs) if d.domain == "code"]
    return {
        "overall": _agg(all_idx),
        "prose": _agg(prose_idx),
        "code": _agg(code_idx),
        "_per_doc_nll": doc_nll,
        "_per_doc_toks": doc_toks,
        "_per_doc_bytes": doc_bytes,
        "_per_doc_domains": [d.domain for d in docs],
    }


def paired_document_bootstrap_ci(
    arm_evals: list[dict[str, Any]],
    ref_evals: list[dict[str, Any]],
    n_boot: int = 10_000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Paired document-level bootstrap across `len(arm_evals)` paired seeds on `len(docs)` held-out documents.
    For each document `j`, averages `(doc_nll_arm - doc_nll_ref)` across the paired seeds, then resamples
    documents with replacement `n_boot` times to obtain exact token-weighted excess loss `Delta L` (nats/token)
    and excess `Delta BPB` (bits/byte) overall and per domain."""
    assert len(arm_evals) == len(ref_evals) and len(arm_evals) >= 1
    n_seeds = len(arm_evals)
    doc_toks = ref_evals[0]["_per_doc_toks"]
    doc_bytes = ref_evals[0]["_per_doc_bytes"]
    domains = ref_evals[0]["_per_doc_domains"]

    mean_arm_nll = np.mean(np.stack([e["_per_doc_nll"] for e in arm_evals], axis=0), axis=0)
    mean_ref_nll = np.mean(np.stack([e["_per_doc_nll"] for e in ref_evals], axis=0), axis=0)
    diff_nll = mean_arm_nll - mean_ref_nll

    rng = np.random.default_rng(seed)

    def _boot_subset(indices: np.ndarray) -> dict[str, float]:
        sub_diff = diff_nll[indices]
        sub_tok = doc_toks[indices].astype(np.float64)
        sub_byt = doc_bytes[indices].astype(np.float64)
        obs_dnats = float(np.sum(sub_diff) / np.sum(sub_tok))
        obs_dbpb = float((np.sum(sub_diff) / math.log(2.0)) / np.sum(sub_byt))

        draws = rng.integers(0, len(indices), size=(n_boot, len(indices)))
        b_diff = np.sum(sub_diff[draws], axis=1)
        b_tok = np.sum(sub_tok[draws], axis=1)
        b_byt = np.sum(sub_byt[draws], axis=1)
        b_nats = b_diff / np.maximum(1.0, b_tok)
        b_bpb = (b_diff / math.log(2.0)) / np.maximum(1.0, b_byt)
        return {
            "mean_excess_nats_per_tok": round(obs_dnats, 6),
            "ci95_low_nats": round(float(np.percentile(b_nats, 2.5)), 6),
            "ci95_high_nats": round(float(np.percentile(b_nats, 97.5)), 6),
            "mean_excess_bpb": round(obs_dbpb, 6),
            "ci95_low_bpb": round(float(np.percentile(b_bpb, 2.5)), 6),
            "ci95_high_bpb": round(float(np.percentile(b_bpb, 97.5)), 6),
        }

    all_idx = np.arange(len(domains))
    prose_idx = np.array([i for i, dom in enumerate(domains) if dom == "prose"], dtype=np.int64)
    code_idx = np.array([i for i, dom in enumerate(domains) if dom == "code"], dtype=np.int64)

    per_seed_excess = [
        round(e_a["overall"]["loss_nats_per_tok"] - e_r["overall"]["loss_nats_per_tok"], 6)
        for e_a, e_r in zip(arm_evals, ref_evals)
    ]
    return {
        "n_paired_seeds": n_seeds,
        "per_seed_excess_nats_per_tok": per_seed_excess,
        "overall": _boot_subset(all_idx),
        "prose": _boot_subset(prose_idx),
        "code": _boot_subset(code_idx),
    }


def apply_holm_bonferroni_upper_bounds(
    candidates: dict[str, dict[str, Any]],
    arm_evals_map: dict[str, list[dict[str, Any]]],
    ref_evals: list[dict[str, Any]],
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261220,
) -> dict[str, float]:
    """Simultaneous / Holm-Bonferroni multiplicity-adjusted upper `(1 - alpha / m)` bootstrap bounds
    on overall excess `sealed_test` loss across all `m` confirmation candidates."""
    m = max(1, len(candidates))
    adj_alpha_each = alpha / float(m)  # Bonferroni-simultaneous two-sided `(1 - alpha/m)` upper percentile
    hi_pct = 100.0 * (1.0 - 0.5 * adj_alpha_each)
    rng = np.random.default_rng(seed)
    doc_toks = ref_evals[0]["_per_doc_toks"].astype(np.float64)
    mean_ref_nll = np.mean(np.stack([e["_per_doc_nll"] for e in ref_evals], axis=0), axis=0)
    out: dict[str, float] = {}
    for name in candidates:
        mean_arm_nll = np.mean(np.stack([e["_per_doc_nll"] for e in arm_evals_map[name]], axis=0), axis=0)
        diff = mean_arm_nll - mean_ref_nll
        draws = rng.integers(0, len(doc_toks), size=(n_boot, len(doc_toks)))
        b_nats = np.sum(diff[draws], axis=1) / np.maximum(1.0, np.sum(doc_toks[draws], axis=1))
        out[name] = round(float(np.percentile(b_nats, hi_pct)), 6)
    return out


# ============================================================================
# 5. Stage U1.0: Algebra, Mixing, Gradients, Surrogate Bias & Axiom IV=11
# ============================================================================


def run_u1_stage0_algebra_and_gradients() -> dict[str, Any]:
    """Execute all mathematical, numerical, gradient, surrogate-bias, discrete-export, and `axiom_sym`
    (`IV = 11`) checks before model training."""
    rng = np.random.default_rng(77)
    d = 128
    k_r = int(round(math.log2(d)))
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))

    # 1. Paired-real vs native complex128 + inverse/transpose checks (fp64 & fp32):
    x64 = rng.standard_normal((16, d)).astype(np.float64)
    th_r64 = rng.uniform(-math.pi, math.pi, size=(k_r, d // 2)).astype(np.float64)
    th_c64 = rng.uniform(-math.pi, math.pi, size=(k_c, d_c // 2)).astype(np.float64)

    y_rg = np_real_givens_butterfly_forward(x64, th_r64)
    x_rg_rec = np_real_givens_butterfly_inverse(y_rg, th_r64)
    mat_rg = np_real_givens_butterfly_forward(np.eye(d, dtype=np.float64), th_r64)
    mat_rg_inv = np_real_givens_butterfly_inverse(np.eye(d, dtype=np.float64), th_r64)

    y_c128 = np_complex_phase_butterfly_ref_c128(x64, th_c64)
    y_pair64 = np_complex_phase_butterfly_paired_real(x64, th_c64)
    y_pair32 = np_complex_phase_butterfly_paired_real(x64.astype(np.float32), th_c64.astype(np.float32))
    x_cp_rec = np_complex_phase_butterfly_inverse(y_pair64, th_c64)
    mat_cp = np_complex_phase_butterfly_paired_real(np.eye(d, dtype=np.float64), th_c64)
    mat_cp_inv = np_complex_phase_butterfly_inverse(np.eye(d, dtype=np.float64), th_c64)

    # Verify MLX batched operator matches NumPy reference:
    proj_rg_mlx = MLXBatchedStructuredProj(1, d, "real_givens", r=0, seed=1)
    proj_rg_mlx.a = mx.ones((1, d))
    proj_rg_mlx.b = mx.ones((1, d))
    proj_rg_mlx.theta = mx.array(th_r64.astype(np.float32)[None, :, :])
    y_rg_mlx = np.array(proj_rg_mlx(mx.array(x64.astype(np.float32)), sum_out=True))

    proj_cp_mlx = MLXBatchedStructuredProj(1, d, "complex_continuous", r=0, seed=2)
    proj_cp_mlx.a = mx.ones((1, d))
    proj_cp_mlx.b = mx.ones((1, d))
    proj_cp_mlx.theta = mx.array(th_c64.astype(np.float32)[None, :, :])
    y_cp_mlx = np.array(proj_cp_mlx(mx.array(x64.astype(np.float32)), sum_out=True))

    # 2. Critical Quarter-Turn Signed-Permutation & Roots-of-Unity Mixing Audit (`r = 0` vs `r = 4` at `d = 128`):
    a_diag = rng.uniform(0.5, 1.5, size=(d,))
    b_diag = rng.uniform(0.5, 1.5, size=(d,))
    th_qturn = (0.5 * math.pi) * rng.integers(0, 4, size=(k_r, d // 2)).astype(np.float64)
    mat_qturn_core = np_real_givens_butterfly_forward(np.eye(d, dtype=np.float64), th_qturn)
    mat_qturn_diag_r0 = (a_diag[:, None] * mat_qturn_core) * b_diag[None, :]
    u_r4 = rng.normal(0.0, 0.2, size=(d, 4))
    v_r4 = rng.normal(0.0, 0.2, size=(4, d))
    mat_qturn_diag_r4 = mat_qturn_diag_r0 + (u_r4 @ v_r4)

    mixing_table: dict[str, Any] = {
        "Real_Givens_QuarterTurn_Core_r0": measure_matrix_mixing_stats(mat_qturn_core),
        "Real_Givens_QuarterTurn_ScaledDiag_r0": measure_matrix_mixing_stats(mat_qturn_diag_r0),
        "Real_Givens_QuarterTurn_Plus_Rank4": measure_matrix_mixing_stats(mat_qturn_diag_r4),
        "Real_Givens_Const_Theta0_r0": measure_matrix_mixing_stats(
            np_real_givens_butterfly_forward(np.eye(d), np.zeros((k_r, d // 2)))
        ),
        "Real_Givens_Const_PiOver4_r0": measure_matrix_mixing_stats(
            np_real_givens_butterfly_forward(np.eye(d), np.full((k_r, d // 2), 0.25 * math.pi))
        ),
        "Real_Givens_Continuous_Rand_r0": measure_matrix_mixing_stats(mat_rg),
        "Complex_Const_Theta0_r0": measure_matrix_mixing_stats(
            np_complex_phase_butterfly_paired_real(np.eye(d), np.zeros((k_c, d_c // 2)))
        ),
        "Complex_Const_PiOver4_r0": measure_matrix_mixing_stats(
            np_complex_phase_butterfly_paired_real(np.eye(d), np.full((k_c, d_c // 2), 0.25 * math.pi))
        ),
        "Complex_Const_PiOver2_r0": measure_matrix_mixing_stats(
            np_complex_phase_butterfly_paired_real(np.eye(d), np.full((k_c, d_c // 2), 0.5 * math.pi))
        ),
        "Fixed_FWHT_r0": measure_matrix_mixing_stats(
            np.array(_mlx_fwht_lastdim(mx.eye(d, dtype=mx.float32), d), dtype=np.float64)
        ),
        "Corrected_Haar_Synthesis_r0": measure_matrix_mixing_stats(build_haar_wavelet_orthonormal(d)),
        "DCT_Synthesis_r0": measure_matrix_mixing_stats(build_dct2_orthonormal(d)),
    }
    for m_roots in (2, 4, 8, 16):
        q_m = rng.integers(0, m_roots, size=(k_c, d_c // 2))
        th_m = (2.0 * math.pi / float(m_roots)) * q_m
        mixing_table[f"Complex_Roots_M{m_roots}_r0"] = measure_matrix_mixing_stats(
            np_complex_phase_butterfly_paired_real(np.eye(d), th_m)
        )

    # 3. Central Finite-Difference vs Autodiff Check on Smooth Continuous Paths + STE Surrogate Bias & Discrete Export:
    d_fd = 16
    x_fd_np = rng.standard_normal((4, d_fd)).astype(np.float64)
    tgt_fd_np = rng.standard_normal((4, d_fd)).astype(np.float64)
    th_fd_rg = rng.uniform(-1.2, 1.2, size=(4, d_fd // 2)).astype(np.float64)
    th_fd_cp = rng.uniform(-1.2, 1.2, size=(3, d_fd // 4)).astype(np.float64)

    # Autodiff in MLX fp32 vs central finite difference in fp64:
    p_rg_fd = MLXBatchedStructuredProj(1, d_fd, "real_givens", r=0, seed=10)
    p_rg_fd.a = mx.ones((1, d_fd))
    p_rg_fd.b = mx.ones((1, d_fd))
    p_rg_fd.theta = mx.array(th_fd_rg.astype(np.float32)[None, :, :])

    def _loss_rg_mlx(m: MLXBatchedStructuredProj) -> mx.array:
        pred = m(mx.array(x_fd_np.astype(np.float32)), sum_out=True)
        diff = pred - mx.array(tgt_fd_np.astype(np.float32))
        return 0.5 * mx.sum(diff * diff)

    _, g_rg_mlx = nn.value_and_grad(p_rg_fd, _loss_rg_mlx)(p_rg_fd)
    mx.eval(g_rg_mlx)
    g_rg_auto = np.array(g_rg_mlx["theta"][0], dtype=np.float64)

    eps = 1e-6
    g_rg_fd = np.zeros_like(th_fd_rg)
    for idx in np.ndindex(th_fd_rg.shape):
        tp = th_fd_rg.copy()
        tm = th_fd_rg.copy()
        tp[idx] += eps
        tm[idx] -= eps
        lp = 0.5 * float(np.sum((np_real_givens_butterfly_forward(x_fd_np, tp) - tgt_fd_np) ** 2))
        lm = 0.5 * float(np.sum((np_real_givens_butterfly_forward(x_fd_np, tm) - tgt_fd_np) ** 2))
        g_rg_fd[idx] = (lp - lm) / (2.0 * eps)

    p_cp_fd = MLXBatchedStructuredProj(1, d_fd, "complex_continuous", r=0, seed=11)
    p_cp_fd.a = mx.ones((1, d_fd))
    p_cp_fd.b = mx.ones((1, d_fd))
    p_cp_fd.theta = mx.array(th_fd_cp.astype(np.float32)[None, :, :])

    def _loss_cp_mlx(m: MLXBatchedStructuredProj) -> mx.array:
        pred = m(mx.array(x_fd_np.astype(np.float32)), sum_out=True)
        diff = pred - mx.array(tgt_fd_np.astype(np.float32))
        return 0.5 * mx.sum(diff * diff)

    _, g_cp_mlx = nn.value_and_grad(p_cp_fd, _loss_cp_mlx)(p_cp_fd)
    mx.eval(g_cp_mlx)
    g_cp_auto = np.array(g_cp_mlx["theta"][0], dtype=np.float64)

    g_cp_fd = np.zeros_like(th_fd_cp)
    for idx in np.ndindex(th_fd_cp.shape):
        tp = th_fd_cp.copy()
        tm = th_fd_cp.copy()
        tp[idx] += eps
        tm[idx] -= eps
        lp = 0.5 * float(np.sum((np_complex_phase_butterfly_paired_real(x_fd_np, tp) - tgt_fd_np) ** 2))
        lm = 0.5 * float(np.sum((np_complex_phase_butterfly_paired_real(x_fd_np, tm) - tgt_fd_np) ** 2))
        g_cp_fd[idx] = (lp - lm) / (2.0 * eps)

    # Surrogate-gradient bias report + discrete integer-index exported inference check across M in {2, 4, 8, 16}:
    qat_surrogate_report: dict[str, Any] = {}
    for m_roots in (2, 4, 8, 16):
        delta = (2.0 * math.pi) / float(m_roots)
        p_qat = MLXBatchedStructuredProj(1, d_fd, "complex_qat", r=0, n_roots=m_roots, seed=20 + m_roots)
        p_qat.a = mx.ones((1, d_fd))
        p_qat.b = mx.ones((1, d_fd))
        p_qat.theta = mx.array(th_fd_cp.astype(np.float32)[None, :, :])

        loss_qat0, g_ste_tree = nn.value_and_grad(p_qat, _loss_cp_mlx)(p_qat)
        y_qat_fwd = np.array(p_qat(mx.array(x_fd_np.astype(np.float32)), sum_out=True))
        mx.eval(loss_qat0, g_ste_tree)
        g_ste = np.array(g_ste_tree["theta"][0], dtype=np.float64)

        # Compare STE gradient against smooth Fourier soft-quantizer `theta_tau = theta - (delta / 2pi) * tau * sin(2pi theta / delta)`:
        tau = 0.85
        g_fourier = np.zeros_like(th_fd_cp)
        for idx in np.ndindex(th_fd_cp.shape):
            tp = th_fd_cp.copy()
            tm = th_fd_cp.copy()
            tp[idx] += eps
            tm[idx] -= eps
            tp_s = tp - (delta / (2.0 * math.pi)) * tau * np.sin((2.0 * math.pi / delta) * tp)
            tm_s = tm - (delta / (2.0 * math.pi)) * tau * np.sin((2.0 * math.pi / delta) * tm)
            lp = 0.5 * float(np.sum((np_complex_phase_butterfly_paired_real(x_fd_np, tp_s) - tgt_fd_np) ** 2))
            lm = 0.5 * float(np.sum((np_complex_phase_butterfly_paired_real(x_fd_np, tm_s) - tgt_fd_np) ** 2))
            g_fourier[idx] = (lp - lm) / (2.0 * eps)

        cos_ste_vs_cont = float(
            np.sum(g_ste * g_cp_fd) / max(1e-18, np.linalg.norm(g_ste) * np.linalg.norm(g_cp_fd))
        )
        rel_bias_vs_cont = float(np.linalg.norm(g_ste - g_cp_fd) / max(1e-18, np.linalg.norm(g_cp_fd)))
        cos_ste_vs_fourier = float(
            np.sum(g_ste * g_fourier) / max(1e-18, np.linalg.norm(g_ste) * np.linalg.norm(g_fourier))
        )

        # Verify actual discrete exported integer-index inference matches QAT forward!
        q_idx = quantize_phase_indices(th_fd_cp.astype(np.float32), m_roots)
        y_disc = np_complex_discrete_roots_forward(x_fd_np.astype(np.float32), q_idx, m_roots)
        disc_parity_err = float(np.max(np.abs(y_qat_fwd - y_disc)))

        qat_surrogate_report[f"M{m_roots}"] = {
            "n_roots": m_roots,
            "bits_per_angle": int(round(math.log2(m_roots))),
            "cosine_sim_ste_vs_continuous_grad": round(cos_ste_vs_cont, 6),
            "rel_l2_bias_ste_vs_continuous_grad": round(rel_bias_vs_cont, 6),
            "cosine_sim_ste_vs_fourier_tau0p85_grad": round(cos_ste_vs_fourier, 6),
            "discrete_exported_index_inference_max_err_vs_qat": round(disc_parity_err, 9),
        }

    # 4. Read-only `axiom_sym` (`IV = 11`) Symbolic Verification of Ideal Algebra:
    axiom_build = Path.home() / "code" / "axiom" / "build-rel"
    axiom_report: dict[str, Any] = {"available": False}
    if axiom_build.exists():
        if str(axiom_build) not in sys.path:
            sys.path.insert(0, str(axiom_build))
        import axiom_sym as ax

        # Check 1: Single-stage complex butterfly norm identity (scaled by 2 to stay polynomial over Z[u,v,c,s]):
        # |(u + w v)|^2 + |(u - w v)|^2 == 2(|u|^2 + (c^2 + s^2)|v|^2)
        lhs_cb = (
            "((ur + (c * vr - s * vi)) * (ur + (c * vr - s * vi))) + "
            "((ui + (s * vr + c * vi)) * (ui + (s * vr + c * vi))) + "
            "((ur - (c * vr - s * vi)) * (ur - (c * vr - s * vi))) + "
            "((ui - (s * vr + c * vi)) * (ui - (s * vr + c * vi)))"
        )
        rhs_cb = "2 * (ur * ur + ui * ui + (c * c + s * s) * (vr * vr + vi * vi))"
        rep_cb = ax.classify_functional_equivalence(lhs_cb, rhs_cb, ["ur", "ui", "vr", "vi", "c", "s"])

        # Check 2: Real Givens norm identity: (u*c - v*s)^2 + (u*s + v*c)^2 == (c^2 + s^2)*(u^2 + v^2)
        lhs_rg = "((u * c - v * s) * (u * c - v * s)) + ((u * s + v * c) * (u * s + v * c))"
        rhs_rg = "(c * c + s * s) * (u * u + v * v)"
        rep_rg = ax.classify_functional_equivalence(lhs_rg, rhs_rg, ["u", "v", "c", "s"])

        # Check 3: 4th-root `omega = +i` (`c=0, s=1`) zero-mul swap equivalence `(vr*0 - vi*1, vr*1 + vi*0) == (-vi, vr)`:
        rep_i_re = ax.classify_functional_equivalence("(ur + (-vi))", "(ur + (0 * vr - 1 * vi))", ["ur", "vr", "vi"])
        rep_i_im = ax.classify_functional_equivalence("(ui + vr)", "(ui + (1 * vr + 0 * vi))", ["ui", "vr", "vi"])

        axiom_report = {
            "available": True,
            "interface_version": int(getattr(ax, "INTERFACE_VERSION", 11)),
            "complex_butterfly_norm_identity_classification": str(rep_cb.classification),
            "real_givens_norm_identity_classification": str(rep_rg.classification),
            "fourth_root_plus_i_swap_re_classification": str(rep_i_re.classification),
            "fourth_root_plus_i_swap_im_classification": str(rep_i_im.classification),
            "all_exact_identities": all(
                str(r.classification) == "EXACT_IDENTITY" for r in (rep_cb, rep_rg, rep_i_re, rep_i_im)
            ),
        }

    # 5. Parameter & op count table at d=128 (448 real Givens angles vs 384 complex butterfly angles):
    budget_table_d128 = {
        "dense": compute_operator_param_and_byte_budget(128, "dense", 0),
        "real_givens_indep_r0": compute_operator_param_and_byte_budget(128, "real_givens", 0, angle_mode="independent"),
        "real_givens_indep_r4": compute_operator_param_and_byte_budget(128, "real_givens", 4, angle_mode="independent"),
        "complex_qat_M2_r0": compute_operator_param_and_byte_budget(128, "complex_qat", 0, n_roots=2),
        "complex_qat_M4_r0": compute_operator_param_and_byte_budget(128, "complex_qat", 0, n_roots=4),
        "complex_qat_M16_r4": compute_operator_param_and_byte_budget(128, "complex_qat", 4, n_roots=16),
        "fwht_r4": compute_operator_param_and_byte_budget(128, "fwht", 4),
        "signed_perm_piover2_r0": compute_operator_param_and_byte_budget(128, "signed_perm_piover2", 0),
    }
    assert budget_table_d128["real_givens_indep_r0"]["phase_angles_count"] == (128 * 7) // 2 == 448
    assert budget_table_d128["complex_qat_M4_r0"]["phase_angles_count"] == (64 * 6) // 2 == 192

    return {
        "numerical_parity_d128": {
            "real_givens_inverse_roundtrip_err_f64": float(np.max(np.abs(x_rg_rec - x64))),
            "real_givens_transpose_vs_inverse_err_f64": float(np.max(np.abs(mat_rg.T - mat_rg_inv))),
            "real_givens_mlx_fp32_vs_np_f64_err": float(np.max(np.abs(y_rg_mlx - y_rg))),
            "complex_paired_real_f64_vs_c128_err": float(np.max(np.abs(y_pair64 - y_c128))),
            "complex_paired_real_f32_vs_c128_err": float(np.max(np.abs(y_pair32 - y_c128))),
            "complex_inverse_roundtrip_err_f64": float(np.max(np.abs(x_cp_rec - x64))),
            "complex_transpose_vs_inverse_err_f64": float(np.max(np.abs(mat_cp.T - mat_cp_inv))),
            "complex_mlx_fp32_vs_c128_err": float(np.max(np.abs(y_cp_mlx - y_c128))),
        },
        "quarter_turn_and_basis_mixing_audit_d128": mixing_table,
        "gradient_and_qat_surrogate_audit": {
            "predeclared_qat_estimator": "Straight-Through Estimator (STE): theta_q = Delta_M * round(theta / Delta_M), d(theta_q)/d(theta) = 1",
            "real_givens_autodiff_vs_central_fd_max_err": float(np.max(np.abs(g_rg_auto - g_rg_fd))),
            "complex_cont_autodiff_vs_central_fd_max_err": float(np.max(np.abs(g_cp_auto - g_cp_fd))),
            "qat_roots_of_unity_surrogate_and_export": qat_surrogate_report,
        },
        "axiom_iv11_ideal_algebra_checks": axiom_report,
        "single_projection_d128_param_byte_op_budgets": budget_table_d128,
    }


# ============================================================================
# 6. C++23 Fast Inference Benchmark & Causal / KV-Cache / Export Verification
# ============================================================================


_CPP_PHASE_BUTTERFLY_BENCH = r"""
#include <Accelerate/Accelerate.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static inline void real_givens_precomp_1d(
    const float* __restrict x,
    float* __restrict y,
    const float* __restrict cos_t,
    const float* __restrict sin_t,
    int d,
    int k
) {
    if (x != y) std::memcpy(y, x, (size_t)d * sizeof(float));
    const int half_d = d >> 1;
    for (int s = 0; s < k; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        const float* cs = cos_t + (size_t)s * half_d;
        const float* sn = sin_t + (size_t)s * half_d;
        int p_idx = 0;
        for (int base = 0; base < d; base += step) {
            for (int off = 0; off < span; ++off, ++p_idx) {
                const float u = y[base + off];
                const float v = y[base + span + off];
                const float c = cs[p_idx];
                const float si = sn[p_idx];
                y[base + off] = u * c - v * si;
                y[base + span + off] = u * si + v * c;
            }
        }
    }
}

static inline void real_givens_runtime_trig_1d(
    const float* __restrict x,
    float* __restrict y,
    const float* __restrict theta,
    int d,
    int k
) {
    if (x != y) std::memcpy(y, x, (size_t)d * sizeof(float));
    const int half_d = d >> 1;
    for (int s = 0; s < k; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        const float* th = theta + (size_t)s * half_d;
        int p_idx = 0;
        for (int base = 0; base < d; base += step) {
            for (int off = 0; off < span; ++off, ++p_idx) {
                const float u = y[base + off];
                const float v = y[base + span + off];
                const float c = std::cos(th[p_idx]);
                const float si = std::sin(th[p_idx]);
                y[base + off] = u * c - v * si;
                y[base + span + off] = u * si + v * c;
            }
        }
    }
}

// Packed 2-bit 4th-roots-of-unity (`M = 4`, 4 phase codes per byte!) complex butterfly:
// Global `(1/sqrt(2))^{k_C}` folded into right diagonal `b_folded` so core uses ZERO multiplications!
static inline void complex_m4_packed2bit_1d(
    const float* __restrict x,
    float* __restrict y,
    const uint8_t* __restrict packed_q2,
    int d,
    int k_c
) {
    if (x != y) std::memcpy(y, x, (size_t)d * sizeof(float));
    const int d_c = d >> 1;
    int bit_pos = 0;
    for (int s = 0; s < k_c; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        for (int base = 0; base < d_c; base += step) {
            for (int off = 0; off < span; ++off, ++bit_pos) {
                const uint8_t code = (packed_q2[bit_pos >> 2] >> ((bit_pos & 3) << 1)) & 3u;
                const int idx_u = (base + off) << 1;
                const int idx_v = (base + span + off) << 1;
                const float ur = y[idx_u], ui = y[idx_u + 1];
                const float vr = y[idx_v], vi = y[idx_v + 1];
                float wr, wi;
                if (code == 0u) { wr = vr; wi = vi; }
                else if (code == 1u) { wr = -vi; wi = vr; }
                else if (code == 2u) { wr = -vr; wi = -vi; }
                else { wr = vi; wi = -vr; }
                y[idx_u] = ur + wr;
                y[idx_u + 1] = ui + wi;
                y[idx_v] = ur - wr;
                y[idx_v + 1] = ui - wi;
            }
        }
    }
}

extern "C" int bench_phase_butterflies(int d, int iters, double* out_us, double* out_max_err) {
    int k = 0;
    while ((1 << k) < d) ++k;
    if ((1 << k) != d || d < 4) return -1;
    const int k_c = k - 1;
    const int n_rg = (d >> 1) * k;
    const int n_cp = (d >> 2) * k_c;
    const int r = 4;

    std::mt19937 rng(20261219 + d);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qdist(0, 3);

    std::vector<float> x(d), a(d), b(d), b_folded(d), U((size_t)d * r), V((size_t)r * d);
    std::vector<float> theta_rg(n_rg), cos_rg(n_rg), sin_rg(n_rg);
    std::vector<uint8_t> q_raw(n_cp), q_packed((n_cp + 3) / 4, 0u);
    for (int i = 0; i < d; ++i) {
        x[i] = dist(rng);
        a[i] = 0.8f + 0.4f * dist(rng);
        b[i] = 0.8f + 0.4f * dist(rng);
        b_folded[i] = b[i] * std::pow(0.7071067811865475f, (float)k_c);
    }
    for (size_t i = 0; i < U.size(); ++i) { U[i] = 0.05f * dist(rng); V[i] = 0.05f * dist(rng); }
    for (int i = 0; i < n_rg; ++i) {
        theta_rg[i] = dist(rng);
        cos_rg[i] = std::cos(theta_rg[i]);
        sin_rg[i] = std::sin(theta_rg[i]);
    }
    for (int i = 0; i < n_cp; ++i) {
        uint8_t c = (uint8_t)qdist(rng);
        q_raw[i] = c;
        q_packed[i >> 2] |= (uint8_t)(c << ((i & 3) << 1));
    }

    // Materialize exact W_rg and W_m4 (row-major: y = x @ W -> W^T x via cblas_sgemv CblasTrans):
    std::vector<float> W_rg((size_t)d * d, 0.0f), W_m4((size_t)d * d, 0.0f);
    std::vector<float> ei(d, 0.0f), tmp(d, 0.0f), lr_r(r, 0.0f);
    for (int row = 0; row < d; ++row) {
        std::fill(ei.begin(), ei.end(), 0.0f);
        ei[row] = a[row];
        real_givens_precomp_1d(ei.data(), tmp.data(), cos_rg.data(), sin_rg.data(), d, k);
        for (int col = 0; col < d; ++col) {
            float lr = 0.0f;
            for (int kk = 0; kk < r; ++kk) lr += U[(size_t)row * r + kk] * V[(size_t)kk * d + col];
            W_rg[(size_t)row * d + col] = tmp[col] * b[col] + lr;
        }
        std::fill(ei.begin(), ei.end(), 0.0f);
        ei[row] = a[row];
        complex_m4_packed2bit_1d(ei.data(), tmp.data(), q_packed.data(), d, k_c);
        for (int col = 0; col < d; ++col) {
            float lr = 0.0f;
            for (int kk = 0; kk < r; ++kk) lr += U[(size_t)row * r + kk] * V[(size_t)kk * d + col];
            W_m4[(size_t)row * d + col] = tmp[col] * b_folded[col] + lr;
        }
    }

    std::vector<float> y_blas_rg(d), y_blas_m4(d), y_fast_pre(d), y_fast_trig(d), y_fast_m4(d), sc(d);
    cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_rg.data(), d, x.data(), 1, 0.0f, y_blas_rg.data(), 1);
    cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_m4.data(), d, x.data(), 1, 0.0f, y_blas_m4.data(), 1);

    auto run_rg_pre = [&](float* out) {
        for (int i = 0; i < d; ++i) sc[i] = x[i] * a[i];
        real_givens_precomp_1d(sc.data(), out, cos_rg.data(), sin_rg.data(), d, k);
        for (int kk = 0; kk < r; ++kk) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += x[i] * U[(size_t)i * r + kk];
            lr_r[kk] = s;
        }
        for (int i = 0; i < d; ++i) {
            float v = out[i] * b[i];
            for (int kk = 0; kk < r; ++kk) v += lr_r[kk] * V[(size_t)kk * d + i];
            out[i] = v;
        }
    };
    auto run_rg_trig = [&](float* out) {
        for (int i = 0; i < d; ++i) sc[i] = x[i] * a[i];
        real_givens_runtime_trig_1d(sc.data(), out, theta_rg.data(), d, k);
        for (int kk = 0; kk < r; ++kk) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += x[i] * U[(size_t)i * r + kk];
            lr_r[kk] = s;
        }
        for (int i = 0; i < d; ++i) {
            float v = out[i] * b[i];
            for (int kk = 0; kk < r; ++kk) v += lr_r[kk] * V[(size_t)kk * d + i];
            out[i] = v;
        }
    };
    auto run_m4 = [&](float* out) {
        for (int i = 0; i < d; ++i) sc[i] = x[i] * a[i];
        complex_m4_packed2bit_1d(sc.data(), out, q_packed.data(), d, k_c);
        for (int kk = 0; kk < r; ++kk) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += x[i] * U[(size_t)i * r + kk];
            lr_r[kk] = s;
        }
        for (int i = 0; i < d; ++i) {
            float v = out[i] * b_folded[i];
            for (int kk = 0; kk < r; ++kk) v += lr_r[kk] * V[(size_t)kk * d + i];
            out[i] = v;
        }
    };

    run_rg_pre(y_fast_pre.data());
    run_rg_trig(y_fast_trig.data());
    run_m4(y_fast_m4.data());

    double err_pre = 0.0, err_trig = 0.0, err_m4 = 0.0;
    for (int i = 0; i < d; ++i) {
        err_pre = std::max(err_pre, (double)std::abs(y_fast_pre[i] - y_blas_rg[i]));
        err_trig = std::max(err_trig, (double)std::abs(y_fast_trig[i] - y_blas_rg[i]));
        err_m4 = std::max(err_m4, (double)std::abs(y_fast_m4[i] - y_blas_m4[i]));
    }
    out_max_err[0] = err_pre;
    out_max_err[1] = err_trig;
    out_max_err[2] = err_m4;

    volatile float sink = 0.0f;
    for (int w = 0; w < 20; ++w) {
        cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_m4.data(), d, x.data(), 1, 0.0f, y_blas_m4.data(), 1);
        run_rg_pre(y_fast_pre.data());
        run_rg_trig(y_fast_trig.data());
        run_m4(y_fast_m4.data());
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        x[it & (d - 1)] += 1e-7f;
        cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_m4.data(), d, x.data(), 1, 0.0f, y_blas_m4.data(), 1);
        sink += y_blas_m4[it & (d - 1)];
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        x[it & (d - 1)] += 1e-7f;
        run_rg_pre(y_fast_pre.data());
        sink += y_fast_pre[it & (d - 1)];
    }
    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        x[it & (d - 1)] += 1e-7f;
        run_rg_trig(y_fast_trig.data());
        sink += y_fast_trig[it & (d - 1)];
    }
    auto t3 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        x[it & (d - 1)] += 1e-7f;
        run_m4(y_fast_m4.data());
        sink += y_fast_m4[it & (d - 1)];
    }
    auto t4 = std::chrono::steady_clock::now();
    if (sink == -123456789.0f) std::printf("%f\n", (double)sink);

    out_us[0] = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters; // materialized BLAS GEMV
    out_us[1] = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters; // Givens precomputed twiddles
    out_us[2] = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters; // Givens runtime cos/sin
    out_us[3] = std::chrono::duration<double, std::micro>(t4 - t3).count() / iters; // Packed 2-bit M=4 complex butterfly
    return 0;
}
"""


def benchmark_cpp23_phase_kernels_64_to_4096() -> dict[str, Any]:
    """Compile and benchmark C++23 batch-1 projections (`d in {64, 128, 256, 512, 1024, 2048, 4096}`):
      - Materialized Accelerate BLAS `cblas_sgemv`,
      - Real Givens + diag + LR4 with precomputed twiddles,
      - Real Givens + diag + LR4 with runtime `std::cos`/`std::sin`,
      - Packed 2-bit 4th-roots-of-unity (`M=4`, `4` angles/byte, folded global scale) Complex Butterfly + diag + LR4!"""
    with tempfile.TemporaryDirectory(prefix="phase_u1_cpp_") as td:
        td_p = Path(td)
        src_p = td_p / "bench_u1.cpp"
        dylib_p = td_p / "libbench_u1.dylib"
        src_p.write_text(_CPP_PHASE_BUTTERFLY_BENCH, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-shared", "-fPIC", "-framework", "Accelerate", str(src_p), "-o", str(dylib_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ctypes.CDLL(str(dylib_p))
        fn = lib.bench_phase_butterflies
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
        fn.restype = ctypes.c_int

        rows: list[dict[str, Any]] = []
        for d in (64, 128, 256, 512, 1024, 2048, 4096):
            iters = 4000 if d <= 256 else (1500 if d <= 1024 else 400)
            out_us = (ctypes.c_double * 4)()
            out_err = (ctypes.c_double * 3)()
            rc = fn(d, iters, out_us, out_err)
            assert rc == 0
            blas_us = float(out_us[0])
            pre_us = float(out_us[1])
            trig_us = float(out_us[2])
            m4_us = float(out_us[3])
            rows.append(
                {
                    "d": d,
                    "materialized_blas_gemv_us": round(blas_us, 4),
                    "real_givens_precomputed_twiddles_us": round(pre_us, 4),
                    "real_givens_runtime_trig_us": round(trig_us, 4),
                    "complex_m4_packed2bit_us": round(m4_us, 4),
                    "runtime_trig_slowdown_vs_precomputed_x": round(trig_us / max(1e-9, pre_us), 3),
                    "speedup_givens_precomp_vs_blas_x": round(blas_us / max(1e-9, pre_us), 3),
                    "speedup_complex_m4_packed2bit_vs_blas_x": round(blas_us / max(1e-9, m4_us), 3),
                    "max_equiv_err_precomp": round(float(out_err[0]), 8),
                    "max_equiv_err_runtime_trig": round(float(out_err[1]), 8),
                    "max_equiv_err_complex_m4_packed2bit": round(float(out_err[2]), 8),
                }
            )
    return {"batch1_cpp23_projection_scaling_64_to_4096": rows}


def verify_causal_mask_and_kv_cache_and_benchmark_e2e_decode(
    model: MLXButterflyCausalLM,
    prompt_ids: np.ndarray,
    gen_tokens: int = 48,
) -> dict[str, Any]:
    """Verify:
      1. Causal masking invariance: altering future tokens `> t` alters logits at `<= t` by `< 1e-5`.
      2. Incremental KV-cached token-by-token decode vs full-sequence parallel forward parity (`0` greedy flips, `< 5e-5` max logit diff).
      3. End-to-end prefill & KV-cached decode tok/s comparing (a) fast butterfly (`precomputed twiddles` vs `runtime trig`)
         and (b) exact materialized dense `W_eff` form of the SAME trained checkpoint!"""
    twiddles = model.precompute_all_twiddles()
    p_len = min(32, len(prompt_ids))
    ids_base = prompt_ids[:p_len].copy()
    ids_pert = ids_base.copy()
    ids_pert[p_len // 2 :] = (ids_pert[p_len // 2 :] + 17) % model.vocab_size

    logits_base, _ = model(mx.array(ids_base[None, :]), twiddles=twiddles)
    logits_pert, _ = model(mx.array(ids_pert[None, :]), twiddles=twiddles)
    mx.eval(logits_base, logits_pert)
    causal_err = float(
        np.max(np.abs(np.array(logits_base[:, : p_len // 2, :]) - np.array(logits_pert[:, : p_len // 2, :])))
    )

    # Incremental KV-cached greedy generation vs parallel full-sequence forward:
    def _decode_run(m: MLXButterflyCausalLM, use_precomp: bool) -> tuple[list[int], float, float]:
        tw = m.precompute_all_twiddles() if use_precomp else None
        # Warmup
        lg_w, c_w = m(mx.array(ids_base[None, :]), twiddles=tw)
        nxt_w = mx.argmax(lg_w[:, -1:, :], axis=-1)
        lg_w2, _ = m(nxt_w, kv_caches=c_w, twiddles=tw)
        mx.eval(lg_w2)

        t_pre0 = time.perf_counter()
        lg, caches = m(mx.array(ids_base[None, :]), twiddles=tw)
        nxt = mx.argmax(lg[:, -1:, :], axis=-1)
        mx.eval(nxt, caches)
        ttft_ms = (time.perf_counter() - t_pre0) * 1000.0

        emitted = [int(nxt.item())]
        t_dec0 = time.perf_counter()
        cur = nxt
        for _ in range(gen_tokens - 1):
            lg_step, caches = m(cur, kv_caches=caches, twiddles=tw)
            cur = mx.argmax(lg_step[:, -1:, :], axis=-1)
            mx.eval(cur, caches)
            emitted.append(int(cur.item()))
        dec_wall_s = time.perf_counter() - t_dec0
        tok_per_s = float(gen_tokens - 1) / max(1e-9, dec_wall_s)
        return emitted, ttft_ms, tok_per_s

    emitted_fast_pre, ttft_fast_pre_ms, tps_fast_pre = _decode_run(model, use_precomp=True)
    emitted_fast_rt, ttft_fast_rt_ms, tps_fast_rt = _decode_run(model, use_precomp=False)

    # Parallel full-sequence verification on `[ids_base, emitted_fast_pre[:-1]]`:
    full_seq = np.concatenate([ids_base, np.array(emitted_fast_pre[:-1], dtype=np.int32)], axis=0)
    full_logits, _ = model(mx.array(full_seq[None, :]), twiddles=twiddles)
    mx.eval(full_logits)
    full_greedy = [int(v) for v in np.argmax(np.array(full_logits[0, p_len - 1 :, :]), axis=-1)]
    kv_vs_parallel_flips = sum(1 for a, b in zip(emitted_fast_pre, full_greedy) if a != b)

    # Materialize exact dense `W_eff` version of this SAME trained structured model:
    dense_equiv = model.materialize_as_dense_lm()
    dense_full_logits, _ = dense_equiv(mx.array(full_seq[None, :]))
    mx.eval(dense_full_logits)
    mat_vs_fast_logit_err = float(np.max(np.abs(np.array(full_logits) - np.array(dense_full_logits))))
    emitted_mat, ttft_mat_ms, tps_mat = _decode_run(dense_equiv, use_precomp=False)
    mat_vs_fast_flips = sum(1 for a, b in zip(emitted_fast_pre, emitted_mat) if a != b)

    return {
        "causal_mask_max_past_logit_diff": round(causal_err, 9),
        "kv_cache_vs_parallel_greedy_token_flips": int(kv_vs_parallel_flips),
        "materialized_dense_vs_fast_max_logit_err": round(mat_vs_fast_logit_err, 7),
        "materialized_dense_vs_fast_greedy_token_flips": int(mat_vs_fast_flips),
        "fast_precomputed_twiddles_ttft_ms": round(ttft_fast_pre_ms, 3),
        "fast_precomputed_twiddles_decode_tok_per_s": round(tps_fast_pre, 2),
        "fast_runtime_trig_ttft_ms": round(ttft_fast_rt_ms, 3),
        "fast_runtime_trig_decode_tok_per_s": round(tps_fast_rt, 2),
        "materialized_dense_ttft_ms": round(ttft_mat_ms, 3),
        "materialized_dense_decode_tok_per_s": round(tps_mat, 2),
        "fast_vs_materialized_mlx_decode_speed_ratio_x": round(tps_fast_pre / max(1e-9, tps_mat), 4),
    }


def export_discrete_phase_checkpoint_and_verify(
    model: MLXButterflyCausalLM,
    export_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Export reproducible checkpoint (`safetensors`/`npz` weights + bit-packed discrete root-of-unity phase `.bin`
    + exact layer shape & phase histogram manifest), reload discrete phases from packed bytes, and verify
    zero forward discrepancy against QAT inference!"""
    export_dir.mkdir(parents=True, exist_ok=True)
    flat_params = dict(mlx.utils.tree_flatten(model.parameters()))
    npz_dict = {k: np.array(v) for k, v in flat_params.items()}
    ckpt_path = export_dir / f"{tag}_weights.npz"
    np.savez_compressed(ckpt_path, **npz_dict)

    n_roots = max(2, model.n_roots) if model.n_roots > 0 else 16
    bits_per_code = int(round(math.log2(n_roots)))
    codes_per_byte = 8 // bits_per_code

    packed_blobs: list[bytes] = []
    layer_histograms: dict[str, dict[str, int]] = {}
    max_reload_err = 0.0
    rng = np.random.default_rng(31415)
    x_probe = rng.standard_normal((4, model.d)).astype(np.float32)

    for b_idx, blk in enumerate(model.blocks):
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            if not hasattr(blk, p_name):
                continue
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            if not hasattr(proj, "theta") or not proj.op_kind.startswith("complex_"):
                continue
            th_np = np.array(proj.theta, dtype=np.float32)  # (P, k_c, d_c//2)
            q_codes = quantize_phase_indices(th_np, n_roots)
            vals, cnts = np.unique(q_codes, return_counts=True)
            layer_histograms[f"block{b_idx}_{p_name}"] = {f"root_{int(v)}": int(c) for v, c in zip(vals, cnts)}

            flat_q = q_codes.reshape(-1)
            n_bytes = (len(flat_q) + codes_per_byte - 1) // codes_per_byte
            packed = np.zeros(n_bytes, dtype=np.uint8)
            mask = (1 << bits_per_code) - 1
            for i_code, code_val in enumerate(flat_q):
                byte_i = i_code // codes_per_byte
                shift = (i_code % codes_per_byte) * bits_per_code
                packed[byte_i] |= np.uint8((int(code_val) & mask) << shift)
            packed_blobs.append(packed.tobytes())

            # Unpack from bytes and verify discrete root forward vs QAT MLX forward on slice 0:
            unpacked = np.zeros(len(flat_q), dtype=np.uint8)
            for i_code in range(len(flat_q)):
                byte_i = i_code // codes_per_byte
                shift = (i_code % codes_per_byte) * bits_per_code
                unpacked[i_code] = np.uint8((int(packed[byte_i]) >> shift) & mask)
            q_reloaded = unpacked.reshape(q_codes.shape)
            assert np.array_equal(q_reloaded, q_codes)

            # Verify core butterfly output on slice 0:
            y_disc0 = np_complex_discrete_roots_forward(x_probe, q_reloaded[0], n_roots)
            delta = (2.0 * math.pi) / float(n_roots)
            th_q0 = np.rint(th_np[0] / delta) * delta
            y_qat0 = np_complex_phase_butterfly_paired_real(x_probe, th_q0.astype(np.float32))
            max_reload_err = max(max_reload_err, float(np.max(np.abs(y_disc0 - y_qat0))))

    bin_path = export_dir / f"{tag}_discrete_phases_M{n_roots}.bin"
    full_blob = b"".join(packed_blobs)
    bin_path.write_bytes(full_blob)

    manifest = {
        "tag": tag,
        "d": model.d,
        "n_layers": model.n_layers,
        "n_heads": model.n_heads,
        "vocab_size": model.vocab_size,
        "scope": model.scope,
        "op_kind": model.op_kind,
        "r": model.r,
        "n_roots": n_roots,
        "bits_per_phase_angle": bits_per_code,
        "packed_phase_binary_bytes": len(full_blob),
        "packed_phase_sha256": hashlib.sha256(full_blob).hexdigest(),
        "weights_npz_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "discrete_reload_vs_qat_max_err": round(max_reload_err, 9),
        "storage_accounting": model.compute_model_storage_accounting(),
        "phase_histograms_by_layer": layer_histograms,
    }
    man_path = export_dir / f"{tag}_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def generate_greedy_continuation(
    model: MLXButterflyCausalLM,
    tok: Tokenizer,
    prefix_text: str,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Generate greedy continuation from a held-out document prefix."""
    twiddles = model.precompute_all_twiddles()
    p_ids = np.array(tok.encode(prefix_text).ids[:96], dtype=np.int32)
    lg, caches = model(mx.array(p_ids[None, :]), twiddles=twiddles)
    cur = mx.argmax(lg[:, -1:, :], axis=-1)
    mx.eval(cur, caches)
    gen_ids = [int(cur.item())]
    for _ in range(max_new_tokens - 1):
        lg_s, caches = model(cur, kv_caches=caches, twiddles=twiddles)
        cur = mx.argmax(lg_s[:, -1:, :], axis=-1)
        mx.eval(cur, caches)
        gen_ids.append(int(cur.item()))
    continuation = tok.decode(gen_ids)
    return {
        "prefix_tokens": int(len(p_ids)),
        "generated_tokens": int(len(gen_ids)),
        "prefix_excerpt": prefix_text[:140],
        "greedy_continuation": continuation[:260],
    }
