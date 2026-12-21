r"""Fused Apple Metal Learned-Phase & Mixed-Hadamard Butterfly Kernels (`Phase V1`).

Implements fused forward and reversible backward/adjoint Metal kernels via `mx.fast.metal_kernel`
for trained structured language-model projections:

  `Y_p = ((X_p * a_p) B_p(theta_p)) * b_p + (X_p U_p) V_p`

where `X_p` is the original unscaled activation (`with rectangular broadcast_in for QKV/FC1 and
fused sum_out across P=4 blocks for FC2, ensuring the rank-r residual (X_p U_p) V_p is ALWAYS
computed from the original unscaled input X_p rather than a_p * X_p`).

Supported operator families & choreographies:
  1. `metal_fwht_fused`: Orthonormal Fast Walsh-Hadamard Transform (`intra-SIMD register shuffle`
     `simd_shuffle_xor` for `span < 32` + synchronized `threadgroup` SRAM for `span >= 32`,
     plus `inplace_staged_barriers` and `pingpong_smem` comparison variants across `d = 64..4096`).
  2. `metal_complex_m4_packed`: Packed 2-bit fourth-roots-of-unity (`{+1, +i, -1, -i}`, 4 codes/byte,
     zero trigonometric multiplications — pure sign/swap + add/sub).
  3. `metal_complex_m16_packed`: Packed 4-bit sixteenth-roots-of-unity (`2` nibbles/byte + 16-entry
     constant-register `(cos, sin)` LUT), plus `metal_complex_predecoded` (`fp16/fp32` `(cos, sin)`
     reads for packed-vs-predecoded traffic comparison).
  4. `metal_real_givens_precomp` & `metal_real_givens_runtime_trig` (runtime `metal::cos/sin` cost control).
  5. Reversible `O(1)`-activation Metal Backward / Adjoint Kernels (`@mx.custom_function` VJP):
     Inverts `z^{(s)}` from `z^{(k)}` in on-chip threadgroup SRAM while propagating cotangent `g^{(s)}`
     and accumulating exact Lie-algebra angle gradients (`wr * gwi - wi * gwr` for complex phase;
     `u' * gv' - v' * gu'` for real Givens) in private per-thread registers across 16-token tiles
     with zero atomics and zero intermediate stage memory.
  6. `metal_paley12_hadamard`: Exact-width mixed Hadamard `M_{12m} = (H_{12} \otimes H_m) / sqrt(12m)`
     for `d in {192, 384, 768}` (`m in {16, 32, 64}`), using asymmetric Paley-12 `H_{12}` in forward
     and `H_{12}^T` in adjoint/inverse (plus optional learned 2x2 pair rotations).
  7. Frozen versioned binary export format (`V1BFLY\x01`, `FORMAT_VERSION = 1`) with fail-closed
     validation on NaNs, malformed buffers, bad strides, and bit-exact pack/unpack checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

import mlx.core as mx
import numpy as np

SIMD_WIDTH_APPLE_GPU = 32
MAX_THREADGROUP_BYTES_APPLE_GPU = 32768
MAX_THREADS_PER_TG = 256
SUPPORTED_POW2_WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096)
SUPPORTED_PALEY12_WIDTHS = (192, 384, 768)
INV_SQRT2_F32 = 0.70710678118654752440

V1BFLY_MAGIC = b"V1BFLY\x01\x00"
V1BFLY_FORMAT_VERSION = 1


# ============================================================================
# 1. Dispatch, Traffic & Fallback Instrumentation + Fail-Closed Safety Guards
# ============================================================================


@dataclass
class MetalButterflyDispatchStats:
    metal_dispatches: int = 0
    backward_metal_dispatches: int = 0
    fallback_dispatches: int = 0
    total_vectors_processed: int = 0
    estimated_bytes_read: int = 0
    estimated_bytes_written: int = 0
    last_barriers_per_vector: int = 0
    last_threadgroup_sram_bytes: int = 0
    last_threads_per_threadgroup: int = 0
    by_kernel: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        self.metal_dispatches = 0
        self.backward_metal_dispatches = 0
        self.fallback_dispatches = 0
        self.total_vectors_processed = 0
        self.estimated_bytes_read = 0
        self.estimated_bytes_written = 0
        self.last_barriers_per_vector = 0
        self.last_threadgroup_sram_bytes = 0
        self.last_threads_per_threadgroup = 0
        self.by_kernel.clear()

    def record(
        self,
        kernel_name: str,
        *,
        n_vecs: int,
        bytes_read: int,
        bytes_written: int,
        barriers: int,
        tg_sram_bytes: int,
        tg_threads: int,
        is_backward: bool = False,
        is_fallback: bool = False,
    ) -> None:
        if is_fallback:
            self.fallback_dispatches += 1
        elif is_backward:
            self.backward_metal_dispatches += 1
        else:
            self.metal_dispatches += 1
        self.total_vectors_processed += int(n_vecs)
        self.estimated_bytes_read += int(bytes_read)
        self.estimated_bytes_written += int(bytes_written)
        self.last_barriers_per_vector = int(barriers)
        self.last_threadgroup_sram_bytes = int(tg_sram_bytes)
        self.last_threads_per_threadgroup = int(tg_threads)
        self.by_kernel[kernel_name] = self.by_kernel.get(kernel_name, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "metal_dispatches": self.metal_dispatches,
            "backward_metal_dispatches": self.backward_metal_dispatches,
            "fallback_dispatches": self.fallback_dispatches,
            "total_vectors_processed": self.total_vectors_processed,
            "estimated_bytes_read": self.estimated_bytes_read,
            "estimated_bytes_written": self.estimated_bytes_written,
            "last_barriers_per_vector": self.last_barriers_per_vector,
            "last_threadgroup_sram_bytes": self.last_threadgroup_sram_bytes,
            "last_threads_per_threadgroup": self.last_threads_per_threadgroup,
            "by_kernel": dict(self.by_kernel),
        }


DISPATCH_STATS = MetalButterflyDispatchStats()


def query_apple_metal_device_capabilities() -> dict[str, Any]:
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return {
        "device_name": str(info.get("device_name", "Apple GPU")),
        "architecture": str(info.get("architecture", "applegpu")),
        "memory_size_bytes": int(info.get("memory_size", 0)),
        "max_recommended_working_set_bytes": int(info.get("max_recommended_working_set_size", 0)),
        "simd_execution_width": SIMD_WIDTH_APPLE_GPU,
        "max_threadgroup_memory_bytes": MAX_THREADGROUP_BYTES_APPLE_GPU,
        "configured_max_threads_per_threadgroup": MAX_THREADS_PER_TG,
    }


def _check_pow2_width(d: int) -> int:
    if not isinstance(d, int) or d < 4 or (d & (d - 1)) != 0:
        raise ValueError(f"Butterfly width d must be a power of two >= 4, got {d!r}")
    if d > 4096:
        raise ValueError(f"Butterfly width d={d} exceeds 32 KB single-threadgroup SRAM cap (max 4096)")
    return int(round(math.log2(d)))


def _ensure_finite_mx(arr: mx.array, label: str) -> None:
    has_bad = bool(mx.any(mx.isnan(arr) | mx.isinf(arr)).item())
    if has_bad:
        raise ValueError(f"Fail-closed NaN/Inf detected in {label}")


# ============================================================================
# 2. Bit-Exact Phase Packing / Unpacking (M=4 2-bit & M=16 4-bit) & Paley-12
# ============================================================================


def pack_m4_phase_codes_2bit(codes_u8: np.ndarray) -> np.ndarray:
    """Pack `uint8` phase indices in `{0, 1, 2, 3}` (`shape (P, k_c, d_c // 2)` or `(k_c, d_c // 2)`)
    into little-endian 2-bit bytes (`4` phase codes per `uint8`). Fails closed on out-of-range codes."""
    arr = np.asarray(codes_u8)
    if arr.dtype != np.uint8 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"M4 codes must be integer dtype, got {arr.dtype}")
    if arr.size == 0 or np.any((arr < 0) | (arr > 3)):
        raise ValueError("M4 phase codes must be non-empty and strictly in {0, 1, 2, 3}")
    if arr.ndim == 2:
        arr3 = arr[None, :, :]
        squeeze = True
    elif arr.ndim == 3:
        arr3 = arr
        squeeze = False
    else:
        raise ValueError(f"Expected 2D or 3D M4 code tensor, got shape {arr.shape}")

    p_cnt, k_c, n_pairs = arr3.shape
    n_codes = k_c * n_pairs
    if n_codes % 4 != 0:
        raise ValueError(f"M4 per-projection code count {n_codes} must be divisible by 4")
    flat = arr3.astype(np.uint8).reshape(p_cnt, n_codes // 4, 4)
    packed = (
        (flat[:, :, 0] & 0x03)
        | ((flat[:, :, 1] & 0x03) << 2)
        | ((flat[:, :, 2] & 0x03) << 4)
        | ((flat[:, :, 3] & 0x03) << 6)
    ).astype(np.uint8)
    return packed[0] if squeeze else packed


def unpack_m4_phase_codes_2bit(packed_u8: np.ndarray, k_c: int, n_pairs: int) -> np.ndarray:
    """Exact inverse of `pack_m4_phase_codes_2bit`."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    n_codes = k_c * n_pairs
    if n_codes <= 0 or n_codes % 4 != 0:
        raise ValueError(f"Invalid M4 (k_c={k_c}, n_pairs={n_pairs})")
    expected_bytes = n_codes // 4
    if arr.ndim == 1:
        if arr.shape[0] != expected_bytes:
            raise ValueError(f"Malformed M4 packed buffer: expected {expected_bytes} B, got {arr.shape[0]} B")
        arr2 = arr[None, :]
        squeeze = True
    elif arr.ndim == 2:
        if arr.shape[1] != expected_bytes:
            raise ValueError(f"Malformed M4 packed buffer: expected (*, {expected_bytes}), got {arr.shape}")
        arr2 = arr
        squeeze = False
    else:
        raise ValueError(f"Malformed M4 packed buffer ndim={arr.ndim}")

    out = np.empty((arr2.shape[0], expected_bytes, 4), dtype=np.uint8)
    out[:, :, 0] = arr2 & 0x03
    out[:, :, 1] = (arr2 >> 2) & 0x03
    out[:, :, 2] = (arr2 >> 4) & 0x03
    out[:, :, 3] = (arr2 >> 6) & 0x03
    res = out.reshape(arr2.shape[0], k_c, n_pairs)
    return res[0] if squeeze else res


def pack_m16_phase_codes_4bit(codes_u8: np.ndarray) -> np.ndarray:
    """Pack `uint8` phase indices in `{0, ..., 15}` (`shape (P, k_c, d_c // 2)` or `(k_c, d_c // 2)`)
    into little-endian 4-bit nibbles (`2` phase codes per `uint8`). Fails closed on out-of-range codes."""
    arr = np.asarray(codes_u8)
    if arr.dtype != np.uint8 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"M16 codes must be integer dtype, got {arr.dtype}")
    if arr.size == 0 or np.any((arr < 0) | (arr > 15)):
        raise ValueError("M16 phase codes must be non-empty and strictly in {0..15}")
    if arr.ndim == 2:
        arr3 = arr[None, :, :]
        squeeze = True
    elif arr.ndim == 3:
        arr3 = arr
        squeeze = False
    else:
        raise ValueError(f"Expected 2D or 3D M16 code tensor, got shape {arr.shape}")

    p_cnt, k_c, n_pairs = arr3.shape
    n_codes = k_c * n_pairs
    if n_codes % 2 != 0:
        raise ValueError(f"M16 per-projection code count {n_codes} must be divisible by 2")
    flat = arr3.astype(np.uint8).reshape(p_cnt, n_codes // 2, 2)
    packed = ((flat[:, :, 0] & 0x0F) | ((flat[:, :, 1] & 0x0F) << 4)).astype(np.uint8)
    return packed[0] if squeeze else packed


def unpack_m16_phase_codes_4bit(packed_u8: np.ndarray, k_c: int, n_pairs: int) -> np.ndarray:
    """Exact inverse of `pack_m16_phase_codes_4bit`."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    n_codes = k_c * n_pairs
    if n_codes <= 0 or n_codes % 2 != 0:
        raise ValueError(f"Invalid M16 (k_c={k_c}, n_pairs={n_pairs})")
    expected_bytes = n_codes // 2
    if arr.ndim == 1:
        if arr.shape[0] != expected_bytes:
            raise ValueError(f"Malformed M16 packed buffer: expected {expected_bytes} B, got {arr.shape[0]} B")
        arr2 = arr[None, :]
        squeeze = True
    elif arr.ndim == 2:
        if arr.shape[1] != expected_bytes:
            raise ValueError(f"Malformed M16 packed buffer: expected (*, {expected_bytes}), got {arr.shape}")
        arr2 = arr
        squeeze = False
    else:
        raise ValueError(f"Malformed M16 packed buffer ndim={arr.ndim}")

    out = np.empty((arr2.shape[0], expected_bytes, 2), dtype=np.uint8)
    out[:, :, 0] = arr2 & 0x0F
    out[:, :, 1] = (arr2 >> 4) & 0x0F
    res = out.reshape(arr2.shape[0], k_c, n_pairs)
    return res[0] if squeeze else res


def build_paley12_matrix_int64() -> np.ndarray:
    """Asymmetric `12 x 12` Paley Hadamard matrix (`q = 11`, quadratic residues `{1, 3, 4, 5, 9}` mod 11).
    Satisfies `H_{12} @ H_{12}^T == 12 I_{12}` and `H_{12} != H_{12}^T`."""
    diff = np.subtract.outer(np.arange(11), np.arange(11)) % 11
    chi = np.where(diff == 0, 0, np.where(np.isin(diff, [1, 3, 4, 5, 9]), 1, -1))
    h = np.ones((12, 12), dtype=np.int64)
    h[1:, 1:] = chi - np.eye(11, dtype=np.int64)
    assert np.array_equal(h @ h.T, 12 * np.eye(12, dtype=np.int64))
    assert not np.array_equal(h, h.T)
    return h


PALEY12_F32_NP = build_paley12_matrix_int64().astype(np.float32)
PALEY12_T_F32_NP = PALEY12_F32_NP.T.copy()


# ============================================================================
# 3. Custom Metal Kernel Compiler Cache & Shader Sources
# ============================================================================


_KERNEL_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...], str], Any] = {}


def _get_metal_kernel(
    name: str,
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    source: str,
    header: str = "",
) -> Any:
    key = (name, input_names, output_names, source)
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        ker = mx.fast.metal_kernel(
            name=name,
            input_names=list(input_names),
            output_names=list(output_names),
            source=source,
            header=header,
            ensure_row_contiguous=True,
        )
        _KERNEL_CACHE[key] = ker
    return ker


_M16_LUT_HEADER = """
constant float LUT16_COS[16] = {
    1.00000000f,  0.92387953f,  0.70710678f,  0.38268343f,
    0.00000000f, -0.38268343f, -0.70710678f, -0.92387953f,
   -1.00000000f, -0.92387953f, -0.70710678f, -0.38268343f,
   -0.00000000f,  0.38268343f,  0.70710678f,  0.92387953f
};
constant float LUT16_SIN[16] = {
    0.00000000f,  0.38268343f,  0.70710678f,  0.92387953f,
    1.00000000f,  0.92387953f,  0.70710678f,  0.38268343f,
    0.00000000f, -0.38268343f, -0.70710678f, -0.92387953f,
   -1.00000000f, -0.92387953f, -0.70710678f, -0.38268343f
};
"""


# ---------------------------------------------------------------------------
# 3A. Fused Forward Kernel: Complex M4 (2-bit), M16 (4-bit LUT), Predecoded
#     Supports 3 choreographies:
#       MODE_CHOREO == 0: simd_reg_plus_smem (intra-SIMD simd_shuffle_xor for span < 32, smem for span >= 32)
#       MODE_CHOREO == 1: inplace_staged_barriers (1*D smem, uniform barriers, works up to D = 4096)
#       MODE_CHOREO == 2: pingpong_smem (2*D smem, uniform barriers, works up to D = 2048)
#     Supports fused input scale `a`, output scale `b`, original-input `LR` (`R >= 0`),
#     `BROADCAST_IN` (`x` is `[N_TOK, D]` vs `[N_TOK, P, D]`), and `SUM_OUT` (`sum_{p=0..P-1}`).
# ---------------------------------------------------------------------------

_COMPLEX_BFLY_FWD_SRC = """
    constexpr uint D_VAL = (uint)D;
    constexpr uint DC_VAL = D_VAL / 2u;
    constexpr uint KC_VAL = (uint)KC;
    constexpr uint P_VAL = (uint)P_CNT;
    constexpr uint R_VAL = (uint)RANK_R;
    constexpr uint TG = (uint)TG_SIZE;
    constexpr uint CHOREO = (uint)MODE_CHOREO;
    constexpr uint PHASE_MODE = (uint)PHASE_KIND; // 0: M4 packed 2-bit, 1: M16 packed 4-bit, 2: predecoded cos/sin
    constexpr uint BCAST_IN = (uint)BROADCAST_IN;
    constexpr uint DO_SUM_OUT = (uint)SUM_OUT;
    constexpr float INV_S2 = 0.7071067811865475f;

    uint tid = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint p_start = (DO_SUM_OUT == 1u) ? 0u : threadgroup_position_in_grid.x;
    uint p_end = (DO_SUM_OUT == 1u) ? P_VAL : (p_start + 1u);

    constexpr uint SMEM_LEN = (CHOREO == 2u) ? (2u * D_VAL) : D_VAL;
    threadgroup float smem[SMEM_LEN];
    threadgroup float warp_red[8 * (R_VAL > 0u ? R_VAL : 1u)];
    threadgroup float lr_coeff[R_VAL > 0u ? R_VAL : 1u];

    // Accumulator for SUM_OUT == 1 across p in 0..P-1 (up to 16 elements/thread for D<=4096, TG<=256):
    float sum_acc[16];
    if (DO_SUM_OUT == 1u) {
        for (uint e = 0u; e < (D_VAL + TG - 1u) / TG; ++e) {
            sum_acc[e] = 0.0f;
        }
    }

    uint n_pairs = DC_VAL / 2u;
    uint codes_per_p = KC_VAL * n_pairs;
    uint bytes_per_p_m4 = codes_per_p / 4u;
    uint bytes_per_p_m16 = codes_per_p / 2u;

    for (uint p = p_start; p < p_end; ++p) {
        auto x_row = (BCAST_IN == 1u)
            ? (x + tok * D_VAL)
            : (x + (tok * P_VAL + p) * D_VAL);
        auto a_row = a + p * D_VAL;
        auto b_row = b + p * D_VAL;

        // 1. Compute original-input low-rank dot products `lr_coeff[r] = sum_j x_orig[j] * U[p, j, r]`
        //    BEFORE applying input scale `a`!
        float local_lr[8];
        if (R_VAL > 0u) {
            for (uint r = 0u; r < R_VAL; ++r) local_lr[r] = 0.0f;
        }

        if (CHOREO == 0u) {
            // TG == DC_VAL (1 thread per complex channel c = tid, D <= 512):
            float x0 = (float)x_row[2u * tid];
            float x1 = (float)x_row[2u * tid + 1u];
            if (R_VAL > 0u) {
                auto u0 = u_lr + (p * D_VAL + 2u * tid) * R_VAL;
                auto u1 = u_lr + (p * D_VAL + 2u * tid + 1u) * R_VAL;
                for (uint r = 0u; r < R_VAL; ++r) {
                    local_lr[r] += x0 * u0[r] + x1 * u1[r];
                }
            }
            float zr = x0 * a_row[2u * tid];
            float zi = x1 * a_row[2u * tid + 1u];

            // Reduce low-rank coefficients across warps:
            if (R_VAL > 0u) {
                uint lane = tid & 31u;
                uint wid = tid >> 5u;
                uint n_warps = TG >> 5u;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float s_val = metal::simd_sum(local_lr[r]);
                    if (lane == 0u) warp_red[wid * R_VAL + r] = s_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < R_VAL) {
                    float tot = 0.0f;
                    for (uint w = 0u; w < n_warps; ++w) tot += warp_red[w * R_VAL + tid];
                    lr_coeff[tid] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Intra-SIMD register stages for span < 32 (stages s = 0 .. min(KC_VAL, 5) - 1):
            for (uint s = 0u; s < KC_VAL; ++s) {
                uint span = 1u << s;
                uint is_upper = (tid >> s) & 1u;
                uint pair_m = ((tid >> (s + 1u)) << s) | (tid & (span - 1u));
                uint code_idx = s * n_pairs + pair_m;

                float c_tw = 1.0f, s_tw = 0.0f;
                uint m4_code = 0u;
                if (PHASE_MODE == 0u) {
                    uint8_t byte_v = packed_phases[p * bytes_per_p_m4 + (code_idx >> 2u)];
                    m4_code = (uint)((byte_v >> ((code_idx & 3u) << 1u)) & 3u);
                } else if (PHASE_MODE == 1u) {
                    uint8_t byte_v = packed_phases[p * bytes_per_p_m16 + (code_idx >> 1u)];
                    uint nib = (uint)((byte_v >> ((code_idx & 1u) << 2u)) & 0xFu);
                    c_tw = LUT16_COS[nib];
                    s_tw = LUT16_SIN[nib];
                } else {
                    uint tw_off = p * codes_per_p + code_idx;
                    c_tw = (float)cos_table[tw_off];
                    s_tw = (float)sin_table[tw_off];
                }

                float ur, ui, vr, vi;
                if (span < 32u) {
                    float pr = metal::simd_shuffle_xor(zr, (ushort)span);
                    float pi = metal::simd_shuffle_xor(zi, (ushort)span);
                    ur = (is_upper != 0u) ? pr : zr;
                    ui = (is_upper != 0u) ? pi : zi;
                    vr = (is_upper != 0u) ? zr : pr;
                    vi = (is_upper != 0u) ? zi : pi;
                } else {
                    smem[2u * tid] = zr;
                    smem[2u * tid + 1u] = zi;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint partner = tid ^ span;
                    float pr = smem[2u * partner];
                    float pi = smem[2u * partner + 1u];
                    ur = (is_upper != 0u) ? pr : zr;
                    ui = (is_upper != 0u) ? pi : zi;
                    vr = (is_upper != 0u) ? zr : pr;
                    vi = (is_upper != 0u) ? zi : pi;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                float wr, wi;
                if (PHASE_MODE == 0u) {
                    if (m4_code == 0u) { wr = vr; wi = vi; }
                    else if (m4_code == 1u) { wr = -vi; wi = vr; }
                    else if (m4_code == 2u) { wr = -vr; wi = -vi; }
                    else { wr = vi; wi = -vr; }
                } else {
                    wr = vr * c_tw - vi * s_tw;
                    wi = vr * s_tw + vi * c_tw;
                }

                zr = ((is_upper != 0u) ? (ur - wr) : (ur + wr)) * INV_S2;
                zi = ((is_upper != 0u) ? (ui - wi) : (ui + wi)) * INV_S2;
            }

            float y0 = zr * b_row[2u * tid];
            float y1 = zi * b_row[2u * tid + 1u];
            if (R_VAL > 0u) {
                auto v_base = v_lr + p * R_VAL * D_VAL;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float lc = lr_coeff[r];
                    y0 += lc * v_base[r * D_VAL + 2u * tid];
                    y1 += lc * v_base[r * D_VAL + 2u * tid + 1u];
                }
            }
            if (DO_SUM_OUT == 1u) {
                sum_acc[0] += y0;
                sum_acc[1] += y1;
            } else {
                device T* out_row = out + (tok * P_VAL + p) * D_VAL;
                out_row[2u * tid] = (T)y0;
                out_row[2u * tid + 1u] = (T)y1;
            }
        } else {
            // CHOREO == 1 (in-place staged smem, 1*D, works up to D=4096) or CHOREO == 2 (ping-pong 2*D, up to D=2048):
            for (uint j = tid; j < D_VAL; j += TG) {
                float xj = (float)x_row[j];
                if (R_VAL > 0u) {
                    auto uj = u_lr + (p * D_VAL + j) * R_VAL;
                    for (uint r = 0u; r < R_VAL; ++r) local_lr[r] += xj * uj[r];
                }
                smem[j] = xj * a_row[j];
            }
            if (R_VAL > 0u) {
                uint lane = tid & 31u;
                uint wid = tid >> 5u;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float s_val = metal::simd_sum(local_lr[r]);
                    if (lane == 0u) warp_red[wid * R_VAL + r] = s_val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (R_VAL > 0u) {
                uint n_warps = TG >> 5u;
                if (tid < R_VAL) {
                    float tot = 0.0f;
                    for (uint w = 0u; w < n_warps; ++w) tot += warp_red[w * R_VAL + tid];
                    lr_coeff[tid] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint src_off = 0u;
            for (uint s = 0u; s < KC_VAL; ++s) {
                uint span = 1u << s;
                if (CHOREO == 1u) {
                    // Staged reads into local registers (up to 8 pairs/thread at D=4096, TG=256), uniform barrier, then writes!
                    float next_ur[8], next_ui[8], next_vr[8], next_vi[8];
                    uint pair_slot = 0u;
                    for (uint m = tid; m < n_pairs; m += TG, ++pair_slot) {
                        uint cu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                        uint cv = cu | span;
                        float ur = smem[2u * cu], ui = smem[2u * cu + 1u];
                        float vr = smem[2u * cv], vi = smem[2u * cv + 1u];
                        uint code_idx = s * n_pairs + m;
                        float wr, wi;
                        if (PHASE_MODE == 0u) {
                            uint8_t byte_v = packed_phases[p * bytes_per_p_m4 + (code_idx >> 2u)];
                            uint m4_code = (uint)((byte_v >> ((code_idx & 3u) << 1u)) & 3u);
                            if (m4_code == 0u) { wr = vr; wi = vi; }
                            else if (m4_code == 1u) { wr = -vi; wi = vr; }
                            else if (m4_code == 2u) { wr = -vr; wi = -vi; }
                            else { wr = vi; wi = -vr; }
                        } else if (PHASE_MODE == 1u) {
                            uint8_t byte_v = packed_phases[p * bytes_per_p_m16 + (code_idx >> 1u)];
                            uint nib = (uint)((byte_v >> ((code_idx & 1u) << 2u)) & 0xFu);
                            float c_tw = LUT16_COS[nib], s_tw = LUT16_SIN[nib];
                            wr = vr * c_tw - vi * s_tw;
                            wi = vr * s_tw + vi * c_tw;
                        } else {
                            uint tw_off = p * codes_per_p + code_idx;
                            float c_tw = (float)cos_table[tw_off], s_tw = (float)sin_table[tw_off];
                            wr = vr * c_tw - vi * s_tw;
                            wi = vr * s_tw + vi * c_tw;
                        }
                        next_ur[pair_slot] = (ur + wr) * INV_S2;
                        next_ui[pair_slot] = (ui + wi) * INV_S2;
                        next_vr[pair_slot] = (ur - wr) * INV_S2;
                        next_vi[pair_slot] = (ui - wi) * INV_S2;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pair_slot = 0u;
                    for (uint m = tid; m < n_pairs; m += TG, ++pair_slot) {
                        uint cu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                        uint cv = cu | span;
                        smem[2u * cu] = next_ur[pair_slot];
                        smem[2u * cu + 1u] = next_ui[pair_slot];
                        smem[2u * cv] = next_vr[pair_slot];
                        smem[2u * cv + 1u] = next_vi[pair_slot];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    // CHOREO == 2: Ping-pong between smem[0..D-1] and smem[D..2D-1] (1 barrier per stage!)
                    uint dst_off = D_VAL - src_off;
                    for (uint m = tid; m < n_pairs; m += TG) {
                        uint cu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                        uint cv = cu | span;
                        float ur = smem[src_off + 2u * cu], ui = smem[src_off + 2u * cu + 1u];
                        float vr = smem[src_off + 2u * cv], vi = smem[src_off + 2u * cv + 1u];
                        uint code_idx = s * n_pairs + m;
                        float wr, wi;
                        if (PHASE_MODE == 0u) {
                            uint8_t byte_v = packed_phases[p * bytes_per_p_m4 + (code_idx >> 2u)];
                            uint m4_code = (uint)((byte_v >> ((code_idx & 3u) << 1u)) & 3u);
                            if (m4_code == 0u) { wr = vr; wi = vi; }
                            else if (m4_code == 1u) { wr = -vi; wi = vr; }
                            else if (m4_code == 2u) { wr = -vr; wi = -vi; }
                            else { wr = vi; wi = -vr; }
                        } else if (PHASE_MODE == 1u) {
                            uint8_t byte_v = packed_phases[p * bytes_per_p_m16 + (code_idx >> 1u)];
                            uint nib = (uint)((byte_v >> ((code_idx & 1u) << 2u)) & 0xFu);
                            float c_tw = LUT16_COS[nib], s_tw = LUT16_SIN[nib];
                            wr = vr * c_tw - vi * s_tw;
                            wi = vr * s_tw + vi * c_tw;
                        } else {
                            uint tw_off = p * codes_per_p + code_idx;
                            float c_tw = (float)cos_table[tw_off], s_tw = (float)sin_table[tw_off];
                            wr = vr * c_tw - vi * s_tw;
                            wi = vr * s_tw + vi * c_tw;
                        }
                        smem[dst_off + 2u * cu] = (ur + wr) * INV_S2;
                        smem[dst_off + 2u * cu + 1u] = (ui + wi) * INV_S2;
                        smem[dst_off + 2u * cv] = (ur - wr) * INV_S2;
                        smem[dst_off + 2u * cv + 1u] = (ui - wi) * INV_S2;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    src_off = dst_off;
                }
            }

            uint e_slot = 0u;
            for (uint j = tid; j < D_VAL; j += TG, ++e_slot) {
                float yj = smem[src_off + j] * b_row[j];
                if (R_VAL > 0u) {
                    auto v_base = v_lr + p * R_VAL * D_VAL;
                    for (uint r = 0u; r < R_VAL; ++r) yj += lr_coeff[r] * v_base[r * D_VAL + j];
                }
                if (DO_SUM_OUT == 1u) {
                    sum_acc[e_slot] += yj;
                } else {
                    out[(tok * P_VAL + p) * D_VAL + j] = (T)yj;
                }
            }
            if (DO_SUM_OUT == 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (DO_SUM_OUT == 1u) {
        device T* out_tok = out + tok * D_VAL;
        if (CHOREO == 0u) {
            out_tok[2u * tid] = (T)sum_acc[0];
            out_tok[2u * tid + 1u] = (T)sum_acc[1];
        } else {
            uint e_slot = 0u;
            for (uint j = tid; j < D_VAL; j += TG, ++e_slot) {
                out_tok[j] = (T)sum_acc[e_slot];
            }
        }
    }
"""


# ---------------------------------------------------------------------------
# 3B. Fused Forward Kernel: Real Givens (Precomputed cos/sin or Runtime Trig) & FWHT
#     REAL_KIND == 0: FWHT (`(u+v)/sqrt(2), (u-v)/sqrt(2)`)
#     REAL_KIND == 1: Real Givens Precomputed `(cos_table, sin_table)`
#     REAL_KIND == 2: Real Givens Runtime Trig `metal::cos(theta_table), metal::sin(theta_table)`
# ---------------------------------------------------------------------------

_REAL_BFLY_FWD_SRC = """
    constexpr uint D_VAL = (uint)D;
    constexpr uint KR_VAL = (uint)KR;
    constexpr uint P_VAL = (uint)P_CNT;
    constexpr uint R_VAL = (uint)RANK_R;
    constexpr uint TG = (uint)TG_SIZE;
    constexpr uint CHOREO = (uint)MODE_CHOREO; // 0: simd_reg_plus_smem (D<=256), 1: inplace_staged (D<=4096)
    constexpr uint RKIND = (uint)REAL_KIND;    // 0: FWHT, 1: Givens precomp, 2: Givens runtime trig
    constexpr uint BCAST_IN = (uint)BROADCAST_IN;
    constexpr uint DO_SUM_OUT = (uint)SUM_OUT;
    constexpr float INV_S2 = 0.7071067811865475f;

    uint tid = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint p_start = (DO_SUM_OUT == 1u) ? 0u : threadgroup_position_in_grid.x;
    uint p_end = (DO_SUM_OUT == 1u) ? P_VAL : (p_start + 1u);

    threadgroup float smem[D_VAL];
    threadgroup float warp_red[8 * (R_VAL > 0u ? R_VAL : 1u)];
    threadgroup float lr_coeff[R_VAL > 0u ? R_VAL : 1u];

    float sum_acc[16];
    if (DO_SUM_OUT == 1u) {
        for (uint e = 0u; e < (D_VAL + TG - 1u) / TG; ++e) sum_acc[e] = 0.0f;
    }

    uint n_pairs = D_VAL / 2u;
    uint angles_per_p = KR_VAL * n_pairs;

    for (uint p = p_start; p < p_end; ++p) {
        auto x_row = (BCAST_IN == 1u)
            ? (x + tok * D_VAL)
            : (x + (tok * P_VAL + p) * D_VAL);
        auto a_row = a + p * D_VAL;
        auto b_row = b + p * D_VAL;

        float local_lr[8];
        if (R_VAL > 0u) {
            for (uint r = 0u; r < R_VAL; ++r) local_lr[r] = 0.0f;
        }

        if (CHOREO == 0u) {
            // TG == D_VAL (D in {64, 128, 256}, 1 thread per real element):
            float xj = (float)x_row[tid];
            if (R_VAL > 0u) {
                auto uj = u_lr + (p * D_VAL + tid) * R_VAL;
                for (uint r = 0u; r < R_VAL; ++r) local_lr[r] += xj * uj[r];
            }
            float val = xj * a_row[tid];

            if (R_VAL > 0u) {
                uint lane = tid & 31u;
                uint wid = tid >> 5u;
                uint n_warps = TG >> 5u;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float s_val = metal::simd_sum(local_lr[r]);
                    if (lane == 0u) warp_red[wid * R_VAL + r] = s_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < R_VAL) {
                    float tot = 0.0f;
                    for (uint w = 0u; w < n_warps; ++w) tot += warp_red[w * R_VAL + tid];
                    lr_coeff[tid] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint s = 0u; s < KR_VAL; ++s) {
                uint span = 1u << s;
                uint is_upper = (tid >> s) & 1u;
                uint pair_m = ((tid >> (s + 1u)) << s) | (tid & (span - 1u));
                float partner_v;
                if (span < 32u) {
                    partner_v = metal::simd_shuffle_xor(val, (ushort)span);
                } else {
                    smem[tid] = val;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    partner_v = smem[tid ^ span];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float u_v = (is_upper != 0u) ? partner_v : val;
                float v_v = (is_upper != 0u) ? val : partner_v;
                if (RKIND == 0u) {
                    val = ((is_upper != 0u) ? (u_v - v_v) : (u_v + v_v)) * INV_S2;
                } else {
                    uint idx = p * angles_per_p + s * n_pairs + pair_m;
                    float c_tw, s_tw;
                    if (RKIND == 1u) {
                        c_tw = (float)cos_table[idx];
                        s_tw = (float)sin_table[idx];
                    } else {
                        float th = (float)theta_table[idx];
                        c_tw = metal::cos(th);
                        s_tw = metal::sin(th);
                    }
                    val = (is_upper != 0u) ? (u_v * s_tw + v_v * c_tw) : (u_v * c_tw - v_v * s_tw);
                }
            }

            float yj = val * b_row[tid];
            if (R_VAL > 0u) {
                auto v_base = v_lr + p * R_VAL * D_VAL;
                for (uint r = 0u; r < R_VAL; ++r) yj += lr_coeff[r] * v_base[r * D_VAL + tid];
            }
            if (DO_SUM_OUT == 1u) {
                sum_acc[0] += yj;
            } else {
                out[(tok * P_VAL + p) * D_VAL + tid] = (T)yj;
            }
        } else {
            for (uint j = tid; j < D_VAL; j += TG) {
                float xj = (float)x_row[j];
                if (R_VAL > 0u) {
                    auto uj = u_lr + (p * D_VAL + j) * R_VAL;
                    for (uint r = 0u; r < R_VAL; ++r) local_lr[r] += xj * uj[r];
                }
                smem[j] = xj * a_row[j];
            }
            if (R_VAL > 0u) {
                uint lane = tid & 31u;
                uint wid = tid >> 5u;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float s_val = metal::simd_sum(local_lr[r]);
                    if (lane == 0u) warp_red[wid * R_VAL + r] = s_val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (R_VAL > 0u) {
                uint n_warps = TG >> 5u;
                if (tid < R_VAL) {
                    float tot = 0.0f;
                    for (uint w = 0u; w < n_warps; ++w) tot += warp_red[w * R_VAL + tid];
                    lr_coeff[tid] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint s = 0u; s < KR_VAL; ++s) {
                uint span = 1u << s;
                float next_u[8], next_v[8];
                uint slot = 0u;
                for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                    uint iu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                    uint iv = iu | span;
                    float u_v = smem[iu], v_v = smem[iv];
                    if (RKIND == 0u) {
                        next_u[slot] = (u_v + v_v) * INV_S2;
                        next_v[slot] = (u_v - v_v) * INV_S2;
                    } else {
                        uint idx = p * angles_per_p + s * n_pairs + m;
                        float c_tw, s_tw;
                        if (RKIND == 1u) {
                            c_tw = (float)cos_table[idx];
                            s_tw = (float)sin_table[idx];
                        } else {
                            float th = (float)theta_table[idx];
                            c_tw = metal::cos(th);
                            s_tw = metal::sin(th);
                        }
                        next_u[slot] = u_v * c_tw - v_v * s_tw;
                        next_v[slot] = u_v * s_tw + v_v * c_tw;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                slot = 0u;
                for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                    uint iu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                    uint iv = iu | span;
                    smem[iu] = next_u[slot];
                    smem[iv] = next_v[slot];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint e_slot = 0u;
            for (uint j = tid; j < D_VAL; j += TG, ++e_slot) {
                float yj = smem[j] * b_row[j];
                if (R_VAL > 0u) {
                    auto v_base = v_lr + p * R_VAL * D_VAL;
                    for (uint r = 0u; r < R_VAL; ++r) yj += lr_coeff[r] * v_base[r * D_VAL + j];
                }
                if (DO_SUM_OUT == 1u) {
                    sum_acc[e_slot] += yj;
                } else {
                    out[(tok * P_VAL + p) * D_VAL + j] = (T)yj;
                }
            }
            if (DO_SUM_OUT == 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (DO_SUM_OUT == 1u) {
        device T* out_tok = out + tok * D_VAL;
        if (CHOREO == 0u) {
            out_tok[tid] = (T)sum_acc[0];
        } else {
            uint e_slot = 0u;
            for (uint j = tid; j < D_VAL; j += TG, ++e_slot) out_tok[j] = (T)sum_acc[e_slot];
        }
    }
"""


# ---------------------------------------------------------------------------
# 3C. Reversible O(1)-Activation Metal Backward / Adjoint Kernels
#     Processes `TILE_TOK` tokens per threadgroup, accumulating `dtheta` in
#     private per-thread registers (zero atomics!) and inverting `z_out`
#     stage-by-stage in threadgroup SRAM!
# ---------------------------------------------------------------------------

_COMPLEX_BFLY_BWD_SRC = """
    constexpr uint D_VAL = (uint)D;
    constexpr uint DC_VAL = D_VAL / 2u;
    constexpr uint KC_VAL = (uint)KC;
    constexpr uint P_VAL = (uint)P_CNT;
    constexpr uint TG = (uint)TG_SIZE;
    constexpr uint TILE_B = (uint)TILE_TOK;
    constexpr float INV_S2 = 0.7071067811865475f;

    uint tid = thread_position_in_threadgroup.x;
    uint p = threadgroup_position_in_grid.x;
    uint tile_id = threadgroup_position_in_grid.y;
    uint n_tok = (uint)N_TOK;
    uint tok_start = tile_id * TILE_B;
    uint tok_end = metal::min(n_tok, tok_start + TILE_B);

    uint n_pairs = DC_VAL / 2u;
    uint codes_per_p = KC_VAL * n_pairs;

    // Up to D=2048 -> n_pairs=512 -> 2 pairs/thread at TG=256 (for D<=1024, TG=n_pairs -> 1 pair/thread!):
    constexpr uint PAIRS_PER_T = ((DC_VAL / 2u) + TG - 1u) / TG;
    float dth_acc[KC_VAL * PAIRS_PER_T];
    for (uint i = 0u; i < KC_VAL * PAIRS_PER_T; ++i) dth_acc[i] = 0.0f;

    threadgroup float z_smem[D_VAL];
    threadgroup float g_smem[D_VAL];

    for (uint tok = tok_start; tok < tok_end; ++tok) {
        uint row_off = (tok * P_VAL + p) * D_VAL;
        for (uint j = tid; j < D_VAL; j += TG) {
            z_smem[j] = (float)y_core[row_off + j];
            g_smem[j] = (float)cotangent[row_off + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int s_i = (int)KC_VAL - 1; s_i >= 0; --s_i) {
            uint s = (uint)s_i;
            uint span = 1u << s;
            float prev_ur[PAIRS_PER_T], prev_ui[PAIRS_PER_T], prev_vr[PAIRS_PER_T], prev_vi[PAIRS_PER_T];
            float prev_gur[PAIRS_PER_T], prev_gui[PAIRS_PER_T], prev_gvr[PAIRS_PER_T], prev_gvi[PAIRS_PER_T];

            uint slot = 0u;
            for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                uint cu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                uint cv = cu | span;
                float ur_n = z_smem[2u * cu], ui_n = z_smem[2u * cu + 1u];
                float vr_n = z_smem[2u * cv], vi_n = z_smem[2u * cv + 1u];
                float gur_n = g_smem[2u * cu], gui_n = g_smem[2u * cu + 1u];
                float gvr_n = g_smem[2u * cv], gvi_n = g_smem[2u * cv + 1u];

                uint tw_idx = p * codes_per_p + s * n_pairs + m;
                float c_tw = (float)cos_table[tw_idx];
                float s_tw = (float)sin_table[tw_idx];

                // Invert stage s:
                float ur = (ur_n + vr_n) * INV_S2;
                float wr = (ur_n - vr_n) * INV_S2;
                float ui = (ui_n + vi_n) * INV_S2;
                float wi = (ui_n - vi_n) * INV_S2;

                // Adjoint on cotangent:
                float gur = (gur_n + gvr_n) * INV_S2;
                float gwr = (gur_n - gvr_n) * INV_S2;
                float gui = (gui_n + gvi_n) * INV_S2;
                float gwi = (gui_n - gvi_n) * INV_S2;

                // Exact Lie-algebra parameter gradient dL/dtheta = wr * gwi - wi * gwr:
                dth_acc[s * PAIRS_PER_T + slot] += wr * gwi - wi * gwr;

                prev_ur[slot] = ur;
                prev_ui[slot] = ui;
                prev_vr[slot] = wr * c_tw + wi * s_tw;
                prev_vi[slot] = -wr * s_tw + wi * c_tw;

                prev_gur[slot] = gur;
                prev_gui[slot] = gui;
                prev_gvr[slot] = gwr * c_tw + gwi * s_tw;
                prev_gvi[slot] = -gwr * s_tw + gwi * c_tw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            slot = 0u;
            for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                uint cu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                uint cv = cu | span;
                z_smem[2u * cu] = prev_ur[slot];
                z_smem[2u * cu + 1u] = prev_ui[slot];
                z_smem[2u * cv] = prev_vr[slot];
                z_smem[2u * cv + 1u] = prev_vi[slot];
                g_smem[2u * cu] = prev_gur[slot];
                g_smem[2u * cu + 1u] = prev_gui[slot];
                g_smem[2u * cv] = prev_gvr[slot];
                g_smem[2u * cv + 1u] = prev_gvi[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint j = tid; j < D_VAL; j += TG) {
            grad_z[row_off + j] = (T)g_smem[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write tile-accumulated dtheta once per 16-token tile:
    uint tile_base = (tile_id * P_VAL + p) * codes_per_p;
    for (uint s = 0u; s < KC_VAL; ++s) {
        uint slot = 0u;
        for (uint m = tid; m < n_pairs; m += TG, ++slot) {
            grad_theta_tiles[tile_base + s * n_pairs + m] = dth_acc[s * PAIRS_PER_T + slot];
        }
    }
"""


_REAL_GIVENS_BWD_SRC = """
    constexpr uint D_VAL = (uint)D;
    constexpr uint KR_VAL = (uint)KR;
    constexpr uint P_VAL = (uint)P_CNT;
    constexpr uint TG = (uint)TG_SIZE;
    constexpr uint TILE_B = (uint)TILE_TOK;

    uint tid = thread_position_in_threadgroup.x;
    uint p = threadgroup_position_in_grid.x;
    uint tile_id = threadgroup_position_in_grid.y;
    uint n_tok = (uint)N_TOK;
    uint tok_start = tile_id * TILE_B;
    uint tok_end = metal::min(n_tok, tok_start + TILE_B);

    uint n_pairs = D_VAL / 2u;
    uint angles_per_p = KR_VAL * n_pairs;
    constexpr uint PAIRS_PER_T = ((D_VAL / 2u) + TG - 1u) / TG;
    float dth_acc[KR_VAL * PAIRS_PER_T];
    for (uint i = 0u; i < KR_VAL * PAIRS_PER_T; ++i) dth_acc[i] = 0.0f;

    threadgroup float z_smem[D_VAL];
    threadgroup float g_smem[D_VAL];

    for (uint tok = tok_start; tok < tok_end; ++tok) {
        uint row_off = (tok * P_VAL + p) * D_VAL;
        for (uint j = tid; j < D_VAL; j += TG) {
            z_smem[j] = (float)y_core[row_off + j];
            g_smem[j] = (float)cotangent[row_off + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int s_i = (int)KR_VAL - 1; s_i >= 0; --s_i) {
            uint s = (uint)s_i;
            uint span = 1u << s;
            float prev_u[PAIRS_PER_T], prev_v[PAIRS_PER_T];
            float prev_gu[PAIRS_PER_T], prev_gv[PAIRS_PER_T];

            uint slot = 0u;
            for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                uint iu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                uint iv = iu | span;
                float u_n = z_smem[iu], v_n = z_smem[iv];
                float gu_n = g_smem[iu], gv_n = g_smem[iv];

                uint tw_idx = p * angles_per_p + s * n_pairs + m;
                float c_tw = (float)cos_table[tw_idx];
                float s_tw = (float)sin_table[tw_idx];

                // Exact Lie-algebra parameter gradient dL/dtheta = u' * gv' - v' * gu':
                dth_acc[s * PAIRS_PER_T + slot] += u_n * gv_n - v_n * gu_n;

                prev_u[slot] = u_n * c_tw + v_n * s_tw;
                prev_v[slot] = -u_n * s_tw + v_n * c_tw;
                prev_gu[slot] = gu_n * c_tw + gv_n * s_tw;
                prev_gv[slot] = -gu_n * s_tw + gv_n * c_tw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            slot = 0u;
            for (uint m = tid; m < n_pairs; m += TG, ++slot) {
                uint iu = ((m >> s) << (s + 1u)) | (m & (span - 1u));
                uint iv = iu | span;
                z_smem[iu] = prev_u[slot];
                z_smem[iv] = prev_v[slot];
                g_smem[iu] = prev_gu[slot];
                g_smem[iv] = prev_gv[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint j = tid; j < D_VAL; j += TG) {
            grad_z[row_off + j] = (T)g_smem[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint tile_base = (tile_id * P_VAL + p) * angles_per_p;
    for (uint s = 0u; s < KR_VAL; ++s) {
        uint slot = 0u;
        for (uint m = tid; m < n_pairs; m += TG, ++slot) {
            grad_theta_tiles[tile_base + s * n_pairs + m] = dth_acc[s * PAIRS_PER_T + slot];
        }
    }
"""


# ---------------------------------------------------------------------------
# 3D. Paley-12 Mixed Hadamard Kernel: (H_12 \otimes H_m) / sqrt(12m)
#     for d in {192, 384, 768} (m in {16, 32, 64}).
#     Note: Forward applies H_m along each of 12 blocks of length m, then H_12
#     across the 12 blocks (`(H_12 @ Z) / sqrt(12m)`). Because H_m is symmetric
#     while H_12 is asymmetric, the exact inverse/adjoint `(H_12 \otimes H_m)^T`
#     applies `H_12^T` across the 12 blocks and `H_m` along each block!
#     Optional learned 2x2 post-Hadamard pair rotations `(cos_rot, sin_rot)`
#     (`d // 2` pairs per projection) + diagonals `a, b` + `LR4` supported!
# ---------------------------------------------------------------------------

_PALEY12_HADAMARD_SRC = """
    constexpr uint D_VAL = (uint)D;       // 192, 384, or 768
    constexpr uint M_VAL = D_VAL / 12u;   // 16, 32, or 64
    constexpr uint KM_VAL = (uint)KM;     // 4, 5, or 6
    constexpr uint P_VAL = (uint)P_CNT;
    constexpr uint R_VAL = (uint)RANK_R;
    constexpr uint TG = (uint)TG_SIZE;    // 96, 192, or 256
    constexpr uint HAS_ROT = (uint)USE_PAIR_ROT;

    uint tid = thread_position_in_threadgroup.x;
    uint p = threadgroup_position_in_grid.x;
    uint tok = threadgroup_position_in_grid.y;

    threadgroup float smem[D_VAL];
    threadgroup float out_smem[D_VAL];
    threadgroup float warp_red[8 * (R_VAL > 0u ? R_VAL : 1u)];
    threadgroup float lr_coeff[R_VAL > 0u ? R_VAL : 1u];

    auto x_row = x + (tok * P_VAL + p) * D_VAL;
    auto a_row = a + p * D_VAL;
    auto b_row = b + p * D_VAL;

    float local_lr[8];
    if (R_VAL > 0u) {
        for (uint r = 0u; r < R_VAL; ++r) local_lr[r] = 0.0f;
    }

    for (uint j = tid; j < D_VAL; j += TG) {
        float xj = (float)x_row[j];
        if (R_VAL > 0u) {
            auto uj = u_lr + (p * D_VAL + j) * R_VAL;
            for (uint r = 0u; r < R_VAL; ++r) local_lr[r] += xj * uj[r];
        }
        smem[j] = xj * a_row[j];
    }

    if (R_VAL > 0u) {
        uint lane = tid & 31u;
        uint wid = tid >> 5u;
        for (uint r = 0u; r < R_VAL; ++r) {
            float s_val = metal::simd_sum(local_lr[r]);
            if (lane == 0u) warp_red[wid * R_VAL + r] = s_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (R_VAL > 0u) {
        uint n_warps = (TG + 31u) >> 5u;
        if (tid < R_VAL) {
            float tot = 0.0f;
            for (uint w = 0u; w < n_warps; ++w) tot += warp_red[w * R_VAL + tid];
            lr_coeff[tid] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 1. Fast binary Hadamard H_m along each of the 12 blocks of length M_VAL:
    uint total_pairs = 12u * (M_VAL / 2u);
    for (uint s = 0u; s < KM_VAL; ++s) {
        uint span = 1u << s;
        float nu[4], nv[4];
        uint slot = 0u;
        for (uint gp = tid; gp < total_pairs; gp += TG, ++slot) {
            uint blk12 = gp / (M_VAL / 2u);
            uint m = gp % (M_VAL / 2u);
            uint iu = blk12 * M_VAL + (((m >> s) << (s + 1u)) | (m & (span - 1u)));
            uint iv = iu | span;
            float uv = smem[iu], vv = smem[iv];
            nu[slot] = uv + vv;
            nv[slot] = uv - vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot = 0u;
        for (uint gp = tid; gp < total_pairs; gp += TG, ++slot) {
            uint blk12 = gp / (M_VAL / 2u);
            uint m = gp % (M_VAL / 2u);
            uint iu = blk12 * M_VAL + (((m >> s) << (s + 1u)) | (m & (span - 1u)));
            uint iv = iu | span;
            smem[iu] = nu[slot];
            smem[iv] = nv[slot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Signed 12x12 Paley block multiply across the 12 blocks, normalized by 1/sqrt(12*m):
    float norm_factor = metal::rsqrt((float)D_VAL);
    for (uint j = tid; j < D_VAL; j += TG) {
        uint r12 = j / M_VAL;
        uint col_m = j % M_VAL;
        auto h_row = h12_mat + r12 * 12u;
        float acc = 0.0f;
        for (uint k12 = 0u; k12 < 12u; ++k12) {
            acc += h_row[k12] * smem[k12 * M_VAL + col_m];
        }
        out_smem[j] = acc * norm_factor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Optional learned 2x2 pair rotation + output diagonal b + low-rank residual:
    if (HAS_ROT == 1u) {
        uint n_rot = D_VAL / 2u;
        for (uint pr = tid; pr < n_rot; pr += TG) {
            float u0 = out_smem[2u * pr], u1 = out_smem[2u * pr + 1u];
            float c_r = cos_rot[p * n_rot + pr];
            float s_r = sin_rot[p * n_rot + pr];
            float r0 = (u0 * c_r - u1 * s_r) * b_row[2u * pr];
            float r1 = (u0 * s_r + u1 * c_r) * b_row[2u * pr + 1u];
            if (R_VAL > 0u) {
                auto v_base = v_lr + p * R_VAL * D_VAL;
                for (uint r = 0u; r < R_VAL; ++r) {
                    float lc = lr_coeff[r];
                    r0 += lc * v_base[r * D_VAL + 2u * pr];
                    r1 += lc * v_base[r * D_VAL + 2u * pr + 1u];
                }
            }
            out[(tok * P_VAL + p) * D_VAL + 2u * pr] = (T)r0;
            out[(tok * P_VAL + p) * D_VAL + 2u * pr + 1u] = (T)r1;
        }
    } else {
        for (uint j = tid; j < D_VAL; j += TG) {
            float yj = out_smem[j] * b_row[j];
            if (R_VAL > 0u) {
                auto v_base = v_lr + p * R_VAL * D_VAL;
                for (uint r = 0u; r < R_VAL; ++r) yj += lr_coeff[r] * v_base[r * D_VAL + j];
            }
            out[(tok * P_VAL + p) * D_VAL + j] = (T)yj;
        }
    }
"""


# ============================================================================
# 4. Python Entry Points for All Forward, Backward & Paley-12 Metal Arms
# ============================================================================


_DUMMY_U8 = mx.zeros((1,), dtype=mx.uint8)
_DUMMY_F32 = mx.zeros((1,), dtype=mx.float32)


def _prepare_scales_and_lr(
    P: int,
    d: int,
    a: mx.array | None,
    b: mx.array | None,
    u_lr: mx.array | None,
    v_lr: mx.array | None,
    check_finite: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array, int]:
    a_arr = mx.ones((P, d), dtype=mx.float32) if a is None else a.astype(mx.float32)
    b_arr = mx.ones((P, d), dtype=mx.float32) if b is None else b.astype(mx.float32)
    if a_arr.shape != (P, d) or b_arr.shape != (P, d):
        raise ValueError(f"Diagonal scale shape mismatch: expected ({P}, {d}), got a={a_arr.shape}, b={b_arr.shape}")
    if (u_lr is None) != (v_lr is None):
        raise ValueError("u_lr and v_lr must either both be provided or both be None")
    if u_lr is not None and v_lr is not None:
        if u_lr.ndim != 3 or v_lr.ndim != 3 or u_lr.shape[0] != P or u_lr.shape[1] != d:
            raise ValueError(f"Invalid u_lr shape {u_lr.shape} for (P={P}, d={d})")
        r = int(u_lr.shape[2])
        if r > 8 or v_lr.shape != (P, r, d):
            raise ValueError(f"Invalid v_lr shape {v_lr.shape} or rank r={r} > 8")
        u_arr = u_lr.astype(mx.float32)
        v_arr = v_lr.astype(mx.float32)
    else:
        r = 0
        u_arr = _DUMMY_F32
        v_arr = _DUMMY_F32

    if check_finite:
        _ensure_finite_mx(a_arr, "input diagonal a")
        _ensure_finite_mx(b_arr, "output diagonal b")
        if r > 0:
            _ensure_finite_mx(u_arr, "low-rank U")
            _ensure_finite_mx(v_arr, "low-rank V")
    return a_arr, b_arr, u_arr, v_arr, r


def metal_complex_butterfly_forward(
    x: mx.array,
    *,
    P: int,
    d: int,
    phase_kind: str,
    packed_phases: mx.array | None = None,
    cos_table: mx.array | None = None,
    sin_table: mx.array | None = None,
    a: mx.array | None = None,
    b: mx.array | None = None,
    u_lr: mx.array | None = None,
    v_lr: mx.array | None = None,
    broadcast_in: bool = False,
    sum_out: bool = False,
    choreography: str = "auto",
    check_finite: bool = False,
) -> mx.array:
    """Fused Apple Metal Complex Phase Butterfly (`M4` 2-bit, `M16` 4-bit LUT, or `predecoded` cos/sin).

    `x`:
      - `(..., d)` when `broadcast_in=True`,
      - `(..., P, d)` when `broadcast_in=False`.
    Returns:
      - `(..., d)` when `sum_out=True`,
      - `(..., P, d)` when `sum_out=False`.
    """
    k_r = _check_pow2_width(d)
    d_c = d // 2
    k_c = k_r - 1
    n_pairs = d_c // 2
    codes_per_p = k_c * n_pairs

    if check_finite:
        _ensure_finite_mx(x, "input x")

    if broadcast_in:
        if x.shape[-1] != d:
            raise ValueError(f"Expected x.shape[-1] == {d}, got {x.shape}")
        orig_prefix = x.shape[:-1]
    else:
        if x.ndim < 2 or x.shape[-2:] != (P, d):
            raise ValueError(f"Expected x.shape[-2:] == ({P}, {d}), got {x.shape}")
        orig_prefix = x.shape[:-2]

    n_tok = 1
    for dim_v in orig_prefix:
        n_tok *= int(dim_v)
    if n_tok <= 0:
        raise ValueError("Empty token batch is not permitted")

    x_flat = x.reshape(n_tok, d) if broadcast_in else x.reshape(n_tok, P, d)
    a_arr, b_arr, u_arr, v_arr, r = _prepare_scales_and_lr(P, d, a, b, u_lr, v_lr, check_finite)

    if phase_kind == "m4_packed2bit":
        p_mode = 0
        if packed_phases is None or packed_phases.dtype != mx.uint8 or packed_phases.shape != (P, codes_per_p // 4):
            raise ValueError(
                f"M4 packed_phases must be uint8 of shape ({P}, {codes_per_p // 4}), "
                f"got {None if packed_phases is None else (packed_phases.dtype, packed_phases.shape)}"
            )
        p_buf = packed_phases
        c_buf, s_buf = _DUMMY_F32, _DUMMY_F32
        phase_bytes = P * (codes_per_p // 4)
    elif phase_kind == "m16_packed4bit":
        p_mode = 1
        if packed_phases is None or packed_phases.dtype != mx.uint8 or packed_phases.shape != (P, codes_per_p // 2):
            raise ValueError(
                f"M16 packed_phases must be uint8 of shape ({P}, {codes_per_p // 2}), "
                f"got {None if packed_phases is None else (packed_phases.dtype, packed_phases.shape)}"
            )
        p_buf = packed_phases
        c_buf, s_buf = _DUMMY_F32, _DUMMY_F32
        phase_bytes = P * (codes_per_p // 2)
    elif phase_kind == "predecoded":
        p_mode = 2
        if (
            cos_table is None
            or sin_table is None
            or cos_table.shape != (P, k_c, n_pairs)
            or sin_table.shape != (P, k_c, n_pairs)
        ):
            raise ValueError(f"Predecoded cos/sin tables must have shape ({P}, {k_c}, {n_pairs})")
        if check_finite:
            _ensure_finite_mx(cos_table, "cos_table")
            _ensure_finite_mx(sin_table, "sin_table")
        p_buf = _DUMMY_U8
        c_buf, s_buf = cos_table, sin_table
        phase_bytes = 2 * P * codes_per_p * int(c_buf.itemsize)
    else:
        raise ValueError(f"Unknown phase_kind={phase_kind!r}")

    if choreography == "auto":
        choreo_mode = 0 if d <= 512 else 1
    elif choreography == "simd_reg_plus_smem":
        if d > 512:
            raise ValueError(f"simd_reg_plus_smem supports d <= 512 (TG=d/2 <= 256), got d={d}")
        choreo_mode = 0
    elif choreography == "inplace_staged_barriers":
        choreo_mode = 1
    elif choreography == "pingpong_smem":
        if d > 2048:
            raise ValueError(f"pingpong_smem supports d <= 2048 (2*D*4B <= 16 KB), got d={d}")
        choreo_mode = 2
    else:
        raise ValueError(f"Unknown choreography={choreography!r}")

    if choreo_mode == 0:
        tg_size = d_c  # 32, 64, 128, or 256
        barriers = 2 * max(0, k_c - 5) + (2 if r > 0 else 0)
        sram_bytes = d * 4
    elif choreo_mode == 1:
        tg_size = min(MAX_THREADS_PER_TG, max(32, n_pairs))
        barriers = 2 * k_c + 1 + (1 if r > 0 else 0)
        sram_bytes = d * 4
    else:
        tg_size = min(MAX_THREADS_PER_TG, max(32, n_pairs))
        barriers = k_c + 1 + (1 if r > 0 else 0)
        sram_bytes = 2 * d * 4

    ker = _get_metal_kernel(
        "llmopt_complex_bfly_fwd",
        ("x", "packed_phases", "cos_table", "sin_table", "a", "b", "u_lr", "v_lr"),
        ("out",),
        _COMPLEX_BFLY_FWD_SRC,
        header=_M16_LUT_HEADER,
    )
    grid_x = tg_size if sum_out else (P * tg_size)
    out_shape_flat = (n_tok, d) if sum_out else (n_tok, P, d)

    (out,) = ker(
        inputs=[x_flat, p_buf, c_buf, s_buf, a_arr, b_arr, u_arr, v_arr],
        template=[
            ("T", x.dtype),
            ("D", d),
            ("KC", k_c),
            ("P_CNT", P),
            ("RANK_R", r),
            ("TG_SIZE", tg_size),
            ("MODE_CHOREO", choreo_mode),
            ("PHASE_KIND", p_mode),
            ("BROADCAST_IN", 1 if broadcast_in else 0),
            ("SUM_OUT", 1 if sum_out else 0),
        ],
        grid=(grid_x, n_tok, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[out_shape_flat],
        output_dtypes=[x.dtype],
    )

    # Note: replace CT in cos_table/sin_table if c_buf is fp16 — handled by casting c_buf/s_buf to float32 if needed
    x_bytes = int(x_flat.size * x_flat.itemsize)
    out_bytes = int((n_tok * d if sum_out else n_tok * P * d) * x_flat.itemsize)
    param_bytes = int(phase_bytes + 2 * P * d * 4 + (2 * P * d * r * 4 if r > 0 else 0))
    DISPATCH_STATS.record(
        f"complex_{phase_kind}_c{choreo_mode}",
        n_vecs=n_tok * P,
        bytes_read=x_bytes + param_bytes,
        bytes_written=out_bytes,
        barriers=barriers,
        tg_sram_bytes=sram_bytes,
        tg_threads=tg_size,
    )
    if check_finite:
        _ensure_finite_mx(out, "butterfly output")
    return out.reshape(*orig_prefix, d) if sum_out else out.reshape(*orig_prefix, P, d)


def metal_real_butterfly_forward(
    x: mx.array,
    *,
    P: int,
    d: int,
    real_kind: str,
    cos_table: mx.array | None = None,
    sin_table: mx.array | None = None,
    theta_table: mx.array | None = None,
    a: mx.array | None = None,
    b: mx.array | None = None,
    u_lr: mx.array | None = None,
    v_lr: mx.array | None = None,
    broadcast_in: bool = False,
    sum_out: bool = False,
    choreography: str = "auto",
    check_finite: bool = False,
) -> mx.array:
    """Fused Apple Metal Real Butterfly (`fwht`, `givens_precomp`, or `givens_runtime_trig`)."""
    k_r = _check_pow2_width(d)
    n_pairs = d // 2
    if check_finite:
        _ensure_finite_mx(x, "input x")

    if broadcast_in:
        if x.shape[-1] != d:
            raise ValueError(f"Expected x.shape[-1] == {d}, got {x.shape}")
        orig_prefix = x.shape[:-1]
    else:
        if x.ndim < 2 or x.shape[-2:] != (P, d):
            raise ValueError(f"Expected x.shape[-2:] == ({P}, {d}), got {x.shape}")
        orig_prefix = x.shape[:-2]

    n_tok = 1
    for dim_v in orig_prefix:
        n_tok *= int(dim_v)
    if n_tok <= 0:
        raise ValueError("Empty token batch is not permitted")

    x_flat = x.reshape(n_tok, d) if broadcast_in else x.reshape(n_tok, P, d)
    a_arr, b_arr, u_arr, v_arr, r = _prepare_scales_and_lr(P, d, a, b, u_lr, v_lr, check_finite)

    if real_kind == "fwht":
        r_mode = 0
        c_buf, s_buf, th_buf = _DUMMY_F32, _DUMMY_F32, _DUMMY_F32
        phase_bytes = 0
    elif real_kind == "givens_precomp":
        r_mode = 1
        if (
            cos_table is None
            or sin_table is None
            or cos_table.shape != (P, k_r, n_pairs)
            or sin_table.shape != (P, k_r, n_pairs)
        ):
            raise ValueError(f"Givens cos/sin tables must have shape ({P}, {k_r}, {n_pairs})")
        if check_finite:
            _ensure_finite_mx(cos_table, "cos_table")
            _ensure_finite_mx(sin_table, "sin_table")
        c_buf, s_buf, th_buf = cos_table, sin_table, _DUMMY_F32
        phase_bytes = 2 * P * k_r * n_pairs * int(c_buf.itemsize)
    elif real_kind == "givens_runtime_trig":
        r_mode = 2
        if theta_table is None or theta_table.shape != (P, k_r, n_pairs):
            raise ValueError(f"Givens theta_table must have shape ({P}, {k_r}, {n_pairs})")
        if check_finite:
            _ensure_finite_mx(theta_table, "theta_table")
        c_buf, s_buf, th_buf = _DUMMY_F32, _DUMMY_F32, theta_table
        phase_bytes = P * k_r * n_pairs * int(th_buf.itemsize)
    else:
        raise ValueError(f"Unknown real_kind={real_kind!r}")

    if choreography == "auto":
        choreo_mode = 0 if d <= 256 else 1
    elif choreography == "simd_reg_plus_smem":
        if d > 256:
            raise ValueError(f"Real simd_reg_plus_smem supports d <= 256 (TG=d <= 256), got d={d}")
        choreo_mode = 0
    elif choreography == "inplace_staged_barriers":
        choreo_mode = 1
    else:
        raise ValueError(f"Unknown choreography={choreography!r}")

    tg_size = d if choreo_mode == 0 else min(MAX_THREADS_PER_TG, max(32, n_pairs))
    barriers = (2 * max(0, k_r - 5) if choreo_mode == 0 else 2 * k_r + 1) + (2 if r > 0 else 0)

    ker = _get_metal_kernel(
        "llmopt_real_bfly_fwd",
        ("x", "cos_table", "sin_table", "theta_table", "a", "b", "u_lr", "v_lr"),
        ("out",),
        _REAL_BFLY_FWD_SRC,
    )
    grid_x = tg_size if sum_out else (P * tg_size)
    out_shape_flat = (n_tok, d) if sum_out else (n_tok, P, d)

    (out,) = ker(
        inputs=[x_flat, c_buf, s_buf, th_buf, a_arr, b_arr, u_arr, v_arr],
        template=[
            ("T", x.dtype),
            ("D", d),
            ("KR", k_r),
            ("P_CNT", P),
            ("RANK_R", r),
            ("TG_SIZE", tg_size),
            ("MODE_CHOREO", choreo_mode),
            ("REAL_KIND", r_mode),
            ("BROADCAST_IN", 1 if broadcast_in else 0),
            ("SUM_OUT", 1 if sum_out else 0),
        ],
        grid=(grid_x, n_tok, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[out_shape_flat],
        output_dtypes=[x.dtype],
    )

    x_bytes = int(x_flat.size * x_flat.itemsize)
    out_bytes = int((n_tok * d if sum_out else n_tok * P * d) * x_flat.itemsize)
    param_bytes = int(phase_bytes + 2 * P * d * 4 + (2 * P * d * r * 4 if r > 0 else 0))
    DISPATCH_STATS.record(
        f"real_{real_kind}_c{choreo_mode}",
        n_vecs=n_tok * P,
        bytes_read=x_bytes + param_bytes,
        bytes_written=out_bytes,
        barriers=barriers,
        tg_sram_bytes=d * 4,
        tg_threads=tg_size,
    )
    if check_finite:
        _ensure_finite_mx(out, "real butterfly output")
    return out.reshape(*orig_prefix, d) if sum_out else out.reshape(*orig_prefix, P, d)


# ============================================================================
# 5. Reversible Metal Backward / Adjoint Kernels & @mx.custom_function VJPs
# ============================================================================


def metal_complex_core_backward(
    y_core: mx.array,
    cotangent: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    tile_tok: int = 16,
) -> tuple[mx.array, mx.array]:
    """Reversible `O(1)`-activation Metal backward pass for `y_core = B_complex(theta) z`.
    `y_core, cotangent`: `(n_tok, P, d)`
    `cos_t, sin_t`: `(P, k_c, d_c // 2)`
    Returns `(grad_z, grad_theta)` of shapes `(n_tok, P, d)` and `(P, k_c, d_c // 2)`."""
    n_tok, P, d = y_core.shape
    k_r = _check_pow2_width(d)
    if d > 2048:
        raise ValueError(f"Single-pass reversible backward supports d <= 2048 (2*D*4B <= 16 KB), got d={d}")
    d_c = d // 2
    k_c = k_r - 1
    n_pairs = d_c // 2
    tg_size = min(MAX_THREADS_PER_TG, max(16, n_pairs))
    n_tiles = (n_tok + tile_tok - 1) // tile_tok

    ker = _get_metal_kernel(
        "llmopt_complex_bfly_bwd",
        ("y_core", "cotangent", "cos_table", "sin_table"),
        ("grad_z", "grad_theta_tiles"),
        _COMPLEX_BFLY_BWD_SRC,
    )
    grad_z, grad_theta_tiles = ker(
        inputs=[y_core, cotangent, cos_t.astype(mx.float32), sin_t.astype(mx.float32)],
        template=[
            ("T", y_core.dtype),
            ("D", d),
            ("KC", k_c),
            ("P_CNT", P),
            ("TG_SIZE", tg_size),
            ("TILE_TOK", tile_tok),
            ("N_TOK", n_tok),
        ],
        grid=(P * tg_size, n_tiles, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(n_tok, P, d), (n_tiles, P, k_c, n_pairs)],
        output_dtypes=[y_core.dtype, mx.float32],
    )
    grad_theta = mx.sum(grad_theta_tiles, axis=0)
    DISPATCH_STATS.record(
        "complex_bfly_bwd",
        n_vecs=n_tok * P,
        bytes_read=int(2 * y_core.size * y_core.itemsize + 2 * cos_t.size * 4),
        bytes_written=int(grad_z.size * grad_z.itemsize + grad_theta_tiles.size * 4),
        barriers=2 * k_c + 2,
        tg_sram_bytes=2 * d * 4,
        tg_threads=tg_size,
        is_backward=True,
    )
    return grad_z, grad_theta


def metal_real_givens_core_backward(
    y_core: mx.array,
    cotangent: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    tile_tok: int = 16,
) -> tuple[mx.array, mx.array]:
    """Reversible Metal backward pass for `y_core = B_givens(theta) z`."""
    n_tok, P, d = y_core.shape
    k_r = _check_pow2_width(d)
    if d > 2048:
        raise ValueError(f"Single-pass reversible backward supports d <= 2048, got d={d}")
    n_pairs = d // 2
    tg_size = min(MAX_THREADS_PER_TG, max(32, n_pairs))
    n_tiles = (n_tok + tile_tok - 1) // tile_tok

    ker = _get_metal_kernel(
        "llmopt_real_givens_bwd",
        ("y_core", "cotangent", "cos_table", "sin_table"),
        ("grad_z", "grad_theta_tiles"),
        _REAL_GIVENS_BWD_SRC,
    )
    grad_z, grad_theta_tiles = ker(
        inputs=[y_core, cotangent, cos_t.astype(mx.float32), sin_t.astype(mx.float32)],
        template=[
            ("T", y_core.dtype),
            ("D", d),
            ("KR", k_r),
            ("P_CNT", P),
            ("TG_SIZE", tg_size),
            ("TILE_TOK", tile_tok),
            ("N_TOK", n_tok),
        ],
        grid=(P * tg_size, n_tiles, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(n_tok, P, d), (n_tiles, P, k_r, n_pairs)],
        output_dtypes=[y_core.dtype, mx.float32],
    )
    grad_theta = mx.sum(grad_theta_tiles, axis=0)
    DISPATCH_STATS.record(
        "real_givens_bwd",
        n_vecs=n_tok * P,
        bytes_read=int(2 * y_core.size * y_core.itemsize + 2 * cos_t.size * 4),
        bytes_written=int(grad_z.size * grad_z.itemsize + grad_theta_tiles.size * 4),
        barriers=2 * k_r + 2,
        tg_sram_bytes=2 * d * 4,
        tg_threads=tg_size,
        is_backward=True,
    )
    return grad_z, grad_theta


@mx.custom_function
def _metal_complex_core_autograd(z_flat: mx.array, theta_eff: mx.array) -> mx.array:
    """`z_flat`: `(n_tok, P, d)`, `theta_eff`: `(P, k_c, d_c // 2)` (continuous or STE-quantized)."""
    n_tok, P, d = z_flat.shape
    c = mx.cos(theta_eff)
    s = mx.sin(theta_eff)
    return metal_complex_butterfly_forward(
        z_flat,
        P=P,
        d=d,
        phase_kind="predecoded",
        cos_table=c,
        sin_table=s,
        broadcast_in=False,
        sum_out=False,
    )


@_metal_complex_core_autograd.vjp
def _metal_complex_core_autograd_vjp(
    primals: tuple[mx.array, mx.array],
    cotangent: mx.array,
    output: mx.array,
) -> tuple[mx.array, mx.array]:
    _z_flat, theta_eff = primals
    c = mx.cos(theta_eff)
    s = mx.sin(theta_eff)
    gz, gth = metal_complex_core_backward(output, cotangent, c, s)
    return gz, gth


@mx.custom_function
def _metal_real_givens_core_autograd(z_flat: mx.array, theta_eff: mx.array) -> mx.array:
    """`z_flat`: `(n_tok, P, d)`, `theta_eff`: `(P, k_r, d // 2)`."""
    _n_tok, P, d = z_flat.shape
    c = mx.cos(theta_eff)
    s = mx.sin(theta_eff)
    return metal_real_butterfly_forward(
        z_flat,
        P=P,
        d=d,
        real_kind="givens_precomp",
        cos_table=c,
        sin_table=s,
        broadcast_in=False,
        sum_out=False,
    )


@_metal_real_givens_core_autograd.vjp
def _metal_real_givens_core_autograd_vjp(
    primals: tuple[mx.array, mx.array],
    cotangent: mx.array,
    output: mx.array,
) -> tuple[mx.array, mx.array]:
    _z_flat, theta_eff = primals
    c = mx.cos(theta_eff)
    s = mx.sin(theta_eff)
    gz, gth = metal_real_givens_core_backward(output, cotangent, c, s)
    return gz, gth


def fused_complex_butterfly_trainable(
    x_p: mx.array,
    theta: mx.array,
    a: mx.array | None,
    b: mx.array | None,
    u_lr: mx.array | None = None,
    v_lr: mx.array | None = None,
    n_roots: int = 0,
) -> mx.array:
    """Differentiable Metal forward + reversible Metal backward pass for Complex Phase Butterfly
    (both continuous `n_roots == 0` and STE QAT `n_roots >= 2`)!
    `x_p`: `(..., P, d)` -> returns `(..., P, d)` with exact gradients w.r.t. `(x_p, theta, a, b, u_lr, v_lr)`."""
    orig = x_p.shape[:-2]
    P, d = x_p.shape[-2], x_p.shape[-1]
    n_tok = 1
    for s_dim in orig:
        n_tok *= int(s_dim)
    flat_x = x_p.reshape(n_tok, P, d)

    th_eff = theta
    if n_roots >= 2:
        delta = float((2.0 * math.pi) / float(n_roots))
        th_q = mx.round(theta / delta) * delta
        th_eff = mx.stop_gradient(th_q - theta) + theta

    z = flat_x * a if a is not None else flat_x
    core = _metal_complex_core_autograd(z, th_eff)
    y = core * b if b is not None else core
    if u_lr is not None and v_lr is not None:
        xp = flat_x.transpose(1, 0, 2)
        y = y + ((xp @ u_lr) @ v_lr).transpose(1, 0, 2)
    return y.reshape(*orig, P, d)


def fused_real_givens_trainable(
    x_p: mx.array,
    theta: mx.array,
    a: mx.array | None,
    b: mx.array | None,
    u_lr: mx.array | None = None,
    v_lr: mx.array | None = None,
) -> mx.array:
    """Differentiable Metal forward + reversible Metal backward pass for Real Givens Butterfly!"""
    orig = x_p.shape[:-2]
    P, d = x_p.shape[-2], x_p.shape[-1]
    n_tok = 1
    for s_dim in orig:
        n_tok *= int(s_dim)
    flat_x = x_p.reshape(n_tok, P, d)
    z = flat_x * a if a is not None else flat_x
    core = _metal_real_givens_core_autograd(z, theta)
    y = core * b if b is not None else core
    if u_lr is not None and v_lr is not None:
        xp = flat_x.transpose(1, 0, 2)
        y = y + ((xp @ u_lr) @ v_lr).transpose(1, 0, 2)
    return y.reshape(*orig, P, d)


# ============================================================================
# 6. Paley-12 Mixed Hadamard Metal Forward & Transpose/Adjoint (192, 384, 768)
# ============================================================================


def metal_paley12_hadamard_forward(
    x: mx.array,
    *,
    P: int,
    d: int,
    adjoint: bool = False,
    wrong_orientation_control: bool = False,
    cos_rot: mx.array | None = None,
    sin_rot: mx.array | None = None,
    a: mx.array | None = None,
    b: mx.array | None = None,
    u_lr: mx.array | None = None,
    v_lr: mx.array | None = None,
    check_finite: bool = False,
) -> mx.array:
    """Fused Apple Metal Mixed Hadamard `M_{12m} = (H_{12} \\otimes H_m) / sqrt(12m)` for `d in {192, 384, 768}`!
    When `adjoint=True`, uses `H_{12}^T` (unless `wrong_orientation_control=True`, which deliberately
    uses `H_{12}` to verify that forgetting `H_{12}^T != H_{12}` breaks inversion!)."""
    if d not in SUPPORTED_PALEY12_WIDTHS:
        raise ValueError(f"Paley-12 mixed Hadamard supports widths {SUPPORTED_PALEY12_WIDTHS}, got {d!r}")
    m = d // 12
    k_m = int(round(math.log2(m)))
    if x.ndim < 2 or x.shape[-2:] != (P, d):
        raise ValueError(f"Expected x.shape[-2:] == ({P}, {d}), got {x.shape}")
    if check_finite:
        _ensure_finite_mx(x, "Paley-12 input x")

    orig_prefix = x.shape[:-2]
    n_tok = 1
    for dv in orig_prefix:
        n_tok *= int(dv)
    x_flat = x.reshape(n_tok, P, d)

    a_arr, b_arr, u_arr, v_arr, r = _prepare_scales_and_lr(P, d, a, b, u_lr, v_lr, check_finite)

    use_rot = (cos_rot is not None) and (sin_rot is not None)
    if use_rot:
        assert cos_rot is not None and sin_rot is not None
        if cos_rot.shape != (P, d // 2) or sin_rot.shape != (P, d // 2):
            raise ValueError(f"Pair rotation tables must have shape ({P}, {d // 2})")
        c_buf = cos_rot.astype(mx.float32)
        s_buf = sin_rot.astype(mx.float32)
    else:
        c_buf, s_buf = _DUMMY_F32, _DUMMY_F32

    use_transpose_h12 = adjoint and (not wrong_orientation_control)
    h12_mx = mx.array(PALEY12_T_F32_NP if use_transpose_h12 else PALEY12_F32_NP)
    tg_size = min(MAX_THREADS_PER_TG, 12 * (m // 2))  # 96, 192, or 256

    ker = _get_metal_kernel(
        "llmopt_paley12_hadamard",
        ("x", "h12_mat", "cos_rot", "sin_rot", "a", "b", "u_lr", "v_lr"),
        ("out",),
        _PALEY12_HADAMARD_SRC,
    )
    (out,) = ker(
        inputs=[x_flat, h12_mx, c_buf, s_buf, a_arr, b_arr, u_arr, v_arr],
        template=[
            ("T", x.dtype),
            ("D", d),
            ("KM", k_m),
            ("P_CNT", P),
            ("RANK_R", r),
            ("TG_SIZE", tg_size),
            ("USE_PAIR_ROT", 1 if use_rot else 0),
        ],
        grid=(P * tg_size, n_tok, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(n_tok, P, d)],
        output_dtypes=[x.dtype],
    )
    DISPATCH_STATS.record(
        "paley12_hadamard_adj" if adjoint else "paley12_hadamard_fwd",
        n_vecs=n_tok * P,
        bytes_read=int(x_flat.size * x_flat.itemsize + 144 * 4 + 2 * P * d * 4),
        bytes_written=int(x_flat.size * x_flat.itemsize),
        barriers=2 * k_m + 2,
        tg_sram_bytes=2 * d * 4,
        tg_threads=tg_size,
    )
    return out.reshape(*orig_prefix, P, d)


# ============================================================================
# 7. Versioned Binary Checkpoint Layout (`V1BFLY\x01`) & Fresh-Process Decode
# ============================================================================


def export_v1bfly_binary_artifact(
    out_path: Path,
    *,
    header_meta: dict[str, Any],
    tensors: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Serialize a frozen versioned `V1BFLY\\x01` deployable checkpoint file with embedded JSON manifest
    and raw aligned binary tensor payloads (`no pickle`, `no .npz zip overhead`, exact byte accounting!)."""
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        entries.append(
            {
                "name": name,
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        blobs.append(raw)
        offset += len(raw)

    full_meta = {
        "format_magic": "V1BFLY_v1",
        "format_version": V1BFLY_FORMAT_VERSION,
        "layout_contract": {
            "complex_pairing": "adjacent_(2j,2j+1)",
            "bit_packing_m4": "little_endian_2bit_4codes_per_uint8",
            "bit_packing_m16": "little_endian_4bit_2nibbles_per_uint8",
            "stage_order": "ascending_span_1_to_half",
            "input_diagonal": "a_applied_before_butterfly",
            "output_diagonal": "b_applied_after_butterfly",
            "low_rank_residual": "computed_from_original_unscaled_input_(x@U)@V",
            "rectangular_blocks": "qkv_P3_bcast_wo_P1_fc1_P4_bcast_fc2_P4_sum_out",
            "normalization": "inv_sqrt2_per_stage",
            "adjoint_rule": "reversed_stages_conjugate_twiddle_and_H12_transpose",
        },
        "model_meta": header_meta,
        "tensors": entries,
        "payload_total_bytes": offset,
    }
    meta_bytes = json.dumps(full_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(V1BFLY_MAGIC)
        f.write(struct.pack("<II", V1BFLY_FORMAT_VERSION, len(meta_bytes)))
        f.write(meta_bytes)
        for b in blobs:
            f.write(b)

    file_bytes = out_path.read_bytes()
    return {
        "file_bytes": len(file_bytes),
        "header_bytes": 16 + len(meta_bytes),
        "payload_bytes": offset,
        "artifact_sha256": hashlib.sha256(file_bytes).hexdigest(),
        "n_tensors": len(entries),
    }


_V1BFLY_ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {"format_magic", "format_version", "layout_contract", "model_meta", "tensors", "payload_total_bytes"}
)
_V1BFLY_ALLOWED_TENSOR_KEYS: frozenset[str] = frozenset({"name", "dtype", "shape", "offset", "nbytes", "sha256"})


def load_v1bfly_binary_artifact(
    in_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fail-closed reader for `V1BFLY\\x01` binary checkpoints.

    Enforces:
      - optional external whole-file SHA-256 digest pin (`expected_sha256`),
      - exact top-level and per-tensor manifest schema key whitelists,
      - unique tensor names (`rejecting duplicate names`),
      - non-negative, non-overlapping `[offset, offset + nbytes)` intervals that partition
        `[0, payload_total_bytes)` with zero unclaimed gap or trailing bytes,
      - per-tensor SHA-256 digest, shape*itemsize byte match, and finite floating values.
    """
    raw = in_path.read_bytes()
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"External V1BFLY file SHA-256 mismatch on {in_path.name}: got {actual_sha}, expected {expected_sha256}"
            )
    if len(raw) < 16 or raw[:8] != V1BFLY_MAGIC:
        raise ValueError(f"Invalid V1BFLY magic header in {in_path.name}")
    ver, meta_len = struct.unpack("<II", raw[8:16])
    if ver != V1BFLY_FORMAT_VERSION:
        raise ValueError(f"Unsupported V1BFLY version {ver} != {V1BFLY_FORMAT_VERSION}")
    if 16 + meta_len > len(raw):
        raise ValueError("Truncated V1BFLY manifest header")
    meta = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
    if not isinstance(meta, dict) or set(meta.keys()) != _V1BFLY_ALLOWED_TOP_KEYS:
        raise ValueError(f"Unexpected V1BFLY top-level manifest schema keys: {sorted(meta.keys()) if isinstance(meta, dict) else type(meta)}")
    if meta.get("format_magic") != "V1BFLY_v1" or meta.get("format_version") != V1BFLY_FORMAT_VERSION:
        raise ValueError("Invalid V1BFLY format_magic or format_version in manifest")
    if not isinstance(meta.get("model_meta"), dict) or not isinstance(meta.get("layout_contract"), dict):
        raise ValueError("V1BFLY model_meta and layout_contract must be dicts")
    if not isinstance(meta.get("tensors"), list):
        raise ValueError("V1BFLY tensors manifest must be a list")

    payload_start = 16 + meta_len
    payload = raw[payload_start:]
    payload_total = meta["payload_total_bytes"]
    if isinstance(payload_total, bool) or not isinstance(payload_total, int) or payload_total < 0:
        raise ValueError(f"Invalid V1BFLY payload_total_bytes: {payload_total!r}")
    if len(payload) != payload_total:
        raise ValueError(f"Truncated/trailing V1BFLY payload: expected {payload_total} B, got {len(payload)} B")

    tensors: dict[str, np.ndarray] = {}
    intervals: list[tuple[int, int, str]] = []
    for ent in meta["tensors"]:
        if not isinstance(ent, dict) or set(ent.keys()) != _V1BFLY_ALLOWED_TENSOR_KEYS:
            raise ValueError(f"Unexpected V1BFLY tensor entry schema: {ent!r}")
        name = ent["name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid V1BFLY tensor name: {name!r}")
        if name in tensors:
            raise ValueError(f"Duplicate tensor name {name!r} in V1BFLY manifest")
        off = ent["offset"]
        nb = ent["nbytes"]
        if isinstance(off, bool) or not isinstance(off, int) or isinstance(nb, bool) or not isinstance(nb, int):
            raise ValueError(f"Non-integer offset/nbytes on tensor {name!r}")
        if off < 0 or nb < 0 or off + nb > len(payload):
            raise ValueError(f"Out-of-bounds byte range [{off}, {off + nb}) on tensor {name!r}")
        shape = ent["shape"]
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} on tensor {name!r}")
        dt = np.dtype(ent["dtype"])
        expected_nb = int(np.prod(shape, dtype=np.int64)) * int(dt.itemsize)
        if expected_nb != nb:
            raise ValueError(f"Byte-length mismatch for shape {shape} ({dt}) on tensor {name!r}: {expected_nb} != {nb}")
        sl = payload[off : off + nb]
        if len(sl) != nb or hashlib.sha256(sl).hexdigest() != ent["sha256"]:
            raise ValueError(f"Corrupted tensor {name} in V1BFLY payload")
        arr = np.frombuffer(sl, dtype=dt).reshape(shape).copy()
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Fail-closed NaN/Inf in loaded V1BFLY tensor {name}")
        tensors[name] = arr
        intervals.append((off, off + nb, name))

    # Enforce exact non-overlapping byte partition of `[0, len(payload))` (zero overlaps, zero unclaimed gaps/trailing bytes!):
    intervals.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for start_b, end_b, name in intervals:
        if start_b < cursor:
            raise ValueError(f"Overlapping byte range at tensor {name!r}: start {start_b} < cursor {cursor}")
        if start_b > cursor:
            raise ValueError(f"Unclaimed gap bytes [{cursor}, {start_b}) before tensor {name!r}")
        cursor = end_b
    if cursor != len(payload):
        raise ValueError(f"Unclaimed trailing payload bytes [{cursor}, {len(payload)}) in V1BFLY")

    return meta, tensors
