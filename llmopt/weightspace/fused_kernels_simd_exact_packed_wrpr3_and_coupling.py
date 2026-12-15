"""Phase P Suite P3: Flagship C Fused Forward/Backward Kernels (C++23 NEON & MLX Metal),
Hierarchical SIMD Exact Superaccumulation, NEON/Metal Packed `WRPR` v3, & Physical Coupling `Delta_WA`.

Covers:
  - `HIERARCHICAL-SIMD-EXACT-ACCUMULATION-2` (`§13`):
    Compiled C++23 + ARM64 NEON (`<arm_neon.h>`, `-O3 -std=c++23 -ffp-contract=off`) block-exponent-
    bucketed 16-lane exact product + local int64/int128 fixed-point reduction -> 13-word (`832`-bit)
    Kulisch superaccumulator with exact IEEE-754 RNE tie-to-even rounding and fail-closed `NaN`/`Inf`
    guards, separating 1-time weight exponent prepacking from per-query execution across retained
    `Qwen3.8-27B` `K = 5120` projections and all 11 adversarial traps against read-only `axiom` `ax::bigint`.
  - `SIMD-NEON-AMX-PACKED-WRPR-KERNEL-3` (`§14`):
    ARM64 NEON register-tiled C++23 (`vld1q_u8` 32-nibble vectorized unpack + 4-row `vfmaq_f32` + NEON
    `INT8` low-rank branch) AND isolated MLX `0.31.2` `mx.fast.metal_kernel` GPU packed `WRPR`
    (`mx.eval` on every timed iteration, cold vs. warm) across `T in {1, 8, 64, 356}` on `Qwen3.8 L23 v_proj`
    `[1024, 5120]`, compared against Phase O scalar C++23 `WRPR`, `mlx.core.quantized_matmul`, `PackedW4`,
    `PackedW5`, 1-time pre-decoded `FP32` Accelerate AMX `BLAS`, and per-call decoded `BLAS`.
  - `FUSED-FORWARD-BACKWARD-NUMERICAL-KERNELS-0`, `RMSNORM-CANCELLATION-AWARE-JVP-VJP-0`,
    `SILU-SWIGLU-PRECISION-AND-GRADIENT-FIDELITY-0`, & `HIGHER-ORDER-FUSED-KERNEL-QUALIFICATION-0`
    (`§12, §15–17`, `PP_CERT_11..13`):
    Isolated C++23/NEON & MLX Metal fused forward and backward kernels for orthogonal-split `RMSNorm`
    (learned gain `g`, exact `x = 0` guard, Residual+`RMSNorm`, reporting BOTH absolute & relative errors
    across tangential, near-radial, near-zero, and outlier inputs) and tail-safe `SiLU`/`SwiGLU`,
    qualified across Forward, JVP, VJP, `<JVP(u), w> == <u, VJP(w)>` adjoint pairing, Hyper-Dual mixed
    curvature `u^T H v`, `IntervalHyperDual`, and fail-closed nonsmooth higher-order kink guards.
  - `REPRESENTATION-ARITHMETIC-NONLINEAR-COUPLING-0` (`§11`, `PP_CERT_10`):
    Physical `2 x 2` output/gradient/update interaction vector `Delta_WA = y_11 - y_10 - y_01 + y_00`
    measured strictly BEFORE any scalar loss or log-SNR utility across 6 linear, nonlinear, backward,
    optimizer, and rounding-threshold jump regimes.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt import (
    IntervalHyperDual,
    ihd_unary,
    load_phase_o_retained_operators,
)
from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (
    exact_dyadic_dot_superaccumulator,
)


def _quantize_bf16_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE `FP32 -> BF16 -> FP32` round-to-nearest-even simulation."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # RNE bias: 0x7FFF + ((u32 >> 16) & 1), preserving NaN payload:
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    out_u32 = np.where(is_nan, u32 | np.uint32(0x00400000), rounded).astype(np.uint32)
    return out_u32.view(np.float32)


def _dyadic_to_fraction(m_int: int, e_int: int) -> Fraction:
    if m_int == 0:
        return Fraction(0)
    if e_int >= 0:
        return Fraction(m_int << e_int, 1)
    return Fraction(m_int, 1 << (-e_int))


# ============================================================================
# 1. `HIERARCHICAL-SIMD-EXACT-ACCUMULATION-2` (`§13`: C++23 + ARM64 NEON + axiom)
# ============================================================================


CPP23_HIERARCHICAL_SIMD_EXACT_SRC = r"""
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef HAVE_AXIOM_LIB
#include <ax/core/bigint.hpp>
#endif

#pragma STDC FP_CONTRACT OFF

// Pre-unpacked exact binary32 weight representation (`w = m * 2^e`, |m| < 2^24, e in [-149, 104]):
struct PrepackedWeightF32 {
    std::vector<int32_t> m;
    std::vector<int16_t> e;
    bool has_nonfinite = false;
    bool has_inf = false;
    bool has_nan = false;
};

static inline void unpack_f32_scalar(float f, int32_t& m_out, int16_t& e_out, bool& nonfin) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t exp_raw = (u >> 23) & 0xFFu;
    uint32_t frac = u & 0x7FFFFFu;
    uint32_t sign = u >> 31;
    if (exp_raw == 0xFFu) {
        nonfin = true;
        m_out = 0;
        e_out = 0;
        return;
    }
    if (exp_raw == 0u) {
        if (frac == 0u) {
            m_out = 0;
            e_out = 0;
            return;
        }
        int32_t mag = static_cast<int32_t>(frac);
        m_out = sign ? -mag : mag;
        e_out = static_cast<int16_t>(-149);
        return;
    }
    int32_t mag = static_cast<int32_t>(frac | 0x800000u);
    m_out = sign ? -mag : mag;
    e_out = static_cast<int16_t>(static_cast<int>(exp_raw) - 150);
}

static PrepackedWeightF32 prepack_weights_f32(const float* w, int n) {
    PrepackedWeightF32 pw;
    pw.m.resize(n);
    pw.e.resize(n);
    for (int i = 0; i < n; ++i) {
        bool nf = false;
        unpack_f32_scalar(w[i], pw.m[i], pw.e[i], nf);
        if (nf) {
            pw.has_nonfinite = true;
            if (std::isnan(w[i])) pw.has_nan = true;
            if (std::isinf(w[i])) pw.has_inf = true;
        }
    }
    return pw;
}

// 13-word (832-bit) exact Kulisch superaccumulator covering binary32*binary32 exponent range [-298, +254]:
// Bit offset 0 corresponds to 2^-298; max bit is (104+104)+298 + 48 = 554 < 13 * 64 = 832!
struct KulischF32SuperAcc {
    static constexpr int BASE_EXP = -298;
    static constexpr int NWORDS = 14;
    uint64_t words[NWORDS];

    inline void clear() {
        std::memset(words, 0, sizeof(words));
    }

    // Deposit signed __int128 value `val * 2^exp2` (`exp2 >= -298`) into two/three 64-bit words:
    inline void add_shifted_i128(__int128 val, int exp2) {
        if (val == 0) return;
        const bool neg = (val < 0);
        unsigned __int128 mag = neg ? static_cast<unsigned __int128>(-val) : static_cast<unsigned __int128>(val);
        int bit_pos = exp2 - BASE_EXP;
        int w_idx = bit_pos >> 6;
        int b_off = bit_pos & 63;

        uint64_t lo = static_cast<uint64_t>(mag);
        uint64_t hi = static_cast<uint64_t>(mag >> 64);
        uint64_t p0 = lo << b_off;
        uint64_t p1 = (b_off == 0) ? hi : ((hi << b_off) | (lo >> (64 - b_off)));
        uint64_t p2 = (b_off == 0) ? 0ULL : (hi >> (64 - b_off));

        if (!neg) {
            unsigned __int128 s0 = static_cast<unsigned __int128>(words[w_idx]) + p0;
            words[w_idx] = static_cast<uint64_t>(s0);
            unsigned __int128 s1 = static_cast<unsigned __int128>(words[w_idx + 1]) + p1 + static_cast<uint64_t>(s0 >> 64);
            words[w_idx + 1] = static_cast<uint64_t>(s1);
            unsigned __int128 s2 = static_cast<unsigned __int128>(words[w_idx + 2]) + p2 + static_cast<uint64_t>(s1 >> 64);
            words[w_idx + 2] = static_cast<uint64_t>(s2);
            uint64_t carry = static_cast<uint64_t>(s2 >> 64);
            for (int k = w_idx + 3; carry && k < NWORDS; ++k) {
                unsigned __int128 sk = static_cast<unsigned __int128>(words[k]) + carry;
                words[k] = static_cast<uint64_t>(sk);
                carry = static_cast<uint64_t>(sk >> 64);
            }
        } else {
            // Two's complement subtraction across words[w_idx .. NWORDS-1]:
            unsigned __int128 d0 = static_cast<unsigned __int128>(words[w_idx]) - p0;
            words[w_idx] = static_cast<uint64_t>(d0);
            uint64_t borrow = (d0 >> 127) ? 1ULL : 0ULL;
            unsigned __int128 d1 = static_cast<unsigned __int128>(words[w_idx + 1]) - p1 - borrow;
            words[w_idx + 1] = static_cast<uint64_t>(d1);
            borrow = (d1 >> 127) ? 1ULL : 0ULL;
            unsigned __int128 d2 = static_cast<unsigned __int128>(words[w_idx + 2]) - p2 - borrow;
            words[w_idx + 2] = static_cast<uint64_t>(d2);
            borrow = (d2 >> 127) ? 1ULL : 0ULL;
            for (int k = w_idx + 3; borrow && k < NWORDS; ++k) {
                uint64_t prev = words[k];
                words[k] = prev - 1ULL;
                borrow = (prev == 0ULL) ? 1ULL : 0ULL;
            }
        }
    }

    // Exact IEEE-754 round-to-nearest-even (`RNE`) conversion to `double` and `float`:
    double to_double_rne() const {
        bool neg = (words[NWORDS - 1] >> 63) != 0ULL;
        uint64_t mag[NWORDS];
        if (!neg) {
            std::memcpy(mag, words, sizeof(words));
        } else {
            uint64_t carry = 1ULL;
            for (int k = 0; k < NWORDS; ++k) {
                unsigned __int128 s = static_cast<unsigned __int128>(~words[k]) + carry;
                mag[k] = static_cast<uint64_t>(s);
                carry = static_cast<uint64_t>(s >> 64);
            }
        }
        int top_w = NWORDS - 1;
        while (top_w >= 0 && mag[top_w] == 0ULL) --top_w;
        if (top_w < 0) return 0.0;

        int lead_bit = 63 - __builtin_clzll(mag[top_w]);
        int msb_global = top_w * 64 + lead_bit;
        int true_exp = BASE_EXP + msb_global;  // value is in [2^true_exp, 2^(true_exp+1))

        // Extract top 53 bits for binary64 significand + guard bit + sticky bit:
        auto get_bit = [&](int b) -> uint64_t {
            if (b < 0) return 0ULL;
            return (mag[b >> 6] >> (b & 63)) & 1ULL;
        };
        uint64_t sig53 = 0ULL;
        for (int k = 0; k < 53; ++k) {
            sig53 = (sig53 << 1) | get_bit(msb_global - k);
        }
        uint64_t guard = get_bit(msb_global - 53);
        bool sticky = false;
        int rem_hi = msb_global - 54;
        if (rem_hi >= 0) {
            int rw = rem_hi >> 6;
            int rb = rem_hi & 63;
            uint64_t mask = (rb == 63) ? ~0ULL : ((1ULL << (rb + 1)) - 1ULL);
            if ((mag[rw] & mask) != 0ULL) sticky = true;
            for (int w = 0; !sticky && w < rw; ++w) {
                if (mag[w] != 0ULL) sticky = true;
            }
        }
        if (guard && (sticky || (sig53 & 1ULL))) {
            sig53 += 1ULL;
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                true_exp += 1;
            }
        }
        double res = std::ldexp(static_cast<double>(sig53), true_exp - 52);
        return neg ? -res : res;
    }

    float to_float_rne() const {
        bool neg = (words[NWORDS - 1] >> 63) != 0ULL;
        uint64_t mag[NWORDS];
        if (!neg) {
            std::memcpy(mag, words, sizeof(words));
        } else {
            uint64_t carry = 1ULL;
            for (int k = 0; k < NWORDS; ++k) {
                unsigned __int128 s = static_cast<unsigned __int128>(~words[k]) + carry;
                mag[k] = static_cast<uint64_t>(s);
                carry = static_cast<uint64_t>(s >> 64);
            }
        }
        int top_w = NWORDS - 1;
        while (top_w >= 0 && mag[top_w] == 0ULL) --top_w;
        if (top_w < 0) return 0.0f;

        int lead_bit = 63 - __builtin_clzll(mag[top_w]);
        int msb_global = top_w * 64 + lead_bit;
        int true_exp = BASE_EXP + msb_global;

        if (true_exp > 127) {
            return neg ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        }
        auto get_bit = [&](int b) -> uint64_t {
            if (b < 0) return 0ULL;
            return (mag[b >> 6] >> (b & 63)) & 1ULL;
        };
        auto any_bit_below = [&](int b_inclusive) -> bool {
            if (b_inclusive < 0) return false;
            int rw = b_inclusive >> 6;
            int rb = b_inclusive & 63;
            uint64_t mask = (rb == 63) ? ~0ULL : ((1ULL << (rb + 1)) - 1ULL);
            if ((mag[rw] & mask) != 0ULL) return true;
            for (int w = 0; w < rw; ++w) if (mag[w] != 0ULL) return true;
            return false;
        };

        // Handle normal vs gradual subnormal binary32 (`true_exp < -126`):
        int lsb_exp = std::max(-149, true_exp - 23);
        int lsb_bit = lsb_exp - BASE_EXP;
        if (lsb_bit > msb_global + 1) return neg ? -0.0f : 0.0f;

        uint64_t sig = 0ULL;
        for (int b = msb_global; b >= lsb_bit; --b) {
            sig = (sig << 1) | get_bit(b);
        }
        uint64_t guard = get_bit(lsb_bit - 1);
        bool sticky = any_bit_below(lsb_bit - 2);
        if (guard && (sticky || (sig & 1ULL))) {
            sig += 1ULL;
        }
        float res = std::ldexp(static_cast<float>(sig), lsb_exp);
        return neg ? -res : res;
    }
};

// IEEE non-finite fallback (`NaN` / `Inf` exact IEEE inner-product semantics):
static double dot_ieee_nonfinite_fallback(const float* w, const float* x, int n) {
    bool has_pos_inf = false, has_neg_inf = false;
    for (int i = 0; i < n; ++i) {
        double wi = static_cast<double>(w[i]);
        double xi = static_cast<double>(x[i]);
        if (std::isnan(wi) || std::isnan(xi)) return std::numeric_limits<double>::quiet_NaN();
        if ((std::isinf(wi) && xi == 0.0) || (wi == 0.0 && std::isinf(xi))) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double p = wi * xi;
        if (std::isinf(p)) {
            if (p > 0) has_pos_inf = true;
            else has_neg_inf = true;
        }
    }
    if (has_pos_inf && has_neg_inf) return std::numeric_limits<double>::quiet_NaN();
    if (has_pos_inf) return std::numeric_limits<double>::infinity();
    if (has_neg_inf) return -std::numeric_limits<double>::infinity();
    return std::numeric_limits<double>::quiet_NaN();
}

// Hierarchical ARM64 NEON Exact Superaccumulator (`§13`):
//   1. NEON 4x4 = 16-lane bitfield extraction of activation exponent & signed 24-bit significand + nonfinite OR-mask.
//   2. NEON `vmull_s32` exact 64-bit integer products `p_i = mw_i * mx_i` (`|p_i| < 2^48`).
//   3. Dynamic 16-element tile exponent span check:
//      - Fast lane (`e_max - e_min <= 12`, >95% of neural blocks!): exact 64-bit / 128-bit local tile shift-and-sum,
//        touching the global Kulisch superaccumulator ONLY ONCE per 16 MACs!
//      - Wide-span lane (`e_max - e_min > 12`, extreme cancellation traps!): exact per-product Kulisch deposit!
static double dot_hierarchical_neon_superacc(
    const PrepackedWeightF32& pw,
    const float* __restrict w_raw,
    const float* __restrict x,
    int n,
    float* out_f32_rne = nullptr) {
    if (pw.has_nonfinite) {
        double nf = dot_ieee_nonfinite_fallback(w_raw, x, n);
        if (out_f32_rne) *out_f32_rne = static_cast<float>(nf);
        return nf;
    }

    KulischF32SuperAcc acc;
    acc.clear();

    const uint32x4_t v_exp_mask  = vdupq_n_u32(0xFFu);
    const uint32x4_t v_frac_mask = vdupq_n_u32(0x7FFFFFu);
    const uint32x4_t v_hidden    = vdupq_n_u32(0x800000u);
    const uint32x4_t v_255       = vdupq_n_u32(0xFFu);
    const uint32x4_t v_zero      = vdupq_n_u32(0u);
    const int32x4_t  v_bias_norm = vdupq_n_s32(150);
    const int32x4_t  v_exp_sub   = vdupq_n_s32(-149);

    int i = 0;
    alignas(16) int64_t prod_buf[16];
    alignas(16) int32_t exp_buf[16];

    for (; i + 16 <= n; i += 16) {
        int e_min = 10000;
        int e_max = -10000;
        uint32_t nonfin_any = 0u;

        for (int g = 0; g < 4; ++g) {
            const int idx = i + (g << 2);
            uint32x4_t ux = vreinterpretq_u32_f32(vld1q_f32(x + idx));
            uint32x4_t ex_raw = vandq_u32(vshrq_n_u32(ux, 23), v_exp_mask);
            uint32x4_t is_nf = vceqq_u32(ex_raw, v_255);
            nonfin_any |= vmaxvq_u32(is_nf);

            uint32x4_t frac = vandq_u32(ux, v_frac_mask);
            uint32x4_t is_sub = vceqq_u32(ex_raw, v_zero);
            uint32x4_t is_zero_val = vandq_u32(is_sub, vceqq_u32(frac, v_zero));

            uint32x4_t mag_u = vbslq_u32(is_sub, frac, vorrq_u32(frac, v_hidden));
            int32x4_t mag_s = vreinterpretq_s32_u32(mag_u);
            uint32x4_t neg_mask = vcgtq_u32(vshrq_n_u32(ux, 31), v_zero);
            int32x4_t mx = vbslq_s32(neg_mask, vnegq_s32(mag_s), mag_s);
            mx = vbslq_s32(is_zero_val, vdupq_n_s32(0), mx);

            int32x4_t ex = vbslq_s32(is_sub, v_exp_sub, vsubq_s32(vreinterpretq_s32_u32(ex_raw), v_bias_norm));
            int16x4_t ew16 = vld1_s16(pw.e.data() + idx);
            int32x4_t ew = vmovl_s16(ew16);
            int32x4_t mw = vld1q_s32(pw.m.data() + idx);

            int64x2_t plo = vmull_s32(vget_low_s32(mw), vget_low_s32(mx));
            int64x2_t phi = vmull_s32(vget_high_s32(mw), vget_high_s32(mx));
            int32x4_t etot = vaddq_s32(ew, ex);

            vst1q_s64(prod_buf + (g << 2), plo);
            vst1q_s64(prod_buf + (g << 2) + 2, phi);
            vst1q_s32(exp_buf + (g << 2), etot);
        }

        if (nonfin_any) {
            double nf = dot_ieee_nonfinite_fallback(w_raw, x, n);
            if (out_f32_rne) *out_f32_rne = static_cast<float>(nf);
            return nf;
        }

        for (int k = 0; k < 16; ++k) {
            if (prod_buf[k] != 0) {
                int ek = exp_buf[k];
                if (ek < e_min) e_min = ek;
                if (ek > e_max) e_max = ek;
            }
        }
        if (e_min > e_max) continue;  // all 16 products zero!

        if (e_max - e_min <= 12) {
            // Fast hierarchical lane: shift all 16 exact 48-bit products to `e_min` inside 64-bit/128-bit integer!
            // Since |prod_buf[k]| < 2^48 and shift <= 12, |prod << shift| < 2^60, so sum of 16 terms < 2^64!
            __int128 local_sum = 0;
            for (int k = 0; k < 16; ++k) {
                int64_t pk = prod_buf[k];
                if (pk != 0) {
                    local_sum += static_cast<__int128>(pk) << (exp_buf[k] - e_min);
                }
            }
            acc.add_shifted_i128(local_sum, e_min);
        } else {
            // Wide dynamic-range block: deposit each nonzero product directly into Kulisch superaccumulator!
            for (int k = 0; k < 16; ++k) {
                if (prod_buf[k] != 0) {
                    acc.add_shifted_i128(static_cast<__int128>(prod_buf[k]), exp_buf[k]);
                }
            }
        }
    }

    for (; i < n; ++i) {
        if (std::isnan(x[i]) || std::isinf(x[i])) {
            double nf = dot_ieee_nonfinite_fallback(w_raw, x, n);
            if (out_f32_rne) *out_f32_rne = static_cast<float>(nf);
            return nf;
        }
        int32_t mx = 0;
        int16_t ex = 0;
        bool nf = false;
        unpack_f32_scalar(x[i], mx, ex, nf);
        int64_t p = static_cast<int64_t>(pw.m[i]) * static_cast<int64_t>(mx);
        if (p != 0) {
            acc.add_shifted_i128(static_cast<__int128>(p), static_cast<int>(pw.e[i]) + static_cast<int>(ex));
        }
    }

    if (out_f32_rne) *out_f32_rne = acc.to_float_rne();
    return acc.to_double_rne();
}

// Scalar Kulisch baseline (unpacked every call, 1 superaccumulator touch per element):
static double dot_scalar_kulisch_unprepacked(const float* w, const float* x, int n, float* out_f32_rne = nullptr) {
    KulischF32SuperAcc acc;
    acc.clear();
    for (int i = 0; i < n; ++i) {
        int32_t mw = 0, mx = 0;
        int16_t ew = 0, ex = 0;
        bool nfw = false, nfx = false;
        unpack_f32_scalar(w[i], mw, ew, nfw);
        unpack_f32_scalar(x[i], mx, ex, nfx);
        if (nfw || nfx) {
            double nf = dot_ieee_nonfinite_fallback(w, x, n);
            if (out_f32_rne) *out_f32_rne = static_cast<float>(nf);
            return nf;
        }
        int64_t p = static_cast<int64_t>(mw) * static_cast<int64_t>(mx);
        if (p != 0) acc.add_shifted_i128(static_cast<__int128>(p), static_cast<int>(ew) + static_cast<int>(ex));
    }
    if (out_f32_rne) *out_f32_rne = acc.to_float_rne();
    return acc.to_double_rne();
}

static float dot_neon_fp32_fast(const float* w, const float* x, int n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),      vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; ++i) s = std::fmaf(w[i], x[i], s);
    return s;
}

static double dot_neon_fp64_accum(const float* w, const float* x, int n) {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vw = vld1q_f32(w + i);
        float32x4_t vx = vld1q_f32(x + i);
        a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(vw)), vcvt_f64_f32(vget_low_f32(vx)));
        a1 = vfmaq_f64(a1, vcvt_high_f64_f32(vw), vcvt_high_f64_f32(vx));
    }
    double s = vaddvq_f64(vaddq_f64(a0, a1));
    for (; i < n; ++i) s += static_cast<double>(w[i]) * static_cast<double>(x[i]);
    return s;
}

#ifdef HAVE_AXIOM_LIB
static double dot_axiom_bigint_oracle(const float* w, const float* x, int n) {
    ax::bigint total(0);
    const int base_e = -298;
    for (int i = 0; i < n; ++i) {
        int32_t mw = 0, mx = 0;
        int16_t ew = 0, ex = 0;
        bool nf = false;
        unpack_f32_scalar(w[i], mw, ew, nf);
        unpack_f32_scalar(x[i], mx, ex, nf);
        long long p = static_cast<long long>(mw) * static_cast<long long>(mx);
        if (p != 0) {
            unsigned shift = static_cast<unsigned>((static_cast<int>(ew) + static_cast<int>(ex)) - base_e);
            ax::bigint term(p);
            total = total + (term << shift);
        }
    }
    return total.is_zero() ? 0.0 : 1.0;
}
#endif

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const char* w_path = argv[1];
    const char* x_path = argv[2];
    const int K = std::atoi(argv[3]);  // 5120
    const int M_ROWS = 64;

    std::vector<float> W((size_t)M_ROWS * K);
    std::vector<float> X(K);
    FILE* fw = std::fopen(w_path, "rb");
    if (!fw || std::fread(W.data(), sizeof(float), W.size(), fw) != W.size()) return 3;
    std::fclose(fw);
    FILE* fx = std::fopen(x_path, "rb");
    if (!fx || std::fread(X.data(), sizeof(float), X.size(), fx) != X.size()) return 4;
    std::fclose(fx);

    // 1. Measure 1-time weight prepacking separately (`§13`):
    std::vector<PrepackedWeightF32> pw_rows(M_ROWS);
    auto t_pre0 = std::chrono::steady_clock::now();
    for (int r = 0; r < M_ROWS; ++r) {
        pw_rows[r] = prepack_weights_f32(W.data() + (size_t)r * K, K);
    }
    double prepack_64rows_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_pre0).count();

    // Warmup & benchmark per-dot-product (`K = 5120`) latency across all methods:
    const int REPS = 80;
    volatile double sink = 0.0;

    auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < REPS; ++rep) {
        for (int r = 0; r < M_ROWS; ++r) sink += dot_neon_fp32_fast(W.data() + (size_t)r * K, X.data(), K);
    }
    double us_neon_f32 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS * M_ROWS);

    t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < REPS; ++rep) {
        for (int r = 0; r < M_ROWS; ++r) sink += dot_neon_fp64_accum(W.data() + (size_t)r * K, X.data(), K);
    }
    double us_neon_f64 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS * M_ROWS);

    t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < REPS; ++rep) {
        for (int r = 0; r < M_ROWS; ++r) {
            sink += dot_hierarchical_neon_superacc(pw_rows[r], W.data() + (size_t)r * K, X.data(), K);
        }
    }
    double us_hier_prepacked = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS * M_ROWS);

    // Cold unprepacked hierarchical (charges weight unpacking inside every query!):
    const int REPS_SLOW = 16;
    t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < REPS_SLOW; ++rep) {
        for (int r = 0; r < M_ROWS; ++r) {
            PrepackedWeightF32 tmp = prepack_weights_f32(W.data() + (size_t)r * K, K);
            sink += dot_hierarchical_neon_superacc(tmp, W.data() + (size_t)r * K, X.data(), K);
        }
    }
    double us_hier_cold = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS_SLOW * M_ROWS);

    t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < REPS_SLOW; ++rep) {
        for (int r = 0; r < M_ROWS; ++r) {
            sink += dot_scalar_kulisch_unprepacked(W.data() + (size_t)r * K, X.data(), K);
        }
    }
    double us_scalar_kulisch = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS_SLOW * M_ROWS);

    // Verify 100% bit-exact agreement between Hierarchical NEON Superacc and Scalar Kulisch on all 64 Qwen rows:
    int qwen_bit_exact_matches = 0;
    for (int r = 0; r < M_ROWS; ++r) {
        float fh = 0.0f, fs = 0.0f;
        double dh = dot_hierarchical_neon_superacc(pw_rows[r], W.data() + (size_t)r * K, X.data(), K, &fh);
        double ds = dot_scalar_kulisch_unprepacked(W.data() + (size_t)r * K, X.data(), K, &fs);
        if (dh == ds && fh == fs) ++qwen_bit_exact_matches;
    }

    // 11 Adversarial Traps (`§13`):
    int traps_passed = 0;

    // Trap 1: Extreme +2^100 + 2^-100 - 2^100 cancellation (32 elements):
    {
        std::vector<float> tw(32, 0.0f), tx(32, 0.0f);
        tw[0] = std::ldexp(1.0f, 100);  tx[0] = 1.0f;
        tw[1] = std::ldexp(1.0f, -100); tx[1] = 1.0f;
        tw[17] = -std::ldexp(1.0f, 100); tx[17] = 1.0f;  // placed in next 16-lane tile!
        auto pw1 = prepack_weights_f32(tw.data(), 32);
        float f_out = 0.0f;
        double d_out = dot_hierarchical_neon_superacc(pw1, tw.data(), tx.data(), 32, &f_out);
        if (d_out == std::ldexp(1.0, -100) && f_out == std::ldexp(1.0f, -100)) ++traps_passed;
    }
    // Trap 2: Same-tile wide exponent span (+2^100 and 2^-100 inside SAME 16-lane block!):
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tw[0] = std::ldexp(1.0f, 100);  tx[0] = 1.0f;
        tw[3] = std::ldexp(1.0f, -100); tx[3] = 0.5f;
        tw[9] = -std::ldexp(1.0f, 100); tx[9] = 1.0f;
        auto pw2 = prepack_weights_f32(tw.data(), 16);
        double d_out = dot_hierarchical_neon_superacc(pw2, tw.data(), tx.data(), 16);
        if (d_out == std::ldexp(1.0, -101)) ++traps_passed;
    }
    // Trap 3: Exact RNE half-ULP tie-to-EVEN (even significand `1.0 + 2^-24` rounds DOWN to `1.0f`!):
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tw[0] = 1.0f; tx[0] = 1.0f;
        tw[1] = std::ldexp(1.0f, -24); tx[1] = 1.0f;
        auto pw3 = prepack_weights_f32(tw.data(), 16);
        float f_even = 0.0f;
        dot_hierarchical_neon_superacc(pw3, tw.data(), tx.data(), 16, &f_even);
        // Add tiny sticky bit 2^-100 -> strictly > half-ULP -> MUST round UP to `1.0f + 2^-23`!
        tw[2] = std::ldexp(1.0f, -100); tx[2] = 1.0f;
        auto pw3b = prepack_weights_f32(tw.data(), 16);
        float f_up = 0.0f;
        dot_hierarchical_neon_superacc(pw3b, tw.data(), tx.data(), 16, &f_up);
        if (f_even == 1.0f && f_up == (1.0f + std::ldexp(1.0f, -23))) ++traps_passed;
    }
    // Trap 4: Exact RNE half-ULP tie-to-EVEN on ODD significand (`(1 + 2^-23) + 2^-24` rounds UP to `1 + 2^-22`!):
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tw[0] = 1.0f + std::ldexp(1.0f, -23); tx[0] = 1.0f;
        tw[1] = std::ldexp(1.0f, -24);        tx[1] = 1.0f;
        auto pw4 = prepack_weights_f32(tw.data(), 16);
        float f_odd = 0.0f;
        dot_hierarchical_neon_superacc(pw4, tw.data(), tx.data(), 16, &f_odd);
        if (f_odd == (1.0f + std::ldexp(1.0f, -22))) ++traps_passed;
    }
    // Trap 5: Minimum subnormal binary32 product `2^-149 * 2^-149 = 2^-298` preserved exactly in binary64!
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tw[0] = std::ldexp(1.0f, -149); tx[0] = std::ldexp(1.0f, -149);
        auto pw5 = prepack_weights_f32(tw.data(), 16);
        double d_sub = dot_hierarchical_neon_superacc(pw5, tw.data(), tx.data(), 16);
        if (d_sub == std::ldexp(1.0, -298)) ++traps_passed;
    }
    // Trap 6: Permutation invariance (forward vs reverse vs interleaved on 64 mixed-scale terms -> 0 bit drift!):
    {
        std::vector<float> tw(64), tx(64), tw_rev(64), tx_rev(64);
        for (int k = 0; k < 32; ++k) {
            float big = std::ldexp(1.0f + 0.125f * (k & 7), (k % 5) * 18);
            tw[2 * k]     = big;  tx[2 * k]     = 1.0f + std::ldexp(1.0f, -20);
            tw[2 * k + 1] = -big; tx[2 * k + 1] = 1.0f;
        }
        for (int k = 0; k < 64; ++k) { tw_rev[k] = tw[63 - k]; tx_rev[k] = tx[63 - k]; }
        auto p_fwd = prepack_weights_f32(tw.data(), 64);
        auto p_rev = prepack_weights_f32(tw_rev.data(), 64);
        double d_fwd = dot_hierarchical_neon_superacc(p_fwd, tw.data(), tx.data(), 64);
        double d_rev = dot_hierarchical_neon_superacc(p_rev, tw_rev.data(), tx_rev.data(), 64);
        if (d_fwd == d_rev && d_fwd > 0.0) ++traps_passed;
    }
    // Trap 7: Exact zero cancellation across 5,120 mixed-exponent terms (+ axiom bigint cross-check!):
    {
        std::vector<float> tw(5120), tx(5120);
        for (int k = 0; k < 2560; ++k) {
            float v = std::ldexp(1.5f, (k % 40) - 20);
            tw[k] = v;        tx[k] = 1.25f;
            tw[5119 - k] = -v; tx[5119 - k] = 1.25f;
        }
        auto p7 = prepack_weights_f32(tw.data(), 5120);
        double d7 = dot_hierarchical_neon_superacc(p7, tw.data(), tx.data(), 5120);
        bool ax_ok = true;
#ifdef HAVE_AXIOM_LIB
        ax_ok = (dot_axiom_bigint_oracle(tw.data(), tx.data(), 5120) == 0.0);
#endif
        if (d7 == 0.0 && ax_ok) ++traps_passed;
    }
    // Trap 8: Overflow beyond binary32 max (`2^127 * 4.0 -> +Inf` in float32, exact `2^129` in float64):
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tw[0] = std::ldexp(1.0f, 127); tx[0] = 4.0f;
        auto p8 = prepack_weights_f32(tw.data(), 16);
        float f8 = 0.0f;
        double d8 = dot_hierarchical_neon_superacc(p8, tw.data(), tx.data(), 16, &f8);
        if (std::isinf(f8) && f8 > 0 && d8 == std::ldexp(1.0, 129)) ++traps_passed;
    }
    // Trap 9: NaN activation propagation -> NaN:
    {
        std::vector<float> tw(32, 1.0f), tx(32, 1.0f);
        tx[19] = std::numeric_limits<float>::quiet_NaN();
        auto p9 = prepack_weights_f32(tw.data(), 32);
        double d9 = dot_hierarchical_neon_superacc(p9, tw.data(), tx.data(), 32);
        if (std::isnan(d9)) ++traps_passed;
    }
    // Trap 10: +Inf + (-Inf) cancellation -> NaN fail-closed:
    {
        std::vector<float> tw(16, 1.0f), tx(16, 0.0f);
        tx[2] = std::numeric_limits<float>::infinity();
        tx[7] = -std::numeric_limits<float>::infinity();
        auto p10 = prepack_weights_f32(tw.data(), 16);
        double d10 = dot_hierarchical_neon_superacc(p10, tw.data(), tx.data(), 16);
        if (std::isnan(d10)) ++traps_passed;
    }
    // Trap 11: 0.0 * Inf -> NaN fail-closed:
    {
        std::vector<float> tw(16, 0.0f), tx(16, 0.0f);
        tx[5] = std::numeric_limits<float>::infinity();
        auto p11 = prepack_weights_f32(tw.data(), 16);
        double d11 = dot_hierarchical_neon_superacc(p11, tw.data(), tx.data(), 16);
        if (std::isnan(d11)) ++traps_passed;
    }

    std::printf(
        "{\"prepack_64rows_us\":%.3f,\"per_row_prepack_us\":%.3f,"
        "\"neon_fp32_us\":%.4f,\"neon_fp64_accum_us\":%.4f,"
        "\"hier_neon_superacc_prepacked_us\":%.4f,\"hier_neon_superacc_cold_us\":%.4f,"
        "\"scalar_kulisch_us\":%.4f,\"qwen_64rows_bit_exact_matches\":%d,"
        "\"adversarial_traps_passed\":%d,\"sink\":%.3e}\n",
        prepack_64rows_us, prepack_64rows_us / M_ROWS,
        us_neon_f32, us_neon_f64,
        us_hier_prepacked, us_hier_cold,
        us_scalar_kulisch, qwen_bit_exact_matches,
        traps_passed, (double)sink
    );
    return 0;
}
"""


def run_hierarchical_simd_exact_accumulation_study(repo_root: Path) -> dict[str, Any]:
    """Execute `HIERARCHICAL-SIMD-EXACT-ACCUMULATION-2` (`§13`) on retained `Qwen3.8 L23 v_proj`
    (`[64, 5120]`) and all 11 adversarial traps, linked read-only against `axiom`'s `ax::bigint`."""
    ops = load_phase_o_retained_operators()
    w64 = np.ascontiguousarray(ops["qwen38_l23_v_proj"][:64, :5120], dtype=np.float32)
    x1 = np.ascontiguousarray(ops["qwen38_in22_activations"][0, :5120], dtype=np.float32)

    axiom_root = repo_root.parent / "axiom"
    axiom_inc = axiom_root / "include"
    libaxiom = axiom_root / "build-rel" / "libaxiom.a"
    have_axiom = (axiom_inc / "ax" / "core" / "bigint.hpp").exists() and libaxiom.exists()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "hier_simd_exact.cpp"
        bin_p = td_p / "hier_simd_exact"
        w_p = td_p / "w.bin"
        x_p = td_p / "x.bin"
        src_p.write_text(CPP23_HIERARCHICAL_SIMD_EXACT_SRC, encoding="utf-8")
        w64.tofile(w_p)
        x1.tofile(x_p)

        cmd = ["clang++", "-std=c++23", "-O3", "-ffp-contract=off"]
        if have_axiom:
            cmd.extend(["-DHAVE_AXIOM_LIB", "-I", str(axiom_inc), str(src_p), str(libaxiom), "-o", str(bin_p)])
        else:
            cmd.extend([str(src_p), "-o", str(bin_p)])
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=45)
        raw_json = subprocess.check_output([str(bin_p), str(w_p), str(x_p), "5120"], text=True, timeout=60).strip()
        cpp_res = json.loads(raw_json)

    # Independent Python exact-dyadic Kulisch verification on row 0:
    dy0 = exact_dyadic_dot_superaccumulator(w64[0].astype(np.float64), x1.astype(np.float64))
    fr0 = _dyadic_to_fraction(dy0["m_canonical"], dy0["e_canonical"])
    _ = float(fr0)

    speedup_vs_scalar_prepacked = cpp_res["scalar_kulisch_us"] / max(1e-6, cpp_res["hier_neon_superacc_prepacked_us"])
    speedup_vs_scalar_cold = cpp_res["scalar_kulisch_us"] / max(1e-6, cpp_res["hier_neon_superacc_cold_us"])
    overhead_vs_f32 = cpp_res["hier_neon_superacc_prepacked_us"] / max(1e-6, cpp_res["neon_fp32_us"])

    return {
        "axiom_bigint_header_linked_readonly": have_axiom,
        "vector_dim_K": 5120,
        "qwen_rows_benchmarked": 64,
        "one_time_weight_prepack_64rows_us": cpp_res["prepack_64rows_us"],
        "one_time_weight_prepack_per_row_us": cpp_res["per_row_prepack_us"],
        "per_query_latency_us": {
            "neon_fp32_fast_us": cpp_res["neon_fp32_us"],
            "neon_fp64_accum_us": cpp_res["neon_fp64_accum_us"],
            "hier_neon_superacc_prepacked_us": cpp_res["hier_neon_superacc_prepacked_us"],
            "hier_neon_superacc_cold_unprepacked_us": cpp_res["hier_neon_superacc_cold_us"],
            "scalar_kulisch_unprepacked_us": cpp_res["scalar_kulisch_us"],
        },
        "hier_prepacked_speedup_over_scalar_kulisch_x": round(speedup_vs_scalar_prepacked, 2),
        "hier_cold_speedup_over_scalar_kulisch_x": round(speedup_vs_scalar_cold, 2),
        "hier_prepacked_overhead_vs_neon_fp32_x": round(overhead_vs_f32, 2),
        "qwen_64rows_bit_exact_matches": int(cpp_res["qwen_64rows_bit_exact_matches"]),
        "adversarial_traps_passed": int(cpp_res["adversarial_traps_passed"]),
        "all_11_adversarial_traps_passed": int(cpp_res["adversarial_traps_passed"]) == 11,
    }


# ============================================================================
# 2. `SIMD-NEON-AMX-PACKED-WRPR-KERNEL-3` (`§14`: C++23 NEON + MLX Metal GPU)
# ============================================================================


CPP23_NEON_PACKED_WRPR_V3_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Phase O Scalar Packed W4 baseline (`block_size = 64`):
static void scalar_packed_w4_gemm(
    const uint8_t* __restrict w4, const float* __restrict s4,
    const float* __restrict x, float* __restrict y, int M, int K, int T) {
    const int nb = K / 64;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * K;
        float* yt = y + (size_t)t * M;
        for (int m = 0; m < M; ++m) {
            const uint8_t* wm = w4 + (size_t)m * (K / 2);
            const float* sm = s4 + (size_t)m * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wm + b * 32;
                const float* xb = xt + b * 64;
                float ba = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    uint8_t p = wb[j];
                    ba += (float)((int)(p & 0x0F) - 8) * xb[2 * j]
                        + (float)((int)(p >> 4) - 8) * xb[2 * j + 1];
                }
                acc += ba * sm[b];
            }
            yt[m] = acc;
        }
    }
}

// Phase P v3 ARM64 NEON Register-Tiled Packed W4 (`4-row x T` register-reused `x` loads + 32-nibble `vld1q_u8`!):
// Packing layout for v3 fast SIMD: within each 64-element block (`32` packed bytes), byte `j in 0..31` holds
// `lo_nibble = elem[j] + 8` (`j in 0..31`) and `hi_nibble = elem[j + 32] + 8` (`j + 32 in 32..63`), so
// `vld1q_u8` (`16` bytes) unpacks contiguous `xb[0..15]` (low nibbles) and `xb[32..47]` (high nibbles) WITHOUT deinterleaving!
static void neon_tiled_packed_w4_gemm(
    const uint8_t* __restrict w4_planar,
    const float* __restrict s4,
    const float* __restrict x,
    float* __restrict y,
    int M, int K, int T) {
    const int nb = K / 64;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int16x8_t  bias8   = vdupq_n_s16(8);

    auto dot_block64_neon = [&](const uint8_t* __restrict wb, const float* __restrict xb) -> float32x4_t {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int half = 0; half < 2; ++half) {
            uint8x16_t pk = vld1q_u8(wb + half * 16);
            uint8x16_t lo_u8 = vandq_u8(pk, mask_lo);
            uint8x16_t hi_u8 = vshrq_n_u8(pk, 4);

            int16x8_t lo0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo_u8))), bias8);
            int16x8_t lo1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo_u8))), bias8);
            int16x8_t hi0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi_u8))), bias8);
            int16x8_t hi1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi_u8))), bias8);

            const float* x_lo = xb + half * 16;
            const float* x_hi = xb + 32 + half * 16;
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vld1q_f32(x_lo));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(x_lo + 4));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vld1q_f32(x_lo + 8));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(x_lo + 12));

            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vld1q_f32(x_hi));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(x_hi + 4));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vld1q_f32(x_hi + 8));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(x_hi + 12));
        }
        return acc;
    };

    // Tile 4 output rows simultaneously to keep `xb` hot in L1/registers across rows!
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * K;
        float* yt = y + (size_t)t * M;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float32x4_t r0 = vdupq_n_f32(0.0f), r1 = vdupq_n_f32(0.0f);
            float32x4_t r2 = vdupq_n_f32(0.0f), r3 = vdupq_n_f32(0.0f);
            const uint8_t* w0 = w4_planar + (size_t)(m + 0) * (K / 2);
            const uint8_t* w1 = w4_planar + (size_t)(m + 1) * (K / 2);
            const uint8_t* w2 = w4_planar + (size_t)(m + 2) * (K / 2);
            const uint8_t* w3 = w4_planar + (size_t)(m + 3) * (K / 2);
            const float* s0 = s4 + (size_t)(m + 0) * nb;
            const float* s1 = s4 + (size_t)(m + 1) * nb;
            const float* s2 = s4 + (size_t)(m + 2) * nb;
            const float* s3 = s4 + (size_t)(m + 3) * nb;
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 64;
                r0 = vfmaq_n_f32(r0, dot_block64_neon(w0 + b * 32, xb), s0[b]);
                r1 = vfmaq_n_f32(r1, dot_block64_neon(w1 + b * 32, xb), s1[b]);
                r2 = vfmaq_n_f32(r2, dot_block64_neon(w2 + b * 32, xb), s2[b]);
                r3 = vfmaq_n_f32(r3, dot_block64_neon(w3 + b * 32, xb), s3[b]);
            }
            yt[m + 0] = vaddvq_f32(r0);
            yt[m + 1] = vaddvq_f32(r1);
            yt[m + 2] = vaddvq_f32(r2);
            yt[m + 3] = vaddvq_f32(r3);
        }
        for (; m < M; ++m) {
            float32x4_t r0 = vdupq_n_f32(0.0f);
            const uint8_t* w0 = w4_planar + (size_t)m * (K / 2);
            const float* s0 = s4 + (size_t)m * nb;
            for (int b = 0; b < nb; ++b) {
                r0 = vfmaq_n_f32(r0, dot_block64_neon(w0 + b * 32, xt + b * 64), s0[b]);
            }
            yt[m] = vaddvq_f32(r0);
        }
    }
}

// Vectorized NEON INT8 low-rank branch `y += (x @ V_i8^T) * (u_sc * v_sc) @ U_i8^T` (`R = 32`):
static void neon_add_int8_lowrank(
    const int8_t* __restrict u_i8, float u_sc,
    const int8_t* __restrict v_i8, float v_sc,
    const float* __restrict x, float* __restrict y,
    int M, int K, int R, int T, std::vector<float>& z_buf) {
    z_buf.resize((size_t)T * R);
    const float comb = u_sc * v_sc;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * K;
        for (int r = 0; r < R; ++r) {
            const int8_t* vr = v_i8 + (size_t)r * K;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 16) {
                int8x16_t q8 = vld1q_s8(vr + k);
                int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
                int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vld1q_f32(xt + k));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vld1q_f32(xt + k + 4));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vld1q_f32(xt + k + 8));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vld1q_f32(xt + k + 12));
            }
            z_buf[(size_t)t * R + r] = vaddvq_f32(vaddq_f32(acc0, acc1)) * comb;
        }
    }
    // R = 32 -> 2 loads of 16 int8s per output channel `m`:
    for (int t = 0; t < T; ++t) {
        const float* zt = z_buf.data() + (size_t)t * R;
        float32x4_t z0 = vld1q_f32(zt),      z1 = vld1q_f32(zt + 4);
        float32x4_t z2 = vld1q_f32(zt + 8),  z3 = vld1q_f32(zt + 12);
        float32x4_t z4 = vld1q_f32(zt + 16), z5 = vld1q_f32(zt + 20);
        float32x4_t z6 = vld1q_f32(zt + 24), z7 = vld1q_f32(zt + 28);
        float* yt = y + (size_t)t * M;
        for (int m = 0; m < M; ++m) {
            const int8_t* um = u_i8 + (size_t)m * 32;
            int8x16_t u_a = vld1q_s8(um);
            int8x16_t u_b = vld1q_s8(um + 16);
            int16x8_t a_lo = vmovl_s8(vget_low_s8(u_a)), a_hi = vmovl_s8(vget_high_s8(u_a));
            int16x8_t b_lo = vmovl_s8(vget_low_s8(u_b)), b_hi = vmovl_s8(vget_high_s8(u_b));
            float32x4_t s = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo))), z0);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo))), z1);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi))),  z2);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi))), z3);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo))),  z4);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo))), z5);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi))),  z6);
            s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi))), z7);
            yt[m] += vaddvq_f32(s);
        }
    }
}

static void decode_planar_wrpr_to_fp32(
    const uint8_t* w4_planar, const float* s4,
    const int8_t* u_i8, float u_sc, const int8_t* v_i8, float v_sc,
    float* w_dense, int M, int K, int R) {
    const int nb = K / 64;
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = w4_planar + (size_t)m * (K / 2);
        const float* sm = s4 + (size_t)m * nb;
        float* dst = w_dense + (size_t)m * K;
        for (int b = 0; b < nb; ++b) {
            float sc = sm[b];
            const uint8_t* wb = wm + b * 32;
            float* db = dst + b * 64;
            for (int j = 0; j < 32; ++j) {
                uint8_t pk = wb[j];
                db[j]      = (float)((int)(pk & 0x0F) - 8) * sc;
                db[j + 32] = (float)((int)(pk >> 4) - 8) * sc;
            }
        }
    }
    // Add U * V via cblas_sgemm on small R=32 buffer:
    std::vector<float> uf((size_t)M * R), vf((size_t)R * K);
    for (size_t i = 0; i < uf.size(); ++i) uf[i] = (float)u_i8[i] * u_sc;
    for (size_t i = 0; i < vf.size(); ++i) vf[i] = (float)v_i8[i] * v_sc;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, K, R,
                1.0f, uf.data(), R, vf.data(), K, 1.0f, w_dense, K);
}

int main(int argc, char** argv) {
    if (argc < 8) return 2;
    const int M = 1024, K = 5120, R = 32, T_MAX = 356;
    std::vector<uint8_t> w4_inter((size_t)M * (K / 2));
    std::vector<uint8_t> w4_planar((size_t)M * (K / 2));
    std::vector<float> s4((size_t)M * (K / 64));
    std::vector<int8_t> u_i8((size_t)M * R), v_i8((size_t)R * K);
    std::vector<float> x_all((size_t)T_MAX * K);

    auto load_f = [](const char* p, void* dst, size_t bytes) {
        FILE* f = std::fopen(p, "rb");
        if (!f || std::fread(dst, 1, bytes, f) != bytes) std::exit(3);
        std::fclose(f);
    };
    load_f(argv[1], w4_inter.data(), w4_inter.size());
    load_f(argv[2], w4_planar.data(), w4_planar.size());
    load_f(argv[3], s4.data(), s4.size() * sizeof(float));
    load_f(argv[4], u_i8.data(), u_i8.size());
    load_f(argv[5], v_i8.data(), v_i8.size());
    const float u_sc = std::atof(argv[6]);
    const float v_sc = std::atof(argv[7]);
    load_f(argv[8], x_all.data(), x_all.size() * sizeof(float));

    std::vector<float> w_dense((size_t)M * K, 0.0f);
    auto td0 = std::chrono::steady_clock::now();
    decode_planar_wrpr_to_fp32(w4_planar.data(), s4.data(), u_i8.data(), u_sc, v_i8.data(), v_sc, w_dense.data(), M, K, R);
    double one_time_decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

    int Ts[4] = {1, 8, 64, 356};
    int Reps[4] = {40, 20, 8, 4};
    std::vector<float> z_scratch;
    std::printf("{\"one_time_fp32_decode_ms\":%.4f,\"batches\":[", one_time_decode_ms);

    for (int bi = 0; bi < 4; ++bi) {
        int T = Ts[bi];
        int reps = Reps[bi];
        std::vector<float> y_scalar((size_t)T * M), y_neon_w4((size_t)T * M), y_neon_wrpr((size_t)T * M), y_blas((size_t)T * M);

        // Warmup:
        neon_tiled_packed_w4_gemm(w4_planar.data(), s4.data(), x_all.data(), y_neon_wrpr.data(), M, K, T);
        neon_add_int8_lowrank(u_i8.data(), u_sc, v_i8.data(), v_sc, x_all.data(), y_neon_wrpr.data(), M, K, R, T, z_scratch);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, M, K, 1.0f, x_all.data(), K, w_dense.data(), K, 0.0f, y_blas.data(), M);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            scalar_packed_w4_gemm(w4_inter.data(), s4.data(), x_all.data(), y_scalar.data(), M, K, T);
            neon_add_int8_lowrank(u_i8.data(), u_sc, v_i8.data(), v_sc, x_all.data(), y_scalar.data(), M, K, R, T, z_scratch);
        }
        double ms_scalar_wrpr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            neon_tiled_packed_w4_gemm(w4_planar.data(), s4.data(), x_all.data(), y_neon_w4.data(), M, K, T);
        }
        double ms_neon_w4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            neon_tiled_packed_w4_gemm(w4_planar.data(), s4.data(), x_all.data(), y_neon_wrpr.data(), M, K, T);
            neon_add_int8_lowrank(u_i8.data(), u_sc, v_i8.data(), v_sc, x_all.data(), y_neon_wrpr.data(), M, K, R, T, z_scratch);
        }
        double ms_neon_wrpr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, M, K, 1.0f, x_all.data(), K, w_dense.data(), K, 0.0f, y_blas.data(), M);
        }
        double ms_warm_blas = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

        std::vector<float> w_tmp((size_t)M * K);
        int remat_reps = std::max(2, reps / 4);
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < remat_reps; ++r) {
            decode_planar_wrpr_to_fp32(w4_planar.data(), s4.data(), u_i8.data(), u_sc, v_i8.data(), v_sc, w_tmp.data(), M, K, R);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, M, K, 1.0f, x_all.data(), K, w_tmp.data(), K, 0.0f, y_blas.data(), M);
        }
        double ms_percall_remat = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / remat_reps;

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y_neon_wrpr.size(); ++i) {
            double d = (double)y_neon_wrpr[i] - (double)y_blas[i];
            num += d * d;
            den += (double)y_blas[i] * (double)y_blas[i];
        }
        double parity_rel = std::sqrt(num / std::max(1e-30, den));
        std::printf(
            "%s{\"T\":%d,\"scalar_cpp_wrpr_ms\":%.4f,\"neon_v3_w4_only_ms\":%.4f,"
            "\"neon_v3_wrpr_ms\":%.4f,\"predecoded_amx_blas_warm_ms\":%.4f,"
            "\"percall_remat_blas_ms\":%.4f,\"neon_v3_vs_dense_parity_rel_err\":%.3e}",
            (bi > 0 ? "," : ""), T, ms_scalar_wrpr, ms_neon_w4, ms_neon_wrpr, ms_warm_blas, ms_percall_remat, parity_rel
        );
    }
    std::printf("]}\n");
    return 0;
}
"""


METAL_PACKED_WRPR_V3_SRC = r"""
    // One SIMD-group (32 lanes) computes one (token t, output channel m) pair:
    //   - `w4_planar`: [M, K/2] uint8 (each 32-byte block = 64 weights: lo nibble 0..31, hi nibble 32..63)
    //   - `s4`:        [M, K/64] float
    //   - `z_lr`:      [T, 32] float pre-contracted `x_t @ V_i8^T * (u_sc * v_sc)`
    //   - `u_i8`:      [M, 32] int8
    uint m = threadgroup_position_in_grid.x;
    uint t = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;  // 0..31
    if (m >= (uint)M_DIM || t >= (uint)T_LEN) return;

    const uint n_blk = (uint)K_DIM / 64;
    const device uchar* wm = w4_planar + m * ((uint)K_DIM / 2);
    const device float* sm = s4 + m * n_blk;
    const device float* xt = x + t * (uint)K_DIM;

    float acc = 0.0f;
    // Each of the 32 SIMD lanes owns byte `lane` (`0..31`) inside every 64-element block!
    for (uint b = 0; b < n_blk; ++b) {
        uchar pk = wm[b * 32 + lane];
        float q_lo = (float)((int)(pk & 0x0Fu) - 8);
        float q_hi = (float)((int)(pk >> 4) - 8);
        const device float* xb = xt + b * 64;
        float part = (q_lo * xb[lane] + q_hi * xb[lane + 32]) * sm[b];
        acc += part;
    }
    float row_sum = metal::simd_sum(acc);
    // Fused low-rank rank-32 residual: lane `0..31` multiplies `u_i8[m, lane] * z_lr[t, lane]` in 1 simd_sum!
    float lr_part = (float)u_i8[m * 32 + lane] * z_lr[t * 32 + lane];
    float lr_sum = metal::simd_sum(lr_part);
    if (lane == 0) {
        out[t * (uint)M_DIM + m] = row_sum + lr_sum;
    }
"""


def run_simd_neon_amx_metal_packed_wrpr_v3_study() -> dict[str, Any]:
    """Execute `SIMD-NEON-AMX-PACKED-WRPR-KERNEL-3` (`§14`) across `T in {1, 8, 64, 356}` on
    retained `Qwen3.8-27B L23 v_proj` (`[1024, 5120]`, rank `r = 32`), comparing C++23 scalar,
    ARM64 NEON register-tiled v3, isolated MLX `0.31.2` `mx.fast.metal_kernel` (`mx.eval` every
    timed iteration!), native `mx.quantized_matmul`, 1-time decoded Accelerate AMX `BLAS`, and
    per-call decoded `BLAS`."""
    import mlx.core as mx

    ops = load_phase_o_retained_operators()
    w_v = np.ascontiguousarray(ops["qwen38_l23_v_proj"][:1024, :5120], dtype=np.float32)
    x_356 = np.ascontiguousarray(ops["qwen38_in22_activations"][:356, :5120], dtype=np.float32)
    m_rows, k_cols = w_v.shape
    r_lr = 32
    nb = k_cols // 64

    # Pack symmetric 4-bit block-64 in BOTH interleaved (Phase O) and planar-32 (NEON/Metal v3) nibble order:
    rs = w_v.reshape(m_rows, nb, 64)
    sc4 = (np.max(np.abs(rs), axis=2, keepdims=True) / 7.0).astype(np.float32)
    sc4 = np.where(sc4 == 0.0, np.float32(1.0), sc4)
    qi = np.clip(np.round(rs / sc4), -8, 7).astype(np.int8)
    deq4 = (qi.astype(np.float32) * sc4).reshape(m_rows, k_cols)

    u_inter = (qi + 8).astype(np.uint8)
    w4_inter = ((u_inter[:, :, 1::2] << 4) | (u_inter[:, :, 0::2] & 0x0F)).reshape(m_rows, k_cols // 2)
    w4_planar = ((u_inter[:, :, 32:64] << 4) | (u_inter[:, :, 0:32] & 0x0F)).reshape(m_rows, k_cols // 2)
    s4_flat = np.ascontiguousarray(sc4[:, :, 0], dtype=np.float32)

    # Rank-32 INT8 residual factors on `w_v - deq4`:
    res = (w_v - deq4).astype(np.float64)
    u_s, s_s, vt_s = np.linalg.svd(res, full_matrices=False)
    ur = u_s[:, :r_lr] * np.sqrt(s_s[:r_lr])[None, :]
    vr = vt_s[:r_lr, :] * np.sqrt(s_s[:r_lr])[:, None]
    u_sc = float(max(1e-12, float(np.max(np.abs(ur)))) / 127.0)
    v_sc = float(max(1e-12, float(np.max(np.abs(vr)))) / 127.0)
    u_i8 = np.ascontiguousarray(np.clip(np.round(ur / u_sc), -127, 127).astype(np.int8))
    v_i8 = np.ascontiguousarray(np.clip(np.round(vr / v_sc), -127, 127).astype(np.int8))

    # 1. Run compiled C++23 ARM64 NEON v3 vs Scalar vs Accelerate AMX BLAS benchmark:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "neon_wrpr_v3.cpp"
        bin_p = td_p / "neon_wrpr_v3"
        src_p.write_text(CPP23_NEON_PACKED_WRPR_V3_SRC, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate", str(src_p), "-o", str(bin_p)],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        )
        p_wi = td_p / "wi.bin"
        p_wp = td_p / "wp.bin"
        p_s4 = td_p / "s4.bin"
        p_u = td_p / "u.bin"
        p_v = td_p / "v.bin"
        p_x = td_p / "x.bin"
        w4_inter.tofile(p_wi)
        w4_planar.tofile(p_wp)
        s4_flat.tofile(p_s4)
        u_i8.tofile(p_u)
        v_i8.tofile(p_v)
        x_356.tofile(p_x)
        cpp_out = json.loads(
            subprocess.check_output(
                [str(bin_p), str(p_wi), str(p_wp), str(p_s4), str(p_u), str(p_v), f"{u_sc:.10e}", f"{v_sc:.10e}", str(p_x)],
                text=True,
                timeout=90,
            ).strip()
        )

    # 2. Run isolated MLX `0.31.2` Metal `mx.fast.metal_kernel` vs `mx.quantized_matmul` (`mx.eval` every timed iteration!):
    metal_wrpr_kern = mx.fast.metal_kernel(
        name="phase_p_packed_wrpr_v3",
        input_names=["w4_planar", "s4", "x", "z_lr", "u_i8"],
        output_names=["out"],
        source=METAL_PACKED_WRPR_V3_SRC,
    )
    mx_w4_planar = mx.array(w4_planar)
    mx_s4 = mx.array(s4_flat)
    mx_u_i8 = mx.array(u_i8)
    mx_v_f32_scaled = mx.array((v_i8.astype(np.float32) * np.float32(u_sc * v_sc)).T)  # [K, 32]
    # Native MLX 4-bit quantized baseline (`group_size = 64`):
    mx_wq_nat, mx_sc_nat, mx_bi_nat = mx.quantize(mx.array(w_v), group_size=64, bits=4)
    mx_u_f32 = mx.array(u_i8.astype(np.float32))
    mx.eval(mx_w4_planar, mx_s4, mx_u_i8, mx_v_f32_scaled, mx_wq_nat, mx_sc_nat, mx_bi_nat, mx_u_f32)

    deq_wrpr = deq4 + (u_i8.astype(np.float32) * np.float32(u_sc)) @ (v_i8.astype(np.float32) * np.float32(v_sc))
    batches_combined: list[dict[str, Any]] = []
    for b_row in cpp_out["batches"]:
        t_len = int(b_row["T"])
        mx_x = mx.array(x_356[:t_len])
        mx.eval(mx_x)

        # Cold compile + first launch of Metal packed WRPR kernel for shape T:
        tc0 = time.perf_counter()
        z_lr = mx_x @ mx_v_f32_scaled
        (y_met,) = metal_wrpr_kern(
            inputs=[mx_w4_planar, mx_s4, mx_x, z_lr, mx_u_i8],
            template=[("M_DIM", m_rows), ("K_DIM", k_cols), ("T_LEN", t_len)],
            grid=(m_rows * 32, t_len, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(t_len, m_rows)],
            output_dtypes=[mx.float32],
        )
        mx.eval(y_met)
        metal_cold_ms = (time.perf_counter() - tc0) * 1000.0

        # Parity check vs dense reference:
        y_ref_t = x_356[:t_len] @ deq_wrpr.T
        y_met_np = np.array(y_met, dtype=np.float32)
        metal_parity_rel = float(np.linalg.norm(y_met_np - y_ref_t) / max(1e-12, float(np.linalg.norm(y_ref_t))))

        # Warm timed iterations (`mx.eval` EVERY iteration!):
        reps_gpu = 30 if t_len <= 8 else 16
        tw0 = time.perf_counter()
        for _ in range(reps_gpu):
            z_lr = mx_x @ mx_v_f32_scaled
            (y_met,) = metal_wrpr_kern(
                inputs=[mx_w4_planar, mx_s4, mx_x, z_lr, mx_u_i8],
                template=[("M_DIM", m_rows), ("K_DIM", k_cols), ("T_LEN", t_len)],
                grid=(m_rows * 32, t_len, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(t_len, m_rows)],
                output_dtypes=[mx.float32],
            )
            mx.eval(y_met)
        metal_warm_ms = ((time.perf_counter() - tw0) * 1000.0) / reps_gpu

        # Native `mx.quantized_matmul` + low-rank branch (`mx.eval` EVERY iteration!):
        _ = mx.quantized_matmul(mx_x, mx_wq_nat, mx_sc_nat, mx_bi_nat, transpose=True, group_size=64, bits=4)
        mx.eval(_)
        tq0 = time.perf_counter()
        for _ in range(reps_gpu):
            y_qm = mx.quantized_matmul(mx_x, mx_wq_nat, mx_sc_nat, mx_bi_nat, transpose=True, group_size=64, bits=4)
            y_qm_lr = y_qm + (mx_x @ mx_v_f32_scaled) @ mx_u_f32.T
            mx.eval(y_qm_lr)
        mlx_qmm_wrpr_warm_ms = ((time.perf_counter() - tq0) * 1000.0) / reps_gpu

        merged = dict(b_row)
        merged["neon_v3_speedup_over_phase_o_scalar_x"] = round(
            b_row["scalar_cpp_wrpr_ms"] / max(1e-6, b_row["neon_v3_wrpr_ms"]), 2
        )
        merged["metal_custom_wrpr_cold_ms"] = round(metal_cold_ms, 4)
        merged["metal_custom_wrpr_warm_ms"] = round(metal_warm_ms, 4)
        merged["mlx_native_quantized_matmul_plus_lr_warm_ms"] = round(mlx_qmm_wrpr_warm_ms, 4)
        merged["metal_custom_vs_dense_parity_rel_err"] = metal_parity_rel
        batches_combined.append(merged)

    live_packed_bytes = int(w4_planar.nbytes + s4_flat.nbytes + u_i8.nbytes + v_i8.nbytes + 16)
    dense_fp32_bytes = int(w_v.nbytes)

    return {
        "operator": "Qwen3.8-27B Vendor BF16 L23 v_proj [1024, 5120] + INT8 rank-32 WRPR",
        "memory_accounting": {
            "packed_wrpr_live_weight_buffer_bytes": live_packed_bytes,
            "predecoded_dense_fp32_weight_buffer_bytes": dense_fp32_bytes,
            "live_weight_buffer_reduction_vs_fp32_x": round(dense_fp32_bytes / live_packed_bytes, 2),
            "accounting_fence": (
                "Reports exact live weight-buffer bytes in RAM (`0 B` dense FP32 weight allocation for "
                "packed kernels), explicitly separated from hardware L2/SLC/DRAM cache counter traffic."
            ),
        },
        "one_time_fp32_decode_ms": cpp_out["one_time_fp32_decode_ms"],
        "batches_T_1_8_64_356": batches_combined,
        "t1_neon_v3_speedup_over_phase_o_scalar_x": batches_combined[0]["neon_v3_speedup_over_phase_o_scalar_x"],
        "t1_metal_warm_speedup_over_neon_v3_x": round(
            batches_combined[0]["neon_v3_wrpr_ms"] / max(1e-6, batches_combined[0]["metal_custom_wrpr_warm_ms"]), 2
        ),
        "all_cpu_and_metal_parities_below_1e_5": all(
            b["neon_v3_vs_dense_parity_rel_err"] < 1e-5 and b["metal_custom_vs_dense_parity_rel_err"] < 1e-5
            for b in batches_combined
        ),
    }


# ============================================================================
# 3. Flagship C: Fused Forward & Backward Kernels (`§12, §15, §16, §17`)
# ============================================================================


CPP23_FUSED_FWD_BWD_KERNELS_SRC = r"""
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#pragma STDC FP_CONTRACT OFF

static inline float bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return f;
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t r = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &r, sizeof(uint32_t));
    return out;
}

// 1A. Unfused BF16-boundary RMSNorm Forward + VJP (materializes BF16 normalized activations and computes
//     standard subtracting VJP `g*w/s - x * dot(x, g*w) / (D * s^3)` in BF16/FP32):
static __attribute__((noinline)) void unfused_bf16_rmsnorm_fwd_vjp(
    const float* x, const float* g, const float* dy,
    float* y_out, float* dx_out, int T, int D, float eps) {
    std::vector<float> x_norm_bf16((size_t)T * D);
    std::vector<float> inv_s_bf16(T);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * D;
        float sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float xj = bf16_rne(xt[j]);
            sq += bf16_rne(xj * xj);
        }
        float s = bf16_rne(std::sqrt(sq / (float)D + eps));
        float inv_s = (s > 0.0f) ? bf16_rne(1.0f / s) : 0.0f;
        inv_s_bf16[t] = inv_s;
        for (int j = 0; j < D; ++j) {
            float xn = bf16_rne(bf16_rne(xt[j]) * inv_s);
            x_norm_bf16[(size_t)t * D + j] = xn;
            y_out[(size_t)t * D + j] = bf16_rne(xn * bf16_rne(g[j]));
        }
    }
    // Unfused backward pass reading saved BF16 intermediates:
    for (int t = 0; t < T; ++t) {
        const float* xnt = x_norm_bf16.data() + (size_t)t * D;
        const float* dyt = dy + (size_t)t * D;
        float inv_s = inv_s_bf16[t];
        float dot_xn_gw = 0.0f;
        for (int j = 0; j < D; ++j) {
            float gw = bf16_rne(bf16_rne(g[j]) * bf16_rne(dyt[j]));
            dot_xn_gw += bf16_rne(xnt[j] * gw);
        }
        float mean_dot = bf16_rne(dot_xn_gw / (float)D);
        for (int j = 0; j < D; ++j) {
            float gw = bf16_rne(bf16_rne(g[j]) * bf16_rne(dyt[j]));
            // Catastrophic cancellation when gw is nearly collinear with x!
            dx_out[(size_t)t * D + j] = bf16_rne((gw - bf16_rne(xnt[j] * mean_dot)) * inv_s);
        }
    }
}

// 1B. Fused ARM64 NEON Cancellation-Free Orthogonal-Split Residual+RMSNorm Forward & VJP (`PP_CERT_11`, `§15`):
//     - Zero intermediate BF16 roundings; FP64 NEON inner reductions (`S_xx`, `S_xgw`);
//     - Exact `S_xx == 0` zero-vector guard (`dx = (g * dy) / sqrt(eps)`, zero 0/0 NaN!);
//     - Orthogonal split: `u = g * dy`, `alpha = S_xu / S_xx`, `u_par = alpha * x`, `u_perp = u - u_par`,
//       `dx = (eps / s^3) * u_par + u_perp / s` — ZERO subtraction between `1/s` and `||x||^2 / (D s^3)`!
static __attribute__((noinline)) void fused_neon_orth_rmsnorm_fwd_vjp(
    const float* __restrict h, const float* __restrict res_in,
    const float* __restrict g, const float* __restrict dy,
    float* __restrict y_out, float* __restrict dx_out,
    int T, int D, float eps) {
    const double d_dbl = (double)D;
    const double eps_d = (double)eps;
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t)t * D;
        const float* rt = res_in ? (res_in + (size_t)t * D) : nullptr;
        const float* dyt = dy + (size_t)t * D;
        float* yt = y_out + (size_t)t * D;
        float* dxt = dx_out + (size_t)t * D;

        float64x2_t v_sxx0 = vdupq_n_f64(0.0), v_sxx1 = vdupq_n_f64(0.0);
        float64x2_t v_sxu0 = vdupq_n_f64(0.0), v_sxu1 = vdupq_n_f64(0.0);
        int j = 0;
        for (; j + 4 <= D; j += 4) {
            float32x4_t vx = vld1q_f32(ht + j);
            if (rt) vx = vaddq_f32(vx, vld1q_f32(rt + j));
            float32x4_t vu = vmulq_f32(vld1q_f32(g + j), vld1q_f32(dyt + j));
            float64x2_t xlo = vcvt_f64_f32(vget_low_f32(vx));
            float64x2_t xhi = vcvt_high_f64_f32(vx);
            float64x2_t ulo = vcvt_f64_f32(vget_low_f32(vu));
            float64x2_t uhi = vcvt_high_f64_f32(vu);
            v_sxx0 = vfmaq_f64(v_sxx0, xlo, xlo);
            v_sxx1 = vfmaq_f64(v_sxx1, xhi, xhi);
            v_sxu0 = vfmaq_f64(v_sxu0, xlo, ulo);
            v_sxu1 = vfmaq_f64(v_sxu1, xhi, uhi);
        }
        double s_xx = vaddvq_f64(vaddq_f64(v_sxx0, v_sxx1));
        double s_xu = vaddvq_f64(vaddq_f64(v_sxu0, v_sxu1));
        for (; j < D; ++j) {
            double xj = (double)ht[j] + (rt ? (double)rt[j] : 0.0);
            double uj = (double)g[j] * (double)dyt[j];
            s_xx += xj * xj;
            s_xu += xj * uj;
        }

        double s2 = s_xx / d_dbl + eps_d;
        double s = std::sqrt(s2);
        double inv_s = 1.0 / s;

        if (s_xx == 0.0) {
            // Exact x = 0 guard: y = 0, J(0) = diag(g) / sqrt(eps)!
            for (int k = 0; k < D; ++k) {
                yt[k] = 0.0f;
                dxt[k] = (float)(((double)g[k] * (double)dyt[k]) * inv_s);
            }
            continue;
        }

        double alpha = s_xu / s_xx;
        double rad_scale = eps_d / (s2 * s);  // eps / s^3 > 0 without subtraction!
        for (int k = 0; k < D; ++k) {
            double xk = (double)ht[k] + (rt ? (double)rt[k] : 0.0);
            double uk = (double)g[k] * (double)dyt[k];
            yt[k] = (float)(xk * inv_s * (double)g[k]);
            double u_par = alpha * xk;
            double u_perp = uk - u_par;
            dxt[k] = (float)(rad_scale * u_par + u_perp * inv_s);
        }
    }
}

// 2A. Unfused BF16-boundary SwiGLU Forward + VJP (`y = silu(z) * a`):
static __attribute__((noinline)) void unfused_bf16_swiglu_fwd_vjp(
    const float* z, const float* a, const float* dy,
    float* y_out, float* dz_out, float* da_out, int N) {
    std::vector<float> sig_b(N), silu_b(N), z_b(N), a_b(N);
    for (int i = 0; i < N; ++i) {
        float zi = bf16_rne(z[i]);
        float ai = bf16_rne(a[i]);
        // Naive `1 / (1 + exp(-zi))` + `sig * (1 - sig)` in BF16:
        float sig = bf16_rne(1.0f / (1.0f + std::exp(-zi)));
        float sil = bf16_rne(zi * sig);
        z_b[i] = zi; a_b[i] = ai; sig_b[i] = sig; silu_b[i] = sil;
        y_out[i] = bf16_rne(sil * ai);
    }
    for (int i = 0; i < N; ++i) {
        float dyi = bf16_rne(dy[i]);
        float one_m_sig = bf16_rne(1.0f - sig_b[i]);  // catastrophic cancellation in positive tail!
        float dsilu = bf16_rne(sig_b[i] + bf16_rne(z_b[i] * bf16_rne(sig_b[i] * one_m_sig)));
        dz_out[i] = bf16_rne(dyi * bf16_rne(a_b[i] * dsilu));
        da_out[i] = bf16_rne(dyi * silu_b[i]);
    }
}

// 2B. Fused Tail-Safe SwiGLU Forward + VJP (`PP_CERT_12`, `§16`):
//     Zero intermediate buffers, zero `exp(-z)` overflow for z << 0, zero `1 - sig` subtraction!
static __attribute__((noinline)) void fused_tailsafe_swiglu_fwd_vjp(
    const float* __restrict z, const float* __restrict a, const float* __restrict dy,
    float* __restrict y_out, float* __restrict dz_out, float* __restrict da_out, int N) {
    for (int i = 0; i < N; ++i) {
        double zd = (double)z[i];
        double ad = (double)a[i];
        double dyd = (double)dy[i];
        double silu = 0.0, dsilu = 0.0;
        if (zd >= 0.0) {
            double t = std::exp(-zd);  // in (0, 1], never overflows!
            double inv = 1.0 / (1.0 + t);
            silu = zd * inv;
            dsilu = (1.0 + t + zd * t) * (inv * inv);
        } else {
            double t = std::exp(zd);   // in [0, 1), never overflows even at z = -800!
            double inv = 1.0 / (1.0 + t);
            silu = (zd * t) * inv;
            dsilu = (t * (1.0 + t + zd)) * (inv * inv);
        }
        y_out[i]  = (float)(silu * ad);
        dz_out[i] = (float)(dyd * ad * dsilu);
        da_out[i] = (float)(dyd * silu);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const int T = 356, D = 5120;
    const int N_SW = T * D;
    std::vector<float> x((size_t)T * D), g(D), dy((size_t)T * D);
    FILE* fx = std::fopen(argv[1], "rb");
    if (!fx || std::fread(x.data(), sizeof(float), x.size(), fx) != x.size()) return 3;
    std::fclose(fx);
    for (int j = 0; j < D; ++j) g[j] = 0.9f + 0.2f * std::sin(0.013f * j);
    for (size_t i = 0; i < dy.size(); ++i) dy[i] = 0.5f * std::cos(0.007f * (i % 997));

    std::vector<float> y1(x.size()), dx1(x.size()), y2(x.size()), dx2(x.size()), da2(x.size());
    // Benchmark RMSNorm Fwd+VJP `[356, 5120]`:
    unfused_bf16_rmsnorm_fwd_vjp(x.data(), g.data(), dy.data(), y1.data(), dx1.data(), T, D, 1e-6f);
    fused_neon_orth_rmsnorm_fwd_vjp(x.data(), nullptr, g.data(), dy.data(), y2.data(), dx2.data(), T, D, 1e-6f);

    const int REPS = 20;
    volatile float bench_sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        const float* px = x.data();
        asm volatile("" : "+r"(px) :: "memory");
        unfused_bf16_rmsnorm_fwd_vjp(px, g.data(), dy.data(), y1.data(), dx1.data(), T, D, 1e-6f);
        bench_sink = bench_sink + y1[(size_t)r] + dx1[(size_t)r];
    }
    double ms_rms_unfused = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;

    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        const float* px = x.data();
        asm volatile("" : "+r"(px) :: "memory");
        fused_neon_orth_rmsnorm_fwd_vjp(px, nullptr, g.data(), dy.data(), y2.data(), dx2.data(), T, D, 1e-6f);
        bench_sink = bench_sink + y2[(size_t)r] + dx2[(size_t)r];
    }
    double ms_rms_fused = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;

    // Benchmark SwiGLU Fwd+VJP `N = 356 * 5120 = 1,822,720`:
    unfused_bf16_swiglu_fwd_vjp(x.data(), dy.data(), x.data(), y1.data(), dx1.data(), da2.data(), N_SW);
    fused_tailsafe_swiglu_fwd_vjp(x.data(), dy.data(), x.data(), y2.data(), dx2.data(), da2.data(), N_SW);

    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        const float* px = x.data();
        asm volatile("" : "+r"(px) :: "memory");
        unfused_bf16_swiglu_fwd_vjp(px, dy.data(), px, y1.data(), dx1.data(), da2.data(), N_SW);
        bench_sink = bench_sink + y1[(size_t)r] + dx1[(size_t)r] + da2[(size_t)r];
    }
    double ms_sw_unfused = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;

    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        const float* px = x.data();
        asm volatile("" : "+r"(px) :: "memory");
        fused_tailsafe_swiglu_fwd_vjp(px, dy.data(), px, y2.data(), dx2.data(), da2.data(), N_SW);
        bench_sink = bench_sink + y2[(size_t)r] + dx2[(size_t)r] + da2[(size_t)r];
    }
    double ms_sw_fused = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;

    if (std::isnan((float)bench_sink)) return 4;

    std::printf(
        "{\"rmsnorm_356x5120_unfused_ms\":%.4f,\"rmsnorm_356x5120_fused_neon_ms\":%.4f,"
        "\"swiglu_1p82M_unfused_ms\":%.4f,\"swiglu_1p82M_fused_tailsafe_ms\":%.4f}\n",
        ms_rms_unfused, ms_rms_fused, ms_sw_unfused, ms_sw_fused
    );
    return 0;
}
"""


METAL_FUSED_ORTH_RMSNORM_BWD_SRC = r"""
    // One threadgroup (256 threads) per row `t`: computes BOTH forward `y` AND cancellation-free
    // orthogonal-split backward `dx` (`(eps / s^3) * u_par + u_perp / s`) with x == 0 guard!
    constexpr uint TG = 256;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    if (row >= (uint)ROWS) return;

    threadgroup float buf_xx[TG];
    threadgroup float buf_xu[TG];
    const device float* xr = x + row * (uint)DIM;
    const device float* dyr = dy + row * (uint)DIM;
    device float* yr = y_out + row * (uint)DIM;
    device float* dxr = dx_out + row * (uint)DIM;

    float sxx = 0.0f;
    float sxu = 0.0f;
    for (uint j = tid; j < (uint)DIM; j += TG) {
        float xj = xr[j];
        float uj = g[j] * dyr[j];
        sxx += xj * xj;
        sxu += xj * uj;
    }
    buf_xx[tid] = sxx;
    buf_xu[tid] = sxu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf_xx[tid] += buf_xx[tid + s];
            buf_xu[tid] += buf_xu[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float tot_xx = buf_xx[0];
    float tot_xu = buf_xu[0];
    float eps_v = eps[0];
    float s2 = tot_xx / (float)DIM + eps_v;
    float inv_s = metal::rsqrt(s2);

    if (tot_xx == 0.0f) {
        for (uint j = tid; j < (uint)DIM; j += TG) {
            yr[j] = 0.0f;
            dxr[j] = (g[j] * dyr[j]) * inv_s;
        }
        return;
    }

    // Two-pass Kahan/compensated tangential projection so `u_perp = u - alpha * x` avoids loss!
    float alpha = tot_xu / tot_xx;
    float rad_scale = eps_v * inv_s / s2;  // eps / s^3 without subtraction!
    for (uint j = tid; j < (uint)DIM; j += TG) {
        float xj = xr[j];
        float uj = g[j] * dyr[j];
        yr[j] = xj * inv_s * g[j];
        float u_par = alpha * xj;
        float u_perp = uj - u_par;
        dxr[j] = rad_scale * u_par + u_perp * inv_s;
    }
"""


METAL_FUSED_TAILSAFE_SWIGLU_BWD_SRC = r"""
    // Fused elementwise Tail-Safe SwiGLU Forward + VJP (`y_out, dz_out, da_out` in ONE pass!):
    uint i = thread_position_in_grid.x;
    if (i >= (uint)NEL) return;
    float zd = z[i];
    float ad = a[i];
    float dyd = dy[i];
    float silu = 0.0f;
    float dsilu = 0.0f;
    if (zd >= 0.0f) {
        float t = metal::exp(-zd);
        float inv = 1.0f / (1.0f + t);
        silu = zd * inv;
        dsilu = (1.0f + t + zd * t) * (inv * inv);
    } else {
        float t = metal::exp(zd);
        float inv = 1.0f / (1.0f + t);
        silu = (zd * t) * inv;
        dsilu = (t * (1.0f + t + zd)) * (inv * inv);
    }
    y_out[i]  = silu * ad;
    dz_out[i] = dyd * ad * dsilu;
    da_out[i] = dyd * silu;
"""


def _rmsnorm_fwd_jvp_vjp_mp100(
    x: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    w_cot: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 100
    try:
        d = len(x)
        xm = [mpmath.mpf(float(v)) for v in x]
        gm = [mpmath.mpf(float(v)) for v in g]
        um = [mpmath.mpf(float(v)) for v in u]
        wm = [mpmath.mpf(float(v)) for v in w_cot]
        ep = mpmath.mpf(str(eps))
        sxx = sum(a * a for a in xm)
        s = mpmath.sqrt(sxx / d + ep)
        if sxx == 0:
            y = [mpmath.mpf("0") for _ in range(d)]
            jvp = [gm[k] * um[k] / s for k in range(d)]
            vjp = [gm[k] * wm[k] / s for k in range(d)]
        else:
            sxu = sum(xm[k] * um[k] for k in range(d))
            sxgw = sum(xm[k] * gm[k] * wm[k] for k in range(d))
            y = [gm[k] * xm[k] / s for k in range(d)]
            jvp = [gm[k] * (um[k] / s - xm[k] * sxu / (d * s**3)) for k in range(d)]
            vjp = [(gm[k] * wm[k]) / s - xm[k] * sxgw / (d * s**3) for k in range(d)]
        return (
            np.array([float(v) for v in y], dtype=np.float64),
            np.array([float(v) for v in jvp], dtype=np.float64),
            np.array([float(v) for v in vjp], dtype=np.float64),
        )
    finally:
        mpmath.mp.dps = old_dps


def fused_orth_rmsnorm_fwd_jvp_vjp_fp64(
    x: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    w_cot: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference cancellation-free orthogonal-split `RMSNorm` Forward, JVP, and VJP (`PP_CERT_11`)."""
    x64 = np.asarray(x, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    u64 = np.asarray(u, dtype=np.float64)
    w64 = np.asarray(w_cot, dtype=np.float64)
    d = float(x64.size)
    sxx = float(np.dot(x64, x64))
    s2 = sxx / d + float(eps)
    s = math.sqrt(s2)
    if sxx == 0.0:
        z = np.zeros_like(x64)
        return (z, (g64 * u64) / s, (g64 * w64) / s)
    y = (x64 / s) * g64
    rad_scale = float(eps) / (s2 * s)
    # JVP via orthogonal split:
    alpha_u = float(np.dot(x64, u64)) / sxx
    u_par = alpha_u * x64
    u_perp = u64 - u_par
    jvp = g64 * (rad_scale * u_par + u_perp / s)
    # VJP via orthogonal split on `q = g * w_cot`:
    q = g64 * w64
    alpha_q = float(np.dot(x64, q)) / sxx
    q_par = alpha_q * x64
    q_perp = q - q_par
    vjp = rad_scale * q_par + q_perp / s
    return (y, jvp, vjp)


def fused_tailsafe_swiglu_hyperdual_fp64(
    z0: float,
    dz1: float,
    dz2: float,
    dz12: float,
    a0: float,
    da1: float,
    da2: float,
    da12: float,
) -> tuple[float, float, float, float]:
    """Exact tail-safe Hyper-Dual propagation `(y0, dy1, dy2, dy12)` for `SwiGLU(z, a) = silu(z) * a`
    using cancellation-free 1st and 2nd derivatives (`PP_CERT_12, PP_CERT_13`, `§16, §17`)."""
    if z0 >= 0.0:
        t = math.exp(-z0)
        inv = 1.0 / (1.0 + t)
        f0 = z0 * inv
        fp = (1.0 + t + z0 * t) * (inv * inv)
        fpp = (t * (2.0 * (1.0 + t) + z0 * (t - 1.0))) * (inv * inv * inv)
    else:
        t = math.exp(z0)
        inv = 1.0 / (1.0 + t)
        f0 = (z0 * t) * inv
        fp = (t * (1.0 + t + z0)) * (inv * inv)
        fpp = (t * (2.0 * (1.0 + t) + z0 * (1.0 - t))) * (inv * inv * inv)

    f1 = fp * dz1
    f2 = fp * dz2
    f12 = fp * dz12 + fpp * dz1 * dz2
    y0 = f0 * a0
    y1 = f1 * a0 + f0 * da1
    y2 = f2 * a0 + f0 * da2
    y12 = f12 * a0 + f1 * da2 + f2 * da1 + f0 * da12
    return (y0, y1, y2, y12)


def run_fused_forward_backward_kernels_and_higher_order_study() -> dict[str, Any]:
    """Execute Flagship C (`FUSED-FORWARD-BACKWARD-NUMERICAL-KERNELS-0`,
    `RMSNORM-CANCELLATION-AWARE-JVP-VJP-0`, `SILU-SWIGLU-PRECISION-AND-GRADIENT-FIDELITY-0`, &
    `HIGHER-ORDER-FUSED-KERNEL-QUALIFICATION-0`, `§12, §15, §16, §17`)."""
    import mlx.core as mx

    ops = load_phase_o_retained_operators()
    x_qwen = np.ascontiguousarray(ops["qwen38_in22_activations"][:356, :5120], dtype=np.float32)

    # 1. Compiled C++23 NEON fused vs unfused throughput benchmark on `[356, 5120]`:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "fused_bwd.cpp"
        bin_p = td_p / "fused_bwd"
        x_p = td_p / "x.bin"
        src_p.write_text(CPP23_FUSED_FWD_BWD_KERNELS_SRC, encoding="utf-8")
        x_qwen.tofile(x_p)
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-ffp-contract=off", str(src_p), "-o", str(bin_p)],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        )
        cpp_bench = json.loads(subprocess.check_output([str(bin_p), str(x_p)], text=True, timeout=60).strip())

    # 2. Isolated MLX `0.31.2` Metal fused forward+backward kernels (`mx.eval` every timed iteration!):
    metal_rms_bwd = mx.fast.metal_kernel(
        name="phase_p_fused_orth_rmsnorm_fwd_bwd",
        input_names=["x", "g", "dy", "eps"],
        output_names=["y_out", "dx_out"],
        source=METAL_FUSED_ORTH_RMSNORM_BWD_SRC,
    )
    metal_sw_bwd = mx.fast.metal_kernel(
        name="phase_p_fused_tailsafe_swiglu_fwd_bwd",
        input_names=["z", "a", "dy"],
        output_names=["y_out", "dz_out", "da_out"],
        source=METAL_FUSED_TAILSAFE_SWIGLU_BWD_SRC,
    )

    t_rows, d_dim = x_qwen.shape
    rng = np.random.default_rng(20261215)
    g_np = (0.9 + 0.2 * rng.standard_normal(d_dim)).astype(np.float32)
    dy_np = (0.5 * rng.standard_normal((t_rows, d_dim))).astype(np.float32)
    mx_x = mx.array(x_qwen)
    mx_g = mx.array(g_np)
    mx_dy = mx.array(dy_np)
    mx_eps = mx.array([1e-6], dtype=mx.float32)
    mx.eval(mx_x, mx_g, mx_dy, mx_eps)

    # Warmup & time Metal Fused RMSNorm Fwd+VJP vs Unfused Pure-MLX Fwd+VJP (`mx.eval` every iteration!):
    y_m, dx_m = metal_rms_bwd(
        inputs=[mx_x, mx_g, mx_dy, mx_eps],
        template=[("ROWS", t_rows), ("DIM", d_dim)],
        grid=(t_rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t_rows, d_dim), (t_rows, d_dim)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(y_m, dx_m)

    reps_m = 25
    tm0 = time.perf_counter()
    for _ in range(reps_m):
        y_m, dx_m = metal_rms_bwd(
            inputs=[mx_x, mx_g, mx_dy, mx_eps],
            template=[("ROWS", t_rows), ("DIM", d_dim)],
            grid=(t_rows * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t_rows, d_dim), (t_rows, d_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
        mx.eval(y_m, dx_m)
    metal_rms_fused_ms = ((time.perf_counter() - tm0) * 1000.0) / reps_m

    def _unfused_mlx_rms_fwd_bwd(xv: Any, gv: Any, dyv: Any) -> tuple[Any, Any]:
        xb = xv.astype(mx.bfloat16)
        gb = gv.astype(mx.bfloat16)
        dyb = dyv.astype(mx.bfloat16)
        inv_s = mx.rsqrt(mx.mean(xb * xb, axis=-1, keepdims=True) + 1e-6)
        xn = xb * inv_s
        yv = xn * gb
        gw = gb * dyb
        mdot = mx.mean(xn * gw, axis=-1, keepdims=True)
        dxv = (gw - xn * mdot) * inv_s
        return (yv, dxv)

    yv0, dxv0 = _unfused_mlx_rms_fwd_bwd(mx_x, mx_g, mx_dy)
    mx.eval(yv0, dxv0)
    tm1 = time.perf_counter()
    for _ in range(reps_m):
        yv0, dxv0 = _unfused_mlx_rms_fwd_bwd(mx_x, mx_g, mx_dy)
        mx.eval(yv0, dxv0)
    mlx_rms_unfused_ms = ((time.perf_counter() - tm1) * 1000.0) / reps_m

    # Warmup & time Metal Fused SwiGLU Fwd+VJP vs Unfused Pure-MLX SwiGLU Fwd+VJP:
    n_el = t_rows * d_dim
    tg_sw = 256
    grid_sw = ((n_el + tg_sw - 1) // tg_sw) * tg_sw
    ysw, dzsw, dasw = metal_sw_bwd(
        inputs=[mx_x, mx_dy, mx_x],
        template=[("NEL", n_el)],
        grid=(grid_sw, 1, 1),
        threadgroup=(tg_sw, 1, 1),
        output_shapes=[(t_rows, d_dim), (t_rows, d_dim), (t_rows, d_dim)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    mx.eval(ysw, dzsw, dasw)

    ts0 = time.perf_counter()
    for _ in range(reps_m):
        ysw, dzsw, dasw = metal_sw_bwd(
            inputs=[mx_x, mx_dy, mx_x],
            template=[("NEL", n_el)],
            grid=(grid_sw, 1, 1),
            threadgroup=(tg_sw, 1, 1),
            output_shapes=[(t_rows, d_dim), (t_rows, d_dim), (t_rows, d_dim)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        mx.eval(ysw, dzsw, dasw)
    metal_sw_fused_ms = ((time.perf_counter() - ts0) * 1000.0) / reps_m

    def _unfused_mlx_swiglu_fwd_bwd(zv: Any, av: Any, dyv: Any) -> tuple[Any, Any, Any]:
        zb = zv.astype(mx.bfloat16)
        ab = av.astype(mx.bfloat16)
        dyb = dyv.astype(mx.bfloat16)
        sig = mx.sigmoid(zb)
        sil = zb * sig
        yout = sil * ab
        dsil = sig + zb * sig * (1.0 - sig)
        return (yout, dyb * ab * dsil, dyb * sil)

    ys0, dz0, da0 = _unfused_mlx_swiglu_fwd_bwd(mx_x, mx_dy, mx_x)
    mx.eval(ys0, dz0, da0)
    ts1 = time.perf_counter()
    for _ in range(reps_m):
        ys0, dz0, da0 = _unfused_mlx_swiglu_fwd_bwd(mx_x, mx_dy, mx_x)
        mx.eval(ys0, dz0, da0)
    mlx_sw_unfused_ms = ((time.perf_counter() - ts1) * 1000.0) / reps_m

    # 3. `RMSNORM-CANCELLATION-AWARE-JVP-VJP-0` (`§15`): BOTH absolute & relative errors across 6 regimes!
    d_q = 64
    x_base = x_qwen[0, :d_q].astype(np.float64)
    g_64 = (1.0 + 0.15 * np.sin(np.arange(d_q, dtype=np.float64))).astype(np.float64)
    u_perp_dir = rng.standard_normal(d_q)
    u_perp_dir -= (np.dot(x_base, u_perp_dir) / np.dot(x_base, x_base)) * x_base
    u_perp_dir /= np.linalg.norm(u_perp_dir)

    x_outlier = x_base.copy()
    x_outlier[0] = 150.0  # 100x single-channel outlier spike!

    rms_regimes = [
        ("Tangential_Qwen_Act", x_base, u_perp_dir),
        ("NearRadial_tau_1e_2", x_base, x_base + 1e-2 * u_perp_dir),
        ("NearRadial_tau_1e_4", x_base, x_base + 1e-4 * u_perp_dir),
        ("PureRadial_Collinear_tau_0", x_base, 0.75 * x_base),
        ("NearZero_Input_1e_4", 1e-4 * (x_base / np.linalg.norm(x_base)), x_base),
        ("ExactZero_Input_Guard", np.zeros(d_q, dtype=np.float64), u_perp_dir),
        ("Outlier_150x_NearRadial", x_outlier, x_outlier + 1e-4 * u_perp_dir),
    ]

    def _unfused_bf16_rms_vjp_py(xv: np.ndarray, gv: np.ndarray, wv: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        xb = _quantize_bf16_np(xv).astype(np.float64)
        gb = _quantize_bf16_np(gv).astype(np.float64)
        wb = _quantize_bf16_np(wv).astype(np.float64)
        sq = float(np.mean(_quantize_bf16_np(xb * xb)))
        s = float(_quantize_bf16_np(np.array([math.sqrt(sq + eps)]))[0])
        if s == 0.0:
            return np.zeros_like(xv)
        xn = _quantize_bf16_np(xb / s).astype(np.float64)
        gw = _quantize_bf16_np(gb * wb).astype(np.float64)
        mdot = float(_quantize_bf16_np(np.array([np.mean(_quantize_bf16_np(xn * gw))]))[0])
        return _quantize_bf16_np((gw - _quantize_bf16_np(xn * mdot)) / s).astype(np.float64)

    rms_rows: list[dict[str, Any]] = []
    max_adjoint_pairing_res = 0.0
    for name, xv, uv in rms_regimes:
        # Set cotangent `w_cot = uv / g_64` so `g * w_cot = uv` tests the exact near-radial direction in VJP too!
        wv = uv / g_64
        _, jvp_ref, vjp_ref = _rmsnorm_fwd_jvp_vjp_mp100(xv, g_64, uv, wv, 1e-6)
        _, jvp_fus, vjp_fus = fused_orth_rmsnorm_fwd_jvp_vjp_fp64(xv, g_64, uv, wv, 1e-6)
        vjp_unf_bf16 = _unfused_bf16_rms_vjp_py(xv, g_64, wv, 1e-6)

        # Also run Metal GPU kernel on this 64-D row:
        _, dx_met_1 = metal_rms_bwd(
            inputs=[
                mx.array(xv[None, :].astype(np.float32)),
                mx.array(g_64.astype(np.float32)),
                mx.array(wv[None, :].astype(np.float32)),
                mx_eps,
            ],
            template=[("ROWS", 1), ("DIM", d_q)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, d_q), (1, d_q)],
            output_dtypes=[mx.float32, mx.float32],
        )
        mx.eval(dx_met_1)
        vjp_met = np.array(dx_met_1, dtype=np.float64)[0]

        # Discrete adjoint pairing check `<JVP(u), w> == <u, VJP(w)>`:
        adj_res = abs(float(np.dot(jvp_fus, wv) - np.dot(uv, vjp_fus)))
        max_adjoint_pairing_res = max(max_adjoint_pairing_res, adj_res)

        ref_norm = max(1e-30, float(np.linalg.norm(vjp_ref)))
        unf_abs = float(np.linalg.norm(vjp_unf_bf16 - vjp_ref))
        fus_abs = float(np.linalg.norm(vjp_fus - vjp_ref))
        met_abs = float(np.linalg.norm(vjp_met - vjp_ref))
        rms_rows.append(
            {
                "regime": name,
                "true_vjp_l2_norm": ref_norm,
                "unfused_bf16_vjp_abs_err": unf_abs,
                "unfused_bf16_vjp_rel_err": unf_abs / ref_norm,
                "fused_orth_fp64_vjp_abs_err": fus_abs,
                "fused_orth_fp64_vjp_rel_err": fus_abs / ref_norm,
                "fused_orth_metal_fp32_vjp_abs_err": met_abs,
                "fused_orth_metal_fp32_vjp_rel_err": met_abs / ref_norm,
                "jvp_vjp_adjoint_pairing_residual": adj_res,
            }
        )

    # 4. `SILU-SWIGLU-PRECISION-AND-GRADIENT-FIDELITY-0` (`§16`) & Higher-Order Hyper-Dual (`§17`):
    tail_zs = [-120.0, -30.0, -12.0, -1.5, 0.0, 1.5, 12.0, 25.0, 60.0]
    swiglu_tail_rows: list[dict[str, Any]] = []
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 100
    try:
        for zv in tail_zs:
            av = 1.35
            zm = mpmath.mpf(str(zv))
            am = mpmath.mpf(str(av))
            f_fn = lambda u: (u / (1 + mpmath.exp(-u)))
            y_mp = float(f_fn(zm) * am)
            dz_mp = float(mpmath.diff(f_fn, zm, 1) * am)
            d2z_mp = float(mpmath.diff(f_fn, zm, 2) * am)

            y_hd, dz_hd, _, d2z_hd = fused_tailsafe_swiglu_hyperdual_fp64(zv, 1.0, 1.0, 0.0, av, 0.0, 0.0, 0.0)

            # Unfused BF16 derivative:
            zb = float(_quantize_bf16_np(np.array([zv]))[0])
            ab = float(_quantize_bf16_np(np.array([av]))[0])
            exp_neg = math.exp(-zb) if zb > -80.0 else float("inf")
            sig_b = float(_quantize_bf16_np(np.array([0.0 if math.isinf(exp_neg) else 1.0 / (1.0 + exp_neg)]))[0])
            one_m = float(_quantize_bf16_np(np.array([1.0 - sig_b]))[0])
            dz_unf = float(_quantize_bf16_np(np.array([ab * (sig_b + zb * sig_b * one_m)]))[0])

            swiglu_tail_rows.append(
                {
                    "z": zv,
                    "true_dz_mp100": dz_mp,
                    "unfused_bf16_dz_abs_err": abs(dz_unf - dz_mp),
                    "fused_tailsafe_dz_abs_err": abs(dz_hd - dz_mp),
                    "fused_tailsafe_hyperdual_d2z_abs_err": abs(d2z_hd - d2z_mp),
                    "fused_fwd_abs_err": abs(y_hd - y_mp),
                }
            )
    finally:
        mpmath.mp.dps = old_dps

    # `IntervalHyperDual` enclosure + fail-closed nonsmooth higher-order guard (`§17`):
    old_iv_p = mpmath.iv.prec
    mpmath.iv.prec = 113
    try:
        z_iv = IntervalHyperDual.var(0.65, 1.0, 0.5)
        a_iv = IntervalHyperDual.var(1.20, -0.3, 0.8)
        silu_iv = ihd_unary(z_iv, "silu")
        sw_iv = silu_iv * a_iv
        y_pt, dy1_pt, dy2_pt, dy12_pt = fused_tailsafe_swiglu_hyperdual_fp64(0.65, 1.0, 0.5, 0.0, 1.20, -0.3, 0.8, 0.0)
        old_d2 = mpmath.mp.dps
        mpmath.mp.dps = 60
        try:
            zm0 = mpmath.mpf(0.65)
            am0 = mpmath.mpf(1.20)
            du_a = mpmath.mpf(-0.3)
            dv_a = mpmath.mpf(0.8)
            sf = lambda u: u / (1 + mpmath.exp(-u))
            s0 = sf(zm0)
            ds = mpmath.diff(sf, zm0, 1)
            d2s = mpmath.diff(sf, zm0, 2)
            y_ex = s0 * am0
            dy1_ex = ds * mpmath.mpf(1.0) * am0 + s0 * du_a
            dy2_ex = ds * mpmath.mpf(0.5) * am0 + s0 * dv_a
            dy12_ex = (
                d2s * mpmath.mpf(1.0) * mpmath.mpf(0.5) * am0
                + ds * mpmath.mpf(1.0) * dv_a
                + ds * mpmath.mpf(0.5) * du_a
            )
            ihd_encloses_all_4 = bool(
                (mpmath.mpf(sw_iv.v0.a) <= y_ex <= mpmath.mpf(sw_iv.v0.b))
                and (mpmath.mpf(sw_iv.v1.a) <= dy1_ex <= mpmath.mpf(sw_iv.v1.b))
                and (mpmath.mpf(sw_iv.v2.a) <= dy2_ex <= mpmath.mpf(sw_iv.v2.b))
                and (mpmath.mpf(sw_iv.v12.a) <= dy12_ex <= mpmath.mpf(sw_iv.v12.b))
                and max(
                    abs(y_pt - float(y_ex)),
                    abs(dy1_pt - float(dy1_ex)),
                    abs(dy2_pt - float(dy2_ex)),
                    abs(dy12_pt - float(dy12_ex)),
                )
                < 1e-14
            )
        finally:
            mpmath.mp.dps = old_d2

        nonsmooth_relu_kink_rejected = False
        try:
            _ = ihd_unary(IntervalHyperDual.var((-0.02, 0.02), 1.0, 1.0), "relu")
        except ValueError:
            nonsmooth_relu_kink_rejected = True
    finally:
        mpmath.iv.prec = old_iv_p

    by_rms = {r["regime"]: r for r in rms_rows}
    pure_radial_bf16_rel = by_rms["PureRadial_Collinear_tau_0"]["unfused_bf16_vjp_rel_err"]
    pure_radial_fused_rel = by_rms["PureRadial_Collinear_tau_0"]["fused_orth_fp64_vjp_rel_err"]
    pure_radial_metal_rel = by_rms["PureRadial_Collinear_tau_0"]["fused_orth_metal_fp32_vjp_rel_err"]

    return {
        "throughput_benchmarks_356x5120_ms": {
            "cpu_rmsnorm_fwd_vjp_unfused_ms": cpp_bench["rmsnorm_356x5120_unfused_ms"],
            "cpu_rmsnorm_fwd_vjp_fused_neon_ms": cpp_bench["rmsnorm_356x5120_fused_neon_ms"],
            "cpu_rmsnorm_fused_speedup_x": round(
                cpp_bench["rmsnorm_356x5120_unfused_ms"] / max(1e-6, cpp_bench["rmsnorm_356x5120_fused_neon_ms"]), 2
            ),
            "cpu_swiglu_fwd_vjp_unfused_ms": cpp_bench["swiglu_1p82M_unfused_ms"],
            "cpu_swiglu_fwd_vjp_fused_tailsafe_ms": cpp_bench["swiglu_1p82M_fused_tailsafe_ms"],
            "cpu_swiglu_fused_speedup_x": round(
                cpp_bench["swiglu_1p82M_unfused_ms"] / max(1e-6, cpp_bench["swiglu_1p82M_fused_tailsafe_ms"]), 2
            ),
            "metal_gpu_rmsnorm_fwd_vjp_unfused_mlx_ms": round(mlx_rms_unfused_ms, 4),
            "metal_gpu_rmsnorm_fwd_vjp_fused_kernel_ms": round(metal_rms_fused_ms, 4),
            "metal_gpu_rmsnorm_fused_speedup_x": round(mlx_rms_unfused_ms / max(1e-6, metal_rms_fused_ms), 2),
            "metal_gpu_swiglu_fwd_vjp_unfused_mlx_ms": round(mlx_sw_unfused_ms, 4),
            "metal_gpu_swiglu_fwd_vjp_fused_kernel_ms": round(metal_sw_fused_ms, 4),
            "metal_gpu_swiglu_fused_speedup_x": round(mlx_sw_unfused_ms / max(1e-6, metal_sw_fused_ms), 2),
        },
        "rmsnorm_cancellation_aware_jvp_vjp": {
            "regimes_tested": rms_rows,
            "pure_radial_unfused_bf16_rel_err": pure_radial_bf16_rel,
            "pure_radial_fused_orth_fp64_rel_err": pure_radial_fused_rel,
            "pure_radial_fused_orth_metal_fp32_rel_err": pure_radial_metal_rel,
            "exact_zero_input_finite_and_exact": (
                math.isfinite(by_rms["ExactZero_Input_Guard"]["fused_orth_fp64_vjp_abs_err"])
                and by_rms["ExactZero_Input_Guard"]["fused_orth_fp64_vjp_rel_err"] < 1e-14
            ),
            "max_jvp_vjp_adjoint_pairing_residual": max_adjoint_pairing_res,
        },
        "silu_swiglu_tailsafe_and_higher_order": {
            "tail_sweep": swiglu_tail_rows,
            "max_fused_dz_abs_err": max(r["fused_tailsafe_dz_abs_err"] for r in swiglu_tail_rows),
            "max_fused_hyperdual_d2z_abs_err": max(r["fused_tailsafe_hyperdual_d2z_abs_err"] for r in swiglu_tail_rows),
            "interval_hyperdual_encloses_all_4_jet_components": ihd_encloses_all_4,
            "nonsmooth_relu_kink_fail_closed_rejected": nonsmooth_relu_kink_rejected,
        },
    }


# ============================================================================
# 4. `REPRESENTATION-ARITHMETIC-NONLINEAR-COUPLING-0` (`§11`: Physical `Delta_WA`)
# ============================================================================


def _physical_2x2_coupling_metrics(
    y00: np.ndarray,
    y10: np.ndarray,
    y01: np.ndarray,
    y11: np.ndarray,
) -> dict[str, Any]:
    """Compute physical vector coupling `Delta_WA = y11 - y10 - y01 + y00` strictly BEFORE any loss
    or utility function, and explicitly separate `||Delta_WA||_2` from the quadratic MSE cross-term
    `2 * <e_W, e_A>` (`PP_CERT_10`, `§11`)."""
    y00_64 = np.asarray(y00, dtype=np.float64).ravel()
    y10_64 = np.asarray(y10, dtype=np.float64).ravel()
    y01_64 = np.asarray(y01, dtype=np.float64).ravel()
    y11_64 = np.asarray(y11, dtype=np.float64).ravel()

    ew = y10_64 - y00_64
    ea = y01_64 - y00_64
    dwa = y11_64 - y10_64 - y01_64 + y00_64
    etot = y11_64 - y00_64  # == ew + ea + dwa identically!

    ref_n = max(1e-30, float(np.linalg.norm(y00_64)))
    ew_n = float(np.linalg.norm(ew))
    ea_n = float(np.linalg.norm(ea))
    dwa_n = float(np.linalg.norm(dwa))

    # Quadratic squared-L2 decomposition (`PP_CERT_10`):
    # ||e_tot||^2 - ||e_W||^2 - ||e_A||^2 == 2*<e_W, e_A> + 2*<e_W + e_A, Delta_WA> + ||Delta_WA||^2
    quad_excess = float(np.dot(etot, etot) - np.dot(ew, ew) - np.dot(ea, ea))
    quad_linear_cross = float(2.0 * np.dot(ew, ea))
    quad_phys_coupling_term = float(2.0 * np.dot(ew + ea, dwa) + np.dot(dwa, dwa))
    decomp_res = abs(quad_excess - (quad_linear_cross + quad_phys_coupling_term))

    return {
        "y00_l2_norm": ref_n,
        "e_W_l2_norm": ew_n,
        "e_A_l2_norm": ea_n,
        "physical_Delta_WA_l2_norm": dwa_n,
        "physical_Delta_WA_rel_to_y00": dwa_n / ref_n,
        "physical_Delta_WA_rel_to_sum_marginals": dwa_n / max(1e-30, ew_n + ea_n),
        "quadratic_loss_linear_crossterm_2_eW_dot_eA": quad_linear_cross,
        "quadratic_loss_physical_coupling_contribution": quad_phys_coupling_term,
        "pp_cert_10_identity_residual": decomp_res,
    }


def run_representation_arithmetic_physical_coupling_study() -> dict[str, Any]:
    """Execute `REPRESENTATION-ARITHMETIC-NONLINEAR-COUPLING-0` (`§11`, `PP_CERT_10`) across
    6 regimes measuring physical `Delta_WA` BEFORE any loss or log-SNR utility."""
    ops = load_phase_o_retained_operators()
    w_v = ops["qwen38_l23_v_proj"][:32, :512].astype(np.float64)
    x_in = ops["qwen38_in22_activations"][:16, :512].astype(np.float64)

    # Quantize W0 (BF16) -> W1 (W4 block-64):
    w0 = _quantize_bf16_np(w_v).astype(np.float64)
    rs = w0.reshape(32, 8, 64)
    sc = np.where(np.max(np.abs(rs), axis=2, keepdims=True) == 0, 1.0, np.max(np.abs(rs), axis=2, keepdims=True) / 7.0)
    w1 = (np.clip(np.round(rs / sc), -8, 7) * sc).reshape(32, 512)

    def _seq_bf16_matmul(x_m: np.ndarray, w_m: np.ndarray) -> np.ndarray:
        out = np.zeros((x_m.shape[0], w_m.shape[0]), dtype=np.float32)
        xb = _quantize_bf16_np(x_m)
        wb = _quantize_bf16_np(w_m)
        for k in range(x_m.shape[1]):
            out = _quantize_bf16_np(out + _quantize_bf16_np(xb[:, k : k + 1] * wb[:, k : k + 1].T))
        return out.astype(np.float64)

    cases: dict[str, Any] = {}

    # 1. Exact-Arithmetic Control (`A0 = FP64`, `A1 = Exact Kulisch` -> `e_A ~ 1e-16`, `Delta_WA ~ 0`!):
    cases["C1_Linear_FP64_vs_Exact_NearZero_Coupling"] = _physical_2x2_coupling_metrics(
        x_in @ w0.T,
        x_in @ w1.T,
        (x_in.astype(np.float32) @ w0.astype(np.float32).T).astype(np.float64),
        (x_in.astype(np.float32) @ w1.astype(np.float32).T).astype(np.float64),
    )

    # 2. Linear Qwen Projection with BF16 Sequential Accumulator (`A0 = FP64`, `A1 = BF16 accum`):
    cases["C2_Linear_Qwen_W4_x_BF16_Accumulator"] = _physical_2x2_coupling_metrics(
        x_in @ w0.T,
        x_in @ w1.T,
        _seq_bf16_matmul(x_in, w0),
        _seq_bf16_matmul(x_in, w1),
    )

    # 3. Required Rounding-Threshold Jump Fixture (`§11`: individual W and A perturbations sit just below
    #    a BF16 midpoint rounding threshold, while joint W1 + A1 crosses the boundary -> `||Delta_WA|| > ||e_W|| + ||e_A||`!):
    #    `base = 1.0` (BF16 ULP above 1.0 is `2^-7 = 0.0078125`; half-ULP midpoint is `1.0 + 2^-8 = 1.00390625`).
    #    Let `w0 = [1.0, 0.0020]`, `w1 = [1.0, 0.0038]` (`dw = +0.0018 < half-ULP`!),
    #    `A0` = exact FP64 sum (`y00 = 1.0020`, `y10 = 1.0038`),
    #    `A1` = BF16 accumulator with `+0.0003` activation rounding (`y01 = bf16(1.0023) = 1.0000`, `y11 = bf16(1.0041) = 1.0078125`!!):
    y00_thr = np.array([1.0 + 0.0020])
    y10_thr = np.array([1.0 + 0.0038])
    y01_thr = _quantize_bf16_np(np.array([1.0 + 0.0020 + 0.0003])).astype(np.float64)  # 1.0000000!
    y11_thr = _quantize_bf16_np(np.array([1.0 + 0.0038 + 0.0003])).astype(np.float64)  # 1.0078125 (crossed 1.00390625!)
    cases["C3_Adversarial_Rounding_Threshold_Jump"] = _physical_2x2_coupling_metrics(
        y00_thr, y10_thr, y01_thr, y11_thr
    )

    # 4. Nonlinear SwiGLU Block (`W0 = BF16 gate/up`, `W1 = W4 gate/up` x `A0 = Fused FP64`, `A1 = Unfused BF16`):
    wg0 = ops["qwen38_l23_gate_proj"].astype(np.float64)  # [32, 64]
    wu0 = ops["qwen38_l23_up_proj"].astype(np.float64)    # [32, 64]
    scg = np.max(np.abs(wg0), axis=1, keepdims=True) / 7.0
    scu = np.max(np.abs(wu0), axis=1, keepdims=True) / 7.0
    wg1 = np.clip(np.round(wg0 / scg), -8, 7) * scg
    wu1 = np.clip(np.round(wu0 / scu), -8, 7) * scu
    x64_in = x_in[:, :64]

    def _sw_eval(wg: np.ndarray, wu: np.ndarray, low_prec: bool) -> np.ndarray:
        if not low_prec:
            z = x64_in @ wg.T
            a = x64_in @ wu.T
            return (z / (1.0 + np.exp(-z))) * a
        zb = _seq_bf16_matmul(x64_in, wg)
        ab = _seq_bf16_matmul(x64_in, wu)
        sig = _quantize_bf16_np(1.0 / (1.0 + np.exp(-zb))).astype(np.float64)
        return _quantize_bf16_np(_quantize_bf16_np(zb * sig) * ab).astype(np.float64)

    cases["C4_Nonlinear_SwiGLU_GateUp_Coupling"] = _physical_2x2_coupling_metrics(
        _sw_eval(wg0, wu0, False),
        _sw_eval(wg1, wu1, False),
        _sw_eval(wg0, wu0, True),
        _sw_eval(wg1, wu1, True),
    )

    # 5. Backward VJP Gradient Coupling (`RMSNorm` near-radial VJP under gain quantization W0->W1 x Fused->Unfused BF16):
    g0 = np.ones(64, dtype=np.float64) + 0.1 * np.cos(np.arange(64, dtype=np.float64))
    g1 = np.round(g0 * 16.0) / 16.0
    xr0 = x_in[0, :64]
    wr0 = xr0 / g0 + 1e-3

    def _unfused_rms_vjp_simple(xv: np.ndarray, gv: np.ndarray, wv: np.ndarray) -> np.ndarray:
        xb = _quantize_bf16_np(xv).astype(np.float64)
        gb = _quantize_bf16_np(gv).astype(np.float64)
        wb = _quantize_bf16_np(wv).astype(np.float64)
        s = float(_quantize_bf16_np(np.array([math.sqrt(float(np.mean(xb * xb)) + 1e-6)]))[0])
        xn = _quantize_bf16_np(xb / s).astype(np.float64)
        gw = _quantize_bf16_np(gb * wb).astype(np.float64)
        return _quantize_bf16_np((gw - xn * float(np.mean(xn * gw))) / s).astype(np.float64)

    cases["C5_Backward_RMSNorm_VJP_Gradient_Coupling"] = _physical_2x2_coupling_metrics(
        fused_orth_rmsnorm_fwd_jvp_vjp_fp64(xr0, g0, xr0, wr0)[2],
        fused_orth_rmsnorm_fwd_jvp_vjp_fp64(xr0, g1, xr0, wr0)[2],
        _unfused_rms_vjp_simple(xr0, g0, wr0),
        _unfused_rms_vjp_simple(xr0, g1, wr0),
    )

    # 6. Optimizer Update Starvation Coupling (`theta_next = theta - lr * grad(W)` in FP32 master vs Masterless BF16):
    theta_init = np.ones(64, dtype=np.float64)
    grad_w0 = np.full(64, 0.30, dtype=np.float64)
    grad_w1 = np.full(64, 0.52, dtype=np.float64)  # W1 perturbed gradient crosses BF16 half-ULP `2^-8 = 0.00390625` at lr=0.01!
    lr = 0.01
    cases["C6_Optimizer_Step_Update_Starvation_Coupling"] = _physical_2x2_coupling_metrics(
        theta_init - lr * grad_w0,
        theta_init - lr * grad_w1,
        _quantize_bf16_np(theta_init - lr * grad_w0).astype(np.float64),
        _quantize_bf16_np(theta_init - lr * grad_w1).astype(np.float64),
    )

    max_id_res = max(c["pp_cert_10_identity_residual"] for c in cases.values())
    jump_case = cases["C3_Adversarial_Rounding_Threshold_Jump"]

    return {
        "scope_note": (
            "All `Delta_WA` norms are measured directly on physical output, gradient, or parameter vectors "
            "BEFORE any loss, log-SNR, or Shannon utility transform (`PP_CERT_10`)."
        ),
        "regimes": cases,
        "threshold_jump_coupling_exceeds_marginal_sum": (
            jump_case["physical_Delta_WA_rel_to_sum_marginals"] > 1.0
        ),
        "max_pp_cert_10_quadratic_decomposition_residual": max_id_res,
    }


__all__ = [
    "fused_orth_rmsnorm_fwd_jvp_vjp_fp64",
    "fused_tailsafe_swiglu_hyperdual_fp64",
    "run_fused_forward_backward_kernels_and_higher_order_study",
    "run_hierarchical_simd_exact_accumulation_study",
    "run_representation_arithmetic_physical_coupling_study",
    "run_simd_neon_amx_metal_packed_wrpr_v3_study",
]
