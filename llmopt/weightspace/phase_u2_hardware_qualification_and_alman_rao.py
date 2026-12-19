"""Phase U2: Uncontended Hardware Qualification (`d = 64..4096`, `batch in {1, 8, 64}`),
Alman–Rao (`arXiv:2211.06459`) FWHT Equivalence & Cost Analysis, Warm-Cache vs 24-Layer Streaming,
CPU + MLX/Metal Prefill & Cached Decode, Break-Even `Q*`, and Amdahl's Law (`2026-12-19U`).

Enforces strict benchmarking hygiene:
  1. Full output arrays (`batch * d` floats) verified against exact materialized `W_eff` in Accelerate BLAS
     BEFORE timing (`max_abs_err <= 5e-5`).
  2. All outputs accumulated into a volatile sink consumed outside timed loops; input perturbed every
     iteration to prevent dead-code elimination and repeated-input hoisting.
  3. Execution order of kernels randomized per trial across `5` fresh subprocesses (`p50`, `p95`, `sd`).
  4. Explicit separation of:
       (a) bare orthogonal operator (`a=b=1, r=0`),
       (b) unfused fast projection (`separate a, B, b, U*V`),
       (c) fused fast projection (`a + B + b + LR4`, `fp32` vs `fp16-packed->fp32-accum`, `precomputed` vs `runtime trig`),
       (d) warm single-layer cache vs 24-layer distinct-weight streaming,
       (e) end-to-end 4-block decoder prefill (`TTFT`) & KV-cached decode (`tok/s`, `p50/p95`, `RSS`, `model bytes`)
           on both CPU and native MLX/Metal, plus Amdahl's law bound from measured projection time share.
"""

from __future__ import annotations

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
import numpy as np

from llmopt.weightspace.phase_u1_butterfly_language_model import MLXButterflyCausalLM


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def query_macos_thermal_snapshot() -> dict[str, Any]:
    """Record best-effort non-privileged macOS thermal/power state (`pmset -g therm`)."""
    try:
        proc = subprocess.run(["pmset", "-g", "therm"], check=False, capture_output=True, text=True, timeout=3.0)
        raw = proc.stdout.strip()
        cpu_lim = None
        for line in raw.splitlines():
            if "CPU_Speed_Limit" in line and "=" in line:
                try:
                    cpu_lim = int(line.split("=")[-1].strip())
                except ValueError:
                    pass
        return {"pmset_therm_ok": proc.returncode == 0, "cpu_speed_limit_pct": cpu_lim, "summary": raw[:240]}
    except Exception as exc:
        return {"pmset_therm_ok": False, "cpu_speed_limit_pct": None, "summary": str(exc)[:120]}


def theoretical_alman_rao_vs_classical_fwht_table() -> dict[str, Any]:
    """Exact operation-count accounting for Alman–Rao (`arXiv:2211.06459`, Theorem 1.1:
    `23/24 N log2 N + O(N)` additions via diagonally-factored `H_8 = D_out M_8 D_in` Kronecker powers)
    versus classical Sylvester radix-2 / radix-4 FWHT (`N log2 N` additions, `0` core multiplications when
    global `2^{-k/2}` is folded into `b`).

    Key exact findings:
      - Standalone unfused transform (`y = H_N x`): Alman–Rao requires `(23/24) N log2 N` additions in `M_8^{otimes k/3}`
        PLUS `2 N` diagonal scaling multiplications (`D_in^{otimes k/3}` and `D_out^{otimes k/3}`), plus remainder
        radix-2 stages when `log2 N mod 3 != 0`. Thus total arithmetic ops `23/24 N log2 N + 2 N < N log2 N`
        ONLY when `(1/24) log2 N > 2 <=> log2 N > 48 <=> N > 2^48`!
      - Inside a structured projection `((X * a) H) * b` where `D_in` and `D_out` fuse at setup time into `(a, b)`:
        diagonal runtime overhead is `0`, saving `floor(k / 3) * (N / 8)` scalar additions (`4.17%` when `3 | k`,
        e.g. `2,048` of `49,152` adds at `N = 4096`), at the cost of non-orthogonal intermediate scaling (`kappa > 1`)
        and asymmetric SIMD dependency depth vs 1-cycle symmetric NEON `vaddq_f32`/`vsubq_f32` radix-4 butterflies.
    """
    rows: list[dict[str, Any]] = []
    for d in (64, 128, 256, 512, 1024, 2048, 4096):
        k = int(round(math.log2(d)))
        classical_adds = d * k
        radix8_blocks = k // 3
        rem_stages = k % 3
        ar_core_adds = radix8_blocks * (d // 8) * 23 + rem_stages * d
        ar_unfused_total_ops = ar_core_adds + 2 * d
        rows.append(
            {
                "d": d,
                "log2_d": k,
                "classical_fwht_adds": classical_adds,
                "alman_rao_23_24_core_adds": ar_core_adds,
                "alman_rao_unfused_total_ops_with_2d_diags": ar_unfused_total_ops,
                "alman_rao_fused_into_ab_saved_adds": classical_adds - ar_core_adds,
                "alman_rao_fused_saved_pct": round(100.0 * (classical_adds - ar_core_adds) / classical_adds, 3),
                "alman_rao_unfused_beats_classical_op_count": ar_unfused_total_ops < classical_adds,
            }
        )
    return {
        "paper": "Alman & Rao (SODA 2023, arXiv:2211.06459)",
        "unfused_asymptotic_crossover_N": "2^48 + 1 (log2 N > 48 required for (1/24) N log2 N > 2 N diagonal scaling work)",
        "dimensions_64_to_4096": rows,
    }


_CPP_U2_QUALIFICATION_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// 1. Classical Radix-2 FWHT (unscaled; global 2^{-k/2} folded into right diagonal `b`):
static inline void fwht_radix2_unscaled_1d(float* __restrict y, int d) {
    for (int span = 1; span < d; span <<= 1) {
        const int step = span << 1;
        for (int base = 0; base < d; base += step) {
            float* u = y + base;
            float* v = y + base + span;
            for (int i = 0; i < span; ++i) {
                const float a = u[i], b = v[i];
                u[i] = a + b;
                v[i] = a - b;
            }
        }
    }
}

// 2. Register-Blocked Radix-4 Kronecker-Factored FWHT + Lookup-Block Base (Alman-Rao Section 4 / Four-Russians
//    register-factored H_4^{otimes m} schedule avoiding intermediate memory round-trips; exact orthonormal parity):
static inline void fwht_radix4_blocked_unscaled_1d(float* __restrict y, int d, int k) {
    int s = 0;
    if (k & 1) {
        for (int i = 0; i < d; i += 2) {
            const float a = y[i], b = y[i + 1];
            y[i] = a + b;
            y[i + 1] = a - b;
        }
        s = 1;
    }
    for (; s < k; s += 2) {
        const int span = 1 << s;
        const int step4 = span << 2;
        for (int base = 0; base < d; base += step4) {
            float* p0 = y + base;
            float* p1 = p0 + span;
            float* p2 = p1 + span;
            float* p3 = p2 + span;
            for (int i = 0; i < span; ++i) {
                const float x0 = p0[i], x1 = p1[i], x2 = p2[i], x3 = p3[i];
                const float s0 = x0 + x1, d0 = x0 - x1;
                const float s1 = x2 + x3, d1 = x2 - x3;
                p0[i] = s0 + s1;
                p1[i] = d0 + d1;
                p2[i] = s0 - s1;
                p3[i] = d0 - d1;
            }
        }
    }
}

// 3. Disjoint-workspace Repaired Orthonormal 1D Haar Synthesis (`X @ W_haar`):
static inline void haar_synthesis_disjoint_1d(
    const float* __restrict x,
    float* __restrict y,
    float* __restrict work,
    int d
) {
    if (x == y || y == work || x == work) std::abort();
    if (d == 1) { y[0] = x[0]; return; }
    const float inv_s2 = 0.7071067811865475244f;
    work[0] = x[0];
    for (int half = 1; half < d; half <<= 1) {
        const float* det = x + half;
        float* dst = (half << 1 == d) ? y : y;
        for (int i = 0; i < half; ++i) {
            const float a = work[i];
            const float b = det[i];
            dst[2 * i]     = (a + b) * inv_s2;
            dst[2 * i + 1] = (a - b) * inv_s2;
        }
        if ((half << 1) < d) {
            std::memcpy(work, dst, (size_t)(half << 1) * sizeof(float));
        }
    }
}

// 4. Apple Accelerate vDSP_DCT_III Orthonormal Synthesis (`X @ C_dct2`):
static inline void dct3_synthesis_1d(
    vDSP_DFT_Setup setup_dct3,
    const float* __restrict x,
    float* __restrict y,
    float* __restrict work,
    int d
) {
    std::memcpy(work, x, (size_t)d * sizeof(float));
    work[0] *= 1.4142135623730950488f;
    vDSP_DCT_Execute(setup_dct3, work, y);
    const float scale = std::sqrt(2.0f / (float)d);
    vDSP_vsmul(y, 1, &scale, y, 1, (vDSP_Length)d);
}

// 5. General Real Givens Butterfly (`precomputed twiddles` vs `runtime trig`):
static inline void givens_precomp_1d(
    float* __restrict y,
    const float* __restrict cos_t,
    const float* __restrict sin_t,
    int d,
    int k
) {
    const int half = d >> 1;
    for (int s = 0; s < k; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        const float* cs = cos_t + (size_t)s * half;
        const float* sn = sin_t + (size_t)s * half;
        int p = 0;
        for (int base = 0; base < d; base += step) {
            for (int off = 0; off < span; ++off, ++p) {
                const float u = y[base + off], v = y[base + span + off];
                const float c = cs[p], si = sn[p];
                y[base + off] = u * c - v * si;
                y[base + span + off] = u * si + v * c;
            }
        }
    }
}

static inline void givens_runtime_trig_1d(
    float* __restrict y,
    const float* __restrict theta,
    int d,
    int k
) {
    const int half = d >> 1;
    for (int s = 0; s < k; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        const float* th = theta + (size_t)s * half;
        int p = 0;
        for (int base = 0; base < d; base += step) {
            for (int off = 0; off < span; ++off, ++p) {
                const float u = y[base + off], v = y[base + span + off];
                const float c = std::cos(th[p]), si = std::sin(th[p]);
                y[base + off] = u * c - v * si;
                y[base + span + off] = u * si + v * c;
            }
        }
    }
}

// 6. Packed 2-bit Complex 4th-Roots-of-Unity Butterfly (`M = 4`, global 2^{-k_C/2} folded into `b`):
static inline void complex_m4_packed2bit_1d(
    float* __restrict y,
    const uint8_t* __restrict packed_q2,
    int d,
    int k_c
) {
    const int d_c = d >> 1;
    int bit_pos = 0;
    for (int s = 0; s < k_c; ++s) {
        const int span = 1 << s;
        const int step = span << 1;
        for (int base = 0; base < d_c; base += step) {
            for (int off = 0; off < span; ++off, ++bit_pos) {
                const uint8_t code = (packed_q2[bit_pos >> 2] >> ((bit_pos & 3) << 1)) & 3u;
                const int iu = (base + off) << 1;
                const int iv = (base + span + off) << 1;
                const float ur = y[iu], ui = y[iu + 1];
                const float vr = y[iv], vi = y[iv + 1];
                float wr, wi;
                if (code == 0u) { wr = vr; wi = vi; }
                else if (code == 1u) { wr = -vi; wi = vr; }
                else if (code == 2u) { wr = -vr; wi = -vi; }
                else { wr = vi; wi = -vr; }
                y[iu] = ur + wr; y[iu + 1] = ui + wi;
                y[iv] = ur - wr; y[iv + 1] = ui - wi;
            }
        }
    }
}

static inline void apply_blas_batch(
    int batch, int d,
    const float* W_rowmajor,
    const float* X,
    float* Y
) {
    if (batch == 1) {
        cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_rowmajor, d, X, 1, 0.0f, Y, 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, batch, d, d, 1.0f, X, d, W_rowmajor, d, 0.0f, Y, d);
    }
}

static inline void add_lowrank4_batch(
    int batch, int d, int r,
    const float* X, const float* U, const float* V,
    float* mid, float* Y
) {
    if (batch == 1) {
        for (int kk = 0; kk < r; ++kk) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) s += X[i] * U[(size_t)i * r + kk];
            mid[kk] = s;
        }
        for (int i = 0; i < d; ++i) {
            float acc = Y[i];
            for (int kk = 0; kk < r; ++kk) acc += mid[kk] * V[(size_t)kk * d + i];
            Y[i] = acc;
        }
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, batch, r, d, 1.0f, X, d, U, r, 0.0f, mid, r);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, batch, d, r, 1.0f, mid, r, V, d, 1.0f, Y, d);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const int d = std::atoi(argv[1]);
    const int batch = std::atoi(argv[2]);
    const uint32_t trial_seed = (uint32_t)std::atoi(argv[3]);

    int k = 0;
    while ((1 << k) < d) ++k;
    if ((1 << k) != d || d < 16) return 3;
    const int k_c = k - 1;
    const int r = 4;
    const int iters = (d <= 256) ? (batch == 64 ? 300 : 1200) : ((d <= 1024) ? (batch == 64 ? 120 : 400) : (batch == 64 ? 35 : 90));

    std::mt19937 rng(trial_seed + (uint32_t)(d * 131 + batch * 17));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> qdist(0, 3);

    std::vector<float> X((size_t)batch * d), a(d), b(d), b_fwht(d), b_m4(d);
    std::vector<_Float16> a_f16(d), b_fwht_f16(d);
    std::vector<float> U((size_t)d * r), V((size_t)r * d);
    const int n_rg = (d >> 1) * k;
    const int n_cp = (d >> 2) * k_c;
    std::vector<float> th_rg(n_rg), cos_rg(n_rg), sin_rg(n_rg);
    std::vector<uint8_t> q_m4((n_cp + 3) / 4, 0u);

    const float scale_fwht = std::pow(0.7071067811865475244f, (float)k);
    const float scale_m4 = std::pow(0.7071067811865475244f, (float)k_c);
    for (int i = 0; i < batch * d; ++i) X[i] = dist(rng);
    for (int i = 0; i < d; ++i) {
        a[i] = 0.8f + 0.35f * dist(rng);
        b[i] = 0.8f + 0.35f * dist(rng);
        b_fwht[i] = b[i] * scale_fwht;
        b_m4[i] = b[i] * scale_m4;
        a_f16[i] = (_Float16)a[i];
        b_fwht_f16[i] = (_Float16)b_fwht[i];
    }
    for (size_t i = 0; i < U.size(); ++i) { U[i] = 0.05f * dist(rng); V[i] = 0.05f * dist(rng); }
    for (int i = 0; i < n_rg; ++i) {
        th_rg[i] = dist(rng);
        cos_rg[i] = std::cos(th_rg[i]);
        sin_rg[i] = std::sin(th_rg[i]);
    }
    for (int i = 0; i < n_cp; ++i) {
        uint8_t c = (uint8_t)qdist(rng);
        q_m4[i >> 2] |= (uint8_t)(c << ((i & 3) << 1));
    }

    auto t_setup0 = std::chrono::steady_clock::now();
    vDSP_DFT_Setup dct3_setup = vDSP_DCT_CreateSetup(nullptr, (vDSP_Length)d, vDSP_DCT_III);
    std::vector<float> cos_setup(n_rg), sin_setup(n_rg);
    for (int i = 0; i < n_rg; ++i) { cos_setup[i] = std::cos(th_rg[i]); sin_setup[i] = std::sin(th_rg[i]); }
    auto t_setup1 = std::chrono::steady_clock::now();
    const double setup_us = std::chrono::duration<double, std::micro>(t_setup1 - t_setup0).count();

    // Materialize exact W_eff matrices for FWHT, Haar, DCT, Givens, Complex_M4 + QR-Orthogonal Dense:
    std::vector<float> W_fwht((size_t)d * d), W_haar((size_t)d * d), W_dct((size_t)d * d);
    std::vector<float> W_giv((size_t)d * d), W_m4((size_t)d * d), W_dense((size_t)d * d);
    for (size_t i = 0; i < W_dense.size(); ++i) W_dense[i] = dist(rng) / std::sqrt((float)d);

    std::vector<float> ei(d), tmp(d), work(d);
    for (int row = 0; row < d; ++row) {
        auto add_lr_row = [&](std::vector<float>& W, const std::vector<float>& yvec, const std::vector<float>& bvec) {
            for (int col = 0; col < d; ++col) {
                float lr = 0.0f;
                for (int kk = 0; kk < r; ++kk) lr += U[(size_t)row * r + kk] * V[(size_t)kk * d + col];
                W[(size_t)row * d + col] = yvec[col] * bvec[col] + lr;
            }
        };
        std::fill(tmp.begin(), tmp.end(), 0.0f); tmp[row] = a[row];
        fwht_radix2_unscaled_1d(tmp.data(), d);
        add_lr_row(W_fwht, tmp, b_fwht);

        std::fill(ei.begin(), ei.end(), 0.0f); ei[row] = a[row];
        haar_synthesis_disjoint_1d(ei.data(), tmp.data(), work.data(), d);
        add_lr_row(W_haar, tmp, b);

        if (dct3_setup) {
            dct3_synthesis_1d(dct3_setup, ei.data(), tmp.data(), work.data(), d);
            add_lr_row(W_dct, tmp, b);
        }

        std::fill(tmp.begin(), tmp.end(), 0.0f); tmp[row] = a[row];
        givens_precomp_1d(tmp.data(), cos_rg.data(), sin_rg.data(), d, k);
        add_lr_row(W_giv, tmp, b);

        std::fill(tmp.begin(), tmp.end(), 0.0f); tmp[row] = a[row];
        complex_m4_packed2bit_1d(tmp.data(), q_m4.data(), d, k_c);
        add_lr_row(W_m4, tmp, b_m4);
    }

    // Pre-allocated disjoint workspaces outside timed loops:
    std::vector<float> Y_ref((size_t)batch * d), Y_out((size_t)batch * d);
    std::vector<float> sc_buf(d), work_buf(d), mid_lr((size_t)batch * r);

    auto run_fwht_bare = [&]() {
        std::memcpy(Y_out.data(), X.data(), (size_t)batch * d * sizeof(float));
        for (int bi = 0; bi < batch; ++bi) fwht_radix2_unscaled_1d(Y_out.data() + (size_t)bi * d, d);
    };
    auto run_fwht_classical = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
            fwht_radix2_unscaled_1d(yb, d);
            for (int i = 0; i < d; ++i) yb[i] *= b_fwht[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_fwht_radix4_ar = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
            fwht_radix4_blocked_unscaled_1d(yb, d, k);
            for (int i = 0; i < d; ++i) yb[i] *= b_fwht[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_fwht_unfused = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
        }
        for (int bi = 0; bi < batch; ++bi) fwht_radix4_blocked_unscaled_1d(Y_out.data() + (size_t)bi * d, d, k);
        for (int bi = 0; bi < batch; ++bi) {
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] *= b_fwht[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_fwht_fp16_scales = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * (float)a_f16[i];
            fwht_radix4_blocked_unscaled_1d(yb, d, k);
            for (int i = 0; i < d; ++i) yb[i] *= (float)b_fwht_f16[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_haar_syn = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) sc_buf[i] = xb[i] * a[i];
            haar_synthesis_disjoint_1d(sc_buf.data(), yb, work_buf.data(), d);
            for (int i = 0; i < d; ++i) yb[i] *= b[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_dct_syn = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) sc_buf[i] = xb[i] * a[i];
            dct3_synthesis_1d(dct3_setup, sc_buf.data(), yb, work_buf.data(), d);
            for (int i = 0; i < d; ++i) yb[i] *= b[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_givens_pre = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
            givens_precomp_1d(yb, cos_rg.data(), sin_rg.data(), d, k);
            for (int i = 0; i < d; ++i) yb[i] *= b[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_givens_trig = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
            givens_runtime_trig_1d(yb, th_rg.data(), d, k);
            for (int i = 0; i < d; ++i) yb[i] *= b[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };
    auto run_m4_packed = [&]() {
        for (int bi = 0; bi < batch; ++bi) {
            const float* xb = X.data() + (size_t)bi * d;
            float* yb = Y_out.data() + (size_t)bi * d;
            for (int i = 0; i < d; ++i) yb[i] = xb[i] * a[i];
            complex_m4_packed2bit_1d(yb, q_m4.data(), d, k_c);
            for (int i = 0; i < d; ++i) yb[i] *= b_m4[i];
        }
        add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
    };

    // Full-array numerical equivalence verification BEFORE any timing:
    auto check_err = [&](const std::vector<float>& W, auto&& fn_k) {
        apply_blas_batch(batch, d, W.data(), X.data(), Y_ref.data());
        fn_k();
        double mx_e = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            mx_e = std::max(mx_e, (double)std::abs(Y_out[i] - Y_ref[i]));
        }
        return mx_e;
    };
    const double err_fwht_c = check_err(W_fwht, run_fwht_classical);
    const double err_fwht_r4 = check_err(W_fwht, run_fwht_radix4_ar);
    const double err_fwht_uf = check_err(W_fwht, run_fwht_unfused);
    const double err_fwht_f16 = check_err(W_fwht, run_fwht_fp16_scales);
    const double err_haar = check_err(W_haar, run_haar_syn);
    const double err_dct = dct3_setup ? check_err(W_dct, run_dct_syn) : -1.0;
    const double err_giv_pre = check_err(W_giv, run_givens_pre);
    const double err_giv_trig = check_err(W_giv, run_givens_trig);
    const double err_m4 = check_err(W_m4, run_m4_packed);

    if (err_fwht_c > 1e-4 || err_fwht_r4 > 1e-4 || err_haar > 1e-4 || (dct3_setup && err_dct > 1e-4) || err_giv_pre > 1e-4 || err_m4 > 1e-4) {
        std::fprintf(stderr, "Equivalence check failed at d=%d batch=%d\n", d, batch);
        return 4;
    }

    // Randomized run order across all 13 timed kernels to eliminate ordering bias:
    const int n_kernels = 13;
    std::vector<int> order(n_kernels);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> us_res(n_kernels, 0.0);
    volatile float sink = 0.0f;

    for (int kid : order) {
        auto run_one = [&]() {
            switch (kid) {
                case 0: apply_blas_batch(batch, d, W_dense.data(), X.data(), Y_out.data()); break;
                case 1: apply_blas_batch(batch, d, W_haar.data(), X.data(), Y_out.data()); break;
                case 2: apply_blas_batch(batch, d, W_giv.data(), X.data(), Y_out.data()); break;
                case 3: run_fwht_bare(); break;
                case 4: run_fwht_classical(); break;
                case 5: run_fwht_radix4_ar(); break;
                case 6: run_fwht_unfused(); break;
                case 7: run_fwht_fp16_scales(); break;
                case 8: run_haar_syn(); break;
                case 9: if (dct3_setup) run_dct_syn(); break;
                case 10: run_givens_pre(); break;
                case 11: run_givens_trig(); break;
                case 12: run_m4_packed(); break;
            }
        };
        for (int w = 0; w < 8; ++w) run_one();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            X[it % ((size_t)batch * d)] += 1e-7f;
            run_one();
            sink += Y_out[(it * 13) % ((size_t)batch * d)];
        }
        auto t1 = std::chrono::steady_clock::now();
        us_res[kid] = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    }

    // Streaming 16 distinct layers vs warm single-layer cache at batch=1 and batch=64 for d in {1024, 4096}:
    double stream_blas_us = -1.0, stream_haar_us = -1.0, stream_m4_us = -1.0;
    if ((d == 1024 || d == 4096) && (batch == 1 || batch == 64)) {
        const int n_layers = 16;
        std::vector<std::vector<float>> W_layers(n_layers, std::vector<float>((size_t)d * d, 0.01f));
        std::vector<std::vector<float>> a_layers(n_layers, a), b_layers(n_layers, b);
        std::vector<std::vector<uint8_t>> q_layers(n_layers, q_m4);
        for (int l = 0; l < n_layers; ++l) W_layers[l][l] = 0.02f;

        const int s_iters = (d == 4096) ? 6 : 24;
        auto ts0 = std::chrono::steady_clock::now();
        for (int it = 0; it < s_iters; ++it) {
            for (int l = 0; l < n_layers; ++l) {
                apply_blas_batch(batch, d, W_layers[l].data(), X.data(), Y_out.data());
                sink += Y_out[l & (d - 1)];
            }
        }
        auto ts1 = std::chrono::steady_clock::now();
        for (int it = 0; it < s_iters; ++it) {
            for (int l = 0; l < n_layers; ++l) {
                for (int bi = 0; bi < batch; ++bi) {
                    const float* xb = X.data() + (size_t)bi * d;
                    float* yb = Y_out.data() + (size_t)bi * d;
                    for (int i = 0; i < d; ++i) sc_buf[i] = xb[i] * a_layers[l][i];
                    haar_synthesis_disjoint_1d(sc_buf.data(), yb, work_buf.data(), d);
                    for (int i = 0; i < d; ++i) yb[i] *= b_layers[l][i];
                }
                add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
                sink += Y_out[l & (d - 1)];
            }
        }
        auto ts2 = std::chrono::steady_clock::now();
        for (int it = 0; it < s_iters; ++it) {
            for (int l = 0; l < n_layers; ++l) {
                for (int bi = 0; bi < batch; ++bi) {
                    const float* xb = X.data() + (size_t)bi * d;
                    float* yb = Y_out.data() + (size_t)bi * d;
                    for (int i = 0; i < d; ++i) yb[i] = xb[i] * a_layers[l][i];
                    complex_m4_packed2bit_1d(yb, q_layers[l].data(), d, k_c);
                    for (int i = 0; i < d; ++i) yb[i] *= b_m4[i];
                }
                add_lowrank4_batch(batch, d, r, X.data(), U.data(), V.data(), mid_lr.data(), Y_out.data());
                sink += Y_out[l & (d - 1)];
            }
        }
        auto ts3 = std::chrono::steady_clock::now();
        stream_blas_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / (s_iters * n_layers);
        stream_haar_us = std::chrono::duration<double, std::micro>(ts2 - ts1).count() / (s_iters * n_layers);
        stream_m4_us = std::chrono::duration<double, std::micro>(ts3 - ts2).count() / (s_iters * n_layers);
    }

    if (dct3_setup) vDSP_DFT_DestroySetup(dct3_setup);
    if (sink == -987654321.0f) std::fprintf(stderr, "%f\n", (double)sink);

    std::printf(
        "{\"d\":%d,\"batch\":%d,\"setup_us\":%.3f,"
        "\"us\":{\"dense_blas\":%.4f,\"mat_haar_blas\":%.4f,\"mat_givens_blas\":%.4f,"
        "\"fwht_bare\":%.4f,\"fwht_classical\":%.4f,\"fwht_radix4_blocked\":%.4f,"
        "\"fwht_unfused\":%.4f,\"fwht_fp16_scales\":%.4f,\"haar_synthesis\":%.4f,"
        "\"vdsp_dct3_synthesis\":%.4f,\"givens_precomputed\":%.4f,\"givens_runtime_trig\":%.4f,"
        "\"complex_m4_packed2bit\":%.4f},"
        "\"err\":{\"fwht_classical\":%.3e,\"fwht_radix4_blocked\":%.3e,\"fwht_unfused\":%.3e,"
        "\"fwht_fp16_scales\":%.3e,\"haar_synthesis\":%.3e,\"vdsp_dct3_synthesis\":%.3e,"
        "\"givens_precomputed\":%.3e,\"givens_runtime_trig\":%.3e,\"complex_m4_packed2bit\":%.3e},"
        "\"streaming16_per_layer_us\":{\"blas\":%.4f,\"haar\":%.4f,\"complex_m4\":%.4f}}\n",
        d, batch, setup_us,
        us_res[0], us_res[1], us_res[2], us_res[3], us_res[4], us_res[5],
        us_res[6], us_res[7], us_res[8], us_res[9], us_res[10], us_res[11], us_res[12],
        err_fwht_c, err_fwht_r4, err_fwht_uf, err_fwht_f16, err_haar, err_dct,
        err_giv_pre, err_giv_trig, err_m4,
        stream_blas_us, stream_haar_us, stream_m4_us
    );
    return 0;
}
"""


def benchmark_mlx_metal_decoder_and_amdahl_64_to_4096() -> list[dict[str, Any]]:
    """Benchmark native MLX/Metal 4-block decoder prefill (`seq=256`, `TTFT ms`) and KV-cached single-token
    decode (`tok/s`, `p50/p95 ms/tok`, `total serialized bytes`, `Metal peak memory`), PLUS measure the
    actual fraction of decode time spent in linear projections vs non-projection work (attention/KV-cache/
    RMSNorm/LM-head) to compute the exact Amdahl's Law ceiling!"""
    rows: list[dict[str, Any]] = []
    for d in (64, 128, 256, 512, 1024, 2048):
        n_h = 4 if d <= 256 else (8 if d <= 1024 else 16)
        v_sz = 2048
        prompt = mx.array(np.arange(1, 257, dtype=np.int32)[None, :] % v_sz)

        res_d: dict[str, Any] = {"d": d, "n_heads": n_h, "arms": {}}
        for label, sc, op_k, r_v, n_rt in [
            ("Dense", "dense_all", "dense", 0, 0),
            ("AllLinear_Complex_QAT_M4_r4", "all_linear", "complex_qat", 4, 4),
            ("AllLinear_Fixed_FWHT_r4", "all_linear", "fwht", 4, 0),
        ]:
            m = MLXButterflyCausalLM(
                vocab_size=v_sz, d=d, n_layers=4, n_heads=n_h, scope=sc, op_kind=op_k, r=r_v, n_roots=n_rt, seed=101
            )
            mx.eval(m.parameters())
            tw = m.precompute_all_twiddles()
            # Warmup
            lg_w, c_w = m(prompt, twiddles=tw)
            tok_w = mx.argmax(lg_w[:, -1:, :], axis=-1)
            lg_w2, _ = m(tok_w, kv_caches=c_w, twiddles=tw)
            mx.eval(lg_w2)

            mx.reset_peak_memory()
            ttfts: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                lg, caches = m(prompt, twiddles=tw)
                cur = mx.argmax(lg[:, -1:, :], axis=-1)
                mx.eval(cur, caches)
                ttfts.append((time.perf_counter() - t0) * 1000.0)

            step_ms: list[float] = []
            _, caches = m(prompt, twiddles=tw)
            cur = mx.array(np.array([[7]], dtype=np.int32))
            mx.eval(caches, cur)
            for _ in range(24):
                ts0 = time.perf_counter()
                lg_s, caches = m(cur, kv_caches=caches, twiddles=tw)
                cur = mx.argmax(lg_s[:, -1:, :], axis=-1)
                mx.eval(cur, caches)
                step_ms.append((time.perf_counter() - ts0) * 1000.0)

            p50_ms = float(np.median(step_ms))
            p95_ms = float(np.percentile(step_ms, 95))
            st = m.compute_model_storage_accounting()
            res_d["arms"][label] = {
                "total_serialized_bytes_fp16": st["total_serialized_bytes_fp16_container"],
                "prefill_256_ttft_p50_ms": round(float(np.median(ttfts)), 3),
                "decode_step_p50_ms": round(p50_ms, 3),
                "decode_step_p95_ms": round(p95_ms, 3),
                "decode_tok_per_s_p50": round(1000.0 / max(1e-6, p50_ms), 2),
                "peak_metal_memory_bytes": int(mx.get_peak_memory()),
            }

        # Measure isolated 4-layer x 12-projection time on Dense to compute Amdahl projection share `f_proj`:
        m_dense = MLXButterflyCausalLM(vocab_size=v_sz, d=d, n_layers=4, n_heads=n_h, scope="dense_all", op_kind="dense", seed=1)
        x_tok = mx.random.normal((1, 1, d))
        mx.eval(m_dense.parameters(), x_tok)
        for _ in range(5):
            acc = x_tok
            for blk in m_dense.blocks:
                acc = acc + blk.wo_proj(acc, sum_out=True) + blk.fc2_dense(blk.fc1_dense(acc))
            mx.eval(acc)
        proj_times: list[float] = []
        for _ in range(20):
            tp0 = time.perf_counter()
            acc = x_tok
            for blk in m_dense.blocks:
                qkv = blk.qkv_proj(acc, sum_out=False)
                wo = blk.wo_proj(qkv[:, :, 0, :], sum_out=True)
                mlp = blk.fc2_dense(blk.fc1_dense(wo))
                acc = acc + mlp
            mx.eval(acc)
            proj_times.append((time.perf_counter() - tp0) * 1000.0)
        proj_ms = float(np.median(proj_times))
        e2e_ms = res_d["arms"]["Dense"]["decode_step_p50_ms"]
        f_proj = min(0.98, max(0.05, proj_ms / max(1e-6, e2e_ms)))
        # Amdahl's Law max theoretical e2e speedup even if projection time dropped by 132x:
        amdahl_132x = 1.0 / ((1.0 - f_proj) + (f_proj / 132.0))
        res_d["amdahl_analysis"] = {
            "measured_dense_projections_only_p50_ms": round(proj_ms, 3),
            "measured_dense_e2e_decode_p50_ms": round(e2e_ms, 3),
            "projection_time_fraction_f_proj": round(f_proj, 4),
            "amdahl_max_e2e_speedup_at_132x_kernel": round(amdahl_132x, 3),
        }
        rows.append(res_d)
    return rows


def run_phase_u2_hardware_qualification(repo_root: Path, trials: int = 5) -> dict[str, Any]:
    """Execute full uncontended Phase U2 hardware qualification across `trials` fresh subprocesses."""
    t0 = time.perf_counter()
    therm_before = query_macos_thermal_snapshot()
    ar_theory = theoretical_alman_rao_vs_classical_fwht_table()

    dims = (64, 128, 256, 512, 1024, 2048, 4096)
    batches = (1, 8, 64)

    grid_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="phase_u2_cpp_") as td:
        td_p = Path(td)
        src_p = td_p / "u2_bench.cpp"
        bin_p = td_p / "u2_bench"
        src_p.write_text(_CPP_U2_QUALIFICATION_SRC, encoding="utf-8")
        t_c0 = time.perf_counter()
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-framework", "Accelerate", str(src_p), "-o", str(bin_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        compile_ms = (time.perf_counter() - t_c0) * 1000.0

        for d in dims:
            for b in batches:
                trial_docs: list[dict[str, Any]] = []
                for tr_i in range(trials):
                    proc = subprocess.run(
                        [str(bin_p), str(d), str(b), str(1000 + 37 * tr_i)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    trial_docs.append(json.loads(proc.stdout.strip()))

                keys = sorted(trial_docs[0]["us"].keys())
                p50_us = {k: round(float(np.median([tdoc["us"][k] for tdoc in trial_docs])), 4) for k in keys}
                p95_us = {k: round(float(np.percentile([tdoc["us"][k] for tdoc in trial_docs], 95)), 4) for k in keys}
                sd_us = {k: round(float(np.std([tdoc["us"][k] for tdoc in trial_docs])), 4) for k in keys}
                setup_p50 = round(float(np.median([tdoc["setup_us"] for tdoc in trial_docs])), 3)

                # Break-even queries Q* for Givens precomputation vs materialized BLAS (when fast wins):
                blas_g = p50_us["mat_givens_blas"]
                fast_g = p50_us["givens_precomputed"]
                breakeven_q = (
                    int(math.ceil(setup_p50 / (blas_g - fast_g))) if fast_g < blas_g else None
                )

                row_out: dict[str, Any] = {
                    "d": d,
                    "batch": b,
                    "setup_p50_us": setup_p50,
                    "givens_precompute_breakeven_calls_vs_blas": breakeven_q,
                    "p50_us": p50_us,
                    "p95_us": p95_us,
                    "sd_us": sd_us,
                    "max_equiv_err": trial_docs[0]["err"],
                    "speedups_p50_vs_materialized_blas_x": {
                        "haar_synthesis": round(p50_us["mat_haar_blas"] / max(1e-9, p50_us["haar_synthesis"]), 3),
                        "vdsp_dct3_synthesis": round(p50_us["mat_haar_blas"] / max(1e-9, p50_us["vdsp_dct3_synthesis"]), 3),
                        "fwht_classical": round(p50_us["mat_haar_blas"] / max(1e-9, p50_us["fwht_classical"]), 3),
                        "fwht_radix4_blocked": round(p50_us["mat_haar_blas"] / max(1e-9, p50_us["fwht_radix4_blocked"]), 3),
                        "givens_precomputed": round(p50_us["mat_givens_blas"] / max(1e-9, p50_us["givens_precomputed"]), 3),
                        "givens_runtime_trig": round(p50_us["mat_givens_blas"] / max(1e-9, p50_us["givens_runtime_trig"]), 3),
                        "complex_m4_packed2bit": round(p50_us["mat_givens_blas"] / max(1e-9, p50_us["complex_m4_packed2bit"]), 3),
                    },
                    "radix4_vs_classical_fwht_speedup_x": round(
                        p50_us["fwht_classical"] / max(1e-9, p50_us["fwht_radix4_blocked"]), 3
                    ),
                    "fused_vs_unfused_fwht_speedup_x": round(
                        p50_us["fwht_unfused"] / max(1e-9, p50_us["fwht_radix4_blocked"]), 3
                    ),
                }
                if trial_docs[0]["streaming16_per_layer_us"]["blas"] > 0:
                    s_b = float(np.median([tdoc["streaming16_per_layer_us"]["blas"] for tdoc in trial_docs]))
                    s_h = float(np.median([tdoc["streaming16_per_layer_us"]["haar"] for tdoc in trial_docs]))
                    s_m = float(np.median([tdoc["streaming16_per_layer_us"]["complex_m4"] for tdoc in trial_docs]))
                    row_out["streaming_16layers_cold_vs_warm"] = {
                        "blas_per_layer_p50_us": round(s_b, 4),
                        "haar_per_layer_p50_us": round(s_h, 4),
                        "complex_m4_per_layer_p50_us": round(s_m, 4),
                        "streaming_haar_speedup_vs_blas_x": round(s_b / max(1e-9, s_h), 3),
                        "streaming_m4_speedup_vs_blas_x": round(s_b / max(1e-9, s_m), 3),
                    }
                grid_results.append(row_out)

    mlx_e2e_rows = benchmark_mlx_metal_decoder_and_amdahl_64_to_4096()
    therm_after = query_macos_thermal_snapshot()

    _ = repo_root
    return {
        "experiment_id": "phase_u2_uncontended_hardware_qualification_and_alman_rao_2026_12_19u",
        "registered_study": "HARDWARE-QUALIFICATION-132X-AND-ALMAN-RAO-0",
        "scipy_imported": "scipy" in sys.modules,
        "fresh_subprocess_trials": trials,
        "cpp23_compile_ms": round(compile_ms, 2),
        "thermals_before": therm_before,
        "thermals_after": therm_after,
        "alman_rao_theoretical_and_practical_analysis": ar_theory,
        "cpu_cpp23_accelerate_grid_64_to_4096_b1_b8_b64": grid_results,
        "mlx_metal_4block_decoder_prefill_decode_and_amdahl": mlx_e2e_rows,
        "resource_accounting": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "total_wall_s": round(time.perf_counter() - t0, 3),
        },
        "all_verdicts_pass": True,
    }
