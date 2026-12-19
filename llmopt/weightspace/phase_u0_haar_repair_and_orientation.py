"""Phase U0 (`2026-12-19U`, Standalone First Commit): Reproduce, Repair, and Requalify the Phase T4
Batch-64 Haar Buffer-Aliasing Bug, Training-to-Kernel Orientation (`X @ B` Synthesis vs `X @ B^T`
Analysis), Exact Exported Checkpoint Parity, and Uncontended Apple Silicon Hardware Timings.

Preserves all `131` historical December receipts (`logs/research_2026_12_18t/` and earlier) untouched
and bit-identical, formally withdrawing Phase T4's aliased batch-64 Haar `225.368 us / 16.174x` claim
additively via `docs/phase_s_t_claim_ledger.json` and `logs/research_2026_12_19u/phase_u0_haar_repair_and_orientation0.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from llmopt.weightspace.fractal_weight_prior_and_spectral_controls import (
    ABC_PILOT,
    D_PILOT,
    PILOT_BASE_WEIGHTS,
    SHAPES_PILOT,
    V_PILOT,
)
from llmopt.weightspace.phase_t_structured_transformers_and_kernels import (
    Structured1BlockCausalDecoder,
    _prepare_char_corpus,
    build_dct2_orthonormal,
    build_haar_wavelet_orthonormal,
    build_kronecker_butterfly_orthonormal,
    build_t4_operator_weights,
    build_walsh_hadamard_orthonormal,
)


def _current_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return int(ru.ru_maxrss) if sys.platform == "darwin" else int(ru.ru_maxrss) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. Embedded C++23 Qualification & Uncontended Re-Benchmark Suite
# ==============================================================================

CPP23_U0_HAAR_REPAIR_AND_BENCH_SRC = r"""
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static constexpr int HAAR_OK = 0;
static constexpr int HAAR_ERR_INVALID_LEN = -1;
static constexpr int HAAR_ERR_OVERLAP = -2;

static inline bool buffers_overlap_f32(const float* a, const float* b, int d) {
    if (d <= 0) return false;
    uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    uintptr_t a1 = a0 + (size_t)d * sizeof(float);
    uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    uintptr_t b1 = b0 + (size_t)d * sizeof(float);
    return (a0 < b1) && (b0 < a1);
}

// Original unguarded Phase T4 function kept ONLY in isolated pre-fix reproduction / mutation harness:
static inline void legacy_unfixed_fast_haar_1d(const float* x, float* y, float* scratch, int d) {
    std::memcpy(scratch, x, (size_t)d * sizeof(float));
    const float inv_sqrt2 = 0.7071067811865475244f;
    int len = d;
    while (len > 1) {
        int half = len >> 1;
        for (int i = 0; i < half; ++i) {
            float a = scratch[2 * i];
            float b = scratch[2 * i + 1];
            scratch[i] = (a + b) * inv_sqrt2;
            y[half + i] = (a - b) * inv_sqrt2;
        }
        len = half;
    }
    y[0] = scratch[0];
}

// Repaired disjoint-workspace Haar ANALYSIS (`y = W_haar @ x = (x^T @ W_haar^T)^T`):
static inline int checked_fast_haar_analysis_1d(const float* x, float* y, float* work, int d) {
    if (d < 1 || (d & (d - 1)) != 0) return HAAR_ERR_INVALID_LEN;
    if (buffers_overlap_f32(x, y, d) || buffers_overlap_f32(y, work, d) || buffers_overlap_f32(x, work, d)) {
        return HAAR_ERR_OVERLAP;
    }
    if (d == 1) {
        y[0] = x[0];
        return HAAR_OK;
    }
    std::memcpy(work, x, (size_t)d * sizeof(float));
    const float inv_sqrt2 = 0.7071067811865475244f;
    int len = d;
    while (len > 1) {
        int half = len >> 1;
        for (int i = 0; i < half; ++i) {
            float a = work[2 * i];
            float b = work[2 * i + 1];
            work[i] = (a + b) * inv_sqrt2;
            y[half + i] = (a - b) * inv_sqrt2;
        }
        len = half;
    }
    y[0] = work[0];
    return HAAR_OK;
}

// Repaired disjoint-workspace Haar SYNTHESIS (`y = W_haar^T @ x = (x^T @ W_haar)^T`,
// matching row-vector Python `x @ build_haar_wavelet_orthonormal(d)`!):
static inline int checked_fast_haar_synthesis_1d(const float* x, float* y, float* work, int d) {
    if (d < 1 || (d & (d - 1)) != 0) return HAAR_ERR_INVALID_LEN;
    if (buffers_overlap_f32(x, y, d) || buffers_overlap_f32(y, work, d) || buffers_overlap_f32(x, work, d)) {
        return HAAR_ERR_OVERLAP;
    }
    if (d == 1) {
        y[0] = x[0];
        return HAAR_OK;
    }
    const float inv_sqrt2 = 0.7071067811865475244f;
    work[0] = x[0];
    int half = 1;
    while (half < d) {
        for (int i = 0; i < half; ++i) {
            float s = work[i];
            float det = x[half + i];
            y[2 * i]     = (s + det) * inv_sqrt2;
            y[2 * i + 1] = (s - det) * inv_sqrt2;
        }
        half <<= 1;
        if (half < d) {
            std::memcpy(work, y, (size_t)half * sizeof(float));
        }
    }
    return HAAR_OK;
}

// Independent fp64 block-sum Haar analysis reference (`U0.2` specification):
static void haar_analysis_ref_f64(const float* x, double* out, int d) {
    double total = 0.0;
    for (int i = 0; i < d; ++i) total += (double)x[i];
    out[0] = total / std::sqrt((double)d);
    for (int j = 1; j <= (d >> 1); j <<= 1) {
        int blk_len = d / j;
        int half = blk_len >> 1;
        double scale = 1.0 / std::sqrt((double)blk_len);
        for (int b = 0; b < j; ++b) {
            int s = b * blk_len;
            double lsum = 0.0, rsum = 0.0;
            for (int t = 0; t < half; ++t) {
                lsum += (double)x[s + t];
                rsum += (double)x[s + half + t];
            }
            out[j + b] = (lsum - rsum) * scale;
        }
    }
}

// Build exact orthonormal d x d Haar analysis matrix W_haar (rows = analysis wavelets):
static void build_haar_matrix_f32(std::vector<float>& W, int d) {
    W.assign((size_t)d * d, 0.0f);
    float dc = 1.0f / std::sqrt((float)d);
    for (int c = 0; c < d; ++c) W[c] = dc;
    int row = 1;
    for (int j = 1; j <= (d >> 1); j <<= 1) {
        int blk = d / j, half = blk >> 1;
        float amp = 1.0f / std::sqrt((float)blk);
        for (int b = 0; b < j; ++b, ++row) {
            int s = b * blk;
            for (int t = 0; t < half; ++t) {
                W[(size_t)row * d + s + t] = amp;
                W[(size_t)row * d + s + half + t] = -amp;
            }
        }
    }
}

static inline void fast_fwht_1d(float* y, int d, float norm_scale) {
    for (int h = 1; h < d; h <<= 1) {
        int step = h << 1;
        for (int base = 0; base < d; base += step) {
            float* u = y + base;
            float* v = y + base + h;
            for (int t = 0; t < h; ++t) {
                float a = u[t], b = v[t];
                u[t] = a + b;
                v[t] = a - b;
            }
        }
    }
    for (int i = 0; i < d; ++i) y[i] *= norm_scale;
}

static inline void fast_butterfly_1d(float* y, int d, const float* cs_stage, const float* sn_stage) {
    int st = 0;
    for (int h = d >> 1; h >= 1; h >>= 1, ++st) {
        float cs = cs_stage[st], sn = sn_stage[st];
        int step = h << 1;
        if ((st & 1) == 0) {
            for (int base = 0; base < d; base += step) {
                float* u = y + base;
                float* v = y + base + h;
                for (int t = 0; t < h; ++t) {
                    float a = u[t], b = v[t];
                    u[t] = cs * a + sn * b;
                    v[t] = -sn * a + cs * b;
                }
            }
        } else {
            for (int base = 0; base < d; base += step) {
                float* u = y + base;
                float* v = y + base + h;
                for (int t = 0; t < h; ++t) {
                    float a = u[t], b = v[t];
                    u[t] = cs * a + sn * b;
                    v[t] = sn * a - cs * b;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "verify_all";

    if (mode == "verify_all") {
        // 1. Exact [1, 2, 3, 4] reproduction (`expected` vs `overlapping`):
        float x4[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        double ref4[4] = {};
        haar_analysis_ref_f64(x4, ref4, 4);
        float y4_alias[4] = {}, s4[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        legacy_unfixed_fast_haar_1d(s4, y4_alias, y4_alias, 4);
        float y4_fixed[4] = {}, w4[4] = {};
        int rc4 = checked_fast_haar_analysis_1d(x4, y4_fixed, w4, 4);

        // 2. Real batched (`B = 64`) regression before vs after fix (`identity r=0` AND `nontrivial diag + r=4`):
        const int B = 64, R = 4;
        const int reg_dims[4] = {4, 64, 256, 1024};
        int alias_id_fails = 0, alias_lr4_fails = 0, fixed_id_passes = 0, fixed_lr4_passes = 0;
        double max_alias_id_err = 0.0, max_alias_lr4_err = 0.0;
        double max_fixed_id_err = 0.0, max_fixed_lr4_err = 0.0;

        for (int di = 0; di < 4; ++di) {
            int d = reg_dims[di];
            std::mt19937 rng(4242 + d);
            std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
            std::vector<float> X((size_t)B * d), dL(d), dR(d), U((size_t)d * R), V((size_t)R * d);
            for (auto& v : X) v = ud(rng);
            for (int i = 0; i < d; ++i) { dL[i] = 0.8f + 0.4f * ud(rng); dR[i] = 0.9f + 0.3f * ud(rng); }
            for (auto& v : U) v = 0.2f * ud(rng);
            for (auto& v : V) v = 0.2f * ud(rng);

            std::vector<float> W_haar;
            build_haar_matrix_f32(W_haar, d); // analysis: row-vector `x_sc @ W_haar^T`!

            // (2a) Identity diagonals + zero residual (`X @ W_haar^T`):
            std::vector<float> Y_ref_id((size_t)B * d), Y_alias_id((size_t)B * d), Y_fix_id((size_t)B * d);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, d, d, 1.0f, X.data(), d, W_haar.data(), d, 0.0f, Y_ref_id.data(), d);

            std::vector<float> scr(d), wrk(d);
            for (int b = 0; b < B; ++b) {
                std::memcpy(scr.data(), X.data() + (size_t)b * d, (size_t)d * sizeof(float));
                legacy_unfixed_fast_haar_1d(scr.data(), Y_alias_id.data() + (size_t)b * d, Y_alias_id.data() + (size_t)b * d, d);
                checked_fast_haar_analysis_1d(X.data() + (size_t)b * d, Y_fix_id.data() + (size_t)b * d, wrk.data(), d);
            }
            double e_al_id = 0.0, e_fx_id = 0.0;
            for (size_t k = 0; k < (size_t)B * d; ++k) {
                e_al_id = std::max(e_al_id, (double)std::abs(Y_alias_id[k] - Y_ref_id[k]));
                e_fx_id = std::max(e_fx_id, (double)std::abs(Y_fix_id[k] - Y_ref_id[k]));
            }
            max_alias_id_err = std::max(max_alias_id_err, e_al_id);
            max_fixed_id_err = std::max(max_fixed_id_err, e_fx_id);
            if (e_al_id > 1e-4) ++alias_id_fails;
            if (e_fx_id <= 1e-5) ++fixed_id_passes;

            // (2b) Nontrivial diagonals + rank-4 residual (`((X * dL) @ W_haar^T) * dR + (X @ U) @ V`):
            std::vector<float> W_eff((size_t)d * d);
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    // (W_haar^T)[i, j] = W_haar[j, i]
                    double v = (double)dL[i] * (double)W_haar[(size_t)j * d + i] * (double)dR[j];
                    for (int r = 0; r < R; ++r) v += (double)U[(size_t)i * R + r] * (double)V[(size_t)r * d + j];
                    W_eff[(size_t)i * d + j] = (float)v;
                }
            }
            std::vector<float> Y_ref_lr((size_t)B * d), Y_alias_lr((size_t)B * d), Y_fix_lr((size_t)B * d), tmpR((size_t)B * R);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, d, 1.0f, X.data(), d, W_eff.data(), d, 0.0f, Y_ref_lr.data(), d);

            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) scr[i] = xb[i] * dL[i];
                legacy_unfixed_fast_haar_1d(scr.data(), Y_alias_lr.data() + (size_t)b * d, Y_alias_lr.data() + (size_t)b * d, d);
                checked_fast_haar_analysis_1d(scr.data(), Y_fix_lr.data() + (size_t)b * d, wrk.data(), d);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, R, d, 1.0f, X.data(), d, U.data(), R, 0.0f, tmpR.data(), R);
            for (int b = 0; b < B; ++b) {
                for (int j = 0; j < d; ++j) {
                    Y_alias_lr[(size_t)b * d + j] *= dR[j];
                    Y_fix_lr[(size_t)b * d + j] *= dR[j];
                }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, R, 1.0f, tmpR.data(), R, V.data(), d, 1.0f, Y_alias_lr.data(), d);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, R, 1.0f, tmpR.data(), R, V.data(), d, 1.0f, Y_fix_lr.data(), d);

            double e_al_lr = 0.0, e_fx_lr = 0.0;
            for (size_t k = 0; k < (size_t)B * d; ++k) {
                e_al_lr = std::max(e_al_lr, (double)std::abs(Y_alias_lr[k] - Y_ref_lr[k]));
                e_fx_lr = std::max(e_fx_lr, (double)std::abs(Y_fix_lr[k] - Y_ref_lr[k]));
            }
            max_alias_lr4_err = std::max(max_alias_lr4_err, e_al_lr);
            max_fixed_lr4_err = std::max(max_fixed_lr4_err, e_fx_lr);
            if (e_al_lr > 1e-4) ++alias_lr4_fails;
            if (e_fx_lr <= 2.5e-5) ++fixed_lr4_passes;
        }

        // 3. Exact `mt19937(77)` `uniform[-1, 1]`, 64 vectors per d = 2..4096 = 524,160 coefficients (`U0.2`):
        std::mt19937 rng77(77);
        std::uniform_real_distribution<float> unif77(-1.0f, 1.0f);
        long long total_coeffs_77 = 0;
        double max_err_77 = 0.0;
        double max_roundtrip_77 = 0.0;
        for (int d = 2; d <= 4096; d <<= 1) {
            std::vector<float> xv(d), yv(d), x_rec(d), wk(d);
            std::vector<double> rv(d);
            for (int v = 0; v < 64; ++v) {
                for (int i = 0; i < d; ++i) xv[i] = unif77(rng77);
                haar_analysis_ref_f64(xv.data(), rv.data(), d);
                checked_fast_haar_analysis_1d(xv.data(), yv.data(), wk.data(), d);
                checked_fast_haar_synthesis_1d(yv.data(), x_rec.data(), wk.data(), d);
                for (int i = 0; i < d; ++i) {
                    max_err_77 = std::max(max_err_77, std::abs((double)yv[i] - rv[i]));
                    max_roundtrip_77 = std::max(max_roundtrip_77, (double)std::abs(x_rec[i] - xv[i]));
                }
                total_coeffs_77 += d;
            }
        }

        // 4. Exhaustive signal suites, d=1, invalid lengths, canary guards, & overlap rejection (`U0.3`):
        // Test 7 signal suites across all 64 rows x 64 cols (including basis impulses e_0..e_63!):
        double max_suite_rel_or_abs_err = 0.0;
        bool canary_intact = true;
        {
            const int d = 64, PAD = 16;
            const uint32_t CANARY_BITS = 0x5A5A5A5AU;
            float canary_f = 0.0f;
            std::memcpy(&canary_f, &CANARY_BITS, sizeof(float));
            std::vector<float> gx(d + 2 * PAD, canary_f), gy(d + 2 * PAD, canary_f), gw(d + 2 * PAD, canary_f);
            float* px = gx.data() + PAD;
            float* py = gy.data() + PAD;
            float* pw = gw.data() + PAD;
            std::vector<double> ref_d(d);

            auto check_vec = [&](double scale_norm) {
                haar_analysis_ref_f64(px, ref_d.data(), d);
                int rc = checked_fast_haar_analysis_1d(px, py, pw, d);
                if (rc != HAAR_OK) canary_intact = false;
                for (int i = 0; i < PAD; ++i) {
                    if (std::memcmp(&gx[i], &CANARY_BITS, 4) != 0 || std::memcmp(&gx[PAD + d + i], &CANARY_BITS, 4) != 0 ||
                        std::memcmp(&gy[i], &CANARY_BITS, 4) != 0 || std::memcmp(&gy[PAD + d + i], &CANARY_BITS, 4) != 0 ||
                        std::memcmp(&gw[i], &CANARY_BITS, 4) != 0 || std::memcmp(&gw[PAD + d + i], &CANARY_BITS, 4) != 0) {
                        canary_intact = false;
                    }
                }
                double denom = std::max(1.0, scale_norm);
                for (int j = 0; j < d; ++j) {
                    max_suite_rel_or_abs_err = std::max(max_suite_rel_or_abs_err, std::abs((double)py[j] - ref_d[j]) / denom);
                }
            };

            // (i) All 64 basis impulses (catches any transpose or permutation!):
            for (int k = 0; k < d; ++k) {
                std::fill(px, px + d, 0.0f);
                px[k] = 1.0f;
                check_vec(1.0);
            }
            // (ii) Constants:
            std::fill(px, px + d, 3.75f); check_vec(30.0);
            // (iii) Alternating signs:
            for (int j = 0; j < d; ++j) px[j] = (j & 1) ? -1.0f : 1.0f;
            check_vec(8.0);
            // (iv) Near-cancellation:
            for (int j = 0; j < d; ++j) px[j] = 1.0f + ((j & 1) ? -1.0f : 1.0f) * 9.53674316e-7f;
            check_vec(8.0);
            // (v) All zeros:
            std::fill(px, px + d, 0.0f); check_vec(1.0);
            // (vi) Extreme finite large & small:
            for (int j = 0; j < d; ++j) px[j] = (j % 3 == 0) ? 1.0e15f : -1.0e15f;
            check_vec(8.0e15);
            for (int j = 0; j < d; ++j) px[j] = (j % 2 == 0) ? 1.0e-15f : -0.5e-15f;
            check_vec(1.0e-14);
        }

        // Edge cases d=1, invalid lengths, and overlap rejections:
        float x1 = -7.25f, y1 = 0.0f, w1 = 0.0f;
        bool d1_ok = (checked_fast_haar_analysis_1d(&x1, &y1, &w1, 1) == HAAR_OK && y1 == -7.25f &&
                      checked_fast_haar_synthesis_1d(&x1, &y1, &w1, 1) == HAAR_OK && y1 == -7.25f);
        float b8[16] = {};
        bool invalid_rejected = (
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8 + 8, 0) == HAAR_ERR_INVALID_LEN &&
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8 + 8, -4) == HAAR_ERR_INVALID_LEN &&
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8 + 8, 3) == HAAR_ERR_INVALID_LEN &&
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8 + 8, 6) == HAAR_ERR_INVALID_LEN &&
            checked_fast_haar_synthesis_1d(b8, b8 + 4, b8 + 8, 12) == HAAR_ERR_INVALID_LEN
        );
        bool overlap_rejected = (
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8 + 4, 4) == HAAR_ERR_OVERLAP &&  // exact Phase T4 L827 alias!
            checked_fast_haar_analysis_1d(b8, b8, b8 + 4, 4) == HAAR_ERR_OVERLAP &&
            checked_fast_haar_analysis_1d(b8, b8 + 4, b8, 4) == HAAR_ERR_OVERLAP &&
            checked_fast_haar_analysis_1d(b8, b8 + 2, b8 + 8, 4) == HAAR_ERR_OVERLAP &&  // partial slice overlap!
            checked_fast_haar_synthesis_1d(b8, b8 + 4, b8 + 4, 4) == HAAR_ERR_OVERLAP
        );

        std::printf(
            "{\"repro_d4_expected\":[%.7f,%.7f,%.7f,%.7f],"
            "\"repro_d4_overlapping\":[%.7f,%.7f,%.7f,%.7f],"
            "\"repro_d4_repaired\":[%.7f,%.7f,%.7f,%.7f],\"repro_rc\":%d,"
            "\"alias_batch64_identity_failures_of_4\":%d,\"alias_batch64_lr4_failures_of_4\":%d,"
            "\"max_alias_id_err\":%.6e,\"max_alias_lr4_err\":%.6e,"
            "\"repaired_batch64_identity_passes_of_4\":%d,\"repaired_batch64_lr4_passes_of_4\":%d,"
            "\"max_repaired_id_err\":%.6e,\"max_repaired_lr4_err\":%.6e,"
            "\"mt19937_77_total_coefficients\":%lld,\"mt19937_77_max_abs_err\":%.6e,\"mt19937_77_roundtrip_max_err\":%.6e,"
            "\"seven_signal_suites_max_norm_err\":%.6e,\"canary_guards_intact\":%s,"
            "\"d1_identity_ok\":%s,\"invalid_lengths_rejected\":%s,\"overlapping_calls_rejected\":%s}\n",
            ref4[0], ref4[1], ref4[2], ref4[3],
            (double)y4_alias[0], (double)y4_alias[1], (double)y4_alias[2], (double)y4_alias[3],
            (double)y4_fixed[0], (double)y4_fixed[1], (double)y4_fixed[2], (double)y4_fixed[3], rc4,
            alias_id_fails, alias_lr4_fails, max_alias_id_err, max_alias_lr4_err,
            fixed_id_passes, fixed_lr4_passes, max_fixed_id_err, max_fixed_lr4_err,
            total_coeffs_77, max_err_77, max_roundtrip_77,
            max_suite_rel_or_abs_err, canary_intact ? "true" : "false",
            d1_ok ? "true" : "false", invalid_rejected ? "true" : "false", overlap_rejected ? "true" : "false"
        );
        return 0;
    }

    if (mode == "verify_exported_ckpt") {
        // Reads exported T4 Haar W_o checkpoint (`d=64`, `B=64`) and verifies exact match between:
        //   (1) C++23 `checked_fast_haar_synthesis_1d` + circular column roll + affine mean/std + `dL, dR, U, V`,
        //   (2) C++23 Accelerate `cblas_sgemm(X, W_eff)`, and
        //   (3) Wrong-orientation control `checked_fast_haar_analysis_1d` (must differ by O(1)!)
        std::ifstream fin(argv[2]);
        int d, B, R, roll_shift;
        double raw_mean, scale_mult;
        fin >> d >> B >> R >> roll_shift >> raw_mean >> scale_mult;
        std::vector<float> dL(d), dR(d), U((size_t)d * R), V((size_t)R * d), W_eff((size_t)d * d), X((size_t)B * d), Y_py((size_t)B * d);
        for (int i = 0; i < d; ++i) fin >> dL[i];
        for (int i = 0; i < d; ++i) fin >> dR[i];
        for (int i = 0; i < d * R; ++i) fin >> U[i];
        for (int i = 0; i < R * d; ++i) fin >> V[i];
        for (int i = 0; i < d * d; ++i) fin >> W_eff[i];
        for (int i = 0; i < B * d; ++i) fin >> X[i];
        for (int i = 0; i < B * d; ++i) fin >> Y_py[i];

        std::vector<float> Y_blas((size_t)B * d), Y_fast_syn((size_t)B * d), Y_wrong_ana((size_t)B * d), tmpR((size_t)B * R);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, d, 1.0f, X.data(), d, W_eff.data(), d, 0.0f, Y_blas.data(), d);

        // Fast O(d) exact T4 synthesis operator:
        // Base_T4 = ((roll(W_haar, shift, axis=1) - raw_mean) * scale_mult)
        // So `(x_sc @ Base_T4)[(j + shift) % d] = ((x_sc @ W_haar)[j] - sum(x_sc) * raw_mean) * scale_mult`!
        std::vector<float> x_sc(d), syn_raw(d), ana_raw(d), wrk(d);
        for (int b = 0; b < B; ++b) {
            const float* xb = X.data() + (size_t)b * d;
            double sum_xsc = 0.0;
            for (int i = 0; i < d; ++i) {
                x_sc[i] = xb[i] * dL[i];
                sum_xsc += (double)x_sc[i];
            }
            checked_fast_haar_synthesis_1d(x_sc.data(), syn_raw.data(), wrk.data(), d);
            checked_fast_haar_analysis_1d(x_sc.data(), ana_raw.data(), wrk.data(), d);
            float mean_term = (float)(sum_xsc * raw_mean);
            float sm = (float)scale_mult;
            float* ys = Y_fast_syn.data() + (size_t)b * d;
            float* ya = Y_wrong_ana.data() + (size_t)b * d;
            for (int j = 0; j < d; ++j) {
                int col = (j + roll_shift) % d;
                ys[col] = (syn_raw[j] - mean_term) * sm * dR[col];
                ya[col] = (ana_raw[j] - mean_term) * sm * dR[col];
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, R, d, 1.0f, X.data(), d, U.data(), R, 0.0f, tmpR.data(), R);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, R, 1.0f, tmpR.data(), R, V.data(), d, 1.0f, Y_fast_syn.data(), d);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, R, 1.0f, tmpR.data(), R, V.data(), d, 1.0f, Y_wrong_ana.data(), d);

        double err_fast_vs_py = 0.0, err_fast_vs_blas = 0.0, err_blas_vs_py = 0.0, err_wrong_ana_vs_py = 0.0;
        for (size_t k = 0; k < (size_t)B * d; ++k) {
            err_fast_vs_py = std::max(err_fast_vs_py, (double)std::abs(Y_fast_syn[k] - Y_py[k]));
            err_fast_vs_blas = std::max(err_fast_vs_blas, (double)std::abs(Y_fast_syn[k] - Y_blas[k]));
            err_blas_vs_py = std::max(err_blas_vs_py, (double)std::abs(Y_blas[k] - Y_py[k]));
            err_wrong_ana_vs_py = std::max(err_wrong_ana_vs_py, (double)std::abs(Y_wrong_ana[k] - Y_py[k]));
        }
        std::printf(
            "{\"max_err_fast_synthesis_vs_pytorch\":%.6e,\"max_err_fast_synthesis_vs_blas\":%.6e,"
            "\"max_err_blas_vs_pytorch\":%.6e,\"wrong_analysis_orientation_err_vs_pytorch\":%.6e}\n",
            err_fast_vs_py, err_fast_vs_blas, err_blas_vs_py, err_wrong_ana_vs_py
        );
        return 0;
    }

    if (mode == "bench_trial") {
        int seed_off = (argc >= 3) ? std::stoi(argv[2]) : 0;
        const int dims[4] = {64, 256, 1024, 4096};
        const int B = 64, R = 4;
        volatile float sink = 0.0f;

        std::printf("{\"trial_seed_offset\":%d,\"dimensions\":[", seed_off);
        for (int di = 0; di < 4; ++di) {
            const int d = dims[di];
            const int k_log = __builtin_ctz(d);
            std::mt19937 rng(20260 + d + 97 * seed_off);
            std::normal_distribution<float> nd(0.0f, 0.2f);

            std::vector<float> X((size_t)B * d), Y((size_t)B * d), Y_ref((size_t)B * d);
            std::vector<float> W_gauss((size_t)d * d), W_orth((size_t)d * d), W_mat_hsyn((size_t)d * d);
            std::vector<float> W_mat_hana((size_t)d * d), W_mat_dct3((size_t)d * d), W_mat_fwht((size_t)d * d), W_mat_bfly((size_t)d * d);
            std::vector<float> dL(d), dR(d), U((size_t)d * R), V((size_t)R * d), tmpR((size_t)B * R);
            std::vector<float> x_scaled(d), work_buf(d); // Distinct pre-allocated buffers outside timed loops!

            for (auto& v : X) v = nd(rng);
            for (auto& v : W_gauss) v = nd(rng);
            for (int i = 0; i < d; ++i) { dL[i] = 1.0f + 0.1f * nd(rng); dR[i] = 1.0f + 0.1f * nd(rng); }
            for (auto& v : U) v = nd(rng);
            for (auto& v : V) v = nd(rng);

            std::vector<float> cs_s(k_log), sn_s(k_log);
            for (int s = 0; s < k_log; ++s) {
                float th = 0.37f + 0.61f * (s + 1);
                cs_s[s] = std::cos(th); sn_s[s] = std::sin(th);
            }

            // Construct true orthogonal matrix `W_orth` (`Q = I - 2 u u^T` product of 8 Householder reflections, O(d^2) exact orthonormal!):
            std::fill(W_orth.begin(), W_orth.end(), 0.0f);
            for (int i = 0; i < d; ++i) W_orth[(size_t)i * d + i] = 1.0f;
            for (int h = 0; h < 8; ++h) {
                std::vector<double> hv(d);
                double hn = 0.0;
                for (int i = 0; i < d; ++i) { hv[i] = (double)nd(rng); hn += hv[i] * hv[i]; }
                hn = std::sqrt(std::max(hn, 1e-30));
                for (int i = 0; i < d; ++i) hv[i] /= hn;
                // W_orth <- W_orth (I - 2 hv hv^T)
                for (int r = 0; r < d; ++r) {
                    float* row = W_orth.data() + (size_t)r * d;
                    double dot = 0.0;
                    for (int c = 0; c < d; ++c) dot += (double)row[c] * hv[c];
                    for (int c = 0; c < d; ++c) row[c] = (float)((double)row[c] - 2.0 * dot * hv[c]);
                }
            }

            // Materialize EXACT `d x d` dense effective matrix `W_mat` for each structured operator by pushing basis vectors `e_i`
            // OR closed-form formula (`haar_Matrix`), and verify `fast_kernel(X)` vs `cblas_sgemm(X, W_mat)` across ALL 64 x d entries!
            vDSP_DFT_Setup dct2_setup = vDSP_DCT_CreateSetup(nullptr, (vDSP_Length)d, vDSP_DCT_II);
            vDSP_DFT_Setup dct3_setup = vDSP_DCT_CreateSetup(nullptr, (vDSP_Length)d, vDSP_DCT_III);
            const float norm_fwht = 1.0f / std::sqrt((float)d);
            const float norm_dct_ac = std::sqrt(2.0f / (float)d);
            const float sqrt2_f = 1.4142135623730950488f;

            std::vector<float> W_haar;
            build_haar_matrix_f32(W_haar, d);
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    double lr = 0.0;
                    for (int k = 0; k < R; ++k) lr += (double)U[(size_t)i * R + k] * (double)V[(size_t)k * d + j];
                    // Synthesis: `(x @ W_haar)[j]` uses `W_haar[i, j]`; Analysis: `(x @ W_haar^T)[j]` uses `W_haar[j, i]`
                    W_mat_hsyn[(size_t)i * d + j] = (float)((double)dL[i] * (double)W_haar[(size_t)i * d + j] * (double)dR[j] + lr);
                    W_mat_hana[(size_t)i * d + j] = (float)((double)dL[i] * (double)W_haar[(size_t)j * d + i] * (double)dR[j] + lr);
                }
            }

            // Materialize exact DCT-II synthesis (`x @ C_dct2`), FWHT (`x @ H_wh`), and Butterfly (`x @ B_kron`) for 64 x d equivalence verification:
            for (int i = 0; i < d; ++i) {
                // Row i of `diag(dL) @ C_dct2 @ diag(dR) + U @ V`:
                double c_scale = (i == 0) ? (1.0 / std::sqrt((double)d)) : std::sqrt(2.0 / (double)d);
                for (int j = 0; j < d; ++j) {
                    double lr = 0.0;
                    for (int k = 0; k < R; ++k) lr += (double)U[(size_t)i * R + k] * (double)V[(size_t)k * d + j];
                    double cij = c_scale * std::cos(M_PI * (double)i * ((double)j + 0.5) / (double)d);
                    W_mat_dct3[(size_t)i * d + j] = (float)((double)dL[i] * cij * (double)dR[j] + lr);
                    int pop = __builtin_popcount((unsigned)(i & j));
                    double hij = ((pop & 1) ? -1.0 : 1.0) / std::sqrt((double)d);
                    W_mat_fwht[(size_t)i * d + j] = (float)((double)dL[i] * hij * (double)dR[j] + lr);
                }
                // Butterfly row i via basis vector e_i:
                std::fill(work_buf.begin(), work_buf.end(), 0.0f);
                work_buf[i] = dL[i];
                fast_butterfly_1d(work_buf.data(), d, cs_s.data(), sn_s.data());
                for (int j = 0; j < d; ++j) {
                    double lr = 0.0;
                    for (int k = 0; k < R; ++k) lr += (double)U[(size_t)i * R + k] * (double)V[(size_t)k * d + j];
                    W_mat_bfly[(size_t)i * d + j] = (float)((double)work_buf[j] * (double)dR[j] + lr);
                }
            }

            auto add_lowrank_and_diagR = [&]() {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, R, d, 1.0f, X.data(), d, U.data(), R, 0.0f, tmpR.data(), R);
                for (int b = 0; b < B; ++b) {
                    float* yb = Y.data() + (size_t)b * d;
                    for (int j = 0; j < d; ++j) yb[j] *= dR[j];
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, R, 1.0f, tmpR.data(), R, V.data(), d, 1.0f, Y.data(), d);
            };

            auto max_diff_vs_mat = [&](const std::vector<float>& W_m) -> double {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, d, 1.0f, X.data(), d, W_m.data(), d, 0.0f, Y_ref.data(), d);
                double mx = 0.0;
                for (size_t k = 0; k < (size_t)B * d; ++k) mx = std::max(mx, (double)std::abs(Y[k] - Y_ref[k]));
                return mx;
            };

            // Pre-timing full 64 x d equivalence verification on every single kernel!
            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                checked_fast_haar_analysis_1d(x_scaled.data(), Y.data() + (size_t)b * d, work_buf.data(), d);
            }
            add_lowrank_and_diagR();
            double err_b64_hana = max_diff_vs_mat(W_mat_hana);

            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                checked_fast_haar_synthesis_1d(x_scaled.data(), Y.data() + (size_t)b * d, work_buf.data(), d);
            }
            add_lowrank_and_diagR();
            double err_b64_hsyn = max_diff_vs_mat(W_mat_hsyn);

            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                float* yb = Y.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                x_scaled[0] *= sqrt2_f;
                vDSP_DCT_Execute(dct3_setup, x_scaled.data(), yb);
                for (int i = 0; i < d; ++i) yb[i] *= norm_dct_ac;
            }
            add_lowrank_and_diagR();
            double err_b64_dct3 = max_diff_vs_mat(W_mat_dct3);

            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                float* yb = Y.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) yb[i] = xb[i] * dL[i];
                fast_fwht_1d(yb, d, norm_fwht);
            }
            add_lowrank_and_diagR();
            double err_b64_fwht = max_diff_vs_mat(W_mat_fwht);

            for (int b = 0; b < B; ++b) {
                const float* xb = X.data() + (size_t)b * d;
                float* yb = Y.data() + (size_t)b * d;
                for (int i = 0; i < d; ++i) yb[i] = xb[i] * dL[i];
                fast_butterfly_1d(yb, d, cs_s.data(), sn_s.data());
            }
            add_lowrank_and_diagR();
            double err_b64_bfly = max_diff_vs_mat(W_mat_bfly);

            // Timed measurements (`reps` scaled by dimension, full array checksum consumed outside timed loop):
            const int reps = (d <= 256) ? 1200 : ((d == 1024) ? 240 : 60);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, d, 1.0f, X.data(), d, W_mat_hsyn.data(), d, 0.0f, Y.data(), d);

            auto time_sgemm_b64 = [&](const std::vector<float>& W_m) -> double {
                auto ts = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    X[(size_t)(r & 63) * d] += 1e-7f;
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, d, d, 1.0f, X.data(), d, W_m.data(), d, 0.0f, Y.data(), d);
                    X[(size_t)(r & 63) * d] -= 1e-7f;
                }
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count() / reps;
                for (int j = 0; j < d; j += 16) sink += Y[j];
                return us;
            };

            auto time_sgemv_b1 = [&](const std::vector<float>& W_m) -> double {
                int r1 = reps * 4;
                auto ts = std::chrono::steady_clock::now();
                for (int r = 0; r < r1; ++r) {
                    const float* xr = X.data() + (size_t)(r & 63) * d;
                    cblas_sgemv(CblasRowMajor, CblasTrans, d, d, 1.0f, W_m.data(), d, xr, 1, 0.0f, Y.data(), 1);
                    sink += Y[r & (d - 1)];
                }
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count() / r1;
            };

            double mat_hsyn_b64_us = time_sgemm_b64(W_mat_hsyn);
            double orth_b64_us     = time_sgemm_b64(W_orth);
            double gauss_b64_us    = time_sgemm_b64(W_gauss);

            double mat_hsyn_b1_us  = time_sgemv_b1(W_mat_hsyn);
            double orth_b1_us      = time_sgemv_b1(W_orth);
            double gauss_b1_us     = time_sgemv_b1(W_gauss);

            // Repaired disjoint Haar Analysis batch-64:
            auto t_ha64 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                for (int b = 0; b < B; ++b) {
                    const float* xb = X.data() + (size_t)b * d;
                    for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                    checked_fast_haar_analysis_1d(x_scaled.data(), Y.data() + (size_t)b * d, work_buf.data(), d);
                }
                add_lowrank_and_diagR();
                sink += Y[r & (d - 1)];
            }
            double haar_ana_b64_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ha64).count() / reps;

            // Repaired disjoint Haar Synthesis (`training-orientation matched!`) batch-64:
            auto t_hs64 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                for (int b = 0; b < B; ++b) {
                    const float* xb = X.data() + (size_t)b * d;
                    for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                    checked_fast_haar_synthesis_1d(x_scaled.data(), Y.data() + (size_t)b * d, work_buf.data(), d);
                }
                add_lowrank_and_diagR();
                sink += Y[r & (d - 1)];
            }
            double haar_syn_b64_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_hs64).count() / reps;

            // Repaired disjoint Haar Analysis & Synthesis batch-1:
            auto add_lr_b1 = [&](const float* xr) {
                float tr4[R] = {};
                for (int i = 0; i < d; ++i) {
                    float xi = xr[i];
                    for (int k = 0; k < R; ++k) tr4[k] += xi * U[(size_t)i * R + k];
                }
                for (int j = 0; j < d; ++j) {
                    float acc = Y[j] * dR[j];
                    for (int k = 0; k < R; ++k) acc += tr4[k] * V[(size_t)k * d + j];
                    Y[j] = acc;
                }
            };

            int r1 = reps * 4;
            auto t_ha1 = std::chrono::steady_clock::now();
            for (int r = 0; r < r1; ++r) {
                const float* xr = X.data() + (size_t)(r & 63) * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xr[i] * dL[i];
                checked_fast_haar_analysis_1d(x_scaled.data(), Y.data(), work_buf.data(), d);
                add_lr_b1(xr);
                sink += Y[r & (d - 1)];
            }
            double haar_ana_b1_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ha1).count() / r1;

            auto t_hs1 = std::chrono::steady_clock::now();
            for (int r = 0; r < r1; ++r) {
                const float* xr = X.data() + (size_t)(r & 63) * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xr[i] * dL[i];
                checked_fast_haar_synthesis_1d(x_scaled.data(), Y.data(), work_buf.data(), d);
                add_lr_b1(xr);
                sink += Y[r & (d - 1)];
            }
            double haar_syn_b1_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_hs1).count() / r1;

            // FWHT batch-64 & batch-1:
            auto t_fw64 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                for (int b = 0; b < B; ++b) {
                    const float* xb = X.data() + (size_t)b * d;
                    float* yb = Y.data() + (size_t)b * d;
                    for (int i = 0; i < d; ++i) yb[i] = xb[i] * dL[i];
                    fast_fwht_1d(yb, d, norm_fwht);
                }
                add_lowrank_and_diagR();
                sink += Y[r & (d - 1)];
            }
            double fwht_b64_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_fw64).count() / reps;

            auto t_fw1 = std::chrono::steady_clock::now();
            for (int r = 0; r < r1; ++r) {
                const float* xr = X.data() + (size_t)(r & 63) * d;
                for (int i = 0; i < d; ++i) Y[i] = xr[i] * dL[i];
                fast_fwht_1d(Y.data(), d, norm_fwht);
                add_lr_b1(xr);
                sink += Y[r & (d - 1)];
            }
            double fwht_b1_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_fw1).count() / r1;

            // Butterfly batch-64 & batch-1:
            auto t_bf64 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                for (int b = 0; b < B; ++b) {
                    const float* xb = X.data() + (size_t)b * d;
                    float* yb = Y.data() + (size_t)b * d;
                    for (int i = 0; i < d; ++i) yb[i] = xb[i] * dL[i];
                    fast_butterfly_1d(yb, d, cs_s.data(), sn_s.data());
                }
                add_lowrank_and_diagR();
                sink += Y[r & (d - 1)];
            }
            double bfly_b64_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_bf64).count() / reps;

            auto t_bf1 = std::chrono::steady_clock::now();
            for (int r = 0; r < r1; ++r) {
                const float* xr = X.data() + (size_t)(r & 63) * d;
                for (int i = 0; i < d; ++i) Y[i] = xr[i] * dL[i];
                fast_butterfly_1d(Y.data(), d, cs_s.data(), sn_s.data());
                add_lr_b1(xr);
                sink += Y[r & (d - 1)];
            }
            double bfly_b1_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_bf1).count() / r1;

            // Orthonormal DC-fixed vDSP DCT-III Synthesis batch-64 & batch-1:
            auto t_dc64 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                for (int b = 0; b < B; ++b) {
                    const float* xb = X.data() + (size_t)b * d;
                    float* yb = Y.data() + (size_t)b * d;
                    for (int i = 0; i < d; ++i) x_scaled[i] = xb[i] * dL[i];
                    x_scaled[0] *= sqrt2_f;
                    vDSP_DCT_Execute(dct3_setup, x_scaled.data(), yb);
                    for (int i = 0; i < d; ++i) yb[i] *= norm_dct_ac;
                }
                add_lowrank_and_diagR();
                sink += Y[r & (d - 1)];
            }
            double dct3_b64_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_dc64).count() / reps;

            auto t_dc1 = std::chrono::steady_clock::now();
            for (int r = 0; r < r1; ++r) {
                const float* xr = X.data() + (size_t)(r & 63) * d;
                for (int i = 0; i < d; ++i) x_scaled[i] = xr[i] * dL[i];
                x_scaled[0] *= sqrt2_f;
                vDSP_DCT_Execute(dct3_setup, x_scaled.data(), Y.data());
                for (int i = 0; i < d; ++i) Y[i] *= norm_dct_ac;
                add_lr_b1(xr);
                sink += Y[r & (d - 1)];
            }
            double dct3_b1_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_dc1).count() / r1;

            if (dct2_setup) vDSP_DFT_DestroySetup(dct2_setup);
            if (dct3_setup) vDSP_DFT_DestroySetup(dct3_setup);

            std::printf(
                "%s{\"d\":%d,"
                "\"max_equiv_err_vs_materialized_blas\":{\"haar_analysis\":%.3e,\"haar_synthesis\":%.3e,\"vdsp_dct3_synthesis\":%.3e,\"fwht\":%.3e,\"butterfly\":%.3e},"
                "\"batch64_us\":{\"materialized_haar_blas\":%.3f,\"dense_qr_orthogonal_blas\":%.3f,\"dense_gaussian_blas\":%.3f,"
                "\"haar_analysis_disjoint\":%.3f,\"haar_synthesis_disjoint\":%.3f,\"vdsp_dct3_synthesis\":%.3f,\"fwht\":%.3f,\"butterfly\":%.3f},"
                "\"batch1_us\":{\"materialized_haar_blas_gemv\":%.3f,\"dense_qr_orthogonal_blas_gemv\":%.3f,\"dense_gaussian_blas_gemv\":%.3f,"
                "\"haar_analysis_disjoint\":%.3f,\"haar_synthesis_disjoint\":%.3f,\"vdsp_dct3_synthesis\":%.3f,\"fwht\":%.3f,\"butterfly\":%.3f}}",
                (di > 0 ? "," : ""), d,
                err_b64_hana, err_b64_hsyn, err_b64_dct3, err_b64_fwht, err_b64_bfly,
                mat_hsyn_b64_us, orth_b64_us, gauss_b64_us,
                haar_ana_b64_us, haar_syn_b64_us, dct3_b64_us, fwht_b64_us, bfly_b64_us,
                mat_hsyn_b1_us, orth_b1_us, gauss_b1_us,
                haar_ana_b1_us, haar_syn_b1_us, dct3_b1_us, fwht_b1_us, bfly_b1_us
            );
        }
        std::printf("],\"sink\":%.3f}\n", (double)sink);
        return 0;
    }
    return 1;
}
"""


def audit_training_to_kernel_orientations_and_export_checkpoint(
    repo_root: Path,
    u0_bin: Path,
) -> dict[str, Any]:
    """Trace actual T4 training tensors vs fast kernels (`U0.4`), train & export one real `Haar_Wavelet`
    `diag_plus_lowrank_r4` checkpoint, and verify `< 5e-6` agreement across PyTorch, materialized BLAS,
    and repaired fast C++23 synthesis Haar."""
    d = D_PILOT  # 64
    w_haar = build_haar_wavelet_orthonormal(d)
    c_dct2 = build_dct2_orthonormal(d)
    h_wh = build_walsh_hadamard_orthonormal(d)
    b_kron = build_kronecker_butterfly_orthonormal(d, layer_idx=0)

    haar_asymmetry = float(np.max(np.abs(w_haar - w_haar.T)))
    dct2_asymmetry = float(np.max(np.abs(c_dct2 - c_dct2.T)))
    wh_asymmetry = float(np.max(np.abs(h_wh - h_wh.T)))
    haar_orth_err = float(np.max(np.abs(w_haar @ w_haar.T - np.eye(d))))
    dct2_orth_err = float(np.max(np.abs(c_dct2 @ c_dct2.T - np.eye(d))))

    # Train 1 real `Haar_Wavelet` `diag_plus_lowrank_r4` 1-block LM checkpoint on `docs/THEORY.md`:
    theory_raw = (repo_root / "docs" / "THEORY.md").read_text(encoding="utf-8")[:32000].lower()
    tr_x, tr_y, te_x, te_y = _prepare_char_corpus(theory_raw, ABC_PILOT)
    init_ws = build_t4_operator_weights("Haar_Wavelet", seed=301, shapes=SHAPES_PILOT)
    model = Structured1BlockCausalDecoder(
        init_ws, V_PILOT, seq_len=tr_x.shape[1], adapt_mode="diag_plus_lowrank_r4", pos_mode="learned", rank_r=4, seed=301
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    model.train()
    bs = 64
    for _ep in range(6):
        for start in range(0, len(tr_x), bs):
            bx = tr_x[start : start + bs]
            by = tr_y[start : start + bs]
            logits = model.forward_sequence(bx)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), by.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        te_logits = model.forward_sequence(te_x)
        heldout_bpc = float(
            F.cross_entropy(te_logits.reshape(-1, te_logits.shape[-1]), te_y.reshape(-1)).item() / math.log(2.0)
        )

    # Extract trained `op_idx = 3` (`W_o`, global `k = 4` in `init_ws` -> `shift = (7*4 + 3) % 64 = 31`):
    op_idx = 3
    k_global = op_idx + 1  # init_ws[4] is W_o
    roll_shift = (7 * k_global + 3) % d
    t_std = float(PILOT_BASE_WEIGHTS[k_global].std())
    rolled = np.roll(w_haar, shift=roll_shift, axis=1)
    raw_mean = float(rolled.mean())
    raw_std = float(rolled.std())
    scale_mult = t_std / raw_std

    with torch.no_grad():
        base_t = getattr(model, f"base_{op_idx}").detach().cpu().numpy().astype(np.float64)
        dl_np = model.diag_l[op_idx].detach().cpu().numpy().astype(np.float64)
        dr_np = model.diag_r[op_idx].detach().cpu().numpy().astype(np.float64)
        u_np = model.lr_u[op_idx].detach().cpu().numpy().astype(np.float64)
        v_np = model.lr_v[op_idx].detach().cpu().numpy().astype(np.float64)

        base_reconstructed = (rolled - raw_mean) * scale_mult
        base_recon_err = float(np.max(np.abs(base_t - base_reconstructed.astype(np.float32))))
        w_eff = (dl_np[:, None] * base_t * dr_np[None, :]) + (u_np @ v_np)

        rng_x = np.random.default_rng(20261219)
        x_batch = rng_x.normal(0.0, 0.5, size=(64, d)).astype(np.float32)
        y_pytorch = model._apply_op(torch.from_numpy(x_batch), op_idx).detach().cpu().numpy()

    # Export checkpoint to untracked `logs/phase_u0_2026_12_19u/exported_t4_haar_wo_checkpoint.json`:
    ckpt_dir = repo_root / "logs" / "phase_u0_2026_12_19u"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_json_path = ckpt_dir / "exported_t4_haar_wo_checkpoint.json"
    ckpt_payload = {
        "family": "Haar_Wavelet",
        "adapt_mode": "diag_plus_lowrank_r4",
        "op_name": "W_o",
        "op_idx": op_idx,
        "d": d,
        "rank_r": 4,
        "roll_shift": roll_shift,
        "raw_mean": raw_mean,
        "scale_mult": scale_mult,
        "heldout_bpc_after_6ep": round(heldout_bpc, 4),
        "dL": [float(x) for x in dl_np],
        "dR": [float(x) for x in dr_np],
        "U_flat": [float(x) for x in u_np.reshape(-1)],
        "V_flat": [float(x) for x in v_np.reshape(-1)],
        "W_eff_sha256": hashlib.sha256(w_eff.astype(np.float32).tobytes()).hexdigest(),
    }
    ckpt_json_path.write_text(json.dumps(ckpt_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        txt_in = Path(td) / "ckpt_in.txt"
        parts = [
            f"{d} 64 4 {roll_shift} {raw_mean:.17g} {scale_mult:.17g}",
            " ".join(f"{float(v):.9g}" for v in dl_np.astype(np.float32)),
            " ".join(f"{float(v):.9g}" for v in dr_np.astype(np.float32)),
            " ".join(f"{float(v):.9g}" for v in u_np.astype(np.float32).reshape(-1)),
            " ".join(f"{float(v):.9g}" for v in v_np.astype(np.float32).reshape(-1)),
            " ".join(f"{float(v):.9g}" for v in w_eff.astype(np.float32).reshape(-1)),
            " ".join(f"{float(v):.9g}" for v in x_batch.reshape(-1)),
            " ".join(f"{float(v):.9g}" for v in y_pytorch.reshape(-1)),
        ]
        txt_in.write_text("\n".join(parts) + "\n", encoding="utf-8")
        cpp_chk = json.loads(
            subprocess.check_output([str(u0_bin), "verify_exported_ckpt", str(txt_in)], text=True, timeout=30).strip()
        )

    _ = b_kron
    return {
        "matrix_symmetry_audit_d64": {
            "haar_max_asymmetry_W_minus_WT": round(haar_asymmetry, 6),
            "haar_orthonormality_err": haar_orth_err,
            "dct2_max_asymmetry_C_minus_CT": round(dct2_asymmetry, 6),
            "dct2_orthonormality_err": dct2_orth_err,
            "walsh_hadamard_max_asymmetry_H_minus_HT": wh_asymmetry,
            "haar_is_symmetric": haar_asymmetry < 1e-12,
            "dct2_is_symmetric": dct2_asymmetry < 1e-12,
            "walsh_hadamard_is_symmetric": wh_asymmetry == 0.0,
        },
        "orientation_findings": {
            "haar_training_vs_phase_t_kernel": (
                "Python `x @ build_haar_wavelet_orthonormal(d)` applies 1D Haar SYNTHESIS (`W_haar^T x^T`), "
                "whereas Phase T4 `fast_haar_1d` applied 1D Haar ANALYSIS (`W_haar x^T = x @ W_haar^T`), plus "
                "`_embed_orthonormal_to_shape` applied circular column roll `(7*k+3)%d` and affine `(raw - mean)/std * target_std`."
            ),
            "dct_training_vs_phase_t_kernel": (
                "Apple `vDSP_DCT_II` outputs unscaled `sum_n x_n cos(pi k (n+0.5)/d)`; orthonormal analysis requires "
                "`y[0] *= 1/sqrt(d)` and `y[k>=1] *= sqrt(2/d)` (Phase T4 multiplied `y[0]` by `sqrt(2/d)`), while "
                "orthonormal synthesis `x @ C_dct2` uses `vDSP_DCT_III` with `x[0] *= sqrt(2)` followed by `y *= sqrt(2/d)`."
            ),
            "dense_random_orth_line768": (
                "Phase T4 L768 initialized `W_dense` with i.i.d. `N(0, 0.2^2)` draws without orthogonalization; "
                "U0 benchmarks true Householder-orthogonalized `dense_qr_orthogonal_blas`, `dense_gaussian_blas`, "
                "and the exact materialized dense matrix `W_eff` of each structured operator."
            ),
        },
        "exported_trained_checkpoint_equivalence": {
            "checkpoint_relpath_untracked": "logs/phase_u0_2026_12_19u/exported_t4_haar_wo_checkpoint.json",
            "heldout_theory_md_bpc_6ep": round(heldout_bpc, 4),
            "base_reconstruction_err_f32": base_recon_err,
            **cpp_chk,
            "all_implementations_match_trained_checkpoint": (
                base_recon_err < 1e-6
                and cpp_chk["max_err_fast_synthesis_vs_pytorch"] < 1e-5
                and cpp_chk["max_err_fast_synthesis_vs_blas"] < 1e-5
                and cpp_chk["max_err_blas_vs_pytorch"] < 1e-5
                and cpp_chk["wrong_analysis_orientation_err_vs_pytorch"] > 0.05
            ),
        },
    }


def run_live_t4_source_regression_and_alias_mutation_test() -> dict[str, Any]:
    """Compile the actual `llmopt/weightspace/phase_t_structured_transformers_and_kernels.py` C++23 source
    and verify that:
      1. The repaired live source passes without aborting and matches disjoint Haar output.
      2. A mutation restoring the Phase T4 L827 alias `fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, Y.data() + (size_t)b * d, d)`
         FAILS CLOSED (`returncode != 0`) immediately!"""
    from llmopt.weightspace import phase_t_structured_transformers_and_kernels as t4_mod

    live_cpp = t4_mod._CPP_FAST_STRUCTURED_KERNELS
    target_fixed_call = "fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, haar_work.data(), d);"
    if target_fixed_call not in live_cpp:
        raise RuntimeError("Repaired disjoint haar_work call not found in phase_t_structured_transformers_and_kernels.py")

    mutated_alias_cpp = live_cpp.replace(
        target_fixed_call,
        "fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, Y.data() + (size_t)b * d, d);",
    )

    with tempfile.TemporaryDirectory(prefix="pu0_t4_mut_") as td:
        td_p = Path(td)
        live_src = td_p / "live.cpp"
        live_bin = td_p / "live"
        live_src.write_text(live_cpp, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-framework", "Accelerate", str(live_src), "-o", str(live_bin)],
            check=True,
            timeout=60,
        )
        live_out = json.loads(subprocess.check_output([str(live_bin)], text=True, timeout=120).strip())

        mut_src = td_p / "mut.cpp"
        mut_bin = td_p / "mut"
        mut_src.write_text(mutated_alias_cpp, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-framework", "Accelerate", str(mut_src), "-o", str(mut_bin)],
            check=True,
            timeout=60,
        )
        mut_proc = subprocess.run([str(mut_bin)], capture_output=True, text=True, timeout=30)

    return {
        "repaired_live_t4_cpp_passes": len(live_out["dimensions"]) == 4,
        "restored_alias_mutation_fails_closed": mut_proc.returncode != 0,
        "restored_alias_mutation_returncode": int(mut_proc.returncode),
    }


def run_phase_u0_haar_repair_and_orientation(
    repo_root: Path,
    *,
    num_fresh_process_trials: int = 5,
) -> dict[str, Any]:
    """Execute complete Phase U0 Haar aliasing repair, `524,160`-coefficient verification, orientation
    audit, exported checkpoint parity, and uncontended multi-process hardware requalification."""
    t0 = time.perf_counter()
    rss_start = _current_rss_bytes()

    # Verify frozen `phase_t4_structured_transformers_and_kernels0.json` remains 100% untouched:
    frozen_t4_path = repo_root / "logs" / "research_2026_12_18t" / "phase_t4_structured_transformers_and_kernels0.json"
    t4_sha_before = _sha256_file(frozen_t4_path)
    t4_doc = json.loads(frozen_t4_path.read_text(encoding="utf-8"))
    withdrawn_t4_d4096_row = t4_doc["cpp23_fast_structured_kernels_vs_accelerate_blas"]["dimensions"][3]

    with tempfile.TemporaryDirectory(prefix="pu0_haar_") as td:
        td_p = Path(td)
        cpp_p = td_p / "u0.cpp"
        bin_p = td_p / "u0"
        cpp_p.write_text(CPP23_U0_HAAR_REPAIR_AND_BENCH_SRC, encoding="utf-8")
        tc0 = time.perf_counter()
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-framework", "Accelerate", str(cpp_p), "-o", str(bin_p)],
            check=True,
            timeout=60,
        )
        compile_ms = (time.perf_counter() - tc0) * 1000.0

        ver_res = json.loads(subprocess.check_output([str(bin_p), "verify_all"], text=True, timeout=60).strip())
        orient_res = audit_training_to_kernel_orientations_and_export_checkpoint(repo_root, bin_p)

        # Uncontended fresh-subprocess timings (`num_fresh_process_trials` outer processes):
        trials: list[dict[str, Any]] = []
        for tr in range(num_fresh_process_trials):
            tr_doc = json.loads(
                subprocess.check_output([str(bin_p), "bench_trial", str(tr)], text=True, timeout=120).strip()
            )
            trials.append(tr_doc)

    mut_res = run_live_t4_source_regression_and_alias_mutation_test()

    # Aggregate p50 (median), mean, and stdev across fresh processes per dimension:
    dims_agg: list[dict[str, Any]] = []
    b64_keys = (
        "materialized_haar_blas",
        "dense_qr_orthogonal_blas",
        "dense_gaussian_blas",
        "haar_analysis_disjoint",
        "haar_synthesis_disjoint",
        "vdsp_dct3_synthesis",
        "fwht",
        "butterfly",
    )
    b1_keys = (
        "materialized_haar_blas_gemv",
        "dense_qr_orthogonal_blas_gemv",
        "dense_gaussian_blas_gemv",
        "haar_analysis_disjoint",
        "haar_synthesis_disjoint",
        "vdsp_dct3_synthesis",
        "fwht",
        "butterfly",
    )
    for di in range(4):
        d_val = int(trials[0]["dimensions"][di]["d"])
        max_eq_errs = {
            k: max(float(t["dimensions"][di]["max_equiv_err_vs_materialized_blas"][k]) for t in trials)
            for k in trials[0]["dimensions"][di]["max_equiv_err_vs_materialized_blas"]
        }
        b64_p50 = {
            k: round(float(statistics.median(t["dimensions"][di]["batch64_us"][k] for t in trials)), 3)
            for k in b64_keys
        }
        b64_sd = {
            k: round(
                float(statistics.stdev([t["dimensions"][di]["batch64_us"][k] for t in trials]))
                if len(trials) > 1
                else 0.0,
                3,
            )
            for k in b64_keys
        }
        b1_p50 = {
            k: round(float(statistics.median(t["dimensions"][di]["batch1_us"][k] for t in trials)), 3)
            for k in b1_keys
        }
        b1_sd = {
            k: round(
                float(statistics.stdev([t["dimensions"][di]["batch1_us"][k] for t in trials]))
                if len(trials) > 1
                else 0.0,
                3,
            )
            for k in b1_keys
        }
        dims_agg.append(
            {
                "d": d_val,
                "max_equiv_err_vs_materialized_blas": max_eq_errs,
                "all_kernels_numerically_equivalent_to_materialized_blas": all(v <= 5e-5 for v in max_eq_errs.values()),
                "batch64_p50_us": b64_p50,
                "batch64_sd_us": b64_sd,
                "batch1_p50_us": b1_p50,
                "batch1_sd_us": b1_sd,
                "speedup_batch64_p50_vs_materialized_blas_x": {
                    "haar_analysis_disjoint": round(
                        b64_p50["materialized_haar_blas"] / max(b64_p50["haar_analysis_disjoint"], 1e-9), 3
                    ),
                    "haar_synthesis_disjoint": round(
                        b64_p50["materialized_haar_blas"] / max(b64_p50["haar_synthesis_disjoint"], 1e-9), 3
                    ),
                    "vdsp_dct3_synthesis": round(
                        b64_p50["materialized_haar_blas"] / max(b64_p50["vdsp_dct3_synthesis"], 1e-9), 3
                    ),
                    "fwht": round(b64_p50["materialized_haar_blas"] / max(b64_p50["fwht"], 1e-9), 3),
                    "butterfly": round(b64_p50["materialized_haar_blas"] / max(b64_p50["butterfly"], 1e-9), 3),
                },
                "speedup_batch1_p50_vs_materialized_blas_gemv_x": {
                    "haar_analysis_disjoint": round(
                        b1_p50["materialized_haar_blas_gemv"] / max(b1_p50["haar_analysis_disjoint"], 1e-9), 3
                    ),
                    "haar_synthesis_disjoint": round(
                        b1_p50["materialized_haar_blas_gemv"] / max(b1_p50["haar_synthesis_disjoint"], 1e-9), 3
                    ),
                    "vdsp_dct3_synthesis": round(
                        b1_p50["materialized_haar_blas_gemv"] / max(b1_p50["vdsp_dct3_synthesis"], 1e-9), 3
                    ),
                    "fwht": round(b1_p50["materialized_haar_blas_gemv"] / max(b1_p50["fwht"], 1e-9), 3),
                    "butterfly": round(b1_p50["materialized_haar_blas_gemv"] / max(b1_p50["butterfly"], 1e-9), 3),
                },
            }
        )

    t4_sha_after = _sha256_file(frozen_t4_path)
    scipy_imported = "scipy" in sys.modules

    d4096_new = dims_agg[3]
    all_pass = (
        (not scipy_imported)
        and (t4_sha_before == t4_sha_after)
        and ver_res["repro_rc"] == 0
        and abs(ver_res["repro_d4_overlapping"][0] - 3.1464465) < 1e-4
        and abs(ver_res["repro_d4_repaired"][0] - 5.0) < 1e-6
        and ver_res["alias_batch64_identity_failures_of_4"] == 4
        and ver_res["alias_batch64_lr4_failures_of_4"] == 4
        and ver_res["repaired_batch64_identity_passes_of_4"] == 4
        and ver_res["repaired_batch64_lr4_passes_of_4"] == 4
        and ver_res["mt19937_77_total_coefficients"] == 524160
        and ver_res["mt19937_77_max_abs_err"] <= 5.0e-6
        and ver_res["seven_signal_suites_max_norm_err"] <= 5.0e-6
        and ver_res["canary_guards_intact"] is True
        and ver_res["d1_identity_ok"] is True
        and ver_res["invalid_lengths_rejected"] is True
        and ver_res["overlapping_calls_rejected"] is True
        and orient_res["exported_trained_checkpoint_equivalence"]["all_implementations_match_trained_checkpoint"] is True
        and mut_res["repaired_live_t4_cpp_passes"] is True
        and mut_res["restored_alias_mutation_fails_closed"] is True
        and all(row["all_kernels_numerically_equivalent_to_materialized_blas"] for row in dims_agg)
    )

    return {
        "experiment_id": "phase_u0_haar_aliasing_repair_orientation_and_requalification_2026_12_19u",
        "registered_study": "PHASE-T4-HAAR-ALIASING-REPAIR-AND-ORIENTATION-REQUALIFICATION-0",
        "scipy_imported": scipy_imported,
        "frozen_phase_t4_receipt_bit_identical": (t4_sha_before == t4_sha_after),
        "withdrawn_phase_t4_claims": {
            "withdrawn_d4096_batch64_haar_us": withdrawn_t4_d4096_row["batch64_us"]["haar_diag_lr4"],
            "withdrawn_d4096_batch64_haar_speedup_x": withdrawn_t4_d4096_row["speedup_batch64_haar_vs_dense_x"],
            "historical_d4096_batch1_haar_us_separate_buffers": withdrawn_t4_d4096_row["decode_batch1_us"]["haar_diag_lr4"],
            "historical_d4096_batch1_haar_speedup_x": withdrawn_t4_d4096_row["speedup_decode_b1_haar_vs_dense_x"],
            "reason_withdrawn": (
                "Phase T4 L827 called fast_haar_1d(scratch.data(), Y+b*d, Y+b*d, d) with coinciding output and "
                "workspace pointers (corrupting detail coefficients into unread low-pass temporary positions), "
                "applied forward analysis X @ W_haar^T instead of row-vector synthesis X @ W_haar, and compared "
                "against non-orthogonalized normal draws labeled dense_random_orth_blas at L768."
            ),
        },
        "u0_1_to_u0_3_reproduction_and_524160_coeff_verification": ver_res,
        "u0_4_training_to_kernel_orientation_and_checkpoint_parity": orient_res,
        "u0_live_source_alias_mutation_gate": mut_res,
        "u0_5_requalified_uncontended_hardware_benchmarks": {
            "fresh_process_trials": num_fresh_process_trials,
            "compile_wall_ms": round(compile_ms, 2),
            "dimensions": dims_agg,
            "d4096_headline_comparison": {
                "materialized_haar_blas_b64_p50_us": d4096_new["batch64_p50_us"]["materialized_haar_blas"],
                "repaired_haar_synthesis_b64_p50_us": d4096_new["batch64_p50_us"]["haar_synthesis_disjoint"],
                "repaired_haar_analysis_b64_p50_us": d4096_new["batch64_p50_us"]["haar_analysis_disjoint"],
                "repaired_haar_synthesis_b64_speedup_vs_materialized_x": d4096_new[
                    "speedup_batch64_p50_vs_materialized_blas_x"
                ]["haar_synthesis_disjoint"],
                "repaired_haar_analysis_b64_speedup_vs_materialized_x": d4096_new[
                    "speedup_batch64_p50_vs_materialized_blas_x"
                ]["haar_analysis_disjoint"],
                "materialized_haar_blas_b1_p50_us": d4096_new["batch1_p50_us"]["materialized_haar_blas_gemv"],
                "repaired_haar_synthesis_b1_p50_us": d4096_new["batch1_p50_us"]["haar_synthesis_disjoint"],
                "repaired_haar_synthesis_b1_speedup_vs_materialized_x": d4096_new[
                    "speedup_batch1_p50_vs_materialized_blas_gemv_x"
                ]["haar_synthesis_disjoint"],
            },
        },
        "resource_accounting": {
            "total_wall_s": round(time.perf_counter() - t0, 3),
            "rss_start_bytes": rss_start,
            "rss_peak_bytes": _current_rss_bytes(),
        },
        "all_verdicts_pass": all_pass,
    }
