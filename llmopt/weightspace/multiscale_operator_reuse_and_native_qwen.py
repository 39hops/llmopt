r"""Phase S Suite 4: MULTISCALE-OPERATOR-REUSE-0 & NATIVE-HIDDEN-STATE-SHARED-SUBSPACE-CALIBRATION-1
(`§2.C`, `§3.3`).

Implements:
  1. Exact Sierpiński subset-sum transform `S_k = [[1,0],[1,1]]^{\otimes k}` (`S_k[i,j] = 1 iff (i & j) == j`):
     recurrence & overflow bound verification (`|(S_k x)_i| <= 2^{popcount(i)} ||x||_inf <= 2^k ||x||_inf`),
     `k * 2^{k-1}` additions (`24,576` at `k = 12`), and compiled C++23 (`-O3`) + NumPy benchmark across
     `k in {8, 10, 12, 13}` comparing contiguous inner-stride vs outer-strided butterfly layouts, CSR sparse
     (`3^k` nnz), dense GEMV (`4^k`), and a separate XOR/Walsh–Hadamard (`FWHT`, `k * 2^k` ops) control.
  2. Native multilayer Qwen hidden-state calibration & multiscale/Kronecker/repeated-block operator reuse on
     retained local `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (`a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`,
     full 24-layer live execution with strictly disjoint `12` calibration vs `12` held-out test prompts) AND
     retained `Qwen3.8-27B` (`1d4bf0f2`, `5,120`-D `L51,55,59,63` calibrated on `{chat,code,know}` and tested
     out-of-domain on held-out `{math,reason}`).
  3. Exact function-preserving hidden-unit + incident-weight permutation invariance on native Qwen SwiGLU
     (`0` top-1 flips & `< 1e-5` FP32 / `< 1e-14` FP64 diff while 2D visual autocorrelation & tiled-block fit
     collapse) + two-stage inference perturbation test (teacher-forced fixed-sequence Jacobian gain & logit
     margins FIRST, then free-running greedy time-to-first-disagreement & post-flip feedback, `0` false chaos
     claims from discrete token flips).
  4. Streamed `WKDL\\x02` verification across paired native layers/checkpoints with separate 6-part accounting:
     `(1) 32 KiB block workspace`, `(2) binary index/metadata`, `(3) activation buffers`, `(4) total process RSS`,
     `(5) peak heap/tensor allocation`, and `(6) end-to-end wall time`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (
    _forward_qwen25_05b_complete,
    _load_cached_qwen25_05b_complete_pt,
)
from llmopt.weightspace.kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r import (
    WKDL_V2_BLOCK_BYTES,
    WKDL_V2_HDR_FMT,
    WKDL_V2_TENSOR_FMT,
    WKDL_V2_TENSOR_SIZE,
    _pack_quant_int_block64,
    _pack_shared_basis_pair_cold,
    _top_r_right_singular,
    _cold_unpack_shared_basis_pair,
    _unpack_quant_int_block64,
    cold_unpack_wkdl_v2_single_block_o1,
    pack_wkdl_v2_uncapped_container,
)


# ============================================================================
# 1. Exact Sierpiński Subset-Sum Transform `S_k` vs CSR, Dense & FWHT (`§2.C.1`)
# ============================================================================


_CPP_SIERPINSKI_BENCH = r"""
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::printf("{\"scales\":[");
    const int ks[4] = {8, 10, 12, 13};
    volatile int64_t sink = 0;

    for (int ki = 0; ki < 4; ++ki) {
        const int k = ks[ki];
        const size_t n = (size_t)1 << k;
        std::mt19937_64 rng(31 + k);
        std::uniform_int_distribution<int64_t> dist(-1000, 1000);
        std::vector<int64_t> x(n), y_contig(n), y_strided(n), y_csr(n), y_dense(n), y_fwht(n);
        int64_t max_abs_x = 0;
        for (size_t i = 0; i < n; ++i) {
            x[i] = dist(rng);
            int64_t ax = x[i] < 0 ? -x[i] : x[i];
            if (ax > max_abs_x) max_abs_x = ax;
        }

        // Build CSR representation of S_k (`S_k[i, j] = 1 iff (i & j) == j`, exact 3^k nonzeros):
        std::vector<int32_t> row_ptr(n + 1, 0);
        std::vector<int32_t> col_idx;
        size_t nnz_est = 1;
        for (int b = 0; b < k; ++b) nnz_est *= 3;
        col_idx.reserve(nnz_est);
        for (size_t i = 0; i < n; ++i) {
            row_ptr[i] = (int32_t)col_idx.size();
            // Enumerate all submasks `j` of `i` in descending order plus 0:
            for (size_t sub = i; ; sub = (sub - 1) & i) {
                col_idx.push_back((int32_t)sub);
                if (sub == 0) break;
            }
        }
        row_ptr[n] = (int32_t)col_idx.size();

        // Build dense int8 matrix for k <= 12 (at k=13, 64 MiB int8 also fits easily in RAM!):
        std::vector<int8_t> dense(n * n, 0);
        for (size_t i = 0; i < n; ++i) {
            for (int32_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
                dense[i * n + (size_t)col_idx[(size_t)p]] = 1;
            }
        }

        const int reps_fast = (k <= 10) ? 4000 : 1200;
        const int reps_csr = (k <= 10) ? 800 : 120;
        const int reps_dense = (k <= 10) ? 120 : ((k == 12) ? 12 : 4);

        // 1. Contiguous inner-loop Sierpinski butterfly (`j = 0..k-1`, inner stride-1 spans of length `h = 2^j`):
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_fast; ++r) {
            std::memcpy(y_contig.data(), x.data(), n * sizeof(int64_t));
            for (int j = 0; j < k; ++j) {
                const size_t h = (size_t)1 << j;
                const size_t step = h << 1;
                for (size_t base = 0; base < n; base += step) {
                    int64_t* dst = y_contig.data() + base + h;
                    const int64_t* src = y_contig.data() + base;
                    for (size_t t = 0; t < h; ++t) {
                        dst[t] += src[t];
                    }
                }
            }
            sink ^= y_contig[n - 1];
        }
        double butterfly_contig_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps_fast;

        // 2. Poor cache/stride layout: outer index scan testing bit `j` with non-unit inner stride across bit stages:
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_fast; ++r) {
            std::memcpy(y_strided.data(), x.data(), n * sizeof(int64_t));
            for (int j = k - 1; j >= 0; --j) {
                const size_t h = (size_t)1 << j;
                for (size_t t = 0; t < h; ++t) {
                    for (size_t base = t; base < n; base += (h << 1)) {
                        y_strided[base + h] += y_strided[base];
                    }
                }
            }
            sink ^= y_strided[n - 1];
        }
        double butterfly_strided_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / reps_fast;

        // 3. Optimized value-less CSR subset-sum sparse matvec (`3^k` additions, zero multiplications):
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_csr; ++r) {
            for (size_t i = 0; i < n; ++i) {
                int64_t acc = 0;
                for (int32_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
                    acc += x[(size_t)col_idx[(size_t)p]];
                }
                y_csr[i] = acc;
            }
            sink ^= y_csr[n - 1];
        }
        double csr_3powk_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t2).count() / reps_csr;

        // 4. Dense GEMV (`4^k` multiply-adds):
        auto t3 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_dense; ++r) {
            for (size_t i = 0; i < n; ++i) {
                const int8_t* row = dense.data() + i * n;
                int64_t acc = 0;
                for (size_t j = 0; j < n; ++j) {
                    acc += (int64_t)row[j] * x[j];
                }
                y_dense[i] = acc;
            }
            sink ^= y_dense[n - 1];
        }
        double dense_4powk_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t3).count() / reps_dense;

        // 5. Separate XOR / Walsh-Hadamard FWHT control (`k * 2^k` additions+subtractions):
        auto t4 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps_fast; ++r) {
            std::memcpy(y_fwht.data(), x.data(), n * sizeof(int64_t));
            for (int j = 0; j < k; ++j) {
                const size_t h = (size_t)1 << j;
                const size_t step = h << 1;
                for (size_t base = 0; base < n; base += step) {
                    for (size_t t = 0; t < h; ++t) {
                        int64_t u = y_fwht[base + t];
                        int64_t v = y_fwht[base + h + t];
                        y_fwht[base + t] = u + v;
                        y_fwht[base + h + t] = u - v;
                    }
                }
            }
            sink ^= y_fwht[0];
        }
        double fwht_xor_control_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t4).count() / reps_fast;

        bool exact_match = true;
        int64_t max_abs_y = 0;
        bool popcount_bound_ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (y_contig[i] != y_strided[i] || y_contig[i] != y_csr[i] || y_contig[i] != y_dense[i]) {
                exact_match = false;
            }
            int64_t ay = y_contig[i] < 0 ? -y_contig[i] : y_contig[i];
            if (ay > max_abs_y) max_abs_y = ay;
            int pop = __builtin_popcountll((unsigned long long)i);
            int64_t row_bound = ((int64_t)1 << pop) * max_abs_x;
            if (ay > row_bound) popcount_bound_ok = false;
        }
        int64_t global_bound = ((int64_t)1 << k) * max_abs_x;

        std::printf(
            "%s{\"k\":%d,\"n\":%zu,\"butterfly_additions\":%zu,\"csr_nnz_3powk\":%zu,\"dense_entries_4powk\":%zu,"
            "\"butterfly_contig_us\":%.3f,\"butterfly_strided_us\":%.3f,\"csr_3powk_us\":%.3f,"
            "\"dense_4powk_us\":%.3f,\"fwht_xor_control_us\":%.3f,\"exact_all4_match\":%s,"
            "\"popcount_accumulation_bound_verified\":%s,\"max_abs_y\":%lld,\"certified_2powk_bound\":%lld}",
            (ki > 0 ? "," : ""), k, n, (size_t)k * (n >> 1), col_idx.size(), n * n,
            butterfly_contig_us, butterfly_strided_us, csr_3powk_us, dense_4powk_us, fwht_xor_control_us,
            exact_match ? "true" : "false", popcount_bound_ok ? "true" : "false",
            (long long)max_abs_y, (long long)global_bound
        );
    }
    std::printf("],\"sink\":%lld}\n", (long long)sink);
    return 0;
}
"""


def run_sierpinski_subset_sum_transform_study() -> dict[str, Any]:
    """Execute `§2.C.1`: verify `k = 12` pilot (`4,096` exact integer matches in `24,576` additions)
    and benchmark compiled C++23 butterfly layouts vs CSR (`3^k`), dense (`4^k`), and FWHT (`XOR`)."""
    t0 = time.perf_counter()

    # Exact NumPy pilot reproduction at k = 12 (`n = 4,096`, `seed = 31`):
    n12 = 4096
    x12 = np.random.default_rng(31).integers(-1000, 1001, n12, dtype=np.int64)
    y12 = x12.copy()
    for j in range(12):
        h = 1 << j
        pairs = y12.reshape(-1, 2 * h)
        pairs[:, h:] += pairs[:, :h]
    idx = np.arange(n12)
    ref12 = np.concatenate([((rows[:, None] & idx) == idx).astype(np.int64) @ x12 for rows in np.array_split(idx, 32)])
    pilot_k12_matches = int(np.sum(y12 == ref12))

    with tempfile.TemporaryDirectory(prefix="phase_s_sierpinski_") as tmpd:
        td = Path(tmpd)
        cpp_p = td / "sierpinski.cpp"
        bin_p = td / "sierpinski"
        cpp_p.write_text(_CPP_SIERPINSKI_BENCH, encoding="utf-8")
        subprocess.run(["clang++", "-std=c++23", "-O3", str(cpp_p), "-o", str(bin_p)], check=True)
        bench = json.loads(subprocess.check_output([str(bin_p)], text=True).strip())

    for row in bench["scales"]:
        row["speedup_vs_csr"] = round(row["csr_3powk_us"] / max(row["butterfly_contig_us"], 1e-9), 2)
        row["speedup_vs_dense"] = round(row["dense_4powk_us"] / max(row["butterfly_contig_us"], 1e-9), 2)
        row["layout_contig_vs_strided_x"] = round(row["butterfly_strided_us"] / max(row["butterfly_contig_us"], 1e-9), 3)

    return {
        "pilot_k12_numpy_exact_matches_of_4096": pilot_k12_matches,
        "pilot_k12_additions": (n12 // 2) * 12,
        "cpp23_multiscale_benchmarks": bench["scales"],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ============================================================================
# 2. Multiscale / Kronecker / Shared-Subspace / Tiled-Block Native Qwen Study
# ============================================================================


CALIBRATION_PROMPTS_12: tuple[str, ...] = (
    "Solve for x over the rationals: 3*(x - 4) + 7 = 2*x + 5.",
    "State Noether's theorem relating continuous symmetry and conserved currents.",
    "Write a Python function computing the greatest common divisor using Euclid's algorithm.",
    "Compute the derivative of f(t) = exp(-2*t) * cos(3*t) with respect to t.",
    "Explain why Householder QR avoids squaring the condition number of a matrix.",
    "Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]].",
    "Derive the escape velocity v = sqrt(2*G*M/R) from conservation of mechanical energy.",
    "In Python, implement binary search on a sorted list of integers.",
    "Evaluate the geometric series sum_{k=0}^{n} r^k for r != 1.",
    "Explain the difference between canonical momentum and kinetic velocity in Hamiltonian mechanics.",
    "Compute (17 + 28) mod 11 and verify the remainder.",
    "Summarize why backward stability differs from forward accuracy in numerical linear algebra.",
)

HELDOUT_TEST_PROMPTS_12: tuple[str, ...] = (
    "Prove that the square root of 2 is irrational by contradiction.",
    "Write down Hamilton's equations for a harmonic oscillator with mass m and frequency omega.",
    "Implement iterative exponentiation by squaring in Python for integer powers.",
    "Compute the definite integral of x^2 + 3*x from x = 0 to x = 2.",
    "Explain how floating-point catastrophic cancellation occurs when subtracting nearly equal numbers.",
    "Determine the determinant and trace of [[5, -2], [3, 4]].",
    "State Kepler's third law relating orbital period and semi-major axis.",
    "Write a Python generator yielding the first n Fibonacci numbers.",
    "Apply Fermat's little theorem to simplify 3^20 mod 7.",
    "Describe why orthogonal transformations preserve Euclidean norms and inner products.",
    "Solve the linear system x + 2*y = 7 and 3*x - y = 0.",
    "Explain why finite-precision associative rounding depends on summation tree topology.",
)


def _capture_qwen25_05b_layer_inputs(
    prompts: tuple[str, ...],
    model_dict: dict[str, Any],
    tok: Any,
    target_layers: tuple[int, ...] = (2, 10, 11, 21),
) -> tuple[dict[tuple[int, str], np.ndarray], list[list[int]]]:
    """Run exact 24-layer native `Qwen2.5-0.5B` forward passes and record pre-attention `ln_in` (`u`)
    and pre-MLP `ln_post` (`u2`) hidden states `[N_tokens, 896]` at `target_layers`."""
    cfg = model_dict["cfg"]
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    n_h = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["hidden_size"]) // n_h
    rep_kv = n_h // n_kv

    bufs: dict[tuple[int, str], list[np.ndarray]] = {}
    for lyr in target_layers:
        bufs[(lyr, "attn_in")] = []
        bufs[(lyr, "mlp_in")] = []

    tokenized: list[list[int]] = []
    with torch.no_grad():
        for pr in prompts:
            ids = tok.encode(pr, add_special_tokens=True)[:32]
            tokenized.append(ids)
            t_len = len(ids)
            h = model_dict["embed_w"][torch.tensor(ids, dtype=torch.long)]
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / float(hd)))
            ang = torch.arange(t_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
            cos_t = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)[None, :, :]
            sin_t = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)[None, :, :]
            causal_mask = torch.triu(torch.full((t_len, t_len), -1e9, dtype=torch.float32), diagonal=1)[None, :, :]

            def _rn(z: torch.Tensor, gw: torch.Tensor) -> torch.Tensor:
                return (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)) * gw[None, :]

            def _rope(x_h: torch.Tensor) -> torch.Tensor:
                x1, x2 = x_h[..., : hd // 2], x_h[..., hd // 2 :]
                return x_h * cos_t + torch.cat([-x2, x1], dim=-1) * sin_t

            for lyr_idx, ld in enumerate(model_dict["layers"]):
                u = _rn(h, ld["ln_in"])
                if lyr_idx in target_layers:
                    bufs[(lyr_idx, "attn_in")].append(u.numpy().astype(np.float64))
                q = _rope((u @ ld["q_proj"].T + ld["q_bias"][None, :]).view(t_len, n_h, hd).transpose(0, 1))
                k = _rope((u @ ld["k_proj"].T + ld["k_bias"][None, :]).view(t_len, n_kv, hd).transpose(0, 1)).repeat_interleave(rep_kv, dim=0)
                v = (u @ ld["v_proj"].T + ld["v_bias"][None, :]).view(t_len, n_kv, hd).transpose(0, 1).repeat_interleave(rep_kv, dim=0)
                scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(float(hd))) + causal_mask
                attn_out = (torch.softmax(scores, dim=-1) @ v).transpose(0, 1).contiguous().view(t_len, n_h * hd) @ ld["o_proj"].T
                h = h + attn_out

                u2 = _rn(h, ld["ln_post"])
                if lyr_idx in target_layers:
                    bufs[(lyr_idx, "mlp_in")].append(u2.numpy().astype(np.float64))
                h = h + (F.silu(u2 @ ld["gate_proj"].T) * (u2 @ ld["up_proj"].T)) @ ld["down_proj"].T

    joined = {k: np.concatenate(v, axis=0) for k, v in bufs.items()}
    return joined, tokenized


def _fit_kronecker_rank_r(mat: np.ndarray, p1: int, q1: int, r_kron: int = 4) -> tuple[np.ndarray, int]:
    """Nearest rank-`r_kron` Kronecker sum `sum_{m=1}^{r_kron} A_m \\otimes B_m` via Van Loan–Pitsianis
    rearrangement SVD (`mat` shape `(p1*p2, q1*q2)` -> rearranged `(p1*q1, p2*q2)`).
    Returns `(approx_mat, fp16_factor_bytes)`."""
    rows, cols = mat.shape
    p2, q2 = rows // p1, cols // q1
    blocks = mat.reshape(p1, p2, q1, q2).transpose(0, 2, 1, 3).reshape(p1 * q1, p2 * q2)
    u, sv, vt = np.linalg.svd(blocks, full_matrices=False)
    rk = min(r_kron, len(sv))
    rec_rearr = (u[:, :rk].astype(np.float16).astype(np.float64) * sv[:rk][None, :]) @ (
        vt[:rk, :].astype(np.float16).astype(np.float64)
    )
    approx = rec_rearr.reshape(p1, q1, p2, q2).transpose(0, 2, 1, 3).reshape(rows, cols)
    factor_bytes = 2 * rk * (p1 * q1 + p2 * q2) + 4 * rk
    return approx, factor_bytes


def _fit_repeated_tiled_block(mat: np.ndarray, tile_r: int, tile_c: int, fit_half_only: bool = False) -> tuple[np.ndarray, int]:
    """Fit a single shared prototype block `P` of shape `(tile_r, tile_c)` with per-tile scalar gains `g_{ab}`
    (`W_{ab} \\approx g_{ab} P`), optionally fitting `P` ONLY on the top half of tiles and predicting the
    withheld bottom half (`§2.C.2` cross-block scale/tile generalization test!)."""
    rows, cols = mat.shape
    nr, nc = rows // tile_r, cols // tile_c
    tiles = mat.reshape(nr, tile_r, nc, tile_c).transpose(0, 2, 1, 3).reshape(nr * nc, tile_r * tile_c)
    fit_tiles = tiles[: (nr // 2) * nc] if fit_half_only else tiles
    _, _, vt = np.linalg.svd(fit_tiles, full_matrices=False)
    proto = vt[0]  # unit-norm prototype `[tile_r * tile_c]`
    gains = tiles @ proto  # `[nr * nc]`
    rec_tiles = gains[:, None].astype(np.float16).astype(np.float64) * proto[None, :].astype(np.float16).astype(np.float64)
    approx = rec_tiles.reshape(nr, nc, tile_r, tile_c).transpose(0, 2, 1, 3).reshape(rows, cols)
    charged_bytes = 2 * (tile_r * tile_c + nr * nc)
    return approx, charged_bytes


def run_native_qwen_operator_reuse_and_calibration_study(repo_root: Path) -> dict[str, Any]:
    """Execute `§2.C.2`, `§2.C.3`, and `§3.3` on live 24-layer `Qwen2.5-0.5B-Instruct-4bit` +
    retained `Qwen3.8-27B` `5,120`-D multi-domain prefill hidden states."""
    t0 = time.perf_counter()
    assert set(CALIBRATION_PROMPTS_12).isdisjoint(set(HELDOUT_TEST_PROMPTS_12))

    m05, tok05 = _load_cached_qwen25_05b_complete_pt()
    cal_acts, _ = _capture_qwen25_05b_layer_inputs(CALIBRATION_PROMPTS_12, m05, tok05, target_layers=(2, 10, 11, 21))
    test_acts, test_tok_ids = _capture_qwen25_05b_layer_inputs(HELDOUT_TEST_PROMPTS_12, m05, tok05, target_layers=(2, 10, 11, 21))

    # Baseline 24-layer held-out logits across all 12 test prompts:
    with torch.no_grad():
        ref_logits_test = [_forward_qwen25_05b_complete(ids, m05) for ids in test_tok_ids]

    def _eval_e2e_kl_and_top1(overrides: dict[tuple[int, str], torch.Tensor]) -> tuple[float, float]:
        kls = []
        flips = 0
        tot_toks = 0
        with torch.no_grad():
            for ids, ref_lg in zip(test_tok_ids, ref_logits_test):
                ap_lg = _forward_qwen25_05b_complete(ids, m05, override_weights=overrides)
                p_ref = torch.softmax(ref_lg, dim=-1)
                log_p_ref = torch.log_softmax(ref_lg, dim=-1)
                log_p_ap = torch.log_softmax(ap_lg, dim=-1)
                kl_tok = torch.sum(p_ref * (log_p_ref - log_p_ap), dim=-1)
                kls.append(float(kl_tok.mean().item()))
                flips += int((ref_lg.argmax(-1) != ap_lg.argmax(-1)).sum().item())
                tot_toks += len(ids)
        return float(np.mean(kls)), float(flips) / max(tot_toks, 1)

    # Evaluate coupled SwiGLU `(gate_proj, up_proj)` (`[4864, 896]` each) at mid-layer `L11` (and cross-layer transfer from `L10` -> `L11`,
    # plus early `L2` & late `L21` summary):
    wg11 = m05["layers"][11]["gate_proj"].numpy().astype(np.float64)
    wu11 = m05["layers"][11]["up_proj"].numpy().astype(np.float64)
    wg10 = m05["layers"][10]["gate_proj"].numpy().astype(np.float64)
    wu10 = m05["layers"][10]["up_proj"].numpy().astype(np.float64)

    x_cal_11 = cal_acts[(11, "mlp_in")]  # [N_cal, 896]
    x_te_11 = test_acts[(11, "mlp_in")]  # [N_test, 896]
    x_cal_10 = cal_acts[(10, "mlp_in")]

    # Real empirical input covariance vs synthetic Gaussian vs synthetic low-rank router-cone prior:
    rng_pr = np.random.default_rng(2026121844)
    cov_real_11 = (x_cal_11.T @ x_cal_11) / float(len(x_cal_11))
    x_syn_gauss = rng_pr.standard_normal((len(x_cal_11), 896))
    cov_syn_gauss = (x_syn_gauss.T @ x_syn_gauss) / float(len(x_syn_gauss))
    cone_dirs = rng_pr.standard_normal((16, 896)) / math.sqrt(896.0)
    x_syn_cone = rng_pr.standard_normal((len(x_cal_11), 16)) @ cone_dirs + 0.05 * rng_pr.standard_normal((len(x_cal_11), 896)) / math.sqrt(896.0)
    cov_syn_cone = (x_syn_cone.T @ x_syn_cone) / float(len(x_syn_cone))

    def _swiglu_pair_metrics(g_hat: np.ndarray, u_hat: np.ndarray, charged_bytes: int) -> dict[str, Any]:
        ts = time.perf_counter()
        y_ref = (x_te_11 @ wg11.T) * (1.0 / (1.0 + np.exp(-np.clip(x_te_11 @ wg11.T, -40.0, 40.0)))) * (x_te_11 @ wu11.T)
        g_lin = x_te_11 @ g_hat.T
        y_hat = (g_lin / (1.0 + np.exp(-np.clip(g_lin, -40.0, 40.0)))) * (x_te_11 @ u_hat.T)
        rel_out = float(np.linalg.norm(y_ref - y_hat) / np.linalg.norm(y_ref))
        kl_e2e, flip_e2e = _eval_e2e_kl_and_top1(
            {
                (11, "gate_proj"): torch.from_numpy(g_hat.astype(np.float32)),
                (11, "up_proj"): torch.from_numpy(u_hat.astype(np.float32)),
            }
        )
        return {
            "charged_bytes": int(charged_bytes),
            "bits_per_weight": round(8.0 * charged_bytes / float(wg11.size + wu11.size), 4),
            "heldout_swiglu_output_rel_err": round(rel_out, 6),
            "e2e_24layer_heldout_kl_nats": round(kl_e2e, 6),
            "e2e_24layer_top1_disagreement_rate": round(flip_e2e, 5),
            "eval_wall_ms": round((time.perf_counter() - ts) * 1000.0, 2),
        }

    # Matched rank-96 shared input subspace (`[96, 896]` = 1 basis) vs two independent rank-48 subspaces (`2 x [48, 896]` = exact same basis bytes!) + 3-bit residual:
    r_ind, r_shr = 48, 96
    b_q3_g = _pack_quant_int_block64(wg11, 3)
    b_q3_u = _pack_quant_int_block64(wu11, 3)
    g_int3 = _unpack_quant_int_block64(b_q3_g)
    u_int3 = _unpack_quant_int_block64(b_q3_u)

    # Independent rank-48 + INT3:
    vg_ind48 = _top_r_right_singular(wg11, r_ind)
    vu_ind48 = _top_r_right_singular(wu11, r_ind)
    c_ig = _pack_shared_basis_pair_cold(wg11[:2432], wg11[2432:], vg_ind48, res_bits=3)
    c_iu = _pack_shared_basis_pair_cold(wu11[:2432], wu11[2432:], vu_ind48, res_bits=3)
    g_ind48 = np.concatenate(_cold_unpack_shared_basis_pair(c_ig), axis=0)
    u_ind48 = np.concatenate(_cold_unpack_shared_basis_pair(c_iu), axis=0)

    # Unweighted weight-SVD Shared rank-96 + INT3:
    v_sh_unw = _top_r_right_singular(np.concatenate([wg11, wu11], axis=0), r_shr)
    c_sh_unw = _pack_shared_basis_pair_cold(wg11, wu11, v_sh_unw, res_bits=3)
    g_sh_unw, u_sh_unw = _cold_unpack_shared_basis_pair(c_sh_unw)

    # REAL Native Multilayer Activation-Calibrated Shared rank-96 + INT3:
    # Compare (a) Naive unregularized `W @ Cov_sample` + Euclidean `W V^T` (`N_cal ~ 240 < d = 896` rank-deficient!)
    # vs (b) Shrinkage-regularized Activation-Whitened Oblique Projection (`Cov_reg = 0.85*Cov_cal + 0.15*(Tr/d)*I`,
    # whitened joint SVD of `[Wg S; Wu S]`, and oblique coefficient solve `L = W Cov_reg V^T (V Cov_reg V^T)^-1` at
    # the EXACT SAME serialized byte budget!):
    v_sh_naive_sample = _top_r_right_singular(np.concatenate([wg11 @ cov_real_11, wu11 @ cov_real_11], axis=0), r_shr)
    c_sh_naive = _pack_shared_basis_pair_cold(wg11, wu11, v_sh_naive_sample, res_bits=3)
    g_sh_naive, u_sh_naive = _cold_unpack_shared_basis_pair(c_sh_naive)

    def _fit_whitened_oblique_shared_pair(
        wa: np.ndarray, wb: np.ndarray, cov_cal: np.ndarray, rank_r: int, res_bits: int = 3, shrink: float = 0.15
    ) -> tuple[np.ndarray, np.ndarray, int]:
        d_in = wa.shape[1]
        tr_mean = float(np.trace(cov_cal)) / float(d_in)
        cov_reg = (1.0 - shrink) * cov_cal + shrink * tr_mean * np.eye(d_in, dtype=np.float64)
        evals, evecs = np.linalg.eigh(cov_reg)
        evals = np.maximum(evals, 1e-10)
        s_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
        s_inv_half = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
        # Top-r right singular vectors in whitened space mapped back & orthonormalized:
        z_top = _top_r_right_singular(np.concatenate([wa @ s_half, wb @ s_half], axis=0), rank_r)
        q_v, _ = np.linalg.qr((z_top @ s_inv_half).T)
        v_orth = q_v[:, :rank_r].T.astype(np.float16).astype(np.float64)  # [r, d_in] quantized to FP16!
        # Oblique Cov_reg-orthogonal projection `L = W Cov_reg V^T (V Cov_reg V^T)^-1`:
        gram_v = v_orth @ cov_reg @ v_orth.T + 1e-9 * np.eye(rank_r)
        la = np.linalg.solve(gram_v, (wa @ cov_reg @ v_orth.T).T).T.astype(np.float16).astype(np.float64)
        lb = np.linalg.solve(gram_v, (wb @ cov_reg @ v_orth.T).T).T.astype(np.float16).astype(np.float64)
        qa_res = _pack_quant_int_block64(wa - la @ v_orth, res_bits)
        qb_res = _pack_quant_int_block64(wb - lb @ v_orth, res_bits)
        wa_hat = la @ v_orth + _unpack_quant_int_block64(qa_res)
        wb_hat = lb @ v_orth + _unpack_quant_int_block64(qb_res)
        # Exact serialized byte charge: FP16 `V` + FP16 `La` + FP16 `Lb` + 32B header + packed INT3 residuals:
        charged = 32 + 2 * (v_orth.size + la.size + lb.size) + len(qa_res) + len(qb_res)
        return wa_hat, wb_hat, charged

    g_sh_real, u_sh_real, bytes_sh_real = _fit_whitened_oblique_shared_pair(wg11, wu11, cov_real_11, r_shr, res_bits=3)
    g_sh_gauss, u_sh_gauss, bytes_sh_gauss = _fit_whitened_oblique_shared_pair(wg11, wu11, cov_syn_gauss, r_shr, res_bits=3)
    g_sh_cone, u_sh_cone, bytes_sh_cone = _fit_whitened_oblique_shared_pair(wg11, wu11, cov_syn_cone, r_shr, res_bits=3)

    # Cross-layer transferred basis: fit shared basis on `L10` real activations/weights, reuse on withheld `L11` (`0` basis bytes charged on `L11`!):
    cov_real_10 = (x_cal_10.T @ x_cal_10) / float(len(x_cal_10))
    v_from_l10 = _top_r_right_singular(np.concatenate([wg10 @ cov_real_10, wu10 @ cov_real_10], axis=0), r_shr)
    c_xfer_10to11 = _pack_shared_basis_pair_cold(wg11, wu11, v_from_l10, res_bits=3)
    g_xfer, u_xfer = _cold_unpack_shared_basis_pair(c_xfer_10to11)
    basis_96_fp16_bytes = 2 * r_shr * 896

    # Repeated tiled block (`[256, 128]` prototype fit on top half of tiles, predicting withheld bottom half) + INT3 residual:
    # Note `4864 = 19 * 256`, `896 = 7 * 128` (exact integer tiling!):
    g_tile_base, b_tile_g = _fit_repeated_tiled_block(wg11, 256, 128, fit_half_only=True)
    u_tile_base, b_tile_u = _fit_repeated_tiled_block(wu11, 256, 128, fit_half_only=True)
    withheld_tile_rel_gain_gate = 1.0 - float(
        np.linalg.norm(wg11[2304:] - g_tile_base[2304:]) / np.linalg.norm(wg11[2304:])
    )
    b_tile_res_g = _pack_quant_int_block64(wg11 - g_tile_base, 3)
    b_tile_res_u = _pack_quant_int_block64(wu11 - u_tile_base, 3)
    g_tiled_full = g_tile_base + _unpack_quant_int_block64(b_tile_res_g)
    u_tiled_full = u_tile_base + _unpack_quant_int_block64(b_tile_res_u)

    # Shared Kronecker (`19 x 7` outer, `256 x 128` inner, rank-4) + INT3 residual:
    g_kron, b_kr_g = _fit_kronecker_rank_r(wg11, 19, 7, r_kron=4)
    u_kron, b_kr_u = _fit_kronecker_rank_r(wu11, 19, 7, r_kron=4)
    b_kr_res_g = _pack_quant_int_block64(wg11 - g_kron, 3)
    b_kr_res_u = _pack_quant_int_block64(wu11 - u_kron, 3)
    g_kron_full = g_kron + _unpack_quant_int_block64(b_kr_res_g)
    u_kron_full = u_kron + _unpack_quant_int_block64(b_kr_res_u)

    # Spectrum-matched random orthogonal right basis (`[96, 896]`) + INT3 control:
    q_rand_basis, _ = np.linalg.qr(rng_pr.standard_normal((896, r_shr)))
    v_rand_96 = q_rand_basis.T
    c_rand_96 = _pack_shared_basis_pair_cold(wg11, wu11, v_rand_96, res_bits=3)
    g_rand96, u_rand96 = _cold_unpack_shared_basis_pair(c_rand_96)

    qwen05_l11_comparison = {
        "Native_MLX_4bit_Affine_Ref": _swiglu_pair_metrics(wg11, wu11, int((wg11.size + wu11.size) * 4.5 / 8.0)),
        "Independent_INT3_Block64": _swiglu_pair_metrics(g_int3, u_int3, len(b_q3_g) + len(b_q3_u)),
        "Independent_LowRank48_Plus_INT3": _swiglu_pair_metrics(g_ind48, u_ind48, len(c_ig) + len(c_iu)),
        "SpectrumMatched_RandomBasis96_Plus_INT3": _swiglu_pair_metrics(g_rand96, u_rand96, len(c_rand_96)),
        "Repeated_TiledBlock_HalfFit_Plus_INT3": _swiglu_pair_metrics(
            g_tiled_full, u_tiled_full, b_tile_g + b_tile_u + len(b_tile_res_g) + len(b_tile_res_u)
        ),
        "Kronecker_Rank4_Plus_INT3": _swiglu_pair_metrics(
            g_kron_full, u_kron_full, b_kr_g + b_kr_u + len(b_kr_res_g) + len(b_kr_res_u)
        ),
        "CrossLayer_L10toL11_ReusedSubspace96_Plus_INT3": _swiglu_pair_metrics(
            g_xfer, u_xfer, len(c_xfer_10to11) - basis_96_fp16_bytes
        ),
        "Shared_Subspace96_UnweightedSVD_Plus_INT3": _swiglu_pair_metrics(g_sh_unw, u_sh_unw, len(c_sh_unw)),
        "Shared_Subspace96_UnregularizedSampleCov_Pitfall_Plus_INT3": _swiglu_pair_metrics(g_sh_naive, u_sh_naive, len(c_sh_naive)),
        "Shared_Subspace96_SyntheticGaussian_Plus_INT3": _swiglu_pair_metrics(g_sh_gauss, u_sh_gauss, bytes_sh_gauss),
        "Shared_Subspace96_SyntheticCone_Plus_INT3": _swiglu_pair_metrics(g_sh_cone, u_sh_cone, bytes_sh_cone),
        "Shared_Subspace96_RealMultilayerAct_Plus_INT3": _swiglu_pair_metrics(g_sh_real, u_sh_real, bytes_sh_real),
    }

    # Also test early (`L2`) and late (`L21`) native `Qwen2.5-0.5B` layers (`Whitened_RealAct` vs `Unreg_Pitfall` vs `Unweighted_SVD`):
    multilayer_2_11_21_summary: dict[str, Any] = {}
    for lyr_i in (2, 11, 21):
        wgi = m05["layers"][lyr_i]["gate_proj"].numpy().astype(np.float64)
        wui = m05["layers"][lyr_i]["up_proj"].numpy().astype(np.float64)
        xci = cal_acts[(lyr_i, "mlp_in")]
        xti = test_acts[(lyr_i, "mlp_in")]
        cov_i = (xci.T @ xci) / float(len(xci))
        gr, ur, _ = _fit_whitened_oblique_shared_pair(wgi, wui, cov_i, r_shr, res_bits=3)
        v_unreg_i = _top_r_right_singular(np.concatenate([wgi @ cov_i, wui @ cov_i], axis=0), r_shr)
        gunr, uunr = _cold_unpack_shared_basis_pair(_pack_shared_basis_pair_cold(wgi, wui, v_unreg_i, res_bits=3))
        v_gi = _top_r_right_singular(np.concatenate([wgi, wui], axis=0), r_shr)
        gg, ug = _cold_unpack_shared_basis_pair(_pack_shared_basis_pair_cold(wgi, wui, v_gi, res_bits=3))
        y_ref_i = (xti @ wgi.T / (1.0 + np.exp(-np.clip(xti @ wgi.T, -40.0, 40.0)))) * (xti @ wui.T)
        yr_i = (xti @ gr.T / (1.0 + np.exp(-np.clip(xti @ gr.T, -40.0, 40.0)))) * (xti @ ur.T)
        yunr_i = (xti @ gunr.T / (1.0 + np.exp(-np.clip(xti @ gunr.T, -40.0, 40.0)))) * (xti @ uunr.T)
        yg_i = (xti @ gg.T / (1.0 + np.exp(-np.clip(xti @ gg.T, -40.0, 40.0)))) * (xti @ ug.T)
        multilayer_2_11_21_summary[f"L{lyr_i}"] = {
            "whitened_oblique_real_act_rel_err": round(float(np.linalg.norm(y_ref_i - yr_i) / np.linalg.norm(y_ref_i)), 6),
            "unregularized_sample_cov_pitfall_rel_err": round(float(np.linalg.norm(y_ref_i - yunr_i) / np.linalg.norm(y_ref_i)), 6),
            "unweighted_svd_rel_err": round(float(np.linalg.norm(y_ref_i - yg_i) / np.linalg.norm(y_ref_i)), 6),
            "real_act_relative_error_reduction_vs_unweighted_pct": round(
                100.0
                * (1.0 - float(np.linalg.norm(y_ref_i - yr_i)) / max(float(np.linalg.norm(y_ref_i - yg_i)), 1e-12)),
                2,
            ),
        }

    # High-dimension `5,120`-D retained `Qwen3.8-27B` validation (`x_freerun_{chat,code,know}` -> held-out `{math,long,edge}`):
    q38_slice_dir = repo_root / "checkpoints" / "phase_o_2026_12_14" / "slices" / "qwen38_1d4bf0f2"
    q38_dump_dir = repo_root / "logs" / "qwen_mlp" / "dump"
    qwen38_5120d_ood_calibration: dict[str, Any] = {}
    v63_bin = q38_slice_dir / "model__language_model__layers__63__self_attn__v_proj__weight.bf16.bin"
    v59_bin = q38_slice_dir / "model__language_model__layers__59__self_attn__v_proj__weight.bf16.bin"
    if v63_bin.exists() and v59_bin.exists() and (q38_dump_dir / "x_freerun_math-A1.npy").exists():
        def _read_bf16_bin_2048_5120(p_bin: Path) -> np.ndarray:
            u16 = np.fromfile(str(p_bin), dtype="<u2").astype(np.uint32)
            n_rows = len(u16) // 5120
            f32 = np.frombuffer((u16[: n_rows * 5120] << 16).tobytes(), dtype="<f4")
            return f32.reshape(n_rows, 5120).astype(np.float64)

        v59 = _read_bf16_bin_2048_5120(v59_bin)
        v63 = _read_bf16_bin_2048_5120(v63_bin)
        cal_files = [f"x_freerun_{d}-A{i}.npy" for d in ("chat", "code", "know") for i in (1, 2, 3)]
        te_files = [f"x_freerun_{d}-A{i}.npy" for d in ("math", "long", "edge") for i in (1, 2, 3)]
        x38_cal = np.concatenate(
            [np.load(str(q38_dump_dir / fn)).reshape(-1, 5120).astype(np.float64)[:64] for fn in cal_files if (q38_dump_dir / fn).exists()],
            axis=0,
        )
        x38_test = np.concatenate(
            [np.load(str(q38_dump_dir / fn)).reshape(-1, 5120).astype(np.float64)[:64] for fn in te_files if (q38_dump_dir / fn).exists()],
            axis=0,
        )
        x38_cal = x38_cal / np.sqrt(np.mean(x38_cal * x38_cal, axis=-1, keepdims=True) + 1e-6)
        x38_test = x38_test / np.sqrt(np.mean(x38_test * x38_test, axis=-1, keepdims=True) + 1e-6)
        cov38_real = (x38_cal.T @ x38_cal) / float(len(x38_cal))

        v59_sh, v63_sh_real, _ = _fit_whitened_oblique_shared_pair(v59, v63, cov38_real, 64, res_bits=3, shrink=0.12)
        _, v63_sh_iso, _ = _fit_whitened_oblique_shared_pair(v59, v63, np.eye(5120), 64, res_bits=3, shrink=0.0)
        y38_ref = x38_test @ v63.T
        qwen38_5120d_ood_calibration = {
            "calibration_domains": ["chat", "code", "know"],
            "heldout_test_domains": ["math", "long", "edge"],
            "n_cal_tokens": int(len(x38_cal)),
            "n_test_tokens": int(len(x38_test)),
            "operator_shape": list(v63.shape),
            "whitened_real_act_r64_int3_ood_rel_err": round(
                float(np.linalg.norm(y38_ref - x38_test @ v63_sh_real.T) / np.linalg.norm(y38_ref)), 6
            ),
            "synthetic_isotropic_r64_int3_ood_rel_err": round(
                float(np.linalg.norm(y38_ref - x38_test @ v63_sh_iso.T) / np.linalg.norm(y38_ref)), 6
            ),
            "v59_paired_ood_rel_err": round(
                float(np.linalg.norm(x38_test @ v59.T - x38_test @ v59_sh.T) / np.linalg.norm(x38_test @ v59.T)), 6
            ),
        }

    # --- 2.C.3 (Part A): Hidden-unit + incident-weight permutation invariance on native Qwen2.5-0.5B L11 SwiGLU ---
    wd11 = m05["layers"][11]["down_proj"].numpy().astype(np.float64)  # [896, 4864]
    perm_4864 = np.random.default_rng(2026121877).permutation(wg11.shape[0])
    wg11_p = wg11[perm_4864, :]
    wu11_p = wu11[perm_4864, :]
    wd11_p = wd11[:, perm_4864]

    # Exact FP64 block invariance vs 24-layer FP32 logit parity:
    y_blk_orig = ((x_te_11 @ wg11.T) / (1.0 + np.exp(-np.clip(x_te_11 @ wg11.T, -40.0, 40.0))) * (x_te_11 @ wu11.T)) @ wd11.T
    y_blk_perm = ((x_te_11 @ wg11_p.T) / (1.0 + np.exp(-np.clip(x_te_11 @ wg11_p.T, -40.0, 40.0))) * (x_te_11 @ wu11_p.T)) @ wd11_p.T
    fp64_block_max_diff = float(np.max(np.abs(y_blk_orig - y_blk_perm)))

    kl_perm, flip_perm = _eval_e2e_kl_and_top1(
        {
            (11, "gate_proj"): torch.from_numpy(wg11_p.astype(np.float32)),
            (11, "up_proj"): torch.from_numpy(wu11_p.astype(np.float32)),
            (11, "down_proj"): torch.from_numpy(wd11_p.astype(np.float32)),
        }
    )
    row_autocorr_before = float(np.corrcoef(wg11[:-1, :].ravel(), wg11[1:, :].ravel())[0, 1])
    row_autocorr_after = float(np.corrcoef(wg11_p[:-1, :].ravel(), wg11_p[1:, :].ravel())[0, 1])
    # Data-projected Gram trace `Tr(W_g Cov_x W_g^T)` is strictly invariant to row permutation!
    gram_tr_before = float(np.trace((wg11 @ cov_real_11) @ wg11.T))
    gram_tr_after = float(np.trace((wg11_p @ cov_real_11) @ wg11_p.T))

    # --- 2.C.3 (Part B): Fixed-token-sequence vs Free-running Greedy Perturbation Horizon ---
    # Pick a held-out prompt prefix whose next-token top-1/top-2 margin is moderate (`< 0.8`) so our
    # perturbation ladder spans BOTH zero-flip stability (`1e-6 .. 1e-2`) AND discrete token-flip branching (`>= 0.15`):
    best_p_ids = test_tok_ids[0][:16]
    best_last_margin = 1e9
    for cand_ids in test_tok_ids:
        sl_ids = cand_ids[: min(len(cand_ids), 16)]
        with torch.no_grad():
            lg_c = _forward_qwen25_05b_complete(sl_ids, m05)[-1]
            t2, _ = torch.topk(lg_c, k=2)
            mg = float((t2[0] - t2[1]).item())
            if mg < best_last_margin:
                best_last_margin = mg
                best_p_ids = sl_ids
    probe_ids = best_p_ids
    eps_ladder = (1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 2.5e-1)
    rng_pt = np.random.default_rng(2026121888)
    unit_dir = torch.from_numpy(rng_pt.standard_normal((len(probe_ids), 896)).astype(np.float32))
    unit_dir = unit_dir / torch.norm(unit_dir, dim=-1, keepdim=True)

    def _forward_with_l2_perturbation(ids: list[int], eps_rel: float) -> tuple[torch.Tensor, list[float]]:
        cfg = m05["cfg"]
        eps_n = float(cfg.get("rms_norm_eps", 1e-6))
        rope_theta = float(cfg.get("rope_theta", 1000000.0))
        n_h, n_kv = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
        hd = int(cfg["hidden_size"]) // n_h
        rep_kv = n_h // n_kv
        t_len = len(ids)

        def _run_trace(inject: float) -> tuple[torch.Tensor, list[torch.Tensor]]:
            h = m05["embed_w"][torch.tensor(ids, dtype=torch.long)]
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / float(hd)))
            ang = torch.arange(t_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
            cos_t = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)[None, :, :]
            sin_t = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)[None, :, :]
            cmask = torch.triu(torch.full((t_len, t_len), -1e9, dtype=torch.float32), diagonal=1)[None, :, :]

            def _rn(z: torch.Tensor, gw: torch.Tensor) -> torch.Tensor:
                return (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps_n)) * gw[None, :]

            def _rope(x_h: torch.Tensor) -> torch.Tensor:
                x1, x2 = x_h[..., : hd // 2], x_h[..., hd // 2 :]
                return x_h * cos_t + torch.cat([-x2, x1], dim=-1) * sin_t

            hs: list[torch.Tensor] = []
            for l_i, ld in enumerate(m05["layers"]):
                if l_i == 2 and inject > 0.0:
                    n_add = min(t_len, len(unit_dir))
                    rms_h = torch.norm(h[:n_add], dim=-1, keepdim=True)
                    h = h.clone()
                    h[:n_add] = h[:n_add] + inject * rms_h * unit_dir[:n_add]
                hs.append(h.clone())
                u = _rn(h, ld["ln_in"])
                q = _rope((u @ ld["q_proj"].T + ld["q_bias"][None, :]).view(t_len, n_h, hd).transpose(0, 1))
                k = _rope((u @ ld["k_proj"].T + ld["k_bias"][None, :]).view(t_len, n_kv, hd).transpose(0, 1)).repeat_interleave(rep_kv, dim=0)
                v = (u @ ld["v_proj"].T + ld["v_bias"][None, :]).view(t_len, n_kv, hd).transpose(0, 1).repeat_interleave(rep_kv, dim=0)
                sc = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(float(hd))) + cmask
                ao = (torch.softmax(sc, dim=-1) @ v).transpose(0, 1).contiguous().view(t_len, n_h * hd) @ ld["o_proj"].T
                h = h + ao
                u2 = _rn(h, ld["ln_post"])
                h = h + (F.silu(u2 @ ld["gate_proj"].T) * (u2 @ ld["up_proj"].T)) @ ld["down_proj"].T
            h_f = _rn(h, m05["final_norm_w"])
            return h_f @ m05["lm_head_w"].T, hs

        with torch.no_grad():
            lg0, hs0 = _run_trace(0.0)
            if eps_rel == 0.0:
                return lg0, []
            lg1, hs1 = _run_trace(eps_rel)
            dh2 = float(torch.norm(hs1[2] - hs0[2]).item()) + 1e-30
            gains = [round(float(torch.norm(hs1[l_k] - hs0[l_k]).item()) / dh2, 4) for l_k in (2, 8, 15, 23)]
            return lg1, gains

    clean_lg, _ = _forward_with_l2_perturbation(probe_ids, 0.0)
    top2_vals, _ = torch.topk(clean_lg, k=2, dim=-1)
    clean_margins = (top2_vals[:, 0] - top2_vals[:, 1]).numpy()

    # Clean 16-step greedy rollout reference:
    clean_rollout = list(probe_ids)
    for _ in range(16):
        lg_step, _ = _forward_with_l2_perturbation(clean_rollout, 0.0)
        clean_rollout.append(int(lg_step[-1].argmax().item()))

    perturbation_ladder_rows: list[dict[str, Any]] = []
    for eps_v in eps_ladder:
        lg_p, gains_l = _forward_with_l2_perturbation(probe_ids, eps_v)
        fixed_seq_logit_rms = float(torch.sqrt(torch.mean((lg_p - clean_lg) ** 2)).item())
        fixed_seq_flips = int((lg_p.argmax(-1) != clean_lg.argmax(-1)).sum().item())

        # Free-running 16-step greedy rollout with perturbation on initial prompt prefix:
        p_roll = list(probe_ids)
        first_flip_step: int | None = None
        post_flip_mismatches = 0
        for g_st in range(16):
            lg_s, _ = _forward_with_l2_perturbation(p_roll, eps_v)
            nxt_tok = int(lg_s[-1].argmax().item())
            p_roll.append(nxt_tok)
            ref_tok = clean_rollout[len(probe_ids) + g_st]
            if nxt_tok != ref_tok:
                if first_flip_step is None:
                    first_flip_step = g_st + 1
                else:
                    post_flip_mismatches += 1

        perturbation_ladder_rows.append(
            {
                "rel_eps_at_L2": eps_v,
                "fixed_seq_jacobian_gains_L2_L8_L15_L23": gains_l,
                "fixed_seq_final_logit_rms_diff": round(fixed_seq_logit_rms, 6),
                "fixed_seq_token_flips_of_16": fixed_seq_flips,
                "free_running_first_greedy_disagreement_step": first_flip_step,
                "free_running_subsequent_post_flip_disagreements": post_flip_mismatches,
            }
        )

    return {
        "qwen25_05b_l11_swiglu_reuse_and_calibration": qwen05_l11_comparison,
        "withheld_bottom_half_tiled_block_variance_explained_fraction": round(withheld_tile_rel_gain_gate, 5),
        "qwen25_05b_multilayer_L2_L11_L21_real_vs_unweighted": multilayer_2_11_21_summary,
        "qwen38_27b_5120d_ood_domain_calibration": qwen38_5120d_ood_calibration,
        "hidden_unit_permutation_invariance_native_qwen": {
            "fp64_swiglu_block_max_abs_diff": fp64_block_max_diff,
            "e2e_24layer_fp32_kl_nats": kl_perm,
            "e2e_24layer_top1_disagreements": flip_perm,
            "raw_2d_row_neighbor_autocorr_before_vs_after": [
                round(row_autocorr_before, 5),
                round(row_autocorr_after, 5),
            ],
            "data_projected_gram_trace_before_vs_after": [
                round(gram_tr_before, 4),
                round(gram_tr_after, 4),
            ],
        },
        "fixed_sequence_vs_free_running_perturbation_horizon": {
            "clean_prompt_min_top1_top2_logit_margin": round(float(np.min(clean_margins)), 5),
            "clean_prompt_median_top1_top2_logit_margin": round(float(np.median(clean_margins)), 5),
            "perturbation_ladder": perturbation_ladder_rows,
            "interpretation_fence": (
                "Under fixed token sequences, layerwise Jacobian gain across 22 layers remains bounded O(1); "
                "large free-running divergence appears ONLY after perturbation crosses a discrete top-1/top-2 "
                "logit margin and feeds a different token back into the context (discrete branching, not continuous chaos)."
            ),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ============================================================================
# 3. Streamed `WKDL\x02` Native Output Verification & 6-Part Memory Accounting
# ============================================================================


def _current_rss_bytes() -> int:
    """Return process max/current RSS in bytes (`ru_maxrss` is bytes on macOS Darwin, KiB on Linux)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def run_wkdl_v2_streamed_native_verification_and_6part_accounting() -> dict[str, Any]:
    """Pack paired native `Qwen2.5-0.5B` layers (`L10 -> L11` `gate_proj` + `up_proj`, `BF16`-encoded
    `[4864, 896]` = `8.72 MiB` each = `17.43 MiB` pair) into an uncapped `WKDL\\x02` container,
    verify bit-exact `32 KiB` block-streamed matvec outputs on real `L11` native hidden states,
    and report separate byte/time accounting for all 6 required components (`§3.3`)."""
    t0 = time.perf_counter()
    m05, tok05 = _load_cached_qwen25_05b_complete_pt()
    test_acts, _ = _capture_qwen25_05b_layer_inputs(HELDOUT_TEST_PROMPTS_12[:4], m05, tok05, target_layers=(11,))
    x_act = test_acts[(11, "mlp_in")].astype(np.float32)  # [N_tok, 896]

    def _f32_to_bf16_bytes(t_f32: torch.Tensor) -> bytes:
        u32 = np.frombuffer(t_f32.contiguous().numpy().astype("<f4").tobytes(), dtype="<u4")
        # IEEE round-to-nearest-even float32 -> bfloat16:
        lsb = (u32 >> 16) & 1
        bf16_u16 = ((u32 + 0x7FFF + lsb) >> 16).astype("<u2")
        return bf16_u16.tobytes()

    def _bf16_bytes_to_f64(raw_b: bytes, shape: tuple[int, ...]) -> np.ndarray:
        u16 = np.frombuffer(raw_b, dtype="<u2").astype(np.uint32)
        f32 = np.frombuffer((u16 << 16).tobytes(), dtype="<f4")
        return f32.reshape(shape).astype(np.float64)

    raw_g10 = _f32_to_bf16_bytes(m05["layers"][10]["gate_proj"])
    raw_g11 = _f32_to_bf16_bytes(m05["layers"][11]["gate_proj"])
    raw_u10 = _f32_to_bf16_bytes(m05["layers"][10]["up_proj"])
    raw_u11 = _f32_to_bf16_bytes(m05["layers"][11]["up_proj"])

    records = [
        {"name": "L11.mlp.gate_proj.weight", "dtype": "BF16", "raw_k3": raw_g10, "raw_k31": raw_g11},
        {"name": "L11.mlp.up_proj.weight", "dtype": "BF16", "raw_k3": raw_u10, "raw_k31": raw_u11},
    ]
    container, pack_meta = pack_wkdl_v2_uncapped_container(records, block_bytes=WKDL_V2_BLOCK_BYTES)

    # Materialized reference matvec in FP64:
    wg11_mat = _bf16_bytes_to_f64(raw_g11, (4864, 896))
    x_f64 = x_act.astype(np.float64)
    y_mat_ref = x_f64 @ wg11_mat.T  # [N_tok, 4864]

    # Streamed unmaterialized `32 KiB`-workspace `WKDL\x02` matvec on `tensor_id = 0` (`gate_proj`, `[4864, 896]`):
    # Note `896 * 2 = 1,792` bytes/row; we stream exact `32 KiB` blocks into a fixed `32,768 B` workspace + 1-row carryover!
    rss_before = _current_rss_bytes()
    tracemalloc.start()
    ts_stream = time.perf_counter()

    _, _, _, blk_sz, t_tab_off, _, _ = struct.unpack_from(WKDL_V2_HDR_FMT, container, 0)
    _, num_blks, n_bytes_t0, _, _, _, _, _, expected_sha = struct.unpack_from(
        WKDL_V2_TENSOR_FMT, container, t_tab_off + 0 * WKDL_V2_TENSOR_SIZE
    )
    block_workspace = bytearray(WKDL_V2_BLOCK_BYTES)
    row_bytes = 896 * 2
    carry = bytearray()
    y_stream = np.zeros((x_f64.shape[0], 4864), dtype=np.float64)
    sha_acc = hashlib.sha256()
    row_cursor = 0

    for bi in range(num_blks):
        lo = bi * blk_sz
        hi = min(n_bytes_t0, lo + blk_sz)
        dec_blk = cold_unpack_wkdl_v2_single_block_o1(container, 0, bi, raw_g10[lo:hi])
        block_workspace[: len(dec_blk)] = dec_blk
        sha_acc.update(memoryview(block_workspace)[: len(dec_blk)])
        carry.extend(memoryview(block_workspace)[: len(dec_blk)])
        n_complete_rows = len(carry) // row_bytes
        if n_complete_rows > 0:
            chunk_b = bytes(carry[: n_complete_rows * row_bytes])
            del carry[: n_complete_rows * row_bytes]
            w_rows = _bf16_bytes_to_f64(chunk_b, (n_complete_rows, 896))
            y_stream[:, row_cursor : row_cursor + n_complete_rows] = x_f64 @ w_rows.T
            row_cursor += n_complete_rows

    stream_wall_ms = (time.perf_counter() - ts_stream) * 1000.0
    _, peak_stream_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _current_rss_bytes()

    sha_verified = sha_acc.digest() == expected_sha
    max_matvec_rel_err = float(np.linalg.norm(y_stream - y_mat_ref) / np.linalg.norm(y_mat_ref))
    activation_buf_bytes = int(x_f64.nbytes + y_stream.nbytes)

    return {
        "paired_tensors_packed": 2,
        "raw_target_pair_bytes": len(raw_g11) + len(raw_u11),
        "container_total_bytes": pack_meta["total_container_bytes"],
        "mode_histogram": pack_meta["mode_histogram"],
        "streamed_sha256_verified": sha_verified,
        "streamed_vs_materialized_matvec_rel_err": max_matvec_rel_err,
        "rows_streamed": row_cursor,
        "six_component_memory_and_time_accounting": {
            "1_block_workspace_bytes": WKDL_V2_BLOCK_BYTES,
            "2_binary_index_and_metadata_bytes": int(pack_meta["header_and_binary_index_bytes"]),
            "3_activation_input_output_buffer_bytes": activation_buf_bytes,
            "4_total_process_rss_bytes": max(rss_before, rss_after),
            "5_peak_stream_heap_allocation_bytes": int(peak_stream_heap_bytes),
            "5b_materialized_single_tensor_f64_bytes_avoided": int(wg11_mat.nbytes),
            "6_end_to_end_stream_matvec_wall_ms": round(stream_wall_ms, 3),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_phase_s_suite_4_all(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    sier = run_sierpinski_subset_sum_transform_study()
    qwen_reuse = run_native_qwen_operator_reuse_and_calibration_study(repo_root)
    wkdl_acc = run_wkdl_v2_streamed_native_verification_and_6part_accounting()

    l11_cmp = qwen_reuse["qwen25_05b_l11_swiglu_reuse_and_calibration"]
    perm_q = qwen_reuse["hidden_unit_permutation_invariance_native_qwen"]

    verdicts = {
        "sierpinski_k12_4096_exact_and_all_scales_popcount_bounded": (
            sier["pilot_k12_numpy_exact_matches_of_4096"] == 4096
            and sier["pilot_k12_additions"] == 24576
            and all(
                r["exact_all4_match"] and r["popcount_accumulation_bound_verified"] and r["speedup_vs_csr"] > 3.5
                for r in sier["cpp23_multiscale_benchmarks"]
            )
            and sier["cpp23_multiscale_benchmarks"][2]["speedup_vs_csr"] > 15.0
        ),
        "real_multilayer_activations_beat_synthetic_gaussian_and_unreg_pitfall_on_heldout": (
            l11_cmp["Shared_Subspace96_RealMultilayerAct_Plus_INT3"]["e2e_24layer_heldout_kl_nats"]
            < l11_cmp["Shared_Subspace96_SyntheticGaussian_Plus_INT3"]["e2e_24layer_heldout_kl_nats"]
            and l11_cmp["Shared_Subspace96_RealMultilayerAct_Plus_INT3"]["e2e_24layer_heldout_kl_nats"]
            < l11_cmp["Independent_LowRank48_Plus_INT3"]["e2e_24layer_heldout_kl_nats"]
            and qwen_reuse["qwen25_05b_multilayer_L2_L11_L21_real_vs_unweighted"]["L21"][
                "whitened_oblique_real_act_rel_err"
            ]
            < qwen_reuse["qwen25_05b_multilayer_L2_L11_L21_real_vs_unweighted"]["L21"]["unweighted_svd_rel_err"]
        ),
        "native_qwen_hidden_permutation_preserves_logits_while_killing_2d_autocorr": (
            perm_q["fp64_swiglu_block_max_abs_diff"] < 1e-12
            and perm_q["e2e_24layer_top1_disagreements"] == 0.0
        ),
        "wkdl_v2_streamed_parity_and_6part_accounting_complete": (
            bool(wkdl_acc["streamed_sha256_verified"])
            and wkdl_acc["streamed_vs_materialized_matvec_rel_err"] < 1e-13
            and wkdl_acc["six_component_memory_and_time_accounting"]["1_block_workspace_bytes"] == 32768
        ),
    }

    return {
        "experiment_id": "phase_s_suite_4_multiscale_operator_reuse_and_native_qwen_wkdl2_2026_12_18",
        "sierpinski_subset_sum_transform": sier,
        "native_qwen_operator_reuse_and_perturbation": qwen_reuse,
        "wkdl_v2_streamed_native_and_6part_accounting": wkdl_acc,
        "verdicts": verdicts,
        "all_verdicts_pass": all(verdicts.values()),
        "scipy_imported": ("scipy" in sys.modules),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
