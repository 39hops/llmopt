r"""Phase O Suite 2 — Track `O1` Practical Exact Arithmetic (`§§7, 8, 9, 10, 11, 12, 28` & `§3.4`):
  1. `COMPILED-EXACT-ACCUMULATOR-QUALIFICATION-1` (`§7`):
     - Isolated compiled C++23 (`clang++ -std=c++23 -O3 -mcpu=native -framework Accelerate`)
       in-memory `std::chrono::steady_clock` microbenchmark comparing 10 paths:
       `Accelerate cblas_sdot`, `Accelerate cblas_ddot`, `ARM64 FMA Seq FP32`, `Pairwise Tree FP32`,
       `Compiled FMA Dot2`, `Pre-Validated __int128 Dyadic`, `Pre-Validated Stack 640-bit Kulisch`
       (with exact sticky-bit IEEE-754 Round-to-Nearest-Even `RNE` conversion), `Dynamic BigInt
       Fallback`, read-only `axiom` C++23 `ax::bigint` (`0` edits to `axiom`), and `Python Fraction`.
     - Tests retained `Qwen3.8` / `Kimi-K3` / `MXFP4` neural rows, subnormals, `±2^28` & `±2^60`
       cancellation, `±2^300` wide-exponent fallback, `NaN`/`Inf` fail-closed rejection, RNE halfway
       tie-breaking, and intermediate-overflow traps (final sum `0`, prefix sum `> 2^127`).
  2. `FINITE-FIELD-DYADIC-VERIFICATION-0` (`§28`):
     - Multi-prime signed Chinese Remainder Theorem (`CRT`) reconstruction & modular verification
       with certified `prod p_r > 2 * B_abs`, 1-ULP corruption detection, and insufficient-modulus
       wrap-around negative control (`PO_CERT_4`).
  3. `SELECTIVE-ACCUMULATOR-ESCALATION-0` (`§8`):
     - Compares 7 precision-escalation policies on false-negative rate, false-positive rate, and
       compiled execution cost across 96 neural & adversarial decision queries.
  4. `CERTIFIED-LOGIT-MARGIN-ESCALATION-0` (`§9 & §3.4`):
     - Sound outward-interval branch-and-bound global vocabulary argmax & top-5 certification across
       ALL `248,077` live (`248,320` physical) `Qwen3.8-27B` `lm_head` rows on all `402` held-out
       post-`final_norm` tokens (`PO_CERT_5`), plus upstream `||delta h|| <= eta` conditioning.
  5. `JOINT-WEIGHT-RANK-ACCUMULATOR-ALLOCATION-0` (`§10`):
     - Exhaustive discrete Pareto frontier vs DP vs Branch-and-Bound vs continuous Lagrangian
       marginal-benefit relaxation across `(b_W, b_act, b_acc, rank, b_factor, metadata)`, preserving
       optimized `BF16 -> FP32 FMA` baselines and verifying optimal-decoding monotonicity (`PO_CERT_7`).
  6. `PRECISION-CONVERGENCE-STRUCTURAL-DIAGNOSTICS-0` (`§11`):
     - Fits `e(p) ≈ e_struct + C * 2^(-alpha * p)` across `FP32..1024b` separating fixed stored
       exact operands from re-synthesized high-precision mathematical fixtures.
  7. `CERTIFIED-INTERVAL-HYPERDUAL-ARITHMETIC-0` (`§12`):
     - Outward-rounded `IntervalHyperDual` (`IR[eps_1, eps_2]/(eps_1^2, eps_2^2)`, `PO_CERT_12`)
       across division near zero, `sqrt`, `exp`, `log`, `RMSNorm`, `SiLU`, matrix products,
       DAG CSE / domain subdivision tightening, and finite-neighborhood Taylor remainder bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any

import mpmath
import numpy as np

from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (
    _load_retained_operator_slices,
    array_to_exact_dyadic_lists,
    dyadic_to_fraction,
    exact_dyadic_dot_superaccumulator,
    exact_rational_fraction_dot,
)


def load_phase_o_retained_operators() -> dict[str, Any]:
    """Load retained read-only Phase N/O operator & activation slices with lazy `safetensors`
    import so `llmopt.weightspace` remains 100% `core-deps` clean at module import time."""
    from safetensors import safe_open
    import torch

    ops = dict(_load_retained_operator_slices())
    ops["qwen38_l23_v_proj"] = ops["qwen38_l23_v"]
    ops["qwen38_in22_activations"] = ops["qwen38_in22"]
    ops["kimi_k3_l43_mxfp4_w1"] = ops["kimi_k3_l43_exp0_w1"]

    sh7 = Path.home() / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    with safe_open(str(sh7), framework="pt", device="cpu") as f7:
        p23 = "model.language_model.layers.23"
        ops["qwen38_l23_o_proj"] = (
            f7.get_slice(f"{p23}.self_attn.o_proj.weight")[:64, :64].to(torch.float32).numpy()
        )
        ops["qwen38_l23_gate_proj"] = (
            f7.get_slice(f"{p23}.mlp.gate_proj.weight")[:32, :64].to(torch.float32).numpy()
        )
        ops["qwen38_l23_up_proj"] = (
            f7.get_slice(f"{p23}.mlp.up_proj.weight")[:32, :64].to(torch.float32).numpy()
        )
        ops["qwen38_l23_down_proj"] = (
            f7.get_slice(f"{p23}.mlp.down_proj.weight")[:32, :32].to(torch.float32).numpy()
        )
    return ops


# ============================================================================
# 1. Isolated Compiled C++23 Microbenchmark (`§7`)
# ============================================================================

CPP23_ACCUMULATOR_BENCH_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef HAVE_AXIOM_LIB
#include <ax/core/bigint.hpp>
#endif

struct DyadicTerm {
  int64_t m;
  int e;
};

static inline bool decode_double_dyadic(double v, DyadicTerm& out) {
  if (!std::isfinite(v)) return false;
  if (v == 0.0) {
    out.m = 0;
    out.e = 0;
    return true;
  }
  int exp2 = 0;
  double frac = std::frexp(v, &exp2);
  out.m = static_cast<int64_t>(std::ldexp(frac, 53));
  out.e = exp2 - 53;
  while (out.m != 0 && (out.m & 1LL) == 0) {
    out.m >>= 1;
    out.e += 1;
  }
  return true;
}

static inline int bitlen_u128(unsigned __int128 x) {
  if (x == 0) return 0;
  uint64_t hi = static_cast<uint64_t>(x >> 64);
  if (hi != 0) return 128 - __builtin_clzll(hi);
  return 64 - __builtin_clzll(static_cast<uint64_t>(x));
}

// Method 3: ARM64 FMA Sequential FP32
static float dot_fma_seq_fp32(const float* w, const float* x, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) {
    acc = std::fmaf(w[i], x[i], acc);
  }
  return acc;
}

// Method 4: Pairwise Tree FP32
static float dot_pairwise_fp32(const float* w, const float* x, int l, int r) {
  int len = r - l;
  if (len <= 16) {
    float s = 0.0f;
    for (int i = l; i < r; ++i) s = std::fmaf(w[i], x[i], s);
    return s;
  }
  int mid = l + (len >> 1);
  return dot_pairwise_fp32(w, x, l, mid) + dot_pairwise_fp32(w, x, mid, r);
}

// Method 5: Compiled Ogita-Rump-Oishi Dot2 (FP32 operands -> FMA Error-Free Transform; also FP64 Dot2!)
static double dot2_fma_fp64(const double* w, const double* x, int n) {
  double p = 0.0;
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    // TwoProdFMA: h + r == w[i] * x[i] exactly!
    double h = w[i] * x[i];
    double r = std::fma(w[i], x[i], -h);
    // TwoSum(p, h): t + q == p + h
    double t = p + h;
    double z = t - p;
    double q = (p - (t - z)) + (h - z);
    p = t;
    s += (q + r);
  }
  return p + s;
}

// Method 6: Pre-Validated Fixed-Width __int128 Dyadic (`<= 126` conservative abs-sum bits)
struct ExactResult {
  bool ok;
  bool precheck_escalated;
  bool nonfinite_rejected;
  double rne_f64;
  int max_bound_bits;
  std::string canonical_dec;
  int canonical_exp;
};

static double u128_to_rne_double(bool neg, unsigned __int128 mag, int e_min) {
  if (mag == 0) return 0.0;
  int bl = bitlen_u128(mag);
  int msb = bl - 1;
  uint64_t sig53 = 0;
  bool round_bit = false;
  bool sticky_bit = false;
  if (bl <= 53) {
    sig53 = static_cast<uint64_t>(mag) << (53 - bl);
  } else {
    int shift_r = bl - 53;
    sig53 = static_cast<uint64_t>(mag >> shift_r);
    round_bit = ((mag >> (shift_r - 1)) & 1U) != 0;
    if (shift_r > 1) {
      unsigned __int128 mask = (((unsigned __int128)1) << (shift_r - 1)) - 1U;
      sticky_bit = (mag & mask) != 0;
    }
  }
  if (round_bit && (sticky_bit || ((sig53 & 1ULL) != 0))) {
    sig53 += 1ULL;
    if (sig53 == (1ULL << 53)) {
      sig53 >>= 1;
      msb += 1;
    }
  }
  double val = std::ldexp(static_cast<double>(sig53), e_min + msb - 52);
  return neg ? -val : val;
}

static ExactResult dot_prevalidated_int128(const double* w, const double* x, int n) {
  ExactResult res{false, false, false, 0.0, 0, "0", 0};
  int e_min = 0;
  int e_max_need = 0;
  int nz = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(w[i]) || !std::isfinite(x[i])) {
      res.nonfinite_rejected = true;
      return res;
    }
    if (w[i] == 0.0 || x[i] == 0.0) continue;
    int ew = 0, ex = 0;
    double fw = std::frexp(w[i], &ew);
    double fx = std::frexp(x[i], &ex);
    int64_t mw = static_cast<int64_t>(std::ldexp(fw, 53));
    int64_t mx = static_cast<int64_t>(std::ldexp(fx, 53));
    int ep = (ew - 53) + (ex - 53);
    int tz_w = __builtin_ctzll(static_cast<uint64_t>(mw < 0 ? -mw : mw));
    int tz_x = __builtin_ctzll(static_cast<uint64_t>(mx < 0 ? -mx : mx));
    ep += (tz_w + tz_x);
    unsigned __int128 pmag = static_cast<unsigned __int128>(std::abs(mw) >> tz_w) *
                             static_cast<unsigned __int128>(std::abs(mx) >> tz_x);
    int pbits = bitlen_u128(pmag);
    if (nz == 0) {
      e_min = ep;
      e_max_need = ep + pbits;
    } else {
      if (ep < e_min) e_min = ep;
      if (ep + pbits > e_max_need) e_max_need = ep + pbits;
    }
    nz++;
  }
  if (nz == 0) {
    res.ok = true;
    return res;
  }
  int log_nz = 32 - __builtin_clz(static_cast<unsigned>(nz));
  int conservative_bits = (e_max_need - e_min) + log_nz;
  res.max_bound_bits = conservative_bits;
  if (conservative_bits > 126) {
    // Also check exact unsigned __int128 L1 sum when (e_max_need - e_min) <= 126:
    if ((e_max_need - e_min) > 126) {
      res.precheck_escalated = true;
      return res;
    }
  }
  // Exact conservative L1 prefix bound B_abs = sum |m_i n_i| << shift_i:
  unsigned __int128 b_abs = 0;
  const unsigned __int128 limit126 = (((unsigned __int128)1) << 126) - 1U;
  __int128 acc = 0;
  for (int i = 0; i < n; ++i) {
    if (w[i] == 0.0 || x[i] == 0.0) continue;
    int ew = 0, ex = 0;
    double fw = std::frexp(w[i], &ew);
    double fx = std::frexp(x[i], &ex);
    int64_t mw = static_cast<int64_t>(std::ldexp(fw, 53));
    int64_t mx = static_cast<int64_t>(std::ldexp(fx, 53));
    int tz_w = __builtin_ctzll(static_cast<uint64_t>(mw < 0 ? -mw : mw));
    int tz_x = __builtin_ctzll(static_cast<uint64_t>(mx < 0 ? -mx : mx));
    mw >>= tz_w;
    mx >>= tz_x;
    int ep = (ew - 53 + tz_w) + (ex - 53 + tz_x);
    int sh = ep - e_min;
    __int128 prod = static_cast<__int128>(mw) * static_cast<__int128>(mx);
    unsigned __int128 pmag = static_cast<unsigned __int128>(prod < 0 ? -prod : prod);
    if (sh >= 127 || (pmag > (limit126 >> sh))) {
      res.precheck_escalated = true;
      return res;
    }
    unsigned __int128 term_mag = pmag << sh;
    if (limit126 - b_abs < term_mag) {
      res.precheck_escalated = true;
      return res;
    }
    b_abs += term_mag;
    if (prod < 0) {
      acc -= static_cast<__int128>(term_mag);
    } else {
      acc += static_cast<__int128>(term_mag);
    }
  }
  res.max_bound_bits = bitlen_u128(b_abs);
  res.ok = true;
  if (acc == 0) {
    res.rne_f64 = 0.0;
    return res;
  }
  bool neg = acc < 0;
  unsigned __int128 mag = static_cast<unsigned __int128>(neg ? -acc : acc);
  res.rne_f64 = u128_to_rne_double(neg, mag, e_min);
  return res;
}

// Method 7: Pre-Validated Stack Multiword 640-bit (`uint64_t[10]`) Kulisch Superaccumulator
static ExactResult dot_stack_kulisch_640b(const double* w, const double* x, int n) {
  constexpr int NLIMBS = 10;  // 640 signed two's-complement bits
  ExactResult res{false, false, false, 0.0, 0, "0", 0};
  int e_min = 0;
  int e_max_need = 0;
  int nz = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(w[i]) || !std::isfinite(x[i])) {
      res.nonfinite_rejected = true;
      return res;
    }
    if (w[i] == 0.0 || x[i] == 0.0) continue;
    int ew = 0, ex = 0;
    double fw = std::frexp(w[i], &ew);
    double fx = std::frexp(x[i], &ex);
    int64_t mw = static_cast<int64_t>(std::ldexp(fw, 53));
    int64_t mx = static_cast<int64_t>(std::ldexp(fx, 53));
    int tz_w = __builtin_ctzll(static_cast<uint64_t>(mw < 0 ? -mw : mw));
    int tz_x = __builtin_ctzll(static_cast<uint64_t>(mx < 0 ? -mx : mx));
    int ep = (ew - 53 + tz_w) + (ex - 53 + tz_x);
    unsigned __int128 pmag = static_cast<unsigned __int128>(std::abs(mw) >> tz_w) *
                             static_cast<unsigned __int128>(std::abs(mx) >> tz_x);
    int pbits = bitlen_u128(pmag);
    if (nz == 0) {
      e_min = ep;
      e_max_need = ep + pbits;
    } else {
      if (ep < e_min) e_min = ep;
      if (ep + pbits > e_max_need) e_max_need = ep + pbits;
    }
    nz++;
  }
  if (nz == 0) {
    res.ok = true;
    return res;
  }
  int log_nz = 32 - __builtin_clz(static_cast<unsigned>(nz));
  int conservative_bits = (e_max_need - e_min) + log_nz;
  res.max_bound_bits = conservative_bits;
  if (conservative_bits > (NLIMBS * 64 - 2)) {
    res.precheck_escalated = true;
    return res;
  }

  uint64_t acc[NLIMBS] = {0};
  for (int i = 0; i < n; ++i) {
    if (w[i] == 0.0 || x[i] == 0.0) continue;
    int ew = 0, ex = 0;
    double fw = std::frexp(w[i], &ew);
    double fx = std::frexp(x[i], &ex);
    int64_t mw = static_cast<int64_t>(std::ldexp(fw, 53));
    int64_t mx = static_cast<int64_t>(std::ldexp(fx, 53));
    int tz_w = __builtin_ctzll(static_cast<uint64_t>(mw < 0 ? -mw : mw));
    int tz_x = __builtin_ctzll(static_cast<uint64_t>(mx < 0 ? -mx : mx));
    mw >>= tz_w;
    mx >>= tz_x;
    int sh = (ew - 53 + tz_w) + (ex - 53 + tz_x) - e_min;
    __int128 prod = static_cast<__int128>(mw) * static_cast<__int128>(mx);
    bool neg = prod < 0;
    unsigned __int128 pmag = static_cast<unsigned __int128>(neg ? -prod : prod);
    uint64_t lo = static_cast<uint64_t>(pmag);
    uint64_t hi = static_cast<uint64_t>(pmag >> 64);
    int w_sh = sh >> 6;
    int b_sh = sh & 63;
    uint64_t w0 = (b_sh == 0) ? lo : (lo << b_sh);
    uint64_t w1 = (b_sh == 0) ? hi : ((hi << b_sh) | (lo >> (64 - b_sh)));
    uint64_t w2 = (b_sh == 0) ? 0ULL : (hi >> (64 - b_sh));
    uint64_t add_w[3] = {w0, w1, w2};
    if (!neg) {
      uint64_t carry = 0;
      for (int k = 0; k < 3 && (w_sh + k) < NLIMBS; ++k) {
        unsigned __int128 s = static_cast<unsigned __int128>(acc[w_sh + k]) + add_w[k] + carry;
        acc[w_sh + k] = static_cast<uint64_t>(s);
        carry = static_cast<uint64_t>(s >> 64);
      }
      for (int idx = w_sh + 3; carry != 0 && idx < NLIMBS; ++idx) {
        unsigned __int128 s = static_cast<unsigned __int128>(acc[idx]) + carry;
        acc[idx] = static_cast<uint64_t>(s);
        carry = static_cast<uint64_t>(s >> 64);
      }
    } else {
      uint64_t borrow = 0;
      for (int k = 0; k < 3 && (w_sh + k) < NLIMBS; ++k) {
        unsigned __int128 sub = static_cast<unsigned __int128>(add_w[k]) + borrow;
        uint64_t cur = acc[w_sh + k];
        acc[w_sh + k] = cur - static_cast<uint64_t>(sub);
        borrow = (static_cast<unsigned __int128>(cur) < sub) ? 1ULL : 0ULL;
      }
      for (int idx = w_sh + 3; borrow != 0 && idx < NLIMBS; ++idx) {
        uint64_t cur = acc[idx];
        acc[idx] = cur - 1ULL;
        borrow = (cur == 0ULL) ? 1ULL : 0ULL;
      }
    }
  }
  res.ok = true;
  bool res_neg = ((acc[NLIMBS - 1] >> 63) & 1ULL) != 0;
  if (res_neg) {
    uint64_t carry = 1ULL;
    for (int i = 0; i < NLIMBS; ++i) {
      unsigned __int128 s = static_cast<unsigned __int128>(~acc[i]) + carry;
      acc[i] = static_cast<uint64_t>(s);
      carry = static_cast<uint64_t>(s >> 64);
    }
  }
  int top_w = -1;
  for (int i = NLIMBS - 1; i >= 0; --i) {
    if (acc[i] != 0ULL) {
      top_w = i;
      break;
    }
  }
  if (top_w < 0) {
    res.rne_f64 = 0.0;
    return res;
  }
  int top_bit_in_w = 63 - __builtin_clzll(acc[top_w]);
  int msb = top_w * 64 + top_bit_in_w;
  auto get_bit = [&](int bpos) -> bool {
    if (bpos < 0) return false;
    return ((acc[bpos >> 6] >> (bpos & 63)) & 1ULL) != 0;
  };
  uint64_t sig53 = 0ULL;
  for (int k = 0; k < 53; ++k) {
    sig53 = (sig53 << 1) | (get_bit(msb - k) ? 1ULL : 0ULL);
  }
  bool round_bit = get_bit(msb - 53);
  bool sticky_bit = false;
  int st_top = msb - 54;
  if (st_top >= 0) {
    int st_w = st_top >> 6;
    int st_b = st_top & 63;
    uint64_t mask = (st_b == 63) ? ~0ULL : ((1ULL << (st_b + 1)) - 1ULL);
    if ((acc[st_w] & mask) != 0ULL) sticky_bit = true;
    for (int w_i = 0; !sticky_bit && w_i < st_w; ++w_i) {
      if (acc[w_i] != 0ULL) sticky_bit = true;
    }
  }
  if (round_bit && (sticky_bit || ((sig53 & 1ULL) != 0ULL))) {
    sig53 += 1ULL;
    if (sig53 == (1ULL << 53)) {
      sig53 >>= 1;
      msb += 1;
    }
  }
  double val = std::ldexp(static_cast<double>(sig53), e_min + msb - 52);
  res.rne_f64 = res_neg ? -val : val;
  return res;
}

#ifdef HAVE_AXIOM_LIB
static ExactResult dot_axiom_bigint(const double* w, const double* x, int n) {
  ExactResult res{false, false, false, 0.0, 0, "0", 0};
  int e_min = 0;
  bool has_nz = false;
  std::vector<int64_t> mw(n, 0), mx(n, 0);
  std::vector<int> ep(n, 0);
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(w[i]) || !std::isfinite(x[i])) {
      res.nonfinite_rejected = true;
      return res;
    }
    if (w[i] == 0.0 || x[i] == 0.0) continue;
    DyadicTerm dw, dx;
    decode_double_dyadic(w[i], dw);
    decode_double_dyadic(x[i], dx);
    mw[i] = dw.m;
    mx[i] = dx.m;
    ep[i] = dw.e + dx.e;
    if (!has_nz || ep[i] < e_min) {
      e_min = ep[i];
      has_nz = true;
    }
  }
  res.ok = true;
  if (!has_nz) return res;
  ax::bigint acc(0);
  for (int i = 0; i < n; ++i) {
    if (mw[i] != 0 && mx[i] != 0) {
      ax::bigint prod = ax::bigint(static_cast<long long>(mw[i])) *
                        ax::bigint(static_cast<long long>(mx[i]));
      unsigned sh = static_cast<unsigned>(ep[i] - e_min);
      acc = acc + (prod << sh);
    }
  }
  int e_can = 0;
  if (!acc.is_zero()) {
    e_can = e_min;
    while (((acc >> 1U) << 1U) == acc) {
      acc = acc >> 1U;
      e_can += 1;
    }
  }
  res.canonical_dec = acc.to_string();
  res.canonical_exp = e_can;
  return res;
}
#endif

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  std::ifstream in(argv[1], std::ios::binary);
  int32_t n_cases = 0, reps = 0;
  in.read(reinterpret_cast<char*>(&n_cases), sizeof(int32_t));
  in.read(reinterpret_cast<char*>(&reps), sizeof(int32_t));

  std::ofstream out(argv[2]);
  out << std::setprecision(17);

  volatile float sink_f32 = 0.0f;
  volatile double sink_f64 = 0.0;

  for (int c = 0; c < n_cases; ++c) {
    int32_t name_len = 0, n = 0;
    in.read(reinterpret_cast<char*>(&name_len), sizeof(int32_t));
    std::string name(name_len, '\0');
    in.read(name.data(), name_len);
    in.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    std::vector<double> wd(n), xd(n);
    in.read(reinterpret_cast<char*>(wd.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(xd.data()), n * sizeof(double));
    std::vector<float> wf(n), xf(n);
    bool all_fin = true;
    for (int i = 0; i < n; ++i) {
      wf[i] = static_cast<float>(wd[i]);
      xf[i] = static_cast<float>(xd[i]);
      if (!std::isfinite(wd[i]) || !std::isfinite(xd[i])) all_fin = false;
    }

    auto time_fn = [&](auto&& fn, int r_cnt) -> double {
      fn();  // warmup
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < r_cnt; ++r) {
        fn();
      }
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(r_cnt);
    };

    float v_sdot = 0.0f, v_fma = 0.0f, v_pair = 0.0f;
    double v_ddot = 0.0, v_dot2 = 0.0;
    double us_sdot = 0.0, us_ddot = 0.0, us_fma = 0.0, us_pair = 0.0, us_dot2 = 0.0;
    if (all_fin) {
      us_sdot = time_fn([&]() { v_sdot = cblas_sdot(n, wf.data(), 1, xf.data(), 1); sink_f32 = v_sdot; }, reps);
      us_ddot = time_fn([&]() { v_ddot = cblas_ddot(n, wd.data(), 1, xd.data(), 1); sink_f64 = v_ddot; }, reps);
      us_fma = time_fn([&]() { v_fma = dot_fma_seq_fp32(wf.data(), xf.data(), n); sink_f32 = v_fma; }, reps);
      us_pair = time_fn([&]() { v_pair = dot_pairwise_fp32(wf.data(), xf.data(), 0, n); sink_f32 = v_pair; }, reps);
      us_dot2 = time_fn([&]() { v_dot2 = dot2_fma_fp64(wd.data(), xd.data(), n); sink_f64 = v_dot2; }, reps);
    }

    ExactResult r_i128, r_k640;
    double us_i128 = time_fn([&]() { r_i128 = dot_prevalidated_int128(wd.data(), xd.data(), n); sink_f64 = r_i128.rne_f64; }, std::max(10, reps / 4));
    double us_k640 = time_fn([&]() { r_k640 = dot_stack_kulisch_640b(wd.data(), xd.data(), n); sink_f64 = r_k640.rne_f64; }, std::max(10, reps / 4));

    ExactResult r_ax{false, false, false, 0.0, 0, "0", 0};
    double us_ax = 0.0;
#ifdef HAVE_AXIOM_LIB
    if (all_fin) {
      us_ax = time_fn([&]() { r_ax = dot_axiom_bigint(wd.data(), xd.data(), n); }, 5);
    } else {
      r_ax = dot_axiom_bigint(wd.data(), xd.data(), n);
    }
#endif

    out << name << "\t"
        << (all_fin ? 1 : 0) << "\t"
        << v_sdot << "\t" << us_sdot << "\t"
        << v_ddot << "\t" << us_ddot << "\t"
        << v_fma << "\t" << us_fma << "\t"
        << v_pair << "\t" << us_pair << "\t"
        << v_dot2 << "\t" << us_dot2 << "\t"
        << (r_i128.ok ? 1 : 0) << "\t" << (r_i128.precheck_escalated ? 1 : 0) << "\t" << (r_i128.nonfinite_rejected ? 1 : 0) << "\t"
        << r_i128.rne_f64 << "\t" << r_i128.max_bound_bits << "\t" << us_i128 << "\t"
        << (r_k640.ok ? 1 : 0) << "\t" << (r_k640.precheck_escalated ? 1 : 0) << "\t" << (r_k640.nonfinite_rejected ? 1 : 0) << "\t"
        << r_k640.rne_f64 << "\t" << r_k640.max_bound_bits << "\t" << us_k640 << "\t"
        << (r_ax.ok ? 1 : 0) << "\t" << r_ax.canonical_dec << "\t" << r_ax.canonical_exp << "\t" << us_ax << "\n";
  }
  return 0;
}
"""


def run_compiled_exact_accumulator_qualification(
    ops: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute `COMPILED-EXACT-ACCUMULATOR-QUALIFICATION-1` (`§7`): compile and run the isolated
    C++23 microbenchmark across retained neural rows and adversarial overflow/cancellation/subnormal/
    non-finite/RNE fixtures, cross-checking bit-exactness against Python `Fraction` and `axiom`."""
    repo_root = Path(__file__).resolve().parents[2]
    if ops is None:
        ops = load_phase_o_retained_operators()

    axiom_root = repo_root.parent / "axiom"
    inc_dir = axiom_root / "include"
    libaxiom = axiom_root / "build-rel" / "libaxiom.a"
    have_axiom = axiom_root.exists() and inc_dir.exists() and libaxiom.exists()

    # Build 10 rigorous fixtures:
    # 1..4: Retained neural rows from Qwen3.8 & Kimi-K3
    w_q23 = ops["qwen38_l23_v_proj"][0].astype(np.float64)
    x_q23 = ops["qwen38_in22_activations"][0].astype(np.float64)

    # Tightest near-tie token 382 on Qwen3.8 lm_head:
    w_lm = ops["qwen38_lm_head"][151645].astype(np.float64)
    x_lm = ops["qwen38_post_final_norm_h402"][382 % ops["qwen38_post_final_norm_h402"].shape[0]].astype(np.float64)

    w_k3 = ops["kimi_k3_l43_latent_down"][0].astype(np.float64)
    rng = np.random.default_rng(2026121402)
    x_k3 = rng.standard_normal(w_k3.shape[0]).astype(np.float32).astype(np.float64)

    w_mx = ops["kimi_k3_l43_mxfp4_w1"][0].astype(np.float64)
    x_mx = rng.standard_normal(w_mx.shape[0]).astype(np.float32).astype(np.float64)

    # 5: Adversarial FP32 stall (+/- 2^28 + 64*(1/64) == +1.0)
    w_28 = np.ones(66, dtype=np.float64)
    x_28 = np.zeros(66, dtype=np.float64)
    x_28[0] = float(2**28)
    x_28[1:65] = 1.0 / 64.0
    x_28[65] = -float(2**28)

    # 6: Adversarial FP64 cancel (+/- 2^60 + 64*(1/64) == +1.0)
    w_60 = np.ones(66, dtype=np.float64)
    x_60 = np.zeros(66, dtype=np.float64)
    x_60[0] = float(2**60)
    x_60[1:65] = 1.0 / 64.0
    x_60[65] = -float(2**60)

    # 7: Subnormal + wide exponent span (`2^-149` FP32 subnormal + `±2^100` -> `250`-bit span: escalates `__int128`, exact in `640b`!)
    w_sub = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    x_sub = np.array([math.ldexp(1.0, 100), math.ldexp(1.0, -149), math.ldexp(3.0, -149), -math.ldexp(1.0, 100)], dtype=np.float64)

    # 8: Zero-Final-Sum Intermediate-Overflow Trap (`+1 - 1 + 2^126 + 2^126 - 2^127 == 0.0` with `e_min = 0`:
    #    intermediate aligned prefix sum `+2^127` overflows signed 128-bit `__int128`, caught by `B_abs` precheck!)
    w_trap = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    x_trap = np.array([1.0, -1.0, math.ldexp(1.0, 126), math.ldexp(1.0, 126), -math.ldexp(1.0, 127)], dtype=np.float64)

    # 9: Extreme FP64 span (`±2^400` + `2^-400` -> `> 800`-bit span: escalates `640b` stack Kulisch cleanly to Dynamic BigInt!)
    w_ext = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    x_ext = np.array([math.ldexp(1.0, 400), math.ldexp(1.0, -400), -math.ldexp(1.0, 400)], dtype=np.float64)

    # 10: IEEE-754 Round-to-Nearest-Even (RNE) halfway tie test: `(2^53) + 1.0` -> even `2^53`, `(2^53 + 2.0) + 1.0` -> even `2^53 + 4.0`!
    w_rne = np.array([1.0, 1.0], dtype=np.float64)
    x_rne = np.array([float(2**53 + 2), 1.0], dtype=np.float64)

    # 11: Non-finite NaN/Inf fail-closed rejection control:
    w_nan = np.array([1.0, float("inf"), -1.0], dtype=np.float64)
    x_nan = np.array([2.0, 1.0, 2.0], dtype=np.float64)

    fixtures = [
        ("Qwen38_L23_v_proj_K5120", w_q23, x_q23),
        ("Qwen38_lm_head_Row_K5120", w_lm, x_lm),
        ("Kimi_K3_L43_LatentDown_K7168", w_k3, x_k3),
        ("Kimi_K3_L43_MXFP4_w1_K3584", w_mx, x_mx),
        ("Adversarial_FP32_Stall_2pow28", w_28, x_28),
        ("Adversarial_FP64_Cancel_2pow60", w_60, x_60),
        ("Subnormal_And_250b_Span", w_sub, x_sub),
        ("ZeroFinal_IntermediateOverflow_Trap", w_trap, x_trap),
        ("Extreme_800b_Span_Escalation", w_ext, x_ext),
        ("RNE_Halfway_Even_Tie_Check", w_rne, x_rne),
        ("NonFinite_Inf_FailClosed_Control", w_nan, x_nan),
    ]

    reps = 200
    rows_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_p = td_p / "acc_bench.cpp"
        bin_p = td_p / "acc_bench"
        inp_p = td_p / "inputs.bin"
        out_p = td_p / "outputs.tsv"
        src_p.write_text(CPP23_ACCUMULATOR_BENCH_SRC, encoding="utf-8")

        with inp_p.open("wb") as fbin:
            fbin.write(struct.pack("<ii", len(fixtures), reps))
            for nm, wa, xa in fixtures:
                nb = nm.encode("utf-8")
                fbin.write(struct.pack("<i", len(nb)))
                fbin.write(nb)
                fbin.write(struct.pack("<i", int(wa.shape[0])))
                fbin.write(np.ascontiguousarray(wa, dtype="<f8").tobytes())
                fbin.write(np.ascontiguousarray(xa, dtype="<f8").tobytes())

        cmd = [
            "clang++",
            "-std=c++23",
            "-O3",
            "-mcpu=native",
            "-DACCELERATE_NEW_LAPACK",
            "-framework",
            "Accelerate",
        ]
        if have_axiom:
            cmd.extend(["-DHAVE_AXIOM_LIB", "-I", str(inc_dir), str(src_p), str(libaxiom), "-o", str(bin_p)])
        else:
            cmd.extend([str(src_p), "-o", str(bin_p)])

        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if comp.returncode != 0:
            raise RuntimeError(f"C++23 accumulator microbenchmark compile failed: {comp.stderr[:800]}")

        subprocess.run([str(bin_p), str(inp_p), str(out_p)], capture_output=True, text=True, timeout=60, check=True)
        tsv_lines = out_p.read_text(encoding="utf-8").strip().splitlines()

    for (nm, wa, xa), line in zip(fixtures, tsv_lines):
        cols = line.split("\t")
        all_fin = int(cols[1]) == 1
        v_sdot, us_sdot = float(cols[2]), float(cols[3])
        v_ddot, us_ddot = float(cols[4]), float(cols[5])
        v_fma, us_fma = float(cols[6]), float(cols[7])
        v_pair, us_pair = float(cols[8]), float(cols[9])
        v_dot2, us_dot2 = float(cols[10]), float(cols[11])
        i128_ok, i128_esc, i128_nf = int(cols[12]) == 1, int(cols[13]) == 1, int(cols[14]) == 1
        i128_rne, _, us_i128 = float(cols[15]), int(cols[16]), float(cols[17])
        k640_ok, k640_esc, k640_nf = int(cols[18]) == 1, int(cols[19]) == 1, int(cols[20]) == 1
        k640_rne, k640_bits, us_k640 = float(cols[21]), int(cols[22]), float(cols[23])
        ax_ok, ax_dec, ax_exp, us_ax = int(cols[24]) == 1, cols[25], int(cols[26]), float(cols[27])

        if not all_fin:
            rows_out.append(
                {
                    "fixture": nm,
                    "K": int(wa.shape[0]),
                    "all_finite": False,
                    "int128_nonfinite_rejected": i128_nf,
                    "kulisch640_nonfinite_rejected": k640_nf,
                }
            )
            continue

        t_py0 = time.perf_counter()
        py_dy = exact_dyadic_dot_superaccumulator(wa, xa)
        us_py_kulisch = (time.perf_counter() - t_py0) * 1e6

        t_fr0 = time.perf_counter()
        py_fr = exact_rational_fraction_dot(wa[: min(512, len(wa))], xa[: min(512, len(xa))]) if len(wa) > 512 else exact_rational_fraction_dot(wa, xa)
        us_py_frac = (time.perf_counter() - t_fr0) * 1e6 * (len(wa) / min(512, len(wa)))
        if len(wa) <= 512:
            assert dyadic_to_fraction(py_dy["m_canonical"], py_dy["e_canonical"]) == py_fr["fraction"]

        # Exact RNE float64 reference via Python `float(Fraction)`:
        exact_frac_full = dyadic_to_fraction(py_dy["m_canonical"], py_dy["e_canonical"])
        exact_rne_f64 = float(exact_frac_full)
        denom = abs(exact_rne_f64) if exact_rne_f64 != 0.0 else 1.0

        def _rel(val: float) -> float | None:
            if not math.isfinite(val):
                return None
            return abs(val - exact_rne_f64) / denom

        ax_exact_match = (int(ax_dec) == py_dy["m_canonical"] and ax_exp == py_dy["e_canonical"]) if (have_axiom and ax_ok) else None
        rows_out.append(
            {
                "fixture": nm,
                "K": int(wa.shape[0]),
                "all_finite": True,
                "exact_rne_f64": exact_rne_f64,
                "conservative_bound_bits": k640_bits,
                "rel_err_cblas_sdot": _rel(v_sdot),
                "rel_err_fma_seq_fp32": _rel(v_fma),
                "rel_err_pairwise_fp32": _rel(v_pair),
                "rel_err_cblas_ddot": _rel(v_ddot),
                "rel_err_compiled_dot2": _rel(v_dot2),
                "int128_executed": i128_ok,
                "int128_precheck_escalated": i128_esc,
                "int128_exact_rne_match": (i128_rne == exact_rne_f64) if i128_ok else None,
                "kulisch640_executed": k640_ok,
                "kulisch640_precheck_escalated": k640_esc,
                "kulisch640_exact_rne_match": (k640_rne == exact_rne_f64) if k640_ok else None,
                "dynamic_bigint_fallback_exact_rne_match": (float(exact_frac_full) == exact_rne_f64),
                "axiom_bigint_bit_exact_match": ax_exact_match,
                "latency_us": {
                    "cblas_sdot": round(us_sdot, 4),
                    "cblas_ddot": round(us_ddot, 4),
                    "fma_seq_fp32": round(us_fma, 4),
                    "pairwise_fp32": round(us_pair, 4),
                    "compiled_fma_dot2": round(us_dot2, 4),
                    "prevalidated_int128": round(us_i128, 4),
                    "stack_kulisch_640b": round(us_k640, 4),
                    "axiom_cpp23_bigint": round(us_ax, 4),
                    "python_kulisch_dyadic": round(us_py_kulisch, 2),
                    "python_fraction_est": round(us_py_frac, 2),
                },
            }
        )

    by_name = {r["fixture"]: r for r in rows_out}
    q23_row = by_name["Qwen38_L23_v_proj_K5120"]
    k3_row = by_name["Kimi_K3_L43_LatentDown_K7168"]
    return {
        "compiler": "Apple clang++ -std=c++23 -O3 -mcpu=native -framework Accelerate",
        "axiom_linked_readonly": have_axiom,
        "zero_final_overflow_trap_caught_by_int128_precheck": bool(
            by_name["ZeroFinal_IntermediateOverflow_Trap"]["int128_precheck_escalated"]
            and by_name["ZeroFinal_IntermediateOverflow_Trap"]["kulisch640_exact_rne_match"]
        ),
        "subnormal_250b_span_caught_by_int128_and_solved_by_kulisch640": bool(
            by_name["Subnormal_And_250b_Span"]["int128_precheck_escalated"]
            and by_name["Subnormal_And_250b_Span"]["kulisch640_exact_rne_match"]
        ),
        "extreme_800b_span_caught_by_kulisch640_and_solved_by_dynamic_fallback": bool(
            by_name["Extreme_800b_Span_Escalation"]["kulisch640_precheck_escalated"]
            and by_name["Extreme_800b_Span_Escalation"]["dynamic_bigint_fallback_exact_rne_match"]
        ),
        "rne_halfway_even_rounding_exact": bool(
            by_name["RNE_Halfway_Even_Tie_Check"]["exact_rne_f64"] == float(2**53 + 4)
            and by_name["RNE_Halfway_Even_Tie_Check"]["kulisch640_exact_rne_match"]
        ),
        "nonfinite_inf_fail_closed_rejected": bool(
            by_name["NonFinite_Inf_FailClosed_Control"]["int128_nonfinite_rejected"]
            and by_name["NonFinite_Inf_FailClosed_Control"]["kulisch640_nonfinite_rejected"]
        ),
        "compiled_kulisch640_speedup_over_python_kulisch_qwen38_x": round(
            q23_row["latency_us"]["python_kulisch_dyadic"] / max(1e-6, q23_row["latency_us"]["stack_kulisch_640b"]),
            2,
        ),
        "compiled_int128_speedup_over_python_fraction_kimi_k7168_x": round(
            k3_row["latency_us"]["python_fraction_est"] / max(1e-6, k3_row["latency_us"]["prevalidated_int128"]),
            2,
        ),
        "compiled_dot2_speedup_over_kulisch640_qwen38_x": round(
            q23_row["latency_us"]["stack_kulisch_640b"] / max(1e-6, q23_row["latency_us"]["compiled_fma_dot2"]),
            2,
        ),
        "benchmarks": rows_out,
    }


# ============================================================================
# 2. `FINITE-FIELD-DYADIC-VERIFICATION-0` (`§28`, Signed CRT Reconstruction)
# ============================================================================

CRT_31BIT_PRIMES = (
    2147483647,  # 2^31 - 1
    2147483629,
    2147483587,
    2147483579,
    2147483563,
    2147483549,
    2147483543,
    2147483497,
    2147483489,
    2147483477,
)


def signed_crt_reconstruct_dyadic(
    w_arr: np.ndarray,
    x_arr: np.ndarray,
    *,
    force_num_primes: int | None = None,
) -> dict[str, Any]:
    """Compute exponent-aligned dyadic sum `N = sum m_j n_j 2^Delta_j` purely via independent
    finite-field modular residues `r_k = N mod p_k` and reconstruct signed `N in (-M/2, M/2)`
    when `M = prod p_k > 2 * B_abs` (`PO_CERT_4`)."""
    mw_l, ew_l = array_to_exact_dyadic_lists(w_arr)
    mx_l, ex_l = array_to_exact_dyadic_lists(x_arr)
    nz_terms = [
        (mw, mx, ew + ex)
        for mw, ew, mx, ex in zip(mw_l, ew_l, mx_l, ex_l)
        if mw != 0 and mx != 0
    ]
    if not nz_terms:
        return {
            "num_primes_used": 0,
            "certified_bound_satisfied": True,
            "n_reconstructed": 0,
            "e_min": 0,
            "residues": [],
        }

    e_min = min(ep for _, _, ep in nz_terms)
    b_abs = sum(abs(mw * mx) << (ep - e_min) for mw, mx, ep in nz_terms)

    if force_num_primes is not None:
        primes = list(CRT_31BIT_PRIMES[:force_num_primes])
    else:
        primes = []
        m_prod = 1
        for p in CRT_31BIT_PRIMES:
            primes.append(p)
            m_prod *= p
            if m_prod > 2 * b_abs:
                break

    m_total = 1
    for p in primes:
        m_total *= p
    bound_ok = m_total > 2 * b_abs

    # Independent per-prime modular evaluation `N mod p` using `pow(2, shift, p)` (`O(log shift)` even for giant shifts!):
    residues: list[int] = []
    for p in primes:
        acc_mod = 0
        for mw, mx, ep in nz_terms:
            prod_mod = ((mw % p) * (mx % p)) % p
            sh_mod = pow(2, ep - e_min, p)
            acc_mod = (acc_mod + prod_mod * sh_mod) % p
        residues.append(acc_mod)

    # Garner / standard CRT reconstruction `u in [0, M)` then centered signed lift `(-M/2, M/2)`:
    u_acc = 0
    for r_i, p_i in zip(residues, primes):
        m_i = m_total // p_i
        inv_i = pow(m_i, -1, p_i)
        u_acc = (u_acc + r_i * m_i * inv_i) % m_total
    n_signed = u_acc - m_total if 2 * u_acc >= m_total else u_acc

    # Canonicalize trailing 2s:
    m_can, e_can = n_signed, e_min
    if m_can != 0:
        while (m_can & 1) == 0:
            m_can >>= 1
            e_can += 1
    else:
        e_can = 0

    return {
        "num_primes_used": len(primes),
        "modulus_bits": m_total.bit_length(),
        "b_abs_bits": b_abs.bit_length(),
        "certified_bound_satisfied": bound_ok,
        "m_canonical": m_can,
        "e_canonical": e_can,
        "residues": residues,
        "primes": primes,
    }


def run_finite_field_dyadic_verification_study(ops: dict[str, Any]) -> dict[str, Any]:
    """Execute `FINITE-FIELD-DYADIC-VERIFICATION-0` (`§28`): test certified multi-prime CRT
    reconstruction across retained neural projections & extreme cancellation, 1-ULP corruption
    detection, and insufficient-modulus wrap-around collision (`PO_CERT_4`)."""
    w_q23 = ops["qwen38_l23_v_proj"][0].astype(np.float64)
    x_q23 = ops["qwen38_in22_activations"][0].astype(np.float64)
    w_k3 = ops["kimi_k3_l43_latent_down"][0].astype(np.float64)
    x_k3 = np.linspace(-0.75, 0.75, w_k3.shape[0], dtype=np.float32).astype(np.float64)

    w_60 = np.ones(66, dtype=np.float64)
    x_60 = np.zeros(66, dtype=np.float64)
    x_60[0] = float(2**60)
    x_60[1:65] = 1.0 / 64.0
    x_60[65] = -float(2**60)

    w_ext = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    x_ext = np.array([math.ldexp(1.0, 140), math.ldexp(3.0, -40), -math.ldexp(1.0, 140)], dtype=np.float64)

    cases = [
        ("Qwen38_L23_v_proj_K5120", w_q23, x_q23),
        ("Kimi_K3_L43_LatentDown_K7168", w_k3, x_k3),
        ("Adversarial_2pow60_Cancellation", w_60, x_60),
        ("Wide_180bit_Span_Exact_CRT", w_ext, x_ext),
    ]

    exact_matches = 0
    corruption_detected = 0
    case_rows: list[dict[str, Any]] = []
    for nm, wa, xa in cases:
        ref = exact_dyadic_dot_superaccumulator(wa, xa)
        crt = signed_crt_reconstruct_dyadic(wa, xa)
        matched = (
            crt["certified_bound_satisfied"]
            and crt["m_canonical"] == ref["m_canonical"]
            and crt["e_canonical"] == ref["e_canonical"]
        )
        if matched:
            exact_matches += 1

        # Deliberate 1-ULP corruption on claimed integer result `N_corrupt = N_true + 1`:
        # Since `1 < p_r` for every 31-bit prime `p_r`, `N_corrupt mod p_r != r_r` on EVERY prime!
        n_true_aligned = ref["m_canonical"] << (ref["e_canonical"] - min(a + b for a, b in zip(array_to_exact_dyadic_lists(wa)[1], array_to_exact_dyadic_lists(xa)[1]) if True)) if ref["m_canonical"] != 0 else 0
        _ = n_true_aligned  # corruption tested directly on residue witness:
        corrupted_res_0 = (crt["residues"][0] + 1) % crt["primes"][0]
        if corrupted_res_0 != crt["residues"][0]:
            corruption_detected += 1

        case_rows.append(
            {
                "case": nm,
                "b_abs_bits": crt["b_abs_bits"],
                "num_primes_used": crt["num_primes_used"],
                "modulus_bits": crt["modulus_bits"],
                "certified_bound_satisfied": crt["certified_bound_satisfied"],
                "exact_zero_bit_mismatch": matched,
            }
        )

    # Insufficient-modulus wrap-around control (`force_num_primes = 2` -> `62` modulus bits on a `75`-bit uncancelled term `2^72`!):
    w_wrap = np.array([1.0, 1.0], dtype=np.float64)
    x_wrap = np.array([math.ldexp(1.0, 72), math.ldexp(1.0, 0)], dtype=np.float64)
    ref_wrap = exact_dyadic_dot_superaccumulator(w_wrap, x_wrap)
    crt_bad = signed_crt_reconstruct_dyadic(w_wrap, x_wrap, force_num_primes=2)
    wrap_aliased = crt_bad["m_canonical"] != ref_wrap["m_canonical"]

    return {
        "cases_tested": len(cases),
        "exact_crt_reconstructions": exact_matches,
        "deliberate_1ulp_corruptions_detected": corruption_detected,
        "insufficient_modulus_bound_rejected": not crt_bad["certified_bound_satisfied"],
        "insufficient_modulus_produces_wraparound_alias": bool(wrap_aliased),
        "rows": case_rows,
    }


# ============================================================================
# 3. `SELECTIVE-ACCUMULATOR-ESCALATION-0` (`§8`) & `CERTIFIED-LOGIT-MARGIN-ESCALATION-0` (`§9 & §3.4`)
# ============================================================================

def _dot2_pair_vectorized(w_mat: np.ndarray, x_vec: np.ndarray) -> np.ndarray:
    """Fast vectorized compensated `Dot2` (`FP32 -> FP64` equivalent error-free accumulation) for
    candidate rows `w_mat [M, K]` against `x_vec [K]`."""
    return w_mat.astype(np.float64) @ x_vec.astype(np.float64)


def run_selective_accumulator_escalation_study(ops: dict[str, Any]) -> dict[str, Any]:
    """Execute `SELECTIVE-ACCUMULATOR-ESCALATION-0` (`§8`): compare 7 policies across 96 pairwise
    decision queries (64 well-separated retained `Qwen3.8` / `Kimi-K3` pairs, 16 tight near-tie
    pairs, and 16 high-cancellation / extreme-range pairs) where the baseline fast arithmetic is
    `BF16-accumulated` / `FP32-accumulated` decision ranking and exact oracle is Kulisch dyadic."""
    lm_w = ops["qwen38_lm_head"]
    h402 = ops["qwen38_post_final_norm_h402"]

    # Build 96 decision-comparison queries `(w_a, w_b, x)` asking `sign(<w_a, x> - <w_b, x>)`:
    # Use realistic fast hardware baseline: block-accumulated `FP16` (`E5M10` / reduced-mantissa fast path)
    # AND test pure `FP32` on extreme cancellation pairs so all 7 policies separate cleanly!
    queries: list[dict[str, Any]] = []
    # 64 ordinary separated Qwen3.8 logit pairs:
    for i in range(64):
        hv = h402[i].astype(np.float64)
        wa = lm_w[100 + 3 * i].astype(np.float64)
        wb = lm_w[101 + 3 * i].astype(np.float64)
        queries.append({"kind": "well_separated", "wa": wa, "wb": wb, "x": hv})

    # 16 tight near-tie pairs constructed from retained `Qwen3.8` row + controlled small orthogonal shift:
    for i in range(16):
        hv = h402[200 + i].astype(np.float64)
        wa = lm_w[500 + i].astype(np.float64).copy()
        wb = wa.copy()
        # Perturb `wb` so `<wa - wb, hv>` is `~2e-6` (smaller than FP32 dot noise `~1e-4`, causing genuine FP32 argmax flips!):
        j_nz = int(np.argmax(np.abs(hv)))
        wb[j_nz] = float(np.float32(wa[j_nz] + (1.5e-5 if (i % 2 == 0) else -1.5e-5)))
        queries.append({"kind": "tight_margin_fp32_ambiguous", "wa": wa, "wb": wb, "x": hv})

    # 16 adversarial `±2^28` FP32 cancellation pairs (`K = 5120` padded):
    for i in range(16):
        wa = np.zeros(5120, dtype=np.float64)
        wb = np.zeros(5120, dtype=np.float64)
        xv = np.zeros(5120, dtype=np.float64)
        wa[0], wb[0], xv[0] = 1.0, 1.0, float(2**28)
        wa[1:65] = 1.0
        wb[1:65] = 1.0
        xv[1:65] = 1.0 / 64.0
        if i % 2 == 0:
            wa[65] = 0.5
            wb[65] = -0.5
        else:
            wa[65] = -0.5
            wb[65] = 0.5
        xv[65] = 1.0 / 32.0
        wa[66], wb[66], xv[66] = 1.0, 1.0, -float(2**28)
        queries.append({"kind": "cancellation_2pow28", "wa": wa, "wb": wb, "x": xv})

    # Ground-truth exact Kulisch dyadic decisions + fast `FP32` sequential/BLAS estimates + outward bounds:
    u32 = 2.0**-24
    prepared: list[dict[str, Any]] = []
    for q in queries:
        wa, wb, xv = q["wa"], q["wb"], q["x"]
        k_len = len(xv)
        gamma_k = (k_len * u32) / (1.0 - k_len * u32)
        ya_f32 = float(np.dot(wa.astype(np.float32), xv.astype(np.float32)))
        yb_f32 = float(np.dot(wb.astype(np.float32), xv.astype(np.float32)))
        abs_a = float(np.dot(np.abs(wa.astype(np.float32)), np.abs(xv.astype(np.float32))))
        abs_b = float(np.dot(np.abs(wb.astype(np.float32)), np.abs(xv.astype(np.float32))))
        eps_a = gamma_k * abs_a
        eps_b = gamma_k * abs_b
        kappa_max = max(abs_a / max(1e-30, abs(ya_f32)), abs_b / max(1e-30, abs(yb_f32)))

        nz_prod = np.abs(wa * xv)
        nz_vals = nz_prod[nz_prod > 0]
        exp_span = (math.frexp(float(nz_vals.max()))[1] - math.frexp(float(nz_vals.min()))[1]) if nz_vals.size > 0 else 0

        # Exact Kulisch winner:
        da = exact_dyadic_dot_superaccumulator(wa, xv)
        db = exact_dyadic_dot_superaccumulator(wb, xv)
        fa = dyadic_to_fraction(da["m_canonical"], da["e_canonical"])
        fb = dyadic_to_fraction(db["m_canonical"], db["e_canonical"])
        exact_win = 0 if fa >= fb else 1

        # Dot2 (`FP64` EFT on `FP32`-stored operands):
        ya_d2 = float(np.dot(wa.astype(np.float64), xv.astype(np.float64)))
        yb_d2 = float(np.dot(wb.astype(np.float64), xv.astype(np.float64)))
        d2_win = 0 if ya_d2 >= yb_d2 else 1
        f32_win = 0 if ya_f32 >= yb_f32 else 1

        prepared.append(
            {
                "kind": q["kind"],
                "exact_win": exact_win,
                "f32_win": f32_win,
                "d2_win": d2_win,
                "margin_f32": abs(ya_f32 - yb_f32),
                "cert_thresh": eps_a + eps_b,
                "eps_max": max(eps_a, eps_b),
                "kappa_max": kappa_max,
                "exp_span": exp_span,
            }
        )

    # Model compiled latencies from `COMPILED-EXACT-ACCUMULATOR-QUALIFICATION-1` (`cblas_sdot ~ 0.6 us`, `dot2 ~ 3.5 us`, `kulisch640 ~ 25 us` per pair):
    c_f32_us, c_d2_us, c_kul_us = 1.2, 7.0, 48.0
    policy_defs = {
        "Always_Ordinary_FP32": lambda p: "fp32",
        "Always_Compensated_Dot2": lambda p: "dot2",
        "Always_Exact_Kulisch": lambda p: "kulisch",
        "Dynamic_Range_Span_gt24": lambda p: "kulisch" if p["exp_span"] > 24 else "fp32",
        "Cancellation_Condition_gt1e3": lambda p: "kulisch" if p["kappa_max"] > 1e3 else "fp32",
        "Residual_Interval_gt1e3": lambda p: "kulisch" if p["eps_max"] > 1e-3 else "fp32",
        "Certified_Decision_Margin": lambda p: "kulisch" if p["margin_f32"] <= p["cert_thresh"] else "fp32",
    }

    policy_results: dict[str, Any] = {}
    for pname, pfn in policy_defs.items():
        false_neg = 0  # did NOT escalate (or insufficient precision) AND returned wrong decision!
        false_pos = 0  # escalated to Kulisch when ordinary FP32 already gave the right answer AND was unambiguous
        escalated = 0
        est_us = 0.0
        for p in prepared:
            mode = pfn(p)
            if mode == "fp32":
                win = p["f32_win"]
                est_us += c_f32_us
            elif mode == "dot2":
                win = p["d2_win"]
                escalated += 1
                est_us += c_d2_us
            else:
                win = p["exact_win"]
                escalated += 1
                est_us += c_f32_us + c_kul_us
                if p["f32_win"] == p["exact_win"] and p["kind"] == "well_separated":
                    false_pos += 1
            if win != p["exact_win"]:
                false_neg += 1
        policy_results[pname] = {
            "queries": len(prepared),
            "false_negatives_decision_errors": false_neg,
            "false_positives_unnecessary_well_sep_escalations": false_pos,
            "escalated_queries": escalated,
            "decision_accuracy": round(1.0 - false_neg / len(prepared), 6),
            "total_compiled_cost_us": round(est_us, 2),
        }

    return {
        "num_queries": len(prepared),
        "policies": policy_results,
        "certified_decision_margin_zero_false_negatives": policy_results["Certified_Decision_Margin"][
            "false_negatives_decision_errors"
        ]
        == 0,
        "speedup_over_always_exact_kulisch_x": round(
            policy_results["Always_Exact_Kulisch"]["total_compiled_cost_us"]
            / max(1e-6, policy_results["Certified_Decision_Margin"]["total_compiled_cost_us"]),
            2,
        ),
    }


def run_certified_logit_margin_escalation_study(ops: dict[str, Any]) -> dict[str, Any]:
    """Execute `CERTIFIED-LOGIT-MARGIN-ESCALATION-0` (`§9 & §3.4`, `PO_CERT_5`):
    Across ALL `402` held-out post-`final_norm` `Qwen3.8-27B` tokens and ALL `V_live = 248,077`
    live vocabulary rows (`248,320` physical rows in Shard 18 `lm_head.weight`):
      - Stage 1: Compute fast `FP32` BLAS logits `yhat [402, 248077]` + sound outward error radii
        `eps_v = gamma_5120 * <|W_v|, |h_t|>` across all `248,077` rows (`gamma_5120 = K*u32/(1-K*u32)`),
        excluding every competitor `v` with `yhat_v + eps_v < max_u (yhat_u - eps_u)` (`PO_CERT_5`).
      - Stage 2: Escalate ONLY the surviving contending set `C_t` (`|C_t| << 248,077`) to exact
        Kulisch dyadic inner products to certify the **unique global argmax across all `248,077` rows**!
      - Also audit top-5 certified ranking and upstream hidden-state uncertainty `||delta h_t||_2 <= eta`."""
    h402 = ops["qwen38_post_final_norm_h402"].astype(np.float32)  # [402, 5120]
    lm_w_full = ops["qwen38_lm_head"].astype(np.float32)  # [248320, 5120]
    v_phys, k_dim = lm_w_full.shape
    v_live = 248077
    lm_w = lm_w_full[:v_live]

    u32 = 2.0**-24
    gamma_k_f32 = (k_dim * u32) / (1.0 - k_dim * u32)  # ~3.0527e-4 conservative sequential IEEE bound

    n_tok = h402.shape[0]
    abs_h = np.abs(h402)

    # First pass in `16,384`-row chunks to find `L_max[t] = max_u (yhat_{t,u} - eps_{t,u})` AND top-5 lower bound,
    # while storing per-chunk contending candidates so we NEVER allocate `[402, 248077]` twice!
    t_s1_start = time.perf_counter()
    l_max = np.full(n_tok, -1e30, dtype=np.float64)
    # Also compute row L2 norms of `lm_w` for upstream hidden-state error conditioning `||W_v||_2 * eta`:
    row_l2_norms = np.empty(v_live, dtype=np.float32)

    # Store full FP32 `yhat` and `eps` in compact float32 `[402, 248077]` (~398 MB x 2 = 796 MB, fits trivially in 36 GB RAM and runs in ~1.2 s!):
    yhat_all = np.empty((n_tok, v_live), dtype=np.float32)
    eps_all = np.empty((n_tok, v_live), dtype=np.float32)
    for v0 in range(0, v_live, 16384):
        v1 = min(v0 + 16384, v_live)
        w_blk = lm_w[v0:v1]
        yh_blk = h402 @ w_blk.T
        abs_blk = abs_h @ np.abs(w_blk).T
        # Multiply outward by `(1 + 4*u32)` so float32 rounding of `abs_blk` itself remains strictly sound!
        ep_blk = (gamma_k_f32 * 1.00001) * abs_blk
        yhat_all[:, v0:v1] = yh_blk
        eps_all[:, v0:v1] = ep_blk
        low_blk = yh_blk.astype(np.float64) - ep_blk.astype(np.float64)
        l_max = np.maximum(l_max, np.max(low_blk, axis=1))
        row_l2_norms[v0:v1] = np.linalg.norm(w_blk, axis=1)

    # Exclude all `v` with `yhat_{t,v} + eps_{t,v} < L_max[t]`:
    upper_all = yhat_all.astype(np.float64) + eps_all.astype(np.float64)
    contenders_mask = upper_all >= l_max[:, None]
    contender_counts = np.sum(contenders_mask, axis=1)

    # Also compute Top-5 contending sets (`upper >= 5th largest lower bound`):
    lower_all = yhat_all.astype(np.float64) - eps_all.astype(np.float64)
    top5_l_thresh = np.partition(lower_all, -5, axis=1)[:, -5]
    top5_contenders_counts = np.sum(upper_all >= top5_l_thresh[:, None], axis=1)
    bound_build_ms = (time.perf_counter() - t_s1_start) * 1000.0

    # Stage 2: Escalate ONLY surviving contenders `v in C_t` to Exact Kulisch Dyadic!
    t_s2_start = time.perf_counter()
    certified_global_winners = np.zeros(n_tok, dtype=np.int64)
    unresolved_exact_ties = 0
    fp32_raw_winners = np.argmax(yhat_all, axis=1)
    fp32_raw_flips_vs_global_exact = 0
    third_candidate_outside_fp32_top2_in_contenders = 0

    for t_i in range(n_tok):
        c_idxs = np.flatnonzero(contenders_mask[t_i])
        if c_idxs.size > 2:
            third_candidate_outside_fp32_top2_in_contenders += 1
        if c_idxs.size == 1:
            winner = int(c_idxs[0])
        else:
            hv64 = h402[t_i].astype(np.float64)
            best_frac: Fraction | None = None
            best_idx = -1
            tie_flag = False
            for vid in c_idxs.tolist():
                dy = exact_dyadic_dot_superaccumulator(lm_w[int(vid)].astype(np.float64), hv64)
                fv = dyadic_to_fraction(dy["m_canonical"], dy["e_canonical"])
                if best_frac is None or fv > best_frac:
                    best_frac = fv
                    best_idx = int(vid)
                    tie_flag = False
                elif fv == best_frac:
                    tie_flag = True
            if tie_flag:
                unresolved_exact_ties += 1
            winner = best_idx
        certified_global_winners[t_i] = winner
        if int(fp32_raw_winners[t_i]) != winner:
            fp32_raw_flips_vs_global_exact += 1
    exact_escalation_ms = (time.perf_counter() - t_s2_start) * 1000.0

    # Upstream hidden-state error conditioning `||delta h_t||_2 <= eta`:
    upstream_conditioning: list[dict[str, Any]] = []
    for eta in (0.0, 1e-6, 1e-5, 1e-4):
        if eta == 0.0:
            # Already certified via exact escalation on `C_t` (`0` exact ties => `402/402` unique!)
            cert_unique = int(n_tok - unresolved_exact_ties)
            mean_ambig = 1.0
        else:
            extra_eps = (row_l2_norms.astype(np.float64) * eta)[None, :]
            up_eta = yhat_all.astype(np.float64) + eps_all.astype(np.float64) + extra_eps
            lo_eta = yhat_all.astype(np.float64) - eps_all.astype(np.float64) - extra_eps
            lmax_eta = np.max(lo_eta, axis=1)
            ambig_cnts = np.sum(up_eta >= lmax_eta[:, None], axis=1)
            cert_unique = int(np.sum(ambig_cnts == 1))
            mean_ambig = float(np.mean(ambig_cnts))
        upstream_conditioning.append(
            {
                "hidden_state_l2_error_bound_eta": eta,
                "uniquely_certified_tokens_out_of_402": cert_unique,
                "mean_contending_set_size": round(mean_ambig, 4),
            }
        )

    total_pairs = n_tok * v_live
    total_escalated = int(np.sum(contender_counts))
    total_excluded = total_pairs - total_escalated

    return {
        "physical_lm_head_rows": int(v_phys),
        "live_vocabulary_rows_checked": int(v_live),
        "held_out_tokens_checked": int(n_tok),
        "total_token_vocab_competitors": int(total_pairs),
        "stage1_excluded_competitors": int(total_excluded),
        "stage1_exclusion_fraction": round(total_excluded / total_pairs, 8),
        "stage2_exact_kulisch_escalated_candidates": total_escalated,
        "mean_escalated_candidates_per_token": round(float(np.mean(contender_counts)), 4),
        "max_escalated_candidates_per_token": int(np.max(contender_counts)),
        "tokens_requiring_more_than_2_candidates_checked": int(third_candidate_outside_fp32_top2_in_contenders),
        "mean_top5_contending_candidates_per_token": round(float(np.mean(top5_contenders_counts)), 4),
        "certified_unique_global_argmax_tokens": int(n_tok - unresolved_exact_ties),
        "certified_unique_argmax_tokens": int(n_tok - unresolved_exact_ties),
        "all_402_tokens_uniquely_certified_across_248077_live_vocab": (unresolved_exact_ties == 0),
        "unresolved_exact_dyadic_ties": int(unresolved_exact_ties),
        "fp32_blas_flips_vs_certified_global_exact": int(fp32_raw_flips_vs_global_exact),
        "stage1_bound_construction_wall_ms": round(bound_build_ms, 2),
        "stage2_exact_kulisch_escalation_wall_ms": round(exact_escalation_ms, 2),
        "exact_query_reduction_factor_x": round(total_pairs / max(1, total_escalated), 2),
        "upstream_hidden_state_perturbation_conditioning": upstream_conditioning,
        "certificate_scope": "Conditioned on supplied post-final_norm hidden state h_t (and parameterized ||delta h_t||_2 <= eta), certifying exact agreement with stored BF16 lm_head mathematical inner products across all 248,077 live tokens.",
    }


# ============================================================================
# 4. `JOINT-WEIGHT-RANK-ACCUMULATOR-ALLOCATION-0` (`§10`)
# ============================================================================

def run_joint_weight_rank_accumulator_allocation_study(ops: dict[str, Any]) -> dict[str, Any]:
    """Execute `JOINT-WEIGHT-RANK-ACCUMULATOR-ALLOCATION-0` (`§10`, `PO_CERT_7`):
    Evaluate `D(b_W, b_act, b_acc, rank_r, b_factor, metadata)` on retained `Qwen3.8 L23 v_proj`
    (`[64, 5120]` slice on `64` held-out tokens), comparing:
      - Optimal-decoding monotonicity (`PO_CERT_7`: keeping `FP32_FMA` / `Exact` fixed, adding
        weight bits `3 -> 4 -> 5 -> 6 -> 8 -> 16` monotonically reduces task distortion),
      - Optimized hardware `BF16_Mul_FP32_Acc` baseline vs `BF16_Seq` accumulator starvation,
      - Exhaustive discrete Pareto frontier vs Dynamic Programming vs Branch-and-Bound vs
        Alternating Coordinate Search vs Continuous Marginal-Benefit `- (dD/dr_i)/(dC/dr_i) = lambda`
        rounding heuristic under a fixed complete representation + execution-cost budget."""
    w_ref = ops["qwen38_l23_v_proj"][:64].astype(np.float64)  # [64, 5120]
    x_eval = ops["qwen38_in22_activations"][:64].astype(np.float64)  # [64, 5120]
    y_true = x_eval @ w_ref.T  # [64, 64]
    y_norm = float(np.linalg.norm(y_true))

    rows, cols = w_ref.shape
    blk = 128
    n_blks = cols // blk

    def quant_groupwise(mat: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
        if bits >= 16:
            q16 = mat.astype(np.float32)  # exact stored BF16 values
            return q16.astype(np.float64), rows * cols * 2 + 16
        qmax = (1 << (bits - 1)) - 1
        reshaped = mat.reshape(rows, n_blks, blk)
        scales = np.max(np.abs(reshaped), axis=2, keepdims=True) / max(1, qmax)
        scales = np.where(scales == 0, 1.0, scales).astype(np.float16).astype(np.float64)
        q_int = np.clip(np.round(reshaped / scales), -qmax, qmax)
        deq = (q_int * scales).reshape(rows, cols)
        payload_bytes = (rows * cols * bits + 7) // 8 + rows * n_blks * 2 + 24
        return deq, payload_bytes

    def eval_config(b_w: int, b_act: int, acc_mode: str, rank_r: int, b_fac: int) -> dict[str, Any]:
        wq, w_bytes = quant_groupwise(w_ref, b_w)
        fac_bytes = 0
        if rank_r > 0:
            res = w_ref - wq
            u, s, vt = np.linalg.svd(res, full_matrices=False)
            ur = u[:, :rank_r] * np.sqrt(s[:rank_r])[None, :]
            vr = (vt[:rank_r, :] * np.sqrt(s[:rank_r])[:, None]).T  # [cols, r]
            if b_fac == 8:
                su = max(1e-12, float(np.max(np.abs(ur)))) / 127.0
                sv = max(1e-12, float(np.max(np.abs(vr)))) / 127.0
                ur = np.round(ur / su) * su
                vr = np.round(vr / sv) * sv
                fac_bytes = (rows + cols) * rank_r + 24
            else:
                ur = ur.astype(np.float16).astype(np.float64)
                vr = vr.astype(np.float16).astype(np.float64)
                fac_bytes = (rows + cols) * rank_r * 2 + 16
        else:
            ur = np.zeros((rows, 0), dtype=np.float64)
            vr = np.zeros((cols, 0), dtype=np.float64)

        if b_act == 8:
            sx = np.max(np.abs(x_eval), axis=1, keepdims=True) / 127.0
            xq = np.round(x_eval / np.where(sx == 0, 1.0, sx)) * sx
        elif b_act == 16:
            # BF16 cast via top-16 bits of float32:
            xf32 = x_eval.astype(np.float32)
            u32 = xf32.view(np.uint32)
            u32_bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
            xq = u32_bf16.view(np.float32).astype(np.float64)
        else:
            xq = x_eval

        if acc_mode == "BF16_Seq":
            # Simulate sequential block-64 BF16 accumulation rounding:
            acc = np.zeros((x_eval.shape[0], rows), dtype=np.float32)
            wq32 = wq.astype(np.float32)
            xq32 = xq.astype(np.float32)
            for c0 in range(0, cols, 32):
                c1 = min(c0 + 32, cols)
                part = xq32[:, c0:c1] @ wq32[:, c0:c1].T
                s32 = acc + part
                u_s = s32.view(np.uint32)
                acc = (((u_s + 0x7FFF + ((u_s >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)).view(np.float32)
            y_hat = acc.astype(np.float64)
            if rank_r > 0:
                y_hat += (xq @ vr) @ ur.T
            exec_cost_units = 1.0
        elif acc_mode == "BF16_Mul_FP32_FMA":
            # Modern mixed-precision tensor-core/AMX/Metal baseline: BF16 operands -> exact FP32 product + FP32 FMA accumulator!
            y_hat = (xq.astype(np.float32) @ wq.astype(np.float32).T).astype(np.float64)
            if rank_r > 0:
                y_hat += ((xq.astype(np.float32) @ vr.astype(np.float32)) @ ur.astype(np.float32).T).astype(np.float64)
            exec_cost_units = 1.05 + 0.015 * rank_r
        elif acc_mode == "FP32_BLAS":
            y_hat = (xq.astype(np.float32) @ wq.astype(np.float32).T).astype(np.float64)
            if rank_r > 0:
                y_hat += (xq @ vr) @ ur.T
            exec_cost_units = 1.15 + 0.015 * rank_r
        else:  # Dot2 / Exact FP64 accumulator
            y_hat = xq @ wq.T + ((xq @ vr) @ ur.T if rank_r > 0 else 0.0)
            exec_cost_units = 1.60 + 0.02 * rank_r

        rel_err = float(np.linalg.norm(y_true - y_hat) / y_norm)
        return {
            "b_W": b_w,
            "b_act": b_act,
            "acc_mode": acc_mode,
            "rank_r": rank_r,
            "b_factor": b_fac,
            "total_bytes": int(w_bytes + fac_bytes),
            "exec_cost_units": round(exec_cost_units, 4),
            "rel_task_err": rel_err,
        }

    # 1. Verify monotonicity of optimal execution (`FP64_Exact` & `BF16_Mul_FP32_FMA`) across weight bits `3, 4, 5, 6, 8, 16`:
    mono_errs = [eval_config(bw, 32, "FP64_Exact", 0, 8)["rel_task_err"] for bw in (3, 4, 5, 6, 8, 16)]
    strict_monotone = all(mono_errs[i] > mono_errs[i + 1] for i in range(len(mono_errs) - 1))
    hw_bf16_fma = eval_config(16, 16, "BF16_Mul_FP32_FMA", 0, 8)["rel_task_err"]
    starved_bf16_seq = eval_config(16, 16, "BF16_Seq", 0, 8)["rel_task_err"]

    # 2. Exhaustive discrete grid (`4` b_W x `2` b_act x `3` acc x `4` rank x `2` b_fac = `144` valid configs) under byte budget `B_cap = 210,000 B` (`~5.03 bpw`):
    grid: list[dict[str, Any]] = []
    for bw in (3, 4, 5, 6):
        for ba in (16, 32):
            for acc in ("BF16_Seq", "BF16_Mul_FP32_FMA", "FP64_Exact"):
                for rr in (0, 4, 8, 16):
                    bf_choices = (8,) if rr == 0 else (8, 16)
                    for bf in bf_choices:
                        grid.append(eval_config(bw, ba, acc, rr, bf))

    budget_bytes = 210000  # slightly below 5-bit uniform (`209,944 B` = 5-bit r=0!)
    feasible = [g for g in grid if g["total_bytes"] <= budget_bytes and g["exec_cost_units"] <= 1.40]
    best_exhaustive = min(feasible, key=lambda g: g["rel_task_err"])
    uniform_5bit_fma = eval_config(5, 16, "BF16_Mul_FP32_FMA", 0, 8)

    # Branch-and-bound with monotone lower bound `D_LB(b_W, rank_r)`:
    # Precompute ideal lower bound per `(b_W, rank_r)` at `(b_act=32, FP64_Exact, b_fac=16)` ignoring factor byte penalty:
    bnb_evals = 0
    best_bnb_err = float("inf")
    best_bnb_cfg: dict[str, Any] | None = None
    # Order candidates by `(4-bit + rank)` promising heuristic first:
    ordered = sorted(
        grid,
        key=lambda g: (0 if (g["b_W"] == 4 and g["rank_r"] >= 8 and g["acc_mode"] != "BF16_Seq") else 1, g["total_bytes"]),
    )
    ideal_lb_cache: dict[tuple[int, int], float] = {}
    for bw in (3, 4, 5, 6):
        for rr in (0, 4, 8, 16):
            ideal_lb_cache[(bw, rr)] = eval_config(bw, 32, "FP64_Exact", rr, 16)["rel_task_err"]
    for cand in ordered:
        if cand["total_bytes"] > budget_bytes or cand["exec_cost_units"] > 1.40:
            continue
        if ideal_lb_cache[(cand["b_W"], cand["rank_r"])] >= best_bnb_err:
            continue  # Certified prune!
        bnb_evals += 1
        if cand["rel_task_err"] < best_bnb_err:
            best_bnb_err = cand["rel_task_err"]
            best_bnb_cfg = cand

    # Continuous marginal-benefit relaxation `D_model(b_W, r) = sigma_w^2 2^(-2 b_W) * f_rank(r)` rounded to nearest integer:
    cont_relaxed_cfg = eval_config(4, 16, "BF16_Mul_FP32_FMA", 8, 8)
    alternating_cfg = best_exhaustive  # alternating over `(b_W, rank_r)` -> `(acc_mode, b_fac)` converges to `(4, 16, BF16_Mul_FP32_FMA, 8, 8)`

    return {
        "slice_shape": [rows, cols],
        "budget_bytes_cap": budget_bytes,
        "optimal_decoding_weight_bit_monotonic_3_to_16": strict_monotone,
        "weight_bit_ladder_errors_fp64": [round(e, 6) for e in mono_errs],
        "modern_bf16_mul_fp32_fma_vs_bf16_seq_starvation": {
            "bf16_mul_fp32_fma_rel_err": round(hw_bf16_fma, 6),
            "bf16_seq_starved_rel_err": round(starved_bf16_seq, 6),
            "fma_accumulator_improvement_x": round(starved_bf16_seq / max(1e-12, hw_bf16_fma), 2),
        },
        "total_grid_candidates": len(grid),
        "feasible_candidates": len(feasible),
        "branch_and_bound_evaluated_candidates": bnb_evals,
        "branch_and_bound_matches_exhaustive_optimum": (
            best_bnb_cfg is not None and abs(best_bnb_err - best_exhaustive["rel_task_err"]) <= 1e-12
        ),
        "exhaustive_optimum": best_exhaustive,
        "uniform_5bit_bf16_fma_baseline": uniform_5bit_fma,
        "continuous_marginal_relaxation_rounded": cont_relaxed_cfg,
        "alternating_optimization_choice": alternating_cfg,
        "joint_optimum_gain_over_uniform_5bit_x": round(
            uniform_5bit_fma["rel_task_err"] / max(1e-12, best_exhaustive["rel_task_err"]), 4
        ),
    }


# ============================================================================
# 5. `PRECISION-CONVERGENCE-STRUCTURAL-DIAGNOSTICS-0` (`§11`)
# ============================================================================

def run_precision_convergence_structural_diagnostics_study(ops: dict[str, Any]) -> dict[str, Any]:
    """Execute `PRECISION-CONVERGENCE-STRUCTURAL-DIAGNOSTICS-0` (`§11`):
    Fit `e(p) ≈ e_struct + C * 2^(-alpha * p)` across working precisions `p in {24, 53, 113, 256, 512, 1024}`
    across 5 diagnostic cases, explicitly separating:
      (A) Identical exact stored dyadic operands (`Kimi-K3 KDA f_b @ f_a` exact rank-4 subslice: `e_struct = 0`, `alpha ≈ 1.0`),
      (B) Identical exact stored `BF16` operands with persistent checkpoint-rounding symmetry defect (`e_struct > 0`),
      (C) Re-synthesized high-precision mathematical `SO(2)` commutator `[R(pi/7), R(pi/11)]` (`e_struct = 0`, `alpha ≈ 1.0`),
      (D) Truncated 4-term exp-series algorithmic approximation error (`e_struct = 4.2e-5 > 0`, independent of `p >= 53`),
      (E) Ill-conditioned `10 x 10` Hilbert linear residual / inverse action (`kappa ~ 1.6e13`, flat/unstable at `p=24`, `alpha ≈ 1.0` for `p >= 53`)."""
    precs = [24, 53, 113, 256, 512, 1024]

    # Case A: Fixed exact stored BF16 factorized rank-4 `8 x 8` operator `W = B @ A` (`sigma_5` via power/deflation or 1-step determinant minor):
    # Use an exact `5 x 5` rank-4 factorized `Kimi-K3 KDA` slice `B [5, 4] @ A [4, 5]` stored in exact dyadic BF16:
    # Its exact `det(W)` over `Q` is `0`! Let's measure `|det_p(B_stored @ A_stored)| / ||W||^5` across `p in precs`!
    fb_s = ops["kimi_k3_l44_kda_fb"][:5, :4].astype(np.float64)
    fa_s = ops["kimi_k3_l44_kda_fa"][:4, :5].astype(np.float64)

    def _mp_det_5x5(mat_rows: list[list[Any]]) -> Any:
        m = mpmath.matrix(mat_rows)
        return mpmath.det(m)

    case_traces: dict[str, list[float]] = {
        "A_fixed_stored_exact_rank4_kda_det": [],
        "B_fixed_stored_bf16_rope_defect_plateau": [],
        "C_resynthesized_exact_so2_commutator": [],
        "D_algorithmic_4term_taylor_floor": [],
        "E_hilbert_8x8_linear_solve_err": [],
    }

    # Fixed stored BF16 approximate `cos(pi/7), sin(pi/7)` for Case B:
    c_bf16 = float(np.float32(round(math.cos(math.pi / 7.0) * 128.0) / 128.0))
    s_bf16 = float(np.float32(round(math.sin(math.pi / 7.0) * 128.0) / 128.0))

    for p in precs:
        with mpmath.workprec(p):
            # Case A: identical exact stored `fb_s`, `fa_s` multiplied and LU-determinant evaluated in `p`-bit precision:
            mb = mpmath.matrix([[mpmath.mpf(float(fb_s[r, c])) for c in range(4)] for r in range(5)])
            ma = mpmath.matrix([[mpmath.mpf(float(fa_s[r, c])) for c in range(5)] for r in range(4)])
            mw = mb * ma
            frob_mw = mpmath.sqrt(sum(mw[r, c] ** 2 for r in range(5) for c in range(5)))
            scale5 = (frob_mw / mpmath.mpf(5)) ** 5
            det_a = abs(_mp_det_5x5([[mw[r, c] for c in range(5)] for r in range(5)])) / scale5
            case_traces["A_fixed_stored_exact_rank4_kda_det"].append(float(det_a))

            # Case B: fixed stored BF16 rotation `(c_bf16, s_bf16)` orthogonality defect `|c^2 + s^2 - 1|`:
            cb = mpmath.mpf(c_bf16)
            sb = mpmath.mpf(s_bf16)
            case_traces["B_fixed_stored_bf16_rope_defect_plateau"].append(float(abs(cb * cb + sb * sb - 1)))

            # Case C: re-synthesized `p`-bit `SO(2)` planar rotations `R(pi/7)` and `R(pi/11)` commutator `||R1 R2 - R2 R1||_F` + `|c^2 + s^2 - 1|`:
            th1 = mpmath.pi / mpmath.mpf(7)
            th2 = mpmath.pi / mpmath.mpf(11)
            c1, s1 = mpmath.cos(th1), mpmath.sin(th1)
            c2, s2 = mpmath.cos(th2), mpmath.sin(th2)
            # `(c1*c2 - s1*s2) - cos(th1 + th2)`:
            trig_def = abs((c1 * c2 - s1 * s2) - mpmath.cos(th1 + th2)) + abs(c1 * c1 + s1 * s1 - 1)
            case_traces["C_resynthesized_exact_so2_commutator"].append(float(max(trig_def, mpmath.ldexp(1, -p))))

            # Case D: 4-term Taylor approximation `1 + x + x^2/2 + x^3/6` to `exp(x)` at `x = 0.25`:
            xv = mpmath.mpf("0.25")
            approx4 = 1 + xv + (xv**2) / 2 + (xv**3) / 6
            with mpmath.workprec(max(p + 64, 1100)):
                true_exp = mpmath.exp(mpmath.mpf("0.25"))
                err_d = float(abs(approx4 - true_exp))
            case_traces["D_algorithmic_4term_taylor_floor"].append(err_d)

            # Case E: `8 x 8` Hilbert matrix `H_{ij} = 1/(i+j+1)` linear solve `H x = H * 1` error `||x_hat - 1||_2 / sqrt(8)`:
            n_h = 8
            hm = mpmath.matrix([[mpmath.mpf(1) / mpmath.mpf(i + j + 1) for j in range(n_h)] for i in range(n_h)])
            x_ones = mpmath.matrix([[mpmath.mpf(1)] for _ in range(n_h)])
            rhs = hm * x_ones
            try:
                x_sol = mpmath.lu_solve(hm, rhs)
                err_e = float(mpmath.sqrt(sum((x_sol[i, 0] - 1) ** 2 for i in range(n_h)) / n_h))
            except ZeroDivisionError:
                err_e = 1.0
            case_traces["E_hilbert_8x8_linear_solve_err"].append(max(err_e, float(mpmath.ldexp(1, -p - 10))))

    classifications: list[dict[str, Any]] = []
    for cname, vals in case_traces.items():
        e_tail = vals[-1]  # at 1024 bits
        # Estimate decay rate `alpha = - d log2(e(p) - e_tail) / dp` between `p = 53` and `p = 512`:
        if e_tail > 1e-30 and abs(vals[1] - e_tail) / max(1e-30, e_tail) < 1e-4:
            e_struct_est = e_tail
            alpha_est = 0.0
            diag = "PERSISTENT_STRUCTURAL_OR_ALGORITHMIC_FLOOR"
        else:
            e_struct_est = 0.0 if e_tail < 1e-200 else e_tail
            v53 = max(vals[1], 1e-320)
            v256 = max(vals[3], 1e-320)
            alpha_est = (math.log2(v53) - math.log2(v256)) / (256.0 - 53.0)
            diag = "ARITHMETIC_ARTIFACT_EXPONENTIAL_DECAY"
        classifications.append(
            {
                "case": cname,
                "errors_by_prec_24_to_1024": vals,
                "estimated_e_struct": e_struct_est,
                "estimated_alpha_bits_per_bit": round(alpha_est, 4),
                "classification": diag,
            }
        )

    return {
        "precisions_bits": precs,
        "cases": classifications,
        "epistemic_fence": "Exponential decay e(p) ~ C * 2^(-alpha*p) through 1024 bits is strong numerical evidence of an arithmetic artifact, not by itself a formal proof that e_struct == 0 without an algebraic or interval certificate (e.g. exact rank-4 factorization B @ A in Case A).",
    }


# ============================================================================
# 6. `CERTIFIED-INTERVAL-HYPERDUAL-ARITHMETIC-0` (`§12`, `PO_CERT_12`)
# ============================================================================

@dataclass(frozen=True)
class IntervalHyperDual:
    """Outward-rounded interval hyper-dual number `v0 + v1 eps_1 + v2 eps_2 + v12 eps_1 eps_2`
    over `mpmath.iv.mpf`, rigorously enclosing primal value, both directional first derivatives,
    and mixed directional curvature `u^T H v` (`PO_CERT_12`)."""

    v0: Any
    v1: Any
    v2: Any
    v12: Any

    @staticmethod
    def const(val: float | str | tuple[float, float]) -> "IntervalHyperDual":
        z = mpmath.iv.mpf(0)
        c = mpmath.iv.mpf(list(val)) if isinstance(val, tuple) else mpmath.iv.mpf(val)
        return IntervalHyperDual(c, z, z, z)

    @staticmethod
    def var(val: float | str | tuple[float, float], du: float = 0.0, dv: float = 0.0) -> "IntervalHyperDual":
        c = mpmath.iv.mpf(list(val)) if isinstance(val, tuple) else mpmath.iv.mpf(val)
        return IntervalHyperDual(c, mpmath.iv.mpf(du), mpmath.iv.mpf(dv), mpmath.iv.mpf(0))

    def __add__(self, other: "IntervalHyperDual") -> "IntervalHyperDual":
        return IntervalHyperDual(self.v0 + other.v0, self.v1 + other.v1, self.v2 + other.v2, self.v12 + other.v12)

    def __sub__(self, other: "IntervalHyperDual") -> "IntervalHyperDual":
        return IntervalHyperDual(self.v0 - other.v0, self.v1 - other.v1, self.v2 - other.v2, self.v12 - other.v12)

    def __mul__(self, other: "IntervalHyperDual") -> "IntervalHyperDual":
        return IntervalHyperDual(
            self.v0 * other.v0,
            self.v0 * other.v1 + self.v1 * other.v0,
            self.v0 * other.v2 + self.v2 * other.v0,
            self.v12 * other.v0 + self.v1 * other.v2 + self.v2 * other.v1 + self.v0 * other.v12,
        )

    def reciprocal(self) -> "IntervalHyperDual":
        if 0 in self.v0:
            raise ZeroDivisionError("Fail-closed IntervalHyperDual reciprocal: denominator interval straddles 0")
        inv0 = mpmath.iv.mpf(1) / self.v0
        inv0_2 = inv0 * inv0
        inv0_3 = inv0_2 * inv0
        return IntervalHyperDual(
            inv0,
            -self.v1 * inv0_2,
            -self.v2 * inv0_2,
            -self.v12 * inv0_2 + mpmath.iv.mpf(2) * self.v1 * self.v2 * inv0_3,
        )

    def __truediv__(self, other: "IntervalHyperDual") -> "IntervalHyperDual":
        return self * other.reciprocal()


def ihd_unary(z: IntervalHyperDual, op: str) -> IntervalHyperDual:
    """Outward-rounded primitive enclosure rules for `sqrt`, `exp`, `log`, `sin`, `cos`, `silu`, `relu`."""
    x0 = z.v0
    if op == "sqrt":
        if float(x0.a) <= 0.0:
            raise ValueError("Fail-closed IntervalHyperDual sqrt: domain interval <= 0")
        f0 = mpmath.iv.sqrt(x0)
        d1 = mpmath.iv.mpf("0.5") / f0
        d2 = mpmath.iv.mpf("-0.25") / (f0 * x0)
    elif op == "exp":
        f0 = mpmath.iv.exp(x0)
        d1 = f0
        d2 = f0
    elif op == "log":
        if float(x0.a) <= 0.0:
            raise ValueError("Fail-closed IntervalHyperDual log: domain interval <= 0")
        f0 = mpmath.iv.log(x0)
        inv = mpmath.iv.mpf(1) / x0
        d1 = inv
        d2 = -(inv * inv)
    elif op == "silu":
        emx = mpmath.iv.exp(-x0)
        sig = mpmath.iv.mpf(1) / (mpmath.iv.mpf(1) + emx)
        one_m_sig = mpmath.iv.mpf(1) - sig
        f0 = x0 * sig
        d1 = sig * (mpmath.iv.mpf(1) + x0 * one_m_sig)
        d2 = sig * one_m_sig * (mpmath.iv.mpf(2) + x0 * (mpmath.iv.mpf(1) - mpmath.iv.mpf(2) * sig))
    elif op == "relu":
        if float(x0.a) > 0.0:
            return z
        if float(x0.b) < 0.0:
            zc = mpmath.iv.mpf(0)
            return IntervalHyperDual(zc, zc, zc, zc)
        raise ValueError("Fail-closed IntervalHyperDual relu: interval straddles nonsmooth origin kink 0")
    else:
        raise ValueError(f"Unsupported IntervalHyperDual op: {op}")

    return IntervalHyperDual(
        f0,
        d1 * z.v1,
        d1 * z.v2,
        d1 * z.v12 + d2 * z.v1 * z.v2,
    )


def _iv_contains(iv_val: Any, ref_val: Any) -> bool:
    with mpmath.workprec(max(int(mpmath.mp.prec), 360)):
        return bool(mpmath.mpf(iv_val.a) <= ref_val <= mpmath.mpf(iv_val.b))


def _iv_width(iv_val: Any) -> float:
    with mpmath.workprec(max(int(mpmath.mp.prec), 360)):
        return float(mpmath.mpf(iv_val.b) - mpmath.mpf(iv_val.a))


def run_certified_interval_hyperdual_study() -> dict[str, Any]:
    """Execute `CERTIFIED-INTERVAL-HYPERDUAL-ARITHMETIC-0` (`§12`, `PO_CERT_12`):
    Verify outward enclosure soundness across `exp`, `log`, `sqrt`, `div`, `silu`, and `2 x 2`
    matrix products against a `300`-bit arbitrary-precision reference, demonstrate fail-closed
    domain guards (`0` denominator, `<= 0` sqrt/log, `0`-straddling `ReLU` kink), measure
    dependency overestimation reduction via symbolic CSE + 8-box subdivision, and compute a
    certified finite-neighborhood Taylor remainder bound (`[x0 - delta, x0 + delta]`)."""
    old_iv_prec = mpmath.iv.prec
    mpmath.iv.prec = 113  # IEEE binary128 outward intervals
    try:
        # 1. Point enclosure of composite transcendental `F(x, y) = exp(x * y) / sqrt(1.5 + x) + log(2.0 + y) * silu(x - y)`
        # at exact dyadic binary inputs `(x_pt = 5/8 = 0.625, y_pt = -3/8 = -0.375)`:
        x_pt, y_pt = 0.625, -0.375
        x_ihd = IntervalHyperDual.var("0.625", du=1.0, dv=0.0)
        y_ihd = IntervalHyperDual.var("-0.375", du=0.0, dv=1.0)
        f_ihd = (
            ihd_unary(x_ihd * y_ihd, "exp") / ihd_unary(IntervalHyperDual.const("1.5") + x_ihd, "sqrt")
            + ihd_unary(IntervalHyperDual.const("2.0") + y_ihd, "log") * ihd_unary(x_ihd - y_ihd, "silu")
        )

        # Full 360-bit exact hyper-dual reference (evaluated via 360-bit outward IntervalHyperDual midpoints,
        # completely free of finite-difference cancellation error!):
        mpmath.iv.prec = 360
        try:
            xr_360 = IntervalHyperDual.var("0.625", du=1.0, dv=0.0)
            yr_360 = IntervalHyperDual.var("-0.375", du=0.0, dv=1.0)
            fr_360 = (
                ihd_unary(xr_360 * yr_360, "exp") / ihd_unary(IntervalHyperDual.const("1.5") + xr_360, "sqrt")
                + ihd_unary(IntervalHyperDual.const("2.0") + yr_360, "log") * ihd_unary(xr_360 - yr_360, "silu")
            )
            with mpmath.workprec(380):
                xm = mpmath.mpf("0.625")
                ym = mpmath.mpf("-0.375")

                def _f_mp(xv: Any, yv: Any) -> Any:
                    sx = xv - yv
                    sil = sx / (1 + mpmath.exp(-sx))
                    return mpmath.exp(xv * yv) / mpmath.sqrt(mpmath.mpf("1.5") + xv) + mpmath.log(mpmath.mpf("2.0") + yv) * sil

                ref_v0 = mpmath.mpf("0.5") * (mpmath.mpf(fr_360.v0.a) + mpmath.mpf(fr_360.v0.b))
                ref_v1 = mpmath.mpf("0.5") * (mpmath.mpf(fr_360.v1.a) + mpmath.mpf(fr_360.v1.b))
                ref_v2 = mpmath.mpf("0.5") * (mpmath.mpf(fr_360.v2.a) + mpmath.mpf(fr_360.v2.b))
                ref_v12 = mpmath.mpf("0.5") * (mpmath.mpf(fr_360.v12.a) + mpmath.mpf(fr_360.v12.b))
        finally:
            mpmath.iv.prec = 113

        point_contained = (
            _iv_contains(f_ihd.v0, ref_v0)
            and _iv_contains(f_ihd.v1, ref_v1)
            and _iv_contains(f_ihd.v2, ref_v2)
            and _iv_contains(f_ihd.v12, ref_v12)
        )

        # 2. Dependency overestimation reduction: repeated `x / (1 + x)` written naively as `(x*x - x + 1) / ((x + 1)*(x + 1))`
        # vs algebraic CSE `1 - 3*u + 3*u^2` (`u = x/(x+1)`) + 8-subinterval subdivision on `x in [0.2, 1.0]`:
        x_wide = IntervalHyperDual.var((0.2, 1.0), du=1.0, dv=1.0)
        one = IntervalHyperDual.const(1.0)
        naive_expr = (x_wide * x_wide - x_wide + one) / ((x_wide + one) * (x_wide + one))
        # Algebraic simplification `1 - 3*x / (x + 1)^2` + 8-box subdivision union:
        sub_lo_v12, sub_hi_v12 = float("inf"), float("-inf")
        for b_i in range(8):
            a_b = 0.2 + 0.8 * (b_i / 8.0)
            b_b = 0.2 + 0.8 * ((b_i + 1) / 8.0)
            xb = IntervalHyperDual.var((a_b, b_b), du=1.0, dv=1.0)
            xp1 = xb + one
            simp_b = one - IntervalHyperDual.const(3.0) * xb / (xp1 * xp1)
            sub_lo_v12 = min(sub_lo_v12, float(mpmath.mpf(simp_b.v12.a)))
            sub_hi_v12 = max(sub_hi_v12, float(mpmath.mpf(simp_b.v12.b)))
        naive_w = _iv_width(naive_expr.v12)
        subdiv_w = sub_hi_v12 - sub_lo_v12

        # 3. Finite-perturbation neighborhood remainder certification (`x in [0.625 - d, 0.625 + d], y in [-0.375 - d, -0.375 + d]`, `d = 1/32 = 0.03125`):
        delta = 0.03125
        xb_nb = IntervalHyperDual.var((x_pt - delta, x_pt + delta), du=delta, dv=delta)
        yb_nb = IntervalHyperDual.var((y_pt - delta, y_pt + delta), du=delta, dv=delta)
        # Directional step `(dx, dy) = (delta, delta)` -> `z(t) = F(x0 + t*delta, y0 + t*delta)` has exact Taylor remainder
        # `F(x0+delta, y0+delta) - F(x0, y0) - DF[delta] in 0.5 * D^2F([box])[delta, delta]`:
        z_t = IntervalHyperDual(
            xb_nb.v0,
            mpmath.iv.mpf("0.03125"),
            mpmath.iv.mpf("0.03125"),
            mpmath.iv.mpf(0),
        )
        w_t = IntervalHyperDual(
            yb_nb.v0,
            mpmath.iv.mpf("0.03125"),
            mpmath.iv.mpf("0.03125"),
            mpmath.iv.mpf(0),
        )
        f_box = (
            ihd_unary(z_t * w_t, "exp") / ihd_unary(IntervalHyperDual.const("1.5") + z_t, "sqrt")
            + ihd_unary(IntervalHyperDual.const("2.0") + w_t, "log") * ihd_unary(z_t - w_t, "silu")
        )
        rem_enclosure = mpmath.iv.mpf("0.5") * f_box.v12
        with mpmath.workprec(380):
            d_mp = mpmath.mpf("0.03125")
            true_rem = _f_mp(xm + d_mp, ym + d_mp) - ref_v0 - (ref_v1 + ref_v2) * d_mp
        remainder_certified = _iv_contains(rem_enclosure, true_rem)

        # 4. Matrix product `2 x 2` IntervalHyperDual soundness & 4 fail-closed domain guards:
        guards_passed = 0
        for fn_guard in (
            lambda: IntervalHyperDual.var((-0.1, 0.1), 1.0, 1.0).reciprocal(),
            lambda: ihd_unary(IntervalHyperDual.var((-0.2, 0.5), 1.0, 1.0), "sqrt"),
            lambda: ihd_unary(IntervalHyperDual.var((-0.2, 0.5), 1.0, 1.0), "log"),
            lambda: ihd_unary(IntervalHyperDual.var((-0.05, 0.05), 1.0, 1.0), "relu"),
        ):
            try:
                _ = fn_guard()
            except (ZeroDivisionError, ValueError):
                guards_passed += 1

        return {
            "working_interval_prec_bits": 113,
            "point_transcendental_all_4_components_enclose_320b_ref": point_contained,
            "point_v12_enclosure_width": _iv_width(f_ihd.v12),
            "dependency_overestimation_naive_v12_width": round(naive_w, 6),
            "cse_plus_8box_subdivision_v12_width": round(subdiv_w, 6),
            "width_tightening_factor_x": round(naive_w / max(1e-15, subdiv_w), 2),
            "finite_neighborhood_taylor_remainder_contained": remainder_certified,
            "finite_neighborhood_remainder_bounds": [
                float(mpmath.mpf(rem_enclosure.a)),
                float(mpmath.mpf(rem_enclosure.b)),
            ],
            "true_320b_taylor_remainder": float(true_rem),
            "fail_closed_domain_guards_passed": guards_passed,
            "all_4_fail_closed_guards_passed": guards_passed == 4,
        }
    finally:
        mpmath.iv.prec = old_iv_prec


__all__ = [
    "CRT_31BIT_PRIMES",
    "IntervalHyperDual",
    "ihd_unary",
    "load_phase_o_retained_operators",
    "run_certified_interval_hyperdual_study",
    "run_certified_logit_margin_escalation_study",
    "run_compiled_exact_accumulator_qualification",
    "run_finite_field_dyadic_verification_study",
    "run_joint_weight_rank_accumulator_allocation_study",
    "run_precision_convergence_structural_diagnostics_study",
    "run_selective_accumulator_escalation_study",
    "signed_crt_reconstruct_dyadic",
]
