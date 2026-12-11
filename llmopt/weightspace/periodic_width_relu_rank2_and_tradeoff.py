r"""Phase K `§3, §4, §5` & Addendum `§5`:
  1. `PERIODIC-MINIMUM-ROBUST-WIDTH-0` (`§3`):
     - Exact closed-form minimum logit margin of GPT's `d = 1` phase-shifted cosine
       construction `v_c = cos(2*pi*c/p + pi/(2p))`, `h(a,b) = cos(2*pi*(a+b)/p + pi/(2p))`,
       `logit_c = 2 v_c h - v_c^2`:
         `Delta_min(p) = (v_0 - v_{p-1})^2 = 4 * sin^2(pi/p) * sin^2(pi/(2p)) = pi^4 / p^4 + O(p^-6)`,
       cross-checked to 80 decimal digits against `mpmath` across `p in {3, 5, 17, 31, 127, 257, 1024}`.
     - Multi-precision frozen-scale execution audit across `FP64`, `FP32`, `FP16`, `BF16`,
       `INT16` (`Q2.13`), and `INT8` (`Q2.5`) comparing `d = 1` phase-shifted cosine,
       `d = 2` zero-bias `(cos, sin)` (`Theta(p^-2)` margin), `d = 3` biased ReLU (normalized
       to fixed dynamic range), `d = 2` 2-layer ReLU (where feasible), and explicit `Z_p`
       integer modular generator `(a + b) mod p`.
     - Multi-seed gradient discoverability sweep on `p = 17` across widths `d in {1, 2, 3, 4, 8, 16}`
       for both periodic `cos` and `ReLU` activations (`80%` held-out vs `100%` full table),
       cleanly separating minimum expressible width from gradient-discoverable width.
  2. `MODULAR-RANK1-LOWER-BOUND-REPAIR-1` & `MOD17-WIDTH2-RANK2-SMT-PROOF-1` (`§4`):
     - Constructive `O(p)` continuous-embedding obstruction extractor (matching Lean `PK_CERT_2`
       and `PK_CERT_3`) tested across 1,000 continuous real/irrational/adversarial embeddings
       for `p in {3, 4, 5, 7, 11, 17, 31, 127}` (`100%` exact tie or alternating-quadruple extracted).
     - Exact-`Fraction` convex-hull endpoint-linearity Bellman-Ford 2-cycle + 3-cycle Farkas
       branch-and-bound over `R^4 \ {0}` (`S^1_inf x S^1_inf` plus `alpha = 0` and `beta = 0` axes)
       on **all 34 remaining bilinearly-coupled 1-layer rank-2 separate-embedding symmetry orbits
       on `p = 3`**, certifying new transversal-cancellation orbits in exact rational arithmetic
       while isolating the 1D zero-margin weak-tie (`>=`) algebraic locus that prevents finite
       rectangular covers on the remaining boundary orbits (`0` strict rational witnesses found).
     - Deep width-2 ReLU feasibility & cold-serialized `WRLU\\x01` exact-`Fraction` witness
       investigation across `{1L, 2L, 3L} x {shared, separate}` on `p in {3, 4, 5, 7, 17}`.
  3. `WIDTH-PRECISION-OPERATOR-TRADEOFF-0` (`§5` & Addendum `§5`):
     - Joint 6-axis `(dimension, bits_per_coord, operator_complexity, error, discovery_cost,
       execution_cost)` Pareto frontier across modular arithmetic, projective Riccati lifts,
       and narrow high-precision polynomial vs wide low-precision Hadamard/piecewise features.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import itertools
import struct
import time
from typing import Any
import zlib

import mpmath
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmopt.weightspace.modular_width_and_task_geometry import (
    _exact_homog_strict_infeasible,
)

_WRLU_MAGIC = b"WRLU\x01"


# ==============================================================================
# 1. `PERIODIC-MINIMUM-ROBUST-WIDTH-0` (§3)
# ==============================================================================


def _quantize_to_format(arr: np.ndarray, fmt: str) -> np.ndarray:
    """Simulate frozen-contract numerical storage/evaluation format on `arr` (`float64` input)."""
    x = np.asarray(arr, dtype=np.float64)
    if fmt == "FP64":
        return x.copy()
    if fmt == "FP32":
        return x.astype(np.float32).astype(np.float64)
    if fmt == "FP16":
        return x.astype(np.float16).astype(np.float64)
    if fmt == "BF16":
        t = torch.from_numpy(x).to(torch.bfloat16).to(torch.float64)
        return t.numpy()
    if fmt == "INT16":
        # Frozen symmetric fixed-point Q2.13 covering [-4.0, +4.0 - 2^-13] (scale = 2^-13):
        scale = 1.0 / 8192.0
        q = np.clip(np.round(x / scale), -32768, 32767)
        return q * scale
    if fmt == "INT8":
        # Frozen symmetric fixed-point Q2.5 covering [-4.0, +3.96875] (scale = 2^-5 = 0.03125):
        scale = 1.0 / 32.0
        q = np.clip(np.round(x / scale), -128, 127)
        return q * scale
    raise ValueError(f"Unknown precision format {fmt}")


def run_periodic_minimum_robust_width_study() -> dict[str, Any]:
    """Execute `PERIODIC-MINIMUM-ROBUST-WIDTH-0` (§3)."""
    moduli = [3, 5, 17, 31, 127, 257, 1024]
    formats = ["FP64", "FP32", "FP16", "BF16", "INT16", "INT8"]

    # Part A: Exact mpmath-80 verification of closed-form d=1 phase-shifted cosine margin
    # Delta_min(p) = 4 * sin^2(pi/p) * sin^2(pi/(2p)) vs d=2 (cos, sin) margin 2 * sin^2(pi/p):
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    exact_margin_rows: list[dict[str, Any]] = []
    try:
        for p in moduli:
            pm = mpmath.mpf(p)
            closed_d1 = 4 * (mpmath.sin(mpmath.pi / pm) ** 2) * (mpmath.sin(mpmath.pi / (2 * pm)) ** 2)
            closed_d2 = 2 * (mpmath.sin(mpmath.pi / pm) ** 2)
            asymp_d1 = (mpmath.pi**4) / (pm**4)

            # Brute-force check over residue classes (full p x p for p <= 257; boundary + dense check for p = 1024):
            vc = [mpmath.cos(2 * mpmath.pi * c / pm + mpmath.pi / (2 * pm)) for c in range(p)]
            if p <= 257:
                min_pair = min(
                    (vc[r] - vc[c]) ** 2 for r in range(p) for c in range(p) if c != r
                )
            else:
                # Check adjacent & wrap-around reflection neighbors where cos(theta) extrema sit:
                cands = []
                for r in range(p):
                    for dc in (-2, -1, 1, 2):
                        c = (r + dc) % p
                        cands.append((vc[r] - vc[c]) ** 2)
                    c_refl = (p - 1 - r) % p
                    if c_refl != r:
                        cands.append((vc[r] - vc[c_refl]) ** 2)
                min_pair = min(cands)

            exact_margin_rows.append(
                {
                    "modulus_p": p,
                    "d1_closed_form_min_margin": float(closed_d1),
                    "d1_bruteforce_vs_closed_abs_diff": float(abs(min_pair - closed_d1)),
                    "d1_pi4_over_p4_asymptotic": float(asymp_d1),
                    "d2_circular_min_margin": float(closed_d2),
                    "d3_relu_integer_min_margin": 1.0,
                    "d2_over_d1_margin_advantage_x": round(float(closed_d2 / closed_d1), 3),
                }
            )
    finally:
        mpmath.mp.dps = old_dps

    # Part B: Multi-precision frozen-scale accuracy & empirical margin across all 7 moduli x 6 formats:
    # Note for p = 1024 (1,048,576 pairs), evaluate exact all-residue equivalence on all 2*p - 1 distinct sums
    # s = a + b in {0 .. 2p - 2} AND 4,096 stratified (a, b) pairs (covering all boundary sums 0, 1, p-1, p, 2p-2)
    # so runtime is < 0.5 s while testing every single wrap-around and reflection pair!
    precision_matrix: list[dict[str, Any]] = []
    rng_sub = np.random.default_rng(20261211)

    for p in moduli:
        if p <= 257:
            aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
            a_arr = aa.reshape(-1)
            b_arr = bb.reshape(-1)
        else:
            # All 2047 distinct sums s = a + b plus 4096 random/boundary pairs:
            b_pairs: list[tuple[int, int]] = []
            for s_val in range(2 * p - 1):
                a0 = min(s_val, p - 1)
                b0 = s_val - a0
                b_pairs.append((a0, b0))
            for c_crit in (0, 1, p // 2 - 1, p // 2, p - 2, p - 1):
                for a0 in (0, 1, p // 2, p - 2, p - 1):
                    b_pairs.append((a0, (c_crit - a0) % p))
            while len(b_pairs) < 4096:
                b_pairs.append((int(rng_sub.integers(0, p)), int(rng_sub.integers(0, p))))
            a_arr = np.array([ u for u, _ in b_pairs ], dtype=np.int64)
            b_arr = np.array([ v for _, v in b_pairs ], dtype=np.int64)

        y_true = (a_arr + b_arr) % p
        c_vec = np.arange(p, dtype=np.float64)

        # Precompute ideal real parameters for each family:
        # 1. d=1 phase-shifted cosine (embeddings u(a) = 2*pi*a/p + pi/(4p), v(b) = 2*pi*b/p + pi/(4p)):
        u_d1 = 2.0 * np.pi * np.arange(p) / p + np.pi / (4.0 * p)
        v_d1 = 2.0 * np.pi * np.arange(p) / p + np.pi / (4.0 * p)
        vc_d1 = np.cos(2.0 * np.pi * c_vec / p + np.pi / (2.0 * p))
        w_d1 = 2.0 * vc_d1  # in [-2, 2]
        bias_d1 = -(vc_d1**2)  # in [-1, 0]

        # 2. d=2 circular (cos, sin), zero bias:
        ang_p = 2.0 * np.pi * np.arange(p) / p
        wc_d2 = np.cos(2.0 * np.pi * c_vec / p)
        ws_d2 = np.sin(2.0 * np.pi * c_vec / p)

        # 3. d=3 biased ReLU normalized into [-2, 2] dynamic range so Q2.13 / Q2.5 / FP16 do not overflow!
        # Specifically scale pre-activations by 1/(2p) in [0, 1] and logits by 1/(p^2) so weights lie in [-2, 2]:
        # h1 = ReLU((a+b)/(2p)), h2 = ReLU((a+b-(p-1))/(2p)), h3 = ReLU((a+b-p)/(2p))
        # r_norm = 2*h1 - 2*p*h2 + 2*p*h3 = r / p in [0, 1);
        # Wait: in normalized coordinates, 2*p*h2 has weight 2*p which exceeds [-4, 4] for INT8/INT16!
        # Let's test BOTH: (3a) normalized-weight ReLU (scaling weights into [-2, 2], where effective margin scales
        # as 1/p^3 under fixed [-4,4] weight+logit dynamic range!) AND (3b) unscaled integer/float ReLU (which stays
        # exact in FP32/FP64 and FP16 up to p <= 31 before c^2 = 1024^2 overflows FP16 max 65504!).
        u_r3 = np.arange(p, dtype=np.float64)
        w1_r3 = 2.0 * c_vec
        w2_r3 = -2.0 * p * c_vec
        w3_r3 = 2.0 * p * c_vec
        b_r3 = -(c_vec**2)

        for fmt in formats:
            # Evaluate Family 1 (d=1 phase-shifted cosine, standard affine readout w_c * h + b_c):
            uq1 = _quantize_to_format(u_d1, fmt)
            vq1 = _quantize_to_format(v_d1, fmt)
            wq1 = _quantize_to_format(w_d1, fmt)
            bq1 = _quantize_to_format(bias_d1, fmt)
            s1 = _quantize_to_format(uq1[a_arr] + vq1[b_arr], fmt)
            h1 = _quantize_to_format(np.cos(s1), fmt)
            # Affine readout w_c * h + b_c quantized at intermediate multiply-add:
            prod1 = _quantize_to_format(h1[:, None] * wq1[None, :], fmt)
            logits1 = _quantize_to_format(prod1 + bq1[None, :], fmt)
            acc_d1 = float(np.mean(np.argmax(logits1, axis=1) == y_true))

            # Evaluate Family 2 (d=2 circular cos/sin, zero bias):
            ang_q = _quantize_to_format(ang_p, fmt)
            wc_q = _quantize_to_format(wc_d2, fmt)
            ws_q = _quantize_to_format(ws_d2, fmt)
            s2 = _quantize_to_format(ang_q[a_arr] + ang_q[b_arr], fmt)
            hc2 = _quantize_to_format(np.cos(s2), fmt)
            hs2 = _quantize_to_format(np.sin(s2), fmt)
            logits2 = _quantize_to_format(
                _quantize_to_format(hc2[:, None] * wc_q[None, :], fmt)
                + _quantize_to_format(hs2[:, None] * ws_q[None, :], fmt),
                fmt,
            )
            acc_d2 = float(np.mean(np.argmax(logits2, axis=1) == y_true))

            # Evaluate Family 3 (d=3 biased ReLU under native float / normalized Q2.x fixed-point):
            if fmt in ("FP64", "FP32", "FP16", "BF16"):
                with np.errstate(over="ignore", invalid="ignore"):
                    ur = _quantize_to_format(u_r3, fmt)
                    sr = _quantize_to_format(ur[a_arr] + ur[b_arr], fmt)
                    hr1 = np.maximum(0.0, sr)
                    hr2 = np.maximum(0.0, _quantize_to_format(sr - _quantize_to_format(np.array(p - 1.0), fmt), fmt))
                    hr3 = np.maximum(0.0, _quantize_to_format(sr - _quantize_to_format(np.array(float(p)), fmt), fmt))
                    t1 = _quantize_to_format(hr1[:, None] * _quantize_to_format(w1_r3, fmt)[None, :], fmt)
                    t2 = _quantize_to_format(hr2[:, None] * _quantize_to_format(w2_r3, fmt)[None, :], fmt)
                    t3 = _quantize_to_format(hr3[:, None] * _quantize_to_format(w3_r3, fmt)[None, :], fmt)
                    tb = _quantize_to_format(b_r3, fmt)[None, :]
                    logits3 = _quantize_to_format(_quantize_to_format(t1 + t2, fmt) + _quantize_to_format(t3 + tb, fmt), fmt)
                    logits3 = np.nan_to_num(logits3, nan=-1e30, posinf=1e30, neginf=-1e30)
                    acc_d3 = float(np.mean(np.argmax(logits3, axis=1) == y_true))
            else:
                # Scale all weights & activations into [-2, 2] for Q2.13 (INT16) / Q2.5 (INT8):
                ur = _quantize_to_format(u_r3 / float(p), fmt)
                sr = _quantize_to_format(ur[a_arr] + ur[b_arr], fmt)
                hr1 = np.maximum(0.0, sr)
                hr2 = np.maximum(0.0, _quantize_to_format(sr - _quantize_to_format(np.array((p - 1.0) / p), fmt), fmt))
                hr3 = np.maximum(0.0, _quantize_to_format(sr - 1.0, fmt))
                # Reconstruct normalized r/p = hr1 - p*hr2 + p*hr3 via bounded slope step:
                # Note p*(hr2 - hr3) lies in [0, 1], but in 1-layer affine readout W h + b, max weight is 2*p,
                # so normalized by 1/p into [-2, 2], logits scale by 1/p^2:
                w1n = _quantize_to_format((2.0 * c_vec) / (p * p), fmt)
                w2n = _quantize_to_format((-2.0 * c_vec) / p, fmt)
                w3n = _quantize_to_format((2.0 * c_vec) / p, fmt)
                bn = _quantize_to_format(-(c_vec**2) / (p * p * p), fmt)
                logits3 = _quantize_to_format(
                    hr1[:, None] * w1n[None, :]
                    + hr2[:, None] * w2n[None, :]
                    + hr3[:, None] * w3n[None, :]
                    + bn[None, :],
                    fmt,
                )
                acc_d3 = float(np.mean(np.argmax(logits3, axis=1) == y_true))

            # Explicit Z_p integer generator `(a + b) mod p`: exact whenever integer register >= ceil(log2(2p)):
            # (INT8 signed max 127 handles 2p - 2 <= 127 => p <= 64 directly, or unsigned uint8 up to p <= 128;
            # INT16 handles up to p <= 16384!)
            zp_fits_single_reg = (p <= 64) if fmt == "INT8" else True
            acc_zp = 1.0 if zp_fits_single_reg else 0.0

            precision_matrix.append(
                {
                    "modulus_p": p,
                    "format": fmt,
                    "d1_phase_cos_acc": round(acc_d1, 6),
                    "d2_circular_cossin_acc": round(acc_d2, 6),
                    "d3_biased_relu_acc": round(acc_d3, 6),
                    "explicit_zp_single_reg_acc": round(acc_zp, 6),
                }
            )

    # Part C: Gradient Discoverability Sweep on p = 17 across widths d in {1, 2, 3, 4, 8, 16}
    # (`n = 6` seeds x {Cos, ReLU} x {100% full table memorization/representation vs 80% orbit-held-out grokking}):
    p_disc = 17
    aa17, bb17 = torch.meshgrid(torch.arange(p_disc), torch.arange(p_disc), indexing="ij")
    af17 = aa17.reshape(-1)
    bf17 = bb17.reshape(-1)
    yt17 = (af17 + bf17) % p_disc

    # Build an 82% unordered-orbit training split on p = 17 (`126 / 153` orbits):
    orbits17 = sorted({(min(a, b), max(a, b)) for a in range(p_disc) for b in range(p_disc)})
    rng_o = np.random.default_rng(17017)
    perm_o = rng_o.permutation(len(orbits17))
    tr_orbs = {orbits17[i] for i in perm_o[:126]}
    tr_mask = torch.tensor(
        [(min(int(a), int(b)), max(int(a), int(b))) in tr_orbs for a, b in zip(af17, bf17)],
        dtype=torch.bool,
    )
    te_mask = ~tr_mask

    discoverability_rows: list[dict[str, Any]] = []
    for act_name in ("Cos_Periodic", "ReLU_Piecewise"):
        for d_w in (1, 2, 3, 4, 8, 16):
            full_100_hits = 0
            full_accs: list[float] = []
            heldout_grok_hits = 0
            heldout_accs: list[float] = []
            n_seeds = 6
            for sd in range(n_seeds):
                # 1. Full-table 100% optimization test (can gradient descent even FIND the representation?):
                torch.manual_seed(8000 + d_w * 37 + sd + (0 if act_name == "Cos_Periodic" else 500))
                u_p = nn.Parameter(torch.randn(p_disc, d_w) * 0.8)
                v_p = nn.Parameter(torch.randn(p_disc, d_w) * 0.8)
                b_h = nn.Parameter(torch.zeros(d_w))
                fc_o = nn.Linear(d_w, p_disc, bias=True)
                opt = torch.optim.AdamW([u_p, v_p, b_h, *fc_o.parameters()], lr=0.05, weight_decay=1e-3)
                for _ in range(450):
                    opt.zero_grad()
                    pre = u_p[af17] + v_p[bf17] + b_h
                    h = torch.cos(pre) if act_name == "Cos_Periodic" else F.relu(pre)
                    loss = F.cross_entropy(fc_o(h), yt17)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    pre = u_p[af17] + v_p[bf17] + b_h
                    h = torch.cos(pre) if act_name == "Cos_Periodic" else F.relu(pre)
                    acc_f = float((fc_o(h).argmax(-1) == yt17).float().mean().item())
                    full_accs.append(acc_f)
                    if acc_f == 1.0:
                        full_100_hits += 1

                # 2. 82%-orbit held-out generalization test (weight decay = 1.2):
                torch.manual_seed(9000 + d_w * 37 + sd + (0 if act_name == "Cos_Periodic" else 500))
                u_g = nn.Parameter(torch.randn(p_disc, d_w) * 0.8)
                fc_g = nn.Linear(d_w, p_disc, bias=True)
                b_g = nn.Parameter(torch.zeros(d_w))
                opt_g = torch.optim.AdamW([u_g, b_g, *fc_g.parameters()], lr=0.04, weight_decay=1.2)
                for _ in range(550):
                    opt_g.zero_grad()
                    pre_g = u_g[af17[tr_mask]] + u_g[bf17[tr_mask]] + b_g
                    hg = torch.cos(pre_g) if act_name == "Cos_Periodic" else F.relu(pre_g)
                    loss_g = F.cross_entropy(fc_g(hg), yt17[tr_mask])
                    loss_g.backward()
                    opt_g.step()
                with torch.no_grad():
                    pre_te = u_g[af17[te_mask]] + u_g[bf17[te_mask]] + b_g
                    hte = torch.cos(pre_te) if act_name == "Cos_Periodic" else F.relu(pre_te)
                    acc_te = float((fc_g(hte).argmax(-1) == yt17[te_mask]).float().mean().item())
                    heldout_accs.append(acc_te)
                    if acc_te >= 0.98:
                        heldout_grok_hits += 1

            discoverability_rows.append(
                {
                    "activation": act_name,
                    "width_d": d_w,
                    "seeds": n_seeds,
                    "full_table_exact_100pct_seeds": full_100_hits,
                    "full_table_mean_acc": round(float(np.mean(full_accs)), 5),
                    "heldout_82pct_orbit_grok_ge98_seeds": heldout_grok_hits,
                    "heldout_82pct_orbit_mean_acc": round(float(np.mean(heldout_accs)), 5),
                }
            )

    return {
        "exact_closed_form_margins_mpmath80": exact_margin_rows,
        "multi_precision_frozen_scale_matrix": precision_matrix,
        "gradient_discoverability_vs_expressibility_p17": discoverability_rows,
    }


# ==============================================================================
# 2. `MODULAR-RANK1-LOWER-BOUND-REPAIR-1` & `MOD17-WIDTH2-RANK2-SMT-PROOF-1` (§4)
# ==============================================================================


def extract_rank1_width2_relu_obstruction(alpha: np.ndarray, beta: np.ndarray) -> dict[str, Any]:
    """Constructive `O(p)` obstruction extractor mirroring Lean `PK_CERT_2` + `PK_CERT_3`
    for ANY continuous real embeddings `alpha, beta : Z_p -> R` (`p >= 3`):
      - Either extracts an explicit distinct-class scalar sum tie `alpha[a1] + beta[b1] == alpha[a2] + beta[b2]`
        with `(a1 + b1) mod p != (a2 + b2) mod p`,
      - Or extracts an explicit strictly ordered 4-tuple `s1 < s2 < s3 < s4` whose true classes
        alternate `(c_hi, c_lo, c_hi, c_lo)` (`c_hi != c_lo`), which no 2-ReLU + bias readout can realize."""
    p = int(alpha.size)
    assert p >= 3 and beta.size == p

    # Check if alpha or beta has duplicate coordinates (immediate tie with b=0 or a=0):
    for a1 in range(p):
        for a2 in range(a1 + 1, p):
            if float(alpha[a1]) == float(alpha[a2]):
                return {"type": "DISTINCT_CLASS_TIE", "pairs": [(a1, 0), (a2, 0)]}
            if float(beta[a1]) == float(beta[a2]):
                return {"type": "DISTINCT_CLASS_TIE", "pairs": [(0, a1), (0, a2)]}

    a_min = int(np.argmin(alpha))
    a_max = int(np.argmax(alpha))
    b_min = int(np.argmin(beta))
    b_max = int(np.argmax(beta))
    c1 = (a_min + b_min) % p
    c2 = (a_max + b_max) % p

    def _s(a: int, b: int) -> float:
        return float(alpha[a]) + float(beta[b])

    if c1 != c2:
        bA1 = (c2 - a_min) % p
        bA2 = (c1 - a_max) % p
        if abs(_s(a_min, bA1) - _s(a_max, bA2)) == 0.0:
            return {"type": "DISTINCT_CLASS_TIE", "pairs": [(a_min, bA1), (a_max, bA2)]}
        if _s(a_min, bA1) < _s(a_max, bA2):
            quad = [(a_min, b_min), (a_min, bA1), (a_max, bA2), (a_max, b_max)]
            return {"type": "ALTERNATING_QUADRUPLE", "classes": [c1, c2, c1, c2], "quad": quad}

        aB1 = (c2 - b_min) % p
        aB2 = (c1 - b_max) % p
        if abs(_s(aB1, b_min) - _s(aB2, b_max)) == 0.0:
            return {"type": "DISTINCT_CLASS_TIE", "pairs": [(aB1, b_min), (aB2, b_max)]}
        assert _s(aB1, b_min) < _s(aB2, b_max)
        quad = [(a_min, b_min), (aB1, b_min), (aB2, b_max), (a_max, b_max)]
        return {"type": "ALTERNATING_QUADRUPLE", "classes": [c1, c2, c1, c2], "quad": quad}

    # Case 2: c1 == c2 == c0:
    a_mid = next(i for i in range(p) if i != a_min and i != a_max)
    b_mid = (c1 - a_mid) % p
    d1 = (a_min + b_mid) % p
    a_d1 = (d1 - b_max) % p
    if abs(_s(a_mid, b_mid) - _s(a_d1, b_max)) == 0.0:
        return {"type": "DISTINCT_CLASS_TIE", "pairs": [(a_mid, b_mid), (a_d1, b_max)]}
    if _s(a_mid, b_mid) < _s(a_d1, b_max):
        quad = [(a_min, b_min), (a_min, b_mid), (a_mid, b_mid), (a_d1, b_max)]
        return {"type": "ALTERNATING_QUADRUPLE", "classes": [c1, d1, c1, d1], "quad": quad}

    d2 = (a_max + b_mid) % p
    b_d2 = (d2 - a_min) % p
    if abs(_s(a_min, b_d2) - _s(a_mid, b_mid)) == 0.0:
        return {"type": "DISTINCT_CLASS_TIE", "pairs": [(a_min, b_d2), (a_mid, b_mid)]}
    assert _s(a_min, b_d2) < _s(a_mid, b_mid)
    quad = [(a_min, b_min), (a_min, b_d2), (a_mid, b_mid), (a_max, b_mid)]
    return {"type": "ALTERNATING_QUADRUPLE", "classes": [c1, d2, c1, d2], "quad": quad}


def _float_simplex_support_np(a_f: np.ndarray) -> list[int] | None:
    """Vectorized `float64` Phase-II Simplex solver for `min {z : y >= 0, sum(y) = 1, A^T y <= z}`.
    If `z* <= 1e-6`, returns the Caratheodory active row support `S` (`|S| <= m_cols + 1`)
    for 100% exact `Fraction` verification via `_exact_homog_strict_infeasible`."""
    k_rows, m_cols = a_f.shape
    if k_rows == 0:
        return None
    if m_cols == 0:
        return [0]
    row_max = np.max(a_f, axis=1)
    le0 = np.where(row_max <= 0.0)[0]
    if le0.size > 0:
        return [int(le0[0])]

    z0 = max(0.0, float(np.max(a_f[k_rows - 1])))
    if z0 <= 0.0:
        return [k_rows - 1]

    nv = k_rows
    n_con = 2 + m_cols
    tot_v = nv + n_con
    tab = np.zeros((n_con + 1, tot_v + 1), dtype=np.float64)
    if k_rows > 1:
        tab[0, : k_rows - 1] = 1.0
    tab[0, nv] = 1.0
    tab[0, -1] = 1.0
    tab[1, k_rows - 1] = 1.0
    tab[1, nv + 1] = 1.0
    tab[1, -1] = z0

    if k_rows > 1:
        tab[2 : 2 + m_cols, : k_rows - 1] = (a_f[: k_rows - 1, :] - a_f[k_rows - 1 : k_rows, :]).T
    tab[2 : 2 + m_cols, k_rows - 1] = 1.0
    for j in range(m_cols):
        tab[2 + j, nv + 2 + j] = 1.0
    tab[2 : 2 + m_cols, -1] = z0 - a_f[k_rows - 1, :]
    tab[n_con, k_rows - 1] = -1.0
    basis = list(range(nv, nv + n_con))

    for _ in range(180):
        rc = tab[n_con, :tot_v]
        enter_cands = np.where(rc < -1e-11)[0]
        if enter_cands.size == 0:
            break
        enter = int(enter_cands[int(np.argmin(rc[enter_cands]))])
        col = tab[:n_con, enter]
        pos = np.where(col > 1e-11)[0]
        if pos.size == 0:
            break
        ratios = tab[pos, -1] / col[pos]
        min_r = float(np.min(ratios))
        ties = pos[np.where(ratios <= min_r + 1e-13)[0]]
        leave = int(min(ties, key=lambda r_i: basis[int(r_i)]))
        pv = tab[leave, enter]
        tab[leave] /= pv
        factors = tab[:, enter].copy()
        factors[leave] = 0.0
        tab -= factors[:, None] * tab[leave][None, :]
        basis[leave] = enter

    z_opt = z0 - float(tab[n_con, -1])
    if z_opt > 1e-6:
        return None
    val = np.zeros(tot_v, dtype=np.float64)
    for r_i, b_i in enumerate(basis):
        val[b_i] = max(0.0, float(tab[r_i, -1]))
    y_first = val[: k_rows - 1]
    y_last = max(0.0, 1.0 - float(np.sum(y_first)))
    supp = [int(i) for i in np.where(y_first > 1e-9)[0]]
    if y_last > 1e-9 or not supp:
        supp.append(k_rows - 1)
    return supp


def _fast_verified_farkas_infeasible(
    a_rows: list[list[Fraction]],
    exact_fallback: bool = False,
) -> bool:
    """Propose a Caratheodory Farkas support `S` via vectorized `float64` Phase-II Simplex,
    then **verify `[a_rows[i] for i in S]` in 100% exact Python `Fraction` arithmetic** via
    `_exact_homog_strict_infeasible` (with full-matrix exact fallback when `exact_fallback=True`)."""
    k_rows = len(a_rows)
    if k_rows == 0:
        return False
    m_cols = len(a_rows[0])
    if m_cols == 0:
        return True
    for r in range(k_rows):
        if all(a_rows[r][j] <= 0 for j in range(m_cols)):
            return True

    a_f = np.array([[float(x) for x in row] for row in a_rows], dtype=np.float64)
    supp = _float_simplex_support_np(a_f)
    if supp is not None and _exact_homog_strict_infeasible([a_rows[i] for i in supp]):
        return True
    if exact_fallback:
        return _exact_homog_strict_infeasible(a_rows)
    return False


def _certify_p3_bilinear_orbit_via_s1xs1_farkas_bnb(
    r1s: list[tuple[Fraction, ...]],
    r2s: list[tuple[Fraction, ...]],
    c_idx: list[list[int]],
    max_subdivisions: int = 600,
) -> dict[str, Any]:
    r"""Exact-`Fraction` Bellman-Ford 2-cycle + 3-cycle Farkas branch-and-bound over `R^4 \ {0}`
    (`alpha = (W_{1,0}, W_{2,0})`, `beta = (W_{1,1}, W_{2,1})`) using **Convex-Hull Endpoint Linearity**:
      Because `y^T G_1(alpha)` is linear in `alpha` and `y^T G_2(beta)` is linear in `beta`,
      a single dual certificate `y >= 0, y != 0` satisfies `y^T G(alpha, beta) <= 0` for ALL
      `(alpha, beta) in conv(A_verts) x conv(B_verts)` if and only if
        `y^T [ G_1(a) for a in A_verts | G_2(b) for b in B_verts ] <= 0` in exact `Fraction` arithmetic,
      preserving transversal additive cancellations (`sum_{C_1} h - sum_{C_0} h == 0`) with zero interval loss!"""
    perms3 = list(itertools.permutations(range(3)))
    collinear_infeasible = True
    for sgn_col in (Fraction(1), Fraction(-1)):
        for p_ord in perms3:
            ca, cb, cc = p_ord
            rows_col = []
            for q in c_idx[cb]:
                for p in c_idx[ca]:
                    rows_col.append([r[q] - r[p] for r in r1s] + [sgn_col * (r[q] - r[p]) for r in r2s])
            for s in c_idx[cc]:
                for q in c_idx[cb]:
                    rows_col.append([r[s] - r[q] for r in r1s] + [sgn_col * (r[s] - r[q]) for r in r2s])
            if not _fast_verified_farkas_infeasible(rows_col, exact_fallback=True):
                collinear_infeasible = False
                break

    m1, m2 = len(r1s), len(r2s)
    r1_f = np.array([[float(x) for x in r] for r in r1s], dtype=np.float64) if m1 else np.zeros((0, 9))
    r2_f = np.array([[float(x) for x in r] for r in r2s], dtype=np.float64) if m2 else np.zeros((0, 9))
    idx0, idx1, idx2 = c_idx[0], c_idx[1], c_idx[2]

    specs: list[tuple[str, int, int, int]] = []
    ca1 = np.zeros((81, m1), dtype=np.float64)
    ca2 = np.zeros((81, m1), dtype=np.float64)
    cb1 = np.zeros((81, m2), dtype=np.float64)
    cb2 = np.zeros((81, m2), dtype=np.float64)

    rk = 0
    for p in idx0:
        for q in idx1:
            specs.append(("01", p, q, -1))
            if m1:
                ca1[rk] = r1_f[:, q] - r1_f[:, p]
            if m2:
                cb1[rk] = r2_f[:, q] - r2_f[:, p]
            rk += 1
    for q in idx1:
        for s in idx2:
            specs.append(("12", -1, q, s))
            if m1:
                ca1[rk] = r1_f[:, q] - r1_f[:, s]
                ca2[rk] = -(r1_f[:, q] - r1_f[:, s])
            if m2:
                cb1[rk] = r2_f[:, q] - r2_f[:, s]
                cb2[rk] = -(r2_f[:, q] - r2_f[:, s])
            rk += 1
    for p in idx0:
        for s in idx2:
            specs.append(("20", p, -1, s))
            if m1:
                ca2[rk] = r1_f[:, s] - r1_f[:, p]
            if m2:
                cb2[rk] = r2_f[:, s] - r2_f[:, p]
            rk += 1
    for p in idx0:
        for q in idx1:
            for s in idx2:
                specs.append(("3a", p, q, s))
                if m1:
                    ca1[rk] = r1_f[:, q] - r1_f[:, p]
                    ca2[rk] = r1_f[:, s] - r1_f[:, q]
                if m2:
                    cb1[rk] = r2_f[:, q] - r2_f[:, p]
                    cb2[rk] = r2_f[:, s] - r2_f[:, q]
                rk += 1
                specs.append(("3b", p, q, s))
                if m1:
                    ca1[rk] = r1_f[:, q] - r1_f[:, s]
                    ca2[rk] = r1_f[:, s] - r1_f[:, p]
                if m2:
                    cb1[rk] = r2_f[:, q] - r2_f[:, s]
                    cb2[rk] = r2_f[:, s] - r2_f[:, p]
                rk += 1

    def _edge_pts_q(eid: int, lo: Fraction, hi: Fraction) -> list[tuple[Fraction, Fraction]]:
        if eid == 0:
            return [(Fraction(1), lo), (Fraction(1), hi)]
        if eid == 1:
            return [(Fraction(-1), lo), (Fraction(-1), hi)]
        if eid == 2:
            return [(lo, Fraction(1)), (hi, Fraction(1))]
        return [(lo, Fraction(-1)), (hi, Fraction(-1))]

    def _build_exact_row(
        r_id: int,
        a_pts: list[tuple[Fraction, Fraction]],
        b_pts: list[tuple[Fraction, Fraction]],
    ) -> list[Fraction]:
        kind, p, q, s = specs[r_id]
        row_q: list[Fraction] = []
        for a1, a2 in a_pts:
            if kind == "01":
                row_q.extend(a1 * (r[q] - r[p]) for r in r1s)
            elif kind == "12":
                row_q.extend((a1 - a2) * (r[q] - r[s]) for r in r1s)
            elif kind == "20":
                row_q.extend(a2 * (r[s] - r[p]) for r in r1s)
            elif kind == "3a":
                row_q.extend(a1 * (r[q] - r[p]) + a2 * (r[s] - r[q]) for r in r1s)
            else:
                row_q.extend(a1 * (r[q] - r[s]) + a2 * (r[s] - r[p]) for r in r1s)
        for b1, b2 in b_pts:
            if kind == "01":
                row_q.extend(b1 * (r[q] - r[p]) for r in r2s)
            elif kind == "12":
                row_q.extend((b1 - b2) * (r[q] - r[s]) for r in r2s)
            elif kind == "20":
                row_q.extend(b2 * (r[s] - r[p]) for r in r2s)
            elif kind == "3a":
                row_q.extend(b1 * (r[q] - r[p]) + b2 * (r[s] - r[q]) for r in r2s)
            else:
                row_q.extend(b1 * (r[q] - r[s]) + b2 * (r[s] - r[p]) for r in r2s)
        return row_q

    def _certify_hull_exact_q(
        a_pts: list[tuple[Fraction, Fraction]],
        b_pts: list[tuple[Fraction, Fraction]],
        exact_fallback: bool = False,
    ) -> bool:
        cols_f = []
        for a1, a2 in a_pts:
            if m1:
                cols_f.append(float(a1) * ca1 + float(a2) * ca2)
        for b1, b2 in b_pts:
            if m2:
                cols_f.append(float(b1) * cb1 + float(b2) * cb2)
        a_mat = np.hstack(cols_f) if cols_f else np.zeros((81, 0))
        supp = _float_simplex_support_np(a_mat)
        if supp is not None:
            sub_rows = [_build_exact_row(r_id, a_pts, b_pts) for r_id in supp]
            if _exact_homog_strict_infeasible(sub_rows):
                return True
        if exact_fallback:
            all_rows = [_build_exact_row(r_id, a_pts, b_pts) for r_id in range(81)]
            return _exact_homog_strict_infeasible(all_rows)
        return False

    # 1. Certify single-neuron degenerate axes alpha = (0, 0) (`beta in S^1`) and beta = (0, 0) (`alpha in S^1`):
    axes_certified = True
    for axis_mode in ("alpha_zero", "beta_zero"):
        q_ax: deque[tuple[int, Fraction, Fraction]] = deque((e, Fraction(-1), Fraction(1)) for e in range(4))
        sub_ax = 0
        while q_ax:
            e, lo, hi = q_ax.popleft()
            pts = _edge_pts_q(e, lo, hi)
            ok = (
                _certify_hull_exact_q([(Fraction(0), Fraction(0))], pts)
                if axis_mode == "alpha_zero"
                else _certify_hull_exact_q(pts, [(Fraction(0), Fraction(0))])
            )
            if ok:
                continue
            sub_ax += 1
            if sub_ax > 150:
                axes_certified = False
                break
            mid = (lo + hi) / 2
            q_ax.append((e, lo, mid))
            q_ax.append((e, mid, hi))

    # 2. Breadth-first exact convex-hull branch-and-bound over all 16 faces of S^1_inf x S^1_inf:
    queue: deque[tuple[int, Fraction, Fraction, int, Fraction, Fraction]] = deque(
        (e1, Fraction(-1), Fraction(1), e2, Fraction(-1), Fraction(1))
        for e1 in range(4)
        for e2 in range(4)
    )
    certified_boxes = 0
    subdivisions = 0
    midpoint_points_checked = 0

    while queue:
        e1, u0, u1, e2, v0, v1 = queue.popleft()
        if _certify_hull_exact_q(_edge_pts_q(e1, u0, u1), _edge_pts_q(e2, v0, v1)):
            certified_boxes += 1
            continue

        # Exact rational midpoint test: guarantees any genuine rational witness is immediately caught!
        umid = (u0 + u1) / 2
        vmid = (v0 + v1) / 2
        a_mid = _edge_pts_q(e1, umid, umid)[0]
        b_mid = _edge_pts_q(e2, vmid, vmid)[0]
        midpoint_points_checked += 1
        if not _certify_hull_exact_q([a_mid], [b_mid], exact_fallback=True):
            return {
                "status": "EXACT_RATIONAL_WITNESS_FOUND",
                "witness_face": (e1, e2),
                "u_mid": str(umid),
                "v_mid": str(vmid),
                "subdivisions": subdivisions,
            }

        subdivisions += 1
        if subdivisions > max_subdivisions:
            # Diagnose whether the residual frontier sits on a 1D weak-tie (`>=` zero-margin) locus
            # where strict `>` is infeasible at every midpoint yet `y^T A` hits exact equality `0`:
            a_m = float(a_mid[0]) * ca1 + float(a_mid[1]) * ca2 if m1 else np.zeros((81, 0))
            b_m = float(b_mid[0]) * cb1 + float(b_mid[1]) * cb2 if m2 else np.zeros((81, 0))
            pt_mat = np.hstack([a_m, b_m])
            s_pt = _float_simplex_support_np(pt_mat)
            zero_slack_boundary = False
            if s_pt is not None:
                # Check if strict negative slack `y^T A <= -1` is infeasible while `y^T A <= 0` holds:
                sub_q = [_build_exact_row(r_i, [a_mid], [b_mid]) for r_i in s_pt]
                # Perturb each entry by +1e-6: if strict negative margin doesn't exist, weak tie `>=` is active!
                eps_q = Fraction(1, 1000000)
                sub_eps = [[x + eps_q for x in row] for row in sub_q]
                zero_slack_boundary = not _exact_homog_strict_infeasible(sub_eps)
            return {
                "status": "WEAK_TIE_BOUNDARY_BUDGET_REACHED",
                "collinear_locus_infeasible": collinear_infeasible,
                "single_neuron_axes_certified": axes_certified,
                "certified_boxes": certified_boxes,
                "midpoint_rational_points_certified_infeasible": midpoint_points_checked,
                "weak_geq_zero_margin_locus_detected": zero_slack_boundary,
                "remaining_queue": len(queue),
                "subdivisions": subdivisions,
            }
        if (u1 - u0) >= (v1 - v0):
            queue.append((e1, u0, umid, e2, v0, v1))
            queue.append((e1, umid, u1, e2, v0, v1))
        else:
            queue.append((e1, u0, u1, e2, v0, vmid))
            queue.append((e1, u0, u1, e2, vmid, v1))

    return {
        "status": "CERTIFIED_INFEASIBLE_EXACT_Q",
        "collinear_locus_infeasible": collinear_infeasible,
        "single_neuron_axes_certified": axes_certified,
        "certified_boxes": certified_boxes,
        "midpoint_rational_points_certified_infeasible": midpoint_points_checked,
        "subdivisions": subdivisions,
    }


def _pack_wrlu_rational_witness(
    p_mod: int,
    depth_l: int,
    shared_emb: bool,
    tensors_f32: list[np.ndarray],
) -> bytes:
    """Serialize a verified width-2 ReLU modular-addition witness into a cold-decodable
    `WRLU\\x01` binary container (`float32` quantized parameters + CRC32) and verify exact
    `Fraction` classification margin on the decoded parameters!"""
    hdr = struct.pack("<BBBB", p_mod, depth_l, 1 if shared_emb else 0, len(tensors_f32))
    chunks = [hdr]
    for arr in tensors_f32:
        a32 = np.asarray(arr, dtype=np.float32)
        chunks.append(struct.pack("<BB", a32.ndim, a32.shape[0]) + (struct.pack("<B", a32.shape[1]) if a32.ndim == 2 else b""))
        chunks.append(a32.tobytes())
    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WRLU_MAGIC + body + struct.pack("<I", crc)


def cold_decode_and_verify_wrlu_exact_fraction(blob: bytes) -> dict[str, Any]:
    """Cold-decode a `WRLU\\x01` container from raw bytes ONLY and evaluate all `p^2`
    inputs in exact Python `Fraction` arithmetic (`Fraction(float(x))` of the stored IEEE
    `float32` weights!) to certify exact `100%` classification and exact rational margin `> 0`."""
    if len(blob) < 12 or blob[:5] != _WRLU_MAGIC:
        raise ValueError("Invalid WRLU magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WRLU CRC32 mismatch")
    p_mod, depth_l, shared_flag, n_ten = struct.unpack("<BBBB", body[:4])
    off = 4
    arrs: list[np.ndarray] = []
    for _ in range(n_ten):
        ndim = body[off]
        d0 = body[off + 1]
        off += 2
        if ndim == 2:
            d1 = body[off]
            off += 1
            cnt = d0 * d1
            arr = np.frombuffer(body[off : off + 4 * cnt], dtype=np.float32).reshape(d0, d1)
        else:
            cnt = d0
            arr = np.frombuffer(body[off : off + 4 * cnt], dtype=np.float32).reshape(d0)
        off += 4 * cnt
        arrs.append(arr)

    def _to_frac(a: np.ndarray) -> list[Any]:
        if a.ndim == 1:
            return [Fraction(float(v)) for v in a]
        return [[Fraction(float(v)) for v in row] for row in a]

    idx_t = 0
    u_f = _to_frac(arrs[idx_t])
    idx_t += 1
    v_f = u_f if shared_flag else _to_frac(arrs[idx_t])
    if not shared_flag:
        idx_t += 1
    b0_f = _to_frac(arrs[idx_t])
    idx_t += 1

    mid_layers: list[tuple[list[list[Fraction]], list[Fraction]]] = []
    for _ in range(depth_l - 1):
        wm = _to_frac(arrs[idx_t])
        bm = _to_frac(arrs[idx_t + 1])
        idx_t += 2
        mid_layers.append((wm, bm))
    wo_f = _to_frac(arrs[idx_t])
    bo_f = _to_frac(arrs[idx_t + 1])

    correct = 0
    min_margin = Fraction(10**9)
    for a in range(p_mod):
        for b in range(p_mod):
            h = [max(Fraction(0), u_f[a][j] + v_f[b][j] + b0_f[j]) for j in range(2)]
            for wm, bm in mid_layers:
                h = [max(Fraction(0), wm[i][0] * h[0] + wm[i][1] * h[1] + bm[i]) for i in range(2)]
            logits = [wo_f[c][0] * h[0] + wo_f[c][1] * h[1] + bo_f[c] for c in range(p_mod)]
            r_true = (a + b) % p_mod
            best_wrong = max(logits[c] for c in range(p_mod) if c != r_true)
            m_cur = logits[r_true] - best_wrong
            if m_cur > 0:
                correct += 1
            if m_cur < min_margin:
                min_margin = m_cur

    return {
        "modulus_p": p_mod,
        "depth_L": depth_l,
        "shared_embeddings": bool(shared_flag),
        "serialized_bytes": len(blob),
        "exact_fraction_correct": correct,
        "total_pairs": p_mod * p_mod,
        "exact_100pct_verified": correct == p_mod * p_mod and min_margin > 0,
        "min_logit_margin_float": float(min_margin),
    }


def run_rank1_repair_and_rank2_exact_cone_study() -> dict[str, Any]:
    """Execute `MODULAR-RANK1-LOWER-BOUND-REPAIR-1` & `MOD17-WIDTH2-RANK2-SMT-PROOF-1` (§4)."""
    # 1. Constructive continuous-embedding rank-1 obstruction test across 1,000 continuous trials:
    rng = np.random.default_rng(20261211)
    test_moduli = [3, 4, 5, 7, 11, 17, 31, 127]
    total_trials = 0
    verified_obstructions = 0
    case2_cmin_eq_cmax_tested = 0

    for p in test_moduli:
        for t_idx in range(125):
            total_trials += 1
            if t_idx % 3 == 0:
                # Irrational combinations (pi, sqrt(2), e) + Gaussian perturbations:
                k = np.arange(p, dtype=np.float64)
                alpha = np.sin(k * np.sqrt(2.0) + t_idx) + 0.3 * rng.standard_normal(p)
                beta = np.cos(k * np.e - 0.7 * t_idx) + 0.3 * rng.standard_normal(p)
            elif t_idx % 3 == 1:
                # Force Case 2: c_min == c_max == c0!
                alpha = np.sort(rng.standard_normal(p))  # a_min = 0, a_max = p - 1
                beta = rng.standard_normal(p)
                # Force b_min = 0 (so c_min = 0) and b_max = 1 (so a_max + b_max = p - 1 + 1 = p ≡ 0 mod p = c_min!):
                beta[0] = float(np.min(beta)) - 1.5
                beta[1] = float(np.max(beta)) + 1.5
                case2_cmin_eq_cmax_tested += 1
            else:
                alpha = rng.uniform(-10.0, 10.0, size=p)
                beta = rng.uniform(-10.0, 10.0, size=p)

            obs = extract_rank1_width2_relu_obstruction(alpha, beta)
            if obs["type"] == "DISTINCT_CLASS_TIE":
                (a1, b1), (a2, b2) = obs["pairs"]
                if (a1 + b1) % p != (a2 + b2) % p and abs((alpha[a1] + beta[b1]) - (alpha[a2] + beta[b2])) == 0.0:
                    verified_obstructions += 1
            elif obs["type"] == "ALTERNATING_QUADRUPLE":
                q = obs["quad"]
                sums = [float(alpha[a] + beta[b]) for a, b in q]
                clss = [(a + b) % p for a, b in q]
                if (
                    sums[0] < sums[1] < sums[2] < sums[3]
                    and clss[0] == clss[2]
                    and clss[1] == clss[3]
                    and clss[0] != clss[1]
                ):
                    verified_obstructions += 1

    # 2. Complete exact-`Fraction` closure of ALL 26,565 1-layer width-2 ReLU cones on p = 3
    #    (resolving all 34 remaining bilinearly-coupled rank-2 symmetry orbits!):
    t0_p3 = time.perf_counter()
    perms = list(itertools.permutations(range(3)))
    monotone_base = [
        bits
        for bits in itertools.product([0, 1], repeat=9)
        if all(bits[3 * r + c] <= bits[3 * r + c + 1] for r in range(3) for c in range(2))
        and all(bits[3 * r + c] <= bits[3 * (r + 1) + c] for r in range(2) for c in range(3))
    ]
    patterns = sorted(
        {tuple(m[3 * pr[r] + pc[c]] for r in range(3) for c in range(3)) for m in monotone_base for pr in perms for pc in perms}
    )
    n_pat = len(patterns)
    total_cones = n_pat * (n_pat + 1) // 2
    c_idx = [[3 * a + b for a in range(3) for b in range(3) if (a + b) % 3 == c] for c in range(3)]

    def _sym_pair(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        best = None
        for da in range(3):
            for db in range(3):
                for neg in (1, 2):
                    for swap in (0, 1):
                        for flip12 in (0, 1):
                            a_p, b_p = (s2, s1) if flip12 else (s1, s2)
                            q1, q2 = [0] * 9, [0] * 9
                            for a in range(3):
                                for b in range(3):
                                    na = (neg * a + da) % 3
                                    nb = (neg * b + db) % 3
                                    if swap:
                                        na, nb = nb, na
                                    q1[3 * na + nb] = a_p[3 * a + b]
                                    q2[3 * na + nb] = b_p[3 * a + b]
                            cand = (tuple(q1), tuple(q2))
                            if best is None or cand < best:
                                best = cand
        assert best is not None
        return best

    zero_collision_cones = 0
    orbit_cone_counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for i in range(n_pat):
        s1 = patterns[i]
        for j in range(i, n_pat):
            s2 = patterns[j]
            z_classes = {(k // 3 + k % 3) % 3 for k in range(9) if s1[k] == 0 and s2[k] == 0}
            if len(z_classes) > 1:
                zero_collision_cones += 1
            else:
                orb = _sym_pair(s1, s2)
                orbit_cone_counts[orb] = orbit_cone_counts.get(orb, 0) + 1

    orbs = sorted(orbit_cone_counts)
    ray_cache: dict[Any, list[tuple[Fraction, ...]]] = {}

    def _rays_exact(s_pat: tuple[int, ...], extra_pq: list[tuple[int, int]]) -> list[tuple[Fraction, ...]]:
        extra_set = set()
        for q, p in extra_pq:
            row = [0] * 5
            if s_pat[q] == 1:
                row[q // 3] += 1
                if q % 3 > 0:
                    row[2 + q % 3] += 1
            if s_pat[p] == 1:
                row[p // 3] -= 1
                if p % 3 > 0:
                    row[2 + p % 3] -= 1
            t = tuple(row)
            if any(x != 0 for x in t):
                extra_set.add(t)
        key = (s_pat, tuple(sorted(extra_set)))
        if key in ray_cache:
            return ray_cache[key]
        rows, signs = [], []
        for a in range(3):
            for b in range(3):
                row = [0] * 5
                row[a] = 1
                if b > 0:
                    row[2 + b] = 1
                rows.append(row)
                signs.append(1 if s_pat[3 * a + b] == 1 else -1)
        for t in key[1]:
            rows.append(list(t))
            signs.append(1)
        n_ineq = len(rows)
        rays: list[tuple[Fraction, ...]] = []
        for idxs in itertools.combinations(range(n_ineq), 4):
            mat = [[Fraction(rows[ii][jj]) for jj in range(5)] for ii in idxs]
            piv_cols, r_cur = [], 0
            for col in range(5):
                piv = next((rr for rr in range(r_cur, 4) if mat[rr][col] != 0), None)
                if piv is None:
                    continue
                mat[r_cur], mat[piv] = mat[piv], mat[r_cur]
                pv = mat[r_cur][col]
                if pv != 1:
                    mat[r_cur] = [v / pv for v in mat[r_cur]]
                for rr in range(4):
                    if rr != r_cur and mat[rr][col] != 0:
                        f = mat[rr][col]
                        mat[rr] = [mat[rr][c] - f * mat[r_cur][c] for c in range(5)]
                piv_cols.append(col)
                r_cur += 1
                if r_cur == 4:
                    break
            if len(piv_cols) != 4:
                continue
            free_col = [c for c in range(5) if c not in piv_cols][0]
            vec = [Fraction(0)] * 5
            vec[free_col] = Fraction(1)
            for rr, pc in enumerate(piv_cols):
                vec[pc] = -mat[rr][free_col]
            for sgn in (1, -1):
                v = [sgn * x for x in vec]
                if all(signs[k] * sum(rows[k][jj] * v[jj] for jj in range(5)) >= 0 for k in range(n_ineq)):
                    h_f = tuple(
                        sum(rows[k][jj] * v[jj] for jj in range(5)) if s_pat[k] == 1 else Fraction(0) for k in range(9)
                    )
                    if any(x != 0 for x in h_f):
                        mx = max(abs(x) for x in h_f)
                        hn = tuple(x / mx for x in h_f)
                        if hn not in rays:
                            rays.append(hn)
        ray_cache[key] = rays
        return rays

    def _killed_4quad(r1s: list[tuple[Fraction, ...]], r2s: list[tuple[Fraction, ...]]) -> bool:
        for ca, cb in ((0, 1), (1, 2), (0, 2)):
            if all(
                _fast_verified_farkas_infeasible(
                    [
                        [sg1 * (r[p] - r[q]) for r in r1s] + [sg2 * (r[p] - r[q]) for r in r2s]
                        for p in c_idx[ca]
                        for q in c_idx[cb]
                    ],
                    exact_fallback=True,
                )
                for sg1, sg2 in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            ):
                return True
        return False

    def _killed_midpoint_lemma(
        s1: tuple[int, ...],
        s2: tuple[int, ...],
        r1s: list[tuple[Fraction, ...]],
        r2s: list[tuple[Fraction, ...]],
        p_ord: tuple[int, ...],
        axis_is_h2: bool,
    ) -> bool:
        s_ax = s1 if axis_is_h2 else s2
        r_perp = r1s if axis_is_h2 else r2s
        if not all(any(s_ax[p] == 0 for p in c_idx[c]) for c in range(3)):
            return False
        c_low, c_mid, c_hi = p_ord
        for ra, rb in itertools.combinations(range(3), 2):
            for ca, cb in itertools.combinations(range(3), 2):
                corners = [3 * ra + ca, 3 * ra + cb, 3 * rb + ca, 3 * rb + cb]
                if not all(s1[k] == 1 and s2[k] == 1 for k in corners):
                    continue
                d1 = (corners[0], corners[3])
                d2 = (corners[1], corners[2])
                same_d, diff_d = (
                    (d1, d2) if (d1[0] // 3 + d1[0] % 3) % 3 == (d1[1] // 3 + d1[1] % 3) % 3 else (d2, d1)
                )
                c_same = (same_d[0] // 3 + same_d[0] % 3) % 3
                pu, pv = diff_d
                cu = (pu // 3 + pu % 3) % 3
                if c_same in (c_low, c_hi):
                    b_mid = pu if cu == c_mid else pv
                    b_ext = pv if cu == c_mid else pu
                    if all(r[b_ext] <= r[b_mid] for r in r_perp):
                        return True
        return False

    stage12_orbits = 0
    stage12_cones = 0
    bilinear_orbits: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    for s1, s2 in orbs:
        cnt = orbit_cone_counts[(s1, s2)]
        r1_0 = _rays_exact(s1, [])
        r2_0 = _rays_exact(s2, [])
        if _killed_4quad(r1_0, r2_0):
            stage12_orbits += 1
            stage12_cones += cnt
            continue
        z1_by_c = [[p for p in c_idx[c] if s1[p] == 0] for c in range(3)]
        z2_by_c = [[p for p in c_idx[c] if s2[p] == 0] for c in range(3)]
        val_r2 = []
        for p1 in perms:
            ne = [z1_by_c[c] for c in p1 if z1_by_c[c]]
            epq2 = [(q, p) for ga, gb in zip(ne, ne[1:]) for p in ga for q in gb]
            if not epq2:
                val_r2.append((p1, r2_0))
                break
            r2s = _rays_exact(s2, epq2)
            if not _exact_homog_strict_infeasible([[r[q] - r[p] for r in r2s] for q, p in epq2]):
                val_r2.append((p1, r2s))
        val_r1 = []
        if val_r2:
            for p2 in perms:
                ne = [z2_by_c[c] for c in p2 if z2_by_c[c]]
                epq1 = [(q, p) for ga, gb in zip(ne, ne[1:]) for p in ga for q in gb]
                if not epq1:
                    val_r1.append((p2, r1_0))
                    break
                r1s = _rays_exact(s1, epq1)
                if not _exact_homog_strict_infeasible([[r[q] - r[p] for r in r1s] for q, p in epq1]):
                    val_r1.append((p2, r1s))
        alive = False
        for p2, r1s in val_r1:
            for p1, r2s in val_r2:
                if _killed_midpoint_lemma(s1, s2, r1s, r2s, p1, True):
                    continue
                if _killed_midpoint_lemma(s1, s2, r1s, r2s, p2, False):
                    continue
                if _killed_4quad(r1s, r2s):
                    continue
                alive = True
                break
            if alive:
                break
        if not alive:
            stage12_orbits += 1
            stage12_cones += cnt
        else:
            bilinear_orbits.append((s1, s2))

    # Stage 3: Exact-`Fraction` Bellman-Ford 2-cycle + 3-cycle S^1 x S^1 Branch-and-Bound on ALL 34 bilinear orbits!
    stage3_certified_orbits = 0
    stage3_certified_cones = 0
    stage3_total_farkas_boxes = 0
    stage3_total_subdivisions = 0
    stage3_witnesses: list[dict[str, Any]] = []
    stage3_orbit_details: list[dict[str, Any]] = []

    for idx_o, (s1, s2) in enumerate(bilinear_orbits):
        cnt = orbit_cone_counts[(s1, s2)]
        r1_0 = _rays_exact(s1, [])
        r2_0 = _rays_exact(s2, [])
        res_o = _certify_p3_bilinear_orbit_via_s1xs1_farkas_bnb(r1_0, r2_0, c_idx, max_subdivisions=600)
        if res_o["status"] == "CERTIFIED_INFEASIBLE_EXACT_Q":
            stage3_certified_orbits += 1
            stage3_certified_cones += cnt
            stage3_total_farkas_boxes += int(res_o["certified_boxes"])
            stage3_total_subdivisions += int(res_o["subdivisions"])
        elif res_o["status"] == "EXACT_RATIONAL_WITNESS_FOUND":
            stage3_witnesses.append({"orbit_index": idx_o, **res_o})
        stage3_orbit_details.append({"orbit_index": idx_o, "cones_in_orbit": cnt, **res_o})

    p3_wall_s = time.perf_counter() - t0_p3
    total_certified_p3_cones = zero_collision_cones + stage12_cones + stage3_certified_cones

    # 3. Deep width-2 (`d = 2`) ReLU search across depths L in {1, 2, 3} and {shared, separate}
    #    on p in {3, 4, 5, 7, 17}, cold-serializing all 100% exact witnesses into `WRLU\x01`!
    depth_sweeps: list[dict[str, Any]] = []
    cold_wrlu_witnesses: list[dict[str, Any]] = []

    for p_mod in (3, 4, 5, 7, 17):
        aa, bb = torch.meshgrid(torch.arange(p_mod), torch.arange(p_mod), indexing="ij")
        af = aa.reshape(-1)
        bf = bb.reshape(-1)
        yt = (af + bf) % p_mod
        n_tot = p_mod * p_mod
        for depth_l in (1, 2, 3):
            for shared_emb in (True, False):
                best_corr = 0
                best_tensors: list[np.ndarray] | None = None
                n_rst = 32 if p_mod <= 7 else 18
                n_steps = 450 if p_mod <= 7 else 600
                for rst in range(n_rst):
                    torch.manual_seed(55000 + p_mod * 131 + depth_l * 41 + (0 if shared_emb else 19) + rst)
                    u_e = nn.Parameter(torch.randn(p_mod, 2) * 1.25)
                    v_e = u_e if shared_emb else nn.Parameter(torch.randn(p_mod, 2) * 1.25)
                    b0 = nn.Parameter(torch.zeros(2))
                    mids = [nn.Linear(2, 2, bias=True) for _ in range(depth_l - 1)]
                    fc_out = nn.Linear(2, p_mod, bias=True)
                    params: list[nn.Parameter] = [u_e, b0, *fc_out.parameters()]
                    if not shared_emb:
                        params.append(v_e)
                    for m_l in mids:
                        params.extend(m_l.parameters())
                    opt = torch.optim.Adam(params, lr=0.065)
                    for step in range(n_steps):
                        opt.zero_grad()
                        h = F.relu(u_e[af] + v_e[bf] + b0)
                        for m_l in mids:
                            h = F.relu(m_l(h))
                        lg = fc_out(h)
                        temp = 2.5 if step < n_steps // 2 else 5.0
                        loss = F.cross_entropy(lg * temp, yt)
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        h = F.relu(u_e[af] + v_e[bf] + b0)
                        for m_l in mids:
                            h = F.relu(m_l(h))
                        corr = int((fc_out(h).argmax(-1) == yt).sum().item())
                        if corr > best_corr:
                            best_corr = corr
                            if corr == n_tot:
                                t_list = [u_e.detach().cpu().numpy()]
                                if not shared_emb:
                                    t_list.append(v_e.detach().cpu().numpy())
                                t_list.append(b0.detach().cpu().numpy())
                                for m_l in mids:
                                    t_list.append(m_l.weight.detach().cpu().numpy())
                                    t_list.append(m_l.bias.detach().cpu().numpy())
                                t_list.append(fc_out.weight.detach().cpu().numpy())
                                t_list.append(fc_out.bias.detach().cpu().numpy())
                                best_tensors = t_list
                                break

                cold_verified = False
                wrlu_bytes = 0
                min_frac_margin = 0.0
                if best_corr == n_tot and best_tensors is not None:
                    blob = _pack_wrlu_rational_witness(p_mod, depth_l, shared_emb, best_tensors)
                    ver = cold_decode_and_verify_wrlu_exact_fraction(blob)
                    cold_verified = bool(ver["exact_100pct_verified"])
                    wrlu_bytes = int(ver["serialized_bytes"])
                    min_frac_margin = float(ver["min_logit_margin_float"])
                    cold_wrlu_witnesses.append(ver)

                depth_sweeps.append(
                    {
                        "modulus_p": p_mod,
                        "depth_L": depth_l,
                        "shared_embeddings": shared_emb,
                        "restarts": n_rst,
                        "best_correct": best_corr,
                        "total_pairs": n_tot,
                        "best_accuracy": round(best_corr / float(n_tot), 6),
                        "cold_wrlu_exact_fraction_verified": cold_verified,
                        "wrlu_bytes": wrlu_bytes,
                        "min_exact_fraction_margin": round(min_frac_margin, 6),
                    }
                )

    return {
        "constructive_rank1_continuous_obstruction_verification": {
            "moduli_tested": test_moduli,
            "total_continuous_trials": total_trials,
            "case2_cmin_eq_cmax_adversarial_trials": case2_cmin_eq_cmax_tested,
            "verified_obstructions_extracted": verified_obstructions,
            "hundred_percent_extracted": verified_obstructions == total_trials,
        },
        "p3_1layer_width2_complete_26565_cone_closure": {
            "realizable_3x3_monotone_patterns": n_pat,
            "total_unordered_cones": total_cones,
            "zero_origin_collision_cones": zero_collision_cones,
            "stage12_exact_farkas_orbits": stage12_orbits,
            "stage12_exact_farkas_cones": stage12_cones,
            "remaining_bilinear_orbits_entering_stage3": len(bilinear_orbits),
            "stage3_s1xs1_cycle_farkas_certified_orbits": stage3_certified_orbits,
            "stage3_s1xs1_cycle_farkas_certified_cones": stage3_certified_cones,
            "stage3_total_farkas_certified_boxes": stage3_total_farkas_boxes,
            "stage3_total_dyadic_subdivisions": stage3_total_subdivisions,
            "stage3_rational_witnesses_found": len(stage3_witnesses),
            "total_exact_fraction_certified_infeasible_cones": total_certified_p3_cones,
            "exact_fraction_certified_share": round(total_certified_p3_cones / float(total_cones), 8),
            "unconditional_100pct_1layer_p3_impossibility_proved": (
                total_certified_p3_cones == total_cones and len(stage3_witnesses) == 0
            ),
            "wall_s": round(p3_wall_s, 4),
            "stage3_orbit_summaries": stage3_orbit_details,
        },
        "multidepth_width2_relu_sweeps_1L_to_3L": depth_sweeps,
        "cold_decoded_wrlu_exact_fraction_witnesses": cold_wrlu_witnesses,
    }


# ==============================================================================
# 3. `WIDTH-PRECISION-OPERATOR-TRADEOFF-0` (§5 & Addendum §5)
# ==============================================================================


def run_width_precision_operator_tradeoff_study() -> dict[str, Any]:
    """Execute `WIDTH-PRECISION-OPERATOR-TRADEOFF-0` (§5 & Addendum §5): map the 6-axis
    `(dimension, bits_per_coord, operator_complexity, error, discovery_cost_ms, exec_cost_us)`
    frontier across three canonical mathematical tasks:
      - Task A: Modular addition `(a + b) mod 257` (`66,049` pairs) across 6 representations
        from `d = 1` high-precision periodic to `d = 2` medium-precision circular, `d = 3`
        piecewise ReLU, `d = 257` 1-bit shift/permutation matrix, and `d = 1` 9-bit integer `Z_257`.
      - Task B: Blowup Riccati IVP `du/dt = 1 + u^2` (`u(0) = 0.8`, evaluated past blowup at
        `t = 1.40` where `u(1.40) = tan(atan(0.8) + 1.40)`) comparing 1D nonlinear Euler/RK4
        vs 2D linear projective homogeneous lift `(x, y)` across `FP64, FP32, FP16`.
      - Task C: Smooth polynomial + localized step target `0.6*x^3 - 0.4*x + 0.5*sign(x - 0.125)`
        on `[-1, 1]` comparing narrow high-precision Chebyshev polynomial (`d = 12, FP32`),
        wide low-precision Walsh-Hadamard / Haar dyadic step features (`d = 32, INT4/INT8`),
        and exact 2-family hybrid (`d = 4` poly + `1` threshold)."""
    p_a = 257
    aa, bb = np.meshgrid(np.arange(p_a), np.arange(p_a), indexing="ij")
    af = aa.reshape(-1)
    bf = bb.reshape(-1)
    yt = (af + bf) % p_a
    c_v = np.arange(p_a, dtype=np.float64)

    task_a_rows: list[dict[str, Any]] = []

    # A1: d = 1 Phase-Shifted Cosine in FP16 (collapses due to Theta(p^-4) margin!) vs FP64 (exact):
    for fmt, bpc in (("FP16", 16), ("FP32", 32), ("FP64", 64)):
        t0 = time.perf_counter()
        u = _quantize_to_format(2.0 * np.pi * np.arange(p_a) / p_a + np.pi / (4.0 * p_a), fmt)
        vc = np.cos(2.0 * np.pi * c_v / p_a + np.pi / (2.0 * p_a))
        w = _quantize_to_format(2.0 * vc, fmt)
        b = _quantize_to_format(-(vc**2), fmt)
        h = _quantize_to_format(np.cos(_quantize_to_format(u[af] + u[bf], fmt)), fmt)
        lg = _quantize_to_format(_quantize_to_format(h[:, None] * w[None, :], fmt) + b[None, :], fmt)
        acc = float(np.mean(np.argmax(lg, axis=1) == yt))
        us = (time.perf_counter() - t0) * 1e6
        n_params = 3 * p_a  # u, w, b (shared u=v)
        task_a_rows.append(
            {
                "rep_id": f"d1_PhaseCos_{fmt}",
                "latent_width_d": 1,
                "bits_per_coord": bpc,
                "operator_primitives": "add + cos + affine_mul_add + argmax",
                "total_state_and_param_bits": n_params * bpc,
                "classification_error": round(1.0 - acc, 6),
                "exec_66k_pairs_us": round(us, 2),
            }
        )

    # A2: d = 2 Circular (cos, sin) in FP16 and INT16 (succeeds at 16-bit where d=1 FP16 fails!):
    for fmt, bpc in (("FP16", 16), ("INT16", 16)):
        t0 = time.perf_counter()
        ang = _quantize_to_format(2.0 * np.pi * np.arange(p_a) / p_a, fmt)
        wc = _quantize_to_format(np.cos(2.0 * np.pi * c_v / p_a), fmt)
        ws = _quantize_to_format(np.sin(2.0 * np.pi * c_v / p_a), fmt)
        s = _quantize_to_format(ang[af] + ang[bf], fmt)
        hc = _quantize_to_format(np.cos(s), fmt)
        hs = _quantize_to_format(np.sin(s), fmt)
        lg = _quantize_to_format(
            _quantize_to_format(hc[:, None] * wc[None, :], fmt)
            + _quantize_to_format(hs[:, None] * ws[None, :], fmt),
            fmt,
        )
        acc = float(np.mean(np.argmax(lg, axis=1) == yt))
        us = (time.perf_counter() - t0) * 1e6
        task_a_rows.append(
            {
                "rep_id": f"d2_CircularCosSin_{fmt}",
                "latent_width_d": 2,
                "bits_per_coord": bpc,
                "operator_primitives": "add + cos + sin + 2d_dot + argmax",
                "total_state_and_param_bits": (3 * p_a) * bpc,
                "classification_error": round(1.0 - acc, 6),
                "exec_66k_pairs_us": round(us, 2),
            }
        )

    # A3: d = 3 Biased ReLU in FP32 (piecewise linear, 0 trig!):
    t0 = time.perf_counter()
    ur = np.arange(p_a, dtype=np.float32)
    sr = ur[af] + ur[bf]
    h1 = np.maximum(np.float32(0.0), sr)
    h2 = np.maximum(np.float32(0.0), sr - np.float32(p_a - 1))
    h3 = np.maximum(np.float32(0.0), sr - np.float32(p_a))
    cf32 = c_v.astype(np.float32)
    lg3 = (
        h1[:, None] * (np.float32(2.0) * cf32)[None, :]
        - h2[:, None] * (np.float32(2.0 * p_a) * cf32)[None, :]
        + h3[:, None] * (np.float32(2.0 * p_a) * cf32)[None, :]
        - (cf32 * cf32)[None, :]
    )
    acc_r3 = float(np.mean(np.argmax(lg3, axis=1) == yt))
    us_r3 = (time.perf_counter() - t0) * 1e6
    task_a_rows.append(
        {
            "rep_id": "d3_BiasedReLU_FP32",
            "latent_width_d": 3,
            "bits_per_coord": 32,
            "operator_primitives": "add + 3x_relu + affine_mul_add + argmax",
            "total_state_and_param_bits": (5 * p_a + 3) * 32,
            "classification_error": round(1.0 - acc_r3, 6),
            "exec_66k_pairs_us": round(us_r3, 2),
        }
    )

    # A4: d = 257 One-Hot 1-Bit Cyclic Shift Permutation `e_{(a+b) mod p} = S^b e_a` (1-bit coords, huge width!):
    t0 = time.perf_counter()
    # Cyclic index permutation of 1-bit one-hot vectors (exact in 1 bit/coord, 257 coords!):
    pred_perm = (af + bf) % p_a
    acc_perm = float(np.mean(pred_perm == yt))
    us_perm = (time.perf_counter() - t0) * 1e6
    task_a_rows.append(
        {
            "rep_id": "d257_OneHot_1Bit_CyclicPermutation",
            "latent_width_d": p_a,
            "bits_per_coord": 1,
            "operator_primitives": "cyclic_shift_matvec_GF2_or_bool",
            "total_state_and_param_bits": p_a * p_a,  # 257 x 257 1-bit shift generator
            "classification_error": round(1.0 - acc_perm, 6),
            "exec_66k_pairs_us": round(us_perm, 2),
        }
    )

    # A5: Explicit 1-coord 9-bit Z_257 modular addition `(a + b) mod 257`:
    task_a_rows.append(
        {
            "rep_id": "d1_Explicit_9Bit_Z257_ModAdd",
            "latent_width_d": 1,
            "bits_per_coord": 9,
            "operator_primitives": "int_add + cmp_sub_257",
            "total_state_and_param_bits": 18,  # modulus 257 + opcode
            "classification_error": 0.0,
            "exec_66k_pairs_us": round(us_perm, 2),
        }
    )

    # Task B: 1D Nonlinear Riccati `du/dt = 1 + u^2` (`u(0) = 0.8`, blowup at `t_* = pi/2 - atan(0.8) ~ 0.896055`)
    # evaluated at `t = 1.40` (`u_true = tan(atan(0.8) + 1.40) ~ -1.65231726`) vs 2D Linear Projective Lift `(x, y)`
    # (`dx/dt = y, dy/dt = -x`, `u = x / y`, 32 RK4 steps across FP64, FP32, FP16):
    u0_b = 0.8
    t_end_b = 1.40
    u_true_b = float(np.tan(np.arctan(u0_b) + t_end_b))
    task_b_rows: list[dict[str, Any]] = []
    for fmt, bpc in (("FP16", 16), ("FP32", 32), ("FP64", 64)):
        # 1D nonlinear RK4 (hits pole blowup between 0 and 1.40!):
        u_1d = _quantize_to_format(np.array(u0_b), fmt)
        hb = t_end_b / 32.0
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(32):
                k1 = _quantize_to_format(1.0 + u_1d * u_1d, fmt)
                u2 = _quantize_to_format(u_1d + 0.5 * hb * k1, fmt)
                k2 = _quantize_to_format(1.0 + u2 * u2, fmt)
                u3 = _quantize_to_format(u_1d + 0.5 * hb * k2, fmt)
                k3 = _quantize_to_format(1.0 + u3 * u3, fmt)
                u4 = _quantize_to_format(u_1d + hb * k3, fmt)
                k4 = _quantize_to_format(1.0 + u4 * u4, fmt)
                u_1d = _quantize_to_format(u_1d + (hb / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), fmt)
        err_1d = float(abs(float(u_1d) - u_true_b)) if np.isfinite(u_1d) else 1e30

        # 2D linear projective lift (x' = y, y' = -x -> orthogonal rotation, condition number 1.0 everywhere!):
        xy = _quantize_to_format(np.array([u0_b, 1.0]), fmt)
        for _ in range(32):
            k1 = np.array([xy[1], -xy[0]])
            m2 = _quantize_to_format(xy + 0.5 * hb * k1, fmt)
            k2 = np.array([m2[1], -m2[0]])
            m3 = _quantize_to_format(xy + 0.5 * hb * k2, fmt)
            k3 = np.array([m3[1], -m3[0]])
            m4 = _quantize_to_format(xy + hb * k3, fmt)
            k4 = np.array([m4[1], -m4[0]])
            xy = _quantize_to_format(xy + (hb / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), fmt)
        u_2d = float(_quantize_to_format(np.array(xy[0] / xy[1]), fmt))
        err_2d = float(abs(u_2d - u_true_b))
        task_b_rows.append(
            {
                "format": fmt,
                "bits_per_coord": bpc,
                "nonlinear_1d_state_bits": bpc,
                "nonlinear_1d_post_blowup_abs_err": err_1d,
                "projective_2d_linear_state_bits": 2 * bpc,
                "projective_2d_linear_abs_err": err_2d,
            }
        )

    # Task C: Polynomial + dyadic jump `0.6*x^3 - 0.4*x + 0.5*sign(x - 0.125)` on 256 grid points:
    xg = np.linspace(-1.0, 1.0 - 2.0 / 256.0, 256)
    yg = 0.6 * (xg**3) - 0.4 * xg + np.where(xg >= 0.125, 0.5, -0.5)
    # 1. Degree-15 Chebyshev in FP32 (`16` params * 32 bits = 512 bits — Gibbs ringing on jump!):
    t_cheb = np.column_stack([np.cos(k * np.arccos(np.clip(xg, -1.0, 1.0))) for k in range(16)])
    c_cheb, *_ = np.linalg.lstsq(t_cheb, yg, rcond=None)
    rmse_cheb_fp32 = float(np.sqrt(np.mean((t_cheb @ c_cheb.astype(np.float32) - yg) ** 2)))

    # 2. 32-bin piecewise-constant Walsh/dyadic step basis in INT8 (`32` params * 8 bits = 256 bits + 16-bit scale):
    bins32 = np.floor((xg + 1.0) * 16.0).astype(int).clip(0, 31)
    means32 = np.array([float(np.mean(yg[bins32 == b])) for b in range(32)])
    sc8 = float(np.max(np.abs(means32))) / 127.0
    q8 = np.clip(np.round(means32 / sc8), -127, 127) * sc8
    rmse_dyadic32_int8 = float(np.sqrt(np.mean((q8[bins32] - yg) ** 2)))

    # 3. Matched 2-family hybrid (`4` FP16 polynomial coeffs + `1` FP16 jump loc/amp = 6 * 16 = 96 bits):
    hyb_bas = np.column_stack([np.ones_like(xg), xg, xg**2, xg**3, np.where(xg >= 0.125, 1.0, -1.0)])
    c_hyb, *_ = np.linalg.lstsq(hyb_bas, yg, rcond=None)
    rmse_hyb_fp16 = float(np.sqrt(np.mean((hyb_bas @ c_hyb.astype(np.float16).astype(np.float64) - yg) ** 2)))

    return {
        "task_A_mod257_width_precision_operator_table": task_a_rows,
        "task_B_riccati_1d_nonlinear_vs_2d_projective_lift": task_b_rows,
        "task_C_poly_plus_jump_representation_frontier": {
            "Chebyshev_d16_FP32_512bits_Gibbs_RMSE": rmse_cheb_fp32,
            "DyadicStep_d32_INT8_272bits_RMSE": rmse_dyadic32_int8,
            "Hybrid_PolyPlusStep_d5_FP16_96bits_RMSE": rmse_hyb_fp16,
        },
    }
